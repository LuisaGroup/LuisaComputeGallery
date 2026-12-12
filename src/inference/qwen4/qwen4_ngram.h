#pragma once
// Qwen4-35B-A3B engine layer -- Rule 2 dual-mode N-gram (PLE / Engram)
// subsystem (Plan 02).
//
// Contents:
// - The exact 64-bit PLE hash contract: wrapping-multiplier mix, mathematical
//   non-negative modulo, EOS/PAD predecessor-history reset, and the 32-bit-limb
//   reformulation the GPU shader uses (qwen4_ple_row_id_limbs32 is the exact
//   host twin of the shader arithmetic, so unit tests can prove bit-for-bit
//   parity on arbitrary int64 triples including INT64_MIN and negative tokens).
// - qwen4_ple_dequantize_row / ref_qwen4_ple_lookup: the CPU single-threaded
//   reference oracle every mode is differentially tested against.
// - Qwen4PleNgramProvider: the dual-mode lookup engine.
//     * host_fiber (default): the table stays in host memory (the GgufReader
//       mmap by default, an owned RAM vector with host_preload_ram), rows are
//       gathered/dequantized on luisa::fiber workers into a persistent pinned
//       staging buffer, and finish_and_materialize records ONE stream-ordered
//       buffer copy (zero extra staging when PinnedMemoryExt is present).
//     * device_shader: the table is sharded into uniform row-aligned
//       Buffer<uint32_t> shards registered in one BindlessArray (fail-closed
//       VRAM preflight BEFORE any allocation), and a portable Luisa DSL kernel
//       resolves hashes and dequantizes rows on-device. The shader uses pure
//       32-bit-limb integer arithmetic (no 64-bit div/mod) so DXIL / SPIR-V /
//       PTX produce bit-identical row ids, and byte-granular loads so even
//       head_dim = 32 rows (Q8_0 = 34 B, IQ4_NL = 18 B, NOT 4-byte multiples)
//       decode bit-exactly.
// - The downstream PLE block (Plan 02 section 1.3): per-branch RMSNorm +
//   signed-sqrt gate (make_qwen4_ple_kv_norm_gate_kernel) and the RMSNorm +
//   dilation-3 causal depthwise conv4 + SiLU residual add
//   (make_qwen4_ple_dilated_conv4_silu_add_kernel) with the 9-sample
//   cross-chunk history contract, plus FP64 CPU oracles. The K/V GEMM
//   projections themselves are Plan 03 GEMM/GEMV ops and are NOT here.
//
// Weight naming note: the PLE gating normalizes BOTH K (with ple_k_norm, the
// plan's w_k) and the residual stream X (with ple_v_norm, the plan's w_q -- the
// "query" side); V itself is used unnormalized. The RMS variance is always
// PER-BRANCH over the H = hidden_size dims of each of the C streams.
//
// The GAMMA is per-stream in the real qwen4exp checkpoint and shared in the
// legacy canonical manifest, so both are supported and selected by the weight
// length (never by a silent fallback):
//   * w_k/w_q size == C*H -> per-stream gammas, w_k[c*H + i] / w_q[c*H + i].
// Ground truth: the golden checkout
// .kimix_cache/qwen4_golden/llama-src/src/models/qwen4exp.cpp:295-296 + :1458-1464
// (build_ple's grouped_norm) creates ple_norm_key/query as { n_embd, hc },
// normalizes ONE hc stream per row and scales it with that stream's own [H]
// gamma; the checkpoint carries blk.1.ple_norm_key/ple_norm_query as
// (8192,) = [H, C]. (D:/llama_cpp_official HEAD has the same math at :294-295
// and :1435-1443.)
//   * w_k/w_q size == H   -> one shared [H] gamma broadcast over every stream
//     (the legacy canonical [H] manifest; kept so existing fixtures stay
//     bit-exact -- the values, not the code path, decide).
// Anything else fails closed. ple_conv_norm [C*H] was already per-branch.
//
// Threading / lifetime contract (host_fiber mode):
// - The provider lazily binds ONE luisa::fiber::scheduler on the thread that
//   creates it (only when no scheduler is already bound there; an existing
//   binding is reused). begin_lookup / finish_and_materialize / destruction
//   must happen on that same thread. Never two providers' schedulers nested on
//   one thread: the second provider reuses the first one's binding.
// - begin_lookup resolves triples/row-ids on the calling thread, then kicks the
//   gather off via luisa::fiber::async_parallel. All async state lives in the
//   member PendingLookupJob (no stack captures).
// - The staging buffer (pinned or pageable) is overwritten by the NEXT
//   begin_lookup; the copy recorded by finish_and_materialize borrows it.
//   Callers must submit the command list to the same stream before the next
//   begin_lookup; begin_lookup stream-synchronizes a still-outstanding upload
//   as a guard (never a silent host/device mode fallback anywhere).
//
// Library code never throws and never uses RTTI. Ordinary failures are
// reported as Status.

#include <cstdint>
#include <chrono>

#include <luisa/core/fiber.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"

namespace luisa::compute
{
class PinnedMemoryExt;// flush_range on the pinned staging (backends/ext/pinned_memory_ext.hpp)
}

namespace luisa::qwen4
{

// ---------------------------------------------------------------------------
// A. Exact 64-bit hash & predecessor history.
// ---------------------------------------------------------------------------

// The 2-token predecessor tail (prev2, prev1) that persists across chunked
// prefill and decode steps (16 bytes, part of the MTP transactional snapshot).
struct Qwen4PleTokenHistory {
    int64_t prev2{0};
    int64_t prev1{0};
};

// {ple_eos_token_id, ple_eos_token_id}: missing predecessors hash as the EOS
// sentinel, never as token 0.
[[nodiscard]] Qwen4PleTokenHistory
qwen4_ple_initial_history(const Qwen4PleHashParams &params) noexcept;

// mixed = XOR_{i < order}(uint64(t_i) * multipliers[i]) with exact uint64_t
// wrapping multiply and XOR -- zero signed overflow, defined for every int64
// token (negative, INT64_MIN, bit-63 set). order is clamped to [1, 3].
[[nodiscard]] uint64_t qwen4_ple_mix_hash(int64_t t0, int64_t t1, int64_t t2, uint32_t order, const uint64_t mul[3]) noexcept;

// row = offset_h + ((int64(mixed) mod prime_h) mathematically non-negative).
// prime_h in [2, 2^24) per the hash-params contract (a non-positive prime is
// defensive: returns offset_h; validate() rejects it long before).
[[nodiscard]] uint64_t qwen4_ple_row_id(uint64_t mixed_bits, int64_t prime_h, uint64_t offset_h) noexcept;

// The EXACT host twin of the device shader's 32-bit-limb algorithm: 16-bit
// limb multiply for the wrapping 64-bit products, two's-complement magnitude,
// and an 8-step byte-Horner reduction mod prime_h (prime < 2^24 so every
// intermediate fits u32; zero 64-bit hardware division). Unit tests prove
// qwen4_ple_row_id_limbs32(...) == qwen4_ple_row_id(qwen4_ple_mix_hash(...))
// bit-for-bit on 100k random triples plus the extreme edge cases.
[[nodiscard]] uint64_t qwen4_ple_row_id_limbs32(int64_t t0, int64_t t1, int64_t t2, uint32_t order, const uint64_t mul[3], int64_t prime_h, uint64_t offset_h) noexcept;

// Sequential predecessor resolution (O(T), host, shared by both modes so the
// EOS/PAD reset semantics are unambiguous). For token i:
//   t0 = tokens[i], t1 = history.prev1, t2 = history.prev2 -> out[3i..3i+2];
//   t0 == eos || t0 == pad  -> history = {eos, eos} (no lexical leakage
//   across sequence boundaries); else history = {prev1, t0}.
// out_triples_3T.size() must be exactly 3 * tokens.size().
void qwen4_ple_resolve_triples(luisa::span<const uint32_t> tokens, const Qwen4PleHashParams& params, Qwen4PleTokenHistory history_in, luisa::span<int64_t> out_triples_3T, Qwen4PleTokenHistory& history_out) noexcept;

// Exact one-row dequantization (head_dim % 32 == 0; BF16 / Q8_0 / Q5_1 /
// IQ4_NL). src_row.size() must equal qwen4_ple_row_bytes(fmt, head_dim),
// dst_row.size() must equal head_dim. Bit-exact against the GGML reference
// decoders (single-rounding products only, so every IEEE-754 backend agrees).
[[nodiscard]] Status qwen4_ple_dequantize_row(Qwen4PleFormat fmt, uint32_t head_dim, luisa::span<const std::byte> src_row, luisa::span<float> dst_row) noexcept;

// Pure CPU single-threaded reference oracle: resolve + hash + gather + dequant
// for a whole batch. out_ple is [tokens.size(), g.ple_embed_dim()] FP32.
// table_bytes must be exactly g.ple_table_rows * row_bytes. Fail-closed on any
// shape/param mismatch; history_out follows the same reset rules as the
// provider so chunked == contiguous bit-for-bit.
[[nodiscard]] Status ref_qwen4_ple_lookup(const Qwen4Geometry& g, const Qwen4PleHashParams& params, Qwen4PleFormat fmt, luisa::span<const std::byte> table_bytes, luisa::span<const uint32_t> tokens, Qwen4PleTokenHistory history_in, Qwen4PleTokenHistory& history_out, luisa::span<float> out_ple) noexcept;

// Device-buffer packing helpers (shared by provider + tests).
// hash_params: 70 words = (3 multipliers + 16 primes + 16 offsets) as (lo,hi).
inline constexpr uint32_t kQwen4PleHashParamWords = (3u + 16u + 16u) * 2u;
[[nodiscard]] Status      qwen4_ple_pack_hash_params(const Qwen4PleHashParams& params, luisa::span<uint32_t> out) noexcept;
// triples: 3*T int64 -> 3*T (lo,hi) u32 pairs (6*T words).
[[nodiscard]] Status qwen4_ple_pack_triples(luisa::span<const int64_t> triples_3T, luisa::span<uint32_t> out_pairs) noexcept;

// ---------------------------------------------------------------------------
// B. Portable Luisa DSL kernels.
// ---------------------------------------------------------------------------
// Dispatch contract (all three kernels): TOTAL-THREAD 2D dispatch, block 128 =
// 4 warps, one warp per work item; the host flattens the group count into
// (min(groups, 65535), ceil(groups / 65535)) for the D3D12 group envelope and
// kernels recover the linear warp id via
//   (dispatch_y() * dispatch_size().x + dispatch_x()) / 32.
struct Qwen4PleWarpLaunch {
    uint32_t threads_x{0};// total threads (groups_x * 128)
    uint32_t threads_y{0};// total threads (groups_y * 128)
    uint32_t groups{0};   // linear group count before flattening
};
// warp_count work items, 4 warps per 128-thread block. Zero work yields a zero
// plan (caller skips). Fails closed when the flattened grid would exceed the
// 65535-groups-per-dimension envelope.
[[nodiscard]] Result<Qwen4PleWarpLaunch>
qwen4_ple_plan_warp_dispatch(uint64_t warp_count) noexcept;

// On-device PLE table lookup. token_triples: [T*3*2] (lo,hi) int64 limbs;
// hash_params: kQwen4PleHashParamWords; table_shards: S row-aligned
// Buffer<uint32_t> shards (slot = row / rows_per_shard); out_ple:
// [T, num_heads*head_dim] FP32. format_id: 0=BF16 1=Q8_0 2=Q5_1 3=IQ4_NL.
using Qwen4PleNgramLookupKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t> /*token_triples [T*3*2] (lo,hi)*/,
    compute::Buffer<uint32_t> /*hash_params [70]*/,
    compute::BindlessArray /*table_shards*/,
    compute::Buffer<float> /*out_ple [T, heads*head_dim]*/,
    uint32_t /*rows_per_shard*/, uint32_t /*row_bytes*/, uint32_t /*head_dim*/,
    uint32_t /*num_heads*/, uint32_t /*bigram_heads*/, uint32_t /*format_id*/,
    uint32_t /*token_count*/
)>;
[[nodiscard]] Qwen4PleNgramLookupKernel make_qwen4_ple_ngram_lookup_kernel() noexcept;

// Per-branch RMSNorm(K) . RMSNorm(X) signed-sqrt gate times V:
//   nk_c = RMSNorm(K[t,c], w_k)   nq_c = RMSNorm(X[t,c], w_q)   (over H dims)
//   d_c  = dot(nk_c, nq_c) / sqrt(H)
//   g_c  = d_c == 0 ? 0 : copysign(sqrt(max(|d_c|, 1e-6)), d_c)
//   gv[t,c*H+d] = sigmoid(g_c) * V[t,d]
// X [T, C*H] branch-major, K [T, C*H], V [T, H], gv [T, C*H].
// w_k/w_q are read as w[c*gamma_stride + i]; one_plus_w != 0 applies the Qwen4
// (1 + w) norm-weight convention. gamma_stride == H selects the per-stream
// gammas of the real checkpoint (w_k [C*H]), gamma_stride == 0 the shared [H]
// gamma of the legacy canonical manifest; see qwen4_ple_gamma_stride().
using Qwen4PleKvNormGateKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*X [T, C*H]*/,
    compute::Buffer<float> /*K [T, C*H]*/,
    compute::Buffer<float> /*V [T, H]*/,
    compute::Buffer<float> /*w_k [C*H] or [H]*/,
    compute::Buffer<float> /*w_q [C*H] or [H]*/,
    compute::Buffer<float> /*gv [T, C*H]*/,
    uint32_t /*token_count*/, uint32_t /*streams*/, uint32_t /*hidden*/,
    float /*eps*/, uint32_t /*one_plus_w*/, uint32_t /*gamma_stride*/
)>;
[[nodiscard]] Qwen4PleKvNormGateKernel make_qwen4_ple_kv_norm_gate_kernel() noexcept;
// Elements between the gammas of consecutive streams: H for the per-stream
// [C*H] checkpoint weights (w_k[c*H + i]), 0 for one shared [H] gamma. Fails
// closed (invalid_argument) when the two weights disagree or match neither.
[[nodiscard]] Result<uint32_t> qwen4_ple_gamma_stride(uint32_t streams, uint32_t hidden, uint64_t w_k_size, uint64_t w_q_size) noexcept;

// Per-branch RMSNorm(gv) with ple_conv_norm, depthwise causal conv (kernel K,
// dilation D; tap k reads t - (K-1-k)*D), SiLU, residual add:
//   gn = RMSNorm_branch(gv, norm_conv_w)
//   conv_out[t,ch] = sum_k conv_w[ch*K + k] * gn[t - (K-1-k)*D, ch]
//   X_inout[t,ch] += gv[t,ch] + conv_out * sigmoid(conv_out)
// history_in/history_out: [(K-1)*D, C*H] normalized samples; taps before t=0
// read history_in, and history_out receives the last (K-1)*D normalized
// samples of [history_in, gn] so chunked prefill == full prefill bit-for-bit.
using Qwen4PleDilatedConvKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*gv [T, C*H]*/,
    compute::Buffer<float> /*norm_conv_w [C*H]*/,
    compute::Buffer<float> /*conv_w [C*H * K]*/,
    compute::Buffer<float> /*history_in [(K-1)*D, C*H]*/,
    compute::Buffer<float> /*X_inout [T, C*H]*/,
    compute::Buffer<float> /*history_out [(K-1)*D, C*H]*/,
    uint32_t /*token_count*/, uint32_t /*streams*/, uint32_t /*hidden*/,
    uint32_t /*kernel*/, uint32_t /*dilation*/, float /*eps*/,
    uint32_t /*one_plus_w*/
)>;
[[nodiscard]] Qwen4PleDilatedConvKernel make_qwen4_ple_dilated_conv4_silu_add_kernel() noexcept;

// ---------------------------------------------------------------------------
// C. FP64 CPU oracles of the downstream PLE block (double accumulation).
// ---------------------------------------------------------------------------
// w_k/w_q must be either [C*H] (per-stream gammas, the real checkpoint) or [H]
// (one shared gamma, the legacy canonical manifest); the stride is derived
// exactly like the device providers, so host and device cannot disagree.
[[nodiscard]] Status ref_qwen4_ple_kv_norm_gate(const Qwen4Geometry& g, float eps, Qwen4NormConvention conv, luisa::span<const float> X, luisa::span<const float> K, luisa::span<const float> V, luisa::span<const float> w_k, luisa::span<const float> w_q, luisa::span<float> gv_out) noexcept;
[[nodiscard]] Status ref_qwen4_ple_dilated_conv4_silu_add(
    const Qwen4Geometry &g, float eps, Qwen4NormConvention conv,
    luisa::span<const float> gv, luisa::span<const float> norm_conv_w,
    luisa::span<const float> conv_w, luisa::span<const float> history_in,
    luisa::span<float> X_inout, luisa::span<float> history_out
) noexcept;

// ---------------------------------------------------------------------------
// D. Dual-mode provider.
// ---------------------------------------------------------------------------
class Qwen4PleNgramProvider
{
public:
    struct Deleter {
        void operator()(Qwen4PleNgramProvider* p) const noexcept
        {
            luisa::delete_with_allocator(p);
        }
    };
    using Ptr = luisa::unique_ptr<Qwen4PleNgramProvider, Deleter>;

    // Rule-5 benchmark accounting (measured facts, never estimates).
    struct LookupStats {
        double hash_ms{0};       // sequential resolve+hash in begin_lookup
        double fiber_wall_ms{0}; // kickoff -> gather-complete wall time (host)
        double wait_stall_ms{0}; // time blocked in counter.wait() at finish
        double upload_ms{0};     // time recording the copy / dispatch
        uint64_t rows_fetched{0};// rows actually dequantized (post-dedup)
        uint64_t cache_hits{0};  // hot-row cache hits
        uint64_t dedup_saved_rows{0};// duplicate row_ids elided in this batch
        uint64_t h2d_bytes{0};   // host->device bytes recorded at finish
        uint32_t workers_used{0};// fiber workers (host) / 0 (device)
    };

    // Build from a validated checkpoint. The PLE tensor must exist in the
    // split set and match cfg.ple_format / the geometry exactly (fail closed).
    // host_fiber + !host_preload_ram + mapped reader: borrows the reader's
    // mmap (the GgufSplitSet MUST outlive the provider); every other case owns
    // a private copy.
    [[nodiscard]] static Result<Ptr> create_from_gguf(
        compute::Device &device, compute::Stream &stream, const GgufSplitSet &gguf,
        const Qwen4Model &model, const Qwen4NgramConfig &cfg,
        const Qwen4OptimizationCaps& opt_caps, uint32_t max_tokens_per_call
    ) noexcept;
    // Same from a mock checkpoint (the table bytes are always copied).
    [[nodiscard]] static Result<Ptr> create_from_mock(
        compute::Device &device, compute::Stream &stream, const Qwen4MockCheckpoint &mock,
        const Qwen4NgramConfig &cfg, const Qwen4OptimizationCaps &opt_caps,
        uint32_t max_tokens_per_call
    ) noexcept;

    ~Qwen4PleNgramProvider() noexcept;
    Qwen4PleNgramProvider(const Qwen4PleNgramProvider &) = delete;
    Qwen4PleNgramProvider &operator=(const Qwen4PleNgramProvider &) = delete;

    // Phase 1 (cheap, calling thread): copy tokens, resolve triples + history,
    // hash row ids; host mode additionally kicks the fiber gather off
    // immediately (when host_async_overlap and the batch is large enough).
    // Fails closed when a previous lookup was never finished, the batch
    // exceeds max_tokens_per_call, or is empty.
    [[nodiscard]] Status begin_lookup(luisa::span<const uint32_t> tokens, Qwen4PleTokenHistory history_in, Qwen4PleTokenHistory& history_out) noexcept;
    // Phase 2: host mode waits for the gather (measured in wait_stall_ms) and
    // records dst_ple.copy_from(staging) into cmdlist; device mode uploads the
    // triples and records the lookup-kernel dispatch. dst_ple must hold at
    // least tokens * ple_embed_dim floats. The command list borrows member
    // staging: submit it to `stream` before the next begin_lookup (enforced
    // via a stream synchronize guard).
    [[nodiscard]] Status finish_and_materialize(compute::Stream& stream, compute::CommandList& cmdlist, compute::BufferView<float> dst_ple, LookupStats* stats = nullptr) noexcept;
    // Synchronous convenience wrapper: begin + finish into a private command
    // list + submit + stream synchronize.
    [[nodiscard]] Status lookup_to_buffer(compute::Stream& stream, compute::BufferView<float> dst_ple, luisa::span<const uint32_t> tokens, Qwen4PleTokenHistory history_in, Qwen4PleTokenHistory& history_out, LookupStats* stats = nullptr) noexcept;

    // ---- memory accounting (Plan 05) ---------------------------------------
    [[nodiscard]] Qwen4NgramMode mode() const noexcept { return _mode; }
    [[nodiscard]] Qwen4PleFormat format() const noexcept { return _format; }
    // Host-resident table bytes (mmap-borrowed or owned); 0 in device mode.
    [[nodiscard]] uint64_t host_table_bytes() const noexcept;
    // Sum of the device shard buffer sizes; 0 in host mode.
    [[nodiscard]] uint64_t device_table_bytes() const noexcept { return _device_table_bytes; }
    // Pinned staging bytes (0 when PinnedMemoryExt is absent / device mode).
    [[nodiscard]] uint64_t pinned_staging_bytes() const noexcept;
    [[nodiscard]] uint32_t shard_count() const noexcept
    {
        return static_cast<uint32_t>(_shards.size());
    }
    [[nodiscard]] uint32_t rows_per_shard() const noexcept { return _rows_per_shard; }
    [[nodiscard]] uint32_t max_tokens_per_call() const noexcept { return _max_tokens; }
    [[nodiscard]] uint32_t worker_count() const noexcept { return _workers; }
    [[nodiscard]] bool staging_is_pinned() const noexcept { return _using_pinned; }
    [[nodiscard]] const Qwen4Geometry &geometry() const noexcept { return _geometry; }

private:
    Qwen4PleNgramProvider() noexcept = default;

    // Shared create tail (validation done by the entry points).
    [[nodiscard]] static Result<Ptr> _create(
        compute::Device &device, compute::Stream &stream, const Qwen4Geometry &geometry,
        const Qwen4PleHashParams &params, Qwen4PleFormat fmt,
        luisa::span<const std::byte> table_bytes, bool borrow_table,
        const Qwen4NgramConfig &cfg, const Qwen4OptimizationCaps &opt_caps,
        uint32_t max_tokens_per_call
    ) noexcept;

    // Sequential phase shared by both modes: fills _job.triples (+ row ids and
    // the dedup/bucket plan in host mode), validates row ids against the table.
    [[nodiscard]] Status _resolve_batch(luisa::span<const uint32_t> tokens, Qwen4PleTokenHistory history_in, Qwen4PleTokenHistory& history_out) noexcept;
    // Host-mode fiber kickoff (or inline gather when below the threshold).
    void _kickoff_gather() noexcept;
    // One gather work item (dedup-aware); runs on fiber workers or inline.
    void _gather_item(uint32_t item) noexcept;
    // One bucket of work items (hot-cache partitioned path).
    void _gather_bucket(uint32_t bucket) noexcept;

    // ---- immutable configuration -------------------------------------------
    Qwen4Geometry _geometry{};
    Qwen4PleHashParams _params{};
    Qwen4NgramMode _mode{Qwen4NgramMode::host_fiber};
    Qwen4PleFormat _format{Qwen4PleFormat::bf16};
    Qwen4OptimizationCaps _caps{};
    uint32_t _head_dim{0};
    uint32_t _num_heads{0};
    uint32_t _bigram_heads{0};
    uint32_t _ple_embed_dim{0};
    uint64_t _table_rows{0};
    uint64_t _row_bytes{0};
    uint32_t _max_tokens{0};
    uint32_t _workers{1};
    uint32_t _fiber_min_work_items{64u};
    bool _host_async_overlap{true};

    // ---- host table ----------------------------------------------------------
    luisa::span<const std::byte> _table_view{}; // borrowed mmap (or owned data)
    luisa::vector<std::byte> _table_owned{};    // owned copy (preload/stdio/mock)

    // ---- fiber state ----------------------------------------------------------
    // Engaged only when this provider bound its own scheduler on the creating
    // thread (an already-bound scheduler is reused instead; see header note).
    luisa::optional<luisa::fiber::scheduler> _scheduler{luisa::nullopt};

    // ---- pending lookup job (never captured by reference on the stack) --------
    struct PendingLookupJob {
        luisa::vector<int64_t> triples;    // [3*T]
        luisa::vector<uint64_t> row_ids;   // [T*16] (host mode)
        // Dedup plan (host mode, enable_prefill_ngram_dedup): unique row ids,
        // item indices sorted by row id, and per-unique destination ranges.
        luisa::vector<uint64_t> unique_rows;
        luisa::vector<uint32_t> sorted_items;
        luisa::vector<uint32_t> unique_begin; // U+1 offsets into sorted_items
        // Hot-cache buckets: bucket b holds the work items whose row id maps
        // to cache partition b (only when the hot cache is enabled).
        luisa::vector<uint32_t> bucket_items;  // all items, bucket-major
        luisa::vector<uint32_t> bucket_begin;  // partitions+1 offsets
        // Reuse-only bucket scratch, sized to the (immutable) partition count so
        // _resolve_batch does zero heap allocations per forward.
        luisa::vector<uint32_t> bucket_counts; // [partitions] items per bucket
        luisa::vector<uint32_t> bucket_cursor; // [partitions] fill cursors
        luisa::fiber::counter counter{};       // gather completion
        uint32_t token_count{0};
        uint32_t work_items{0};   // N (or unique count with dedup)
        bool dedup{false};
        bool active{false};
        bool used_fiber{false};   // gather ran on fiber workers (vs inline)
        double hash_ms{0.0};
        uint64_t cache_hits{0};
        uint64_t dedup_saved{0};
        std::chrono::steady_clock::time_point kickoff{};
    };
    PendingLookupJob _job{};

    // ---- output staging (host mode) -------------------------------------------
    compute::Buffer<float> _pinned_buf{};      // PinnedMemoryExt path
    compute::PinnedMemoryExt *_pinned_ext{nullptr};// owned by the device (flush_range)
    luisa::vector<float> _staging{};           // pageable fallback
    float *_staging_ptr{nullptr};              // pinned native_handle or _staging.data()
    uint64_t _staging_floats{0};
    bool _using_pinned{false};
    // Overwrite guard: the stream the last materialization was recorded on.
    compute::Stream _last_stream{};
    bool _upload_in_flight{false};

    // ---- hot-row cache (host mode, caps.host_hot_cache_rows > 0) --------------
    // Direct-mapped decoded-FP32 row cache, partitioned so each fiber job owns
    // its partitions exclusively (no locks, deterministic values).
    uint32_t _cache_partitions{0};
    uint32_t _cache_per_partition{0};
    luisa::vector<uint64_t> _cache_tags{};  // UINT64_MAX = empty
    luisa::vector<float> _cache_rows{};     // slots * head_dim
    luisa::vector<uint64_t> _cache_hits_per_partition{};

    // ---- device mode -----------------------------------------------------------
    luisa::vector<compute::Buffer<uint32_t>> _shards{};
    compute::BindlessArray _bindless{};
    compute::Buffer<uint32_t> _triples_dev{};     // max_tokens*3*2 words
    compute::Buffer<uint32_t> _hash_params_dev{}; // 70 words
    compute::Shader2D<compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::BindlessArray, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
        _lookup_shader{};
    luisa::vector<uint32_t> _triple_pack{}; // host staging for the triple upload
    uint32_t _rows_per_shard{0};
    uint64_t _device_table_bytes{0};
};

}// namespace luisa::qwen4
