#pragma once
// Qwen4-35B-A3B engine layer -- common host contract (Plan 01).
// Host-only: no DSL/runtime device includes in this header.
//
// Contents:
// - Re-exports of the shared luisa::qwen recoverable-error contract
//   (Status/Result/StatusCode/Diagnostic) and storage enums, so qwen4 code
//   reads naturally without depending on Qwen3.5 components.
// - Qwen4KernelMode / Qwen4NgramMode / Qwen4WeightFormat / Qwen4PleFormat /
//   Qwen4NormConvention / Qwen4TensorScope enums with name/parse helpers for
//   the CLI (every parser fails closed).
// - Qwen4Geometry: the exact Qwen4-35B-A3B defaults plus scaled-down valid
//   geometries for fixtures, with the hybrid-layer equations (GDN/QSA split,
//   PLE location, derived projection widths) and fail-closed validation.
// - Qwen4PleHashParams: the 3 odd multipliers, 16 primes, 16 prefix-sum
//   offsets and EOS/PAD sentinels of the PLE/Engram hash, with a deterministic
//   geometry-derived default and validation.
// - Qwen4WeightConfig / Qwen4NgramConfig / Qwen4EngineOptions /
//   Qwen4OptimizationCaps (Plan 06 roadmap hooks).
// - qwen4_pack_matrix_f32 / qwen4_dequant_matrix_f32: host matrix <-> storage
//   ABI codecs for BF16, FP8 E4M3 (group 64), Q8_0 (group 32) and W4A16
//   (group 32/64/128, reusing luisa::qwen::pack_w4_matrix).
//
// Library code never throws and never uses RTTI. Ordinary failures are
// reported as Status.

#include <cstdint>

#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/host_core.h"

namespace luisa::qwen4 {

// Recoverable status contract shared with the qwen/ocr layers.
using luisa::qwen::Diagnostic;
using luisa::qwen::DiagnosticSeverity;
using luisa::qwen::QwenNativeQ8Mode;
using luisa::qwen::Result;
using luisa::qwen::Status;
using luisa::qwen::StatusCode;
using luisa::qwen::WeightStorage;

// ---------------------------------------------------------------------------
// CLI-facing enums.
// ---------------------------------------------------------------------------
// Kernel realization of the core layers (Plan 03).
enum class Qwen4KernelMode : uint32_t {
    dsl = 0,        // portable Luisa DSL (dx / vk / cuda)
    cuda_nvrtc = 1, // CUDA native NVRTC kernels
};
[[nodiscard]] luisa::string_view qwen4_kernel_mode_name(Qwen4KernelMode mode) noexcept;
// "dsl", "cuda_nvrtc" ("nvrtc"). Anything else fails closed.
[[nodiscard]] Result<Qwen4KernelMode> parse_qwen4_kernel_mode(luisa::string_view name) noexcept;

// PLE / Engram n-gram lookup execution mode (Plan 02).
enum class Qwen4NgramMode : uint32_t {
    host_fiber = 0,    // host-side gather on luisa::fiber workers
    device_shader = 1, // on-device lookup shader
};
[[nodiscard]] luisa::string_view qwen4_ngram_mode_name(Qwen4NgramMode mode) noexcept;
[[nodiscard]] Result<Qwen4NgramMode> parse_qwen4_ngram_mode(luisa::string_view name) noexcept;

// Trunk/expert weight storage format.
enum class Qwen4WeightFormat : uint32_t {
    bf16 = 0,
    fp8_e4m3 = 1,
    q8_0 = 2,
    w4_a16 = 3,
};
[[nodiscard]] luisa::string_view qwen4_weight_format_name(Qwen4WeightFormat format) noexcept;
// "bf16", "fp8" ("fp8_e4m3", "e4m3"), "q8_0" ("q8"), "w4_a16" ("w4", "w4a16").
[[nodiscard]] Result<Qwen4WeightFormat> parse_qwen4_weight_format(luisa::string_view name) noexcept;
// The WeightStorage ABI a format packs into.
[[nodiscard]] WeightStorage qwen4_weight_format_storage(Qwen4WeightFormat format) noexcept;
// Canonical scale group along K (0 for BF16): FP8 64, Q8_0 32, W4 default 64.
[[nodiscard]] uint32_t qwen4_weight_format_default_group(Qwen4WeightFormat format) noexcept;

// PLE / Engram table storage format (the four GGUF Engram formats).
enum class Qwen4PleFormat : uint32_t {
    bf16 = 0,
    q8_0 = 1,
    q5_1 = 2,
    iq4_nl = 3,
};
[[nodiscard]] luisa::string_view qwen4_ple_format_name(Qwen4PleFormat format) noexcept;
[[nodiscard]] Result<Qwen4PleFormat> parse_qwen4_ple_format(luisa::string_view name) noexcept;
// GGUF tensor type of a PLE format (BF16 30, Q8_0 8, Q5_1 7, IQ4_NL 20).
[[nodiscard]] uint32_t qwen4_ple_format_gguf_type(Qwen4PleFormat format) noexcept;
// Stored bytes of one table row of `head_dim` values (head_dim % 32 == 0).
[[nodiscard]] uint64_t qwen4_ple_row_bytes(Qwen4PleFormat format, uint32_t head_dim) noexcept;

// RMSNorm weight convention of the checkpoint (Qwen4 uses one_plus_w for the
// HC/QSA/PLE norms; gdn_out_norm uses its stored scale directly).
enum class Qwen4NormConvention : uint32_t {
    direct = 0,     // y = norm(x) * w
    one_plus_w = 1, // y = norm(x) * (1 + w)
};
[[nodiscard]] luisa::string_view qwen4_norm_convention_name(Qwen4NormConvention conv) noexcept;
[[nodiscard]] Result<Qwen4NormConvention> parse_qwen4_norm_convention(luisa::string_view name) noexcept;

// Checkpoint tensor classification (Phase-0 manifest scope).
enum class Qwen4TensorScope : uint32_t {
    trunk = 0,
    ple_table = 1,
    mtp = 2,
    vision = 3,
};
[[nodiscard]] luisa::string_view qwen4_tensor_scope_name(Qwen4TensorScope scope) noexcept;

// ---------------------------------------------------------------------------
// Qwen4Geometry (Plan 01 section 1.1). Canonical defaults describe the exact
// Qwen4-35B-A3B; mock_small()/mock_offload_stress() keep the SAME hybrid
// equations at fixture scale. All widths derive from the stored fields, so a
// scaled geometry can never disagree with itself.
// ---------------------------------------------------------------------------
struct Qwen4Geometry {
    uint32_t hidden_size{2048};            // H
    uint32_t hc_streams{4};                // C (hyper-connection streams)
    uint32_t hc_bottleneck{256};           // HC low-rank mixer rank
    uint32_t num_layers{40};
    uint32_t qsa_interval{4};              // every 4th layer (1-based) is QSA
    uint32_t ple_layer{1};                 // zero-based PLE layer (layer 2)
    uint32_t vocab_size{248320};
    uint64_t max_context_native{1048576};
    // Gated DeltaNet.
    uint32_t gdn_qk_heads{16};
    uint32_t gdn_v_heads{32};
    uint32_t gdn_head_dim{128};
    uint32_t gdn_conv_kernel{4};
    // Qwen Sparse Attention.
    uint32_t qsa_q_heads{16};
    uint32_t qsa_kv_heads{2};
    uint32_t qsa_head_dim{256};
    uint32_t qsa_rope_dims{64};            // partial rotary width
    uint32_t qsa_idx_q_heads{4};           // indexer query heads (+1 shared key head)
    uint32_t qsa_idx_head_dim{128};
    uint32_t qsa_block_size{4};            // keys per compressed block
    uint32_t qsa_top_k_blocks{512};        // selected complete blocks
    // MoE.
    uint32_t moe_num_experts{256};
    uint32_t moe_top_k{8};
    uint32_t moe_intermediate_size{512};
    uint32_t moe_shared_intermediate_size{512};
    // PLE / Engram.
    uint32_t ple_bigram_heads{8};
    uint32_t ple_trigram_heads{8};
    uint32_t ple_head_dim{128};
    uint64_t ple_table_rows{160003584};
    uint32_t ple_conv_kernel{4};
    uint32_t ple_conv_dilation{3};
    bool has_mtp{true};

    [[nodiscard]] static Qwen4Geometry canonical() noexcept { return Qwen4Geometry{}; }
    // Scaled-down fixture: layers 0..2 GDN, layer 3 QSA, layer 1 PLE, MTP
    // optional. Small enough for host unit tests.
    [[nodiscard]] static Qwen4Geometry mock_small(bool with_mtp = true) noexcept;
    // Offload stress fixture: 32 experts x 4 layers of 768 KiB BF16 expert
    // blobs (96 MiB total) for real multi-page/multi-wave eviction testing.
    [[nodiscard]] static Qwen4Geometry mock_offload_stress(bool with_mtp = false) noexcept;

    // ---- derived widths ----------------------------------------------------
    [[nodiscard]] constexpr uint32_t stream_width() const noexcept { return hc_streams * hidden_size; }
    [[nodiscard]] constexpr uint32_t ple_num_heads() const noexcept {
        return ple_bigram_heads + ple_trigram_heads;
    }
    [[nodiscard]] constexpr uint32_t ple_embed_dim() const noexcept {
        return ple_num_heads() * ple_head_dim;
    }
    [[nodiscard]] constexpr uint32_t gdn_q_dim() const noexcept { return gdn_qk_heads * gdn_head_dim; }
    [[nodiscard]] constexpr uint32_t gdn_k_dim() const noexcept { return gdn_qk_heads * gdn_head_dim; }
    [[nodiscard]] constexpr uint32_t gdn_v_dim() const noexcept { return gdn_v_heads * gdn_head_dim; }
    [[nodiscard]] constexpr uint32_t gdn_qkv_dim() const noexcept {
        return gdn_q_dim() + gdn_k_dim() + gdn_v_dim();
    }
    [[nodiscard]] constexpr uint32_t qsa_q_dim() const noexcept { return qsa_q_heads * qsa_head_dim; }
    [[nodiscard]] constexpr uint32_t qsa_kv_dim() const noexcept { return qsa_kv_heads * qsa_head_dim; }
    // Indexer projection width: (q heads + 1 shared key head) * head dim.
    [[nodiscard]] constexpr uint32_t qsa_idx_dim() const noexcept {
        return (qsa_idx_q_heads + 1u) * qsa_idx_head_dim;
    }
    // Hybrid layer equations: QSA layers are 1-based multiples of qsa_interval
    // (zero-based 3, 7, 11, ...), everything else is GDN.
    [[nodiscard]] constexpr bool is_qsa_layer(uint32_t layer) const noexcept {
        return layer < num_layers && (layer + 1u) % qsa_interval == 0u;
    }
    [[nodiscard]] constexpr bool is_gdn_layer(uint32_t layer) const noexcept {
        return layer < num_layers && !is_qsa_layer(layer);
    }
    [[nodiscard]] constexpr uint32_t qsa_layer_index(uint32_t layer) const noexcept {
        return layer / qsa_interval;
    }
    [[nodiscard]] constexpr uint32_t gdn_layer_index(uint32_t layer) const noexcept {
        return layer - (layer + 1u) / qsa_interval;
    }
    [[nodiscard]] constexpr uint32_t num_qsa_layers() const noexcept {
        return num_layers / qsa_interval;
    }
    [[nodiscard]] constexpr uint32_t num_gdn_layers() const noexcept {
        return num_layers - num_qsa_layers();
    }
    // Fail-closed invariant check (never adapts, never throws).
    [[nodiscard]] Status validate() const noexcept;
};

// ---------------------------------------------------------------------------
// Qwen4PleHashParams: the PLE/Engram hash contract. `mixed` of an n-gram is
// XOR_i(token[t-i] * multipliers[i]); head h hashes into
// row = offsets[h] + remainder(mixed, primes[h]). The 16 primes are distinct,
// < 2^24, and their sum never exceeds geometry.ple_table_rows; offsets are the
// exact prefix sums.
// ---------------------------------------------------------------------------
struct Qwen4PleHashParams {
    uint64_t multipliers[3]{};
    int64_t primes[16]{};
    uint64_t offsets[16]{};
    int64_t ple_eos_token_id{0};
    int64_t ple_pad_token_id{0};

    // Deterministic default for a geometry: three fixed odd 64-bit multipliers
    // and the 16 largest distinct primes <= ple_table_rows / 16 (walking down),
    // with exact prefix-sum offsets. Sentinels derive from the vocab size.
    [[nodiscard]] static Qwen4PleHashParams default_for_geometry(const Qwen4Geometry &g) noexcept;
    // Fail-closed: multipliers odd; primes prime, distinct, in [2, 2^24);
    // sum(primes) <= g.ple_table_rows; offsets the exact prefix sums; sentinels
    // inside [0, vocab_size).
    [[nodiscard]] Status validate(const Qwen4Geometry &g) const noexcept;
};

// ---------------------------------------------------------------------------
// Engine configuration.
// ---------------------------------------------------------------------------
// PR-9A: one hot-expert pin request (pinned at schedule time, always uploaded
// and never evicted). layer == kQwen4GlobalLayer with is_mtp selects the MTP
// group.
struct Qwen4ExpertPin
{
    uint32_t layer{0u};
    bool     is_mtp{false};
    uint32_t expert_id{0u};
};

struct Qwen4WeightConfig {
    Qwen4WeightFormat format{Qwen4WeightFormat::bf16};
    // Hard total GPU budget covering persistent arenas + resident expert
    // pages. create() fails closed (out_of_memory) when it cannot hold the
    // persistent set plus one expert page.
    uint64_t max_reserved_bytes{0};
    // Offload page size override; 0 lets compute_schedule_config() pick an
    // exact tile multiple. A nonzero hint must be an exact tile multiple.
    uint64_t page_bytes_hint{0};
    uint64_t max_arena_bytes{1024ull * 1024ull * 1024ull};
    float lru_weight{0.4f};
    float importance_weight{0.6f};
    float preallocate_budget_ratio{1.0f};
    // --no-offload: every routed expert becomes Persistent and create() fails
    // closed when they do not fit (never a silent sparse fallback).
    bool disable_offload{false};
    // W4A16 scale group (32/64/128); ignored by the other formats.
    uint32_t w4_group{64};
    // Rule 3 (toggleable MTP): include the checkpoint's mtp.* persistent
    // tensors and its 256 routed MTP experts in the store. Qwen4Engine forces
    // this to its resolved enable_mtp flag, so the disabled path allocates
    // ZERO persistent or offloaded MTP buffers even on checkpoints that carry
    // mtp.* weights. Direct store users keep the historical default (include
    // MTP whenever the checkpoint carries it).
    bool enable_mtp{true};
    // W1: pack the three routed-expert matrices (gate / up / down) concurrently
    // on a miss, writing directly into disjoint sub-regions of the final blob
    // with reused per-worker read scratch. false keeps the same fused,
    // reused-scratch packing on a single thread for A/B measurement. The
    // resulting blob is bit-identical either way.
    bool parallel_expert_repack{true};
    // W2: bounded pool of reusable factory host blocks (bytes; 0 disables
    // pooling and returns to the per-miss fresh allocation behavior). Prefer
    // this to retaining every decoded expert blob. Sanity-capped at 1 TiB in
    // validate() (rejects corrupt configs, never a runtime limit).
    uint64_t host_cache_bytes{256ull * 1024ull * 1024ull};
// W5: when false (default for CLI/engine runs), schedule() reserves the
 // preallocated offload budget but skips the eager materialize+map+upload
 // of unpinned preallocated Offload units; they load on first touch.
 // Persistent and pinned buffers always upload at create.
 bool prefetch_on_create{false};
 // PR-2: explicit opt-in for lossy cross-format requantization of a Q8_0
 // source checkpoint into a non-Q8 destination (e.g. --weight-format w4_a16).
 // Default false: a Q8_0 source to a non-Q8 destination fails closed. Non-Q8
 // sources (BF16/F32) are unaffected by this flag.
bool allow_lossy_requant{false};
    // PR-9A: balanced_groups planner policy (Qwen4 always enables it; group_id
    // is the layer, MTP is its own group) plus the dynamic reserve fraction
    // and hot-expert pins loaded from an expert profile.
    float dynamic_resident_ratio{0.0f};
    // PR-9B: bounded parallel factory production (0 = serial, no cap).
    uint64_t factory_inflight_bytes_limit{0u};
    // PR-9C: optional packed-content host cache bytes (0 = disabled). When
    // enabled, materialized factory payloads are released after upload.
    uint64_t host_content_cache_bytes{0u};
    // PR-9A: hot-expert pins (from an expert profile) selected at schedule
    // time; layer == kQwen4GlobalLayer&&is_mtp selects the MTP channel.
    luisa::vector<Qwen4ExpertPin> pinned_experts;
    // PR-9A: canonical profile hit table (trunk layers then optional MTP
    // layer; same order as Qwen4ExpertProfile::hits). When non-empty the store
    // sizes and applies the hot pin prefix itself (plan_hot_expert_pins).
    luisa::vector<uint64_t> profile_hits;
    // PR-9A: profile-guided mode (balanced preallocation + reserve + one
    // maximum wave). When true and dynamic_resident_ratio is 0, the planner
    // uses the documented default of 0.25.
    bool profile_guided_residency{false};
    // PR-10A: opt-in dedicated upload stream + readiness events.
    bool enable_async_prefetch{false};
    [[nodiscard]] Status validate() const noexcept;
};

struct Qwen4NgramConfig {
    Qwen4NgramMode mode{Qwen4NgramMode::host_fiber};
    // Expected on-disk table format (validated against the actual tensor).
    Qwen4PleFormat ple_format{Qwen4PleFormat::bf16};
    // --ple <path>: standalone table file overriding/skipping split 2.
    luisa::string ple_override_path;
    uint32_t worker_count{0};// 0 = auto: clamp(hardware_threads / 2, 2, 8)
    // Plan 02 host-mode knobs.
    // Below this many gather work items (tokens * 16) the host lookup runs
    // inline on the calling thread instead of kicking off fiber tasks
    // (hot-RAM single-token decode takes < 2 us; fiber kickoff would dominate).
    uint32_t fiber_min_work_items{64u};
    // false: keep the GgufReader's read-only mmap (zero copy, OS page cache);
    // true: lock the whole table into an owned host RAM vector (fail closed on
    // allocation failure). Ignored for mock checkpoints (always owned).
    bool host_preload_ram{false};
    // true: kick the fiber gather off asynchronously inside begin_lookup so it
    // overlaps Layer-0 GPU work; false: gather inline in begin_lookup.
    bool host_async_overlap{true};
    // Plan 02 device-mode knobs.
    // Maximum bytes of one table shard buffer (uniform, row-aligned). Small
    // values (e.g. 16 KiB in tests) force a multi-shard BindlessArray.
    uint64_t device_max_shard_bytes{1ull << 30};
    // 0 = query device.query("total_memory") when available (85% cap);
    // nonzero = strict upper bound for the device table VRAM fail-closed check.
    uint64_t device_vram_budget_bytes{0u};
};

// Plan 06 roadmap hooks (Track A/E/F). All default to off; setting one never
// changes numerics, only scheduling/fusion behavior of later plans.
struct Qwen4OptimizationCaps {
    uint64_t host_hot_cache_rows{0};        // Track F: hot PLE row cache capacity
    bool enable_prefill_ngram_dedup{false}; // Track F: dedup n-gram rows in prefill
    bool w4_routed_experts{false};          // Track B: force W4A16 routed experts
    bool enable_async_prefetch{false};      // Track A: dual-stream expert prefetch
    bool enable_cuda_graphs{false};         // Track C: CUDA graph capture
    bool enable_continuous_batching{false}; // Track E
};

struct Qwen4EngineOptions {
    luisa::string model_path;
    Qwen4KernelMode kernel_mode{Qwen4KernelMode::dsl};
    Qwen4WeightConfig weights;
    Qwen4NgramConfig ngram;
    Qwen4OptimizationCaps caps;
    bool enable_mtp{false};
    bool allow_vision_ignore{true};
    uint32_t max_context{0};// 0 = min(native, engine default)
};

// ---------------------------------------------------------------------------
// Host matrix <-> storage ABI codecs.
// `values` is a row-major [n, k] FP32 matrix (row stride k = cols). words_out
// receives the packed uint32 words, scales_out the FP32 scales (empty span for
// BF16). Group semantics: fp8_e4m3 fixed 64 (ceil groups, ragged tail
// allowed), q8_0 fixed 32 (k % 32 == 0), w4_a16 `group` in {32, 64, 128}
// (k % group == 0). BF16 ignores `group` and scales_out must be empty.
// Everything fails closed (invalid_argument) on shape/geometry mismatch or
// non-finite input; nothing is partially written on failure.
// ---------------------------------------------------------------------------
[[nodiscard]] Status qwen4_pack_matrix_f32(luisa::span<const float> values, uint64_t k, uint64_t n,
                                           Qwen4WeightFormat format, uint32_t group,
                                           luisa::span<uint32_t> words_out,
                                           luisa::span<float> scales_out) noexcept;
[[nodiscard]] Status qwen4_dequant_matrix_f32(luisa::span<const uint32_t> words,
                                              luisa::span<const float> scales, uint64_t k, uint64_t n,
                                              Qwen4WeightFormat format, uint32_t group,
                                              luisa::span<float> out) noexcept;

}// namespace luisa::qwen4
