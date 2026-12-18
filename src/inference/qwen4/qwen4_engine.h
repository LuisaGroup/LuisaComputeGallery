#pragma once
// Qwen4-35B-A3B engine layer -- end-to-end Qwen4Engine (Plan 04A).
//
// Qwen4Engine owns ONE complete single-sequence Qwen4 forward pass:
//
//   embed_replicate4 -> per-layer [PLE (layer == geometry.ple_layer)] ->
//   attn HC pre-mix -> GDN xor QSA sequence mixing -> attn HC post-inject ->
//   MoE HC pre-mix -> MoE (router + offloaded routed-expert waves + shared
//   expert) -> MoE HC post-inject -> final HC mixer -> untied LM head.
//
// Rule compliance:
//  * Rule 1: ONLY routed MoE experts are offloaded (Qwen4WeightStore /
//    ReadOnlyBufferManager); every other weight is Persistent. The MoE block
//    implements the Plan 01 section 3.4 expert-wave protocol: resident-first
// wave ordering, atomic acquire_expert_wave(), the wave's commands are
// submitted BEFORE the ExpertWaveGuard is destroyed, the guard records the
// wave reader fence right after that submit (mark_submitted()), and the host
// permutation staging is never overwritten while an upload is in flight. R1
// (disable_offload) consumes router IDs on device with no router D2H; R2
// resolves the compact router download by an event wait.
//  * Rule 2: both Qwen4NgramMode::host_fiber (default; begin_lookup() kicks
//    the fiber gather BEFORE Layer 0 is recorded so the gather overlaps the
//    Layer-0 GPU work, and the Layer-0 command list is submitted before
//    finish_and_materialize() waits on the fiber counter) and
//    Qwen4NgramMode::device_shader are driven through Qwen4PleNgramProvider.
//  * Rule 4: all operators go through Qwen4BackendOps, so both
//    Qwen4KernelMode::dsl (dx / vk / cuda) and Qwen4KernelMode::cuda_nvrtc
//    (CUDA only, fail-closed elsewhere) run the identical pipeline.
//  * Rule 5: QWEN4_BENCH_* stubs sit at every bottleneck B1-B13; the engine
//    compiles and runs identically with QWEN4_ENABLE_BENCHMARK 0 and 1.
//
// The FP64 CPU reference oracle (Qwen4MockRefSession / ref_qwen4_mock_forward)
// replays the exact same pipeline over a Qwen4MockCheckpoint in double
// precision so the end-to-end tests can prove bit-level behavioral correctness
// of the device engine on synthetic weights.
//
// Library code never throws and never uses RTTI. Ordinary failures are
// reported as Status.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/event.h>
#include <luisa/runtime/stream.h>
#include <luisa/backends/ext/cuda/cuda_graph_ext.h>

#include "inference/qwen4/qwen4_backend_ops.h"
#include "inference/qwen4/qwen4_benchmark.h"
#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_expert_directory.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/qwen4/qwen4_ngram.h"
#include "inference/qwen4/qwen4_state.h"
#include "inference/qwen4/qwen4_weights.h"
#include "inference/common/backend_caps.h"
#include "inference/common/sampling.h"// QwenSampleOptions / qwen_argmax / qwen_sample
#include "inference/common/kv_cache_layout.h"

namespace luisa::qwen4 {

// ---------------------------------------------------------------------------
// Creation / info contracts.
// ---------------------------------------------------------------------------
struct Qwen4EngineCreateInfo {
    Qwen4EngineOptions options;
    Qwen4NormConvention norm_convention{Qwen4NormConvention::one_plus_w};
    luisa::qwen::QwenKvDType kv_dtype{luisa::qwen::QwenKvDType::f32};
    // Default chunk size of chunked prefill; also bounds every activation
    // arena (all working buffers are sized for this many rows).
    uint32_t max_prefill_chunk{64u};
    // QSA indexer query-chunk bound (scratch sizing); must be >=
    // max_prefill_chunk in this MVP (one forward call never exceeds it).
    uint32_t qsa_query_chunk{64u};
    Qwen4BenchTimingMode bench_mode{Qwen4BenchTimingMode::async_phase};
};

struct Qwen4EngineInfo {
    luisa::string backend_name;
    Qwen4KernelMode kernel_mode{Qwen4KernelMode::dsl};
    Qwen4NgramMode ngram_mode{Qwen4NgramMode::host_fiber};
    Qwen4WeightFormat weight_format{Qwen4WeightFormat::bf16};
    Qwen4PleFormat ple_format{Qwen4PleFormat::bf16};
    Qwen4Geometry geometry{};
    uint32_t max_context{0};
    uint32_t max_prefill_chunk{0};
    uint32_t max_wave_experts{0};
    bool enable_mtp{false};
    double startup_ms{0.0};
    double jit_compile_ms{0.0};
    luisa::qwen::QwenBackendCaps caps;
};

struct Qwen4ForwardOptions {
    bool compute_logits{true}; // false during MTP rollback replay
    // false: only the last row's logits [1, vocab]; true: all T rows
    // [T, vocab] (MTP verify).
    bool all_row_logits{false};
    // PR-3B: greedy-only mode. When true, the final LM head is computed by the
    // split-vocab fused LM-head/argmax pair (or packed_gemv + checked argmax as
    // the geometry fallback) on the LAST row (or all rows when all_row_logits
    // is true) and the host logits vector is NOT materialized; the result
    // (token_id, nan_flag) per row is read through greedy_result(). compute_logits
    // stays true so the LM head still runs.
    bool greedy_argmax{false};
    // true: copy the pre-final-mixer hidden states X [T, C*H] into
    // out_pre_final_hidden (MTP draft input).
    bool capture_pre_final_hidden{false};
    compute::BufferView<float> out_pre_final_hidden{};// optional device dst [T, C*H]
    Qwen4BenchPhase bench_phase{Qwen4BenchPhase::prefill};
    uint64_t bench_step_idx{0};
};

// PR-3B: result of a checked greedy forward (one entry per argmax row).
struct Qwen4GreedyResult {
    uint32_t token_id{0u};
    uint32_t nan_flag{0u};
};

class Qwen4Engine {
public:
    struct Deleter {
        void operator()(Qwen4Engine *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4Engine, Deleter>;

    // Build the whole engine from a validated checkpoint. Both factories are
    // strictly fail-closed (no silent mode/format/backend fallbacks) and
    // synchronize the stream before returning.
    [[nodiscard]] static Result<Ptr> create_from_gguf(compute::Device &device,
                                                      compute::Stream &stream,
                                                      const GgufSplitSet &gguf,
                                                      const Qwen4Model &model,
                                                      const Qwen4EngineCreateInfo &info) noexcept;
    [[nodiscard]] static Result<Ptr> create_from_mock(compute::Device &device,
                                                      compute::Stream &stream,
                                                      const Qwen4MockCheckpoint &mock,
                                                      const Qwen4EngineCreateInfo &info) noexcept;
    ~Qwen4Engine() noexcept;
    Qwen4Engine(const Qwen4Engine &) = delete;
    Qwen4Engine &operator=(const Qwen4Engine &) = delete;

    // New-session reset: zero every state buffer, reset the QSA cache AND
    // reinstall the checkpoint's PLE predecessor history (the state's own
    // reset() only knows the geometry-default hash params, so the engine
    // re-applies qwen4_ple_initial_history(_hash_params) explicitly).
    [[nodiscard]] Status reset() noexcept;

    // One forward pass over tokens (1 <= T <= max_prefill_chunk). When
    // host_logits_out is non-null (requires compute_logits) it receives
    // [M_logits, vocab] FP32 logits (M_logits == 1, or T with all_row_logits).
    [[nodiscard]] Status forward_tokens(luisa::span<const uint32_t> tokens,
                                        const Qwen4ForwardOptions &fwd_opts,
                                        luisa::vector<float> *host_logits_out = nullptr) noexcept;
    // Chunked prefill: splits prompt_tokens into <= max_prefill_chunk pieces;
    // every chunk but the last skips the LM head. last_logits_out (optional)
    // receives the final chunk's last-row logits [1, vocab];
    // out_last_pre_final_hidden (optional) receives the final chunk's
    // pre-final-mixer hidden states [T_last, C*H].
    [[nodiscard]] Status prefill(luisa::span<const uint32_t> prompt_tokens,
                                 luisa::vector<float> *last_logits_out = nullptr,
                                 compute::BufferView<float> out_last_pre_final_hidden = {}) noexcept;
    // One decode step (T == 1).
    [[nodiscard]] Status decode(uint32_t token_id, luisa::vector<float> *logits_out = nullptr,
                                compute::BufferView<float> out_pre_final_hidden = {}) noexcept;
    // Host sampler over downloaded logits (reuses qwen_argmax / qwen_sample).
    [[nodiscard]] Result<uint32_t>
    sample_next_token(luisa::span<const float> logits, const luisa::qwen::QwenSampleOptions &opts,
                      uint64_t step_index) const noexcept;

    // PR-3B greedy wrappers: run one prefill (chunked; argmax on the last
    // chunk's last row) or one decode step with the checked device argmax and
    // return ONLY (token_id, nan_flag) -- no full-vocabulary logits D2H. A
    // nonzero nan_flag returns invalid_argument and no token (never a
    // fabricated token). Greedy parity with the full-logits path is exact
    // (same dot-product order and lowest-index tie-break).
    [[nodiscard]] Result<Qwen4GreedyResult> prefill_greedy(luisa::span<const uint32_t> prompt_tokens) noexcept;
    [[nodiscard]] Result<Qwen4GreedyResult> decode_greedy(uint32_t token_id) noexcept;

    // PR-8: CUDA graph eligibility (see plan 02 section 4). Gives a status
    // when enable_cuda_graphs was requested but the configuration is
    // unsupported (cuda_nvrtc / non-CUDA / R2 offload / missing CudaGraphExt /
    // failed instantiate probe / FP8 KV cache / non-fused QSA ingest /
    // qsa_top_k_blocks > 512 / qsa_idx_q_heads > 4); sync_per_kernel is a
    // deliberate bypass, not an error, and reports graph_reason =
    // "sync_per_kernel". Static unsupported checks run before the bypass.
    //   graph_reason values: "disabled" (flag off), "sync_per_kernel",
    //   "direct" (supported but not yet captured / prefill / reset),
    //   "graph_replay" (last forward replayed captured graphs), or an
    //   unsupported explanation.
    [[nodiscard]] Status graph_request_validation() const noexcept;
    [[nodiscard]] bool graph_replay_active() const noexcept { return _graph_active; }
    [[nodiscard]] uint32_t last_forward_graph_segments() const noexcept { return _last_graph_segments; }
    [[nodiscard]] const luisa::string &graph_reason() const noexcept { return _graph_reason; }
    // Explicit graph teardown: synchronizes the stream BEFORE destroying the
    // executable graphs (CudaGraphExt requirement) and before any referenced
    // buffer/shader dies. Idempotent; called by reset() and the destructor.
    void teardown_graphs() noexcept;
    // For tests: whether a graph was actually captured (execs live).
    [[nodiscard]] bool graphs_captured() const noexcept { return static_cast<bool>(_graph_seg_a_exec) || static_cast<bool>(_graph_seg_b_exec); }

    // Plan 05 memory accounting: every field populated from real counters.
    [[nodiscard]] Qwen4MemSnapshot memory_snapshot() const noexcept;
    // Called by Qwen4MtpExecutor to report its live VRAM footprint (MTP QSA
    // cache + activation buffers + transactional snapshots).
    void set_mtp_state_bytes(uint64_t bytes) noexcept { _mtp_state_bytes = bytes; }

    // ---- accessors (Qwen4MtpExecutor & tests) --------------------------------
    [[nodiscard]] compute::Device &device() noexcept { return _device; }
    [[nodiscard]] compute::Stream &stream() noexcept { return _stream; }
    [[nodiscard]] const Qwen4Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] const Qwen4PleHashParams &hash_params() const noexcept { return _hash_params; }
    [[nodiscard]] Qwen4NormConvention norm_convention() const noexcept { return _norm_convention; }
    [[nodiscard]] Qwen4WeightStore *weights() noexcept { return _weights.get(); }
    [[nodiscard]] const Qwen4WeightStore *weights() const noexcept { return _weights.get(); }
    [[nodiscard]] Qwen4BackendOps *backend_ops() noexcept { return _ops.get(); }
    // PR-6A: the expert device directory (one bindless slot + CUDA address per
    // routed expert blob; built once in create() after the weight schedule).
    [[nodiscard]] Qwen4ExpertDirectory *expert_directory() noexcept { return _directory.get(); }
    [[nodiscard]] const Qwen4ExpertDirectory *expert_directory() const noexcept { return _directory.get(); }
    [[nodiscard]] Qwen4PleNgramProvider *ngram() noexcept { return _ngram.get(); }
    [[nodiscard]] Qwen4SequenceState *state() noexcept { return _state.get(); }
    [[nodiscard]] const Qwen4EngineInfo &info() const noexcept { return _info; }
    [[nodiscard]] uint32_t max_prefill_chunk() const noexcept { return _max_prefill_chunk; }
    [[nodiscard]] uint32_t max_context() const noexcept { return _max_context; }
    // Device logits of the last forward: [1, vocab] or [T, vocab] FP32.
    [[nodiscard]] compute::BufferView<float> logits_device_view() const noexcept {
        return _logits_dev.view(0, static_cast<size_t>(_last_logits_rows) * _geometry.vocab_size);
    }
    // PR-3B: checked greedy result of the last forward that requested
    // greedy_argmax (one row for decode/prefill, T rows for all_row_logits).
    [[nodiscard]] uint32_t last_greedy_rows() const noexcept { return _last_greedy_rows; }
    [[nodiscard]] const Qwen4GreedyResult *last_greedy_result(uint32_t row = 0u) const noexcept {
        return row < _last_greedy_results.size() ? &_last_greedy_results[row] : nullptr;
    }
#if QWEN4_ENABLE_BENCHMARK
    [[nodiscard]] const Qwen4BenchContext &bench_context() const noexcept { return _bench; }
    [[nodiscard]] Qwen4BenchContext &bench_context() noexcept { return _bench; }
#endif

private:
    Qwen4Engine(compute::Device &device, compute::Stream &stream) noexcept
        : _device(device), _stream(stream) {}

    [[nodiscard]] static Result<Ptr> _create(compute::Device &device, compute::Stream &stream,
                                             const Qwen4Geometry &geometry,
                                             const Qwen4PleHashParams &hash_params,
                                             bool has_mtp, const Qwen4EngineCreateInfo &info,
                                             const Qwen4MockCheckpoint *mock,
                                             const GgufSplitSet *gguf,
                                             const Qwen4Model *model) noexcept;
    [[nodiscard]] Status _allocate_arena() noexcept;
    [[nodiscard]] const Qwen4PersistentTensor *_persistent(Qwen4TensorRole role,
                                                           uint32_t layer) const noexcept;
    // Fail-closed fetch of a required persistent tensor.
    [[nodiscard]] Status _need(Qwen4TensorRole role, uint32_t layer,
                               const Qwen4PersistentTensor *&out) const noexcept;
    // The tensor's scales view, or the 1-element dummy when the format stores
    // no scales (bf16): every kernel binds a valid buffer even when the scale
    // path is never read.
    [[nodiscard]] compute::BufferView<float> _scales_or_dummy(
        const Qwen4PersistentTensor &t) const noexcept;
    [[nodiscard]] compute::BufferView<float> _view_or_dummy(
        compute::BufferView<float> v) const noexcept;
    // packed_gemv for M <= 8, packed_gemm otherwise.
    [[nodiscard]] Status _project(compute::CommandList &cmd, compute::BufferView<float> x,
                                  const Qwen4PersistentTensor &w, compute::BufferView<float> y,
                                  uint32_t M, uint32_t N, uint32_t K) noexcept;
    // PR-4B: projection + explicit HC-inject epilogue (packed_gemv for M <= 8,
    // packed_gemm otherwise). N must equal the hidden width of X_inout.
    [[nodiscard]] Status _project_hc_inject(compute::CommandList &cmd,
                                            compute::BufferView<float> x,
                                            const Qwen4PersistentTensor &w,
                                            compute::BufferView<float> inj,
                                            compute::BufferView<float> X_inout,
                                            compute::BufferView<float> block_out, uint32_t M,
                                            uint32_t N, uint32_t K, uint32_t C,
                                            bool write_block_out) noexcept;
    [[nodiscard]] Status _hc_pre_mix(compute::CommandList &cmd, uint32_t layer,
                                     Qwen4TensorRole norm_role, Qwen4TensorRole down_role,
                                     Qwen4TensorRole up_role, Qwen4TensorRole inject_role,
                                     uint32_t T) noexcept;
    // PR-5A: final HC mixer (no inject), shared by the greedy and non-greedy
    // LM-head branches; writes _final_h_buf [T, H].
    [[nodiscard]] Status _final_hc_mixer(compute::CommandList &cmd, uint32_t T) noexcept;
    // PR-5A: whether the fused pre-mix path is pack-aligned for this geometry.
    [[nodiscard]] bool _hc_pre_mix_fused_supported(uint32_t C, uint32_t H, uint32_t B) const noexcept;
    // PR-5B: fused QSA ingest requires head_dim <= 256 and head_dim % 32 == 0
    // (the warp-cooperative norm covers one head per warp).
    [[nodiscard]] bool _qsa_fused_ingest_supported() const noexcept;
    // PR-6A: the two-kernel grouped routed MoE requires the expert directory
    // and pack-aligned H and I (plus the format's group alignment).
    [[nodiscard]] bool _grouped_moe_supported() const noexcept;
    // PR-6B: the fused shared-expert pair requires pack-aligned H and Is.
    [[nodiscard]] bool _shared_expert_fused_supported() const noexcept;
    // PR-5B: grow the split-attention partial buffers for `rows` x `chunks` x D.
    [[nodiscard]] Status _ensure_qsa_split_buffers(uint64_t rows, uint32_t chunks,
                                                   uint32_t head_dim) noexcept;
public:
    // PR-5A measurement knob: select the two-launch hc_norm_down_silu
    // candidate (true) or the three-launch baseline (false). Default chosen
    // from the measured A/B result; both are parity-safe.
    void set_hc_pre_mix_two_launch(bool enabled) noexcept { _hc_pre_mix_two_launch = enabled; }
    [[nodiscard]] bool hc_pre_mix_two_launch() const noexcept { return _hc_pre_mix_two_launch; }
    // PR-5A: whether the fused pre-mix operators cover this engine geometry
    // (shared with the MTP draft so both use the same realization).
    [[nodiscard]] bool hc_pre_mix_fused_supported() const noexcept {
        return _hc_pre_mix_fused_supported(_geometry.hc_streams, _geometry.hidden_size,
                                           _geometry.hc_bottleneck);
    }
    // PR-5B measurement knob: 0 = single-launch qsa_sparse_attn; nonzero =
    // split-selected-key chunks of that many keys (partial + merge).
    void set_qsa_split_attn_chunk(uint32_t chunk_keys) noexcept {
        _qsa_split_attn_chunk = chunk_keys;
    }
    [[nodiscard]] uint32_t qsa_split_attn_chunk() const noexcept { return _qsa_split_attn_chunk; }
    [[nodiscard]] bool qsa_fused_ingest_supported() const noexcept {
        return _qsa_fused_ingest_supported();
    }
    // PR-6A/6B: whether the grouped routed-MoE and fused shared-expert
    // operators cover this engine geometry (shared with the MTP draft so both
    // use the same realization).
    [[nodiscard]] bool grouped_moe_supported() const noexcept { return _grouped_moe_supported(); }
    // PR-6A admission: R1 (unfiltered grouped MoE with no router D2H) is legal
    // only when offload is disabled (every routed expert is Persistent).
    [[nodiscard]] bool grouped_moe_r1() const noexcept { return !_offload_enabled; }
    // PR-7A: cumulative count of compact router-index D2H downloads (engine
    // layers; the MTP draft reports its own through Qwen4MtpDraft). R1
    // (grouped && disable_offload) must leave this at zero.
    [[nodiscard]] uint64_t router_download_count() const noexcept { return _router_download_count; }
    [[nodiscard]] bool shared_expert_fused_supported() const noexcept {
        return _shared_expert_fused_supported();
    }
private:
    // PR-5A: execute norm+down+SiLU+up+mix(+inject) through the fused kernels.
    // inject == nullptr selects the no-inject final-mixer form.
    [[nodiscard]] Status _hc_pre_mix_run(compute::CommandList &cmd,
                                         compute::BufferView<float> X,
                                         const Qwen4PersistentTensor &norm,
                                         const Qwen4PersistentTensor &down,
                                         const Qwen4PersistentTensor &up,
                                         const Qwen4PersistentTensor *inject,
                                         compute::BufferView<float> block_in_out,
                                         compute::BufferView<float> inj_out,
                                         uint32_t T) noexcept;
    [[nodiscard]] Status _gdn_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                    uint32_t pos0) noexcept;
    [[nodiscard]] Status _qsa_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                    uint32_t pos0) noexcept;
    [[nodiscard]] Status _moe_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                    uint64_t step_idx) noexcept;

    // ---- PR-8 CUDA graph helpers -------------------------------------------
    [[nodiscard]] Status _validate_graph_request() noexcept;
    [[nodiscard]] Status _probe_cuda_graph() noexcept;
    // Records the host-side-free pieces of one T == 1 decode into `cmd`:
    // embed (segment A), layers [0, ple_layer), PLE downstream + layers
    // [ple_layer, N) + final head + device mirror advance (segment B).
    [[nodiscard]] Status _record_embed_only(compute::CommandList &cmd) noexcept;
    [[nodiscard]] Status _record_layer_t1(compute::CommandList &cmd, uint32_t layer,
                                          uint32_t pos0) noexcept;
    [[nodiscard]] Status _record_final_head_t1(compute::CommandList &cmd, bool greedy,
                                               bool want_logits) noexcept;
    [[nodiscard]] Status _prepare_graph_head_buffers(bool greedy, bool want_logits) noexcept;
    [[nodiscard]] Status _capture_segment_a() noexcept;
    [[nodiscard]] Status _capture_segment_b(bool greedy, bool want_logits) noexcept;
    [[nodiscard]] Status _forward_decode_graph(uint32_t token_id,
                                               const Qwen4ForwardOptions &fwd_opts,
                                               luisa::vector<float> *host_logits_out) noexcept;
    void _sync_mirror_to_host_pos() noexcept;

    // ---- immutable configuration --------------------------------------------
    compute::Device &_device;
    compute::Stream &_stream;
    Qwen4Geometry _geometry{};
    Qwen4PleHashParams _hash_params{};
    Qwen4NormConvention _norm_convention{Qwen4NormConvention::one_plus_w};
    Qwen4EngineInfo _info{};
    uint32_t _max_context{0};
    uint32_t _max_prefill_chunk{64u};
    uint32_t _qsa_row_stride{0};   // top_k_blocks*block_size + block_size + 1
    uint32_t _qsa_max_selected{0}; // top_k_blocks*block_size + block_size
    uint32_t _qsa_score_stride{0}; // max blocks per query at max_context
    uint32_t _qsa_score_rows{0};   // max(max_prefill_chunk, qsa_query_chunk)

    // ---- subsystems -----------------------------------------------------------
    Qwen4BackendOps::Ptr _ops{};
    Qwen4WeightStore::Ptr _weights{};
    // PR-6A: expert device directory (built after _weights; PR-6A). Declared
    // after _weights so it is destroyed BEFORE the weight store/manager its
    // bindless slots reference.
    Qwen4ExpertDirectory::Ptr _directory{};
    Qwen4PleNgramProvider::Ptr _ngram{};
    Qwen4SequenceState::Ptr _state{};

    // ---- activation arena (all sized by _max_prefill_chunk) -------------------
    // ONE owning transient allocation. Every phase-disjoint scratch buffer
    // below is a BufferView into it (256-byte aligned phase offsets, dead-stage
    // reuse inside the GDN / QSA / MoE phases; see _allocate_arena()).
    compute::Buffer<float> _scratch_arena{};
    compute::BufferView<uint32_t> _token_ids_dev{}; // Phase E: [T]
    luisa::vector<uint32_t> _token_ids_host; // alive until the final submit+sync
    compute::Buffer<float> _x_buf{};         // [T, C*H] residual stream (persistent)
    compute::BufferView<float> _norm_x_buf{};    // [T, C*H]  (phase A)
    compute::BufferView<float> _hc_r_buf{};      // [T, B]    (phase A)
    compute::BufferView<float> _hc_up_buf{};     // [T, C*H]  (phase A)
    compute::BufferView<float> _hc_inj_raw_buf{};// [T, C]    (phase A)
    compute::Buffer<float> _hc_inj_buf{};    // [T, C] (persistent)
    compute::Buffer<float> _block_in_buf{};  // [T, H] (persistent)
    compute::Buffer<float> _block_out_buf{}; // [T, H] (persistent)
    // PLE (phase P).
    compute::BufferView<float> _ple_embed_buf{}; // [T, ple_embed_dim]
    compute::BufferView<float> _ple_k_buf{};     // [T, C*H]
    compute::BufferView<float> _ple_v_buf{};     // [T, H]
    compute::BufferView<float> _ple_gv_buf{};    // [T, C*H]
    // GDN (phase G: persistent part + two dead-stage aliased stages).
    compute::BufferView<float> _gdn_qkv_buf{};   // [T, qkv_dim]      stage G1
    compute::BufferView<float> _gdn_z_buf{};     // [T, v_dim]        persistent G
    compute::BufferView<float> _gdn_b_buf{};     // [T, v_heads]      stage G1
    compute::BufferView<float> _gdn_a_buf{};     // [T, v_heads]      stage G1
    compute::BufferView<float> _gdn_q_buf{};     // [T, q_dim]        persistent G
    compute::BufferView<float> _gdn_k_buf{};     // [T, k_dim]        persistent G
    compute::BufferView<float> _gdn_v_buf{};     // [T, v_dim]        persistent G
    compute::BufferView<float> _gdn_beta_buf{};  // [T, v_heads]      persistent G
    compute::BufferView<float> _gdn_g_buf{};     // [T, v_heads]      persistent G
    compute::BufferView<float> _gdn_attn_out{};  // [T, v_dim]        persistent G
    compute::BufferView<float> _gdn_normed{};    // [T, v_dim]        stage G2
    compute::BufferView<float> _gdn_ring_scratch{};  // [(K-1)*qkv_dim] stage G1
    compute::BufferView<float> _gdn_w_scratch{};     // [T, v_dim] (chunk64) stage G2
    compute::BufferView<float> _gdn_vnew_scratch{};  // [T, v_dim] (chunk64) stage G2
    // QSA (phase Q: persistent part + two dead-stage aliased stages).
    compute::BufferView<float> _qsa_q_gate_buf{};    // [T, 2*q_dim]  stage Q1
    compute::BufferView<float> _qsa_k_raw_buf{};     // [T, kv_dim]   stage Q1
    compute::BufferView<float> _qsa_v_in_buf{};      // [T, kv_dim]   persistent Q
    compute::BufferView<float> _qsa_idx_qk_buf{};    // [T, idx_dim]  stage Q1
    compute::BufferView<float> _qsa_q_buf{};         // [T, q_dim]    persistent Q
    compute::BufferView<float> _qsa_gate_buf{};      // [T, q_dim]    persistent Q
    compute::BufferView<float> _qsa_k_rot_buf{};     // [T, kv_dim]   persistent Q
    compute::BufferView<float> _qsa_idx_q_buf{};     // [T, idx_q_heads*idx_head_dim] persistent Q
    compute::BufferView<float> _qsa_idx_raw_k_buf{}; // [T, idx_head_dim]            persistent Q
    compute::BufferView<float> _qsa_scores_scratch{};// [qscore_rows, score_stride]  stage Q2
    compute::BufferView<int> _qsa_selected_buf{};    // [T, row_stride]              stage Q2
    compute::BufferView<float> _qsa_attn_out{};      // [T, q_dim]                   stage Q2
    // MoE (phase M: persistent part + two dead-stage aliased stages).
    compute::BufferView<float> _router_logits{};     // [T, E]           stage M1
    compute::BufferView<uint32_t> _router_indices{}; // [T, K]           stage M1
    compute::BufferView<float> _router_weights{};    // [T, K]           persistent M
    compute::BufferView<float> _shared_gate_buf{};   // [T, Is]          stage M1
    compute::BufferView<float> _shared_up_buf{};     // [T, Is]          stage M1
    compute::BufferView<float> _shared_act_buf{};    // [T, Is]          stage M1
    compute::BufferView<float> _shared_out{};        // [T, H]           persistent M
    compute::BufferView<float> _shared_gate_logit{}; // [T, 1]           persistent M
    compute::BufferView<float> _moe_x_grouped{};     // [T*K, H]         stage M2
    compute::BufferView<float> _moe_y_grouped{};     // [T*K, H]         stage M2
    compute::BufferView<float> _moe_gate_up_scratch{};// [T, 2I]         stage M2
    compute::BufferView<float> _moe_act_scratch{};   // [T, I]           stage M2
    compute::BufferView<float> _moe_slot_outs{};     // [T, K, H]        stage M2
    compute::BufferView<uint32_t> _wave_token_perm_dev{}; // [T*K]        stage M2
    compute::BufferView<uint32_t> _wave_slot_ids_dev{};   // [T*K]        stage M2
    // PR-6A grouped MoE scratch (aliased into stage M2, sized T*K*I; C10).
    compute::BufferView<float> _moe_grouped_act{};       // [T*K, I]     stage M2
    compute::BufferView<uint32_t> _wave_ids_dev{};       // [T*K]        stage M2 (current wave ids)
    // Final mixer / LM head.
    compute::BufferView<float> _final_h_buf{};   // [T, H] (phase A)
    // [logits_dev_rows, vocab]: allocated for ONE row up front and grown on
    // demand by forward_tokens (MTP verify needs all T rows).
    compute::Buffer<float> _logits_dev{};
    uint32_t _logits_dev_rows{1u}; // rows currently allocated in _logits_dev
    uint32_t _last_logits_rows{0};
    // PR-3B greedy-device storage: (token_id, nan_flag) per argmax row, the
    // split-vocab candidates, and a 1-element checked-argmax scratch. These
    // are allocated once (one row up front; the candidate buffers are sized
    // for the largest LM head tile count on demand).
    compute::Buffer<uint32_t> _greedy_id_dev{};
    compute::Buffer<uint32_t> _greedy_nan_dev{};
    compute::Buffer<float> _greedy_cand_v{};
    compute::Buffer<uint32_t> _greedy_cand_i{};
    compute::Buffer<uint32_t> _greedy_cand_n{};
    uint32_t _greedy_cand_tiles{0u};
    uint32_t _greedy_cand_rows{0u};
    compute::Buffer<float> _greedy_tmp_logits{};
    compute::Buffer<uint32_t> _greedy_tmp_id{};
    compute::Buffer<uint32_t> _greedy_tmp_nan{};
    uint32_t _last_greedy_rows{0u};
    luisa::vector<Qwen4GreedyResult> _last_greedy_results;
    luisa::vector<uint32_t> _host_greedy_ids;
    luisa::vector<uint32_t> _host_greedy_nans;
    // 1-element float buffer bound wherever a kernel requires a valid scales
    // view but the format stores none (bf16).
    compute::Buffer<float> _dummy_f32{};
    bool _offload_enabled{true};
    // PR-5A: measurement knob selecting the two-launch hc_norm_down_silu
    // candidate over the three-launch baseline. Both are parity-safe; the
    // measured A/B (benchmark_qwen4 arm_hc_pre_mix, cuda/bf16/fp8/q8, T=1/16)
    // showed the two-launch candidate faster at every measured point, so it
    // is the default. The three-launch baseline remains reachable via
    // set_hc_pre_mix_two_launch(false).
    bool _hc_pre_mix_two_launch{true};
    // PR-5B: 0 = single-launch sparse attention; nonzero = split chunks of
    // that many selected keys (long-context guard; off by default until the
    // benchmark A/B selects a threshold).
    uint32_t _qsa_split_attn_chunk{0u};
    compute::Buffer<float> _qsa_split_m{};
    compute::Buffer<float> _qsa_split_l{};
    compute::Buffer<float> _qsa_split_acc{};
    uint64_t _qsa_split_rows{0u};
    uint32_t _qsa_split_chunks{0u};
    uint32_t _qsa_split_dim{0u};
    uint64_t _mtp_state_bytes{0};
    mutable uint64_t _vram_peak_tracked{0};

    // Host MoE wave staging (R2 only; sized in _allocate_arena only when
    // _offload_enabled or grouped MoE is unavailable, so R1 performs ZERO
    // host routing-staging allocations). Synchronized before every reuse.
    luisa::vector<uint32_t> _host_router_indices; // [T*K]
    luisa::vector<uint32_t> _host_wave_token_perm;
    luisa::vector<uint32_t> _host_wave_slot_ids;
    // PR-6A: current acquired wave's unique expert ids (host staging for the
    // grouped wave filter; reused every wave, never overwritten while in flight).
    luisa::vector<uint32_t> _host_wave_ids;
    // Per-layer host expert grouping (counting sort, O(T*K) per layer instead
    // of O(|views| * T * K)); pre-sized/reserved in _allocate_arena().
    luisa::vector<uint32_t> _host_expert_counts;  // [E]    assignments per expert
    luisa::vector<uint32_t> _host_expert_begin;   // [E+1]  bucket prefix sums
    luisa::vector<uint32_t> _host_expert_cursor;  // [E]    scatter cursors
    luisa::vector<uint32_t> _host_unique_experts; // <= E   resident-first wave order
    luisa::vector<uint32_t> _host_expert_offset;  // <= E   per-wave view offsets
    luisa::vector<uint32_t> _host_sorted_tokens;  // [T*K]  bucket-sorted token ids
    luisa::vector<uint32_t> _host_sorted_slots;   // [T*K]  matching slot ids

    // PR-7B: one event per engine for the compact router copy wait (R2 only;
    // R1 records no router D2H at all). Signaled on the main stream right
    // after the copy's commit and synchronized instead of a full-stream wait.
    compute::Event _router_copy_event{};
    uint64_t _router_download_count{0};
    // ---- PR-8 CUDA graph state ----------------------------------------------
    // Allocated ONLY when enable_cuda_graphs was requested (flag off adds no
    // buffer, no graph handle and no launch).
    compute::CudaGraphExt *_graph_ext{nullptr};
    bool _graph_requested{false};
    bool _graph_bench_sync_mode{false}; // bench_mode == sync_per_kernel (graph bypassed)
    bool _graph_eligible{false};
    bool _graph_active{false};        // last forward replayed graphs
    bool _graph_capture_mode{false};  // _qsa_block emits mirror-based variants
    bool _graph_seg_b_greedy{false};
    bool _graph_seg_b_want_logits{false};
    uint32_t _last_graph_segments{0};
    uint64_t _graph_replays{0};
    luisa::string _graph_reason{"disabled"};
    compute::Buffer<uint32_t> _param_mirror{}; // [16]: word 0 = logical position
    luisa::optional<compute::CudaGraphInstance> _graph_seg_a{};
    luisa::optional<compute::CudaGraphExecInstance> _graph_seg_a_exec{};
    luisa::optional<compute::CudaGraphInstance> _graph_seg_b{};
    luisa::optional<compute::CudaGraphExecInstance> _graph_seg_b_exec{};
    // Bumped whenever a graph-referenced buffer is reallocated; a captured
    // graph whose epoch differs is torn down and recaptured before replay.
    uint64_t _graph_buffer_epoch{0};
    uint64_t _graph_captured_epoch{0};
    // Host-side expectation of mirror[0]; re-uploaded (4 bytes, outside the
    // graph) only when host and device positions diverge (reset / MTP rollback).
    uint32_t _mirror_host_pos{0};
    bool _mirror_host_valid{false};
    // Rule-5 benchmark context (1-byte NoopBenchContext when disabled).
    QWEN4_BENCH_DECLARE_CTX(_bench);
};

// ---------------------------------------------------------------------------
// FP64 CPU reference oracle (Plan 04A): replays the exact Qwen4Engine pipeline
// over a Qwen4MockCheckpoint in double precision. Persistent matrices and
// routed experts are first round-tripped through the target
// Qwen4WeightFormat (pack + dequant) so quantized engine runs compare tightly
// against the matching dequantized oracle; 1-D norms / conv weights stay FP32
// (they are dense F32 in the engine too).
// ---------------------------------------------------------------------------
class Qwen4MockRefSession {
public:
    struct Deleter {
        void operator()(Qwen4MockRefSession *p) const noexcept {
            luisa::delete_with_allocator(p);
        }
    };
    using Ptr = luisa::unique_ptr<Qwen4MockRefSession, Deleter>;

    [[nodiscard]] static Result<Ptr> create(const Qwen4MockCheckpoint &mock,
                                            Qwen4WeightFormat weight_format, uint32_t w4_group,
                                            uint32_t max_context) noexcept;
    ~Qwen4MockRefSession() noexcept = default;
    Qwen4MockRefSession(const Qwen4MockRefSession &) = delete;
    Qwen4MockRefSession &operator=(const Qwen4MockRefSession &) = delete;

    [[nodiscard]] Status reset() noexcept;
    // One forward pass. logits_out (optional) receives ALL T rows [T, vocab];
    // pre_final_hidden_out (optional) receives X [T, C*H] before the final
    // mixer. The session position/history advance exactly like the engine.
    [[nodiscard]] Status forward_tokens(luisa::span<const uint32_t> tokens,
                                        luisa::vector<float> *logits_out,
                                        luisa::vector<float> *pre_final_hidden_out) noexcept;
    [[nodiscard]] uint32_t pos() const noexcept { return _pos; }
    [[nodiscard]] const Qwen4Geometry &geometry() const noexcept { return _mock->geometry; }

private:
    Qwen4MockRefSession() noexcept = default;

    struct RefTensor {
        uint64_t rows{0};
        uint64_t cols{0};
        luisa::vector<float> values;// dequantized-to-format FP32 (or raw F32)
    };
    [[nodiscard]] const RefTensor *_find(Qwen4TensorRole role,
                                         uint32_t layer = kQwen4GlobalLayer) const noexcept;
    [[nodiscard]] const luisa::vector<float> *_expert(uint32_t layer, uint32_t expert_id,
                                                      uint32_t part) const noexcept;

    const Qwen4MockCheckpoint *_mock{nullptr};
    Qwen4WeightFormat _format{Qwen4WeightFormat::bf16};
    uint32_t _w4_group{64u};
    uint32_t _max_context{0};
    uint32_t _pos{0};
    Qwen4PleTokenHistory _ple_history{};
    // Dequantized persistent tensors, parallel to _mock->persistent.
    luisa::vector<RefTensor> _persistent;
    // Dequantized experts: [layer][expert] -> {gate, up, down}.
    struct RefExpert {
        luisa::vector<float> gate;
        luisa::vector<float> up;
        luisa::vector<float> down;
    };
    luisa::vector<RefExpert> _experts; // layer * moe_num_experts + e
    // Mutable state.
    luisa::vector<float> _gdn_recurrent; // [num_gdn, v_heads*D*D]
    luisa::vector<float> _gdn_conv_ring; // [num_gdn, (K-1)*qkv_dim]
    luisa::vector<float> _qsa_k;         // [num_qsa, max_ctx, kv_dim]
    luisa::vector<float> _qsa_v;
    luisa::vector<float> _qsa_compressed_k; // [num_qsa, max_blocks, idx_dim]
    luisa::vector<float> _qsa_raw_tail;     // [num_qsa, (bs-1)*idx_dim]
    luisa::vector<float> _ple_ring;         // [(K-1)*dilation, C*H]
};

// One-shot convenience wrapper: fresh session, single forward of `tokens`,
// returns all-row logits [T, vocab] and the pre-final-mixer hidden [T, C*H].
[[nodiscard]] Status ref_qwen4_mock_forward(const Qwen4MockCheckpoint &mock,
                                            Qwen4WeightFormat weight_format, uint32_t w4_group,
                                            luisa::span<const uint32_t> tokens,
                                            luisa::vector<float> &logits_out,
                                            luisa::vector<float> &pre_final_hidden_out) noexcept;

}// namespace luisa::qwen4
