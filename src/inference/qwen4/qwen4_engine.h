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
//    wave ordering, atomic acquire_expert_wave(), the wave's commands are
//    submitted BEFORE the ExpertWaveGuard is destroyed, and the host
//    permutation staging is never overwritten while an upload is in flight.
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
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_backend_ops.h"
#include "inference/qwen4/qwen4_benchmark.h"
#include "inference/qwen4/qwen4_common.h"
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
    // true: copy the pre-final-mixer hidden states X [T, C*H] into
    // out_pre_final_hidden (MTP draft input).
    bool capture_pre_final_hidden{false};
    compute::BufferView<float> out_pre_final_hidden{};// optional device dst [T, C*H]
    Qwen4BenchPhase bench_phase{Qwen4BenchPhase::prefill};
    uint64_t bench_step_idx{0};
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
    ~Qwen4Engine() noexcept = default;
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
    [[nodiscard]] Qwen4PleNgramProvider *ngram() noexcept { return _ngram.get(); }
    [[nodiscard]] Qwen4SequenceState *state() noexcept { return _state.get(); }
    [[nodiscard]] const Qwen4EngineInfo &info() const noexcept { return _info; }
    [[nodiscard]] uint32_t max_prefill_chunk() const noexcept { return _max_prefill_chunk; }
    [[nodiscard]] uint32_t max_context() const noexcept { return _max_context; }
    // Device logits of the last forward: [1, vocab] or [T, vocab] FP32.
    [[nodiscard]] compute::BufferView<float> logits_device_view() const noexcept {
        return _logits_dev.view(0, static_cast<size_t>(_last_logits_rows) * _geometry.vocab_size);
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
    [[nodiscard]] Status _hc_pre_mix(compute::CommandList &cmd, uint32_t layer,
                                     Qwen4TensorRole norm_role, Qwen4TensorRole down_role,
                                     Qwen4TensorRole up_role, Qwen4TensorRole inject_role,
                                     uint32_t T) noexcept;
    [[nodiscard]] Status _gdn_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                    uint32_t pos0) noexcept;
    [[nodiscard]] Status _qsa_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                    uint32_t pos0) noexcept;
    [[nodiscard]] Status _moe_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                    uint64_t step_idx) noexcept;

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
    // Final mixer / LM head.
    compute::BufferView<float> _final_h_buf{};   // [T, H] (phase A)
    // [logits_dev_rows, vocab]: allocated for ONE row up front and grown on
    // demand by forward_tokens (MTP verify needs all T rows).
    compute::Buffer<float> _logits_dev{};
    uint32_t _logits_dev_rows{1u}; // rows currently allocated in _logits_dev
    uint32_t _last_logits_rows{0};
    // 1-element float buffer bound wherever a kernel requires a valid scales
    // view but the format stores none (bf16).
    compute::Buffer<float> _dummy_f32{};
    bool _offload_enabled{true};
    uint64_t _mtp_state_bytes{0};
    mutable uint64_t _vram_peak_tracked{0};

    // Host MoE wave staging (synchronized before every reuse).
    luisa::vector<uint32_t> _host_router_indices; // [T*K]
    luisa::vector<uint32_t> _host_wave_token_perm;
    luisa::vector<uint32_t> _host_wave_slot_ids;
    // Per-layer host expert grouping (counting sort, O(T*K) per layer instead
    // of O(|views| * T * K)); pre-sized/reserved in _allocate_arena().
    luisa::vector<uint32_t> _host_expert_counts;  // [E]    assignments per expert
    luisa::vector<uint32_t> _host_expert_begin;   // [E+1]  bucket prefix sums
    luisa::vector<uint32_t> _host_expert_cursor;  // [E]    scatter cursors
    luisa::vector<uint32_t> _host_unique_experts; // <= E   resident-first wave order
    luisa::vector<uint32_t> _host_expert_offset;  // <= E   per-wave view offsets
    luisa::vector<uint32_t> _host_sorted_tokens;  // [T*K]  bucket-sorted token ids
    luisa::vector<uint32_t> _host_sorted_slots;   // [T*K]  matching slot ids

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
