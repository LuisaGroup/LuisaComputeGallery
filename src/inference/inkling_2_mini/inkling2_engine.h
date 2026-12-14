#pragma once
// Inkling-2-Mini -- inference engine (looped-transformer forward pass).
//
// The engine owns the weight store (Rule-1 sparse MoE), the sequence state and
// the activation buffers, and executes the exact 4-stage schedule of
// 01_architecture_and_math.md section 2:
//
//   prelude  : layers [0, loop_core_start)
//   core     : loop_num_passes passes over [loop_core_start, loop_core_end)
//              (pass > 0 extracts the cross-pass bank from the depth stack,
//               resets the residual stream to the prelude output and feeds the
//               four low-rank control gates per core layer)
//   epilogue : layers [loop_core_end, L_phys)
//   head     : AttnRes output mixing, final norm, LM head on the last token
//
// MoE offloading is strictly on demand: the router kernel runs on the device,
// the engine copies the routing ids back, SYNCHRONIZES, groups the tokens per
// expert on the host (resident experts first), and only then acquires the wave
// through Inkling2WeightStore (LRU eviction + lazy page-in) -- exactly the
// host-waits-for-device contract of the request.
//
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/sampling.h"
#include "inference/inkling_2_mini/inkling2_benchmark.h"
#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_dsl_ops.h"
#include "inference/inkling_2_mini/inkling2_mock.h"
#include "inference/inkling_2_mini/inkling2_model.h"
#include "inference/inkling_2_mini/inkling2_state.h"
#include "inference/inkling_2_mini/inkling2_weights.h"

namespace luisa::inkling2
{

struct Inkling2EngineOptions
{
    Inkling2WeightConfig weights{};
    Inkling2KernelMode kernel_mode{Inkling2KernelMode::dsl};
    Inkling2BenchTimingMode bench_mode{Inkling2BenchTimingMode::async_phase};
    uint32_t max_context{128u};
    uint32_t max_prefill_chunk{8u};
    // 0 = probe the backend (the sparse tile size comes from the common
    // capability probe); a nonzero value overrides it (tests only).
    uint32_t sparse_tile_bytes{0u};
    // Optional co-resident reserve deducted from the auto VRAM budget when a
    // DSpark drafter shares the device (coupled --model/--mock-perf --drafter).
    uint64_t drafter_reserve_bytes{0u};
    // Optional hidden-state tap capture for coupled speculative decoding.
    // tap_layers holds VIRTUAL visit indices (0..num_virtual_layers-1), plus
    // num_virtual_layers for the final post-output-norm hidden state; the
    // output feature order follows tap_layers exactly (matching the drafter
    // target_layers order).
    bool capture_taps{false};
    luisa::vector<uint32_t> tap_layers{};
    [[nodiscard]] Status validate() const noexcept;
};

struct Inkling2EngineInfo
{
    uint32_t max_context{0u};
    uint32_t max_prefill_chunk{0u};
    uint32_t max_wave_experts{0u};
    uint32_t page_bytes{0u};
    uint32_t sparse_tile_bytes{0u};
    Inkling2WeightFormat weight_format{Inkling2WeightFormat::bf16};
    uint32_t w4_group{0u};
    Inkling2KernelMode kernel_mode{Inkling2KernelMode::dsl};
    uint64_t persistent_bytes{0u};
    uint64_t offload_logical_bytes{0u};
    uint64_t offload_resident_bytes{0u};
    uint64_t kv_bytes{0u};
    uint64_t conv_bytes{0u};
    uint64_t activation_bytes{0u};
    uint64_t total_tracked_bytes{0u};
    uint64_t backend_total_bytes{0u};
    uint64_t backend_free_bytes{0u};
    // Holistic VRAM budget accounting (auto free-VRAM based or explicit).
    uint64_t total_budget_bytes{0u};
    uint64_t offload_pool_budget_bytes{0u};
    uint32_t max_physical_pages{0u};
    uint64_t heap_alloc_count{0u};
    uint64_t reload_count{0u};
    uint64_t cache_hits{0u};
    uint64_t cache_misses{0u};
    uint64_t evictions{0u};
    uint64_t upload_bytes{0u};
    double startup_ms{0.0};
    double jit_compile_ms{0.0};
    bool sparse_offload{false};
    bool pinned_router_download{false};
    luisa::string weight_source{};// "mock_small" / "mock_perf" / the GGUF path
};

class Inkling2Engine
{
public:
    struct Deleter
    {
        void operator()(Inkling2Engine *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Inkling2Engine, Deleter>;

    [[nodiscard]] static Result<Ptr> create(compute::Device &device, compute::Stream &stream,
                                            const Inkling2Model &model,
                                            const Inkling2EngineOptions &options) noexcept;
    // Ownership-transferring overload: the engine/weight store keeps the loaded
    // model alive without a duplicate Inkling2Model::load handle.
    [[nodiscard]] static Result<Ptr> create(compute::Device &device, compute::Stream &stream,
                                            Inkling2Model::Ptr model,
                                            const Inkling2EngineOptions &options) noexcept;
    [[nodiscard]] static Result<Ptr> create_from_mock(compute::Device &device,
                                                      compute::Stream &stream,
                                                      const Inkling2MockCheckpoint &mock,
                                                      const Inkling2EngineOptions &options) noexcept;
    // `provider` must outlive the engine (its lazy expert factories read it).
    [[nodiscard]] static Result<Ptr> create_from_perf_mock(compute::Device &device,
                                                           compute::Stream &stream,
                                                           const Inkling2PerfMockProvider &provider,
                                                           const Inkling2EngineOptions &options) noexcept;
    ~Inkling2Engine() noexcept;
    Inkling2Engine(const Inkling2Engine &) = delete;
    Inkling2Engine &operator=(const Inkling2Engine &) = delete;

    // Drop every recurrent state (KV slots, shortconv history, position).
    [[nodiscard]] Status reset() noexcept;
    // Append tokens (chunked internally to max_prefill_chunk) and return the
    // logits of the LAST token over [0, vocab_size_unpadded) when requested.
    [[nodiscard]] Status prefill(luisa::span<const uint32_t> tokens,
                                 luisa::vector<float> *logits_out) noexcept;
    [[nodiscard]] Status decode(uint32_t token, luisa::vector<float> *logits_out) noexcept;
    [[nodiscard]] Result<uint32_t> sample_next_token(luisa::span<const float> logits,
                                                     const luisa::inference::QwenSampleOptions &options,
                                                     uint64_t draw_index) noexcept;

    [[nodiscard]] uint32_t max_context() const noexcept { return _info.max_context; }
    [[nodiscard]] uint32_t position() const noexcept { return _position; }
    [[nodiscard]] const Inkling2EngineInfo &info() const noexcept { return _info; }
    [[nodiscard]] Inkling2MemSnapshot memory_snapshot() noexcept;
    [[nodiscard]] const Inkling2Geometry &geometry() const noexcept { return _geometry; }
    // Borrowed persistent weight tensor (e.g. token_embd/output packed views for
    // a co-resident DSpark drafter). Valid for the engine lifetime.
    [[nodiscard]] const Inkling2PersistentTensor *persistent_tensor(
        Inkling2TensorRole role, uint32_t layer) const noexcept
    {
        return tensor(role, layer);
    }
    // Target hidden-state tap capture (see Inkling2EngineOptions::capture_taps).
    [[nodiscard]] uint32_t tap_count() const noexcept { return _tap_count; }
    // Read tokens [token_begin, token_begin + token_count) of the captured taps
    // as [token_count, tap_count, hidden] host floats.
    [[nodiscard]] Status read_taps(uint32_t token_begin, uint32_t token_count,
                                   luisa::vector<float> &out) noexcept;
    [[nodiscard]] Inkling2BenchContext &bench_context() noexcept { return _bench_ctx; }
    [[nodiscard]] const Inkling2BenchContext &bench_context() const noexcept { return _bench_ctx; }

private:
    Inkling2Engine(compute::Device &device, compute::Stream &stream) noexcept;
    [[nodiscard]] static Result<Ptr> create_with_sources(
        compute::Device &device, compute::Stream &stream, const Inkling2Geometry &geometry,
        const Inkling2EngineOptions &options, const Inkling2Model *model,
        const Inkling2MockCheckpoint *mock, const Inkling2PerfMockProvider *perf,
        Inkling2Model::Ptr owned_model = {}) noexcept;

    [[nodiscard]] Status allocate_activations() noexcept;
    [[nodiscard]] Status build_persistent_index() noexcept;
    // One forward pass over at most max_prefill_chunk tokens.
    [[nodiscard]] Status forward(luisa::span<const uint32_t> tokens,
                                 luisa::vector<float> *logits_out) noexcept;
    [[nodiscard]] Status run_layer(uint32_t pass, uint32_t ip, uint32_t tokens) noexcept;
    [[nodiscard]] Status run_moe(uint32_t pass, uint32_t ip, uint32_t il, uint32_t tokens) noexcept;
    // Records the projections of the current layer into `cmd` and returns the
    // post-attention residual stream in _cur.
    [[nodiscard]] Status apply_control(uint32_t ip, uint32_t ctrl, uint32_t message_index,
                                       compute::BufferView<float> target, uint32_t tokens) noexcept;
    [[nodiscard]] Status mix_blocks(compute::BufferView<float> states, uint32_t num_blocks,
                                    compute::BufferView<float> cur, Inkling2TensorRole query_role,
                                    uint32_t ip, uint32_t nq, compute::BufferView<float> out,
                                    uint32_t tokens) noexcept;
    [[nodiscard]] Status project(Inkling2TensorRole role, uint32_t ip,
                                 compute::BufferView<float> x, compute::BufferView<float> y,
                                 uint32_t rows, uint32_t outputs, uint32_t contraction) noexcept;
    [[nodiscard]] const Inkling2PersistentTensor *tensor(Inkling2TensorRole role,
                                                        uint32_t layer) const noexcept;
    [[nodiscard]] compute::BufferView<float> scales_or_dummy(const Inkling2PersistentTensor &t) const noexcept;
    [[nodiscard]] Status err_missing(Inkling2TensorRole role, uint32_t layer) const noexcept;
    [[nodiscard]] Status commit_and_wait() noexcept;
    [[nodiscard]] Status submit() noexcept;
    void capture_tap(uint32_t tap_id, compute::BufferView<float> src, uint32_t tokens) noexcept;
    void update_memory_snapshot() noexcept;

    compute::Device *_device{nullptr};
    compute::Stream *_stream{nullptr};
    Inkling2Geometry _geometry{};
    Inkling2EngineOptions _options{};
    Inkling2EngineInfo _info{};
    Inkling2SequenceState::Ptr _state;
    Inkling2WeightStore::Ptr _weights;
    Inkling2DslOps::Ptr _ops;
    compute::CommandList _cmd{};
    compute::Buffer<float> _dummy_scales{};
    compute::Buffer<uint32_t> _dummy_ids{};
    uint32_t _position{0u};
    // persistent tensor index: role * (L_phys + 1) + layer_slot
    luisa::vector<const Inkling2PersistentTensor *> _tensor_index;

    // ---- live activations -------------------------------------------------
    compute::Buffer<float> _cur{};
    compute::Buffer<float> _inp_sa{};
    compute::Buffer<float> _ffn_inp{};
    compute::Buffer<float> _prelude{};
    compute::Buffer<float> _blocks{};
    compute::Buffer<float> _prelude_blocks{};
    compute::Buffer<float> _bank_states{};
    compute::Buffer<float> _bank_out{};
    compute::Buffer<float> _messages{};
    compute::Buffer<float> _mix_out{};
    compute::Buffer<float> _tau{};
    compute::Buffer<float> _attn_in[3]{};
    compute::Buffer<float> _ctrl_concat{};
    compute::Buffer<float> _ctrl_h{};
    compute::Buffer<float> _ctrl_gain{};
    compute::Buffer<float> _ctrl_forget{};
    compute::Buffer<float> _q{};
    compute::Buffer<float> _k{};
    compute::Buffer<float> _v{};
    compute::Buffer<float> _r{};
    compute::Buffer<float> _sinks{};
    compute::Buffer<float> _gate{};
    compute::Buffer<float> _dyn{};
    compute::Buffer<float> _conv_tmp{};
    compute::Buffer<float> _conv_out{};
    compute::Buffer<float> _conv_h{};
    compute::Buffer<float> _bias{};
    compute::Buffer<float> _attn_out{};
    compute::Buffer<float> _moe_x{};
    compute::Buffer<float> _router_logits{};
    compute::Buffer<uint32_t> _router_indices{};
    compute::Buffer<float> _router_weights{};
    compute::Buffer<uint32_t> _slot_rows{};
    compute::Buffer<uint32_t> _token_perm{};
    compute::Buffer<uint32_t> _slot_ids{};
    compute::Buffer<uint32_t> _lm_index{};
    compute::Buffer<uint32_t> _ids_dev{};
    compute::Buffer<float> _x_grouped{};
    compute::Buffer<float> _expert_gu{};
    compute::Buffer<float> _expert_act{};
    compute::Buffer<float> _expert_y{};
    compute::Buffer<float> _slot_outs{};
    compute::Buffer<float> _moe_out{};
    compute::Buffer<float> _lm_row{};
    compute::Buffer<float> _logits_dev{};
    uint64_t _activation_bytes{0u};
    // ---- optional target hidden-state tap capture --------------------------
    compute::Buffer<float> _taps_dev{};
    luisa::vector<uint32_t> _tap_layers{};
    uint32_t _tap_count{0u};
    // ---- holistic budget / persistent peak tracking ------------------------
    uint64_t _total_budget_bytes{0u};
    uint64_t _offload_pool_budget_bytes{0u};
    uint64_t _vram_peak_tracked{0u};

    // ---- host routing scratch (no per-step allocations) --------------------
    luisa::vector<uint32_t> _host_ids;
    luisa::vector<float> _host_tau;
    luisa::vector<uint32_t> _host_router_indices;
    luisa::vector<uint32_t> _host_expert_counts;
    luisa::vector<uint32_t> _host_expert_begin;
    luisa::vector<uint32_t> _host_expert_cursor;
    luisa::vector<uint32_t> _host_unique_experts;
    luisa::vector<uint32_t> _host_sorted_tokens;
    luisa::vector<uint32_t> _host_sorted_slots;
    luisa::vector<uint32_t> _host_wave_tokens;
    luisa::vector<uint32_t> _host_wave_slots;
    luisa::vector<uint32_t> _host_slot_rows;
    luisa::vector<float> _host_logits;
    uint32_t _num_blocks{0u};
    uint32_t _num_prelude_blocks{0u};
    // Depth-bank size extracted from the previous pass (number of block states
    // handed to the cross-pass message mixing, before bank_out is appended).
    uint32_t _bank_count{0u};

    INKLING2_BENCH_DECLARE_CTX();
};

}// namespace luisa::inkling2
