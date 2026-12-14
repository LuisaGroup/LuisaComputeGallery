// Inkling-2-Mini -- inference engine implementation.
#include "inference/inkling_2_mini/inkling2_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>

#include "inference/common/backend_caps.h"

namespace luisa::inkling2
{

namespace
{

[[nodiscard]] Status err_engine(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

[[nodiscard]] constexpr bool ctrl_is_ffn(uint32_t ctrl) noexcept
{
    return ctrl >= 3u;
}

// Deterministic activation footprint of Inkling2Engine::allocate_activations()
// for a prefill chunk of T tokens (excludes the optional tap capture buffer,
// which the caller adds when capture_taps is enabled).
[[nodiscard]] uint64_t inkling2_activation_bytes(const Inkling2Geometry &g, uint32_t T) noexcept
{
    const uint64_t t = T;
    const uint64_t H = g.hidden_size;
    const uint64_t Q = g.q_dim();
    const uint64_t KV = g.kv_dim();
    const uint64_t R = g.rel_dim();
    const uint64_t E = g.moe_num_experts;
    const uint64_t I = g.moe_intermediate_size;
    const uint64_t K = g.moe_top_k;
    const uint64_t NH = g.num_attention_heads;
    const uint64_t NKV = g.num_kv_heads;
    const uint64_t C = g.conv_channels();
    const uint64_t rel = g.rel_extent;
    const uint64_t blocks = g.num_blocks();
    const uint64_t bank = g.max_bank_blocks() + 1u;
    const uint64_t rank = g.loop_gate_rank;
    const uint64_t V = g.vocab_size_unpadded;
    const uint64_t sum_floats =
        t * H +// _cur
        t * H +// _inp_sa
        t * H +// _ffn_inp
        t * H +// _prelude
        t * H +// _bank_out
        4u * t * H +// _messages
        4u * t * H +// _mix_out
        3u * t * H +// _attn_in[3]
        t * 2u * H +// _ctrl_concat
        t * rank +// _ctrl_h
        t * H +// _ctrl_gain
        t * H +// _ctrl_forget
        t * Q +// _q
        t * KV +// _k
        t * KV +// _v
        t * R +// _r
        t * NH +// _sinks
        t * Q +// _gate
        t * g.sconv_kernel_size * NKV +// _dyn
        t * C +// _conv_tmp
        t * H +// _conv_out
        t * H +// _conv_h
        t * NH * (rel + 1u) +// _bias
        t * Q +// _attn_out
        t * H +// _moe_x
        t * E +// _router_logits
        t * K +// _router_weights
        t * K * H +// _x_grouped
        t * K * g.gate_up_cols() +// _expert_gu
        t * K * I +// _expert_act
        t * K * H +// _expert_y
        t * K * H +// _slot_outs
        t * H +// _moe_out
        H +// _lm_row
        V +// _logits_dev
        t +// _tau
        2u * blocks * t * H +// _blocks + _prelude_blocks
        bank * t * H;// _bank_states
    const uint64_t tk = t * K < 1u ? 1u : t * K;
    const uint64_t tv = t < 1u ? 1u : t;
    const uint64_t sum_u32 = 4u * tk + 1u + tv;// router_indices,srows,perm,slot_ids + lm_index + ids_dev
    return 4u * sum_floats + 4u * sum_u32;
}

// Realistic per-engine budget breakdown shared by the auto-explicit paths.
struct Inkling2BudgetPlan
{
    uint64_t total_budget_bytes{0u};
    uint64_t manager_budget_bytes{0u};
    uint64_t kv_conv_bytes{0u};
    uint64_t activation_bytes{0u};
    uint64_t drafter_reserve_bytes{0u};
    uint64_t safety_headroom_bytes{0u};
    uint64_t available_ceiling_bytes{0u};
};

}// namespace

Status Inkling2EngineOptions::validate() const noexcept
{
    if (auto s = weights.validate(); !s.ok())
    {
        return s;
    }
    if (max_context == 0u || max_prefill_chunk == 0u || max_prefill_chunk > max_context)
    {
        return err_engine(StatusCode::invalid_argument,
                          "max_context / max_prefill_chunk are invalid",
                          std::to_string(max_context).c_str());
    }
    if (kernel_mode == Inkling2KernelMode::cuda_nvrtc)
    {
        return err_engine(StatusCode::unsupported,
                          "the CUDA NVRTC operator set is not implemented in this build; "
                          "use --kernel-mode dsl",
                          "cuda_nvrtc");
    }
    return Status::success();
}

Inkling2Engine::Inkling2Engine(compute::Device &device, compute::Stream &stream) noexcept
    : _device{&device}, _stream{&stream}
{
}

Inkling2Engine::~Inkling2Engine() noexcept
{
    // A failed forward may leave a partially recorded list: commit it so the
    // CommandList destructor's `_committed || empty()` contract holds (the
    // commands were never executed and are simply dropped).
    if (!_cmd.empty())
    {
        [[maybe_unused]] auto dropped = _cmd.commit();
    }
    // Every shader and buffer must be released before the device: drop the ops
    // (shaders) first, then the sparse weight arenas, then the state buffers.
    _ops.reset();
    if (_weights)
    {
        _weights->shutdown();
        _weights.reset();
    }
    _state.reset();
}

// ---------------------------------------------------------------------------
// Creation.
// ---------------------------------------------------------------------------
Result<Inkling2Engine::Ptr> Inkling2Engine::create_with_sources(compute::Device &device,
                                                                compute::Stream &stream,
                                                                const Inkling2Geometry &geometry,
                                                                const Inkling2EngineOptions &options,
                                                                const Inkling2Model *model,
                                                                const Inkling2MockCheckpoint *mock,
                                                                const Inkling2PerfMockProvider *perf,
                                                                Inkling2Model::Ptr owned_model) noexcept
{
    using R = Result<Inkling2Engine::Ptr>;
    if (auto s = options.validate(); !s.ok())
    {
        return R::failure(s);
    }
    const auto begin = std::chrono::steady_clock::now();
    const auto caps = luisa::inference::qwen_probe_backend_caps(device);
    Inkling2EngineOptions resolved = options;
    if (resolved.sparse_tile_bytes == 0u)
    {
        resolved.sparse_tile_bytes = caps.sparse_tile_bytes;
    }
    if (!resolved.weights.disable_offload && !caps.sparse_buffer)
    {
        return R::failure(err_engine(StatusCode::unsupported,
                                     "the backend does not expose sparse buffers, which Rule-1 "
                                     "MoE offloading requires (use --no-offload to override)",
                                     luisa::string{device.backend_name()}));
    }
    // ---- validate tap capture configuration --------------------------------
    if (resolved.capture_taps)
    {
        for (const uint32_t tap : resolved.tap_layers)
        {
            if (tap > geometry.num_virtual_layers())
            {
                return R::failure(err_engine(
                    StatusCode::invalid_argument,
                    "capture tap layer is outside the virtual visit schedule",
                    std::to_string(tap).c_str()));
            }
        }
    }
    // ---- deterministic non-weight device footprints -------------------------
    auto state = Inkling2SequenceState::create(device, geometry, resolved.max_context,
                                               resolved.max_prefill_chunk);
    if (!state.ok())
    {
        return R::failure(state.status);
    }
    const uint64_t kv_conv_bytes = (*state.value)->total_bytes();
    const uint64_t base_activation_bytes =
        inkling2_activation_bytes(geometry, resolved.max_prefill_chunk);
    const uint64_t tap_count = resolved.capture_taps ? resolved.tap_layers.size() : 0u;
    const uint64_t tap_bytes =
        tap_count * static_cast<uint64_t>(resolved.max_context) * geometry.hidden_size * sizeof(float);
    const uint64_t activation_bytes = base_activation_bytes + tap_bytes;
    const uint64_t total_vram = caps.total_memory_bytes;
    const uint64_t safety_headroom = std::max<uint64_t>(
        1536ull * 1024ull * 1024ull, total_vram > 0u ? total_vram * 12ull / 100ull : 0ull);
    Inkling2WeightConfig weight_config = resolved.weights;
    Inkling2BudgetPlan budget;
    budget.kv_conv_bytes = kv_conv_bytes;
    budget.activation_bytes = activation_bytes;
    budget.drafter_reserve_bytes = resolved.drafter_reserve_bytes;
    budget.safety_headroom_bytes = safety_headroom;
    if (weight_config.vram_budget_bytes == 0u)
    {
        // Auto: start from LIVE free VRAM when the backend reports it (Windows
        // WDDM leaves ~3 GiB used before the process allocates anything), else
        // 75% of total, then subtract KV/conv state, activation scratch, the
        // optional co-resident drafter and a >=1.5 GiB / 12% safety headroom.
        uint64_t ceiling = 0u;
        if (caps.free_memory_bytes > 0u)
        {
            ceiling = caps.total_memory_bytes > 0u
                          ? std::min(caps.free_memory_bytes, caps.total_memory_bytes)
                          : caps.free_memory_bytes;
        }
        else if (caps.total_memory_bytes > 0u)
        {
            ceiling = caps.total_memory_bytes / 4u * 3u;
        }
        else
        {
            ceiling = 6ull * 1024ull * 1024ull * 1024ull;
        }
        const uint64_t deductions =
            kv_conv_bytes + activation_bytes + resolved.drafter_reserve_bytes + safety_headroom;
        const uint64_t manager_budget = ceiling > deductions ? ceiling - deductions : 0u;
        // total_budget is the available ceiling; manager_pool is what remains
        // for persistent trunk + sparse routed experts after state/scratch/
        // drafter/headroom. tracked_total <= total_budget always holds.
        budget.total_budget_bytes = ceiling;
        budget.manager_budget_bytes = manager_budget;
        budget.available_ceiling_bytes = ceiling;
        weight_config.vram_budget_bytes = manager_budget;
    }
    else
    {
        // Explicit --vram-budget caps the TOTAL engine tracked VRAM: KV/conv
        // state and activation scratch are subtracted to derive the weight
        // manager budget (which covers persistent trunk + sparse offload pool).
        const uint64_t explicit_budget = weight_config.vram_budget_bytes;
        const uint64_t deductions = kv_conv_bytes + activation_bytes + resolved.drafter_reserve_bytes;
        const uint64_t manager_budget = explicit_budget > deductions ? explicit_budget - deductions : 0u;
        budget.total_budget_bytes = explicit_budget;
        budget.manager_budget_bytes = manager_budget;
        budget.available_ceiling_bytes = explicit_budget;
        budget.safety_headroom_bytes = 0u;
        weight_config.vram_budget_bytes = manager_budget;
    }
    weight_config.sparse_tile_bytes = resolved.sparse_tile_bytes;
    Inkling2Engine::Ptr engine{new (luisa::allocate_with_allocator<Inkling2Engine>())
                                   Inkling2Engine{device, stream}};
    engine->_geometry = geometry;
    engine->_options = resolved;
    engine->_bench_ctx.set_timing_mode(resolved.bench_mode);
    engine->_state = std::move(*state.value);
    engine->_tap_layers = resolved.tap_layers;
    engine->_tap_count = static_cast<uint32_t>(tap_count);
    engine->_total_budget_bytes = budget.total_budget_bytes;
    engine->_offload_pool_budget_bytes = budget.manager_budget_bytes;
    // ---- weights -----------------------------------------------------------
    Result<Inkling2WeightStore::Ptr> store =
        model != nullptr ? Inkling2WeightStore::create(device, stream, *model, weight_config,
                                                       std::move(owned_model))
        : mock != nullptr ? Inkling2WeightStore::create_from_mock(device, stream, *mock, weight_config)
                          : Inkling2WeightStore::create_from_perf_mock(device, stream, *perf, weight_config);
    if (!store.ok())
    {
        if (store.status.code == StatusCode::out_of_memory)
        {
            luisa::string detail = store.status.message;
            if (!store.status.detail.empty())
            {
                detail += ": ";
                detail += store.status.detail;
            }
            const auto append_kv = [&detail](const char *key, uint64_t value) {
                detail += " ";
                detail += key;
                detail += "=";
                detail += std::to_string(value).c_str();
            };
            detail += " | engine budget:";
            append_kv("total", budget.total_budget_bytes);
            append_kv("manager_pool", budget.manager_budget_bytes);
            append_kv("kv_state", kv_conv_bytes);
            append_kv("activations", activation_bytes);
            append_kv("drafter_reserve", resolved.drafter_reserve_bytes);
            append_kv("safety_headroom", budget.safety_headroom_bytes);
            append_kv("backend_free", caps.free_memory_bytes);
            append_kv("backend_total", caps.total_memory_bytes);
            return R::failure(err_engine(
                StatusCode::out_of_memory,
                "Inkling-2 VRAM budget cannot hold the persistent trunk plus one routed expert",
                std::move(detail)));
        }
        return R::failure(store.status);
    }
    engine->_weights = std::move(*store.value);
    const auto jit_begin = std::chrono::steady_clock::now();
    auto ops = Inkling2DslOps::create(device, geometry, weight_config.format, weight_config.w4_group);
    if (!ops.ok())
    {
        return R::failure(ops.status);
    }
    engine->_ops = std::move(*ops.value);
    if (auto s = engine->allocate_activations(); !s.ok())
    {
        return R::failure(s);
    }
    if (auto s = engine->build_persistent_index(); !s.ok())
    {
        return R::failure(s);
    }
    if (auto s = engine->reset(); !s.ok())
    {
        return R::failure(s);
    }
    const auto end = std::chrono::steady_clock::now();
    const auto jit_end = std::chrono::steady_clock::now();
    auto &info = engine->_info;
    info.max_context = resolved.max_context;
    info.max_prefill_chunk = resolved.max_prefill_chunk;
    info.max_wave_experts = engine->_weights->max_wave_experts();
    info.page_bytes = engine->_weights->page_bytes();
    info.sparse_tile_bytes = resolved.sparse_tile_bytes;
    info.weight_format = weight_config.format;
    info.w4_group = weight_config.format == Inkling2WeightFormat::w4_a16 ? weight_config.w4_group : 0u;
    info.kernel_mode = resolved.kernel_mode;
    info.persistent_bytes = engine->_weights->persistent_bytes();
    info.offload_logical_bytes = engine->_weights->offload_logical_bytes();
    info.kv_bytes = engine->_state->kv_bytes();
    info.conv_bytes = engine->_state->conv_bytes();
    info.activation_bytes = engine->_activation_bytes;
    info.sparse_offload = !weight_config.disable_offload;
    info.pinned_router_download = false;// pinned staging is not wired on this path
    info.backend_total_bytes = caps.total_memory_bytes;
    info.backend_free_bytes = caps.free_memory_bytes;
    info.total_budget_bytes = budget.total_budget_bytes;
    info.offload_pool_budget_bytes = budget.manager_budget_bytes;
    info.startup_ms = std::chrono::duration<double, std::milli>(end - begin).count();
    info.jit_compile_ms = std::chrono::duration<double, std::milli>(jit_end - jit_begin).count();
    info.weight_source = model != nullptr ? luisa::string{"gguf"}
                        : mock != nullptr ? luisa::string{"mock_small"}
                                          : luisa::string{"mock_perf"};
    {
        const auto &stats = engine->_weights->buffer_stats();
        const uint64_t persistent_mib = (stats.persistent_bytes + 524287ull) / 1048576ull;
        const uint64_t kv_mib = (kv_conv_bytes + 524287ull) / 1048576ull;
        const uint64_t act_mib = (activation_bytes + 524287ull) / 1048576ull;
        const uint64_t pool_mib = (budget.manager_budget_bytes + 524287ull) / 1048576ull;
        const uint64_t offload_mib =
            budget.manager_budget_bytes > stats.persistent_bytes
                ? (budget.manager_budget_bytes - stats.persistent_bytes + 524287ull) / 1048576ull
                : 0ull;
        LUISA_INFO("Inkling-2 VRAM budget: total={} MiB persistent_weights={} MiB kv_state={} MiB "
                   "activations={} MiB manager_pool={} MiB offload_pool={} MiB "
                   "max_resident_experts={} backend_free={} MiB backend_total={} MiB {}",
                   (budget.total_budget_bytes + 524287ull) / 1048576ull, persistent_mib, kv_mib,
                   act_mib, pool_mib, offload_mib, engine->_weights->max_wave_experts(),
                   (caps.free_memory_bytes + 524287ull) / 1048576ull,
                   (caps.total_memory_bytes + 524287ull) / 1048576ull,
                   resolved.weights.vram_budget_bytes == 0u ? "auto" : "explicit");
    }
    engine->update_memory_snapshot();
    return R::success(std::move(engine));
}

Result<Inkling2Engine::Ptr> Inkling2Engine::create(compute::Device &device, compute::Stream &stream,
                                                   const Inkling2Model &model,
                                                   const Inkling2EngineOptions &options) noexcept
{
    return create_with_sources(device, stream, model.geometry(), options, &model, nullptr, nullptr);
}

Result<Inkling2Engine::Ptr> Inkling2Engine::create(compute::Device &device, compute::Stream &stream,
                                                   Inkling2Model::Ptr model,
                                                   const Inkling2EngineOptions &options) noexcept
{
    if (model == nullptr)
    {
        return Result<Ptr>::failure(
            err_engine(StatusCode::invalid_argument, "Inkling2Engine::create got a null model"));
    }
    const Inkling2Geometry geometry = model->geometry();
    return create_with_sources(device, stream, geometry, options, model.get(), nullptr, nullptr,
                               std::move(model));
}

Result<Inkling2Engine::Ptr> Inkling2Engine::create_from_mock(compute::Device &device,
                                                             compute::Stream &stream,
                                                             const Inkling2MockCheckpoint &mock,
                                                             const Inkling2EngineOptions &options) noexcept
{
    return create_with_sources(device, stream, mock.geometry(), options, nullptr, &mock, nullptr);
}

Result<Inkling2Engine::Ptr> Inkling2Engine::create_from_perf_mock(compute::Device &device,
                                                                  compute::Stream &stream,
                                                                  const Inkling2PerfMockProvider &provider,
                                                                  const Inkling2EngineOptions &options) noexcept
{
    return create_with_sources(device, stream, provider.geometry(), options, nullptr, nullptr, &provider);
}

// ---------------------------------------------------------------------------
// Buffer allocation.
// ---------------------------------------------------------------------------
Status Inkling2Engine::allocate_activations() noexcept
{
    const auto &g = _geometry;
    const uint32_t T = _options.max_prefill_chunk;
    const uint32_t H = g.hidden_size;
    const uint32_t Q = g.q_dim();
    const uint32_t KV = g.kv_dim();
    const uint32_t R = g.rel_dim();
    const uint32_t E = g.moe_num_experts;
    const uint32_t I = g.moe_intermediate_size;
    const uint32_t K = g.moe_top_k;
    const uint32_t NH = g.num_attention_heads;
    const uint32_t C = g.conv_channels();
    const uint32_t rel = g.rel_extent;
    const uint32_t blocks = g.num_blocks();
    const uint32_t bank = g.max_bank_blocks() + 1u;
    auto make = [this](uint64_t count) noexcept {
        return _device->create_buffer<float>(std::max<uint64_t>(count, 1ull));
    };
    _cur = make(static_cast<uint64_t>(T) * H);
    _inp_sa = make(static_cast<uint64_t>(T) * H);
    _ffn_inp = make(static_cast<uint64_t>(T) * H);
    _prelude = make(static_cast<uint64_t>(T) * H);
    _blocks = make(static_cast<uint64_t>(blocks) * T * H);
    _prelude_blocks = make(static_cast<uint64_t>(blocks) * T * H);
    _bank_states = make(static_cast<uint64_t>(bank) * T * H);
    _bank_out = make(static_cast<uint64_t>(T) * H);
    _messages = make(static_cast<uint64_t>(4u) * T * H);
    _mix_out = make(static_cast<uint64_t>(4u) * T * H);
    _tau = make(T);
    for (auto &buffer : _attn_in)
    {
        buffer = make(static_cast<uint64_t>(T) * H);
    }
    _ctrl_concat = make(static_cast<uint64_t>(T) * 2u * H);
    _ctrl_h = make(static_cast<uint64_t>(T) * g.loop_gate_rank);
    _ctrl_gain = make(static_cast<uint64_t>(T) * H);
    _ctrl_forget = make(static_cast<uint64_t>(T) * H);
    _q = make(static_cast<uint64_t>(T) * Q);
    _k = make(static_cast<uint64_t>(T) * KV);
    _v = make(static_cast<uint64_t>(T) * KV);
    _r = make(static_cast<uint64_t>(T) * R);
    _sinks = make(static_cast<uint64_t>(T) * NH);
    _gate = make(static_cast<uint64_t>(T) * Q);
    _dyn = make(static_cast<uint64_t>(T) * g.sconv_kernel_size * g.num_kv_heads);
    _conv_tmp = make(static_cast<uint64_t>(T) * C);
    _conv_out = make(static_cast<uint64_t>(T) * H);
    _conv_h = make(static_cast<uint64_t>(T) * H);
    _bias = make(static_cast<uint64_t>(T) * NH * (rel + 1u));
    _attn_out = make(static_cast<uint64_t>(T) * Q);
    _moe_x = make(static_cast<uint64_t>(T) * H);
    _router_logits = make(static_cast<uint64_t>(T) * E);
    _router_indices = _device->create_buffer<uint32_t>(std::max<uint32_t>(T * K, 1u));
    _router_weights = make(static_cast<uint64_t>(T) * K);
    _slot_rows = _device->create_buffer<uint32_t>(std::max<uint32_t>(T * K, 1u));
    _token_perm = _device->create_buffer<uint32_t>(std::max<uint32_t>(T * K, 1u));
    _slot_ids = _device->create_buffer<uint32_t>(std::max<uint32_t>(T * K, 1u));
    _lm_index = _device->create_buffer<uint32_t>(1u);
    _ids_dev = _device->create_buffer<uint32_t>(std::max<uint32_t>(T, 1u));
    _x_grouped = make(static_cast<uint64_t>(T) * K * H);
    _expert_gu = make(static_cast<uint64_t>(T) * K * g.gate_up_cols());
    _expert_act = make(static_cast<uint64_t>(T) * K * I);
    _expert_y = make(static_cast<uint64_t>(T) * K * H);
    _slot_outs = make(static_cast<uint64_t>(T) * K * H);
    _moe_out = make(static_cast<uint64_t>(T) * H);
    _lm_row = make(H);
    _logits_dev = make(g.vocab_size_unpadded);
    _dummy_scales = _device->create_buffer<float>(1u);
    _dummy_ids = _device->create_buffer<uint32_t>(1u);
    if (_tap_count > 0u)
    {
        _taps_dev = _device->create_buffer<float>(
            static_cast<size_t>(_tap_count) * _options.max_context * H);
    }
    _activation_bytes =
        4ull * (static_cast<uint64_t>(_cur.size()) + _inp_sa.size() + _ffn_inp.size() +
                _prelude.size() + _bank_out.size() + _messages.size() + _mix_out.size() +
                _attn_in[0].size() + _attn_in[1].size() + _attn_in[2].size() +
                _ctrl_concat.size() + _ctrl_h.size() + _ctrl_gain.size() + _ctrl_forget.size() +
                _q.size() + _k.size() + _v.size() + _r.size() + _sinks.size() + _gate.size() +
                _dyn.size() + _conv_tmp.size() + _conv_out.size() + _conv_h.size() +
                _bias.size() + _attn_out.size() + _moe_x.size() + _router_logits.size() +
                _router_weights.size() + _x_grouped.size() + _expert_gu.size() +
                _expert_act.size() + _expert_y.size() + _slot_outs.size() + _moe_out.size() +
                _lm_row.size() + _logits_dev.size() + _tau.size()) +
        4ull * (_blocks.size() + _prelude_blocks.size() + _bank_states.size()) +
        4ull * (_router_indices.size() + _slot_rows.size() + _token_perm.size() + _slot_ids.size() +
                _lm_index.size() + _ids_dev.size()) +
        static_cast<uint64_t>(_tap_count) * _options.max_context * H * sizeof(float);
    // Router identity map (slot_rows[t * K + k] == t * K + k).
    _host_slot_rows.resize(static_cast<size_t>(T) * K);
    for (uint32_t i = 0u; i < T * K; ++i)
    {
        _host_slot_rows[i] = i;
    }
    _cmd << _slot_rows.view().subview(0u, static_cast<size_t>(T) * K)
                .copy_from(luisa::span<const uint32_t>{_host_slot_rows.data(),
                                                       static_cast<size_t>(T) * K});
    if (auto s = commit_and_wait(); !s.ok())
    {
        return s;
    }
    return Status::success();
}

Status Inkling2Engine::build_persistent_index() noexcept
{
    const uint32_t slots = _geometry.num_physical_layers + 1u;
    _tensor_index.assign(static_cast<size_t>(kInkling2RoleCount) * slots, nullptr);
    for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
    {
        const auto role = static_cast<Inkling2TensorRole>(r);
        if (role == Inkling2TensorRole::ffn_gate_up_exps || role == Inkling2TensorRole::ffn_down_exps)
        {
            continue;
        }
        const uint32_t layer_count = inkling2_role_is_per_layer(role) ? _geometry.num_physical_layers : 1u;
        for (uint32_t li = 0u; li < layer_count; ++li)
        {
            const uint32_t layer = inkling2_role_is_per_layer(role) ? li : kInkling2GlobalLayer;
            const uint32_t slot = layer == kInkling2GlobalLayer ? _geometry.num_physical_layers : layer;
            _tensor_index[static_cast<size_t>(r) * slots + slot] = _weights->persistent(role, layer);
        }
    }
    return Status::success();
}

const Inkling2PersistentTensor *Inkling2Engine::tensor(Inkling2TensorRole role,
                                                       uint32_t layer) const noexcept
{
    const uint32_t slots = _geometry.num_physical_layers + 1u;
    const uint32_t slot = layer == kInkling2GlobalLayer ? _geometry.num_physical_layers : layer;
    const auto index = static_cast<size_t>(role) * slots + slot;
    return index < _tensor_index.size() ? _tensor_index[index] : nullptr;
}

compute::BufferView<float> Inkling2Engine::scales_or_dummy(const Inkling2PersistentTensor &t) const noexcept
{
    return t.is_dense ? _dummy_scales.view()
                      : (static_cast<bool>(t.scales) ? t.scales : _dummy_scales.view());
}

Status Inkling2Engine::err_missing(Inkling2TensorRole role, uint32_t layer) const noexcept
{
    return err_engine(StatusCode::internal_error, "required weight is missing from the store",
                      inkling2_tensor_gguf_name(role, layer, _geometry));
}

Status Inkling2Engine::commit_and_wait() noexcept
{
    *_stream << _cmd.commit() << compute::synchronize();
    _cmd.clear();
    return Status::success();
}

Status Inkling2Engine::submit() noexcept
{
    *_stream << _cmd.commit();
    _cmd.clear();
    if (_bench_ctx.sync_per_kernel())
    {
        *_stream << compute::synchronize();
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Small operators.
// ---------------------------------------------------------------------------
Status Inkling2Engine::project(Inkling2TensorRole role, uint32_t ip, compute::BufferView<float> x,
                               compute::BufferView<float> y, uint32_t rows, uint32_t outputs,
                               uint32_t contraction) noexcept
{
    const auto *w = tensor(role, ip);
    if (w == nullptr)
    {
        return err_missing(role, ip);
    }
    // `output` (the LM head) is stored with the PADDED vocabulary rows and the
    // engine only reads the first `outputs` rows, so rows >= outputs is legal.
    if (w->is_dense || w->rows < outputs || w->cols != contraction)
    {
        return err_engine(StatusCode::internal_error, "packed projection geometry mismatch",
                          luisa::string{inkling2_tensor_role_name(role)});
    }
    return _ops->packed_matmul_with_format(_cmd, w->storage, w->scale_group, x, w->data,
                                           scales_or_dummy(*w), y, rows, outputs, contraction);
}

Status Inkling2Engine::mix_blocks(compute::BufferView<float> states, uint32_t num_blocks,
                                  compute::BufferView<float> cur, Inkling2TensorRole query_role,
                                  uint32_t ip, uint32_t nq, compute::BufferView<float> out,
                                  uint32_t tokens) noexcept
{
    const auto *query = tensor(query_role, ip);
    if (query == nullptr || !query->is_dense)
    {
        return err_missing(query_role, ip);
    }
    return _ops->attn_res_mix(_cmd, states, cur, query->f32, out, num_blocks, tokens,
                              _geometry.hidden_size, nq, 1.0e-6f);
}

Status Inkling2Engine::apply_control(uint32_t ip, uint32_t ctrl, uint32_t message_index,
                                     compute::BufferView<float> target, uint32_t tokens) noexcept
{
    static constexpr Inkling2TensorRole down_roles[4] = {
        Inkling2TensorRole::loop_q_ctrl_down, Inkling2TensorRole::loop_k_ctrl_down,
        Inkling2TensorRole::loop_v_ctrl_down, Inkling2TensorRole::loop_ffn_ctrl_down};
    static constexpr Inkling2TensorRole gain_roles[4] = {
        Inkling2TensorRole::loop_q_ctrl_gain, Inkling2TensorRole::loop_k_ctrl_gain,
        Inkling2TensorRole::loop_v_ctrl_gain, Inkling2TensorRole::loop_ffn_ctrl_gain};
    static constexpr Inkling2TensorRole forget_roles[4] = {
        Inkling2TensorRole::loop_q_ctrl_forget, Inkling2TensorRole::loop_k_ctrl_forget,
        Inkling2TensorRole::loop_v_ctrl_forget, Inkling2TensorRole::loop_ffn_ctrl_forget};
    const uint32_t H = _geometry.hidden_size;
    const uint32_t R = _geometry.loop_gate_rank;
    const auto message = _messages.view().subview(static_cast<uint64_t>(message_index) * tokens * H,
                                                  static_cast<size_t>(tokens) * H);
    if (auto s = _ops->ctrl_concat(_cmd, target, message, _ctrl_concat.view(), tokens, H, 1.0e-6f);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(down_roles[ctrl], ip, _ctrl_concat.view(), _ctrl_h.view(), tokens, R, 2u * H);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(gain_roles[ctrl], ip, _ctrl_h.view(), _ctrl_gain.view(), tokens, H, R);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(forget_roles[ctrl], ip, _ctrl_h.view(), _ctrl_forget.view(), tokens, H, R);
        !s.ok())
    {
        return s;
    }
    return _ops->ctrl_apply(_cmd, target, message, _ctrl_gain.view(), _ctrl_forget.view(), target,
                            tokens * H);
}

// ---------------------------------------------------------------------------
// One layer visit.
// ---------------------------------------------------------------------------
Status Inkling2Engine::run_layer(uint32_t pass, uint32_t ip, uint32_t T) noexcept
{
    const auto &g = _geometry;
    const uint32_t H = g.hidden_size;
    const uint32_t Q = g.q_dim();
    const uint32_t KV = g.kv_dim();
    const uint32_t NH = g.num_attention_heads;
    const uint32_t NKV = g.num_kv_heads;
    const uint32_t D = g.head_dim;
    const uint32_t R = g.rel_dim();
    const uint32_t KERNEL = g.sconv_kernel_size;
    const uint32_t C = g.conv_channels();
    const bool swa = g.is_swa_layer(ip);
    const bool core = g.is_core_layer(ip);
    const bool controlled = pass > 0u && core;
    const uint32_t il = pass == 0u ? ip : g.virtual_layer_slot(pass, ip);
    const auto cur = _cur.view();
    const auto size_th = static_cast<size_t>(T) * H;

    // ---- cross-pass messages ------------------------------------------------
    if (controlled)
    {
        const uint32_t bank_count = _bank_count;
        if (auto s = mix_blocks(_bank_states.view(), bank_count, _bank_out.view(),
                                Inkling2TensorRole::loop_msg_query, ip, 4u, _messages.view(), T);
            !s.ok())
        {
            return s;
        }
    }

    // ---- AttnRes pre-mix ----------------------------------------------------
    if (auto s = _ops->copy(_cmd, cur, _inp_sa.view(), T * H); !s.ok())
    {
        return s;
    }
    if (ip == 0u)
    {
        for (auto &buffer : _attn_in)
        {
            if (auto s = _ops->copy(_cmd, cur, buffer.view(), T * H); !s.ok())
            {
                return s;
            }
        }
    }
    else
    {
        const uint32_t nq = swa ? 1u : 3u;
        if (auto s = mix_blocks(_blocks.view(), _num_blocks, cur, Inkling2TensorRole::attn_res_query,
                                ip, nq, _mix_out.view(), T);
            !s.ok())
        {
            return s;
        }
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            const uint32_t source = swa ? 0u : j;
            const auto piece = _mix_out.view().subview(static_cast<uint64_t>(source) * size_th, size_th);
            if (auto s = _ops->copy(_cmd, piece, _attn_in[j].view(), T * H); !s.ok())
            {
                return s;
            }
        }
    }

    // ---- cross-pass control -------------------------------------------------
    if (controlled)
    {
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            if (auto s = apply_control(ip, j, j, _attn_in[j].view(), T); !s.ok())
            {
                return s;
            }
        }
    }

    // ---- input norms --------------------------------------------------------
    if (swa && pass == 0u)
    {
        const auto *norm = tensor(Inkling2TensorRole::attn_norm, ip);
        if (norm == nullptr)
        {
            return err_missing(Inkling2TensorRole::attn_norm, ip);
        }
        if (auto s = _ops->rmsnorm_rows(_cmd, _attn_in[0].view(), norm->f32, _attn_in[0].view(), T, H,
                                        g.rms_norm_eps, true);
            !s.ok())
        {
            return s;
        }
        for (uint32_t j = 1u; j < 3u; ++j)
        {
            if (auto s = _ops->copy(_cmd, _attn_in[0].view(), _attn_in[j].view(), T * H); !s.ok())
            {
                return s;
            }
        }
    }
    else if (swa)
    {
        const auto *norm = tensor(Inkling2TensorRole::attn_norm, ip);
        if (norm == nullptr)
        {
            return err_missing(Inkling2TensorRole::attn_norm, ip);
        }
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            if (auto s = _ops->rmsnorm_rows(_cmd, _attn_in[j].view(), norm->f32,
                                            _attn_in[j].view(), T, H, g.rms_norm_eps, true);
                !s.ok())
            {
                return s;
            }
        }
    }
    else
    {
        static constexpr Inkling2TensorRole norm_roles[3] = {
            Inkling2TensorRole::attn_q_inp_norm, Inkling2TensorRole::attn_k_inp_norm,
            Inkling2TensorRole::attn_v_inp_norm};
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            const auto *norm = tensor(norm_roles[j], ip);
            if (norm == nullptr)
            {
                return err_missing(norm_roles[j], ip);
            }
            if (auto s = _ops->rmsnorm_rows(_cmd, _attn_in[j].view(), norm->f32,
                                            _attn_in[j].view(), T, H, g.rms_norm_eps, true);
                !s.ok())
            {
                return s;
            }
        }
    }

    // ---- projections + shortconvs ------------------------------------------
    if (auto s = project(Inkling2TensorRole::attn_q, ip, _attn_in[0].view(), _q.view(), T, Q, H);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(Inkling2TensorRole::attn_rel, ip, _attn_in[0].view(), _r.view(), T, R, H);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(Inkling2TensorRole::attn_sink_proj, ip, _attn_in[0].view(),
                         _sinks.view(), T, NH, H);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(Inkling2TensorRole::attn_k, ip, _attn_in[1].view(), _k.view(), T, KV, H);
        !s.ok())
    {
        return s;
    }
    auto hist = _state->conv_history_view(il);
    auto run_kv_conv = [&](Inkling2TensorRole conv_role, Inkling2TensorRole dyn_role,
                           uint32_t channel_offset, compute::BufferView<float> dyn_source,
                           compute::BufferView<float> source,
                           compute::BufferView<float> target) -> Status {
        bool has_dyn = false;
        if (!swa)
        {
            if (auto s = project(dyn_role, ip, dyn_source, _dyn.view(), T, KERNEL * NKV, H); !s.ok())
            {
                return s;
            }
            has_dyn = true;
        }
        const auto *weight = tensor(conv_role, ip);
        if (weight == nullptr)
        {
            return err_missing(conv_role, ip);
        }
        const auto history = hist.subview(channel_offset, static_cast<size_t>(hist.size()) - channel_offset);
        const float inv_scale = 1.0f / std::sqrt(has_dyn ? 2.0f * KERNEL + 1.0f
                                                        : static_cast<float>(KERNEL) + 1.0f);
        if (auto s = _ops->shortconv4(_cmd, source, weight->f32, _dyn.view(), history, history,
                                      _dummy_scales.view(), _conv_tmp.view(), T, KV, NKV, D, C,
                                      has_dyn, false, inv_scale);
            !s.ok())
        {
            return s;
        }
        return _ops->copy(_cmd, _conv_tmp.view(), target, T * KV);
    };
    if (auto s = run_kv_conv(Inkling2TensorRole::attn_k_conv, Inkling2TensorRole::attn_k_conv_proj,
                             0u, _attn_in[1].view(), _k.view(), _k.view());
        !s.ok())
    {
        return s;
    }
    if (auto s = project(Inkling2TensorRole::attn_v, ip, _attn_in[2].view(), _v.view(), T, KV, H);
        !s.ok())
    {
        return s;
    }
    if (auto s = run_kv_conv(Inkling2TensorRole::attn_v_conv, Inkling2TensorRole::attn_v_conv_proj,
                             KV, _attn_in[2].view(), _v.view(), _v.view());
        !s.ok())
    {
        return s;
    }

    // ---- head clipping, V norm, tau ----------------------------------------
    const auto *q_clip = tensor(Inkling2TensorRole::attn_q_clip, ip);
    const auto *rel_clip = tensor(Inkling2TensorRole::attn_rel_clip, ip);
    if (q_clip == nullptr || rel_clip == nullptr)
    {
        return err_missing(Inkling2TensorRole::attn_q_clip, ip);
    }
    if (auto s = _ops->head_clip(_cmd, _q.view(), q_clip->f32, _tau.view(), T, NH, D, 0u,
                                 g.qk_l2_clip, true, !swa, g.rms_norm_eps);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->head_clip(_cmd, _k.view(), q_clip->f32, _tau.view(), T, NKV, D, 1u,
                                 g.qk_l2_clip, false, false, g.rms_norm_eps);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->head_clip(_cmd, _v.view(), q_clip->f32, _tau.view(), T, NKV, D, 2u, 0.0f,
                                 false, false, g.rms_norm_eps);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->head_clip(_cmd, _r.view(), rel_clip->f32, _tau.view(), T, NH, g.d_rel, 3u,
                                 g.rel_l2_clip, true, !swa, g.rms_norm_eps);
        !s.ok())
    {
        return s;
    }

    // ---- KV append + bias + attention -------------------------------------
    const bool is_ring = swa;
    if (auto s = _ops->kv_append(_cmd, _k.view(), _v.view(), _state->k_view(il),
                                 _state->v_view(il), _position, T, KV, _state->swa_capacity(),
                                 is_ring);
        !s.ok())
    {
        return s;
    }
    const auto *rel_bias = tensor(Inkling2TensorRole::attn_rel_bias, ip);
    if (rel_bias == nullptr)
    {
        return err_missing(Inkling2TensorRole::attn_rel_bias, ip);
    }
    if (auto s = _ops->rel_bias(_cmd, _r.view(), rel_bias->f32, _sinks.view(), _bias.view(), T, NH,
                                g.d_rel, g.rel_extent);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(Inkling2TensorRole::attn_gate, ip, _attn_in[0].view(), _gate.view(), T, Q, H);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->rel_attention(_cmd, _q.view(), _state->k_view(il), _state->v_view(il),
                                     _bias.view(), _gate.view(), _attn_out.view(), T, _position,
                                     NH, NKV, D, KV, g.rel_extent, g.sliding_window_size,
                                     _state->swa_capacity(), is_ring);
        !s.ok())
    {
        return s;
    }

    // ---- output projection, post conv, block boundary ----------------------
    if (auto s = project(Inkling2TensorRole::attn_o, ip, _attn_out.view(), _conv_h.view(), T, H, Q);
        !s.ok())
    {
        return s;
    }
    const auto *post_conv = tensor(Inkling2TensorRole::attn_post_conv, ip);
    if (post_conv == nullptr)
    {
        return err_missing(Inkling2TensorRole::attn_post_conv, ip);
    }
    const bool boundary = (ip % g.attn_res_block_size) == 0u;
    const auto post_history = hist.subview(2u * KV, static_cast<size_t>(hist.size()) - 2u * KV);
    const float post_scale = 1.0f / std::sqrt(static_cast<float>(KERNEL) + 1.0f);
    if (auto s = _ops->shortconv4(_cmd, _conv_h.view(), post_conv->f32, _dyn.view(), post_history,
                                  post_history, _inp_sa.view(), cur, T, H, 0u, 0u, C, false,
                                  !boundary, post_scale);
        !s.ok())
    {
        return s;
    }
    if (boundary)
    {
        if (_num_blocks >= g.num_blocks())
        {
            return err_engine(StatusCode::internal_error, "AttnRes block stack overflow");
        }
        const auto destination = _blocks.view().subview(static_cast<uint64_t>(_num_blocks) * size_th,
                                                        size_th);
        if (auto s = _ops->copy(_cmd, _inp_sa.view(), destination, T * H); !s.ok())
        {
            return s;
        }
        ++_num_blocks;
    }

    // ---- MoE FFN -----------------------------------------------------------
    if (auto s = run_moe(pass, ip, il, T); !s.ok())
    {
        return s;
    }
    // Optional speculative-decoding tap: capture the post-visit hidden state.
    capture_tap(il, _cur.view(), T);
    (void)controlled;
    (void)ctrl_is_ffn;
    return Status::success();
}

// ---------------------------------------------------------------------------
// MoE sub-block with the host-waits-for-device router contract.
// ---------------------------------------------------------------------------
Status Inkling2Engine::run_moe(uint32_t pass, uint32_t ip, uint32_t il, uint32_t T) noexcept
{
    const auto &g = _geometry;
    const uint32_t H = g.hidden_size;
    const uint32_t E = g.moe_num_experts;
    const uint32_t K = g.moe_top_k;
    const uint32_t I = g.moe_intermediate_size;
    const bool controlled = pass > 0u && g.is_core_layer(ip);

    if (auto s = _ops->copy(_cmd, _cur.view(), _ffn_inp.view(), T * H); !s.ok())
    {
        return s;
    }
    if (auto s = mix_blocks(_blocks.view(), _num_blocks, _cur.view(),
                            Inkling2TensorRole::ffn_res_query, ip, 1u, _mix_out.view(), T);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->copy(_cmd, _mix_out.view(), _cur.view(), T * H); !s.ok())
    {
        return s;
    }
    if (controlled)
    {
        if (auto s = apply_control(ip, 3u, 3u, _cur.view(), T); !s.ok())
        {
            return s;
        }
    }
    const auto *ffn_norm = tensor(Inkling2TensorRole::ffn_norm, ip);
    if (ffn_norm == nullptr)
    {
        return err_missing(Inkling2TensorRole::ffn_norm, ip);
    }
    if (auto s = _ops->rmsnorm_rows(_cmd, _cur.view(), ffn_norm->f32, _moe_x.view(), T, H,
                                    g.rms_norm_eps, true);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(Inkling2TensorRole::ffn_gate_inp, ip, _moe_x.view(), _router_logits.view(),
                         T, E, H);
        !s.ok())
    {
        return s;
    }
    const auto *bias = tensor(Inkling2TensorRole::exp_probs_b, ip);
    const bool has_bias = bias != nullptr;
    if (auto s = _ops->router_topk(_cmd, _router_logits.view(),
                                   has_bias ? bias->f32 : _dummy_scales.view(),
                                   _router_indices.view(), _router_weights.view(), T, E, K,
                                   g.route_scale, has_bias);
        !s.ok())
    {
        return s;
    }
    // ---- host waits for the device routing result --------------------------
    _host_router_indices.resize(static_cast<size_t>(T) * K);
    _cmd << _router_indices.view().subview(0u, static_cast<size_t>(T) * K)
                .copy_to(luisa::span<uint32_t>{_host_router_indices.data(),
                                               static_cast<size_t>(T) * K});
    if (auto s = commit_and_wait(); !s.ok())
    {
        return s;
    }
    // Residency counts from the LRU cache (resident experts first in the waves).
    _host_expert_counts.assign(E, 0u);
    for (uint32_t i = 0u; i < T * K; ++i)
    {
        const uint32_t e = _host_router_indices[i];
        if (e >= E)
        {
            return err_engine(StatusCode::internal_error, "router produced an out-of-range expert id",
                              std::to_string(e).c_str());
        }
        ++_host_expert_counts[e];
    }
    _host_expert_begin.resize(static_cast<size_t>(E) + 1u);
    _host_expert_begin[0] = 0u;
    for (uint32_t e = 0u; e < E; ++e)
    {
        _host_expert_begin[e + 1u] = _host_expert_begin[e] + _host_expert_counts[e];
    }
    _host_expert_cursor.assign(E, 0u);
    _host_sorted_tokens.resize(static_cast<size_t>(T) * K);
    _host_sorted_slots.resize(static_cast<size_t>(T) * K);
    _host_unique_experts.clear();
    for (uint32_t t = 0u; t < T; ++t)
    {
        for (uint32_t k = 0u; k < K; ++k)
        {
            const uint32_t e = _host_router_indices[static_cast<size_t>(t) * K + k];
            const uint32_t slot = t * K + k;
            const uint32_t position = _host_expert_begin[e] + (_host_expert_cursor[e]++);
            _host_sorted_tokens[position] = t;
            _host_sorted_slots[position] = slot;
        }
    }
    for (uint32_t e = 0u; e < E; ++e)
    {
        if (_host_expert_counts[e] != 0u)
        {
            _host_unique_experts.push_back(e);
        }
    }
    // Resident experts first (zero evictions, zero uploads), then ascending id.
    std::stable_sort(_host_unique_experts.begin(), _host_unique_experts.end(),
                     [this, ip](uint32_t a, uint32_t b) {
                         const bool ra = _weights->is_expert_resident(ip, a);
                         const bool rb = _weights->is_expert_resident(ip, b);
                         if (ra != rb)
                         {
                             return ra;
                         }
                         return a < b;
                     });
    // The upload staging for a whole wave lives in ONE persistently sized vector:
    // every expert's (token, slot) slice occupies its own disjoint range, so a
    // copy recorded for expert j can never be overwritten by expert j+1 before
    // the wave is submitted (the aliasing hazard of a per-expert scratch vector).
    _host_wave_tokens.resize(static_cast<size_t>(T) * K);
    _host_wave_slots.resize(static_cast<size_t>(T) * K);
    const uint32_t max_wave = std::max(1u, _weights->max_wave_experts());
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t evictions = 0u;
    uint64_t uploaded = 0u;
    uint64_t waves = 0u;
    for (uint32_t wave_begin = 0u; wave_begin < _host_unique_experts.size(); wave_begin += max_wave)
    {
        ++waves;
        const uint32_t wave_end = std::min<uint32_t>(wave_begin + max_wave,
                                                     static_cast<uint32_t>(_host_unique_experts.size()));
        const auto wave_ids = luisa::span<const uint32_t>{_host_unique_experts.data() + wave_begin,
                                                          wave_end - wave_begin};
        auto guard = _weights->acquire_expert_wave(ip, wave_ids);
        if (!guard.ok())
        {
            return guard.status;
        }
        hits += guard.value->cache_hits();
        misses += guard.value->cache_misses();
        evictions += guard.value->evictions_delta();
        uploaded += guard.value->upload_bytes_delta();
        for (const auto &view : guard.value->views())
        {
            const uint32_t e = view.expert_id;
            const uint32_t begin = _host_expert_begin[e];
            const uint32_t count = _host_expert_counts[e];
            if (count == 0u)
            {
                continue;
            }
            for (uint32_t i = 0u; i < count; ++i)
            {
                _host_wave_tokens[begin + i] = _host_sorted_tokens[begin + i];
                _host_wave_slots[begin + i] = _host_sorted_slots[begin + i];
            }
            _cmd << _token_perm.view().subview(0u, count)
                        .copy_from(luisa::span<const uint32_t>{_host_wave_tokens.data() + begin,
                                                               count});
            _cmd << _slot_ids.view().subview(0u, count)
                        .copy_from(luisa::span<const uint32_t>{_host_wave_slots.data() + begin,
                                                               count});
            if (auto s = _ops->gather_rows(_cmd, _moe_x.view(), _token_perm.view(),
                                           _x_grouped.view(), count, H);
                !s.ok())
            {
                return s;
            }
            if (auto s = _ops->packed_matmul(_cmd, _x_grouped.view(), view.gate_up,
                                             view.scales_gate_up, _expert_gu.view(), count,
                                             g.gate_up_cols(), H);
                !s.ok())
            {
                return s;
            }
            if (auto s = _ops->situ(_cmd, _expert_gu.view(), _expert_act.view(), count, I,
                                    g.situ_beta, g.situ_linear_beta);
                !s.ok())
            {
                return s;
            }
            if (auto s = _ops->packed_matmul(_cmd, _expert_act.view(), view.down,
                                             view.scales_down, _expert_y.view(), count, H, I);
                !s.ok())
            {
                return s;
            }
            if (auto s = _ops->scatter_rows(_cmd, _expert_y.view(), _slot_ids.view(),
                                            _slot_outs.view(), count, H);
                !s.ok())
            {
                return s;
            }
        }
        // CRITICAL: submit the wave BEFORE the guard unpins it.
        if (auto s = submit(); !s.ok())
        {
            return s;
        }
    }
    if (auto s = _ops->moe_reduce(_cmd, _slot_outs.view(), _router_weights.view(),
                                  _slot_rows.view(), _moe_out.view(), T, K, H);
        !s.ok())
    {
        return s;
    }
    const auto *post_conv = tensor(Inkling2TensorRole::ffn_post_conv, ip);
    if (post_conv == nullptr)
    {
        return err_missing(Inkling2TensorRole::ffn_post_conv, ip);
    }
    auto hist = _state->conv_history_view(il);
    const uint32_t offset = 2u * g.kv_dim() + H;
    const auto post_history = hist.subview(offset, static_cast<size_t>(hist.size()) - offset);
    const float inv_scale = 1.0f / std::sqrt(static_cast<float>(g.sconv_kernel_size) + 1.0f);
    if (auto s = _ops->shortconv4(_cmd, _moe_out.view(), post_conv->f32, _dyn.view(),
                                  post_history, post_history, _ffn_inp.view(), _cur.view(), T, H,
                                  0u, 0u, g.conv_channels(), false, true, inv_scale);
        !s.ok())
    {
        return s;
    }
    INKLING2_BENCH_COUNT(_bench_ctx, Inkling2BenchCounter::moe_cache_hits, hits);
    INKLING2_BENCH_COUNT(_bench_ctx, Inkling2BenchCounter::moe_cache_misses, misses);
    INKLING2_BENCH_COUNT(_bench_ctx, Inkling2BenchCounter::moe_evictions, evictions);
    INKLING2_BENCH_COUNT(_bench_ctx, Inkling2BenchCounter::moe_upload_bytes, uploaded);
    INKLING2_BENCH_COUNT(_bench_ctx, Inkling2BenchCounter::moe_waves, waves);
    INKLING2_BENCH_COUNT(_bench_ctx, Inkling2BenchCounter::moe_experts_loaded, misses);
    INKLING2_BENCH_COUNT(_bench_ctx, Inkling2BenchCounter::layers_visited, 1u);
    return Status::success();
}

// ---------------------------------------------------------------------------
// Forward pass.
// ---------------------------------------------------------------------------
Status Inkling2Engine::forward(luisa::span<const uint32_t> tokens,
                               luisa::vector<float> *logits_out) noexcept
{
    const auto &g = _geometry;
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    const uint32_t H = g.hidden_size;
    const uint32_t V = g.vocab_size_unpadded;
    if (T == 0u)
    {
        return err_engine(StatusCode::invalid_argument, "empty token batch");
    }
    if (T > _options.max_prefill_chunk)
    {
        return err_engine(StatusCode::invalid_argument, "token batch exceeds max_prefill_chunk");
    }
    if (_position + T > _options.max_context)
    {
        return err_engine(StatusCode::out_of_memory, "context window exceeded",
                          std::to_string(_position + T).c_str());
    }
    for (uint32_t t = 0u; t < T; ++t)
    {
        if (tokens[t] >= V)
        {
            return err_engine(StatusCode::invalid_argument, "token id outside the vocabulary",
                              std::to_string(tokens[t]).c_str());
        }
    }
    _host_ids.assign(tokens.begin(), tokens.end());
    _host_tau.resize(T);
    for (uint32_t t = 0u; t < T; ++t)
    {
        _host_tau[t] = g.position_log_scale(_position + t);
    }
    _cmd << _ids_dev.view().subview(0u, T)
                .copy_from(luisa::span<const uint32_t>{_host_ids.data(), T});
    _cmd << _tau.view().subview(0u, T)
                .copy_from(luisa::span<const float>{_host_tau.data(), T});

    // ---- embedding + token norm -------------------------------------------
    const auto *embedding = tensor(Inkling2TensorRole::token_embd, kInkling2GlobalLayer);
    const auto *tok_norm = tensor(Inkling2TensorRole::token_embd_norm, kInkling2GlobalLayer);
    if (embedding == nullptr || tok_norm == nullptr)
    {
        return err_missing(Inkling2TensorRole::token_embd, kInkling2GlobalLayer);
    }
    if (auto s = _ops->embed(_cmd, _ids_dev.view(), embedding->data, scales_or_dummy(*embedding),
                             _cur.view(), T, H, g.vocab_size_padded);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->rmsnorm_rows(_cmd, _cur.view(), tok_norm->f32, _cur.view(), T, H,
                                    g.rms_norm_eps, true);
        !s.ok())
    {
        return s;
    }

    // ---- prelude -----------------------------------------------------------
    _num_blocks = 0u;
    _bank_count = 0u;
    for (uint32_t ip = 0u; ip < g.loop_core_start; ++ip)
    {
        if (auto s = run_layer(0u, ip, T); !s.ok())
        {
            return s;
        }
    }
    if (auto s = _ops->copy(_cmd, _cur.view(), _prelude.view(), T * H); !s.ok())
    {
        return s;
    }
    if (_num_blocks > 0u)
    {
        if (auto s = _ops->copy(_cmd, _blocks.view(), _prelude_blocks.view(),
                                static_cast<uint32_t>(_num_blocks) * T * H);
            !s.ok())
        {
            return s;
        }
    }
    _num_prelude_blocks = _num_blocks;

    // ---- looped core -------------------------------------------------------
    for (uint32_t pass = 0u; pass < g.loop_num_passes; ++pass)
    {
        if (pass > 0u)
        {
            if (auto s = _ops->copy(_cmd, _cur.view(), _bank_out.view(), T * H); !s.ok())
            {
                return s;
            }
            const uint32_t bank_count = _num_blocks > _num_prelude_blocks + 1u
                                            ? _num_blocks - _num_prelude_blocks - 1u
                                            : 0u;
            _bank_count = bank_count;
            if (bank_count > 0u)
            {
                const auto source = _blocks.view().subview(
                    static_cast<uint64_t>(_num_prelude_blocks + 1u) * T * H,
                    static_cast<size_t>(bank_count) * T * H);
                if (auto s = _ops->copy(_cmd, source, _bank_states.view(), bank_count * T * H);
                    !s.ok())
                {
                    return s;
                }
            }
            if (auto s = _ops->copy(_cmd, _prelude.view(), _cur.view(), T * H); !s.ok())
            {
                return s;
            }
            if (_num_prelude_blocks > 0u)
            {
                if (auto s = _ops->copy(_cmd, _prelude_blocks.view(), _blocks.view(),
                                        static_cast<uint32_t>(_num_prelude_blocks) * T * H);
                    !s.ok())
                {
                    return s;
                }
            }
            _num_blocks = _num_prelude_blocks;
        }
        for (uint32_t ip = g.loop_core_start; ip < g.loop_core_end; ++ip)
        {
            if (auto s = run_layer(pass, ip, T); !s.ok())
            {
                return s;
            }
        }
    }

    // ---- epilogue ----------------------------------------------------------
    for (uint32_t ip = g.loop_core_end; ip < g.num_physical_layers; ++ip)
    {
        if (auto s = run_layer(0u, ip, T); !s.ok())
        {
            return s;
        }
    }

    // ---- output head -------------------------------------------------------
    if (auto s = mix_blocks(_blocks.view(), _num_blocks, _cur.view(),
                            Inkling2TensorRole::output_res_query, kInkling2GlobalLayer, 1u,
                            _mix_out.view(), T);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->copy(_cmd, _mix_out.view(), _cur.view(), T * H); !s.ok())
    {
        return s;
    }
    const auto *out_norm = tensor(Inkling2TensorRole::output_norm, kInkling2GlobalLayer);
    if (out_norm == nullptr)
    {
        return err_missing(Inkling2TensorRole::output_norm, kInkling2GlobalLayer);
    }
    if (auto s = _ops->rmsnorm_rows(_cmd, _cur.view(), out_norm->f32, _cur.view(), T, H,
                                    g.rms_norm_eps, true);
        !s.ok())
    {
        return s;
    }
    // Final hidden-state tap (tap index == num_virtual_layers()).
    capture_tap(g.num_virtual_layers(), _cur.view(), T);
    _host_ids[0] = T - 1u;
    _cmd << _lm_index.view().copy_from(luisa::span<const uint32_t>{_host_ids.data(), 1u});
    if (auto s = _ops->gather_rows(_cmd, _cur.view(), _lm_index.view(), _lm_row.view(), 1u, H);
        !s.ok())
    {
        return s;
    }
    if (auto s = project(Inkling2TensorRole::output, kInkling2GlobalLayer, _lm_row.view(),
                         _logits_dev.view(), 1u, V, H);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->logit_softcap(_cmd, _logits_dev.view(), V, g.final_logit_softcap); !s.ok())
    {
        return s;
    }
    if (logits_out != nullptr)
    {
        _host_logits.resize(V);
        _cmd << _logits_dev.view().subview(0u, V)
                    .copy_to(luisa::span<float>{_host_logits.data(), V});
    }
    if (auto s = commit_and_wait(); !s.ok())
    {
        return s;
    }
    if (logits_out != nullptr)
    {
        logits_out->assign(_host_logits.begin(), _host_logits.end());
    }
    _position += T;
    return Status::success();
}

void Inkling2Engine::capture_tap(uint32_t tap_id, compute::BufferView<float> src,
                                 uint32_t tokens) noexcept
{
    if (_tap_count == 0u || !_taps_dev || tokens == 0u)
    {
        return;
    }
    const uint32_t H = _geometry.hidden_size;
    const uint32_t context = _options.max_context;
    for (uint32_t j = 0u; j < _tap_count; ++j)
    {
        if (_tap_layers[j] != tap_id) { continue; }
        const uint64_t offset =
            static_cast<uint64_t>(j) * context * H + static_cast<uint64_t>(_position) * H;
        auto dst = _taps_dev.view().subview(offset, static_cast<size_t>(tokens) * H);
        (void)_ops->copy(_cmd, src, dst, tokens * H);
    }
}

Status Inkling2Engine::read_taps(uint32_t token_begin, uint32_t token_count,
                                 luisa::vector<float> &out) noexcept
{
    if (_tap_count == 0u || !_taps_dev)
    {
        return err_engine(StatusCode::invalid_argument, "tap capture is not enabled on this engine");
    }
    if (token_count == 0u || static_cast<uint64_t>(token_begin) + token_count > _position ||
        static_cast<uint64_t>(token_begin) + token_count > _options.max_context)
    {
        return err_engine(StatusCode::invalid_argument, "tap token range is out of bounds",
                          std::to_string(token_begin).c_str());
    }
    const uint32_t H = _geometry.hidden_size;
    const size_t per_tap = static_cast<size_t>(token_count) * H;
    luisa::vector<float> tmp(static_cast<size_t>(_tap_count) * per_tap, 0.0f);
    for (uint32_t j = 0u; j < _tap_count; ++j)
    {
        const uint64_t offset = static_cast<uint64_t>(j) * _options.max_context * H +
                                static_cast<uint64_t>(token_begin) * H;
        auto src = _taps_dev.view().subview(offset, per_tap);
        _cmd << src.copy_to(luisa::span<float>{tmp.data() + j * per_tap, per_tap});
    }
    if (auto s = commit_and_wait(); !s.ok()) { return s; }
    out.assign(static_cast<size_t>(token_count) * _tap_count * H, 0.0f);
    for (uint32_t t = 0u; t < token_count; ++t)
    {
        for (uint32_t j = 0u; j < _tap_count; ++j)
        {
            const float *src = tmp.data() + j * per_tap + static_cast<size_t>(t) * H;
            float *dst = out.data() + (static_cast<size_t>(t) * _tap_count + j) * H;
            std::memcpy(dst, src, static_cast<size_t>(H) * sizeof(float));
        }
    }
    return Status::success();
}

Status Inkling2Engine::reset() noexcept
{
    if (auto s = _state->reset(*_stream); !s.ok())
    {
        return s;
    }
    _position = 0u;
    _num_blocks = 0u;
    _num_prelude_blocks = 0u;
    return Status::success();
}

Status Inkling2Engine::prefill(luisa::span<const uint32_t> tokens,
                               luisa::vector<float> *logits_out) noexcept
{
    const uint32_t chunk = _options.max_prefill_chunk;
    if (tokens.empty())
    {
        return err_engine(StatusCode::invalid_argument, "empty prompt");
    }
    uint32_t offset = 0u;
    while (offset < tokens.size())
    {
        const uint32_t count = static_cast<uint32_t>(
            std::min<size_t>(chunk, tokens.size() - offset));
        const bool last = offset + count == tokens.size();
        const auto piece = luisa::span<const uint32_t>{tokens.data() + offset, count};
        if (auto s = forward(piece, last ? logits_out : nullptr); !s.ok())
        {
            return s;
        }
        offset += count;
    }
    return Status::success();
}

Status Inkling2Engine::decode(uint32_t token, luisa::vector<float> *logits_out) noexcept
{
    return forward(luisa::span<const uint32_t>{&token, 1u}, logits_out);
}

Result<uint32_t> Inkling2Engine::sample_next_token(
    luisa::span<const float> logits, const luisa::inference::QwenSampleOptions &options,
    uint64_t draw_index) noexcept
{
    return luisa::inference::qwen_sample(logits, options, draw_index);
}

Inkling2MemSnapshot Inkling2Engine::memory_snapshot() noexcept
{
    update_memory_snapshot();
    return _bench_ctx.memory();
}

void Inkling2Engine::update_memory_snapshot() noexcept
{
    Inkling2MemSnapshot snapshot;
    const auto stats = _weights ? _weights->buffer_stats() : luisa::inference::ReadOnlyBufferStats{};
    snapshot.vram_persistent_weights = stats.persistent_bytes;
    snapshot.vram_offload_resident = stats.resident_bytes > stats.persistent_bytes
                                         ? stats.resident_bytes - stats.persistent_bytes
                                         : 0u;
    snapshot.vram_offload_free_heaps =
        static_cast<uint64_t>(stats.free_heap_count) * stats.page_size_bytes;
    snapshot.vram_kv_full = _state ? _state->full_kv_bytes() : 0u;
    snapshot.vram_kv_swa = _state ? _state->swa_kv_bytes() : 0u;
    snapshot.vram_conv_history = _state ? _state->conv_bytes() : 0u;
    snapshot.vram_activations = _activation_bytes;
    snapshot.vram_total_tracked = snapshot.vram_persistent_weights +
                                  snapshot.vram_offload_resident +
                                  snapshot.vram_offload_free_heaps +
                                  (_state ? _state->total_bytes() : 0u) + _activation_bytes;
    // Persist the true high-water mark across calls (a fresh local snapshot
    // always starts at 0, so comparing a local value never tracked a peak).
    _vram_peak_tracked = std::max(_vram_peak_tracked, snapshot.vram_total_tracked);
    snapshot.vram_peak_tracked = _vram_peak_tracked;
    uint64_t backend_total = 0u;
    uint64_t backend_free = 0u;
    if (_device != nullptr)
    {
        (void)luisa::inference::qwen_query_device_memory(*_device, backend_total, backend_free);
    }
    snapshot.vram_backend_free = backend_free;
    snapshot.vram_backend_total = backend_total;
    inkling2_process_memory(snapshot.host_process_rss, snapshot.host_peak_rss);
    _bench_ctx.set_memory(snapshot);
    _info.offload_resident_bytes = snapshot.vram_offload_resident;
    _info.total_tracked_bytes = snapshot.vram_total_tracked;
    _info.total_budget_bytes = _total_budget_bytes;
    _info.offload_pool_budget_bytes = _offload_pool_budget_bytes;
    _info.backend_total_bytes = backend_total;
    _info.backend_free_bytes = backend_free;
    if (_weights)
    {
        _info.cache_hits = _weights->cache_hits();
        _info.cache_misses = _weights->cache_misses();
        _info.evictions = _weights->evictions();
        _info.upload_bytes = _weights->upload_bytes();
        const auto stats = _weights->buffer_stats();
        _info.max_physical_pages = stats.max_physical_pages;
        _info.heap_alloc_count = stats.heap_alloc_count;
        _info.reload_count = stats.reload_count;
    }
}

}// namespace luisa::inkling2
