#include "train/kernels/train_gdn_executor.h"

#include <algorithm>
#include <cstdlib>
#include <limits>

#include <luisa/core/logging.h>

#include "inference/common/kernels/dsl_ops.h"

namespace luisa::qwen::train {
namespace {

using namespace luisa::compute;

[[nodiscard]] Status invalid(luisa::string message) {
    return Status::error(StatusCode::invalid_argument, std::move(message));
}
[[nodiscard]] Status internal(luisa::string message, luisa::string detail = {}) {
    return Status::error(StatusCode::internal_error, std::move(message), std::move(detail));
}
[[nodiscard]] constexpr uint64_t ceil_div64(uint64_t x, uint64_t d) noexcept {
    return x / d + (x % d != 0u ? 1u : 0u);
}
[[nodiscard]] bool recurrent_forced() noexcept {
    const auto *value = std::getenv("QWEN_TRAIN_GDN_BWD");
    return value != nullptr && luisa::string_view{value} == "recurrent";
}
template<typename... Views>
[[nodiscard]] bool vk_aligned(const Views &...views) noexcept {
    return ((views.offset_bytes() % 16u == 0u) && ...);
}
void sync_before_reallocation(Stream &stream) noexcept { stream << synchronize(); }
void sync_before_reallocation(QwenCommandBatch &batch) noexcept { batch.flush(true); }

template<typename Target, typename Dispatch>
[[nodiscard]] Status dispatch_dsl(Target &target, uint64_t threads, uint32_t block, Dispatch &&make) {
    if (threads == 0u) { return Status::success(); }
    auto plan = dsl::plan_qwen_threads(threads, block);
    if (!plan.ok()) { return std::move(plan.status); }
    target << make(plan.value->total_x, plan.value->total_y);
    return Status::success();
}
template<typename Target>
[[nodiscard]] Status emit_native(Target &target, luisa::unique_ptr<Command> command,
                                 luisa::string_view operation, luisa::string error) {
    if (command == nullptr) {
        return internal(luisa::format("native chunk WY/UT GDN {} dispatch failed", operation), std::move(error));
    }
    target << std::move(command);
    return Status::success();
}
void log_native_failure(luisa::string_view name, const Status &status) noexcept {
    LUISA_WARNING("qwen train P3 {} disabled: {} ({})", name, status.message, status.detail);
}

}// namespace

Status TrainGdnExecutor::create(Device &device) noexcept {
    _device = &device;
    _native_requested = !recurrent_forced();
    _fallback_fwd = device.compile(kernels::make_gdn_recurrent_train_fwd_kernel());
    _fallback_bwd = device.compile(kernels::make_gdn_recurrent_bwd_kernel());
    _reduce = device.compile(kernels::make_gdn_recurrent_reduce_qk_kernel());
    _backend = 0u;
    if (!_native_requested) {
        LUISA_INFO("qwen train P3 GDN executor: QWEN_TRAIN_GDN_BWD=recurrent; native routes off");
        return Status::success();
    }
    if (luisa::string_view{device.backend_name()} == "cuda") {
        if (auto status = _cuda.create(device); !status.ok()) { log_native_failure("CUDA NVRTC", status); }
        else { _backend = 1u; }
    } else if (luisa::string_view{device.backend_name()} == "vk") {
        if (auto status = _vk.create(device); !status.ok()) { log_native_failure("Vulkan cooperative-matrix", status); }
        else { _backend = 2u; }
    }
    return Status::success();
}

template<typename Target>
Status TrainGdnExecutor::_ensure_scratch(Target &target, uint32_t tokens, uint32_t v_heads) noexcept {
    if (tokens <= _scratch_tokens && v_heads <= _scratch_v_heads && _scratch_tokens != 0u) {
        return Status::success();
    }
    const auto new_tokens = std::max<size_t>(tokens, _scratch_tokens);
    const auto new_vh = std::max<size_t>(v_heads, _scratch_v_heads);
    const auto chunks = ceil_div64(new_tokens, kernels::native_gdn_chunk_size);
    uint64_t gate_n = 0u, chunk_n = 0u, matrix_n = 0u, rows = 0u, states = 0u;
    if (!checked_mul(new_tokens, new_vh, gate_n) || !checked_mul(chunks, new_vh, chunk_n) ||
        !checked_mul(chunk_n, 256u, matrix_n) || !checked_mul(gate_n, 128u, rows) ||
        !checked_mul(chunk_n, 128ull * 128ull, states)) {
        return invalid("P3 GDN scratch size overflows the host/device envelope");
    }
    const auto fits = [](uint64_t n) { return n <= std::numeric_limits<size_t>::max(); };
    if (!fits(gate_n) || !fits(matrix_n) || !fits(rows) || !fits(states) ||
        gate_n > std::numeric_limits<size_t>::max() / 5u ||
        rows > std::numeric_limits<size_t>::max() / 3u) {
        return invalid("P3 GDN scratch size exceeds size_t");
    }
    sync_before_reallocation(target);
    _token_meta = _device->create_buffer<float>(static_cast<size_t>(5u * gate_n));
    _chunk_meta = _device->create_buffer<float>(static_cast<size_t>(std::max<uint64_t>(chunk_n, 1u)));
    _mat_t = _device->create_buffer<float>(static_cast<size_t>(matrix_n));
    _mat_p = _device->create_buffer<float>(static_cast<size_t>(matrix_n));
    _mat_m = _device->create_buffer<float>(static_cast<size_t>(matrix_n));
    _ds_chunks = _device->create_buffer<float>(static_cast<size_t>(states));
    _u = _device->create_buffer<float>(static_cast<size_t>(rows));
    _drhs = _device->create_buffer<float>(static_cast<size_t>(rows));
    _proj = _device->create_buffer<float>(static_cast<size_t>(3u * rows));
    _scratch_tokens = new_tokens;
    _scratch_v_heads = new_vh;
    return Status::success();
}

template<typename Target>
Status TrainGdnExecutor::_forward_impl(Target &target,
    BufferView<float> q, BufferView<float> k, BufferView<float> v, BufferView<float> beta,
    BufferView<float> g, BufferView<float> initial_state, BufferView<int32_t> doc_ids,
    BufferView<float> chunk_states, BufferView<float> out, BufferView<float> final_state,
    uint32_t tokens, uint32_t v_heads, uint32_t qk_heads, uint32_t head_dim,
    uint32_t use_doc_ids) noexcept {
    if (v_heads == 0u || qk_heads == 0u || head_dim == 0u || head_dim > 128u || v_heads % qk_heads != 0u) {
        return invalid("P3 GDN forward received an invalid head geometry");
    }
    const bool aligned = _backend != 2u || vk_aligned(q, k, v, beta, g, initial_state, doc_ids,
                                                      chunk_states, out, final_state);
    if (_native_requested && tokens > 0u && head_dim == kernels::native_gdn_head_dim &&
        (_backend == 1u || _backend == 2u) && aligned) {
        if (auto status = _ensure_scratch(target, tokens, v_heads); !status.ok()) { return status; }
        luisa::string error;
        luisa::unique_ptr<Command> command;
        if (_backend == 1u) {
            command = _cuda.build_prep(q, k, beta, g, doc_ids, _token_meta, _chunk_meta,
                                       _mat_t, _mat_p, _mat_m, tokens, v_heads, qk_heads,
                                       use_doc_ids, &error);
        } else {
            command = _vk.build_prep(q, k, beta, g, doc_ids, _token_meta, _chunk_meta,
                                     _mat_t, _mat_p, _mat_m, tokens, v_heads, qk_heads,
                                     use_doc_ids, &error);
        }
        if (auto status = emit_native(target, std::move(command), "prep", std::move(error)); !status.ok()) { return status; }
        if (_backend == 1u) {
            command = _cuda.build_forward(q, k, v, beta, initial_state, _mat_t, _mat_p,
                                          _token_meta, _chunk_meta, chunk_states, out, final_state,
                                          tokens, v_heads, qk_heads, &error);
        } else {
            command = _vk.build_forward(q, k, v, beta, initial_state, _mat_t, _mat_p,
                                        _token_meta, _chunk_meta, chunk_states, out, final_state,
                                        tokens, v_heads, qk_heads, &error);
        }
        return emit_native(target, std::move(command), "forward sweep", std::move(error));
    }
    const auto chunks = static_cast<uint32_t>(ceil_div64(tokens, kernels::kGdnChunkSize));
    return dispatch_dsl(target, static_cast<uint64_t>(v_heads) * 128u, 128u, [&](uint gx, uint gy) {
        return _fallback_fwd(q, k, v, beta, g, initial_state, doc_ids, chunk_states, out, final_state,
                             tokens, v_heads, qk_heads, head_dim, chunks,
                             kernels::kGdnChunkSize, use_doc_ids).dispatch(gx, gy);
    });
}

template<typename Target>
Status TrainGdnExecutor::_backward_impl(Target &target,
    BufferView<float> q, BufferView<float> k, BufferView<float> v, BufferView<float> beta,
    BufferView<float> g, BufferView<int32_t> doc_ids, BufferView<float> dout,
    BufferView<float> chunk_states, BufferView<float> scratch_dec, BufferView<float> scratch_ds,
    BufferView<float> dq_vh, BufferView<float> dk_vh, BufferView<float> dv,
    BufferView<float> dbeta, BufferView<float> dg, BufferView<float> d_initial_state,
    BufferView<float> dq, BufferView<float> dk, uint32_t tokens, uint32_t v_heads,
    uint32_t qk_heads, uint32_t head_dim, uint32_t use_doc_ids) noexcept {
    if (v_heads == 0u || qk_heads == 0u || head_dim == 0u || head_dim > 128u || v_heads % qk_heads != 0u) {
        return invalid("P3 GDN backward received an invalid head geometry");
    }
    const bool aligned = _backend != 2u || vk_aligned(q, k, v, beta, g, doc_ids, dout, chunk_states,
                                                      dq_vh, dk_vh, dv, dbeta, dg, d_initial_state, dq, dk);
    if (_native_requested && tokens > 0u && head_dim == kernels::native_gdn_head_dim &&
        (_backend == 1u || _backend == 2u) && aligned) {
        if (auto status = _ensure_scratch(target, tokens, v_heads); !status.ok()) { return status; }
        luisa::string error;
        luisa::unique_ptr<Command> command;
        if (_backend == 1u) {
            command = _cuda.build_prep(q, k, beta, g, doc_ids, _token_meta, _chunk_meta,
                                       _mat_t, _mat_p, _mat_m, tokens, v_heads, qk_heads, use_doc_ids, &error);
        } else {
            command = _vk.build_prep(q, k, beta, g, doc_ids, _token_meta, _chunk_meta,
                                     _mat_t, _mat_p, _mat_m, tokens, v_heads, qk_heads, use_doc_ids, &error);
        }
        if (auto status = emit_native(target, std::move(command), "backward prep", std::move(error)); !status.ok()) { return status; }
        if (_backend == 1u) {
            command = _cuda.build_backward_sweep(q, k, v, beta, dout, chunk_states, _mat_t, _mat_p,
                _token_meta, _chunk_meta, _ds_chunks, _u, _drhs, _proj, dv, d_initial_state,
                tokens, v_heads, qk_heads, &error);
        } else {
            command = _vk.build_backward_sweep(q, k, v, beta, dout, chunk_states, _mat_t, _mat_p,
                _token_meta, _chunk_meta, _ds_chunks, _u, _drhs, _proj, dv, d_initial_state,
                tokens, v_heads, qk_heads, &error);
        }
        if (auto status = emit_native(target, std::move(command), "backward sweep", std::move(error)); !status.ok()) { return status; }
        if (_backend == 1u) {
            command = _cuda.build_backward_intra(q, k, v, beta, dout, chunk_states, _ds_chunks,
                _mat_p, _mat_m, _token_meta, _chunk_meta, _u, _drhs, _proj,
                dq_vh, dk_vh, dbeta, dg, tokens, v_heads, qk_heads, &error);
        } else {
            command = _vk.build_backward_intra(q, k, v, beta, dout, chunk_states, _ds_chunks,
                _mat_p, _mat_m, _token_meta, _chunk_meta, _u, _drhs, _proj,
                dq_vh, dk_vh, dbeta, dg, tokens, v_heads, qk_heads, &error);
        }
        if (auto status = emit_native(target, std::move(command), "backward intra", std::move(error)); !status.ok()) { return status; }
        return dispatch_dsl(target, static_cast<uint64_t>(tokens) * qk_heads * head_dim, 256u, [&](uint gx, uint gy) {
            return _reduce(dq_vh, dk_vh, dq, dk, tokens, v_heads, qk_heads, head_dim).dispatch(gx, gy);
        });
    }
    const auto chunks = static_cast<uint32_t>(ceil_div64(tokens, kernels::kGdnChunkSize));
    if (auto status = dispatch_dsl(target, static_cast<uint64_t>(v_heads) * 128u, 128u, [&](uint gx, uint gy) {
            return _fallback_bwd(q, k, v, beta, g, doc_ids, dout, chunk_states, scratch_dec, scratch_ds,
                                 dq_vh, dk_vh, dv, dbeta, dg, d_initial_state, tokens, v_heads,
                                 qk_heads, head_dim, chunks, kernels::kGdnChunkSize, use_doc_ids).dispatch(gx, gy);
        }); !status.ok()) { return status; }
    return dispatch_dsl(target, static_cast<uint64_t>(tokens) * qk_heads * head_dim, 256u, [&](uint gx, uint gy) {
        return _reduce(dq_vh, dk_vh, dq, dk, tokens, v_heads, qk_heads, head_dim).dispatch(gx, gy);
    });
}

#define QWEN_TRAIN_GDN_FORWARD_OVERLOAD(Target) \
    Status TrainGdnExecutor::forward(Target &target, BufferView<float> q, BufferView<float> k, \
        BufferView<float> v, BufferView<float> beta, BufferView<float> g, BufferView<float> initial_state, \
        BufferView<int32_t> doc_ids, BufferView<float> chunk_states, BufferView<float> out, \
        BufferView<float> final_state, uint32_t tokens, uint32_t v_heads, uint32_t qk_heads, \
        uint32_t head_dim, uint32_t use_doc_ids) noexcept { \
        return _forward_impl(target, q, k, v, beta, g, initial_state, doc_ids, chunk_states, out, \
                             final_state, tokens, v_heads, qk_heads, head_dim, use_doc_ids); \
    }
#define QWEN_TRAIN_GDN_BACKWARD_OVERLOAD(Target) \
    Status TrainGdnExecutor::backward(Target &target, BufferView<float> q, BufferView<float> k, \
        BufferView<float> v, BufferView<float> beta, BufferView<float> g, BufferView<int32_t> doc_ids, \
        BufferView<float> dout, BufferView<float> chunk_states, BufferView<float> scratch_dec, \
        BufferView<float> scratch_ds, BufferView<float> dq_vh, BufferView<float> dk_vh, \
        BufferView<float> dv, BufferView<float> dbeta, BufferView<float> dg, \
        BufferView<float> d_initial_state, BufferView<float> dq, BufferView<float> dk, \
        uint32_t tokens, uint32_t v_heads, uint32_t qk_heads, uint32_t head_dim, \
        uint32_t use_doc_ids) noexcept { \
        return _backward_impl(target, q, k, v, beta, g, doc_ids, dout, chunk_states, scratch_dec, \
            scratch_ds, dq_vh, dk_vh, dv, dbeta, dg, d_initial_state, dq, dk, tokens, v_heads, \
            qk_heads, head_dim, use_doc_ids); \
    }
QWEN_TRAIN_GDN_FORWARD_OVERLOAD(Stream)
QWEN_TRAIN_GDN_FORWARD_OVERLOAD(QwenCommandBatch)
QWEN_TRAIN_GDN_BACKWARD_OVERLOAD(Stream)
QWEN_TRAIN_GDN_BACKWARD_OVERLOAD(QwenCommandBatch)
#undef QWEN_TRAIN_GDN_FORWARD_OVERLOAD
#undef QWEN_TRAIN_GDN_BACKWARD_OVERLOAD

}// namespace luisa::qwen::train
