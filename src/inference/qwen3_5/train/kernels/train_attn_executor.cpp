#include "train/kernels/train_attn_executor.h"

#include <cstdlib>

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
[[nodiscard]] bool naive_forced() noexcept {
    const auto *value = std::getenv("QWEN_TRAIN_ATTN_BWD");
    return value != nullptr && luisa::string_view{value} == "naive";
}
template<typename... Views>
[[nodiscard]] bool vk_aligned(const Views &...views) noexcept {
    return ((views.offset_bytes() % 16u == 0u) && ...);
}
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
        return internal(luisa::format("native FlashAttention {} dispatch failed", operation), std::move(error));
    }
    target << std::move(command);
    return Status::success();
}
void log_native_failure(luisa::string_view name, const Status &status) noexcept {
    LUISA_WARNING("qwen train P4 {} disabled: {} ({})", name, status.message, status.detail);
}
[[nodiscard]] Status geometry(uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim) {
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || head_dim > 256u || q_heads % kv_heads != 0u) {
        return invalid("P4 attention received an invalid head geometry");
    }
    return Status::success();
}

}// namespace

Status TrainAttnExecutor::create(Device &device) noexcept {
    _native_requested = !naive_forced();
    _fallback_fwd = device.compile(kernels::make_attn_gated_train_fwd_kernel());
    _fallback_gate = device.compile(kernels::make_attn_gate_and_d_bwd_kernel());
    _fallback_dq = device.compile(kernels::make_attn_dq_bwd_kernel());
    _fallback_dkdv = device.compile(kernels::make_attn_dk_dv_bwd_kernel());
    _backend = 0u;
    if (!_native_requested) {
        LUISA_INFO("qwen train P4 attention executor: QWEN_TRAIN_ATTN_BWD=naive; native routes off");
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
Status TrainAttnExecutor::_forward_impl(Target &target,
    BufferView<float> q, BufferView<float> k, BufferView<float> v, BufferView<float> gate,
    BufferView<int32_t> doc_ids, BufferView<float> out, BufferView<float> o_raw,
    BufferView<float> lse, uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
    uint32_t head_dim, float scale, uint32_t use_doc_ids, ComputePrecision precision) noexcept {
    if (auto status = geometry(q_heads, kv_heads, head_dim); !status.ok()) { return status; }
    const bool aligned = _backend != 2u || vk_aligned(q, k, v, gate, doc_ids, out, o_raw, lse);
    if (native_active(precision, head_dim) && tokens > 0u && aligned) {
        luisa::string error;
        auto command = _backend == 1u ?
            _cuda.build_forward(q, k, v, gate, doc_ids, out, o_raw, lse, tokens, q_heads,
                                kv_heads, scale, use_doc_ids, &error) :
            _vk.build_forward(q, k, v, gate, doc_ids, out, o_raw, lse, tokens, q_heads,
                              kv_heads, scale, use_doc_ids, &error);
        return emit_native(target, std::move(command), "forward", std::move(error));
    }
    return dispatch_dsl(target, static_cast<uint64_t>(tokens) * q_heads * 128u, 128u,
        [&](uint gx, uint gy) {
            return _fallback_fwd(q, k, v, gate, doc_ids, out, o_raw, lse, tokens, q_heads,
                                 kv_heads, head_dim, scale, use_doc_ids).dispatch(gx, gy);
        });
}

template<typename Target>
Status TrainAttnExecutor::_backward_impl(Target &target,
    BufferView<float> q, BufferView<float> k, BufferView<float> v, BufferView<float> gate,
    BufferView<float> dout, BufferView<int32_t> doc_ids, BufferView<float> o_raw,
    BufferView<float> lse, BufferView<float> do_raw, BufferView<float> dgate,
    BufferView<float> row_d, BufferView<float> dq, BufferView<float> dk, BufferView<float> dv,
    uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
    float scale, uint32_t use_doc_ids, ComputePrecision precision) noexcept {
    if (auto status = geometry(q_heads, kv_heads, head_dim); !status.ok()) { return status; }
    if (auto status = dispatch_dsl(target, static_cast<uint64_t>(tokens) * q_heads * 128u, 128u,
        [&](uint gx, uint gy) {
            return _fallback_gate(dout, gate, o_raw, do_raw, dgate, row_d,
                                  tokens, q_heads, head_dim).dispatch(gx, gy);
        }); !status.ok()) { return status; }

    const bool aligned = _backend != 2u || vk_aligned(q, k, v, gate, dout, doc_ids, o_raw, lse,
                                                      do_raw, dgate, row_d, dq, dk, dv);
    if (native_active(precision, head_dim) && tokens > 0u && aligned) {
        luisa::string error;
        auto command = _backend == 1u ?
            _cuda.build_dkdv(q, k, v, do_raw, lse, doc_ids, row_d, dk, dv, tokens, q_heads,
                             kv_heads, scale, use_doc_ids, &error) :
            _vk.build_dkdv(q, k, v, do_raw, lse, doc_ids, row_d, dk, dv, tokens, q_heads,
                           kv_heads, scale, use_doc_ids, &error);
        if (auto status = emit_native(target, std::move(command), "dK/dV", std::move(error)); !status.ok()) { return status; }
        command = _backend == 1u ?
            _cuda.build_dq(q, k, v, do_raw, lse, doc_ids, row_d, dq, tokens, q_heads,
                           kv_heads, scale, use_doc_ids, &error) :
            _vk.build_dq(q, k, v, do_raw, lse, doc_ids, row_d, dq, tokens, q_heads,
                         kv_heads, scale, use_doc_ids, &error);
        return emit_native(target, std::move(command), "dQ", std::move(error));
    }
    if (auto status = dispatch_dsl(target, static_cast<uint64_t>(tokens) * q_heads * 128u, 128u,
        [&](uint gx, uint gy) {
            return _fallback_dq(q, k, v, do_raw, lse, doc_ids, row_d, dq, tokens, q_heads,
                                kv_heads, head_dim, scale, use_doc_ids).dispatch(gx, gy);
        }); !status.ok()) { return status; }
    return dispatch_dsl(target, static_cast<uint64_t>(tokens) * kv_heads * 128u, 128u,
        [&](uint gx, uint gy) {
            return _fallback_dkdv(q, k, v, do_raw, lse, doc_ids, row_d, dk, dv, tokens, q_heads,
                                  kv_heads, head_dim, scale, use_doc_ids).dispatch(gx, gy);
        });
}

#define QWEN_TRAIN_ATTN_FORWARD_OVERLOAD(Target) \
    Status TrainAttnExecutor::forward(Target &target, BufferView<float> q, BufferView<float> k, \
        BufferView<float> v, BufferView<float> gate, BufferView<int32_t> doc_ids, \
        BufferView<float> out, BufferView<float> o_raw, BufferView<float> lse, uint32_t tokens, \
        uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, float scale, \
        uint32_t use_doc_ids, ComputePrecision precision) noexcept { \
        return _forward_impl(target, q, k, v, gate, doc_ids, out, o_raw, lse, tokens, q_heads, \
                             kv_heads, head_dim, scale, use_doc_ids, precision); \
    }
#define QWEN_TRAIN_ATTN_BACKWARD_OVERLOAD(Target) \
    Status TrainAttnExecutor::backward(Target &target, BufferView<float> q, BufferView<float> k, \
        BufferView<float> v, BufferView<float> gate, BufferView<float> dout, \
        BufferView<int32_t> doc_ids, BufferView<float> o_raw, BufferView<float> lse, \
        BufferView<float> do_raw, BufferView<float> dgate, BufferView<float> row_d, \
        BufferView<float> dq, BufferView<float> dk, BufferView<float> dv, uint32_t tokens, \
        uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, float scale, \
        uint32_t use_doc_ids, ComputePrecision precision) noexcept { \
        return _backward_impl(target, q, k, v, gate, dout, doc_ids, o_raw, lse, do_raw, dgate, \
                              row_d, dq, dk, dv, tokens, q_heads, kv_heads, head_dim, scale, \
                              use_doc_ids, precision); \
    }
QWEN_TRAIN_ATTN_FORWARD_OVERLOAD(Stream)
QWEN_TRAIN_ATTN_FORWARD_OVERLOAD(QwenCommandBatch)
QWEN_TRAIN_ATTN_BACKWARD_OVERLOAD(Stream)
QWEN_TRAIN_ATTN_BACKWARD_OVERLOAD(QwenCommandBatch)
#undef QWEN_TRAIN_ATTN_FORWARD_OVERLOAD
#undef QWEN_TRAIN_ATTN_BACKWARD_OVERLOAD

}// namespace luisa::qwen::train
