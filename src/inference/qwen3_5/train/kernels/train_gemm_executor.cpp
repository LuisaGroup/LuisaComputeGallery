#include "train/kernels/train_gemm_executor.h"

#include <algorithm>
#include <cstdlib>
#include <limits>

#include <luisa/backends/ext/vk_extension_ext.h>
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
[[nodiscard]] bool dsl_disabled_native() noexcept {
    const auto *value = std::getenv("QWEN_TRAIN_GEMM_BWD");
    return value != nullptr && luisa::string_view{value} == "dsl";
}

template<typename... Views>
[[nodiscard]] bool vk_aligned(const Views &...views) noexcept {
    // NativeShaderExt binds the exact descriptor offset. The reference NVIDIA
    // Vulkan device requires 16-byte storage-buffer alignment; unaligned ragged
    // test shards deliberately use the portable P1 path instead.
    return ((views.offset_bytes() % 16u == 0u) && ...);
}

void sync_before_reallocation(Stream &stream) noexcept { stream << synchronize(); }
void sync_before_reallocation(QwenCommandBatch &batch) noexcept { batch.flush(true); }

template<typename Target, typename Dispatch>
[[nodiscard]] Status dispatch_dsl(Target &target, uint64_t threads, Dispatch &&make) {
    if (threads == 0u) { return Status::success(); }
    auto plan = dsl::plan_qwen_threads(threads, 256u);
    if (!plan.ok()) { return std::move(plan.status); }
    target << make(plan.value->total_x, plan.value->total_y);
    return Status::success();
}

template<typename Target>
[[nodiscard]] Status emit_native(Target &target, luisa::unique_ptr<Command> command,
                                 luisa::string_view operation, luisa::string error) {
    if (command == nullptr) {
        return internal(luisa::format("P2 native {} dispatch failed", operation), std::move(error));
    }
    target << std::move(command);
    return Status::success();
}

void log_native_failure(luisa::string_view name, const Status &status) noexcept {
    LUISA_WARNING("qwen train P2 {} disabled: {} ({})", name, status.message, status.detail);
}

}// namespace

Status TrainGemmExecutor::create(Device &device) noexcept {
    _device = &device;
    _native_requested = !dsl_disabled_native();
    _last_split_m = 0u;
    for (uint32_t r = 0u; r < 2u; ++r) {
        _tiled_fwd_f32[r] = device.compile(kernels::make_train_gemm_tiled_fwd_f32_kernel(r != 0u));
        _tiled_fwd_bf16[r] = device.compile(kernels::make_train_gemm_tiled_fwd_bf16_kernel(r != 0u));
        _fallback_fwd_f32[r] = device.compile(kernels::make_train_gemm_f32_fwd_kernel(r != 0u));
        _fallback_fwd_bf16[r] = device.compile(kernels::make_train_gemm_bf16_fwd_kernel(r != 0u));
    }
    _tiled_dgrad_f32 = device.compile(kernels::make_train_gemm_tiled_dgrad_f32_kernel());
    _tiled_dgrad_bf16 = device.compile(kernels::make_train_gemm_tiled_dgrad_bf16_kernel());
    _tiled_wgrad = device.compile(kernels::make_train_gemm_tiled_wgrad_f32_kernel());
    _fallback_dgrad_f32 = device.compile(kernels::make_gemm_dgrad_f32_kernel());
    _fallback_dgrad_bf16 = device.compile(kernels::make_gemm_dgrad_bf16_kernel());
    _fallback_wgrad = device.compile(kernels::make_gemm_wgrad_f32_kernel());
    _split_reduce = device.compile(kernels::make_gemm_wgrad_split_m_reduce_kernel());
    _dequant_q8_0 = device.compile(kernels::make_dequant_q8_0_to_bf16_kernel());
    _dequant_fp8 = device.compile(kernels::make_dequant_fp8_to_bf16_kernel());
    _dummy = device.create_buffer<float>(1u);

    if (!_native_requested) {
        LUISA_INFO("qwen train P2 GEMM executor: QWEN_TRAIN_GEMM_BWD=dsl; native routes off");
        return Status::success();
    }
    if (luisa::string_view{device.backend_name()} == "cuda") {
        if (auto status = _cuda_bwd.create(device); !status.ok()) {
            log_native_failure("CUDA NVRTC backward/strided-forward", status);
        }
        dsl::QwenNativeGemmConfig cfg;
        if (auto status = _cuda_forward.create(device, dsl::QwenWeightFormat::bf16, cfg); !status.ok()) {
            log_native_failure("CUDA inference-forward reuse", status);
        }
    } else if (device.extension<VulkanExtensionStatusExt>() != nullptr) {
        if (auto status = _vk_bwd.create(device); !status.ok()) {
            log_native_failure("Vulkan cooperative-matrix backward/strided-forward", status);
        }
        dsl::QwenVkCoopmatConfig cfg;
        if (auto status = _vk_forward.create(device, dsl::QwenWeightFormat::bf16, cfg); !status.ok()) {
            log_native_failure("Vulkan inference-forward reuse", status);
        }
    }
    return Status::success();
}

template<typename Target>
[[nodiscard]] Status TrainGemmExecutor::_dequant_to_bf16(
    Target &target, ParamComputeView weights, uint32_t n, uint32_t k,
    ParamComputeView &dequantized) noexcept {
    const bool q8 = weights.storage == WeightStorage::q8_0_packed;
    if (!q8 && weights.storage != WeightStorage::fp8_packed) {
        return invalid("P6 dequantization requires Q8_0 or FP8 packed weights");
    }
    const uint32_t group = weights.group == 0u ? (q8 ? 32u : 64u) : weights.group;
    if (group != (q8 ? 32u : 64u) || (q8 && k % 32u != 0u) || k % 4u != 0u) {
        return Status::error(StatusCode::unsupported, "P6 quantized GEMM has an incompatible K/group layout");
    }
    const uint64_t elements = static_cast<uint64_t>(n) * k;
    const uint64_t words = (elements + 1u) / 2u;
    const uint64_t groups_per_row = q8 ? k / 32u : (static_cast<uint64_t>(k) + 63u) / 64u;
    if (elements == 0u || elements >= UINT32_MAX || (elements & 1u) != 0u ||
        words > std::numeric_limits<size_t>::max() ||
        weights.packed.size() < (elements + 3u) / 4u ||
        weights.scales.size() < static_cast<uint64_t>(n) * groups_per_row) {
        return invalid("P6 quantized GEMM buffer/scale extent is invalid");
    }
    if (words > _dequant_capacity) {
        sync_before_reallocation(target);
        _dequant_bf16 = _device->create_buffer<uint32_t>(static_cast<size_t>(words));
        _dequant_capacity = static_cast<size_t>(words);
    }
    auto status = dispatch_dsl(target, words, [&](uint gx, uint gy) {
        auto output = _dequant_bf16.view(0u, static_cast<size_t>(words));
        if (q8) {
            return _dequant_q8_0(weights.packed, weights.scales, output, n, k,
                                 static_cast<uint32_t>(groups_per_row), group).dispatch(gx, gy);
        }
        return _dequant_fp8(weights.packed, weights.scales, output, n, k,
                            static_cast<uint32_t>(groups_per_row), group).dispatch(gx, gy);
    });
    if (!status.ok()) { return status; }
    dequantized = ParamComputeView{};
    dequantized.storage = WeightStorage::bf16_packed;
    dequantized.packed = _dequant_bf16.view(0u, static_cast<size_t>(words));
    return Status::success();
}

template<typename Target>
[[nodiscard]] Status TrainGemmExecutor::_forward_impl(Target &target,
                                  BufferView<float> x, ParamComputeView weights,
                                  BufferView<float> residual, BufferView<float> y,
                                  uint32_t m, uint32_t n, uint32_t k, bool has_residual,
                                  uint32_t y_stride, uint32_t y_col_offset) noexcept {
    auto &self = *this;
    if (m == 0u) { return Status::success(); }
    if (n == 0u || k == 0u) { return invalid("P2 GEMM forward requires nonzero N/K"); }
    if (weights.storage == WeightStorage::q8_0_packed || weights.storage == WeightStorage::fp8_packed) {
        ParamComputeView dequantized;
        if (auto status = _dequant_to_bf16(target, weights, n, k, dequantized); !status.ok()) { return status; }
        return _forward_impl(target, x, dequantized, residual, y, m, n, k, has_residual,
                             y_stride, y_col_offset);
    }
    if (weights.storage != WeightStorage::f32_dense && weights.storage != WeightStorage::bf16_packed) {
        return Status::error(StatusCode::unsupported, "P2 GEMM forward supports F32 and packed BF16 weights only");
    }
    if (y_stride == 0u) { y_stride = n; }
    if (y_stride < n) { return invalid("P2 GEMM forward output stride is too small"); }
    const bool dense = y_stride == n && y_col_offset == 0u;
    if (weights.storage == WeightStorage::bf16_packed && self._native_requested &&
        (self._allow_small_native || n >= 256u || k >= 256u)) {
        luisa::string error;
        luisa::unique_ptr<Command> command;
        if (dense && m >= dsl::qwen_native_gemm_min_rows &&
            dsl::qwen_native_gemm_prefers_columns(n) && self._cuda_forward.valid() &&
            dsl::validate_qwen_native_gemm_shape(m, n, k, dsl::QwenWeightFormat::bf16).ok()) {
            command = self._cuda_forward.build_dispatch(has_residual, x, weights.packed, self._dummy,
                                                        has_residual ? residual : self._dummy, y,
                                                        m, n, k, &error);
        } else if (dense && m >= dsl::qwen_vk_coopmat_gemm_min_rows &&
                   dsl::qwen_vk_coopmat_gemm_prefers_columns(n) && self._vk_forward.valid() &&
                   vk_aligned(x, weights.packed, residual, y) &&
                   dsl::validate_qwen_vk_coopmat_shape(m, n, k, dsl::QwenWeightFormat::bf16).ok()) {
            command = self._vk_forward.build_dispatch(has_residual, x, weights.packed, self._dummy,
                                                      has_residual ? residual : self._dummy, y,
                                                      m, n, k, &error);
        } else if (!has_residual && (k & 1u) == 0u && self._cuda_bwd.valid()) {
            command = self._cuda_bwd.build_forward(x, weights.packed, y, m, n, k,
                                                   y_stride, y_col_offset, &error);
        } else if (!has_residual && (k & 1u) == 0u && self._vk_bwd.valid() &&
                   vk_aligned(x, weights.packed, y)) {
            command = self._vk_bwd.build_forward(x, weights.packed, y, m, n, k,
                                                 y_stride, y_col_offset, &error);
        }
        if (command != nullptr) { return emit_native(target, std::move(command), "forward", std::move(error)); }
        if (!error.empty()) { return internal("P2 native forward dispatch failed", std::move(error)); }
    }
    if (!dense) {
        return Status::error(StatusCode::unsupported,
                             "portable P2 forward is dense; sharded LM-head must use native BF16 or the P1 hook fallback");
    }
    const auto cb = ceil_div64(n, 64u);
    const auto threads = ceil_div64(m, 64u) * cb * 256u;
    return dispatch_dsl(target, threads, [&](uint gx, uint gy) {
        if (weights.storage == WeightStorage::f32_dense) {
            return self._tiled_fwd_f32[has_residual ? 1u : 0u](
                x, weights.f32, residual, y, m, n, k, static_cast<uint32_t>(cb)).dispatch(gx, gy);
        }
        if (weights.storage == WeightStorage::bf16_packed) {
            return self._tiled_fwd_bf16[has_residual ? 1u : 0u](
                x, weights.packed, residual, y, m, n, k, static_cast<uint32_t>(cb)).dispatch(gx, gy);
        }
        return self._tiled_fwd_f32[0](x, weights.f32, residual, y, 0u, n, k,
                                      static_cast<uint32_t>(cb)).dispatch(gx, gy);
    });
}

template<typename Target>
[[nodiscard]] Status TrainGemmExecutor::_dgrad_impl(Target &target,
                                BufferView<float> dy, ParamComputeView weights,
                                BufferView<float> dx, uint32_t m, uint32_t n, uint32_t k,
                                bool accumulate, uint32_t dy_stride, uint32_t dy_col_offset) noexcept {
    auto &self = *this;
    if (m == 0u) { return Status::success(); }
    if (n == 0u || k == 0u) { return invalid("P2 GEMM dgrad requires nonzero N/K"); }
    if (weights.storage == WeightStorage::q8_0_packed || weights.storage == WeightStorage::fp8_packed) {
        ParamComputeView dequantized;
        if (auto status = _dequant_to_bf16(target, weights, n, k, dequantized); !status.ok()) { return status; }
        return _dgrad_impl(target, dy, dequantized, dx, m, n, k, accumulate,
                           dy_stride, dy_col_offset);
    }
    if (weights.storage != WeightStorage::f32_dense && weights.storage != WeightStorage::bf16_packed) {
        return Status::error(StatusCode::unsupported, "P2 GEMM dgrad supports F32 and packed BF16 weights only");
    }
    if (dy_stride == 0u) { dy_stride = n; }
    if (dy_stride < n) { return invalid("P2 GEMM dgrad dY stride is too small"); }
    self._last_split_n = 0u;
    const bool vk_native = self._vk_bwd.valid() && vk_aligned(dy, weights.packed, dx);
    if (weights.storage == WeightStorage::bf16_packed && self._native_requested && (k & 1u) == 0u &&
        (self._allow_small_native || n >= 256u || k >= 256u) &&
        (self._cuda_bwd.valid() || vk_native)) {
        luisa::string error;
        luisa::unique_ptr<Command> command;
        // A narrow dgrad output can leave most SMs idle (M=64,K=2560 gives 40
        // tiles). Split the N reduction deterministically into partials and use
        // the same ordered reduction as split-M wgrad; there are no atomics.
        const auto output_tiles = ceil_div64(m, 64u) * ceil_div64(k, 64u);
        uint32_t split = 1u;
        if (m > 128u && n >= 4096u && output_tiles <= 160u) {
            split = 2u;
        } else if (m >= 32u && n >= 1024u && output_tiles < 160u) {
            const auto cap = self._vk_bwd.valid() && n >= 8192u && output_tiles <= 40u ? 8u : 4u;
            const auto target = cap == 8u ? 320u : 160u;
            split = static_cast<uint32_t>(std::min<uint64_t>(cap, ceil_div64(target, output_tiles)));
        }
        if (split > 1u) {
            const auto slice_columns = static_cast<uint32_t>(ceil_div64(ceil_div64(n, split), 32u) * 32u);
            split = static_cast<uint32_t>(ceil_div64(n, slice_columns));
            uint64_t output_elements = 0u, needed = 0u;
            if (!checked_mul(m, k, output_elements) || !checked_mul(split, output_elements, needed) ||
                needed > std::numeric_limits<size_t>::max()) {
                return invalid("P2 split-N partial buffer size overflows the host/device envelope");
            }
            if (needed > self._partial_capacity) {
                sync_before_reallocation(target);
                self._partial = self._device->create_buffer<float>(static_cast<size_t>(needed));
                self._partial_capacity = static_cast<size_t>(needed);
            }
            if (self._cuda_bwd.valid()) {
                command = self._cuda_bwd.build_dgrad(dy, weights.packed, self._partial, m, n, k,
                                                     dy_stride, dy_col_offset, false, &error,
                                                     0u, slice_columns, split);
            } else {
                command = self._vk_bwd.build_dgrad(dy, weights.packed, self._partial, m, n, k,
                                                   dy_stride, dy_col_offset, false, &error,
                                                   0u, slice_columns, split);
            }
            if (auto status = emit_native(target, std::move(command), "split-N dgrad",
                                          std::move(error)); !status.ok()) { return status; }
            self._last_split_n = split;
            return dispatch_dsl(target, output_elements, [&](uint gx, uint gy) {
                return self._split_reduce(self._partial, dx, m, k, split,
                                          accumulate ? 1u : 0u).dispatch(gx, gy);
            });
        }
        if (self._cuda_bwd.valid()) {
            command = self._cuda_bwd.build_dgrad(dy, weights.packed, dx, m, n, k,
                                                 dy_stride, dy_col_offset, accumulate, &error);
        } else if (vk_native) {
            command = self._vk_bwd.build_dgrad(dy, weights.packed, dx, m, n, k,
                                               dy_stride, dy_col_offset, accumulate, &error);
        }
        if (command != nullptr) { return emit_native(target, std::move(command), "dgrad", std::move(error)); }
        if (!error.empty()) { return internal("P2 native dgrad dispatch failed", std::move(error)); }
    }
    if (dy_stride != n || dy_col_offset != 0u) {
        return Status::error(StatusCode::unsupported,
                             "portable P2 dgrad is dense; use native BF16 or the P1 hook fallback for shards");
    }
    const auto cb = ceil_div64(k, 64u);
    const auto threads = ceil_div64(m, 64u) * cb * 256u;
    return dispatch_dsl(target, threads, [&](uint gx, uint gy) {
        if (weights.storage == WeightStorage::bf16_packed) {
            return self._tiled_dgrad_bf16(dy, weights.packed, dx, m, n, k,
                                          static_cast<uint32_t>(cb), accumulate ? 1u : 0u).dispatch(gx, gy);
        }
        return self._tiled_dgrad_f32(dy, weights.f32, dx, m, n, k,
                                     static_cast<uint32_t>(cb), accumulate ? 1u : 0u).dispatch(gx, gy);
    });
}

template<typename Target>
[[nodiscard]] Status TrainGemmExecutor::_wgrad_impl(Target &target,
                                BufferView<float> dy, BufferView<float> x,
                                BufferView<float> dw, uint32_t m, uint32_t n, uint32_t k,
                                ComputePrecision precision, bool accumulate,
                                uint32_t dy_stride, uint32_t dy_col_offset) noexcept {
    auto &self = *this;
    if (n == 0u || k == 0u) { return invalid("P2 GEMM wgrad requires nonzero N/K"); }
    if (m == 0u) { return invalid("P2 GEMM wgrad requires a nonempty reduction"); }
    if (dy_stride == 0u) { dy_stride = n; }
    if (dy_stride < n) { return invalid("P2 GEMM wgrad dY stride is too small"); }
    self._last_split_m = 0u;
    const bool vk_native = self._vk_bwd.valid() && vk_aligned(dy, x, dw);
    const bool native_bf16 = precision == ComputePrecision::bf16 && self._native_requested &&
                             (self._allow_small_native || n >= 256u || k >= 256u) &&
                             (self._cuda_bwd.valid() || vk_native);
    if (native_bf16) {
        const auto wgrad_tile = self._cuda_bwd.valid() ? 128u : 64u;
        const auto tiles = ceil_div64(n, wgrad_tile) * ceil_div64(k, wgrad_tile);
        uint32_t split = 1u;
        if (m >= 512u && tiles < 160u) {
            const auto desired = static_cast<uint32_t>(std::max<uint64_t>(2u, ceil_div64(160u, tiles)));
            split = std::min({desired, static_cast<uint32_t>(ceil_div64(m, 64u)), 16u, m});
        }
        if (split > 1u) {
            const auto rows_per_slice = static_cast<uint32_t>(ceil_div64(m, split));
            split = static_cast<uint32_t>(ceil_div64(m, rows_per_slice));
            uint64_t output_elements = 0u, needed = 0u;
            if (!checked_mul(n, k, output_elements) || !checked_mul(split, output_elements, needed) ||
                needed > std::numeric_limits<size_t>::max()) {
                return invalid("P2 split-M partial buffer size overflows the host/device envelope");
            }
            if (needed > self._partial_capacity) {
                sync_before_reallocation(target);
                self._partial = self._device->create_buffer<float>(static_cast<size_t>(needed));
                self._partial_capacity = static_cast<size_t>(needed);
            }
            luisa::string error;
            luisa::unique_ptr<Command> command;
            if (self._cuda_bwd.valid()) {
                command = self._cuda_bwd.build_wgrad(dy, x, self._partial, m, n, k, dy_stride,
                                                     dy_col_offset, 0u, rows_per_slice, false, &error, split);
            } else {
                command = self._vk_bwd.build_wgrad(dy, x, self._partial, m, n, k, dy_stride,
                                                   dy_col_offset, 0u, rows_per_slice, false, &error, split);
            }
            if (auto status = emit_native(target, std::move(command), "split-M wgrad",
                                          std::move(error)); !status.ok()) { return status; }
            self._last_split_m = split;
            return dispatch_dsl(target, output_elements, [&](uint gx, uint gy) {
                return self._split_reduce(self._partial, dw, n, k, split,
                                          accumulate ? 1u : 0u).dispatch(gx, gy);
            });
        }
        luisa::string error;
        luisa::unique_ptr<Command> command;
        if (self._cuda_bwd.valid()) {
            command = self._cuda_bwd.build_wgrad(dy, x, dw, m, n, k, dy_stride,
                                                 dy_col_offset, 0u, m, accumulate, &error);
        } else {
            command = self._vk_bwd.build_wgrad(dy, x, dw, m, n, k, dy_stride,
                                               dy_col_offset, 0u, m, accumulate, &error);
        }
        return emit_native(target, std::move(command), "wgrad", std::move(error));
    }
    if (dy_stride != n || dy_col_offset != 0u) {
        return Status::error(StatusCode::unsupported,
                             "portable P2 wgrad is dense; use native BF16 or the P1 hook fallback for shards");
    }
    const auto cb = ceil_div64(k, 64u);
    const auto threads = ceil_div64(n, 64u) * cb * 256u;
    return dispatch_dsl(target, threads, [&](uint gx, uint gy) {
        return self._tiled_wgrad(dy, x, dw, m, n, k, static_cast<uint32_t>(cb),
                                 accumulate ? 1u : 0u).dispatch(gx, gy);
    });
}

// Private member access is localized to these three public-overload helpers.
#define QWEN_TRAIN_GEMM_FORWARD_OVERLOAD(Target) \
    Status TrainGemmExecutor::forward(Target &target, BufferView<float> x, ParamComputeView weights, \
        BufferView<float> residual, BufferView<float> y, uint32_t m, uint32_t n, uint32_t k, \
        bool has_residual, uint32_t y_stride, uint32_t y_col_offset) noexcept { \
        return _forward_impl(target, x, weights, residual, y, m, n, k, has_residual, \
                            y_stride, y_col_offset); \
    }
#define QWEN_TRAIN_GEMM_DGRAD_OVERLOAD(Target) \
    Status TrainGemmExecutor::dgrad(Target &target, BufferView<float> dy, ParamComputeView weights, \
        BufferView<float> dx, uint32_t m, uint32_t n, uint32_t k, bool accumulate, \
        uint32_t dy_stride, uint32_t dy_col_offset) noexcept { \
        return _dgrad_impl(target, dy, weights, dx, m, n, k, accumulate, \
                          dy_stride, dy_col_offset); \
    }
#define QWEN_TRAIN_GEMM_WGRAD_OVERLOAD(Target) \
    Status TrainGemmExecutor::wgrad(Target &target, BufferView<float> dy, BufferView<float> x, \
        BufferView<float> dw, uint32_t m, uint32_t n, uint32_t k, ComputePrecision precision, \
        bool accumulate, uint32_t dy_stride, uint32_t dy_col_offset) noexcept { \
        return _wgrad_impl(target, dy, x, dw, m, n, k, precision, accumulate, \
                          dy_stride, dy_col_offset); \
    }
QWEN_TRAIN_GEMM_FORWARD_OVERLOAD(Stream)
QWEN_TRAIN_GEMM_FORWARD_OVERLOAD(QwenCommandBatch)
QWEN_TRAIN_GEMM_DGRAD_OVERLOAD(Stream)
QWEN_TRAIN_GEMM_DGRAD_OVERLOAD(QwenCommandBatch)
QWEN_TRAIN_GEMM_WGRAD_OVERLOAD(Stream)
QWEN_TRAIN_GEMM_WGRAD_OVERLOAD(QwenCommandBatch)
#undef QWEN_TRAIN_GEMM_FORWARD_OVERLOAD
#undef QWEN_TRAIN_GEMM_DGRAD_OVERLOAD
#undef QWEN_TRAIN_GEMM_WGRAD_OVERLOAD

Result<bool> TrainGemmExecutor::_lm_forward_hook(
    void *context, Stream &stream, BufferView<float> hidden, ParamComputeView weights,
    BufferView<float> logits, uint32_t rows, uint32_t hidden_dim, uint32_t vocab,
    uint32_t vocab_offset, uint32_t vocab_count) noexcept {
    auto &self = *static_cast<TrainGemmExecutor *>(context);
    const bool dense = vocab_offset == 0u && vocab_count == vocab;
    const bool quantized = weights.storage == WeightStorage::q8_0_packed ||
                           weights.storage == WeightStorage::fp8_packed;
    const bool vk_unaligned = !self._cuda_bwd.valid() && self._vk_bwd.valid() &&
                              (quantized ? !vk_aligned(hidden, self._dummy.view(), logits)
                                         : !vk_aligned(hidden, weights.packed, logits));
    if (!dense && ((!quantized && self._hook_precision == ComputePrecision::fp32) || !self._native_requested ||
                   !(self._cuda_bwd.valid() || self._vk_bwd.valid()) || vk_unaligned ||
                   (!self._allow_small_native && vocab_count < 256u && hidden_dim < 256u))) {
        return Result<bool>::success(false);
    }
    auto status = self.forward(stream, hidden, weights, self._dummy, logits, rows,
                               vocab_count, hidden_dim, false, vocab, vocab_offset);
    if (!status.ok()) { return Result<bool>::failure(std::move(status)); }
    return Result<bool>::success(true);
}

Result<bool> TrainGemmExecutor::_lm_dgrad_hook(
    void *context, Stream &stream, BufferView<float> dlogits, ParamComputeView weights,
    BufferView<float> dh, uint32_t rows, uint32_t hidden_dim, uint32_t vocab,
    uint32_t vocab_offset, uint32_t vocab_count, uint32_t accumulate) noexcept {
    auto &self = *static_cast<TrainGemmExecutor *>(context);
    const bool dense = vocab_offset == 0u && vocab_count == vocab;
    const bool quantized = weights.storage == WeightStorage::q8_0_packed ||
                           weights.storage == WeightStorage::fp8_packed;
    const bool vk_unaligned = !self._cuda_bwd.valid() && self._vk_bwd.valid() &&
                              (quantized ? !vk_aligned(dlogits, self._dummy.view(), dh)
                                         : !vk_aligned(dlogits, weights.packed, dh));
    if (!dense && ((!quantized && self._hook_precision == ComputePrecision::fp32) || !self._native_requested ||
                   !(self._cuda_bwd.valid() || self._vk_bwd.valid()) || vk_unaligned ||
                   (!self._allow_small_native && vocab_count < 256u && hidden_dim < 256u))) {
        return Result<bool>::success(false);
    }
    auto status = self.dgrad(stream, dlogits, weights, dh, rows, vocab_count, hidden_dim,
                             accumulate != 0u, vocab, vocab_offset);
    if (!status.ok()) { return Result<bool>::failure(std::move(status)); }
    return Result<bool>::success(true);
}

Result<bool> TrainGemmExecutor::_lm_wgrad_hook(
    void *context, Stream &stream, BufferView<float> dlogits, BufferView<float> hidden,
    BufferView<float> dw, uint32_t rows, uint32_t hidden_dim, uint32_t vocab,
    uint32_t vocab_offset, uint32_t vocab_count, uint32_t accumulate) noexcept {
    auto &self = *static_cast<TrainGemmExecutor *>(context);
    const bool dense = vocab_offset == 0u && vocab_count == vocab;
    const bool vk_unaligned = !self._cuda_bwd.valid() && self._vk_bwd.valid() &&
                              !vk_aligned(dlogits, hidden, dw);
    if (!dense && (self._hook_precision == ComputePrecision::fp32 || !self._native_requested ||
                   !(self._cuda_bwd.valid() || self._vk_bwd.valid()) || vk_unaligned ||
                   (!self._allow_small_native && vocab_count < 256u && hidden_dim < 256u))) {
        return Result<bool>::success(false);
    }
    auto status = self.wgrad(stream, dlogits, hidden, dw, rows, vocab_count, hidden_dim,
                             self._hook_precision, accumulate != 0u, vocab, vocab_offset);
    if (!status.ok()) { return Result<bool>::failure(std::move(status)); }
    return Result<bool>::success(true);
}

Result<bool> TrainGemmExecutor::_lm_forward_batch_hook(
    void *context, QwenCommandBatch &batch, BufferView<float> hidden, ParamComputeView weights,
    BufferView<float> logits, uint32_t rows, uint32_t hidden_dim, uint32_t vocab,
    uint32_t vocab_offset, uint32_t vocab_count) noexcept {
    auto &self = *static_cast<TrainGemmExecutor *>(context);
    const bool dense = vocab_offset == 0u && vocab_count == vocab;
    const bool quantized = weights.storage == WeightStorage::q8_0_packed ||
                           weights.storage == WeightStorage::fp8_packed;
    const bool vk_unaligned = !self._cuda_bwd.valid() && self._vk_bwd.valid() &&
                              (quantized ? !vk_aligned(hidden, self._dummy.view(), logits)
                                         : !vk_aligned(hidden, weights.packed, logits));
    if (!dense && ((!quantized && self._hook_precision == ComputePrecision::fp32) || !self._native_requested ||
                   !(self._cuda_bwd.valid() || self._vk_bwd.valid()) || vk_unaligned ||
                   (!self._allow_small_native && vocab_count < 256u && hidden_dim < 256u))) {
        return Result<bool>::success(false);
    }
    auto status = self.forward(batch, hidden, weights, self._dummy, logits, rows,
                               vocab_count, hidden_dim, false, vocab, vocab_offset);
    if (!status.ok()) { return Result<bool>::failure(std::move(status)); }
    return Result<bool>::success(true);
}

Result<bool> TrainGemmExecutor::_lm_dgrad_batch_hook(
    void *context, QwenCommandBatch &batch, BufferView<float> dlogits, ParamComputeView weights,
    BufferView<float> dh, uint32_t rows, uint32_t hidden_dim, uint32_t vocab,
    uint32_t vocab_offset, uint32_t vocab_count, uint32_t accumulate) noexcept {
    auto &self = *static_cast<TrainGemmExecutor *>(context);
    const bool dense = vocab_offset == 0u && vocab_count == vocab;
    const bool quantized = weights.storage == WeightStorage::q8_0_packed ||
                           weights.storage == WeightStorage::fp8_packed;
    const bool vk_unaligned = !self._cuda_bwd.valid() && self._vk_bwd.valid() &&
                              (quantized ? !vk_aligned(dlogits, self._dummy.view(), dh)
                                         : !vk_aligned(dlogits, weights.packed, dh));
    if (!dense && ((!quantized && self._hook_precision == ComputePrecision::fp32) || !self._native_requested ||
                   !(self._cuda_bwd.valid() || self._vk_bwd.valid()) || vk_unaligned ||
                   (!self._allow_small_native && vocab_count < 256u && hidden_dim < 256u))) {
        return Result<bool>::success(false);
    }
    auto status = self.dgrad(batch, dlogits, weights, dh, rows, vocab_count, hidden_dim,
                             accumulate != 0u, vocab, vocab_offset);
    if (!status.ok()) { return Result<bool>::failure(std::move(status)); }
    return Result<bool>::success(true);
}

Result<bool> TrainGemmExecutor::_lm_wgrad_batch_hook(
    void *context, QwenCommandBatch &batch, BufferView<float> dlogits, BufferView<float> hidden,
    BufferView<float> dw, uint32_t rows, uint32_t hidden_dim, uint32_t vocab,
    uint32_t vocab_offset, uint32_t vocab_count, uint32_t accumulate) noexcept {
    auto &self = *static_cast<TrainGemmExecutor *>(context);
    const bool dense = vocab_offset == 0u && vocab_count == vocab;
    const bool vk_unaligned = !self._cuda_bwd.valid() && self._vk_bwd.valid() &&
                              !vk_aligned(dlogits, hidden, dw);
    if (!dense && (self._hook_precision == ComputePrecision::fp32 || !self._native_requested ||
                   !(self._cuda_bwd.valid() || self._vk_bwd.valid()) || vk_unaligned ||
                   (!self._allow_small_native && vocab_count < 256u && hidden_dim < 256u))) {
        return Result<bool>::success(false);
    }
    auto status = self.wgrad(batch, dlogits, hidden, dw, rows, vocab_count, hidden_dim,
                             self._hook_precision, accumulate != 0u, vocab, vocab_offset);
    if (!status.ok()) { return Result<bool>::failure(std::move(status)); }
    return Result<bool>::success(true);
}

LmHeadGemmHooks TrainGemmExecutor::make_lm_head_hooks(ComputePrecision precision) noexcept {
    _hook_precision = precision;
    return LmHeadGemmHooks{this, &_lm_forward_hook, &_lm_dgrad_hook, &_lm_wgrad_hook,
                           &_lm_forward_batch_hook, &_lm_dgrad_batch_hook, &_lm_wgrad_batch_hook};
}

}// namespace luisa::qwen::train
