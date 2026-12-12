#pragma once
// Unified P2 training GEMM executor: native BF16 Tensor Core/cooperative-matrix
// routes, 64x64 portable FP32/BF16 DSL, deterministic split-M scratch and the
// P1 CrossEntropyLoss LM-head hook adapter.

#include <utility>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/command_batch.h"
#include "inference/common/kernels/cuda_native_gemm.h"
#include "inference/common/kernels/vk_coopmat_gemm.h"
#include "train/kernels/kernels_gemm_bwd.h"
#include "train/kernels/native_gemm_bwd.h"
#include "train/kernels/vk_coopmat_gemm_bwd.h"
#include "train/loss.h"

namespace luisa::qwen::train {

class TrainGemmExecutor {
private:
    template<typename Kernel>
    using ShaderFor = decltype(std::declval<compute::Device &>().compile(std::declval<Kernel>()));

    compute::Device *_device{nullptr};
    bool _native_requested{true};
    bool _allow_small_native{false};
    ComputePrecision _hook_precision{ComputePrecision::fp32};

    dsl::QwenNativeGemm _cuda_forward;
    dsl::QwenVkCoopmatGemm _vk_forward;
    kernels::NativeGemmBwd _cuda_bwd;
    kernels::VkCoopmatGemmBwd _vk_bwd;

    ShaderFor<kernels::TrainGemmFwdF32Kernel> _tiled_fwd_f32[2];
    ShaderFor<kernels::TrainGemmFwdBf16Kernel> _tiled_fwd_bf16[2];
    ShaderFor<kernels::TrainGemmDgradF32Kernel> _tiled_dgrad_f32;
    ShaderFor<kernels::TrainGemmDgradBf16Kernel> _tiled_dgrad_bf16;
    ShaderFor<kernels::TrainGemmWgradKernel> _tiled_wgrad;
    // Canonical M5 realizations remain compiled and owned as the fail-safe ABI.
    ShaderFor<kernels::TrainGemmFwdF32Kernel> _fallback_fwd_f32[2];
    ShaderFor<kernels::TrainGemmFwdBf16Kernel> _fallback_fwd_bf16[2];
    ShaderFor<kernels::TrainGemmDgradF32Kernel> _fallback_dgrad_f32;
    ShaderFor<kernels::TrainGemmDgradBf16Kernel> _fallback_dgrad_bf16;
    ShaderFor<kernels::TrainGemmWgradKernel> _fallback_wgrad;
    ShaderFor<kernels::TrainGemmWgradSplitReduceKernel> _split_reduce;
    ShaderFor<kernels::TrainDequantToBf16Kernel> _dequant_q8_0;
    ShaderFor<kernels::TrainDequantToBf16Kernel> _dequant_fp8;

    compute::Buffer<float> _dummy;
    compute::Buffer<float> _partial;
    size_t _partial_capacity{0u};
    uint32_t _last_split_m{0u};
    uint32_t _last_split_n{0u};
    compute::Buffer<uint32_t> _dequant_bf16;
    size_t _dequant_capacity{0u};

    template<typename Target>
    [[nodiscard]] Status _dequant_to_bf16(Target &, ParamComputeView, uint32_t, uint32_t,
                                          ParamComputeView &) noexcept;
    template<typename Target>
    [[nodiscard]] Status _forward_impl(Target &, compute::BufferView<float>, ParamComputeView,
        compute::BufferView<float>, compute::BufferView<float>, uint32_t, uint32_t, uint32_t,
        bool, uint32_t, uint32_t) noexcept;
    template<typename Target>
    [[nodiscard]] Status _dgrad_impl(Target &, compute::BufferView<float>, ParamComputeView,
        compute::BufferView<float>, uint32_t, uint32_t, uint32_t, bool, uint32_t, uint32_t) noexcept;
    template<typename Target>
    [[nodiscard]] Status _wgrad_impl(Target &, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, uint32_t, uint32_t, uint32_t, ComputePrecision,
        bool, uint32_t, uint32_t) noexcept;

    [[nodiscard]] static Result<bool> _lm_forward_hook(
        void *context, compute::Stream &, compute::BufferView<float>, ParamComputeView,
        compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) noexcept;
    [[nodiscard]] static Result<bool> _lm_dgrad_hook(
        void *context, compute::Stream &, compute::BufferView<float>, ParamComputeView,
        compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t) noexcept;
    [[nodiscard]] static Result<bool> _lm_wgrad_hook(
        void *context, compute::Stream &, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t) noexcept;
    [[nodiscard]] static Result<bool> _lm_forward_batch_hook(
        void *context, QwenCommandBatch &, compute::BufferView<float>, ParamComputeView,
        compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) noexcept;
    [[nodiscard]] static Result<bool> _lm_dgrad_batch_hook(
        void *context, QwenCommandBatch &, compute::BufferView<float>, ParamComputeView,
        compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t) noexcept;
    [[nodiscard]] static Result<bool> _lm_wgrad_batch_hook(
        void *context, QwenCommandBatch &, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t) noexcept;

public:
    // Small native tiles are opt-in for differential tests. Production keeps
    // projections with BOTH N and K below 256 on the exact portable path (the
    // same tiny-shape rule as inference); all 4B-scale projections go native.
    explicit TrainGemmExecutor(bool allow_small_native = false) noexcept
        : _allow_small_native{allow_small_native} {}
    TrainGemmExecutor(const TrainGemmExecutor &) = delete;
    TrainGemmExecutor &operator=(const TrainGemmExecutor &) = delete;

    [[nodiscard]] Status create(compute::Device &device) noexcept;
    [[nodiscard]] bool native_requested() const noexcept { return _native_requested; }
    [[nodiscard]] bool native_cuda_backward_available() const noexcept { return _cuda_bwd.valid(); }
    [[nodiscard]] bool native_vk_backward_available() const noexcept { return _vk_bwd.valid(); }
    [[nodiscard]] uint32_t last_split_m() const noexcept { return _last_split_m; }
    [[nodiscard]] uint32_t last_split_n() const noexcept { return _last_split_n; }
    [[nodiscard]] uint64_t dequant_scratch_bytes() const noexcept { return _dequant_capacity * sizeof(uint32_t); }
    [[nodiscard]] uint64_t partial_scratch_bytes() const noexcept { return _partial_capacity * sizeof(float); }

    // A zero stride means the dense stride (N for forward/dgrad dY). Native
    // forward reuse is limited to dense output; strided output uses the P2
    // native strided epilogue or asks the P1 hook fallback to handle it.
    [[nodiscard]] Status forward(
        compute::Stream &stream, compute::BufferView<float> x, ParamComputeView weights,
        compute::BufferView<float> residual, compute::BufferView<float> y,
        uint32_t m, uint32_t n, uint32_t k, bool has_residual,
        uint32_t y_stride = 0u, uint32_t y_col_offset = 0u) noexcept;
    [[nodiscard]] Status forward(
        QwenCommandBatch &batch, compute::BufferView<float> x, ParamComputeView weights,
        compute::BufferView<float> residual, compute::BufferView<float> y,
        uint32_t m, uint32_t n, uint32_t k, bool has_residual,
        uint32_t y_stride = 0u, uint32_t y_col_offset = 0u) noexcept;

    [[nodiscard]] Status dgrad(
        compute::Stream &stream, compute::BufferView<float> dy, ParamComputeView weights,
        compute::BufferView<float> dx, uint32_t m, uint32_t n, uint32_t k,
        bool accumulate, uint32_t dy_stride = 0u, uint32_t dy_col_offset = 0u) noexcept;
    [[nodiscard]] Status dgrad(
        QwenCommandBatch &batch, compute::BufferView<float> dy, ParamComputeView weights,
        compute::BufferView<float> dx, uint32_t m, uint32_t n, uint32_t k,
        bool accumulate, uint32_t dy_stride = 0u, uint32_t dy_col_offset = 0u) noexcept;

    [[nodiscard]] Status wgrad(
        compute::Stream &stream, compute::BufferView<float> dy, compute::BufferView<float> x,
        compute::BufferView<float> dw, uint32_t m, uint32_t n, uint32_t k,
        ComputePrecision precision, bool accumulate,
        uint32_t dy_stride = 0u, uint32_t dy_col_offset = 0u) noexcept;
    [[nodiscard]] Status wgrad(
        QwenCommandBatch &batch, compute::BufferView<float> dy, compute::BufferView<float> x,
        compute::BufferView<float> dw, uint32_t m, uint32_t n, uint32_t k,
        ComputePrecision precision, bool accumulate,
        uint32_t dy_stride = 0u, uint32_t dy_col_offset = 0u) noexcept;

    [[nodiscard]] LmHeadGemmHooks make_lm_head_hooks(ComputePrecision precision) noexcept;
};

}// namespace luisa::qwen::train
