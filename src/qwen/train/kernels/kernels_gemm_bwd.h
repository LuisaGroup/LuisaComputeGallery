#pragma once
// Portable FP32/BF16-storage GEMM training kernels. Factories are device-free.
//
// The original fallback kernels use one 256-thread CTA per 16x16 output tile.
// The P2 `*_tiled_*` factories keep the same argument ABI but use a 64x64 output
// tile, a 16-wide K-major shared stage and a compile-time 4x4 register tile per
// thread (8 KiB shared, 256 threads). For those kernels `column_blocks` is
// ceil(output_columns / 64). Dispatch both families through plan_qwen_threads.
// The extra split-M argument `tiles_per_slice` belongs to the original 16x16
// split-M kernel and is ceil(N/16) * ceil(K/16).

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

using TrainGemmFwdF32Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainGemmFwdBf16Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainGemmDgradF32Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainGemmDgradBf16Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainGemmWgradKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainGemmWgradSplitPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainGemmWgradSplitReduceKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t)>;
using TrainAddInplaceKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, uint32_t)>;
using TrainDequantToBf16Kernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<uint32_t>,
    uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainScaleF32Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, float, uint32_t)>;

[[nodiscard]] TrainGemmFwdF32Kernel make_train_gemm_f32_fwd_kernel(bool has_residual) noexcept;
[[nodiscard]] TrainGemmFwdBf16Kernel make_train_gemm_bf16_fwd_kernel(bool has_residual) noexcept;
[[nodiscard]] TrainGemmDgradF32Kernel make_gemm_dgrad_f32_kernel() noexcept;
[[nodiscard]] TrainGemmDgradBf16Kernel make_gemm_dgrad_bf16_kernel() noexcept;
[[nodiscard]] TrainGemmWgradKernel make_gemm_wgrad_f32_kernel() noexcept;

// P2 portable 64x64 register-tiled realizations. FP32 arithmetic is kept exact
// (no BF16 rounding); the BF16 variants only decode the stored weight operand.
[[nodiscard]] TrainGemmFwdF32Kernel make_train_gemm_tiled_fwd_f32_kernel(bool has_residual) noexcept;
[[nodiscard]] TrainGemmFwdBf16Kernel make_train_gemm_tiled_fwd_bf16_kernel(bool has_residual) noexcept;
[[nodiscard]] TrainGemmDgradF32Kernel make_train_gemm_tiled_dgrad_f32_kernel() noexcept;
[[nodiscard]] TrainGemmDgradBf16Kernel make_train_gemm_tiled_dgrad_bf16_kernel() noexcept;
[[nodiscard]] TrainGemmWgradKernel make_train_gemm_tiled_wgrad_f32_kernel() noexcept;

[[nodiscard]] TrainGemmWgradSplitPartialKernel make_gemm_wgrad_split_m_partial_kernel() noexcept;
[[nodiscard]] TrainGemmWgradSplitReduceKernel make_gemm_wgrad_split_m_reduce_kernel() noexcept;
[[nodiscard]] TrainAddInplaceKernel make_add_inplace_f32_kernel() noexcept;
[[nodiscard]] TrainDequantToBf16Kernel make_dequant_q8_0_to_bf16_kernel() noexcept;
[[nodiscard]] TrainDequantToBf16Kernel make_dequant_fp8_to_bf16_kernel() noexcept;
[[nodiscard]] TrainScaleF32Kernel make_scale_f32_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
