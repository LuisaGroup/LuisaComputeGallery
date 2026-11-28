#pragma once
// Portable FP32/BF16-storage GEMM training kernels. Factories are device-free.
//
// All tiled kernels use one 256-thread CTA per 16x16 output tile and two
// Shared<float> arrays (2 KiB total). Dispatch them as Kernel2D with a
// plan_qwen_threads(tile_count * 256) plan: dispatch(plan.total_x, plan.total_y).
// `column_blocks` is ceil(output_columns / 16). The extra split-M argument
// `tiles_per_slice` is ceil(N/16) * ceil(K/16).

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

[[nodiscard]] TrainGemmFwdF32Kernel make_train_gemm_f32_fwd_kernel(bool has_residual) noexcept;
[[nodiscard]] TrainGemmFwdBf16Kernel make_train_gemm_bf16_fwd_kernel(bool has_residual) noexcept;
[[nodiscard]] TrainGemmDgradF32Kernel make_gemm_dgrad_f32_kernel() noexcept;
[[nodiscard]] TrainGemmDgradBf16Kernel make_gemm_dgrad_bf16_kernel() noexcept;
[[nodiscard]] TrainGemmWgradKernel make_gemm_wgrad_f32_kernel() noexcept;
[[nodiscard]] TrainGemmWgradSplitPartialKernel make_gemm_wgrad_split_m_partial_kernel() noexcept;
[[nodiscard]] TrainGemmWgradSplitReduceKernel make_gemm_wgrad_split_m_reduce_kernel() noexcept;
[[nodiscard]] TrainAddInplaceKernel make_add_inplace_f32_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
