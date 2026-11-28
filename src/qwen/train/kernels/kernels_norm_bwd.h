#pragma once
// Deterministic RMSNorm and gated-RMSNorm backward kernels (zero atomics).
// Row kernels use one 256-thread block per row. Partial kernels use one block
// per row tile and write [num_row_blocks, dim]; reduce sums tiles in order.

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

using TrainRmsNormFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, float)>;
using TrainRmsNormDxKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, float)>;
using TrainRmsNormDwPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainNormDwReduceKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;
using TrainRmsNormDwFusedKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;
using TrainGdnGatedNormDwFusedKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;

using TrainGdnGatedNormFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float)>;
using TrainGdnGatedNormDxDzKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, float)>;
using TrainGdnGatedNormDwPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t)>;

[[nodiscard]] TrainRmsNormFwdKernel make_rmsnorm_train_fwd_kernel() noexcept;
[[nodiscard]] TrainRmsNormDxKernel make_rmsnorm_dx_bwd_kernel(bool has_d_sum_out) noexcept;
[[nodiscard]] TrainRmsNormDwPartialKernel make_rmsnorm_dw_partial_kernel() noexcept;
[[nodiscard]] TrainNormDwReduceKernel make_rmsnorm_dw_reduce_kernel() noexcept;
[[nodiscard]] TrainRmsNormDwFusedKernel make_rmsnorm_dw_fused_kernel() noexcept;

[[nodiscard]] TrainGdnGatedNormFwdKernel make_gdn_gated_norm_train_fwd_kernel() noexcept;
[[nodiscard]] TrainGdnGatedNormDxDzKernel make_gdn_gated_norm_bwd_dx_dz_kernel() noexcept;
[[nodiscard]] TrainGdnGatedNormDwPartialKernel make_gdn_gated_norm_bwd_dw_partial_kernel() noexcept;
[[nodiscard]] TrainNormDwReduceKernel make_gdn_gated_norm_bwd_dw_reduce_kernel() noexcept;
[[nodiscard]] TrainGdnGatedNormDwFusedKernel make_gdn_gated_norm_bwd_dw_fused_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
