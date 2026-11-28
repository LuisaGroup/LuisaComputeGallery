#pragma once
// Deterministic global gradient norm and fused portable optimizer kernels.

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

using TrainGradNormSqPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;
using TrainGradNormFinalizeKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, float)>;
using TrainZeroF32Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, uint32_t)>;
using TrainAdamWStepKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<uint32_t>, uint32_t, float, float, float, float, float,
    float, float)>;
using TrainAdamW8BitStepKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>,
    uint32_t, float, float, float, float, float, float, float)>;
using TrainSgdStepKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>,
    uint32_t, float, float, float, uint32_t)>;
using TrainSyncALogKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, uint32_t)>;

// P5 vectorized slab kernels. Vector counts are in float4/uint2 units. The
// eight-float step buffer is {lr, bc1, bc2, first_step, max_norm, grad_scale,
// reserved, reserved}; all step-dependent replay inputs live in that buffer.
using TrainGradNormSqPartialVec4Kernel = compute::Kernel2D<void(
    compute::Buffer<float4>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;
using TrainGradNormFinalizeDevKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t)>;
using TrainZeroF32Vec4Kernel = compute::Kernel2D<void(compute::Buffer<float4>, uint32_t)>;
using TrainAdamWStepVec4Kernel = compute::Kernel2D<void(
    compute::Buffer<float4>, compute::Buffer<float4>, compute::Buffer<float4>,
    compute::Buffer<float4>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float4>, compute::Buffer<uint2>, uint32_t,
    float, float, float, float, float, float, float)>;
using TrainAdamW8BitStepVec4Kernel = compute::Kernel2D<void(
    compute::Buffer<float4>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float4>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float4>,
    compute::Buffer<uint2>, uint32_t, float, float, float, float,
    float, float, float)>;
using TrainSgdStepVec4Kernel = compute::Kernel2D<void(
    compute::Buffer<float4>, compute::Buffer<float4>, compute::Buffer<float4>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float4>,
    compute::Buffer<uint2>, uint32_t, float, float, float, uint32_t)>;

[[nodiscard]] TrainGradNormSqPartialKernel make_grad_norm_sq_partial_kernel() noexcept;
[[nodiscard]] TrainGradNormFinalizeKernel make_grad_norm_finalize_kernel() noexcept;
[[nodiscard]] TrainZeroF32Kernel make_zero_f32_kernel() noexcept;
[[nodiscard]] TrainAdamWStepKernel make_adamw_step_kernel(bool write_bf16, bool zero_grad, bool write_compute_f32 = true) noexcept;
[[nodiscard]] TrainAdamW8BitStepKernel make_adamw_8bit_step_kernel(bool write_bf16, bool zero_grad, bool write_compute_f32 = true) noexcept;
[[nodiscard]] TrainSgdStepKernel make_sgd_step_kernel(bool has_momentum, bool nesterov,
                                                       bool write_bf16, bool zero_grad, bool write_compute_f32 = true) noexcept;
[[nodiscard]] TrainSyncALogKernel make_sync_a_log_to_ssm_a_kernel() noexcept;

[[nodiscard]] TrainGradNormSqPartialVec4Kernel make_grad_norm_sq_partial_vec4_kernel() noexcept;
[[nodiscard]] TrainGradNormFinalizeDevKernel make_grad_norm_finalize_dev_kernel() noexcept;
[[nodiscard]] TrainZeroF32Vec4Kernel make_zero_f32_vec4_kernel() noexcept;
[[nodiscard]] TrainAdamWStepVec4Kernel make_adamw_step_vec4_kernel(bool write_bf16, bool write_compute_f32,
                                                                 bool zero_grad, bool use_step_buf) noexcept;
[[nodiscard]] TrainAdamW8BitStepVec4Kernel make_adamw_8bit_step_vec4_kernel(bool write_bf16, bool write_compute_f32,
                                                                           bool zero_grad, bool use_step_buf) noexcept;
[[nodiscard]] TrainSgdStepVec4Kernel make_sgd_step_vec4_kernel(bool has_momentum, bool nesterov,
                                                               bool write_bf16, bool write_compute_f32,
                                                               bool zero_grad, bool use_step_buf) noexcept;

}// namespace luisa::qwen::train::kernels
