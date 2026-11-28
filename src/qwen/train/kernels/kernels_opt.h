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

[[nodiscard]] TrainGradNormSqPartialKernel make_grad_norm_sq_partial_kernel() noexcept;
[[nodiscard]] TrainGradNormFinalizeKernel make_grad_norm_finalize_kernel() noexcept;
[[nodiscard]] TrainZeroF32Kernel make_zero_f32_kernel() noexcept;
[[nodiscard]] TrainAdamWStepKernel make_adamw_step_kernel(bool write_bf16, bool zero_grad) noexcept;
[[nodiscard]] TrainAdamW8BitStepKernel make_adamw_8bit_step_kernel(bool write_bf16, bool zero_grad) noexcept;
[[nodiscard]] TrainSgdStepKernel make_sgd_step_kernel(bool has_momentum, bool nesterov,
                                                       bool write_bf16, bool zero_grad) noexcept;
[[nodiscard]] TrainSyncALogKernel make_sync_a_log_to_ssm_a_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
