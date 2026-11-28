#pragma once
// Split and fused-[gate|up] SwiGLU backward, FP32 elementwise.

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

using TrainSwigluSplitFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t)>;
using TrainSwigluSplitBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t)>;
using TrainSwigluFusedBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t)>;

[[nodiscard]] TrainSwigluSplitFwdKernel make_swiglu_split_train_fwd_kernel() noexcept;
[[nodiscard]] TrainSwigluSplitBwdKernel make_swiglu_split_bwd_kernel() noexcept;
[[nodiscard]] TrainSwigluFusedBwdKernel make_swiglu_fused_bwd_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
