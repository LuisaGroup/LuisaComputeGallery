#pragma once
// Fused cross-entropy and token/vocab-chunked tied-LM-head kernels.

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

using TrainCountValidTargetsKernel = compute::Kernel2D<void(
    compute::Buffer<int32_t>, compute::Buffer<float>, uint32_t, int32_t, float)>;
using TrainCountValidTargetsDevKernel = compute::Kernel2D<void(
    compute::Buffer<int32_t>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, int32_t)>;
using TrainCrossEntropyReduceLossDevKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t)>;
using TrainCrossEntropyFwdBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<int32_t>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    int32_t, float)>;
using TrainCrossEntropyFwdBwdScaledKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<int32_t>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, int32_t, float)>;
using TrainCrossEntropyReduceLossKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, float)>;
using TrainScaleBufferByDeviceScalarKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, uint32_t)>;

using TrainLmHeadChunkFwdF32Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainLmHeadChunkFwdBf16Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainLmHeadChunkDgradF32Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainLmHeadChunkDgradBf16Kernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainLmHeadChunkWgradKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;

[[nodiscard]] TrainCountValidTargetsKernel make_count_valid_targets_kernel() noexcept;
[[nodiscard]] TrainCountValidTargetsDevKernel make_count_valid_targets_dev_kernel() noexcept;
[[nodiscard]] TrainCrossEntropyReduceLossDevKernel make_cross_entropy_reduce_loss_dev_kernel() noexcept;
[[nodiscard]] TrainCrossEntropyFwdBwdKernel make_cross_entropy_fwd_bwd_kernel() noexcept;
[[nodiscard]] TrainCrossEntropyFwdBwdScaledKernel make_cross_entropy_fwd_bwd_scaled_kernel() noexcept;
[[nodiscard]] TrainCrossEntropyReduceLossKernel make_cross_entropy_reduce_loss_kernel() noexcept;
[[nodiscard]] TrainScaleBufferByDeviceScalarKernel make_scale_buffer_by_device_scalar_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkFwdF32Kernel make_lm_head_chunk_fwd_f32_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkFwdBf16Kernel make_lm_head_chunk_fwd_bf16_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkDgradF32Kernel make_lm_head_chunk_dgrad_f32_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkDgradBf16Kernel make_lm_head_chunk_dgrad_bf16_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkWgradKernel make_lm_head_chunk_wgrad_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkFwdF32Kernel make_lm_head_chunk_tiled_fwd_f32_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkFwdBf16Kernel make_lm_head_chunk_tiled_fwd_bf16_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkDgradF32Kernel make_lm_head_chunk_tiled_dgrad_f32_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkDgradBf16Kernel make_lm_head_chunk_tiled_dgrad_bf16_kernel() noexcept;
[[nodiscard]] TrainLmHeadChunkWgradKernel make_lm_head_chunk_tiled_wgrad_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
