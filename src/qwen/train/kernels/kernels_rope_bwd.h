#pragma once
// Partial NeoX RoPE and full attention-prepare training kernels.
// Prepare row kernels use one 256-thread block per Q/K row. Weight partials
// have independent Q/K buffers, each [num_row_blocks, head_dim].

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

using TrainRopePartialBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<int32_t>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, float)>;

using TrainAttnPrepareFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<int32_t>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, float, float)>;

using TrainAttnPrepareBwdDxKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<int32_t>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float)>;

using TrainAttnPrepareBwdDwPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t)>;

using TrainAttnPrepareBwdDwReduceKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;
using TrainAttnPrepareBwdDwFusedKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t)>;

[[nodiscard]] TrainRopePartialBwdKernel make_rope_partial_bwd_kernel() noexcept;
[[nodiscard]] TrainAttnPrepareFwdKernel make_attn_prepare_train_fwd_kernel() noexcept;
[[nodiscard]] TrainAttnPrepareBwdDxKernel make_attn_prepare_bwd_dx_kernel() noexcept;
[[nodiscard]] TrainAttnPrepareBwdDwPartialKernel make_attn_prepare_bwd_dw_partial_kernel() noexcept;
[[nodiscard]] TrainAttnPrepareBwdDwReduceKernel make_attn_prepare_bwd_dw_reduce_kernel() noexcept;
[[nodiscard]] TrainAttnPrepareBwdDwFusedKernel make_attn_prepare_bwd_dw_fused_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
