#pragma once
// Portable deterministic GDN training forward/backward kernels. All factories
// are device-free and use only FP32/integer buffers and bounded shared memory.

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

// Sixteen tokens bound recurrent replay scratch to 32 MiB at the 4B geometry
// and match the native WY/UT tile used by TrainGdnExecutor.
inline constexpr uint32_t kGdnChunkSize = 16u;

using TrainGdnConvFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t)>;
using TrainGdnConvDsrcKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t)>;
using TrainGdnConvDwPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainGdnConvDwReduceKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;
using TrainGdnConvDwFusedKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t)>;

using TrainGdnGatesFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, float)>;
using TrainGdnGatesDaDbKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float)>;
using TrainGdnGatesDparamPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t)>;
using TrainGdnGatesDparamReduceKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t)>;
using TrainGdnGatesBwdFusedKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float, uint32_t)>;

using TrainGdnQkNormFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t,
    float, float, uint32_t)>;
using TrainGdnQkNormBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t, float, float, uint32_t)>;

using TrainGdnRecurrentFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<int32_t>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t)>;
using TrainGdnRecurrentBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t)>;
using TrainGdnRecurrentReduceQkKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t)>;

[[nodiscard]] TrainGdnConvFwdKernel make_gdn_conv1d_train_fwd_kernel() noexcept;
[[nodiscard]] TrainGdnConvDsrcKernel make_gdn_conv1d_bwd_dsrc_kernel() noexcept;
[[nodiscard]] TrainGdnConvDwPartialKernel make_gdn_conv1d_bwd_dw_partial_kernel() noexcept;
[[nodiscard]] TrainGdnConvDwReduceKernel make_gdn_conv1d_bwd_dw_reduce_kernel() noexcept;
[[nodiscard]] TrainGdnConvDwFusedKernel make_gdn_conv1d_bwd_dw_fused_kernel() noexcept;
[[nodiscard]] TrainGdnGatesFwdKernel make_gdn_gates_train_fwd_kernel() noexcept;
[[nodiscard]] TrainGdnGatesDaDbKernel make_gdn_gates_bwd_da_db_kernel() noexcept;
[[nodiscard]] TrainGdnGatesDparamPartialKernel make_gdn_gates_bwd_dparam_partial_kernel() noexcept;
[[nodiscard]] TrainGdnGatesDparamReduceKernel make_gdn_gates_bwd_dparam_reduce_kernel() noexcept;
[[nodiscard]] TrainGdnGatesBwdFusedKernel make_gdn_gates_bwd_fused_kernel() noexcept;
[[nodiscard]] TrainGdnQkNormFwdKernel make_gdn_qk_norm_train_fwd_kernel() noexcept;
[[nodiscard]] TrainGdnQkNormBwdKernel make_gdn_qk_norm_bwd_kernel() noexcept;
[[nodiscard]] TrainGdnRecurrentFwdKernel make_gdn_recurrent_train_fwd_kernel() noexcept;
[[nodiscard]] TrainGdnRecurrentBwdKernel make_gdn_recurrent_bwd_kernel() noexcept;
[[nodiscard]] TrainGdnRecurrentReduceQkKernel make_gdn_recurrent_reduce_qk_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
