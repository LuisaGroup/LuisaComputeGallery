#pragma once
// Portable causal GQA sigmoid-gated attention training forward/backward.
// One 128-thread CTA owns each (token,q-head), or each (token,kv-head) for
// dK/dV. Head dimensions up to 256 use at most two accumulators per thread.
// No atomics are used; packed document masks are block-uniform per key/query.

#include <cstdint>

#include <luisa/dsl/syntax.h>

namespace luisa::qwen::train::kernels {

using TrainAttnGatedFwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<int32_t>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t, float, uint32_t)>;
using TrainAttnGateAndDBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t)>;
using TrainAttnDqBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t,
    uint32_t, uint32_t, float, uint32_t)>;
using TrainAttnDkDvBwdKernel = compute::Kernel2D<void(
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int32_t>,
    compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t)>;

[[nodiscard]] TrainAttnGatedFwdKernel make_attn_gated_train_fwd_kernel() noexcept;
[[nodiscard]] TrainAttnGateAndDBwdKernel make_attn_gate_and_d_bwd_kernel() noexcept;
[[nodiscard]] TrainAttnDqBwdKernel make_attn_dq_bwd_kernel() noexcept;
[[nodiscard]] TrainAttnDkDvBwdKernel make_attn_dk_dv_bwd_kernel() noexcept;

}// namespace luisa::qwen::train::kernels
