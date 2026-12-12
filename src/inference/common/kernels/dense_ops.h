#pragma once
// Shared dense FP32 transformer DSL kernels in lc-inference-common.
//
// Complements `kernels/dsl_ops.h` (which hosts packed [N, K] row-per-output
// decoder kernels for GGUF models) with dense FP32 kernels used by encoders and
// pre-transposed [K, N] models (EmbeddingGemma-2, BGE-M3, future Gemma/ViT):
//  1. Column-coalesced [K, N] tiled 16x16 GEMM (C = A @ B and C = A @ B + bias)
//  2. Row-wise RMSNorm (direct gamma), RMSNormNoWeight, and L2Normalize
//  3. 1D RoPE and 2D Axial RoPE
//  4. Bidirectional / sliding-window GQA attention (scores, row softmax, P*V)
//
// All shared-memory allocations stay well under DX12's 32 KiB TGSM limit and
// run identically across CUDA, DX12, Vulkan, and Metal.

#include <cstdint>

#include <luisa/core/basic_types.h>
#include <luisa/dsl/syntax.h>

namespace luisa::inference::dsl {

// ---- [K, N] column-coalesced FP32 tiled GEMM -------------------------------
inline constexpr uint32_t kGemmKnTileSize = 16u;

using GemmKnKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*A: [M, K]*/,
    compute::Buffer<float> /*B: [K, N]*/,
    compute::Buffer<float> /*C: [M, N]*/,
    uint32_t /*M*/,
    uint32_t /*N*/,
    uint32_t /*K*/)>;

using GemmKnBiasKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*A: [M, K]*/,
    compute::Buffer<float> /*B: [K, N]*/,
    compute::Buffer<float> /*bias: [N]*/,
    compute::Buffer<float> /*C: [M, N]*/,
    uint32_t /*M*/,
    uint32_t /*N*/,
    uint32_t /*K*/)>;

[[nodiscard]] GemmKnKernel make_gemm_kn_kernel() noexcept;
[[nodiscard]] GemmKnBiasKernel make_gemm_kn_bias_kernel() noexcept;

[[nodiscard]] inline compute::uint2 gemm_kn_dispatch_size(uint32_t M, uint32_t N) noexcept {
    auto ceil_div = [](uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; };
    return compute::make_uint2(
        ceil_div(N, kGemmKnTileSize) * kGemmKnTileSize,
        ceil_div(M, kGemmKnTileSize) * kGemmKnTileSize
    );
}

// ---- Dense FP32 row-wise normalization -------------------------------------
inline constexpr uint32_t kDenseNormBlock = 256u;

using DenseRMSNormKernel = compute::Kernel1D<void(
    compute::Buffer<float> /*x*/,
    compute::Buffer<float> /*y*/,
    compute::Buffer<float> /*gamma*/,
    uint32_t /*H*/,
    float /*eps*/)>;

using DenseRMSNormNoWeightKernel = compute::Kernel1D<void(
    compute::Buffer<float> /*x*/,
    compute::Buffer<float> /*y*/,
    uint32_t /*H*/,
    float /*eps*/)>;

using DenseL2NormalizeKernel = compute::Kernel1D<void(
    compute::Buffer<float> /*x*/,
    compute::Buffer<float> /*y*/,
    uint32_t /*D*/)>;

[[nodiscard]] DenseRMSNormKernel make_dense_rmsnorm_kernel() noexcept;
[[nodiscard]] DenseRMSNormNoWeightKernel make_dense_rmsnorm_no_weight_kernel() noexcept;
[[nodiscard]] DenseL2NormalizeKernel make_dense_l2_normalize_kernel() noexcept;

// ---- 1D & 2D Axial RoPE ----------------------------------------------------
inline constexpr uint32_t kDenseRopeBlock = 256u;

using DenseRoPE1DKernel = compute::Kernel1D<void(
    compute::Buffer<float> /*input*/,
    compute::Buffer<float> /*output*/,
    uint32_t /*S*/,
    uint32_t /*num_heads*/,
    uint32_t /*head_dim*/,
    float /*rope_theta*/)>;

using DenseAxialRoPE2DKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*qk_in*/,
    compute::Buffer<float> /*qk_out*/,
    compute::Buffer<int32_t> /*pos_ids*/,
    uint32_t /*num_heads*/,
    uint32_t /*head_dim*/,
    float /*rope_theta*/)>;

[[nodiscard]] DenseRoPE1DKernel make_dense_rope_1d_kernel() noexcept;
[[nodiscard]] DenseAxialRoPE2DKernel make_dense_axial_rope_2d_kernel() noexcept;

// ---- Bidirectional / sliding-window GQA attention --------------------------
inline constexpr uint32_t kDenseAttentionBlock = 256u;

using DenseGQAScoresKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q*/,
    compute::Buffer<float> /*k*/,
    compute::Buffer<float> /*mask*/,
    compute::Buffer<float> /*logits*/,
    uint32_t /*S*/,
    uint32_t /*num_q_heads*/,
    uint32_t /*num_kv_heads*/,
    uint32_t /*head_dim*/,
    float /*scale*/,
    uint32_t /*is_sliding*/,
    uint32_t /*sliding_window*/,
    float /*neg_large*/,
    uint32_t /*row_offset*/)>;

using DenseSoftmaxRowKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*logits*/,
    uint32_t /*S*/)>;

using DenseGQAPvKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*v*/,
    compute::Buffer<float> /*logits*/,
    compute::Buffer<float> /*out*/,
    uint32_t /*S*/,
    uint32_t /*num_q_heads*/,
    uint32_t /*num_kv_heads*/,
    uint32_t /*head_dim*/,
    uint32_t /*row_offset*/)>;

[[nodiscard]] DenseGQAScoresKernel make_dense_gqa_scores_kernel() noexcept;
[[nodiscard]] DenseSoftmaxRowKernel make_dense_softmax_row_kernel() noexcept;
[[nodiscard]] DenseGQAPvKernel make_dense_gqa_pv_kernel() noexcept;

}// namespace luisa::inference::dsl
