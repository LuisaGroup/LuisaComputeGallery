#pragma once
// Qwen4-35B-A3B engine layer -- portable Luisa DSL operators + FP64 CPU
// reference oracles (Plan 03A). Namespace luisa::qwen4.
//
// Contents:
//  A. ref_qwen4_* -- pure-host FP64 (double-accumulation) reference oracles of
//     every core-layer operator. Zero device dependency; the device kernels
//     and (in Plan 03B) the CUDA NVRTC kernels are differentially tested
//     against these oracles.
//  B. make_qwen4_*_kernel -- device-free portable Luisa DSL kernel factories
//     (DX12 / Vulkan / CUDA), plus the Qwen4DslOps executor that compiles them
//     once on a Device for one Qwen4WeightFormat and records dispatches into a
//     compute::CommandList.
//
// Cross-backend portability rules enforced here (Plan 03 section 3.1):
//  * every Shared<T> allocation stays <= 32 KiB per block (DX12 TGSM limit);
//  * every grid that can exceed 65,535 groups per dimension uses a 2D
//    total-thread dispatch (min(groups, 65535), ceil(groups / 65535)) with the
//    linear index recovered as dispatch_y()*dispatch_size().x + dispatch_x();
//  * warp collectives pin set_warp_size(32) (RTX 4080 SUPER is wave32 on
//    DX/VK/CUDA, matching src/qwen/qwen/dsl_ops.cpp and qwen4_ngram.cpp) and
//    use block-uniform guards; warp_is_first_active_lane() is used where a
//    first-lane predicate is needed (NEVER warp_first_active_lane());
//  * zero floating-point atomic races: the MoE weighted combination writes a
//    deterministic [T, K, H] slot buffer and reduces over slot = 0..K-1;
//  * every weight-consuming kernel decodes ALL four Qwen4WeightFormats
//    (bf16 2/word, fp8_e4m3 4/word + FP32 scale per 64-group, q8_0 4/word +
//    FP32 scale per 32-group, w4_a16 8/word + FP32 scale per {32,64,128}-group)
//    with FP32 accumulation.
//
// Weight storage ABI (identical to qwen/dsl_ops.h): matrices are stored
// ROW-PER-OUTPUT, K contiguous: W[n*K + k] is the weight of output n, input k,
// so y[m,n] = sum_k x[m,k] * W[n,k].
//
// Library code never throws and never uses RTTI; ordinary failures are Status.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "qwen4/qwen4_common.h"
#include "qwen4/qwen4_qsa_cache.h"
#include "qwen/dsl_ops.h"// launch plans + weight packing helpers (lc-example-qwen)

namespace luisa::qwen4 {

// ===========================================================================
// A. FP64 CPU reference oracles (double accumulation, zero device).
// Every oracle validates its shapes fail-closed and writes nothing on failure.
// ===========================================================================

// 1. Token embedding + 4-stream replication (branch-major):
//    X_out[t, c*H + d] = embed_f32[tokens[t]*H + d] for c in [0, C).
[[nodiscard]] Status ref_qwen4_embed_replicate4(
    luisa::span<const uint32_t> tokens, luisa::span<const float> embed_f32 /*[vocab, H]*/,
    uint32_t H, uint32_t C, luisa::span<float> X_out /*[T, C*H]*/) noexcept;

// 2. Generic FP64 matmul: y[m,n] = sum_k x[m,k] * w[n,k] (+ residual[m,n]).
[[nodiscard]] Status ref_qwen4_matmul(luisa::span<const float> x /*[M,K]*/, uint64_t M,
                                      uint64_t K, luisa::span<const float> w /*[N,K]*/,
                                      uint64_t N, luisa::span<float> y /*[M,N]*/,
                                      luisa::span<const float> residual_opt = {}) noexcept;

// 3. HC per-branch RMSNorm over H dims of each of the C streams:
//    norm_out[t, c*H+d] = X * rsqrt(mean(X^2)+eps) * w_eff[c*H+d],
//    w_eff = w (direct) or 1+w (one_plus_w).
[[nodiscard]] Status ref_qwen4_hc_branch_rmsnorm(
    luisa::span<const float> X /*[T, C*H]*/, luisa::span<const float> w /*[C*H]*/,
    uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv,
    luisa::span<float> norm_out /*[T, C*H]*/) noexcept;

// 4. HC pre-mix (exact equations):
//    r = SiLU((W_down * norm_X) / C)                    [T, B]
//    G = sigmoid(W_up * r)                              [T, C*H]
//    block_in[t, d] = (1/C) * sum_c G[t, c*H+d] * norm_X[t, c*H+d]
//    inj[t, c] = 2 * sigmoid((W_inject * norm_X)[t, c] / C)   (when w_inject given)
[[nodiscard]] Status ref_qwen4_hc_pre_mix(
    luisa::span<const float> norm_X /*[T, C*H]*/, luisa::span<const float> w_down /*[B, C*H]*/,
    luisa::span<const float> w_up /*[C*H, B]*/, luisa::span<const float> w_inject_opt /*[C, C*H] or empty*/,
    uint32_t C, uint32_t H, uint32_t B, luisa::span<float> block_in_out /*[T, H]*/,
    luisa::span<float> inject_out_opt /*[T, C] or empty*/) noexcept;

// 5. HC post-inject: X_out[t, c*H+d] = X_unnorm[t, c*H+d] + inj[t, c] * y[t, d].
//    X_out may alias X_unnorm (the residual is the UN-normalized X).
[[nodiscard]] Status ref_qwen4_hc_post_inject(
    luisa::span<const float> X_unnorm /*[T, C*H]*/, luisa::span<const float> y /*[T, H]*/,
    luisa::span<const float> inj /*[T, C]*/, uint32_t C, uint32_t H,
    luisa::span<float> X_out /*[T, C*H]*/) noexcept;

// 6. GDN causal depthwise conv4 + SiLU + per-head FP32 L2 norm on Q and K
//    (x * rsqrt(sum(x^2) + eps), sum NOT mean) + Q scaling by 1/sqrt(head_dim).
//    qkv layout [Q | K | V]: QKV = (2*qk_heads + v_heads) * head_dim.
//    conv tap k reads the sample at time t - (K_conv-1-k); times < 0 read
//    history_in (raw pre-conv samples). history_out receives the last
//    (K_conv-1) raw samples of [history_in, qkv_in] so chunked == full.
[[nodiscard]] Status ref_qwen4_gdn_conv4_silu_l2norm(
    luisa::span<const float> qkv_in /*[T, QKV]*/, luisa::span<const float> conv_w /*[QKV, K_conv]*/,
    luisa::span<const float> history_in /*[(K_conv-1), QKV]*/, uint32_t qk_heads,
    uint32_t v_heads, uint32_t head_dim, float eps,
    luisa::span<float> q_out /*[T, qk_heads*head_dim]*/,
    luisa::span<float> k_out /*[T, qk_heads*head_dim]*/,
    luisa::span<float> v_out /*[T, v_heads*head_dim]*/,
    luisa::span<float> history_out /*[(K_conv-1), QKV]*/) noexcept;

// 7. GDN gates: beta = sigmoid(b); g = -exp(a_log) * softplus(a + dt_bias).
[[nodiscard]] Status ref_qwen4_gdn_gates(
    luisa::span<const float> a /*[T, Vh]*/, luisa::span<const float> b /*[T, Vh]*/,
    luisa::span<const float> a_log /*[Vh]*/, luisa::span<const float> dt_bias /*[Vh]*/,
    luisa::span<float> beta_out /*[T, Vh]*/, luisa::span<float> g_out /*[T, Vh]*/) noexcept;

// 8. GDN exact delta-rule recurrence. Qwen4 head mapping: each Q/K head serves
//    two CONSECUTIVE V heads, i.e. qk_h = v_h / (v_heads / qk_heads)
//    (NOT the Qwen3.5 tiled h % qk_heads pairing!). State [Vh, D, D] key-first:
//    S_bar = exp(g) * S; pred = S_bar^T k; S = S_bar + beta * outer(k, v - pred);
//    o = S^T q. State is carried across calls through state_inout.
[[nodiscard]] Status ref_qwen4_gdn_recurrent(
    luisa::span<const float> q /*[T, QKh*D]*/, luisa::span<const float> k /*[T, QKh*D]*/,
    luisa::span<const float> v /*[T, Vh*D]*/, luisa::span<const float> beta /*[T, Vh]*/,
    luisa::span<const float> g /*[T, Vh]*/, luisa::span<float> state_inout /*[Vh, D, D]*/,
    uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim,
    luisa::span<float> out /*[T, Vh*D]*/) noexcept;

// 9. GDN chunk-64 WY + UT algebraic prefill recurrence (the exact algebra of
//    the GPU kernel), matching ref_qwen4_gdn_recurrent to < 1e-5.
[[nodiscard]] Status ref_qwen4_gdn_chunk64_wy_ut(
    luisa::span<const float> q /*[T, QKh*D]*/, luisa::span<const float> k /*[T, QKh*D]*/,
    luisa::span<const float> v /*[T, Vh*D]*/, luisa::span<const float> beta /*[T, Vh]*/,
    luisa::span<const float> g /*[T, Vh]*/, luisa::span<float> state_inout /*[Vh, D, D]*/,
    uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim,
    luisa::span<float> out /*[T, Vh*D]*/) noexcept;

// 10. GDN output gated RMSNorm: DIRECT stored scale w (NOT 1+w) and a
//     sigmoid(z) output gate: out = (x * rsqrt(mean(x^2)+eps) * w) * sigmoid(z).
[[nodiscard]] Status ref_qwen4_gdn_sigmoid_gated_rmsnorm(
    luisa::span<const float> x /*[T, Vh*D]*/, luisa::span<const float> z /*[T, Vh*D]*/,
    luisa::span<const float> w /*[D]*/, uint32_t v_heads, uint32_t head_dim, float eps,
    luisa::span<float> out /*[T, Vh*D]*/) noexcept;

// 11. QSA prepare: split q_gate [T, 2*Qh*D] per head into q and gate; apply
//     per-head (1+w)-convention RMSNorm to q, k and idx_q (NOT to gate, NOT to
//     the raw index key); apply partial NeoX rotate-half RoPE on the first
//     rope_dims dims (theta, position pos0+t) to q, k and idx_q; extract the
//     un-normalized, un-rotated idx_raw_k.
[[nodiscard]] Status ref_qwen4_qsa_prepare_qkv_idx(
    luisa::span<const float> q_gate /*[T, 2*Qh*D]*/, luisa::span<const float> k_in /*[T, KVh*D]*/,
    luisa::span<const float> idx_qk /*[T, (idx_qh+1)*idx_D]*/, luisa::span<const float> q_norm_w /*[D]*/,
    luisa::span<const float> k_norm_w /*[D]*/, luisa::span<const float> idx_q_norm_w /*[idx_D]*/,
    uint32_t pos0, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
    uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta,
    float eps, Qwen4NormConvention conv, luisa::span<float> q_out /*[T, Qh*D]*/,
    luisa::span<float> gate_out /*[T, Qh*D]*/, luisa::span<float> k_out /*[T, KVh*D]*/,
    luisa::span<float> idx_q_out /*[T, idx_qh*idx_D]*/,
    luisa::span<float> idx_raw_k_out /*[T, idx_D]*/) noexcept;

// 12. QSA compressed index-key group update. Appends idx_raw_k [T, idx_D] to
//     the raw tail, forms every complete non-overlapping group of block_size,
//     mean-pools the raw keys, applies the (1+w)-convention RMSNorm with
//     idx_k_norm_w, applies partial RoPE at the GROUP-START position, writes
//     compressed_k at ABSOLUTE block indices (group_start_pos/block_size + g),
//     and leaves the remaining 0..block_size-1 raw keys in raw_k_tail_inout.
//     group_start_pos_inout / tail_len_inout are updated (the caller commits
//     them to the Qwen4QsaCache via advance() after the device dispatch).
[[nodiscard]] Status ref_qwen4_qsa_compress_groups(
    luisa::span<const float> idx_raw_k /*[T, idx_D]*/,
    luisa::span<float> raw_k_tail_inout /*[(block_size-1), idx_D]*/, uint32_t &tail_len_inout,
    uint32_t &group_start_pos_inout, luisa::span<const float> idx_k_norm_w /*[idx_D]*/,
    luisa::span<float> compressed_k /*[max_blocks, idx_D]*/, uint32_t block_size,
    uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps,
    Qwen4NormConvention conv) noexcept;

// 13. QSA indexer scoring + deterministic top-K causal block selection.
//     For query t at logical position pos_t = pos0 + t: complete causal blocks
//     are b in [0, pos_t / block_size);
//       score[t, b] = sum_h ReLU(dot(idx_q[t, h], compressed_k[b])) / sqrt(idx_D).
//     Select the top min(num_complete, top_k_blocks) blocks (higher score
//     wins; the LOWER block index breaks ties), expand each selected block b
//     (ascending block order) to {b*bs .. b*bs+bs-1}, then append the current
//     group's causal tokens [floor(pos_t/bs)*bs .. pos_t]. Unused slots are
//     padded with -1 and the valid count is stored at slot
//     max_selected = top_k_blocks*block_size + block_size (row_stride must be
//     max_selected + 1).
[[nodiscard]] Status ref_qwen4_qsa_select_topk(
    luisa::span<const float> idx_q /*[T, idx_qh*idx_D]*/,
    luisa::span<const float> compressed_k /*[num_blocks, idx_D]*/, uint32_t pos0,
    uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim,
    luisa::span<int32_t> selected_indices /*[T, row_stride]*/, uint32_t row_stride) noexcept;

// 14. QSA sparse main GQA attention over the selected indices. GQA mapping
//     kv_h = q_h / (q_heads / kv_heads); scale 1/sqrt(head_dim); FP64 online
//     softmax over the valid_count selected keys in row order; the output is
//     multiplied elementwise by sigmoid(gate).
[[nodiscard]] Status ref_qwen4_qsa_sparse_attn(
    luisa::span<const float> q /*[T, Qh*D]*/, luisa::span<const float> gate /*[T, Qh*D]*/,
    luisa::span<const float> k_cache /*[kv_len, KVh*D]*/,
    luisa::span<const float> v_cache /*[kv_len, KVh*D]*/,
    luisa::span<const int32_t> selected_indices /*[T, row_stride]*/, uint32_t q_heads,
    uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected,
    luisa::span<float> out /*[T, Qh*D]*/) noexcept;

// Dense causal GQA attention over positions [0, pos0+t] (the sparse-attention
// reference when top_k_blocks covers every complete block). Same scale/gate.
[[nodiscard]] Status ref_qwen4_dense_causal_gqa_attn(
    luisa::span<const float> q /*[T, Qh*D]*/, luisa::span<const float> gate /*[T, Qh*D]*/,
    luisa::span<const float> k_cache /*[kv_len, KVh*D]*/,
    luisa::span<const float> v_cache /*[kv_len, KVh*D]*/, uint32_t pos0, uint32_t q_heads,
    uint32_t kv_heads, uint32_t head_dim, luisa::span<float> out /*[T, Qh*D]*/) noexcept;

// 15. MoE router: FP32 softmax -> deterministic top-K (higher probability
//     wins; the LOWER expert id breaks ties) -> renormalize w[j] /= sum(w).
//     Output order is selection order (descending probability).
[[nodiscard]] Status ref_qwen4_moe_router_topk(
    luisa::span<const float> logits /*[T, E]*/, uint32_t E, uint32_t top_k,
    luisa::span<uint32_t> out_indices /*[T, top_k]*/,
    luisa::span<float> out_weights /*[T, top_k]*/) noexcept;

// 16. SwiGLU: out[m, i] = SiLU(gate_up[m, i]) * gate_up[m, I + i].
[[nodiscard]] Status ref_qwen4_swiglu(luisa::span<const float> gate_up /*[M, 2I]*/, uint32_t I,
                                      luisa::span<float> out /*[M, I]*/) noexcept;

// 17. Deterministic MoE combination:
//     out[t, d] = sum_k weights[t, k] * slot_outs[t, k, d]
//                 + sigmoid(shared_gate_logit[t]) * shared_out[t, d].
[[nodiscard]] Status ref_qwen4_moe_reduce_add_shared(
    luisa::span<const float> slot_outs /*[T, K, H]*/, luisa::span<const float> weights /*[T, K]*/,
    luisa::span<const float> shared_out /*[T, H]*/, luisa::span<const float> shared_gate_logit /*[T]*/,
    luisa::span<float> out /*[T, H]*/) noexcept;

// ===========================================================================
// B. Portable Luisa DSL kernel factories (device-free) + Qwen4DslOps.
// ===========================================================================

// ---- launch planning --------------------------------------------------------
// Total-thread 2D dispatch: work_items work items of `threads_per_item`
// threads, `block` threads per group, flattened into the 65,535-groups-per-
// dimension envelope. Kernels recover the linear work item as
//   (dispatch_y() * dispatch_size().x + dispatch_x()) / threads_per_item.
struct Qwen4Launch {
    uint32_t threads_x{0};// total threads x (= groups_x * block)
    uint32_t threads_y{0};// total threads y (= groups_y * block)
    uint32_t groups{0};   // linear group count before flattening
    uint64_t work_items{0};
    [[nodiscard]] bool empty() const noexcept { return work_items == 0u; }
};
// One thread per work item, `block` threads per group (default 128).
[[nodiscard]] Result<Qwen4Launch> qwen4_plan_thread_launch(uint64_t work_items,
                                                           uint32_t block = 128u) noexcept;
// One 32-lane warp per work item, 4 warps per 128-thread block.
[[nodiscard]] Result<Qwen4Launch> qwen4_plan_warp_launch(uint64_t warp_count) noexcept;

// ---- kernel factories -------------------------------------------------------
// Every factory is device-free and captures nothing; the returned kernel
// composes into a compute::CommandList through Qwen4DslOps (or directly).

// 1. embed_replicate4: one thread per (t, d); decodes table[tokens[t], d] once
//    and writes the C branch-major copies. 2D plan rows=T, cols=H.
using Qwen4EmbedReplicate4Kernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t> /*ids [T]*/, compute::Buffer<uint32_t> /*table packed [vocab, H]*/,
    compute::Buffer<float> /*scales (dummy for bf16)*/, compute::Buffer<float> /*X_out [T, C*H]*/,
    uint32_t /*tokens*/, uint32_t /*H*/, uint32_t /*C*/, uint32_t /*vocab*/,
    uint32_t /*scale_group*/, uint32_t /*padded_cols*/)>;
[[nodiscard]] Qwen4EmbedReplicate4Kernel
make_qwen4_embed_replicate4_kernel(Qwen4WeightFormat format) noexcept;

// 2. packed_gemv: one warp per output column n; one pass over K with M
//    register accumulators (M in [1, 8]); FP32 accumulation; optional residual.
using Qwen4PackedGemvKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [M, K]*/, compute::Buffer<uint32_t> /*w packed [N, K]*/,
    compute::Buffer<float> /*scales*/, compute::Buffer<float> /*residual [M, N] (dummy when none)*/,
    compute::Buffer<float> /*y [M, N]*/, uint32_t /*M*/, uint32_t /*N*/, uint32_t /*K*/,
    uint32_t /*scale_group*/, uint32_t /*has_residual*/)>;
[[nodiscard]] Qwen4PackedGemvKernel
make_qwen4_packed_gemv_kernel(Qwen4WeightFormat format) noexcept;

// 3. packed_gemm: one thread per (m, n) output (prefill M >= 1); FP32
//    accumulation; optional residual. 2D plan rows=M, cols=N (folded).
using Qwen4PackedGemmKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [M, K]*/, compute::Buffer<uint32_t> /*w packed [N, K]*/,
    compute::Buffer<float> /*scales*/, compute::Buffer<float> /*residual [M, N] (dummy when none)*/,
    compute::Buffer<float> /*y [M, N]*/, uint32_t /*M*/, uint32_t /*N*/, uint32_t /*K*/,
    uint32_t /*scale_group*/, uint32_t /*has_residual*/, uint32_t /*padded_cols*/)>;
[[nodiscard]] Qwen4PackedGemmKernel
make_qwen4_packed_gemm_kernel(Qwen4WeightFormat format) noexcept;

// 4. hc_branch_rmsnorm: one warp per (t, c) row over H dims.
using Qwen4HcBranchRmsNormKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*X [T, C*H]*/, compute::Buffer<float> /*w [C*H]*/,
    compute::Buffer<float> /*norm_out [T, C*H]*/, uint32_t /*tokens*/, uint32_t /*streams*/,
    uint32_t /*hidden*/, float /*eps*/, uint32_t /*one_plus_w*/)>;
[[nodiscard]] Qwen4HcBranchRmsNormKernel make_qwen4_hc_branch_rmsnorm_kernel() noexcept;

// 5a. hc_silu_scale: r[t, b] = SiLU(down_out[t, b] / C). One thread per (t, b).
using Qwen4HcSiluScaleKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*down_out [T, B]*/, compute::Buffer<float> /*r_out [T, B]*/,
    uint32_t /*tokens*/, uint32_t /*bottleneck*/, float /*inv_c*/)>;
[[nodiscard]] Qwen4HcSiluScaleKernel make_qwen4_hc_silu_scale_kernel() noexcept;

// 5b. hc_gate_mix_avg: block_in[t, d] = (1/C) * sum_c sigmoid(up_out[t, c*H+d])
//     * norm_X[t, c*H+d]. One thread per (t, d).
using Qwen4HcGateMixAvgKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*norm_X [T, C*H]*/, compute::Buffer<float> /*up_out [T, C*H]*/,
    compute::Buffer<float> /*block_in [T, H]*/, uint32_t /*tokens*/, uint32_t /*streams*/,
    uint32_t /*hidden*/)>;
[[nodiscard]] Qwen4HcGateMixAvgKernel make_qwen4_hc_gate_mix_avg_kernel() noexcept;

// 5c. hc_scale_sigmoid2: inj[t, c] = 2 * sigmoid(inject_out[t, c] / C).
using Qwen4HcScaleSigmoid2Kernel = compute::Kernel2D<void(
    compute::Buffer<float> /*inject_out [T, C]*/, compute::Buffer<float> /*inj [T, C]*/,
    uint32_t /*tokens*/, uint32_t /*streams*/, float /*inv_c*/)>;
[[nodiscard]] Qwen4HcScaleSigmoid2Kernel make_qwen4_hc_scale_sigmoid2_kernel() noexcept;

// 5d. hc_post_inject: X[t, c*H+d] += inj[t, c] * y[t, d]. One thread per (t, d),
//     looping the C streams (in-place on the un-normalized residual X).
using Qwen4HcPostInjectKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*X_inout [T, C*H]*/, compute::Buffer<float> /*y [T, H]*/,
    compute::Buffer<float> /*inj [T, C]*/, uint32_t /*tokens*/, uint32_t /*streams*/,
    uint32_t /*hidden*/)>;
[[nodiscard]] Qwen4HcPostInjectKernel make_qwen4_hc_post_inject_kernel() noexcept;

// 7. gdn_conv4_silu_l2norm: one warp per (t, qk_head) computes the conv4+SiLU
//    of the head's Q and K rows, the per-head L2 norms and the Q scale; one
//    warp per (t, v_head) computes the conv4+SiLU of the V row. Work items =
//    T * (qk_heads + v_heads); item < T*qk_heads is a QK item.
using Qwen4GdnConvSiluL2NormKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*qkv_in [T, QKV]*/, compute::Buffer<float> /*conv_w [QKV, K]*/,
    compute::Buffer<float> /*history_in [(K-1), QKV]*/, compute::Buffer<float> /*q_out [T, Q]*/,
    compute::Buffer<float> /*k_out [T, K]*/, compute::Buffer<float> /*v_out [T, V]*/,
    uint32_t /*tokens*/, uint32_t /*qk_heads*/, uint32_t /*v_heads*/, uint32_t /*head_dim*/,
    uint32_t /*kernel*/, float /*eps*/)>;
[[nodiscard]] Qwen4GdnConvSiluL2NormKernel make_qwen4_gdn_conv4_silu_l2norm_kernel() noexcept;

// 7b. gdn_conv_ring_update: history_out[j] = raw sample at time T-(K-1)+j of
//     [history_in, qkv_in]. One thread per (j, channel).
using Qwen4GdnConvRingUpdateKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*qkv_in [T, QKV]*/, compute::Buffer<float> /*history_in [(K-1), QKV]*/,
    compute::Buffer<float> /*history_out [(K-1), QKV]*/, uint32_t /*tokens*/,
    uint32_t /*qkv_dim*/, uint32_t /*kernel*/)>;
[[nodiscard]] Qwen4GdnConvRingUpdateKernel make_qwen4_gdn_conv_ring_update_kernel() noexcept;

// 8. gdn_gates: one thread per (t, h): beta = sigmoid(b), g = -exp(a_log) *
//    softplus(a + dt_bias).
using Qwen4GdnGatesKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*a [T, Vh]*/, compute::Buffer<float> /*b [T, Vh]*/,
    compute::Buffer<float> /*a_log [Vh]*/, compute::Buffer<float> /*dt_bias [Vh]*/,
    compute::Buffer<float> /*beta_out [T, Vh]*/, compute::Buffer<float> /*g_out [T, Vh]*/,
    uint32_t /*tokens*/, uint32_t /*v_heads*/)>;
[[nodiscard]] Qwen4GdnGatesKernel make_qwen4_gdn_gates_kernel() noexcept;

// 9. gdn_recurrent: one 128-thread block per V head; FP32 state update; Qwen4
//    consecutive V-head pairing (qk_h = v_h / (v_heads / qk_heads)).
using Qwen4GdnRecurrentKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q [T, QKh*D]*/, compute::Buffer<float> /*k [T, QKh*D]*/,
    compute::Buffer<float> /*v [T, Vh*D]*/, compute::Buffer<float> /*beta [T, Vh]*/,
    compute::Buffer<float> /*g [T, Vh]*/, compute::Buffer<float> /*state [Vh, D, D]*/,
    compute::Buffer<float> /*out [T, Vh*D]*/, uint32_t /*tokens*/, uint32_t /*qk_heads*/,
    uint32_t /*v_heads*/, uint32_t /*head_dim*/)>;
[[nodiscard]] Qwen4GdnRecurrentKernel make_qwen4_gdn_recurrent_kernel() noexcept;

// 10. gdn_chunk64_wy_ut: one 128-thread block per V head; the WY/UT algebraic
//     chunk-64 recurrence. w_scratch / v_new_scratch are [T, Vh*D] workspaces.
using Qwen4GdnChunk64Kernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q [T, QKh*D]*/, compute::Buffer<float> /*k [T, QKh*D]*/,
    compute::Buffer<float> /*v [T, Vh*D]*/, compute::Buffer<float> /*beta [T, Vh]*/,
    compute::Buffer<float> /*g [T, Vh]*/, compute::Buffer<float> /*state [Vh, D, D]*/,
    compute::Buffer<float> /*w_scratch [T, Vh*D]*/, compute::Buffer<float> /*v_new_scratch [T, Vh*D]*/,
    compute::Buffer<float> /*out [T, Vh*D]*/, uint32_t /*tokens*/, uint32_t /*qk_heads*/,
    uint32_t /*v_heads*/, uint32_t /*head_dim*/)>;
[[nodiscard]] Qwen4GdnChunk64Kernel make_qwen4_gdn_chunk64_wy_ut_kernel() noexcept;

// 11. gdn_sigmoid_gated_rmsnorm: one warp per (t, vh): direct scale w[D],
//     sigmoid(z) gate.
using Qwen4GdnSigmoidGatedRmsNormKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [T, Vh*D]*/, compute::Buffer<float> /*z [T, Vh*D]*/,
    compute::Buffer<float> /*w [D]*/, compute::Buffer<float> /*out [T, Vh*D]*/,
    uint32_t /*tokens*/, uint32_t /*v_heads*/, uint32_t /*head_dim*/, float /*eps*/)>;
[[nodiscard]] Qwen4GdnSigmoidGatedRmsNormKernel
make_qwen4_gdn_sigmoid_gated_rmsnorm_kernel() noexcept;

// 12. qsa_prepare_qkv_idx: one warp per (t, slot); slots = Qh (q+gate) + KVh
//     (k) + idx_qh (idx_q) + 1 (raw idx k).
using Qwen4QsaPrepareKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q_gate [T, 2*Qh*D]*/, compute::Buffer<float> /*k_in [T, KVh*D]*/,
    compute::Buffer<float> /*idx_qk [T, (idx_qh+1)*idx_D]*/, compute::Buffer<float> /*q_norm_w [D]*/,
    compute::Buffer<float> /*k_norm_w [D]*/, compute::Buffer<float> /*idx_q_norm_w [idx_D]*/,
    compute::Buffer<float> /*q_out [T, Qh*D]*/, compute::Buffer<float> /*gate_out [T, Qh*D]*/,
    compute::Buffer<float> /*k_out [T, KVh*D]*/, compute::Buffer<float> /*idx_q_out [T, idx_qh*idx_D]*/,
    compute::Buffer<float> /*idx_raw_k_out [T, idx_D]*/, uint32_t /*tokens*/, uint32_t /*pos0*/,
    uint32_t /*q_heads*/, uint32_t /*kv_heads*/, uint32_t /*head_dim*/, uint32_t /*idx_q_heads*/,
    uint32_t /*idx_head_dim*/, uint32_t /*rope_dims*/, float /*rope_theta*/, float /*eps*/,
    uint32_t /*one_plus_w*/)>;
[[nodiscard]] Qwen4QsaPrepareKernel make_qwen4_qsa_prepare_qkv_idx_kernel() noexcept;

// 13. qsa_kv_append (f32 position_major + bf16 blocked64): one thread per
//     (token, kv_head, word). kv_dtype: 0 = f32, 1 = bf16 (blocked64).
using Qwen4QsaKvAppendKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*k_in [T, KVh*D]*/, compute::Buffer<float> /*v_in [T, KVh*D]*/,
    compute::Buffer<float> /*k_cache*/, compute::Buffer<float> /*v_cache*/,
    uint32_t /*tokens*/, uint32_t /*kv_heads*/, uint32_t /*head_dim*/, uint32_t /*pos0*/,
    uint32_t /*capacity*/, uint32_t /*kv_dtype*/)>;
[[nodiscard]] Qwen4QsaKvAppendKernel make_qwen4_qsa_kv_append_kernel() noexcept;

// 13b. qsa_kv_append_fp8 (fp8_e4m3 blocked64, online per-(kv_head, 64-block)
//     scales): one 128-thread CTA per (touched 64-position block, kv_head).
using Qwen4QsaKvAppendFp8Kernel = compute::Kernel2D<void(
    compute::Buffer<float> /*k_in [T, KVh*D]*/, compute::Buffer<float> /*v_in [T, KVh*D]*/,
    compute::Buffer<float> /*k_cache*/, compute::Buffer<float> /*v_cache*/,
    compute::Buffer<float> /*k_scale*/, compute::Buffer<float> /*v_scale*/,
    uint32_t /*tokens*/, uint32_t /*kv_heads*/, uint32_t /*head_dim*/, uint32_t /*pos0*/,
    uint32_t /*capacity*/)>;
[[nodiscard]] Qwen4QsaKvAppendFp8Kernel make_qwen4_qsa_kv_append_fp8_kernel() noexcept;

// 14. qsa_idx_compress_groups: one warp per complete group; group g covers the
//     concatenated stream positions [group_start_pos + 4g, +4). Then the
//     tail-update kernel rewrites raw_k_tail (ordered after the compress
//     kernel in the same command list).
using Qwen4QsaIdxCompressKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*idx_raw_k [T, idx_D]*/, compute::Buffer<float> /*raw_k_tail [(bs-1), idx_D]*/,
    compute::Buffer<float> /*idx_k_norm_w [idx_D]*/, compute::Buffer<float> /*compressed_k [max_blocks, idx_D]*/,
    uint32_t /*tokens*/, uint32_t /*tail_len*/, uint32_t /*group_start_pos*/,
    uint32_t /*block_size*/, uint32_t /*idx_head_dim*/, uint32_t /*rope_dims*/,
    float /*rope_theta*/, float /*eps*/, uint32_t /*one_plus_w*/)>;
[[nodiscard]] Qwen4QsaIdxCompressKernel make_qwen4_qsa_idx_compress_kernel() noexcept;

// 14b. qsa_idx_tail_update: ONE warp rewrites raw_k_tail with the leftover
//     0..block_size-1 raw keys of the concatenated stream (provably race-free:
//     see the .cpp). Runs AFTER qsa_idx_compress_groups.
using Qwen4QsaIdxTailUpdateKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*idx_raw_k [T, idx_D]*/, compute::Buffer<float> /*raw_k_tail_inout [(bs-1), idx_D]*/,
    uint32_t /*tokens*/, uint32_t /*tail_len_in*/, uint32_t /*block_size*/,
    uint32_t /*idx_head_dim*/)>;
[[nodiscard]] Qwen4QsaIdxTailUpdateKernel make_qwen4_qsa_idx_tail_update_kernel() noexcept;

// 15a. qsa_idx_score_blocks: one warp per (t, b): score[t, b] =
//     sum_h ReLU(dot(idx_q[t, h], compressed_k[b])) / sqrt(idx_D), for
//     b < num_complete(t) = (pos0 + t) / block_size.
using Qwen4QsaIdxScoreKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*idx_q [T, idx_qh*idx_D]*/,
    compute::Buffer<float> /*compressed_k [num_blocks, idx_D]*/,
    compute::Buffer<float> /*scores [T, score_stride]*/, uint32_t /*tokens*/,
    uint32_t /*pos0*/, uint32_t /*block_size*/, uint32_t /*idx_q_heads*/,
    uint32_t /*idx_head_dim*/, uint32_t /*score_stride*/, uint32_t /*blocks_per_query*/)>;
[[nodiscard]] Qwen4QsaIdxScoreKernel make_qwen4_qsa_idx_score_blocks_kernel() noexcept;

// 15b. qsa_idx_topk_select: one warp per query; deterministic top-K (lower
//     block index breaks ties) into shared, ascending emission, current-group
//     tail append, -1 padding, valid_count at slot max_selected. Shared: 512
//     uints (top_k_blocks <= 512) = 2 KiB.
using Qwen4QsaIdxTopkKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*scores [T, score_stride] (scratch, made -inf as selected)*/,
    compute::Buffer<int> /*selected_indices [T, row_stride]*/, uint32_t /*tokens*/,
    uint32_t /*pos0*/, uint32_t /*block_size*/, uint32_t /*top_k_blocks*/,
    uint32_t /*score_stride*/, uint32_t /*max_selected*/)>;
[[nodiscard]] Qwen4QsaIdxTopkKernel make_qwen4_qsa_idx_topk_select_kernel() noexcept;

// 16. qsa_sparse_attn: one warp per (t, q_head); online FP32 softmax over the
//     valid_count selected keys in row order; scale 1/sqrt(head_dim); fused
//     sigmoid(gate) epilogue. kv_dtype: 0 = f32 position_major, 1 = bf16
//     blocked64, 2 = fp8_e4m3 blocked64 (scale buffer bound, dummy otherwise).
using Qwen4QsaSparseAttnKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q [T, Qh*D]*/, compute::Buffer<float> /*gate [T, Qh*D]*/,
    compute::Buffer<float> /*k_cache*/, compute::Buffer<float> /*v_cache*/,
    compute::Buffer<float> /*k_scale (dummy unless fp8)*/,
    compute::Buffer<float> /*v_scale (dummy unless fp8)*/,
    compute::Buffer<int> /*selected_indices [T, row_stride]*/, compute::Buffer<float> /*out [T, Qh*D]*/,
    uint32_t /*tokens*/, uint32_t /*q_heads*/, uint32_t /*kv_heads*/, uint32_t /*head_dim*/,
    uint32_t /*capacity*/, uint32_t /*kv_dtype*/, uint32_t /*max_selected*/,
    uint32_t /*row_stride*/)>;
[[nodiscard]] Qwen4QsaSparseAttnKernel make_qwen4_qsa_sparse_attn_kernel() noexcept;

// 17. moe_router_topk: one warp per query: FP32 softmax + deterministic top-K
//     + renormalize. E <= 1024 (32 scores per lane at E = 1024).
using Qwen4MoeRouterTopkKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*logits [T, E]*/, compute::Buffer<uint> /*indices [T, K]*/,
    compute::Buffer<float> /*weights [T, K]*/, uint32_t /*tokens*/, uint32_t /*experts*/,
    uint32_t /*top_k*/)>;
[[nodiscard]] Qwen4MoeRouterTopkKernel make_qwen4_moe_router_topk_kernel() noexcept;

// 18. moe_gather_tokens: x_grouped[i, d] = x[token_perm[i], d]. One thread per
//     (i, d). 2D plan rows=assignments, cols=H.
using Qwen4MoeGatherTokensKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [T, H]*/, compute::Buffer<uint> /*token_perm [A]*/,
    compute::Buffer<float> /*x_grouped [A, H]*/, uint32_t /*assignments*/, uint32_t /*hidden*/,
    uint32_t /*padded_cols*/)>;
[[nodiscard]] Qwen4MoeGatherTokensKernel make_qwen4_moe_gather_tokens_kernel() noexcept;

// 19. swiglu: out[m, i] = SiLU(gate_up[m, i]) * gate_up[m, I+i]. One thread per
//     (m, i). 2D plan rows=M, cols=I.
using Qwen4SwigluKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*gate_up [M, 2I]*/, compute::Buffer<float> /*out [M, I]*/,
    uint32_t /*rows*/, uint32_t /*intermediate*/, uint32_t /*padded_cols*/)>;
[[nodiscard]] Qwen4SwigluKernel make_qwen4_swiglu_kernel() noexcept;

// 19b. swiglu_split: out[m, i] = SiLU(gate[m, i]) * up[m, i] over SEPARATE
//      gate / up tensors (the persistent shared-expert projections are stored
//      as two standalone matrices, never interleaved). One thread per (m, i).
using Qwen4SwigluSplitKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*gate [M, I]*/, compute::Buffer<float> /*up [M, I]*/,
    compute::Buffer<float> /*out [M, I]*/, uint32_t /*rows*/, uint32_t /*intermediate*/,
    uint32_t /*padded_cols*/)>;
[[nodiscard]] Qwen4SwigluSplitKernel make_qwen4_swiglu_split_kernel() noexcept;

// 20. moe_scatter_to_slots: slot_outs[token_ids[i], slot_ids[i], d] =
//     y_grouped[i, d]. One thread per (i, d); zero FP atomics (the caller
//     guarantees (token, slot) uniqueness).
using Qwen4MoeScatterToSlotsKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*y_grouped [A, H]*/, compute::Buffer<uint> /*token_ids [A]*/,
    compute::Buffer<uint> /*slot_ids [A]*/, compute::Buffer<float> /*slot_outs [T, K, H]*/,
    uint32_t /*assignments*/, uint32_t /*hidden*/, uint32_t /*top_k*/,
    uint32_t /*padded_cols*/)>;
[[nodiscard]] Qwen4MoeScatterToSlotsKernel make_qwen4_moe_scatter_to_slots_kernel() noexcept;

// 21. moe_reduce_add_shared: out[t, d] = sum_k w[t, k] * slot_outs[t, k, d] +
//     sigmoid(shared_gate_logit[t]) * shared_out[t, d]. One thread per (t, d).
using Qwen4MoeReduceAddSharedKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*slot_outs [T, K, H]*/, compute::Buffer<float> /*weights [T, K]*/,
    compute::Buffer<float> /*shared_out [T, H]*/, compute::Buffer<float> /*shared_gate_logit [T]*/,
    compute::Buffer<float> /*out [T, H]*/, uint32_t /*tokens*/, uint32_t /*top_k*/,
    uint32_t /*hidden*/, uint32_t /*padded_cols*/)>;
[[nodiscard]] Qwen4MoeReduceAddSharedKernel make_qwen4_moe_reduce_add_shared_kernel() noexcept;

// 22. argmax_f32: one 128-thread block per row; deterministic lowest-index
//     tie-break argmax over [M, vocab].
using Qwen4ArgmaxKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*logits [M, vocab]*/, compute::Buffer<uint> /*indices [M]*/,
    uint32_t /*rows*/, uint32_t /*vocab*/)>;
[[nodiscard]] Qwen4ArgmaxKernel make_qwen4_argmax_f32_kernel() noexcept;

// ---------------------------------------------------------------------------
// Qwen4DslOps: compiles every portable shader once on a Device for one
// Qwen4WeightFormat (+ w4 group) and records dispatches into a
// compute::CommandList. All dispatch methods are fail-closed (invalid_argument
// on shape/geometry misuse) and leave `cmd` untouched on failure.
// ---------------------------------------------------------------------------
class Qwen4DslOps {
public:
    struct Deleter {
        void operator()(Qwen4DslOps *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4DslOps, Deleter>;

    struct Config {
        Qwen4WeightFormat format{Qwen4WeightFormat::bf16};
        // W4A16 scale group in {32, 64, 128}; ignored by the other formats.
        // FP8 is fixed at 64 and Q8_0 at 32 (the canonical groups).
        uint32_t w4_group{64};
    };

    // Compiles ALL portable shaders. Fails closed when the device reports a
    // warp size other than 32 (the warp-collective kernels pin 32 lanes) or a
    // shader fails to compile.
    [[nodiscard]] static Result<Ptr> create(compute::Device &device,
                                            const Config &config) noexcept;
    ~Qwen4DslOps() noexcept = default;
    Qwen4DslOps(const Qwen4DslOps &) = delete;
    Qwen4DslOps &operator=(const Qwen4DslOps &) = delete;

    [[nodiscard]] Qwen4WeightFormat weight_format() const noexcept { return _format; }
    // Scale group of the configured format (0 for bf16): fp8 64, q8_0 32, w4
    // the configured group.
    [[nodiscard]] uint32_t weight_group() const noexcept { return _group; }

    // ---- embedding / matmul ---------------------------------------------------
    [[nodiscard]] Status embed_replicate4(compute::CommandList &cmd,
                                          compute::BufferView<uint32_t> ids,
                                          compute::BufferView<uint32_t> table,
                                          compute::BufferView<float> scales,
                                          compute::BufferView<float> X_out, uint32_t T,
                                          uint32_t H, uint32_t C, uint32_t vocab) noexcept;
    // residual: empty view -> no residual add. M in [1, 8].
    [[nodiscard]] Status packed_gemv(compute::CommandList &cmd, compute::BufferView<float> x,
                                     compute::BufferView<uint32_t> w,
                                     compute::BufferView<float> scales,
                                     compute::BufferView<float> y, uint32_t M, uint32_t N,
                                     uint32_t K, compute::BufferView<float> residual = {}) noexcept;
    [[nodiscard]] Status packed_gemm(compute::CommandList &cmd, compute::BufferView<float> x,
                                     compute::BufferView<uint32_t> w,
                                     compute::BufferView<float> scales,
                                     compute::BufferView<float> y, uint32_t M, uint32_t N,
                                     uint32_t K, compute::BufferView<float> residual = {}) noexcept;

    // ---- hyper-connections ------------------------------------------------------
    [[nodiscard]] Status hc_branch_rmsnorm(compute::CommandList &cmd,
                                           compute::BufferView<float> X,
                                           compute::BufferView<float> w,
                                           compute::BufferView<float> norm_out, uint32_t T,
                                           uint32_t C, uint32_t H, float eps,
                                           Qwen4NormConvention conv) noexcept;
    // r = SiLU(down_out / C) over [T, B].
    [[nodiscard]] Status hc_silu_scale(compute::CommandList &cmd,
                                       compute::BufferView<float> down_out,
                                       compute::BufferView<float> r_out, uint32_t T, uint32_t B,
                                       uint32_t C) noexcept;
    // block_in[t, d] = (1/C) * sum_c sigmoid(up_out[t, c*H+d]) * norm_X[t, c*H+d].
    [[nodiscard]] Status hc_gate_mix_avg(compute::CommandList &cmd,
                                         compute::BufferView<float> norm_X,
                                         compute::BufferView<float> up_out,
                                         compute::BufferView<float> block_in, uint32_t T,
                                         uint32_t C, uint32_t H) noexcept;
    // inj = 2 * sigmoid(inject_out / C) over [T, C].
    [[nodiscard]] Status hc_scale_sigmoid2(compute::CommandList &cmd,
                                           compute::BufferView<float> inject_out,
                                           compute::BufferView<float> inj_out, uint32_t T,
                                           uint32_t C) noexcept;
    // X[t, c*H+d] += inj[t, c] * y[t, d] (in-place residual).
    [[nodiscard]] Status hc_post_inject(compute::CommandList &cmd,
                                        compute::BufferView<float> X_inout,
                                        compute::BufferView<float> y,
                                        compute::BufferView<float> inj, uint32_t T, uint32_t C,
                                        uint32_t H) noexcept;

    // ---- PLE (Plan 02 kernels, reused) -----------------------------------------
    [[nodiscard]] Status ple_kv_norm_gate(compute::CommandList &cmd,
                                          compute::BufferView<float> X,
                                          compute::BufferView<float> K,
                                          compute::BufferView<float> V,
                                          compute::BufferView<float> w_k,
                                          compute::BufferView<float> w_q,
                                          compute::BufferView<float> gv, uint32_t T, uint32_t C,
                                          uint32_t H, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status ple_dilated_conv4_silu_add(
        compute::CommandList &cmd, compute::BufferView<float> gv,
        compute::BufferView<float> norm_conv_w, compute::BufferView<float> conv_w,
        compute::BufferView<float> history_in, compute::BufferView<float> X_inout,
        compute::BufferView<float> history_out, uint32_t T, uint32_t C, uint32_t H,
        uint32_t kernel, uint32_t dilation, float eps, Qwen4NormConvention conv) noexcept;

    // ---- GDN ----------------------------------------------------------------------
    [[nodiscard]] Status gdn_conv4_silu_l2norm(compute::CommandList &cmd,
                                               compute::BufferView<float> qkv_in,
                                               compute::BufferView<float> conv_w,
                                               compute::BufferView<float> history_in,
                                               compute::BufferView<float> q_out,
                                               compute::BufferView<float> k_out,
                                               compute::BufferView<float> v_out, uint32_t T,
                                               uint32_t qk_heads, uint32_t v_heads,
                                               uint32_t head_dim, uint32_t kernel,
                                               float eps) noexcept;
    [[nodiscard]] Status gdn_conv_ring_update(compute::CommandList &cmd,
                                              compute::BufferView<float> qkv_in,
                                              compute::BufferView<float> history_in,
                                              compute::BufferView<float> history_out, uint32_t T,
                                              uint32_t qkv_dim, uint32_t kernel) noexcept;
    [[nodiscard]] Status gdn_gates(compute::CommandList &cmd, compute::BufferView<float> a,
                                   compute::BufferView<float> b, compute::BufferView<float> a_log,
                                   compute::BufferView<float> dt_bias,
                                   compute::BufferView<float> beta_out,
                                   compute::BufferView<float> g_out, uint32_t T,
                                   uint32_t v_heads) noexcept;
    [[nodiscard]] Status gdn_recurrent(compute::CommandList &cmd, compute::BufferView<float> q,
                                       compute::BufferView<float> k, compute::BufferView<float> v,
                                       compute::BufferView<float> beta,
                                       compute::BufferView<float> g,
                                       compute::BufferView<float> state,
                                       compute::BufferView<float> out, uint32_t T,
                                       uint32_t qk_heads, uint32_t v_heads,
                                       uint32_t head_dim) noexcept;
    [[nodiscard]] Status gdn_chunk64_wy_ut(compute::CommandList &cmd,
                                           compute::BufferView<float> q,
                                           compute::BufferView<float> k,
                                           compute::BufferView<float> v,
                                           compute::BufferView<float> beta,
                                           compute::BufferView<float> g,
                                           compute::BufferView<float> state,
                                           compute::BufferView<float> w_scratch,
                                           compute::BufferView<float> v_new_scratch,
                                           compute::BufferView<float> out, uint32_t T,
                                           uint32_t qk_heads, uint32_t v_heads,
                                           uint32_t head_dim) noexcept;
    [[nodiscard]] Status gdn_sigmoid_gated_rmsnorm(compute::CommandList &cmd,
                                                   compute::BufferView<float> x,
                                                   compute::BufferView<float> z,
                                                   compute::BufferView<float> w,
                                                   compute::BufferView<float> out, uint32_t T,
                                                   uint32_t v_heads, uint32_t head_dim,
                                                   float eps) noexcept;

    // ---- QSA ------------------------------------------------------------------------
    [[nodiscard]] Status qsa_prepare_qkv_idx(compute::CommandList &cmd,
                                             compute::BufferView<float> q_gate,
                                             compute::BufferView<float> k_in,
                                             compute::BufferView<float> idx_qk,
                                             compute::BufferView<float> q_norm_w,
                                             compute::BufferView<float> k_norm_w,
                                             compute::BufferView<float> idx_q_norm_w,
                                             compute::BufferView<float> q_out,
                                             compute::BufferView<float> gate_out,
                                             compute::BufferView<float> k_out,
                                             compute::BufferView<float> idx_q_out,
                                             compute::BufferView<float> idx_raw_k_out, uint32_t T,
                                             uint32_t pos0, uint32_t q_heads, uint32_t kv_heads,
                                             uint32_t head_dim, uint32_t idx_q_heads,
                                             uint32_t idx_head_dim, uint32_t rope_dims,
                                             float rope_theta, float eps,
                                             Qwen4NormConvention conv) noexcept;
    // Appends k_in/v_in [T, KVh*D] at [pos0, pos0+T) of the cache layer. The
    // cache dtype selects the realization (f32/bf16 elementwise, fp8 online
    // block scales). ensure_capacity(pos0 + T) must have committed residency.
    [[nodiscard]] Status qsa_kv_append(compute::CommandList &cmd, compute::BufferView<float> k_in,
                                       compute::BufferView<float> v_in, Qwen4QsaCache &cache,
                                       uint32_t qsa_layer, uint32_t pos0, uint32_t T) noexcept;
    // Forms every complete group of the concatenated [tail, idx_raw_k] stream,
    // writes compressed_k at absolute block indices and rewrites the raw tail.
    // Records TWO ordered dispatches (compress, then tail update). The caller
    // commits the new bookkeeping with cache.advance(T) afterwards.
    [[nodiscard]] Status qsa_idx_compress_groups(compute::CommandList &cmd,
                                                 compute::BufferView<float> idx_raw_k,
                                                 Qwen4QsaCache &cache, uint32_t qsa_layer,
                                                 compute::BufferView<float> idx_k_norm_w,
                                                 uint32_t T, uint32_t rope_dims, float rope_theta,
                                                 float eps, Qwen4NormConvention conv) noexcept;
    // scores_scratch: [T, blocks_per_query] FP32 workspace (made -inf as
    // blocks are selected). selected_indices: [T, row_stride] with
    // row_stride = top_k_blocks*block_size + block_size + 1.
    [[nodiscard]] Status qsa_idx_score_and_topk(compute::CommandList &cmd,
                                                compute::BufferView<float> idx_q,
                                                compute::BufferView<float> compressed_k,
                                                compute::BufferView<float> scores_scratch,
                                                compute::BufferView<int> selected_indices,
                                                uint32_t T, uint32_t pos0, uint32_t num_blocks,
                                                uint32_t block_size, uint32_t top_k_blocks,
                                                uint32_t idx_q_heads, uint32_t idx_head_dim,
                                                uint32_t row_stride) noexcept;
    // Sparse GQA attention over the selected indices of one cache layer.
    [[nodiscard]] Status qsa_sparse_attn(compute::CommandList &cmd, compute::BufferView<float> q,
                                         compute::BufferView<float> gate, Qwen4QsaCache &cache,
                                         uint32_t qsa_layer,
                                         compute::BufferView<int> selected_indices,
                                         compute::BufferView<float> out, uint32_t T,
                                         uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                                         uint32_t max_selected, uint32_t row_stride) noexcept;

    // ---- MoE / sampling ---------------------------------------------------------------
    [[nodiscard]] Status moe_router_topk(compute::CommandList &cmd,
                                         compute::BufferView<float> logits,
                                         compute::BufferView<uint32_t> indices,
                                         compute::BufferView<float> weights, uint32_t T,
                                         uint32_t E, uint32_t top_k) noexcept;
    [[nodiscard]] Status moe_gather_tokens(compute::CommandList &cmd,
                                           compute::BufferView<float> x,
                                           compute::BufferView<uint32_t> token_perm,
                                           compute::BufferView<float> x_grouped,
                                           uint32_t assignments, uint32_t H) noexcept;
    [[nodiscard]] Status swiglu(compute::CommandList &cmd, compute::BufferView<float> gate_up,
                                compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept;
    // out[m, i] = SiLU(gate[m, i]) * up[m, i] over separate gate/up tensors
    // (the persistent shared-expert projections; no [M, 2I] interleave needed).
    [[nodiscard]] Status swiglu_split(compute::CommandList &cmd, compute::BufferView<float> gate,
                                      compute::BufferView<float> up, compute::BufferView<float> out,
                                      uint32_t M, uint32_t I) noexcept;
    [[nodiscard]] Status moe_scatter_to_slots(compute::CommandList &cmd,
                                              compute::BufferView<float> y_grouped,
                                              compute::BufferView<uint32_t> token_ids,
                                              compute::BufferView<uint32_t> slot_ids,
                                              compute::BufferView<float> slot_outs,
                                              uint32_t assignments, uint32_t H,
                                              uint32_t top_k) noexcept;
    [[nodiscard]] Status moe_reduce_add_shared(compute::CommandList &cmd,
                                               compute::BufferView<float> slot_outs,
                                               compute::BufferView<float> weights,
                                               compute::BufferView<float> shared_out,
                                               compute::BufferView<float> shared_gate_logit,
                                               compute::BufferView<float> out, uint32_t T,
                                               uint32_t K, uint32_t H) noexcept;
    [[nodiscard]] Status argmax_f32(compute::CommandList &cmd, compute::BufferView<float> logits,
                                    compute::BufferView<uint32_t> indices, uint32_t M,
                                    uint32_t vocab) noexcept;

private:
    Qwen4DslOps() noexcept = default;

    Qwen4WeightFormat _format{Qwen4WeightFormat::bf16};
    uint32_t _group{0};
    // 1-element dummy float buffer bound for absent optional views (residual).
    compute::Buffer<float> _dummy{};

    // Shader members (compiled once in create()).
    using EmbedShader = compute::Shader2D<compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
                                          compute::Buffer<float>, compute::Buffer<float>, uint32_t,
                                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using GemvShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>,
                                         compute::Buffer<float>, compute::Buffer<float>,
                                         compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                         uint32_t, uint32_t>;
    using GemmShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>,
                                         compute::Buffer<float>, compute::Buffer<float>,
                                         compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                         uint32_t, uint32_t, uint32_t>;
    using HcNormShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                           compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                           float, uint32_t>;
    using HcSiluShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                           uint32_t, uint32_t, float>;
    using HcMixShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                          compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using HcSig2Shader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                           uint32_t, uint32_t, float>;
    using HcInjectShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using PleGateShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            uint32_t, uint32_t, uint32_t, float, uint32_t>;
    using PleConvShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                            float, uint32_t>;
    using GdnConvShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                            float>;
    using GdnRingShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using GdnGatesShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             uint32_t, uint32_t>;
    using GdnRecurrentShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                                 compute::Buffer<float>, compute::Buffer<float>,
                                                 compute::Buffer<float>, compute::Buffer<float>,
                                                 compute::Buffer<float>, uint32_t, uint32_t,
                                                 uint32_t, uint32_t>;
    using GdnChunkShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                             uint32_t>;
    using GdnOutNormShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                               compute::Buffer<float>, compute::Buffer<float>,
                                               uint32_t, uint32_t, uint32_t, float>;
    using QsaPrepareShader = compute::Shader2D<
        compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
        compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
        compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
        compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t>;
    using QsaKvAppendShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                                compute::Buffer<float>, compute::Buffer<float>,
                                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                uint32_t>;
    using QsaKvAppendFp8Shader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                                   compute::Buffer<float>, compute::Buffer<float>,
                                                   compute::Buffer<float>, compute::Buffer<float>,
                                                   uint32_t, uint32_t, uint32_t, uint32_t,
                                                   uint32_t>;
    using QsaCompressShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                                compute::Buffer<float>, compute::Buffer<float>,
                                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                uint32_t, float, float, uint32_t>;
    using QsaTailShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                            uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaScoreShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                             uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaTopkShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<int>, uint32_t,
                                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaAttnShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<int>, compute::Buffer<float>, uint32_t,
                                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                            uint32_t, uint32_t>;
    using RouterTopkShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>,
                                               compute::Buffer<float>, uint32_t, uint32_t,
                                               uint32_t>;
    using GatherShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>,
                                           compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using SwigluShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                           uint32_t, uint32_t, uint32_t>;
    using SwigluSplitShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                                compute::Buffer<float>, uint32_t, uint32_t,
                                                uint32_t>;
    using ScatterShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>,
                                            compute::Buffer<uint32_t>, compute::Buffer<float>,
                                            uint32_t, uint32_t, uint32_t, uint32_t>;
    using ReduceSharedShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>,
                                                 compute::Buffer<float>, compute::Buffer<float>,
                                                 compute::Buffer<float>, uint32_t, uint32_t,
                                                 uint32_t, uint32_t>;
    using ArgmaxShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>,
                                           uint32_t, uint32_t>;

    EmbedShader _embed{};
    GemvShader _gemv{};
    GemmShader _gemm{};
    HcNormShader _hc_norm{};
    HcSiluShader _hc_silu{};
    HcMixShader _hc_mix{};
    HcSig2Shader _hc_sig2{};
    HcInjectShader _hc_inject{};
    PleGateShader _ple_gate{};
    PleConvShader _ple_conv{};
    GdnConvShader _gdn_conv{};
    GdnRingShader _gdn_ring{};
    GdnGatesShader _gdn_gates{};
    GdnRecurrentShader _gdn_recurrent{};
    GdnChunkShader _gdn_chunk{};
    GdnOutNormShader _gdn_out_norm{};
    QsaPrepareShader _qsa_prepare{};
    QsaKvAppendShader _qsa_kv_append{};
    QsaKvAppendFp8Shader _qsa_kv_append_fp8{};
    QsaCompressShader _qsa_compress{};
    QsaTailShader _qsa_tail{};
    QsaScoreShader _qsa_score{};
    QsaTopkShader _qsa_topk{};
    QsaAttnShader _qsa_attn{};
    RouterTopkShader _router_topk{};
    GatherShader _gather{};
    SwigluShader _swiglu{};
    SwigluSplitShader _swiglu_split{};
    ScatterShader _scatter{};
    ReduceSharedShader _reduce_shared{};
    ArgmaxShader _argmax{};
};

}// namespace luisa::qwen4
