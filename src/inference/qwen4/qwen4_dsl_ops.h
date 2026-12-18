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

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_qsa_cache.h"
#include "inference/common/kernels/dsl_ops.h"// launch plans + weight packing helpers (lc-example-qwen)

namespace luisa::qwen4
{

// ===========================================================================
// A. FP64 CPU reference oracles (double accumulation, zero device).
// Every oracle validates its shapes fail-closed and writes nothing on failure.
// ===========================================================================

// 1. Token embedding + 4-stream replication (branch-major):
//    X_out[t, c*H + d] = embed_f32[tokens[t]*H + d] for c in [0, C).
[[nodiscard]] Status ref_qwen4_embed_replicate4(
    luisa::span<const uint32_t> tokens, luisa::span<const float> embed_f32 /*[vocab, H]*/,
    uint32_t H, uint32_t C, luisa::span<float> X_out /*[T, C*H]*/
) noexcept;

// 2. Generic FP64 matmul: y[m,n] = sum_k x[m,k] * w[n,k] (+ residual[m,n]).
[[nodiscard]] Status ref_qwen4_matmul(luisa::span<const float> x /*[M,K]*/, uint64_t M, uint64_t K, luisa::span<const float> w /*[N,K]*/, uint64_t N, luisa::span<float> y /*[M,N]*/, luisa::span<const float> residual_opt = {}) noexcept;

// 3. HC per-branch RMSNorm over H dims of each of the C streams:
//    norm_out[t, c*H+d] = X * rsqrt(mean(X^2)+eps) * w_eff[c*H+d],
//    w_eff = w (direct) or 1+w (one_plus_w).
[[nodiscard]] Status ref_qwen4_hc_branch_rmsnorm(
    luisa::span<const float> X /*[T, C*H]*/, luisa::span<const float> w /*[C*H]*/,
    uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv,
    luisa::span<float> norm_out /*[T, C*H]*/
) noexcept;

// 4. HC pre-mix (exact equations):
//    r = SiLU((W_down * norm_X) / C)                    [T, B]
//    G = sigmoid(W_up * r)                              [T, C*H]
//    block_in[t, d] = (1/C) * sum_c G[t, c*H+d] * norm_X[t, c*H+d]
//    inj[t, c] = 2 * sigmoid((W_inject * norm_X)[t, c] / C)   (when w_inject given)
[[nodiscard]] Status ref_qwen4_hc_pre_mix(
    luisa::span<const float> norm_X /*[T, C*H]*/, luisa::span<const float> w_down /*[B, C*H]*/,
    luisa::span<const float> w_up /*[C*H, B]*/, luisa::span<const float> w_inject_opt /*[C, C*H] or empty*/,
    uint32_t C, uint32_t H, uint32_t B, luisa::span<float> block_in_out /*[T, H]*/,
    luisa::span<float> inject_out_opt /*[T, C] or empty*/
) noexcept;

// 5. HC post-inject: X_out[t, c*H+d] = X_unnorm[t, c*H+d] + inj[t, c] * y[t, d].
//    X_out may alias X_unnorm (the residual is the UN-normalized X).
[[nodiscard]] Status ref_qwen4_hc_post_inject(
    luisa::span<const float> X_unnorm /*[T, C*H]*/, luisa::span<const float> y /*[T, H]*/,
    luisa::span<const float> inj /*[T, C]*/, uint32_t C, uint32_t H,
    luisa::span<float> X_out /*[T, C*H]*/
) noexcept;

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
    luisa::span<float> history_out /*[(K_conv-1), QKV]*/
) noexcept;

// 7. GDN gates: beta = sigmoid(b); g = -exp(a_log) * softplus(a + dt_bias).
[[nodiscard]] Status ref_qwen4_gdn_gates(
    luisa::span<const float> a /*[T, Vh]*/, luisa::span<const float> b /*[T, Vh]*/,
    luisa::span<const float> a_log /*[Vh]*/, luisa::span<const float> dt_bias /*[Vh]*/,
    luisa::span<float> beta_out /*[T, Vh]*/, luisa::span<float> g_out /*[T, Vh]*/
) noexcept;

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
    luisa::span<float> out /*[T, Vh*D]*/
) noexcept;

// 9. GDN chunk-64 WY + UT algebraic prefill recurrence (the exact algebra of
//    the GPU kernel), matching ref_qwen4_gdn_recurrent to < 1e-5.
[[nodiscard]] Status ref_qwen4_gdn_chunk64_wy_ut(
    luisa::span<const float> q /*[T, QKh*D]*/, luisa::span<const float> k /*[T, QKh*D]*/,
    luisa::span<const float> v /*[T, Vh*D]*/, luisa::span<const float> beta /*[T, Vh]*/,
    luisa::span<const float> g /*[T, Vh]*/, luisa::span<float> state_inout /*[Vh, D, D]*/,
    uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim,
    luisa::span<float> out /*[T, Vh*D]*/
) noexcept;

// 10. GDN output gated RMSNorm: DIRECT stored scale w (NOT 1+w) and a
//     sigmoid(z) output gate: out = (x * rsqrt(mean(x^2)+eps) * w) * sigmoid(z).
[[nodiscard]] Status ref_qwen4_gdn_sigmoid_gated_rmsnorm(
    luisa::span<const float> x /*[T, Vh*D]*/, luisa::span<const float> z /*[T, Vh*D]*/,
    luisa::span<const float> w /*[D]*/, uint32_t v_heads, uint32_t head_dim, float eps,
    luisa::span<float> out /*[T, Vh*D]*/
) noexcept;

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
    luisa::span<float> idx_raw_k_out /*[T, idx_D]*/
) noexcept;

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
    Qwen4NormConvention conv
) noexcept;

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
    luisa::span<int32_t> selected_indices /*[T, row_stride]*/, uint32_t row_stride
) noexcept;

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
    luisa::span<float> out /*[T, Qh*D]*/
) noexcept;

// Dense causal GQA attention over positions [0, pos0+t] (the sparse-attention
// reference when top_k_blocks covers every complete block). Same scale/gate.
[[nodiscard]] Status ref_qwen4_dense_causal_gqa_attn(
    luisa::span<const float> q /*[T, Qh*D]*/, luisa::span<const float> gate /*[T, Qh*D]*/,
    luisa::span<const float> k_cache /*[kv_len, KVh*D]*/,
    luisa::span<const float> v_cache /*[kv_len, KVh*D]*/, uint32_t pos0, uint32_t q_heads,
    uint32_t kv_heads, uint32_t head_dim, luisa::span<float> out /*[T, Qh*D]*/
) noexcept;

// 15. MoE router: FP32 softmax -> deterministic top-K (higher probability
//     wins; the LOWER expert id breaks ties) -> renormalize w[j] /= sum(w).
//     Output order is selection order (descending probability).
[[nodiscard]] Status ref_qwen4_moe_router_topk(
    luisa::span<const float> logits /*[T, E]*/, uint32_t E, uint32_t top_k,
    luisa::span<uint32_t> out_indices /*[T, top_k]*/,
    luisa::span<float>    out_weights /*[T, top_k]*/
) noexcept;

// 16. SwiGLU: out[m, i] = SiLU(gate_up[m, i]) * gate_up[m, I + i].
[[nodiscard]] Status ref_qwen4_swiglu(luisa::span<const float> gate_up /*[M, 2I]*/, uint32_t I, luisa::span<float> out /*[M, I]*/) noexcept;

// 17. Deterministic MoE combination:
//     out[t, d] = sum_k weights[t, k] * slot_outs[t, k, d]
//                 + sigmoid(shared_gate_logit[t]) * shared_out[t, d].
[[nodiscard]] Status ref_qwen4_moe_reduce_add_shared(
    luisa::span<const float> slot_outs /*[T, K, H]*/, luisa::span<const float> weights /*[T, K]*/,
    luisa::span<const float> shared_out /*[T, H]*/, luisa::span<const float> shared_gate_logit /*[T]*/,
    luisa::span<float> out /*[T, H]*/
) noexcept;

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
[[nodiscard]] Result<Qwen4Launch> qwen4_plan_thread_launch(uint64_t work_items, uint32_t block = 128u) noexcept;
// One 32-lane warp per work item, 4 warps per 128-thread block.
[[nodiscard]] Result<Qwen4Launch> qwen4_plan_warp_launch(uint64_t warp_count) noexcept;

// ---- PR-3A packed-GEMV planning / dispatch gates ---------------------------
// Per-warp scale-cache budget (floats): 4 warps x 256 = 1024 floats = 4 KiB of
// TGSM, well under the 32 KiB DX12 TGSM limit. The scale cache is only selected
// when gpr = ceil(K / group) <= this per-warp cap; otherwise the legacy kernel
// keeps loading scales from global memory.
inline constexpr uint32_t kQwen4GemvScaleCachePerWarp = 256u;

// Host-computed checked log2 of the packed-word scale group:
//   group_words = group / pack(format)
// must be nonzero and a power of two. BF16 bypasses scales and returns 0.
[[nodiscard]] Result<uint32_t> qwen4_gemv_group_shift_host(Qwen4WeightFormat format, uint32_t group) noexcept;

// Host-side dispatch plan for one packed GEMV call (independent of M):
//  * group_shift: checked host log2(group / pack);
//  * scale_cache:  scaled format and gpr <= kQwen4GemvScaleCachePerWarp;
//  * vectorized:   scale_cache && scaled format && 16-byte-aligned x/w view
//                  offsets && K pack-aligned && words % 4 == 0 && a scale group
//                  spans whole uint4s (group_words % 4 == 0), so the aligned
//                  uint4 weight loads and float4 activation rows never cross a
//                  row/subview end or a scale group. BF16 stays on legacy.
struct Qwen4GemvDispatchPlan {
    uint32_t group_shift{0};
    bool scale_cache{false};
    bool vectorized{false};
};
[[nodiscard]] Result<Qwen4GemvDispatchPlan> qwen4_plan_packed_gemv(
    Qwen4WeightFormat format, uint32_t group, uint32_t K, uint64_t x_offset_bytes,
    uint64_t w_offset_bytes) noexcept;

// ---- kernel factories -------------------------------------------------------
// Every factory is device-free and captures nothing; the returned kernel
// composes into a compute::CommandList through Qwen4DslOps (or directly).

// 1. embed_replicate4: one thread per (t, d); decodes table[tokens[t], d] once
//    and writes the C branch-major copies. 2D plan rows=T, cols=H.
using Qwen4EmbedReplicate4Kernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t> /*ids [T]*/, compute::Buffer<uint32_t> /*table packed [vocab, H]*/,
    compute::Buffer<float> /*scales (dummy for bf16)*/, compute::Buffer<float> /*X_out [T, C*H]*/,
    uint32_t /*tokens*/, uint32_t /*H*/, uint32_t /*C*/, uint32_t /*vocab*/,
    uint32_t /*scale_group*/, uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4EmbedReplicate4Kernel
make_qwen4_embed_replicate4_kernel(Qwen4WeightFormat format) noexcept;

// 2. packed_gemv: one warp per output column n; one pass over K with M
//    register accumulators (M in [1, 8]); FP32 accumulation; optional residual.
//    `group_shift` is the host-checked log2(group / pack) uniform (replaces
//    the former device while-loop). The legacy kernel is the geometry/parity
//    fallback; the cached and vectorized kernels below preserve its exact
//    per-output FP32 accumulation/warp-reduction order.
using Qwen4PackedGemvKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [M, K]*/, compute::Buffer<uint32_t> /*w packed [N, K]*/,
    compute::Buffer<float> /*scales*/, compute::Buffer<float> /*residual [M, N] (dummy when none)*/,
    compute::Buffer<float> /*y [M, N]*/, uint32_t /*M*/, uint32_t /*N*/, uint32_t /*K*/,
    uint32_t /*scale_group*/, uint32_t /*group_shift*/, uint32_t /*has_residual*/
)>;
[[nodiscard]] Qwen4PackedGemvKernel
make_qwen4_packed_gemv_kernel(Qwen4WeightFormat format) noexcept;
// Scalar-word kernel with the per-column group scales cached in TGSM once per
// warp (selected for scaled formats when gpr <= kQwen4GemvScaleCachePerWarp).
// Budget: 4 warps x kQwen4GemvScaleCachePerWarp floats = 4 KiB TGSM.
[[nodiscard]] Qwen4PackedGemvKernel
make_qwen4_packed_gemv_cached_kernel(Qwen4WeightFormat format) noexcept;
// Aligned float4/uint4 specialization for the scaled formats (FP8/Q8/W4; BF16
// stays on the legacy kernel). Same word/lane walk and warp reduction as the
// legacy kernel; requires 16-byte-aligned x/w views and words % 4 == 0.
using Qwen4PackedGemvVecKernel = compute::Kernel2D<void(
    compute::Buffer<float4> /*x [M, K] as float4*/, compute::Buffer<uint4> /*w packed as uint4*/,
    compute::Buffer<float> /*scales*/, compute::Buffer<float> /*residual [M, N] (dummy when none)*/,
    compute::Buffer<float> /*y [M, N]*/, uint32_t /*M*/, uint32_t /*N*/, uint32_t /*K*/,
    uint32_t /*scale_group*/, uint32_t /*group_shift*/, uint32_t /*has_residual*/
)>;
[[nodiscard]] Qwen4PackedGemvVecKernel
make_qwen4_packed_gemv_vec_kernel(Qwen4WeightFormat format) noexcept;

// 3. packed_gemm: one thread per (m, n) output (prefill M >= 1); FP32
//    accumulation; optional residual. 2D plan rows=M, cols=N (folded).
using Qwen4PackedGemmKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [M, K]*/, compute::Buffer<uint32_t> /*w packed [N, K]*/,
    compute::Buffer<float> /*scales*/, compute::Buffer<float> /*residual [M, N] (dummy when none)*/,
    compute::Buffer<float> /*y [M, N]*/, uint32_t /*M*/, uint32_t /*N*/, uint32_t /*K*/,
    uint32_t /*scale_group*/, uint32_t /*has_residual*/, uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4PackedGemmKernel
make_qwen4_packed_gemm_kernel(Qwen4WeightFormat format) noexcept;

// 3b. packed_gemv_hc_inject / packed_gemm_hc_inject (PR-4B): explicit
//     hyper-connection inject projection epilogue. Compute dot[t, d] once with
//     the EXACT same dot-product order as packed_gemv / packed_gemm, then
//     update X_inout[t, c*H + d] += inj[t, c] * dot[t, d] in place for
//     c = 0..C-1 in fixed ascending order. N == H is validated by the host
//     wrapper (the projected columns are the hidden width). Optionally writes
//     the plain block_out [M, N] (dummy view + write_block_out == 0 otherwise).
using Qwen4PackedGemvHcInjectKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [M, K]*/, compute::Buffer<uint32_t> /*w packed [N, K]*/,
    compute::Buffer<float> /*scales*/, compute::Buffer<float> /*inj [M, C]*/,
    compute::Buffer<float> /*X_inout [M, C*H]*/,
    compute::Buffer<float> /*block_out [M, N] (dummy when not written)*/, uint32_t /*M*/,
    uint32_t /*N*/, uint32_t /*K*/, uint32_t /*scale_group*/, uint32_t /*group_shift*/,
    uint32_t /*streams*/, uint32_t /*write_block_out*/
)>;
[[nodiscard]] Qwen4PackedGemvHcInjectKernel
make_qwen4_packed_gemv_hc_inject_kernel(Qwen4WeightFormat format) noexcept;

using Qwen4PackedGemmHcInjectKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [M, K]*/, compute::Buffer<uint32_t> /*w packed [N, K]*/,
    compute::Buffer<float> /*scales*/, compute::Buffer<float> /*inj [M, C]*/,
    compute::Buffer<float> /*X_inout [M, C*H]*/,
    compute::Buffer<float> /*block_out [M, N] (dummy when not written)*/, uint32_t /*M*/,
    uint32_t /*N*/, uint32_t /*K*/, uint32_t /*scale_group*/, uint32_t /*streams*/,
    uint32_t /*write_block_out*/, uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4PackedGemmHcInjectKernel
make_qwen4_packed_gemm_hc_inject_kernel(Qwen4WeightFormat format) noexcept;

// 4. hc_branch_rmsnorm: one warp per (t, c) row over H dims.
using Qwen4HcBranchRmsNormKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*X [T, C*H]*/, compute::Buffer<float> /*w [C*H]*/,
    compute::Buffer<float> /*norm_out [T, C*H]*/, uint32_t /*tokens*/, uint32_t /*streams*/,
    uint32_t /*hidden*/, float /*eps*/, uint32_t /*one_plus_w*/
)>;
[[nodiscard]] Qwen4HcBranchRmsNormKernel make_qwen4_hc_branch_rmsnorm_kernel() noexcept;

// 5a. hc_silu_scale: r[t, b] = SiLU(down_out[t, b] / C). One thread per (t, b).
using Qwen4HcSiluScaleKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*down_out [T, B]*/, compute::Buffer<float> /*r_out [T, B]*/,
    uint32_t /*tokens*/, uint32_t /*bottleneck*/, float /*inv_c*/
)>;
[[nodiscard]] Qwen4HcSiluScaleKernel make_qwen4_hc_silu_scale_kernel() noexcept;

// 5b. hc_gate_mix_avg: block_in[t, d] = (1/C) * sum_c sigmoid(up_out[t, c*H+d])
//     * norm_X[t, c*H+d]. One thread per (t, d).
using Qwen4HcGateMixAvgKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*norm_X [T, C*H]*/, compute::Buffer<float> /*up_out [T, C*H]*/,
    compute::Buffer<float> /*block_in [T, H]*/, uint32_t /*tokens*/, uint32_t /*streams*/,
    uint32_t /*hidden*/
)>;
[[nodiscard]] Qwen4HcGateMixAvgKernel make_qwen4_hc_gate_mix_avg_kernel() noexcept;

// 5c. hc_scale_sigmoid2: inj[t, c] = 2 * sigmoid(inject_out[t, c] / C).
using Qwen4HcScaleSigmoid2Kernel = compute::Kernel2D<void(
    compute::Buffer<float> /*inject_out [T, C]*/, compute::Buffer<float> /*inj [T, C]*/,
    uint32_t /*tokens*/, uint32_t /*streams*/, float /*inv_c*/
)>;
[[nodiscard]] Qwen4HcScaleSigmoid2Kernel make_qwen4_hc_scale_sigmoid2_kernel() noexcept;

// 5d. hc_post_inject: X[t, c*H+d] += inj[t, c] * y[t, d]. One thread per (t, d),
//     looping the C streams (in-place on the un-normalized residual X).
using Qwen4HcPostInjectKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*X_inout [T, C*H]*/, compute::Buffer<float> /*y [T, H]*/,
    compute::Buffer<float> /*inj [T, C]*/, uint32_t /*tokens*/, uint32_t /*streams*/,
    uint32_t /*hidden*/
)>;
[[nodiscard]] Qwen4HcPostInjectKernel make_qwen4_hc_post_inject_kernel() noexcept;

// 5g. PR-5A hyper-connection pre-mix fusion. All three kernels consume the
//     SAME packed weight ABI (format captured at compile time in DSL, runtime
//     uniform in NVRTC) and preserve the packed_gemv per-column dot-product
//     order (32-lane strided word walk + warp_active_sum).
//
//     hc_down_silu: r[t, b] = SiLU((W_down * norm_X)[t, b] / C); one warp per
//     (t, b) over K = C*H. With hc_branch_rmsnorm before it and
//     hc_up_mix_inject after it this is the three-launch baseline.
using Qwen4HcDownSiluKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*norm_X [T, C*H]*/, compute::Buffer<uint32_t> /*w_down [B, C*H]*/,
    compute::Buffer<float> /*scales_down*/, compute::Buffer<float> /*r_out [T, B]*/,
    uint32_t /*tokens*/, uint32_t /*streams*/, uint32_t /*hidden*/,
    uint32_t /*bottleneck*/, uint32_t /*scale_group*/
)>;
[[nodiscard]] Qwen4HcDownSiluKernel
make_qwen4_hc_down_silu_kernel(Qwen4WeightFormat format) noexcept;

//     hc_up_mix_inject: work item (t, d) computes the C up-projection dots of
//     row d in fixed c = 0..C-1 order, applies sigmoid, multiplies normalized X
//     and writes block_in[t, d] = sum_c / C. Independent work item (t, c)
//     computes the inject projection dot over C*H and writes
//     inj_out[t, c] = 2 * sigmoid(dot / C) in the SAME launch. When
//     has_inject == 0, w_inject/s_inject/inj_out are never read/written (dummy
//     views) and only the T*H up/mix warps are launched. K values (B for up,
//     C*H for inject) must be pack-aligned (host validated).
using Qwen4HcUpMixInjectKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*r [T, B]*/, compute::Buffer<float> /*norm_X [T, C*H]*/,
    compute::Buffer<uint32_t> /*w_up [C*H, B]*/, compute::Buffer<float> /*scales_up*/,
    compute::Buffer<uint32_t> /*w_inject [C, C*H]*/, compute::Buffer<float> /*scales_inject*/,
    compute::Buffer<float> /*block_in [T, H]*/, compute::Buffer<float> /*inj_out [T, C]*/,
    uint32_t /*tokens*/, uint32_t /*streams*/, uint32_t /*hidden*/,
    uint32_t /*bottleneck*/, uint32_t /*scale_group*/, uint32_t /*has_inject*/
)>;
[[nodiscard]] Qwen4HcUpMixInjectKernel
make_qwen4_hc_up_mix_inject_kernel(Qwen4WeightFormat format) noexcept;

//     hc_norm_down_silu: two-launch candidate. One CTA per (t, b_tile) of 4
//     columns computes the C RMSNorm scales independently (one warp per stream
//     c in shared memory, same lane-strided reduction as hc_branch_rmsnorm),
//     then each warp computes one down dot over the on-the-fly normalized X
//     and applies SiLU before writing r. A designated DISJOINT CTA set
//     (sub == 0) writes norm_X_out for the up/mix/inject launch; down CTAs
//     never write norm_X_out, so there is no race and no cross-CTA barrier.
using Qwen4HcNormDownSiluKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*X [T, C*H]*/, compute::Buffer<float> /*w_norm [C*H]*/,
    compute::Buffer<float> /*norm_X_out [T, C*H]*/, compute::Buffer<uint32_t> /*w_down [B, C*H]*/,
    compute::Buffer<float> /*scales_down*/, compute::Buffer<float> /*r_out [T, B]*/,
    uint32_t /*tokens*/, uint32_t /*streams*/, uint32_t /*hidden*/,
    uint32_t /*bottleneck*/, uint32_t /*scale_group*/, float /*eps*/, uint32_t /*one_plus_w*/
)>;
[[nodiscard]] Qwen4HcNormDownSiluKernel
make_qwen4_hc_norm_down_silu_kernel(Qwen4WeightFormat format) noexcept;
// 5e. mtp_fc_combine: the NextN/MTP FC input combine. nextn.eh_proj is
// [e_norm(H) ; h_norm_stream(H)] -> H for EACH hyper-connection stream, so
//   fc_embedding(e_norm) is applied once and added to every stream, while
//   fc_hidden(h_norm_stream) is applied per stream
// (llama.cpp src/models/qwen4exp.cpp:634-641). One thread per (c, d).
using Qwen4MtpFcCombineKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*h_proj [T, C*H]*/, compute::Buffer<float> /*e_proj [T, H]*/,
    compute::Buffer<float> /*out [T, C*H]*/, uint32_t /*tokens*/, uint32_t /*streams*/,
    uint32_t /*hidden*/
)>;
[[nodiscard]] Qwen4MtpFcCombineKernel make_qwen4_mtp_fc_combine_kernel() noexcept;
// 5f. mtp_hidden_rmsnorm_flat: ONE RMS over the whole C*H hidden row (not
// per stream) with the [C*H] gamma, one warp per token. This is the
// nextn.hnorm reading of the golden qwen4exp reference -- what production
// uses; the per-stream variant is hc_branch_rmsnorm. See qwen4_mtp.h.
using Qwen4MtpFlatRmsNormKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*X [T, C*H]*/, compute::Buffer<float> /*w [C*H]*/,
    compute::Buffer<float> /*out [T, C*H]*/, uint32_t /*tokens*/, uint32_t /*width*/,
    float /*eps*/, uint32_t /*one_plus_w*/
)>;
[[nodiscard]] Qwen4MtpFlatRmsNormKernel make_qwen4_mtp_flat_rmsnorm_kernel() noexcept;

// 7. gdn_conv4_silu_l2norm: one warp per (t, qk_head) computes the conv4+SiLU
//    of the head's Q and K rows, the per-head L2 norms and the Q scale; one
//    warp per (t, v_head) computes the conv4+SiLU of the V row. Work items =
//    T * (qk_heads + v_heads); item < T*qk_heads is a QK item.
using Qwen4GdnConvSiluL2NormKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*qkv_in [T, QKV]*/, compute::Buffer<float> /*conv_w [QKV, K]*/,
    compute::Buffer<float> /*history_in [(K-1), QKV]*/, compute::Buffer<float> /*q_out [T, Q]*/,
    compute::Buffer<float> /*k_out [T, K]*/, compute::Buffer<float> /*v_out [T, V]*/,
    uint32_t /*tokens*/, uint32_t /*qk_heads*/, uint32_t /*v_heads*/, uint32_t /*head_dim*/,
    uint32_t /*kernel*/, float /*eps*/
)>;
[[nodiscard]] Qwen4GdnConvSiluL2NormKernel make_qwen4_gdn_conv4_silu_l2norm_kernel() noexcept;

// 7b. gdn_conv_ring_update: history_out[j] = raw sample at time T-(K-1)+j of
//     [history_in, qkv_in]. One thread per (j, channel).
using Qwen4GdnConvRingUpdateKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*qkv_in [T, QKV]*/, compute::Buffer<float> /*history_in [(K-1), QKV]*/,
    compute::Buffer<float> /*history_out [(K-1), QKV]*/, uint32_t /*tokens*/,
    uint32_t /*qkv_dim*/, uint32_t /*kernel*/
)>;
[[nodiscard]] Qwen4GdnConvRingUpdateKernel make_qwen4_gdn_conv_ring_update_kernel() noexcept;

// 8. gdn_gates: one thread per (t, h): beta = sigmoid(b), g = -exp(a_log) *
// softplus(a + dt_bias).
using Qwen4GdnGatesKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*a [T, Vh]*/, compute::Buffer<float> /*b [T, Vh]*/,
    compute::Buffer<float> /*a_log [Vh]*/, compute::Buffer<float> /*dt_bias [Vh]*/,
    compute::Buffer<float> /*beta_out [T, Vh]*/, compute::Buffer<float> /*g_out [T, Vh]*/,
    uint32_t /*tokens*/, uint32_t /*v_heads*/
)>;
[[nodiscard]] Qwen4GdnGatesKernel make_qwen4_gdn_gates_kernel() noexcept;

// 8b. gdn_conv_ring_gates_fused (PR-4A): conv4 + SiLU + L2 norm + Q scale +
//     V SiLU + per-(t, v_head) gates + the history-out update in ONE launch.
//     Work items 0 .. T*(qk_heads+v_heads)-1 are the existing QK/V warp items
//     (identical per-head math), followed by T*v_heads independent gate items
//     (lane 0 of a warp each). When in_place_history != 0 (T == 1 decode) the
//     history update is written IN-PLACE to history_out == history_in: each
//     warp owns its disjoint channel slice and finishes every tap read for a
//     channel before writing the shifted history for that same channel (the
//     ascending j loop reads history_in[j+1] before it is overwritten, the
//     same order as the legacy ring update). When in_place_history == 0
//     (T > 1 prefill/chunk) history_out MUST NOT alias history_in: every token
//     item reads the same initial history.
using Qwen4GdnConvRingGatesFusedKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*qkv_in [T, QKV]*/, compute::Buffer<float> /*conv_w [QKV, K]*/,
    compute::Buffer<float> /*a [T, Vh]*/, compute::Buffer<float> /*b [T, Vh]*/,
    compute::Buffer<float> /*a_log [Vh]*/, compute::Buffer<float> /*dt_bias [Vh]*/,
    compute::Buffer<float> /*history_in [(K-1), QKV]*/,
    compute::Buffer<float> /*history_out [(K-1), QKV]*/,
    compute::Buffer<float> /*q_out [T, Q]*/, compute::Buffer<float> /*k_out [T, K]*/,
    compute::Buffer<float> /*v_out [T, V]*/, compute::Buffer<float> /*beta_out [T, Vh]*/,
    compute::Buffer<float> /*g_out [T, Vh]*/, uint32_t /*tokens*/, uint32_t /*qk_heads*/,
    uint32_t /*v_heads*/, uint32_t /*head_dim*/, uint32_t /*kernel*/, float /*eps*/,
    uint32_t /*in_place_history*/
)>;
[[nodiscard]] Qwen4GdnConvRingGatesFusedKernel make_qwen4_gdn_conv_ring_gates_fused_kernel() noexcept;

// 9. gdn_recurrent: one 128-thread block per V head; FP32 state update; Qwen4
//    consecutive V-head pairing (qk_h = v_h / (v_heads / qk_heads)).
using Qwen4GdnRecurrentKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q [T, QKh*D]*/, compute::Buffer<float> /*k [T, QKh*D]*/,
    compute::Buffer<float> /*v [T, Vh*D]*/, compute::Buffer<float> /*beta [T, Vh]*/,
    compute::Buffer<float> /*g [T, Vh]*/, compute::Buffer<float> /*state [Vh, D, D]*/,
    compute::Buffer<float> /*out [T, Vh*D]*/, uint32_t /*tokens*/, uint32_t /*qk_heads*/,
    uint32_t /*v_heads*/, uint32_t /*head_dim*/
)>;
[[nodiscard]] Qwen4GdnRecurrentKernel make_qwen4_gdn_recurrent_kernel() noexcept;

// 10. gdn_chunk64_wy_ut: one 128-thread block per V head; the WY/UT algebraic
//     chunk-64 recurrence. w_scratch / v_new_scratch are [T, Vh*D] workspaces.
using Qwen4GdnChunk64Kernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q [T, QKh*D]*/, compute::Buffer<float> /*k [T, QKh*D]*/,
    compute::Buffer<float> /*v [T, Vh*D]*/, compute::Buffer<float> /*beta [T, Vh]*/,
    compute::Buffer<float> /*g [T, Vh]*/, compute::Buffer<float> /*state [Vh, D, D]*/,
    compute::Buffer<float> /*w_scratch [T, Vh*D]*/, compute::Buffer<float> /*v_new_scratch [T, Vh*D]*/,
    compute::Buffer<float> /*out [T, Vh*D]*/, uint32_t /*tokens*/, uint32_t /*qk_heads*/,
    uint32_t /*v_heads*/, uint32_t /*head_dim*/
)>;
[[nodiscard]] Qwen4GdnChunk64Kernel make_qwen4_gdn_chunk64_wy_ut_kernel() noexcept;

// 11. gdn_sigmoid_gated_rmsnorm: one warp per (t, vh): direct scale w[D],
//     sigmoid(z) gate.
using Qwen4GdnSigmoidGatedRmsNormKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [T, Vh*D]*/, compute::Buffer<float> /*z [T, Vh*D]*/,
    compute::Buffer<float> /*w [D]*/, compute::Buffer<float> /*out [T, Vh*D]*/,
    uint32_t /*tokens*/, uint32_t /*v_heads*/, uint32_t /*head_dim*/, float /*eps*/
)>;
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
    uint32_t /*one_plus_w*/
)>;
[[nodiscard]] Qwen4QsaPrepareKernel make_qwen4_qsa_prepare_qkv_idx_kernel() noexcept;

// 13. qsa_kv_append (f32 position_major + bf16 blocked64): one thread per
//     (token, kv_head, word). kv_dtype: 0 = f32, 1 = bf16 (blocked64).
using Qwen4QsaKvAppendKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*k_in [T, KVh*D]*/, compute::Buffer<float> /*v_in [T, KVh*D]*/,
    compute::Buffer<float> /*k_cache*/, compute::Buffer<float> /*v_cache*/,
    uint32_t /*tokens*/, uint32_t /*kv_heads*/, uint32_t /*head_dim*/, uint32_t /*pos0*/,
    uint32_t /*capacity*/, uint32_t /*kv_dtype*/
)>;
[[nodiscard]] Qwen4QsaKvAppendKernel make_qwen4_qsa_kv_append_kernel() noexcept;

// 13b. qsa_kv_append_fp8 (fp8_e4m3 blocked64, online per-(kv_head, 64-block)
//     scales): one 128-thread CTA per (touched 64-position block, kv_head).
using Qwen4QsaKvAppendFp8Kernel = compute::Kernel2D<void(
    compute::Buffer<float> /*k_in [T, KVh*D]*/, compute::Buffer<float> /*v_in [T, KVh*D]*/,
    compute::Buffer<float> /*k_cache*/, compute::Buffer<float> /*v_cache*/,
    compute::Buffer<float> /*k_scale*/, compute::Buffer<float> /*v_scale*/,
    uint32_t /*tokens*/, uint32_t /*kv_heads*/, uint32_t /*head_dim*/, uint32_t /*pos0*/,
    uint32_t /*capacity*/
)>;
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
    float /*rope_theta*/, float /*eps*/, uint32_t /*one_plus_w*/
)>;
[[nodiscard]] Qwen4QsaIdxCompressKernel make_qwen4_qsa_idx_compress_kernel() noexcept;

// 14b. qsa_idx_tail_update: ONE warp rewrites raw_k_tail with the leftover
//     0..block_size-1 raw keys of the concatenated stream (provably race-free:
//     see the .cpp). Runs AFTER qsa_idx_compress_groups.
using Qwen4QsaIdxTailUpdateKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*idx_raw_k [T, idx_D]*/, compute::Buffer<float> /*raw_k_tail_inout [(bs-1), idx_D]*/,
    uint32_t /*tokens*/, uint32_t /*tail_len_in*/, uint32_t /*block_size*/,
    uint32_t /*idx_head_dim*/
)>;
[[nodiscard]] Qwen4QsaIdxTailUpdateKernel make_qwen4_qsa_idx_tail_update_kernel() noexcept;

// 15a. qsa_idx_score_blocks: one warp per (t, b): score[t, b] =
//     sum_h ReLU(dot(idx_q[t, h], compressed_k[b])) / sqrt(idx_D), for
//     b < num_complete(t) = (pos0 + t) / block_size.
using Qwen4QsaIdxScoreKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*idx_q [T, idx_qh*idx_D]*/,
    compute::Buffer<float> /*compressed_k [num_blocks, idx_D]*/,
    compute::Buffer<float> /*scores [T, score_stride]*/, uint32_t /*tokens*/,
    uint32_t /*pos0*/, uint32_t /*block_size*/, uint32_t /*idx_q_heads*/,
    uint32_t /*idx_head_dim*/, uint32_t /*score_stride*/, uint32_t /*blocks_per_query*/
)>;
[[nodiscard]] Qwen4QsaIdxScoreKernel make_qwen4_qsa_idx_score_blocks_kernel() noexcept;

// 12b. PR-5B qsa_prepare_append (f32/bf16 cache): one warp per (t, slot);
//      slots = q_heads (q+gate) + kv_heads (K norm+RoPE -> K cache, V copy ->
//      V cache) + idx_q_heads (idx_q) + 1 (raw idx k, un-normalized/un-rotated).
//      Fuses qsa_prepare_qkv_idx with the element-wise K/V cache append.
using Qwen4QsaPrepareAppendKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q_gate [T, 2*Qh*D]*/, compute::Buffer<float> /*k_in [T, KVh*D]*/,
    compute::Buffer<float> /*v_in [T, KVh*D]*/,
    compute::Buffer<float> /*idx_qk [T, (idx_qh+1)*idx_D]*/, compute::Buffer<float> /*q_norm_w [D]*/,
    compute::Buffer<float> /*k_norm_w [D]*/, compute::Buffer<float> /*idx_q_norm_w [idx_D]*/,
    compute::Buffer<float> /*q_out [T, Qh*D]*/, compute::Buffer<float> /*gate_out [T, Qh*D]*/,
    compute::Buffer<float> /*idx_q_out [T, idx_qh*idx_D]*/,
    compute::Buffer<float> /*idx_raw_k_out [T, idx_D]*/,
    compute::Buffer<float> /*k_cache*/, compute::Buffer<float> /*v_cache*/,
    uint32_t /*tokens*/, uint32_t /*pos0*/, uint32_t /*q_heads*/, uint32_t /*kv_heads*/,
    uint32_t /*head_dim*/, uint32_t /*idx_q_heads*/, uint32_t /*idx_head_dim*/,
    uint32_t /*rope_dims*/, float /*rope_theta*/, float /*eps*/, uint32_t /*one_plus_w*/,
    uint32_t /*capacity*/, uint32_t /*kv_dtype*/
)>;
[[nodiscard]] Qwen4QsaPrepareAppendKernel make_qwen4_qsa_prepare_append_kernel() noexcept;

// 12c. PR-5B qsa_prepare_append_fp8 (fp8_e4m3 blocked64 cache): one 128-thread
//      CTA per (touched 64-position block, kv_head) performs the online K/V
//      append (K normalized+RoPE'd on the fly, block maxima + growing block
//      scales, prefix rewrite); a DISJOINT CTA range prepares q/gate/idx_q/
//      raw idx_k (one warp per (t, slot), slots = q_heads + idx_q_heads + 1).
using Qwen4QsaPrepareAppendFp8Kernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q_gate [T, 2*Qh*D]*/, compute::Buffer<float> /*k_in [T, KVh*D]*/,
    compute::Buffer<float> /*v_in [T, KVh*D]*/,
    compute::Buffer<float> /*idx_qk [T, (idx_qh+1)*idx_D]*/, compute::Buffer<float> /*q_norm_w [D]*/,
    compute::Buffer<float> /*k_norm_w [D]*/, compute::Buffer<float> /*idx_q_norm_w [idx_D]*/,
    compute::Buffer<float> /*q_out [T, Qh*D]*/, compute::Buffer<float> /*gate_out [T, Qh*D]*/,
    compute::Buffer<float> /*idx_q_out [T, idx_qh*idx_D]*/,
    compute::Buffer<float> /*idx_raw_k_out [T, idx_D]*/,
    compute::Buffer<float> /*k_cache*/, compute::Buffer<float> /*v_cache*/,
    compute::Buffer<float> /*k_scale*/, compute::Buffer<float> /*v_scale*/,
    uint32_t /*tokens*/, uint32_t /*pos0*/, uint32_t /*q_heads*/, uint32_t /*kv_heads*/,
    uint32_t /*head_dim*/, uint32_t /*idx_q_heads*/, uint32_t /*idx_head_dim*/,
    uint32_t /*rope_dims*/, float /*rope_theta*/, float /*eps*/, uint32_t /*one_plus_w*/,
    uint32_t /*capacity*/
)>;
[[nodiscard]] Qwen4QsaPrepareAppendFp8Kernel make_qwen4_qsa_prepare_append_fp8_kernel() noexcept;

// 15c. PR-5B qsa_idx_score_tail: the score kernel PLUS one extra warp that
//      rewrites raw_k_tail with the leftover 0..block_size-1 raw keys of the
//      concatenated stream. Ordered after the compress launch in the command
//      list, so the tail writes cannot race the compression reads.
using Qwen4QsaIdxScoreTailKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*idx_q [T, idx_qh*idx_D]*/,
    compute::Buffer<float> /*compressed_k [num_blocks, idx_D]*/,
    compute::Buffer<float> /*scores [T, score_stride]*/,
    compute::Buffer<float> /*idx_raw_k [T, idx_D]*/,
    compute::Buffer<float> /*raw_k_tail_inout [(bs-1), idx_D]*/, uint32_t /*tokens*/,
    uint32_t /*pos0*/, uint32_t /*block_size*/, uint32_t /*idx_q_heads*/,
    uint32_t /*idx_head_dim*/, uint32_t /*score_stride*/, uint32_t /*blocks_per_query*/,
    uint32_t /*tail_len_in*/
)>;
[[nodiscard]] Qwen4QsaIdxScoreTailKernel make_qwen4_qsa_idx_score_tail_kernel() noexcept;

// 16b. PR-5B split-selected-key sparse attention (long-context guard): the
//      selected-key loop is cut into fixed chunks of `chunk_keys`. The partial
//      kernel (one warp per (row, chunk)) produces (m, l, acc) partials; the
//      merge kernel (one warp per row) merges them deterministically in chunk
//      order and applies the sigmoid(gate) epilogue. No atomic softmax updates.
using Qwen4QsaSparseAttnSplitPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q [T, Qh*D]*/, compute::Buffer<float> /*k_cache*/,
    compute::Buffer<float> /*v_cache*/, compute::Buffer<float> /*k_scale (dummy unless fp8)*/,
    compute::Buffer<float> /*v_scale (dummy unless fp8)*/,
    compute::Buffer<int> /*selected_indices [T, row_stride]*/,
    compute::Buffer<float> /*partial_m [rows, chunks]*/,
    compute::Buffer<float> /*partial_l [rows, chunks]*/,
    compute::Buffer<float> /*partial_acc [rows, chunks, D]*/, uint32_t /*tokens*/,
    uint32_t /*q_heads*/, uint32_t /*kv_heads*/, uint32_t /*head_dim*/, uint32_t /*capacity*/,
    uint32_t /*kv_dtype*/, uint32_t /*max_selected*/, uint32_t /*row_stride*/,
    uint32_t /*chunk_keys*/, uint32_t /*chunks*/
)>;
[[nodiscard]] Qwen4QsaSparseAttnSplitPartialKernel
make_qwen4_qsa_sparse_attn_split_partial_kernel() noexcept;

using Qwen4QsaSparseAttnSplitMergeKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*partial_m [rows, chunks]*/,
    compute::Buffer<float> /*partial_l [rows, chunks]*/,
    compute::Buffer<float> /*partial_acc [rows, chunks, D]*/,
    compute::Buffer<float> /*gate [T, Qh*D]*/, compute::Buffer<float> /*out [T, Qh*D]*/,
    uint32_t /*tokens*/, uint32_t /*q_heads*/, uint32_t /*head_dim*/, uint32_t /*chunks*/
)>;
[[nodiscard]] Qwen4QsaSparseAttnSplitMergeKernel
make_qwen4_qsa_sparse_attn_split_merge_kernel() noexcept;

// 15b. qsa_idx_topk_select: one warp per query; deterministic top-K (lower
//     block index breaks ties) into shared, ascending emission, current-group
//     tail append, -1 padding, valid_count at slot max_selected. Shared: 512
//     uints (top_k_blocks <= 512) = 2 KiB.
using Qwen4QsaIdxTopkKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*scores [T, score_stride] (scratch, made -inf as selected)*/,
    compute::Buffer<int> /*selected_indices [T, row_stride]*/, uint32_t /*tokens*/,
    uint32_t /*pos0*/, uint32_t /*block_size*/, uint32_t /*top_k_blocks*/,
    uint32_t /*score_stride*/, uint32_t /*max_selected*/
)>;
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
    uint32_t /*row_stride*/
)>;
[[nodiscard]] Qwen4QsaSparseAttnKernel make_qwen4_qsa_sparse_attn_kernel() noexcept;

// ---------------------------------------------------------------------------
// PR-8 (CUDA graph support): device parameter mirror + graph-variant QSA ops.
// The mirror is a small Buffer<uint32_t> owned by the engine: word 0 is the
// logical position (kv_len). The dynamic QSA kernels read the position from the
// mirror instead of a baked scalar argument, so a captured CUDA graph replays
// at advancing positions. When graphs are disabled the legacy scalar operators
// are used and none of these kernels is launched.
// ---------------------------------------------------------------------------
// mirror[0] += advance (one thread).
using Qwen4MirrorAdvanceKernel = compute::Kernel2D<void(
    compute::Buffer<uint32_t> /*mirror*/, uint32_t /*advance*/
)>;
[[nodiscard]] Qwen4MirrorAdvanceKernel make_qwen4_mirror_advance_kernel() noexcept;

// 12b-dyn: qsa_prepare_append reading pos0 from mirror[0] (T tokens starting at
// pos; graph decode uses T == 1). Same body as qsa_prepare_append otherwise.
using Qwen4QsaPrepareAppendDynKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*q_gate*/, compute::Buffer<float> /*k_in*/,
    compute::Buffer<float> /*v_in*/, compute::Buffer<float> /*idx_qk*/,
    compute::Buffer<float> /*q_norm_w*/, compute::Buffer<float> /*k_norm_w*/,
    compute::Buffer<float> /*idx_q_norm_w*/, compute::Buffer<float> /*q_out*/,
    compute::Buffer<float> /*gate_out*/, compute::Buffer<float> /*idx_q_out*/,
    compute::Buffer<float> /*idx_raw_k_out*/, compute::Buffer<float> /*k_cache*/,
    compute::Buffer<float> /*v_cache*/, compute::Buffer<uint32_t> /*mirror*/,
    uint32_t /*tokens*/, uint32_t /*q_heads*/, uint32_t /*kv_heads*/,
    uint32_t /*head_dim*/, uint32_t /*idx_q_heads*/, uint32_t /*idx_head_dim*/,
    uint32_t /*rope_dims*/, float /*rope_theta*/, float /*eps*/,
    uint32_t /*one_plus_w*/, uint32_t /*capacity*/, uint32_t /*kv_dtype*/
)>;
[[nodiscard]] Qwen4QsaPrepareAppendDynKernel make_qwen4_qsa_prepare_append_dyn_kernel() noexcept;

// 14-dyn: qsa_idx_compress_groups reading tail_len / group_start from mirror[0].
using Qwen4QsaIdxCompressDynKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*idx_raw_k*/, compute::Buffer<float> /*raw_k_tail*/,
    compute::Buffer<float> /*idx_k_norm_w*/, compute::Buffer<float> /*compressed_k*/,
    compute::Buffer<uint32_t> /*mirror*/, uint32_t /*tokens*/, uint32_t /*block_size*/,
    uint32_t /*idx_head_dim*/, uint32_t /*rope_dims*/, float /*rope_theta*/,
    float /*eps*/, uint32_t /*one_plus_w*/
)>;
[[nodiscard]] Qwen4QsaIdxCompressDynKernel make_qwen4_qsa_idx_compress_dyn_kernel() noexcept;

// 15-dyn: qsa_idx_score_tail reading pos0 / tail_len from mirror[0].
using Qwen4QsaIdxScoreTailDynKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*idx_q*/, compute::Buffer<float> /*compressed_k*/,
    compute::Buffer<float> /*scores*/, compute::Buffer<float> /*idx_raw_k*/,
    compute::Buffer<float> /*raw_k_tail_inout*/, compute::Buffer<uint32_t> /*mirror*/,
    uint32_t /*tokens*/, uint32_t /*block_size*/, uint32_t /*idx_q_heads*/,
    uint32_t /*idx_head_dim*/, uint32_t /*score_stride*/, uint32_t /*blocks_per_query*/
)>;
[[nodiscard]] Qwen4QsaIdxScoreTailDynKernel make_qwen4_qsa_idx_score_tail_dyn_kernel() noexcept;

// 15b-dyn: qsa_idx_topk_select reading pos0 from mirror[0].
using Qwen4QsaIdxTopkDynKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*scores*/, compute::Buffer<int> /*selected_indices*/,
    compute::Buffer<uint32_t> /*mirror*/, uint32_t /*tokens*/, uint32_t /*block_size*/,
    uint32_t /*top_k_blocks*/, uint32_t /*score_stride*/, uint32_t /*max_selected*/
)>;
[[nodiscard]] Qwen4QsaIdxTopkDynKernel make_qwen4_qsa_idx_topk_select_dyn_kernel() noexcept;

// 17. moe_router_topk: one warp per query: FP32 softmax + deterministic top-K
//     + renormalize. E <= 1024 (32 scores per lane at E = 1024).
using Qwen4MoeRouterTopkKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*logits [T, E]*/, compute::Buffer<uint> /*indices [T, K]*/,
    compute::Buffer<float> /*weights [T, K]*/, uint32_t /*tokens*/, uint32_t /*experts*/,
    uint32_t /*top_k*/
)>;
[[nodiscard]] Qwen4MoeRouterTopkKernel make_qwen4_moe_router_topk_kernel() noexcept;

// 18. moe_gather_tokens: x_grouped[i, d] = x[token_perm[i], d]. One thread per
//     (i, d). 2D plan rows=assignments, cols=H.
using Qwen4MoeGatherTokensKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [T, H]*/, compute::Buffer<uint> /*token_perm [A]*/,
    compute::Buffer<float> /*x_grouped [A, H]*/, uint32_t /*assignments*/, uint32_t /*hidden*/,
    uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4MoeGatherTokensKernel make_qwen4_moe_gather_tokens_kernel() noexcept;

// 19. swiglu: out[m, i] = SiLU(gate_up[m, i]) * gate_up[m, I+i]. One thread per
//     (m, i). 2D plan rows=M, cols=I.
using Qwen4SwigluKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*gate_up [M, 2I]*/, compute::Buffer<float> /*out [M, I]*/,
    uint32_t /*rows*/, uint32_t /*intermediate*/, uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4SwigluKernel make_qwen4_swiglu_kernel() noexcept;

// 19b. swiglu_split: out[m, i] = SiLU(gate[m, i]) * up[m, i] over SEPARATE
//      gate / up tensors (the persistent shared-expert projections are stored
//      as two standalone matrices, never interleaved). One thread per (m, i).
using Qwen4SwigluSplitKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*gate [M, I]*/, compute::Buffer<float> /*up [M, I]*/,
    compute::Buffer<float> /*out [M, I]*/, uint32_t /*rows*/, uint32_t /*intermediate*/,
    uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4SwigluSplitKernel make_qwen4_swiglu_split_kernel() noexcept;

// 20. moe_scatter_to_slots: slot_outs[token_ids[i], slot_ids[i], d] =
//     y_grouped[i, d]. One thread per (i, d); zero FP atomics (the caller
//     guarantees (token, slot) uniqueness).
using Qwen4MoeScatterToSlotsKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*y_grouped [A, H]*/, compute::Buffer<uint> /*token_ids [A]*/,
    compute::Buffer<uint> /*slot_ids [A]*/, compute::Buffer<float> /*slot_outs [T, K, H]*/,
    uint32_t /*assignments*/, uint32_t /*hidden*/, uint32_t /*top_k*/,
    uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4MoeScatterToSlotsKernel make_qwen4_moe_scatter_to_slots_kernel() noexcept;

// 21. moe_reduce_add_shared: out[t, d] = sum_k w[t, k] * slot_outs[t, k, d] +
//     sigmoid(shared_gate_logit[t]) * shared_out[t, d]. One thread per (t, d).
using Qwen4MoeReduceAddSharedKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*slot_outs [T, K, H]*/, compute::Buffer<float> /*weights [T, K]*/,
    compute::Buffer<float> /*shared_out [T, H]*/, compute::Buffer<float> /*shared_gate_logit [T]*/,
    compute::Buffer<float> /*out [T, H]*/, uint32_t /*tokens*/, uint32_t /*top_k*/,
    uint32_t /*hidden*/, uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4MoeReduceAddSharedKernel make_qwen4_moe_reduce_add_shared_kernel() noexcept;

// 21b. moe_reduce_inject_fused (PR-4B): the same deterministic
//     shared+sorted-slot reduction as moe_reduce_add_shared, then the MoE HC
//     post-injection X[t, c*H+d] += inj[t, c] * acc in the SAME work item
//     (fixed c = 0..C-1 order). Writes the unmodified acc to out [T, H] too so
//     callers that inspect block_out still see it.
using Qwen4MoeReduceInjectFusedKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*slot_outs [T, K, H]*/, compute::Buffer<float> /*weights [T, K]*/,
    compute::Buffer<float> /*shared_out [T, H]*/, compute::Buffer<float> /*shared_gate_logit [T]*/,
    compute::Buffer<float> /*inj [T, C]*/, compute::Buffer<float> /*X_inout [T, C*H]*/,
    compute::Buffer<float> /*out [T, H]*/, uint32_t /*tokens*/, uint32_t /*top_k*/,
    uint32_t /*hidden*/, uint32_t /*streams*/, uint32_t /*padded_cols*/
)>;
[[nodiscard]] Qwen4MoeReduceInjectFusedKernel make_qwen4_moe_reduce_inject_fused_kernel() noexcept;

// 21c. moe_grouped_gate_up_swiglu (PR-6A): two-kernel grouped routed MoE,
//      kernel G1. One warp per (a = t*K + k, i in [0, I)): reads the expert id
//      e = router_indices[a], skips when e >= E, and when a wave filter is
//      active (wave_count > 0) skips unless e is one of the wave_ids. Reads X
//      directly from row t (no gather), resolves the expert blob through the
//      bindless directory at slot_base + e (Qwen4ExpertLayout word offsets add
//      the gate/up rows), computes the gate and up dots in the exact
//      packed_gemv 32-lane strided order, and writes
//      act[a, i] = SiLU(gate) * up [T*K, I].
using Qwen4MoeGroupedGateUpKernel = compute::Kernel2D<void(
    compute::BindlessArray /*dir (one slot per expert blob)*/,
    compute::Buffer<float> /*x [T, H]*/,
    compute::Buffer<uint> /*router_indices [T*K]*/,
    compute::Buffer<float> /*act [T*K, I]*/,
    compute::Buffer<uint> /*wave_ids [wave_count] (dummy when wave_count == 0)*/,
    uint32_t /*tokens*/, uint32_t /*top_k*/, uint32_t /*hidden*/,
    uint32_t /*intermediate*/, uint32_t /*experts*/,
    uint32_t /*slot_base*/, uint32_t /*group*/,
    uint32_t /*gate_up_word_offset*/, uint32_t /*scales_gate_up_word_offset*/,
    uint32_t /*gate_row_words*/, uint32_t /*gpr_hidden*/, uint32_t /*wave_count*/
)>;
[[nodiscard]] Qwen4MoeGroupedGateUpKernel
make_qwen4_moe_grouped_gate_up_swiglu_kernel(Qwen4WeightFormat format) noexcept;

// 21d. moe_grouped_down_slot (PR-6A): kernel G2. One warp per (a = t*K + k,
//      d in [0, H)): same router-id read and wave filter, computes
//      dot(act[a, :], W_down[e][d, :]) in packed_gemv order and writes the
//      UNWEIGHTED slot_outs[a, d] ([T, K, H]); the deterministic reduce applies
//      the router weight exactly once.
using Qwen4MoeGroupedDownKernel = compute::Kernel2D<void(
    compute::BindlessArray /*dir (one slot per expert blob)*/,
    compute::Buffer<float> /*act [T*K, I]*/,
    compute::Buffer<uint> /*router_indices [T*K]*/,
    compute::Buffer<float> /*slot_outs [T, K, H]*/,
    compute::Buffer<uint> /*wave_ids [wave_count] (dummy when wave_count == 0)*/,
    uint32_t /*tokens*/, uint32_t /*top_k*/, uint32_t /*hidden*/,
    uint32_t /*intermediate*/, uint32_t /*experts*/,
    uint32_t /*slot_base*/, uint32_t /*group*/,
    uint32_t /*down_word_offset*/, uint32_t /*scales_down_word_offset*/,
    uint32_t /*down_row_words*/, uint32_t /*gpr_inter*/, uint32_t /*wave_count*/
)>;
[[nodiscard]] Qwen4MoeGroupedDownKernel
make_qwen4_moe_grouped_down_slot_kernel(Qwen4WeightFormat format) noexcept;

// 21e. shared_gate_up_swiglu (PR-6B): the persistent shared expert's gate and
//      up projections + SwiGLU in ONE launch. One warp per (t, i in [0, Is)):
//      dot(x[t, :], W_gate[i, :]) and dot(x[t, :], W_up[i, :]) in packed_gemv
//      order; writes act[t, i] = SiLU(gate) * up.
using Qwen4SharedGateUpSwigluKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [T, H]*/,
    compute::Buffer<uint> /*w_gate [Is, H] packed*/,
    compute::Buffer<float> /*scales_gate (dummy for bf16)*/,
    compute::Buffer<uint> /*w_up [Is, H] packed*/,
    compute::Buffer<float> /*scales_up (dummy for bf16)*/,
    compute::Buffer<float> /*act [T, Is]*/,
    uint32_t /*tokens*/, uint32_t /*hidden*/, uint32_t /*intermediate*/,
    uint32_t /*group*/
)>;
[[nodiscard]] Qwen4SharedGateUpSwigluKernel
make_qwen4_shared_gate_up_swiglu_kernel(Qwen4WeightFormat format) noexcept;

// 21f. shared_down_and_gate (PR-6B): one launch with TWO independent work sets.
//      Set 1 (warps [0, T*H)): down projection shared_out[t, d] = dot(act[t, :],
//      W_down[d, :]). Set 2 (warps [T*H, T*H + T)): scalar shared gate logit
//      gate_logit[t] = dot(x[t, :], W_gate_w[0, :]). They share no intermediate
//      so both are safe in one launch.
using Qwen4SharedDownAndGateKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*act [T, Is]*/,
    compute::Buffer<uint> /*w_down [H, Is] packed*/,
    compute::Buffer<float> /*scales_down (dummy for bf16)*/,
    compute::Buffer<float> /*x [T, H]*/,
    compute::Buffer<uint> /*w_gate_w [1, H] packed*/,
    compute::Buffer<float> /*scales_gate_w (dummy for bf16)*/,
    compute::Buffer<float> /*shared_out [T, H]*/,
    compute::Buffer<float> /*gate_logit [T]*/,
    uint32_t /*tokens*/, uint32_t /*hidden*/, uint32_t /*intermediate*/,
    uint32_t /*m_tiles*/, uint32_t /*group*/
)>;
[[nodiscard]] Qwen4SharedDownAndGateKernel
make_qwen4_shared_down_and_gate_kernel(Qwen4WeightFormat format) noexcept;

// 22. argmax_f32: one 128-thread block per row; deterministic lowest-index
//     tie-break argmax over [M, vocab].
using Qwen4ArgmaxKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*logits [M, vocab]*/, compute::Buffer<uint> /*indices [M]*/,
    uint32_t /*rows*/, uint32_t /*vocab*/
)>;
[[nodiscard]] Qwen4ArgmaxKernel make_qwen4_argmax_f32_kernel() noexcept;

// 22b. argmax_checked_f32 (PR-3B Stage 1): checked deterministic argmax over
//      [M, vocab]. Each row writes indices[row] and flags[row] where flags[row]
//      is the number of NaN logits seen in the row (0 == no NaN). The scan
//      starts from -inf/invalid index so an all -inf row selects index 0; NaN
//      never wins the comparison and only sets the flag. Ties keep the lowest
//      index, infinities order normally.
using Qwen4ArgmaxCheckedKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*logits [M, vocab]*/, compute::Buffer<uint> /*indices [M]*/,
    compute::Buffer<uint> /*nan_flags [M]*/, uint32_t /*rows*/, uint32_t /*vocab*/
)>;
[[nodiscard]] Qwen4ArgmaxCheckedKernel make_qwen4_argmax_checked_f32_kernel() noexcept;

// 22c. lm_head_argmax_partial (PR-3B Stage 2): split-vocab fused LM-head +
//      argmax partial stage. One block per (row, tile) computes `tile_n` output
//      logits in the same dot-product order as packed_gemv and writes one
//      (best_value, best_index, nan_flag) candidate per tile. When `write_logits`
//      != 0 every logit is ALSO written to logits_out at [row, tile*TILE_N + j].
//      Candidates are reduced by lm_head_argmax_finish in tile order.
//      Candidate order: value desc, index asc; NaN never wins, nan_flag != 0
//      records a NaN in the tile.
using Qwen4LmHeadArgmaxPartialKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*x [M, K]*/, compute::Buffer<uint32_t> /*w packed [N, K]*/,
    compute::Buffer<float> /*scales*/, compute::Buffer<float> /*logits_out [M, N] (dummy when write_logits==0)*/,
    compute::Buffer<float> /*cand_values [M, tiles]*/, compute::Buffer<uint> /*cand_indices [M, tiles]*/,
    compute::Buffer<uint> /*cand_nan [M, tiles]*/, uint32_t /*M*/, uint32_t /*N*/, uint32_t /*K*/,
    uint32_t /*scale_group*/, uint32_t /*tile_n*/, uint32_t /*tiles*/, uint32_t /*write_logits*/
)>;
[[nodiscard]] Qwen4LmHeadArgmaxPartialKernel
make_qwen4_lm_head_argmax_partial_kernel(Qwen4WeightFormat format) noexcept;

// 22d. lm_head_argmax_finish: deterministic finish over the per-tile
//      candidates, one 32-thread warp per row; writes indices[row] and
//      nan_flags[row]. Uses the same (value desc, index asc) ordering with NaN
//      flags propagated independently of candidate order.
using Qwen4LmHeadArgmaxFinishKernel = compute::Kernel2D<void(
    compute::Buffer<float> /*cand_values [M, tiles]*/, compute::Buffer<uint> /*cand_indices [M, tiles]*/,
    compute::Buffer<uint> /*cand_nan [M, tiles]*/, compute::Buffer<uint> /*indices [M]*/,
    compute::Buffer<uint> /*nan_flags [M]*/, uint32_t /*M*/, uint32_t /*tiles*/
)>;
[[nodiscard]] Qwen4LmHeadArgmaxFinishKernel make_qwen4_lm_head_argmax_finish_kernel() noexcept;

// ---------------------------------------------------------------------------
// Qwen4DslOps: compiles every portable shader once on a Device for one
// Qwen4WeightFormat (+ w4 group) and records dispatches into a
// compute::CommandList. All dispatch methods are fail-closed (invalid_argument
// on shape/geometry misuse) and leave `cmd` untouched on failure.
// ---------------------------------------------------------------------------
class Qwen4DslOps
{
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
    [[nodiscard]] static Result<Ptr> create(compute::Device& device, const Config& config) noexcept;
    ~Qwen4DslOps() noexcept = default;
    Qwen4DslOps(const Qwen4DslOps &) = delete;
    Qwen4DslOps &operator=(const Qwen4DslOps &) = delete;

    [[nodiscard]] Qwen4WeightFormat weight_format() const noexcept { return _format; }
    // Scale group of the configured format (0 for bf16): fp8 64, q8_0 32, w4
    // the configured group.
    [[nodiscard]] uint32_t weight_group() const noexcept { return _group; }

    // ---- embedding / matmul ---------------------------------------------------
    [[nodiscard]] Status embed_replicate4(compute::CommandList& cmd, compute::BufferView<uint32_t> ids, compute::BufferView<uint32_t> table, compute::BufferView<float> scales, compute::BufferView<float> X_out, uint32_t T, uint32_t H, uint32_t C, uint32_t vocab) noexcept;
    // residual: empty view -> no residual add. M in [1, 8].
    [[nodiscard]] Status packed_gemv(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual = {}) noexcept;
    [[nodiscard]] Status packed_gemm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual = {}) noexcept;
    // PR-4B: explicit HC-inject projection epilogue (see the kernel comments
    // above). N must equal the hidden width H of X_inout [M, C*H] and
    // inj [M, C]; everything is validated BEFORE any command is appended.
    // write_block_out: also store the raw projection dot[M, N] to block_out.
    [[nodiscard]] Status packed_gemv_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept;
    [[nodiscard]] Status packed_gemm_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept;

    // ---- hyper-connections ------------------------------------------------------
    [[nodiscard]] Status hc_branch_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv) noexcept;
    // r = SiLU(down_out / C) over [T, B].
    [[nodiscard]] Status hc_silu_scale(compute::CommandList& cmd, compute::BufferView<float> down_out, compute::BufferView<float> r_out, uint32_t T, uint32_t B, uint32_t C) noexcept;
    // block_in[t, d] = (1/C) * sum_c sigmoid(up_out[t, c*H+d]) * norm_X[t, c*H+d].
    [[nodiscard]] Status hc_gate_mix_avg(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<float> up_out, compute::BufferView<float> block_in, uint32_t T, uint32_t C, uint32_t H) noexcept;
    // inj = 2 * sigmoid(inject_out / C) over [T, C].
    [[nodiscard]] Status hc_scale_sigmoid2(compute::CommandList& cmd, compute::BufferView<float> inject_out, compute::BufferView<float> inj_out, uint32_t T, uint32_t C) noexcept;
    // X[t, c*H+d] += inj[t, c] * y[t, d] (in-place residual).
    [[nodiscard]] Status hc_post_inject(compute::CommandList& cmd, compute::BufferView<float> X_inout, compute::BufferView<float> y, compute::BufferView<float> inj, uint32_t T, uint32_t C, uint32_t H) noexcept;
    // PR-5A fused pre-mix operators (see the kernel comments above).
    // hc_down_silu: r [T, B], norm_X [T, C*H], w_down [B, C*H] packed words.
    // K = C*H must be pack-aligned (q8_0 also K % 32 == 0, w4 K % group == 0).
    [[nodiscard]] Status hc_down_silu(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept;
    // hc_up_mix_inject: up/mix + (optional) inject in ONE launch. An empty
    // w_inject view means "no inject" (inj_out is then never written and may
    // also be empty). has_inject is derived from w_inject being non-empty;
    // scales views must be valid when the format is scaled.
    [[nodiscard]] Status hc_up_mix_inject(compute::CommandList& cmd, compute::BufferView<float> r, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_up, compute::BufferView<float> scales_up, compute::BufferView<uint32_t> w_inject, compute::BufferView<float> scales_inject, compute::BufferView<float> block_in, compute::BufferView<float> inj_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept;
    // hc_norm_down_silu: two-launch candidate fusing norm + down + SiLU; also
    // writes norm_X_out [T, C*H] from a disjoint CTA subset for the subsequent
    // hc_up_mix_inject launch (norm_X_out must not alias X).
    [[nodiscard]] Status hc_norm_down_silu(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w_norm, compute::BufferView<float> norm_X_out, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B, float eps, Qwen4NormConvention conv) noexcept;
    // ---- MTP FC input prep (Plan 04) ---------------------------------------------
    // out[t, c*H+d] = h_proj[t, c*H+d] + e_proj[t, d]: fc_hidden applied per
    // stream, fc_embedding applied once and broadcast over the streams.
    [[nodiscard]] Status mtp_fc_combine(compute::CommandList& cmd, compute::BufferView<float> h_proj, compute::BufferView<float> e_proj, compute::BufferView<float> out, uint32_t T, uint32_t C, uint32_t H) noexcept;
    // One RMSNorm over the whole C*H row with the [C*H] gamma (the golden
    // checkpoint's nextn.hnorm; per-stream uses hc_branch_rmsnorm).
    [[nodiscard]] Status mtp_hidden_rmsnorm_flat(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t width, float eps, Qwen4NormConvention conv) noexcept;

    // ---- PLE (Plan 02 kernels, reused) -----------------------------------------
    // Signed-sqrt rectified gate. w_k/w_q are [C*H] per-stream gammas (the real
    // qwen4exp checkpoint) or one shared [H] gamma (legacy canonical
    // manifest); the stride is derived from the weight length, and anything
    // else fails closed.
    [[nodiscard]] Status ple_kv_norm_gate(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> K, compute::BufferView<float> V, compute::BufferView<float> w_k, compute::BufferView<float> w_q, compute::BufferView<float> gv, uint32_t T, uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status ple_dilated_conv4_silu_add(
        compute::CommandList &cmd, compute::BufferView<float> gv,
        compute::BufferView<float> norm_conv_w, compute::BufferView<float> conv_w,
        compute::BufferView<float> history_in, compute::BufferView<float> X_inout,
        compute::BufferView<float> history_out, uint32_t T, uint32_t C, uint32_t H,
        uint32_t kernel, uint32_t dilation, float eps, Qwen4NormConvention conv
    ) noexcept;

    // ---- GDN ----------------------------------------------------------------------
    [[nodiscard]] Status gdn_conv4_silu_l2norm(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> conv_w, compute::BufferView<float> history_in, compute::BufferView<float> q_out, compute::BufferView<float> k_out, compute::BufferView<float> v_out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim, uint32_t kernel, float eps) noexcept;
    [[nodiscard]] Status gdn_conv_ring_update(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> history_in, compute::BufferView<float> history_out, uint32_t T, uint32_t qkv_dim, uint32_t kernel) noexcept;
    [[nodiscard]] Status gdn_gates(compute::CommandList& cmd, compute::BufferView<float> a, compute::BufferView<float> b, compute::BufferView<float> a_log, compute::BufferView<float> dt_bias, compute::BufferView<float> beta_out, compute::BufferView<float> g_out, uint32_t T, uint32_t v_heads) noexcept;
    // PR-4A: fused conv4+SiLU+L2 norm + V SiLU + gates + history-out update
    // (T == 1 in-place history; T > 1 writes history_out, which must not alias
    // history_in). One launch replaces the separate conv, ring-update copy,
    // and gates launches for T == 1, and folds the ring-update launch for T>1.
    [[nodiscard]] Status gdn_conv_ring_gates_fused(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> conv_w, compute::BufferView<float> a, compute::BufferView<float> b, compute::BufferView<float> a_log, compute::BufferView<float> dt_bias, compute::BufferView<float> history_in, compute::BufferView<float> history_out, compute::BufferView<float> q_out, compute::BufferView<float> k_out, compute::BufferView<float> v_out, compute::BufferView<float> beta_out, compute::BufferView<float> g_out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim, uint32_t kernel, float eps, bool in_place_history) noexcept;
    [[nodiscard]] Status gdn_recurrent(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g, compute::BufferView<float> state, compute::BufferView<float> out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim) noexcept;
    [[nodiscard]] Status gdn_chunk64_wy_ut(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g, compute::BufferView<float> state, compute::BufferView<float> w_scratch, compute::BufferView<float> v_new_scratch, compute::BufferView<float> out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim) noexcept;
    [[nodiscard]] Status gdn_sigmoid_gated_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<float> z, compute::BufferView<float> w, compute::BufferView<float> out, uint32_t T, uint32_t v_heads, uint32_t head_dim, float eps) noexcept;

    // ---- QSA ------------------------------------------------------------------------
    [[nodiscard]] Status qsa_prepare_qkv_idx(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> k_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, uint32_t T, uint32_t pos0, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    // Appends k_in/v_in [T, KVh*D] at [pos0, pos0+T) of the cache layer. The
    // cache dtype selects the realization (f32/bf16 elementwise, fp8 online
    // block scales). ensure_capacity(pos0 + T) must have committed residency.
    [[nodiscard]] Status qsa_kv_append(compute::CommandList& cmd, compute::BufferView<float> k_in, compute::BufferView<float> v_in, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T) noexcept;
    // Forms every complete group of the concatenated [tail, idx_raw_k] stream,
    // writes compressed_k at absolute block indices and rewrites the raw tail.
    // Records TWO ordered dispatches (compress, then tail update). The caller
    // commits the new bookkeeping with cache.advance(T) afterwards.
    [[nodiscard]] Status qsa_idx_compress_groups(compute::CommandList& cmd, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, uint32_t T, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    // scores_scratch: [T, blocks_per_query] FP32 workspace (made -inf as
    // blocks are selected). selected_indices: [T, row_stride] with
    // row_stride = top_k_blocks*block_size + block_size + 1.
    [[nodiscard]] Status qsa_idx_score_and_topk(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> compressed_k, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t row_stride) noexcept;
    // Sparse GQA attention over the selected indices of one cache layer.
    [[nodiscard]] Status qsa_sparse_attn(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> gate, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<int> selected_indices, compute::BufferView<float> out, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected, uint32_t row_stride) noexcept;
    // PR-5B: fused Q/K/index normalization + RoPE + K/V cache append in ONE
    // launch (all three KV cache layouts). The normalized+rotated K goes
    // straight into the KV cache (no k_out mirror). Requires head_dim <= 256,
    // head_dim % 32 == 0 and cache geometry == the passed head geometry; the
    // caller falls back to the legacy prepare + kv_append pair otherwise.
    // `qsa_layer` selects the cache layer; ensure_capacity(pos0 + T) must have
    // committed residency.
    [[nodiscard]] Status qsa_prepare_append(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> v_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    // PR-5B: fused indexer ingest: compress groups (if any), then the score
    // launch that also rewrites the raw tail (ordered AFTER the compression
    // reads), then top-k. `scores_scratch` is [T, blocks_per_query].
    [[nodiscard]] Status qsa_idx_ingest_select(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv, uint32_t row_stride) noexcept;
    // PR-8 graph variants (DSL only; Qwen4BackendOps rejects them on cuda_nvrtc
    // because a graph request is refused there): position read from mirror[0].
    // mirror is a Buffer<uint32_t> with at least 1 element. All shapes are
    // validated before any command is appended; pos_upper_bound must satisfy
    // pos_upper_bound + T <= cache.max_context() and is used only for the
    // launch grid / scratch row width upper bounds (kernels mask inactive work).
    [[nodiscard]] Status qsa_mirror_advance(compute::CommandList& cmd, compute::BufferView<uint32_t> mirror, uint32_t advance) noexcept;
    [[nodiscard]] Status qsa_prepare_append_dyn(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> v_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<uint32_t> mirror, uint32_t pos_upper_bound, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status qsa_idx_ingest_select_dyn(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, compute::BufferView<uint32_t> mirror, uint32_t pos_upper_bound, uint32_t T, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv, uint32_t row_stride, uint32_t score_row_stride) noexcept;

    // PR-5B: split-selected-key sparse attention (long-context guard). Fixed
    // chunks of `chunk_keys` selected keys produce partials in
    // partial_m/partial_l [T*Qh, chunks] and partial_acc [T*Qh, chunks, D];
    // the merge kernel combines them in chunk order and applies the gate.
    [[nodiscard]] Status qsa_sparse_attn_split(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> gate, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<int> selected_indices, compute::BufferView<float> partial_m, compute::BufferView<float> partial_l, compute::BufferView<float> partial_acc, compute::BufferView<float> out, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected, uint32_t row_stride, uint32_t chunk_keys) noexcept;

    // ---- MoE / sampling ---------------------------------------------------------------
    [[nodiscard]] Status moe_router_topk(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, compute::BufferView<float> weights, uint32_t T, uint32_t E, uint32_t top_k) noexcept;
    [[nodiscard]] Status moe_gather_tokens(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> token_perm, compute::BufferView<float> x_grouped, uint32_t assignments, uint32_t H) noexcept;
    [[nodiscard]] Status swiglu(compute::CommandList& cmd, compute::BufferView<float> gate_up, compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept;
    // out[m, i] = SiLU(gate[m, i]) * up[m, i] over separate gate/up tensors
    // (the persistent shared-expert projections; no [M, 2I] interleave needed).
    [[nodiscard]] Status swiglu_split(compute::CommandList& cmd, compute::BufferView<float> gate, compute::BufferView<float> up, compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept;
    [[nodiscard]] Status moe_scatter_to_slots(compute::CommandList& cmd, compute::BufferView<float> y_grouped, compute::BufferView<uint32_t> token_ids, compute::BufferView<uint32_t> slot_ids, compute::BufferView<float> slot_outs, uint32_t assignments, uint32_t H, uint32_t top_k) noexcept;
    [[nodiscard]] Status moe_reduce_add_shared(compute::CommandList& cmd, compute::BufferView<float> slot_outs, compute::BufferView<float> weights, compute::BufferView<float> shared_out, compute::BufferView<float> shared_gate_logit, compute::BufferView<float> out, uint32_t T, uint32_t K, uint32_t H) noexcept;
    // PR-4B: deterministic reduce + MoE HC post-injection in one launch.
    [[nodiscard]] Status moe_reduce_inject_fused(compute::CommandList& cmd, compute::BufferView<float> slot_outs, compute::BufferView<float> weights, compute::BufferView<float> shared_out, compute::BufferView<float> shared_gate_logit, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> out, uint32_t T, uint32_t K, uint32_t H, uint32_t C) noexcept;
    // PR-6A: two-kernel grouped routed MoE (Plan 01 section 10). The directory
    // bindless array carries one slot per expert blob in the layout's slot
    // order; slot_base is the layer's first slot (trunk_slots for MTP).
    // `wave_ids` is an EMPTY view for the R1 unfiltered call (every expert
    // resident) or a [wave_count] device buffer of the currently acquired
    // wave's unique expert IDs for the R2 filtered call. G1 computes the
    // gate/up + SwiGLU into act [T*K, I]; G2 computes the down projection and
    // writes unweighted slot_outs [T, K, H]. No global barrier, no atomics,
    // no host permutation, duplicates across tokens are reread correctly.
    // Validates every shape/geometry before appending: H % pack == 0, I % pack
    // == 0 (plus the format's group alignment), E <= UINT16_MAX-ish slot range
    // covered by the layout, wave_count <= 1024.
    [[nodiscard]] Status moe_grouped_gate_up_swiglu(compute::CommandList& cmd,
                                                    const compute::BindlessArray& directory,
                                                    compute::BufferView<float> x,
                                                    compute::BufferView<uint32_t> router_indices,
                                                    compute::BufferView<float> act,
                                                    compute::BufferView<uint32_t> wave_ids,
                                                    uint32_t T, uint32_t K, uint32_t H, uint32_t I,
                                                    uint32_t E, uint32_t slot_base,
                                                    uint32_t gate_up_word_offset,
                                                    uint32_t scales_gate_up_word_offset,
                                                    uint32_t down_word_offset,
                                                    uint32_t scales_down_word_offset,
                                                    uint32_t wave_count) noexcept;
    // G2 of the grouped pair (same directory / filter contract).
    [[nodiscard]] Status moe_grouped_down_slot(compute::CommandList& cmd,
                                               const compute::BindlessArray& directory,
                                               compute::BufferView<float> act,
                                               compute::BufferView<uint32_t> router_indices,
                                               compute::BufferView<float> slot_outs,
                                               compute::BufferView<uint32_t> wave_ids,
                                               uint32_t T, uint32_t K, uint32_t H, uint32_t I,
                                               uint32_t E, uint32_t slot_base,
                                               uint32_t gate_up_word_offset,
                                               uint32_t scales_gate_up_word_offset,
                                               uint32_t down_word_offset,
                                               uint32_t scales_down_word_offset,
                                               uint32_t wave_count) noexcept;
    // PR-6B: shared expert fusion (two launches per layer).
    [[nodiscard]] Status shared_gate_up_swiglu(compute::CommandList& cmd,
                                               compute::BufferView<float> x,
                                               compute::BufferView<uint32_t> w_gate,
                                               compute::BufferView<float> scales_gate,
                                               compute::BufferView<uint32_t> w_up,
                                               compute::BufferView<float> scales_up,
                                               compute::BufferView<float> act,
                                               uint32_t T, uint32_t H, uint32_t Is) noexcept;
    [[nodiscard]] Status shared_down_and_gate(compute::CommandList& cmd,
                                              compute::BufferView<float> act,
                                              compute::BufferView<uint32_t> w_down,
                                              compute::BufferView<float> scales_down,
                                              compute::BufferView<float> x,
                                              compute::BufferView<uint32_t> w_gate_w,
                                              compute::BufferView<float> scales_gate_w,
                                              compute::BufferView<float> shared_out,
                                              compute::BufferView<float> gate_logit,
                                              uint32_t T, uint32_t H, uint32_t Is) noexcept;
    [[nodiscard]] Status argmax_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, uint32_t M, uint32_t vocab) noexcept;
    // PR-3B Stage 1: checked argmax. Writes indices[M] and nan_flags[M] (0 ==
    // row has no NaN; nonzero == NaN present -> caller must fail closed).
    [[nodiscard]] Status argmax_checked_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t vocab) noexcept;
    // PR-3B Stage 2: split-vocab fused LM-head + argmax. One partial kernel
    // (same dot-product order as packed_gemv) + one finish kernel. When
    // `write_logits` is true the full [M, N] logits are written to logits_out
    // exactly as packed_gemv; when false logits_out may be an empty view and
    // only candidates + the final 8-byte (id, flag) are produced.
    [[nodiscard]] Status lm_head_argmax_fused(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> logits_out, compute::BufferView<float> cand_values, compute::BufferView<uint32_t> cand_indices, compute::BufferView<uint32_t> cand_nan, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t N, uint32_t K, uint32_t tile_n, bool write_logits) noexcept;

private:
    Qwen4DslOps() noexcept = default;

    Qwen4WeightFormat _format{Qwen4WeightFormat::bf16};
    uint32_t _group{0};
    // 1-element dummy float buffer bound for absent optional views (residual).
    compute::Buffer<float> _dummy{};
    // 1-element dummy uint32 buffer bound for an absent grouped-MoE wave filter.
    compute::Buffer<uint32_t> _dummy_u32{};

    // Shader members (compiled once in create()).
    using EmbedShader        = compute::Shader2D<compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using GemvShader         = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using GemvVecShader      = compute::Shader2D<compute::Buffer<float4>, compute::Buffer<uint4>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
using GemmShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
      using GemvHcInjectShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
      using GemmHcInjectShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using HcNormShader       = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, float, uint32_t>;
    using HcSiluShader       = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float>;
    using HcMixShader        = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using HcSig2Shader       = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float>;
    using HcInjectShader     = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using HcDownSiluShader   = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using HcUpMixInjectShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using HcNormDownSiluShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t>;
    using PleGateShader      = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t>;
    using PleConvShader      = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t>;
    using GdnConvShader      = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float>;
    using GdnRingShader      = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using GdnGatesShader     = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t>;
    using GdnConvRingGatesFusedShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t>;
    using GdnRecurrentShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>;
    using GdnChunkShader     = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>;
    using GdnOutNormShader   = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, float>;
    using QsaPrepareShader = compute::Shader2D<
        compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
        compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
        compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
        compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t>;
    using QsaKvAppendShader    = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaKvAppendFp8Shader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaCompressShader    = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t>;
    using QsaTailShader        = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaScoreShader       = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaTopkShader        = compute::Shader2D<compute::Buffer<float>, compute::Buffer<int>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaAttnShader        = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaPrepareAppendShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t, uint32_t>;
    using QsaPrepareAppendFp8Shader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t>;
    using QsaScoreTailShader   = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaAttnSplitPartialShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<int>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaAttnSplitMergeShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>;
    using RouterTopkShader     = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using GatherShader         = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using SwigluShader         = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using SwigluSplitShader    = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using MtpFcCombineShader   = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>;
    using MtpFlatRmsNormShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float, uint32_t>;
    using ScatterShader        = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>;
    using ReduceSharedShader   = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>;
    using ReduceInjectFusedShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using MoeGroupedGateUpShader = compute::Shader2D<compute::BindlessArray, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using MoeGroupedDownShader = compute::Shader2D<compute::BindlessArray, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using SharedGateUpSwigluShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>;
    using SharedDownAndGateShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using ArgmaxShader         = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, uint32_t, uint32_t>;
    using ArgmaxCheckedShader  = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t, uint32_t>;
    using LmHeadArgmaxPartialShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using LmHeadArgmaxFinishShader  = compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t, uint32_t>;
    using MirrorAdvanceShader       = compute::Shader2D<compute::Buffer<uint32_t>, uint32_t>;
    using QsaPrepareAppendDynShader = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t, uint32_t, uint32_t>;
    using QsaCompressDynShader      = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t, uint32_t, float, float, uint32_t>;
    using QsaScoreTailDynShader     = compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
    using QsaTopkDynShader          = compute::Shader2D<compute::Buffer<float>, compute::Buffer<int>, compute::Buffer<uint32_t>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;

EmbedShader _embed{};
      GemvShader _gemv{};
      GemvShader _gemv_cached{};
      GemvVecShader _gemv_vec{};
      GemmShader _gemm{};
      GemvHcInjectShader _gemv_hc_inject{};
      GemmHcInjectShader _gemm_hc_inject{};
    HcNormShader _hc_norm{};
    HcSiluShader _hc_silu{};
    HcMixShader _hc_mix{};
    HcSig2Shader _hc_sig2{};
    HcInjectShader _hc_inject{};
    HcDownSiluShader _hc_down_silu{};
    HcUpMixInjectShader _hc_up_mix_inject{};
    HcNormDownSiluShader _hc_norm_down_silu{};
    MtpFcCombineShader   _mtp_fc_combine{};
    MtpFlatRmsNormShader _mtp_flat_norm{};
    PleGateShader _ple_gate{};
    PleConvShader _ple_conv{};
    GdnConvShader _gdn_conv{};
    GdnRingShader _gdn_ring{};
    GdnGatesShader _gdn_gates{};
    GdnConvRingGatesFusedShader _gdn_fused{};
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
    QsaPrepareAppendShader _qsa_prepare_append{};
    QsaPrepareAppendFp8Shader _qsa_prepare_append_fp8{};
    QsaScoreTailShader _qsa_score_tail{};
    QsaAttnSplitPartialShader _qsa_attn_split_partial{};
    QsaAttnSplitMergeShader _qsa_attn_split_merge{};
    RouterTopkShader _router_topk{};
    GatherShader _gather{};
    SwigluShader _swiglu{};
    SwigluSplitShader _swiglu_split{};
    ScatterShader _scatter{};
    ReduceSharedShader _reduce_shared{};
    ReduceInjectFusedShader _reduce_inject_fused{};
    MoeGroupedGateUpShader _moe_grouped_gate_up{};
    MoeGroupedDownShader _moe_grouped_down{};
    SharedGateUpSwigluShader _shared_gate_up_swiglu{};
    SharedDownAndGateShader _shared_down_and_gate{};
    ArgmaxShader _argmax{};
    ArgmaxCheckedShader _argmax_checked{};
    LmHeadArgmaxPartialShader _lm_head_argmax_partial{};
    LmHeadArgmaxFinishShader _lm_head_argmax_finish{};
    MirrorAdvanceShader _mirror_advance{};
    QsaPrepareAppendDynShader _qsa_prepare_append_dyn{};
    QsaCompressDynShader _qsa_compress_dyn{};
    QsaScoreTailDynShader _qsa_score_tail_dyn{};
    QsaTopkDynShader _qsa_topk_dyn{};
};

}// namespace luisa::qwen4
