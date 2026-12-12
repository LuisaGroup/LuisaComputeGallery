#pragma once
// Qwen3.5 training -- independent, device-free FP64/FP32 backward oracles.
//
// Every public entry point is instantiated for both double and float. Shapes
// use row-major contiguous storage. Unless a parameter explicitly says
// "accumulate", gradient outputs are overwritten. Parameter-gradient outputs
// with an accumulate flag are zero-initialized when that flag is false.
//
// This header deliberately depends only on the host Status contract and STL
// containers. It must remain independent of the runtime and DSL.

#include <cstdint>

#include "inference/common/host_core.h"

namespace luisa::qwen::train::ref {

using luisa::qwen::Result;
using luisa::qwen::Status;
using luisa::qwen::StatusCode;

// 1. Y[M,N] = X[M,K] * W[N,K]^T (+ R[M,N]).
template<typename T>
[[nodiscard]] Status ref_gemm_fwd(luisa::span<const T> x, luisa::span<const T> w,
                                  luisa::span<const T> residual, bool has_residual,
                                  uint32_t m, uint32_t n, uint32_t k,
                                  luisa::vector<T> &y);
// dW and (when present) dR are the mathematical parameter/residual gradients.
// Set accumulate_dw to add dW to its existing contents instead of clearing it.
template<typename T>
[[nodiscard]] Status ref_gemm_bwd(luisa::span<const T> x, luisa::span<const T> w,
                                  luisa::span<const T> dy, bool has_residual,
                                  uint32_t m, uint32_t n, uint32_t k, bool accumulate_dw,
                                  luisa::vector<T> &dx, luisa::vector<T> &dw,
                                  luisa::vector<T> &d_residual);

// 2. Direct-pre-added-weight RMSNorm. With a residual, sum = x + residual is
// normalized and returned in sum_out. d_sum_out is an optional additional
// upstream gradient on sum_out; it is added to both dx and d_residual after the
// normalization adjoint. This makes the residual test cover the full sum fork.
template<typename T>
[[nodiscard]] Status ref_rmsnorm_fwd(luisa::span<const T> x, luisa::span<const T> w,
                                     luisa::span<const T> residual, bool has_residual,
                                     uint32_t rows, uint32_t dim, T eps,
                                     luisa::vector<T> &y, luisa::vector<T> &sum_out);
template<typename T>
[[nodiscard]] Status ref_rmsnorm_bwd(luisa::span<const T> x, luisa::span<const T> w,
                                     luisa::span<const T> residual,
                                     luisa::span<const T> dy, luisa::span<const T> d_sum_out,
                                     bool has_residual, uint32_t rows, uint32_t dim, T eps,
                                     bool accumulate_dw, luisa::vector<T> &dx,
                                     luisa::vector<T> &d_residual, luisa::vector<T> &dw);

// 3. Partial NeoX RoPE on [0, rope_dim), pairs (p,p+rope_dim/2).
template<typename T>
[[nodiscard]] Status ref_rope_partial_fwd(luisa::span<const T> x,
                                          luisa::span<const int32_t> positions,
                                          uint32_t tokens, uint32_t heads, uint32_t head_dim,
                                          uint32_t rope_dim, T theta, luisa::vector<T> &out);
template<typename T>
[[nodiscard]] Status ref_rope_partial_bwd(luisa::span<const T> dy,
                                          luisa::span<const int32_t> positions,
                                          uint32_t tokens, uint32_t heads, uint32_t head_dim,
                                          uint32_t rope_dim, T theta, luisa::vector<T> &dx);

// 4. Q projection rows are [q_raw(head_dim) | gate(head_dim)] per Q head.
// K projection rows are k_raw(head_dim) per KV head. Q/K are independently
// RMS-normalized per head before the same partial NeoX transform as op 3.
template<typename T>
[[nodiscard]] Status ref_attn_prepare_fwd(luisa::span<const T> q_proj,
                                          luisa::span<const T> k_proj,
                                          luisa::span<const T> q_norm_w,
                                          luisa::span<const T> k_norm_w,
                                          luisa::span<const int32_t> positions,
                                          uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                                          uint32_t head_dim, uint32_t rope_dim, T theta, T eps,
                                          luisa::vector<T> &q, luisa::vector<T> &k,
                                          luisa::vector<T> &gate);
template<typename T>
[[nodiscard]] Status ref_attn_prepare_bwd(luisa::span<const T> q_proj,
                                          luisa::span<const T> k_proj,
                                          luisa::span<const T> q_norm_w,
                                          luisa::span<const T> k_norm_w,
                                          luisa::span<const int32_t> positions,
                                          luisa::span<const T> dq, luisa::span<const T> dk,
                                          luisa::span<const T> dgate,
                                          uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                                          uint32_t head_dim, uint32_t rope_dim, T theta, T eps,
                                          bool accumulate_norm_w,
                                          luisa::vector<T> &dq_proj, luisa::vector<T> &dk_proj,
                                          luisa::vector<T> &dq_norm_w, luisa::vector<T> &dk_norm_w);

// 5. Packed causal GQA attention with a sigmoid output gate. Empty doc_ids
// means one document. Otherwise doc_ids has T entries and only equal-document
// keys j<=i are visible. o_raw is pre-gate attention and lse is log(sum(exp(S)))
// over visible scores, including the QK scale.
template<typename T>
[[nodiscard]] Status ref_attn_gated_fwd(luisa::span<const T> q, luisa::span<const T> k,
                                        luisa::span<const T> v, luisa::span<const T> gate,
                                        luisa::span<const int32_t> doc_ids,
                                        uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                                        uint32_t head_dim, T scale,
                                        luisa::vector<T> &out, luisa::vector<T> &o_raw,
                                        luisa::vector<T> &lse);
template<typename T>
[[nodiscard]] Status ref_attn_gated_bwd(luisa::span<const T> q, luisa::span<const T> k,
                                        luisa::span<const T> v, luisa::span<const T> gate,
                                        luisa::span<const T> o_raw, luisa::span<const T> lse,
                                        luisa::span<const int32_t> doc_ids,
                                        luisa::span<const T> dout,
                                        uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                                        uint32_t head_dim, T scale,
                                        luisa::vector<T> &dq, luisa::vector<T> &dk,
                                        luisa::vector<T> &dv, luisa::vector<T> &dgate);

// 6. Depthwise causal conv, channel-major weight[c*K+j], then SiLU. u is the
// saved pre-activation. Invalid left-padding taps and cross-document taps are 0.
template<typename T>
[[nodiscard]] Status ref_gdn_conv1d_fwd(luisa::span<const T> src, luisa::span<const T> weight,
                                        luisa::span<const int32_t> doc_ids,
                                        uint32_t tokens, uint32_t channels, uint32_t kernel_size,
                                        luisa::vector<T> &out, luisa::vector<T> &u);
template<typename T>
[[nodiscard]] Status ref_gdn_conv1d_bwd(luisa::span<const T> src, luisa::span<const T> weight,
                                        luisa::span<const T> u,
                                        luisa::span<const int32_t> doc_ids,
                                        luisa::span<const T> dy,
                                        uint32_t tokens, uint32_t channels, uint32_t kernel_size,
                                        bool accumulate_dw, luisa::vector<T> &dsrc,
                                        luisa::vector<T> &dw);

// 7. a_log is the master parameter: ssm_a=-exp(a_log). beta=sigmoid(b),
// g=ssm_a*softplus(a+dt_bias), with the exact linear/sigmoid branch above the
// supplied softplus threshold.
template<typename T>
[[nodiscard]] Status ref_gdn_gates_fwd(luisa::span<const T> a, luisa::span<const T> b,
                                       luisa::span<const T> a_log, luisa::span<const T> dt_bias,
                                       uint32_t tokens, uint32_t heads, T softplus_threshold,
                                       luisa::vector<T> &beta, luisa::vector<T> &g);
template<typename T>
[[nodiscard]] Status ref_gdn_gates_bwd(luisa::span<const T> a, luisa::span<const T> b,
                                       luisa::span<const T> a_log, luisa::span<const T> dt_bias,
                                       luisa::span<const T> d_beta, luisa::span<const T> d_g,
                                       uint32_t tokens, uint32_t heads, T softplus_threshold,
                                       luisa::vector<T> &da, luisa::vector<T> &db,
                                       luisa::vector<T> &da_log, luisa::vector<T> &d_dt_bias);

// 8. conv_out rows are [Q(qk_heads*hd) | K(qk_heads*hd) | V(v_channels)].
// L2 epsilon is inside sqrt(sum(x^2)+eps), not divided by head_dim. d_v may be
// empty (zero V upstream) or have T*v_channels entries. d_conv_out receives the
// Q/K adjoints and the V pass-through in their original slices.
template<typename T>
[[nodiscard]] Status ref_gdn_qk_norm_fwd(luisa::span<const T> conv_out,
                                         uint32_t tokens, uint32_t qk_heads, uint32_t head_dim,
                                         uint32_t v_channels, T eps, T q_scale,
                                         luisa::vector<T> &q, luisa::vector<T> &k);
template<typename T>
[[nodiscard]] Status ref_gdn_qk_norm_bwd(luisa::span<const T> conv_out,
                                         luisa::span<const T> dq, luisa::span<const T> dk,
                                         luisa::span<const T> d_v,
                                         uint32_t tokens, uint32_t qk_heads, uint32_t head_dim,
                                         uint32_t v_channels, T eps, T q_scale,
                                         luisa::vector<T> &d_conv_out);

// 9. Delta-rule recurrence. State is [v_heads,hd,hd] with state[h,ki,vi].
// q/k use qkh=vh%qk_heads and v is contiguous [T,v_heads,hd]. At a document
// change, forward resets state to zero before the token and backward does not
// propagate dstate into the preceding document. final_state is the state after
// token T-1 (or initial_state for T=0).
template<typename T>
[[nodiscard]] Status ref_gdn_recurrent_fwd(luisa::span<const T> q, luisa::span<const T> k,
                                           luisa::span<const T> v, luisa::span<const T> beta,
                                           luisa::span<const T> g, luisa::span<const T> initial_state,
                                           luisa::span<const int32_t> doc_ids,
                                           uint32_t tokens, uint32_t v_heads, uint32_t qk_heads,
                                           uint32_t head_dim, luisa::vector<T> &out,
                                           luisa::vector<T> &final_state);
template<typename T>
[[nodiscard]] Status ref_gdn_recurrent_bwd(luisa::span<const T> q, luisa::span<const T> k,
                                           luisa::span<const T> v, luisa::span<const T> beta,
                                           luisa::span<const T> g, luisa::span<const T> initial_state,
                                           luisa::span<const int32_t> doc_ids,
                                           luisa::span<const T> dout,
                                           uint32_t tokens, uint32_t v_heads, uint32_t qk_heads,
                                           uint32_t head_dim, luisa::vector<T> &dq,
                                           luisa::vector<T> &dk, luisa::vector<T> &dv,
                                           luisa::vector<T> &dbeta, luisa::vector<T> &dg,
                                           luisa::vector<T> &d_initial_state);

// 10. Per-head RMSNorm BEFORE the SiLU(z) output gate.
template<typename T>
[[nodiscard]] Status ref_gdn_gated_norm_fwd(luisa::span<const T> o, luisa::span<const T> z,
                                            luisa::span<const T> norm_w,
                                            uint32_t tokens, uint32_t heads, uint32_t head_dim,
                                            T eps, luisa::vector<T> &out);
template<typename T>
[[nodiscard]] Status ref_gdn_gated_norm_bwd(luisa::span<const T> o, luisa::span<const T> z,
                                            luisa::span<const T> norm_w, luisa::span<const T> dy,
                                            uint32_t tokens, uint32_t heads, uint32_t head_dim,
                                            T eps, bool accumulate_dw,
                                            luisa::vector<T> &dout, luisa::vector<T> &dz,
                                            luisa::vector<T> &dnorm_w);

// 11. Split and fused [gate(F) | up(F)] SwiGLU variants.
template<typename T>
[[nodiscard]] Status ref_swiglu_fwd(luisa::span<const T> gate, luisa::span<const T> up,
                                    luisa::vector<T> &out);
template<typename T>
[[nodiscard]] Status ref_swiglu_bwd(luisa::span<const T> gate, luisa::span<const T> up,
                                    luisa::span<const T> dy, luisa::vector<T> &dgate,
                                    luisa::vector<T> &dup);
template<typename T>
[[nodiscard]] Status ref_swiglu_fused_fwd(luisa::span<const T> proj, uint32_t m, uint32_t f,
                                          luisa::vector<T> &out);
template<typename T>
[[nodiscard]] Status ref_swiglu_fused_bwd(luisa::span<const T> proj, luisa::span<const T> dy,
                                          uint32_t m, uint32_t f, luisa::vector<T> &dproj);

// 12. Stable fused CE plus its gradient. Ignored rows have exactly zero
// gradient. A valid target outside [0,V) and label_smoothing outside [0,1) are
// recoverable invalid arguments. N_valid==0 returns loss=0 and all-zero dlogits.
template<typename T>
[[nodiscard]] Status ref_cross_entropy_fwd_bwd(luisa::span<const T> logits,
                                               luisa::span<const int32_t> targets,
                                               uint32_t rows, uint32_t vocab,
                                               int32_t ignore_index, T label_smoothing,
                                               T &loss, luisa::vector<T> &dlogits);

// 13. Embedding gather and duplicate-accumulating table adjoint.
template<typename T>
[[nodiscard]] Status ref_embedding_fwd(luisa::span<const T> table,
                                       luisa::span<const int32_t> ids,
                                       uint32_t vocab, uint32_t hidden, luisa::vector<T> &out);
template<typename T>
[[nodiscard]] Status ref_embedding_bwd(luisa::span<const int32_t> ids,
                                       luisa::span<const T> dout,
                                       uint32_t vocab, uint32_t hidden,
                                       luisa::vector<T> &dtable);

// Global L2 norm over any number of gradient slices. The clipping rule is
// exactly max_norm/(global_norm+1e-6) only when enabled and norm>max_norm.
template<typename T>
[[nodiscard]] Status ref_grad_norm(luisa::span<const luisa::span<const T>> grads,
                                   T max_norm, T &global_norm, T &clip_scale) noexcept;

template<typename T>
struct RefAdamWConfig {
    T lr{static_cast<T>(1e-4)};
    T beta1{static_cast<T>(0.9)};
    T beta2{static_cast<T>(0.999)};
    T eps{static_cast<T>(1e-8)};
    T weight_decay{static_cast<T>(0.01)};
};
template<typename T>
struct RefSgdConfig {
    T lr{static_cast<T>(1e-3)};
    T momentum{0};
    T weight_decay{0};
    bool nesterov{false};
};

// step is one-based. grad is multiplied by clip_scale before any optimizer
// mathematics. AdamW weight decay is decoupled from the gradient/moments.
template<typename T>
[[nodiscard]] Status ref_adamw_step(luisa::span<T> weight, luisa::span<T> m1,
                                    luisa::span<T> m2, luisa::span<const T> grad,
                                    uint64_t step, const RefAdamWConfig<T> &cfg,
                                    T clip_scale = static_cast<T>(1));

// Blockwise 256-element signed-m1/unsigned-m2 8-bit AdamW. For each block:
//   m1_scale=max(abs(m1))/127, code=round(clamp(m1/scale,-127,127)) in int8;
//   m2_scale=max(m2)/255,      code=round(clamp(m2/scale,0,255)) in uint8.
// A zero block has scale=0 and code=0. Ragged tail blocks use their actual
// length. The newly updated, not-yet-quantized moments drive the current
// weight update; their quantized codes/scales are the stored state decoded at
// the start of the next step. This avoids a zero m2 code turning a finite
// current update into a division by epsilon alone.
inline constexpr uint32_t kAdamW8BitBlockElements = 256u;
template<typename T>
[[nodiscard]] Status ref_adamw_8bit_step(luisa::span<T> weight, luisa::span<int8_t> m1,
                                         luisa::span<uint8_t> m2,
                                         luisa::span<T> m1_scales, luisa::span<T> m2_scales,
                                         luisa::span<const T> grad, uint64_t step,
                                         const RefAdamWConfig<T> &cfg,
                                         T clip_scale = static_cast<T>(1));

// PyTorch SGD: coupled decay g+=wd*w; step-one momentum buffer is g (no
// dampening), later buf=momentum*buf+g; Nesterov update=g+momentum*buf.
template<typename T>
[[nodiscard]] Status ref_sgd_step(luisa::span<T> weight, luisa::span<T> momentum_buffer,
                                  luisa::span<const T> grad, uint64_t step,
                                  const RefSgdConfig<T> &cfg,
                                  T clip_scale = static_cast<T>(1));

}// namespace luisa::qwen::train::ref
