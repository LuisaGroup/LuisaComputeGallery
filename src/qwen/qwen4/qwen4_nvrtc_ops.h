#pragma once
// Qwen4-35B-A3B engine layer -- CUDA native NVRTC operators (Plan 03B).
// Namespace luisa::qwen4.
//
// Qwen4NvrtcOps is the CUDA-only twin of Qwen4DslOps: it compiles the
// hand-written CUDA C++ kernels of qwen4_nvrtc_kernels.h at engine-creation
// time through compute::NativeShaderExt (NativeShaderLanguage::CUDA_NVRTC,
// optimize = true, fast math = false) and records NativeShaderDispatchCommands
// into a compute::CommandList. It exposes the EXACT SAME operator methods and
// the exact same buffer ABI as Qwen4DslOps (no weight repacking between
// modes), plus the fused single-CTA MoE expert kernel.
//
// Fail-closed contract (Plan 03 section 1):
//  * create() returns StatusCode::unsupported on any non-CUDA backend and
//    when the device exposes no NativeShaderExt;
//  * create() fails closed (internal_error) when ANY of the NVRTC kernels
//    fails to compile, reflects an unexpected binding table, or fails to
//    load -- there is NEVER a silent per-kernel or mid-run fallback to DSL;
//  * every dispatch method validates its shapes fail-closed
//    (invalid_argument) and leaves the command list untouched on failure.
//
// All shaders are RAII compute::NativeShader members, destroyed before the
// Device. Library code never throws and never uses RTTI.

#include <cstdint>

#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/core/stl/memory.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "qwen4/qwen4_common.h"
#include "qwen4/qwen4_dsl_ops.h"
#include "qwen4/qwen4_qsa_cache.h"

namespace luisa::qwen4 {

class Qwen4NvrtcOps {
public:
    struct Deleter {
        void operator()(Qwen4NvrtcOps *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4NvrtcOps, Deleter>;

    // Compiles ALL NVRTC kernels (one NVRTC translation unit per kernel) and
    // records the total cold JIT cost. `config` is the same Config
    // Qwen4DslOps takes, so a mode switch never changes the weight ABI.
    // Fail closed: unsupported on non-CUDA backends / without NativeShaderExt;
    // invalid_argument for a bad w4 group; internal_error on any NVRTC or
    // reflection failure (with the failing kernel named in the detail).
    [[nodiscard]] static Result<Ptr> create(compute::Device &device,
                                            const Qwen4DslOps::Config &config) noexcept;
    ~Qwen4NvrtcOps() noexcept = default;
    Qwen4NvrtcOps(const Qwen4NvrtcOps &) = delete;
    Qwen4NvrtcOps &operator=(const Qwen4NvrtcOps &) = delete;

    [[nodiscard]] Qwen4WeightFormat weight_format() const noexcept { return _format; }
    // Scale group of the configured format (0 for bf16): fp8 64, q8_0 32, w4
    // the configured group.
    [[nodiscard]] uint32_t weight_group() const noexcept { return _group; }
    // Total cold NVRTC JIT cost of create() in milliseconds.
    [[nodiscard]] double nvrtc_jit_ms() const noexcept { return _jit_ms; }
    // Number of compiled native kernels.
    [[nodiscard]] uint32_t kernel_count() const noexcept { return _kernel_count; }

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
    // Dispatches the BF16 tensor-core kernel (mma.sync m16n8k16) when
    // M >= 16 && N >= 64 && K >= 32 && K % 32 == 0 (plus the per-format K
    // alignment), and the general tiled kernel for smaller/ragged shapes.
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
    [[nodiscard]] Status hc_silu_scale(compute::CommandList &cmd,
                                       compute::BufferView<float> down_out,
                                       compute::BufferView<float> r_out, uint32_t T, uint32_t B,
                                       uint32_t C) noexcept;
    [[nodiscard]] Status hc_gate_mix_avg(compute::CommandList &cmd,
                                         compute::BufferView<float> norm_X,
                                         compute::BufferView<float> up_out,
                                         compute::BufferView<float> block_in, uint32_t T,
                                         uint32_t C, uint32_t H) noexcept;
    [[nodiscard]] Status hc_scale_sigmoid2(compute::CommandList &cmd,
                                           compute::BufferView<float> inject_out,
                                           compute::BufferView<float> inj_out, uint32_t T,
                                           uint32_t C) noexcept;
    [[nodiscard]] Status hc_post_inject(compute::CommandList &cmd,
                                        compute::BufferView<float> X_inout,
                                        compute::BufferView<float> y,
                                        compute::BufferView<float> inj, uint32_t T, uint32_t C,
                                        uint32_t H) noexcept;

    // ---- PLE (Plan 02 kernels, same ABI) -----------------------------------------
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
    [[nodiscard]] Status qsa_kv_append(compute::CommandList &cmd, compute::BufferView<float> k_in,
                                       compute::BufferView<float> v_in, Qwen4QsaCache &cache,
                                       uint32_t qsa_layer, uint32_t pos0, uint32_t T) noexcept;
    [[nodiscard]] Status qsa_idx_compress_groups(compute::CommandList &cmd,
                                                 compute::BufferView<float> idx_raw_k,
                                                 Qwen4QsaCache &cache, uint32_t qsa_layer,
                                                 compute::BufferView<float> idx_k_norm_w,
                                                 uint32_t T, uint32_t rope_dims, float rope_theta,
                                                 float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status qsa_idx_score_and_topk(compute::CommandList &cmd,
                                                compute::BufferView<float> idx_q,
                                                compute::BufferView<float> compressed_k,
                                                compute::BufferView<float> scores_scratch,
                                                compute::BufferView<int> selected_indices,
                                                uint32_t T, uint32_t pos0, uint32_t num_blocks,
                                                uint32_t block_size, uint32_t top_k_blocks,
                                                uint32_t idx_q_heads, uint32_t idx_head_dim,
                                                uint32_t row_stride) noexcept;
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

    // Fused single-CTA MoE expert: y[m, :] = down( SiLU(gate_up(x)_gate) *
    // gate_up(x)_up ) for M in [1, 4] and I <= 512 in ONE launch with zero
    // intermediate global traffic. Fail-closed (invalid_argument) outside the
    // eligible envelope -- callers gate on moe_expert_fused_eligible() or use
    // moe_expert_forward().
    [[nodiscard]] Status moe_expert_swiglu_down_fused(
        compute::CommandList &cmd, compute::BufferView<float> x,
        compute::BufferView<uint32_t> w_gate_up, compute::BufferView<float> s_gate_up,
        compute::BufferView<uint32_t> w_down, compute::BufferView<float> s_down,
        compute::BufferView<float> y, uint32_t M, uint32_t H, uint32_t I) noexcept;
    // TRUE when the fused single-CTA expert kernel covers (M, I).
    [[nodiscard]] bool moe_expert_fused_eligible(uint32_t M, uint32_t I) const noexcept;
    // One routed expert's full forward: the fused kernel when eligible,
    // otherwise a clean gate_up -> swiglu -> down chain through packed_gemv /
    // packed_gemm. `gate_up_scratch` [M, 2I] and `act_scratch` [M, I] are used
    // only by the unfused chain (they may be empty views when the fused kernel
    // is eligible).
    [[nodiscard]] Status moe_expert_forward(compute::CommandList &cmd,
                                            compute::BufferView<float> x,
                                            compute::BufferView<uint32_t> w_gate_up,
                                            compute::BufferView<float> s_gate_up,
                                            compute::BufferView<uint32_t> w_down,
                                            compute::BufferView<float> s_down,
                                            compute::BufferView<float> gate_up_scratch,
                                            compute::BufferView<float> act_scratch,
                                            compute::BufferView<float> y, uint32_t M, uint32_t H,
                                            uint32_t I) noexcept;

private:
    Qwen4NvrtcOps() noexcept = default;

    Qwen4WeightFormat _format{Qwen4WeightFormat::bf16};
    uint32_t _group{0};
    double _jit_ms{0.0};
    uint32_t _kernel_count{0};
    // 1-element dummy float buffer bound for absent optional views (residual).
    compute::Buffer<float> _dummy{};
    // One RAII shader per table entry (destroyed before the Device).
    compute::NativeShader _shaders[33]{};
};

}// namespace luisa::qwen4
