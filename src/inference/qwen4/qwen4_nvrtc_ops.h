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
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_dsl_ops.h"
#include "inference/qwen4/qwen4_qsa_cache.h"

namespace luisa::qwen4
{

class Qwen4NvrtcOps
{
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
    [[nodiscard]] static Result<Ptr> create(compute::Device& device, const Qwen4DslOps::Config& config) noexcept;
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
    [[nodiscard]] Status embed_replicate4(compute::CommandList& cmd, compute::BufferView<uint32_t> ids, compute::BufferView<uint32_t> table, compute::BufferView<float> scales, compute::BufferView<float> X_out, uint32_t T, uint32_t H, uint32_t C, uint32_t vocab) noexcept;
    // residual: empty view -> no residual add. M in [1, 8]. PR-3A: dispatches
// the aligned float4/uint4 kernel (scaled formats with 16-byte x/w view
// offsets and whole-uint4 words/groups), the 4 KiB TGSM scale-cache kernel
// (gpr <= 256), or the legacy kernel as fallback. All three preserve the exact
// legacy per-output FP32 accumulation / warp-reduction order (bit-identical).
    // The launch uses checked 64-bit warp arithmetic flattened into the
    // 65,535-groups-per-dimension envelope.
    [[nodiscard]] Status packed_gemv(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual = {}) noexcept;
    // Dispatches the BF16 tensor-core kernel (mma.sync m16n8k16) when
    // M >= 16 && N >= 64 && K >= 32 && K % 32 == 0 (plus the per-format K
    // alignment), and the general tiled kernel for smaller/ragged shapes.
    [[nodiscard]] Status packed_gemm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual = {}) noexcept;
    // PR-4B: explicit HC-inject projection epilogue (N == H of X_inout
    // [M, C*H]; inj [M, C]); all shapes are validated before appending.
    // PR-3A: host-checked group_shift uniform and checked 2D warp launch.
    [[nodiscard]] Status packed_gemv_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept;
    [[nodiscard]] Status packed_gemm_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept;

    // ---- hyper-connections ------------------------------------------------------
    [[nodiscard]] Status hc_branch_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status hc_silu_scale(compute::CommandList& cmd, compute::BufferView<float> down_out, compute::BufferView<float> r_out, uint32_t T, uint32_t B, uint32_t C) noexcept;
    [[nodiscard]] Status hc_gate_mix_avg(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<float> up_out, compute::BufferView<float> block_in, uint32_t T, uint32_t C, uint32_t H) noexcept;
    [[nodiscard]] Status hc_scale_sigmoid2(compute::CommandList& cmd, compute::BufferView<float> inject_out, compute::BufferView<float> inj_out, uint32_t T, uint32_t C) noexcept;
    [[nodiscard]] Status hc_post_inject(compute::CommandList& cmd, compute::BufferView<float> X_inout, compute::BufferView<float> y, compute::BufferView<float> inj, uint32_t T, uint32_t C, uint32_t H) noexcept;
    // PR-5A fused pre-mix operators (same ABI as the DSL twins).
    [[nodiscard]] Status hc_down_silu(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept;
    [[nodiscard]] Status hc_up_mix_inject(compute::CommandList& cmd, compute::BufferView<float> r, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_up, compute::BufferView<float> scales_up, compute::BufferView<uint32_t> w_inject, compute::BufferView<float> scales_inject, compute::BufferView<float> block_in, compute::BufferView<float> inj_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept;
    [[nodiscard]] Status hc_norm_down_silu(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w_norm, compute::BufferView<float> norm_X_out, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B, float eps, Qwen4NormConvention conv) noexcept;

    // ---- MTP FC input prep (Plan 04) ---------------------------------------------
    // out[t, c*H+d] = h_proj[t, c*H+d] + e_proj[t, d]: nextn.eh_proj is
    // [e_norm(H) ; h_norm_stream(H)] -> H per stream, so the fc_embedding half
    // is broadcast and the fc_hidden half stays in its own stream.
    [[nodiscard]] Status mtp_fc_combine(compute::CommandList& cmd, compute::BufferView<float> h_proj, compute::BufferView<float> e_proj, compute::BufferView<float> out, uint32_t T, uint32_t C, uint32_t H) noexcept;
    // One RMSNorm over the whole C*H row with the [C*H] gamma.
    [[nodiscard]] Status mtp_hidden_rmsnorm_flat(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t width, float eps, Qwen4NormConvention conv) noexcept;

    // ---- PLE (Plan 02 kernels, same ABI) -----------------------------------------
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
    // PR-4A: fused conv4+SiLU+L2 norm + V SiLU + gates + history update.
    [[nodiscard]] Status gdn_conv_ring_gates_fused(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> conv_w, compute::BufferView<float> a, compute::BufferView<float> b, compute::BufferView<float> a_log, compute::BufferView<float> dt_bias, compute::BufferView<float> history_in, compute::BufferView<float> history_out, compute::BufferView<float> q_out, compute::BufferView<float> k_out, compute::BufferView<float> v_out, compute::BufferView<float> beta_out, compute::BufferView<float> g_out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim, uint32_t kernel, float eps, bool in_place_history) noexcept;
    [[nodiscard]] Status gdn_recurrent(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g, compute::BufferView<float> state, compute::BufferView<float> out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim) noexcept;
    [[nodiscard]] Status gdn_chunk64_wy_ut(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g, compute::BufferView<float> state, compute::BufferView<float> w_scratch, compute::BufferView<float> v_new_scratch, compute::BufferView<float> out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim) noexcept;
    [[nodiscard]] Status gdn_sigmoid_gated_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<float> z, compute::BufferView<float> w, compute::BufferView<float> out, uint32_t T, uint32_t v_heads, uint32_t head_dim, float eps) noexcept;

    // ---- QSA ------------------------------------------------------------------------
    [[nodiscard]] Status qsa_prepare_qkv_idx(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> k_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, uint32_t T, uint32_t pos0, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status qsa_kv_append(compute::CommandList& cmd, compute::BufferView<float> k_in, compute::BufferView<float> v_in, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T) noexcept;
    [[nodiscard]] Status qsa_idx_compress_groups(compute::CommandList& cmd, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, uint32_t T, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status qsa_idx_score_and_topk(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> compressed_k, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t row_stride) noexcept;
    [[nodiscard]] Status qsa_sparse_attn(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> gate, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<int> selected_indices, compute::BufferView<float> out, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected, uint32_t row_stride) noexcept;
    // PR-5B: fused QSA ingest and split-selected-key attention (same ABI as
    // the DSL twins).
    [[nodiscard]] Status qsa_prepare_append(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> v_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status qsa_idx_ingest_select(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv, uint32_t row_stride) noexcept;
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
    [[nodiscard]] Status argmax_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, uint32_t M, uint32_t vocab) noexcept;
    // PR-3B Stage 1: checked argmax writing indices[M] and nan_flags[M].
    [[nodiscard]] Status argmax_checked_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t vocab) noexcept;
    // PR-3B Stage 2: split-vocab fused LM-head + argmax (partial + finish).
    [[nodiscard]] Status lm_head_argmax_fused(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> logits_out, compute::BufferView<float> cand_values, compute::BufferView<uint32_t> cand_indices, compute::BufferView<uint32_t> cand_nan, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t N, uint32_t K, uint32_t tile_n, bool write_logits) noexcept;

    // Fused single-CTA MoE expert: y[m, :] = down( SiLU(gate_up(x)_gate) *
    // gate_up(x)_up ) for M in [1, 4] and I <= 512 in ONE launch with zero
    // intermediate global traffic. Fail-closed (invalid_argument) outside the
    // eligible envelope -- callers gate on moe_expert_fused_eligible() or use
    // moe_expert_forward().
    [[nodiscard]] Status moe_expert_swiglu_down_fused(
        compute::CommandList &cmd, compute::BufferView<float> x,
        compute::BufferView<uint32_t> w_gate_up, compute::BufferView<float> s_gate_up,
        compute::BufferView<uint32_t> w_down, compute::BufferView<float> s_down,
        compute::BufferView<float> y, uint32_t M, uint32_t H, uint32_t I
    ) noexcept;
    // TRUE when the fused single-CTA expert kernel covers (M, I).
    [[nodiscard]] bool moe_expert_fused_eligible(uint32_t M, uint32_t I) const noexcept;
    // One routed expert's full forward: the fused kernel when eligible,
    // otherwise a clean gate_up -> swiglu -> down chain through packed_gemv /
    // packed_gemm. `gate_up_scratch` [M, 2I] and `act_scratch` [M, I] are used
    // only by the unfused chain (they may be empty views when the fused kernel
    // is eligible).
    [[nodiscard]] Status moe_expert_forward(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate_up, compute::BufferView<float> s_gate_up, compute::BufferView<uint32_t> w_down, compute::BufferView<float> s_down, compute::BufferView<float> gate_up_scratch, compute::BufferView<float> act_scratch, compute::BufferView<float> y, uint32_t M, uint32_t H, uint32_t I) noexcept;

    // PR-6A: two-kernel grouped routed MoE (same contract as the DSL twins).
    // `directory` is the Qwen4ExpertDirectory; `dir_addrs` its CUDA raw address
    // table [slot_count()] (u64). The kernels cast each entry to the expert
    // blob's packed words, so `dir_addrs` must be the CUDA directory table.
    [[nodiscard]] Status moe_grouped_gate_up_swiglu(compute::CommandList& cmd,
                                                     const compute::BindlessArray& directory,
                                                     compute::BufferView<uint64_t> dir_addrs,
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
    [[nodiscard]] Status moe_grouped_down_slot(compute::CommandList& cmd,
                                                const compute::BindlessArray& directory,
                                                compute::BufferView<uint64_t> dir_addrs,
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
    // PR-6B: shared expert fusion (same contract as the DSL twins).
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

private:
    Qwen4NvrtcOps() noexcept = default;

    Qwen4WeightFormat _format{Qwen4WeightFormat::bf16};
    uint32_t _group{0};
    double _jit_ms{0.0};
    uint32_t _kernel_count{0};
    // 1-element dummy float buffer bound for absent optional views (residual).
    compute::Buffer<float> _dummy{};
    // 1-element dummy uint32 buffer bound for an absent grouped-MoE wave filter.
    compute::Buffer<uint32_t> _dummy_u32{};
    // One RAII shader per table entry (destroyed before the Device). A vector
    // (not a fixed array) makes kernel-table growth safe: create() validates
    // table.size() == kKernelSlotCount and reserve()+emplace_back()s one entry
    // per compiled shader, never assigning through an unchecked index.
    luisa::vector<compute::NativeShader> _shaders{};
};

}// namespace luisa::qwen4
