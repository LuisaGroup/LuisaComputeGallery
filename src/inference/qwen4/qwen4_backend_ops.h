#pragma once
// Qwen4-35B-A3B engine layer -- unified dual-mode operator dispatch (Plan 03B
// section 1). Namespace luisa::qwen4.
//
// Qwen4BackendOps owns EITHER a Qwen4DslOps (Qwen4KernelMode::dsl, portable
// across dx / vk / cuda) OR a Qwen4NvrtcOps (Qwen4KernelMode::cuda_nvrtc,
// CUDA only) and forwards every operator method identically to the active
// backend. Because both realizations consume the exact same buffer ABI, the
// dispatch is transparent to Qwen4Engine and every operator is differentially
// testable dsl <-> cuda_nvrtc on the same buffers.
//
// Fail-closed selection (NEVER a silent fallback):
//  * dsl: works on dx, vk and cuda;
//  * cuda_nvrtc: requires device.backend_name() == "cuda" and a
//    NativeShaderExt; on dx / vk (or when any NVRTC kernel fails to compile)
//    create() returns StatusCode::unsupported / internal_error -- it NEVER
//    degrades to DSL.
//
// Library code never throws and never uses RTTI.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_dsl_ops.h"
#include "inference/qwen4/qwen4_nvrtc_ops.h"

namespace luisa::qwen4
{

class Qwen4ExpertDirectory;

class Qwen4BackendOps
{
public:
    struct Deleter {
        void operator()(Qwen4BackendOps *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4BackendOps, Deleter>;

    // Strictly fail-closed: mode == cuda_nvrtc on a non-CUDA backend returns
    // StatusCode::unsupported (no silent DSL fallback); any inner create()
    // failure propagates unchanged.
    [[nodiscard]] static Result<Ptr> create(compute::Device& device, Qwen4KernelMode mode, const Qwen4DslOps::Config& config) noexcept;
    ~Qwen4BackendOps() noexcept = default;
    Qwen4BackendOps(const Qwen4BackendOps &) = delete;
    Qwen4BackendOps &operator=(const Qwen4BackendOps &) = delete;

    [[nodiscard]] Qwen4KernelMode kernel_mode() const noexcept { return _mode; }
    [[nodiscard]] Qwen4WeightFormat weight_format() const noexcept;
    [[nodiscard]] uint32_t weight_group() const noexcept;
    // Cold JIT cost of the active backend (NVRTC compile time for cuda_nvrtc,
    // 0 for dsl -- the DSL shaders report no aggregate JIT clock here).
    [[nodiscard]] double jit_compile_ms() const noexcept;

    // ---- embedding / matmul ---------------------------------------------------
    [[nodiscard]] Status embed_replicate4(compute::CommandList& cmd, compute::BufferView<uint32_t> ids, compute::BufferView<uint32_t> table, compute::BufferView<float> scales, compute::BufferView<float> X_out, uint32_t T, uint32_t H, uint32_t C, uint32_t vocab) noexcept;
    [[nodiscard]] Status packed_gemv(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual = {}) noexcept;
    [[nodiscard]] Status packed_gemm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual = {}) noexcept;
    // PR-4B: explicit HC-inject projection epilogue (N == H of X_inout
    // [M, C*H]; inj [M, C]). Validates everything before appending commands.
    [[nodiscard]] Status packed_gemv_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept;
    [[nodiscard]] Status packed_gemm_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept;

    // ---- hyper-connections ------------------------------------------------------
    [[nodiscard]] Status hc_branch_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status hc_silu_scale(compute::CommandList& cmd, compute::BufferView<float> down_out, compute::BufferView<float> r_out, uint32_t T, uint32_t B, uint32_t C) noexcept;
    [[nodiscard]] Status hc_gate_mix_avg(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<float> up_out, compute::BufferView<float> block_in, uint32_t T, uint32_t C, uint32_t H) noexcept;
    [[nodiscard]] Status hc_scale_sigmoid2(compute::CommandList& cmd, compute::BufferView<float> inject_out, compute::BufferView<float> inj_out, uint32_t T, uint32_t C) noexcept;
    [[nodiscard]] Status hc_post_inject(compute::CommandList& cmd, compute::BufferView<float> X_inout, compute::BufferView<float> y, compute::BufferView<float> inj, uint32_t T, uint32_t C, uint32_t H) noexcept;
    // PR-5A fused HC pre-mix operators (see qwen4_dsl_ops.h).
    [[nodiscard]] Status hc_down_silu(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept;
    [[nodiscard]] Status hc_up_mix_inject(compute::CommandList& cmd, compute::BufferView<float> r, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_up, compute::BufferView<float> scales_up, compute::BufferView<uint32_t> w_inject, compute::BufferView<float> scales_inject, compute::BufferView<float> block_in, compute::BufferView<float> inj_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept;
    [[nodiscard]] Status hc_norm_down_silu(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w_norm, compute::BufferView<float> norm_X_out, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B, float eps, Qwen4NormConvention conv) noexcept;

    // ---- MTP FC input prep (Plan 04) ---------------------------------------------
    // out[t, c*H+d] = h_proj[t, c*H+d] + e_proj[t, d] (nextn.eh_proj per stream).
    [[nodiscard]] Status mtp_fc_combine(compute::CommandList& cmd, compute::BufferView<float> h_proj, compute::BufferView<float> e_proj, compute::BufferView<float> out, uint32_t T, uint32_t C, uint32_t H) noexcept;
    // ONE RMSNorm over the whole C*H row with the [C*H] gamma (the golden
    // checkpoint's nextn.hnorm; per-stream is hc_branch_rmsnorm).
    [[nodiscard]] Status mtp_hidden_rmsnorm_flat(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t width, float eps, Qwen4NormConvention conv) noexcept;
    // ---- PLE ---------------------------------------------------------------------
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
    // PR-5B: fused QSA ingest and split-selected-key attention.
    [[nodiscard]] Status qsa_prepare_append(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> v_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status qsa_idx_ingest_select(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv, uint32_t row_stride) noexcept;
    [[nodiscard]] Status qsa_sparse_attn_split(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> gate, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<int> selected_indices, compute::BufferView<float> partial_m, compute::BufferView<float> partial_l, compute::BufferView<float> partial_acc, compute::BufferView<float> out, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected, uint32_t row_stride, uint32_t chunk_keys) noexcept;
    // PR-8 (CUDA graph mode): position read from the device parameter mirror.
    // DSL only; cuda_nvrtc returns unsupported (graph mode is refused there).
    [[nodiscard]] Status qsa_mirror_advance(compute::CommandList& cmd, compute::BufferView<uint32_t> mirror, uint32_t advance) noexcept;
    [[nodiscard]] Status qsa_prepare_append_dyn(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> v_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<uint32_t> mirror, uint32_t pos_upper_bound, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept;
    [[nodiscard]] Status qsa_idx_ingest_select_dyn(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, compute::BufferView<uint32_t> mirror, uint32_t pos_upper_bound, uint32_t T, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv, uint32_t row_stride, uint32_t score_row_stride) noexcept;
    [[nodiscard]] bool dsl_only() const noexcept { return _mode == Qwen4KernelMode::dsl; }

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
    // PR-3B Stage 1: checked deterministic argmax (indices + NaN flags).
    [[nodiscard]] Status argmax_checked_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t vocab) noexcept;
    // PR-3B Stage 2: split-vocab fused LM-head + argmax (partial + finish).
    [[nodiscard]] Status lm_head_argmax_fused(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> logits_out, compute::BufferView<float> cand_values, compute::BufferView<uint32_t> cand_indices, compute::BufferView<uint32_t> cand_nan, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t N, uint32_t K, uint32_t tile_n, bool write_logits) noexcept;

    // One routed expert's full forward, transparent to Qwen4Engine: on
    // cuda_nvrtc the fused single-CTA kernel is used when M <= 4 && I <= 512;
    // otherwise (and on dsl) a clean gate_up -> swiglu -> down chain through
    // packed_gemv (M <= 8) / packed_gemm. `gate_up_scratch` [M, 2I] and
    // `act_scratch` [M, I] back the unfused chain (unused by the fused kernel).
    [[nodiscard]] Status moe_expert_forward(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate_up, compute::BufferView<float> s_gate_up, compute::BufferView<uint32_t> w_down, compute::BufferView<float> s_down, compute::BufferView<float> gate_up_scratch, compute::BufferView<float> act_scratch, compute::BufferView<float> y, uint32_t M, uint32_t H, uint32_t I) noexcept;
    // PR-6A: two-kernel grouped routed MoE driven by the expert directory
    // (Plan 01 section 10). `directory` supplies the bindless slots (DSL) and
    // the raw address table (CUDA NVRTC). `wave_ids` empty == R1 unfiltered
    // (every expert resident); `wave_count > 0` filters to the acquired wave.
    [[nodiscard]] Status moe_grouped_gate_up_swiglu(compute::CommandList& cmd, const Qwen4ExpertDirectory& directory, compute::BufferView<float> x, compute::BufferView<uint32_t> router_indices, compute::BufferView<float> act, compute::BufferView<uint32_t> wave_ids, uint32_t T, uint32_t K, uint32_t H, uint32_t I, uint32_t E, uint32_t slot_base, uint32_t gate_up_word_offset, uint32_t scales_gate_up_word_offset, uint32_t down_word_offset, uint32_t scales_down_word_offset, uint32_t wave_count) noexcept;
    [[nodiscard]] Status moe_grouped_down_slot(compute::CommandList& cmd, const Qwen4ExpertDirectory& directory, compute::BufferView<float> act, compute::BufferView<uint32_t> router_indices, compute::BufferView<float> slot_outs, compute::BufferView<uint32_t> wave_ids, uint32_t T, uint32_t K, uint32_t H, uint32_t I, uint32_t E, uint32_t slot_base, uint32_t gate_up_word_offset, uint32_t scales_gate_up_word_offset, uint32_t down_word_offset, uint32_t scales_down_word_offset, uint32_t wave_count) noexcept;
    // PR-6B: shared expert fusion (two launches per layer).
    [[nodiscard]] Status shared_gate_up_swiglu(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate, compute::BufferView<float> scales_gate, compute::BufferView<uint32_t> w_up, compute::BufferView<float> scales_up, compute::BufferView<float> act, uint32_t T, uint32_t H, uint32_t Is) noexcept;
    [[nodiscard]] Status shared_down_and_gate(compute::CommandList& cmd, compute::BufferView<float> act, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate_w, compute::BufferView<float> scales_gate_w, compute::BufferView<float> shared_out, compute::BufferView<float> gate_logit, uint32_t T, uint32_t H, uint32_t Is) noexcept;

private:
    Qwen4BackendOps() noexcept = default;

    Qwen4KernelMode _mode{Qwen4KernelMode::dsl};
    Qwen4DslOps::Ptr _dsl{};
    Qwen4NvrtcOps::Ptr _nvrtc{};
};

}// namespace luisa::qwen4
