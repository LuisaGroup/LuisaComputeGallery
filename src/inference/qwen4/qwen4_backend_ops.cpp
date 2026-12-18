// Qwen4-35B-A3B engine layer -- unified dual-mode operator dispatch (Plan 03B
// section 1). See qwen4_backend_ops.h for the contract.
//
// Never throws, no RTTI, strictly fail-closed: cuda_nvrtc on a non-CUDA
// backend is StatusCode::unsupported, never a silent DSL fallback.

#include "inference/qwen4/qwen4_backend_ops.h"

#include "inference/qwen4/qwen4_expert_directory.h"

namespace luisa::qwen4
{

namespace
{

[[nodiscard]] Status err_unsupported(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::unsupported, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_invalid(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_internal(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::internal_error, std::move(message), std::move(detail));
}

// Guard every forward: exactly one backend is active after create().
[[nodiscard]] Status check_active(bool ok) noexcept
{
    if (ok) { return Status::success(); }
    return err_internal("Qwen4BackendOps has no active backend", "mode");
}

}// namespace

Result<Qwen4BackendOps::Ptr> Qwen4BackendOps::create(compute::Device& device, Qwen4KernelMode mode, const Qwen4DslOps::Config& config) noexcept
{
    using R = Result<Ptr>;
    Ptr ops{new (luisa::allocate_with_allocator<Qwen4BackendOps>()) Qwen4BackendOps{}};
    ops->_mode = mode;
    if (mode == Qwen4KernelMode::dsl)
    {
        auto inner = Qwen4DslOps::create(device, config);
        if (!inner.ok()) { return R::failure(std::move(inner.status)); }
        ops->_dsl = std::move(*inner.value);
        return R::success(std::move(ops));
    }
    if (mode == Qwen4KernelMode::cuda_nvrtc)
    {
        // Fail closed BEFORE touching any DSL fallback path: cuda_nvrtc is a
        // CUDA-only realization and never silently degrades.
        if (luisa::string_view{ device.backend_name() } != "cuda")
        {
            return R::failure(err_unsupported(
                "Qwen4KernelMode::cuda_nvrtc requires the CUDA backend; refusing to fall back "
                "to the DSL mode",
                luisa::string{ device.backend_name() }
            ));
        }
        auto inner = Qwen4NvrtcOps::create(device, config);
        if (!inner.ok()) { return R::failure(std::move(inner.status)); }
        ops->_nvrtc = std::move(*inner.value);
        return R::success(std::move(ops));
    }
    return R::failure(err_unsupported("unknown Qwen4KernelMode", "mode"));
}

Qwen4WeightFormat Qwen4BackendOps::weight_format() const noexcept
{
    return _mode == Qwen4KernelMode::dsl ? _dsl->weight_format() : _nvrtc->weight_format();
}

uint32_t Qwen4BackendOps::weight_group() const noexcept
{
    return _mode == Qwen4KernelMode::dsl ? _dsl->weight_group() : _nvrtc->weight_group();
}

double Qwen4BackendOps::jit_compile_ms() const noexcept
{
    return _mode == Qwen4KernelMode::cuda_nvrtc ? _nvrtc->nvrtc_jit_ms() : 0.0;
}

// ---------------------------------------------------------------------------
// forwards
// ---------------------------------------------------------------------------
#define Q4_BACKEND_FORWARD_DSL_NVRTC(method, ...)                                              \
    do                                                                                 \
    {                                                                                  \
        if (_mode == Qwen4KernelMode::dsl)                                             \
        {                                                                              \
            if (auto s = check_active(static_cast<bool>(_dsl)); !s.ok()) { return s; }         \
            return _dsl->method(__VA_ARGS__);                                                  \
        }                                                                                      \
        if (auto s = check_active(static_cast<bool>(_nvrtc)); !s.ok()) { return s; }           \
        return _nvrtc->method(__VA_ARGS__);                                                    \
    } while (false)

Status Qwen4BackendOps::embed_replicate4(compute::CommandList& cmd, compute::BufferView<uint32_t> ids, compute::BufferView<uint32_t> table, compute::BufferView<float> scales, compute::BufferView<float> X_out, uint32_t T, uint32_t H, uint32_t C, uint32_t vocab) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(embed_replicate4, cmd, ids, table, scales, X_out, T, H, C, vocab);
}

Status Qwen4BackendOps::packed_gemv(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(packed_gemv, cmd, x, w, scales, y, M, N, K, residual);
}

Status Qwen4BackendOps::packed_gemm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K, compute::BufferView<float> residual) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(packed_gemm, cmd, x, w, scales, y, M, N, K, residual);
}

Status Qwen4BackendOps::packed_gemv_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(packed_gemv_hc_inject, cmd, x, w, scales, inj, X_inout, block_out, M, N, K, C, write_block_out);
}

Status Qwen4BackendOps::packed_gemm_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> block_out, uint32_t M, uint32_t N, uint32_t K, uint32_t C, bool write_block_out) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(packed_gemm_hc_inject, cmd, x, w, scales, inj, X_inout, block_out, M, N, K, C, write_block_out);
}

Status Qwen4BackendOps::hc_branch_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(hc_branch_rmsnorm, cmd, X, w, norm_out, T, C, H, eps, conv);
}

Status Qwen4BackendOps::hc_silu_scale(compute::CommandList& cmd, compute::BufferView<float> down_out, compute::BufferView<float> r_out, uint32_t T, uint32_t B, uint32_t C) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(hc_silu_scale, cmd, down_out, r_out, T, B, C);
}

Status Qwen4BackendOps::hc_gate_mix_avg(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<float> up_out, compute::BufferView<float> block_in, uint32_t T, uint32_t C, uint32_t H) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(hc_gate_mix_avg, cmd, norm_X, up_out, block_in, T, C, H);
}

Status Qwen4BackendOps::hc_scale_sigmoid2(compute::CommandList& cmd, compute::BufferView<float> inject_out, compute::BufferView<float> inj_out, uint32_t T, uint32_t C) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(hc_scale_sigmoid2, cmd, inject_out, inj_out, T, C);
}

Status Qwen4BackendOps::hc_post_inject(compute::CommandList& cmd, compute::BufferView<float> X_inout, compute::BufferView<float> y, compute::BufferView<float> inj, uint32_t T, uint32_t C, uint32_t H) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(hc_post_inject, cmd, X_inout, y, inj, T, C, H);
}

Status Qwen4BackendOps::hc_down_silu(compute::CommandList& cmd, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(hc_down_silu, cmd, norm_X, w_down, scales_down, r_out, T, C, H, B);
}

Status Qwen4BackendOps::hc_up_mix_inject(compute::CommandList& cmd, compute::BufferView<float> r, compute::BufferView<float> norm_X, compute::BufferView<uint32_t> w_up, compute::BufferView<float> scales_up, compute::BufferView<uint32_t> w_inject, compute::BufferView<float> scales_inject, compute::BufferView<float> block_in, compute::BufferView<float> inj_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(hc_up_mix_inject, cmd, r, norm_X, w_up, scales_up, w_inject, scales_inject, block_in, inj_out, T, C, H, B);
}

Status Qwen4BackendOps::hc_norm_down_silu(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w_norm, compute::BufferView<float> norm_X_out, compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down, compute::BufferView<float> r_out, uint32_t T, uint32_t C, uint32_t H, uint32_t B, float eps, Qwen4NormConvention conv) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(hc_norm_down_silu, cmd, X, w_norm, norm_X_out, w_down, scales_down, r_out, T, C, H, B, eps, conv);
}

Status Qwen4BackendOps::mtp_fc_combine(compute::CommandList& cmd, compute::BufferView<float> h_proj, compute::BufferView<float> e_proj, compute::BufferView<float> out, uint32_t T, uint32_t C, uint32_t H) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(mtp_fc_combine, cmd, h_proj, e_proj, out, T, C, H);
}

Status Qwen4BackendOps::mtp_hidden_rmsnorm_flat(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> w, compute::BufferView<float> norm_out, uint32_t T, uint32_t width, float eps, Qwen4NormConvention conv) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(mtp_hidden_rmsnorm_flat, cmd, X, w, norm_out, T, width, eps, conv);
}

Status Qwen4BackendOps::ple_kv_norm_gate(compute::CommandList& cmd, compute::BufferView<float> X, compute::BufferView<float> K, compute::BufferView<float> V, compute::BufferView<float> w_k, compute::BufferView<float> w_q, compute::BufferView<float> gv, uint32_t T, uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(ple_kv_norm_gate, cmd, X, K, V, w_k, w_q, gv, T, C, H, eps, conv);
}

Status Qwen4BackendOps::ple_dilated_conv4_silu_add(
    compute::CommandList &cmd, compute::BufferView<float> gv, compute::BufferView<float> norm_conv_w,
    compute::BufferView<float> conv_w, compute::BufferView<float> history_in,
    compute::BufferView<float> X_inout, compute::BufferView<float> history_out, uint32_t T,
    uint32_t C, uint32_t H, uint32_t kernel, uint32_t dilation, float eps,
    Qwen4NormConvention conv
) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(ple_dilated_conv4_silu_add, cmd, gv, norm_conv_w, conv_w, history_in, X_inout, history_out, T, C, H, kernel, dilation, eps, conv);
}

Status Qwen4BackendOps::gdn_conv4_silu_l2norm(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> conv_w, compute::BufferView<float> history_in, compute::BufferView<float> q_out, compute::BufferView<float> k_out, compute::BufferView<float> v_out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim, uint32_t kernel, float eps) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(gdn_conv4_silu_l2norm, cmd, qkv_in, conv_w, history_in, q_out, k_out, v_out, T, qk_heads, v_heads, head_dim, kernel, eps);
}

Status Qwen4BackendOps::gdn_conv_ring_update(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> history_in, compute::BufferView<float> history_out, uint32_t T, uint32_t qkv_dim, uint32_t kernel) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(gdn_conv_ring_update, cmd, qkv_in, history_in, history_out, T, qkv_dim, kernel);
}

Status Qwen4BackendOps::gdn_gates(compute::CommandList& cmd, compute::BufferView<float> a, compute::BufferView<float> b, compute::BufferView<float> a_log, compute::BufferView<float> dt_bias, compute::BufferView<float> beta_out, compute::BufferView<float> g_out, uint32_t T, uint32_t v_heads) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(gdn_gates, cmd, a, b, a_log, dt_bias, beta_out, g_out, T, v_heads);
}

Status Qwen4BackendOps::gdn_conv_ring_gates_fused(compute::CommandList& cmd, compute::BufferView<float> qkv_in, compute::BufferView<float> conv_w, compute::BufferView<float> a, compute::BufferView<float> b, compute::BufferView<float> a_log, compute::BufferView<float> dt_bias, compute::BufferView<float> history_in, compute::BufferView<float> history_out, compute::BufferView<float> q_out, compute::BufferView<float> k_out, compute::BufferView<float> v_out, compute::BufferView<float> beta_out, compute::BufferView<float> g_out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim, uint32_t kernel, float eps, bool in_place_history) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(gdn_conv_ring_gates_fused, cmd, qkv_in, conv_w, a, b, a_log, dt_bias, history_in, history_out, q_out, k_out, v_out, beta_out, g_out, T, qk_heads, v_heads, head_dim, kernel, eps, in_place_history);
}

Status Qwen4BackendOps::gdn_recurrent(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g, compute::BufferView<float> state, compute::BufferView<float> out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(gdn_recurrent, cmd, q, k, v, beta, g, state, out, T, qk_heads, v_heads, head_dim);
}

Status Qwen4BackendOps::gdn_chunk64_wy_ut(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g, compute::BufferView<float> state, compute::BufferView<float> w_scratch, compute::BufferView<float> v_new_scratch, compute::BufferView<float> out, uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(gdn_chunk64_wy_ut, cmd, q, k, v, beta, g, state, w_scratch, v_new_scratch, out, T, qk_heads, v_heads, head_dim);
}

Status Qwen4BackendOps::gdn_sigmoid_gated_rmsnorm(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<float> z, compute::BufferView<float> w, compute::BufferView<float> out, uint32_t T, uint32_t v_heads, uint32_t head_dim, float eps) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(gdn_sigmoid_gated_rmsnorm, cmd, x, z, w, out, T, v_heads, head_dim, eps);
}

Status Qwen4BackendOps::qsa_prepare_qkv_idx(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> k_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, uint32_t T, uint32_t pos0, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(qsa_prepare_qkv_idx, cmd, q_gate, k_in, idx_qk, q_norm_w, k_norm_w, idx_q_norm_w, q_out, gate_out, k_out, idx_q_out, idx_raw_k_out, T, pos0, q_heads, kv_heads, head_dim, idx_q_heads, idx_head_dim, rope_dims, rope_theta, eps, conv);
}

Status Qwen4BackendOps::qsa_kv_append(compute::CommandList& cmd, compute::BufferView<float> k_in, compute::BufferView<float> v_in, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(qsa_kv_append, cmd, k_in, v_in, cache, qsa_layer, pos0, T);
}

Status Qwen4BackendOps::qsa_idx_compress_groups(compute::CommandList& cmd, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, uint32_t T, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(qsa_idx_compress_groups, cmd, idx_raw_k, cache, qsa_layer, idx_k_norm_w, T, rope_dims, rope_theta, eps, conv);
}

Status Qwen4BackendOps::qsa_idx_score_and_topk(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> compressed_k, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t row_stride) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(qsa_idx_score_and_topk, cmd, idx_q, compressed_k, scores_scratch, selected_indices, T, pos0, num_blocks, block_size, top_k_blocks, idx_q_heads, idx_head_dim, row_stride);
}

Status Qwen4BackendOps::qsa_sparse_attn(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> gate, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<int> selected_indices, compute::BufferView<float> out, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected, uint32_t row_stride) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(qsa_sparse_attn, cmd, q, gate, cache, qsa_layer, selected_indices, out, T, q_heads, kv_heads, head_dim, max_selected, row_stride);
}

Status Qwen4BackendOps::qsa_prepare_append(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> v_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, Qwen4QsaCache& cache, uint32_t qsa_layer, uint32_t pos0, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(qsa_prepare_append, cmd, q_gate, k_in, v_in, idx_qk, q_norm_w, k_norm_w, idx_q_norm_w, q_out, gate_out, idx_q_out, idx_raw_k_out, cache, qsa_layer, pos0, T, q_heads, kv_heads, head_dim, idx_q_heads, idx_head_dim, rope_dims, rope_theta, eps, conv);
}

Status Qwen4BackendOps::qsa_idx_ingest_select(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, uint32_t T, uint32_t pos0, uint32_t num_blocks, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv, uint32_t row_stride) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(qsa_idx_ingest_select, cmd, idx_q, idx_raw_k, cache, qsa_layer, idx_k_norm_w, scores_scratch, selected_indices, T, pos0, num_blocks, block_size, top_k_blocks, idx_q_heads, idx_head_dim, rope_dims, rope_theta, eps, conv, row_stride);
}

Status Qwen4BackendOps::qsa_sparse_attn_split(compute::CommandList& cmd, compute::BufferView<float> q, compute::BufferView<float> gate, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<int> selected_indices, compute::BufferView<float> partial_m, compute::BufferView<float> partial_l, compute::BufferView<float> partial_acc, compute::BufferView<float> out, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected, uint32_t row_stride, uint32_t chunk_keys) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(qsa_sparse_attn_split, cmd, q, gate, cache, qsa_layer, selected_indices, partial_m, partial_l, partial_acc, out, T, q_heads, kv_heads, head_dim, max_selected, row_stride, chunk_keys);
}

Status Qwen4BackendOps::qsa_mirror_advance(compute::CommandList& cmd, compute::BufferView<uint32_t> mirror, uint32_t advance) noexcept
{
    if (_mode != Qwen4KernelMode::dsl || !_dsl)
    {
        return Status::error(StatusCode::unsupported, "qsa_mirror_advance requires the DSL backend", "kernel_mode");
    }
    return _dsl->qsa_mirror_advance(cmd, mirror, advance);
}

Status Qwen4BackendOps::qsa_prepare_append_dyn(compute::CommandList& cmd, compute::BufferView<float> q_gate, compute::BufferView<float> k_in, compute::BufferView<float> v_in, compute::BufferView<float> idx_qk, compute::BufferView<float> q_norm_w, compute::BufferView<float> k_norm_w, compute::BufferView<float> idx_q_norm_w, compute::BufferView<float> q_out, compute::BufferView<float> gate_out, compute::BufferView<float> idx_q_out, compute::BufferView<float> idx_raw_k_out, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<uint32_t> mirror, uint32_t pos_upper_bound, uint32_t T, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv) noexcept
{
    if (_mode != Qwen4KernelMode::dsl || !_dsl)
    {
        return Status::error(StatusCode::unsupported, "qsa_prepare_append_dyn requires the DSL backend", "kernel_mode");
    }
    return _dsl->qsa_prepare_append_dyn(cmd, q_gate, k_in, v_in, idx_qk, q_norm_w, k_norm_w, idx_q_norm_w, q_out, gate_out, idx_q_out, idx_raw_k_out, cache, qsa_layer, mirror, pos_upper_bound, T, q_heads, kv_heads, head_dim, idx_q_heads, idx_head_dim, rope_dims, rope_theta, eps, conv);
}

Status Qwen4BackendOps::qsa_idx_ingest_select_dyn(compute::CommandList& cmd, compute::BufferView<float> idx_q, compute::BufferView<float> idx_raw_k, Qwen4QsaCache& cache, uint32_t qsa_layer, compute::BufferView<float> idx_k_norm_w, compute::BufferView<float> scores_scratch, compute::BufferView<int> selected_indices, compute::BufferView<uint32_t> mirror, uint32_t pos_upper_bound, uint32_t T, uint32_t block_size, uint32_t top_k_blocks, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta, float eps, Qwen4NormConvention conv, uint32_t row_stride, uint32_t score_row_stride) noexcept
{
    if (_mode != Qwen4KernelMode::dsl || !_dsl)
    {
        return Status::error(StatusCode::unsupported, "qsa_idx_ingest_select_dyn requires the DSL backend", "kernel_mode");
    }
    return _dsl->qsa_idx_ingest_select_dyn(cmd, idx_q, idx_raw_k, cache, qsa_layer, idx_k_norm_w, scores_scratch, selected_indices, mirror, pos_upper_bound, T, block_size, top_k_blocks, idx_q_heads, idx_head_dim, rope_dims, rope_theta, eps, conv, row_stride, score_row_stride);
}

Status Qwen4BackendOps::moe_router_topk(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, compute::BufferView<float> weights, uint32_t T, uint32_t E, uint32_t top_k) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(moe_router_topk, cmd, logits, indices, weights, T, E, top_k);
}

Status Qwen4BackendOps::moe_gather_tokens(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> token_perm, compute::BufferView<float> x_grouped, uint32_t assignments, uint32_t H) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(moe_gather_tokens, cmd, x, token_perm, x_grouped, assignments, H);
}

Status Qwen4BackendOps::swiglu(compute::CommandList& cmd, compute::BufferView<float> gate_up, compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(swiglu, cmd, gate_up, out, M, I);
}

Status Qwen4BackendOps::swiglu_split(compute::CommandList& cmd, compute::BufferView<float> gate, compute::BufferView<float> up, compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(swiglu_split, cmd, gate, up, out, M, I);
}

Status Qwen4BackendOps::moe_scatter_to_slots(compute::CommandList& cmd, compute::BufferView<float> y_grouped, compute::BufferView<uint32_t> token_ids, compute::BufferView<uint32_t> slot_ids, compute::BufferView<float> slot_outs, uint32_t assignments, uint32_t H, uint32_t top_k) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(moe_scatter_to_slots, cmd, y_grouped, token_ids, slot_ids, slot_outs, assignments, H, top_k);
}

Status Qwen4BackendOps::moe_reduce_add_shared(compute::CommandList& cmd, compute::BufferView<float> slot_outs, compute::BufferView<float> weights, compute::BufferView<float> shared_out, compute::BufferView<float> shared_gate_logit, compute::BufferView<float> out, uint32_t T, uint32_t K, uint32_t H) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(moe_reduce_add_shared, cmd, slot_outs, weights, shared_out, shared_gate_logit, out, T, K, H);
}

Status Qwen4BackendOps::moe_reduce_inject_fused(compute::CommandList& cmd, compute::BufferView<float> slot_outs, compute::BufferView<float> weights, compute::BufferView<float> shared_out, compute::BufferView<float> shared_gate_logit, compute::BufferView<float> inj, compute::BufferView<float> X_inout, compute::BufferView<float> out, uint32_t T, uint32_t K, uint32_t H, uint32_t C) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(moe_reduce_inject_fused, cmd, slot_outs, weights, shared_out, shared_gate_logit, inj, X_inout, out, T, K, H, C);
}

Status Qwen4BackendOps::argmax_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, uint32_t M, uint32_t vocab) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(argmax_f32, cmd, logits, indices, M, vocab);
}

Status Qwen4BackendOps::argmax_checked_f32(compute::CommandList& cmd, compute::BufferView<float> logits, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t vocab) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(argmax_checked_f32, cmd, logits, indices, nan_flags, M, vocab);
}

Status Qwen4BackendOps::lm_head_argmax_fused(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w, compute::BufferView<float> scales, compute::BufferView<float> logits_out, compute::BufferView<float> cand_values, compute::BufferView<uint32_t> cand_indices, compute::BufferView<uint32_t> cand_nan, compute::BufferView<uint32_t> indices, compute::BufferView<uint32_t> nan_flags, uint32_t M, uint32_t N, uint32_t K, uint32_t tile_n, bool write_logits) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(lm_head_argmax_fused, cmd, x, w, scales, logits_out, cand_values, cand_indices, cand_nan, indices, nan_flags, M, N, K, tile_n, write_logits);
}

Status Qwen4BackendOps::moe_expert_forward(compute::CommandList& cmd, compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate_up, compute::BufferView<float> s_gate_up, compute::BufferView<uint32_t> w_down, compute::BufferView<float> s_down, compute::BufferView<float> gate_up_scratch, compute::BufferView<float> act_scratch, compute::BufferView<float> y, uint32_t M, uint32_t H, uint32_t I) noexcept
{
    if (_mode == Qwen4KernelMode::cuda_nvrtc)
    {
        if (auto s = check_active(static_cast<bool>(_nvrtc)); !s.ok()) { return s; }
        // The NVRTC backend picks the fused single-CTA kernel when eligible
        // (M <= 4 && I <= 512) and the clean 3-step chain otherwise.
        return _nvrtc->moe_expert_forward(cmd, x, w_gate_up, s_gate_up, w_down, s_down, gate_up_scratch, act_scratch, y, M, H, I);
    }
    if (auto s = check_active(static_cast<bool>(_dsl)); !s.ok()) { return s; }
    if (M == 0u || I == 0u || gate_up_scratch.size() < static_cast<uint64_t>(M) * 2u * I ||
        act_scratch.size() < static_cast<uint64_t>(M) * I)
    {
        return err_invalid("qwen4 backend moe_expert_forward shape mismatch", "moe_expert_forward");
    }
    const bool small_m = M <= 8u;
    if (small_m)
    {
        if (auto s = _dsl->packed_gemv(cmd, x, w_gate_up, s_gate_up, gate_up_scratch, M, 2u * I, H);
            !s.ok())
        {
            return s;
        }
    }
    else
    {
        if (auto s = _dsl->packed_gemm(cmd, x, w_gate_up, s_gate_up, gate_up_scratch, M, 2u * I, H);
            !s.ok())
        {
            return s;
        }
    }
    if (auto s = _dsl->swiglu(cmd, gate_up_scratch, act_scratch, M, I); !s.ok()) { return s; }
    if (small_m) { return _dsl->packed_gemv(cmd, act_scratch, w_down, s_down, y, M, H, I); }
    return _dsl->packed_gemm(cmd, act_scratch, w_down, s_down, y, M, H, I);
}

// ---------------------------------------------------------------------------
// PR-6A: two-kernel grouped routed MoE
// ---------------------------------------------------------------------------
Status Qwen4BackendOps::moe_grouped_gate_up_swiglu(
    compute::CommandList& cmd, const Qwen4ExpertDirectory& directory,
    compute::BufferView<float> x, compute::BufferView<uint32_t> router_indices,
    compute::BufferView<float> act, compute::BufferView<uint32_t> wave_ids, uint32_t T,
    uint32_t K, uint32_t H, uint32_t I, uint32_t E, uint32_t slot_base,
    uint32_t gate_up_word_offset, uint32_t scales_gate_up_word_offset,
    uint32_t down_word_offset, uint32_t scales_down_word_offset, uint32_t wave_count) noexcept
{
    if (static_cast<uint64_t>(slot_base) + E > directory.slot_count())
    {
        return err_invalid("grouped moe gate_up slot range exceeds the expert directory", "slot_base");
    }
    if (_mode == Qwen4KernelMode::dsl)
    {
        if (auto s = check_active(static_cast<bool>(_dsl)); !s.ok()) { return s; }
        return _dsl->moe_grouped_gate_up_swiglu(cmd, directory.bindless(), x, router_indices,
                                                 act, wave_ids, T, K, H, I, E, slot_base,
                                                 gate_up_word_offset,
                                                 scales_gate_up_word_offset, down_word_offset,
                                                 scales_down_word_offset, wave_count);
    }
    if (auto s = check_active(static_cast<bool>(_nvrtc)); !s.ok()) { return s; }
    if (directory.address_table().size() < static_cast<uint64_t>(slot_base) + E)
    {
        return err_unsupported("grouped moe requires the CUDA expert address table (build the directory with the CUDA backend)", "directory");
    }
    return _nvrtc->moe_grouped_gate_up_swiglu(cmd, directory.bindless(), directory.address_table(),
                                               x, router_indices, act, wave_ids, T, K, H, I, E,
                                               slot_base, gate_up_word_offset,
                                               scales_gate_up_word_offset, down_word_offset,
                                               scales_down_word_offset, wave_count);
}

Status Qwen4BackendOps::moe_grouped_down_slot(
    compute::CommandList& cmd, const Qwen4ExpertDirectory& directory,
    compute::BufferView<float> act, compute::BufferView<uint32_t> router_indices,
    compute::BufferView<float> slot_outs, compute::BufferView<uint32_t> wave_ids, uint32_t T,
    uint32_t K, uint32_t H, uint32_t I, uint32_t E, uint32_t slot_base,
    uint32_t gate_up_word_offset, uint32_t scales_gate_up_word_offset,
    uint32_t down_word_offset, uint32_t scales_down_word_offset, uint32_t wave_count) noexcept
{
    if (static_cast<uint64_t>(slot_base) + E > directory.slot_count())
    {
        return err_invalid("grouped moe down slot range exceeds the expert directory", "slot_base");
    }
    if (_mode == Qwen4KernelMode::dsl)
    {
        if (auto s = check_active(static_cast<bool>(_dsl)); !s.ok()) { return s; }
        return _dsl->moe_grouped_down_slot(cmd, directory.bindless(), act, router_indices,
                                            slot_outs, wave_ids, T, K, H, I, E, slot_base,
                                            gate_up_word_offset, scales_gate_up_word_offset,
                                            down_word_offset, scales_down_word_offset,
                                            wave_count);
    }
    if (auto s = check_active(static_cast<bool>(_nvrtc)); !s.ok()) { return s; }
    if (directory.address_table().size() < static_cast<uint64_t>(slot_base) + E)
    {
        return err_unsupported("grouped moe requires the CUDA expert address table (build the directory with the CUDA backend)", "directory");
    }
    return _nvrtc->moe_grouped_down_slot(cmd, directory.bindless(), directory.address_table(),
                                          act, router_indices, slot_outs, wave_ids, T, K, H, I,
                                          E, slot_base, gate_up_word_offset,
                                          scales_gate_up_word_offset, down_word_offset,
                                          scales_down_word_offset, wave_count);
}

// ---------------------------------------------------------------------------
// PR-6B: shared expert fusion
// ---------------------------------------------------------------------------
Status Qwen4BackendOps::shared_gate_up_swiglu(
    compute::CommandList& cmd, compute::BufferView<float> x,
    compute::BufferView<uint32_t> w_gate, compute::BufferView<float> scales_gate,
    compute::BufferView<uint32_t> w_up, compute::BufferView<float> scales_up,
    compute::BufferView<float> act, uint32_t T, uint32_t H, uint32_t Is) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(shared_gate_up_swiglu, cmd, x, w_gate, scales_gate, w_up,
                                 scales_up, act, T, H, Is);
}

Status Qwen4BackendOps::shared_down_and_gate(
    compute::CommandList& cmd, compute::BufferView<float> act,
    compute::BufferView<uint32_t> w_down, compute::BufferView<float> scales_down,
    compute::BufferView<float> x, compute::BufferView<uint32_t> w_gate_w,
    compute::BufferView<float> scales_gate_w, compute::BufferView<float> shared_out,
    compute::BufferView<float> gate_logit, uint32_t T, uint32_t H, uint32_t Is) noexcept
{
    Q4_BACKEND_FORWARD_DSL_NVRTC(shared_down_and_gate, cmd, act, w_down, scales_down, x,
                                 w_gate_w, scales_gate_w, shared_out, gate_logit, T, H, Is);
}

}// namespace luisa::qwen4
