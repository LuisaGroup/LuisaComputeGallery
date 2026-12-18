// Qwen4-35B-A3B engine layer -- toggleable MTP speculative decoding
// implementation (Plan 04). See qwen4_mtp.h for the full contract (Rule 1
// shared offload budget, Rule 3 toggleable zero-cost disabled path, Rule 4
// dual-mode backend ops, Rule 5 benchmark/memory instrumentation, and the
// transactional rollback & session-poisoning contract).
//
// Never throws, no RTTI, fail-closed: every ordinary failure is a Status.

#include "inference/qwen4/qwen4_mtp.h"

#include <algorithm>
#include <cstring>

#include <luisa/core/clock.h>

#include "inference/common/speculative.h"// qwen_speculative_accept / QwenSpeculativeInput

namespace luisa::qwen4
{

namespace
{

// Qwen4 numeric contract (same constants as qwen4_engine.cpp).
constexpr float kQwen4NormEps = 1.0e-6f;
constexpr float kQwen4RopeTheta = 1.0e7f;
// Draft-sampling draw identity stride: draw = round_idx * stride + draft_step.
// The single-step (no-room) path uses slot kQwen4MtpSingleStepDrawSlot.
constexpr uint64_t kQwen4MtpDrawStride = 65536ull;
constexpr uint64_t kQwen4MtpSingleStepDrawSlot = 65535ull;

[[nodiscard]] Status err_invalid(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_internal(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::internal_error, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_not_found(luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(StatusCode::not_found, std::move(message), std::move(detail));
}

#if QWEN4_ENABLE_BENCHMARK
[[nodiscard]] constexpr uint64_t mtp_gemv_flops(uint32_t N, uint32_t K) noexcept
{
    return 2ull * static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
}
[[nodiscard]] uint64_t mtp_gemv_bytes(const Qwen4PersistentTensor& w, uint32_t N, uint32_t K) noexcept
{
    return static_cast<uint64_t>(w.data.size()) * sizeof(uint32_t) +
           static_cast<uint64_t>(w.scales.size()) * sizeof(float) +
           (static_cast<uint64_t>(N) + K) * sizeof(float);
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// CPU oracles of the NextN/MTP FC input (see qwen4_mtp.h for the contract).
// ---------------------------------------------------------------------------
Status ref_qwen4_mtp_hidden_norm(const Qwen4Geometry& g, float eps, Qwen4NormConvention conv, Qwen4MtpHiddenNorm mode, luisa::span<const float> X, luisa::span<const float> w, luisa::span<float> out) noexcept
{
    const uint64_t C  = g.hc_streams;
    const uint64_t H  = g.hidden_size;
    const uint64_t sw = C * H;
    if (C == 0u || H == 0u || X.size() == 0u || X.size() % sw != 0u)
    {
        return err_invalid("MTP hidden norm shape mismatch", "X");
    }
    const uint64_t T = X.size() / sw;
    if (w.size() != sw || out.size() != X.size())
    {
        return err_invalid("MTP hidden norm requires an [C*H] gamma and an [T, C*H] output", "w/out");
    }
    const bool   one_plus = conv == Qwen4NormConvention::one_plus_w;
    const double eps64    = static_cast<double>(eps);
    for (uint64_t t = 0u; t < T; ++t)
    {
        const uint64_t row = t * sw;
        if (mode == Qwen4MtpHiddenNorm::flat)
        {
            double ss = 0.0;
            for (uint64_t i = 0u; i < sw; ++i)
            {
                const double v = X[row + i];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(sw) + eps64);
            for (uint64_t i = 0u; i < sw; ++i)
            {
                const double we = one_plus ? 1.0 + w[i] : static_cast<double>(w[i]);
                out[row + i]    = static_cast<float>(static_cast<double>(X[row + i]) * inv * we);
            }
            continue;
        }
        for (uint64_t c = 0u; c < C; ++c)
        {
            const uint64_t base = row + c * H;
            double         ss   = 0.0;
            for (uint64_t i = 0u; i < H; ++i)
            {
                const double v = X[base + i];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(H) + eps64);
            for (uint64_t i = 0u; i < H; ++i)
            {
                const double we = one_plus ? 1.0 + w[c * H + i] : static_cast<double>(w[c * H + i]);
                out[base + i]   = static_cast<float>(static_cast<double>(X[base + i]) * inv * we);
            }
        }
    }
    return Status::success();
}

Status ref_qwen4_mtp_fc_combine(const Qwen4Geometry& g, float eps, Qwen4NormConvention conv, luisa::span<const float> hidden_sw, luisa::span<const float> emb, luisa::span<const float> hnorm_w, luisa::span<const float> enorm_w, luisa::span<const float> fc_embedding, luisa::span<const float> fc_hidden, luisa::span<float> x_mtp_out) noexcept
{
    const uint64_t C  = g.hc_streams;
    const uint64_t H  = g.hidden_size;
    const uint64_t sw = C * H;
    if (C == 0u || H == 0u || hidden_sw.size() != sw || emb.size() != H ||
        hnorm_w.size() != sw || enorm_w.size() != H || fc_embedding.size() != H * H ||
        fc_hidden.size() != H * H || x_mtp_out.size() != sw)
    {
        return err_invalid("MTP FC combine shape mismatch", "shapes");
    }
    const bool   one_plus = conv == Qwen4NormConvention::one_plus_w;
    const double eps64    = static_cast<double>(eps);
    // h_norm in the production mode (flat for the golden checkpoint, see
    // qwen4_mtp_hidden_norm()) over the flat [C*H] hidden.
    luisa::vector<float> h_norm;
    luisa::vector_resize(h_norm, sw);
    if (auto s = ref_qwen4_mtp_hidden_norm(g, eps, conv, qwen4_mtp_hidden_norm(), hidden_sw, hnorm_w, h_norm);
        !s.ok())
    {
        return s;
    }
    double sse = 0.0;
    for (uint64_t i = 0u; i < H; ++i)
    {
        const double v = emb[i];
        sse += v * v;
    }
    const double         inv_e = 1.0 / std::sqrt(sse / static_cast<double>(H) + eps64);
    luisa::vector<float> e_norm;
    luisa::vector_resize(e_norm, H);
    for (uint64_t i = 0u; i < H; ++i)
    {
        const double we = one_plus ? 1.0 + enorm_w[i] : static_cast<double>(enorm_w[i]);
        e_norm[i]       = static_cast<float>(static_cast<double>(emb[i]) * inv_e * we);
    }
    // e_proj = fc_embedding @ e_norm, added to EVERY stream.
    luisa::vector<float> e_proj;
    luisa::vector_resize(e_proj, H);
    for (uint64_t o = 0u; o < H; ++o)
    {
        double acc = 0.0;
        for (uint64_t i = 0u; i < H; ++i)
        {
            acc += static_cast<double>(fc_embedding[o * H + i]) * static_cast<double>(e_norm[i]);
        }
        e_proj[o] = static_cast<float>(acc);
    }
    // h_proj = fc_hidden @ h_norm[c] for EACH stream, written back to that stream.
    for (uint64_t c = 0u; c < C; ++c)
    {
        for (uint64_t o = 0u; o < H; ++o)
        {
            double acc = 0.0;
            for (uint64_t i = 0u; i < H; ++i)
            {
                acc += static_cast<double>(fc_hidden[o * H + i]) *
                       static_cast<double>(h_norm[c * H + i]);
            }
            x_mtp_out[c * H + o] = float(acc + static_cast<double>(e_proj[o]));
        }
    }
    return Status::success();
}

// ===========================================================================
// Qwen4MtpDraft
// ===========================================================================
Result<Qwen4MtpDraft::Ptr> Qwen4MtpDraft::create(Qwen4Engine& engine) noexcept
{
    using R = Result<Ptr>;
    if (!engine.info().enable_mtp)
    {
        return R::failure(err_invalid(
            "Qwen4MtpDraft requires an engine created with enable_mtp == true (Rule 3)",
            "enable_mtp"
        ));
    }
    if (!engine.weights()->has_mtp())
    {
        return R::failure(err_not_found("the weight store carries no mtp.* tensors", "mtp"));
    }
    // Fail-closed inventory of every required mtp.* persistent tensor.
    for (uint32_t r = static_cast<uint32_t>(Qwen4TensorRole::mtp_fc_hidden_norm);
         r <= static_cast<uint32_t>(Qwen4TensorRole::mtp_final_hc_up); ++r)
    {
        const auto role = static_cast<Qwen4TensorRole>(r);
        if (engine.weights()->persistent(role, kQwen4GlobalLayer) == nullptr)
        {
            return R::failure(err_not_found("MTP persistent tensor missing from the weight store", qwen4_persistent_tensor_name(role, kQwen4GlobalLayer)));
        }
    }
    const auto &g = engine.geometry();
    if (engine.max_context() == 0u)
    {
        return R::failure(err_invalid("engine max_context is zero", "max_context"));
    }

    Ptr draft{new (luisa::allocate_with_allocator<Qwen4MtpDraft>()) Qwen4MtpDraft{}};
    draft->_engine = &engine;
    draft->_ops = engine.backend_ops();
    draft->_max_context = engine.max_context();
    draft->_qsa_max_selected = g.qsa_top_k_blocks * g.qsa_block_size + g.qsa_block_size;
    draft->_qsa_row_stride = draft->_qsa_max_selected + 1u;
    draft->_qsa_score_stride = (engine.max_context() - 1u) / g.qsa_block_size + 1u;

    // The draft's own 1-layer QSA cache: same max_context and kv_dtype as the
    // trunk cache so the draft sees identical indexer/attention behavior.
    auto cache = Qwen4QsaCache::create(engine.device(), engine.stream(), g, /*layer_count=*/1u, engine.max_context(), engine.state()->qsa().kv_dtype());
    if (!cache.ok()) { return R::failure(std::move(cache.status)); }
    draft->_qsa_cache = std::move(*cache.value);
    if (auto s = draft->_qsa_cache->allocate_snapshot(engine.device(), draft->_qsa_snapshot);
        !s.ok())
    {
        return R::failure(std::move(s));
    }

    // ---- T = 1 activation buffers ------------------------------------------
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t SW = g.stream_width();
    const uint32_t B = g.hc_bottleneck;
    const uint32_t E = g.moe_num_experts;
    const uint32_t K = g.moe_top_k;
    const uint32_t I = g.moe_intermediate_size;
    const uint32_t Is = g.moe_shared_intermediate_size;
    const uint32_t q_dim = g.qsa_q_dim();
    const uint32_t kv_dim = g.qsa_kv_dim();
    const uint32_t idx_dim = g.qsa_idx_dim();
    uint64_t bytes = 0u;
    const auto alloc_f = [&](compute::Buffer<float> &buf, uint64_t n) -> Status {
        buf = engine.device().create_buffer<float>(static_cast<size_t>(std::max<uint64_t>(n, 1u)));
        if (!buf)
        {
            return Status::error(StatusCode::out_of_memory, "MTP draft activation buffer allocation failed", "buffer<float>");
        }
        bytes += static_cast<uint64_t>(buf.size()) * sizeof(float);
        return Status::success();
    };
    Status s = Status::success();
    const auto track = [&](Status st) {
        if (s.ok() && !st.ok()) { s = std::move(st); }
    };
    // ---- persistent-across-phase owning buffers ----------------------------
    // These are live in every phase (residual stream, block in/out, HC inject
    // gates, logits, dummy staging), so each one owns its device storage.
    track(alloc_f(draft->_x_mtp_buf, SW));
    track(alloc_f(draft->_block_in_buf, H));
    track(alloc_f(draft->_block_out_buf, H));
    track(alloc_f(draft->_hc_inj_buf, C));
    track(alloc_f(draft->_logits_dev, g.vocab_size));
    track(alloc_f(draft->_dummy_f32, 1u));
    if (!s.ok()) { return R::failure(std::move(s)); }
    // PR-10B: fused greedy draft LM-head buffers (one candidate per 64-logit
    // tile + the 8-byte result). Allocated once here; the cached-draft greedy
    // step always uses them.
    {
        constexpr uint32_t kTileN = 64u;
        const uint32_t tiles = static_cast<uint32_t>((static_cast<uint64_t>(g.vocab_size) + kTileN - 1u) / kTileN);
        if (tiles == 0u || tiles > 0xFFFFFFFFull)
        {
            return R::failure(err_internal("vocab too large for the greedy draft candidate buffers", "mtp_greedy"));
        }
        draft->_greedy_cand_tiles = tiles;
        draft->_greedy_cand_v = engine.device().create_buffer<float>(static_cast<size_t>(tiles));
        draft->_greedy_cand_i = engine.device().create_buffer<uint32_t>(static_cast<size_t>(tiles));
        draft->_greedy_cand_n = engine.device().create_buffer<uint32_t>(static_cast<size_t>(tiles));
        draft->_greedy_id_dev = engine.device().create_buffer<uint32_t>(1u);
        draft->_greedy_nan_dev = engine.device().create_buffer<uint32_t>(1u);
        if (!draft->_greedy_cand_v || !draft->_greedy_cand_i || !draft->_greedy_cand_n ||
            !draft->_greedy_id_dev || !draft->_greedy_nan_dev)
        {
            return R::failure(Status::error(StatusCode::out_of_memory,
                                            "MTP draft greedy buffer allocation failed", "mtp_greedy"));
        }
        bytes += (static_cast<uint64_t>(tiles) * 3u + 2u) * sizeof(uint32_t);
    }

    // ---- ONE arena for every phase-disjoint transient activation -----------
    // 64-float (256-byte) aligned slots. Mutually exclusive phases (F, A, Q, M)
    // all start at offset 0 and alias each other because only one phase is live
    // at any point on the in-order stream (every cross-phase handoff lives in
    // the persistent owning buffers above). Inside Q and M, stage Q1/Q2 and
    // stage M1/M2 also share a base mark.
    uint64_t arena_size = 0u;
    const auto slot = [](uint64_t &cursor, uint64_t n) noexcept {
        cursor = (cursor + 63u) & ~static_cast<uint64_t>(63u);
        const auto at = cursor;
        cursor = at + std::max<uint64_t>(n, 1u);
        return at;
    };
    uint64_t cursor = 0u;
    // Phase F (eh_proj input): dead after mtp_fc_combine writes _x_mtp_buf.
    cursor = 0u;
    const auto slot_tok = slot(cursor, 1u);
    const auto slot_emb = slot(cursor, H);
    const auto slot_emb_norm = slot(cursor, H);
    const auto slot_h_norm = slot(cursor, SW);
    const auto slot_fc_h     = slot(cursor, SW); // [C, H] rows = the C stream projections
    const auto slot_fc_e = slot(cursor, H);
    arena_size = std::max(arena_size, cursor);
    // Phase A (HC pre-mix & final mixer): dead after writing owning _block_in_buf
    // / _hc_inj_buf (or after lm_head writes owning _logits_dev).
    cursor = 0u;
    const auto slot_norm_x = slot(cursor, SW);
    const auto slot_hc_r = slot(cursor, B);
    const auto slot_hc_up = slot(cursor, SW);
    const auto slot_hc_inj_raw = slot(cursor, C);
    const auto slot_final_h = slot(cursor, H);
    arena_size = std::max(arena_size, cursor);
    // Phase Q persistent state.
    cursor = 0u;
    const auto slot_q = slot(cursor, q_dim);
    const auto slot_q_gate = slot(cursor, q_dim);
    const auto slot_v_in = slot(cursor, kv_dim);
    const auto slot_k_rot = slot(cursor, kv_dim);
    const auto slot_idx_q =
        slot(cursor, static_cast<uint64_t>(g.qsa_idx_q_heads) * g.qsa_idx_head_dim);
    const auto slot_idx_raw_k = slot(cursor, g.qsa_idx_head_dim);
    // Phase Q stage Q1 / stage Q2 share one base.
    const uint64_t q_stage_base = (cursor + 63u) & ~static_cast<uint64_t>(63u);
    uint64_t q1_end = q_stage_base;
    const auto slot_q_gate_proj = slot(q1_end, 2ull * q_dim);
    const auto slot_k_raw = slot(q1_end, kv_dim);
    const auto slot_idx_qk = slot(q1_end, idx_dim);
    uint64_t q2_end = q_stage_base;
    const auto slot_scores = slot(q2_end, draft->_qsa_score_stride);
    const auto slot_selected = slot(q2_end, draft->_qsa_row_stride);
    const auto slot_attn_out = slot(q2_end, q_dim);
    arena_size = std::max(arena_size, std::max(q1_end, q2_end));
    // Phase M persistent state (read again after the wave loop).
    cursor = 0u;
    const auto slot_router_weights = slot(cursor, K);
    const auto slot_shared_out = slot(cursor, H);
    const auto slot_shared_gate_logit = slot(cursor, 1u);
    // PR-6A: the grouped MoE kernels read the router ids from device across the
    // whole wave loop, so the [K] indices live in the persistent M part.
    const auto slot_router_indices = slot(cursor, K);
    const uint64_t m_stage_base2 = (cursor + 63u) & ~static_cast<uint64_t>(63u);
    uint64_t m1_end = m_stage_base2;
    const auto slot_router_logits = slot(m1_end, E);
    const auto slot_shared_gate = slot(m1_end, Is);
    const auto slot_shared_up = slot(m1_end, Is);
    const auto slot_shared_act = slot(m1_end, Is);
    uint64_t m2_end = m_stage_base2;
    const auto slot_x_grouped = slot(m2_end, static_cast<uint64_t>(K) * H);
    const auto slot_y_grouped = slot(m2_end, static_cast<uint64_t>(K) * H);
    const auto slot_slot_outs = slot(m2_end, static_cast<uint64_t>(K) * H);
    const auto slot_token_perm = slot(m2_end, K);
    const auto slot_slot_ids = slot(m2_end, K);
    const auto slot_wave_ids = slot(m2_end, K);
    const uint64_t m2_scratch_mark = (m2_end + 63u) & ~static_cast<uint64_t>(63u);
    uint64_t m2_scratch_end = m2_scratch_mark;
    const auto slot_gate_up = slot(m2_scratch_end, static_cast<uint64_t>(K) * 2ull * I);
    const auto slot_act = slot(m2_scratch_end, static_cast<uint64_t>(K) * I);
    const uint64_t m2_legacy_end = m2_scratch_end;
    m2_scratch_end = m2_scratch_mark;
    const auto slot_grouped_act = slot(m2_scratch_end, static_cast<uint64_t>(K) * I);
    const uint64_t m2_grouped_end = m2_scratch_end;
    m2_end = std::max(m2_end, std::max(m2_legacy_end, m2_grouped_end));
    arena_size = std::max(arena_size, std::max(m1_end, m2_end));

    track(alloc_f(draft->_scratch_arena, arena_size));
    if (!s.ok()) { return R::failure(std::move(s)); }

    // Bind the transient BufferViews into the arena (every slot is >= 1 element
    // so the type-punning .as<T>() is always well defined).
    const auto arena = draft->_scratch_arena.view();
    const auto fview = [&](uint64_t offset, uint64_t n) noexcept {
        return arena.subview(offset, std::max<uint64_t>(n, 1u));
    };
    draft->_tok_dev = fview(slot_tok, 1u).as<uint32_t>();
    draft->_emb_buf = fview(slot_emb, H);
    draft->_emb_norm_buf = fview(slot_emb_norm, H);
    draft->_h_norm_buf = fview(slot_h_norm, SW);
    draft->_fc_h_buf       = fview(slot_fc_h, SW);
    draft->_fc_e_buf = fview(slot_fc_e, H);
    draft->_norm_x_buf = fview(slot_norm_x, SW);
    draft->_hc_r_buf = fview(slot_hc_r, B);
    draft->_hc_up_buf = fview(slot_hc_up, SW);
    draft->_hc_inj_raw_buf = fview(slot_hc_inj_raw, C);
    draft->_final_h_buf = fview(slot_final_h, H);
    draft->_qsa_q_buf = fview(slot_q, q_dim);
    draft->_qsa_gate_buf = fview(slot_q_gate, q_dim);
    draft->_qsa_v_in_buf = fview(slot_v_in, kv_dim);
    draft->_qsa_k_rot_buf = fview(slot_k_rot, kv_dim);
    draft->_qsa_idx_q_buf =
        fview(slot_idx_q, static_cast<uint64_t>(g.qsa_idx_q_heads) * g.qsa_idx_head_dim);
    draft->_qsa_idx_raw_k_buf = fview(slot_idx_raw_k, g.qsa_idx_head_dim);
    draft->_qsa_q_gate_buf = fview(slot_q_gate_proj, 2ull * q_dim);
    draft->_qsa_k_raw_buf = fview(slot_k_raw, kv_dim);
    draft->_qsa_idx_qk_buf = fview(slot_idx_qk, idx_dim);
    draft->_qsa_scores_scratch = fview(slot_scores, draft->_qsa_score_stride);
    draft->_qsa_selected_buf = fview(slot_selected, draft->_qsa_row_stride).as<int>();
    draft->_qsa_attn_out = fview(slot_attn_out, q_dim);
    draft->_router_weights = fview(slot_router_weights, K);
    draft->_shared_out = fview(slot_shared_out, H);
    draft->_shared_gate_logit = fview(slot_shared_gate_logit, 1u);
    draft->_router_logits = fview(slot_router_logits, E);
    draft->_router_indices = fview(slot_router_indices, K).as<uint32_t>();
    draft->_shared_gate_buf = fview(slot_shared_gate, Is);
    draft->_shared_up_buf = fview(slot_shared_up, Is);
    draft->_shared_act_buf = fview(slot_shared_act, Is);
    draft->_moe_x_grouped = fview(slot_x_grouped, static_cast<uint64_t>(K) * H);
    draft->_moe_y_grouped = fview(slot_y_grouped, static_cast<uint64_t>(K) * H);
    draft->_moe_slot_outs = fview(slot_slot_outs, static_cast<uint64_t>(K) * H);
    draft->_moe_gate_up_scratch = fview(slot_gate_up, static_cast<uint64_t>(K) * 2ull * I);
    draft->_moe_act_scratch = fview(slot_act, static_cast<uint64_t>(K) * I);
    draft->_wave_token_perm_dev = fview(slot_token_perm, K).as<uint32_t>();
    draft->_wave_slot_ids_dev = fview(slot_slot_ids, K).as<uint32_t>();
    draft->_moe_grouped_act = fview(slot_grouped_act, static_cast<uint64_t>(K) * I);
    draft->_wave_ids_dev = fview(slot_wave_ids, K).as<uint32_t>();

    // PR-7A: R1 (grouped MoE + disable_offload) consumes router IDs directly
    // on device and needs NO host routing-staging allocation. The host vectors
    // exist only for the R2 dynamic-offload path (and for the legacy fallback
    // when grouped MoE is unavailable), so an R1 engine reports zero active
    // host routing-staging bytes.
    const bool r1_only = engine.grouped_moe_supported() && engine.grouped_moe_r1();
    if (!r1_only)
    {
        luisa::vector_resize(draft->_host_router_indices, K);
        draft->_host_wave_token_perm.reserve(K);
        draft->_host_wave_slot_ids.reserve(K);
        luisa::vector_resize(draft->_host_expert_counts, E);
        draft->_host_unique_experts.reserve(E);
        draft->_host_expert_offset.reserve(E);
        draft->_host_wave_ids.reserve(K);
    }
    // PR-7B: per-draft router copy event (R2 only; an R1-only draft never
    // records a router D2H and creates no event).
    if (!r1_only)
    {
        draft->_router_copy_event = engine.device().create_event();
    }

    // Rule 5 accounting: only the PHYSICAL backing buffers are counted (the
    // BufferViews above alias _scratch_arena, so they add zero bytes), plus the
    // QSA indexer cache and the QSA snapshot backup.
    draft->_vram_bytes = bytes + draft->_qsa_cache->indexer_cache_bytes() +
                         draft->_qsa_snapshot.device_bytes;
    return R::success(std::move(draft));
}

Status Qwen4MtpDraft::reset(compute::Stream& stream) noexcept
{
    return _qsa_cache->reset(stream);
}

Status Qwen4MtpDraft::capture_snapshot(compute::CommandList& cmd) noexcept
{
    return _qsa_cache->capture_snapshot(cmd, _qsa_snapshot);
}

Status Qwen4MtpDraft::restore_snapshot(compute::CommandList& cmd) noexcept
{
    return _qsa_cache->restore_snapshot(cmd, _qsa_snapshot);
}

uint32_t Qwen4MtpDraft::kv_len() const noexcept { return _qsa_cache->kv_len(); }

Status Qwen4MtpDraft::_need(Qwen4TensorRole role, const Qwen4PersistentTensor*& out) const noexcept
{
    out = _engine->weights()->persistent(role, kQwen4GlobalLayer);
    if (out == nullptr)
    {
        return err_internal("required MTP persistent tensor missing from the weight store", qwen4_persistent_tensor_name(role, kQwen4GlobalLayer));
    }
    return Status::success();
}

compute::BufferView<float> Qwen4MtpDraft::_scales_or_dummy(
    const Qwen4PersistentTensor& t
) const noexcept
{
    return t.scales ? t.scales : _dummy_f32.view();
}

compute::BufferView<float> Qwen4MtpDraft::_view_or_dummy(
    compute::BufferView<float> v
) const noexcept
{
    return v ? v : _dummy_f32.view();
}

Status Qwen4MtpDraft::_hidden_norm(compute::CommandList& cmd, compute::BufferView<float> hidden_in_sw, const Qwen4PersistentTensor& w) noexcept
{
    const auto&    g  = _engine->geometry();
    const uint32_t SW = g.stream_width();
    const uint32_t H  = g.hidden_size;
    const uint32_t C  = g.hc_streams;
    if (hidden_in_sw.size() < SW)
    {
        return err_invalid("MTP hidden norm requires a [1, C*H] input", "hidden_in_sw");
    }
    if (w.f32.size() < SW)
    {
        return err_invalid("nextn.hnorm must carry a [C*H] gamma", "mtp_fc_hidden_norm");
    }
    switch (qwen4_mtp_hidden_norm())
    {
    case Qwen4MtpHiddenNorm::flat:
        return _ops->mtp_hidden_rmsnorm_flat(cmd, hidden_in_sw, w.f32, _h_norm_buf, 1u, SW, kQwen4NormEps, _engine->norm_convention());
    case Qwen4MtpHiddenNorm::per_stream:
    default:
        // Per stream over H dims, each stream's own [H] gamma slice: the
        // same op (and therefore the same reduction order) the HC mixer
        // norms use.
        return _ops->hc_branch_rmsnorm(cmd, hidden_in_sw, w.f32, _h_norm_buf, 1u, C, H, kQwen4NormEps, _engine->norm_convention());
    }
}

Status Qwen4MtpDraft::_project(compute::CommandList& cmd, compute::BufferView<float> x, const Qwen4PersistentTensor& w, compute::BufferView<float> y, uint32_t N, uint32_t K) noexcept
{
// Every draft projection is single-row (M == 1): packed_gemv.
 return _ops->packed_gemv(cmd, x, w.data, _scales_or_dummy(w), y, 1u, N, K);
}

Status Qwen4MtpDraft::_project_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, const Qwen4PersistentTensor& w, compute::BufferView<float> inj, compute::BufferView<float> X_inout, uint32_t N, uint32_t K, uint32_t C) noexcept
{
 // PR-4B: single-row projection + attention HC residual epilogue (the
 // standalone attention hc_post_inject for the MTP draft is folded away).
 // block_out is not required by the MTP draft.
 return _ops->packed_gemv_hc_inject(cmd, x, w.data, _scales_or_dummy(w), inj, X_inout, compute::BufferView<float>{}, 1u, N, K, C, /*write_block_out=*/false);
}

Status Qwen4MtpDraft::step_draft(uint32_t token_id, compute::BufferView<float> hidden_in_sw, uint32_t pos, compute::BufferView<float> out_hidden_sw, luisa::vector<float>& out_logits) noexcept
{
    const uint32_t SW = _engine->geometry().stream_width();
    if (!out_hidden_sw || out_hidden_sw.size() < SW)
    {
        return err_invalid("step_draft requires a [1, C*H] out-hidden destination", "out_hidden_sw");
    }
    compute::CommandList cmd{};
    if (auto s = _step(cmd, token_id, hidden_in_sw, pos, out_hidden_sw, &out_logits); !s.ok())
    {
        // PR-7A failure paths drain submitted work and never discard a
        // non-empty unsubmitted command list silently: commit the commands
        // recorded so far, then drain the stream.
        if (!cmd.empty()) { _engine->stream() << cmd.commit(); }
        _engine->stream() << compute::synchronize();
        return s;
    }
    if (!cmd.empty()) { _engine->stream() << cmd.commit(); }
    _engine->stream() << compute::synchronize();
    return Status::success();
}

Status Qwen4MtpDraft::step_draft_greedy(uint32_t token_id, compute::BufferView<float> hidden_in_sw, uint32_t pos, compute::BufferView<float> out_hidden_sw, Qwen4GreedyResult& out_result) noexcept
{
    const uint32_t SW = _engine->geometry().stream_width();
    if (!out_hidden_sw || out_hidden_sw.size() < SW)
    {
        return err_invalid("step_draft_greedy requires a [1, C*H] out-hidden destination", "out_hidden_sw");
    }
    compute::CommandList cmd{};
    Qwen4GreedyResult result{};
    if (auto s = _step(cmd, token_id, hidden_in_sw, pos, out_hidden_sw, nullptr, &result); !s.ok())
    {
        if (!cmd.empty()) { _engine->stream() << cmd.commit(); }
        _engine->stream() << compute::synchronize();
        return s;
    }
    if (!cmd.empty()) { _engine->stream() << cmd.commit(); }
    // PR-10B: only the 8-byte checked (token_id, nan_flag) result is downloaded.
    uint32_t host_id = 0u, host_nan = 0u;
    _engine->stream() << _greedy_id_dev.view().copy_to(luisa::span<uint32_t>{&host_id, 1u})
                      << _greedy_nan_dev.view().copy_to(luisa::span<uint32_t>{&host_nan, 1u})
                      << compute::synchronize();
    result.token_id = host_id;
    result.nan_flag = host_nan;
    if (result.nan_flag != 0u)
    {
        return err_invalid("greedy draft LM head produced NaN logits", "greedy_nan");
    }
    out_result = result;
    return Status::success();
}

Status Qwen4MtpDraft::step_replay(uint32_t token_id, compute::BufferView<float> hidden_in_sw, uint32_t pos) noexcept
{
    compute::CommandList cmd{};
    if (auto s = _step(cmd, token_id, hidden_in_sw, pos, {}, nullptr); !s.ok())
    {
        if (!cmd.empty()) { _engine->stream() << cmd.commit(); }
        _engine->stream() << compute::synchronize();
        return s;
    }
    if (!cmd.empty()) { _engine->stream() << cmd.commit(); }
    _engine->stream() << compute::synchronize();
    return Status::success();
}

Status Qwen4MtpDraft::_step(compute::CommandList& cmd, uint32_t token_id, compute::BufferView<float> hidden_in_sw, uint32_t pos, compute::BufferView<float> out_hidden_sw, luisa::vector<float>* out_logits, Qwen4GreedyResult* out_greedy) noexcept
{
    auto &engine = *_engine;
    auto &stream = engine.stream();
    const auto &g = engine.geometry();
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t SW = g.stream_width();
    const uint32_t B = g.hc_bottleneck;
    if (token_id >= g.vocab_size)
    {
        return err_invalid("MTP draft token id outside the vocabulary", "token_id");
    }
    if (pos >= _max_context)
    {
        return err_invalid("MTP draft position outside max_context", "pos");
    }
    if (_qsa_cache->kv_len() != pos)
    {
        return err_internal("MTP QSA position drift (kv_len != draft position)", "pos");
    }
    if (!hidden_in_sw || hidden_in_sw.size() < SW)
    {
        return err_invalid("MTP draft requires a [1, C*H] input hidden", "hidden_in_sw");
    }
    const auto hidden_in = hidden_in_sw.subview(0u, SW);
    if (auto s = _qsa_cache->ensure_capacity(stream, pos + 1u); !s.ok()) { return s; }

    // ---- (2) token embedding E = token_embd[token_id] ([1, H]) ---------------
    const Qwen4PersistentTensor *embd = nullptr;
    if (auto s = _need(Qwen4TensorRole::token_embd, embd); !s.ok()) { return s; }
    _host_token = token_id;
    cmd << _tok_dev.copy_from(luisa::span<const uint32_t>{&_host_token, 1u});
    {
        Status s = Status::success();
        QWEN4_BENCH_GPU_CALL(engine.bench_context(), stream, cmd, "mtp_embed", kQwen4BenchGlobalLayer, SW, (static_cast<uint64_t>(H) * 2u + SW) * sizeof(float), s, _ops->embed_replicate4(cmd, _tok_dev, embd->data, _scales_or_dummy(*embd), _emb_buf, 1u, H,
                                                    /*C=*/1u, g.vocab_size));
        if (!s.ok()) { return s; }
    }

    // ---- (3..6) eh_proj input: per-stream fc_hidden + shared fc_embedding ---
    const Qwen4PersistentTensor *fc_hidden_norm = nullptr;
    const Qwen4PersistentTensor *fc_emb_norm = nullptr;
    const Qwen4PersistentTensor *fc_hidden = nullptr;
    const Qwen4PersistentTensor *fc_embedding = nullptr;
    if (auto s = _need(Qwen4TensorRole::mtp_fc_hidden_norm, fc_hidden_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_fc_emb_norm, fc_emb_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_fc_hidden, fc_hidden); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_fc_embedding, fc_embedding); !s.ok()) { return s; }
    // Fail closed on the checkpoint layout. nextn.eh_proj is [H, 2H], so both
    // halves are HxH: fc_embedding = eh_proj[:, 0:H] applied ONCE to e_norm,
    // fc_hidden = eh_proj[:, H:2H] applied to EVERY stream's normalized hidden
    // (llama.cpp src/models/qwen4exp.cpp:634-641). The old canonical manifest
    // carried fc_hidden as [H, C*H] ("project the flat hidden once, then
    // replicate"), which is a different function and must never be reinterpreted.
    if (fc_hidden->rows != H || fc_hidden->cols != H)
    {
        return err_invalid(
            "MTP fc_hidden must be [H, H] (the fc_hidden half of nextn.eh_proj [H, 2H]); "
            "this checkpoint carries the pre-qwen4exp [H, C*H] shape whose "
            "project-once-then-replicate dataflow is not the checkpoint's math",
            "mtp_fc_hidden"
        );
    }
    if (fc_embedding->rows != H || fc_embedding->cols != H)
    {
        return err_invalid("MTP fc_embedding must be [H, H]", "mtp_fc_embedding");
    }
    if (fc_hidden_norm->f32.size() < SW)
    {
        return err_invalid("MTP fc_hidden_norm must carry a [C*H] gamma", "mtp_fc_hidden_norm");
    }
    if (C > 8u)
    {
        // packed_gemv folds at most 8 rows (one per HC stream) per launch.
        return err_invalid("MTP per-stream fc_hidden requires hc_streams <= 8", "hc_streams");
    }
    {
        Status s = Status::success();
        QWEN4_BENCH_GPU_CALL(
            engine.bench_context(), stream, cmd, "mtp_fc_norm_project", kQwen4BenchGlobalLayer,
            mtp_gemv_flops(H, H) + static_cast<uint64_t>(C) * mtp_gemv_flops(H, H),
            mtp_gemv_bytes(*fc_hidden, H, H) + mtp_gemv_bytes(*fc_embedding, H, H) +
                4ull * SW * sizeof(float),
            s, [&]() -> Status {
                if (auto st = _hidden_norm(cmd, hidden_in, *fc_hidden_norm); !st.ok())
                {
                    return st;
                }
                if (auto st = _ops->hc_branch_rmsnorm(cmd, _emb_buf, fc_emb_norm->f32, _emb_norm_buf, 1u, 1u, H, kQwen4NormEps, engine.norm_convention());
                    !st.ok())
                {
                    return st;
                }
                if (auto st = _project(cmd, _emb_norm_buf, *fc_embedding, _fc_e_buf, H, H);
                    !st.ok())
                {
                    return st;
                }
                // fc_hidden @ each stream's normalized hidden: the C rows of
                // _h_norm_buf ([C, H] row-major) are the C stream slices, so one
                // M = C packed_gemv is exactly the per-stream projection.
                if (auto st = _ops->packed_gemv(cmd, _h_norm_buf, fc_hidden->data, _scales_or_dummy(*fc_hidden), _fc_h_buf, C, H, H);
                    !st.ok())
                {
                    return st;
                }
                return _ops->mtp_fc_combine(cmd, _fc_h_buf, _fc_e_buf, _x_mtp_buf, 1u, C, H);
            }()
        );
        if (!s.ok()) { return s; }
    }

    // ---- (7) MTP attention HC pre-mix -> 1-layer QSA -> post-inject ----------
    if (auto s = _hc_pre_mix(cmd, Qwen4TensorRole::mtp_attn_hc_norm, Qwen4TensorRole::mtp_attn_hc_down, Qwen4TensorRole::mtp_attn_hc_up, Qwen4TensorRole::mtp_attn_hc_inject);
        !s.ok())
    {
        return s;
    }
    if (auto s = _qsa_block(cmd, pos); !s.ok()) { return s; }
    // PR-4B: the MTP attention HC residual is injected inside _qsa_block's
    // o_proj epilogue (packed_gemv_hc_inject), so no standalone hc_post_inject.

// ---- (8) MTP MoE HC pre-mix -> router + shared + routed waves -> reduce+inject
      if (auto s = _hc_pre_mix(cmd, Qwen4TensorRole::mtp_moe_hc_norm, Qwen4TensorRole::mtp_moe_hc_down, Qwen4TensorRole::mtp_moe_hc_up, Qwen4TensorRole::mtp_moe_hc_inject);
          !s.ok())
      {
          return s;
      }
      if (auto s = _moe_block(cmd); !s.ok()) { return s; }
      // PR-4B: the MoE HC injection is folded into _moe_block's final
      // moe_reduce_inject_fused, so no standalone hc_post_inject here.

    // ---- (9) export X_mtp for the next draft step -----------------------------
    if (out_hidden_sw)
    {
        cmd << out_hidden_sw.subview(0u, SW).copy_from(_x_mtp_buf.view());
    }

    // ---- (10) MTP final HC mixer + shared untied LM head ----------------------
    if (out_logits != nullptr || out_greedy != nullptr)
    {
        const Qwen4PersistentTensor *final_norm = nullptr;
        const Qwen4PersistentTensor *final_down = nullptr;
        const Qwen4PersistentTensor *final_up = nullptr;
        const Qwen4PersistentTensor *lm_head = nullptr;
        if (auto s = _need(Qwen4TensorRole::mtp_final_hc_norm, final_norm); !s.ok()) { return s; }
        if (auto s = _need(Qwen4TensorRole::mtp_final_hc_down, final_down); !s.ok()) { return s; }
        if (auto s = _need(Qwen4TensorRole::mtp_final_hc_up, final_up); !s.ok()) { return s; }
        if (auto s = _need(Qwen4TensorRole::lm_head, lm_head); !s.ok()) { return s; }
        const bool greedy = out_greedy != nullptr;
        Status s = Status::success();
        QWEN4_BENCH_GPU_CALL(
            engine.bench_context(), stream, cmd, "mtp_final_lm_head", kQwen4BenchGlobalLayer,
            mtp_gemv_flops(B, SW) + mtp_gemv_flops(SW, B) +
                mtp_gemv_flops(g.vocab_size, H),
            mtp_gemv_bytes(*final_down, B, SW) + mtp_gemv_bytes(*final_up, SW, B) +
                mtp_gemv_bytes(*lm_head, g.vocab_size, H),
            s, [&]() -> Status {
                if (engine.hc_pre_mix_fused_supported())
                {
                    if (auto st = _hc_pre_mix_run(cmd, _x_mtp_buf.view(), *final_norm, *final_down,
                                                  *final_up, nullptr, _final_h_buf,
                                                  compute::BufferView<float>{});
                        !st.ok())
                    {
                        return st;
                    }
                }
                else
                {
                    if (auto st = _ops->hc_branch_rmsnorm(cmd, _x_mtp_buf.view(), final_norm->f32, _norm_x_buf, 1u, C, H, kQwen4NormEps, engine.norm_convention());
                        !st.ok())
                    {
                        return st;
                    }
                    if (auto st = _project(cmd, _norm_x_buf, *final_down, _hc_r_buf, B, SW);
                        !st.ok())
                    {
                        return st;
                    }
                    if (auto st = _ops->hc_silu_scale(cmd, _hc_r_buf, _hc_r_buf, 1u, B, C);
                        !st.ok())
                    {
                        return st;
                    }
                    if (auto st = _project(cmd, _hc_r_buf, *final_up, _hc_up_buf, SW, B);
                        !st.ok())
                    {
                        return st;
                    }
                    if (auto st = _ops->hc_gate_mix_avg(cmd, _norm_x_buf, _hc_up_buf, _final_h_buf, 1u, C, H);
                        !st.ok())
                    {
                        return st;
                    }
                }
                if (greedy)
                {
                    // PR-10B: fused checked LM-head argmax (8-byte result, no
                    // full logits buffer or D2H).
                    constexpr uint32_t kTileN = 64u;
                    const auto cand = static_cast<size_t>(_greedy_cand_tiles);
                    if (!_greedy_cand_v || !_greedy_cand_i || !_greedy_cand_n ||
                        !_greedy_id_dev || !_greedy_nan_dev)
                    {
                        return err_internal("greedy draft buffers missing", "mtp_greedy");
                    }
                    return _ops->lm_head_argmax_fused(
                        cmd, _final_h_buf, lm_head->data, _scales_or_dummy(*lm_head),
                        compute::BufferView<float>{},
                        _greedy_cand_v.view(0, cand), _greedy_cand_i.view(0, cand),
                        _greedy_cand_n.view(0, cand), _greedy_id_dev.view(0, 1u),
                        _greedy_nan_dev.view(0, 1u), 1u, g.vocab_size, H, kTileN, false);
                }
                return _project(cmd, _final_h_buf, *lm_head, _logits_dev.view(), g.vocab_size, H);
            }()
        );
        if (!s.ok()) { return s; }
        if (!greedy)
        {
            luisa::vector_resize(*out_logits, g.vocab_size);
            cmd << _logits_dev.view().copy_to(
                luisa::span<float>{ out_logits->data(), g.vocab_size }
            );
        }
    }

    // ---- (11) commit the draft QSA bookkeeping (AFTER every cache read) -------
    if (auto s = _qsa_cache->advance(1u); !s.ok()) { return s; }
    return Status::success();
}

Status Qwen4MtpDraft::_hc_pre_mix_run(compute::CommandList& cmd, compute::BufferView<float> X, const Qwen4PersistentTensor& norm, const Qwen4PersistentTensor& down, const Qwen4PersistentTensor& up, const Qwen4PersistentTensor* inject, compute::BufferView<float> block_in_out, compute::BufferView<float> inj_out) noexcept
{
    auto &engine = *_engine;
    const auto &g = engine.geometry();
    const uint32_t SW = g.stream_width();
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t B = g.hc_bottleneck;
    if (!engine.hc_pre_mix_fused_supported())
    {
        return err_invalid("fused MTP HC pre-mix requested for unsupported geometry", "hc_pre_mix");
    }
    if (engine.hc_pre_mix_two_launch())
    {
        if (auto st = _ops->hc_norm_down_silu(cmd, X, norm.f32, _norm_x_buf, down.data,
                                              _scales_or_dummy(down), _hc_r_buf, 1u, C, H, B,
                                              kQwen4NormEps, engine.norm_convention());
            !st.ok())
        {
            return st;
        }
    }
    else
    {
        if (auto st = _ops->hc_branch_rmsnorm(cmd, X, norm.f32, _norm_x_buf, 1u, C, H,
                                              kQwen4NormEps, engine.norm_convention());
            !st.ok())
        {
            return st;
        }
        if (auto st = _ops->hc_down_silu(cmd, _norm_x_buf, down.data, _scales_or_dummy(down),
                                         _hc_r_buf, 1u, C, H, B);
            !st.ok())
        {
            return st;
        }
    }
    const auto w_inject = inject != nullptr ? inject->data : compute::BufferView<uint32_t>{};
    const auto s_inject = inject != nullptr ? _scales_or_dummy(*inject) : compute::BufferView<float>{};
    const auto inj_view = inject != nullptr ? inj_out : compute::BufferView<float>{};
    return _ops->hc_up_mix_inject(cmd, _hc_r_buf, _norm_x_buf, up.data, _scales_or_dummy(up),
                                  w_inject, s_inject, block_in_out, inj_view, 1u, C, H, B);
}

Status Qwen4MtpDraft::_hc_pre_mix(compute::CommandList& cmd, Qwen4TensorRole norm_role, Qwen4TensorRole down_role, Qwen4TensorRole up_role, Qwen4TensorRole inject_role) noexcept
{
    auto &engine = *_engine;
    const auto &g = engine.geometry();
    const uint32_t SW = g.stream_width();
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t B = g.hc_bottleneck;
    const Qwen4PersistentTensor *norm = nullptr;
    const Qwen4PersistentTensor *down = nullptr;
    const Qwen4PersistentTensor *up = nullptr;
    const Qwen4PersistentTensor *inject = nullptr;
    if (auto s = _need(norm_role, norm); !s.ok()) { return s; }
    if (auto s = _need(down_role, down); !s.ok()) { return s; }
    if (auto s = _need(up_role, up); !s.ok()) { return s; }
    if (auto s = _need(inject_role, inject); !s.ok()) { return s; }
    const bool fused = engine.hc_pre_mix_fused_supported();
    Status s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        engine.bench_context(), engine.stream(), cmd, "mtp_hc_pre_mix", kQwen4BenchGlobalLayer,
        mtp_gemv_flops(B, SW) + mtp_gemv_flops(SW, B) + mtp_gemv_flops(C, SW),
        mtp_gemv_bytes(*down, B, SW) + mtp_gemv_bytes(*up, SW, B) +
            mtp_gemv_bytes(*inject, C, SW) + 3ull * SW * sizeof(float),
        s, [&]() -> Status {
            if (fused)
            {
                return _hc_pre_mix_run(cmd, _x_mtp_buf.view(), *norm, *down, *up, inject,
                                       _block_in_buf.view(), _hc_inj_buf.view());
            }
            if (auto st = _ops->hc_branch_rmsnorm(cmd, _x_mtp_buf.view(), norm->f32, _norm_x_buf, 1u, C, H, kQwen4NormEps, engine.norm_convention());
                !st.ok())
            {
                return st;
            }
            if (auto st = _project(cmd, _norm_x_buf, *down, _hc_r_buf, B, SW);
                !st.ok())
            {
                return st;
            }
            if (auto st = _ops->hc_silu_scale(cmd, _hc_r_buf, _hc_r_buf, 1u, B, C);
                !st.ok())
            {
                return st;
            }
            if (auto st = _project(cmd, _hc_r_buf, *up, _hc_up_buf, SW, B);
                !st.ok())
            {
                return st;
            }
            if (auto st = _ops->hc_gate_mix_avg(cmd, _norm_x_buf, _hc_up_buf, _block_in_buf.view(), 1u, C, H);
                !st.ok())
            {
                return st;
            }
            if (auto st = _project(cmd, _norm_x_buf, *inject, _hc_inj_raw_buf, C, SW);
                !st.ok())
            {
                return st;
            }
            return _ops->hc_scale_sigmoid2(cmd, _hc_inj_raw_buf, _hc_inj_buf.view(), 1u, C);
        }()
    );
    return s;
}

Status Qwen4MtpDraft::_qsa_block(compute::CommandList& cmd, uint32_t pos) noexcept
{
    auto &engine = *_engine;
    const auto &g = engine.geometry();
    const uint32_t H = g.hidden_size;
    const uint32_t q_dim = g.qsa_q_dim();
    const uint32_t kv_dim = g.qsa_kv_dim();
    const uint32_t idx_dim = g.qsa_idx_dim();
    const uint32_t idx_q_dim = g.qsa_idx_q_heads * g.qsa_idx_head_dim;
    const Qwen4PersistentTensor *q_gate_proj = nullptr;
    const Qwen4PersistentTensor *k_proj = nullptr;
    const Qwen4PersistentTensor *v_proj = nullptr;
    const Qwen4PersistentTensor *q_norm = nullptr;
    const Qwen4PersistentTensor *k_norm = nullptr;
    const Qwen4PersistentTensor *o_proj = nullptr;
    const Qwen4PersistentTensor *idx_proj = nullptr;
    const Qwen4PersistentTensor *idx_q_norm = nullptr;
    const Qwen4PersistentTensor *idx_k_norm = nullptr;
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_q_gate_proj, q_gate_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_k_proj, k_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_v_proj, v_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_q_norm, q_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_k_norm, k_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_o_proj, o_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_idx_proj, idx_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_idx_q_norm, idx_q_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_qsa_idx_k_norm, idx_k_norm); !s.ok()) { return s; }

    const auto x_in = _block_in_buf.view();
    Status s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        engine.bench_context(), engine.stream(), cmd, "mtp_qsa_qkv_proj", kQwen4BenchGlobalLayer,
        mtp_gemv_flops(2u * q_dim, H) + 2ull * mtp_gemv_flops(kv_dim, H) +
            mtp_gemv_flops(idx_dim, H),
        mtp_gemv_bytes(*q_gate_proj, 2u * q_dim, H) + mtp_gemv_bytes(*k_proj, kv_dim, H) +
            mtp_gemv_bytes(*v_proj, kv_dim, H) + mtp_gemv_bytes(*idx_proj, idx_dim, H),
        s, [&]() -> Status {
            if (auto st = _project(cmd, x_in, *q_gate_proj, _qsa_q_gate_buf, 2u * q_dim, H);
                !st.ok())
            {
                return st;
            }
            if (auto st = _project(cmd, x_in, *k_proj, _qsa_k_raw_buf, kv_dim, H);
                !st.ok())
            {
                return st;
            }
            if (auto st = _project(cmd, x_in, *v_proj, _qsa_v_in_buf, kv_dim, H);
                !st.ok())
            {
                return st;
            }
            if (auto st = _project(cmd, x_in, *idx_proj, _qsa_idx_qk_buf, idx_dim, H);
                !st.ok())
            {
                return st;
            }
            if (engine.qsa_fused_ingest_supported())
            {
                // PR-5B fused ingest (all three cache dtypes).
                return _ops->qsa_prepare_append(
                    cmd, _qsa_q_gate_buf, _qsa_k_raw_buf, _qsa_v_in_buf, _qsa_idx_qk_buf,
                    q_norm->f32, k_norm->f32, idx_q_norm->f32, _qsa_q_buf, _qsa_gate_buf,
                    _qsa_idx_q_buf, _qsa_idx_raw_k_buf, *_qsa_cache, 0u, pos, 1u, g.qsa_q_heads,
                    g.qsa_kv_heads, g.qsa_head_dim, g.qsa_idx_q_heads, g.qsa_idx_head_dim,
                    g.qsa_rope_dims, kQwen4RopeTheta, kQwen4NormEps, engine.norm_convention());
            }
            if (auto st = _ops->qsa_prepare_qkv_idx(
                    cmd, _qsa_q_gate_buf, _qsa_k_raw_buf, _qsa_idx_qk_buf,
                    q_norm->f32, k_norm->f32, idx_q_norm->f32, _qsa_q_buf,
                    _qsa_gate_buf, _qsa_k_rot_buf, _qsa_idx_q_buf,
                    _qsa_idx_raw_k_buf, 1u, pos, g.qsa_q_heads, g.qsa_kv_heads,
                    g.qsa_head_dim, g.qsa_idx_q_heads, g.qsa_idx_head_dim, g.qsa_rope_dims,
                    kQwen4RopeTheta, kQwen4NormEps, engine.norm_convention()
                );
                !st.ok())
            {
                return st;
            }
            return _ops->qsa_kv_append(cmd, _qsa_k_rot_buf, _qsa_v_in_buf, *_qsa_cache, 0u, pos, 1u);
        }()
    );
    if (!s.ok()) { return s; }
    const uint32_t num_blocks = (pos + 1u) / g.qsa_block_size;
    QWEN4_BENCH_GPU_CALL(
        engine.bench_context(), engine.stream(), cmd, "mtp_qsa_indexer", kQwen4BenchGlobalLayer,
        2ull * num_blocks * g.qsa_idx_q_heads * g.qsa_idx_head_dim,
        (static_cast<uint64_t>(num_blocks) * g.qsa_idx_head_dim + idx_q_dim) * sizeof(float), s,
        [&]() -> Status {
            if (engine.qsa_fused_ingest_supported())
            {
                return _ops->qsa_idx_ingest_select(
                    cmd, _qsa_idx_q_buf, _qsa_idx_raw_k_buf, *_qsa_cache, 0u, idx_k_norm->f32,
                    _qsa_scores_scratch, _qsa_selected_buf, 1u, pos, num_blocks, g.qsa_block_size,
                    g.qsa_top_k_blocks, g.qsa_idx_q_heads, g.qsa_idx_head_dim, g.qsa_rope_dims,
                    kQwen4RopeTheta, kQwen4NormEps, engine.norm_convention(), _qsa_row_stride);
            }
            if (auto st = _ops->qsa_idx_compress_groups(cmd, _qsa_idx_raw_k_buf, *_qsa_cache, 0u, idx_k_norm->f32, 1u, g.qsa_rope_dims, kQwen4RopeTheta, kQwen4NormEps, engine.norm_convention());
                !st.ok())
            {
                return st;
            }
            return _ops->qsa_idx_score_and_topk(
                cmd, _qsa_idx_q_buf, _qsa_cache->compressed_k_view(0u),
                _qsa_scores_scratch, _qsa_selected_buf, 1u, pos, num_blocks,
                g.qsa_block_size, g.qsa_top_k_blocks, g.qsa_idx_q_heads, g.qsa_idx_head_dim,
                _qsa_row_stride
            );
        }()
    );
    if (!s.ok()) { return s; }
    QWEN4_BENCH_GPU_CALL(engine.bench_context(), engine.stream(), cmd, "mtp_qsa_sparse_attn", kQwen4BenchGlobalLayer, 4ull * std::min(pos + 1u, _qsa_max_selected) * q_dim, 3ull * q_dim * sizeof(float), s, _ops->qsa_sparse_attn(cmd, _qsa_q_buf, _qsa_gate_buf, *_qsa_cache, 0u, _qsa_selected_buf, _qsa_attn_out, 1u, g.qsa_q_heads, g.qsa_kv_heads, g.qsa_head_dim, _qsa_max_selected, _qsa_row_stride));
    if (!s.ok()) { return s; }
    QWEN4_BENCH_GPU_CALL(engine.bench_context(), engine.stream(), cmd, "mtp_qsa_o_proj", kQwen4BenchGlobalLayer, mtp_gemv_flops(H, q_dim), mtp_gemv_bytes(*o_proj, H, q_dim), s,
        // PR-4B: o_proj folds the attention HC residual into its epilogue.
        _project_hc_inject(cmd, _qsa_attn_out, *o_proj, _hc_inj_buf.view(), _x_mtp_buf.view(), H, q_dim, g.hc_streams));
    return s;
}

Status Qwen4MtpDraft::_moe_block(compute::CommandList& cmd) noexcept
{
    auto &engine = *_engine;
    auto &stream = engine.stream();
    const auto &g = engine.geometry();
    const uint32_t H = g.hidden_size;
    const uint32_t E = g.moe_num_experts;
    const uint32_t K = g.moe_top_k;
    const uint32_t I = g.moe_intermediate_size;
    const uint32_t Is = g.moe_shared_intermediate_size;
    const uint32_t C = g.hc_streams;
    const Qwen4PersistentTensor *router = nullptr;
    const Qwen4PersistentTensor *shared_gate = nullptr;
    const Qwen4PersistentTensor *shared_up = nullptr;
    const Qwen4PersistentTensor *shared_down = nullptr;
    const Qwen4PersistentTensor *shared_gate_w = nullptr;
    if (auto s = _need(Qwen4TensorRole::mtp_moe_router, router); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_moe_shared_gate_proj, shared_gate); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_moe_shared_up_proj, shared_up); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_moe_shared_down_proj, shared_down); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::mtp_moe_shared_expert_gate, shared_gate_w); !s.ok())
    {
        return s;
    }
    const bool grouped = engine.grouped_moe_supported();
    const bool shared_fused = engine.shared_expert_fused_supported();
    const auto &layout = engine.weights()->expert_layout();
    const auto gate_up_wo = static_cast<uint32_t>(layout.gate_up_word_offset);
    const auto scales_gu_wo = static_cast<uint32_t>(layout.scales_gate_up_word_offset);
    const auto down_wo = static_cast<uint32_t>(layout.down_word_offset);
    const auto scales_down_wo = static_cast<uint32_t>(layout.scales_down_word_offset);
    const auto slot_base = engine.expert_directory()->trunk_slot_count();

    const auto x_in = _block_in_buf.view();
    // ---- router -----------------------------------------------------------------
    {
        Status s = Status::success();
        QWEN4_BENCH_GPU_CALL(engine.bench_context(), stream, cmd, "mtp_moe_router", kQwen4BenchGlobalLayer, mtp_gemv_flops(E, H), mtp_gemv_bytes(*router, E, H), s, [&]() -> Status {
            if (auto st = _project(cmd, x_in, *router, _router_logits, E, H);
                !st.ok())
            {
                return st;
            }
            return _ops->moe_router_topk(cmd, _router_logits, _router_indices, _router_weights, 1u, E, K);
        }());
        if (!s.ok()) { return s; }
    }
    // ---- shared expert ------------------------------------------------------------
    {
        Status s = Status::success();
        QWEN4_BENCH_GPU_CALL(
            engine.bench_context(), stream, cmd, "mtp_moe_shared_expert", kQwen4BenchGlobalLayer,
            2ull * mtp_gemv_flops(Is, H) + mtp_gemv_flops(H, Is) + mtp_gemv_flops(1u, H),
            mtp_gemv_bytes(*shared_gate, Is, H) + mtp_gemv_bytes(*shared_up, Is, H) +
                mtp_gemv_bytes(*shared_down, H, Is) + mtp_gemv_bytes(*shared_gate_w, 1u, H),
            s, [&]() -> Status {
                if (shared_fused)
                {
                    if (auto st = _ops->shared_gate_up_swiglu(
                            cmd, x_in, shared_gate->data, _scales_or_dummy(*shared_gate),
                            shared_up->data, _scales_or_dummy(*shared_up), _shared_act_buf, 1u, H, Is);
                        !st.ok())
                    {
                        return st;
                    }
                    return _ops->shared_down_and_gate(
                        cmd, _shared_act_buf, shared_down->data, _scales_or_dummy(*shared_down),
                        x_in, shared_gate_w->data, _scales_or_dummy(*shared_gate_w), _shared_out,
                        _shared_gate_logit, 1u, H, Is);
                }
                if (auto st = _project(cmd, x_in, *shared_gate, _shared_gate_buf, Is, H);
                    !st.ok())
                {
                    return st;
                }
                if (auto st = _project(cmd, x_in, *shared_up, _shared_up_buf, Is, H);
                    !st.ok())
                {
                    return st;
                }
                if (auto st = _ops->swiglu_split(cmd, _shared_gate_buf, _shared_up_buf, _shared_act_buf, 1u, Is);
                    !st.ok())
                {
                    return st;
                }
                if (auto st = _project(cmd, _shared_act_buf, *shared_down, _shared_out, H, Is);
                    !st.ok())
                {
                    return st;
                }
                return _project(cmd, x_in, *shared_gate_w, _shared_gate_logit, 1u, H);
            }()
        );
        if (!s.ok()) { return s; }
    }
    // ---- R1: every expert resident (disable_offload) -> no router D2H -----------
    if (grouped && engine.grouped_moe_r1())
    {
        uint64_t routed_flops = static_cast<uint64_t>(K) * (2ull * I * H + H * I) * 2ull;
        uint64_t routed_bytes = static_cast<uint64_t>(E) * layout.total_bytes +
                                static_cast<uint64_t>(K) * H * sizeof(float) * 2ull;
        Status wave_s = Status::success();
        QWEN4_BENCH_GPU_CALL(engine.bench_context(), stream, cmd, "mtp_moe_routed_wave",
                             kQwen4BenchGlobalLayer, routed_flops, routed_bytes, wave_s,
                             [&]() -> Status {
                                 if (auto st = _ops->moe_grouped_gate_up_swiglu(
                                         cmd, *engine.expert_directory(), x_in, _router_indices,
                                         _moe_grouped_act, compute::BufferView<uint32_t>{}, 1u, K,
                                         H, I, E, slot_base, gate_up_wo, scales_gu_wo, down_wo,
                                         scales_down_wo, 0u);
                                     !st.ok())
                                 {
                                     return st;
                                 }
                                 return _ops->moe_grouped_down_slot(
                                     cmd, *engine.expert_directory(), _moe_grouped_act,
                                     _router_indices, _moe_slot_outs,
                                     compute::BufferView<uint32_t>{}, 1u, K, H, I, E, slot_base,
                                     gate_up_wo, scales_gu_wo, down_wo, scales_down_wo, 0u);
                             }());
        if (!wave_s.ok()) { return wave_s; }
    }
    else
    {
        // ---- download the compact routing result (K * 4 bytes) ---------------------
        cmd << _router_indices.copy_to(
            luisa::span<uint32_t>{ _host_router_indices.data(), K }
        );
        stream << cmd.commit();
        cmd.clear();
        // PR-7B router copy wait: an event recorded right after the compact
        // download is waited instead of a full-stream synchronize; the shared
        // expert work recorded before the copy stays eligible to overlap.
        ++_router_download_count;
        if (_router_copy_event)
        {
            auto sig = _router_copy_event.signal();
            const uint64_t router_fence = sig.fence;
            stream << std::move(sig);
            _router_copy_event.synchronize(router_fence);
        }
        else
        {
            // Fail safe without the timeline handle: never consume host
            // router IDs before the copy completes.
            stream.synchronize();
        }

        // ---- host expert grouping & resident-first wave partitioning ---------------
        luisa::vector_resize(_host_expert_counts, E);
        std::fill(_host_expert_counts.begin(), _host_expert_counts.end(), 0u);
        for (uint32_t i = 0u; i < K; ++i)
        {
            const uint32_t e = _host_router_indices[i];
            if (e >= E)
            {
                return err_internal("MTP router produced an out-of-range expert id", "moe_router_topk");
            }
            ++_host_expert_counts[e];
        }
        auto &unique_experts = _host_unique_experts;
        unique_experts.clear();
        for (uint32_t e = 0u; e < E; ++e)
        {
            if (_host_expert_counts[e] != 0u) { unique_experts.emplace_back(e); }
        }
        std::stable_sort(unique_experts.begin(), unique_experts.end(), [&](uint32_t a, uint32_t b) {
            const bool ra = engine.weights()->is_expert_resident(0u, true, a);
            const bool rb = engine.weights()->is_expert_resident(0u, true, b);
            return ra != rb ? ra : a < b;
        });

        const uint32_t W = std::max<uint32_t>(1u, engine.weights()->max_wave_experts());
        uint32_t wave_idx = 0u;
        uint64_t covered = 0u;
        for (size_t wave_begin = 0u; wave_begin < unique_experts.size(); wave_begin += W, ++wave_idx)
        {
            const size_t wave_end = std::min(unique_experts.size(), wave_begin + W);
            const luisa::span<const uint32_t> wave_ids{unique_experts.data() + wave_begin,
                                                       wave_end - wave_begin};
            luisa::Clock prepare_clock;
            prepare_clock.tic();
            auto guard_res = engine.weights()->acquire_expert_wave(0u, /*is_mtp=*/true, wave_ids);
            const double prepare_ms = prepare_clock.toc();
            if (!guard_res.ok()) { return std::move(guard_res.status); }
            auto guard = std::move(*guard_res.value);
            QWEN4_BENCH_OFFLOAD_SAMPLE(engine.bench_context(), 0u, true, wave_idx, guard.cache_hits(), guard.cache_misses(), guard.evictions_delta(), guard.upload_bytes_delta(), prepare_ms);

            if (grouped)
            {
                // PR-6A: two grouped kernels filtered to this wave's expert ids.
                const uint32_t wcount = static_cast<uint32_t>(wave_ids.size());
                luisa::vector_resize(_host_wave_ids, wcount);
                std::memcpy(_host_wave_ids.data(), wave_ids.data(),
                            static_cast<size_t>(wcount) * sizeof(uint32_t));
                for (const auto id : wave_ids)
                {
                    covered += _host_expert_counts[id];
                }
                cmd << _wave_ids_dev.subview(0u, wcount)
                           .copy_from(luisa::span<const uint32_t>{_host_wave_ids.data(), wcount});
                Status wave_s = Status::success();
                QWEN4_BENCH_GPU_CALL(
                    engine.bench_context(), stream, cmd, "mtp_moe_routed_wave",
                    kQwen4BenchGlobalLayer,
                    static_cast<uint64_t>(K) * (2ull * I * H + H * I) * 2ull,
                    static_cast<uint64_t>(K) * 2ull * H * sizeof(float) +
                        static_cast<uint64_t>(E) * layout.total_bytes,
                    wave_s, [&]() -> Status {
                        if (auto st = _ops->moe_grouped_gate_up_swiglu(
                                cmd, *engine.expert_directory(), x_in, _router_indices,
                                _moe_grouped_act, _wave_ids_dev.subview(0u, wcount), 1u, K, H, I,
                                E, slot_base, gate_up_wo, scales_gu_wo, down_wo, scales_down_wo,
                                wcount);
                            !st.ok())
                        {
                            return st;
                        }
                        return _ops->moe_grouped_down_slot(
                            cmd, *engine.expert_directory(), _moe_grouped_act, _router_indices,
                            _moe_slot_outs, _wave_ids_dev.subview(0u, wcount), 1u, K, H, I, E,
                            slot_base, gate_up_wo, scales_gu_wo, down_wo, scales_down_wo, wcount);
                    }());
                if (!wave_s.ok()) { return wave_s; }
            }
            else
            {
                // ---- legacy per-expert path (oracle / unaligned geometry) ----------
                _host_wave_token_perm.clear();
                _host_wave_slot_ids.clear();
                _host_expert_offset.clear();
                for (const auto& view : guard.views())
                {
                    _host_expert_offset.emplace_back(static_cast<uint32_t>(_host_wave_token_perm.size()));
                    const uint32_t e = view.expert_id;
                    for (uint32_t k = 0u; k < K; ++k)
                    {
                        if (_host_router_indices[k] == e)
                        {
                            _host_wave_token_perm.emplace_back(0u);
                            _host_wave_slot_ids.emplace_back(k);
                        }
                    }
                }
                const uint32_t assignments = static_cast<uint32_t>(_host_wave_token_perm.size());
                if (assignments == 0u) { continue; }
                covered += assignments;
                cmd << _wave_token_perm_dev.subview(0u, assignments)
                           .copy_from(luisa::span<const uint32_t>{_host_wave_token_perm.data(), assignments})
                    << _wave_slot_ids_dev.subview(0u, assignments)
                           .copy_from(luisa::span<const uint32_t>{_host_wave_slot_ids.data(), assignments});
                if (auto s = _ops->moe_gather_tokens(cmd, x_in, _wave_token_perm_dev.subview(0u, assignments), _moe_x_grouped.subview(0u, static_cast<size_t>(assignments) * H), assignments, H);
                    !s.ok())
                {
                    return s;
                }
                const auto &views = guard.views();
                Status wave_s = Status::success();
                QWEN4_BENCH_GPU_CALL(
                    engine.bench_context(), stream, cmd, "mtp_moe_routed_wave", kQwen4BenchGlobalLayer,
                    static_cast<uint64_t>(assignments) * (2ull * I * H + H * I) * 2ull,
                    static_cast<uint64_t>(assignments) * 2ull * H * sizeof(float), wave_s,
                    [&]() -> Status {
                        for (size_t vi = 0u; vi < views.size(); ++vi)
                        {
                            const uint32_t offset = _host_expert_offset[vi];
                            const uint32_t count =
                                (vi + 1u < views.size() ? _host_expert_offset[vi + 1u] : assignments) - offset;
                            if (count == 0u) { continue; }
                            if (auto st = _ops->moe_expert_forward(
                                    cmd,
                                    _moe_x_grouped.subview(static_cast<size_t>(offset) * H, static_cast<size_t>(count) * H),
                                    views[vi].gate_up, _view_or_dummy(views[vi].scales_gate_up),
                                    views[vi].down, _view_or_dummy(views[vi].scales_down),
                                    _moe_gate_up_scratch.subview(0u, static_cast<size_t>(count) * 2u * I),
                                    _moe_act_scratch.subview(0u, static_cast<size_t>(count) * I),
                                    _moe_y_grouped.subview(static_cast<size_t>(offset) * H, static_cast<size_t>(count) * H),
                                    count, H, I
                                );
                                !st.ok())
                            {
                                return st;
                            }
                        }
                        return _ops->moe_scatter_to_slots(
                            cmd, _moe_y_grouped.subview(0u, static_cast<size_t>(assignments) * H),
                            _wave_token_perm_dev.subview(0u, assignments),
                            _wave_slot_ids_dev.subview(0u, assignments), _moe_slot_outs, assignments,
                            H, K
                        );
                    }()
                );
                if (!wave_s.ok()) { return wave_s; }
            }
            // CRITICAL WAVE INVARIANT (Plan 01 section 3.4 + PR-7B): the wave's
            // commands are submitted BEFORE the ExpertWaveGuard is destroyed and
            // the guard records the reader fence for its units right after that
            // submit. No wave drains the stream here: the manager's evict_units
            // waits only on the victim's last-reader fence, and the next draft
            // step / router copy wait / end-of-step synchronize orders the rest.
            if (!cmd.empty())
            {
                stream << cmd.commit();
                cmd.clear();
            }
            guard.mark_submitted();
        }
        if (covered != K)
        {
            return err_internal("MTP MoE wave partition did not cover every (t, k) assignment",
                                "moe_routed_wave_coverage");
        }
        // Dynamic importance EMA update AFTER the draft layer's waves (Rule 1).
        if (auto s = engine.weights()->record_router_hits(0u, true, unique_experts); !s.ok())
        {
            return s;
        }
    }

    // ---- deterministic K-slot reduction + shared expert ----------------------------
    Status red_s = Status::success();
    // PR-4B: fold the MTP MoE HC post-injection into the deterministic reduce
    // (one launch instead of reduce + standalone inject), same reduction order.
    QWEN4_BENCH_GPU_CALL(engine.bench_context(), stream, cmd, "mtp_moe_reduce_inject_fused", kQwen4BenchGlobalLayer, static_cast<uint64_t>(H) * (2ull * K + 3ull) + static_cast<uint64_t>(C) * H * 3ull, (static_cast<uint64_t>(H) * (K + 2ull) + static_cast<uint64_t>(C) * H * 2ull) * sizeof(float), red_s, _ops->moe_reduce_inject_fused(cmd, _moe_slot_outs, _router_weights, _shared_out, _shared_gate_logit, _hc_inj_buf.view(), _x_mtp_buf.view(), _block_out_buf.view(), 1u, K, H, C));
    return red_s;
}

// ===========================================================================
// Qwen4MtpExecutor
// ===========================================================================
Result<Qwen4MtpExecutor::Ptr> Qwen4MtpExecutor::create(Qwen4Engine& engine, const Qwen4MtpConfig& cfg) noexcept
{
    using R = Result<Ptr>;
    if (!engine.info().enable_mtp)
    {
        return R::failure(err_invalid(
            "Qwen4MtpExecutor requires an engine created with enable_mtp == true (Rule 3: the "
            "disabled path allocates zero MTP state)",
            "enable_mtp"
        ));
    }
    if (cfg.draft_depth == 0u || cfg.draft_depth + 1u > engine.max_prefill_chunk())
    {
        return R::failure(err_invalid("draft_depth must be in [1, max_prefill_chunk - 1]", "draft_depth"));
    }
    if (cfg.draft_depth > kQwen4MtpSingleStepDrawSlot)
    {
        return R::failure(err_invalid("draft_depth exceeds the draw-identity stride", "draft_depth"));
    }
    if (auto s = luisa::qwen::validate_qwen_sample_options(cfg.sample_options); !s.ok())
    {
        return R::failure(std::move(s));
    }

    Ptr exec{new (luisa::allocate_with_allocator<Qwen4MtpExecutor>()) Qwen4MtpExecutor{engine}};
    exec->_cfg = cfg;
    auto draft = Qwen4MtpDraft::create(engine);
    if (!draft.ok()) { return R::failure(std::move(draft.status)); }
    exec->_draft = std::move(*draft.value);
    if (auto s = engine.state()->allocate_snapshot(engine.device(), exec->_target_snapshot);
        !s.ok())
    {
        return R::failure(std::move(s));
    }

    const auto &g = engine.geometry();
    const uint32_t SW = g.stream_width();
    const uint32_t K = cfg.draft_depth;
    const uint32_t chunk = engine.max_prefill_chunk();
    uint64_t scratch_bytes = 0u;
    const auto alloc = [&](compute::Buffer<float> &buf, uint64_t n) -> Status {
        buf = engine.device().create_buffer<float>(static_cast<size_t>(std::max<uint64_t>(n, 1u)));
        if (!buf)
        {
            return Status::error(StatusCode::out_of_memory, "MTP executor scratch allocation failed", "buffer<float>");
        }
        scratch_bytes += static_cast<uint64_t>(buf.size()) * sizeof(float);
        return Status::success();
    };
    Status s = Status::success();
    const auto track = [&](Status st) {
        if (s.ok() && !st.ok()) { s = std::move(st); }
    };
    track(alloc(exec->_pending_hidden_buf, SW));
    track(alloc(exec->_prev_pending_hidden_buf, SW));
    track(alloc(exec->_draft_chain_buf, SW));
    track(alloc(exec->_verify_hiddens, static_cast<uint64_t>(K + 1u) * SW));
    track(alloc(exec->_replay_hiddens, static_cast<uint64_t>(K + 1u) * SW));
    track(alloc(exec->_prefill_hidden_scratch, static_cast<uint64_t>(chunk) * SW));
    if (!s.ok()) { return R::failure(std::move(s)); }

    luisa::vector_resize(exec->_draft_tokens, K);
    luisa::vector_resize(exec->_verify_tokens, K + 1u);

    // Rule 5: report the exact live MTP VRAM footprint (draft QSA indexer +
    // activations + snapshot, target snapshot, executor scratch).
    exec->_vram_bytes = exec->_draft->vram_bytes() +
                        Qwen4SequenceState::snapshot_bytes(exec->_target_snapshot) +
                        scratch_bytes;
    engine.set_mtp_state_bytes(exec->_vram_bytes);
    return R::success(std::move(exec));
}

Qwen4MtpExecutor::~Qwen4MtpExecutor() noexcept { _engine.set_mtp_state_bytes(0u); }

Status Qwen4MtpExecutor::_poison(Status s) noexcept
{
    _has_session = false;
    return s;
}

Status Qwen4MtpExecutor::prefill(luisa::span<const uint32_t> prompt_tokens, uint32_t& first_token_out) noexcept
{
    if (prompt_tokens.empty())
    {
        return err_invalid("prefill requires at least one token", "prompt_tokens");
    }
    if (prompt_tokens.size() > _engine.max_context())
    {
        return err_invalid("prompt exceeds max_context", "prompt_tokens");
    }
    if (auto s = _engine.reset(); !s.ok()) { return s; }
    if (auto s = _draft->reset(_engine.stream()); !s.ok()) { return s; }
    _stats = Qwen4MtpStats{};
    _round_idx = 0u;
    _mtp_pos = 0u;
    _has_session = false;
    _pending_token = 0u;

    luisa::vector<float> logits;
    if (auto s = _engine.prefill(prompt_tokens, &logits, _prefill_hidden_scratch.view());
        !s.ok())
    {
        return s;
    }
    // Keep the LAST prompt row's pre-final-mixer hidden as the pending hidden.
    const uint32_t chunk = _engine.max_prefill_chunk();
    const uint32_t t_last = static_cast<uint32_t>((prompt_tokens.size() - 1u) % chunk) + 1u;
    const uint32_t SW = _engine.geometry().stream_width();
    {
        compute::CommandList cmd{};
        // Pure device-to-device copy on the same in-order stream (no host
        // buffer is borrowed), so no trailing host synchronize is needed: the
        // next consumer is the round's draft step, which submits on this very
        // stream.
        cmd << _pending_hidden_buf.view().copy_from(
            _prefill_hidden_scratch.view(static_cast<size_t>(t_last - 1u) * SW, SW)
        );
        _engine.stream() << cmd.commit();
    }
    auto first = _engine.sample_next_token(logits, _cfg.sample_options, 0u);
    if (!first.ok()) { return std::move(first.status); }
    _pending_token = *first.value;
    first_token_out = _pending_token;
    _has_session = true;
    return Status::success();
}

Result<Qwen4MtpRoundResult> Qwen4MtpExecutor::step_round() noexcept
{
    using R = Result<Qwen4MtpRoundResult>;
    if (!_has_session)
    {
        return R::failure(err_invalid(
            "step_round requires a live session (call prefill first; a poisoned session cannot "
            "continue)",
            "session"
        ));
    }
    auto &engine = _engine;
    auto &state = *engine.state();
    const auto &g = engine.geometry();
    const uint32_t vocab = g.vocab_size;
    const uint32_t SW = g.stream_width();
    const uint32_t pos0 = state.pos();
    const uint32_t max_context = engine.max_context();
    if (_pending_token >= vocab)
    {
        return R::failure(err_internal("pending token id outside the vocabulary", "pending"));
    }
    if (pos0 + 1u > max_context)
    {
        return R::failure(err_invalid("context exhausted: no room for the pending token", "max_context"));
    }
    const uint32_t room = max_context - pos0 - 1u;
    const uint32_t K = std::min(_cfg.draft_depth, room);

    Qwen4MtpRoundResult result;

    // ---- degraded single-step path (no room for even one draft) ----------------
    if (K == 0u)
    {
        luisa::vector<float> logits;
        if (auto s = engine.decode(_pending_token, &logits); !s.ok())
        {
            return R::failure(_poison(std::move(s)));
        }
        auto bonus = engine.sample_next_token(
            logits, _cfg.sample_options, _round_idx * kQwen4MtpDrawStride + kQwen4MtpSingleStepDrawSlot
        );
        if (!bonus.ok()) { return R::failure(_poison(std::move(bonus.status))); }
        result.emitted_tokens.push_back(*bonus.value);
        result.drafted = 0u;
        result.accepted = 0u;
        result.rolled_back = false;
        _pending_token = *bonus.value;
        _stats.rounds += 1u;
        _stats.total_emitted += 1u;
        QWEN4_BENCH_MTP_ROUND(engine.bench_context(), _round_idx, 0u, 0u, 0.0, 0.0, 0.0);
        _round_idx += 1u;
        return R::success(std::move(result));
    }

    // ---- 1. transactional snapshots (draft QSA at _mtp_pos, target at pos0) -----
    {
        compute::CommandList cmd{};
        if (auto s = _draft->capture_snapshot(cmd); !s.ok()) { return R::failure(std::move(s)); }
        if (auto s = state.capture_snapshot(cmd, _target_snapshot); !s.ok())
        {
            return R::failure(std::move(s));
        }
        // Preserve the current pending hidden for the teacher-forced replay.
        cmd << _prev_pending_hidden_buf.view().copy_from(_pending_hidden_buf.view());
        // Submitted BEFORE the verify forward: the D2D copies observe the
        // pre-verify state on the in-order stream.
        engine.stream() << cmd.commit();
    }

    // ---- 2. draft loop -------------------------------------------------------------
    luisa::Clock draft_clock;
    draft_clock.tic();
    QWEN4_BENCH_PHASE_BEGIN(engine.bench_context(), Qwen4BenchPhase::mtp_draft, _round_idx, K);
    // Best-effort draft-side cleanup on a pre-verify failure: the target is
    // untouched, so restoring the draft QSA snapshot keeps _mtp_pos in sync
    // and the session usable.
    const auto restore_draft_quiet = [&]() noexcept {
        compute::CommandList rcmd{};
        if (_draft->restore_snapshot(rcmd).ok() && !rcmd.empty())
        {
            engine.stream() << rcmd.commit() << compute::synchronize();
        }
    };
    uint32_t tok = _pending_token;
    // PR-10B: greedy draft co-design. When the sample options select greedy
    // (temperature == 0) and no deterministic override hook is installed, the
    // draft LM head runs the fused checked argmax and only the 8-byte result
    // is downloaded. Generic stochastic runs and the override hook keep the
    // full draft logits path (the acceptance engine then uses the same
    // legacy logits as before).
    const bool greedy_draft = _cfg.sample_options.temperature == 0.0f && _override_fn == nullptr;
    if (!greedy_draft) {
        luisa::vector_resize(_host_draft_logits, static_cast<size_t>(K) * vocab);
    }
    for (uint32_t j = 0u; j < K; ++j)
    {
        const auto hidden_in =
            (j == 0u) ? _pending_hidden_buf.view() : _draft_chain_buf.view();
        uint32_t d = 0u;
        if (greedy_draft)
        {
            if (auto s = _draft->step_draft_greedy(tok, hidden_in, _mtp_pos + j,
                                                   _draft_chain_buf.view(), _draft_greedy_result);
                !s.ok())
            {
                QWEN4_BENCH_PHASE_END(engine.bench_context());
                restore_draft_quiet();
                return R::failure(std::move(s));
            }
            d = _draft_greedy_result.token_id;
            // The greedy proposal is deterministic. Acceptance at temperature
            // 0 only compares draft token ids against the target argmax and
            // never reads the draft logits rows, so no full-vocabulary draft
            // logits are materialized here (the caller-visible contract is
            // documented in qwen4_mtp.h; a future debug dump can switch back
            // by installing the draft override hook).
        }
        else
        {
            if (auto s = _draft->step_draft(tok, hidden_in, _mtp_pos + j, _draft_chain_buf.view(), _draft_step_logits);
                !s.ok())
            {
                QWEN4_BENCH_PHASE_END(engine.bench_context());
                restore_draft_quiet();
                return R::failure(std::move(s));
            }
            auto sampled = engine.sample_next_token(
                _draft_step_logits, _cfg.sample_options, _round_idx * kQwen4MtpDrawStride + j
            );
            if (!sampled.ok())
            {
                QWEN4_BENCH_PHASE_END(engine.bench_context());
                restore_draft_quiet();
                return R::failure(std::move(sampled.status));
            }
            d = *sampled.value;
            if (_override_fn != nullptr)
            {
                _override_fn(_override_ctx, j, d, luisa::span<float>{ _draft_step_logits.data(), _draft_step_logits.size() });
            }
            std::memcpy(_host_draft_logits.data() + static_cast<size_t>(j) * vocab, _draft_step_logits.data(), static_cast<size_t>(vocab) * sizeof(float));
        }
        if (d >= vocab)
        {
            QWEN4_BENCH_PHASE_END(engine.bench_context());
            restore_draft_quiet();
            return R::failure(err_invalid("draft override produced an out-of-vocabulary token", "draft_override"));
        }
        _draft_tokens[j] = d;
        tok = d;
    }
    result.draft_ms = draft_clock.toc();
    result.draft_result_download_bytes = static_cast<uint64_t>(K) *
        (greedy_draft ? 8ull : static_cast<uint64_t>(vocab) * sizeof(float));
    QWEN4_BENCH_PHASE_END(engine.bench_context());

    // ---- 3. target verify ([pending, d_1..d_K], all-row logits + hiddens) ---------
    luisa::Clock verify_clock;
    verify_clock.tic();
    _verify_tokens[0] = _pending_token;
    for (uint32_t j = 0u; j < K; ++j)
    {
        _verify_tokens[j + 1u] = _draft_tokens[j];
    }
    Qwen4ForwardOptions fwd;
    fwd.compute_logits = true;
    fwd.all_row_logits = true;
    fwd.capture_pre_final_hidden = true;
    fwd.out_pre_final_hidden = _verify_hiddens.view();
    fwd.bench_phase = Qwen4BenchPhase::mtp_verify;
    fwd.bench_step_idx = _round_idx;
    if (auto s = engine.forward_tokens(
            luisa::span<const uint32_t>{_verify_tokens.data(), K + 1u}, fwd,
            &_host_verify_logits
        );
        !s.ok())
    {
        return R::failure(_poison(std::move(s)));
    }
    result.verify_ms = verify_clock.toc();

    // ---- 4. speculative acceptance (NO double-sampling of the bonus) ----------------
    luisa::qwen::QwenSpeculativeInput accept_in;
    accept_in.draft_tokens = luisa::span<const uint32_t>{_draft_tokens.data(), K};
    accept_in.draft_logits = greedy_draft
        ? luisa::qwen::QwenSpeculativeLogits{}
        : luisa::qwen::QwenSpeculativeLogits{_host_draft_logits.data(), K, vocab, vocab};
    accept_in.target_logits =
        luisa::qwen::QwenSpeculativeLogits{_host_verify_logits.data(), K + 1u, vocab, vocab};
    accept_in.options = _cfg.sample_options;
    accept_in.round = _round_idx;
    luisa::qwen::QwenSpeculativeResult acc{};
    if (auto s = luisa::qwen::qwen_speculative_accept(accept_in, acc); !s.ok())
    {
        return R::failure(_poison(std::move(s)));
    }
    const uint32_t a = acc.accepted;
    if (a > K)
    {
        return R::failure(_poison(err_internal("acceptance returned accepted > drafted", "qwen_speculative_accept")));
    }
    result.drafted = K;
    result.accepted = a;
    result.emitted_tokens.reserve(a + 1u);
    for (uint32_t j = 0u; j < a; ++j)
    {
        result.emitted_tokens.push_back(_draft_tokens[j]);
    }
    result.emitted_tokens.push_back(acc.bonus);

    // ---- 5. transactional rollback & replay -------------------------------------------
    luisa::Clock rollback_clock;
    rollback_clock.tic();
    if (a < K)
    {
        // Restore the FULL target state (GDN recurrent + conv rings, QSA
        // kv_len/compressed/tail + raw tail, PLE conv ring, PLE host history,
        // pos = pos0), then replay ONLY the a+1 accepted tokens.
        compute::CommandList rcmd{};
        if (auto s = state.restore_snapshot(rcmd, _target_snapshot); !s.ok())
        {
            return R::failure(_poison(std::move(s)));
        }
        engine.stream() << rcmd.commit();
        Qwen4ForwardOptions rfwd;
        rfwd.compute_logits = false;
        rfwd.all_row_logits = false;
        rfwd.capture_pre_final_hidden = true;
        rfwd.out_pre_final_hidden = _replay_hiddens.view();
        rfwd.bench_phase = Qwen4BenchPhase::mtp_rollback;
        rfwd.bench_step_idx = _round_idx;
        if (auto s = engine.forward_tokens(
                luisa::span<const uint32_t>{ _verify_tokens.data(), a + 1u }, rfwd, nullptr
            );
            !s.ok())
        {
            return R::failure(_poison(std::move(s)));
        }
        result.rolled_back = true;
    }
    // MTP QSA: ALWAYS restore the pre-draft snapshot and teacher-force replay
    // the a+1 accepted (token, TRUE target hidden) pairs, so the draft cache
    // never carries stale compressed blocks / raw tails from rejected drafts
    // across any 4-token boundary.
    {
        compute::CommandList mcmd{};
        if (auto s = _draft->restore_snapshot(mcmd); !s.ok())
        {
            return R::failure(_poison(std::move(s)));
        }
        if (!mcmd.empty()) { engine.stream() << mcmd.commit(); }
        for (uint32_t j = 0u; j <= a; ++j)
        {
            const uint32_t tj = (j == 0u) ? _pending_token : _draft_tokens[j - 1u];
            const auto hj =
                (j == 0u) ? _prev_pending_hidden_buf.view() : _verify_hiddens.view(static_cast<size_t>(j - 1u) * SW, SW);
            if (auto s = _draft->step_replay(tj, hj, _mtp_pos + j); !s.ok())
            {
                return R::failure(_poison(std::move(s)));
            }
        }
    }
    // The next round's pending hidden: the replayed row a (a < K, exactly
    // consistent with the replayed target state) or the verify row K (a == K).
    {
        const auto           src = (a < K) ? _replay_hiddens.view(static_cast<size_t>(a) * SW, SW) : _verify_hiddens.view(static_cast<size_t>(a) * SW, SW);
        compute::CommandList pcmd{};
        // Pure device-to-device copy on the same in-order stream: _replay_hiddens
        // / _verify_hiddens are persistent device buffers that the next round
        // only rewrites AFTER this copy on the same stream, so no trailing host
        // synchronize is needed (step_replay's own sync already happened).
        pcmd << _pending_hidden_buf.view().copy_from(src);
        engine.stream() << pcmd.commit();
    }
    result.rollback_ms = rollback_clock.toc();

    // ---- 6. bookkeeping ------------------------------------------------------------------
    _pending_token = acc.bonus;
    _mtp_pos += a + 1u;
    _stats.rounds += 1u;
    _stats.total_drafted += K;
    _stats.total_accepted += a;
    _stats.total_emitted += a + 1u;
    if (a == K)
    {
        _stats.full_accept_rounds += 1u;
    }
    else
    {
        _stats.rollback_rounds += 1u;
    }
    _stats.total_draft_ms += result.draft_ms;
    _stats.total_verify_ms += result.verify_ms;
    _stats.total_rollback_ms += result.rollback_ms;
    QWEN4_BENCH_MTP_ROUND(engine.bench_context(), _round_idx, K, a, result.draft_ms, result.verify_ms, result.rollback_ms);
    _round_idx += 1u;
    return R::success(std::move(result));
}

}// namespace luisa::qwen4
