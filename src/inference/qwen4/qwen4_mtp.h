#pragma once
// Qwen4-35B-A3B engine layer -- toggleable MTP (multi-token prediction)
// speculative decoding with transactional state rollback (Plan 04 / Rule 3).
//
// Qwen4MtpDraft is the one-layer MTP draft block (qwen4_mtp.cpp): it reuses
// the target engine's Qwen4BackendOps (Rule 4: both Qwen4KernelMode::dsl on
// dx / vk / cuda AND Qwen4KernelMode::cuda_nvrtc on cuda run the identical
// pipeline), the target's persistent token_embd / untied lm_head, and the
// checkpoint's mtp.* persistent tensors, and owns its own 1-layer
// Qwen4QsaCache (main KV + compressed index keys + raw tail, snapshotted per
// speculation round). Its routed MoE experts ride the SAME
// ReadOnlyBufferManager budget as the trunk (Rule 1):
// Qwen4WeightStore::acquire_expert_wave(0, /*is_mtp=*/true, wave_ids) with the
// wave's commands submitted BEFORE the ExpertWaveGuard is destroyed, a
// QWEN4_BENCH_OFFLOAD_SAMPLE(is_mtp = true) per wave, and
// record_router_hits(0, true, unique_experts) after the waves.
//
// Qwen4MtpExecutor drives the draft -> verify -> accept -> rollback loop:
//
//   prefill(prompt, first_token_out) resets the engine + the draft, consumes
//   the prompt, captures the last prompt row's pre-final-mixer hidden into
//   _pending_hidden_buf, samples first_token_out and arms the session.
//
//   step_round() (one speculation round, pending = the not-yet-consumed
//   token sampled by the previous round/prefill):
//     1. Snapshot the MTP 1-layer QSA state (at _mtp_pos) and the FULL target
//        sequence state (at pos0 = engine.state()->pos()) -- the complete
//        Plan 04 section 3.2 rollback inventory (GDN recurrent + conv rings,
//        QSA kv_len/compressed/tail bookkeeping + raw tail, PLE conv ring,
//        PLE 2-token host history, position).
//     2. Draft K tokens: draft step j consumes (tok_j, hidden_j) at MTP
//        position _mtp_pos + j (tok_0 = pending, hidden_0 = pending hidden;
//        tok_{j+1} = d_{j+1} sampled from the step's draft logits -- greedy
//        argmax at temperature 0, else qwen_sample keyed by
//        (seed, round_idx, j) -- hidden_{j+1} = the draft's own output hidden)
//        and appends its KV to the draft QSA cache. An optional deterministic
//        test hook (set_draft_override) may rewrite any drafted token/logits.
//     3. Verify: engine.forward_tokens([pending, d_1..d_K]) with all-row
//        logits + all-row pre-final hidden capture (bench phase mtp_verify).
//        A verify failure POISONS the session (_has_session = false).
//     4. Acceptance: luisa::qwen::qwen_speculative_accept over the downloaded
//        rows -> accepted a in [0, K] and the bonus token. NO DOUBLE
//        SAMPLING: emitted = [d_1..d_a, bonus]; the bonus becomes the next
//        round's pending token.
//     5. Transactional rollback & replay:
//        * a == K: the target already consumed exactly the accepted
//          [pending, d_1..d_K]; no target rollback.
//        * a < K: restore the target snapshot (D2D + host scalars, pos = pos0)
//          and replay ONLY the a+1 accepted tokens (bench phase mtp_rollback,
//          no logits, pre-final hidden captured); a restore/replay failure
//          poisons the session.
//        * MTP QSA: ALWAYS restore the draft snapshot (back to _mtp_pos) and
//          teacher-force replay the a+1 accepted (token, TARGET hidden) pairs
//          -- the draft cache therefore never carries stale compressed blocks
//          or raw tails from rejected drafts across ANY 4-token boundary, and
//          sees the exact true target hiddens. _mtp_pos += a + 1.
//     6. The next pending hidden is _replay_hiddens[row a] (a < K) or
//        _verify_hiddens[row K] (a == K); QWEN4_BENCH_MTP_ROUND (B14) is
//        emitted and the Qwen4MtpStats counters advance.
//
//   When pos0 + 1 == max_context (no room for even one draft), step_round
//   degrades to a single non-speculative target step so the last token still
//   emits cleanly up to max_context.
//
// Rule 3 (toggleable, zero-cost disabled): Qwen4MtpExecutor::create fails
// closed (invalid_argument) unless the engine was created with
// enable_mtp == true; Qwen4Engine creation itself fails closed
// (StatusCode::not_found) when enable_mtp == true is requested on a
// checkpoint without mtp.* weights. With enable_mtp == false NO MTP buffers,
// snapshots or executor state exist anywhere.
//
// Rule 5: the executor reports its exact live VRAM footprint through
// Qwen4Engine::set_mtp_state_bytes() at create (and clears it in the
// destructor), so Qwen4Engine::memory_snapshot().vram_mtp_state is accurate.
//
// Failure & poisoning contract (mirrors src/qwen/qwen/mtp_executor.h):
// argument/state validation failures leave everything untouched; a failure
// after the target verify forward started (or inside acceptance / rollback)
// poisons the session so no caller can silently continue on corrupted
// recurrent state; prefill() cleanly re-arms the session. Library code never
// throws and never uses RTTI; ordinary failures are Status values.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/event.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_backend_ops.h"
#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_engine.h"
#include "inference/qwen4/qwen4_qsa_cache.h"
#include "inference/qwen4/qwen4_state.h"
#include "inference/common/sampling.h"// QwenSampleOptions / qwen_sample / qwen_argmax

namespace luisa::qwen4
{

// ---------------------------------------------------------------------------
// NextN/MTP FC input (nextn.eh_proj) -- the CHECKPOINT-EXACT dataflow.
// ---------------------------------------------------------------------------
// Ground truth: the llama.cpp checkout that produced our golden reference for
// the shipped GGUFs, `origin/master` 5f44d5c8e3d3fb5ab9b20ca8cdfa7c8d78875686,
// exported read-only at .kimix_cache/qwen4_golden/llama-src. Its graph_mtp:
//   :329-330  nextn.hnorm = create_tensor(..., { hc_dim }, ...)   // [C*H], flat
//   :642      h_norm = build_norm(h, nextn.hnorm, RMS)  // ONE RMS over the whole row
//   :643      h_norm = reshape_3d(h_norm, n_embd, hc, nt)
//   :646-647  e_norm = build_norm(tok_embd, nextn.enorm, RMS), repeated over hc
//   :651-652  eh_in = concat(e_norm, h_norm, 0); res_hc = eh_proj @ reshape_2d(eh_in, 2H, hc*nt)
// With nextn.eh_proj created as { 2*n_embd, n_embd } (:327) and the "one matmul
// over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns
// each" comment (:650), that is, for EVERY hyper-connection stream c:
//   e_proj         = fc_embedding(H x H) @ e_norm              (identical for all c)
//   h_proj[c]      = fc_hidden(H x H) @ h_norm[c]              (per stream)
//   X_mtp[c*H + d] = h_proj[c*H + d] + e_proj[d]
// where fc_embedding = eh_proj[:, 0:H] and fc_hidden = eh_proj[:, H:2H].
// The pre-qwen4exp canonical manifest instead carried mtp_fc_hidden as
// [H, C*H] ("project the whole flattened hidden once, then replicate the result
// over the streams"). That is a DIFFERENT function whenever the C streams
// differ, and it is what this change replaces.
//
// NOTE: the OLDER checkout at D:/llama_cpp_official (HEAD ab16df399, 2026-11-25)
// has a different nextn.hnorm form ({ n_embd, hc } + reshape_3d before the RMS,
// i.e. per stream). It is NOT what produced our golden and cannot load these
// files (it predates the qwen4 pre-tokenizer), so it is only kept as the tested
// alternate Qwen4MtpHiddenNorm::per_stream -- see qwen4_mtp_hidden_norm().
//
// ref_qwen4_mtp_fc_combine() below is the FP64 CPU twin of the whole step.
[[nodiscard]] Status ref_qwen4_mtp_fc_combine(
    const Qwen4Geometry& g, float eps, Qwen4NormConvention conv,
    luisa::span<const float> hidden_sw, luisa::span<const float> emb,
    luisa::span<const float> hnorm_w, luisa::span<const float> enorm_w,
    luisa::span<const float> fc_embedding, luisa::span<const float> fc_hidden,
    luisa::span<float> x_mtp_out
) noexcept;

// How nextn.hnorm normalizes the flat [C*H] trunk hidden state.
//   * flat (DEFAULT, and what production uses): ONE RMS over the whole C*H row,
//     scaled elementwise by the [C*H] gamma. This is the golden reference:
//     .kimix_cache/qwen4_golden/llama-src/src/models/qwen4exp.cpp:329-330
//     creates nextn.hnorm as { hc_dim } and :642-643 normalizes the flat
//     [hc*n_embd, n_tokens] hidden BEFORE the per-stream eh_proj (the upstream
//     comment says "one RMS over the whole hc*n_embd trunk residual, not per hc
//     stream"). That checkout (origin/master 5f44d5c8e) produced the Q8 golden
//     greedy tokens and the MTP A/B logs under .kimix_cache/qwen4_golden/.
//   * per_stream: ONE RMS per hyper-connection stream over its H dims, scaled by
//     that stream's own [H] slice of the [C*H] gamma. This is what the OLDER
//     checkout (D:/llama_cpp_official HEAD ab16df399) does -- { n_embd, hc } at
//     :322 plus reshape_3d before the RMS at :634 -- and what this engine did
//     before the golden was available. It is NOT the golden's math; it stays
//     implemented (kernel + oracle + tests) as a tested alternate so the choice
//     can be flipped in ONE place.
// Other HC mixer norms (hc_attn_norm, hc_ffn_norm, hc_head_norm, final_hc_norm)
// are per-stream in BOTH revisions.
enum class Qwen4MtpHiddenNorm : uint32_t
{
    per_stream = 0u,
    flat       = 1u,
};
// The variant production uses (see above): flat, matching the golden reference.
inline constexpr Qwen4MtpHiddenNorm        kQwen4MtpHiddenNorm = Qwen4MtpHiddenNorm::flat;
[[nodiscard]] constexpr Qwen4MtpHiddenNorm qwen4_mtp_hidden_norm() noexcept
{
    return kQwen4MtpHiddenNorm;
}

// FP64 CPU twin of the MTP hidden norm for either mode:
//   out[t, c*H + i] = X[t, c*H + i] * inv_rms * (1 + w[c*H + i])
// with inv_rms per (t, c) for per_stream and per t over the whole row for flat.
// w must be [C*H] (the checkpoint's nextn.hnorm); X/out are [T, C*H].
[[nodiscard]] Status ref_qwen4_mtp_hidden_norm(const Qwen4Geometry& g, float eps, Qwen4NormConvention conv, Qwen4MtpHiddenNorm mode, luisa::span<const float> X, luisa::span<const float> w, luisa::span<float> out) noexcept;

// ---------------------------------------------------------------------------
// Configuration / statistics / per-round result.
// ---------------------------------------------------------------------------
struct Qwen4MtpConfig {
    // Number of drafted tokens per round; must be >= 1 and satisfy
    // draft_depth + 1 <= engine.max_prefill_chunk() (the verify chunk has
    // draft_depth + 1 rows and must fit the target activation workspace).
    uint32_t draft_depth{3u};
    // temperature / top_k / top_p / seed shared by the draft sampler and the
    // acceptance engine (temperature == 0 selects the greedy path).
    luisa::qwen::QwenSampleOptions sample_options{};
};

struct Qwen4MtpStats {
    uint64_t rounds{0};
    uint64_t total_drafted{0};
    uint64_t total_accepted{0};
    uint64_t total_emitted{0};// accepted + bonus per round
    uint64_t full_accept_rounds{0};
    uint64_t rollback_rounds{0};
    double total_draft_ms{0.0};
    double total_verify_ms{0.0};
    double total_rollback_ms{0.0};
    [[nodiscard]] double acceptance_rate() const noexcept
    {
        return total_drafted == 0u ? 0.0 : static_cast<double>(total_accepted) / static_cast<double>(total_drafted);
    }
    [[nodiscard]] double tokens_per_round() const noexcept
    {
        return rounds == 0u ? 0.0 : static_cast<double>(total_emitted) / static_cast<double>(rounds);
    }
};

struct Qwen4MtpRoundResult {
    // [d_1 .. d_a, bonus]: the newly generated tokens of this round, size
    // a + 1 in [1, K+1]. The bonus is emitted exactly once (never re-sampled).
    luisa::vector<uint32_t> emitted_tokens;
    uint32_t drafted{0};
    uint32_t accepted{0};
    bool rolled_back{false};
    double draft_ms{0.0};
    double verify_ms{0.0};
    double rollback_ms{0.0};
 // Exact LM-head result D2H bytes for this round's K draft steps. Greedy
 // drafts report 8*K (token_id + nan_flag); stochastic/override drafts report
 // K*vocab*sizeof(float). Router and target-verify traffic are excluded.
 uint64_t draft_result_download_bytes{0};
};

// Deterministic test hook (forced rejection / boundary testing): invoked once
// per draft step AFTER the draft token was sampled from the step's logits.
// `draft_step` is the 0-based step j (producing d_{j+1}); the hook may rewrite
// `draft_token` and (in sampling mode) the `draft_logits` row the acceptance
// engine will treat as the proposal distribution. Plain function pointer +
// opaque context: zero <functional> overhead. nullptr disables the hook.
using Qwen4MtpDraftOverrideFn = void (*)(void* ctx, uint32_t draft_step, uint32_t& draft_token, luisa::span<float> draft_logits);

// ---------------------------------------------------------------------------
// Qwen4MtpDraft: the one-layer MTP draft block. Borrows the engine (weights,
// backend ops, device, stream); owns its 1-layer QSA cache, its QSA snapshot
// and its compact T = 1 activation buffers.
// ---------------------------------------------------------------------------
class Qwen4MtpDraft
{
public:
    struct Deleter {
        void operator()(Qwen4MtpDraft *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4MtpDraft, Deleter>;

    // Fail-closed: requires engine.info().enable_mtp AND every mtp.*
    // persistent tensor present in the weight store (StatusCode::not_found
    // otherwise). Creates the 1-layer Qwen4QsaCache with the engine's
    // max_context and kv_dtype, its snapshot and every T = 1 working buffer; all
    // math runs through Qwen4BackendOps (mtp_fc_combine included), so the draft
    // runs identically in both Qwen4KernelMode realizations.
    [[nodiscard]] static Result<Ptr> create(Qwen4Engine &engine) noexcept;
    ~Qwen4MtpDraft() noexcept = default;
    Qwen4MtpDraft(const Qwen4MtpDraft &) = delete;
    Qwen4MtpDraft &operator=(const Qwen4MtpDraft &) = delete;

    // New-session reset of the 1-layer QSA cache (stream synchronized).
    [[nodiscard]] Status reset(compute::Stream &stream) noexcept;

    // One draft step at MTP position `pos` (must equal qsa_cache().kv_len()).
    // hidden_in_sw is the [1, C*H] pre-final-mixer hidden paired with
    // token_id; out_hidden_sw receives this step's output 4-stream hidden
    // (the next draft step's input); out_logits receives the [vocab] draft
    // distribution (final HC mixer + shared untied lm_head). Records into an
    // internal command list and synchronizes before returning.
    [[nodiscard]] Status step_draft(uint32_t token_id, compute::BufferView<float> hidden_in_sw, uint32_t pos, compute::BufferView<float> out_hidden_sw, luisa::vector<float>& out_logits) noexcept;
    // PR-10B greedy draft step: identical pipeline but the final LM head runs
    // the fused checked argmax and only the 8-byte (token_id, nan_flag) result
    // is downloaded (no full-vocabulary logits D2H). out_result must not carry
    // a NaN flag; a nonzero flag returns invalid_argument (never fabricates a
    // token).
    [[nodiscard]] Status step_draft_greedy(uint32_t token_id, compute::BufferView<float> hidden_in_sw, uint32_t pos, compute::BufferView<float> out_hidden_sw, Qwen4GreedyResult& out_result) noexcept;
    // Teacher-forced replay step: identical trunk/QSA/MoE pipeline but skips
    // the final HC mixer, the LM head and the logits download, and records no
    // out-hidden copy. Used by the executor to rebuild the draft QSA cache
    // over the accepted prefix with the TRUE target hidden states.
    [[nodiscard]] Status step_replay(uint32_t token_id, compute::BufferView<float> hidden_in_sw, uint32_t pos) noexcept;

    // Transactional snapshot of the 1-layer QSA state (raw tail D2D + host
    // bookkeeping scalars). The caller submits `cmd` on the engine stream.
    [[nodiscard]] Status capture_snapshot(compute::CommandList &cmd) noexcept;
    [[nodiscard]] Status restore_snapshot(compute::CommandList &cmd) noexcept;

    [[nodiscard]] uint32_t kv_len() const noexcept;
    // Exact device bytes owned at create: the physical activation backing
    // buffers (the persistent-per-phase owning buffers + the ONE transient
    // _scratch_arena, never the BufferViews aliasing it) + the QSA indexer
    // cache + the QSA snapshot backup; main-KV pages commit lazily and are
    // accounted by the allocator, mirroring the trunk's
    // vram_qsa_kv_committed separation.
    [[nodiscard]] uint64_t vram_bytes() const noexcept { return _vram_bytes; }
    // PR-7A: cumulative compact router-index D2H downloads of the draft (R1
    // must leave this at zero).
    [[nodiscard]] uint64_t router_download_count() const noexcept { return _router_download_count; }
    [[nodiscard]] Qwen4QsaCache &qsa_cache() noexcept { return *_qsa_cache; }
    [[nodiscard]] const Qwen4QsaCache &qsa_cache() const noexcept { return *_qsa_cache; }

private:
    Qwen4MtpDraft() noexcept = default;

    [[nodiscard]] Status _step(compute::CommandList& cmd, uint32_t token_id, compute::BufferView<float> hidden_in_sw, uint32_t pos, compute::BufferView<float> out_hidden_sw, luisa::vector<float>* out_logits, Qwen4GreedyResult* out_greedy = nullptr) noexcept;
    [[nodiscard]] Status _hc_pre_mix(compute::CommandList& cmd, Qwen4TensorRole norm_role, Qwen4TensorRole down_role, Qwen4TensorRole up_role, Qwen4TensorRole inject_role) noexcept;
    // PR-5A: fused single-row HC pre-mix / final mixer via the fused kernels
    // (inject == nullptr selects the no-inject final-mixer form).
    [[nodiscard]] Status _hc_pre_mix_run(compute::CommandList& cmd, compute::BufferView<float> X, const Qwen4PersistentTensor& norm, const Qwen4PersistentTensor& down, const Qwen4PersistentTensor& up, const Qwen4PersistentTensor* inject, compute::BufferView<float> block_in_out, compute::BufferView<float> inj_out) noexcept;
    [[nodiscard]] Status _qsa_block(compute::CommandList &cmd, uint32_t pos) noexcept;
    [[nodiscard]] Status _moe_block(compute::CommandList &cmd) noexcept;
    // packed_gemv for the single-row (M == 1) draft projections.
    // nextn.hnorm on the flat [C*H] trunk hidden in the production mode
    // (qwen4_mtp_hidden_norm(): flat for the golden checkpoint) -- the same
    // value ref_qwen4_mtp_hidden_norm() takes, so host and device agree.
    [[nodiscard]] Status                     _hidden_norm(compute::CommandList& cmd, compute::BufferView<float> hidden_in_sw, const Qwen4PersistentTensor& w) noexcept;
    [[nodiscard]] Status                     _project(compute::CommandList& cmd, compute::BufferView<float> x, const Qwen4PersistentTensor& w, compute::BufferView<float> y, uint32_t N, uint32_t K) noexcept;
    // PR-4B: single-row projection + HC inject epilogue (packed_gemv_hc_inject).
    [[nodiscard]] Status                     _project_hc_inject(compute::CommandList& cmd, compute::BufferView<float> x, const Qwen4PersistentTensor& w, compute::BufferView<float> inj, compute::BufferView<float> X_inout, uint32_t N, uint32_t K, uint32_t C) noexcept;
    [[nodiscard]] Status _need(Qwen4TensorRole role, const Qwen4PersistentTensor *&out) const noexcept;
    [[nodiscard]] compute::BufferView<float> _scales_or_dummy(
        const Qwen4PersistentTensor& t
    ) const noexcept;
    [[nodiscard]] compute::BufferView<float> _view_or_dummy(
        compute::BufferView<float> v
    ) const noexcept;

    // ---- borrowed engine context ---------------------------------------------
    Qwen4Engine *_engine{nullptr};
    Qwen4BackendOps *_ops{nullptr};// == engine.backend_ops() (Rule 4)
    uint32_t _max_context{0};
    // QSA scratch geometry (same formulas as the engine).
    uint32_t _qsa_row_stride{0};
    uint32_t _qsa_max_selected{0};
    uint32_t _qsa_score_stride{0};

    // ---- owned state -----------------------------------------------------------
    Qwen4QsaCache::Ptr _qsa_cache{};
    Qwen4QsaSnapshot _qsa_snapshot{};

    // ---- T = 1 activation buffers ----------------------------------------------
    // Persistent-across-phase buffers each own their device storage; every
    // phase-disjoint transient activation is packed into the single
    // _scratch_arena below and reached through a 64-float (256-byte) aligned
    // BufferView of it, so a draft/replay step never allocates device memory and
    // never fragments the heap, while two simultaneously live phases can never
    // alias (stages that DO reuse an offset are temporally disjoint on the
    // in-order stream; see the comments below).
    compute::Buffer<float> _dummy_f32{};       // [1] dummy scale/residual staging
    compute::Buffer<float> _x_mtp_buf{};       // [1, C*H] residual stream (F/A/Q/M)
    compute::Buffer<float> _block_in_buf{};    // [1, H] block input (F/A/Q/M)
    compute::Buffer<float> _block_out_buf{};   // [1, H] block output (F/A/Q/M)
    compute::Buffer<float> _hc_inj_buf{};      // [1, C] HC inject gates (F/A/Q/M)
    compute::Buffer<float> _logits_dev{};      // [1, vocab] draft logits
    // PR-10B: fused greedy draft LM-head scratch (one tile per 64 logits) and
    // the 8-byte (token_id, nan_flag) result buffers.
    compute::Buffer<float> _greedy_cand_v{};
    compute::Buffer<uint32_t> _greedy_cand_i{};
    compute::Buffer<uint32_t> _greedy_cand_n{};
    compute::Buffer<uint32_t> _greedy_id_dev{};
    compute::Buffer<uint32_t> _greedy_nan_dev{};
    uint32_t _greedy_cand_tiles{0u};
    compute::Buffer<float> _scratch_arena{};   // ONE arena for all transients below
    // Phase F (FC input prep).
    compute::BufferView<uint32_t> _tok_dev{};   // [1]
    compute::BufferView<float> _emb_buf{};      // [1, H]
    compute::BufferView<float> _emb_norm_buf{}; // [1, H]
    compute::BufferView<float> _h_norm_buf{};   // [1, C*H]
    compute::BufferView<float>    _fc_h_buf{};     // [1, C*H] (fc_hidden applied per stream)
    compute::BufferView<float>    _fc_e_buf{};     // [1, H] (fc_embedding applied once, broadcast over the streams)
    // Phase A (HC pre-mix & final mixer).
    compute::BufferView<float> _norm_x_buf{};     // [1, C*H]
    compute::BufferView<float> _hc_r_buf{};       // [1, B]
    compute::BufferView<float> _hc_up_buf{};      // [1, C*H]
    compute::BufferView<float> _hc_inj_raw_buf{}; // [1, C]
    compute::BufferView<float> _final_h_buf{};    // [1, H]
    // Phase Q (QSA, T = 1) -- persistent Q state, read by the later stages.
    compute::BufferView<float> _qsa_q_buf{};         // [1, q_dim]
    compute::BufferView<float> _qsa_gate_buf{};      // [1, q_dim]
    compute::BufferView<float> _qsa_v_in_buf{};      // [1, kv_dim]
    compute::BufferView<float> _qsa_k_rot_buf{};     // [1, kv_dim]
    compute::BufferView<float> _qsa_idx_q_buf{};     // [1, idx_q_heads*idx_head_dim]
    compute::BufferView<float> _qsa_idx_raw_k_buf{}; // [1, idx_head_dim]
    // Phase Q stage Q1 (projection scratch; dead before stage Q2 starts).
    compute::BufferView<float> _qsa_q_gate_buf{};  // [1, 2*q_dim]
    compute::BufferView<float> _qsa_k_raw_buf{};   // [1, kv_dim]
    compute::BufferView<float> _qsa_idx_qk_buf{};  // [1, idx_dim]
    // Phase Q stage Q2 (SAME arena offset as stage Q1).
    compute::BufferView<float> _qsa_scores_scratch{};// [1, score_stride]
    compute::BufferView<int> _qsa_selected_buf{};    // [1, row_stride]
    compute::BufferView<float> _qsa_attn_out{};      // [1, q_dim]
    // Phase M (MoE, T = 1) -- persistent M state, read after the wave loop.
    compute::BufferView<float> _router_weights{};    // [1, K]
    compute::BufferView<float> _shared_out{};        // [1, H]
    compute::BufferView<float> _shared_gate_logit{}; // [1, 1]
    // Phase M stage M1 (router + shared expert; dead before the waves start).
    compute::BufferView<float> _router_logits{};     // [1, E]
    compute::BufferView<uint32_t> _router_indices{}; // [1, K]
    compute::BufferView<float> _shared_gate_buf{};   // [1, Is]
    compute::BufferView<float> _shared_up_buf{};     // [1, Is]
    compute::BufferView<float> _shared_act_buf{};    // [1, Is]
    // Phase M stage M2 (SAME arena offset as stage M1).
    compute::BufferView<float> _moe_x_grouped{};      // [K, H]
    compute::BufferView<float> _moe_y_grouped{};      // [K, H]
    compute::BufferView<float> _moe_slot_outs{};      // [1, K, H]
    compute::BufferView<float> _moe_gate_up_scratch{};// [K, 2I]
    compute::BufferView<float> _moe_act_scratch{};    // [K, I]
    compute::BufferView<uint32_t> _wave_token_perm_dev{}; // [K]
    compute::BufferView<uint32_t> _wave_slot_ids_dev{};   // [K]
    // PR-6A grouped MoE scratch (aliased into stage M2, C10).
    compute::BufferView<float> _moe_grouped_act{};        // [K, I]
    compute::BufferView<uint32_t> _wave_ids_dev{};        // [K]

    // PR-7B router copy event (R2 only) + cumulative router download count.
    compute::Event _router_copy_event{};
    uint64_t _router_download_count{0};
    // ---- host staging (outlives every queued command) --------------------------
    uint32_t _host_token{0};
    luisa::vector<uint32_t> _host_router_indices; // [K]
    luisa::vector<uint32_t> _host_wave_token_perm;
    luisa::vector<uint32_t> _host_wave_slot_ids;
    // Per-step MoE regrouping scratch, hoisted so a draft/replay step performs
    // ZERO host allocations (_host_expert_counts is explicitly cleared, the
    // luisa::vector_resize sizing does not zero-initialize).
    luisa::vector<uint32_t> _host_expert_counts;   // [E]
    luisa::vector<uint32_t> _host_unique_experts;  // capacity E
    luisa::vector<uint32_t> _host_expert_offset;   // capacity E (per wave)
    luisa::vector<uint32_t> _host_wave_ids;        // capacity K (grouped wave filter)

    uint64_t _vram_bytes{0};
};

// ---------------------------------------------------------------------------
// Qwen4MtpExecutor: owns the draft and the transactional snapshots, drives
// the round lifecycle. Borrows the engine (must outlive the executor).
// ---------------------------------------------------------------------------
class Qwen4MtpExecutor
{
public:
    struct Deleter {
        void operator()(Qwen4MtpExecutor *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4MtpExecutor, Deleter>;

    // Fail-closed: StatusCode::invalid_argument when
    // !engine.info().enable_mtp (Rule 3), when cfg.draft_depth == 0 or
    // draft_depth + 1 > engine.max_prefill_chunk(), or when the sample
    // options are invalid. Allocates the draft, the target state snapshot,
    // the pending/verify/replay hidden buffers, computes the exact total MTP
    // VRAM footprint (draft + snapshot + scratch) and reports it through
    // engine.set_mtp_state_bytes().
    [[nodiscard]] static Result<Ptr> create(Qwen4Engine &engine, const Qwen4MtpConfig &cfg) noexcept;
    // Clears the engine's MTP VRAM accounting (engine.set_mtp_state_bytes(0)).
    ~Qwen4MtpExecutor() noexcept;
    Qwen4MtpExecutor(const Qwen4MtpExecutor &) = delete;
    Qwen4MtpExecutor &operator=(const Qwen4MtpExecutor &) = delete;

    // Reset the engine + draft, clear the statistics, consume the prompt,
    // capture the last prompt row's pre-final hidden and sample
    // first_token_out (the round-0 pending token). The prefill forward itself
    // is host-synchronized (it returns the prompt logits); the trailing
    // pending-hidden capture is a pure device-to-device copy that stays
    // enqueued on the in-order engine stream (no extra pipeline drain).
    [[nodiscard]] Status prefill(luisa::span<const uint32_t> prompt_tokens, uint32_t& first_token_out) noexcept;
    // One draft -> verify -> accept -> rollback round (see the file contract).
    // Fails closed (invalid_argument) without a live session -- including
    // after the session was poisoned -- and when the context is exhausted.
    [[nodiscard]] Result<Qwen4MtpRoundResult> step_round() noexcept;

    // Deterministic test hook (see Qwen4MtpDraftOverrideFn). Pass nullptr to
    // clear. Never called outside step_round()'s draft loop.
    void set_draft_override(Qwen4MtpDraftOverrideFn fn, void* ctx) noexcept
    {
        _override_fn = fn;
        _override_ctx = ctx;
    }

    [[nodiscard]] bool has_session() const noexcept { return _has_session; }
    [[nodiscard]] const Qwen4MtpStats &stats() const noexcept { return _stats; }
    [[nodiscard]] uint32_t mtp_pos() const noexcept { return _mtp_pos; }
    [[nodiscard]] uint32_t pending_token() const noexcept { return _pending_token; }
    [[nodiscard]] uint64_t vram_bytes() const noexcept { return _vram_bytes; }
    [[nodiscard]] Qwen4MtpDraft *draft() noexcept { return _draft.get(); }
    [[nodiscard]] const Qwen4MtpDraft *draft() const noexcept { return _draft.get(); }

private:
    Qwen4MtpExecutor(Qwen4Engine& engine) noexcept
        : _engine(engine)
    {
    }

    // Clears _has_session and returns the error (the poisoning contract).
    [[nodiscard]] Status _poison(Status s) noexcept;

    Qwen4Engine &_engine;
    Qwen4MtpConfig _cfg{};

    // ---- owned children / snapshots --------------------------------------------
    Qwen4MtpDraft::Ptr _draft{};
    Qwen4StateSnapshot _target_snapshot{};

    // ---- device scratch ----------------------------------------------------------
    compute::Buffer<float> _pending_hidden_buf{};     // [C*H]
    compute::Buffer<float> _prev_pending_hidden_buf{};// [C*H]
    compute::Buffer<float> _draft_chain_buf{};        // [C*H]
    compute::Buffer<float> _verify_hiddens{};         // [(K+1), C*H]
    compute::Buffer<float> _replay_hiddens{};         // [(K+1), C*H]
    compute::Buffer<float> _prefill_hidden_scratch{}; // [max_prefill_chunk, C*H]

    // ---- host staging ------------------------------------------------------------
    luisa::vector<uint32_t> _draft_tokens;      // [K]
    Qwen4GreedyResult _draft_greedy_result{};   // PR-10B greedy draft step result
    luisa::vector<uint32_t> _verify_tokens;     // [K+1]
    luisa::vector<float> _draft_step_logits;    // [vocab] (current step)
    luisa::vector<float> _host_draft_logits;    // [K, vocab]
    luisa::vector<float> _host_verify_logits;   // [(K+1), vocab]

    // ---- session / statistics ------------------------------------------------------
    bool _has_session{false};
    uint32_t _pending_token{0};
    uint32_t _mtp_pos{0};
    uint64_t _round_idx{0};
    Qwen4MtpStats _stats{};
    Qwen4MtpDraftOverrideFn _override_fn{nullptr};
    void *_override_ctx{nullptr};
    uint64_t _vram_bytes{0};
};

}// namespace luisa::qwen4
