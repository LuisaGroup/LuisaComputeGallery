// Qwen3.5-4B general speculative-decoding executor -- implementation. See
// speculative_executor.h for the session/failure contract. This file only
// drives the QwenDslEngine friend API, the pure-host acceptance engine
// (qwen/speculative.h) and the pure-host n-gram proposer; it defines no
// kernels of its own.
#include "inference/qwen3_5/speculative_executor.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include <luisa/core/stl/format.h>

namespace luisa::qwen {

using compute::Buffer;
using compute::Device;
using compute::Stream;
namespace d = luisa::qwen::dsl;

namespace {

[[nodiscard]] Status err(StatusCode code, luisa::string msg, luisa::string detail = {}) {
    return Status::error(code, std::move(msg), std::move(detail));
}
[[nodiscard]] Status invalid(luisa::string msg, luisa::string detail = {}) {
    return err(StatusCode::invalid_argument, std::move(msg), std::move(detail));
}

// One D2D snapshot buffer per source buffer (same helper shape as the MTP
// executor): the copy is recorded by the caller into its own batch, so a
// snapshot always observes the state the NEXT command would have changed.
[[nodiscard]] Status alloc_snapshots(Device &device, const luisa::vector<Buffer<float>> &src,
                                     luisa::vector<Buffer<float>> &dst, const char *what,
                                     uint64_t &bytes) {
    dst.reserve(src.size());
    for (const auto &b : src) {
        auto s = device.create_buffer<float>(static_cast<size_t>(b.size()));
        if (!s) { return err(StatusCode::out_of_memory, luisa::string{what} + " allocation failed"); }
        bytes += b.size() * 4u;
        dst.push_back(std::move(s));
    }
    return Status::success();
}

}// namespace

// ---------------------------------------------------------------------------
// n-gram / prompt-lookup proposal (pure host)
// ---------------------------------------------------------------------------
[[nodiscard]] Status validate_qwen_ngram_draft_config(const QwenNgramDraftConfig &cfg) noexcept {
    if (cfg.ngram_min < 1u) {
        return invalid("ngram_min must be >= 1 (a 0-gram suffix has no continuation)",
                       "ngram_min");
    }
    if (cfg.ngram_max < cfg.ngram_min) {
        return invalid(luisa::format("ngram_max ({}) must be >= ngram_min ({})",
                                     cfg.ngram_max, cfg.ngram_min),
                       "ngram_max");
    }
    if (cfg.max_draft < 1u || cfg.max_draft > kQwenSpeculativeMaxDraftDepth) {
        return invalid(luisa::format("max_draft ({}) must be in [1, {}] "
                                     "(the verify chunk is k+1 rows)",
                                     cfg.max_draft, kQwenSpeculativeMaxDraftDepth),
                       "max_draft");
    }
    return Status::success();
}

[[nodiscard]] luisa::vector<uint32_t> qwen_ngram_propose(
    luisa::span<const uint32_t> consumed_history, uint32_t pending_token,
    const QwenNgramDraftConfig &cfg) {
    luisa::vector<uint32_t> proposal;
    if (!validate_qwen_ngram_draft_config(cfg).ok()) { return proposal; }
    // Logical sequence seq = [consumed_history..., pending_token]; it is
    // INDEXED, never copied, so a round costs O(L * ngram_max) comparisons and
    // no allocation on the miss path.
    const uint64_t L = consumed_history.size();// last valid consumed index
    const uint64_t N = L + 1u;                 // seq length, last index == L
    const auto seq_at = [&](uint64_t i) noexcept -> uint32_t {
        return i < L ? consumed_history[static_cast<size_t>(i)] : pending_token;
    };
    const uint64_t n_max = std::min<uint64_t>(cfg.ngram_max, N);
    // Longest suffix first, so a longer match always beats a shorter one.
    for (uint64_t n = n_max; n >= cfg.ngram_min; n--) {
        // The suffix is seq[N-n .. L]; a match at `start` needs a continuation
        // inside seq, i.e. start + n <= L  <=>  start <= L - n. The search runs
        // from the MOST RECENT possible occurrence downwards.
        if (n > L) { continue; }// no room for an occurrence before the suffix
        const uint64_t first = N - n;// first suffix index
        for (uint64_t start_plus_one = L - n + 1u; start_plus_one-- > 0u;) {
            const uint64_t start = start_plus_one;
            bool equal = true;
            for (uint64_t j = 0; j < n; j++) {
                if (seq_at(start + j) != seq_at(first + j)) {
                    equal = false;
                    break;
                }
            }
            if (!equal) { continue; }
            // Continuation tokens [start+n, L]; `start + n <= L` guarantees at
            // least one, and the clamp never reads past L.
            const uint64_t avail = N - (start + n);
            const uint64_t count = std::min<uint64_t>(cfg.max_draft, avail);
            proposal.reserve(static_cast<size_t>(count));
            for (uint64_t j = 0; j < count; j++) {
                proposal.push_back(seq_at(start + n + j));
            }
            return proposal;
        }
    }
    return proposal;// no match -> 0-draft fallback step
}

// ---------------------------------------------------------------------------
// Drafter 1: n-gram (pure host)
// ---------------------------------------------------------------------------
[[nodiscard]] Result<QwenDraftSourcePtr> QwenNgramDrafter::create(const QwenNgramDraftConfig &cfg) {
    using R = Result<QwenDraftSourcePtr>;
    if (auto s = validate_qwen_ngram_draft_config(cfg); !s.ok()) { return R::failure(s); }
    // Allocate with Luisa's allocator; QwenDraftSourceDeleter frees with the
    // same allocator (the object is destroyed through the virtual destructor).
    auto *raw = ::new (luisa::allocate_with_allocator<QwenNgramDrafter>()) QwenNgramDrafter{};
    raw->_cfg = cfg;
    return R::success(QwenDraftSourcePtr{raw});
}

[[nodiscard]] Status QwenNgramDrafter::reset(Stream &stream) {
    (void)stream;// the n-gram drafter keeps no session state
    return Status::success();
}

[[nodiscard]] Status QwenNgramDrafter::prefill(Stream &stream,
                                               luisa::span<const uint32_t> prompt_tokens) {
    (void)stream;
    (void)prompt_tokens;// the caller owns the consumed history; nothing to mirror
    return Status::success();
}

[[nodiscard]] Status QwenNgramDrafter::propose(Stream &stream, uint32_t pending_token,
                                               luisa::span<const uint32_t> consumed_history,
                                               uint32_t max_draft,
                                               const QwenSampleOptions &sample, uint64_t round,
                                               luisa::vector<uint32_t> &draft_tokens_out,
                                               luisa::vector<float> &draft_logits_out) {
    (void)stream;
    (void)round;// the lookup is deterministic: no draw identity is involved
    draft_tokens_out.clear();
    draft_logits_out.clear();
    // Prompt lookup is a GREEDY drafter: the acceptance engine would need the
    // distribution each draft was drawn from, and a lookup proposal has none.
    // Fail closed instead of silently drafting greedily under a temperature.
    if (sample.temperature > 0.0f) {
        return err(StatusCode::unsupported,
                   "n-gram lookup drafter supports greedy decoding (temperature == 0) only");
    }
    if (auto s = validate_qwen_sample_options(sample); !s.ok()) { return s; }
    if (max_draft < 1u) { return invalid("max_draft must be >= 1"); }
    QwenNgramDraftConfig cfg = _cfg;
    cfg.max_draft = std::min(cfg.max_draft, max_draft);
    draft_tokens_out = qwen_ngram_propose(consumed_history, pending_token, cfg);
    return Status::success();
}

[[nodiscard]] Status QwenNgramDrafter::commit(Stream &stream,
                                              luisa::span<const uint32_t> emitted_tokens,
                                              uint32_t accepted_drafts, uint32_t drafted_count) {
    (void)stream;
    (void)emitted_tokens;
    (void)accepted_drafts;
    (void)drafted_count;// stateless: the next propose() reads the caller's history
    return Status::success();
}

// ---------------------------------------------------------------------------
// Drafter 2: standalone draft model
// ---------------------------------------------------------------------------
[[nodiscard]] Result<QwenDraftSourcePtr> QwenModelDrafter::create(
    Device &device, Stream &stream, const Qwen35Model &draft_model,
    const QwenDeviceWeights &draft_weights, const QwenEngineOptions &draft_options,
    uint32_t target_vocab, uint32_t max_draft_depth) {
    using R = Result<QwenDraftSourcePtr>;
    if (!device) { return R::failure(invalid("invalid device")); }
    if (max_draft_depth == 0u || max_draft_depth > kQwenSpeculativeMaxDraftDepth) {
        return R::failure(invalid(luisa::format("max_draft_depth must be in [1, {}]",
                                                kQwenSpeculativeMaxDraftDepth),
                                  "max_draft_depth"));
    }
    if (target_vocab == 0u) { return R::failure(invalid("target_vocab must be >= 1", "target_vocab")); }
    const auto &g = draft_model.config().geometry;
    // One token vocabulary: the draft proposes ids the target must be able to
    // verify, so a different vocabulary cannot be remapped or approximated.
    if (g.vocab != static_cast<uint64_t>(target_vocab)) {
        return R::failure(invalid(luisa::format("draft model vocabulary ({}) differs from the "
                                                "target vocabulary ({})",
                                                g.vocab, target_vocab),
                                  "target_vocab"));
    }
    if (draft_options.max_context == 0u || draft_options.max_context > g.context_length) {
        return R::failure(invalid("max_context must be in [1, model context_length]"));
    }
    if (draft_options.prefill_chunk == 0u) {
        return R::failure(invalid("prefill_chunk must be >= 1"));
    }
    // The draft always runs the DSL executor. Its own prefill is a plain
    // chunked forward, so it needs room for max_draft_depth+1 rows per chunk.
    QwenEngineOptions forced = draft_options;
    forced.kernel = QwenKernelKind::dsl;
    forced.prefill_chunk = std::max(forced.prefill_chunk, max_draft_depth + 1u);
    forced.dsl_cuda_graph = false;
    forced.prefix_cache_reuse = false;
    auto draft = QwenDslEngine::create(device, stream, draft_model, draft_weights, forced);
    if (!draft.ok()) { return R::failure(draft.status); }

    auto *raw = ::new (luisa::allocate_with_allocator<QwenModelDrafter>()) QwenModelDrafter{};
    QwenDraftSourcePtr handle{raw};
    auto &drafter = *raw;
    drafter._device = device;
    drafter._max_draft_depth = max_draft_depth;
    drafter._draft = std::move(*draft.value);

    auto *e = drafter.dsl_draft();
    if (auto s = alloc_snapshots(device, e->_gdn_states, drafter._gdn_state_snaps,
                                 "draft gdn state snapshot", drafter._snapshot_bytes);
        !s.ok()) {
        return R::failure(s);
    }
    if (auto s = alloc_snapshots(device, e->_gdn_rings, drafter._gdn_ring_snaps,
                                 "draft gdn ring snapshot", drafter._snapshot_bytes);
        !s.ok()) {
        return R::failure(s);
    }
    if (e->_kv_fp8_append) {
        // The online-scale FP8 append rewrites a whole 64-position block
        // whenever its maximum grows, so a rewind must put back the scales its
        // codes were written with (never just the codes).
        const auto scales = e->_kv_cache.scales_per_region();
        drafter._kv_k_scale_snaps.resize(e->_full_slot.size());
        drafter._kv_v_scale_snaps.resize(e->_full_slot.size());
        for (size_t i = 0; i < e->_full_slot.size(); i++) {
            if (e->_full_slot[i] == UINT32_MAX || scales == 0u) { continue; }
            auto k = device.create_buffer<float>(scales);
            auto v = device.create_buffer<float>(scales);
            if (!k || !v) {
                return R::failure(err(StatusCode::out_of_memory,
                                      "draft KV scale snapshot allocation failed"));
            }
            drafter._snapshot_bytes += 2u * static_cast<uint64_t>(scales) * 4u;
            drafter._kv_k_scale_snaps[i] = std::move(k);
            drafter._kv_v_scale_snaps[i] = std::move(v);
        }
    }
    drafter._info = e->info();
    drafter._info_valid = true;
    return R::success(std::move(handle));
}

void QwenModelDrafter::record_snapshot(QwenCommandBatch &batch) {
    auto *e = dsl_draft();
    if (e == nullptr) { return; }
    for (size_t i = 0; i < _gdn_state_snaps.size() && i < e->_gdn_states.size(); i++) {
        batch << _gdn_state_snaps[i].view().copy_from(e->_gdn_states[i].view());
    }
    for (size_t i = 0; i < _gdn_ring_snaps.size() && i < e->_gdn_rings.size(); i++) {
        batch << _gdn_ring_snaps[i].view().copy_from(e->_gdn_rings[i].view());
    }
    for (size_t i = 0; i < _kv_k_scale_snaps.size() && i < e->_full_slot.size(); i++) {
        if (!_kv_k_scale_snaps[i] || !_kv_v_scale_snaps[i]) { continue; }
        const auto slot = e->_full_slot[i];
        if (slot == UINT32_MAX) { continue; }
        batch << _kv_k_scale_snaps[i].view().copy_from(e->_kv_cache.k_scale_view(slot))
              << _kv_v_scale_snaps[i].view().copy_from(e->_kv_cache.v_scale_view(slot));
    }
}

void QwenModelDrafter::record_restore(QwenCommandBatch &batch) {
    auto *e = dsl_draft();
    if (e == nullptr) { return; }
    for (size_t i = 0; i < _gdn_state_snaps.size() && i < e->_gdn_states.size(); i++) {
        batch << e->_gdn_states[i].view().copy_from(_gdn_state_snaps[i].view());
    }
    for (size_t i = 0; i < _gdn_ring_snaps.size() && i < e->_gdn_rings.size(); i++) {
        batch << e->_gdn_rings[i].view().copy_from(_gdn_ring_snaps[i].view());
    }
    for (size_t i = 0; i < _kv_k_scale_snaps.size() && i < e->_full_slot.size(); i++) {
        if (!_kv_k_scale_snaps[i] || !_kv_v_scale_snaps[i]) { continue; }
        const auto slot = e->_full_slot[i];
        if (slot == UINT32_MAX) { continue; }
        batch << e->_kv_cache.k_scale_view(slot).copy_from(_kv_k_scale_snaps[i].view())
              << e->_kv_cache.v_scale_view(slot).copy_from(_kv_v_scale_snaps[i].view());
    }
}

[[nodiscard]] Status QwenModelDrafter::reset(Stream &stream) {
    _last_proposed.clear();
    _pre_propose_pos = 0u;
    if (_draft == nullptr) { return err(StatusCode::internal_error, "drafter has no draft engine"); }
    if (auto s = _draft->reset(stream); !s.ok()) { return s; }
    _info = dsl_draft()->info();
    _info_valid = true;
    return Status::success();
}

[[nodiscard]] Status QwenModelDrafter::prefill(Stream &stream,
                                               luisa::span<const uint32_t> prompt_tokens) {
    auto *e = dsl_draft();
    if (e == nullptr) { return err(StatusCode::internal_error, "drafter has no draft engine"); }
    _last_proposed.clear();
    // The logits are only a scratch target for decode(); the prefill result is
    // not used (the target owns the session distribution).
    if (auto s = _draft->prefill(stream, prompt_tokens, _step_logits); !s.ok()) { return s; }
    _pre_propose_pos = e->_position;
    _info = e->info();
    _info_valid = true;
    return Status::success();
}

[[nodiscard]] Status QwenModelDrafter::propose(Stream &stream, uint32_t pending_token,
                                               luisa::span<const uint32_t> consumed_history,
                                               uint32_t max_draft,
                                               const QwenSampleOptions &sample, uint64_t round,
                                               luisa::vector<uint32_t> &draft_tokens_out,
                                               luisa::vector<float> &draft_logits_out) {
    draft_tokens_out.clear();
    draft_logits_out.clear();
    _last_proposed.clear();
    auto *e = dsl_draft();
    if (e == nullptr) { return err(StatusCode::internal_error, "drafter has no draft engine"); }
    if (!e->_has_session) { return invalid("draft propose requires a prior nonempty prefill"); }
    if (pending_token >= e->_cfg.vocab) {
        return invalid("pending token id out of vocabulary range");
    }
    if (consumed_history.size() != static_cast<size_t>(e->_position)) {
        return invalid("host consumed-token mirror is out of sync with the draft position");
    }
    if (max_draft < 1u) { return invalid("max_draft must be >= 1"); }
    if (auto s = validate_qwen_sample_options(sample); !s.ok()) { return s; }
    const uint32_t room = e->_position < e->_max_context ? e->_max_context - e->_position : 0u;
    const uint32_t k = std::min(std::min(max_draft, _max_draft_depth), room);
    if (k == 0u) { return Status::success(); }// 0-draft fallback step

    // Snapshot BEFORE the first draft step: a partial accept rewinds to it.
    {
        auto batch = QwenCommandBatch{stream, e->_benchmark ? &e->_report : nullptr,
                                      QwenBenchmarkPhase::decode, e->_position, k};
        batch.annotate("spec.draft_snapshot");
        record_snapshot(batch);
        batch.flush(false);
    }
    _pre_propose_pos = e->_position;
    draft_tokens_out.reserve(k);
    if (sample.temperature > 0.0f) {
        draft_logits_out.reserve(static_cast<size_t>(k) * e->_cfg.vocab);
    }
    for (uint32_t j = 0; j < k; j++) {
        const uint32_t tok_in = j == 0u ? pending_token : draft_tokens_out[j - 1u];
        // decode() consumes tok_in at the current draft position and advances
        // the draft position by one, so after k steps the draft has consumed
        // exactly [pending, d_1..d_{k-1}].
        if (auto s = _draft->decode(stream, tok_in, _step_logits); !s.ok()) { return s; }
        luisa::span<const float> row{_step_logits.data(), _step_logits.size()};
        uint32_t id = 0u;
        if (sample.temperature == 0.0f) {
            auto pick = qwen_argmax(row);
            if (!pick.ok()) {
                e->_has_session = false;
                return pick.status;
            }
            id = *pick.value;
        } else {
            // Same draw identity and the same temperature-scaled softmax as the
            // acceptance engine (qwen/speculative.h); the row is kept so the
            // target can compute the exact acceptance ratio q(d).
            const double u = qwen_speculative_uniform(sample.seed, round, j,
                                                      kQwenNextnDraftDrawTag);
            if (auto s = qwen_categorical_sample(row, sample.temperature, u, id); !s.ok()) {
                e->_has_session = false;
                return s;
            }
            draft_logits_out.insert(draft_logits_out.end(), _step_logits.begin(),
                                    _step_logits.end());
        }
        draft_tokens_out.push_back(id);
        _last_proposed.push_back(id);
    }
    _info = e->info();
    _info_valid = true;
    return Status::success();
}

[[nodiscard]] Status QwenModelDrafter::commit(Stream &stream,
                                              luisa::span<const uint32_t> emitted_tokens,
                                              uint32_t accepted_drafts, uint32_t drafted_count) {
    auto *e = dsl_draft();
    if (e == nullptr) { return err(StatusCode::internal_error, "drafter has no draft engine"); }
    if (!e->_has_session) { return invalid("draft commit requires a live draft session"); }
    const uint32_t k = drafted_count;
    const uint32_t a = accepted_drafts;
    if (a > k) { return invalid("accepted_drafts must be <= drafted_count"); }
    if (k > _max_draft_depth) { return invalid("drafted_count exceeds the configured draft depth"); }
    if (emitted_tokens.size() != static_cast<size_t>(a) + 1u) {
        return invalid("the emitted token prefix must hold accepted_drafts + 1 ids");
    }
    for (const uint32_t id : emitted_tokens) {
        if (id >= e->_cfg.vocab) { return invalid("emitted token id out of vocabulary range"); }
    }
    const auto sync_info = [this, e] {
        _info = e->info();
        _info_valid = true;
    };
    // The draft cannot consume another token once its OWN context is full (the
    // target is then at its limit too, so no further round can run): drop the
    // draft session instead of failing a step the target already committed.
    const auto consume_one = [&](uint32_t id) -> Status {
        if (e->_position >= e->_max_context) {
            e->_has_session = false;
            return Status::success();
        }
        return _draft->decode(stream, id, _step_logits);
    };
    if (k == 0u) {
        // Case 1: no draft step ran, so the draft still sits at the pending
        // token and must consume it now.
        if (e->_position != _pre_propose_pos) {
            return invalid("draft position drifted without a proposal");
        }
        if (auto s = consume_one(emitted_tokens[0]); !s.ok()) { return s; }
        _pre_propose_pos = e->_position;
        sync_info();
        return Status::success();
    }
    if (e->_position != _pre_propose_pos + k) {
        return invalid("draft position does not match the proposal's consumed prefix");
    }
    if (a + 1u == k) {
        // Case 2: the draft already consumed exactly the emitted prefix.
        _pre_propose_pos = e->_position;
        sync_info();
        return Status::success();
    }
    if (a == k) {
        // Case 3: every draft was accepted; only the bonus token is left, and
        // it is exactly the token the target verified as row k.
        if (auto s = consume_one(emitted_tokens[k]); !s.ok()) { return s; }
        _pre_propose_pos = e->_position;
        sync_info();
        return Status::success();
    }
    // Case 4: partial accept. The draft consumed k tokens but must logically
    // hold only the emitted prefix, so restore the D2D snapshots and replay
    // emitted_tokens[0..a] (a + 1 rows) at the pre-proposal position. Reaching
    // here implies a < k, hence a + 1 <= k.
    {
        auto replay = QwenCommandBatch{stream, e->_benchmark ? &e->_report : nullptr,
                                       QwenBenchmarkPhase::decode, _pre_propose_pos, a + 1u};
        replay.annotate("spec.draft_restore");
        record_restore(replay);
        e->_staged = 0;
        if (auto s = e->stage_ids(replay, luisa::span<const uint32_t>{emitted_tokens.data(), a + 1u});
            !s.ok()) {
            e->_has_session = false;
            return s;
        }
        // Always replay 1..7 rows on the exact recurrence (never chunk-64 WY/UT).
        e->_gdn_wy_ut_active = false;
        if (auto s = e->forward_chunk(stream, replay, a + 1u, _pre_propose_pos); !s.ok()) {
            e->_has_session = false;
            return s;
        }
        replay.flush(false);
        // Nothing host-side depends on the replay, but the position update
        // below must not describe commands that are still being recorded.
        stream.synchronize();
    }
    e->_position = _pre_propose_pos + a + 1u;
    e->_dev_state_synced = false;
    e->_greedy_next_valid = false;
    e->_has_session = true;
    _pre_propose_pos = e->_position;
    sync_info();
    return Status::success();
}

// ---------------------------------------------------------------------------
// QwenSpeculativeExecutor: create
// ---------------------------------------------------------------------------
[[nodiscard]] Result<QwenSpeculativeExecutor::Ptr> QwenSpeculativeExecutor::create(
    Device &device, Stream &stream, const Qwen35Model &model,
    const QwenDeviceWeights &target_weights, const QwenEngineOptions &target_options,
    QwenDraftSourcePtr drafter, uint32_t draft_depth) {
    using R = Result<QwenSpeculativeExecutor::Ptr>;
    if (!device) { return R::failure(invalid("invalid device")); }
    if (drafter == nullptr) { return R::failure(invalid("a draft source is required")); }
    // The verify chunk holds draft_depth+1 rows; keeping that inside [2, 8]
    // means every verify and every accepted-prefix replay runs the multi-row
    // (2..8) GEMV of plan P2-2 instead of the prefill GEMM.
    if (draft_depth == 0u || draft_depth > kQwenSpeculativeMaxDraftDepth) {
        return R::failure(invalid(luisa::format("draft_depth must be in [1, {}]",
                                                kQwenSpeculativeMaxDraftDepth),
                                  "draft_depth"));
    }
    const auto &g = model.config().geometry;
    if (target_options.max_context == 0u || target_options.max_context > g.context_length) {
        return R::failure(invalid("max_context must be in [1, model context_length]"));
    }
    if (target_options.prefill_chunk == 0u) {
        return R::failure(invalid("prefill_chunk must be >= 1"));
    }
    if (target_weights.find(QwenTensorRole::token_embd) == nullptr) {
        return R::failure(invalid("target token_embd weight missing (tied head required)"));
    }

    // The target always runs the DSL executor; options.kernel is forced.
    QwenEngineOptions forced = target_options;
    forced.kernel = QwenKernelKind::dsl;
    // The verify chunk is draft_depth+1 rows and must fit ONE forward pass.
    forced.prefill_chunk = std::max(forced.prefill_chunk, draft_depth + 1u);
    // Keep fast prefill (native FA2 / native GDN / tiled attention / adaptive
    // chunking) and fast single-token decode (dsl_decode_specialized for 0-draft
    // fallback steps and 1-row replays) enabled. Verify/replay (<= 8 rows) pins
    // `_gdn_wy_ut_active = false` in round() so verify and replay share the exact
    // GDN recurrence without crippling prompt prefill or 2..8-row attention.
    forced.dsl_cuda_graph = false;
    forced.prefix_cache_reuse = false;
    auto target = QwenDslEngine::create(device, stream, model, target_weights, forced);
    if (!target.ok()) { return R::failure(target.status); }

    // Allocate with Luisa's allocator; Deleter frees with the same allocator.
    auto *raw = ::new (luisa::allocate_with_allocator<QwenSpeculativeExecutor>())
        QwenSpeculativeExecutor{};
    QwenSpeculativeExecutor::Ptr exec{raw};
    auto &e = *exec;
    e._device = device;
    e._draft_depth = draft_depth;
    e._target = std::move(*target.value);
    e._drafter = std::move(drafter);

    auto *t = e.dsl_target();
    const uint64_t vocab = t->_cfg.vocab;
    uint64_t verify_elems = 0u;
    if (!checked_mul(static_cast<uint64_t>(draft_depth) + 1u, vocab, verify_elems) ||
        verify_elems > 0xFFFFFFFFull) {
        return R::failure(invalid("verify logits buffer exceeds the uint32 envelope"));
    }
    // One D2D snapshot per target GDN recurrent state / conv ring.
    if (auto s = alloc_snapshots(device, t->_gdn_states, e._gdn_state_snaps,
                                 "gdn state snapshot", e._snapshot_bytes);
        !s.ok()) {
        return R::failure(s);
    }
    if (auto s = alloc_snapshots(device, t->_gdn_rings, e._gdn_ring_snaps,
                                 "gdn ring snapshot", e._snapshot_bytes);
        !s.ok()) {
        return R::failure(s);
    }
    if (t->_kv_fp8_append) {
        // fp8_e4m3 KV: the online append rescales a whole 64-position block, so
        // a rejected suffix must restore the scale arrays its codes were
        // written with (the codes themselves are never read past the position).
        const auto scales = t->_kv_cache.scales_per_region();
        e._kv_k_scale_snaps.resize(t->_full_slot.size());
        e._kv_v_scale_snaps.resize(t->_full_slot.size());
        for (size_t i = 0; i < t->_full_slot.size(); i++) {
            if (t->_full_slot[i] == UINT32_MAX || scales == 0u) { continue; }
            auto k = device.create_buffer<float>(scales);
            auto v = device.create_buffer<float>(scales);
            if (!k || !v) {
                return R::failure(err(StatusCode::out_of_memory,
                                      "KV scale snapshot allocation failed"));
            }
            e._snapshot_bytes += 2u * static_cast<uint64_t>(scales) * 4u;
            e._kv_k_scale_snaps[i] = std::move(k);
            e._kv_v_scale_snaps[i] = std::move(v);
        }
    }
    e._verify_logits = device.create_buffer<float>(static_cast<size_t>(verify_elems));
    if (!e._verify_logits) {
        return R::failure(err(StatusCode::out_of_memory, "verify logits allocation failed"));
    }
    return R::success(std::move(exec));
}

// ---------------------------------------------------------------------------
// prefill: target prefill + drafter prefill on the SAME prompt.
// ---------------------------------------------------------------------------
[[nodiscard]] Status QwenSpeculativeExecutor::prefill(Stream &stream,
                                                      luisa::span<const uint32_t> prompt_tokens,
                                                      luisa::vector<float> &logits_out) {
    auto *t = dsl_target();
    if (t == nullptr) { return err(StatusCode::internal_error, "executor has no target"); }
    if (_drafter == nullptr) { return err(StatusCode::internal_error, "executor has no drafter"); }
    if (prompt_tokens.empty()) { return invalid("prefill prompt must be nonempty"); }
    if (prompt_tokens.size() > t->_max_context) { return invalid("prompt exceeds max_context"); }
    if (auto s = d::validate_qwen_embedding_inputs(prompt_tokens, t->_cfg.hidden, t->_cfg.vocab);
        !s.ok()) {
        return s;
    }
    // The engine's own prefill resets the target, runs the chunked forward,
    // downloads the last-position logits and mirrors its session state.
    if (auto s = _target->prefill(stream, prompt_tokens, logits_out); !s.ok()) { return s; }
    if (auto s = _drafter->prefill(stream, prompt_tokens); !s.ok()) {
        // The two sides must describe the SAME prefix; without a drafter
        // prefill there is no consistent pair.
        t->_has_session = false;
        return s;
    }
    _consumed.assign(prompt_tokens.begin(), prompt_tokens.end());
    _round = 0u;
    _rounds = 0u;
    _fallback_steps = 0u;
    _accepted = 0u;
    _drafted = 0u;
    // Draw 0 selected the caller's first token from the prefill logits.
    _draw_index = 1u;
    return Status::success();
}

// ---------------------------------------------------------------------------
// fallback: one plain target decode + a 0-draft commit for the drafter.
// ---------------------------------------------------------------------------
[[nodiscard]] Status QwenSpeculativeExecutor::fallback_step(Stream &stream,
                                                            uint32_t pending_token,
                                                            const QwenSampleOptions &sample,
                                                            QwenSpeculativeRoundResult &out) {
    auto *t = dsl_target();
    if (t == nullptr) { return err(StatusCode::internal_error, "executor has no target"); }
    if (_drafter == nullptr) { return err(StatusCode::internal_error, "executor has no drafter"); }
    out = QwenSpeculativeRoundResult{};
    // decode() consumes the pending token, downloads the distribution that
    // follows it and updates the engine's own position/session flags.
    if (auto s = _target->decode(stream, pending_token, out.next_logits); !s.ok()) { return s; }
    auto pick = qwen_sample(luisa::span<const float>{out.next_logits.data(), out.next_logits.size()},
                            sample, _draw_index);
    if (!pick.ok()) {
        t->_has_session = false;
        return pick.status;
    }
    out.next_pending = *pick.value;
    out.emitted.push_back(pending_token);
    out.drafted = 0u;
    out.accepted = 0u;
    out.fallback = true;
    if (auto s = _drafter->commit(stream, luisa::span<const uint32_t>{out.emitted}, 0u, 0u);
        !s.ok()) {
        t->_has_session = false;
        return s;
    }
    _consumed.push_back(pending_token);
    _fallback_steps += 1u;
    // The next host selection sits one token further along the generated
    // sequence, exactly like the plain decode loop's draw index.
    _draw_index += 1u;
    return Status::success();
}

// ---------------------------------------------------------------------------
// round: propose -> snapshot -> verify (k+1 rows) -> accept -> maybe replay.
// ---------------------------------------------------------------------------
[[nodiscard]] Status QwenSpeculativeExecutor::round(Stream &stream, uint32_t pending_token,
                                                    const QwenSampleOptions &sample,
                                                    QwenSpeculativeRoundResult &out) {
    out = QwenSpeculativeRoundResult{};
    auto *t = dsl_target();
    if (t == nullptr) { return err(StatusCode::internal_error, "executor has no target"); }
    if (_drafter == nullptr) { return err(StatusCode::internal_error, "executor has no drafter"); }
    if (!_verify_logits) {
        return err(StatusCode::internal_error, "executor state is not allocated");
    }
    if (_gdn_state_snaps.size() != t->_gdn_states.size() ||
        _gdn_ring_snaps.size() != t->_gdn_rings.size()) {
        return err(StatusCode::internal_error, "GDN snapshot count does not match the target");
    }
    if (!t->_has_session) { return invalid("round requires a prior nonempty prefill"); }
    const uint32_t pos0 = t->_position;
    const uint32_t vocab = t->_cfg.vocab;
    const uint32_t hidden = t->_cfg.hidden;
    // The pending token is not consumed yet: the host mirror must be exactly
    // the consumed prefix.
    if (_consumed.size() != static_cast<size_t>(pos0)) {
        return invalid("host consumed-token mirror is out of sync with the target position");
    }
    if (pending_token >= vocab) { return invalid("pending token id out of vocabulary range"); }
    if (pos0 >= t->_max_context) {
        return invalid("the context is exhausted (use plain decode)");
    }
    if (auto s = validate_qwen_sample_options(sample); !s.ok()) { return s; }
    // Slots left after the pending token: room == 0 means the pending token is
    // the LAST context slot, so no verify row fits and the round degrades to
    // the single-token fallback.
    const uint32_t room = t->_max_context - pos0 - 1u;
    if (room == 0u) { return fallback_step(stream, pending_token, sample, out); }
    const uint32_t depth = std::min(_draft_depth, room);

    luisa::vector<uint32_t> drafted;
    luisa::vector<float> draft_logits;
    if (auto s = _drafter->propose(stream, pending_token,
                                   luisa::span<const uint32_t>{_consumed.data(), _consumed.size()},
                                   depth, sample, _round, drafted, draft_logits);
        !s.ok()) {
        // A drafter failure happens before any target mutation: the target
        // session stays usable.
        return s;
    }
    if (drafted.size() > depth) {
        return err(StatusCode::internal_error, "drafter proposed more tokens than requested");
    }
    if (drafted.empty()) { return fallback_step(stream, pending_token, sample, out); }
    for (const uint32_t id : drafted) {
        if (id >= vocab) {
            return err(StatusCode::internal_error,
                       "drafter proposed a token id outside the vocabulary");
        }
    }
    if (sample.temperature > 0.0f) {
        // Sampling needs one row per drafted token (the distribution it was
        // drawn from), otherwise the acceptance ratio would be undefined.
        uint64_t expected = 0u;
        if (!checked_mul(static_cast<uint64_t>(drafted.size()), static_cast<uint64_t>(vocab),
                         expected) ||
            draft_logits.size() != expected) {
            return err(StatusCode::internal_error,
                       "drafter must return one logits row per drafted token in sampling mode");
        }
    }
    const uint32_t k = static_cast<uint32_t>(drafted.size());

    // ---- 1. verify ids [pending, d_1..d_k] --------------------------------
    _verify_ids.clear();
    _verify_ids.reserve(k + 1u);
    _verify_ids.push_back(pending_token);
    for (const uint32_t d : drafted) { _verify_ids.push_back(d); }

    // ---- 2. snapshot every GDN state/ring (+ fp8 scales), then verify ------
    // The snapshot copies are recorded FIRST in this batch, so they observe the
    // pre-verify state regardless of submission mode.
    auto batch = QwenCommandBatch{stream, t->_benchmark ? &t->_report : nullptr,
                                  QwenBenchmarkPhase::mtp, pos0, k + 1u};
    batch.annotate("spec.target_snapshot");
    for (size_t i = 0; i < t->_gdn_states.size(); i++) {
        batch << _gdn_state_snaps[i].view().copy_from(t->_gdn_states[i].view());
    }
    for (size_t i = 0; i < t->_gdn_rings.size(); i++) {
        batch << _gdn_ring_snaps[i].view().copy_from(t->_gdn_rings[i].view());
    }
    for (size_t i = 0; i < _kv_k_scale_snaps.size() && i < t->_full_slot.size(); i++) {
        if (!_kv_k_scale_snaps[i] || !_kv_v_scale_snaps[i]) { continue; }
        const auto slot = t->_full_slot[i];
        if (slot == UINT32_MAX) { continue; }
        batch << _kv_k_scale_snaps[i].view().copy_from(t->_kv_cache.k_scale_view(slot))
              << _kv_v_scale_snaps[i].view().copy_from(t->_kv_cache.v_scale_view(slot));
    }
    t->_staged = 0;// distinct spans for this batch's id staging
    if (auto s = t->stage_ids(batch, luisa::span<const uint32_t>{_verify_ids.data(),
                                                                _verify_ids.size()});
        !s.ok()) {
        t->_has_session = false;
        return s;
    }
    // Pin verify (2..8 rows) and any partial-accept replay (1..7 rows) to the
    // exact GDN recurrence so verify and replay share one GDN numerical path
    // even when prompt prefill ran WY/UT or native tensor-core GDN.
    t->_gdn_wy_ut_active = false;
    if (auto s = t->forward_chunk(stream, batch, k + 1u, pos0); !s.ok()) {
        t->_has_session = false;// a partial forward may have advanced device state
        return s;
    }
    // output_norm on EVERY verify row, then the tied token_embd projection into
    // the [(depth+1), vocab] verify buffer (rows 2..8 -> multi-row GEMV).
    batch.annotate("spec.output_norm");
    {
        auto plan = d::plan_qwen35_rmsnorm_dispatch(k + 1u, hidden, 256u);
        if (!plan.ok()) {
            t->_has_session = false;
            return plan.status;
        }
        batch << t->_rmsnorm_plain(t->_hidden.view(), t->_output_norm->f32.view(),
                                   t->_dummy_f.view(), t->_normed.view(), t->_dummy_f.view(),
                                   k + 1u, hidden, t->_cfg.norm_eps)
                     .dispatch(d::qwen_dispatch_threads(*plan.value));
    }
    if (auto s = t->project(batch, t->_normed, *t->_token_embd, _verify_logits, k + 1u,
                            nullptr, "spec.lm_head");
        !s.ok()) {
        t->_has_session = false;
        return s;
    }
    batch.flush(false);
    _host_verify.resize(static_cast<size_t>(k + 1u) * vocab);
    batch.layer(UINT32_MAX)
        .set_context(QwenBenchmarkPhase::mtp, pos0 + k, 1u)
        .annotate("spec.verify_logits");
    batch << _verify_logits.view(0u, static_cast<size_t>(k + 1u) * vocab)
                 .copy_to(luisa::span<float>{_host_verify});
    batch.flush(true);// synchronizes: verify logits are host-readable

    // ---- 3. host acceptance over the downloaded rows ----------------------
    QwenSpeculativeInput accept_in;
    accept_in.draft_tokens = luisa::span<const uint32_t>{drafted.data(), drafted.size()};
    if (sample.temperature > 0.0f) {
        accept_in.draft_logits = QwenSpeculativeLogits{draft_logits.data(), k, vocab, vocab};
    }
    accept_in.target_logits = QwenSpeculativeLogits{_host_verify.data(), k + 1u, vocab, vocab};
    accept_in.options = sample;
    accept_in.round = _round;
    QwenSpeculativeResult acc{};
    if (auto s = qwen_speculative_accept(accept_in, acc); !s.ok()) {
        // The verify chunk already advanced the device state; the session can
        // no longer be trusted (the logical position was never updated).
        t->_has_session = false;
        return s;
    }
    const uint32_t a = acc.accepted;
    if (a > k) {
        t->_has_session = false;
        return err(StatusCode::internal_error, "acceptance engine returned accepted > drafted");
    }

    // ---- 4. emitted prefix + bonus semantics -----------------------------
    out.accepted = a;
    out.drafted = k;
    out.fallback = false;
    out.emitted.reserve(a + 1u);
    out.emitted.push_back(pending_token);
    for (uint32_t j = 0; j < a; j++) { out.emitted.push_back(drafted[j]); }
    out.next_pending = acc.bonus;
    out.next_logits.assign(_host_verify.data() + static_cast<size_t>(a) * vocab,
                           _host_verify.data() + static_cast<size_t>(a + 1u) * vocab);

    // ---- 5. partial accept: restore the snapshots and replay ONLY the ------
    // emitted prefix (the bonus row is never replayed/consumed).
    if (a < k) {
        auto replay = QwenCommandBatch{stream, t->_benchmark ? &t->_report : nullptr,
                                       QwenBenchmarkPhase::mtp, pos0, a + 1u};
        replay.annotate("spec.target_restore");
        for (size_t i = 0; i < t->_gdn_states.size(); i++) {
            replay << t->_gdn_states[i].view().copy_from(_gdn_state_snaps[i].view());
        }
        for (size_t i = 0; i < t->_gdn_rings.size(); i++) {
            replay << t->_gdn_rings[i].view().copy_from(_gdn_ring_snaps[i].view());
        }
        for (size_t i = 0; i < _kv_k_scale_snaps.size() && i < t->_full_slot.size(); i++) {
            if (!_kv_k_scale_snaps[i] || !_kv_v_scale_snaps[i]) { continue; }
            const auto slot = t->_full_slot[i];
            if (slot == UINT32_MAX) { continue; }
            replay << t->_kv_cache.k_scale_view(slot).copy_from(_kv_k_scale_snaps[i].view())
                   << t->_kv_cache.v_scale_view(slot).copy_from(_kv_v_scale_snaps[i].view());
        }
        // The verify batch was fully submitted+synced above, so reusing the
        // first spans of the engine staging buffer is safe.
        t->_staged = 0;
        if (auto s = t->stage_ids(replay, luisa::span<const uint32_t>{_verify_ids.data(), a + 1u});
            !s.ok()) {
            t->_has_session = false;
            return s;
        }
        if (auto s = t->forward_chunk(stream, replay, a + 1u, pos0); !s.ok()) {
            t->_has_session = false;
            return s;
        }
        replay.flush(false);
        // No host data depends on the replay, but the public contract
        // synchronizes before returning.
        stream.synchronize();
    }

    // ---- 6. logical position / consumed mirror / drafter synchronization --
    t->_position = pos0 + a + 1u;
    t->_has_session = true;
    t->_dev_state_synced = false;
    t->_greedy_next_valid = false;
    _consumed.insert(_consumed.end(), out.emitted.begin(), out.emitted.end());
    if (auto s = _drafter->commit(stream, luisa::span<const uint32_t>{out.emitted}, a, k);
        !s.ok()) {
        // The target advanced but the drafter did not: the pair can no longer
        // describe one prefix, so the session is poisoned (prefill again).
        t->_has_session = false;
        return s;
    }
    _rounds += 1u;
    _drafted += k;
    _accepted += a;
    _draw_index += static_cast<uint64_t>(a) + 1u;
    _round += 1u;// next round's draw identity
    return Status::success();
}

// ---------------------------------------------------------------------------
// accessors
// ---------------------------------------------------------------------------
[[nodiscard]] QwenSpeculativeExecutorInfo QwenSpeculativeExecutor::info() const noexcept {
    QwenSpeculativeExecutorInfo i;
    if (_drafter != nullptr) { i.mode = _drafter->name(); }
    if (_target != nullptr) { i.target = _target->info(); }
    if (_drafter != nullptr) {
        if (const auto *draft = _drafter->draft_engine_info(); draft != nullptr) {
            i.has_draft_engine = true;
            i.draft = *draft;
        }
    }
    i.draft_depth = _draft_depth;
    i.rounds = _rounds;
    i.fallback_steps = _fallback_steps;
    i.drafted = _drafted;
    i.accepted = _accepted;
    i.snapshot_bytes = _snapshot_bytes;
    i.verify_logits_bytes = _verify_logits ? _verify_logits.size() * 4u : 0u;
    return i;
}

[[nodiscard]] const QwenBenchmarkReport *QwenSpeculativeExecutor::benchmark_report() const noexcept {
    return _target != nullptr ? _target->benchmark_report() : nullptr;
}

[[nodiscard]] uint32_t QwenSpeculativeExecutor::position() const noexcept {
    const auto *t = dsl_target();
    return t != nullptr ? t->_position : 0u;
}

[[nodiscard]] uint32_t QwenSpeculativeExecutor::max_context() const noexcept {
    const auto *t = dsl_target();
    return t != nullptr ? t->_max_context : 0u;
}

[[nodiscard]] uint32_t QwenSpeculativeExecutor::remaining_capacity() const noexcept {
    const auto *t = dsl_target();
    if (t == nullptr || t->_position >= t->_max_context) { return 0u; }
    return t->_max_context - t->_position;
}

[[nodiscard]] bool QwenSpeculativeExecutor::can_speculate() const noexcept {
    const auto *t = dsl_target();
    // A round needs one free slot for the pending token; the last slot of the
    // context still runs through the 0-draft fallback.
    return t != nullptr && t->_has_session && t->_position + 1u <= t->_max_context;
}

}// namespace luisa::qwen