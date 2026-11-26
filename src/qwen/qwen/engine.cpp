// Qwen3.5-4B public engine interface -- factory dispatch and shared sampler.
// See engine.h for the contract. The factory creates EXACTLY the requested
// implementation (QwenDslEngine / QwenTileEngine); there is no DSL<->Tile
// fallback and no BF16<->FP8 substitution -- each engine validates its weight
// storage itself and fails closed on a mismatch.
#include "qwen/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

#include "qwen/dsl_engine.h"
#include "qwen/tile_engine.h"

namespace luisa::qwen {

void QwenEngineDeleter::operator()(QwenEngine *p) const noexcept {
    if (p != nullptr) {
        std::destroy_at(p); // virtual destructor releases the derived engine
        luisa::deallocate_with_allocator(p);
    }
}

[[nodiscard]] luisa::string_view qwen_kernel_kind_name(QwenKernelKind kind) noexcept {
    switch (kind) {
        case QwenKernelKind::dsl: return "dsl";
        case QwenKernelKind::tile: return "tile";
    }
    return "unknown";
}

[[nodiscard]] luisa::string QwenChunkResult::summary() const noexcept {
    return luisa::format(
        "requested={} executed={} eos={} context-limit={} path={}",
        requested, executed, eos ? 1 : 0, context_limit ? 1 : 0,
        fallback ? "per-token-fallback" : "while-graph");
}

[[nodiscard]] luisa::string QwenPdlStatus::summary() const noexcept {
    return luisa::format(
        "requested={} extension={} supported={} auto-prologue={} stream-enabled={} "
        "relaxed={} strict={} driver-fallbacks={} reason='{}'",
        requested ? 1 : 0, available ? 1 : 0, supported ? 1 : 0,
        auto_prologue ? 1 : 0, stream_enabled ? 1 : 0,
        relaxed_launches, strict_launches, driver_fallbacks, reason);
}

[[nodiscard]] Result<QwenEnginePtr> QwenEngine::create(
    compute::Device &device, compute::Stream &stream,
    const Qwen35Model &model, const QwenDeviceWeights &weights,
    const QwenEngineOptions &options) {
    using R = Result<QwenEnginePtr>;
    if (!device) {
        return R::failure(StatusCode::invalid_argument, "invalid device", "device");
    }
    if (!stream) {
        return R::failure(StatusCode::invalid_argument, "invalid stream", "stream");
    }
    switch (options.kernel) {
        case QwenKernelKind::dsl:
            return QwenDslEngine::create(device, stream, model, weights, options);
        case QwenKernelKind::tile:
            return QwenTileEngine::create(device, stream, model, weights, options);
    }
    return R::failure(StatusCode::invalid_argument,
                      "unknown QwenKernelKind (expected dsl or tile)", "options.kernel");
}

[[nodiscard]] Result<uint32_t> qwen_argmax(luisa::span<const float> logits) noexcept {
    using R = Result<uint32_t>;
    if (logits.empty()) {
        return R::failure(StatusCode::invalid_argument, "argmax over empty logits", "logits");
    }
    // Deterministic greedy selection: strictly-greater comparison keeps the
    // LOWEST index on ties. NaN anywhere is a recoverable failure (a NaN
    // logit means the forward pass produced garbage; silently skipping it
    // would hide the bug). Infinities are ordered normally.
    uint32_t best = 0;
    float best_value = logits[0];
    if (std::isnan(best_value)) {
        return R::failure(StatusCode::invalid_argument, "NaN logit at index 0", "logits");
    }
    for (uint32_t i = 1; i < static_cast<uint32_t>(logits.size()); i++) {
        const float v = logits[i];
        if (std::isnan(v)) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "NaN logit at index %u", i);
            return R::failure(StatusCode::invalid_argument, luisa::string{buf}, "logits");
        }
        if (v > best_value) {
            best_value = v;
            best = i;
        }
    }
    return R::success(best);
}

namespace {

[[nodiscard]] uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

[[nodiscard]] double uniform_open01(uint64_t seed, uint64_t draw_index) noexcept {
    // Hash rather than advance a mutable RNG: draw_index is part of the random
    // identity. Taking 53 bits gives an exactly representable double in (0,1),
    // excluding both endpoints so categorical selection never reads past the
    // vocabulary and zero-probability entries are never selected spuriously.
    const auto bits = splitmix64(seed ^ splitmix64(draw_index)) >> 11u;
    return (static_cast<double>(bits) + 0.5) * (1.0 / 9007199254740992.0);
}

// One surviving candidate of the sampler chain. `logit` is the logit WIDENED to
// double so the ordering key of the reference is exactly the FP32 value (no
// rounding can merge two distinct logits or split an equal pair).
struct QwenSampleCandidate {
    double logit{0.0};
    uint32_t index{0u};
};

// Chain order: logit DESCENDING, index ASCENDING on ties (the "lowest-index tie
// break" of qwen_argmax and of the top_k/top_p prefix rules).
[[nodiscard]] bool qwen_candidate_logit_desc(const QwenSampleCandidate &a,
                                             const QwenSampleCandidate &b) noexcept {
    return a.logit != b.logit ? a.logit > b.logit : a.index < b.index;
}

[[nodiscard]] bool qwen_candidate_index_asc(const QwenSampleCandidate &a,
                                            const QwenSampleCandidate &b) noexcept {
    return a.index < b.index;
}

[[nodiscard]] double qwen_candidate_weight(const QwenSampleCandidate &c, double max_logit,
                                           double inv_temperature) noexcept {
    // Exactly the reference weight: exp((l - max_logit) / T) in FP64.
    return std::exp((c.logit - max_logit) * inv_temperature);
}

// Categorical draw over `candidates` in INDEX order -- the traversal order the
// pre-P1-4 reference used, reproduced here so the unfiltered chain stays
// token-for-token identical to it. Every weight is exp((l - max)/T) >= 0, so the
// first index whose cumulative sum exceeds u * total wins; `last_nonzero` guards
// only the final floating-point accumulation boundary.
[[nodiscard]] uint32_t qwen_draw_index_order(luisa::span<const QwenSampleCandidate> candidates,
                                             double total, double u, double max_logit,
                                             double inv_temperature) noexcept {
    const auto threshold = u * total;
    double cumulative = 0.0;
    uint32_t last_nonzero = candidates.empty() ? 0u : candidates.front().index;
    for (const auto &candidate : candidates) {
        const auto weight = qwen_candidate_weight(candidate, max_logit, inv_temperature);
        if (weight > 0.0) { last_nonzero = candidate.index; }
        cumulative += weight;
        if (threshold < cumulative) { return candidate.index; }
    }
    return last_nonzero;
}

}// namespace

// ---------------------------------------------------------------------------
// Hybrid prefix-cache reuse planning (plan P3-1). Host-only and device-free:
// the DSL executor calls qwen_plan_prefix_reuse() for every prefill while
// QwenEngineOptions::prefix_cache_reuse is set, so this function IS the policy.
// ---------------------------------------------------------------------------
[[nodiscard]] uint32_t qwen_prefix_lcp_length(luisa::span<const uint32_t> a,
                                              luisa::span<const uint32_t> b) noexcept {
    const auto n = static_cast<uint32_t>(std::min(a.size(), b.size()));
    uint32_t i = 0u;
    while (i < n && a[i] == b[i]) { i++; }
    return i;
}

[[nodiscard]] QwenPrefixReusePlan qwen_plan_prefix_reuse(
    const QwenPrefixReuseRequest &request,
    luisa::span<const QwenPrefixCheckpointView> checkpoints) noexcept {
    QwenPrefixReusePlan plan{};
    const uint32_t total = request.total;
    if (total == 0u) { return plan; }
    const bool live_usable = request.live_usable && !request.live_tokens.empty() &&
                             request.live_position > 0u &&
                             request.live_tokens.size() == request.live_position;
    // A live session is only usable when its mirror really is the prompt prefix.
    const uint32_t live_lcp = live_usable
                                  ? qwen_prefix_lcp_length(request.live_tokens, request.prompt)
                                  : 0u;
    plan.live_exact = live_usable && live_lcp == total && request.live_position == total &&
                      request.logits_position == total;
    plan.live_append = live_usable && live_lcp == request.live_position &&
                       request.live_position < total;

    // Deepest SAVED checkpoint that this prompt really shares: same epoch (a KV
    // reset invalidates every one of them), a whole prefix of the prompt, a
    // complete token mirror, and -- when it ends the prompt -- logits to hand back.
    // An FP8 KV cache adds the 64-alignment gate: the online-scale append owns a
    // whole 64-position block, so a checkpoint that is neither 64-aligned nor
    // taken at the LIVE position (nothing has been written past it) must not be
    // restored -- its per-block scales could have been rewritten under it.
    uint32_t best_index = UINT32_MAX;
    uint32_t best_position = 0u;
    for (uint32_t i = 0; i < static_cast<uint32_t>(checkpoints.size()); i++) {
        const auto &ckpt = checkpoints[i];
        if (ckpt.kv_epoch != request.kv_epoch) { continue; }
        if (ckpt.position == 0u || ckpt.position > total) { continue; }
        if (ckpt.tokens.size() != ckpt.position) { continue; }
        if (qwen_prefix_lcp_length(ckpt.tokens, request.prompt) != ckpt.position) { continue; }
        if (ckpt.position == total && !ckpt.has_logits) { continue; }
        if (request.fp8_kv && (ckpt.position % 64u) != 0u &&
            ckpt.position != request.live_position) {
            continue;
        }
        if (ckpt.position > best_position) {
            best_position = ckpt.position;
            best_index = i;
        }
    }

    // 1. the live session already holds the whole prompt AND its logits.
    if (plan.live_exact) {
        plan.reuse_len = total;
        plan.exact_hit = true;
        return plan;
    }
    // 2. a saved checkpoint ends the prompt and carries its logits.
    if (best_index != UINT32_MAX && best_position == total) {
        plan.reuse_len = total;
        plan.exact_hit = true;
        plan.restore = true;
        plan.checkpoint_index = best_index;
        plan.restore_logits = true;
        return plan;
    }
    // 3. the deeper of "extend the live session" and "restore a checkpoint".
    const uint32_t live_len = plan.live_append ? request.live_position : 0u;
    const uint32_t ckpt_len = best_index == UINT32_MAX ? 0u : best_position;
    if (live_len != 0u && live_len >= ckpt_len) {
        plan.reuse_len = live_len;
        return plan;
    }
    if (ckpt_len != 0u) {
        plan.reuse_len = ckpt_len;
        plan.restore = true;
        plan.checkpoint_index = best_index;
        plan.restore_logits = false;
        return plan;
    }
    // 4. miss: a full recompute (the caller resets the session).
    plan.reuse_len = 0u;
    return plan;
}

[[nodiscard]] Status validate_qwen_sample_options(const QwenSampleOptions &options) noexcept {
    if (!std::isfinite(options.temperature) || options.temperature < 0.0f) {
        return Status::error(StatusCode::invalid_argument,
                             "sampling temperature must be zero or finite and positive",
                             "options.temperature");
    }
    if (!std::isfinite(options.top_p) || !(options.top_p > 0.0f) || options.top_p > 1.0f) {
        return Status::error(StatusCode::invalid_argument,
                             "top_p must be finite and inside (0, 1]", "options.top_p");
    }
    if (!std::isfinite(options.min_p) || options.min_p < 0.0f || options.min_p > 1.0f) {
        return Status::error(StatusCode::invalid_argument,
                             "min_p must be finite and inside [0, 1]", "options.min_p");
    }
    // top_k is NOT range-checked: any value means "the top min(top_k, vocab)
    // survivors", so 0 (disabled) and > vocab (disabled for this vocabulary) are
    // both well defined. A filter the vocabulary cannot satisfy is a no-op, not
    // an error.
    return Status::success();
}

[[nodiscard]] Result<uint32_t> qwen_sample(
    luisa::span<const float> logits, const QwenSampleOptions &options,
    uint64_t draw_index) noexcept {
    using R = Result<uint32_t>;
    if (options.temperature == 0.0f) { return qwen_argmax(logits); }
    if (logits.empty()) {
        return R::failure(StatusCode::invalid_argument, "sampling over empty logits", "logits");
    }
    if (auto status = validate_qwen_sample_options(options); !status.ok()) {
        return R::failure(std::move(status));
    }
    for (uint32_t i = 0; i < static_cast<uint32_t>(logits.size()); i++) {
        if (std::isnan(logits[i])) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "NaN logit at index %u", i);
            return R::failure(StatusCode::invalid_argument, luisa::string{buf}, "logits");
        }
    }
    const auto u = uniform_open01(options.seed, draw_index);
    const auto vocab = static_cast<uint32_t>(logits.size());
    const auto temperature = static_cast<double>(options.temperature);

    // Infinite target logits have a well-defined limiting distribution: mass
    // is shared only among +infinity entries. Handle them before max/exp so
    // inf-inf never creates a NaN. The filters apply to that set as well, and
    // because every surviving entry then carries the SAME weight the chain
    // reduces to a uniform prefix: top_k keeps the first min(k, n) entries and
    // top_p keeps ceil(top_p * n) of them -- both "smallest prefix" rules, both
    // lowest-index first. With no filter requested this is bit-identical to the
    // pre-P1-4 uniform draw over the +inf entries.
    uint32_t positive_inf_count = 0;
    for (const float v : logits) {
        if (v == std::numeric_limits<float>::infinity()) { positive_inf_count++; }
    }
    if (positive_inf_count != 0u) {
        luisa::vector<uint32_t> inf_indices;
        inf_indices.reserve(positive_inf_count);
        for (uint32_t i = 0; i < vocab; i++) {
            if (logits[i] == std::numeric_limits<float>::infinity()) { inf_indices.push_back(i); }
        }
        uint32_t kept = static_cast<uint32_t>(inf_indices.size());
        if (options.top_k > 0u && options.top_k < kept) { kept = options.top_k; }
        if (options.top_p < 1.0f) {
            // Uniform weights 1/n: cumulative after `m` entries is m/n.
            const auto n = static_cast<double>(kept);
            uint32_t needed = 1u;
            while (needed < kept && static_cast<double>(needed) / n < static_cast<double>(options.top_p)) {
                needed++;
            }
            kept = needed;
        }
        if (kept == 0u) {
            return R::failure(StatusCode::internal_error,
                              "failed to select a +infinity logit", "logits");
        }
        auto rank = static_cast<uint32_t>(u * static_cast<double>(kept));
        if (rank >= kept) { rank = kept - 1u; }
        return R::success(inf_indices[rank]);
    }

    double max_logit = -std::numeric_limits<double>::infinity();
    for (const float v : logits) { max_logit = std::max(max_logit, static_cast<double>(v)); }
    if (!std::isfinite(max_logit)) {
        return R::failure(StatusCode::invalid_argument,
                          "categorical distribution has zero mass (all logits are -infinity)",
                          "logits");
    }
    const double inv_temperature = 1.0 / temperature;

    // -- the unfiltered chain: byte-for-byte the pre-P1-4 reference ------------
    // top_k = 0, top_p = 1 and min_p = 0 describe "no filter", and that is what
    // every existing caller passes. Keeping the original loop (index-order
    // accumulation, no allocation) makes the default behaviour unchanged by
    // construction rather than by argument.
    const bool min_p_active = options.min_p > 0.0f;
    const bool top_k_active = options.top_k > 0u && options.top_k < vocab;
    const bool top_p_active = options.top_p < 1.0f;
    if (!min_p_active && !top_k_active && !top_p_active) {
        double total = 0.0;
        for (const float v : logits) {
            if (v != -std::numeric_limits<float>::infinity()) {
                total += std::exp((static_cast<double>(v) - max_logit) * inv_temperature);
            }
        }
        if (!(total > 0.0) || !std::isfinite(total)) {
            return R::failure(StatusCode::internal_error, "invalid categorical probability sum", "logits");
        }
        const double threshold = u * total;
        double cumulative = 0.0;
        uint32_t last_nonzero = 0;
        for (uint32_t i = 0; i < vocab; i++) {
            const float v = logits[i];
            if (v == -std::numeric_limits<float>::infinity()) { continue; }
            const double weight = std::exp((static_cast<double>(v) - max_logit) * inv_temperature);
            if (weight > 0.0) { last_nonzero = i; }
            cumulative += weight;
            if (threshold < cumulative) { return R::success(i); }
        }
        // Guard only against the final floating-point accumulation boundary.
        return R::success(last_nonzero);
    }

    // -- the filtered chain ----------------------------------------------------
    // 1. min_p: keep i iff p_i >= min_p * p_argmax, i.e. iff
    //    l_i >= max_logit + T * log(min_p). A -inf logit is never a candidate
    //    (zero probability, and it must not consume a top_k slot).
    // The argmax always survives: log(min_p) <= 0 for min_p <= 1, so the cutoff
    // is <= max_logit and the argmax (logit == max_logit) satisfies it.
    double cutoff = -std::numeric_limits<double>::infinity();
    if (min_p_active) {
        cutoff = max_logit + temperature * std::log(static_cast<double>(options.min_p));
    }
    luisa::vector<QwenSampleCandidate> candidates;
    candidates.reserve(vocab);
    for (uint32_t i = 0; i < vocab; i++) {
        const float v = logits[i];
        if (v == -std::numeric_limits<float>::infinity()) { continue; }
        const auto logit = static_cast<double>(v);
        if (logit < cutoff) { continue; }
        candidates.push_back(QwenSampleCandidate{logit, i});
    }
    if (candidates.empty()) {
        return R::failure(StatusCode::internal_error,
                          "min_p removed every candidate logit", "options.min_p");
    }
    // 2. top_k: the top_k highest-logit survivors, lowest index first on the
    //    k-th value. A partial sort is enough and keeps k small cheap.
    if (top_k_active && options.top_k < candidates.size()) {
        std::partial_sort(candidates.begin(), candidates.begin() + options.top_k,
                          candidates.end(), qwen_candidate_logit_desc);
        candidates.resize(options.top_k);
    }
    // 3. top_p: sorted descending by (logit, -index), normalize the survivors'
    //    weights and keep the smallest prefix whose cumulative probability is
    //    >= top_p (always at least one token). The sort grows from a bounded
    //    prefix so a peaked distribution never pays for a full vocabulary sort.
    if (top_p_active) {
        double total = 0.0;
        for (const auto &candidate : candidates) {
            total += qwen_candidate_weight(candidate, max_logit, inv_temperature);
        }
        if (!(total > 0.0) || !std::isfinite(total)) {
            return R::failure(StatusCode::internal_error,
                              "invalid categorical probability sum", "logits");
        }
        const double target = static_cast<double>(options.top_p) * total;
        const auto n = candidates.size();
        size_t sorted = std::min<size_t>(n, 4096u);
        size_t kept = 0u;
        while (true) {
            std::partial_sort(candidates.begin(), candidates.begin() + sorted,
                              candidates.end(), qwen_candidate_logit_desc);
            double cumulative = 0.0;
            kept = 0u;
            for (size_t i = 0u; i < sorted; i++) {
                cumulative += qwen_candidate_weight(candidates[i], max_logit, inv_temperature);
                kept = i + 1u;
                if (cumulative >= target) { break; }
            }
            if (cumulative >= target || sorted == n) { break; }
            sorted = std::min<size_t>(n, sorted * 2u);
        }
        candidates.resize(kept);
    }
    // The surviving set is fixed; the draw traverses it in INDEX order (the
    // same order the unfiltered reference uses, and the order the device
    // sampler reproduces). Categorical sampling does not depend on traversal
    // order, so this is a free choice that keeps host and device comparable.
    std::sort(candidates.begin(), candidates.end(), qwen_candidate_index_asc);
    double total_kept = 0.0;
    for (const auto &candidate : candidates) {
        total_kept += qwen_candidate_weight(candidate, max_logit, inv_temperature);
    }
    if (!(total_kept > 0.0) || !std::isfinite(total_kept)) {
        return R::failure(StatusCode::internal_error,
                          "invalid categorical probability sum", "logits");
    }
    return R::success(qwen_draw_index_order(
        luisa::span<const QwenSampleCandidate>{candidates.data(), candidates.size()},
        total_kept, u, max_logit, inv_temperature));
}

}// namespace luisa::qwen
