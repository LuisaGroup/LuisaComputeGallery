// Qwen3.5-4B public engine interface -- factory dispatch and shared sampler.
// See engine.h for the contract. The factory creates EXACTLY the requested
// implementation (QwenDslEngine / QwenTileEngine); there is no DSL<->Tile
// fallback and no BF16<->FP8 substitution -- each engine validates its weight
// storage itself and fails closed on a mismatch.
#include "inference/qwen3_5/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

#include "inference/qwen3_5/dsl_engine.h"
#include "inference/qwen3_5/tile_engine.h"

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


}// namespace luisa::qwen
