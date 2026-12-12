#pragma once
// Qwen3.5-4B GENERAL speculative-decoding TARGET executor (plan P3-2). The
// MTP executor (qwen/mtp_executor.h) is bound to ONE drafter family: the
// checkpoint's own one-layer NextN block. QwenSpeculativeExecutor decouples
// the two sides behind the abstract QwenDraftSource interface, so the SAME
// target verify/snapshot/replay path serves:
//
//   * QwenNgramDrafter  -- pure-host prompt-lookup (n-gram) proposal. Needs no
//                          drafter weights, no draft forward and no device
//                          work of its own; it is EXACTLY reproducible on the
//                          host, which is what makes it a unit-test surface.
//   * QwenModelDrafter  -- a standalone draft MODEL loaded from its own GGUF
//                          (any Qwen3.5-compatible trunk, own tokenizer-free
//                          token vocabulary shared with the target). It owns a
//                          QwenDslEngine, runs one decode() per draft step and
//                          snapshots/restores its own GDN + FP8-scale state so
//                          a partial accept rewinds it to the emitted prefix.
//   * EAGLE3-ready hook -- the same QwenDraftSource interface is what a future
//                          EAGLE3 head implements (its `draft_engine_info()`
//                          may stay null, its `propose()` owns the tree
//                          attention); nothing in this file assumes n-gram or
//                          full-model drafting.
//
// Target contract (single sequence, mirrors QwenMtpExecutor/QwenEngine):
//   prefill(prompt, logits) runs the target prefill AND the drafter prefill,
//   downloads the next-token logits and mirrors the prompt into the host
//   consumed-token vector. After it, target position == prompt.size().
//   round(pending, sample, out) runs ONE speculative round:
//     pending is the token selected from the previous round's/logits
//     distribution; it is NOT yet emitted or consumed. On success:
//       out.emitted      = [pending, d_1..d_a] (a == out.accepted) for a
//                          speculative round, or exactly [pending] when
//                          out.fallback is true (0 drafted tokens).
//       out.next_pending = the bonus token (NOT emitted; the caller's next
//                          round input, or the final token after the last one)
//       out.next_logits  = the RAW target distribution after the emitted
//                          prefix (row a of the k+1 verify rows; the fallback
//                          path returns the plain decode distribution). A
//                          sampling-rejection bonus came from the residual, so
//                          callers must never redraw the already-selected
//                          bonus from next_logits.
//   The target logically consumes exactly the emitted prefix; on partial
//   acceptance the polluted GDN state/conv rings (and, for an FP8 KV cache,
//   the per-64-block scale arrays the online append rewrites) are restored
//   from D2D snapshots and only the emitted prefix is replayed (the bonus row
//   is NEVER replayed). Full-attention KV codes beyond the logical position are
//   never read again, so they are left untouched. After the round,
//   target position == pos0 + a + 1 == _consumed.size().
//
//   Draw identity: the executor owns the speculation-round counter (starts at
//   0 after every prefill, increments per COMPLETED round) and passes it to
//   both drafter->propose and qwen_speculative_accept, so draft/accept draws
//   are reproducible and round-unique within a session. The FALLBACK single
//   step draws one host uniform at `_draw_index`, the absolute generated-token
//   index the plain decode loop would have used, so a fallback is reproducible
//   at the same position as plain decoding.
//
// Failure contract (fail closed, recoverable Status, no exceptions/RTTI):
//   * argument/state validation failures leave everything untouched;
//   * a failure AFTER the target verify forward started (or inside the
//     acceptance computation) poisons the target session: _has_session is
//     cleared so no further round/decode can run on inconsistent state -- the
//     caller must prefill again; a drafter commit failure poisons the target
//     the same way (the two sides would otherwise diverge);
//   * drafter-side failures inside propose() happen before any target
//     mutation and leave the target session usable.
//
// Staging/lifetime: every public call records into QwenCommandBatch(es) and
// only downloads host data after a synchronizing flush; host staging vectors
// are members that outlive every queued command (the engine's _host_ids span
// rule is honored: `_staged` is reset per batch so each batch gets distinct
// spans). Annotations are string literals / engine-owned strings only.
//
// Benchmark: the target engine's own options.benchmark mode is preserved;
// verify/replay/restore commands are recorded with QwenBenchmarkPhase::mtp
// into the target's report (prefill keeps the engine's own prefill phase).

#include <cstdint>
#include <memory>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/command_batch.h"
#include "inference/common/host_core.h"
#include "inference/qwen3_5/dsl_engine.h"
#include "inference/qwen3_5/engine.h"
#include "inference/qwen3_5/nextn_draft.h"
#include "inference/common/speculative.h"

namespace luisa::qwen {

// ---------------------------------------------------------------------------
// Pure-host n-gram / prompt-lookup proposal (exhaustive host unit tests).
//
// The drafter looks for the LONGEST suffix of the logical sequence
//   seq = [consumed_history..., pending_token]      (length L + 1)
// that occurs earlier in the same sequence, and proposes the tokens that
// FOLLOWED that earlier occurrence. Longest first, most recent occurrence
// first, then the first (most recent) hit wins -- exactly the classic
// prompt-lookup heuristic, with no device state and no randomness.
// ---------------------------------------------------------------------------
struct QwenNgramDraftConfig {
    uint32_t ngram_min{2u};// shortest suffix n that may be matched
    uint32_t ngram_max{4u};// longest suffix n that may be matched
    uint32_t max_draft{4u};// upper bound of proposed tokens per round
};
// Hard bound of one draft round: the verify chunk is k+1 rows and the target
// multi-row (2..8) GEMV serves rows 2..8, so k <= 7 keeps every verify and
// replay inside that family.
inline constexpr uint32_t kQwenSpeculativeMaxDraftDepth = 7u;
// CLI default of one speculative round (the MTP executor keeps its own default).
inline constexpr uint32_t kQwenSpeculativeDraftDepthDefault = 4u;

// Fail closed: ngram_min >= 1, ngram_max >= ngram_min,
// max_draft in [1, kQwenSpeculativeMaxDraftDepth].
[[nodiscard]] Status validate_qwen_ngram_draft_config(const QwenNgramDraftConfig &cfg) noexcept;

// Proposal for the invalidity cases: an invalid config or an id/sequence that
// cannot be indexed returns an EMPTY vector (a 0-draft fallback step), never
// an exception. `consumed_history` is the tokens the target has already
// consumed; `pending_token` is the not-yet-consumed next input.
[[nodiscard]] luisa::vector<uint32_t> qwen_ngram_propose(
    luisa::span<const uint32_t> consumed_history, uint32_t pending_token,
    const QwenNgramDraftConfig &cfg);

// ---------------------------------------------------------------------------
// Abstract draft source (EAGLE3-ready: no RTTI, no exceptions, fail-closed
// Status). A drafter owns whatever state it needs; the target executor only
// calls the five virtuals below and never inspects the concrete type.
// ---------------------------------------------------------------------------
class QwenDraftSource {
public:
    virtual ~QwenDraftSource() noexcept = default;
    QwenDraftSource(const QwenDraftSource &) = delete;
    QwenDraftSource &operator=(const QwenDraftSource &) = delete;

    // Stable identifier for reports and the CLI ("ngram", "draft_model", ...).
    [[nodiscard]] virtual const char *name() const noexcept = 0;
    // True when propose() can serve sample.temperature > 0 with per-token
    // draft logits. A drafter that answers false MUST fail closed with
    // StatusCode::unsupported for a non-greedy request instead of silently
    // drafting greedily.
    [[nodiscard]] virtual bool supports_temperature_sampling() const noexcept = 0;
    // Drop every session-state assumption (the next prefill re-establishes it).
    [[nodiscard]] virtual Status reset(compute::Stream &stream) = 0;
    // Consume the SAME prompt the target consumed, exactly once per session.
    [[nodiscard]] virtual Status prefill(compute::Stream &stream,
                                         luisa::span<const uint32_t> prompt_tokens) = 0;
    // Propose 0..max_draft tokens given `pending_token` (not yet consumed) and
    // `consumed_history`. Returning an empty `draft_tokens_out` is valid and
    // signals a 0-draft fallback step. When `sample.temperature > 0` and drafts
    // are returned, `draft_logits_out` MUST hold
    // `draft_tokens_out.size() * vocab` floats (row j = the distribution
    // draft_tokens_out[j] was drawn from), i.e. the QwenSpeculativeLogits
    // contract of qwen/speculative.h. `round` is the executor's round counter.
    [[nodiscard]] virtual Status propose(compute::Stream &stream,
                                         uint32_t pending_token,
                                         luisa::span<const uint32_t> consumed_history,
                                         uint32_t max_draft,
                                         const QwenSampleOptions &sample,
                                         uint64_t round,
                                         luisa::vector<uint32_t> &draft_tokens_out,
                                         luisa::vector<float> &draft_logits_out) = 0;
    // Synchronize drafter state after the target verified `drafted_count`
    // tokens and emitted `emitted_tokens = [pending, d_1..d_a]`
    // (`accepted_drafts == a`, so emitted_tokens.size() == a + 1).
    [[nodiscard]] virtual Status commit(compute::Stream &stream,
                                        luisa::span<const uint32_t> emitted_tokens,
                                        uint32_t accepted_drafts,
                                        uint32_t drafted_count) = 0;
    // Null when the drafter has no engine of its own (n-gram, EAGLE3 head).
    [[nodiscard]] virtual const QwenEngineInfo *draft_engine_info() const noexcept {
        return nullptr;
    }

protected:
    QwenDraftSource() noexcept = default;
};

// Allocator-matched deleter (same pattern as QwenEngineDeleter /
// QwenMtpExecutor::Deleter): every drafter is allocated with Luisa's
// allocator, so luisa::unique_ptr's default eastl::default_delete would free
// through a different heap. The destructor is virtual, so this frees exactly
// the concrete object.
struct QwenDraftSourceDeleter {
    void operator()(QwenDraftSource *p) const noexcept {
        if (p != nullptr) {
            std::destroy_at(p);
            luisa::deallocate_with_allocator(p);
        }
    }
};
using QwenDraftSourcePtr = luisa::unique_ptr<QwenDraftSource, QwenDraftSourceDeleter>;

// ---------------------------------------------------------------------------
// Drafter 1: prompt-lookup / n-gram (pure host, no device state).
// ---------------------------------------------------------------------------
class QwenNgramDrafter final : public QwenDraftSource {
public:
    // Validate `cfg` fail-closed and allocate the drafter with Luisa's
    // allocator. Synchronizes nothing.
    [[nodiscard]] static Result<QwenDraftSourcePtr> create(const QwenNgramDraftConfig &cfg);

    [[nodiscard]] const char *name() const noexcept override { return "ngram"; }
    [[nodiscard]] bool supports_temperature_sampling() const noexcept override { return false; }
    [[nodiscard]] Status reset(compute::Stream &stream) override;
    [[nodiscard]] Status prefill(compute::Stream &stream,
                                 luisa::span<const uint32_t> prompt_tokens) override;
    [[nodiscard]] Status propose(compute::Stream &stream,
                                 uint32_t pending_token,
                                 luisa::span<const uint32_t> consumed_history,
                                 uint32_t max_draft,
                                 const QwenSampleOptions &sample,
                                 uint64_t round,
                                 luisa::vector<uint32_t> &draft_tokens_out,
                                 luisa::vector<float> &draft_logits_out) override;
    [[nodiscard]] Status commit(compute::Stream &stream,
                                luisa::span<const uint32_t> emitted_tokens,
                                uint32_t accepted_drafts,
                                uint32_t drafted_count) override;
    [[nodiscard]] const QwenNgramDraftConfig &config() const noexcept { return _cfg; }

private:
    QwenNgramDrafter() noexcept = default;
    QwenNgramDraftConfig _cfg{};
};

// ---------------------------------------------------------------------------
// Drafter 2: standalone draft MODEL (its own GGUF + its own QwenDslEngine).
//
// The draft engine consumes [pending, d_1, ..., d_{k-1}] during propose() and
// is rewound to the emitted prefix in commit():
//   * k == 0            -- nothing ran; consume emitted_tokens[0] (== pending);
//   * a + 1 == k        -- the draft consumed exactly the emitted tokens;
//   * a == k            -- all k accepted; consume the 1 remaining token;
//   * a + 1 < k         -- restore the D2D snapshots and replay emitted [0, a].
// ---------------------------------------------------------------------------
class QwenModelDrafter final : public QwenDraftSource {
public:
    // `draft_model`/`draft_weights` are BORROWED and must outlive the drafter.
    // The draft runs the DSL executor with prefill_chunk >= max_draft_depth+1
    // (its own prefill is a plain chunked forward). Requires
    // draft_model.cfg.vocab == target_vocab (one token vocabulary, no
    // remapping) and max_draft_depth in [1, kQwenSpeculativeMaxDraftDepth].
    [[nodiscard]] static Result<QwenDraftSourcePtr> create(
        compute::Device &device, compute::Stream &stream,
        const Qwen35Model &draft_model, const QwenDeviceWeights &draft_weights,
        const QwenEngineOptions &draft_options, uint32_t target_vocab,
        uint32_t max_draft_depth);

    [[nodiscard]] const char *name() const noexcept override { return "draft_model"; }
    [[nodiscard]] bool supports_temperature_sampling() const noexcept override { return true; }
    [[nodiscard]] Status reset(compute::Stream &stream) override;
    [[nodiscard]] Status prefill(compute::Stream &stream,
                                 luisa::span<const uint32_t> prompt_tokens) override;
    [[nodiscard]] Status propose(compute::Stream &stream,
                                 uint32_t pending_token,
                                 luisa::span<const uint32_t> consumed_history,
                                 uint32_t max_draft,
                                 const QwenSampleOptions &sample,
                                 uint64_t round,
                                 luisa::vector<uint32_t> &draft_tokens_out,
                                 luisa::vector<float> &draft_logits_out) override;
    [[nodiscard]] Status commit(compute::Stream &stream,
                                luisa::span<const uint32_t> emitted_tokens,
                                uint32_t accepted_drafts,
                                uint32_t drafted_count) override;
    [[nodiscard]] const QwenEngineInfo *draft_engine_info() const noexcept override {
        return _info_valid ? &_info : nullptr;
    }
    // Tokens proposed by the LAST propose() (diagnostics/tests).
    [[nodiscard]] luisa::span<const uint32_t> last_proposed() const noexcept {
        return luisa::span<const uint32_t>{_last_proposed.data(), _last_proposed.size()};
    }

private:
    QwenModelDrafter() noexcept = default;

    // The owned draft engine as its concrete type (QwenDslEngine::create built
    // it; static downcast, no RTTI). Valid whenever _draft is nonnull.
    [[nodiscard]] QwenDslEngine *dsl_draft() noexcept {
        return static_cast<QwenDslEngine *>(_draft.get());
    }
    [[nodiscard]] const QwenDslEngine *dsl_draft() const noexcept {
        return static_cast<const QwenDslEngine *>(_draft.get());
    }
    // Record the snapshot copies of the draft's GDN state/ring and (FP8 KV) the
    // per-region scale arrays into `batch`.
    void record_snapshot(QwenCommandBatch &batch);
    // Record the inverse copies (snapshot -> live state) into `batch`.
    void record_restore(QwenCommandBatch &batch);

    uint32_t _max_draft_depth{0};

    // ---- owned children -----------------------------------------------------
    // Retained Device declared BEFORE every GPU child so reverse destruction
    // releases all buffers/shaders first (same contract as the engines).
    compute::Device _device;
    luisa::unique_ptr<QwenEngine, QwenEngineDeleter> _draft;

    // ---- persistent device state --------------------------------------------
    luisa::vector<compute::Buffer<float>> _gdn_state_snaps;
    luisa::vector<compute::Buffer<float>> _gdn_ring_snaps;
    luisa::vector<compute::Buffer<float>> _kv_k_scale_snaps;// fp8 KV only
    luisa::vector<compute::Buffer<float>> _kv_v_scale_snaps;// fp8 KV only

    // ---- persistent host staging (outlives every queued command) ------------
    luisa::vector<float> _step_logits;// vocab floats of the last draft step
    luisa::vector<uint32_t> _replay_ids;// emitted-prefix replay staging
    luisa::vector<uint32_t> _last_proposed;

    // ---- session ------------------------------------------------------------
    uint32_t _pre_propose_pos{0};// draft position when propose() started
    QwenEngineInfo _info{};      // cached draft engine info (last call)
    bool _info_valid{false};
    uint64_t _snapshot_bytes{0};
};

// Result of one successful QwenSpeculativeExecutor::round() (see file contract).
struct QwenSpeculativeRoundResult {
    // Emitted prefix: the pending token followed by the accepted drafts.
    // The bonus is NOT emitted. A fallback round emits exactly [pending].
    luisa::vector<uint32_t> emitted;
    // The bonus token: the next round's pending input (or the final sampled
    // token once the caller stops speculating).
    uint32_t next_pending{0};
    // Raw target distribution [vocab] after the emitted prefix.
    luisa::vector<float> next_logits;
    // Drafted/accepted counts of this round (drafted == 0 when fallback).
    uint32_t drafted{0};
    uint32_t accepted{0};
    // True when the round degraded to a plain target decode (no proposal).
    bool fallback{false};
};

// Aggregate for CLI display (target + optional draft engine + statistics).
struct QwenSpeculativeExecutorInfo {
    luisa::string mode;// QwenDraftSource::name() of the attached drafter
    QwenEngineInfo target{};
    bool has_draft_engine{false};
    QwenEngineInfo draft{};
    uint32_t draft_depth{0};
    uint64_t rounds{0};        // completed speculative (verify) rounds
    uint64_t fallback_steps{0};// rounds degraded to one plain target decode
    uint64_t drafted{0};       // proposed draft tokens (sum over rounds)
    uint64_t accepted{0};      // accepted draft tokens (sum over rounds)
    uint64_t snapshot_bytes{0};
    uint64_t verify_logits_bytes{0};
};

class QwenSpeculativeExecutor {
public:
    // Allocator-matched deleter (same pattern as QwenMtpExecutor::Deleter).
    struct Deleter {
        void operator()(QwenSpeculativeExecutor *p) const noexcept {
            if (p != nullptr) {
                std::destroy_at(p);
                luisa::deallocate_with_allocator(p);
            }
        }
    };
    using Ptr = luisa::unique_ptr<QwenSpeculativeExecutor, Deleter>;

    // Create the target executor and take ownership of `drafter`.
    // `target_options.kernel` is FORCED to QwenKernelKind::dsl and
    // prefill_chunk is raised to >= draft_depth + 1 (the verify chunk has
    // draft_depth+1 rows and must fit one target forward). draft_depth must be
    // in [1, kQwenSpeculativeMaxDraftDepth] so every verify/replay batch stays
    // inside the multi-row (2..8) GEMV family. `target_weights` is BORROWED and
    // must outlive the executor. Synchronizes nothing; the created executor
    // starts with a clean target session (reset at create).
    [[nodiscard]] static Result<Ptr> create(compute::Device &device, compute::Stream &stream,
                                            const Qwen35Model &model,
                                            const QwenDeviceWeights &target_weights,
                                            const QwenEngineOptions &target_options,
                                            QwenDraftSourcePtr drafter,
                                            uint32_t draft_depth);

    // Consume a nonempty prompt exactly like QwenDslEngine::prefill and
    // prefill the drafter with the same tokens. Downloads the next-token
    // logits, resets the round counter, the statistics and the host
    // consumed-token mirror. Synchronizes before returning.
    [[nodiscard]] Status prefill(compute::Stream &stream,
                                 luisa::span<const uint32_t> prompt_tokens,
                                 luisa::vector<float> &logits_out);

    // Run one speculative round (see the file contract). `pending_token` must
    // be < vocab and is NOT yet emitted or consumed. On success the stream is
    // synchronized (verify/fallback logits were downloaded) and `out` is fully
    // populated.
    [[nodiscard]] Status round(compute::Stream &stream, uint32_t pending_token,
                               const QwenSampleOptions &sample,
                               QwenSpeculativeRoundResult &out);

    // Borrowed target engine (owned by this executor). Nonnull after create.
    [[nodiscard]] QwenEngine *target() noexcept { return _target.get(); }
    [[nodiscard]] const QwenEngine *target() const noexcept { return _target.get(); }
    // Borrowed drafter (owned by this executor). Nonnull after create.
    [[nodiscard]] QwenDraftSource *drafter() noexcept { return _drafter.get(); }
    [[nodiscard]] const QwenDraftSource *drafter() const noexcept { return _drafter.get(); }

    [[nodiscard]] QwenSpeculativeExecutorInfo info() const noexcept;
    // The target's own report; nullptr exactly when options.benchmark was
    // false. Valid until the next executor call that records commands.
    [[nodiscard]] const QwenBenchmarkReport *benchmark_report() const noexcept;

    // Session helpers for CLI driving.
    [[nodiscard]] uint32_t position() const noexcept;
    [[nodiscard]] uint32_t max_context() const noexcept;
    // max_context - position (0 when no session/target).
    [[nodiscard]] uint32_t remaining_capacity() const noexcept;
    // True when a round() can run at all: live session and a free slot for the
    // pending token (position + 1 <= max_context). The LAST slot of the context
    // still runs, through the 0-draft fallback.
    [[nodiscard]] bool can_speculate() const noexcept;
    [[nodiscard]] uint32_t draft_depth() const noexcept { return _draft_depth; }
    [[nodiscard]] uint64_t rounds() const noexcept { return _rounds; }
    [[nodiscard]] uint64_t fallback_steps() const noexcept { return _fallback_steps; }
    [[nodiscard]] uint64_t accepted_total() const noexcept { return _accepted; }
    [[nodiscard]] uint64_t drafted_total() const noexcept { return _drafted; }
    [[nodiscard]] double accept_rate() const noexcept {
        return _drafted == 0u ? 0.0
                              : static_cast<double>(_accepted) / static_cast<double>(_drafted);
    }

private:
    QwenSpeculativeExecutor() noexcept = default;

    [[nodiscard]] QwenDslEngine *dsl_target() noexcept {
        return static_cast<QwenDslEngine *>(_target.get());
    }
    [[nodiscard]] const QwenDslEngine *dsl_target() const noexcept {
        return static_cast<const QwenDslEngine *>(_target.get());
    }
    // The 0-draft single-token step (shared by the room==0 and empty-proposal
    // cases): plain target decode + the drafter's commit for one token.
    [[nodiscard]] Status fallback_step(compute::Stream &stream, uint32_t pending_token,
                                       const QwenSampleOptions &sample,
                                       QwenSpeculativeRoundResult &out);

    // ---- configuration ------------------------------------------------------
    uint32_t _draft_depth{0};

    // ---- owned children -----------------------------------------------------
    // Retained Device declared BEFORE every GPU child (reverse destruction
    // releases all buffers/shaders first).
    compute::Device _device;
    luisa::unique_ptr<QwenEngine, QwenEngineDeleter> _target;
    QwenDraftSourcePtr _drafter;

    // ---- persistent device state --------------------------------------------
    // D2D snapshots of every target GDN recurrent state / conv ring, taken
    // before each verify forward and restored before a partial-accept replay.
    luisa::vector<compute::Buffer<float>> _gdn_state_snaps;
    luisa::vector<compute::Buffer<float>> _gdn_ring_snaps;
    // fp8 KV only: D2D snapshots of the per-region scale arrays (the online
    // append rescales a whole 64-position block, so a rewind must put back the
    // scales its codes were written with).
    luisa::vector<compute::Buffer<float>> _kv_k_scale_snaps;
    luisa::vector<compute::Buffer<float>> _kv_v_scale_snaps;
    // Verify LM logits: [draft_depth+1, vocab] (one row per verify row).
    compute::Buffer<float> _verify_logits;

    // ---- persistent host staging (outlives every queued command) ------------
    // Downloaded verify logits of the CURRENT round; the QwenSpeculativeLogits
    // target view aliases this storage.
    luisa::vector<float> _host_verify;
    // Verify/replay id staging ([pending, d_1..d_k]).
    luisa::vector<uint32_t> _verify_ids;
    // Host mirror of every target-consumed token id (prompt + emitted).
    luisa::vector<uint32_t> _consumed;

    // ---- session/statistics -------------------------------------------------
    uint64_t _round{0};         // speculation-round draw counter (per prefill)
    uint64_t _rounds{0};        // completed verify rounds (per prefill)
    uint64_t _fallback_steps{0};// fallback single-token steps (per prefill)
    uint64_t _accepted{0};      // accepted draft tokens (per prefill)
    uint64_t _drafted{0};       // proposed draft tokens (per prefill)
    uint64_t _draw_index{1u};   // host draw index of the next fallback selection
    uint64_t _snapshot_bytes{0};
};

}// namespace luisa::qwen