// Qwen4-35B-A3B MTP speculative decoding -- integration test (Plan 04B).
//
// Usage: test_qwen4_mtp <dx|vk|cuda>   (explicit argv[1], no skip)
//
// Covers (Plan 04 section 4, across dx / vk / cuda DSL and cuda cuda_nvrtc):
//  1. Disabled-Mode Isolation: enable_mtp == false on a checkpoint WITH MTP
//     weights (and on the same checkpoint stripped of them) loads zero mtp.*
//     tensors, allocates zero snapshot bytes, reports
//     memory_snapshot().vram_mtp_state == 0, produces identical greedy output
//     on both, and Qwen4MtpExecutor::create fails closed
//     (invalid_argument); enable_mtp == true on a checkpoint WITHOUT MTP
//     weights fails closed (StatusCode::not_found).
//  2. Greedy Equivalence (draft_depth = 1, 3, 5): 24 tokens from a 7-token
//     prompt (crossing QSA 4-token block boundaries and PLE dilation-3
//     history) are 100% token-for-token identical to the non-MTP baseline,
//     with identical final position; repeated on cuda with
//     Qwen4KernelMode::cuda_nvrtc.
//  3. Forced Rejection At EVERY a in {0, 1, ..., K} (K = 3, deterministic
//     set_draft_override hook): exact stats counters, exact emitted prefix,
//     then 8 more tokens + probe logits matching the non-MTP baseline.
//  4. Boundary Crossings Under Rollback:
//     - QSA 4-token group boundary: pos0 = 6 (pos0 % 4 == 2), K = 3 drafts
//       cross pos0 + 2 = 8 and are rejected at a = 0 -> compressed_blocks
//       stays (6 + 1) / 4 == 1 (NOT 2), tail_len == (6 + 1) % 4 == 3.
//     - PLE EOS reset inside a rejected draft: d[1] = ple_eos_token_id at
//       a = 0 -> the target's PLE 2-token history is NOT reset.
//  5. Fixed-Seed Stochastic Acceptance + Session Poisoning: temp = 0.8,
//     top_k = 16, top_p = 0.95, seed = 12345 for 6 rounds -> finite valid
//     token ids, deterministic repeatability across two runs,
//     emitted == accepted + 1, vram_mtp_state > 0; step_round() before
//     prefill() fails closed with no session.
#include "qwen_device_test_utils.h"

#include <luisa/luisa-compute.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_engine.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/qwen4/qwen4_mtp.h"
#include "inference/qwen4/qwen4_tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace qwen_test;

namespace {

constexpr uint64_t kMockSeed = 0x5157454E34ull;
// 7-token prompt: positions 0..6 (crosses the QSA 4-token boundary at 4 and
// the PLE dilation-3 history); all ids are plain mock-vocab entries.
const uint32_t kPrompt7[7] = {5u, 17u, 42u, 99u, 3u, 200u, 88u};
// 6-token prompt: pos0 == 6, pos0 % 4 == 2 (the QSA boundary fixture).
const uint32_t kPrompt6[6] = {5u, 17u, 42u, 99u, 3u, 200u};

bool close_report(luisa::span<const float> got, luisa::span<const float> want, float atol,
                  float rtol, const char *name) {
    if (got.size() != want.size()) {
        check(false, name, "size mismatch");
        return false;
    }
    double max_abs = 0.0;
    size_t max_i = 0;
    for (size_t i = 0; i < got.size(); i++) {
        const double d = std::fabs(double(got[i]) - double(want[i]));
        if (d > max_abs) {
            max_abs = d;
            max_i = i;
        }
    }
    bool ok = true;
    for (size_t i = 0; i < got.size(); i++) {
        if (!close(got[i], want[i], atol, rtol)) { ok = false; break; }
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "max|diff|=%.3g at %zu (got=%.9g want=%.9g, atol=%g rtol=%g)",
                  max_abs, max_i, got.empty() ? 0.0 : double(got[max_i]),
                  want.empty() ? 0.0 : double(want[max_i]), double(atol), double(rtol));
    check(ok, name, buf);
    return ok;
}

[[nodiscard]] uint32_t argmax_of(luisa::span<const float> logits) {
    auto r = qwen_argmax(logits);
    if (!r.ok()) {
        check(false, "qwen_argmax", r.status.message);
        return 0u;
    }
    return *r.value;
}

Qwen4EngineCreateInfo make_info(bool enable_mtp, Qwen4KernelMode kernel_mode) {
    Qwen4EngineCreateInfo info;
    info.options.kernel_mode = kernel_mode;
    info.options.weights.format = Qwen4WeightFormat::bf16;
    info.options.weights.max_reserved_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    info.options.ngram.mode = Qwen4NgramMode::host_fiber;
    info.options.ngram.ple_format = Qwen4PleFormat::bf16;
    info.options.enable_mtp = enable_mtp;
    info.options.max_context = 64u;
    info.norm_convention = Qwen4NormConvention::one_plus_w;
    info.kv_dtype = QwenKvDType::f32;
    info.max_prefill_chunk = 8u; // >= draft_depth(5) + 1; prompt fits one chunk
    info.qsa_query_chunk = 8u;
    return info;
}

Qwen4Engine::Ptr make_engine(Device &device, Stream &stream, const Qwen4MockCheckpoint &mock,
                             bool enable_mtp, Qwen4KernelMode kernel_mode, const char *name) {
    auto info = make_info(enable_mtp, kernel_mode);
    auto engine = Qwen4Engine::create_from_mock(device, stream, mock, info);
    check(engine.ok(), name, engine.ok() ? "" : engine.status.message);
    if (!engine.ok()) { return nullptr; }
    return std::move(*engine.value);
}

// A checkpoint copy with every mtp.* tensor stripped (identical trunk + PLE
// table, so Rule-3 isolation comparisons are exact).
Qwen4MockCheckpoint strip_mtp(const Qwen4MockCheckpoint &mock) {
    Qwen4MockCheckpoint out = mock;
    out.has_mtp = false;
    out.geometry.has_mtp = false;
    out.persistent.erase(
        std::remove_if(out.persistent.begin(), out.persistent.end(),
                       [](const Qwen4MockCheckpoint::MockTensor &t) {
                           return t.role >= Qwen4TensorRole::mtp_fc_hidden_norm &&
                                  t.role <= Qwen4TensorRole::mtp_final_hc_up;
                       }),
        out.persistent.end());
    out.experts.erase(std::remove_if(out.experts.begin(), out.experts.end(),
                                     [](const Qwen4MockCheckpoint::MockExpert &x) {
                                         return x.is_mtp;
                                     }),
                      out.experts.end());
    return out;
}

// Generated output of one run plus the probe distribution p(. | prompt + all
// generated tokens) and the final engine bookkeeping.
struct GenResult {
    luisa::vector<uint32_t> tokens;
    luisa::vector<float> probe_logits;
    uint32_t final_pos{0};
    Qwen4PleTokenHistory history{};
    bool ok{false};
};

// Non-MTP greedy baseline: reset + prefill + sequential decode of num_tokens
// tokens, then one probe decode of the last token. (Qwen4Engine::prefill does
// NOT reset the sequence state, so a reused engine must be reset explicitly.)
GenResult run_greedy_baseline(Qwen4Engine &engine, luisa::span<const uint32_t> prompt,
                              uint32_t num_tokens) {
    GenResult r;
    if (auto s = engine.reset(); !s.ok()) {
        check(false, "baseline reset", s.message);
        return r;
    }
    luisa::vector<float> logits;
    if (auto s = engine.prefill(prompt, &logits); !s.ok()) {
        check(false, "baseline prefill", s.message);
        return r;
    }
    uint32_t next = argmax_of(logits);
    r.tokens.push_back(next);
    for (uint32_t i = 1u; i < num_tokens; ++i) {
        luisa::vector<float> step_logits;
        if (auto s = engine.decode(next, &step_logits); !s.ok()) {
            check(false, "baseline decode", s.message);
            return r;
        }
        next = argmax_of(step_logits);
        r.tokens.push_back(next);
    }
    // Probe: consume the final token so the probe distribution conditions on
    // the WHOLE generated sequence (mirrors the MTP probe below).
    if (auto s = engine.decode(next, &r.probe_logits); !s.ok()) {
        check(false, "baseline probe", s.message);
        return r;
    }
    r.final_pos = engine.state()->pos();
    r.history = engine.state()->ple_token_history();
    r.ok = true;
    return r;
}

// Probe the MTP engine's distribution after the whole emitted sequence.
bool mtp_probe(Qwen4MtpExecutor &exec, Qwen4Engine &engine, GenResult &r) {
    const uint32_t pending = exec.pending_token();
    Qwen4ForwardOptions fwd;
    fwd.compute_logits = true;
    fwd.bench_phase = Qwen4BenchPhase::decode;
    if (auto s = engine.forward_tokens(luisa::span<const uint32_t>{&pending, 1u}, fwd,
                                       &r.probe_logits);
        !s.ok()) {
        check(false, "mtp probe", s.message);
        return false;
    }
    r.final_pos = engine.state()->pos();
    r.history = engine.state()->ple_token_history();
    return true;
}

// MTP greedy/stochastic runner: prefill, then rounds until at least
// min_tokens tokens were emitted (the last round may overshoot; the caller
// compares against a baseline of exactly tokens.size()).
GenResult run_mtp(Qwen4MtpExecutor &exec, Qwen4Engine &engine, luisa::span<const uint32_t> prompt,
                  uint32_t min_tokens) {
    GenResult r;
    uint32_t first = 0u;
    if (auto s = exec.prefill(prompt, first); !s.ok()) {
        check(false, "mtp prefill", s.message);
        return r;
    }
    r.tokens.push_back(first);
    while (r.tokens.size() < min_tokens) {
        auto res = exec.step_round();
        if (!res.ok()) {
            check(false, "mtp step_round", res.status.message);
            return r;
        }
        for (const uint32_t t : res.value->emitted_tokens) { r.tokens.push_back(t); }
    }
    r.ok = mtp_probe(exec, engine, r);
    return r;
}

void compare_gen(const GenResult &got, const GenResult &want, float atol, float rtol,
                 const char *name) {
    bool tokens_equal = got.tokens.size() == want.tokens.size();
    for (size_t i = 0u; tokens_equal && i < got.tokens.size(); ++i) {
        tokens_equal = got.tokens[i] == want.tokens[i];
    }
    check(tokens_equal, (luisa::string{name} + ": tokens identical").c_str());
    close_report(got.probe_logits, want.probe_logits, atol, rtol,
                 (luisa::string{name} + ": probe logits").c_str());
    check(got.final_pos == want.final_pos, (luisa::string{name} + ": final pos identical").c_str(),
          luisa::string{"got "} + std::to_string(got.final_pos).c_str() + " want " +
              std::to_string(want.final_pos).c_str());
    check(got.history.prev1 == want.history.prev1 && got.history.prev2 == want.history.prev2,
          (luisa::string{name} + ": PLE history identical").c_str());
}

// ---------------------------------------------------------------------------
// 1. Disabled-Mode Isolation
// ---------------------------------------------------------------------------
void test_disabled_isolation(Device &device, Stream &stream, const Qwen4MockCheckpoint &mock) {
    std::printf("-- disabled-mode isolation\n");
    const auto stripped = strip_mtp(mock);
    // A: checkpoint WITH mtp.* weights, engine with enable_mtp == false.
    auto eng_a = make_engine(device, stream, mock, false, Qwen4KernelMode::dsl,
                             "disabled(A: with-mtp ckpt) engine create");
    if (!eng_a) { return; }
    check(!eng_a->weights()->has_mtp(), "disabled(A): weight store carries zero mtp.* tensors");
    check(eng_a->memory_snapshot().vram_mtp_state == 0u,
          "disabled(A): memory_snapshot().vram_mtp_state == 0");
    {
        Qwen4StateSnapshot snap;
        const auto s = eng_a->state()->allocate_snapshot(device, snap);
        check(!s.ok() && s.code == StatusCode::invalid_argument,
              "disabled(A): allocate_snapshot fails closed");
        check(Qwen4SequenceState::snapshot_bytes(snap) == 0u,
              "disabled(A): snapshot bytes == 0");
    }
    {
        Qwen4MtpConfig cfg;
        auto exec = Qwen4MtpExecutor::create(*eng_a, cfg);
        check(!exec.ok() && exec.status.code == StatusCode::invalid_argument,
              "disabled(A): Qwen4MtpExecutor::create fails closed (invalid_argument)");
    }
    // B: the same checkpoint stripped of mtp.*, engine with enable_mtp == false.
    auto eng_b = make_engine(device, stream, stripped, false, Qwen4KernelMode::dsl,
                             "disabled(B: no-mtp ckpt) engine create");
    if (!eng_b) { return; }
    check(!eng_b->weights()->has_mtp(), "disabled(B): weight store carries zero mtp.* tensors");
    check(eng_b->memory_snapshot().vram_mtp_state == 0u,
          "disabled(B): memory_snapshot().vram_mtp_state == 0");
    // Identical greedy output on both checkpoints (the ONLY difference is the
    // ignored mtp.* inventory).
    const auto run_a = run_greedy_baseline(*eng_a, luisa::span<const uint32_t>{kPrompt7, 7u}, 16u);
    const auto run_b = run_greedy_baseline(*eng_b, luisa::span<const uint32_t>{kPrompt7, 7u}, 16u);
    bool identical = run_a.ok && run_b.ok && run_a.tokens.size() == run_b.tokens.size();
    for (size_t i = 0u; identical && i < run_a.tokens.size(); ++i) {
        identical = run_a.tokens[i] == run_b.tokens[i];
    }
    check(identical, "disabled: identical greedy output with/without mtp.* weights");
    // C: enable_mtp == true on a checkpoint WITHOUT mtp.* weights -> not_found.
    {
        auto info = make_info(true, Qwen4KernelMode::dsl);
        auto eng_c = Qwen4Engine::create_from_mock(device, stream, stripped, info);
        check(!eng_c.ok() && eng_c.status.code == StatusCode::not_found,
              "enable_mtp on a no-mtp checkpoint fails closed (not_found)");
    }
}

// ---------------------------------------------------------------------------
// 2. Greedy Equivalence (K = 1, 3, 5)
// ---------------------------------------------------------------------------
void test_greedy_equivalence(Device &device, Stream &stream, const Qwen4MockCheckpoint &mock,
                             Qwen4KernelMode kernel_mode, const char *mode_name) {
    std::printf("-- greedy equivalence (%s)\n", mode_name);
    auto baseline_engine = make_engine(device, stream, mock, false, kernel_mode,
                                       "equivalence baseline engine create");
    auto mtp_engine = make_engine(device, stream, mock, true, kernel_mode,
                                  "equivalence mtp engine create");
    if (!baseline_engine || !mtp_engine) { return; }
    for (const uint32_t K : {1u, 3u, 5u}) {
        Qwen4MtpConfig cfg;
        cfg.draft_depth = K;
        cfg.sample_options.temperature = 0.0f;
        auto exec_r = Qwen4MtpExecutor::create(*mtp_engine, cfg);
        check(exec_r.ok(), "equivalence executor create",
              exec_r.ok() ? "" : exec_r.status.message);
        if (!exec_r.ok()) { continue; }
        auto &exec = **exec_r.value;
        auto got = run_mtp(exec, *mtp_engine, luisa::span<const uint32_t>{kPrompt7, 7u}, 24u);
        if (!got.ok) { continue; }
        auto want = run_greedy_baseline(*baseline_engine, luisa::span<const uint32_t>{kPrompt7, 7u},
                                        static_cast<uint32_t>(got.tokens.size()));
        const auto name = luisa::string{"greedy equivalence K="} + std::to_string(K).c_str() +
                          " (" + mode_name + ")";
        compare_gen(got, want, 1e-5f, 1e-4f, name.c_str());
        // The MTP VRAM accounting is live while the executor exists.
        check(mtp_engine->memory_snapshot().vram_mtp_state == exec.vram_bytes(),
              "equivalence: vram_mtp_state reflects the executor footprint");
        check(exec.vram_bytes() > 0u, "equivalence: executor vram_bytes > 0");
    }
    // Destroying the last executor clears the accounting (Rule 5).
    check(mtp_engine->memory_snapshot().vram_mtp_state == 0u,
          "equivalence: vram_mtp_state cleared after executor destruction");
}

// ---------------------------------------------------------------------------
// 3. Forced Rejection At EVERY a in {0, 1, ..., K}
// ---------------------------------------------------------------------------
struct ForceCtx {
    const luisa::vector<uint32_t> *reference{nullptr};// baseline output [t0, t1, ...]
    uint32_t force_accept{0u};                        // a
    uint32_t wrong_token{0u};                         // d_{a+1}
    uint32_t filler_token{3u};                        // d_j for j > a+1
    bool active{false};
};

void force_hook(void *ctx_v, uint32_t draft_step, uint32_t &draft_token,
                luisa::span<float> /*draft_logits*/) {
    auto *ctx = static_cast<ForceCtx *>(ctx_v);
    if (ctx == nullptr || !ctx->active || ctx->reference == nullptr) { return; }
    const uint32_t j = draft_step; // produces d_{j+1}
    if (j < ctx->force_accept) {
        draft_token = (*ctx->reference)[1u + j]; // the baseline greedy continuation
    } else if (j == ctx->force_accept) {
        draft_token = ctx->wrong_token;
    } else {
        draft_token = ctx->filler_token;
    }
}

void run_forced_case(Device &device, Stream &stream, const Qwen4MockCheckpoint &mock,
                     Qwen4Engine &baseline_engine, const GenResult &baseline, uint32_t a,
                     uint32_t K, Qwen4KernelMode kernel_mode, const char *mode_name) {
    const char *case_names[] = {"a=0 (all rejected)", "a=1", "a=K-1", "a=K (all accepted)"};
    const auto case_name =
        luisa::string{"forced rejection "} + case_names[a] + " (" + mode_name + ")";
    auto engine = make_engine(device, stream, mock, true, kernel_mode,
                              (case_name + ": engine create").c_str());
    if (!engine) { return; }
    Qwen4MtpConfig cfg;
    cfg.draft_depth = K;
    cfg.sample_options.temperature = 0.0f;
    auto exec_r = Qwen4MtpExecutor::create(*engine, cfg);
    check(exec_r.ok(), (case_name + ": executor create").c_str(),
          exec_r.ok() ? "" : exec_r.status.message);
    if (!exec_r.ok()) { return; }
    auto &exec = **exec_r.value;

    ForceCtx fctx;
    fctx.reference = &baseline.tokens;
    fctx.force_accept = a;
    const uint32_t vocab = mock.geometry.vocab_size;
    fctx.wrong_token = (baseline.tokens[1u + a] + 1u) % vocab; // != argmax(row a)
    fctx.active = true;
    exec.set_draft_override(&force_hook, &fctx);

    uint32_t first = 0u;
    if (auto s = exec.prefill(luisa::span<const uint32_t>{kPrompt7, 7u}, first); !s.ok()) {
        check(false, (case_name + ": prefill").c_str(), s.message);
        return;
    }
    check(first == baseline.tokens[0], (case_name + ": first token == baseline").c_str());
    auto r0 = exec.step_round();
    check(r0.ok(), (case_name + ": forced round").c_str(), r0.ok() ? "" : r0.status.message);
    if (!r0.ok()) { return; }
    check(r0.value->drafted == K, (case_name + ": drafted == K").c_str());
    check(r0.value->accepted == a, (case_name + ": accepted == a").c_str());
    check(r0.value->emitted_tokens.size() == a + 1u,
          (case_name + ": emitted == accepted + 1").c_str());
    bool emitted_match = r0.value->emitted_tokens.size() == a + 1u;
    for (uint32_t j = 0u; emitted_match && j <= a; ++j) {
        emitted_match = r0.value->emitted_tokens[j] == baseline.tokens[1u + j];
    }
    check(emitted_match, (case_name + ": emitted == baseline continuation").c_str());
    check(r0.value->rolled_back == (a < K), (case_name + ": rolled_back flag exact").c_str());
    {
        const auto &st = exec.stats();
        check(st.rounds == 1u && st.total_drafted == K && st.total_accepted == a &&
                  st.total_emitted == a + 1u,
              (case_name + ": stats counters exact").c_str());
        check(st.rollback_rounds == (a < K ? 1u : 0u),
              (case_name + ": rollback_rounds exact").c_str());
        check(st.full_accept_rounds == (a == K ? 1u : 0u),
              (case_name + ": full_accept_rounds exact").c_str());
    }
    // MTP QSA stays in exact lockstep with the accepted prefix.
    check(exec.mtp_pos() == a + 1u, (case_name + ": mtp_pos == a + 1").c_str());
    check(exec.draft()->qsa_cache().kv_len() == a + 1u,
          (case_name + ": draft QSA kv_len == mtp_pos").c_str());

    // Continue 8 more tokens with the hook inactive.
    fctx.active = false;
    GenResult got;
    got.tokens.push_back(first);
    for (const uint32_t t : r0.value->emitted_tokens) { got.tokens.push_back(t); }
    const uint32_t target = 1u + (a + 1u) + 8u;
    while (got.tokens.size() < target) {
        auto r = exec.step_round();
        check(r.ok(), (case_name + ": continuation round").c_str(),
              r.ok() ? "" : r.status.message);
        if (!r.ok()) { return; }
        for (const uint32_t t : r.value->emitted_tokens) { got.tokens.push_back(t); }
    }
    got.ok = mtp_probe(exec, *engine, got);
    if (!got.ok) { return; }
    auto want = run_greedy_baseline(baseline_engine, luisa::span<const uint32_t>{kPrompt7, 7u},
                                    static_cast<uint32_t>(got.tokens.size()));
    compare_gen(got, want, 1e-5f, 1e-4f, case_name.c_str());
}

void test_forced_rejection(Device &device, Stream &stream, const Qwen4MockCheckpoint &mock,
                           Qwen4KernelMode kernel_mode, const char *mode_name) {
    std::printf("-- forced rejection at every a in {0..K} (%s)\n", mode_name);
    constexpr uint32_t K = 3u;
    auto baseline_engine = make_engine(device, stream, mock, false, kernel_mode,
                                       "forced baseline engine create");
    if (!baseline_engine) { return; }
    const auto baseline =
        run_greedy_baseline(*baseline_engine, luisa::span<const uint32_t>{kPrompt7, 7u}, 24u);
    if (!baseline.ok) { return; }
    for (const uint32_t a : {0u, 1u, 2u, 3u}) {
        run_forced_case(device, stream, mock, *baseline_engine, baseline, a, K, kernel_mode,
                        mode_name);
    }
}

// ---------------------------------------------------------------------------
// 4. Boundary Crossings Under Rollback
// ---------------------------------------------------------------------------
void test_boundary_crossings(Device &device, Stream &stream, const Qwen4MockCheckpoint &mock,
                             Qwen4KernelMode kernel_mode, const char *mode_name) {
    std::printf("-- boundary crossings under rollback (%s)\n", mode_name);
    constexpr uint32_t K = 3u;
    const uint32_t vocab = mock.geometry.vocab_size;
    const int64_t ple_eos = Qwen4PleHashParams::default_for_geometry(mock.geometry).ple_eos_token_id;
    auto baseline_engine = make_engine(device, stream, mock, false, kernel_mode,
                                       "boundary baseline engine create");
    if (!baseline_engine) { return; }
    const auto baseline =
        run_greedy_baseline(*baseline_engine, luisa::span<const uint32_t>{kPrompt6, 6u}, 24u);
    if (!baseline.ok) { return; }
    // Ground-truth PLE history after consuming [prompt6, t0] on the baseline.
    Qwen4PleTokenHistory baseline_history_after_first{};
    {
        if (auto s = baseline_engine->reset(); !s.ok()) {
            check(false, "boundary baseline reset", s.message);
            return;
        }
        luisa::vector<float> logits;
        if (auto s = baseline_engine->prefill(luisa::span<const uint32_t>{kPrompt6, 6u}, &logits);
            !s.ok()) {
            check(false, "boundary baseline prefill", s.message);
            return;
        }
        const uint32_t t0 = argmax_of(logits);
        luisa::vector<float> step;
        if (auto s = baseline_engine->decode(t0, &step); !s.ok()) {
            check(false, "boundary baseline decode", s.message);
            return;
        }
        baseline_history_after_first = baseline_engine->state()->ple_token_history();
    }

    for (const bool eos_case : {false, true}) {
        const auto case_name = luisa::string{"boundary "} +
                               (eos_case ? "PLE-EOS-in-rejected-draft" : "QSA-4-token") + " (" +
                               mode_name + ")";
        auto engine = make_engine(device, stream, mock, true, kernel_mode,
                                  (case_name + ": engine create").c_str());
        if (!engine) { continue; }
        Qwen4MtpConfig cfg;
        cfg.draft_depth = K;
        auto exec_r = Qwen4MtpExecutor::create(*engine, cfg);
        check(exec_r.ok(), (case_name + ": executor create").c_str(),
              exec_r.ok() ? "" : exec_r.status.message);
        if (!exec_r.ok()) { continue; }
        auto &exec = **exec_r.value;
        ForceCtx fctx;
        fctx.reference = &baseline.tokens;
        fctx.force_accept = 0u; // reject everything
        fctx.wrong_token = eos_case ? static_cast<uint32_t>(ple_eos)
                                    : (baseline.tokens[1] + 1u) % vocab;
        fctx.active = true;
        exec.set_draft_override(&force_hook, &fctx);
        uint32_t first = 0u;
        if (auto s = exec.prefill(luisa::span<const uint32_t>{kPrompt6, 6u}, first); !s.ok()) {
            check(false, (case_name + ": prefill").c_str(), s.message);
            continue;
        }
        auto r0 = exec.step_round();
        check(r0.ok(), (case_name + ": forced round").c_str(), r0.ok() ? "" : r0.status.message);
        if (!r0.ok()) { continue; }
        check(r0.value->accepted == 0u && r0.value->rolled_back,
              (case_name + ": rejected at a = 0 with rollback").c_str());
        // pos advanced by exactly 1 (only the pending token was accepted).
        check(engine->state()->pos() == 7u, (case_name + ": pos == 7").c_str());
        if (!eos_case) {
            // The verify transiently completed QSA block #1 (position 7); the
            // rollback MUST have reverted the compressed-block count.
            check(engine->state()->qsa().compressed_blocks() == (6u + 1u) / 4u,
                  (case_name + ": compressed_blocks == (6+1)/4 == 1 (NOT 2)").c_str());
            check(engine->state()->qsa().tail_len() == (6u + 1u) % 4u,
                  (case_name + ": tail_len == (6+1)%4 == 3").c_str());
        } else {
            // The rejected d[1] == ple_eos MUST NOT have reset the target's
            // PLE predecessor history.
            const auto &hist = engine->state()->ple_token_history();
            check(!(hist.prev2 == ple_eos && hist.prev1 == ple_eos),
                  (case_name + ": PLE history NOT reset to (eos, eos)").c_str());
            check(hist.prev1 == baseline_history_after_first.prev1 &&
                      hist.prev2 == baseline_history_after_first.prev2,
                  (case_name + ": PLE history == baseline").c_str());
        }
        // MTP QSA in lockstep.
        check(exec.mtp_pos() == 1u && exec.draft()->qsa_cache().kv_len() == 1u,
              (case_name + ": draft QSA at _mtp_pos == 1").c_str());
        // Continue 8 more tokens and compare everything.
        fctx.active = false;
        GenResult got;
        got.tokens.push_back(first);
        for (const uint32_t t : r0.value->emitted_tokens) { got.tokens.push_back(t); }
        while (got.tokens.size() < 10u) {
            auto r = exec.step_round();
            check(r.ok(), (case_name + ": continuation round").c_str(),
                  r.ok() ? "" : r.status.message);
            if (!r.ok()) { break; }
            for (const uint32_t t : r.value->emitted_tokens) { got.tokens.push_back(t); }
        }
        if (got.ok = mtp_probe(exec, *engine, got); !got.ok) { continue; }
        auto want = run_greedy_baseline(*baseline_engine, luisa::span<const uint32_t>{kPrompt6, 6u},
                                        static_cast<uint32_t>(got.tokens.size()));
        compare_gen(got, want, 1e-5f, 1e-4f, case_name.c_str());
    }
}

// ---------------------------------------------------------------------------
// 5. Fixed-Seed Stochastic Acceptance + Session Poisoning
// ---------------------------------------------------------------------------
void test_stochastic_and_poisoning(Device &device, Stream &stream,
                                   const Qwen4MockCheckpoint &mock) {
    std::printf("-- fixed-seed stochastic acceptance + poisoning\n");
    const uint32_t vocab = mock.geometry.vocab_size;
    const auto run_once = [&]() -> luisa::vector<uint32_t> {
        luisa::vector<uint32_t> out;
        auto engine = make_engine(device, stream, mock, true, Qwen4KernelMode::dsl,
                                  "stochastic engine create");
        if (!engine) { return out; }
        Qwen4MtpConfig cfg;
        cfg.draft_depth = 3u;
        cfg.sample_options.temperature = 0.8f;
        cfg.sample_options.top_k = 16u;
        cfg.sample_options.top_p = 0.95f;
        cfg.sample_options.seed = 12345ull;
        auto exec_r = Qwen4MtpExecutor::create(*engine, cfg);
        check(exec_r.ok(), "stochastic executor create",
              exec_r.ok() ? "" : exec_r.status.message);
        if (!exec_r.ok()) { return out; }
        auto &exec = **exec_r.value;
        check(engine->memory_snapshot().vram_mtp_state > 0u,
              "stochastic: vram_mtp_state > 0 while the executor lives");
        uint32_t first = 0u;
        if (auto s = exec.prefill(luisa::span<const uint32_t>{kPrompt7, 7u}, first); !s.ok()) {
            check(false, "stochastic prefill", s.message);
            return out;
        }
        out.push_back(first);
        for (uint32_t round = 0u; round < 6u; ++round) {
            auto r = exec.step_round();
            check(r.ok(), "stochastic round", r.ok() ? "" : r.status.message);
            if (!r.ok()) { return out; }
check(r.value->emitted_tokens.size() ==
              static_cast<size_t>(r.value->accepted) + 1u,
          "stochastic: emitted == accepted + 1");
      check(r.value->draft_result_download_bytes ==
                static_cast<uint64_t>(r.value->drafted) * mock.geometry.vocab_size * sizeof(float),
            "stochastic draft retains full per-row logits readback");
            bool valid = true;
            for (const uint32_t t : r.value->emitted_tokens) {
                valid = valid && t < vocab;
                out.push_back(t);
            }
            check(valid, "stochastic: finite valid token ids");
        }
        const auto &st = exec.stats();
        check(st.rounds == 6u && st.total_emitted == out.size() - 1u,
              "stochastic: stats consistent");
        check(st.acceptance_rate() >= 0.0 && st.acceptance_rate() <= 1.0 &&
                  st.tokens_per_round() >= 1.0,
              "stochastic: rate helpers sane");
        return out;
    };
    const auto run_a = run_once();
    const auto run_b = run_once();
    check(!run_a.empty() && run_a == run_b,
          "stochastic: deterministic repeatability across two runs (same seed)");
    // Session poisoning contract: step_round() before prefill() fails closed.
    auto engine = make_engine(device, stream, mock, true, Qwen4KernelMode::dsl,
                              "poisoning engine create");
    if (!engine) { return; }
    Qwen4MtpConfig cfg;
    cfg.draft_depth = 3u;
    auto exec_r = Qwen4MtpExecutor::create(*engine, cfg);
    check(exec_r.ok(), "poisoning executor create", exec_r.ok() ? "" : exec_r.status.message);
    if (!exec_r.ok()) { return; }
    auto &exec = **exec_r.value;
    check(!exec.has_session(), "poisoning: no session before prefill");
    auto r = exec.step_round();
    check(!r.ok() && !exec.has_session(),
          "poisoning: step_round before prefill fails closed without a session");
    // ... and prefill() cleanly re-arms the session afterwards.
    uint32_t first = 0u;
    check(exec.prefill(luisa::span<const uint32_t>{kPrompt7, 7u}, first).ok() &&
              exec.has_session(),
          "poisoning: prefill re-arms the session");
    auto r2 = exec.step_round();
    check(r2.ok() && exec.has_session(), "poisoning: round runs after re-arm");
}

  // PR-7A: MTP verify/draft under R1 (disable_offload) records ZERO router
  // downloads, matches the R2 MTP sequence token-for-token and matches the
  // non-MTP baseline; the R2 draft path keeps recording router downloads.
  void test_r1_zero_router_sync_mtp(Device &device, Stream &stream,
                                    const Qwen4MockCheckpoint &mock,
                                    Qwen4KernelMode kernel_mode, const char *mode_name) {
      std::printf("-- R1 zero-router-sync MTP verify (%s)\n", mode_name);
      auto info = make_info(true, kernel_mode);
      info.options.weights.disable_offload = true;
      auto r1_engine = Qwen4Engine::create_from_mock(device, stream, mock, info);
      check(r1_engine.ok(), "mtp r1 engine create",
            r1_engine.ok() ? "" : r1_engine.status.message);
      if (!r1_engine.ok()) { return; }
      auto &r1 = **r1_engine.value;
      auto r2_engine = make_engine(device, stream, mock, true, kernel_mode,
                                   "mtp r2 engine create");
      if (!r2_engine) { return; }
      auto &r2 = *r2_engine;
      check(r1.grouped_moe_r1() && !r2.grouped_moe_r1(), "mtp r1/r2 admission split");
      // Draft creation allocates no routing staging in R1.
      const auto snap_r1 = r1.memory_snapshot();
      const auto snap_r2 = r2.memory_snapshot();
      check(snap_r1.vram_mtp_state == 0u, "mtp r1 engine has no MTP state before the executor");
      (void)snap_r2;
      for (const uint32_t K : {1u, 3u}) {
          Qwen4MtpConfig cfg;
          cfg.draft_depth = K;
          cfg.sample_options.temperature = 0.0f;
          auto e1 = Qwen4MtpExecutor::create(r1, cfg);
          auto e2 = Qwen4MtpExecutor::create(r2, cfg);
          check(e1.ok() && e2.ok(), "mtp r1/r2 executor create");
          if (!e1.ok() || !e2.ok()) { continue; }
          auto &x1 = **e1.value;
          auto &x2 = **e2.value;
          // prefill + 24 tokens: verify (T = K+1) exercises grouped MoE with
          // T > 1; draft steps exercise the MTP layer's grouped MoE.
          const uint32_t prompt_len = 7u;
          uint32_t first1 = 0u, first2 = 0u;
          auto s1 = x1.prefill(luisa::span<const uint32_t>{kPrompt7, prompt_len}, first1);
          auto s2 = x2.prefill(luisa::span<const uint32_t>{kPrompt7, prompt_len}, first2);
          check(s1.ok() && s2.ok(), "mtp r1/r2 prefill");
          if (!s1.ok() || !s2.ok()) { continue; }
          check(first1 == first2, "mtp r1/r2 first token identical");
          auto seq1 = luisa::vector<uint32_t>{first1};
          auto seq2 = luisa::vector<uint32_t>{first2};
          while (seq1.size() < 24u) {
              auto a = x1.step_round();
              auto b = x2.step_round();
              check(a.ok() && b.ok(), "mtp r1/r2 step_round");
              if (!a.ok() || !b.ok()) { break; }
              for (const uint32_t t : a.value->emitted_tokens) { seq1.push_back(t); }
              for (const uint32_t t : b.value->emitted_tokens) { seq2.push_back(t); }
              check(a.value->accepted == b.value->accepted &&
                        a.value->emitted_tokens == b.value->emitted_tokens,
                    "mtp r1/r2 round acceptance identical");
              check(a.value->draft_result_download_bytes == 8ull * K &&
                        b.value->draft_result_download_bytes == 8ull * K,
                    "mtp greedy draft downloads exactly 8 bytes per draft");
          }
          check(seq1.size() == seq2.size() && seq1 == seq2, "mtp r1/r2 emitted tokens identical");
          // R1 draft recorded ZERO router downloads; R2 draft recorded one per
          // draft step (the verify forward is the trunk engine's own count).
          check(x1.draft()->router_download_count() == 0u,
                "mtp r1 draft recorded zero router downloads");
          check(x2.draft()->router_download_count() > 0u,
                "mtp r2 draft recorded router downloads");
          check(r1.router_download_count() == 0u,
                "mtp r1 trunk recorded zero router downloads");
      }
  }

}// namespace

int main(int argc, char *argv[]) {
    unbuffered_output();
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr, "usage: %s <dx|vk|cuda>\n", argv[0]);
        return 2;
    }
    Context ctx{argv[0]};
    auto dev = ctx.create_device(argv[1]);
    if (!dev) {
        std::fprintf(stderr, "failed to create device for backend '%s'\n", argv[1]);
        return 2;
    }
    auto stream = dev.create_stream();
    std::printf("backend: %s\n", luisa::string(dev.backend_name()).c_str());

    auto mock_r = Qwen4MockCheckpoint::generate(Qwen4Geometry::mock_small(true), kMockSeed,
                                                Qwen4PleFormat::bf16,
                                                Qwen4NormConvention::one_plus_w);
    if (!mock_r.ok()) {
        std::fprintf(stderr, "mock generate failed: %s\n", mock_r.status.message.c_str());
        return 2;
    }
    auto &mock = *mock_r.value;

    test_disabled_isolation(dev, stream, mock);
    test_greedy_equivalence(dev, stream, mock, Qwen4KernelMode::dsl, "dsl");
    test_forced_rejection(dev, stream, mock, Qwen4KernelMode::dsl, "dsl");
    test_boundary_crossings(dev, stream, mock, Qwen4KernelMode::dsl, "dsl");
    test_stochastic_and_poisoning(dev, stream, mock);
 test_r1_zero_router_sync_mtp(dev, stream, mock, Qwen4KernelMode::dsl, "dsl");
    if (luisa::string_view{argv[1]} == "cuda") {
        // Rule 4: the identical suites run on the CUDA NVRTC kernel mode.
        test_greedy_equivalence(dev, stream, mock, Qwen4KernelMode::cuda_nvrtc, "cuda_nvrtc");
        test_forced_rejection(dev, stream, mock, Qwen4KernelMode::cuda_nvrtc, "cuda_nvrtc");
        test_boundary_crossings(dev, stream, mock, Qwen4KernelMode::cuda_nvrtc, "cuda_nvrtc");
 test_r1_zero_router_sync_mtp(dev, stream, mock, Qwen4KernelMode::cuda_nvrtc, "cuda_nvrtc");
    }
    return summarize("qwen4 mtp", argv[1]);
}
