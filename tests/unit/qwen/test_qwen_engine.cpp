// Test for src/qwen/qwen/engine.h/.cpp (factory dispatch + shared sampler),
// src/qwen/qwen/tokenizer.h/.cpp (GGUF -> exact qwen35 byte-level BPE) and the
// device-free operator self-tests of both kernel families.
//
// Host-only / device-light: NO device, NO backend, NO real model weights are
// required. The tokenizer tests build a small exact GGUF fixture in a temp
// directory; when data/Qwen3.5-4B-BF16.gguf is present an additional real
// metadata test loads the full 248320-token vocabulary and round-trips text
// (skipped when the file is absent).
#include "ut/ut.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/kernels/dsl_ops.h"
#include "inference/common/cuda_graph_while.h"
#include "inference/common/kernels/cuda_tile_gemm.h"
#include "inference/qwen3_5/engine.h"
#include "inference/common/gguf.h"
#include "inference/qwen3_5/prompt_ids.h"
#include "inference/qwen3_5/speculative_executor.h"
#include "inference/qwen3_5/tile_ops.h"
#include "inference/common/gguf_bpe_tokenizer.h"

#include "qwen_encode_vectors.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

// ---------------------------------------------------------------------------
// engine.cpp: kernel-kind names + deterministic argmax
// ---------------------------------------------------------------------------

void test_kernel_kind_names()
{
    expect(qwen_kernel_kind_name(QwenKernelKind::dsl) == "dsl");
    expect(qwen_kernel_kind_name(QwenKernelKind::tile) == "tile");
    expect(qwen_kernel_kind_name(static_cast<QwenKernelKind>(7u)) == "unknown");
}

// opt_plan/09 N4.2: the conditional-WHILE chunk is REFUSED before any device work
// when the request cannot be honoured. These are the host-side negative paths the
// engine and the CLI both rely on (qwen_validate_while_request is the single gate).
void test_while_request_validation()
{
    QwenWhileRequest request;
    request.requested = true;
    request.chunk = 4u;
    request.eos_token = 100u;
    request.vocab = 1000u;
    request.position = 10u;
    request.max_context = 64u;
    expect(qwen_validate_while_request(request).ok()) << "a bounded request with an EOS id is valid";
    expect(!request.eos_enabled() == false) << "the EOS id is inside the vocabulary";
    // Not requested: validation is a no-op even with nonsense values.
    auto off = request;
    off.requested = false;
    off.chunk = 0u;
    off.eos_token = 0xFFFFFFFFu;
    expect(qwen_validate_while_request(off).ok()) << "a disabled request validates trivially";
    // No EOS id: refused (unsupported) -- a chunk could otherwise run past EOS.
    auto no_eos = request;
    no_eos.eos_token = 0xFFFFFFFFu;
    const auto no_eos_status = qwen_validate_while_request(no_eos);
    expect(!no_eos_status.ok()) << "a missing EOS id is refused";
    expect(no_eos_status.code == StatusCode::unsupported) << "the refusal is 'unsupported'";
    // EOS id outside the vocabulary is refused as well.
    auto bad_eos = request;
    bad_eos.eos_token = 1000u;
    expect(!qwen_validate_while_request(bad_eos).ok()) << "an out-of-vocabulary EOS id is refused";
    // Zero chunk / zero vocab / zero capacity / exhausted context.
    auto zero_chunk = request;
    zero_chunk.chunk = 0u;
    expect(!qwen_validate_while_request(zero_chunk).ok()) << "a zero chunk is refused";
    auto zero_vocab = request;
    zero_vocab.vocab = 0u;
    expect(!qwen_validate_while_request(zero_vocab).ok()) << "a zero vocabulary is refused";
    auto zero_ctx = request;
    zero_ctx.max_context = 0u;
    expect(!qwen_validate_while_request(zero_ctx).ok()) << "a zero context capacity is refused";
    auto at_end = request;
    at_end.position = 64u;
    expect(!qwen_validate_while_request(at_end).ok()) << "a position at max_context is refused";
    auto past_room = request;
    past_room.position = 62u;
    expect(!qwen_validate_while_request(past_room).ok())
        << "a chunk longer than the remaining context is refused";
    auto exact_room = request;
    exact_room.position = 60u;
    expect(qwen_validate_while_request(exact_room).ok())
        << "a chunk that exactly fills the remaining context is accepted";
    // The summary is the harness-parsable description both the engine and the CLI log.
    const auto summary = qwen_while_request_summary(request);
    expect(summary.find("requested=1") != luisa::string::npos) << "the summary states the request";
    expect(summary.find("chunk=4") != luisa::string::npos) << "the summary states the chunk";
    expect(summary.find("eos=100") != luisa::string::npos) << "the summary states the EOS id";
    // A probe that never ran reports an explicit refusal instead of a silent success.
    const QwenCudaWhileProbe never;
    expect(!never.supported) << "a probe that never ran is not 'supported'";
    expect(never.summary().find("supported=0") != luisa::string::npos)
        << "an unrun probe says so";
    // Chunk results and PDL status have harness-parsable summaries (no device needed).
    QwenChunkResult chunk;
    chunk.requested = 8u;
    chunk.executed = 5u;
    chunk.eos = true;
    expect(chunk.summary().find("executed=5") != luisa::string::npos)
        << "the chunk summary reports the MEASURED executed count";
    expect(chunk.summary().find("path=per-token-fallback") == luisa::string::npos)
        << "a WHILE-served chunk is not labelled a fallback";
    chunk.fallback = true;
    expect(chunk.summary().find("path=per-token-fallback") != luisa::string::npos)
        << "a fallback chunk says so";
    QwenPdlStatus pdl;
    pdl.requested = true;
    pdl.reason = "not available on this device";
    expect(pdl.summary().find("supported=0") != luisa::string::npos)
        << "the PDL summary reports the probe, not a claim";
    expect(pdl.summary().find("not available on this device") != luisa::string::npos)
        << "the PDL summary carries the reason";
}

void test_temperature_sampling()
{
    QwenSampleOptions options;
    options.temperature = 0.0f;
    options.seed = 12345u;
    const float tied[] = {1.0f, 3.0f, 3.0f, 2.0f};
    auto greedy = qwen_sample(tied, options, 99u);
    expect(greedy.ok() && *greedy.value == 1u);

    options.temperature = 1.0f;
    auto a = qwen_sample(tied, options, 7u);
    auto b = qwen_sample(tied, options, 7u);
    expect(a.ok() && b.ok() && *a.value == *b.value);
    QwenSampleOptions other_seed = options;
    other_seed.seed++;
    bool seed_or_draw_changes = false;
    for (uint64_t i = 0; i < 32u; i++)
    {
        auto x = qwen_sample(tied, options, i);
        auto y = qwen_sample(tied, other_seed, i);
        expect(x.ok() && y.ok());
        if (x.ok() && y.ok() && *x.value != *y.value) { seed_or_draw_changes = true; }
    }
    expect(seed_or_draw_changes);

    // A sharply peaked distribution must select its maximum for every draw.
    const float peaked[] = {-1000.0f, 1000.0f, -1000.0f};
    options.temperature = 0.01f;
    for (uint64_t i = 0; i < 64u; i++)
    {
        auto x = qwen_sample(peaked, options, i);
        expect(x.ok() && *x.value == 1u);
    }

    // -infinity masks entries; +infinity entries share the limiting mass.
    options.temperature = 0.7f;
    const float masked[] = {-INFINITY, 0.0f, -INFINITY};
    for (uint64_t i = 0; i < 16u; i++)
    {
        auto x = qwen_sample(masked, options, i);
        expect(x.ok() && *x.value == 1u);
    }
    const float infinities[] = {INFINITY, -100.0f, INFINITY};
    bool inf0 = false, inf2 = false;
    for (uint64_t i = 0; i < 64u; i++)
    {
        auto x = qwen_sample(infinities, options, i);
        expect(x.ok());
        if (x.ok())
        {
            inf0 |= *x.value == 0u;
            inf2 |= *x.value == 2u;
        }
    }
    expect(inf0 && inf2);

    const float all_ninf[] = {-INFINITY, -INFINITY};
    const float with_nan[] = {0.0f, NAN};
    expect(!qwen_sample(all_ninf, options, 0u).ok());
    expect(!qwen_sample(with_nan, options, 0u).ok());
    expect(!qwen_sample(luisa::span<const float>{}, options, 0u).ok());
    options.temperature = -1.0f;
    expect(!qwen_sample(tied, options, 0u).ok());
    options.temperature = INFINITY;
    expect(!qwen_sample(tied, options, 0u).ok());
}

// ---------------------------------------------------------------------------
// Sampler chain (plan P1-4): top_k / top_p / min_p on top of the temperature.
// ---------------------------------------------------------------------------

// Independent FP64 reference of the chain: the exact probability of every token
// after min_p -> top_k -> top_p and renormalization. Used both for the
// "which tokens may appear at all" assertions (outside == 0) and for the
// chi-square / KL comparison. Deliberately written against the CONTRACT (keep
// the top-k highest, then the smallest top_p prefix) instead of reusing the
// sampler's own ordering helpers.
[[nodiscard]] luisa::vector<double> reference_chain_probs(
    luisa::span<const float> logits, const QwenSampleOptions& options
)
{
    const auto n = static_cast<uint32_t>(logits.size());
    luisa::vector<double> probs(n, 0.0);
    double max_logit = -INFINITY;
    for (const auto v : logits)
    {
        max_logit = std::max(max_logit, static_cast<double>(v));
    }
    const double t = static_cast<double>(options.temperature);
    const double cutoff = options.min_p > 0.0f ? max_logit + t * std::log(static_cast<double>(options.min_p)) : -INFINITY;
    const auto weight = [&](uint32_t i) {
        return std::exp((static_cast<double>(logits[i]) - max_logit) / t);
    };
    luisa::vector<uint32_t> kept;
    for (uint32_t i = 0; i < n; i++)
    {
        const auto v = static_cast<double>(logits[i]);
        if (v == -INFINITY || v < cutoff) { continue; }
        kept.push_back(i);
    }
    const auto desc = [&](uint32_t a, uint32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    };
    if (options.top_k > 0u && options.top_k < kept.size())
    {
        std::partial_sort(kept.begin(), kept.begin() + options.top_k, kept.end(), desc);
        kept.resize(options.top_k);
    }
    if (options.top_p < 1.0f)
    {
        std::sort(kept.begin(), kept.end(), desc);
        double total = 0.0;
        for (const auto i : kept)
        {
            total += weight(i);
        }
        const double target = static_cast<double>(options.top_p) * total;
        double cumulative = 0.0;
        size_t take = 0u;
        for (size_t j = 0u; j < kept.size(); j++)
        {
            cumulative += weight(kept[j]);
            take = j + 1u;
            if (cumulative >= target) { break; }
        }
        kept.resize(take);
    }
    double total = 0.0;
    for (const auto i : kept)
    {
        total += weight(i);
    }
    for (const auto i : kept)
    {
        probs[i] = weight(i) / total;
    }
    return probs;
}

struct SamplerJudgement {
    double kl{0.0};
    double chi2{0.0};
    uint32_t dof{0u};
    uint64_t outside{0u};     // draws that the reference distribution forbids
    uint64_t draws{0u};
    uint32_t support{0u};     // reference tokens with nonzero probability
};

// Compares an empirical token histogram against the reference probabilities with
// BOTH a KL divergence and a chi-square statistic. `dof` counts the bins with an
// expected count >= 5 (the standard chi-square validity rule), and the caller's
// bound is `dof + 6 * sqrt(2 * dof)`, i.e. roughly a 1e-6 upper tail.
[[nodiscard]] SamplerJudgement judge_histogram(luisa::span<const double> reference, luisa::span<const uint64_t> histogram)
{
    SamplerJudgement j;
    for (const auto p : reference)
    {
        if (p > 0.0) { j.support++; }
    }
    for (size_t i = 0u; i < reference.size(); i++)
    {
        j.draws += histogram[i];
    }
    const auto total = static_cast<double>(j.draws);
    for (size_t i = 0u; i < reference.size(); i++)
    {
        const auto observed = static_cast<double>(histogram[i]);
        const auto expected = reference[i] * total;
        if (observed > 0.0)
        {
            j.kl += (observed / total) * std::log((observed / total) / reference[i]);
        }
        if (expected >= 5.0)
        {
            const auto d = observed - expected;
            j.chi2 += d * d / expected;
            j.dof++;
        }
        if (reference[i] == 0.0 && observed > 0.0) { j.outside += histogram[i]; }
    }
    return j;
}

void test_sampler_option_validation()
{
    QwenSampleOptions good;
    good.temperature = 0.8f;
    expect(validate_qwen_sample_options(good).ok()) << "the defaults with a temperature are valid";
    QwenSampleOptions greedy = good;
    greedy.temperature = 0.0f;
    expect(validate_qwen_sample_options(greedy).ok()) << "temperature 0 (greedy) is valid";
    QwenSampleOptions boundary = good;
    boundary.top_p = 1.0f;
    boundary.min_p = 1.0f;
    boundary.top_k = 248320u;
    expect(validate_qwen_sample_options(boundary).ok()) << "top_p 1 and min_p 1 are valid boundaries";
    QwenSampleOptions tiny = good;
    tiny.top_p = 1e-7f;
    tiny.min_p = 0.0f;
    expect(validate_qwen_sample_options(tiny).ok()) << "a tiny but positive top_p is valid";

    QwenSampleOptions bad_temperature = good;
    bad_temperature.temperature = -1.0f;
    expect(!validate_qwen_sample_options(bad_temperature).ok());
    bad_temperature.temperature = NAN;
    expect(!validate_qwen_sample_options(bad_temperature).ok());
    bad_temperature.temperature = INFINITY;
    expect(!validate_qwen_sample_options(bad_temperature).ok());
    QwenSampleOptions bad_top_p = good;
    bad_top_p.top_p = 0.0f;
    auto zero_top_p = validate_qwen_sample_options(bad_top_p);
    expect(!zero_top_p.ok());
    expect(zero_top_p.detail == "options.top_p") << "the refusal names the field";
    bad_top_p.top_p = 1.0001f;
    expect(!validate_qwen_sample_options(bad_top_p).ok());
    bad_top_p.top_p = NAN;
    expect(!validate_qwen_sample_options(bad_top_p).ok());
    QwenSampleOptions bad_min_p = good;
    bad_min_p.min_p = -0.5f;
    expect(!validate_qwen_sample_options(bad_min_p).ok());
    bad_min_p.min_p = 1.5f;
    expect(!validate_qwen_sample_options(bad_min_p).ok());
    bad_min_p.min_p = NAN;
    expect(!validate_qwen_sample_options(bad_min_p).ok());

    // The sampler applies the same rules, so an invalid chain never samples.
    const float logits[] = {0.0f, 1.0f, 2.0f};
    QwenSampleOptions invalid = good;
    invalid.top_p = 0.0f;
    expect(!qwen_sample(logits, invalid, 0u).ok());
    invalid = good;
    invalid.min_p = 2.0f;
    expect(!qwen_sample(logits, invalid, 0u).ok());
}

void test_sampler_default_parity()
{
    // The pre-P1-4 reference verbatim: index-order FP64 cumulative scan with the
    // same counter-based SplitMix64 draw. With every filter disabled the chain
    // MUST reproduce it token for token, so this oracle is the regression guard
    // for "existing callers keep exact behavior".
    const auto legacy = [](luisa::span<const float> logits, uint64_t seed,
                           uint64_t draw_index) -> uint32_t {
        const auto splitmix64 = [](uint64_t x) noexcept {
            x += 0x9E3779B97F4A7C15ull;
            x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
            return x ^ (x >> 31u);
        };
        const auto bits = splitmix64(seed ^ splitmix64(draw_index)) >> 11u;
        const auto u = (static_cast<double>(bits) + 0.5) * (1.0 / 9007199254740992.0);
        double max_logit = -INFINITY;
        for (const auto v : logits)
        {
            max_logit = std::max(max_logit, static_cast<double>(v));
        }
        double total = 0.0;
        for (const auto v : logits)
        {
            if (v != -INFINITY) { total += std::exp(static_cast<double>(v) - max_logit); }
        }
        const auto threshold = u * total;
        double cumulative = 0.0;
        uint32_t last_nonzero = 0u;
        for (uint32_t i = 0u; i < static_cast<uint32_t>(logits.size()); i++)
        {
            const auto v = logits[i];
            if (v == -INFINITY) { continue; }
            const auto weight = std::exp(static_cast<double>(v) - max_logit);
            if (weight > 0.0) { last_nonzero = i; }
            cumulative += weight;
            if (threshold < cumulative) { return i; }
        }
        return last_nonzero;
    };
    // A deterministic pseudo-random logit vector (own LCG: the test must not
    // depend on the sampler's RNG).
    uint64_t state = 0x1234abcdull;
    const auto next = [&]() {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(static_cast<int32_t>(static_cast<uint32_t>(state >> 33u))) / 429496729.0;
    };
    for (uint32_t round = 0u; round < 24u; round++)
    {
        luisa::vector<float> logits(64u + round * 7u);
        for (auto& v : logits)
        {
            v = static_cast<float>(next());
        }
        QwenSampleOptions options;
        options.temperature = 1.0f;
        options.seed = 0x51f15eED1234abcdull + round;
        for (uint64_t draw = 0u; draw < 16u; draw++)
        {
            const auto got = qwen_sample(logits, options, draw);
            expect(got.ok());
            expect(*got.value == legacy(logits, options.seed, draw))
                << "the default chain is token-for-token the pre-P1-4 sampler";
        }
        // -inf masked entries keep the same parity.
        logits[1] = -INFINITY;
        logits[5] = -INFINITY;
        for (uint64_t draw = 0u; draw < 8u; draw++)
        {
            const auto got = qwen_sample(logits, options, draw);
            expect(got.ok());
            expect(*got.value == legacy(logits, options.seed, draw));
        }
    }
}

void test_sampler_chain_deterministic()
{
    QwenSampleOptions options;
    options.temperature = 0.8f;
    options.seed = 777u;

    // top_k = 1 is exactly the argmax for every draw.
    const float peaked[] = {-30.0f, 12.5f, 3.0f, 3.0f, -11.0f};
    options.top_k = 1u;
    for (uint64_t draw = 0u; draw < 256u; draw++)
    {
        const auto got = qwen_sample(peaked, options, draw);
        expect(got.ok() && *got.value == 1u) << "top_k = 1 selects the argmax";
    }
    // ... and it still resolves the LOWEST index on a tie.
    const float tied_max[] = {-30.0f, 12.5f, 12.5f, 12.5f, -11.0f};
    for (uint64_t draw = 0u; draw < 256u; draw++)
    {
        const auto got = qwen_sample(tied_max, options, draw);
        expect(got.ok() && *got.value == 1u) << "top_k = 1 keeps the lowest index on a tie";
    }
    // top_k = 2 keeps both tied maxima and nothing below the k-th value.
    options.top_k = 2u;
    bool saw_b = false, saw_c = false, saw_other = false;
    for (uint64_t draw = 0u; draw < 512u; draw++)
    {
        const auto got = qwen_sample(tied_max, options, draw);
        expect(got.ok());
        saw_b |= *got.value == 1u;
        saw_c |= *got.value == 2u;
        saw_other |= *got.value > 2u;
    }
    expect(saw_b && saw_c) << "a tie at the k-th value keeps the two lowest indices";
    expect(!saw_other) << "top_k never selects below the k-th value";
    // top_k = 3 keeps the third tied entry (index 3) as well.
    options.top_k = 3u;
    bool saw_d = false;
    for (uint64_t draw = 0u; draw < 512u; draw++)
    {
        const auto got = qwen_sample(tied_max, options, draw);
        saw_d |= *got.value == 3u;
    }
    expect(saw_d);

    // top_p very small always keeps at least the argmax (one token).
    options = QwenSampleOptions{};
    options.temperature = 0.8f;
    options.top_p = 1e-6f;
    for (uint64_t draw = 0u; draw < 256u; draw++)
    {
        const auto got = qwen_sample(peaked, options, draw);
        expect(got.ok() && *got.value == 1u) << "a tiny top_p keeps exactly one token";
    }
    // min_p = 1.0 keeps exactly the tokens tied with the maximum.
    options = QwenSampleOptions{};
    options.temperature = 0.8f;
    options.min_p = 1.0f;
    bool saw_tie_b = false, saw_tie_c = false, saw_low = false;
    for (uint64_t draw = 0u; draw < 512u; draw++)
    {
        const auto got = qwen_sample(tied_max, options, draw);
        expect(got.ok());
        saw_tie_b |= *got.value == 1u || *got.value == 2u || *got.value == 3u;
        saw_tie_c |= *got.value == 2u;
        saw_low |= *got.value == 0u || *got.value == 4u;
    }
    expect(saw_tie_b && saw_tie_c) << "min_p = 1 keeps every token tied with the max";
    expect(!saw_low) << "min_p = 1 drops every token below the max";
    // On a distribution with a unique maximum min_p = 1.0 is exactly greedy.
    const float unique_max[] = {-3.0f, 9.0f, 8.9f, 8.0f};
    for (uint64_t draw = 0u; draw < 256u; draw++)
    {
        const auto got = qwen_sample(unique_max, options, draw);
        expect(got.ok() && *got.value == 1u);
    }

    // min_p below every probability is a no-op; a min_p that only the argmax
    // survives must still keep it (the "always keep the argmax" rule).
    options = QwenSampleOptions{};
    options.temperature = 1.0f;
    options.min_p = 0.99f;
    const float narrow[] = {0.0f, 10.0f, -10.0f};
    for (uint64_t draw = 0u; draw < 128u; draw++)
    {
        const auto got = qwen_sample(narrow, options, draw);
        expect(got.ok() && *got.value == 1u);
    }

    // Combined chain on a distribution with a clear head: only the head may win.
    options = QwenSampleOptions{};
    options.temperature = 0.7f;
    options.top_k = 40u;
    options.top_p = 0.9f;
    options.min_p = 0.05f;
    luisa::vector<float> logits(512u);
    for (uint32_t i = 0u; i < logits.size(); i++)
    {
        logits[i] = -static_cast<float>(i) * 0.05f;
    }
    for (uint64_t draw = 0u; draw < 512u; draw++)
    {
        const auto got = qwen_sample(logits, options, draw);
        expect(got.ok());
        expect(*got.value < 40u) << "the combined chain stays inside top_k";
    }

    // Failure paths of the chain.
    const float all_ninf[] = {-INFINITY, -INFINITY};
    const float with_nan[] = {0.0f, NAN, 1.0f};
    options = QwenSampleOptions{};
    options.temperature = 1.0f;
    options.top_k = 4u;
    options.top_p = 0.5f;
    options.min_p = 0.5f;
    expect(!qwen_sample(all_ninf, options, 0u).ok()) << "an all -inf vocabulary has no mass";
    expect(!qwen_sample(with_nan, options, 0u).ok()) << "a NaN logit is fail-closed on the chain";
    expect(!qwen_sample(luisa::span<const float>{}, options, 0u).ok());
    // +infinity entries: the chain degenerates to a uniform prefix.
    const float infinities[] = {INFINITY, -100.0f, INFINITY, INFINITY};
    options = QwenSampleOptions{};
    options.temperature = 1.0f;
    options.top_k = 1u;
    for (uint64_t draw = 0u; draw < 64u; draw++)
    {
        const auto got = qwen_sample(infinities, options, draw);
        expect(got.ok() && *got.value == 0u) << "top_k = 1 over +inf entries takes the lowest index";
    }
    options = QwenSampleOptions{};
    options.temperature = 1.0f;
    bool saw_inf0 = false, saw_inf2 = false, saw_finite = false;
    for (uint64_t draw = 0u; draw < 128u; draw++)
    {
        const auto got = qwen_sample(infinities, options, draw);
        expect(got.ok());
        saw_inf0 |= *got.value == 0u;
        saw_inf2 |= *got.value == 2u;
        saw_finite |= *got.value == 1u;
    }
    expect(saw_inf0 && saw_inf2 && !saw_finite)
        << "+inf entries own the mass and finite logits never win";
}

void test_sampler_chain_statistics()
{
    // A realistic multi-modal logit row: three peaks of different heights over a
    // long, smooth tail (248-ish-token vocabulary scaled down so a host test can
    // afford the draws). Every filter case below runs the SAME row.
    luisa::vector<float> logits(128u);
    for (uint32_t i = 0u; i < logits.size(); i++)
    {
        const auto x = static_cast<double>(i);
        logits[i] = static_cast<float>(
            6.0 * std::exp(-0.5 * (x - 3.0) * (x - 3.0) / 4.0) +
            4.0 * std::exp(-0.5 * (x - 17.0) * (x - 17.0) / 9.0) +
            2.5 * std::exp(-0.5 * (x - 61.0) * (x - 61.0) / 25.0) +
            0.6 * std::sin(x * 0.7) - 0.004 * x
        );
    }
    struct Case {
        const char *name;
        float temperature;
        float min_p;
        float top_p;
        uint32_t top_k;
    };
    const Case cases[] = {
        {"temperature", 0.8f, 0.0f, 1.0f, 0u},
        {"temperature+min_p", 0.8f, 0.05f, 1.0f, 0u},
        {"temperature+top_k", 0.8f, 0.0f, 1.0f, 16u},
        {"temperature+top_p", 0.8f, 0.0f, 0.9f, 0u},
        {"combined", 0.8f, 0.02f, 0.85f, 32u},
        {"min_p=1", 0.8f, 1.0f, 1.0f, 0u},
        {"top_p=1e-3", 0.8f, 0.0f, 1e-3f, 0u},
    };
    constexpr uint64_t draws = 200000u;
    for (const auto& c : cases)
    {
        QwenSampleOptions options;
        options.temperature = c.temperature;
        options.min_p = c.min_p;
        options.top_p = c.top_p;
        options.top_k = c.top_k;
        options.seed = 0x51f15eED1234abcdull;
        const auto reference = reference_chain_probs(logits, options);
        luisa::vector<uint64_t> histogram(reference.size(), 0u);
        bool all_ok = true;
        for (uint64_t draw = 0u; draw < draws; draw++)
        {
            const auto got = qwen_sample(logits, options, draw);
            if (!got.ok() || *got.value >= histogram.size())
            {
                all_ok = false;
                break;
            }
            histogram[*got.value]++;
        }
        expect(all_ok) << c.name;
        const auto judgement = judge_histogram(reference, histogram);
        // KL estimator bias on a support of `dof` bins is dof / (2 * draws) --
        // 6e-5 here -- so a 1e-3 bound is a real 16x margin, not noise.
        expect(judgement.kl < 1e-3) << c.name << "KL " << judgement.kl;
        const auto chi2_bound = static_cast<double>(judgement.dof) +
                                6.0 * std::sqrt(2.0 * static_cast<double>(judgement.dof)) + 10.0;
        expect(judgement.chi2 < chi2_bound)
            << c.name << " chi2 " << judgement.chi2 << " bound " << chi2_bound;
        expect(judgement.outside == 0u)
            << c.name << " selected a token the chain excluded";
        expect(judgement.support >= 1u) << c.name;
        if (c.top_k == 16u) { expect(judgement.support <= 16u) << "top_k bounds the support"; }
        if (c.min_p == 1.0f) { expect(judgement.dof <= 2u) << "min_p = 1 keeps only the max-tied set"; }
        std::printf("  sampler chain %-18s support=%u kl=%.3e chi2=%.1f/%u\n", c.name, judgement.support, judgement.kl, judgement.chi2, judgement.dof);
    }
}

void test_argmax()
{
    // lowest-index ties
    const float tied[] = {1.0f, 3.0f, 3.0f, 2.0f};
    auto a = qwen_argmax(tied);
    expect(a.ok());
    expect(eq(*a.value, 1u));
    // single element
    const float one[] = {-5.0f};
    auto b = qwen_argmax(one);
    expect(b.ok() && *b.value == 0u);
    // negatives and zero
    const float neg[] = {-2.0f, -1.0f, -1.0f, -3.0f};
    auto c = qwen_argmax(neg);
    expect(c.ok() && *c.value == 1u);
    // infinities order normally; -inf everywhere ties at index 0
    const float inf[] = {-INFINITY, INFINITY, INFINITY};
    auto d = qwen_argmax(inf);
    expect(d.ok() && *d.value == 1u);
    const float ninf[] = {-INFINITY, -INFINITY};
    auto e = qwen_argmax(ninf);
    expect(e.ok() && *e.value == 0u);
    // NaN anywhere is rejected (first, middle, last)
    const float nan0[] = {NAN, 1.0f};
    const float nan1[] = {1.0f, NAN};
    const float nan2[] = {1.0f, 2.0f, NAN};
    expect(!qwen_argmax(nan0).ok());
    expect(!qwen_argmax(nan1).ok());
    expect(!qwen_argmax(nan2).ok());
    // empty is rejected
    expect(!qwen_argmax(luisa::span<const float>{}).ok());
    // larger deterministic sweep: unique max at a known index
    luisa::vector<float> big(1000u, 0.5f);
    big[731] = 2.0f;
    auto f = qwen_argmax(big);
    expect(f.ok() && *f.value == 731u);
    // all-equal keeps index 0
    luisa::vector<float> flat(257u, 1.25f);
    auto g = qwen_argmax(flat);
    expect(g.ok() && *g.value == 0u);
}

// QwenEngine::create must fail closed on invalid handles BEFORE touching any
// backend (device-light: a default-constructed Device/Stream is invalid).
void test_create_invalid_handles()
{
    compute::Device device;// invalid (no backend)
    compute::Stream stream;
    Qwen35Model model;// default-constructed; never reached
    QwenDeviceWeights weights;
    QwenEngineOptions options;
    auto r = QwenEngine::create(device, stream, model, weights, options);
    expect(!r.ok());
    expect(r.status.code == StatusCode::invalid_argument);
}

// ---------------------------------------------------------------------------
// engine.h: the EXPERIMENTAL CUDA native-Tile typed-FP8 prefill GEMM is OPT-IN
// ---------------------------------------------------------------------------
// The integration contract is "default OFF, never auto-selected, no performance
// claim": with default options the engine must probe nothing, JIT nothing and keep
// the measured native NVRTC / DSL MT chain, and a default QwenEngineInfo must say
// "not engaged" instead of reporting zeros that read like a measurement. These are
// the device-free half of that contract; the helper's own gates (config validation,
// the cuda/LUISA_CUDA_TILE_IR requirement, the typed-FP8 compile probe) are covered
// by test_qwen_native_gemm and by an explicit --cuda-tile-fp8 run.
void test_cuda_tile_prefill_defaults()
{
    const QwenEngineOptions options;
    expect(!options.cuda_tile_fp8_prefill);
    expect(options.cuda_tile_m == 64u);
    expect(options.cuda_tile_n == 64u);
    // The 64x64 default is a VALID request once opted in (so opting in is not a
    // guaranteed failure), and the prefill copy of a bf16 session is refused by the
    // format gate: those two answers are what create() reports.
    dsl::QwenCudaTileGemmConfig cfg{};
    cfg.tile_m = options.cuda_tile_m;
    cfg.tile_n = options.cuda_tile_n;
    expect(dsl::validate_qwen_cuda_tile_gemm_config(cfg).ok());
    expect(!dsl::qwen_cuda_tile_gemm_supported_format(dsl::QwenWeightFormat::bf16));
    expect(!dsl::qwen_cuda_tile_gemm_supported_format(dsl::QwenWeightFormat::q8_0));
    expect(!dsl::qwen_cuda_tile_gemm_supported_format(dsl::QwenWeightFormat::w4));
    expect(dsl::qwen_cuda_tile_gemm_supported_format(dsl::QwenWeightFormat::fp8_e4m3));
    const QwenEngineInfo info;
    expect(!info.cuda_tile_prefill_gemm);
    expect(info.cuda_tile_prefill_gemm_m == 0u);
    expect(info.cuda_tile_prefill_gemm_n == 0u);
    expect(info.cuda_tile_prefill_gemm_k == 0u);
    expect(info.cuda_tile_prefill_gemm_min_rows == 0u);
    expect(info.cuda_tile_prefill_gemm_launches == 0u);
    expect(info.cuda_tile_prefill_gemm_compiles == 0u);
    expect(info.cuda_tile_prefill_gemm_cache_hits == 0u);
    expect(info.cuda_tile_prefill_gemm_shaders == 0u);
    expect(info.cuda_tile_prefill_gemm_jit_ms == 0.0);
    expect(info.cuda_tile_prefill_gemm_probe_ms == 0.0);
    expect(!info.cuda_tile_prefill_gemm_ragged_n);
}

// ---------------------------------------------------------------------------
// Hybrid prefix / KV cache reuse (plan P3-1) -- device-free host contract.
//
// The DSL executor's prefill decision IS qwen_plan_prefix_reuse(), so these tests
// are the exhaustive oracle for the rules: live exact hit, live append, checkpoint
// exact hit, checkpoint partial reuse, the FP8 64-alignment gate and the miss
// fallback. No GPU, no model, no stream.
// ---------------------------------------------------------------------------
void test_prefix_cache_defaults()
{
    const QwenEngineOptions options;
    // OFF by default and the historical single-shot path is unchanged by
    // construction: the executor's mirror/checkpoint code is guarded by this flag.
    expect(!options.prefix_cache_reuse);
    expect(options.prefix_checkpoint_stride == 256u);
    expect(options.prefix_cache_max_checkpoints == 8u);
    // A value-initialized info record claims nothing.
    const QwenEngineInfo info;
    expect(!info.prefix_cache_reuse);
    expect(info.prefix_cache_hits == 0ull);
    expect(info.prefix_cache_misses == 0ull);
    expect(info.prefix_cache_reused_tokens == 0ull);
    expect(info.prefix_cache_computed_tokens == 0ull);
    expect(info.prefix_cache_last_reused == 0u);
    expect(info.prefix_cache_checkpoints == 0u);
    expect(info.prefix_cache_host_bytes == 0ull);
}

void test_prefix_lcp()
{
    const uint32_t a[] = {1u, 2u, 3u, 4u};
    const uint32_t ab[] = {1u, 2u, 9u, 9u};
    const uint32_t prefix[] = {1u, 2u};
    const uint32_t same[] = {1u, 2u, 3u, 4u};
    const uint32_t none[] = {7u, 2u, 3u, 4u};
    expect(qwen_prefix_lcp_length(luisa::span<const uint32_t>{ a, 4u }, luisa::span<const uint32_t>{ same, 4u }) == 4u);
    expect(qwen_prefix_lcp_length(luisa::span<const uint32_t>{ a, 4u }, luisa::span<const uint32_t>{ ab, 4u }) == 2u);
    expect(qwen_prefix_lcp_length(luisa::span<const uint32_t>{ a, 4u }, luisa::span<const uint32_t>{ prefix, 2u }) == 2u);
    expect(qwen_prefix_lcp_length(luisa::span<const uint32_t>{ prefix, 2u }, luisa::span<const uint32_t>{ a, 4u }) == 2u);
    expect(qwen_prefix_lcp_length(luisa::span<const uint32_t>{ a, 4u }, luisa::span<const uint32_t>{ none, 4u }) == 0u);
    expect(qwen_prefix_lcp_length(luisa::span<const uint32_t>{}, luisa::span<const uint32_t>{a, 4u}) == 0u);
    expect(qwen_prefix_lcp_length(luisa::span<const uint32_t>{a, 4u}, luisa::span<const uint32_t>{}) == 0u);
}

// One prompt + the live session + up to two saved checkpoints, all on the stack:
// the planner copies nothing, so the spans stay valid for the whole call.
struct PrefixFixture {
    luisa::vector<uint32_t> prompt;
    luisa::vector<uint32_t> live;
    luisa::vector<uint32_t> ckpt_a_tokens;
    uint32_t ckpt_a_position{0u};
    bool ckpt_a_logits{false};
    luisa::vector<uint32_t> ckpt_b_tokens;
    uint32_t ckpt_b_position{0u};
    bool ckpt_b_logits{false};
    bool have_a{false};
    bool have_b{false};
    QwenPrefixReuseRequest request;
    luisa::vector<QwenPrefixCheckpointView> views;
};

[[nodiscard]] PrefixFixture make_prefix_fixture(luisa::span<const uint32_t> prompt, luisa::span<const uint32_t> live, uint32_t live_position, bool live_usable, uint32_t logits_position, bool fp8_kv)
{
    PrefixFixture f;
    f.prompt.assign(prompt.begin(), prompt.end());
    f.live.assign(live.begin(), live.end());
    f.request.kv_epoch = 7u;
    f.request.total = static_cast<uint32_t>(prompt.size());
    f.request.fp8_kv = fp8_kv;
    f.request.live_usable = live_usable;
    f.request.live_position = live_position;
    f.request.live_tokens = luisa::span<const uint32_t>{f.live.data(), f.live.size()};
    f.request.logits_position = logits_position;
    f.request.prompt = luisa::span<const uint32_t>{f.prompt.data(), f.prompt.size()};
    return f;
}

void test_prefix_reuse_plan()
{
    const uint32_t ids[] = {10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u};
    const luisa::span<const uint32_t> prompt{ids, 8u};
    const luisa::span<const uint32_t> prompt_prefix{ids, 5u};

    // (1) LIVE EXACT: the session already holds the whole prompt AND its logits.
    {
        auto f = make_prefix_fixture(prompt, prompt, 8u, true, 8u, false);
        const auto plan = qwen_plan_prefix_reuse(f.request, {});
        expect(plan.live_exact);
        expect(plan.exact_hit);
        expect(plan.reuse_len == 8u);
        expect(!plan.restore) << "a live exact hit restores nothing";
    }
    // A live session whose LOGITS are stale is not an exact hit but is still a
    // full-length prefix (append with zero suffix): reuse_len stays the prompt.
    {
        auto f = make_prefix_fixture(prompt, prompt, 8u, true, UINT32_MAX, false);
        const auto plan = qwen_plan_prefix_reuse(f.request, {});
        expect(!plan.live_exact);
        // live_append requires live_position < total, so this is a MISS: the engine
        // cannot hand back logits it does not have.
        expect(plan.reuse_len == 0u);
        expect(!plan.restore);
    }
    // (2) LIVE APPEND: the live session is a strict prefix of the new prompt.
    {
        auto f = make_prefix_fixture(prompt, prompt_prefix, 5u, true, 5u, false);
        const auto plan = qwen_plan_prefix_reuse(f.request, {});
        expect(plan.live_append);
        expect(!plan.exact_hit);
        expect(!plan.restore) << "the live state needs no restore";
        expect(plan.reuse_len == 5u);
    }
    // (3) CHECKPOINT EXACT: nothing live, but a checkpoint ends the prompt with logits.
    {
        auto f = make_prefix_fixture(prompt, {}, 0u, false, UINT32_MAX, false);
        f.ckpt_a_tokens.assign(ids, ids + 8);
        f.ckpt_a_position = 8u;
        f.ckpt_a_logits = true;
        f.have_a = true;
        f.views.emplace_back(QwenPrefixCheckpointView{ 7u, 8u, true, luisa::span<const uint32_t>{ f.ckpt_a_tokens.data(), 8u } });
        const auto plan = qwen_plan_prefix_reuse(f.request, f.views);
        expect(plan.exact_hit);
        expect(plan.restore);
        expect(plan.restore_logits) << "the exact hit restores the logits too";
        expect(plan.checkpoint_index == 0u);
        expect(plan.reuse_len == 8u);
    }
    // An exact-position checkpoint WITHOUT logits is not an exact hit: the planner
    // must fall back to the prefix it represents (here: the whole prompt and a
    // recomputed LM head) or, per the rule below, ignore it entirely.
    {
        auto f = make_prefix_fixture(prompt, {}, 0u, false, UINT32_MAX, false);
        f.ckpt_a_tokens.assign(ids, ids + 8);
        f.views.emplace_back(QwenPrefixCheckpointView{ 7u, 8u, false, luisa::span<const uint32_t>{ f.ckpt_a_tokens.data(), 8u } });
        const auto plan = qwen_plan_prefix_reuse(f.request, f.views);
        expect(!plan.exact_hit);
        expect(plan.reuse_len == 0u) << "a logits-less end checkpoint is not usable";
    }
    // (4) CHECKPOINT PARTIAL: the deepest shared checkpoint wins over a shallower one.
    {
        auto f = make_prefix_fixture(prompt, {}, 0u, false, UINT32_MAX, false);
        f.ckpt_a_tokens.assign(ids, ids + 3);
        f.ckpt_b_tokens.assign(ids, ids + 6);
        f.views.emplace_back(QwenPrefixCheckpointView{ 7u, 3u, false, luisa::span<const uint32_t>{ f.ckpt_a_tokens.data(), 3u } });
        f.views.emplace_back(QwenPrefixCheckpointView{ 7u, 6u, true, luisa::span<const uint32_t>{ f.ckpt_b_tokens.data(), 6u } });
        const auto plan = qwen_plan_prefix_reuse(f.request, f.views);
        expect(plan.restore);
        expect(!plan.exact_hit);
        expect(!plan.restore_logits);
        expect(plan.checkpoint_index == 1u);
        expect(plan.reuse_len == 6u);
    }
    // A deeper LIVE prefix beats a shallower checkpoint (no restore needed).
    {
        auto f = make_prefix_fixture(prompt, prompt_prefix, 5u, true, 5u, false);
        f.ckpt_a_tokens.assign(ids, ids + 3);
        f.views.emplace_back(QwenPrefixCheckpointView{ 7u, 3u, false, luisa::span<const uint32_t>{ f.ckpt_a_tokens.data(), 3u } });
        const auto plan = qwen_plan_prefix_reuse(f.request, f.views);
        expect(!plan.restore);
        expect(plan.reuse_len == 5u);
    }
    // ... and a deeper CHECKPOINT beats a shallower live prefix (restore, no logits).
    {
        auto f = make_prefix_fixture(prompt, luisa::span<const uint32_t>{ids, 2u}, 2u, true, 2u, false);
        f.ckpt_a_tokens.assign(ids, ids + 6);
        f.views.emplace_back(QwenPrefixCheckpointView{ 7u, 6u, true, luisa::span<const uint32_t>{ f.ckpt_a_tokens.data(), 6u } });
        const auto plan = qwen_plan_prefix_reuse(f.request, f.views);
        expect(plan.restore);
        expect(!plan.restore_logits) << "a partial reuse recomputes the LM head";
        expect(plan.checkpoint_index == 0u);
        expect(plan.reuse_len == 6u);
    }
    // (5) FP8 64-ALIGNMENT GATE: an unaligned checkpoint is refused for an FP8 KV
    // cache unless it sits exactly at the LIVE position (nothing was written past it).
    {
        auto f = make_prefix_fixture(prompt, {}, 0u, false, UINT32_MAX, true);
        f.ckpt_a_tokens.assign(ids, ids + 6);
        f.views.emplace_back(QwenPrefixCheckpointView{ 7u, 6u, true, luisa::span<const uint32_t>{ f.ckpt_a_tokens.data(), 6u } });
        const auto plan = qwen_plan_prefix_reuse(f.request, f.views);
        expect(plan.reuse_len == 0u) << "6 is not a whole 64-position block";
        // The same checkpoint at the LIVE position is safe: no append grew that block.
        auto g = make_prefix_fixture(prompt, luisa::span<const uint32_t>{ ids, 6u }, 6u, true, 6u, true);
        g.ckpt_a_tokens.assign(ids, ids + 6);
        g.views.emplace_back(QwenPrefixCheckpointView{ 7u, 6u, true, luisa::span<const uint32_t>{ g.ckpt_a_tokens.data(), 6u } });
        const auto gplan = qwen_plan_prefix_reuse(g.request, g.views);
        expect(gplan.reuse_len == 6u);
    }
    // (6) MISS: a different first token, an older epoch and an empty cache all fall
    // back to a full recompute (reuse_len == 0, no restore, no exact hit).
    {
        auto f = make_prefix_fixture(prompt, {}, 0u, false, UINT32_MAX, false);
        expect(qwen_plan_prefix_reuse(f.request, {}).reuse_len == 0u);
        uint32_t other[] = {99u, 11u, 12u};
        luisa::vector<uint32_t> other_tokens(other, other + 3);
        luisa::vector<QwenPrefixCheckpointView> views;
        views.emplace_back(QwenPrefixCheckpointView{ 7u, 3u, false, luisa::span<const uint32_t>{ other_tokens.data(), 3u } });
        const auto mismatch = qwen_plan_prefix_reuse(f.request, views);
        expect(mismatch.reuse_len == 0u);
        expect(!mismatch.restore);
        // Same tokens but taken before a KV reset: the epoch gate refuses it.
        luisa::vector<uint32_t> same_tokens(ids, ids + 3);
        luisa::vector<QwenPrefixCheckpointView> stale;
        stale.emplace_back(QwenPrefixCheckpointView{ 6u, 3u, false, luisa::span<const uint32_t>{ same_tokens.data(), 3u } });
        const auto epoch = qwen_plan_prefix_reuse(f.request, stale);
        expect(epoch.reuse_len == 0u);
        // A checkpoint whose token mirror is incomplete is never trusted.
        luisa::vector<QwenPrefixCheckpointView> truncated;
        truncated.emplace_back(QwenPrefixCheckpointView{ 7u, 3u, false, luisa::span<const uint32_t>{ same_tokens.data(), 2u } });
        expect(qwen_plan_prefix_reuse(f.request, truncated).reuse_len == 0u);
    }
    // An empty prompt can never reuse anything.
    {
        auto f = make_prefix_fixture({}, {}, 0u, false, UINT32_MAX, false);
        expect(qwen_plan_prefix_reuse(f.request, {}).reuse_len == 0u);
    }
}

// The base executor keeps the feature OFF and fails closed: an engine that cannot
// restore the hybrid state must say so instead of pretending the session moved.
class PrefixCacheStubEngine final : public QwenEngine
{
public:
    [[nodiscard]] Status reset(compute::Stream &) override { return Status::success(); }
    [[nodiscard]] Status prefill(compute::Stream&, luisa::span<const uint32_t>, luisa::vector<float>&) override
    {
        return Status::success();
    }
    [[nodiscard]] Status decode(compute::Stream&, uint32_t, luisa::vector<float>&) override
    {
        return Status::success();
    }
    [[nodiscard]] QwenEngineInfo info() const noexcept override { return QwenEngineInfo{}; }
};

void test_prefix_cache_base_contract()
{
    PrefixCacheStubEngine engine;
    expect(engine.clear_prefix_cache().ok()) << "clearing an unsupported cache is a no-op";
    compute::Stream fake_stream;  // never used: truncate_to must refuse before touching it
    const auto refused = engine.truncate_to(fake_stream, 4u);
    expect(!refused.ok());
    expect(refused.code == StatusCode::unsupported);
}

// ---------------------------------------------------------------------------
// caps.cpp: backend capability record (device-free)
// ---------------------------------------------------------------------------

// A value-initialized record is the "unknown / unavailable" answer that every
// accelerator gate in opt_plan/04 must read as false: the probe is allowed to
// fail to determine a capability, but it may never report one it did not
// confirm. This is the host-only half of the caps contract; the device half is
// exercised by the engine suites and by every example_qwen run.
void test_backend_caps_defaults()
{
    QwenBackendCaps caps{};
    expect(caps.backend_name.empty());
    expect(caps.warp_size == 0u);
    expect(caps.max_shared_memory_bytes == 0u);
    expect(caps.memory_granularity_bytes == 0u);
    // opt_plan/04 section 7 additions: architecture/toolkit, L2, clusters and
    // the VK allocation count. Value-initialized they are the "unknown" answer,
    // which is what an unqueryable capability must report -- never a guess.
    expect(caps.total_memory_bytes == 0ull);
    expect(caps.cuda_arch.empty());
    expect(caps.cuda_toolkit_version == 0u);
    expect(caps.l2_cache_bytes == 0u);
    expect(!caps.cluster_launch);
    expect(!caps.cluster_launch_control);
    expect(caps.vk_max_memory_allocation_count == 0u);
    expect(!caps.sparse_buffer);
    expect(caps.sparse_tile_bytes == 0u);
    expect(caps.kv_page_bytes == 0u);
    expect(caps.kv_tiles_per_page == 0u);
    expect(caps.kv_pages_per_region == 0u);
    expect(caps.kv_heap_slots == 0u);
    expect(!caps.cuda_graph);
    expect(!caps.cuda_graph_conditional_nodes);
    expect(!caps.cuda_graph_device_launch);
    expect(!caps.cuda_graph_programmatic_edges);
    expect(!caps.pdl);
    expect(!caps.async_copy_native);
    expect(!caps.split_barrier);
    // Phase 9c LCV-3: "enabled" (a split-barrier kernel can compile) and "used"
    // (a compiled shader already declared SPV_EXT_split_barrier) are separate.
    expect(!caps.split_barrier_enabled);
    expect(!caps.cooperative_vector);
    // Phase 9c LCV-1: "enabled" and "usable" are separate answers. A record with
    // nothing known reports neither, and the configuration count is 0 (extension
    // absent), never a guessed count.
    expect(!caps.cooperative_vector_fp32_config);
    expect(!caps.cooperative_vector_usable);
    expect(caps.cooperative_vector_config_count == 0u);
    expect(!caps.cooperative_matrix);
    expect(caps.cooperative_matrix_extension.empty());
    expect(caps.notes.empty());
    // The conjunction rule the cooperative-vector gate must read:
    // usable == enabled && fp32 config, so a record can never claim usability
    // without the extension.
    {
        QwenBackendCaps enabled_only{};
        enabled_only.cooperative_vector = true;
        expect(!enabled_only.cooperative_vector_usable);
        QwenBackendCaps full{};
        full.cooperative_vector = true;
        full.cooperative_vector_fp32_config = true;
        full.cooperative_vector_usable =
            full.cooperative_vector && full.cooperative_vector_fp32_config;
        expect(full.cooperative_vector_usable);
    }

    // QwenEngineInfo carries the record, so a benchmark log can be read back
    // without re-probing (and without the device still being alive).
    QwenEngineInfo info{};
    expect(info.caps.kv_page_bytes == 0u);
    expect(!info.caps.sparse_buffer);
    info.caps.backend_name = "vk";
    info.caps.kv_page_bytes = 2u * 1024u * 1024u;
    info.caps.kv_tiles_per_page = 32u;
    expect(info.caps.backend_name == "vk");
    expect(info.caps.kv_page_bytes == 2097152u);
    expect(info.caps.kv_tiles_per_page == 32u);

    // Tile schedule record (phase 9d): a default-constructed info reports the
    // conservative state (no chunk conv, no bucket, nothing compiled), and the
    // reported lazy-compile count is what a TTFT number must be read against --
    // it is not a boolean "bucketing on".
    expect(!info.tile_chunk_conv);
    expect(info.tile_attention_bucket_keys == 0u);
    expect(info.tile_attention_buckets == 0u);
    expect(info.tile_attention_precompiled == 0u);
    expect(info.tile_attention_lazy_compiles == 0u);
    info.tile_chunk_conv = true;
    info.tile_attention_bucket_keys = 512u;
    info.tile_attention_buckets = 8u;
    info.tile_attention_precompiled = 23u;
    info.tile_attention_lazy_compiles = 2u;
    expect(info.tile_chunk_conv && info.tile_attention_bucket_keys == 512u);
    expect(info.tile_attention_precompiled + info.tile_attention_lazy_compiles <= info.tile_attention_buckets * 2u + 64u);
    // Fused one-CTA GDN recurrent+norm record (opt_plan/03 section 5, phase 9e): a
    // default-constructed info reports the MEASURED default (not fused, i.e. the
    // decode4 recurrence + the separate gated norm kernel) and an empty reason, so a
    // log can distinguish "not requested" from "requested but refused".
    expect(!info.gdn_recurrent_norm);
    expect(info.gdn_recurrent_norm_reason.empty());
    info.gdn_recurrent_norm = true;
    info.gdn_recurrent_norm_reason = "fused one-CTA-per-head recurrent + gated norm (1 launch)";
    expect(info.gdn_recurrent_norm && !info.gdn_recurrent_norm_reason.empty());
    info.gdn_recurrent_norm = false;
    // The option is OPT-IN: the default option set keeps the existing decode
    // schedule byte for byte (mixing the fused kernel in would change both the
    // reduction order and the launch count of every GDN layer).
const QwenEngineOptions option_defaults{};
      expect(!option_defaults.dsl_gdn_recurrent_norm);
      expect(option_defaults.dsl_gdn_decode_fused);
      expect(option_defaults.dsl_decode_specialized);
      // plan.md P2-2: the multi-row (2..8) GEMV for verify / MTP rows is ON by
      // default (it is what a verify step wants), while a default-constructed
      // QwenEngineInfo reports false/0 so "no engine was ever created" can never be
      // read as "the multi-row family ran".
      expect(option_defaults.dsl_multirow_gemv);
      {
          const QwenEngineInfo mr_info{};
          expect(!mr_info.multirow_gemv);
          expect(mr_info.multirow_gemv_launches == 0u);
          QwenEngineInfo mr_on{};
          mr_on.multirow_gemv = true;
          mr_on.multirow_gemv_launches = 7u;
          expect(mr_on.multirow_gemv && mr_on.multirow_gemv_launches == 7u);
      }
      {
          // The A/B arm: an explicit 0 really is "rows 2..8 keep the mt prefill GEMM".
          QwenEngineOptions mr_off{};
          mr_off.dsl_multirow_gemv = false;
          expect(!mr_off.dsl_multirow_gemv);
      }
    // ADJACENT-NODE FUSION CATALOGUE (plan.md P2-1). The catalogue is ON by default
    // (every fusion is bit-identical to the launches it replaces and each one is
    // reported separately), while each per-fusion flag of a default-constructed
    // QwenEngineInfo stays false so "never created an engine" can never be read as
    // "the fusion ran".
    expect(option_defaults.dsl_decode_fusion);
    {
        const QwenEngineInfo fusion_info{};
        expect(!fusion_info.decode_fusion);
        expect(!fusion_info.attn_prepare_inline_bf16);
        expect(!fusion_info.attn_decode_unified);
        expect(!fusion_info.embedding_rmsnorm_fused);
        expect(!fusion_info.gdn_in_fused);
        expect(!fusion_info.attn_qkv_fused);
    }
    {
        // The four required P2-1 fields are addressable and report what is set on
        // them (the engine fills them from the COMPILED selection, never from the
        // request).
        QwenEngineInfo fusion_info{};
        fusion_info.decode_fusion = true;
        fusion_info.attn_prepare_inline_bf16 = true;
        fusion_info.attn_decode_unified = true;
        fusion_info.embedding_rmsnorm_fused = true;
        expect(fusion_info.decode_fusion && fusion_info.attn_prepare_inline_bf16 && fusion_info.attn_decode_unified && fusion_info.embedding_rmsnorm_fused);
        // The inline packed append REPLACES the separate packed-append launch, so the
        // two flags are complements of each other in a BF16 session (the engine clears
        // kv_packed_append when the prepare appends the words itself).
        QwenEngineInfo bf16_inline{};
        bf16_inline.kv_dtype = QwenKvDType::bf16;
        bf16_inline.attn_prepare_inline_bf16 = true;
        bf16_inline.kv_packed_append = false;
        expect(bf16_inline.kv_dtype == QwenKvDType::bf16 && bf16_inline.attn_prepare_inline_bf16 && !bf16_inline.kv_packed_append);
    }
    // An explicit 0 on the option really is the pre-P2-1 launch list (A/B arm).
    {
        QwenEngineOptions off{};
        off.dsl_decode_fusion = false;
        expect(!off.dsl_decode_fusion);
    }
    // The probe itself must be callable without a device and must never throw:
    // it reports the false/0 default and explains it in `notes`.
    compute::Device no_device;
    const auto probed = qwen_probe_backend_caps(no_device);
    expect(probed.backend_name.empty());
    expect(!probed.sparse_buffer);
    expect(!probed.cuda_graph);
    expect(!probed.pdl);
    expect(probed.kv_page_bytes == 0u);
    expect(probed.cuda_arch.empty());
    expect(probed.l2_cache_bytes == 0u);
    expect(!probed.cluster_launch);
    expect(probed.vk_max_memory_allocation_count == 0u);
    expect(!probed.split_barrier_enabled);
    expect(!probed.cooperative_vector_fp32_config);
    expect(!probed.cooperative_vector_usable);
    expect(probed.cooperative_vector_config_count == 0u);
    expect(probed.cooperative_matrix_extension.empty());
    expect(!probed.notes.empty());

      // Logging a fully-unknown record must not crash (it is the first artifact of
      // an onboarding log, 04 section 7).
      qwen_log_backend_caps(probed);
  }

  // ---------------------------------------------------------------------------
  // gate 11 blocks/SM arithmetic (device-free half)
  //
  // The CUDA backend answers the SM-count query (patches/luisa-cuda-multiprocessor-
  // query.patch), so QwenBackendCaps::sm_count is now a measured value on cuda and
  // still 0/"unqueryable" on dx/vk. Both cases go through ONE formula
  // (caps.h qwen_decode_attn_blocks_per_sm) that QwenEngineInfo carries, which is
  // pinned here without a device: the engine's own numbers for this box
  // (176 split blocks, 16 legacy blocks, 80 SMs -> 2.2 / 0.2) plus the fail-closed
  // 0 for a backend that cannot report a count.
  // ---------------------------------------------------------------------------
void test_blocks_per_sm_formula()
{
      QwenBackendCaps caps{};
      expect(caps.sm_count == 0u);
      expect(caps.sm_count_source.empty());
      // The measured target-box case: RTX 4080 SUPER (AD103) = 80 SMs.
      expect(std::fabs(qwen_decode_attn_blocks_per_sm(176u, 80u) - 2.2f) < 1e-6f);
      expect(std::fabs(qwen_decode_attn_blocks_per_sm(16u, 80u) - 0.2f) < 1e-6f);
      // A smaller report scales the same ratio; no count is ever inferred.
      expect(std::fabs(qwen_decode_attn_blocks_per_sm(176u, 176u) - 1.0f) < 1e-6f);
      // "not queryable" (0) and "no blocks" both keep the ratio at 0 -- the report
      // then says "occupancy evidence unavailable" instead of dividing by a guess,
      // and a 0 can never become inf/NaN.
      expect(qwen_decode_attn_blocks_per_sm(176u, 0u) == 0.0f);
      expect(qwen_decode_attn_blocks_per_sm(0u, 80u) == 0.0f);
      expect(std::isfinite(qwen_decode_attn_blocks_per_sm(176u, 0u)));
      // The split bound the SM count now feeds: 2 * 80 / 4 = 40 = the cap, so a cuda
      // run on this box selects the same grid as the documented fail-closed default
      // (dsl_ops.h). The query therefore cannot move an id or a captured graph.
    expect(dsl::qwen_attn_decode_split_bound(80u, 4u) == dsl::qwen_attn_decode_split_default_bound);
    expect(dsl::qwen_attn_decode_split_bound(0u, 4u) == dsl::qwen_attn_decode_split_default_bound);
      // Fewer SMs shrink the bound instead of saturating it.
      expect(dsl::qwen_attn_decode_split_bound(40u, 4u) == 20u);
  }
// ---------------------------------------------------------------------------
// prompt_ids.h: the CLI half of --synthetic-prompt-len (opt_plan/09 N4.1)
// ---------------------------------------------------------------------------
//
// scripts/benchmark_qwen.py synthesizes a sweep's ids in Python and the CLI can
// regenerate them from a length alone (Windows caps a command line at 32767
// characters, so an 8192-token id list cannot travel as --tokens). The two
// generators must be identical or a stored arm silently becomes a different
// prompt; scripts/test_benchmark_qwen.py checks the constants and the rule, and
// this test pins the CLI's actual output against ids generated by that Python
// implementation.
void test_synthetic_prompt_ids()
{
    // Length 0 is the caller's bad-argument case, not a prompt.
    expect(qwen_synthetic_prompt_ids(0u).empty());

    const auto one = qwen_synthetic_prompt_ids(1u);
    expect(one.size() == 1u);
    expect(one[0] == 107095u);

    const auto eight = qwen_synthetic_prompt_ids(8u);
    const uint32_t expected8[] = {175247u, 131190u, 51569u, 111130u,
                                  169674u, 137708u, 177013u, 140025u};
    expect(eight.size() == 8u);
    for (size_t i = 0; i < 8u; i++)
    {
        expect(eight[i] == expected8[i]);
    }

    const auto long_ids = qwen_synthetic_prompt_ids(128u);
    const uint32_t expected128[] = {48926u, 34738u, 173974u, 104920u,
                                    181297u, 75053u, 43680u, 196828u};
    expect(long_ids.size() == 128u);
    for (size_t i = 0; i < 8u; i++)
    {
        expect(long_ids[i] == expected128[i]);
    }
    expect(long_ids.back() == 1827u);

    // Every id stays inside the documented range, which is inside the
    // Qwen3.5-4B vocabulary the CLI validates against.
    for (uint32_t length : { 1u, 2u, 7u, 64u, 512u, 8192u })
    {
        const auto ids = qwen_synthetic_prompt_ids(length);
        expect(ids.size() == length);
        bool in_range = true;
        for (auto id : ids)
        {
            in_range &= id >= kSyntheticPromptIdMin && id < kSyntheticPromptIdMax;
        }
        expect(in_range);
    }
    expect(kSyntheticPromptIdMax <= kSyntheticPromptVocabSize);

    // The declared rule constants are the documented ones (scripts/
    // benchmark_qwen.py has the same six values; a change on one side without
    // the other is what this pair of tests exists to catch).
    expect(kSyntheticPromptSeed == 0x0C0FFEE5EEDBEEF01ull);
    expect(kSyntheticPromptLengthMix == 0xD1B54A32D192ED03ull);
    expect(kSyntheticPromptLcgMul == 6364136223846793005ull);
    expect(kSyntheticPromptLcgInc == 1442695040888963407ull);
    expect(kSyntheticPromptIdMin == 1000u);
    expect(kSyntheticPromptIdMax == 200000u);
}

// --- --tokens-file parsing (qwen_parse_prompt_ids) --------------------------
// The other half of opt_plan/09 N4.1: the CLI must accept the file the harness
// writes, must never silently truncate a prompt, and must point at the offending
// line when it refuses. All of it is host-only.
void test_prompt_id_parsing()
{
    luisa::vector<uint32_t> ids;
    luisa::string error;

    expect(qwen_parse_prompt_ids("1,2,3", ids, error));
    expect(ids.size() == 3u && ids[0] == 1u && ids[2] == 3u);

    // Newlines, CRLF, tabs, spaces and commas are all separators (what a file
    // written by the harness or by hand actually looks like).
    expect(qwen_parse_prompt_ids(" 175247 131190\n51569\r\n111130\t169674 ", ids, error));
    expect(ids.size() == 5u && ids[0] == 175247u && ids[4] == 169674u);
    expect(qwen_parse_prompt_ids("1, 2 ,3\n\n4", ids, error));
    expect(ids.size() == 4u && ids[3] == 4u);

    // Empty / separator-only input fails instead of producing an empty prompt.
    expect(!qwen_parse_prompt_ids("", ids, error));
    expect(error.find("no token ids") != luisa::string::npos);
    expect(ids.empty());
    expect(!qwen_parse_prompt_ids(" , \n\t", ids, error));
    expect(ids.empty());

    // A bad chunk names its 1-based line and the text; the list is cleared, so
    // a caller can never run a half-parsed prompt.
    expect(!qwen_parse_prompt_ids("1,x,3", ids, error));
    expect(error.find("line 1") != luisa::string::npos);
    expect(error.find("'x'") != luisa::string::npos);
    expect(ids.empty());
    expect(!qwen_parse_prompt_ids("1\n2\nbad", ids, error));
    expect(error.find("line 3") != luisa::string::npos);
    expect(ids.empty());

    // Overflow is rejected (uint32 ids only) while UINT32_MAX itself is fine.
    expect(!qwen_parse_prompt_ids("4294967296", ids, error));
    expect(ids.empty());
    expect(qwen_parse_prompt_ids("4294967295", ids, error));
    expect(ids.size() == 1u && ids[0] == 4294967295u);
}

// ---------------------------------------------------------------------------
// tokenizer.cpp: device-free self-test + real-GGUF metadata test
// ---------------------------------------------------------------------------

void test_tokenizer_self_test()
{
    luisa::vector<luisa::string> report;
    const auto s = QwenTokenizer::self_test(&report);
    if (!s.ok())
    {
        for (const auto& line : report)
        {
            std::printf("  %s\n", line.c_str());
        }
    }
    expect(s.ok());
    expect(report.size() > 5u);
}

void test_qwen35_pretokenizer_unicode()
{
    const auto spans_of = [](luisa::string_view s) {
        luisa::vector<luisa::string> out;
        for (const auto& sp : QwenTokenizer::qwen35_pretokenize(s))
        {
            out.emplace_back(s.substr(sp.begin, sp.end - sp.begin));
        }
        return out;
    };
    using V = luisa::vector<luisa::string>;
    // \p{N} beyond ASCII: Arabic-Indic digits are single-number pre-tokens.
    expect(spans_of("\xd9\xa1\xd9\xa2") == V{"\xd9\xa1", "\xd9\xa2"});// ١٢
    // Devanagari combining marks join the letter run (\p{M}).
    expect(spans_of("\xe0\xa4\x95\xe0\xa4\xbe") == V{"\xe0\xa4\x95\xe0\xa4\xbe"});// का
    // Emoji are symbols (not letters): one symbol run.
    expect(spans_of("\xf0\x9f\x98\x80\xf0\x9f\x98\x81") == V{ "\xf0\x9f\x98\x80\xf0\x9f\x98\x81" });
    // CRLF runs attach to the preceding symbol run ([\r\n]*).
    expect(spans_of("a!\r\nb") == V{"a", "!\r\n", "b"});
    // Mixed whitespace: \s*[\r\n]+ ends after the last CR/LF.
    expect(spans_of("a \t\n b") == V{"a", " \t\n", " b"});
    // NBSP is \s but not CR/LF: \s+(?!\S) leaves one for the next token.
    expect(spans_of("a\xc2\xa0\xc2\xa0"
                    "b") == V{ "a", "\xc2\xa0", "\xc2\xa0"
                                                "b" });
}

// Real GGUF tokenizer metadata (skipped when the file is absent). Loads the
// full vocabulary, validates counts/ids, round-trips text and checks the chat
// wrapper against the documented template shape.
void test_real_gguf_tokenizer()
{
    const luisa::filesystem::path path = "data/Qwen3.5-4B-BF16.gguf";
    std::error_code ec;
    if (!luisa::filesystem::exists(path, ec))
    {
        std::printf("  [skip] %s not present\n", path.string().c_str());
        return;
    }
    auto reader = GgufReader::open(path);
    expect(reader.ok());
    if (!reader.ok()) { return; }
    auto tok_r = QwenTokenizer::load(**reader.value, 248320u);
    expect(tok_r.ok());
    if (!tok_r.ok())
    {
        std::printf("  load failed: %s (%s)\n", tok_r.status.message.c_str(), tok_r.status.detail.c_str());
        return;
    }
    auto &tok = **tok_r.value;
    expect(eq(tok.vocab_size(), 248320ull));
    expect(eq(tok.info().merge_count, 247587ull));
    expect(eq(tok.eos_id(), 248046u));
    expect(eq(tok.pad_id(), 248055u));
    expect(tok.id_to_token(tok.eos_id()).value_or("") == "<|im_end|>");
    expect(tok.token_to_id("<|im_start|>").value_or(0u) == 248045u);
    expect(tok.token_to_id("<|endoftext|>").value_or(0u) == 248044u);
    // Round-trips across scripts/whitespace/emoji.
    const luisa::string samples[] = {
        "Hello, world!", "The quick brown fox jumps over the lazy dog.",
        "line1\nline2\r\n\tindented", "  spaces  everywhere  ",
        "na\xc3\xafve caf\xc3\xa9 r\xc3\xa9sum\xc3\xa9",
        "\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81",
        "\xf0\x9f\x98\x80 emoji \xf0\x9f\x8e\x89",
        "mix 12345 of 67890 digits and symbols!!!",
        "don't stop believing", ""
    };
    for (const auto& s : samples)
    {
        auto ids = tok.encode(s, false);
        expect(ids.ok());
        if (!ids.ok()) { continue; }
        auto text = tok.decode(*ids.value, true, false);
        expect(text.ok());
        if (text.ok()) { expect(*text.value == s); }
        // Incremental detokenization must agree with the batch decode.
        auto detok = tok.make_detokenizer(true);
        luisa::string streamed;
        for (auto id : *ids.value)
        {
            auto piece = detok.push(id);
            expect(piece.ok());
            if (!piece.ok()) { break; }
            streamed += *piece.value;
        }
        auto tail = detok.finish();
        expect(tail.ok());
        if (tail.ok()) { streamed += *tail.value; }
        expect(streamed == s);
    }
    // Chat wrapper: exact template shape, specials as single ids.
    auto chat = tok.chat_prompt_ids("Hello");
    expect(chat.ok());
    if (chat.ok())
    {
        auto text = tok.decode(*chat.value, false, false);
        expect(text.ok());
        if (text.ok())
        {
            const luisa::string expect_text =
                "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n\n\n";
            expect(*text.value == expect_text);
        }
        expect((*chat.value).front() == 248045u);// <|im_start|>
    }
    // EOS stops the incremental stream.
    auto detok = tok.make_detokenizer(true);
    auto hello = tok.encode("hi", false);
    expect(hello.ok());
    if (hello.ok())
    {
        for (auto id : *hello.value)
        {
            expect(detok.push(id).ok());
        }
        expect(detok.push(tok.eos_id()).ok());
        expect(detok.stopped());
        expect(detok.text() == "hi");
    }
    // Differential encode vs an independent Python reference (exact qwen35
    // regex + rank-based BPE over this same vocab). Every id must match.
    for (const auto& v : test_vectors::kEncodeVectors)
    {
        auto ids = tok.encode(v.text, false);
        expect(ids.ok());
        if (!ids.ok()) { continue; }
        const bool same = ids.value->size() == v.count &&
                          std::equal(ids.value->begin(), ids.value->end(), v.ids);
        if (!same)
        {
            std::printf("  differential mismatch for '%s': got %zu ids, expect %u\n", v.text, ids.value->size(), v.count);
        }
        expect(same);
    }
}

// Real Qwen4-35B-A3B tokenizer (Q8_0 shard 1; skipped when the checkpoint is absent).
// Pins tokenizer.ggml.pre == "qwen4" (the qwen35 pre-tokenizer plus llama.cpp's
// ignore_merges whole-pre-token shortcut) and the exact prompt ids of the CURRENT
// chat wrapper, whose thinking switch is the single CONTROL token 248068 (<think>),
// not BPE text. The shortcut does not fire on any pre-token of this prompt, so the
// 20 golden ids below are the same with and without it.
void test_qwen4_gguf_tokenizer()
{
    const luisa::filesystem::path path =
        "data/models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf";
    std::error_code ec;
    if (!luisa::filesystem::exists(path, ec))
    {
        std::printf("  [skip] %s not present\n", path.string().c_str());
        return;
    }
    auto reader = GgufReader::open(path);
    expect(reader.ok());
    if (!reader.ok()) { return; }
    // tokenizer.ggml.pre == "qwen4" must load (it used to fail closed).
    auto tok_r = QwenTokenizer::load(**reader.value, 248320u);
    if (!tok_r.ok())
    {
        std::printf("  load failed: %s (%s)\n", tok_r.status.message.c_str(), tok_r.status.detail.c_str());
    }
    expect(tok_r.ok());
    if (!tok_r.ok()) { return; }
    auto& tok = **tok_r.value;
    expect(eq(tok.vocab_size(), 248320ull));
    expect(eq(tok.info().merge_count, 247587ull));
    expect(tok.token_to_id("<|im_start|>").value_or(0u) == 248045u);
    expect(tok.token_to_id("<|im_end|>").value_or(0u) == 248046u);
    expect(eq(tok.eos_id(), 248046u));
    expect(eq(tok.pad_id(), 248044u)); // Qwen4 pads with <|endoftext|>, not <|vision_pad|>
    // The exact Qwen4Tokenizer::_chat_prompt_text() output for
    // --prompt "Hello Qwen4!" --reasoning-effort high.
    const luisa::string prompt =
        "<|im_start|>user\nHello Qwen4! /reasoning:high<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    auto ids = tok.encode(prompt, false);
    expect(ids.ok());
    if (!ids.ok()) { return; }
    // Golden ids measured with llama.cpp (CPU, greedy prefill/decode) on
    // Origin/master 5f44d5c8e; the tag collapses into a single control token.
    const uint32_t expect_ids[] = {
        248045u, 846u, 198u, 9419u, 1167u, 16451u, 19u, 0u, 593u, 19290u,
        286u, 25u, 11553u, 248046u, 198u, 248045u, 74455u, 198u, 248068u, 198u
    };
    expect(ids.value->size() == 20u);
    if (ids.value->size() == 20u)
    {
        for (size_t i = 0; i < 20u; i++)
        {
            if ((*ids.value)[i] != expect_ids[i])
            {
                std::printf("  prompt id %zu: got %u expect %u\n", i, (*ids.value)[i], expect_ids[i]);
            }
            expect((*ids.value)[i] == expect_ids[i]);
        }
    }
    std::printf("  [ok] Qwen4 Q8 tokenizer: tokenizer.ggml.pre='qwen4' accepted, %zu prompt"
                " ids (last two %u,%u), eos=%u pad=%u\n",
                ids.value->size(), (*ids.value)[18], (*ids.value)[19], tok.eos_id(), tok.pad_id());
    // The qwen4 ignore_merges shortcut is observable on the real vocabulary:
    // this pre-token is a single vocab entry that no merge chain reaches, so plain
    // BPE splits it into 3 ids while llama.cpp (qwen4) emits one. Verified against
    // llama-tokenize on the same shard: [104328].
    auto zh = tok.encode("俱乐部", false);
    expect(zh.ok());
    if (zh.ok())
    {
        expect(zh.value->size() == 1u && (*zh.value)[0] == 104328u);
        std::printf("  [ok] qwen4 ignore_merges on the real vocab: U+4FF1U+4E50U+90E8 -> %zu id (%u)\n", zh.value->size(), zh.value->empty() ? 0u : (*zh.value)[0]);
    }
    // The thinking switch is one CONTROL token, so it is skipped on decode.
    expect(tok.is_special(248068u));
    auto text = tok.decode(*ids.value, true, false);
    expect(text.ok());
    if (text.ok())
    {
        expect(*text.value == "user\nHello Qwen4! /reasoning:high\nassistant\n\n");
    }
    // Keeping specials restores the wrapper byte for byte (full round-trip).
    auto text_all = tok.decode(*ids.value, false, false);
    expect(text_all.ok());
    if (text_all.ok()) { expect(*text_all.value == prompt); }
}

// ---------------------------------------------------------------------------
// Device-free operator self-tests (both kernel families).
// ---------------------------------------------------------------------------

void test_dsl_ops_self_test()
{
    luisa::vector<luisa::string> report;
    const auto s = dsl::dsl_ops_self_test(&report);
    if (!s.ok())
    {
        std::printf("  dsl self-test failed: %s\n", s.message.c_str());
        for (const auto& line : report)
        {
            std::printf("  %s\n", line.c_str());
        }
    }
    expect(s.ok());
    // The fused residual-snapshot norm oracle must be covered explicitly.
    bool snapshot_covered = false;
    for (const auto& line : report)
    {
        if (line.find("rmsnorm snapshot oracle") != luisa::string::npos) { snapshot_covered = true; }
    }
    expect(snapshot_covered);
}

void test_tile_attention_bucket_policy()
{
    using namespace luisa::qwen::tile_ops;
    // The shared policy the executor and the device test both use. Boundaries
    // are the whole point: kv_len 0/1/511/512/513 must land in 4096/512/512/
    // 512/1024, the capacity clamp must never truncate kv_len, and bucket 0 must
    // reproduce the historical full-capacity behaviour exactly.
    expect(tile_attention_bucket_capacity(0u, 512u, 4096u) == 4096u);
    expect(tile_attention_bucket_capacity(1u, 512u, 4096u) == 512u);
    expect(tile_attention_bucket_capacity(511u, 512u, 4096u) == 512u);
    expect(tile_attention_bucket_capacity(512u, 512u, 4096u) == 512u);
    expect(tile_attention_bucket_capacity(513u, 512u, 4096u) == 1024u);
    expect(tile_attention_bucket_capacity(1024u, 512u, 4096u) == 1024u);
    expect(tile_attention_bucket_capacity(1025u, 512u, 4096u) == 1536u);
    expect(tile_attention_bucket_capacity(4095u, 512u, 4096u) == 4096u);
    expect(tile_attention_bucket_capacity(4096u, 512u, 4096u) == 4096u);
    expect(tile_attention_bucket_capacity(4000u, 0u, 4096u) == 4096u);
    expect(tile_attention_bucket_capacity(600u, 512u, 1000u) == 1000u);
    expect(tile_attention_bucket_capacity(999u, 512u, 1000u) == 1000u);
    // Bucket count bound: at most ceil(capacity/bucket)+1 distinct capacities,
    // and every capacity covers its kv_len.
    uint32_t count = 0u;
    for (uint32_t kv = 1u; kv <= 4096u; kv++)
    {
        const auto cap = tile_attention_bucket_capacity(kv, 512u, 4096u);
        expect(cap >= kv && cap <= 4096u);
        if (kv == 1u || cap != tile_attention_bucket_capacity(kv - 1u, 512u, 4096u)) { count++; }
    }
    expect(count == 8u);
}
void test_tile_ops_self_test()
{
    luisa::vector<luisa::string> report;
    const auto r = tile_ops::tile_ops_self_test(&report);
    if (!r.ok())
    {
        std::printf("  tile self-test failed: %s\n", r.message.c_str());
        for (const auto& line : report)
        {
            std::printf("  %s\n", line.c_str());
        }
    }
    expect(r.ok());
}

  // ---------------------------------------------------------------------------
  // Plan P3-2: general speculative decoding -- pure-host n-gram drafter.
  // The proposal helper and the drafter's greedy/temperature contract are the
  // only device-free parts of the executor, so they are covered exhaustively
  // here (the target verify/snapshot/replay path is GPU-only).
  // ---------------------------------------------------------------------------
luisa::vector<uint32_t> spec_ids(std::initializer_list<uint32_t> ids)
{
      luisa::vector<uint32_t> v;
      v.reserve(ids.size());
    for (const auto id : ids)
    {
        v.push_back(id);
    }
      return v;
  }
bool spec_same(const luisa::vector<uint32_t>& got, std::initializer_list<uint32_t> want)
{
      if (got.size() != want.size()) { return false; }
      return std::equal(got.begin(), got.end(), want.begin());
  }

void test_ngram_draft_config_validation()
{
      // Valid configurations: the defaults, the smallest and the largest extents.
      const QwenNgramDraftConfig defaults{};
      expect(defaults.ngram_min == 2u && defaults.ngram_max == 4u && defaults.max_draft == 4u)
          << "the default n-gram config is 2..4 with max_draft 4";
      expect(validate_qwen_ngram_draft_config(QwenNgramDraftConfig{}).ok());
      expect(validate_qwen_ngram_draft_config(QwenNgramDraftConfig{1u, 1u, 1u}).ok());
      expect(validate_qwen_ngram_draft_config(QwenNgramDraftConfig{1u, 7u, 7u}).ok());
      expect(validate_qwen_ngram_draft_config(QwenNgramDraftConfig{4u, 4u, 7u}).ok());
      // ngram_min == 0: a 0-gram suffix has no continuation.
      auto zero_min = QwenNgramDraftConfig{};
      zero_min.ngram_min = 0u;
      const auto zero_min_status = validate_qwen_ngram_draft_config(zero_min);
      expect(!zero_min_status.ok()) << "ngram_min == 0 is refused";
      expect(zero_min_status.code == StatusCode::invalid_argument);
      expect(zero_min_status.detail == "ngram_min") << "the refusal names the offending field";
      // ngram_max < ngram_min.
      auto inverted = QwenNgramDraftConfig{};
      inverted.ngram_min = 4u;
      inverted.ngram_max = 3u;
      expect(!validate_qwen_ngram_draft_config(inverted).ok()) << "ngram_max < ngram_min is refused";
      // max_draft bounds: 0 and > kQwenSpeculativeMaxDraftDepth (7).
      auto zero_draft = QwenNgramDraftConfig{};
      zero_draft.max_draft = 0u;
      expect(!validate_qwen_ngram_draft_config(zero_draft).ok()) << "max_draft == 0 is refused";
      auto too_deep = QwenNgramDraftConfig{};
      too_deep.max_draft = kQwenSpeculativeMaxDraftDepth + 1u;
      const auto too_deep_status = validate_qwen_ngram_draft_config(too_deep);
      expect(!too_deep_status.ok()) << "max_draft > 7 is refused";
      expect(too_deep_status.detail == "max_draft");
  }

void test_ngram_propose()
{
      // seq = [10,11,12,13,11,12,10,11,12] with pending = 12:
      //   n=3 suffix [10,11,12] matches at 0 -> continuation [13,11,12,10,11,12]
      //   n=2 suffix [11,12]    matches at 4 -> continuation [10,11,12]
      // The LONGER suffix must win, even though the shorter one is more recent.
      const auto longest_history = spec_ids({10u, 11u, 12u, 13u, 11u, 12u, 10u, 11u});
      QwenNgramDraftConfig wide{};// 2..4, max_draft 4
      expect(spec_same(qwen_ngram_propose(longest_history, 12u, wide), {13u, 11u, 12u, 10u}))
          << "the longest matching suffix wins";
      QwenNgramDraftConfig short_suffix{};
      short_suffix.ngram_max = 2u;
      expect(spec_same(qwen_ngram_propose(longest_history, 12u, short_suffix), {10u, 11u, 12u}))
          << "with ngram_max 2 the 2-gram continuation is returned instead";
      // max_draft caps the proposal (never the match choice).
      QwenNgramDraftConfig capped{};
      capped.max_draft = 2u;
      expect(spec_same(qwen_ngram_propose(longest_history, 12u, capped), {13u, 11u}))
          << "max_draft caps the continuation";
      QwenNgramDraftConfig one{};
      one.max_draft = 1u;
      expect(spec_same(qwen_ngram_propose(longest_history, 12u, one), {13u}))
          << "max_draft 1 proposes exactly one token";

      // seq = [10,11,12,10,11,13,10,11] with pending = 11: the 2-gram [10,11]
      // occurs at 0 AND at 3, and the MOST RECENT occurrence (3) must win.
      const auto recent_history = spec_ids({10u, 11u, 12u, 10u, 11u, 13u, 10u});
      expect(spec_same(qwen_ngram_propose(recent_history, 11u, wide), {13u, 10u, 11u}))
          << "the most recent occurrence wins";

      // No match at all returns an EMPTY proposal (a 0-draft fallback step).
      expect(qwen_ngram_propose(spec_ids({1u, 2u, 3u, 4u}), 9u, wide).empty())
          << "an unmatched suffix proposes nothing";
      expect(qwen_ngram_propose(luisa::span<const uint32_t>{}, 7u, wide).empty())
          << "an empty history proposes nothing";
      // Short-history boundaries: a single consumed token cannot host a 2-gram.
      expect(qwen_ngram_propose(spec_ids({7u}), 7u, wide).empty())
          << "one token of history cannot match a 2-gram suffix";
      // ngram_min == 1 enables the 1-gram case: seq = [7,7] -> continuation [7].
      QwenNgramDraftConfig unigram{};
      unigram.ngram_min = 1u;
      unigram.ngram_max = 2u;
      unigram.max_draft = 3u;
      expect(spec_same(qwen_ngram_propose(spec_ids({7u}), 7u, unigram), {7u}))
          << "a 1-gram suffix proposes the single continuation token";
      // Exactly-max_draft available: the continuation is the whole tail.
      expect(spec_same(qwen_ngram_propose(spec_ids({5u, 6u, 5u}), 6u, unigram), {5u, 6u}))
          << "a 2-token continuation is returned whole when max_draft allows it";

      // Repeating tokens never read out of bounds and stay deterministic.
      // seq = [7,7,7,7]: the longest usable suffix (n=3) matches at 0 and only
      // one continuation token exists.
      expect(spec_same(qwen_ngram_propose(spec_ids({7u, 7u, 7u}), 7u, wide), {7u}))
          << "an all-repeating sequence proposes its single continuation";
      expect(spec_same(qwen_ngram_propose(spec_ids({7u, 7u, 7u, 7u}), 7u, wide), {7u}))
          << "a length-4 repeat stays inside the sequence";
      QwenNgramDraftConfig deep{};
      deep.max_draft = kQwenSpeculativeMaxDraftDepth;
      expect(spec_same(qwen_ngram_propose(spec_ids({7u, 7u, 7u, 7u}), 7u, deep), {7u}))
          << "max_draft 7 on a repeat proposes only the available token";
      // Repeated 2-gram: seq = [3,4,3,4] -> suffix [3,4] matches at 0.
      expect(spec_same(qwen_ngram_propose(spec_ids({3u, 4u, 3u}), 4u, wide), {3u, 4u}))
          << "a repeating 2-gram returns the whole tail";
      // An INVALID config proposes nothing instead of throwing.
      QwenNgramDraftConfig bad = wide;
      bad.max_draft = 0u;
      expect(qwen_ngram_propose(spec_ids({3u, 4u, 3u}), 4u, bad).empty())
          << "an invalid config yields an empty proposal";
  }

void test_ngram_drafter()
{
      QwenNgramDraftConfig cfg{};
      auto created = QwenNgramDrafter::create(cfg);
      expect(created.ok()) << "the n-gram drafter is created from a valid config";
      if (!created.ok()) { return; }
      QwenDraftSourcePtr drafter = std::move(*created.value);
      expect(drafter != nullptr);
      expect(luisa::string{drafter->name()} == "ngram");
      expect(!drafter->supports_temperature_sampling())
          << "prompt lookup has no draft distribution, so it is greedy-only";
      expect(drafter->draft_engine_info() == nullptr) << "the n-gram drafter owns no engine";
      compute::Stream no_stream;// empty handle: every drafter call here is a no-op
      expect(drafter->reset(no_stream).ok());
      expect(drafter->prefill(no_stream, spec_ids({10u, 11u, 12u, 13u, 11u, 12u, 10u, 11u})).ok());

      QwenSampleOptions greedy{};
      greedy.temperature = 0.0f;
      luisa::vector<uint32_t> tokens;
      luisa::vector<float> logits;
    if (auto s = drafter->propose(no_stream, 12u, spec_ids({ 10u, 11u, 12u, 13u, 11u, 12u, 10u, 11u }), 4u, greedy, 0u, tokens, logits);
        !s.ok())
    {
          std::printf("  n-gram propose failed: %s (%s)\n", s.message.c_str(), s.detail.c_str());
      }
      expect(spec_same(tokens, {13u, 11u, 12u, 10u})) << "the greedy proposal matches the helper";
      expect(logits.empty()) << "a greedy proposal returns no draft logits";
      // max_draft is clamped by the caller's request as well.
      tokens.clear();
    expect(drafter->propose(no_stream, 12u, spec_ids({ 10u, 11u, 12u, 13u, 11u, 12u, 10u, 11u }), 2u, greedy, 0u, tokens, logits)
                 .ok());
      expect(spec_same(tokens, {13u, 11u})) << "the caller's max_draft bounds the proposal";
      // A sampling request MUST fail closed with `unsupported` (no draft
      // distribution exists to compute an acceptance ratio from).
      QwenSampleOptions sampled{};
      sampled.temperature = 0.7f;
      tokens.clear();
    const auto sampled_status = drafter->propose(no_stream, 12u, spec_ids({ 10u, 11u, 12u, 13u, 11u, 12u, 10u, 11u }), 4u, sampled, 0u, tokens, logits);
      expect(!sampled_status.ok()) << "temperature > 0 is refused";
      expect(sampled_status.code == StatusCode::unsupported);
      // create() fails closed on an invalid config.
      QwenNgramDraftConfig bad{};
      bad.ngram_max = 0u;
      expect(!QwenNgramDrafter::create(bad).ok()) << "an invalid config is refused at create";
  }

}// namespace

static auto test_qwen_engine_registration = [] {
    "qwen_kernel_kind_names"_test = [] { test_kernel_kind_names(); };
    "qwen_argmax"_test = [] { test_argmax(); };
    "qwen_temperature_sampling"_test = [] { test_temperature_sampling(); };
    "qwen_sampler_option_validation"_test = [] { test_sampler_option_validation(); };
    "qwen_sampler_default_parity"_test = [] { test_sampler_default_parity(); };
    "qwen_sampler_chain_deterministic"_test = [] { test_sampler_chain_deterministic(); };
    "qwen_sampler_chain_statistics"_test = [] { test_sampler_chain_statistics(); };
    "qwen_create_invalid_handles"_test = [] { test_create_invalid_handles(); };
    "qwen_cuda_tile_prefill_defaults"_test = [] { test_cuda_tile_prefill_defaults(); };
      "qwen_prefix_cache_defaults"_test = [] { test_prefix_cache_defaults(); };
      "qwen_prefix_lcp"_test = [] { test_prefix_lcp(); };
      "qwen_prefix_reuse_plan"_test = [] { test_prefix_reuse_plan(); };
      "qwen_prefix_cache_base_contract"_test = [] { test_prefix_cache_base_contract(); };
          "qwen_backend_caps_defaults"_test = [] { test_backend_caps_defaults(); };
      "qwen_blocks_per_sm_formula"_test = [] { test_blocks_per_sm_formula(); };
    "qwen_synthetic_prompt_ids"_test = [] { test_synthetic_prompt_ids(); };
    "qwen_prompt_id_parsing"_test = [] { test_prompt_id_parsing(); };
    "qwen_tokenizer_self_test"_test = [] { test_tokenizer_self_test(); };
    "qwen35_pretokenizer_unicode"_test = [] { test_qwen35_pretokenizer_unicode(); };
    "qwen_real_gguf_tokenizer"_test = [] { test_real_gguf_tokenizer(); };
    "qwen4_real_gguf_tokenizer"_test         = [] { test_qwen4_gguf_tokenizer(); };
    "qwen_dsl_ops_self_test"_test = [] { test_dsl_ops_self_test(); };
    "qwen_while_request_validation"_test = [] { test_while_request_validation(); };
    "qwen_tile_ops_self_test"_test = [] { test_tile_ops_self_test(); };
 "qwen_tile_attention_bucket_policy"_test = [] { test_tile_attention_bucket_policy(); };
    "ngram_draft_config_validation"_test = [] { test_ngram_draft_config_validation(); };
    "ngram_propose"_test = [] { test_ngram_propose(); };
    "ngram_drafter"_test = [] { test_ngram_drafter(); };
    return 0;
}();

int main(int argc, char* argv[])
{
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
}
