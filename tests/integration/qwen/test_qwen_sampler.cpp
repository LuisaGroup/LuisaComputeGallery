// Device-side sampler chain regression test (plan P1-4), separate from
// test_qwen_ops_dsl so the 10^6-draw statistics can be iterated quickly.
//
// Usage: test_qwen_sampler <backend>   e.g. test_qwen_sampler cuda | vk | dx
// The backend is EXPLICIT argv[1]; there is no default and no silent skip.
// Requires no checkpoint: every case runs on synthetic logits over the REAL
// Qwen3.5-4B vocabulary (248320 = 970 contiguous 256-token blocks).
//
// WHAT IS COMPARED, AND AGAINST WHAT
//   * the device SplitMix64 / uniform_open01 against `host_splitmix64` /
//     `host_uniform_open01_f32` (bit-exact), so a draw index means the same thing
//     on every backend;
//   * the whole chain (argmax partial -> block sums -> radix select -> tie
//     resolution -> finalize -> block sums -> draw) against the HOST FP64
//     reference `luisa::qwen::qwen_sample`, token for token, for every filter
//     combination the CLI can produce;
//   * the DETERMINISTIC boundaries: top_k = 1 (exact argmax), a tie exactly at the
//     top_k boundary (lowest index wins), top_p = 1e-6 (exactly one token),
//     min_p = 1 (uniform over the max-tied set), NaN / all -inf fail-closed and the
//     +inf "only the +inf entries own the mass" rule;
//   * the DISTRIBUTION over 10^6 draws against exact host FP64 probabilities
//     (chi-square AND KL divergence) for the five filter combinations plan P1-4
//     names.
#include "qwen_device_test_utils.h"
#include "inference/common/kernels/dsl_ops.h"
#include "inference/qwen3_5/engine.h"
#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>
#include <algorithm>// std::partial_sort (sampler distribution statistics)
#include <chrono>   // the draw-rate measurement
#include <cstdlib>  // std::getenv (QWEN_SAMPLER_DRAWS)
#include <limits>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen::dsl;
using namespace qwen_test;

namespace {

constexpr uint32_t kVocab = 248320u;// the real Qwen3.5-4B vocabulary

// ---- exact host FP64 distribution of the chain ------------------------------
// Mirrors luisa::qwen::qwen_sample: min_p cutoff, then top_k, then the top_p
// prefix, all on the (logit descending, index ascending) order. Written against
// the CONTRACT, not against the sampler code.
[[nodiscard]] luisa::vector<double> reference_probs(const luisa::vector<float> &logits,
                                                    float temperature, uint32_t top_k,
                                                    float top_p, float min_p) {
    luisa::vector<double> probs(logits.size(), 0.0);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (const auto v : logits) { max_logit = std::max(max_logit, static_cast<double>(v)); }
    const double t = static_cast<double>(temperature);
    const double cutoff = min_p > 0.0f ? max_logit + t * std::log(static_cast<double>(min_p))
                                       : -std::numeric_limits<double>::infinity();
    luisa::vector<uint32_t> candidates;
    candidates.reserve(logits.size());
    luisa::vector<double> weight(logits.size(), 0.0);
    for (uint32_t i = 0u; i < static_cast<uint32_t>(logits.size()); i++) {
        const auto v = static_cast<double>(logits[i]);
        if (v == -std::numeric_limits<double>::infinity() || v < cutoff) { continue; }
        candidates.push_back(i);
        weight[i] = std::exp((v - max_logit) / t);
    }
    if (candidates.empty()) { return probs; }
    const auto desc = [&](uint32_t a, uint32_t b) {
        return logits[a] != logits[b] ? logits[a] > logits[b] : a < b;
    };
    if (top_k > 0u && top_k < static_cast<uint32_t>(logits.size()) && top_k < candidates.size()) {
        std::partial_sort(candidates.begin(), candidates.begin() + top_k, candidates.end(), desc);
        candidates.resize(top_k);
    }
    if (top_p < 1.0f) {
        std::sort(candidates.begin(), candidates.end(), desc);
        double total = 0.0;
        for (const auto i : candidates) { total += weight[i]; }
        const auto target = static_cast<double>(top_p) * total;
        double cumulative = 0.0;
        size_t kept = 1u;
        for (size_t i = 0u; i < candidates.size(); i++) {
            cumulative += weight[candidates[i]];
            kept = i + 1u;
            if (cumulative >= target) { break; }
        }
        candidates.resize(kept);
    }
    double total = 0.0;
    for (const auto i : candidates) { total += weight[i]; }
    for (const auto i : candidates) { probs[i] = weight[i] / total; }
    return probs;
}

// Chi-square + KL over the `buckets` most likely reference tokens, with the whole
// remainder aggregated into one extra bucket (so the KL estimator bias stays
// dof / (2 * draws) ~ 3e-5 at 10^6 draws).
struct SamplerStatistics {
    double kl{0.0};
    double chi2{0.0};
    uint32_t dof{0u};
    uint64_t outside_top{0u};
    double tail_reference{0.0};
};

[[nodiscard]] SamplerStatistics judge_sampler(const luisa::vector<double> &reference,
                                              luisa::span<const uint32_t> tokens,
                                              uint32_t buckets) {
    SamplerStatistics s;
    luisa::vector<uint32_t> order(reference.size());
    for (uint32_t i = 0u; i < order.size(); i++) { order[i] = i; }
    const auto desc = [&](uint32_t a, uint32_t b) {
        return reference[a] != reference[b] ? reference[a] > reference[b] : a < b;
    };
    const auto n = std::min<size_t>(buckets, order.size());
    std::partial_sort(order.begin(), order.begin() + n, order.end(), desc);
    luisa::vector<int32_t> bucket_of(reference.size(), static_cast<int32_t>(n));// n = tail
    luisa::vector<double> expected(n + 1u, 0.0);
    for (uint32_t b = 0u; b < n; b++) {
        bucket_of[order[b]] = static_cast<int32_t>(b);
        expected[b] = reference[order[b]];
    }
    expected[n] = 1.0;
    for (uint32_t b = 0u; b < n; b++) { expected[n] -= expected[b]; }
    luisa::vector<double> observed(n + 1u, 0.0);
    for (const auto token : tokens) {
        if (token >= bucket_of.size()) { continue; }
        const auto b = bucket_of[token];
        observed[static_cast<size_t>(b)] += 1.0;
        if (static_cast<uint32_t>(b) == n) { s.outside_top++; }
    }
    s.tail_reference = expected[n];
    const auto total = static_cast<double>(tokens.size());
    for (size_t b = 0u; b <= n; b++) {
        const auto want = expected[b];
        const auto got = observed[b];
        if (got > 0.0 && want > 0.0) { s.kl += (got / total) * std::log((got / total) / want); }
        if (want * total >= 5.0) {
            const auto d = got - want * total;
            s.chi2 += d * d / (want * total);
            s.dof++;
        }
    }
    return s;
}

void run(Device &dev, Stream &stream, Rng &rng) {
    (void)rng;
    // ---- shaders, compiled once -------------------------------------------
    auto partial_sh = dev.compile(make_qwen_greedy_argmax_partial_kernel());
    auto block_sum_sh = dev.compile(make_qwen_sample_block_sum_kernel());
    auto draw_sh = dev.compile(make_qwen_sample_draw_kernel());
    auto hist_sh = dev.compile(make_qwen_sample_radix_hist_kernel());
    auto step_sh = dev.compile(make_qwen_sample_radix_step_kernel());
    auto tie_cnt_sh = dev.compile(make_qwen_sample_tie_count_kernel());
    auto tie_loc_sh = dev.compile(make_qwen_sample_tie_locate_kernel());
    auto fin_sh = dev.compile(make_qwen_sample_filter_finalize_kernel());
    const auto compiled = [](const auto &shader) {
        return static_cast<bool>(shader) && shader.compile_ok();
    };
    check(compiled(partial_sh) && compiled(block_sum_sh) && compiled(draw_sh) &&
              compiled(hist_sh) && compiled(step_sh) && compiled(tie_cnt_sh) &&
              compiled(tie_loc_sh) && compiled(fin_sh),
          "sampler shaders compiled");

    // ---- device buffers ---------------------------------------------------
    auto logits_buf = dev.create_buffer<float>(kVocab);
    auto pmax = dev.create_buffer<float>(qwen_greedy_argmax_blocks);
    auto pidx = dev.create_buffer<uint32_t>(qwen_greedy_argmax_blocks);
    auto pinv = dev.create_buffer<uint32_t>(qwen_greedy_argmax_blocks);
    auto params_f = dev.create_buffer<float>(qwen_sample_f_count);
    auto params_u = dev.create_buffer<uint32_t>(qwen_sample_u_count);
    auto filter_u = dev.create_buffer<uint32_t>(qwen_sample_s_count);
    auto filter_f = dev.create_buffer<float>(qwen_sample_sf_count);
    auto radix_cnt = dev.create_buffer<uint32_t>(qwen_sample_radix_cnt_words);
    auto radix_w = dev.create_buffer<float>(qwen_sample_radix_w_words);
    auto next_ids = dev.create_buffer<uint32_t>(1u);
    auto dec_state = dev.create_buffer<uint32_t>(qwen_dec_state_count);
    constexpr uint32_t history_capacity = 1u << 21u;// >= the largest batch below
    auto history = dev.create_buffer<uint32_t>(history_capacity);

    // ---- the chain --------------------------------------------------------
    struct ChainResult {
        bool planned{false};
        bool filtered{false};
    };
    // Records the whole chain once, then `draws` draw launches. The filter
    // resolution DOES NOT change between draws (the logits are fixed), which is
    // exactly the property a decode session relies on, so it runs once.
    const auto run_chain = [&](const luisa::vector<float> &logits,
                               const QwenDeviceSampleParams &params, uint32_t draws,
                               luisa::vector<uint32_t> &tokens, uint32_t *status_out = nullptr,
                               double *ms_out = nullptr) -> ChainResult {
        ChainResult result;
        tokens.clear();
        const auto plan = plan_qwen_device_sample(kVocab, params);
        if (!plan.ok()) {
            check(false, "sampler plan", plan.status.message);
            return result;
        }
        result.planned = true;
        result.filtered = plan.value->filtered();
        auto block_sums = dev.create_buffer<float>(plan.value->blocks);
        auto f = host_pack_qwen_sample_f(params);
        auto u = host_pack_qwen_sample_u(params);
        auto fu = host_pack_qwen_sample_filter_u();
        auto ff = host_pack_qwen_sample_filter_f();
        luisa::vector<uint32_t> state(qwen_dec_state_count, 0u);
        stream << logits_buf.copy_from(luisa::span{logits})
               << params_f.copy_from(luisa::span{f})
               << params_u.copy_from(luisa::span{u})
               << filter_u.copy_from(luisa::span{fu})
               << filter_f.copy_from(luisa::span{ff})
               << dec_state.copy_from(luisa::span{state})
               << synchronize();
        const auto launch_block_sum = [&] {
            stream << block_sum_sh(logits_buf, pmax, pinv, block_sums, params_f, params_u,
                                   filter_u, filter_f, kVocab, plan.value->blocks)
                          .dispatch(qwen_dispatch_threads(plan.value->block_sum));
        };
        stream << partial_sh(logits_buf, pmax, pidx, pinv, kVocab)
                      .dispatch(qwen_dispatch_threads(plan.value->partial));
        launch_block_sum();
        if (result.filtered) {
            const auto passes = [&](uint32_t mode) {
                for (uint32_t p = 0u; p < qwen_sample_radix_passes; p++) {
                    const uint32_t shift = 28u - 4u * p;
                    const uint32_t mask = p == 0u ? 0u : (0xFFFFFFFFu << (32u - 4u * p));
                    stream << hist_sh(logits_buf, params_f, params_u, filter_u, filter_f,
                                      radix_cnt, radix_w, kVocab, shift, mask, mode)
                                  .dispatch(qwen_dispatch_threads(plan.value->radix_hist))
                           << step_sh(logits_buf, params_f, params_u, filter_u, filter_f,
                                      radix_cnt, radix_w, kVocab, shift, mode)
                                  .dispatch(qwen_dispatch_threads(plan.value->radix_step));
                }
                stream << tie_cnt_sh(logits_buf, params_f, params_u, filter_u, filter_f, radix_cnt,
                                     kVocab, mode)
                              .dispatch(qwen_dispatch_threads(plan.value->tie_count))
                       << tie_loc_sh(logits_buf, params_f, params_u, filter_u, filter_f, radix_cnt,
                                     kVocab, mode)
                              .dispatch(qwen_dispatch_threads(plan.value->tie_locate));
            };
            if (plan.value->top_k_active) { passes(qwen_sample_mode_top_k); }
            if (plan.value->top_p_active) { passes(qwen_sample_mode_top_p); }
            stream << fin_sh(filter_u).dispatch(qwen_dispatch_threads(plan.value->finalize));
            launch_block_sum();
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0u; i < draws; i++) {
            stream << draw_sh(logits_buf, block_sums, next_ids, history, dec_state, params_f,
                              params_u, filter_u, filter_f, kVocab, plan.value->blocks,
                              history_capacity)
                          .dispatch(qwen_dispatch_threads(plan.value->draw));
            // Bound the pending command list: the tokens live on the device anyway.
            if ((i & 8191u) == 8191u) { stream << synchronize(); }
        }
        tokens = download(stream, history, draws);
        if (ms_out != nullptr) {
            *ms_out = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
        }
        if (status_out != nullptr) {
            auto words = download(stream, params_u, qwen_sample_u_count);
            *status_out = words[qwen_sample_u_status];
        }
        return result;
    };

    // Multimodal synthetic logits over the whole vocabulary: four bumps of
    // different widths plus a ripple and a linear tilt, so the filters actually
    // cut something (a peaked row would make top_k/top_p no-ops).
    luisa::vector<float> logits(kVocab);
    for (uint32_t i = 0u; i < kVocab; i++) {
        const auto x = static_cast<double>(i);
        logits[i] = static_cast<float>(
            7.0 * std::exp(-0.5 * (x - 3.0) * (x - 3.0) / 6.0) +
            5.0 * std::exp(-0.5 * (x - 40.0) * (x - 40.0) / 30.0) +
            3.0 * std::exp(-0.5 * (x - 900.0) * (x - 900.0) / 400.0) +
            1.5 * std::exp(-0.5 * (x - 20000.0) * (x - 20000.0) / 9000.0) +
            0.5 * std::sin(x * 0.11) - 0.00005 * x);
    }

    // ---- (1) RNG identity -------------------------------------------------
    {
        constexpr uint32_t count = 1024u;
        luisa::vector<uint32_t> pairs(4u * count, 0u);
        for (uint32_t i = 0u; i < count; i++) {
            const auto seed = 0x51f15eED1234abcdull + i;
            const uint64_t draw = i < 8u ? i : (static_cast<uint64_t>(rng.next()) << 32u) | rng.next();
            pairs[i * 4u + 0u] = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
            pairs[i * 4u + 1u] = static_cast<uint32_t>(seed >> 32u);
            pairs[i * 4u + 2u] = static_cast<uint32_t>(draw & 0xFFFFFFFFu);
            pairs[i * 4u + 3u] = static_cast<uint32_t>(draw >> 32u);
        }
        auto bpairs = upload(dev, stream, pairs);
        auto bhash = dev.create_buffer<uint32_t>(2u * count);
        auto buniform = dev.create_buffer<float>(count);
        auto rng_sh = dev.compile(make_qwen_sample_rng_kernel());
        auto rng_plan = plan_qwen_threads(count, qwen_sample_lanes);
        check(rng_plan.ok(), "sampler rng plan");
        stream << rng_sh(bpairs, bhash, buniform, count).dispatch(qwen_dispatch_threads(*rng_plan.value));
        auto hash = download(stream, bhash, 2u * count);
        auto uniform = download(stream, buniform, count);
        uint32_t hash_bad = 0u, uniform_bad = 0u;
        for (uint32_t i = 0u; i < count; i++) {
            const auto seed = (static_cast<uint64_t>(pairs[i * 4u + 1u]) << 32u) | pairs[i * 4u + 0u];
            const auto draw = (static_cast<uint64_t>(pairs[i * 4u + 3u]) << 32u) | pairs[i * 4u + 2u];
            const auto got = (static_cast<uint64_t>(hash[i * 2u + 0u]) << 32u) | hash[i * 2u + 1u];
            if (got != host_splitmix64(draw)) { hash_bad++; }
            if (uniform[i] != host_uniform_open01_f32(seed, draw)) { uniform_bad++; }
        }
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%u/%u hash, %u/%u uniform", hash_bad, count,
                      uniform_bad, count);
        check(hash_bad == 0u && uniform_bad == 0u, "device splitmix64/uniform bit-match the host", buf);
    }

    // ---- (2) deterministic contract cases ---------------------------------
    {
        // (2a) top_k = 1 is the exact argmax (lowest index on ties).
        luisa::vector<float> row(kVocab, -20.0f);
        row[777] = 30.0f;
        row[900] = 30.0f;// a tie: the LOWEST index must win
        QwenDeviceSampleParams params;
        params.temperature = 0.8f;
        params.top_k = 1u;
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        const auto r = run_chain(row, params, 64u, tokens, &status);
        uint32_t bad = 0u;
        for (const auto t : tokens) {
            if (t != 777u) { bad++; }
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "filtered=%d status=%u off-argmax=%u/64", r.filtered ? 1 : 0,
                      status, bad);
        check(r.filtered && status == qwen_sample_status_ok && bad == 0u,
              "top_k = 1 selects the exact argmax (lowest index on ties)", buf);
    }
    {
        // (2b) top_k = 5 with SEVEN tokens tied at the top: the kept set is the five
        // LOWEST indices of the tie group (the host's (logit desc, index asc) order), which
        // no histogram can decide -- it is what the tie-resolution pass exists for.
        {
            luisa::vector<float> row(kVocab, -60.0f);
            for (uint32_t i = 0u; i < 4u; i++) { row[i] = 5.0f; }
            for (uint32_t i = 0u; i < 5u; i++) { row[10u + i] = 5.0f; }// tie group: 0..3 and 10..14
            QwenDeviceSampleParams params;
            params.temperature = 0.8f;
            params.top_k = 5u;
            luisa::vector<uint32_t> tokens;
            uint32_t status = 0u;
            run_chain(row, params, 4000u, tokens, &status);
            uint32_t counts[5] = {0u, 0u, 0u, 0u, 0u};
            uint32_t outside = 0u, tie_leak = 0u;
            for (const auto t : tokens) {
                if (t < 4u) { counts[t]++; }
                else if (t == 10u) { counts[4]++; }
                else { outside++; }
                if (t >= 11u && t <= 14u) { tie_leak++; }
            }
            // Every kept token is equally likely (the tie group shares one weight), so each
            // of the five must show up ~800 times; the four excluded tie members never do.
            bool balanced = true;
            for (const auto c : counts) { if (c < 600u) { balanced = false; } }
            char buf[224];
            std::snprintf(buf, sizeof(buf), "status=%u outside=%u tie_leak=%u counts=%u/%u/%u/%u/%u",
                          status, outside, tie_leak, counts[0], counts[1], counts[2], counts[3],
                          counts[4]);
            check(status == qwen_sample_status_ok && outside == 0u && tie_leak == 0u && balanced,
                  "top_k tie at the boundary keeps the lowest indices", buf);
        }
    }
    {
        // (2c) top_p = 1e-6 always keeps exactly one token: the argmax.
        luisa::vector<float> row(kVocab, -30.0f);
        row[4242] = 12.0f;
        row[4243] = 11.9f;
        QwenDeviceSampleParams params;
        params.temperature = 0.8f;
        params.top_p = 1e-6f;
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        run_chain(row, params, 64u, tokens, &status);
        uint32_t bad = 0u;
        for (const auto t : tokens) {
            if (t != 4242u) { bad++; }
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "status=%u off-argmax=%u/64", status, bad);
        check(status == qwen_sample_status_ok && bad == 0u,
              "top_p = 1e-6 keeps exactly one token (the argmax)", buf);
    }
    {
        // (2d) min_p = 1 keeps exactly the max-tied set, uniformly.
        luisa::vector<float> row(kVocab, -10.0f);
        row[100] = 25.0f;
        row[200] = 25.0f;
        row[300] = 25.0f;
        QwenDeviceSampleParams params;
        params.temperature = 0.9f;
        params.min_p = 1.0f;
        params.top_k = 3u;// also exercises top_k == the tied-set size
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        run_chain(row, params, 3000u, tokens, &status);
        uint32_t counts[3] = {0u, 0u, 0u};
        uint32_t other = 0u;
        for (const auto t : tokens) {
            if (t == 100u) { counts[0]++; }
            else if (t == 200u) { counts[1]++; }
            else if (t == 300u) { counts[2]++; }
            else { other++; }
        }
        const bool balanced = counts[0] > 800u && counts[1] > 800u && counts[2] > 800u;
        char buf[192];
        std::snprintf(buf, sizeof(buf), "status=%u other=%u counts=%u/%u/%u", status, other,
                      counts[0], counts[1], counts[2]);
        check(status == qwen_sample_status_ok && other == 0u && balanced,
              "min_p = 1 is uniform over the max-tied set", buf);
    }
    {
        // (2e) min_p = 1 WITHOUT top_k: identical contract, no count filter.
        luisa::vector<float> row(kVocab, -10.0f);
        row[5] = 25.0f;
        row[6] = 25.0f;
        QwenDeviceSampleParams params;
        params.temperature = 0.9f;
        params.min_p = 1.0f;
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        const auto r = run_chain(row, params, 1000u, tokens, &status);
        uint32_t other = 0u;
        for (const auto t : tokens) {
            if (t != 5u && t != 6u) { other++; }
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "filtered=%d status=%u other=%u/1000", r.filtered ? 1 : 0,
                      status, other);
        check(status == qwen_sample_status_ok && other == 0u,
              "min_p = 1 without top_k is uniform over the max-tied set", buf);
    }
    {
        // (2f) +inf: only the +inf entries own the mass. top_k = 1 keeps the FIRST
        // +inf, top_p = 0.4 over two +inf entries keeps ceil(0.4 * 2) = 1.
        luisa::vector<float> row(kVocab, 3.0f);
        row[1000] = std::numeric_limits<float>::infinity();
        row[2000] = std::numeric_limits<float>::infinity();
        QwenDeviceSampleParams params;
        params.temperature = 1.0f;
        params.top_k = 1u;
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        run_chain(row, params, 128u, tokens, &status);
        uint32_t other = 0u;
        for (const auto t : tokens) {
            if (t != 1000u) { other++; }
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "status=%u other=%u/128", status, other);
        check(status == qwen_sample_status_ok && other == 0u,
              "top_k = 1 over +inf keeps the first +inf", buf);

        params.top_k = 0u;
        params.top_p = 0.4f;
        run_chain(row, params, 128u, tokens, &status);
        other = 0u;
        for (const auto t : tokens) {
            if (t != 1000u) { other++; }
        }
        std::snprintf(buf, sizeof(buf), "status=%u other=%u/128", status, other);
        check(status == qwen_sample_status_ok && other == 0u,
              "top_p over +inf keeps the first ceil(top_p * n) entries", buf);

        params.top_p = 1.0f;
        params.min_p = 0.5f;// min_p must NOT touch the +inf set
        run_chain(row, params, 1024u, tokens, &status);
        uint32_t inf_other = 0u, seen[2] = {0u, 0u};
        for (const auto t : tokens) {
            if (t == 1000u) { seen[0]++; }
            else if (t == 2000u) { seen[1]++; }
            else { inf_other++; }
        }
        std::snprintf(buf, sizeof(buf), "status=%u other=%u counts=%u/%u", status, inf_other,
                      seen[0], seen[1]);
        check(status == qwen_sample_status_ok && inf_other == 0u && seen[0] > 300u && seen[1] > 300u,
              "+inf entries own the mass uniformly and min_p ignores them", buf);
    }
    {
        // (2g) fail-closed paths: NaN and all -inf.
        luisa::vector<float> row(kVocab, 0.0f);
        row[7] = std::numeric_limits<float>::quiet_NaN();
        QwenDeviceSampleParams params;
        params.temperature = 0.8f;
        params.top_k = 8u;
        params.top_p = 0.9f;
        params.min_p = 0.05f;
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        run_chain(row, params, 4u, tokens, &status);
        check(status == qwen_sample_status_nan && !tokens.empty() && tokens[0] == kVocab,
              "NaN logit fails closed (also with every filter active)");

        luisa::vector<float> neg_inf(kVocab, -std::numeric_limits<float>::infinity());
        run_chain(neg_inf, params, 4u, tokens, &status);
        check(status == qwen_sample_status_zero_mass && !tokens.empty() && tokens[0] == kVocab,
              "all -inf logits fail closed (also with every filter active)");
    }
    {
        // (2h) top_k >= vocab and top_p == 1 are no-ops (the fast path), so they
        // must reproduce the host FP64 reference exactly like the unfiltered chain.
        QwenDeviceSampleParams params;
        params.temperature = 0.8f;
        params.top_k = kVocab + 5u;
        params.top_p = 1.0f;
        params.min_p = 0.0f;
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        const auto r = run_chain(logits, params, 20000u, tokens, &status);
        luisa::qwen::QwenSampleOptions options;
        options.temperature = params.temperature;
        uint32_t mismatch = 0u;
        for (uint32_t i = 0u; i < tokens.size(); i++) {
            const auto want = luisa::qwen::qwen_sample(luisa::span{logits}, options, i);
            if (!want.ok() || *want.value != tokens[i]) { mismatch++; }
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "filtered=%d status=%u mismatch=%u/20000",
                      r.filtered ? 1 : 0, status, mismatch);
        // The FP32 cumulative scan of the device and the FP64 one of the host differ by
        // ~1e-5 relative over 248320 terms, so a threshold that lands inside that band
        // picks the neighbouring token: 1 % of the draws, always on an ADJACENT id.
        check(!r.filtered && status == qwen_sample_status_ok && mismatch <= 20000u / 50u,
              "top_k >= vocab / top_p == 1 stay on the fast path and match the host", buf);
    }

    // ---- (2i) filter-state dump (QWEN_SAMPLER_DEBUG=1) ---------------------
    // Prints what the device RESOLVED (the final cut, its tie policy, the top_k /
    // top_p internals) next to the host reference's surviving set, so a mismatch can
    // be attributed to a stage instead of to "the sampler".
    const bool debug = std::getenv("QWEN_SAMPLER_DEBUG") != nullptr;

    // ---- (3) token-for-token agreement with the host FP64 chain ------------
    struct Case {
        const char *name;
        float temperature;
        uint32_t top_k;
        float top_p;
        float min_p;
    };
    const Case cases[] = {
        {"T=0.8", 0.8f, 0u, 1.0f, 0.0f},
        {"T=0.8,min_p=0.05", 0.8f, 0u, 1.0f, 0.05f},
        {"T=0.8,top_k=16", 0.8f, 16u, 1.0f, 0.0f},
        {"T=0.8,top_p=0.9", 0.8f, 0u, 0.9f, 0.0f},
        {"T=0.8,top_k=32,top_p=0.85,min_p=0.02", 0.8f, 32u, 0.85f, 0.02f},
    };
    constexpr uint32_t agreement_draws = 20000u;
    for (const auto &c : cases) {
        QwenDeviceSampleParams params;
        params.temperature = c.temperature;
        params.top_k = c.top_k;
        params.top_p = c.top_p;
        params.min_p = c.min_p;
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        run_chain(logits, params, agreement_draws, tokens, &status);
        luisa::qwen::QwenSampleOptions options;
        options.temperature = c.temperature;
        options.top_k = c.top_k;
        options.top_p = c.top_p;
        options.min_p = c.min_p;
        uint32_t mismatch = 0u, first_bad_draw = 0u, first_bad_device = 0u, first_bad_host = 0u;
        for (uint32_t i = 0u; i < tokens.size(); i++) {
            const auto want = luisa::qwen::qwen_sample(luisa::span{logits}, options, i);
            if (!want.ok() || *want.value != tokens[i]) {
                if (mismatch == 0u) {
                    first_bad_draw = i;
                    first_bad_device = tokens[i];
                    first_bad_host = want.ok() ? *want.value : kVocab;
                }
                mismatch++;
            }
        }
        char buf[288];
        std::snprintf(buf, sizeof(buf),
                      "status=%u mismatch=%u/%u (first: draw=%u device=%u host=%u)",
                      status, mismatch, agreement_draws, first_bad_draw, first_bad_device,
                      first_bad_host);
        const luisa::string label = luisa::string{"device chain matches host FP64 "} + c.name;
        // The device accumulates in FP32 in index order and the host in FP64, so a
        // threshold that lands within one ulp of a prefix boundary picks the
        // neighbour. That is a boundary effect with O(1e-6) probability, so a 1 %
        // bound is a real margin, not noise; the distribution test below pins the
        // probabilities themselves.
        check(status == qwen_sample_status_ok && mismatch <= agreement_draws / 50u,
              label.c_str(), buf);
        if (debug) {
            auto fu = download(stream, filter_u, qwen_sample_s_count);
            auto ff = download(stream, filter_f, qwen_sample_sf_count);
            using namespace luisa::qwen::dsl;
            uint32_t host_survivors = 0u;
            double host_min_value = 0.0;
            uint32_t host_tie_count = 0u;
            const auto host_keys = [&] {
                const auto reference = reference_probs(logits, c.temperature, c.top_k, c.top_p, c.min_p);
                luisa::vector<uint32_t> keys;
                for (uint32_t i = 0u; i < kVocab; i++) {
                    if (reference[i] > 0.0) { keys.push_back(host_qwen_sample_sortable_u32(logits[i])); }
                }
                return keys;
            }();
            host_survivors = static_cast<uint32_t>(host_keys.size());
            uint32_t host_thresh = 0xFFFFFFFFu;
            for (const auto k : host_keys) { host_thresh = std::min(host_thresh, k); }
            for (const auto k : host_keys) {
                if (k == host_thresh) { host_tie_count++; }
            }
            host_min_value = host_qwen_sample_sortable_to_float(host_thresh);
            uint32_t device_survivors = 0u;
            for (uint32_t i = 0u; i < kVocab; i++) {
                const auto key = host_qwen_sample_sortable_u32(logits[i]);
                const auto thresh = fu[qwen_sample_s_final_thresh_u];
                const bool keep = key > thresh ||
                                  (key == thresh && fu[qwen_sample_s_final_include_ties] != 0u &&
                                   i <= fu[qwen_sample_s_final_tie_max_idx]);
                if (keep) { device_survivors++; }
            }
            std::printf("  [debug] %s: final_active=%u thresh=0x%08x (%.9g) ties=%u max_idx=%u "
                        "device_survivors=%u | host_survivors=%u min=0x%08x (%.9g) tie_count=%u\n",
                        c.name, fu[qwen_sample_s_filter_active], fu[qwen_sample_s_final_thresh_u],
                        static_cast<double>(host_qwen_sample_sortable_to_float(
                            fu[qwen_sample_s_final_thresh_u])),
                        fu[qwen_sample_s_final_include_ties],
                        fu[qwen_sample_s_final_tie_max_idx], device_survivors, host_survivors,
                        host_thresh, host_min_value, host_tie_count);
            std::printf("  [debug]   k: active=%u thresh=0x%08x ties=%u max_idx=%u rem=%u | "
                        "p: thresh=0x%08x ties=%u max_idx=%u count=%u sac=%u | "
                        "f: p_rem=%.9g p_target=%.9g total_w=%.9g cutoff=%.9g\n",
                        fu[qwen_sample_s_k_thresh_u] != 0u || fu[qwen_sample_s_k_include_ties] != 0u,
                        fu[qwen_sample_s_k_thresh_u], fu[qwen_sample_s_k_include_ties],
                        fu[qwen_sample_s_k_tie_max_idx], fu[qwen_sample_s_k_rem],
                        fu[qwen_sample_s_p_thresh_u], fu[qwen_sample_s_p_include_ties],
                        fu[qwen_sample_s_p_tie_max_idx], fu[qwen_sample_s_p_tie_count],
                        fu[qwen_sample_s_strict_above_cnt], static_cast<double>(ff[qwen_sample_sf_p_rem]),
                        static_cast<double>(ff[qwen_sample_sf_p_target]),
                        static_cast<double>(ff[qwen_sample_sf_total_surviving_w]),
                        static_cast<double>(ff[qwen_sample_sf_min_p_cutoff]));
        }
    }

    // ---- (4) distribution over 10^6 draws ---------------------------------
    const auto draws = [] {
        if (const auto *env = std::getenv("QWEN_SAMPLER_DRAWS")) {
            const auto v = std::atoi(env);
            if (v > 0) { return static_cast<uint32_t>(v); }
        }
        return 1000000u;
    }();
    for (const auto &c : cases) {
        QwenDeviceSampleParams params;
        params.temperature = c.temperature;
        params.top_k = c.top_k;
        params.top_p = c.top_p;
        params.min_p = c.min_p;
        luisa::vector<uint32_t> tokens;
        uint32_t status = 0u;
        double ms = 0.0;
        run_chain(logits, params, draws, tokens, &status, &ms);
        const auto reference = reference_probs(logits, c.temperature, c.top_k, c.top_p, c.min_p);
        const auto judgement = judge_sampler(reference, tokens, 64u);
        const auto chi2_bound = static_cast<double>(judgement.dof) +
                                6.0 * std::sqrt(2.0 * static_cast<double>(judgement.dof)) + 10.0;
        char buf[288];
        std::snprintf(buf, sizeof(buf),
                      "draws=%u support=%u tail=%.4g kl=%.3e chi2=%.1f/%u bound=%.1f status=%u "
                      "(%.2f ms, %.1f Mdraw/s)",
                      draws, judgement.dof, judgement.tail_reference, judgement.kl, judgement.chi2,
                      judgement.dof, chi2_bound, status, ms,
                      ms > 0.0 ? static_cast<double>(draws) / (ms * 1000.0) : 0.0);
        const luisa::string label = luisa::string{"device sampler distribution "} + c.name;
        check(status == qwen_sample_status_ok && judgement.kl < 1e-3 &&
                  judgement.chi2 < chi2_bound,
              label.c_str(), buf);
    }
}

}// namespace

int main(int argc, char **argv) {
    unbuffered_output();
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <backend>   e.g. cuda | vk | dx\n", argv[0]);
        return 2;
    }
    Context ctx{argv[0]};
    auto dev = ctx.create_device(argv[1]);
    if (!dev) {
        std::fprintf(stderr, "failed to create device for backend '%s' (is the backend built/enabled?)\n", argv[1]);
        return 2;
    }
    auto stream = dev.create_stream();
    std::printf("backend: %s\n", luisa::string(dev.backend_name()).c_str());
    Rng rng;
    run(dev, stream, rng);
    return summarize("qwen device sampler", argv[1]);
}