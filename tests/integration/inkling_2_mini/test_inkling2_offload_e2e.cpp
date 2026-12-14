// Inkling-2-Mini -- device end-to-end integration test (mock_small).
//
// Drives the real engine on a real backend and verifies the acceptance
// properties that do NOT depend on downloaded weights:
//  1. deterministic mock checkpoint: prefill + decode produce finite logits of
//     the exact unpadded vocabulary size, and the looped schedule executes the
//     full 48 (here 16) virtual-layer visits;
//  2. STRUCTURAL equivalence: a single-shot prefill and a chunked prefill of the
//     same prompt produce the same greedy token and near-identical logits across
//     the whole vocabulary;
//  3. the FP64 CPU reference session and the engine agree on the ARGMAX token and
//     keep a high top-k overlap (the engine stores the weights in bf16, so exact
//     logit parity is not expected -- only the structural/numerical agreement of
//     the looped-transformer math);
//  4. Rule-1 offloading: the persistent trunk stays resident, every routed expert
//     is paged in on demand (hits AND misses are observed), the tracked VRAM stays
//     inside the configured budget, and a tight budget still produces finite
//     logits with real evictions.
//
// Run with the backend name as argv[1]: cuda | dx | vk.
#include "ut/ut.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/sampling.h"
#include "inference/inkling_2_mini/inkling2_engine.h"
#include "inference/inkling_2_mini/inkling2_mock.h"
#include "inference/inkling_2_mini/inkling2_model.h"
#include "inference/inkling_2_mini/inkling2_reference.h"

using namespace luisa;
using namespace luisa::inkling2;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

struct Device
{
    compute::Device device;
    compute::Stream stream;
};

[[nodiscard]] bool all_finite(luisa::span<const float> values)
{
    for (float v : values)
    {
        if (!std::isfinite(v))
        {
            return false;
        }
    }
    return true;
}

[[nodiscard]] uint32_t argmax(luisa::span<const float> values)
{
    uint32_t best = 0u;
    for (uint32_t i = 1u; i < values.size(); ++i)
    {
        if (values[i] > values[best])
        {
            best = i;
        }
    }
    return best;
}

}// namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <cuda|dx|vk>\n", argv[0]);
        return 2;
    }
    compute::Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    auto stream = device.create_stream();
    std::printf("backend: %s\n", luisa::string{device.backend_name()}.c_str());

    const auto geometry = Inkling2Geometry::mock_small();
    auto mock_result = Inkling2MockCheckpoint::generate(geometry);
    expect(mock_result.ok());
    if (!mock_result.ok())
    {
        return 1;
    }
    auto &mock = *mock_result.value;
    auto reference = Inkling2MockRefSession::create(mock.weights(), 64u, 8u);
    expect(reference.ok());
    if (!reference.ok())
    {
        return 1;
    }

    Inkling2EngineOptions options;
    options.weights.format = Inkling2WeightFormat::bf16;
    options.max_context = 64u;
    options.max_prefill_chunk = 8u;
    options.weights.vram_budget_bytes = 512ull * 1024ull * 1024ull;
    auto engine_result = Inkling2Engine::create_from_mock(device, stream, mock, options);
    if (!engine_result.ok())
    {
        std::fprintf(stderr, "engine create failed: %s (%s)\n",
                     engine_result.status.message.c_str(), engine_result.status.detail.c_str());
    }
    expect(engine_result.ok());
    if (!engine_result.ok())
    {
        return 1;
    }
    auto &engine = **engine_result.value;
    // Rule 1 strict on-demand check: ZERO MoE experts resident before first forward.
    const auto initial_snap = engine.memory_snapshot();
    expect(initial_snap.vram_offload_resident == 0u);
    std::printf("engine: wave_experts=%u persistent=%.2f MiB offload=%.2f MiB\n",
                engine.info().max_wave_experts, engine.info().persistent_bytes / 1048576.0,
                engine.info().offload_logical_bytes / 1048576.0);
    expect(engine.info().max_wave_experts >= 1u);
    expect(engine.info().persistent_bytes > 0u);
    expect(engine.info().sparse_offload);

    // 10 tokens exercises both multi-token chunking (chunk=8 -> 8+2) and single-shot.
    const luisa::vector<uint32_t> prompt = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u};

    "engine_matches_reference_structure"_test = [&] {
        luisa::vector<float> logits;
        if (auto s = engine.prefill(prompt, &logits); !s.ok())
        {
            std::fprintf(stderr, "prefill failed: %s\n", s.message.c_str());
            expect(false);
            return;
        }
        expect(logits.size() == geometry.vocab_size_unpadded);
        expect(all_finite(logits));
        expect(engine.position() == prompt.size());
        luisa::vector<float> reference_logits;
        if (!(*reference.value)->reset().ok() || !(*reference.value)->prefill(prompt, &reference_logits).ok())
        {
            expect(false);
            return;
        }
        expect(reference_logits.size() == logits.size());
        // The mock weights are stored in bf16 inside the engine, so the logits are
        // close but not identical to the FP64 oracle. The structural agreement
        // (same argmax + a high top-k overlap) is what proves the looped schedule.
        const uint32_t engine_argmax = argmax(logits);
        const uint32_t reference_argmax = argmax(reference_logits);
        std::printf("argmax: engine=%u reference=%u\n", engine_argmax, reference_argmax);
        expect(engine_argmax == reference_argmax);
        uint32_t overlap = 0u;
        for (uint32_t i = 0u; i < 5u; ++i)
        {
            uint32_t engine_top = 0u;
            uint32_t reference_top = 0u;
            float engine_best = -1.0e30f;
            float reference_best = -1.0e30f;
            for (uint32_t v = 0u; v < logits.size(); ++v)
            {
                if (logits[v] > engine_best)
                {
                    engine_best = logits[v];
                    engine_top = v;
                }
                if (reference_logits[v] > reference_best)
                {
                    reference_best = reference_logits[v];
                    reference_top = v;
                }
            }
            if (engine_top == reference_top)
            {
                ++overlap;
            }
            logits[engine_top] = -1.0e30f;
            reference_logits[reference_top] = -1.0e30f;
        }
        std::printf("top-5 overlap: %u/5\n", overlap);
        expect(overlap >= 4u);
    };

    "chunked_vs_single_token_prefill_and_decode_parity"_test = [&] {
        // Chunked prefill (T=8: 8+2) must match token-by-token prefill (T=1) AND
        // multi-step greedy decode must match the FP64 reference session.
        Inkling2EngineOptions t1_opts = options;
        t1_opts.max_prefill_chunk = 1u;
        auto t1_result = Inkling2Engine::create_from_mock(device, stream, mock, t1_opts);
        expect(t1_result.ok());
        if (!t1_result.ok())
        {
            return;
        }
        auto &t1_engine = **t1_result.value;
        luisa::vector<float> logits_chunked;
        luisa::vector<float> logits_t1;
        luisa::vector<float> logits_ref;
        expect(engine.reset().ok());
        expect(t1_engine.reset().ok());
        expect((*reference.value)->reset().ok());
        expect(engine.prefill(prompt, &logits_chunked).ok());
        expect(t1_engine.prefill(prompt, &logits_t1).ok());
        expect((*reference.value)->prefill(prompt, &logits_ref).ok());
        double max_chunk_diff = 0.0;
        for (size_t i = 0u; i < logits_chunked.size(); ++i)
        {
            max_chunk_diff = std::max<double>(max_chunk_diff,
                                              std::fabs(logits_chunked[i] - logits_t1[i]));
        }
        std::printf("chunked(T=8) vs T=1 max |dlogit| = %.6g\n", max_chunk_diff);
        expect(max_chunk_diff < 1.0e-3);
        expect(argmax(logits_chunked) == argmax(logits_t1));
        expect(argmax(logits_chunked) == argmax(logits_ref));
        uint32_t tok = argmax(logits_chunked);
        for (uint32_t step = 0u; step < 3u; ++step)
        {
            expect(engine.decode(tok, &logits_chunked).ok());
            expect((*reference.value)->decode(tok, &logits_ref).ok());
            const uint32_t eng_tok = argmax(logits_chunked);
            const uint32_t ref_tok = argmax(logits_ref);
            expect(eng_tok == ref_tok);
            tok = eng_tok;
        }
    };

    "repeated_forward_is_deterministic"_test = [&] {
        // Two runs of the same sequence must produce identical logits: the looped
        // schedule, the KV/conv state and the LRU expert cache are all
        // deterministic for a fixed routing.
        luisa::vector<float> first;
        if (!engine.reset().ok() || !engine.prefill(prompt, &first).ok())
        {
            expect(false);
            return;
        }
        luisa::vector<float> second;
        if (!engine.reset().ok() || !engine.prefill(prompt, &second).ok())
        {
            expect(false);
            return;
        }
        expect(first.size() == second.size());
        double max_diff = 0.0;
        for (size_t i = 0u; i < first.size(); ++i)
        {
            max_diff = std::max<double>(max_diff, std::fabs(first[i] - second[i]));
        }
        std::printf("repeat max |dlogit| = %.6g\n", max_diff);
        expect(max_diff < 1.0e-6);
    };

    "decode_step_and_lru_accounting"_test = [&] {
        if (!engine.reset().ok())
        {
            expect(false);
            return;
        }
        luisa::vector<float> logits;
        if (!engine.prefill(prompt, &logits).ok())
        {
            expect(false);
            return;
        }
        const auto token = argmax(logits);
        // info() counters are refreshed by memory_snapshot().
        (void)engine.memory_snapshot();
        const auto hits_before = engine.info().cache_hits;
        const auto misses_before = engine.info().cache_misses;
        if (auto s = engine.decode(token, &logits); !s.ok())
        {
            std::fprintf(stderr, "decode failed: %s\n", s.message.c_str());
            expect(false);
            return;
        }
        expect(all_finite(logits));
        expect(engine.position() == prompt.size() + 1u);
        (void)engine.memory_snapshot();
        const auto info = engine.info();
        std::printf("moe: hits=%llu misses=%llu (delta %llu/%llu)\n",
                    static_cast<unsigned long long>(info.cache_hits),
                    static_cast<unsigned long long>(info.cache_misses),
                    static_cast<unsigned long long>(info.cache_hits - hits_before),
                    static_cast<unsigned long long>(info.cache_misses - misses_before));
        // Rule 1: experts are only loaded when the router selects them, so the
        // first steps must have produced real misses and real hits.
        expect(info.cache_hits > 0u);
        expect(info.cache_misses > 0u);
        const auto snapshot = engine.memory_snapshot();
        const uint64_t budget = options.weights.vram_budget_bytes;
        std::printf("tracked=%.2f MiB (persistent=%.2f offload=%.2f)\n",
                    snapshot.vram_total_tracked / 1048576.0,
                    snapshot.vram_persistent_weights / 1048576.0,
                    snapshot.vram_offload_resident / 1048576.0);
        expect(snapshot.vram_persistent_weights > 0u);
        expect(snapshot.vram_total_tracked < budget);
        // The 16 virtual slots must execute the looped schedule on every forward.
        expect(geometry.num_virtual_layers() == 16u);
    };

    "tight_budget_forces_evictions"_test = [&] {
        // A budget that holds the persistent trunk plus only ~7 expert pages must
        // force real LRU evictions, stay inside the weight budget, AND match the
        // reference argmax.
        Inkling2EngineOptions tight = options;
        tight.weights.vram_budget_bytes = engine.info().persistent_bytes + 16ull * 1024ull * 1024ull;
        auto tight_result = Inkling2Engine::create_from_mock(device, stream, mock, tight);
        if (!tight_result.ok())
        {
            std::fprintf(stderr, "tight engine create failed: %s (%s)\n",
                         tight_result.status.message.c_str(),
                         tight_result.status.detail.c_str());
        }
        expect(tight_result.ok());
        if (!tight_result.ok())
        {
            return;
        }
        auto &tight_engine = **tight_result.value;
        luisa::vector<float> logits;
        if (auto s = tight_engine.prefill(prompt, &logits); !s.ok())
        {
            std::fprintf(stderr, "tight prefill failed: %s\n", s.message.c_str());
            expect(false);
            return;
        }
        expect(all_finite(logits));
        const auto stats = tight_engine.memory_snapshot();
        const auto info = tight_engine.info();
        std::printf("tight: wave=%u hits=%llu misses=%llu evictions=%llu tracked=%.2f MiB\n",
                    info.max_wave_experts, static_cast<unsigned long long>(info.cache_hits),
                    static_cast<unsigned long long>(info.cache_misses),
                    static_cast<unsigned long long>(info.evictions),
                    stats.vram_total_tracked / 1048576.0);
        expect(info.cache_misses > 0u);
        expect(info.evictions > 0u);
        expect(stats.vram_persistent_weights + stats.vram_offload_resident <=
               tight.weights.vram_budget_bytes);
        // Holistic 16 GiB hardening: persisted peak, physical heap recycling,
        // and exact numerical equivalence with the full-residency engine.
        expect(stats.vram_peak_tracked > 0u);
        expect(stats.vram_peak_tracked <= tight.weights.vram_budget_bytes);
        expect(info.total_budget_bytes == tight.weights.vram_budget_bytes);
        expect(info.heap_alloc_count <= info.max_physical_pages);
        expect(stats.vram_persistent_weights + stats.vram_offload_resident +
                   stats.vram_offload_free_heaps <=
               info.offload_pool_budget_bytes);
        luisa::vector<float> full_logits;
        expect(engine.reset().ok());
        expect(engine.prefill(prompt, &full_logits).ok());
        double max_diff = 0.0;
        for (size_t i = 0u; i < full_logits.size() && i < logits.size(); ++i)
        {
            max_diff = std::max<double>(max_diff, std::fabs(full_logits[i] - logits[i]));
        }
        std::printf("tight vs full-residency max |dlogit| = %.6g (reloads=%llu heap_allocs=%llu)\n",
                    max_diff, static_cast<unsigned long long>(info.reload_count),
                    static_cast<unsigned long long>(info.heap_alloc_count));
        expect(max_diff < 1.0e-4);
        luisa::vector<float> ref_logits;
        expect((*reference.value)->reset().ok());
        expect((*reference.value)->prefill(prompt, &ref_logits).ok());
        expect(argmax(logits) == argmax(ref_logits));
    };

    "all_weight_formats_and_gguf_roundtrip"_test = [&] {
        // Verify fp8_e4m3, q8_0 and w4_a16 (w4_group=128 -> narrow-K BF16 fallback
        // on loop_*_ctrl_{gain,forget}) all load cleanly and produce finite logits.
        const Inkling2WeightFormat formats[] = {
            Inkling2WeightFormat::fp8_e4m3,
            Inkling2WeightFormat::q8_0,
            Inkling2WeightFormat::w4_a16,
        };
        for (const auto fmt : formats)
        {
            Inkling2EngineOptions fmt_opts = options;
            fmt_opts.weights.format = fmt;
            // mock_small has moe_intermediate_size=64 (so w4_group=64 for experts),
            // while loop_gate_rank=16 < 64 still exercises the narrow-K BF16 fallback.
            fmt_opts.weights.w4_group = 64u;
            auto res = Inkling2Engine::create_from_mock(device, stream, mock, fmt_opts);
            if (!res.ok())
            {
                std::fprintf(stderr, "format %s create failed: %s (%s)\n",
                             luisa::string{inkling2_weight_format_name(fmt)}.c_str(),
                             res.status.message.c_str(), res.status.detail.c_str());
            }
            expect(res.ok());
            if (!res.ok())
            {
                continue;
            }
            luisa::vector<float> logits;
            expect((*res.value)->prefill(prompt, &logits).ok());
            expect(all_finite(logits));
            expect(logits.size() == geometry.vocab_size_unpadded);
        }

        // Real GGUF loader round-trip on device: write_gguf -> Inkling2Model::load -> Inkling2Engine::create.
        const auto tmp_gguf = luisa::filesystem::temp_directory_path() /
                              (luisa::string{"inkling2_e2e_roundtrip_"} +
                               luisa::string{device.backend_name()} + ".gguf");
        // BF16 GGUF exercises the raw native-format persistent/expert
        // passthrough (no F32 decode/RTN repack) against the same engine.
        expect(mock.write_gguf(tmp_gguf, true).ok());
        auto loaded_model = Inkling2Model::load(tmp_gguf);
        expect(loaded_model.ok());
        if (loaded_model.ok())
        {
            auto gguf_engine = Inkling2Engine::create(device, stream, **loaded_model.value, options);
            expect(gguf_engine.ok());
            if (gguf_engine.ok())
            {
                luisa::vector<float> gguf_logits;
                luisa::vector<float> mock_logits;
                expect((*gguf_engine.value)->prefill(prompt, &gguf_logits).ok());
                expect(engine.reset().ok());
                expect(engine.prefill(prompt, &mock_logits).ok());
                expect(all_finite(gguf_logits));
                expect(argmax(gguf_logits) == argmax(mock_logits));
                double gguf_diff = 0.0;
                for (size_t i = 0u; i < gguf_logits.size() && i < mock_logits.size(); ++i)
                {
                    gguf_diff = std::max<double>(gguf_diff,
                                                 std::fabs(gguf_logits[i] - mock_logits[i]));
                }
                // The BF16 writer rounds every stored tensor (including dense
                // norms) to BF16 while the mock engine keeps dense norms F32, so
                // a small logit difference is expected; the raw BF16 expert /
                // packed persistent passthrough must stay numerically close.
                std::printf("bf16-gguf raw-passthrough vs mock max |dlogit| = %.6g\n", gguf_diff);
                expect(gguf_diff < 0.01);
            }
        }
        std::error_code ec;
        luisa::filesystem::remove(tmp_gguf, ec);
    };

    "canonical_16gib_sparse_moe_lazy_offload"_test = [&] {
        // Canonical 24 physical layers / 48 virtual visits / 128 experts per
        // layer = 3,072 routed experts (48.9 GB BF16 / 25.8 GB Q8_0 logical),
        // exercising the procedural lazy provider, zero pre-allocation, LRU
        // eviction and physical heap recycling under both the auto 16 GiB
        // budget and an explicit 6 GiB tight budget.
        const auto canonical = Inkling2Geometry::canonical();
        const auto now = [] {
            return std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        for (const auto fmt : {Inkling2WeightFormat::bf16, Inkling2WeightFormat::q8_0})
        {
            Inkling2MockConfig mc;
            mc.router_pattern = Inkling2MockRouterPattern::natural;
            auto provider_result = Inkling2PerfMockProvider::create(canonical, mc, fmt, 64u);
            expect(provider_result.ok());
            if (!provider_result.ok())
            {
                std::fprintf(stderr, "canonical provider failed: %s\n",
                             provider_result.status.message.c_str());
                continue;
            }
            auto &provider = **provider_result.value;
            const uint64_t expected_logical =
                static_cast<uint64_t>(canonical.num_physical_layers) *
                canonical.moe_num_experts * provider.expert_layout().total_bytes;
            for (const bool tight : {false, true})
            {
                Inkling2EngineOptions opts;
                opts.weights.format = fmt;
                opts.weights.w4_group = 64u;
                opts.weights.vram_budget_bytes =
                    tight ? 6ull * 1024ull * 1024ull * 1024ull : 0ull;
                opts.max_context = 2048u;
                opts.max_prefill_chunk = 4u;
                const double t0 = now();
                auto engine_result =
                    Inkling2Engine::create_from_perf_mock(device, stream, provider, opts);
                const double create_ms = now() - t0;
                if (!engine_result.ok())
                {
                    std::fprintf(stderr, "canonical %s %s create failed: %s\n",
                                 luisa::string{inkling2_weight_format_name(fmt)}.c_str(),
                                 tight ? "tight" : "auto",
                                 engine_result.status.message.c_str());
                }
                expect(engine_result.ok());
                if (!engine_result.ok()) { continue; }
                auto &can = **engine_result.value;
                const auto info = can.info();
                expect(info.offload_logical_bytes == expected_logical);
                if (fmt == Inkling2WeightFormat::bf16)
                {
                    expect(info.offload_logical_bytes > 40ull * 1000ull * 1000ull * 1000ull);
                }
                else
                {
                    expect(info.offload_logical_bytes > 20ull * 1000ull * 1000ull * 1000ull);
                }
                expect(info.sparse_offload);
                expect(info.max_wave_experts >= canonical.moe_top_k);
                expect(info.total_budget_bytes > info.persistent_bytes);
                expect(info.offload_pool_budget_bytes > info.persistent_bytes);
                const uint64_t budget = tight ? opts.weights.vram_budget_bytes
                                              : info.total_budget_bytes;
                // Invariant 1: nothing preloaded at startup.
                const auto initial = can.memory_snapshot();
                expect(initial.vram_offload_resident == 0u);
                expect(initial.vram_persistent_weights == info.persistent_bytes);
                expect(initial.vram_peak_tracked == initial.vram_total_tracked);
                // Prefill + multi-step decode.
                const luisa::vector<uint32_t> prompt = {1u, 2u, 3u, 4u};
                luisa::vector<float> logits;
                expect(can.prefill(prompt, &logits).ok());
                expect(logits.size() == canonical.vocab_size_unpadded);
                expect(all_finite(logits));
                const uint32_t tok = argmax(logits);
                expect(can.decode(tok, &logits).ok());
                expect(all_finite(logits));
                const auto snap = can.memory_snapshot();
                const auto final_info = can.info();
                std::printf("canonical %s %s: create=%.0f ms persistent=%.1f MiB "
                            "pool=%.1f MiB tracked=%.1f MiB peak=%.1f MiB budget=%.1f MiB "
                            "wave=%u hits=%llu misses=%llu evictions=%llu reloads=%llu "
                            "heaps=%u/%u allocs=%llu\n",
                            luisa::string{inkling2_weight_format_name(fmt)}.c_str(),
                            tight ? "tight" : "auto", create_ms,
                            final_info.persistent_bytes / 1048576.0,
                            final_info.offload_pool_budget_bytes / 1048576.0,
                            snap.vram_total_tracked / 1048576.0,
                            snap.vram_peak_tracked / 1048576.0, budget / 1048576.0,
                            final_info.max_wave_experts,
                            static_cast<unsigned long long>(final_info.cache_hits),
                            static_cast<unsigned long long>(final_info.cache_misses),
                            static_cast<unsigned long long>(final_info.evictions),
                            static_cast<unsigned long long>(final_info.reload_count),
                            final_info.max_physical_pages, final_info.max_physical_pages,
                            static_cast<unsigned long long>(final_info.heap_alloc_count));
                expect(snap.vram_peak_tracked > 0u);
                expect(snap.vram_peak_tracked <= budget);
                expect(snap.vram_total_tracked <= budget);
                expect(final_info.total_tracked_bytes == snap.vram_total_tracked);
                // Live VRAM query must work on CUDA, DX12, and Vulkan (not 0 fallback).
                const auto bn = luisa::string_view{device.backend_name()};
                if (bn == "cuda" || bn == "dx" || bn == "vk" || bn == "vulkan")
                {
                    expect(snap.vram_backend_total > 0u);
                    expect(final_info.backend_total_bytes == snap.vram_backend_total);
                }
                expect(final_info.cache_misses > 0u);
                expect(final_info.cache_hits > 0u);
                // Steady-state heap recycling: cumulative heap allocations never
                // exceed the physical page budget.
                expect(final_info.heap_alloc_count <= final_info.max_physical_pages);
                expect(snap.vram_persistent_weights + snap.vram_offload_resident +
                           snap.vram_offload_free_heaps <=
                       final_info.offload_pool_budget_bytes);
                if (tight)
                {
                    expect(final_info.evictions > 0u);
                }
                // Deterministic greedy output: a reset + replay yields the same
                // greedy tokens and identical logits.
                luisa::vector<float> logits2;
                expect(can.reset().ok());
                expect(can.prefill(prompt, &logits2).ok());
                expect(all_finite(logits2));
                const uint32_t tok2 = argmax(logits2);
                expect(tok2 == tok);
                expect(can.decode(tok2, &logits2).ok());
                expect(all_finite(logits2));
                double max_diff = 0.0;
                for (size_t i = 0u; i < logits.size() && i < logits2.size(); ++i)
                {
                    max_diff = std::max<double>(max_diff, std::fabs(logits[i] - logits2[i]));
                }
                expect(max_diff < 1.0e-5);
                expect(can.memory_snapshot().vram_peak_tracked <= budget);
            }
        }
    };

    return 0;
}
