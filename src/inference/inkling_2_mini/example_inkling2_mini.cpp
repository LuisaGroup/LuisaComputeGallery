// Inkling-2-Mini example front-end.
//
//   example_inkling2_mini --help | -h
//   example_inkling2_mini --list-modes
//   example_inkling2_mini --mock        [--backend dx|vk|cuda] [options]
//   example_inkling2_mini --mock-stress [--backend ...] [options]
//   example_inkling2_mini --mock-perf   [--backend ...] [options]
//   example_inkling2_mini --model <checkpoint.gguf> [--backend ...] [options]
//
// --list-modes / --help are offline: they need neither a GPU nor a checkpoint.
//
// Never throws, no RTTI; every failure is a recoverable Status printed to stderr
// with a nonzero exit code.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <luisa/core/clock.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/sampling.h"
#include "inference/inkling_2_mini/inkling2_benchmark.h"
#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_dspark_engine.h"
#include "inference/inkling_2_mini/inkling2_dspark_model.h"
#include "inference/inkling_2_mini/inkling2_dspark_reference.h"
#include "inference/inkling_2_mini/inkling2_dspark_tokenizer.h"
#include "inference/inkling_2_mini/inkling2_engine.h"
#include "inference/inkling_2_mini/inkling2_mock.h"
#include "inference/inkling_2_mini/inkling2_model.h"
#include "inference/inkling_2_mini/inkling2_tokenizer.h"

using namespace luisa;
using namespace luisa::inkling2;

namespace
{

// Milliseconds of a steady clock (the luisa Clock reports microseconds through
// tic/toc only, so the CLI keeps its own monotonic helper).
[[nodiscard]] double clock_now_ms() noexcept
{
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

struct Cli
{
    bool help{false};
    bool list_modes{false};
    bool mock{false};
    bool mock_stress{false};
    bool mock_perf{false};
    luisa::string model_path{};
    luisa::string drafter_path{};
    uint32_t draft_n{4u};
    luisa::string backend{};
    Inkling2KernelMode kernel_mode{Inkling2KernelMode::dsl};
    Inkling2WeightFormat format{Inkling2WeightFormat::bf16};
    bool format_explicit{false};
    uint32_t w4_group{128u};
    uint64_t vram_budget_mib{0u};
    bool no_offload{false};
    float preallocate_ratio{0.0f};
    float lru_weight{1.0f};
    float importance_weight{0.0f};
    uint32_t max_context{0u};
    uint32_t max_prefill_chunk{64u};
    Inkling2MockRouterPattern router_pattern{Inkling2MockRouterPattern::natural};
    luisa::string prompt{"Hello Inkling!"};
    uint32_t prompt_tokens{128u};
    uint32_t max_tokens{16u};
    uint32_t runs{1u};
    Inkling2ReasoningEffort effort{Inkling2ReasoningEffort::high};
    luisa::inference::QwenSampleOptions sample{};
    Inkling2BenchTimingMode bench_mode{Inkling2BenchTimingMode::async_phase};
    luisa::string bench_out{};
};

void print_usage(const char *argv0)
{
    std::printf(
        "usage:\n"
        "  %s --list-modes\n"
        "  %s --mock [--mock-stress] [inference options]\n"
        "  %s --mock-perf [--mock-router-pattern <natural|hot|zipf|cold>] [inference options]\n"
        "  %s --model <checkpoint.gguf> [inference options]\n"
        "\n"
        "modes:\n"
        "  --help, -h                 this help (offline)\n"
        "  --list-modes               offline vocabulary dump (no GPU needed)\n"
        "  --mock                     deterministic mock_small checkpoint\n"
        "  --mock-stress              mock_offload_stress checkpoint (tight-VRAM LRU waves)\n"
        "  --mock-perf                canonical 24L/48-visit geometry, procedurally generated\n"
        "                             weights (no checkpoint download; performance only)\n"
        "  --model <path.gguf>        real inkling2_loop GGUF checkpoint\n"
        "  --drafter <path.gguf>      real DSpark drafter checkpoint (dflash arch;\n"
        "                             data/inkling-2-mini BF16 / Q8_0 files). Runs\n"
        "                             standalone, or coupled speculative decode when\n"
        "                             combined with --model or --mock-perf\n"
        "  --draft-n <N>              drafter block positions incl. anchor (2..8, default 4)\n"
        "\n"
        "engine options:\n"
        "  --backend <dx|vk|cuda>     default: first available of cuda, dx, vk\n"
        "  --kernel-mode <m>          dsl (default) | cuda_nvrtc (not implemented: fails closed)\n"
        "  --weight-format <f>        bf16 | fp8_e4m3 | q8_0 | w4_a16 (default: w4_a16 --mock-perf, bf16 otherwise)\n"
        "  --w4-group <32|64|128>     default 128 (narrow-K persistent tensors fall back to bf16)\n"
        "  --vram-budget <MiB>        0 = auto (live free VRAM minus KV/activation/\n"
        "                             drafter reserve and >=1.5 GiB safety headroom)\n"
        "  --no-offload               every routed expert persistent (fail-closed OOM)\n"
        "  --preallocate-ratio <f>    0.0 (default: strictly on demand) .. 1.0\n"
        "  --lru-weight <f>           default 1.0 (pure LRU)\n"
        "  --importance-weight <f>    default 0.0\n"
        "  --max-context <N>          default 128 (mock) / 2048 (mock-perf, model)\n"
        "  --max-prefill-chunk <N>    default 64 (chunked T>1 prefill path, verified)\n"
        "\n"
        "generation options:\n"
        "  --prompt <text>            default \"Hello Inkling!\"\n"
        "  --prompt-tokens <N>        synthetic prompt length for --mock-perf (default 128)\n"
        "  --max-tokens <N>           default 16\n"
        "  --runs <N>                 consecutive prefill+decode runs on one engine\n"
        "                             instance, resetting KV/conv between runs (>=1, default 1)\n"
        "  --reasoning-effort <e>     none|minimal|low|medium|high(default)|xhigh|max\n"
        "  --temperature <f>          default 0.0 (greedy)\n"
        "  --top-k <N>                default 20\n"
        "  --top-p <f>                default 0.95\n"
        "  --min-p <f>                default 0.0\n"
        "  --seed <u64>               default 42\n"
        "  --bench-mode <m>           async_phase (default) | sync_per_kernel\n"
        "  --bench-out <dir>          export steps/bottlenecks/memory/summary (benchmark build)\n",
        argv0, argv0, argv0, argv0);
}

void print_modes()
{
    std::printf("backends: dx, vk, cuda\n");
    std::printf("kernel modes: dsl, cuda_nvrtc\n");
    std::printf("weight formats: bf16, fp8_e4m3, q8_0, w4_a16\n");
    std::printf("w4 groups: 32, 64, 128\n");
    std::printf("mock presets: mock_small (--mock), mock_offload_stress (--mock-stress), mock_full (--mock-perf)\n");
    std::printf("mock router patterns: natural, hot, zipf, cold\n");
    std::printf("reasoning efforts: none, minimal, low, medium, high, xhigh, max\n");
    std::printf("bench modes: async_phase, sync_per_kernel\n");
    std::printf("INKLING2_ENABLE_BENCHMARK: %d\n", INKLING2_ENABLE_BENCHMARK);
    std::printf("loop schedule: prelude [0,6) | core passes 0..2 over [6,18) | epilogue [18,24) -> 48 visits\n");
}

[[nodiscard]] bool parse_u32(const char *text, uint32_t &out)
{
    if (text == nullptr || *text == '\0')
    {
        return false;
    }
    char *end = nullptr;
    const auto value = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0')
    {
        return false;
    }
    out = static_cast<uint32_t>(value);
    return true;
}

[[nodiscard]] bool parse_u64(const char *text, uint64_t &out)
{
    if (text == nullptr || *text == '\0')
    {
        return false;
    }
    char *end = nullptr;
    const auto value = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0')
    {
        return false;
    }
    out = static_cast<uint64_t>(value);
    return true;
}

[[nodiscard]] bool parse_f32(const char *text, float &out)
{
    if (text == nullptr || *text == '\0')
    {
        return false;
    }
    char *end = nullptr;
    const auto value = std::strtof(text, &end);
    if (end == text || *end != '\0')
    {
        return false;
    }
    out = value;
    return true;
}

[[nodiscard]] bool parse_cli(int argc, char **argv, Cli &cli)
{
    auto next = [&](int &i) -> const char * {
        return i + 1 < argc ? argv[++i] : nullptr;
    };
    for (int i = 1; i < argc; ++i)
    {
        const luisa::string_view arg{argv[i]};
        if (arg == "--help" || arg == "-h")
        {
            cli.help = true;
        }
        else if (arg == "--list-modes")
        {
            cli.list_modes = true;
        }
        else if (arg == "--mock")
        {
            cli.mock = true;
        }
        else if (arg == "--mock-stress")
        {
            cli.mock = true;
            cli.mock_stress = true;
        }
        else if (arg == "--mock-perf")
        {
            cli.mock_perf = true;
        }
        else if (arg == "--model")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            cli.model_path = value;
        }
        else if (arg == "--drafter")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            cli.drafter_path = value;
        }
        else if (arg == "--draft-n")
        {
            if (!parse_u32(next(i), cli.draft_n)) { return false; }
        }
        else if (arg == "--backend")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            cli.backend = value;
        }
        else if (arg == "--kernel-mode")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            auto parsed = parse_inkling2_kernel_mode(value);
            if (!parsed.ok()) { std::fprintf(stderr, "%s\n", parsed.status.message.c_str()); return false; }
            cli.kernel_mode = *parsed.value;
        }
        else if (arg == "--weight-format")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            auto parsed = parse_inkling2_weight_format(value);
            if (!parsed.ok()) { std::fprintf(stderr, "%s\n", parsed.status.message.c_str()); return false; }
            cli.format = *parsed.value;
            cli.format_explicit = true;
        }
        else if (arg == "--w4-group")
        {
            if (!parse_u32(next(i), cli.w4_group)) { return false; }
        }
        else if (arg == "--vram-budget")
        {
            if (!parse_u64(next(i), cli.vram_budget_mib)) { return false; }
        }
        else if (arg == "--no-offload")
        {
            cli.no_offload = true;
        }
        else if (arg == "--preallocate-ratio")
        {
            if (!parse_f32(next(i), cli.preallocate_ratio)) { return false; }
        }
        else if (arg == "--lru-weight")
        {
            if (!parse_f32(next(i), cli.lru_weight)) { return false; }
        }
        else if (arg == "--importance-weight")
        {
            if (!parse_f32(next(i), cli.importance_weight)) { return false; }
        }
        else if (arg == "--max-context")
        {
            if (!parse_u32(next(i), cli.max_context)) { return false; }
        }
        else if (arg == "--max-prefill-chunk")
        {
            if (!parse_u32(next(i), cli.max_prefill_chunk)) { return false; }
        }
        else if (arg == "--mock-router-pattern")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            auto parsed = parse_inkling2_mock_router_pattern(value);
            if (!parsed.ok()) { std::fprintf(stderr, "%s\n", parsed.status.message.c_str()); return false; }
            cli.router_pattern = *parsed.value;
        }
        else if (arg == "--prompt")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            cli.prompt = value;
        }
        else if (arg == "--prompt-tokens")
        {
            if (!parse_u32(next(i), cli.prompt_tokens)) { return false; }
        }
        else if (arg == "--max-tokens")
        {
            if (!parse_u32(next(i), cli.max_tokens)) { return false; }
        }
        else if (arg == "--runs")
        {
            if (!parse_u32(next(i), cli.runs) || cli.runs < 1u)
            {
                std::fprintf(stderr, "--runs must be a whole number >= 1\n");
                return false;
            }
        }
        else if (arg == "--reasoning-effort")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            auto parsed = parse_inkling2_reasoning_effort(value);
            if (!parsed.ok()) { std::fprintf(stderr, "%s\n", parsed.status.message.c_str()); return false; }
            cli.effort = *parsed.value;
        }
        else if (arg == "--temperature")
        {
            if (!parse_f32(next(i), cli.sample.temperature)) { return false; }
        }
        else if (arg == "--top-k")
        {
            if (!parse_u32(next(i), cli.sample.top_k)) { return false; }
        }
        else if (arg == "--top-p")
        {
            if (!parse_f32(next(i), cli.sample.top_p)) { return false; }
        }
        else if (arg == "--min-p")
        {
            if (!parse_f32(next(i), cli.sample.min_p)) { return false; }
        }
        else if (arg == "--seed")
        {
            if (!parse_u64(next(i), cli.sample.seed)) { return false; }
        }
        else if (arg == "--bench-mode")
        {
            const char *value = next(i);
            if (value == nullptr || !parse_inkling2_bench_timing_mode(value, cli.bench_mode))
            {
                std::fprintf(stderr, "unknown --bench-mode (async_phase|sync_per_kernel)\n");
                return false;
            }
        }
        else if (arg == "--bench-out")
        {
            const char *value = next(i);
            if (value == nullptr) { return false; }
            cli.bench_out = value;
        }
        else
        {
            std::fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return false;
        }
    }
    return true;
}

int report(const Status &status, const char *what);
[[nodiscard]] luisa::string escape_text(luisa::string_view text);

// ---------------------------------------------------------------------------
// Standalone DSpark drafter inference (real BF16 / Q8_0 checkpoints).
//
// The drafter borrows the target's embedding/LM head and hidden-state taps,
// which are NOT part of the drafter files. This mode substitutes deterministic
// synthetic tables/features (reported below) and runs the FULL device pipeline:
// inject -> block forward -> Markov chain, then continues greedily from the
// anchor-slot base logits. With a real target engine the same DsparkEngine
// consumes its actual tables/features unchanged.
[[nodiscard]] int run_drafter(Cli &cli, int argc, char **argv)
{
    compute::Context context{argc > 0 ? argv[0] : "example_inkling2_mini"};
    luisa::string backend = cli.backend;
    compute::Device device = [&]() -> compute::Device {
        if (!backend.empty()) { return context.create_device(backend.c_str()); }
        for (const auto candidate : {"cuda", "dx", "vk"})
        {
            for (const auto &available : context.installed_backends())
            {
                if (available == candidate)
                {
                    backend = candidate;
                    return context.create_device(candidate);
                }
            }
        }
        return context.create_device("cuda");
    }();
    auto stream = device.create_stream();
    std::printf("backend: %s\n", luisa::string{device.backend_name()}.c_str());
    auto loaded = DsparkModel::load(cli.drafter_path);
    if (!loaded.ok()) { return report(loaded.status, "DsparkModel::load"); }
    auto &model = **loaded.value;
    const auto &g = model.geometry();
    std::printf("%s\n", model.summary().c_str());
    if (cli.draft_n < 2u || cli.draft_n > g.block_size)
    {
        std::fprintf(stderr, "--draft-n must be in [2, %u]\n", g.block_size);
        return 2;
    }
    if (cli.format_explicit && cli.format != Inkling2WeightFormat::bf16 &&
        cli.format != Inkling2WeightFormat::q8_0)
    {
        std::fprintf(stderr, "the drafter stores projections as bf16 or q8_0 only\n");
        return 2;
    }
    // Borrowed tables: deterministic synthetic stand-ins (see header note), in
    // packed BF16 form (half the device footprint of the FP32 parity API).
    struct OwnedPackedTable
    {
        compute::Buffer<uint32_t> words{};
        DsparkPackedTable view{};
    };
    const auto make_synthetic_packed = [&](uint64_t seed, OwnedPackedTable &out) -> Status {
        const uint32_t rows = g.vocab_padded;
        const uint32_t cols = g.hidden;
        const uint32_t tile_rows = rows < 256u ? rows : 256u;
        luisa::vector<uint32_t> tile;
        if (auto s = dspark_synthetic_packed_bf16_table(tile_rows, cols, seed, tile); !s.ok())
        {
            return s;
        }
        const uint64_t words_per_row = static_cast<uint64_t>(cols) / 2u;
        luisa::vector<uint32_t> words(static_cast<size_t>(rows) * words_per_row);
        for (uint32_t row0 = 0u; row0 < rows; row0 += tile_rows)
        {
            const uint32_t count = std::min(tile_rows, rows - row0);
            std::memcpy(words.data() + static_cast<size_t>(row0) * words_per_row, tile.data(),
                        static_cast<size_t>(count) * words_per_row * sizeof(uint32_t));
            if (row0 != 0u && words_per_row != 0u)
            {
                const uint64_t key = seed ^ (static_cast<uint64_t>(row0) * 0x9E3779B97F4A7C15ull);
                words[static_cast<size_t>(row0) * words_per_row] ^=
                    static_cast<uint32_t>(key) & 0x80008000u;
            }
        }
        out.words = device.create_buffer<uint32_t>(words.size());
        stream << out.words.view().copy_from(
            luisa::span<const uint32_t>{words.data(), words.size()});
        stream << compute::synchronize();
        out.view.words = out.words.view();
        out.view.scales = compute::BufferView<float>{};
        out.view.storage = Inkling2WeightFormat::bf16;
        out.view.group = 0u;
        out.view.rows = rows;
        out.view.cols = cols;
        return Status::success();
    };
    OwnedPackedTable embd_table;
    OwnedPackedTable head_table;
    if (auto s = make_synthetic_packed(0x1A2B3C4D5E6F7788ull, embd_table); !s.ok())
    {
        return report(s, "synthetic embedding");
    }
    if (auto s = make_synthetic_packed(0x7788665544332211ull, head_table); !s.ok())
    {
        return report(s, "synthetic LM head");
    }
    DsparkPackedBorrowedTables tables;
    tables.token_embd = embd_table.view;
    tables.output = head_table.view;
    DsparkEngineOptions options;
    options.format = cli.format_explicit ? cli.format : Inkling2WeightFormat::bf16;
    options.max_context = cli.max_context != 0u ? cli.max_context : 2048u;
    const double create_begin = clock_now_ms();
    auto engine_result = DsparkEngine::create_with_packed_tables(device, stream, model, tables,
                                                                 options);
    if (!engine_result.ok()) { return report(engine_result.status, "DsparkEngine::create"); }
    auto &engine = **engine_result.value;
    const double create_ms = clock_now_ms() - create_begin;
    const auto &info = engine.info();
    std::printf("drafter engine: create=%.1f ms weights=%s (%.2f MiB) tables=borrowed-packed "
                "(0 MiB extra) kv=%.2f MiB act=%.2f MiB mixed=%s requantized=%s\n",
                create_ms, luisa::string{inkling2_weight_format_name(info.weight_format)}.c_str(),
                info.weight_bytes / 1048576.0, info.kv_bytes / 1048576.0,
                info.activation_bytes / 1048576.0, info.mixed_precision ? "yes" : "no",
                info.requantized ? "yes" : "no (bit-exact storage)");
    std::printf("note: borrowed embedding/LM head and target taps are deterministic "
                "synthetic stand-ins (the target model is not in the drafter files)\n");
    // Tokenizer + prompt.
    auto tokenizer_result = DsparkTokenizer::load(model);
    if (!tokenizer_result.ok()) { return report(tokenizer_result.status, "DsparkTokenizer::load"); }
    auto &tokenizer = **tokenizer_result.value;
    auto prompt_ids = tokenizer.chat_prompt_ids(cli.prompt, cli.effort);
    if (!prompt_ids.ok()) { return report(prompt_ids.status, "chat_prompt_ids"); }
    if (prompt_ids.value->empty())
    {
        std::fprintf(stderr, "empty prompt\n");
        return 2;
    }
    std::printf("prompt: \"%s\" (%zu tokens)\n", escape_text(cli.prompt).c_str(),
                prompt_ids.value->size());
    // Inject the prompt context (synthetic taps per token). Computed once
    // before the run loop so host feature generation is not timed in inject.
    luisa::vector<float> prompt_features;
    if (auto s = dspark_synthetic_features(*prompt_ids.value, g.num_taps(), g.hidden,
                                           0x99AABBCCDDEEFF00ull, prompt_features);
        !s.ok())
    {
        return report(s, "synthetic features");
    }
    luisa::vector<float> features;
    luisa::vector<float> logits;
    luisa::vector<uint32_t> drafted;
    luisa::vector<uint32_t> output;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    for (uint32_t run = 0u; run < cli.runs; ++run)
    {
        if (auto s = engine.reset(); !s.ok()) { return report(s, "engine reset"); }
        const double prefill_begin = clock_now_ms();
        if (auto s = engine.inject(prompt_features,
                                   static_cast<uint32_t>(prompt_ids.value->size()));
            !s.ok())
        {
            return report(s, "inject");
        }
        prefill_ms = clock_now_ms() - prefill_begin;
        // Generation: each step drafts a block from the current anchor and commits
        // the anchor-slot base-logit greedy pick (the drafter's bonus token).
        output.clear();
        drafted.clear();
        uint32_t anchor = prompt_ids.value->back();
        const double decode_begin = clock_now_ms();
        uint64_t step = 0u;
        while (output.size() < cli.max_tokens)
        {
            if (auto s = engine.draft_block(anchor, cli.draft_n, drafted, nullptr); !s.ok())
            {
                return report(s, "draft_block");
            }
            if (auto s = engine.anchor_logits(logits); !s.ok()) { return report(s, "anchor_logits"); }
            auto next = luisa::inference::qwen_sample(logits, cli.sample, step++);
            if (!next.ok()) { return report(next.status, "sample"); }
            output.push_back(*next.value);
            if (tokenizer.is_stop_token(*next.value)) { break; }
            // Commit the new token: inject its (synthetic) tap block.
            const uint32_t token = *next.value;
            if (auto s = dspark_synthetic_features(luisa::span<const uint32_t>{&token, 1u},
                                                   g.num_taps(), g.hidden,
                                                   0x99AABBCCDDEEFF00ull, features);
                !s.ok())
            {
                return report(s, "synthetic features");
            }
            if (auto s = engine.inject(features, 1u); !s.ok()) { return report(s, "inject"); }
            anchor = token;
        }
        decode_ms = clock_now_ms() - decode_begin;
        if (cli.runs > 1u)
        {
            const bool warmup = run + 1u < cli.runs;
            const size_t prompt_count = prompt_ids.value->size();
            std::printf("run %u/%u [%s]: inject=%zu tok in %.2f ms (%.1f tok/s) | "
                        "decode=%zu tok in %.2f ms (%.1f tok/s, %u-pos blocks)\n",
                        run + 1u, cli.runs, warmup ? "warmup" : "measured",
                        prompt_count, prefill_ms,
                        prefill_ms > 0.0
                            ? 1000.0 * static_cast<double>(prompt_count) / prefill_ms
                            : 0.0,
                        output.size(), decode_ms,
                        decode_ms > 0.0
                            ? 1000.0 * static_cast<double>(output.size()) / decode_ms
                            : 0.0,
                        cli.draft_n);
        }
    }
    luisa::string ids;
    for (size_t i = 0u; i < output.size(); ++i)
    {
        if (i != 0u) { ids += ","; }
        ids += std::to_string(output[i]).c_str();
    }
    std::printf("TOKENS: %s\n", ids.c_str());
    if (!drafted.empty())
    {
        luisa::string draft_ids;
        for (size_t i = 0u; i < drafted.size(); ++i)
        {
            if (i != 0u) { draft_ids += ","; }
            draft_ids += std::to_string(drafted[i]).c_str();
        }
        std::printf("LAST DRAFT BLOCK: %s\n", draft_ids.c_str());
    }
    auto text = tokenizer.decode(output, true);
    if (text.ok())
    {
        std::printf("TEXT: \"%s\"\n", escape_text(*text.value).c_str());
    }
    else
    {
        std::printf("TEXT: <decode failed: %s>\n", text.status.message.c_str());
    }
    std::printf("inject: %zu tokens in %.1f ms\n", prompt_ids.value->size(), prefill_ms);
    std::printf("decode: %zu tokens in %.1f ms (%.1f tok/s, %u-position blocks)\n",
                output.size(), decode_ms,
                decode_ms > 0.0 ? 1000.0 * static_cast<double>(output.size()) / decode_ms : 0.0,
                cli.draft_n);
    return 0;
}

int report(const Status &status, const char *what)
{
    std::fprintf(stderr, "%s failed [%s]: %s%s%s\n", what,
                 luisa::string{luisa::inference::status_code_name(status.code)}.c_str(),
                 status.message.c_str(),
                 status.detail.empty() ? "" : " (", status.detail.empty() ? "" : status.detail.c_str());
    if (!status.detail.empty())
    {
        std::fprintf(stderr, ")\n");
    }
    return 1;
}

[[nodiscard]] luisa::string escape_text(luisa::string_view text)
{
    luisa::string out;
    for (const char c : text)
    {
        if (c == '\n')
        {
            out += "\\n";
        }
        else if (c == '"')
        {
            out += "\\\"";
        }
        else
        {
            out += c;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Coupled target + DSpark speculative decoding.
//
// Runs an Inkling-2 target (--model <gguf> or --mock-perf canonical geometry)
// with tap capture enabled and a real DSpark drafter whose borrowed embedding
// and LM-head tables are the target weight store's packed persistent views
// (zero duplicate table VRAM). Greedy draft/verify loop.
[[nodiscard]] int run_coupled(Cli &cli, int argc, char **argv)
{
    compute::Context context{argc > 0 ? argv[0] : "example_inkling2_mini"};
    luisa::string backend = cli.backend;
    compute::Device device = [&]() -> compute::Device {
        if (!backend.empty()) { return context.create_device(backend.c_str()); }
        for (const auto candidate : {"cuda", "dx", "vk"})
        {
            for (const auto &available : context.installed_backends())
            {
                if (available == candidate)
                {
                    backend = candidate;
                    return context.create_device(candidate);
                }
            }
        }
        return context.create_device("cuda");
    }();
    auto stream = device.create_stream();
    std::printf("backend: %s\n", luisa::string{device.backend_name()}.c_str());
    const bool is_mock_perf = cli.mock_perf;
    if (!cli.format_explicit)
    {
        cli.format = is_mock_perf ? Inkling2WeightFormat::q8_0 : Inkling2WeightFormat::bf16;
    }
    if (cli.format != Inkling2WeightFormat::bf16 && cli.format != Inkling2WeightFormat::q8_0)
    {
        std::fprintf(stderr, "coupled speculative mode supports --weight-format bf16 or q8_0 only\n");
        return 2;
    }
    // ---- drafter model + tokenizer -----------------------------------------
    auto drafter_loaded = DsparkModel::load(cli.drafter_path);
    if (!drafter_loaded.ok()) { return report(drafter_loaded.status, "DsparkModel::load"); }
    auto &drafter_model = **drafter_loaded.value;
    const auto &dg = drafter_model.geometry();
    std::printf("%s\n", drafter_model.summary().c_str());
    if (cli.draft_n < 2u || cli.draft_n > dg.block_size)
    {
        std::fprintf(stderr, "--draft-n must be in [2, %u]\n", dg.block_size);
        return 2;
    }
    auto tokenizer_result = DsparkTokenizer::load(drafter_model);
    if (!tokenizer_result.ok()) { return report(tokenizer_result.status, "DsparkTokenizer::load"); }
    auto &tokenizer = **tokenizer_result.value;
    // ---- target model / provider -------------------------------------------
    Inkling2Geometry geometry;
    Inkling2Model::Ptr target_model;
    Inkling2PerfMockProvider::Ptr perf_provider;
    Inkling2MockConfig mock_config;
    mock_config.router_pattern = cli.router_pattern;
    if (!cli.model_path.empty())
    {
        auto loaded = Inkling2Model::load(cli.model_path);
        if (!loaded.ok()) { return report(loaded.status, "Inkling2Model::load"); }
        target_model = std::move(*loaded.value);
        geometry = target_model->geometry();
        std::printf("%s\n", target_model->summary().c_str());
    }
    else
    {
        geometry = Inkling2Geometry::canonical();
        auto created = Inkling2PerfMockProvider::create(geometry, mock_config, cli.format,
                                                        cli.w4_group);
        if (!created.ok()) { return report(created.status, "Inkling2PerfMockProvider::create"); }
        perf_provider = std::move(*created.value);
    }
    if (geometry.hidden_size != dg.hidden ||
        geometry.vocab_size_padded < dg.vocab_padded ||
        geometry.vocab_size_unpadded < dg.vocab)
    {
        std::fprintf(stderr,
                     "target/drafter geometry mismatch: target H=%u padded=%u unpadded=%u vs "
                     "drafter H=%u padded=%u vocab=%u\n",
                     geometry.hidden_size, geometry.vocab_size_padded,
                     geometry.vocab_size_unpadded, dg.hidden, dg.vocab_padded, dg.vocab);
        return 2;
    }
    if (cli.max_context == 0u) { cli.max_context = 2048u; }
    if (cli.max_prefill_chunk > cli.max_context) { cli.max_prefill_chunk = cli.max_context; }
    Inkling2EngineOptions options;
    options.weights.format = cli.format;
    options.weights.w4_group = cli.w4_group;
    options.weights.disable_offload = cli.no_offload;
    options.weights.vram_budget_bytes = cli.vram_budget_mib * 1024ull * 1024ull;
    options.weights.preallocate_budget_ratio = cli.preallocate_ratio;
    options.weights.lru_weight = cli.lru_weight;
    options.weights.importance_weight = cli.importance_weight;
    options.kernel_mode = cli.kernel_mode;
    options.bench_mode = cli.bench_mode;
    options.max_context = cli.max_context;
    options.max_prefill_chunk = cli.max_prefill_chunk;
    options.capture_taps = true;
    options.tap_layers = dg.target_layers;
    for (const uint32_t tap : options.tap_layers)
    {
        if (tap > geometry.num_virtual_layers())
        {
            std::fprintf(stderr, "drafter target layer %u exceeds target virtual visits %u\n", tap,
                         geometry.num_virtual_layers());
            return 2;
        }
    }
    options.drafter_reserve_bytes = 1536ull * 1024ull * 1024ull;
    const auto create_begin = clock_now_ms();
    auto engine_result = target_model != nullptr
                             ? Inkling2Engine::create(device, stream, std::move(target_model),
                                                      options)
                             : Inkling2Engine::create_from_perf_mock(device, stream, *perf_provider,
                                                                     options);
    if (!engine_result.ok()) { return report(engine_result.status, "Inkling2Engine::create"); }
    auto &engine = **engine_result.value;
    const double create_ms = clock_now_ms() - create_begin;
    const auto &einfo = engine.info();
    std::printf("engine: startup=%.1f ms (create=%.1f ms) weights=%s max_context=%u chunk=%u "
                "wave_experts=%u persistent=%.2f MiB offload=%s budget=%.2f MiB pool=%.2f MiB "
                "backend_free=%.2f MiB taps=%u\n",
                einfo.startup_ms, create_ms,
                luisa::string{inkling2_weight_format_name(einfo.weight_format)}.c_str(),
                einfo.max_context, einfo.max_prefill_chunk, einfo.max_wave_experts,
                einfo.persistent_bytes / 1048576.0,
                einfo.sparse_offload ? "sparse-lru" : "all-resident",
                einfo.total_budget_bytes / 1048576.0, einfo.offload_pool_budget_bytes / 1048576.0,
                einfo.backend_free_bytes / 1048576.0, engine.tap_count());
    // ---- shared packed borrowed tables -------------------------------------
    const auto *embd_tensor =
        engine.persistent_tensor(Inkling2TensorRole::token_embd, kInkling2GlobalLayer);
    const auto *output_tensor =
        engine.persistent_tensor(Inkling2TensorRole::output, kInkling2GlobalLayer);
    if (embd_tensor == nullptr || output_tensor == nullptr || embd_tensor->is_dense ||
        output_tensor->is_dense)
    {
        std::fprintf(stderr,
                     "the target weight store exposes no packed token_embd/output to borrow\n");
        return 2;
    }
    const auto to_packed = [](const Inkling2PersistentTensor *t) {
        DsparkPackedTable out;
        out.words = t->data;
        out.scales = t->scales;
        out.storage = t->storage;
        out.group = t->scale_group;
        out.rows = t->rows;
        out.cols = t->cols;
        return out;
    };
    DsparkPackedBorrowedTables borrowed;
    borrowed.token_embd = to_packed(embd_tensor);
    borrowed.output = to_packed(output_tensor);
    DsparkEngineOptions drafter_options;
    drafter_options.format = cli.format;
    drafter_options.max_context = engine.max_context();
    drafter_options.preserve_native_format = true;
    auto drafter_engine_result = DsparkEngine::create_with_packed_tables(
        device, stream, drafter_model, borrowed, drafter_options);
    if (!drafter_engine_result.ok())
    {
        return report(drafter_engine_result.status, "DsparkEngine::create_with_packed_tables");
    }
    auto &drafter = **drafter_engine_result.value;
    const auto &dinfo = drafter.info();
    std::printf("drafter engine: weights=%s (%.2f MiB) tables=shared-packed (0 MiB extra) "
                "mixed=%s requantized=%s kv=%.2f MiB act=%.2f MiB\n",
                luisa::string{inkling2_weight_format_name(dinfo.weight_format)}.c_str(),
                dinfo.weight_bytes / 1048576.0, dinfo.mixed_precision ? "yes" : "no",
                dinfo.requantized ? "yes" : "no (bit-exact storage)",
                dinfo.kv_bytes / 1048576.0, dinfo.activation_bytes / 1048576.0);
    // ---- prompt -------------------------------------------------------------
    auto prompt_ids_result = tokenizer.chat_prompt_ids(cli.prompt, cli.effort);
    if (!prompt_ids_result.ok())
    {
        return report(prompt_ids_result.status, "chat_prompt_ids");
    }
    auto prompt_ids = std::move(*prompt_ids_result.value);
    if (prompt_ids.empty())
    {
        std::fprintf(stderr, "empty prompt\n");
        return 2;
    }
    if (prompt_ids.size() + cli.max_tokens > engine.max_context())
    {
        std::fprintf(stderr, "prompt (%zu) + max-tokens (%u) exceeds max-context (%u)\n",
                     prompt_ids.size(), cli.max_tokens, engine.max_context());
        return 2;
    }
    std::printf("prompt: \"%s\" (%zu tokens)\n", escape_text(cli.prompt).c_str(),
                prompt_ids.size());
    luisa::vector<uint32_t> output;
    luisa::vector<uint32_t> drafted;
    luisa::vector<float> tap_one;
    const bool greedy = cli.sample.temperature <= 0.0f;
    const auto feed_last_taps = [&]() -> Status {
        const uint32_t pos = engine.position();
        if (pos == 0u) { return Status::success(); }
        if (auto s = engine.read_taps(pos - 1u, 1u, tap_one); !s.ok()) { return s; }
        return drafter.inject(tap_one, 1u);
    };
    luisa::vector<float> logits;
    uint64_t total_drafted = 0u;
    uint64_t total_accepted = 0u;
    double prefill_ms = 0.0;
    double inject_ms = 0.0;
    double decode_ms = 0.0;
    for (uint32_t run = 0u; run < cli.runs; ++run)
    {
        if (auto s = engine.reset(); !s.ok()) { return report(s, "engine reset"); }
        if (auto s = drafter.reset(); !s.ok()) { return report(s, "drafter reset"); }
        (void)engine.memory_snapshot();
        const auto before = engine.info();
        // ---- target prefill + drafter context inject ------------------------
        const double prefill_begin = clock_now_ms();
        if (auto s = engine.prefill(prompt_ids, &logits); !s.ok()) { return report(s, "prefill"); }
        prefill_ms = clock_now_ms() - prefill_begin;
        luisa::vector<float> features;
        if (auto s = engine.read_taps(0u, static_cast<uint32_t>(prompt_ids.size()), features);
            !s.ok())
        {
            return report(s, "read_taps");
        }
        const double inject_begin = clock_now_ms();
        if (auto s = drafter.inject(features, static_cast<uint32_t>(prompt_ids.size())); !s.ok())
        {
            return report(s, "drafter inject");
        }
        inject_ms = clock_now_ms() - inject_begin;
        // ---- greedy speculative decode / verify -----------------------------
        // DSpark anchor contract: after prefill + inject(prompt), `drafter` holds
        // context positions [0, P), and `logits` predicts position P. Sample the
        // first target token `t_0` as `anchor` (belonging at position P, not yet
        // fed to engine/drafter). Each speculative round drafts positions
        // [pos+1 .. pos+B-1] from `anchor` at `pos`, then feeds `anchor` into the
        // target and verifies the drafted tokens in order (plus a bonus token when
        // all B-1 drafts match).
        output.clear();
        drafted.clear();
        uint32_t anchor = 0u;
        uint64_t step = 0u;
        total_drafted = 0u;
        total_accepted = 0u;
        const double decode_begin = clock_now_ms();
        if (cli.max_tokens > 0u)
        {
            auto first = engine.sample_next_token(logits, cli.sample, step++);
            if (!first.ok()) { return report(first.status, "sample"); }
            output.push_back(*first.value);
            anchor = *first.value;
        }
        while (output.size() < cli.max_tokens)
        {
            if (!output.empty() && tokenizer.is_stop_token(output.back())) { break; }
            if (!greedy || cli.draft_n < 2u)
            {
                if (auto s = engine.decode(anchor, &logits); !s.ok())
                {
                    return report(s, "decode");
                }
                if (auto s = feed_last_taps(); !s.ok()) { return report(s, "drafter inject"); }
                auto next = engine.sample_next_token(logits, cli.sample, step++);
                if (!next.ok()) { return report(next.status, "sample"); }
                output.push_back(*next.value);
                anchor = *next.value;
                continue;
            }
            if (auto s = drafter.draft_block(anchor, cli.draft_n, drafted, nullptr); !s.ok())
            {
                return report(s, "draft_block");
            }
            if (auto s = engine.decode(anchor, &logits); !s.ok())
            {
                return report(s, "decode");
            }
            if (auto s = feed_last_taps(); !s.ok()) { return report(s, "drafter inject"); }
            bool rejected = false;
            uint32_t accepted_in_block = 0u;
            for (uint32_t i = 0u; i < drafted.size() && output.size() < cli.max_tokens; ++i)
            {
                auto next = engine.sample_next_token(logits, cli.sample, step++);
                if (!next.ok()) { return report(next.status, "sample"); }
                const uint32_t target_tok = *next.value;
                ++total_drafted;
                output.push_back(target_tok);
                anchor = target_tok;
                if (drafted[i] == target_tok)
                {
                    ++total_accepted;
                    ++accepted_in_block;
                    if (tokenizer.is_stop_token(target_tok) || output.size() >= cli.max_tokens)
                    {
                        break;
                    }
                    if (auto s = engine.decode(target_tok, &logits); !s.ok())
                    {
                        return report(s, "decode");
                    }
                    if (auto s = feed_last_taps(); !s.ok()) { return report(s, "drafter inject"); }
                }
                else
                {
                    rejected = true;
                    break;
                }
            }
            if (!rejected && accepted_in_block == drafted.size() &&
                output.size() < cli.max_tokens && !tokenizer.is_stop_token(output.back()))
            {
                auto bonus = engine.sample_next_token(logits, cli.sample, step++);
                if (!bonus.ok()) { return report(bonus.status, "sample"); }
                output.push_back(*bonus.value);
                anchor = *bonus.value;
            }
        }
        decode_ms = clock_now_ms() - decode_begin;
        (void)engine.memory_snapshot();
        const auto after = engine.info();
        if (cli.runs > 1u)
        {
            const bool warmup = run + 1u < cli.runs;
            const uint64_t run_hits = after.cache_hits - before.cache_hits;
            const uint64_t run_misses = after.cache_misses - before.cache_misses;
            const uint64_t run_evictions = after.evictions - before.evictions;
            const uint64_t run_upload_bytes = after.upload_bytes - before.upload_bytes;
            const uint64_t run_reloads = after.reload_count - before.reload_count;
            const uint64_t run_requests = run_hits + run_misses;
            const double run_hit_rate = run_requests > 0u
                                            ? 100.0 * static_cast<double>(run_hits) /
                                                  static_cast<double>(run_requests)
                                            : 0.0;
            std::printf("run %u/%u [%s]: prefill=%zu tok in %.2f ms (%.1f tok/s) inject=%.2f ms | "
                        "decode=%zu tok in %.2f ms (%.1f tok/s, accepted=%llu/%llu) | "
                        "moe_delta: hits=%llu misses=%llu evictions=%llu hit_rate=%.1f%% "
                        "uploaded=%.2f MiB reloads=%llu\n",
                        run + 1u, cli.runs, warmup ? "warmup" : "measured", prompt_ids.size(),
                        prefill_ms,
                        prefill_ms > 0.0
                            ? 1000.0 * static_cast<double>(prompt_ids.size()) / prefill_ms
                            : 0.0,
                        inject_ms, output.size(), decode_ms,
                        decode_ms > 0.0
                            ? 1000.0 * static_cast<double>(output.size()) / decode_ms
                            : 0.0,
                        static_cast<unsigned long long>(total_accepted),
                        static_cast<unsigned long long>(total_drafted),
                        static_cast<unsigned long long>(run_hits),
                        static_cast<unsigned long long>(run_misses),
                        static_cast<unsigned long long>(run_evictions), run_hit_rate,
                        run_upload_bytes / 1048576.0,
                        static_cast<unsigned long long>(run_reloads));
        }
    }
    // ---- report -------------------------------------------------------------
    luisa::string ids;
    for (size_t i = 0u; i < output.size(); ++i)
    {
        if (i != 0u) { ids += ","; }
        ids += std::to_string(output[i]).c_str();
    }
    std::printf("TOKENS: %s\n", ids.c_str());
    if (!drafted.empty())
    {
        luisa::string draft_ids;
        for (size_t i = 0u; i < drafted.size(); ++i)
        {
            if (i != 0u) { draft_ids += ","; }
            draft_ids += std::to_string(drafted[i]).c_str();
        }
        std::printf("LAST DRAFT BLOCK: %s\n", draft_ids.c_str());
    }
    auto text = tokenizer.decode(output, true);
    if (text.ok())
    {
        std::printf("TEXT: \"%s\"\n", escape_text(*text.value).c_str());
    }
    else
    {
        std::printf("TEXT: <decode failed: %s>\n", text.status.message.c_str());
    }
    std::printf("prefill: %zu tokens in %.1f ms (%.1f tok/s) drafter_inject=%.1f ms\n",
                prompt_ids.size(), prefill_ms,
                prefill_ms > 0.0 ? 1000.0 * static_cast<double>(prompt_ids.size()) / prefill_ms
                                 : 0.0,
                inject_ms);
    std::printf("decode: %zu tokens in %.1f ms (%.1f tok/s) drafts_accepted=%llu/%llu "
                "draft_block=%u\n",
                output.size(), decode_ms,
                decode_ms > 0.0
                    ? 1000.0 * static_cast<double>(output.size()) / decode_ms
                    : 0.0,
                static_cast<unsigned long long>(total_accepted),
                static_cast<unsigned long long>(total_drafted), cli.draft_n);
    luisa::vector<float> anchor_logits;
    if (drafter.anchor_logits(anchor_logits).ok())
    {
        std::printf("drafter anchor logits: %zu entries\n", anchor_logits.size());
    }
    const auto snapshot = engine.memory_snapshot();
    const auto &final_info = engine.info();
    std::printf("memory: total_budget=%.1f MiB pool_budget=%.1f MiB tracked=%.1f MiB "
                "peak_tracked=%.1f MiB (persistent=%.1f offload=%.1f kv=%.1f conv=%.1f act=%.1f) "
                "backend_free=%.1f MiB backend_total=%.1f MiB pages=%u heap_allocs=%llu "
                "reloads=%llu host_rss=%.1f MiB host_peak_rss=%.1f MiB\n",
                final_info.total_budget_bytes / 1048576.0,
                final_info.offload_pool_budget_bytes / 1048576.0,
                snapshot.vram_total_tracked / 1048576.0,
                snapshot.vram_peak_tracked / 1048576.0,
                snapshot.vram_persistent_weights / 1048576.0,
                snapshot.vram_offload_resident / 1048576.0,
                (snapshot.vram_kv_full + snapshot.vram_kv_swa) / 1048576.0,
                snapshot.vram_conv_history / 1048576.0,
                snapshot.vram_activations / 1048576.0,
                snapshot.vram_backend_free / 1048576.0,
                snapshot.vram_backend_total / 1048576.0,
                final_info.max_physical_pages,
                static_cast<unsigned long long>(final_info.heap_alloc_count),
                static_cast<unsigned long long>(final_info.reload_count),
                snapshot.host_process_rss / 1048576.0,
                snapshot.host_peak_rss / 1048576.0);
    std::printf("moe: hits=%llu misses=%llu evictions=%llu hit_rate=%.1f%% uploaded=%.1f MiB\n",
                static_cast<unsigned long long>(final_info.cache_hits),
                static_cast<unsigned long long>(final_info.cache_misses),
                static_cast<unsigned long long>(final_info.evictions),
                final_info.cache_hits + final_info.cache_misses > 0u
                    ? 100.0 * static_cast<double>(final_info.cache_hits) /
                          static_cast<double>(final_info.cache_hits + final_info.cache_misses)
                    : 0.0,
                final_info.upload_bytes / 1048576.0);
    return 0;
}

[[nodiscard]] int run_inference(Cli &cli, int argc, char **argv)
{
    const bool is_mock_small = cli.mock && !cli.mock_stress;
    const bool is_mock_stress = cli.mock_stress;
    const bool is_mock_perf = cli.mock_perf;
    const bool is_model = !cli.model_path.empty();
    if (!is_mock_small && !is_mock_stress && !is_mock_perf && !is_model)
    {
        std::fprintf(stderr, "no mode selected (use --mock, --mock-stress, --mock-perf or --model)\n");
        print_usage(argv[0]);
        return 2;
    }
    // ---- weight format / context defaults ---------------------------------
    if (!cli.format_explicit)
    {
        cli.format = is_mock_perf ? Inkling2WeightFormat::w4_a16 : Inkling2WeightFormat::bf16;
    }
    if (cli.max_context == 0u)
    {
        cli.max_context = (is_mock_perf || is_model) ? 2048u : 128u;
    }

    // ---- device -------------------------------------------------------------
    compute::Context context{argc > 0 ? argv[0] : "example_inkling2_mini"};
    luisa::string backend = cli.backend;
    compute::Device device = [&]() -> compute::Device {
        if (!backend.empty())
        {
            return context.create_device(backend.c_str());
        }
        for (const auto candidate : {"cuda", "dx", "vk"})
        {
            for (const auto &available : context.installed_backends())
            {
                if (available == candidate)
                {
                    backend = candidate;
                    return context.create_device(candidate);
                }
            }
        }
        return context.create_device("cuda");
    }();
    if (backend.empty())
    {
        backend = device.backend_name();
    }
    auto stream = device.create_stream();
    std::printf("backend: %s\n", luisa::string{device.backend_name()}.c_str());
    // ---- geometry / weights -------------------------------------------------
    Inkling2Geometry geometry;
    luisa::unique_ptr<Inkling2MockCheckpoint> mock_checkpoint;
    Inkling2Model::Ptr model;
    Inkling2PerfMockProvider::Ptr perf_provider;
    Inkling2MockConfig mock_config;
    mock_config.router_pattern = cli.router_pattern;
    if (is_model)
    {
        auto loaded = Inkling2Model::load(cli.model_path);
        if (!loaded.ok()) { return report(loaded.status, "Inkling2Model::load"); }
        model = std::move(*loaded.value);
        geometry = model->geometry();
        std::printf("%s\n", model->summary().c_str());
    }
    else if (is_mock_perf)
    {
        geometry = Inkling2Geometry::canonical();
        auto created = Inkling2PerfMockProvider::create(geometry, mock_config, cli.format, cli.w4_group);
        if (!created.ok()) { return report(created.status, "Inkling2PerfMockProvider::create"); }
        perf_provider = std::move(*created.value);
    }
    else
    {
        geometry = is_mock_stress ? Inkling2Geometry::mock_offload_stress()
                                  : Inkling2Geometry::mock_small();
        auto created = Inkling2MockCheckpoint::generate(geometry, mock_config);
        if (!created.ok()) { return report(created.status, "Inkling2MockCheckpoint::generate"); }
        mock_checkpoint = luisa::make_unique<Inkling2MockCheckpoint>(std::move(*created.value));
    }
    if (cli.max_prefill_chunk > cli.max_context)
    {
        cli.max_prefill_chunk = cli.max_context;
    }
    // ---- tokenizer (real GGUF or mock) --------------------------------------
    // Created before the engine so the loaded Inkling2Model serialization can
    // be transferred to the weight store without reopening the GGUF.
    Inkling2Tokenizer::Ptr tokenizer;
    if (model != nullptr)
    {
        auto loaded = Inkling2Tokenizer::load_from_gguf(*model);
        if (!loaded.ok())
        {
            std::fprintf(stderr, "tokenizer: %s (%s); continuing with the mock tokenizer\n",
                         loaded.status.message.c_str(), loaded.status.detail.c_str());
        }
        else
        {
            tokenizer = std::move(*loaded.value);
        }
    }
    if (tokenizer == nullptr)
    {
        auto created = Inkling2Tokenizer::create_mock(geometry);
        if (!created.ok()) { return report(created.status, "Inkling2Tokenizer::create_mock"); }
        tokenizer = std::move(*created.value);
    }
    Inkling2EngineOptions options;
    options.weights.format = cli.format;
    options.weights.w4_group = cli.w4_group;
    options.weights.disable_offload = cli.no_offload;
    options.weights.vram_budget_bytes = cli.vram_budget_mib * 1024ull * 1024ull;
    options.weights.preallocate_budget_ratio = cli.preallocate_ratio;
    options.weights.lru_weight = cli.lru_weight;
    options.weights.importance_weight = cli.importance_weight;
    options.kernel_mode = cli.kernel_mode;
    options.bench_mode = cli.bench_mode;
    options.max_context = cli.max_context;
    options.max_prefill_chunk = cli.max_prefill_chunk;
    const auto create_begin = clock_now_ms();
    auto engine_result = model != nullptr
                             ? Inkling2Engine::create(device, stream, std::move(model), options)
                         : perf_provider != nullptr
                             ? Inkling2Engine::create_from_perf_mock(device, stream, *perf_provider, options)
                             : Inkling2Engine::create_from_mock(device, stream, *mock_checkpoint, options);
    if (!engine_result.ok())
    {
        return report(engine_result.status, "Inkling2Engine::create");
    }
    auto &engine = **engine_result.value;
    const double create_ms = clock_now_ms() - create_begin;
    const auto &info = engine.info();
    std::printf("engine: startup=%.1f ms (create=%.1f ms) weights=%s max_context=%u chunk=%u "
                "wave_experts=%u page=%.2f MiB persistent=%.2f MiB offload=%s "
                "budget=%.2f MiB pool=%.2f MiB backend_free=%.2f MiB\n",
                info.startup_ms, create_ms,
                luisa::string{inkling2_weight_format_name(info.weight_format)}.c_str(),
                info.max_context, info.max_prefill_chunk, info.max_wave_experts,
                info.page_bytes / 1048576.0, info.persistent_bytes / 1048576.0,
                info.sparse_offload ? "sparse-lru" : "all-resident",
                info.total_budget_bytes / 1048576.0, info.offload_pool_budget_bytes / 1048576.0,
                info.backend_free_bytes / 1048576.0);
    // ---- prompt -------------------------------------------------------------
    luisa::vector<uint32_t> prompt_ids;
    if (is_mock_perf)
    {
        prompt_ids.reserve(cli.prompt_tokens);
        for (uint32_t i = 0u; i < cli.prompt_tokens; ++i)
        {
            prompt_ids.push_back((i * 7919u + 13u) % geometry.vocab_size_unpadded);
        }
        std::printf("prompt: synthetic %zu tokens\n", prompt_ids.size());
    }
    else
    {
        auto ids = tokenizer->chat_prompt_ids(cli.prompt, cli.effort);
        if (!ids.ok()) { return report(ids.status, "chat_prompt_ids"); }
        prompt_ids = std::move(*ids.value);
        std::printf("prompt: \"%s\" (effort=%s, %zu tokens)\n",
                    escape_text(cli.prompt).c_str(),
                    luisa::string{inkling2_reasoning_effort_name(cli.effort)}.c_str(),
                    prompt_ids.size());
    }
    if (prompt_ids.size() + cli.max_tokens > engine.max_context())
    {
        std::fprintf(stderr, "prompt (%zu) + max-tokens (%u) exceeds max-context (%u)\n",
                     prompt_ids.size(), cli.max_tokens, engine.max_context());
        return 2;
    }
    // ---- generation ---------------------------------------------------------
    luisa::vector<float> logits;
    luisa::Clock generation_clock;
    luisa::vector<uint32_t> output;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    generation_clock.tic();
    for (uint32_t run = 0u; run < cli.runs; ++run)
    {
        if (auto s = engine.reset(); !s.ok()) { return report(s, "engine reset"); }
        (void)engine.memory_snapshot();
        const auto before = engine.info();
        const double prefill_begin = clock_now_ms();
        if (auto s = engine.prefill(prompt_ids, &logits); !s.ok()) { return report(s, "prefill"); }
        prefill_ms = clock_now_ms() - prefill_begin;
        output.clear();
        auto next = engine.sample_next_token(logits, cli.sample, 0u);
        if (!next.ok()) { return report(next.status, "sample"); }
        output.push_back(*next.value);
        uint64_t step = 1u;
        const double decode_begin = clock_now_ms();
        while (output.size() < cli.max_tokens && !tokenizer->is_stop_token(output.back()))
        {
            if (auto s = engine.decode(output.back(), &logits); !s.ok()) { return report(s, "decode"); }
            auto token = engine.sample_next_token(logits, cli.sample, step++);
            if (!token.ok()) { return report(token.status, "sample"); }
            output.push_back(*token.value);
        }
        decode_ms = clock_now_ms() - decode_begin;
        (void)engine.memory_snapshot();
        const auto after = engine.info();
        if (cli.runs > 1u)
        {
            const bool warmup = run + 1u < cli.runs;
            const uint64_t run_hits = after.cache_hits - before.cache_hits;
            const uint64_t run_misses = after.cache_misses - before.cache_misses;
            const uint64_t run_evictions = after.evictions - before.evictions;
            const uint64_t run_upload_bytes = after.upload_bytes - before.upload_bytes;
            const uint64_t run_reloads = after.reload_count - before.reload_count;
            const uint64_t run_requests = run_hits + run_misses;
            const double run_hit_rate = run_requests > 0u
                                            ? 100.0 * static_cast<double>(run_hits) /
                                                  static_cast<double>(run_requests)
                                            : 0.0;
            const uint32_t run_decoded_tokens =
                output.empty() ? 0u : static_cast<uint32_t>(output.size() - 1u);
            std::printf("run %u/%u [%s]: prefill=%zu tok in %.2f ms (%.1f tok/s) | "
                        "decode=%u tok in %.2f ms (%.1f tok/s) | moe_delta: hits=%llu "
                        "misses=%llu evictions=%llu hit_rate=%.1f%% uploaded=%.2f MiB "
                        "reloads=%llu\n",
                        run + 1u, cli.runs, warmup ? "warmup" : "measured",
                        prompt_ids.size(), prefill_ms,
                        prefill_ms > 0.0
                            ? 1000.0 * static_cast<double>(prompt_ids.size()) / prefill_ms
                            : 0.0,
                        run_decoded_tokens, decode_ms,
                        decode_ms > 0.0 && run_decoded_tokens > 0u
                            ? 1000.0 * static_cast<double>(run_decoded_tokens) / decode_ms
                            : 0.0,
                        static_cast<unsigned long long>(run_hits),
                        static_cast<unsigned long long>(run_misses),
                        static_cast<unsigned long long>(run_evictions), run_hit_rate,
                        run_upload_bytes / 1048576.0,
                        static_cast<unsigned long long>(run_reloads));
        }
    }
    generation_clock.toc();
    // ---- report -------------------------------------------------------------
    luisa::string ids;
    for (size_t i = 0u; i < output.size(); ++i)
    {
        if (i != 0u) { ids += ","; }
        ids += std::to_string(output[i]).c_str();
    }
    std::printf("TOKENS: %s\n", ids.c_str());
    auto text = tokenizer->decode(output, true);
    if (text.ok())
    {
        std::printf("TEXT: \"%s\"\n", escape_text(*text.value).c_str());
    }
    else
    {
        std::printf("TEXT: <decode failed: %s>\n", text.status.message.c_str());
    }
    const uint32_t decoded_tokens = output.empty() ? 0u : static_cast<uint32_t>(output.size() - 1u);
    std::printf("prefill: %zu tokens in %.1f ms (%.1f tok/s)\n", prompt_ids.size(), prefill_ms,
                prefill_ms > 0.0 ? 1000.0 * static_cast<double>(prompt_ids.size()) / prefill_ms : 0.0);
    std::printf("decode: %u tokens in %.1f ms (%.1f tok/s)\n", decoded_tokens, decode_ms,
                decode_ms > 0.0 && decoded_tokens > 0u
                    ? 1000.0 * static_cast<double>(decoded_tokens) / decode_ms
                    : 0.0);
    const auto snapshot = engine.memory_snapshot();
    const auto &final_info = engine.info();
    const uint64_t expert_requests = final_info.cache_hits + final_info.cache_misses;
    std::printf("moe: hits=%llu misses=%llu evictions=%llu hit_rate=%.1f%% uploaded=%.1f MiB resident=%.2f MiB\n",
                static_cast<unsigned long long>(final_info.cache_hits),
                static_cast<unsigned long long>(final_info.cache_misses),
                static_cast<unsigned long long>(final_info.evictions),
                expert_requests > 0u
                    ? 100.0 * static_cast<double>(final_info.cache_hits) /
                          static_cast<double>(expert_requests)
                    : 0.0,
                final_info.upload_bytes / 1048576.0,
                snapshot.vram_offload_resident / 1048576.0);
    std::printf("memory: total_budget=%.1f MiB pool_budget=%.1f MiB tracked=%.1f MiB "
                "peak_tracked=%.1f MiB (persistent=%.1f offload=%.1f kv=%.1f conv=%.1f act=%.1f) "
                "backend_free=%.1f MiB backend_total=%.1f MiB max_pages=%u heap_allocs=%llu "
                "reloads=%llu host_rss=%.1f MiB host_peak_rss=%.1f MiB\n",
                final_info.total_budget_bytes / 1048576.0,
                final_info.offload_pool_budget_bytes / 1048576.0,
                snapshot.vram_total_tracked / 1048576.0,
                snapshot.vram_peak_tracked / 1048576.0,
                snapshot.vram_persistent_weights / 1048576.0,
                snapshot.vram_offload_resident / 1048576.0,
                (snapshot.vram_kv_full + snapshot.vram_kv_swa) / 1048576.0,
                snapshot.vram_conv_history / 1048576.0,
                snapshot.vram_activations / 1048576.0,
                snapshot.vram_backend_free / 1048576.0,
                snapshot.vram_backend_total / 1048576.0,
                final_info.max_physical_pages,
                static_cast<unsigned long long>(final_info.heap_alloc_count),
                static_cast<unsigned long long>(final_info.reload_count),
                snapshot.host_process_rss / 1048576.0,
                snapshot.host_peak_rss / 1048576.0);
    if (!cli.bench_out.empty())
    {
        luisa::filesystem::path out_dir;
        if (!luisa::path_from_narrow(cli.bench_out, out_dir) ||
            !luisa::filesystem::create_directories(out_dir) && !luisa::filesystem::is_directory(out_dir))
        {
            std::fprintf(stderr, "invalid --bench-out path: %s\n", cli.bench_out.c_str());
            return 2;
        }
        luisa::vector<luisa::string> metadata;
        metadata.push_back(luisa::string{"backend="} + luisa::string{device.backend_name()});
        metadata.push_back(luisa::string{"weight_format="} +
                           luisa::string{inkling2_weight_format_name(final_info.weight_format)});
        metadata.push_back(luisa::string{"mode="} + final_info.weight_source);
        if (auto s = engine.bench_context().export_all(out_dir, metadata); !s.ok())
        {
            std::fprintf(stderr, "benchmark export: %s\n", s.message.c_str());
        }
        else
        {
            std::printf("%s\n", engine.bench_context().format_console_summary().c_str());
        }
    }
    return 0;
}

}// namespace

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Cli cli;
    if (!parse_cli(argc, argv, cli))
    {
        print_usage(argc > 0 ? argv[0] : "example_inkling2_mini");
        return 2;
    }
    if (cli.help)
    {
        print_usage(argc > 0 ? argv[0] : "example_inkling2_mini");
        return 0;
    }
    if (cli.list_modes)
    {
        print_modes();
        return 0;
    }
    if (!cli.drafter_path.empty())
    {
        if (!cli.model_path.empty() || cli.mock_perf)
        {
            return run_coupled(cli, argc, argv);
        }
        return run_drafter(cli, argc, argv);
    }
    return run_inference(cli, argc, argv);
}
