// Qwen4-35B-A3B example front-end (Plans 01-04B): full inference CLI.
//
//   example_qwen4 --help | -h
//   example_qwen4 --list-modes
//   example_qwen4 --mock [--mock-stress] [--backend dx|vk|cuda] [options]
//   example_qwen4 --model <split1.gguf> [--ple <table.gguf>] [--mtp-file <mtp.gguf>] [options]
//
// Modes:
//   --list-modes / --help          offline; need neither a GPU nor a checkpoint.
//   --mock                         deterministic Qwen4Geometry::mock_small
//                                  synthetic checkpoint; full end-to-end
//                                  inference with ZERO external files.
//   --mock-stress                  Qwen4Geometry::mock_offload_stress instead
//                                  (tight-VRAM multi-wave MoE eviction).
//   --model <path>                 real two-file GGUF split 1 (or single file);
//                                  --ple overrides/skips a bundled table shard; --mtp-file supplies MTP
//                                  weights that are not bundled in the checkpoint (requires --mtp).
//
// Inference options (see --help for the full list): --backend, --kernel-mode
// dsl|cuda_nvrtc, --ngram-mode host_fiber|device_shader, --weight-format,
// --w4-group, --ple-format, --vram-budget MiB, --no-offload, --max-context,
// --mtp/--no-mtp with --draft-depth K (toggleable MTP speculative decoding,
// Plan 04B), --reasoning-effort, --prompt, --max-tokens, --temperature,
// --top-k, --top-p, --seed, --bench-mode, --bench-out.
//
// Never throws, no RTTI; every failure is a recoverable Status printed to
// stderr with a nonzero exit code.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_engine.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/qwen4/qwen4_mtp.h"
#include "inference/qwen4/qwen4_profile.h"
#include "inference/qwen4/qwen4_tokenizer.h"

using namespace luisa;
using namespace luisa::qwen4;

namespace
{

constexpr uint64_t kMockSeed = 0x5157454E34ull;

void print_usage(const char* argv0)
{
    std::printf(
        "usage:\n"
        "  %s --list-modes\n"
        "  %s --mock [--mock-stress] [inference options]\n"
        "  %s --model <split1.gguf> [--ple <table.gguf>] [--mtp-file <mtp.gguf>] [inference options]\n"
        "\n"
        "modes:\n"
        "  --help, -h                 this help\n"
        "  --list-modes               offline mode/format vocabulary dump (no GPU needed)\n"
        "  --mock                     deterministic mock_small checkpoint; full inference\n"
        "  --mock-stress              mock_offload_stress checkpoint (tight-VRAM MoE eviction)\n"
        "  --model <path>             real GGUF split 1 (or single-file) checkpoint\n"
        "  --ple <path> standalone PLE table GGUF override (skips a bundled table shard)\n"
        "  --mtp-file <path> external MTP/NextN GGUF (requires --mtp; fail-closed)\n"
        "\n"
        "engine options:\n"
        "  --backend <dx|vk|cuda>     default: first available of cuda, dx, vk\n"
        "  --kernel-mode <m>          dsl (default) | cuda_nvrtc (cuda only)\n"
        "  --ngram-mode <m>           host_fiber (default) | device_shader\n"
        "  --weight-format <f>        bf16 (default) | fp8_e4m3 | q8_0 | w4_a16\n"
        "  --w4-group <32|64|128>     default 64 (auto 32 under --mock when unset)\n"
        "  --ple-format <f>           bf16 (default) | q8_0 | q5_1 | iq4_nl\n"
        "  --vram-budget <MiB>        0 = auto (2 GiB mock / 8 GiB real)\n"
"  --no-offload every routed expert persistent (fail-closed OOM)\n"
          "  --allow-requant explicit opt-in: Q8_0 source -> non-Q8 destination\n"
          " (lossy dequantize + requantize; default rejects Q8_0 sources)\n"
        "  --cuda-graph               opt-in CUDA graph replay for R1 (--no-offload)\n"
          " DSL decode; unsupported on cuda_nvrtc/DX/VK/R2 (fail-closed)\n"
        "  --expert-profile <json>    load a routing profile and pin hot experts\n"
        "  --expert-profile-out <json> write the updated profile after success\n"
        "  --dynamic-resident-ratio <f> dynamic reserve fraction (default 0.25 with profile)\n"
        "  --host-content-cache-mib <MiB> optional packed-content host cache (0 off)\n"
        "  --factory-inflight-mib <MiB>   cap bytes of concurrent expert factories (0 unlimited)\n"
        "  --async-prefetch           dedicated upload stream + readiness events\n"
        "  --no-parallel-repack       pack expert matrices serially (A/B; default parallel)\n"
        "  --host-cache-mib <MiB>     reusable factory host-block pool cap (default 256, 0 off)\n"
        "  --prefetch-on-create       eager pre-upload of pre-allocated experts (default off)\n"
        "  --max-context <N>          default 128 (mock) / 2048 (real)\n"
        "\n"
        "MTP speculative decoding (Plan 04B; default off, Rule 3):\n"
        "  --mtp / --no-mtp           toggle MTP (default --no-mtp)\n"
        "  --draft-depth <K>          drafted tokens per round (default 3, >= 1)\n"
        "\n"
        "generation options:\n"
        "  --reasoning-effort <e>     off | low | high (default) | xhigh\n"
        "  --prompt <text>            default \"Hello Qwen4!\"\n"
        "  --max-tokens <N>           default 16\n"
        "  --temperature <f>          default 0.0 (greedy)\n"
        "  --top-k <N>                default 20\n"
        "  --top-p <f>                default 0.95\n"
        "  --seed <u64>               default 42\n"
        "\n"
        "benchmark (Rule 5):\n"
        "  --bench-mode <m>           async_phase (default) | sync_per_kernel\n"
        "  --bench-out <dir>          export steps/kernels/memory/summary/trace\n"
        "                             (needs a QWEN4_ENABLE_BENCHMARK=1 build)\n",
        argv0, argv0, argv0
    );
}

void print_modes()
{
    std::printf("backends: dx, vk, cuda\n");
    std::printf("kernel modes: dsl, cuda_nvrtc\n");
    std::printf("ngram modes: host_fiber, device_shader\n");
    std::printf("weight formats: bf16, fp8_e4m3, q8_0, w4_a16\n");
    std::printf("w4 groups: 32, 64, 128\n");
    std::printf("ple formats: bf16, q8_0, q5_1, iq4_nl\n");
    std::printf("norm conventions: direct, one_plus_w\n");
    std::printf("reasoning efforts: off, low, high, xhigh\n");
    std::printf("bench modes: async_phase, sync_per_kernel\n");
    std::printf("QWEN4_ENABLE_BENCHMARK: %d\n", QWEN4_ENABLE_BENCHMARK);
}

struct Cli {
    luisa::string backend; // empty = auto-pick
    Qwen4KernelMode kernel_mode{Qwen4KernelMode::dsl};
    Qwen4NgramMode ngram_mode{Qwen4NgramMode::host_fiber};
    Qwen4WeightFormat weight_format{Qwen4WeightFormat::bf16};
    Qwen4PleFormat ple_format{Qwen4PleFormat::bf16};
    uint32_t w4_group{64u};
    bool w4_group_set{false};
    luisa::string model_path;
    luisa::string ple_path;
    luisa::string        mtp_path;
    bool mock{false};
    bool mock_stress{false};
    bool mtp{false};
    uint32_t draft_depth{3u};
    uint64_t vram_budget_mib{0u};
    bool no_offload{false};
    bool allow_requant{false};
    bool cuda_graph{false};
    bool parallel_repack{true};
    uint64_t host_cache_mib{256u};
    bool prefetch_on_create{false};
    luisa::string expert_profile;
    luisa::string expert_profile_out;
    float dynamic_resident_ratio{0.0f}; // 0 = default (0.25 with profile)
    bool dynamic_resident_ratio_set{false};
    uint64_t host_content_cache_mib{0u};
    uint64_t factory_inflight_mib{0u};
    bool async_prefetch{false};
    uint32_t max_context{0u}; // 0 = default (128 mock / 2048 real)
    Qwen4ReasoningEffort effort{Qwen4ReasoningEffort::high};
    luisa::string prompt{"Hello Qwen4!"};
    uint32_t max_tokens{16u};
    float temperature{0.0f};
    uint32_t top_k{20u};
    float top_p{0.95f};
    uint64_t seed{42u};
    Qwen4BenchTimingMode bench_mode{Qwen4BenchTimingMode::async_phase};
    luisa::string bench_out;
    bool list_modes{false};
    bool help{false};
};

[[nodiscard]] bool parse_u32(const char* v, uint32_t& out)
{
    if (v == nullptr || v[0] == '\0') { return false; }
    char *end = nullptr;
    const unsigned long r = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') { return false; }
    out = static_cast<uint32_t>(r);
    return true;
}
[[nodiscard]] bool parse_u64(const char* v, uint64_t& out)
{
    if (v == nullptr || v[0] == '\0') { return false; }
    char *end = nullptr;
    const unsigned long long r = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') { return false; }
    out = static_cast<uint64_t>(r);
    return true;
}
[[nodiscard]] bool parse_f32(const char* v, float& out)
{
    if (v == nullptr || v[0] == '\0') { return false; }
    char *end = nullptr;
    const float r = std::strtof(v, &end);
    if (end == v || *end != '\0') { return false; }
    out = r;
    return true;
}

[[nodiscard]] bool parse_cli(int argc, char** argv, Cli& cli)
{
    for (int i = 1; i < argc; ++i)
    {
        const luisa::string_view arg{argv[i]};
        const auto next = [&](const char *what) -> const char * {
            if (i + 1 >= argc)
            {
                std::fprintf(stderr, "missing value for %s\n", what);
                return nullptr;
            }
            return argv[++i];
        };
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
        else if (arg == "--mtp")
        {
            cli.mtp = true;
        }
        else if (arg == "--no-mtp")
        {
            cli.mtp = false;
        }
        else if (arg == "--no-offload")
        {
            cli.no_offload = true;
        }
        else if (arg == "--allow-requant")
        {
            cli.allow_requant = true;
        }
        else if (arg == "--cuda-graph")
        {
            cli.cuda_graph = true;
        }
        else if (arg == "--no-parallel-repack")
        {
            cli.parallel_repack = false;
        }
        else if (arg == "--host-cache-mib")
        {
            const char *v = next("--host-cache-mib");
            if (v == nullptr || !parse_u64(v, cli.host_cache_mib))
            {
                std::fprintf(stderr, "invalid --host-cache-mib (MiB)\n");
                return false;
            }
        }
        else if (arg == "--prefetch-on-create")
        {
            cli.prefetch_on_create = true;
        }
        else if (arg == "--expert-profile")
        {
            const char *v = next("--expert-profile");
            if (v == nullptr) { return false; }
            cli.expert_profile = v;
        }
        else if (arg == "--expert-profile-out")
        {
            const char* v = next("--expert-profile-out");
            if (v == nullptr) { return false; }
            cli.expert_profile_out = v;
        }
        else if (arg == "--dynamic-resident-ratio")
        {
            const char *v = next("--dynamic-resident-ratio");
            if (v == nullptr || !parse_f32(v, cli.dynamic_resident_ratio) ||
                !(cli.dynamic_resident_ratio >= 0.0f) || cli.dynamic_resident_ratio > 1.0f)
            {
                std::fprintf(stderr, "invalid --dynamic-resident-ratio (must be inside [0, 1])\n");
                return false;
            }
            cli.dynamic_resident_ratio_set = true;
        }
        else if (arg == "--host-content-cache-mib")
        {
            const char* v = next("--host-content-cache-mib");
            if (v == nullptr || !parse_u64(v, cli.host_content_cache_mib))
            {
                std::fprintf(stderr, "invalid --host-content-cache-mib (MiB)\n");
                return false;
            }
        }
        else if (arg == "--factory-inflight-mib")
        {
            const char* v = next("--factory-inflight-mib");
            if (v == nullptr || !parse_u64(v, cli.factory_inflight_mib))
            {
                std::fprintf(stderr, "invalid --factory-inflight-mib (MiB)\n");
                return false;
            }
        }
        else if (arg == "--async-prefetch")
        {
            cli.async_prefetch = true;
        }
        else if (arg == "--model")
        {
            const char *v = next("--model");
            if (v == nullptr) { return false; }
            cli.model_path = v;
        }
        else if (arg == "--ple")
        {
            const char *v = next("--ple");
            if (v == nullptr) { return false; }
            cli.ple_path = v;
        }
        else if (arg == "--mtp-file")
        {
            const char* v = next("--mtp-file");
            if (v == nullptr) { return false; }
            cli.mtp_path = v;
        }
        else if (arg == "--backend")
        {
            const char *v = next("--backend");
            if (v == nullptr) { return false; }
            cli.backend = v;
        }
        else if (arg == "--kernel-mode")
        {
            const char *v = next("--kernel-mode");
            if (v == nullptr) { return false; }
            auto r = parse_qwen4_kernel_mode(v);
            if (!r.ok())
            {
                std::fprintf(stderr, "unknown --kernel-mode '%s'\n", v);
                return false;
            }
            cli.kernel_mode = *r.value;
        }
        else if (arg == "--ngram-mode")
        {
            const char *v = next("--ngram-mode");
            if (v == nullptr) { return false; }
            auto r = parse_qwen4_ngram_mode(v);
            if (!r.ok())
            {
                std::fprintf(stderr, "unknown --ngram-mode '%s'\n", v);
                return false;
            }
            cli.ngram_mode = *r.value;
        }
        else if (arg == "--weight-format" || arg == "--format")
        {
            const char *v = next("--weight-format");
            if (v == nullptr) { return false; }
            auto r = parse_qwen4_weight_format(v);
            if (!r.ok())
            {
                std::fprintf(stderr, "unknown --weight-format '%s'\n", v);
                return false;
            }
            cli.weight_format = *r.value;
        }
        else if (arg == "--ple-format")
        {
            const char *v = next("--ple-format");
            if (v == nullptr) { return false; }
            auto r = parse_qwen4_ple_format(v);
            if (!r.ok())
            {
                std::fprintf(stderr, "unknown --ple-format '%s'\n", v);
                return false;
            }
            cli.ple_format = *r.value;
        }
        else if (arg == "--w4-group")
        {
            const char *v = next("--w4-group");
            if (v == nullptr || !parse_u32(v, cli.w4_group) ||
                (cli.w4_group != 32u && cli.w4_group != 64u && cli.w4_group != 128u))
            {
                std::fprintf(stderr, "--w4-group must be 32, 64 or 128\n");
                return false;
            }
            cli.w4_group_set = true;
        }
        else if (arg == "--vram-budget")
        {
            const char *v = next("--vram-budget");
            if (v == nullptr || !parse_u64(v, cli.vram_budget_mib))
            {
                std::fprintf(stderr, "invalid --vram-budget (MiB)\n");
                return false;
            }
        }
        else if (arg == "--budget-gib")
        { // back-compat alias (GiB)
            uint64_t gib = 0u;
            const char *v = next("--budget-gib");
            if (v == nullptr || !parse_u64(v, gib))
            {
                std::fprintf(stderr, "invalid --budget-gib\n");
                return false;
            }
            cli.vram_budget_mib = gib * 1024ull;
        }
        else if (arg == "--max-context")
        {
            const char *v = next("--max-context");
            if (v == nullptr || !parse_u32(v, cli.max_context) || cli.max_context == 0u)
            {
                std::fprintf(stderr, "invalid --max-context\n");
                return false;
            }
        }
        else if (arg == "--draft-depth")
        {
            const char *v = next("--draft-depth");
            if (v == nullptr || !parse_u32(v, cli.draft_depth) || cli.draft_depth == 0u)
            {
                std::fprintf(stderr, "invalid --draft-depth (must be >= 1)\n");
                return false;
            }
        }
        else if (arg == "--reasoning-effort")
        {
            const char *v = next("--reasoning-effort");
            if (v == nullptr) { return false; }
            auto r = parse_qwen4_reasoning_effort(v);
            if (!r.ok())
            {
                std::fprintf(stderr, "unknown --reasoning-effort '%s'\n", v);
                return false;
            }
            cli.effort = *r.value;
        }
        else if (arg == "--prompt")
        {
            const char *v = next("--prompt");
            if (v == nullptr) { return false; }
            cli.prompt = v;
        }
        else if (arg == "--max-tokens")
        {
            const char *v = next("--max-tokens");
            if (v == nullptr || !parse_u32(v, cli.max_tokens) || cli.max_tokens == 0u)
            {
                std::fprintf(stderr, "invalid --max-tokens\n");
                return false;
            }
        }
        else if (arg == "--temperature")
        {
            const char *v = next("--temperature");
            if (v == nullptr || !parse_f32(v, cli.temperature) || cli.temperature < 0.0f)
            {
                std::fprintf(stderr, "invalid --temperature\n");
                return false;
            }
        }
        else if (arg == "--top-k")
        {
            const char *v = next("--top-k");
            if (v == nullptr || !parse_u32(v, cli.top_k))
            {
                std::fprintf(stderr, "invalid --top-k\n");
                return false;
            }
        }
        else if (arg == "--top-p")
        {
            const char *v = next("--top-p");
            if (v == nullptr || !parse_f32(v, cli.top_p) || cli.top_p <= 0.0f ||
                cli.top_p > 1.0f)
            {
                std::fprintf(stderr, "invalid --top-p (must be in (0, 1])\n");
                return false;
            }
        }
        else if (arg == "--seed")
        {
            const char *v = next("--seed");
            if (v == nullptr || !parse_u64(v, cli.seed))
            {
                std::fprintf(stderr, "invalid --seed\n");
                return false;
            }
        }
        else if (arg == "--bench-mode")
        {
            const char *v = next("--bench-mode");
            if (v == nullptr || !parse_qwen4_bench_timing_mode(v, cli.bench_mode))
            {
                std::fprintf(stderr, "unknown --bench-mode '%s'\n", v == nullptr ? "" : v);
                return false;
            }
        }
        else if (arg == "--bench-out")
        {
            const char *v = next("--bench-out");
            if (v == nullptr) { return false; }
            cli.bench_out = v;
        }
        else
        {
            std::fprintf(stderr, "unknown argument '%s'\n", argv[i]);
            return false;
        }
    }
    return true;
}

[[nodiscard]] int report(const Status& s, const char* what)
{
    std::fprintf(stderr, "%s failed [%s]: %s (%s)\n", what, status_code_name(s.code).data(), s.message.c_str(), s.detail.c_str());
    return 1;
}

[[nodiscard]] luisa::string escape_text(luisa::string_view text)
{
    luisa::string out;
    out.reserve(text.size() + 8u);
    for (const char c : text)
    {
        switch (c)
        {
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '"':
            out += "\\\"";
            break;
            default:
            if (static_cast<unsigned char>(c) < 0x20u)
            {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(c) & 0xffu);
                    out += buf;
            }
            else
            {
                    out += c;
                }
                break;
        }
    }
    return out;
}

[[nodiscard]] int run_inference(const Cli& cli, int argc, char** argv)
{
    (void)argc;
    // ---- 1. checkpoint ---------------------------------------------------------
    Qwen4MockCheckpoint mock;
    GgufSplitSet gguf;
    Qwen4Model model;
    Qwen4Geometry geometry;
    Qwen4PleHashParams hash_params;
    const bool is_mock = cli.mock;
    if (!cli.mtp_path.empty() && is_mock)
    {
        std::fprintf(stderr, "--mtp-file is only valid with --model (mock checkpoints bundle MTP)\n");
        return 2;
    }
    if (!cli.mtp_path.empty() && !cli.mtp)
    {
        std::fprintf(stderr, "--mtp-file requires --mtp (refusing to open unused MTP weights)\n");
        return 2;
    }
    if (is_mock)
    {
        const auto geom = cli.mock_stress ? Qwen4Geometry::mock_offload_stress(cli.mtp) : Qwen4Geometry::mock_small(true);
        auto m = Qwen4MockCheckpoint::generate(geom, kMockSeed, cli.ple_format);
        if (!m.ok()) { return report(m.status, "mock generate"); }
        mock = std::move(*m.value);
        geometry = mock.geometry;
        hash_params = mock.hash_params;
        std::printf("checkpoint: %s (layers=%u experts=%ux%u vocab=%u mtp_weights=%d)\n", cli.mock_stress ? "mock_offload_stress" : "mock_small", geometry.num_layers, geometry.moe_num_experts, geometry.num_layers, geometry.vocab_size, mock.has_mtp ? 1 : 0);
    }
    else
    {
        if (cli.model_path.empty())
        {
            std::fprintf(stderr, "either --model <path> or --mock is required\n");
            print_usage(argv[0]);
            return 2;
        }
        luisa::filesystem::path model_path, ple_path, mtp_file_path;
        if (!luisa::path_from_narrow(cli.model_path, model_path))
        {
            std::fprintf(stderr, "invalid --model path\n");
            return 2;
        }
        if (!cli.ple_path.empty() && !luisa::path_from_narrow(cli.ple_path, ple_path))
        {
            std::fprintf(stderr, "invalid --ple path\n");
            return 2;
        }
        if (!cli.mtp_path.empty() && !luisa::path_from_narrow(cli.mtp_path, mtp_file_path))
        {
            std::fprintf(stderr, "invalid --mtp-file path\n");
            return 2;
        }
        auto g = GgufSplitSet::open(model_path, ple_path, mtp_file_path);
        if (!g.ok()) { return report(g.status, "GgufSplitSet::open"); }
        gguf = std::move(*g.value);
        auto m = Qwen4Model::load(gguf, cli.mtp);
        if (!m.ok()) { return report(m.status, "Qwen4Model::load"); }
        model = std::move(*m.value);
        if (auto s = qwen4_validate_checkpoint_weight_format(model, cli.weight_format, cli.allow_requant); !s.ok())
        {
            return report(s, "checkpoint weight-format check");
        }
        geometry = model.geometry();
        hash_params = model.hash_params();
        std::printf("checkpoint: %s (layers=%u experts=%ux%u vocab=%u mtp_weights=%d)\n", cli.model_path.c_str(), geometry.num_layers, geometry.moe_num_experts, geometry.num_layers, geometry.vocab_size, model.has_mtp() ? 1 : 0);
        std::printf("mtp weights: %s\n", gguf.has_external_mtp() ? "external --mtp-file" : "bundled");
    }
    bool checkpoint_has_q8 = false;
    luisa::string checkpoint_source_format = is_mock ? "f32" : "bf16_or_f32";
    if (!is_mock)
    {
        bool has_bf16 = false;
        bool has_f32 = false;
        const auto scan_source = [&](const Qwen4TensorRef &ref) noexcept {
            switch (static_cast<luisa::qwen::GgufTensorType>(ref.gguf_type))
            {
                case luisa::qwen::GgufTensorType::q8_0: checkpoint_has_q8 = true; break;
                case luisa::qwen::GgufTensorType::bf16: has_bf16 = true; break;
                case luisa::qwen::GgufTensorType::f32: has_f32 = true; break;
                default: break;
            }
        };
        for (const auto &ref : model.persistent_tensors()) { scan_source(ref); }
        for (const auto &ref : model.expert_tensors()) { scan_source(ref); }
        if (checkpoint_has_q8) { checkpoint_source_format = "q8_0"; }
        else if (has_bf16) { checkpoint_source_format = "bf16"; }
        else if (has_f32) { checkpoint_source_format = "f32"; }
    }
    const bool q8_requant_active = checkpoint_has_q8 && cli.allow_requant &&
                                   cli.weight_format != Qwen4WeightFormat::q8_0;

    // ---- 2. device (explicit --backend, else first available of cuda/dx/vk) ----
    compute::Context context{argv[0]};
    luisa::string backend = cli.backend;
    compute::Device device{};
    if (!backend.empty())
    {
        device = context.create_device(backend.c_str());
        if (!device)
        {
            std::fprintf(stderr, "failed to create device for backend '%s'\n", backend.c_str());
            return 1;
        }
    }
    else
    {
        for (const char* candidate : { "cuda", "dx", "vk" })
        {
            device = context.create_device(candidate);
            if (device)
            {
                backend = candidate;
                break;
            }
        }
        if (!device)
        {
            std::fprintf(stderr, "no GPU backend available (tried cuda, dx, vk)\n");
            return 1;
        }
    }
    auto stream = device.create_stream();
    std::printf("backend: %s (kernel=%s ngram=%s weights=%s ple=%s)\n", backend.c_str(), qwen4_kernel_mode_name(cli.kernel_mode).data(), qwen4_ngram_mode_name(cli.ngram_mode).data(), qwen4_weight_format_name(cli.weight_format).data(), qwen4_ple_format_name(cli.ple_format).data());

    // ---- 3. engine --------------------------------------------------------------
    Qwen4EngineCreateInfo info;
    info.options.kernel_mode = cli.kernel_mode;
    info.options.weights.format = cli.weight_format;
    info.options.weights.w4_group =
        (is_mock && !cli.w4_group_set) ? 32u : cli.w4_group; // mock dims prefer 32
    info.options.weights.max_reserved_bytes =
        cli.vram_budget_mib != 0u ? cli.vram_budget_mib * 1024ull * 1024ull : (is_mock ? 2ull : 8ull) * 1024ull * 1024ull * 1024ull;
    info.options.weights.disable_offload = cli.no_offload;
    info.options.weights.allow_lossy_requant = cli.allow_requant;
    info.options.weights.parallel_expert_repack = cli.parallel_repack;
    info.options.weights.host_cache_bytes = cli.host_cache_mib * 1024ull * 1024ull;
    info.options.weights.prefetch_on_create = cli.prefetch_on_create;
    info.options.weights.host_content_cache_bytes = cli.host_content_cache_mib * 1024ull * 1024ull;
    info.options.weights.factory_inflight_bytes_limit = cli.factory_inflight_mib * 1024ull * 1024ull;
    info.options.weights.enable_async_prefetch = cli.async_prefetch;
    // PR-9A: expert profile loading (fail closed on malformed/mismatched files).
    Qwen4ExpertProfile loaded_profile{};
    Qwen4CheckpointFingerprint fingerprint{};
    bool have_fingerprint = false;
    if (!cli.expert_profile.empty() || !cli.expert_profile_out.empty())
    {
        if (is_mock)
        {
            // Mock checkpoints have no GGUF files; build a fingerprint from the
            // mock geometry/seed so profiles round-trip on fixtures. Explicit
            // profile files are not loaded against mocks (fail closed).
            if (!cli.expert_profile.empty())
            {
                std::fprintf(stderr, "--expert-profile requires --model (no file checkpoint to verify)\n");
                return 2;
            }
        }
        else
        {
            auto fp = qwen4_checkpoint_fingerprint(gguf);
            if (!fp.ok()) { return report(fp.status, "qwen4_checkpoint_fingerprint"); }
            fingerprint = *fp.value;
            have_fingerprint = true;
        }
    }
    bool profile_guided = false;
    if (!cli.expert_profile.empty())
    {
        luisa::filesystem::path profile_path;
        if (!luisa::path_from_narrow(cli.expert_profile, profile_path))
        {
            std::fprintf(stderr, "invalid --expert-profile path\n");
            return 2;
        }
        const bool profile_mtp = cli.mtp && model.has_mtp();
        auto lp = load_expert_profile(profile_path, geometry, profile_mtp, fingerprint);
        if (!lp.ok()) { return report(lp.status, "load_expert_profile"); }
        loaded_profile = std::move(*lp.value);
        info.options.weights.profile_hits = loaded_profile.hits;
        info.options.weights.profile_guided_residency = true;
        if (cli.dynamic_resident_ratio_set)
        {
            info.options.weights.dynamic_resident_ratio = cli.dynamic_resident_ratio;
        }
        profile_guided = true;
    }
    else if (cli.dynamic_resident_ratio_set)
    {
        info.options.weights.dynamic_resident_ratio = cli.dynamic_resident_ratio;
    }
    info.options.ngram.mode = cli.ngram_mode;
    info.options.ngram.ple_format = cli.ple_format;
    info.options.enable_mtp = cli.mtp;
    info.options.caps.enable_cuda_graphs = cli.cuda_graph;
    info.options.max_context = cli.max_context != 0u ? cli.max_context : (is_mock ? 128u : 2048u);
    info.norm_convention = Qwen4NormConvention::one_plus_w;
    info.kv_dtype = luisa::qwen::QwenKvDType::f32;
    info.max_prefill_chunk = std::max(64u, cli.draft_depth + 1u);
    info.qsa_query_chunk = info.max_prefill_chunk;
    info.bench_mode = cli.bench_mode;
    if (q8_requant_active)
    {
        // PR-2: loud warning only for the actual Q8-source opt-in conversion;
        // BF16/F32 conversion does not require --allow-requant.
        std::fprintf(stderr,
                     "WARNING: --allow-requant set: source Q8_0 checkpoint -> destination %s (group %u) "
                     "performs lossy dequantize + requantize; greedy token parity with Q8_0 is no longer "
                     "guaranteed (quality is reported separately).\n",
                     qwen4_weight_format_name(cli.weight_format).data(),
                     static_cast<unsigned>(info.options.weights.w4_group));
    }
    auto engine_r                        = is_mock ? Qwen4Engine::create_from_mock(device, stream, mock, info) : Qwen4Engine::create_from_gguf(device, stream, gguf, model, info);
    if (!engine_r.ok()) { return report(engine_r.status, "Qwen4Engine::create"); }
    auto engine = std::move(*engine_r.value);
    std::printf("engine: startup=%.1f ms jit=%.1f ms max_context=%u chunk=%u wave_experts=%u mtp=%d\n", engine->info().startup_ms, engine->info().jit_compile_ms, engine->info().max_context, engine->info().max_prefill_chunk, engine->info().max_wave_experts, engine->info().enable_mtp ? 1 : 0);

    // ---- 4. tokenizer -------------------------------------------------------------
    auto tok_r = is_mock ? Qwen4Tokenizer::create_mock(geometry, hash_params) : Qwen4Tokenizer::load_from_gguf(gguf.primary(), geometry, hash_params);
    if (!tok_r.ok()) { return report(tok_r.status, "Qwen4Tokenizer::create"); }
    auto &tokenizer = **tok_r.value;

    // ---- 5. prompt ------------------------------------------------------------------
    auto ids_r = tokenizer.chat_prompt_ids(cli.prompt, cli.effort);
    if (!ids_r.ok()) { return report(ids_r.status, "chat_prompt_ids"); }
    const auto &prompt_ids = *ids_r.value;
    std::printf("prompt: \"%s\" (effort=%s, %zu tokens)\n", escape_text(cli.prompt).c_str(), qwen4_reasoning_effort_name(cli.effort).data(), prompt_ids.size());
    if (prompt_ids.size() + cli.max_tokens > engine->max_context())
    {
        std::fprintf(stderr, "prompt (%zu) + max-tokens (%u) exceeds max-context (%u); raise --max-context\n", prompt_ids.size(), cli.max_tokens, engine->max_context());
        return 2;
    }

    // ---- 6. generation -----------------------------------------------------------------
    luisa::qwen::QwenSampleOptions sample;
    sample.temperature = cli.temperature;
    sample.top_k = cli.top_k;
    sample.top_p = cli.top_p;
    sample.min_p = 0.0f;
    sample.seed = cli.seed;

    luisa::vector<uint32_t> output;
    Qwen4MtpStats mtp_stats{};
    // Kept alive until after the memory report so vram_mtp_state is visible.
    Qwen4MtpExecutor::Ptr mtp_exec;
    luisa::Clock gen_clock;
    gen_clock.tic();
    if (!cli.mtp)
    {
        if (auto s = engine->reset(); !s.ok()) { return report(s, "engine reset"); }
        if (cli.temperature == 0.0f)
        {
            // PR-3B: greedy-only checked device argmax (8-byte result D2H).
            auto first = engine->prefill_greedy(prompt_ids);
            if (!first.ok()) { return report(first.status, "prefill_greedy"); }
            output.push_back(first.value->token_id);
            while (output.size() < cli.max_tokens && !tokenizer.is_stop_token(output.back()))
            {
                auto t = engine->decode_greedy(output.back());
                if (!t.ok()) { return report(t.status, "decode_greedy"); }
                output.push_back(t.value->token_id);
            }
        }
        else
        {
            luisa::vector<float> logits;
            if (auto s = engine->prefill(prompt_ids, &logits); !s.ok())
            {
                return report(s, "prefill");
            }
            auto next = engine->sample_next_token(logits, sample, 0u);
            if (!next.ok()) { return report(next.status, "sample"); }
            output.push_back(*next.value);
            uint64_t step = 1u;
            while (output.size() < cli.max_tokens && !tokenizer.is_stop_token(output.back()))
            {
                if (auto s = engine->decode(output.back(), &logits); !s.ok())
                {
                    return report(s, "decode");
                }
                auto t = engine->sample_next_token(logits, sample, step++);
                if (!t.ok()) { return report(t.status, "sample"); }
                output.push_back(*t.value);
            }
        }
    }
    else
    {
        Qwen4MtpConfig mtp_cfg;
        mtp_cfg.draft_depth = cli.draft_depth;
        mtp_cfg.sample_options = sample;
        auto exec_r = Qwen4MtpExecutor::create(*engine, mtp_cfg);
        if (!exec_r.ok()) { return report(exec_r.status, "Qwen4MtpExecutor::create"); }
        mtp_exec = std::move(*exec_r.value);
        auto &exec = *mtp_exec;
        uint32_t first = 0u;
        if (auto s = exec.prefill(prompt_ids, first); !s.ok())
        {
            return report(s, "mtp prefill");
        }
        output.push_back(first);
        while (output.size() < cli.max_tokens && !tokenizer.is_stop_token(output.back()))
        {
            auto r = exec.step_round();
            if (!r.ok()) { return report(r.status, "mtp step_round"); }
            for (const uint32_t t : r.value->emitted_tokens)
            {
                if (output.size() >= cli.max_tokens || tokenizer.is_stop_token(output.back()))
                {
                    break;
                }
                output.push_back(t);
            }
        }
        mtp_stats = exec.stats();
    }
    const double gen_ms = gen_clock.toc();

    // PR-9A: write the updated expert profile after a successful synchronized
    // run (atomic temp+rename; a failed run never reaches here and leaves the
    // previous profile untouched).
    if (!cli.expert_profile_out.empty() && engine->weights() != nullptr)
    {
        luisa::filesystem::path out_path;
        if (!luisa::path_from_narrow(cli.expert_profile_out, out_path))
        {
            std::fprintf(stderr, "invalid --expert-profile-out path\n");
            return 2;
        }
        // Merge the in-memory cumulative hits (this run) with any loaded profile.
        Qwen4ExpertProfile out_profile;
        {
            Qwen4CheckpointFingerprint fp{};
            if (!is_mock && have_fingerprint) { fp = fingerprint; }
            const bool profile_mtp = cli.mtp && (is_mock ? mock.has_mtp : model.has_mtp());
            auto empty = Qwen4ExpertProfile::make_empty(geometry, profile_mtp, fp);
            if (!empty.ok()) { return report(empty.status, "make_empty profile"); }
            out_profile = std::move(*empty.value);
            if (profile_guided && loaded_profile.hits.size() == out_profile.hits.size())
            {
                out_profile.hits = loaded_profile.hits;
            }
        }
        const auto counts = engine->weights()->expert_hit_counts();
        {
            // The store's canonical order is trunk layers then the MTP layer
            // (same as out_profile.hits); add this run's cumulative counts.
            const uint32_t group_count = geometry.num_layers + (geometry.has_mtp ? 1u : 0u);
            const uint64_t expected = static_cast<uint64_t>(group_count) * geometry.moe_num_experts;
            const uint64_t out_expected = static_cast<uint64_t>(geometry.num_layers + (out_profile.has_mtp ? 1u : 0u)) * geometry.moe_num_experts;
            for (uint64_t i = 0u; i < counts.size() && i < out_profile.hits.size(); ++i)
            {
                (void)expected;
                (void)out_expected;
                const auto v = out_profile.hits[static_cast<size_t>(i)];
                const auto add = counts[static_cast<size_t>(i)];
                out_profile.hits[static_cast<size_t>(i)] = (v > UINT64_MAX - add) ? UINT64_MAX : v + add;
            }
            out_profile.source_backend = backend;
            out_profile.source_weight_format = luisa::string{qwen4_weight_format_name(cli.weight_format)};
            out_profile.source_note = "example_qwen4";
        }
        if (auto s = save_expert_profile_atomic(out_path, out_profile); !s.ok())
        {
            return report(s, "save_expert_profile_atomic");
        }
        std::printf("expert profile: wrote %s\n", cli.expert_profile_out.c_str());
    }

    // ---- 7. report ------------------------------------------------------------------------
    luisa::string ids;
    for (size_t i = 0u; i < output.size(); ++i)
    {
        if (i != 0u) { ids += ","; }
        ids += std::to_string(output[i]).c_str();
    }
    std::printf("TOKENS: %s\n", ids.c_str());
    auto text = tokenizer.decode(output, /*skip_special_tokens=*/true);
    if (text.ok())
    {
        std::printf("TEXT: \"%s\"\n", escape_text(*text.value).c_str());
    }
    else
    {
        std::printf("TEXT: <decode failed: %s>\n", text.status.message.c_str());
    }
    const double tok_s = gen_ms > 0.0 ? 1000.0 * static_cast<double>(output.size()) / gen_ms : 0.0;
    std::printf("generated %zu tokens in %.1f ms (%.1f tok/s)\n", output.size(), gen_ms, tok_s);
    if (cli.mtp)
    {
        std::printf("MTP: rounds=%llu drafted=%llu accepted=%llu emitted=%llu "
                    "accept_rate=%.1f%% tokens/round=%.2f full_accept=%llu rollback=%llu\n",
                    static_cast<unsigned long long>(mtp_stats.rounds), static_cast<unsigned long long>(mtp_stats.total_drafted), static_cast<unsigned long long>(mtp_stats.total_accepted), static_cast<unsigned long long>(mtp_stats.total_emitted), 100.0 * mtp_stats.acceptance_rate(), mtp_stats.tokens_per_round(), static_cast<unsigned long long>(mtp_stats.full_accept_rounds), static_cast<unsigned long long>(mtp_stats.rollback_rounds));
        std::printf("MTP timing: draft=%.2f ms verify=%.2f ms rollback=%.2f ms\n", mtp_stats.total_draft_ms, mtp_stats.total_verify_ms, mtp_stats.total_rollback_ms);
    }
    const auto mem = engine->memory_snapshot();
    const uint64_t offload_logical_pool_bytes = engine->weights()->offload_logical_bytes();
    std::printf("memory: vram_total=%.1f MiB (persistent=%.1f offload_resident=%.1f "
                "qsa_kv=%.1f gdn=%.1f ple=%.1f act=%.1f mtp_state=%.1f) host_table=%.1f MiB\n",
                mem.vram_total_tracked / 1048576.0, mem.vram_persistent_weights / 1048576.0, mem.vram_offload_resident / 1048576.0, mem.vram_qsa_kv_committed / 1048576.0, mem.vram_gdn_state / 1048576.0, mem.vram_ple_state / 1048576.0, mem.vram_activations / 1048576.0, mem.vram_mtp_state / 1048576.0, mem.host_ngram_table / 1048576.0);
    // PR-1B: host_offload_weights is retained host offload bytes (eager/factory
    // payload + idle pool + detached in-flight payload); the logical virtual
    // pool size is a separate metadata-only value (never a host RAM gauge).
    std::printf("memory_host: offload_retained=%.1f MiB offload_logical_pool=%.1f MiB\n",
                mem.host_offload_weights / 1048576.0, offload_logical_pool_bytes / 1048576.0);

    // ---- 8. benchmark export (Rule 5) --------------------------------------------------------
    if (!cli.bench_out.empty())
    {
#if QWEN4_ENABLE_BENCHMARK
        luisa::filesystem::path out_dir;
        if (!luisa::path_from_narrow(cli.bench_out, out_dir))
        {
            std::fprintf(stderr, "invalid --bench-out path\n");
            return 2;
        }
        luisa::unordered_map<luisa::string, luisa::string> metadata;
        metadata.emplace("backend", backend);
        metadata.emplace("kernel_mode", luisa::string{qwen4_kernel_mode_name(cli.kernel_mode)});
        metadata.emplace("ngram_mode", luisa::string{qwen4_ngram_mode_name(cli.ngram_mode)});
        metadata.emplace("weight_format", luisa::string{ qwen4_weight_format_name(cli.weight_format) });
        metadata.emplace("allow_requant", cli.allow_requant ? "true" : "false");
    metadata.emplace("graph_requested", cli.cuda_graph ? "true" : "false");
    metadata.emplace("graph_replay", engine->graph_replay_active() ? "true" : "false");
    metadata.emplace("graph_segments", std::to_string(engine->last_forward_graph_segments()).c_str());
    metadata.emplace("graph_reason", engine->graph_reason().c_str());
        metadata.emplace("weight_w4_group", std::to_string(info.options.weights.w4_group).c_str());
        metadata.emplace("requant_source_format", checkpoint_source_format);
        metadata.emplace("requant_active", q8_requant_active ? "true" : "false");
        metadata.emplace("requant_destination_format", luisa::string{ qwen4_weight_format_name(cli.weight_format) });
        metadata.emplace("requant_destination_group", std::to_string(info.options.weights.w4_group).c_str());
        metadata.emplace("ple_format", luisa::string{qwen4_ple_format_name(cli.ple_format)});
        metadata.emplace("enable_mtp", cli.mtp ? "true" : "false");
        metadata.emplace("draft_depth", std::to_string(cli.draft_depth).c_str());
        metadata.emplace("max_context", std::to_string(engine->max_context()).c_str());
        metadata.emplace("checkpoint", is_mock ? (cli.mock_stress ? "mock_offload_stress" : "mock_small") : cli.model_path);
        metadata.emplace("generated_tokens", std::to_string(output.size()).c_str());
        metadata.emplace("temperature", std::to_string(cli.temperature).c_str());
        metadata.emplace("seed", std::to_string(cli.seed).c_str());
        metadata.emplace("offload_logical_pool_mib", std::to_string(static_cast<double>(offload_logical_pool_bytes) / 1048576.0).c_str());
        metadata.emplace("host_offload_retained_mib", std::to_string(static_cast<double>(mem.host_offload_weights) / 1048576.0).c_str());
        if (auto s = engine->bench_context().export_all(out_dir, metadata); !s.ok())
        {
            return report(s, "bench export_all");
        }
        std::printf("benchmark: exported steps.csv kernels.csv memory.csv summary.json "
                    "trace.json to %s\n",
                    cli.bench_out.c_str());
        std::printf("%s\n", engine->bench_context().format_console_summary().c_str());
#else
        std::printf("benchmark: this binary was built with QWEN4_ENABLE_BENCHMARK=0; "
                    "--bench-out is a no-op (rebuild with gallery_enable_qwen4_benchmark=y "
                    "for steps/kernels/memory/summary/trace exports). Throughput and the "
                    "memory snapshot above remain available.\n");
#endif
    }
    return 0;
}

}// namespace

int main(int argc, char** argv)
{
    Cli cli;
    if (!parse_cli(argc, argv, cli))
    {
        print_usage(argv[0]);
        return 2;
    }
    if (cli.help)
    {
        print_usage(argv[0]);
        return 0;
    }
    if (cli.list_modes)
    {
        print_modes();
        return 0;
    }
    return run_inference(cli, argc, argv);
}
