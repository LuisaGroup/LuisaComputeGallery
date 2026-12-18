// Test for src/qwen/qwen4/qwen4_benchmark.{h,cpp} with QWEN4_ENABLE_BENCHMARK == 1.
//
// This target compiles ../../src/qwen/qwen4/qwen4_benchmark.cpp directly with
// QWEN4_ENABLE_BENCHMARK=1 (see tests/xmake.lua & tests/CMakeLists.txt), so the
// full profiler is exercised even in a default gallery build where
// lc-example-qwen4 itself stays at QWEN4_ENABLE_BENCHMARK=0.
//
// Covers every QWEN4_BENCH_* macro, the honest-timing rule (async_phase leaves
// gpu_ms == 0 and submit_sync_ms == 0; sync_per_kernel commits+synchronizes and
// labels reports "sync_per_kernel_host_wall"), the console roofline summary,
// the CSV/JSON/Chrome-Trace exporters (validated by parsing them back with
// yyjson), and the Windows process-memory query. Host-only except for the two
// explicitly device-gated sync_per_kernel sections, which probe
// cuda/dx/vk/fallback and skip cleanly when no backend exists.

#include "ut/ut.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include <luisa/core/stl/filesystem.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <yyjson.h>

#include "inference/common/command_batch.h"
#include "inference/common/host_core.h"
#include "inference/qwen4/qwen4_benchmark.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace boost::ut;
using namespace boost::ut::literals;

static_assert(QWEN4_ENABLE_BENCHMARK == 1, "test_qwen4_benchmark_on must compile with the benchmark on");
static_assert(sizeof(Qwen4MemSnapshot) == 20u * sizeof(uint64_t));

namespace {

luisa::string g_exe_path;

// Default capacities must match Plan 05 exactly.
static_assert(Qwen4BenchCapacities{}.kernel_samples == 65536u);
static_assert(Qwen4BenchCapacities{}.host_samples == 65536u);
static_assert(Qwen4BenchCapacities{}.phase_samples == 4096u);
static_assert(Qwen4BenchCapacities{}.mem_samples == 4096u);
static_assert(Qwen4BenchCapacities{}.offload_samples == 8192u);
static_assert(Qwen4BenchCapacities{}.fiber_samples == 4096u);
static_assert(Qwen4BenchCapacities{}.mtp_samples == 4096u);

[[nodiscard]] Qwen4BenchCapacities small_caps() noexcept {
    Qwen4BenchCapacities caps;
    caps.kernel_samples  = 64u;
    caps.host_samples    = 64u;
    caps.phase_samples   = 32u;
    caps.mem_samples     = 32u;
    caps.offload_samples = 32u;
    caps.fiber_samples   = 32u;
    caps.mtp_samples     = 32u;
    return caps;
}

struct ProbeDevice {
    compute::Context ctx;
    compute::Device  dev;
    compute::Stream  stream;
    luisa::string    backend;
    ProbeDevice() : ctx{g_exe_path} {
        const auto installed = ctx.installed_backends();
        for (const char *want : {"cuda", "dx", "vk", "fallback"}) {
            bool found = false;
            for (const auto &name : installed) {
                if (name == want) {
                    found = true;
                    break;
                }
            }
            if (!found) { continue; }
            dev = ctx.create_device(want);
            if (dev) {
                backend = want;
                break;
            }
        }
        if (dev) { stream = dev.create_stream(); }
    }
    [[nodiscard]] bool ok() const noexcept { return static_cast<bool>(dev); }
};

[[nodiscard]] bool device_or_skip(const ProbeDevice &dc, const char *what) {
    if (dc.ok()) { return true; }
    std::printf("[skip] %s: no compute backend available on this machine\n", what);
    return false;
}

[[nodiscard]] luisa::string read_file(const luisa::filesystem::path &path) {
    std::ifstream in{path, std::ios::binary};
    std::ostringstream ss;
    ss << in.rdbuf();
    return luisa::string{ss.str().c_str()};
}

[[nodiscard]] bool file_nonempty(const luisa::filesystem::path &path) {
    std::error_code ec;
    const auto      size = luisa::filesystem::file_size(path, ec);
    return !ec && size > 0u;
}

// Drives one of every sample type through the context so the summary/exporters
// have every section populated.
void populate_all(Qwen4BenchContext &ctx) {
    QWEN4_BENCH_INIT_CTX(ctx, Qwen4BenchTimingMode::async_phase, small_caps());
    QWEN4_BENCH_PHASE_BEGIN(ctx, Qwen4BenchPhase::startup, 0u, 0u);
    {
        QWEN4_BENCH_HOST_SCOPE(ctx, "gguf.open_validate", kQwen4BenchGlobalLayer);
    }
    QWEN4_BENCH_PHASE_END(ctx);

    QWEN4_BENCH_PHASE_BEGIN(ctx, Qwen4BenchPhase::prefill, 0u, 128u);
    compute::Stream      null_stream; // async mode never touches it
    compute::CommandList cmdlist;
    Status               status{};
    QWEN4_BENCH_GPU_CALL(ctx, null_stream, cmdlist, "embed.replicate4", kQwen4BenchGlobalLayer,
                         8192u, 8192u * 2u, status, Status::success());
    expect(status.ok());
    QWEN4_BENCH_GPU_CALL(ctx, null_stream, cmdlist, "gdn.recurrence", 7u, 100000u, 4096u, status,
                         Status::success());
    expect(status.ok());
    QWEN4_BENCH_GPU_CALL(ctx, null_stream, cmdlist, "gdn.recurrence", 7u, 100000u, 4096u, status,
                         Status::success());
    expect(status.ok());
    QWEN4_BENCH_FIBER_SAMPLE(ctx, "ngram.lookup", 128u, 2048u, 4u, 1.5, 45.0, 2.5, 1.0, 128u * 8192u,
                             100u, 16u);
    QWEN4_BENCH_OFFLOAD_SAMPLE(ctx, 12u, false, 0u, 300u, 100u, 12u, 123456789u, 45.0);
    QWEN4_BENCH_OFFLOAD_SAMPLE(ctx, 13u, false, 1u, 50u, 50u, 4u, 8192u, 5.0);
    Qwen4MemSnapshot snapshot{};
    snapshot.vram_persistent_weights = 100u << 20;
    snapshot.vram_offload_resident   = 200u << 20;
    snapshot.vram_offload_free_heaps = 8u << 20;
    snapshot.vram_qsa_kv_committed   = 64u << 20;
    snapshot.vram_gdn_state          = 60u << 20;
    snapshot.vram_total_tracked      = 400u << 20;
    snapshot.host_offload_weights    = 512u << 20;
    snapshot.host_ngram_table        = 900u << 20;
    QWEN4_BENCH_MEM_SAMPLE(ctx, "post-prefill", kQwen4BenchGlobalLayer, snapshot);
    QWEN4_BENCH_PHASE_END(ctx);

    QWEN4_BENCH_PHASE_BEGIN(ctx, Qwen4BenchPhase::decode, 0u, 1u);
    QWEN4_BENCH_HOST_SCOPE(ctx, "router.decode", 3u);
    QWEN4_BENCH_GPU_CALL(ctx, null_stream, cmdlist, "moe.expert_swiglu", 3u, 50000u, 2048u, status,
                         Status::success());
    expect(status.ok());
    QWEN4_BENCH_MTP_ROUND(ctx, 0u, 3u, 2u, 1.25, 4.5, 0.5);
    QWEN4_BENCH_MTP_ROUND(ctx, 1u, 3u, 3u, 1.0, 4.0, 0.25);
    snapshot.vram_total_tracked = 420u << 20;
    QWEN4_BENCH_MEM_SAMPLE(ctx, "decode-step-1", kQwen4BenchGlobalLayer, snapshot);
    QWEN4_BENCH_PHASE_END(ctx);
    (void)null_stream;
    (void)cmdlist;
}

void reg_enum_names_and_parse() {
    "enum_names_and_parse"_test = [] {
        expect(luisa::string_view{qwen4_bench_timing_mode_name(Qwen4BenchTimingMode::async_phase)} ==
               "async_phase");
        expect(luisa::string_view{qwen4_bench_timing_mode_name(Qwen4BenchTimingMode::sync_per_kernel)} ==
               "sync_per_kernel");
        expect(luisa::string_view{qwen4_bench_timing_mode_report_name(Qwen4BenchTimingMode::sync_per_kernel)} ==
               "sync_per_kernel_host_wall");
        expect(luisa::string_view{qwen4_bench_phase_name(Qwen4BenchPhase::mtp_rollback)} ==
               "mtp_rollback");
        Qwen4BenchTimingMode mode = Qwen4BenchTimingMode::sync_per_kernel;
        expect(parse_qwen4_bench_timing_mode("async", mode));
        expect(mode == Qwen4BenchTimingMode::async_phase);
        expect(parse_qwen4_bench_timing_mode("sync-kernel", mode));
        expect(mode == Qwen4BenchTimingMode::sync_per_kernel);
        expect(!parse_qwen4_bench_timing_mode("nonsense", mode));
        expect(mode == Qwen4BenchTimingMode::sync_per_kernel);
    };
}

void reg_process_memory_query() {
    "process_memory_query"_test = [] {
        uint64_t rss = 0u, peak = 0u;
#if defined(_WIN32)
        expect(qwen4_query_process_memory(rss, peak));
        expect(rss > 0u);
        expect(peak >= rss);
#else
        expect(!qwen4_query_process_memory(rss, peak));
#endif
    };
}

void reg_declare_init_and_phases() {
    "declare_init_and_phases"_test = [] {
        struct EngineLike {
            QWEN4_BENCH_DECLARE_CTX(bench);
            uint64_t payload{0};
        };
        EngineLike engine{};
        expect(engine.bench.mode() == Qwen4BenchTimingMode::async_phase); // inert default
        expect(engine.bench.phase_sample_count() == 0u);
        QWEN4_BENCH_INIT_CTX(engine.bench, Qwen4BenchTimingMode::sync_per_kernel, small_caps());
        expect(engine.bench.mode() == Qwen4BenchTimingMode::sync_per_kernel);
        expect(engine.bench.phase_sample_count() == 0u);

        QWEN4_BENCH_PHASE_BEGIN(engine.bench, Qwen4BenchPhase::prefill, 0u, 128u);
        QWEN4_BENCH_PHASE_END(engine.bench);
        // begin_phase auto-ends a still-open phase.
        QWEN4_BENCH_PHASE_BEGIN(engine.bench, Qwen4BenchPhase::decode, 1u, 1u);
        QWEN4_BENCH_PHASE_BEGIN(engine.bench, Qwen4BenchPhase::decode, 2u, 1u);
        QWEN4_BENCH_PHASE_END(engine.bench);
        QWEN4_BENCH_PHASE_END(engine.bench); // no-op when nothing is open

        const auto phases = engine.bench.phase_samples();
        expect(phases.size() == 3u);
        expect(phases[0].phase == Qwen4BenchPhase::prefill);
        expect(phases[0].step == 0u);
        expect(phases[0].token_count == 128u);
        expect(phases[0].wall_ms >= 0.0);
        expect(phases[1].phase == Qwen4BenchPhase::decode);
        expect(phases[1].step == 1u);
        expect(phases[2].step == 2u);
    };
}

void reg_host_scope() {
    "host_scope"_test = [] {
        Qwen4BenchContext ctx;
        QWEN4_BENCH_INIT_CTX(ctx, Qwen4BenchTimingMode::async_phase, small_caps());
        {
            QWEN4_BENCH_HOST_SCOPE(ctx, "expert_wave_plan", 12u);
        }
        {
            QWEN4_BENCH_HOST_SCOPE(ctx, "tokenizer", kQwen4BenchGlobalLayer);
        }
        const auto host = ctx.host_samples();
        expect(host.size() == 2u);
        expect(luisa::string_view{host[0].tag} == "expert_wave_plan");
        expect(host[0].layer == 12u);
        expect(host[0].duration_ms >= 0.0);
        expect(luisa::string_view{host[1].tag} == "tokenizer");
        expect(host[1].layer == kQwen4BenchGlobalLayer);
    };
}

void reg_fiber_offload_mtp_samples() {
    "fiber_offload_mtp_samples"_test = [] {
        Qwen4BenchContext ctx;
        QWEN4_BENCH_INIT_CTX(ctx, Qwen4BenchTimingMode::async_phase, small_caps());
        QWEN4_BENCH_FIBER_SAMPLE(ctx, "ngram.lookup", 64u, 1024u, 8u, 0.5, 20.0, 1.0, 0.25,
                                 64u * 8192u, 42u, 7u);
        QWEN4_BENCH_OFFLOAD_SAMPLE(ctx, 5u, true, 2u, 30u, 10u, 3u, 4096u, 2.5);
        QWEN4_BENCH_MTP_ROUND(ctx, 9u, 4u, 3u, 1.0, 2.0, 0.5);

        const auto fiber = ctx.fiber_samples();
        expect(fiber.size() == 1u);
        expect(luisa::string_view{fiber[0].tag} == "ngram.lookup");
        expect(fiber[0].token_count == 64u);
        expect(fiber[0].row_count == 1024u);
        expect(fiber[0].worker_count == 8u);
        expect(fiber[0].hash_ms == 0.5);
        expect(fiber[0].fiber_wall_ms == 20.0);
        expect(fiber[0].wait_stall_ms == 1.0);
        expect(fiber[0].upload_ms == 0.25);
        expect(fiber[0].h2d_bytes == 64u * 8192u);
        expect(fiber[0].cache_hits == 42u);
        expect(fiber[0].dedup_saved == 7u);

        const auto offload = ctx.offload_samples();
        expect(offload.size() == 1u);
        expect(offload[0].layer == 5u);
        expect(offload[0].is_mtp);
        expect(offload[0].wave_idx == 2u);
        expect(offload[0].hits == 30u);
        expect(offload[0].misses == 10u);
        expect(offload[0].evictions == 3u);
        expect(offload[0].upload_bytes == 4096u);
        expect(offload[0].prepare_ms == 2.5);

        const auto mtp = ctx.mtp_samples();
        expect(mtp.size() == 1u);
        expect(mtp[0].round_idx == 9u);
        expect(mtp[0].draft_depth == 4u);
        expect(mtp[0].accepted == 3u);
        expect(mtp[0].draft_ms == 1.0);
        expect(mtp[0].verify_ms == 2.0);
        expect(mtp[0].rollback_ms == 0.5);
    };
}

void reg_mem_sample() {
    "mem_sample"_test = [] {
        Qwen4BenchContext ctx;
        QWEN4_BENCH_INIT_CTX(ctx, Qwen4BenchTimingMode::async_phase, small_caps());
        Qwen4MemSnapshot first{};
        first.vram_total_tracked = 100u;
        QWEN4_BENCH_MEM_SAMPLE(ctx, "startup", kQwen4BenchGlobalLayer, first);
        Qwen4MemSnapshot second{};
        second.vram_total_tracked = 50u; // lower: peak must stay at the high-water mark
        QWEN4_BENCH_MEM_SAMPLE(ctx, "decode", 9u, second);
        Qwen4MemSnapshot third{};
        third.vram_total_tracked = 250u; // new high-water mark
        QWEN4_BENCH_MEM_SAMPLE(ctx, "peak", 9u, third);

        const auto mem = ctx.mem_samples();
        expect(mem.size() == 3u);
        expect(luisa::string_view{mem[0].tag} == "startup");
        expect(mem[0].snapshot.vram_peak_tracked == 100u);
        expect(mem[1].snapshot.vram_peak_tracked == 100u); // high-water kept
        expect(mem[1].layer == 9u);
        expect(mem[2].snapshot.vram_peak_tracked == 250u);
#if defined(_WIN32)
        // The OS counters are auto-filled when the caller leaves them 0.
        expect(mem[0].snapshot.host_process_rss > 0u);
        expect(mem[0].snapshot.host_peak_rss >= mem[0].snapshot.host_process_rss);
#endif
        // A caller-provided RSS is never overwritten.
        Qwen4MemSnapshot own{};
        own.host_process_rss = 123u;
        own.host_peak_rss    = 456u;
        QWEN4_BENCH_MEM_SAMPLE(ctx, "own", 0u, own);
        const auto mem2 = ctx.mem_samples();
        expect(mem2.back().snapshot.host_process_rss == 123u);
        expect(mem2.back().snapshot.host_peak_rss == 456u);
    };
}

void reg_gpu_call_async_honest_timing() {
    "gpu_call_async_honest_timing"_test = [] {
        Qwen4BenchContext ctx;
        QWEN4_BENCH_INIT_CTX(ctx, Qwen4BenchTimingMode::async_phase, small_caps());
        compute::Stream      null_stream; // async mode must never touch it
        compute::CommandList cmdlist;     // async mode must never commit it
        Status               status{};
        QWEN4_BENCH_GPU_CALL(ctx, null_stream, cmdlist, "gdn.recurrence", 7u, 1000u, 4096u, status,
                             Status::success());
        expect(status.ok());
        QWEN4_BENCH_GPU_CALL(ctx, null_stream, cmdlist, "qsa.indexer", 3u, 2000u, 8192u, status,
                             Status::error(StatusCode::invalid_argument, "boom"));
        expect(!status.ok());
        expect(status.code == StatusCode::invalid_argument);

        const auto kernels = ctx.kernel_samples();
        expect(kernels.size() == 2u);
        expect(luisa::string_view{kernels[0].tag} == "gdn.recurrence");
        expect(kernels[0].layer == 7u);
        expect(kernels[0].flops == 1000u);
        expect(kernels[0].bytes == 4096u);
        expect(kernels[0].record_ms >= 0.0);
        // The honest-timing rule: no per-kernel sync bubbles, no mislabeled time.
        expect(kernels[0].gpu_ms == 0.0);
        expect(kernels[0].submit_sync_ms == 0.0);
        expect(kernels[0].mode == Qwen4BenchTimingMode::async_phase);
        expect(kernels[1].gpu_ms == 0.0);
        expect(kernels[1].submit_sync_ms == 0.0);
    };
}

void reg_gpu_dispatch_async() {
    "gpu_dispatch_async"_test = [] {
        Qwen4BenchContext ctx;
        QWEN4_BENCH_INIT_CTX(ctx, Qwen4BenchTimingMode::async_phase, small_caps());
        compute::Stream  null_stream;
        QwenCommandBatch batch{null_stream};
        QWEN4_BENCH_GPU_DISPATCH(ctx, batch, "embed.replicate4", kQwen4BenchGlobalLayer, 8192u,
                                 16384u,
                                 luisa::make_unique<compute::BufferCopyCommand>(0u, 0u, 0u, 0u, 512u));
        expect(!batch.empty()); // async mode does NOT flush the batch
        const auto kernels = ctx.kernel_samples();
        expect(kernels.size() == 1u);
        expect(luisa::string_view{kernels[0].tag} == "embed.replicate4");
        expect(kernels[0].gpu_ms == 0.0);
        expect(kernels[0].submit_sync_ms == 0.0);
        batch.clear(); // drop the fake command without committing (null stream)
        (void)null_stream;
    };
}

void reg_ring_overflow() {
    "ring_overflow"_test = [] {
        Qwen4BenchContext ctx;
        Qwen4BenchCapacities caps = small_caps();
        caps.kernel_samples = 4u;
        QWEN4_BENCH_INIT_CTX(ctx, Qwen4BenchTimingMode::async_phase, caps);
        compute::Stream      null_stream;
        compute::CommandList cmdlist;
        Status               status{};
        for (uint32_t i = 0u; i < 6u; ++i) {
            QWEN4_BENCH_GPU_CALL(ctx, null_stream, cmdlist, "op", i, 0u, 0u, status,
                                 Status::success());
            expect(status.ok());
        }
        expect(ctx.kernel_sample_count() == 6u); // every sample counted...
        const auto kernels = ctx.kernel_samples();
        expect(kernels.size() == 4u); // ...but the ring keeps only the newest 4
        expect(kernels[0].layer == 2u);
        expect(kernels[3].layer == 5u);
        expect(kernels[0].ordinal == 2u);
    };
}

void reg_console_summary() {
    "console_summary"_test = [] {
        Qwen4BenchContext ctx;
        populate_all(ctx);
        const luisa::string summary = ctx.format_console_summary();
        expect(summary.find("Qwen4 Benchmark Summary") != luisa::string::npos);
        expect(summary.find("timing_mode: async_phase") != luisa::string::npos);
        expect(summary.find("Phase wall times") != luisa::string::npos);
        expect(summary.find("prefill") != luisa::string::npos);
        expect(summary.find("decode") != luisa::string::npos);
        expect(summary.find("Top-15 bottlenecks") != luisa::string::npos);
        expect(summary.find("gdn.recurrence") != luisa::string::npos);
        expect(summary.find("moe.expert_swiglu") != luisa::string::npos);
        expect(summary.find("MoE weight offload") != luisa::string::npos);
        expect(summary.find("hit_rate=70") != luisa::string::npos); // 350/500
        expect(summary.find("PCIe H2D upload=") != luisa::string::npos);
        expect(summary.find("N-gram host-fiber overlap") != luisa::string::npos);
        expect(summary.find("wait_stall=") != luisa::string::npos);
        expect(summary.find("MTP speculative decoding") != luisa::string::npos);
        expect(summary.find("acceptance=") != luisa::string::npos);
        expect(summary.find("tokens/round=") != luisa::string::npos);
        expect(summary.find("Memory breakdown") != luisa::string::npos);
        expect(summary.find("VRAM total_tracked") != luisa::string::npos);
        expect(summary.find("VRAM offload_free_heaps") != luisa::string::npos);
        expect(summary.find("Host process_rss") != luisa::string::npos);
        // The summary must be printable (used by the engine's atexit report).
        std::printf("%s\n", summary.c_str());
    };
}

void reg_sync_per_kernel_device() {
    "sync_per_kernel_device"_test = [] {
        ProbeDevice dc;
        if (!device_or_skip(dc, "sync_per_kernel device sections")) { return; }
        auto src = dc.dev.create_buffer<uint32_t>(64u);
        auto dst = dc.dev.create_buffer<uint32_t>(64u);
        expect(static_cast<bool>(src));
        expect(static_cast<bool>(dst));

        // async_phase: records but NEVER commits/synchronizes.
        Qwen4BenchContext ctx_async;
        QWEN4_BENCH_INIT_CTX(ctx_async, Qwen4BenchTimingMode::async_phase, small_caps());
        compute::CommandList cmdlist_async;
        Status               status{};
        QWEN4_BENCH_GPU_CALL(ctx_async, dc.stream, cmdlist_async, "buffer.copy", 2u, 0u, 256u,
                             status, (cmdlist_async << src.view().copy_to(dst.view()),
                                      Status::success()));
        expect(status.ok());
        expect(!cmdlist_async.empty()); // not committed in async mode
        auto kernels = ctx_async.kernel_samples();
        expect(kernels.size() == 1u);
        expect(kernels[0].gpu_ms == 0.0);
        expect(kernels[0].submit_sync_ms == 0.0);
        cmdlist_async.clear(); // drop without committing

        // sync_per_kernel: commits the cmdlist on the stream and synchronizes.
        Qwen4BenchContext ctx_sync;
        QWEN4_BENCH_INIT_CTX(ctx_sync, Qwen4BenchTimingMode::sync_per_kernel, small_caps());
        compute::CommandList cmdlist_sync;
        QWEN4_BENCH_GPU_CALL(ctx_sync, dc.stream, cmdlist_sync, "buffer.copy", 2u, 0u, 256u, status,
                             (cmdlist_sync << src.view().copy_to(dst.view()), Status::success()));
        expect(status.ok());
        expect(cmdlist_sync.empty()); // committed by the profiler
        kernels = ctx_sync.kernel_samples();
        expect(kernels.size() == 1u);
        expect(kernels[0].mode == Qwen4BenchTimingMode::sync_per_kernel);
        expect(kernels[0].gpu_ms == 0.0); // a host wall interval is never GPU time
        expect(kernels[0].submit_sync_ms > 0.0);

        // QWEN4_BENCH_GPU_DISPATCH flushes the QwenCommandBatch in sync mode...
        QwenCommandBatch batch_sync{dc.stream};
        QWEN4_BENCH_GPU_DISPATCH(ctx_sync, batch_sync, "buffer.copy.batch", 4u, 0u, 256u,
                                 src.view().copy_to(dst.view()));
        expect(batch_sync.empty());
        kernels = ctx_sync.kernel_samples();
        expect(kernels.size() == 2u);
        expect(luisa::string_view{kernels[1].tag} == "buffer.copy.batch");
        expect(kernels[1].submit_sync_ms > 0.0);

        // ...and leaves it pending in async mode.
        QwenCommandBatch batch_async{dc.stream};
        QWEN4_BENCH_GPU_DISPATCH(ctx_async, batch_async, "buffer.copy.batch", 4u, 0u, 256u,
                                 src.view().copy_to(dst.view()));
        expect(!batch_async.empty());
        batch_async.clear();
    };
}

void reg_export_all_and_json() {
    "export_all_and_json"_test = [] {
        Qwen4BenchContext ctx;
        populate_all(ctx);

        const auto out_dir = luisa::filesystem::temp_directory_path() / "luisa_qwen4_bench_ut";
        std::error_code ec;
        luisa::filesystem::remove_all(out_dir, ec);

        luisa::unordered_map<luisa::string, luisa::string> metadata;
        metadata.emplace("backend", "mock");
        metadata.emplace("kernel_mode", "dsl");
        metadata.emplace("ngram_mode", "host_fiber");
metadata.emplace("weight_format", "bf16");
      metadata.emplace("enable_mtp", "true");
      metadata.emplace("offload_logical_pool_mib", "43520.5");
      const Status status = ctx.export_all(out_dir, metadata);
        expect(status.ok());

        const auto steps_path   = out_dir / "steps.csv";
        const auto kernels_path = out_dir / "kernels.csv";
        const auto memory_path  = out_dir / "memory.csv";
        const auto summary_path = out_dir / "summary.json";
        const auto trace_path   = out_dir / "trace.json";
        expect(file_nonempty(steps_path));
        expect(file_nonempty(kernels_path));
        expect(file_nonempty(memory_path));
        expect(file_nonempty(summary_path));
        expect(file_nonempty(trace_path));

        // CSV headers.
        const auto steps_csv = read_file(steps_path);
        expect(steps_csv.find("ordinal,step,phase,token_count,start_ms,wall_ms,tokens_per_sec") !=
               luisa::string::npos);
        expect(steps_csv.find("prefill") != luisa::string::npos);
        const auto kernels_csv = read_file(kernels_path);
        expect(kernels_csv.find("record_ms,gpu_ms,submit_sync_ms") != luisa::string::npos);
        expect(kernels_csv.find("gdn.recurrence") != luisa::string::npos);
        const auto memory_csv = read_file(memory_path);
        expect(memory_csv.find("vram_persistent_weights") != luisa::string::npos);
        expect(memory_csv.find("host_peak_rss") != luisa::string::npos);
        expect(memory_csv.find("post-prefill") != luisa::string::npos);

        // summary.json parses cleanly and carries the honest timing label.
        const auto summary_text = read_file(summary_path);
        yyjson_doc *summary_doc = yyjson_read(summary_text.data(), summary_text.size(), 0u);
        expect(summary_doc != nullptr);
        if (summary_doc != nullptr) {
            yyjson_val *root = yyjson_doc_get_root(summary_doc);
            expect(root != nullptr);
            yyjson_val *timing_mode = yyjson_obj_get(root, "timing_mode");
            expect(timing_mode != nullptr);
            expect(luisa::string_view{yyjson_get_str(timing_mode)} == "async_phase");
            yyjson_val *meta = yyjson_obj_get(root, "metadata");
            expect(meta != nullptr);
yyjson_val *backend = yyjson_obj_get(meta, "backend");
            expect(backend != nullptr);
            expect(luisa::string_view{yyjson_get_str(backend)} == "mock");
            // PR-1B: the logical virtual offload pool size is metadata only (no
            // 21st Qwen4MemSnapshot field); host_offload_weights stays a 20-field
            // POD member.
            yyjson_val *pool_meta = yyjson_obj_get(meta, "offload_logical_pool_mib");
            expect(pool_meta != nullptr && luisa::string_view{yyjson_get_str(pool_meta)} == "43520.5");
            yyjson_val *memory0 = yyjson_obj_get(root, "memory");
            yyjson_val *host_weights0 = memory0 != nullptr ? yyjson_obj_get(memory0, "host_offload_weights") : nullptr;
            expect(host_weights0 != nullptr && yyjson_get_uint(host_weights0) == (512u << 20));
            yyjson_val *counts = yyjson_obj_get(root, "counts");
            expect(counts != nullptr);
            expect(yyjson_get_uint(yyjson_obj_get(counts, "kernels")) == 4u);
            expect(yyjson_get_uint(yyjson_obj_get(counts, "mtp_rounds")) == 2u);
            yyjson_val *top = yyjson_obj_get(root, "top_kernels");
            expect(top != nullptr);
            expect(yyjson_arr_size(top) >= 1u);
            yyjson_val *offload = yyjson_obj_get(root, "offload");
            expect(offload != nullptr);
            expect(yyjson_get_uint(yyjson_obj_get(offload, "hits")) == 350u);
            expect(yyjson_get_real(yyjson_obj_get(offload, "hit_rate")) == 0.7);
            yyjson_val *fiber = yyjson_obj_get(root, "fiber");
            expect(fiber != nullptr);
            expect(yyjson_get_uint(yyjson_obj_get(fiber, "lookups")) == 1u);
            yyjson_val *mtp = yyjson_obj_get(root, "mtp");
            expect(mtp != nullptr);
            expect(yyjson_get_uint(yyjson_obj_get(mtp, "accepted")) == 5u);
            expect(yyjson_get_real(yyjson_obj_get(mtp, "tokens_per_round")) == 3.5);
            yyjson_val *memory = yyjson_obj_get(root, "memory");
            expect(memory != nullptr);
            expect(yyjson_get_uint(yyjson_obj_get(memory, "vram_total_tracked")) ==
                   (420u << 20));
            yyjson_doc_free(summary_doc);
        }

        // trace.json parses cleanly with the Plan 05 track layout.
        const auto  trace_text = read_file(trace_path);
        yyjson_doc *trace_doc  = yyjson_read(trace_text.data(), trace_text.size(), 0u);
        expect(trace_doc != nullptr);
        if (trace_doc != nullptr) {
            yyjson_val *root   = yyjson_doc_get_root(trace_doc);
            yyjson_val *events = yyjson_obj_get(root, "traceEvents");
            expect(events != nullptr);
            bool saw_track0 = false, saw_track1 = false, saw_track2 = false;
            bool saw_x0 = false, saw_x1 = false, saw_x2 = false;
            bool saw_vram_counter = false, saw_hitrate_counter = false, saw_rss_counter = false;
            yyjson_arr_iter it;
            yyjson_arr_iter_init(events, &it);
            while (yyjson_val *event = yyjson_arr_iter_next(&it)) {
                yyjson_val *ph = yyjson_obj_get(event, "ph");
                if (ph == nullptr) { continue; }
                const char *ph_str = yyjson_get_str(ph);
                yyjson_val *tid_val = yyjson_obj_get(event, "tid");
                const uint64_t tid = tid_val != nullptr ? yyjson_get_uint(tid_val) : 999u;
                if (std::strcmp(ph_str, "M") == 0) {
                    yyjson_val *args = yyjson_obj_get(event, "args");
                    yyjson_val *name = args != nullptr ? yyjson_obj_get(args, "name") : nullptr;
                    if (name == nullptr) { continue; }
                    const char *track = yyjson_get_str(name);
                    if (std::strcmp(track, "Main Host Thread") == 0) { saw_track0 = tid == 0u; }
                    if (std::strcmp(track, "luisa::fiber N-Gram Workers") == 0) { saw_track1 = tid == 1u; }
                    if (std::strcmp(track, "GPU Stream Dispatches") == 0) { saw_track2 = tid == 2u; }
                } else if (std::strcmp(ph_str, "X") == 0) {
                    if (tid == 0u) { saw_x0 = true; }
                    if (tid == 1u) { saw_x1 = true; }
                    if (tid == 2u) { saw_x2 = true; }
                } else if (std::strcmp(ph_str, "C") == 0) {
                    yyjson_val *name = yyjson_obj_get(event, "name");
                    if (name == nullptr) { continue; }
                    const char *counter = yyjson_get_str(name);
                    if (std::strcmp(counter, "Resident Sparse VRAM (MiB)") == 0) { saw_vram_counter = true; }
                    if (std::strcmp(counter, "MoE Cache Hit Rate (%)") == 0) { saw_hitrate_counter = true; }
                    if (std::strcmp(counter, "Process RSS (MiB)") == 0) { saw_rss_counter = true; }
                }
            }
            // Track 0 Main Host Thread, Track 1 luisa::fiber N-Gram Workers,
            // Track 2 GPU Stream Dispatches (Plan 05 section 4.2).
            expect(saw_track0);
            expect(saw_track1);
            expect(saw_track2);
            expect(saw_x0);
            expect(saw_x1);
            expect(saw_x2);
            expect(saw_vram_counter);
            expect(saw_hitrate_counter);
            expect(saw_rss_counter);
            yyjson_doc_free(trace_doc);
        }
        luisa::filesystem::remove_all(out_dir, ec);
    };
}

void reg_sync_mode_report_label() {
    "sync_mode_report_label"_test = [] {
        // A sync_per_kernel context must brand its JSON as host-wall timing so
        // nobody sums serialized samples as normal-mode throughput.
        Qwen4BenchContext ctx;
        QWEN4_BENCH_INIT_CTX(ctx, Qwen4BenchTimingMode::sync_per_kernel, small_caps());
        compute::Stream      null_stream;
        compute::CommandList cmdlist;
        Status               status{};
        // Failing call: sync mode must NOT try to commit a failed dispatch.
        QWEN4_BENCH_GPU_CALL(ctx, null_stream, cmdlist, "op", 0u, 0u, 0u, status,
                             Status::error(StatusCode::internal_error, "skip sync"));
        expect(!status.ok());
        const auto kernels = ctx.kernel_samples();
        expect(kernels.size() == 1u);
        expect(kernels[0].submit_sync_ms == 0.0); // never committed

        const auto out_dir = luisa::filesystem::temp_directory_path() / "luisa_qwen4_bench_ut_sync";
        std::error_code ec;
        luisa::filesystem::remove_all(out_dir, ec);
        expect(ctx.export_all(out_dir).ok());
        const auto summary_text = read_file(out_dir / "summary.json");
        yyjson_doc *doc = yyjson_read(summary_text.data(), summary_text.size(), 0u);
        expect(doc != nullptr);
        if (doc != nullptr) {
            yyjson_val *timing_mode = yyjson_obj_get(yyjson_doc_get_root(doc), "timing_mode");
            expect(timing_mode != nullptr);
            expect(luisa::string_view{yyjson_get_str(timing_mode)} == "sync_per_kernel_host_wall");
            yyjson_doc_free(doc);
        }
        luisa::filesystem::remove_all(out_dir, ec);
    };
}

} // namespace

int main(int argc, char *argv[]) {
    if (argc > 0) { g_exe_path = argv[0]; }
    // The vendored Boost.UT runs "..."_test bodies eagerly at registration, so
    // the suites are registered explicitly here (never at static-init time).
    reg_enum_names_and_parse();
    reg_process_memory_query();
    reg_declare_init_and_phases();
    reg_host_scope();
    reg_fiber_offload_mtp_samples();
    reg_mem_sample();
    reg_gpu_call_async_honest_timing();
    reg_gpu_dispatch_async();
    reg_ring_overflow();
    reg_console_summary();
    reg_sync_per_kernel_device();
    reg_export_all_and_json();
    reg_sync_mode_report_label();
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
}
