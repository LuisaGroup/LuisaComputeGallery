// Test for src/qwen/qwen4/qwen4_benchmark.{h,cpp} with QWEN4_ENABLE_BENCHMARK == 0
// (the default lc-example-qwen4 build). Proves the zero-overhead contract of
// Plan 05 section 1:
// - the header needs only <cstdint> when off and this TU still gets the
//   unconditional helpers (enum names / --bench-mode parser / process-memory
//   query) from lc-example-qwen4;
// - NoopBenchContext is 1 byte and QWEN4_BENCH_DECLARE_CTX stores it with
//   [[no_unique_address]];
// - every QWEN4_BENCH_* macro expands to a zero-cost no-op whose dropped
//   arguments are NOT evaluated (0 instructions, 0 allocations, 0 syncs);
// - QWEN4_BENCH_GPU_CALL still evaluates call_expr exactly once and preserves
//   status_out = call_expr; QWEN4_BENCH_GPU_DISPATCH still performs
//   (batch) << (cmd_expr) so command recording is identical with the profiler
//   compiled out.
//
// Host-only: no device, no backend, no real checkpoint.

#include "ut/ut.hpp"

#include <cstdint>
#include <cstring>

#include <luisa/runtime/command_list.h>
#include <luisa/runtime/rhi/command.h>
#include <luisa/runtime/stream.h>

#include "inference/common/command_batch.h"
#include "inference/common/host_core.h"
#include "inference/qwen4/qwen4_benchmark.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace boost::ut;
using namespace boost::ut::literals;

// This translation unit must see the disabled branch (lc-example-qwen4 builds
// qwen4_benchmark.cpp the same way by default).
static_assert(QWEN4_ENABLE_BENCHMARK == 0, "test_qwen4_benchmark_off must compile with the benchmark off");
static_assert(sizeof(NoopBenchContext) == 1, "NoopBenchContext must stay a 1-byte empty struct");
static_assert(sizeof(Qwen4BenchTimingMode) == 1 && sizeof(Qwen4BenchPhase) == 1,
              "the CLI-facing enums must stay 1 byte so they are free to pass around");
static_assert(sizeof(Qwen4MemSnapshot) == 20u * sizeof(uint64_t),
              "Qwen4MemSnapshot must stay the plain 20-field uint64_t POD of Plan 05 section 3");

namespace {

// Holder proving the DECLARE_CTX shape: the (possibly [[no_unique_address]])
// noop member plus a real payload. Neither Windows toolchain collapses the
// member (MSVC only does base-class EBO; clang on the MS ABI ignores the
// attribute), so there the holder is payload + 1 byte + tail padding, while
// gcc/clang off Windows fold it entirely; the portable invariant is that the
// noop context adds at most one byte plus alignment padding.
struct BenchHolder {
    QWEN4_BENCH_DECLARE_CTX(bench);
    uint64_t payload{0};
};
static_assert(sizeof(BenchHolder) <= sizeof(uint64_t) + alignof(uint64_t),
              "the noop bench context must add at most 1 byte + padding");
static_assert(alignof(BenchHolder) == alignof(uint64_t));

void reg_enum_names_and_parse() {
    "enum_names_and_parse"_test = [] {
        expect(luisa::string_view{qwen4_bench_timing_mode_name(Qwen4BenchTimingMode::async_phase)} ==
               "async_phase");
        expect(luisa::string_view{qwen4_bench_timing_mode_name(Qwen4BenchTimingMode::sync_per_kernel)} ==
               "sync_per_kernel");
        expect(luisa::string_view{qwen4_bench_timing_mode_report_name(Qwen4BenchTimingMode::async_phase)} ==
               "async_phase");
        expect(luisa::string_view{qwen4_bench_timing_mode_report_name(Qwen4BenchTimingMode::sync_per_kernel)} ==
               "sync_per_kernel_host_wall");
        expect(luisa::string_view{qwen4_bench_phase_name(Qwen4BenchPhase::startup)} == "startup");
        expect(luisa::string_view{qwen4_bench_phase_name(Qwen4BenchPhase::prefill)} == "prefill");
        expect(luisa::string_view{qwen4_bench_phase_name(Qwen4BenchPhase::decode)} == "decode");
        expect(luisa::string_view{qwen4_bench_phase_name(Qwen4BenchPhase::mtp_draft)} == "mtp_draft");
        expect(luisa::string_view{qwen4_bench_phase_name(Qwen4BenchPhase::mtp_verify)} == "mtp_verify");
        expect(luisa::string_view{qwen4_bench_phase_name(Qwen4BenchPhase::mtp_rollback)} == "mtp_rollback");
        expect(luisa::string_view{qwen4_bench_phase_name(Qwen4BenchPhase::teardown)} == "teardown");

        Qwen4BenchTimingMode mode = Qwen4BenchTimingMode::sync_per_kernel;
        expect(parse_qwen4_bench_timing_mode("async", mode));
        expect(mode == Qwen4BenchTimingMode::async_phase);
        expect(parse_qwen4_bench_timing_mode("async_phase", mode));
        expect(mode == Qwen4BenchTimingMode::async_phase);
        expect(parse_qwen4_bench_timing_mode("sync-kernel", mode));
        expect(mode == Qwen4BenchTimingMode::sync_per_kernel);
        expect(parse_qwen4_bench_timing_mode("sync_per_kernel", mode));
        expect(mode == Qwen4BenchTimingMode::sync_per_kernel);
        // Fail-closed: unknown names leave the output untouched.
        mode = Qwen4BenchTimingMode::async_phase;
        expect(!parse_qwen4_bench_timing_mode("gpu", mode));
        expect(mode == Qwen4BenchTimingMode::async_phase);
        expect(!parse_qwen4_bench_timing_mode(nullptr, mode));
        expect(mode == Qwen4BenchTimingMode::async_phase);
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
        // Off Windows the honest answer is "unavailable" (never a guess).
        expect(!qwen4_query_process_memory(rss, peak));
        expect(rss == 0u && peak == 0u);
#endif
    };
}

void reg_noop_context_layout() {
    "noop_context_layout"_test = [] {
        expect(sizeof(NoopBenchContext) == 1u);
        expect(sizeof(BenchHolder) <= sizeof(uint64_t) + alignof(uint64_t));
        BenchHolder holder{};
        holder.payload = 42u;
        expect(holder.payload == 42u);
    };
}

void reg_macros_zero_side_effects() {
    "macros_zero_side_effects"_test = [] {
        BenchHolder holder{};
        Qwen4MemSnapshot snapshot{};
        snapshot.vram_total_tracked = 4096u;
        int eval_count = 0;
        const auto probe_u64 = [&eval_count]() -> uint64_t {
            ++eval_count;
            return 7u;
        };
        const auto probe_u32 = [&eval_count]() -> uint32_t {
            ++eval_count;
            return 3u;
        };
        // Every one of these must compile to ((void)0): the dropped arguments
        // (including the probes) are never evaluated.
        QWEN4_BENCH_INIT_CTX(holder.bench, Qwen4BenchTimingMode::sync_per_kernel);
        QWEN4_BENCH_PHASE_BEGIN(holder.bench, Qwen4BenchPhase::decode, probe_u64(), probe_u64());
        QWEN4_BENCH_PHASE_END(holder.bench);
        QWEN4_BENCH_HOST_SCOPE(holder.bench, "router.decode", probe_u32());
        QWEN4_BENCH_FIBER_SAMPLE(holder.bench, "ngram.lookup", probe_u64(), probe_u64(), probe_u32(),
                                 1.0, 2.0, 3.0, 4.0, probe_u64(), probe_u64(), probe_u64());
        QWEN4_BENCH_OFFLOAD_SAMPLE(holder.bench, probe_u32(), false, probe_u32(), probe_u64(),
                                   probe_u64(), probe_u64(), probe_u64(), 1.5);
        QWEN4_BENCH_MEM_SAMPLE(holder.bench, "post-prefill", probe_u32(), snapshot);
        QWEN4_BENCH_MTP_ROUND(holder.bench, probe_u64(), probe_u32(), probe_u32(), 1.0, 2.0, 3.0);
        expect(eval_count == 0);
        expect(holder.payload == 0u);
    };
}

void reg_gpu_call_preserves_status() {
    "gpu_call_preserves_status"_test = [] {
        BenchHolder             holder{};
        compute::Stream         null_stream; // never touched with the benchmark off
        compute::CommandList    cmdlist;     // never committed with the benchmark off
        Status                  status = Status::error(StatusCode::internal_error, "sentinel");
        int                     call_count = 0;
        int                     eval_count = 0;
        const auto probe_u64 = [&eval_count]() -> uint64_t {
            ++eval_count;
            return 9u;
        };
        // status_out = call_expr, exactly once; every profiling argument is dropped.
        QWEN4_BENCH_GPU_CALL(holder.bench, null_stream, cmdlist, "gdn.recurrence", probe_u64(),
                             probe_u64(), probe_u64(), status, (++call_count, Status::success()));
        expect(call_count == 1);
        expect(eval_count == 0);
        expect(status.ok());
        // A failing call_expr propagates unchanged.
        QWEN4_BENCH_GPU_CALL(holder.bench, null_stream, cmdlist, "moe.expert", 3u, 100u, 200u, status,
                             Status::error(StatusCode::invalid_argument, "boom"));
        expect(!status.ok());
        expect(status.code == StatusCode::invalid_argument);
        (void)null_stream;
        (void)cmdlist;
    };
}

void reg_gpu_dispatch_still_records() {
    "gpu_dispatch_still_records"_test = [] {
        BenchHolder     holder{};
        compute::Stream null_stream; // QwenCommandBatch never flushes without a report
        QwenCommandBatch batch{null_stream};
        int              eval_count = 0;
        const auto probe_u64 = [&eval_count]() -> uint64_t {
            ++eval_count;
            return 5u;
        };
        // The payload (batch) << (cmd_expr) MUST still run with the benchmark
        // off; only the profiling arguments are dropped.
        QWEN4_BENCH_GPU_DISPATCH(holder.bench, batch, "embed.replicate4", probe_u64(), probe_u64(),
                                 probe_u64(),
                                 luisa::make_unique<compute::BufferCopyCommand>(0u, 0u, 0u, 0u, 256u));
        expect(eval_count == 0);
        expect(!batch.empty()); // the command really was appended
        batch.clear();          // drop it without committing (null stream)
        (void)null_stream;
    };
}

void reg_mem_snapshot_pod_usable() {
    "mem_snapshot_pod_usable"_test = [] {
        // Qwen4Engine::memory_snapshot() can return this POD with the benchmark
        // compiled out; QWEN4_BENCH_MEM_SAMPLE(...) then compiles to ((void)0).
        Qwen4MemSnapshot snapshot{};
        snapshot.vram_persistent_weights = 1u;
        snapshot.vram_offload_resident   = 2u;
        snapshot.vram_offload_free_heaps = 4u;
        snapshot.vram_total_tracked      = 7u;
        snapshot.host_process_rss        = 11u;
        Qwen4MemSnapshot copy = snapshot;
        expect(copy.vram_total_tracked == 7u);
        expect(copy.host_process_rss == 11u);
        BenchHolder holder{};
        QWEN4_BENCH_MEM_SAMPLE(holder.bench, "teardown", 0u, copy); // ((void)0)
        expect(holder.payload == 0u);
    };
}

} // namespace

int main(int argc, char *argv[]) {
    // The vendored Boost.UT runs "..."_test bodies eagerly at registration, so
    // the suites are registered explicitly here (never at static-init time).
    reg_enum_names_and_parse();
    reg_process_memory_query();
    reg_noop_context_layout();
    reg_macros_zero_side_effects();
    reg_gpu_call_preserves_status();
    reg_gpu_dispatch_still_records();
    reg_mem_snapshot_pod_usable();
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
}
