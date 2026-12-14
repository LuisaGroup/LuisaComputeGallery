#pragma once
// Inkling-2-Mini inference -- compile-time static-macro benchmark profiler.
//
// Zero-overhead contract when INKLING2_ENABLE_BENCHMARK == 0 (the default, and
// the value a plain `xmake build example_inkling2_mini` gets):
//  - this header includes only <cstdint> plus the host status header;
//  - INKLING2_BENCH_DECLARE_CTX declares a 1-byte empty context with
//    [[no_unique_address]], so the owning engine pays nothing for it;
//  - every INKLING2_BENCH_* macro expands to ((void)0) or to the bare payload it
//    wraps, and Inkling2BenchScope is an empty RAII type, so there are no extra
//    instructions, allocations or synchronization points.
//
// Honest timing rule (the same rule the Qwen engines follow): in `async_phase`
// mode the phase wall clock measures real end-to-end latency and no per-kernel
// GPU time is reported; in `sync_per_kernel` mode every dispatch is committed and
// synchronized and the host wall interval is reported as `sync_per_kernel_ms`
// (a host interval is never relabeled as GPU time). Synchronized samples are
// marked in the export and must not be summed into throughput.
//
// The engine always reports end-to-end throughput and the memory snapshot,
// independently of this macro: only the per-bottleneck profiling is compiled out.
#include <cstdint>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/status.h"

#ifndef INKLING2_ENABLE_BENCHMARK
#define INKLING2_ENABLE_BENCHMARK 0
#endif

namespace luisa::inkling2
{

using luisa::inference::Status;

enum class Inkling2BenchTimingMode : uint8_t
{
    async_phase = 0,
    sync_per_kernel = 1,
};

enum class Inkling2BenchPhase : uint8_t
{
    startup = 0,
    prefill,
    decode,
    teardown,
};

// Per-bottleneck buckets of the Inkling-2 forward pass.
enum class Inkling2BenchBottleneck : uint8_t
{
    embed = 0,
    attn_res,
    loop_ctrl,
    shortconv,
    rel_attn,
    moe_router,
    moe_router_d2h_sync,
    moe_wave_prepare,
    moe_expert,
    lm_head,
    count,
};

enum class Inkling2BenchCounter : uint8_t
{
    moe_cache_hits = 0,
    moe_cache_misses,
    moe_evictions,
    moe_upload_bytes,
    moe_waves,
    moe_experts_loaded,
    tokens_prefilled,
    tokens_decoded,
    layers_visited,
    count,
};

[[nodiscard]] luisa::string_view inkling2_bench_timing_mode_name(Inkling2BenchTimingMode mode) noexcept;
[[nodiscard]] luisa::string_view inkling2_bench_phase_name(Inkling2BenchPhase phase) noexcept;
[[nodiscard]] luisa::string_view inkling2_bench_bottleneck_name(Inkling2BenchBottleneck bottleneck) noexcept;
[[nodiscard]] luisa::string_view inkling2_bench_counter_name(Inkling2BenchCounter counter) noexcept;
[[nodiscard]] bool parse_inkling2_bench_timing_mode(luisa::string_view name, Inkling2BenchTimingMode &out) noexcept;

// Memory snapshot of one session (bytes). Plain POD so it exists in both build
// modes and the CLI can always print it.
struct Inkling2MemSnapshot
{
    uint64_t vram_persistent_weights{0u};
    uint64_t vram_offload_resident{0u};
    uint64_t vram_offload_free_heaps{0u};
    uint64_t vram_kv_full{0u};
    uint64_t vram_kv_swa{0u};
    uint64_t vram_conv_history{0u};
    uint64_t vram_activations{0u};
    uint64_t vram_total_tracked{0u};
    uint64_t vram_peak_tracked{0u};
    uint64_t vram_backend_free{0u};
    uint64_t vram_backend_total{0u};
    uint64_t host_process_rss{0u};
    uint64_t host_peak_rss{0u};
};

// OS working set of the current process (Windows/macOS/Linux; 0 when it cannot
// be queried). Always available, no benchmark macro needed.
void inkling2_process_memory(uint64_t &rss_out, uint64_t &peak_rss_out) noexcept;

#if INKLING2_ENABLE_BENCHMARK

// ---------------------------------------------------------------------------
// Profiling build.
// ---------------------------------------------------------------------------
class Inkling2BenchContext
{
public:
    void set_timing_mode(Inkling2BenchTimingMode mode) noexcept;
    [[nodiscard]] Inkling2BenchTimingMode timing_mode() const noexcept { return _timing_mode; }

    void begin_phase(Inkling2BenchPhase phase) noexcept;
    void end_phase(Inkling2BenchPhase phase) noexcept;

    void add_bottleneck(Inkling2BenchBottleneck bottleneck, double ms) noexcept;
    void add_counter(Inkling2BenchCounter counter, uint64_t amount) noexcept;

    [[nodiscard]] uint64_t counter(Inkling2BenchCounter counter) const noexcept;
    [[nodiscard]] double bottleneck_ms(Inkling2BenchBottleneck bottleneck) const noexcept;
    [[nodiscard]] double phase_ms(Inkling2BenchPhase phase) const noexcept;
    [[nodiscard]] double total_wall_ms() const noexcept { return _total_wall_ms; }
    void record_wall_ms(double ms) noexcept { _total_wall_ms += ms; }

    [[nodiscard]] const Inkling2MemSnapshot &memory() const noexcept { return _memory; }
    void set_memory(Inkling2MemSnapshot snapshot) noexcept { _memory = snapshot; }

    // Explicit stream synchronization hook for sync_per_kernel mode.
    [[nodiscard]] bool sync_per_kernel() const noexcept { return _timing_mode == Inkling2BenchTimingMode::sync_per_kernel; }

    [[nodiscard]] luisa::string format_console_summary() const;
    // Writes steps.csv / bottlenecks.csv / memory.csv / summary.json into `dir`.
    [[nodiscard]] Status export_all(const luisa::filesystem::path &dir,
                                    luisa::span<const luisa::string> metadata_lines) const;

private:
    struct PhaseEntry
    {
        double total_ms{0.0};
        uint64_t count{0u};
        uint64_t begin_tick{0u};
        bool active{false};
    };
    Inkling2BenchTimingMode _timing_mode{Inkling2BenchTimingMode::async_phase};
    PhaseEntry _phases[4]{};
    double _bottleneck_ms[static_cast<size_t>(Inkling2BenchBottleneck::count)]{};
    uint64_t _counters[static_cast<size_t>(Inkling2BenchCounter::count)]{};
    double _total_wall_ms{0.0};
    Inkling2MemSnapshot _memory{};
};

// RAII phase bracket.
class Inkling2BenchScope
{
public:
    Inkling2BenchScope(Inkling2BenchContext &ctx, Inkling2BenchPhase phase) noexcept
        : _ctx{&ctx}, _phase{phase}
    {
        _ctx->begin_phase(_phase);
    }
    ~Inkling2BenchScope() noexcept { _ctx->end_phase(_phase); }
    Inkling2BenchScope(const Inkling2BenchScope &) = delete;
    Inkling2BenchScope &operator=(const Inkling2BenchScope &) = delete;

private:
    Inkling2BenchContext *_ctx;
    Inkling2BenchPhase _phase;
};

#define INKLING2_BENCH_DECLARE_CTX() [[no_unique_address]] ::luisa::inkling2::Inkling2BenchContext _bench_ctx
#define INKLING2_BENCH_SCOPE(ctx, phase) ::luisa::inkling2::Inkling2BenchScope _inkling2_bench_scope_##__LINE__ {(ctx), (phase)}
#define INKLING2_BENCH_PHASE_BEGIN(ctx, phase) (ctx).begin_phase(phase)
#define INKLING2_BENCH_PHASE_END(ctx, phase) (ctx).end_phase(phase)
#define INKLING2_BENCH_BOTTLENECK(ctx, bottleneck, ms) (ctx).add_bottleneck((bottleneck), (ms))
#define INKLING2_BENCH_COUNT(ctx, counter, n) (ctx).add_counter((counter), (n))
#define INKLING2_BENCH_RECORD_WALL(ctx, ms) (ctx).record_wall_ms(ms)

#else

// ---------------------------------------------------------------------------
// Default (zero-overhead) build: the same API, no storage, no clock.
// ---------------------------------------------------------------------------
class Inkling2BenchContext
{
public:
    void set_timing_mode(Inkling2BenchTimingMode) noexcept {}
    [[nodiscard]] Inkling2BenchTimingMode timing_mode() const noexcept { return Inkling2BenchTimingMode::async_phase; }
    void begin_phase(Inkling2BenchPhase) noexcept {}
    void end_phase(Inkling2BenchPhase) noexcept {}
    void add_bottleneck(Inkling2BenchBottleneck, double) noexcept {}
    void add_counter(Inkling2BenchCounter, uint64_t) noexcept {}
    [[nodiscard]] uint64_t counter(Inkling2BenchCounter) const noexcept { return 0u; }
    [[nodiscard]] double bottleneck_ms(Inkling2BenchBottleneck) const noexcept { return 0.0; }
    [[nodiscard]] double phase_ms(Inkling2BenchPhase) const noexcept { return 0.0; }
    [[nodiscard]] double total_wall_ms() const noexcept { return 0.0; }
    void record_wall_ms(double) noexcept {}
    [[nodiscard]] const Inkling2MemSnapshot &memory() const noexcept { return _memory; }
    void set_memory(Inkling2MemSnapshot snapshot) noexcept { _memory = snapshot; }
    [[nodiscard]] bool sync_per_kernel() const noexcept { return false; }
    [[nodiscard]] luisa::string format_console_summary() const { return {}; }
    [[nodiscard]] Status export_all(const luisa::filesystem::path &,
                                    luisa::span<const luisa::string>) const
    {
        return Status::error(luisa::inference::StatusCode::unsupported,
                             "this binary was built with INKLING2_ENABLE_BENCHMARK=0; "
                             "rebuild with gallery_enable_inkling2_benchmark=y for exports");
    }

private:
    [[no_unique_address]] Inkling2MemSnapshot _memory{};
};

class Inkling2BenchScope
{
public:
    Inkling2BenchScope(Inkling2BenchContext &, Inkling2BenchPhase) noexcept {}
    Inkling2BenchScope(const Inkling2BenchScope &) = delete;
    Inkling2BenchScope &operator=(const Inkling2BenchScope &) = delete;
};

#define INKLING2_BENCH_DECLARE_CTX() [[no_unique_address]] ::luisa::inkling2::Inkling2BenchContext _bench_ctx
#define INKLING2_BENCH_SCOPE(ctx, phase) ((void)0)
#define INKLING2_BENCH_PHASE_BEGIN(ctx, phase) ((void)0)
#define INKLING2_BENCH_PHASE_END(ctx, phase) ((void)0)
#define INKLING2_BENCH_BOTTLENECK(ctx, bottleneck, ms) ((void)0)
#define INKLING2_BENCH_COUNT(ctx, counter, n) ((void)0)
#define INKLING2_BENCH_RECORD_WALL(ctx, ms) ((void)0)

#endif// INKLING2_ENABLE_BENCHMARK

}// namespace luisa::inkling2
