#pragma once
// Qwen4-35B-A3B inference -- compile-time static-macro benchmark & memory/time
// profiler (Plan 05, Rule 5: "with a macro switch on, add time cost and memory
// cost profile stub at every bottleneck").
//
// Modeled directly on the proven zero-overhead design of
// src/qwen/train/profile.h (QWEN_TRAIN_ENABLE_PROFILE) combined with
// src/qwen/qwen/benchmark.h (QwenCommandBatch).
//
// Zero-overhead contract when QWEN4_ENABLE_BENCHMARK == 0 (the default):
// - this header includes ONLY <cstdint>; no clock, filesystem, vector, string
//   or qwen/benchmark.h code reaches the consuming translation unit;
// - QWEN4_BENCH_DECLARE_CTX declares a 1-byte NoopBenchContext with
//   [[no_unique_address]] so the owning engine object pays nothing for it;
// - every QWEN4_BENCH_* macro expands to ((void)0) (arguments are NOT
//   evaluated) or to the bare payload it wraps:
//     QWEN4_BENCH_GPU_CALL(...)     -> status_out = (call_expr)
//     QWEN4_BENCH_GPU_DISPATCH(...) -> (batch) << (cmd_expr)
//   so there are 0 extra instructions, 0 allocations and 0 synchronization
//   points in a default build;
// - the Qwen4BenchTimingMode / Qwen4BenchPhase enums, the Qwen4MemSnapshot
//   POD and the name/parse/process-memory helpers stay available
//   UNCONDITIONALLY, so engine options, the CLI (--bench-mode async|sync-kernel)
//   and Qwen4Engine::memory_snapshot() compile and link identically in both
//   build modes.
//
// Honest timing rule (Plan 05 section 4.1):
// - async_phase (default): phase wall times measure real end-to-end latency;
//   kernels record only the host record_ms and leave gpu_ms == 0 and
//   submit_sync_ms == 0, so host record time is never mislabeled as GPU time.
// - sync_per_kernel: every GPU dispatch is committed and synchronized, and the
//   host wall interval is recorded as submit_sync_ms; gpu_ms stays 0 because a
//   host wall interval is not a hardware GPU timestamp. Reports are marked
//   "timing_mode": "sync_per_kernel_host_wall" and synchronized samples must
//   never be summed and presented as normal-mode throughput.
//
// Library code never throws and never uses RTTI.

#ifndef QWEN4_ENABLE_BENCHMARK
    #define QWEN4_ENABLE_BENCHMARK 0
#endif

// Opt-in Nsight Systems correlation (Plan 05 section 1.1): when 1 (and the
// benchmark is enabled), phase brackets and host scopes emit NVTX range
// markers. The markers are resolved from nvToolsExt64_1.dll AT RUNTIME, so
// enabling this needs no CUDA headers and no nvToolsExt import library, and
// degrades to a no-op when the NVTX runtime is not loaded.
#ifndef QWEN4_ENABLE_NVTX
    #define QWEN4_ENABLE_NVTX 0
#endif

#include <cstdint>

namespace luisa::qwen4 {

// ---------------------------------------------------------------------------
// Timing modes and phases. Deliberately OUTSIDE the QWEN4_ENABLE_BENCHMARK
// guard (small 1-byte enums, zero heavy includes) so the engine options and
// the CLI can always parse --bench-mode regardless of the build flag.
// ---------------------------------------------------------------------------
enum class Qwen4BenchTimingMode : uint8_t {
    async_phase      = 0, // default: no per-kernel sync bubbles
    sync_per_kernel  = 1, // commit+synchronize after every dispatch
};

enum class Qwen4BenchPhase : uint8_t {
    startup       = 0,
    prefill       = 1,
    decode        = 2,
    mtp_draft     = 3,
    mtp_verify    = 4,
    mtp_rollback  = 5,
    teardown      = 6,
};

// Canonical enum names ("async_phase"/"sync_per_kernel", "startup", ...).
[[nodiscard]] const char *qwen4_bench_timing_mode_name(Qwen4BenchTimingMode mode) noexcept;
[[nodiscard]] const char *qwen4_bench_phase_name(Qwen4BenchPhase phase) noexcept;
// Report-facing timing-mode label: async_phase -> "async_phase",
// sync_per_kernel -> "sync_per_kernel_host_wall" (the honesty marker every
// exported report carries in sync mode).
[[nodiscard]] const char *qwen4_bench_timing_mode_report_name(Qwen4BenchTimingMode mode) noexcept;
// CLI parser for --bench-mode. Accepts "async"/"async_phase" and
// "sync-kernel"/"sync_kernel"/"sync_per_kernel". Fails closed: returns false
// and leaves `mode_out` untouched on any other input.
[[nodiscard]] bool parse_qwen4_bench_timing_mode(const char *name, Qwen4BenchTimingMode &mode_out) noexcept;

// ---------------------------------------------------------------------------
// Qwen4MemSnapshot (Plan 05 section 3). Plain uint64_t POD (no STL includes
// needed) so Qwen4Engine::memory_snapshot() always exists cleanly even when
// QWEN4_ENABLE_BENCHMARK == 0, while QWEN4_BENCH_MEM_SAMPLE(...) compiles
// away to ((void)0). All values are bytes.
//
// Honest Accounting Rule (inherited from read_only_buffer_manager.h):
// vram_offload_free_heaps is tracked alongside vram_offload_resident because
// recycled heaps remain allocated on the GPU until trim_free_heaps()/reset().
// ---------------------------------------------------------------------------
struct Qwen4MemSnapshot {
    // ---- device VRAM breakdown ----
    uint64_t vram_persistent_weights{0u}; // ReadOnlyBufferStats::persistent_bytes
    uint64_t vram_offload_resident{0u};   // resident_bytes - persistent_bytes
    uint64_t vram_offload_free_heaps{0u}; // free_heap_count * page_bytes (still on GPU!)
    uint64_t vram_ngram_device{0u};       // 0 in host mode; persistent shards in device mode
    uint64_t vram_qsa_kv_committed{0u};   // QwenKvCacheAllocator committed bytes
    uint64_t vram_qsa_indexer{0u};        // compressed_k + raw_tail + selection scratch
    uint64_t vram_gdn_state{0u};          // recurrent state + conv4 ring
    uint64_t vram_ple_state{0u};          // dilated-3 conv4 ring
    uint64_t vram_activations{0u};        // working activation arenas + MoE wave scratch
    uint64_t vram_mtp_state{0u};          // 0 when MTP off; history + rollback snapshots + MTP QSA cache
    uint64_t vram_total_tracked{0u};      // exact sum of all tracked device allocations
    uint64_t vram_peak_tracked{0u};       // high-water mark across the session
    uint64_t vram_backend_free{0u};       // device.query("free_memory") (0 when unqueryable)
    uint64_t vram_backend_total{0u};      // device.query("total_memory") (0 when unqueryable)
    // ---- host RAM breakdown ----
// Aggregate RETAINED host offload bytes owned by ReadOnlyBufferManager:
    // Offload entry host payloads (eager + factory-backed) + idle factory pool
    // capacity + detached in-flight upload payload (stats().host_retained_offload_bytes).
    // This is NOT the virtual offload pool size; that lives only in benchmark
    // metadata ("offload_logical_pool_mib").
    uint64_t host_offload_weights{0u};
    uint64_t host_ngram_table{0u};        // mapped or RAM-resident Engram table (0 in device mode)
    uint64_t host_pinned_staging{0u};     // PinnedMemoryExt buffers (PLE H2D + logits/routing D2H)
    uint64_t host_workspace{0u};          // tokenizer, routing/wave tables, benchmark rings
    uint64_t host_process_rss{0u};        // OS working set (GetProcessMemoryInfo on Windows)
    uint64_t host_peak_rss{0u};           // OS peak working set
};
static_assert(sizeof(Qwen4MemSnapshot) == 20u * sizeof(uint64_t),
              "Qwen4MemSnapshot must stay a plain 20-field uint64_t POD");

// Fills rss_bytes/peak_rss_bytes from the OS process counters. On Windows this
// is GetProcessMemoryInfo (K32GetProcessMemoryInfo via PSAPI_VERSION=2), which
// links from kernel32.lib -- always linked, zero extra syslibs in both xmake
// and CMake. Returns false (and zeroes both outputs) when the platform or the
// call cannot answer; never throws, never guesses.
[[nodiscard]] bool qwen4_query_process_memory(uint64_t &rss_bytes, uint64_t &peak_rss_bytes) noexcept;

} // namespace luisa::qwen4

#if QWEN4_ENABLE_BENCHMARK

    #include <cstddef>
    #include <cstdint>
    #include <utility>

    #include <luisa/core/clock.h>
    #include <luisa/core/stl/filesystem.h>
    #include <luisa/core/stl/string.h>
    #include <luisa/core/stl/unordered_map.h>
    #include <luisa/core/stl/vector.h>

    #include "inference/common/command_batch.h"
    #include "inference/common/host_core.h"

namespace luisa::qwen4 {

// luisa::qwen4 is a SIBLING of luisa::qwen (not a child like luisa::qwen::train),
// so the shared contracts are re-exported explicitly here.
using luisa::qwen::QwenCommandBatch;
using luisa::qwen::Status;
using luisa::qwen::StatusCode;

inline constexpr uint32_t kQwen4BenchGlobalLayer = UINT32_MAX; // non-layer attribution
inline constexpr size_t   kQwen4BenchTagCapacity = 64;

// Ring capacities. The defaults match Plan 05 (65536 kernels, 65536 host
// scopes, 4096 phases, 4096 mem samples, 8192 offload samples, 4096 fiber
// samples, 4096 MTP rounds) so the hot path performs ZERO dynamic heap
// allocations after init(); a full ring overwrites its oldest sample and the
// drop is counted (see the dropped_samples() accessors and summary.json).
struct Qwen4BenchCapacities {
    size_t kernel_samples{65536};
    size_t host_samples{65536};
    size_t phase_samples{4096};
    size_t mem_samples{4096};
    size_t offload_samples{8192};
    size_t fiber_samples{4096};
    size_t mtp_samples{4096};
};

struct Qwen4KernelSample {
    uint64_t    ordinal{0};
    uint64_t    step{0};      // step index of the enclosing phase (0 when none)
    double      time_ms{0.0}; // origin-relative record timestamp
    double      record_ms{0.0};
    // Always 0.0: this profiler never owns hardware GPU timestamps, so no host
    // interval is ever mislabeled as GPU execution time (honest timing rule).
    double      gpu_ms{0.0};
    // Host submit+synchronize wall interval; nonzero ONLY in sync_per_kernel.
    double      submit_sync_ms{0.0};
    uint64_t    flops{0};
    uint64_t    bytes{0};
    uint32_t    layer{kQwen4BenchGlobalLayer};
    Qwen4BenchTimingMode mode{Qwen4BenchTimingMode::async_phase};
    Qwen4BenchPhase      phase{Qwen4BenchPhase::startup};
    char        tag[kQwen4BenchTagCapacity]{};
};

struct Qwen4HostSample {
    uint64_t    ordinal{0};
    uint64_t    step{0};
    double      time_ms{0.0};
    double      duration_ms{0.0};
    uint32_t    layer{kQwen4BenchGlobalLayer};
    Qwen4BenchPhase phase{Qwen4BenchPhase::startup};
    char        tag[kQwen4BenchTagCapacity]{};
};

struct Qwen4PhaseSample {
    uint64_t    ordinal{0};
    uint64_t    step{0};
    uint64_t    token_count{0};
    double      start_ms{0.0};
    double      wall_ms{0.0}; // real end-to-end wall time of the phase
    Qwen4BenchPhase phase{Qwen4BenchPhase::startup};
};

struct Qwen4MemSample {
    uint64_t    ordinal{0};
    uint64_t    step{0};
    double      time_ms{0.0};
    uint32_t    layer{kQwen4BenchGlobalLayer};
    Qwen4BenchPhase   phase{Qwen4BenchPhase::startup};
    Qwen4MemSnapshot  snapshot{};
    char        tag[kQwen4BenchTagCapacity]{};
};

struct Qwen4OffloadSample {
    uint64_t    ordinal{0};
    uint64_t    step{0};
    double      time_ms{0.0};
    uint32_t    layer{0};
    uint32_t    wave_idx{0};
    bool        is_mtp{false};
    uint64_t    hits{0};
    uint64_t    misses{0};
    uint64_t    evictions{0};
    uint64_t    upload_bytes{0};
    double      prepare_ms{0.0};
};

struct Qwen4FiberSample {
    uint64_t    ordinal{0};
    uint64_t    step{0};
    double      time_ms{0.0};
    uint64_t    token_count{0};
    uint64_t    row_count{0};
    uint32_t    worker_count{0};
    double      hash_ms{0.0};
    double      fiber_wall_ms{0.0};
    double      wait_stall_ms{0.0}; // Layer-1 counter.wait() stall (proves Layer-0 overlap)
    double      upload_ms{0.0};
    uint64_t    h2d_bytes{0};
    uint64_t    cache_hits{0};
    uint64_t    dedup_saved{0};
    char        tag[kQwen4BenchTagCapacity]{};
};

struct Qwen4MtpSample {
    uint64_t    ordinal{0};
    double      time_ms{0.0};
    uint64_t    round_idx{0};
    uint32_t    draft_depth{0};
    uint32_t    accepted{0};
    double      draft_ms{0.0};
    double      verify_ms{0.0};
    double      rollback_ms{0.0};
};

// Single-threaded recorder (the Qwen4 host loop owns one stream; fiber workers
// never call these methods -- the coordinator records their aggregate once).
// Not copyable/movable: engines hold it by value via QWEN4_BENCH_DECLARE_CTX.
class Qwen4BenchContext {
public:
    // Inert until init(): empty rings, async_phase. This keeps
    // QWEN4_BENCH_DECLARE_CTX cheap at engine construction; QWEN4_BENCH_INIT_CTX
    // performs the one-time ring allocation.
    Qwen4BenchContext() noexcept = default;
    explicit Qwen4BenchContext(Qwen4BenchTimingMode mode, Qwen4BenchCapacities capacities = {});
    Qwen4BenchContext(const Qwen4BenchContext &)            = delete;
    Qwen4BenchContext &operator=(const Qwen4BenchContext &) = delete;

    // (Re)allocates the rings, resets every counter and the origin clock, and
    // installs the timing mode. Called by QWEN4_BENCH_INIT_CTX.
    void init(Qwen4BenchTimingMode mode, Qwen4BenchCapacities capacities = {});

    // ---- phase & step brackets (startup/prefill/decode/mtp_*/teardown) ------
    void begin_phase(Qwen4BenchPhase phase, uint64_t step_idx, uint64_t token_count) noexcept;
    void end_phase() noexcept;

    // ---- host wall scopes (used by Qwen4HostScope / QWEN4_BENCH_HOST_SCOPE) --
    void record_host_scope(luisa::string_view tag, uint32_t layer, double start_ms, double duration_ms) noexcept;

    // ---- fiber N-gram lookup aggregate (recorded once by the coordinator) ---
    void record_fiber_sample(luisa::string_view tag, uint64_t token_count, uint64_t row_count,
                             uint32_t worker_count, double hash_ms, double fiber_wall_ms,
                             double wait_stall_ms, double upload_ms, uint64_t h2d_bytes,
                             uint64_t cache_hits, uint64_t dedup_saved) noexcept;

    // ---- MoE offload event (ReadOnlyBufferManager acquire_expert_wave) ------
    void record_offload_sample(uint32_t layer, bool is_mtp, uint32_t wave_idx, uint64_t hits,
                               uint64_t misses, uint64_t evictions, uint64_t upload_bytes,
                               double prepare_ms) noexcept;

    // ---- memory watermark; fills host_process_rss/host_peak_rss from the OS -
    // when the caller left them 0, and maintains vram_peak_tracked across the
    // session (a caller-provided larger peak is kept).
    void record_mem_sample(luisa::string_view tag, uint32_t layer, const Qwen4MemSnapshot &snapshot) noexcept;

    // ---- MTP speculation round summary --------------------------------------
    void record_mtp_round(uint64_t round_idx, uint32_t draft_depth, uint32_t accepted,
                          double draft_ms, double verify_ms, double rollback_ms) noexcept;

    // ---- GPU dispatch paths --------------------------------------------------
    // QWEN4_BENCH_GPU_DISPATCH backend: `batch << cmd` timed. In sync_per_kernel
    // mode the batch is flushed (commit + synchronize) and the host wall
    // interval is recorded as submit_sync_ms.
    template <typename Command>
    void record_dispatch(QwenCommandBatch &batch, luisa::string_view tag, uint32_t layer,
                         uint64_t flops, uint64_t bytes, Command &&command) noexcept {
        luisa::Clock clock;
        clock.tic();
        batch << std::forward<Command>(command);
        const double record_ms      = clock.toc();
        double       submit_sync_ms = 0.0;
        if (_mode == Qwen4BenchTimingMode::sync_per_kernel) {
            clock.tic();
            batch.flush(true);
            submit_sync_ms = clock.toc();
        }
        _record_kernel_sample(tag, layer, flops, bytes, record_ms, submit_sync_ms);
    }

    // QWEN4_BENCH_GPU_CALL backend: times `call` (which records into `cmdlist`
    // and returns a Status). On success in sync_per_kernel mode the cmdlist is
    // committed on `stream` and the stream synchronized; the host wall interval
    // is recorded as submit_sync_ms. The Status is always propagated.
    template <typename F>
    [[nodiscard]] Status record_gpu_call(compute::Stream &stream, compute::CommandList &cmdlist,
                                         luisa::string_view tag, uint32_t layer, uint64_t flops,
                                         uint64_t bytes, F &&call) noexcept {
        luisa::Clock clock;
        clock.tic();
        Status status         = std::forward<F>(call)();
        const double record_ms = clock.toc();
        double       submit_sync_ms = 0.0;
        if (status.ok() && _mode == Qwen4BenchTimingMode::sync_per_kernel && !cmdlist.empty()) {
            clock.tic();
            stream << cmdlist.commit();
            stream.synchronize();
            submit_sync_ms = clock.toc();
        }
        _record_kernel_sample(tag, layer, flops, bytes, record_ms, submit_sync_ms);
        return status;
    }

    // ---- console roofline summary -------------------------------------------
    // Top-15 bottlenecks by % time, MoE cache hit rate & total PCIe GB, N-gram
    // overlap stall %, MTP acceptance rate & tokens/round, and the VRAM /
    // Host-RAM breakdown table (Plan 05 section 4.2).
    [[nodiscard]] luisa::string format_console_summary() const;

    // ---- export artifacts (Plan 05 section 4.2) ------------------------------
    [[nodiscard]] Status write_steps_csv(const luisa::filesystem::path &path) const;
    [[nodiscard]] Status write_kernels_csv(const luisa::filesystem::path &path) const;
    [[nodiscard]] Status write_memory_csv(const luisa::filesystem::path &path) const;
    [[nodiscard]] Status write_summary_json(
        const luisa::filesystem::path &path,
        const luisa::unordered_map<luisa::string, luisa::string> &metadata = {}) const;
    // Multi-track Chrome Trace / Perfetto JSON: Track 0 Main Host Thread,
    // Track 1 luisa::fiber N-Gram Workers, Track 2 GPU Stream Dispatches, plus
    // counter tracks for Resident Sparse VRAM, MoE Cache Hit Rate, Process RSS.
    [[nodiscard]] Status write_chrome_trace_json(const luisa::filesystem::path &path) const;
    // Writes steps.csv, kernels.csv, memory.csv, summary.json and trace.json
    // into out_dir (created when missing). Returns the first failure.
    [[nodiscard]] Status export_all(
        const luisa::filesystem::path &out_dir,
        const luisa::unordered_map<luisa::string, luisa::string> &metadata = {}) const;

    // ---- inspection (tests and the engine's own reporting) -------------------
    [[nodiscard]] Qwen4BenchTimingMode mode() const noexcept { return _mode; }
    [[nodiscard]] uint64_t kernel_sample_count() const noexcept { return _kernel_written; }
    [[nodiscard]] uint64_t host_sample_count() const noexcept { return _host_written; }
    [[nodiscard]] uint64_t phase_sample_count() const noexcept { return _phase_written; }
    [[nodiscard]] uint64_t mem_sample_count() const noexcept { return _mem_written; }
    [[nodiscard]] uint64_t offload_sample_count() const noexcept { return _offload_written; }
    [[nodiscard]] uint64_t fiber_sample_count() const noexcept { return _fiber_written; }
    [[nodiscard]] uint64_t mtp_sample_count() const noexcept { return _mtp_written; }
    // Ordered (oldest -> newest) copies of the rings. Inspection only: they
    // allocate, so they are never on the hot path.
    [[nodiscard]] luisa::vector<Qwen4KernelSample>  kernel_samples() const;
    [[nodiscard]] luisa::vector<Qwen4HostSample>    host_samples() const;
    [[nodiscard]] luisa::vector<Qwen4PhaseSample>   phase_samples() const;
    [[nodiscard]] luisa::vector<Qwen4MemSample>     mem_samples() const;
    [[nodiscard]] luisa::vector<Qwen4OffloadSample> offload_samples() const;
    [[nodiscard]] luisa::vector<Qwen4FiberSample>   fiber_samples() const;
    [[nodiscard]] luisa::vector<Qwen4MtpSample>     mtp_samples() const;

private:
    friend class Qwen4HostScope;

    void _record_kernel_sample(luisa::string_view tag, uint32_t layer, uint64_t flops,
                               uint64_t bytes, double record_ms, double submit_sync_ms) noexcept;
    [[nodiscard]] double _now_ms() noexcept { return _origin.toc(); }

    Qwen4BenchTimingMode _mode{Qwen4BenchTimingMode::async_phase};
    luisa::Clock         _origin;
    luisa::Clock         _phase_clock;
    bool                 _phase_open{false};
    Qwen4BenchPhase      _current_phase{Qwen4BenchPhase::startup};
    uint64_t             _current_step{0};
    Qwen4PhaseSample     _active_phase{};
    uint64_t             _vram_peak_tracked{0};

    luisa::vector<Qwen4KernelSample>  _kernel_samples;
    luisa::vector<Qwen4HostSample>    _host_samples;
    luisa::vector<Qwen4PhaseSample>   _phase_samples;
    luisa::vector<Qwen4MemSample>     _mem_samples;
    luisa::vector<Qwen4OffloadSample> _offload_samples;
    luisa::vector<Qwen4FiberSample>   _fiber_samples;
    luisa::vector<Qwen4MtpSample>     _mtp_samples;
    uint64_t _kernel_written{0};
    uint64_t _host_written{0};
    uint64_t _phase_written{0};
    uint64_t _mem_written{0};
    uint64_t _offload_written{0};
    uint64_t _fiber_written{0};
    uint64_t _mtp_written{0};
};

// RAII host wall scope used by QWEN4_BENCH_HOST_SCOPE.
class Qwen4HostScope {
public:
    Qwen4HostScope(Qwen4BenchContext &context, luisa::string_view tag,
                   uint32_t layer = kQwen4BenchGlobalLayer) noexcept;
    ~Qwen4HostScope() noexcept;
    Qwen4HostScope(const Qwen4HostScope &)            = delete;
    Qwen4HostScope &operator=(const Qwen4HostScope &) = delete;

private:
    Qwen4BenchContext *_context;
    uint32_t           _layer;
    double             _start_ms;
    luisa::Clock       _clock;
    char               _tag[kQwen4BenchTagCapacity]{};
};

} // namespace luisa::qwen4

    #define QWEN4_BENCH_DETAIL_CONCAT_IMPL(a, b) a##b
    #define QWEN4_BENCH_DETAIL_CONCAT(a, b) QWEN4_BENCH_DETAIL_CONCAT_IMPL(a, b)

    #define QWEN4_BENCH_DECLARE_CTX(member_name) ::luisa::qwen4::Qwen4BenchContext member_name
    #define QWEN4_BENCH_INIT_CTX(ctx, ...) (ctx).init(__VA_ARGS__)
    #define QWEN4_BENCH_PHASE_BEGIN(ctx, phase, step_idx, token_count) \
        (ctx).begin_phase((phase), (step_idx), (token_count))
    #define QWEN4_BENCH_PHASE_END(ctx) (ctx).end_phase()
    #define QWEN4_BENCH_HOST_SCOPE(ctx, tag, layer)                                   \
        ::luisa::qwen4::Qwen4HostScope QWEN4_BENCH_DETAIL_CONCAT(_qwen4_bench_scope_, \
                                                                 __LINE__){(ctx), (tag), (layer)}
    #define QWEN4_BENCH_FIBER_SAMPLE(ctx, tag, token_count, row_count, worker_count, hash_ms,   \
                                      fiber_wall_ms, wait_stall_ms, upload_ms, h2d_bytes,       \
                                      cache_hits, dedup_saved)                                  \
        (ctx).record_fiber_sample((tag), (token_count), (row_count), (worker_count), (hash_ms), \
                                  (fiber_wall_ms), (wait_stall_ms), (upload_ms), (h2d_bytes),    \
                                  (cache_hits), (dedup_saved))
    #define QWEN4_BENCH_GPU_CALL(ctx, stream, cmdlist, tag, layer, flops, bytes, status_out, call_expr) \
        (status_out) = (ctx).record_gpu_call(                                                           \
            (stream), (cmdlist), (tag), (layer), (flops), (bytes),                                      \
            [&]() -> ::luisa::qwen::Status { return (call_expr); })
    #define QWEN4_BENCH_GPU_DISPATCH(ctx, batch, tag, layer, flops, bytes, cmd_expr) \
        (ctx).record_dispatch((batch), (tag), (layer), (flops), (bytes), (cmd_expr))
    #define QWEN4_BENCH_OFFLOAD_SAMPLE(ctx, layer, is_mtp, wave_idx, hits, misses, evictions,  \
                                       upload_bytes, prepare_ms)                             \
        (ctx).record_offload_sample((layer), (is_mtp), (wave_idx), (hits), (misses),           \
                                    (evictions), (upload_bytes), (prepare_ms))
    #define QWEN4_BENCH_MEM_SAMPLE(ctx, tag, layer, mem_snapshot) \
        (ctx).record_mem_sample((tag), (layer), (mem_snapshot))
    #define QWEN4_BENCH_MTP_ROUND(ctx, round_idx, draft_depth, accepted, draft_ms, verify_ms,  \
                                  rollback_ms)                                                 \
        (ctx).record_mtp_round((round_idx), (draft_depth), (accepted), (draft_ms), (verify_ms), \
                               (rollback_ms))

#else

namespace luisa::qwen4 {

// 1-byte placeholder so QWEN4_BENCH_DECLARE_CTX members cost nothing. The
// member is stored with [[no_unique_address]] where the compiler implements
// it; it is never odr-used in a disabled build: every macro below drops it.
struct NoopBenchContext {};
static_assert(sizeof(NoopBenchContext) <= 1);

} // namespace luisa::qwen4

// [[no_unique_address]] is the standard mechanism for the zero-size member,
// but neither Windows toolchain implements it for data members (MSVC only
// collapses base-class EBO; clang on the MS ABI warns "unknown attribute" and
// ignores it -- both report __has_cpp_attribute(no_unique_address) == 0). The
// attribute is therefore emitted only where the feature test passes
// (gcc/clang off Windows); everywhere else the plain 1-byte member is
// byte-for-byte identical to what the ignored attribute would have produced,
// with zero warnings.
    #if defined(__has_cpp_attribute)
        #if __has_cpp_attribute(no_unique_address)
            #define QWEN4_BENCH_DETAIL_NO_UNIQUE_ADDRESS [[no_unique_address]]
        #endif
    #endif
    #ifndef QWEN4_BENCH_DETAIL_NO_UNIQUE_ADDRESS
        #define QWEN4_BENCH_DETAIL_NO_UNIQUE_ADDRESS
    #endif

    #define QWEN4_BENCH_DECLARE_CTX(member_name) \
        QWEN4_BENCH_DETAIL_NO_UNIQUE_ADDRESS ::luisa::qwen4::NoopBenchContext member_name
    #define QWEN4_BENCH_INIT_CTX(ctx, ...) ((void)0)
    #define QWEN4_BENCH_PHASE_BEGIN(ctx, phase, step_idx, token_count) ((void)0)
    #define QWEN4_BENCH_PHASE_END(ctx) ((void)0)
    #define QWEN4_BENCH_HOST_SCOPE(ctx, tag, layer) ((void)0)
    #define QWEN4_BENCH_FIBER_SAMPLE(ctx, tag, token_count, row_count, worker_count, hash_ms, \
                                      fiber_wall_ms, wait_stall_ms, upload_ms, h2d_bytes,     \
                                      cache_hits, dedup_saved)                                \
        ((void)0)
    #define QWEN4_BENCH_GPU_CALL(ctx, stream, cmdlist, tag, layer, flops, bytes, status_out, call_expr) \
        do {                                                                                            \
            (status_out) = (call_expr);                                                                 \
        } while (0)
    #define QWEN4_BENCH_GPU_DISPATCH(ctx, batch, tag, layer, flops, bytes, cmd_expr) \
        do {                                                                         \
            (batch) << (cmd_expr);                                                   \
        } while (0)
    #define QWEN4_BENCH_OFFLOAD_SAMPLE(ctx, layer, is_mtp, wave_idx, hits, misses, evictions, \
                                       upload_bytes, prepare_ms)                            \
        ((void)0)
    #define QWEN4_BENCH_MEM_SAMPLE(ctx, tag, layer, mem_snapshot) ((void)0)
    #define QWEN4_BENCH_MTP_ROUND(ctx, round_idx, draft_depth, accepted, draft_ms, verify_ms, \
                                  rollback_ms)                                                \
        ((void)0)

#endif
