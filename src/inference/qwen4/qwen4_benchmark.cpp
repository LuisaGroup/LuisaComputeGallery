// Qwen4-35B-A3B inference -- compile-time static-macro benchmark & memory/time
// profiler implementation (Plan 05). See qwen4_benchmark.h for the contract.
//
// The name/parse/process-memory helpers are compiled UNCONDITIONALLY so the
// CLI (--bench-mode) and Qwen4Engine::memory_snapshot() link identically
// whether QWEN4_ENABLE_BENCHMARK is 0 or 1. The full Qwen4BenchContext
// profiler is compiled only when QWEN4_ENABLE_BENCHMARK == 1, which keeps the
// default lc-example-qwen4 build completely free of profiling code.
//
// No exceptions, no RTTI; every recoverable failure is a Status.

#include "inference/qwen4/qwen4_benchmark.h"

#include <cstring>
#include <type_traits>

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    // PSAPI_VERSION=2 maps GetProcessMemoryInfo onto K32GetProcessMemoryInfo,
    // which kernel32.dll exports and kernel32.lib (always linked on Windows)
    // resolves -- zero extra syslibs for both xmake and CMake.
    #ifndef PSAPI_VERSION
        #define PSAPI_VERSION 2
    #endif
    #include <windows.h>

    #include <psapi.h>
#endif

namespace luisa::qwen4 {

const char *qwen4_bench_timing_mode_name(Qwen4BenchTimingMode mode) noexcept {
    switch (mode) {
        case Qwen4BenchTimingMode::async_phase: return "async_phase";
        case Qwen4BenchTimingMode::sync_per_kernel: return "sync_per_kernel";
    }
    return "unknown";
}

const char *qwen4_bench_timing_mode_report_name(Qwen4BenchTimingMode mode) noexcept {
    switch (mode) {
        case Qwen4BenchTimingMode::async_phase: return "async_phase";
        // Honesty marker (Plan 05 section 4.1): synchronized per-kernel samples
        // are host wall intervals and must never be summed as normal-mode
        // throughput.
        case Qwen4BenchTimingMode::sync_per_kernel: return "sync_per_kernel_host_wall";
    }
    return "unknown";
}

bool parse_qwen4_bench_timing_mode(const char *name, Qwen4BenchTimingMode &mode_out) noexcept {
    if (name == nullptr) { return false; }
    const auto eq = [](const char *a, const char *b) noexcept {
        return std::strcmp(a, b) == 0;
    };
    if (eq(name, "async") || eq(name, "async_phase")) {
        mode_out = Qwen4BenchTimingMode::async_phase;
        return true;
    }
    if (eq(name, "sync-kernel") || eq(name, "sync_kernel") || eq(name, "sync_per_kernel")) {
        mode_out = Qwen4BenchTimingMode::sync_per_kernel;
        return true;
    }
    return false;
}

const char *qwen4_bench_phase_name(Qwen4BenchPhase phase) noexcept {
    switch (phase) {
        case Qwen4BenchPhase::startup: return "startup";
        case Qwen4BenchPhase::prefill: return "prefill";
        case Qwen4BenchPhase::decode: return "decode";
        case Qwen4BenchPhase::mtp_draft: return "mtp_draft";
        case Qwen4BenchPhase::mtp_verify: return "mtp_verify";
        case Qwen4BenchPhase::mtp_rollback: return "mtp_rollback";
        case Qwen4BenchPhase::teardown: return "teardown";
    }
    return "unknown";
}

bool qwen4_query_process_memory(uint64_t &rss_bytes, uint64_t &peak_rss_bytes) noexcept {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
                             sizeof(counters)) == 0) {
        rss_bytes      = 0u;
        peak_rss_bytes = 0u;
        return false;
    }
    rss_bytes      = static_cast<uint64_t>(counters.WorkingSetSize);
    peak_rss_bytes = static_cast<uint64_t>(counters.PeakWorkingSetSize);
    return true;
#else
    // No portable current-RSS query is implemented off Windows; report the
    // honest "unavailable" instead of guessing.
    rss_bytes      = 0u;
    peak_rss_bytes = 0u;
    return false;
#endif
}

} // namespace luisa::qwen4

#if QWEN4_ENABLE_BENCHMARK

    #include <algorithm>
    #include <array>
    #include <cstdio>
    #include <fstream>
    #include <iomanip>
    #include <memory>
    #include <sstream>
    #include <system_error>
    #include <utility>

    #include <yyjson.h>

namespace luisa::qwen4 {
namespace {

#if QWEN4_ENABLE_NVTX && defined(_WIN32)
// Opt-in Nsight Systems correlation (Plan 05 section 1.1). The two NVTX C
// entry points are resolved from nvToolsExt64_1.dll AT RUNTIME (the DLL Nsight
// Systems injects/loads when profiling), so the opt-in carries no link-time
// CUDA dependency -- no nvtx3 headers, no nvToolsExt64_1.lib -- and degrades
// to a no-op when the NVTX runtime is absent.
struct Qwen4NvtxApi {
    int (*push)(const char *){nullptr};
    int (*pop)(void){nullptr};
};
[[nodiscard]] const Qwen4NvtxApi &nvtx_api() noexcept {
    static const Qwen4NvtxApi api = []() noexcept {
        Qwen4NvtxApi result;
        HMODULE      module = GetModuleHandleA("nvToolsExt64_1.dll");
        if (module == nullptr) { module = LoadLibraryA("nvToolsExt64_1.dll"); }
        if (module != nullptr) {
            result.push = reinterpret_cast<int (*)(const char *)>(
                GetProcAddress(module, "nvtxRangePushA"));
            result.pop = reinterpret_cast<int (*)(void)>(GetProcAddress(module, "nvtxRangePop"));
        }
        return result;
    }();
    return api;
}
void nvtx_push(const char *name) noexcept {
    const auto &api = nvtx_api();
    if (api.push != nullptr) { api.push(name); }
}
void nvtx_pop() noexcept {
    const auto &api = nvtx_api();
    if (api.pop != nullptr) { api.pop(); }
}
#else
void nvtx_push(const char *) noexcept {}
void nvtx_pop() noexcept {}
#endif

using MutJsonDoc = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;

constexpr double kBytesPerMiB = 1024.0 * 1024.0;
constexpr double kBytesPerGB  = 1e9;

void copy_tag(char *destination, size_t capacity, luisa::string_view source) noexcept {
    if (capacity == 0u) { return; }
    const size_t count = source.size() < capacity - 1u ? source.size() : capacity - 1u;
    if (count != 0u) { std::char_traits<char>::copy(destination, source.data(), count); }
    destination[count] = '\0';
}

template <typename T>
[[nodiscard]] T *ring_append(luisa::vector<T> &ring, uint64_t &written) noexcept {
    const uint64_t ordinal = written++;
    if (ring.empty()) { return nullptr; }
    auto &sample = ring[static_cast<size_t>(ordinal % ring.size())];
    sample       = T{};
    return &sample;
}

template <typename T, typename F>
void for_each_ring(const luisa::vector<T> &ring, uint64_t written, F &&function) {
    if (ring.empty()) { return; }
    const size_t count = static_cast<size_t>(written < ring.size() ? written : ring.size());
    const size_t first = written <= ring.size() ? 0u : static_cast<size_t>(written % ring.size());
    for (size_t i = 0u; i < count; ++i) { function(ring[(first + i) % ring.size()]); }
}

template <typename T>
[[nodiscard]] luisa::vector<T> ring_copy(const luisa::vector<T> &ring, uint64_t written) {
    // Every live slot holds a complete POD record, so the copy is one bulk
    // allocation filled in place (no per-sample reallocation).
    static_assert(std::is_trivially_copyable_v<T>);
    luisa::vector<T> out;
    const size_t     count = ring.empty() ? 0u : static_cast<size_t>(written < ring.size() ? written : ring.size());
    if (count != 0u) {
        auto *dst = static_cast<T *>(luisa::enlarge_by(out, count));
        for_each_ring(ring, written, [&dst](const T &sample) { *dst++ = sample; });
    }
    return out;
}

[[nodiscard]] uint64_t dropped_samples(uint64_t written, size_t capacity) noexcept {
    return written > capacity ? written - capacity : 0u;
}

[[nodiscard]] Status io_error(const char *message, const luisa::filesystem::path &path) {
    return Status::error(StatusCode::io_error, message, luisa::string{path.string()});
}

void csv_text(std::ostream &stream, const char *text) {
    stream << '"';
    for (const char *p = text; *p != '\0'; ++p) {
        if (*p == '"') {
            stream << "\"\"";
        } else {
            stream << *p;
        }
    }
    stream << '"';
}

[[nodiscard]] Status write_json_file(yyjson_mut_doc *doc, const luisa::filesystem::path &path) {
    const auto       filename = path.string();
    yyjson_write_err error{};
    if (!yyjson_mut_write_file(filename.c_str(), doc, YYJSON_WRITE_PRETTY, nullptr, &error)) {
        return Status::error(StatusCode::io_error,
                             error.msg == nullptr ? "failed to write benchmark JSON" : error.msg,
                             luisa::string{filename});
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Aggregation (shared by the console summary and summary.json).
// ---------------------------------------------------------------------------
struct KernelAggregate {
    luisa::string tag;
    uint32_t      layer{kQwen4BenchGlobalLayer};
    uint64_t      count{0};
    uint64_t      flops{0};
    uint64_t      bytes{0};
    double        record_ms{0.0};
    double        submit_sync_ms{0.0};
    [[nodiscard]] double time_basis(Qwen4BenchTimingMode mode) const noexcept {
        return mode == Qwen4BenchTimingMode::sync_per_kernel ? submit_sync_ms : record_ms;
    }
};

struct OffloadAggregate {
    uint64_t waves{0};
    uint64_t hits{0};
    uint64_t misses{0};
    uint64_t evictions{0};
    uint64_t upload_bytes{0};
    double   prepare_ms{0.0};
    [[nodiscard]] double hit_rate() const noexcept {
        const uint64_t total = hits + misses;
        return total == 0u ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
    }
};

struct FiberAggregate {
    uint64_t lookups{0};
    uint64_t tokens{0};
    uint64_t rows{0};
    uint64_t h2d_bytes{0};
    uint64_t cache_hits{0};
    uint64_t dedup_saved{0};
    double   hash_ms{0.0};
    double   fiber_wall_ms{0.0};
    double   wait_stall_ms{0.0};
    double   upload_ms{0.0};
    // Fraction of the fiber critical path that surfaced as a host stall. With
    // perfect Layer-0 overlap this tends to 0.
    [[nodiscard]] double stall_fraction() const noexcept {
        const double path = fiber_wall_ms + wait_stall_ms;
        return path <= 0.0 ? 0.0 : wait_stall_ms / path;
    }
};

struct MtpAggregate {
    uint64_t rounds{0};
    uint64_t depth_sum{0};
    uint64_t accepted_sum{0};
    double   draft_ms{0.0};
    double   verify_ms{0.0};
    double   rollback_ms{0.0};
    [[nodiscard]] double acceptance_rate() const noexcept {
        return depth_sum == 0u ? 0.0 : static_cast<double>(accepted_sum) / static_cast<double>(depth_sum);
    }
    [[nodiscard]] double tokens_per_round() const noexcept {
        return rounds == 0u ? 0.0 : 1.0 + static_cast<double>(accepted_sum) / static_cast<double>(rounds);
    }
};

struct PhaseAggregate {
    uint64_t count{0};
    uint64_t tokens{0};
    double   wall_ms{0.0};
};

struct Qwen4BenchAggregates {
    std::array<PhaseAggregate, 7>  phases{};
    luisa::vector<KernelAggregate> kernels; // sorted by time basis, descending
    OffloadAggregate               offload;
    FiberAggregate                 fiber;
    MtpAggregate                   mtp;
    double                         total_kernel_basis{0.0};
    bool                           has_mem{false};
    Qwen4MemSample                 latest_mem{};
};

[[nodiscard]] Qwen4BenchAggregates build_aggregates(const Qwen4BenchContext &context) {
    Qwen4BenchAggregates aggregates;
    const auto           mode = context.mode();
    for (const auto &sample : context.phase_samples()) {
        auto &phase   = aggregates.phases[static_cast<size_t>(sample.phase)];
        phase.count  += 1u;
        phase.tokens += sample.token_count;
        phase.wall_ms += sample.wall_ms;
    }
    for (const auto &sample : context.kernel_samples()) {
        auto it = std::find_if(aggregates.kernels.begin(), aggregates.kernels.end(),
                               [&](const KernelAggregate &aggregate) {
                                   return aggregate.layer == sample.layer && aggregate.tag == sample.tag;
                               });
        if (it == aggregates.kernels.end()) {
            KernelAggregate aggregate;
            aggregate.tag   = luisa::string{sample.tag};
            aggregate.layer = sample.layer;
            aggregates.kernels.emplace_back(std::move(aggregate));
            it = aggregates.kernels.end() - 1;
        }
        ++it->count;
        it->flops          += sample.flops;
        it->bytes          += sample.bytes;
        it->record_ms      += sample.record_ms;
        it->submit_sync_ms += sample.submit_sync_ms;
    }
    for (const auto &aggregate : aggregates.kernels) {
        aggregates.total_kernel_basis += aggregate.time_basis(mode);
    }
    std::sort(aggregates.kernels.begin(), aggregates.kernels.end(),
              [mode](const KernelAggregate &a, const KernelAggregate &b) {
                  return a.time_basis(mode) > b.time_basis(mode);
              });
    for (const auto &sample : context.offload_samples()) {
        ++aggregates.offload.waves;
        aggregates.offload.hits         += sample.hits;
        aggregates.offload.misses       += sample.misses;
        aggregates.offload.evictions    += sample.evictions;
        aggregates.offload.upload_bytes += sample.upload_bytes;
        aggregates.offload.prepare_ms   += sample.prepare_ms;
    }
    for (const auto &sample : context.fiber_samples()) {
        ++aggregates.fiber.lookups;
        aggregates.fiber.tokens        += sample.token_count;
        aggregates.fiber.rows          += sample.row_count;
        aggregates.fiber.h2d_bytes     += sample.h2d_bytes;
        aggregates.fiber.cache_hits    += sample.cache_hits;
        aggregates.fiber.dedup_saved   += sample.dedup_saved;
        aggregates.fiber.hash_ms       += sample.hash_ms;
        aggregates.fiber.fiber_wall_ms += sample.fiber_wall_ms;
        aggregates.fiber.wait_stall_ms += sample.wait_stall_ms;
        aggregates.fiber.upload_ms     += sample.upload_ms;
    }
    for (const auto &sample : context.mtp_samples()) {
        ++aggregates.mtp.rounds;
        aggregates.mtp.depth_sum    += sample.draft_depth;
        aggregates.mtp.accepted_sum += sample.accepted;
        aggregates.mtp.draft_ms     += sample.draft_ms;
        aggregates.mtp.verify_ms    += sample.verify_ms;
        aggregates.mtp.rollback_ms  += sample.rollback_ms;
    }
    const auto mem = context.mem_samples();
    if (!mem.empty()) {
        aggregates.has_mem    = true;
        aggregates.latest_mem = mem.back();
    }
    return aggregates;
}

[[nodiscard]] double tokens_per_second(uint64_t tokens, double wall_ms) noexcept {
    return wall_ms <= 0.0 ? 0.0 : static_cast<double>(tokens) / (wall_ms * 1e-3);
}

void append_layer(std::ostream &stream, uint32_t layer) {
    if (layer == kQwen4BenchGlobalLayer) {
        stream << "global";
    } else {
        stream << layer;
    }
}

[[nodiscard]] bool add_thread_metadata(yyjson_mut_doc *doc, yyjson_mut_val *events,
                                       const char *name, uint64_t tid) {
    auto *event = yyjson_mut_obj(doc);
    auto *args  = yyjson_mut_obj(doc);
    if (event == nullptr || args == nullptr) { return false; }
    bool ok = yyjson_mut_obj_add_str(doc, event, "name", "thread_name");
    ok      = yyjson_mut_obj_add_str(doc, event, "ph", "M") && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "pid", 1) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "tid", tid) && ok;
    ok      = yyjson_mut_obj_add_str(doc, args, "name", name) && ok;
    ok      = yyjson_mut_obj_add_val(doc, event, "args", args) && ok;
    ok      = yyjson_mut_arr_append(events, event) && ok;
    return ok;
}

[[nodiscard]] bool add_duration_event(yyjson_mut_doc *doc, yyjson_mut_val *events, const char *name,
                                      const char *category, uint64_t tid, double start_ms,
                                      double duration_ms) {
    auto *event = yyjson_mut_obj(doc);
    if (event == nullptr) { return false; }
    bool ok = yyjson_mut_obj_add_strncpy(doc, event, "name", name, std::char_traits<char>::length(name));
    ok      = yyjson_mut_obj_add_str(doc, event, "cat", category) && ok;
    ok      = yyjson_mut_obj_add_str(doc, event, "ph", "X") && ok;
    ok      = yyjson_mut_obj_add_real(doc, event, "ts", start_ms * 1000.0) && ok;
    ok      = yyjson_mut_obj_add_real(doc, event, "dur", duration_ms * 1000.0) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "pid", 1) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "tid", tid) && ok;
    ok      = yyjson_mut_arr_append(events, event) && ok;
    return ok;
}

[[nodiscard]] bool add_counter_event(yyjson_mut_doc *doc, yyjson_mut_val *events, const char *name,
                                     const char *unit, uint64_t tid, double time_ms, double value) {
    auto *event = yyjson_mut_obj(doc);
    auto *args  = yyjson_mut_obj(doc);
    if (event == nullptr || args == nullptr) { return false; }
    bool ok = yyjson_mut_obj_add_str(doc, event, "name", name);
    ok      = yyjson_mut_obj_add_str(doc, event, "ph", "C") && ok;
    ok      = yyjson_mut_obj_add_real(doc, event, "ts", time_ms * 1000.0) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "pid", 1) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "tid", tid) && ok;
    ok      = yyjson_mut_obj_add_real(doc, args, unit, value) && ok;
    ok      = yyjson_mut_obj_add_val(doc, event, "args", args) && ok;
    ok      = yyjson_mut_arr_append(events, event) && ok;
    return ok;
}

} // namespace

Qwen4BenchContext::Qwen4BenchContext(Qwen4BenchTimingMode mode, Qwen4BenchCapacities capacities) {
    init(mode, capacities);
}

void Qwen4BenchContext::init(Qwen4BenchTimingMode mode, Qwen4BenchCapacities capacities) {
    _mode           = mode;
    _phase_open     = false;
    _current_phase  = Qwen4BenchPhase::startup;
    _current_step   = 0u;
    _active_phase   = Qwen4PhaseSample{};
    _vram_peak_tracked = 0u;
    // The rings are reuse-only scratch: every slot is read exclusively through
    // for_each_ring (which never touches more than the appended prefix) and every
    // appended slot is fully overwritten by ring_append's `sample = T{}` plus the
    // caller's field writes, so the capacity never needs a zero fill.
    static_assert(std::is_trivially_copyable_v<Qwen4KernelSample>);
    static_assert(std::is_trivially_copyable_v<Qwen4HostSample>);
    static_assert(std::is_trivially_copyable_v<Qwen4PhaseSample>);
    static_assert(std::is_trivially_copyable_v<Qwen4MemSample>);
    static_assert(std::is_trivially_copyable_v<Qwen4OffloadSample>);
    static_assert(std::is_trivially_copyable_v<Qwen4FiberSample>);
    static_assert(std::is_trivially_copyable_v<Qwen4MtpSample>);
    luisa::vector_resize(_kernel_samples, capacities.kernel_samples);
    luisa::vector_resize(_host_samples, capacities.host_samples);
    luisa::vector_resize(_phase_samples, capacities.phase_samples);
    luisa::vector_resize(_mem_samples, capacities.mem_samples);
    luisa::vector_resize(_offload_samples, capacities.offload_samples);
    luisa::vector_resize(_fiber_samples, capacities.fiber_samples);
    luisa::vector_resize(_mtp_samples, capacities.mtp_samples);
    _kernel_written  = 0u;
    _host_written    = 0u;
    _phase_written   = 0u;
    _mem_written     = 0u;
    _offload_written = 0u;
    _fiber_written   = 0u;
    _mtp_written     = 0u;
    _origin.tic();
    _phase_clock.tic();
}

void Qwen4BenchContext::begin_phase(Qwen4BenchPhase phase, uint64_t step_idx, uint64_t token_count) noexcept {
    if (_phase_open) { end_phase(); }
    _current_phase           = phase;
    _current_step            = step_idx;
    _active_phase            = Qwen4PhaseSample{};
    _active_phase.phase      = phase;
    _active_phase.step       = step_idx;
    _active_phase.token_count = token_count;
    _active_phase.start_ms   = _now_ms();
    _phase_open              = true;
    _phase_clock.tic();
    nvtx_push(qwen4_bench_phase_name(phase));
}

void Qwen4BenchContext::end_phase() noexcept {
    if (!_phase_open) { return; }
    _active_phase.wall_ms = _phase_clock.toc();
    if (auto *sample = ring_append(_phase_samples, _phase_written)) { *sample = _active_phase; }
    _phase_open = false;
    nvtx_pop();
}

void Qwen4BenchContext::record_host_scope(luisa::string_view tag, uint32_t layer, double start_ms,
                                          double duration_ms) noexcept {
    if (auto *sample = ring_append(_host_samples, _host_written)) {
        sample->step        = _current_step;
        sample->ordinal     = _host_written - 1u;
        sample->time_ms     = start_ms;
        sample->duration_ms = duration_ms;
        sample->layer       = layer;
        sample->phase       = _current_phase;
        copy_tag(sample->tag, kQwen4BenchTagCapacity, tag);
    }
}

void Qwen4BenchContext::record_fiber_sample(luisa::string_view tag, uint64_t token_count,
                                            uint64_t row_count, uint32_t worker_count, double hash_ms,
                                            double fiber_wall_ms, double wait_stall_ms, double upload_ms,
                                            uint64_t h2d_bytes, uint64_t cache_hits,
                                            uint64_t dedup_saved) noexcept {
    if (auto *sample = ring_append(_fiber_samples, _fiber_written)) {
        sample->step           = _current_step;
        sample->ordinal        = _fiber_written - 1u;
        sample->time_ms        = _now_ms();
        sample->token_count    = token_count;
        sample->row_count      = row_count;
        sample->worker_count   = worker_count;
        sample->hash_ms        = hash_ms;
        sample->fiber_wall_ms  = fiber_wall_ms;
        sample->wait_stall_ms  = wait_stall_ms;
        sample->upload_ms      = upload_ms;
        sample->h2d_bytes      = h2d_bytes;
        sample->cache_hits     = cache_hits;
        sample->dedup_saved    = dedup_saved;
        copy_tag(sample->tag, kQwen4BenchTagCapacity, tag);
    }
}

void Qwen4BenchContext::record_offload_sample(uint32_t layer, bool is_mtp, uint32_t wave_idx,
                                              uint64_t hits, uint64_t misses, uint64_t evictions,
                                              uint64_t upload_bytes, double prepare_ms) noexcept {
    if (auto *sample = ring_append(_offload_samples, _offload_written)) {
        sample->step         = _current_step;
        sample->ordinal      = _offload_written - 1u;
        sample->time_ms      = _now_ms();
        sample->layer        = layer;
        sample->wave_idx     = wave_idx;
        sample->is_mtp       = is_mtp;
        sample->hits         = hits;
        sample->misses       = misses;
        sample->evictions    = evictions;
        sample->upload_bytes = upload_bytes;
        sample->prepare_ms   = prepare_ms;
    }
}

void Qwen4BenchContext::record_mem_sample(luisa::string_view tag, uint32_t layer,
                                          const Qwen4MemSnapshot &snapshot) noexcept {
    Qwen4MemSnapshot filled = snapshot;
    // The OS process counters are the one number the engine cannot know on its
    // own; fill them when the caller left them at 0.
    if (filled.host_process_rss == 0u || filled.host_peak_rss == 0u) {
        uint64_t rss = 0u, peak = 0u;
        if (qwen4_query_process_memory(rss, peak)) {
            if (filled.host_process_rss == 0u) { filled.host_process_rss = rss; }
            if (filled.host_peak_rss == 0u) { filled.host_peak_rss = peak; }
        }
    }
    // Session high-water mark of the tracked device total; a caller-provided
    // larger peak always wins.
    if (filled.vram_total_tracked > _vram_peak_tracked) { _vram_peak_tracked = filled.vram_total_tracked; }
    if (filled.vram_peak_tracked < _vram_peak_tracked) { filled.vram_peak_tracked = _vram_peak_tracked; }
    if (auto *sample = ring_append(_mem_samples, _mem_written)) {
        sample->step     = _current_step;
        sample->ordinal  = _mem_written - 1u;
        sample->time_ms  = _now_ms();
        sample->layer    = layer;
        sample->phase    = _current_phase;
        sample->snapshot = filled;
        copy_tag(sample->tag, kQwen4BenchTagCapacity, tag);
    }
}

void Qwen4BenchContext::record_mtp_round(uint64_t round_idx, uint32_t draft_depth, uint32_t accepted,
                                         double draft_ms, double verify_ms, double rollback_ms) noexcept {
    if (auto *sample = ring_append(_mtp_samples, _mtp_written)) {
        sample->ordinal      = _mtp_written - 1u;
        sample->time_ms      = _now_ms();
        sample->round_idx    = round_idx;
        sample->draft_depth  = draft_depth;
        sample->accepted     = accepted;
        sample->draft_ms     = draft_ms;
        sample->verify_ms    = verify_ms;
        sample->rollback_ms  = rollback_ms;
    }
}

void Qwen4BenchContext::_record_kernel_sample(luisa::string_view tag, uint32_t layer, uint64_t flops,
                                              uint64_t bytes, double record_ms,
                                              double submit_sync_ms) noexcept {
    if (auto *sample = ring_append(_kernel_samples, _kernel_written)) {
        sample->step           = _current_step;
        sample->ordinal        = _kernel_written - 1u;
        sample->time_ms        = _now_ms();
        sample->record_ms      = record_ms;
        sample->gpu_ms         = 0.0; // never mislabel a host interval as GPU time
        sample->submit_sync_ms = submit_sync_ms;
        sample->flops          = flops;
        sample->bytes          = bytes;
        sample->layer          = layer;
        sample->mode           = _mode;
        sample->phase          = _current_phase;
        copy_tag(sample->tag, kQwen4BenchTagCapacity, tag);
    }
}

luisa::vector<Qwen4KernelSample> Qwen4BenchContext::kernel_samples() const {
    return ring_copy(_kernel_samples, _kernel_written);
}
luisa::vector<Qwen4HostSample> Qwen4BenchContext::host_samples() const {
    return ring_copy(_host_samples, _host_written);
}
luisa::vector<Qwen4PhaseSample> Qwen4BenchContext::phase_samples() const {
    return ring_copy(_phase_samples, _phase_written);
}
luisa::vector<Qwen4MemSample> Qwen4BenchContext::mem_samples() const {
    return ring_copy(_mem_samples, _mem_written);
}
luisa::vector<Qwen4OffloadSample> Qwen4BenchContext::offload_samples() const {
    return ring_copy(_offload_samples, _offload_written);
}
luisa::vector<Qwen4FiberSample> Qwen4BenchContext::fiber_samples() const {
    return ring_copy(_fiber_samples, _fiber_written);
}
luisa::vector<Qwen4MtpSample> Qwen4BenchContext::mtp_samples() const {
    return ring_copy(_mtp_samples, _mtp_written);
}

Qwen4HostScope::Qwen4HostScope(Qwen4BenchContext &context, luisa::string_view tag, uint32_t layer) noexcept
    : _context{&context}, _layer{layer} {
    copy_tag(_tag, kQwen4BenchTagCapacity, tag);
    _start_ms = _context->_now_ms();
    _clock.tic();
    nvtx_push(_tag);
}

Qwen4HostScope::~Qwen4HostScope() noexcept {
    if (_context != nullptr) { _context->record_host_scope(_tag, _layer, _start_ms, _clock.toc()); }
    nvtx_pop();
}

[[nodiscard]] luisa::string Qwen4BenchContext::format_console_summary() const {
    const auto   aggregates = build_aggregates(*this);
    const auto   mode       = _mode;
    std::ostringstream out;
    out << std::setprecision(12);
    out << "================ Qwen4 Benchmark Summary ================\n";
    out << "timing_mode: " << qwen4_bench_timing_mode_report_name(mode) << '\n';
    if (mode == Qwen4BenchTimingMode::async_phase) {
        out << "note: async_phase records host record_ms only; gpu_ms == 0 and submit_sync_ms == 0 "
               "by design (no per-kernel sync bubbles added).\n";
    } else {
        out << "note: sync_per_kernel submit_sync_ms values are HOST WALL intervals "
               "(submit+execute+synchronize); they are not hardware GPU timestamps and must not be "
               "summed as normal-mode throughput.\n";
    }
    out << "samples: phases=" << phase_sample_count() << " kernels=" << kernel_sample_count()
        << " host_scopes=" << host_sample_count() << " mem=" << mem_sample_count()
        << " offload=" << offload_sample_count() << " fiber=" << fiber_sample_count()
        << " mtp_rounds=" << mtp_sample_count() << '\n';
    out << "dropped (ring overflow): kernels="
        << dropped_samples(_kernel_written, _kernel_samples.size())
        << " host=" << dropped_samples(_host_written, _host_samples.size())
        << " phases=" << dropped_samples(_phase_written, _phase_samples.size())
        << " mem=" << dropped_samples(_mem_written, _mem_samples.size())
        << " offload=" << dropped_samples(_offload_written, _offload_samples.size())
        << " fiber=" << dropped_samples(_fiber_written, _fiber_samples.size())
        << " mtp=" << dropped_samples(_mtp_written, _mtp_samples.size()) << '\n';

    out << "\n-- Phase wall times (end-to-end) --\n";
    out << std::left << std::setw(16) << "phase" << std::right << std::setw(5) << "count"
        << std::setw(10) << "tokens" << std::setw(13) << "wall_ms" << std::setw(11) << "tok/s"
        << '\n';
    for (size_t i = 0u; i < aggregates.phases.size(); ++i) {
        const auto &phase = aggregates.phases[i];
        if (phase.count == 0u) { continue; }
        out << std::left << std::setw(16) << qwen4_bench_phase_name(static_cast<Qwen4BenchPhase>(i))
            << std::right << std::setw(5) << phase.count << std::setw(10) << phase.tokens
            << std::setw(13) << phase.wall_ms;
        if (phase.tokens != 0u && phase.wall_ms > 0.0) {
            out << std::setw(11) << tokens_per_second(phase.tokens, phase.wall_ms);
        } else {
            out << std::setw(11) << '-';
        }
        out << '\n';
    }

    out << "\n-- Top-15 bottlenecks by % time (basis: "
        << (mode == Qwen4BenchTimingMode::sync_per_kernel ? "submit_sync_ms host wall" : "record_ms host record")
        << ") --\n";
    out << std::setw(2) << "#" << "  " << std::left << std::setw(32) << "tag" << std::right
        << std::setw(8) << "layer" << std::setw(8) << "count" << std::setw(12) << "total_ms"
        << std::setw(8) << "pct" << std::setw(9) << "GB/s" << std::setw(10) << "TFLOP/s" << '\n';
    const size_t top_count = aggregates.kernels.size() < 15u ? aggregates.kernels.size() : 15u;
    for (size_t i = 0u; i < top_count; ++i) {
        const auto  &aggregate = aggregates.kernels[i];
        const double basis     = aggregate.time_basis(mode);
        const double pct       = aggregates.total_kernel_basis > 0.0
                                     ? 100.0 * basis / aggregates.total_kernel_basis
                                     : 0.0;
        out << std::setw(2) << (i + 1u) << "  " << std::left << std::setw(32) << aggregate.tag.c_str()
            << std::right;
        if (aggregate.layer == kQwen4BenchGlobalLayer) {
            out << std::setw(8) << "global";
        } else {
            out << std::setw(8) << aggregate.layer;
        }
        out << std::setw(8) << aggregate.count << std::setw(12) << basis << std::setw(8) << pct << '%';
        if (mode == Qwen4BenchTimingMode::sync_per_kernel && aggregate.submit_sync_ms > 0.0) {
            const double seconds = aggregate.submit_sync_ms * 1e-3;
            out << std::setw(9) << (aggregate.bytes / seconds / kBytesPerGB) << std::setw(10)
                << (aggregate.flops / seconds / 1e12);
        } else {
            out << std::setw(9) << '-' << std::setw(10) << '-';
        }
        out << '\n';
    }
    if (mode == Qwen4BenchTimingMode::async_phase) {
        out << "(async_phase: per-kernel GB/s and TFLOP/s are intentionally blank; only "
               "sync_per_kernel host-wall samples can carry them)\n";
    }

    out << "\n-- MoE weight offload (ReadOnlyBufferManager) --\n";
    out << "waves=" << aggregates.offload.waves << " hits=" << aggregates.offload.hits
        << " misses=" << aggregates.offload.misses << " hit_rate="
        << 100.0 * aggregates.offload.hit_rate() << "%"
        << " evictions=" << aggregates.offload.evictions << '\n';
    out << "PCIe H2D upload=" << static_cast<double>(aggregates.offload.upload_bytes) / kBytesPerGB
        << " GB prepare=" << aggregates.offload.prepare_ms << " ms\n";

    out << "\n-- N-gram host-fiber overlap --\n";
    out << "lookups=" << aggregates.fiber.lookups << " tokens=" << aggregates.fiber.tokens
        << " rows=" << aggregates.fiber.rows << '\n';
    out << "hash=" << aggregates.fiber.hash_ms << " ms fiber_wall=" << aggregates.fiber.fiber_wall_ms
        << " ms wait_stall=" << aggregates.fiber.wait_stall_ms << " ms ("
        << 100.0 * aggregates.fiber.stall_fraction() << "% of fiber path) upload="
        << aggregates.fiber.upload_ms << " ms h2d="
        << static_cast<double>(aggregates.fiber.h2d_bytes) / kBytesPerGB << " GB\n";
    out << "cache_hits=" << aggregates.fiber.cache_hits << " dedup_saved=" << aggregates.fiber.dedup_saved
        << '\n';

    out << "\n-- MTP speculative decoding --\n";
    out << "rounds=" << aggregates.mtp.rounds << " accepted=" << aggregates.mtp.accepted_sum
        << " acceptance=" << 100.0 * aggregates.mtp.acceptance_rate()
        << "% tokens/round=" << aggregates.mtp.tokens_per_round() << '\n';
    out << "draft=" << aggregates.mtp.draft_ms << " ms verify=" << aggregates.mtp.verify_ms
        << " ms rollback=" << aggregates.mtp.rollback_ms << " ms\n";

    out << "\n-- Memory breakdown (MiB";
    if (aggregates.has_mem) {
        out << ", latest sample '" << aggregates.latest_mem.tag << "' @layer ";
        append_layer(out, aggregates.latest_mem.layer);
    }
    out << ") --\n";
    if (aggregates.has_mem) {
        const auto &snapshot = aggregates.latest_mem.snapshot;
        const auto  row      = [&out](const char *name, uint64_t bytes) {
            out << std::left << std::setw(28) << name << std::right << std::setw(14)
                << (static_cast<double>(bytes) / kBytesPerMiB) << '\n';
        };
        row("VRAM persistent_weights", snapshot.vram_persistent_weights);
        row("VRAM offload_resident", snapshot.vram_offload_resident);
        row("VRAM offload_free_heaps", snapshot.vram_offload_free_heaps);
        row("VRAM ngram_device", snapshot.vram_ngram_device);
        row("VRAM qsa_kv_committed", snapshot.vram_qsa_kv_committed);
        row("VRAM qsa_indexer", snapshot.vram_qsa_indexer);
        row("VRAM gdn_state", snapshot.vram_gdn_state);
        row("VRAM ple_state", snapshot.vram_ple_state);
        row("VRAM activations", snapshot.vram_activations);
        row("VRAM mtp_state", snapshot.vram_mtp_state);
        row("VRAM total_tracked", snapshot.vram_total_tracked);
        row("VRAM peak_tracked", snapshot.vram_peak_tracked);
        row("VRAM backend_free", snapshot.vram_backend_free);
        row("VRAM backend_total", snapshot.vram_backend_total);
        row("Host offload_retained", snapshot.host_offload_weights);
        row("Host ngram_table", snapshot.host_ngram_table);
        row("Host pinned_staging", snapshot.host_pinned_staging);
        row("Host workspace", snapshot.host_workspace);
        row("Host process_rss", snapshot.host_process_rss);
        row("Host peak_rss", snapshot.host_peak_rss);
    } else {
        out << "(no memory samples recorded)\n";
    }
    const auto text = out.str();
    return luisa::string{text.data(), text.size()};
}

[[nodiscard]] Status Qwen4BenchContext::write_steps_csv(const luisa::filesystem::path &path) const {
    std::ofstream output{path, std::ios::binary | std::ios::trunc};
    if (!output) { return io_error("cannot open benchmark step CSV", path); }
    output << std::setprecision(12)
           << "ordinal,step,phase,token_count,start_ms,wall_ms,tokens_per_sec\n";
    for_each_ring(_phase_samples, _phase_written, [&](const Qwen4PhaseSample &sample) {
        output << sample.ordinal << ',' << sample.step << ',' << qwen4_bench_phase_name(sample.phase)
               << ',' << sample.token_count << ',' << sample.start_ms << ',' << sample.wall_ms << ','
               << tokens_per_second(sample.token_count, sample.wall_ms) << '\n';
    });
    output.flush();
    if (!output) { return io_error("failed while writing benchmark step CSV", path); }
    return Status::success();
}

[[nodiscard]] Status Qwen4BenchContext::write_kernels_csv(const luisa::filesystem::path &path) const {
    std::ofstream output{path, std::ios::binary | std::ios::trunc};
    if (!output) { return io_error("cannot open benchmark kernel CSV", path); }
    output << std::setprecision(12)
           << "ordinal,step,phase,mode,layer,tag,record_ms,gpu_ms,submit_sync_ms,flops,bytes,"
              "gb_per_s,tflop_per_s\n";
    for_each_ring(_kernel_samples, _kernel_written, [&](const Qwen4KernelSample &sample) {
        output << sample.ordinal << ',' << sample.step << ',' << qwen4_bench_phase_name(sample.phase)
               << ',' << qwen4_bench_timing_mode_name(sample.mode) << ',';
        append_layer(output, sample.layer);
        output << ',';
        csv_text(output, sample.tag);
        // gpu_ms is always 0: no hardware GPU timestamps are claimed. The
        // effective rates below come from the sync_per_kernel host wall
        // interval and are 0 in async_phase (no per-kernel sync was taken).
        const double seconds = sample.submit_sync_ms * 1e-3;
        const double gb_s    = seconds > 0.0 ? sample.bytes / seconds / kBytesPerGB : 0.0;
        const double tflops  = seconds > 0.0 ? sample.flops / seconds / 1e12 : 0.0;
        output << ',' << sample.record_ms << ',' << sample.gpu_ms << ',' << sample.submit_sync_ms
               << ',' << sample.flops << ',' << sample.bytes << ',' << gb_s << ',' << tflops << '\n';
    });
    output.flush();
    if (!output) { return io_error("failed while writing benchmark kernel CSV", path); }
    return Status::success();
}

[[nodiscard]] Status Qwen4BenchContext::write_memory_csv(const luisa::filesystem::path &path) const {
    std::ofstream output{path, std::ios::binary | std::ios::trunc};
    if (!output) { return io_error("cannot open benchmark memory CSV", path); }
    output << "ordinal,step,phase,layer,tag,time_ms,"
              "vram_persistent_weights,vram_offload_resident,vram_offload_free_heaps,vram_ngram_device,"
              "vram_qsa_kv_committed,vram_qsa_indexer,vram_gdn_state,vram_ple_state,vram_activations,"
              "vram_mtp_state,vram_total_tracked,vram_peak_tracked,vram_backend_free,vram_backend_total,"
              "host_offload_weights,host_ngram_table,host_pinned_staging,host_workspace,"
              "host_process_rss,host_peak_rss\n";
    for_each_ring(_mem_samples, _mem_written, [&](const Qwen4MemSample &sample) {
        const auto &s = sample.snapshot;
        output << sample.ordinal << ',' << sample.step << ',' << qwen4_bench_phase_name(sample.phase)
               << ',';
        append_layer(output, sample.layer);
        output << ',';
        csv_text(output, sample.tag);
        output << ',' << sample.time_ms << ',' << s.vram_persistent_weights << ','
               << s.vram_offload_resident << ',' << s.vram_offload_free_heaps << ','
               << s.vram_ngram_device << ',' << s.vram_qsa_kv_committed << ',' << s.vram_qsa_indexer
               << ',' << s.vram_gdn_state << ',' << s.vram_ple_state << ',' << s.vram_activations
               << ',' << s.vram_mtp_state << ',' << s.vram_total_tracked << ',' << s.vram_peak_tracked
               << ',' << s.vram_backend_free << ',' << s.vram_backend_total << ','
               << s.host_offload_weights << ',' << s.host_ngram_table << ',' << s.host_pinned_staging
               << ',' << s.host_workspace << ',' << s.host_process_rss << ',' << s.host_peak_rss
               << '\n';
    });
    output.flush();
    if (!output) { return io_error("failed while writing benchmark memory CSV", path); }
    return Status::success();
}

[[nodiscard]] Status Qwen4BenchContext::write_summary_json(
    const luisa::filesystem::path &path,
    const luisa::unordered_map<luisa::string, luisa::string> &metadata) const {
    const auto aggregates = build_aggregates(*this);

    MutJsonDoc doc{yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free};
    if (!doc) { return Status::error(StatusCode::out_of_memory, "cannot allocate benchmark summary document"); }
    auto *root            = yyjson_mut_obj(doc.get());
    auto *metadata_object = yyjson_mut_obj(doc.get());
    auto *counts_object   = yyjson_mut_obj(doc.get());
    auto *dropped_object  = yyjson_mut_obj(doc.get());
    auto *phases_object   = yyjson_mut_obj(doc.get());
    auto *kernels_array   = yyjson_mut_arr(doc.get());
    auto *offload_object  = yyjson_mut_obj(doc.get());
    auto *fiber_object    = yyjson_mut_obj(doc.get());
    auto *mtp_object      = yyjson_mut_obj(doc.get());
    auto *memory_object   = yyjson_mut_obj(doc.get());
    if (root == nullptr || metadata_object == nullptr || counts_object == nullptr ||
        dropped_object == nullptr || phases_object == nullptr || kernels_array == nullptr ||
        offload_object == nullptr || fiber_object == nullptr || mtp_object == nullptr ||
        memory_object == nullptr) {
        return Status::error(StatusCode::out_of_memory, "cannot allocate benchmark summary objects");
    }
    yyjson_mut_doc_set_root(doc.get(), root);
    bool ok = yyjson_mut_obj_add_str(doc.get(), root, "timing_mode",
                                     qwen4_bench_timing_mode_report_name(_mode));
    ok = yyjson_mut_obj_add_str(doc.get(), root, "timing_mode_note",
                                _mode == Qwen4BenchTimingMode::sync_per_kernel
                                    ? "submit_sync_ms values are host wall intervals "
                                      "(submit+execute+synchronize), not hardware GPU timestamps; "
                                      "never sum them as normal-mode throughput"
                                    : "async_phase records host record_ms only; gpu_ms == 0 and "
                                      "submit_sync_ms == 0 by design") &&
         ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "metadata", metadata_object) && ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "counts", counts_object) && ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "dropped_samples", dropped_object) && ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "phase_wall_ms", phases_object) && ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "top_kernels", kernels_array) && ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "offload", offload_object) && ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "fiber", fiber_object) && ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "mtp", mtp_object) && ok;
    ok = yyjson_mut_obj_add_val(doc.get(), root, "memory", memory_object) && ok;
    for (const auto &[key, value] : metadata) {
        auto *json_key   = yyjson_mut_strncpy(doc.get(), key.data(), key.size());
        auto *json_value = yyjson_mut_strncpy(doc.get(), value.data(), value.size());
        ok               = ok && json_key != nullptr && json_value != nullptr;
        if (ok) { ok = yyjson_mut_obj_add(metadata_object, json_key, json_value); }
    }
    ok = yyjson_mut_obj_add_uint(doc.get(), counts_object, "phases", phase_sample_count()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), counts_object, "kernels", kernel_sample_count()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), counts_object, "host_scopes", host_sample_count()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), counts_object, "mem_samples", mem_sample_count()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), counts_object, "offload_samples", offload_sample_count()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), counts_object, "fiber_samples", fiber_sample_count()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), counts_object, "mtp_rounds", mtp_sample_count()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "kernels",
                                 dropped_samples(_kernel_written, _kernel_samples.size())) &&
         ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "host",
                                 dropped_samples(_host_written, _host_samples.size())) &&
         ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "phases",
                                 dropped_samples(_phase_written, _phase_samples.size())) &&
         ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "memory",
                                 dropped_samples(_mem_written, _mem_samples.size())) &&
         ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "offload",
                                 dropped_samples(_offload_written, _offload_samples.size())) &&
         ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "fiber",
                                 dropped_samples(_fiber_written, _fiber_samples.size())) &&
         ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "mtp",
                                 dropped_samples(_mtp_written, _mtp_samples.size())) &&
         ok;
    for (size_t i = 0u; i < aggregates.phases.size(); ++i) {
        const auto &phase = aggregates.phases[i];
        if (phase.count == 0u) { continue; }
        ok = yyjson_mut_obj_add_real(doc.get(), phases_object,
                                     qwen4_bench_phase_name(static_cast<Qwen4BenchPhase>(i)),
                                     phase.wall_ms) &&
             ok;
    }
    const size_t top_count = aggregates.kernels.size() < 15u ? aggregates.kernels.size() : 15u;
    for (size_t i = 0u; i < top_count; ++i) {
        const auto &aggregate = aggregates.kernels[i];
        auto       *item      = yyjson_mut_obj(doc.get());
        ok                    = ok && item != nullptr;
        if (!ok) { break; }
        ok = yyjson_mut_obj_add_strncpy(doc.get(), item, "tag", aggregate.tag.data(),
                                        aggregate.tag.size()) &&
             ok;
        if (aggregate.layer == kQwen4BenchGlobalLayer) {
            ok = yyjson_mut_obj_add_str(doc.get(), item, "layer", "global") && ok;
        } else {
            ok = yyjson_mut_obj_add_uint(doc.get(), item, "layer", aggregate.layer) && ok;
        }
        ok = yyjson_mut_obj_add_str(doc.get(), item, "mode", qwen4_bench_timing_mode_name(_mode)) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), item, "count", aggregate.count) && ok;
        ok = yyjson_mut_obj_add_real(doc.get(), item, "record_ms", aggregate.record_ms) && ok;
        ok = yyjson_mut_obj_add_real(doc.get(), item, "submit_sync_ms", aggregate.submit_sync_ms) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), item, "flops", aggregate.flops) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), item, "bytes", aggregate.bytes) && ok;
        ok = yyjson_mut_obj_add_real(doc.get(), item, "pct_of_time",
                                     aggregates.total_kernel_basis > 0.0
                                         ? 100.0 * aggregate.time_basis(_mode) / aggregates.total_kernel_basis
                                         : 0.0) &&
             ok;
        ok = yyjson_mut_arr_append(kernels_array, item) && ok;
    }
    ok = yyjson_mut_obj_add_uint(doc.get(), offload_object, "waves", aggregates.offload.waves) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), offload_object, "hits", aggregates.offload.hits) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), offload_object, "misses", aggregates.offload.misses) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), offload_object, "hit_rate", aggregates.offload.hit_rate()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), offload_object, "evictions", aggregates.offload.evictions) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), offload_object, "upload_bytes",
                                 aggregates.offload.upload_bytes) &&
         ok;
    ok = yyjson_mut_obj_add_real(doc.get(), offload_object, "prepare_ms", aggregates.offload.prepare_ms) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), fiber_object, "lookups", aggregates.fiber.lookups) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), fiber_object, "tokens", aggregates.fiber.tokens) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), fiber_object, "rows", aggregates.fiber.rows) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), fiber_object, "hash_ms", aggregates.fiber.hash_ms) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), fiber_object, "fiber_wall_ms",
                                 aggregates.fiber.fiber_wall_ms) &&
         ok;
    ok = yyjson_mut_obj_add_real(doc.get(), fiber_object, "wait_stall_ms",
                                 aggregates.fiber.wait_stall_ms) &&
         ok;
    ok = yyjson_mut_obj_add_real(doc.get(), fiber_object, "stall_fraction",
                                 aggregates.fiber.stall_fraction()) &&
         ok;
    ok = yyjson_mut_obj_add_real(doc.get(), fiber_object, "upload_ms", aggregates.fiber.upload_ms) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), fiber_object, "h2d_bytes", aggregates.fiber.h2d_bytes) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), fiber_object, "cache_hits", aggregates.fiber.cache_hits) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), fiber_object, "dedup_saved", aggregates.fiber.dedup_saved) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), mtp_object, "rounds", aggregates.mtp.rounds) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), mtp_object, "accepted", aggregates.mtp.accepted_sum) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), mtp_object, "acceptance_rate",
                                 aggregates.mtp.acceptance_rate()) &&
         ok;
    ok = yyjson_mut_obj_add_real(doc.get(), mtp_object, "tokens_per_round",
                                 aggregates.mtp.tokens_per_round()) &&
         ok;
    ok = yyjson_mut_obj_add_real(doc.get(), mtp_object, "draft_ms", aggregates.mtp.draft_ms) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), mtp_object, "verify_ms", aggregates.mtp.verify_ms) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), mtp_object, "rollback_ms", aggregates.mtp.rollback_ms) && ok;
    if (aggregates.has_mem) {
        const auto &s = aggregates.latest_mem.snapshot;
        ok = yyjson_mut_obj_add_strncpy(doc.get(), memory_object, "tag", aggregates.latest_mem.tag,
                                        std::char_traits<char>::length(aggregates.latest_mem.tag)) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_persistent_weights",
                                     s.vram_persistent_weights) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_offload_resident",
                                     s.vram_offload_resident) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_offload_free_heaps",
                                     s.vram_offload_free_heaps) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_ngram_device", s.vram_ngram_device) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_qsa_kv_committed",
                                     s.vram_qsa_kv_committed) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_qsa_indexer", s.vram_qsa_indexer) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_gdn_state", s.vram_gdn_state) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_ple_state", s.vram_ple_state) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_activations", s.vram_activations) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_mtp_state", s.vram_mtp_state) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_total_tracked",
                                     s.vram_total_tracked) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_peak_tracked", s.vram_peak_tracked) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_backend_free", s.vram_backend_free) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "vram_backend_total",
                                     s.vram_backend_total) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "host_offload_weights",
                                     s.host_offload_weights) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "host_ngram_table", s.host_ngram_table) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "host_pinned_staging",
                                     s.host_pinned_staging) &&
             ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "host_workspace", s.host_workspace) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "host_process_rss", s.host_process_rss) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), memory_object, "host_peak_rss", s.host_peak_rss) && ok;
    }
    if (!ok) { return Status::error(StatusCode::out_of_memory, "cannot append benchmark summary fields"); }
    return write_json_file(doc.get(), path);
}

[[nodiscard]] Status Qwen4BenchContext::write_chrome_trace_json(const luisa::filesystem::path &path) const {
    MutJsonDoc doc{yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free};
    if (!doc) { return Status::error(StatusCode::out_of_memory, "cannot allocate Chrome trace document"); }
    auto *root   = yyjson_mut_obj(doc.get());
    auto *events = yyjson_mut_arr(doc.get());
    if (root == nullptr || events == nullptr) {
        return Status::error(StatusCode::out_of_memory, "cannot allocate Chrome trace root");
    }
    yyjson_mut_doc_set_root(doc.get(), root);
    // Track 0: main host thread; Track 1: luisa::fiber N-gram workers; Track 2:
    // GPU stream dispatches. Counters ride their own tids (3/4/5).
    bool ok = yyjson_mut_obj_add_str(doc.get(), root, "displayTimeUnit", "ms");
    ok      = yyjson_mut_obj_add_val(doc.get(), root, "traceEvents", events) && ok;
    ok      = add_thread_metadata(doc.get(), events, "Main Host Thread", 0) && ok;
    ok      = add_thread_metadata(doc.get(), events, "luisa::fiber N-Gram Workers", 1) && ok;
    ok      = add_thread_metadata(doc.get(), events, "GPU Stream Dispatches", 2) && ok;
    if (!ok) { return Status::error(StatusCode::out_of_memory, "cannot append Chrome trace metadata"); }

    for_each_ring(_phase_samples, _phase_written, [&](const Qwen4PhaseSample &sample) {
        if (ok) {
            ok = add_duration_event(doc.get(), events, qwen4_bench_phase_name(sample.phase), "Phase", 0,
                                    sample.start_ms, sample.wall_ms);
        }
    });
    for_each_ring(_host_samples, _host_written, [&](const Qwen4HostSample &sample) {
        if (ok) {
            ok = add_duration_event(doc.get(), events, sample.tag, "Host", 0, sample.time_ms,
                                    sample.duration_ms);
        }
    });
    for_each_ring(_offload_samples, _offload_written, [&](const Qwen4OffloadSample &sample) {
        if (ok) {
            ok = add_duration_event(doc.get(), events, sample.is_mtp ? "moe.offload_prepare.mtp" : "moe.offload_prepare",
                                    "Offload", 0, sample.time_ms, sample.prepare_ms);
        }
        // Running per-wave hit-rate counter (skipped when the wave had no lookups).
        if (ok && sample.hits + sample.misses != 0u) {
            const double rate = 100.0 * static_cast<double>(sample.hits) /
                                static_cast<double>(sample.hits + sample.misses);
            ok = add_counter_event(doc.get(), events, "MoE Cache Hit Rate (%)", "%", 4, sample.time_ms, rate);
        }
    });
    for_each_ring(_mtp_samples, _mtp_written, [&](const Qwen4MtpSample &sample) {
        if (ok) {
            ok = add_duration_event(doc.get(), events, "mtp.round", "MTP", 0, sample.time_ms,
                                    sample.draft_ms + sample.verify_ms + sample.rollback_ms);
        }
    });
    for_each_ring(_fiber_samples, _fiber_written, [&](const Qwen4FiberSample &sample) {
        if (ok) {
            ok = add_duration_event(doc.get(), events, sample.tag, "Fiber", 1, sample.time_ms,
                                    sample.fiber_wall_ms);
        }
    });
    for_each_ring(_kernel_samples, _kernel_written, [&](const Qwen4KernelSample &sample) {
        if (ok) {
            // async_phase emits zero-duration dispatch markers; sync_per_kernel
            // uses its labeled host-wall interval. Neither is a hardware GPU
            // timestamp.
            ok = add_duration_event(doc.get(), events, sample.tag, "GPU", 2, sample.time_ms,
                                    sample.submit_sync_ms);
        }
    });
    for_each_ring(_mem_samples, _mem_written, [&](const Qwen4MemSample &sample) {
        if (ok) {
            ok = add_counter_event(doc.get(), events, "Resident Sparse VRAM (MiB)", "MiB", 3,
                                   sample.time_ms,
                                   static_cast<double>(sample.snapshot.vram_offload_resident) / kBytesPerMiB);
        }
        if (ok) {
            ok = add_counter_event(doc.get(), events, "Process RSS (MiB)", "MiB", 5, sample.time_ms,
                                   static_cast<double>(sample.snapshot.host_process_rss) / kBytesPerMiB);
        }
    });
    if (!ok) { return Status::error(StatusCode::out_of_memory, "cannot append Chrome trace samples"); }
    return write_json_file(doc.get(), path);
}

[[nodiscard]] Status Qwen4BenchContext::export_all(
    const luisa::filesystem::path &out_dir,
    const luisa::unordered_map<luisa::string, luisa::string> &metadata) const {
    std::error_code ec;
    luisa::filesystem::create_directories(out_dir, ec);
    if (ec) { return io_error("cannot create benchmark output directory", out_dir); }
    if (auto status = write_steps_csv(out_dir / "steps.csv"); !status.ok()) { return status; }
    if (auto status = write_kernels_csv(out_dir / "kernels.csv"); !status.ok()) { return status; }
    if (auto status = write_memory_csv(out_dir / "memory.csv"); !status.ok()) { return status; }
    if (auto status = write_summary_json(out_dir / "summary.json", metadata); !status.ok()) { return status; }
    if (auto status = write_chrome_trace_json(out_dir / "trace.json"); !status.ok()) { return status; }
    return Status::success();
}

} // namespace luisa::qwen4

#endif // QWEN4_ENABLE_BENCHMARK
