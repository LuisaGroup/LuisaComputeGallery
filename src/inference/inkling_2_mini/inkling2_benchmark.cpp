// Inkling-2-Mini -- benchmark profiler implementation.
//
// Name tables, the process-memory probe and (only in an
// INKLING2_ENABLE_BENCHMARK=1 build) the profiling context are compiled here.
// A default build compiles this translation unit to the name tables only.
#include "inference/inkling_2_mini/inkling2_benchmark.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <unistd.h>
#else
#include <unistd.h>
#endif

namespace luisa::inkling2
{

luisa::string_view inkling2_bench_timing_mode_name(Inkling2BenchTimingMode mode) noexcept
{
    switch (mode)
    {
        case Inkling2BenchTimingMode::async_phase: return "async_phase";
        case Inkling2BenchTimingMode::sync_per_kernel: return "sync_per_kernel";
    }
    return "unknown";
}

luisa::string_view inkling2_bench_phase_name(Inkling2BenchPhase phase) noexcept
{
    switch (phase)
    {
        case Inkling2BenchPhase::startup: return "startup";
        case Inkling2BenchPhase::prefill: return "prefill";
        case Inkling2BenchPhase::decode: return "decode";
        case Inkling2BenchPhase::teardown: return "teardown";
    }
    return "unknown";
}

luisa::string_view inkling2_bench_bottleneck_name(Inkling2BenchBottleneck bottleneck) noexcept
{
    switch (bottleneck)
    {
        case Inkling2BenchBottleneck::embed: return "embed";
        case Inkling2BenchBottleneck::attn_res: return "attn_res";
        case Inkling2BenchBottleneck::loop_ctrl: return "loop_ctrl";
        case Inkling2BenchBottleneck::shortconv: return "shortconv";
        case Inkling2BenchBottleneck::rel_attn: return "rel_attn";
        case Inkling2BenchBottleneck::moe_router: return "moe_router";
        case Inkling2BenchBottleneck::moe_router_d2h_sync: return "moe_router_d2h_sync";
        case Inkling2BenchBottleneck::moe_wave_prepare: return "moe_wave_prepare";
        case Inkling2BenchBottleneck::moe_expert: return "moe_expert_gemm";
        case Inkling2BenchBottleneck::lm_head: return "lm_head";
        case Inkling2BenchBottleneck::count: break;
    }
    return "unknown";
}

luisa::string_view inkling2_bench_counter_name(Inkling2BenchCounter counter) noexcept
{
    switch (counter)
    {
        case Inkling2BenchCounter::moe_cache_hits: return "moe_cache_hits";
        case Inkling2BenchCounter::moe_cache_misses: return "moe_cache_misses";
        case Inkling2BenchCounter::moe_evictions: return "moe_evictions";
        case Inkling2BenchCounter::moe_upload_bytes: return "moe_upload_bytes";
        case Inkling2BenchCounter::moe_waves: return "moe_waves";
        case Inkling2BenchCounter::moe_experts_loaded: return "moe_experts_loaded";
        case Inkling2BenchCounter::tokens_prefilled: return "tokens_prefilled";
        case Inkling2BenchCounter::tokens_decoded: return "tokens_decoded";
        case Inkling2BenchCounter::layers_visited: return "layers_visited";
        case Inkling2BenchCounter::count: break;
    }
    return "unknown";
}

bool parse_inkling2_bench_timing_mode(luisa::string_view name, Inkling2BenchTimingMode &out) noexcept
{
    if (name == "async" || name == "async_phase")
    {
        out = Inkling2BenchTimingMode::async_phase;
        return true;
    }
    if (name == "sync" || name == "sync_per_kernel" || name == "sync-kernel" || name == "sync_kernel")
    {
        out = Inkling2BenchTimingMode::sync_per_kernel;
        return true;
    }
    return false;
}

void inkling2_process_memory(uint64_t &rss_out, uint64_t &peak_rss_out) noexcept
{
    rss_out = 0u;
    peak_rss_out = 0u;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&counters),
                             sizeof(counters)) != 0)
    {
        rss_out = static_cast<uint64_t>(counters.WorkingSetSize);
        peak_rss_out = static_cast<uint64_t>(counters.PeakWorkingSetSize);
    }
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS)
    {
        rss_out = static_cast<uint64_t>(info.resident_size);
        peak_rss_out = static_cast<uint64_t>(info.resident_size_max);
    }
#else
    // /proc/self/status VmRSS / VmHWM in KiB.
    if (std::FILE *f = std::fopen("/proc/self/status", "rb"))
    {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr)
        {
            unsigned long long value = 0ull;
            if (std::sscanf(line, "VmRSS: %llu kB", &value) == 1)
            {
                rss_out = static_cast<uint64_t>(value) * 1024ull;
            }
            else if (std::sscanf(line, "VmHWM: %llu kB", &value) == 1)
            {
                peak_rss_out = static_cast<uint64_t>(value) * 1024ull;
            }
        }
        std::fclose(f);
    }
#endif
}

#if INKLING2_ENABLE_BENCHMARK

void Inkling2BenchContext::set_timing_mode(Inkling2BenchTimingMode mode) noexcept
{
    _timing_mode = mode;
}

void Inkling2BenchContext::begin_phase(Inkling2BenchPhase phase) noexcept
{
    auto &entry = _phases[static_cast<size_t>(phase)];
    entry.begin_tick = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    entry.active = true;
}

void Inkling2BenchContext::end_phase(Inkling2BenchPhase phase) noexcept
{
    auto &entry = _phases[static_cast<size_t>(phase)];
    if (!entry.active)
    {
        return;
    }
    const auto now = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto ticks = now >= entry.begin_tick ? now - entry.begin_tick : 0ull;
    constexpr double ticks_to_ms = 1000.0 / static_cast<double>(std::chrono::steady_clock::period::den) *
                                   static_cast<double>(std::chrono::steady_clock::period::num);
    entry.total_ms += static_cast<double>(ticks) * ticks_to_ms;
    entry.count += 1u;
    entry.active = false;
}

void Inkling2BenchContext::add_bottleneck(Inkling2BenchBottleneck bottleneck, double ms) noexcept
{
    const auto index = static_cast<size_t>(bottleneck);
    if (index < static_cast<size_t>(Inkling2BenchBottleneck::count) && std::isfinite(ms) && ms > 0.0)
    {
        _bottleneck_ms[index] += ms;
    }
}

void Inkling2BenchContext::add_counter(Inkling2BenchCounter counter, uint64_t amount) noexcept
{
    const auto index = static_cast<size_t>(counter);
    if (index < static_cast<size_t>(Inkling2BenchCounter::count))
    {
        _counters[index] += amount;
    }
}

uint64_t Inkling2BenchContext::counter(Inkling2BenchCounter counter) const noexcept
{
    const auto index = static_cast<size_t>(counter);
    return index < static_cast<size_t>(Inkling2BenchCounter::count) ? _counters[index] : 0u;
}

double Inkling2BenchContext::bottleneck_ms(Inkling2BenchBottleneck bottleneck) const noexcept
{
    const auto index = static_cast<size_t>(bottleneck);
    return index < static_cast<size_t>(Inkling2BenchBottleneck::count) ? _bottleneck_ms[index] : 0.0;
}

double Inkling2BenchContext::phase_ms(Inkling2BenchPhase phase) const noexcept
{
    return _phases[static_cast<size_t>(phase)].total_ms;
}

luisa::string Inkling2BenchContext::format_console_summary() const
{
    luisa::string out;
    char line[320];
    const auto hits = counter(Inkling2BenchCounter::moe_cache_hits);
    const auto misses = counter(Inkling2BenchCounter::moe_cache_misses);
    const auto total = hits + misses;
    std::snprintf(line, sizeof(line),
                  "bench[%s]: wall=%.2f ms prefill=%.2f ms decode=%.2f ms\n",
                  luisa::string{inkling2_bench_timing_mode_name(_timing_mode)}.c_str(),
                  _total_wall_ms, phase_ms(Inkling2BenchPhase::prefill),
                  phase_ms(Inkling2BenchPhase::decode));
    out += line;
    std::snprintf(line, sizeof(line),
                  "bench moe: waves=%llu hits=%llu misses=%llu evictions=%llu "
                  "hit_rate=%.1f%% upload=%.2f MiB\n",
                  static_cast<unsigned long long>(counter(Inkling2BenchCounter::moe_waves)),
                  static_cast<unsigned long long>(hits),
                  static_cast<unsigned long long>(misses),
                  static_cast<unsigned long long>(counter(Inkling2BenchCounter::moe_evictions)),
                  total > 0u ? 100.0 * static_cast<double>(hits) / static_cast<double>(total) : 0.0,
                  static_cast<double>(counter(Inkling2BenchCounter::moe_upload_bytes)) / 1048576.0);
    out += line;
    for (size_t i = 0u; i < static_cast<size_t>(Inkling2BenchBottleneck::count); ++i)
    {
        const auto ms = _bottleneck_ms[i];
        if (ms <= 0.0)
        {
            continue;
        }
        std::snprintf(line, sizeof(line), "bench %-18s %10.2f ms\n",
                      luisa::string{inkling2_bench_bottleneck_name(static_cast<Inkling2BenchBottleneck>(i))}.c_str(),
                      ms);
        out += line;
    }
    return out;
}

Status Inkling2BenchContext::export_all(const luisa::filesystem::path &dir,
                                        luisa::span<const luisa::string> metadata_lines) const
{
    auto write_file = [&dir](const char *name, const luisa::string &body) -> Status {
        luisa::filesystem::path path = dir;
        path /= name;
        std::ofstream out{path, std::ios::binary | std::ios::trunc};
        if (!out.good())
        {
            return Status::error(luisa::inference::StatusCode::io_error,
                                 "cannot open benchmark export file",
                                 luisa::string{path.string()});
        }
        out.write(body.data(), static_cast<std::streamsize>(body.size()));
        if (!out.good())
        {
            return Status::error(luisa::inference::StatusCode::io_error,
                                 "cannot write benchmark export file",
                                 luisa::string{path.string()});
        }
        return Status::success();
    };

    luisa::string steps = "phase,total_ms,count\n";
    for (size_t i = 0u; i < 4u; ++i)
    {
        char line[160];
        const auto &entry = _phases[i];
        std::snprintf(line, sizeof(line), "%s,%.4f,%llu\n",
                      luisa::string{inkling2_bench_phase_name(static_cast<Inkling2BenchPhase>(i))}.c_str(),
                      entry.total_ms, static_cast<unsigned long long>(entry.count));
        steps += line;
    }
    if (auto s = write_file("steps.csv", steps); !s.ok())
    {
        return s;
    }

    luisa::string bottlenecks = "bottleneck,total_ms\n";
    for (size_t i = 0u; i < static_cast<size_t>(Inkling2BenchBottleneck::count); ++i)
    {
        char line[160];
        std::snprintf(line, sizeof(line), "%s,%.4f\n",
                      luisa::string{inkling2_bench_bottleneck_name(static_cast<Inkling2BenchBottleneck>(i))}.c_str(),
                      _bottleneck_ms[i]);
        bottlenecks += line;
    }
    if (auto s = write_file("bottlenecks.csv", bottlenecks); !s.ok())
    {
        return s;
    }

    luisa::string memory = "name,bytes\n";
    const uint64_t values[] = {
        _memory.vram_persistent_weights, _memory.vram_offload_resident,
        _memory.vram_offload_free_heaps, _memory.vram_kv_full, _memory.vram_kv_swa,
        _memory.vram_conv_history, _memory.vram_activations, _memory.vram_total_tracked,
        _memory.vram_peak_tracked, _memory.vram_backend_free, _memory.vram_backend_total,
        _memory.host_process_rss, _memory.host_peak_rss};
    const char *names[] = {
        "vram_persistent_weights", "vram_offload_resident", "vram_offload_free_heaps",
        "vram_kv_full", "vram_kv_swa", "vram_conv_history", "vram_activations",
        "vram_total_tracked", "vram_peak_tracked", "vram_backend_free",
        "vram_backend_total", "host_process_rss", "host_peak_rss"};
    for (size_t i = 0u; i < sizeof(values) / sizeof(values[0]); ++i)
    {
        char line[160];
        std::snprintf(line, sizeof(line), "%s,%llu\n", names[i],
                      static_cast<unsigned long long>(values[i]));
        memory += line;
    }
    if (auto s = write_file("memory.csv", memory); !s.ok())
    {
        return s;
    }

    luisa::string summary = "{\n";
    summary += "  \"timing_mode\": \"";
    summary += inkling2_bench_timing_mode_name(_timing_mode);
    summary += _timing_mode == Inkling2BenchTimingMode::sync_per_kernel
                   ? "\",\n  \"timing_note\": \"sync_per_kernel host wall intervals; not summable into throughput\",\n"
                   : "\",\n";
    char line[320];
    std::snprintf(line, sizeof(line), "  \"total_wall_ms\": %.4f,\n  \"prefill_ms\": %.4f,\n  \"decode_ms\": %.4f,\n",
                  _total_wall_ms, phase_ms(Inkling2BenchPhase::prefill), phase_ms(Inkling2BenchPhase::decode));
    summary += line;
    for (size_t i = 0u; i < static_cast<size_t>(Inkling2BenchCounter::count); ++i)
    {
        std::snprintf(line, sizeof(line), "  \"%s\": %llu,\n",
                      luisa::string{inkling2_bench_counter_name(static_cast<Inkling2BenchCounter>(i))}.c_str(),
                      static_cast<unsigned long long>(_counters[i]));
        summary += line;
    }
    for (size_t i = 0u; i < metadata_lines.size(); ++i)
    {
        summary += "  \"meta_";
        summary += std::to_string(i).c_str();
        summary += "\": \"";
        summary += metadata_lines[i];
        summary += "\",\n";
    }
    summary += "  \"memory\": {\n";
    for (size_t i = 0u; i < sizeof(values) / sizeof(values[0]); ++i)
    {
        std::snprintf(line, sizeof(line), "    \"%s\": %llu%s\n", names[i],
                      static_cast<unsigned long long>(values[i]),
                      i + 1u < sizeof(values) / sizeof(values[0]) ? "," : "");
        summary += line;
    }
    summary += "  }\n}\n";
    return write_file("summary.json", summary);
}

#endif// INKLING2_ENABLE_BENCHMARK

}// namespace luisa::inkling2
