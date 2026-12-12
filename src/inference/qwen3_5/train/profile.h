#pragma once
// Qwen3.5 training -- compile-time static-macro profiler.
// With profiling disabled this header introduces no clock, runtime, filesystem,
// allocation, or ProfileContext code into the consuming translation unit.

#ifndef QWEN_TRAIN_ENABLE_PROFILE
    #define QWEN_TRAIN_ENABLE_PROFILE 0
#endif

#ifndef QWEN_TRAIN_ENABLE_NVTX
    #define QWEN_TRAIN_ENABLE_NVTX 0
#endif

#define QWEN_PROF_DETAIL_CONCAT_IMPL(a, b) a##b
#define QWEN_PROF_DETAIL_CONCAT(a, b) QWEN_PROF_DETAIL_CONCAT_IMPL(a, b)

#if QWEN_TRAIN_ENABLE_PROFILE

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

namespace luisa::qwen::train
{

enum class ProfileMode : uint8_t
{
    async_step      = 0,
    sync_per_kernel = 1,
};

inline constexpr uint32_t kProfileGlobalLayer = UINT32_MAX;
inline constexpr size_t   kProfileTagCapacity = 64;

struct ProfileHostSample {
    uint64_t step{ 0 };
    uint64_t ordinal{ 0 };
    double   time_ms{ 0.0 };
    double   duration_ms{ 0.0 };
    uint32_t layer{ kProfileGlobalLayer };
    char     phase[kProfileTagCapacity]{};
};

struct ProfileKernelSample {
    uint64_t    step{ 0 };
    uint64_t    ordinal{ 0 };
    ProfileMode mode{ ProfileMode::async_step };
    double      time_ms{ 0.0 };
    double      record_ms{ 0.0 };
    // Zero in async_step mode: host wall time is never mislabeled as hardware
    // GPU time. sync_per_kernel records the submit+sync host wall interval.
    double   gpu_ms{ 0.0 };
    double   submit_sync_ms{ 0.0 };
    uint32_t layer{ kProfileGlobalLayer };
    uint64_t flops{ 0 };
    uint64_t bytes{ 0 };
    char     tag[kProfileTagCapacity]{};
};

struct ProfileStepSample {
    uint64_t step{ 0 };
    double   total_ms{ 0.0 };
    double   fwd_ms{ 0.0 };
    double   bwd_ms{ 0.0 };
    double   recompute_ms{ 0.0 };
    double   opt_ms{ 0.0 };
    double   host_record_ms{ 0.0 };
    double   data_wait_ms{ 0.0 };
    double   tokens_per_sec{ 0.0 };
    uint64_t vram_used_bytes{ 0 };
    uint64_t vram_peak_bytes{ 0 };
};

struct ProfileMemSample {
    uint64_t step{ 0 };
    uint64_t ordinal{ 0 };
    double   time_ms{ 0.0 };
    uint64_t bytes{ 0 };
    char     tag[kProfileTagCapacity]{};
};

class ProfileContext
{
public:
    explicit ProfileContext(ProfileMode mode = ProfileMode::async_step, size_t kernel_capacity = 65536, size_t step_capacity = 4096, size_t host_capacity = 65536, size_t mem_capacity = 4096);

    void begin_step(uint64_t step) noexcept;
    void end_step() noexcept;
    void record_host_scope(luisa::string_view phase, uint32_t layer, double start_ms, double duration_ms) noexcept;
    void record_mem(luisa::string_view tag, uint64_t bytes) noexcept;

    template <typename Command>
    void record_dispatch(QwenCommandBatch& batch, luisa::string_view tag, uint32_t layer, uint64_t flops, uint64_t bytes, Command&& command) noexcept
    {
        luisa::Clock clock;
        clock.tic();
        batch << std::forward<Command>(command);
        const double record_ms      = clock.toc();
        double       submit_sync_ms = 0.0;
        if (_mode == ProfileMode::sync_per_kernel)
        {
            clock.tic();
            batch.flush(true);
            submit_sync_ms = clock.toc();
        }
        _record_dispatch_sample(tag, layer, flops, bytes, record_ms, submit_sync_ms);
    }

    [[nodiscard]] Status write_steps_csv(const luisa::filesystem::path& path) const;
    [[nodiscard]] Status write_kernels_csv(const luisa::filesystem::path& path) const;
    [[nodiscard]] Status write_chrome_trace_json(const luisa::filesystem::path& path) const;
    [[nodiscard]] Status write_summary_json(
        const luisa::filesystem::path&                            path,
        const luisa::unordered_map<luisa::string, luisa::string>& metadata = {}
    ) const;

    [[nodiscard]] ProfileMode mode() const noexcept { return _mode; }
    [[nodiscard]] uint64_t    host_sample_count() const noexcept { return _host_written; }
    [[nodiscard]] uint64_t    kernel_sample_count() const noexcept { return _kernel_written; }
    [[nodiscard]] uint64_t    step_sample_count() const noexcept { return _step_written; }
    [[nodiscard]] uint64_t    mem_sample_count() const noexcept { return _mem_written; }

private:
    friend class HostScope;

    void                 _record_dispatch_sample(luisa::string_view tag, uint32_t layer, uint64_t flops, uint64_t bytes, double record_ms, double submit_sync_ms) noexcept;
    [[nodiscard]] double _now_ms() noexcept { return _origin.toc(); }

    ProfileMode       _mode;
    luisa::Clock      _origin;
    luisa::Clock      _step_clock;
    uint64_t          _current_step{ 0 };
    bool              _step_open{ false };
    ProfileStepSample _active_step{};

    luisa::vector<ProfileHostSample>   _host_samples;
    luisa::vector<ProfileKernelSample> _kernel_samples;
    luisa::vector<ProfileStepSample>   _step_samples;
    luisa::vector<ProfileMemSample>    _mem_samples;
    uint64_t                           _host_written{ 0 };
    uint64_t                           _kernel_written{ 0 };
    uint64_t                           _step_written{ 0 };
    uint64_t                           _mem_written{ 0 };
};

class HostScope
{
public:
    HostScope(ProfileContext& context, luisa::string_view phase, uint32_t layer = kProfileGlobalLayer) noexcept;
    ~HostScope() noexcept;
    HostScope(const HostScope&)            = delete;
    HostScope& operator=(const HostScope&) = delete;

private:
    ProfileContext* _context;
    uint32_t        _layer;
    double          _start_ms;
    luisa::Clock    _clock;
    char            _phase[kProfileTagCapacity]{};
};

} // namespace luisa::qwen::train

    #define QWEN_PROF_DECLARE_CTX(name) ::luisa::qwen::train::ProfileContext name
    #define QWEN_PROF_STEP_BEGIN(ctx, step) (ctx).begin_step(step)
    #define QWEN_PROF_STEP_END(ctx) (ctx).end_step()
    #define QWEN_PROF_HOST_SCOPE(ctx, phase, layer) \
        ::luisa::qwen::train::HostScope QWEN_PROF_DETAIL_CONCAT(_qwen_prof_scope_, __LINE__) { (ctx), (phase), (layer) }
    #define QWEN_PROF_GPU_DISPATCH(ctx, batch, tag, layer, flops, bytes, cmd_expr) \
        (ctx).record_dispatch((batch), (tag), (layer), (flops), (bytes), (cmd_expr))
    #define QWEN_PROF_MEM_SAMPLE(ctx, tag, bytes) (ctx).record_mem((tag), (bytes))

#else

namespace luisa::qwen::train
{
struct NoopProfileContext {
};
static_assert(sizeof(NoopProfileContext) <= 1);
} // namespace luisa::qwen::train

    #define QWEN_PROF_DECLARE_CTX(name) [[no_unique_address]] ::luisa::qwen::train::NoopProfileContext name
    #define QWEN_PROF_STEP_BEGIN(ctx, step) ((void)0)
    #define QWEN_PROF_STEP_END(ctx) ((void)0)
    #define QWEN_PROF_HOST_SCOPE(ctx, phase, layer) ((void)0)
    #define QWEN_PROF_GPU_DISPATCH(ctx, batch, tag, layer, flops, bytes, cmd_expr) \
        do                                                                         \
        {                                                                          \
            (batch) << (cmd_expr);                                                 \
        } while (0)
    #define QWEN_PROF_MEM_SAMPLE(ctx, tag, bytes) ((void)0)

#endif
