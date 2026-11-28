#include "train/profile.h"

#if QWEN_TRAIN_ENABLE_PROFILE

    #include <yyjson.h>

    #include <algorithm>
    #include <cstdlib>
    #include <fstream>
    #include <iomanip>
    #include <memory>
    #include <utility>

namespace luisa::qwen::train
{
namespace
{

using MutJsonDoc = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;

void copy_tag(char* destination, size_t capacity, luisa::string_view source) noexcept
{
    if (capacity == 0) { return; }
    const size_t count = source.size() < capacity - 1 ? source.size() : capacity - 1;
    if (count != 0) { std::char_traits<char>::copy(destination, source.data(), count); }
    destination[count] = '\0';
}

template <typename T>
[[nodiscard]] T* ring_append(luisa::vector<T>& ring, uint64_t& written) noexcept
{
    const uint64_t ordinal = written++;
    if (ring.empty()) { return nullptr; }
    auto& sample = ring[static_cast<size_t>(ordinal % ring.size())];
    sample       = T{};
    return &sample;
}

template <typename T, typename F>
void for_each_ring(const luisa::vector<T>& ring, uint64_t written, F&& function)
{
    if (ring.empty()) { return; }
    const size_t count = static_cast<size_t>(written < ring.size() ? written : ring.size());
    const size_t first = written <= ring.size() ? 0u : static_cast<size_t>(written % ring.size());
    for (size_t i = 0; i < count; ++i)
    {
        function(ring[(first + i) % ring.size()]);
    }
}

[[nodiscard]] uint64_t dropped_samples(uint64_t written, size_t capacity) noexcept
{
    return written > capacity ? written - capacity : 0u;
}

[[nodiscard]] Status io_error(const char* message, const luisa::filesystem::path& path)
{
    return Status::error(StatusCode::io_error, message, luisa::string{ path.string() });
}

void csv_text(std::ostream& stream, const char* text)
{
    stream << '"';
    for (const char* p = text; *p != '\0'; ++p)
    {
        if (*p == '"') { stream << "\"\""; }
        else
        {
            stream << *p;
        }
    }
    stream << '"';
}

[[nodiscard]] const char* mode_name(ProfileMode mode) noexcept
{
    return mode == ProfileMode::sync_per_kernel ? "sync_per_kernel" : "async_step";
}

[[nodiscard]] Status write_json_file(yyjson_mut_doc* doc, const luisa::filesystem::path& path)
{
    const auto       filename = path.string();
    yyjson_write_err error{};
    if (!yyjson_mut_write_file(filename.c_str(), doc, YYJSON_WRITE_PRETTY, nullptr, &error))
    {
        return Status::error(StatusCode::io_error, error.msg == nullptr ? "failed to write profile JSON" : error.msg, luisa::string{ filename });
    }
    return Status::success();
}

[[nodiscard]] bool add_track_metadata(yyjson_mut_doc* doc, yyjson_mut_val* events, const char* name, uint64_t tid)
{
    auto* event = yyjson_mut_obj(doc);
    if (event == nullptr) { return false; }
    bool ok = yyjson_mut_obj_add_str(doc, event, "name", name);
    ok      = yyjson_mut_obj_add_str(doc, event, "ph", "M") && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "pid", 1) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "tid", tid) && ok;
    ok      = yyjson_mut_arr_append(events, event) && ok;
    return ok;
}

[[nodiscard]] bool add_trace_event(yyjson_mut_doc* doc, yyjson_mut_val* events, const char* name, const char* category, uint64_t tid, double start_ms, double duration_ms, uint64_t step, uint32_t layer, uint64_t flops, uint64_t bytes, ProfileMode mode)
{
    auto* event = yyjson_mut_obj(doc);
    auto* args  = yyjson_mut_obj(doc);
    if (event == nullptr || args == nullptr) { return false; }
    bool ok = yyjson_mut_obj_add_strncpy(doc, event, "name", name, std::char_traits<char>::length(name));
    ok      = yyjson_mut_obj_add_str(doc, event, "cat", category) && ok;
    ok      = yyjson_mut_obj_add_str(doc, event, "ph", "X") && ok;
    ok      = yyjson_mut_obj_add_real(doc, event, "ts", start_ms * 1000.0) && ok;
    ok      = yyjson_mut_obj_add_real(doc, event, "dur", duration_ms * 1000.0) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "pid", 1) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, event, "tid", tid) && ok;
    ok      = yyjson_mut_obj_add_uint(doc, args, "step", step) && ok;
    if (layer == kProfileGlobalLayer)
    {
        ok = yyjson_mut_obj_add_str(doc, args, "layer", "global") && ok;
    }
    else
    {
        ok = yyjson_mut_obj_add_uint(doc, args, "layer", layer) && ok;
    }
    ok = yyjson_mut_obj_add_uint(doc, args, "flops", flops) && ok;
    ok = yyjson_mut_obj_add_uint(doc, args, "bytes", bytes) && ok;
    ok = yyjson_mut_obj_add_str(doc, args, "mode", mode_name(mode)) && ok;
    ok = yyjson_mut_obj_add_val(doc, event, "args", args) && ok;
    ok = yyjson_mut_arr_append(events, event) && ok;
    return ok;
}

struct KernelAggregate {
    luisa::string tag;
    uint32_t      layer{ kProfileGlobalLayer };
    ProfileMode   mode{ ProfileMode::async_step };
    uint64_t      count{ 0 };
    uint64_t      flops{ 0 };
    uint64_t      bytes{ 0 };
    double        record_ms{ 0.0 };
    double        submit_sync_ms{ 0.0 };
};

} // namespace

ProfileContext::ProfileContext(ProfileMode mode, size_t kernel_capacity, size_t step_capacity, size_t host_capacity, size_t mem_capacity)
    : _mode{ mode }
    , _host_samples(host_capacity)
    , _kernel_samples(kernel_capacity)
    , _step_samples(step_capacity)
    , _mem_samples(mem_capacity)
{
    // Async dispatch markers are the low-overhead default. Opt in to synchronized
    // per-kernel wall times when hardware attribution is more important than
    // timing overhead (for example, --dump-profile top-kernel reports).
    const auto* sync = std::getenv("QWEN_TRAIN_PROFILE_SYNC_PER_KERNEL");
    if (sync != nullptr && sync[0] == '1' && sync[1] == '\0') { _mode = ProfileMode::sync_per_kernel; }
    _origin.tic();
}

void ProfileContext::begin_step(uint64_t step) noexcept
{
    if (_step_open) { end_step(); }
    _current_step     = step;
    _active_step      = ProfileStepSample{};
    _active_step.step = step;
    _step_open        = true;
    _step_clock.tic();
}

void ProfileContext::end_step() noexcept
{
    if (!_step_open) { return; }
    _active_step.total_ms = _step_clock.toc();
    if (auto* sample = ring_append(_step_samples, _step_written)) { *sample = _active_step; }
    _step_open = false;
}

void ProfileContext::record_host_scope(luisa::string_view phase, uint32_t layer, double start_ms, double duration_ms) noexcept
{
    if (auto* sample = ring_append(_host_samples, _host_written))
    {
        sample->step        = _current_step;
        sample->ordinal     = _host_written - 1;
        sample->time_ms     = start_ms;
        sample->duration_ms = duration_ms;
        sample->layer       = layer;
        copy_tag(sample->phase, kProfileTagCapacity, phase);
    }
    if (!_step_open) { return; }
    if (phase == "host.fwd")
    {
        _active_step.fwd_ms += duration_ms;
    }
    else if (phase == "host.bwd")
    {
        _active_step.bwd_ms += duration_ms;
    }
    else if (phase == "host.recompute")
    {
        _active_step.recompute_ms += duration_ms;
    }
    else if (phase == "host.opt")
    {
        _active_step.opt_ms += duration_ms;
    }
    else if (phase == "host.cmd_record")
    {
        _active_step.host_record_ms += duration_ms;
    }
    else if (phase == "host.data_wait")
    {
        _active_step.data_wait_ms += duration_ms;
    }
}

void ProfileContext::_record_dispatch_sample(luisa::string_view tag, uint32_t layer, uint64_t flops, uint64_t bytes, double record_ms, double submit_sync_ms) noexcept
{
    if (auto* sample = ring_append(_kernel_samples, _kernel_written))
    {
        sample->step           = _current_step;
        sample->ordinal        = _kernel_written - 1;
        sample->mode           = _mode;
        sample->time_ms        = _now_ms();
        sample->record_ms      = record_ms;
        sample->submit_sync_ms = submit_sync_ms;
        sample->layer          = layer;
        sample->flops          = flops;
        sample->bytes          = bytes;
        copy_tag(sample->tag, kProfileTagCapacity, tag);
    }
}

void ProfileContext::record_mem(luisa::string_view tag, uint64_t bytes) noexcept
{
    if (auto* sample = ring_append(_mem_samples, _mem_written))
    {
        sample->step    = _current_step;
        sample->ordinal = _mem_written - 1;
        sample->time_ms = _now_ms();
        sample->bytes   = bytes;
        copy_tag(sample->tag, kProfileTagCapacity, tag);
    }
    if (_step_open)
    {
        _active_step.vram_used_bytes = bytes;
        if (bytes > _active_step.vram_peak_bytes) { _active_step.vram_peak_bytes = bytes; }
    }
}

HostScope::HostScope(ProfileContext& context, luisa::string_view phase, uint32_t layer) noexcept
    : _context{ &context }
    , _layer{ layer }
{
    copy_tag(_phase, kProfileTagCapacity, phase);
    _start_ms = _context->_now_ms();
    _clock.tic();
}

HostScope::~HostScope() noexcept
{
    if (_context != nullptr) { _context->record_host_scope(_phase, _layer, _start_ms, _clock.toc()); }
}

[[nodiscard]] Status ProfileContext::write_steps_csv(const luisa::filesystem::path& path) const
{
    std::ofstream output{ path, std::ios::binary | std::ios::trunc };
    if (!output) { return io_error("cannot open profile step CSV", path); }
    output << std::setprecision(12)
           << "step,phase,total_ms,fwd_ms,bwd_ms,recompute_ms,opt_ms,host_record_ms,data_wait_ms,tokens_per_sec,vram_used_mib,vram_peak_mib\n";
    for_each_ring(_step_samples, _step_written, [&](const ProfileStepSample& sample) {
        constexpr double mib = 1024.0 * 1024.0;
        output << sample.step << ",step," << sample.total_ms << ',' << sample.fwd_ms << ','
               << sample.bwd_ms << ',' << sample.recompute_ms << ',' << sample.opt_ms << ','
               << sample.host_record_ms << ',' << sample.data_wait_ms << ',' << sample.tokens_per_sec << ','
               << sample.vram_used_bytes / mib << ',' << sample.vram_peak_bytes / mib << '\n';
    });
    output.flush();
    if (!output) { return io_error("failed while writing profile step CSV", path); }
    return Status::success();
}

[[nodiscard]] Status ProfileContext::write_kernels_csv(const luisa::filesystem::path& path) const
{
    std::ofstream output{ path, std::ios::binary | std::ios::trunc };
    if (!output) { return io_error("cannot open profile kernel CSV", path); }
    output << std::setprecision(12)
           << "step,ordinal,mode,phase,layer,op_name,record_ms,gpu_ms,submit_sync_ms,flops,bytes,tflops,gb_s,roof_pct\n";
    for_each_ring(_kernel_samples, _kernel_written, [&](const ProfileKernelSample& sample) {
        const double seconds = sample.submit_sync_ms * 1e-3;
        const double tflops  = seconds > 0.0 ? sample.flops / seconds / 1e12 : 0.0;
        const double gb_s    = seconds > 0.0 ? sample.bytes / seconds / 1e9 : 0.0;
        output << sample.step << ',' << sample.ordinal << ',' << mode_name(sample.mode) << ",dispatch,";
        if (sample.layer == kProfileGlobalLayer) { output << "global"; }
        else
        {
            output << sample.layer;
        }
        output << ',';
        csv_text(output, sample.tag);
        output << ',' << sample.record_ms << ',' << sample.gpu_ms << ',' << sample.submit_sync_ms << ','
               << sample.flops << ',' << sample.bytes << ',' << tflops << ',' << gb_s << ",0\n";
    });
    output.flush();
    if (!output) { return io_error("failed while writing profile kernel CSV", path); }
    return Status::success();
}

[[nodiscard]] Status ProfileContext::write_chrome_trace_json(const luisa::filesystem::path& path) const
{
    MutJsonDoc doc{ yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free };
    if (!doc) { return Status::error(StatusCode::out_of_memory, "cannot allocate Chrome trace document"); }
    auto* root   = yyjson_mut_obj(doc.get());
    auto* events = yyjson_mut_arr(doc.get());
    if (root == nullptr || events == nullptr) { return Status::error(StatusCode::out_of_memory, "cannot allocate Chrome trace root"); }
    yyjson_mut_doc_set_root(doc.get(), root);
    bool ok = yyjson_mut_obj_add_str(doc.get(), root, "displayTimeUnit", "ms");
    ok      = yyjson_mut_obj_add_val(doc.get(), root, "traceEvents", events) && ok;
    ok      = add_track_metadata(doc.get(), events, "Host", 1) && ok;
    ok      = add_track_metadata(doc.get(), events, "GPU", 2) && ok;
    if (!ok) { return Status::error(StatusCode::out_of_memory, "cannot append Chrome trace metadata"); }

    for_each_ring(_host_samples, _host_written, [&](const ProfileHostSample& sample) {
        if (ok)
        {
            ok = add_trace_event(doc.get(), events, sample.phase, "Host", 1, sample.time_ms, sample.duration_ms, sample.step, sample.layer, 0, 0, _mode);
        }
    });
    for_each_ring(_kernel_samples, _kernel_written, [&](const ProfileKernelSample& sample) {
        if (ok)
        {
            // In async mode this is a zero-duration dispatch marker, not a claim
            // about hardware kernel execution. Sync mode uses its labeled wall time.
            ok = add_trace_event(doc.get(), events, sample.tag, "GPU", 2, sample.time_ms, sample.submit_sync_ms, sample.step, sample.layer, sample.flops, sample.bytes, sample.mode);
        }
    });
    if (!ok) { return Status::error(StatusCode::out_of_memory, "cannot append Chrome trace samples"); }
    return write_json_file(doc.get(), path);
}

[[nodiscard]] Status ProfileContext::write_summary_json(
    const luisa::filesystem::path&                            path,
    const luisa::unordered_map<luisa::string, luisa::string>& metadata
) const
{
    luisa::vector<double> step_times;
    for_each_ring(_step_samples, _step_written, [&](const ProfileStepSample& sample) {
        step_times.emplace_back(sample.total_ms);
    });
    std::sort(step_times.begin(), step_times.end());
    const auto percentile = [&](double p) {
        if (step_times.empty()) { return 0.0; }
        const auto index = static_cast<size_t>(p * static_cast<double>(step_times.size() - 1));
        return step_times[index];
    };

    luisa::vector<KernelAggregate> aggregates;
    for_each_ring(_kernel_samples, _kernel_written, [&](const ProfileKernelSample& sample) {
        auto it = std::find_if(aggregates.begin(), aggregates.end(), [&](const KernelAggregate& aggregate) {
            return aggregate.layer == sample.layer && aggregate.mode == sample.mode && aggregate.tag == sample.tag;
        });
        if (it == aggregates.end())
        {
            KernelAggregate aggregate;
            aggregate.tag   = sample.tag;
            aggregate.layer = sample.layer;
            aggregate.mode  = sample.mode;
            aggregates.emplace_back(std::move(aggregate));
            it = aggregates.end() - 1;
        }
        ++it->count;
        it->flops += sample.flops;
        it->bytes += sample.bytes;
        it->record_ms += sample.record_ms;
        it->submit_sync_ms += sample.submit_sync_ms;
    });
    std::sort(aggregates.begin(), aggregates.end(), [](const KernelAggregate& a, const KernelAggregate& b) {
        return a.submit_sync_ms > b.submit_sync_ms;
    });

    MutJsonDoc doc{ yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free };
    if (!doc) { return Status::error(StatusCode::out_of_memory, "cannot allocate profile summary document"); }
    auto* root            = yyjson_mut_obj(doc.get());
    auto* metadata_object = yyjson_mut_obj(doc.get());
    auto* steps_object    = yyjson_mut_obj(doc.get());
    auto* dropped_object  = yyjson_mut_obj(doc.get());
    auto* kernels_array   = yyjson_mut_arr(doc.get());
    if (root == nullptr || metadata_object == nullptr || steps_object == nullptr ||
        dropped_object == nullptr || kernels_array == nullptr)
    {
        return Status::error(StatusCode::out_of_memory, "cannot allocate profile summary objects");
    }
    yyjson_mut_doc_set_root(doc.get(), root);
    bool ok = yyjson_mut_obj_add_str(doc.get(), root, "mode", mode_name(_mode));
    ok      = yyjson_mut_obj_add_val(doc.get(), root, "metadata", metadata_object) && ok;
    ok      = yyjson_mut_obj_add_val(doc.get(), root, "steps", steps_object) && ok;
    ok      = yyjson_mut_obj_add_val(doc.get(), root, "dropped_samples", dropped_object) && ok;
    ok      = yyjson_mut_obj_add_val(doc.get(), root, "top_kernels", kernels_array) && ok;
    for (const auto& [key, value] : metadata)
    {
        auto* json_key   = yyjson_mut_strncpy(doc.get(), key.data(), key.size());
        auto* json_value = yyjson_mut_strncpy(doc.get(), value.data(), value.size());
        ok               = ok && json_key != nullptr && json_value != nullptr;
        if (ok) { ok = yyjson_mut_obj_add(metadata_object, json_key, json_value); }
    }
    ok                     = yyjson_mut_obj_add_uint(doc.get(), steps_object, "count", step_times.size()) && ok;
    ok                     = yyjson_mut_obj_add_real(doc.get(), steps_object, "min_ms", step_times.empty() ? 0.0 : step_times.front()) && ok;
    ok                     = yyjson_mut_obj_add_real(doc.get(), steps_object, "p50_ms", percentile(0.50)) && ok;
    ok                     = yyjson_mut_obj_add_real(doc.get(), steps_object, "p95_ms", percentile(0.95)) && ok;
    ok                     = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "host", dropped_samples(_host_written, _host_samples.size())) && ok;
    ok                     = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "kernels", dropped_samples(_kernel_written, _kernel_samples.size())) && ok;
    ok                     = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "steps", dropped_samples(_step_written, _step_samples.size())) && ok;
    ok                     = yyjson_mut_obj_add_uint(doc.get(), dropped_object, "memory", dropped_samples(_mem_written, _mem_samples.size())) && ok;
    const size_t top_count = aggregates.size() < 15 ? aggregates.size() : 15;
    for (size_t i = 0; i < top_count; ++i)
    {
        const auto& aggregate = aggregates[i];
        auto*       item      = yyjson_mut_obj(doc.get());
        ok                    = ok && item != nullptr;
        if (!ok) { break; }
        ok = yyjson_mut_obj_add_strncpy(doc.get(), item, "op_name", aggregate.tag.data(), aggregate.tag.size()) && ok;
        if (aggregate.layer == kProfileGlobalLayer)
        {
            ok = yyjson_mut_obj_add_str(doc.get(), item, "layer", "global") && ok;
        }
        else
        {
            ok = yyjson_mut_obj_add_uint(doc.get(), item, "layer", aggregate.layer) && ok;
        }
        ok = yyjson_mut_obj_add_str(doc.get(), item, "mode", mode_name(aggregate.mode)) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), item, "count", aggregate.count) && ok;
        ok = yyjson_mut_obj_add_real(doc.get(), item, "record_ms", aggregate.record_ms) && ok;
        ok = yyjson_mut_obj_add_real(doc.get(), item, "submit_sync_ms", aggregate.submit_sync_ms) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), item, "flops", aggregate.flops) && ok;
        ok = yyjson_mut_obj_add_uint(doc.get(), item, "bytes", aggregate.bytes) && ok;
        ok = yyjson_mut_arr_append(kernels_array, item) && ok;
    }
    if (!ok) { return Status::error(StatusCode::out_of_memory, "cannot append profile summary fields"); }
    return write_json_file(doc.get(), path);
}

} // namespace luisa::qwen::train

#endif
