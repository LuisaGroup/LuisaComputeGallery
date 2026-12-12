#include "inference/common/command_batch.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string_view>

namespace luisa::inference {

namespace {

[[nodiscard]] bool benchmark_timeline_enabled() noexcept {
    static const bool enabled = []() noexcept {
        if (const char *v = std::getenv("LUISA_QWEN_BENCHMARK_TIMELINE")) {
            return std::string_view{v} == "1";
        }
        return false;
    }();
    return enabled;
}

[[nodiscard]] uint64_t benchmark_steady_ns() noexcept {
    static const auto epoch = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now - epoch).count());
}

}// namespace

[[nodiscard]] luisa::string_view qwen_benchmark_phase_name(QwenBenchmarkPhase phase) noexcept {
    switch (phase) {
        case QwenBenchmarkPhase::reset: return "reset";
        case QwenBenchmarkPhase::prefill: return "prefill";
        case QwenBenchmarkPhase::decode: return "decode";
        case QwenBenchmarkPhase::mtp: return "mtp";
    }
    return "unknown";
}

void QwenBenchmarkReport::clear() noexcept {
    samples.clear();
    command_count = 0u;
    submit_count = 0u;
    synchronize_count = 0u;
    record_ms = 0.0;
    submit_sync_ms = 0.0;
    total_ms = 0.0;
}

QwenCommandBatch::QwenCommandBatch(compute::Stream &stream, QwenBenchmarkReport *report,
                                   QwenBenchmarkPhase phase, uint32_t position,
                                   uint32_t rows, size_t reserve_commands) noexcept
    : _stream{&stream}, _report{report}, _commands{compute::CommandList::create(reserve_commands)},
      _phase{phase}, _position{position}, _rows{rows}, _reserve_commands{reserve_commands},
      _timeline_mode{report != nullptr && benchmark_timeline_enabled()} {}

QwenCommandBatch::~QwenCommandBatch() noexcept {
    if (_timeline_mode && !_timeline_pending.empty()) {
        _finalize_timeline(false);
    }
    _commands.clear();
}

void QwenCommandBatch::_finalize_timeline(bool already_synced) noexcept {
    if (_timeline_pending.empty()) { return; }
    if (!already_synced) {
        *_stream << compute::synchronize();
        if (_report != nullptr) { _report->synchronize_count++; }
    }
    if (_report == nullptr) {
        _timeline_pending.clear();
        return;
    }
    uint64_t prev_end_ns = 0u;
    for (size_t i = 0u; i < _timeline_pending.size(); ++i) {
        auto &entry = _timeline_pending[i];
        const auto &st = *entry.stamp;
        const double exec_ms = st.exec_end_ns >= st.exec_begin_ns
                                   ? static_cast<double>(st.exec_end_ns - st.exec_begin_ns) * 1e-6
                                   : 0.0;
        double gap_ms = 0.0;
        if (i == 0u) {
            gap_ms = st.exec_begin_ns >= st.enqueue_ns
                         ? static_cast<double>(st.exec_begin_ns - st.enqueue_ns) * 1e-6
                         : 0.0;
        } else {
            gap_ms = st.exec_begin_ns >= prev_end_ns
                         ? static_cast<double>(st.exec_begin_ns - prev_end_ns) * 1e-6
                         : 0.0;
        }
        prev_end_ns = st.exec_end_ns;
        entry.sample.ordinal = _report->samples.size();
        entry.sample.submit_sync_ms = exec_ms;
        entry.sample.total_ms = exec_ms + gap_ms;
        entry.sample.has_timeline = true;
        entry.sample.enqueue_ms = static_cast<double>(st.enqueue_ns) * 1e-6;
        entry.sample.exec_start_ms = static_cast<double>(st.exec_begin_ns) * 1e-6;
        entry.sample.exec_end_ms = static_cast<double>(st.exec_end_ns) * 1e-6;
        entry.sample.gap_before_ms = gap_ms;
        _report->record_ms += entry.sample.record_ms;
        _report->submit_sync_ms += exec_ms;
        _report->total_ms += entry.sample.total_ms;
        _report->command_count++;
        _report->samples.emplace_back(std::move(entry.sample));
    }
    _timeline_pending.clear();
}

QwenCommandBatch &QwenCommandBatch::operator<<(luisa::unique_ptr<compute::Command> &&command) noexcept {
    if (_report == nullptr) {
        _commands << std::move(command);
        return *this;
    }
    if (_timeline_mode) {
        Clock rec_clock;
        rec_clock.tic();
        auto stamp = luisa::make_shared<TimelineStamp>();
        stamp->enqueue_ns = benchmark_steady_ns();
        *_stream << [stamp]() noexcept {
            stamp->exec_begin_ns = benchmark_steady_ns();
        } << compute::commit();
        _commands << std::move(command);
        _commands.add_callback([stamp]() noexcept {
            stamp->exec_end_ns = benchmark_steady_ns();
        });
        *_stream << _commands.commit();
        _commands.clear();
        if (_reserve_commands != 0u) { _commands.reserve(_reserve_commands, 0u); }
        const double record_ms = rec_clock.toc();

        QwenBenchmarkSample sample;
        sample.phase = _phase;
        sample.position = _position;
        sample.rows = _rows;
        sample.layer = _layer;
        sample.name = _name.empty() ? luisa::string{"unlabeled"} : luisa::string{_name};
        sample.record_ms = record_ms;
        _timeline_pending.emplace_back(PendingTimeline{std::move(sample), std::move(stamp)});
        _report->submit_count++;
        return *this;
    }
    Clock total_clock;
    Clock clock;
    total_clock.tic();
    clock.tic();
    _commands << std::move(command);
    const double record_ms = clock.toc();
    clock.tic();
    *_stream << _commands.commit() << compute::synchronize();
    const double submit_sync_ms = clock.toc();
    _commands.clear();
    if (_reserve_commands != 0u) { _commands.reserve(_reserve_commands, 0u); }

    QwenBenchmarkSample sample;
    sample.ordinal = _report->samples.size();
    sample.phase = _phase;
    sample.position = _position;
    sample.rows = _rows;
    sample.layer = _layer;
    sample.name = _name.empty() ? luisa::string{"unlabeled"} : luisa::string{_name};
    sample.record_ms = record_ms;
    sample.submit_sync_ms = submit_sync_ms;
    sample.total_ms = total_clock.toc();
    _report->samples.emplace_back(std::move(sample));
    _report->command_count++;
    _report->submit_count++;
    _report->synchronize_count++;
    _report->record_ms += record_ms;
    _report->submit_sync_ms += submit_sync_ms;
    _report->total_ms += _report->samples.back().total_ms;
    return *this;
}

QwenCommandBatch &QwenCommandBatch::annotate(luisa::string_view name) noexcept {
    if (_report != nullptr) {
        _owned_name = luisa::string{name};
        _name = _owned_name;
    }
    return *this;
}

QwenCommandBatch &QwenCommandBatch::layer(uint32_t layer) noexcept {
    _layer = layer;
    return *this;
}

QwenCommandBatch &QwenCommandBatch::set_context(QwenBenchmarkPhase phase,
                                                uint32_t position, uint32_t rows) noexcept {
    _phase = phase;
    _position = position;
    _rows = rows;
    return *this;
}

void QwenCommandBatch::flush(bool synchronize) noexcept {
    if (!_commands.empty()) {
        if (synchronize) {
            *_stream << _commands.commit() << compute::synchronize();
        } else {
            *_stream << _commands.commit();
        }
        _commands.clear();
        if (_reserve_commands != 0u) { _commands.reserve(_reserve_commands, 0u); }
    } else if (_timeline_mode && synchronize && !_timeline_pending.empty()) {
        *_stream << compute::synchronize();
        if (_report != nullptr) { _report->synchronize_count++; }
    }
    if (_timeline_mode && synchronize && !_timeline_pending.empty()) {
        _finalize_timeline(true);
    }
}

void QwenCommandBatch::clear() noexcept {
    _commands.clear();
    if (_reserve_commands != 0u) { _commands.reserve(_reserve_commands, 0u); }
}

[[nodiscard]] luisa::vector<QwenBenchmarkAggregate> qwen_benchmark_aggregate(
    const QwenBenchmarkReport &report, bool per_layer) {
    luisa::vector<QwenBenchmarkAggregate> out;
    for (const auto &sample : report.samples) {
        luisa::string key;
        if (per_layer && sample.layer != UINT32_MAX) {
            key = luisa::string{"layer."} + luisa::string{std::to_string(sample.layer)} + ".";
        }
        key += sample.name;
        auto it = std::find_if(out.begin(), out.end(), [&](const auto &a) { return a.name == key; });
        if (it == out.end()) {
            QwenBenchmarkAggregate a;
            a.name = std::move(key);
            out.emplace_back(std::move(a));
            it = out.end() - 1;
        }
        it->count++;
        it->record_ms += sample.record_ms;
        it->submit_sync_ms += sample.submit_sync_ms;
        it->total_ms += sample.total_ms;
    }
    return out;
}

namespace {
void csv_string(std::ostream &out, luisa::string_view value) {
    out << '"';
    for (const char c : value) {
        if (c == '"') { out << "\"\""; } else { out << c; }
    }
    out << '"';
}
}// namespace

[[nodiscard]] Status qwen_benchmark_append_csv(
    const luisa::filesystem::path &path, const QwenBenchmarkReport &report,
    bool append, luisa::string_view variant, luisa::string_view backend,
    uint64_t iteration) noexcept {
    std::error_code ec;
    bool write_header = !append;
    if (append) {
        const bool exists = luisa::filesystem::exists(path, ec);
        if (ec) {
            return Status::error(StatusCode::io_error, "cannot inspect Qwen benchmark CSV",
                                 luisa::string{path.string()});
        }
        if (!exists) {
            write_header = true;
        } else {
            const auto size = luisa::filesystem::file_size(path, ec);
            if (ec) {
                return Status::error(StatusCode::io_error, "cannot inspect Qwen benchmark CSV size",
                                     luisa::string{path.string()});
            }
            write_header = size == 0u;
        }
    }
    std::ofstream out{path, std::ios::binary | (append ? std::ios::app : std::ios::trunc)};
    if (!out) {
        return Status::error(StatusCode::io_error, "cannot open Qwen benchmark CSV", luisa::string{path.string()});
    }
    out << std::setprecision(12);
    const bool any_timeline =
        !report.samples.empty() && report.samples.front().has_timeline;
    if (write_header) {
        if (any_timeline) {
            out << "variant,backend,iteration,ordinal,phase,position,rows,layer,name,record_ms,submit_sync_ms,total_ms,enqueue_ms,exec_start_ms,exec_end_ms,gap_before_ms\n";
        } else {
            out << "variant,backend,iteration,ordinal,phase,position,rows,layer,name,record_ms,submit_sync_ms,total_ms\n";
        }
    }
    for (const auto &s : report.samples) {
        csv_string(out, variant);
        out << ',';
        csv_string(out, backend);
        out << ',' << iteration << ',' << s.ordinal << ','
            << qwen_benchmark_phase_name(s.phase) << ',' << s.position << ',' << s.rows << ',';
        if (s.layer == UINT32_MAX) { out << "global"; } else { out << s.layer; }
        out << ',';
        csv_string(out, s.name);
        out << ',' << s.record_ms << ',' << s.submit_sync_ms << ',' << s.total_ms;
        if (any_timeline) {
            out << ',' << s.enqueue_ms << ',' << s.exec_start_ms << ',' << s.exec_end_ms << ',' << s.gap_before_ms;
        }
        out << '\n';
    }
    out.flush();
    if (!out) {
        return Status::error(StatusCode::io_error, "failed while writing Qwen benchmark CSV", luisa::string{path.string()});
    }
    return Status::success();
}

}// namespace luisa::inference
