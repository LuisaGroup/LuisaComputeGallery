// Qwen3.5-4B shared engine layer -- DStorageExt upload pipeline.
// See qwen/ds_upload.h for the contract (section 3b of opt_plan/10).

#include "qwen/ds_upload.h"

#include <algorithm>

#include <luisa/backends/ext/dstorage_cmd.h>
#include <luisa/backends/ext/dstorage_ext.hpp>
#include <luisa/core/logging.h>
#include <luisa/core/spin_mutex.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/optional.h>
#include <luisa/runtime/stream.h>

#include "qwen/caps.h"

namespace luisa::qwen {

namespace {

[[nodiscard]] StatusCode map_error(compute::DStorageErrorCode code) noexcept {
    switch (code) {
        case compute::DStorageErrorCode::Ok: return StatusCode::ok;
        case compute::DStorageErrorCode::FileNotFound:
        case compute::DStorageErrorCode::OutOfRange:
        case compute::DStorageErrorCode::IoError: return StatusCode::io_error;
        case compute::DStorageErrorCode::DecompressionError:
        case compute::DStorageErrorCode::Unsupported: return StatusCode::unsupported;
        case compute::DStorageErrorCode::QueueOverflow: return StatusCode::out_of_memory;
        case compute::DStorageErrorCode::Cancelled: return StatusCode::cancelled;
        case compute::DStorageErrorCode::DeviceError: return StatusCode::internal_error;
    }
    return StatusCode::internal_error;
}

}// namespace

struct QwenDStoragePipeline::Impl {
    // Allocation and release BOTH go through luisa's allocator (see the deleter
    // note in ds_upload.h): pairing eastl::make_unique with a raw `delete` mixes
    // EAStl's default allocator with operator delete and corrupts the heap.
    struct Deleter {
        void operator()(Impl *impl) const noexcept { luisa::delete_with_allocator(impl); }
    };
    using Ptr = luisa::unique_ptr<Impl, Deleter>;

    compute::Device *device{nullptr};
    compute::DStorageExt *ext{nullptr};
    compute::Stream stream;
    luisa::optional<compute::DStorageFile> source;
    luisa::optional<compute::DStorageFile> sidecar;
    luisa::vector<compute::DStorageHostMemory> host_blocks;
    compute::DStorageReadBatchBuilder builder;
    QwenDSUploadOptions options;
    QwenDStorageCaps caps;
    QwenUploadPaths paths;
    uint64_t chunk{0};
    uint64_t batch_tag{0};
    uint64_t batch_entry_count{0};
    uint64_t batch_byte_count{0};
    bool batch_open{false};
    bool waited{false};
    // The error callback may run on a backend worker thread, so the record is
    // guarded (the callback contract in dstorage_ext_interface.h demands it).
    mutable luisa::spin_mutex error_mutex;
    compute::DStorageErrorRecord last_error;
    bool has_error{false};

    void record(const compute::DStorageErrorRecord &rec) noexcept {
        if (!rec) { return; }
        std::lock_guard<luisa::spin_mutex> guard{error_mutex};
        if (!has_error) {
            last_error = rec;
            has_error = true;
        }
        caps.last_error = static_cast<uint32_t>(rec.code);
        caps.last_error_message = rec.message;
    }

    [[nodiscard]] Status take_error(luisa::string_view stage) noexcept {
        // Backends that do not push a callback still answer poll_last_error().
        if (ext != nullptr && stream) { record(ext->poll_last_error(stream)); }
        compute::DStorageErrorRecord rec;
        {
            std::lock_guard<luisa::spin_mutex> guard{error_mutex};
            if (!has_error) { return Status::success(); }
            rec = last_error;
            has_error = false;
        }
        return Status::error(map_error(rec.code),
                             luisa::format("dstorage {} failed: {} (native {:#x}, tag {}, {} request(s))",
                                           stage, rec.message, rec.native_error_code,
                                           rec.cancellation_tag, rec.failure_count),
                             "dstorage");
    }
};

QwenDStoragePipeline::QwenDStoragePipeline(Impl *impl) noexcept
    : _impl{impl} {}

void QwenDStoragePipelineDeleter::operator()(QwenDStoragePipeline *pipeline) const noexcept {
    if (pipeline == nullptr) { return; }
    // Destruction (and therefore the Impl delete) happens here, in the TU that
    // allocated it.
    delete pipeline;
}

QwenDStoragePipeline::~QwenDStoragePipeline() noexcept {
    if (_impl != nullptr && _impl->ext != nullptr && _impl->stream) {
        // Drop the callback before the Impl (and its record) goes away: the
        // backend may still deliver an error from a worker thread.
        _impl->ext->set_error_callback(_impl->stream, nullptr);
        _impl->stream.synchronize();
    }
    if (_impl != nullptr) {
        _impl->source.reset();
        _impl->sidecar.reset();
        _impl->host_blocks.clear();
        _impl->stream = compute::Stream{};
        _impl->builder.clear();
        _impl->last_error = compute::DStorageErrorRecord{};
        _impl->caps.last_error_message = luisa::string{};
    }
    luisa::delete_with_allocator(_impl);
    _impl = nullptr;
}

Result<QwenDStoragePipelinePtr> QwenDStoragePipeline::create(
    compute::Device &device, const QwenDSUploadOptions &options,
    QwenDStorageCaps *caps_out) noexcept {
    using R = Result<QwenDStoragePipelinePtr>;
    if (!device) {
        return R::failure(StatusCode::invalid_argument,
                          "dstorage pipeline needs a valid device", "dstorage");
    }
    auto *ext = device.extension<compute::DStorageExt>();
    if (ext == nullptr) {
        // Hard requirement: there is no second transport (opt_plan/10 section 0.3).
        const auto backend = luisa::string{device.backend_name()};
        if (caps_out != nullptr) {
            qwen_probe_dstorage_caps(device, *caps_out);
        }
        return R::failure(StatusCode::unsupported,
                          luisa::format("backend '{}' has no DStorageExt; the qwen loader "
                                        "requires the direct-storage upload pipeline (there "
                                        "is no fallback transport)",
                                        backend),
                          backend);
    }
    if (caps_out != nullptr) { qwen_probe_dstorage_caps(device, *caps_out); }
    Impl::Ptr impl{luisa::new_with_allocator<Impl>()};
    impl->device = &device;
    impl->ext = ext;
    impl->options = options;
    qwen_probe_dstorage_caps(device, impl->caps);

    // Process-wide profile first (it is latched by the first stream); a
    // conflicting later request is reported, not applied.
    if (options.ds_staging_bytes != 0u) {
        compute::DStorageConfig config;
        config.staging_buffer_size = static_cast<size_t>(options.ds_staging_bytes);
        if (!ext->configure(config)) {
            LUISA_WARNING("dstorage: configure(staging {} B) was not applied; the "
                          "backend keeps the value latched by the first stream",
                          options.ds_staging_bytes);
        }
    }
    compute::DStorageStreamOption stream_option;
    stream_option.source = compute::DStorageStreamSource::AnySource;
    stream_option.priority = static_cast<compute::DStoragePriority>(
        std::min<uint32_t>(options.ds_priority, 3u));
    if (options.ds_staging_bytes != 0u) {
        stream_option.staging_buffer_size = static_cast<size_t>(options.ds_staging_bytes);
    }
    if (impl->caps.queue_capacity != 0u) {
        stream_option.queue_capacity = static_cast<uint32_t>(
            std::min<uint64_t>(impl->caps.queue_capacity, 32u));
    }
    impl->stream = ext->create_stream(stream_option);
    if (!impl->stream) {
        if (caps_out != nullptr) { *caps_out = impl->caps; }
        return R::failure(StatusCode::unsupported,
                          luisa::format("dstorage create_stream() failed on backend '{}'",
                                        device.backend_name()),
                          luisa::string{device.backend_name()});
    }
    impl->caps.stream_created = true;
    impl->caps.enabled = true;
    impl->caps.source = static_cast<uint32_t>(stream_option.source);
    impl->caps.staging_bytes = static_cast<uint64_t>(stream_option.staging_buffer_size);
    // Re-probe: the backend now reports the staging size it actually uses.
    {
        QwenDStorageCaps negotiated;
        qwen_probe_dstorage_caps(device, negotiated);
        impl->caps.staging_bytes = negotiated.staging_bytes != 0u ?
                                       negotiated.staging_bytes :
                                       impl->caps.staging_bytes;
        impl->caps.max_compressed_request_bytes = negotiated.max_compressed_request_bytes;
        impl->caps.supported_compressions = negotiated.supported_compressions;
        impl->caps.hardware_direct_io = negotiated.hardware_direct_io;
        impl->caps.gpu_decompression = negotiated.gpu_decompression;
        impl->caps.supports_host_allocation = negotiated.supports_host_allocation;
    }
    // One error callback per stream: this is what turns an asynchronous
    // decompression/IO failure into a recoverable Status instead of a fatal
    // backend error.
    auto *raw = impl.get();
    ext->set_error_callback(impl->stream, compute::DStorageErrorCallback{
                                              [raw](const compute::DStorageErrorRecord &rec) noexcept {
                                                  raw->record(rec);
                                              }});

    // Direct-path chunk: clamp(requested, 1 MiB, caps).
    uint64_t chunk = std::max<uint64_t>(options.ds_chunk_bytes, 1ull << 20u);
    if (impl->caps.max_compressed_request_bytes != 0u) {
        chunk = std::min(chunk, impl->caps.max_compressed_request_bytes);
    }
    if (impl->caps.staging_bytes != 0u) {
        chunk = std::min(chunk, std::max<uint64_t>(impl->caps.staging_bytes, 1ull << 20u));
    }
    impl->chunk = chunk;
    if (caps_out != nullptr) { *caps_out = impl->caps; }
    return R::success(QwenDStoragePipelinePtr{new QwenDStoragePipeline{impl.release()}});
}

Status QwenDStoragePipeline::open_source_file(luisa::string_view path) {
    if (_impl == nullptr) {
        return Status::error(StatusCode::invalid_argument, "pipeline is empty", "dstorage");
    }
    compute::DStorageFileOpenOption option;
    option.sequential_access = true;
    option.bypass_os_cache = false;
    // Never map the whole GGUF: an 8.4 GiB mapping exhausts the pinned/address
    // budget on CUDA and gains nothing for a chunked stream.
    option.allow_full_mmap = false;
    auto file = _impl->ext->open_file(path, option);
    if (!file) {
        return Status::error(StatusCode::io_error,
                             luisa::format("dstorage open_file('{}') failed", path),
                             luisa::string{path});
    }
    _impl->source.emplace(std::move(file));
    return Status::success();
}

Status QwenDStoragePipeline::open_sidecar_file(luisa::string_view path) {
    if (_impl == nullptr) {
        return Status::error(StatusCode::invalid_argument, "pipeline is empty", "dstorage");
    }
    compute::DStorageFileOpenOption option;
    option.sequential_access = true;
    option.bypass_os_cache = false;
    option.allow_full_mmap = false;
    auto file = _impl->ext->open_file(path, option);
    if (!file) {
        return Status::error(StatusCode::io_error,
                             luisa::format("dstorage open_file('{}') failed", path),
                             luisa::string{path});
    }
    _impl->sidecar.emplace(std::move(file));
    return Status::success();
}

bool QwenDStoragePipeline::has_source_file() const noexcept {
    return _impl != nullptr && _impl->source.has_value() && static_cast<bool>(*_impl->source);
}

bool QwenDStoragePipeline::has_sidecar_file() const noexcept {
    return _impl != nullptr && _impl->sidecar.has_value() && static_cast<bool>(*_impl->sidecar);
}

uint64_t QwenDStoragePipeline::source_size_bytes() const noexcept {
    return has_source_file() ? _impl->source->size_bytes() : 0u;
}

uint64_t QwenDStoragePipeline::sidecar_size_bytes() const noexcept {
    return has_sidecar_file() ? _impl->sidecar->size_bytes() : 0u;
}

Result<uint32_t> QwenDStoragePipeline::allocate_host_block(uint64_t bytes) {
    using R = Result<uint32_t>;
    if (_impl == nullptr) {
        return R::failure(StatusCode::invalid_argument, "pipeline is empty", "dstorage");
    }
    if (bytes == 0u) {
        return R::failure(StatusCode::invalid_argument, "empty host staging block", "dstorage");
    }
    if (!_impl->caps.supports_host_allocation) {
        return R::failure(StatusCode::unsupported,
                          "the backend does not support dstorage host allocation, which Path B "
                          "requires (there is no pin_memory fallback)",
                          "dstorage");
    }
    compute::DStorageHostMemoryOption option;
    // Fill once, DMA once: the CPU never reads this range back (a read of
    // write-combined memory is very slow). The quantizer reads from a normal
    // QwenStagingBlob and only writes here.
    option.write_combined = true;
    option.gpu_read_only = true;
    auto block = _impl->ext->allocate_host_memory(static_cast<size_t>(bytes), option);
    if (!block) {
        return R::failure(StatusCode::out_of_memory,
                          luisa::format("dstorage allocate_host_memory({} B) failed", bytes),
                          "dstorage");
    }
    _impl->host_blocks.emplace_back(std::move(block));
    return R::success(static_cast<uint32_t>(_impl->host_blocks.size() - 1u));
}

luisa::span<std::byte> QwenDStoragePipeline::host_block(uint32_t block) noexcept {
    if (_impl == nullptr || block >= _impl->host_blocks.size()) { return {}; }
    return _impl->host_blocks[block].span();
}

uint64_t QwenDStoragePipeline::host_block_bytes(uint32_t block) const noexcept {
    if (_impl == nullptr || block >= _impl->host_blocks.size()) { return 0u; }
    return _impl->host_blocks[block].size_bytes();
}

uint32_t QwenDStoragePipeline::host_block_count() const noexcept {
    return _impl == nullptr ? 0u : static_cast<uint32_t>(_impl->host_blocks.size());
}

void QwenDStoragePipeline::begin_batch(uint64_t tag, bool unordered) {
    if (_impl == nullptr) { return; }
    _impl->builder.clear();
    _impl->builder.set_tag(tag);
    _impl->builder.set_unordered(unordered);
    _impl->batch_tag = tag;
    _impl->batch_entry_count = 0u;
    _impl->batch_byte_count = 0u;
    _impl->batch_open = true;
}

Status QwenDStoragePipeline::add_file(uint64_t source_offset, uint64_t bytes,
                                      compute::ByteBufferView destination) {
    if (_impl == nullptr || !has_source_file()) {
        return Status::error(StatusCode::invalid_argument,
                             "dstorage batch has no source file", "dstorage");
    }
    if (!_impl->batch_open) {
        return Status::error(StatusCode::internal_error,
                             "dstorage batch was not begun", "dstorage");
    }
    if (bytes == 0u || !destination) {
        return Status::error(StatusCode::invalid_argument,
                             "empty dstorage file request", "dstorage");
    }
    if (source_offset + bytes > _impl->source->size_bytes()) {
        return Status::error(StatusCode::invalid_argument,
                             "dstorage file request is out of bounds", "dstorage");
    }
    if (bytes > destination.size_bytes()) {
        return Status::error(StatusCode::invalid_argument,
                             "dstorage destination is smaller than the request", "dstorage");
    }
    _impl->builder.add(_impl->source->view(static_cast<size_t>(source_offset),
                                           static_cast<size_t>(bytes)),
                       destination.as<std::byte>().subview(0u, static_cast<size_t>(bytes)),
                       compute::DStorageCompression::None);
    _impl->batch_entry_count++;
    _impl->batch_byte_count += bytes;
    _impl->paths.direct_from_file_bytes += bytes;
    return Status::success();
}

Status QwenDStoragePipeline::add_sidecar(uint64_t source_offset, uint64_t bytes,
                                         compute::ByteBufferView destination) {
    if (_impl == nullptr || !has_sidecar_file()) {
        return Status::error(StatusCode::invalid_argument,
                             "dstorage batch has no sidecar file", "dstorage");
    }
    if (!_impl->batch_open) {
        return Status::error(StatusCode::internal_error,
                             "dstorage batch was not begun", "dstorage");
    }
    if (bytes == 0u || !destination) {
        return Status::error(StatusCode::invalid_argument,
                             "empty dstorage sidecar request", "dstorage");
    }
    if (source_offset + bytes > _impl->sidecar->size_bytes()) {
        return Status::error(StatusCode::invalid_argument,
                             "dstorage sidecar request is out of bounds", "dstorage");
    }
    if (bytes > destination.size_bytes()) {
        return Status::error(StatusCode::invalid_argument,
                             "dstorage destination is smaller than the request", "dstorage");
    }
    if ((_impl->caps.supported_compressions & (1u << 1u)) == 0u) {// GDeflate
        return Status::error(StatusCode::unsupported,
                             "the backend does not support GDeflate decompression",
                             "dstorage");
    }
    _impl->builder.add(_impl->sidecar->view(static_cast<size_t>(source_offset),
                                            static_cast<size_t>(bytes)),
                       destination.as<std::byte>().subview(0u, static_cast<size_t>(bytes)),
                       compute::DStorageCompression::GDeflate);
    _impl->batch_entry_count++;
    _impl->batch_byte_count += bytes;
    _impl->paths.sidecar_bytes += bytes;
    return Status::success();
}

Status QwenDStoragePipeline::add_host(uint32_t block, uint64_t block_offset, uint64_t bytes,
                                      compute::ByteBufferView destination) {
    if (_impl == nullptr || block >= _impl->host_blocks.size()) {
        return Status::error(StatusCode::invalid_argument,
                             "unknown dstorage host staging block", "dstorage");
    }
    if (!_impl->batch_open) {
        return Status::error(StatusCode::internal_error,
                             "dstorage batch was not begun", "dstorage");
    }
    if (bytes == 0u || !destination) {
        return Status::error(StatusCode::invalid_argument,
                             "empty dstorage host request", "dstorage");
    }
    const auto &host = _impl->host_blocks[block];
    if (block_offset + bytes > host.size_bytes()) {
        return Status::error(StatusCode::invalid_argument,
                             "dstorage host request is out of bounds", "dstorage");
    }
    if (bytes > destination.size_bytes()) {
        return Status::error(StatusCode::invalid_argument,
                             "dstorage destination is smaller than the request", "dstorage");
    }
    _impl->builder.add(host.view(static_cast<size_t>(block_offset), static_cast<size_t>(bytes)),
                       destination.as<std::byte>().subview(0u, static_cast<size_t>(bytes)),
                       compute::DStorageCompression::None);
    _impl->batch_entry_count++;
    _impl->batch_byte_count += bytes;
    _impl->paths.pinned_from_host_bytes += bytes;
    return Status::success();
}

uint64_t QwenDStoragePipeline::batch_entries() const noexcept {
    return _impl == nullptr ? 0u : _impl->batch_entry_count;
}

uint64_t QwenDStoragePipeline::batch_bytes() const noexcept {
    return _impl == nullptr ? 0u : _impl->batch_byte_count;
}

uint64_t QwenDStoragePipeline::inflight_bytes() const noexcept {
    return _impl == nullptr ? 0u : _impl->options.ds_inflight_bytes;
}

Status QwenDStoragePipeline::submit_batch() {
    if (_impl == nullptr) {
        return Status::error(StatusCode::invalid_argument, "pipeline is empty", "dstorage");
    }
    if (!_impl->batch_open || _impl->builder.empty()) { return Status::success(); }
    const auto entries = _impl->batch_entry_count;
    auto command = _impl->builder.build();
    _impl->batch_open = false;
    _impl->batch_entry_count = 0u;
    _impl->batch_byte_count = 0u;
    luisa::unique_ptr<compute::Command> cmd{std::move(command)};
    _impl->stream << std::move(cmd);
    _impl->caps.requests += entries;
    _impl->caps.batches++;
    // Flow control instead of blind submission: a native queue reports what is
    // still in flight, a host-staged backend reports 0/0xffffffff and is never
    // throttled.
    const auto status = _impl->ext->query_queue_status(_impl->stream);
    if (_impl->options.ds_inflight_bytes != 0u &&
        status.pending_bytes > _impl->options.ds_inflight_bytes) {
        _impl->stream.synchronize();
        _impl->caps.synchronize_count++;
        _impl->caps.queue_stalls++;
    }
    return _impl->take_error("submit");
}

Status QwenDStoragePipeline::poll_error() {
    if (_impl == nullptr) {
        return Status::error(StatusCode::invalid_argument, "pipeline is empty", "dstorage");
    }
    return _impl->take_error("transfer");
}

Status QwenDStoragePipeline::synchronize() {
    if (_impl == nullptr) {
        return Status::error(StatusCode::invalid_argument, "pipeline is empty", "dstorage");
    }
    _impl->stream.synchronize();
    _impl->caps.synchronize_count++;
    return _impl->take_error("synchronize");
}

Status QwenDStoragePipeline::wait_ready() {
    if (_impl == nullptr) {
        return Status::error(StatusCode::invalid_argument, "pipeline is empty", "dstorage");
    }
    if (_impl->waited) { return _impl->take_error("wait_ready"); }
    auto error = _impl->take_error("wait_ready");
    _impl->stream.synchronize();
    _impl->caps.synchronize_count++;
    _impl->waited = true;
    if (!error.ok()) { return error; }
    // Drain whatever the backend reported while retiring the queue.
    if (_impl->ext->query_queue_status(_impl->stream).pending_requests != 0u) {
        LUISA_WARNING("dstorage: queue still reports {} pending request(s) after "
                      "synchronize(); the barrier is not a proof of completion",
                      _impl->ext->query_queue_status(_impl->stream).pending_requests);
    }
    return _impl->take_error("wait_ready");
}

const QwenDStorageCaps &QwenDStoragePipeline::caps() const noexcept {
    static const QwenDStorageCaps empty{};
    return _impl == nullptr ? empty : _impl->caps;
}

const QwenUploadPaths &QwenDStoragePipeline::paths() const noexcept {
    static const QwenUploadPaths empty{};
    return _impl == nullptr ? empty : _impl->paths;
}

const QwenDSUploadOptions &QwenDStoragePipeline::options() const noexcept {
    static const QwenDSUploadOptions empty{};
    return _impl == nullptr ? empty : _impl->options;
}

uint64_t QwenDStoragePipeline::chunk_bytes() const noexcept {
    return _impl == nullptr ? 0u : _impl->chunk;
}

void QwenDStoragePipeline::note_host_bounce(uint64_t bytes) noexcept {
    if (_impl == nullptr) { return; }
    _impl->caps.host_bounce_bytes += bytes;
}

void QwenDStoragePipeline::log_state(luisa::string_view name) const noexcept {
    const auto &c = caps();
    const auto &p = paths();
    LUISA_INFO("Qwen dstorage pipeline '{}': backend {} stream {}, staging {} B, "
               "chunk {} B, compressions {:#x}, gpu decompression {}, host allocation {}",
               name, c.available, c.stream_created, c.staging_bytes, chunk_bytes(),
               c.supported_compressions, c.gpu_decompression, c.supports_host_allocation);
    LUISA_INFO("  moved: direct-from-file {} B, host {} B, sidecar {} B; "
               "{} request(s) in {} batch(es), {} stall(s), {} synchronize(s), "
               "per-step bounce {} B",
               p.direct_from_file_bytes, p.pinned_from_host_bytes, p.sidecar_bytes,
               c.requests, c.batches, c.queue_stalls, c.synchronize_count,
               c.host_bounce_bytes);
    if (c.last_error != 0u) {
        LUISA_WARNING("  last dstorage error: code {} ({})", c.last_error, c.last_error_message);
    }
}

}// namespace luisa::qwen
