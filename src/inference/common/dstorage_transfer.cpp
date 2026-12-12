// Shared DirectStorage weight upload and download context implementation.
#include "inference/common/dstorage_transfer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <luisa/core/logging.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/runtime/command_list.h>

namespace luisa::inference {

namespace {

constexpr uint64_t kMaxStreamChunkBytes = 16ull * 1024ull * 1024ull;

[[nodiscard]] constexpr bool is_aligned_to(uint64_t value, size_t alignment) noexcept {
    return alignment <= 1u || (value % static_cast<uint64_t>(alignment)) == 0u;
}

[[nodiscard]] Status read_file_exact(
    luisa::string_view path,
    uint64_t offset,
    luisa::span<std::byte> out
) noexcept {
    if (out.empty()) { return Status::success(); }
    std::error_code ec;
    const auto fs_path = std::filesystem::path{std::string_view{path.data(), path.size()}};
    const auto file_sz = std::filesystem::file_size(fs_path, ec);
    if (ec) {
        return Status::error(StatusCode::io_error, "failed to query source file size", luisa::string{path});
    }
    if (offset > file_sz || out.size() > file_sz - offset) {
        return Status::error(StatusCode::invalid_argument, "file slice exceeds file size", luisa::string{path});
    }
    std::ifstream ifs{fs_path, std::ios::binary};
    if (!ifs) {
        return Status::error(StatusCode::io_error, "failed to open source file for reading", luisa::string{path});
    }
    ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!ifs) {
        return Status::error(StatusCode::io_error, "failed to seek source file", luisa::string{path});
    }
    ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(out.size()));
    if (!ifs || static_cast<size_t>(ifs.gcount()) != out.size()) {
        return Status::error(StatusCode::io_error, "short read from source file", luisa::string{path});
    }
    return Status::success();
}

[[nodiscard]] Status write_file_exact(
    luisa::string_view path,
    uint64_t offset,
    luisa::span<const std::byte> data,
    bool truncate_create
) noexcept {
    const auto fs_path = std::filesystem::path{std::string_view{path.data(), path.size()}};
    std::fstream fs;
    if (truncate_create) {
        fs.open(fs_path, std::ios::binary | std::ios::out | std::ios::trunc);
    } else {
        fs.open(fs_path, std::ios::binary | std::ios::in | std::ios::out);
        if (!fs) {
            fs.clear();
            fs.open(fs_path, std::ios::binary | std::ios::out);
        }
    }
    if (!fs) {
        return Status::error(StatusCode::io_error, "failed to open destination file for writing", luisa::string{path});
    }
    if (offset > 0u) {
        fs.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
        if (!fs) {
            return Status::error(StatusCode::io_error, "failed to seek destination file", luisa::string{path});
        }
    }
    if (!data.empty()) {
        fs.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    fs.flush();
    if (!fs) {
        return Status::error(StatusCode::io_error, "failed to write destination file", luisa::string{path});
    }
    return Status::success();
}

[[nodiscard]] uint32_t pack_tail_word(luisa::span<const std::byte> tail_bytes) noexcept {
    uint32_t word = 0u;
    if (!tail_bytes.empty()) {
        std::memcpy(&word, tail_bytes.data(), std::min<size_t>(tail_bytes.size(), sizeof(uint32_t)));
    }
    return word;
}

}// namespace

const char *transfer_route_name(TransferRoute route) noexcept {
    switch (route) {
        case TransferRoute::automatic: return "auto";
        case TransferRoute::dstorage_only: return "dstorage";
        case TransferRoute::stream_copy: return "stream";
    }
    return "unknown";
}

void DStorageTransferContext::Deleter::operator()(DStorageTransferContext *ptr) const noexcept {
    if (ptr != nullptr) {
        luisa::delete_with_allocator(ptr);
    }
}

DStorageTransferContext::~DStorageTransferContext() noexcept {
    clear_file_cache();
    if (_download_stream) {
        _download_stream.synchronize();
    }
}

Result<DStorageTransferContext::UniquePtr> DStorageTransferContext::create(
    compute::Device &device,
    const DStorageTransferConfig &config
) noexcept {
    if (!device) {
        return Result<UniquePtr>::failure(
            StatusCode::invalid_argument,
            "DStorageTransferContext::create requires a valid device",
            "device"
        );
    }

    auto *raw = luisa::new_with_allocator<DStorageTransferContext>(PrivateTag{});
    UniquePtr ctx{raw};
    ctx->_device = device;
    ctx->_config = config;
    ctx->_caps = device.query_dstorage_capabilities();

    if (config.route == TransferRoute::stream_copy) {
        return Result<UniquePtr>::success(std::move(ctx));
    }

    // ---- Upload stream setup ------------------------------------------------
    compute::DStorageStreamOption upload_opt{};
    upload_opt.source = compute::DStorageStreamSource::AnySource;
    upload_opt.staging_buffer_size = config.staging_buffer_size;
    upload_opt.type = compute::DStorageStreamType::Upload;
    upload_opt.upload_file_io_mode = config.upload_file_io_mode;
    upload_opt.page_aligned_io = config.page_aligned_io;
    upload_opt.require_hardware_direct_io = config.require_hardware_direct_io;

    if (auto err = compute::dstorage_stream_option_error(upload_opt); !err.empty()) {
        return Result<UniquePtr>::failure(
            StatusCode::invalid_argument,
            luisa::string{err},
            "upload_stream_option"
        );
    }

    const bool upload_cap_ok =
        ctx->_caps.supports_upload &&
        compute::dstorage_stream_option_error(upload_opt, ctx->_caps).empty();

    if (upload_cap_ok) {
        ctx->_upload_stream = device.create_dstorage_stream(upload_opt);
    }
    if (!ctx->_upload_stream && config.route == TransferRoute::dstorage_only) {
        auto cap_err = compute::dstorage_stream_option_error(upload_opt, ctx->_caps);
        return Result<UniquePtr>::failure(
            StatusCode::unsupported,
            cap_err.empty()
                ? luisa::string{"backend does not support DirectStorage upload"}
                : luisa::string{cap_err},
            "dstorage_upload"
        );
    }

    // ---- Download stream setup (optional) -----------------------------------
    if (config.enable_download) {
        compute::DStorageStreamOption download_opt{};
        download_opt.source = compute::DStorageStreamSource::AnySource;
        download_opt.type = compute::DStorageStreamType::Download;
        download_opt.download_file_io_mode = config.download_file_io_mode;
        download_opt.page_aligned_io = config.page_aligned_io;
        download_opt.require_hardware_direct_io = config.require_hardware_direct_io;

        if (auto err = compute::dstorage_stream_option_error(download_opt); !err.empty()) {
            return Result<UniquePtr>::failure(
                StatusCode::invalid_argument,
                luisa::string{err},
                "download_stream_option"
            );
        }

        const bool download_cap_ok =
            ctx->_caps.supports_download &&
            compute::dstorage_stream_option_error(download_opt, ctx->_caps).empty();

        if (download_cap_ok) {
            ctx->_download_stream = device.create_dstorage_stream(download_opt);
        }
        if (!ctx->_download_stream && config.route == TransferRoute::dstorage_only) {
            auto cap_err = compute::dstorage_stream_option_error(download_opt, ctx->_caps);
            return Result<UniquePtr>::failure(
                StatusCode::unsupported,
                cap_err.empty()
                    ? luisa::string{"backend does not support DirectStorage download"}
                    : luisa::string{cap_err},
                "dstorage_download"
            );
        }
    }

    if (ctx->_upload_stream || ctx->_download_stream) {
        ctx->_event = device.create_timeline_event();
        if (!ctx->_event) {
            return Result<UniquePtr>::failure(
                StatusCode::internal_error,
                "failed to create TimelineEvent for DirectStorage stream ordering",
                "timeline_event"
            );
        }
    }

    return Result<UniquePtr>::success(std::move(ctx));
}

void DStorageTransferContext::clear_file_cache() noexcept {
    if (_upload_stream) {
        _upload_stream.synchronize();
    }
    _read_files.clear();
}

Result<compute::DStorageFile *> DStorageTransferContext::open_cached_read_file(luisa::string_view path) noexcept {
    if (path.empty()) {
        return Result<compute::DStorageFile *>::failure(
            StatusCode::invalid_argument,
            "file path must not be empty",
            "path"
        );
    }
    if (auto it = _read_files.find(path); it) {
        return Result<compute::DStorageFile *>::success(&it.value());
    }
    auto file = _device.open_dstorage_file(path);
    if (!file) {
        return Result<compute::DStorageFile *>::failure(
            StatusCode::io_error,
            "Device::open_dstorage_file failed",
            luisa::string{path}
        );
    }
    auto inserted = _read_files.emplace(vstd::string{path.data(), path.size()}, std::move(file));
    return Result<compute::DStorageFile *>::success(&inserted.value());
}

Status DStorageTransferContext::check_upload_alignment(uint64_t file_offset, uint64_t aligned_bytes) const noexcept {
    const size_t align = std::max<size_t>(
        _caps.upload_file_offset_alignment,
        _config.page_aligned_io ? 4096u : 1u
    );
    if (!is_aligned_to(file_offset, align)) {
        return Status::error(
            StatusCode::invalid_argument,
            "upload file_offset violates backend upload_file_offset_alignment",
            "file_offset"
        );
    }
    if (_config.page_aligned_io && !is_aligned_to(aligned_bytes, 4096u)) {
        return Status::error(
            StatusCode::invalid_argument,
            "upload byte_size violates page_aligned_io (4 KiB) requirement",
            "byte_size"
        );
    }
    return Status::success();
}

Status DStorageTransferContext::check_download_alignment(
    uint64_t file_offset,
    uint64_t byte_size,
    uint64_t device_offset
) const noexcept {
    const size_t f_off_align = std::max<size_t>(
        _caps.download_file_offset_alignment,
        _config.page_aligned_io ? 4096u : 1u
    );
    const size_t f_sz_align = std::max<size_t>(
        _caps.download_file_size_alignment,
        _config.page_aligned_io ? 4096u : 1u
    );
    const size_t d_off_align = std::max<size_t>(
        _caps.download_device_offset_alignment,
        _config.page_aligned_io ? 4096u : 1u
    );
    if (!is_aligned_to(file_offset, f_off_align)) {
        return Status::error(StatusCode::invalid_argument, "download file_offset violates alignment", "file_offset");
    }
    if (!is_aligned_to(byte_size, f_sz_align)) {
        return Status::error(StatusCode::invalid_argument, "download byte_size violates alignment", "byte_size");
    }
    if (!is_aligned_to(device_offset, d_off_align)) {
        return Status::error(StatusCode::invalid_argument, "download device_offset violates alignment", "device_offset");
    }
    return Status::success();
}

Status DStorageTransferContext::stream_upload_from_file(
    luisa::string_view path,
    uint64_t file_offset,
    uint64_t byte_size,
    compute::BufferView<uint32_t> dst_words,
    compute::Stream &compute_stream
) noexcept {
    if (byte_size == 0u) { return Status::success(); }
    const uint64_t full_words = byte_size / sizeof(uint32_t);
    const uint64_t full_bytes = full_words * sizeof(uint32_t);
    const uint64_t tail_bytes = byte_size - full_bytes;

    luisa::vector<std::byte> staging;
    const size_t chunk_cap = static_cast<size_t>(std::min<uint64_t>(byte_size, kMaxStreamChunkBytes));
    staging.resize(chunk_cap);

    uint64_t uploaded = 0u;
    while (uploaded < full_bytes) {
        uint64_t chunk = std::min<uint64_t>(full_bytes - uploaded, kMaxStreamChunkBytes);
        chunk = (chunk / sizeof(uint32_t)) * sizeof(uint32_t);
        if (auto s = read_file_exact(path, file_offset + uploaded, luisa::span<std::byte>{staging.data(), static_cast<size_t>(chunk)}); !s.ok()) {
            return s;
        }
        const uint64_t word_off = uploaded / sizeof(uint32_t);
        const uint64_t word_cnt = chunk / sizeof(uint32_t);
        compute_stream
            << dst_words.subview(static_cast<size_t>(word_off), static_cast<size_t>(word_cnt))
                   .copy_from(luisa::span<const uint32_t>{
                       reinterpret_cast<const uint32_t *>(staging.data()),
                       static_cast<size_t>(word_cnt)})
            << compute::synchronize();
        uploaded += chunk;
    }

    if (tail_bytes > 0u) {
        std::byte tail_buf[4]{};
        if (auto s = read_file_exact(path, file_offset + full_bytes, luisa::span<std::byte>{tail_buf, static_cast<size_t>(tail_bytes)}); !s.ok()) {
            return s;
        }
        const uint32_t tail_word = pack_tail_word(luisa::span<const std::byte>{tail_buf, static_cast<size_t>(tail_bytes)});
        compute_stream
            << dst_words.subview(static_cast<size_t>(full_words), 1u)
                   .copy_from(luisa::span<const uint32_t>{&tail_word, 1u})
            << compute::synchronize();
    }

    ++_stats.stream_upload_ops;
    _stats.stream_upload_bytes += byte_size;
    return Status::success();
}

Status DStorageTransferContext::stream_upload_from_host(
    luisa::span<const std::byte> src_bytes,
    compute::BufferView<uint32_t> dst_words,
    compute::Stream &compute_stream
) noexcept {
    const uint64_t byte_size = src_bytes.size();
    if (byte_size == 0u) { return Status::success(); }
    const uint64_t full_words = byte_size / sizeof(uint32_t);
    const uint64_t full_bytes = full_words * sizeof(uint32_t);
    const uint64_t tail_bytes = byte_size - full_bytes;

    compute::CommandList cl;
    uint64_t uploaded = 0u;
    while (uploaded < full_bytes) {
        uint64_t chunk = std::min<uint64_t>(full_bytes - uploaded, kMaxStreamChunkBytes);
        chunk = (chunk / sizeof(uint32_t)) * sizeof(uint32_t);
        const uint64_t word_off = uploaded / sizeof(uint32_t);
        const uint64_t word_cnt = chunk / sizeof(uint32_t);
        cl << dst_words.subview(static_cast<size_t>(word_off), static_cast<size_t>(word_cnt))
                  .copy_from(luisa::span<const uint32_t>{
                      reinterpret_cast<const uint32_t *>(src_bytes.data() + uploaded),
                      static_cast<size_t>(word_cnt)});
        uploaded += chunk;
    }
    uint32_t tail_word = 0u;
    if (tail_bytes > 0u) {
        tail_word = pack_tail_word(src_bytes.subspan(static_cast<size_t>(full_bytes), static_cast<size_t>(tail_bytes)));
        cl << dst_words.subview(static_cast<size_t>(full_words), 1u)
                  .copy_from(luisa::span<const uint32_t>{&tail_word, 1u});
    }
    // Synchronize so caller-owned host buffer & stack tail_word stay alive through copy.
    compute_stream << cl.commit() << compute::synchronize();
    ++_stats.stream_upload_ops;
    _stats.stream_upload_bytes += byte_size;
    return Status::success();
}

Status DStorageTransferContext::upload_from_file(
    luisa::string_view path,
    uint64_t file_offset,
    uint64_t byte_size,
    compute::BufferView<uint32_t> dst_words,
    compute::Stream &compute_stream
) noexcept {
    if (!compute_stream) {
        return Status::error(StatusCode::invalid_argument, "upload_from_file requires a valid compute stream", "compute_stream");
    }
    if (byte_size == 0u) { return Status::success(); }
    const uint64_t required_words = (byte_size + sizeof(uint32_t) - 1u) / sizeof(uint32_t);
    if (dst_words.size() < required_words) {
        return Status::error(StatusCode::invalid_argument, "destination buffer view is smaller than byte_size", "dst_words");
    }

    const uint64_t full_words = byte_size / sizeof(uint32_t);
    const uint64_t full_bytes = full_words * sizeof(uint32_t);
    const uint64_t tail_bytes = byte_size - full_bytes;

    const bool want_dstorage = (_config.route != TransferRoute::stream_copy) && static_cast<bool>(_upload_stream);
    if (want_dstorage && full_bytes > 0u) {
        auto align_status = check_upload_alignment(file_offset, full_bytes);
        if (!align_status.ok()) {
            if (_config.route == TransferRoute::dstorage_only) {
                return align_status;
            }
            return stream_upload_from_file(path, file_offset, byte_size, dst_words, compute_stream);
        }

        auto file_res = open_cached_read_file(path);
        if (!file_res.ok()) {
            return file_res.status;
        }
        auto &file = *file_res.value.value();
        const uint64_t file_size = file.size_bytes();
        if (file_offset > file_size || byte_size > file_size - file_offset) {
            return Status::error(StatusCode::invalid_argument, "file slice exceeds opened DStorageFile size", luisa::string{path});
        }

        const uint64_t pre_ticket = ++_event_fence;
        compute_stream << _event.signal(pre_ticket);
        const uint64_t ticket = ++_event_fence;
        _upload_stream
            << _event.wait(pre_ticket)
            << file.view(static_cast<size_t>(file_offset), static_cast<size_t>(full_bytes))
                   .copy_to(dst_words.subview(0u, static_cast<size_t>(full_words)))
            << _event.signal(ticket);
        compute_stream << _event.wait(ticket);

        ++_stats.dstorage_upload_ops;
        _stats.dstorage_upload_bytes += full_bytes;

        if (tail_bytes > 0u) {
            std::byte tail_buf[4]{};
            if (auto s = read_file_exact(path, file_offset + full_bytes, luisa::span<std::byte>{tail_buf, static_cast<size_t>(tail_bytes)}); !s.ok()) {
                return s;
            }
            const uint32_t tail_word = pack_tail_word(luisa::span<const std::byte>{tail_buf, static_cast<size_t>(tail_bytes)});
            compute_stream
                << dst_words.subview(static_cast<size_t>(full_words), 1u)
                       .copy_from(luisa::span<const uint32_t>{&tail_word, 1u})
                << compute::synchronize();
            _stats.stream_upload_bytes += tail_bytes;
        }
        return Status::success();
    }

    if (_config.route == TransferRoute::dstorage_only && full_bytes > 0u) {
        return Status::error(StatusCode::unsupported, "DirectStorage upload stream is unavailable", "dstorage_upload");
    }
    return stream_upload_from_file(path, file_offset, byte_size, dst_words, compute_stream);
}

Status DStorageTransferContext::upload_from_file(
    luisa::string_view path,
    uint64_t file_offset,
    uint64_t byte_size,
    compute::BufferView<float> dst_floats,
    compute::Stream &compute_stream
) noexcept {
    if (byte_size % sizeof(float) != 0u) {
        return Status::error(StatusCode::invalid_argument, "float buffer upload byte_size must be a multiple of 4", "byte_size");
    }
    return upload_from_file(path, file_offset, byte_size, dst_floats.as<uint32_t>(), compute_stream);
}

Status DStorageTransferContext::upload_file_batch(
    luisa::span<const DStorageFileUploadItem> items,
    compute::Stream &compute_stream
) noexcept {
    if (!compute_stream) {
        return Status::error(StatusCode::invalid_argument, "upload_file_batch requires a valid compute stream", "compute_stream");
    }
    if (items.empty()) { return Status::success(); }

    const bool can_dstorage = (_config.route != TransferRoute::stream_copy) && static_cast<bool>(_upload_stream);
    if (!can_dstorage) {
        if (_config.route == TransferRoute::dstorage_only) {
            return Status::error(StatusCode::unsupported, "DirectStorage upload stream is unavailable", "dstorage_upload");
        }
        for (const auto &item : items) {
            if (auto s = stream_upload_from_file(item.path, item.file_offset, item.byte_size, item.dst_words, compute_stream); !s.ok()) {
                return s;
            }
        }
        return Status::success();
    }

    // Validate all items up front before issuing any commands.
    struct PendingTail {
        size_t item_index{0u};
        uint64_t full_words{0u};
        uint64_t full_bytes{0u};
        uint64_t tail_bytes{0u};
    };
    luisa::vector<PendingTail> tails;
    luisa::vector<size_t> fallback_indices;
    luisa::vector<std::pair<size_t, compute::DStorageFile *>> dstorage_items;
    dstorage_items.reserve(items.size());

    for (size_t i = 0u; i < items.size(); ++i) {
        const auto &item = items[i];
        if (item.byte_size == 0u) { continue; }
        const uint64_t required_words = (item.byte_size + sizeof(uint32_t) - 1u) / sizeof(uint32_t);
        if (item.dst_words.size() < required_words) {
            return Status::error(StatusCode::invalid_argument, "destination buffer view is smaller than byte_size", item.path);
        }
        const uint64_t full_words = item.byte_size / sizeof(uint32_t);
        const uint64_t full_bytes = full_words * sizeof(uint32_t);
        const uint64_t tail_bytes = item.byte_size - full_bytes;
        if (full_bytes == 0u) {
            fallback_indices.push_back(i);
            continue;
        }
        auto align_s = check_upload_alignment(item.file_offset, full_bytes);
        if (!align_s.ok()) {
            if (_config.route == TransferRoute::dstorage_only) { return align_s; }
            fallback_indices.push_back(i);
            continue;
        }
        auto file_res = open_cached_read_file(item.path);
        if (!file_res.ok()) { return file_res.status; }
        auto *file = file_res.value.value();
        const uint64_t fsz = file->size_bytes();
        if (item.file_offset > fsz || item.byte_size > fsz - item.file_offset) {
            return Status::error(StatusCode::invalid_argument, "file slice exceeds opened DStorageFile size", item.path);
        }
        dstorage_items.emplace_back(i, file);
        if (tail_bytes > 0u) {
            tails.push_back(PendingTail{i, full_words, full_bytes, tail_bytes});
        }
    }

    if (!dstorage_items.empty()) {
        // Order the upload stream behind any prior compute_stream work (e.g.
        // sparse UpdateTileMappings or previous kernels reading dst_words) so
        // there is neither a WAR hazard nor a cross-queue TLB visibility race.
        const uint64_t pre_ticket = ++_event_fence;
        compute_stream << _event.signal(pre_ticket);
        _upload_stream << _event.wait(pre_ticket);

        // Flush when the destination buffer handle changes so backends that
        // coalesce adjacent device addresses within a single command list
        // cannot fuse copies across two distinct buffer allocations (e.g.
        // CUDA cuMemcpyDtoDAsync / cuMemcpyHtoDAsync across adjacent cuMemAlloc
        // blocks). Arena-packed uploads share one handle and stay in one list.
        compute::DStorageCommandList dcl;
        uint64_t batch_bytes = 0u;
        uint64_t current_dst_handle = 0u;
        bool has_current_handle = false;
        for (const auto &[idx, file] : dstorage_items) {
            const auto &item = items[idx];
            const uint64_t dst_handle = item.dst_words.handle();
            if (has_current_handle && dst_handle != current_dst_handle && !dcl.empty()) {
                _upload_stream << dcl.commit();
                dcl.clear();
            }
            current_dst_handle = dst_handle;
            has_current_handle = true;
            const uint64_t full_words = item.byte_size / sizeof(uint32_t);
            const uint64_t full_bytes = full_words * sizeof(uint32_t);
            dcl << file->view(static_cast<size_t>(item.file_offset), static_cast<size_t>(full_bytes))
                       .copy_to(item.dst_words.subview(0u, static_cast<size_t>(full_words)));
            batch_bytes += full_bytes;
        }
        const uint64_t ticket = ++_event_fence;
        if (!dcl.empty()) {
            _upload_stream << dcl.commit();
        }
        _upload_stream << _event.signal(ticket);
        compute_stream << _event.wait(ticket);
        _stats.dstorage_upload_ops += dstorage_items.size();
        _stats.dstorage_upload_bytes += batch_bytes;
    }

    for (const auto &t : tails) {
        const auto &item = items[t.item_index];
        std::byte tail_buf[4]{};
        if (auto s = read_file_exact(item.path, item.file_offset + t.full_bytes, luisa::span<std::byte>{tail_buf, static_cast<size_t>(t.tail_bytes)}); !s.ok()) {
            return s;
        }
        const uint32_t tail_word = pack_tail_word(luisa::span<const std::byte>{tail_buf, static_cast<size_t>(t.tail_bytes)});
        compute_stream
            << item.dst_words.subview(static_cast<size_t>(t.full_words), 1u)
                   .copy_from(luisa::span<const uint32_t>{&tail_word, 1u})
            << compute::synchronize();
        _stats.stream_upload_bytes += t.tail_bytes;
    }

    for (const size_t idx : fallback_indices) {
        const auto &item = items[idx];
        if (auto s = stream_upload_from_file(item.path, item.file_offset, item.byte_size, item.dst_words, compute_stream); !s.ok()) {
            return s;
        }
    }
    return Status::success();
}

Status DStorageTransferContext::upload_from_host(
    luisa::span<const std::byte> src_bytes,
    compute::BufferView<uint32_t> dst_words,
    compute::Stream &compute_stream
) noexcept {
    if (!compute_stream) {
        return Status::error(StatusCode::invalid_argument, "upload_from_host requires a valid compute stream", "compute_stream");
    }
    const uint64_t byte_size = src_bytes.size();
    if (byte_size == 0u) { return Status::success(); }
    const uint64_t required_words = (byte_size + sizeof(uint32_t) - 1u) / sizeof(uint32_t);
    if (dst_words.size() < required_words) {
        return Status::error(StatusCode::invalid_argument, "destination buffer view is smaller than src_bytes", "dst_words");
    }

    const uint64_t full_words = byte_size / sizeof(uint32_t);
    const uint64_t full_bytes = full_words * sizeof(uint32_t);
    const uint64_t tail_bytes = byte_size - full_bytes;

    const bool want_dstorage = (_config.route != TransferRoute::stream_copy) && static_cast<bool>(_upload_stream);
    if (want_dstorage && full_bytes > 0u) {
        auto pinned = _device.pin_dstorage_memory(src_bytes.data(), static_cast<size_t>(full_bytes));
        if (pinned) {
            // Order behind prior compute_stream work (WAR / sparse-map safety) and
            // synchronize _upload_stream before returning so caller-owned src_bytes
            // can safely be modified or freed immediately after this call.
            const uint64_t pre_ticket = ++_event_fence;
            compute_stream << _event.signal(pre_ticket);
            _upload_stream
                << _event.wait(pre_ticket)
                << pinned.copy_to(dst_words.subview(0u, static_cast<size_t>(full_words)))
                << compute::synchronize();
            ++_stats.dstorage_upload_ops;
            _stats.dstorage_upload_bytes += full_bytes;
            if (tail_bytes > 0u) {
                const uint32_t tail_word = pack_tail_word(src_bytes.subspan(static_cast<size_t>(full_bytes), static_cast<size_t>(tail_bytes)));
                compute_stream
                    << dst_words.subview(static_cast<size_t>(full_words), 1u)
                           .copy_from(luisa::span<const uint32_t>{&tail_word, 1u})
                    << compute::synchronize();
                _stats.stream_upload_bytes += tail_bytes;
            }
            return Status::success();
        }
        if (_config.route == TransferRoute::dstorage_only) {
            return Status::error(StatusCode::unsupported, "Device::pin_dstorage_memory failed under dstorage_only route", "pin_dstorage_memory");
        }
    } else if (_config.route == TransferRoute::dstorage_only && full_bytes > 0u) {
        return Status::error(StatusCode::unsupported, "DirectStorage upload stream is unavailable", "dstorage_upload");
    }

    return stream_upload_from_host(src_bytes, dst_words, compute_stream);
}

Status DStorageTransferContext::stream_download_to_host(
    compute::BufferView<uint32_t> src_words,
    luisa::span<std::byte> dst_bytes,
    compute::Stream &compute_stream
) noexcept {
    const uint64_t byte_size = dst_bytes.size();
    if (byte_size == 0u) { return Status::success(); }
    const uint64_t required_words = (byte_size + sizeof(uint32_t) - 1u) / sizeof(uint32_t);
    luisa::vector<uint32_t> tmp(static_cast<size_t>(required_words));
    compute_stream
        << src_words.subview(0u, static_cast<size_t>(required_words))
               .copy_to(luisa::span<uint32_t>{tmp.data(), tmp.size()})
        << compute::synchronize();
    std::memcpy(dst_bytes.data(), tmp.data(), static_cast<size_t>(byte_size));
    ++_stats.stream_download_ops;
    _stats.stream_download_bytes += byte_size;
    return Status::success();
}

Status DStorageTransferContext::stream_download_to_file(
    compute::BufferView<uint32_t> src_words,
    uint64_t byte_size,
    luisa::string_view path,
    uint64_t file_offset,
    compute::Stream &compute_stream,
    bool truncate_create
) noexcept {
    luisa::vector<std::byte> host_buf(static_cast<size_t>(byte_size));
    if (byte_size > 0u) {
        if (auto s = stream_download_to_host(src_words, luisa::span<std::byte>{host_buf.data(), host_buf.size()}, compute_stream); !s.ok()) {
            return s;
        }
    }
    return write_file_exact(path, file_offset, luisa::span<const std::byte>{host_buf.data(), host_buf.size()}, truncate_create);
}

Status DStorageTransferContext::download_to_file(
    compute::BufferView<uint32_t> src_words,
    uint64_t byte_size,
    luisa::string_view path,
    uint64_t file_offset,
    compute::Stream &compute_stream,
    bool truncate_create
) noexcept {
    if (!compute_stream) {
        return Status::error(StatusCode::invalid_argument, "download_to_file requires a valid compute stream", "compute_stream");
    }
    if (path.empty()) {
        return Status::error(StatusCode::invalid_argument, "download_to_file path must not be empty", "path");
    }
    const uint64_t required_words = (byte_size + sizeof(uint32_t) - 1u) / sizeof(uint32_t);
    if (src_words.size() < required_words) {
        return Status::error(StatusCode::invalid_argument, "source buffer view is smaller than byte_size", "src_words");
    }
    if (byte_size == 0u) {
        return write_file_exact(path, file_offset, {}, truncate_create);
    }

    const bool want_dstorage = (_config.route != TransferRoute::stream_copy) && static_cast<bool>(_download_stream);
    const bool word_exact = (byte_size % sizeof(uint32_t)) == 0u;
    if (want_dstorage && word_exact) {
        const auto sub_view = src_words.subview(0u, static_cast<size_t>(required_words));
        auto align_s = check_download_alignment(file_offset, byte_size, sub_view.offset_bytes());
        if (!align_s.ok()) {
            if (_config.route == TransferRoute::dstorage_only) { return align_s; }
            return stream_download_to_file(src_words, byte_size, path, file_offset, compute_stream, truncate_create);
        }

        // If this path was cached for reading, drop the cached handle so OS write
        // sharing cannot conflict with an open read handle.
        if (auto it = _read_files.find(path); it) {
            if (_upload_stream) { _upload_stream.synchronize(); }
            _read_files.remove(it);
        }

        auto open_dst_file = [&]() noexcept -> compute::DStorageFile {
            if (truncate_create) {
                return _device.create_dstorage_file(path, static_cast<size_t>(file_offset + byte_size));
            }
            compute::DStorageFileOpenOption open_opt{};
            open_opt.access = compute::DStorageFileAccess::ReadWrite;
            auto f = _device.open_dstorage_file(path, open_opt);
            if (f) { return f; }
            return _device.create_dstorage_file(path, static_cast<size_t>(file_offset + byte_size));
        };
        auto dst_file = open_dst_file();
        if (!dst_file) {
            if (_config.route == TransferRoute::dstorage_only) {
                return Status::error(StatusCode::io_error, "failed to create/open destination DStorageFile", luisa::string{path});
            }
            return stream_download_to_file(src_words, byte_size, path, file_offset, compute_stream, truncate_create);
        }

        const uint64_t ticket = ++_event_fence;
        compute_stream << _event.signal(ticket);
        _download_stream
            << _event.wait(ticket)
            << dst_file.copy_from(static_cast<size_t>(file_offset), compute::DStorageDeviceView{sub_view})
            << compute::synchronize();

        const auto err = _download_stream.poll_last_error();
        if (err.code != compute::DStorageErrorCode::Ok) {
            return Status::error(
                StatusCode::io_error,
                err.message.empty() ? luisa::string{"DirectStorage file download failed"} : err.message,
                luisa::string{path}
            );
        }

        ++_stats.dstorage_download_ops;
        _stats.dstorage_download_bytes += byte_size;
        return Status::success();
    }

    if (_config.route == TransferRoute::dstorage_only) {
        return Status::error(
            StatusCode::unsupported,
            word_exact
                ? "DirectStorage download stream is unavailable"
                : "dstorage_only file download requires a 4-byte-multiple byte_size",
            "dstorage_download"
        );
    }
    return stream_download_to_file(src_words, byte_size, path, file_offset, compute_stream, truncate_create);
}

Status DStorageTransferContext::download_to_host(
    compute::BufferView<uint32_t> src_words,
    luisa::span<std::byte> dst_bytes,
    compute::Stream &compute_stream
) noexcept {
    if (!compute_stream) {
        return Status::error(StatusCode::invalid_argument, "download_to_host requires a valid compute stream", "compute_stream");
    }
    const uint64_t byte_size = dst_bytes.size();
    if (byte_size == 0u) { return Status::success(); }
    const uint64_t required_words = (byte_size + sizeof(uint32_t) - 1u) / sizeof(uint32_t);
    if (src_words.size() < required_words) {
        return Status::error(StatusCode::invalid_argument, "source buffer view is smaller than dst_bytes", "src_words");
    }

    const bool word_exact = (byte_size % sizeof(uint32_t)) == 0u;
    const bool want_dstorage =
        (_config.route != TransferRoute::stream_copy) &&
        static_cast<bool>(_download_stream) &&
        _caps.supports_external_host_download &&
        word_exact;

    if (want_dstorage) {
        const auto sub_view = src_words.subview(0u, static_cast<size_t>(required_words));
        if (!is_aligned_to(sub_view.offset_bytes(), _caps.download_device_offset_alignment)) {
            if (_config.route == TransferRoute::dstorage_only) {
                return Status::error(StatusCode::invalid_argument, "download device_offset violates alignment", "src_words");
            }
            return stream_download_to_host(src_words, dst_bytes, compute_stream);
        }

        const uint64_t ticket = ++_event_fence;
        compute_stream << _event.signal(ticket);
        _download_stream
            << _event.wait(ticket)
            << compute::DStorageDeviceView{sub_view}.copy_to(dst_bytes)
            << compute::synchronize();

        const auto err = _download_stream.poll_last_error();
        if (err.code != compute::DStorageErrorCode::Ok) {
            return Status::error(
                StatusCode::io_error,
                err.message.empty() ? luisa::string{"DirectStorage host download failed"} : err.message,
                "download_to_host"
            );
        }
        ++_stats.dstorage_download_ops;
        _stats.dstorage_download_bytes += byte_size;
        return Status::success();
    }

    if (_config.route == TransferRoute::dstorage_only) {
        return Status::error(
            StatusCode::unsupported,
            "DirectStorage external host download is unavailable or byte_size is not a multiple of 4",
            "dstorage_download"
        );
    }
    return stream_download_to_host(src_words, dst_bytes, compute_stream);
}

}// namespace luisa::inference
