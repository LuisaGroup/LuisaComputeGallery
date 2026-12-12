#pragma once
// Shared DirectStorage weight upload and download context for lc-inference-common.
//
// Built directly on LuisaCompute's first-class runtime DirectStorage API
// (`luisa/runtime/dstorage.h`, `luisa/runtime/dstorage_stream.h`,
// `Device::query_dstorage_capabilities()`, `Device::create_dstorage_stream()`,
// `DStorageFile`, `DStorageDeviceView`, and `TimelineEvent` cross-stream sync).
//
// Design contracts:
//  - Upload and download are separate single-direction `DStorageStream`s
//    (`DStorageStreamType::Upload` with `AnySource` and `DStorageStreamType::Download`),
//    coordinated with the caller's `compute::Stream` via a `compute::TimelineEvent`
//    (zero host stalls on file-backed uploads).
//  - Capability-driven & fail-closed:
//      * `TransferRoute::automatic`: uses DStorage when supported by the backend
//        and the transfer satisfies alignment/size contracts; falls back cleanly to
//        sliced `compute::Stream` copies otherwise.
//      * `TransferRoute::dstorage_only`: fails closed (`StatusCode::unsupported` /
//        `StatusCode::invalid_argument`) whenever DStorage cannot serve the request.
//      * `TransferRoute::stream_copy`: always uses `compute::Stream` copies (A/B
//        differential testing and profiling baseline).
//  - Sub-word tail safety: word-typed device buffers (`BufferView<uint32_t>`) with
//    `byte_size % 4 != 0` transfer the `4 * (byte_size / 4)` prefix directly and
//    zero-pad the trailing 1..3 bytes in the final `uint32_t` word.
//  - Cross-static-lib ABI safety: owned via `UniquePtr` with a custom
//    `luisa::delete_with_allocator` deleter.
//  - Host-only: no DSL types, no RTTI, no C++ exceptions.

#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/dstorage.h>
#include <luisa/runtime/dstorage_stream.h>
#include <luisa/runtime/event.h>
#include <luisa/runtime/stream.h>
#include <luisa/vstl/common.h>

#include "inference/common/host_core.h"

namespace luisa::inference {

enum class TransferRoute : uint8_t {
    automatic = 0u,     // Prefer DStorage when capable & aligned; fall back to stream copy.
    dstorage_only = 1u, // Require DStorage; fail closed when unavailable or misaligned.
    stream_copy = 2u,   // Force ordinary compute::Stream copies (A/B baseline).
};

[[nodiscard]] const char *transfer_route_name(TransferRoute route) noexcept;

struct DStorageTransferConfig {
    TransferRoute route{TransferRoute::automatic};
    size_t staging_buffer_size{compute::DStorageStreamOption::default_staging_buffer_size};
    bool enable_download{true};
    compute::DStorageUploadFileIOMode upload_file_io_mode{compute::DStorageUploadFileIOMode::Auto};
    compute::DStorageFileIOMode download_file_io_mode{compute::DStorageFileIOMode::Auto};
    bool require_hardware_direct_io{false};
    bool page_aligned_io{false};
};

struct DStorageTransferStats {
    uint64_t dstorage_upload_ops{0u};
    uint64_t dstorage_upload_bytes{0u};
    uint64_t stream_upload_ops{0u};
    uint64_t stream_upload_bytes{0u};
    uint64_t dstorage_download_ops{0u};
    uint64_t dstorage_download_bytes{0u};
    uint64_t stream_download_ops{0u};
    uint64_t stream_download_bytes{0u};
};

// Descriptor for one file-backed weight slice in a batched upload.
struct DStorageFileUploadItem {
    luisa::string path{};
    uint64_t file_offset{0u};
    uint64_t byte_size{0u};
    compute::BufferView<uint32_t> dst_words{};
};

class DStorageTransferContext {
public:
    struct Deleter {
        void operator()(DStorageTransferContext *ptr) const noexcept;
    };
    using UniquePtr = luisa::unique_ptr<DStorageTransferContext, Deleter>;

    // Create a transfer context bound to `device`. Fails closed if `device` is
    // invalid, if stream options are self-contradictory, or if
    // `route == TransferRoute::dstorage_only` and the backend lacks upload
    // (or requested download) support.
    [[nodiscard]] static Result<UniquePtr> create(
        compute::Device &device,
        const DStorageTransferConfig &config = {}
    ) noexcept;

private:
    struct PrivateTag {};

public:
    explicit DStorageTransferContext(PrivateTag) noexcept {}
    ~DStorageTransferContext() noexcept;
    DStorageTransferContext(const DStorageTransferContext &) = delete;
    DStorageTransferContext &operator=(const DStorageTransferContext &) = delete;
    DStorageTransferContext(DStorageTransferContext &&) = delete;
    DStorageTransferContext &operator=(DStorageTransferContext &&) = delete;

    [[nodiscard]] const compute::DStorageCapabilities &capabilities() const noexcept { return _caps; }
    [[nodiscard]] TransferRoute route() const noexcept { return _config.route; }
    [[nodiscard]] bool has_dstorage_upload() const noexcept { return static_cast<bool>(_upload_stream); }
    [[nodiscard]] bool has_dstorage_download() const noexcept { return static_cast<bool>(_download_stream); }
    [[nodiscard]] const DStorageTransferStats &stats() const noexcept { return _stats; }
    void reset_stats() noexcept { _stats = {}; }

    // Upload `[file_offset, file_offset + byte_size)` from `path` into `dst_words`.
    // Orders the transfer before subsequent work on `compute_stream` via a
    // device-side TimelineEvent (zero host sync when DStorage serves the upload).
    [[nodiscard]] Status upload_from_file(
        luisa::string_view path,
        uint64_t file_offset,
        uint64_t byte_size,
        compute::BufferView<uint32_t> dst_words,
        compute::Stream &compute_stream
    ) noexcept;

    // Convenience typed upload for dense FP32 buffers (e.g. .mmegm weights).
    [[nodiscard]] Status upload_from_file(
        luisa::string_view path,
        uint64_t file_offset,
        uint64_t byte_size,
        compute::BufferView<float> dst_floats,
        compute::Stream &compute_stream
    ) noexcept;

    // Upload a batch of file-backed weight slices into device word buffers using
    // a single cross-stream TimelineEvent fence for all DStorage-served items.
    [[nodiscard]] Status upload_file_batch(
        luisa::span<const DStorageFileUploadItem> items,
        compute::Stream &compute_stream
    ) noexcept;

    // Upload host bytes into `dst_words`. When DStorage upload is active, uses
    // `pin_dstorage_memory` on the upload stream and synchronizes before return
    // so caller-owned host buffers remain safe to free immediately.
    [[nodiscard]] Status upload_from_host(
        luisa::span<const std::byte> src_bytes,
        compute::BufferView<uint32_t> dst_words,
        compute::Stream &compute_stream
    ) noexcept;

    // Download `byte_size` bytes from `src_words` to `path` at `file_offset`.
    // Orders `compute_stream` writes before the download via TimelineEvent and
    // waits for file completion before returning.
    [[nodiscard]] Status download_to_file(
        compute::BufferView<uint32_t> src_words,
        uint64_t byte_size,
        luisa::string_view path,
        uint64_t file_offset,
        compute::Stream &compute_stream,
        bool truncate_create = true
    ) noexcept;

    // Download `dst_bytes.size()` bytes from `src_words` into host memory.
    // Orders `compute_stream` writes before the download via TimelineEvent and
    // synchronizes before returning so `dst_bytes` is immediately readable.
    [[nodiscard]] Status download_to_host(
        compute::BufferView<uint32_t> src_words,
        luisa::span<std::byte> dst_bytes,
        compute::Stream &compute_stream
    ) noexcept;

    // Synchronize the upload stream and release all cached read-only DStorageFile
    // handles (call before removing or overwriting source files on disk).
    void clear_file_cache() noexcept;

private:
    [[nodiscard]] Result<compute::DStorageFile *> open_cached_read_file(luisa::string_view path) noexcept;
    [[nodiscard]] Status check_upload_alignment(uint64_t file_offset, uint64_t aligned_bytes) const noexcept;
    [[nodiscard]] Status check_download_alignment(uint64_t file_offset, uint64_t byte_size, uint64_t device_offset) const noexcept;
    [[nodiscard]] Status stream_upload_from_file(
        luisa::string_view path,
        uint64_t file_offset,
        uint64_t byte_size,
        compute::BufferView<uint32_t> dst_words,
        compute::Stream &compute_stream
    ) noexcept;
    [[nodiscard]] Status stream_upload_from_host(
        luisa::span<const std::byte> src_bytes,
        compute::BufferView<uint32_t> dst_words,
        compute::Stream &compute_stream
    ) noexcept;
    [[nodiscard]] Status stream_download_to_file(
        compute::BufferView<uint32_t> src_words,
        uint64_t byte_size,
        luisa::string_view path,
        uint64_t file_offset,
        compute::Stream &compute_stream,
        bool truncate_create
    ) noexcept;
    [[nodiscard]] Status stream_download_to_host(
        compute::BufferView<uint32_t> src_words,
        luisa::span<std::byte> dst_bytes,
        compute::Stream &compute_stream
    ) noexcept;

    compute::Device _device{};
    DStorageTransferConfig _config{};
    compute::DStorageCapabilities _caps{};
    compute::DStorageStream _upload_stream{};
    compute::DStorageStream _download_stream{};
    compute::TimelineEvent _event{};
    uint64_t _event_fence{0u};
    vstd::HashMap<vstd::string, compute::DStorageFile> _read_files{};
    DStorageTransferStats _stats{};
};

}// namespace luisa::inference
