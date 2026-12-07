#pragma once
// Qwen3.5-4B shared engine layer -- DStorageExt upload pipeline.
//
// opt_plan/10-memory-optimization.md section 3b. This is the ONLY host->device
// payload transport of the qwen layer: no `copy_from(span)` upload loop, no
// `pin_memory()` staging fallback, no enable/disable switch.
//
// Paths (the closed decision table of section 3b.3):
//  * A - direct file -> device: the GGUF payload range is read straight into the
//        destination byte range (zero host staging). This is the weight-upload
//        bulk (a BF16 tensor's GGUF bytes ARE its device bytes).
//  * B - host -> device: the CPU writes a converted payload into a
//        `DStorageHostMemory` block and the batch moves it. Used for the
//        BF16->F32 dense tensors and for the FP8 quantisation variant.
//  * C - compressed sidecar (`.dsgk`, GDeflate), an optional accelerator beside
//        the authoritative GGUF.
//
// Rules:
//  - `device.extension<DStorageExt>() == nullptr`, an invalid `create_stream()`
//    or a failed `allocate_host_memory()` is a RECOVERABLE failure
//    (`unsupported`/`out_of_memory`) naming the backend and the failing call.
//    There is no downgrade path.
//  - Exactly one visibility barrier: `wait_ready()` (drain errors ->
//    stream synchronize -> counters). `upload()` calls it unless the caller asks
//    for the pipelined form.
//  - `DStorageExt` never leaks past this header: the pipeline owns the stream,
//    the file handles, the batch builder and the host blocks.

#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/device.h>

#include "qwen/caps.h"
#include "qwen/common.h"

namespace luisa::qwen {

// Anything at or above this size is a payload upload and must travel through
// this pipeline. The single documented exception is the <=64 B per-step scalar
// bounce of the decode/prefill id staging (section 3b.7).
inline constexpr uint64_t kDStorageUploadMinBytes = 4096u;

struct QwenUploadPaths {
    uint64_t direct_from_file_bytes{0};
    uint64_t pinned_from_host_bytes{0};
    uint64_t sidecar_bytes{0};
};

struct QwenDSUploadOptions {
    // Barrier policy of the weight upload: true = upload() waits before it
    // returns (the default, and what every existing call site assumes).
    bool wait{true};
    // Sidecar policy resolved by the caller: `true` means "use it when present".
    bool sidecar{true};
    // Direct-path default chunk (the DX staging size). A request never exceeds
    // min(this, caps.max_compressed_request_bytes, caps.effective_staging_buffer_size).
    uint64_t ds_chunk_bytes{64ull << 20u};
    // In-flight watermark for the queue-status throttle.
    uint64_t ds_inflight_bytes{512ull << 20u};
    // DStoragePriority: 0 low, 1 normal, 2 high, 3 realtime (High default).
    uint32_t ds_priority{2u};
    // Process-wide staging size; 0 = leave the backend default and report what
    // the backend actually uses.
    uint64_t ds_staging_bytes{0};
};

class QwenDStoragePipeline;
// Allocate/free stay in qwen/ds_upload.cpp (the same TU), exactly like
// QwenTokenizer's deleter: eastl's default_delete resolves the default allocator
// through EASTL_* macros that are not reliably propagated to every gallery
// translation unit, so a cross-TU new/delete pair can free mimalloc memory with
// std::free. This deleter makes the destruction reachable from any TU without
// depending on that configuration.
struct QwenDStoragePipelineDeleter {
    void operator()(QwenDStoragePipeline *pipeline) const noexcept;
};
using QwenDStoragePipelinePtr = luisa::unique_ptr<QwenDStoragePipeline,
                                                  QwenDStoragePipelineDeleter>;

class QwenDStoragePipeline {
public:
    struct Impl;

    // Never returns an invalid pipeline: an unavailable extension is a Status
    // failure (the loader fails closed). `caps_out` receives what was negotiated.
    [[nodiscard]] static Result<QwenDStoragePipelinePtr> create(
        compute::Device &device, const QwenDSUploadOptions &options,
        QwenDStorageCaps *caps_out = nullptr) noexcept;
    QwenDStoragePipeline(const QwenDStoragePipeline &) = delete;
    QwenDStoragePipeline &operator=(const QwenDStoragePipeline &) = delete;

    // ---- sources ---------------------------------------------------------
    // The GGUF itself (Path A source). `allow_full_mmap = false`: an 8.4 GiB
    // mapping is streamed in chunks, never mapped whole.
    [[nodiscard]] Status open_source_file(luisa::string_view path);
    // The optional `.dsgk` sidecar (Path C source).
    [[nodiscard]] Status open_sidecar_file(luisa::string_view path);
    [[nodiscard]] bool has_source_file() const noexcept;
    [[nodiscard]] bool has_sidecar_file() const noexcept;
    [[nodiscard]] uint64_t source_size_bytes() const noexcept;
    [[nodiscard]] uint64_t sidecar_size_bytes() const noexcept;

    // ---- host staging (Path B) -------------------------------------------
    // One write-combined, DMA-ready block. Repeated calls may return the same
    // block once its transfer has retired (double buffering is the caller's).
    [[nodiscard]] Result<uint32_t> allocate_host_block(uint64_t bytes);
    [[nodiscard]] luisa::span<std::byte> host_block(uint32_t block) noexcept;
    [[nodiscard]] uint64_t host_block_bytes(uint32_t block) const noexcept;
    [[nodiscard]] uint32_t host_block_count() const noexcept;

    // ---- batching --------------------------------------------------------
    // Start a batch. `unordered` promises pairwise-disjoint destinations (which
    // the device arena guarantees); DX then sorts by source offset and coalesces
    // adjacent reads. `tag` identifies the batch in an asynchronous error.
    void begin_batch(uint64_t tag, bool unordered = true);
    [[nodiscard]] Status add_file(uint64_t source_offset, uint64_t bytes,
                                  compute::ByteBufferView destination);
    [[nodiscard]] Status add_sidecar(uint64_t source_offset, uint64_t bytes,
                                     compute::ByteBufferView destination);
    [[nodiscard]] Status add_host(uint32_t block, uint64_t block_offset, uint64_t bytes,
                                  compute::ByteBufferView destination);
    [[nodiscard]] uint64_t batch_entries() const noexcept;
    // Bytes added to the current batch (flow control: the loader submits before
    // the batch exceeds `ds_inflight_bytes`).
    [[nodiscard]] uint64_t batch_bytes() const noexcept;
    [[nodiscard]] uint64_t inflight_bytes() const noexcept;
    // Submit the current batch (throttled by query_queue_status()).
    [[nodiscard]] Status submit_batch();

    // ---- barrier ---------------------------------------------------------
    // Drain asynchronous errors, synchronize the dstorage stream exactly once,
    // seal nothing (the arena is the caller's). Idempotent.
    [[nodiscard]] Status wait_ready();
    // Drain the queue without latching the "ready" state: used by the loader
    // when it must reuse a host staging block (double buffering, section 3b.7).
    [[nodiscard]] Status synchronize();
    // Non-blocking error drain (used by the tests).
    [[nodiscard]] Status poll_error();

    // ---- reporting -------------------------------------------------------
    [[nodiscard]] const QwenDStorageCaps &caps() const noexcept;
    [[nodiscard]] const QwenUploadPaths &paths() const noexcept;
    [[nodiscard]] const QwenDSUploadOptions &options() const noexcept;
    // Effective direct-path chunk: clamp(ds_chunk_bytes, 1 MiB, caps).
    [[nodiscard]] uint64_t chunk_bytes() const noexcept;
    // The documented <=64 B per-step scalar bounce (counted, never a payload).
    void note_host_bounce(uint64_t bytes) noexcept;
    // ONE Info-level block (stream/source/counters) for --memory-report.
    void log_state(luisa::string_view name) const noexcept;

public:
    // Public so the deleter above can construct/delete it; the factory is the
    // only intended construction path.
    explicit QwenDStoragePipeline(Impl *impl) noexcept;
    ~QwenDStoragePipeline() noexcept;

private:
    // Raw: allocation and destruction both live in qwen/ds_upload.cpp.
    Impl *_impl{nullptr};
};

}// namespace luisa::qwen
