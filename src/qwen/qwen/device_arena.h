#pragma once
// Qwen3.5-4B shared engine layer -- device sub-allocation arena.
//
// opt_plan/10-memory-optimization.md section 3: the weights (426-676 driver
// resources today), the engine workspaces, the GDN state and the MTP snapshots
// are carved out of a small number of page-multiple slabs instead of one
// resource per tensor/buffer.
//
// Vocabulary (one definition, used by code, tests and docs):
//  * page   : `qwen_device_page_bytes(caps)` -- memory granularity, then sparse
//             tile, then 64 KiB. NOT a hard-coded per-backend constant.
//  * slab   : one `device.create_byte_buffer(n)`, n a whole number of pages and
//             <= `slab_bytes_cap`.
//  * quantum: alignment of a sub-allocation inside a slab: 256 B below the
//             threshold, `page` at or above it.
//  * view   : `ByteBufferView::subview(off, size).as<T>()`, bound to kernels
//             exactly like a `Buffer<T>` (a kernel argument declared `Buffer<T>`
//             accepts a `BufferView<T>`).
//  * slack  : bytes of a slab that can no longer be handed out. Reported, never
//             hidden.
//
// Determinism: the layout is a pure function of the request sequence, so two
// identical runs produce identical offsets (asserted by
// `test_qwen_device_arena`). Callers that want the size-desc/name-asc order of
// the plan submit their requests through `reserve_requests()`/`allocate()` after
// sorting; the arena itself never reorders (a reordering allocator would make
// the weight layout depend on tie-breaking).
//
// Fail-closed: an allocation the arena cannot serve is a recoverable
// `out_of_memory`/`invalid_argument`, never a per-tensor `create_buffer`
// fallback (matches the KV allocator contract).

#include <cstdint>

#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/device.h>

#include "qwen/common.h"

namespace luisa::qwen {

struct QwenDeviceArenaOptions {
    // Per-slab cap in bytes. 0 derives it: min(1 GiB, VK max_storage_buffer_range)
    // on a backend that answers the limit, 1 GiB otherwise. A slab is never
    // larger than this *unless* one single request exceeds it (then the request
    // gets its own slab: the cap is per slab, not a total budget).
    uint64_t slab_bytes_cap{0};
    // Requests at or above `page_align_threshold_pages` pages are page-aligned;
    // smaller ones are packed with `quantum` alignment.
    uint32_t page_align_threshold_pages{8};
    // Clamp the derived cap against the backend's reported limits (VK).
    bool query_backend_limits{true};
};

struct QwenDeviceArenaStats {
    uint64_t slab_count{0};
    uint64_t page_count{0};
    uint64_t requested_bytes{0};
    uint64_t resolved_bytes{0};// capacity actually created
    uint64_t padding_bytes{0}; // alignment waste inside the slabs
    uint64_t slack_bytes{0};   // tail of the slabs that can no longer be used
    uint64_t peak_bytes{0};
    uint64_t allocation_count{0};
    uint32_t page_bytes{0};
    uint64_t slab_bytes_cap{0};
};

class QwenDeviceArena {
public:
    struct Allocation {
        compute::ByteBufferView bytes;
        uint64_t offset{0};// byte offset inside the slab
        uint32_t slab{0};
    };

    QwenDeviceArena() noexcept = default;
    ~QwenDeviceArena() noexcept = default;
    QwenDeviceArena(const QwenDeviceArena &) = delete;
    QwenDeviceArena &operator=(const QwenDeviceArena &) = delete;
    QwenDeviceArena(QwenDeviceArena &&) noexcept = default;
    QwenDeviceArena &operator=(QwenDeviceArena &&) noexcept = default;

    // `page_bytes` comes from qwen_device_page_bytes() at the call site (the
    // arena does not probe the device itself, so a headless test can drive it).
    [[nodiscard]] Status create(compute::Device &device, uint32_t page_bytes,
                                const QwenDeviceArenaOptions &options,
                                luisa::string_view name) noexcept;

    // Aligned sub-allocation. `alignment` is rounded up to the arena policy
    // (min 256 B); a size of 0 is `invalid_argument`.
    [[nodiscard]] Result<Allocation> allocate(uint64_t size, uint64_t alignment,
                                              luisa::string_view tag);
    // Page-aligned (the weight/workspace default for large buffers).
    [[nodiscard]] Result<Allocation> allocate_page_aligned(uint64_t size,
                                                           luisa::string_view tag);

    // No further allocations; every view handed out is final.
    void seal() noexcept { _sealed = true; }
    [[nodiscard]] bool sealed() const noexcept { return _sealed; }
    [[nodiscard]] bool valid() const noexcept { return _device != nullptr; }

    [[nodiscard]] const QwenDeviceArenaStats &stats() const noexcept { return _stats; }
    // name -> (slab, offset, bytes). Implements the debugging replacement for
    // the per-resource driver names design B cannot keep.
    struct TagEntry {
        luisa::string tag;// owned: a caller's name is usually a temporary
        uint64_t offset{0};
        uint64_t bytes{0};
        uint32_t slab{0};
    };
    [[nodiscard]] luisa::span<const TagEntry> tags() const noexcept { return _tags; }
    // ONE Info-level block listing name -> slab/offset/bytes (opt_plan/10 R2).
    void log_layout(luisa::string_view name) const noexcept;

private:
    void _refresh_slack() noexcept;

    compute::Device *_device{nullptr};
    luisa::vector<compute::ByteBuffer> _slabs;
    luisa::vector<uint64_t> _slab_cursor;// next free byte per slab
    luisa::vector<TagEntry> _tags;
    QwenDeviceArenaStats _stats;
    uint64_t _slab_bytes_cap{0};
    uint64_t _threshold_bytes{0};
    uint32_t _page_bytes{0};
    uint64_t _used_bytes{0};
    uint32_t _current_slab{0};
    bool _sealed{false};
    luisa::string _name;
};

}// namespace luisa::qwen
