#pragma once
// Qwen3.5-4B shared engine layer -- host payload memory (device-free).
//
// opt_plan/10-memory-optimization.md section 2: every binary host payload of the
// qwen layer is a `luisa::Blob` fragment instead of a fresh heap block.
//
// Three allocation strategies, chosen by lifetime, never by taste:
//  * `QwenHostArena` (a thin, instrumented `luisa::BlobArena`): many small
//    strings/blobs with a shared lifetime (GGUF metadata, tokenizer tables,
//    test fixtures). One slab chain instead of 10^5 malloc blocks, and `reset()`
//    rewinds the slabs instead of freeing them.
//  * `QwenStagingBlob` (`Blob<Default>` with 64 B alignment): bulk staging and
//    downloaded payloads that grow. The alignment lets a device upload borrow
//    the pointer directly.
//  * `luisa::Blob<BlobAllocatorType::Fixed, N, A>`: compile-time-size scratch
//    (Q8_0 block, GPT-2 byte key). Zero heap traffic in inner loops.
//
// Rules the whole layer obeys (and the unit tests assert):
//  R1 never zero-initialise: `resize()` then fill; `resize(n, 0)` is not a way
//     to allocate a payload.
//  R2 a fragment must not be `resize()`d/reallocated while a recorded
//     `BufferView::copy_from(span)` / `ByteBufferView::copy_from(span)` still
//     borrows its pointer (the pointer is borrowed until the command list
//     commits). Pattern: `reserve()` up front, then `assign()`; ping-pong
//     staging where a chunk loop must reuse one buffer.
//  R3 `QwenHostArena` is NOT thread-safe (same wording as `blob.h`).
//  R4 failure is `nullptr`/empty, mapped by callers to `out_of_memory`. The
//     arena enforces an explicit byte budget for that: `luisa::BlobArena`'s own
//     out-of-memory path is a fatal assertion, so "too big" has to be decided
//     before the request reaches it.
//  R5 the arena must outlive every view into it. Members are declared before
//     the containers that borrow from them (the same ordering trick the engines
//     already use for their shaders).

#include <cstddef>
#include <cstdint>

#include <luisa/core/blob.h>
#include <luisa/core/stl/memory.h>

namespace luisa::qwen {

struct QwenHostArenaStats {
    uint64_t used_bytes{0};
    uint64_t capacity_bytes{0};
    uint64_t block_count{0};
    uint64_t peak_bytes{0};
    uint64_t allocation_count{0};
};

// A bump allocator for host payloads: `luisa::BlobArena` plus accounting and a
// hard byte budget. Reset (not release) between loads keeps the slabs alive.
class QwenHostArena {
public:
    // `initial_block == 0` falls back to `BlobArena::kDefaultBlockSize`;
    // `budget_bytes == 0` means "no explicit budget" (the slab chain is only
    // bounded by the OS).
    explicit QwenHostArena(size_t initial_block = 0u,
                           uint64_t budget_bytes = 0u) noexcept;
    ~QwenHostArena() noexcept = default;
    QwenHostArena(const QwenHostArena &) = delete;
    QwenHostArena &operator=(const QwenHostArena &) = delete;
    QwenHostArena(QwenHostArena &&) noexcept = default;
    QwenHostArena &operator=(QwenHostArena &&) noexcept = default;

    [[nodiscard]] luisa::BlobArena &arena() noexcept { return _arena; }
    [[nodiscard]] const luisa::BlobArena &arena() const noexcept { return _arena; }

    // Aligned fragment, or nullptr when the request is zero, the alignment is
    // not a power of two, or the byte budget would be exceeded.
    [[nodiscard]] std::byte *allocate(size_t size, size_t alignment = 16u) noexcept;

    // Typed fragment sized for `count` objects (`alignment` defaults to the
    // type's alignment). The memory is uninitialised (R1).
    template<typename T>
    [[nodiscard]] luisa::span<T> allocate_span(size_t count, size_t alignment = alignof(T)) noexcept {
        if (count == 0u) { return {}; }
        const auto bytes = count * sizeof(T);
        auto *p = allocate(bytes, alignment < alignof(T) ? alignof(T) : alignment);
        if (p == nullptr) { return {}; }
        return luisa::span<T>{reinterpret_cast<T *>(p), count};
    }

    // Copy `bytes` into the arena (one allocation) and return the copy. An
    // empty input yields an empty span, not a failure.
    [[nodiscard]] luisa::span<std::byte> copy_bytes(
        luisa::span<const std::byte> bytes, size_t alignment = 16u) noexcept;

    // Rewind: subsequent allocations reuse the slabs (R2: only call this when
    // no recorded command still borrows a fragment).
    void reset() noexcept;
    // Return every slab to the allocator.
    void release() noexcept;

    [[nodiscard]] const QwenHostArenaStats &stats() const noexcept { return _stats; }
    [[nodiscard]] uint64_t budget_bytes() const noexcept { return _budget_bytes; }

private:
    void _refresh_stats() noexcept;

    luisa::BlobArena _arena;
    QwenHostArenaStats _stats;
    uint64_t _budget_bytes{0};
    uint64_t _live_bytes{0};// bytes handed out since the last reset
};

// The 64 B-aligned owned payload blob of the layer: bulk staging, downloaded
// logits, the tokenizer.json document. 64 B covers every device upload /
// descriptor alignment the layer uses without over-allocating.
using QwenStagingBlob = luisa::Blob<luisa::BlobAllocatorType::Default, 0u, 64u>;

// Typed view of a blob's live bytes (`size()`, not `capacity()`), for call
// sites that read like a vector.
template<typename T>
[[nodiscard]] luisa::span<T> blob_span(QwenStagingBlob &blob) noexcept {
    const auto bytes = blob.size();
    return luisa::span<T>{reinterpret_cast<T *>(blob.data()),
                          static_cast<size_t>(bytes / sizeof(T))};
}
template<typename T>
[[nodiscard]] luisa::span<const T> blob_span(const QwenStagingBlob &blob) noexcept {
    const auto bytes = blob.size();
    return luisa::span<const T>{reinterpret_cast<const T *>(blob.data()),
                                static_cast<size_t>(bytes / sizeof(T))};
}

// Size a staging blob for `count` objects of T without changing its live size
// (i.e. `reserve()` semantics, R2-safe for a later `assign`).
void qwen_staging_reserve(QwenStagingBlob &blob, size_t count, size_t sizeof_t) noexcept;

}// namespace luisa::qwen
