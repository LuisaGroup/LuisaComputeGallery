// Qwen3.5-4B shared engine layer -- host payload arena.
// See qwen/host_arena.h for the contract (R1-R5).

#include "qwen/host_arena.h"

#include <algorithm>
#include <cstring>

namespace luisa::qwen {

QwenHostArena::QwenHostArena(size_t initial_block, uint64_t budget_bytes) noexcept
    : _arena{initial_block == 0u ? luisa::BlobArena::kDefaultBlockSize : initial_block},
      _budget_bytes{budget_bytes} {
    _refresh_stats();
}

std::byte *QwenHostArena::allocate(size_t size, size_t alignment) noexcept {
    if (size == 0u) { return nullptr; }
    if (alignment == 0u || (alignment & (alignment - 1u)) != 0u) { return nullptr; }
    if (_budget_bytes != 0u &&
        (size > _budget_bytes ||
         _live_bytes > _budget_bytes - size)) {
        return nullptr;// R4: fail closed before BlobArena's fatal OOM path
    }
    auto *p = _arena.allocate(size, alignment);
    if (p == nullptr) { return nullptr; }
    _live_bytes += size;
    _stats.allocation_count++;
    _refresh_stats();
    return p;
}

luisa::span<std::byte> QwenHostArena::copy_bytes(luisa::span<const std::byte> bytes,
                                                 size_t alignment) noexcept {
    if (bytes.empty()) { return {}; }
    auto *p = allocate(bytes.size(), alignment);
    if (p == nullptr) { return {}; }
    std::memcpy(p, bytes.data(), bytes.size());
    return luisa::span<std::byte>{p, bytes.size()};
}

void QwenHostArena::reset() noexcept {
    _arena.reset();
    _live_bytes = 0u;
    _refresh_stats();
}

void QwenHostArena::release() noexcept {
    _arena.release();
    _live_bytes = 0u;
    _refresh_stats();
}

void QwenHostArena::_refresh_stats() noexcept {
    _stats.used_bytes = _arena.used_bytes();
    _stats.capacity_bytes = _arena.capacity_bytes();
    _stats.block_count = _arena.block_count();
    _stats.peak_bytes = std::max(_stats.peak_bytes, _stats.used_bytes);
}

void qwen_staging_reserve(QwenStagingBlob &blob, size_t count, size_t sizeof_t) noexcept {
    // `reserve()` grows the owned block without changing the live size, which is
    // exactly the R2-safe pattern: reserve once, then `assign()`/`resize()`
    // inside the roomy allocation.
    const auto bytes = count * sizeof_t;
    if (bytes > blob.capacity()) { blob.reserve(bytes); }
}

}// namespace luisa::qwen
