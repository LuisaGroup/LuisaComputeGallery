// Qwen3.5-4B shared engine layer -- device sub-allocation arena.
// See qwen/device_arena.h for the contract.

#include "qwen/device_arena.h"

#include <algorithm>

#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>

namespace luisa::qwen {

namespace {

constexpr uint64_t kQuantumBytes = 256u;
constexpr uint64_t kMinSlabBytes = 64u * 1024u;
constexpr uint64_t kDefaultSlabCap = 1ull << 30u;// 1 GiB

[[nodiscard]] bool is_pow2(uint64_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

[[nodiscard]] uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + (a - 1u)) & ~(a - 1u);
}

[[nodiscard]] uint64_t parse_u64_or_zero(luisa::string_view text) noexcept {
    if (text.empty()) { return 0u; }
    uint64_t value = 0u;
    for (const char c : text) {
        if (c < '0' || c > '9') { return 0u; }
        value = value * 10ull + static_cast<uint64_t>(c - '0');
    }
    return value;
}

}// namespace

namespace {
// Tail bytes that can never be handed out again: the unused remainder of every
// slab (the current one included, since nothing is ever freed).
}// namespace

void QwenDeviceArena::_refresh_slack() noexcept {
    uint64_t slack = 0u;
    for (size_t i = 0; i < _slabs.size(); ++i) {
        slack += static_cast<uint64_t>(_slabs[i].size_bytes()) - _slab_cursor[i];
    }
    _stats.slack_bytes = slack;
}

Status QwenDeviceArena::create(compute::Device &device, uint32_t page_bytes,
                               const QwenDeviceArenaOptions &options,
                               luisa::string_view name) noexcept {
    if (_device != nullptr) {
        return Status::error(StatusCode::invalid_argument,
                             "device arena is already created", luisa::string{name});
    }
    if (!device) {
        return Status::error(StatusCode::invalid_argument,
                             "device arena needs a valid device", luisa::string{name});
    }
    const auto page = is_pow2(page_bytes) ? static_cast<uint64_t>(page_bytes) : kMinSlabBytes;
    uint64_t cap = options.slab_bytes_cap;
    if (cap == 0u) { cap = kDefaultSlabCap; }
    if (options.query_backend_limits) {
        // VK answers max_storage_buffer_range (a descriptor limit); a slab must
        // not exceed it or the buffer cannot be bound. Other backends answer ""
        // and keep the 1 GiB default.
        const auto vk_limit = parse_u64_or_zero(device.query("max_storage_buffer_range"));
        if (vk_limit != 0u) { cap = std::min(cap, vk_limit); }
    }
    cap = std::max(align_up(cap, page), page);
    _device = &device;
    _page_bytes = static_cast<uint32_t>(page);
    _slab_bytes_cap = cap;
    _threshold_bytes = page * std::max<uint32_t>(1u, options.page_align_threshold_pages);
    _name = luisa::string{name};
    _stats = QwenDeviceArenaStats{};
    _stats.page_bytes = _page_bytes;
    _stats.slab_bytes_cap = cap;
    return Status::success();
}

Result<QwenDeviceArena::Allocation> QwenDeviceArena::allocate(uint64_t size,
                                                              uint64_t alignment,
                                                              luisa::string_view tag) {
    using R = Result<Allocation>;
    if (_device == nullptr) {
        return R::failure(StatusCode::invalid_argument, "device arena is not created",
                          luisa::string{tag});
    }
    if (_sealed) {
        return R::failure(StatusCode::invalid_argument,
                          "device arena is sealed; no further allocation", luisa::string{tag});
    }
    if (size == 0u) {
        return R::failure(StatusCode::invalid_argument,
                          "device arena allocation of 0 bytes", luisa::string{tag});
    }
    if (!is_pow2(alignment)) {
        return R::failure(StatusCode::invalid_argument,
                          "device arena alignment is not a power of two", luisa::string{tag});
    }
    // Quantum policy: 256 B for small requests (covers every alignof we use),
    // one page at/above the threshold. A caller asking for a stricter alignment
    // gets it (the KV/import paths need page or larger).
    uint64_t quantum = size >= _threshold_bytes ? _page_bytes : kQuantumBytes;
    quantum = std::max(quantum, alignment);
    if (quantum > _page_bytes && quantum % _page_bytes != 0u) {
        return R::failure(StatusCode::invalid_argument,
                          "device arena alignment above a page must be a page multiple",
                          luisa::string{tag});
    }

    // First fit from the current slab onwards (bump-only: a slab never has a
    // hole, so the layout is a pure function of the request sequence).
    uint32_t slab = _current_slab;
    for (; slab < _slabs.size(); ++slab) {
        const auto capacity = static_cast<uint64_t>(_slabs[slab].size_bytes());
        const auto base = _slab_cursor[slab];
        const auto aligned = align_up(base, quantum);
        if (aligned <= capacity && size <= capacity - aligned) {
            _stats.padding_bytes += aligned - base;
            _slab_cursor[slab] = aligned + size;
            const auto view = _slabs[slab].view().subview(static_cast<size_t>(aligned),
                                                          static_cast<size_t>(size));
            _used_bytes += size;
            _stats.requested_bytes += size;
            _stats.peak_bytes = std::max(_stats.peak_bytes, _used_bytes);
            _stats.allocation_count++;
            _current_slab = slab;
            _refresh_slack();
            _tags.emplace_back(TagEntry{luisa::string{tag}, aligned, size, slab});
            return R::success(Allocation{view, aligned, slab});
        }
    }

    // No slab fits: create one. The cap is per slab, so a single oversized
    // request gets its own (page-multiple) slab instead of failing.
    uint64_t slab_bytes = align_up(std::max(kMinSlabBytes, align_up(size, _page_bytes)), _page_bytes);
    if (slab_bytes > _slab_bytes_cap && size <= _slab_bytes_cap) {
        slab_bytes = _slab_bytes_cap;
    }
    auto buffer = _device->create_byte_buffer(static_cast<size_t>(slab_bytes));
    if (!buffer) {
        return R::failure(StatusCode::out_of_memory,
                          luisa::format("device arena slab allocation of {} B failed", slab_bytes),
                          luisa::string{tag});
    }
    const auto slab_index = static_cast<uint32_t>(_slabs.size());
    const auto aligned = align_up(0u, quantum);
    _stats.padding_bytes += aligned;
    _slabs.emplace_back(std::move(buffer));
    _slab_cursor.emplace_back(aligned + size);
    _stats.slab_count = _slabs.size();
    _stats.resolved_bytes += slab_bytes;
    _stats.page_count += slab_bytes / _page_bytes;
    _used_bytes += size;
    _stats.requested_bytes += size;
    _stats.peak_bytes = std::max(_stats.peak_bytes, _used_bytes);
    _stats.allocation_count++;
    _current_slab = slab_index;
    _refresh_slack();
    const auto view = _slabs.back().view().subview(static_cast<size_t>(aligned),
                                                   static_cast<size_t>(size));
    _tags.emplace_back(TagEntry{luisa::string{tag}, aligned, size, slab_index});
    return R::success(Allocation{view, aligned, slab_index});
}

Result<QwenDeviceArena::Allocation> QwenDeviceArena::allocate_page_aligned(
    uint64_t size, luisa::string_view tag) {
    return allocate(size, _page_bytes, tag);
}

void QwenDeviceArena::log_layout(luisa::string_view name) const noexcept {
    LUISA_INFO("Qwen device arena '{}': {} slab(s), page {} B, cap {} B, "
               "requested {} B, resolved {} B, padding {} B, slack {} B, {} allocation(s)",
               name, _stats.slab_count, _page_bytes, _slab_bytes_cap,
               _stats.requested_bytes, _stats.resolved_bytes,
               _stats.padding_bytes, _stats.slack_bytes, _stats.allocation_count);
    for (const auto &t : _tags) {
        LUISA_INFO("  {:<48} slab {} +{:#x} ({} B)", t.tag, t.slab, t.offset, t.bytes);
    }
}

}// namespace luisa::qwen
