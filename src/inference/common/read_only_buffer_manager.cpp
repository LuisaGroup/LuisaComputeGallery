// Qwen read-only weight offloading -- sparse virtual-buffer manager.
// See read_only_buffer_manager.h for the contract; this file implements the
// pure host planner/eviction scorer and the device-side residency/lifetime
// choreography (the same sparse backend discipline as kv_cache_allocator.cpp).

#include "inference/common/read_only_buffer_manager.h"
#include "inference/common/dstorage_transfer.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <marl/scheduler.h>
#include <luisa/core/fiber.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/sparse_command_list.h>

namespace luisa::inference
{

using compute::CommandList;
using compute::SparseBufferHeap;
using compute::SparseCommandList;

namespace
{

// Page floor and the commonly reported VkPhysicalDeviceLimits::
// maxMemoryAllocationCount (see kv_cache_allocator.cpp for the full note).
constexpr uint64_t kMinPageBytes = 2ull * 1024ull * 1024ull;
constexpr uint64_t kCommonVkAllocationLimit = 4096ull;
// Upload slicing: one copy_from never covers more than 16 MiB of host data.
constexpr uint64_t kMaxUploadChunkBytes = 16ull * 1024ull * 1024ull;
// Quantization scale for normalized keep_score in [0, 1] (strict weak ordering
// with ~1e-12 tie resolution, avoiding non-transitive floating-point comparators).
constexpr double kKeepScoreQuantScale = 1e12;

[[nodiscard]] constexpr uint64_t ceil_div_u64(uint64_t a, uint64_t b) noexcept
{
    return a / b + (a % b != 0u ? 1u : 0u);
}

[[nodiscard]] constexpr bool is_power_of_two_u32(uint32_t v) noexcept
{
    return v != 0u && (v & (v - 1u)) == 0u;
}

[[nodiscard]] bool finite_non_negative(float v) noexcept
{
    return std::isfinite(v) && v >= 0.0f;
}

[[nodiscard]] constexpr bool is_valid_buffer_type(ReadOnlyBufferType type) noexcept
{
    return type == ReadOnlyBufferType::Offload || type == ReadOnlyBufferType::Persistent;
}

}// namespace

// ---------------------------------------------------------------------------
// Pure host planner.
// ---------------------------------------------------------------------------
Result<ReadOnlyBufferSchedulePlan> plan_read_only_buffers(
    luisa::span<const ReadOnlyBufferPlanInput> inputs, uint32_t tile_size_bytes,
    const ReadOnlyBufferScheduleConfig& config
) noexcept
{
    // ---- config validation -------------------------------------------------
    if (config.max_reserved_bytes == 0u) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::invalid_argument, "the physical residency budget must be nonzero", "max_reserved_bytes")
        );
    }
    if (config.max_arena_bytes == 0u) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::invalid_argument, "the arena byte budget must be nonzero", "max_arena_bytes")
        );
    }
    if (!finite_non_negative(config.lru_weight) ||
        !finite_non_negative(config.importance_weight) ||
        config.lru_weight + config.importance_weight <= 0.0f) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::invalid_argument, "eviction weights must be finite, non-negative and not both zero", "lru_weight/importance_weight")
        );
    }
    if (!finite_non_negative(config.frequency_boost)) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::invalid_argument, "frequency_boost must be finite and non-negative", "frequency_boost")
        );
    }
    if (!std::isfinite(config.preallocate_budget_ratio) ||
        config.preallocate_budget_ratio < 0.0f || config.preallocate_budget_ratio > 1.0f) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::invalid_argument, "preallocate_budget_ratio must be finite and inside [0, 1]", "preallocate_budget_ratio")
        );
    }
    if (config.planner_policy != ReadOnlyBufferPlannerPolicy::global_value_density &&
        config.planner_policy != ReadOnlyBufferPlannerPolicy::balanced_groups) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::invalid_argument, "unknown planner policy", "planner_policy")
        );
    }
    if (!std::isfinite(config.dynamic_reserve_ratio) ||
        config.dynamic_reserve_ratio < 0.0f || config.dynamic_reserve_ratio > 1.0f) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::invalid_argument, "dynamic_reserve_ratio must be finite and inside [0, 1]", "dynamic_reserve_ratio")
        );
    }

    // Validate buffer types and determine whether any sparse Offload buffers
    // are present. A persistent-only plan does not require sparse tile geometry
    // (tile_size_bytes == 0 is allowed), whereas any Offload buffer (or an
    // empty probe plan) requires a valid nonzero tile size.
    bool has_offload = false;
    for (const auto& in : inputs)
    {
        if (!is_valid_buffer_type(in.type)) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::invalid_argument, "unknown read-only buffer type", "type")
            );
        }
        if (in.type == ReadOnlyBufferType::Offload) { has_offload = true; }
    }
    const bool need_sparse = has_offload || inputs.empty();

    // ---- sparse page geometry (when Offload buffers exist or tile given) ---
    uint64_t page_bytes = 0u;
    uint64_t tiles_per_page = 0u;
    if (need_sparse || tile_size_bytes != 0u)
    {
        if (tile_size_bytes == 0u || tile_size_bytes % 4u != 0u) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::invalid_argument, "sparse tile size must be a nonzero whole number of words", "tile_size_bytes")
            );
        }
        if (config.page_bytes_hint != 0u && config.page_bytes_hint % tile_size_bytes != 0u) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(
                    StatusCode::invalid_argument,
                    "page_bytes_hint must be an exact multiple of the backend sparse tile size",
                    "page_bytes_hint"
                )
            );
        }
        const uint64_t tile = tile_size_bytes;
        if (config.page_bytes_hint == 0u)
        {
            page_bytes = std::max(kMinPageBytes, tile);
            page_bytes = ceil_div_u64(page_bytes, tile) * tile;
        }
        else
        {
            page_bytes = config.page_bytes_hint;
        }
        if (page_bytes > 0xFFFFFFFFull) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::invalid_argument, "the page size is not representable", "page_bytes_hint")
            );
        }
        tiles_per_page = page_bytes / tile;
    }
    else if (config.page_bytes_hint != 0u && config.page_bytes_hint % 4u != 0u) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::invalid_argument, "page_bytes_hint must be a whole number of words", "page_bytes_hint")
        );
    }

    // ---- per-input validation ----------------------------------------------
    luisa::vector<uint64_t> aligned_sizes(inputs.size(), 0u);
    luisa::vector<uint64_t> effective_alignments(inputs.size(), 0u);
    for (uint32_t i = 0u; i < inputs.size(); ++i)
    {
        const auto &in = inputs[i];
        if (in.byte_size == 0u) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::invalid_argument, "buffer byte size must be nonzero", "byte_size")
            );
        }
        if (!finite_non_negative(in.importance)) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::invalid_argument, "buffer importance must be finite and non-negative", "importance")
            );
        }
        if (in.alignment != 0u && !is_power_of_two_u32(in.alignment)) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::invalid_argument, "buffer alignment must be zero or a power of two", "alignment")
            );
        }
        const uint64_t eff_align =
            std::max<uint64_t>(in.alignment == 0u ? 256u : in.alignment, 4u);
        if (in.type == ReadOnlyBufferType::Offload)
        {
            if (in.alignment != 0u && in.alignment > page_bytes) [[unlikely]]
            {
                return Result<ReadOnlyBufferSchedulePlan>::failure(
                    Status::error(
                        StatusCode::invalid_argument,
                        "buffer alignment must be zero or a power of two no larger than one page",
                        "alignment"
                    )
                );
            }
            // A unit base is always a whole number of pages into the arena, so a
            // page size that is not a multiple of the alignment would misalign
            // every unit past the first page. Fail closed instead of placing a
            // buffer at an address that violates its own contract.
            if (page_bytes % eff_align != 0u) [[unlikely]]
            {
                return Result<ReadOnlyBufferSchedulePlan>::failure(
                    Status::error(
                        StatusCode::invalid_argument,
                        "the page geometry cannot honor the requested buffer alignment",
                        "alignment"
                    )
                );
            }
        }
        uint64_t aligned = 0u;
        if (!checked_align_up(in.byte_size, 4u, aligned)) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::out_of_memory, "buffer byte size is not representable", "byte_size")
            );
        }
        aligned_sizes[i] = aligned;
        effective_alignments[i] = eff_align;
    }

    // ---- dense packing for Persistent buffers ------------------------------
    luisa::vector<PlannedPersistentArena> persistent_arenas;
    luisa::vector<PlannedBufferPlacement> placements(inputs.size());
    uint32_t persistent_buffer_count = 0u;
    uint64_t total_persistent_bytes = 0u;
    uint64_t current_persistent_bytes = 0u;
    const auto flush_persistent_arena = [&]() noexcept -> Status {
        if (current_persistent_bytes == 0u) { return Status::success(); }
        uint64_t next_total = 0u;
        if (!checked_add(total_persistent_bytes, current_persistent_bytes, next_total)) [[unlikely]]
        {
            return Status::error(StatusCode::out_of_memory, "total persistent byte count overflows", "persistent");
        }
        PlannedPersistentArena arena;
        arena.arena_index = static_cast<uint32_t>(persistent_arenas.size());
        arena.total_bytes = current_persistent_bytes;
        persistent_arenas.push_back(arena);
        total_persistent_bytes = next_total;
        current_persistent_bytes = 0u;
        return Status::success();
    };
    for (uint32_t i = 0u; i < inputs.size(); ++i)
    {
        if (inputs[i].type != ReadOnlyBufferType::Persistent) { continue; }
        const uint64_t need = aligned_sizes[i];
        const uint64_t align = effective_alignments[i];
        uint64_t offset = 0u;
        if (current_persistent_bytes > 0u)
        {
            uint64_t end = 0u;
            const bool fits = checked_align_up(current_persistent_bytes, align, offset) &&
                              checked_add(offset, need, end) && end <= config.max_arena_bytes;
            if (!fits)
            {
                if (auto s = flush_persistent_arena(); !s.ok()) [[unlikely]]
                {
                    return Result<ReadOnlyBufferSchedulePlan>::failure(s);
                }
                offset = 0u;
            }
        }
        uint64_t next_used = 0u;
        if (!checked_add(offset, need, next_used)) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::out_of_memory, "persistent buffer offset overflows", "byte_size")
            );
        }
        auto &p = placements[i];
        p.buffer_index = i;
        p.type = ReadOnlyBufferType::Persistent;
        p.unit_index = kInvalidUnitIndex;
        p.arena_index = static_cast<uint32_t>(persistent_arenas.size());
        p.first_page = 0u;
        p.page_count = 0u;
        p.byte_offset_in_arena = offset;
        p.byte_size = inputs[i].byte_size;
        p.padded_word_count = need / 4u;
        p.preallocated = true;
        current_persistent_bytes = next_used;
        ++persistent_buffer_count;
        if (need > config.max_arena_bytes)
        {
            if (auto s = flush_persistent_arena(); !s.ok()) [[unlikely]]
            {
                return Result<ReadOnlyBufferSchedulePlan>::failure(s);
            }
        }
    }
    if (auto s = flush_persistent_arena(); !s.ok()) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(s);
    }
    if (total_persistent_bytes > config.max_reserved_bytes) [[unlikely]]
    {
        return Result<ReadOnlyBufferSchedulePlan>::failure(
            Status::error(StatusCode::out_of_memory, "persistent buffers alone exceed the residency budget", "persistent")
        );
    }

    // ---- sparse Offload budget & planning ----------------------------------
    uint32_t max_physical_pages = 0u;
    uint32_t preallocated_pages = 0u;
    uint32_t preallocated_offload_buffers = 0u;
    uint64_t total_virtual_pages = 0u;
    uint64_t total_virtual_bytes = 0u;
    luisa::vector<PlannedArena> arenas;
    luisa::vector<PlannedAllocationUnit> units;

    if (need_sparse)
    {
        const uint64_t offload_budget_bytes = config.max_reserved_bytes - total_persistent_bytes;
        const uint64_t max_physical_pages64 = offload_budget_bytes / page_bytes;
        if (max_physical_pages64 == 0u) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::out_of_memory, "the residency budget buys zero offload pages", "max_reserved_bytes")
            );
        }
        if (max_physical_pages64 > 0xFFFFFFFFull) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::out_of_memory, "the physical page budget is out of range", "max_reserved_bytes")
            );
        }
        max_physical_pages = static_cast<uint32_t>(max_physical_pages64);
    }

    if (has_offload)
    {
        // ---- partition Offload buffers into allocation units ---------------
        // A unit under construction; `offsets` records each member's byte offset
        // inside the unit (0 for an exclusive unit) for the placement pass.
        struct UnitBuilder {
            bool pinned{false};
            uint32_t page_count{0u};
            uint32_t group_id{0u};
            luisa::vector<uint32_t> members{};
            luisa::vector<uint64_t> offsets{};
        };
        luisa::vector<UnitBuilder> builders;
        // Exclusive-page Offload buffers first, in input order.
        for (uint32_t i = 0u; i < inputs.size(); ++i)
        {
            const auto &in = inputs[i];
            if (in.type != ReadOnlyBufferType::Offload) { continue; }
            if (aligned_sizes[i] < page_bytes && config.pack_small_buffers) { continue; }
            const uint64_t pages = ceil_div_u64(aligned_sizes[i], page_bytes);
            if (pages > max_physical_pages) [[unlikely]]
            {
                return Result<ReadOnlyBufferSchedulePlan>::failure(
                    Status::error(StatusCode::out_of_memory, "one buffer needs more pages than the whole residency budget", "byte_size")
                );
            }
            UnitBuilder b;
            b.pinned = in.pinned;
            b.page_count = static_cast<uint32_t>(pages);
            b.group_id = in.group_id;
            b.members.push_back(i);
            b.offsets.push_back(0u);
            builders.push_back(std::move(b));
        }
        // Sub-page packable Offload buffers: group by (pinned, group_id), sort
        // inside the group by (importance desc, byte_size desc, buffer_index asc)
        // and pack with Best-Fit Decreasing into 1-page bins.
        if (config.pack_small_buffers)
        {
            luisa::vector<uint32_t> packable;
            for (uint32_t i = 0u; i < inputs.size(); ++i)
            {
                if (inputs[i].type == ReadOnlyBufferType::Offload &&
                    aligned_sizes[i] < page_bytes)
                {
                    packable.push_back(i);
                }
            }
            std::sort(packable.begin(), packable.end(), [&](uint32_t a, uint32_t b) noexcept {
                const auto &ia = inputs[a];
                const auto &ib = inputs[b];
                // Pinned groups first (they are resident by contract), then group id.
                if (ia.pinned != ib.pinned) { return ia.pinned; }
                if (ia.group_id != ib.group_id) { return ia.group_id < ib.group_id; }
                if (ia.importance != ib.importance) { return ia.importance > ib.importance; }
                if (ia.byte_size != ib.byte_size) { return ia.byte_size > ib.byte_size; }
                return a < b;
            });
            size_t pos = 0u;
            while (pos < packable.size())
            {
                size_t end = pos + 1u;
                while (end < packable.size() &&
                       inputs[packable[end]].pinned == inputs[packable[pos]].pinned &&
                       inputs[packable[end]].group_id == inputs[packable[pos]].group_id)
                {
                    ++end;
                }
                // One group: Best-Fit Decreasing into 1-page bins.
                struct Bin {
                    uint64_t used{0u};
                    luisa::vector<uint32_t> members{};
                    luisa::vector<uint64_t> offsets{};
                };
                luisa::vector<Bin> bins;
                for (size_t k = pos; k < end; ++k)
                {
                    const uint32_t i = packable[k];
                    const uint64_t need = aligned_sizes[i];
                    const uint64_t align = effective_alignments[i];
                    size_t best = bins.size();
                    uint64_t best_offset = 0u;
                    uint64_t best_leftover = UINT64_MAX;
                    for (size_t bi = 0u; bi < bins.size(); ++bi)
                    {
                        uint64_t offset = 0u;
                        if (!checked_align_up(bins[bi].used, align, offset)) { continue; }
                        if (offset + need > page_bytes) { continue; }
                        const uint64_t leftover = page_bytes - offset - need;
                        if (leftover < best_leftover)
                        {
                            best_leftover = leftover;
                            best = bi;
                            best_offset = offset;
                        }
                    }
                    if (best == bins.size())
                    {
                        Bin bin;
                        // align_up(0, align) == 0: the first tenant starts at the base.
                        bin.used = need;
                        bin.members.push_back(i);
                        bin.offsets.push_back(0u);
                        bins.push_back(std::move(bin));
                    }
                    else
                    {
                        bins[best].used = best_offset + need;
                        bins[best].members.push_back(i);
                        bins[best].offsets.push_back(best_offset);
                    }
                }
                for (auto& bin : bins)
                {
                    UnitBuilder b;
                    b.pinned = inputs[bin.members.front()].pinned;
                    b.page_count = 1u;
                    b.group_id = inputs[bin.members.front()].group_id;
                    b.members = std::move(bin.members);
                    b.offsets = std::move(bin.offsets);
                    builders.push_back(std::move(b));
                }
                pos = end;
            }
        }

        // ---- pinned budget -------------------------------------------------
        uint64_t pinned_pages = 0u;
        for (const auto& b : builders)
        {
            if (b.pinned) { pinned_pages += b.page_count; }
        }
        if (pinned_pages > max_physical_pages) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::out_of_memory, "pinned buffers alone exceed the residency budget", "pinned")
            );
        }

        // ---- shard units into arenas ---------------------------------------
        const uint64_t max_arena_pages =
            std::max<uint64_t>(1u, config.max_arena_bytes / page_bytes);
        luisa::vector<luisa::vector<uint64_t>> unit_offsets;// per unit: member offsets
        units.reserve(builders.size());
        unit_offsets.reserve(builders.size());
        uint64_t current_pages = 0u;
        const auto flush_arena = [&]() noexcept -> Status {
            if (current_pages == 0u) { return Status::success(); }
            const uint64_t total_tiles = current_pages * tiles_per_page;
            if (current_pages > 0xFFFFFFFFull || total_tiles > 0xFFFFFFFFull) [[unlikely]]
            {
                return Status::error(StatusCode::out_of_memory, "one arena's tile count exceeds the uint32 sparse envelope", "max_arena_bytes");
            }
            PlannedArena arena;
            arena.arena_index = static_cast<uint32_t>(arenas.size());
            arena.total_pages = static_cast<uint32_t>(current_pages);
            arena.total_tiles = static_cast<uint32_t>(total_tiles);
            if (!checked_mul(current_pages, page_bytes, arena.total_bytes)) [[unlikely]]
            {
                return Status::error(StatusCode::out_of_memory, "arena byte count overflows", "max_arena_bytes");
            }
            arenas.push_back(arena);
            current_pages = 0u;
            return Status::success();
        };
        for (uint32_t ui = 0u; ui < builders.size(); ++ui)
        {
            auto &b = builders[ui];
            PlannedAllocationUnit unit;
            unit.unit_index = ui;
            unit.pinned = b.pinned;
            unit.group_id = b.group_id;
            unit.page_count = b.page_count;
            unit.buffer_indices = std::move(b.members);
            if (b.page_count > max_arena_pages)
            {
                // A single unit larger than the arena budget gets its own arena.
                if (auto s = flush_arena(); !s.ok()) [[unlikely]]
                {
                    return Result<ReadOnlyBufferSchedulePlan>::failure(s);
                }
                unit.arena_index = static_cast<uint32_t>(arenas.size());
                unit.first_page = 0u;
                current_pages = b.page_count;
                if (auto s = flush_arena(); !s.ok()) [[unlikely]]
                {
                    return Result<ReadOnlyBufferSchedulePlan>::failure(s);
                }
            }
            else
            {
                if (current_pages + b.page_count > max_arena_pages && current_pages != 0u)
                {
                    if (auto s = flush_arena(); !s.ok()) [[unlikely]]
                    {
                        return Result<ReadOnlyBufferSchedulePlan>::failure(s);
                    }
                }
                unit.arena_index = static_cast<uint32_t>(arenas.size());
                unit.first_page = static_cast<uint32_t>(current_pages);
                current_pages += b.page_count;
            }
            units.push_back(std::move(unit));
            unit_offsets.push_back(std::move(b.offsets));
        }
        if (auto s = flush_arena(); !s.ok()) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(s);
        }

        for (const auto& arena : arenas)
        {
            total_virtual_pages += arena.total_pages;
            total_virtual_bytes += arena.total_bytes;
        }
        if (total_virtual_pages > 0xFFFFFFFFull) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::out_of_memory, "total virtual page count is out of range", "total_virtual_pages")
            );
        }

        // ---- heuristic pre-allocation ------
        // Value-density order is the tie/priority order of both policies: the
        // historical global_value_density greedy knapsack and the PR-9A
        // balanced_groups policy (pinned first, then fair round-robin
        // water-fill across group_id values, then remaining pages by density).
        luisa::vector<double> buffer_values(inputs.size(), 0.0);
        for (uint32_t i = 0u; i < inputs.size(); ++i)
        {
            if (inputs[i].type != ReadOnlyBufferType::Offload) { continue; }
            buffer_values[i] = static_cast<double>(inputs[i].importance) *
                               (1.0 + std::log2(1.0 + static_cast<double>(inputs[i].expected_access_frequency)));
        }
        uint64_t pinned_page_total = 0u;
        for (auto& unit : units)
        {
            double value = 0.0;
            for (const auto bi : unit.buffer_indices)
            {
                value += buffer_values[bi];
            }
            unit.schedule_value = value;
            if (unit.pinned)
            {
                unit.preallocated = true;
                pinned_page_total += unit.page_count;
            }
        }
        // PR-9A: pinned + dynamic-wave feasibility is checked BEFORE any
        // device work. The dynamic reserve leaves pages (of the non-pinned
        // budget) outside static preallocation; min_dynamic_pages enforces at
        // least one maximum runtime wave. A plan that cannot keep the reserve
        // inside max_physical_pages fails closed with out_of_memory.
        if (pinned_page_total > max_physical_pages) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::out_of_memory, "pinned buffers alone exceed the residency budget", "pinned")
            );
        }
        const uint64_t non_pinned_total = max_physical_pages - pinned_page_total;
        if (static_cast<uint64_t>(config.min_dynamic_pages) > non_pinned_total) [[unlikely]]
        {
            return Result<ReadOnlyBufferSchedulePlan>::failure(
                Status::error(StatusCode::out_of_memory,
                              "pinned buffers plus the required runtime wave exceed the residency budget",
                              "min_dynamic_pages")
            );
        }
        // Historical budget formula (kept bit-identical to the old planner for
        // the default policy so existing tests/policies are unchanged):
        // floor(max_physical_pages * preallocate_budget_ratio), clamped to at
        // least pinned_page_total.
        const uint64_t legacy_budget = std::max<uint64_t>(
            std::min<uint64_t>(
                max_physical_pages,
                static_cast<uint64_t>(std::floor(
                    static_cast<double>(max_physical_pages) *
                    static_cast<double>(config.preallocate_budget_ratio)
                ))
            ),
            pinned_page_total
        );
        uint64_t remaining = legacy_budget - pinned_page_total;
        // With dynamic admission enabled, apply both ratios to the NON-PINNED
        // budget exactly once. The fractional reserve is part of the static
        // preallocation formula, while min_dynamic_pages is an independent
        // lower bound for one runtime wave. Keeping the legacy branch separate
        // preserves the historical planner byte-for-byte when both knobs are 0.
        if (config.dynamic_reserve_ratio > 0.0f || config.min_dynamic_pages > 0u)
        {
            const double dynamic_fraction =
                1.0 - static_cast<double>(config.dynamic_reserve_ratio);
            const uint64_t ratio_budget = static_cast<uint64_t>(std::floor(
                static_cast<double>(non_pinned_total) *
                static_cast<double>(config.preallocate_budget_ratio) *
                dynamic_fraction));
            const uint64_t max_unpinned_prealloc =
                non_pinned_total - static_cast<uint64_t>(config.min_dynamic_pages);
            remaining = std::min(ratio_budget, max_unpinned_prealloc);
        }
        luisa::vector<uint32_t> order;
        for (const auto& unit : units)
        {
            if (!unit.pinned) { order.push_back(unit.unit_index); }
        }
        const auto density_greater = [&](uint32_t a, uint32_t b) noexcept {
            const auto &ua = units[a];
            const auto &ub = units[b];
            const double da = ua.schedule_value / static_cast<double>(ua.page_count);
            const double db = ub.schedule_value / static_cast<double>(ub.page_count);
            if (da != db) { return da > db; }
            if (ua.schedule_value != ub.schedule_value) { return ua.schedule_value > ub.schedule_value; }
            if (ua.page_count != ub.page_count) { return ua.page_count < ub.page_count; }
            return a < b;
        };
        std::sort(order.begin(), order.end(), density_greater);
        if (config.planner_policy == ReadOnlyBufferPlannerPolicy::balanced_groups)
        {
            // Distinct groups in ascending group_id order; each group's units
            // stay in value-density order (the global `order` filtered per group).
            luisa::vector<uint32_t> groups;
            groups.reserve(units.size());
            for (const auto ui : order)
            {
                const uint32_t gid = units[ui].group_id;
                if (std::find(groups.begin(), groups.end(), gid) == groups.end())
                {
                    groups.push_back(gid);
                }
            }
            std::sort(groups.begin(), groups.end());
            std::vector<uint64_t> group_preallocated_pages(groups.size(), 0u);
            std::vector<uint8_t> group_exhausted(groups.size(), 0u);
            // Round-robin water-fill: each step gives one unit to the group with
            // the fewest preallocated pages so far (ties: ascending group_id),
            // taking that group's highest-density unit that still fits the
            // remaining budget. A group whose remaining units all exceed the
            // remaining budget is marked exhausted and skipped. Total steps are
            // bounded by selected units + groups.
            while (remaining > 0u)
            {
                size_t best_group = groups.size();
                uint64_t best_pages = UINT64_MAX;
                for (size_t gi = 0u; gi < groups.size(); ++gi)
                {
                    if (group_exhausted[gi] != 0u) { continue; }
                    if (group_preallocated_pages[gi] < best_pages)
                    {
                        best_pages = group_preallocated_pages[gi];
                        best_group = gi;
                    }
                }
                if (best_group == groups.size()) { break; }
                bool picked = false;
                for (const auto ui : order)
                {
                    auto &unit = units[ui];
                    if (unit.group_id != groups[best_group] || unit.preallocated) { continue; }
                    if (unit.page_count <= remaining)
                    {
                        unit.preallocated = true;
                        remaining -= unit.page_count;
                        group_preallocated_pages[best_group] += unit.page_count;
                        picked = true;
                        break;
                    }
                }
                if (!picked) { group_exhausted[best_group] = 1u; }
            }
            // Remaining pages: global value-density order over still-unselected units.
            for (const auto ui : order)
            {
                auto &unit = units[ui];
                if (unit.preallocated) { continue; }
                if (unit.page_count <= remaining)
                {
                    unit.preallocated = true;
                    remaining -= unit.page_count;
                }
            }
        }
        else
        {
            for (const auto ui : order)
            {
                auto &unit = units[ui];
                if (unit.page_count <= remaining)
                {
                    unit.preallocated = true;
                    remaining -= unit.page_count;
                }
            }
        }
        for (const auto& unit : units)
        {
            if (!unit.preallocated) { continue; }
            preallocated_pages += unit.page_count;
            preallocated_offload_buffers += static_cast<uint32_t>(unit.buffer_indices.size());
        }

        // ---- Offload placements --------------------------------------------
        for (const auto& unit : units)
        {
            const auto &offsets = unit_offsets[unit.unit_index];
            for (size_t k = 0u; k < unit.buffer_indices.size(); ++k)
            {
                const uint32_t bi = unit.buffer_indices[k];
                auto &p = placements[bi];
                p.buffer_index = bi;
                p.type = ReadOnlyBufferType::Offload;
                p.unit_index = unit.unit_index;
                p.arena_index = unit.arena_index;
                p.first_page = unit.first_page;
                p.page_count = unit.page_count;
                p.byte_offset_in_arena =
                    static_cast<uint64_t>(unit.first_page) * page_bytes + offsets[k];
                p.byte_size = inputs[bi].byte_size;
                p.padded_word_count = aligned_sizes[bi] / 4u;
                p.preallocated = unit.preallocated;
            }
        }
    }

    ReadOnlyBufferSchedulePlan plan;
    plan.tile_size_bytes = tile_size_bytes;
    plan.page_size_bytes = static_cast<uint32_t>(page_bytes);
    plan.tiles_per_page = static_cast<uint32_t>(tiles_per_page);
    plan.max_physical_pages = max_physical_pages;
    plan.preallocated_pages = preallocated_pages;
    plan.preallocated_buffers = persistent_buffer_count + preallocated_offload_buffers;
    plan.persistent_buffer_count = persistent_buffer_count;
    plan.persistent_bytes = total_persistent_bytes;
    plan.total_virtual_bytes = total_virtual_bytes;
    plan.total_virtual_pages = static_cast<uint32_t>(total_virtual_pages);
    plan.persistent_arenas = std::move(persistent_arenas);
    plan.arenas = std::move(arenas);
    plan.units = std::move(units);
    plan.placements = std::move(placements);
    return Result<ReadOnlyBufferSchedulePlan>::success(std::move(plan));
}

// ---------------------------------------------------------------------------
// Eviction scoring.
// ---------------------------------------------------------------------------
Result<luisa::vector<uint32_t>> select_eviction_victims(
    luisa::span<const EvictionCandidate> candidates, uint32_t pages_needed,
    float lru_weight, float importance_weight
) noexcept
{
    if (pages_needed == 0u)
    {
        return Result<luisa::vector<uint32_t>>::success({});
    }
    if (!finite_non_negative(lru_weight) || !finite_non_negative(importance_weight) ||
        lru_weight + importance_weight <= 0.0f) [[unlikely]]
    {
        return Result<luisa::vector<uint32_t>>::failure(
            Status::error(StatusCode::invalid_argument, "eviction weights must be finite, non-negative and not both zero", "lru_weight/importance_weight")
        );
    }
    if (candidates.empty()) [[unlikely]]
    {
        return Result<luisa::vector<uint32_t>>::failure(
            Status::error(StatusCode::out_of_memory, "no eviction candidates are available", "candidates")
        );
    }
    uint64_t t_min = candidates.front().last_access_tick;
    uint64_t t_max = t_min;
    double imp_max = 0.0;
    for (const auto& c : candidates)
    {
        if (!std::isfinite(c.effective_importance) || c.effective_importance < 0.0) [[unlikely]]
        {
            return Result<luisa::vector<uint32_t>>::failure(
                Status::error(StatusCode::invalid_argument, "candidate effective_importance must be finite and non-negative", "candidates")
            );
        }
        t_min = std::min(t_min, c.last_access_tick);
        t_max = std::max(t_max, c.last_access_tick);
        imp_max = std::max(imp_max, c.effective_importance);
    }
    const double weight_sum =
        static_cast<double>(lru_weight) + static_cast<double>(importance_weight);
    const double norm_lru_weight = static_cast<double>(lru_weight) / weight_sum;
    const double norm_imp_weight = static_cast<double>(importance_weight) / weight_sum;
    struct Scored {
        uint32_t unit_index;
        uint32_t page_count;
        uint64_t last_access_tick;
        double effective_importance;
        int64_t quantized_score;
    };
    luisa::vector<Scored> scored;
    scored.reserve(candidates.size());
    for (const auto& c : candidates)
    {
        const double recency =
            (t_max > t_min) ? static_cast<double>(c.last_access_tick - t_min) /
                                  static_cast<double>(t_max - t_min) :
                              1.0;
        const double importance =
            (imp_max > 0.0) ? (c.effective_importance / imp_max) : 0.0;
        const double keep_score =
            norm_lru_weight * recency + norm_imp_weight * importance;
        const auto quantized = static_cast<int64_t>(std::llround(keep_score * kKeepScoreQuantScale));
        scored.push_back(Scored{ c.unit_index, c.page_count, c.last_access_tick, c.effective_importance, quantized });
    }
    // Strict weak ordering on quantized normalized keep_score in [0, 1e12];
    // ties break deterministically by (older tick, lower importance, lower unit index).
    std::sort(scored.begin(), scored.end(), [](const Scored &a, const Scored &b) noexcept {
        if (a.quantized_score != b.quantized_score)
        {
            return a.quantized_score < b.quantized_score;
        }
        if (a.last_access_tick != b.last_access_tick)
        {
            return a.last_access_tick < b.last_access_tick;
        }
        if (a.effective_importance != b.effective_importance)
        {
            return a.effective_importance < b.effective_importance;
        }
        return a.unit_index < b.unit_index;
    });
    luisa::vector<uint32_t> victims;
    uint64_t freed = 0u;
    for (const auto& s : scored)
    {
        victims.push_back(s.unit_index);
        freed += s.page_count;
        if (freed >= pages_needed) { break; }
    }
    if (freed < pages_needed) [[unlikely]]
    {
        return Result<luisa::vector<uint32_t>>::failure(
            Status::error(StatusCode::out_of_memory, "the eviction candidates cannot free the requested pages", "pages_needed")
        );
    }
    return Result<luisa::vector<uint32_t>>::success(std::move(victims));
}

// ---------------------------------------------------------------------------
// ReadOnlyBufferManager.
// ---------------------------------------------------------------------------
ReadOnlyBufferManager::~ReadOnlyBufferManager() noexcept { reset(); }

Status ReadOnlyBufferManager::schedule(compute::Device& device, compute::Stream& stream, luisa::vector<ReadOnlyBufferRequest>&& requests, const ReadOnlyBufferScheduleConfig& config) noexcept
{
    if (!device || !stream) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "scheduling requires a valid device and stream");
    }
    if (requests.empty()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "scheduling requires at least one buffer request", "requests");
    }
    // Unique non-empty names, valid types and non-empty payloads, checked
    // BEFORE anything is planned or torn down.
    bool has_offload = false;
    {
        vstd::HashMap<vstd::string, uint32_t> seen;
        seen.reserve(requests.size());
        for (uint32_t i = 0u; i < requests.size(); ++i)
        {
            const auto &req = requests[i];
            if (req.name.empty()) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "buffer names must be non-empty", "name");
            }
            const bool has_eager       = !req.host_data.empty();
            const bool has_factory     = static_cast<bool>(req.host_data_factory);
            const bool has_factory_into = static_cast<bool>(req.host_data_factory_into);
            const bool has_factory_any = has_factory || has_factory_into;
            const bool has_file_slice  = req.file_slice.valid();
            const int  source_count    = (has_eager ? 1 : 0) + (has_factory ? 1 : 0) +
                                         (has_factory_into ? 1 : 0) + (has_file_slice ? 1 : 0);
            if (source_count == 0) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "buffer host data, host data factory, in-place host data factory, or file slice is required", "host_data");
            }
            if (source_count > 1) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "buffer must specify exactly one payload source (host_data, host_data_factory, host_data_factory_into, or file_slice)", "host_data_factory");
            }
            if (has_factory_any && req.byte_size == 0u) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "lazy host data requires an explicit non-zero byte size", "byte_size");
            }
            if (has_eager && req.byte_size != 0u &&
                req.byte_size != req.host_data.size()) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "buffer byte size does not match its host data", "byte_size");
            }
            if (has_file_slice && req.byte_size != 0u &&
                req.byte_size != req.file_slice.byte_size) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "buffer byte size does not match its file slice", "byte_size");
            }
            if (has_file_slice && config.transfer_context == nullptr) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "file-slice buffer requests require config.transfer_context", "transfer_context");
            }
            if (!is_valid_buffer_type(req.type)) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "unknown read-only buffer type", "type");
            }
            if (has_factory_any && req.type != ReadOnlyBufferType::Offload) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "host data factories are only valid for Offload buffers", "host_data_factory");
            }
            if (req.type == ReadOnlyBufferType::Offload) { has_offload = true; }
            auto [it, inserted] =
                seen.try_emplace(vstd::string(req.name.data(), req.name.size()), i);
            if (!inserted) [[unlikely]]
            {
                return Status::error(StatusCode::invalid_argument, "buffer names must be unique", "name");
            }
        }
    }
    // Probe backend sparse-buffer support and tile granularity when any
    // Offload buffer is requested. Persistent-only schedules use dense device
    // buffers and do not require sparse support.
    uint64_t tile_bytes = 0u;
    if (has_offload)
    {
        auto probe = device.create_sparse_buffer<uint32_t>(1u);
        if (!probe) [[unlikely]]
        {
            return Status::error(
                StatusCode::unsupported,
                "backend has no sparse-buffer support; refusing a dense weight fallback",
                "create_sparse_buffer<uint32_t>"
            );
        }
        tile_bytes = probe.tile_size_bytes();
        probe = compute::SparseBuffer<uint32_t>{};
        if (tile_bytes == 0u || tile_bytes % sizeof(uint32_t) != 0u ||
            tile_bytes > 0xFFFFFFFFull) [[unlikely]]
        {
            return Status::error(StatusCode::unsupported, "sparse tile size is not a usable whole number of words", "tile_size_bytes");
        }
    }

    luisa::vector<ReadOnlyBufferPlanInput> inputs;
    inputs.reserve(requests.size());
    for (const auto& req : requests)
    {
        const uint64_t logical_bytes =
            req.byte_size != 0u
                ? req.byte_size
                : (req.file_slice.valid() ? req.file_slice.byte_size : req.host_data.size());
        inputs.push_back(ReadOnlyBufferPlanInput{ logical_bytes, req.type, req.importance, req.expected_access_frequency, req.alignment, req.group_id, req.pinned });
    }
    auto plan_result =
        plan_read_only_buffers(luisa::span<const ReadOnlyBufferPlanInput>{ inputs }, static_cast<uint32_t>(tile_bytes), config);
    if (!plan_result.ok()) [[unlikely]]
    {
        // Planning failed: the existing schedule (if any) is untouched.
        return plan_result.status;
    }
    auto plan = std::move(*plan_result.value);
    const auto backend = luisa::string_view{device.backend_name()};
    if ((backend == "vk" || backend == "vulkan") &&
        plan.max_physical_pages > kCommonVkAllocationLimit)
    {
        LUISA_WARNING("Qwen read-only buffer manager needs {} page heaps at full residency, "
                      "above the common Vulkan maxMemoryAllocationCount of {}; raise "
                      "page_bytes_hint or lower max_reserved_bytes to fit",
                      plan.max_physical_pages, kCommonVkAllocationLimit);
    }

    // Only now tear down any prior schedule.
    reset();

    // Create the dense persistent arenas (one Buffer<uint32_t> per planned
    // persistent arena).
    luisa::vector<compute::Buffer<uint32_t>> persistent_arenas;
    persistent_arenas.reserve(plan.persistent_arenas.size());
    for (const auto& pa : plan.persistent_arenas)
    {
        auto buffer = device.create_buffer<uint32_t>(
            static_cast<size_t>(pa.total_bytes / sizeof(uint32_t))
        );
        if (!buffer) [[unlikely]]
        {
            return Status::error(StatusCode::out_of_memory, "persistent buffer arena creation failed", "create_buffer<uint32_t>");
        }
        persistent_arenas.push_back(std::move(buffer));
    }

    // Create the virtual arenas (one SparseBuffer<uint32_t> per planned
    // sparse Offload arena).
    luisa::vector<compute::SparseBuffer<uint32_t>> arenas;
    arenas.reserve(plan.arenas.size());
    for (const auto& a : plan.arenas)
    {
        auto buffer = device.create_sparse_buffer<uint32_t>(
            static_cast<size_t>(a.total_bytes / sizeof(uint32_t))
        );
        if (!buffer) [[unlikely]]
        {
            return Status::error(StatusCode::out_of_memory, "virtual sparse arena creation failed", "create_sparse_buffer");
        }
        arenas.push_back(std::move(buffer));
    }

    // Build the runtime units and allocate every pre-allocated unit's heaps
    // BEFORE mapping anything, so a device OOM tears the new state back down
    // cleanly (the fresh heaps were never mapped).
    luisa::vector<AllocationUnit> units;
    units.reserve(plan.units.size());
    for (const auto& pu : plan.units)
    {
        AllocationUnit u;
        u.unit_index = pu.unit_index;
        u.arena_index = pu.arena_index;
        u.first_page = pu.first_page;
        u.page_count = pu.page_count;
        u.pinned = pu.pinned;
        u.preallocated = pu.preallocated;
        u.schedule_value = pu.schedule_value;
        u.buffer_indices = pu.buffer_indices;
        units.push_back(std::move(u));
    }
    uint64_t preallocated_heap_count = 0u;
    for (auto& u : units)
    {
        if (!u.preallocated) { continue; }
        u.heaps.reserve(u.page_count);
        for (uint32_t p = 0u; p < u.page_count; ++p)
        {
            auto heap = device.allocate_sparse_buffer_heap(plan.page_size_bytes);
            if (!heap) [[unlikely]]
            {
                for (auto& v : units)
                {
                    v.heaps.clear();
                }
                return Status::error(
                    StatusCode::out_of_memory,
                    "sparse heap allocation failed while pre-allocating weights",
                    "allocate_sparse_buffer_heap"
                );
            }
            u.heaps.push_back(std::move(heap));
        }
        preallocated_heap_count += u.page_count;
    }

    // Populate the name index and the dense id index. The vstd::HashMap keys
    // are vstd::string (heterogeneous find with luisa::string_view); the pool
    // nodes keep the entry addresses stable across resizes.
    // Persistent buffers stage their host payloads locally for the one-time
    // upload and release them on stream completion; Offload buffers retain
    // their host copy on the entry for future reloads.
    _buffers.reserve(requests.size());
    _entries_by_id.clear();
    _entries_by_id.reserve(requests.size());
    luisa::vector<luisa::vector<std::byte>> persistent_staging;
    luisa::vector<BufferEntry *> persistent_entries;
    persistent_staging.reserve(plan.persistent_buffer_count);
    persistent_entries.reserve(plan.persistent_buffer_count);
    for (uint32_t i = 0u; i < requests.size(); ++i)
    {
        auto &req = requests[i];
        const auto &pl = plan.placements[i];
        BufferEntry entry;
        entry.buffer_index = i;
        entry.type = pl.type;
        entry.unit_index = pl.unit_index;
        entry.arena_index = pl.arena_index;
        entry.byte_offset_in_arena = pl.byte_offset_in_arena;
        entry.byte_size = pl.byte_size;
        entry.word_count = pl.padded_word_count;
        if (req.file_slice.valid())
        {
            entry.file_backed = true;
            entry.file_slice  = std::move(req.file_slice);
            entry.tail_word   = 0u;
        }
        else if (req.type == ReadOnlyBufferType::Offload &&
                 (req.host_data_factory || req.host_data_factory_into))
        {
            entry.factory_backed        = true;
            entry.content_key           = std::move(req.content_key);
            entry.host_data_factory     = std::move(req.host_data_factory);
            entry.host_data_factory_into = std::move(req.host_data_factory_into);
            entry.tail_word             = 0u; // computed when the factory materializes the bytes
        }
        else
        {
            if (entry.byte_size % sizeof(uint32_t) != 0u)
            {
                entry.tail_word = 0u;
                std::memcpy(&entry.tail_word, req.host_data.data() + (entry.byte_size / sizeof(uint32_t)) * sizeof(uint32_t), entry.byte_size % sizeof(uint32_t));
            }
            if (pl.type == ReadOnlyBufferType::Offload)
            {
                entry.host_data = std::move(req.host_data);
            }
        }
        entry.importance = req.importance;
        entry.expected_access_frequency = req.expected_access_frequency;
        entry.pinned = req.pinned;
        auto [it, inserted] = _buffers.try_emplace(
            vstd::string(req.name.data(), req.name.size()), std::move(entry)
        );
        LUISA_ASSERT(inserted, "ReadOnlyBufferManager duplicate buffer name slipped validation");
        auto *stored = &it.value();
        _entries_by_id.push_back(stored);
        if (pl.type == ReadOnlyBufferType::Persistent)
        {
            persistent_staging.push_back(std::move(req.host_data));
            persistent_entries.push_back(stored);
        }
    }

    // Commit the new state.
    _device = device;
    _stream = stream;
    _persistent_arenas = std::move(persistent_arenas);
    _arenas = std::move(arenas);
    _units = std::move(units);
    _config = config;
    _stats = ReadOnlyBufferStats{};
    _stats.heap_alloc_count = preallocated_heap_count;
    // Fresh detached-upload accounting state for this schedule; reset() has
    // already drained the previous stream so no callback from an old schedule
    // can touch this state (and even a late one only holds the old shared_ptr).
    _host_accounting = luisa::make_shared<HostAccounting>();
    // PR-7B reader timeline: one compute::Event per valid schedule with at
    // least one Offload unit. Signals are recorded on _stream after a wave's
    // grouped work was submitted; evict_units waits only on the max victim
    // fence (or falls back to the full-stream synchronize for untracked
    // victims).
    _reader_event = _units.empty() ? compute::Event{} : device.create_event();
    _reader_fence = 0u;
      _reader_completed_fence = 0u;
    // PR-10A: dedicated upload stream + per-wave readiness event. Only created
    // when async prefetch was explicitly requested and the schedule has Offload
    // units. The upload stream uses the COPY stream tag when available (all
    // map lists / H2D copies / callbacks are copy-class operations); if the
    // backend cannot create it, creation fails closed with unsupported.
    _upload_stream = compute::Stream{};
    _upload_ready_event = compute::Event{};
    _upload_ready_fence = 0u;
    _stats.upload_stream_enabled = false;
    if (config.enable_async_prefetch && !_units.empty())
    {
        _upload_stream = device.create_stream(compute::StreamTag::COPY);
        if (!_upload_stream)
        {
            reset();
            return Status::error(StatusCode::unsupported,
                                 "backend cannot create a dedicated upload stream; disable async prefetch",
                                 "enable_async_prefetch");
        }
        _upload_ready_event = device.create_event();
        if (!_upload_ready_event)
        {
            reset();
            return Status::error(StatusCode::unsupported,
                                 "backend cannot create the upload readiness event; disable async prefetch",
                                 "enable_async_prefetch");
        }
        _stats.upload_stream_enabled = true;
    }
    _tile_size_bytes = plan.tile_size_bytes;
    _page_size_bytes = plan.page_size_bytes;
    _tiles_per_page = plan.tiles_per_page;
    _max_physical_pages = plan.max_physical_pages;
    _persistent_buffer_count = plan.persistent_buffer_count;
    _persistent_bytes = plan.persistent_bytes;

    // Upload every Persistent buffer into its dense GPU arena, then release
    // the temporary host staging payloads once the stream finishes the copies.
    luisa::vector<DStorageFileUploadItem> persistent_file_batch;
    for (size_t pi = 0u; pi < persistent_entries.size(); ++pi)
    {
        auto &entry = *persistent_entries[pi];
        auto dst = _persistent_arenas[entry.arena_index].view(
            static_cast<size_t>(entry.byte_offset_in_arena / sizeof(uint32_t)),
            static_cast<size_t>(entry.word_count)
        );
        if (entry.file_backed)
        {
            persistent_file_batch.push_back(DStorageFileUploadItem{
                .path = entry.file_slice.path,
                .file_offset = entry.file_slice.byte_offset,
                .byte_size = entry.file_slice.byte_size,
                .dst_words = dst,
            });
            _stats.upload_bytes += entry.word_count * sizeof(uint32_t);
            _stats.dstorage_upload_bytes += entry.file_slice.byte_size;
        }
        else
        {
            const auto &src = persistent_staging[pi];
            upload_to_buffer(dst, luisa::span<const std::byte>{ src.data(), src.size() }, &entry.tail_word, entry.word_count);
        }
        entry.resident = true;
        entry.last_access_tick = 1u;
        entry.access_count = 0u;
    }
    if (!persistent_file_batch.empty())
    {
        if (auto s = _config.transfer_context->upload_file_batch(
                luisa::span<const DStorageFileUploadItem>{persistent_file_batch.data(), persistent_file_batch.size()},
                _stream);
            !s.ok())
        {
            reset();
            return s;
        }
    }
    if (!persistent_staging.empty())
    {
        CommandList release_staging = CommandList::create(0u, 1u);
        release_staging.add_callback(
            [staging = std::move(persistent_staging)]() mutable noexcept {
                staging.clear();
            }
        );
        _stream << release_staging.commit();
    }

    // Pre-load the pre-allocated Offload units in bounded batches: materialize
    // -> pure-map SparseCommandList -> upload -> release. Multiple pure-map
    // lists are legal (only mixing maps and unmaps in one list is forbidden).
    // With `prefetch_on_create == false`, unpinned pre-allocated units are
    // skipped entirely (their reserved heaps stay idle and `ensure_units_
    // resident` maps/uploads them on first touch); pinned units always load.
    //
    // Batching bounds the work per pure-map list and lets each batch's host
    // blocks be detached/released on the
    // `release_factory_host_data_after_upload` path (which intentionally
    // bypasses the pool: its callback runs on a stream thread, while the pool
    // is manager-thread state). Without that flag, resident factory entries
    // keep their host copy and eviction recycles it into the bounded pool.
    luisa::vector<uint32_t> prefetch_units;
    prefetch_units.reserve(_units.size());
    for (const auto& u : _units)
    {
        if (!u.preallocated) { continue; }
        if (!_config.prefetch_on_create && !u.pinned) { continue; }
        prefetch_units.push_back(u.unit_index);
    }
    constexpr uint32_t kPrefetchBatchUnits = 32u;
    for (size_t batch_begin = 0u; batch_begin < prefetch_units.size();
         batch_begin += kPrefetchBatchUnits)
    {
        const size_t batch_end =
            std::min(prefetch_units.size(), batch_begin + kPrefetchBatchUnits);
        const auto batch = luisa::span<const uint32_t>{
            prefetch_units.data() + batch_begin, batch_end - batch_begin
        };
        // 1. Materialize every lazy host payload of the batch through the
        // same bounded parallel prepare/produce/commit path as on-demand
        // loads (cache hits/claims/duplicates included). A factory failure
        // tears the fresh schedule down and fails closed.
        if (auto s = materialize_units_batch(batch); !s.ok())
        {
            reset();
            return s;
        }
        // 2. ONE pure-map SparseCommandList for the batch.
        SparseCommandList maps;
        bool batch_has_file_backed = false;
        for (const uint32_t id : batch)
        {
            auto& u = _units[id];
            for (uint32_t p = 0u; p < u.page_count; ++p)
            {
                const uint64_t start_tile =
                    static_cast<uint64_t>(u.first_page + p) * _tiles_per_page;
                maps << _arenas[u.arena_index].map_tile(
                    static_cast<uint32_t>(start_tile), _tiles_per_page, u.heaps[p]
                );
                ++_stats.map_count;
            }
            for (const auto bi : u.buffer_indices)
            {
                if (_entries_by_id[bi]->file_backed) { batch_has_file_backed = true; }
            }
        }
        if (!maps.empty()) { _stream << maps.commit(); }
        if (batch_has_file_backed && !maps.empty())
        {
            // Ensure sparse tile mappings are committed before the DStorage
            // upload stream writes into those virtual pages.
            _stream.synchronize();
        }
        // 3. Upload the batch on the same stream (ordered behind its maps).
        luisa::vector<luisa::vector<std::byte>> batch_release;
        for (const uint32_t id : batch)
        {
            auto& u = _units[id];
            u.resident = true;
            u.ever_loaded = true;
            for (const auto bi : u.buffer_indices)
            {
                auto& entry = *_entries_by_id[bi];
                if (auto s = upload_entry(entry); !s.ok())
                {
                    if (!batch_release.empty()) { _stream.synchronize(); }
                    reset();
                    return s;
                }
                entry.resident = true;
                entry.last_access_tick = 1u;
                entry.access_count = 0u;
                if (_config.release_factory_host_data_after_upload &&
                    entry.factory_backed && !entry.host_data.empty())
                {
                    // Detach on the calling thread and move ownership into the
                    // stream callback so the heap buffer outlives the queued
                    // H2D copy without mutating BufferEntry from a callback
                    // thread. Pooling is bypassed for these entries.
                    batch_release.emplace_back(std::move(entry.host_data));
                }
            }
        }
        if (!batch_release.empty())
        {
            uint64_t detached_bytes = 0u;
            for (const auto &v : batch_release) { detached_bytes += v.size(); }
            auto accounting = _host_accounting;
            accounting->inflight_factory_bytes.fetch_add(detached_bytes, std::memory_order_relaxed);
            CommandList release = CommandList::create(0u, 1u);
            release.add_callback([staging = std::move(batch_release), accounting, detached_bytes]() mutable noexcept {
                staging.clear();
                accounting->inflight_factory_bytes.fetch_sub(detached_bytes, std::memory_order_relaxed);
            });
            _stream << release.commit();
        }
        // 4. Release batch. Entries detached by
        // `release_factory_host_data_after_upload` were already moved into the
        // stream callback above. Otherwise preloaded factory entries keep their
        // materialized host copy while resident (the documented host_data()
        // contract), and eviction returns those blocks to the bounded pool.
        // Releasing them here instead would empty the victims' blocks before
        // the run's evictions, defeating pool reuse.
    }
    // PR-7B: the preload map+H2D uploads of this schedule must complete
    // before any later eviction unmaps those pages again; record the
    // completion fence on the reader timeline and assign it to every preloaded
    // unit (a later view acquisition marks it untracked, a wave replaces the
    // fence; the wait is skipped once completed).
    if (!prefetch_units.empty())
    {
        assign_reader_fence(
            luisa::span<const uint32_t>{prefetch_units.data(), prefetch_units.size()}
        );
    }
    _access_tick = 1u;
    return Status::success();
}

void ReadOnlyBufferManager::upload_to_buffer(compute::BufferView<uint32_t> dst_view, luisa::span<const std::byte> src_bytes, const uint32_t* tail_word, uint64_t word_count) noexcept
{
    auto& stream = copy_stream();
    const uint64_t full_words = src_bytes.size() / sizeof(uint32_t);
    constexpr uint64_t kMaxChunkWords = kMaxUploadChunkBytes / sizeof(uint32_t);
    uint64_t done = 0u;
    while (done < full_words)
    {
        const uint64_t chunk = std::min(kMaxChunkWords, full_words - done);
        const auto *src = src_bytes.data() + done * sizeof(uint32_t);
        stream << dst_view
                       .subview(static_cast<size_t>(done), static_cast<size_t>(chunk))
                       .copy_from(luisa::span<const std::byte>{src, chunk * sizeof(uint32_t)});
        done += chunk;
    }
    if (src_bytes.size() % sizeof(uint32_t) != 0u)
    {
        // The final partial word uploads from the zero-padded member, so the
        // padded tail bytes on device are always zero and the member outlives
        // the command.
        LUISA_ASSERT(tail_word != nullptr, "ReadOnlyBufferManager missing tail_word for non-word-multiple upload");
        stream << dst_view.subview(static_cast<size_t>(full_words), 1u)
                       .copy_from(luisa::span<const uint32_t>{tail_word, 1u});
    }
    _stats.upload_bytes += word_count * sizeof(uint32_t);
}

luisa::vector<std::byte> ReadOnlyBufferManager::acquire_factory_host_block(
    uint64_t byte_size
) noexcept
{
    luisa::vector<std::byte> block;
    if (_config.factory_host_cache_bytes == 0u || _factory_block_pool.empty() || byte_size == 0u)
    {
        return block;
    }
    // Best fit: the smallest idle block whose capacity already covers the
    // request, so a same-size tenant reuses it without growing or re-zeroing.
    size_t best = _factory_block_pool.size();
    uint64_t best_capacity = 0u;
    for (size_t i = 0u; i < _factory_block_pool.size(); ++i)
    {
        const uint64_t capacity = static_cast<uint64_t>(_factory_block_pool[i].capacity());
        if (capacity < byte_size) { continue; }
        if (best == _factory_block_pool.size() || capacity < best_capacity)
        {
            best = i;
            best_capacity = capacity;
        }
    }
    if (best == _factory_block_pool.size()) { return block; }
    _factory_block_pool_bytes -= best_capacity;
    block.swap(_factory_block_pool[best]);
    if (best + 1u != _factory_block_pool.size())
    {
        _factory_block_pool[best].swap(_factory_block_pool.back());
    }
    _factory_block_pool.pop_back();
    return block;
}

void ReadOnlyBufferManager::recycle_factory_host_block(
    luisa::vector<std::byte>& block
) noexcept
{
    const uint64_t block_capacity = static_cast<uint64_t>(block.capacity());
    if (block_capacity == 0u)
    {
        block.clear();
        return;
    }
    if (_config.factory_host_cache_bytes > 0u &&
        block_capacity <= _config.factory_host_cache_bytes)
    {
        // Make room by dropping idle pooled blocks (LIFO); a block that would
        // push the pool past its byte cap is freed instead of retained. This
        // keeps the pool bounded across arbitrarily large waves and never
        // blocks acquisition.
        while (!_factory_block_pool.empty() &&
               _factory_block_pool_bytes + block_capacity >
                   _config.factory_host_cache_bytes)
        {
            _factory_block_pool_bytes -=
                static_cast<uint64_t>(_factory_block_pool.back().capacity());
            _factory_block_pool.pop_back();
        }
        if (_factory_block_pool_bytes + block_capacity <=
            _config.factory_host_cache_bytes)
        {
            _factory_block_pool_bytes += block_capacity;
            _factory_block_pool.emplace_back();
            _factory_block_pool.back().swap(block);
            return;
        }
    }
    // Releasing the vector (not clear()) returns the bytes to the allocator.
    luisa::vector<std::byte> empty;
    block.swap(empty);
}

void ReadOnlyBufferManager::clear_factory_host_block_pool() noexcept
{
    _factory_block_pool.clear();
    _factory_block_pool_bytes = 0u;
}

void ReadOnlyBufferManager::insert_content_cache_locked(
    const luisa::string& key, const luisa::vector<std::byte>& bytes
) noexcept
{
    if (key.empty() || bytes.empty() || bytes.size() > _config.host_content_cache_bytes) { return; }
    const uint64_t entry_bytes = bytes.size();
    auto existing = _content_cache.find(key);
    if (existing != _content_cache.end())
    {
        _content_cache_bytes -= existing->second.bytes.size();
        _content_cache.erase(existing);
    }
    while (!_content_cache.empty() &&
           _content_cache_bytes + entry_bytes > _config.host_content_cache_bytes)
    {
        auto victim = _content_cache.begin();
        for (auto it = _content_cache.begin(); it != _content_cache.end(); ++it)
        {
            if (it->second.age < victim->second.age) { victim = it; }
        }
        _content_cache_bytes -= victim->second.bytes.size();
        _content_cache.erase(victim);
    }
    if (_content_cache_bytes + entry_bytes <= _config.host_content_cache_bytes)
    {
        ContentCacheEntry ce;
        ce.bytes = bytes;
        ce.age = ++_content_cache_tick;
        _content_cache.emplace(key, std::move(ce));
        _content_cache_bytes += entry_bytes;
    }
}

void ReadOnlyBufferManager::release_content_cache_claim(
    const luisa::string& key, uint64_t token
) noexcept
{
    marl::Event waiter_event{nullptr};
    {
        std::lock_guard<std::mutex> lock{_content_cache_mutex};
        auto it = _content_cache_inflight.find(key);
        if (it == _content_cache_inflight.end() || it->second.token != token) { return; }
        waiter_event = it->second.event;
        _content_cache_inflight.erase(it);
    }
    waiter_event.signal();
}

Status ReadOnlyBufferManager::resolve_content_cache_or_claim(
    const luisa::string& key, uint64_t byte_size,
    bool& from_cache, luisa::vector<std::byte>& out_bytes,
    uint64_t& out_token, bool wait_outside_batch
) noexcept
{
    from_cache = false;
    out_token = 0u;
    while (true)
    {
        marl::Event wait_on{nullptr};
        {
            std::lock_guard<std::mutex> lock{_content_cache_mutex};
            auto it = _content_cache.find(key);
            if (it != _content_cache.end())
            {
                if (it->second.bytes.size() != byte_size)
                {
                    return Status::error(
                        StatusCode::invalid_argument,
                        "packed content cache key resolved to a different byte size",
                        "content_key");
                }
                ++_stats.content_cache_hits;
                out_bytes = it->second.bytes;
                it->second.age = ++_content_cache_tick;
                from_cache = true;
                return Status::success();
            }
            auto inflight = _content_cache_inflight.find(key);
            if (inflight == _content_cache_inflight.end())
            {
                // Claim this key: insert the marker before production and
                // release it (signaling waiters) in every outcome.
                const uint64_t token = ++_content_cache_claim_seq;
                ContentCacheClaim claim;
                claim.token = token;
                _content_cache_inflight.emplace(key, std::move(claim));
                ++_stats.content_cache_misses;
                out_token = token;
                return Status::success();
            }
            if (wait_outside_batch)
            {
                // A live producer (another thread, or a job this batch will
                // run) already owns the key: report "not cached, not owned"
                // so the caller resolves after the batch join instead of
                // blocking a worker fiber on a producer it must itself run.
                return Status::success();
            }
            wait_on = inflight->second.event;
        }
        // Wait OUTSIDE the mutex. Both a plain thread and a marl fiber block on
        // the event (a fiber yields to the scheduler), so a fiber worker never
        // deadlocks waiting for the producer that runs on the same worker pool.
        wait_on.wait();
    }
}

Status ReadOnlyBufferManager::materialize_host_data(BufferEntry& entry) noexcept
{
    if (!entry.factory_backed || !entry.host_data.empty()) { return Status::success(); }
    const bool use_cache = _config.host_content_cache_bytes > 0u && !entry.content_key.empty();
    if (use_cache)
    {
        // PR-9C: bounded LRU content cache with single-flight dedupe. Lookup /
        // insert / eviction take the small mutex; production runs outside it.
        bool from_cache = false;
        uint64_t claim_token = 0u;
        luisa::vector<std::byte> cached_bytes;
        if (auto cs = resolve_content_cache_or_claim(
                entry.content_key, entry.byte_size, from_cache, cached_bytes, claim_token);
            !cs.ok()) [[unlikely]]
        {
            return cs;
        }
        if (from_cache)
        {
            entry.host_data = std::move(cached_bytes);
            entry.tail_word = 0u;
            if (entry.byte_size % sizeof(uint32_t) != 0u)
            {
                std::memcpy(&entry.tail_word,
                            entry.host_data.data() + (entry.byte_size / sizeof(uint32_t)) * sizeof(uint32_t),
                            entry.byte_size % sizeof(uint32_t));
            }
            return Status::success();
        }
        Status s = Status::success();
        if (entry.host_data_factory_into)
        {
            auto block = acquire_factory_host_block(entry.byte_size);
            luisa::vector_resize(block, static_cast<size_t>(entry.byte_size));
            s = entry.host_data_factory_into(block);
            if (s.ok() && block.size() != entry.byte_size)
            {
                s = Status::error(StatusCode::invalid_argument,
                                  "lazy buffer host data size does not match the declared byte size",
                                  "host_data_factory_into");
            }
            if (s.ok()) { entry.host_data.swap(block); }
            else { recycle_factory_host_block(block); }
        }
        else
        {
            auto produced = entry.host_data_factory();
            if (!produced.ok()) { s = std::move(produced.status); }
            else if (produced.value->size() != entry.byte_size)
            {
                s = Status::error(StatusCode::invalid_argument,
                                  "lazy buffer host data size does not match the declared byte size",
                                  "host_data_factory");
            }
            else { entry.host_data = std::move(*produced.value); }
        }
        {
            std::lock_guard<std::mutex> lock{_content_cache_mutex};
            if (s.ok()) { insert_content_cache_locked(entry.content_key, entry.host_data); }
        }
        // Release and wake waiters in every outcome (success or failure), so a
        // failing producer never leaves the key claimed forever.
        release_content_cache_claim(entry.content_key, claim_token);
        if (!s.ok()) { return s; }
    }
    else if (entry.host_data_factory_into)
    {
        auto block = acquire_factory_host_block(entry.byte_size);
        // Resize to exactly the declared byte size: reusing a same-size pooled
        // block keeps its size and skips value-initialization entirely.
        luisa::vector_resize(block, static_cast<size_t>(entry.byte_size));
        if (auto s = entry.host_data_factory_into(block); !s.ok()) [[unlikely]]
        {
            recycle_factory_host_block(block);
            return s;
        }
        if (block.size() != entry.byte_size) [[unlikely]]
        {
            recycle_factory_host_block(block);
            return Status::error(
                StatusCode::invalid_argument,
                "lazy buffer host data size does not match the declared byte size",
                "host_data_factory_into"
            );
        }
        entry.host_data.swap(block);
    }
    else
    {
        auto produced = entry.host_data_factory();
        if (!produced.ok()) [[unlikely]] { return std::move(produced.status); }
        auto bytes = std::move(*produced.value);
        if (bytes.size() != entry.byte_size) [[unlikely]]
        {
            return Status::error(StatusCode::invalid_argument, "lazy buffer host data size does not match the declared byte size", "host_data_factory");
        }
        entry.host_data = std::move(bytes);
    }
    entry.tail_word = 0u;
    if (entry.byte_size % sizeof(uint32_t) != 0u)
    {
        std::memcpy(&entry.tail_word, entry.host_data.data() + (entry.byte_size / sizeof(uint32_t)) * sizeof(uint32_t), entry.byte_size % sizeof(uint32_t));
    }
    return Status::success();
}

Status ReadOnlyBufferManager::materialize_unit_host_data(
    const AllocationUnit& unit
) noexcept
{
    for (const auto bi : unit.buffer_indices)
    {
        auto& entry = *_entries_by_id[bi];
        if (auto s = materialize_host_data(entry); !s.ok())
        {
            // Leave the unit exactly as it was: no materialized bytes for a
            // unit that is not about to become resident.
            for (const auto bi2 : unit.buffer_indices)
            {
                auto& entry2 = *_entries_by_id[bi2];
                if (!entry2.resident) { release_factory_host_data(entry2); }
            }
            return s;
        }
    }
    return Status::success();
}

void ReadOnlyBufferManager::release_factory_host_data(BufferEntry& entry) noexcept
{
    if (!entry.factory_backed) { return; }
    entry.tail_word = 0u;
    // Keep entry.host_data empty in EVERY case (size 0, capacity 0) so
    // host_data() returns not_found and lazy_host_bytes only reflects
    // resident materialized bytes. With pooling enabled the capacity is moved
    // into the bounded manager pool instead of being returned to the OS/CRT.
    if (entry.host_data.empty() && entry.host_data.capacity() == 0u) { return; }
    recycle_factory_host_block(entry.host_data);
}

Status ReadOnlyBufferManager::upload_entry(BufferEntry& entry) noexcept
{
    auto dst = _arenas[entry.arena_index].view(
        static_cast<size_t>(entry.byte_offset_in_arena / sizeof(uint32_t)),
        static_cast<size_t>(entry.word_count)
    );
    if (entry.file_backed)
    {
        LUISA_ASSERT(_config.transfer_context != nullptr, "ReadOnlyBufferManager file-backed upload missing transfer_context");
        if (auto s = _config.transfer_context->upload_from_file(
                entry.file_slice.path,
                entry.file_slice.byte_offset,
                entry.file_slice.byte_size,
                dst,
                copy_stream());
            !s.ok())
        {
            return s;
        }
        _stats.upload_bytes += entry.word_count * sizeof(uint32_t);
        _stats.dstorage_upload_bytes += entry.file_slice.byte_size;
        return Status::success();
    }
    LUISA_ASSERT(entry.host_data.size() == entry.byte_size, "ReadOnlyBufferManager upload without materialized host bytes");
    upload_to_buffer(dst, luisa::span<const std::byte>{ entry.host_data.data(), entry.host_data.size() }, &entry.tail_word, entry.word_count);
    return Status::success();
}

Result<compute::BufferView<uint32_t>> ReadOnlyBufferManager::acquire_word_view(
    luisa::string_view name, uint64_t& byte_size
) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Result<compute::BufferView<uint32_t>>::failure(
            Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "get_buffer_view")
        );
    }
    auto *entry = find_entry(name);
    if (entry == nullptr) [[unlikely]]
    {
        return Result<compute::BufferView<uint32_t>>::failure(
            Status::error(StatusCode::not_found, "unknown buffer name", "name")
        );
    }
    if (entry->type == ReadOnlyBufferType::Persistent)
    {
        entry->last_access_tick = ++_access_tick;
        ++entry->access_count;
        byte_size = entry->byte_size;
        auto &arena = _persistent_arenas[entry->arena_index];
        return Result<compute::BufferView<uint32_t>>::success(
            arena.view(static_cast<size_t>(entry->byte_offset_in_arena / sizeof(uint32_t)), static_cast<size_t>(entry->word_count))
        );
    }
    if (!entry->resident)
    {
        const uint32_t unit = entry->unit_index;
        if (auto s = ensure_units_resident(luisa::span<const uint32_t>{&unit, 1u});
            !s.ok()) [[unlikely]]
        {
            return Result<compute::BufferView<uint32_t>>::failure(s);
        }
    }
    entry->last_access_tick = ++_access_tick;
    ++entry->access_count;
    byte_size = entry->byte_size;
    // PR-7B: every ordinary view acquisition marks its unit UNTRACKED until a
    // wave signals the reader timeline for it (conservative fallback: raw
    // BufferView callers are protected by a full-stream synchronize on evict).
    {
        auto &unit = _units[entry->unit_index];
        unit.reader_state = ReadOnlyUnitReaderState::untracked;
        unit.last_reader_fence = 0u;
    }
    auto &arena = _arenas[entry->arena_index];
    return Result<compute::BufferView<uint32_t>>::success(
        arena.view(static_cast<size_t>(entry->byte_offset_in_arena / sizeof(uint32_t)), static_cast<size_t>(entry->word_count))
    );
}

Result<compute::ByteBufferView> ReadOnlyBufferManager::get_byte_buffer_view(
    luisa::string_view name
) noexcept
{
    uint64_t byte_size = 0u;
    auto word_view = acquire_word_view(name, byte_size);
    if (!word_view.ok()) [[unlikely]]
    {
        return Result<compute::ByteBufferView>::failure(word_view.status);
    }
    const auto &view = *word_view.value;
    return Result<compute::ByteBufferView>::success(compute::ByteBufferView{ view.native_handle(), view.handle(), view.offset_bytes(), static_cast<size_t>(byte_size), view.total_size_bytes() });
}

Result<ReadOnlyVirtualView> ReadOnlyBufferManager::get_virtual_word_view(
    luisa::string_view name, uint64_t& byte_size
) const noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Result<ReadOnlyVirtualView>::failure(
            Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "get_virtual_word_view")
        );
    }
    auto *entry = find_entry(name);
    if (entry == nullptr) [[unlikely]]
    {
        return Result<ReadOnlyVirtualView>::failure(
            Status::error(StatusCode::not_found, "unknown buffer name", "name")
        );
    }
    byte_size = entry->byte_size;
    // Stable virtual address: Persistent dense arenas never move and sparse
    // Offload virtual arenas keep their reserved range across map/unmap, so the
    // view's handle/offset are identical whether the unit is currently resident
    // or not. Deliberately NO residency check and NO access-tick/LRU update.
    const bool persistent = entry->type == ReadOnlyBufferType::Persistent;
    const size_t word_offset = static_cast<size_t>(entry->byte_offset_in_arena / sizeof(uint32_t));
    const size_t word_count = static_cast<size_t>(entry->word_count);
    ReadOnlyVirtualView out;
    if (persistent)
    {
        auto &arena = _persistent_arenas[entry->arena_index];
        out.view = arena.view(word_offset, word_count);
        // CUDA exposes the buffer's device address as the resource native
        // handle (create_buffer / create_sparse_buffer both store
        // buffer->device_address() there). On other backends native_handle is a
        // backend object pointer, never a shader-usable address, so report 0.
        if (luisa::string_view{_device.backend_name()} == "cuda" && arena.native_handle() != nullptr)
        {
            const auto base = reinterpret_cast<uint64_t>(arena.native_handle());
            if (base > UINT64_MAX - entry->byte_offset_in_arena) [[unlikely]]
            {
                return Result<ReadOnlyVirtualView>::failure(
                    Status::error(StatusCode::internal_error, "virtual view device address overflows", "native_handle")
                );
            }
            out.native_device_address = base + entry->byte_offset_in_arena;
        }
    }
    else
    {
        auto &arena = _arenas[entry->arena_index];
        out.view = arena.view(word_offset, word_count);
        if (luisa::string_view{_device.backend_name()} == "cuda" && arena.native_handle() != nullptr)
        {
            const auto base = reinterpret_cast<uint64_t>(arena.native_handle());
            if (base > UINT64_MAX - entry->byte_offset_in_arena) [[unlikely]]
            {
                return Result<ReadOnlyVirtualView>::failure(
                    Status::error(StatusCode::internal_error, "virtual view device address overflows", "native_handle")
                );
            }
            out.native_device_address = base + entry->byte_offset_in_arena;
        }
    }
    return Result<ReadOnlyVirtualView>::success(out);
}

uint64_t ReadOnlyBufferManager::signal_reader_fence() noexcept
{
    if (!_stream || !_reader_event) { return 0u; }
    // Signal the ONE manager reader timeline on the manager stream. The signal
    // is recorded in stream order AFTER every command already submitted on
    // that stream (in particular the wave's grouped G1/G2 kernels).
    auto sig = _reader_event.signal();
    const uint64_t fence = sig.fence;
    _stream << std::move(sig);
    _reader_fence = fence;
    ++_stats.reader_fence_count;
    return fence;
}

void ReadOnlyBufferManager::assign_reader_fence(
    luisa::span<const uint32_t> unit_indices
) noexcept
{
    if (unit_indices.empty() || _units.empty()) { return; }
    const uint64_t fence = signal_reader_fence();
    if (fence == 0u) { return; }
    for (const auto id : unit_indices)
    {
        if (id >= _units.size()) { continue; }
        auto &u = _units[id];
        u.reader_state = ReadOnlyUnitReaderState::fenced;
        u.last_reader_fence = fence;
    }
}

uint64_t ReadOnlyBufferManager::mark_units_reader_fenced(
    luisa::span<const uint32_t> unit_indices
) noexcept
{
    if (unit_indices.empty() || _units.empty()) { return 0u; }
    const uint64_t before = _reader_fence;
    assign_reader_fence(unit_indices);
    if (_reader_fence == before) { return 0u; }
    return _reader_fence;
}

Result<uint64_t> ReadOnlyBufferManager::mark_buffers_reader_fenced(
    luisa::span<const luisa::string_view> names
) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Result<uint64_t>::failure(
            Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "mark_buffers_reader_fenced")
        );
    }
    if (names.empty()) [[unlikely]]
    {
        return Result<uint64_t>::failure(
            Status::error(StatusCode::invalid_argument, "mark_buffers_reader_fenced requires at least one buffer name", "names")
        );
    }
    // Resolve and validate every name BEFORE signaling, so an unknown name
    // fails closed without mutating any fence state.
    luisa::vector<uint32_t> units;
    units.reserve(names.size());
    for (const auto name : names)
    {
        auto *entry = find_entry(name);
        if (entry == nullptr) [[unlikely]]
        {
            return Result<uint64_t>::failure(
                Status::error(StatusCode::not_found, "unknown buffer name", "name")
            );
        }
        if (entry->type != ReadOnlyBufferType::Persistent)
        {
            if (std::find(units.begin(), units.end(), entry->unit_index) == units.end())
            {
                units.emplace_back(entry->unit_index);
            }
        }
    }
    if (units.empty())
    {
        // Persistent-only batch: nothing to fence, but still report success
        // with fence 0 (no timeline signal was needed).
        return Result<uint64_t>::success(0u);
    }
    const uint64_t fence = mark_units_reader_fenced(
        luisa::span<const uint32_t>{units.data(), units.size()}
    );
    if (fence == 0u) [[unlikely]]
    {
        return Result<uint64_t>::failure(
            Status::error(StatusCode::internal_error, "reader timeline could not be signaled", "mark_buffers_reader_fenced")
        );
    }
    return Result<uint64_t>::success(fence);
}

Result<ReadOnlyUnitReaderInfo> ReadOnlyBufferManager::unit_reader_info(
    uint32_t unit_index
) const noexcept
{
    if (unit_index >= _units.size()) [[unlikely]]
    {
        return Result<ReadOnlyUnitReaderInfo>::failure(
            Status::error(StatusCode::invalid_argument, "unit index is out of range", "unit_index")
        );
    }
    const auto &u = _units[unit_index];
    ReadOnlyUnitReaderInfo info;
    info.unit_index = unit_index;
    info.state = u.reader_state;
    info.last_reader_fence = u.last_reader_fence;
    info.resident = u.resident;
    info.page_count = u.page_count;
    return Result<ReadOnlyUnitReaderInfo>::success(info);
}

Status ReadOnlyBufferManager::prepare(luisa::span<const luisa::string_view> names) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "prepare");
    }
    if (names.empty()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "prepare requires at least one buffer name", "names");
    }
    luisa::vector<BufferEntry *> entries;
    entries.reserve(names.size());
    luisa::vector<uint32_t> needed_units;
    for (const auto name : names)
    {
        auto *entry = find_entry(name);
        if (entry == nullptr) [[unlikely]]
        {
            return Status::error(StatusCode::not_found, "unknown buffer name", "name");
        }
        entries.push_back(entry);
        if (entry->type == ReadOnlyBufferType::Offload &&
            std::find(needed_units.begin(), needed_units.end(), entry->unit_index) ==
                needed_units.end())
        {
            needed_units.push_back(entry->unit_index);
        }
    }
    if (!needed_units.empty())
    {
        // Fail closed BEFORE evicting anything: the batch plus every protected
        // unit (pinned or actively pinned) must fit the offload physical budget.
        uint64_t protected_pages = 0u;
        for (const auto& u : _units)
        {
            const bool needed =
                std::find(needed_units.begin(), needed_units.end(), u.unit_index) !=
                needed_units.end();
            if (needed || u.pinned || unit_has_active_pin(u)) { protected_pages += u.page_count; }
        }
        if (protected_pages > _max_physical_pages) [[unlikely]]
        {
            return Status::error(
                StatusCode::out_of_memory,
                "the prepared batch plus pinned buffers exceed the residency budget",
                "prepare"
            );
        }
        if (auto s = ensure_units_resident(needed_units); !s.ok()) [[unlikely]] { return s; }
        // PR-7B: prepare() is the pre-acquisition of a wave; every prepared
        // Offload unit is untracked until mark_units_reader_fenced() assigns
        // the wave's reader fence (an early failure leaves it untracked, which
        // keeps the conservative full-stream synchronize fallback).
        for (const auto id : needed_units)
        {
            auto &unit = _units[id];
            unit.reader_state = ReadOnlyUnitReaderState::untracked;
            unit.last_reader_fence = 0u;
        }
    }
    for (auto* entry : entries)
    {
        entry->last_access_tick = ++_access_tick;
        ++entry->access_count;
    }
    return Status::success();
}

Status ReadOnlyBufferManager::ensure_units_resident(
    luisa::span<const uint32_t> needed_units
) noexcept
{
    luisa::vector<uint32_t> incoming;
    uint64_t needed_pages = 0u;
    for (const auto id : needed_units)
    {
        auto &u = _units[id];
        if (!u.resident)
        {
            incoming.push_back(id);
            needed_pages += u.page_count;
        }
    }
    if (incoming.empty()) { return Status::success(); }

    const auto release_incoming_factories = [&]() noexcept {
        for (const auto id : incoming)
        {
            for (const auto bi : _units[id].buffer_indices)
            {
                auto& entry = *_entries_by_id[bi];
                if (!entry.resident) { release_factory_host_data(entry); }
            }
        }
    };
    // PR-9B/9C: materialize every lazy factory payload BEFORE evicting
    // anything, using the shared bounded prepare/produce/commit batch path
    // (cache hits, claims and duplicate keys included). On any failure the
    // batch helper has already recycled its blocks, released+signaled every
    // content-cache claim, and released any incoming factory host data.
    if (auto s = materialize_units_batch(incoming); !s.ok()) { return s; }

    const auto is_protected = [&](const AllocationUnit &u) noexcept {
        if (u.pinned) { return true; }
        for (const auto id : needed_units)
        {
            if (u.unit_index == id) { return true; }
        }
        return unit_has_active_pin(u);
    };
    uint64_t resident_pages = 0u;
    uint64_t candidate_pages = 0u;
    luisa::vector<uint32_t> candidate_ids;
    for (const auto& u : _units)
    {
        if (!u.resident) { continue; }
        resident_pages += u.page_count;
        if (!is_protected(u))
        {
            candidate_ids.push_back(u.unit_index);
            candidate_pages += u.page_count;
        }
    }
    LUISA_ASSERT(resident_pages <= _max_physical_pages, "ReadOnlyBufferManager resident pages exceed the physical budget");
    const uint64_t free_pages = _max_physical_pages - resident_pages;
    if (needed_pages > free_pages)
    {
        const uint64_t to_free = needed_pages - free_pages;
        if (to_free > candidate_pages) [[unlikely]]
        {
            // Detected BEFORE evicting anything.
            release_incoming_factories();
            return Status::error(
                StatusCode::out_of_memory,
                "not enough evictable pages to load the requested buffers",
                "ensure_units_resident"
            );
        }
        luisa::vector<EvictionCandidate> candidates;
        candidates.reserve(candidate_ids.size());
        for (const auto id : candidate_ids)
        {
            const auto &u = _units[id];
            EvictionCandidate c;
            c.unit_index = id;
            c.page_count = u.page_count;
            for (const auto bi : u.buffer_indices)
            {
                const auto &entry = *_entries_by_id[bi];
                c.last_access_tick = std::max(c.last_access_tick, entry.last_access_tick);
                c.effective_importance =
                    std::max(c.effective_importance, effective_importance(entry));
            }
            candidates.push_back(c);
        }
        auto selected = select_eviction_victims(
            luisa::span<const EvictionCandidate>{candidates}, static_cast<uint32_t>(to_free),
            _config.lru_weight, _config.importance_weight
        );
        if (!selected.ok()) [[unlikely]]
        {
            release_incoming_factories();
            return selected.status;
        }
        evict_units(luisa::span<const uint32_t>{*selected.value});
    }

    // Allocate the incoming units' heaps, recycling the free list first.
    // ONE HEAP == ONE PAGE, exactly one live mapping per heap.
    for (const auto id : incoming)
    {
        auto &u = _units[id];
        // A pre-allocated unit skipped by prefetch_on_create=false already owns
        // its reserved (unmapped) heaps from schedule(): reuse them instead of
        // discarding and reallocating device memory.
        if (u.heaps.size() != static_cast<size_t>(u.page_count))
        {
            u.heaps.clear();
            u.heaps.reserve(u.page_count);
            bool oom = false;
            for (uint32_t p = 0u; p < u.page_count; ++p)
            {
                compute::SparseBufferHeap heap;
                if (!_free_heaps.empty())
                {
                    heap = std::move(_free_heaps.back());
                    _free_heaps.pop_back();
                }
                else
                {
                    heap = _device.allocate_sparse_buffer_heap(_page_size_bytes);
                    if (heap) { ++_stats.heap_alloc_count; }
                }
                if (!heap)
                {
                    oom = true;
                    break;
                }
                u.heaps.push_back(std::move(heap));
            }
            if (oom) [[unlikely]]
            {
                // Roll back: every heap taken for the incoming units is unmapped
                // (the victims were unmapped after a synchronize), so it can go
                // straight back to the free list. Already-evicted victims stay
                // evicted -- a safe, more-free state.
                for (const auto id2 : incoming)
                {
                    auto &u2 = _units[id2];
                    for (auto& h : u2.heaps)
                    {
                        _free_heaps.push_back(std::move(h));
                    }
                    u2.heaps.clear();
                }
                release_incoming_factories();
                return Status::error(StatusCode::out_of_memory, "sparse heap allocation failed while loading weights", "allocate_sparse_buffer_heap");
            }
        }
    }

    // Map the incoming units in ONE pure-map SparseCommandList (never mixed
    // with the unmaps above), then upload on the same stream. PR-10A: when the
    // dedicated upload stream is enabled, maps + copies are submitted on
    // _upload_stream and the main stream waits on the ready event before any
    // consumer can read the mapped pages.
    const bool use_upload_stream = static_cast<bool>(_upload_stream) && static_cast<bool>(_upload_ready_event);
    _upload_active = use_upload_stream;
    auto& map_stream = copy_stream();
    SparseCommandList maps;
    for (const auto id : incoming)
    {
        auto &u = _units[id];
        for (uint32_t p = 0u; p < u.page_count; ++p)
        {
            const uint64_t start_tile =
                static_cast<uint64_t>(u.first_page + p) * _tiles_per_page;
            maps << _arenas[u.arena_index].map_tile(static_cast<uint32_t>(start_tile), _tiles_per_page, u.heaps[p]);
            ++_stats.map_count;
        }
    }
    if (!maps.empty()) { map_stream << maps.commit(); }
    bool incoming_has_file_backed = false;
    for (const auto id : incoming)
    {
        for (const auto bi : _units[id].buffer_indices)
        {
            if (_entries_by_id[bi]->file_backed) { incoming_has_file_backed = true; break; }
        }
        if (incoming_has_file_backed) { break; }
    }
    if (incoming_has_file_backed && !maps.empty())
    {
        map_stream.synchronize();
    }
    // Upload commands are recorded before ANY residency state is published. If
    // one file-backed upload fails, earlier entries may already have queued
    // copies and every incoming unit has already been mapped. Roll the whole
    // wave back on the stream that owns those operations; waiting on a previous
    // ready-event fence would not cover this failed wave.
    const auto rollback_incoming_mapping = [&]() noexcept {
        _upload_active = false;
        map_stream.synchronize();
        SparseCommandList rollback_unmaps;
        for (const auto id : incoming)
        {
            auto &u = _units[id];
            for (uint32_t p = 0u; p < u.page_count; ++p)
            {
                const uint64_t start_tile =
                    static_cast<uint64_t>(u.first_page + p) * _tiles_per_page;
                rollback_unmaps << _arenas[u.arena_index].unmap_tile(
                    static_cast<uint32_t>(start_tile), _tiles_per_page);
                ++_stats.unmap_count;
            }
        }
        if (!rollback_unmaps.empty()) { map_stream << rollback_unmaps.commit(); }
        map_stream.synchronize();
        for (const auto id : incoming)
        {
            auto &u = _units[id];
            for (auto &heap : u.heaps) { _free_heaps.push_back(std::move(heap)); }
            u.heaps.clear();
            u.resident = false;
            u.reader_state = ReadOnlyUnitReaderState::nonreader;
            u.last_reader_fence = 0u;
            for (const auto bi : u.buffer_indices)
            {
                auto &entry = *_entries_by_id[bi];
                entry.resident = false;
                release_factory_host_data(entry);
            }
        }
    };
    for (const auto id : incoming)
    {
        for (const auto bi : _units[id].buffer_indices)
        {
            auto &entry = *_entries_by_id[bi];
            if (auto s = upload_entry(entry); !s.ok())
            {
                rollback_incoming_mapping();
                return s;
            }
        }
    }
    // Every upload was recorded successfully. Publish residency only now, then
    // detach factory payloads whose lifetime is transferred to the callback.
    for (const auto id : incoming)
    {
        auto &u = _units[id];
        if (u.ever_loaded) { ++_stats.reload_count; }
        else { u.ever_loaded = true; }
        u.resident = true;
        u.reader_state = ReadOnlyUnitReaderState::nonreader;
        u.last_reader_fence = 0u;
        for (const auto bi : u.buffer_indices)
        {
            auto &entry = *_entries_by_id[bi];
            entry.resident = true;
            entry.last_access_tick = ++_access_tick;
        }
    }
    luisa::vector<luisa::vector<std::byte>> upload_release;
    if (_config.release_factory_host_data_after_upload)
    {
        for (const auto id : incoming)
        {
            for (const auto bi : _units[id].buffer_indices)
            {
                auto &entry = *_entries_by_id[bi];
                if (entry.factory_backed && !entry.host_data.empty())
                {
                    upload_release.emplace_back(std::move(entry.host_data));
                }
            }
        }
    }
    if (!upload_release.empty())
    {
        uint64_t detached_bytes = 0u;
        for (const auto &v : upload_release) { detached_bytes += v.size(); }
        auto accounting = _host_accounting;
        accounting->inflight_factory_bytes.fetch_add(detached_bytes, std::memory_order_relaxed);
        CommandList release = CommandList::create(0u, 1u);
        release.add_callback([staging = std::move(upload_release), accounting, detached_bytes]() mutable noexcept {
            staging.clear();
            accounting->inflight_factory_bytes.fetch_sub(detached_bytes, std::memory_order_relaxed);
        });
        copy_stream() << release.commit();
    }
    _upload_active = false;
    if (use_upload_stream)
    {
        // Signal the wave's readiness fence on the upload stream AFTER all its
        // maps + H2D copies (and the release callback), then record a wait on
        // the main stream so no consumer on _stream observes partial pages.
        auto sig = _upload_ready_event.signal();
        const uint64_t fence = sig.fence;
        _upload_stream << std::move(sig);
        _upload_ready_fence = fence;
        _stream << _upload_ready_event.wait(fence);
        ++_stats.upload_stream_wait_count;
    }
    // PR-7B: the map + H2D upload just queued for the incoming units must
    // COMPLETE before a later eviction may unmap these virtual pages again (the
    // unmap is host-immediate on CUDA and the DX/VK sparse bind queue has no
    // implicit ordering with queued copies). Record the completion fence on the
    // reader timeline now and assign it to every incoming unit; the wait is
    // skipped when it already completed (typical when a wave later fences or a
    // layer boundary drained the stream). A subsequent view acquisition marks
    // the unit untracked again; a subsequent wave replaces the fence.
    {
        const uint64_t fence = signal_reader_fence();
        if (fence != 0u)
        {
            for (const auto id : incoming)
            {
                auto &u = _units[id];
                u.reader_state = ReadOnlyUnitReaderState::fenced;
                u.last_reader_fence = fence;
            }
        }
    }
    return Status::success();
}

Status ReadOnlyBufferManager::materialize_units_batch(
    luisa::span<const uint32_t> unit_ids
) noexcept
{
    if (unit_ids.empty()) { return Status::success(); }

    // PR-9B/9C: materialize every lazy factory payload BEFORE evicting
    // anything, with bounded parallel production (prepare / produce / commit)
    // shared by cache-enabled and uncached requests:
    //  - prepare (calling thread): walk the missing factory-backed buffers in
    //    a canonical order (incoming unit ids sorted, then buffer index) so
    //    equivalent caller name orders always select the same job order and
    //    the same lowest stable failing job. A content-cache hit copies the
    //    cached blob. A miss claims the key through the single-flight table
    //    (claim released + signaled in every outcome) and gets its own
    //    pooled/new block. Duplicate keys within the batch become dependent
    //    copies of the unique producer (no second factory call); a key owned
    //    by another external producer resolves after the batch join, so no
    //    worker fiber ever waits on a claim;
    //  - produce: run ONLY the producing jobs concurrently on the fiber
    //    scheduler, batching consecutive producers whose declared block bytes
    //    sum to <= `factory_inflight_bytes_limit` (at least one producer
    //    always proceeds). Cache hits and duplicate-key copies consume no
    //    producer slot and do not count against the inflight block budget.
    //    Serial fallback when no scheduler is bound or one producer remains;
    //  - commit (calling thread): ONLY if every job succeeded swap blocks
    //    into the entries (producer blocks first, then duplicate copies),
    //    compute tail words, insert cached copies, and release/signal the
    //    single-flight claims. If ANY job failed (factory error, wrong size,
    //    cache key size mismatch), recycle every uncommitted block, release
    //    and wake every cache claim, leave entries + residency unchanged, and
    //    return the error of the lowest stable job index.
    {
        constexpr size_t kNoSource = ~static_cast<size_t>(0u);
        struct FactoryJob
        {
            BufferEntry* entry{nullptr};
            luisa::vector<std::byte> block{};
            Status status{Status::success()};
            uint64_t claim_token{0u}; // nonzero => owns the content-cache claim
            bool is_producer{false};
            // True when an EXTERNAL live producer owned the key at prepare
            // time; resolved after the batch join (cache copy or own produce).
            bool wait_for_external_claim{false};
            // In-batch duplicate key: earlier stable job whose staged bytes
            // this job copies (no second factory invocation).
            size_t copy_from{kNoSource};
        };

        // Canonical order independent of the caller's prepare() name order:
        // deduplicate unit ids and sort ascending; sort each unit's buffer
        // indices as well.
        luisa::vector<uint32_t> ordered_ids(unit_ids.begin(), unit_ids.end());
        std::sort(ordered_ids.begin(), ordered_ids.end());
        ordered_ids.erase(std::unique(ordered_ids.begin(), ordered_ids.end()), ordered_ids.end());

        luisa::vector<FactoryJob> jobs;
        jobs.reserve(ordered_ids.size());
        const bool use_content_cache = _config.host_content_cache_bytes > 0u;
        luisa::unordered_map<luisa::string, size_t> batch_keys;
        for (const uint32_t id : ordered_ids)
        {
            luisa::vector<uint32_t> unit_buffers = _units[id].buffer_indices;
            std::sort(unit_buffers.begin(), unit_buffers.end());
            for (const uint32_t bi : unit_buffers)
            {
                auto& entry = *_entries_by_id[bi];
                if (!entry.factory_backed || !entry.host_data.empty()) { continue; }
                FactoryJob job;
                job.entry = &entry;
                const bool cache_for_entry = use_content_cache && !entry.content_key.empty();
                if (cache_for_entry)
                {
                    auto seen = batch_keys.find(entry.content_key);
                    if (seen != batch_keys.end())
                    {
                        if (jobs[seen->second].entry->byte_size != entry.byte_size)
                        {
                            // Same content key with a different declared byte
                            // size: fail closed instead of copying a blob of
                            // the wrong size (same contract as a cache hit).
                            job.status = Status::error(
                                StatusCode::invalid_argument,
                                "packed content cache key resolved to a different byte size",
                                "content_key");
                        }
                        else
                        {
                            // Duplicate key inside this batch: no second
                            // producer; copy the producer's staged bytes.
                            job.copy_from = seen->second;
                            ++_stats.content_cache_hits;
                        }
                    }
                    else
                    {
                        bool from_cache = false;
                        luisa::vector<std::byte> cached_bytes;
                        uint64_t token = 0u;
                        Status cs = resolve_content_cache_or_claim(
                            entry.content_key, entry.byte_size, from_cache, cached_bytes, token,
                            /*wait_outside_batch=*/true);
                        if (!cs.ok())
                        {
                            // Fail closed (e.g. cached key resolved to a
                            // different byte size). Record the failure at this
                            // stable job index and keep preparing the rest so
                            // the lowest failing job wins deterministically.
                            job.status = std::move(cs);
                        }
                        else if (from_cache)
                        {
                            job.block = std::move(cached_bytes);
                        }
                        else if (token != 0u)
                        {
                            job.is_producer = true;
                            job.claim_token = token;
                            if (entry.host_data_factory_into)
                            {
                                auto block = acquire_factory_host_block(entry.byte_size);
                                luisa::vector_resize(block, static_cast<size_t>(entry.byte_size));
                                job.block = std::move(block);
                            }
                        }
                        else
                        {
                            // An external live producer owns the key: resolve
                            // after the batch join on the manager thread.
                            job.wait_for_external_claim = true;
                        }
                        batch_keys.emplace(entry.content_key, jobs.size());
                    }
                }
                else
                {
                    job.is_producer = true;
                    if (entry.host_data_factory_into)
                    {
                        auto block = acquire_factory_host_block(entry.byte_size);
                        luisa::vector_resize(block, static_cast<size_t>(entry.byte_size));
                        job.block = std::move(block);
                    }
                }
                jobs.push_back(std::move(job));
            }
        }
        const size_t job_count = jobs.size();
        const auto produce_job = [&](FactoryJob& job) noexcept {
            auto& entry = *job.entry;
            if (entry.host_data_factory_into)
            {
                Status s = entry.host_data_factory_into(job.block);
                if (s.ok() && job.block.size() != entry.byte_size)
                {
                    s = Status::error(StatusCode::invalid_argument,
                                      "lazy buffer host data size does not match the declared byte size",
                                      "host_data_factory_into");
                }
                job.status = std::move(s);
            }
            else
            {
                auto produced = entry.host_data_factory();
                if (!produced.ok())
                {
                    job.status = std::move(produced.status);
                    return;
                }
                if (produced.value->size() != entry.byte_size)
                {
                    job.status = Status::error(StatusCode::invalid_argument,
                                               "lazy buffer host data size does not match the declared byte size",
                                               "host_data_factory");
                    return;
                }
                job.block = std::move(*produced.value);
                job.status = Status::success();
            }
        };
        if (job_count > 0u)
        {
            // Producer jobs only: cache hits and duplicate-key copies are not
            // factory invocations and do not consume the inflight block budget.
            luisa::vector<size_t> producers;
            producers.reserve(job_count);
            for (size_t j = 0u; j < job_count; ++j)
            {
                if (jobs[j].is_producer) { producers.push_back(j); }
            }
            const bool have_scheduler = marl::Scheduler::get() != nullptr;
            if (!producers.empty() && have_scheduler && producers.size() > 1u)
            {
                const size_t worker_cap =
                    std::max<size_t>(1u, std::min<size_t>(producers.size(), luisa::fiber::worker_thread_count()));
                // Deterministic batching over consecutive producers whose
                // ACTUAL producing block bytes fit the limit; at least one
                // producer always proceeds (a single oversized block runs alone).
                size_t next = 0u;
                while (next < producers.size())
                {
                    size_t batch_end = next;
                    uint64_t batch_bytes = 0u;
                    const uint64_t limit = _config.factory_inflight_bytes_limit;
                    while (batch_end < producers.size())
                    {
                        const uint64_t bytes = jobs[producers[batch_end]].entry->byte_size;
                        if (batch_end > next && limit != 0u && batch_bytes + bytes > limit) { break; }
                        batch_bytes += bytes;
                        ++batch_end;
                    }
                    const size_t batch_count = batch_end - next;
                    if (batch_count == 1u || worker_cap <= 1u)
                    {
                        for (size_t k = next; k < batch_end; ++k)
                        {
                            produce_job(jobs[producers[k]]);
                        }
                    }
                    else
                    {
                        // Cooperative bounded loop: luisa::fiber::parallel
                        // spawns at most min(batch_count, worker_count) fibers.
                        luisa::fiber::parallel(
                            static_cast<uint32_t>(batch_count),
                            [&](uint32_t b) noexcept { produce_job(jobs[producers[next + b]]); });
                    }
                    next = batch_end;
                }
            }
            else
            {
                for (const size_t j : producers) { produce_job(jobs[j]); }
            }
        }
        size_t first_failure = job_count;
        for (size_t j = 0u; j < job_count; ++j)
        {
            if (!jobs[j].status.ok())
            {
                first_failure = j;
                break;
            }
        }
        if (first_failure == job_count)
        {
            // External claims owned by another thread: resolved AFTER the
            // producer join on the manager thread, so no worker fiber ever
            // waits. The wait blocks on that claim's event (cooperative on
            // fibers, plain block on threads) and re-checks the cache; if the
            // external producer failed without inserting, this job claims the
            // key and produces the bytes itself (serially, on the manager).
            for (auto& job : jobs)
            {
                if (!job.wait_for_external_claim || !job.status.ok()) { continue; }
                auto& entry = *job.entry;
                bool from_cache = false;
                luisa::vector<std::byte> cached_bytes;
                uint64_t token = 0u;
                Status cs = resolve_content_cache_or_claim(
                    entry.content_key, entry.byte_size, from_cache, cached_bytes, token);
                if (!cs.ok())
                {
                    job.status = std::move(cs);
                    break;
                }
                if (from_cache)
                {
                    job.block = std::move(cached_bytes);
                }
                else if (token != 0u)
                {
                    job.is_producer = true;
                    job.claim_token = token;
                    if (entry.host_data_factory_into)
                    {
                        auto block = acquire_factory_host_block(entry.byte_size);
                        luisa::vector_resize(block, static_cast<size_t>(entry.byte_size));
                        job.block = std::move(block);
                    }
                    produce_job(job);
                    if (!job.status.ok()) { break; }
                }
            }
            for (size_t j = 0u; j < job_count; ++j)
            {
                if (!jobs[j].status.ok())
                {
                    first_failure = j;
                    break;
                }
            }
        }
        // Commit phase: if ANY job failed (prepare or produce), recycle every
        // uncommitted block, release + notify every cache inflight claim,
        // leave entries + residency unchanged, and return the error of the
        // lowest stable job index.
        if (first_failure != job_count)
        {
            for (auto& job : jobs)
            {
                if (!job.block.empty()) { recycle_factory_host_block(job.block); }
            }
            for (auto& job : jobs)
            {
                if (job.claim_token != 0u)
                {
                    release_content_cache_claim(job.entry->content_key, job.claim_token);
                    job.claim_token = 0u;
                }
            }
            for (const uint32_t id : unit_ids)
            {
                for (const uint32_t bi : _units[id].buffer_indices)
                {
                    auto& entry = *_entries_by_id[bi];
                    if (!entry.resident) { release_factory_host_data(entry); }
                }
            }
            return jobs[first_failure].status;
        }
        // Success commit on the calling thread: publish producer/hit blocks
        // first, copy in-batch duplicates from their producer's staged block
        // (copy_from always references an earlier stable job), compute tail
        // words, insert cached copies, then release/signal claims so external
        // waiters observe the blob.
        for (auto& job : jobs)
        {
            if (job.copy_from != kNoSource) { continue; }
            job.entry->host_data.swap(job.block);
        }
        for (auto& job : jobs)
        {
            if (job.copy_from == kNoSource) { continue; }
            job.entry->host_data = jobs[job.copy_from].entry->host_data;
        }
        for (auto& job : jobs)
        {
            auto& entry = *job.entry;
            entry.tail_word = 0u;
            if (!entry.host_data.empty() && entry.byte_size % sizeof(uint32_t) != 0u)
            {
                std::memcpy(&entry.tail_word,
                            entry.host_data.data() + (entry.byte_size / sizeof(uint32_t)) * sizeof(uint32_t),
                            entry.byte_size % sizeof(uint32_t));
            }
            if (job.claim_token != 0u)
            {
                {
                    std::lock_guard<std::mutex> lock{_content_cache_mutex};
                    insert_content_cache_locked(entry.content_key, entry.host_data);
                }
                release_content_cache_claim(entry.content_key, job.claim_token);
                job.claim_token = 0u;
            }
        }
    }

    return Status::success();
}

bool ReadOnlyBufferManager::reader_fence_already_completed(uint64_t fence) const noexcept
{
    if (fence == 0u) { return true; }
    if (fence <= _reader_completed_fence) { return true; }
    if (!_reader_event) { return false; }
    const bool done = _reader_event.is_completed(fence);
    if (done)
    {
        _reader_completed_fence = std::max(_reader_completed_fence, fence);
    }
    return done;
}

void ReadOnlyBufferManager::evict_units(luisa::span<const uint32_t> unit_indices) noexcept
{
    if (unit_indices.empty()) { return; }
    // PR-7B reader-fence wait BEFORE unmapping. CUDA's unmap is host-immediate
    // and DX/VK must not reuse a heap that in-flight work may still read, so
    // every dispatched kernel that could read a victim has to have finished.
    //  - any untracked victim -> conservative full-stream synchronize (raw
    //    BufferView callers are not instrumented);
    //  - otherwise wait ONLY on the maximum last-reader fence of the victims,
    //    skipped entirely when that fence has already completed (nonreader
    //    victims have no reader at all).
    bool any_untracked = false;
    bool any_resident_nonreader = false;
    uint64_t max_fence = 0u;
    for (const auto id : unit_indices)
    {
        const auto &u = _units[id];
        if (u.reader_state == ReadOnlyUnitReaderState::untracked)
        {
            any_untracked = true;
            break;
        }
        if (u.reader_state == ReadOnlyUnitReaderState::nonreader && u.resident)
        {
            // Should not happen (a resident unit is either fenced by its
            // map/upload completion or untracked/fenced by its readers); stay
            // conservative if an internal path ever produces this state.
            any_resident_nonreader = true;
        }
        if (u.reader_state == ReadOnlyUnitReaderState::fenced)
        {
            max_fence = std::max(max_fence, u.last_reader_fence);
        }
    }
    if (any_untracked || any_resident_nonreader)
    {
        _stream.synchronize();
        ++_stats.eviction_full_sync_count;
    }
    else if (max_fence != 0u)
    {
        if (!_reader_event || !_stream) [[unlikely]]
        {
            // A tracked fence exists but the timeline handle is gone: fail
            // safe with the old full-stream drain.
            if (_stream) { _stream.synchronize(); }
            ++_stats.eviction_full_sync_count;
        }
        else if (reader_fence_already_completed(max_fence))
        {
            ++_stats.reader_wait_skipped_count;
        }
        else
        {
            // Wait ONLY for the maximum victim fence on the manager reader
            // timeline; a full-stream drain is never needed for fenced units.
            _reader_event.synchronize(max_fence);
            _reader_completed_fence = std::max(_reader_completed_fence, max_fence);
            ++_stats.reader_wait_count;
        }
    }
    SparseCommandList unmaps;
    for (const auto id : unit_indices)
    {
        const auto &u = _units[id];
        LUISA_ASSERT(u.resident, "ReadOnlyBufferManager evicting a non-resident unit");
        for (uint32_t p = 0u; p < u.page_count; ++p)
        {
            const uint64_t start_tile =
                static_cast<uint64_t>(u.first_page + p) * _tiles_per_page;
            unmaps << _arenas[u.arena_index].unmap_tile(static_cast<uint32_t>(start_tile), _tiles_per_page);
            ++_stats.unmap_count;
        }
    }
    // ONE pure-unmap list (never mixed with maps in a single commit). PR-10A:
    // when the dedicated upload stream is active the unmap list is submitted
    // there (after the host-side reader-fence wait above), so it is ordered
    // behind earlier maps/uploads and later map lists on the same stream.
    if (_upload_stream)
    {
        _upload_stream << unmaps.commit();
    }
    else
    {
        _stream << unmaps.commit();
    }
    for (const auto id : unit_indices)
    {
        auto &u = _units[id];
        // The unmap is submitted AFTER the reader-fence wait (or the
        // conservative full-stream synchronize), so every dispatched kernel
        // that could read these pages finished before the unmap and the heaps
        // are safe to recycle into later pure-map lists (on any arena of this
        // device, which are stream-ordered behind this pure-unmap list).
        for (auto& h : u.heaps)
        {
            _free_heaps.push_back(std::move(h));
        }
        u.heaps.clear();
        u.resident = false;
        // Evicted units carry no reader until they are mapped again (a remap
        // marks them nonreader) or a view acquisition marks them untracked.
        u.reader_state = ReadOnlyUnitReaderState::nonreader;
        u.last_reader_fence = 0u;
        for (const auto bi : u.buffer_indices)
        {
            auto& entry    = *_entries_by_id[bi];
            entry.resident = false;
            release_factory_host_data(entry);
        }
        ++_stats.eviction_count;
    }
}

Status ReadOnlyBufferManager::pin(luisa::string_view name) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "pin");
    }
    auto *entry = find_entry(name);
    if (entry == nullptr) [[unlikely]]
    {
        return Status::error(StatusCode::not_found, "unknown buffer name", "name");
    }
    if (!entry->resident)
    {
        const uint32_t unit = entry->unit_index;
        if (auto s = ensure_units_resident(luisa::span<const uint32_t>{&unit, 1u});
            !s.ok()) [[unlikely]]
        {
            return s;
        }
    }
    ++entry->active_pin_count;
    entry->last_access_tick = ++_access_tick;
    ++entry->access_count;
    if (entry->type == ReadOnlyBufferType::Offload)
    {
        // PR-7B: pin() is an ordinary residency acquisition (the caller may
        // dispatch against the resolved view); its unit stays untracked until
        // a wave records a reader fence for it.
        auto &unit = _units[entry->unit_index];
        unit.reader_state = ReadOnlyUnitReaderState::untracked;
        unit.last_reader_fence = 0u;
    }
    return Status::success();
}

Status ReadOnlyBufferManager::unpin(luisa::string_view name) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "unpin");
    }
    auto *entry = find_entry(name);
    if (entry == nullptr) [[unlikely]]
    {
        return Status::error(StatusCode::not_found, "unknown buffer name", "name");
    }
    if (entry->active_pin_count == 0u) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "buffer is not actively pinned", "unpin");
    }
    --entry->active_pin_count;
    return Status::success();
}

ReadOnlyBufferManager::ScopedPin::ScopedPin(ScopedPin &&rhs) noexcept
    : _manager{ rhs._manager }
    , _name{ std::move(rhs._name) }
{
    rhs._manager = nullptr;
}

ReadOnlyBufferManager::ScopedPin &ReadOnlyBufferManager::ScopedPin::operator=(
    ScopedPin&& rhs
) noexcept
{
    if (this != &rhs)
    {
        if (_manager != nullptr) { _manager->unpin(_name); }
        _manager = rhs._manager;
        _name = std::move(rhs._name);
        rhs._manager = nullptr;
    }
    return *this;
}

ReadOnlyBufferManager::ScopedPin::~ScopedPin() noexcept
{
    if (_manager != nullptr) { _manager->unpin(_name); }
}

Result<ReadOnlyBufferManager::ScopedPin> ReadOnlyBufferManager::acquire_pinned(
    luisa::string_view name
) noexcept
{
    if (auto s = pin(name); !s.ok()) [[unlikely]]
    {
        return Result<ScopedPin>::failure(s);
    }
    return Result<ScopedPin>::success(
        ScopedPin{ this, luisa::string(name.data(), name.size()) }
    );
}

Status ReadOnlyBufferManager::set_importance(luisa::string_view name, float importance) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "set_importance");
    }
    auto *entry = find_entry(name);
    if (entry == nullptr) [[unlikely]]
    {
        return Status::error(StatusCode::not_found, "unknown buffer name", "name");
    }
    if (!finite_non_negative(importance)) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "importance must be finite and non-negative", "importance");
    }
    entry->importance = importance;
    return Status::success();
}

Status ReadOnlyBufferManager::set_importance_by_index(uint32_t buffer_index, float importance) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "set_importance_by_index");
    }
    if (buffer_index >= _entries_by_id.size()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "buffer index is out of range", "buffer_index");
    }
    if (!finite_non_negative(importance)) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "importance must be finite and non-negative", "importance");
    }
    _entries_by_id[buffer_index]->importance = importance;
    return Status::success();
}

Status ReadOnlyBufferManager::set_importance_by_index(
    luisa::span<const uint32_t> buffer_indices, luisa::span<const float> importances
) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "set_importance_by_index");
    }
    if (buffer_indices.size() != importances.size()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "buffer index and importance spans must have the same size", "buffer_indices");
    }
    // Validate everything up front so a malformed batch mutates nothing.
    for (size_t i = 0u; i < buffer_indices.size(); ++i)
    {
        if (buffer_indices[i] >= _entries_by_id.size()) [[unlikely]]
        {
            return Status::error(StatusCode::invalid_argument, "buffer index is out of range", "buffer_index");
        }
        if (!finite_non_negative(importances[i])) [[unlikely]]
        {
            return Status::error(StatusCode::invalid_argument, "importance must be finite and non-negative", "importance");
        }
    }
    for (size_t i = 0u; i < buffer_indices.size(); ++i)
    {
        _entries_by_id[buffer_indices[i]]->importance = importances[i];
    }
    return Status::success();
}

Status ReadOnlyBufferManager::evict(luisa::string_view name) noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "evict");
    }
    auto *entry = find_entry(name);
    if (entry == nullptr) [[unlikely]]
    {
        return Status::error(StatusCode::not_found, "unknown buffer name", "name");
    }
    if (entry->type == ReadOnlyBufferType::Persistent) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "persistent buffers cannot be evicted", "evict");
    }
    const auto &u = _units[entry->unit_index];
    if (u.pinned) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "buffer is pinned by its schedule request", "evict");
    }
    if (unit_has_active_pin(u)) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "buffer (or a buffer sharing its pages) is actively pinned", "evict");
    }
    if (!u.resident) { return Status::success(); }
    const uint32_t id = entry->unit_index;
    evict_units(luisa::span<const uint32_t>{&id, 1u});
    return Status::success();
}

Status ReadOnlyBufferManager::evict_all_unpinned() noexcept
{
    if (!valid()) [[unlikely]]
    {
        return Status::error(StatusCode::invalid_argument, "no schedule is active on this manager", "evict_all_unpinned");
    }
    luisa::vector<uint32_t> victims;
    for (const auto& u : _units)
    {
        if (u.resident && !u.pinned && !unit_has_active_pin(u))
        {
            victims.push_back(u.unit_index);
        }
    }
    evict_units(victims);
    return Status::success();
}

void ReadOnlyBufferManager::trim_free_heaps() noexcept
{
    if (_free_heaps.empty()) { return; }
    if (!_stream) [[unlikely]]
    {
        // Unreachable by construction (heaps require a device); stay safe.
        _free_heaps.clear();
        return;
    }
    // The heaps are unmapped and idle, but their unmap may still be in flight
    // on the stream: retire the handles through a completion callback so
    // destruction happens only after all prior stream work.
    if (_upload_stream) {
        // Async evictions submit their pure-unmap lists on the upload stream.
        // Do not let the main-stream retirement callback destroy heaps before
        // that independent stream has finished the corresponding unmaps.
        _upload_stream.synchronize();
    }
    auto retired = std::move(_free_heaps);
    _free_heaps.clear();
    CommandList retire = CommandList::create(0u, 1u);
    retire.add_callback([heaps = std::move(retired)]() mutable noexcept {
        heaps.clear();// heap destruction, deferred to stream completion
    });
    _stream << retire.commit();
}

void ReadOnlyBufferManager::reset() noexcept
{
    const bool has_state = !_persistent_arenas.empty() || !_arenas.empty() || !_units.empty() ||
                           !_buffers.empty() || !_free_heaps.empty() ||
                           !_factory_block_pool.empty() || _entries_by_id.size() != 0u;
    if (!has_state)
    {
        clear_bookkeeping();
        return;
    }
    if (_stream)
    {
        // Drain every in-flight dispatch that may still read resident pages
        // BEFORE the host-immediate unmap path. PR-10A teardown ordering:
        // synchronize the main stream FIRST (it waits on any ready-event waits
        // recorded there), then the upload stream (whose unmap/map lists are
        // ordered behind its own work); this order cannot deadlock because no
        // stream waits on an event the other signals after the other's wait.
        _stream.synchronize();
        if (_upload_stream) { _upload_stream.synchronize(); }
        SparseCommandList unmaps;
        for (const auto& u : _units)
        {
            if (!u.resident) { continue; }
            for (uint32_t p = 0u; p < u.page_count; ++p)
            {
                const uint64_t start_tile =
                    static_cast<uint64_t>(u.first_page + p) * _tiles_per_page;
                unmaps << _arenas[u.arena_index].unmap_tile(
                    static_cast<uint32_t>(start_tile), _tiles_per_page
                );
            }
        }
        if (!unmaps.empty())
        {
            if (_upload_stream) { _upload_stream << unmaps.commit(); }
            else { _stream << unmaps.commit(); }
        }
        // The unmaps above are submitted AFTER the initial two-stream drain.
        // Drain the upload stream again before its heaps/arenas can be retired
        // by the main-stream callback and before clear_bookkeeping() drops the
        // upload stream handle itself.
        if (_upload_stream) { _upload_stream.synchronize(); }
    }
    // Retire ALL heap handles FIRST and the arenas (sparse + dense persistent)
    // SECOND through a completion callback (never capturing `this`), then
    // finish teardown deterministically. No callback submits or synchronizes.
    luisa::vector<compute::SparseBufferHeap> retired;
    for (auto& u : _units)
    {
        for (auto& h : u.heaps)
        {
            retired.push_back(std::move(h));
        }
        u.heaps.clear();
    }
    for (auto& h : _free_heaps)
    {
        retired.push_back(std::move(h));
    }
    _free_heaps.clear();
    auto arenas = std::move(_arenas);
    auto persistent_arenas = std::move(_persistent_arenas);
    if (_stream && (!retired.empty() || !arenas.empty() || !persistent_arenas.empty()))
    {
        CommandList retire = CommandList::create(0u, 1u);
        retire.add_callback([heaps = std::move(retired),
                             arenas = std::move(arenas),
                             persistent_arenas = std::move(persistent_arenas)]() mutable noexcept {
            heaps.clear();// destroy the heaps first, then release the arenas
            arenas.clear();
            persistent_arenas.clear();
        });
        _stream << retire.commit() << compute::synchronize();
    }
    // Unreachable-by-construction fallback when there is no stream: destroy
    // in the same order (heaps first, arenas second).
    retired.clear();
    arenas.clear();
    persistent_arenas.clear();
    clear_bookkeeping();
}

void ReadOnlyBufferManager::clear_bookkeeping() noexcept
{
    // reset() drains the stream BEFORE calling this, so any detached-upload
    // callback belonging to this schedule has already run; install a fresh
    // zeroed state and drop the old shared_ptr so a late callback from an old
    // schedule can only touch its own state.
    _host_accounting = luisa::make_shared<HostAccounting>();
    _buffers.clear();
    _entries_by_id.clear();
    _units.clear();
    _persistent_arenas.clear();
    _arenas.clear();
    _free_heaps.clear();
    clear_factory_host_block_pool();
    {
        // Signal every outstanding single-flight claim before dropping the
        // markers so an external waiter blocked on a claim event can never
        // hang across a reset()/reschedule.
        luisa::vector<marl::Event> outstanding;
        {
            std::lock_guard<std::mutex> lock{_content_cache_mutex};
            outstanding.reserve(_content_cache_inflight.size());
            for (auto& kv : _content_cache_inflight)
            {
                outstanding.push_back(kv.second.event);
            }
            _content_cache_inflight.clear();
            _content_cache.clear();
            _content_cache_bytes = 0u;
            _content_cache_tick = 0u;
            _content_cache_claim_seq = 0u;
        }
        for (auto& ev : outstanding) { ev.signal(); }
    }
    _config = ReadOnlyBufferScheduleConfig{};
    _stats = ReadOnlyBufferStats{};
    _tile_size_bytes = 0u;
    _page_size_bytes = 0u;
    _tiles_per_page = 0u;
    _max_physical_pages = 0u;
    _persistent_buffer_count = 0u;
    _persistent_bytes = 0u;
    _access_tick = 0u;
    // The reader timeline is released BEFORE the stream/device handles are
    // dropped; reset() already drained the stream so the event destructor's
    // final wait completes immediately.
    _reader_event = compute::Event{};
    _reader_fence = 0u;
    _reader_completed_fence = 0u;
    _upload_ready_event = compute::Event{};
    _upload_ready_fence = 0u;
    _upload_active = false;
    _upload_stream = compute::Stream{};
    _device = compute::Device{};
    _stream = compute::Stream{};
}

bool ReadOnlyBufferManager::contains(luisa::string_view name) const noexcept
{
    return find_entry(name) != nullptr;
}

bool ReadOnlyBufferManager::is_resident(luisa::string_view name) const noexcept
{
    const auto *entry = find_entry(name);
    return entry != nullptr && entry->resident;
}

Result<ReadOnlyBufferInfo> ReadOnlyBufferManager::buffer_info(
    luisa::string_view name
) const noexcept
{
    const auto *entry = find_entry(name);
    if (entry == nullptr) [[unlikely]]
    {
        return Result<ReadOnlyBufferInfo>::failure(
            Status::error(StatusCode::not_found, "unknown buffer name", "name")
        );
    }
    ReadOnlyBufferInfo info;
    info.buffer_index = entry->buffer_index;
    info.type = entry->type;
    info.unit_index = entry->unit_index;
    info.arena_index = entry->arena_index;
    info.byte_offset_in_arena = entry->byte_offset_in_arena;
    info.byte_size = entry->byte_size;
    info.word_count = entry->word_count;
    info.importance = entry->importance;
    info.expected_access_frequency = entry->expected_access_frequency;
    info.active_pin_count = entry->active_pin_count;
    info.access_count = entry->access_count;
    info.last_access_tick = entry->last_access_tick;
    info.pinned = entry->pinned;
    info.resident = entry->resident;
    return Result<ReadOnlyBufferInfo>::success(info);
}

Result<luisa::span<const std::byte>> ReadOnlyBufferManager::host_data(
    luisa::string_view name
) const noexcept
{
    const auto *entry = find_entry(name);
    if (entry == nullptr) [[unlikely]]
    {
        return Result<luisa::span<const std::byte>>::failure(
            Status::error(StatusCode::not_found, "unknown buffer name", "name")
        );
    }
    if (entry->type == ReadOnlyBufferType::Persistent) [[unlikely]]
    {
        return Result<luisa::span<const std::byte>>::failure(
            Status::error(StatusCode::unsupported, "persistent buffers do not retain a host copy", "host_data")
        );
    }
    if (entry->factory_backed && entry->host_data.empty()) [[unlikely]]
    {
        return Result<luisa::span<const std::byte>>::failure(
            Status::error(StatusCode::not_found, "lazy buffer host data is only materialized while resident", "host_data")
        );
    }
    return Result<luisa::span<const std::byte>>::success(
        luisa::span<const std::byte>{ entry->host_data.data(), entry->host_data.size() }
    );
}

ReadOnlyBufferStats ReadOnlyBufferManager::stats() const noexcept
{
    ReadOnlyBufferStats s = _stats;
    s.tile_size_bytes = _tile_size_bytes;
    s.page_size_bytes = _page_size_bytes;
    s.max_physical_pages = _max_physical_pages;
    s.persistent_arena_count = static_cast<uint32_t>(_persistent_arenas.size());
    s.arena_count = static_cast<uint32_t>(_arenas.size());
    s.buffer_count = static_cast<uint32_t>(_entries_by_id.size());
    s.persistent_buffer_count = _persistent_buffer_count;
    s.unit_count = static_cast<uint32_t>(_units.size());
    s.free_heap_count = static_cast<uint32_t>(_free_heaps.size());
    s.factory_pool_block_count = static_cast<uint32_t>(_factory_block_pool.size());
    s.factory_pool_bytes = _factory_block_pool_bytes;
    s.persistent_bytes = _persistent_bytes;
    s.access_tick = _access_tick;
    // Retained-host gauge is derived from the entries themselves (summing only
    // Offload host payloads) instead of increment/decrement pairs: eager and
    // factory-backed Offload entries both own host_data while materialized;
    // file-slice entries own nothing until a host payload exists.
    uint64_t offload_payload_bytes = 0u;
    for (const auto* entry : _entries_by_id)
    {
        s.logical_bytes += entry->byte_size;
        if (entry->resident) { ++s.resident_buffer_count; }
        if (entry->type == ReadOnlyBufferType::Offload)
        {
            offload_payload_bytes += entry->host_data.size();
        }
        if (entry->factory_backed && entry->resident)
        {
            s.lazy_host_bytes += entry->host_data.size();
        }
    }
    const uint64_t inflight = _host_accounting ? _host_accounting->inflight_factory_bytes.load(std::memory_order_relaxed) : 0u;
    s.host_inflight_factory_bytes = inflight;
    s.content_cache_bytes = _content_cache_bytes;
    s.host_retained_offload_bytes = offload_payload_bytes + _factory_block_pool_bytes + inflight + _content_cache_bytes;
    for (const auto& u : _units)
    {
        if (u.resident)
        {
            ++s.resident_unit_count;
            s.resident_pages += u.page_count;
        }
    }
    s.resident_bytes = s.persistent_bytes + static_cast<uint64_t>(s.resident_pages) * _page_size_bytes;
    return s;
}

double ReadOnlyBufferManager::effective_importance(const BufferEntry& entry) const noexcept
{
    return static_cast<double>(entry.importance) *
           (1.0 + static_cast<double>(_config.frequency_boost) *
                      std::log2(1.0 + static_cast<double>(entry.access_count)));
}

bool ReadOnlyBufferManager::unit_has_active_pin(const AllocationUnit& unit) const noexcept
{
    for (const auto bi : unit.buffer_indices)
    {
        if (_entries_by_id[bi]->active_pin_count > 0u) { return true; }
    }
    return false;
}

ReadOnlyBufferManager::BufferEntry *ReadOnlyBufferManager::find_entry(
    luisa::string_view name
) const noexcept
{
    auto index = _buffers.find(name);
    if (!index) { return nullptr; }
    return &index.value();
}

}// namespace luisa::inference
