// Host-only tests for src/qwen/qwen/read_only_buffer_manager.h -- the pure
// planner (plan_read_only_buffers) and the eviction scorer
// (select_eviction_victims). No device, no backend, no exceptions.
//
// Covers:
// - config validation: tile size, zero budget, budget below one page,
//   non-multiple page_bytes_hint, zero arena budget, bad weights, bad
//   frequency boost, bad preallocate ratio;
// - input validation: zero size, NaN/negative importance, non-power-of-two
//   and oversized alignment, alignment the page geometry cannot honor;
// - fail-closed budgets: a single buffer over the budget, pinned pages over
//   the budget, zero purchasable pages;
// - page geometry: the 2 MiB floor with hint 0, exact hint multiples,
//   tiles_per_page derivation;
// - sub-page packing: best-fit-decreasing into 1-page bins, (pinned,
//   group_id) group separation, alignment-respecting offsets, packing
//   disabled, exclusive multi-page units;
// - multi-arena sharding, including one unit larger than the arena budget;
// - heuristic pre-allocation: pinned always selected, value-density order,
//   budget ratio 0 selecting only pinned, multi-page density trade-offs;
// - eviction scoring: pure LRU, pure importance with LRU tie-break, combined
//   scoring, scale invariance, multi-page eviction, out_of_memory and
//   invalid-weight failures.
#include "ut/ut.hpp"

#include <cmath>
#include <limits>

#include "inference/common/read_only_buffer_manager.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

constexpr uint32_t kTile = 4096u;      // fake backend tile: 4 KiB
constexpr uint64_t kPage = 4096u;      // page hint == tile: one tile per page
constexpr uint64_t kMiB = 1024ull * 1024ull;

ReadOnlyBufferPlanInput make_input(uint64_t bytes, float importance = 1.0f,
                                   uint32_t freq = 1u, uint32_t alignment = 256u,
                                   uint32_t group = 0u, bool pinned = false,
                                   ReadOnlyBufferType type = ReadOnlyBufferType::Offload) {
    ReadOnlyBufferPlanInput in;
    in.byte_size = bytes;
    in.type = type;
    in.importance = importance;
    in.expected_access_frequency = freq;
    in.alignment = alignment;
    in.group_id = group;
    in.pinned = pinned;
    return in;
}

ReadOnlyBufferPlanInput make_persistent(uint64_t bytes, uint32_t alignment = 256u) {
    return make_input(bytes, 1.0f, 1u, alignment, 0u, false, ReadOnlyBufferType::Persistent);
}

ReadOnlyBufferScheduleConfig make_config(uint64_t reserved, uint64_t page_hint = kPage) {
    ReadOnlyBufferScheduleConfig c;
    c.max_reserved_bytes = reserved;
    c.page_bytes_hint = page_hint;
    return c;
}

auto plan(luisa::span<const ReadOnlyBufferPlanInput> inputs,
          const ReadOnlyBufferScheduleConfig &cfg, uint32_t tile = kTile) {
    return plan_read_only_buffers(inputs, tile, cfg);
}

// ---------------------------------------------------------------------------
// Config validation
// ---------------------------------------------------------------------------
void test_config_validation() {
    const ReadOnlyBufferPlanInput inputs[] = {make_input(1024u)};
    const auto base = make_config(16u * kPage);
    expect(plan(inputs, base, 0u).status.code == StatusCode::invalid_argument);
    expect(plan(inputs, base, 6u).status.code == StatusCode::invalid_argument);// not word-multiple
    {
        auto c = base;
        c.max_reserved_bytes = 0u;
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.page_bytes_hint = 6000u;// not a tile multiple
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.max_arena_bytes = 0u;
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.lru_weight = 0.0f;
        c.importance_weight = 0.0f;
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.lru_weight = -0.5f;
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.importance_weight = std::numeric_limits<float>::quiet_NaN();
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.frequency_boost = -1.0f;
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.frequency_boost = std::numeric_limits<float>::infinity();
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.preallocate_budget_ratio = -0.01f;
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.preallocate_budget_ratio = 1.01f;
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    {
        auto c = base;
        c.preallocate_budget_ratio = std::numeric_limits<float>::quiet_NaN();
        expect(plan(inputs, c).status.code == StatusCode::invalid_argument);
    }
    // A budget that buys zero pages is out_of_memory, not invalid_argument.
    expect(plan(inputs, make_config(kPage - 1u)).status.code == StatusCode::out_of_memory);
}

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------
void test_input_validation() {
    const auto cfg = make_config(16u * kPage);
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(0u)};
        expect(plan(in, cfg).status.code == StatusCode::invalid_argument);
    }
    {
        const ReadOnlyBufferPlanInput in[] = {
            make_input(128u, std::numeric_limits<float>::quiet_NaN())};
        expect(plan(in, cfg).status.code == StatusCode::invalid_argument);
    }
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(128u, -1.0f)};
        expect(plan(in, cfg).status.code == StatusCode::invalid_argument);
    }
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(128u, 1.0f, 1u, 3u)};
        expect(plan(in, cfg).status.code == StatusCode::invalid_argument);// not pow2
    }
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(128u, 1.0f, 1u, 2u * kPage)};
        expect(plan(in, cfg).status.code == StatusCode::invalid_argument);// > page
    }
    // alignment == 0 (the 256 B default) and alignment == page are both legal.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(128u, 1.0f, 1u, 0u),
                                              make_input(128u, 1.0f, 1u, kPage)};
        expect(plan(in, cfg).ok());
    }
    // A page size that is not a multiple of the alignment cannot honor it.
    {
        auto c = make_config(16u * kPage, 3u * kPage);// page 12288, not 8192-aligned
        const ReadOnlyBufferPlanInput in[] = {make_input(128u, 1.0f, 1u, 8192u)};
        expect(plan(in, c).status.code == StatusCode::invalid_argument);
    }
    // One buffer needing more pages than the whole budget.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(2u * kPage)};
        expect(plan(in, make_config(kPage)).status.code == StatusCode::out_of_memory);
    }
    // Pinned pages over the budget.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(kPage, 1.0f, 1u, 256u, 0u, true),
                                              make_input(kPage, 1.0f, 1u, 256u, 0u, true)};
        expect(plan(in, make_config(kPage)).status.code == StatusCode::out_of_memory);
    }
}

// ---------------------------------------------------------------------------
// Page geometry
// ---------------------------------------------------------------------------
void test_page_geometry() {
    // hint == 0: the 2 MiB floor applies and the page is a whole tile count.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(100u)};
        auto r = plan(in, make_config(4u * kMiB, 0u), 65536u);
        expect(r.ok());
        expect(r.value->page_size_bytes == 2u * 1024u * 1024u);
        expect(r.value->tiles_per_page == (2u * 1024u * 1024u) / 65536u);
        expect(r.value->max_physical_pages == 2u);
        expect(r.value->tile_size_bytes == 65536u);
    }
    // hint == tile: one tile per page.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(100u)};
        auto r = plan(in, make_config(4u * kPage));
        expect(r.ok());
        expect(r.value->page_size_bytes == kPage);
        expect(r.value->tiles_per_page == 1u);
        expect(r.value->max_physical_pages == 4u);
    }
    // hint == 3 tiles.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(100u)};
        auto r = plan(in, make_config(6u * kPage, 3u * kPage));
        expect(r.ok());
        expect(r.value->page_size_bytes == 3u * kPage);
        expect(r.value->tiles_per_page == 3u);
        expect(r.value->max_physical_pages == 2u);
    }
}

// ---------------------------------------------------------------------------
// Exclusive units and sub-page packing
// ---------------------------------------------------------------------------
void test_packing() {
    // Four 1000 B buffers pack into ONE 1-page bin at aligned offsets.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(1000u), make_input(1000u),
                                              make_input(1000u), make_input(1000u)};
        auto r = plan(in, make_config(16u * kPage));
        expect(r.ok());
        expect(r.value->units.size() == 1u);
        expect(r.value->placements.size() == 4u);
        const uint64_t want_offsets[4] = {0u, 1024u, 2048u, 3072u};
        for (uint32_t i = 0; i < 4u; ++i) {
            expect(r.value->placements[i].byte_offset_in_arena == want_offsets[i]);
            expect(r.value->placements[i].padded_word_count == 250u);
            expect(r.value->placements[i].page_count == 1u);
            expect(r.value->placements[i].arena_index == 0u);
        }
        expect(r.value->total_virtual_pages == 1u);
    }
    // Best-fit decreasing: 3000, 2000, 1500 -> [3000], [2000, 1500].
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(3000u), make_input(2000u),
                                              make_input(1500u)};
        auto r = plan(in, make_config(16u * kPage));
        expect(r.ok());
        expect(r.value->units.size() == 2u);
        expect(r.value->placements[0].unit_index != r.value->placements[1].unit_index);
        expect(r.value->placements[1].unit_index == r.value->placements[2].unit_index);
        // The second bin lives at first_page 1: base 4096 + intra-unit offset.
        expect(r.value->placements[1].first_page == 1u);
        expect(r.value->placements[1].byte_offset_in_arena == kPage);
        expect(r.value->placements[2].byte_offset_in_arena == kPage + 2048u);// align_up(2000, 256)
    }
    // pinned and group_id separate the bins.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(1000u, 1.0f, 1u, 256u, 0u, true),
                                              make_input(1000u)};
        auto r = plan(in, make_config(16u * kPage));
        expect(r.ok());
        expect(r.value->units.size() == 2u);
    }
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(1000u, 1.0f, 1u, 256u, 0u),
                                              make_input(1000u, 1.0f, 1u, 256u, 1u)};
        auto r = plan(in, make_config(16u * kPage));
        expect(r.ok());
        expect(r.value->units.size() == 2u);
    }
    // Packing disabled: every small buffer gets its own page.
    {
        auto c = make_config(16u * kPage);
        c.pack_small_buffers = false;
        const ReadOnlyBufferPlanInput in[] = {make_input(1000u), make_input(1000u)};
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->units.size() == 2u);
        expect(r.value->units[0].page_count == 1u);
        expect(r.value->units[1].page_count == 1u);
    }
    // An over-page buffer is exclusive and page-rounded.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(5000u)};
        auto r = plan(in, make_config(16u * kPage));
        expect(r.ok());
        expect(r.value->units.size() == 1u);
        expect(r.value->units[0].page_count == 2u);
        expect(r.value->placements[0].byte_size == 5000u);
        expect(r.value->placements[0].padded_word_count == 1250u);
    }
    // Alignment shifts the packed offsets.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(100u, 1.0f, 1u, 512u),
                                              make_input(100u, 1.0f, 1u, 512u)};
        auto r = plan(in, make_config(16u * kPage));
        expect(r.ok());
        expect(r.value->units.size() == 1u);
        expect(r.value->placements[0].byte_offset_in_arena == 0u);
        expect(r.value->placements[1].byte_offset_in_arena == 512u);
    }
    // Sort inside a group: importance desc, then size desc, then index asc.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(100u, 1.0f), make_input(200u, 5.0f),
                                              make_input(300u, 1.0f)};
        auto r = plan(in, make_config(16u * kPage));
        expect(r.ok());
        expect(r.value->units.size() == 1u);
        // Order: idx1 (imp 5), idx2 (300 B), idx0 (100 B).
        expect(r.value->placements[1].byte_offset_in_arena == 0u);
        expect(r.value->placements[2].byte_offset_in_arena == 256u);
        expect(r.value->placements[0].byte_offset_in_arena == 768u);// align_up(256 + 300, 256)
    }
}

// ---------------------------------------------------------------------------
// Multi-arena sharding
// ---------------------------------------------------------------------------
void test_multi_arena() {
    // Five 1-page units over arenas of two pages -> arenas [2, 2, 1].
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(kPage), make_input(kPage),
                                              make_input(kPage), make_input(kPage),
                                              make_input(kPage)};
        auto c = make_config(16u * kPage);
        c.max_arena_bytes = 2u * kPage;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->arenas.size() == 3u);
        expect(r.value->arenas[0].total_pages == 2u);
        expect(r.value->arenas[1].total_pages == 2u);
        expect(r.value->arenas[2].total_pages == 1u);
        expect(r.value->arenas[0].total_bytes == 2u * kPage);
        expect(r.value->arenas[0].total_tiles == 2u);
        expect(r.value->total_virtual_pages == 5u);
        expect(r.value->placements[0].arena_index == 0u);
        expect(r.value->placements[0].first_page == 0u);
        expect(r.value->placements[1].arena_index == 0u);
        expect(r.value->placements[1].first_page == 1u);
        expect(r.value->placements[1].byte_offset_in_arena == kPage);
        expect(r.value->placements[2].arena_index == 1u);
        expect(r.value->placements[2].first_page == 0u);
        expect(r.value->placements[4].arena_index == 2u);
        expect(r.value->placements[4].first_page == 0u);
    }
    // A single unit larger than the arena budget gets its own oversized arena.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(2u * kPage), make_input(kPage)};
        auto c = make_config(16u * kPage);
        c.max_arena_bytes = kPage;// one page per arena
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->arenas.size() == 2u);
        expect(r.value->arenas[0].total_pages == 2u);
        expect(r.value->arenas[1].total_pages == 1u);
        expect(r.value->placements[0].first_page == 0u);
        expect(r.value->placements[0].arena_index == 0u);
        expect(r.value->placements[1].arena_index == 1u);
    }
}

// ---------------------------------------------------------------------------
// Heuristic pre-allocation
// ---------------------------------------------------------------------------
void test_preallocation() {
    // Budget 2 of 4 pages: the two highest value densities win.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(kPage, 10.0f), make_input(kPage, 5.0f),
                                              make_input(kPage, 1.0f), make_input(kPage, 0.5f)};
        auto c = make_config(4u * kPage);
        c.preallocate_budget_ratio = 0.5f;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->preallocated_pages == 2u);
        expect(r.value->preallocated_buffers == 2u);
        expect(r.value->placements[0].preallocated);
        expect(r.value->placements[1].preallocated);
        expect(!r.value->placements[2].preallocated);
        expect(!r.value->placements[3].preallocated);
    }
    // Pinned units are always selected, even at ratio 0.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(kPage, 10.0f),
                                              make_input(kPage, 0.5f, 1u, 256u, 0u, true)};
        auto c = make_config(4u * kPage);
        c.preallocate_budget_ratio = 0.0f;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->preallocated_pages == 1u);
        expect(!r.value->placements[0].preallocated);
        expect(r.value->placements[1].preallocated);
    }
    // Ratio 0 with no pinned units pre-allocates nothing.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(kPage, 10.0f)};
        auto c = make_config(4u * kPage);
        c.preallocate_budget_ratio = 0.0f;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->preallocated_pages == 0u);
        expect(r.value->preallocated_buffers == 0u);
    }
    // Ratio 1 pre-allocates everything that fits.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(kPage, 10.0f), make_input(kPage, 5.0f),
                                              make_input(kPage, 1.0f), make_input(kPage, 0.5f)};
        auto c = make_config(4u * kPage);
        c.preallocate_budget_ratio = 1.0f;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->preallocated_pages == 4u);
        expect(r.value->preallocated_buffers == 4u);
    }
    // Access frequency raises the value density.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(kPage, 1.0f, 100u),
                                              make_input(kPage, 1.0f, 0u)};
        auto c = make_config(kPage);
        c.preallocate_budget_ratio = 1.0f;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->preallocated_pages == 1u);
        expect(r.value->placements[0].preallocated);
        expect(!r.value->placements[1].preallocated);
    }
    // Multi-page units compete by density: a 2-page imp-3 unit loses to a
    // 1-page imp-2 unit when only two pages are budgeted.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(2u * kPage, 3.0f),
                                              make_input(kPage, 2.0f)};
        auto c = make_config(2u * kPage);
        c.preallocate_budget_ratio = 1.0f;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->preallocated_pages == 1u);
        expect(!r.value->placements[0].preallocated);
        expect(r.value->placements[1].preallocated);
    }
}

// ---------------------------------------------------------------------------
// PR-9A planner policy: balanced_groups + dynamic reserve + min_dynamic_pages
// ---------------------------------------------------------------------------
void test_planner_balanced_groups() {
    // 4 groups, 4 one-page units each, budget 8 pages: round-robin gives every
    // group 2 pages even though group 0 has the highest importance (the global
    // value-density policy would give group 0 all 4 pages).
    {
        ReadOnlyBufferPlanInput in[16];
        for (uint32_t g = 0u; g < 4u; ++g) {
            for (uint32_t e = 0u; e < 4u; ++e) {
                const float imp = g == 0u ? 100.0f - static_cast<float>(e) * 0.1f
                                          : 1.0f + static_cast<float>(g) * 0.1f;
                in[g * 4u + e] = make_input(kPage, imp, 1u, 256u, g, false);
            }
        }
        auto c = make_config(8u * kPage);
        c.planner_policy = ReadOnlyBufferPlannerPolicy::balanced_groups;
        c.preallocate_budget_ratio = 1.0f;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->preallocated_pages == 8u);
        for (uint32_t g = 0u; g < 4u; ++g) {
            uint32_t pages = 0u;
            for (uint32_t e = 0u; e < 4u; ++e) {
                if (r.value->placements[g * 4u + e].preallocated) { ++pages; }
            }
            expect(pages == 2u);
        }
        // The default policy is unchanged: group 0 (importance 100) takes all 4
        // pages of its own, then the remaining 4 pages go to the highest of the
        // other groups (group 3).
        auto c_default = make_config(8u * kPage);
        c_default.preallocate_budget_ratio = 1.0f;
        auto rd = plan(in, c_default);
        expect(rd.ok());
        expect(rd.value->preallocated_pages == 8u);
        uint32_t g0 = 0u;
        for (uint32_t e = 0u; e < 4u; ++e) {
            if (rd.value->placements[e].preallocated) { ++g0; }
        }
        expect(g0 == 4u);
    }
    // Unequal group sizes / multi-page units: whole units are never split and
    // the round-robin finishes with density assignment for leftover pages.
    {
        ReadOnlyBufferPlanInput in[] = {
            make_input(kPage, 1.0f, 1u, 256u, 0u, false),
            make_input(3u * kPage, 1.0f, 1u, 256u, 0u, false),// 3 pages, group 0
            make_input(kPage, 1.0f, 1u, 256u, 1u, false),
            make_input(kPage, 1.0f, 1u, 256u, 2u, false),
        };
        auto c = make_config(4u * kPage);
        c.planner_policy = ReadOnlyBufferPlannerPolicy::balanced_groups;
        c.preallocate_budget_ratio = 1.0f;
        auto r = plan(in, c);
        expect(r.ok());
        // Round 1: group 0 picks unit 0 (1 page), group 1 picks unit 2 (1 page),
        // group 2 picks unit 3 (1 page); remaining 1 page; group 1/2 exhausted,
        // group 0's next unit is 3 pages (does not fit) -> density fallback finds
        // nothing -> 3 preallocated pages total (no split of unit 1).
        expect(r.value->preallocated_pages == 3u);
        expect(r.value->placements[0].preallocated);
        expect(!r.value->placements[1].preallocated);
        expect(r.value->placements[2].preallocated);
        expect(r.value->placements[3].preallocated);
    }
    // Dynamic reserve: ratio 0.25 on 8 non-pinned pages leaves 2 pages outside
    // static preallocation, so only 6 are preallocated even at budget ratio 1.
    {
        ReadOnlyBufferPlanInput in[8];
        for (uint32_t i = 0u; i < 8u; ++i) { in[i] = make_input(kPage, 1.0f + static_cast<float>(i)); }
        auto c = make_config(8u * kPage);
        c.planner_policy = ReadOnlyBufferPlannerPolicy::balanced_groups;
        c.preallocate_budget_ratio = 1.0f;
        c.dynamic_reserve_ratio = 0.25f;
        auto r = plan(in, c);
        expect(r.ok());
expect(r.value->preallocated_pages == 6u);
 }
 // The preallocation and dynamic-reserve ratios compose on the non-pinned
 // budget exactly once (100 * 0.5 * 0.75 = 37 whole pages), independently of
 // the four-page minimum wave reserve.
 {
 ReadOnlyBufferPlanInput in[100];
 for (uint32_t i = 0u; i < 100u; ++i) { in[i] = make_input(kPage, 1.0f); }
 auto c = make_config(100u * kPage);
 c.planner_policy = ReadOnlyBufferPlannerPolicy::balanced_groups;
 c.preallocate_budget_ratio = 0.5f;
 c.dynamic_reserve_ratio = 0.25f;
 c.min_dynamic_pages = 4u;
 auto r = plan(in, c);
 expect(r.ok());
 expect(r.value->preallocated_pages == 37u);
 c.dynamic_reserve_ratio = 0.0f;
 c.preallocate_budget_ratio = 1.0f;
 c.min_dynamic_pages = 30u;
 r = plan(in, c);
 expect(r.ok());
 expect(r.value->preallocated_pages == 70u);
 }
 // min_dynamic_pages: keeps at least one maximum wave of pages outside
    // static preallocation and fails closed when pinned + wave cannot fit.
    {
        ReadOnlyBufferPlanInput in[8];
        for (uint32_t i = 0u; i < 8u; ++i) { in[i] = make_input(kPage, 1.0f); }
        auto c = make_config(8u * kPage);
        c.planner_policy = ReadOnlyBufferPlannerPolicy::balanced_groups;
        c.preallocate_budget_ratio = 1.0f;
        c.min_dynamic_pages = 3u;
        auto r = plan(in, c);
        expect(r.ok());
        expect(r.value->preallocated_pages == 5u);
        // Pinned 6 pages + min_dynamic 3 pages > 8-page budget -> out_of_memory.
        ReadOnlyBufferPlanInput pinned_in[8];
        for (uint32_t i = 0u; i < 8u; ++i) {
            pinned_in[i] = make_input(kPage, 1.0f, 1u, 256u, 0u, i < 6u);
        }
        c.min_dynamic_pages = 3u;
        auto bad = plan(pinned_in, c);
        expect(!bad.ok() && bad.status.code == StatusCode::out_of_memory &&
               bad.status.detail == "min_dynamic_pages");
    }
    // Invalid policy / reserve values fail closed.
    {
        const ReadOnlyBufferPlanInput in[] = {make_input(kPage)};
        auto c = make_config(4u * kPage);
        c.dynamic_reserve_ratio = -0.1f;
        expect(plan(in, c).status.code == StatusCode::invalid_argument);
        c.dynamic_reserve_ratio = 1.1f;
        expect(plan(in, c).status.code == StatusCode::invalid_argument);
        c.dynamic_reserve_ratio = std::numeric_limits<float>::quiet_NaN();
        expect(plan(in, c).status.code == StatusCode::invalid_argument);
        c.dynamic_reserve_ratio = 0.0f;
        c.planner_policy = static_cast<ReadOnlyBufferPlannerPolicy>(7u);
        expect(plan(in, c).status.code == StatusCode::invalid_argument);
    }
    // Deterministic: identical inputs produce identical plans.
    {
        ReadOnlyBufferPlanInput in[6];
        for (uint32_t i = 0u; i < 6u; ++i) {
            in[i] = make_input(kPage, 1.0f, 1u, 256u, i % 3u, false);
        }
        auto c = make_config(6u * kPage);
        c.planner_policy = ReadOnlyBufferPlannerPolicy::balanced_groups;
        c.preallocate_budget_ratio = 0.5f;
        auto a = plan(in, c);
        auto b = plan(in, c);
        expect(a.ok() && b.ok());
        expect(a.value->preallocated_pages == b.value->preallocated_pages);
        for (uint32_t i = 0u; i < 6u; ++i) {
            expect(a.value->placements[i].preallocated == b.value->placements[i].preallocated);
        }
    }
}

// ---------------------------------------------------------------------------
// Eviction scoring
// ---------------------------------------------------------------------------
EvictionCandidate cand(uint32_t unit, uint32_t pages, uint64_t tick, double imp) {
    EvictionCandidate c;
    c.unit_index = unit;
    c.page_count = pages;
    c.last_access_tick = tick;
    c.effective_importance = imp;
    return c;
}

void test_eviction_scoring() {
    // pages_needed == 0 succeeds with an empty selection.
    {
        const EvictionCandidate cs[] = {cand(0u, 1u, 0u, 1.0)};
        auto r = select_eviction_victims(cs, 0u, 1.0f, 0.0f);
        expect(r.ok());
        expect(r.value->empty());
    }
    // Invalid weights.
    {
        const EvictionCandidate cs[] = {cand(0u, 1u, 0u, 1.0)};
        expect(select_eviction_victims(cs, 1u, -1.0f, 0.0f).status.code ==
               StatusCode::invalid_argument);
        expect(select_eviction_victims(cs, 1u, 0.0f, 0.0f).status.code ==
               StatusCode::invalid_argument);
        expect(select_eviction_victims(cs, 1u, std::numeric_limits<float>::quiet_NaN(), 1.0f)
                   .status.code == StatusCode::invalid_argument);
    }
    // No candidates for a nonzero request.
    {
        auto r = select_eviction_victims({}, 1u, 1.0f, 0.0f);
        expect(!r.ok());
        expect(r.status.code == StatusCode::out_of_memory);
    }
    // Pure LRU: the oldest tick goes first, importance ignored.
    {
        const EvictionCandidate cs[] = {cand(0u, 1u, 5u, 9.0), cand(1u, 1u, 3u, 1.0),
                                        cand(2u, 1u, 7u, 5.0)};
        auto r = select_eviction_victims(cs, 2u, 1.0f, 0.0f);
        expect(r.ok());
        expect(r.value->size() == 2u);
        expect((*r.value)[0] == 1u);
        expect((*r.value)[1] == 0u);
    }
    // Equal importances degrade the combined score to pure LRU.
    {
        const EvictionCandidate cs[] = {cand(0u, 1u, 5u, 3.0), cand(1u, 1u, 3u, 3.0),
                                        cand(2u, 1u, 7u, 3.0)};
        auto r = select_eviction_victims(cs, 2u, 0.5f, 0.5f);
        expect(r.ok());
        expect(r.value->size() == 2u);
        expect((*r.value)[0] == 1u);
        expect((*r.value)[1] == 0u);
    }
    // Pure importance: lowest importance first, LRU breaks the tie.
    {
        const EvictionCandidate cs[] = {cand(0u, 1u, 100u, 0.5), cand(1u, 1u, 0u, 0.9),
                                        cand(2u, 1u, 50u, 0.5)};
        auto r = select_eviction_victims(cs, 2u, 0.0f, 1.0f);
        expect(r.ok());
        expect(r.value->size() == 2u);
        expect((*r.value)[0] == 2u);// older of the two 0.5-importance units
        expect((*r.value)[1] == 0u);
        auto r1 = select_eviction_victims(cs, 1u, 0.0f, 1.0f);
        expect(r1.ok() && r1.value->size() == 1u && (*r1.value)[0] == 2u);
    }
    // Combined: a high-importance older buffer outlives a low-importance
    // slightly-newer one; the very hottest goes last.
    {
        // keep = 0.5 * R + 0.5 * I: A(10, 1.0) -> 0.5, B(90, 0.1) -> ~0.494,
        // C(100, 0.1) -> 0.55, so the order is B, A, C.
        const EvictionCandidate cs[] = {cand(0u, 1u, 10u, 1.0), cand(1u, 1u, 90u, 0.1),
                                        cand(2u, 1u, 100u, 0.1)};
        auto r = select_eviction_victims(cs, 1u, 0.5f, 0.5f);
        expect(r.ok());
        expect(r.value->size() == 1u);
        expect((*r.value)[0] == 1u);// the slightly-newer low-importance unit
        auto r2 = select_eviction_victims(cs, 2u, 0.5f, 0.5f);
        expect(r2.ok() && r2.value->size() == 2u);
        expect((*r2.value)[0] == 1u && (*r2.value)[1] == 0u);
    }
    // Combined: a very old moderately-important buffer still yields to the
    // hot recent buffer of similar importance.
    {
        const EvictionCandidate cs[] = {cand(0u, 1u, 0u, 0.5), cand(1u, 1u, 100u, 0.25)};
        auto r = select_eviction_victims(cs, 1u, 0.5f, 0.5f);
        expect(r.ok());
        expect(r.value->size() == 1u);
        expect((*r.value)[0] == 0u);
    }
    // Scale invariance: multiplying every importance by 100 changes nothing.
    {
        const EvictionCandidate a[] = {cand(0u, 1u, 10u, 1.0), cand(1u, 1u, 90u, 0.25),
                                       cand(2u, 1u, 100u, 0.25), cand(3u, 2u, 40u, 0.5)};
        const EvictionCandidate b[] = {cand(0u, 1u, 10u, 100.0), cand(1u, 1u, 90u, 25.0),
                                       cand(2u, 1u, 100u, 25.0), cand(3u, 2u, 40u, 50.0)};
        for (uint32_t pages = 1u; pages <= 5u; ++pages) {
            auto ra = select_eviction_victims(a, pages, 0.4f, 0.6f);
            auto rb = select_eviction_victims(b, pages, 0.4f, 0.6f);
            expect(ra.ok() == rb.ok());
            if (ra.ok()) {
                expect(ra.value->size() == rb.value->size());
                for (size_t i = 0; i < ra.value->size(); ++i) {
                    expect((*ra.value)[i] == (*rb.value)[i]);
                }
            }
        }
    }
    // Multi-page victims: greedy until enough pages are freed.
    {
        const EvictionCandidate cs[] = {cand(0u, 1u, 0u, 0.0), cand(1u, 2u, 1u, 0.0),
                                        cand(2u, 1u, 2u, 0.0)};
        auto r = select_eviction_victims(cs, 3u, 1.0f, 0.0f);
        expect(r.ok());
        expect(r.value->size() == 2u);
        expect((*r.value)[0] == 0u && (*r.value)[1] == 1u);// 1 + 2 pages
        auto r2 = select_eviction_victims(cs, 2u, 1.0f, 0.0f);
        expect(r2.ok() && r2.value->size() == 2u);// the 2-page unit is taken whole
        auto r3 = select_eviction_victims(cs, 1u, 1.0f, 0.0f);
        expect(r3.ok() && r3.value->size() == 1u && (*r3.value)[0] == 0u);
    }
    // Insufficient pages fail closed.
    {
        const EvictionCandidate cs[] = {cand(0u, 1u, 0u, 1.0), cand(1u, 2u, 1u, 1.0)};
        auto r = select_eviction_victims(cs, 4u, 1.0f, 0.0f);
        expect(!r.ok());
        expect(r.status.code == StatusCode::out_of_memory);
    }
    // Non-finite / negative candidate importance fails closed.
    {
        const EvictionCandidate neg[] = {cand(0u, 1u, 0u, -0.5)};
        expect(select_eviction_victims(neg, 1u, 0.5f, 0.5f).status.code ==
               StatusCode::invalid_argument);
        const EvictionCandidate nan_c[] = {
            cand(0u, 1u, 0u, std::numeric_limits<double>::quiet_NaN())};
        expect(select_eviction_victims(nan_c, 1u, 0.5f, 0.5f).status.code ==
               StatusCode::invalid_argument);
    }
    // Adversarial chained near-ties verify the comparator is a strict weak ordering.
    {
        luisa::vector<EvictionCandidate> cs;
        for (uint32_t i = 0u; i < 32u; ++i) {
            cs.push_back(cand(i, 1u, 100u - i, 1.0 + static_cast<double>(i) * 5e-13));
        }
        auto r = select_eviction_victims(cs, 16u, 0.0f, 1.0f);
        expect(r.ok() && r.value->size() == 16u);
    }
}

// ---------------------------------------------------------------------------
// Persistent and Offload buffer types
// ---------------------------------------------------------------------------
void test_persistent_and_offload() {
    // Invalid enum value fails closed.
    {
        auto bad = make_input(256u);
        bad.type = static_cast<ReadOnlyBufferType>(99u);
        const ReadOnlyBufferPlanInput in[] = {bad};
        expect(plan(in, make_config(4u * kPage)).status.code == StatusCode::invalid_argument);
    }
    // Persistent-only plan succeeds with tile_size_bytes == 0 and a budget
    // smaller than one sparse page; buffers pack densely with alignment.
    {
        const ReadOnlyBufferPlanInput in[] = {make_persistent(100u, 256u),
                                              make_persistent(300u, 512u),
                                              make_persistent(13u, 64u)};
        auto c = make_config(1024u, 0u);
        auto r = plan(in, c, 0u);
        expect(r.ok());
        const auto &p = *r.value;
        expect(p.tile_size_bytes == 0u);
        expect(p.page_size_bytes == 0u);
        expect(p.max_physical_pages == 0u);
        expect(p.arenas.empty() && p.units.empty());
        expect(p.persistent_arenas.size() == 1u);
        expect(p.persistent_buffer_count == 3u);
        expect(p.preallocated_buffers == 3u);
        expect(p.preallocated_pages == 0u);
        // Layout: [0..100), align 512 -> [512..812), align 64 -> [832..848).
        expect(p.placements[0].type == ReadOnlyBufferType::Persistent);
        expect(p.placements[0].unit_index == kInvalidUnitIndex);
        expect(p.placements[0].byte_offset_in_arena == 0u);
        expect(p.placements[0].padded_word_count == 25u);
        expect(p.placements[0].preallocated);
        expect(p.placements[1].byte_offset_in_arena == 512u);
        expect(p.placements[1].padded_word_count == 75u);
        expect(p.placements[2].byte_offset_in_arena == 832u);
        expect(p.placements[2].byte_size == 13u);
        expect(p.placements[2].padded_word_count == 4u);
        expect(p.persistent_bytes == 848u);
        expect(p.persistent_arenas[0].total_bytes == 848u);
    }
    // Persistent multi-arena sharding including an oversized persistent buffer.
    {
        const ReadOnlyBufferPlanInput in[] = {make_persistent(1024u, 256u),
                                              make_persistent(1024u, 256u),
                                              make_persistent(3072u, 256u),
                                              make_persistent(512u, 256u)};
        auto c = make_config(8192u, 0u);
        c.max_arena_bytes = 2048u;
        auto r = plan(in, c, 0u);
        expect(r.ok());
        const auto &p = *r.value;
        expect(p.persistent_arenas.size() == 3u);
        expect(p.persistent_arenas[0].total_bytes == 2048u);
        expect(p.persistent_arenas[1].total_bytes == 3072u);
        expect(p.persistent_arenas[2].total_bytes == 512u);
        expect(p.placements[0].arena_index == 0u && p.placements[0].byte_offset_in_arena == 0u);
        expect(p.placements[1].arena_index == 0u && p.placements[1].byte_offset_in_arena == 1024u);
        expect(p.placements[2].arena_index == 1u && p.placements[2].byte_offset_in_arena == 0u);
        expect(p.placements[3].arena_index == 2u && p.placements[3].byte_offset_in_arena == 0u);
        expect(p.persistent_bytes == 5632u);
    }
    // Persistent alone exceeding max_reserved_bytes fails closed (out_of_memory).
    {
        const ReadOnlyBufferPlanInput in[] = {make_persistent(2048u), make_persistent(2048u)};
        expect(plan(in, make_config(4095u, 0u), 0u).status.code == StatusCode::out_of_memory);
    }
    // Mixed Persistent + Offload: Persistent subtracts from max_reserved_bytes
    // before offload page count is computed, and stays preallocated even at ratio 0.
    {
        // Persistent = 2048 B, budget = 2 * kPage + 2048 B -> exactly 2 offload pages.
        const ReadOnlyBufferPlanInput in[] = {make_persistent(2048u),
                                              make_input(kPage, 10.0f),
                                              make_input(kPage, 5.0f),
                                              make_input(kPage, 1.0f)};
        auto c = make_config(2u * kPage + 2048u);
        c.preallocate_budget_ratio = 0.0f;
        auto r = plan(in, c);
        expect(r.ok());
        const auto &p = *r.value;
        expect(p.persistent_buffer_count == 1u);
        expect(p.persistent_bytes == 2048u);
        expect(p.persistent_arenas.size() == 1u);
        expect(p.max_physical_pages == 2u);
        expect(p.preallocated_pages == 0u);
        expect(p.preallocated_buffers == 1u);// only the persistent buffer
        expect(p.units.size() == 3u);
        expect(p.placements[0].type == ReadOnlyBufferType::Persistent && p.placements[0].preallocated);
        expect(p.placements[1].type == ReadOnlyBufferType::Offload && !p.placements[1].preallocated);
        expect(p.placements[2].type == ReadOnlyBufferType::Offload && !p.placements[2].preallocated);
        expect(p.placements[3].type == ReadOnlyBufferType::Offload && !p.placements[3].preallocated);

        // With ratio 1.0, top 2 offload pages are preallocated alongside the persistent buffer.
        c.preallocate_budget_ratio = 1.0f;
        auto r2 = plan(in, c);
        expect(r2.ok());
        expect(r2.value->preallocated_pages == 2u);
        expect(r2.value->preallocated_buffers == 3u);
        expect(r2.value->placements[0].preallocated);
        expect(r2.value->placements[1].preallocated);
        expect(r2.value->placements[2].preallocated);
        expect(!r2.value->placements[3].preallocated);
    }
    // Mixed Persistent + Offload where remaining budget buys zero offload pages
    // fails closed with out_of_memory.
    {
        const ReadOnlyBufferPlanInput in[] = {make_persistent(kPage), make_input(kPage)};
        // Budget leaves kPage - 1 for offload -> 0 offload pages.
        expect(plan(in, make_config(2u * kPage - 1u)).status.code == StatusCode::out_of_memory);
    }
}

}// namespace

static auto test_qwen_read_only_buffer_manager_registration = [] {
    "qwen_robuf_config_validation"_test = [] { test_config_validation(); };
    "qwen_robuf_input_validation"_test = [] { test_input_validation(); };
    "qwen_robuf_page_geometry"_test = [] { test_page_geometry(); };
    "qwen_robuf_packing"_test = [] { test_packing(); };
    "qwen_robuf_multi_arena"_test = [] { test_multi_arena(); };
    "qwen_robuf_preallocation"_test = [] { test_preallocation(); };
    "qwen_robuf_planner_balanced_groups"_test = [] { test_planner_balanced_groups(); };
    "qwen_robuf_eviction_scoring"_test = [] { test_eviction_scoring(); };
    "qwen_robuf_persistent_and_offload"_test = [] { test_persistent_and_offload(); };
    return 0;
}();

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
}
