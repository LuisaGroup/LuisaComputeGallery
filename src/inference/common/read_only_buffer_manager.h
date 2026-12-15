#pragma once
// Qwen read-only weight offloading -- sparse virtual-buffer manager.
//
// Hosts READ-ONLY tensors (MoE expert weights, dense projections, embedding
// tables) under a single hard device-memory budget (`max_reserved_bytes`) with
// two explicit buffer residency types:
//
//  - `ReadOnlyBufferType::Persistent`: always allocated in dense GPU arenas
//    (`compute::Buffer<uint32_t>`) at schedule() time, always resident in GPU
//    memory, never offloaded or evicted, and releases its host upload staging
//    copy once the initial upload completes. Suitable for dense weights
//    (attention projections, norms, routers, embeddings, shared experts).
//  - `ReadOnlyBufferType::Offload`: backed by sparse virtual arenas
//    (`compute::SparseBuffer<uint32_t>`), pages in/out on demand using LRU +
//    heuristic importance eviction, and either retains its eager host copy for
//    the whole schedule lifetime or holds a lazy factory whose bytes exist only
//    while the entry is resident. Suitable for cold / MoE routed expert weights.
//
// The sparse offload path mirrors qwen/kv_cache_allocator.h (same sparse
// backend contract), while the residency unit is a whole named buffer (or
// packed 1-page bin of sub-page buffers) rather than a KV page range.
//
// Two layers:
//
//  1. Pure host planning (no device, no DSL, fully unit-testable):
//     - plan_read_only_buffers(): validates the schedule config and the
//       buffer requests, packs Persistent buffers into dense arenas bounded by
//       max_arena_bytes, verifies persistent bytes fit within
//       max_reserved_bytes, then partitions Offload buffers into page-granular
//       allocation units (exclusive pages for large buffers,
//       best-fit-decreasing 1-page bins for small buffers grouped by (pinned,
//       group_id)), shards offload units into sparse virtual arenas, and picks
//       the pre-allocated offload set with a value-density greedy knapsack
//       over the remaining physical budget.
//     - select_eviction_victims(): scores resident offload units with a
//       normalized LRU-recency + normalized importance keep-score and greedily
//       picks the cheapest victims that free the requested number of pages.
//
//  2. ReadOnlyBufferManager: owns the device-side state (dense
//     compute::Buffer<uint32_t> persistent arenas, sparse
//     compute::SparseBuffer<uint32_t> offload arenas, and one
//     compute::SparseBufferHeap per resident offload page), retained host
//     copies for Offload buffers, and the LRU/importance eviction policy.
//     Stage 1 (schedule) plans + creates + pre-loads; stage 2
//     (get_buffer_view / prepare / pin / evict / ...) serves uniform views and
//     moves Offload pages between host and device.
//
// Sparse backend invariants (CUDA + DX12 + Vulkan, shared with the KV cache
// allocator -- see its header for the full rationale):
//  - The backend tile granularity is probed with a one-element
//    SparseBuffer<uint32_t>; no sparse support fails closed with
//    StatusCode::unsupported (a dense fallback is never substituted).
//  - The allocation unit is ONE PAGE = tiles_per_page * tile_size_bytes.
//    page_bytes_hint == 0 defaults to ceil_to_tile(max(2 MiB, tile_bytes));
//    a nonzero hint must be an exact tile multiple (invalid_argument
//    otherwise -- a residency budget is never silently rounded up).
//  - ONE HEAP == ONE PAGE, mapped by exactly ONE map_tile call with
//    tile_count == tiles_per_page. A heap is never mapped twice while live
//    (DX computes RangeStart from the heap base; two live mappings of one
//    heap would alias).
//  - map_tile and unmap_tile are NEVER mixed in one SparseCommandList (the
//    DX12 UpdateTileTracker mishandles mixed lists on one resource): unmaps
//    go in one pure-unmap list, maps in a separate pure-map list.
//  - The stream is synchronized BEFORE any unmap of resident pages (CUDA's
//    unmap is host-immediate; DX/VK must not reuse a heap a dispatched
//    kernel may still read). Only after that sync are evicted heaps pushed
//    onto the free list, from which later pure-map lists (on ANY arena of
//    the same device) may recycle them.
//  - Teardown (reset() and the destructor) synchronizes, unmaps every
//    resident unit in one pure-unmap list, then retires ALL heap handles
//    FIRST and the arenas SECOND through a CommandList completion callback
//    (never capturing `this`), followed by a final stream synchronize.
//
// Uploads stream the retained host copy in slices of at most 16 MiB through
// the span overloads of copy_from (never raw pointers: LUISA_ENABLE_SAFE_MODE
// removes them). A buffer whose byte size is not a multiple of 4 uploads its
// final partial word from a zero-padded member tail_word, so the padded tail
// of the last word on device is always zero.
//
// The name -> entry index is a vstd::HashMap<vstd::string, BufferEntry>:
// vstd::string is the key type because vstd::hash/vstd::compare specialize
// it (and luisa::string_view) -- under LUISA_USE_SYSTEM_STL luisa::string IS
// std::string and would fall back to a broken bytewise hash. Lookups go
// through the heterogeneous find(luisa::string_view) (zero allocation), and
// entry pointers stay valid across map resizes because the nodes live in a
// Pool<LinkNode, true> until clear().
//
// Host-only class: no DSL types, no RTTI, no exceptions.

#include <cstdint>

#include <luisa/core/stl/vector.h>
#include <luisa/core/stl/functional.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/sparse_buffer.h>
#include <luisa/runtime/sparse_heap.h>
#include <luisa/runtime/stream.h>
#include <luisa/vstl/common.h>

#include "inference/common/host_core.h"

namespace luisa::inference
{

class DStorageTransferContext;

// ---------------------------------------------------------------------------
// Stage 1 inputs.
// ---------------------------------------------------------------------------
// Buffer residency policy.
// - Offload: stored in sparse virtual arenas with a retained host backup;
//   paged in on demand and evictable under memory pressure.
// - Persistent: stored in dense device arenas; always resident in GPU memory,
//   never offloaded or evicted, and releases its host upload bytes after the
//   initial upload completes.
enum class ReadOnlyBufferType : uint8_t
{
    Offload = 0u,
    Persistent = 1u,
};

// Sentinel `unit_index` for Persistent buffers (which have no sparse eviction unit).
inline constexpr uint32_t kInvalidUnitIndex = ~0u;

// Host payload producer for a LAZY Offload request. Invoked by the manager only
// when the buffer must be uploaded (schedule pre-allocation or page-in); the
// returned bytes must be exactly the request's `byte_size`. A failure is
// propagated unchanged and the buffer is left nonresident.
using ReadOnlyBufferHostDataFactory =
    luisa::function<Result<luisa::vector<std::byte>>()>;

// In-place variant of the lazy host payload producer: the manager resizes the
// caller-provided vector to exactly the request's `byte_size` (reusing a pooled
// block's capacity when one is available) and invokes the factory to fill it.
// The factory MUST overwrite every byte of the vector; stale bytes from a
// previous tenant are not zeroed by the manager. A failure is propagated
// unchanged and the buffer is left nonresident. Offload only, like the legacy
// factory.
using ReadOnlyBufferHostDataFactoryInto =
    luisa::function<Status(luisa::vector<std::byte>& out)>;

// File-backed payload source for direct-from-file weight uploads (via
// DStorageTransferContext when provided, with automatic stream-copy fallback).
// Works for both Persistent and Offload buffers without retaining a host copy.
struct ReadOnlyBufferFileSlice {
    luisa::string path{};
    uint64_t byte_offset{0u};
    uint64_t byte_size{0u};
    [[nodiscard]] bool valid() const noexcept { return !path.empty() && byte_size > 0u; }
};

// One named read-only tensor to host.
// Exactly one payload source must be provided:
// - EAGER: `host_data` is moved into the manager at schedule(). For `Offload`
//   it is retained for the whole schedule lifetime (eviction never frees it);
//   for `Persistent` it is uploaded once and released on stream completion.
// - LAZY: `host_data_factory` or `host_data_factory_into` (Offload only) with
//   an explicit `byte_size`. The manager retains the factory, calls it on every
//   upload, validates the exact byte size, and releases the produced bytes when
//   the entry is evicted. A later reload invokes the factory again. Host RAM is
//   therefore bounded by the resident Offload set, not by every requested
//   buffer. The in-place variant receives a reusable buffer resized to exactly
//   `byte_size` (possibly backed by the bounded factory host-block pool when
//   `factory_host_cache_bytes > 0`).
// - FILE_SLICE: `file_slice` (Persistent or Offload) paired with a non-null
//   `config.transfer_context`. Bytes stream straight from disk into device
//   memory (via DStorage when supported) with zero retained host RAM.
struct ReadOnlyBufferRequest {
    luisa::string name;
    luisa::vector<std::byte> host_data;
    ReadOnlyBufferHostDataFactory host_data_factory;
    ReadOnlyBufferHostDataFactoryInto host_data_factory_into;
    ReadOnlyBufferFileSlice file_slice;
    // Logical payload size: required (> 0) with a factory; for eager/file_slice
    // 0 means source size and any other value must match it exactly.
    uint64_t           byte_size{ 0u };
    ReadOnlyBufferType type{ReadOnlyBufferType::Offload};
    float importance{1.0f};
    uint32_t expected_access_frequency{1u};
    uint32_t alignment{256u};
    uint32_t group_id{0u};
    bool pinned{false};
};

// Tuning knobs of the planner and the runtime eviction policy.
// `max_reserved_bytes` is the hard total GPU memory budget covering BOTH
// dense Persistent arenas and mapped sparse Offload pages. `page_bytes_hint`
// overrides the Offload page size (0 -> 2 MiB default). `max_arena_bytes`
// bounds one arena (both dense Persistent arenas and sparse Offload virtual
// arenas). `lru_weight`/`importance_weight` mix the Offload eviction
// keep-score; `frequency_boost` scales the runtime effective importance by
// (1 + boost * log2(1 + access_count)). `preallocate_budget_ratio` in [0, 1]
// is the fraction of the remaining Offload physical budget schedule()
// pre-loads (Persistent buffers and pinned Offload units are always resident).
// `pack_small_buffers` = false gives every Offload buffer its own page-aligned
// unit (sub-page packing disabled).
struct ReadOnlyBufferScheduleConfig {
    uint64_t max_reserved_bytes{0u};
    uint64_t page_bytes_hint{0u};
    uint64_t max_arena_bytes{1024ull * 1024ull * 1024ull};
    float lru_weight{0.4f};
    float importance_weight{0.6f};
    float frequency_boost{0.05f};
    float preallocate_budget_ratio{1.0f};
    bool pack_small_buffers{true};
    // When true, factory-backed Offload entries release their materialized host
    // bytes through a stream completion callback right after the GPU upload is
    // queued (instead of keeping them resident until eviction). Host RAM is then
    // bounded by the in-flight upload wave rather than the resident expert count.
    // Default false preserves the retained-until-eviction contract and the
    // host_data() inspection API used by the existing manager tests.
    bool release_factory_host_data_after_upload{false};
    // Opt-in bounded pool of reusable factory host blocks (0 = disabled =
    // historical behavior). When > 0, factory-produced host vectors are moved
    // into a manager-owned pool on release (instead of being returned to the
    // OS/CRT) as long as the pool's total retained capacity stays within this
    // budget; in-place factories acquire the smallest sufficient pooled block.
    // Blocks beyond the cap are freed, so the pool never grows unboundedly and
    // a single large wave never deadlocks. The pool is only touched on the
    // manager's calling thread: entries detached through
    // `release_factory_host_data_after_upload` bypass the pool (their callback
    // owns and clears the vector on a stream thread); entries that keep their
    // host copy while resident return it to the pool when evicted, and reset()
    // clears the pool.
    uint64_t factory_host_cache_bytes{0u};
    // When false, schedule() still plans and reserves the preallocated Offload
    // units (budget, eviction and max_wave_experts() are unchanged) but skips
    // their eager materialize + map + upload; they load on first touch through
    // ensure_units_resident(). Persistent buffers and pinned Offload units are
    // always uploaded at create. Default true preserves the historical
    // eager-preload contract for existing library callers and tests.
    bool prefetch_on_create{true};
    // Optional non-owning DirectStorage transfer context (must outlive the
    // active schedule). Required when any request uses `file_slice`; when set,
    // file-slice uploads stream through DStorage (with automatic fallback).
    DStorageTransferContext *transfer_context{nullptr};
};

// Planner input (one per request; the plan never sees names/host bytes).
struct ReadOnlyBufferPlanInput {
    uint64_t byte_size{0u};
    ReadOnlyBufferType type{ReadOnlyBufferType::Offload};
    float importance{1.0f};
    uint32_t expected_access_frequency{1u};
    uint32_t alignment{256u};
    uint32_t group_id{0u};
    bool pinned{false};
};

// Where one buffer lands. For `Persistent` buffers, `arena_index` indexes into
// `persistent_arenas`, `unit_index == kInvalidUnitIndex`, `first_page == 0`,
// `page_count == 0`, and `preallocated == true`. For `Offload` buffers,
// `arena_index` indexes into sparse `arenas` and `unit_index` into `units`.
// `byte_offset_in_arena` is aligned to the request's effective alignment;
// `padded_word_count` is ceil(byte_size / 4) (the device footprint in 32-bit
// words).
struct PlannedBufferPlacement {
    uint32_t buffer_index{0u};
    ReadOnlyBufferType type{ReadOnlyBufferType::Offload};
    uint32_t unit_index{kInvalidUnitIndex};
    uint32_t arena_index{0u};
    uint32_t first_page{0u};
    uint32_t page_count{0u};
    uint64_t byte_offset_in_arena{0u};
    uint64_t byte_size{0u};
    uint64_t padded_word_count{0u};
    bool preallocated{false};
};

// One dense GPU arena for Persistent buffers: a single Buffer<uint32_t> of
// total_bytes (word-multiple, at most max_arena_bytes unless one persistent
// buffer alone is larger).
struct PlannedPersistentArena {
    uint32_t arena_index{0u};
    uint64_t total_bytes{0u};
};

// One Offload eviction/scheduling unit: the pages of one buffer, or one packed
// page of sub-page buffers. `first_page`/`page_count` are in ARENA pages;
// `schedule_value` is the summed effective importance used by the knapsack.
struct PlannedAllocationUnit {
    uint32_t unit_index{0u};
    uint32_t arena_index{0u};
    uint32_t first_page{0u};
    uint32_t page_count{0u};
    bool pinned{false};
    bool preallocated{false};
    double schedule_value{0.0};
    luisa::vector<uint32_t> buffer_indices{};
};

// One sparse virtual arena for Offload buffers: a single SparseBuffer<uint32_t>
// of total_bytes (an exact multiple of the page size, at most max_arena_bytes
// unless one unit alone is larger). `total_tiles` is guaranteed to fit in
// uint32 (map_tile's domain).
struct PlannedArena {
    uint32_t arena_index{0u};
    uint32_t total_pages{0u};
    uint32_t total_tiles{0u};
    uint64_t total_bytes{0u};
};

struct ReadOnlyBufferSchedulePlan {
    uint32_t tile_size_bytes{0u};
    uint32_t page_size_bytes{0u};
    uint32_t tiles_per_page{0u};
    uint32_t max_physical_pages{0u};     // sparse Offload physical page budget (after Persistent)
    uint32_t preallocated_pages{0u};     // pre-allocated sparse Offload pages
    uint32_t preallocated_buffers{0u};   // Persistent + pre-allocated Offload buffers
    uint32_t persistent_buffer_count{0u};
    uint64_t persistent_bytes{0u};       // total dense Persistent arena bytes
    uint64_t total_virtual_bytes{0u};    // total sparse Offload virtual arena bytes
    uint32_t total_virtual_pages{0u};    // total sparse Offload virtual pages
    luisa::vector<PlannedPersistentArena> persistent_arenas{};
    luisa::vector<PlannedArena> arenas{};
    luisa::vector<PlannedAllocationUnit> units{};
    // Indexed by buffer index; placements.size() == inputs.size().
    luisa::vector<PlannedBufferPlacement> placements{};
};

// Pure host planner. Validates the config (tile_size_bytes > 0 and a whole
// number of words; max_reserved_bytes > 0; page_bytes_hint == 0 or an exact
// tile multiple; max_arena_bytes > 0; finite non-negative weights with
// lru_weight + importance_weight > 0; finite frequency_boost >= 0; finite
// preallocate_budget_ratio in [0, 1]) and every input (byte_size > 0, finite
// importance >= 0, alignment == 0 or a power of two <= page size), then:
//   - derives page_size_bytes / tiles_per_page / max_physical_pages
//     (out_of_memory when the budget buys zero pages or the page count is
//     not representable);
//   - gives every buffer with byte_size >= page_size (or every buffer when
//     packing is disabled) an exclusive unit of ceil_div(byte_size, page)
//     pages (out_of_memory when one unit exceeds the whole budget);
//   - packs the remaining sub-page buffers with Best-Fit Decreasing into
//     1-page bins per (pinned, group_id) group, sorted by (importance desc,
//     byte_size desc, index asc), honoring each buffer's effective alignment
//     (max(alignment == 0 ? 256 : alignment, 4)); because a unit base is a
//     whole number of pages, the page size must be a multiple of every
//     effective alignment -- a geometry that cannot honor an alignment fails
//     closed with invalid_argument instead of misaligning a buffer;
//   - shards units into arenas of at most max(1, max_arena_bytes / page)
//     pages (a single larger unit gets its own arena), failing closed with
//     out_of_memory when an arena's tile count leaves the uint32 envelope;
//   - fails closed with out_of_memory when total pinned pages exceed the
//     budget;
//   - marks the pre-allocated set: ALL pinned units first, then unpinned
//     units by value density (schedule_value / page_count desc, schedule_value
//     desc, page_count asc, unit_index asc) while they fit the budget
//     floor(max_physical_pages * preallocate_budget_ratio) clamped to
//     [pinned_pages, max_physical_pages]. A unit's schedule_value sums its
//     buffers' importance * (1 + log2(1 + expected_access_frequency)).
// Deterministic: identical inputs and config produce an identical plan.
[[nodiscard]] Result<ReadOnlyBufferSchedulePlan> plan_read_only_buffers(
    luisa::span<const ReadOnlyBufferPlanInput> inputs, uint32_t tile_size_bytes,
    const ReadOnlyBufferScheduleConfig& config
) noexcept;

// ---------------------------------------------------------------------------
// Eviction scoring (pure host; used by the manager and directly testable).
// ---------------------------------------------------------------------------
// One resident unit as eviction input: `last_access_tick` is the most recent
// access tick of any buffer in the unit, `effective_importance` the highest
// effective importance of any buffer in the unit (a packed page is only as
// evictable as its most valuable tenant).
struct EvictionCandidate {
    uint32_t unit_index{0u};
    uint32_t page_count{0u};
    uint64_t last_access_tick{0u};
    double effective_importance{0.0};
};

// Pick the units to evict to free `pages_needed` pages, cheapest first.
// keep_score = w_lru * R + w_imp * I (weights normalized so keep_score in [0, 1]) with
//   R = (tick - t_min) / (t_max - t_min)   (1 when all ticks are equal)
//   I = effective_importance / imp_max     (0 when imp_max == 0)
// so both terms are normalized to [0, 1] and the weights are scale-free.
// Scores are quantized at 1e-12 resolution into a strict weak ordering;
// ties break by (last_access_tick asc, effective_importance asc, unit_index asc)
// and victims are taken greedily until freed pages >= pages_needed.
// `pages_needed == 0` succeeds with an empty list; invalid weights or
// non-finite/negative candidate importance return invalid_argument; candidates
// that cannot free enough pages fail closed with out_of_memory and select nothing.
[[nodiscard]] Result<luisa::vector<uint32_t>> select_eviction_victims(
    luisa::span<const EvictionCandidate> candidates, uint32_t pages_needed,
    float lru_weight, float importance_weight
) noexcept;

// ---------------------------------------------------------------------------
// Stage 2: the manager.
// ---------------------------------------------------------------------------
// Snapshot of one buffer's bookkeeping (buffer_info()).
struct ReadOnlyBufferInfo {
    uint32_t buffer_index{0u};
    ReadOnlyBufferType type{ReadOnlyBufferType::Offload};
    uint32_t unit_index{kInvalidUnitIndex};
    uint32_t arena_index{0u};
    uint64_t byte_offset_in_arena{0u};
    uint64_t byte_size{0u};
    uint64_t word_count{0u};
    float importance{1.0f};
    uint32_t expected_access_frequency{1u};
    uint32_t active_pin_count{0u};
    uint32_t access_count{0u};
    uint64_t last_access_tick{0u};
    bool pinned{false};
    bool resident{false};
};

// Instantaneous gauges plus cumulative counters (stats()). Counters reset at
// every schedule().
struct ReadOnlyBufferStats {
    uint32_t tile_size_bytes{0u};
    uint32_t page_size_bytes{0u};
    uint32_t max_physical_pages{0u};
    uint32_t persistent_arena_count{0u};
    uint32_t arena_count{0u};
    uint32_t buffer_count{0u};
    uint32_t persistent_buffer_count{0u};
    uint32_t resident_buffer_count{0u};
    uint32_t unit_count{0u};
    uint32_t resident_unit_count{0u};
    uint32_t resident_pages{0u};
    uint32_t free_heap_count{0u};
    uint64_t logical_bytes{0u};
    uint64_t persistent_bytes{0u};
    uint64_t resident_bytes{0u};   // persistent_bytes + resident_pages * page_size_bytes
    uint64_t access_tick{0u};
    uint64_t map_count{0u};        // cumulative map_tile operations
    uint64_t unmap_count{0u};      // cumulative unmap_tile operations
    uint64_t eviction_count{0u};   // units evicted (LRU, evict(), evict_all_unpinned())
    uint64_t reload_count{0u};     // units loaded again after an eviction
    uint64_t upload_bytes{0u};     // cumulative uploaded bytes (word padding included)
    uint64_t dstorage_upload_bytes{0u}; // subset served via DStorageTransferContext
    uint64_t lazy_host_bytes{ 0u };  // materialized factory bytes while resident
    uint32_t factory_pool_block_count{0u}; // idle blocks in the reusable factory host pool
    uint64_t factory_pool_bytes{0u};       // retained capacity of that pool
    uint64_t heap_alloc_count{0u}; // cumulative device heap allocations
};

class ReadOnlyBufferManager
{
public:
    ReadOnlyBufferManager() noexcept = default;
    // Full ordered teardown (see reset()); safe with in-flight work.
    ~ReadOnlyBufferManager() noexcept;
    ReadOnlyBufferManager(const ReadOnlyBufferManager &) = delete;
    ReadOnlyBufferManager &operator=(const ReadOnlyBufferManager &) = delete;
    // A live sparse mapping needs an explicit ordered teardown; implicit
    // moves would destroy the destination's mappings without it.
    ReadOnlyBufferManager(ReadOnlyBufferManager &&) = delete;
    ReadOnlyBufferManager &operator=(ReadOnlyBufferManager &&) = delete;

    // Stage 1: validate the requests (non-empty, unique non-empty names, one
    // payload source each), probe sparse support and the tile granularity
    // (StatusCode::unsupported when absent), run plan_read_only_buffers()
    // (a planning failure is returned WITHOUT touching the current state),
    // reset() any prior schedule, then create the arenas, allocate every
    // pre-allocated unit's heaps BEFORE mapping (a device OOM tears the new
    // state back down and returns out_of_memory), populate the name index,
    // and pre-load the pre-allocated Offload units in bounded batches
    // (materialize -> one pure-map SparseCommandList -> upload; multiple
    // pure-map lists are legal, mixing map and unmap in one list is not).
    // With `prefetch_on_create == false`, unpinned pre-allocated units are
    // skipped (their reserved heaps stay idle) and load on first use through
    // ensure_units_resident(); Persistent buffers and pinned units always
    // upload at create. Preloaded buffers start resident with
    // last_access_tick = 1, access_count = 0. All later operations must use
    // this same stream.
    [[nodiscard]] Status schedule(compute::Device& device, compute::Stream& stream, luisa::vector<ReadOnlyBufferRequest>&& requests, const ReadOnlyBufferScheduleConfig& config) noexcept;

    // Stage 2: typed view of one buffer, making it resident first (evicting
    // LRU/low-importance unpinned units when the budget requires it).
    // Fails closed (not_found / invalid_argument) when the buffer is unknown,
    // byte_size < sizeof(T), byte_size % sizeof(T) != 0, or the device base
    // offset is not alignof(T)-aligned (set the request's `alignment`
    // accordingly). The view is valid only while the buffer stays resident;
    // do not hold it across calls that may evict.
    template<typename T = uint32_t>
        requires(!compute::is_custom_struct_v<T> && compute::is_valid_buffer_element_v<T>)
    [[nodiscard]] Result<compute::BufferView<T>> get_buffer_view(luisa::string_view name) noexcept
    {
        uint64_t byte_size = 0u;
        auto word_view = acquire_word_view(name, byte_size);
        if (!word_view.ok())
        {
            return Result<compute::BufferView<T>>::failure(word_view.status);
        }
        if (byte_size < sizeof(T) || byte_size % sizeof(T) != 0u) [[unlikely]]
        {
            return Result<compute::BufferView<T>>::failure(
                Status::error(StatusCode::invalid_argument, "buffer byte size is not a whole number of requested elements", "get_buffer_view")
            );
        }
        if (word_view.value->offset_bytes() % alignof(T) != 0u) [[unlikely]]
        {
            return Result<compute::BufferView<T>>::failure(
                Status::error(StatusCode::invalid_argument, "buffer device offset does not satisfy the requested element alignment", "get_buffer_view")
            );
        }
        auto typed = word_view.value->template as<T>();
        if constexpr (sizeof(T) < sizeof(uint32_t))
        {
            // The word view covers the 4-byte padded footprint; expose exactly
            // the payload bytes for sub-word element types.
            typed = typed.subview(0u, static_cast<size_t>(byte_size / sizeof(T)));
        }
        return Result<compute::BufferView<T>>::success(typed);
    }

    // Byte-granular view of exactly byte_size bytes (odd sizes included),
    // same residency semantics as get_buffer_view.
    [[nodiscard]] Result<compute::ByteBufferView> get_byte_buffer_view(luisa::string_view name) noexcept;

    // Make every named buffer resident AT THE SAME TIME (the MoE "load these
    // experts together" call): units needed by the batch, pinned units and
    // actively pinned units are all protected from eviction while the batch
    // loads. When batch + protected pages exceed the physical budget the call
    // fails closed with out_of_memory BEFORE evicting anything.
    [[nodiscard]] Status prepare(luisa::span<const luisa::string_view> names) noexcept;

    // Runtime pin: makes the buffer resident and increments its active pin
    // count; pinned buffers (and every buffer sharing their unit) are never
    // eviction candidates. unpin() decrements (invalid_argument at zero).
    [[nodiscard]] Status pin(luisa::string_view name) noexcept;
    [[nodiscard]] Status unpin(luisa::string_view name) noexcept;

    // RAII pin. Movable, non-copyable; unpin()s on destruction. The manager
    // must outlive the guard (unpin failures during teardown are ignored).
    class ScopedPin
    {
    public:
        ScopedPin() noexcept = default;
        ScopedPin(ScopedPin &&rhs) noexcept;
        ScopedPin &operator=(ScopedPin &&rhs) noexcept;
        ScopedPin(const ScopedPin &) = delete;
        ScopedPin &operator=(const ScopedPin &) = delete;
        ~ScopedPin() noexcept;
        [[nodiscard]] bool valid() const noexcept { return _manager != nullptr; }

    private:
        friend class ReadOnlyBufferManager;
        ScopedPin(ReadOnlyBufferManager *manager, luisa::string name) noexcept
            : _manager{ manager }
            , _name{ std::move(name) }
        {
        }
        ReadOnlyBufferManager *_manager{nullptr};
        luisa::string _name{};
    };
    // pin(name) + wrap the pin in a ScopedPin.
    [[nodiscard]] Result<ScopedPin> acquire_pinned(luisa::string_view name) noexcept;

    // Update a buffer's importance (finite, >= 0); affects future eviction
    // scoring only, it never re-plans or moves data.
    [[nodiscard]] Status set_importance(luisa::string_view name, float importance) noexcept;
    // Index-based equivalents (buffer_index is the planner/request index from
    // buffer_info()); no string formatting or hashing. The bulk overload
    // validates sizes, every index and every importance BEFORE applying any
    // update, so a malformed call mutates nothing. Out-of-range indices fail
    // closed with invalid_argument.
    [[nodiscard]] Status set_importance_by_index(uint32_t buffer_index, float importance) noexcept;
    [[nodiscard]] Status set_importance_by_index(
        luisa::span<const uint32_t> buffer_indices,
        luisa::span<const float> importances
    ) noexcept;

    // Evict one Offload buffer's whole unit (a packed unit evicts every tenant).
    // Refuses Persistent, pinned, or actively pinned buffers (invalid_argument);
    // evicting a non-resident Offload buffer is a no-op success.
    [[nodiscard]] Status evict(luisa::string_view name) noexcept;
    // Evict every resident Offload unit that has no pinned and no actively
    // pinned buffer (Persistent buffers are never evicted). One synchronize +
    // one pure-unmap list for the whole batch.
    [[nodiscard]] Status evict_all_unpinned() noexcept;

    // Retire the recycled heap handles on the free list. Destruction is
    // deferred through a stream completion callback (the handles may still be
    // referenced by an in-flight unmap), so the free list empties immediately
    // but the device memory is released only after prior stream work.
    void trim_free_heaps() noexcept;

    // Full ordered teardown back to the default-constructed state:
    // synchronize, one pure-unmap list for every resident sparse unit, then
    // retire ALL heaps (resident + free list) FIRST and all arenas (sparse +
    // dense persistent) SECOND through a completion callback, then a final
    // synchronize. Safe to call at any time, with in-flight work, and when
    // never scheduled.
    void reset() noexcept;

    // True between a successful schedule() and the next reset()/schedule().
    [[nodiscard]] bool valid() const noexcept
    {
        return !_arenas.empty() || !_persistent_arenas.empty();
    }
    [[nodiscard]] bool contains(luisa::string_view name) const noexcept;
    [[nodiscard]] bool is_resident(luisa::string_view name) const noexcept;
    [[nodiscard]] Result<ReadOnlyBufferInfo> buffer_info(luisa::string_view name) const noexcept;
    // The retained upload source for EAGER Offload buffers. For a lazy
    // factory-backed buffer this returns the materialized bytes only while
    // resident (not_found otherwise); it never invokes the factory.
    // Returns StatusCode::unsupported for Persistent buffers.
    [[nodiscard]] Result<luisa::span<const std::byte>> host_data(
        luisa::string_view name
    ) const noexcept;
    [[nodiscard]] ReadOnlyBufferStats stats() const noexcept;

private:
    struct BufferEntry {
        uint32_t buffer_index{0u};
        ReadOnlyBufferType type{ReadOnlyBufferType::Offload};
        uint32_t unit_index{kInvalidUnitIndex};
        uint32_t arena_index{0u};
        uint64_t byte_offset_in_arena{0u};
        uint64_t byte_size{0u};
        uint64_t word_count{0u};   // ceil(byte_size / 4): the device footprint
        uint32_t tail_word{0u};    // zero-padded final word when byte_size % 4 != 0
        luisa::vector<std::byte> host_data{};
        ReadOnlyBufferHostDataFactory host_data_factory{};
        ReadOnlyBufferHostDataFactoryInto host_data_factory_into{};
        ReadOnlyBufferFileSlice file_slice{};
        bool                          factory_backed{ false };
        bool                          file_backed{ false };
        float importance{1.0f};
        uint32_t expected_access_frequency{1u};
        uint32_t active_pin_count{0u};
        bool pinned{false};
        bool resident{false};
        uint64_t last_access_tick{0u};
        uint32_t access_count{0u};
    };
    struct AllocationUnit {
        uint32_t unit_index{0u};
        uint32_t arena_index{0u};
        uint32_t first_page{0u};
        uint32_t page_count{0u};
        bool pinned{false};
        bool preallocated{false};
        bool resident{false};
        bool ever_loaded{false};
        double schedule_value{0.0};
        luisa::vector<uint32_t> buffer_indices{};
        // One heap per page while resident; empty while evicted. Handles are
        // only destroyed by reset()/the destructor's retirement callback.
        luisa::vector<compute::SparseBufferHeap> heaps{};
    };

    // Ensure one buffer is resident and return its padded word view; the
    // buffer's byte size is reported through `byte_size`. Bumps the access
    // tick/count of the buffer.
    [[nodiscard]] Result<compute::BufferView<uint32_t>> acquire_word_view(
        luisa::string_view name, uint64_t& byte_size
    ) noexcept;
    // Ensure every listed Offload unit is resident, evicting the cheapest
    // unprotected units when the physical budget requires it (protected =
    // needed units, pinned units, units with an actively pinned buffer). The
    // infeasible case is detected BEFORE any eviction (out_of_memory).
    [[nodiscard]] Status ensure_units_resident(luisa::span<const uint32_t> needed_units) noexcept;
    // Evict one already-selected set of resident Offload units: synchronize,
    // one pure-unmap list, recycle the heaps onto the free list.
    void evict_units(luisa::span<const uint32_t> unit_indices) noexcept;
    // Upload host bytes into a target word buffer view in <= 16 MiB slices
    // (span overloads only; the final partial word comes from tail_word).
    void upload_to_buffer(compute::BufferView<uint32_t> dst_view, luisa::span<const std::byte> src_bytes, const uint32_t* tail_word, uint64_t word_count) noexcept;
    // Invoke a lazy entry's factory if needed, validate the exact byte size,
    // and prepare its tail_word. Eager entries are a no-op.
    [[nodiscard]] Status materialize_host_data(BufferEntry& entry) noexcept;
    // Acquire/recycle a reusable factory host block from the bounded pool (or
    // allocate/free when pooling is disabled or the block would exceed the cap).
    [[nodiscard]] luisa::vector<std::byte> acquire_factory_host_block(uint64_t byte_size) noexcept;
    void recycle_factory_host_block(luisa::vector<std::byte>& block) noexcept;
    void clear_factory_host_block_pool() noexcept;
    // Materialize every buffer in one unit (packed units included).
    [[nodiscard]] Status materialize_unit_host_data(const AllocationUnit& unit) noexcept;
    // Free factory-produced bytes after the pre-unmap synchronize.
    void release_factory_host_data(BufferEntry& entry) noexcept;
    // Upload one Offload entry's materialized host copy or file slice.
    [[nodiscard]] Status upload_entry(BufferEntry &entry) noexcept;
    [[nodiscard]] double effective_importance(const BufferEntry &entry) const noexcept;
    [[nodiscard]] bool unit_has_active_pin(const AllocationUnit &unit) const noexcept;
    [[nodiscard]] BufferEntry *find_entry(luisa::string_view name) const noexcept;
    void clear_bookkeeping() noexcept;

    compute::Device _device{};
    compute::Stream _stream{};
    luisa::vector<compute::Buffer<uint32_t>> _persistent_arenas{};
    luisa::vector<compute::SparseBuffer<uint32_t>> _arenas{};
    luisa::vector<AllocationUnit> _units{};
    // Recycled, currently unmapped heaps (idle: only pushed after the
    // pre-unmap synchronize). Reused by later pure-map lists on any arena.
    luisa::vector<compute::SparseBufferHeap> _free_heaps{};
    // Bounded pool of idle factory host blocks (retained capacities only; sizes
    // are kept so a same-size tenant avoids re-zeroing on resize).
    luisa::vector<luisa::vector<std::byte>> _factory_block_pool{};
    uint64_t _factory_block_pool_bytes{0u};
    // Name index. Entry POINTERS into the map's pool nodes stay valid across
    // resizes (Pool<LinkNode, true>) until clear(), so _entries_by_id is a
    // stable dense index parallel to the plan's buffer indices.
    vstd::HashMap<vstd::string, BufferEntry> _buffers{};
    luisa::vector<BufferEntry *> _entries_by_id{};
    ReadOnlyBufferScheduleConfig _config{};
    ReadOnlyBufferStats _stats{};
    uint32_t _tile_size_bytes{0u};
    uint32_t _page_size_bytes{0u};
    uint32_t _tiles_per_page{0u};
    uint32_t _max_physical_pages{0u};
    uint32_t _persistent_buffer_count{0u};
    uint64_t _persistent_bytes{0u};
    uint64_t _access_tick{0u};
};

}// namespace luisa::inference

#include "inference/common/compat.h"
