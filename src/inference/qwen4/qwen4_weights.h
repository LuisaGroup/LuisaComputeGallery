#pragma once
// Qwen4-35B-A3B engine layer -- device weight store with Rule 1 MoE-only
// offloading (Plan 01 sections 2-4).
//
// Rule 1 enforcement: EVERY non-MoE tensor (embeddings, LM head, HC modules,
// GDN/QSA layers, MoE routers + shared experts, PLE projections/conv, MTP
// non-MoE) is hosted as ReadOnlyBufferType::Persistent inside
// luisa::qwen::ReadOnlyBufferManager dense arenas -- always resident, never
// evicted. ONLY the routed MoE experts (40 x 256 trunk + 256 MTP when enabled)
// are ReadOnlyBufferType::Offload sparse units, each packed into ONE named
// buffer ("L<layer>.E<expert>" / "MTP.E<expert>") with 256-byte-aligned
// sub-regions [W_gate_up | W_down | scales_gate_up | scales_down], so an
// expert is always resident atomically. With Qwen4WeightConfig::disable_offload
// every expert becomes Persistent and create() fails closed when the budget
// cannot hold them (never a silent sparse fallback).
//
// compute_schedule_config() is pure-host testable: it derives an exact
// tile-multiple page size (auto mode grows the page until the Vulkan heap
// count fits <= 3072), and fails closed out_of_memory when the budget buys
// less than the persistent set plus one expert page.
//
// The ExpertWaveGuard wave contract: acquire_expert_wave() deduplicates the
// expert list (first-seen order), checks the wave fits max_wave_experts()
// BEFORE evicting anything, counts exact cache hits/misses, prepares the whole
// wave atomically through the manager, pins every expert, and resolves the
// sub-region views. Destroying the guard unpins. PR-7B: after the wave's
// grouped G1/G2 commands were submitted on the main stream the caller must
// call guard.mark_submitted() BEFORE destroying the guard; that signals the
// manager reader timeline and assigns the returned fence to every unit of the
// wave. Any later eviction waits on the maximum victim reader fence (or keeps
// the conservative full-stream synchronize fallback when a unit is untracked),
// so submitted wave work is race-free without a blind drain.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/common/read_only_buffer_manager.h"

namespace luisa::qwen4
{

// One uploaded persistent tensor: exactly one of the storage forms is
// populated (data+scales for packed matrices, f32 for dense 1-D/conv).
struct Qwen4PersistentTensor {
    compute::BufferView<uint32_t> data;   // packed words (bf16/fp8/q8_0/w4)
    compute::BufferView<float> scales;    // FP32 scales (fp8/q8_0/w4)
    compute::BufferView<float> f32;       // dense F32 (1-D norms/biases, conv)
    uint32_t rows{0};
    uint32_t cols{0};// 1 for 1-D
    WeightStorage storage{WeightStorage::f32_dense};
    uint32_t scale_group{0};// 64 fp8, 32 q8_0, w4 group; 0 otherwise
    bool is_f32{false};
};

// Per-expert blob geometry: one contiguous [gate_up | down | scales] packing
// with 256-byte-aligned sub-regions (Plan 01 section 3.1).
struct Qwen4ExpertLayout {
    Qwen4WeightFormat format{Qwen4WeightFormat::bf16};
    uint32_t scale_group{0};
    uint64_t gate_up_rows{0};// 2 * moe_intermediate_size
    uint64_t gate_up_cols{0};// hidden_size
    uint64_t down_rows{0};   // hidden_size
    uint64_t down_cols{0};   // moe_intermediate_size
    uint64_t gate_up_word_offset{0};
    uint64_t gate_up_words{0};
    uint64_t down_word_offset{0};
    uint64_t down_words{0};
    uint64_t scales_gate_up_word_offset{0};// uint32-word offset of the float scales
    uint64_t scales_gate_up_words{0};
    uint64_t scales_down_word_offset{0};
    uint64_t scales_down_words{0};
    uint64_t total_bytes{0};
    [[nodiscard]] static Result<Qwen4ExpertLayout> compute(const Qwen4Geometry& g, Qwen4WeightFormat format, uint32_t w4_group) noexcept;
};

// Host-only raw Q8_0 source packing result: engine ABI words/scales, copied
// verbatim from GGUF blocks (no dequantize/re-quantize).
struct Qwen4RawQ8Matrix {
    luisa::vector<uint32_t> words;
    luisa::vector<float>    scales;
};

// Raw Q8_0 source -> engine [words | scales] for one canonical matrix. Requires
// every source of `ref` to be Q8_0 and only raw-compatible transforms (none,
// v_head_rows, v_head_cols); fails closed otherwise.
[[nodiscard]] Result<Qwen4RawQ8Matrix> qwen4_pack_q8_0_raw_matrix(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry, const Qwen4TensorRef& ref,
    uint64_t rows, uint64_t cols
) noexcept;

// Raw Q8_0 gate/up/down refs -> one Qwen4ExpertLayout blob (same offsets and
// padding as the FP32 packing path). With `parallel` the three independent
// matrices are packed concurrently into disjoint sub-regions (each worker uses
// its own reusable read scratch and the non-mmap GGUF fallback read is
// serialized); the result is bit-identical either way.
[[nodiscard]] Result<luisa::vector<std::byte>> qwen4_pack_q8_0_raw_expert_blob(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry, const Qwen4ExpertLayout& layout,
    luisa::span<const Qwen4TensorRef> refs, bool parallel = true
) noexcept;

// Resolved device views of one resident expert's sub-regions.
struct Qwen4ExpertViews {
    compute::BufferView<uint32_t> gate_up;
    compute::BufferView<uint32_t> down;
    compute::BufferView<float> scales_gate_up;
    compute::BufferView<float> scales_down;
    uint32_t layer{0};
    uint32_t expert_id{0};
    bool is_mtp{false};
};

// Owns the reopened GGUF reader + copied expert source descriptors used
// by lazy Offload factories (defined in qwen4_weights.cpp).
struct Qwen4LazyExpertContext;

class Qwen4WeightStore
{
public:
    struct Deleter {
        void operator()(Qwen4WeightStore *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4WeightStore, Deleter>;

    // RAII wave: holds one ScopedPin per expert plus the resolved views.
    // Movable, non-copyable; unpin on destruction. The views are valid only
    // while the guard is alive. Submit wave compute BEFORE destroying the
    // guard whenever another wave follows on the same stream.
    class ExpertWaveGuard
    {
    public:
        ExpertWaveGuard() noexcept = default;
        ExpertWaveGuard(ExpertWaveGuard &&) noexcept = default;
        ExpertWaveGuard &operator=(ExpertWaveGuard &&) noexcept = default;
        ExpertWaveGuard(const ExpertWaveGuard &) = delete;
        ExpertWaveGuard &operator=(const ExpertWaveGuard &) = delete;
        ~ExpertWaveGuard() noexcept = default;

        [[nodiscard]] luisa::span<const Qwen4ExpertViews> views() const noexcept { return _views; }
        [[nodiscard]] uint64_t cache_hits() const noexcept { return _cache_hits; }
        [[nodiscard]] uint64_t cache_misses() const noexcept { return _cache_misses; }
        [[nodiscard]] uint64_t evictions_delta() const noexcept { return _evictions_delta; }
        [[nodiscard]] uint64_t upload_bytes_delta() const noexcept { return _upload_bytes_delta; }
        [[nodiscard]] uint32_t layer() const noexcept { return _layer; }
        [[nodiscard]] bool is_mtp() const noexcept { return _is_mtp; }

        // PR-7B: the wave's grouped G1/G2 commands were submitted on the main
        // stream; signal the manager reader timeline after them and assign the
        // returned fence to every unit of this wave (replacing the untracked
        // state set by prepare/pin/view acquisition). Must be called on every
        // wave path before this guard is destroyed; a moved-from or already
        // marked guard is a no-op returning 0. Returns the assigned fence.
        [[nodiscard]] uint64_t mark_submitted() noexcept;

    private:
        friend class Qwen4WeightStore;
        Qwen4WeightStore *_store{nullptr};
        luisa::vector<luisa::qwen::ReadOnlyBufferManager::ScopedPin> _pins;
        luisa::vector<Qwen4ExpertViews> _views;
        luisa::vector<uint32_t> _unit_indices;
        bool _submitted{false};
        uint64_t _cache_hits{0};
        uint64_t _cache_misses{0};
        uint64_t _evictions_delta{0};
        uint64_t _upload_bytes_delta{0};
        uint32_t _layer{0};
        bool _is_mtp{false};
    };

    // Pure host planner (no device): derives the ReadOnlyBufferManager
    // schedule config from the budget and the probed tile size. Fails closed:
    // invalid_argument for a non-tile-multiple page hint or a Vulkan page
    // count above 3072 with an explicit hint; out_of_memory (itemized) when
    // the budget cannot hold persistent + one expert page.
    [[nodiscard]] static Result<luisa::qwen::ReadOnlyBufferScheduleConfig>
    compute_schedule_config(const Qwen4Geometry& geom, const Qwen4WeightConfig& cfg, uint32_t tile_size_bytes, uint64_t persistent_bytes, uint64_t expert_blob_bytes, bool is_vulkan) noexcept;

    // Build the store from a validated checkpoint. Every persistent tensor is
    // eagerly decoded (F32/BF16/Q8_0 source) and packed into the configured
    // format. Real-GGUF routed experts scheduled for Offload are registered as
    // LAZY factories: each factory owns a REOPENED shard set plus copied
    // geometry/source descriptors and packs exactly one expert on page-in
    // (host RAM tracks residency, not all 10,240 experts). --no-offload and
    // mock experts remain eager. The passed gguf/model only need to live
    // through this call.
    [[nodiscard]] static Result<Ptr> create(compute::Device& device, compute::Stream& stream, const GgufSplitSet& gguf, const Qwen4Model& model, const Qwen4WeightConfig& config) noexcept;
    // Same, sourcing FP32 master weights from a mock checkpoint.
    [[nodiscard]] static Result<Ptr> create_from_mock(compute::Device& device, compute::Stream& stream, const Qwen4MockCheckpoint& mock, const Qwen4WeightConfig& config) noexcept;
    // Out-of-line: destroys the lazy factory context (incomplete in this header).
    ~Qwen4WeightStore() noexcept;
    Qwen4WeightStore(const Qwen4WeightStore &) = delete;
    Qwen4WeightStore &operator=(const Qwen4WeightStore &) = delete;

    [[nodiscard]] const Qwen4PersistentTensor *persistent(
        Qwen4TensorRole role, uint32_t layer = kQwen4GlobalLayer
    ) const noexcept;
    // Wave acquisition (see the class note). Fails closed before evicting
    // anything: invalid_argument for an out-of-range expert, out_of_memory
    // when the deduplicated wave exceeds max_wave_experts().
    [[nodiscard]] Result<ExpertWaveGuard> acquire_expert_wave(
        uint32_t layer, bool is_mtp, luisa::span<const uint32_t> expert_ids
    ) noexcept;
    [[nodiscard]] bool     is_expert_resident(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept;
    // PR-6A: STABLE VIRTUAL VIEW of one expert's whole blob [total_bytes]
    // WITHOUT forcing residency and WITHOUT updating the LRU/access counters.
    // The address is stable for the whole schedule lifetime (dense Persistent
    // arenas never move; sparse Offload arenas keep their reserved virtual
    // range across map/unmap), which is what the expert device directory needs
    // to reference every blob once. `device_address` is the blob's first-byte
    // native device address on CUDA (0 on DX/VK).
    // DEREFERENCING REQUIRES AN EXTERNAL RESIDENCY GUARANTEE: the caller must
    // hold an acquired wave (or the expert must be Persistent) for the whole
    // time any command reading it is in flight. This is NOT a replacement for
    // acquire_expert_wave / get_buffer_view, which enforce residency.
    // Fails closed (invalid_argument for a bad layer/expert id or an absent MTP
    // channel; not_found from the manager when the name is unknown).
    struct ExpertVirtualView {
        compute::BufferView<uint32_t> view{};
        uint64_t device_address{0u};
        uint64_t byte_size{0u};
    };
    [[nodiscard]] Result<ExpertVirtualView> expert_virtual_view(
        uint32_t layer, bool is_mtp, uint32_t expert_id
    ) const noexcept;
    [[nodiscard]] uint32_t max_wave_experts() const noexcept { return _max_wave_experts; }
    // Dynamic importance heuristic (Plan 01 section 3.4): EMA-update the hit
    // score of every expert of the layer and push it to the manager.
    [[nodiscard]] Status                           record_router_hits(uint32_t layer, bool is_mtp, luisa::span<const uint32_t> expert_ids) noexcept;
    [[nodiscard]] luisa::qwen::ReadOnlyBufferStats buffer_stats() const noexcept;
    void trim_free_heaps() noexcept;
    [[nodiscard]] const Qwen4Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] Qwen4WeightFormat weight_format() const noexcept { return _format; }
    [[nodiscard]] const Qwen4ExpertLayout &expert_layout() const noexcept { return _expert_layout; }
    [[nodiscard]] uint64_t persistent_bytes() const noexcept { return _persistent_bytes; }
    [[nodiscard]] uint64_t offload_logical_bytes() const noexcept { return _offload_logical_bytes; }
    [[nodiscard]] uint64_t total_expert_count() const noexcept { return _total_experts; }
    [[nodiscard]] bool has_mtp() const noexcept { return _has_mtp; }
    [[nodiscard]] uint64_t cache_hits() const noexcept { return _cache_hits; }
    [[nodiscard]] uint64_t cache_misses() const noexcept { return _cache_misses; }

    // PR-9A: cumulative unique router hit counts per expert (canonical order:
    // trunk layers then the MTP layer; one increment per unique selected
    // expert per layer/forward, alongside the EMA).
    [[nodiscard]] luisa::span<const uint64_t> expert_hit_counts() const noexcept { return _expert_hit_counts; }
    // PR-9A: hot-expert pin selection. `profile_hits` is the canonical hit
    // table (trunk layers then optional MTP layer). Returns the feasible hot
    // prefix per group (round-robin across groups, ranked by hits desc then
    // expert_id asc) while reserving `dynamic_reserve_ratio` of the non-pinned
    // pages and at least one maximum decode wave (`moe_top_k` experts).
    // Fails closed (out_of_memory, detail "min_dynamic_pages") when pins plus
    // the reserve cannot fit the budget.
    struct ResidencyPlan {
        luisa::vector<Qwen4ExpertPin> pins;
        uint32_t pages_per_expert{0u};
        uint32_t max_physical_pages{0u};
        uint32_t pinned_pages{0u};
        uint32_t reserve_pages{0u};
        uint32_t wave_pages{0u};
    };
    [[nodiscard]] static Result<ResidencyPlan> plan_hot_expert_pins(
        const Qwen4Geometry& geometry, bool has_mtp,
        luisa::span<const uint64_t> profile_hits,
        uint64_t page_bytes, uint64_t expert_blob_bytes,
        uint64_t max_physical_pages, float dynamic_reserve_ratio
    ) noexcept;

private:
    Qwen4WeightStore() noexcept = default;
    [[nodiscard]] Status schedule_impl(compute::Device& device, compute::Stream& stream, luisa::vector<luisa::qwen::ReadOnlyBufferRequest>&& requests, const Qwen4WeightConfig& config, uint64_t persistent_bytes, uint64_t expert_blob_bytes, const luisa::qwen::ReadOnlyBufferScheduleConfig* schedule_override = nullptr) noexcept;
    // O(1) persistent() lookup: one slot per (layer slot, role). The layer slot
    // is `layer`, with kQwen4GlobalLayer mapped to `num_layers`; the role count
    // is derived from the roles actually registered, so a new Qwen4TensorRole
    // value enlarges the index automatically. Called at the end of create() and
    // create_from_mock(), after _persistent/_persistent_roles are populated.
    void rebuild_persistent_index() noexcept;
    // Sizes the reuse-only hot-path scratch (wave dedup stamps, router-hit
    // stamps, last pushed importance). No allocation happens per wave or per
    // router-hit update afterwards.
    void init_hot_scratch() noexcept;
    [[nodiscard]] const luisa::string& expert_name(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept;
    [[nodiscard]] Qwen4ExpertViews     resolve_expert_views(const luisa::string& name, uint32_t layer, bool is_mtp, uint32_t expert_id) noexcept;

    // Declared before _manager: the manager (and its factories) is
    // destroyed first, so the factory context always outlives it.
    luisa::unique_ptr<Qwen4LazyExpertContext> _lazy_experts;
    luisa::qwen::ReadOnlyBufferManager _manager;
    Qwen4Geometry _geometry{};
    Qwen4WeightFormat _format{Qwen4WeightFormat::bf16};
    Qwen4ExpertLayout _expert_layout{};
    bool _has_mtp{false};
    // Persistent tensors indexed parallel to _persistent_keys (role, layer).
    luisa::vector<Qwen4PersistentTensor> _persistent;
    luisa::vector<Qwen4TensorRole> _persistent_roles;
    luisa::vector<uint32_t> _persistent_layers;
    // (layer_slot * _persistent_role_count + role) -> index into _persistent,
    // UINT32_MAX when absent. layer_slot == num_layers holds the global/MTP set.
    luisa::vector<uint32_t> _persistent_index;
    uint32_t _persistent_role_count{0};
    // Expert names indexed by (is_mtp ? trunk_count + e : layer * experts + e).
    luisa::vector<luisa::string> _expert_names;
    luisa::vector<float> _expert_importance_ema;
    // PR-9A: cumulative unique hit count per expert (canonical order).
    luisa::vector<uint64_t> _expert_hit_counts;
    // Reuse-only scratch of acquire_expert_wave (no per-wave heap traffic and
    // no per-wave O(experts) clear: _wave_seen_stamp holds a call stamp).
    luisa::vector<uint32_t> _wave_unique_ids;
    luisa::vector<uint32_t> _wave_seen_stamp;
    uint32_t _wave_stamp{0u};
    luisa::vector<luisa::string_view> _wave_names;
    // Reuse-only scratch of record_router_hits (epoch-stamped hit marks).
    luisa::vector<uint32_t> _hit_stamp;
    uint32_t _hit_epoch{0u};
    // Last importance pushed to the manager per expert (1.0f == the request
    // default), so unchanged scores skip the manager call entirely.
    luisa::vector<float> _expert_importance_last;
    // W7: expert index (is_mtp ? trunk + e : layer * experts + e) -> manager
    // buffer_index, resolved once at schedule time. Reuse-only scratch buffers
    // carry one bulk importance update per record_router_hits call.
    luisa::vector<uint32_t> _expert_buffer_indices;
    luisa::vector<uint32_t> _importance_update_indices;
    luisa::vector<float> _importance_update_values;
    uint64_t _total_experts{0};
    uint64_t _persistent_bytes{0};
    uint64_t _offload_logical_bytes{0};
    uint32_t _max_wave_experts{0};
    uint32_t _experts_per_layer{0};
    uint64_t _cache_hits{0};
    uint64_t _cache_misses{0};
};

}// namespace luisa::qwen4
