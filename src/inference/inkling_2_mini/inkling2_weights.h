#pragma once
// Inkling-2-Mini -- device weight store with Rule-1 sparse MoE offloading.
//
// Rule 1 (the hardware cannot hold the full model):
//  * EVERY non-MoE tensor (embedding, LM head, attention/conv projections, norms,
//    routers, loop control weights and the persistent expert bias) is a
//    ReadOnlyBufferType::Persistent dense arena: always resident, never evicted.
//  * ONLY the routed MoE experts (num_physical_layers x moe_num_experts) are
//    ReadOnlyBufferType::Offload sparse units, each ONE named buffer
//    ("P<physical_layer>.E<expert>") holding the atomic blob
//        [ W_gate_up | W_down | scales_gate_up | scales_down ]
//    with 256-byte-aligned sub-regions.
//  * Because the key is the PHYSICAL layer, the three loop passes over the core
//    share the same expert ids: an expert paged in during pass 0 is served from
//    the LRU cache at zero PCIe cost when it is routed again in pass 1 or 2.
//  * The schedule is strictly on demand: preallocate_budget_ratio = 0.0 and
//    lru_weight = 1.0 / importance_weight = 0.0 (pure LRU). Nothing is loaded
//    before the router selects it, and the ENGINE synchronizes the stream after
//    the router D2H copy before acquiring the wave.
//  * disable_offload registers every expert as Persistent and fails closed with
//    out_of_memory when the budget cannot hold them -- never a silent fallback.
//
// Expert payloads are LAZY: every offloaded expert carries a factory that packs
// exactly one expert on page-in, so host RAM tracks residency instead of all
// num_physical_layers * num_experts experts.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/read_only_buffer_manager.h"
#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_mock.h"
#include "inference/inkling_2_mini/inkling2_model.h"

namespace luisa::inkling2
{

// One uploaded persistent tensor. Exactly one of (data+scales) and f32 is set.
struct Inkling2PersistentTensor
{
    compute::BufferView<uint32_t> data{};
    compute::BufferView<float> scales{};
    compute::BufferView<float> f32{};
    uint32_t rows{0u};
    uint32_t cols{0u};
    Inkling2WeightFormat storage{Inkling2WeightFormat::bf16};
    uint32_t scale_group{0u};
    bool is_dense{false};
};

// One resident expert's resolved sub-region views (valid while pinned).
struct Inkling2ExpertViews
{
    compute::BufferView<uint32_t> gate_up{};
    compute::BufferView<uint32_t> down{};
    compute::BufferView<float> scales_gate_up{};
    compute::BufferView<float> scales_down{};
    uint32_t layer{0u};
    uint32_t expert_id{0u};
};

class Inkling2WeightStore
{
public:
    struct Deleter
    {
        void operator()(Inkling2WeightStore *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Inkling2WeightStore, Deleter>;

    // RAII wave: one ScopedPin per expert plus the resolved views. Destroying the
    // guard unpins, which is only safe AFTER the wave's commands were submitted;
    // the engine submits before the guard goes out of scope.
    class ExpertWaveGuard
    {
    public:
        ExpertWaveGuard() noexcept = default;
        ExpertWaveGuard(ExpertWaveGuard &&) noexcept = default;
        ExpertWaveGuard &operator=(ExpertWaveGuard &&) noexcept = default;
        ExpertWaveGuard(const ExpertWaveGuard &) = delete;
        ExpertWaveGuard &operator=(const ExpertWaveGuard &) = delete;
        ~ExpertWaveGuard() noexcept = default;

        [[nodiscard]] luisa::span<const Inkling2ExpertViews> views() const noexcept { return _views; }
        [[nodiscard]] uint64_t cache_hits() const noexcept { return _cache_hits; }
        [[nodiscard]] uint64_t cache_misses() const noexcept { return _cache_misses; }
        [[nodiscard]] uint64_t evictions_delta() const noexcept { return _evictions_delta; }
        [[nodiscard]] uint64_t upload_bytes_delta() const noexcept { return _upload_bytes_delta; }
        [[nodiscard]] uint32_t layer() const noexcept { return _layer; }

    private:
        friend class Inkling2WeightStore;
        Inkling2WeightStore *_store{nullptr};
        luisa::vector<luisa::inference::ReadOnlyBufferManager::ScopedPin> _pins;
        luisa::vector<Inkling2ExpertViews> _views;
        uint64_t _cache_hits{0u};
        uint64_t _cache_misses{0u};
        uint64_t _evictions_delta{0u};
        uint64_t _upload_bytes_delta{0u};
        uint32_t _layer{0u};
    };

    // Pure-host planner: derives the ReadOnlyBufferManager schedule config from
    // the budget, the persistent footprint and the probed sparse tile size.
    // Fails closed (out_of_memory) when the budget cannot hold the persistent set
    // plus at least one expert unit.
    [[nodiscard]] static Result<luisa::inference::ReadOnlyBufferScheduleConfig> compute_schedule_config(
        const Inkling2Geometry &geometry, const Inkling2WeightConfig &config,
        uint32_t sparse_tile_bytes, uint64_t persistent_bytes, uint64_t expert_bytes,
        bool is_vulkan) noexcept;

    // `owned_model` (optional): when provided, the store takes ownership of this
    // already-loaded model instead of reopening the GGUF a second time.
    [[nodiscard]] static Result<Ptr> create(compute::Device &device, compute::Stream &stream,
                                            const Inkling2Model &model,
                                            const Inkling2WeightConfig &config,
                                            Inkling2Model::Ptr owned_model = {}) noexcept;
    [[nodiscard]] static Result<Ptr> create_from_mock(compute::Device &device, compute::Stream &stream,
                                                      const Inkling2MockCheckpoint &mock,
                                                      const Inkling2WeightConfig &config) noexcept;
    [[nodiscard]] static Result<Ptr> create_from_perf_mock(compute::Device &device,
                                                           compute::Stream &stream,
                                                           const Inkling2PerfMockProvider &provider,
                                                           const Inkling2WeightConfig &config) noexcept;
    ~Inkling2WeightStore() noexcept = default;
    Inkling2WeightStore(const Inkling2WeightStore &) = delete;
    Inkling2WeightStore &operator=(const Inkling2WeightStore &) = delete;

    [[nodiscard]] const Inkling2PersistentTensor *persistent(Inkling2TensorRole role,
                                                             uint32_t layer) const noexcept;
    [[nodiscard]] Result<ExpertWaveGuard> acquire_expert_wave(
        uint32_t layer, luisa::span<const uint32_t> expert_ids) noexcept;
    [[nodiscard]] bool is_expert_resident(uint32_t layer, uint32_t expert) const noexcept;

    [[nodiscard]] uint32_t max_wave_experts() const noexcept { return _max_wave_experts; }
    [[nodiscard]] uint32_t page_bytes() const noexcept { return _page_bytes; }
    [[nodiscard]] const Inkling2Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] Inkling2WeightFormat weight_format() const noexcept { return _format; }
    [[nodiscard]] uint32_t weight_group() const noexcept { return _group; }
    [[nodiscard]] const Inkling2ExpertLayout &expert_layout() const noexcept { return _expert_layout; }
    [[nodiscard]] uint64_t persistent_bytes() const noexcept { return _persistent_bytes; }
    [[nodiscard]] uint64_t expert_bytes() const noexcept { return _expert_layout.total_bytes; }
    [[nodiscard]] uint64_t offload_logical_bytes() const noexcept { return _offload_logical_bytes; }
    [[nodiscard]] uint64_t cache_hits() const noexcept { return _cache_hits; }
    [[nodiscard]] uint64_t cache_misses() const noexcept { return _cache_misses; }
    [[nodiscard]] uint64_t evictions() const noexcept { return _manager.stats().eviction_count; }
    [[nodiscard]] uint64_t upload_bytes() const noexcept { return _manager.stats().upload_bytes; }
    [[nodiscard]] luisa::inference::ReadOnlyBufferStats buffer_stats() const noexcept { return _manager.stats(); }
    void trim_free_heaps() noexcept { _manager.trim_free_heaps(); }
    void shutdown() noexcept { _manager.reset(); }

private:
    enum class SourceKind : uint32_t
    {
        mock = 0,
        gguf = 1,
        perf = 2,
    };

    // Host-side description of one persistent tensor; the manager is scheduled
    // from the request list built in the same order.
    struct PersistentSpec
    {
        Inkling2TensorRole role{Inkling2TensorRole::token_embd};
        uint32_t layer_slot{0u};// physical layer, or num_physical_layers for a global role
        uint32_t rows{0u};
        uint32_t cols{0u};
        Inkling2WeightFormat storage{Inkling2WeightFormat::bf16};
        uint32_t group{0u};
        bool dense{false};
    };

    Inkling2WeightStore() noexcept = default;
    [[nodiscard]] Status build(compute::Device &device, compute::Stream &stream,
                               luisa::vector<luisa::inference::ReadOnlyBufferRequest> &&requests,
                               luisa::vector<PersistentSpec> &&specs,
                               const Inkling2WeightConfig &config,
                               uint64_t persistent_bytes, uint64_t expert_bytes) noexcept;
    [[nodiscard]] const luisa::string &expert_name(uint32_t layer, uint32_t expert) noexcept;
    [[nodiscard]] Result<luisa::vector<std::byte>> pack_expert(uint32_t layer, uint32_t expert) const noexcept;

    luisa::inference::ReadOnlyBufferManager _manager;
    Inkling2Geometry _geometry{};
    Inkling2WeightFormat _format{Inkling2WeightFormat::bf16};
    uint32_t _group{0u};
    Inkling2WeightConfig _config{};
    Inkling2ExpertLayout _expert_layout{};
    SourceKind _source_kind{SourceKind::mock};
    // Exactly one payload source is owned (the factories capture this store).
    luisa::unique_ptr<Inkling2MockCheckpoint> _mock_source;
    Inkling2Model::Ptr _model_source;
    Inkling2PerfMockProvider::Ptr _perf_source;
    // Non-owning view of the provider passed to create_from_perf_mock(); the
    // caller keeps it alive for the store's lifetime (the lazy factories read it).
    const Inkling2PerfMockProvider *_perf_source_ptr{nullptr};
    // Persistent tensors indexed by role * (L_phys + 1) + layer_slot.
    luisa::vector<Inkling2PersistentTensor> _persistent;
    luisa::vector<uint32_t> _persistent_layer_slots;
    luisa::vector<Inkling2TensorRole> _persistent_roles;
    luisa::vector<luisa::string> _expert_names;
    uint64_t _persistent_bytes{0u};
    uint64_t _offload_logical_bytes{0u};
    uint32_t _page_bytes{0u};
    uint32_t _max_wave_experts{0u};
    uint64_t _cache_hits{0u};
    uint64_t _cache_misses{0u};
};

}// namespace luisa::inkling2
