#pragma once
// Qwen3.5 training -- canonical parameter inventory, vocab sharding and arena layout.

#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/qwen3_5/model.h"
#include "inference/qwen3_5/weights.h"
#include "train/training_config.h"

namespace luisa::qwen::train
{

inline constexpr uint64_t kDefaultMaxStorageBufferRange = 2ULL * 1024ULL * 1024ULL * 1024ULL - 4096ULL;
inline constexpr uint64_t kDefaultMaxParameterSlabBytes = 512ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kParameterAlignmentElements   = 64ULL;
inline constexpr uint32_t kAdamW8BitBlockElements       = 256ULL;
inline constexpr uint32_t kNoParameterSlab              = UINT32_MAX;

struct VocabShardSpec {
    uint64_t vocab_offset{ 0 };
    uint64_t vocab_count{ 0 };
    uint64_t hidden{ 0 };
    uint64_t elem_offset{ 0 };
    uint64_t elem_count{ 0 };
    uint64_t fp32_bytes{ 0 };
};

struct VocabShardPlan {
    uint64_t                      vocab{ 0 };
    uint64_t                      hidden{ 0 };
    uint64_t                      max_storage_buffer_range{ kDefaultMaxStorageBufferRange };
    luisa::vector<VocabShardSpec> shards;
};

[[nodiscard]] Result<VocabShardPlan> plan_vocab_shards(
    uint64_t vocab, uint64_t hidden,
    uint64_t max_storage_buffer_range = kDefaultMaxStorageBufferRange,
    uint32_t min_shards               = 0
);

struct ParameterArenaEntry {
    size_t   parameter_index{ 0 };
    uint32_t slab_index{ kNoParameterSlab };
    uint64_t elem_offset{ 0 };
    uint64_t elem_count{ 0 };
    uint32_t grad_slab_index{ kNoParameterSlab };
    uint64_t grad_elem_offset{ 0 };
    uint32_t opt_m1_slab_index{ kNoParameterSlab };
    uint64_t opt_m1_elem_offset{ 0 };
    uint32_t opt_m2_slab_index{ kNoParameterSlab };
    uint64_t opt_m2_elem_offset{ 0 };
    uint32_t opt_m1_scale_slab_index{ kNoParameterSlab };
    uint32_t opt_m2_scale_slab_index{ kNoParameterSlab };
    uint64_t opt_m1_scale_offset{ 0 };
    uint64_t opt_m2_scale_offset{ 0 };
};

// One layout slab describes the same independent parameter range in each state
// arena (master, grad, m1, m2). FP32 offsets are elements; 8-bit m1/m2 offsets
// and extents are packed uint32 words (four little-endian byte codes per word).
// The byte cap applies independently to every allocation in the slab; grad/opt
// members are absent when their size is zero.
struct ParameterArenaSlab {
    bool trainable{ false };
    bool apply_weight_decay{ false };
    bool is_bf16_compute{ false };
    bool is_a_log_slab{ false };
    uint64_t compute_bf16_words{ 0 };
    uint64_t compute_f32_elements{ 0 };
    uint64_t master_elements{ 0 };
    uint64_t grad_elements{ 0 };
    uint64_t opt_m1_elements{ 0 };
    uint64_t opt_m2_elements{ 0 };
    uint64_t opt_m1_scale_elements{ 0 };
    uint64_t opt_m2_scale_elements{ 0 };

    [[nodiscard]] uint64_t master_bytes() const noexcept { return master_elements * sizeof(float); }
    [[nodiscard]] uint64_t grad_bytes() const noexcept { return grad_elements * sizeof(float); }
};

struct ParameterArenaPlan {
    luisa::vector<ParameterArenaEntry> entries;
    luisa::vector<ParameterArenaSlab>  slabs;
    VocabShardPlan                     vocab;

    uint64_t total_parameter_elements{ 0 };
    uint64_t trainable_parameter_elements{ 0 };
    uint64_t master_fp32_bytes{ 0 };
    uint64_t grad_fp32_bytes{ 0 };
    uint64_t optimizer_fp32_bytes{ 0 };
    uint64_t optimizer_8bit_bytes{ 0 };
    uint64_t optimizer_scale_fp32_bytes{ 0 };
    uint64_t bf16_compute_bytes{ 0 };
    uint64_t fp32_compute_bytes{ 0 };

    [[nodiscard]] uint64_t fp32_memory_bytes() const noexcept
    {
        return master_fp32_bytes + grad_fp32_bytes + optimizer_fp32_bytes + optimizer_scale_fp32_bytes;
    }
    [[nodiscard]] uint64_t slab_count() const noexcept { return slabs.size() + vocab.shards.size(); }
};

struct ParamComputeView {
    WeightStorage                 storage{ WeightStorage::f32_dense };
    compute::BufferView<float>    f32;
    compute::BufferView<uint32_t> packed;
    compute::BufferView<float>    scales;
    uint32_t                      group{0u};
};

struct ParamShard {
    VocabShardSpec               spec;
    compute::BufferView<float>   master_f32;
    compute::BufferView<float>   grad;
    compute::BufferView<float>   opt_m1;
    compute::BufferView<float>   opt_m2;
    compute::BufferView<uint32_t> opt_m1_u8;
    compute::BufferView<uint32_t> opt_m2_u8;
    compute::BufferView<float>   opt_m1_scales;
    compute::BufferView<float>   opt_m2_scales;
};

struct ParamEntry {
    luisa::string           name;
    luisa::string           hf_name;
    QwenTensorRole          role{ QwenTensorRole::token_embd };
    uint64_t                layer{ UINT64_MAX };
    luisa::vector<uint64_t> dims;
    uint64_t                element_count{ 0 };
    bool                    requires_grad{ true };
    bool                    apply_weight_decay{ false };
    bool                    is_a_log_param{ false };
    bool                    is_lora_param{ false };
    bool                    lora_is_b{ false };

    // Non-embedding entries use these views. token_embd is represented once,
    // with its state split across `shards` and no unsharded state views.
    compute::BufferView<float>   master_f32;
    ParamComputeView             compute_w;
    compute::BufferView<float>   grad;
    compute::BufferView<float>   opt_m1;
    compute::BufferView<float>   opt_m2;
    compute::BufferView<uint32_t> opt_m1_u8;
    compute::BufferView<uint32_t> opt_m2_u8;
    compute::BufferView<float>   opt_m1_scales;
    compute::BufferView<float>   opt_m2_scales;
    luisa::vector<ParamShard>    shards;
};

struct ParameterDeviceSlab {
    compute::Buffer<float>    master_f32;
    compute::Buffer<uint32_t> compute_bf16;
    compute::Buffer<float>    compute_f32;
    compute::Buffer<float>   grad;
    compute::Buffer<float>   opt_m1;
    compute::Buffer<float>   opt_m2;
    compute::Buffer<uint32_t> opt_m1_u8;
    compute::Buffer<uint32_t> opt_m2_u8;
    compute::Buffer<float>   opt_m1_scales;
    compute::Buffer<float>   opt_m2_scales;
};

struct ParameterDeviceShard {
    compute::Buffer<float>   master_f32;
    compute::Buffer<float>   grad;
    compute::Buffer<float>   opt_m1;
    compute::Buffer<float>   opt_m2;
    compute::Buffer<uint32_t> opt_m1_u8;
    compute::Buffer<uint32_t> opt_m2_u8;
    compute::Buffer<float>   opt_m1_scales;
    compute::Buffer<float>   opt_m2_scales;
};

[[nodiscard]] Result<luisa::vector<uint64_t>> qwen_training_tensor_dims(
    const Qwen35Geometry& geom, QwenTensorRole role
);
[[nodiscard]] Result<luisa::vector<ParamEntry>> build_parameter_inventory(const Qwen35Geometry& geom);
[[nodiscard]] luisa::string                     qwen_hf_param_name(QwenTensorRole role, uint64_t layer = UINT64_MAX);
[[nodiscard]] bool                              qwen_role_apply_weight_decay(QwenTensorRole role) noexcept;
[[nodiscard]] float                             ssm_a_to_a_log(float value) noexcept;
[[nodiscard]] float                             a_log_to_ssm_a(float value) noexcept;

[[nodiscard]] Result<ParameterArenaPlan> plan_parameter_arena(
    luisa::span<const ParamEntry> entries, const TrainingConfig& cfg,
    uint64_t max_storage_buffer_range = kDefaultMaxStorageBufferRange,
    uint64_t max_slab_bytes           = kDefaultMaxParameterSlabBytes
);

class ParameterRegistry
{
public:
    ParameterRegistry() noexcept = default;

    [[nodiscard]] static Result<ParameterRegistry> build_plan(
        const Qwen35Geometry& geom, const TrainingConfig& cfg,
        uint64_t max_storage_buffer_range = kDefaultMaxStorageBufferRange
    );

    [[nodiscard]] Status allocate_device(compute::Device& device, compute::Stream& stream, const QwenDeviceWeights& weights);

    [[nodiscard]] Status set_requires_grad(luisa::string_view name, bool requires_grad);
    [[nodiscard]] Status set_requires_grad(QwenTensorRole role, uint64_t layer, bool requires_grad);
    [[nodiscard]] Status freeze_all();
    [[nodiscard]] Status unfreeze_layer(uint64_t layer);

    [[nodiscard]] luisa::span<const ParamEntry> entries() const noexcept { return _entries; }
    [[nodiscard]] luisa::span<ParamEntry>       entries() noexcept { return _entries; }
    [[nodiscard]] const ParamEntry*             find(luisa::string_view name) const noexcept;
    [[nodiscard]] ParamEntry*                   find(luisa::string_view name) noexcept;
    [[nodiscard]] ParamEntry*                   lora_a(QwenTensorRole role, uint64_t layer) noexcept;
    [[nodiscard]] ParamEntry*                   lora_b(QwenTensorRole role, uint64_t layer) noexcept;
    [[nodiscard]] const ParameterArenaPlan&     plan() const noexcept { return _plan; }
    [[nodiscard]] const Qwen35Geometry&         geometry() const noexcept { return _geometry; }
    [[nodiscard]] const TrainingConfig&         config() const noexcept { return _config; }
    [[nodiscard]] bool                          device_allocated() const noexcept { return _allocated; }
    [[nodiscard]] uint64_t                      borrowed_weight_bytes() const noexcept { return _borrowed_weight_bytes; }
    [[nodiscard]] uint64_t                      requires_grad_epoch() const noexcept { return _requires_grad_epoch; }
    [[nodiscard]] bool                          slab_all_trainable(size_t slab_index) const noexcept;
    [[nodiscard]] ParameterDeviceSlab&          device_slab(size_t slab_index) noexcept { return _device_slabs[slab_index]; }
    [[nodiscard]] const ParameterDeviceSlab&    device_slab(size_t slab_index) const noexcept { return _device_slabs[slab_index]; }

private:
    [[nodiscard]] Status      _replan();
    [[nodiscard]] static bool _uses_8bit_optimizer(const TrainingConfig& cfg) noexcept { return cfg.optimizer_kind == OptimizerKind::adamw_8bit || (cfg.optimizer_kind == OptimizerKind::adamw && cfg.adamw.blockwise_8bit); }

    Qwen35Geometry                      _geometry{};
    TrainingConfig                      _config{};
    uint64_t                            _max_storage_buffer_range{ kDefaultMaxStorageBufferRange };
    luisa::vector<ParamEntry>           _entries;
    ParameterArenaPlan                  _plan;
    luisa::vector<ParameterDeviceSlab>  _device_slabs;
    luisa::vector<ParameterDeviceShard> _device_shards;
    bool                                _allocated{ false };
    bool                                _allocation_failed{ false };
    uint64_t                            _borrowed_weight_bytes{ 0u };
    uint64_t                            _requires_grad_epoch{ 0 };
};

} // namespace luisa::qwen::train
