#pragma once
// Qwen3.5 training -- host configuration, JSON serialization and runtime switches.

#include <cstdint>

#include <luisa/core/stl/string.h>

#include "inference/common/host_core.h"

namespace luisa::qwen::train
{

using luisa::qwen::Result;
using luisa::qwen::Status;
using luisa::qwen::StatusCode;

enum class ComputePrecision : uint8_t
{
    fp32 = 0,
    bf16 = 1
};
enum class OptimizerKind : uint8_t
{
    adamw      = 0,
    adamw_8bit = 1,
    sgd        = 2
};
enum class SchedulerKind : uint8_t
{
    constant           = 0,
    linear             = 1,
    cosine_with_warmup = 2
};

struct AdamWConfig {
    float lr{ 1e-4f };
    float beta1{ 0.9f };
    float beta2{ 0.999f };
    float eps{ 1e-8f };
    float weight_decay{ 0.01f };
    bool  blockwise_8bit{ false };
};

struct SgdConfig {
    float lr{ 1e-3f };
    float momentum{ 0.0f };
    float weight_decay{ 0.0f };
    bool  nesterov{ false };
};

struct SchedulerConfig {
    SchedulerKind kind{ SchedulerKind::cosine_with_warmup };
    uint64_t      warmup_steps{ 100 };
    uint64_t      total_steps{ 1000 };
    double        min_lr_ratio{ 0.1 };
};

struct PrecisionConfig {
    ComputePrecision compute{ ComputePrecision::bf16 };
    ComputePrecision master_weights{ ComputePrecision::fp32 };
};

inline constexpr uint32_t kLoraTargetAttn = 1u << 0u;
inline constexpr uint32_t kLoraTargetGdn  = 1u << 1u;
inline constexpr uint32_t kLoraTargetFfn  = 1u << 2u;
inline constexpr uint32_t kLoraTargetAll  = kLoraTargetAttn | kLoraTargetGdn | kLoraTargetFfn;

struct LoraConfig {
    bool enabled{false};
    uint32_t rank{16};
    float alpha{32.0f};
    uint32_t target_mask{kLoraTargetAll};
};

struct TrainingConfig {
    OptimizerKind   optimizer_kind{ OptimizerKind::adamw };
    AdamWConfig     adamw{};
    SgdConfig       sgd{};
    SchedulerConfig scheduler{};
    PrecisionConfig precision{};

    uint64_t      max_steps{ 1000 };
    uint32_t      micro_batch_size{ 1 };
    uint32_t      seq_len{ 4096 };
    uint32_t      accum_steps{ 1 };
    float         grad_clip{ 1.0f };
    float         label_smoothing{ 0.0f };
    int32_t       ignore_index{ -100 };
    bool          grad_checkpointing{ true };
    bool          selective_checkpointing{ false };
    LoraConfig    lora{};
    bool          pack_sequences{ true };
    uint64_t      seed{ 1337 };
    uint32_t      log_interval{ 10 };
    uint32_t      save_interval{ 200 };
    uint32_t      flush_layers{ 4 }; // 0 disables mid-step layer flushes (P5 graph capture).
    luisa::string checkpoint_dir;

    [[nodiscard]] Status                        validate() const noexcept;
    [[nodiscard]] Result<luisa::string>         to_json() const;
    [[nodiscard]] static Result<TrainingConfig> from_json(luisa::string_view json);
};

struct TrainProgress {
    uint64_t step{ 0 };
    uint64_t total_steps{ 0 };
    float    loss{ 0.0f };
    float    lr{ 0.0f };
    float    grad_norm{ 0.0f };
    double   elapsed_sec{ 0.0 };
    double   tokens_per_sec{ 0.0 };
    uint64_t vram_bytes{ 0 };
};

struct TrainingRuntimeSwitches {
    bool          disable{ false };
    luisa::string precision{ "bf16" };
    luisa::string attn_bwd{ "flash" };
    luisa::string gdn_bwd{ "chunk_wy" };
    luisa::string gemm_bwd{ "native" };
    bool          deterministic{ true };
    bool          packed_attn{ true };
    bool          fused_opt{ true };
    bool          graph_capture{ true };
    uint32_t      seq_len_override{ 0 };
    uint32_t      flush_layers_override{ 0 };
};

[[nodiscard]] TrainingRuntimeSwitches query_runtime_switches() noexcept;
[[nodiscard]] Status                  check_training_enabled() noexcept;

} // namespace luisa::qwen::train
