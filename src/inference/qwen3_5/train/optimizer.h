#pragma once
// Host orchestration for deterministic global grad clipping and fused optimizer
// steps over arena parameters and vocab-sharded tied embeddings.

#include <cstdint>
#include <utility>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>

#include "inference/common/command_batch.h"
#include "train/kernels/kernels_opt.h"
#include "train/param_registry.h"

namespace luisa::qwen::train {

class Optimizer {
public:
    Optimizer() noexcept = default;
    [[nodiscard]] Status create(compute::Device &device, compute::Stream &stream,
                                const TrainingConfig &config) noexcept;
    [[nodiscard]] Status reserve(compute::Stream &stream, const ParameterRegistry &registry);
    [[nodiscard]] Status upload_step_params(compute::Stream &stream, float lr,
                                            uint64_t step_index, float max_norm,
                                            float grad_scale = 1.0f);
    void mark_synced() noexcept { _step_params_inflight = 0u; }
    [[nodiscard]] Status compute_grad_norm(compute::Stream &stream,
                                           ParameterRegistry &registry,
                                           float max_norm);
    [[nodiscard]] Status compute_grad_norm(QwenCommandBatch &batch,
                                           ParameterRegistry &registry,
                                           float max_norm);
    [[nodiscard]] Status step(compute::Stream &stream, ParameterRegistry &registry,
                              float lr, uint64_t step_index);
    [[nodiscard]] Status step(QwenCommandBatch &batch, ParameterRegistry &registry,
                              float lr, uint64_t step_index);
    [[nodiscard]] Status zero_grad(compute::Stream &stream, ParameterRegistry &registry);
    [[nodiscard]] Status zero_grad(QwenCommandBatch &batch, ParameterRegistry &registry);

    [[nodiscard]] compute::BufferView<float> stats() const noexcept { return _stats.view(); }
    [[nodiscard]] compute::BufferView<float> step_params() const noexcept { return _step_params.view(); }
    [[nodiscard]] bool capture_compatible(const ParameterRegistry &registry) const noexcept;

private:
    template<typename Kernel>
    using ShaderFor = decltype(std::declval<compute::Device &>().compile(std::declval<Kernel>()));

    [[nodiscard]] Status _step_one(QwenCommandBatch &batch,
                                   compute::BufferView<float> master,
                                   compute::BufferView<float> grad,
                                   compute::BufferView<float> m1,
                                   compute::BufferView<float> m2,
                                   compute::BufferView<uint32_t> m1_u8,
                                   compute::BufferView<uint32_t> m2_u8,
                                   compute::BufferView<float> m1_scales,
                                   compute::BufferView<float> m2_scales,
                                   const ParamComputeView &compute_w,
                                   uint64_t element_offset, uint64_t count,
                                   float weight_decay, float lr, uint32_t step_index);
    [[nodiscard]] Status _step_vec4(QwenCommandBatch &batch,
                                    compute::BufferView<float> master,
                                    compute::BufferView<float> grad,
                                    compute::BufferView<float> m1,
                                    compute::BufferView<float> m2,
                                    compute::BufferView<uint32_t> m1_u8,
                                    compute::BufferView<uint32_t> m2_u8,
                                    compute::BufferView<float> m1_scales,
                                    compute::BufferView<float> m2_scales,
                                    const ParamComputeView &compute_w,
                                    uint64_t element_offset, uint64_t count,
                                    float weight_decay, float lr, uint32_t step_index,
                                    bool write_compute_f32);
    [[nodiscard]] Status _step_slabs(QwenCommandBatch &batch, ParameterRegistry &registry,
                                     float lr, uint32_t step_index);
    [[nodiscard]] Status _step_entries(QwenCommandBatch &batch, ParameterRegistry &registry,
                                       float lr, uint32_t step_index);
    [[nodiscard]] size_t _required_partials(const ParameterRegistry &registry) const noexcept;
    [[nodiscard]] bool _use_slabs(const ParameterRegistry &registry) const noexcept;
    [[nodiscard]] Status _validate_step(float lr, uint64_t step_index) const noexcept;

    compute::Device *_device{nullptr};
    TrainingConfig _config{};
    bool _fused_opt{true};
    bool _step_params_uploaded{false};
    uint32_t _step_params_inflight{0u};
    float _last_lr{0.0f};
    uint64_t _last_step{1u};
    float _last_max_norm{0.0f};
    float _last_grad_scale{1.0f};
    ShaderFor<kernels::TrainGradNormSqPartialKernel> _grad_partial;
    ShaderFor<kernels::TrainGradNormSqPartialVec4Kernel> _grad_partial_vec4;
    ShaderFor<kernels::TrainGradNormFinalizeDevKernel> _grad_finalize_dev;
    ShaderFor<kernels::TrainZeroF32Kernel> _zero;
    ShaderFor<kernels::TrainZeroF32Vec4Kernel> _zero_vec4;
    ShaderFor<kernels::TrainAdamWStepKernel> _adamw_f32;
    ShaderFor<kernels::TrainAdamWStepKernel> _adamw_bf16;
    ShaderFor<kernels::TrainAdamWStepVec4Kernel> _adamw_vec4_f32;
    ShaderFor<kernels::TrainAdamWStepVec4Kernel> _adamw_vec4_f32_shadow;
    ShaderFor<kernels::TrainAdamWStepVec4Kernel> _adamw_vec4_bf16;
    ShaderFor<kernels::TrainAdamW8BitStepKernel> _adamw_8bit_f32;
    ShaderFor<kernels::TrainAdamW8BitStepKernel> _adamw_8bit_bf16;
    ShaderFor<kernels::TrainAdamW8BitStepVec4Kernel> _adamw_8bit_vec4_f32;
    ShaderFor<kernels::TrainAdamW8BitStepVec4Kernel> _adamw_8bit_vec4_f32_shadow;
    ShaderFor<kernels::TrainAdamW8BitStepVec4Kernel> _adamw_8bit_vec4_bf16;
    ShaderFor<kernels::TrainSgdStepKernel> _sgd[8];
    ShaderFor<kernels::TrainSgdStepVec4Kernel> _sgd_vec4[12];
    ShaderFor<kernels::TrainSyncALogKernel> _sync_a_log;
    compute::Buffer<float> _stats;
    compute::Buffer<float> _step_params;
    compute::Buffer<float> _pinned_step_params[4];
    bool _pinned_step_ready{false};
    compute::PinnedMemoryExt *_pinned_ext{nullptr};
    compute::Buffer<float> _partials;
    compute::Buffer<float> _dummy_f32;
    compute::Buffer<uint32_t> _dummy_u32;
    compute::Buffer<float4> _dummy_f32_vec4;
    compute::Buffer<uint2> _dummy_u32_vec2;
    size_t _partial_capacity{0u};
};

}// namespace luisa::qwen::train
