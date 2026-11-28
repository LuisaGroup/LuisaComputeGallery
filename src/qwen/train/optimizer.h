#pragma once
// Host orchestration for deterministic global grad clipping and fused optimizer
// steps over arena parameters and vocab-sharded tied embeddings.

#include <cstdint>
#include <utility>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "train/kernels/kernels_opt.h"
#include "train/param_registry.h"

namespace luisa::qwen::train {

class Optimizer {
public:
    Optimizer() noexcept = default;
    [[nodiscard]] Status create(compute::Device &device, compute::Stream &stream,
                                const TrainingConfig &config) noexcept;
    [[nodiscard]] Status compute_grad_norm(compute::Stream &stream,
                                           ParameterRegistry &registry,
                                           float max_norm);
    [[nodiscard]] Status step(compute::Stream &stream, ParameterRegistry &registry,
                              float lr, uint64_t step_index);
    [[nodiscard]] Status zero_grad(compute::Stream &stream, ParameterRegistry &registry);

    [[nodiscard]] compute::BufferView<float> stats() const noexcept { return _stats.view(); }

private:
    template<typename Kernel>
    using ShaderFor = decltype(std::declval<compute::Device &>().compile(std::declval<Kernel>()));

    [[nodiscard]] Status _step_one(compute::Stream &stream,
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

    compute::Device *_device{nullptr};
    TrainingConfig _config{};
    ShaderFor<kernels::TrainGradNormSqPartialKernel> _grad_partial;
    ShaderFor<kernels::TrainGradNormFinalizeKernel> _grad_finalize;
    ShaderFor<kernels::TrainZeroF32Kernel> _zero;
    ShaderFor<kernels::TrainAdamWStepKernel> _adamw_f32;
    ShaderFor<kernels::TrainAdamWStepKernel> _adamw_bf16;
    ShaderFor<kernels::TrainAdamW8BitStepKernel> _adamw_8bit_f32;
    ShaderFor<kernels::TrainAdamW8BitStepKernel> _adamw_8bit_bf16;
    ShaderFor<kernels::TrainSgdStepKernel> _sgd[8];
    ShaderFor<kernels::TrainSyncALogKernel> _sync_a_log;
    compute::Buffer<float> _stats;
    compute::Buffer<float> _partials;
    compute::Buffer<float> _dummy_f32;
    compute::Buffer<uint32_t> _dummy_u32;
    size_t _partial_capacity{0u};
};

}// namespace luisa::qwen::train
