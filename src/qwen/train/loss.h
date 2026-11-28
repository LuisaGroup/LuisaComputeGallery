#pragma once
// Host wrapper for fused cross-entropy and two-pass token/vocab-chunked LM head.
// Chunk scratch is bounded by chunk_rows*vocab; full-model logits are never
// materialized by compute_chunked_lm_head. Device targets must be either
// ignore_index or in [0,vocab); host configuration errors remain recoverable.

#include <cstdint>
#include <utility>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "train/kernels/kernels_loss.h"
#include "train/param_registry.h"

namespace luisa::qwen::train {

struct LmHeadShard {
    ParamComputeView weights;
    compute::BufferView<float> grad;
    uint32_t vocab_offset{0u};
    uint32_t vocab_count{0u};
    bool requires_grad{true};
};

class CrossEntropyLoss {
public:
    CrossEntropyLoss() noexcept = default;
    [[nodiscard]] Status create(compute::Device &device) noexcept;

    [[nodiscard]] Status compute_from_logits(
        compute::Stream &stream, compute::BufferView<float> logits,
        compute::BufferView<int32_t> targets, uint32_t rows, uint32_t vocab,
        int32_t ignore_index, float label_smoothing,
        compute::BufferView<float> loss_out,
        compute::BufferView<float> dlogits_out, float grad_scale = 1.0f);

    [[nodiscard]] Status compute_chunked_lm_head(
        compute::Stream &stream, compute::BufferView<float> hidden,
        luisa::span<const LmHeadShard> lm_head_shards,
        compute::BufferView<int32_t> targets, uint32_t rows,
        uint32_t hidden_dim, uint32_t vocab, uint32_t chunk_rows,
        int32_t ignore_index, float label_smoothing,
        compute::BufferView<float> loss_out,
        compute::BufferView<float> d_hidden_out, bool accumulate_dw,
        float grad_scale = 1.0f, bool backward = true);

    [[nodiscard]] compute::BufferView<float> inv_valid() const noexcept { return _inv_valid.view(); }

private:
    template<typename Kernel>
    using ShaderFor = decltype(std::declval<compute::Device &>().compile(std::declval<Kernel>()));

    [[nodiscard]] Status _ensure_scratch(compute::Stream &stream, uint32_t rows,
                                         uint32_t vocab, uint32_t chunk_rows,
                                         bool chunked);

    compute::Device *_device{nullptr};
    ShaderFor<kernels::TrainCrossEntropyFwdBwdKernel> _cross_entropy;
    ShaderFor<kernels::TrainCrossEntropyReduceLossKernel> _reduce;
    ShaderFor<kernels::TrainScaleBufferByDeviceScalarKernel> _scale;
    ShaderFor<kernels::TrainLmHeadChunkFwdF32Kernel> _lm_fwd_f32;
    ShaderFor<kernels::TrainLmHeadChunkFwdBf16Kernel> _lm_fwd_bf16;
    ShaderFor<kernels::TrainLmHeadChunkDgradF32Kernel> _lm_dgrad_f32;
    ShaderFor<kernels::TrainLmHeadChunkDgradBf16Kernel> _lm_dgrad_bf16;
    ShaderFor<kernels::TrainLmHeadChunkWgradKernel> _lm_wgrad;
    compute::Buffer<float> _loss_per_row;
    compute::Buffer<float> _valid_flag;
    compute::Buffer<float> _inv_valid;
    compute::Buffer<float> _chunk_logits;
    compute::Buffer<float> _chunk_dlogits;
    size_t _row_capacity{0u};
    size_t _chunk_capacity{0u};
};

}// namespace luisa::qwen::train
