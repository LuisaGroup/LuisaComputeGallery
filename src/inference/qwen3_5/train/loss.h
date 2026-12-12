#pragma once
// Host wrapper for fused cross-entropy and token/vocab-chunked LM head.
// Chunk scratch is bounded by chunk_rows*vocab; full-model logits are never
// materialized by compute_chunked_lm_head. Device targets must be either
// ignore_index or in [0,vocab); host configuration errors remain recoverable.

#include <cstdint>
#include <utility>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/command_batch.h"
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

// Optional native GEMM entry points. A hook returns success(true) when it has
// enqueued the operation, success(false) to request the portable DSL path, or
// an error to abort the loss computation. `context` is caller-owned and must
// outlive the installed hooks. Views borrow the caller's chunk and remain valid
// only for the commands enqueued by that callback.
using LmHeadFwdGemmHook = Result<bool> (*)(
    void *context, compute::Stream &, compute::BufferView<float>, ParamComputeView,
    compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) noexcept;
using LmHeadDgradGemmHook = Result<bool> (*)(
    void *context, compute::Stream &, compute::BufferView<float>, ParamComputeView,
    compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t) noexcept;
using LmHeadWgradGemmHook = Result<bool> (*)(
    void *context, compute::Stream &, compute::BufferView<float>, compute::BufferView<float>,
    compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t) noexcept;

using LmHeadFwdGemmBatchHook = Result<bool> (*)(
    void *context, QwenCommandBatch &, compute::BufferView<float>, ParamComputeView,
    compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) noexcept;
using LmHeadDgradGemmBatchHook = Result<bool> (*)(
    void *context, QwenCommandBatch &, compute::BufferView<float>, ParamComputeView,
    compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t) noexcept;
using LmHeadWgradGemmBatchHook = Result<bool> (*)(
    void *context, QwenCommandBatch &, compute::BufferView<float>, compute::BufferView<float>,
    compute::BufferView<float>, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t) noexcept;

struct LmHeadGemmHooks {
    void *context{nullptr};
    LmHeadFwdGemmHook fwd{nullptr};
    LmHeadDgradGemmHook dgrad{nullptr};
    LmHeadWgradGemmHook wgrad{nullptr};
    LmHeadFwdGemmBatchHook fwd_batch{nullptr};
    LmHeadDgradGemmBatchHook dgrad_batch{nullptr};
    LmHeadWgradGemmBatchHook wgrad_batch{nullptr};
};

class CrossEntropyLoss {
public:
    CrossEntropyLoss() noexcept = default;
    [[nodiscard]] Status create(compute::Device &device) noexcept;

    void set_gemm_hooks(LmHeadGemmHooks hooks) noexcept { _gemm_hooks = hooks; }
    [[nodiscard]] static uint32_t recommend_chunk_rows(
        uint32_t rows, uint32_t vocab,
        uint64_t target_chunk_bytes = 64ull * 1024ull * 1024ull) noexcept;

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
    [[nodiscard]] Status compute_chunked_lm_head(
        QwenCommandBatch &batch, compute::BufferView<float> hidden,
        luisa::span<const LmHeadShard> lm_head_shards,
        compute::BufferView<int32_t> targets, uint32_t rows,
        uint32_t hidden_dim, uint32_t vocab, uint32_t chunk_rows,
        int32_t ignore_index, float label_smoothing,
        compute::BufferView<float> loss_out,
        compute::BufferView<float> d_hidden_out, bool accumulate_dw,
        float grad_scale, bool backward, compute::BufferView<float> step_params_opt);
    [[nodiscard]] Status prepare_chunked_lm_head(compute::Stream &stream, uint32_t rows,
                                                 uint32_t vocab, uint32_t chunk_rows);

    [[nodiscard]] compute::BufferView<float> inv_valid() const noexcept { return _inv_valid.view(); }
    [[nodiscard]] uint64_t scratch_bytes() const noexcept {
        return (_row_capacity * 2u + _chunk_capacity * 2u + 1u) * sizeof(float);
    }

private:
    template<typename Kernel>
    using ShaderFor = decltype(std::declval<compute::Device &>().compile(std::declval<Kernel>()));

    [[nodiscard]] Status _ensure_scratch(compute::Stream &stream, uint32_t rows,
                                         uint32_t vocab, uint32_t chunk_rows,
                                         bool chunked);
    [[nodiscard]] bool _scratch_fits(uint32_t rows, uint32_t vocab, uint32_t chunk_rows) const noexcept;
    template<typename Target>
    [[nodiscard]] Status _compute_chunked_lm_head(
        Target &target, compute::BufferView<float> hidden,
        luisa::span<const LmHeadShard> lm_head_shards,
        compute::BufferView<int32_t> targets, uint32_t rows,
        uint32_t hidden_dim, uint32_t vocab, uint32_t chunk_rows,
        int32_t ignore_index, float label_smoothing,
        compute::BufferView<float> loss_out,
        compute::BufferView<float> d_hidden_out, bool accumulate_dw,
        float grad_scale, bool backward, compute::BufferView<float> step_params_opt);

    compute::Device *_device{nullptr};
    LmHeadGemmHooks _gemm_hooks{};
    ShaderFor<kernels::TrainCountValidTargetsKernel> _count_valid;
    ShaderFor<kernels::TrainCountValidTargetsDevKernel> _count_valid_dev;
    ShaderFor<kernels::TrainCrossEntropyFwdBwdKernel> _cross_entropy;
    ShaderFor<kernels::TrainCrossEntropyFwdBwdScaledKernel> _cross_entropy_scaled;
    ShaderFor<kernels::TrainCrossEntropyReduceLossKernel> _reduce;
    ShaderFor<kernels::TrainCrossEntropyReduceLossDevKernel> _reduce_dev;
    ShaderFor<kernels::TrainScaleBufferByDeviceScalarKernel> _scale;
    ShaderFor<kernels::TrainLmHeadChunkFwdF32Kernel> _lm_fwd_f32;
    ShaderFor<kernels::TrainLmHeadChunkFwdBf16Kernel> _lm_fwd_bf16;
    ShaderFor<kernels::TrainLmHeadChunkDgradF32Kernel> _lm_dgrad_f32;
    ShaderFor<kernels::TrainLmHeadChunkDgradBf16Kernel> _lm_dgrad_bf16;
    ShaderFor<kernels::TrainLmHeadChunkWgradKernel> _lm_wgrad;
    ShaderFor<kernels::TrainLmHeadChunkFwdF32Kernel> _lm_tiled_fwd_f32;
    ShaderFor<kernels::TrainLmHeadChunkFwdBf16Kernel> _lm_tiled_fwd_bf16;
    ShaderFor<kernels::TrainLmHeadChunkDgradF32Kernel> _lm_tiled_dgrad_f32;
    ShaderFor<kernels::TrainLmHeadChunkDgradBf16Kernel> _lm_tiled_dgrad_bf16;
    ShaderFor<kernels::TrainLmHeadChunkWgradKernel> _lm_tiled_wgrad;
    compute::Buffer<float> _loss_per_row;
    compute::Buffer<float> _valid_flag;
    compute::Buffer<float> _inv_valid;
    compute::Buffer<float> _chunk_logits;
    compute::Buffer<float> _chunk_dlogits;
    size_t _row_capacity{0u};
    size_t _chunk_capacity{0u};
};

}// namespace luisa::qwen::train
