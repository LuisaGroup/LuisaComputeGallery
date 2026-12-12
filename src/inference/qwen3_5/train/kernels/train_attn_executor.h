#pragma once
// Unified deterministic attention training executor. BF16/head_dim=256 uses
// CUDA NVRTC or Vulkan cooperative-matrix FlashAttention-2 when available;
// strict FP32, unsupported shapes, and QWEN_TRAIN_ATTN_BWD=naive use the M5 DSL.

#include <utility>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/command_batch.h"
#include "train/kernels/kernels_attn_bwd.h"
#include "train/kernels/native_attn_bwd.h"
#include "train/kernels/vk_coopmat_attn_bwd.h"
#include "train/training_config.h"

namespace luisa::qwen::train {

class TrainAttnExecutor {
private:
    template<typename Kernel>
    using ShaderFor = decltype(std::declval<compute::Device &>().compile(std::declval<Kernel>()));

    uint32_t _backend{0u}; // 0 = portable, 1 = CUDA, 2 = Vulkan
    bool _native_requested{true};
    kernels::NativeAttnBwd _cuda;
    kernels::VkCoopmatAttnBwd _vk;
    ShaderFor<kernels::TrainAttnGatedFwdKernel> _fallback_fwd;
    ShaderFor<kernels::TrainAttnGateAndDBwdKernel> _fallback_gate;
    ShaderFor<kernels::TrainAttnDqBwdKernel> _fallback_dq;
    ShaderFor<kernels::TrainAttnDkDvBwdKernel> _fallback_dkdv;

    template<typename Target>
    [[nodiscard]] Status _forward_impl(Target &, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<int32_t>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, ComputePrecision) noexcept;
    template<typename Target>
    [[nodiscard]] Status _backward_impl(Target &, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<int32_t>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, ComputePrecision) noexcept;

public:
    TrainAttnExecutor() noexcept = default;
    TrainAttnExecutor(const TrainAttnExecutor &) = delete;
    TrainAttnExecutor &operator=(const TrainAttnExecutor &) = delete;

    [[nodiscard]] Status create(compute::Device &device) noexcept;
    [[nodiscard]] bool native_requested() const noexcept { return _native_requested; }
    [[nodiscard]] bool native_available() const noexcept { return _cuda.valid() || _vk.valid(); }
    [[nodiscard]] bool native_cuda_available() const noexcept { return _cuda.valid(); }
    [[nodiscard]] bool native_vk_available() const noexcept { return _vk.valid(); }
    [[nodiscard]] bool native_active(ComputePrecision precision, uint32_t head_dim) const noexcept {
        return _native_requested && _backend != 0u && precision == ComputePrecision::bf16 &&
               head_dim == kernels::native_attn_head_dim;
    }

    [[nodiscard]] Status forward(compute::Stream &, compute::BufferView<float> q,
        compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> gate,
        compute::BufferView<int32_t> doc_ids, compute::BufferView<float> out,
        compute::BufferView<float> o_raw, compute::BufferView<float> lse,
        uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
        float scale, uint32_t use_doc_ids, ComputePrecision precision) noexcept;
    [[nodiscard]] Status forward(QwenCommandBatch &, compute::BufferView<float> q,
        compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> gate,
        compute::BufferView<int32_t> doc_ids, compute::BufferView<float> out,
        compute::BufferView<float> o_raw, compute::BufferView<float> lse,
        uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
        float scale, uint32_t use_doc_ids, ComputePrecision precision) noexcept;

    [[nodiscard]] Status backward(compute::Stream &, compute::BufferView<float> q,
        compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> gate,
        compute::BufferView<float> dout, compute::BufferView<int32_t> doc_ids,
        compute::BufferView<float> o_raw, compute::BufferView<float> lse,
        compute::BufferView<float> do_raw, compute::BufferView<float> dgate,
        compute::BufferView<float> row_d, compute::BufferView<float> dq,
        compute::BufferView<float> dk, compute::BufferView<float> dv,
        uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
        float scale, uint32_t use_doc_ids, ComputePrecision precision) noexcept;
    [[nodiscard]] Status backward(QwenCommandBatch &, compute::BufferView<float> q,
        compute::BufferView<float> k, compute::BufferView<float> v, compute::BufferView<float> gate,
        compute::BufferView<float> dout, compute::BufferView<int32_t> doc_ids,
        compute::BufferView<float> o_raw, compute::BufferView<float> lse,
        compute::BufferView<float> do_raw, compute::BufferView<float> dgate,
        compute::BufferView<float> row_d, compute::BufferView<float> dq,
        compute::BufferView<float> dk, compute::BufferView<float> dv,
        uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
        float scale, uint32_t use_doc_ids, ComputePrecision precision) noexcept;
};

}// namespace luisa::qwen::train
