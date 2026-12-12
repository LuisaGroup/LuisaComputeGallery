#pragma once
// Unified deterministic GDN training executor. The default chunk_wy route uses
// native chunk-16 WY/UT kernels on CUDA/Vulkan; recurrent is the portable DSL
// kill-switch and the automatic fallback for unsupported geometries.

#include <utility>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/command_batch.h"
#include "train/kernels/kernels_gdn_bwd.h"
#include "train/kernels/native_gdn_bwd.h"
#include "train/kernels/vk_coopmat_gdn_bwd.h"

namespace luisa::qwen::train {

class TrainGdnExecutor {
private:
    template<typename Kernel>
    using ShaderFor = decltype(std::declval<compute::Device &>().compile(std::declval<Kernel>()));

    compute::Device *_device{nullptr};
    uint32_t _backend{0u}; // 0 = portable, 1 = CUDA, 2 = Vulkan
    bool _native_requested{true};
    kernels::NativeGdnBwd _cuda;
    kernels::VkCoopmatGdnBwd _vk;
    ShaderFor<kernels::TrainGdnRecurrentFwdKernel> _fallback_fwd;
    ShaderFor<kernels::TrainGdnRecurrentBwdKernel> _fallback_bwd;
    ShaderFor<kernels::TrainGdnRecurrentReduceQkKernel> _reduce;

    compute::Buffer<float> _token_meta;
    compute::Buffer<float> _chunk_meta;
    compute::Buffer<float> _mat_t;
    compute::Buffer<float> _mat_p;
    compute::Buffer<float> _mat_m;
    compute::Buffer<float> _ds_chunks;
    compute::Buffer<float> _u;
    compute::Buffer<float> _drhs;
    compute::Buffer<float> _proj;
    size_t _scratch_tokens{0u};
    size_t _scratch_v_heads{0u};

    template<typename Target>
    [[nodiscard]] Status _ensure_scratch(Target &, uint32_t, uint32_t) noexcept;
    template<typename Target>
    [[nodiscard]] Status _forward_impl(Target &, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<int32_t>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t) noexcept;
    template<typename Target>
    [[nodiscard]] Status _backward_impl(Target &, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<int32_t>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, compute::BufferView<float>, compute::BufferView<float>,
        compute::BufferView<float>, uint32_t, uint32_t,
        uint32_t, uint32_t, uint32_t) noexcept;

public:
    TrainGdnExecutor() noexcept = default;
    TrainGdnExecutor(const TrainGdnExecutor &) = delete;
    TrainGdnExecutor &operator=(const TrainGdnExecutor &) = delete;

    [[nodiscard]] Status create(compute::Device &device) noexcept;
    [[nodiscard]] static constexpr uint32_t chunk_size() noexcept { return kernels::kGdnChunkSize; }
    [[nodiscard]] bool native_requested() const noexcept { return _native_requested; }
    [[nodiscard]] bool native_available() const noexcept { return _cuda.valid() || _vk.valid(); }
    [[nodiscard]] bool native_cuda_available() const noexcept { return _cuda.valid(); }
    [[nodiscard]] bool native_vk_available() const noexcept { return _vk.valid(); }
    [[nodiscard]] Status forward(
        compute::Stream &, compute::BufferView<float> q, compute::BufferView<float> k,
        compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g,
        compute::BufferView<float> initial_state, compute::BufferView<int32_t> doc_ids,
        compute::BufferView<float> chunk_states, compute::BufferView<float> out,
        compute::BufferView<float> final_state, uint32_t tokens, uint32_t v_heads,
        uint32_t qk_heads, uint32_t head_dim, uint32_t use_doc_ids) noexcept;
    [[nodiscard]] Status forward(
        QwenCommandBatch &, compute::BufferView<float> q, compute::BufferView<float> k,
        compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g,
        compute::BufferView<float> initial_state, compute::BufferView<int32_t> doc_ids,
        compute::BufferView<float> chunk_states, compute::BufferView<float> out,
        compute::BufferView<float> final_state, uint32_t tokens, uint32_t v_heads,
        uint32_t qk_heads, uint32_t head_dim, uint32_t use_doc_ids) noexcept;

    // Backward is stateless with respect to forward(): q/k/v/gates, dOut and the
    // externally supplied chunk input states fully determine every output.
    [[nodiscard]] Status backward(
        compute::Stream &, compute::BufferView<float> q, compute::BufferView<float> k,
        compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g,
        compute::BufferView<int32_t> doc_ids, compute::BufferView<float> dout,
        compute::BufferView<float> chunk_states, compute::BufferView<float> scratch_dec,
        compute::BufferView<float> scratch_ds, compute::BufferView<float> dq_vh,
        compute::BufferView<float> dk_vh, compute::BufferView<float> dv,
        compute::BufferView<float> dbeta, compute::BufferView<float> dg,
        compute::BufferView<float> d_initial_state, compute::BufferView<float> dq,
        compute::BufferView<float> dk, uint32_t tokens, uint32_t v_heads,
        uint32_t qk_heads, uint32_t head_dim, uint32_t use_doc_ids) noexcept;
    [[nodiscard]] Status backward(
        QwenCommandBatch &, compute::BufferView<float> q, compute::BufferView<float> k,
        compute::BufferView<float> v, compute::BufferView<float> beta, compute::BufferView<float> g,
        compute::BufferView<int32_t> doc_ids, compute::BufferView<float> dout,
        compute::BufferView<float> chunk_states, compute::BufferView<float> scratch_dec,
        compute::BufferView<float> scratch_ds, compute::BufferView<float> dq_vh,
        compute::BufferView<float> dk_vh, compute::BufferView<float> dv,
        compute::BufferView<float> dbeta, compute::BufferView<float> dg,
        compute::BufferView<float> d_initial_state, compute::BufferView<float> dq,
        compute::BufferView<float> dk, uint32_t tokens, uint32_t v_heads,
        uint32_t qk_heads, uint32_t head_dim, uint32_t use_doc_ids) noexcept;
};

}// namespace luisa::qwen::train
