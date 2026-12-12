#pragma once
// Capability-gated Vulkan GLSL cooperative-matrix FlashAttention-2 training.
// Uses only 47,360 B static shared memory and explicit resource Usage contracts.

#include <cstdint>

#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/common/host_core.h"
#include "train/kernels/native_attn_bwd.h"

namespace luisa::qwen::train::kernels {

inline constexpr uint32_t vk_coopmat_attn_shared_bytes = 47360u;
[[nodiscard]] luisa::string vk_coopmat_attn_bwd_glsl_source(uint32_t pass);

class VkCoopmatAttnBwd {
private:
    compute::NativeShaderExt *_ext{nullptr};
    compute::NativeShader _shaders[3];
    bool _valid{false};
    double _jit_ms{0.0};

public:
    VkCoopmatAttnBwd() noexcept = default;
    ~VkCoopmatAttnBwd() noexcept { reset(); }
    VkCoopmatAttnBwd(const VkCoopmatAttnBwd &) = delete;
    VkCoopmatAttnBwd &operator=(const VkCoopmatAttnBwd &) = delete;

    [[nodiscard]] Status create(compute::Device &device) noexcept;
    void reset() noexcept;
    [[nodiscard]] bool valid() const noexcept { return _valid; }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }

    [[nodiscard]] luisa::unique_ptr<compute::Command> build_forward(
        const compute::BufferView<float> &q, const compute::BufferView<float> &k,
        const compute::BufferView<float> &v, const compute::BufferView<float> &gate,
        const compute::BufferView<int32_t> &doc_ids, const compute::BufferView<float> &out,
        const compute::BufferView<float> &o_raw, const compute::BufferView<float> &lse,
        uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, float scale,
        uint32_t use_doc_ids, luisa::string *error = nullptr) const noexcept;
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_dkdv(
        const compute::BufferView<float> &q, const compute::BufferView<float> &k,
        const compute::BufferView<float> &v, const compute::BufferView<float> &do_raw,
        const compute::BufferView<float> &lse, const compute::BufferView<int32_t> &doc_ids,
        const compute::BufferView<float> &row_d, const compute::BufferView<float> &dk,
        const compute::BufferView<float> &dv, uint32_t tokens, uint32_t q_heads,
        uint32_t kv_heads, float scale, uint32_t use_doc_ids,
        luisa::string *error = nullptr) const noexcept;
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_dq(
        const compute::BufferView<float> &q, const compute::BufferView<float> &k,
        const compute::BufferView<float> &v, const compute::BufferView<float> &do_raw,
        const compute::BufferView<float> &lse, const compute::BufferView<int32_t> &doc_ids,
        const compute::BufferView<float> &row_d, const compute::BufferView<float> &dq,
        uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, float scale,
        uint32_t use_doc_ids, luisa::string *error = nullptr) const noexcept;
};

}// namespace luisa::qwen::train::kernels
