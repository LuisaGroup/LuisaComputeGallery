#pragma once
// Capability-gated Vulkan GLSL cooperative-matrix chunk-16 WY/UT GDN path.
// All resource bindings use explicit Usage and aligned buffer views.

#include <cstdint>

#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/common/host_core.h"
#include "train/kernels/native_gdn_bwd.h"

namespace luisa::qwen::train::kernels {

inline constexpr uint32_t vk_coopmat_gdn_shared_bytes = native_gdn_shared_bytes;
[[nodiscard]] luisa::string vk_coopmat_gdn_bwd_glsl_source(uint32_t pass);

class VkCoopmatGdnBwd {
private:
    compute::NativeShaderExt *_ext{nullptr};
    compute::NativeShader _shaders[4];
    bool _valid{false};
    double _jit_ms{0.0};

public:
    VkCoopmatGdnBwd() noexcept = default;
    ~VkCoopmatGdnBwd() noexcept { reset(); }
    VkCoopmatGdnBwd(const VkCoopmatGdnBwd &) = delete;
    VkCoopmatGdnBwd &operator=(const VkCoopmatGdnBwd &) = delete;

    [[nodiscard]] Status create(compute::Device &device) noexcept;
    void reset() noexcept;
    [[nodiscard]] bool valid() const noexcept { return _valid; }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }

    [[nodiscard]] luisa::unique_ptr<compute::Command> build_prep(
        const compute::BufferView<float> &q, const compute::BufferView<float> &k,
        const compute::BufferView<float> &beta, const compute::BufferView<float> &g,
        const compute::BufferView<int32_t> &doc_ids,
        const compute::BufferView<float> &token_meta, const compute::BufferView<float> &chunk_meta,
        const compute::BufferView<float> &mat_t, const compute::BufferView<float> &mat_p,
        const compute::BufferView<float> &mat_m, uint32_t tokens, uint32_t v_heads,
        uint32_t qk_heads, uint32_t use_doc_ids, luisa::string *error = nullptr) const noexcept;
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_forward(
        const compute::BufferView<float> &q, const compute::BufferView<float> &k,
        const compute::BufferView<float> &v, const compute::BufferView<float> &beta,
        const compute::BufferView<float> &initial_state,
        const compute::BufferView<float> &mat_t, const compute::BufferView<float> &mat_p,
        const compute::BufferView<float> &token_meta, const compute::BufferView<float> &chunk_meta,
        const compute::BufferView<float> &chunk_states, const compute::BufferView<float> &out,
        const compute::BufferView<float> &final_state, uint32_t tokens, uint32_t v_heads,
        uint32_t qk_heads, luisa::string *error = nullptr) const noexcept;
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_backward_sweep(
        const compute::BufferView<float> &q, const compute::BufferView<float> &k,
        const compute::BufferView<float> &v, const compute::BufferView<float> &beta,
        const compute::BufferView<float> &dout, const compute::BufferView<float> &chunk_states,
        const compute::BufferView<float> &mat_t, const compute::BufferView<float> &mat_p,
        const compute::BufferView<float> &token_meta, const compute::BufferView<float> &chunk_meta,
        const compute::BufferView<float> &ds_chunks, const compute::BufferView<float> &u,
        const compute::BufferView<float> &drhs, const compute::BufferView<float> &proj,
        const compute::BufferView<float> &dv, const compute::BufferView<float> &d_initial_state,
        uint32_t tokens, uint32_t v_heads, uint32_t qk_heads,
        luisa::string *error = nullptr) const noexcept;
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_backward_intra(
        const compute::BufferView<float> &q, const compute::BufferView<float> &k,
        const compute::BufferView<float> &v, const compute::BufferView<float> &beta,
        const compute::BufferView<float> &dout, const compute::BufferView<float> &chunk_states,
        const compute::BufferView<float> &ds_chunks, const compute::BufferView<float> &mat_p,
        const compute::BufferView<float> &mat_m, const compute::BufferView<float> &token_meta,
        const compute::BufferView<float> &chunk_meta, const compute::BufferView<float> &u,
        const compute::BufferView<float> &drhs, const compute::BufferView<float> &proj,
        const compute::BufferView<float> &dq_vh, const compute::BufferView<float> &dk_vh,
        const compute::BufferView<float> &dbeta, const compute::BufferView<float> &dg,
        uint32_t tokens, uint32_t v_heads, uint32_t qk_heads,
        luisa::string *error = nullptr) const noexcept;
};

}// namespace luisa::qwen::train::kernels
