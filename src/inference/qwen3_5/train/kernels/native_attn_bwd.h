#pragma once
// Deterministic CUDA NVRTC BF16 FlashAttention-2 training forward and backward.
// head_dim=256 is fixed; token/head geometry and packed-document masking remain
// runtime values. Each output tile has exactly one owning CTA and no atomics.

#include <cstdint>

#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/common/host_core.h"

namespace luisa::qwen::train::kernels {

inline constexpr uint32_t native_attn_head_dim = 256u;
inline constexpr uint32_t native_attn_tile = 16u;
inline constexpr uint32_t native_attn_dk_tile = 32u;
inline constexpr uint32_t native_attn_fwd_block = 64u;
inline constexpr uint32_t native_attn_dk_block = 256u;
inline constexpr uint32_t native_attn_shared_limit = 99u * 1024u;
inline constexpr uint32_t native_attn_fwd_shared_bytes = 20096u;
inline constexpr uint32_t native_attn_dq_shared_bytes = 23168u;
inline constexpr uint32_t native_attn_dk_shared_bytes = 66240u;

[[nodiscard]] luisa::string native_attn_bwd_cuda_source(uint32_t pass);

class NativeAttnBwd {
private:
    compute::NativeShaderExt *_ext{nullptr};
    compute::NativeShader _shaders[3];
    bool _valid{false};
    double _jit_ms{0.0};

public:
    NativeAttnBwd() noexcept = default;
    ~NativeAttnBwd() noexcept { reset(); }
    NativeAttnBwd(const NativeAttnBwd &) = delete;
    NativeAttnBwd &operator=(const NativeAttnBwd &) = delete;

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
