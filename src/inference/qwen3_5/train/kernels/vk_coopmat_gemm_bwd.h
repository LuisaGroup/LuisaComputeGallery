#pragma once
// P2 Vulkan GL_KHR_cooperative_matrix BF16 training GEMMs. The native GLSL
// route is capability-gated and fail-closed; portable XIR remains the fallback.

#include <cstdint>

#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/common/host_core.h"

namespace luisa::qwen::train::kernels {

enum class VkCoopmatGemmBwdKind : uint32_t { forward = 0u, dgrad = 1u, wgrad = 2u };

struct VkCoopmatGemmBwdPlan {
    uint32_t blocks_x{0u};
    uint32_t blocks_y{0u};
    uint32_t threads_x{0u};
    [[nodiscard]] bool empty() const noexcept { return blocks_x == 0u || blocks_y == 0u; }
};

inline constexpr uint32_t vk_coopmat_gemm_bwd_block = 128u;
inline constexpr uint32_t vk_coopmat_gemm_bwd_shared_bytes = 24u * 1024u;
[[nodiscard]] Result<VkCoopmatGemmBwdPlan> plan_vk_coopmat_gemm_bwd(
    uint64_t out_m, uint64_t out_n) noexcept;
[[nodiscard]] luisa::string vk_coopmat_gemm_bwd_glsl_source(VkCoopmatGemmBwdKind kind);

class VkCoopmatGemmBwd {
private:
    compute::NativeShaderExt *_ext{nullptr};
    compute::NativeShader _forward;
    compute::NativeShader _dgrad;
    compute::NativeShader _wgrad;
    bool _valid{false};
    double _jit_ms{0.0};

public:
    VkCoopmatGemmBwd() noexcept = default;
    ~VkCoopmatGemmBwd() noexcept { reset(); }
    VkCoopmatGemmBwd(const VkCoopmatGemmBwd &) = delete;
    VkCoopmatGemmBwd &operator=(const VkCoopmatGemmBwd &) = delete;

    [[nodiscard]] Status create(compute::Device &device) noexcept;
    void reset() noexcept;
    [[nodiscard]] bool valid() const noexcept { return _valid; }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }

    [[nodiscard]] luisa::unique_ptr<compute::Command> build_forward(
        const compute::BufferView<float> &x, const compute::BufferView<uint32_t> &w,
        const compute::BufferView<float> &y, uint32_t m, uint32_t n, uint32_t k,
        uint32_t y_stride, uint32_t y_col_offset, luisa::string *error = nullptr) const noexcept;
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_dgrad(
        const compute::BufferView<float> &dy, const compute::BufferView<uint32_t> &w,
        const compute::BufferView<float> &dx, uint32_t m, uint32_t n, uint32_t k,
        uint32_t dy_stride, uint32_t dy_col_offset, bool accumulate,
        luisa::string *error = nullptr, uint32_t n_begin = 0u, uint32_t n_end = 0u,
        uint32_t n_slices = 1u) const noexcept;
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_wgrad(
        const compute::BufferView<float> &dy, const compute::BufferView<float> &x,
        const compute::BufferView<float> &dw, uint32_t m, uint32_t n, uint32_t k,
        uint32_t dy_stride, uint32_t dy_col_offset, uint32_t m_begin, uint32_t m_end,
        bool accumulate, luisa::string *error = nullptr, uint32_t m_slices = 1u) const noexcept;
};

}// namespace luisa::qwen::train::kernels
