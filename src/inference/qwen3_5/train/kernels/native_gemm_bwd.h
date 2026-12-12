#pragma once
// P2 CUDA BF16 tensor-core training GEMMs. NativeShaderExt/CUDA_NVRTC only;
// every create/compile/reflection failure is recoverable and leaves the object
// invalid. All matrix products accumulate in FP32 and use zero atomics.

#include <cstdint>

#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/core/stl/string.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/common/host_core.h"

namespace luisa::qwen::train::kernels {

enum class NativeGemmBwdKind : uint32_t { forward = 0u, dgrad = 1u, wgrad = 2u };

struct NativeGemmBwdConfig {
    uint32_t block_m{64u};
    uint32_t block_n{64u};
    uint32_t block_k{32u};
    uint32_t warps{4u};
    [[nodiscard]] constexpr uint32_t block() const noexcept { return warps * 32u; }
};

struct NativeGemmBwdPlan {
    uint32_t blocks_x{0u};
    uint32_t blocks_y{0u};
    uint32_t block{0u};
    uint32_t threads_x{0u};
    [[nodiscard]] bool empty() const noexcept { return blocks_x == 0u || blocks_y == 0u; }
};

[[nodiscard]] Status validate_native_gemm_bwd_config(const NativeGemmBwdConfig &cfg) noexcept;
[[nodiscard]] Result<NativeGemmBwdPlan> plan_native_gemm_bwd(
    uint64_t out_m, uint64_t out_n, const NativeGemmBwdConfig &cfg) noexcept;
[[nodiscard]] luisa::span<const NativeGemmBwdConfig> native_gemm_bwd_tiles() noexcept;
[[nodiscard]] luisa::string native_gemm_bwd_cuda_source(
    NativeGemmBwdKind kind, const NativeGemmBwdConfig &cfg);

class NativeGemmBwd {
public:
    static constexpr uint32_t tile_count = 3u;

private:
    compute::NativeShaderExt *_ext{nullptr};
    compute::NativeShader _forward[tile_count];
    compute::NativeShader _dgrad[tile_count];
    compute::NativeShader _wgrad;
    bool _valid{false};
    double _jit_ms{0.0};

    [[nodiscard]] uint32_t _tile_for(uint64_t out_m, uint64_t out_n) const noexcept;

public:
    NativeGemmBwd() noexcept = default;
    ~NativeGemmBwd() noexcept { reset(); }
    NativeGemmBwd(const NativeGemmBwd &) = delete;
    NativeGemmBwd &operator=(const NativeGemmBwd &) = delete;

    [[nodiscard]] Status create(compute::Device &device) noexcept;
    void reset() noexcept;
    [[nodiscard]] bool valid() const noexcept { return _valid; }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }

    // forward: out[m, y_col_offset+n] = BF16(x[m,k]) * packed_w[n,k].
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_forward(
        const compute::BufferView<float> &x, const compute::BufferView<uint32_t> &w,
        const compute::BufferView<float> &y, uint32_t m, uint32_t n, uint32_t k,
        uint32_t y_stride, uint32_t y_col_offset, luisa::string *error = nullptr) const noexcept;

    // dgrad: dx[m,k] = (accumulate ? dx : 0) + BF16(dy[m,n]) * packed_w[n,k].
    // Optional [n_begin,n_end) restricts the reduction. With n_slices>1, n_end
    // is the slice width, blockIdx.z selects the slice and out is the packed
    // partial buffer [n_slices,M,K]; the executor reduces it in fixed order.
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_dgrad(
        const compute::BufferView<float> &dy, const compute::BufferView<uint32_t> &w,
        const compute::BufferView<float> &dx, uint32_t m, uint32_t n, uint32_t k,
        uint32_t dy_stride, uint32_t dy_col_offset, bool accumulate,
        luisa::string *error = nullptr, uint32_t n_begin = 0u, uint32_t n_end = 0u,
        uint32_t n_slices = 1u) const noexcept;

    // wgrad over [m_begin,m_end): dw[n,k] = (accumulate ? dw : 0) +
    // BF16(dy[m,n])^T * BF16(x[m,k]). The caller supplies a partial view for
    // split-M slices and performs the deterministic reduction separately. With
    // m_slices>1, m_end is rows_per_slice and one 3D launch writes [S,N,K].
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_wgrad(
        const compute::BufferView<float> &dy, const compute::BufferView<float> &x,
        const compute::BufferView<float> &dw, uint32_t m, uint32_t n, uint32_t k,
        uint32_t dy_stride, uint32_t dy_col_offset, uint32_t m_begin, uint32_t m_end,
        bool accumulate, luisa::string *error = nullptr, uint32_t m_slices = 1u) const noexcept;
};

}// namespace luisa::qwen::train::kernels
