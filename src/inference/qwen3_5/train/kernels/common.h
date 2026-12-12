#pragma once
// Internal portable-DSL helpers shared by the Qwen training kernel factories.
// No runtime/device objects are created here.

#include <luisa/dsl/sugar.h>

namespace luisa::qwen::train::kernels::detail {

using namespace luisa::compute;

[[nodiscard]] inline auto linear_id() noexcept {
    return dispatch_y() * dispatch_size().x + dispatch_x();
}

[[nodiscard]] inline Var<float> sigmoid(Var<float> x) noexcept {
    Var<float> s = def(0.0f);
    $if (x >= 0.0f) {
        s = 1.0f / (1.0f + exp(-x));
    } $else {
        const auto e = exp(x);
        s = e / (1.0f + e);
    };
    return s;
}

[[nodiscard]] inline Var<float> silu(Var<float> x) noexcept {
    return x * sigmoid(x);
}

[[nodiscard]] inline Var<float> silu_grad(Var<float> x) noexcept {
    const auto s = sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}

[[nodiscard]] inline Var<float> bf16_at(const BufferVar<uint32_t> &words, Var<uint32_t> index) noexcept {
    const auto word = words.read(index >> 1u);
    const auto bits = (word >> ((index & 1u) * 16u)) & 0xFFFFu;
    return as<float>(bits << 16u);
}

// Exact device counterpart of qwen::dsl::host_f32_to_bf16_bits. NaNs are
// quietened without RNE; infinities and all finite values use integer RNE.
[[nodiscard]] inline Var<uint32_t> f32_to_bf16_rne(Var<float> value) noexcept {
    const auto bits = as<uint32_t>(value);
    Var<uint32_t> code = def(0u);
    $if (((bits >> 23u) & 0xFFu) == 0xFFu & (bits & 0x7FFFFFu) != 0u) {
        code = (bits >> 16u) | 0x0040u;
    } $else {
        code = (bits + 0x7FFFu + ((bits >> 16u) & 1u)) >> 16u;
    };
    return code;
}

// BlockSize is a compile-time multiple of 32. The caller must be in
// block-uniform control flow and must barrier before reusing `partial`.
template<uint32_t BlockSize>
[[nodiscard]] inline Var<float> block_sum(Var<float> value, Shared<float> &partial) noexcept {
    static_assert(BlockSize % 32u == 0u && BlockSize <= 256u);
    const auto lane = warp_lane_id();
    const auto warp = thread_x() / 32u;
    const auto sum = warp_active_sum(value);
    $if (lane == 0u) { partial[warp] = sum; };
    sync_block();
    Var<float> result = def(0.0f);
    for (uint32_t w = 0u; w < BlockSize / 32u; ++w) { result += partial.read(w); }
    return result;
}

// Same uniformity/lifetime contract as block_sum. Use a separate partial
// array (or a barrier) before reusing storage for another reduction.
template<uint32_t BlockSize>
[[nodiscard]] inline Var<float> block_max(Var<float> value, Shared<float> &partial) noexcept {
    static_assert(BlockSize % 32u == 0u && BlockSize <= 256u);
    const auto lane = warp_lane_id();
    const auto warp = thread_x() / 32u;
    const auto maximum = warp_active_max(value);
    $if (lane == 0u) { partial[warp] = maximum; };
    sync_block();
    Var<float> result = def(-3.402823466e+38f);
    for (uint32_t w = 0u; w < BlockSize / 32u; ++w) { result = max(result, partial.read(w)); }
    return result;
}

[[nodiscard]] inline Var<float> rope_angle(Var<uint32_t> pair, Var<float> position,
                                           Var<uint32_t> rope_dim, Var<float> theta) noexcept {
    return position * exp2(log2(theta) * (-cast<float>(2u * pair) / cast<float>(rope_dim)));
}

// One element of the adjoint of partial NeoX RoPE. Only the selected element
// and its mate are read; the non-rotated suffix is an exact passthrough.
[[nodiscard]] inline Var<float> rope_bwd_at(const BufferVar<float> &dy, Var<uint32_t> base,
                                            Var<uint32_t> d, Var<float> position,
                                            Var<uint32_t> rope_dim, Var<float> theta) noexcept {
    Var<float> result = def(dy.read(base + d));
    $if (d < rope_dim & rope_dim > 0u) {
        const auto half = rope_dim / 2u;
        const auto low = d < half;
        const auto pair = ite(low, d, d - half);
        const auto angle = rope_angle(pair, position, rope_dim, theta);
        const auto c = cos(angle);
        const auto s = sin(angle);
        const auto y0 = dy.read(base + pair);
        const auto y1 = dy.read(base + pair + half);
        result = ite(low, y0 * c + y1 * s, -y0 * s + y1 * c);
    };
    return result;
}

// One element of per-head RMSNorm followed by partial NeoX RoPE.
[[nodiscard]] inline Var<float> norm_rope_fwd_at(const BufferVar<float> &raw,
                                                 const BufferVar<float> &weight,
                                                 Var<uint32_t> base, Var<uint32_t> d,
                                                 Var<float> rstd, Var<float> position,
                                                 Var<uint32_t> rope_dim, Var<float> theta) noexcept {
    Var<float> result = def(raw.read(base + d) * rstd * weight.read(d));
    $if (d < rope_dim & rope_dim > 0u) {
        const auto half = rope_dim / 2u;
        const auto low = d < half;
        const auto pair = ite(low, d, d - half);
        const auto angle = rope_angle(pair, position, rope_dim, theta);
        const auto c = cos(angle);
        const auto s = sin(angle);
        const auto x0 = raw.read(base + pair) * rstd * weight.read(pair);
        const auto x1 = raw.read(base + pair + half) * rstd * weight.read(pair + half);
        result = ite(low, x0 * c - x1 * s, x0 * s + x1 * c);
    };
    return result;
}

}// namespace luisa::qwen::train::kernels::detail
