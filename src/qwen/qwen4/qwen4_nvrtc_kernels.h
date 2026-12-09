#pragma once
// Qwen4-35B-A3B engine layer -- hand-written CUDA C++ kernel sources for the
// CUDA native NVRTC mode (Plan 03B). Namespace luisa::qwen4.
//
// Every kernel is a plain `extern "C" __global__` function compiled at run
// time by NVRTC through compute::NativeShaderExt (CUDA_NVRTC). The buffer ABI
// is EXACTLY the Qwen4DslOps ABI: the pointer parameters of each entry are the
// launcher's buffer bindings in declaration order (const T * -> Usage::READ,
// T * -> Usage::READ_WRITE) and the trailing non-pointer parameters are scalar
// kernel parameters fed by NativeShaderLauncher::add_uniform in the same
// order. One translation unit per kernel (common prelude + one body) keeps
// every NVRTC compile small.
//
// The weight-consuming kernels take the storage format as a RUNTIME scalar
// (0 = bf16 2 codes/word, 1 = fp8_e4m3 4 codes/word + FP32 scale per 64-group,
// 2 = q8_0 4 codes/word + FP32 scale per 32-group, 3 = w4_a16 8 codes/word +
// FP32 scale per {32,64,128}-group); the decode helpers are bit-identical to
// qwen4_dsl_ops.cpp / qwen/dsl_ops.cpp (FP8 E4M3FN magic-constant decode, RNE
// FP32->BF16, double-rounding RNE FP32->E4M3FN, signed Q8_0 / W4 sign
// extension).
//
// sm_89 (RTX 4080 SUPER) compatible: standard CUDA C++, sm_80+ mma.sync
// m16n8k16 BF16 tensor cores, __shfl_*_sync warp collectives, __ldg. No
// sm_90+-only PTX. optimize = true, fast math = false (exact IEEE FP32
// softmax / L2 norm / GDN recurrence).
//
// Host code never throws and never uses RTTI.

#include <cstdint>

#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

namespace luisa::qwen4
{

// ---------------------------------------------------------------------------
// Kernel descriptor table. `entry` is the __global__ name (also the NVRTC
// entry_point), `block` the workgroup size (matches __launch_bounds__), and
// `bindings` the expected pointer-parameter (buffer binding) count, validated
// against the reflection at create time.
// ---------------------------------------------------------------------------
struct Qwen4NvrtcKernelDesc {
    luisa::string_view entry;
    const char *body;
    uint32_t block{128u};
    uint32_t bindings{0u};
};

// Shared device helpers, prepended to every kernel body.
inline constexpr char qwen4_nvrtc_prelude[] = R"CUDA(
// ---------------------------------------------------------------------------
// Qwen4 NVRTC common device helpers (Plan 03B). Bit-identical decoders of
// qwen4_dsl_ops.cpp; warp collectives pin 32 lanes (CUDA wavefront).
// ---------------------------------------------------------------------------
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float q4_bf16_to_f32(u32 bits) {
    return __uint_as_float(bits << 16u);
}
// Exact branchless E4M3FN -> fp32 (finite codes incl. subnormals;
// S.1111.111 -> NaN), the magic-constant realization of qwen/dsl_ops.cpp.
__device__ __forceinline__ float q4_fp8_to_f32(u32 code) {
    const u32 kMagic = 0x3C800000u;// 2^-6
    u32 sign = code >> 7u;
    u32 sign_bits = sign << 31u;
    u32 exp = (code >> 3u) & 0xFu;
    u32 mant = code & 0x7u;
    float mag = __uint_as_float(kMagic | (mant << 20u)) - __uint_as_float(kMagic);
    float sub = sign != 0u ? -mag : mag;
    float normal = __uint_as_float(sign_bits | ((exp + 120u) << 23u) | (mant << 20u));
    float finite = exp == 0u ? sub : normal;
    return (exp == 0xFu && mant == 0x7u) ? __uint_as_float(sign_bits | 0x7FC00000u) : finite;
}
// SIGNED int8 code -> fp32 (Q8_0): exact two's-complement sign extension.
__device__ __forceinline__ float q4_q8_to_f32(u32 code) {
    return (float)((int)((code & 0xFFu) ^ 0x80u) - 128);
}
// SIGNED int4 nibble -> fp32 (W4A16): exact ((code ^ 8) - 8) sign extension.
__device__ __forceinline__ float q4_w4_to_f32(u32 code) {
    return (float)((int)((code & 0xFu) ^ 0x8u) - 8);
}
// Packed codes per uint32 word (2 bf16, 4 fp8/q8_0, 8 w4).
__device__ __forceinline__ u32 q4_pack_of(u32 fmt) {
    return fmt == 0u ? 2u : (fmt == 3u ? 8u : 4u);
}
// Decode the consecutive weights of one packed word into out[0..pack) (FP32,
// scale applied for the scaled formats). fmt is warp-uniform at every call
// site, so the branches are uniform.
__device__ __forceinline__ void q4_decode_word(u32 word, float scale, u32 fmt, float *out) {
    if (fmt == 0u) {
        out[0] = q4_bf16_to_f32(word & 0xFFFFu);
        out[1] = q4_bf16_to_f32((word >> 16u) & 0xFFFFu);
    } else if (fmt == 3u) {
        #pragma unroll
        for (u32 j = 0u; j < 8u; ++j) { out[j] = q4_w4_to_f32((word >> (j * 4u)) & 0xFu) * scale; }
    } else if (fmt == 2u) {
        #pragma unroll
        for (u32 j = 0u; j < 4u; ++j) { out[j] = q4_q8_to_f32((word >> (j * 8u)) & 0xFFu) * scale; }
    } else {
        #pragma unroll
        for (u32 j = 0u; j < 4u; ++j) { out[j] = q4_fp8_to_f32((word >> (j * 8u)) & 0xFFu) * scale; }
    }
}
// RNE FP32 -> BF16 code, bit-identical to qwen::f32_to_bf16 (NaN payload kept).
__device__ __forceinline__ u32 q4_f32_to_bf16(float v) {
    u32 bits = __float_as_uint(v);
    bool is_nan = ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x7FFFFFu) != 0u);
    u32 rounded = (bits + (0x7FFFu + ((bits >> 16u) & 1u))) >> 16u;
    return is_nan ? ((bits >> 16u) | 0x0040u) : rounded;
}
__device__ __forceinline__ u32 q4_pack_bf16x2(float lo, float hi) {
    return q4_f32_to_bf16(lo) | (q4_f32_to_bf16(hi) << 16u);
}
// Round a NON-NEGATIVE float below 2^24 to the nearest integer-valued float
// with ties to even (the device half of the E4M3 RNE rule).
__device__ __forceinline__ u32 q4_rne_nonneg(float x) {
    float fl = floorf(x);
    float frac = x - fl;
    u32 fl_i = (u32)fl;
    bool up = (frac > 0.5f) || ((frac == 0.5f) && ((fl_i & 1u) != 0u));
    return up ? fl_i + 1u : fl_i;
}
// FP32 -> E4M3FN code, bit-identical to qwen::f32_to_fp8_e4m3 (double-rounding
// RNE through the 2^-9 subnormal grid, saturation, NaN -> 0x7f).
__device__ __forceinline__ u32 q4_f32_to_fp8(float v) {
    u32 bits = __float_as_uint(v);
    u32 sign = (bits >> 24u) & 0x80u;
    u32 abs_bits = bits & 0x7FFFFFFFu;
    float mag = __uint_as_float(abs_bits);
    bool is_nan = abs_bits > 0x7F800000u;
    float scaled_raw = mag * 512.0f;
    float scaled = scaled_raw > 262144.0f ? 262144.0f : scaled_raw;
    u32 units = q4_rne_nonneg(scaled);
    u32 code;
    if (units >= 229376u) {
        code = 0x7eu;
    } else if (units < 8u) {
        code = units;
    } else {
        float units_f = (float)units;
        int p = (int)((__float_as_uint(units_f) >> 23u) & 0xFFu) - 127;
        u32 shift = (u32)(3 - p);
        float mul = __uint_as_float((shift + 127u) << 23u);
        u32 q = q4_rne_nonneg(units_f * mul);
        int biased = p - 2;
        if (q == 16u) {
            q = 8u;
            biased = biased + 1;
        }
        code = biased > 15 ? 0x7eu : (biased <= 0 ? q : (((u32)biased << 3u) | (q - 8u)));
    }
    return is_nan ? 0x7fu : (sign | code);
}
__device__ __forceinline__ u32 q4_fp8_code_scaled(float v, float scale) {
    bool usable = scale > 0.0f;
    float safe_scale = usable ? scale : 1.0f;
    return q4_f32_to_fp8(usable ? v / safe_scale : 0.0f);
}
__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float q4_silu(float x) { return x / (1.0f + expf(-x)); }
// Warp collectives (32 lanes; the sum/max is broadcast to every lane, matching
// the DSL warp_active_* semantics).
__device__ __forceinline__ float q4_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xFFFFFFFFu, v, o); }
    return v;
}
__device__ __forceinline__ float q4_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o)); }
    return v;
}
// NeoX rotate-half partial RoPE angle: pos * theta^(-2*pair/rope_dims).
__device__ __forceinline__ float q4_rope_angle(float pos, u32 pair, u32 rope_dims, float theta) {
    return pos * exp2f(log2f(theta) * (-2.0f * (float)pair / (float)rope_dims));
}
__device__ __forceinline__ void q4_rope_pair(float &x0, float &x1, float pos, u32 pair,
                                             u32 rope_dims, float theta) {
    float angle = q4_rope_angle(pos, pair, rope_dims, theta);
    float c = cosf(angle);
    float s = sinf(angle);
    float a = x0 * c - x1 * s;
    float b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}
// KV cache codecs (runtime dtype; mirror of qwen4_dsl_ops.cpp).
// kv_dtype: 0 = f32 position_major, 1 = bf16 blocked64, 2 = fp8_e4m3 blocked64.
__device__ __forceinline__ u32 q4_kv_blocked_code(u32 head, u32 pos, u32 channel,
                                                  u32 head_dim, u32 capacity) {
    u32 blocks = (capacity + 63u) / 64u;
    return (head * blocks + pos / 64u) * (64u * head_dim) + (pos % 64u) * head_dim + channel;
}
__device__ __forceinline__ float q4_kv_load(const float *cache, const float *scale, u32 pos,
                                            u32 head, u32 channel, u32 kv_heads, u32 head_dim,
                                            u32 capacity, u32 kv_dtype) {
    if (kv_dtype == 0u) {
        return cache[(u64)pos * (kv_heads * head_dim) + head * head_dim + channel];
    }
    u32 code = q4_kv_blocked_code(head, pos, channel, head_dim, capacity);
    const u32 *cw = (const u32 *)cache;
    if (kv_dtype == 1u) {
        u32 word = cw[code / 2u];
        return q4_bf16_to_f32((word >> ((code % 2u) * 16u)) & 0xFFFFu);
    }
    u32 word = cw[code / 4u];
    u32 blocks = (capacity + 63u) / 64u;
    float sc = scale[head * blocks + pos / 64u];
    return q4_fp8_to_f32((word >> ((code % 4u) * 8u)) & 0xFFu) * sc;
}
// Warp-cooperative (1+w)-convention RMSNorm + partial NeoX RoPE of one row.
// All lanes of the warp must enter (the sum of squares is a warp collective).
__device__ __forceinline__ void q4_norm_rope_row(const float *src, u32 src_base, const float *w,
                                                 float *dst, u32 dst_base, u32 dim, u32 rope_dims,
                                                 float pos, float theta, float eps,
                                                 u32 one_plus_w, u32 lane) {
    float ss = 0.0f;
    for (u32 i = lane; i < dim; i += 32u) {
        float v = src[src_base + i];
        ss += v * v;
    }
    ss = q4_warp_sum(ss);
    float inv = rsqrtf(ss / (float)dim + eps);
    u32 half = rope_dims / 2u;
    for (u32 p = lane; p < half; p += 32u) {
        float w0 = w[p];
        float w1 = w[p + half];
        if (one_plus_w != 0u) {
            w0 += 1.0f;
            w1 += 1.0f;
        }
        float x0 = src[src_base + p] * inv * w0;
        float x1 = src[src_base + p + half] * inv * w1;
        float angle = q4_rope_angle(pos, p, rope_dims, theta);
        float c = cosf(angle);
        float s = sinf(angle);
        dst[dst_base + p] = x0 * c - x1 * s;
        dst[dst_base + p + half] = x0 * s + x1 * c;
    }
    for (u32 i = rope_dims + lane; i < dim; i += 32u) {
        float we = w[i];
        if (one_plus_w != 0u) { we += 1.0f; }
        dst[dst_base + i] = src[src_base + i] * inv * we;
    }
}
// The fp8_e4m3 blocked64 online-append region (one CTA per (block, kv_head);
// the exact online rule of qwen/kv_cache_layout.h: the block scale only ever
// grows, and a grown block rewrites its valid prefix against the new scale).
__device__ __forceinline__ void q4_kv_append_fp8_region(
    const float *src, float *cache, float *scale_buf, u32 head, u32 block, u32 new_begin,
    u32 new_end, u32 base_pos, u32 head_dim, u32 kv_heads, u32 block_count, float *warp_max,
    float *ctl, u32 ctl_base) {
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5u;
    const u32 row_words = head_dim / 4u;
    const u32 scale_slot = head * block_count + block;
    // Phase 1: block maximum over the NEW rows.
    float local = 0.0f;
    for (u32 i = new_begin * row_words + tid; i < new_end * row_words; i += 128u) {
        u32 pos_in_block = i / row_words;
        u32 c = (i % row_words) * 4u;
        u32 row = block * 64u + pos_in_block - base_pos;
        u64 base = ((u64)row * kv_heads + head) * head_dim + c;
        for (u32 j = 0u; j < 4u; ++j) {
            float value = src[base + j];
            float magnitude = value < 0.0f ? -value : value;
            bool counts = magnitude > -3.402823466e38f && magnitude < 3.402823466e38f;
            local = fmaxf(local, counts ? magnitude : 448.0f);
        }
    }
    float warp_value = q4_warp_max(local);
    if (lane == 0u) { warp_max[wid] = warp_value; }
    __syncthreads();
    if (tid == 0u) {
        float block_max = 0.0f;
        for (u32 w = 0u; w < 4u; ++w) { block_max = fmaxf(block_max, warp_max[w]); }
        float old_scale = scale_buf[scale_slot];
        // ONE rounded reciprocal multiply (1/448), never a division.
        float new_scale = fmaxf(old_scale, block_max > 0.0f ? block_max * (1.0f / 448.0f) : 0.0f);
        scale_buf[scale_slot] = new_scale;
        ctl[ctl_base + 0u] = new_scale;
        ctl[ctl_base + 1u] = old_scale;
        ctl[ctl_base + 2u] = new_scale > old_scale ? 1.0f : 0.0f;
    }
    __syncthreads();
    float scale_new = ctl[ctl_base + 0u];
    float scale_old = ctl[ctl_base + 1u];
    bool grows = ctl[ctl_base + 2u] > 0.5f;
    // Phase 2: write the new rows (and the whole valid prefix if the scale grew).
    u32 first_word = grows ? 0u : new_begin * row_words;
    u32 *cw = (u32 *)cache;
    for (u32 i = first_word + tid; i < new_end * row_words; i += 128u) {
        u32 pos_in_block = i / row_words;
        u32 c = (i % row_words) * 4u;
        u32 code = (head * block_count + block) * (64u * head_dim) + pos_in_block * head_dim + c;
        u32 word = 0u;
        if (pos_in_block < new_begin) {
            u32 old_word = cw[code / 4u];
            for (u32 j = 0u; j < 4u; ++j) {
                float value = q4_fp8_to_f32((old_word >> (8u * j)) & 0xFFu) * scale_old;
                word = word | (q4_fp8_code_scaled(value, scale_new) << (8u * j));
            }
        } else {
            u32 row = block * 64u + pos_in_block - base_pos;
            u64 base = ((u64)row * kv_heads + head) * head_dim + c;
            for (u32 j = 0u; j < 4u; ++j) {
                word = word | (q4_fp8_code_scaled(src[base + j], scale_new) << (8u * j));
            }
        }
        cw[code / 4u] = word;
    }
    __syncthreads();
}
)CUDA";

// ---------------------------------------------------------------------------
// Kernel bodies (one per entry; the prelude is prepended by
// qwen4_nvrtc_compose_source).
// ---------------------------------------------------------------------------

// 1. embed_replicate4: one thread per (t, d); decodes table[tokens[t], d] once
//    and writes the C branch-major copies.
inline constexpr char qwen4_nvrtc_body_embed_replicate4[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_embed_replicate4(
    const u32 *ids, const u32 *table, const float *scales, float *X_out, u32 tokens, u32 H,
    u32 C, u32 vocab, u32 fmt, u32 group) {
    u64 linear = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= (u64)tokens * H || H == 0u) { return; }
    u32 t = (u32)(linear / H);
    u32 d = (u32)(linear % H);
    u32 id = ids[t];
    if (id >= vocab) { return; }
    u64 index = (u64)id * H + d;
    float v;
    if (fmt == 0u) {
        u32 word = table[index >> 1u];
        v = q4_bf16_to_f32((word >> ((u32)(index & 1u) * 16u)) & 0xFFFFu);
    } else {
        u32 pack = q4_pack_of(fmt);
        u32 word = table[index / pack];
        u32 gpr = (H + group - 1u) / group;
        float scale = scales[(u64)id * gpr + d / group];
        if (fmt == 3u) {
            v = q4_w4_to_f32((word >> ((u32)(index & 7u) * 4u)) & 0xFu) * scale;
        } else if (fmt == 2u) {
            v = q4_q8_to_f32((word >> ((u32)(index & 3u) * 8u)) & 0xFFu) * scale;
        } else {
            v = q4_fp8_to_f32((word >> ((u32)(index & 3u) * 8u)) & 0xFFu) * scale;
        }
    }
    for (u32 c = 0u; c < C; ++c) { X_out[((u64)t * C + c) * H + d] = v; }
}
)CUDA";

// 2. qwen4_nvrtc_gemv: one warp per output column n; one pass over K with M
//    register accumulators (M in [1, 8]) so each weight word is loaded ONCE
//    via __ldg across all M tokens; warp-shuffle reduction; optional residual.
inline constexpr char qwen4_nvrtc_body_gemv[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_gemv(
    const float *x, const u32 *w, const float *scales, const float *residual, float *y, u32 M,
    u32 N, u32 K, u32 fmt, u32 group, u32 has_residual) {
    u32 warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp >= N || M == 0u || M > 8u || K == 0u) { return; }
    u32 pack = q4_pack_of(fmt);
    u32 words = K / pack;
    u32 gpr = fmt != 0u ? (K + group - 1u) / group : 0u;
    u32 group_words = fmt != 0u ? group / pack : 1u;
    u64 w_base = (u64)warp * words;
    float acc[8];
    #pragma unroll
    for (u32 m = 0u; m < 8u; ++m) { acc[m] = 0.0f; }
    for (u32 wi = lane; wi < words; wi += 32u) {
        u32 word = __ldg(w + w_base + wi);
        u32 ki = wi * pack;
        float scale = fmt != 0u ? __ldg(scales + (u64)warp * gpr + wi / group_words) : 1.0f;
        float wv[8];
        q4_decode_word(word, scale, fmt, wv);
        for (u32 j = 0u; j < pack; ++j) {
            for (u32 m = 0u; m < M; ++m) { acc[m] += __ldg(x + (u64)m * K + ki + j) * wv[j]; }
        }
    }
    for (u32 m = 0u; m < M; ++m) {
        float s = q4_warp_sum(acc[m]);
        if (lane == 0u) {
            float v = s;
            if (has_residual != 0u) { v += residual[(u64)m * N + warp]; }
            y[(u64)m * N + warp] = v;
        }
    }
}
)CUDA";

// 3. qwen4_nvrtc_gemm_tiled: one thread per (m, n) output (any shape,
//    including small M, narrow N and ragged K); FP32 accumulation; optional
//    residual.
inline constexpr char qwen4_nvrtc_body_gemm_tiled[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_gemm_tiled(
    const float *x, const u32 *w, const float *scales, const float *residual, float *y, u32 M,
    u32 N, u32 K, u32 fmt, u32 group, u32 has_residual) {
    u64 linear = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= (u64)M * N || K == 0u) { return; }
    u32 m = (u32)(linear / N);
    u32 n = (u32)(linear % N);
    u32 pack = q4_pack_of(fmt);
    u32 words = K / pack;
    u32 gpr = fmt != 0u ? (K + group - 1u) / group : 0u;
    u32 group_words = fmt != 0u ? group / pack : 1u;
    u64 w_base = (u64)n * words;
    float acc = 0.0f;
    for (u32 wi = 0u; wi < words; ++wi) {
        u32 word = w[w_base + wi];
        u32 ki = wi * pack;
        float scale = fmt != 0u ? scales[(u64)n * gpr + wi / group_words] : 1.0f;
        float wv[8];
        q4_decode_word(word, scale, fmt, wv);
        for (u32 j = 0u; j < pack; ++j) { acc += x[(u64)m * K + ki + j] * wv[j]; }
    }
    if (has_residual != 0u) { acc += residual[(u64)m * N + n]; }
    y[(u64)m * N + n] = acc;
}
)CUDA";

// 4. qwen4_nvrtc_gemm_tc: BF16 tensor-core GEMM
//    (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) for M >= 16,
//    N >= 64, K % 32 == 0. All four weight formats are widened to BF16 in the
//    double-buffered shared tile with the exact FP32 scale multiplication
//    (Qwen3.5's winning bf16_widen strategy); activations round FP32 -> BF16
//    once at the shared-tile boundary; accumulation is FP32. Block tile
//    32(M) x 64(N) x 32(K), 8 warps in a 2 x 4 grid (warp tile 16 x 16).
inline constexpr char qwen4_nvrtc_body_gemm_tc[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(256) qwen4_nvrtc_gemm_tc(
    const float *x, const u32 *w, const float *scales, const float *residual, float *y, u32 M,
    u32 N, u32 K, u32 fmt, u32 group, u32 has_residual) {
    const u32 BM = 32u;
    const u32 BN = 64u;
    const u32 BK = 32u;
    __shared__ u32 s_x[2][32][16];
    __shared__ u32 s_w[2][64][16];
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5u;
    const u32 warp_m = wid >> 2u;// 0..1
    const u32 warp_n = wid & 3u; // 0..3
    const u32 m0 = blockIdx.y * BM;
    const u32 n0 = blockIdx.x * BN;
    const u32 gpr = fmt != 0u ? (K + group - 1u) / group : 0u;
    const u32 ktiles = K / BK;// host gate guarantees K % 32 == 0
    float c[2][4];
    #pragma unroll
    for (u32 i = 0u; i < 2u; ++i) {
        #pragma unroll
        for (u32 j = 0u; j < 4u; ++j) { c[i][j] = 0.0f; }
    }
    // Stage one K tile of x (rounded to BF16) and w (widened to BF16 with the
    // exact FP32 scale multiply) into shared buffer `buf`.
    auto stage = [&](u32 tile, u32 buf) {
        u32 kbase = tile * BK;
        for (u32 i = tid; i < BM * (BK / 2u); i += 256u) {
            u32 r = i / (BK / 2u);
            u32 kw = i % (BK / 2u);
            u32 gm = m0 + r;
            u32 gk = kbase + kw * 2u;
            u32 word = 0u;
            if (gm < M) {
                word = q4_pack_bf16x2(x[(u64)gm * K + gk], x[(u64)gm * K + gk + 1u]);
            }
            s_x[buf][r][kw] = word;
        }
        for (u32 i = tid; i < BN * (BK / 2u); i += 256u) {
            u32 r = i / (BK / 2u);
            u32 kw = i % (BK / 2u);
            u32 gn = n0 + r;
            u32 gk = kbase + kw * 2u;
            u32 word = 0u;
            if (gn < N) {
                if (fmt == 0u) {
                    word = w[((u64)gn * K + gk) >> 1u];
                } else {
                    float scale = scales[(u64)gn * gpr + gk / group];
                    u32 src = w[((u64)gn * K + gk) / q4_pack_of(fmt)];
                    float lo, hi;
                    if (fmt == 3u) {
                        u32 sh = (gk & 7u) * 4u;
                        lo = q4_w4_to_f32((src >> sh) & 0xFu) * scale;
                        hi = q4_w4_to_f32((src >> (sh + 4u)) & 0xFu) * scale;
                    } else if (fmt == 2u) {
                        u32 sh = (gk & 3u) * 8u;
                        lo = q4_q8_to_f32((src >> sh) & 0xFFu) * scale;
                        hi = q4_q8_to_f32((src >> (sh + 8u)) & 0xFFu) * scale;
                    } else {
                        u32 sh = (gk & 3u) * 8u;
                        lo = q4_fp8_to_f32((src >> sh) & 0xFFu) * scale;
                        hi = q4_fp8_to_f32((src >> (sh + 8u)) & 0xFFu) * scale;
                    }
                    word = q4_pack_bf16x2(lo, hi);
                }
            }
            s_w[buf][r][kw] = word;
        }
    };
    stage(0u, 0u);
    __syncthreads();
    for (u32 t = 0u; t < ktiles; ++t) {
        u32 buf = t & 1u;
        if (t + 1u < ktiles) { stage(t + 1u, buf ^ 1u); }
        // Warp fragment rows/columns of the m16n8k16 mma (no ldmatrix: the
        // packed-bf16-pair shared words ARE the fragment registers).
        u32 ar = lane >> 2u;
        u32 acw = (lane & 3u);
        #pragma unroll
        for (u32 ks = 0u; ks < BK / 16u; ++ks) {
            u32 cw = acw + ks * 8u;
            u32 a0 = s_x[buf][warp_m * 16u + ar][cw];
            u32 a1 = s_x[buf][warp_m * 16u + ar + 8u][cw];
            u32 a2 = s_x[buf][warp_m * 16u + ar][cw + 4u];
            u32 a3 = s_x[buf][warp_m * 16u + ar + 8u][cw + 4u];
            #pragma unroll
            for (u32 f = 0u; f < 2u; ++f) {
                u32 bn = warp_n * 16u + f * 8u + ar;
                u32 b0 = s_w[buf][bn][cw];
                u32 b1 = s_w[buf][bn][cw + 4u];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(c[f][0]), "+f"(c[f][1]), "+f"(c[f][2]), "+f"(c[f][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }
    // Epilogue: c[f] fragment (row r = lane/4 (+8), col cc = (lane%4)*2 (+1)).
    u32 r = lane >> 2u;
    u32 cc = (lane & 3u) * 2u;
    #pragma unroll
    for (u32 f = 0u; f < 2u; ++f) {
        u32 nbase = n0 + warp_n * 16u + f * 8u;
        #pragma unroll
        for (u32 half = 0u; half < 2u; ++half) {
            u32 gm = m0 + warp_m * 16u + r + half * 8u;
            #pragma unroll
            for (u32 e = 0u; e < 2u; ++e) {
                u32 gn = nbase + cc + e;
                if (gm < M && gn < N) {
                    float v = c[f][half * 2u + e];
                    if (has_residual != 0u) { v += residual[(u64)gm * N + gn]; }
                    y[(u64)gm * N + gn] = v;
                }
            }
        }
    }
}
)CUDA";

// 5. qwen4_nvrtc_moe_expert_fused_small_m: fused single-CTA MoE expert for
//    M in [1, 4], I <= 512: gate_up [M, 2I] -> SiLU(gate)*up in shared memory
//    (M * I * 4 <= 8 KiB) -> down [M, H] written straight to y, ONE launch
//    instead of three (gate_up + swiglu + down) with ZERO intermediate global
//    memory traffic.
inline constexpr char qwen4_nvrtc_body_moe_expert_fused_real[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(256) qwen4_nvrtc_moe_expert_fused_small_m(
    const float *x, const u32 *w_gu, const float *sc_gu, const u32 *w_dn, const float *sc_dn,
    float *y, u32 M, u32 H, u32 I, u32 fmt, u32 group) {
    __shared__ float s_gu[4u * 1024u]; // gate_up [M, 2I]
    __shared__ float s_act[4u * 512u]; // SiLU(gate) * up [M, I]
    const u32 tid = threadIdx.x;
    const u32 lane = tid & 31u;
    const u32 wid = tid >> 5u;
    const u32 pack = q4_pack_of(fmt);
    const u32 I2 = 2u * I;
    // Phase 1: gate_up[m, n] = x[m, :] . W_gu[n, :].
    {
        const u32 words = H / pack;
        const u32 gpr = fmt != 0u ? (H + group - 1u) / group : 0u;
        const u32 gw = fmt != 0u ? group / pack : 1u;
        for (u32 n = wid; n < I2; n += 8u) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 wi = lane; wi < words; wi += 32u) {
                u32 word = __ldg(w_gu + (u64)n * words + wi);
                u32 ki = wi * pack;
                float scale = fmt != 0u ? __ldg(sc_gu + (u64)n * gpr + wi / gw) : 1.0f;
                float wv[8];
                q4_decode_word(word, scale, fmt, wv);
                for (u32 j = 0u; j < pack; ++j) {
                    for (u32 m = 0u; m < M; ++m) { acc[m] += __ldg(x + (u64)m * H + ki + j) * wv[j]; }
                }
            }
            for (u32 m = 0u; m < M; ++m) {
                float s = q4_warp_sum(acc[m]);
                if (lane == 0u) { s_gu[m * I2 + n] = s; }
            }
        }
    }
    __syncthreads();
    // Phase 2: act = SiLU(gate) * up, entirely in shared memory.
    for (u32 i = tid; i < M * I; i += 256u) {
        u32 m = i / I;
        u32 ii = i % I;
        float g = s_gu[m * I2 + ii];
        float u = s_gu[m * I2 + I + ii];
        s_act[m * I + ii] = q4_silu(g) * u;
    }
    __syncthreads();
    // Phase 3: y[m, d] = act[m, :] . W_dn[d, :], written straight to y.
    {
        const u32 words = I / pack;
        const u32 gpr = fmt != 0u ? (I + group - 1u) / group : 0u;
        const u32 gw = fmt != 0u ? group / pack : 1u;
        for (u32 d = wid; d < H; d += 8u) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (u32 wi = lane; wi < words; wi += 32u) {
                u32 word = __ldg(w_dn + (u64)d * words + wi);
                u32 ki = wi * pack;
                float scale = fmt != 0u ? __ldg(sc_dn + (u64)d * gpr + wi / gw) : 1.0f;
                float wv[8];
                q4_decode_word(word, scale, fmt, wv);
                for (u32 j = 0u; j < pack; ++j) {
                    for (u32 m = 0u; m < M; ++m) { acc[m] += s_act[m * I + ki + j] * wv[j]; }
                }
            }
            for (u32 m = 0u; m < M; ++m) {
                float s = q4_warp_sum(acc[m]);
                if (lane == 0u) { y[(u64)m * H + d] = s; }
            }
        }
    }
}
)CUDA";

// 6. hc_branch_rmsnorm: one warp per (t, c) row over H dims.
inline constexpr char qwen4_nvrtc_body_hc_branch_rmsnorm[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_hc_branch_rmsnorm(
    const float *X, const float *w, float *norm_out, u32 tokens, u32 streams, u32 hidden,
    float eps, u32 one_plus_w) {
    u32 warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp >= tokens * streams || hidden == 0u) { return; }
    u32 t = warp / streams;
    u32 c = warp % streams;
    u64 base = (u64)t * (streams * hidden) + (u64)c * hidden;
    float ss = 0.0f;
    for (u32 i = lane; i < hidden; i += 32u) {
        float v = X[base + i];
        ss += v * v;
    }
    ss = q4_warp_sum(ss);
    float inv = rsqrtf(ss / (float)hidden + eps);
    for (u32 i = lane; i < hidden; i += 32u) {
        float we = w[(u64)c * hidden + i];
        if (one_plus_w != 0u) { we += 1.0f; }
        norm_out[base + i] = X[base + i] * inv * we;
    }
}
)CUDA";

// 7. hc_silu_scale: r = SiLU(down_out / C). One thread per (t, b).
inline constexpr char qwen4_nvrtc_body_hc_silu_scale[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_hc_silu_scale(
    const float *down_out, float *r_out, u32 tokens, u32 bottleneck, float inv_c) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)tokens * bottleneck) { return; }
    r_out[i] = q4_silu(down_out[i] * inv_c);
}
)CUDA";

// 8. hc_gate_mix_avg: block_in[t, d] = (1/C) * sum_c sigmoid(up_out) * norm_X.
inline constexpr char qwen4_nvrtc_body_hc_gate_mix_avg[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_hc_gate_mix_avg(
    const float *norm_X, const float *up_out, float *block_in, u32 tokens, u32 streams,
    u32 hidden) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)tokens * hidden) { return; }
    u32 t = (u32)(i / hidden);
    u32 d = (u32)(i % hidden);
    float inv_c = 1.0f / (float)streams;
    float acc = 0.0f;
    for (u32 c = 0u; c < streams; ++c) {
        u64 idx = (u64)t * (streams * hidden) + (u64)c * hidden + d;
        acc += q4_sigmoid(up_out[idx]) * norm_X[idx];
    }
    block_in[(u64)t * hidden + d] = acc * inv_c;
}
)CUDA";

// 9. hc_scale_sigmoid2: inj = 2 * sigmoid(inject_out / C).
inline constexpr char qwen4_nvrtc_body_hc_scale_sigmoid2[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_hc_scale_sigmoid2(
    const float *inject_out, float *inj_out, u32 tokens, u32 streams, float inv_c) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)tokens * streams) { return; }
    inj_out[i] = 2.0f * q4_sigmoid(inject_out[i] * inv_c);
}
)CUDA";

// 10. hc_post_inject: X[t, c*H+d] += inj[t, c] * y[t, d] (in-place residual).
inline constexpr char qwen4_nvrtc_body_hc_post_inject[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_hc_post_inject(
    float *X_inout, const float *y, const float *inj, u32 tokens, u32 streams, u32 hidden) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)tokens * hidden) { return; }
    u32 t = (u32)(i / hidden);
    u32 d = (u32)(i % hidden);
    for (u32 c = 0u; c < streams; ++c) {
        u64 idx = (u64)t * (streams * hidden) + (u64)c * hidden + d;
        X_inout[idx] = X_inout[idx] + inj[(u64)t * streams + c] * y[i];
    }
}
)CUDA";

// 11. ple_kv_norm_gate: one warp per (token, stream). w_k/w_q are per-stream
//     gammas (gamma_stride = hidden, w_k[c*hidden + i]) for the real qwen4exp
//     checkpoint, or one shared [hidden] gamma broadcast over the streams
//     (gamma_stride = 0) for the legacy canonical manifest.
inline constexpr char qwen4_nvrtc_body_ple_kv_norm_gate[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_ple_kv_norm_gate(
    const float *X, const float *K, const float *V, const float *w_k, const float *w_q,
    float *gv, u32 tokens, u32 streams, u32 hidden, float eps, u32 one_plus_w, u32 gamma_stride) {
    u32 warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp >= tokens * streams) { return; }
    u32 t = warp / streams;
    u32 c = warp % streams;
    u64 xc_base = (u64)t * (streams * hidden) + (u64)c * hidden;
    u32 g_base = c * gamma_stride;
    u64 v_base = (u64)t * hidden;
    float sk = 0.0f;
    float sx = 0.0f;
    for (u32 i = lane; i < hidden; i += 32u) {
        float kv = K[xc_base + i];
        float xv = X[xc_base + i];
        sk += kv * kv;
        sx += xv * xv;
    }
    sk = q4_warp_sum(sk);
    sx = q4_warp_sum(sx);
    float rk = rsqrtf(sk / (float)hidden + eps);
    float rx = rsqrtf(sx / (float)hidden + eps);
    float dot = 0.0f;
    for (u32 i = lane; i < hidden; i += 32u) {
        float wke = w_k[g_base + i];
        float wqe = w_q[g_base + i];
        if (one_plus_w != 0u) {
            wke += 1.0f;
            wqe += 1.0f;
        }
        float nk = K[xc_base + i] * rk * wke;
        float nq = X[xc_base + i] * rx * wqe;
        dot += nk * nq;
    }
    dot = q4_warp_sum(dot);
    float d_c = dot / sqrtf((float)hidden);
    float mag = sqrtf(fmaxf(fabsf(d_c), 1.0e-6f));
    float g = d_c != 0.0f ? copysignf(mag, d_c) : 0.0f;// sign(0) == 0
    float sig = 1.0f / (1.0f + expf(-g));
    for (u32 i = lane; i < hidden; i += 32u) { gv[xc_base + i] = sig * V[v_base + i]; }
}
)CUDA";

// 12. ple_dilated_conv4_silu_add: one warp per (token, stream); the RMSNorm of
//     every causally reachable tap time is recomputed inside the warp (same
//     lane assignment and reduction order regardless of the chunking, so
//     chunked and full prefill agree bit-for-bit).
inline constexpr char qwen4_nvrtc_body_ple_dilated_conv4[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_ple_dilated_conv4_silu_add(
    const float *gv, const float *norm_conv_w, const float *conv_w, const float *history_in,
    float *X_inout, float *history_out, u32 tokens, u32 streams, u32 hidden, u32 kernel,
    u32 dilation, float eps, u32 one_plus_w) {
    float inv_rms[4];
    u32 warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp >= tokens * streams || kernel == 0u || kernel > 4u) { return; }
    u32 t = warp / streams;
    u32 c = warp % streams;
    u32 ch_base = c * hidden;
    u32 sw = streams * hidden;
    u32 hist_len = (kernel - 1u) * dilation;
    for (u32 k = 0u; k < kernel; ++k) {
        int tau = (int)t - (int)((kernel - 1u - k) * dilation);
        if (tau >= 0) {
            u64 base = (u64)tau * sw + ch_base;
            float s = 0.0f;
            for (u32 i = lane; i < hidden; i += 32u) {
                float v = gv[base + i];
                s += v * v;
            }
            s = q4_warp_sum(s);
            inv_rms[k] = rsqrtf(s / (float)hidden + eps);
        }
    }
    for (u32 il = lane; il < hidden; il += 32u) {
        u32 ch = ch_base + il;
        float wn = norm_conv_w[ch];
        if (one_plus_w != 0u) { wn += 1.0f; }
        float conv = 0.0f;
        for (u32 k = 0u; k < kernel; ++k) {
            int tau = (int)t - (int)((kernel - 1u - k) * dilation);
            float sample;
            if (tau >= 0) {
                sample = gv[(u64)tau * sw + ch] * inv_rms[k] * wn;
            } else {
                // history_in holds NORMALIZED samples.
                u32 hidx = (u32)((int)hist_len + tau);
                sample = history_in[(u64)hidx * sw + ch];
            }
            conv += conv_w[(u64)ch * kernel + k] * sample;
        }
        float gv_t = gv[(u64)t * sw + ch];
        float ple_out = gv_t + conv / (1.0f + expf(-conv));
        u64 xidx = (u64)t * sw + ch;
        X_inout[xidx] = X_inout[xidx] + ple_out;
        // history_out[j] = the normalized sample at time T-hist_len+j.
        int j = (int)t - ((int)tokens - (int)hist_len);
        if (j >= 0 && j < (int)hist_len) {
            history_out[(u64)j * sw + ch] = gv_t * inv_rms[kernel - 1u] * wn;
        }
        // T < hist_len: the leading history_out entries shift over from
        // history_in (handled once, by the t == 0 warps).
        if (t == 0u) {
            for (u32 jj = 0u; jj < hist_len; ++jj) {
                if ((int)jj < (int)hist_len - (int)tokens) {
                    history_out[(u64)jj * sw + ch] = history_in[(u64)(jj + tokens) * sw + ch];
                }
            }
        }
    }
}
)CUDA";

// 13. gdn_conv4_silu_l2norm: one warp per (t, qk_head) Q/K item or (t, v_head)
//     V item.
inline constexpr char qwen4_nvrtc_body_gdn_conv4_silu_l2norm[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_gdn_conv4_silu_l2norm(
    const float *qkv_in, const float *conv_w, const float *history_in, float *q_out, float *k_out,
    float *v_out, u32 tokens, u32 qk_heads, u32 v_heads, u32 head_dim, u32 kernel, float eps) {
    u32 item = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 q_dim = qk_heads * head_dim;
    u32 qkv = 2u * q_dim + v_heads * head_dim;
    u32 hist = kernel - 1u;
    if (item >= tokens * (qk_heads + v_heads) || head_dim == 0u || (head_dim % 32u) != 0u ||
        head_dim > 128u || tokens == 0u || kernel == 0u || kernel > 8u) {
        return;
    }
    if (item < tokens * qk_heads) {
        // Q/K item: conv + SiLU + per-head L2 norm + Q scale.
        u32 t = item / qk_heads;
        u32 h = item % qk_heads;
        u32 q_base = h * head_dim;
        u32 k_base = q_dim + h * head_dim;
        float qv[4];
        float kv[4];
        float ssq = 0.0f;
        float ssk = 0.0f;
        u32 it = 0u;
        for (u32 i = lane; i < head_dim; i += 32u, ++it) {
            u32 ch_q = q_base + i;
            u32 ch_k = k_base + i;
            float accq = 0.0f;
            float acck = 0.0f;
            for (u32 k = 0u; k < kernel; ++k) {
                int tau = (int)t - (int)(kernel - 1u - k);
                float sq, sk;
                if (tau >= 0) {
                    sq = qkv_in[(u64)tau * qkv + ch_q];
                    sk = qkv_in[(u64)tau * qkv + ch_k];
                } else {
                    u32 hidx = (u32)((int)hist + tau);
                    sq = history_in[(u64)hidx * qkv + ch_q];
                    sk = history_in[(u64)hidx * qkv + ch_k];
                }
                accq += conv_w[(u64)ch_q * kernel + k] * sq;
                acck += conv_w[(u64)ch_k * kernel + k] * sk;
            }
            qv[it] = q4_silu(accq);
            kv[it] = q4_silu(acck);
            ssq += qv[it] * qv[it];
            ssk += kv[it] * kv[it];
        }
        ssq = q4_warp_sum(ssq);
        ssk = q4_warp_sum(ssk);
        float invq = rsqrtf(ssq + eps);
        float invk = rsqrtf(ssk + eps);
        float q_scale = rsqrtf((float)head_dim);
        it = 0u;
        for (u32 i = lane; i < head_dim; i += 32u, ++it) {
            u64 dst = ((u64)t * qk_heads + h) * head_dim + i;
            q_out[dst] = qv[it] * invq * q_scale;
            k_out[dst] = kv[it] * invk;
        }
    } else {
        // V item: conv + SiLU only.
        u32 vi = item - tokens * qk_heads;
        u32 t = vi / v_heads;
        u32 h = vi % v_heads;
        u32 v_base = 2u * q_dim + h * head_dim;
        for (u32 i = lane; i < head_dim; i += 32u) {
            u32 ch = v_base + i;
            float acc = 0.0f;
            for (u32 k = 0u; k < kernel; ++k) {
                int tau = (int)t - (int)(kernel - 1u - k);
                float s;
                if (tau >= 0) {
                    s = qkv_in[(u64)tau * qkv + ch];
                } else {
                    u32 hidx = (u32)((int)hist + tau);
                    s = history_in[(u64)hidx * qkv + ch];
                }
                acc += conv_w[(u64)ch * kernel + k] * s;
            }
            v_out[((u64)t * v_heads + h) * head_dim + i] = q4_silu(acc);
        }
    }
}
)CUDA";

// 14. gdn_ring_update: ONE warp rewrites the conv ring with the last
//     (kernel-1) raw samples of [history_in, qkv_in].
inline constexpr char qwen4_nvrtc_body_gdn_ring_update[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(32) qwen4_nvrtc_gdn_ring_update(
    const float *qkv_in, const float *history_in, float *history_out, u32 tokens, u32 qkv_dim,
    u32 kernel) {
    u32 lane = threadIdx.x;
    u32 hist = kernel - 1u;
    for (u32 j = 0u; j < hist; ++j) {
        int tau = (int)tokens - (int)hist + (int)j;
        for (u32 ch = lane; ch < qkv_dim; ch += 32u) {
            float v;
            if (tau >= 0) {
                v = qkv_in[(u64)tau * qkv_dim + ch];
            } else {
                v = history_in[(u64)((int)hist + tau) * qkv_dim + ch];
            }
            history_out[(u64)j * qkv_dim + ch] = v;
        }
        __syncwarp();
    }
}
)CUDA";

// 15. gdn_gates: beta = sigmoid(b); g = -exp(a_log) * softplus(a + dt_bias).
inline constexpr char qwen4_nvrtc_body_gdn_gates[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_gdn_gates(
    const float *a, const float *b, const float *a_log, const float *dt_bias, float *beta_out,
    float *g_out, u32 tokens, u32 v_heads) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (u64)tokens * v_heads) { return; }
    u32 h = (u32)(i % v_heads);
    beta_out[i] = q4_sigmoid(b[i]);
    float x = a[i] + dt_bias[h];
    float sp = x > 20.0f ? x : logf(1.0f + expf(x));
    g_out[i] = -expf(a_log[h]) * sp;
}
)CUDA";

// 16. gdn_recurrent: one 128-thread block per V head; FP32 state update;
//     Qwen4 consecutive V-head pairing (qk_h = v_h / (v_heads / qk_heads)).
inline constexpr char qwen4_nvrtc_body_gdn_recurrent[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_gdn_recurrent(
    const float *q, const float *k, const float *v, const float *beta, const float *g,
    float *state, float *out, u32 tokens, u32 qk_heads, u32 v_heads, u32 head_dim) {
    __shared__ float sk[128];
    __shared__ float sq[128];
    u32 h = blockIdx.x;
    if (h >= v_heads || head_dim == 0u || head_dim > 128u || (head_dim % 32u) != 0u ||
        tokens == 0u || qk_heads == 0u) {
        return;
    }
    u32 qkh = h / (v_heads / qk_heads);
    u32 lane = threadIdx.x & 31u;
    u32 wid = threadIdx.x >> 5u;
    u32 cols_per_warp = head_dim / 4u;
    u32 v_col = wid * cols_per_warp + lane;
    bool owns_col = lane < cols_per_warp;
    u64 s_base = (u64)h * head_dim * head_dim;
    float col[128];
    for (u32 ki = 0u; ki < head_dim; ++ki) { col[ki] = 0.0f; }
    if (owns_col) {
        for (u32 ki = 0u; ki < head_dim; ++ki) { col[ki] = state[s_base + (u64)ki * head_dim + v_col]; }
    }
    for (u32 t = 0u; t < tokens; ++t) {
        u32 th = t * v_heads + h;
        float alpha = expf(g[th]);
        float bt = beta[th];
        u64 qk_row = ((u64)t * qk_heads + qkh) * head_dim;
        for (u32 i = threadIdx.x; i < head_dim; i += 128u) {
            sk[i] = k[qk_row + i];
            sq[i] = q[qk_row + i];
        }
        __syncthreads();
        // Decay + pred = S_bar^T k (per-thread serial over the key axis).
        float dot = 0.0f;
        for (u32 ki = 0u; ki < head_dim; ++ki) {
            col[ki] = col[ki] * alpha;
            dot += col[ki] * sk[ki];
        }
        float vv = 0.0f;
        if (owns_col) { vv = v[((u64)t * v_heads + h) * head_dim + v_col]; }
        float err = vv - dot;
        for (u32 ki = 0u; ki < head_dim; ++ki) { col[ki] = col[ki] + bt * sk[ki] * err; }
        float o = 0.0f;
        for (u32 ki = 0u; ki < head_dim; ++ki) { o += col[ki] * sq[ki]; }
        if (owns_col) { out[((u64)t * v_heads + h) * head_dim + v_col] = o; }
        __syncthreads();
    }
    if (owns_col) {
        for (u32 ki = 0u; ki < head_dim; ++ki) { state[s_base + (u64)ki * head_dim + v_col] = col[ki]; }
    }
}
)CUDA";

// 17. gdn_chunk64_wy_ut: one 128-thread block per V head; the WY/UT algebraic
//     chunk-64 prefill recurrence (the exact algebra of the step-by-step
//     recurrence).
inline constexpr char qwen4_nvrtc_body_gdn_chunk64_wy_ut[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_gdn_chunk64_wy_ut(
    const float *q, const float *k, const float *v, const float *beta, const float *g,
    float *state, float *w_scratch, float *v_new_scratch, float *out, u32 tokens, u32 qk_heads,
    u32 v_heads, u32 head_dim) {
    __shared__ float a[64u * 64u];
    __shared__ float sg[64u];
    __shared__ float sb[64u];
    __shared__ float row[64u];
    u32 h = blockIdx.x;
    u32 tid = threadIdx.x;
    if (h >= v_heads || head_dim == 0u || head_dim > 128u || qk_heads == 0u || tokens == 0u) {
        return;
    }
    u32 qkh = h / (v_heads / qk_heads);
    u64 s_base = (u64)h * head_dim * head_dim;
    bool owns_col = tid < head_dim;
    float col[128];
    for (u32 ki = 0u; ki < head_dim; ++ki) { col[ki] = 0.0f; }
    if (owns_col) {
        for (u32 ki = 0u; ki < head_dim; ++ki) { col[ki] = state[s_base + (u64)ki * head_dim + tid]; }
    }
    for (u32 chunk = 0u; chunk < (tokens + 63u) / 64u; ++chunk) {
        u32 t0 = chunk * 64u;
        u32 count = tokens - t0 < 64u ? tokens - t0 : 64u;
        // Chunk-local FP32 cumulative log decay (thread 0).
        if (tid == 0u) {
            float sum = 0.0f;
            for (u32 i = 0u; i < count; ++i) {
                u32 th = (t0 + i) * v_heads + h;
                sum += g[th];
                sg[i] = sum;
                sb[i] = beta[th];
            }
        }
        __syncthreads();
        // A[i,j] = beta_i (k_i . k_j) exp(sg_i - sg_j), i > j.
        for (u32 idx = tid; idx < 64u * 64u; idx += 128u) {
            u32 i = idx / 64u;
            u32 j = idx % 64u;
            float value = 0.0f;
            if (i > j && i < count && j < count) {
                float dot = 0.0f;
                for (u32 d = 0u; d < head_dim; ++d) {
                    dot += k[((u64)(t0 + i) * qk_heads + qkh) * head_dim + d] *
                           k[((u64)(t0 + j) * qk_heads + qkh) * head_dim + d];
                }
                value = sb[i] * dot * expf(sg[i] - sg[j]);
            }
            a[idx] = value;
        }
        __syncthreads();
        // UT transform: A <- (I + strict_lower(A))^-1, staged rows.
        for (u32 i = 0u; i < count; ++i) {
            for (u32 j = tid; j <= i; j += 128u) {
                float value = i == j ? 1.0f : 0.0f;
                for (u32 l = j; l < i; ++l) { value -= a[i * 64u + l] * a[l * 64u + j]; }
                row[j] = value;
            }
            __syncthreads();
            for (u32 j = tid; j <= i; j += 128u) { a[i * 64u + j] = row[j]; }
            __syncthreads();
        }
        // W = A_inv * diag(beta * exp(sg)) * K.
        for (u32 idx = tid; idx < count * head_dim; idx += 128u) {
            u32 i = idx / head_dim;
            u32 d = idx % head_dim;
            float value = 0.0f;
            for (u32 j = 0u; j <= i; ++j) {
                value += a[i * 64u + j] * sb[j] * expf(sg[j]) *
                         k[((u64)(t0 + j) * qk_heads + qkh) * head_dim + d];
            }
            w_scratch[((u64)(t0 + i) * v_heads + h) * head_dim + d] = value;
        }
        __syncthreads();
        // v_new = A_inv * diag(beta) * V - W * H_c.
        for (u32 i = 0u; i < count; ++i) {
            if (owns_col) {
                float u = 0.0f;
                for (u32 j = 0u; j <= i; ++j) {
                    u += a[i * 64u + j] * sb[j] * v[((u64)(t0 + j) * v_heads + h) * head_dim + tid];
                }
                float correction = 0.0f;
                for (u32 d = 0u; d < head_dim; ++d) {
                    correction += w_scratch[((u64)(t0 + i) * v_heads + h) * head_dim + d] * col[d];
                }
                v_new_scratch[((u64)(t0 + i) * v_heads + h) * head_dim + tid] = u - correction;
            }
        }
        __syncthreads();
        // A <- causal output coefficients (q_i . k_j) exp(sg_i - sg_j), i >= j.
        for (u32 idx = tid; idx < 64u * 64u; idx += 128u) {
            u32 i = idx / 64u;
            u32 j = idx % 64u;
            float value = 0.0f;
            if (i >= j && i < count && j < count) {
                float dot = 0.0f;
                for (u32 d = 0u; d < head_dim; ++d) {
                    dot += q[((u64)(t0 + i) * qk_heads + qkh) * head_dim + d] *
                           k[((u64)(t0 + j) * qk_heads + qkh) * head_dim + d];
                }
                value = dot * expf(sg[i] - sg[j]);
            }
            a[idx] = value;
        }
        __syncthreads();
        // o_i = exp(sg_i) q_i H_c + sum_{j<=i} A_out[i,j] v_new[j].
        for (u32 i = 0u; i < count; ++i) {
            if (owns_col) {
                float cross = 0.0f;
                for (u32 d = 0u; d < head_dim; ++d) {
                    cross += q[((u64)(t0 + i) * qk_heads + qkh) * head_dim + d] * col[d];
                }
                cross *= expf(sg[i]);
                float intra = 0.0f;
                for (u32 j = 0u; j <= i; ++j) {
                    intra += a[i * 64u + j] * v_new_scratch[((u64)(t0 + j) * v_heads + h) * head_dim + tid];
                }
                out[((u64)(t0 + i) * v_heads + h) * head_dim + tid] = cross + intra;
            }
        }
        __syncthreads();
        // H = exp(g_last) H + sum_i k_i (x) v_new[i] exp(g_last - sg_i).
        float g_last = sg[count - 1u];
        if (owns_col) {
            for (u32 d = 0u; d < head_dim; ++d) {
                float value = col[d] * expf(g_last);
                for (u32 i = 0u; i < count; ++i) {
                    value += k[((u64)(t0 + i) * qk_heads + qkh) * head_dim + d] *
                             v_new_scratch[((u64)(t0 + i) * v_heads + h) * head_dim + tid] *
                             expf(g_last - sg[i]);
                }
                col[d] = value;
            }
        }
        __syncthreads();
    }
    if (owns_col) {
        for (u32 d = 0u; d < head_dim; ++d) { state[s_base + (u64)d * head_dim + tid] = col[d]; }
    }
}
)CUDA";

// 18. gdn_sigmoid_gated_rmsnorm: DIRECT scale w[D], sigmoid(z) output gate.
inline constexpr char qwen4_nvrtc_body_gdn_sigmoid_gated_rmsnorm[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_gdn_sigmoid_gated_rmsnorm(
    const float *x, const float *z, const float *w, float *out, u32 tokens, u32 v_heads,
    u32 head_dim, float eps) {
    u32 warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp >= tokens * v_heads || head_dim == 0u) { return; }
    u32 t = warp / v_heads;
    u32 h = warp % v_heads;
    u64 base = ((u64)t * v_heads + h) * head_dim;
    float ss = 0.0f;
    for (u32 i = lane; i < head_dim; i += 32u) {
        float v = x[base + i];
        ss += v * v;
    }
    ss = q4_warp_sum(ss);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    for (u32 i = lane; i < head_dim; i += 32u) {
        float n = x[base + i] * inv * w[i];
        out[base + i] = n * q4_sigmoid(z[base + i]);
    }
}
)CUDA";

// 19. qsa_prepare_qkv_idx: one warp per (t, slot); slots = Qh (q+gate) + KVh
//     (k) + idx_qh (idx_q) + 1 (raw idx k).
inline constexpr char qwen4_nvrtc_body_qsa_prepare_qkv_idx[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_qsa_prepare_qkv_idx(
    const float *q_gate, const float *k_in, const float *idx_qk, const float *q_norm_w,
    const float *k_norm_w, const float *idx_q_norm_w, float *q_out, float *gate_out, float *k_out,
    float *idx_q_out, float *idx_raw_k_out, u32 tokens, u32 pos0, u32 q_heads, u32 kv_heads,
    u32 head_dim, u32 idx_q_heads, u32 idx_head_dim, u32 rope_dims, float rope_theta, float eps,
    u32 one_plus_w) {
    u32 item = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    u32 slots = q_heads + kv_heads + idx_q_heads + 1u;
    if (item >= tokens * slots) { return; }
    u32 t = item / slots;
    u32 slot = item % slots;
    float pos = (float)(pos0 + t);
    u32 q_dim = q_heads * head_dim;
    u32 idx_total = (idx_q_heads + 1u) * idx_head_dim;
    if (slot < q_heads) {
        // Q head: per-head [Q | gate] split; norm + RoPE on Q only.
        u32 h = slot;
        u32 src_base = t * (2u * q_dim) + h * (2u * head_dim);
        q4_norm_rope_row(q_gate, src_base, q_norm_w, q_out, (t * q_heads + h) * head_dim, head_dim,
                         rope_dims, pos, rope_theta, eps, one_plus_w, lane);
        for (u32 i = lane; i < head_dim; i += 32u) {
            gate_out[((u64)t * q_heads + h) * head_dim + i] = q_gate[(u64)src_base + head_dim + i];
        }
    } else if (slot < q_heads + kv_heads) {
        // K head: norm + RoPE.
        u32 h = slot - q_heads;
        q4_norm_rope_row(k_in, (t * kv_heads + h) * head_dim, k_norm_w, k_out,
                         (t * kv_heads + h) * head_dim, head_dim, rope_dims, pos, rope_theta, eps,
                         one_plus_w, lane);
    } else if (slot < q_heads + kv_heads + idx_q_heads) {
        // Index query head: norm + RoPE.
        u32 h = slot - q_heads - kv_heads;
        q4_norm_rope_row(idx_qk, t * idx_total + h * idx_head_dim, idx_q_norm_w, idx_q_out,
                         (t * idx_q_heads + h) * idx_head_dim, idx_head_dim, rope_dims, pos,
                         rope_theta, eps, one_plus_w, lane);
    } else {
        // Shared raw index key: un-normalized, un-rotated.
        for (u32 i = lane; i < idx_head_dim; i += 32u) {
            idx_raw_k_out[(u64)t * idx_head_dim + i] =
                idx_qk[(u64)t * idx_total + idx_q_heads * idx_head_dim + i];
        }
    }
}
)CUDA";

// 20. qsa_kv_append_f32_bf16: one thread per (token, kv_head, word); each
//     thread produces every code of its word (no read-modify-write race).
inline constexpr char qwen4_nvrtc_body_qsa_kv_append_f32_bf16[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_qsa_kv_append_f32_bf16(
    const float *k_in, const float *v_in, float *k_cache, float *v_cache, u32 tokens, u32 kv_heads,
    u32 head_dim, u32 pos0, u32 capacity, u32 kv_dtype) {
    u32 epw = kv_dtype == 0u ? 1u : 2u;
    u32 words_per_head = head_dim / epw;
    u32 width = kv_heads * words_per_head;
    u64 linear = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= (u64)tokens * width || tokens == 0u) { return; }
    u32 wcol = (u32)(linear % words_per_head);
    u32 row = (u32)(linear / words_per_head);
    u32 h = row % kv_heads;
    u32 t = row / kv_heads;
    u32 pos = pos0 + t;
    if (pos >= capacity) { return; }
    u32 channel = wcol * epw;
    u64 src = ((u64)t * kv_heads + h) * head_dim + channel;
    if (kv_dtype == 0u) {
        u64 dst = (u64)pos * (kv_heads * head_dim) + (u64)h * head_dim + channel;
        k_cache[dst] = k_in[src];
        v_cache[dst] = v_in[src];
    } else {
        u32 code = q4_kv_blocked_code(h, pos, channel, head_dim, capacity);
        u32 kw = q4_f32_to_bf16(k_in[src]) | (q4_f32_to_bf16(k_in[src + 1u]) << 16u);
        u32 vw = q4_f32_to_bf16(v_in[src]) | (q4_f32_to_bf16(v_in[src + 1u]) << 16u);
        ((u32 *)k_cache)[code / 2u] = kw;
        ((u32 *)v_cache)[code / 2u] = vw;
    }
}
)CUDA";

// 21. qsa_kv_append_fp8: one 128-thread CTA per (touched 64-position block,
//     kv_head); fp8_e4m3 blocked64 with online per-(kv_head, block) scales.
inline constexpr char qwen4_nvrtc_body_qsa_kv_append_fp8[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_qsa_kv_append_fp8(
    const float *k_in, const float *v_in, float *k_cache, float *v_cache, float *k_scale,
    float *v_scale, u32 tokens, u32 kv_heads, u32 head_dim, u32 pos0, u32 capacity) {
    __shared__ float warp_max[4];
    __shared__ float ctl[12];// [0..2] = K decision, [6..8] = V decision
    u32 block_count = (capacity + 63u) / 64u;
    u32 touched = (pos0 % 64u + tokens + 63u) / 64u;
    u32 block_id = blockIdx.x;
    if (block_id >= touched * kv_heads || tokens == 0u || head_dim == 0u || kv_heads == 0u ||
        (head_dim % 4u) != 0u) {
        return;
    }
    u32 head = block_id % kv_heads;
    u32 block = pos0 / 64u + block_id / kv_heads;
    u32 block_start = block * 64u;
    u32 new_begin = (pos0 > block_start ? pos0 : block_start) - block_start;
    u32 end_pos = pos0 + tokens < block_start + 64u ? pos0 + tokens : block_start + 64u;
    u32 new_end = end_pos - block_start;
    if (new_end > new_begin) {
        q4_kv_append_fp8_region(k_in, k_cache, k_scale, head, block, new_begin, new_end, pos0,
                                head_dim, kv_heads, block_count, warp_max, ctl, 0u);
        q4_kv_append_fp8_region(v_in, v_cache, v_scale, head, block, new_begin, new_end, pos0,
                                head_dim, kv_heads, block_count, warp_max, ctl, 6u);
    }
}
)CUDA";

// 22. qsa_idx_compress_groups: one 128-thread block per complete group
//     (mean-pool -> (1+w) RMSNorm -> group-start partial RoPE).
inline constexpr char qwen4_nvrtc_body_qsa_idx_compress_groups[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_qsa_idx_compress_groups(
    const float *idx_raw_k, const float *raw_k_tail, const float *idx_k_norm_w,
    float *compressed_k, u32 tokens, u32 tail_len, u32 group_start_pos, u32 block_size,
    u32 idx_head_dim, u32 rope_dims, float rope_theta, float eps, u32 one_plus_w) {
    // stage holds one full compressed row: idx_head_dim <= 256 (the canonical
    // Qwen4 indexer width), 1 KiB. The previous 128-float stage silently
    // produced NOTHING at the canonical idx_head_dim = 256 (the early-return
    // guard fired) and would have overflowed shared memory without it.
    __shared__ float stage[256];
    __shared__ float part[4];
    u32 g = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 wid = tid >> 5u;
    u32 num_groups = (tail_len + tokens) / block_size;
    if (g >= num_groups || idx_head_dim == 0u || idx_head_dim > 256u) { return; }
    u32 group_pos = group_start_pos + g * block_size;
    u32 block = group_pos / block_size;
    // Phase 1: mean-pool the raw keys of the group.
    for (u32 d = tid; d < idx_head_dim; d += 128u) {
        float acc = 0.0f;
        for (u32 j = 0u; j < block_size; ++j) {
            u32 s = g * block_size + j;
            float v;
            if (s < tail_len) {
                v = raw_k_tail[(u64)s * idx_head_dim + d];
            } else {
                v = idx_raw_k[(u64)(s - tail_len) * idx_head_dim + d];
            }
            acc += v;
        }
        stage[d] = acc / (float)block_size;
    }
    __syncthreads();
    // Phase 2: sum of squares (block reduction, deterministic fold). Strided
    // so idx_head_dim = 256 covers all 256 staged values; for idx_head_dim <=
    // 128 every thread still owns exactly one element, bit-identical to the
    // previous single-element form.
    float ss = 0.0f;
    for (u32 d = tid; d < idx_head_dim; d += 128u) { ss += stage[d] * stage[d]; }
    ss = q4_warp_sum(ss);
    if (lane == 0u) { part[wid] = ss; }
    __syncthreads();
    float total = part[0] + part[1] + part[2] + part[3];
    float inv = rsqrtf(total / (float)idx_head_dim + eps);
    // Phase 3: (1+w) RMSNorm, staged and written un-rotated.
    for (u32 d = tid; d < idx_head_dim; d += 128u) {
        float we = idx_k_norm_w[d];
        if (one_plus_w != 0u) { we += 1.0f; }
        float n = stage[d] * inv * we;
        stage[d] = n;
        compressed_k[(u64)block * idx_head_dim + d] = n;
    }
    __syncthreads();
    // Phase 4: partial RoPE at the GROUP-START position.
    u32 half = rope_dims / 2u;
    for (u32 p = tid; p < half; p += 128u) {
        float x0 = stage[p];
        float x1 = stage[p + half];
        float angle = q4_rope_angle((float)group_pos, p, rope_dims, rope_theta);
        float c = cosf(angle);
        float s = sinf(angle);
        compressed_k[(u64)block * idx_head_dim + p] = x0 * c - x1 * s;
        compressed_k[(u64)block * idx_head_dim + p + half] = x0 * s + x1 * c;
    }
}
)CUDA";

// 23. qsa_idx_tail_update: ONE warp rewrites raw_k_tail with the leftover
//     0..block_size-1 raw keys of the concatenated stream (race-free: with
//     num_groups >= 1 the sources are all new tokens; with num_groups == 0
//     source slot == destination slot).
inline constexpr char qwen4_nvrtc_body_qsa_idx_tail_update[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(32) qwen4_nvrtc_qsa_idx_tail_update(
    const float *idx_raw_k, float *raw_k_tail, u32 tokens, u32 tail_len, u32 block_size,
    u32 idx_head_dim) {
    u32 lane = threadIdx.x;
    u32 total = tail_len + tokens;
    u32 num_groups = total / block_size;
    u32 new_tail_len = total % block_size;
    for (u32 j = 0u; j < new_tail_len; ++j) {
        u32 s = num_groups * block_size + j;
        for (u32 d = lane; d < idx_head_dim; d += 32u) {
            float v;
            if (s < tail_len) {
                v = raw_k_tail[(u64)s * idx_head_dim + d];
            } else {
                v = idx_raw_k[(u64)(s - tail_len) * idx_head_dim + d];
            }
            raw_k_tail[(u64)j * idx_head_dim + d] = v;
        }
        __syncwarp();
    }
    // Zero the unused tail slots so the whole raw_k_tail buffer is a
    // deterministic function of the logical state.
    for (u32 j = new_tail_len; j < block_size - 1u; ++j) {
        for (u32 d = lane; d < idx_head_dim; d += 32u) { raw_k_tail[(u64)j * idx_head_dim + d] = 0.0f; }
    }
}
)CUDA";

// 24. qsa_idx_score_blocks: one warp per (t, b): score = sum_h
//     ReLU(dot(idx_q[t, h], compressed_k[b])) / sqrt(idx_D).
inline constexpr char qwen4_nvrtc_body_qsa_idx_score_blocks[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_qsa_idx_score_blocks(
    const float *idx_q, const float *compressed_k, float *scores, u32 tokens, u32 pos0,
    u32 block_size, u32 idx_q_heads, u32 idx_head_dim, u32 score_stride, u32 blocks_per_query) {
    u32 item = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (item >= tokens * blocks_per_query || idx_q_heads > 4u) { return; }
    u32 t = item / blocks_per_query;
    u32 b = item % blocks_per_query;
    u32 num_complete = (pos0 + t) / block_size;
    if (b >= num_complete) { return; }
    float dots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 d = lane; d < idx_head_dim; d += 32u) {
        for (u32 h = 0u; h < idx_q_heads; ++h) {
            dots[h] += idx_q[((u64)t * idx_q_heads + h) * idx_head_dim + d] *
                       compressed_k[(u64)b * idx_head_dim + d];
        }
    }
    float score = 0.0f;
    for (u32 h = 0u; h < idx_q_heads; ++h) {
        dots[h] = q4_warp_sum(dots[h]);
        score += fmaxf(dots[h], 0.0f);
    }
    if (lane == 0u) {
        scores[(u64)t * score_stride + b] = score * rsqrtf((float)idx_head_dim);
    }
}
)CUDA";

// 25. qsa_idx_topk_select: one 128-thread block per query; deterministic
//     top-K (lower block index breaks ties), ascending emission, current-group
//     causal tail, -1 padding, valid_count at slot max_selected. Shared: 512
//     uints (top_k_blocks <= 512) = 2 KiB.
inline constexpr char qwen4_nvrtc_body_qsa_idx_topk_select[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_qsa_idx_topk_select(
    float *scores, int *selected_indices, u32 tokens, u32 pos0, u32 block_size, u32 top_k_blocks,
    u32 score_stride, u32 max_selected) {
    __shared__ u32 sel[512];
    __shared__ float part_s[4];
    __shared__ u32 part_i[4];
    u32 t = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 wid = tid >> 5u;
    u32 row_stride = max_selected + 1u;
    const float kNegInf = -3.402823466e38f;
    if (t >= tokens || top_k_blocks > 512u) { return; }
    u32 pos_t = pos0 + t;
    u32 num_complete = pos_t / block_size;
    u32 count = num_complete < top_k_blocks ? num_complete : top_k_blocks;
    // Phase 1: `count` iterations of block-wide argmax (score desc, lower
    // block index breaks ties), marking selected scores -inf.
    for (u32 i = 0u; i < count; ++i) {
        float bs = kNegInf;
        u32 bi = 0xFFFFFFFFu;
        for (u32 b = tid; b < num_complete; b += 128u) {
            float s = scores[(u64)t * score_stride + b];
            if (s > bs || (s == bs && b < bi)) {
                bs = s;
                bi = b;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float o_s = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
            u32 o_i = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (o_s > bs || (o_s == bs && o_i < bi)) {
                bs = o_s;
                bi = o_i;
            }
        }
        if (lane == 0u) {
            part_s[wid] = bs;
            part_i[wid] = bi;
        }
        __syncthreads();
        float fs = part_s[0];
        u32 fi = part_i[0];
        for (u32 w = 1u; w < 4u; ++w) {
            if (part_s[w] > fs || (part_s[w] == fs && part_i[w] < fi)) {
                fs = part_s[w];
                fi = part_i[w];
            }
        }
        if (tid == 0u) {
            scores[(u64)t * score_stride + fi] = kNegInf;
            sel[i] = fi;
        }
        __syncthreads();
    }
    // Phase 2: ascending selection sort of sel[0..count).
    for (u32 i = 0u; i < count; ++i) {
        u32 mi = 0xFFFFFFFFu;
        for (u32 j = i + tid; j < count; j += 128u) { mi = mi < sel[j] ? mi : sel[j]; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            u32 o_i = __shfl_xor_sync(0xFFFFFFFFu, mi, o);
            mi = mi < o_i ? mi : o_i;
        }
        if (lane == 0u) { part_i[wid] = mi; }
        __syncthreads();
        u32 m01 = part_i[0] < part_i[1] ? part_i[0] : part_i[1];
        u32 m23 = part_i[2] < part_i[3] ? part_i[2] : part_i[3];
        u32 gm = m01 < m23 ? m01 : m23;
        if (tid == 0u) {
            u32 pos = i;
            bool found = false;
            for (u32 j = i; j < count; ++j) {
                if (!found && sel[j] == gm) {
                    pos = j;
                    found = true;
                }
            }
            u32 tmp = sel[i];
            sel[i] = sel[pos];
            sel[pos] = tmp;
        }
        __syncthreads();
    }
    // Phase 3: emission (selected blocks ascending, then the current group's
    // causal tail, then -1 padding + valid count).
    u32 group_base = (pos_t / block_size) * block_size;
    u32 tail_count = pos_t % block_size + 1u;
    for (u32 s = tid; s < count * block_size; s += 128u) {
        u32 b = sel[s / block_size];
        selected_indices[(u64)t * row_stride + s] = (int)(b * block_size + s % block_size);
    }
    for (u32 e = tid; e < tail_count; e += 128u) {
        selected_indices[(u64)t * row_stride + count * block_size + e] = (int)(group_base + e);
    }
    u32 valid = count * block_size + tail_count;
    for (u32 s = valid + tid; s < max_selected; s += 128u) {
        selected_indices[(u64)t * row_stride + s] = -1;
    }
    if (tid == 0u) { selected_indices[(u64)t * row_stride + max_selected] = (int)valid; }
}
)CUDA";

// 26. qsa_sparse_attn: one warp per (t, q_head); online FP32 softmax over the
//     valid_count selected keys in row order; scale 1/sqrt(head_dim); fused
//     sigmoid(gate) epilogue. kv_dtype: 0 f32, 1 bf16 blocked64, 2 fp8 blocked64.
inline constexpr char qwen4_nvrtc_body_qsa_sparse_attn[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_qsa_sparse_attn(
    const float *q, const float *gate, const float *k_cache, const float *v_cache,
    const float *k_scale, const float *v_scale, const int *selected_indices, float *out,
    u32 tokens, u32 q_heads, u32 kv_heads, u32 head_dim, u32 capacity, u32 kv_dtype,
    u32 max_selected, u32 row_stride) {
    u32 item = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (item >= tokens * q_heads || head_dim == 0u || head_dim > 256u ||
        (head_dim % 32u) != 0u || q_heads % kv_heads != 0u) {
        return;
    }
    u32 t = item / q_heads;
    u32 qh = item % q_heads;
    u32 kvh = qh / (q_heads / kv_heads);
    u32 valid = (u32)selected_indices[(u64)t * row_stride + max_selected];
    float qreg[8];
    float acc[8];
    #pragma unroll
    for (u32 j = 0u; j < 8u; ++j) {
        qreg[j] = 0.0f;
        acc[j] = 0.0f;
    }
    u32 hd32 = head_dim / 32u;
    for (u32 j = 0u; j < hd32; ++j) {
        qreg[j] = q[((u64)t * q_heads + qh) * head_dim + lane + j * 32u];
    }
    float m = -3.402823466e38f;
    float l = 0.0f;
    for (u32 jj = 0u; jj < valid; ++jj) {
        u32 p = (u32)selected_indices[(u64)t * row_stride + jj];
        float dot = 0.0f;
        for (u32 j = 0u; j < hd32; ++j) {
            dot += qreg[j] * q4_kv_load(k_cache, k_scale, p, kvh, lane + j * 32u, kv_heads,
                                        head_dim, capacity, kv_dtype);
        }
        dot = q4_warp_sum(dot);
        float score = dot * rsqrtf((float)head_dim);
        float m_new = fmaxf(m, score);
        float corr = expf(m - m_new);
        float p_exp = expf(score - m_new);
        l = l * corr + p_exp;
        for (u32 j = 0u; j < hd32; ++j) {
            acc[j] = acc[j] * corr + p_exp * q4_kv_load(v_cache, v_scale, p, kvh, lane + j * 32u,
                                                        kv_heads, head_dim, capacity, kv_dtype);
        }
        m = m_new;
    }
    for (u32 j = 0u; j < hd32; ++j) {
        u32 d = lane + j * 32u;
        float o = l > 0.0f ? acc[j] / l : 0.0f;
        out[((u64)t * q_heads + qh) * head_dim + d] =
            o * q4_sigmoid(gate[((u64)t * q_heads + qh) * head_dim + d]);
    }
}
)CUDA";

// 27. moe_router_topk: one warp per query: FP32 softmax + deterministic top-K
//     (lower expert id breaks ties) + renormalize. E <= 1024, top_k <= 32.
inline constexpr char qwen4_nvrtc_body_moe_router_topk[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_moe_router_topk(
    const float *logits, u32 *indices, float *weights, u32 tokens, u32 experts, u32 top_k) {
    u32 warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp >= tokens || experts == 0u || experts > 1024u || top_k == 0u || top_k > 32u) {
        return;
    }
    u32 per_lane = (experts + 31u) / 32u;
    float mx = -3.402823466e38f;
    for (u32 e = lane; e < experts; e += 32u) { mx = fmaxf(mx, logits[(u64)warp * experts + e]); }
    mx = q4_warp_max(mx);
    // Lane-local unnormalized exp values + selection marks (monotonic with the
    // softmax probabilities, so the selection order is identical).
    float val[32];
    u32 marked[32];
    for (u32 j = 0u; j < per_lane; ++j) {
        u32 e = lane + j * 32u;
        marked[j] = 0u;
        val[j] = e < experts ? expf(logits[(u64)warp * experts + e] - mx) : 0.0f;
    }
    float wsum = 0.0f;
    for (u32 i = 0u; i < top_k; ++i) {
        float bs = -3.402823466e38f;
        u32 bj = 0xFFFFFFFFu;
        for (u32 j = 0u; j < per_lane; ++j) {
            if (marked[j] == 0u && val[j] > bs) {
                bs = val[j];
                bj = j;
            }
        }
        u32 be = bj != 0xFFFFFFFFu ? lane + bj * 32u : 0xFFFFFFFFu;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float o_s = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
            u32 o_e = __shfl_xor_sync(0xFFFFFFFFu, be, o);
            if (o_s > bs || (o_s == bs && o_e < be)) {
                bs = o_s;
                be = o_e;
            }
        }
        // The owner lane marks the selected expert.
        if (lane == be % 32u) { marked[be / 32u] = 1u; }
        if (lane == 0u) {
            float p = expf(logits[(u64)warp * experts + be] - mx);
            wsum += p;
            indices[(u64)warp * top_k + i] = be;
            weights[(u64)warp * top_k + i] = p;
        }
    }
    // Renormalize w[j] /= sum(selected).
    if (lane == 0u) {
        for (u32 i = 0u; i < top_k; ++i) {
            weights[(u64)warp * top_k + i] = weights[(u64)warp * top_k + i] / wsum;
        }
    }
}
)CUDA";

// 28. moe_gather_tokens: x_grouped[i, d] = x[token_perm[i], d].
inline constexpr char qwen4_nvrtc_body_moe_gather_tokens[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_moe_gather_tokens(
    const float *x, const u32 *token_perm, float *x_grouped, u32 assignments, u32 hidden) {
    u64 linear = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= (u64)assignments * hidden) { return; }
    u32 i = (u32)(linear / hidden);
    u32 d = (u32)(linear % hidden);
    x_grouped[(u64)i * hidden + d] = x[(u64)token_perm[i] * hidden + d];
}
)CUDA";

// 29. swiglu: out[m, i] = SiLU(gate_up[m, i]) * gate_up[m, I+i].
inline constexpr char qwen4_nvrtc_body_swiglu[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_swiglu(
    const float *gate_up, float *out, u32 rows, u32 intermediate) {
    u64 linear = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= (u64)rows * intermediate) { return; }
    u32 m = (u32)(linear / intermediate);
    u32 i = (u32)(linear % intermediate);
    u64 base = (u64)m * (2u * intermediate);
    out[(u64)m * intermediate + i] = q4_silu(gate_up[base + i]) * gate_up[base + intermediate + i];
}
)CUDA";

// 29b. swiglu_split: out[m, i] = SiLU(gate[m, i]) * up[m, i] over SEPARATE
//      gate / up tensors (the persistent shared-expert projections).
inline constexpr char qwen4_nvrtc_body_swiglu_split[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_swiglu_split(
    const float *gate, const float *up, float *out, u32 rows, u32 intermediate) {
    u64 linear = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= (u64)rows * intermediate) { return; }
    out[linear] = q4_silu(gate[linear]) * up[linear];
}
)CUDA";

// 30. moe_scatter_to_slots: slot_outs[token_ids[i], slot_ids[i], d] =
//     y_grouped[i, d]; zero FP atomics ((token, slot) pairs are unique).
inline constexpr char qwen4_nvrtc_body_moe_scatter_to_slots[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_moe_scatter_to_slots(
    const float *y_grouped, const u32 *token_ids, const u32 *slot_ids, float *slot_outs,
    u32 assignments, u32 hidden, u32 top_k) {
    u64 linear = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= (u64)assignments * hidden) { return; }
    u32 i = (u32)(linear / hidden);
    u32 d = (u32)(linear % hidden);
    u64 dst = ((u64)token_ids[i] * top_k + slot_ids[i]) * hidden + d;
    slot_outs[dst] = y_grouped[(u64)i * hidden + d];
}
)CUDA";

// 31. moe_reduce_add_shared: out[t, d] = sum_k w[t, k] * slot_outs[t, k, d] +
//     sigmoid(shared_gate_logit[t]) * shared_out[t, d] (deterministic slot
//     order, zero FP atomics).
inline constexpr char qwen4_nvrtc_body_moe_reduce_add_shared[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_moe_reduce_add_shared(
    const float *slot_outs, const float *weights, const float *shared_out,
    const float *shared_gate_logit, float *out, u32 tokens, u32 top_k, u32 hidden) {
    u64 linear = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (linear >= (u64)tokens * hidden) { return; }
    u32 t = (u32)(linear / hidden);
    u32 d = (u32)(linear % hidden);
    float acc = q4_sigmoid(shared_gate_logit[t]) * shared_out[(u64)t * hidden + d];
    for (u32 k = 0u; k < top_k; ++k) {
        acc += weights[(u64)t * top_k + k] * slot_outs[((u64)t * top_k + k) * hidden + d];
    }
    out[(u64)t * hidden + d] = acc;
}
)CUDA";

// 32. argmax_f32: one 128-thread block per row; deterministic lowest-index
//     tie-break argmax over [M, vocab].
inline constexpr char qwen4_nvrtc_body_argmax_f32[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_argmax_f32(
    const float *logits, u32 *indices, u32 rows, u32 vocab) {
    __shared__ float part_s[4];
    __shared__ u32 part_i[4];
    u32 row = blockIdx.x;
    u32 tid = threadIdx.x;
    u32 lane = tid & 31u;
    u32 wid = tid >> 5u;
    if (row >= rows || vocab == 0u) { return; }
    float bs = -3.402823466e38f;
    u32 bi = 0xFFFFFFFFu;
    for (u32 v = tid; v < vocab; v += 128u) {
        float s = logits[(u64)row * vocab + v];
        if (s > bs || (s == bs && v < bi)) {
            bs = s;
            bi = v;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float o_s = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
        u32 o_i = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (o_s > bs || (o_s == bs && o_i < bi)) {
            bs = o_s;
            bi = o_i;
        }
    }
    if (lane == 0u) {
        part_s[wid] = bs;
        part_i[wid] = bi;
    }
    __syncthreads();
    float fs = part_s[0];
    u32 fi = part_i[0];
    for (u32 w = 1u; w < 4u; ++w) {
        if (part_s[w] > fs || (part_s[w] == fs && part_i[w] < fi)) {
            fs = part_s[w];
            fi = part_i[w];
        }
    }
    if (tid == 0u) { indices[row] = fi; }
}
)CUDA";

// ---------------------------------------------------------------------------
// 12. mtp_fc_combine: NextN/MTP FC input combine (per HC stream).
//     out[t, c*H + d] = h_proj[t, c*H + d] + e_proj[t, d]: nextn.eh_proj is
//     [e_norm(H) ; h_norm_stream(H)] -> H for EACH stream, so the embedding
//     half is broadcast and the hidden half stays in its own stream.
// ---------------------------------------------------------------------------
inline constexpr char qwen4_nvrtc_body_mtp_fc_combine[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_mtp_fc_combine(
    const float *h_proj, const float *e_proj, float *out, u32 tokens, u32 streams, u32 hidden) {
    u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 sw = (u64)streams * hidden;
    if (hidden == 0u || i >= (u64)tokens * sw) { return; }
    u64 t = i / sw;
    u64 d = i % (u64)hidden;
    out[i] = h_proj[i] + e_proj[t * (u64)hidden + d];
}
)CUDA";

// ---------------------------------------------------------------------------
// 13. mtp_hidden_rmsnorm_flat: ONE RMS over the whole C*H hidden row with the
//     [C*H] gamma (the golden checkpoint's nextn.hnorm), one warp per token. The
//     lane-strided fold and q4_warp_sum order match every other norm kernel.
// ---------------------------------------------------------------------------
inline constexpr char qwen4_nvrtc_body_mtp_flat_rmsnorm[] = R"CUDA(
extern "C" __global__ void __launch_bounds__(128) qwen4_nvrtc_mtp_flat_rmsnorm(
    const float *X, const float *w, float *norm_out, u32 tokens, u32 width, float eps,
    u32 one_plus_w) {
    u32 warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    u32 lane = threadIdx.x & 31u;
    if (warp >= tokens || width == 0u) { return; }
    u64 base = (u64)warp * width;
    float ss = 0.0f;
    for (u32 i = lane; i < width; i += 32u) {
        float v = X[base + i];
        ss += v * v;
    }
    ss = q4_warp_sum(ss);
    float inv = rsqrtf(ss / (float)width + eps);
    for (u32 i = lane; i < width; i += 32u) {
        float we = w[i];
        if (one_plus_w != 0u) { we += 1.0f; }
        norm_out[base + i] = X[base + i] * inv * we;
    }
}
)CUDA";

// ---------------------------------------------------------------------------
// The kernel table (order is the compile order of Qwen4NvrtcOps::create()).
// ---------------------------------------------------------------------------
[[nodiscard]] inline luisa::span<const Qwen4NvrtcKernelDesc> qwen4_nvrtc_kernel_table() noexcept
{
    static const Qwen4NvrtcKernelDesc table[] = {
        {"qwen4_nvrtc_embed_replicate4", qwen4_nvrtc_body_embed_replicate4, 128u, 4u},
        {"qwen4_nvrtc_gemv", qwen4_nvrtc_body_gemv, 128u, 5u},
        {"qwen4_nvrtc_gemm_tiled", qwen4_nvrtc_body_gemm_tiled, 128u, 5u},
        {"qwen4_nvrtc_gemm_tc", qwen4_nvrtc_body_gemm_tc, 256u, 5u},
        {"qwen4_nvrtc_moe_expert_fused_small_m", qwen4_nvrtc_body_moe_expert_fused_real, 256u, 6u},
        {"qwen4_nvrtc_hc_branch_rmsnorm", qwen4_nvrtc_body_hc_branch_rmsnorm, 128u, 3u},
        {"qwen4_nvrtc_hc_silu_scale", qwen4_nvrtc_body_hc_silu_scale, 128u, 2u},
        {"qwen4_nvrtc_hc_gate_mix_avg", qwen4_nvrtc_body_hc_gate_mix_avg, 128u, 3u},
        {"qwen4_nvrtc_hc_scale_sigmoid2", qwen4_nvrtc_body_hc_scale_sigmoid2, 128u, 2u},
        {"qwen4_nvrtc_hc_post_inject", qwen4_nvrtc_body_hc_post_inject, 128u, 3u},
        {"qwen4_nvrtc_ple_kv_norm_gate", qwen4_nvrtc_body_ple_kv_norm_gate, 128u, 6u},
        {"qwen4_nvrtc_ple_dilated_conv4_silu_add", qwen4_nvrtc_body_ple_dilated_conv4, 128u, 6u},
        {"qwen4_nvrtc_gdn_conv4_silu_l2norm", qwen4_nvrtc_body_gdn_conv4_silu_l2norm, 128u, 6u},
        {"qwen4_nvrtc_gdn_ring_update", qwen4_nvrtc_body_gdn_ring_update, 32u, 3u},
        {"qwen4_nvrtc_gdn_gates", qwen4_nvrtc_body_gdn_gates, 128u, 6u},
        {"qwen4_nvrtc_gdn_recurrent", qwen4_nvrtc_body_gdn_recurrent, 128u, 7u},
        {"qwen4_nvrtc_gdn_chunk64_wy_ut", qwen4_nvrtc_body_gdn_chunk64_wy_ut, 128u, 9u},
        {"qwen4_nvrtc_gdn_sigmoid_gated_rmsnorm", qwen4_nvrtc_body_gdn_sigmoid_gated_rmsnorm, 128u, 4u},
        {"qwen4_nvrtc_qsa_prepare_qkv_idx", qwen4_nvrtc_body_qsa_prepare_qkv_idx, 128u, 11u},
        {"qwen4_nvrtc_qsa_kv_append_f32_bf16", qwen4_nvrtc_body_qsa_kv_append_f32_bf16, 128u, 4u},
        {"qwen4_nvrtc_qsa_kv_append_fp8", qwen4_nvrtc_body_qsa_kv_append_fp8, 128u, 6u},
        {"qwen4_nvrtc_qsa_idx_compress_groups", qwen4_nvrtc_body_qsa_idx_compress_groups, 128u, 4u},
        {"qwen4_nvrtc_qsa_idx_tail_update", qwen4_nvrtc_body_qsa_idx_tail_update, 32u, 2u},
        {"qwen4_nvrtc_qsa_idx_score_blocks", qwen4_nvrtc_body_qsa_idx_score_blocks, 128u, 3u},
        {"qwen4_nvrtc_qsa_idx_topk_select", qwen4_nvrtc_body_qsa_idx_topk_select, 128u, 2u},
        {"qwen4_nvrtc_qsa_sparse_attn", qwen4_nvrtc_body_qsa_sparse_attn, 128u, 8u},
        {"qwen4_nvrtc_moe_router_topk", qwen4_nvrtc_body_moe_router_topk, 128u, 3u},
        {"qwen4_nvrtc_moe_gather_tokens", qwen4_nvrtc_body_moe_gather_tokens, 128u, 3u},
        {"qwen4_nvrtc_swiglu", qwen4_nvrtc_body_swiglu, 128u, 2u},
        {"qwen4_nvrtc_moe_scatter_to_slots", qwen4_nvrtc_body_moe_scatter_to_slots, 128u, 4u},
        {"qwen4_nvrtc_moe_reduce_add_shared", qwen4_nvrtc_body_moe_reduce_add_shared, 128u, 5u},
        {"qwen4_nvrtc_argmax_f32", qwen4_nvrtc_body_argmax_f32, 128u, 2u},
        // Appended after argmax so the slot indices of every earlier kernel are stable.
        {"qwen4_nvrtc_swiglu_split", qwen4_nvrtc_body_swiglu_split, 128u, 3u},
        { "qwen4_nvrtc_mtp_fc_combine", qwen4_nvrtc_body_mtp_fc_combine, 128u, 3u },
        { "qwen4_nvrtc_mtp_flat_rmsnorm", qwen4_nvrtc_body_mtp_flat_rmsnorm, 128u, 3u },
    };
    return {table, sizeof(table) / sizeof(table[0])};
}

// Composes the full translation unit of one kernel (prelude + body); empty
// string for an unknown entry.
[[nodiscard]] inline luisa::string qwen4_nvrtc_compose_source(luisa::string_view entry) noexcept
{
    for (auto&& desc : qwen4_nvrtc_kernel_table())
    {
        if (desc.entry == entry)
        {
            luisa::string source{qwen4_nvrtc_prelude};
            source.append(desc.body);
            return source;
        }
    }
    return {};
}

}// namespace luisa::qwen4
