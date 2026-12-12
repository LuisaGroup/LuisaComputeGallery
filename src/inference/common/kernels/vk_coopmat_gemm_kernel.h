// GLSL source template of the Qwen3.5-4B VULKAN cooperative-matrix prefill GEMM
// (plan P0-2 step 3). Compiled at run time by `NativeShaderExt`
// (`NativeShaderLanguage::GLSL`) on the Vulkan backend, which targets Vulkan 1.3 /
// SPIR-V 1.6 (glslang_compiler.cpp), so `GL_KHR_cooperative_matrix` (SPIR-V
// `OpCooperativeMatrixMulAddKHR`) is available with no AOT step and no DSL.
//
// Contract of the kernel -- EXACTLY the DSL / CUDA-native GEMM ABI, so the same
// `QwenDeviceTensor` feeds every path and the realizations stay
// differential-testable:
//   x        : [M, K] FP32 activations, row-major
//   w        : [N, K] packed weights, row-per-output, `uint32` words
//              (BF16: 2 codes/word; FP8 E4M3 and Q8_0: 4 codes/word)
//   scales   : the packed format's per-row K-group scales (unused by BF16)
//   residual : [M, N] FP32, added when QV_RESIDUAL is 1 (a dummy buffer otherwise)
//   y        : [M, N] FP32 out, row-major
//   push     : M, N, K (uint); the scale group is baked into the source
//
// Realizations (QV_KIND), all of them one cooperative-matrix pipeline:
//   0 BF16      - the stored codes ARE the bf16 operands (pure copy into shared).
//   1 FP8 E4M3  - the 4 codes of a word are decoded (branchless, bit-identical to
//                 qwen_fp8_e4m3_to_f32), scaled by their group scale and rounded to
//                 bf16 on the way into the shared tile.
//   2 Q8_0      - the 4 SIGNED int8 codes of a word are sign-extended exactly
//                 (they are exactly representable in bf16), scaled by the block's
//                 exact FP32 scale and rounded to bf16. ZERO activation
//                 quantization: this is the "BF16-widened" Q8_0 realization, whose
//                 numerics are the dsl-bf16 arm's.
//
// Tiling (injected): BM x BN output tile, BK k step, 32-lane warps in a
// (BM/32) x (BN/32) grid, one fixed per-warp 32x32 tile = 2x2 fragments of
// `coopmat<float, Subgroup, 16, 16, Accumulator>`. The shared A tile is
// [BM][BK+8] row-major and the shared B tile is [BN][BK+8], so B is loaded as
// `gl_CooperativeMatrixLayoutColumnMajor` with stride BK+8 (element (k,n) lives at
// sB[n][k], i.e. offset k + n*stride) -- the padding keeps consecutive rows off
// the same shared banks.
//
// The epilogue routes every 16x16 fragment through a per-warp shared float tile
// before it reaches `y`: ragged M/N then costs one bounds check per element and
// the residual add stays a plain global read, with no "store the cooperative
// matrix straight to a ragged global view" hazard.
//
// `@TOKEN@` placeholders are substituted by qwen_vk_coopmat_gemm_glsl_source();
// the standalone glslang harness under .kimix_cache substitutes the same tokens,
// so what is compiled there is the text that runs in the engine.
#ifndef QWEN_VK_COOPMAT_GEMM_KERNEL_H
#define QWEN_VK_COOPMAT_GEMM_KERNEL_H

namespace luisa::inference::dsl {

// Keep this a raw literal: the engine hands it to glslang verbatim after the
// token substitution and the Vulkan backend's reflection reads the same text.
inline constexpr char qwen_vk_coopmat_gemm_glsl_template[] = R"QVGLSL(
// Qwen3.5-4B Vulkan cooperative-matrix prefill GEMM (FP32 in/out).
// GENERATED from src/qwen/qwen/vk_coopmat_gemm_kernel.h - do not edit.
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_bfloat16 : require
#extension GL_KHR_shader_subgroup_basic : require

#define QV_BM @BM@
#define QV_BN @BN@
#define QV_BK @BK@
#define QV_WARPS @WARPS@
#define QV_THREADS (QV_WARPS * 32)
#define QV_RESIDUAL @RESIDUAL@
// 0 BF16 storage, 1 FP8 E4M3, 2 Q8_0 (all but BF16 are widened to bf16 here).
#define QV_KIND @KIND@
#define QV_GROUP @GROUP@
#define QV_STRIDE (QV_BK + 8)
#define QV_NW (QV_BN / 32)
#define QV_MW (QV_BM / 32)
#define QV_A_STEPS (QV_BM * QV_BK / (4 * QV_THREADS))
#define QV_A_ROW_GROUP (QV_THREADS / 8)
#if QV_KIND == 0
#define QV_B_WORDS (QV_BK / 2)
#else
#define QV_B_WORDS (QV_BK / 4)
#endif
#define QV_B_STEPS (QV_BN * QV_B_WORDS / QV_THREADS)

layout(local_size_x = QV_THREADS, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer QvX { float qv_x[]; };
layout(set = 0, binding = 1) readonly buffer QvW { uint qv_w[]; };
layout(set = 0, binding = 2) readonly buffer QvS { float qv_scales[]; };
layout(set = 0, binding = 3) readonly buffer QvR { float qv_residual[]; };
layout(set = 0, binding = 4) buffer QvY { float qv_y[]; };
layout(push_constant) uniform QvPush { uint M; uint N; uint K; } qv_pc;

shared bfloat16_t qv_sA[2][QV_BM * QV_STRIDE];
shared bfloat16_t qv_sB[2][QV_BN * QV_STRIDE];
shared float qv_sC[QV_WARPS][16 * 16];

// High/low half of a packed bf16 word as a bf16 value. A bf16 code IS the top 16
// bits of the FP32 encoding of the same number, so the round trip through
// uintBitsToFloat is exact and needs no bf16 bit-reinterpretation builtin.
bfloat16_t qv_bf16_lo(uint word) { return bfloat16_t(uintBitsToFloat(word << 16)); }
bfloat16_t qv_bf16_hi(uint word) { return bfloat16_t(uintBitsToFloat(word & 0xFFFF0000u)); }

#if QV_KIND == 1
// E4M3 FN -> FP32, bit-identical to qwen_fp8_e4m3_to_f32_branchless() in
// dsl_ops.cpp (normals are (s<<31)|((e+120)<<23)|(m<<20); a subnormal magnitude is
// (2^-6 + m*2^-9) - 2^-6, exact in FP32; S.1111.111 is NaN).
float qv_e4m3(uint code) {
    uint sign_bits = (code >> 7u) << 31u;
    uint e = (code >> 3u) & 0xFu;
    uint m = code & 0x7u;
    float magic = uintBitsToFloat(0x3C800000u);
    float mag = uintBitsToFloat(0x3C800000u | (m << 20u)) - magic;
    float sub = ((code & 0x80u) != 0u) ? -mag : mag;
    float normal = uintBitsToFloat(sign_bits | ((e + 120u) << 23u) | (m << 20u));
    float finite = (e == 0u) ? sub : normal;
    return (e == 0xFu && m == 0x7u) ? uintBitsToFloat(sign_bits | 0x7FC00000u) : finite;
}
#endif

#if QV_KIND == 2
// One SIGNED int8 code, sign-extended by an arithmetic shift of the word (no
// dependence on the signedness of any narrow type).
float qv_i8(uint word, uint code_index) {
    int shifted = int(word << (24u - 8u * code_index));
    return float(shifted >> 24);
}
#endif

// A: x[row0 .. row0+QV_BM) x [k0, k0+QV_BK) FP32 -> bf16 shared tile. Eight lanes
// own one row (four activations each). A ragged M row and a K tail are zero
// filled, which contributes nothing to the product.
void qv_stage_a(uint buf, uint row0, uint k0, uint tid) {
    uint lane8 = tid & 7u;
    uint rowb = tid >> 3u;
    for (uint s = 0u; s < QV_A_STEPS; ++s) {
        uint r = rowb + s * QV_A_ROW_GROUP;
        uint gm = row0 + r;
        uint gk = k0 + lane8 * 4u;
        float f0 = 0.0;
        float f1 = 0.0;
        float f2 = 0.0;
        float f3 = 0.0;
        if (gm < qv_pc.M && gk + 4u <= qv_pc.K) {
            uint base = gm * qv_pc.K + gk;
            f0 = qv_x[base];
            f1 = qv_x[base + 1u];
            f2 = qv_x[base + 2u];
            f3 = qv_x[base + 3u];
        }
        uint dst = r * QV_STRIDE + lane8 * 4u;
        qv_sA[buf][dst + 0u] = bfloat16_t(f0);
        qv_sA[buf][dst + 1u] = bfloat16_t(f1);
        qv_sA[buf][dst + 2u] = bfloat16_t(f2);
        qv_sA[buf][dst + 3u] = bfloat16_t(f3);
    }
}

// B: one weight row of one k step. BF16 copies the stored codes; FP8/Q8_0 decode
// their four codes per word, apply the row's group scale and round to bf16.
void qv_stage_b(uint buf, uint col0, uint k0, uint tid) {
#if QV_KIND == 0
    uint words_per_row = qv_pc.K >> 1u;
    for (uint s = 0u; s < QV_B_STEPS; ++s) {
        uint c = tid + s * QV_THREADS;
        uint r = c / QV_B_WORDS;
        uint cw = c % QV_B_WORDS;
        uint gn = col0 + r;
        uint gk = k0 + cw * 2u;
        uint word = 0u;
        if (gn < qv_pc.N && gk + 2u <= qv_pc.K) {
            word = qv_w[gn * words_per_row + (gk >> 1u)];
        }
        qv_sB[buf][r * QV_STRIDE + cw * 2u] = qv_bf16_lo(word);
        qv_sB[buf][r * QV_STRIDE + cw * 2u + 1u] = qv_bf16_hi(word);
    }
#else
    uint words_per_row = qv_pc.K >> 2u;
    uint groups_per_row = (qv_pc.K + QV_GROUP - 1u) / QV_GROUP;
    for (uint s = 0u; s < QV_B_STEPS; ++s) {
        uint c = tid + s * QV_THREADS;
        uint r = c / QV_B_WORDS;
        uint cw = c % QV_B_WORDS;
        uint gn = col0 + r;
        uint gk = k0 + cw * 4u;
        uint word = 0u;
        float sc = 0.0;
        if (gn < qv_pc.N && gk + 4u <= qv_pc.K) {
            word = qv_w[gn * words_per_row + (gk >> 2u)];
            sc = qv_scales[gn * groups_per_row + (gk / QV_GROUP)];
        }
        float v0;
        float v1;
        float v2;
        float v3;
#if QV_KIND == 1
        v0 = qv_e4m3(word & 0xFFu) * sc;
        v1 = qv_e4m3((word >> 8u) & 0xFFu) * sc;
        v2 = qv_e4m3((word >> 16u) & 0xFFu) * sc;
        v3 = qv_e4m3((word >> 24u) & 0xFFu) * sc;
#else
        v0 = qv_i8(word, 0u) * sc;
        v1 = qv_i8(word, 1u) * sc;
        v2 = qv_i8(word, 2u) * sc;
        v3 = qv_i8(word, 3u) * sc;
#endif
        uint dst = r * QV_STRIDE + cw * 4u;
        qv_sB[buf][dst + 0u] = bfloat16_t(v0);
        qv_sB[buf][dst + 1u] = bfloat16_t(v1);
        qv_sB[buf][dst + 2u] = bfloat16_t(v2);
        qv_sB[buf][dst + 3u] = bfloat16_t(v3);
    }
#endif
}

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint wm = warp / QV_NW;
    uint wn = warp % QV_NW;
    uint row0 = gl_WorkGroupID.y * QV_BM;
    uint col0 = gl_WorkGroupID.x * QV_BN;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> qv_zero;
    qv_zero = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    acc00 = qv_zero;
    acc01 = qv_zero;
    acc10 = qv_zero;
    acc11 = qv_zero;

    // K % QV_BK need not divide: the last k step is zero filled by the staging.
    uint kt = (qv_pc.K + QV_BK - 1u) / QV_BK;
    qv_stage_a(0u, row0, 0u, tid);
    qv_stage_b(0u, col0, 0u, tid);
    barrier();
    for (uint kb = 0u; kb < kt; ++kb) {
        uint cur = kb & 1u;
        uint nxt = cur ^ 1u;
        if (kb + 1u < kt) {
            // The next k step goes into the OTHER shared buffer while this one is
            // still being consumed, so one barrier per stage is enough.
            qv_stage_a(nxt, row0, (kb + 1u) * QV_BK, tid);
            qv_stage_b(nxt, col0, (kb + 1u) * QV_BK, tid);
        }
        for (uint kk = 0u; kk < QV_BK; kk += 16u) {
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am0;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am1;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bm0;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bm1;
            coopMatLoad(am0, qv_sA[cur], (wm * 32u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(am1, qv_sA[cur], (wm * 32u + 16u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(bm0, qv_sB[cur], (wn * 32u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(bm1, qv_sB[cur], (wn * 32u + 16u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutColumnMajor);
            acc00 = coopMatMulAdd(am0, bm0, acc00);
            acc01 = coopMatMulAdd(am0, bm1, acc01);
            acc10 = coopMatMulAdd(am1, bm0, acc10);
            acc11 = coopMatMulAdd(am1, bm1, acc11);
        }
        barrier();
    }

    // Epilogue: each 16x16 fragment goes through this warp's shared float tile, so
    // ragged M/N is one bounds check per element and the residual is a plain read.
    uint base_row = row0 + wm * 32u;
    uint base_col = col0 + wn * 32u;
    for (uint f = 0u; f < 4u; ++f) {
        if (f == 0u) {
            coopMatStore(acc00, qv_sC[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        } else if (f == 1u) {
            coopMatStore(acc01, qv_sC[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        } else if (f == 2u) {
            coopMatStore(acc10, qv_sC[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        } else {
            coopMatStore(acc11, qv_sC[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        }
        barrier();
        uint fr = (f >> 1u) * 16u;
        uint fc = (f & 1u) * 16u;
        for (uint i = lane; i < 256u; i += 32u) {
            uint r = base_row + fr + (i >> 4u);
            uint c = base_col + fc + (i & 15u);
            if (r < qv_pc.M && c < qv_pc.N) {
                uint idx = r * qv_pc.N + c;
                float v = qv_sC[warp][i];
                if (QV_RESIDUAL != 0) { v += qv_residual[idx]; }
                qv_y[idx] = v;
            }
        }
        barrier();
    }
}
)QVGLSL";

// ---------------------------------------------------------------------------
// FUSED FFN gate+up prefill GEMM with the SwiGLU epilogue (plan.md P1-3)
// ---------------------------------------------------------------------------
// One launch computes BOTH projections of the FFN pair and applies the gated
// activation in the epilogue:
//   y[m, n] = silu(x[m,:] . wg[n,:]) * (x[m,:] . wu[n,:]),  silu(g) = g / (1 + exp(-g))
// The activation tile is staged ONCE per k step (both products read it), the two
// weight tiles travel side by side, the eight 16x16 accumulator fragments (four per
// weight) live in registers and `y` is written once. Against the 2-GEMM + SwiGLU
// chain this removes one read of the activation, one [M, N] intermediate round trip
// through global memory, one launch and the separate SwiGLU pass.
//
// A COMPANION translation unit of the single-weight kernel on purpose: the argument
// list has six buffers instead of five, so keeping the two templates apart leaves
// qwen_vk_coopmat_gemm_glsl_source() byte-identical to what it was.
//
// Bindings (six buffers + push constants M, N, K):
//   0 QvX (x), 1 QvWg (w_gate), 2 QvSg (s_gate), 3 QvWu (w_up), 4 QvSu (s_up), 5 QvY (y)
//
// Shared memory (BM=64, BN=64, BK=32, 4 warps):
//   sA  [2][64 * 40] bfloat16 = 10,240 B   (one activation tile for the pair)
//   sBg [2][64 * 40] bfloat16 = 10,240 B
//   sBu [2][64 * 40] bfloat16 = 10,240 B
//   sCg [4][256]     float    =  4,096 B   (gate fragment staging)
//   sCu [4][256]     float    =  4,096 B   (up fragment staging)
//   --------------------------------------------------
//                                38,912 B <= 48 KiB
//
// NVIDIA driver note (observed in plan P1-1): the accumulator fragments are SCALAR
// `coopmat` variables (ag00..ag11, au00..au11) and never arrays of `coopmat`, and
// the shared staging uses scalar `bfloat16_t(...)` conversions - never `bf16vec4`,
// which triggers an nvgpucomp64 background crash on driver 621.01.
inline constexpr char qwen_vk_coopmat_gemm_swiglu_glsl_template[] = R"QVSWIGLSL(
// Qwen3.5-4B Vulkan cooperative-matrix FUSED FFN gate+up prefill GEMM (SwiGLU epilogue).
// GENERATED from src/qwen/qwen/vk_coopmat_gemm_kernel.h - do not edit.
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_bfloat16 : require
#extension GL_KHR_shader_subgroup_basic : require

#define QV_BM @BM@
#define QV_BN @BN@
#define QV_BK @BK@
#define QV_WARPS @WARPS@
#define QV_THREADS (QV_WARPS * 32)
// 0 BF16 storage, 1 FP8 E4M3, 2 Q8_0 (all but BF16 are widened to bf16 here).
#define QV_KIND @KIND@
#define QV_GROUP @GROUP@
#define QV_STRIDE (QV_BK + 8)
#define QV_NW (QV_BN / 32)
#define QV_A_STEPS (QV_BM * QV_BK / (4 * QV_THREADS))
#define QV_A_ROW_GROUP (QV_THREADS / 8)
#if QV_KIND == 0
#define QV_B_WORDS (QV_BK / 2)
#else
#define QV_B_WORDS (QV_BK / 4)
#endif
#define QV_B_STEPS (QV_BN * QV_B_WORDS / QV_THREADS)
#define QV_LOG2E 1.4426950408889634

layout(local_size_x = QV_THREADS, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer QvX { float qv_x[]; };
layout(set = 0, binding = 1) readonly buffer QvWg { uint qv_wg[]; };
layout(set = 0, binding = 2) readonly buffer QvSg { float qv_sg[]; };
layout(set = 0, binding = 3) readonly buffer QvWu { uint qv_wu[]; };
layout(set = 0, binding = 4) readonly buffer QvSu { float qv_su[]; };
layout(set = 0, binding = 5) buffer QvY { float qv_y[]; };
layout(push_constant) uniform QvPush { uint M; uint N; uint K; } qv_pc;

shared bfloat16_t qv_sA[2][QV_BM * QV_STRIDE];
shared bfloat16_t qv_sBg[2][QV_BN * QV_STRIDE];
shared bfloat16_t qv_sBu[2][QV_BN * QV_STRIDE];
shared float qv_sCg[QV_WARPS][16 * 16];
shared float qv_sCu[QV_WARPS][16 * 16];

// High/low half of a packed bf16 word as a bf16 value (see the single-weight kernel:
// a bf16 code IS the top 16 bits of the FP32 encoding of the same number).
bfloat16_t qv_bf16_lo(uint word) { return bfloat16_t(uintBitsToFloat(word << 16)); }
bfloat16_t qv_bf16_hi(uint word) { return bfloat16_t(uintBitsToFloat(word & 0xFFFF0000u)); }

#if QV_KIND == 1
// E4M3 FN -> FP32, bit-identical to qwen_fp8_e4m3_to_f32_branchless() in dsl_ops.cpp.
float qv_e4m3(uint code) {
    uint sign_bits = (code >> 7u) << 31u;
    uint e = (code >> 3u) & 0xFu;
    uint m = code & 0x7u;
    float magic = uintBitsToFloat(0x3C800000u);
    float mag = uintBitsToFloat(0x3C800000u | (m << 20u)) - magic;
    float sub = ((code & 0x80u) != 0u) ? -mag : mag;
    float normal = uintBitsToFloat(sign_bits | ((e + 120u) << 23u) | (m << 20u));
    float finite = (e == 0u) ? sub : normal;
    return (e == 0xFu && m == 0x7u) ? uintBitsToFloat(sign_bits | 0x7FC00000u) : finite;
}
#endif

#if QV_KIND == 2
// One SIGNED int8 code, sign-extended by an arithmetic shift (no dependence on the
// signedness of any narrow type).
float qv_i8(uint word, uint code_index) {
    int shifted = int(word << (24u - 8u * code_index));
    return float(shifted >> 24);
}
#endif

// A: x[row0 .. row0+QV_BM) x [k0, k0+QV_BK) FP32 -> bf16 shared tile. Eight lanes own
// one row (four activations each); a ragged M row and a K tail are zero filled.
// Staged ONCE per k step for the pair of projections.
void qv_stage_a(uint buf, uint row0, uint k0, uint tid) {
    uint lane8 = tid & 7u;
    uint rowb = tid >> 3u;
    for (uint s = 0u; s < QV_A_STEPS; ++s) {
        uint r = rowb + s * QV_A_ROW_GROUP;
        uint gm = row0 + r;
        uint gk = k0 + lane8 * 4u;
        float f0 = 0.0;
        float f1 = 0.0;
        float f2 = 0.0;
        float f3 = 0.0;
        if (gm < qv_pc.M && gk + 4u <= qv_pc.K) {
            uint base = gm * qv_pc.K + gk;
            f0 = qv_x[base];
            f1 = qv_x[base + 1u];
            f2 = qv_x[base + 2u];
            f3 = qv_x[base + 3u];
        }
        uint dst = r * QV_STRIDE + lane8 * 4u;
        qv_sA[buf][dst + 0u] = bfloat16_t(f0);
        qv_sA[buf][dst + 1u] = bfloat16_t(f1);
        qv_sA[buf][dst + 2u] = bfloat16_t(f2);
        qv_sA[buf][dst + 3u] = bfloat16_t(f3);
    }
}

// B: one weight row of one k step of EITHER projection. `which` selects the gate (0)
// or the up (1) weight stream AND its destination tile; it is uniform across the
// block and constant for the whole launch, so the branch is a predicated select in
// the staging loop (the alternative - two copies of this function - would double
// the template for no measurable gain).
void qv_stage_b(uint which, uint buf, uint col0, uint k0, uint tid) {
#if QV_KIND == 0
    uint words_per_row = qv_pc.K >> 1u;
    for (uint s = 0u; s < QV_B_STEPS; ++s) {
        uint c = tid + s * QV_THREADS;
        uint r = c / QV_B_WORDS;
        uint cw = c % QV_B_WORDS;
        uint gn = col0 + r;
        uint gk = k0 + cw * 2u;
        uint word = 0u;
        if (gn < qv_pc.N && gk + 2u <= qv_pc.K) {
            uint index = gn * words_per_row + (gk >> 1u);
            word = (which == 0u) ? qv_wg[index] : qv_wu[index];
        }
        uint dst = r * QV_STRIDE + cw * 2u;
        if (which == 0u) {
            qv_sBg[buf][dst] = qv_bf16_lo(word);
            qv_sBg[buf][dst + 1u] = qv_bf16_hi(word);
        } else {
            qv_sBu[buf][dst] = qv_bf16_lo(word);
            qv_sBu[buf][dst + 1u] = qv_bf16_hi(word);
        }
    }
#else
    uint words_per_row = qv_pc.K >> 2u;
    uint groups_per_row = (qv_pc.K + QV_GROUP - 1u) / QV_GROUP;
    for (uint s = 0u; s < QV_B_STEPS; ++s) {
        uint c = tid + s * QV_THREADS;
        uint r = c / QV_B_WORDS;
        uint cw = c % QV_B_WORDS;
        uint gn = col0 + r;
        uint gk = k0 + cw * 4u;
        uint word = 0u;
        float sc = 0.0;
        if (gn < qv_pc.N && gk + 4u <= qv_pc.K) {
            uint windex = gn * words_per_row + (gk >> 2u);
            uint sindex = gn * groups_per_row + (gk / QV_GROUP);
            word = (which == 0u) ? qv_wg[windex] : qv_wu[windex];
            sc = (which == 0u) ? qv_sg[sindex] : qv_su[sindex];
        }
        float v0;
        float v1;
        float v2;
        float v3;
#if QV_KIND == 1
        v0 = qv_e4m3(word & 0xFFu) * sc;
        v1 = qv_e4m3((word >> 8u) & 0xFFu) * sc;
        v2 = qv_e4m3((word >> 16u) & 0xFFu) * sc;
        v3 = qv_e4m3((word >> 24u) & 0xFFu) * sc;
#else
        v0 = qv_i8(word, 0u) * sc;
        v1 = qv_i8(word, 1u) * sc;
        v2 = qv_i8(word, 2u) * sc;
        v3 = qv_i8(word, 3u) * sc;
#endif
        uint dst = r * QV_STRIDE + cw * 4u;
        if (which == 0u) {
            qv_sBg[buf][dst + 0u] = bfloat16_t(v0);
            qv_sBg[buf][dst + 1u] = bfloat16_t(v1);
            qv_sBg[buf][dst + 2u] = bfloat16_t(v2);
            qv_sBg[buf][dst + 3u] = bfloat16_t(v3);
        } else {
            qv_sBu[buf][dst + 0u] = bfloat16_t(v0);
            qv_sBu[buf][dst + 1u] = bfloat16_t(v1);
            qv_sBu[buf][dst + 2u] = bfloat16_t(v2);
            qv_sBu[buf][dst + 3u] = bfloat16_t(v3);
        }
    }
#endif
}

// silu(g) * u = (g / (1 + exp(-g))) * u in FP32. exp() is exp2(x * log2 e), the
// substitution the DSL tiling makes (`qwen_silu`), so this epilogue is the DSL
// SwiGLU pass's arithmetic, just fused.
float qv_swiglu(float g, float u) {
    return (g / (1.0 + exp2(-g * QV_LOG2E))) * u;
}

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint wm = warp / QV_NW;
    uint wn = warp % QV_NW;
    uint row0 = gl_WorkGroupID.y * QV_BM;
    uint col0 = gl_WorkGroupID.x * QV_BN;

    // Eight SCALAR accumulator fragments: four for the gate projection, four for the
    // up projection (never arrays of coopmat - see the header note).
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ag00;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ag01;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ag10;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ag11;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> au00;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> au01;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> au10;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> au11;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> qv_zero;
    qv_zero = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    ag00 = qv_zero;
    ag01 = qv_zero;
    ag10 = qv_zero;
    ag11 = qv_zero;
    au00 = qv_zero;
    au01 = qv_zero;
    au10 = qv_zero;
    au11 = qv_zero;

    // K % QV_BK need not divide: the last k step is zero filled by the staging.
    uint kt = (qv_pc.K + QV_BK - 1u) / QV_BK;
    qv_stage_a(0u, row0, 0u, tid);
    qv_stage_b(0u, 0u, col0, 0u, tid);
    qv_stage_b(1u, 0u, col0, 0u, tid);
    barrier();
    for (uint kb = 0u; kb < kt; ++kb) {
        uint cur = kb & 1u;
        uint nxt = cur ^ 1u;
        if (kb + 1u < kt) {
            // The next k step goes into the OTHER shared buffers while this one is
            // still being consumed, so one barrier per stage is enough.
            qv_stage_a(nxt, row0, (kb + 1u) * QV_BK, tid);
            qv_stage_b(0u, nxt, col0, (kb + 1u) * QV_BK, tid);
            qv_stage_b(1u, nxt, col0, (kb + 1u) * QV_BK, tid);
        }
        for (uint kk = 0u; kk < QV_BK; kk += 16u) {
            // One pair of A fragments feeds both projections: that register reuse is
            // the second half of the fusion win.
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am0;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am1;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bg0;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bg1;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bu0;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bu1;
            coopMatLoad(am0, qv_sA[cur], (wm * 32u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(am1, qv_sA[cur], (wm * 32u + 16u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(bg0, qv_sBg[cur], (wn * 32u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(bg1, qv_sBg[cur], (wn * 32u + 16u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(bu0, qv_sBu[cur], (wn * 32u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(bu1, qv_sBu[cur], (wn * 32u + 16u) * QV_STRIDE + kk, QV_STRIDE,
                        gl_CooperativeMatrixLayoutColumnMajor);
            ag00 = coopMatMulAdd(am0, bg0, ag00);
            ag01 = coopMatMulAdd(am0, bg1, ag01);
            ag10 = coopMatMulAdd(am1, bg0, ag10);
            ag11 = coopMatMulAdd(am1, bg1, ag11);
            au00 = coopMatMulAdd(am0, bu0, au00);
            au01 = coopMatMulAdd(am0, bu1, au01);
            au10 = coopMatMulAdd(am1, bu0, au10);
            au11 = coopMatMulAdd(am1, bu1, au11);
        }
        barrier();
    }

    // Epilogue: the (gate, up) pair of each 16x16 fragment goes through this warp's
    // two shared float tiles, so ragged M/N is one bounds check per element and the
    // SwiGLU is computed in FP32 and written to `y` ONCE.
    uint base_row = row0 + wm * 32u;
    uint base_col = col0 + wn * 32u;
    for (uint f = 0u; f < 4u; ++f) {
        if (f == 0u) {
            coopMatStore(ag00, qv_sCg[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(au00, qv_sCu[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        } else if (f == 1u) {
            coopMatStore(ag01, qv_sCg[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(au01, qv_sCu[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        } else if (f == 2u) {
            coopMatStore(ag10, qv_sCg[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(au10, qv_sCu[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        } else {
            coopMatStore(ag11, qv_sCg[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(au11, qv_sCu[warp], 0u, 16u, gl_CooperativeMatrixLayoutRowMajor);
        }
        // Only this warp reads or writes these two tiles, so a subgroup barrier is
        // the whole ordering requirement.
        subgroupBarrier();
        uint fr = (f >> 1u) * 16u;
        uint fc = (f & 1u) * 16u;
        for (uint i = lane; i < 256u; i += 32u) {
            uint r = base_row + fr + (i >> 4u);
            uint c = base_col + fc + (i & 15u);
            if (r < qv_pc.M && c < qv_pc.N) {
                qv_y[r * qv_pc.N + c] = qv_swiglu(qv_sCg[warp][i], qv_sCu[warp][i]);
            }
        }
        subgroupBarrier();
    }
}
)QVSWIGLSL";

}// namespace luisa::inference::dsl

#endif// QWEN_VK_COOPMAT_GEMM_KERNEL_H

#include "inference/common/compat.h"
