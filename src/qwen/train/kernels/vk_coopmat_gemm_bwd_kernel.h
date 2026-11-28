#pragma once
// GLSL template for P2 Vulkan cooperative-matrix forward/dgrad/wgrad. All
// variants use 64x64x32, four 32-lane subgroups and a 24 KiB shared allocation.
namespace luisa::qwen::train::kernels {

inline constexpr char vk_coopmat_gemm_bwd_glsl_template[] = R"QVGLSL(
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_bfloat16 : require
#extension GL_KHR_shader_subgroup_basic : require

#define QV_MODE @MODE@
#define QV_BM 64
#define QV_BN 64
#define QV_BK 32
#define QV_WARPS 4
#define QV_THREADS 128
#define QV_SA_STRIDE 40
#define QV_SB_STRIDE 40
#define QV_T_STRIDE 72

layout(local_size_x = QV_THREADS, local_size_y = 1, local_size_z = 1) in;
#if QV_MODE == 2
layout(set = 0, binding = 0) readonly buffer QvA { float qv_dy[]; };
layout(set = 0, binding = 1) readonly buffer QvB { float qv_x[]; };
#else
layout(set = 0, binding = 0) readonly buffer QvA { float qv_a[]; };
layout(set = 0, binding = 1) readonly buffer QvB { uint qv_w[]; };
#endif
layout(set = 0, binding = 2) buffer QvOut { float qv_out[]; };
layout(push_constant) uniform QvPush {
    uint M;
    uint N;
    uint K;
    uint stride;
    uint offset;
    uint m_begin;
    uint m_end;
    uint accumulate;
} qv_pc;

// The physical arrays are 2 x 64 x 40 BF16 each. Dgrad/wgrad use the same
// allocation with a 32 x 72 logical tile, so every realization stays at 24 KiB
// including the four 16x16 FP32 epilogue tiles.
shared bfloat16_t qv_sA[2][QV_BM * QV_SA_STRIDE];
shared bfloat16_t qv_sB[2][QV_BN * QV_SB_STRIDE];
shared float qv_sC[QV_WARPS][16 * 16];

#if QV_MODE != 2
bfloat16_t qv_bf16_lo(uint word) { return bfloat16_t(uintBitsToFloat(word << 16u)); }
bfloat16_t qv_bf16_hi(uint word) { return bfloat16_t(uintBitsToFloat(word & 0xFFFF0000u)); }
#endif

#if QV_MODE != 2
void qv_stage_a(uint buf, uint row0, uint k0, uint tid, uint red_end) {
    // Four activations per lane, matching the proven inference forward stage.
    for (uint p = tid; p < QV_BM * (QV_BK / 4); p += QV_THREADS) {
        uint r = p / (QV_BK / 4);
        uint k4 = p % (QV_BK / 4);
        uint row = row0 + r;
        uint red = k0 + k4 * 4u;
        float f0 = 0.0, f1 = 0.0, f2 = 0.0, f3 = 0.0;
        if (row < qv_pc.M) {
            uint source_stride = QV_MODE == 1 ? qv_pc.stride : qv_pc.K;
            uint source_offset = QV_MODE == 1 ? qv_pc.offset : 0u;
            uint base = row * source_stride + source_offset + red;
            if (red < red_end) { f0 = qv_a[base]; }
            if (red + 1u < red_end) { f1 = qv_a[base + 1u]; }
            if (red + 2u < red_end) { f2 = qv_a[base + 2u]; }
            if (red + 3u < red_end) { f3 = qv_a[base + 3u]; }
        }
        uint dst = r * QV_SA_STRIDE + k4 * 4u;
        qv_sA[buf][dst] = bfloat16_t(f0);
        qv_sA[buf][dst + 1u] = bfloat16_t(f1);
        qv_sA[buf][dst + 2u] = bfloat16_t(f2);
        qv_sA[buf][dst + 3u] = bfloat16_t(f3);
    }
}
#endif

void qv_stage_b(uint buf, uint col0, uint red0, uint tid, uint red_end) {
#if QV_MODE == 0
    // Forward: one packed word per lane, two adjacent K elements.
    for (uint p = tid; p < QV_BN * (QV_BK / 2); p += QV_THREADS) {
        uint n = p / (QV_BK / 2);
        uint kw = p % (QV_BK / 2);
        uint gn = col0 + n;
        uint gk = red0 + kw * 2u;
        uint word = 0u;
        if (gn < qv_pc.N && gk < qv_pc.K) {
            word = qv_w[(gn * qv_pc.K + gk) >> 1u];
            if (gk + 1u >= qv_pc.K) { word &= 0xFFFFu; }
        }
        qv_sB[buf][n * QV_SB_STRIDE + kw * 2u] = qv_bf16_lo(word);
        qv_sB[buf][n * QV_SB_STRIDE + kw * 2u + 1u] = qv_bf16_hi(word);
    }
#elif QV_MODE == 1
    // Dgrad: one packed word per lane; W is naturally row-major B[N,K].
    for (uint p = tid; p < QV_BK * (QV_BN / 2); p += QV_THREADS) {
        uint n = p / (QV_BN / 2);
        uint kw = p % (QV_BN / 2);
        uint gn = red0 + n;
        uint gk = col0 + kw * 2u;
        uint word = 0u;
        if (gn < red_end && gk < qv_pc.K) {
            word = qv_w[(gn * qv_pc.K + gk) >> 1u];
            if (gk + 1u >= qv_pc.K) { word &= 0xFFFFu; }
        }
        qv_sB[buf][n * QV_T_STRIDE + kw * 2u] = qv_bf16_lo(word);
        qv_sB[buf][n * QV_T_STRIDE + kw * 2u + 1u] = qv_bf16_hi(word);
    }
#else
    // Wgrad B: two adjacent output columns per lane, naturally row-major X.
    for (uint p = tid; p < QV_BK * (QV_BN / 2); p += QV_THREADS) {
        uint m = p / (QV_BN / 2);
        uint k2 = p % (QV_BN / 2);
        uint gm = red0 + m;
        uint gk = col0 + k2 * 2u;
        float v0 = 0.0, v1 = 0.0;
        if (gm < red_end) {
            if (gk < qv_pc.K) { v0 = qv_x[gm * qv_pc.K + gk]; }
            if (gk + 1u < qv_pc.K) { v1 = qv_x[gm * qv_pc.K + gk + 1u]; }
        }
        qv_sB[buf][m * QV_T_STRIDE + k2 * 2u] = bfloat16_t(v0);
        qv_sB[buf][m * QV_T_STRIDE + k2 * 2u + 1u] = bfloat16_t(v1);
    }
#endif
}

#if QV_MODE == 2
void qv_stage_wgrad_a(uint buf, uint row0, uint red0, uint tid, uint red_end) {
    // dY[M,N] staged [M,N], two adjacent output columns per lane.
    for (uint p = tid; p < QV_BK * (QV_BM / 2); p += QV_THREADS) {
        uint m = p / (QV_BM / 2);
        uint n2 = p % (QV_BM / 2);
        uint gm = red0 + m;
        uint gn = row0 + n2 * 2u;
        float v0 = 0.0, v1 = 0.0;
        if (gm < red_end) {
            uint base = gm * qv_pc.stride + qv_pc.offset + gn;
            if (gn < qv_pc.N) { v0 = qv_dy[base]; }
            if (gn + 1u < qv_pc.N) { v1 = qv_dy[base + 1u]; }
        }
        qv_sA[buf][m * QV_T_STRIDE + n2 * 2u] = bfloat16_t(v0);
        qv_sA[buf][m * QV_T_STRIDE + n2 * 2u + 1u] = bfloat16_t(v1);
    }
}
#endif

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint wm = warp >> 1u;
    uint wn = warp & 1u;
    uint row0 = gl_WorkGroupID.y * QV_BM;
    uint col0 = gl_WorkGroupID.x * QV_BN;
    uint slice = gl_WorkGroupID.z;
#if QV_MODE == 2
    uint out_m = qv_pc.N;
    uint out_n = qv_pc.K;
    uint red0 = gl_NumWorkGroups.z > 1u ? slice * qv_pc.m_end : qv_pc.m_begin;
    uint red_end = gl_NumWorkGroups.z > 1u ? min(qv_pc.M, red0 + qv_pc.m_end) : qv_pc.m_end;
#elif QV_MODE == 1
    uint out_m = qv_pc.M;
    uint out_n = qv_pc.K;
    uint red0 = gl_NumWorkGroups.z > 1u ? slice * qv_pc.m_end : qv_pc.m_begin;
    uint red_end = gl_NumWorkGroups.z > 1u ? min(qv_pc.N, red0 + qv_pc.m_end) : qv_pc.m_end;
#else
    uint out_m = qv_pc.M;
    uint out_n = qv_pc.N;
    uint red0 = 0u;
    uint red_end = qv_pc.K;
#endif
    uint reduction = red_end - red0;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc00;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc01;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc10;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc11;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> zero;
    zero = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    acc00 = zero;
    acc01 = zero;
    acc10 = zero;
    acc11 = zero;

    uint kt = (reduction + QV_BK - 1u) / QV_BK;
#if QV_MODE == 2
    qv_stage_wgrad_a(0u, row0, red0, tid, red_end);
#else
    qv_stage_a(0u, row0, red0, tid, red_end);
#endif
    qv_stage_b(0u, col0, red0, tid, red_end);
    barrier();
    for (uint kb = 0u; kb < kt; ++kb) {
        uint cur = kb & 1u;
        uint nxt = cur ^ 1u;
        if (kb + 1u < kt) {
            uint next_red = red0 + (kb + 1u) * QV_BK;
#if QV_MODE == 2
            qv_stage_wgrad_a(nxt, row0, next_red, tid, red_end);
#else
            qv_stage_a(nxt, row0, next_red, tid, red_end);
#endif
            qv_stage_b(nxt, col0, next_red, tid, red_end);
        }
        for (uint kk = 0u; kk < QV_BK; kk += 16u) {
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am0;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> am1;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bm0;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bm1;
#if QV_MODE == 2
            coopMatLoad(am0, qv_sA[cur], wm * 32u + kk * QV_T_STRIDE,
                        QV_T_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(am1, qv_sA[cur], wm * 32u + 16u + kk * QV_T_STRIDE,
                        QV_T_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(bm0, qv_sB[cur], kk * QV_T_STRIDE + wn * 32u,
                        QV_T_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(bm1, qv_sB[cur], kk * QV_T_STRIDE + wn * 32u + 16u,
                        QV_T_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
#elif QV_MODE == 1
            coopMatLoad(am0, qv_sA[cur], (wm * 32u) * QV_SA_STRIDE + kk,
                        QV_SA_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(am1, qv_sA[cur], (wm * 32u + 16u) * QV_SA_STRIDE + kk,
                        QV_SA_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(bm0, qv_sB[cur], kk * QV_T_STRIDE + wn * 32u,
                        QV_T_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(bm1, qv_sB[cur], kk * QV_T_STRIDE + wn * 32u + 16u,
                        QV_T_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
#else
            coopMatLoad(am0, qv_sA[cur], (wm * 32u) * QV_SA_STRIDE + kk,
                        QV_SA_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(am1, qv_sA[cur], (wm * 32u + 16u) * QV_SA_STRIDE + kk,
                        QV_SA_STRIDE, gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(bm0, qv_sB[cur], (wn * 32u) * QV_SB_STRIDE + kk,
                        QV_SB_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(bm1, qv_sB[cur], (wn * 32u + 16u) * QV_SB_STRIDE + kk,
                        QV_SB_STRIDE, gl_CooperativeMatrixLayoutColumnMajor);
#endif
            acc00 = coopMatMulAdd(am0, bm0, acc00);
            acc01 = coopMatMulAdd(am0, bm1, acc01);
            acc10 = coopMatMulAdd(am1, bm0, acc10);
            acc11 = coopMatMulAdd(am1, bm1, acc11);
        }
        barrier();
    }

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
            if (r < out_m && c < out_n) {
                uint out_stride = QV_MODE == 0 ? qv_pc.stride : qv_pc.K;
                uint out_offset = QV_MODE == 0 ? qv_pc.offset : 0u;
                uint index = slice * out_m * out_n + r * out_stride + out_offset + c;
                float v = qv_sC[warp][i];
                if (QV_MODE != 0 && qv_pc.accumulate != 0u) { v += qv_out[index]; }
                qv_out[index] = v;
            }
        }
        barrier();
    }
}
)QVGLSL";

}// namespace luisa::qwen::train::kernels
