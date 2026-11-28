#pragma once
// Vulkan GLSL cooperative-matrix FlashAttention-2 training source. All tiles
// are 16x16x16 BF16 with FP32 accumulation. Static shared storage is 47,360 B
// for every pass, below the 48 KiB contract; there are no atomic operations.

namespace luisa::qwen::train::kernels {

inline constexpr char vk_coopmat_attn_bwd_glsl_template[] = R"QVGLSL(
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_bfloat16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_arithmetic : require

#define QV_MODE @MODE@
#define QV_HD 256
#define QV_T 16
#define QV_HS 264
#define QV_SS 24
#define QV_THREADS (QV_MODE == 1 ? 128 : 64)
#define QV_FLOOR (-3.0e38)
#define QV_LOG2E 1.4426950408889634
#define QV_LN2 0.6931471805599453

layout(local_size_x = QV_THREADS, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer QV_Q { float qv_q[]; };
layout(set = 0, binding = 1) readonly buffer QV_K { float qv_k[]; };
layout(set = 0, binding = 2) readonly buffer QV_V { float qv_v[]; };
#if QV_MODE == 0
layout(set = 0, binding = 3) readonly buffer QV_G { float qv_gate[]; };
layout(set = 0, binding = 4) readonly buffer QV_DOC { int qv_doc[]; };
layout(set = 0, binding = 5) buffer QV_OUT { float qv_out[]; };
layout(set = 0, binding = 6) buffer QV_RAW { float qv_raw[]; };
layout(set = 0, binding = 7) buffer QV_LSE { float qv_lse[]; };
#else
layout(set = 0, binding = 3) readonly buffer QV_D { float qv_do[]; };
layout(set = 0, binding = 4) readonly buffer QV_LSE { float qv_lse[]; };
layout(set = 0, binding = 5) readonly buffer QV_DOC { int qv_doc[]; };
layout(set = 0, binding = 6) readonly buffer QV_RD { float qv_rd[]; };
#if QV_MODE == 1
layout(set = 0, binding = 7) buffer QV_DK { float qv_dk[]; };
layout(set = 0, binding = 8) buffer QV_DV { float qv_dv[]; };
#else
layout(set = 0, binding = 7) buffer QV_DQ { float qv_dq[]; };
#endif
#endif
layout(push_constant) uniform QV_PUSH {
    uint qv_tokens;
    uint qv_q_heads;
    uint qv_kv_heads;
    float qv_scale;
    uint qv_use_docs;
} qv_pc;

// 4*8448 + 2*3072 + 2*1536 + 4096 + 256 = 47,360 bytes.
shared bfloat16_t qv_sK[QV_T * QV_HS];
shared bfloat16_t qv_sV[QV_T * QV_HS];
shared bfloat16_t qv_sQ[QV_T * QV_HS];
shared bfloat16_t qv_sD[QV_T * QV_HS];
shared float qv_sS[2 * QV_T * QV_SS];
shared float qv_sDP[2 * QV_T * QV_SS];
shared bfloat16_t qv_sP[2 * QV_T * QV_SS];
shared bfloat16_t qv_sDS[2 * QV_T * QV_SS];
shared float qv_sOut[4 * QV_T * QV_T];
shared int qv_sQDoc[QV_T];
shared int qv_sKDoc[QV_T];

#define QV_STAGE(DST, SRC, ROW0, HEAD, HEADS) \
    for (uint qv_c = tid; qv_c < QV_T * (QV_HD / 4u); qv_c += QV_THREADS) { \
        uint qv_r = qv_c / (QV_HD / 4u); \
        uint qv_d = (qv_c % (QV_HD / 4u)) * 4u; \
        vec4 qv_x = vec4(0.0); \
        if ((ROW0) + qv_r < qv_pc.qv_tokens) { \
            uint qv_p = ((ROW0 + qv_r) * (HEADS) + (HEAD)) * QV_HD + qv_d; \
            qv_x = vec4(SRC[qv_p], SRC[qv_p + 1u], SRC[qv_p + 2u], SRC[qv_p + 3u]); \
        } \
        uint qv_o = qv_r * QV_HS + qv_d; \
        DST[qv_o] = bfloat16_t(qv_x.x); DST[qv_o + 1u] = bfloat16_t(qv_x.y); \
        DST[qv_o + 2u] = bfloat16_t(qv_x.z); DST[qv_o + 3u] = bfloat16_t(qv_x.w); \
    }

bool qv_tile_doc(uint lane, uint q0, uint k0, uint key_end) {
    bool match = false;
    if (qv_pc.qv_use_docs != 0u && lane < QV_T && k0 + lane < key_end) {
        int doc = qv_sKDoc[lane];
        for (uint r = 0u; r < QV_T; ++r) {
            if (q0 + r < qv_pc.qv_tokens && qv_sQDoc[r] == doc) { match = true; }
        }
    }
    return qv_pc.qv_use_docs == 0u || subgroupAny(match);
}

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> qv_zero =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

#if QV_MODE == 0 || QV_MODE == 2
    uint row0 = gl_WorkGroupID.x * QV_T;
    uint h = gl_WorkGroupID.y;
    uint kvh = h / (qv_pc.qv_q_heads / qv_pc.qv_kv_heads);
    uint half_id = warp;
    uint row_last = min(row0 + QV_T - 1u, qv_pc.qv_tokens - 1u);
    uint key_end = row_last + 1u;
    QV_STAGE(qv_sQ, qv_q, row0, h, qv_pc.qv_q_heads)
#if QV_MODE == 2
    QV_STAGE(qv_sD, qv_do, row0, h, qv_pc.qv_q_heads)
#endif
    if (tid < QV_T) { qv_sQDoc[tid] = row0 + tid < qv_pc.qv_tokens ? qv_doc[row0 + tid] : 0; }
    barrier();

    coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7;
#define QV_LOAD_Q(S, QF) coopMatLoad(QF, qv_sQ, half_id * 128u + (S) * 16u, QV_HS, gl_CooperativeMatrixLayoutRowMajor);
    QV_LOAD_Q(0u, qf0) QV_LOAD_Q(1u, qf1) QV_LOAD_Q(2u, qf2) QV_LOAD_Q(3u, qf3)
    QV_LOAD_Q(4u, qf4) QV_LOAD_Q(5u, qf5) QV_LOAD_Q(6u, qf6) QV_LOAD_Q(7u, qf7)
#undef QV_LOAD_Q
#if QV_MODE == 2
    coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> df0, df1, df2, df3, df4, df5, df6, df7;
#define QV_LOAD_D(S, DF) coopMatLoad(DF, qv_sD, half_id * 128u + (S) * 16u, QV_HS, gl_CooperativeMatrixLayoutRowMajor);
    QV_LOAD_D(0u, df0) QV_LOAD_D(1u, df1) QV_LOAD_D(2u, df2) QV_LOAD_D(3u, df3)
    QV_LOAD_D(4u, df4) QV_LOAD_D(5u, df5) QV_LOAD_D(6u, df6) QV_LOAD_D(7u, df7)
#undef QV_LOAD_D
#endif

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac0 = qv_zero, ac1 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac2 = qv_zero, ac3 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac4 = qv_zero, ac5 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac6 = qv_zero, ac7 = qv_zero;
#if QV_MODE == 0
    float run_m = QV_FLOOR;
    float run_l = 0.0;
#endif

    for (uint k0 = 0u; k0 < key_end; k0 += QV_T) {
        QV_STAGE(qv_sK, qv_k, k0, kvh, qv_pc.qv_kv_heads)
        QV_STAGE(qv_sV, qv_v, k0, kvh, qv_pc.qv_kv_heads)
        if (tid < QV_T) { qv_sKDoc[tid] = k0 + tid < qv_pc.qv_tokens ? qv_doc[k0 + tid] : 0; }
        barrier();
        if (!qv_tile_doc(lane, row0, k0, key_end)) { barrier(); continue; }

        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sc = qv_zero;
#if QV_MODE == 2
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dp = qv_zero;
#endif
        coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> kb;
#define QV_SCORE_STEP(S, QF) \
        coopMatLoad(kb, qv_sK, (S) * 16u + half_id * 128u, QV_HS, gl_CooperativeMatrixLayoutColumnMajor); \
        sc = coopMatMulAdd(QF, kb, sc);
        QV_SCORE_STEP(0u, qf0) QV_SCORE_STEP(1u, qf1) QV_SCORE_STEP(2u, qf2) QV_SCORE_STEP(3u, qf3)
        QV_SCORE_STEP(4u, qf4) QV_SCORE_STEP(5u, qf5) QV_SCORE_STEP(6u, qf6) QV_SCORE_STEP(7u, qf7)
#undef QV_SCORE_STEP
#if QV_MODE == 2
        coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> vb;
#define QV_DP_STEP(S, DF) \
        coopMatLoad(vb, qv_sV, (S) * 16u + half_id * 128u, QV_HS, gl_CooperativeMatrixLayoutColumnMajor); \
        dp = coopMatMulAdd(DF, vb, dp);
        QV_DP_STEP(0u, df0) QV_DP_STEP(1u, df1) QV_DP_STEP(2u, df2) QV_DP_STEP(3u, df3)
        QV_DP_STEP(4u, df4) QV_DP_STEP(5u, df5) QV_DP_STEP(6u, df6) QV_DP_STEP(7u, df7)
#undef QV_DP_STEP
#endif
        coopMatStore(sc, qv_sS, half_id * QV_T * QV_SS, QV_SS, gl_CooperativeMatrixLayoutRowMajor);
#if QV_MODE == 2
        coopMatStore(dp, qv_sDP, half_id * QV_T * QV_SS, QV_SS, gl_CooperativeMatrixLayoutRowMajor);
#endif
        barrier();

        float sv[QV_T];
#if QV_MODE == 2
        float dv[QV_T];
#endif
        float tile_max = QV_FLOOR;
        uint row = lane;
        uint qi = row0 + row;
        if (lane < QV_T) {
            for (uint j = 0u; j < QV_T; ++j) {
                uint off = row * QV_SS + j;
                float s = (qv_sS[off] + qv_sS[QV_T * QV_SS + off]) * qv_pc.qv_scale;
                bool visible = qi < qv_pc.qv_tokens && k0 + j <= qi && k0 + j < key_end;
                if (qv_pc.qv_use_docs != 0u && visible) { visible = qv_doc[qi] == qv_doc[k0 + j]; }
                if (!visible) { s = QV_FLOOR; }
                sv[j] = s;
                tile_max = max(tile_max, s);
#if QV_MODE == 2
                dv[j] = qv_sDP[off] + qv_sDP[QV_T * QV_SS + off];
#endif
            }
        }
#if QV_MODE == 0
        float m_new = max(run_m, subgroupMax(tile_max));
        float correction = exp2((run_m - m_new) * QV_LOG2E);
        run_m = m_new;
        float lsum = 0.0;
        if (lane < QV_T) {
            for (uint j = 0u; j < QV_T; ++j) {
                float p = exp2((sv[j] - m_new) * QV_LOG2E);
                lsum += p;
                qv_sP[warp * QV_T * QV_SS + row * QV_SS + j] = bfloat16_t(p);
            }
        }
        run_l = run_l * correction + lsum;
        ac0 = ac0 * correction; ac1 = ac1 * correction; ac2 = ac2 * correction; ac3 = ac3 * correction;
        ac4 = ac4 * correction; ac5 = ac5 * correction; ac6 = ac6 * correction; ac7 = ac7 * correction;
#else
        if (lane < QV_T && qi < qv_pc.qv_tokens) {
            float ls = qv_lse[qi * qv_pc.qv_q_heads + h];
            float rd = qv_rd[qi * qv_pc.qv_q_heads + h];
            for (uint j = 0u; j < QV_T; ++j) {
                float p = sv[j] == QV_FLOOR ? 0.0 : exp2((sv[j] - ls) * QV_LOG2E);
                float ds = qv_pc.qv_scale * p * (dv[j] - rd);
                qv_sDS[warp * QV_T * QV_SS + row * QV_SS + j] = bfloat16_t(ds);
            }
        }
#endif
        subgroupBarrier();
        coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pa;
#if QV_MODE == 0
        coopMatLoad(pa, qv_sP, warp * QV_T * QV_SS, QV_SS, gl_CooperativeMatrixLayoutRowMajor);
#else
        coopMatLoad(pa, qv_sDS, warp * QV_T * QV_SS, QV_SS, gl_CooperativeMatrixLayoutRowMajor);
#endif
        coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> ob;
#if QV_MODE == 0
#define QV_OUT_STEP(I, AC) \
        coopMatLoad(ob, qv_sV, half_id * 128u + (I) * 16u, QV_HS, gl_CooperativeMatrixLayoutRowMajor); \
        AC = coopMatMulAdd(pa, ob, AC);
#else
#define QV_OUT_STEP(I, AC) \
        coopMatLoad(ob, qv_sK, half_id * 128u + (I) * 16u, QV_HS, gl_CooperativeMatrixLayoutRowMajor); \
        AC = coopMatMulAdd(pa, ob, AC);
#endif
        QV_OUT_STEP(0u, ac0) QV_OUT_STEP(1u, ac1) QV_OUT_STEP(2u, ac2) QV_OUT_STEP(3u, ac3)
        QV_OUT_STEP(4u, ac4) QV_OUT_STEP(5u, ac5) QV_OUT_STEP(6u, ac6) QV_OUT_STEP(7u, ac7)
#undef QV_OUT_STEP
        barrier();
    }

#if QV_MODE == 0
    if (half_id == 0u && lane < QV_T && row0 + lane < qv_pc.qv_tokens) {
        qv_lse[(row0 + lane) * qv_pc.qv_q_heads + h] = run_m + log(max(run_l, 1.0e-30)) ;
    }
    float inv_l = 1.0 / max(run_l, 1.0e-30);
#endif
#define QV_STORE(AC, I) \
    coopMatStore(AC, qv_sOut, warp * QV_T * QV_T, QV_T, gl_CooperativeMatrixLayoutRowMajor); \
    subgroupBarrier(); \
    if (lane < QV_T && row0 + lane < qv_pc.qv_tokens) { \
        uint qv_base = ((row0 + lane) * qv_pc.qv_q_heads + h) * QV_HD + half_id * 128u + (I) * 16u; \
        for (uint j = 0u; j < QV_T; ++j) { \
            float x = qv_sOut[warp * QV_T * QV_T + lane * QV_T + j]; \
            QV_STORE_VALUE \
        } \
    } \
    subgroupBarrier();
#if QV_MODE == 0
#define QV_STORE_VALUE \
    float raw = x * inv_l; qv_raw[qv_base + j] = raw; \
    qv_out[qv_base + j] = raw / (1.0 + exp2(-qv_gate[qv_base + j] * QV_LOG2E));
#else
#define QV_STORE_VALUE qv_dq[qv_base + j] = x;
#endif
    QV_STORE(ac0, 0u) QV_STORE(ac1, 1u) QV_STORE(ac2, 2u) QV_STORE(ac3, 3u)
    QV_STORE(ac4, 4u) QV_STORE(ac5, 5u) QV_STORE(ac6, 6u) QV_STORE(ac7, 7u)
#undef QV_STORE
#undef QV_STORE_VALUE

#else
    // dK/dV: four subgroups split the 256 output channels into 64-channel quarters.
    uint kv0 = gl_WorkGroupID.x * QV_T;
    uint kvh = gl_WorkGroupID.y;
    uint ratio = qv_pc.qv_q_heads / qv_pc.qv_kv_heads;
    QV_STAGE(qv_sK, qv_k, kv0, kvh, qv_pc.qv_kv_heads)
    QV_STAGE(qv_sV, qv_v, kv0, kvh, qv_pc.qv_kv_heads)
    if (tid < QV_T) { qv_sKDoc[tid] = kv0 + tid < qv_pc.qv_tokens ? qv_doc[kv0 + tid] : 0; }
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dk0 = qv_zero, dk1 = qv_zero, dk2 = qv_zero, dk3 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> dv0 = qv_zero, dv1 = qv_zero, dv2 = qv_zero, dv3 = qv_zero;
    barrier();

    for (uint h = kvh * ratio; h < (kvh + 1u) * ratio; ++h) {
        for (uint q0 = kv0; q0 < qv_pc.qv_tokens; q0 += QV_T) {
            QV_STAGE(qv_sQ, qv_q, q0, h, qv_pc.qv_q_heads)
            QV_STAGE(qv_sD, qv_do, q0, h, qv_pc.qv_q_heads)
            if (tid < QV_T) { qv_sQDoc[tid] = q0 + tid < qv_pc.qv_tokens ? qv_doc[q0 + tid] : 0; }
            barrier();
            if (qv_tile_doc(lane, q0, kv0, qv_pc.qv_tokens)) {
                uint score_half = warp < 2u ? warp : warp - 2u;
                coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sc = qv_zero;
                coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a;
                coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b;
#define QV_DK_SCORE_STEP(S, AS, BS) \
                coopMatLoad(a, AS, score_half * 128u + (S) * 16u, QV_HS, gl_CooperativeMatrixLayoutRowMajor); \
                coopMatLoad(b, BS, score_half * 128u + (S) * 16u, QV_HS, gl_CooperativeMatrixLayoutColumnMajor); \
                sc = coopMatMulAdd(a, b, sc);
                if (warp < 2u) {
                    QV_DK_SCORE_STEP(0u, qv_sQ, qv_sK) QV_DK_SCORE_STEP(1u, qv_sQ, qv_sK)
                    QV_DK_SCORE_STEP(2u, qv_sQ, qv_sK) QV_DK_SCORE_STEP(3u, qv_sQ, qv_sK)
                    QV_DK_SCORE_STEP(4u, qv_sQ, qv_sK) QV_DK_SCORE_STEP(5u, qv_sQ, qv_sK)
                    QV_DK_SCORE_STEP(6u, qv_sQ, qv_sK) QV_DK_SCORE_STEP(7u, qv_sQ, qv_sK)
                    coopMatStore(sc, qv_sS, score_half * QV_T * QV_SS, QV_SS, gl_CooperativeMatrixLayoutRowMajor);
                } else {
                    QV_DK_SCORE_STEP(0u, qv_sD, qv_sV) QV_DK_SCORE_STEP(1u, qv_sD, qv_sV)
                    QV_DK_SCORE_STEP(2u, qv_sD, qv_sV) QV_DK_SCORE_STEP(3u, qv_sD, qv_sV)
                    QV_DK_SCORE_STEP(4u, qv_sD, qv_sV) QV_DK_SCORE_STEP(5u, qv_sD, qv_sV)
                    QV_DK_SCORE_STEP(6u, qv_sD, qv_sV) QV_DK_SCORE_STEP(7u, qv_sD, qv_sV)
                    coopMatStore(sc, qv_sDP, score_half * QV_T * QV_SS, QV_SS, gl_CooperativeMatrixLayoutRowMajor);
                }
#undef QV_DK_SCORE_STEP
                barrier();
                if (warp == 0u && lane < QV_T) {
                    uint qi = q0 + lane;
                    for (uint j = 0u; j < QV_T; ++j) {
                        uint off = lane * QV_SS + j;
                        float s = (qv_sS[off] + qv_sS[QV_T * QV_SS + off]) * qv_pc.qv_scale;
                        float dp = qv_sDP[off] + qv_sDP[QV_T * QV_SS + off];
                        uint kj = kv0 + j;
                        bool visible = qi < qv_pc.qv_tokens && kj < qv_pc.qv_tokens && kj <= qi;
                        if (qv_pc.qv_use_docs != 0u && visible) { visible = qv_doc[qi] == qv_doc[kj]; }
                        float p = 0.0, ds = 0.0;
                        if (visible) {
                            uint r = qi * qv_pc.qv_q_heads + h;
                            p = exp2((s - qv_lse[r]) * QV_LOG2E);
                            ds = qv_pc.qv_scale * p * (dp - qv_rd[r]);
                        }
                        qv_sP[off] = bfloat16_t(p);
                        qv_sDS[off] = bfloat16_t(ds);
                    }
                }
                barrier();
                coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pa, da;
                coopMatLoad(pa, qv_sP, 0u, QV_SS, gl_CooperativeMatrixLayoutColumnMajor);
                coopMatLoad(da, qv_sDS, 0u, QV_SS, gl_CooperativeMatrixLayoutColumnMajor);
                coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> qb, db;
#define QV_DK_OUT(I, DK, DV) \
                coopMatLoad(qb, qv_sQ, warp * 64u + (I) * 16u, QV_HS, gl_CooperativeMatrixLayoutRowMajor); \
                coopMatLoad(db, qv_sD, warp * 64u + (I) * 16u, QV_HS, gl_CooperativeMatrixLayoutRowMajor); \
                DK = coopMatMulAdd(da, qb, DK); DV = coopMatMulAdd(pa, db, DV);
                QV_DK_OUT(0u, dk0, dv0) QV_DK_OUT(1u, dk1, dv1)
                QV_DK_OUT(2u, dk2, dv2) QV_DK_OUT(3u, dk3, dv3)
#undef QV_DK_OUT
            }
            barrier();
        }
    }

#define QV_STORE_DK(AC, I, IS_K) \
    coopMatStore(AC, qv_sOut, warp * QV_T * QV_T, QV_T, gl_CooperativeMatrixLayoutRowMajor); \
    subgroupBarrier(); \
    if (lane < QV_T && kv0 + lane < qv_pc.qv_tokens) { \
        uint qv_base = ((kv0 + lane) * qv_pc.qv_kv_heads + kvh) * QV_HD + warp * 64u + (I) * 16u; \
        for (uint j = 0u; j < QV_T; ++j) { \
            float x = qv_sOut[warp * QV_T * QV_T + lane * QV_T + j]; \
            if (IS_K) { qv_dk[qv_base + j] = x; } else { qv_dv[qv_base + j] = x; } \
        } \
    } \
    subgroupBarrier();
    QV_STORE_DK(dk0, 0u, true) QV_STORE_DK(dv0, 0u, false)
    QV_STORE_DK(dk1, 1u, true) QV_STORE_DK(dv1, 1u, false)
    QV_STORE_DK(dk2, 2u, true) QV_STORE_DK(dv2, 2u, false)
    QV_STORE_DK(dk3, 3u, true) QV_STORE_DK(dv3, 3u, false)
#undef QV_STORE_DK
#endif
}
)QVGLSL";

}// namespace luisa::qwen::train::kernels
