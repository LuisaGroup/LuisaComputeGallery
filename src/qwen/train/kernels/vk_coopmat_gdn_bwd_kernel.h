#pragma once
// Vulkan GLSL chunk-16 WY/UT GDN training source. GL_KHR_cooperative_matrix
// performs hi/lo BF16 three-product K*K^T and Q*K^T; all state and solves are FP32.
namespace luisa::qwen::train::kernels {

inline constexpr char vk_coopmat_gdn_bwd_glsl_template[] = R"QGT_GLSL(
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_bfloat16 : require
#extension GL_KHR_shader_subgroup_basic : require

#define QG_MODE @MODE@
#define QG_C 16u
#define QG_D 128u
#define QG_V 32u
#define QG_BLOCK 256u
#define QG_DP 136u
layout(local_size_x = QG_BLOCK, local_size_y = 1, local_size_z = 1) in;

#if QG_MODE == 0
layout(set = 0, binding = 0) readonly buffer QgQ { float qg_q[]; };
layout(set = 0, binding = 1) readonly buffer QgK { float qg_k[]; };
layout(set = 0, binding = 2) readonly buffer QgBeta { float qg_beta[]; };
layout(set = 0, binding = 3) readonly buffer QgG { float qg_g[]; };
layout(set = 0, binding = 4) readonly buffer QgDoc { int qg_doc[]; };
layout(set = 0, binding = 5) buffer QgTokenMeta { float qg_token_meta[]; };
layout(set = 0, binding = 6) buffer QgChunkMeta { float qg_chunk_meta[]; };
layout(set = 0, binding = 7) buffer QgT { float qg_t[]; };
layout(set = 0, binding = 8) buffer QgP { float qg_p[]; };
layout(set = 0, binding = 9) buffer QgM { float qg_m[]; };
layout(push_constant) uniform QgPush { uint tokens, v_heads, qk_heads, use_doc_ids; } qg_pc;
shared bfloat16_t qg_qh[QG_C * QG_DP], qg_ql[QG_C * QG_DP];
shared bfloat16_t qg_kh[QG_C * QG_DP], qg_kl[QG_C * QG_DP];
shared float qg_gram[2u * QG_C * QG_C];
shared float qg_T[QG_C * QG_C], qg_P[QG_C * QG_C], qg_M[QG_C * QG_C];
shared float qg_alpha[QG_C], qg_scale[QG_C], qg_prefix[QG_C];
shared float qg_seg[QG_C], qg_reset[QG_C], qg_beta_s[QG_C];

void qg_split(uint idx, float x, bool is_q) {
    bfloat16_t hi = bfloat16_t(x);
    bfloat16_t lo = bfloat16_t(x - float(hi));
    if (is_q) { qg_qh[idx] = hi; qg_ql[idx] = lo; }
    else { qg_kh[idx] = hi; qg_kl[idx] = lo; }
}
#elif QG_MODE == 1
layout(set = 0, binding = 0) readonly buffer QgQ { float qg_q[]; };
layout(set = 0, binding = 1) readonly buffer QgK { float qg_k[]; };
layout(set = 0, binding = 2) readonly buffer QgV { float qg_v[]; };
layout(set = 0, binding = 3) readonly buffer QgBeta { float qg_beta[]; };
layout(set = 0, binding = 4) readonly buffer QgInitial { float qg_initial[]; };
layout(set = 0, binding = 5) readonly buffer QgT { float qg_t[]; };
layout(set = 0, binding = 6) readonly buffer QgP { float qg_p[]; };
layout(set = 0, binding = 7) readonly buffer QgTokenMeta { float qg_token_meta[]; };
layout(set = 0, binding = 8) readonly buffer QgChunkMeta { float qg_chunk_meta[]; };
layout(set = 0, binding = 9) buffer QgStates { float qg_states[]; };
layout(set = 0, binding = 10) buffer QgOut { float qg_out[]; };
layout(set = 0, binding = 11) buffer QgFinal { float qg_final[]; };
layout(push_constant) uniform QgPush { uint tokens, v_heads, qk_heads; } qg_pc;
shared float qg_state[QG_D * QG_V];
shared float qg_sq[QG_C * QG_D], qg_sk[QG_C * QG_D];
shared float qg_u[QG_C * QG_V], qg_rhs[QG_C * QG_V];
shared float qg_s0k[QG_C * QG_V], qg_s0q[QG_C * QG_V];
#elif QG_MODE == 2
layout(set = 0, binding = 0) readonly buffer QgQ { float qg_q[]; };
layout(set = 0, binding = 1) readonly buffer QgK { float qg_k[]; };
layout(set = 0, binding = 2) readonly buffer QgV { float qg_v[]; };
layout(set = 0, binding = 3) readonly buffer QgBeta { float qg_beta[]; };
layout(set = 0, binding = 4) readonly buffer QgDout { float qg_dout[]; };
layout(set = 0, binding = 5) readonly buffer QgStates { float qg_states[]; };
layout(set = 0, binding = 6) readonly buffer QgT { float qg_t[]; };
layout(set = 0, binding = 7) readonly buffer QgP { float qg_p[]; };
layout(set = 0, binding = 8) readonly buffer QgTokenMeta { float qg_token_meta[]; };
layout(set = 0, binding = 9) readonly buffer QgChunkMeta { float qg_chunk_meta[]; };
layout(set = 0, binding = 10) buffer QgDsChunks { float qg_ds_chunks[]; };
layout(set = 0, binding = 11) buffer QgU { float qg_u_out[]; };
layout(set = 0, binding = 12) buffer QgDrhs { float qg_drhs_out[]; };
layout(set = 0, binding = 13) buffer QgProj { float qg_proj[]; };
layout(set = 0, binding = 14) buffer QgDv { float qg_dv[]; };
layout(set = 0, binding = 15) buffer QgDi { float qg_di[]; };
layout(push_constant) uniform QgPush { uint tokens, v_heads, qk_heads; } qg_pc;
shared float qg_ds[QG_D * QG_V];
shared float qg_sq[QG_C * QG_D], qg_sk[QG_C * QG_D];
shared float qg_u[QG_C * QG_V], qg_rhs[QG_C * QG_V], qg_drhs[QG_C * QG_V];
shared float qg_s0k[QG_C * QG_V], qg_s0q[QG_C * QG_V], qg_ds1k[QG_C * QG_V];
#else
layout(set = 0, binding = 0) readonly buffer QgQ { float qg_q[]; };
layout(set = 0, binding = 1) readonly buffer QgK { float qg_k[]; };
layout(set = 0, binding = 2) readonly buffer QgV { float qg_v[]; };
layout(set = 0, binding = 3) readonly buffer QgBeta { float qg_beta[]; };
layout(set = 0, binding = 4) readonly buffer QgDout { float qg_dout[]; };
layout(set = 0, binding = 5) readonly buffer QgStates { float qg_states[]; };
layout(set = 0, binding = 6) readonly buffer QgDsChunks { float qg_ds_chunks[]; };
layout(set = 0, binding = 7) readonly buffer QgP { float qg_p[]; };
layout(set = 0, binding = 8) readonly buffer QgM { float qg_m[]; };
layout(set = 0, binding = 9) readonly buffer QgTokenMeta { float qg_token_meta[]; };
layout(set = 0, binding = 10) readonly buffer QgChunkMeta { float qg_chunk_meta[]; };
layout(set = 0, binding = 11) readonly buffer QgU { float qg_u_in[]; };
layout(set = 0, binding = 12) readonly buffer QgDrhs { float qg_drhs_in[]; };
layout(set = 0, binding = 13) readonly buffer QgProj { float qg_proj[]; };
layout(set = 0, binding = 14) buffer QgDq { float qg_dq[]; };
layout(set = 0, binding = 15) buffer QgDk { float qg_dk[]; };
layout(set = 0, binding = 16) buffer QgDbeta { float qg_dbeta[]; };
layout(set = 0, binding = 17) buffer QgDg { float qg_dg[]; };
layout(push_constant) uniform QgPush { uint tokens, v_heads, qk_heads; } qg_pc;
// Overlay dOut/u/d_rhs + one 128x32 state tile with Q/K in the epilogue.
shared float qg_work[5u * QG_C * QG_D];
shared float qg_dP[QG_C * QG_C], qg_dM[QG_C * QG_C];
shared float qg_dprefix[QG_C], qg_cs[QG_C], qg_reduction[QG_BLOCK];
#endif

void main() {
    uint tid = gl_LocalInvocationIndex;
#if QG_MODE == 0
    uint lane = tid & 31u, warp = tid >> 5u;
    uint h = gl_WorkGroupID.x % qg_pc.v_heads, c = gl_WorkGroupID.x / qg_pc.v_heads;
    uint t0 = c * QG_C, valid = min(QG_C, qg_pc.tokens - t0);
    uint qkh = h % qg_pc.qk_heads, gate_n = qg_pc.tokens * qg_pc.v_heads;
    uint chunk = c * qg_pc.v_heads + h;
    for (uint idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
        uint i = idx / QG_D, d = idx % QG_D;
        float qx = 0.0, kx = 0.0;
        if (i < valid) {
            uint row = ((t0 + i) * qg_pc.qk_heads + qkh) * QG_D + d;
            qx = qg_q[row]; kx = qg_k[row];
        }
        qg_split(i * QG_DP + d, qx, true);
        qg_split(i * QG_DP + d, kx, false);
    }
    if (tid == 0u) {
        uint seg = 0u, reset0 = 0u;
        float prefix = 0.0;
        for (uint i = 0u; i < QG_C; ++i) {
            uint t = t0 + i;
            uint reset = 0u;
            if (i < valid && qg_pc.use_doc_ids != 0u && t > 0u) { reset = qg_doc[t] != qg_doc[t - 1u] ? 1u : 0u; }
            if (i == 0u) { reset0 = reset; }
            if (i < valid) {
                if (reset != 0u) { seg += i == 0u ? 0u : 1u; prefix = 0.0; }
                else { prefix += qg_g[t * qg_pc.v_heads + h]; }
            }
            qg_seg[i] = float(seg); qg_reset[i] = float(reset); qg_prefix[i] = prefix;
            qg_beta_s[i] = i < valid ? qg_beta[t * qg_pc.v_heads + h] : 0.0;
            if (i < valid) { qg_token_meta[4u * gate_n + t * qg_pc.v_heads + h] = float(reset); }
        }
        uint last = valid - 1u, last_seg = uint(qg_seg[last]);
        qg_chunk_meta[chunk] = last_seg == 0u && reset0 == 0u ? exp(qg_prefix[last]) : 0.0;
        for (uint i = 0u; i < QG_C; ++i) {
            uint ti = (t0 + i) * qg_pc.v_heads + h;
            float alpha = i < valid && uint(qg_seg[i]) == 0u && reset0 == 0u ? exp(qg_prefix[i]) : 0.0;
            float scale = i < valid && uint(qg_seg[i]) == last_seg ? exp(qg_prefix[last] - qg_prefix[i]) : 0.0;
            qg_alpha[i] = alpha; qg_scale[i] = scale;
            if (i < valid) {
                qg_token_meta[ti] = alpha; qg_token_meta[gate_n + ti] = scale;
                qg_token_meta[2u * gate_n + ti] = qg_prefix[i]; qg_token_meta[3u * gate_n + ti] = qg_seg[i];
            }
        }
    }
    barrier();
    if (warp < 2u) {
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc;
        acc = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
        for (uint kb = 0u; kb < QG_D; kb += 16u) {
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> ah, al;
            coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> bh, bl;
            if (warp == 0u) {
                coopMatLoad(ah, qg_kh, kb, QG_DP, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(al, qg_kl, kb, QG_DP, gl_CooperativeMatrixLayoutRowMajor);
            } else {
                coopMatLoad(ah, qg_qh, kb, QG_DP, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(al, qg_ql, kb, QG_DP, gl_CooperativeMatrixLayoutRowMajor);
            }
            coopMatLoad(bh, qg_kh, kb, QG_DP, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(bl, qg_kl, kb, QG_DP, gl_CooperativeMatrixLayoutColumnMajor);
            acc = coopMatMulAdd(al, bh, acc);
            acc = coopMatMulAdd(ah, bl, acc);
            acc = coopMatMulAdd(ah, bh, acc);
        }
        coopMatStore(acc, qg_gram, warp * QG_C * QG_C, QG_C, gl_CooperativeMatrixLayoutRowMajor);
    }
    barrier();
    for (uint idx = tid; idx < QG_C * QG_C; idx += QG_BLOCK) {
        uint i = idx / QG_C, j = idx % QG_C;
        bool same = qg_seg[i] == qg_seg[j];
        float decay = exp(qg_prefix[i] - qg_prefix[j]);
        qg_M[idx] = i < valid && j < i && same ? qg_beta_s[i] * qg_gram[idx] * decay : 0.0;
        qg_P[idx] = i < valid && j <= i && same ? qg_gram[QG_C * QG_C + idx] * decay : 0.0;
    }
    barrier();
    if (tid == 0u) {
        for (uint i = 0u; i < QG_C; ++i) {
            for (uint j = 0u; j < QG_C; ++j) { qg_T[i * QG_C + j] = i == j ? 1.0 : 0.0; }
        }
        for (uint col = 0u; col < QG_C; ++col) {
            for (uint row = col + 1u; row < QG_C; ++row) {
                float sum = 0.0;
                for (uint p = col; p < row; ++p) { sum += qg_M[row * QG_C + p] * qg_T[p * QG_C + col]; }
                qg_T[row * QG_C + col] = -sum;
            }
        }
    }
    barrier();
    for (uint idx = tid; idx < QG_C * QG_C; idx += QG_BLOCK) {
        uint base = chunk * QG_C * QG_C + idx;
        qg_t[base] = qg_T[idx]; qg_p[base] = qg_P[idx]; qg_m[base] = qg_M[idx];
    }
#elif QG_MODE == 1
    uint slice = gl_WorkGroupID.x & 3u, h = gl_WorkGroupID.x >> 2u, v0 = slice * QG_V;
    uint qkh = h % qg_pc.qk_heads, gate_n = qg_pc.tokens * qg_pc.v_heads;
    uint chunks = (qg_pc.tokens + QG_C - 1u) / QG_C;
    uint state_base = h * QG_D * QG_D;
    for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
        uint kr = idx / QG_V, vv = idx % QG_V;
        qg_state[idx] = qg_initial[state_base + kr * QG_D + v0 + vv];
    }
    barrier();
    for (uint c = 0u; c < chunks; ++c) {
        uint t0 = c * QG_C, valid = min(QG_C, qg_pc.tokens - t0), chunk = c * qg_pc.v_heads + h;
        uint cs_base = chunk * QG_D * QG_D, mat_base = chunk * QG_C * QG_C;
        for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            uint kr = idx / QG_V, vv = idx % QG_V;
            qg_states[cs_base + kr * QG_D + v0 + vv] = qg_state[idx];
        }
        for (uint idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
            uint i = idx / QG_D, d = idx % QG_D;
            float qx = 0.0, kx = 0.0;
            if (i < valid) {
                uint row = ((t0 + i) * qg_pc.qk_heads + qkh) * QG_D + d;
                qx = qg_q[row]; kx = qg_k[row];
            }
            qg_sq[idx] = qx; qg_sk[idx] = kx;
        }
        barrier();
        for (uint idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            uint i = idx / QG_V, vv = idx % QG_V;
            float sk = 0.0, sq = 0.0;
            for (uint p = 0u; p < QG_D; ++p) {
                float sv = qg_state[p * QG_V + vv];
                sk += sv * qg_sk[i * QG_D + p]; sq += sv * qg_sq[i * QG_D + p];
            }
            qg_s0k[idx] = sk; qg_s0q[idx] = sq;
            uint ti = (t0 + i) * qg_pc.v_heads + h;
            float bv = i < valid ? qg_beta[ti] : 0.0;
            float vx = i < valid ? qg_v[((t0 + i) * qg_pc.v_heads + h) * QG_D + v0 + vv] : 0.0;
            qg_rhs[idx] = bv * (vx - (i < valid ? qg_token_meta[ti] : 0.0) * sk);
        }
        barrier();
        for (uint idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            uint i = idx / QG_V, vv = idx % QG_V;
            float x = 0.0;
            for (uint j = 0u; j < QG_C; ++j) { x += qg_t[mat_base + i * QG_C + j] * qg_rhs[j * QG_V + vv]; }
            qg_u[idx] = x;
        }
        barrier();
        for (uint idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            uint i = idx / QG_V, vv = idx % QG_V;
            if (i < valid) {
                uint ti = (t0 + i) * qg_pc.v_heads + h;
                float x = qg_token_meta[ti] * qg_s0q[idx];
                for (uint j = 0u; j < QG_C; ++j) { x += qg_p[mat_base + i * QG_C + j] * qg_u[j * QG_V + vv]; }
                qg_out[((t0 + i) * qg_pc.v_heads + h) * QG_D + v0 + vv] = x;
            }
        }
        barrier();
        float end_decay = qg_chunk_meta[chunk];
        for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            uint kr = idx / QG_V, vv = idx % QG_V;
            float x = end_decay * qg_state[idx];
            for (uint i = 0u; i < QG_C; ++i) {
                uint ti = (t0 + i) * qg_pc.v_heads + h;
                x += (i < valid ? qg_token_meta[gate_n + ti] : 0.0) * qg_sk[i * QG_D + kr] * qg_u[i * QG_V + vv];
            }
            qg_state[idx] = x;
        }
        barrier();
    }
    for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
        uint kr = idx / QG_V, vv = idx % QG_V;
        qg_final[state_base + kr * QG_D + v0 + vv] = qg_state[idx];
    }
#elif QG_MODE == 2
    uint slice = gl_WorkGroupID.x & 3u, h = gl_WorkGroupID.x >> 2u, v0 = slice * QG_V;
    uint qkh = h % qg_pc.qk_heads, gate_n = qg_pc.tokens * qg_pc.v_heads;
    uint chunks = (qg_pc.tokens + QG_C - 1u) / QG_C;
    uint row_n = qg_pc.tokens * qg_pc.v_heads * QG_D;
    for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) { qg_ds[idx] = 0.0; }
    barrier();
    for (uint rc = 0u; rc < chunks; ++rc) {
        uint c = chunks - 1u - rc, t0 = c * QG_C, valid = min(QG_C, qg_pc.tokens - t0);
        uint chunk = c * qg_pc.v_heads + h, state_base = chunk * QG_D * QG_D, mat_base = chunk * QG_C * QG_C;
        for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            uint kr = idx / QG_V, vv = idx % QG_V;
            qg_ds_chunks[state_base + kr * QG_D + v0 + vv] = qg_ds[idx];
        }
        for (uint idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
            uint i = idx / QG_D, d = idx % QG_D;
            float qx = 0.0, kx = 0.0;
            if (i < valid) {
                uint row = ((t0 + i) * qg_pc.qk_heads + qkh) * QG_D + d;
                qx = qg_q[row]; kx = qg_k[row];
            }
            qg_sq[idx] = qx; qg_sk[idx] = kx;
        }
        barrier();
        for (uint idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            uint i = idx / QG_V, vv = idx % QG_V;
            float sk = 0.0, sq = 0.0, dk = 0.0;
            for (uint p = 0u; p < QG_D; ++p) {
                float s0 = qg_states[state_base + p * QG_D + v0 + vv];
                sk += s0 * qg_sk[i * QG_D + p]; sq += s0 * qg_sq[i * QG_D + p];
                dk += qg_ds[p * QG_V + vv] * qg_sk[i * QG_D + p];
            }
            qg_s0k[idx] = sk; qg_s0q[idx] = sq; qg_ds1k[idx] = dk;
            uint pr = ((t0 + i) * qg_pc.v_heads + h) * QG_D + v0 + vv;
            if (i < valid) { qg_proj[pr] = sk; qg_proj[row_n + pr] = sq; qg_proj[2u * row_n + pr] = dk; }
            uint ti = (t0 + i) * qg_pc.v_heads + h;
            float vx = i < valid ? qg_v[((t0 + i) * qg_pc.v_heads + h) * QG_D + v0 + vv] : 0.0;
            qg_rhs[idx] = (i < valid ? qg_beta[ti] : 0.0) * (vx - (i < valid ? qg_token_meta[ti] : 0.0) * sk);
        }
        barrier();
        for (uint idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            uint i = idx / QG_V, vv = idx % QG_V;
            float x = 0.0;
            for (uint j = 0u; j < QG_C; ++j) { x += qg_t[mat_base + i * QG_C + j] * qg_rhs[j * QG_V + vv]; }
            qg_u[idx] = x;
            if (i < valid) { qg_u_out[((t0 + i) * qg_pc.v_heads + h) * QG_D + v0 + vv] = x; }
        }
        barrier();
        for (uint idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            uint i = idx / QG_V, vv = idx % QG_V, ti = (t0 + i) * qg_pc.v_heads + h;
            float x = (i < valid ? qg_token_meta[gate_n + ti] : 0.0) * qg_ds1k[idx];
            for (uint t = 0u; t < QG_C; ++t) {
                float dov = t < valid ? qg_dout[((t0 + t) * qg_pc.v_heads + h) * QG_D + v0 + vv] : 0.0;
                x += qg_p[mat_base + t * QG_C + i] * dov;
            }
            qg_rhs[idx] = x;
        }
        barrier();
        for (uint idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            uint i = idx / QG_V, vv = idx % QG_V;
            float x = 0.0;
            for (uint t = 0u; t < QG_C; ++t) { x += qg_t[mat_base + t * QG_C + i] * qg_rhs[t * QG_V + vv]; }
            qg_drhs[idx] = x;
            uint row = ((t0 + i) * qg_pc.v_heads + h) * QG_D + v0 + vv;
            if (i < valid) { qg_drhs_out[row] = x; qg_dv[row] = qg_beta[(t0 + i) * qg_pc.v_heads + h] * x; }
        }
        barrier();
        float end_decay = qg_chunk_meta[chunk];
        for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            uint kr = idx / QG_V, vv = idx % QG_V;
            float x = end_decay * qg_ds[idx];
            for (uint i = 0u; i < QG_C; ++i) {
                uint ti = (t0 + i) * qg_pc.v_heads + h;
                float alpha = i < valid ? qg_token_meta[ti] : 0.0, bv = i < valid ? qg_beta[ti] : 0.0;
                float dov = i < valid ? qg_dout[((t0 + i) * qg_pc.v_heads + h) * QG_D + v0 + vv] : 0.0;
                x += alpha * qg_sq[i * QG_D + kr] * dov;
                x -= bv * alpha * qg_sk[i * QG_D + kr] * qg_drhs[i * QG_V + vv];
            }
            qg_ds[idx] = x;
        }
        barrier();
    }
    for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
        uint kr = idx / QG_V, vv = idx % QG_V;
        qg_di[h * QG_D * QG_D + kr * QG_D + v0 + vv] = qg_ds[idx];
    }
#else
    uint h = gl_WorkGroupID.x % qg_pc.v_heads, c = gl_WorkGroupID.x / qg_pc.v_heads;
    uint t0 = c * QG_C, valid = min(QG_C, qg_pc.tokens - t0), qkh = h % qg_pc.qk_heads;
    uint gate_n = qg_pc.tokens * qg_pc.v_heads, chunk = c * qg_pc.v_heads + h;
    uint state_base = chunk * QG_D * QG_D, mat_base = chunk * QG_C * QG_C;
    uint row_n = qg_pc.tokens * qg_pc.v_heads * QG_D;
    uint E = QG_C * QG_D;
    for (uint idx = tid; idx < E; idx += QG_BLOCK) {
        uint i = idx / QG_D, d = idx % QG_D;
        float dx = 0.0, ux = 0.0, rx = 0.0;
        if (i < valid) {
            uint vr = ((t0 + i) * qg_pc.v_heads + h) * QG_D + d;
            dx = qg_dout[vr]; ux = qg_u_in[vr]; rx = qg_drhs_in[vr];
        }
        qg_work[idx] = dx; qg_work[E + idx] = ux; qg_work[2u * E + idx] = rx;
    }
    barrier();
    for (uint idx = tid; idx < QG_C * QG_C; idx += QG_BLOCK) {
        uint i = idx / QG_C, j = idx % QG_C;
        float dp = 0.0, dm = 0.0;
        for (uint d = 0u; d < QG_D; ++d) {
            dp += qg_work[i * QG_D + d] * qg_work[E + j * QG_D + d];
            dm -= qg_work[2u * E + i * QG_D + d] * qg_work[E + j * QG_D + d];
        }
        bool same = false;
        if (i < valid && j < valid) {
            same = qg_token_meta[3u * gate_n + (t0 + i) * qg_pc.v_heads + h] ==
                   qg_token_meta[3u * gate_n + (t0 + j) * qg_pc.v_heads + h];
        }
        qg_dP[idx] = i < valid && j <= i && same ? dp : 0.0;
        qg_dM[idx] = i < valid && j < i && same ? dm : 0.0;
    }
    barrier();
    for (uint vt = 0u; vt < QG_D; vt += QG_V) {
        for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            uint d = idx / QG_V, vv = idx % QG_V;
            qg_work[3u * E + idx] = qg_states[state_base + d * QG_D + vt + vv];
        }
        barrier();
        for (uint idx = tid; idx < E; idx += QG_BLOCK) {
            uint i = idx / QG_D, d = idx % QG_D;
            if (i < valid) {
                float sd = 0.0, sr = 0.0;
                for (uint vv = 0u; vv < QG_V; ++vv) {
                    float sv = qg_work[3u * E + d * QG_V + vv];
                    sd += sv * qg_work[i * QG_D + vt + vv];
                    sr += sv * qg_work[2u * E + i * QG_D + vt + vv];
                }
                uint ti = (t0 + i) * qg_pc.v_heads + h;
                float alpha = qg_token_meta[ti], ba = qg_beta[ti] * alpha;
                uint row = ((t0 + i) * qg_pc.v_heads + h) * QG_D + d;
                if (vt == 0u) { qg_dq[row] = alpha * sd; qg_dk[row] = -ba * sr; }
                else { qg_dq[row] += alpha * sd; qg_dk[row] -= ba * sr; }
            }
        }
        barrier();
    }
    for (uint vt = 0u; vt < QG_D; vt += QG_V) {
        for (uint idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            uint d = idx / QG_V, vv = idx % QG_V;
            qg_work[3u * E + idx] = qg_ds_chunks[state_base + d * QG_D + vt + vv];
        }
        barrier();
        for (uint idx = tid; idx < E; idx += QG_BLOCK) {
            uint i = idx / QG_D, d = idx % QG_D;
            if (i < valid) {
                float du = 0.0;
                for (uint vv = 0u; vv < QG_V; ++vv) {
                    du += qg_work[3u * E + d * QG_V + vv] * qg_work[E + i * QG_D + vt + vv];
                }
                uint ti = (t0 + i) * qg_pc.v_heads + h;
                uint row = ((t0 + i) * qg_pc.v_heads + h) * QG_D + d;
                qg_dk[row] += qg_token_meta[gate_n + ti] * du;
            }
        }
        barrier();
    }
    qg_reduction[tid] = 0.0;
    for (uint idx = tid; idx < QG_D * QG_D; idx += QG_BLOCK) {
        qg_reduction[tid] += qg_ds_chunks[state_base + idx] * qg_states[state_base + idx];
    }
    barrier();
    for (uint off = QG_BLOCK / 2u; off > 0u; off >>= 1u) {
        if (tid < off) { qg_reduction[tid] += qg_reduction[tid + off]; }
        barrier();
    }
    if (tid < valid) {
        uint i = tid, ti = (t0 + i) * qg_pc.v_heads + h;
        float alpha = qg_token_meta[ti], scale = qg_token_meta[gate_n + ti];
        float prefix_i = qg_token_meta[2u * gate_n + ti], seg_i = qg_token_meta[3u * gate_n + ti];
        float bv = qg_beta[ti], dp = 0.0, cs = 0.0, db = 0.0;
        for (uint d = 0u; d < QG_D; ++d) {
            uint row = ((t0 + i) * qg_pc.v_heads + h) * QG_D + d;
            dp += alpha * qg_work[i * QG_D + d] * qg_proj[row_n + row];
            dp -= bv * alpha * qg_work[2u * E + i * QG_D + d] * qg_proj[row];
            cs += scale * qg_work[E + i * QG_D + d] * qg_proj[2u * row_n + row];
            float w = qg_v[row] - alpha * qg_proj[row];
            db += qg_work[2u * E + i * QG_D + d] * w;
        }
        for (uint j = 0u; j < valid; ++j) {
            uint tj = (t0 + j) * qg_pc.v_heads + h;
            float seg_j = qg_token_meta[3u * gate_n + tj];
            if (j < i && seg_i == seg_j) {
                float decay = exp(prefix_i - qg_token_meta[2u * gate_n + tj]);
                dp += qg_dP[i * QG_C + j] * qg_p[mat_base + i * QG_C + j];
                dp += qg_dM[i * QG_C + j] * qg_m[mat_base + i * QG_C + j];
                float kk = 0.0;
                for (uint d = 0u; d < QG_D; ++d) {
                    uint ri = ((t0 + i) * qg_pc.qk_heads + qkh) * QG_D + d;
                    uint rj = ((t0 + j) * qg_pc.qk_heads + qkh) * QG_D + d;
                    kk += qg_k[ri] * qg_k[rj];
                }
                db += qg_dM[i * QG_C + j] * kk * decay;
            }
            if (j > i && seg_i == seg_j) {
                dp -= qg_dP[j * QG_C + i] * qg_p[mat_base + j * QG_C + i];
                dp -= qg_dM[j * QG_C + i] * qg_m[mat_base + j * QG_C + i];
            }
        }
        float last_seg = qg_token_meta[3u * gate_n + (t0 + valid - 1u) * qg_pc.v_heads + h];
        if (seg_i != last_seg) { cs = 0.0; }
        dp -= cs;
        qg_dprefix[i] = dp; qg_cs[i] = cs; qg_dbeta[ti] = db;
    }
    barrier();
    if (tid == 0u) {
        float csum = 0.0;
        for (uint i = 0u; i < valid; ++i) { csum += qg_cs[i]; }
        qg_dprefix[valid - 1u] += qg_chunk_meta[chunk] * qg_reduction[0] + csum;
    }
    barrier();
    if (tid < valid) {
        uint j = tid;
        float sum = 0.0;
        if (qg_token_meta[4u * gate_n + (t0 + j) * qg_pc.v_heads + h] == 0.0) {
            float seg_j = qg_token_meta[3u * gate_n + (t0 + j) * qg_pc.v_heads + h];
            for (uint t = j; t < valid; ++t) {
                if (qg_token_meta[3u * gate_n + (t0 + t) * qg_pc.v_heads + h] == seg_j) { sum += qg_dprefix[t]; }
            }
        }
        qg_dg[(t0 + j) * qg_pc.v_heads + h] = sum;
    }
    barrier();
    for (uint idx = tid; idx < E; idx += QG_BLOCK) {
        uint i = idx / QG_D, d = idx % QG_D;
        float qx = 0.0, kx = 0.0;
        if (i < valid) {
            uint qr = ((t0 + i) * qg_pc.qk_heads + qkh) * QG_D + d;
            qx = qg_q[qr]; kx = qg_k[qr];
        }
        qg_work[idx] = qx; qg_work[E + idx] = kx;
    }
    barrier();
    for (uint idx = tid; idx < E; idx += QG_BLOCK) {
        uint i = idx / QG_D, d = idx % QG_D;
        if (i < valid) {
            uint ti = (t0 + i) * qg_pc.v_heads + h;
            float prefix_i = qg_token_meta[2u * gate_n + ti], seg_i = qg_token_meta[3u * gate_n + ti];
            float bv = qg_beta[ti];
            uint row = ((t0 + i) * qg_pc.v_heads + h) * QG_D + d;
            float dq = qg_dq[row], dk = qg_dk[row];
            for (uint j = 0u; j < valid; ++j) {
                uint tj = (t0 + j) * qg_pc.v_heads + h;
                float seg_j = qg_token_meta[3u * gate_n + tj];
                if (j <= i && seg_i == seg_j) {
                    float decay = exp(prefix_i - qg_token_meta[2u * gate_n + tj]);
                    dq += qg_dP[i * QG_C + j] * decay * qg_work[E + j * QG_D + d];
                }
                if (j < i && seg_i == seg_j) {
                    float decay = exp(prefix_i - qg_token_meta[2u * gate_n + tj]);
                    dk += qg_dM[i * QG_C + j] * bv * decay * qg_work[E + j * QG_D + d];
                }
                if (j > i && seg_i == seg_j) {
                    float dt = exp(qg_token_meta[2u * gate_n + tj] - prefix_i);
                    dk += qg_dM[j * QG_C + i] * qg_beta[tj] * dt * qg_work[E + j * QG_D + d];
                }
                if (j >= i && seg_i == seg_j) {
                    float dt = exp(qg_token_meta[2u * gate_n + tj] - prefix_i);
                    dk += qg_dP[j * QG_C + i] * dt * qg_work[j * QG_D + d];
                }
            }
            qg_dq[row] = dq; qg_dk[row] = dk;
        }
    }
#endif
}
)QGT_GLSL";

}// namespace luisa::qwen::train::kernels
