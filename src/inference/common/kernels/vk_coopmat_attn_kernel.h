// GLSL source template of the Qwen3.5-4B VULKAN cooperative-matrix PREFILL
// ATTENTION (plan.md P1-1). Compiled at run time by `NativeShaderExt`
// (`NativeShaderLanguage::GLSL`) on the Vulkan backend, which targets Vulkan 1.3 /
// SPIR-V 1.6 (glslang_compiler.cpp), so `GL_KHR_cooperative_matrix` (SPIR-V
// `OpCooperativeMatrixMulAddKHR`) is available with no AOT step and no DSL.
//
// Contract of the kernel -- EXACTLY the DSL tiled / CUDA-native attention ABI, so the
// same `QwenDeviceTensor` and KV cache feed every path and the realizations stay
// differential-testable:
//   q        : [tokens, q_heads, head_dim]    FP32 queries            (binding 0)
//   gate     : [tokens, q_heads, head_dim]    FP32 sigmoid output gate (binding 1)
//   k_cache  : [capacity, kv_heads, head_dim] FP32 keys of the paged cache (2)
//   v_cache  : [capacity, kv_heads, head_dim] FP32 values             (3)
//   out      : [tokens, q_heads, head_dim]    FP32 out, row-major     (4)
//   push     : tokens (uint), scale (float), pos0, kv_len, capacity (uint)
// Query row t sits at absolute position pos0 + t and attends keys
// [0, min(pos0 + t, kv_len - 1)], the same causal window as the DSL/CUDA kernels.
// Rows >= tokens, keys >= kv_len and kv_len > capacity are defensive bounds: the
// staging zero-fills and the score mask drops them, so a ragged tail can never read
// stale shared memory.
//
// ALGORITHM (FlashAttention-2 over cooperative matrices, one warp per q head)
//   One workgroup per (q_tile = 16 query rows, kv head) -- and the 4:1 GQA pack of
//   the model means ONE workgroup serves ALL FOUR q heads of that kv head, so every
//   K/V tile a workgroup stages is used by four heads (4x less global K/V traffic
//   than a warp-per-(head, row) mapping; at head_dim 256 this is what keeps the
//   kernel off the memory roof).
//   Warp w owns q head `kv_head * gqa + w` and ALL 256 channels of it, so its output
//   accumulator is 16 `coopmat<float, Subgroup, 16, 16, Accumulator>` fragments
//   (16 rows x 256 channels) and NO cross-warp score exchange is needed at all: the
//   QK^T of a warp is the complete 256-deep dot product, not a partial one. That is
//   the structural difference to the CUDA realization (`native_attn_kernel.h`), which
//   has to split the head dimension across a warp pair because a hand-written
//   `mma.sync` kernel cannot hold 128 accumulator registers plus Q fragments; a
//   cooperative matrix is opaque, so the compiler - not this file - decides the
//   per-lane layout and 16 fragments per warp are cheap.
//   Per KV tile (kv_tile = 16 keys):
//     1. `QK^T`: 16 `coopMatMulAdd` (one per 16-channel k step) with A loaded from
//        the warp's shared Q slice and B from the shared K tile.
//     2. score store to this warp's shared [16 x kv_tile] f32 slot,
//     3. softmax: lane r < 16 owns query row r, masks causally, folds the tile into
//        the running max/sum and writes the BF16 P tile,
//     4. `P.V`: 16 `coopMatMulAdd` (one per 16 output channels) with A = the BF16 P
//        tile and B = the shared V tile, after ONE scalar accumulator rescale.
//   The K/V tile lives in ONE shared buffer that is reused for K, then V, then the
//   next K (a 48 KiB Vulkan shared-memory limit leaves no room for double buffering):
//   the K stage for tile i+1 and the V stage for tile i are PREFETCHED into registers
//   before the QK^T, so their global latency is covered by the gemm and only the
//   shared stores sit between the barriers.
//
// NUMERICS (documented, not hidden)
//   * Q, K, V are rounded FP32 -> BF16 once (the cooperative-matrix operands), P is
//     BF16, both accumulations and the online-softmax statistics are FP32: exactly
//     the CUDA realization's contract, and the same documented tolerance against the
//     FP32 DSL tiled kernel / `ref_qwen_attn_prefill`.
//   * The online-softmax maximum is shared by the 16 rows of a warp's score tile
//     (the accumulator rescale is one SCALAR multiply, because
//     `GL_KHR_cooperative_matrix` exposes no per-row elementwise write to an
//     accumulator). The result is mathematically identical for any common bound
//     >= every row's max; it is only less tight than a per-row max when a row's
//     scores sit more than ~120 binades below its siblings' within one tile, which
//     the activation bound of the model excludes and the differential test measures.
//     A row whose P tile underflows completely divides by a clamped denominator
//     (FLT_MIN) and stores 0 instead of NaN.
//   * exp2 is the hardware EX2 unit (`exp2` in GLSL), the same substitution the other
//     attention kernels make.
//
// `@TOKEN@` placeholders are substituted by qwen_vk_coopmat_attn_glsl_source().
#ifndef QWEN_VK_COOPMAT_ATTN_KERNEL_H
#define QWEN_VK_COOPMAT_ATTN_KERNEL_H

namespace luisa::inference::dsl {

// Keep this a raw literal: the engine hands it to glslang verbatim after the token
// substitution and the Vulkan backend's reflection reads the same text.
inline constexpr char qwen_vk_coopmat_attn_glsl_template[] = R"QVATTN(
// Qwen3.5-4B Vulkan cooperative-matrix prefill attention (FP32 in/out).
// GENERATED from src/qwen/qwen/vk_coopmat_attn_kernel.h - do not edit.
#version 460
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_bfloat16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

#define QV_HD 256
#define QV_HALF 128
#define QV_QH @QHEADS@
#define QV_KVH @KVHEADS@
#define QV_GQA @GQA@
#define QV_QT 16
#define QV_KT @KT@
#define QV_HPB @HPB@
// Two warps per q head split head_dim=256 into two 128-channel halves (mirroring the
// CUDA FA2 kernel). Each warp holds only 8 Q fragments + 8 FP32 accumulator fragments
// (~112 regs total, eliminating register spilling) and both halves publish their QK^T
// partial in parallel so the whole tile still needs only 2 workgroup barriers.
#define QV_WARPS (QV_HPB * 2)
#define QV_THREADS (QV_WARPS * 32)
// Shared row stride of the K/V BF16 tiles: one 256-element row plus 8 elements (16 B)
// of padding, keeping every row 16-byte aligned.
#define QV_HSTRIDE (QV_HD + 8)
// Score row stride in floats and P row stride in bf16 elements (16-byte aligned).
#define QV_SSTRIDE QV_KT
#define QV_PSTRIDE QV_KT
#define QV_NQK (QV_KT / 16)
#define QV_NPV (QV_HALF / 16)
#define QV_KSTEPS (QV_HALF / 16)
// vec4 staging chunks of one K or V tile and the per-thread step count.
#define QV_CHUNKS (QV_KT * QV_HD / 4)
#define QV_STEPS (QV_CHUNKS / QV_THREADS)
#define QV_QCHUNKS (QV_QT * QV_HALF / 4)
#define QV_QSTEPS (QV_QCHUNKS / 32)
#define QV_QSTRIDE (QV_QH * QV_HD)
#define QV_KVGSTRIDE (QV_KVH * QV_HD)
#define QV_FLOOR (-3.0e38)
#define QV_LOG2E 1.4426950408889634

layout(local_size_x = QV_THREADS, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer QvQ { vec4 qv_q[]; };
layout(set = 0, binding = 1) readonly buffer QvG { vec4 qv_gate[]; };
layout(set = 0, binding = 2) readonly buffer QvK { vec4 qv_k[]; };
layout(set = 0, binding = 3) readonly buffer QvV { vec4 qv_v[]; };
layout(set = 0, binding = 4) buffer QvO { vec4 qv_out[]; };
layout(push_constant) uniform QvPush {
    uint qv_tokens;
    float qv_scale;
    uint qv_pos0;
    uint qv_kv_len;
    uint qv_capacity;
} qv_pc;

// Separate shared K and V tiles (no persistent shared Q buffer), plus per-warp score
// and P tiles (two halves per q head). For HPB=4, KT=16 (8 warps = 256 threads):
// 8448 + 8448 + 8192 + 4096 = 29,184 B, 2 workgroup barriers per KV tile.
shared bfloat16_t qv_sK[QV_KT * QV_HSTRIDE];
shared bfloat16_t qv_sV[QV_KT * QV_HSTRIDE];
shared float qv_sS[QV_WARPS * QV_QT * QV_SSTRIDE];
shared bfloat16_t qv_sP[QV_WARPS * QV_QT * QV_PSTRIDE];

// ---------------------------------------------------------------- staging ----
void qv_stage_k(uint tid, uint kv_head, uint k0, uint key_end, out vec4 reg[QV_STEPS]) {
    uint chunks = QV_HD / 4u;
    uint kv_vstride = QV_KVGSTRIDE / 4u;
    for (uint s = 0u; s < QV_STEPS; ++s) {
        uint c = tid + s * QV_THREADS;
        uint r = c / chunks;
        uint hc = c % chunks;
        uint key = k0 + r;
        vec4 v = vec4(0.0);
        if (key < key_end) {
            v = qv_k[key * kv_vstride + kv_head * chunks + hc];
        }
        reg[s] = v;
    }
}

void qv_stage_v(uint tid, uint kv_head, uint k0, uint key_end, out vec4 reg[QV_STEPS]) {
    uint chunks = QV_HD / 4u;
    uint kv_vstride = QV_KVGSTRIDE / 4u;
    for (uint s = 0u; s < QV_STEPS; ++s) {
        uint c = tid + s * QV_THREADS;
        uint r = c / chunks;
        uint hc = c % chunks;
        uint key = k0 + r;
        vec4 v = vec4(0.0);
        if (key < key_end) {
            v = qv_v[key * kv_vstride + kv_head * chunks + hc];
        }
        reg[s] = v;
    }
}

void qv_store_k(uint tid, in vec4 reg[QV_STEPS]) {
    uint chunks = QV_HD / 4u;
    for (uint s = 0u; s < QV_STEPS; ++s) {
        uint c = tid + s * QV_THREADS;
        uint r = c / chunks;
        uint hd = (c % chunks) * 4u;
        uint dst = r * QV_HSTRIDE + hd;
        qv_sK[dst + 0u] = bfloat16_t(reg[s].x);
        qv_sK[dst + 1u] = bfloat16_t(reg[s].y);
        qv_sK[dst + 2u] = bfloat16_t(reg[s].z);
        qv_sK[dst + 3u] = bfloat16_t(reg[s].w);
    }
}

void qv_store_v(uint tid, in vec4 reg[QV_STEPS]) {
    uint chunks = QV_HD / 4u;
    for (uint s = 0u; s < QV_STEPS; ++s) {
        uint c = tid + s * QV_THREADS;
        uint r = c / chunks;
        uint hd = (c % chunks) * 4u;
        uint dst = r * QV_HSTRIDE + hd;
        qv_sV[dst + 0u] = bfloat16_t(reg[s].x);
        qv_sV[dst + 1u] = bfloat16_t(reg[s].y);
        qv_sV[dst + 2u] = bfloat16_t(reg[s].z);
        qv_sV[dst + 3u] = bfloat16_t(reg[s].w);
    }
}

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    uint qh_in_block = warp >> 1u;
    uint half_id = warp & 1u;
    uint kv_head = gl_WorkGroupID.y % QV_KVH;
    uint head_group = gl_WorkGroupID.y / QV_KVH;
    uint qh_local = head_group * QV_HPB + qh_in_block;
    uint q_head = kv_head * QV_GQA + qh_local;
    uint row0 = gl_WorkGroupID.x * QV_QT;
    if (row0 >= qv_pc.qv_tokens) { return; }// whole workgroup out of range

    // Causal window of this tile, identical to the DSL/CUDA kernels.
    uint n_keys = min(qv_pc.qv_kv_len, qv_pc.qv_capacity);
    uint row_last = min(row0 + QV_QT - 1u, qv_pc.qv_tokens - 1u);
    uint key_end = min(qv_pc.qv_pos0 + row_last + 1u, n_keys);

    // ---- stage each warp's [16 x 128] Q half once into scalar SSA coopmat vars ----
    // Scalar variables (not an array) guarantee SPIR-V keeps every fragment in registers
    // with zero OpAccessChain / local-memory spilling.
    coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7;
    {
        uint half_chunks = QV_HALF / 4u;
        uint full_chunks = QV_HD / 4u;
        uint q_vstride = QV_QSTRIDE / 4u;
        for (uint h = 0u; h < QV_HPB; ++h) {
            if (qh_in_block == h) {
                for (uint s = 0u; s < QV_QSTEPS; ++s) {
                    uint c = lane + s * 32u;
                    uint r = c / half_chunks;
                    uint hc = c % half_chunks;
                    uint gr = row0 + r;
                    vec4 v = vec4(0.0);
                    if (gr < qv_pc.qv_tokens) {
                        v = qv_q[gr * q_vstride + q_head * full_chunks + half_id * half_chunks + hc];
                    }
                    uint dst = r * QV_HSTRIDE + half_id * QV_HALF + hc * 4u;
                    qv_sK[dst + 0u] = bfloat16_t(v.x);
                    qv_sK[dst + 1u] = bfloat16_t(v.y);
                    qv_sK[dst + 2u] = bfloat16_t(v.z);
                    qv_sK[dst + 3u] = bfloat16_t(v.w);
                }
                subgroupBarrier();
                uint qb = half_id * QV_HALF;
                coopMatLoad(qf0, qv_sK, qb + 0u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(qf1, qv_sK, qb + 1u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(qf2, qv_sK, qb + 2u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(qf3, qv_sK, qb + 3u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(qf4, qv_sK, qb + 4u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(qf5, qv_sK, qb + 5u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(qf6, qv_sK, qb + 6u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(qf7, qv_sK, qb + 7u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor);
            }
            barrier();
        }
    }

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> qv_zero =
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac0 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac1 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac2 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac3 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac4 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac5 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac6 = qv_zero;
    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> ac7 = qv_zero;

    // Running online-softmax state: all 32 lanes participate (2 lanes per query row:
    // lane r handles keys [0, KT/2) and lane r+16 handles [KT/2, KT)).
    float qv_run_m = QV_FLOOR;
    float qv_run_l = 0.0;
    uint qv_row_lane = lane & 15u;
    uint qv_half_lane = lane >> 4u;
    uint qv_lim = qv_pc.qv_pos0 + row0 + qv_row_lane;

    // Prologue: load K(0) -> sK and V(0) -> sV; one barrier makes both visible.
    vec4 qv_reg[QV_STEPS];
    qv_stage_k(tid, kv_head, 0u, key_end, qv_reg);
    qv_store_k(tid, qv_reg);
    qv_stage_v(tid, kv_head, 0u, key_end, qv_reg);
    qv_store_v(tid, qv_reg);
    barrier();

    uint hbase = half_id * QV_HALF;

    for (uint k0 = 0u; k0 < key_end; k0 += QV_KT) {
        uint next_k0 = k0 + QV_KT;
        bool more = next_k0 < key_end;

        // ---- QK^T: this warp's 128-deep partial score (fully unrolled SSA) ---
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sc0 = qv_zero;
#if QV_NQK == 2
        coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sc1 = qv_zero;
#endif
        coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> kb;
#define QV_QK_STEP(S, QF) \
        coopMatLoad(kb, qv_sK, hbase + (S) * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutColumnMajor); \
        sc0 = coopMatMulAdd(QF, kb, sc0);
#if QV_NQK == 2
#undef QV_QK_STEP
#define QV_QK_STEP(S, QF) \
        coopMatLoad(kb, qv_sK, hbase + (S) * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutColumnMajor); \
        sc0 = coopMatMulAdd(QF, kb, sc0); \
        coopMatLoad(kb, qv_sK, 16u * QV_HSTRIDE + hbase + (S) * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutColumnMajor); \
        sc1 = coopMatMulAdd(QF, kb, sc1);
#endif
        QV_QK_STEP(0u, qf0)
        QV_QK_STEP(1u, qf1)
        QV_QK_STEP(2u, qf2)
        QV_QK_STEP(3u, qf3)
        QV_QK_STEP(4u, qf4)
        QV_QK_STEP(5u, qf5)
        QV_QK_STEP(6u, qf6)
        QV_QK_STEP(7u, qf7)
#undef QV_QK_STEP

        // Prefetch K(next) into registers before barrier #1.
        if (more) { qv_stage_k(tid, kv_head, next_k0, key_end, qv_reg); }

        coopMatStore(sc0, qv_sS, warp * (QV_QT * QV_SSTRIDE), QV_SSTRIDE,
                     gl_CooperativeMatrixLayoutRowMajor);
#if QV_NQK == 2
        coopMatStore(sc1, qv_sS, warp * (QV_QT * QV_SSTRIDE) + 16u, QV_SSTRIDE,
                     gl_CooperativeMatrixLayoutRowMajor);
#endif

        // Barrier #1: every warp finished reading sK (K(i)), published its score half
        // into sS, AND finished writing sV (V(i)).
        barrier();
        if (more) {
            qv_store_k(tid, qv_reg);
            qv_stage_v(tid, kv_head, next_k0, key_end, qv_reg);
        }

        // ---- online softmax: all 32 lanes active (2 lanes/row), read sS once ----
        float qv_sv[QV_KT / 2];
        float qv_tile_max = QV_FLOOR;
        bool qv_masked = (k0 + QV_KT - 1u) > qv_lim;
        uint j0 = qv_half_lane * (QV_KT / 2u);
        uint s0base = (qh_in_block * 2u) * (QV_QT * QV_SSTRIDE) + qv_row_lane * QV_SSTRIDE + j0;
        uint s1base = (qh_in_block * 2u + 1u) * (QV_QT * QV_SSTRIDE) + qv_row_lane * QV_SSTRIDE + j0;
        for (uint jj = 0u; jj < (QV_KT / 2u); ++jj) {
            float s = (qv_sS[s0base + jj] + qv_sS[s1base + jj]) * qv_pc.qv_scale;
            if (qv_masked && (k0 + j0 + jj) > qv_lim) { s = QV_FLOOR; }
            qv_sv[jj] = s;
            qv_tile_max = max(qv_tile_max, s);
        }
        float qv_max = subgroupMax(qv_tile_max);
        float qv_m_new = max(qv_run_m, qv_max);
        float qv_c = exp2((qv_run_m - qv_m_new) * QV_LOG2E);
        qv_run_m = qv_m_new;
        float qv_lsum = 0.0;
        uint pbase = warp * (QV_QT * QV_PSTRIDE) + qv_row_lane * QV_PSTRIDE + j0;
        for (uint jj = 0u; jj < (QV_KT / 2u); ++jj) {
            float p = exp2((qv_sv[jj] - qv_m_new) * QV_LOG2E);
            qv_lsum += p;
            qv_sP[pbase + jj] = bfloat16_t(p);
        }
        qv_lsum += subgroupShuffleXor(qv_lsum, 16u);
        qv_run_l = qv_run_l * qv_c + qv_lsum;
        subgroupBarrier();

        // ---- P.V: one scalar rescale, then this half's 8 channel fragments ----
        ac0 = ac0 * qv_c;
        ac1 = ac1 * qv_c;
        ac2 = ac2 * qv_c;
        ac3 = ac3 * qv_c;
        ac4 = ac4 * qv_c;
        ac5 = ac5 * qv_c;
        ac6 = ac6 * qv_c;
        ac7 = ac7 * qv_c;
        coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pv_p;
        coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> pv_v;
#define QV_PV_TILE(J) \
        coopMatLoad(pv_p, qv_sP, warp * (QV_QT * QV_PSTRIDE) + (J) * 16u, QV_PSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        coopMatLoad(pv_v, qv_sV, (J) * (16u * QV_HSTRIDE) + hbase + 0u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        ac0 = coopMatMulAdd(pv_p, pv_v, ac0); \
        coopMatLoad(pv_v, qv_sV, (J) * (16u * QV_HSTRIDE) + hbase + 1u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        ac1 = coopMatMulAdd(pv_p, pv_v, ac1); \
        coopMatLoad(pv_v, qv_sV, (J) * (16u * QV_HSTRIDE) + hbase + 2u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        ac2 = coopMatMulAdd(pv_p, pv_v, ac2); \
        coopMatLoad(pv_v, qv_sV, (J) * (16u * QV_HSTRIDE) + hbase + 3u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        ac3 = coopMatMulAdd(pv_p, pv_v, ac3); \
        coopMatLoad(pv_v, qv_sV, (J) * (16u * QV_HSTRIDE) + hbase + 4u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        ac4 = coopMatMulAdd(pv_p, pv_v, ac4); \
        coopMatLoad(pv_v, qv_sV, (J) * (16u * QV_HSTRIDE) + hbase + 5u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        ac5 = coopMatMulAdd(pv_p, pv_v, ac5); \
        coopMatLoad(pv_v, qv_sV, (J) * (16u * QV_HSTRIDE) + hbase + 6u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        ac6 = coopMatMulAdd(pv_p, pv_v, ac6); \
        coopMatLoad(pv_v, qv_sV, (J) * (16u * QV_HSTRIDE) + hbase + 7u * 16u, QV_HSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
        ac7 = coopMatMulAdd(pv_p, pv_v, ac7);
        QV_PV_TILE(0u)
#if QV_NQK == 2
        QV_PV_TILE(1u)
#endif
#undef QV_PV_TILE

        // Barrier #2: every warp finished reading sV (V(i)), reading sS (scores of i),
        // AND finished writing sK (K(i+1)).
        barrier();
        if (more) {
            qv_store_v(tid, qv_reg);
        }
    }

    // ---- epilogue: normalise, apply the sigmoid gate, store (vec4) ---------
    float qv_inv = 1.0 / max(qv_run_l, 1.0e-30);
    uint half_chunks = QV_HALF / 4u;
    uint full_chunks = QV_HD / 4u;
    uint q_vstride = QV_QSTRIDE / 4u;
#define QV_STORE_OUT(I, AC) \
    coopMatStore(AC, qv_sS, warp * (QV_QT * QV_SSTRIDE), QV_SSTRIDE, gl_CooperativeMatrixLayoutRowMajor); \
    subgroupBarrier(); \
    if (lane < QV_QT) { \
        uint gr = row0 + lane; \
        if (gr < qv_pc.qv_tokens) { \
            uint sbase = warp * (QV_QT * QV_SSTRIDE) + lane * QV_SSTRIDE; \
            uint gbase = gr * q_vstride + q_head * full_chunks + half_id * half_chunks + (I) * 4u; \
            for (uint j = 0u; j < 4u; ++j) { \
                vec4 gv = qv_gate[gbase + j]; \
                vec4 sig = 1.0 / (1.0 + exp2(-gv * QV_LOG2E)); \
                vec4 ov = vec4(qv_sS[sbase + j * 4u + 0u], qv_sS[sbase + j * 4u + 1u], \
                               qv_sS[sbase + j * 4u + 2u], qv_sS[sbase + j * 4u + 3u]); \
                qv_out[gbase + j] = ov * qv_inv * sig; \
            } \
        } \
    } \
    subgroupBarrier();
    QV_STORE_OUT(0u, ac0)
    QV_STORE_OUT(1u, ac1)
    QV_STORE_OUT(2u, ac2)
    QV_STORE_OUT(3u, ac3)
    QV_STORE_OUT(4u, ac4)
    QV_STORE_OUT(5u, ac5)
    QV_STORE_OUT(6u, ac6)
    QV_STORE_OUT(7u, ac7)
#undef QV_STORE_OUT
}
)QVATTN";

}// namespace luisa::inference::dsl

#endif// QWEN_VK_COOPMAT_ATTN_KERNEL_H

#include "inference/common/compat.h"
