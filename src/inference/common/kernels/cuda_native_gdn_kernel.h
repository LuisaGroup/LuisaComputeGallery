// CUDA C++ source template of the Qwen3.5-4B GATED DELTA NET (GDN) PREFILL
// recurrence on BF16 tensor cores with a hi/lo split (plan.md P1-2). Compiled at
// run time by `NativeShaderExt` (`NativeShaderLanguage::CUDA_NVRTC`) on the CUDA
// backend; no other backend has this route and nothing here is part of the
// DSL/AST pipeline.
//
// The mathematical model is `qwen_gdn_recurrent_body` (src/qwen/inference/common/kernels/dsl_ops.cpp),
// the exact per-token delta rule the CPU oracle `ref_qwen_gdn_recurrent` checks:
//   for every token t:  S = exp(g[t]) * S
//                       err = v[t] - S^T k[t]
//                       S = S + beta[t] * k[t] * err^T
//                       out[t] = S^T q[t]
// and the buffer ABI is EXACTLY `make_qwen35_gdn_recurrent_kernel`'s, so the two
// are directly differential-testable (and `--gdn-chunk` can time them on the same
// buffers):
//   q        [tokens, qk_heads, head_dim] FP32, already L2-normalized and scaled by
//            1/sqrt(head_dim) by `qwen_gdn_qk_norm` (the kernel must NOT rescale)
//   k        [tokens, qk_heads, head_dim] FP32, L2-normalized
//   conv_out [tokens, v_offset + v_heads * head_dim] FP32, the packed conv output;
//            v of (token t, V head h, channel v) is at
//            conv_out[t * (v_offset + v_heads*head_dim) + v_offset + h*head_dim + v]
//   beta     [tokens, v_heads] FP32
//   g        [tokens, v_heads] FP32 (log decay, alpha = exp(g))
//   state    [v_heads, head_dim, head_dim] FP32, updated IN PLACE, row-major
//            [k][v]: state[h*hd*hd + k*hd + v]   (OUR layout; llama.cpp's GDN MMA
//            kernel stores [v][k] - the tile loads below are written for [k][v])
//   out      [tokens, v_heads, head_dim] FP32
// plus the five runtime scalars (tokens, v_heads, head_dim, qk_heads, v_offset).
// V head h pairs with QK head h % qk_heads (the GGUF tiled broadcast).
//
// ALGORITHM: the chunked WY/UT ("UT transform") form of the same recurrence, which
// is what turns the token-serial loop into matmuls. For a chunk of C tokens with
// S0 = the state at the chunk start and prefix[t] = sum_{j<=t} g_j:
//   lower[t][s] = beta[t] * (k_t . k_s) * exp(prefix[t] - prefix[s]),  s < t
//   P[t][s]     =            (q_t . k_s) * exp(prefix[t] - prefix[s]),  s <= t
//   delta[t]    = beta[t] * (v_t - exp(prefix[t]) * S0^T k_t)
//   solved      = (I + lower)^-1 delta          (forward substitution, FP32)
//   out[t]      = exp(prefix[t]) * S0^T q_t + (P solved)[t]
//   S1          = exp(prefix[valid-1]) * S0 + K^T (solved * exp(prefix[valid-1]-prefix[t]))
// so the state never leaves the FP32 accumulators of the block while the chunk runs,
// and every chunk boundary is an exactly-equivalent re-entry point of the per-token
// recurrence (the differential test checks T=63+65 vs T=128 and 64+64 vs 128).
//
// PRECISION: two BF16 matrices reproduce one FP32 value - hi = bf16(x) and
// lo = bf16(x - float(hi)) - and every chunk matmul is the three-MMA product
// al*bh + ah*bl + ah*bh (dropping only lo*lo, i.e. ~2^-48 per element), with FP32
// accumulation. That keeps the ~24-bit mantissa of the FP32 recurrence (measured
// agreement with the FP32 DSL kernel and the FP64 CPU oracle is in the micro-1e-5
// relative range, printed by test_qwen_native_gdn) instead of the ~8-bit one a
// plain BF16 operand would give.
//
// TILING (default): C = 16 tokens per chunk, V = 32 of head_dim's 128 value columns
// per block, 8 warps = 256 threads, i.e. grid = v_heads * (head_dim / V) blocks
// (128 blocks for the 4B model) that each sweep the whole prompt. The FP32 state
// (128 x 32) is distributed over the 8 warps as 4 m16n8 accumulator tiles each
// (16 registers per lane) and is loaded once / written once per dispatch.
// Per chunk: 3-MMA K K^T and Q K^T (Gram), Q S0 and K S0 (projection, overlapped
// with the Gram on warps 0-3 / 4-7 when C == 16 && V == 32), inverse*delta,
// P*solved, then the state update S1 = decay*S0 + K^T delta.
//
// SHARED MEMORY: dynamic (`extern __shared__`), every tile row padded by 8 BF16
// elements (16 B). The padding keeps every row start 16-byte aligned for ldmatrix
// AND spreads 8 consecutive rows over all 32 banks (row stride 136 elements = 272 B
// = 68 banks = 4 banks/row, 24 for the C x C matrices = 48 B = 12 banks, 40 = 80 B
// = 20 banks), so every `ldmatrix.x2/x4` wavefront of 8 rows is conflict free both
// row-major (A operands) and transposed (the B operands read along k).
#ifndef QWEN_NATIVE_GDN_KERNEL_H
#define QWEN_NATIVE_GDN_KERNEL_H

namespace luisa::inference::dsl {

// `@NAME@` tokens are replaced by qwen_native_gdn_cuda_source() (host) and by the
// standalone nvcc harness. Keep this a raw literal: NVRTC receives it verbatim
// after substitution.
inline constexpr char qwen_native_gdn_cuda_template[] = R"QNGDN(
// Qwen3.5-4B GDN prefill recurrence on BF16 tensor cores with a hi/lo split.
// GENERATED from src/qwen/qwen/native_gdn_kernel.h - do not edit.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "qwen native GDN prefill needs sm_80 or newer: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
#endif

#define QG_D @HD@
#define QG_QKH @QKHEADS@
#define QG_VH @VHEADS@
#define QG_SL @SLICES@
#define QG_C @CHUNK@
#define QG_V @VSLICE@
#define QG_WARPS @WARPS@
#define QG_BPSM @BPSM@
#define QG_SPLIT_PROJ @SPLITPROJ@
#define QG_BLOCK (QG_WARPS * 32u)
#define QG_LOG2E 1.4426950408889634f

// Padded row strides (BF16 elements): one tile row plus 16 B of padding.
#define QG_DP (QG_D + 8)
#define QG_CP (QG_C + 8)
#define QG_VP (QG_V + 8)
// BF16 elements of one matrix (hi and lo each hold this many).
#define QG_EQ (QG_C * QG_DP)
#define QG_ES (QG_C * QG_CP)
#define QG_ED (QG_C * QG_VP)
#define QG_ET (QG_D * QG_VP)
#define QG_ETMAX (QG_ET > QG_ED ? QG_ET : QG_ED)
// m16n8 tiles of one group: Gram (C x C), projection (C x V), state (D x V).
#define QG_GTILES ((QG_C / 16) * (QG_C / 8))
#define QG_PTILES ((QG_C / 16) * (QG_V / 8))
#define QG_STILES ((QG_D / 16) * (QG_V / 8))
#define QG_PERWARP (QG_STILES / QG_WARPS)
#define QG_PPW ((QG_PTILES + QG_WARPS - 1) / QG_WARPS)
#define QG_XN ((QG_C + 31) / 32)
// Bytes of the dynamic shared-memory request (mirrored exactly by
// qwen_native_gdn_shared_bytes on the host).
#define QG_SMEM_BYTES (4u * (2u * QG_EQ + 2u * QG_ES + QG_ED + QG_ETMAX + QG_C * QG_C + 2u * QG_C))

static_assert(QG_D == 128, "this realization is the head_dim 128 model geometry");
static_assert(QG_SL * QG_V == QG_D, "the value slices must tile head_dim exactly");
static_assert(QG_V % 8 == 0 && QG_V <= 128, "the value slice must tile the m16n8 fragments");
static_assert(QG_C == 16 || QG_C == 32, "the chunk is one or two m16 token tiles");
static_assert(QG_WARPS == 8, "eight warps: one accumulator slice of the state each");
static_assert(QG_STILES % QG_WARPS == 0, "the state tiles must divide across the warps");
static_assert(QG_DP % 8 == 0 && QG_CP % 8 == 0 && QG_VP % 8 == 0,
              "ldmatrix rows must stay 16-byte aligned");
static_assert(QG_ETMAX % 8 == 0 && QG_EQ % 8 == 0 && QG_ES % 8 == 0 && QG_ED % 8 == 0,
              "every shared array starts 16-byte aligned");
static_assert(QG_SMEM_BYTES <= 99u * 1024u, "the tile must fit the sm_89 opt-in limit");
#if QG_SPLIT_PROJ
static_assert(QG_C == 16, "the Gram/projection warp split is the C == 16 schedule");
#endif

// ---------------------------------------------------------------------------
// PTX helpers (no CUDA headers: NVRTC compiles this translation unit standalone)
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned qg_smem_u32(const void *ptr) {
    unsigned addr;
    asm("{\n\t"
        ".reg .u64 qg_ptr;\n\t"
        "cvta.to.shared.u64 qg_ptr, %1;\n\t"
        "cvt.u32.u64 %0, qg_ptr;\n\t"
        "}"
        : "=r"(addr)
        : "l"(ptr));
    return addr;
}

// Four 8x8 quadrants (a0,a1 = k 0..7 high/low rows, a2,a3 = k 8..15): the m16k16 A
// fragment of `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
__device__ __forceinline__ void qg_ldmatrix_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void qg_ldmatrix_x4_trans(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
// Two 8x8 quadrants: the k16n8 B fragment (b0 = k 0..7, b1 = k 8..15).
__device__ __forceinline__ void qg_ldmatrix_x2(unsigned (&r)[2], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}
__device__ __forceinline__ void qg_ldmatrix_x2_trans(unsigned (&r)[2], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}
__device__ __forceinline__ void qg_mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Two FP32 values rounded to BF16 and packed into one 32-bit word (lo half first).
__device__ __forceinline__ unsigned qg_bf16x2(float lo, float hi) {
    unsigned packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed;
}
__device__ __forceinline__ float qg_bf2f(unsigned short h) {
    float f;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
// exp(x) as exp2(x * log2 e) on the hardware EX2 unit (<= 2^-22 relative), the same
// substitution the DSL kernels and the native attention kernel make.
__device__ __forceinline__ float qg_exp(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x * QG_LOG2E));
    return y;
}
__device__ __forceinline__ float qg_shfl_up1(float v, unsigned delta) {
    float r;
    asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;" : "=f"(r) : "f"(v), "r"(delta));
    return r;
}
__device__ __forceinline__ float qg_shfl_idx(float v, unsigned src) {
    float r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(src));
    return r;
}
__device__ __forceinline__ void qg_ldg2(float &f0, float &f1, const float *p) {
    asm volatile("ld.global.v2.f32 {%0,%1}, [%2];\n" : "=f"(f0), "=f"(f1) : "l"(p));
}
__device__ __forceinline__ void qg_stg2(float *p, float f0, float f1) {
    asm volatile("st.global.v2.f32 [%0], {%1,%2};\n" ::"l"(p), "f"(f0), "f"(f1));
}

// ---- hi/lo split store of one adjacent FP32 pair ---------------------------
// hi = bf16(x) and lo = bf16(x - float(hi)): two BF16 matrices that reproduce one
// FP32 value, which is what makes the 3-MMA product as accurate as the FP32 fma.
__device__ __forceinline__ void qg_split2(unsigned short *hi, unsigned short *lo, float x0, float x1) {
    const unsigned h = qg_bf16x2(x0, x1);
    const float r0 = qg_bf2f((unsigned short) (h & 0xFFFFu));
    const float r1 = qg_bf2f((unsigned short) (h >> 16u));
    const unsigned l = qg_bf16x2(x0 - r0, x1 - r1);
    *reinterpret_cast<unsigned *>(hi) = h;
    *reinterpret_cast<unsigned *>(lo) = l;
}

// ---- fragment loads -------------------------------------------------------
// A operand (m16 x k16) of a [row][col] array, row stride `s`: quadrants
// (rows 0-7 | k 0-7), (rows 8-15 | k 0-7), (rows 0-7 | k 8-15), (rows 8-15 | k 8-15).
__device__ __forceinline__ void qg_ld_a(unsigned (&r)[4], const unsigned short *base,
                                        unsigned s, unsigned r0, unsigned c0, unsigned lane) {
    const unsigned row = r0 + (lane & 7u) + ((lane >> 3u) & 1u) * 8u;
    const unsigned col = c0 + ((lane >> 4u) & 1u) * 8u;
    qg_ldmatrix_x4(r, qg_smem_u32(base + row * s + col));
}
// A operand of a [k][m] array (the operand is the TRANSPOSE of the stored rows):
// quadrant 0/1 differ in m, 2/3 in k.
__device__ __forceinline__ void qg_ld_a_trans(unsigned (&r)[4], const unsigned short *base,
                                              unsigned s, unsigned m0, unsigned k0, unsigned lane) {
    const unsigned row = k0 + (lane & 7u) + ((lane >> 4u) & 1u) * 8u;
    const unsigned col = m0 + ((lane >> 3u) & 1u) * 8u;
    qg_ldmatrix_x4_trans(r, qg_smem_u32(base + row * s + col));
}
// B operand (k16 x n8) of a [n][k] array (the stored rows are the mma's columns).
__device__ __forceinline__ void qg_ld_b_nk(unsigned (&r)[2], const unsigned short *base,
                                           unsigned s, unsigned n0, unsigned k0, unsigned lane) {
    const unsigned row = n0 + (lane & 7u);
    const unsigned col = k0 + ((lane >> 3u) & 1u) * 8u;
    qg_ldmatrix_x2(r, qg_smem_u32(base + row * s + col));
}
// B operand (k16 x n8) of a [k][n] array (rows are the reduction axis already).
__device__ __forceinline__ void qg_ld_b_kn(unsigned (&r)[2], const unsigned short *base,
                                           unsigned s, unsigned n0, unsigned k0, unsigned lane) {
    const unsigned row = k0 + (lane & 15u);
    qg_ldmatrix_x2_trans(r, qg_smem_u32(base + row * s + n0));
}

// 3-MMA hi/lo product: acc += A * B with A and B each carried as BF16 hi + lo.
// al*bh + ah*bl + ah*bh: the two first-order residual terms are kept, only the
// lo*lo product (2^-48 per element) is dropped.
__device__ __forceinline__ void qg_prod3(float (&acc)[4],
                                         const unsigned short *ah, const unsigned short *al, unsigned as,
                                         const unsigned short *bh, const unsigned short *bl, unsigned bs,
                                         unsigned m0, unsigned n0, unsigned k0, unsigned lane, bool b_trans) {
    unsigned a_hi[4], a_lo[4], b_hi[2], b_lo[2];
    qg_ld_a(a_hi, ah, as, m0, k0, lane);
    qg_ld_a(a_lo, al, as, m0, k0, lane);
    if (b_trans) {
        qg_ld_b_kn(b_hi, bh, bs, n0, k0, lane);
        qg_ld_b_kn(b_lo, bl, bs, n0, k0, lane);
    } else {
        qg_ld_b_nk(b_hi, bh, bs, n0, k0, lane);
        qg_ld_b_nk(b_lo, bl, bs, n0, k0, lane);
    }
    qg_mma(acc, a_lo, b_hi);
    qg_mma(acc, a_hi, b_lo);
    qg_mma(acc, a_hi, b_hi);
}

// ---------------------------------------------------------------------------
// kernel
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(QG_BLOCK, QG_BPSM)
qwen_native_gdn(const float *__restrict__ q,
                const float *__restrict__ k,
                const float *__restrict__ conv_out,
                const float *__restrict__ beta,
                const float *__restrict__ g,
                float *__restrict__ state,
                float *__restrict__ out,
                const unsigned int tokens,
                const unsigned int v_heads,
                const unsigned int head_dim,
                const unsigned int qk_heads,
                const unsigned int v_offset) {
    extern __shared__ __align__(16) unsigned char qg_smem[];
    // Shared layout: hi and lo of every tile, then the FP32 lower triangle, the
    // decay prefix and beta. `t_hi/t_lo` is the (state snapshot | solved) union.
    unsigned short *const q_hi = reinterpret_cast<unsigned short *>(qg_smem);
    unsigned short *const q_lo = q_hi + QG_EQ;
    unsigned short *const k_hi = q_lo + QG_EQ;
    unsigned short *const k_lo = k_hi + QG_EQ;
    unsigned short *const p_hi = k_lo + QG_EQ;
    unsigned short *const p_lo = p_hi + QG_ES;
    unsigned short *const i_hi = p_lo + QG_ES;
    unsigned short *const i_lo = i_hi + QG_ES;
    unsigned short *const d_hi = i_lo + QG_ES;
    unsigned short *const d_lo = d_hi + QG_ED;
    unsigned short *const t_hi = d_lo + QG_ED;
    unsigned short *const t_lo = t_hi + QG_ETMAX;
    float *const s_lower = reinterpret_cast<float *>(t_lo + QG_ETMAX);
    float *const s_prefix = s_lower + QG_C * QG_C;
    float *const s_beta = s_prefix + QG_C;

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned gi = lane >> 2u;        // m16 row of this lane's fragment half
    const unsigned tj = (lane & 3u) * 2u;  // n8 column pair of this lane
    // Defensive: the host validates the geometry, so a mismatch here is a
    // programming error; write nothing instead of indexing out of range.
    if (head_dim != QG_D || qk_heads == 0u || v_heads == 0u) { return; }

    const unsigned slice = blockIdx.x % QG_SL;
    const unsigned h = (blockIdx.x / QG_SL) % v_heads;
    const unsigned v0 = slice * QG_V;
    const unsigned qkh = h % qk_heads;
    const unsigned qk_stride = qk_heads * QG_D;
    const unsigned c_stride = v_offset + v_heads * QG_D;
    const size_t s_off = static_cast<size_t>(h) * QG_D * QG_D;
    const size_t v_off = static_cast<size_t>(v_offset) + static_cast<size_t>(h) * QG_D + v0;
    const size_t o_off = static_cast<size_t>(h) * QG_D + v0;

    // FP32 state tile of this warp: QG_PERWARP m16n8 accumulators, rows = the key
    // axis (k), columns = the value slice, i.e. our state[h][k][v] layout directly.
    float st[QG_PERWARP][4];
#pragma unroll
    for (unsigned j = 0u; j < QG_PERWARP; ++j) {
        const unsigned ti = warp + j * QG_WARPS;
        const unsigned r = (ti / (QG_V / 8u)) * 16u;
        const unsigned c = (ti % (QG_V / 8u)) * 8u;
#pragma unroll
        for (unsigned i = 0u; i < 4u; ++i) {
            const unsigned rr = r + gi + ((i >> 1u) << 3u);
            const unsigned cc = c + tj + (i & 1u);
            // + v0: the block owns the value slice [v0, v0+QG_V) of head h.
            st[j][i] = state[s_off + static_cast<size_t>(rr) * QG_D + v0 + cc];
        }
    }

    // Gram/projection warp split (C == 16, V == 32): warps 0-3 own the two Gram
    // matrices, warps 4-7 the Q S0 / K S0 projection, so both fill the barriers.
    // The idle half of each phase gets an EMPTY range (base == the tile count) so
    // the two loops below stay branch free.
#if QG_SPLIT_PROJ
    const unsigned pt_base = (warp >= 4u) ? (warp - 4u) : QG_PTILES;
    const unsigned pt_stride = 4u;
    const unsigned gram_base = (warp < 4u) ? warp : 2u * QG_GTILES;
    const unsigned gram_stride = 4u;
#else
    const unsigned pt_base = warp;
    const unsigned pt_stride = QG_WARPS;
    const unsigned gram_base = warp;
    const unsigned gram_stride = QG_WARPS;
#endif

    for (unsigned t0 = 0u; t0 < tokens; t0 += QG_C) {
        const unsigned valid = (tokens - t0 < QG_C) ? (tokens - t0) : QG_C;
        // ---- stage q and k (rows warp, warp+8, ...) as BF16 hi/lo -------------
#pragma unroll
        for (unsigned j = 0u; j < QG_C / QG_WARPS; ++j) {
            const unsigned t = warp + QG_WARPS * j;
            const unsigned d = 4u * lane;
            float qx0 = 0.f, qx1 = 0.f, qx2 = 0.f, qx3 = 0.f;
            float kx0 = 0.f, kx1 = 0.f, kx2 = 0.f, kx3 = 0.f;
            if (t0 + t < tokens) {
                const size_t row = static_cast<size_t>(t0 + t) * qk_stride + static_cast<size_t>(qkh) * QG_D + d;
                qg_ldg2(qx0, qx1, q + row);
                qg_ldg2(qx2, qx3, q + row + 2u);
                qg_ldg2(kx0, kx1, k + row);
                qg_ldg2(kx2, kx3, k + row + 2u);
            }
            qg_split2(q_hi + t * QG_DP + d, q_lo + t * QG_DP + d, qx0, qx1);
            qg_split2(q_hi + t * QG_DP + d + 2u, q_lo + t * QG_DP + d + 2u, qx2, qx3);
            qg_split2(k_hi + t * QG_DP + d, k_lo + t * QG_DP + d, kx0, kx1);
            qg_split2(k_hi + t * QG_DP + d + 2u, k_lo + t * QG_DP + d + 2u, kx2, kx3);
        }
        // ---- gates: inclusive prefix scan of g over the chunk, beta ----------
        // Padded rows (t >= valid) contribute 0, so prefix[t] == prefix[valid-1]
        // for every tail row and the chunk-end decay below stays exp(prefix[valid-1]).
        if (warp == 0u) {
            float carry = 0.f;
#pragma unroll
            for (unsigned base_ = 0u; base_ < QG_C; base_ += 32u) {
                const unsigned t = base_ + lane;
                float gv = (t < valid) ? g[static_cast<size_t>(t0 + t) * v_heads + h] : 0.f;
                const float bv = (t < valid) ? beta[static_cast<size_t>(t0 + t) * v_heads + h] : 0.f;
#pragma unroll
                for (unsigned off = 1u; off < 32u; off *= 2u) {
                    const float prev = qg_shfl_up1(gv, off);
                    if (lane >= off) { gv += prev; }
                }
                gv += carry;
                if (t < QG_C) {
                    s_prefix[t] = gv;
                    s_beta[t] = bv;
                }
                carry = qg_shfl_idx(gv, 31u);
            }
        }
        // ---- FP32 state -> shared snapshot (hi/lo) --------------------------
#pragma unroll
        for (unsigned j = 0u; j < QG_PERWARP; ++j) {
            const unsigned ti = warp + j * QG_WARPS;
            const unsigned r = (ti / (QG_V / 8u)) * 16u;
            const unsigned c = (ti % (QG_V / 8u)) * 8u;
#pragma unroll
            for (unsigned i = 0u; i < 4u; i += 2u) {
                const unsigned rr = r + gi + (i >> 1u) * 8u;
                const unsigned cc = c + tj;
                qg_split2(t_hi + rr * QG_VP + cc, t_lo + rr * QG_VP + cc, st[j][i], st[j][i + 1u]);
            }
        }
        __syncthreads();

        float bout[QG_PPW][4];

        // ---- Q S0 and K S0 (this warp's projection tiles) --------------------
        auto project = [&]() {
            for (unsigned ti = pt_base, j = 0u; ti < QG_PTILES; ti += pt_stride, ++j) {
                const unsigned r = (ti / (QG_V / 8u)) * 16u;
                const unsigned c = (ti % (QG_V / 8u)) * 8u;
                float qs[4] = {0.f, 0.f, 0.f, 0.f};
                float ks[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (unsigned kb = 0u; kb < QG_D; kb += 16u) {
                    qg_prod3(qs, q_hi, q_lo, QG_DP, t_hi, t_lo, QG_VP, r, c, kb, lane, true);
                    qg_prod3(ks, k_hi, k_lo, QG_DP, t_hi, t_lo, QG_VP, r, c, kb, lane, true);
                }
                // delta = beta * (v - decay * K S0); base output = decay * Q S0
                const unsigned t_lo_row = r + gi;
                const unsigned t_hi_row = t_lo_row + 8u;
                float v0a = 0.f, v0b = 0.f, v1a = 0.f, v1b = 0.f;
                if (t_lo_row < valid) {
                    qg_ldg2(v0a, v0b, conv_out + static_cast<size_t>(t0 + t_lo_row) * c_stride + v_off + c + tj);
                }
                if (t_hi_row < valid) {
                    qg_ldg2(v1a, v1b, conv_out + static_cast<size_t>(t0 + t_hi_row) * c_stride + v_off + c + tj);
                }
#pragma unroll
                for (unsigned i = 0u; i < 4u; i += 2u) {
                    const unsigned row = r + gi + (i >> 1u) * 8u;
                    const float vv0 = (i == 0u) ? v0a : v1a;
                    const float vv1 = (i == 0u) ? v0b : v1b;
                    // Both columns of the pair belong to the SAME token row, so the
                    // decay factor and beta are shared.
                    const float dt = qg_exp(s_prefix[row]);
                    const float bs = s_beta[row];
                    bout[j][i] = dt * qs[i];
                    bout[j][i + 1u] = dt * qs[i + 1u];
                    const float e0 = bs * (vv0 - dt * ks[i]);
                    const float e1 = bs * (vv1 - dt * ks[i + 1u]);
                    qg_split2(d_hi + row * QG_VP + c + tj, d_lo + row * QG_VP + c + tj, e0, e1);
                }
            }
        };
        // ---- Gram: lower = beta * strict_tril(K K^T * decay), P = tril(Q K^T) ---
        auto gram = [&]() {
            for (unsigned ti = gram_base; ti < 2u * QG_GTILES; ti += gram_stride) {
                const bool is_gram = ti < QG_GTILES;
                const unsigned ti2 = is_gram ? ti : ti - QG_GTILES;
                const unsigned r = (ti2 / (QG_C / 8u)) * 16u;
                const unsigned c = (ti2 % (QG_C / 8u)) * 8u;
                float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (unsigned kb = 0u; kb < QG_D; kb += 16u) {
                    if (is_gram) {
                        qg_prod3(x, k_hi, k_lo, QG_DP, k_hi, k_lo, QG_DP, r, c, kb, lane, false);
                    } else {
                        qg_prod3(x, q_hi, q_lo, QG_DP, k_hi, k_lo, QG_DP, r, c, kb, lane, false);
                    }
                }
#pragma unroll
                for (unsigned i = 0u; i < 4u; i += 2u) {
                    const unsigned rr = r + gi + (i >> 1u) * 8u;
                    const unsigned cc = c + tj;
                    float val0 = 0.f, val1 = 0.f;
                    if (rr < valid) {
                        if (cc <= rr) { val0 = x[i] * qg_exp(s_prefix[rr] - s_prefix[cc]); }
                        if (cc + 1u <= rr) { val1 = x[i + 1u] * qg_exp(s_prefix[rr] - s_prefix[cc + 1u]); }
                    }
                    if (is_gram) {
                        // Stored for EVERY strict-lower pair, including the padded
                        // rows of a ragged tail (where val is 0): the forward
                        // substitution reads a whole row of s_lower, so a stale entry
                        // from the previous chunk must be impossible.
                        if (cc < rr) { s_lower[rr * QG_C + cc] = val0 * s_beta[rr]; }
                        if (cc + 1u < rr) { s_lower[rr * QG_C + cc + 1u] = val1 * s_beta[rr]; }
                    } else {
                        qg_split2(p_hi + rr * QG_CP + cc, p_lo + rr * QG_CP + cc, val0, val1);
                    }
                }
            }
        };
#if QG_SPLIT_PROJ
        gram();
        project();
#else
        gram();
        project();
#endif
        __syncthreads();

        // ---- inverse = (I + lower)^-1 by forward substitution ----------------
        for (unsigned row = warp; row < QG_C; row += QG_WARPS) {
            float x[QG_XN];
#pragma unroll
            // Row `row` of (I + lower)^-1 = e_row - sum_{pivot < row} lower[row][pivot]
            // * (row `pivot` of the inverse), eliminated from the LAST pivot down so
            // x[pivot] is already final when it is used. Padded rows (>= valid) are
            // the identity row because s_lower holds zeros there.
            for (unsigned j = 0u; j < QG_XN; ++j) {
                const unsigned col = lane + 32u * j;
                x[j] = (col == row) ? 1.f : (col < row ? -s_lower[row * QG_C + col] : 0.f);
            }
            for (int pivot = static_cast<int>(row) - 1; pivot > 0; --pivot) {
                const float xp = qg_shfl_idx(x[static_cast<unsigned>(pivot) / 32u],
                                             static_cast<unsigned>(pivot) % 32u);
#pragma unroll
                for (unsigned j = 0u; j < QG_XN; ++j) {
                    const unsigned col = lane + 32u * j;
                    if (static_cast<int>(col) < pivot) {
                        x[j] -= xp * s_lower[static_cast<unsigned>(pivot) * QG_C + col];
                    }
                }
            }
#pragma unroll
            for (unsigned j = 0u; j < QG_XN; ++j) {
                const unsigned col = lane + 32u * j;
                if (col < QG_C) {
                    const unsigned idx = row * QG_CP + col;
                    i_hi[idx] = (unsigned short) (qg_bf16x2(x[j], 0.f) & 0xFFFFu);
                    const float hi = qg_bf2f(i_hi[idx]);
                    i_lo[idx] = (unsigned short) (qg_bf16x2(x[j] - hi, 0.f) & 0xFFFFu);
                }
            }
        }
        __syncthreads();

        // ---- solved = inverse * delta ---------------------------------------
        for (unsigned ti = warp; ti < QG_PTILES; ti += QG_WARPS) {
            const unsigned r = (ti / (QG_V / 8u)) * 16u;
            const unsigned c = (ti % (QG_V / 8u)) * 8u;
            float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (unsigned kb = 0u; kb < QG_C; kb += 16u) {
                qg_prod3(x, i_hi, i_lo, QG_CP, d_hi, d_lo, QG_VP, r, c, kb, lane, true);
            }
#pragma unroll
            for (unsigned i = 0u; i < 4u; i += 2u) {
                const unsigned rr = r + gi + (i >> 1u) * 8u;
                const unsigned cc = c + tj;
                qg_split2(t_hi + rr * QG_VP + cc, t_lo + rr * QG_VP + cc, x[i], x[i + 1u]);
            }
        }
        __syncthreads();

        // ---- out = base output + P * solved ---------------------------------
        for (unsigned ti = pt_base, j = 0u; ti < QG_PTILES; ti += pt_stride, ++j) {
            const unsigned r = (ti / (QG_V / 8u)) * 16u;
            const unsigned c = (ti % (QG_V / 8u)) * 8u;
            float x[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (unsigned kb = 0u; kb < QG_C; kb += 16u) {
                qg_prod3(x, p_hi, p_lo, QG_CP, t_hi, t_lo, QG_VP, r, c, kb, lane, true);
            }
#pragma unroll
            for (unsigned i = 0u; i < 4u; i += 2u) {
                const unsigned row = r + gi + (i >> 1u) * 8u;
                const unsigned cc = c + tj;
                if (row < valid) {
                    float *dst = out + static_cast<size_t>(t0 + row) * v_heads * QG_D + o_off + cc;
                    qg_stg2(dst, bout[j][i] + x[i], bout[j][i + 1u] + x[i + 1u]);
                }
            }
        }
        // ---- delta <- solved * exp(prefix[valid-1] - prefix[t]) --------------
        // (the state update wants solved re-decayed to the chunk end; the shared
        // delta tile is free again because `solved = inverse * delta` is done)
        {
            const unsigned last = valid - 1u;
            const unsigned pairs = QG_C * QG_V / 2u;
            for (unsigned idx2 = tid; idx2 < pairs; idx2 += QG_BLOCK) {
                const unsigned t = (idx2 * 2u) / QG_V;
                const unsigned v = (idx2 * 2u) % QG_V;
                const unsigned idx = t * QG_VP + v;
                const float w = qg_exp(s_prefix[last] - s_prefix[t]);
                const float x0 = qg_bf2f(t_hi[idx]) + qg_bf2f(t_lo[idx]);
                const float x1 = qg_bf2f(t_hi[idx + 1u]) + qg_bf2f(t_lo[idx + 1u]);
                qg_split2(d_hi + idx, d_lo + idx, x0 * w, x1 * w);
            }
        }
        __syncthreads();

        // ---- S1 = exp(prefix[valid-1]) * S0 + K^T delta ----------------------
        {
            const float decay = qg_exp(s_prefix[valid - 1u]);
#pragma unroll
            for (unsigned j = 0u; j < QG_PERWARP; ++j) {
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i) { st[j][i] *= decay; }
                const unsigned ti = warp + j * QG_WARPS;
                const unsigned r = (ti / (QG_V / 8u)) * 16u;
                const unsigned c = (ti % (QG_V / 8u)) * 8u;
#pragma unroll
                for (unsigned kb = 0u; kb < QG_C; kb += 16u) {
                    unsigned a_hi[4], a_lo[4], b_hi[2], b_lo[2];
                    qg_ld_a_trans(a_hi, k_hi, QG_DP, r, kb, lane);
                    qg_ld_a_trans(a_lo, k_lo, QG_DP, r, kb, lane);
                    qg_ld_b_kn(b_hi, d_hi, QG_VP, c, kb, lane);
                    qg_ld_b_kn(b_lo, d_lo, QG_VP, c, kb, lane);
                    qg_mma(st[j], a_lo, b_hi);
                    qg_mma(st[j], a_hi, b_lo);
                    qg_mma(st[j], a_hi, b_hi);
                }
            }
        }
        __syncthreads();
    }

    // ---- write the state back (in place) ------------------------------------
#pragma unroll
    for (unsigned j = 0u; j < QG_PERWARP; ++j) {
        const unsigned ti = warp + j * QG_WARPS;
        const unsigned r = (ti / (QG_V / 8u)) * 16u;
        const unsigned c = (ti % (QG_V / 8u)) * 8u;
#pragma unroll
        for (unsigned i = 0u; i < 4u; i += 2u) {
            const unsigned rr = r + gi + ((i >> 1u) << 3u);
            const unsigned cc = c + tj;
            qg_stg2(state + s_off + static_cast<size_t>(rr) * QG_D + v0 + cc, st[j][i], st[j][i + 1u]);
        }
    }
}
)QNGDN";

}// namespace luisa::inference::dsl

#endif// QWEN_NATIVE_GDN_KERNEL_H

#include "inference/common/compat.h"
