// CUDA C++ source template of the Qwen3.5-4B causal GQA PREFILL ATTENTION
// (opt_plan/09 N1b + plan.md P1-1, FlashAttention-2 style). Compiled at run time by
// `NativeShaderExt` (`NativeShaderLanguage::CUDA_NVRTC`) on the CUDA backend; no
// other backend has this route, and nothing here is part of the DSL/AST pipeline.
//
// Contract of the kernel (identical to `make_qwen35_attn_prefill_tiled_kernel` and
// to the reference `make_qwen_attn_prefill_kernel`):
//   q        : [tokens, q_heads, head_dim]   FP32 queries
//   gate     : [tokens, q_heads, head_dim]   FP32 sigmoid output gate
//   k_cache  : [capacity, kv_heads, head_dim] FP32 keys of the paged KV cache
//   v_cache  : [capacity, kv_heads, head_dim] FP32 values
//   out      : [tokens, q_heads, head_dim]   FP32 out, row-major
//   tokens, scale, pos0, kv_len, capacity : runtime geometry
// Query row t sits at absolute position pos0 + t and attends keys
// [0, min(pos0 + t, kv_len - 1)], i.e. the same causal window the DSL kernels use.
// Rows >= tokens, keys >= kv_len and kv_len > capacity are defensive bounds, not
// program invariants: the kernel zero-fills the smem tile and masks per score, so
// a ragged tail or a clamped length can never read stale shared memory.
//
// ALGORITHM (FlashAttention-2, one pass, no S x S materialization)
//   One 256-thread block per (16-token query tile, kv head). The 8 warps are the
//   2 x 4 GQA pack: warp w owns q head `kv_head*4 + (w >> 1)` and head-dim half
//   `(w & 1) * 128`, so every K/V tile staged by the block serves all 4 q heads
//   (the 4:1 GQA dedup) and the FP32 output accumulator of a warp is
//   [16 rows x 128 channels] = 64 registers per lane, which is what makes
//   head_dim = 256 fit a hand-written mma kernel at all.
//   Per KV tile (32 keys): smem K/V tiles are loaded as FP32 from the cache,
//   rounded to BF16 through registers (`cvt.rn.bf16.f32`) and stored to shared
//   memory as BF16 rows; the QK^T partial each warp can see (its 128-deep half)
//   goes through `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, is
//   exchanged with its sister warp through the shared score buffer, summed,
//   scaled and causally masked, then the FP32 online softmax (running max /
//   running sum / one accumulator rescale per tile) produces the BF16 P fragments
//   in the mma A layout and P.V runs in the same accumulators.
//
// SHARED MEMORY AND PIPELINING (plan.md P1-1, measured on the reference box)
//   * The tile lives in DYNAMIC shared memory (`extern __shared__`), requested
//     through `NativeShaderCompileInfo::dynamic_shared_memory_bytes` and opted into
//     at `load()` (`cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)`). The 48 KiB
//     static ceiling of the previous realization is what blocked every pipelining
//     option below; the sm_89/sm_90 opt-in limit is 99/227 KiB.
//   * K/V tiles are DOUBLE BUFFERED (`QN_STAGES` slots). The staging of tile i+1 is
//     issued into registers at the TOP of iteration i (before the QK^T), and stored
//     into the slot the previous iteration already finished reading, so the global
//     latency is covered by QK^T + softmax + P.V instead of by P.V alone.
//   * The score exchange is a true two-way publish: BOTH halves write their own
//     QK^T partial into their own score slot in parallel, ONE barrier, then each
//     half reads the sister partial and adds it to the partial it still holds in
//     registers. The previous realization ran half 1 publish -> barrier -> half 0
//     sum/mask/publish -> barrier -> both read, i.e. two barriers and one extra
//     shared round trip.
//   * Together with double buffering this leaves TWO `__syncthreads()` per tile
//     instead of four: one after the score publish, one after the P.V reads. A
//     SINGLE-slot pipeline reaches the same two barriers by splitting the store:
//     the next K tile goes in right after the score barrier (the QK^T reads are
//     done) and the next V tile right after the tile barrier (the P.V reads are
//     done), so each half of the stage waits only for the gemm that reads it.
//     MEASURED: the single-slot pipeline at kv_tile = 64 (2 barriers per 64 keys,
//     98.5 KiB) is the fastest configuration on the reference box.
//   * K and V fragments are loaded with `ldmatrix.x4` (two mma operands per
//     instruction: keys n and n+8 for K, channels c and c+8 for V), which halves
//     the shared-memory instruction count of the previous `x2` realization.
//
// NUMERICS (documented, not hidden)
//   * Q and K are rounded FP32 -> BF16 once per block (each element is rounded
//     identically for every key tile, so the score is a deterministic function of
//     the BF16 operands), and the QK^T as well as P.V accumulations are FP32.
//   * The two QK^T partials of a score are summed in FP32 in REGISTERS (the sister
//     half is published as the raw FP32 partial), so the double-buffered exchange
//     is bit-identical to the previous two-barrier exchange.
//   * P = exp2((S - m) * log2 e) is computed in FP32 and rounded to BF16 for the
//     P.V mma (the shared-memory P is the mma operand, exactly like FlashAttention
//     stores P in half precision); the online-softmax denominator and the running
//     max stay FP32.
//   * exp() is `ex2.approx.f32` (<= 2^-22 relative), the same exp2 substitution
//     the DSL tiled kernel makes.
//   * Therefore this path is NOT bit-comparable with the FP32 DSL tiled kernel:
//     see docs/examples/example_qwen.md for the measured deviation (relative RMS
//     vs the FP32 reference and vs ref_qwen_attn_prefill) and the tolerance the
//     differential test enforces.
#ifndef QWEN_NATIVE_ATTN_KERNEL_H
#define QWEN_NATIVE_ATTN_KERNEL_H

namespace luisa::inference::dsl {

// `@NAME@` tokens are replaced by qwen_native_attn_cuda_source() (host) and by the
// standalone nvcc harness. Keep this a raw literal: the engine hands it to NVRTC
// verbatim after substitution.
inline constexpr char qwen_native_attn_cuda_template[] = R"QNATTN(
// Qwen3.5-4B causal GQA prefill attention, BF16 tensor cores (FlashAttention-2).
// GENERATED from src/qwen/qwen/native_attn_kernel.h - do not edit.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "qwen native prefill attention needs sm_80 or newer: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
#endif

#define QN_HD @HD@
#define QN_QH @QHEADS@
#define QN_KVH @KVHEADS@
#define QN_GQA @GQA@
#define QN_QT @QTILE@
#define QN_KT @KVTILE@
#define QN_WARPS @WARPS@
#define QN_BLOCK @BLOCK@
// K/V slots of the pipeline: 2 = the next tile is staged into the slot the
// previous iteration finished reading (one barrier per slot hand-over).
#define QN_STAGES @STAGES@
// Head-dim columns one warp owns (the other half belongs to its sister warp).
#define QN_HALF (QN_HD / 2)
// Shared K/V row stride in bf16 elements: one 256-element row plus 8 elements
// (16 B) of padding. The padding keeps every row start 16-byte aligned for
// ldmatrix AND spreads eight consecutive rows over eight distinct bank groups.
#define QN_HSTRIDE (QN_HD + 8)
// Shared score row stride in floats (one key row + 1 float of padding so
// consecutive rows land on different banks).
#define QN_SSTRIDE (QN_KT + 1)
// bf16 elements of one K/V slot (one [QN_KT][QN_HD] BF16 tile).
#define QN_KVWORDS (QN_KT * (QN_HSTRIDE / 2))
// k steps of the QK^T gemm inside one warp's 128-deep half.
#define QN_KSTEPS (QN_HALF / 16)
// n8 fragments (keys) of the QK^T gemm and (channels) of the P.V gemm.
#define QN_NQK (QN_KT / 8)
#define QN_KPV (QN_KT / 16)
#define QN_NPV (QN_HALF / 8)
// Global row strides: [tokens, q_heads, hd] for q/gate/out, [capacity, kv_heads,
// hd] for the cache. Both are compile-time here, like the DSL tiled kernel.
#define QN_QSTRIDE (QN_QH * QN_HD)
#define QN_KVGSTRIDE (QN_KVH * QN_HD)
// FP32 score sentinel of a masked (row, key) pair. Finite on purpose: the online
// softmax must not see inf * 0 or inf - inf, and two halves of a masked score sum
// to -2e30, which still underflows exp2 to zero.
#define QN_FLOOR (-1.0e30f)
#define QN_LOG2E 1.4426950408889634f
// Threshold past which sigmoid(x) is evaluated as 1 / (1 + exp(-x)) in FP32.
#define QN_NEG_INF (-3.0e38f)

static_assert(QN_HD == 256, "this realization is the head_dim 256 model geometry");
static_assert(QN_GQA == 4 && QN_WARPS == 2 * QN_GQA, "one 2-warp pair per q head of a kv head");
static_assert(QN_HD % 32 == 0 && QN_HALF % 16 == 0, "the head-dim half must tile the m16n8k16 k steps");
static_assert(QN_KT % 16 == 0 && QN_KT % 8 == 0, "the key tile tiles both gemms");
static_assert(QN_BLOCK == QN_WARPS * 32, "one 32-lane warp per (q head, head-dim half)");
static_assert(QN_HSTRIDE % 8 == 0, "ldmatrix rows must stay 16-byte aligned");
static_assert(QN_QT == 16, "the query tile is one m16 fragment per warp");
static_assert(QN_STAGES == 1 || QN_STAGES == 2, "the K/V pipeline has one or two slots");

// ---------------------------------------------------------------------------
// PTX helpers (no CUDA headers: NVRTC compiles this translation unit standalone)
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned qn_smem_u32(const void *ptr) {
    unsigned addr;
    asm("{\n\t"
        ".reg .u64 qn_smem_ptr;\n\t"
        "cvta.to.shared.u64 qn_smem_ptr, %1;\n\t"
        "cvt.u32.u64 %0, qn_smem_ptr;\n\t"
        "}"
        : "=r"(addr)
        : "l"(ptr));
    return addr;
}

__device__ __forceinline__ void qn_ldg4(float &f0, float &f1, float &f2, float &f3,
                                        const float *p) {
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
                 : "l"(p));
}

__device__ __forceinline__ void qn_ldg2(float &f0, float &f1, const float *p) {
    asm volatile("ld.global.v2.f32 {%0,%1}, [%2];\n" : "=f"(f0), "=f"(f1) : "l"(p));
}

__device__ __forceinline__ void qn_stg2(float *p, float f0, float f1) {
    asm volatile("st.global.v2.f32 [%0], {%1,%2};\n" ::"l"(p), "f"(f0), "f"(f1));
}

// Two FP32 values rounded to BF16 and packed into one 32-bit word (lo in the low
// half, hi in the high half). sm_80 has a single instruction for this pair
// (`cvt.rn.bf16x2.f32`, one quarter-rate op instead of two converts plus a shift
// and an or), which matters because the K/V staging runs it four times per 16 B
// chunk on the critical staging path.
__device__ __forceinline__ unsigned qn_bf16x2(float lo, float hi) {
    unsigned packed;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed;
}

// exp2 with the hardware EX2 unit (<= 2^-22 relative error).
__device__ __forceinline__ float qn_ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// ---- 1 / (1 + exp(-x)) with the same exp2 substitution ---------------------
__device__ __forceinline__ float qn_sigmoid(float x) {
    return 1.0f / (1.0f + qn_ex2(-x * QN_LOG2E));
}

__device__ __forceinline__ float qn_max2(float a, float b) { return a > b ? a : b; }

// Butterfly reduction inside a 4-lane quad (the 4 lanes that share one m16 row).
__device__ __forceinline__ float qn_quad_max(float v) {
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    v = qn_max2(v, t);
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    return qn_max2(v, t);
}

__device__ __forceinline__ float qn_quad_sum(float v) {
    float t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    v = v + t;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(t) : "f"(v));
    return v + t;
}

// Two 8x8 B-operand fragments of the QK^T gemm (keys 0-7, keys 8-15) in one
// shared-memory instruction: the four matrices are (keys 0-7 | c), (keys 0-7 |
// c+8), (keys 8-15 | c), (keys 8-15 | c+8), which is exactly the (b0,b1) pair of
// the two consecutive n8 score fragments.
__device__ __forceinline__ void qn_ldmatrix_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Same for the P.V gemm, whose B operand is [key][channel] read along the key
// axis: the four matrices are (keys 0-15 | c..c+7) and (keys 0-15 | c+8..c+15).
__device__ __forceinline__ void qn_ldmatrix_x4_trans(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// D += A * B with A[16,16] row-major, B[16,8] col-major, FP32 accumulate.
__device__ __forceinline__ void qn_mma(float (&d)[4], const unsigned (&a)[4],
                                       const unsigned *b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---------------------------------------------------------------------------
// staging
// ---------------------------------------------------------------------------
// K/V of one kv head, keys [k0, k0+QN_KT), are contiguous 256-float rows. They are
// read as FP32 float4 (16 B, fully coalesced), rounded to BF16 in registers and
// written to the shared bf16 tile as two 32-bit words (8 B) per chunk. Out of
// range keys (the ragged tail of the causal window, or a defensive clamp) are
// zero-filled: the score mask drops them anyway, so no lane can ever observe stale
// shared memory.
__device__ __forceinline__ void qn_load_kv(unsigned (&kreg)[2 * (QN_KT * QN_HD) / (4 * QN_BLOCK)],
                                           unsigned (&vreg)[2 * (QN_KT * QN_HD) / (4 * QN_BLOCK)],
                                           const float *__restrict__ k_cache,
                                           const float *__restrict__ v_cache,
                                           unsigned tid, unsigned kv_head, unsigned k0,
                                           unsigned key_end) {
    constexpr unsigned chunks = QN_HD / 4;// float4 chunks of one key row
    constexpr unsigned steps = (QN_KT * QN_HD) / (4u * QN_BLOCK);
#pragma unroll
    for (unsigned s = 0u; s < steps; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / chunks;
        const unsigned hd = (c % chunks) * 4u;
        const unsigned key = k0 + r;
        float f[4];
        if (key < key_end) {
            const size_t base = (size_t)key * QN_KVGSTRIDE + kv_head * QN_HD + hd;
            qn_ldg4(f[0], f[1], f[2], f[3], k_cache + base);
            kreg[2u * s] = qn_bf16x2(f[0], f[1]);
            kreg[2u * s + 1u] = qn_bf16x2(f[2], f[3]);
            qn_ldg4(f[0], f[1], f[2], f[3], v_cache + base);
            vreg[2u * s] = qn_bf16x2(f[0], f[1]);
            vreg[2u * s + 1u] = qn_bf16x2(f[2], f[3]);
        } else {
            kreg[2u * s] = 0u;
            kreg[2u * s + 1u] = 0u;
            vreg[2u * s] = 0u;
            vreg[2u * s + 1u] = 0u;
        }
    }
}

// The K and V stores are SEPARATE on purpose. Within one iteration the K tile is
// only read by the QK^T and the V tile only by the P.V, so a single-slot pipeline
// can store the next K right after the score barrier (the QK^T reads are done) and
// the next V right after the tile barrier (the P.V reads are done). That is what
// keeps the single-slot pipeline at TWO barriers per tile instead of three.
__device__ __forceinline__ void qn_store_k(unsigned *sK,
                                           const unsigned (&kreg)[2 * (QN_KT * QN_HD) / (4 * QN_BLOCK)],
                                           unsigned tid) {
    constexpr unsigned chunks = QN_HD / 4;
    constexpr unsigned steps = (QN_KT * QN_HD) / (4u * QN_BLOCK);
#pragma unroll
    for (unsigned s = 0u; s < steps; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / chunks;
        const unsigned hd = (c % chunks) * 4u;
        unsigned *dst = sK + r * (QN_HSTRIDE / 2) + (hd >> 1);
        dst[0] = kreg[2u * s];
        dst[1] = kreg[2u * s + 1u];
    }
}

__device__ __forceinline__ void qn_store_v(unsigned *sV,
                                           const unsigned (&vreg)[2 * (QN_KT * QN_HD) / (4 * QN_BLOCK)],
                                           unsigned tid) {
    constexpr unsigned chunks = QN_HD / 4;
    constexpr unsigned steps = (QN_KT * QN_HD) / (4u * QN_BLOCK);
#pragma unroll
    for (unsigned s = 0u; s < steps; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / chunks;
        const unsigned hd = (c % chunks) * 4u;
        unsigned *dst = sV + r * (QN_HSTRIDE / 2) + (hd >> 1);
        dst[0] = vreg[2u * s];
        dst[1] = vreg[2u * s + 1u];
    }
}

// Q fragment cache: one m16k16 A fragment per k step of the warp's 128-deep half,
// read straight from the FP32 q buffer in the mma A layout (a0/a1 = the two row
// halves at k, a2/a3 = the same rows at k + 8) and rounded to BF16 once.
__device__ __forceinline__ void qn_load_q(unsigned (&qf)[QN_KSTEPS][4],
                                          const float *__restrict__ q,
                                          unsigned lane, unsigned row0, unsigned q_head,
                                          unsigned half, unsigned tokens) {
    const unsigned g = lane >> 2u;
    const unsigned t = lane & 3u;
    const unsigned r_lo = row0 + g;
    const unsigned r_hi = r_lo + 8u;
    const bool ok_lo = r_lo < tokens;
    const bool ok_hi = r_hi < tokens;
    const float *qlo = q + (size_t)r_lo * QN_QSTRIDE + q_head * QN_HD;
    const float *qhi = q + (size_t)r_hi * QN_QSTRIDE + q_head * QN_HD;
#pragma unroll
    for (unsigned s = 0u; s < QN_KSTEPS; ++s) {
        const unsigned hd = half * QN_HALF + s * 16u + 2u * t;
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        if (ok_lo) {
            qn_ldg2(x0, x1, qlo + hd);
            qn_ldg2(x2, x3, qlo + hd + 8u);
        }
        if (ok_hi) {
            qn_ldg2(y0, y1, qhi + hd);
            qn_ldg2(y2, y3, qhi + hd + 8u);
        }
        qf[s][0] = qn_bf16x2(x0, x1);
        qf[s][1] = qn_bf16x2(y0, y1);
        qf[s][2] = qn_bf16x2(x2, x3);
        qf[s][3] = qn_bf16x2(y2, y3);
    }
}

// ---------------------------------------------------------------------------
// kernel
// ---------------------------------------------------------------------------
// Shared memory (dynamic, requested by the host as
// NativeShaderCompileInfo::dynamic_shared_memory_bytes):
//   sK[QN_STAGES][QN_KT][QN_HSTRIDE] bf16   K slots of the pipeline
//   sV[QN_STAGES][QN_KT][QN_HSTRIDE] bf16   V slots of the pipeline
//   sS[2][QN_GQA][QN_QT][QN_SSTRIDE] float  per-half QK^T partials of the 4 q
//                                           heads (both halves publish, one
//                                           barrier, each half adds the sister
//                                           partial it reads back)
extern "C" __global__ void __launch_bounds__(QN_BLOCK, 1)
qwen_native_attn(const float *__restrict__ q,
                 const float *__restrict__ gate,
                 const float *__restrict__ k_cache,
                 const float *__restrict__ v_cache,
                 float *__restrict__ out,
                 const unsigned int tokens,
                 const float scale,
                 const unsigned int pos0,
                 const unsigned int kv_len,
                 const unsigned int capacity) {
    extern __shared__ unsigned qn_smem[];
    unsigned *const qn_sK = qn_smem;
    unsigned *const qn_sV = qn_sK + QN_STAGES * QN_KVWORDS;
    float *const qn_sS = reinterpret_cast<float *>(qn_sV + QN_STAGES * QN_KVWORDS);

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned g = lane >> 2u;
    const unsigned t = lane & 3u;
    const unsigned qh_local = warp >> 1u;
    const unsigned half = warp & 1u;
    const unsigned kv_head = blockIdx.y;
    const unsigned q_head = kv_head * QN_GQA + qh_local;
    const unsigned row0 = blockIdx.x * QN_QT;
    if (row0 >= tokens) { return; }// whole block out of range: uniform exit

    // Causal window of this tile (identical to the DSL tiled kernel): the last row
    // of the tile needs every key <= pos0 + row_last, and neither kv_len nor the
    // cache capacity may be exceeded.
    const unsigned n_keys = kv_len < capacity ? kv_len : capacity;
    const unsigned row_last = (row0 + QN_QT - 1u) < tokens ? (row0 + QN_QT - 1u) : (tokens - 1u);
    const unsigned key_end = (pos0 + row_last + 1u) < n_keys ? (pos0 + row_last + 1u) : n_keys;

    const unsigned row_lo = row0 + g;
    const unsigned row_hi = row_lo + 8u;
    const unsigned lim_lo = pos0 + row_lo;
    const unsigned lim_hi = pos0 + row_hi;

    // Register state: the warp's [16 x 128] FP32 output accumulator, the running
    // online-softmax statistics per row half, and the BF16 Q fragments.
    float acc[QN_NPV][4];
    float run_m[2];
    float run_l[2];
    unsigned qf[QN_KSTEPS][4];
    unsigned kreg[2 * (QN_KT * QN_HD) / (4 * QN_BLOCK)];
    unsigned vreg[2 * (QN_KT * QN_HD) / (4 * QN_BLOCK)];
#pragma unroll
    for (unsigned i = 0u; i < QN_NPV; ++i) {
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) { acc[i][j] = 0.0f; }
    }
    run_m[0] = QN_FLOOR;
    run_m[1] = QN_FLOOR;
    run_l[0] = 0.0f;
    run_l[1] = 0.0f;
    qn_load_q(qf, q, lane, row0, q_head, half, tokens);

    // This warp's own score slot and the sister's, inside the per-half layout.
    float *const qn_mine = qn_sS + (half * (QN_GQA * QN_QT) + qh_local * QN_QT) * QN_SSTRIDE;
    float *const qn_sister = qn_sS + ((half ^ 1u) * (QN_GQA * QN_QT) + qh_local * QN_QT) * QN_SSTRIDE;

    // Prologue: stage the first K/V tile into slot 0.
    qn_load_kv(kreg, vreg, k_cache, v_cache, tid, kv_head, 0u, key_end);
    qn_store_k(qn_sK, kreg, tid);
    qn_store_v(qn_sV, vreg, tid);
    __syncthreads();

    unsigned stage = 0u;
    for (unsigned k0 = 0u; k0 < key_end; k0 += QN_KT) {
        const unsigned next_k0 = k0 + QN_KT;
        const bool more = next_k0 < key_end;
        const unsigned *const curK = qn_sK + stage * QN_KVWORDS;
        const unsigned *const curV = qn_sV + stage * QN_KVWORDS;
        // Issue the staging of the NEXT tile at the top of the iteration, so its
        // global latency is covered by this tile's QK^T + softmax + P.V.
        if (more) {
            qn_load_kv(kreg, vreg, k_cache, v_cache, tid, kv_head, next_k0, key_end);
        }

        // ---- QK^T: the warp's 128-deep half of the score -------------------
        float sc[QN_NQK][4];
#pragma unroll
        for (unsigned j = 0u; j < QN_NQK; ++j) {
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i) { sc[j][i] = 0.0f; }
        }
        // K B-fragment rows are the 8 keys of one n8 fragment; the x4 load covers
        // keys n and n+8 of the same 16-wide k step in one instruction, and the
        // whole read is offset by the warp's head-dim half (`half * 128`).
        // Missing that half term makes both warps of a pair read the SAME 128
        // shortcut of K while their Q fragments live in different halves, which
        // silently doubles every score contribution of the second half.
        const unsigned krow = ((lane & 7u) + ((lane >> 4u) & 1u) * 8u) * (QN_HSTRIDE / 2);
        const unsigned kch = ((lane >> 3u) & 1u) * 4u;
        const unsigned kbase = qn_smem_u32(curK) + (krow + kch + half * (QN_HALF / 2u)) * 4u;
#pragma unroll
        for (unsigned s = 0u; s < QN_KSTEPS; ++s) {
            const unsigned koff = kbase + (s * 16u) * 2u;
#pragma unroll
            for (unsigned j = 0u; j < QN_NQK; j += 2u) {
                unsigned bf[4];
                qn_ldmatrix_x4(bf, koff + j * (8u * (QN_HSTRIDE / 2) * 4u));
                qn_mma(sc[j], qf[s], &bf[0]);
                qn_mma(sc[j + 1u], qf[s], &bf[2]);
            }
        }

        // ---- score exchange: one barrier -----------------------------------
        // BOTH halves publish their own FP32 partial (each lane still holds its
        // own in `sc`), one barrier, then each half adds the sister partial it
        // reads back. The sum happens in registers and keeps the FP32 order
        // "own + sister", which is bit-identical to the previous two-barrier
        // publish/sum/publish scheme.
#pragma unroll
        for (unsigned j = 0u; j < QN_NQK; ++j) {
            float *dst = qn_mine + g * QN_SSTRIDE + j * 8u + 2u * t;
            dst[0] = sc[j][0];
            dst[1] = sc[j][1];
            dst = qn_mine + (g + 8u) * QN_SSTRIDE + j * 8u + 2u * t;
            dst[0] = sc[j][2];
            dst[1] = sc[j][3];
        }
        __syncthreads();// (A) every half published; the sister partial is readable
#if QN_STAGES == 1
        // Single-slot pipeline: every warp's QK^T reads of the K tile are done
        // (they precede barrier A), so the next K tile can go straight in. Its
        // readers (the next iteration's QK^T) are separated from this store by
        // barrier (B). MEASURED: doing it here rather than before the P.V is 4 %
        // faster; the store competes with the P.V for the shared-memory pipe.
        if (more) { qn_store_k(qn_sK, kreg, tid); }
#endif

        // The whole tile is visible for every row of the block in the common case
        // (the diagonal-crossing tile is the only one that needs the mask).
        const bool tile_masked = (k0 + QN_KT - 1u) > lim_lo;
#pragma unroll
        for (unsigned j = 0u; j < QN_NQK; ++j) {
            const unsigned key = k0 + j * 8u + 2u * t;
            const float *lo = qn_sister + g * QN_SSTRIDE + j * 8u + 2u * t;
            const float *hi = qn_sister + (g + 8u) * QN_SSTRIDE + j * 8u + 2u * t;
            float s0 = (sc[j][0] + lo[0]) * scale;
            float s1 = (sc[j][1] + lo[1]) * scale;
            float s2 = (sc[j][2] + hi[0]) * scale;
            float s3 = (sc[j][3] + hi[1]) * scale;
            if (tile_masked) {
                s0 = key <= lim_lo ? s0 : QN_FLOOR;
                s1 = (key + 1u) <= lim_lo ? s1 : QN_FLOOR;
                s2 = key <= lim_hi ? s2 : QN_FLOOR;
                s3 = (key + 1u) <= lim_hi ? s3 : QN_FLOOR;
            }
            sc[j][0] = s0;
            sc[j][1] = s1;
            sc[j][2] = s2;
            sc[j][3] = s3;
        }

        // ---- online softmax (identical FP32 math in both halves) -----------
        float tm0 = QN_FLOOR;
        float tm1 = QN_FLOOR;
#pragma unroll
        for (unsigned j = 0u; j < QN_NQK; ++j) {
            tm0 = qn_max2(tm0, qn_max2(sc[j][0], sc[j][1]));
            tm1 = qn_max2(tm1, qn_max2(sc[j][2], sc[j][3]));
        }
        tm0 = qn_quad_max(tm0);
        tm1 = qn_quad_max(tm1);
        const float m0 = qn_max2(run_m[0], tm0);
        const float m1 = qn_max2(run_m[1], tm1);
        const float c0 = qn_ex2((run_m[0] - m0) * QN_LOG2E);
        const float c1 = qn_ex2((run_m[1] - m1) * QN_LOG2E);
        run_m[0] = m0;
        run_m[1] = m1;
        float l0 = 0.0f;
        float l1 = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < QN_NQK; ++j) {
            const float p0 = qn_ex2((sc[j][0] - m0) * QN_LOG2E);
            const float p1 = qn_ex2((sc[j][1] - m0) * QN_LOG2E);
            const float p2 = qn_ex2((sc[j][2] - m1) * QN_LOG2E);
            const float p3 = qn_ex2((sc[j][3] - m1) * QN_LOG2E);
            l0 += p0 + p1;
            l1 += p2 + p3;
            sc[j][0] = p0;
            sc[j][1] = p1;
            sc[j][2] = p2;
            sc[j][3] = p3;
        }
        l0 = qn_quad_sum(l0);
        l1 = qn_quad_sum(l1);
        run_l[0] = run_l[0] * c0 + l0;
        run_l[1] = run_l[1] * c1 + l1;
        // ONE accumulator rescale per tile (FlashAttention-2), then P.V.
#pragma unroll
        for (unsigned i = 0u; i < QN_NPV; ++i) {
            acc[i][0] *= c0;
            acc[i][1] *= c0;
            acc[i][2] *= c1;
            acc[i][3] *= c1;
        }
        unsigned pa[QN_KPV][4];
#pragma unroll
        for (unsigned j = 0u; j < QN_KPV; ++j) {
            // P is the mma A operand: keys 0-7 of the k step in a0/a1, keys 8-15 in
            // a2/a3, exactly the D-fragment pairing of the score above.
            pa[j][0] = qn_bf16x2(sc[2u * j][0], sc[2u * j][1]);
            pa[j][1] = qn_bf16x2(sc[2u * j][2], sc[2u * j][3]);
            pa[j][2] = qn_bf16x2(sc[2u * j + 1u][0], sc[2u * j + 1u][1]);
            pa[j][3] = qn_bf16x2(sc[2u * j + 1u][2], sc[2u * j + 1u][3]);
        }
#if QN_STAGES == 2
        // Double-buffered pipeline: hand the staged tile to the OTHER slot. This
        // iteration's readers of that slot finished before barrier (B) of the
        // previous iteration, so the store can run here - before P.V - with no
        // extra barrier of its own.
        if (more) {
            const unsigned nxt = stage ^ 1u;
            qn_store_k(qn_sK + nxt * QN_KVWORDS, kreg, tid);
            qn_store_v(qn_sV + nxt * QN_KVWORDS, vreg, tid);
        }
#endif

        // ---- P.V: acc += P * V over the tile, in this warp's 128 channels -----
        // V is read with ldmatrix.x4.trans because the P.V reduction axis is the
        // key index, which is the strided axis of the [key][head_dim] tile; one
        // instruction yields the B fragments of channels c and c+8.
        const unsigned vkey = lane & 15u;
        const unsigned vch = ((lane >> 4u) & 1u) * 8u;
        const unsigned vbase = qn_smem_u32(curV) +
                               vkey * (QN_HSTRIDE / 2) * 4u +
                               (half * QN_HALF + vch) * 2u;
#pragma unroll
        for (unsigned j = 0u; j < QN_KPV; ++j) {
            const unsigned voff = vbase + (j * 16u) * (QN_HSTRIDE / 2) * 4u;
#pragma unroll
            for (unsigned i = 0u; i < QN_NPV; i += 2u) {
                unsigned bf[4];
                qn_ldmatrix_x4_trans(bf, voff + (i * 8u) * 2u);
                qn_mma(acc[i], pa[j], &bf[0]);
                qn_mma(acc[i + 1u], pa[j], &bf[2]);
            }
        }

        __syncthreads();// (B) every warp's P.V reads (and the score slots) are done
#if QN_STAGES == 1
        // The next V tile is only read by the NEXT iteration's P.V, which follows
        // that iteration's barrier (A), so no barrier is needed here: the store is
        // released by a barrier that is already on the path.
        if (more) { qn_store_v(qn_sV, vreg, tid); }
#else
        stage ^= 1u;
#endif
    }

    // ---- epilogue: normalise, apply the sigmoid gate, store ---------------
    const float inv0 = 1.0f / run_l[0];
    const float inv1 = 1.0f / run_l[1];
    const bool ok_lo = row_lo < tokens;
    const bool ok_hi = row_hi < tokens;
#pragma unroll
    for (unsigned i = 0u; i < QN_NPV; ++i) {
        const unsigned hd = half * QN_HALF + i * 8u + 2u * t;
        if (ok_lo) {
            float g0, g1;
            const float *gp = gate + (size_t)row_lo * QN_QSTRIDE + q_head * QN_HD + hd;
            qn_ldg2(g0, g1, gp);
            qn_stg2(out + (size_t)row_lo * QN_QSTRIDE + q_head * QN_HD + hd,
                    acc[i][0] * inv0 * qn_sigmoid(g0),
                    acc[i][1] * inv0 * qn_sigmoid(g1));
        }
        if (ok_hi) {
            float g0, g1;
            const float *gp = gate + (size_t)row_hi * QN_QSTRIDE + q_head * QN_HD + hd;
            qn_ldg2(g0, g1, gp);
            qn_stg2(out + (size_t)row_hi * QN_QSTRIDE + q_head * QN_HD + hd,
                    acc[i][2] * inv1 * qn_sigmoid(g0),
                    acc[i][3] * inv1 * qn_sigmoid(g1));
        }
    }
}
)QNATTN";

}// namespace luisa::inference::dsl

#endif// QWEN_NATIVE_ATTN_KERNEL_H

#include "inference/common/compat.h"
