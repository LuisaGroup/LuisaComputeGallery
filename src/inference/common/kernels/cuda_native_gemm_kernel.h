// CUDA C++ source template of the Qwen3.5-4B tensor-core prefill GEMM
// (opt_plan/09 N1a, P0-1). Compiled at run time by `NativeShaderExt`
// (`NativeShaderLanguage::CUDA_NVRTC`) on the CUDA backend; no other backend has
// this route, and nothing here is part of the DSL/AST pipeline.
//
// Contract of the kernel (identical to `make_qwen_gemm_kernel` /
// `make_qwen35_gemm_mt_kernel`):
//   x        : [M, K] FP32 activations, row-major
//   w        : [N, K] packed weights, row-per-output, packed in `uint32` words
//              (BF16: 2 codes/word; FP8 E4M3 and Q8_0: 4 codes/word)
//   scales   : the packed format's per-row K-group scales (unused by the BF16
//              realization; the parameter keeps the ABI identical so one
//              launcher serves every realization)
//   residual : [M, N] FP32, added when QN_RESIDUAL is 1 (a dummy buffer otherwise)
//   y        : [M, N] FP32 out, row-major
//   M, N, K  : runtime geometry
//
// The template is the single source of truth for the device code: the unit has no
// #include at all (NVRTC compiles it standalone), the tiling is injected as the
// `@TOKEN@` placeholders below, and the standalone nvcc harness under
// `.kimix_cache` substitutes exactly the same tokens, so what is differentially
// tested there is the text that runs in the engine.
//
// `QN_Q8` selects the Q8_0 realization of the translation unit (it is 0 for every
// other packed format, so a BF16/FP8 session compiles exactly the code it always
// had):
//   0 : no int8 codes. One `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//       kernel; the weights reach the shared tile either by cp.async (BF16: the
//       stored codes ARE the mma operands) or widened from registers (FP8 E4M3).
//   1 : `bf16_widen`. The four signed int8 codes of a packed word are widened to
//       BF16 - multiplied by their exact FP32 32-block scale - on the way into the
//       shared tile, so the mma, the FP32 accumulation and the epilogue are the
//       QN_Q8 == 0 path VERBATIM. This arm adds no activation quantization at all:
//       its only rounding beyond FP32 is the same single BF16 rounding of the
//       activation the BF16 realization performs, i.e. its numerics are the
//       dsl-bf16 arm's (documented in docs/examples/example_qwen.md).
//   2 : `int8_mma`. `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with
//       Q8_1-like activations: the A tile is quantized per 32-element block in
//       shared memory (8 lanes per row, symmetric amax scale) and the weight codes
//       travel from the buffer to shared through 16-byte cp.async with ZERO
//       register dequantization. QN_BK == 32 is exactly one Q8_0 block, so one mma
//       computes one block's int32 dot product and the FP32 epilogue folds it in
//       scaled by d_a * d_b.
//   3 : `dp4a`. The same staging, `dp4a.s32.s32` over the eight packed words of a
//       block instead of a tensor-core mma: the small-batch (rows <= 64)
//       realization on a fixed 64 x QN_BN tile.
//
// Numerics: `x` is converted FP32 -> BF16 *at the shared-tile boundary* (the
// global read is FP32, the shared tile and the mma operands are BF16) and the
// accumulation is FP32 (`f32.bf16.bf16.f32`). Weights are already BF16, so the
// only rounding this kernel adds relative to the FP32-reference GEMM is that
// single BF16 rounding of the activation, i.e. <= 2^-9 relative per product with
// random signs, which is ~2e-3 relative on an output element. See
// docs/examples/example_qwen.md for the measured tolerance. The two int8
// realizations add ONE more rounding: the activation is quantized to signed int8
// per 32-element block, which is the quality gate the plan requires and is
// reported separately (a `validated` row of benchmark_qwen_decode --prefill-gemm
// --format q8 checks the device result against the SAME quantized activation on
// the host, so only implementation error can fail it).
//
// Warp tile is fixed at 32 rows x 32 columns (2 m16 subtiles x 4 n8 subtiles);
// the block tile (QN_BM x QN_BN), the k step (QN_BK), the warp count and the
// thread count are the placeholders, and stage A holds exactly 16 floats per
// thread (static_assert'ed below), so the global->register prefetch of stage A
// overlaps the mma of the current stage while the weight tile travels with
// cp.async into the other shared buffer.
//
// A SECOND, separate template (`qwen_native_gemm_swiglu_cuda_template`, plan.md
// P1-3) implements the FUSED FFN gate+up GEMM with the SwiGLU epilogue: one
// activation tile staged per k step, both weight tiles of the FFN pair staged side
// by side, two accumulator quads and one `y` write per element. It is a separate
// translation unit (six buffers instead of five) so the single-weight source above
// stays byte-identical, and it exists only for the BF16 / FP8 E4M3 / Q8_0
// `bf16_widen` realizations.
#ifndef QWEN_NATIVE_GEMM_KERNEL_H
#define QWEN_NATIVE_GEMM_KERNEL_H

namespace luisa::inference::dsl {

// `@NAME@` tokens are replaced by qwen_native_gemm_source() (host) and by the
// standalone nvcc harness. Keep this a raw literal: the engine hands it to NVRTC
// verbatim after substitution, and the CUDA backend's reflection parser reads
// the same text.
inline constexpr char qwen_native_gemm_cuda_template[] = R"QNCUDA(
// Qwen3.5-4B tensor-core prefill GEMM (BF16 / FP8 E4M3 / Q8_0 weights, FP32 in/out).
// GENERATED from src/qwen/qwen/native_gemm_kernel.h - do not edit.
#define QN_BM @BM@
#define QN_BN @BN@
#define QN_BK @BK@
#define QN_WARPS @WARPS@
#define QN_BLOCK @BLOCK@
#define QN_RESIDUAL @RESIDUAL@
#define QN_FP8 @FP8@
// Q8_0 realization of this translation unit: 0 (none), 1 bf16_widen, 2 int8_mma,
// 3 dp4a. Only one is ever compiled, so a BF16/FP8 session sees no int8 code.
#define QN_Q8 @Q8@
// Scale group of the packed format along K (FP8 E4M3: 64, Q8_0: 32); unused by
// the BF16 realization, baked in so the scale index is a constant shift.
#define QN_GROUP @GROUP@
#define QN_NW (QN_BN / 32)
#define QN_MW (QN_WARPS / QN_NW)
// One shared row of the BF16 A or B tile: QN_BK/2 packed BF16 words plus 4 words
// of padding. The padding keeps the 16-byte alignment ldmatrix requires (4 words
// = 16 B) and spreads consecutive rows over the 32 banks.
#define QN_STRIDE (QN_BK / 2 + 4)
// float4 chunks per shared A row, and float4 chunks per thread per stage.
#define QN_A_CHUNKS (QN_BK / 4)
#define QN_A_STEPS (QN_BM * QN_BK / (4 * QN_BLOCK))
// 16-byte weight chunks per shared B row (8 BF16 each).
#define QN_B_CHUNKS (QN_BK / 8)
// Widened formats (FP8 E4M3, Q8_0 bf16_widen): packed words per shared B row (4
// codes each) and per thread per stage. Neither can use cp.async for the weights
// (the codes must be widened and scaled on the way into shared), so they prefetch
// like stage A does, through registers.
#define QN_B_WORDS (QN_BK / 4)
#define QN_B_STEPS (QN_BN * QN_B_WORDS / QN_BLOCK)
#define QN_B_VIA_REGS (QN_FP8 || (QN_Q8 == 1))
// int8 realizations: one shared row of an A or B int8 tile is QN_BK/4 packed code
// words (4 codes each) plus 4 words of padding = 12 words = 48 bytes, which keeps
// every row start 16-byte aligned for ldmatrix and spreads consecutive rows over
// the 32 banks. QN_A8_ROWS rows are quantized per staging step (8 lanes per row)
// and QN_DBM is the dp4a arm's fixed row tile.
#define QN_I8_STRIDE (QN_BK / 4 + 4)
#define QN_A8_ROWS (QN_BLOCK / 8)
#define QN_DBM 64

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "qwen native prefill GEMM needs sm_80 or newer: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
#endif
#if defined(__CUDA_ARCH__) && (QN_Q8 == 2) && (__CUDA_ARCH__ < 750)
#error "the q8 int8 mma realization needs sm_75 or newer: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
#endif
#if defined(__CUDA_ARCH__) && (QN_Q8 == 3) && (__CUDA_ARCH__ < 610)
#error "the q8 dp4a realization needs sm_61 or newer: dp4a.s32.s32"
#endif

static_assert(QN_BK == 32, "the shared tile layout assumes a 32-element k step");
static_assert(QN_BM % 32 == 0, "block rows must be a multiple of the 32-row warp tile");
static_assert(QN_BN % 32 == 0, "block columns must be a multiple of the 32-column warp tile");
static_assert(QN_WARPS % QN_NW == 0, "the warp grid must tile the block");
static_assert(QN_BM / QN_MW == 32, "the warp tile is exactly 32 rows");
static_assert((QN_BM * QN_BK) % (4 * QN_BLOCK) == 0 && QN_A_STEPS >= 1,
              "stage A must tile the block evenly (4 floats per step)");
static_assert((QN_BN * QN_B_CHUNKS) % QN_BLOCK == 0, "stage B (16 B) must tile the block");
static_assert((QN_BN * (QN_BK / 2)) % QN_BLOCK == 0, "stage B (4 B) must tile the block");
static_assert(QN_BN * QN_B_WORDS % QN_BLOCK == 0, "stage B (widened) must tile the block");
static_assert(QN_GROUP % 4 == 0, "one packed word must never straddle a scale group");
static_assert(QN_I8_STRIDE % 4 == 0, "an int8 shared row must start 16-byte aligned");
static_assert(QN_I8_STRIDE >= QN_BK / 4, "an int8 shared row must hold a whole k step");
static_assert(QN_BLOCK % 8 == 0, "the int8 A stage needs 8 lanes per row");
static_assert(8 * 4 == QN_BK, "8 lanes x 4 activations must cover one 32-element k step");
static_assert(QN_BLOCK == QN_WARPS * 32, "one 32-lane warp per warp tile");
#if QN_Q8 == 3
static_assert(QN_BLOCK == 256 && QN_BN == 64,
              "the dp4a realization is the fixed 64-row x 64-column tile");
static_assert(QN_DBM == 2 * QN_A8_ROWS, "the dp4a row tile must tile the A stage");
#endif// QN_Q8 == 3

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

__device__ __forceinline__ void qn_cpasync16(unsigned dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void qn_cpasync4(unsigned dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void qn_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

// Wait until every cp.async group issued so far has landed. Exactly one group is
// outstanding at this point (the current stage), so this is the whole pipeline.
__device__ __forceinline__ void qn_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ unsigned qn_bf16x2(float lo, float hi) {
    unsigned short a, b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(a) : "f"(lo));
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(hi));
    return (unsigned)a | ((unsigned)b << 16);
}

__device__ __forceinline__ float qn_bits_to_f32(unsigned bits) {
    float f;
    asm("mov.b32 %0, %1;" : "=f"(f) : "r"(bits));
    return f;
}

__device__ __forceinline__ void qn_ldmatrix_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void qn_ldmatrix_x2(unsigned (&r)[2], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

// D += A * B with A[16,16] row-major, B[16,8] "col" (k-major within an output
// column), FP32 accumulate.
__device__ __forceinline__ void qn_mma(float (&d)[4], const unsigned (&a)[4],
                                       const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#if QN_FP8
// E4M3 FN -> FP32, bit-identical to qwen_fp8_e4m3_to_f32_branchless() in
// dsl_ops.cpp (which is itself verified against the reference decoder for all 256
// codes): normals are (s<<31)|((e+120)<<23)|(m<<20); a subnormal magnitude is
// (2^-6 + m*2^-9) - 2^-6, exact in FP32; S.1111.111 is NaN.
__device__ __forceinline__ float qn_e4m3(unsigned code) {
    const unsigned sign_bits = (code >> 7u) << 31u;
    const unsigned exp = (code >> 3u) & 0xFu;
    const unsigned mant = code & 0x7u;
    const float magic = qn_bits_to_f32(0x3C800000u);
    const float mag = qn_bits_to_f32(0x3C800000u | (mant << 20u)) - magic;
    const float sub = (code & 0x80u) ? -mag : mag;
    const float normal = qn_bits_to_f32(sign_bits | ((exp + 120u) << 23u) | (mant << 20u));
    const float finite = (exp == 0u) ? sub : normal;
    return (exp == 0xFu && mant == 0x7u) ? qn_bits_to_f32(sign_bits | 0x7FC00000u) : finite;
}
#endif// QN_FP8

#if QN_Q8
// ---------------------------------------------------------------------------
// int8 helpers (Q8_0 realizations)
// ---------------------------------------------------------------------------
// Two's-complement sign extension of one packed byte, spelled out so it cannot
// depend on the signedness of `char` (a Q8_0 code is a SIGNED int8 in [-128,127]).
__device__ __forceinline__ int qn_sext8(unsigned code) {
    return static_cast<int>(code & 0x7Fu) - static_cast<int>(code & 0x80u);
}

__device__ __forceinline__ float qn_abs(float v) { return v < 0.0f ? -v : v; }
__device__ __forceinline__ float qn_max2(float a, float b) { return a > b ? a : b; }

// butterfly max over the 8 lanes of one row group (mask 0x1f keeps all 32 lanes in
// the shuffle; the xor offsets 1/2/4 never leave the 8-lane group). Every thread
// of the block executes it, so no lane is inactive inside the sync.
__device__ __forceinline__ float qn_max_xor8(float v) {
    float a, b;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;\n" : "=f"(a) : "f"(v));
    a = qn_max2(v, a);
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;\n" : "=f"(b) : "f"(a));
    b = qn_max2(a, b);
    asm volatile("shfl.sync.bfly.b32 %0, %1, 4, 0x1f, 0xffffffff;\n" : "=f"(a) : "f"(b));
    return qn_max2(a, b);
}

// clamp(rint(v), -127, 127) as one signed int8 in the low byte of the word.
__device__ __forceinline__ unsigned qn_quant8(float v) {
    int q;
    asm("cvt.rni.s32.f32 %0, %1;\n" : "=r"(q) : "f"(v));
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    return static_cast<unsigned>(q) & 0xFFu;
}

// D = A * B + D with A[16,32] row-major int8, B[32,8] "col" (k-major within an
// output column) int8, int32 accumulate. a0/a1 are k 0..15 of rows 0..7/8..15 and
// a2/a3 are k 16..31 of the same rows; b0/b1 are k 0..15/16..31 of one 8-column
// block. One instruction is exactly one Q8_0 block of 32 products per output.
__device__ __forceinline__ void qn_mma_i8(int (&d)[4], const unsigned (&a)[4],
                                          const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// d = a.b + c over four SIGNED int8 products per register (dp4a.s32.s32).
__device__ __forceinline__ int qn_dp4a(unsigned a, unsigned b, int c) {
    int d;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// A: x[row0 .. row0+ROWS) x [k0, k0+QN_BK) FP32 -> int8 shared tile. Eight lanes
// own one row: each reads one float4 (4 of the row's 32 activations), the row amax
// is a three-step butterfly over those 8 lanes, and each lane packs its four
// quantized codes into one word. K % 32 == 0 is a host precondition of this
// realization, so a whole 32-element block - and therefore this float4 - is
// always inside K; only a ragged M row is skipped (and left at zero).
template <unsigned ROWS>
__device__ __forceinline__ void qn_load_a_i8_regs(float (&regs)[4][4],
                                                  const float *__restrict__ x,
                                                  unsigned tid, unsigned row0, unsigned k0,
                                                  unsigned M, unsigned K) {
    constexpr unsigned steps = ROWS / QN_A8_ROWS;
    static_assert(ROWS % QN_A8_ROWS == 0, "the int8 A stage must tile the block rows");
    const unsigned lane8 = tid & 7u;
    const unsigned rowb = tid >> 3u;
#pragma unroll
    for (unsigned s = 0u; s < steps; ++s) {
        const unsigned m = row0 + rowb + s * QN_A8_ROWS;
        const unsigned k = k0 + lane8 * 4u;
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        if (m < M) {
            const float *p = x + static_cast<size_t>(m) * K + k;
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                         : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
                         : "l"(p));
        }
        regs[s][0] = f0;
        regs[s][1] = f1;
        regs[s][2] = f2;
        regs[s][3] = f3;
    }
}

// Quantize the prefetched rows into the shared int8 tile: d_a = amax/127 per row
// (0 for an all-zero row, which makes every code 0), one word per lane.
template <unsigned ROWS>
__device__ __forceinline__ void qn_store_a_i8(unsigned *sA, float *sA_scale,
                                              const float (&regs)[4][4], unsigned tid) {
    constexpr unsigned steps = ROWS / QN_A8_ROWS;
    const unsigned lane8 = tid & 7u;
    const unsigned rowb = tid >> 3u;
#pragma unroll
    for (unsigned s = 0u; s < steps; ++s) {
        const unsigned r = rowb + s * QN_A8_ROWS;
        const float *f = regs[s];
        const float amax = qn_max_xor8(qn_max2(qn_max2(qn_abs(f[0]), qn_abs(f[1])),
                                              qn_max2(qn_abs(f[2]), qn_abs(f[3]))));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        sA[r * QN_I8_STRIDE + lane8] = qn_quant8(f[0] * inv) |
                                       (qn_quant8(f[1] * inv) << 8u) |
                                       (qn_quant8(f[2] * inv) << 16u) |
                                       (qn_quant8(f[3] * inv) << 24u);
        if (lane8 == 0u) { sA_scale[r] = amax / 127.0f; }
    }
}

// B: a Q8_0 weight row is ALREADY one packed 32-code word group per 32-element
// block, i.e. exactly one shared B row of this kernel: two 16-byte cp.async copies
// plus one FP32 scale load, no register dequantization and no repacking. Out of
// range rows are zero filled (with a 0 scale, so their contribution is 0).
__device__ __forceinline__ void qn_stage_b_i8(unsigned *sB, float *sB_scale,
                                              const unsigned int *__restrict__ w,
                                              const float *__restrict__ scales,
                                              unsigned tid, unsigned n0, unsigned k,
                                              unsigned N, unsigned K) {
    constexpr unsigned words = QN_BK / 4u;
    constexpr unsigned chunks = QN_BN * (words / 4u);
    constexpr unsigned steps = (chunks + QN_BLOCK - 1u) / QN_BLOCK;
    const unsigned words_per_row = K >> 2u;
    const unsigned groups_per_row = K / QN_GROUP;
    const unsigned kb = k / QN_GROUP;
#pragma unroll
    for (unsigned s = 0u; s < steps; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        if (c < chunks) {
            const unsigned r = c / (words / 4u);
            const unsigned ck = c % (words / 4u);
            const unsigned n = n0 + r;
            unsigned *dst = sB + r * QN_I8_STRIDE + ck * 4u;
            if (n < N) {
                qn_cpasync16(qn_smem_u32(dst),
                             w + static_cast<size_t>(n) * words_per_row + (k >> 2u) + ck * 4u);
            } else {
                dst[0] = 0u;
                dst[1] = 0u;
                dst[2] = 0u;
                dst[3] = 0u;
            }
            if (ck == 0u) {
                sB_scale[r] = n < N ? scales[static_cast<size_t>(n) * groups_per_row + kb] : 0.0f;
            }
        }
    }
}
#endif// QN_Q8

// ---------------------------------------------------------------------------
// staging (BF16 / FP8 E4M3 / Q8_0 bf16_widen)
// ---------------------------------------------------------------------------
// A: x[row0 .. row0+QN_BM) x [k0, k0+QN_BK) FP32 -> BF16 shared tile. This is the
// only place the activation is converted; the shared tile and every mma operand
// are BF16 from here on. `a4` says the rows of x are 16-byte aligned, i.e. K % 4
// == 0, so a float4 load covers a whole chunk.
__device__ __forceinline__ void qn_load_a_regs(float *regs, const float *__restrict__ x,
                                               unsigned tid, unsigned row0, unsigned k0,
                                               unsigned M, unsigned K, bool a4) {
    if (a4) {
#pragma unroll
        for (unsigned s = 0u; s < QN_A_STEPS; ++s) {
            const unsigned c = tid + s * QN_BLOCK;
            const unsigned r = c / QN_A_CHUNKS;
            const unsigned c4 = c % QN_A_CHUNKS;
            const unsigned m = row0 + r;
            const unsigned k = k0 + c4 * 4u;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            if (m < M && k + 4u <= K) {
                const float *p = x + (size_t)m * K + k;
                asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                             : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
                             : "l"(p));
            } else if (m < M && k < K) {
                const float *p = x + (size_t)m * K + k;
                f0 = p[0];
                if (k + 1u < K) { f1 = p[1]; }
                if (k + 2u < K) { f2 = p[2]; }
                if (k + 3u < K) { f3 = p[3]; }
            }
            regs[4u * s + 0u] = f0;
            regs[4u * s + 1u] = f1;
            regs[4u * s + 2u] = f2;
            regs[4u * s + 3u] = f3;
        }
    } else {
#pragma unroll
        for (unsigned s = 0u; s < QN_A_STEPS; ++s) {
            const unsigned c = tid + s * QN_BLOCK;
            const unsigned r = c / QN_A_CHUNKS;
            const unsigned c4 = c % QN_A_CHUNKS;
            const unsigned m = row0 + r;
            const unsigned k = k0 + c4 * 4u;
            float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (m < M) {
                const float *p = x + (size_t)m * K + k;
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) {
                    if (k + j < K) { f[j] = p[j]; }
                }
            }
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) { regs[4u * s + j] = f[j]; }
        }
    }
}

// Stage A from the register cache (already in flight during the previous stage's
// mma work) into the BF16 shared tile.
__device__ __forceinline__ void qn_store_a_regs(unsigned *sA, const float *regs, unsigned tid) {
#pragma unroll
    for (unsigned s = 0u; s < QN_A_STEPS; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / QN_A_CHUNKS;
        const unsigned c4 = c % QN_A_CHUNKS;
        unsigned *dst = sA + r * QN_STRIDE + c4 * 2u;
        dst[0] = qn_bf16x2(regs[4u * s + 0u], regs[4u * s + 1u]);
        dst[1] = qn_bf16x2(regs[4u * s + 2u], regs[4u * s + 3u]);
    }
}

// B (BF16): w[n0 .. n0+QN_BN) x [k0, k0+QN_BK) is contiguous in k, so a whole
// 16-byte chunk (8 BF16 codes) or a 4-byte word (2 codes) is one cp.async. `b16`
// says the weight rows are 16-byte aligned, i.e. K % 8 == 0; otherwise the 4-byte
// form is used, which any even K supports. Out-of-range rows/columns are zero
// filled: a chunk is either fully inside K (both offsets are even and the row
// stride is even) or fully outside.
__device__ __forceinline__ void qn_stage_b(unsigned *sB, const unsigned int *__restrict__ w,
                                           unsigned tid, unsigned n0, unsigned k0,
                                           unsigned N, unsigned K, bool b16) {
    const unsigned words_per_row = K >> 1u;
    if (b16) {
        constexpr unsigned steps = QN_BN * QN_B_CHUNKS / QN_BLOCK;
#pragma unroll
        for (unsigned s = 0u; s < steps; ++s) {
            const unsigned c = tid + s * QN_BLOCK;
            const unsigned r = c / QN_B_CHUNKS;
            const unsigned ck = c % QN_B_CHUNKS;
            const unsigned n = n0 + r;
            const unsigned k = k0 + ck * 8u;
            unsigned *dst = sB + r * QN_STRIDE + ck * 4u;
            if (n < N && k + 8u <= K) {
                qn_cpasync16(qn_smem_u32(dst), w + (size_t)n * words_per_row + (k >> 1u));
            } else {
                dst[0] = 0u;
                dst[1] = 0u;
                dst[2] = 0u;
                dst[3] = 0u;
            }
        }
    } else {
        constexpr unsigned steps = QN_BN * (QN_BK / 2) / QN_BLOCK;
#pragma unroll
        for (unsigned s = 0u; s < steps; ++s) {
            const unsigned c = tid + s * QN_BLOCK;
            const unsigned r = c / (QN_BK / 2);
            const unsigned ck = c % (QN_BK / 2);
            const unsigned n = n0 + r;
            const unsigned k = k0 + ck * 2u;
            unsigned *dst = sB + r * QN_STRIDE + ck;
            if (n < N && k + 2u <= K) {
                qn_cpasync4(qn_smem_u32(dst), w + (size_t)n * words_per_row + (k >> 1u));
            } else {
                dst[0] = 0u;
            }
        }
    }
}

#if QN_B_VIA_REGS
// Widened B (FP8 E4M3 and Q8_0 bf16_widen): the packed codes and their per-group
// scales are read into REGISTERS one stage ahead (like stage A), widened to BF16
// and scaled on the way into the shared tile. Nothing can go through cp.async
// here: the shared tile is BF16 while the buffer holds narrow integer codes and the
// scale is a per-group value. `K % 4 == 0` is a host-side precondition of these
// variants, so a packed word (4 codes) never straddles a row end, and
// `QN_GROUP % 4 == 0` guarantees it never straddles a scale group either - one
// scale load per word.
__device__ __forceinline__ void qn_load_b_scaled_regs(unsigned (&words)[QN_B_STEPS],
                                                     float (&scales_out)[QN_B_STEPS],
                                                     const unsigned int *__restrict__ w,
                                                     const float *__restrict__ scales,
                                                     unsigned tid, unsigned n0, unsigned k0,
                                                     unsigned N, unsigned K) {
    const unsigned words_per_row = K >> 2u;
    const unsigned groups_per_row = (K + (QN_GROUP - 1u)) / QN_GROUP;
#pragma unroll
    for (unsigned s = 0u; s < QN_B_STEPS; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / QN_B_WORDS;
        const unsigned cw = c % QN_B_WORDS;
        const unsigned n = n0 + r;
        const unsigned k = k0 + cw * 4u;
        if (n < N && k + 4u <= K) {
            words[s] = w[(size_t)n * words_per_row + (k >> 2u)];
            scales_out[s] = scales[(size_t)n * groups_per_row + (k / QN_GROUP)];
        } else {
            words[s] = 0u;
            scales_out[s] = 0.0f;
        }
    }
}

__device__ __forceinline__ void qn_store_b_scaled_regs(unsigned *sB,
                                                       const unsigned (&words)[QN_B_STEPS],
                                                       const float (&scales_in)[QN_B_STEPS],
                                                       unsigned tid) {
#pragma unroll
    for (unsigned s = 0u; s < QN_B_STEPS; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / QN_B_WORDS;
        const unsigned cw = c % QN_B_WORDS;
        const unsigned word = words[s];
        const float scale = scales_in[s];
#if QN_FP8
        const float v0 = qn_e4m3(word & 0xFFu) * scale;
        const float v1 = qn_e4m3((word >> 8u) & 0xFFu) * scale;
        const float v2 = qn_e4m3((word >> 16u) & 0xFFu) * scale;
        const float v3 = qn_e4m3((word >> 24u) & 0xFFu) * scale;
#else
        // Q8_0: four SIGNED int8 codes, exactly representable in BF16, widened and
        // scaled by the block's exact FP32 scale. Zero activation quantization
        // happens here - the shared tile is the BF16 rounding of int8 * scale.
        const float v0 = static_cast<float>(qn_sext8(word & 0xFFu)) * scale;
        const float v1 = static_cast<float>(qn_sext8((word >> 8u) & 0xFFu)) * scale;
        const float v2 = static_cast<float>(qn_sext8((word >> 16u) & 0xFFu)) * scale;
        const float v3 = static_cast<float>(qn_sext8((word >> 24u) & 0xFFu)) * scale;
#endif
        unsigned *dst = sB + r * QN_STRIDE + cw * 2u;
        dst[0] = qn_bf16x2(v0, v1);
        dst[1] = qn_bf16x2(v2, v3);
    }
}
#endif// QN_B_VIA_REGS

// mma D fragment -> [M, N] FP32 (plus the optional residual). Shared by every
// realization: all of them accumulate the same 2 x m16 x 4 x n8 warp tile.
__device__ __forceinline__ void qn_epilogue(float (&acc)[2][4][4],
                                            const float *__restrict__ residual,
                                            float *__restrict__ y,
                                            unsigned wrow0, unsigned wcol0,
                                            unsigned M, unsigned N) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned g = lane >> 2u;
    const unsigned tg = lane & 3u;
#pragma unroll
    for (unsigned mi = 0u; mi < 2u; ++mi) {
        const unsigned r_lo = wrow0 + mi * 16u + g;
        const unsigned r_hi = r_lo + 8u;
#pragma unroll
        for (unsigned ni = 0u; ni < 4u; ++ni) {
            const unsigned c = wcol0 + ni * 8u + tg * 2u;
            if (c < N) {
                if (r_lo < M) {
                    float v0 = acc[mi][ni][0];
                    float v1 = acc[mi][ni][1];
                    if (QN_RESIDUAL) {
                        v0 += residual[(size_t)r_lo * N + c];
                        if (c + 1u < N) { v1 += residual[(size_t)r_lo * N + c + 1u]; }
                    }
                    float *p = y + (size_t)r_lo * N + c;
                    p[0] = v0;
                    if (c + 1u < N) { p[1] = v1; }
                }
                if (r_hi < M) {
                    float v2 = acc[mi][ni][2];
                    float v3 = acc[mi][ni][3];
                    if (QN_RESIDUAL) {
                        v2 += residual[(size_t)r_hi * N + c];
                        if (c + 1u < N) { v3 += residual[(size_t)r_hi * N + c + 1u]; }
                    }
                    float *p = y + (size_t)r_hi * N + c;
                    p[0] = v2;
                    if (c + 1u < N) { p[1] = v3; }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// kernel: BF16 (QN_Q8 == 0) and Q8_0 bf16_widen (QN_Q8 == 1)
// ---------------------------------------------------------------------------
#if QN_Q8 == 0 || QN_Q8 == 1
extern "C" __global__ void __launch_bounds__(QN_BLOCK)
@ENTRY@(const float *__restrict__ x,
        const unsigned int *__restrict__ w,
        const float *__restrict__ scales,
        const float *__restrict__ residual,
        float *__restrict__ y,
        const unsigned int M,
        const unsigned int N,
        const unsigned int K) {
    __shared__ unsigned qn_sA[2][QN_BM * QN_STRIDE];
    __shared__ unsigned qn_sB[2][QN_BN * QN_STRIDE];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned warp_m = warp / QN_NW;
    const unsigned warp_n = warp % QN_NW;

    const unsigned row0 = blockIdx.x * QN_BM;
    const unsigned col0 = blockIdx.y * QN_BN;
    const unsigned wrow0 = row0 + warp_m * 32u;
    const unsigned wcol0 = col0 + warp_n * 32u;
    // A warp whose whole 32x32 tile is outside the output contributes nothing; it
    // still takes part in the staging and in every barrier.
    const bool active = (wrow0 < M) && (wcol0 < N);

    const unsigned kt = (K + (QN_BK - 1u)) / QN_BK;
    const bool a4 = (K & 3u) == 0u;
#if !QN_B_VIA_REGS
    // 16-byte-copyable weight rows (K % 8 == 0). The widened arms pass through
    // registers and never issue a cp.async for B, so they have no such flag.
    const bool b16 = (K & 7u) == 0u;
#endif

    float regs[QN_A_STEPS * 4];
    float acc[2][4][4];
#if QN_B_VIA_REGS
    unsigned bregs[QN_B_STEPS];
    float bscales[QN_B_STEPS];
#endif
#pragma unroll
    for (unsigned mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (unsigned ni = 0u; ni < 4u; ++ni) {
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) { acc[mi][ni][j] = 0.0f; }
        }
    }

    // Stage 0: x through registers (converted on the way into shared), weights
    // either straight through cp.async or widened through registers.
    qn_load_a_regs(regs, x, tid, row0, 0u, M, K, a4);
#if QN_B_VIA_REGS
    qn_load_b_scaled_regs(bregs, bscales, w, scales, tid, col0, 0u, N, K);
#else
    qn_stage_b(qn_sB[0], w, tid, col0, 0u, N, K, b16);
#endif
    qn_store_a_regs(qn_sA[0], regs, tid);
#if QN_B_VIA_REGS
    qn_store_b_scaled_regs(qn_sB[0], bregs, bscales, tid);
#endif
    qn_commit();

    for (unsigned kb = 0u; kb < kt; ++kb) {
        const unsigned cur = kb & 1u;
        const unsigned nxt = cur ^ 1u;
        qn_wait_all();
        __syncthreads();

        const bool more = (kb + 1u < kt);
        if (more) {
            // Stage kb+1: the x read goes to registers now (so its latency is
            // covered by the mma below), the weight tile goes through cp.async.
            qn_load_a_regs(regs, x, tid, row0, (kb + 1u) * QN_BK, M, K, a4);
#if QN_B_VIA_REGS
            qn_load_b_scaled_regs(bregs, bscales, w, scales, tid, col0, (kb + 1u) * QN_BK, N, K);
#else
            qn_stage_b(qn_sB[nxt], w, tid, col0, (kb + 1u) * QN_BK, N, K, b16);
#endif
            qn_commit();
        }

        if (active) {
            const unsigned *sA = qn_sA[cur];
            const unsigned *sB = qn_sB[cur];
            const unsigned rr = lane & 7u;
            const unsigned quad = lane >> 3u;
            const unsigned Half = (quad >> 1u) << 3u;
            const unsigned bhalf = (lane >> 3u) & 1u;
#pragma unroll
            for (unsigned kk = 0u; kk < QN_BK; kk += 16u) {
                unsigned af[2][4];
#pragma unroll
                for (unsigned mi = 0u; mi < 2u; ++mi) {
                    // ldmatrix.x4: four 8x8 quadrants -> a0,a1 (k 0..7) and
                    // a2,a3 (k 8..15) of one 16x16 A fragment.
                    const unsigned row = warp_m * 32u + mi * 16u + ((quad & 1u) << 3u) + rr;
                    const unsigned col = kk + Half;
                    qn_ldmatrix_x4(af[mi], qn_smem_u32(sA + row * QN_STRIDE + (col >> 1u)));
                }
                unsigned bf[4][2];
#pragma unroll
                for (unsigned ni = 0u; ni < 4u; ++ni) {
                    // ldmatrix.x2: the two 8x8 k halves of one 8-column B fragment.
                    const unsigned row = warp_n * 32u + ni * 8u + rr;
                    const unsigned col = kk + (bhalf << 3u);
                    qn_ldmatrix_x2(bf[ni], qn_smem_u32(sB + row * QN_STRIDE + (col >> 1u)));
                }
#pragma unroll
                for (unsigned mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ++ni) {
                        qn_mma(acc[mi][ni], af[mi], bf[ni]);
                    }
                }
            }
        }

        if (more) {
            qn_store_a_regs(qn_sA[nxt], regs, tid);
#if QN_B_VIA_REGS
            qn_store_b_scaled_regs(qn_sB[nxt], bregs, bscales, tid);
#endif
        }
    }

    qn_epilogue(acc, residual, y, wrow0, wcol0, M, N);
}
#endif// QN_Q8 == 0 || QN_Q8 == 1

// ---------------------------------------------------------------------------
// kernel: Q8_0 int8 tensor cores (QN_Q8 == 2)
// ---------------------------------------------------------------------------
#if QN_Q8 == 2
extern "C" __global__ void __launch_bounds__(QN_BLOCK)
@ENTRY@(const float *__restrict__ x,
        const unsigned int *__restrict__ w,
        const float *__restrict__ scales,
        const float *__restrict__ residual,
        float *__restrict__ y,
        const unsigned int M,
        const unsigned int N,
        const unsigned int K) {
    __shared__ unsigned qn_sA[2][QN_BM * QN_I8_STRIDE];
    __shared__ unsigned qn_sB[2][QN_BN * QN_I8_STRIDE];
    __shared__ float qn_sAs[2][QN_BM];// per-row activation scale d_a of the k block
    __shared__ float qn_sBs[2][QN_BN];// per-column weight scale d_b of the k block

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned warp_m = warp / QN_NW;
    const unsigned warp_n = warp % QN_NW;

    const unsigned row0 = blockIdx.x * QN_BM;
    const unsigned col0 = blockIdx.y * QN_BN;
    const unsigned wrow0 = row0 + warp_m * 32u;
    const unsigned wcol0 = col0 + warp_n * 32u;
    const bool active = (wrow0 < M) && (wcol0 < N);

    // K % 32 == 0 is a host precondition, so every k step is one whole Q8_0 block
    // and no tail exists on either side.
    const unsigned kt = K / QN_BK;

    float acc[2][4][4];
    float aregs[4][4];
#pragma unroll
    for (unsigned mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (unsigned ni = 0u; ni < 4u; ++ni) {
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) { acc[mi][ni][j] = 0.0f; }
        }
    }

    qn_load_a_i8_regs<QN_BM>(aregs, x, tid, row0, 0u, M, K);
    qn_stage_b_i8(qn_sB[0], qn_sBs[0], w, scales, tid, col0, 0u, N, K);
    qn_store_a_i8<QN_BM>(qn_sA[0], qn_sAs[0], aregs, tid);
    qn_commit();

    for (unsigned kb = 0u; kb < kt; ++kb) {
        const unsigned cur = kb & 1u;
        const unsigned nxt = cur ^ 1u;
        qn_wait_all();
        __syncthreads();

        const bool more = (kb + 1u < kt);
        if (more) {
            qn_load_a_i8_regs<QN_BM>(aregs, x, tid, row0, (kb + 1u) * QN_BK, M, K);
            qn_stage_b_i8(qn_sB[nxt], qn_sBs[nxt], w, scales, tid, col0, (kb + 1u) * QN_BK, N, K);
            qn_commit();
        }

        if (active) {
            const unsigned *sA = qn_sA[cur];
            const unsigned *sB = qn_sB[cur];
            const unsigned rr = lane & 7u;
            const unsigned quad = lane >> 3u;
            unsigned a[2][4];
#pragma unroll
            for (unsigned mi = 0u; mi < 2u; ++mi) {
                // One x4 ldmatrix covers 16 rows x 32 int8 of A: matrix 0/1 are the
                // k 0..15 half of rows 0..7 / 8..15 (a0/a1) and matrix 2/3 the
                // k 16..31 half of the same rows (a2/a3), exactly the fragment the
                // m16n8k32 s8 mma wants.
                const unsigned row = warp_m * 32u + mi * 16u + ((quad & 1u) << 3u) + rr;
                const unsigned word_col = (quad >> 1u) << 2u;
                qn_ldmatrix_x4(a[mi], qn_smem_u32(sA + row * QN_I8_STRIDE + word_col));
            }
            unsigned b[4][2];
#pragma unroll
            for (unsigned ni = 0u; ni < 4u; ++ni) {
                // x2: an 8-column B block, matrix 0 = k 0..15 (b0), matrix 1 =
                // k 16..31 (b1) of the same 8 columns.
                const unsigned row = warp_n * 32u + ni * 8u + rr;
                const unsigned word_col = ((lane >> 3u) & 1u) << 2u;
                qn_ldmatrix_x2(b[ni], qn_smem_u32(sB + row * QN_I8_STRIDE + word_col));
            }
            const unsigned g = lane >> 2u;
            const unsigned tg = lane & 3u;
#pragma unroll
            for (unsigned mi = 0u; mi < 2u; ++mi) {
                const float da_lo = qn_sAs[cur][warp_m * 32u + mi * 16u + g];
                const float da_hi = qn_sAs[cur][warp_m * 32u + mi * 16u + g + 8u];
#pragma unroll
                for (unsigned ni = 0u; ni < 4u; ++ni) {
                    const float db_lo = qn_sBs[cur][warp_n * 32u + ni * 8u + tg * 2u];
                    const float db_hi = qn_sBs[cur][warp_n * 32u + ni * 8u + tg * 2u + 1u];
                    int d[4] = {0, 0, 0, 0};
                    qn_mma_i8(d, a[mi], b[ni]);
                    // One mma == one 32-element block: fold the block's exact scale
                    // product into the FP32 accumulator.
                    acc[mi][ni][0] += static_cast<float>(d[0]) * (da_lo * db_lo);
                    acc[mi][ni][1] += static_cast<float>(d[1]) * (da_lo * db_hi);
                    acc[mi][ni][2] += static_cast<float>(d[2]) * (da_hi * db_lo);
                    acc[mi][ni][3] += static_cast<float>(d[3]) * (da_hi * db_hi);
                }
            }
        }

        if (more) { qn_store_a_i8<QN_BM>(qn_sA[nxt], qn_sAs[nxt], aregs, tid); }
    }

    qn_epilogue(acc, residual, y, wrow0, wcol0, M, N);
}
#endif// QN_Q8 == 2

// ---------------------------------------------------------------------------
// kernel: Q8_0 dp4a (QN_Q8 == 3), fixed 64-row x QN_BN tile
// ---------------------------------------------------------------------------
#if QN_Q8 == 3
extern "C" __global__ void __launch_bounds__(QN_BLOCK)
@ENTRY@(const float *__restrict__ x,
        const unsigned int *__restrict__ w,
        const float *__restrict__ scales,
        const float *__restrict__ residual,
        float *__restrict__ y,
        const unsigned int M,
        const unsigned int N,
        const unsigned int K) {
    __shared__ unsigned qn_sA[2][QN_DBM * QN_I8_STRIDE];
    __shared__ unsigned qn_sB[2][QN_BN * QN_I8_STRIDE];
    __shared__ float qn_sAs[2][QN_DBM];
    __shared__ float qn_sBs[2][QN_BN];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    // 8 warps in a 4 (m) x 2 (n) grid: a warp tile is 16 rows x 32 columns, and one
    // lane owns 4 rows x 4 columns (16 int32 + 16 FP32 accumulators).
    const unsigned warp_m = warp >> 1u;
    const unsigned warp_n = warp & 1u;
    const unsigned rowb = warp_m * 16u + ((lane >> 3u) << 2u);
    const unsigned colb = warp_n * 32u + ((lane & 7u) << 2u);

    const unsigned row0 = blockIdx.x * QN_DBM;
    const unsigned col0 = blockIdx.y * QN_BN;
    const unsigned kt = K / QN_BK;

    float acc[4][4];
    float aregs[4][4];
#pragma unroll
    for (unsigned i = 0u; i < 4u; ++i) {
#pragma unroll
        for (unsigned j = 0u; j < 4u; ++j) { acc[i][j] = 0.0f; }
    }

    qn_load_a_i8_regs<QN_DBM>(aregs, x, tid, row0, 0u, M, K);
    qn_stage_b_i8(qn_sB[0], qn_sBs[0], w, scales, tid, col0, 0u, N, K);
    qn_store_a_i8<QN_DBM>(qn_sA[0], qn_sAs[0], aregs, tid);
    qn_commit();

    for (unsigned kb = 0u; kb < kt; ++kb) {
        const unsigned cur = kb & 1u;
        const unsigned nxt = cur ^ 1u;
        qn_wait_all();
        __syncthreads();

        const bool more = (kb + 1u < kt);
        if (more) {
            qn_load_a_i8_regs<QN_DBM>(aregs, x, tid, row0, (kb + 1u) * QN_BK, M, K);
            qn_stage_b_i8(qn_sB[nxt], qn_sBs[nxt], w, scales, tid, col0, (kb + 1u) * QN_BK, N, K);
            qn_commit();
        }

        {
            const unsigned *sA = qn_sA[cur];
            const unsigned *sB = qn_sB[cur];
            float da[4];
            float db[4];
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i) { da[i] = qn_sAs[cur][rowb + i]; }
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) { db[j] = qn_sBs[cur][colb + j]; }
            int id[4][4];
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i) {
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) { id[i][j] = 0; }
            }
#pragma unroll
            for (unsigned wd = 0u; wd < QN_BK / 4u; ++wd) {
                unsigned av[4];
                unsigned bv[4];
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i) { av[i] = sA[(rowb + i) * QN_I8_STRIDE + wd]; }
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) { bv[j] = sB[(colb + j) * QN_I8_STRIDE + wd]; }
#pragma unroll
                for (unsigned i = 0u; i < 4u; ++i) {
#pragma unroll
                    for (unsigned j = 0u; j < 4u; ++j) {
                        id[i][j] = qn_dp4a(av[i], bv[j], id[i][j]);
                    }
                }
            }
#pragma unroll
            for (unsigned i = 0u; i < 4u; ++i) {
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) {
                    acc[i][j] += static_cast<float>(id[i][j]) * (da[i] * db[j]);
                }
            }
        }

        if (more) { qn_store_a_i8<QN_DBM>(qn_sA[nxt], qn_sAs[nxt], aregs, tid); }
    }

    // This realization owns an explicit 4x4 output patch per lane instead of the
    // mma fragment, so it walks it directly.
#pragma unroll
    for (unsigned i = 0u; i < 4u; ++i) {
        const unsigned r = row0 + rowb + i;
        if (r < M) {
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) {
                const unsigned c = col0 + colb + j;
                if (c < N) {
                    float v = acc[i][j];
                    if (QN_RESIDUAL) { v += residual[(size_t)r * N + c]; }
                    y[(size_t)r * N + c] = v;
                }
            }
        }
    }
}
#endif// QN_Q8 == 3
)QNCUDA";

// ---------------------------------------------------------------------------
// FUSED FFN gate+up prefill GEMM with the SwiGLU epilogue (plan.md P1-3)
// ---------------------------------------------------------------------------
// One launch computes BOTH projections of the FFN pair and applies the gated
// activation in the epilogue:
//   y[m, n] = silu(x[m,:] . wg[n,:]) * (x[m,:] . wu[n,:]),  silu(g) = g / (1 + exp(-g))
// so the activation tile is staged ONCE per k step, the two weight tiles of the
// pair travel side by side, the two mma accumulator quads live in registers and
// `y` is written once. Against the 2-GEMM + SwiGLU chain this removes one full
// read of the activation, one [M, N] intermediate round trip through global
// memory, one launch and the separate SwiGLU pass - the point of the plan item.
//
// This is a SEPARATE translation unit from the single-weight one on purpose: the
// argument list has six buffers instead of five, and keeping the two templates
// apart means the already-verified single-weight source is byte-identical to what
// it was before this kernel existed (`qwen_native_gemm_cuda_source()` never gains
// a second `__global__`).
//
// Realizations: QN_Q8 == 0 with QN_FP8 == 0 (BF16), QN_FP8 == 1 (FP8 E4M3) and
// QN_Q8 == 1 (Q8_0 `bf16_widen`). The int8 realizations (QN_Q8 == 2/3) have no
// fused variant - the engine keeps the 3-launch chain for them and
// QwenNativeGemm::has_swiglu() answers false.
//
// Numerics are the single-weight realizations' plus the FP32 SwiGLU: the
// activation is rounded FP32 -> BF16 once at the shared-tile boundary, weights are
// consumed exactly as stored, both dot products accumulate in FP32, and the
// epilogue arithmetic is FP32 with `exp()` realized as `ex2.approx.f32`
// (<= 2^-22 relative), which is the same exp2 substitution the DSL tiling and
// native_attn_kernel.h already make.
inline constexpr char qwen_native_gemm_swiglu_cuda_template[] = R"QNSWIGLU(
// Qwen3.5-4B fused FFN gate+up prefill GEMM with the SwiGLU epilogue (plan.md P1-3).
// GENERATED from src/qwen/qwen/native_gemm_kernel.h - do not edit.
#define QN_BM @BM@
#define QN_BN @BN@
#define QN_BK @BK@
#define QN_WARPS @WARPS@
#define QN_BLOCK @BLOCK@
#define QN_FP8 @FP8@
// Q8_0 `bf16_widen` realization of this translation unit (1) or none (0). The two
// int8 realizations have no fused variant, so a Q8_0 source request with int8_mma /
// dp4a is refused on the host instead of compiled here.
#define QN_Q8 @Q8@
#define QN_GROUP @GROUP@
#define QN_LOG2E 1.4426950408889634f
#define QN_NW (QN_BN / 32)
#define QN_MW (QN_WARPS / QN_NW)
#define QN_STRIDE (QN_BK / 2 + 4)
#define QN_A_CHUNKS (QN_BK / 4)
#define QN_A_STEPS (QN_BM * QN_BK / (4 * QN_BLOCK))
#define QN_B_CHUNKS (QN_BK / 8)
#define QN_B_WORDS (QN_BK / 4)
#define QN_B_STEPS (QN_BN * QN_B_WORDS / QN_BLOCK)
#define QN_B_VIA_REGS (QN_FP8 || (QN_Q8 == 1))

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "qwen fused SwiGLU prefill GEMM needs sm_80 or newer: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
#endif
#if QN_Q8 > 1
#error "the fused SwiGLU GEMM has no int8 realization: only BF16, FP8 E4M3 and Q8_0 bf16_widen"
#endif

static_assert(QN_BK == 32, "the shared tile layout assumes a 32-element k step");
static_assert(QN_BM % 32 == 0, "block rows must be a multiple of the 32-row warp tile");
static_assert(QN_BN % 32 == 0, "block columns must be a multiple of the 32-column warp tile");
static_assert(QN_WARPS % QN_NW == 0, "the warp grid must tile the block");
static_assert(QN_BM / QN_MW == 32, "the warp tile is exactly 32 rows");
static_assert(QN_A_STEPS * 4 == 16, "stage A must be 16 floats per thread");
static_assert((QN_BN * QN_B_CHUNKS) % QN_BLOCK == 0, "stage B (16 B) must tile the block");
static_assert((QN_BN * (QN_BK / 2)) % QN_BLOCK == 0, "stage B (4 B) must tile the block");
static_assert(QN_BN * QN_B_WORDS % QN_BLOCK == 0, "stage B (widened) must tile the block");
static_assert(QN_GROUP % 4 == 0, "one packed word must never straddle a scale group");
static_assert(QN_BLOCK == QN_WARPS * 32, "one 32-lane warp per warp tile");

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

__device__ __forceinline__ void qn_cpasync16(unsigned dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void qn_cpasync4(unsigned dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}

__device__ __forceinline__ void qn_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void qn_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ unsigned qn_bf16x2(float lo, float hi) {
    unsigned short a, b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(a) : "f"(lo));
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(hi));
    return (unsigned)a | ((unsigned)b << 16);
}

__device__ __forceinline__ float qn_bits_to_f32(unsigned bits) {
    float f;
    asm("mov.b32 %0, %1;" : "=f"(f) : "r"(bits));
    return f;
}

__device__ __forceinline__ void qn_ldmatrix_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void qn_ldmatrix_x2(unsigned (&r)[2], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr));
}

__device__ __forceinline__ void qn_mma(float (&d)[4], const unsigned (&a)[4],
                                       const unsigned (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// exp2 with the hardware EX2 unit (<= 2^-22 relative error), the substitution the
// DSL tiling and native_attn_kernel.h make for exp().
__device__ __forceinline__ float qn_ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// silu(g) * u = (g / (1 + exp(-g))) * u in FP32 (the DSL's qwen_silu()).
__device__ __forceinline__ float qn_swiglu(float g, float u) {
    const float denom = 1.0f + qn_ex2(-g * QN_LOG2E);
    return (g / denom) * u;
}

#if QN_FP8
// E4M3 FN -> FP32, bit-identical to qwen_fp8_e4m3_to_f32_branchless() in
// dsl_ops.cpp (see the single-weight template for the derivation).
__device__ __forceinline__ float qn_e4m3(unsigned code) {
    const unsigned sign_bits = (code >> 7u) << 31u;
    const unsigned exp = (code >> 3u) & 0xFu;
    const unsigned mant = code & 0x7u;
    const float magic = qn_bits_to_f32(0x3C800000u);
    const float mag = qn_bits_to_f32(0x3C800000u | (mant << 20u)) - magic;
    const float sub = (code & 0x80u) ? -mag : mag;
    const float normal = qn_bits_to_f32(sign_bits | ((exp + 120u) << 23u) | (mant << 20u));
    const float finite = (exp == 0u) ? sub : normal;
    return (exp == 0xFu && mant == 0x7u) ? qn_bits_to_f32(sign_bits | 0x7FC00000u) : finite;
}
#endif// QN_FP8

#if QN_Q8
__device__ __forceinline__ int qn_sext8(unsigned code) {
    return static_cast<int>(code & 0x7Fu) - static_cast<int>(code & 0x80u);
}
#endif// QN_Q8

// ---------------------------------------------------------------------------
// staging (identical decode helpers to the single-weight realizations)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void qn_load_a_regs(float *regs, const float *__restrict__ x,
                                               unsigned tid, unsigned row0, unsigned k0,
                                               unsigned M, unsigned K, bool a4) {
    if (a4) {
#pragma unroll
        for (unsigned s = 0u; s < QN_A_STEPS; ++s) {
            const unsigned c = tid + s * QN_BLOCK;
            const unsigned r = c / QN_A_CHUNKS;
            const unsigned c4 = c % QN_A_CHUNKS;
            const unsigned m = row0 + r;
            const unsigned k = k0 + c4 * 4u;
            float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            if (m < M && k + 4u <= K) {
                const float *p = x + (size_t)m * K + k;
                asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                             : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
                             : "l"(p));
            } else if (m < M && k < K) {
                const float *p = x + (size_t)m * K + k;
                f0 = p[0];
                if (k + 1u < K) { f1 = p[1]; }
                if (k + 2u < K) { f2 = p[2]; }
                if (k + 3u < K) { f3 = p[3]; }
            }
            regs[4u * s + 0u] = f0;
            regs[4u * s + 1u] = f1;
            regs[4u * s + 2u] = f2;
            regs[4u * s + 3u] = f3;
        }
    } else {
#pragma unroll
        for (unsigned s = 0u; s < QN_A_STEPS; ++s) {
            const unsigned c = tid + s * QN_BLOCK;
            const unsigned r = c / QN_A_CHUNKS;
            const unsigned c4 = c % QN_A_CHUNKS;
            const unsigned m = row0 + r;
            const unsigned k = k0 + c4 * 4u;
            float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (m < M) {
                const float *p = x + (size_t)m * K + k;
#pragma unroll
                for (unsigned j = 0u; j < 4u; ++j) {
                    if (k + j < K) { f[j] = p[j]; }
                }
            }
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) { regs[4u * s + j] = f[j]; }
        }
    }
}

__device__ __forceinline__ void qn_store_a_regs(unsigned *sA, const float *regs, unsigned tid) {
#pragma unroll
    for (unsigned s = 0u; s < QN_A_STEPS; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / QN_A_CHUNKS;
        const unsigned c4 = c % QN_A_CHUNKS;
        unsigned *dst = sA + r * QN_STRIDE + c4 * 2u;
        dst[0] = qn_bf16x2(regs[4u * s + 0u], regs[4u * s + 1u]);
        dst[1] = qn_bf16x2(regs[4u * s + 2u], regs[4u * s + 3u]);
    }
}

// BF16 weight tile: the stored codes ARE the mma operands, so a whole 16-byte
// chunk (or a 4-byte word when K % 8 != 0) is one cp.async. Out-of-range rows and
// columns are zero filled.
__device__ __forceinline__ void qn_stage_b(unsigned *sB, const unsigned int *__restrict__ w,
                                           unsigned tid, unsigned n0, unsigned k0,
                                           unsigned N, unsigned K, bool b16) {
    const unsigned words_per_row = K >> 1u;
    if (b16) {
        constexpr unsigned steps = QN_BN * QN_B_CHUNKS / QN_BLOCK;
#pragma unroll
        for (unsigned s = 0u; s < steps; ++s) {
            const unsigned c = tid + s * QN_BLOCK;
            const unsigned r = c / QN_B_CHUNKS;
            const unsigned ck = c % QN_B_CHUNKS;
            const unsigned n = n0 + r;
            const unsigned k = k0 + ck * 8u;
            unsigned *dst = sB + r * QN_STRIDE + ck * 4u;
            if (n < N && k + 8u <= K) {
                qn_cpasync16(qn_smem_u32(dst), w + (size_t)n * words_per_row + (k >> 1u));
            } else {
                dst[0] = 0u;
                dst[1] = 0u;
                dst[2] = 0u;
                dst[3] = 0u;
            }
        }
    } else {
        constexpr unsigned steps = QN_BN * (QN_BK / 2) / QN_BLOCK;
#pragma unroll
        for (unsigned s = 0u; s < steps; ++s) {
            const unsigned c = tid + s * QN_BLOCK;
            const unsigned r = c / (QN_BK / 2);
            const unsigned ck = c % (QN_BK / 2);
            const unsigned n = n0 + r;
            const unsigned k = k0 + ck * 2u;
            unsigned *dst = sB + r * QN_STRIDE + ck;
            if (n < N && k + 2u <= K) {
                qn_cpasync4(qn_smem_u32(dst), w + (size_t)n * words_per_row + (k >> 1u));
            } else {
                dst[0] = 0u;
            }
        }
    }
}

#if QN_B_VIA_REGS
// Widened weight tile (FP8 E4M3 and Q8_0 bf16_widen): packed codes and per-group
// scales into registers one stage ahead, widened (and scaled) on the way into the
// BF16 shared tile - exactly the single-weight realization's qn_load_b_scaled_regs /
// qn_store_b_scaled_regs, called once per weight matrix of the pair.
__device__ __forceinline__ void qn_load_b_scaled_regs(unsigned (&words)[QN_B_STEPS],
                                                     float (&scales_out)[QN_B_STEPS],
                                                     const unsigned int *__restrict__ w,
                                                     const float *__restrict__ scales,
                                                     unsigned tid, unsigned n0, unsigned k0,
                                                     unsigned N, unsigned K) {
    const unsigned words_per_row = K >> 2u;
    const unsigned groups_per_row = (K + (QN_GROUP - 1u)) / QN_GROUP;
#pragma unroll
    for (unsigned s = 0u; s < QN_B_STEPS; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / QN_B_WORDS;
        const unsigned cw = c % QN_B_WORDS;
        const unsigned n = n0 + r;
        const unsigned k = k0 + cw * 4u;
        if (n < N && k + 4u <= K) {
            words[s] = w[(size_t)n * words_per_row + (k >> 2u)];
            scales_out[s] = scales[(size_t)n * groups_per_row + (k / QN_GROUP)];
        } else {
            words[s] = 0u;
            scales_out[s] = 0.0f;
        }
    }
}

__device__ __forceinline__ void qn_store_b_scaled_regs(unsigned *sB,
                                                       const unsigned (&words)[QN_B_STEPS],
                                                       const float (&scales_in)[QN_B_STEPS],
                                                       unsigned tid) {
#pragma unroll
    for (unsigned s = 0u; s < QN_B_STEPS; ++s) {
        const unsigned c = tid + s * QN_BLOCK;
        const unsigned r = c / QN_B_WORDS;
        const unsigned cw = c % QN_B_WORDS;
        const unsigned word = words[s];
        const float scale = scales_in[s];
#if QN_FP8
        const float v0 = qn_e4m3(word & 0xFFu) * scale;
        const float v1 = qn_e4m3((word >> 8u) & 0xFFu) * scale;
        const float v2 = qn_e4m3((word >> 16u) & 0xFFu) * scale;
        const float v3 = qn_e4m3((word >> 24u) & 0xFFu) * scale;
#else
        const float v0 = static_cast<float>(qn_sext8(word & 0xFFu)) * scale;
        const float v1 = static_cast<float>(qn_sext8((word >> 8u) & 0xFFu)) * scale;
        const float v2 = static_cast<float>(qn_sext8((word >> 16u) & 0xFFu)) * scale;
        const float v3 = static_cast<float>(qn_sext8((word >> 24u) & 0xFFu)) * scale;
#endif
        unsigned *dst = sB + r * QN_STRIDE + cw * 2u;
        dst[0] = qn_bf16x2(v0, v1);
        dst[1] = qn_bf16x2(v2, v3);
    }
}
#endif// QN_B_VIA_REGS

// The pair of mma D fragments of one output element -> y = silu(g) * u, written
// ONCE. Both quads accumulate the same 2 x m16 x 4 x n8 warp tile, so an element's
// gate and up values live at the same (lane, fragment) position.
__device__ __forceinline__ void qn_epilogue_swiglu(const float (&accg)[2][4][4],
                                                   const float (&accu)[2][4][4],
                                                   float *__restrict__ y,
                                                   unsigned wrow0, unsigned wcol0,
                                                   unsigned M, unsigned N) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned g = lane >> 2u;
    const unsigned tg = lane & 3u;
#pragma unroll
    for (unsigned mi = 0u; mi < 2u; ++mi) {
        const unsigned r_lo = wrow0 + mi * 16u + g;
        const unsigned r_hi = r_lo + 8u;
#pragma unroll
        for (unsigned ni = 0u; ni < 4u; ++ni) {
            const unsigned c = wcol0 + ni * 8u + tg * 2u;
            if (c < N) {
                if (r_lo < M) {
                    float *p = y + (size_t)r_lo * N + c;
                    p[0] = qn_swiglu(accg[mi][ni][0], accu[mi][ni][0]);
                    if (c + 1u < N) {
                        p[1] = qn_swiglu(accg[mi][ni][1], accu[mi][ni][1]);
                    }
                }
                if (r_hi < M) {
                    float *p = y + (size_t)r_hi * N + c;
                    p[0] = qn_swiglu(accg[mi][ni][2], accu[mi][ni][2]);
                    if (c + 1u < N) {
                        p[1] = qn_swiglu(accg[mi][ni][3], accu[mi][ni][3]);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(QN_BLOCK)
@ENTRY@(const float *__restrict__ x,
        const unsigned int *__restrict__ wg,
        const float *__restrict__ sg,
        const unsigned int *__restrict__ wu,
        const float *__restrict__ su,
        float *__restrict__ y,
        const unsigned int M,
        const unsigned int N,
        const unsigned int K) {
    __shared__ unsigned qn_sA[2][QN_BM * QN_STRIDE];
    __shared__ unsigned qn_sBg[2][QN_BN * QN_STRIDE];
    __shared__ unsigned qn_sBu[2][QN_BN * QN_STRIDE];

    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned warp_m = warp / QN_NW;
    const unsigned warp_n = warp % QN_NW;

    const unsigned row0 = blockIdx.x * QN_BM;
    const unsigned col0 = blockIdx.y * QN_BN;
    const unsigned wrow0 = row0 + warp_m * 32u;
    const unsigned wcol0 = col0 + warp_n * 32u;
    const bool active = (wrow0 < M) && (wcol0 < N);

    const unsigned kt = (K + (QN_BK - 1u)) / QN_BK;
    const bool a4 = (K & 3u) == 0u;
#if !QN_B_VIA_REGS
    const bool b16 = (K & 7u) == 0u;
#endif

    float regs[QN_A_STEPS * 4];
    float accg[2][4][4];
    float accu[2][4][4];
#if QN_B_VIA_REGS
    unsigned bg_words[QN_B_STEPS];
    float bg_scales[QN_B_STEPS];
    unsigned bu_words[QN_B_STEPS];
    float bu_scales[QN_B_STEPS];
#endif
#pragma unroll
    for (unsigned mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (unsigned ni = 0u; ni < 4u; ++ni) {
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) {
                accg[mi][ni][j] = 0.0f;
                accu[mi][ni][j] = 0.0f;
            }
        }
    }

    // Stage 0: ONE activation tile for the pair, the two weight tiles side by side.
    qn_load_a_regs(regs, x, tid, row0, 0u, M, K, a4);
#if QN_B_VIA_REGS
    qn_load_b_scaled_regs(bg_words, bg_scales, wg, sg, tid, col0, 0u, N, K);
    qn_load_b_scaled_regs(bu_words, bu_scales, wu, su, tid, col0, 0u, N, K);
#else
    qn_stage_b(qn_sBg[0], wg, tid, col0, 0u, N, K, b16);
    qn_stage_b(qn_sBu[0], wu, tid, col0, 0u, N, K, b16);
#endif
    qn_store_a_regs(qn_sA[0], regs, tid);
#if QN_B_VIA_REGS
    qn_store_b_scaled_regs(qn_sBg[0], bg_words, bg_scales, tid);
    qn_store_b_scaled_regs(qn_sBu[0], bu_words, bu_scales, tid);
#endif
    qn_commit();

    for (unsigned kb = 0u; kb < kt; ++kb) {
        const unsigned cur = kb & 1u;
        const unsigned nxt = cur ^ 1u;
        qn_wait_all();
        __syncthreads();

        const bool more = (kb + 1u < kt);
        if (more) {
            qn_load_a_regs(regs, x, tid, row0, (kb + 1u) * QN_BK, M, K, a4);
#if QN_B_VIA_REGS
            qn_load_b_scaled_regs(bg_words, bg_scales, wg, sg, tid, col0,
                                  (kb + 1u) * QN_BK, N, K);
            qn_load_b_scaled_regs(bu_words, bu_scales, wu, su, tid, col0,
                                  (kb + 1u) * QN_BK, N, K);
#else
            qn_stage_b(qn_sBg[nxt], wg, tid, col0, (kb + 1u) * QN_BK, N, K, b16);
            qn_stage_b(qn_sBu[nxt], wu, tid, col0, (kb + 1u) * QN_BK, N, K, b16);
#endif
            qn_commit();
        }

        if (active) {
            const unsigned *sA = qn_sA[cur];
            const unsigned *sBg = qn_sBg[cur];
            const unsigned *sBu = qn_sBu[cur];
            const unsigned rr = lane & 7u;
            const unsigned quad = lane >> 3u;
            const unsigned Half = (quad >> 1u) << 3u;
            const unsigned bhalf = (lane >> 3u) & 1u;
#pragma unroll
            for (unsigned kk = 0u; kk < QN_BK; kk += 16u) {
                // The A fragments are loaded ONCE per k step and feed both mmas:
                // that register reuse is the second half of the fusion win.
                unsigned af[2][4];
#pragma unroll
                for (unsigned mi = 0u; mi < 2u; ++mi) {
                    const unsigned row = warp_m * 32u + mi * 16u + ((quad & 1u) << 3u) + rr;
                    const unsigned col = kk + Half;
                    qn_ldmatrix_x4(af[mi], qn_smem_u32(sA + row * QN_STRIDE + (col >> 1u)));
                }
                unsigned bfg[4][2];
                unsigned bfu[4][2];
#pragma unroll
                for (unsigned ni = 0u; ni < 4u; ++ni) {
                    const unsigned row = warp_n * 32u + ni * 8u + rr;
                    const unsigned col = kk + (bhalf << 3u);
                    const unsigned offset = row * QN_STRIDE + (col >> 1u);
                    qn_ldmatrix_x2(bfg[ni], qn_smem_u32(sBg + offset));
                    qn_ldmatrix_x2(bfu[ni], qn_smem_u32(sBu + offset));
                }
#pragma unroll
                for (unsigned mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ++ni) {
                        qn_mma(accg[mi][ni], af[mi], bfg[ni]);
                        qn_mma(accu[mi][ni], af[mi], bfu[ni]);
                    }
                }
            }
        }

        if (more) {
            qn_store_a_regs(qn_sA[nxt], regs, tid);
#if QN_B_VIA_REGS
            qn_store_b_scaled_regs(qn_sBg[nxt], bg_words, bg_scales, tid);
            qn_store_b_scaled_regs(qn_sBu[nxt], bu_words, bu_scales, tid);
#endif
        }
    }

    qn_epilogue_swiglu(accg, accu, y, wrow0, wcol0, M, N);
}
)QNSWIGLU";

}// namespace luisa::inference::dsl

#endif// QWEN_NATIVE_GEMM_KERNEL_H

#include "inference/common/compat.h"
