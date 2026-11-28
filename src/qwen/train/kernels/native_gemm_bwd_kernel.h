#pragma once
// Standalone NVRTC source template for P2 training GEMMs. No CUDA headers are
// required; the PTX helpers mirror the proven inference native_gemm_kernel.h.
namespace luisa::qwen::train::kernels {

inline constexpr char native_gemm_bwd_cuda_template[] = R"QTCUDA(
#define QT_MODE @MODE@
#define QT_BM @BM@
#define QT_BN @BN@
#define QT_BK 32
#define QT_WARPS @WARPS@
#define QT_BLOCK (QT_WARPS * 32)
#define QT_NW (QT_BN / 32)
#define QT_MW (QT_WARPS / QT_NW)
#define QT_STRIDE (QT_BK / 2 + 4)
#define QT_A_STEPS (QT_BM * (QT_BK / 2) / QT_BLOCK)
#define QT_B_STEPS (QT_BN * (QT_BK / 2) / QT_BLOCK)
#define QT_DB_STEPS (QT_BN * (QT_BK / 2) / QT_BLOCK)
#define QT_DB16_STEPS (QT_BN * (QT_BK / 8) / QT_BLOCK)
#define QT_DSTRIDE (QT_BN / 2 + 4)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "P2 training GEMM requires sm_80+ BF16 mma.sync"
#endif
static_assert(QT_BK == 32, "fixed k step");
static_assert(QT_BM % 32 == 0 && QT_BN % 32 == 0, "32x32 warp tiles");
static_assert(QT_WARPS % QT_NW == 0 && QT_BM / QT_MW == 32, "warp grid");
static_assert(QT_BM * (QT_BK / 2) % QT_BLOCK == 0, "A staging");
static_assert(QT_BN * (QT_BK / 2) % QT_BLOCK == 0, "B staging");

__device__ __forceinline__ unsigned qt_smem(const void *ptr) {
    unsigned addr;
    asm("{\n\t.reg .u64 qt_ptr;\n\tcvta.to.shared.u64 qt_ptr, %1;\n\tcvt.u32.u64 %0, qt_ptr;\n\t}"
        : "=r"(addr) : "l"(ptr));
    return addr;
}
__device__ __forceinline__ void qt_cpasync16(unsigned dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void qt_cpasync4(unsigned dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void qt_commit() { asm volatile("cp.async.commit_group;" ::); }
__device__ __forceinline__ void qt_wait_all() { asm volatile("cp.async.wait_group 0;" ::); }
__device__ __forceinline__ unsigned qt_bf16x2(float lo, float hi) {
    unsigned short a, b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(a) : "f"(lo));
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(hi));
    return (unsigned)a | ((unsigned)b << 16);
}
__device__ __forceinline__ void qt_ldmatrix_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void qt_ldmatrix_x2(unsigned (&r)[2], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void qt_ldmatrix_x2_trans(unsigned (&r)[2], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void qt_mma(float (&d)[4], const unsigned (&a)[4],
                                       const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Natural A stage used by forward and dgrad. Four scalars are packed as two BF16
// words; arbitrary strides, column offsets and ragged reduction tails are exact.
__device__ __forceinline__ void qt_stage_a(unsigned *sA, const float *__restrict__ a,
                                            unsigned tid, unsigned row0, unsigned k0,
                                            unsigned rows, unsigned reduction,
                                            unsigned stride, unsigned offset) {
#pragma unroll
    for (unsigned s = 0u; s < QT_A_STEPS; ++s) {
        const unsigned p = tid + s * QT_BLOCK;
        const unsigned r = p / (QT_BK / 2);
        const unsigned kw = p % (QT_BK / 2);
        const unsigned row = row0 + r;
        const unsigned k = k0 + kw * 2u;
        float f0 = 0.0f, f1 = 0.0f;
        if (row < rows && k < reduction) {
            const unsigned long long base = (unsigned long long)row * stride + offset + k;
            f0 = a[base];
            if (k + 1u < reduction) { f1 = a[base + 1ull]; }
        }
        sA[r * QT_STRIDE + kw] = qt_bf16x2(f0, f1);
    }
}

// Forward B: packed W[N,K] rows are already in the exact [output][reduction]
// layout expected by ldmatrix/mma.row.col.
__device__ __forceinline__ void qt_stage_b_forward(unsigned *sB,
                                                    const unsigned *__restrict__ w,
                                                    unsigned tid, unsigned col0,
                                                    unsigned k0, unsigned n, unsigned k) {
    const unsigned words_per_row = k >> 1u;
#pragma unroll
    for (unsigned s = 0u; s < QT_B_STEPS; ++s) {
        const unsigned p = tid + s * QT_BLOCK;
        const unsigned r = p / (QT_BK / 2);
        const unsigned kw = p % (QT_BK / 2);
        const unsigned gn = col0 + r;
        const unsigned gk = k0 + kw * 2u;
        unsigned word = 0u;
        if (gn < n && gk < k) {
            word = w[(unsigned long long)gn * words_per_row + (gk >> 1u)];
            if (gk + 1u >= k) { word &= 0xFFFFu; }
        }
        sB[r * QT_STRIDE + kw] = word;
    }
}

// Dgrad B is W[N,K] in natural row-major form. cp.async stages whole packed
// words and ldmatrix.trans below produces the column-major mma B fragment,
// avoiding both a shared-memory transpose and duplicate 16-bit global reads.
__device__ __forceinline__ void qt_stage_b_dgrad(unsigned *sB,
                                                  const unsigned *__restrict__ w,
                                                  unsigned tid, unsigned col0,
                                                  unsigned n0, unsigned n, unsigned k) {
    const unsigned words_per_row = k >> 1u;
    if ((k & 7u) == 0u) {
#pragma unroll
        for (unsigned s = 0u; s < QT_DB16_STEPS; ++s) {
            const unsigned p = tid + s * QT_BLOCK;
            const unsigned r = p / (QT_BN / 8);
            const unsigned ck = p % (QT_BN / 8);
            const unsigned gn = n0 + r;
            const unsigned gk = col0 + ck * 8u;
            unsigned *dst = sB + r * QT_DSTRIDE + ck * 4u;
            if (gn < n && gk < k) {
                qt_cpasync16(qt_smem(dst), w + (unsigned long long)gn * words_per_row + (gk >> 1u));
            } else {
                dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
            }
        }
    } else {
#pragma unroll
        for (unsigned s = 0u; s < QT_DB_STEPS; ++s) {
            const unsigned p = tid + s * QT_BLOCK;
            const unsigned r = p / (QT_BN / 2);
            const unsigned kw = p % (QT_BN / 2);
            const unsigned gn = n0 + r;
            const unsigned gk = col0 + kw * 2u;
            unsigned *dst = sB + r * QT_DSTRIDE + kw;
            if (gn < n && gk < k) {
                qt_cpasync4(qt_smem(dst), w + (unsigned long long)gn * words_per_row + (gk >> 1u));
            } else {
                *dst = 0u;
            }
        }
    }
}

// Wgrad A/B: both FP32 sources are RNE-rounded once at the shared boundary and
// transposed into [output][reduction/2]. No float atomic is used anywhere.
__device__ __forceinline__ void qt_stage_wgrad_a(unsigned *sA,
                                                  const float *__restrict__ dy,
                                                  unsigned tid, unsigned row0,
                                                  unsigned m0, unsigned m_end,
                                                  unsigned n, unsigned stride,
                                                  unsigned offset) {
#pragma unroll
    for (unsigned s = 0u; s < QT_A_STEPS; ++s) {
        const unsigned p = tid + s * QT_BLOCK;
        const unsigned mpair = p / QT_BM;
        const unsigned r = p % QT_BM;
        const unsigned gm = m0 + mpair * 2u;
        const unsigned gn = row0 + r;
        float f0 = 0.0f, f1 = 0.0f;
        if (gn < n) {
            if (gm < m_end) { f0 = dy[(unsigned long long)gm * stride + offset + gn]; }
            if (gm + 1u < m_end) { f1 = dy[(unsigned long long)(gm + 1u) * stride + offset + gn]; }
        }
        sA[r * QT_STRIDE + mpair] = qt_bf16x2(f0, f1);
    }
}
__device__ __forceinline__ void qt_stage_wgrad_b(unsigned *sB,
                                                  const float *__restrict__ x,
                                                  unsigned tid, unsigned col0,
                                                  unsigned m0, unsigned m_end,
                                                  unsigned k) {
#pragma unroll
    for (unsigned s = 0u; s < QT_B_STEPS; ++s) {
        const unsigned p = tid + s * QT_BLOCK;
        const unsigned mpair = p / QT_BN;
        const unsigned c = p % QT_BN;
        const unsigned gm = m0 + mpair * 2u;
        const unsigned gk = col0 + c;
        float f0 = 0.0f, f1 = 0.0f;
        if (gk < k) {
            if (gm < m_end) { f0 = x[(unsigned long long)gm * k + gk]; }
            if (gm + 1u < m_end) { f1 = x[(unsigned long long)(gm + 1u) * k + gk]; }
        }
        sB[c * QT_STRIDE + mpair] = qt_bf16x2(f0, f1);
    }
}

__device__ __forceinline__ void qt_epilogue(float (&acc)[2][4][4],
                                             float *__restrict__ out,
                                             unsigned wrow0, unsigned wcol0,
                                             unsigned out_m, unsigned out_n,
                                             unsigned out_stride, unsigned out_offset,
                                             unsigned accumulate) {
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
            if (c < out_n) {
                if (r_lo < out_m) {
                    const unsigned long long i0 = (unsigned long long)r_lo * out_stride + out_offset + c;
                    float v0 = acc[mi][ni][0];
                    float v1 = acc[mi][ni][1];
                    if (accumulate != 0u) {
                        v0 += out[i0];
                        if (c + 1u < out_n) { v1 += out[i0 + 1ull]; }
                    }
                    out[i0] = v0;
                    if (c + 1u < out_n) { out[i0 + 1ull] = v1; }
                }
                if (r_hi < out_m) {
                    const unsigned long long i1 = (unsigned long long)r_hi * out_stride + out_offset + c;
                    float v2 = acc[mi][ni][2];
                    float v3 = acc[mi][ni][3];
                    if (accumulate != 0u) {
                        v2 += out[i1];
                        if (c + 1u < out_n) { v3 += out[i1 + 1ull]; }
                    }
                    out[i1] = v2;
                    if (c + 1u < out_n) { out[i1 + 1ull] = v3; }
                }
            }
        }
    }
}

#if QT_MODE == 2
extern "C" __global__ void __launch_bounds__(QT_BLOCK)
@ENTRY@(const float *__restrict__ dy, const float *__restrict__ x,
        float *__restrict__ dw, const unsigned M, const unsigned N, const unsigned K,
        const unsigned dy_stride, const unsigned dy_col_offset,
        const unsigned m_begin, const unsigned m_end, const unsigned accumulate) {
#else
extern "C" __global__ void __launch_bounds__(QT_BLOCK)
@ENTRY@(const float *__restrict__ a, const unsigned *__restrict__ w,
        float *__restrict__ out, const unsigned M, const unsigned N, const unsigned K,
        const unsigned stride, const unsigned offset,
        const unsigned range_begin, const unsigned range_end, const unsigned accumulate) {
#endif
    __shared__ unsigned qt_sA[2][QT_BM * QT_STRIDE];
    __shared__ unsigned qt_sB[2][QT_BN * QT_STRIDE];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned warp_m = warp / QT_NW;
    const unsigned warp_n = warp % QT_NW;
    const unsigned row0 = blockIdx.x * QT_BM;
    const unsigned col0 = blockIdx.y * QT_BN;
    const unsigned wrow0 = row0 + warp_m * 32u;
    const unsigned wcol0 = col0 + warp_n * 32u;
#if QT_MODE != 0
    const unsigned slice = blockIdx.z;
#endif
#if QT_MODE == 2
    const unsigned out_m = N, out_n = K;
    const unsigned actual_begin = gridDim.z > 1u ? slice * m_end : m_begin;
    const unsigned actual_end = gridDim.z > 1u ?
        (actual_begin + m_end < M ? actual_begin + m_end : M) : m_end;
    const unsigned reduction = actual_end - actual_begin;
    const unsigned red0 = actual_begin;
    const unsigned reduction_end = actual_end;
#else
    #if QT_MODE == 1
    const unsigned out_m = M, out_n = K;
    const unsigned actual_begin = gridDim.z > 1u ? slice * range_end : range_begin;
    const unsigned actual_end = gridDim.z > 1u ?
        (actual_begin + range_end < N ? actual_begin + range_end : N) : range_end;
    const unsigned reduction = actual_end - actual_begin;
    const unsigned reduction_end = actual_end;
    #else
    const unsigned out_m = M, out_n = N;
    const unsigned reduction = K;
    #endif
    #if QT_MODE == 1
    const unsigned red0 = actual_begin;
    #else
    const unsigned red0 = 0u;
    #endif
#endif
    const bool active = wrow0 < out_m && wcol0 < out_n;
    const unsigned kt = (reduction + QT_BK - 1u) / QT_BK;
    float acc[2][4][4];
#pragma unroll
    for (unsigned mi = 0u; mi < 2u; ++mi) {
#pragma unroll
        for (unsigned ni = 0u; ni < 4u; ++ni) {
#pragma unroll
            for (unsigned j = 0u; j < 4u; ++j) { acc[mi][ni][j] = 0.0f; }
        }
    }

#if QT_MODE == 2
    qt_stage_wgrad_a(qt_sA[0], dy, tid, row0, red0, reduction_end, N, dy_stride, dy_col_offset);
    qt_stage_wgrad_b(qt_sB[0], x, tid, col0, red0, reduction_end, K);
#elif QT_MODE == 1
    qt_stage_a(qt_sA[0], a, tid, row0, red0, M, reduction_end, stride, offset);
    qt_stage_b_dgrad(qt_sB[0], w, tid, col0, red0, reduction_end, K);
#else
    qt_stage_a(qt_sA[0], a, tid, row0, red0, M, K, K, 0u);
    qt_stage_b_forward(qt_sB[0], w, tid, col0, red0, N, K);
#endif
    qt_commit();

    for (unsigned kb = 0u; kb < kt; ++kb) {
        qt_wait_all();
        __syncthreads();
        const unsigned cur = kb & 1u;
        const unsigned nxt = cur ^ 1u;
        const bool more = kb + 1u < kt;
        if (more) {
            const unsigned next_red = red0 + (kb + 1u) * QT_BK;
#if QT_MODE == 2
            qt_stage_wgrad_a(qt_sA[nxt], dy, tid, row0, next_red, reduction_end, N, dy_stride, dy_col_offset);
            qt_stage_wgrad_b(qt_sB[nxt], x, tid, col0, next_red, reduction_end, K);
#elif QT_MODE == 1
            qt_stage_a(qt_sA[nxt], a, tid, row0, next_red, M, reduction_end, stride, offset);
            qt_stage_b_dgrad(qt_sB[nxt], w, tid, col0, next_red, reduction_end, K);
#else
            qt_stage_a(qt_sA[nxt], a, tid, row0, next_red, M, K, K, 0u);
            qt_stage_b_forward(qt_sB[nxt], w, tid, col0, next_red, N, K);
#endif
            qt_commit();
        }
        if (active) {
            const unsigned *sA = qt_sA[cur];
            const unsigned *sB = qt_sB[cur];
            const unsigned rr = lane & 7u;
            const unsigned quad = lane >> 3u;
            const unsigned half = (quad >> 1u) << 3u;
            const unsigned bhalf = (lane >> 3u) & 1u;
#pragma unroll
            for (unsigned kk = 0u; kk < QT_BK; kk += 16u) {
                unsigned af[2][4];
#pragma unroll
                for (unsigned mi = 0u; mi < 2u; ++mi) {
                    const unsigned row = warp_m * 32u + mi * 16u + ((quad & 1u) << 3u) + rr;
                    qt_ldmatrix_x4(af[mi], qt_smem(sA + row * QT_STRIDE + ((kk + half) >> 1u)));
                }
                unsigned bf[4][2];
#pragma unroll
                for (unsigned ni = 0u; ni < 4u; ++ni) {
#if QT_MODE == 1
                    const unsigned row = kk + (bhalf << 3u) + rr;
                    const unsigned col = (warp_n * 32u + ni * 8u) >> 1u;
                    qt_ldmatrix_x2_trans(bf[ni], qt_smem(sB + row * QT_DSTRIDE + col));
#else
                    const unsigned row = warp_n * 32u + ni * 8u + rr;
                    qt_ldmatrix_x2(bf[ni], qt_smem(sB + row * QT_STRIDE + ((kk + (bhalf << 3u)) >> 1u)));
#endif
                }
#pragma unroll
                for (unsigned mi = 0u; mi < 2u; ++mi) {
#pragma unroll
                    for (unsigned ni = 0u; ni < 4u; ++ni) { qt_mma(acc[mi][ni], af[mi], bf[ni]); }
                }
            }
        }
        __syncthreads();
    }
#if QT_MODE == 2
    qt_epilogue(acc, dw + (unsigned long long)slice * N * K,
                wrow0, wcol0, N, K, K, 0u, accumulate);
#elif QT_MODE == 1
    qt_epilogue(acc, out + (unsigned long long)slice * M * K,
                wrow0, wcol0, M, K, K, 0u, accumulate);
#else
    qt_epilogue(acc, out, wrow0, wcol0, M, N, stride, offset, 0u);
#endif
}
)QTCUDA";

}// namespace luisa::qwen::train::kernels
