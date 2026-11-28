#pragma once
// CUDA C++ source for deterministic tiled FlashAttention-2 training. NVRTC
// compiles one of three entry points selected by @MODE@: gated forward, dK/dV,
// or dQ. No CUDA headers are included by the generated translation unit.

namespace luisa::qwen::train::kernels {

inline constexpr char native_attn_bwd_cuda_template[] = R"QNCUDA(
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "Qwen training FlashAttention requires sm_80 BF16 mma.sync"
#endif

#define QN_MODE @MODE@
#define QN_HD 256
#define QN_QT 16
#define QN_KT 16
#define QN_DKKT 32
#define QN_HS 264
#define QN_SS 24
#define QN_FLOOR (-3.0e38f)
#define QN_LOG2E 1.4426950408889634f
#define QN_LN2 0.6931471805599453f

__device__ __forceinline__ unsigned short qn_bf(float x) {
    unsigned short y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned qn_pack(unsigned short lo, unsigned short hi) {
    return (unsigned)lo | ((unsigned)hi << 16);
}
__device__ __forceinline__ unsigned qn_bf2(float lo, float hi) {
    unsigned y;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(y) : "f"(hi), "f"(lo));
    return y;
}
__device__ __forceinline__ float qn_ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float qn_lg2(float x) {
    float y;
    asm("lg2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float qn_sigmoid(float x) {
    return 1.0f / (1.0f + qn_ex2(-x * QN_LOG2E));
}
__device__ __forceinline__ float qn_qmax(float x) {
    float y;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(y) : "f"(x));
    x = x > y ? x : y;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(y) : "f"(x));
    return x > y ? x : y;
}
__device__ __forceinline__ float qn_qsum(float x) {
    float y;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 0x1f, 0xffffffff;" : "=f"(y) : "f"(x));
    x += y;
    asm volatile("shfl.sync.bfly.b32 %0, %1, 2, 0x1f, 0xffffffff;" : "=f"(y) : "f"(x));
    return x + y;
}
__device__ __forceinline__ void qn_mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Convert a [rows,256] FP32 global tile to padded BF16 shared rows.
__device__ __forceinline__ void qn_stage(unsigned short *dst, const float *src,
                                         unsigned row0, unsigned rows, unsigned head,
                                         unsigned heads, unsigned tokens, unsigned tid,
                                         unsigned block) {
    for (unsigned c = tid; c < rows * (QN_HD / 4); c += block) {
        const unsigned r = c / (QN_HD / 4);
        const unsigned d = (c % (QN_HD / 4)) * 4;
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (row0 + r < tokens) {
            const unsigned long long p = ((unsigned long long)(row0 + r) * heads + head) * QN_HD + d;
            x0 = src[p]; x1 = src[p + 1]; x2 = src[p + 2]; x3 = src[p + 3];
        }
        unsigned short *out = dst + r * QN_HS + d;
        out[0] = qn_bf(x0); out[1] = qn_bf(x1); out[2] = qn_bf(x2); out[3] = qn_bf(x3);
    }
}

// Global FP32 row-major A fragment (16 rows, one 16-channel k step).
__device__ __forceinline__ void qn_load_global_a(unsigned (&a)[4], const float *src,
        unsigned row0, unsigned head, unsigned heads, unsigned channel,
        unsigned lane, unsigned tokens) {
    const unsigned g = lane >> 2, t = lane & 3;
    const unsigned r0 = row0 + g, r1 = r0 + 8, d = channel + 2 * t;
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    if (r0 < tokens) {
        const unsigned long long p = ((unsigned long long)r0 * heads + head) * QN_HD + d;
        x0 = src[p]; x1 = src[p + 1]; x2 = src[p + 8]; x3 = src[p + 9];
    }
    if (r1 < tokens) {
        const unsigned long long p = ((unsigned long long)r1 * heads + head) * QN_HD + d;
        y0 = src[p]; y1 = src[p + 1]; y2 = src[p + 8]; y3 = src[p + 9];
    }
    a[0] = qn_bf2(x0, x1); a[1] = qn_bf2(y0, y1);
    a[2] = qn_bf2(x2, x3); a[3] = qn_bf2(y2, y3);
}

// Shared row-major A fragment.
__device__ __forceinline__ void qn_load_a(unsigned (&a)[4], const unsigned short *src,
                                          unsigned stride, unsigned row, unsigned col,
                                          unsigned lane) {
    const unsigned g = lane >> 2, t = lane & 3;
    const unsigned k = col + 2 * t;
    a[0] = qn_pack(src[(row + g) * stride + k], src[(row + g) * stride + k + 1]);
    a[1] = qn_pack(src[(row + g + 8) * stride + k], src[(row + g + 8) * stride + k + 1]);
    a[2] = qn_pack(src[(row + g) * stride + k + 8], src[(row + g) * stride + k + 9]);
    a[3] = qn_pack(src[(row + g + 8) * stride + k + 8], src[(row + g + 8) * stride + k + 9]);
}

// B fragment for Q*K^T: eight K rows, sixteen channels.
__device__ __forceinline__ void qn_load_b_t(unsigned (&b)[2], const unsigned short *src,
        unsigned stride, unsigned key, unsigned channel, unsigned lane) {
    const unsigned g = lane >> 2, t = lane & 3;
    const unsigned r = key + g, k = channel + 2 * t;
    b[0] = qn_pack(src[r * stride + k], src[r * stride + k + 1]);
    b[1] = qn_pack(src[r * stride + k + 8], src[r * stride + k + 9]);
}

// B fragment for A(16 query/key rows)*B(16 reduction rows,8 output channels).
__device__ __forceinline__ void qn_load_b(unsigned (&b)[2], const unsigned short *src,
        unsigned stride, unsigned reduction, unsigned channel, unsigned lane) {
    const unsigned g = lane >> 2, t = lane & 3;
    const unsigned r = reduction + 2 * t, c = channel + g;
    b[0] = qn_pack(src[r * stride + c], src[(r + 1) * stride + c]);
    b[1] = qn_pack(src[(r + 8) * stride + c], src[(r + 9) * stride + c]);
}

// A fragment equal to the transpose of a shared [16,16] row-major tile.
__device__ __forceinline__ void qn_load_a_transpose(unsigned (&a)[4], const unsigned short *src,
                                                    unsigned stride, unsigned lane) {
    const unsigned g = lane >> 2, t = lane & 3;
    const unsigned r = 2 * t;
    a[0] = qn_pack(src[r * stride + g], src[(r + 1) * stride + g]);
    a[1] = qn_pack(src[r * stride + g + 8], src[(r + 1) * stride + g + 8]);
    a[2] = qn_pack(src[(r + 8) * stride + g], src[(r + 9) * stride + g]);
    a[3] = qn_pack(src[(r + 8) * stride + g + 8], src[(r + 9) * stride + g + 8]);
}

__device__ __forceinline__ void qn_store_d(float *dst, const float (&d)[4], unsigned stride,
                                           unsigned n, unsigned lane) {
    const unsigned g = lane >> 2, t = lane & 3;
    dst[g * stride + n + 2 * t] = d[0];
    dst[g * stride + n + 2 * t + 1] = d[1];
    dst[(g + 8) * stride + n + 2 * t] = d[2];
    dst[(g + 8) * stride + n + 2 * t + 1] = d[3];
}

__device__ __forceinline__ bool qn_doc_tile(unsigned lane, unsigned keys,
        const int *qdoc, const int *kdoc, unsigned q0, unsigned qrows, unsigned qend,
        unsigned k0, unsigned key_end, unsigned use_docs) {
    bool match = false;
    if (use_docs != 0 && lane < keys && k0 + lane < key_end) {
        const int doc = kdoc[lane];
        for (unsigned r = 0; r < qrows; ++r) {
            if (q0 + r < qend && qdoc[r] == doc) { match = true; }
        }
    }
    return use_docs == 0 || __any_sync(0xffffffffu, match);
}

#if QN_MODE == 0 || QN_MODE == 2
// MODE 0: gated forward. MODE 2: dQ. One 64-thread CTA owns a query tile/head;
// its two warps split head_dim into 128-channel halves.
#if QN_MODE == 0
extern "C" __global__ void __launch_bounds__(64, 1)
qwen_train_flash_attn_fwd(const float *q, const float *k, const float *v,
                          const float *gate, const int *doc_ids, float *out,
                          float *o_raw, float *lse, unsigned tokens, unsigned q_heads,
                          unsigned kv_heads, float scale, unsigned use_doc_ids) {
#else
extern "C" __global__ void __launch_bounds__(64, 1)
qwen_train_flash_attn_bwd_dq(const float *q, const float *k, const float *v,
                             const float *do_raw, const float *lse, const int *doc_ids,
                             const float *row_d, float *dq, unsigned tokens, unsigned q_heads,
                             unsigned kv_heads, float scale, unsigned use_doc_ids) {
#endif
    extern __shared__ unsigned qn_raw[];
    unsigned short *sK = reinterpret_cast<unsigned short *>(qn_raw);
    unsigned short *sV = sK + QN_KT * QN_HS;
    float *sS = reinterpret_cast<float *>(sV + QN_KT * QN_HS);
    float *sDP = sS + 2 * QN_QT * QN_SS;
    int *sQDoc = reinterpret_cast<int *>(sDP + (QN_MODE == 2 ? 2 * QN_QT * QN_SS : 0));
    int *sKDoc = sQDoc + QN_QT;

    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3;
    const unsigned row0 = blockIdx.x * QN_QT, h = blockIdx.y;
    const unsigned kvh = h / (q_heads / kv_heads), half = warp;
    const unsigned row_last = row0 + QN_QT - 1 < tokens ? row0 + QN_QT - 1 : tokens - 1;
    const unsigned key_end = row_last + 1;
    const unsigned r0 = row0 + g, r1 = r0 + 8;
    if (tid < QN_QT) { sQDoc[tid] = row0 + tid < tokens ? doc_ids[row0 + tid] : 0; }

    unsigned qf[8][4];
#if QN_MODE == 2
    unsigned df[8][4];
#endif
#pragma unroll
    for (unsigned s = 0; s < 8; ++s) {
        qn_load_global_a(qf[s], q, row0, h, q_heads, half * 128 + s * 16, lane, tokens);
#if QN_MODE == 2
        qn_load_global_a(df[s], do_raw, row0, h, q_heads, half * 128 + s * 16, lane, tokens);
#endif
    }
#if QN_MODE == 0
    float acc[16][4];
    float run_m[2] = {QN_FLOOR, QN_FLOOR}, run_l[2] = {0.0f, 0.0f};
#else
    float acc[16][4];
    const float lse0 = r0 < tokens ? lse[r0 * q_heads + h] : 0.0f;
    const float lse1 = r1 < tokens ? lse[r1 * q_heads + h] : 0.0f;
    const float rd0 = r0 < tokens ? row_d[r0 * q_heads + h] : 0.0f;
    const float rd1 = r1 < tokens ? row_d[r1 * q_heads + h] : 0.0f;
#endif
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    }

    for (unsigned k0 = 0; k0 < key_end; k0 += QN_KT) {
        qn_stage(sK, k, k0, QN_KT, kvh, kv_heads, tokens, tid, 64);
        qn_stage(sV, v, k0, QN_KT, kvh, kv_heads, tokens, tid, 64);
        if (tid < QN_KT) { sKDoc[tid] = k0 + tid < tokens ? doc_ids[k0 + tid] : 0; }
        __syncthreads();
        if (!qn_doc_tile(lane, QN_KT, sQDoc, sKDoc, row0, QN_QT, tokens,
                         k0, key_end, use_doc_ids)) {
            __syncthreads();
            continue;
        }
        float sc[2][4];
#if QN_MODE == 2
        float dp[2][4];
#endif
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            for (unsigned z = 0; z < 4; ++z) {
                sc[j][z] = 0.0f;
#if QN_MODE == 2
                dp[j][z] = 0.0f;
#endif
            }
        }
#pragma unroll
        for (unsigned s = 0; s < 8; ++s) {
#pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                unsigned bk[2];
                qn_load_b_t(bk, sK, QN_HS, j * 8, half * 128 + s * 16, lane);
                qn_mma(sc[j], qf[s], bk);
#if QN_MODE == 2
                unsigned bv[2];
                qn_load_b_t(bv, sV, QN_HS, j * 8, half * 128 + s * 16, lane);
                qn_mma(dp[j], df[s], bv);
#endif
            }
        }
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            qn_store_d(sS + half * QN_QT * QN_SS, sc[j], QN_SS, j * 8, lane);
#if QN_MODE == 2
            qn_store_d(sDP + half * QN_QT * QN_SS, dp[j], QN_SS, j * 8, lane);
#endif
        }
        __syncthreads();

        const unsigned other = half ^ 1;
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned key = k0 + j * 8 + 2 * t;
            float *ss0 = sS + other * QN_QT * QN_SS + g * QN_SS + j * 8 + 2 * t;
            float *ss1 = sS + other * QN_QT * QN_SS + (g + 8) * QN_SS + j * 8 + 2 * t;
            sc[j][0] = (sc[j][0] + ss0[0]) * scale;
            sc[j][1] = (sc[j][1] + ss0[1]) * scale;
            sc[j][2] = (sc[j][2] + ss1[0]) * scale;
            sc[j][3] = (sc[j][3] + ss1[1]) * scale;
            bool vis0 = key <= r0 && key < key_end;
            bool vis1 = key + 1 <= r0 && key + 1 < key_end;
            bool vis2 = key <= r1 && key < key_end;
            bool vis3 = key + 1 <= r1 && key + 1 < key_end;
            if (use_doc_ids != 0) {
                const int qd0 = r0 < tokens ? doc_ids[r0] : 0;
                const int qd1 = r1 < tokens ? doc_ids[r1] : 0;
                vis0 = vis0 && doc_ids[key] == qd0;
                vis1 = vis1 && doc_ids[key + 1] == qd0;
                vis2 = vis2 && doc_ids[key] == qd1;
                vis3 = vis3 && doc_ids[key + 1] == qd1;
            }
            if (!vis0) sc[j][0] = QN_FLOOR;
            if (!vis1) sc[j][1] = QN_FLOOR;
            if (!vis2) sc[j][2] = QN_FLOOR;
            if (!vis3) sc[j][3] = QN_FLOOR;
#if QN_MODE == 2
            float *dp0 = sDP + other * QN_QT * QN_SS + g * QN_SS + j * 8 + 2 * t;
            float *dp1 = sDP + other * QN_QT * QN_SS + (g + 8) * QN_SS + j * 8 + 2 * t;
            dp[j][0] += dp0[0]; dp[j][1] += dp0[1];
            dp[j][2] += dp1[0]; dp[j][3] += dp1[1];
            const float p0 = vis0 ? qn_ex2((sc[j][0] - lse0) * QN_LOG2E) : 0.0f;
            const float p1 = vis1 ? qn_ex2((sc[j][1] - lse0) * QN_LOG2E) : 0.0f;
            const float p2 = vis2 ? qn_ex2((sc[j][2] - lse1) * QN_LOG2E) : 0.0f;
            const float p3 = vis3 ? qn_ex2((sc[j][3] - lse1) * QN_LOG2E) : 0.0f;
            sc[j][0] = scale * p0 * (dp[j][0] - rd0);
            sc[j][1] = scale * p1 * (dp[j][1] - rd0);
            sc[j][2] = scale * p2 * (dp[j][2] - rd1);
            sc[j][3] = scale * p3 * (dp[j][3] - rd1);
#endif
        }
#if QN_MODE == 0
        float tm0 = QN_FLOOR, tm1 = QN_FLOOR;
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            tm0 = tm0 > (sc[j][0] > sc[j][1] ? sc[j][0] : sc[j][1]) ? tm0 : (sc[j][0] > sc[j][1] ? sc[j][0] : sc[j][1]);
            tm1 = tm1 > (sc[j][2] > sc[j][3] ? sc[j][2] : sc[j][3]) ? tm1 : (sc[j][2] > sc[j][3] ? sc[j][2] : sc[j][3]);
        }
        tm0 = qn_qmax(tm0); tm1 = qn_qmax(tm1);
        const float m0 = run_m[0] > tm0 ? run_m[0] : tm0;
        const float m1 = run_m[1] > tm1 ? run_m[1] : tm1;
        const float c0 = qn_ex2((run_m[0] - m0) * QN_LOG2E);
        const float c1 = qn_ex2((run_m[1] - m1) * QN_LOG2E);
        run_m[0] = m0; run_m[1] = m1;
        float l0 = 0.0f, l1 = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            sc[j][0] = qn_ex2((sc[j][0] - m0) * QN_LOG2E);
            sc[j][1] = qn_ex2((sc[j][1] - m0) * QN_LOG2E);
            sc[j][2] = qn_ex2((sc[j][2] - m1) * QN_LOG2E);
            sc[j][3] = qn_ex2((sc[j][3] - m1) * QN_LOG2E);
            l0 += sc[j][0] + sc[j][1]; l1 += sc[j][2] + sc[j][3];
        }
        run_l[0] = run_l[0] * c0 + qn_qsum(l0);
        run_l[1] = run_l[1] * c1 + qn_qsum(l1);
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            acc[i][0] *= c0; acc[i][1] *= c0; acc[i][2] *= c1; acc[i][3] *= c1;
        }
#endif
        unsigned pa[4];
        pa[0] = qn_bf2(sc[0][0], sc[0][1]); pa[1] = qn_bf2(sc[0][2], sc[0][3]);
        pa[2] = qn_bf2(sc[1][0], sc[1][1]); pa[3] = qn_bf2(sc[1][2], sc[1][3]);
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            unsigned b[2];
#if QN_MODE == 0
            qn_load_b(b, sV, QN_HS, 0, half * 128 + i * 8, lane);
#else
            qn_load_b(b, sK, QN_HS, 0, half * 128 + i * 8, lane);
#endif
            qn_mma(acc[i], pa, b);
        }
        __syncthreads();
    }

#if QN_MODE == 0
    const float inv0 = 1.0f / run_l[0], inv1 = 1.0f / run_l[1];
    if (half == 0 && t == 0) {
        if (r0 < tokens) { lse[r0 * q_heads + h] = run_m[0] + qn_lg2(run_l[0]) * QN_LN2; }
        if (r1 < tokens) { lse[r1 * q_heads + h] = run_m[1] + qn_lg2(run_l[1]) * QN_LN2; }
    }
#endif
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned d = half * 128 + i * 8 + 2 * t;
        if (r0 < tokens) {
            const unsigned long long p = ((unsigned long long)r0 * q_heads + h) * QN_HD + d;
#if QN_MODE == 0
            const float x0 = acc[i][0] * inv0, x1 = acc[i][1] * inv0;
            o_raw[p] = x0; o_raw[p + 1] = x1;
            out[p] = x0 * qn_sigmoid(gate[p]); out[p + 1] = x1 * qn_sigmoid(gate[p + 1]);
#else
            dq[p] = acc[i][0]; dq[p + 1] = acc[i][1];
#endif
        }
        if (r1 < tokens) {
            const unsigned long long p = ((unsigned long long)r1 * q_heads + h) * QN_HD + d;
#if QN_MODE == 0
            const float x0 = acc[i][2] * inv1, x1 = acc[i][3] * inv1;
            o_raw[p] = x0; o_raw[p + 1] = x1;
            out[p] = x0 * qn_sigmoid(gate[p]); out[p + 1] = x1 * qn_sigmoid(gate[p + 1]);
#else
            dq[p] = acc[i][2]; dq[p + 1] = acc[i][3];
#endif
        }
    }
}
#else
// MODE 1: one 256-thread CTA owns (kv_head,32 keys). Four warps compute S,
// four compute dP; eight warps then each own 16x64 dK and dV accumulators.
extern "C" __global__ void __launch_bounds__(256, 1)
qwen_train_flash_attn_bwd_dkdv(const float *q, const float *k, const float *v,
                               const float *do_raw, const float *lse, const int *doc_ids,
                               const float *row_d, float *dk, float *dv,
                               unsigned tokens, unsigned q_heads, unsigned kv_heads,
                               float scale, unsigned use_doc_ids) {
    extern __shared__ unsigned qn_raw[];
    unsigned short *sK = reinterpret_cast<unsigned short *>(qn_raw);
    unsigned short *sV = sK + QN_DKKT * QN_HS;
    unsigned short *sQ = sV + QN_DKKT * QN_HS;
    unsigned short *sD = sQ + QN_QT * QN_HS;
    float *sS = reinterpret_cast<float *>(sD + QN_QT * QN_HS);
    float *sDP = sS + 4 * QN_QT * QN_SS;
    unsigned short *sP = reinterpret_cast<unsigned short *>(sDP + 4 * QN_QT * QN_SS);
    unsigned short *sDS = sP + 2 * QN_QT * QN_SS;
    int *sQDoc = reinterpret_cast<int *>(sDS + 2 * QN_QT * QN_SS);
    int *sKDoc = sQDoc + QN_QT;

    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned g = lane >> 2, t = lane & 3;
    const unsigned kv0 = blockIdx.x * QN_DKKT, kvh = blockIdx.y;
    const unsigned ratio = q_heads / kv_heads;
    qn_stage(sK, k, kv0, QN_DKKT, kvh, kv_heads, tokens, tid, 256);
    qn_stage(sV, v, kv0, QN_DKKT, kvh, kv_heads, tokens, tid, 256);
    if (tid < QN_DKKT) { sKDoc[tid] = kv0 + tid < tokens ? doc_ids[kv0 + tid] : 0; }

    const unsigned out_kvhalf = warp >> 2, out_quarter = warp & 3;
    float ak[8][4], av[8][4];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        for (unsigned z = 0; z < 4; ++z) { ak[i][z] = av[i][z] = 0.0f; }
    }
    __syncthreads();

    for (unsigned h = kvh * ratio; h < (kvh + 1) * ratio; ++h) {
        for (unsigned q0 = kv0; q0 < tokens; q0 += QN_QT) {
            qn_stage(sQ, q, q0, QN_QT, h, q_heads, tokens, tid, 256);
            qn_stage(sD, do_raw, q0, QN_QT, h, q_heads, tokens, tid, 256);
            if (tid < QN_QT) { sQDoc[tid] = q0 + tid < tokens ? doc_ids[q0 + tid] : 0; }
            __syncthreads();
            if (qn_doc_tile(lane, QN_DKKT, sQDoc, sKDoc, q0, QN_QT, tokens,
                            kv0, tokens, use_doc_ids)) {
                const unsigned score_kvhalf = (warp >> 1) & 1;
                const unsigned score_half = warp & 1;
                const unsigned short *a_src = warp < 4 ? sQ : sD;
                const unsigned short *b_src = warp < 4 ? sK : sV;
                float sc[2][4];
                for (unsigned j = 0; j < 2; ++j) {
                    for (unsigned z = 0; z < 4; ++z) { sc[j][z] = 0.0f; }
                }
#pragma unroll
                for (unsigned s = 0; s < 8; ++s) {
                    unsigned a[4];
                    qn_load_a(a, a_src, QN_HS, 0, score_half * 128 + s * 16, lane);
#pragma unroll
                    for (unsigned j = 0; j < 2; ++j) {
                        unsigned b[2];
                        qn_load_b_t(b, b_src, QN_HS, score_kvhalf * 16 + j * 8,
                                    score_half * 128 + s * 16, lane);
                        qn_mma(sc[j], a, b);
                    }
                }
                float *part = (warp < 4 ? sS : sDP) +
                              (score_half * 2 + score_kvhalf) * QN_QT * QN_SS;
                for (unsigned j = 0; j < 2; ++j) { qn_store_d(part, sc[j], QN_SS, j * 8, lane); }
                __syncthreads();

                if (warp < 2) {
                    const unsigned khalf = warp;
                    unsigned short *p_out = sP + khalf * QN_QT * QN_SS;
                    unsigned short *ds_out = sDS + khalf * QN_QT * QN_SS;
#pragma unroll
                    for (unsigned j = 0; j < 2; ++j) {
                        for (unsigned z = 0; z < 4; ++z) {
                            const unsigned rr = g + (z >= 2 ? 8 : 0);
                            const unsigned cc = j * 8 + 2 * t + (z & 1);
                            const unsigned qi = q0 + rr, kj = kv0 + khalf * 16 + cc;
                            float sv = 0.0f, dv = 0.0f;
                            for (unsigned hh = 0; hh < 2; ++hh) {
                                const unsigned off = (hh * 2 + khalf) * QN_QT * QN_SS + rr * QN_SS + cc;
                                sv += sS[off]; dv += sDP[off];
                            }
                            bool visible = qi < tokens && kj < tokens && kj <= qi;
                            if (use_doc_ids != 0 && visible) { visible = doc_ids[qi] == doc_ids[kj]; }
                            const unsigned row = qi * q_heads + h;
                            const float p = visible ? qn_ex2((sv * scale - lse[row]) * QN_LOG2E) : 0.0f;
                            const float ds = visible ? scale * p * (dv - row_d[row]) : 0.0f;
                            p_out[rr * QN_SS + cc] = qn_bf(p);
                            ds_out[rr * QN_SS + cc] = qn_bf(ds);
                        }
                    }
                }
                __syncthreads();

                unsigned pa[4], da[4];
                qn_load_a_transpose(pa, sP + out_kvhalf * QN_QT * QN_SS, QN_SS, lane);
                qn_load_a_transpose(da, sDS + out_kvhalf * QN_QT * QN_SS, QN_SS, lane);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    unsigned qb[2], db[2];
                    qn_load_b(qb, sQ, QN_HS, 0, out_quarter * 64 + i * 8, lane);
                    qn_load_b(db, sD, QN_HS, 0, out_quarter * 64 + i * 8, lane);
                    qn_mma(ak[i], da, qb);
                    qn_mma(av[i], pa, db);
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned d = out_quarter * 64 + i * 8 + 2 * t;
        const unsigned j0 = kv0 + out_kvhalf * 16 + g, j1 = j0 + 8;
        if (j0 < tokens) {
            const unsigned long long p = ((unsigned long long)j0 * kv_heads + kvh) * QN_HD + d;
            dk[p] = ak[i][0]; dk[p + 1] = ak[i][1]; dv[p] = av[i][0]; dv[p + 1] = av[i][1];
        }
        if (j1 < tokens) {
            const unsigned long long p = ((unsigned long long)j1 * kv_heads + kvh) * QN_HD + d;
            dk[p] = ak[i][2]; dk[p + 1] = ak[i][3]; dv[p] = av[i][2]; dv[p + 1] = av[i][3];
        }
    }
}
#endif
)QNCUDA";

}// namespace luisa::qwen::train::kernels
