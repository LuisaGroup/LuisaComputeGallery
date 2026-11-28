#pragma once
// CUDA C++ source for the deterministic, chunk-16 GDN training WY/UT path.
// The preparation stage uses the proven BF16 hi/lo three-MMA formulation for
// K*K^T and Q*K^T. State propagation and triangular solves stay in FP32.
namespace luisa::qwen::train::kernels {

inline constexpr char native_gdn_bwd_cuda_template[] = R"QGT_CUDA(
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#error "qwen training GDN requires sm_80 or newer"
#endif

#define QG_MODE @MODE@
#define QG_C 16u
#define QG_D 128u
#define QG_V 32u
#define QG_BLOCK 256u
#define QG_DP 136u
#define QG_LOG2E 1.4426950408889634f

__device__ __forceinline__ unsigned qg_smem_u32(const void *ptr) {
    unsigned addr;
    asm("{\n\t.reg .u64 qg_ptr;\n\tcvta.to.shared.u64 qg_ptr, %1;\n\tcvt.u32.u64 %0, qg_ptr;\n\t}"
        : "=r"(addr) : "l"(ptr));
    return addr;
}
__device__ __forceinline__ void qg_ldmatrix_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void qg_ldmatrix_x2(unsigned (&r)[2], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
__device__ __forceinline__ void qg_mma(float (&d)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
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
__device__ __forceinline__ float qg_exp(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x * QG_LOG2E));
    return y;
}
__device__ __forceinline__ void qg_split1(unsigned short *hi, unsigned short *lo, float x) {
    const unsigned h = qg_bf16x2(x, 0.f);
    const unsigned short hs = (unsigned short)(h & 0xFFFFu);
    *hi = hs;
    *lo = (unsigned short)(qg_bf16x2(x - qg_bf2f(hs), 0.f) & 0xFFFFu);
}
__device__ __forceinline__ void qg_ld_a(unsigned (&r)[4], const unsigned short *base,
                                        unsigned r0, unsigned c0, unsigned lane) {
    const unsigned row = r0 + (lane & 7u) + ((lane >> 3u) & 1u) * 8u;
    const unsigned col = c0 + ((lane >> 4u) & 1u) * 8u;
    qg_ldmatrix_x4(r, qg_smem_u32(base + row * QG_DP + col));
}
__device__ __forceinline__ void qg_ld_b_nk(unsigned (&r)[2], const unsigned short *base,
                                           unsigned n0, unsigned k0, unsigned lane) {
    const unsigned row = n0 + (lane & 7u);
    const unsigned col = k0 + ((lane >> 3u) & 1u) * 8u;
    qg_ldmatrix_x2(r, qg_smem_u32(base + row * QG_DP + col));
}
__device__ __forceinline__ void qg_prod3(float (&acc)[4],
                                         const unsigned short *ah, const unsigned short *al,
                                         const unsigned short *bh, const unsigned short *bl,
                                         unsigned n0, unsigned k0, unsigned lane) {
    unsigned a_hi[4], a_lo[4], b_hi[2], b_lo[2];
    qg_ld_a(a_hi, ah, 0u, k0, lane);
    qg_ld_a(a_lo, al, 0u, k0, lane);
    qg_ld_b_nk(b_hi, bh, n0, k0, lane);
    qg_ld_b_nk(b_lo, bl, n0, k0, lane);
    qg_mma(acc, a_lo, b_hi);
    qg_mma(acc, a_hi, b_lo);
    qg_mma(acc, a_hi, b_hi);
}

// The union makes every entry point request the same 44 KiB dynamic tile while
// keeping all per-stage layouts disjoint and below the portable 48 KiB budget.
union QgShared {
    struct {
        unsigned short qh[QG_C * QG_DP], ql[QG_C * QG_DP];
        unsigned short kh[QG_C * QG_DP], kl[QG_C * QG_DP];
        float gram[2u * QG_C * QG_C];
        float T[QG_C * QG_C], P[QG_C * QG_C], M[QG_C * QG_C];
        float alpha[QG_C], scale[QG_C], prefix[QG_C], seg[QG_C], reset[QG_C], beta[QG_C];
    } prep;
    struct {
        float state[QG_D * QG_V];
        float q[QG_C * QG_D], k[QG_C * QG_D];
        float u[QG_C * QG_V], rhs[QG_C * QG_V];
        float s0k[QG_C * QG_V], s0q[QG_C * QG_V];
    } fwd;
    struct {
        float ds[QG_D * QG_V];
        float q[QG_C * QG_D], k[QG_C * QG_D];
        float u[QG_C * QG_V], rhs[QG_C * QG_V], drhs[QG_C * QG_V];
        float s0k[QG_C * QG_V], s0q[QG_C * QG_V], ds1k[QG_C * QG_V];
    } bwd;
    struct {
        union {
            struct {
                float dout[QG_C * QG_D], u[QG_C * QG_D], drhs[QG_C * QG_D];
                float tile[QG_D * QG_V];
            } io;
            struct { float q[QG_C * QG_D], k[QG_C * QG_D]; } qk;
        };
        float dP[QG_C * QG_C], dM[QG_C * QG_C];
        float dprefix[QG_C], cs[QG_C], reduction[QG_BLOCK];
    } intra;
};
extern __shared__ __align__(16) unsigned char qg_raw_smem[];

#if QG_MODE == 0
extern "C" __global__ void __launch_bounds__(QG_BLOCK)
qwen_train_gdn_prep(const float *__restrict__ q, const float *__restrict__ k,
                    const float *__restrict__ beta, const float *__restrict__ g,
                    const int *__restrict__ doc_ids, float *__restrict__ token_meta,
                    float *__restrict__ chunk_meta, float *__restrict__ out_t,
                    float *__restrict__ out_p, float *__restrict__ out_m,
                    const unsigned int tokens, const unsigned int v_heads,
                    const unsigned int qk_heads, const unsigned int use_doc_ids) {
    QgShared &sm = *reinterpret_cast<QgShared *>(qg_raw_smem);
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const unsigned h = blockIdx.x % v_heads, c = blockIdx.x / v_heads;
    const unsigned t0 = c * QG_C, valid = min(QG_C, tokens - t0);
    const unsigned qkh = h % qk_heads;
    const unsigned gate_n = tokens * v_heads;
    const unsigned chunk = c * v_heads + h;
    for (unsigned idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
        const unsigned i = idx / QG_D, d = idx % QG_D;
        float qx = 0.f, kx = 0.f;
        if (i < valid) {
            const unsigned long long row = ((unsigned long long)(t0 + i) * qk_heads + qkh) * QG_D + d;
            qx = q[row]; kx = k[row];
        }
        qg_split1(sm.prep.qh + i * QG_DP + d, sm.prep.ql + i * QG_DP + d, qx);
        qg_split1(sm.prep.kh + i * QG_DP + d, sm.prep.kl + i * QG_DP + d, kx);
    }
    if (tid == 0u) {
        unsigned seg = 0u, reset0 = 0u;
        float prefix = 0.f;
        for (unsigned i = 0u; i < QG_C; ++i) {
            const unsigned t = t0 + i;
            unsigned reset = 0u;
            if (i < valid && use_doc_ids != 0u && t > 0u) {
                reset = doc_ids[t] != doc_ids[t - 1u] ? 1u : 0u;
            }
            if (i == 0u) { reset0 = reset; }
            if (i < valid) {
                if (reset != 0u) {
                    seg += (i == 0u) ? 0u : 1u;
                    prefix = 0.f;
                } else {
                    prefix += g[t * v_heads + h];
                }
            }
            sm.prep.seg[i] = (float)seg;
            sm.prep.reset[i] = (float)reset;
            sm.prep.prefix[i] = prefix;
            sm.prep.beta[i] = i < valid ? beta[t * v_heads + h] : 0.f;
            if (i < valid) { token_meta[4u * gate_n + t0 * v_heads + h + i * v_heads] = (float)reset; }
        }
        const unsigned last = valid - 1u;
        const unsigned last_seg = (unsigned)sm.prep.seg[last];
        chunk_meta[chunk] = (last_seg == 0u && reset0 == 0u) ? qg_exp(sm.prep.prefix[last]) : 0.f;
        for (unsigned i = 0u; i < QG_C; ++i) {
            const unsigned ti = (t0 + i) * v_heads + h;
            const float alpha = (i < valid && (unsigned)sm.prep.seg[i] == 0u && reset0 == 0u) ? qg_exp(sm.prep.prefix[i]) : 0.f;
            const float scale = (i < valid && (unsigned)sm.prep.seg[i] == last_seg) ? qg_exp(sm.prep.prefix[last] - sm.prep.prefix[i]) : 0.f;
            sm.prep.alpha[i] = alpha; sm.prep.scale[i] = scale;
            if (i < valid) {
                token_meta[ti] = alpha;
                token_meta[gate_n + ti] = scale;
                token_meta[2u * gate_n + ti] = sm.prep.prefix[i];
                token_meta[3u * gate_n + ti] = sm.prep.seg[i];
            }
        }
    }
    __syncthreads();
    // Four m16n8 tile tasks: two K*K^T and two Q*K^T. Each product retains
    // al*bh + ah*bl + ah*bh, dropping only the second-order lo*lo term.
    if (warp < 4u) {
        const bool gram_k = warp < 2u;
        const unsigned n0 = (warp & 1u) * 8u;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (unsigned kb = 0u; kb < QG_D; kb += 16u) {
            qg_prod3(acc, gram_k ? sm.prep.kh : sm.prep.qh,
                     gram_k ? sm.prep.kl : sm.prep.ql,
                     sm.prep.kh, sm.prep.kl, n0, kb, lane);
        }
        const unsigned gi = lane >> 2u, tj = (lane & 3u) * 2u;
        for (unsigned i = 0u; i < 4u; i += 2u) {
            const unsigned rr = gi + (i >> 1u) * 8u, cc = n0 + tj;
            for (unsigned z = 0u; z < 2u; ++z) {
                const unsigned col = cc + z, idx = rr * QG_C + col;
                const bool same = sm.prep.seg[rr] == sm.prep.seg[col];
                const float decay = qg_exp(sm.prep.prefix[rr] - sm.prep.prefix[col]);
                if (gram_k) {
                    sm.prep.M[idx] = (rr < valid && col < rr && same) ? sm.prep.beta[rr] * acc[i + z] * decay : 0.f;
                } else {
                    sm.prep.P[idx] = (rr < valid && col <= rr && same) ? acc[i + z] * decay : 0.f;
                }
            }
        }
    }
    __syncthreads();
    // Exact unit-lower-triangular inversion, column by column in FP32.
    if (tid == 0u) {
        for (unsigned i = 0u; i < QG_C; ++i) {
            for (unsigned j = 0u; j < QG_C; ++j) { sm.prep.T[i * QG_C + j] = i == j ? 1.f : 0.f; }
        }
        for (unsigned col = 0u; col < QG_C; ++col) {
            for (unsigned row = col + 1u; row < QG_C; ++row) {
                float sum = 0.f;
                for (unsigned p = col; p < row; ++p) { sum += sm.prep.M[row * QG_C + p] * sm.prep.T[p * QG_C + col]; }
                sm.prep.T[row * QG_C + col] = -sum;
            }
        }
    }
    __syncthreads();
    for (unsigned idx = tid; idx < QG_C * QG_C; idx += QG_BLOCK) {
        const unsigned long long base = (unsigned long long)chunk * QG_C * QG_C + idx;
        out_t[base] = sm.prep.T[idx]; out_p[base] = sm.prep.P[idx]; out_m[base] = sm.prep.M[idx];
    }
}
#elif QG_MODE == 1
extern "C" __global__ void __launch_bounds__(QG_BLOCK)
qwen_train_gdn_fwd(const float *__restrict__ q, const float *__restrict__ k,
                   const float *__restrict__ v, const float *__restrict__ beta,
                   const float *__restrict__ initial_state, const float *__restrict__ in_t,
                   const float *__restrict__ in_p, const float *__restrict__ token_meta,
                   const float *__restrict__ chunk_meta, float *__restrict__ chunk_states,
                   float *__restrict__ out, float *__restrict__ final_state,
                   const unsigned int tokens, const unsigned int v_heads,
                   const unsigned int qk_heads) {
    QgShared &sm = *reinterpret_cast<QgShared *>(qg_raw_smem);
    const unsigned tid = threadIdx.x;
    const unsigned slice = blockIdx.x & 3u, h = blockIdx.x >> 2u, v0 = slice * QG_V;
    const unsigned qkh = h % qk_heads, gate_n = tokens * v_heads;
    const unsigned chunks = (tokens + QG_C - 1u) / QG_C;
    const unsigned long long state_base = (unsigned long long)h * QG_D * QG_D;
    for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
        const unsigned kr = idx / QG_V, vv = idx % QG_V;
        sm.fwd.state[idx] = initial_state[state_base + (unsigned long long)kr * QG_D + v0 + vv];
    }
    __syncthreads();
    for (unsigned c = 0u; c < chunks; ++c) {
        const unsigned t0 = c * QG_C, valid = min(QG_C, tokens - t0), chunk = c * v_heads + h;
        const unsigned long long cs_base = (unsigned long long)chunk * QG_D * QG_D;
        const unsigned long long mat_base = (unsigned long long)chunk * QG_C * QG_C;
        for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            const unsigned kr = idx / QG_V, vv = idx % QG_V;
            chunk_states[cs_base + (unsigned long long)kr * QG_D + v0 + vv] = sm.fwd.state[idx];
        }
        for (unsigned idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
            const unsigned i = idx / QG_D, d = idx % QG_D;
            float qx = 0.f, kx = 0.f;
            if (i < valid) {
                const unsigned long long row = ((unsigned long long)(t0 + i) * qk_heads + qkh) * QG_D + d;
                qx = q[row]; kx = k[row];
            }
            sm.fwd.q[idx] = qx; sm.fwd.k[idx] = kx;
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            const unsigned i = idx / QG_V, vv = idx % QG_V;
            float sk = 0.f, sq = 0.f;
            for (unsigned p = 0u; p < QG_D; ++p) {
                const float sv = sm.fwd.state[p * QG_V + vv];
                sk += sv * sm.fwd.k[i * QG_D + p];
                sq += sv * sm.fwd.q[i * QG_D + p];
            }
            sm.fwd.s0k[idx] = sk; sm.fwd.s0q[idx] = sq;
            const unsigned ti = (t0 + i) * v_heads + h;
            const float bv = i < valid ? beta[ti] : 0.f;
            const float vv0 = i < valid ? v[((unsigned long long)(t0 + i) * v_heads + h) * QG_D + v0 + vv] : 0.f;
            sm.fwd.rhs[idx] = bv * (vv0 - (i < valid ? token_meta[ti] : 0.f) * sk);
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            const unsigned i = idx / QG_V, vv = idx % QG_V;
            float x = 0.f;
            for (unsigned j = 0u; j < QG_C; ++j) { x += in_t[mat_base + i * QG_C + j] * sm.fwd.rhs[j * QG_V + vv]; }
            sm.fwd.u[idx] = x;
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            const unsigned i = idx / QG_V, vv = idx % QG_V;
            if (i < valid) {
                const unsigned ti = (t0 + i) * v_heads + h;
                float x = token_meta[ti] * sm.fwd.s0q[idx];
                for (unsigned j = 0u; j < QG_C; ++j) { x += in_p[mat_base + i * QG_C + j] * sm.fwd.u[j * QG_V + vv]; }
                out[((unsigned long long)(t0 + i) * v_heads + h) * QG_D + v0 + vv] = x;
            }
        }
        __syncthreads();
        const float end_decay = chunk_meta[chunk];
        for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            const unsigned kr = idx / QG_V, vv = idx % QG_V;
            float x = end_decay * sm.fwd.state[idx];
            for (unsigned i = 0u; i < QG_C; ++i) {
                const unsigned ti = (t0 + i) * v_heads + h;
                x += (i < valid ? token_meta[gate_n + ti] : 0.f) * sm.fwd.k[i * QG_D + kr] * sm.fwd.u[i * QG_V + vv];
            }
            sm.fwd.state[idx] = x;
        }
        __syncthreads();
    }
    for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
        const unsigned kr = idx / QG_V, vv = idx % QG_V;
        final_state[state_base + (unsigned long long)kr * QG_D + v0 + vv] = sm.fwd.state[idx];
    }
}
#elif QG_MODE == 2
extern "C" __global__ void __launch_bounds__(QG_BLOCK)
qwen_train_gdn_bwd_sweep(const float *__restrict__ q, const float *__restrict__ k,
                         const float *__restrict__ v, const float *__restrict__ beta,
                         const float *__restrict__ dout, const float *__restrict__ chunk_states,
                         const float *__restrict__ in_t, const float *__restrict__ in_p,
                         const float *__restrict__ token_meta, const float *__restrict__ chunk_meta,
                         float *__restrict__ ds_chunks, float *__restrict__ out_u,
                         float *__restrict__ out_drhs, float *__restrict__ proj,
                         float *__restrict__ dv, float *__restrict__ d_initial_state,
                         const unsigned int tokens, const unsigned int v_heads,
                         const unsigned int qk_heads) {
    QgShared &sm = *reinterpret_cast<QgShared *>(qg_raw_smem);
    const unsigned tid = threadIdx.x;
    const unsigned slice = blockIdx.x & 3u, h = blockIdx.x >> 2u, v0 = slice * QG_V;
    const unsigned qkh = h % qk_heads, gate_n = tokens * v_heads;
    const unsigned chunks = (tokens + QG_C - 1u) / QG_C;
    const unsigned long long row_n = (unsigned long long)tokens * v_heads * QG_D;
    for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) { sm.bwd.ds[idx] = 0.f; }
    __syncthreads();
    for (unsigned rc = 0u; rc < chunks; ++rc) {
        const unsigned c = chunks - 1u - rc, t0 = c * QG_C, valid = min(QG_C, tokens - t0);
        const unsigned chunk = c * v_heads + h;
        const unsigned long long state_base = (unsigned long long)chunk * QG_D * QG_D;
        const unsigned long long mat_base = (unsigned long long)chunk * QG_C * QG_C;
        for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            const unsigned kr = idx / QG_V, vv = idx % QG_V;
            ds_chunks[state_base + (unsigned long long)kr * QG_D + v0 + vv] = sm.bwd.ds[idx];
        }
        for (unsigned idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
            const unsigned i = idx / QG_D, d = idx % QG_D;
            float qx = 0.f, kx = 0.f;
            if (i < valid) {
                const unsigned long long row = ((unsigned long long)(t0 + i) * qk_heads + qkh) * QG_D + d;
                qx = q[row]; kx = k[row];
            }
            sm.bwd.q[idx] = qx; sm.bwd.k[idx] = kx;
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            const unsigned i = idx / QG_V, vv = idx % QG_V;
            float sk = 0.f, sq = 0.f, dk = 0.f;
            for (unsigned p = 0u; p < QG_D; ++p) {
                const float s0 = chunk_states[state_base + (unsigned long long)p * QG_D + v0 + vv];
                sk += s0 * sm.bwd.k[i * QG_D + p];
                sq += s0 * sm.bwd.q[i * QG_D + p];
                dk += sm.bwd.ds[p * QG_V + vv] * sm.bwd.k[i * QG_D + p];
            }
            sm.bwd.s0k[idx] = sk; sm.bwd.s0q[idx] = sq; sm.bwd.ds1k[idx] = dk;
            const unsigned long long pr = ((unsigned long long)(t0 + i) * v_heads + h) * QG_D + v0 + vv;
            if (i < valid) { proj[pr] = sk; proj[row_n + pr] = sq; proj[2u * row_n + pr] = dk; }
            const unsigned ti = (t0 + i) * v_heads + h;
            const float vv0 = i < valid ? v[((unsigned long long)(t0 + i) * v_heads + h) * QG_D + v0 + vv] : 0.f;
            sm.bwd.rhs[idx] = (i < valid ? beta[ti] : 0.f) * (vv0 - (i < valid ? token_meta[ti] : 0.f) * sk);
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            const unsigned i = idx / QG_V, vv = idx % QG_V;
            float x = 0.f;
            for (unsigned j = 0u; j < QG_C; ++j) { x += in_t[mat_base + i * QG_C + j] * sm.bwd.rhs[j * QG_V + vv]; }
            sm.bwd.u[idx] = x;
            if (i < valid) { out_u[((unsigned long long)(t0 + i) * v_heads + h) * QG_D + v0 + vv] = x; }
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            const unsigned i = idx / QG_V, vv = idx % QG_V;
            const unsigned ti = (t0 + i) * v_heads + h;
            float x = (i < valid ? token_meta[gate_n + ti] : 0.f) * sm.bwd.ds1k[idx];
            for (unsigned t = 0u; t < QG_C; ++t) {
                const float dov = t < valid ? dout[((unsigned long long)(t0 + t) * v_heads + h) * QG_D + v0 + vv] : 0.f;
                x += in_p[mat_base + t * QG_C + i] * dov;
            }
            sm.bwd.rhs[idx] = x; // rhs storage is now du
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_V; idx += QG_BLOCK) {
            const unsigned i = idx / QG_V, vv = idx % QG_V;
            float x = 0.f;
            for (unsigned t = 0u; t < QG_C; ++t) { x += in_t[mat_base + t * QG_C + i] * sm.bwd.rhs[t * QG_V + vv]; }
            sm.bwd.drhs[idx] = x;
            const unsigned long long row = ((unsigned long long)(t0 + i) * v_heads + h) * QG_D + v0 + vv;
            if (i < valid) {
                out_drhs[row] = x;
                dv[row] = beta[(t0 + i) * v_heads + h] * x;
            }
        }
        __syncthreads();
        const float end_decay = chunk_meta[chunk];
        for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            const unsigned kr = idx / QG_V, vv = idx % QG_V;
            float x = end_decay * sm.bwd.ds[idx];
            for (unsigned i = 0u; i < QG_C; ++i) {
                const unsigned ti = (t0 + i) * v_heads + h;
                const float alpha = i < valid ? token_meta[ti] : 0.f, bv = i < valid ? beta[ti] : 0.f;
                const float dov = i < valid ? dout[((unsigned long long)(t0 + i) * v_heads + h) * QG_D + v0 + vv] : 0.f;
                x += alpha * sm.bwd.q[i * QG_D + kr] * dov;
                x -= bv * alpha * sm.bwd.k[i * QG_D + kr] * sm.bwd.drhs[i * QG_V + vv];
            }
            sm.bwd.ds[idx] = x;
        }
        __syncthreads();
    }
    for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
        const unsigned kr = idx / QG_V, vv = idx % QG_V;
        d_initial_state[(unsigned long long)h * QG_D * QG_D + (unsigned long long)kr * QG_D + v0 + vv] = sm.bwd.ds[idx];
    }
}
#else
extern "C" __global__ void __launch_bounds__(QG_BLOCK)
qwen_train_gdn_bwd_intra(const float *__restrict__ q, const float *__restrict__ k,
                         const float *__restrict__ v, const float *__restrict__ beta,
                         const float *__restrict__ dout, const float *__restrict__ chunk_states,
                         const float *__restrict__ ds_chunks, const float *__restrict__ in_p,
                         const float *__restrict__ in_m, const float *__restrict__ token_meta,
                         const float *__restrict__ chunk_meta, const float *__restrict__ in_u,
                         const float *__restrict__ in_drhs, const float *__restrict__ proj,
                         float *__restrict__ dq_vh, float *__restrict__ dk_vh,
                         float *__restrict__ dbeta, float *__restrict__ dg,
                         const unsigned int tokens, const unsigned int v_heads,
                         const unsigned int qk_heads) {
    QgShared &sm = *reinterpret_cast<QgShared *>(qg_raw_smem);
    const unsigned tid = threadIdx.x;
    const unsigned h = blockIdx.x % v_heads, c = blockIdx.x / v_heads;
    const unsigned t0 = c * QG_C, valid = min(QG_C, tokens - t0), qkh = h % qk_heads;
    const unsigned gate_n = tokens * v_heads, chunk = c * v_heads + h;
    const unsigned long long state_base = (unsigned long long)chunk * QG_D * QG_D;
    const unsigned long long mat_base = (unsigned long long)chunk * QG_C * QG_C;
    const unsigned long long row_n = (unsigned long long)tokens * v_heads * QG_D;
    for (unsigned idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
        const unsigned i = idx / QG_D, d = idx % QG_D;
        float dx = 0.f, ux = 0.f, rx = 0.f;
        if (i < valid) {
            const unsigned long long vr = ((unsigned long long)(t0 + i) * v_heads + h) * QG_D + d;
            dx = dout[vr]; ux = in_u[vr]; rx = in_drhs[vr];
        }
        sm.intra.io.dout[idx] = dx; sm.intra.io.u[idx] = ux; sm.intra.io.drhs[idx] = rx;
    }
    __syncthreads();
    for (unsigned idx = tid; idx < QG_C * QG_C; idx += QG_BLOCK) {
        const unsigned i = idx / QG_C, j = idx % QG_C;
        float dp = 0.f, dm = 0.f;
        for (unsigned d = 0u; d < QG_D; ++d) {
            dp += sm.intra.io.dout[i * QG_D + d] * sm.intra.io.u[j * QG_D + d];
            dm -= sm.intra.io.drhs[i * QG_D + d] * sm.intra.io.u[j * QG_D + d];
        }
        const bool same = i < valid && j < valid &&
                          token_meta[3u * gate_n + (t0 + i) * v_heads + h] == token_meta[3u * gate_n + (t0 + j) * v_heads + h];
        sm.intra.dP[idx] = (i < valid && j <= i && same) ? dp : 0.f;
        sm.intra.dM[idx] = (i < valid && j < i && same) ? dm : 0.f;
    }
    __syncthreads();
    // S0 @ dOut^T and S0 @ d_rhs^T, streamed in coalesced 128x32 tiles.
    for (unsigned vt = 0u; vt < QG_D; vt += QG_V) {
        for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            const unsigned d = idx / QG_V, vv = idx % QG_V;
            sm.intra.io.tile[idx] = chunk_states[state_base + (unsigned long long)d * QG_D + vt + vv];
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
            const unsigned i = idx / QG_D, d = idx % QG_D;
            if (i < valid) {
                float sd = 0.f, sr = 0.f;
                for (unsigned vv = 0u; vv < QG_V; ++vv) {
                    const float sv = sm.intra.io.tile[d * QG_V + vv];
                    sd += sv * sm.intra.io.dout[i * QG_D + vt + vv];
                    sr += sv * sm.intra.io.drhs[i * QG_D + vt + vv];
                }
                const unsigned ti = (t0 + i) * v_heads + h;
                const float alpha = token_meta[ti], ba = beta[ti] * alpha;
                const unsigned long long row = ((unsigned long long)(t0 + i) * v_heads + h) * QG_D + d;
                if (vt == 0u) { dq_vh[row] = alpha * sd; dk_vh[row] = -ba * sr; }
                else { dq_vh[row] += alpha * sd; dk_vh[row] -= ba * sr; }
            }
        }
        __syncthreads();
    }
    // dS1 @ u^T uses the same tile storage after the final S0 tile is consumed.
    for (unsigned vt = 0u; vt < QG_D; vt += QG_V) {
        for (unsigned idx = tid; idx < QG_D * QG_V; idx += QG_BLOCK) {
            const unsigned d = idx / QG_V, vv = idx % QG_V;
            sm.intra.io.tile[idx] = ds_chunks[state_base + (unsigned long long)d * QG_D + vt + vv];
        }
        __syncthreads();
        for (unsigned idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
            const unsigned i = idx / QG_D, d = idx % QG_D;
            if (i < valid) {
                float du = 0.f;
                for (unsigned vv = 0u; vv < QG_V; ++vv) {
                    du += sm.intra.io.tile[d * QG_V + vv] * sm.intra.io.u[i * QG_D + vt + vv];
                }
                const unsigned ti = (t0 + i) * v_heads + h;
                const unsigned long long row = ((unsigned long long)(t0 + i) * v_heads + h) * QG_D + d;
                dk_vh[row] += token_meta[gate_n + ti] * du;
            }
        }
        __syncthreads();
    }
    // Deterministic fixed-order tree for the chunk-state inner product.
    sm.intra.reduction[tid] = 0.f;
    for (unsigned idx = tid; idx < QG_D * QG_D; idx += QG_BLOCK) {
        sm.intra.reduction[tid] += ds_chunks[state_base + idx] * chunk_states[state_base + idx];
    }
    __syncthreads();
    for (unsigned off = QG_BLOCK / 2u; off > 0u; off >>= 1u) {
        if (tid < off) { sm.intra.reduction[tid] += sm.intra.reduction[tid + off]; }
        __syncthreads();
    }
    if (tid < valid) {
        const unsigned i = tid, ti = (t0 + i) * v_heads + h;
        const float alpha = token_meta[ti], scale = token_meta[gate_n + ti];
        const float prefix_i = token_meta[2u * gate_n + ti], seg_i = token_meta[3u * gate_n + ti];
        const float bv = beta[ti];
        float dp = 0.f, cs = 0.f, db = 0.f;
        for (unsigned d = 0u; d < QG_D; ++d) {
            const unsigned long long row = ((unsigned long long)(t0 + i) * v_heads + h) * QG_D + d;
            dp += alpha * sm.intra.io.dout[i * QG_D + d] * proj[row_n + row];
            dp -= bv * alpha * sm.intra.io.drhs[i * QG_D + d] * proj[row];
            cs += scale * sm.intra.io.u[i * QG_D + d] * proj[2u * row_n + row];
            const float w = v[row] - alpha * proj[row];
            db += sm.intra.io.drhs[i * QG_D + d] * w;
        }
        for (unsigned j = 0u; j < valid; ++j) {
            const unsigned tj = (t0 + j) * v_heads + h;
            const float seg_j = token_meta[3u * gate_n + tj];
            if (j < i && seg_i == seg_j) {
                const float decay = qg_exp(prefix_i - token_meta[2u * gate_n + tj]);
                dp += sm.intra.dP[i * QG_C + j] * in_p[mat_base + i * QG_C + j];
                dp += sm.intra.dM[i * QG_C + j] * in_m[mat_base + i * QG_C + j];
                float kk = 0.f;
                // Q/K are not resident in this phase; the scalar K dot product is
                // read directly. It is tiny (16x16) beside the streamed state GEMMs.
                for (unsigned d = 0u; d < QG_D; ++d) {
                    const unsigned long long ri = ((unsigned long long)(t0 + i) * qk_heads + qkh) * QG_D + d;
                    const unsigned long long rj = ((unsigned long long)(t0 + j) * qk_heads + qkh) * QG_D + d;
                    kk += k[ri] * k[rj];
                }
                db += sm.intra.dM[i * QG_C + j] * kk * decay;
            }
            if (j > i && seg_i == seg_j) {
                dp -= sm.intra.dP[j * QG_C + i] * in_p[mat_base + j * QG_C + i];
                dp -= sm.intra.dM[j * QG_C + i] * in_m[mat_base + j * QG_C + i];
            }
        }
        const float last_seg = token_meta[3u * gate_n + (t0 + valid - 1u) * v_heads + h];
        if (seg_i != last_seg) { cs = 0.f; }
        dp -= cs;
        sm.intra.dprefix[i] = dp; sm.intra.cs[i] = cs; dbeta[ti] = db;
    }
    __syncthreads();
    if (tid == 0u) {
        float csum = 0.f;
        for (unsigned i = 0u; i < valid; ++i) { csum += sm.intra.cs[i]; }
        sm.intra.dprefix[valid - 1u] += chunk_meta[chunk] * sm.intra.reduction[0] + csum;
    }
    __syncthreads();
    if (tid < valid) {
        const unsigned j = tid;
        float sum = 0.f;
        if (token_meta[4u * gate_n + (t0 + j) * v_heads + h] == 0.f) {
            const float seg_j = token_meta[3u * gate_n + (t0 + j) * v_heads + h];
            for (unsigned t = j; t < valid; ++t) {
                if (token_meta[3u * gate_n + (t0 + t) * v_heads + h] == seg_j) { sum += sm.intra.dprefix[t]; }
            }
        }
        dg[(t0 + j) * v_heads + h] = sum;
    }
    __syncthreads();
    // Overlay the I/O tile with Q/K only after dbeta/dg have consumed dOut/u/d_rhs.
    for (unsigned idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
        const unsigned i = idx / QG_D, d = idx % QG_D;
        float qx = 0.f, kx = 0.f;
        if (i < valid) {
            const unsigned long long qr = ((unsigned long long)(t0 + i) * qk_heads + qkh) * QG_D + d;
            qx = q[qr]; kx = k[qr];
        }
        sm.intra.qk.q[idx] = qx; sm.intra.qk.k[idx] = kx;
    }
    __syncthreads();
    for (unsigned idx = tid; idx < QG_C * QG_D; idx += QG_BLOCK) {
        const unsigned i = idx / QG_D, d = idx % QG_D;
        if (i < valid) {
            const unsigned ti = (t0 + i) * v_heads + h;
            const float prefix_i = token_meta[2u * gate_n + ti], seg_i = token_meta[3u * gate_n + ti];
            const float bv = beta[ti];
            const unsigned long long row = ((unsigned long long)(t0 + i) * v_heads + h) * QG_D + d;
            float dq = dq_vh[row], dk = dk_vh[row];
            for (unsigned j = 0u; j < valid; ++j) {
                const unsigned tj = (t0 + j) * v_heads + h;
                const float seg_j = token_meta[3u * gate_n + tj];
                if (j <= i && seg_i == seg_j) {
                    const float decay = qg_exp(prefix_i - token_meta[2u * gate_n + tj]);
                    dq += sm.intra.dP[i * QG_C + j] * decay * sm.intra.qk.k[j * QG_D + d];
                }
                if (j < i && seg_i == seg_j) {
                    const float decay = qg_exp(prefix_i - token_meta[2u * gate_n + tj]);
                    dk += sm.intra.dM[i * QG_C + j] * bv * decay * sm.intra.qk.k[j * QG_D + d];
                }
                if (j > i && seg_i == seg_j) {
                    const float decay_t = qg_exp(token_meta[2u * gate_n + tj] - prefix_i);
                    dk += sm.intra.dM[j * QG_C + i] * beta[tj] * decay_t * sm.intra.qk.k[j * QG_D + d];
                }
                if (j >= i && seg_i == seg_j) {
                    const float decay_t = qg_exp(token_meta[2u * gate_n + tj] - prefix_i);
                    dk += sm.intra.dP[j * QG_C + i] * decay_t * sm.intra.qk.q[j * QG_D + d];
                }
            }
            dq_vh[row] = dq; dk_vh[row] = dk;
        }
    }
}
#endif
)QGT_CUDA";

}// namespace luisa::qwen::train::kernels
