// Test for src/qwen/qwen4 (Plan 03A): the FP64 CPU reference oracles of the
// core-layer operators. Host-only, no device.
//
// Covers:
// - embed_replicate4 branch-major layout and matmul vs an independent triple
//   loop (with/without residual);
// - HC branch RMSNorm + pre-mix + post-inject: exact 4-stream branch-major
//   math vs an independent naive implementation and residual preservation
//   (X_out - X_unnorm == inj * y);
// - GDN conv4+SiLU+L2norm (chunked == full bit-for-bit), gates, the Qwen4
//   consecutive QK->V head mapping (qk_h = v_h / group), and the chunk-64
//   WY/UT algebraic recurrence == the step-by-step recurrence to < 1e-5 for
//   T = 1, 7, 64, 130 (multi-chunk + ragged tail), including the final state;
// - GDN sigmoid-gated RMSNorm (DIRECT scale, sigmoid(z) gate);
// - QSA prepare (split/norm/RoPE/raw extraction), group compression
//   (chunked == contiguous across 4-token boundaries), deterministic top-K
//   block selection (num_complete > top_k and exact tie-breaking), and
//   sparse == dense causal GQA attention when top_k covers all blocks;
// - MoE router top-K tie-breaking + renormalization, SwiGLU, and the
//   deterministic slot reduction + shared gate;
// - NextN/MTP FC input (nextn.eh_proj): the checkpoint-exact per-stream
//   fc_hidden + once-applied fc_embedding combine vs an independent naive
//   implementation, and the two nextn.hnorm readings (ONE flat RMS over the
//   whole C*H row with an [C*H] gamma -- the golden qwen4exp reference, and
//   what production uses -- vs per-stream RMS over H dims with a per-stream [H]
//   gamma slice, the older checkout's form, kept as the tested alternate). With
//   C > 1 the two readings are numerically different, so this suite pins the
//   choice and proves the project-once-then-replicate dataflow the real
//   checkpoint replaces cannot reproduce the new result.
//
// The vendored Boost.UT runs "..."_test bodies eagerly at registration, so all
// suites are registered inside main().

#include "ut/ut.hpp"

#include <cmath>
#include <cstring>

#include <luisa/core/stl/vector.h>

#include "inference/qwen4/qwen4_dsl_ops.h"
#include "inference/qwen4/qwen4_mtp.h"

using namespace luisa;
using namespace luisa::qwen4;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

struct Rng {
    uint64_t s{0x9E3779B97F4A7C15ull};
    uint64_t next64()
    {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    uint32_t next() { return static_cast<uint32_t>(next64() >> 32); }
    float u(float lo, float hi) { return lo + (hi - lo) * (float(next() >> 8) / 16777216.0f); }
    void     fill(luisa::vector<float>& v, float lo, float hi)
    {
        for (auto& x : v)
        {
            x = u(lo, hi);
        }
    }
};

[[nodiscard]] bool close_span(luisa::span<const float> a, luisa::span<const float> b, float atol, float rtol)
{
    if (a.size() != b.size()) { return false; }
    for (size_t i = 0u; i < a.size(); ++i)
    {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { return false; }
        if (std::fabs(a[i] - b[i]) > atol + rtol * std::fabs(b[i])) { return false; }
    }
    return true;
}

[[nodiscard]] bool bit_equal(luisa::span<const float> a, luisa::span<const float> b)
{
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Independent naive per-head RMSNorm (1+w or direct).
void naive_rmsnorm(const float* x, const float* w, uint64_t n, double eps, bool one_plus, float* out)
{
    double ss = 0.0;
    for (uint64_t i = 0u; i < n; ++i)
    {
        ss += double(x[i]) * double(x[i]);
    }
    const double inv = 1.0 / std::sqrt(ss / double(n) + eps);
    for (uint64_t i = 0u; i < n; ++i)
    {
        out[i] = float(double(x[i]) * inv * (one_plus ? 1.0 + double(w[i]) : double(w[i])));
    }
}

void naive_rope(float* row, uint64_t dim, uint32_t rope_dims, double pos, double theta)
{
    const uint32_t half = rope_dims / 2u;
    for (uint32_t i = 0u; i < half; ++i)
    {
        const double angle = pos * std::pow(theta, -2.0 * double(i) / double(rope_dims));
        const double c = std::cos(angle), s = std::sin(angle);
        const double x0 = row[i], x1 = row[i + half];
        row[i] = float(x0 * c - x1 * s);
        row[i + half] = float(x0 * s + x1 * c);
    }
    (void)dim;
}

}// namespace

// ---------------------------------------------------------------------------
void reg_embed_matmul()
{
    "embed_replicate4_and_matmul"_test = [] {
        constexpr uint32_t H = 96u, C = 4u, T = 5u, vocab = 40u;
        Rng rng{0xE1BE3ull};
        luisa::vector<float> embed(vocab * H);
        rng.fill(embed, -1.0f, 1.0f);
        luisa::vector<uint32_t> tokens(T);
        for (auto& t : tokens)
        {
            t = rng.next() % vocab;
        }
        luisa::vector<float> X(T * C * H, -7.0f);
        expect(ref_qwen4_embed_replicate4(tokens, embed, H, C, X).ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            for (uint32_t c = 0u; c < C; ++c)
            {
                for (uint32_t d = 0u; d < H; ++d)
                {
                    expect(X[(t * C + c) * H + d] == embed[tokens[t] * H + d]);
                }
            }
        }
        // Out-of-range id fails closed.
        auto bad = tokens;
        bad[0] = vocab;
        expect(!ref_qwen4_embed_replicate4(bad, embed, H, C, X).ok());

        // matmul vs independent triple loop, with and without residual.
        constexpr uint32_t M = 7u, K = 33u, N = 19u;
        luisa::vector<float> x(M * K), w(N * K), y(M * N), res(M * N), y2(M * N);
        rng.fill(x, -1.0f, 1.0f);
        rng.fill(w, -1.0f, 1.0f);
        rng.fill(res, -1.0f, 1.0f);
        expect(ref_qwen4_matmul(x, M, K, w, N, y).ok());
        expect(ref_qwen4_matmul(x, M, K, w, N, y2, res).ok());
        for (uint32_t m = 0u; m < M; ++m)
        {
            for (uint32_t n = 0u; n < N; ++n)
            {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k)
                {
                    acc += double(x[m * K + k]) * double(w[n * K + k]);
                }
                expect(std::fabs(double(y[m * N + n]) - acc) < 1e-5);
                expect(std::fabs(double(y2[m * N + n]) - (acc + double(res[m * N + n]))) < 1e-5);
            }
        }
    };
}

// ---------------------------------------------------------------------------
void reg_hc()
{
    "hc_branch_norm_premix_postinject"_test = [] {
        constexpr uint32_t C = 4u, H = 32u, B = 8u, T = 6u;
        constexpr float eps = 1.0e-6f;
        const uint64_t sw = C * H;
        Rng rng{0x4C0FFEEull};
        luisa::vector<float> X(T * sw), w_norm(sw), w_down(B * sw), w_up(sw * B), w_inject(C * sw);
        rng.fill(X, -1.0f, 1.0f);
        rng.fill(w_norm, -0.2f, 0.2f);
        rng.fill(w_down, -0.3f, 0.3f);
        rng.fill(w_up, -0.3f, 0.3f);
        rng.fill(w_inject, -0.3f, 0.3f);

        // branch norm vs naive (both conventions).
        luisa::vector<float> norm_X(T * sw);
        expect(ref_qwen4_hc_branch_rmsnorm(X, w_norm, C, H, eps, Qwen4NormConvention::one_plus_w, norm_X)
                   .ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            for (uint32_t c = 0u; c < C; ++c)
            {
                luisa::vector<float> want(H);
                naive_rmsnorm(X.data() + t * sw + c * H, w_norm.data() + c * H, H, eps, true, want.data());
                expect(close_span(luisa::span<const float>{ norm_X.data() + t * sw + c * H, H }, want, 1e-6f, 1e-6f));
            }
        }

        // pre-mix vs naive.
        luisa::vector<float> block_in(T * H), inject(T * C);
        expect(ref_qwen4_hc_pre_mix(norm_X, w_down, w_up, w_inject, C, H, B, block_in, inject)
                   .ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            luisa::vector<double> r(B), gg(sw);
            const float *nx = norm_X.data() + t * sw;
            for (uint32_t b = 0u; b < B; ++b)
            {
                double acc = 0.0;
                for (uint64_t i = 0u; i < sw; ++i)
                {
                    acc += double(w_down[b * sw + i]) * double(nx[i]);
                }
                acc /= double(C);
                r[b] = acc / (1.0 + std::exp(-acc));
            }
            for (uint64_t i = 0u; i < sw; ++i)
            {
                double acc = 0.0;
                for (uint32_t b = 0u; b < B; ++b)
                {
                    acc += double(w_up[i * B + b]) * r[b];
                }
                gg[i] = 1.0 / (1.0 + std::exp(-acc));
            }
            for (uint32_t d = 0u; d < H; ++d)
            {
                double acc = 0.0;
                for (uint32_t c = 0u; c < C; ++c)
                {
                    acc += gg[c * H + d] * double(nx[c * H + d]);
                }
                expect(std::fabs(double(block_in[t * H + d]) - acc / double(C)) < 1e-5);
            }
            for (uint32_t c = 0u; c < C; ++c)
            {
                double acc = 0.0;
                for (uint64_t i = 0u; i < sw; ++i)
                {
                    acc += double(w_inject[c * sw + i]) * double(nx[i]);
                }
                const double want = 2.0 / (1.0 + std::exp(-acc / double(C)));
                expect(std::fabs(double(inject[t * C + c]) - want) < 1e-5);
            }
        }

        // post-inject: residual preservation X_out - X_unnorm == inj * y, in-place safe.
        luisa::vector<float> y(T * H);
        rng.fill(y, -1.0f, 1.0f);
        luisa::vector<float> X_out(T * sw);
        expect(ref_qwen4_hc_post_inject(X, y, inject, C, H, X_out).ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            for (uint32_t c = 0u; c < C; ++c)
            {
                for (uint32_t d = 0u; d < H; ++d)
                {
                    const double diff = double(X_out[(t * C + c) * H + d]) - double(X[(t * C + c) * H + d]);
                    expect(std::fabs(diff - double(inject[t * C + c]) * double(y[t * H + d])) < 1e-5);
                }
            }
        }
        // In-place (X_out aliases X_unnorm) gives the same result.
        luisa::vector<float> X_inplace(X);
        expect(ref_qwen4_hc_post_inject(X_inplace, y, inject, C, H, X_inplace).ok());
        expect(bit_equal(X_inplace, X_out));
    };
}

// ---------------------------------------------------------------------------
void reg_gdn_conv_gates()
{
    "gdn_conv_gates_chunked"_test = [] {
        constexpr uint32_t qk = 2u, vh = 4u, D = 32u, KC = 4u, T = 11u;
        constexpr float eps = 1.0e-6f;
        const uint64_t q_dim = qk * D, v_dim = vh * D, qkv = 2u * q_dim + v_dim;
        Rng rng{0x61DC0FFull};
        luisa::vector<float> qkv_in(T * qkv), conv_w(qkv * KC), hist_in((KC - 1u) * qkv);
        rng.fill(qkv_in, -1.0f, 1.0f);
        rng.fill(conv_w, -0.5f, 0.5f);
        rng.fill(hist_in, -1.0f, 1.0f);
        luisa::vector<float> q_full(T * q_dim), k_full(T * q_dim), v_full(T * v_dim),
            hist_full((KC - 1u) * qkv);
        expect(ref_qwen4_gdn_conv4_silu_l2norm(qkv_in, conv_w, hist_in, qk, vh, D, eps, q_full, k_full, v_full, hist_full)
                   .ok());
        // L2 norm property: each Q/K head row has sum(x^2) == 1 (up to eps).
        for (uint32_t t = 0u; t < T; ++t)
        {
            for (uint32_t h = 0u; h < qk; ++h)
            {
                double ssq = 0.0, ssk = 0.0;
                for (uint32_t d = 0u; d < D; ++d)
                {
                    const double qv = double(q_full[(t * qk + h) * D + d]);
                    const double kv = double(k_full[(t * qk + h) * D + d]);
                    // q was additionally scaled by 1/sqrt(D).
                    ssq += qv * qv * double(D);
                    ssk += kv * kv;
                }
                expect(std::fabs(ssq - 1.0) < 1e-4);
                expect(std::fabs(ssk - 1.0) < 1e-4);
            }
        }
        // Chunked (1, 2, 3, 5) == full, bit-for-bit (conv is causal given the ring).
        luisa::vector<float> q_c(T * q_dim), k_c(T * q_dim), v_c(T * v_dim), hist_c(hist_in);
        uint32_t t0 = 0u;
        for (const uint32_t cs : { 1u, 2u, 3u, 5u })
        {
            luisa::vector<float> hist_next((KC - 1u) * qkv);
            expect(ref_qwen4_gdn_conv4_silu_l2norm(
                       luisa::span<const float>{qkv_in.data() + t0 * qkv, cs * qkv}, conv_w, hist_c,
                       qk, vh, D, eps,
                       luisa::span<float>{q_c.data() + t0 * q_dim, cs * q_dim},
                       luisa::span<float>{k_c.data() + t0 * q_dim, cs * q_dim},
                       luisa::span<float>{ v_c.data() + t0 * v_dim, cs * v_dim }, hist_next
            )
                       .ok());
            std::memcpy(hist_c.data(), hist_next.data(), hist_next.size() * sizeof(float));
            t0 += cs;
        }
        expect(t0 == T);
        expect(bit_equal(q_c, q_full));
        expect(bit_equal(k_c, k_full));
        expect(bit_equal(v_c, v_full));
        expect(bit_equal(hist_c, hist_full));

        // Gates vs naive.
        luisa::vector<float> a(T * vh), b(T * vh), a_log(vh), dt_bias(vh), beta(T * vh), gg(T * vh);
        rng.fill(a, -2.0f, 2.0f);
        rng.fill(b, -2.0f, 2.0f);
        rng.fill(a_log, -1.5f, -0.5f);
        rng.fill(dt_bias, -0.5f, 0.5f);
        expect(ref_qwen4_gdn_gates(a, b, a_log, dt_bias, beta, gg).ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            for (uint32_t h = 0u; h < vh; ++h)
            {
                const double bb = 1.0 / (1.0 + std::exp(-double(b[t * vh + h])));
                const double xx = double(a[t * vh + h]) + double(dt_bias[h]);
                const double sp = xx > 20.0 ? xx : std::log(1.0 + std::exp(xx));
                const double gw = -std::exp(double(a_log[h])) * sp;
                expect(std::fabs(double(beta[t * vh + h]) - bb) < 1e-6);
                expect(std::fabs(double(gg[t * vh + h]) - gw) < 1e-6);
                expect(gw <= 0.0);
            }
        }
    };
}

// ---------------------------------------------------------------------------
void reg_gdn_recurrent_chunk()
{
    "gdn_head_mapping_and_chunk64"_test = [] {
        constexpr uint32_t qk = 2u, vh = 4u, D = 32u;
        const uint64_t q_dim = qk * D, v_dim = vh * D;

        // Qwen4 consecutive-pairing probe: V heads {0,1} use QK head 0, V heads
        // {2,3} use QK head 1. Craft k so ONLY QK head 0 fires; then only V
        // heads 0 and 1 may acquire state.
        {
            constexpr uint32_t T = 3u;
            luisa::vector<float> q(T * q_dim, 0.0f), k(T * q_dim, 0.0f), v(T * v_dim, 0.0f),
                beta(T * vh, 1.0f), g(T * vh, 0.0f), state(vh * D * D, 0.0f), out(T * v_dim, 0.0f);
            for (uint32_t t = 0u; t < T; ++t)
            {
                // QK head 0: k = e_0; QK head 1: k = 0.
                k[(t * qk + 0u) * D + 0u] = 1.0f;
                q[(t * qk + 0u) * D + 0u] = 1.0f;
                for (uint32_t h = 0u; h < vh; ++h)
                {
                    v[(t * vh + h) * D + 1u] = 1.0f + float(h);
                }
            }
            expect(ref_qwen4_gdn_recurrent(q, k, v, beta, g, state, qk, vh, D, out).ok());
            // State of V heads 0,1 nonzero; V heads 2,3 exactly zero.
            for (uint32_t h = 0u; h < vh; ++h)
            {
                double ss = 0.0;
                for (uint32_t i = 0u; i < D * D; ++i)
                {
                    ss += std::fabs(double(state[h * D * D + i]));
                }
                if (h < 2u)
                {
                    expect(ss > 0.0);
                }
                else
                {
                    expect(ss == 0.0);
                }
            }
            // Output of V head 0 reads S^T q: o[1] == S[0,1] accumulated.
            expect(std::fabs(double(out[0u * v_dim + 0u * D + 1u])) > 0.0);
            expect(double(out[0u * v_dim + 2u * D + 1u]) == 0.0);
        }

        // chunk64 == step-by-step recurrence for T = 1, 7, 64, 130.
        for (const uint32_t T : { 1u, 7u, 64u, 130u })
        {
            Rng rng{0xC4D64ull + T};
            luisa::vector<float> q(T * q_dim), k(T * q_dim), v(T * v_dim), beta(T * vh),
                g(T * vh), state0(vh * D * D);
            rng.fill(q, -1.0f, 1.0f);
            rng.fill(k, -1.0f, 1.0f);
            rng.fill(v, -1.0f, 1.0f);
            rng.fill(beta, 0.0f, 1.0f);
            rng.fill(g, -2.0f, 0.0f);
            rng.fill(state0, -0.5f, 0.5f);
            luisa::vector<float> state_r(state0), state_c(state0);
            luisa::vector<float> out_r(T * v_dim), out_c(T * v_dim);
            expect(ref_qwen4_gdn_recurrent(q, k, v, beta, g, state_r, qk, vh, D, out_r).ok());
            expect(ref_qwen4_gdn_chunk64_wy_ut(q, k, v, beta, g, state_c, qk, vh, D, out_c).ok());
            expect(close_span(out_r, out_c, 1e-5f, 1e-5f));
            expect(close_span(state_r, state_c, 1e-5f, 1e-5f));
        }
    };
}

// ---------------------------------------------------------------------------
void reg_gdn_out_norm()
{
    "gdn_sigmoid_gated_rmsnorm"_test = [] {
        constexpr uint32_t vh = 4u, D = 32u, T = 5u;
        constexpr float eps = 1.0e-6f;
        Rng rng{0x60A7EDull};
        luisa::vector<float> x(T * vh * D), z(T * vh * D), w(D), out(T * vh * D);
        rng.fill(x, -1.0f, 1.0f);
        rng.fill(z, -2.0f, 2.0f);
        rng.fill(w, 0.5f, 1.5f);// DIRECT scale (not 1+w)
        expect(ref_qwen4_gdn_sigmoid_gated_rmsnorm(x, z, w, vh, D, eps, out).ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            for (uint32_t h = 0u; h < vh; ++h)
            {
                const uint64_t base = (t * vh + h) * D;
                double ss = 0.0;
                for (uint32_t d = 0u; d < D; ++d)
                {
                    ss += double(x[base + d]) * double(x[base + d]);
                }
                const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
                for (uint32_t d = 0u; d < D; ++d)
                {
                    const double want =
                        double(x[base + d]) * inv * double(w[d]) /
                        (1.0 + std::exp(-double(z[base + d])));
                    expect(std::fabs(double(out[base + d]) - want) < 1e-5);
                }
            }
        }
    };
}

// ---------------------------------------------------------------------------
void reg_qsa_prepare_compress()
{
    "qsa_prepare_and_compress_chunked"_test = [] {
        constexpr uint32_t qh = 4u, kvh = 2u, D = 32u, iqh = 2u, iD = 32u, bs = 4u;
        constexpr uint32_t rope_dims = 16u;
        constexpr float theta = 1.0e7f, eps = 1.0e-6f;
        const uint64_t q_dim = qh * D, kv_dim = kvh * D, idx_total = (iqh + 1u) * iD;
        Rng rng{0x95A9ull};
        constexpr uint32_t T = 13u;
        luisa::vector<float> q_gate(T * 2u * q_dim), k_in(T * kv_dim), idx_qk(T * idx_total),
            q_norm(D), k_norm(D), idx_q_norm(iD), idx_k_norm(iD);
        rng.fill(q_gate, -1.0f, 1.0f);
        rng.fill(k_in, -1.0f, 1.0f);
        rng.fill(idx_qk, -1.0f, 1.0f);
        rng.fill(q_norm, -0.2f, 0.2f);
        rng.fill(k_norm, -0.2f, 0.2f);
        rng.fill(idx_q_norm, -0.2f, 0.2f);
        rng.fill(idx_k_norm, -0.2f, 0.2f);

        luisa::vector<float> q(T * q_dim), gate(T * q_dim), k(T * kv_dim), idx_q(T * iqh * iD),
            idx_raw(T * iD);
        expect(ref_qwen4_qsa_prepare_qkv_idx(q_gate, k_in, idx_qk, q_norm, k_norm, idx_q_norm, 100u, qh, kvh, D, iqh, iD, rope_dims, theta, eps, Qwen4NormConvention::one_plus_w, q, gate, k, idx_q, idx_raw)
                   .ok());
        // Spot-check head 0 of token 2 against the naive pipeline.
        {
            const uint32_t t = 2u;
            luisa::vector<float> row(D);
            const float *src = q_gate.data() + t * 2u * q_dim;
            for (uint32_t d = 0u; d < D; ++d)
            {
                row[d] = src[d];
            }
            naive_rmsnorm(row.data(), q_norm.data(), D, eps, true, row.data());
            naive_rope(row.data(), D, rope_dims, 100.0 + t, theta);
            expect(close_span(luisa::span<const float>{q.data() + t * q_dim, D}, row, 1e-5f, 1e-5f));
            // gate is the raw second half.
            for (uint32_t d = 0u; d < D; ++d)
            {
                expect(gate[t * q_dim + d] == src[D + d]);
            }
            // raw idx k is the un-normalized tail head.
            for (uint32_t d = 0u; d < iD; ++d)
            {
                expect(idx_raw[t * iD + d] == idx_qk[t * idx_total + iqh * iD + d]);
            }
        }

        // Group compression: chunked (1, 2, 3, 7) == contiguous, across the
        // 4-token group boundaries.
        constexpr uint32_t max_blocks = 8u;
        luisa::vector<float> tail_full((bs - 1u) * iD, 0.0f), tail_chunk((bs - 1u) * iD, 0.0f);
        luisa::vector<float> comp_full(max_blocks * iD, -9.0f), comp_chunk(max_blocks * iD, -9.0f);
        uint32_t tail_len_full = 0u, gsp_full = 0u;
        expect(ref_qwen4_qsa_compress_groups(idx_raw, tail_full, tail_len_full, gsp_full, idx_k_norm, comp_full, bs, iD, rope_dims, theta, eps, Qwen4NormConvention::one_plus_w)
                   .ok());
        uint32_t tail_len_chunk = 0u, gsp_chunk = 0u;
        uint32_t t0 = 0u;
        for (const uint32_t cs : { 1u, 2u, 3u, 7u })
        {
            expect(ref_qwen4_qsa_compress_groups(
                       luisa::span<const float>{idx_raw.data() + t0 * iD, cs * iD}, tail_chunk,
                       tail_len_chunk, gsp_chunk, idx_k_norm, comp_chunk, bs, iD, rope_dims, theta,
                       eps, Qwen4NormConvention::one_plus_w
            )
                       .ok());
            t0 += cs;
        }
        expect(t0 == T);
        expect(tail_len_full == tail_len_chunk);
        expect(gsp_full == gsp_chunk);
        expect(bit_equal(tail_full, tail_chunk));
        expect(bit_equal(comp_full, comp_chunk));
        // 13 tokens -> 3 complete groups, tail 1, group_start 12.
        expect(tail_len_full == 1u);
        expect(gsp_full == 12u);
        // The compressed block 0 matches the naive pool+norm+rope of tokens 0..3.
        {
            luisa::vector<double> mean(iD, 0.0);
            for (uint32_t j = 0u; j < bs; ++j)
            {
                for (uint32_t d = 0u; d < iD; ++d)
                {
                    mean[d] += double(idx_raw[j * iD + d]);
            }
            }
            for (auto& m : mean)
            {
                m /= double(bs);
            }
            luisa::vector<float> meanf(iD);
            for (uint32_t d = 0u; d < iD; ++d)
            {
                meanf[d] = float(mean[d]);
            }
            luisa::vector<float> normed(iD);
            naive_rmsnorm(meanf.data(), idx_k_norm.data(), iD, eps, true, normed.data());
            naive_rope(normed.data(), iD, rope_dims, 0.0, theta);
            expect(close_span(luisa::span<const float>{comp_full.data(), iD}, normed, 1e-5f, 1e-5f));
        }
    };
}

// ---------------------------------------------------------------------------
void reg_qsa_topk_attn()
{
    "qsa_topk_and_sparse_attn"_test = [] {
        constexpr uint32_t iqh = 2u, iD = 32u, bs = 4u, top_k = 4u;
        // 10 complete blocks (40 tokens) with top_k = 4: num_complete > top_k.
        constexpr uint32_t num_blocks = 10u, pos0 = 37u, T = 3u;
        const uint64_t max_selected = uint64_t(top_k) * bs + bs;
        const uint32_t row_stride = uint32_t(max_selected) + 1u;
        Rng rng{0x709Cull};
        luisa::vector<float> idx_q(T * iqh * iD), comp(num_blocks * iD);
        rng.fill(idx_q, -1.0f, 1.0f);
        rng.fill(comp, -1.0f, 1.0f);
        luisa::vector<int32_t> sel(T * row_stride, -99);
        expect(ref_qwen4_qsa_select_topk(idx_q, comp, pos0, bs, top_k, iqh, iD, sel, row_stride)
                   .ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            const uint32_t pos_t = pos0 + t;
            const uint32_t num_complete = pos_t / bs;
            const uint32_t count = std::min(num_complete, top_k);
            const int32_t *row = sel.data() + t * row_stride;
            const uint32_t valid = uint32_t(row[max_selected]);
            expect(valid == count * bs + (pos_t % bs + 1u));
            // Selected blocks ascending and each block's 4 tokens present.
            uint32_t prev_block = 0u;
            for (uint32_t i = 0u; i < count; ++i)
            {
                const int32_t tok = row[i * bs];
                expect(tok >= 0);
                const uint32_t b = uint32_t(tok) / bs;
                if (i > 0u) { expect(b > prev_block); }
                prev_block = b;
                for (uint32_t e = 0u; e < bs; ++e)
                {
                    expect(row[i * bs + e] == int32_t(b * bs + e));
                }
            }
            // Current group tail tokens.
            const uint32_t group_base = (pos_t / bs) * bs;
            for (uint32_t e = 0u; e < pos_t % bs + 1u; ++e)
            {
                expect(row[count * bs + e] == int32_t(group_base + e));
            }
            // Padding.
            for (uint64_t s = valid; s < max_selected; ++s)
            {
                expect(row[s] == -1);
            }
            // The selected blocks ARE the top-count by score (verify against an
            // independent score computation).
            luisa::vector<double> scores(num_complete);
            for (uint32_t b = 0u; b < num_complete; ++b)
            {
                double sc = 0.0;
                for (uint32_t h = 0u; h < iqh; ++h)
                {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < iD; ++d)
                    {
                        dot += double(idx_q[(t * iqh + h) * iD + d]) * double(comp[b * iD + d]);
                    }
                    sc += std::max(0.0, dot);
                }
                scores[b] = sc / std::sqrt(double(iD));
            }
            luisa::vector<bool> chosen(num_complete, false);
            for (uint32_t i = 0u; i < count; ++i)
            {
                chosen[uint32_t(row[i * bs]) / bs] = true;
            }
            // Every chosen block's score >= every unchosen block's score, with
            // the lower-index tie-break.
            for (uint32_t b = 0u; b < num_complete; ++b)
            {
                for (uint32_t c = 0u; c < num_complete; ++c)
                {
                    if (chosen[b] && !chosen[c])
                    {
                        expect(scores[b] > scores[c] || (scores[b] == scores[c] && b < c));
                    }
                }
            }
        }

        // Exact tie-breaking: two identical compressed blocks -> lower index.
        {
            luisa::vector<float> comp2(6u * iD, 0.0f);
            for (uint32_t d = 0u; d < iD; ++d)
            {
                comp2[2u * iD + d] = 1.0f;
                comp2[5u * iD + d] = 1.0f;// identical to block 2
            }
            luisa::vector<float> iq(1u * iqh * iD, 0.0f);
            for (uint32_t d = 0u; d < iD; ++d)
            {
                iq[d] = 1.0f;
            }
            // pos_t = 27 -> num_complete = 6, top_k = 2: blocks 2 and 5 tie at
            // the top; block 2 (lower) must win, then block 5 fills slot 2.
            luisa::vector<int32_t> sel2(1u * (2u * bs + bs + 1u), -99);
            expect(ref_qwen4_qsa_select_topk(iq, comp2, 27u, bs, 2u, iqh, iD, sel2, 2u * bs + bs + 1u)
                       .ok());
            expect(sel2[0] == 8); // block 2 first (ascending emission)
            expect(sel2[bs] == 20); // block 5 second
        }

        // Sparse == dense causal GQA when top_k covers every block.
        {
            constexpr uint32_t qh = 4u, kvh = 2u, D = 32u;
            constexpr uint32_t T2 = 6u, pos02 = 21u;
            const uint64_t kv_len = pos02 + T2;
            const uint64_t all_blocks = kv_len / bs;// 27/4 = 6 complete at t=5... use top_k large
            (void)all_blocks;
            Rng rng2{0xDE15Eull};
            luisa::vector<float> qq(T2 * qh * D), gg(T2 * qh * D), kc(kv_len * kvh * D),
                vc(kv_len * kvh * D);
            rng2.fill(qq, -1.0f, 1.0f);
            rng2.fill(gg, -2.0f, 2.0f);
            rng2.fill(kc, -1.0f, 1.0f);
            rng2.fill(vc, -1.0f, 1.0f);
            // top_k_blocks covers every complete block at every query.
            const uint32_t topk_all = uint32_t(kv_len / bs) + 1u;
            const uint64_t ms = uint64_t(topk_all) * bs + bs;
            const uint32_t rs = uint32_t(ms) + 1u;
            // compressed keys are irrelevant here (selection covers everything),
            // but the scorer still needs num_blocks rows.
            luisa::vector<float> comp2(num_blocks * iD);
            rng2.fill(comp2, -1.0f, 1.0f);
            luisa::vector<float> iq2(T2 * iqh * iD);
            rng2.fill(iq2, -1.0f, 1.0f);
            luisa::vector<int32_t> sel2(T2 * rs);
            expect(ref_qwen4_qsa_select_topk(iq2, comp2, pos02, bs, topk_all, iqh, iD, sel2, rs)
                       .ok());
            luisa::vector<float> out_sparse(T2 * qh * D), out_dense(T2 * qh * D);
            expect(ref_qwen4_qsa_sparse_attn(qq, gg, kc, vc, sel2, qh, kvh, D, uint32_t(ms), out_sparse)
                       .ok());
            expect(ref_qwen4_dense_causal_gqa_attn(qq, gg, kc, vc, pos02, qh, kvh, D, out_dense)
                       .ok());
            expect(close_span(out_sparse, out_dense, 1e-6f, 1e-6f));
        }
    };
}

// ---------------------------------------------------------------------------
void reg_moe()
{
    "moe_router_swiglu_reduce"_test = [] {
        constexpr uint32_t E = 16u, K = 4u, T = 5u;
        Rng rng{0x30Eull};
        luisa::vector<float> logits(T * E);
        rng.fill(logits, -3.0f, 3.0f);
        // Craft an exact tie: experts 3 and 7 of token 0 share the same logit.
        logits[0u * E + 3u] = 2.5f;
        logits[0u * E + 7u] = 2.5f;
        luisa::vector<uint32_t> idx(T * K);
        luisa::vector<float> w(T * K);
        expect(ref_qwen4_moe_router_topk(logits, E, K, idx, w).ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            // Weights renormalized to sum 1.
            double sum = 0.0;
            for (uint32_t j = 0u; j < K; ++j)
            {
                sum += double(w[t * K + j]);
            }
            expect(std::fabs(sum - 1.0) < 1e-5);
            // Selection order: non-increasing weights; indices unique.
            for (uint32_t j = 1u; j < K; ++j)
            {
                expect(w[t * K + j] <= w[t * K + j - 1u] + 1e-6f);
                for (uint32_t j2 = 0u; j2 < j; ++j2)
                {
                    expect(idx[t * K + j] != idx[t * K + j2]);
                }
            }
        }
        // Tie-break: expert 3 before expert 7 on token 0 (both selected since
        // the tie is at the top of this crafted distribution).
        bool found3 = false, found7 = false;
        uint32_t pos3 = 0u, pos7 = 0u;
        for (uint32_t j = 0u; j < K; ++j)
        {
            if (idx[j] == 3u)
            {
                found3 = true;
                pos3 = j;
            }
            if (idx[j] == 7u)
            {
                found7 = true;
                pos7 = j;
            }
        }
        if (found3 && found7) { expect(pos3 < pos7); }

        // SwiGLU vs naive.
        constexpr uint32_t M = 7u, I = 24u;
        luisa::vector<float> gate_up(M * 2u * I), out(M * I);
        rng.fill(gate_up, -2.0f, 2.0f);
        expect(ref_qwen4_swiglu(gate_up, I, out).ok());
        for (uint32_t m = 0u; m < M; ++m)
        {
            for (uint32_t i = 0u; i < I; ++i)
            {
                const double g = double(gate_up[m * 2u * I + i]);
                const double u = double(gate_up[m * 2u * I + I + i]);
                const double want = g / (1.0 + std::exp(-g)) * u;
                expect(std::fabs(double(out[m * I + i]) - want) < 1e-5);
            }
        }

        // Deterministic slot reduction + shared gate.
        constexpr uint32_t H = 20u;
        luisa::vector<float> slot_outs(T * K * H), weights(T * K), shared(T * H), gate_logit(T),
            reduced(T * H);
        rng.fill(slot_outs, -1.0f, 1.0f);
        rng.fill(weights, 0.0f, 1.0f);
        rng.fill(shared, -1.0f, 1.0f);
        rng.fill(gate_logit, -2.0f, 2.0f);
        expect(ref_qwen4_moe_reduce_add_shared(slot_outs, weights, shared, gate_logit, reduced)
                   .ok());
        for (uint32_t t = 0u; t < T; ++t)
        {
            const double sg = 1.0 / (1.0 + std::exp(-double(gate_logit[t])));
            for (uint32_t d = 0u; d < H; ++d)
            {
                double acc = sg * double(shared[t * H + d]);
                for (uint32_t kk = 0u; kk < K; ++kk)
                {
                    acc += double(weights[t * K + kk]) * double(slot_outs[(t * K + kk) * H + d]);
                }
                expect(std::fabs(double(reduced[t * H + d]) - acc) < 1e-5);
            }
        }
    };
}

// ---------------------------------------------------------------------------
// NextN/MTP FC input (nextn.eh_proj).
// ---------------------------------------------------------------------------
namespace
{

// Independent naive per-stream eh_proj combine (FP64, explicit indices).
void naive_mtp_fc(const Qwen4Geometry& g, float eps, Qwen4NormConvention conv, Qwen4MtpHiddenNorm mode, luisa::span<const float> h, luisa::span<const float> emb, luisa::span<const float> hnorm, luisa::span<const float> enorm, luisa::span<const float> fc_emb, luisa::span<const float> fc_hid, luisa::span<float> out)
{
    const uint64_t C = g.hc_streams, H = g.hidden_size, sw = C * H;
    const bool     one_plus = conv == Qwen4NormConvention::one_plus_w;
    const auto     gamma    = [&](float w) { return one_plus ? 1.0 + double(w) : double(w); };
    // h_norm.
    luisa::vector<float> hn(sw);
    if (mode == Qwen4MtpHiddenNorm::flat)
    {
        double ss = 0.0;
        for (uint64_t i = 0u; i < sw; ++i)
        {
            ss += double(h[i]) * double(h[i]);
        }
        const double inv = 1.0 / std::sqrt(ss / double(sw) + double(eps));
        for (uint64_t i = 0u; i < sw; ++i)
        {
            hn[i] = float(double(h[i]) * inv * gamma(hnorm[i]));
        }
    }
    else
    {
        for (uint64_t c = 0u; c < C; ++c)
        {
            double ss = 0.0;
            for (uint64_t i = 0u; i < H; ++i)
            {
                ss += double(h[c * H + i]) * double(h[c * H + i]);
            }
            const double inv = 1.0 / std::sqrt(ss / double(H) + double(eps));
            for (uint64_t i = 0u; i < H; ++i)
            {
                hn[c * H + i] = float(double(h[c * H + i]) * inv * gamma(hnorm[c * H + i]));
            }
        }
    }
    // e_norm.
    double sse = 0.0;
    for (uint64_t i = 0u; i < H; ++i)
    {
        sse += double(emb[i]) * double(emb[i]);
    }
    const double          inv_e = 1.0 / std::sqrt(sse / double(H) + double(eps));
    luisa::vector<double> en(H);
    for (uint64_t i = 0u; i < H; ++i)
    {
        en[i] = double(emb[i]) * inv_e * gamma(enorm[i]);
    }
    // e_proj once, then fc_hidden per stream.
    luisa::vector<double> ep(H, 0.0);
    for (uint64_t o = 0u; o < H; ++o)
    {
        for (uint64_t i = 0u; i < H; ++i)
        {
            ep[o] += double(fc_emb[o * H + i]) * en[i];
        }
    }
    for (uint64_t c = 0u; c < C; ++c)
    {
        for (uint64_t o = 0u; o < H; ++o)
        {
            double acc = ep[o];
            for (uint64_t i = 0u; i < H; ++i)
            {
                acc += double(fc_hid[o * H + i]) * double(hn[c * H + i]);
            }
            out[c * H + o] = float(acc);
        }
    }
}

} // namespace

void reg_mtp_fc_math()
{
    "mtp_hidden_norm_choice_is_pinned"_test = [] {
        // Production follows the GOLDEN reference for the shipped GGUFs: the
        // llama.cpp checkout exported at .kimix_cache/qwen4_golden/llama-src
        // (origin/master 5f44d5c8e3d3fb5ab9b20ca8cdfa7c8d78875686) creates
        // nextn.hnorm as { hc_dim } (src/models/qwen4exp.cpp:329-330) and
        // normalizes the FLAT [hc*n_embd, n_tokens] hidden before the
        // per-stream eh_proj (:642-643, upstream comment: "one RMS over the
        // whole hc*n_embd trunk residual, not per hc stream").
        expect(qwen4_mtp_hidden_norm() == Qwen4MtpHiddenNorm::flat);
    };

    "mtp_hidden_norm_per_stream_vs_flat"_test = [] {
        const auto           g = Qwen4Geometry::mock_small();
        const uint64_t       C = g.hc_streams, H = g.hidden_size, sw = C * H;
        constexpr float      eps = 1.0e-6f;
        Rng                  rng{ 0x4D5450ull };
        luisa::vector<float> X(sw), w(sw), per(sw), flat(sw);
        for (auto& v : X)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : w)
        {
            v = rng.u(-0.1f, 0.1f);
        }
        // Distinct stream energies: stream c is scaled by 1 + 4c.
        for (uint64_t c = 0u; c < C; ++c)
        {
            const float amp = 1.0f + 4.0f * float(c);
            for (uint64_t i = 0u; i < H; ++i)
            {
                X[c * H + i] *= amp;
            }
        }
        expect(ref_qwen4_mtp_hidden_norm(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::per_stream, X, w, per)
                   .ok());
        expect(ref_qwen4_mtp_hidden_norm(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::flat, X, w, flat)
                   .ok());
        // Independent naive reimplementations agree with both. With emb = 0
        // and fc_hidden = identity the combine oracle reduces to h_norm alone.
        luisa::vector<float> emb(H, 0.0f), enorm(H, 0.0f), fc_zero(H * H, 0.0f),
            fc_id(H * H, 0.0f), want(sw);
        for (uint64_t i = 0u; i < H; ++i)
        {
            fc_id[i * H + i] = 1.0f;
        }
        naive_mtp_fc(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::per_stream, X, emb, w, enorm, fc_zero, fc_id, want);
        for (size_t i = 0u; i < sw; ++i)
        {
            expect(std::fabs(double(per[i]) - double(want[i])) <= 1e-6 + 1e-6 * std::fabs(double(want[i])));
        }
        naive_mtp_fc(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::flat, X, emb, w, enorm, fc_zero, fc_id, want);
        for (size_t i = 0u; i < sw; ++i)
        {
            expect(std::fabs(double(flat[i]) - double(want[i])) <= 1e-6 + 1e-6 * std::fabs(double(want[i])));
        }
        // With unequal stream energies the two readings MUST differ; otherwise
        // the mode choice would be untested. (The flat RMS divides all streams
        // by one whole-row scale, so the 1+4c energy ratio survives it;
        // per-stream renormalizes every stream on its own.)
        double max_diff = 0.0;
        for (size_t i = 0u; i < sw; ++i)
        {
            max_diff = std::max(max_diff, std::fabs(double(per[i]) - double(flat[i])));
        }
        expect(max_diff > 1.0e-2);
        // Exact invariance property: the per-stream variant is invariant to a
        // per-stream rescaling of the hidden state (each stream is normalized on
        // its own), while the flat variant is NOT -- the flat RMS mixes the
        // streams, so rescaling one stream rescales all of them.
        luisa::vector<float> scaled(X.begin(), X.end());
        for (uint64_t c = 1u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                scaled[c * H + i] *= 8.0f;
            }
        }
        luisa::vector<float> per2(sw), flat2(sw);
        expect(ref_qwen4_mtp_hidden_norm(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::per_stream, scaled, w, per2)
                   .ok());
        expect(ref_qwen4_mtp_hidden_norm(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::flat, scaled, w, flat2)
                   .ok());
        double per_shift = 0.0, flat_shift = 0.0;
        for (size_t i = 0u; i < sw; ++i)
        {
            per_shift  = std::max(per_shift, std::fabs(double(per2[i]) - double(per[i])));
            flat_shift = std::max(flat_shift, std::fabs(double(flat2[i]) - double(flat[i])));
        }
        expect(per_shift <= 1e-5);
        expect(flat_shift > 1.0e-2);
        // Equal energies -> the two readings coincide (flat is a special case).
        for (uint64_t c = 0u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                X[c * H + i] = X[i];
            }
        }
        expect(ref_qwen4_mtp_hidden_norm(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::per_stream, X, w, per)
                   .ok());
        expect(ref_qwen4_mtp_hidden_norm(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::flat, X, w, flat)
                   .ok());
        for (size_t i = 0u; i < sw; ++i)
        {
            expect(std::fabs(double(per[i]) - double(flat[i])) <= 1e-5 * std::max(1.0f, std::fabs(per[i])));
        }
    };

    "mtp_fc_combine_vs_naive"_test = [] {
        const auto           g = Qwen4Geometry::mock_small();
        const uint64_t       C = g.hc_streams, H = g.hidden_size, sw = C * H;
        constexpr float      eps = 1.0e-6f;
        Rng                  rng{ 0xE4B0B0ull };
        luisa::vector<float> h(sw), emb(H), hnorm(sw), enorm(H), fc_emb(H * H), fc_hid(H * H), out(sw);
        for (auto& v : h)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : emb)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : hnorm)
        {
            v = rng.u(-0.1f, 0.1f);
        }
        for (auto& v : enorm)
        {
            v = rng.u(-0.1f, 0.1f);
        }
        for (auto& v : fc_emb)
        {
            v = rng.u(-0.5f, 0.5f);
        }
        for (auto& v : fc_hid)
        {
            v = rng.u(-0.5f, 0.5f);
        }
        // Distinct stream energies so the per-stream eh_proj and a
        // replicate-the-result dataflow cannot coincide.
        for (uint64_t c = 0u; c < C; ++c)
        {
            const float amp = 1.0f + 2.0f * float(c);
            for (uint64_t i = 0u; i < H; ++i)
            {
                h[c * H + i] *= amp;
            }
        }
        expect(ref_qwen4_mtp_fc_combine(g, eps, Qwen4NormConvention::one_plus_w, h, emb, hnorm, enorm, fc_emb, fc_hid, out)
                   .ok());
        luisa::vector<float> want(sw);
        // The naive twin follows the PRODUCTION mode, so flipping
        // kQwen4MtpHiddenNorm keeps this cross-check meaningful (the mode
        // itself is pinned separately by mtp_hidden_norm_choice_is_pinned and
        // by the per-stream vs flat distinction test above).
        naive_mtp_fc(g, eps, Qwen4NormConvention::one_plus_w, qwen4_mtp_hidden_norm(), h, emb, hnorm, enorm, fc_emb, fc_hid, want);
        for (size_t i = 0u; i < sw; ++i)
        {
            expect(std::fabs(double(out[i]) - double(want[i])) <= 1e-5 + 1e-5 * std::fabs(double(want[i])));
        }
        // C > 1: the streams are NOT replicas any more (the old
        // project-once-then-replicate code produced identical streams by
        // construction, so this is exactly what distinguishes the two).
        bool streams_differ = false;
        for (uint64_t c = 1u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                if (std::fabs(double(out[c * H + i]) - double(out[i])) > 1e-3) { streams_differ = true; }
            }
        }
        expect(streams_differ);
        // ... and the per-stream difference is exactly the fc_hidden term.
        for (uint64_t c = 1u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                const double lhs      = double(out[c * H + i]) - double(out[i]);
                const double want_lhs = double(want[c * H + i]) - double(want[i]);
                expect(std::fabs(lhs - want_lhs) <= 1e-5);
            }
        }
        // Stream-invariant hidden AND stream-invariant gamma -> stream-invariant
        // output: the old replicate result is the special case, never a
        // different function.
        for (uint64_t c = 0u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                h[c * H + i]     = h[i];
                hnorm[c * H + i] = hnorm[i];
            }
        }
        expect(ref_qwen4_mtp_fc_combine(g, eps, Qwen4NormConvention::one_plus_w, h, emb, hnorm, enorm, fc_emb, fc_hid, out)
                   .ok());
        for (uint64_t c = 1u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                expect(std::fabs(double(out[c * H + i]) - double(out[i])) <= 1e-5 * std::max(1.0f, std::fabs(out[i])));
            }
        }
        // Wrong shapes fail closed (never a reinterpretation of an old [H, C*H]
        // fc_hidden or a truncated gamma).
        luisa::vector<float> bad_h(sw - 1u, 0.0f);
        expect(!ref_qwen4_mtp_fc_combine(g, eps, Qwen4NormConvention::one_plus_w, h, emb, hnorm, enorm, fc_emb, fc_hid, bad_h)
                    .ok());
        luisa::vector<float> bad_gamma(H, 0.0f);
        expect(!ref_qwen4_mtp_hidden_norm(g, eps, Qwen4NormConvention::one_plus_w, Qwen4MtpHiddenNorm::per_stream, h, bad_gamma, out)
                    .ok());
    };
}

int main(int argc, char* argv[])
{
    // The vendored Boost.UT runs "..."_test bodies eagerly at registration, so
    // the suites are registered explicitly here.
    reg_embed_matmul();
    reg_hc();
    reg_gdn_conv_gates();
    reg_gdn_recurrent_chunk();
    reg_gdn_out_norm();
    reg_qsa_prepare_compress();
    reg_qsa_topk_attn();
    reg_moe();
    reg_mtp_fc_math();
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
}
