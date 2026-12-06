// Qwen4-35B-A3B engine layer -- portable Luisa DSL operators + FP64 CPU
// reference oracles (Plan 03A). See qwen4_dsl_ops.h for the full contract.
//
// Never throws, no RTTI, fail-closed: every ordinary failure is a Status.

#include "qwen4/qwen4_dsl_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include <luisa/dsl/sugar.h>

#include "qwen4/qwen4_ngram.h"

namespace luisa::qwen4 {

namespace {

// ---------------------------------------------------------------------------
// Shared host helpers.
// ---------------------------------------------------------------------------
[[nodiscard]] Status err_invalid_ops(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_overflow_ops(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::out_of_memory, std::move(message), std::move(detail));
}

[[nodiscard]] double sigmoid64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }
[[nodiscard]] double silu64(double x) noexcept { return x * sigmoid64(x); }
[[nodiscard]] double softplus64(double x) noexcept {
    // Threshold 20 (the reference softplus behavior): above it softplus == x.
    return x > 20.0 ? x : std::log(1.0 + std::exp(x));
}

// Partial NeoX rotate-half RoPE of the pair (x0, x1) = (row[i], row[i+half])
// at logical position pos: angle = pos * theta^(-2i/rope_dims).
inline void rope_pair64(double &x0, double &x1, double pos, uint32_t pair, uint32_t rope_dims,
                        double theta) noexcept {
    const double angle =
        pos * std::pow(theta, -2.0 * static_cast<double>(pair) / static_cast<double>(rope_dims));
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double a = x0 * c - x1 * s;
    const double b = x0 * s + x1 * c;
    x0 = a;
    x1 = b;
}

// (1+w)-convention per-head RMSNorm of row[0..n) in place (FP64 accumulation).
inline void rmsnorm_row64(double *row, const float *w, uint32_t n, double eps,
                          bool one_plus_w) noexcept {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; ++i) { ss += row[i] * row[i]; }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
    for (uint32_t i = 0u; i < n; ++i) {
        const double we = one_plus_w ? 1.0 + static_cast<double>(w[i]) : static_cast<double>(w[i]);
        row[i] *= inv * we;
    }
}

}// namespace

// ===========================================================================
// A. FP64 CPU reference oracles.
// ===========================================================================

Status ref_qwen4_embed_replicate4(luisa::span<const uint32_t> tokens,
                                  luisa::span<const float> embed_f32, uint32_t H, uint32_t C,
                                  luisa::span<float> X_out) noexcept {
    if (H == 0u || C == 0u) {
        return err_invalid_ops("embed replicate requires nonzero H/C", "geometry");
    }
    const uint64_t T = tokens.size();
    if (embed_f32.size() % H != 0u || X_out.size() != T * C * H) {
        return err_invalid_ops("embed replicate shape mismatch", "shapes");
    }
    const uint64_t vocab = embed_f32.size() / H;
    for (uint64_t t = 0u; t < T; ++t) {
        if (static_cast<uint64_t>(tokens[t]) >= vocab) {
            return err_invalid_ops("embed token id out of range", "tokens");
        }
    }
    for (uint64_t t = 0u; t < T; ++t) {
        const float *src = embed_f32.data() + static_cast<uint64_t>(tokens[t]) * H;
        for (uint64_t c = 0u; c < C; ++c) {
            float *dst = X_out.data() + (t * C + c) * H;
            for (uint64_t d = 0u; d < H; ++d) { dst[d] = src[d]; }
        }
    }
    return Status::success();
}

Status ref_qwen4_matmul(luisa::span<const float> x, uint64_t M, uint64_t K,
                        luisa::span<const float> w, uint64_t N, luisa::span<float> y,
                        luisa::span<const float> residual_opt) noexcept {
    if (M == 0u || N == 0u || K == 0u || x.size() != M * K || w.size() != N * K ||
        y.size() != M * N || (!residual_opt.empty() && residual_opt.size() != M * N)) {
        return err_invalid_ops("matmul shape mismatch", "shapes");
    }
    const bool has_residual = !residual_opt.empty();
    for (uint64_t m = 0u; m < M; ++m) {
        for (uint64_t n = 0u; n < N; ++n) {
            double acc = has_residual ? static_cast<double>(residual_opt[m * N + n]) : 0.0;
            const float *xr = x.data() + m * K;
            const float *wr = w.data() + n * K;
            for (uint64_t k = 0u; k < K; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            }
            y[m * N + n] = static_cast<float>(acc);
        }
    }
    return Status::success();
}

Status ref_qwen4_hc_branch_rmsnorm(luisa::span<const float> X, luisa::span<const float> w,
                                   uint32_t C, uint32_t H, float eps, Qwen4NormConvention conv,
                                   luisa::span<float> norm_out) noexcept {
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    if (C == 0u || H == 0u || X.size() % sw != 0u || w.size() != sw || norm_out.size() != X.size()) {
        return err_invalid_ops("HC branch rmsnorm shape mismatch", "shapes");
    }
    const uint64_t T = X.size() / sw;
    const bool one_plus = conv == Qwen4NormConvention::one_plus_w;
    const double eps64 = static_cast<double>(eps);
    luisa::vector<double> row;// [H] scratch (fully overwritten before every read)
    luisa::vector_resize(row, H);
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t c = 0u; c < C; ++c) {
            const uint64_t base = t * sw + c * H;
            for (uint64_t i = 0u; i < H; ++i) { row[i] = X[base + i]; }
            rmsnorm_row64(row.data(), w.data() + c * H, H, eps64, one_plus);
            for (uint64_t i = 0u; i < H; ++i) {
                norm_out[base + i] = static_cast<float>(row[i]);
            }
        }
    }
    return Status::success();
}

Status ref_qwen4_hc_pre_mix(luisa::span<const float> norm_X, luisa::span<const float> w_down,
                            luisa::span<const float> w_up, luisa::span<const float> w_inject_opt,
                            uint32_t C, uint32_t H, uint32_t B, luisa::span<float> block_in_out,
                            luisa::span<float> inject_out_opt) noexcept {
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    if (C == 0u || H == 0u || B == 0u || norm_X.size() % sw != 0u || w_down.size() != B * sw ||
        w_up.size() != sw * B) {
        return err_invalid_ops("HC pre-mix shape mismatch", "shapes");
    }
    const uint64_t T = norm_X.size() / sw;
    if (block_in_out.size() != T * H) {
        return err_invalid_ops("HC pre-mix block_in shape mismatch", "block_in");
    }
    const bool has_inject = !w_inject_opt.empty();
    if (has_inject && (w_inject_opt.size() != static_cast<uint64_t>(C) * sw ||
                       inject_out_opt.size() != T * C)) {
        return err_invalid_ops("HC pre-mix inject shape mismatch", "inject");
    }
    const double inv_c = 1.0 / static_cast<double>(C);
    // Both scratch rows are fully overwritten element by element before any
    // read, so no zero-initialization is required.
    luisa::vector<double> r;
    luisa::vector<double> g;
    luisa::vector_resize(r, B);
    luisa::vector_resize(g, sw);
    for (uint64_t t = 0u; t < T; ++t) {
        const float *nx = norm_X.data() + t * sw;
        // r = SiLU((W_down * norm_X) / C)
        for (uint64_t b = 0u; b < B; ++b) {
            double acc = 0.0;
            const float *wr = w_down.data() + b * sw;
            for (uint64_t i = 0u; i < sw; ++i) {
                acc += static_cast<double>(wr[i]) * static_cast<double>(nx[i]);
            }
            r[b] = silu64(acc * inv_c);
        }
        // G = sigmoid(W_up * r)
        for (uint64_t i = 0u; i < sw; ++i) {
            double acc = 0.0;
            const float *wr = w_up.data() + i * B;
            for (uint64_t b = 0u; b < B; ++b) {
                acc += static_cast<double>(wr[b]) * r[b];
            }
            g[i] = sigmoid64(acc);
        }
        // block_in[t, d] = (1/C) * sum_c G[t, c*H+d] * norm_X[t, c*H+d]
        for (uint64_t d = 0u; d < H; ++d) {
            double acc = 0.0;
            for (uint64_t c = 0u; c < C; ++c) {
                acc += g[c * H + d] * static_cast<double>(nx[c * H + d]);
            }
            block_in_out[t * H + d] = static_cast<float>(acc * inv_c);
        }
        if (has_inject) {
            // inj[t, c] = 2 * sigmoid((W_inject * norm_X)[t, c] / C)
            for (uint64_t c = 0u; c < C; ++c) {
                double acc = 0.0;
                const float *wr = w_inject_opt.data() + c * sw;
                for (uint64_t i = 0u; i < sw; ++i) {
                    acc += static_cast<double>(wr[i]) * static_cast<double>(nx[i]);
                }
                inject_out_opt[t * C + c] = static_cast<float>(2.0 * sigmoid64(acc * inv_c));
            }
        }
    }
    return Status::success();
}

Status ref_qwen4_hc_post_inject(luisa::span<const float> X_unnorm, luisa::span<const float> y,
                                luisa::span<const float> inj, uint32_t C, uint32_t H,
                                luisa::span<float> X_out) noexcept {
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    if (C == 0u || H == 0u || X_unnorm.size() % sw != 0u || X_out.size() != X_unnorm.size()) {
        return err_invalid_ops("HC post-inject shape mismatch", "shapes");
    }
    const uint64_t T = X_unnorm.size() / sw;
    if (y.size() != T * H || inj.size() != T * C) {
        return err_invalid_ops("HC post-inject y/inj shape mismatch", "shapes");
    }
    // Aliasing-safe: X_out may be X_unnorm. Element (t, c, d) reads only
    // X_unnorm[t, c, d], y[t, d] and inj[t, c], so an in-place elementwise
    // update is exact.
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t c = 0u; c < C; ++c) {
            const double inject = static_cast<double>(inj[t * C + c]);
            for (uint64_t d = 0u; d < H; ++d) {
                const uint64_t idx = (t * C + c) * H + d;
                X_out[idx] = static_cast<float>(static_cast<double>(X_unnorm[idx]) +
                                                inject * static_cast<double>(y[t * H + d]));
            }
        }
    }
    return Status::success();
}

Status ref_qwen4_gdn_conv4_silu_l2norm(luisa::span<const float> qkv_in,
                                       luisa::span<const float> conv_w,
                                       luisa::span<const float> history_in, uint32_t qk_heads,
                                       uint32_t v_heads, uint32_t head_dim, float eps,
                                       luisa::span<float> q_out, luisa::span<float> k_out,
                                       luisa::span<float> v_out,
                                       luisa::span<float> history_out) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    const uint64_t qkv = 2u * q_dim + v_dim;
    if (qk_heads == 0u || v_heads == 0u || head_dim == 0u || qkv_in.size() % qkv != 0u ||
        qkv == 0u || conv_w.size() % qkv != 0u) {
        return err_invalid_ops("GDN conv shape mismatch", "shapes");
    }
    const uint64_t T = qkv_in.size() / qkv;
    const uint64_t k_conv = conv_w.size() / qkv;
    if (k_conv < 2u || history_in.size() != (k_conv - 1u) * qkv ||
        history_out.size() != (k_conv - 1u) * qkv || q_out.size() != T * q_dim ||
        k_out.size() != T * q_dim || v_out.size() != T * v_dim) {
        return err_invalid_ops("GDN conv history/output shape mismatch", "shapes");
    }
    const uint64_t hist = k_conv - 1u;
    const double eps64 = static_cast<double>(eps);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    // conv + SiLU into a temporary, then per-head norms.
    luisa::vector<double> conv_row;// [qkv] fully overwritten per t
    luisa::vector_resize(conv_row, qkv);
    auto sample_at = [&](int64_t tau, uint64_t ch) -> double {
        if (tau >= 0) {
            return static_cast<double>(qkv_in[static_cast<uint64_t>(tau) * qkv + ch]);
        }
        // tau in [-hist, -1]: history_in[hist + tau].
        return static_cast<double>(history_in[static_cast<uint64_t>(static_cast<int64_t>(hist) + tau) * qkv + ch]);
    };
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t ch = 0u; ch < qkv; ++ch) {
            double acc = 0.0;
            for (uint64_t k = 0u; k < k_conv; ++k) {
                const int64_t tau = static_cast<int64_t>(t) - static_cast<int64_t>(k_conv - 1u - k);
                acc += static_cast<double>(conv_w[ch * k_conv + k]) * sample_at(tau, ch);
            }
            conv_row[ch] = silu64(acc);
        }
        // Per-head L2 norm on Q and K (sum, not mean; eps inside rsqrt), Q scaled.
        for (uint32_t h = 0u; h < qk_heads; ++h) {
            double ss = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const double v = conv_row[h * head_dim + d];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss + eps64);
            for (uint32_t d = 0u; d < head_dim; ++d) {
                q_out[(t * qk_heads + h) * head_dim + d] =
                    static_cast<float>(conv_row[h * head_dim + d] * inv * q_scale);
            }
        }
        for (uint32_t h = 0u; h < qk_heads; ++h) {
            double ss = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const double v = conv_row[q_dim + h * head_dim + d];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss + eps64);
            for (uint32_t d = 0u; d < head_dim; ++d) {
                k_out[(t * qk_heads + h) * head_dim + d] =
                    static_cast<float>(conv_row[q_dim + h * head_dim + d] * inv);
            }
        }
        for (uint64_t d = 0u; d < v_dim; ++d) {
            v_out[t * v_dim + d] = static_cast<float>(conv_row[2u * q_dim + d]);
        }
    }
    // history_out[j] = raw sample at time T - hist + j of [history_in, qkv_in].
    for (uint64_t j = 0u; j < hist; ++j) {
        const int64_t tau = static_cast<int64_t>(T) - static_cast<int64_t>(hist) +
                            static_cast<int64_t>(j);
        for (uint64_t ch = 0u; ch < qkv; ++ch) {
            history_out[j * qkv + ch] = static_cast<float>(sample_at(tau, ch));
        }
    }
    return Status::success();
}

Status ref_qwen4_gdn_gates(luisa::span<const float> a, luisa::span<const float> b,
                           luisa::span<const float> a_log, luisa::span<const float> dt_bias,
                           luisa::span<float> beta_out, luisa::span<float> g_out) noexcept {
    if (a.size() != b.size() || a.size() % 1u != 0u || a_log.size() == 0u ||
        dt_bias.size() != a_log.size() || beta_out.size() != a.size() ||
        g_out.size() != a.size() || a.size() % a_log.size() != 0u) {
        return err_invalid_ops("GDN gates shape mismatch", "shapes");
    }
    const uint64_t Vh = a_log.size();
    const uint64_t T = a.size() / Vh;
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t h = 0u; h < Vh; ++h) {
            const uint64_t i = t * Vh + h;
            beta_out[i] = static_cast<float>(sigmoid64(static_cast<double>(b[i])));
            g_out[i] = static_cast<float>(-std::exp(static_cast<double>(a_log[h])) *
                                          softplus64(static_cast<double>(a[i]) +
                                                     static_cast<double>(dt_bias[h])));
        }
    }
    return Status::success();
}

Status ref_qwen4_gdn_recurrent(luisa::span<const float> q, luisa::span<const float> k,
                               luisa::span<const float> v, luisa::span<const float> beta,
                               luisa::span<const float> g, luisa::span<float> state_inout,
                               uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim,
                               luisa::span<float> out) noexcept {
    const uint64_t qk_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (qk_heads == 0u || v_heads == 0u || head_dim == 0u || v_heads % qk_heads != 0u ||
        q.size() != k.size() || q.size() % qk_dim != 0u || v.size() % v_dim != 0u ||
        beta.size() != g.size() || beta.size() % v_heads != 0u ||
        state_inout.size() != static_cast<uint64_t>(v_heads) * head_dim * head_dim) {
        return err_invalid_ops("GDN recurrent shape mismatch", "shapes");
    }
    const uint64_t T = q.size() / qk_dim;
    if (v.size() != T * v_dim || beta.size() != T * v_heads || out.size() != T * v_dim) {
        return err_invalid_ops("GDN recurrent T mismatch", "shapes");
    }
    const uint32_t group = v_heads / qk_heads;
    const uint64_t D = head_dim;
    luisa::vector<double> S;// [D, D] state copy, fully loaded from `state`
    luisa::vector<double> pred;// [D] fully overwritten per t
    luisa::vector_resize(S, D * D);
    luisa::vector_resize(pred, D);
    for (uint64_t h = 0u; h < v_heads; ++h) {
        // Qwen4 mapping: each Q/K head serves `group` CONSECUTIVE V heads.
        const uint32_t qkh = static_cast<uint32_t>(h) / group;
        float *state = state_inout.data() + h * D * D;
        for (uint64_t i = 0u; i < D * D; ++i) { S[i] = static_cast<double>(state[i]); }
        for (uint64_t t = 0u; t < T; ++t) {
            const double alpha = std::exp(static_cast<double>(g[t * v_heads + h]));
            const double bt = static_cast<double>(beta[t * v_heads + h]);
            const float *qr = q.data() + (t * qk_heads + qkh) * D;
            const float *kr = k.data() + (t * qk_heads + qkh) * D;
            const float *vr = v.data() + (t * v_heads + h) * D;
            // S_bar = exp(g) * S; pred = S_bar^T k.
            for (uint64_t vv = 0u; vv < D; ++vv) {
                double p = 0.0;
                for (uint64_t kk = 0u; kk < D; ++kk) {
                    S[kk * D + vv] *= alpha;
                    p += S[kk * D + vv] * static_cast<double>(kr[kk]);
                }
                pred[vv] = p;
            }
            // S += beta * outer(k, v - pred); o = S^T q.
            for (uint64_t vv = 0u; vv < D; ++vv) {
                const double err = static_cast<double>(vr[vv]) - pred[vv];
                double o = 0.0;
                for (uint64_t kk = 0u; kk < D; ++kk) {
                    S[kk * D + vv] += bt * static_cast<double>(kr[kk]) * err;
                    o += S[kk * D + vv] * static_cast<double>(qr[kk]);
                }
                out[(t * v_heads + h) * D + vv] = static_cast<float>(o);
            }
        }
        for (uint64_t i = 0u; i < D * D; ++i) { state[i] = static_cast<float>(S[i]); }
    }
    return Status::success();
}

Status ref_qwen4_gdn_chunk64_wy_ut(luisa::span<const float> q, luisa::span<const float> k,
                                   luisa::span<const float> v, luisa::span<const float> beta,
                                   luisa::span<const float> g, luisa::span<float> state_inout,
                                   uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim,
                                   luisa::span<float> out) noexcept {
    const uint64_t qk_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (qk_heads == 0u || v_heads == 0u || head_dim == 0u || v_heads % qk_heads != 0u ||
        q.size() != k.size() || q.size() % qk_dim != 0u || v.size() % v_dim != 0u ||
        beta.size() != g.size() || beta.size() % v_heads != 0u ||
        state_inout.size() != static_cast<uint64_t>(v_heads) * head_dim * head_dim) {
        return err_invalid_ops("GDN chunk shape mismatch", "shapes");
    }
    const uint64_t T = q.size() / qk_dim;
    if (v.size() != T * v_dim || beta.size() != T * v_heads || out.size() != T * v_dim) {
        return err_invalid_ops("GDN chunk T mismatch", "shapes");
    }
    constexpr uint64_t CHUNK = 64u;
    const uint32_t group = v_heads / qk_heads;
    const uint64_t D = head_dim;
    // Per-head FP64 workspaces. Every entry that is ever read is written first
    // ([0, count) for the chunk-sized ones, [0, i] for the UT stage), so the
    // uninitialized resize is exact and skips the zero-fill.
    luisa::vector<double> A;// [CHUNK, CHUNK] strict-lower KKT, then its UT inverse
    luisa::vector<double> sg;// [CHUNK] chunk-local cumulative log decay
    luisa::vector<double> sb;// [CHUNK] chunk betas
    luisa::vector<double> W;// [CHUNK, D] W = A_inv diag(beta exp(sg)) K
    luisa::vector<double> v_new;// [CHUNK, D] v_new = U - W H_c
    luisa::vector<double> H;// [D, D] chunk-start state (key-first [k][v])
    luisa::vector<double> stage;// [CHUNK] UT row staging (hoisted out of the t0 loop)
    luisa::vector_resize(A, CHUNK * CHUNK);
    luisa::vector_resize(sg, CHUNK);
    luisa::vector_resize(sb, CHUNK);
    luisa::vector_resize(W, CHUNK * D);
    luisa::vector_resize(v_new, CHUNK * D);
    luisa::vector_resize(H, D * D);
    luisa::vector_resize(stage, CHUNK);
    for (uint64_t h = 0u; h < v_heads; ++h) {
        const uint32_t qkh = static_cast<uint32_t>(h) / group;
        float *state = state_inout.data() + h * D * D;
        for (uint64_t i = 0u; i < D * D; ++i) { H[i] = static_cast<double>(state[i]); }
        for (uint64_t t0 = 0u; t0 < T; t0 += CHUNK) {
            const uint64_t count = std::min<uint64_t>(CHUNK, T - t0);
            auto k_at = [&](uint64_t i, uint64_t d) -> double {
                return static_cast<double>(k[(t0 + i) * qk_dim + qkh * D + d]);
            };
            auto q_at = [&](uint64_t i, uint64_t d) -> double {
                return static_cast<double>(q[(t0 + i) * qk_dim + qkh * D + d]);
            };
            auto v_at = [&](uint64_t i, uint64_t d) -> double {
                return static_cast<double>(v[(t0 + i) * v_dim + h * D + d]);
            };
            // Chunk-local cumulative log decay and betas.
            double sum = 0.0;
            for (uint64_t i = 0u; i < count; ++i) {
                sum += static_cast<double>(g[(t0 + i) * v_heads + h]);
                sg[i] = sum;
                sb[i] = static_cast<double>(beta[(t0 + i) * v_heads + h]);
            }
            // A[i,j] = beta_i (k_i . k_j) exp(sg_i - sg_j), i > j (strict lower).
            for (uint64_t i = 0u; i < count; ++i) {
                for (uint64_t j = 0u; j < count; ++j) {
                    double value = 0.0;
                    if (i > j) {
                        double dot = 0.0;
                        for (uint64_t d = 0u; d < D; ++d) { dot += k_at(i, d) * k_at(j, d); }
                        value = sb[i] * dot * std::exp(sg[i] - sg[j]);
                    }
                    A[i * CHUNK + j] = value;
                }
            }
            // UT transform: A <- (I + strict_lower(A))^-1 by forward substitution.
            // Row i is staged before any element overwrites the still-needed
            // original row-i values (the same staging the GPU kernel does).
            // `stage` is hoisted above the t0 loop (its [0, i] entries are fully
            // rewritten every iteration).
            for (uint64_t i = 0u; i < count; ++i) {
                for (uint64_t j = 0u; j <= i; ++j) {
                    double value = (i == j) ? 1.0 : 0.0;
                    for (uint64_t l = j; l < i; ++l) {
                        value -= A[i * CHUNK + l] * A[l * CHUNK + j];
                    }
                    stage[j] = value;
                }
                for (uint64_t j = 0u; j <= i; ++j) { A[i * CHUNK + j] = stage[j]; }
            }
            // W = A_inv * diag(beta * exp(sg)) * K.
            for (uint64_t i = 0u; i < count; ++i) {
                for (uint64_t d = 0u; d < D; ++d) {
                    double value = 0.0;
                    for (uint64_t j = 0u; j <= i; ++j) {
                        value += A[i * CHUNK + j] * sb[j] * std::exp(sg[j]) * k_at(j, d);
                    }
                    W[i * D + d] = value;
                }
            }
            // v_new = A_inv * diag(beta) * V - W * H_c.
            for (uint64_t i = 0u; i < count; ++i) {
                for (uint64_t d = 0u; d < D; ++d) {
                    double u = 0.0;
                    for (uint64_t j = 0u; j <= i; ++j) {
                        u += A[i * CHUNK + j] * sb[j] * v_at(j, d);
                    }
                    double correction = 0.0;
                    for (uint64_t dd = 0u; dd < D; ++dd) {
                        correction += W[i * D + dd] * H[dd * D + d];
                    }
                    v_new[i * D + d] = u - correction;
                }
            }
            // o_i = exp(sg_i) * q_i H_c + sum_{j<=i} (q_i.k_j) exp(sg_i - sg_j) v_new[j].
            for (uint64_t i = 0u; i < count; ++i) {
                for (uint64_t d = 0u; d < D; ++d) {
                    double cross = 0.0;
                    for (uint64_t dd = 0u; dd < D; ++dd) {
                        cross += q_at(i, dd) * H[dd * D + d];
                    }
                    cross *= std::exp(sg[i]);
                    double intra = 0.0;
                    for (uint64_t j = 0u; j <= i; ++j) {
                        double dot = 0.0;
                        for (uint64_t dd = 0u; dd < D; ++dd) {
                            dot += q_at(i, dd) * k_at(j, dd);
                        }
                        intra += dot * std::exp(sg[i] - sg[j]) * v_new[j * D + d];
                    }
                    out[((t0 + i) * v_heads + h) * D + d] = static_cast<float>(cross + intra);
                }
            }
            // H = exp(sg_last) * H + sum_i k_i (x) v_new[i] * exp(sg_last - sg_i).
            const double g_last = sg[count - 1u];
            for (uint64_t d = 0u; d < D; ++d) {
                for (uint64_t dv = 0u; dv < D; ++dv) {
                    double value = H[d * D + dv] * std::exp(g_last);
                    for (uint64_t i = 0u; i < count; ++i) {
                        value += k_at(i, d) * v_new[i * D + dv] * std::exp(g_last - sg[i]);
                    }
                    H[d * D + dv] = value;
                }
            }
        }
        for (uint64_t i = 0u; i < D * D; ++i) { state[i] = static_cast<float>(H[i]); }
    }
    return Status::success();
}

Status ref_qwen4_gdn_sigmoid_gated_rmsnorm(luisa::span<const float> x,
                                           luisa::span<const float> z,
                                           luisa::span<const float> w, uint32_t v_heads,
                                           uint32_t head_dim, float eps,
                                           luisa::span<float> out) noexcept {
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (v_heads == 0u || head_dim == 0u || x.size() % v_dim != 0u || z.size() != x.size() ||
        w.size() != head_dim || out.size() != x.size()) {
        return err_invalid_ops("GDN gated rmsnorm shape mismatch", "shapes");
    }
    const uint64_t T = x.size() / v_dim;
    const double eps64 = static_cast<double>(eps);
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t h = 0u; h < v_heads; ++h) {
            const uint64_t base = (t * v_heads + h) * head_dim;
            double ss = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const double v = static_cast<double>(x[base + d]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) + eps64);
            for (uint32_t d = 0u; d < head_dim; ++d) {
                // DIRECT stored scale (NOT 1+w) and a sigmoid(z) output gate.
                const double n = static_cast<double>(x[base + d]) * inv *
                                 static_cast<double>(w[d]);
                out[base + d] = static_cast<float>(n * sigmoid64(static_cast<double>(z[base + d])));
            }
        }
    }
    return Status::success();
}

Status ref_qwen4_qsa_prepare_qkv_idx(
    luisa::span<const float> q_gate, luisa::span<const float> k_in, luisa::span<const float> idx_qk,
    luisa::span<const float> q_norm_w, luisa::span<const float> k_norm_w,
    luisa::span<const float> idx_q_norm_w, uint32_t pos0, uint32_t q_heads, uint32_t kv_heads,
    uint32_t head_dim, uint32_t idx_q_heads, uint32_t idx_head_dim, uint32_t rope_dims,
    float rope_theta, float eps, Qwen4NormConvention conv, luisa::span<float> q_out,
    luisa::span<float> gate_out, luisa::span<float> k_out, luisa::span<float> idx_q_out,
    luisa::span<float> idx_raw_k_out) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(kv_heads) * head_dim;
    const uint64_t idx_q_dim = static_cast<uint64_t>(idx_q_heads) * idx_head_dim;
    const uint64_t idx_dim = static_cast<uint64_t>(idx_q_heads + 1u) * idx_head_dim;
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || idx_q_heads == 0u ||
        idx_head_dim == 0u || rope_dims == 0u || rope_dims % 2u != 0u || rope_dims > head_dim ||
        rope_dims > idx_head_dim || q_gate.size() % (2u * q_dim) != 0u) {
        return err_invalid_ops("QSA prepare shape mismatch", "shapes");
    }
    const uint64_t T = q_gate.size() / (2u * q_dim);
    if (k_in.size() != T * kv_dim || idx_qk.size() != T * idx_dim || q_norm_w.size() != head_dim ||
        k_norm_w.size() != head_dim || idx_q_norm_w.size() != idx_head_dim ||
        q_out.size() != T * q_dim || gate_out.size() != T * q_dim || k_out.size() != T * kv_dim ||
        idx_q_out.size() != T * idx_q_dim || idx_raw_k_out.size() != T * idx_head_dim) {
        return err_invalid_ops("QSA prepare output shape mismatch", "shapes");
    }
    const bool one_plus = conv == Qwen4NormConvention::one_plus_w;
    const double eps64 = static_cast<double>(eps);
    const double theta = static_cast<double>(rope_theta);
    const uint32_t half = rope_dims / 2u;
    luisa::vector<double> row;// [max(head_dim, idx_head_dim)] per-head scratch
    luisa::vector_resize(row, std::max<uint64_t>(head_dim, idx_head_dim));
    for (uint64_t t = 0u; t < T; ++t) {
        const double pos = static_cast<double>(pos0 + t);
        // Q heads: per-head [Q | gate] split, norm + RoPE on Q only.
        for (uint32_t h = 0u; h < q_heads; ++h) {
            const float *src = q_gate.data() + t * 2u * q_dim + h * 2u * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) { row[d] = static_cast<double>(src[d]); }
            rmsnorm_row64(row.data(), q_norm_w.data(), head_dim, eps64, one_plus);
            for (uint32_t i = 0u; i < half; ++i) {
                rope_pair64(row[i], row[i + half], pos, i, rope_dims, theta);
            }
            for (uint32_t d = 0u; d < head_dim; ++d) {
                q_out[(t * q_heads + h) * head_dim + d] = static_cast<float>(row[d]);
                gate_out[(t * q_heads + h) * head_dim + d] = src[head_dim + d];
            }
        }
        // K heads: norm + RoPE.
        for (uint32_t h = 0u; h < kv_heads; ++h) {
            const float *src = k_in.data() + (t * kv_heads + h) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) { row[d] = static_cast<double>(src[d]); }
            rmsnorm_row64(row.data(), k_norm_w.data(), head_dim, eps64, one_plus);
            for (uint32_t i = 0u; i < half; ++i) {
                rope_pair64(row[i], row[i + half], pos, i, rope_dims, theta);
            }
            for (uint32_t d = 0u; d < head_dim; ++d) {
                k_out[(t * kv_heads + h) * head_dim + d] = static_cast<float>(row[d]);
            }
        }
        // Index queries: norm + RoPE.
        for (uint32_t h = 0u; h < idx_q_heads; ++h) {
            const float *src = idx_qk.data() + t * idx_dim + h * idx_head_dim;
            for (uint32_t d = 0u; d < idx_head_dim; ++d) { row[d] = static_cast<double>(src[d]); }
            rmsnorm_row64(row.data(), idx_q_norm_w.data(), idx_head_dim, eps64, one_plus);
            for (uint32_t i = 0u; i < half; ++i) {
                rope_pair64(row[i], row[i + half], pos, i, rope_dims, theta);
            }
            for (uint32_t d = 0u; d < idx_head_dim; ++d) {
                idx_q_out[(t * idx_q_heads + h) * idx_head_dim + d] = static_cast<float>(row[d]);
            }
        }
        // Shared raw index key: un-normalized, un-rotated.
        const float *src = idx_qk.data() + t * idx_dim + idx_q_dim;
        for (uint32_t d = 0u; d < idx_head_dim; ++d) { idx_raw_k_out[t * idx_head_dim + d] = src[d]; }
    }
    return Status::success();
}

Status ref_qwen4_qsa_compress_groups(luisa::span<const float> idx_raw_k,
                                     luisa::span<float> raw_k_tail_inout, uint32_t &tail_len_inout,
                                     uint32_t &group_start_pos_inout,
                                     luisa::span<const float> idx_k_norm_w,
                                     luisa::span<float> compressed_k, uint32_t block_size,
                                     uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta,
                                     float eps, Qwen4NormConvention conv) noexcept {
    if (block_size < 2u || idx_head_dim == 0u || rope_dims == 0u || rope_dims % 2u != 0u ||
        rope_dims > idx_head_dim || idx_raw_k.size() % idx_head_dim != 0u ||
        raw_k_tail_inout.size() != static_cast<uint64_t>(block_size - 1u) * idx_head_dim ||
        idx_k_norm_w.size() != idx_head_dim || tail_len_inout >= block_size) {
        return err_invalid_ops("QSA compress shape mismatch", "shapes");
    }
    const uint64_t T = idx_raw_k.size() / idx_head_dim;
    if (group_start_pos_inout % block_size != 0u) {
        return err_invalid_ops("QSA group_start_pos must be block-aligned", "group_start_pos");
    }
    const bool one_plus = conv == Qwen4NormConvention::one_plus_w;
    const double eps64 = static_cast<double>(eps);
    const double theta = static_cast<double>(rope_theta);
    const uint32_t half = rope_dims / 2u;
    // Concatenated stream S = [raw_k_tail (tail_len), idx_raw_k (T)].
    const uint64_t L = static_cast<uint64_t>(tail_len_inout) + T;
    const uint64_t num_groups = L / block_size;
    const uint64_t new_tail_len = L % block_size;
    auto s_at = [&](uint64_t j, uint32_t d) -> double {
        if (j < tail_len_inout) {
            return static_cast<double>(raw_k_tail_inout[j * idx_head_dim + d]);
        }
        return static_cast<double>(idx_raw_k[(j - tail_len_inout) * idx_head_dim + d]);
    };
    luisa::vector<double> mean;// [idx_head_dim] mean-pooled row, fully overwritten
    luisa::vector_resize(mean, idx_head_dim);
    for (uint64_t g = 0u; g < num_groups; ++g) {
        const uint64_t group_pos =
            static_cast<uint64_t>(group_start_pos_inout) + g * block_size;
        const uint64_t block = group_pos / block_size;
        // Mean-pool the raw (un-normalized, un-rotated) keys of the group.
        for (uint32_t d = 0u; d < idx_head_dim; ++d) {
            double acc = 0.0;
            for (uint32_t j = 0u; j < block_size; ++j) { acc += s_at(g * block_size + j, d); }
            mean[d] = acc / static_cast<double>(block_size);
        }
        // (1+w)-convention RMSNorm over idx_head_dim.
        double ss = 0.0;
        for (uint32_t d = 0u; d < idx_head_dim; ++d) { ss += mean[d] * mean[d]; }
        const double inv = 1.0 / std::sqrt(ss / static_cast<double>(idx_head_dim) + eps64);
        for (uint32_t d = 0u; d < idx_head_dim; ++d) {
            const double we =
                one_plus ? 1.0 + static_cast<double>(idx_k_norm_w[d])
                         : static_cast<double>(idx_k_norm_w[d]);
            mean[d] *= inv * we;
        }
        // Partial RoPE at the GROUP-START position (never an averaged position).
        for (uint32_t i = 0u; i < half; ++i) {
            rope_pair64(mean[i], mean[i + half], static_cast<double>(group_pos), i, rope_dims,
                        theta);
        }
        for (uint32_t d = 0u; d < idx_head_dim; ++d) {
            compressed_k[block * idx_head_dim + d] = static_cast<float>(mean[d]);
        }
    }
    // Remaining raw keys -> the new tail. The leftover stream positions are
    // [num_groups * block_size, L); when num_groups >= 1 they are ALL new
    // tokens, so reading them before writing the tail is race-free even
    // in-place (see the device kernel note). The unused tail slots are zeroed
    // so the whole raw_k_tail buffer is a deterministic function of the
    // logical state (chunked == contiguous bit-for-bit).
    for (uint64_t j = 0u; j < new_tail_len; ++j) {
        const uint64_t s = num_groups * block_size + j;
        for (uint32_t d = 0u; d < idx_head_dim; ++d) {
            raw_k_tail_inout[j * idx_head_dim + d] = static_cast<float>(s_at(s, d));
        }
    }
    for (uint64_t j = new_tail_len; j < block_size - 1u; ++j) {
        for (uint32_t d = 0u; d < idx_head_dim; ++d) {
            raw_k_tail_inout[j * idx_head_dim + d] = 0.0f;
        }
    }
    tail_len_inout = static_cast<uint32_t>(new_tail_len);
    group_start_pos_inout =
        static_cast<uint32_t>(static_cast<uint64_t>(group_start_pos_inout) +
                              num_groups * block_size);
    return Status::success();
}

Status ref_qwen4_qsa_select_topk(luisa::span<const float> idx_q,
                                 luisa::span<const float> compressed_k, uint32_t pos0,
                                 uint32_t block_size, uint32_t top_k_blocks,
                                 uint32_t idx_q_heads, uint32_t idx_head_dim,
                                 luisa::span<int32_t> selected_indices,
                                 uint32_t row_stride) noexcept {
    const uint64_t idx_q_dim = static_cast<uint64_t>(idx_q_heads) * idx_head_dim;
    if (idx_q_heads == 0u || idx_head_dim == 0u || block_size == 0u || top_k_blocks == 0u ||
        idx_q.size() % idx_q_dim != 0u || compressed_k.size() % idx_head_dim != 0u) {
        return err_invalid_ops("QSA select shape mismatch", "shapes");
    }
    const uint64_t T = idx_q.size() / idx_q_dim;
    const uint64_t num_blocks = compressed_k.size() / idx_head_dim;
    const uint64_t max_selected =
        static_cast<uint64_t>(top_k_blocks) * block_size + block_size;
    if (row_stride != max_selected + 1u || selected_indices.size() != T * row_stride) {
        return err_invalid_ops("QSA select row_stride mismatch", "row_stride");
    }
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(idx_head_dim));
    luisa::vector<double> scores;// [num_blocks] scored blocks (fully overwritten)
    luisa::vector<uint32_t> picked;// [top_k_blocks] top blocks (fully overwritten)
    luisa::vector<double> work;// [num_complete] selection copy (re-resized per t)
    luisa::vector_resize(scores, num_blocks);
    luisa::vector_resize(picked, top_k_blocks);
    for (uint64_t t = 0u; t < T; ++t) {
        const uint32_t pos_t = pos0 + static_cast<uint32_t>(t);
        const uint64_t num_complete = pos_t / block_size;
        for (uint64_t b = 0u; b < num_complete; ++b) {
            double score = 0.0;
            for (uint32_t h = 0u; h < idx_q_heads; ++h) {
                double dot = 0.0;
                const float *qrow = idx_q.data() + (t * idx_q_heads + h) * idx_head_dim;
                const float *krow = compressed_k.data() + b * idx_head_dim;
                for (uint32_t d = 0u; d < idx_head_dim; ++d) {
                    dot += static_cast<double>(qrow[d]) * static_cast<double>(krow[d]);
                }
                score += std::max(0.0, dot);
            }
            scores[b] = score * inv_sqrt_d;
        }
        // Deterministic top-min(num_complete, top_k): higher score wins, the
        // lower block index breaks ties. Selection order (descending score).
        const uint64_t count = std::min<uint64_t>(num_complete, top_k_blocks);
        // Mark selected blocks in a copy of the score array.
        luisa::vector_resize(work, num_complete);
        for (uint64_t b = 0u; b < num_complete; ++b) { work[b] = scores[b]; }
        for (uint64_t i = 0u; i < count; ++i) {
            uint64_t best = 0u;
            for (uint64_t b = 1u; b < num_complete; ++b) {
                if (work[b] > work[best]) { best = b; }
                // Strict > keeps the LOWER index on exact ties.
            }
            picked[i] = static_cast<uint32_t>(best);
            work[best] = -std::numeric_limits<double>::infinity();
        }
        // Ascending block order for the emission.
        std::sort(picked.begin(), picked.begin() + count);
        int32_t *row = selected_indices.data() + t * row_stride;
        uint64_t slot = 0u;
        for (uint64_t i = 0u; i < count; ++i) {
            for (uint32_t e = 0u; e < block_size; ++e) {
                row[slot++] = static_cast<int32_t>(picked[i] * block_size + e);
            }
        }
        // Current group's causal tokens [floor(pos_t/bs)*bs .. pos_t].
        const uint32_t group_base = (pos_t / block_size) * block_size;
        const uint32_t tail_count = pos_t % block_size + 1u;
        for (uint32_t e = 0u; e < tail_count; ++e) { row[slot++] = static_cast<int32_t>(group_base + e); }
        const uint32_t valid_count = static_cast<uint32_t>(slot);
        for (uint64_t s = slot; s < max_selected; ++s) { row[s] = -1; }
        row[max_selected] = static_cast<int32_t>(valid_count);
    }
    return Status::success();
}

Status ref_qwen4_qsa_sparse_attn(luisa::span<const float> q, luisa::span<const float> gate,
                                 luisa::span<const float> k_cache,
                                 luisa::span<const float> v_cache,
                                 luisa::span<const int32_t> selected_indices, uint32_t q_heads,
                                 uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected,
                                 luisa::span<float> out) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(kv_heads) * head_dim;
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u ||
        q.size() != gate.size() || q.size() % q_dim != 0u || k_cache.size() % kv_dim != 0u ||
        v_cache.size() != k_cache.size() || out.size() != q.size()) {
        return err_invalid_ops("QSA sparse attn shape mismatch", "shapes");
    }
    const uint64_t T = q.size() / q_dim;
    const uint64_t kv_len = k_cache.size() / kv_dim;
    const uint64_t row_stride = static_cast<uint64_t>(max_selected) + 1u;
    if (selected_indices.size() != T * row_stride) {
        return err_invalid_ops("QSA sparse attn selection shape mismatch", "selected_indices");
    }
    const uint32_t group = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    luisa::vector<double> acc;// [head_dim] online-softmax accumulator (explicitly zeroed)
    luisa::vector_resize(acc, head_dim);
    for (uint64_t t = 0u; t < T; ++t) {
        const int32_t *row = selected_indices.data() + t * row_stride;
        const uint32_t valid_count = static_cast<uint32_t>(row[max_selected]);
        for (uint32_t qh = 0u; qh < q_heads; ++qh) {
            const uint32_t kvh = qh / group;
            const float *qr = q.data() + (t * q_heads + qh) * head_dim;
            double m = -std::numeric_limits<double>::infinity();
            double l = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) { acc[d] = 0.0; }
            for (uint32_t j = 0u; j < valid_count; ++j) {
                const int32_t p = row[j];
                if (p < 0 || static_cast<uint64_t>(p) >= kv_len) {
                    return err_invalid_ops("QSA sparse attn selected index out of range",
                                           "selected_indices");
                }
                const float *kr = k_cache.data() + static_cast<uint64_t>(p) * kv_dim +
                                  static_cast<uint64_t>(kvh) * head_dim;
                double dot = 0.0;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                }
                const double score = dot * scale;
                const double m_new = std::max(m, score);
                const double corr = std::exp(m - m_new);
                const double p_exp = std::exp(score - m_new);
                l = l * corr + p_exp;
                const float *vr = v_cache.data() + static_cast<uint64_t>(p) * kv_dim +
                                  static_cast<uint64_t>(kvh) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    acc[d] = acc[d] * corr + p_exp * static_cast<double>(vr[d]);
                }
                m = m_new;
            }
            const float *gr = gate.data() + (t * q_heads + qh) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const double o = l > 0.0 ? acc[d] / l : 0.0;
                out[(t * q_heads + qh) * head_dim + d] =
                    static_cast<float>(o * sigmoid64(static_cast<double>(gr[d])));
            }
        }
    }
    return Status::success();
}

Status ref_qwen4_dense_causal_gqa_attn(luisa::span<const float> q, luisa::span<const float> gate,
                                       luisa::span<const float> k_cache,
                                       luisa::span<const float> v_cache, uint32_t pos0,
                                       uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                                       luisa::span<float> out) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(kv_heads) * head_dim;
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u ||
        q.size() != gate.size() || q.size() % q_dim != 0u || k_cache.size() % kv_dim != 0u ||
        v_cache.size() != k_cache.size() || out.size() != q.size()) {
        return err_invalid_ops("dense causal attn shape mismatch", "shapes");
    }
    const uint64_t T = q.size() / q_dim;
    const uint64_t kv_len = k_cache.size() / kv_dim;
    if (static_cast<uint64_t>(pos0) + T > kv_len) {
        return err_invalid_ops("dense causal attn positions exceed the cache", "kv_len");
    }
    const uint32_t group = q_heads / kv_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
    luisa::vector<double> acc;// [head_dim] online-softmax accumulator (explicitly zeroed)
    luisa::vector_resize(acc, head_dim);
    for (uint64_t t = 0u; t < T; ++t) {
        const uint64_t pos_t = static_cast<uint64_t>(pos0) + t;
        for (uint32_t qh = 0u; qh < q_heads; ++qh) {
            const uint32_t kvh = qh / group;
            const float *qr = q.data() + (t * q_heads + qh) * head_dim;
            double m = -std::numeric_limits<double>::infinity();
            double l = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d) { acc[d] = 0.0; }
            for (uint64_t p = 0u; p <= pos_t; ++p) {
                const float *kr =
                    k_cache.data() + p * kv_dim + static_cast<uint64_t>(kvh) * head_dim;
                double dot = 0.0;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    dot += static_cast<double>(qr[d]) * static_cast<double>(kr[d]);
                }
                const double score = dot * scale;
                const double m_new = std::max(m, score);
                const double corr = std::exp(m - m_new);
                const double p_exp = std::exp(score - m_new);
                l = l * corr + p_exp;
                const float *vr =
                    v_cache.data() + p * kv_dim + static_cast<uint64_t>(kvh) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) {
                    acc[d] = acc[d] * corr + p_exp * static_cast<double>(vr[d]);
                }
                m = m_new;
            }
            const float *gr = gate.data() + (t * q_heads + qh) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const double o = l > 0.0 ? acc[d] / l : 0.0;
                out[(t * q_heads + qh) * head_dim + d] =
                    static_cast<float>(o * sigmoid64(static_cast<double>(gr[d])));
            }
        }
    }
    return Status::success();
}

Status ref_qwen4_moe_router_topk(luisa::span<const float> logits, uint32_t E, uint32_t top_k,
                                 luisa::span<uint32_t> out_indices,
                                 luisa::span<float> out_weights) noexcept {
    if (E == 0u || top_k == 0u || top_k > E || logits.size() % E != 0u ||
        out_indices.size() != (logits.size() / E) * top_k ||
        out_weights.size() != out_indices.size()) {
        return err_invalid_ops("MoE router topk shape mismatch", "shapes");
    }
    const uint64_t T = logits.size() / E;
    luisa::vector<double> probs;// [E] softmax row (fully overwritten)
    luisa::vector<double> work;// [E] selection copy (fully overwritten)
    luisa::vector_resize(probs, E);
    luisa::vector_resize(work, E);
    for (uint64_t t = 0u; t < T; ++t) {
        const float *row = logits.data() + t * E;
        double mx = -std::numeric_limits<double>::infinity();
        for (uint32_t e = 0u; e < E; ++e) {
            mx = std::max(mx, static_cast<double>(row[e]));
        }
        double sum = 0.0;
        for (uint32_t e = 0u; e < E; ++e) {
            probs[e] = std::exp(static_cast<double>(row[e]) - mx);
            sum += probs[e];
        }
        for (uint32_t e = 0u; e < E; ++e) { probs[e] /= sum; }
        // Deterministic top-K: higher probability wins, lower expert id breaks
        // ties (strict > keeps the lower index).
        for (uint32_t e = 0u; e < E; ++e) { work[e] = probs[e]; }
        double wsum = 0.0;
        for (uint32_t j = 0u; j < top_k; ++j) {
            uint32_t best = 0u;
            for (uint32_t e = 1u; e < E; ++e) {
                if (work[e] > work[best]) { best = e; }
            }
            out_indices[t * top_k + j] = best;
            out_weights[t * top_k + j] = static_cast<float>(work[best]);
            wsum += work[best];
            work[best] = -std::numeric_limits<double>::infinity();
        }
        // Renormalize w[j] /= sum(w).
        for (uint32_t j = 0u; j < top_k; ++j) {
            out_weights[t * top_k + j] =
                static_cast<float>(static_cast<double>(out_weights[t * top_k + j]) / wsum);
        }
    }
    return Status::success();
}

Status ref_qwen4_swiglu(luisa::span<const float> gate_up, uint32_t I,
                        luisa::span<float> out) noexcept {
    if (I == 0u || gate_up.size() % (2u * I) != 0u || out.size() != gate_up.size() / 2u) {
        return err_invalid_ops("SwiGLU shape mismatch", "shapes");
    }
    const uint64_t M = gate_up.size() / (2u * I);
    for (uint64_t m = 0u; m < M; ++m) {
        const float *row = gate_up.data() + m * 2u * I;
        for (uint32_t i = 0u; i < I; ++i) {
            out[m * I + i] = static_cast<float>(silu64(static_cast<double>(row[i])) *
                                                static_cast<double>(row[I + i]));
        }
    }
    return Status::success();
}

Status ref_qwen4_moe_reduce_add_shared(luisa::span<const float> slot_outs,
                                       luisa::span<const float> weights,
                                       luisa::span<const float> shared_out,
                                       luisa::span<const float> shared_gate_logit,
                                       luisa::span<float> out) noexcept {
    if (weights.size() == 0u || weights.size() % 1u != 0u || shared_gate_logit.size() == 0u ||
        slot_outs.size() % weights.size() != 0u) {
        return err_invalid_ops("MoE reduce shape mismatch", "shapes");
    }
    // slot_outs [T, K, H], weights [T, K]; derive K from the gate count.
    const uint64_t T = shared_gate_logit.size();
    if (weights.size() % T != 0u) {
        return err_invalid_ops("MoE reduce weights shape mismatch", "weights");
    }
    const uint64_t K = weights.size() / T;
    const uint64_t H = shared_out.size() / T;
    if (K == 0u || H == 0u || shared_out.size() != T * H || slot_outs.size() != T * K * H ||
        out.size() != T * H) {
        return err_invalid_ops("MoE reduce shape mismatch", "shapes");
    }
    for (uint64_t t = 0u; t < T; ++t) {
        const double gate = sigmoid64(static_cast<double>(shared_gate_logit[t]));
        for (uint64_t d = 0u; d < H; ++d) {
            double acc = gate * static_cast<double>(shared_out[t * H + d]);
            for (uint64_t kk = 0u; kk < K; ++kk) {
                acc += static_cast<double>(weights[t * K + kk]) *
                       static_cast<double>(slot_outs[(t * K + kk) * H + d]);
            }
            out[t * H + d] = static_cast<float>(acc);
        }
    }
    return Status::success();
}

// ===========================================================================
// B. Portable Luisa DSL kernels.
// ===========================================================================

// ---------------------------------------------------------------------------
// Launch planning (total-thread 2D dispatch, 65,535-group envelope).
// ---------------------------------------------------------------------------
namespace {

[[nodiscard]] Result<Qwen4Launch> qwen4_plan_groups(uint64_t groups, uint32_t block,
                                                    uint64_t work_items) noexcept {
    Qwen4Launch plan{};
    plan.work_items = work_items;
    if (groups == 0u) { return Result<Qwen4Launch>::success(plan); }
    constexpr uint64_t kMaxGroups = 65535u;
    const uint64_t gx = std::min(groups, kMaxGroups);
    const uint64_t gy = (groups + gx - 1u) / gx;
    if (gy > kMaxGroups) {
        return Result<Qwen4Launch>::failure(Status::error(
            StatusCode::invalid_argument,
            "qwen4 dispatch exceeds the 65535-groups-per-dimension envelope", "work_items"));
    }
    plan.threads_x = static_cast<uint32_t>(gx * block);
    plan.threads_y = static_cast<uint32_t>(gy);
    plan.groups = static_cast<uint32_t>(groups);
    return Result<Qwen4Launch>::success(plan);
}

}// namespace

Result<Qwen4Launch> qwen4_plan_thread_launch(uint64_t work_items, uint32_t block) noexcept {
    if (block == 0u) {
        return Result<Qwen4Launch>::failure(
            err_invalid_ops("qwen4 launch block must be nonzero", "block"));
    }
    if (work_items == 0u) { return Result<Qwen4Launch>::success(Qwen4Launch{}); }
    return qwen4_plan_groups((work_items + block - 1u) / block, block, work_items);
}

Result<Qwen4Launch> qwen4_plan_warp_launch(uint64_t warp_count) noexcept {
    constexpr uint64_t kWarpsPerBlock = 4u;
    if (warp_count == 0u) { return Result<Qwen4Launch>::success(Qwen4Launch{}); }
    return qwen4_plan_groups((warp_count + kWarpsPerBlock - 1u) / kWarpsPerBlock, 128u,
                             warp_count);
}

namespace {

using namespace luisa::compute;

// Linear thread id of the total-thread 2D dispatch.
[[nodiscard]] auto qwen4_linear_id() noexcept {
    return dispatch_y() * dispatch_size().x + dispatch_x();
}

// ---------------------------------------------------------------------------
// Weight decode helpers (bit-identical to qwen/dsl_ops.cpp).
// ---------------------------------------------------------------------------
[[nodiscard]] auto qwen4_bf16_to_f32(Var<uint32_t> bits) noexcept {
    return as<float>(bits << 16u);
}

// Exact branchless E4M3FN -> fp32 (finite codes incl. subnormals; S.1111.111
// -> NaN), the magic-constant realization proven in qwen/dsl_ops.cpp.
[[nodiscard]] auto qwen4_fp8_e4m3_to_f32(Var<uint32_t> code) noexcept {
    constexpr auto kMagic = 0x3C800000u;// 2^-6
    const auto sign = code >> 7u;
    const auto sign_bits = sign << 31u;
    const auto exp = (code >> 3u) & 0xFu;
    const auto mant = code & 0x7u;
    const auto mag = as<float>(kMagic | (mant << 20u)) - as<float>(kMagic);
    const auto sub = ite(sign != 0u, -mag, mag);
    const auto normal = as<float>(sign_bits | ((exp + 120u) << 23u) | (mant << 20u));
    const auto finite = ite(exp == 0u, sub, normal);
    return ite(exp == 0xFu & mant == 0x7u, as<float>(sign_bits | 0x7FC00000u), finite);
}

// SIGNED int8 code -> fp32 (Q8_0): exact two's-complement sign extension.
[[nodiscard]] auto qwen4_q8_0_to_f32(Var<uint32_t> code) noexcept {
    return cast<float>(cast<int>((code & 0xFFu) ^ 0x80u) - 128);
}

// SIGNED int4 nibble -> fp32 (W4A16): exact ((code ^ 8) - 8) sign extension.
[[nodiscard]] auto qwen4_w4_to_f32(Var<uint32_t> code) noexcept {
    return cast<float>(cast<int>((code & 0xFu) ^ 0x8u) - 8);
}

// Packed codes per uint32 word of a format (2 bf16, 4 fp8/q8_0, 8 w4).
[[nodiscard]] constexpr uint32_t qwen4_pack_of(Qwen4WeightFormat format) noexcept {
    return format == Qwen4WeightFormat::bf16 ? 2u
           : format == Qwen4WeightFormat::w4_a16 ? 8u
                                                 : 4u;
}

// Decode the consecutive weights of one packed word into out[0..pack) (FP32,
// scale applied for the scaled formats). `format` is a HOST value: the branches
// fold when the kernel AST is built (the same construction qwen_read_weight
// uses). out must have room for qwen4_pack_of(format) values.
inline void qwen4_decode_word(Qwen4WeightFormat format, Var<uint32_t> word, Var<float> scale,
                              Var<float> *out) noexcept {
    if (format == Qwen4WeightFormat::bf16) {
        out[0] = qwen4_bf16_to_f32(word & 0xFFFFu);
        out[1] = qwen4_bf16_to_f32((word >> 16u) & 0xFFFFu);
    } else if (format == Qwen4WeightFormat::w4_a16) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            out[j] = qwen4_w4_to_f32((word >> (j * 4u)) & 0xFu) * scale;
        }
    } else if (format == Qwen4WeightFormat::q8_0) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            out[j] = qwen4_q8_0_to_f32((word >> (j * 8u)) & 0xFFu) * scale;
        }
    } else {
        for (uint32_t j = 0u; j < 4u; ++j) {
            out[j] = qwen4_fp8_e4m3_to_f32((word >> (j * 8u)) & 0xFFu) * scale;
        }
    }
}

[[nodiscard]] auto qwen4_silu(Var<float> x) noexcept { return x / (1.0f + exp(-x)); }
[[nodiscard]] auto qwen4_sigmoid(Var<float> x) noexcept { return 1.0f / (1.0f + exp(-x)); }

// NeoX rotate-half partial RoPE angle: pos * theta^(-2*pair/rope_dims).
[[nodiscard]] auto qwen4_rope_angle(Var<float> pos, Var<uint> pair, Var<uint> rope_dims,
                                    Var<float> theta) noexcept {
    return pos * exp2(log2(theta) * (-cast<float>(2u * pair) / cast<float>(rope_dims)));
}

// ---------------------------------------------------------------------------
// KV cache codecs (runtime dtype; mirror of qwen/kv_cache_layout.h).
// kv_dtype: 0 = f32 position_major, 1 = bf16 blocked64, 2 = fp8_e4m3 blocked64.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kQwen4KvPositionBlock = 64u;

// Blocked64 code index of (head, position, channel) inside one K/V region.
[[nodiscard]] inline auto qwen4_kv_blocked_code(Var<uint> head, Var<uint> pos, Var<uint> channel,
                                                Var<uint> head_dim, Var<uint> capacity) noexcept {
    const auto blocks = (capacity + (kQwen4KvPositionBlock - 1u)) / kQwen4KvPositionBlock;
    return Var<uint>{(head * blocks + pos / kQwen4KvPositionBlock) *
                         (kQwen4KvPositionBlock * head_dim) +
                     (pos % kQwen4KvPositionBlock) * head_dim + channel};
}

// Index + decode + scale of one cached K/V value (the only way the attention
// kernels read the cache). Runtime kv_dtype; the branches are block-uniform.
[[nodiscard]] inline auto qwen4_kv_load(const BufferVar<float> &cache,
                                        const BufferVar<float> &scale, Var<uint> pos,
                                        Var<uint> head, Var<uint> channel, Var<uint> kv_heads,
                                        Var<uint> head_dim, Var<uint> capacity,
                                        Var<uint> kv_dtype) noexcept {
    Var<float> v = def(0.0f);
    $if (kv_dtype == 0u) {
        v = cache.read(pos * (kv_heads * head_dim) + head * head_dim + channel);
    } $elif (kv_dtype == 1u) {
        const auto code = qwen4_kv_blocked_code(head, pos, channel, head_dim, capacity);
        const auto word = as<uint>(cache.read(code / 2u));
        v = qwen4_bf16_to_f32((word >> ((code % 2u) * 16u)) & 0xFFFFu);
    } $else {
        const auto code = qwen4_kv_blocked_code(head, pos, channel, head_dim, capacity);
        const auto word = as<uint>(cache.read(code / 4u));
        const auto blocks = (capacity + (kQwen4KvPositionBlock - 1u)) / kQwen4KvPositionBlock;
        const auto sc = scale.read(head * blocks + pos / kQwen4KvPositionBlock);
        v = qwen4_fp8_e4m3_to_f32((word >> ((code % 4u) * 8u)) & 0xFFu) * sc;
    };
    return v;
}

// RNE FP32 -> BF16 code, bit-identical to qwen::f32_to_bf16.
[[nodiscard]] inline auto qwen4_bf16_from_f32(Var<float> v) noexcept {
    const auto bits = as<uint>(v);
    const auto is_nan = ((bits & 0x7F800000u) == 0x7F800000u) & ((bits & 0x7FFFFFu) != 0u);
    const auto rounded = (bits + (0x7FFFu + ((bits >> 16u) & 1u))) >> 16u;
    return Var<uint>{ite(is_nan, (bits >> 16u) | 0x0040u, rounded)};
}

// Round a NON-NEGATIVE float below 2^24 to the nearest integer-valued float
// with ties to even (the device half of the E4M3 RNE rule).
[[nodiscard]] inline auto qwen4_rne_nonneg(Var<float> x) noexcept {
    const auto fl = floor(x);
    const auto frac = x - fl;
    const auto fl_i = cast<uint>(fl);
    const auto up = (frac > 0.5f) | ((frac == 0.5f) & ((fl_i & 1u) != 0u));
    return Var<uint>{ite(up, fl_i + 1u, fl_i)};
}

// FP32 -> E4M3FN code, bit-identical to qwen::f32_to_fp8_e4m3 (double-rounding
// RNE through the 2^-9 subnormal grid, saturation, NaN -> 0x7f).
[[nodiscard]] inline auto qwen4_fp8_e4m3_from_f32(Var<float> v) noexcept {
    const auto bits = as<uint>(v);
    const auto sign = (bits >> 24u) & 0x80u;
    const auto abs_bits = bits & 0x7FFFFFFFu;
    const auto mag = as<float>(abs_bits);
    const auto is_nan = abs_bits > 0x7F800000u;
    const auto scaled_raw = mag * 512.0f;
    const auto scaled = ite(scaled_raw > 262144.0f, 262144.0f, scaled_raw);
    const auto units = qwen4_rne_nonneg(scaled);
    Var<uint> code = def(0u);
    $if (units >= 229376u) {
        code = 0x7eu;
    } $else {
        $if (units < 8u) {
            code = units;
        } $else {
            const auto units_f = cast<float>(units);
            const auto p = cast<int>((as<uint>(units_f) >> 23u) & 0xFFu) - 127;
            const auto shift = cast<uint>(3 - p);
            const auto mul = as<float>((shift + 127u) << 23u);
            Var<uint> q = qwen4_rne_nonneg(units_f * mul);
            Var<int> biased = p - 2;
            $if (q == 16u) {
                q = 8u;
                biased = biased + 1;
            };
            code = ite(biased > 15, 0x7eu,
                       ite(biased <= 0, q, (cast<uint>(biased) << 3u) | (q - 8u)));
        };
    };
    return Var<uint>{ite(is_nan, 0x7fu, sign | code)};
}

[[nodiscard]] inline auto qwen4_fp8_code_scaled(Var<float> v, Var<float> scale) noexcept {
    const auto usable = scale > 0.0f;
    const auto safe_scale = ite(usable, scale, 1.0f);
    return Var<uint>{qwen4_fp8_e4m3_from_f32(ite(usable, v / safe_scale, 0.0f))};
}

[[nodiscard]] inline auto qwen4_kv_block_scale_from_max(Var<float> max_abs) noexcept {
    // ONE rounded reciprocal multiply (1/448), never a division.
    return Var<float>{ite(max_abs > 0.0f, max_abs * (1.0f / 448.0f), 0.0f)};
}

[[nodiscard]] inline auto qwen4_kv_counts_for_max(Var<float> v) noexcept {
    const auto m = ite(v < 0.0f, -v, v);
    return Var<bool>{m > -3.402823466e38f & m < 3.402823466e38f};
}

}// namespace

// ---------------------------------------------------------------------------
// 1. embed_replicate4
// ---------------------------------------------------------------------------
Qwen4EmbedReplicate4Kernel make_qwen4_embed_replicate4_kernel(Qwen4WeightFormat format) noexcept {
    return Qwen4EmbedReplicate4Kernel{
        [format](BufferVar<uint32_t> ids, BufferVar<uint32_t> table, BufferVar<float> scales,
                 BufferVar<float> X_out, UInt tokens, UInt H, UInt C, UInt vocab, UInt group,
                 UInt padded_cols) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_embed_replicate4");
            const auto linear = qwen4_linear_id();
            const auto t = linear / padded_cols;
            const auto d = linear % padded_cols;
            $if (t < tokens & d < H) {
                const auto id = ids.read(t);
                $if (id < vocab) {
                    const auto index = id * H + d;
                    Var<float> v = def(0.0f);
                    if (format == Qwen4WeightFormat::bf16) {
                        const auto word = table.read(index >> 1u);
                        v = qwen4_bf16_to_f32((word >> ((index & 1u) * 16u)) & 0xFFFFu);
                    } else if (format == Qwen4WeightFormat::w4_a16) {
                        const auto word = table.read(index >> 3u);
                        const auto code = (word >> ((index & 7u) * 4u)) & 0xFu;
                        const auto gpr = (H + group - 1u) / group;
                        v = qwen4_w4_to_f32(code) * scales.read(id * gpr + d / group);
                    } else {
                        const auto word = table.read(index >> 2u);
                        const auto code = (word >> ((index & 3u) * 8u)) & 0xFFu;
                        const auto gpr = (H + group - 1u) / group;
                        if (format == Qwen4WeightFormat::q8_0) {
                            v = qwen4_q8_0_to_f32(code) * scales.read(id * gpr + d / group);
                        } else {
                            v = qwen4_fp8_e4m3_to_f32(code) * scales.read(id * gpr + d / group);
                        }
                    }
                    $for (c, 0u, C, 1u) { X_out.write((t * C + c) * H + d, v); };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 2. packed_gemv (M in [1, 8])
// ---------------------------------------------------------------------------
Qwen4PackedGemvKernel make_qwen4_packed_gemv_kernel(Qwen4WeightFormat format) noexcept {
    return Qwen4PackedGemvKernel{
        [format](BufferVar<float> x, BufferVar<uint32_t> w, BufferVar<float> scales,
                 BufferVar<float> residual, BufferVar<float> y, UInt M, UInt N, UInt K,
                 UInt group, UInt has_residual) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_packed_gemv");
            const uint32_t pack = qwen4_pack_of(format);
            const auto warp = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            $if (warp < N & M > 0u & M <= 8u & K > 0u) {
                const auto words = K / pack;
                const auto gpr = (K + group - 1u) / group;
                const auto group_words = group / pack;
                const auto w_base = warp * words;
                Var<uint> scale_base = def(0u);
                if (format != Qwen4WeightFormat::bf16) { scale_base = warp * gpr; }
                // Inverted loop order: the weight column of this warp is loaded
                // and decoded EXACTLY ONCE and reused for all M rows (the
                // previous shape re-read and re-decoded the entire column once
                // per row, i.e. M x the weight traffic). M <= 8 is guarded
                // above, and every `m < M` test is uniform across the warp (m is
                // a host constant, M a uniform kernel argument), so every
                // warp_active_sum below stays 100% convergent. The per-(m, n)
                // FP32 accumulation order is IDENTICAL to the previous shape:
                // the same 32-lane strided wi walk feeding the same fold.
                Var<float> acc[8] = {def(0.0f), def(0.0f), def(0.0f), def(0.0f),
                                     def(0.0f), def(0.0f), def(0.0f), def(0.0f)};
                $for (wi, lane, words, 32u) {
                    const auto word = w.read(w_base + wi);
                    const auto ki = wi * pack;
                    Var<float> scale = def(1.0f);
                    if (format != Qwen4WeightFormat::bf16) {
                        scale = scales.read(scale_base + wi / group_words);
                    }
                    Var<float> wv[8];
                    qwen4_decode_word(format, word, scale, wv);
                    for (uint32_t m = 0u; m < 8u; ++m) {
                        $if (m < M) {
                            const auto x_base = m * K + ki;
                            for (uint32_t j = 0u; j < pack; ++j) {
                                acc[m] += x.read(x_base + j) * wv[j];
                            }
                        };
                    }
                };
                for (uint32_t m = 0u; m < 8u; ++m) {
                    $if (m < M) {
                        Var<float> sum = warp_active_sum(acc[m]);
                        $if (lane == 0u) {
                            $if (has_residual != 0u) { sum += residual.read(m * N + warp); };
                            y.write(m * N + warp, sum);
                        };
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 3. packed_gemm (one warp per (m_tile, n) of up to BM = 8 rows)
// ---------------------------------------------------------------------------
Qwen4PackedGemmKernel make_qwen4_packed_gemm_kernel(Qwen4WeightFormat format) noexcept {
    return Qwen4PackedGemmKernel{
        [format](BufferVar<float> x, BufferVar<uint32_t> w, BufferVar<float> scales,
                 BufferVar<float> residual, BufferVar<float> y, UInt M, UInt N, UInt K,
                 UInt group, UInt has_residual, UInt padded_cols) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_packed_gemm");
            const uint32_t pack = qwen4_pack_of(format);
            const auto warp = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            // Coalesced warp-per-column kernel: warp -> (m_tile, n) with
            // padded_cols == N (see Qwen4DslOps::packed_gemm). Each warp walks
            // its weight column once (32-lane strided, coalesced) and reuses
            // every decoded word for the up to BM = 8 rows of its m-tile, i.e.
            // 8x fewer weight loads than the previous one-thread-per-(m, n)
            // kernel whose consecutive threads read strided weight words.
            const auto m_tile = warp / padded_cols;
            const auto n = warp % padded_cols;
            const auto m0 = m_tile * 8u;
            $if (m0 < M & n < N & K > 0u) {
                const auto words = K / pack;
                const auto gpr = (K + group - 1u) / group;
                const auto group_words = group / pack;
                const auto w_base = n * words;
                Var<uint> scale_base = def(0u);
                if (format != Qwen4WeightFormat::bf16) { scale_base = n * gpr; }
                Var<float> acc[8] = {def(0.0f), def(0.0f), def(0.0f), def(0.0f),
                                     def(0.0f), def(0.0f), def(0.0f), def(0.0f)};
                $for (wi, lane, words, 32u) {
                    const auto word = w.read(w_base + wi);
                    const auto ki = wi * pack;
                    Var<float> scale = def(1.0f);
                    if (format != Qwen4WeightFormat::bf16) {
                        scale = scales.read(scale_base + wi / group_words);
                    }
                    Var<float> wv[8];
                    qwen4_decode_word(format, word, scale, wv);
                    // `m0 + dm < M` is uniform across the 32 lanes (m0 and M are
                    // warp-uniform), so every warp_active_sum below is 100%
                    // convergent.
                    for (uint32_t dm = 0u; dm < 8u; ++dm) {
                        $if (m0 + dm < M) {
                            const auto x_base = (m0 + dm) * K + ki;
                            for (uint32_t j = 0u; j < pack; ++j) {
                                acc[dm] += x.read(x_base + j) * wv[j];
                            }
                        };
                    }
                };
                for (uint32_t dm = 0u; dm < 8u; ++dm) {
                    $if (m0 + dm < M) {
                        Var<float> sum = warp_active_sum(acc[dm]);
                        $if (lane == 0u) {
                            const auto out_index = (m0 + dm) * N + n;
                            $if (has_residual != 0u) { sum += residual.read(out_index); };
                            y.write(out_index, sum);
                        };
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 4. hc_branch_rmsnorm
// ---------------------------------------------------------------------------
Qwen4HcBranchRmsNormKernel make_qwen4_hc_branch_rmsnorm_kernel() noexcept {
    return Qwen4HcBranchRmsNormKernel{
        [](BufferVar<float> X, BufferVar<float> w, BufferVar<float> norm_out, UInt tokens,
           UInt streams, UInt hidden, Float eps, UInt one_plus_w) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_hc_branch_rmsnorm");
            const auto warp = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            $if (warp < tokens * streams & hidden > 0u) {
                const auto t = warp / streams;
                const auto c = warp % streams;
                const auto base = t * (streams * hidden) + c * hidden;
                Var<float> ss = def(0.0f);
                $for (i, lane, hidden, 32u) {
                    const auto v = X.read(base + i);
                    ss += v * v;
                };
                ss = warp_active_sum(ss);
                const auto inv = rsqrt(ss / cast<float>(hidden) + eps);
                $for (i, lane, hidden, 32u) {
                    Var<float> we = w.read(c * hidden + i);
                    $if (one_plus_w != 0u) { we += 1.0f; };
                    norm_out.write(base + i, X.read(base + i) * inv * we);
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 5a. hc_silu_scale
// ---------------------------------------------------------------------------
Qwen4HcSiluScaleKernel make_qwen4_hc_silu_scale_kernel() noexcept {
    return Qwen4HcSiluScaleKernel{
        [](BufferVar<float> down_out, BufferVar<float> r_out, UInt tokens, UInt bottleneck,
           Float inv_c) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_hc_silu_scale");
            const auto i = qwen4_linear_id();
            $if (i < tokens * bottleneck) {
                r_out.write(i, qwen4_silu(down_out.read(i) * inv_c));
            };
        }};
}

// ---------------------------------------------------------------------------
// 5b. hc_gate_mix_avg
// ---------------------------------------------------------------------------
Qwen4HcGateMixAvgKernel make_qwen4_hc_gate_mix_avg_kernel() noexcept {
    return Qwen4HcGateMixAvgKernel{
        [](BufferVar<float> norm_X, BufferVar<float> up_out, BufferVar<float> block_in,
           UInt tokens, UInt streams, UInt hidden) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_hc_gate_mix_avg");
            const auto i = qwen4_linear_id();
            $if (i < tokens * hidden) {
                const auto t = i / hidden;
                const auto d = i % hidden;
                const auto inv_c = 1.0f / cast<float>(streams);
                Var<float> acc = def(0.0f);
                $for (c, 0u, streams, 1u) {
                    const auto idx = t * (streams * hidden) + c * hidden + d;
                    acc += qwen4_sigmoid(up_out.read(idx)) * norm_X.read(idx);
                };
                block_in.write(t * hidden + d, acc * inv_c);
            };
        }};
}

// ---------------------------------------------------------------------------
// 5c. hc_scale_sigmoid2
// ---------------------------------------------------------------------------
Qwen4HcScaleSigmoid2Kernel make_qwen4_hc_scale_sigmoid2_kernel() noexcept {
    return Qwen4HcScaleSigmoid2Kernel{
        [](BufferVar<float> inject_out, BufferVar<float> inj_out, UInt tokens, UInt streams,
           Float inv_c) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_hc_scale_sigmoid2");
            const auto i = qwen4_linear_id();
            $if (i < tokens * streams) {
                inj_out.write(i, 2.0f * qwen4_sigmoid(inject_out.read(i) * inv_c));
            };
        }};
}

// ---------------------------------------------------------------------------
// 5d. hc_post_inject
// ---------------------------------------------------------------------------
Qwen4HcPostInjectKernel make_qwen4_hc_post_inject_kernel() noexcept {
    return Qwen4HcPostInjectKernel{
        [](BufferVar<float> X_inout, BufferVar<float> y, BufferVar<float> inj, UInt tokens,
           UInt streams, UInt hidden) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_hc_post_inject");
            const auto i = qwen4_linear_id();
            $if (i < tokens * hidden) {
                const auto t = i / hidden;
                const auto d = i % hidden;
                $for (c, 0u, streams, 1u) {
                    const auto idx = t * (streams * hidden) + c * hidden + d;
                    X_inout.write(idx, X_inout.read(idx) + inj.read(t * streams + c) * y.read(i));
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 7. gdn_conv4_silu_l2norm
// ---------------------------------------------------------------------------
Qwen4GdnConvSiluL2NormKernel make_qwen4_gdn_conv4_silu_l2norm_kernel() noexcept {
    return Qwen4GdnConvSiluL2NormKernel{
        [](BufferVar<float> qkv_in, BufferVar<float> conv_w, BufferVar<float> history_in,
           BufferVar<float> q_out, BufferVar<float> k_out, BufferVar<float> v_out, UInt tokens,
           UInt qk_heads, UInt v_heads, UInt head_dim, UInt kernel, Float eps) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_gdn_conv4_silu_l2norm");
            const auto item = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            const auto q_dim = qk_heads * head_dim;
            const auto qkv = 2u * q_dim + v_heads * head_dim;
            const auto hist = kernel - 1u;
            $if (item < tokens * (qk_heads + v_heads) & head_dim > 0u & (head_dim % 32u) == 0u &
                head_dim <= 128u & tokens > 0u) {
                $if (item < tokens * qk_heads) {
                    // Q/K item: conv + SiLU + per-head L2 norm + Q scale.
                    const auto t = item / qk_heads;
                    const auto h = item % qk_heads;
                    const auto q_base = h * head_dim;
                    const auto k_base = q_dim + h * head_dim;
                    Local<float> qv{4u};
                    Local<float> kv{4u};
                    Var<float> ssq = def(0.0f);
                    Var<float> ssk = def(0.0f);
                    $for (i, lane, head_dim, 32u) {
                        const auto ch_q = q_base + i;
                        const auto ch_k = k_base + i;
                        Var<float> accq = def(0.0f);
                        Var<float> acck = def(0.0f);
                        $for (k, 0u, kernel, 1u) {
                            const Int tau = cast<int>(t) - cast<int>(kernel - 1u - k);
                            Var<float> sq = def(0.0f);
                            Var<float> sk = def(0.0f);
                            $if (tau >= 0) {
                                sq = qkv_in.read(cast<uint>(tau) * qkv + ch_q);
                                sk = qkv_in.read(cast<uint>(tau) * qkv + ch_k);
                            } $else {
                                const auto hidx = cast<uint>(cast<int>(hist) + tau);
                                sq = history_in.read(hidx * qkv + ch_q);
                                sk = history_in.read(hidx * qkv + ch_k);
                            };
                            accq += conv_w.read(ch_q * kernel + k) * sq;
                            acck += conv_w.read(ch_k * kernel + k) * sk;
                        };
                        const auto j = i / 32u;
                        qv[j] = qwen4_silu(accq);
                        kv[j] = qwen4_silu(acck);
                        ssq += qv[j] * qv[j];
                        ssk += kv[j] * kv[j];
                    };
                    ssq = warp_active_sum(ssq);
                    ssk = warp_active_sum(ssk);
                    const auto invq = rsqrt(ssq + eps);
                    const auto invk = rsqrt(ssk + eps);
                    const auto q_scale = rsqrt(cast<float>(head_dim));
                    $for (i, lane, head_dim, 32u) {
                        const auto j = i / 32u;
                        const auto dst = (t * qk_heads + h) * head_dim + i;
                        q_out.write(dst, qv[j] * invq * q_scale);
                        k_out.write(dst, kv[j] * invk);
                    };
                } $else {
                    // V item: conv + SiLU only.
                    const auto vi = item - tokens * qk_heads;
                    const auto t = vi / v_heads;
                    const auto h = vi % v_heads;
                    const auto v_base = 2u * q_dim + h * head_dim;
                    $for (i, lane, head_dim, 32u) {
                        const auto ch = v_base + i;
                        Var<float> acc = def(0.0f);
                        $for (k, 0u, kernel, 1u) {
                            const Int tau = cast<int>(t) - cast<int>(kernel - 1u - k);
                            Var<float> s = def(0.0f);
                            $if (tau >= 0) {
                                s = qkv_in.read(cast<uint>(tau) * qkv + ch);
                            } $else {
                                const auto hidx = cast<uint>(cast<int>(hist) + tau);
                                s = history_in.read(hidx * qkv + ch);
                            };
                            acc += conv_w.read(ch * kernel + k) * s;
                        };
                        v_out.write((t * v_heads + h) * head_dim + i, qwen4_silu(acc));
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 7b. gdn_conv_ring_update (one warp; sequential j makes the in-place update
//     race-free: iteration j reads stream slot T-hist+j >= j, and slots < j
//     are the only ones already overwritten)
// ---------------------------------------------------------------------------
Qwen4GdnConvRingUpdateKernel make_qwen4_gdn_conv_ring_update_kernel() noexcept {
    return Qwen4GdnConvRingUpdateKernel{
        [](BufferVar<float> qkv_in, BufferVar<float> history_in, BufferVar<float> history_out,
           UInt tokens, UInt qkv_dim, UInt kernel) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_gdn_conv_ring_update");
            const auto lane = warp_lane_id();
            const auto hist = kernel - 1u;
            $for (j, 0u, hist, 1u) {
                const Int tau = cast<int>(tokens) - cast<int>(hist) + cast<int>(j);
                $for (ch, lane, qkv_dim, 32u) {
                    Var<float> v = def(0.0f);
                    $if (tau >= 0) {
                        v = qkv_in.read(cast<uint>(tau) * qkv_dim + ch);
                    } $else {
                        v = history_in.read(cast<uint>(cast<int>(hist) + tau) * qkv_dim + ch);
                    };
                    history_out.write(j * qkv_dim + ch, v);
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 8. gdn_gates
// ---------------------------------------------------------------------------
Qwen4GdnGatesKernel make_qwen4_gdn_gates_kernel() noexcept {
    return Qwen4GdnGatesKernel{
        [](BufferVar<float> a, BufferVar<float> b, BufferVar<float> a_log,
           BufferVar<float> dt_bias, BufferVar<float> beta_out, BufferVar<float> g_out,
           UInt tokens, UInt v_heads) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_gdn_gates");
            const auto i = qwen4_linear_id();
            $if (i < tokens * v_heads) {
                const auto h = i % v_heads;
                beta_out.write(i, qwen4_sigmoid(b.read(i)));
                const auto x = a.read(i) + dt_bias.read(h);
                const auto sp = ite(x > 20.0f, x, log(1.0f + exp(x)));
                g_out.write(i, -exp(a_log.read(h)) * sp);
            };
        }};
}

// ---------------------------------------------------------------------------
// 9. gdn_recurrent (one 128-thread block per V head)
// ---------------------------------------------------------------------------
Qwen4GdnRecurrentKernel make_qwen4_gdn_recurrent_kernel() noexcept {
    return Qwen4GdnRecurrentKernel{
        [](BufferVar<float> q, BufferVar<float> k, BufferVar<float> v, BufferVar<float> beta,
           BufferVar<float> g, BufferVar<float> state, BufferVar<float> out, UInt tokens,
           UInt qk_heads, UInt v_heads, UInt head_dim) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_gdn_recurrent");
            Shared<float> sk{128u};
            Shared<float> sq{128u};
            const auto h = qwen4_linear_id() / 128u;
            $if (h < v_heads & head_dim > 0u & head_dim <= 128u & (head_dim % 32u) == 0u &
                tokens > 0u & qk_heads > 0u) {
                // Qwen4 mapping: each Q/K head serves (v_heads/qk_heads)
                // CONSECUTIVE V heads.
                const auto qkh = h / (v_heads / qk_heads);
                const auto lane = warp_lane_id();
                const auto wid = thread_x() / 32u;
                const auto cols_per_warp = head_dim / 4u;
                const auto v_col = wid * cols_per_warp + lane;
                const auto owns_col = lane < cols_per_warp;
                const auto s_base = h * head_dim * head_dim;
                Local<float> col{128u};
                $for (ki, 0u, head_dim, 1u) { col[ki] = 0.0f; };
                $if (owns_col) {
                    $for (ki, 0u, head_dim, 1u) {
                        col[ki] = state.read(s_base + ki * head_dim + v_col);
                    };
                };
                $for (t, 0u, tokens, 1u) {
                    const auto th = t * v_heads + h;
                    const auto alpha = exp(g.read(th));
                    const auto bt = beta.read(th);
                    const auto qk_row = (t * qk_heads + qkh) * head_dim;
                    $for (i, thread_x(), head_dim, 128u) {
                        sk[i] = k.read(qk_row + i);
                        sq[i] = q.read(qk_row + i);
                    };
                    sync_block();
                    // Decay + pred = S_bar^T k (per-lane serial over the key axis).
                    Var<float> dot = def(0.0f);
                    $for (ki, 0u, head_dim, 1u) {
                        col[ki] = col[ki] * alpha;
                        dot += col[ki] * sk[ki];
                    };
                    Var<float> vv = def(0.0f);
                    $if (owns_col) { vv = v.read((t * v_heads + h) * head_dim + v_col); };
                    const auto err = vv - dot;
                    $for (ki, 0u, head_dim, 1u) { col[ki] = col[ki] + bt * sk[ki] * err; };
                    Var<float> o = def(0.0f);
                    $for (ki, 0u, head_dim, 1u) { o += col[ki] * sq[ki]; };
                    $if (owns_col) { out.write((t * v_heads + h) * head_dim + v_col, o); };
                    sync_block();
                };
                $if (owns_col) {
                    $for (ki, 0u, head_dim, 1u) {
                        state.write(s_base + ki * head_dim + v_col, col[ki]);
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 10. gdn_chunk64_wy_ut (one 128-thread block per V head; the exact WY/UT
//     algebra of the step-by-step recurrence)
// ---------------------------------------------------------------------------
Qwen4GdnChunk64Kernel make_qwen4_gdn_chunk64_wy_ut_kernel() noexcept {
    return Qwen4GdnChunk64Kernel{
        [](BufferVar<float> q, BufferVar<float> k, BufferVar<float> v, BufferVar<float> beta,
           BufferVar<float> g, BufferVar<float> state, BufferVar<float> w_scratch,
           BufferVar<float> v_new_scratch, BufferVar<float> out, UInt tokens, UInt qk_heads,
           UInt v_heads, UInt head_dim) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_gdn_chunk64_wy_ut");
            // A: strict-lower KKT, then its unit-lower UT inverse, then the
            // causal decay-scaled QK matrix. 16 KiB + 3*256 B, below the
            // 32 KiB DX12 TGSM budget.
            Shared<float> a{64u * 64u};
            Shared<float> sg{64u};
            Shared<float> sb{64u};
            Shared<float> row{64u};
            const auto h = qwen4_linear_id() / 128u;
            const auto lane = thread_x();
            $if (h < v_heads & head_dim > 0u & head_dim <= 128u & qk_heads > 0u & tokens > 0u) {
                const auto qkh = h / (v_heads / qk_heads);
                const auto s_base = h * head_dim * head_dim;
                const auto owns_col = lane < head_dim;
                Local<float> col{128u};
                $for (ki, 0u, head_dim, 1u) { col[ki] = 0.0f; };
                $if (owns_col) {
                    $for (ki, 0u, head_dim, 1u) {
                        col[ki] = state.read(s_base + ki * head_dim + lane);
                    };
                };
                $for (chunk, 0u, (tokens + 63u) / 64u, 1u) {
                    const auto t0 = chunk * 64u;
                    const auto count = min(64u, tokens - t0);
                    // Chunk-local FP32 cumulative log decay (lane 0).
                    $if (lane == 0u) {
                        Var<float> sum = def(0.0f);
                        $for (i, 0u, count, 1u) {
                            const auto th = (t0 + i) * v_heads + h;
                            sum += g.read(th);
                            sg[i] = sum;
                            sb[i] = beta.read(th);
                        };
                    };
                    sync_block();
                    // A[i,j] = beta_i (k_i . k_j) exp(sg_i - sg_j), i > j.
                    $for (idx, lane, 64u * 64u, 128u) {
                        const auto i = idx / 64u;
                        const auto j = idx % 64u;
                        Var<float> value = def(0.0f);
                        $if (i > j & i < count & j < count) {
                            Var<float> dot = def(0.0f);
                            $for (d, 0u, head_dim, 1u) {
                                dot += k.read(((t0 + i) * qk_heads + qkh) * head_dim + d) *
                                       k.read(((t0 + j) * qk_heads + qkh) * head_dim + d);
                            };
                            value = sb[i] * dot * exp(sg[i] - sg[j]);
                        };
                        a[idx] = value;
                    };
                    sync_block();
                    // UT transform: A <- (I + strict_lower(A))^-1, staged rows.
                    $for (i, 0u, count, 1u) {
                        $for (j, lane, i + 1u, 128u) {
                            Var<float> value = def(ite(i == j, 1.0f, 0.0f));
                            $for (l, j, i, 1u) { value -= a[i * 64u + l] * a[l * 64u + j]; };
                            row[j] = value;
                        };
                        sync_block();
                        $for (j, lane, i + 1u, 128u) { a[i * 64u + j] = row[j]; };
                        sync_block();
                    };
                    // W = A_inv * diag(beta * exp(sg)) * K.
                    $for (idx, lane, count * head_dim, 128u) {
                        const auto i = idx / head_dim;
                        const auto d = idx % head_dim;
                        Var<float> value = def(0.0f);
                        $for (j, 0u, i + 1u, 1u) {
                            value += a[i * 64u + j] * sb[j] * exp(sg[j]) *
                                     k.read(((t0 + j) * qk_heads + qkh) * head_dim + d);
                        };
                        w_scratch.write(((t0 + i) * v_heads + h) * head_dim + d, value);
                    };
                    sync_block();
                    // v_new = A_inv * diag(beta) * V - W * H_c.
                    $for (i, 0u, count, 1u) {
                        $if (owns_col) {
                            Var<float> u = def(0.0f);
                            $for (j, 0u, i + 1u, 1u) {
                                u += a[i * 64u + j] * sb[j] *
                                     v.read(((t0 + j) * v_heads + h) * head_dim + lane);
                            };
                            Var<float> correction = def(0.0f);
                            $for (d, 0u, head_dim, 1u) {
                                correction +=
                                    w_scratch.read(((t0 + i) * v_heads + h) * head_dim + d) * col[d];
                            };
                            v_new_scratch.write(((t0 + i) * v_heads + h) * head_dim + lane,
                                                u - correction);
                        };
                    };
                    sync_block();
                    // A <- causal output coefficients (q_i . k_j) exp(sg_i - sg_j), i >= j.
                    $for (idx, lane, 64u * 64u, 128u) {
                        const auto i = idx / 64u;
                        const auto j = idx % 64u;
                        Var<float> value = def(0.0f);
                        $if (i >= j & i < count & j < count) {
                            Var<float> dot = def(0.0f);
                            $for (d, 0u, head_dim, 1u) {
                                dot += q.read(((t0 + i) * qk_heads + qkh) * head_dim + d) *
                                       k.read(((t0 + j) * qk_heads + qkh) * head_dim + d);
                            };
                            value = dot * exp(sg[i] - sg[j]);
                        };
                        a[idx] = value;
                    };
                    sync_block();
                    // o_i = exp(sg_i) q_i H_c + sum_{j<=i} A_out[i,j] v_new[j].
                    $for (i, 0u, count, 1u) {
                        $if (owns_col) {
                            Var<float> cross = def(0.0f);
                            $for (d, 0u, head_dim, 1u) {
                                cross += q.read(((t0 + i) * qk_heads + qkh) * head_dim + d) * col[d];
                            };
                            cross *= exp(sg[i]);
                            Var<float> intra = def(0.0f);
                            $for (j, 0u, i + 1u, 1u) {
                                intra += a[i * 64u + j] *
                                         v_new_scratch.read(((t0 + j) * v_heads + h) * head_dim +
                                                            lane);
                            };
                            out.write(((t0 + i) * v_heads + h) * head_dim + lane, cross + intra);
                        };
                    };
                    sync_block();
                    // H = exp(g_last) H + sum_i k_i (x) v_new[i] exp(g_last - sg_i).
                    const auto g_last = sg[count - 1u];
                    $if (owns_col) {
                        $for (d, 0u, head_dim, 1u) {
                            Var<float> value = def(col[d] * exp(g_last));
                            $for (i, 0u, count, 1u) {
                                value += k.read(((t0 + i) * qk_heads + qkh) * head_dim + d) *
                                         v_new_scratch.read(((t0 + i) * v_heads + h) * head_dim +
                                                            lane) *
                                         exp(g_last - sg[i]);
                            };
                            col[d] = value;
                        };
                    };
                    sync_block();
                };
                $if (owns_col) {
                    $for (d, 0u, head_dim, 1u) {
                        state.write(s_base + d * head_dim + lane, col[d]);
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 11. gdn_sigmoid_gated_rmsnorm (DIRECT scale, sigmoid(z) gate)
// ---------------------------------------------------------------------------
Qwen4GdnSigmoidGatedRmsNormKernel make_qwen4_gdn_sigmoid_gated_rmsnorm_kernel() noexcept {
    return Qwen4GdnSigmoidGatedRmsNormKernel{
        [](BufferVar<float> x, BufferVar<float> z, BufferVar<float> w, BufferVar<float> out,
           UInt tokens, UInt v_heads, UInt head_dim, Float eps) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_gdn_sigmoid_gated_rmsnorm");
            const auto warp = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            $if (warp < tokens * v_heads & head_dim > 0u) {
                const auto t = warp / v_heads;
                const auto h = warp % v_heads;
                const auto base = (t * v_heads + h) * head_dim;
                Var<float> ss = def(0.0f);
                $for (i, lane, head_dim, 32u) {
                    const auto v = x.read(base + i);
                    ss += v * v;
                };
                ss = warp_active_sum(ss);
                const auto inv = rsqrt(ss / cast<float>(head_dim) + eps);
                $for (i, lane, head_dim, 32u) {
                    const auto n = x.read(base + i) * inv * w.read(i);
                    out.write(base + i, n * qwen4_sigmoid(z.read(base + i)));
                };
            };
        }};
}

namespace {

// Warp-cooperative (1+w)-convention RMSNorm + partial NeoX RoPE of one row.
// Reads src[src_base .. src_base+dim), writes dst[dst_base .. dst_base+dim).
// All lanes of the warp must enter (the sum-of-squares is a warp collective).
inline void qwen4_qsa_norm_rope_row(const BufferVar<float> &src, Var<uint> src_base,
                                    const BufferVar<float> &w, const BufferVar<float> &dst,
                                    Var<uint> dst_base, Var<uint> dim, Var<uint> rope_dims,
                                    Var<float> pos, Var<float> theta, Var<float> eps,
                                    Var<uint> one_plus_w, Var<uint> lane) noexcept {
    Var<float> ss = def(0.0f);
    $for (i, lane, dim, 32u) {
        const auto v = src.read(src_base + i);
        ss += v * v;
    };
    ss = warp_active_sum(ss);
    const auto inv = rsqrt(ss / cast<float>(dim) + eps);
    const auto half = rope_dims / 2u;
    // Rotary pairs (p, p + half), p < half.
    $for (p, lane, half, 32u) {
        Var<float> w0 = w.read(p);
        Var<float> w1 = w.read(p + half);
        $if (one_plus_w != 0u) {
            w0 += 1.0f;
            w1 += 1.0f;
        };
        const auto x0 = src.read(src_base + p) * inv * w0;
        const auto x1 = src.read(src_base + p + half) * inv * w1;
        const auto angle = qwen4_rope_angle(pos, p, rope_dims, theta);
        const auto c = cos(angle);
        const auto s = sin(angle);
        dst.write(dst_base + p, x0 * c - x1 * s);
        dst.write(dst_base + p + half, x0 * s + x1 * c);
    };
    // Non-rotary tail.
    $for (i, rope_dims + lane, dim, 32u) {
        Var<float> we = w.read(i);
        $if (one_plus_w != 0u) { we += 1.0f; };
        dst.write(dst_base + i, src.read(src_base + i) * inv * we);
    };
}

}// namespace

// ---------------------------------------------------------------------------
// 12. qsa_prepare_qkv_idx
// ---------------------------------------------------------------------------
Qwen4QsaPrepareKernel make_qwen4_qsa_prepare_qkv_idx_kernel() noexcept {
    return Qwen4QsaPrepareKernel{
        [](BufferVar<float> q_gate, BufferVar<float> k_in, BufferVar<float> idx_qk,
           BufferVar<float> q_norm_w, BufferVar<float> k_norm_w, BufferVar<float> idx_q_norm_w,
           BufferVar<float> q_out, BufferVar<float> gate_out, BufferVar<float> k_out,
           BufferVar<float> idx_q_out, BufferVar<float> idx_raw_k_out, UInt tokens, UInt pos0,
           UInt q_heads, UInt kv_heads, UInt head_dim, UInt idx_q_heads, UInt idx_head_dim,
           UInt rope_dims, Float rope_theta, Float eps, UInt one_plus_w) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_qsa_prepare_qkv_idx");
            const auto item = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            const auto slots = q_heads + kv_heads + idx_q_heads + 1u;
            $if (item < tokens * slots) {
                const auto t = item / slots;
                const auto slot = item % slots;
                const auto pos = cast<float>(pos0 + t);
                const auto q_dim = q_heads * head_dim;
                const auto idx_total = (idx_q_heads + 1u) * idx_head_dim;
                $if (slot < q_heads) {
                    // Q head: per-head [Q | gate] split; norm + RoPE on Q only.
                    const auto h = slot;
                    const auto src_base = t * (2u * q_dim) + h * (2u * head_dim);
                    qwen4_qsa_norm_rope_row(q_gate, src_base, q_norm_w, q_out,
                                            (t * q_heads + h) * head_dim, head_dim, rope_dims,
                                            pos, rope_theta, eps, one_plus_w, lane);
                    $for (i, lane, head_dim, 32u) {
                        gate_out.write((t * q_heads + h) * head_dim + i,
                                       q_gate.read(src_base + head_dim + i));
                    };
                } $elif (slot < q_heads + kv_heads) {
                    // K head: norm + RoPE.
                    const auto h = slot - q_heads;
                    qwen4_qsa_norm_rope_row(k_in, (t * kv_heads + h) * head_dim, k_norm_w, k_out,
                                            (t * kv_heads + h) * head_dim, head_dim, rope_dims,
                                            pos, rope_theta, eps, one_plus_w, lane);
                } $elif (slot < q_heads + kv_heads + idx_q_heads) {
                    // Index query head: norm + RoPE.
                    const auto h = slot - q_heads - kv_heads;
                    qwen4_qsa_norm_rope_row(idx_qk, t * idx_total + h * idx_head_dim, idx_q_norm_w,
                                            idx_q_out, (t * idx_q_heads + h) * idx_head_dim,
                                            idx_head_dim, rope_dims, pos, rope_theta, eps,
                                            one_plus_w, lane);
                } $else {
                    // Shared raw index key: un-normalized, un-rotated.
                    $for (i, lane, idx_head_dim, 32u) {
                        idx_raw_k_out.write(t * idx_head_dim + i,
                                            idx_qk.read(t * idx_total + idx_q_heads * idx_head_dim + i));
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 13. qsa_kv_append (f32 position_major + bf16 blocked64)
// ---------------------------------------------------------------------------
Qwen4QsaKvAppendKernel make_qwen4_qsa_kv_append_kernel() noexcept {
    return Qwen4QsaKvAppendKernel{
        [](BufferVar<float> k_in, BufferVar<float> v_in, BufferVar<float> k_cache,
           BufferVar<float> v_cache, UInt tokens, UInt kv_heads, UInt head_dim, UInt pos0,
           UInt capacity, UInt kv_dtype) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_qsa_kv_append");
            // One thread per (token, kv_head, word); each thread produces every
            // code of its word, so there is no read-modify-write race.
            const auto epw = select(2u, 1u, kv_dtype == 0u);
            const auto words_per_head = head_dim / epw;
            const auto width = kv_heads * words_per_head;
            const auto linear = qwen4_linear_id();
            $if (linear < tokens * width & tokens > 0u) {
                const auto w = linear % words_per_head;
                const auto row = linear / words_per_head;
                const auto h = row % kv_heads;
                const auto t = row / kv_heads;
                const auto pos = pos0 + t;
                const auto channel = w * epw;
                $if (pos < capacity) {
                    const auto src = (t * kv_heads + h) * head_dim + channel;
                    $if (kv_dtype == 0u) {
                        const auto dst = pos * (kv_heads * head_dim) + h * head_dim + channel;
                        k_cache.write(dst, k_in.read(src));
                        v_cache.write(dst, v_in.read(src));
                    } $else {
                        const auto code =
                            qwen4_kv_blocked_code(h, pos, channel, head_dim, capacity);
                        const auto kw = qwen4_bf16_from_f32(k_in.read(src)) |
                                        (qwen4_bf16_from_f32(k_in.read(src + 1u)) << 16u);
                        const auto vw = qwen4_bf16_from_f32(v_in.read(src)) |
                                        (qwen4_bf16_from_f32(v_in.read(src + 1u)) << 16u);
                        k_cache.write(code / 2u, as<float>(kw));
                        v_cache.write(code / 2u, as<float>(vw));
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 13b. qwen4_qsa_kv_append_fp8 (fp8_e4m3 blocked64, online block scales).
// One 128-thread CTA per (touched 64-position block, kv_head); the scale of a
// block only ever grows, and a grown block rewrites its valid prefix against
// the new scale (the exact online-append rule of qwen/kv_cache_layout.h).
// ---------------------------------------------------------------------------
namespace {

void qwen4_qsa_kv_append_fp8_region(const BufferVar<float> &src, const BufferVar<float> &cache,
                                    const BufferVar<float> &scale_buf, Var<uint> head,
                                    Var<uint> block, Var<uint> new_begin, Var<uint> new_end,
                                    Var<uint> base_pos, Var<uint> head_dim, Var<uint> kv_heads,
                                    Var<uint> block_count, Shared<float> &warp_max,
                                    Shared<float> &ctl, uint32_t ctl_base) noexcept {
    const auto row_words = head_dim / 4u;
    const auto scale_slot = head * block_count + block;
    // Phase 1: block maximum over the NEW rows.
    Var<float> local = def(0.0f);
    $for (i, new_begin * row_words + thread_x(), new_end * row_words, 128u) {
        const auto pos_in_block = i / row_words;
        const auto c = (i % row_words) * 4u;
        const auto row = block * kQwen4KvPositionBlock + pos_in_block - base_pos;
        const auto base = (row * kv_heads + head) * head_dim + c;
        for (uint32_t j = 0u; j < 4u; ++j) {
            const auto value = src.read(base + j);
            const auto magnitude = ite(value < 0.0f, -value, value);
            local = max(local, ite(qwen4_kv_counts_for_max(value), magnitude, 448.0f));
        }
    };
    const auto warp_value = warp_active_max(local);
    $if ((thread_x() % 32u) == 0u) { warp_max.write(thread_x() / 32u, warp_value); };
    sync_block();
    $if (thread_x() == 0u) {
        Var<float> block_max = def(0.0f);
        for (uint32_t w = 0u; w < 4u; ++w) { block_max = max(block_max, warp_max.read(w)); }
        const auto old_scale = scale_buf.read(scale_slot);
        const auto new_scale = max(old_scale, qwen4_kv_block_scale_from_max(block_max));
        scale_buf.write(scale_slot, new_scale);
        ctl.write(ctl_base + 0u, new_scale);
        ctl.write(ctl_base + 1u, old_scale);
        ctl.write(ctl_base + 2u, ite(new_scale > old_scale, 1.0f, 0.0f));
    };
    sync_block();
    const auto scale_new = ctl.read(ctl_base + 0u);
    const auto scale_old = ctl.read(ctl_base + 1u);
    const auto grows = ctl.read(ctl_base + 2u) > 0.5f;
    // Phase 2: write the new rows (and the whole valid prefix if the scale grew).
    const auto first_word = ite(grows, 0u, new_begin * row_words);
    $for (i, first_word + thread_x(), new_end * row_words, 128u) {
        const auto pos_in_block = i / row_words;
        const auto c = (i % row_words) * 4u;
        const auto code = (head * block_count + block) * (kQwen4KvPositionBlock * head_dim) +
                          pos_in_block * head_dim + c;
        Var<uint> word = def(0u);
        $if (pos_in_block < new_begin) {
            const auto old_word = as<uint>(cache.read(code / 4u));
            for (uint32_t j = 0u; j < 4u; ++j) {
                const auto value =
                    qwen4_fp8_e4m3_to_f32((old_word >> (8u * j)) & 0xFFu) * scale_old;
                word = word | (qwen4_fp8_code_scaled(value, scale_new) << (8u * j));
            }
        } $else {
            const auto row = block * kQwen4KvPositionBlock + pos_in_block - base_pos;
            const auto base = (row * kv_heads + head) * head_dim + c;
            for (uint32_t j = 0u; j < 4u; ++j) {
                word = word | (qwen4_fp8_code_scaled(src.read(base + j), scale_new) << (8u * j));
            }
        };
        cache.write(code / 4u, as<float>(word));
    };
    sync_block();
}

}// namespace

Qwen4QsaKvAppendFp8Kernel make_qwen4_qsa_kv_append_fp8_kernel() noexcept {
    return Qwen4QsaKvAppendFp8Kernel{
        [](BufferVar<float> k_in, BufferVar<float> v_in, BufferVar<float> k_cache,
           BufferVar<float> v_cache, BufferVar<float> k_scale, BufferVar<float> v_scale,
           UInt tokens, UInt kv_heads, UInt head_dim, UInt pos0, UInt capacity) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_qsa_kv_append_fp8");
            Shared<float> warp_max{4u};
            Shared<float> ctl{12u};// [0..2] = K decision, [6..8] = V decision
            const auto block_count = (capacity + (kQwen4KvPositionBlock - 1u)) /
                                     kQwen4KvPositionBlock;
            const auto touched = (pos0 % kQwen4KvPositionBlock + tokens +
                                  (kQwen4KvPositionBlock - 1u)) /
                                 kQwen4KvPositionBlock;
            const auto block_id = qwen4_linear_id() / 128u;
            $if (block_id < touched * kv_heads & tokens > 0u & head_dim > 0u & kv_heads > 0u &
                (head_dim % 4u) == 0u) {
                const auto head = block_id % kv_heads;
                const auto block = pos0 / kQwen4KvPositionBlock + block_id / kv_heads;
                const auto block_start = block * kQwen4KvPositionBlock;
                const auto new_begin = ite(pos0 > block_start, pos0, block_start) - block_start;
                const auto end_pos = ite(pos0 + tokens < block_start + kQwen4KvPositionBlock,
                                         pos0 + tokens, block_start + kQwen4KvPositionBlock);
                const auto new_end = end_pos - block_start;
                $if (new_end > new_begin) {
                    qwen4_qsa_kv_append_fp8_region(k_in, k_cache, k_scale, head, block, new_begin,
                                                   new_end, pos0, head_dim, kv_heads, block_count,
                                                   warp_max, ctl, 0u);
                    qwen4_qsa_kv_append_fp8_region(v_in, v_cache, v_scale, head, block, new_begin,
                                                   new_end, pos0, head_dim, kv_heads, block_count,
                                                   warp_max, ctl, 6u);
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 14. qsa_idx_compress_groups (one 128-thread block per complete group)
// ---------------------------------------------------------------------------
Qwen4QsaIdxCompressKernel make_qwen4_qsa_idx_compress_kernel() noexcept {
    return Qwen4QsaIdxCompressKernel{
        [](BufferVar<float> idx_raw_k, BufferVar<float> raw_k_tail, BufferVar<float> idx_k_norm_w,
           BufferVar<float> compressed_k, UInt tokens, UInt tail_len, UInt group_start_pos,
           UInt block_size, UInt idx_head_dim, UInt rope_dims, Float rope_theta, Float eps,
           UInt one_plus_w) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_qsa_idx_compress");
            // stage holds one full compressed row: idx_head_dim <= 256 (the
            // canonical Qwen4 indexer width), 1 KiB -- far below the 32 KiB
            // DX12 TGSM budget. The previous 128-float stage overflowed shared
            // memory at the canonical idx_head_dim = 256.
            Shared<float> stage{256u};
            Shared<float> part{4u};
            const auto g = qwen4_linear_id() / 128u;
            const auto tid = thread_x();
            const auto lane = warp_lane_id();
            const auto wid = tid / 32u;
            const auto num_groups = (tail_len + tokens) / block_size;
            $if (g < num_groups & idx_head_dim > 0u & idx_head_dim <= 256u) {
                const auto group_pos = group_start_pos + g * block_size;
                const auto block = group_pos / block_size;
                // Phase 1: mean-pool the raw keys of the group.
                $for (d, tid, idx_head_dim, 128u) {
                    Var<float> acc = def(0.0f);
                    $for (j, 0u, block_size, 1u) {
                        const auto s = g * block_size + j;
                        Var<float> v = def(0.0f);
                        $if (s < tail_len) {
                            v = raw_k_tail.read(s * idx_head_dim + d);
                        } $else {
                            v = idx_raw_k.read((s - tail_len) * idx_head_dim + d);
                        };
                        acc += v;
                    };
                    stage[d] = acc / cast<float>(block_size);
                };
                sync_block();
                // Phase 2: sum of squares (block reduction, deterministic fold).
                // Strided so idx_head_dim = 256 covers all 256 staged values;
                // for idx_head_dim <= 128 every thread still owns exactly one
                // element, bit-identical to the previous single-element form.
                Var<float> ss = def(0.0f);
                $for (d, tid, idx_head_dim, 128u) { ss += stage[d] * stage[d]; };
                ss = warp_active_sum(ss);
                $if (lane == 0u) { part[wid] = ss; };
                sync_block();
                const auto total = part[0] + part[1] + part[2] + part[3];
                const auto inv = rsqrt(total / cast<float>(idx_head_dim) + eps);
                // Partial RoPE covers exactly [0, 2 * (rope_dims / 2)) ==
                // [0, rope_dims) for the even rope_dims the reference requires.
                const auto half = rope_dims / 2u;
                // Phase 3: (1+w) RMSNorm, staged and written un-rotated.
                // Only the NON-rotated tail is stored here: phase 4 immediately
                // overwrites the rotated prefix [0, rope_dims) with the RoPE
                // result, so storing it twice would be a redundant global
                // write. Every thread still stages its normalized value (phase 4
                // reads it back).
                $for (d, tid, idx_head_dim, 128u) {
                    Var<float> we = idx_k_norm_w.read(d);
                    $if (one_plus_w != 0u) { we += 1.0f; };
                    const auto n = stage[d] * inv * we;
                    stage[d] = n;
                    $if (d >= 2u * half) { compressed_k.write(block * idx_head_dim + d, n); };
                };
                sync_block();
                // Phase 4: partial RoPE at the GROUP-START position.
                $for (p, tid, half, 128u) {
                    const auto x0 = stage[p];
                    const auto x1 = stage[p + half];
                    const auto angle = qwen4_rope_angle(cast<float>(group_pos), p, rope_dims,
                                                        rope_theta);
                    const auto c = cos(angle);
                    const auto s = sin(angle);
                    compressed_k.write(block * idx_head_dim + p, x0 * c - x1 * s);
                    compressed_k.write(block * idx_head_dim + p + half, x0 * s + x1 * c);
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 14b. qsa_idx_tail_update (ONE warp; the sequential j loop makes the in-place
//     raw_k_tail rewrite race-free: with num_groups >= 1 the sources are all
//     new tokens, with num_groups == 0 source slot == destination slot)
// ---------------------------------------------------------------------------
Qwen4QsaIdxTailUpdateKernel make_qwen4_qsa_idx_tail_update_kernel() noexcept {
    return Qwen4QsaIdxTailUpdateKernel{
        [](BufferVar<float> idx_raw_k, BufferVar<float> raw_k_tail, UInt tokens, UInt tail_len,
           UInt block_size, UInt idx_head_dim) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_qsa_idx_tail_update");
            const auto lane = warp_lane_id();
            const auto total = tail_len + tokens;
            const auto num_groups = total / block_size;
            const auto new_tail_len = total % block_size;
            $for (j, 0u, new_tail_len, 1u) {
                const auto s = num_groups * block_size + j;
                $for (d, lane, idx_head_dim, 32u) {
                    Var<float> v = def(0.0f);
                    $if (s < tail_len) {
                        v = raw_k_tail.read(s * idx_head_dim + d);
                    } $else {
                        v = idx_raw_k.read((s - tail_len) * idx_head_dim + d);
                    };
                    raw_k_tail.write(j * idx_head_dim + d, v);
                };
            };
            // Zero the unused tail slots so the whole raw_k_tail buffer is a
            // deterministic function of the logical state (chunked ==
            // contiguous bit-for-bit, and snapshot/restore is exact).
            $for (j, new_tail_len, block_size - 1u, 1u) {
                $for (d, lane, idx_head_dim, 32u) {
                    raw_k_tail.write(j * idx_head_dim + d, 0.0f);
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 15a. qsa_idx_score_blocks (one warp per (t, b))
// ---------------------------------------------------------------------------
Qwen4QsaIdxScoreKernel make_qwen4_qsa_idx_score_blocks_kernel() noexcept {
    return Qwen4QsaIdxScoreKernel{
        [](BufferVar<float> idx_q, BufferVar<float> compressed_k, BufferVar<float> scores,
           UInt tokens, UInt pos0, UInt block_size, UInt idx_q_heads, UInt idx_head_dim,
           UInt score_stride, UInt blocks_per_query) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_qsa_idx_score_blocks");
            const auto item = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            $if (item < tokens * blocks_per_query & idx_q_heads <= 4u) {
                const auto t = item / blocks_per_query;
                const auto b = item % blocks_per_query;
                const auto num_complete = (pos0 + t) / block_size;
                $if (b < num_complete) {
                    Local<float> dots{4u};
                    $for (h, 0u, idx_q_heads, 1u) { dots[h] = 0.0f; };
                    $for (d, lane, idx_head_dim, 32u) {
                        $for (h, 0u, idx_q_heads, 1u) {
                            dots[h] += idx_q.read((t * idx_q_heads + h) * idx_head_dim + d) *
                                       compressed_k.read(b * idx_head_dim + d);
                        };
                    };
                    Var<float> score = def(0.0f);
                    $for (h, 0u, idx_q_heads, 1u) {
                        dots[h] = warp_active_sum(dots[h]);
                        score += max(dots[h], 0.0f);
                    };
                    $if (lane == 0u) {
                        scores.write(t * score_stride + b,
                                     score * rsqrt(cast<float>(idx_head_dim)));
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 15b. qsa_idx_topk_select (one 128-thread block per query; deterministic
//     top-K with lower-index tie-break, ascending emission)
// ---------------------------------------------------------------------------
Qwen4QsaIdxTopkKernel make_qwen4_qsa_idx_topk_select_kernel() noexcept {
    return Qwen4QsaIdxTopkKernel{
        [](BufferVar<float> scores, BufferVar<int> selected_indices, UInt tokens, UInt pos0,
           UInt block_size, UInt top_k_blocks, UInt score_stride, UInt max_selected) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_qsa_idx_topk_select");
            // top_k_blocks <= 512 (2 KiB) + per-warp partials.
            Shared<uint> sel{512u};
            Shared<float> part_s{4u};
            Shared<uint> part_i{4u};
            const auto t = qwen4_linear_id() / 128u;
            const auto tid = thread_x();
            const auto lane = warp_lane_id();
            const auto wid = tid / 32u;
            const auto row_stride = max_selected + 1u;
            constexpr float kNegInf = -3.402823466e38f;
            $if (t < tokens & top_k_blocks <= 512u) {
                const auto pos_t = pos0 + t;
                const auto num_complete = pos_t / block_size;
                const auto count = min(num_complete, top_k_blocks);
                // Phase 1: `count` iterations of block-wide argmax (score desc,
                // lower block index breaks ties), marking selected scores.
                $for (i, 0u, count, 1u) {
                    Var<float> bs = def(kNegInf);
                    Var<uint> bi = def(0xFFFFFFFFu);
                    $for (b, tid, num_complete, 128u) {
                        const auto s = scores.read(t * score_stride + b);
                        $if (s > bs | (s == bs & b < bi)) {
                            bs = s;
                            bi = b;
                        };
                    };
                    // Warp argmax butterfly.
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 16u);
                        const auto o_i = warp_read_lane(bi, lane ^ 16u);
                        $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                    }
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 8u);
                        const auto o_i = warp_read_lane(bi, lane ^ 8u);
                        $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                    }
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 4u);
                        const auto o_i = warp_read_lane(bi, lane ^ 4u);
                        $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                    }
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 2u);
                        const auto o_i = warp_read_lane(bi, lane ^ 2u);
                        $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                    }
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 1u);
                        const auto o_i = warp_read_lane(bi, lane ^ 1u);
                        $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                    }
                    $if (lane == 0u) {
                        part_s[wid] = bs;
                        part_i[wid] = bi;
                    };
                    sync_block();
                    // Deterministic fold of the four warp partials.
                    Var<float> fs = part_s[0];
                    Var<uint> fi = part_i[0];
                    $for (w, 1u, 4u, 1u) {
                        $if (part_s[w] > fs | (part_s[w] == fs & part_i[w] < fi)) {
                            fs = part_s[w];
                            fi = part_i[w];
                        };
                    };
                    $if (tid == 0u) {
                        scores.write(t * score_stride + fi, kNegInf);
                        sel[i] = fi;
                    };
                    sync_block();
                };
                // Phase 2: ascending selection sort of sel[0..count).
                $for (i, 0u, count, 1u) {
                    Var<uint> mi = def(0xFFFFFFFFu);
                    $for (j, i + tid, count, 128u) { mi = min(mi, sel[j]); };
                    mi = min(mi, warp_read_lane(mi, lane ^ 16u));
                    mi = min(mi, warp_read_lane(mi, lane ^ 8u));
                    mi = min(mi, warp_read_lane(mi, lane ^ 4u));
                    mi = min(mi, warp_read_lane(mi, lane ^ 2u));
                    mi = min(mi, warp_read_lane(mi, lane ^ 1u));
                    $if (lane == 0u) { part_i[wid] = mi; };
                    sync_block();
                    const auto gm = min(min(part_i[0], part_i[1]), min(part_i[2], part_i[3]));
                    $if (tid == 0u) {
                        Var<uint> pos = def(i);
                        Var<bool> found = def(false);
                        $for (j, i, count, 1u) {
                            $if (!found & sel[j] == gm) {
                                pos = j;
                                found = true;
                            };
                        };
                        const auto tmp = sel[i];
                        sel[i] = sel[pos];
                        sel[pos] = tmp;
                    };
                    sync_block();
                };
                // Phase 3: emission (selected blocks ascending, then the
                // current group's causal tail, then -1 padding + valid count).
                const auto group_base = (pos_t / block_size) * block_size;
                const auto tail_count = pos_t % block_size + 1u;
                $for (s, tid, count * block_size, 128u) {
                    const auto b = sel[s / block_size];
                    selected_indices.write(t * row_stride + s,
                                           cast<int>(b * block_size + s % block_size));
                };
                $for (e, tid, tail_count, 128u) {
                    selected_indices.write(t * row_stride + count * block_size + e,
                                           cast<int>(group_base + e));
                };
                const auto valid = count * block_size + tail_count;
                $for (s, valid + tid, max_selected, 128u) {
                    selected_indices.write(t * row_stride + s, -1);
                };
                $if (tid == 0u) {
                    selected_indices.write(t * row_stride + max_selected, cast<int>(valid));
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 16. qsa_sparse_attn (one warp per (t, q_head); online FP32 softmax over the
//     selected keys in row order; fused sigmoid(gate) epilogue)
// ---------------------------------------------------------------------------
Qwen4QsaSparseAttnKernel make_qwen4_qsa_sparse_attn_kernel() noexcept {
    return Qwen4QsaSparseAttnKernel{
        [](BufferVar<float> q, BufferVar<float> gate, BufferVar<float> k_cache,
           BufferVar<float> v_cache, BufferVar<float> k_scale, BufferVar<float> v_scale,
           BufferVar<int> selected_indices, BufferVar<float> out, UInt tokens, UInt q_heads,
           UInt kv_heads, UInt head_dim, UInt capacity, UInt kv_dtype, UInt max_selected,
           UInt row_stride) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_qsa_sparse_attn");
            const auto item = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            $if (item < tokens * q_heads & head_dim > 0u & head_dim <= 256u &
                (head_dim % 32u) == 0u & q_heads % kv_heads == 0u) {
                const auto t = item / q_heads;
                const auto qh = item % q_heads;
                const auto kvh = qh / (q_heads / kv_heads);
                const auto valid = cast<uint>(selected_indices.read(t * row_stride + max_selected));
                Local<float> qreg{8u};
                Local<float> acc{8u};
                $for (j, 0u, 8u, 1u) {
                    qreg[j] = 0.0f;
                    acc[j] = 0.0f;
                };
                $for (d, lane, head_dim, 32u) {
                    qreg[d / 32u] = q.read((t * q_heads + qh) * head_dim + d);
                };
                Var<float> m = def(-3.402823466e38f);
                Var<float> l = def(0.0f);
                $for (j, 0u, valid, 1u) {
                    const auto p = cast<uint>(selected_indices.read(t * row_stride + j));
                    Var<float> dot = def(0.0f);
                    $for (d, lane, head_dim, 32u) {
                        dot += qreg[d / 32u] * qwen4_kv_load(k_cache, k_scale, p, kvh, d,
                                                             kv_heads, head_dim, capacity,
                                                             kv_dtype);
                    };
                    dot = warp_active_sum(dot);
                    const auto score = dot * rsqrt(cast<float>(head_dim));
                    const auto m_new = max(m, score);
                    const auto corr = exp(m - m_new);
                    const auto p_exp = exp(score - m_new);
                    l = l * corr + p_exp;
                    $for (d, lane, head_dim, 32u) {
                        acc[d / 32u] = acc[d / 32u] * corr +
                                       p_exp * qwen4_kv_load(v_cache, v_scale, p, kvh, d,
                                                             kv_heads, head_dim, capacity,
                                                             kv_dtype);
                    };
                    m = m_new;
                };
                $for (d, lane, head_dim, 32u) {
                    const auto o = ite(l > 0.0f, acc[d / 32u] / l, 0.0f);
                    out.write((t * q_heads + qh) * head_dim + d,
                              o * qwen4_sigmoid(gate.read((t * q_heads + qh) * head_dim + d)));
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 17. moe_router_topk (one warp per query; FP32 softmax + deterministic top-K
//     + renormalize). The selection compares the UNNORMALIZED exp values
//     (monotonic with the softmax probabilities, so the order is identical)
//     and the renormalized weight is exp_j / sum_selected(exp).
// ---------------------------------------------------------------------------
Qwen4MoeRouterTopkKernel make_qwen4_moe_router_topk_kernel() noexcept {
    return Qwen4MoeRouterTopkKernel{
        [](BufferVar<float> logits, BufferVar<uint32_t> indices, BufferVar<float> weights,
           UInt tokens, UInt experts, UInt top_k) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_moe_router_topk");
            const auto warp = qwen4_linear_id() / 32u;
            const auto lane = warp_lane_id();
            $if (warp < tokens & experts > 0u & experts <= 1024u & top_k > 0u & top_k <= 32u) {
                const auto per_lane = (experts + 31u) / 32u;
                // Softmax max + sum (FP32).
                Var<float> mx = def(-3.402823466e38f);
                $for (e, lane, experts, 32u) { mx = max(mx, logits.read(warp * experts + e)); };
                mx = warp_active_max(mx);
                Var<float> sum = def(0.0f);
                $for (e, lane, experts, 32u) {
                    sum += exp(logits.read(warp * experts + e) - mx);
                };
                sum = warp_active_sum(sum);
                // Lane-local unnormalized probabilities + selection marks.
                Local<float> val{32u};
                Local<uint> marked{32u};
                $for (j, 0u, per_lane, 1u) {
                    const auto e = lane + j * 32u;
                    marked[j] = 0u;
                    val[j] = 0.0f;
                    $if (e < experts) { val[j] = exp(logits.read(warp * experts + e) - mx); };
                };
                Var<float> wsum = def(0.0f);
                $for (i, 0u, top_k, 1u) {
                    // Lane-local argmax over the unselected (lower slot = lower
                    // expert id for a fixed lane; strict > keeps it on ties).
                    Var<float> bs = def(-3.402823466e38f);
                    Var<uint> bj = def(0xFFFFFFFFu);
                    $for (j, 0u, per_lane, 1u) {
                        $if (marked[j] == 0u & val[j] > bs) {
                            bs = val[j];
                            bj = j;
                        };
                    };
                    Var<uint> be = def(0xFFFFFFFFu);
                    $if (bj != 0xFFFFFFFFu) { be = lane + bj * 32u; };
                    // Warp argmax butterfly: score desc, expert id asc.
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 16u);
                        const auto o_e = warp_read_lane(be, lane ^ 16u);
                        $if (o_s > bs | (o_s == bs & o_e < be)) { bs = o_s; be = o_e; };
                    }
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 8u);
                        const auto o_e = warp_read_lane(be, lane ^ 8u);
                        $if (o_s > bs | (o_s == bs & o_e < be)) { bs = o_s; be = o_e; };
                    }
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 4u);
                        const auto o_e = warp_read_lane(be, lane ^ 4u);
                        $if (o_s > bs | (o_s == bs & o_e < be)) { bs = o_s; be = o_e; };
                    }
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 2u);
                        const auto o_e = warp_read_lane(be, lane ^ 2u);
                        $if (o_s > bs | (o_s == bs & o_e < be)) { bs = o_s; be = o_e; };
                    }
                    {
                        const auto o_s = warp_read_lane(bs, lane ^ 1u);
                        const auto o_e = warp_read_lane(be, lane ^ 1u);
                        $if (o_s > bs | (o_s == bs & o_e < be)) { bs = o_s; be = o_e; };
                    }
                    // The owner lane marks the selected expert.
                    $if (lane == be % 32u) { marked[be / 32u] = 1u; };
                    $if (lane == 0u) {
                        const auto p = exp(logits.read(warp * experts + be) - mx);
                        wsum += p;
                        indices.write(warp * top_k + i, be);
                        weights.write(warp * top_k + i, p);
                    };
                };
                // Renormalize w[j] /= sum(selected).
                $if (lane == 0u) {
                    $for (i, 0u, top_k, 1u) {
                        weights.write(warp * top_k + i, weights.read(warp * top_k + i) / wsum);
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// 18. moe_gather_tokens
// ---------------------------------------------------------------------------
Qwen4MoeGatherTokensKernel make_qwen4_moe_gather_tokens_kernel() noexcept {
    return Qwen4MoeGatherTokensKernel{
        [](BufferVar<float> x, BufferVar<uint32_t> token_perm, BufferVar<float> x_grouped,
           UInt assignments, UInt hidden, UInt padded_cols) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_moe_gather_tokens");
            const auto linear = qwen4_linear_id();
            const auto i = linear / padded_cols;
            const auto d = linear % padded_cols;
            $if (i < assignments & d < hidden) {
                x_grouped.write(i * hidden + d, x.read(token_perm.read(i) * hidden + d));
            };
        }};
}

// ---------------------------------------------------------------------------
// 19. swiglu
// ---------------------------------------------------------------------------
Qwen4SwigluKernel make_qwen4_swiglu_kernel() noexcept {
    return Qwen4SwigluKernel{
        [](BufferVar<float> gate_up, BufferVar<float> out, UInt rows, UInt intermediate,
           UInt padded_cols) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_swiglu");
            const auto linear = qwen4_linear_id();
            const auto m = linear / padded_cols;
            const auto i = linear % padded_cols;
            $if (m < rows & i < intermediate) {
                const auto base = m * (2u * intermediate);
                out.write(m * intermediate + i,
                          qwen4_silu(gate_up.read(base + i)) * gate_up.read(base + intermediate + i));
            };
        }};
}

// ---------------------------------------------------------------------------
// 19b. swiglu_split (separate gate/up tensors: the persistent shared expert)
// ---------------------------------------------------------------------------
Qwen4SwigluSplitKernel make_qwen4_swiglu_split_kernel() noexcept {
    return Qwen4SwigluSplitKernel{
        [](BufferVar<float> gate, BufferVar<float> up, BufferVar<float> out, UInt rows,
           UInt intermediate, UInt padded_cols) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_swiglu_split");
            const auto linear = qwen4_linear_id();
            const auto m = linear / padded_cols;
            const auto i = linear % padded_cols;
            $if (m < rows & i < intermediate) {
                const auto idx = m * intermediate + i;
                out.write(idx, qwen4_silu(gate.read(idx)) * up.read(idx));
            };
        }};
}

// ---------------------------------------------------------------------------
// 20. moe_scatter_to_slots (zero FP atomics: (token, slot) pairs are unique)
// ---------------------------------------------------------------------------
Qwen4MoeScatterToSlotsKernel make_qwen4_moe_scatter_to_slots_kernel() noexcept {
    return Qwen4MoeScatterToSlotsKernel{
        [](BufferVar<float> y_grouped, BufferVar<uint32_t> token_ids,
           BufferVar<uint32_t> slot_ids, BufferVar<float> slot_outs, UInt assignments,
           UInt hidden, UInt top_k, UInt padded_cols) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_moe_scatter_to_slots");
            const auto linear = qwen4_linear_id();
            const auto i = linear / padded_cols;
            const auto d = linear % padded_cols;
            $if (i < assignments & d < hidden) {
                const auto dst = (token_ids.read(i) * top_k + slot_ids.read(i)) * hidden + d;
                slot_outs.write(dst, y_grouped.read(i * hidden + d));
            };
        }};
}

// ---------------------------------------------------------------------------
// 21. moe_reduce_add_shared (deterministic slot-order weighted sum)
// ---------------------------------------------------------------------------
Qwen4MoeReduceAddSharedKernel make_qwen4_moe_reduce_add_shared_kernel() noexcept {
    return Qwen4MoeReduceAddSharedKernel{
        [](BufferVar<float> slot_outs, BufferVar<float> weights, BufferVar<float> shared_out,
           BufferVar<float> shared_gate_logit, BufferVar<float> out, UInt tokens, UInt top_k,
           UInt hidden, UInt padded_cols) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_moe_reduce_add_shared");
            const auto linear = qwen4_linear_id();
            const auto t = linear / padded_cols;
            const auto d = linear % padded_cols;
            $if (t < tokens & d < hidden) {
                Var<float> acc = def(qwen4_sigmoid(shared_gate_logit.read(t)) *
                                     shared_out.read(t * hidden + d));
                $for (k, 0u, top_k, 1u) {
                    acc += weights.read(t * top_k + k) * slot_outs.read((t * top_k + k) * hidden + d);
                };
                out.write(t * hidden + d, acc);
            };
        }};
}

// ---------------------------------------------------------------------------
// 22. argmax_f32 (one 128-thread block per row; lowest-index tie-break)
// ---------------------------------------------------------------------------
Qwen4ArgmaxKernel make_qwen4_argmax_f32_kernel() noexcept {
    return Qwen4ArgmaxKernel{
        [](BufferVar<float> logits, BufferVar<uint32_t> indices, UInt rows,
           UInt vocab) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_argmax_f32");
            Shared<float> part_s{4u};
            Shared<uint> part_i{4u};
            const auto row = qwen4_linear_id() / 128u;
            const auto tid = thread_x();
            const auto lane = warp_lane_id();
            const auto wid = tid / 32u;
            $if (row < rows & vocab > 0u) {
                Var<float> bs = def(-3.402823466e38f);
                Var<uint> bi = def(0xFFFFFFFFu);
                $for (v, tid, vocab, 128u) {
                    const auto s = logits.read(row * vocab + v);
                    $if (s > bs | (s == bs & v < bi)) {
                        bs = s;
                        bi = v;
                    };
                };
                {
                    const auto o_s = warp_read_lane(bs, lane ^ 16u);
                    const auto o_i = warp_read_lane(bi, lane ^ 16u);
                    $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                }
                {
                    const auto o_s = warp_read_lane(bs, lane ^ 8u);
                    const auto o_i = warp_read_lane(bi, lane ^ 8u);
                    $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                }
                {
                    const auto o_s = warp_read_lane(bs, lane ^ 4u);
                    const auto o_i = warp_read_lane(bi, lane ^ 4u);
                    $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                }
                {
                    const auto o_s = warp_read_lane(bs, lane ^ 2u);
                    const auto o_i = warp_read_lane(bi, lane ^ 2u);
                    $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                }
                {
                    const auto o_s = warp_read_lane(bs, lane ^ 1u);
                    const auto o_i = warp_read_lane(bi, lane ^ 1u);
                    $if (o_s > bs | (o_s == bs & o_i < bi)) { bs = o_s; bi = o_i; };
                }
                $if (lane == 0u) {
                    part_s[wid] = bs;
                    part_i[wid] = bi;
                };
                sync_block();
                Var<float> fs = part_s[0];
                Var<uint> fi = part_i[0];
                $for (w, 1u, 4u, 1u) {
                    $if (part_s[w] > fs | (part_s[w] == fs & part_i[w] < fi)) {
                        fs = part_s[w];
                        fi = part_i[w];
                    };
                };
                $if (tid == 0u) { indices.write(row, fi); };
            };
        }};
}

// ===========================================================================
// Qwen4DslOps
// ===========================================================================
namespace {

[[nodiscard]] Status check_shapes(bool ok, luisa::string_view what) noexcept {
    if (ok) { return Status::success(); }
    return err_invalid_ops(luisa::string{"qwen4 dsl shape mismatch: "} + luisa::string{what},
                           luisa::string{what});
}

[[nodiscard]] constexpr uint32_t qwen4_kv_dtype_id(luisa::qwen::QwenKvDType dtype) noexcept {
    return dtype == luisa::qwen::QwenKvDType::f32      ? 0u
           : dtype == luisa::qwen::QwenKvDType::bf16 ? 1u
                                                     : 2u;
}

}// namespace

Result<Qwen4DslOps::Ptr> Qwen4DslOps::create(compute::Device &device,
                                             const Config &config) noexcept {
    using R = Result<Ptr>;
    if (config.format == Qwen4WeightFormat::w4_a16 &&
        (config.w4_group == 0u || config.w4_group > 128u || (config.w4_group & (config.w4_group - 1u)) != 0u ||
         config.w4_group % 8u != 0u)) {
        return R::failure(err_invalid_ops("w4 group must be a power-of-two multiple of 8 in [8,128]",
                                          "w4_group"));
    }
    Ptr ops{new (luisa::allocate_with_allocator<Qwen4DslOps>()) Qwen4DslOps{}};
    ops->_format = config.format;
    ops->_group = config.format == Qwen4WeightFormat::bf16    ? 0u
                  : config.format == Qwen4WeightFormat::fp8_e4m3 ? 64u
                  : config.format == Qwen4WeightFormat::q8_0     ? 32u
                                                                 : config.w4_group;
    ops->_embed = device.compile(make_qwen4_embed_replicate4_kernel(config.format));
    ops->_gemv = device.compile(make_qwen4_packed_gemv_kernel(config.format));
    ops->_gemm = device.compile(make_qwen4_packed_gemm_kernel(config.format));
    ops->_hc_norm = device.compile(make_qwen4_hc_branch_rmsnorm_kernel());
    ops->_hc_silu = device.compile(make_qwen4_hc_silu_scale_kernel());
    ops->_hc_mix = device.compile(make_qwen4_hc_gate_mix_avg_kernel());
    ops->_hc_sig2 = device.compile(make_qwen4_hc_scale_sigmoid2_kernel());
    ops->_hc_inject = device.compile(make_qwen4_hc_post_inject_kernel());
    ops->_ple_gate = device.compile(make_qwen4_ple_kv_norm_gate_kernel());
    ops->_ple_conv = device.compile(make_qwen4_ple_dilated_conv4_silu_add_kernel());
    ops->_gdn_conv = device.compile(make_qwen4_gdn_conv4_silu_l2norm_kernel());
    ops->_gdn_ring = device.compile(make_qwen4_gdn_conv_ring_update_kernel());
    ops->_gdn_gates = device.compile(make_qwen4_gdn_gates_kernel());
    ops->_gdn_recurrent = device.compile(make_qwen4_gdn_recurrent_kernel());
    ops->_gdn_chunk = device.compile(make_qwen4_gdn_chunk64_wy_ut_kernel());
    ops->_gdn_out_norm = device.compile(make_qwen4_gdn_sigmoid_gated_rmsnorm_kernel());
    ops->_qsa_prepare = device.compile(make_qwen4_qsa_prepare_qkv_idx_kernel());
    ops->_qsa_kv_append = device.compile(make_qwen4_qsa_kv_append_kernel());
    ops->_qsa_kv_append_fp8 = device.compile(make_qwen4_qsa_kv_append_fp8_kernel());
    ops->_qsa_compress = device.compile(make_qwen4_qsa_idx_compress_kernel());
    ops->_qsa_tail = device.compile(make_qwen4_qsa_idx_tail_update_kernel());
    ops->_qsa_score = device.compile(make_qwen4_qsa_idx_score_blocks_kernel());
    ops->_qsa_topk = device.compile(make_qwen4_qsa_idx_topk_select_kernel());
    ops->_qsa_attn = device.compile(make_qwen4_qsa_sparse_attn_kernel());
    ops->_router_topk = device.compile(make_qwen4_moe_router_topk_kernel());
    ops->_gather = device.compile(make_qwen4_moe_gather_tokens_kernel());
    ops->_swiglu = device.compile(make_qwen4_swiglu_kernel());
    ops->_swiglu_split = device.compile(make_qwen4_swiglu_split_kernel());
    ops->_scatter = device.compile(make_qwen4_moe_scatter_to_slots_kernel());
    ops->_reduce_shared = device.compile(make_qwen4_moe_reduce_add_shared_kernel());
    ops->_argmax = device.compile(make_qwen4_argmax_f32_kernel());
    ops->_dummy = device.create_buffer<float>(1u);
    // The warp-collective kernels pin 32 lanes; fail closed on a Wave64 device
    // (checked after the first compile, when the query is meaningful).
    if (device.compute_warp_size() != 32u) {
        return R::failure(Status::error(StatusCode::unsupported,
                                        "Qwen4DslOps requires a 32-lane warp device",
                                        "warp_size"));
    }
    return R::success(std::move(ops));
}

Status Qwen4DslOps::embed_replicate4(compute::CommandList &cmd, compute::BufferView<uint32_t> ids,
                                     compute::BufferView<uint32_t> table,
                                     compute::BufferView<float> scales,
                                     compute::BufferView<float> X_out, uint32_t T, uint32_t H,
                                     uint32_t C, uint32_t vocab) noexcept {
    if (auto s = check_shapes(T > 0u && H > 0u && C > 0u && vocab > 0u &&
                                  ids.size() >= T && X_out.size() >= static_cast<uint64_t>(T) * C * H &&
                                  table.size() >= (static_cast<uint64_t>(vocab) * H + qwen4_pack_of(_format) - 1u) /
                                                      qwen4_pack_of(_format),
                              "embed_replicate4");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(T) * H, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _embed(ids, table, scales, X_out, T, H, C, vocab, _group, H)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::packed_gemv(compute::CommandList &cmd, compute::BufferView<float> x,
                                compute::BufferView<uint32_t> w, compute::BufferView<float> scales,
                                compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K,
                                compute::BufferView<float> residual) noexcept {
    const uint32_t pack = qwen4_pack_of(_format);
    const bool has_res = static_cast<bool>(residual);
    if (auto s = check_shapes(M >= 1u && M <= 8u && N > 0u && K > 0u && K % pack == 0u &&
                                  x.size() >= static_cast<uint64_t>(M) * K &&
                                  w.size() >= static_cast<uint64_t>(N) * K / pack &&
                                  y.size() >= static_cast<uint64_t>(M) * N &&
                                  (!has_res || residual.size() >= static_cast<uint64_t>(M) * N),
                              "packed_gemv");
        !s.ok()) {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && K % 32u != 0u) {
        return err_invalid_ops("q8_0 gemv requires K % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && K % _group != 0u) {
        return err_invalid_ops("w4 gemv requires K % group == 0", "K");
    }
    auto plan = qwen4_plan_warp_launch(N);
    if (!plan.ok()) { return plan.status; }
    const auto residual_view = has_res ? residual : _dummy.view();
    cmd << _gemv(x, w, scales, residual_view, y, M, N, K, _group, has_res ? 1u : 0u)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::packed_gemm(compute::CommandList &cmd, compute::BufferView<float> x,
                                compute::BufferView<uint32_t> w, compute::BufferView<float> scales,
                                compute::BufferView<float> y, uint32_t M, uint32_t N, uint32_t K,
                                compute::BufferView<float> residual) noexcept {
    const uint32_t pack = qwen4_pack_of(_format);
    const bool has_res = static_cast<bool>(residual);
    if (auto s = check_shapes(M >= 1u && N > 0u && K > 0u && K % pack == 0u &&
                                  x.size() >= static_cast<uint64_t>(M) * K &&
                                  w.size() >= static_cast<uint64_t>(N) * K / pack &&
                                  y.size() >= static_cast<uint64_t>(M) * N &&
                                  (!has_res || residual.size() >= static_cast<uint64_t>(M) * N),
                              "packed_gemm");
        !s.ok()) {
        return s;
    }
    if (_format == Qwen4WeightFormat::q8_0 && K % 32u != 0u) {
        return err_invalid_ops("q8_0 gemm requires K % 32 == 0", "K");
    }
    if (_format == Qwen4WeightFormat::w4_a16 && K % _group != 0u) {
        return err_invalid_ops("w4 gemm requires K % group == 0", "K");
    }
    // One warp per (m_tile, n) output column of an up to 8-row m-tile: the
    // decoded weight column is reused across the tile, cutting the weight
    // traffic by up to 8x, and the 32 lanes of a warp read consecutive words of
    // the column (coalesced) instead of strided ones.
    const uint32_t m_tiles =
        static_cast<uint32_t>((static_cast<uint64_t>(M) + 7u) / 8u);
    auto plan = qwen4_plan_warp_launch(static_cast<uint64_t>(m_tiles) * N);
    if (!plan.ok()) { return plan.status; }
    const auto residual_view = has_res ? residual : _dummy.view();
    // padded_cols == N: the flattening factor the warp kernel folds warp ids by.
    cmd << _gemm(x, w, scales, residual_view, y, M, N, K, _group, has_res ? 1u : 0u, N)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::hc_branch_rmsnorm(compute::CommandList &cmd, compute::BufferView<float> X,
                                      compute::BufferView<float> w,
                                      compute::BufferView<float> norm_out, uint32_t T, uint32_t C,
                                      uint32_t H, float eps, Qwen4NormConvention conv) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u &&
                                  X.size() >= static_cast<uint64_t>(T) * C * H &&
                                  w.size() >= static_cast<uint64_t>(C) * H &&
                                  norm_out.size() >= static_cast<uint64_t>(T) * C * H,
                              "hc_branch_rmsnorm");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_warp_launch(static_cast<uint64_t>(T) * C);
    if (!plan.ok()) { return plan.status; }
    cmd << _hc_norm(X, w, norm_out, T, C, H, eps,
                    conv == Qwen4NormConvention::one_plus_w ? 1u : 0u)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::hc_silu_scale(compute::CommandList &cmd, compute::BufferView<float> down_out,
                                  compute::BufferView<float> r_out, uint32_t T, uint32_t B,
                                  uint32_t C) noexcept {
    if (auto s = check_shapes(T > 0u && B > 0u && C > 0u &&
                                  down_out.size() >= static_cast<uint64_t>(T) * B &&
                                  r_out.size() >= static_cast<uint64_t>(T) * B,
                              "hc_silu_scale");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(T) * B, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _hc_silu(down_out, r_out, T, B, 1.0f / static_cast<float>(C))
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::hc_gate_mix_avg(compute::CommandList &cmd, compute::BufferView<float> norm_X,
                                    compute::BufferView<float> up_out,
                                    compute::BufferView<float> block_in, uint32_t T, uint32_t C,
                                    uint32_t H) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u &&
                                  norm_X.size() >= static_cast<uint64_t>(T) * C * H &&
                                  up_out.size() >= static_cast<uint64_t>(T) * C * H &&
                                  block_in.size() >= static_cast<uint64_t>(T) * H,
                              "hc_gate_mix_avg");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(T) * H, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _hc_mix(norm_X, up_out, block_in, T, C, H)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::hc_scale_sigmoid2(compute::CommandList &cmd,
                                      compute::BufferView<float> inject_out,
                                      compute::BufferView<float> inj_out, uint32_t T,
                                      uint32_t C) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u &&
                                  inject_out.size() >= static_cast<uint64_t>(T) * C &&
                                  inj_out.size() >= static_cast<uint64_t>(T) * C,
                              "hc_scale_sigmoid2");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(T) * C, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _hc_sig2(inject_out, inj_out, T, C, 1.0f / static_cast<float>(C))
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::hc_post_inject(compute::CommandList &cmd, compute::BufferView<float> X_inout,
                                   compute::BufferView<float> y, compute::BufferView<float> inj,
                                   uint32_t T, uint32_t C, uint32_t H) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u &&
                                  X_inout.size() >= static_cast<uint64_t>(T) * C * H &&
                                  y.size() >= static_cast<uint64_t>(T) * H &&
                                  inj.size() >= static_cast<uint64_t>(T) * C,
                              "hc_post_inject");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(T) * H, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _hc_inject(X_inout, y, inj, T, C, H)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::ple_kv_norm_gate(compute::CommandList &cmd, compute::BufferView<float> X,
                                     compute::BufferView<float> K, compute::BufferView<float> V,
                                     compute::BufferView<float> w_k, compute::BufferView<float> w_q,
                                     compute::BufferView<float> gv, uint32_t T, uint32_t C,
                                     uint32_t H, float eps, Qwen4NormConvention conv) noexcept {
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u &&
                                  X.size() >= static_cast<uint64_t>(T) * C * H &&
                                  K.size() >= static_cast<uint64_t>(T) * C * H &&
                                  V.size() >= static_cast<uint64_t>(T) * H && w_k.size() >= H &&
                                  w_q.size() >= H && gv.size() >= static_cast<uint64_t>(T) * C * H,
                              "ple_kv_norm_gate");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_warp_launch(static_cast<uint64_t>(T) * C);
    if (!plan.ok()) { return plan.status; }
    cmd << _ple_gate(X, K, V, w_k, w_q, gv, T, C, H, eps,
                     conv == Qwen4NormConvention::one_plus_w ? 1u : 0u)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::ple_dilated_conv4_silu_add(compute::CommandList &cmd,
                                               compute::BufferView<float> gv,
                                               compute::BufferView<float> norm_conv_w,
                                               compute::BufferView<float> conv_w,
                                               compute::BufferView<float> history_in,
                                               compute::BufferView<float> X_inout,
                                               compute::BufferView<float> history_out, uint32_t T,
                                               uint32_t C, uint32_t H, uint32_t kernel,
                                               uint32_t dilation, float eps,
                                               Qwen4NormConvention conv) noexcept {
    const uint64_t sw = static_cast<uint64_t>(C) * H;
    const uint64_t hist = static_cast<uint64_t>(kernel - 1u) * dilation;
    if (auto s = check_shapes(T > 0u && C > 0u && H > 0u && kernel >= 2u && dilation >= 1u &&
                                  gv.size() >= static_cast<uint64_t>(T) * sw &&
                                  norm_conv_w.size() >= sw &&
                                  conv_w.size() >= sw * kernel && history_in.size() >= hist * sw &&
                                  X_inout.size() >= static_cast<uint64_t>(T) * sw &&
                                  history_out.size() >= hist * sw,
                              "ple_dilated_conv4_silu_add");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_warp_launch(static_cast<uint64_t>(T) * C);
    if (!plan.ok()) { return plan.status; }
    cmd << _ple_conv(gv, norm_conv_w, conv_w, history_in, X_inout, history_out, T, C, H, kernel,
                     dilation, eps, conv == Qwen4NormConvention::one_plus_w ? 1u : 0u)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::gdn_conv4_silu_l2norm(compute::CommandList &cmd,
                                          compute::BufferView<float> qkv_in,
                                          compute::BufferView<float> conv_w,
                                          compute::BufferView<float> history_in,
                                          compute::BufferView<float> q_out,
                                          compute::BufferView<float> k_out,
                                          compute::BufferView<float> v_out, uint32_t T,
                                          uint32_t qk_heads, uint32_t v_heads, uint32_t head_dim,
                                          uint32_t kernel, float eps) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t qkv = 2u * q_dim + static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && qk_heads > 0u && v_heads > 0u && head_dim > 0u &&
                                  head_dim % 32u == 0u && head_dim <= 128u && kernel >= 2u &&
                                  qkv_in.size() >= static_cast<uint64_t>(T) * qkv &&
                                  conv_w.size() >= qkv * kernel &&
                                  history_in.size() >= (kernel - 1u) * qkv &&
                                  q_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  k_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  v_out.size() >= static_cast<uint64_t>(T) * v_heads * head_dim,
                              "gdn_conv4_silu_l2norm");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_warp_launch(static_cast<uint64_t>(T) * (qk_heads + v_heads));
    if (!plan.ok()) { return plan.status; }
    cmd << _gdn_conv(qkv_in, conv_w, history_in, q_out, k_out, v_out, T, qk_heads, v_heads,
                     head_dim, kernel, eps)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::gdn_conv_ring_update(compute::CommandList &cmd,
                                         compute::BufferView<float> qkv_in,
                                         compute::BufferView<float> history_in,
                                         compute::BufferView<float> history_out, uint32_t T,
                                         uint32_t qkv_dim, uint32_t kernel) noexcept {
    if (auto s = check_shapes(T > 0u && qkv_dim > 0u && kernel >= 2u &&
                                  qkv_in.size() >= static_cast<uint64_t>(T) * qkv_dim &&
                                  history_in.size() >= (kernel - 1u) * qkv_dim &&
                                  history_out.size() >= (kernel - 1u) * qkv_dim,
                              "gdn_conv_ring_update");
        !s.ok()) {
        return s;
    }
    cmd << _gdn_ring(qkv_in, history_in, history_out, T, qkv_dim, kernel).dispatch(32u, 1u);
    return Status::success();
}

Status Qwen4DslOps::gdn_gates(compute::CommandList &cmd, compute::BufferView<float> a,
                              compute::BufferView<float> b, compute::BufferView<float> a_log,
                              compute::BufferView<float> dt_bias, compute::BufferView<float> beta_out,
                              compute::BufferView<float> g_out, uint32_t T,
                              uint32_t v_heads) noexcept {
    if (auto s = check_shapes(T > 0u && v_heads > 0u &&
                                  a.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  b.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  a_log.size() >= v_heads && dt_bias.size() >= v_heads &&
                                  beta_out.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  g_out.size() >= static_cast<uint64_t>(T) * v_heads,
                              "gdn_gates");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(T) * v_heads, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _gdn_gates(a, b, a_log, dt_bias, beta_out, g_out, T, v_heads)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::gdn_recurrent(compute::CommandList &cmd, compute::BufferView<float> q,
                                  compute::BufferView<float> k, compute::BufferView<float> v,
                                  compute::BufferView<float> beta, compute::BufferView<float> g,
                                  compute::BufferView<float> state, compute::BufferView<float> out,
                                  uint32_t T, uint32_t qk_heads, uint32_t v_heads,
                                  uint32_t head_dim) noexcept {
    const uint64_t qk_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(qk_heads > 0u && v_heads > 0u && v_heads % qk_heads == 0u &&
                                  head_dim > 0u && head_dim % 32u == 0u && head_dim <= 128u &&
                                  (T == 0u || (q.size() >= static_cast<uint64_t>(T) * qk_dim &&
                                               k.size() >= static_cast<uint64_t>(T) * qk_dim &&
                                               v.size() >= static_cast<uint64_t>(T) * v_dim &&
                                               beta.size() >= static_cast<uint64_t>(T) * v_heads &&
                                               g.size() >= static_cast<uint64_t>(T) * v_heads &&
                                               out.size() >= static_cast<uint64_t>(T) * v_dim)) &&
                                  state.size() >= static_cast<uint64_t>(v_heads) * head_dim * head_dim,
                              "gdn_recurrent");
        !s.ok()) {
        return s;
    }
    if (T == 0u) { return Status::success(); }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(v_heads) * 128u, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _gdn_recurrent(q, k, v, beta, g, state, out, T, qk_heads, v_heads, head_dim)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::gdn_chunk64_wy_ut(compute::CommandList &cmd, compute::BufferView<float> q,
                                      compute::BufferView<float> k, compute::BufferView<float> v,
                                      compute::BufferView<float> beta, compute::BufferView<float> g,
                                      compute::BufferView<float> state,
                                      compute::BufferView<float> w_scratch,
                                      compute::BufferView<float> v_new_scratch,
                                      compute::BufferView<float> out, uint32_t T,
                                      uint32_t qk_heads, uint32_t v_heads,
                                      uint32_t head_dim) noexcept {
    const uint64_t qk_dim = static_cast<uint64_t>(qk_heads) * head_dim;
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(qk_heads > 0u && v_heads > 0u && v_heads % qk_heads == 0u &&
                                  head_dim > 0u && head_dim <= 128u && T > 0u &&
                                  q.size() >= static_cast<uint64_t>(T) * qk_dim &&
                                  k.size() >= static_cast<uint64_t>(T) * qk_dim &&
                                  v.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  beta.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  g.size() >= static_cast<uint64_t>(T) * v_heads &&
                                  out.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  w_scratch.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  v_new_scratch.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  state.size() >= static_cast<uint64_t>(v_heads) * head_dim * head_dim,
                              "gdn_chunk64_wy_ut");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(v_heads) * 128u, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _gdn_chunk(q, k, v, beta, g, state, w_scratch, v_new_scratch, out, T, qk_heads,
                      v_heads, head_dim)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::gdn_sigmoid_gated_rmsnorm(compute::CommandList &cmd,
                                              compute::BufferView<float> x,
                                              compute::BufferView<float> z,
                                              compute::BufferView<float> w,
                                              compute::BufferView<float> out, uint32_t T,
                                              uint32_t v_heads, uint32_t head_dim,
                                              float eps) noexcept {
    const uint64_t v_dim = static_cast<uint64_t>(v_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && v_heads > 0u && head_dim > 0u &&
                                  x.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  z.size() >= static_cast<uint64_t>(T) * v_dim &&
                                  w.size() >= head_dim && out.size() >= static_cast<uint64_t>(T) * v_dim,
                              "gdn_sigmoid_gated_rmsnorm");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_warp_launch(static_cast<uint64_t>(T) * v_heads);
    if (!plan.ok()) { return plan.status; }
    cmd << _gdn_out_norm(x, z, w, out, T, v_heads, head_dim, eps)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::qsa_prepare_qkv_idx(compute::CommandList &cmd, compute::BufferView<float> q_gate,
                                        compute::BufferView<float> k_in,
                                        compute::BufferView<float> idx_qk,
                                        compute::BufferView<float> q_norm_w,
                                        compute::BufferView<float> k_norm_w,
                                        compute::BufferView<float> idx_q_norm_w,
                                        compute::BufferView<float> q_out,
                                        compute::BufferView<float> gate_out,
                                        compute::BufferView<float> k_out,
                                        compute::BufferView<float> idx_q_out,
                                        compute::BufferView<float> idx_raw_k_out, uint32_t T,
                                        uint32_t pos0, uint32_t q_heads, uint32_t kv_heads,
                                        uint32_t head_dim, uint32_t idx_q_heads,
                                        uint32_t idx_head_dim, uint32_t rope_dims, float rope_theta,
                                        float eps, Qwen4NormConvention conv) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(kv_heads) * head_dim;
    const uint64_t idx_dim = static_cast<uint64_t>(idx_q_heads + 1u) * idx_head_dim;
    if (auto s = check_shapes(T > 0u && q_heads > 0u && kv_heads > 0u && head_dim > 0u &&
                                  idx_q_heads > 0u && idx_head_dim > 0u && rope_dims > 0u &&
                                  rope_dims % 2u == 0u && rope_dims <= head_dim &&
                                  rope_dims <= idx_head_dim &&
                                  q_gate.size() >= static_cast<uint64_t>(T) * 2u * q_dim &&
                                  k_in.size() >= static_cast<uint64_t>(T) * kv_dim &&
                                  idx_qk.size() >= static_cast<uint64_t>(T) * idx_dim &&
                                  q_norm_w.size() >= head_dim && k_norm_w.size() >= head_dim &&
                                  idx_q_norm_w.size() >= idx_head_dim &&
                                  q_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  gate_out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  k_out.size() >= static_cast<uint64_t>(T) * kv_dim &&
                                  idx_q_out.size() >= static_cast<uint64_t>(T) * idx_q_heads * idx_head_dim &&
                                  idx_raw_k_out.size() >= static_cast<uint64_t>(T) * idx_head_dim,
                              "qsa_prepare_qkv_idx");
        !s.ok()) {
        return s;
    }
    auto plan =
        qwen4_plan_warp_launch(static_cast<uint64_t>(T) * (q_heads + kv_heads + idx_q_heads + 1u));
    if (!plan.ok()) { return plan.status; }
    cmd << _qsa_prepare(q_gate, k_in, idx_qk, q_norm_w, k_norm_w, idx_q_norm_w, q_out, gate_out,
                        k_out, idx_q_out, idx_raw_k_out, T, pos0, q_heads, kv_heads, head_dim,
                        idx_q_heads, idx_head_dim, rope_dims, rope_theta, eps,
                        conv == Qwen4NormConvention::one_plus_w ? 1u : 0u)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::qsa_kv_append(compute::CommandList &cmd, compute::BufferView<float> k_in,
                                  compute::BufferView<float> v_in, Qwen4QsaCache &cache,
                                  uint32_t qsa_layer, uint32_t pos0, uint32_t T) noexcept {
    const auto &g = cache.geometry();
    const uint64_t kv_dim = static_cast<uint64_t>(g.qsa_kv_heads) * g.qsa_head_dim;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() &&
                                  pos0 + T <= cache.max_context() &&
                                  k_in.size() >= static_cast<uint64_t>(T) * kv_dim &&
                                  v_in.size() >= static_cast<uint64_t>(T) * kv_dim,
                              "qsa_kv_append");
        !s.ok()) {
        return s;
    }
    if (cache.kv_dtype() == luisa::qwen::QwenKvDType::fp8_e4m3) {
        // One CTA per (touched 64-block, kv_head).
        const auto touched =
            (pos0 % 64u + T + 63u) / 64u;
        auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(touched) * g.qsa_kv_heads * 128u,
                                             128u);
        if (!plan.ok()) { return plan.status; }
        cmd << _qsa_kv_append_fp8(k_in, v_in, cache.k_view(qsa_layer), cache.v_view(qsa_layer),
                                  cache.k_scale_view(qsa_layer), cache.v_scale_view(qsa_layer), T,
                                  g.qsa_kv_heads, g.qsa_head_dim, pos0, cache.max_context())
                   .dispatch(plan.value->threads_x, plan.value->threads_y);
        return Status::success();
    }
    const uint32_t dtype_id = qwen4_kv_dtype_id(cache.kv_dtype());
    const uint32_t epw = dtype_id == 0u ? 1u : 2u;
    if (g.qsa_head_dim % epw != 0u) {
        return err_invalid_ops("qsa_kv_append head_dim not word-aligned", "head_dim");
    }
    auto plan = qwen4_plan_thread_launch(
        static_cast<uint64_t>(T) * g.qsa_kv_heads * (g.qsa_head_dim / epw), 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _qsa_kv_append(k_in, v_in, cache.k_view(qsa_layer), cache.v_view(qsa_layer), T,
                          g.qsa_kv_heads, g.qsa_head_dim, pos0, cache.max_context(), dtype_id)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::qsa_idx_compress_groups(compute::CommandList &cmd,
                                            compute::BufferView<float> idx_raw_k,
                                            Qwen4QsaCache &cache, uint32_t qsa_layer,
                                            compute::BufferView<float> idx_k_norm_w, uint32_t T,
                                            uint32_t rope_dims, float rope_theta, float eps,
                                            Qwen4NormConvention conv) noexcept {
    const uint32_t block_size = cache.block_size();
    const uint32_t idx_dim = cache.idx_head_dim();
    const uint32_t tail_len = cache.tail_len();
    const uint32_t group_start = cache.group_start_pos();
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() &&
                                  idx_dim <= 256u &&
                                  idx_raw_k.size() >= static_cast<uint64_t>(T) * idx_dim &&
                                  idx_k_norm_w.size() >= idx_dim && rope_dims > 0u &&
                                  rope_dims % 2u == 0u && rope_dims <= idx_dim,
                              "qsa_idx_compress_groups");
        !s.ok()) {
        return s;
    }
    const uint32_t num_groups = (tail_len + T) / block_size;
    if (group_start / block_size + num_groups > cache.max_blocks()) {
        return err_invalid_ops("qsa_idx_compress_groups exceeds max_blocks", "compressed_k");
    }
    if (num_groups > 0u) {
        auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(num_groups) * 128u, 128u);
        if (!plan.ok()) { return plan.status; }
        cmd << _qsa_compress(idx_raw_k, cache.raw_k_tail_view(qsa_layer), idx_k_norm_w,
                             cache.compressed_k_view(qsa_layer), T, tail_len, group_start,
                             block_size, idx_dim, rope_dims, rope_theta, eps,
                             conv == Qwen4NormConvention::one_plus_w ? 1u : 0u)
                   .dispatch(plan.value->threads_x, plan.value->threads_y);
    }
    // The tail rewrite is ordered AFTER the compress reads of the old tail.
    cmd << _qsa_tail(idx_raw_k, cache.raw_k_tail_view(qsa_layer), T, tail_len, block_size, idx_dim)
               .dispatch(32u, 1u);
    return Status::success();
}

Status Qwen4DslOps::qsa_idx_score_and_topk(compute::CommandList &cmd,
                                           compute::BufferView<float> idx_q,
                                           compute::BufferView<float> compressed_k,
                                           compute::BufferView<float> scores_scratch,
                                           compute::BufferView<int> selected_indices, uint32_t T,
                                           uint32_t pos0, uint32_t num_blocks,
                                           uint32_t block_size, uint32_t top_k_blocks,
                                           uint32_t idx_q_heads, uint32_t idx_head_dim,
                                           uint32_t row_stride) noexcept {
    const uint64_t max_selected =
        static_cast<uint64_t>(top_k_blocks) * block_size + block_size;
    // blocks_per_query: the scratch row width, an upper bound of every
    // num_complete(t) = (pos0 + t) / block_size.
    const uint32_t blocks_per_query =
        T > 0u ? static_cast<uint32_t>((static_cast<uint64_t>(pos0) + T - 1u) / block_size + 1u)
               : 0u;
    if (auto s = check_shapes(T > 0u && block_size > 0u && top_k_blocks > 0u &&
                                  top_k_blocks <= 512u && idx_q_heads > 0u && idx_q_heads <= 4u &&
                                  idx_head_dim > 0u &&
                                  idx_q.size() >=
                                      static_cast<uint64_t>(T) * idx_q_heads * idx_head_dim &&
                                  compressed_k.size() >=
                                      static_cast<uint64_t>(num_blocks) * idx_head_dim &&
                                  scores_scratch.size() >=
                                      static_cast<uint64_t>(T) * blocks_per_query &&
                                  row_stride == max_selected + 1u &&
                                  selected_indices.size() >= static_cast<uint64_t>(T) * row_stride,
                              "qsa_idx_score_and_topk");
        !s.ok()) {
        return s;
    }
    // The score scratch must cover every causally complete block.
    if (static_cast<uint64_t>(pos0) + T > static_cast<uint64_t>(num_blocks) * block_size +
                                              block_size) {
        return err_invalid_ops("qsa_idx_score_and_topk positions exceed the compressed cache",
                               "num_blocks");
    }
    {
        auto plan = qwen4_plan_warp_launch(static_cast<uint64_t>(T) * blocks_per_query);
        if (!plan.ok()) { return plan.status; }
        cmd << _qsa_score(idx_q, compressed_k, scores_scratch, T, pos0, block_size, idx_q_heads,
                          idx_head_dim, blocks_per_query, blocks_per_query)
                   .dispatch(plan.value->threads_x, plan.value->threads_y);
    }
    {
        auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(T) * 128u, 128u);
        if (!plan.ok()) { return plan.status; }
        cmd << _qsa_topk(scores_scratch, selected_indices, T, pos0, block_size, top_k_blocks,
                         blocks_per_query, static_cast<uint32_t>(max_selected))
                   .dispatch(plan.value->threads_x, plan.value->threads_y);
    }
    return Status::success();
}

Status Qwen4DslOps::qsa_sparse_attn(compute::CommandList &cmd, compute::BufferView<float> q,
                                    compute::BufferView<float> gate, Qwen4QsaCache &cache,
                                    uint32_t qsa_layer, compute::BufferView<int> selected_indices,
                                    compute::BufferView<float> out, uint32_t T, uint32_t q_heads,
                                    uint32_t kv_heads, uint32_t head_dim, uint32_t max_selected,
                                    uint32_t row_stride) noexcept {
    const uint64_t q_dim = static_cast<uint64_t>(q_heads) * head_dim;
    if (auto s = check_shapes(T > 0u && qsa_layer < cache.layer_count() && q_heads > 0u &&
                                  kv_heads > 0u && q_heads % kv_heads == 0u && head_dim > 0u &&
                                  head_dim % 32u == 0u && head_dim <= 256u &&
                                  row_stride == static_cast<uint64_t>(max_selected) + 1u &&
                                  q.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  gate.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  out.size() >= static_cast<uint64_t>(T) * q_dim &&
                                  selected_indices.size() >= static_cast<uint64_t>(T) * row_stride,
                              "qsa_sparse_attn");
        !s.ok()) {
        return s;
    }
    const uint32_t dtype_id = qwen4_kv_dtype_id(cache.kv_dtype());
    auto plan = qwen4_plan_warp_launch(static_cast<uint64_t>(T) * q_heads);
    if (!plan.ok()) { return plan.status; }
    const auto k_scale = dtype_id == 2u ? cache.k_scale_view(qsa_layer) : cache.k_view(qsa_layer);
    const auto v_scale = dtype_id == 2u ? cache.v_scale_view(qsa_layer) : cache.v_view(qsa_layer);
    cmd << _qsa_attn(q, gate, cache.k_view(qsa_layer), cache.v_view(qsa_layer), k_scale, v_scale,
                     selected_indices, out, T, q_heads, kv_heads, head_dim, cache.max_context(),
                     dtype_id, max_selected, row_stride)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::moe_router_topk(compute::CommandList &cmd, compute::BufferView<float> logits,
                                    compute::BufferView<uint32_t> indices,
                                    compute::BufferView<float> weights, uint32_t T, uint32_t E,
                                    uint32_t top_k) noexcept {
    if (auto s = check_shapes(T > 0u && E > 0u && E <= 1024u && top_k > 0u && top_k <= 32u &&
                                  top_k <= E && logits.size() >= static_cast<uint64_t>(T) * E &&
                                  indices.size() >= static_cast<uint64_t>(T) * top_k &&
                                  weights.size() >= static_cast<uint64_t>(T) * top_k,
                              "moe_router_topk");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_warp_launch(T);
    if (!plan.ok()) { return plan.status; }
    cmd << _router_topk(logits, indices, weights, T, E, top_k)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::moe_gather_tokens(compute::CommandList &cmd, compute::BufferView<float> x,
                                      compute::BufferView<uint32_t> token_perm,
                                      compute::BufferView<float> x_grouped, uint32_t assignments,
                                      uint32_t H) noexcept {
    if (auto s = check_shapes(assignments > 0u && H > 0u &&
                                  token_perm.size() >= assignments &&
                                  x_grouped.size() >= static_cast<uint64_t>(assignments) * H,
                              "moe_gather_tokens");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(assignments) * H, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _gather(x, token_perm, x_grouped, assignments, H, H)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::swiglu(compute::CommandList &cmd, compute::BufferView<float> gate_up,
                           compute::BufferView<float> out, uint32_t M, uint32_t I) noexcept {
    if (auto s = check_shapes(M > 0u && I > 0u &&
                                  gate_up.size() >= static_cast<uint64_t>(M) * 2u * I &&
                                  out.size() >= static_cast<uint64_t>(M) * I,
                              "swiglu");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(M) * I, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _swiglu(gate_up, out, M, I, I).dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::swiglu_split(compute::CommandList &cmd, compute::BufferView<float> gate,
                                 compute::BufferView<float> up, compute::BufferView<float> out,
                                 uint32_t M, uint32_t I) noexcept {
    if (auto s = check_shapes(M > 0u && I > 0u &&
                                  gate.size() >= static_cast<uint64_t>(M) * I &&
                                  up.size() >= static_cast<uint64_t>(M) * I &&
                                  out.size() >= static_cast<uint64_t>(M) * I,
                              "swiglu_split");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(M) * I, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _swiglu_split(gate, up, out, M, I, I)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::moe_scatter_to_slots(compute::CommandList &cmd,
                                         compute::BufferView<float> y_grouped,
                                         compute::BufferView<uint32_t> token_ids,
                                         compute::BufferView<uint32_t> slot_ids,
                                         compute::BufferView<float> slot_outs,
                                         uint32_t assignments, uint32_t H,
                                         uint32_t top_k) noexcept {
    if (auto s = check_shapes(assignments > 0u && H > 0u && top_k > 0u &&
                                  y_grouped.size() >= static_cast<uint64_t>(assignments) * H &&
                                  token_ids.size() >= assignments && slot_ids.size() >= assignments,
                              "moe_scatter_to_slots");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(assignments) * H, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _scatter(y_grouped, token_ids, slot_ids, slot_outs, assignments, H, top_k, H)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::moe_reduce_add_shared(compute::CommandList &cmd,
                                          compute::BufferView<float> slot_outs,
                                          compute::BufferView<float> weights,
                                          compute::BufferView<float> shared_out,
                                          compute::BufferView<float> shared_gate_logit,
                                          compute::BufferView<float> out, uint32_t T, uint32_t K,
                                          uint32_t H) noexcept {
    if (auto s = check_shapes(T > 0u && K > 0u && H > 0u &&
                                  slot_outs.size() >= static_cast<uint64_t>(T) * K * H &&
                                  weights.size() >= static_cast<uint64_t>(T) * K &&
                                  shared_out.size() >= static_cast<uint64_t>(T) * H &&
                                  shared_gate_logit.size() >= T &&
                                  out.size() >= static_cast<uint64_t>(T) * H,
                              "moe_reduce_add_shared");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(T) * H, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _reduce_shared(slot_outs, weights, shared_out, shared_gate_logit, out, T, K, H, H)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

Status Qwen4DslOps::argmax_f32(compute::CommandList &cmd, compute::BufferView<float> logits,
                               compute::BufferView<uint32_t> indices, uint32_t M,
                               uint32_t vocab) noexcept {
    if (auto s = check_shapes(M > 0u && vocab > 0u &&
                                  logits.size() >= static_cast<uint64_t>(M) * vocab &&
                                  indices.size() >= M,
                              "argmax_f32");
        !s.ok()) {
        return s;
    }
    auto plan = qwen4_plan_thread_launch(static_cast<uint64_t>(M) * 128u, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _argmax(logits, indices, M, vocab)
               .dispatch(plan.value->threads_x, plan.value->threads_y);
    return Status::success();
}

}// namespace luisa::qwen4
