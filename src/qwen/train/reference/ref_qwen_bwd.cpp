#include "train/reference/ref_qwen_bwd.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace luisa::qwen::train::ref {
namespace {

[[nodiscard]] Status invalid(const char *message) {
    return Status::error(StatusCode::invalid_argument, message);
}

[[nodiscard]] bool count3(uint64_t a, uint64_t b, uint64_t c, uint64_t &out) noexcept {
    return luisa::qwen::checked_mul(a, b, out) &&
           luisa::qwen::checked_mul(out, c, out);
}

template<typename T>
void zero_fill(luisa::vector<T> &out, uint64_t n) {
    out.assign(static_cast<size_t>(n), T{0});
}

template<typename T>
[[nodiscard]] bool prepare_accumulator(luisa::vector<T> &out, uint64_t n, bool accumulate) {
    if (accumulate) { return out.size() == n; }
    zero_fill(out, n);
    return true;
}

template<typename T>
[[nodiscard]] T sigmoid(T x) noexcept {
    if (x >= T{0}) {
        return T{1} / (T{1} + std::exp(-x));
    }
    const auto e = std::exp(x);
    return e / (T{1} + e);
}

template<typename T>
[[nodiscard]] T silu(T x) noexcept { return x * sigmoid(x); }

template<typename T>
[[nodiscard]] T silu_grad(T x) noexcept {
    const auto s = sigmoid(x);
    return s * (T{1} + x * (T{1} - s));
}

[[nodiscard]] bool visible(luisa::span<const int32_t> doc_ids, uint32_t a, uint32_t b) noexcept {
    return doc_ids.empty() || doc_ids[a] == doc_ids[b];
}

[[nodiscard]] Status validate_rope(uint32_t tokens, uint32_t heads, uint32_t head_dim,
                                   uint32_t rope_dim, double theta, uint64_t &n) {
    if (heads == 0u || head_dim == 0u) { return invalid("RoPE heads/head_dim must be nonzero"); }
    if ((rope_dim & 1u) != 0u || rope_dim > head_dim) {
        return invalid("rope_dim must be even and <= head_dim");
    }
    if (!(theta > 0.0)) { return invalid("RoPE theta must be positive"); }
    if (!count3(tokens, heads, head_dim, n)) { return invalid("RoPE element count overflows"); }
    return Status::success();
}

template<typename T>
[[nodiscard]] Status validate_recurrent(luisa::span<const T> q, luisa::span<const T> k,
                                        luisa::span<const T> v, luisa::span<const T> beta,
                                        luisa::span<const T> g, luisa::span<const T> initial_state,
                                        luisa::span<const int32_t> doc_ids,
                                        uint32_t tokens, uint32_t v_heads, uint32_t qk_heads,
                                        uint32_t head_dim, uint64_t &qn, uint64_t &vn,
                                        uint64_t &sn) {
    if (v_heads == 0u || qk_heads == 0u || head_dim == 0u || v_heads % qk_heads != 0u) {
        return invalid("GDN recurrence requires nonzero dims and v_heads%qk_heads==0");
    }
    if (!count3(tokens, qk_heads, head_dim, qn) ||
        !count3(tokens, v_heads, head_dim, vn) ||
        !count3(v_heads, head_dim, head_dim, sn)) {
        return invalid("GDN recurrence element count overflows");
    }
    if (q.size() != qn || k.size() != qn || v.size() != vn ||
        beta.size() != static_cast<uint64_t>(tokens) * v_heads ||
        g.size() != static_cast<uint64_t>(tokens) * v_heads || initial_state.size() != sn ||
        (!doc_ids.empty() && doc_ids.size() != tokens)) {
        return invalid("GDN recurrence input size mismatch");
    }
    return Status::success();
}

// Forward realization that also retains S_t for exact reverse-mode recurrence.
// states[t] is the state after token t-1; states[0] is initial_state.
template<typename T>
[[nodiscard]] Status recurrent_forward_save(luisa::span<const T> q, luisa::span<const T> k,
                                            luisa::span<const T> v, luisa::span<const T> beta,
                                            luisa::span<const T> g, luisa::span<const T> initial_state,
                                            luisa::span<const int32_t> doc_ids,
                                            uint32_t tokens, uint32_t v_heads, uint32_t qk_heads,
                                            uint32_t head_dim, luisa::vector<T> &out,
                                            luisa::vector<T> &final_state,
                                            luisa::vector<T> &states) {
    uint64_t qn = 0, vn = 0, sn = 0;
    if (auto s = validate_recurrent(q, k, v, beta, g, initial_state, doc_ids,
                                    tokens, v_heads, qk_heads, head_dim, qn, vn, sn); !s.ok()) {
        return s;
    }
    uint64_t saved_count = 0;
    if (!luisa::qwen::checked_mul(static_cast<uint64_t>(tokens) + 1u, sn, saved_count)) {
        return invalid("GDN recurrence saved-state count overflows");
    }
    zero_fill(out, vn);
    states.resize(static_cast<size_t>(saved_count));
    std::copy(initial_state.begin(), initial_state.end(), states.begin());
    for (uint32_t t = 0; t < tokens; ++t) {
        const auto prev_base = static_cast<uint64_t>(t) * sn;
        const auto curr_base = static_cast<uint64_t>(t + 1u) * sn;
        const bool reset = t > 0u && !doc_ids.empty() && doc_ids[t] != doc_ids[t - 1u];
        for (uint32_t h = 0; h < v_heads; ++h) {
            const uint32_t qkh = h % qk_heads;
            const auto th = static_cast<uint64_t>(t) * v_heads + h;
            const auto qk_row = (static_cast<uint64_t>(t) * qk_heads + qkh) * head_dim;
            const auto v_row = (static_cast<uint64_t>(t) * v_heads + h) * head_dim;
            const auto sb = static_cast<uint64_t>(h) * head_dim * head_dim;
            const T alpha = std::exp(g[th]);
            const T bt = beta[th];
            for (uint64_t i = 0; i < static_cast<uint64_t>(head_dim) * head_dim; ++i) {
                states[curr_base + sb + i] = reset ? T{0} : states[prev_base + sb + i] * alpha;
            }
            // S_dec is in the current slot. Each err[vi] depends only on the
            // corresponding column, which has not yet received its rank-one update.
            for (uint32_t vi = 0; vi < head_dim; ++vi) {
                T sk = 0;
                for (uint32_t ki = 0; ki < head_dim; ++ki) {
                    sk += states[curr_base + sb + static_cast<uint64_t>(ki) * head_dim + vi] * k[qk_row + ki];
                }
                const T err = v[v_row + vi] - sk;
                for (uint32_t ki = 0; ki < head_dim; ++ki) {
                    states[curr_base + sb + static_cast<uint64_t>(ki) * head_dim + vi] +=
                        bt * k[qk_row + ki] * err;
                }
            }
            for (uint32_t vi = 0; vi < head_dim; ++vi) {
                T value = 0;
                for (uint32_t ki = 0; ki < head_dim; ++ki) {
                    value += states[curr_base + sb + static_cast<uint64_t>(ki) * head_dim + vi] * q[qk_row + ki];
                }
                out[v_row + vi] = value;
            }
        }
    }
    final_state.assign(states.begin() + static_cast<ptrdiff_t>(static_cast<uint64_t>(tokens) * sn),
                       states.end());
    return Status::success();
}

template<typename T>
[[nodiscard]] Status validate_adamw(luisa::span<const T> weight, luisa::span<const T> grad,
                                    uint64_t step, const RefAdamWConfig<T> &cfg,
                                    T clip_scale) {
    if (weight.size() != grad.size()) { return invalid("AdamW weight/gradient size mismatch"); }
    if (step == 0u) { return invalid("AdamW step is one-based"); }
    if (cfg.lr < T{0} || cfg.beta1 < T{0} || cfg.beta1 >= T{1} ||
        cfg.beta2 < T{0} || cfg.beta2 >= T{1} || cfg.eps <= T{0} ||
        cfg.weight_decay < T{0} || clip_scale < T{0}) {
        return invalid("AdamW configuration is invalid");
    }
    return Status::success();
}

}// namespace

template<typename T>
Status ref_gemm_fwd(luisa::span<const T> x, luisa::span<const T> w,
                    luisa::span<const T> residual, bool has_residual,
                    uint32_t m, uint32_t n, uint32_t k, luisa::vector<T> &y) {
    if (n == 0u || k == 0u) { return invalid("GEMM N/K must be nonzero"); }
    const auto xn = static_cast<uint64_t>(m) * k;
    const auto wn = static_cast<uint64_t>(n) * k;
    const auto yn = static_cast<uint64_t>(m) * n;
    if (x.size() != xn || w.size() != wn || (has_residual && residual.size() != yn)) {
        return invalid("GEMM input size mismatch");
    }
    y.resize(static_cast<size_t>(yn));
    for (uint32_t mi = 0; mi < m; ++mi) {
        for (uint32_t ni = 0; ni < n; ++ni) {
            T acc = 0;
            for (uint32_t ki = 0; ki < k; ++ki) {
                acc += x[static_cast<uint64_t>(mi) * k + ki] * w[static_cast<uint64_t>(ni) * k + ki];
            }
            if (has_residual) { acc += residual[static_cast<uint64_t>(mi) * n + ni]; }
            y[static_cast<uint64_t>(mi) * n + ni] = acc;
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gemm_bwd(luisa::span<const T> x, luisa::span<const T> w,
                    luisa::span<const T> dy, bool has_residual,
                    uint32_t m, uint32_t n, uint32_t k, bool accumulate_dw,
                    luisa::vector<T> &dx, luisa::vector<T> &dw,
                    luisa::vector<T> &d_residual) {
    if (n == 0u || k == 0u) { return invalid("GEMM N/K must be nonzero"); }
    const auto xn = static_cast<uint64_t>(m) * k;
    const auto wn = static_cast<uint64_t>(n) * k;
    const auto yn = static_cast<uint64_t>(m) * n;
    if (x.size() != xn || w.size() != wn || dy.size() != yn ||
        !prepare_accumulator(dw, wn, accumulate_dw)) {
        return invalid("GEMM backward input/accumulator size mismatch");
    }
    zero_fill(dx, xn);
    if (has_residual) {
        d_residual.assign(dy.begin(), dy.end());
    } else {
        d_residual.clear();
    }
    for (uint32_t mi = 0; mi < m; ++mi) {
        for (uint32_t ni = 0; ni < n; ++ni) {
            const T g = dy[static_cast<uint64_t>(mi) * n + ni];
            for (uint32_t ki = 0; ki < k; ++ki) {
                dx[static_cast<uint64_t>(mi) * k + ki] += g * w[static_cast<uint64_t>(ni) * k + ki];
                dw[static_cast<uint64_t>(ni) * k + ki] += g * x[static_cast<uint64_t>(mi) * k + ki];
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_rmsnorm_fwd(luisa::span<const T> x, luisa::span<const T> w,
                       luisa::span<const T> residual, bool has_residual,
                       uint32_t rows, uint32_t dim, T eps,
                       luisa::vector<T> &y, luisa::vector<T> &sum_out) {
    if (dim == 0u || !(eps > T{0})) { return invalid("RMSNorm dim/eps must be positive"); }
    const auto n = static_cast<uint64_t>(rows) * dim;
    if (x.size() != n || w.size() != dim || (has_residual && residual.size() != n)) {
        return invalid("RMSNorm input size mismatch");
    }
    y.resize(static_cast<size_t>(n));
    if (has_residual) { sum_out.resize(static_cast<size_t>(n)); } else { sum_out.clear(); }
    for (uint32_t r = 0; r < rows; ++r) {
        const auto base = static_cast<uint64_t>(r) * dim;
        T ss = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const T value = has_residual ? x[base + d] + residual[base + d] : x[base + d];
            if (has_residual) { sum_out[base + d] = value; }
            ss += value * value;
        }
        const T rstd = T{1} / std::sqrt(ss / static_cast<T>(dim) + eps);
        for (uint32_t d = 0; d < dim; ++d) {
            const T value = has_residual ? sum_out[base + d] : x[base + d];
            y[base + d] = value * rstd * w[d];
        }
    }
    return Status::success();
}

template<typename T>
Status ref_rmsnorm_bwd(luisa::span<const T> x, luisa::span<const T> w,
                       luisa::span<const T> residual, luisa::span<const T> dy,
                       luisa::span<const T> d_sum_out, bool has_residual,
                       uint32_t rows, uint32_t dim, T eps, bool accumulate_dw,
                       luisa::vector<T> &dx, luisa::vector<T> &d_residual,
                       luisa::vector<T> &dw) {
    if (dim == 0u || !(eps > T{0})) { return invalid("RMSNorm dim/eps must be positive"); }
    const auto n = static_cast<uint64_t>(rows) * dim;
    if (x.size() != n || w.size() != dim || dy.size() != n ||
        (has_residual && residual.size() != n) ||
        (!d_sum_out.empty() && d_sum_out.size() != n) ||
        !prepare_accumulator(dw, dim, accumulate_dw)) {
        return invalid("RMSNorm backward input/accumulator size mismatch");
    }
    zero_fill(dx, n);
    if (has_residual) { zero_fill(d_residual, n); } else { d_residual.clear(); }
    for (uint32_t r = 0; r < rows; ++r) {
        const auto base = static_cast<uint64_t>(r) * dim;
        T ss = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const T value = has_residual ? x[base + d] + residual[base + d] : x[base + d];
            ss += value * value;
        }
        const T rstd = T{1} / std::sqrt(ss / static_cast<T>(dim) + eps);
        T dot = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const T value = has_residual ? x[base + d] + residual[base + d] : x[base + d];
            dot += dy[base + d] * w[d] * value;
        }
        const T c = dot / static_cast<T>(dim) * rstd * rstd;
        for (uint32_t d = 0; d < dim; ++d) {
            const T value = has_residual ? x[base + d] + residual[base + d] : x[base + d];
            const T external = d_sum_out.empty() ? T{0} : d_sum_out[base + d];
            const T grad = rstd * (dy[base + d] * w[d] - value * c) + external;
            dx[base + d] = grad;
            if (has_residual) { d_residual[base + d] = grad; }
            dw[d] += dy[base + d] * value * rstd;
        }
    }
    return Status::success();
}

template<typename T>
Status ref_rope_partial_fwd(luisa::span<const T> x, luisa::span<const int32_t> positions,
                            uint32_t tokens, uint32_t heads, uint32_t head_dim,
                            uint32_t rope_dim, T theta, luisa::vector<T> &out) {
    uint64_t n = 0;
    if (auto s = validate_rope(tokens, heads, head_dim, rope_dim, theta, n); !s.ok()) { return s; }
    if (x.size() != n || positions.size() != tokens) { return invalid("RoPE input size mismatch"); }
    out.resize(static_cast<size_t>(n));
    const uint32_t half = rope_dim / 2u;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < heads; ++h) {
            const auto base = (static_cast<uint64_t>(t) * heads + h) * head_dim;
            std::copy_n(x.begin() + static_cast<ptrdiff_t>(base), head_dim,
                        out.begin() + static_cast<ptrdiff_t>(base));
            for (uint32_t p = 0; p < half; ++p) {
                const T freq = std::pow(theta, -static_cast<T>(2u * p) / static_cast<T>(rope_dim));
                const T angle = static_cast<T>(positions[t]) * freq;
                const T c = std::cos(angle), s = std::sin(angle);
                const T x0 = x[base + p], x1 = x[base + p + half];
                out[base + p] = x0 * c - x1 * s;
                out[base + p + half] = x0 * s + x1 * c;
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_rope_partial_bwd(luisa::span<const T> dy, luisa::span<const int32_t> positions,
                            uint32_t tokens, uint32_t heads, uint32_t head_dim,
                            uint32_t rope_dim, T theta, luisa::vector<T> &dx) {
    uint64_t n = 0;
    if (auto s = validate_rope(tokens, heads, head_dim, rope_dim, theta, n); !s.ok()) { return s; }
    if (dy.size() != n || positions.size() != tokens) { return invalid("RoPE backward size mismatch"); }
    dx.resize(static_cast<size_t>(n));
    const uint32_t half = rope_dim / 2u;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < heads; ++h) {
            const auto base = (static_cast<uint64_t>(t) * heads + h) * head_dim;
            std::copy_n(dy.begin() + static_cast<ptrdiff_t>(base), head_dim,
                        dx.begin() + static_cast<ptrdiff_t>(base));
            for (uint32_t p = 0; p < half; ++p) {
                const T freq = std::pow(theta, -static_cast<T>(2u * p) / static_cast<T>(rope_dim));
                const T angle = static_cast<T>(positions[t]) * freq;
                const T c = std::cos(angle), s = std::sin(angle);
                const T y0 = dy[base + p], y1 = dy[base + p + half];
                dx[base + p] = y0 * c + y1 * s;
                dx[base + p + half] = -y0 * s + y1 * c;
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_attn_prepare_fwd(luisa::span<const T> q_proj, luisa::span<const T> k_proj,
                            luisa::span<const T> q_norm_w, luisa::span<const T> k_norm_w,
                            luisa::span<const int32_t> positions,
                            uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                            uint32_t head_dim, uint32_t rope_dim, T theta, T eps,
                            luisa::vector<T> &q, luisa::vector<T> &k,
                            luisa::vector<T> &gate) {
    uint64_t qn = 0;
    if (auto s = validate_rope(tokens, q_heads, head_dim, rope_dim, theta, qn); !s.ok()) { return s; }
    if (kv_heads == 0u || !(eps > T{0})) { return invalid("attention prepare KV heads/eps invalid"); }
    uint64_t kn = 0;
    if (!count3(tokens, kv_heads, head_dim, kn)) { return invalid("attention prepare K count overflows"); }
    const auto qpn = static_cast<uint64_t>(tokens) * q_heads * 2u * head_dim;
    if (q_proj.size() != qpn || k_proj.size() != kn || q_norm_w.size() != head_dim ||
        k_norm_w.size() != head_dim || positions.size() != tokens) {
        return invalid("attention prepare input size mismatch");
    }
    q.resize(static_cast<size_t>(qn));
    gate.resize(static_cast<size_t>(qn));
    k.resize(static_cast<size_t>(kn));
    const uint32_t half = rope_dim / 2u;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < q_heads + kv_heads; ++h) {
            const bool is_q = h < q_heads;
            const uint32_t local_h = is_q ? h : h - q_heads;
            const uint32_t heads = is_q ? q_heads : kv_heads;
            const auto raw = (static_cast<uint64_t>(t) * heads + local_h) * (is_q ? 2u * head_dim : head_dim);
            const auto dst = (static_cast<uint64_t>(t) * heads + local_h) * head_dim;
            const auto &src = is_q ? q_proj : k_proj;
            const auto &nw = is_q ? q_norm_w : k_norm_w;
            auto &output = is_q ? q : k;
            T ss = 0;
            for (uint32_t d = 0; d < head_dim; ++d) { ss += src[raw + d] * src[raw + d]; }
            const T inv = T{1} / std::sqrt(ss / static_cast<T>(head_dim) + eps);
            for (uint32_t d = 0; d < head_dim; ++d) { output[dst + d] = src[raw + d] * inv * nw[d]; }
            for (uint32_t p = 0; p < half; ++p) {
                const T freq = std::pow(theta, -static_cast<T>(2u * p) / static_cast<T>(rope_dim));
                const T angle = static_cast<T>(positions[t]) * freq;
                const T c = std::cos(angle), s = std::sin(angle);
                const T x0 = src[raw + p] * inv * nw[p];
                const T x1 = src[raw + p + half] * inv * nw[p + half];
                output[dst + p] = x0 * c - x1 * s;
                output[dst + p + half] = x0 * s + x1 * c;
            }
            if (is_q) {
                for (uint32_t d = 0; d < head_dim; ++d) { gate[dst + d] = q_proj[raw + head_dim + d]; }
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_attn_prepare_bwd(luisa::span<const T> q_proj, luisa::span<const T> k_proj,
                            luisa::span<const T> q_norm_w, luisa::span<const T> k_norm_w,
                            luisa::span<const int32_t> positions,
                            luisa::span<const T> dq, luisa::span<const T> dk,
                            luisa::span<const T> dgate,
                            uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                            uint32_t head_dim, uint32_t rope_dim, T theta, T eps,
                            bool accumulate_norm_w,
                            luisa::vector<T> &dq_proj, luisa::vector<T> &dk_proj,
                            luisa::vector<T> &dq_norm_w, luisa::vector<T> &dk_norm_w) {
    uint64_t qn = 0;
    if (auto s = validate_rope(tokens, q_heads, head_dim, rope_dim, theta, qn); !s.ok()) { return s; }
    if (kv_heads == 0u || !(eps > T{0})) { return invalid("attention prepare KV heads/eps invalid"); }
    uint64_t kn = 0;
    if (!count3(tokens, kv_heads, head_dim, kn)) { return invalid("attention prepare K count overflows"); }
    const auto qpn = static_cast<uint64_t>(tokens) * q_heads * 2u * head_dim;
    if (q_proj.size() != qpn || k_proj.size() != kn || q_norm_w.size() != head_dim ||
        k_norm_w.size() != head_dim || positions.size() != tokens || dq.size() != qn ||
        dk.size() != kn || dgate.size() != qn ||
        !prepare_accumulator(dq_norm_w, head_dim, accumulate_norm_w) ||
        !prepare_accumulator(dk_norm_w, head_dim, accumulate_norm_w)) {
        return invalid("attention prepare backward input/accumulator size mismatch");
    }
    zero_fill(dq_proj, qpn);
    zero_fill(dk_proj, kn);
    const uint32_t half = rope_dim / 2u;
    luisa::vector<T> dn(head_dim);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < q_heads + kv_heads; ++h) {
            const bool is_q = h < q_heads;
            const uint32_t local_h = is_q ? h : h - q_heads;
            const uint32_t heads = is_q ? q_heads : kv_heads;
            const auto raw = (static_cast<uint64_t>(t) * heads + local_h) * (is_q ? 2u * head_dim : head_dim);
            const auto dst = (static_cast<uint64_t>(t) * heads + local_h) * head_dim;
            const auto &src = is_q ? q_proj : k_proj;
            const auto &nw = is_q ? q_norm_w : k_norm_w;
            const auto &dout = is_q ? dq : dk;
            auto &draw = is_q ? dq_proj : dk_proj;
            auto &dnw = is_q ? dq_norm_w : dk_norm_w;
            std::copy_n(dout.begin() + static_cast<ptrdiff_t>(dst), head_dim, dn.begin());
            for (uint32_t p = 0; p < half; ++p) {
                const T freq = std::pow(theta, -static_cast<T>(2u * p) / static_cast<T>(rope_dim));
                const T angle = static_cast<T>(positions[t]) * freq;
                const T c = std::cos(angle), s = std::sin(angle);
                const T y0 = dout[dst + p], y1 = dout[dst + p + half];
                dn[p] = y0 * c + y1 * s;
                dn[p + half] = -y0 * s + y1 * c;
            }
            T ss = 0;
            for (uint32_t d = 0; d < head_dim; ++d) { ss += src[raw + d] * src[raw + d]; }
            const T inv = T{1} / std::sqrt(ss / static_cast<T>(head_dim) + eps);
            T dot = 0;
            for (uint32_t d = 0; d < head_dim; ++d) { dot += dn[d] * nw[d] * src[raw + d]; }
            const T c = dot / static_cast<T>(head_dim) * inv * inv;
            for (uint32_t d = 0; d < head_dim; ++d) {
                draw[raw + d] = inv * (dn[d] * nw[d] - src[raw + d] * c);
                dnw[d] += dn[d] * src[raw + d] * inv;
            }
            if (is_q) {
                for (uint32_t d = 0; d < head_dim; ++d) { dq_proj[raw + head_dim + d] = dgate[dst + d]; }
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_attn_gated_fwd(luisa::span<const T> q, luisa::span<const T> k,
                          luisa::span<const T> v, luisa::span<const T> gate,
                          luisa::span<const int32_t> doc_ids,
                          uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                          uint32_t head_dim, T scale,
                          luisa::vector<T> &out, luisa::vector<T> &o_raw,
                          luisa::vector<T> &lse) {
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u) {
        return invalid("attention GQA geometry is invalid");
    }
    uint64_t qn = 0, kvn = 0;
    if (!count3(tokens, q_heads, head_dim, qn) || !count3(tokens, kv_heads, head_dim, kvn)) {
        return invalid("attention element count overflows");
    }
    if (q.size() != qn || gate.size() != qn || k.size() != kvn || v.size() != kvn ||
        (!doc_ids.empty() && doc_ids.size() != tokens)) {
        return invalid("attention input size mismatch");
    }
    zero_fill(out, qn);
    zero_fill(o_raw, qn);
    lse.resize(static_cast<size_t>(static_cast<uint64_t>(tokens) * q_heads));
    luisa::vector<T> scores(tokens);
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t h = 0; h < q_heads; ++h) {
            const uint32_t kvh = h / (q_heads / kv_heads);
            const auto qi = (static_cast<uint64_t>(i) * q_heads + h) * head_dim;
            T max_score = -std::numeric_limits<T>::infinity();
            for (uint32_t j = 0; j <= i; ++j) {
                if (!visible(doc_ids, i, j)) { continue; }
                const auto kj = (static_cast<uint64_t>(j) * kv_heads + kvh) * head_dim;
                T score = 0;
                for (uint32_t d = 0; d < head_dim; ++d) { score += q[qi + d] * k[kj + d]; }
                score *= scale;
                scores[j] = score;
                max_score = std::max(max_score, score);
            }
            T sum = 0;
            for (uint32_t j = 0; j <= i; ++j) {
                if (visible(doc_ids, i, j)) { sum += std::exp(scores[j] - max_score); }
            }
            const T row_lse = max_score + std::log(sum);
            lse[static_cast<uint64_t>(i) * q_heads + h] = row_lse;
            for (uint32_t d = 0; d < head_dim; ++d) {
                T value = 0;
                for (uint32_t j = 0; j <= i; ++j) {
                    if (!visible(doc_ids, i, j)) { continue; }
                    const auto vj = (static_cast<uint64_t>(j) * kv_heads + kvh) * head_dim;
                    value += std::exp(scores[j] - row_lse) * v[vj + d];
                }
                o_raw[qi + d] = value;
                out[qi + d] = value * sigmoid(gate[qi + d]);
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_attn_gated_bwd(luisa::span<const T> q, luisa::span<const T> k,
                          luisa::span<const T> v, luisa::span<const T> gate,
                          luisa::span<const T> o_raw, luisa::span<const T> lse,
                          luisa::span<const int32_t> doc_ids, luisa::span<const T> dout,
                          uint32_t tokens, uint32_t q_heads, uint32_t kv_heads,
                          uint32_t head_dim, T scale,
                          luisa::vector<T> &dq, luisa::vector<T> &dk,
                          luisa::vector<T> &dv, luisa::vector<T> &dgate) {
    if (q_heads == 0u || kv_heads == 0u || head_dim == 0u || q_heads % kv_heads != 0u) {
        return invalid("attention GQA geometry is invalid");
    }
    uint64_t qn = 0, kvn = 0;
    if (!count3(tokens, q_heads, head_dim, qn) || !count3(tokens, kv_heads, head_dim, kvn)) {
        return invalid("attention element count overflows");
    }
    if (q.size() != qn || gate.size() != qn || o_raw.size() != qn || dout.size() != qn ||
        k.size() != kvn || v.size() != kvn || lse.size() != static_cast<uint64_t>(tokens) * q_heads ||
        (!doc_ids.empty() && doc_ids.size() != tokens)) {
        return invalid("attention backward input size mismatch");
    }
    zero_fill(dq, qn);
    zero_fill(dk, kvn);
    zero_fill(dv, kvn);
    dgate.resize(static_cast<size_t>(qn));
    luisa::vector<T> dor(static_cast<size_t>(qn));
    luisa::vector<T> row_d(static_cast<size_t>(static_cast<uint64_t>(tokens) * q_heads), T{0});
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t h = 0; h < q_heads; ++h) {
            const auto qi = (static_cast<uint64_t>(i) * q_heads + h) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                const T s = sigmoid(gate[qi + d]);
                dor[qi + d] = dout[qi + d] * s;
                dgate[qi + d] = dout[qi + d] * o_raw[qi + d] * s * (T{1} - s);
                row_d[static_cast<uint64_t>(i) * q_heads + h] += dor[qi + d] * o_raw[qi + d];
            }
        }
    }
    for (uint32_t i = 0; i < tokens; ++i) {
        for (uint32_t h = 0; h < q_heads; ++h) {
            const uint32_t kvh = h / (q_heads / kv_heads);
            const auto qi = (static_cast<uint64_t>(i) * q_heads + h) * head_dim;
            const T d_i = row_d[static_cast<uint64_t>(i) * q_heads + h];
            const T row_lse = lse[static_cast<uint64_t>(i) * q_heads + h];
            for (uint32_t j = 0; j <= i; ++j) {
                if (!visible(doc_ids, i, j)) { continue; }
                const auto kj = (static_cast<uint64_t>(j) * kv_heads + kvh) * head_dim;
                T score = 0, dp = 0;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    score += q[qi + d] * k[kj + d];
                    dp += dor[qi + d] * v[kj + d];
                }
                const T p = std::exp(score * scale - row_lse);
                const T ds = scale * p * (dp - d_i);
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dq[qi + d] += ds * k[kj + d];
                    dk[kj + d] += ds * q[qi + d];
                    dv[kj + d] += p * dor[qi + d];
                }
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gdn_conv1d_fwd(luisa::span<const T> src, luisa::span<const T> weight,
                          luisa::span<const int32_t> doc_ids,
                          uint32_t tokens, uint32_t channels, uint32_t kernel_size,
                          luisa::vector<T> &out, luisa::vector<T> &u) {
    if (channels == 0u || kernel_size == 0u) { return invalid("GDN conv channels/K must be nonzero"); }
    const auto n = static_cast<uint64_t>(tokens) * channels;
    if (src.size() != n || weight.size() != static_cast<uint64_t>(channels) * kernel_size ||
        (!doc_ids.empty() && doc_ids.size() != tokens)) {
        return invalid("GDN conv input size mismatch");
    }
    out.resize(static_cast<size_t>(n));
    u.resize(static_cast<size_t>(n));
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t c = 0; c < channels; ++c) {
            T acc = 0;
            for (uint32_t j = 0; j < kernel_size; ++j) {
                const int64_t s = static_cast<int64_t>(t) - static_cast<int64_t>(kernel_size - 1u) + j;
                if (s < 0 || !visible(doc_ids, static_cast<uint32_t>(s), t)) { continue; }
                acc += src[static_cast<uint64_t>(s) * channels + c] * weight[static_cast<uint64_t>(c) * kernel_size + j];
            }
            u[static_cast<uint64_t>(t) * channels + c] = acc;
            out[static_cast<uint64_t>(t) * channels + c] = silu(acc);
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gdn_conv1d_bwd(luisa::span<const T> src, luisa::span<const T> weight,
                          luisa::span<const T> u, luisa::span<const int32_t> doc_ids,
                          luisa::span<const T> dy,
                          uint32_t tokens, uint32_t channels, uint32_t kernel_size,
                          bool accumulate_dw, luisa::vector<T> &dsrc,
                          luisa::vector<T> &dw) {
    if (channels == 0u || kernel_size == 0u) { return invalid("GDN conv channels/K must be nonzero"); }
    const auto n = static_cast<uint64_t>(tokens) * channels;
    const auto wn = static_cast<uint64_t>(channels) * kernel_size;
    if (src.size() != n || weight.size() != wn || u.size() != n || dy.size() != n ||
        (!doc_ids.empty() && doc_ids.size() != tokens) || !prepare_accumulator(dw, wn, accumulate_dw)) {
        return invalid("GDN conv backward input/accumulator size mismatch");
    }
    zero_fill(dsrc, n);
    luisa::vector<T> du(static_cast<size_t>(n));
    for (uint64_t i = 0; i < n; ++i) { du[i] = dy[i] * silu_grad(u[i]); }
    // Scatter each valid output tap to its source. This is algebraically the
    // specified future-tap sum and naturally accumulates all channel/tap uses.
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t c = 0; c < channels; ++c) {
            const T grad = du[static_cast<uint64_t>(t) * channels + c];
            for (uint32_t j = 0; j < kernel_size; ++j) {
                const int64_t s = static_cast<int64_t>(t) - static_cast<int64_t>(kernel_size - 1u) + j;
                if (s < 0 || !visible(doc_ids, static_cast<uint32_t>(s), t)) { continue; }
                const auto src_index = static_cast<uint64_t>(s) * channels + c;
                const auto w_index = static_cast<uint64_t>(c) * kernel_size + j;
                dsrc[src_index] += grad * weight[w_index];
                dw[w_index] += grad * src[src_index];
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gdn_gates_fwd(luisa::span<const T> a, luisa::span<const T> b,
                         luisa::span<const T> a_log, luisa::span<const T> dt_bias,
                         uint32_t tokens, uint32_t heads, T softplus_threshold,
                         luisa::vector<T> &beta, luisa::vector<T> &g) {
    if (heads == 0u) { return invalid("GDN gates heads must be nonzero"); }
    const auto n = static_cast<uint64_t>(tokens) * heads;
    if (a.size() != n || b.size() != n || a_log.size() != heads || dt_bias.size() != heads) {
        return invalid("GDN gates input size mismatch");
    }
    beta.resize(static_cast<size_t>(n));
    g.resize(static_cast<size_t>(n));
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < heads; ++h) {
            const auto i = static_cast<uint64_t>(t) * heads + h;
            const T av = a[i] + dt_bias[h];
            const T sp = av > softplus_threshold ? av : std::log1p(std::exp(av));
            beta[i] = sigmoid(b[i]);
            g[i] = -std::exp(a_log[h]) * sp;
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gdn_gates_bwd(luisa::span<const T> a, luisa::span<const T> b,
                         luisa::span<const T> a_log, luisa::span<const T> dt_bias,
                         luisa::span<const T> d_beta, luisa::span<const T> d_g,
                         uint32_t tokens, uint32_t heads, T softplus_threshold,
                         luisa::vector<T> &da, luisa::vector<T> &db,
                         luisa::vector<T> &da_log, luisa::vector<T> &d_dt_bias) {
    if (heads == 0u) { return invalid("GDN gates heads must be nonzero"); }
    const auto n = static_cast<uint64_t>(tokens) * heads;
    if (a.size() != n || b.size() != n || d_beta.size() != n || d_g.size() != n ||
        a_log.size() != heads || dt_bias.size() != heads) {
        return invalid("GDN gates backward input size mismatch");
    }
    da.resize(static_cast<size_t>(n));
    db.resize(static_cast<size_t>(n));
    zero_fill(da_log, heads);
    zero_fill(d_dt_bias, heads);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < heads; ++h) {
            const auto i = static_cast<uint64_t>(t) * heads + h;
            const T av = a[i] + dt_bias[h];
            const T sp = av > softplus_threshold ? av : std::log1p(std::exp(av));
            const T ssm_a = -std::exp(a_log[h]);
            const T beta = sigmoid(b[i]);
            db[i] = d_beta[i] * beta * (T{1} - beta);
            const T sig_av = av > softplus_threshold ? T{1} : sigmoid(av);
            da[i] = d_g[i] * ssm_a * sig_av;
            d_dt_bias[h] += da[i];
            da_log[h] += d_g[i] * ssm_a * sp;
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gdn_qk_norm_fwd(luisa::span<const T> conv_out,
                           uint32_t tokens, uint32_t qk_heads, uint32_t head_dim,
                           uint32_t v_channels, T eps, T q_scale,
                           luisa::vector<T> &q, luisa::vector<T> &k) {
    if (qk_heads == 0u || head_dim == 0u || !(eps > T{0})) {
        return invalid("GDN QK norm geometry/eps is invalid");
    }
    uint64_t stride = 0, n = 0;
    if (!count3(2u, qk_heads, head_dim, stride) ||
        !luisa::qwen::checked_add(stride, static_cast<uint64_t>(v_channels), stride) ||
        !count3(tokens, qk_heads, head_dim, n)) {
        return invalid("GDN QK norm element count overflows");
    }
    if (conv_out.size() != static_cast<uint64_t>(tokens) * stride) {
        return invalid("GDN QK norm conv_out size mismatch");
    }
    q.resize(static_cast<size_t>(n));
    k.resize(static_cast<size_t>(n));
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < qk_heads; ++h) {
            const auto qs = static_cast<uint64_t>(t) * stride + static_cast<uint64_t>(h) * head_dim;
            const auto ks = qs + static_cast<uint64_t>(qk_heads) * head_dim;
            const auto dst = (static_cast<uint64_t>(t) * qk_heads + h) * head_dim;
            T qss = 0, kss = 0;
            for (uint32_t d = 0; d < head_dim; ++d) {
                qss += conv_out[qs + d] * conv_out[qs + d];
                kss += conv_out[ks + d] * conv_out[ks + d];
            }
            const T qi = T{1} / std::sqrt(qss + eps);
            const T ki = T{1} / std::sqrt(kss + eps);
            for (uint32_t d = 0; d < head_dim; ++d) {
                q[dst + d] = conv_out[qs + d] * qi * q_scale;
                k[dst + d] = conv_out[ks + d] * ki;
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gdn_qk_norm_bwd(luisa::span<const T> conv_out,
                           luisa::span<const T> dq, luisa::span<const T> dk,
                           luisa::span<const T> d_v,
                           uint32_t tokens, uint32_t qk_heads, uint32_t head_dim,
                           uint32_t v_channels, T eps, T q_scale,
                           luisa::vector<T> &d_conv_out) {
    if (qk_heads == 0u || head_dim == 0u || !(eps > T{0})) {
        return invalid("GDN QK norm geometry/eps is invalid");
    }
    uint64_t stride = 0, n = 0;
    if (!count3(2u, qk_heads, head_dim, stride) ||
        !luisa::qwen::checked_add(stride, static_cast<uint64_t>(v_channels), stride) ||
        !count3(tokens, qk_heads, head_dim, n)) {
        return invalid("GDN QK norm element count overflows");
    }
    const auto vn = static_cast<uint64_t>(tokens) * v_channels;
    if (conv_out.size() != static_cast<uint64_t>(tokens) * stride || dq.size() != n ||
        dk.size() != n || (!d_v.empty() && d_v.size() != vn)) {
        return invalid("GDN QK norm backward input size mismatch");
    }
    zero_fill(d_conv_out, static_cast<uint64_t>(tokens) * stride);
    if (!d_v.empty()) {
        for (uint32_t t = 0; t < tokens; ++t) {
            const auto dst = static_cast<uint64_t>(t) * stride + 2u * qk_heads * head_dim;
            const auto src = static_cast<uint64_t>(t) * v_channels;
            std::copy_n(d_v.begin() + static_cast<ptrdiff_t>(src), v_channels,
                        d_conv_out.begin() + static_cast<ptrdiff_t>(dst));
        }
    }
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < qk_heads; ++h) {
            const auto qs = static_cast<uint64_t>(t) * stride + static_cast<uint64_t>(h) * head_dim;
            const auto ks = qs + static_cast<uint64_t>(qk_heads) * head_dim;
            const auto dst = (static_cast<uint64_t>(t) * qk_heads + h) * head_dim;
            T qss = 0, kss = 0, qdot = 0, kdot = 0;
            for (uint32_t d = 0; d < head_dim; ++d) {
                qss += conv_out[qs + d] * conv_out[qs + d];
                kss += conv_out[ks + d] * conv_out[ks + d];
                qdot += dq[dst + d] * conv_out[qs + d];
                kdot += dk[dst + d] * conv_out[ks + d];
            }
            const T qi = T{1} / std::sqrt(qss + eps);
            const T ki = T{1} / std::sqrt(kss + eps);
            for (uint32_t d = 0; d < head_dim; ++d) {
                d_conv_out[qs + d] = q_scale * qi * (dq[dst + d] - conv_out[qs + d] * qdot * qi * qi);
                d_conv_out[ks + d] = ki * (dk[dst + d] - conv_out[ks + d] * kdot * ki * ki);
            }
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gdn_recurrent_fwd(luisa::span<const T> q, luisa::span<const T> k,
                             luisa::span<const T> v, luisa::span<const T> beta,
                             luisa::span<const T> g, luisa::span<const T> initial_state,
                             luisa::span<const int32_t> doc_ids,
                             uint32_t tokens, uint32_t v_heads, uint32_t qk_heads,
                             uint32_t head_dim, luisa::vector<T> &out,
                             luisa::vector<T> &final_state) {
    luisa::vector<T> states;
    return recurrent_forward_save(q, k, v, beta, g, initial_state, doc_ids,
                                  tokens, v_heads, qk_heads, head_dim, out, final_state, states);
}

template<typename T>
Status ref_gdn_recurrent_bwd(luisa::span<const T> q, luisa::span<const T> k,
                             luisa::span<const T> v, luisa::span<const T> beta,
                             luisa::span<const T> g, luisa::span<const T> initial_state,
                             luisa::span<const int32_t> doc_ids, luisa::span<const T> dout,
                             uint32_t tokens, uint32_t v_heads, uint32_t qk_heads,
                             uint32_t head_dim, luisa::vector<T> &dq,
                             luisa::vector<T> &dk, luisa::vector<T> &dv,
                             luisa::vector<T> &dbeta, luisa::vector<T> &dg,
                             luisa::vector<T> &d_initial_state) {
    uint64_t qn = 0, vn = 0, sn = 0;
    if (auto s = validate_recurrent(q, k, v, beta, g, initial_state, doc_ids,
                                    tokens, v_heads, qk_heads, head_dim, qn, vn, sn); !s.ok()) {
        return s;
    }
    if (dout.size() != vn) { return invalid("GDN recurrence dout size mismatch"); }
    luisa::vector<T> ignored_out, final_state, states;
    if (auto s = recurrent_forward_save(q, k, v, beta, g, initial_state, doc_ids,
                                        tokens, v_heads, qk_heads, head_dim,
                                        ignored_out, final_state, states); !s.ok()) {
        return s;
    }
    zero_fill(dq, qn);
    zero_fill(dk, qn);
    zero_fill(dv, vn);
    zero_fill(dbeta, static_cast<uint64_t>(tokens) * v_heads);
    zero_fill(dg, static_cast<uint64_t>(tokens) * v_heads);
    zero_fill(d_initial_state, sn);
    luisa::vector<T> dstate(static_cast<size_t>(sn), T{0});
    luisa::vector<T> decayed(static_cast<size_t>(static_cast<uint64_t>(head_dim) * head_dim));
    luisa::vector<T> err(head_dim), derr(head_dim);
    for (uint32_t reverse = tokens; reverse-- > 0u;) {
        const uint32_t t = reverse;
        const auto prev_base = static_cast<uint64_t>(t) * sn;
        const auto curr_base = static_cast<uint64_t>(t + 1u) * sn;
        const bool reset = t > 0u && !doc_ids.empty() && doc_ids[t] != doc_ids[t - 1u];
        for (uint32_t h = 0; h < v_heads; ++h) {
            const uint32_t qkh = h % qk_heads;
            const auto th = static_cast<uint64_t>(t) * v_heads + h;
            const auto qk_row = (static_cast<uint64_t>(t) * qk_heads + qkh) * head_dim;
            const auto v_row = (static_cast<uint64_t>(t) * v_heads + h) * head_dim;
            const auto sb = static_cast<uint64_t>(h) * head_dim * head_dim;
            const T alpha = std::exp(g[th]);
            const T bt = beta[th];
            for (uint32_t ki = 0; ki < head_dim; ++ki) {
                for (uint32_t vi = 0; vi < head_dim; ++vi) {
                    const auto i = static_cast<uint64_t>(ki) * head_dim + vi;
                    decayed[i] = reset ? T{0} : states[prev_base + sb + i] * alpha;
                    // Add q (outer) do to the future adjoint, yielding dS_t.
                    dstate[sb + i] += q[qk_row + ki] * dout[v_row + vi];
                }
            }
            for (uint32_t ki = 0; ki < head_dim; ++ki) {
                T qgrad = 0;
                for (uint32_t vi = 0; vi < head_dim; ++vi) {
                    qgrad += states[curr_base + sb + static_cast<uint64_t>(ki) * head_dim + vi] * dout[v_row + vi];
                }
                dq[qk_row + ki] += qgrad;
            }
            for (uint32_t vi = 0; vi < head_dim; ++vi) {
                T sk = 0, de = 0;
                for (uint32_t ki = 0; ki < head_dim; ++ki) {
                    const auto i = static_cast<uint64_t>(ki) * head_dim + vi;
                    sk += decayed[i] * k[qk_row + ki];
                    de += dstate[sb + i] * k[qk_row + ki];
                }
                err[vi] = v[v_row + vi] - sk;
                derr[vi] = bt * de;
                dv[v_row + vi] = derr[vi];
            }
            T bgrad = 0, ggrad = 0;
            for (uint32_t ki = 0; ki < head_dim; ++ki) {
                T kgrad = 0;
                for (uint32_t vi = 0; vi < head_dim; ++vi) {
                    const auto i = static_cast<uint64_t>(ki) * head_dim + vi;
                    const T ds = dstate[sb + i];
                    bgrad += ds * k[qk_row + ki] * err[vi];
                    kgrad += bt * ds * err[vi] - decayed[i] * derr[vi];
                    const T ds_dec = ds - k[qk_row + ki] * derr[vi];
                    ggrad += ds_dec * decayed[i];
                    dstate[sb + i] = reset ? T{0} : alpha * ds_dec;
                }
                dk[qk_row + ki] += kgrad;
            }
            dbeta[th] = bgrad;
            dg[th] = ggrad;
        }
    }
    d_initial_state = std::move(dstate);
    return Status::success();
}

template<typename T>
Status ref_gdn_gated_norm_fwd(luisa::span<const T> o, luisa::span<const T> z,
                              luisa::span<const T> norm_w,
                              uint32_t tokens, uint32_t heads, uint32_t head_dim,
                              T eps, luisa::vector<T> &out) {
    if (heads == 0u || head_dim == 0u || !(eps > T{0})) {
        return invalid("GDN gated norm geometry/eps is invalid");
    }
    uint64_t n = 0;
    if (!count3(tokens, heads, head_dim, n)) { return invalid("GDN gated norm count overflows"); }
    if (o.size() != n || z.size() != n || norm_w.size() != head_dim) {
        return invalid("GDN gated norm input size mismatch");
    }
    out.resize(static_cast<size_t>(n));
    const uint64_t rows = static_cast<uint64_t>(tokens) * heads;
    for (uint64_t r = 0; r < rows; ++r) {
        const auto base = r * head_dim;
        T ss = 0;
        for (uint32_t d = 0; d < head_dim; ++d) { ss += o[base + d] * o[base + d]; }
        const T inv = T{1} / std::sqrt(ss / static_cast<T>(head_dim) + eps);
        for (uint32_t d = 0; d < head_dim; ++d) {
            out[base + d] = o[base + d] * inv * norm_w[d] * silu(z[base + d]);
        }
    }
    return Status::success();
}

template<typename T>
Status ref_gdn_gated_norm_bwd(luisa::span<const T> o, luisa::span<const T> z,
                              luisa::span<const T> norm_w, luisa::span<const T> dy,
                              uint32_t tokens, uint32_t heads, uint32_t head_dim,
                              T eps, bool accumulate_dw,
                              luisa::vector<T> &dout, luisa::vector<T> &dz,
                              luisa::vector<T> &dnorm_w) {
    if (heads == 0u || head_dim == 0u || !(eps > T{0})) {
        return invalid("GDN gated norm geometry/eps is invalid");
    }
    uint64_t n = 0;
    if (!count3(tokens, heads, head_dim, n)) { return invalid("GDN gated norm count overflows"); }
    if (o.size() != n || z.size() != n || dy.size() != n || norm_w.size() != head_dim ||
        !prepare_accumulator(dnorm_w, head_dim, accumulate_dw)) {
        return invalid("GDN gated norm backward input/accumulator size mismatch");
    }
    dout.resize(static_cast<size_t>(n));
    dz.resize(static_cast<size_t>(n));
    const uint64_t rows = static_cast<uint64_t>(tokens) * heads;
    for (uint64_t r = 0; r < rows; ++r) {
        const auto base = r * head_dim;
        T ss = 0;
        for (uint32_t d = 0; d < head_dim; ++d) { ss += o[base + d] * o[base + d]; }
        const T inv = T{1} / std::sqrt(ss / static_cast<T>(head_dim) + eps);
        T dot = 0;
        for (uint32_t d = 0; d < head_dim; ++d) {
            const T dn = dy[base + d] * silu(z[base + d]);
            dot += dn * norm_w[d] * o[base + d];
        }
        const T c = dot / static_cast<T>(head_dim) * inv * inv;
        for (uint32_t d = 0; d < head_dim; ++d) {
            const T norm_value = o[base + d] * inv * norm_w[d];
            const T dn = dy[base + d] * silu(z[base + d]);
            dz[base + d] = dy[base + d] * norm_value * silu_grad(z[base + d]);
            dout[base + d] = inv * (dn * norm_w[d] - o[base + d] * c);
            dnorm_w[d] += dn * o[base + d] * inv;
        }
    }
    return Status::success();
}

template<typename T>
Status ref_swiglu_fwd(luisa::span<const T> gate, luisa::span<const T> up,
                      luisa::vector<T> &out) {
    if (gate.size() != up.size()) { return invalid("SwiGLU gate/up size mismatch"); }
    out.resize(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) { out[i] = silu(gate[i]) * up[i]; }
    return Status::success();
}

template<typename T>
Status ref_swiglu_bwd(luisa::span<const T> gate, luisa::span<const T> up,
                      luisa::span<const T> dy, luisa::vector<T> &dgate,
                      luisa::vector<T> &dup) {
    if (gate.size() != up.size() || gate.size() != dy.size()) {
        return invalid("SwiGLU backward size mismatch");
    }
    dgate.resize(gate.size());
    dup.resize(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        dup[i] = dy[i] * silu(gate[i]);
        dgate[i] = dy[i] * up[i] * silu_grad(gate[i]);
    }
    return Status::success();
}

template<typename T>
Status ref_swiglu_fused_fwd(luisa::span<const T> proj, uint32_t m, uint32_t f,
                            luisa::vector<T> &out) {
    if (f == 0u || proj.size() != static_cast<uint64_t>(m) * 2u * f) {
        return invalid("fused SwiGLU input size mismatch");
    }
    out.resize(static_cast<size_t>(static_cast<uint64_t>(m) * f));
    for (uint32_t mi = 0; mi < m; ++mi) {
        for (uint32_t fi = 0; fi < f; ++fi) {
            const auto base = static_cast<uint64_t>(mi) * 2u * f;
            out[static_cast<uint64_t>(mi) * f + fi] = silu(proj[base + fi]) * proj[base + f + fi];
        }
    }
    return Status::success();
}

template<typename T>
Status ref_swiglu_fused_bwd(luisa::span<const T> proj, luisa::span<const T> dy,
                            uint32_t m, uint32_t f, luisa::vector<T> &dproj) {
    if (f == 0u || proj.size() != static_cast<uint64_t>(m) * 2u * f ||
        dy.size() != static_cast<uint64_t>(m) * f) {
        return invalid("fused SwiGLU backward size mismatch");
    }
    dproj.resize(proj.size());
    for (uint32_t mi = 0; mi < m; ++mi) {
        for (uint32_t fi = 0; fi < f; ++fi) {
            const auto base = static_cast<uint64_t>(mi) * 2u * f;
            const auto oi = static_cast<uint64_t>(mi) * f + fi;
            const T gate = proj[base + fi], up = proj[base + f + fi];
            dproj[base + fi] = dy[oi] * up * silu_grad(gate);
            dproj[base + f + fi] = dy[oi] * silu(gate);
        }
    }
    return Status::success();
}

template<typename T>
Status ref_cross_entropy_fwd_bwd(luisa::span<const T> logits,
                                 luisa::span<const int32_t> targets,
                                 uint32_t rows, uint32_t vocab,
                                 int32_t ignore_index, T label_smoothing,
                                 T &loss, luisa::vector<T> &dlogits) {
    if (vocab == 0u || label_smoothing < T{0} || label_smoothing >= T{1} ||
        targets.size() != rows || logits.size() != static_cast<uint64_t>(rows) * vocab) {
        return invalid("cross-entropy geometry/label smoothing is invalid");
    }
    uint32_t valid = 0;
    for (uint32_t m = 0; m < rows; ++m) {
        const int32_t target = targets[m];
        if (target == ignore_index) { continue; }
        if (target < 0 || static_cast<uint32_t>(target) >= vocab) {
            return invalid("cross-entropy valid target is out of range");
        }
        ++valid;
    }
    zero_fill(dlogits, static_cast<uint64_t>(rows) * vocab);
    loss = 0;
    if (valid == 0u) { return Status::success(); }
    T total = 0;
    const T inv_valid = T{1} / static_cast<T>(valid);
    const T eps = label_smoothing;
    for (uint32_t m = 0; m < rows; ++m) {
        const int32_t target = targets[m];
        if (target == ignore_index) { continue; }
        const auto base = static_cast<uint64_t>(m) * vocab;
        T max_logit = logits[base];
        for (uint32_t v = 1; v < vocab; ++v) { max_logit = std::max(max_logit, logits[base + v]); }
        T sum_exp = 0, sum_logits = 0;
        for (uint32_t v = 0; v < vocab; ++v) {
            sum_exp += std::exp(logits[base + v] - max_logit);
            sum_logits += logits[base + v];
        }
        const T lse = max_logit + std::log(sum_exp);
        const T nll = -(logits[base + static_cast<uint32_t>(target)] - lse);
        const T smooth = -(sum_logits - static_cast<T>(vocab) * lse) / static_cast<T>(vocab);
        total += (T{1} - eps) * nll + eps * smooth;
        for (uint32_t v = 0; v < vocab; ++v) {
            const T p = std::exp(logits[base + v] - lse);
            const T indicator = v == static_cast<uint32_t>(target) ? T{1} : T{0};
            dlogits[base + v] = (p - (T{1} - eps) * indicator - eps / static_cast<T>(vocab)) * inv_valid;
        }
    }
    loss = total * inv_valid;
    return Status::success();
}

template<typename T>
Status ref_embedding_fwd(luisa::span<const T> table, luisa::span<const int32_t> ids,
                         uint32_t vocab, uint32_t hidden, luisa::vector<T> &out) {
    if (vocab == 0u || hidden == 0u || table.size() != static_cast<uint64_t>(vocab) * hidden) {
        return invalid("embedding table geometry is invalid");
    }
    for (const int32_t id : ids) {
        if (id < 0 || static_cast<uint32_t>(id) >= vocab) { return invalid("embedding token id is out of range"); }
    }
    out.resize(ids.size() * static_cast<size_t>(hidden));
    for (size_t t = 0; t < ids.size(); ++t) {
        const auto src = static_cast<uint64_t>(static_cast<uint32_t>(ids[t])) * hidden;
        std::copy_n(table.begin() + static_cast<ptrdiff_t>(src), hidden,
                    out.begin() + static_cast<ptrdiff_t>(t * static_cast<size_t>(hidden)));
    }
    return Status::success();
}

template<typename T>
Status ref_embedding_bwd(luisa::span<const int32_t> ids, luisa::span<const T> dout,
                         uint32_t vocab, uint32_t hidden, luisa::vector<T> &dtable) {
    if (vocab == 0u || hidden == 0u || dout.size() != ids.size() * static_cast<size_t>(hidden)) {
        return invalid("embedding backward geometry is invalid");
    }
    for (const int32_t id : ids) {
        if (id < 0 || static_cast<uint32_t>(id) >= vocab) { return invalid("embedding token id is out of range"); }
    }
    zero_fill(dtable, static_cast<uint64_t>(vocab) * hidden);
    for (size_t t = 0; t < ids.size(); ++t) {
        const auto dst = static_cast<uint64_t>(static_cast<uint32_t>(ids[t])) * hidden;
        for (uint32_t h = 0; h < hidden; ++h) {
            dtable[dst + h] += dout[t * static_cast<size_t>(hidden) + h];
        }
    }
    return Status::success();
}

template<typename T>
Status ref_grad_norm(luisa::span<const luisa::span<const T>> grads,
                     T max_norm, T &global_norm, T &clip_scale) noexcept {
    long double ss = 0;
    for (const auto &g : grads) {
        for (const T value : g) {
            const long double x = static_cast<long double>(value);
            ss += x * x;
        }
    }
    global_norm = static_cast<T>(std::sqrt(ss));
    clip_scale = max_norm > T{0} && global_norm > max_norm
                     ? max_norm / (global_norm + static_cast<T>(1e-6))
                     : T{1};
    return Status::success();
}

template<typename T>
Status ref_adamw_step(luisa::span<T> weight, luisa::span<T> m1,
                      luisa::span<T> m2, luisa::span<const T> grad,
                      uint64_t step, const RefAdamWConfig<T> &cfg, T clip_scale) {
    if (auto s = validate_adamw<T>(weight, grad, step, cfg, clip_scale); !s.ok()) { return s; }
    if (m1.size() != weight.size() || m2.size() != weight.size()) {
        return invalid("AdamW state size mismatch");
    }
    const T bc1 = T{1} - static_cast<T>(std::pow(static_cast<long double>(cfg.beta1), static_cast<long double>(step)));
    const T bc2 = T{1} - static_cast<T>(std::pow(static_cast<long double>(cfg.beta2), static_cast<long double>(step)));
    for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] -= cfg.lr * cfg.weight_decay * weight[i];
        const T g = grad[i] * clip_scale;
        m1[i] = cfg.beta1 * m1[i] + (T{1} - cfg.beta1) * g;
        m2[i] = cfg.beta2 * m2[i] + (T{1} - cfg.beta2) * g * g;
        const T mh = m1[i] / bc1;
        const T vh = m2[i] / bc2;
        weight[i] -= cfg.lr * mh / (std::sqrt(vh) + cfg.eps);
    }
    return Status::success();
}

template<typename T>
Status ref_adamw_8bit_step(luisa::span<T> weight, luisa::span<int8_t> m1,
                           luisa::span<uint8_t> m2,
                           luisa::span<T> m1_scales, luisa::span<T> m2_scales,
                           luisa::span<const T> grad, uint64_t step,
                           const RefAdamWConfig<T> &cfg, T clip_scale) {
    if (auto s = validate_adamw<T>(weight, grad, step, cfg, clip_scale); !s.ok()) { return s; }
    const size_t n = weight.size();
    const size_t blocks = (n + kAdamW8BitBlockElements - 1u) / kAdamW8BitBlockElements;
    if (m1.size() != n || m2.size() != n || m1_scales.size() != blocks || m2_scales.size() != blocks) {
        return invalid("8-bit AdamW state/scale size mismatch");
    }
    const T bc1 = T{1} - static_cast<T>(std::pow(static_cast<long double>(cfg.beta1), static_cast<long double>(step)));
    const T bc2 = T{1} - static_cast<T>(std::pow(static_cast<long double>(cfg.beta2), static_cast<long double>(step)));
    luisa::vector<T> moments1(n), moments2(n);
    for (size_t i = 0; i < n; ++i) {
        weight[i] -= cfg.lr * cfg.weight_decay * weight[i];
        const size_t block = i / kAdamW8BitBlockElements;
        const T old_m = m1_scales[block] == T{0} ? T{0} : static_cast<T>(m1[i]) * m1_scales[block];
        const T old_v = m2_scales[block] == T{0} ? T{0} : static_cast<T>(m2[i]) * m2_scales[block];
        const T g = grad[i] * clip_scale;
        moments1[i] = cfg.beta1 * old_m + (T{1} - cfg.beta1) * g;
        moments2[i] = cfg.beta2 * old_v + (T{1} - cfg.beta2) * g * g;
    }
    for (size_t block = 0; block < blocks; ++block) {
        const size_t begin = block * kAdamW8BitBlockElements;
        const size_t end = std::min(n, begin + static_cast<size_t>(kAdamW8BitBlockElements));
        T abs_m = 0, abs_v = 0;
        for (size_t i = begin; i < end; ++i) {
            abs_m = std::max(abs_m, std::abs(moments1[i]));
            abs_v = std::max(abs_v, moments2[i]);
        }
        const T sm = abs_m / static_cast<T>(127);
        const T sv = abs_v / static_cast<T>(255);
        m1_scales[block] = sm;
        m2_scales[block] = sv;
        for (size_t i = begin; i < end; ++i) {
            if (sm == T{0}) {
                m1[i] = 0;
            } else {
                const T q = std::round(std::clamp(moments1[i] / sm, static_cast<T>(-127), static_cast<T>(127)));
                m1[i] = static_cast<int8_t>(q);
            }
            if (sv == T{0}) {
                m2[i] = 0;
            } else {
                const T q = std::round(std::clamp(moments2[i] / sv, T{0}, static_cast<T>(255)));
                m2[i] = static_cast<uint8_t>(q);
            }
            weight[i] -= cfg.lr * (moments1[i] / bc1) / (std::sqrt(moments2[i] / bc2) + cfg.eps);
        }
    }
    return Status::success();
}

template<typename T>
Status ref_sgd_step(luisa::span<T> weight, luisa::span<T> momentum_buffer,
                    luisa::span<const T> grad, uint64_t step,
                    const RefSgdConfig<T> &cfg, T clip_scale) {
    if (weight.size() != grad.size() || momentum_buffer.size() != weight.size()) {
        return invalid("SGD weight/state/gradient size mismatch");
    }
    if (step == 0u || cfg.lr < T{0} || cfg.momentum < T{0} || cfg.momentum >= T{1} ||
        cfg.weight_decay < T{0} || clip_scale < T{0} || (cfg.nesterov && cfg.momentum == T{0})) {
        return invalid("SGD configuration is invalid");
    }
    for (size_t i = 0; i < weight.size(); ++i) {
        const T g = grad[i] * clip_scale + cfg.weight_decay * weight[i];
        T update = g;
        if (cfg.momentum != T{0}) {
            momentum_buffer[i] = step == 1u ? g : cfg.momentum * momentum_buffer[i] + g;
            update = cfg.nesterov ? g + cfg.momentum * momentum_buffer[i] : momentum_buffer[i];
        }
        weight[i] -= cfg.lr * update;
    }
    return Status::success();
}

// Explicitly export only the two supported arithmetic realizations.
#define LUISA_QWEN_REF_INSTANTIATE(T)                                                                                                                                                                                                                  \
    template Status ref_gemm_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, bool, uint32_t, uint32_t, uint32_t, luisa::vector<T> &);                                                                                \
    template Status ref_gemm_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, bool, uint32_t, uint32_t, uint32_t, bool, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &);                              \
    template Status ref_rmsnorm_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, bool, uint32_t, uint32_t, T, luisa::vector<T> &, luisa::vector<T> &);                                                              \
    template Status ref_rmsnorm_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, bool, uint32_t, uint32_t, T, bool, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_rope_partial_fwd<T>(luisa::span<const T>, luisa::span<const int32_t>, uint32_t, uint32_t, uint32_t, uint32_t, T, luisa::vector<T> &);                                                                                 \
    template Status ref_rope_partial_bwd<T>(luisa::span<const T>, luisa::span<const int32_t>, uint32_t, uint32_t, uint32_t, uint32_t, T, luisa::vector<T> &);                                                                                 \
    template Status ref_attn_prepare_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const int32_t>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, T, T, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_attn_prepare_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const int32_t>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, T, T, bool, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_attn_gated_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const int32_t>, uint32_t, uint32_t, uint32_t, uint32_t, T, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_attn_gated_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const int32_t>, luisa::span<const T>, uint32_t, uint32_t, uint32_t, uint32_t, T, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_gdn_conv1d_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const int32_t>, uint32_t, uint32_t, uint32_t, luisa::vector<T> &, luisa::vector<T> &);                                                     \
    template Status ref_gdn_conv1d_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const int32_t>, luisa::span<const T>, uint32_t, uint32_t, uint32_t, bool, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_gdn_gates_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, uint32_t, uint32_t, T, luisa::vector<T> &, luisa::vector<T> &);                                             \
    template Status ref_gdn_gates_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, uint32_t, uint32_t, T, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_gdn_qk_norm_fwd<T>(luisa::span<const T>, uint32_t, uint32_t, uint32_t, uint32_t, T, T, luisa::vector<T> &, luisa::vector<T> &);                                                                                        \
    template Status ref_gdn_qk_norm_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, uint32_t, uint32_t, uint32_t, uint32_t, T, T, luisa::vector<T> &);                                        \
    template Status ref_gdn_recurrent_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const int32_t>, uint32_t, uint32_t, uint32_t, uint32_t, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_gdn_recurrent_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const int32_t>, luisa::span<const T>, uint32_t, uint32_t, uint32_t, uint32_t, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &); \
    template Status ref_gdn_gated_norm_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, uint32_t, uint32_t, uint32_t, T, luisa::vector<T> &);                                                                            \
    template Status ref_gdn_gated_norm_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, uint32_t, uint32_t, uint32_t, T, bool, luisa::vector<T> &, luisa::vector<T> &, luisa::vector<T> &);     \
    template Status ref_swiglu_fwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::vector<T> &);                                                                                                                                                  \
    template Status ref_swiglu_bwd<T>(luisa::span<const T>, luisa::span<const T>, luisa::span<const T>, luisa::vector<T> &, luisa::vector<T> &);                                                                                                  \
    template Status ref_swiglu_fused_fwd<T>(luisa::span<const T>, uint32_t, uint32_t, luisa::vector<T> &);                                                                                                                                              \
    template Status ref_swiglu_fused_bwd<T>(luisa::span<const T>, luisa::span<const T>, uint32_t, uint32_t, luisa::vector<T> &);                                                                                                                     \
    template Status ref_cross_entropy_fwd_bwd<T>(luisa::span<const T>, luisa::span<const int32_t>, uint32_t, uint32_t, int32_t, T, T &, luisa::vector<T> &);                                                                                       \
    template Status ref_embedding_fwd<T>(luisa::span<const T>, luisa::span<const int32_t>, uint32_t, uint32_t, luisa::vector<T> &);                                                                                                                  \
    template Status ref_embedding_bwd<T>(luisa::span<const int32_t>, luisa::span<const T>, uint32_t, uint32_t, luisa::vector<T> &);                                                                                                                  \
    template Status ref_grad_norm<T>(luisa::span<const luisa::span<const T>>, T, T &, T &) noexcept;                                                                                                                                                    \
    template Status ref_adamw_step<T>(luisa::span<T>, luisa::span<T>, luisa::span<T>, luisa::span<const T>, uint64_t, const RefAdamWConfig<T> &, T);                                                                                               \
    template Status ref_adamw_8bit_step<T>(luisa::span<T>, luisa::span<int8_t>, luisa::span<uint8_t>, luisa::span<T>, luisa::span<T>, luisa::span<const T>, uint64_t, const RefAdamWConfig<T> &, T);                                           \
    template Status ref_sgd_step<T>(luisa::span<T>, luisa::span<T>, luisa::span<const T>, uint64_t, const RefSgdConfig<T> &, T)

LUISA_QWEN_REF_INSTANTIATE(float);
LUISA_QWEN_REF_INSTANTIATE(double);
#undef LUISA_QWEN_REF_INSTANTIATE

}// namespace luisa::qwen::train::ref
