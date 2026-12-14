// Inkling-2-Mini DSpark drafter -- FP64 reference implementation.
#include "inference/inkling_2_mini/inkling2_dspark_reference.h"

#include <cmath>
#include <cstring>

#include "inference/common/dtypes.h"

namespace luisa::inkling2
{

namespace
{

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

// SplitMix64-based deterministic field (same family as the mock checkpoints).
[[nodiscard]] double hash_value(uint64_t seed, uint64_t row, uint64_t col) noexcept
{
    uint64_t state = seed + (row + 1u) * 0x9E3779B97F4A7C15ull;
    state ^= (col + 1u) * 0xD6E8FEB86659FD93ull;
    state ^= state >> 30u;
    state *= 0xBF58476D1CE4E5B9ull;
    state ^= state >> 27u;
    state *= 0x94D049BB133111EBull;
    state ^= state >> 31u;
    const double unit = static_cast<double>(state >> 11u) * (1.0 / 9007199254740992.0);
    return 2.0 * unit - 1.0;
}

}// namespace

Result<luisa::vector<float>> dspark_synthetic_table(uint32_t rows, uint32_t cols,
                                                    uint64_t seed) noexcept
{
    using R = Result<luisa::vector<float>>;
    if (rows == 0u || cols == 0u)
    {
        return R::failure(err(StatusCode::invalid_argument, "synthetic table has a zero dimension"));
    }
    luisa::vector<float> table(static_cast<size_t>(rows) * cols);
    const double scale = 1.0 / std::sqrt(static_cast<double>(cols));
    for (uint32_t r = 0u; r < rows; ++r)
    {
        for (uint32_t c = 0u; c < cols; ++c)
        {
            table[static_cast<size_t>(r) * cols + c] =
                static_cast<float>(hash_value(seed, r, c) * scale);
        }
    }
    return R::success(std::move(table));
}

Status dspark_synthetic_packed_bf16_table(uint32_t rows, uint32_t cols, uint64_t seed,
                                          luisa::vector<uint32_t> &words) noexcept
{
    if (rows == 0u || cols == 0u)
    {
        return err(StatusCode::invalid_argument, "synthetic table has a zero dimension");
    }
    if ((static_cast<uint64_t>(rows) * cols) % 2u != 0u || cols % 2u != 0u)
    {
        return err(StatusCode::invalid_argument,
                   "packed synthetic BF16 table needs an even row width");
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(cols));
    const uint64_t words_per_row = static_cast<uint64_t>(cols) / 2u;
    words.assign(static_cast<size_t>(rows) * words_per_row, 0u);
    for (uint32_t r = 0u; r < rows; ++r)
    {
        uint32_t *row_words = words.data() + static_cast<size_t>(r) * words_per_row;
        for (uint32_t c = 0u; c < cols; c += 2u)
        {
            const uint32_t lo = luisa::inference::f32_to_bf16(
                static_cast<float>(hash_value(seed, r, c) * scale));
            const uint32_t hi = luisa::inference::f32_to_bf16(
                static_cast<float>(hash_value(seed, r, c + 1u) * scale));
            row_words[c / 2u] = lo | (hi << 16u);
        }
    }
    return Status::success();
}

Status dspark_synthetic_features(luisa::span<const uint32_t> tokens, uint32_t num_taps,
                                 uint32_t hidden, uint64_t seed,
                                 luisa::vector<float> &out) noexcept
{
    if (num_taps == 0u || hidden == 0u)
    {
        return err(StatusCode::invalid_argument, "synthetic features have a zero dimension");
    }
    out.resize(tokens.size() * num_taps * hidden);
    const double scale = 1.0 / std::sqrt(static_cast<double>(hidden));
    for (size_t t = 0u; t < tokens.size(); ++t)
    {
        for (uint32_t j = 0u; j < num_taps; ++j)
        {
            for (uint32_t h = 0u; h < hidden; ++h)
            {
                const uint64_t row = static_cast<uint64_t>(tokens[t]) * num_taps + j;
                out[(t * num_taps + j) * hidden + h] =
                    static_cast<float>(hash_value(seed, row, h) * scale);
            }
        }
    }
    return Status::success();
}

void ref_dspark_rope(double *x, uint32_t head_dim, uint32_t rope_dim, uint32_t pos,
                     double theta) noexcept
{
    const uint32_t half = rope_dim / 2u;
    for (uint32_t i = 0u; i < half; ++i)
    {
        const double inv_freq = std::pow(theta, -static_cast<double>(2u * i) /
                                                    static_cast<double>(rope_dim));
        const double angle = static_cast<double>(pos) * inv_freq;
        const double c = std::cos(angle), s = std::sin(angle);
        const double x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
    }
    (void)head_dim;
}

Result<DsparkRefSession::Ptr> DsparkRefSession::create(const DsparkHostWeights &weights,
                                                       const DsparkBorrowedTables &tables,
                                                       uint32_t max_context) noexcept
{
    using R = Result<Ptr>;
    const auto &g = weights.geometry;
    if (auto s = g.validate(); !s.ok()) { return R::failure(s); }
    if (max_context == 0u)
    {
        return R::failure(err(StatusCode::invalid_argument, "max_context must be positive"));
    }
    const uint64_t need = static_cast<uint64_t>(g.vocab_padded) * g.hidden;
    if (tables.token_embd.size() < need || tables.output.size() < need)
    {
        return R::failure(err(StatusCode::invalid_argument,
                              "borrowed tables must cover [vocab_padded, H]"));
    }
    Ptr session{new (luisa::allocate_with_allocator<DsparkRefSession>()) DsparkRefSession{}};
    session->_weights = &weights;
    session->_tables = tables;
    session->_max_context = max_context;
    session->_k_cache.resize(g.num_layers);
    session->_v_cache.resize(g.num_layers);
    for (uint32_t il = 0u; il < g.num_layers; ++il)
    {
        session->_k_cache[il].assign(static_cast<size_t>(max_context) * g.kv_dim(), 0.0);
        session->_v_cache[il].assign(static_cast<size_t>(max_context) * g.kv_dim(), 0.0);
    }
    session->_context_state.assign(g.hidden, 0.0);// f_rnn / fused context
    const uint32_t B = g.block_size;
    session->_cur.assign(static_cast<size_t>(B) * g.hidden, 0.0);
    session->_norm.assign(static_cast<size_t>(B) * g.hidden, 0.0);
    session->_q.assign(static_cast<size_t>(B) * g.q_dim(), 0.0);
    session->_k.assign(static_cast<size_t>(B) * g.kv_dim(), 0.0);
    session->_v.assign(static_cast<size_t>(B) * g.kv_dim(), 0.0);
    session->_attn.assign(static_cast<size_t>(B) * g.q_dim(), 0.0);
    session->_gate.assign(static_cast<size_t>(B) * g.ffn_hidden, 0.0);
    session->_up.assign(static_cast<size_t>(B) * g.ffn_hidden, 0.0);
    session->_ffn.assign(static_cast<size_t>(B) * g.hidden, 0.0);
    session->_hidden.assign(static_cast<size_t>(B) * g.hidden, 0.0);
    session->_base.assign(static_cast<size_t>(B) * g.vocab, 0.0);
    session->_state.assign(g.markov_rank, 0.0);
    session->_joint.assign(g.joint_cols(), 0.0);
    session->_gru.assign(3u * g.markov_rank, 0.0);
    session->_bias.assign(g.vocab, 0.0);
    session->_col.assign(g.vocab, 0.0);
    session->_mix.assign(static_cast<size_t>(B) * g.hidden, 0.0);
    session->_enc.assign(static_cast<size_t>(B) * g.hidden, 0.0);
    session->_proj_k.assign(static_cast<size_t>(B) * g.kv_dim(), 0.0);
    session->_proj_v.assign(static_cast<size_t>(B) * g.kv_dim(), 0.0);
    return R::success(std::move(session));
}

Status DsparkRefSession::reset() noexcept
{
    _position = 0u;
    for (auto &cache : _k_cache) { std::fill(cache.begin(), cache.end(), 0.0); }
    for (auto &cache : _v_cache) { std::fill(cache.begin(), cache.end(), 0.0); }
    std::fill(_context_state.begin(), _context_state.end(), 0.0);
    return Status::success();
}

void DsparkRefSession::project(const float *w, uint32_t rows, uint32_t cols, const double *x,
                               uint32_t token_count, double *y) const noexcept
{
    for (uint32_t t = 0u; t < token_count; ++t)
    {
        const double *xt = x + static_cast<size_t>(t) * cols;
        double *yt = y + static_cast<size_t>(t) * rows;
        for (uint32_t n = 0u; n < rows; ++n)
        {
            const float *wn = w + static_cast<size_t>(n) * cols;
            double acc = 0.0;
            for (uint32_t k = 0u; k < cols; ++k)
            {
                acc += static_cast<double>(wn[k]) * xt[k];
            }
            yt[n] = acc;
        }
    }
}

void DsparkRefSession::rmsnorm(const double *x, uint32_t rows, uint32_t dim, const float *w,
                               double *y) const noexcept
{
    const double eps = static_cast<double>(_weights->geometry.rms_eps);
    for (uint32_t r = 0u; r < rows; ++r)
    {
        const double *xr = x + static_cast<size_t>(r) * dim;
        double *yr = y + static_cast<size_t>(r) * dim;
        double sumsq = 0.0;
        for (uint32_t i = 0u; i < dim; ++i) { sumsq += xr[i] * xr[i]; }
        const double scale = 1.0 / std::sqrt(sumsq / static_cast<double>(dim) + eps);
        for (uint32_t i = 0u; i < dim; ++i)
        {
            yr[i] = xr[i] * scale * (w != nullptr ? static_cast<double>(w[i]) : 1.0);
        }
    }
}

void DsparkRefSession::head_rmsnorm(double *x, uint32_t rows, uint32_t heads,
                                    const float *w) const noexcept
{
    const auto &g = _weights->geometry;
    const double eps = static_cast<double>(g.rms_eps);
    for (uint32_t r = 0u; r < rows * heads; ++r)
    {
        double *xr = x + static_cast<size_t>(r) * g.head_dim;
        double sumsq = 0.0;
        for (uint32_t d = 0u; d < g.head_dim; ++d) { sumsq += xr[d] * xr[d]; }
        const double scale = 1.0 / std::sqrt(sumsq / static_cast<double>(g.head_dim) + eps);
        for (uint32_t d = 0u; d < g.head_dim; ++d)
        {
            xr[d] *= scale * (w != nullptr ? static_cast<double>(w[d]) : 1.0);
        }
    }
}

Status DsparkRefSession::inject(luisa::span<const float> features, uint32_t tokens) noexcept
{
    const auto &g = _weights->geometry;
    const uint32_t H = g.hidden, T = g.num_taps();
    if (tokens == 0u) { return Status::success(); }
    if (tokens > g.block_size * 64u)
    {
        return err(StatusCode::invalid_argument, "inject chunk too large for the reference scratch");
    }
    if (_position + tokens > _max_context)
    {
        return err(StatusCode::out_of_memory, "context overflow in inject");
    }
    if (features.size() < static_cast<size_t>(tokens) * T * H)
    {
        return err(StatusCode::invalid_argument, "feature span too small");
    }
    // Grow the inject scratch when needed (chunks are usually <= block_size).
    if (_mix.size() < static_cast<size_t>(tokens) * H)
    {
        _mix.assign(static_cast<size_t>(tokens) * H, 0.0);
        _enc.assign(static_cast<size_t>(tokens) * H, 0.0);
        _proj_k.assign(static_cast<size_t>(tokens) * g.kv_dim(), 0.0);
        _proj_v.assign(static_cast<size_t>(tokens) * g.kv_dim(), 0.0);
    }
    luisa::vector<double> feats(static_cast<size_t>(tokens) * T * H);
    for (size_t i = 0u; i < feats.size(); ++i) { feats[i] = static_cast<double>(features[i]); }

    // Unsloth fused layout: per-layer softmax fuse row + dflare_norm.
    const float *fuse = _weights->tensor(DsparkRole::dspark_fuse, 0u);
    const auto fuse_mix = [&](uint32_t row, const float *norm_w, double *out) {
        double weights[8];
        double max_w = -1.0e300;
        for (uint32_t j = 0u; j < T; ++j)
        {
            max_w = std::max(max_w, static_cast<double>(fuse[row * T + j]));
        }
        double sum = 0.0;
        for (uint32_t j = 0u; j < T; ++j)
        {
            weights[j] = std::exp(static_cast<double>(fuse[row * T + j]) - max_w);
            sum += weights[j];
        }
        for (uint32_t j = 0u; j < T; ++j) { weights[j] /= sum; }
        for (uint32_t t = 0u; t < tokens; ++t)
        {
            double *dst = out + static_cast<size_t>(t) * H;
            for (uint32_t h = 0u; h < H; ++h)
            {
                double acc = 0.0;
                for (uint32_t j = 0u; j < T; ++j)
                {
                    acc += weights[j] * feats[(static_cast<size_t>(t) * T + j) * H + h];
                }
                dst[h] = acc;
            }
        }
        rmsnorm(out, tokens, H, norm_w, out);
    };

    for (uint32_t il = 0u; il < g.num_layers; ++il)
    {
        const double *src = nullptr;
        if (g.has_markov_context)
        {
            // ctx = rmsnorm(sum_j ctx_mix[j] * feats[j]) * ctx_norm
            const float *mix = _weights->tensor(DsparkRole::ctx_mix, il);
            const float *cnorm = _weights->tensor(DsparkRole::ctx_norm, il);
            luisa::vector<double> mixed(static_cast<size_t>(tokens) * H, 0.0);
            for (uint32_t t = 0u; t < tokens; ++t)
            {
                for (uint32_t j = 0u; j < T; ++j)
                {
                    const double w = static_cast<double>(mix[j]);
                    const double *f = feats.data() + (static_cast<size_t>(t) * T + j) * H;
                    double *dst = mixed.data() + static_cast<size_t>(t) * H;
                    for (uint32_t h = 0u; h < H; ++h) { dst[h] += w * f[h]; }
                }
            }
            rmsnorm(mixed.data(), tokens, H, cnorm, _mix.data());
            src = _mix.data();
        }
        else
        {
            // softmax(fuse[il]) over the taps, then dflare_norm
            fuse_mix(il, _weights->tensor(DsparkRole::dflare_norm, il), _mix.data());
            src = _mix.data();
        }
        const bool ctx_proj = _weights->tensor(DsparkRole::attn_k_ctx, il) != nullptr &&
                              _weights->tensor(DsparkRole::attn_v_ctx, il) != nullptr &&
                              _weights->tensor(DsparkRole::attn_k_ctx_norm, il) != nullptr;
        const float *wk = _weights->tensor(ctx_proj ? DsparkRole::attn_k_ctx : DsparkRole::attn_k, il);
        const float *wv = _weights->tensor(ctx_proj ? DsparkRole::attn_v_ctx : DsparkRole::attn_v, il);
        project(wk, g.kv_dim(), H, src, tokens, _proj_k.data());
        project(wv, g.kv_dim(), H, src, tokens, _proj_v.data());
        const float *knorm = _weights->tensor(
            ctx_proj ? DsparkRole::attn_k_ctx_norm : DsparkRole::attn_k_norm, il);
        head_rmsnorm(_proj_k.data(), tokens, g.num_kv_heads, knorm);
        for (uint32_t t = 0u; t < tokens; ++t)
        {
            for (uint32_t h = 0u; h < g.num_kv_heads; ++h)
            {
                ref_dspark_rope(_proj_k.data() + (static_cast<size_t>(t) * g.num_kv_heads + h) *
                                                   g.head_dim,
                                g.head_dim, g.rope_dim, _position + t,
                                static_cast<double>(g.rope_theta));
            }
            std::memcpy(_k_cache[il].data() + static_cast<size_t>(_position + t) * g.kv_dim(),
                        _proj_k.data() + static_cast<size_t>(t) * g.kv_dim(),
                        g.kv_dim() * sizeof(double));
            std::memcpy(_v_cache[il].data() + static_cast<size_t>(_position + t) * g.kv_dim(),
                        _proj_v.data() + static_cast<size_t>(t) * g.kv_dim(),
                        g.kv_dim() * sizeof(double));
        }
    }
    // Context state of the LAST position.
    if (g.has_markov_context)
    {
        const float *mix = _weights->tensor(DsparkRole::markov_ctx_mix, 0u);
        const float *mnorm = _weights->tensor(DsparkRole::markov_ctx_norm, 0u);
        const uint32_t last = tokens - 1u;
        luisa::vector<double> mixed(H, 0.0);
        for (uint32_t j = 0u; j < T; ++j)
        {
            const double w = static_cast<double>(mix[j]);
            const double *f = feats.data() + (static_cast<size_t>(last) * T + j) * H;
            for (uint32_t h = 0u; h < H; ++h) { mixed[h] += w * f[h]; }
        }
        rmsnorm(mixed.data(), 1u, H, mnorm, _context_state.data());
    }
    else
    {
        // context = softmax(fuse[n_layer]) mix + dspark_norm of the LAST token.
        const uint32_t last = tokens - 1u;
        luisa::vector<double> last_feats(static_cast<size_t>(T) * H);
        std::memcpy(last_feats.data(), feats.data() + static_cast<size_t>(last) * T * H,
                    last_feats.size() * sizeof(double));
        // fuse_mix over a single token: reuse the lambda with tokens == 1 by
        // computing directly here.
        const float *dnorm = _weights->tensor(DsparkRole::dspark_norm, 0u);
        double weights[8];
        double max_w = -1.0e300;
        for (uint32_t j = 0u; j < T; ++j)
        {
            max_w = std::max(max_w, static_cast<double>(fuse[g.num_layers * T + j]));
        }
        double sum = 0.0;
        for (uint32_t j = 0u; j < T; ++j)
        {
            weights[j] = std::exp(static_cast<double>(fuse[g.num_layers * T + j]) - max_w);
            sum += weights[j];
        }
        for (uint32_t j = 0u; j < T; ++j) { weights[j] /= sum; }
        for (uint32_t h = 0u; h < H; ++h)
        {
            double acc = 0.0;
            for (uint32_t j = 0u; j < T; ++j) { acc += weights[j] * last_feats[j * H + h]; }
            _context_state[h] = acc;
        }
        rmsnorm(_context_state.data(), 1u, H, dnorm, _context_state.data());
    }
    _position += tokens;
    return Status::success();
}

Status DsparkRefSession::run_block(uint32_t anchor_token, uint32_t drafts) noexcept
{
    const auto &g = _weights->geometry;
    const uint32_t H = g.hidden, B = drafts;
    if (anchor_token >= g.vocab_padded)
    {
        return err(StatusCode::invalid_argument, "anchor token outside the vocabulary");
    }
    // ---- input block: [normed anchor embedding, mask rows] -----------------
    {
        const float *embd = _tables.token_embd.data() + static_cast<size_t>(anchor_token) * H;
        luisa::vector<double> anchor(H);
        for (uint32_t h = 0u; h < H; ++h) { anchor[h] = static_cast<double>(embd[h]); }
        const float *tnorm = _weights->tensor(DsparkRole::token_embd_norm, 0u);
        rmsnorm(anchor.data(), 1u, H, tnorm, _cur.data());
        const float *mask = _weights->tensor(DsparkRole::mask_embd, 0u);
        const uint32_t mask_rows = g.has_markov_context ? g.mask_rows() : 1u;
        for (uint32_t t = 1u; t < B; ++t)
        {
            const uint32_t mask_row = mask_rows == 1u ? 0u : t - 1u;
            const float *m = mask + static_cast<size_t>(mask_row) * H;
            double *dst = _cur.data() + static_cast<size_t>(t) * H;
            for (uint32_t h = 0u; h < H; ++h) { dst[h] = static_cast<double>(m[h]); }
        }
    }
    const uint32_t pos0 = _position;// anchor absolute position
    // ---- transformer layers -------------------------------------------------
    for (uint32_t il = 0u; il < g.num_layers; ++il)
    {
        rmsnorm(_cur.data(), B, H, _weights->tensor(DsparkRole::attn_norm, il), _norm.data());
        project(_weights->tensor(DsparkRole::attn_q, il), g.q_dim(), H, _norm.data(), B, _q.data());
        project(_weights->tensor(DsparkRole::attn_k, il), g.kv_dim(), H, _norm.data(), B, _k.data());
        project(_weights->tensor(DsparkRole::attn_v, il), g.kv_dim(), H, _norm.data(), B, _v.data());
        head_rmsnorm(_q.data(), B, g.num_heads, _weights->tensor(DsparkRole::attn_q_norm, il));
        head_rmsnorm(_k.data(), B, g.num_kv_heads, _weights->tensor(DsparkRole::attn_k_norm, il));
        for (uint32_t t = 0u; t < B; ++t)
        {
            for (uint32_t h = 0u; h < g.num_heads; ++h)
            {
                ref_dspark_rope(_q.data() + (static_cast<size_t>(t) * g.num_heads + h) * g.head_dim,
                                g.head_dim, g.rope_dim, pos0 + t,
                                static_cast<double>(g.rope_theta));
            }
            for (uint32_t h = 0u; h < g.num_kv_heads; ++h)
            {
                ref_dspark_rope(_k.data() + (static_cast<size_t>(t) * g.num_kv_heads + h) * g.head_dim,
                                g.head_dim, g.rope_dim, pos0 + t,
                                static_cast<double>(g.rope_theta));
            }
        }
        // Attention: context keys [k_begin, pos0) + ALL block keys [pos0, pos0+B).
        // SWA layers use the ANCHOR's window (block-uniform mask row).
        const uint32_t window_begin =
            g.is_swa(il) && pos0 + 1u > g.swa_window_effective
                ? pos0 + 1u - g.swa_window_effective
                : 0u;
        const uint32_t group = g.num_heads / g.num_kv_heads;
        const double inv_sqrt = 1.0 / std::sqrt(static_cast<double>(g.head_dim));
        for (uint32_t t = 0u; t < B; ++t)
        {
            for (uint32_t h = 0u; h < g.num_heads; ++h)
            {
                const uint32_t kv_head = h / group;
                const double *qh = _q.data() + (static_cast<size_t>(t) * g.num_heads + h) * g.head_dim;
                double *out = _attn.data() + (static_cast<size_t>(t) * g.num_heads + h) * g.head_dim;
                double m = -1.0e300, l = 0.0;
                double acc[256] = {};
                const auto visit = [&](const double *kh, const double *vh) {
                    double score = 0.0;
                    for (uint32_t d = 0u; d < g.head_dim; ++d) { score += qh[d] * kh[d]; }
                    score *= inv_sqrt;
                    const double new_max = l > 0.0 ? std::max(m, score) : score;
                    const double correction = l > 0.0 ? std::exp(m - new_max) : 0.0;
                    const double p = std::exp(score - new_max);
                    l = l * correction + p;
                    m = new_max;
                    for (uint32_t d = 0u; d < g.head_dim; ++d)
                    {
                        acc[d] = acc[d] * correction + p * vh[d];
                    }
                };
                for (uint32_t k = window_begin; k < pos0; ++k)
                {
                    const size_t base = static_cast<size_t>(k) * g.kv_dim() +
                                        static_cast<size_t>(kv_head) * g.head_dim;
                    visit(_k_cache[il].data() + base, _v_cache[il].data() + base);
                }
                for (uint32_t k = 0u; k < B; ++k)
                {
                    const size_t base = static_cast<size_t>(k) * g.kv_dim() +
                                        static_cast<size_t>(kv_head) * g.head_dim;
                    visit(_k.data() + base, _v.data() + base);
                }
                const double inv_l = l > 0.0 ? 1.0 / l : 0.0;
                for (uint32_t d = 0u; d < g.head_dim; ++d) { out[d] = acc[d] * inv_l; }
            }
        }
        // o proj + residual
        project(_weights->tensor(DsparkRole::attn_o, il), H, g.q_dim(), _attn.data(), B, _ffn.data());
        for (size_t i = 0u; i < static_cast<size_t>(B) * H; ++i) { _ffn[i] += _cur[i]; }
        // FFN (SwiGLU)
        rmsnorm(_ffn.data(), B, H, _weights->tensor(DsparkRole::ffn_norm, il), _norm.data());
        project(_weights->tensor(DsparkRole::ffn_gate, il), g.ffn_hidden, H, _norm.data(), B,
                _gate.data());
        project(_weights->tensor(DsparkRole::ffn_up, il), g.ffn_hidden, H, _norm.data(), B,
                _up.data());
        for (size_t i = 0u; i < static_cast<size_t>(B) * g.ffn_hidden; ++i)
        {
            const double gv = _gate[i];
            _gate[i] = gv / (1.0 + std::exp(-gv)) * _up[i];
        }
        project(_weights->tensor(DsparkRole::ffn_down, il), H, g.ffn_hidden, _gate.data(), B,
                _cur.data());
        for (size_t i = 0u; i < static_cast<size_t>(B) * H; ++i) { _cur[i] += _ffn[i]; }
    }
    rmsnorm(_cur.data(), B, H, _weights->tensor(DsparkRole::output_norm, 0u), _hidden.data());
    // LM head (borrowed): base logits over [0, vocab).
    project(_tables.output.data(), g.vocab, H, _hidden.data(), B, _base.data());
    return Status::success();
}

Status DsparkRefSession::draft_block(uint32_t anchor_token, uint32_t drafts,
                                     luisa::vector<uint32_t> &tokens_out,
                                     luisa::vector<float> *final_logits_out) noexcept
{
    const auto &g = _weights->geometry;
    if (drafts < 2u || drafts > g.block_size)
    {
        return err(StatusCode::invalid_argument, "drafts must be in [2, block_size]");
    }
    if (auto s = run_block(anchor_token, drafts); !s.ok()) { return s; }
    const uint32_t H = g.hidden, R = g.markov_rank, V = g.vocab, B = drafts;
    const float *w1 = _weights->tensor(DsparkRole::markov_w1, 0u);
    const float *w2 = _weights->tensor(DsparkRole::markov_w2, 0u);
    const float *w2b = _weights->tensor(DsparkRole::markov_w2_bias, 0u);
    const float *jp = _weights->tensor(DsparkRole::joint_proj, 0u);
    const float *jb = _weights->tensor(DsparkRole::joint_proj_bias, 0u);
    std::fill(_state.begin(), _state.end(), 0.0);
    _drafted.clear();
    uint32_t prev = anchor_token;
    const double cap = static_cast<double>(g.softcap);
    for (uint32_t i = 1u; i < B; ++i)
    {
        // joint = [state | w1[prev] | hidden_i (+ context_state)]
        std::memcpy(_joint.data(), _state.data(), R * sizeof(double));
        const float *w1row = w1 + static_cast<size_t>(prev) * R;
        for (uint32_t r = 0u; r < R; ++r) { _joint[R + r] = static_cast<double>(w1row[r]); }
        const double *hi = _hidden.data() + static_cast<size_t>(i) * H;
        for (uint32_t h = 0u; h < H; ++h) { _joint[2u * R + h] = hi[h]; }
        // features = [hidden_i | context_state] in both variants.
        for (uint32_t h = 0u; h < H; ++h) { _joint[2u * R + H + h] = _context_state[h]; }
        project(jp, 3u * R, g.joint_cols(), _joint.data(), 1u, _gru.data());
        for (uint32_t r = 0u; r < 3u * R; ++r) { _gru[r] += static_cast<double>(jb[r]); }
        for (uint32_t r = 0u; r < R; ++r)
        {
            const double gate = 1.0 / (1.0 + std::exp(-_gru[r]));
            const double cand = std::tanh(_gru[R + r]);
            _state[r] = gate * _state[r] + (1.0 - gate) * cand;
        }
        // bias: mainline w2 @ tanh(gru[2R:3R]) + b; unsloth fused head
        // LM_head @ (hidden_out @ tanh(gru[2R:3R]) + hidden_out_b).
        if (w2 != nullptr)
        {
            for (uint32_t v = 0u; v < V; ++v)
            {
                double acc = w2b != nullptr ? static_cast<double>(w2b[v]) : 0.0;
                const float *row = w2 + static_cast<size_t>(v) * R;
                for (uint32_t r = 0u; r < R; ++r)
                {
                    acc += static_cast<double>(row[r]) * std::tanh(_gru[2u * R + r]);
                }
                _bias[v] = acc;
            }
        }
        else
        {
            const float *hw = _weights->tensor(DsparkRole::dspark_hidden_out_w, 0u);
            const float *hb = _weights->tensor(DsparkRole::dspark_hidden_out_b, 0u);
            luisa::vector<double> correction(H, 0.0);
            for (uint32_t h = 0u; h < H; ++h)
            {
                double acc = static_cast<double>(hb[h]);
                const float *row = hw + static_cast<size_t>(h) * R;
                for (uint32_t r = 0u; r < R; ++r)
                {
                    acc += static_cast<double>(row[r]) * std::tanh(_gru[2u * R + r]);
                }
                correction[h] = acc;
            }
            for (uint32_t v = 0u; v < V; ++v)
            {
                const float *row = _tables.output.data() + static_cast<size_t>(v) * H;
                double acc = 0.0;
                for (uint32_t h = 0u; h < H; ++h) { acc += static_cast<double>(row[h]) * correction[h]; }
                _bias[v] = acc;
            }
        }
        // col = softcap(base_i + bias)
        const double *base_i = _base.data() + static_cast<size_t>(i) * V;
        uint32_t best = 0u;
        double best_value = -1.0e300;
        for (uint32_t v = 0u; v < V; ++v)
        {
            double x = base_i[v] + _bias[v];
            if (cap > 0.0) { x = cap * std::tanh(x / cap); }
            _col[v] = x;
            if (x > best_value)
            {
                best_value = x;
                best = v;
            }
        }
        _drafted.push_back(best);
        prev = best;
    }
    tokens_out = _drafted;
    if (final_logits_out != nullptr)
    {
        final_logits_out->assign(static_cast<size_t>(V), 0.0f);
        for (uint32_t v = 0u; v < V; ++v)
        {
            (*final_logits_out)[v] = static_cast<float>(_col[v]);
        }
    }
    return Status::success();
}

Status DsparkRefSession::anchor_logits(luisa::vector<float> &out) const noexcept
{
    const uint32_t V = _weights->geometry.vocab;
    out.assign(static_cast<size_t>(V), 0.0f);
    for (uint32_t v = 0u; v < V; ++v)
    {
        out[v] = static_cast<float>(_base[v]);// slot 0 of the last block
    }
    return Status::success();
}

}// namespace luisa::inkling2
