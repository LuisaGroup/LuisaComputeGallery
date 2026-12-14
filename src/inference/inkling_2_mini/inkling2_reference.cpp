// Inkling-2-Mini -- FP64 reference oracles and the full looped reference session.
#include "inference/inkling_2_mini/inkling2_reference.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace luisa::inkling2
{

namespace
{

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

[[nodiscard]] double dot(const double *a, const double *b, uint32_t n) noexcept
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; ++i)
    {
        sum += a[i] * b[i];
    }
    return sum;
}

[[nodiscard]] double unit_rms_scale(const double *x, uint32_t n, double eps) noexcept
{
    double sum = 0.0;
    for (uint32_t i = 0u; i < n; ++i)
    {
        sum += x[i] * x[i];
    }
    return 1.0 / std::sqrt(sum / static_cast<double>(n) + eps);
}

[[nodiscard]] double sigmoid(double x) noexcept
{
    if (x >= 0.0)
    {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

}// namespace

uint32_t inkling2_swa_ring_capacity(const Inkling2Geometry &geometry, uint32_t max_context,
                                    uint32_t max_prefill_chunk) noexcept
{
    const uint64_t wanted = static_cast<uint64_t>(geometry.sliding_window_size) + max_prefill_chunk;
    const uint64_t aligned = (wanted + 63ull) & ~63ull;
    return static_cast<uint32_t>(aligned < max_context ? aligned : max_context);
}

// ---------------------------------------------------------------------------
// Standalone oracles.
// ---------------------------------------------------------------------------
void ref_inkling2_rmsnorm(const double *x, uint32_t rows, uint32_t dim, const float *weight,
                          double eps, double *y) noexcept
{
    for (uint32_t r = 0u; r < rows; ++r)
    {
        const double *src = x + static_cast<size_t>(r) * dim;
        const double scale = unit_rms_scale(src, dim, eps);
        double *dst = y + static_cast<size_t>(r) * dim;
        for (uint32_t d = 0u; d < dim; ++d)
        {
            dst[d] = src[d] * scale * (weight == nullptr ? 1.0 : static_cast<double>(weight[d]));
        }
    }
}

void ref_inkling2_attn_res_mix(const double *states, uint32_t num_states, uint32_t rows,
                               uint32_t dim, const float *query, uint32_t n_queries,
                               double *out) noexcept
{
    constexpr double eps = 1.0e-6;
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(dim));
    luisa::vector<double> normed(static_cast<size_t>(num_states) * rows * dim, 0.0);
    for (uint32_t s = 0u; s < num_states; ++s)
    {
        ref_inkling2_rmsnorm(states + static_cast<size_t>(s) * rows * dim, rows, dim, nullptr,
                             eps, normed.data() + static_cast<size_t>(s) * rows * dim);
    }
    luisa::vector<double> score(num_states, 0.0);
    for (uint32_t q = 0u; q < n_queries; ++q)
    {
        const float *query_row = query + static_cast<size_t>(q) * dim;
        for (uint32_t t = 0u; t < rows; ++t)
        {
            double max_score = -1.0e300;
            for (uint32_t s = 0u; s < num_states; ++s)
            {
                const double *state = normed.data() + (static_cast<size_t>(s) * rows + t) * dim;
                double sum = 0.0;
                for (uint32_t d = 0u; d < dim; ++d)
                {
                    sum += state[d] * static_cast<double>(query_row[d]);
                }
                score[s] = sum * inv_sqrt_dim;
                max_score = score[s] > max_score ? score[s] : max_score;
            }
            double total = 0.0;
            for (uint32_t s = 0u; s < num_states; ++s)
            {
                score[s] = std::exp(score[s] - max_score);
                total += score[s];
            }
            const double inv_total = total > 0.0 ? 1.0 / total : 0.0;
            double *dst = out + (static_cast<size_t>(q) * rows + t) * dim;
            for (uint32_t d = 0u; d < dim; ++d)
            {
                dst[d] = 0.0;
            }
            for (uint32_t s = 0u; s < num_states; ++s)
            {
                const double p = score[s] * inv_total;
                const double *state = normed.data() + (static_cast<size_t>(s) * rows + t) * dim;
                for (uint32_t d = 0u; d < dim; ++d)
                {
                    dst[d] += p * state[d];
                }
            }
        }
    }
}

void ref_inkling2_loop_control(const double *x, const double *msg, uint32_t rows, uint32_t dim,
                               const float *ctrl_down, const float *ctrl_gain,
                               const float *ctrl_forget, uint32_t rank, double eps,
                               double *out) noexcept
{
    luisa::vector<double> concat(static_cast<size_t>(2u) * dim, 0.0);
    luisa::vector<double> h(rank, 0.0);
    for (uint32_t t = 0u; t < rows; ++t)
    {
        const double *xr = x + static_cast<size_t>(t) * dim;
        const double *mr = msg + static_cast<size_t>(t) * dim;
        const double sx = unit_rms_scale(xr, dim, eps);
        const double sm = unit_rms_scale(mr, dim, eps);
        for (uint32_t d = 0u; d < dim; ++d)
        {
            concat[d] = xr[d] * sx;
            concat[dim + d] = mr[d] * sm;
        }
        for (uint32_t r = 0u; r < rank; ++r)
        {
            const float *row = ctrl_down + static_cast<size_t>(r) * 2u * dim;
            double sum = 0.0;
            for (uint32_t k = 0u; k < 2u * dim; ++k)
            {
                sum += concat[k] * static_cast<double>(row[k]);
            }
            h[r] = sum;
        }
        double *dst = out + static_cast<size_t>(t) * dim;
        for (uint32_t d = 0u; d < dim; ++d)
        {
            const float *gain_row = ctrl_gain + static_cast<size_t>(d) * rank;
            const float *forget_row = ctrl_forget + static_cast<size_t>(d) * rank;
            double gain = 0.0;
            double forget = 0.0;
            for (uint32_t r = 0u; r < rank; ++r)
            {
                gain += h[r] * static_cast<double>(gain_row[r]);
                forget += h[r] * static_cast<double>(forget_row[r]);
            }
            dst[d] = (1.0 - std::tanh(forget)) * xr[d] + std::tanh(gain) * mr[d];
        }
    }
}

void ref_inkling2_shortconv4(const double *x, uint32_t rows, uint32_t channels,
                             const float *w_static, const double *dyn, uint32_t dyn_dim,
                             uint32_t n_dyn_heads, const double *history_in, double *out,
                             double *history_out, uint32_t kernel, bool has_dynamic) noexcept
{
    const uint32_t history_length = kernel - 1u;
    const double inv_scale = has_dynamic ? 1.0 / std::sqrt(2.0 * static_cast<double>(kernel) + 1.0)
                                         : 1.0 / std::sqrt(static_cast<double>(kernel) + 1.0);
    luisa::vector<double> padded(static_cast<size_t>(rows + history_length) * channels, 0.0);
    for (uint32_t j = 0u; j < history_length; ++j)
    {
        for (uint32_t c = 0u; c < channels; ++c)
        {
            padded[static_cast<size_t>(j) * channels + c] =
                history_in == nullptr ? 0.0 : history_in[static_cast<size_t>(j) * channels + c];
        }
    }
    for (uint32_t t = 0u; t < rows; ++t)
    {
        for (uint32_t c = 0u; c < channels; ++c)
        {
            padded[static_cast<size_t>(history_length + t) * channels + c] =
                x[static_cast<size_t>(t) * channels + c];
        }
    }
    for (uint32_t t = 0u; t < rows; ++t)
    {
        for (uint32_t c = 0u; c < channels; ++c)
        {
            double acc = 0.0;
            for (uint32_t j = 0u; j < kernel; ++j)
            {
                acc += padded[static_cast<size_t>(t + j) * channels + c] *
                       static_cast<double>(w_static[static_cast<size_t>(c) * kernel + j]);
            }
            if (has_dynamic && dyn != nullptr && n_dyn_heads > 0u && dyn_dim > 0u)
            {
                const uint32_t head = (c / dyn_dim < n_dyn_heads) ? c / dyn_dim : n_dyn_heads - 1u;
                for (uint32_t lag = 0u; lag < kernel; ++lag)
                {
                    // Dynamic taps are the MIRROR of the static taps: lag 0 is the
                    // current token (section 3.4 item 4).
                    acc += padded[static_cast<size_t>(t + (kernel - 1u - lag)) * channels + c] *
                           dyn[(static_cast<size_t>(t) * n_dyn_heads + head) * kernel + lag];
                }
            }
            out[static_cast<size_t>(t) * channels + c] =
                (x[static_cast<size_t>(t) * channels + c] + acc) * inv_scale;
        }
    }
    if (history_out != nullptr)
    {
        for (uint32_t j = 0u; j < history_length; ++j)
        {
            for (uint32_t c = 0u; c < channels; ++c)
            {
                history_out[static_cast<size_t>(j) * channels + c] =
                    padded[static_cast<size_t>(rows + j) * channels + c];
            }
        }
    }
}

void ref_inkling2_rel_attention(const double *q, const double *k_cache, const double *v_cache,
                                uint32_t kv_dim, uint32_t head_dim, uint32_t n_head,
                                uint32_t n_kv_head, uint32_t q_head, uint32_t pos_q,
                                uint32_t k_begin, const double *bias_row, uint32_t rel_extent,
                                double *out_head) noexcept
{
    const uint32_t group = n_kv_head == 0u ? 1u : n_head / n_kv_head;
    const uint32_t kv_head = q_head / group;
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(head_dim));
    const double *q_head_ptr = q + static_cast<size_t>(q_head) * head_dim;
    luisa::vector<double> acc(head_dim, 0.0);
    double running_max = 0.0;// the zero sink starts the online softmax
    double running_sum = 1.0;
    for (uint32_t k = k_begin; k <= pos_q; ++k)
    {
        const uint32_t distance = pos_q - k;
        const uint32_t bias_index = distance < rel_extent ? distance : rel_extent;
        const double *k_head_ptr = k_cache + static_cast<size_t>(k) * kv_dim +
                                   static_cast<size_t>(kv_head) * head_dim;
        const double score = dot(q_head_ptr, k_head_ptr, head_dim) * inv_sqrt_dim +
                             bias_row[bias_index];
        if (score > running_max)
        {
            const double correction = std::exp(running_max - score);
            running_sum *= correction;
            for (uint32_t d = 0u; d < head_dim; ++d)
            {
                acc[d] *= correction;
            }
            running_max = score;
        }
        const double p = std::exp(score - running_max);
        running_sum += p;
        const double *v_head_ptr = v_cache + static_cast<size_t>(k) * kv_dim +
                                   static_cast<size_t>(kv_head) * head_dim;
        for (uint32_t d = 0u; d < head_dim; ++d)
        {
            acc[d] += p * v_head_ptr[d];
        }
    }
    const double inv_sum = running_sum != 0.0 ? 1.0 / running_sum : 0.0;
    for (uint32_t d = 0u; d < head_dim; ++d)
    {
        out_head[d] = acc[d] * inv_sum;
    }
}

void ref_inkling2_moe_router_topk(const float *logits, const float *bias, uint32_t experts,
                                  uint32_t top_k, float route_scale, uint32_t *indices_out,
                                  double *weights_out) noexcept
{
    luisa::vector<double> probs(experts, 0.0);
    luisa::vector<double> sel(experts, 0.0);
    luisa::vector<bool> taken(experts, false);
    for (uint32_t e = 0u; e < experts; ++e)
    {
        probs[e] = sigmoid(static_cast<double>(logits[e]));
        sel[e] = probs[e] + (bias == nullptr ? 0.0 : static_cast<double>(bias[e]));
    }
    double sum = 0.0;
    for (uint32_t k = 0u; k < top_k; ++k)
    {
        uint32_t best = 0u;
        double best_value = -1.0e300;
        for (uint32_t e = 0u; e < experts; ++e)
        {
            if (taken[e])
            {
                continue;
            }
            if (sel[e] > best_value)// strict: lowest index wins a tie
            {
                best_value = sel[e];
                best = e;
            }
        }
        taken[best] = true;
        indices_out[k] = best;
        weights_out[k] = probs[best];// UNBIASED probability
        sum += probs[best];
    }
    const double denom = sum + 1.0e-20;
    const double scale = static_cast<double>(route_scale) / denom;
    for (uint32_t k = 0u; k < top_k; ++k)
    {
        weights_out[k] *= scale;
    }
}

void ref_inkling2_situ(const double *gate_up, uint32_t rows, uint32_t intermediate,
                       float beta, float linear_beta, double *out) noexcept
{
    const double b = static_cast<double>(beta);
    const double lb = static_cast<double>(linear_beta);
    for (uint32_t r = 0u; r < rows; ++r)
    {
        const double *src = gate_up + static_cast<size_t>(r) * 2u * intermediate;
        double *dst = out + static_cast<size_t>(r) * intermediate;
        for (uint32_t i = 0u; i < intermediate; ++i)
        {
            const double g = src[i];
            const double u = src[intermediate + i];
            const double act_g = b * std::tanh(g / b) * sigmoid(g);
            const double act_u = lb > 0.0 ? lb * std::tanh(u / lb) : u;
            dst[i] = act_g * act_u;
        }
    }
}

void ref_inkling2_logit_softcap(double *logits, uint32_t count, float cap) noexcept
{
    if (!(cap > 0.0f))
    {
        return;
    }
    const double c = static_cast<double>(cap);
    for (uint32_t i = 0u; i < count; ++i)
    {
        logits[i] = c * std::tanh(logits[i] / c);
    }
}

// ---------------------------------------------------------------------------
// Full reference session.
// ---------------------------------------------------------------------------
Result<Inkling2MockRefSession::Ptr> Inkling2MockRefSession::create(const Inkling2HostWeights &weights,
                                                                 uint32_t max_context,
                                                                 uint32_t max_prefill_chunk) noexcept
{
    const auto &g = weights.geometry;
    if (auto s = g.validate(); !s.ok())
    {
        return Result<Ptr>::failure(s);
    }
    if (max_context == 0u || max_prefill_chunk == 0u || max_prefill_chunk > max_context)
    {
        return Result<Ptr>::failure(err(StatusCode::invalid_argument,
                                        "max_context/max_prefill_chunk are invalid"));
    }
    Ptr session{new (luisa::allocate_with_allocator<Inkling2MockRefSession>()) Inkling2MockRefSession{}};
    session->_weights = &weights;
    session->_geometry = g;
    session->_max_context = max_context;
    session->_max_prefill_chunk = max_prefill_chunk;
    const uint32_t T = max_prefill_chunk;
    const uint32_t H = g.hidden_size;
    const uint32_t Q = g.q_dim();
    const uint32_t KV = g.kv_dim();
    const uint32_t R = g.rel_dim();
    const uint32_t C = g.conv_channels();
    session->_cur.assign(static_cast<size_t>(T) * H, 0.0);
    session->_inp_sa.assign(static_cast<size_t>(T) * H, 0.0);
    session->_ffn_inp.assign(static_cast<size_t>(T) * H, 0.0);
    session->_prelude.assign(static_cast<size_t>(T) * H, 0.0);
    session->_blocks.assign(static_cast<size_t>(g.num_blocks()) * T * H, 0.0);
    session->_prelude_blocks.assign(static_cast<size_t>(g.num_blocks()) * T * H, 0.0);
    session->_bank.assign(static_cast<size_t>(g.max_bank_blocks()) * T * H, 0.0);
    session->_bank_out.assign(static_cast<size_t>(T) * H, 0.0);
    session->_messages.assign(static_cast<size_t>(4u) * T * H, 0.0);
    session->_mix_out.assign(static_cast<size_t>(4u) * T * H, 0.0);
    session->_mix_states.assign(static_cast<size_t>(g.num_blocks() + 1u) * T * H, 0.0);
    session->_state_ptrs.reserve(g.num_blocks() + 1u);
    session->_tau.assign(T, 1.0);
    for (auto &buffer : session->_attn_in)
    {
        buffer.assign(static_cast<size_t>(T) * H, 0.0);
    }
    session->_q.assign(static_cast<size_t>(T) * Q, 0.0);
    session->_k.assign(static_cast<size_t>(T) * KV, 0.0);
    session->_v.assign(static_cast<size_t>(T) * KV, 0.0);
    session->_conv_kv.assign(static_cast<size_t>(T) * KV, 0.0);
    session->_r.assign(static_cast<size_t>(T) * R, 0.0);
    session->_sinks.assign(static_cast<size_t>(T) * g.num_attention_heads, 0.0);
    session->_gate.assign(static_cast<size_t>(T) * Q, 0.0);
    session->_dyn.assign(static_cast<size_t>(T) * g.sconv_kernel_size * g.num_kv_heads, 0.0);
    session->_conv_scratch.assign(static_cast<size_t>(T) * C, 0.0);
    session->_hist_scratch.assign(static_cast<size_t>(g.conv_history_length()) * C, 0.0);
    session->_attn_out.assign(static_cast<size_t>(T) * Q, 0.0);
    session->_attn_acc.assign(g.head_dim, 0.0);
    session->_bias.assign(static_cast<size_t>(T) * g.num_attention_heads * (g.rel_extent + 1u), 0.0);
    session->_moe_x.assign(static_cast<size_t>(T) * H, 0.0);
    session->_moe_logits.assign(static_cast<size_t>(T) * g.moe_num_experts, 0.0);
    session->_moe_out.assign(static_cast<size_t>(T) * H, 0.0);
    session->_expert_gu.assign(static_cast<size_t>(T) * g.gate_up_cols(), 0.0);
    session->_expert_act.assign(static_cast<size_t>(T) * g.moe_intermediate_size, 0.0);
    session->_expert_y.assign(static_cast<size_t>(T) * H, 0.0);
    session->_router_indices.assign(static_cast<size_t>(T) * g.moe_top_k, 0u);
    session->_router_weights.assign(static_cast<size_t>(T) * g.moe_top_k, 0.0);
    session->_logits.assign(g.vocab_size_unpadded, 0.0);

    const uint32_t swa_capacity = inkling2_swa_ring_capacity(g, max_context, max_prefill_chunk);
    session->_k_cache.resize(g.num_virtual_layers());
    session->_v_cache.resize(g.num_virtual_layers());
    for (uint32_t il = 0u; il < g.num_virtual_layers(); ++il)
    {
        const uint32_t capacity = g.is_swa_virtual(il) ? swa_capacity : max_context;
        session->_k_cache[il].assign(static_cast<size_t>(capacity) * KV, 0.0);
        session->_v_cache[il].assign(static_cast<size_t>(capacity) * KV, 0.0);
    }
    session->_conv_history.assign(static_cast<size_t>(g.num_virtual_layers()) *
                                      g.conv_history_length() * C,
                                  0.0);
    return Result<Ptr>::success(std::move(session));
}

Status Inkling2MockRefSession::reset() noexcept
{
    _position = 0u;
    _layer_visits = 0u;
    _num_blocks = 0u;
    _num_prelude_blocks = 0u;
    _bank_count = 0u;
    for (auto &cache : _k_cache)
    {
        std::fill(cache.begin(), cache.end(), 0.0);
    }
    for (auto &cache : _v_cache)
    {
        std::fill(cache.begin(), cache.end(), 0.0);
    }
    std::fill(_conv_history.begin(), _conv_history.end(), 0.0);
    return Status::success();
}

uint32_t Inkling2MockRefSession::kv_index(uint32_t il, uint32_t pos) const noexcept
{
    if (!_geometry.is_swa_virtual(il))
    {
        return pos;
    }
    const uint32_t capacity = inkling2_swa_ring_capacity(_geometry, _max_context, _max_prefill_chunk);
    return capacity == 0u ? 0u : pos % capacity;
}

void Inkling2MockRefSession::project(const float *weight, uint32_t rows, uint32_t cols,
                                     const double *x, uint32_t row_count, double *y) const noexcept
{
    for (uint32_t m = 0u; m < row_count; ++m)
    {
        const double *xr = x + static_cast<size_t>(m) * cols;
        double *yr = y + static_cast<size_t>(m) * rows;
        for (uint32_t n = 0u; n < rows; ++n)
        {
            const float *wr = weight + static_cast<size_t>(n) * cols;
            double sum = 0.0;
            for (uint32_t k = 0u; k < cols; ++k)
            {
                sum += xr[k] * static_cast<double>(wr[k]);
            }
            yr[n] = sum;
        }
    }
}

void Inkling2MockRefSession::load_history(uint32_t il, uint32_t channel_offset, uint32_t channels,
                                          double *out) const noexcept
{
    const auto &g = _geometry;
    const uint32_t length = g.conv_history_length();
    const uint32_t C = g.conv_channels();
    const double *base = _conv_history.data() + static_cast<size_t>(il) * length * C;
    for (uint32_t j = 0u; j < length; ++j)
    {
        const double *row = base + static_cast<size_t>(j) * C + channel_offset;
        std::memcpy(out + static_cast<size_t>(j) * channels, row,
                    static_cast<size_t>(channels) * sizeof(double));
    }
}

void Inkling2MockRefSession::store_history(uint32_t il, uint32_t channel_offset, uint32_t channels,
                                           const double *in) noexcept
{
    const auto &g = _geometry;
    const uint32_t length = g.conv_history_length();
    const uint32_t C = g.conv_channels();
    double *base = _conv_history.data() + static_cast<size_t>(il) * length * C;
    for (uint32_t j = 0u; j < length; ++j)
    {
        double *row = base + static_cast<size_t>(j) * C + channel_offset;
        std::memcpy(row, in + static_cast<size_t>(j) * channels,
                    static_cast<size_t>(channels) * sizeof(double));
    }
}

Status Inkling2MockRefSession::mix_states(const double *const *states, uint32_t count,
                                          uint32_t token_count, const float *query,
                                          uint32_t n_queries, double *out) noexcept
{
    const uint32_t H = _geometry.hidden_size;
    if (count == 0u || query == nullptr)
    {
        return err(StatusCode::internal_error, "empty depth-mixing state list");
    }
    _mix_states.resize(static_cast<size_t>(count) * token_count * H);
    for (uint32_t s = 0u; s < count; ++s)
    {
        std::memcpy(_mix_states.data() + static_cast<size_t>(s) * token_count * H, states[s],
                    static_cast<size_t>(token_count) * H * sizeof(double));
    }
    ref_inkling2_attn_res_mix(_mix_states.data(), count, token_count, H, query, n_queries, out);
    return Status::success();
}

Status Inkling2MockRefSession::mix_blocks(uint32_t num_blocks, const double *cur,
                                          uint32_t token_count, const float *query,
                                          uint32_t n_queries, double *out) noexcept
{
    const uint32_t H = _geometry.hidden_size;
    _state_ptrs.clear();
    for (uint32_t b = 0u; b < num_blocks; ++b)
    {
        _state_ptrs.push_back(_blocks.data() + static_cast<size_t>(b) * token_count * H);
    }
    _state_ptrs.push_back(cur);
    return mix_states(_state_ptrs.data(), num_blocks + 1u, token_count, query, n_queries, out);
}

// ---------------------------------------------------------------------------
// Per-layer attention sub-block (section 3.5).
// ---------------------------------------------------------------------------
Status Inkling2MockRefSession::run_attention(uint32_t pass, uint32_t ip, uint32_t il,
                                             uint32_t T) noexcept
{
    const auto &g = _geometry;
    const auto &w = *_weights;
    const uint32_t H = g.hidden_size;
    const uint32_t Q = g.q_dim();
    const uint32_t KV = g.kv_dim();
    const uint32_t D = g.head_dim;
    const uint32_t R = g.rel_dim();
    const uint32_t NH = g.num_attention_heads;
    const uint32_t NKV = g.num_kv_heads;
    const uint32_t KERNEL = g.sconv_kernel_size;
    const bool is_swa = g.is_swa_layer(ip);
    const bool core_control = pass > 0u && g.is_core_layer(ip);
    const double eps = static_cast<double>(g.rms_norm_eps);

    auto require = [](const float *p, const char *name) -> Status {
        return p == nullptr ? err(StatusCode::internal_error, "missing weight", name) : Status::success();
    };

    // ---- 2. AttnRes pre-mix ------------------------------------------------
    if (ip == 0u)
    {
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            std::memcpy(_attn_in[j].data(), _cur.data(), static_cast<size_t>(T) * H * sizeof(double));
        }
    }
    else
    {
        const float *query = w.tensor(Inkling2TensorRole::attn_res_query, ip);
        if (auto s = require(query, "attn_res_query"); !s.ok())
        {
            return s;
        }
        const uint32_t n_queries = is_swa ? 1u : 3u;
        if (auto s = mix_blocks(_num_blocks, _cur.data(), T, query, n_queries, _mix_out.data()); !s.ok())
        {
            return s;
        }
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            const uint32_t source = is_swa ? 0u : j;
            std::memcpy(_attn_in[j].data(),
                        _mix_out.data() + static_cast<size_t>(source) * T * H,
                        static_cast<size_t>(T) * H * sizeof(double));
        }
    }

    // ---- 3. Cross-pass control --------------------------------------------
    if (core_control)
    {
        static constexpr Inkling2TensorRole down_roles[3] = {
            Inkling2TensorRole::loop_q_ctrl_down, Inkling2TensorRole::loop_k_ctrl_down,
            Inkling2TensorRole::loop_v_ctrl_down};
        static constexpr Inkling2TensorRole gain_roles[3] = {
            Inkling2TensorRole::loop_q_ctrl_gain, Inkling2TensorRole::loop_k_ctrl_gain,
            Inkling2TensorRole::loop_v_ctrl_gain};
        static constexpr Inkling2TensorRole forget_roles[3] = {
            Inkling2TensorRole::loop_q_ctrl_forget, Inkling2TensorRole::loop_k_ctrl_forget,
            Inkling2TensorRole::loop_v_ctrl_forget};
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            const float *down = w.tensor(down_roles[j], ip);
            const float *gain = w.tensor(gain_roles[j], ip);
            const float *forget = w.tensor(forget_roles[j], ip);
            if (down == nullptr || gain == nullptr || forget == nullptr)
            {
                return err(StatusCode::internal_error, "missing loop control weight",
                           luisa::string{inkling2_tensor_role_name(down_roles[j])});
            }
            ref_inkling2_loop_control(_attn_in[j].data(),
                                      _messages.data() + static_cast<size_t>(j) * T * H,
                                      T, H, down, gain, forget, g.loop_gate_rank, eps,
                                      _attn_in[j].data());
        }
    }

    // ---- 4. Input norms ---------------------------------------------------
    if (is_swa && pass == 0u)
    {
        const float *norm = w.tensor(Inkling2TensorRole::attn_norm, ip);
        if (auto s = require(norm, "attn_norm"); !s.ok())
        {
            return s;
        }
        ref_inkling2_rmsnorm(_attn_in[0].data(), T, H, norm, eps, _attn_in[0].data());
        std::memcpy(_attn_in[1].data(), _attn_in[0].data(), static_cast<size_t>(T) * H * sizeof(double));
        std::memcpy(_attn_in[2].data(), _attn_in[0].data(), static_cast<size_t>(T) * H * sizeof(double));
    }
    else if (is_swa)
    {
        const float *norm = w.tensor(Inkling2TensorRole::attn_norm, ip);
        if (auto s = require(norm, "attn_norm"); !s.ok())
        {
            return s;
        }
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            ref_inkling2_rmsnorm(_attn_in[j].data(), T, H, norm, eps, _attn_in[j].data());
        }
    }
    else
    {
        static constexpr Inkling2TensorRole norm_roles[3] = {
            Inkling2TensorRole::attn_q_inp_norm, Inkling2TensorRole::attn_k_inp_norm,
            Inkling2TensorRole::attn_v_inp_norm};
        for (uint32_t j = 0u; j < 3u; ++j)
        {
            const float *norm = w.tensor(norm_roles[j], ip);
            if (norm == nullptr)
            {
                return err(StatusCode::internal_error, "missing attention input norm",
                           luisa::string{inkling2_tensor_role_name(norm_roles[j])});
            }
            ref_inkling2_rmsnorm(_attn_in[j].data(), T, H, norm, eps, _attn_in[j].data());
        }
    }

    // ---- 5. Projections + shortconvs --------------------------------------
    const float *wq = w.tensor(Inkling2TensorRole::attn_q, ip);
    const float *wk = w.tensor(Inkling2TensorRole::attn_k, ip);
    const float *wv = w.tensor(Inkling2TensorRole::attn_v, ip);
    const float *wrel = w.tensor(Inkling2TensorRole::attn_rel, ip);
    const float *wsink = w.tensor(Inkling2TensorRole::attn_sink_proj, ip);
    const float *wkconv = w.tensor(Inkling2TensorRole::attn_k_conv, ip);
    const float *wvconv = w.tensor(Inkling2TensorRole::attn_v_conv, ip);
    if (wq == nullptr || wk == nullptr || wv == nullptr || wrel == nullptr || wsink == nullptr ||
        wkconv == nullptr || wvconv == nullptr)
    {
        return err(StatusCode::internal_error, "missing attention weight", "attn_{q,k,v,rel,sink,conv}");
    }
    project(wq, Q, H, _attn_in[0].data(), T, _q.data());
    project(wrel, R, H, _attn_in[0].data(), T, _r.data());
    project(wsink, NH, H, _attn_in[0].data(), T, _sinks.data());
    project(wk, KV, H, _attn_in[1].data(), T, _k.data());
    project(wv, KV, H, _attn_in[2].data(), T, _v.data());

    // The shortconv history buffer covers the widest stream of this sub-block
    // (attn_post_conv has H channels, not KV), so size it by conv_channels().
    luisa::vector<double> hist_out(static_cast<size_t>(g.conv_history_length()) * g.conv_channels(), 0.0);
    const bool has_dynamic = !is_swa;
    if (has_dynamic)
    {
        const float *wkproj = w.tensor(Inkling2TensorRole::attn_k_conv_proj, ip);
        if (wkproj == nullptr)
        {
            return err(StatusCode::internal_error, "missing attn_k_conv_proj", "attn_k_conv_proj");
        }
        project(wkproj, KERNEL * NKV, H, _attn_in[1].data(), T, _dyn.data());
    }
    load_history(il, 0u, KV, _hist_scratch.data());
    ref_inkling2_shortconv4(_k.data(), T, KV, wkconv,
                            has_dynamic ? _dyn.data() : nullptr, D, NKV,
                            _hist_scratch.data(), _conv_kv.data(), hist_out.data(), KERNEL,
                            has_dynamic);
    store_history(il, 0u, KV, hist_out.data());
    std::memcpy(_k.data(), _conv_kv.data(), static_cast<size_t>(T) * KV * sizeof(double));

    if (has_dynamic)
    {
        const float *wvproj = w.tensor(Inkling2TensorRole::attn_v_conv_proj, ip);
        if (wvproj == nullptr)
        {
            return err(StatusCode::internal_error, "missing attn_v_conv_proj", "attn_v_conv_proj");
        }
        project(wvproj, KERNEL * NKV, H, _attn_in[2].data(), T, _dyn.data());
    }
    load_history(il, KV, KV, _hist_scratch.data());
    ref_inkling2_shortconv4(_v.data(), T, KV, wvconv,
                            has_dynamic ? _dyn.data() : nullptr, D, NKV,
                            _hist_scratch.data(), _conv_kv.data(), hist_out.data(), KERNEL,
                            has_dynamic);
    store_history(il, KV, KV, hist_out.data());
    std::memcpy(_v.data(), _conv_kv.data(), static_cast<size_t>(T) * KV * sizeof(double));

    // ---- 6. Head-wise clipping, V norm and tau scaling ---------------------
    const float *q_clip = w.tensor(Inkling2TensorRole::attn_q_clip, ip);
    const float *rel_clip = w.tensor(Inkling2TensorRole::attn_rel_clip, ip);
    if (q_clip == nullptr || rel_clip == nullptr)
    {
        return err(StatusCode::internal_error, "missing attention clip weight", "attn_q_clip/rel_clip");
    }
    const double qk_clip = static_cast<double>(g.qk_l2_clip);
    const double rel_clip_value = static_cast<double>(g.rel_l2_clip);
    for (uint32_t t = 0u; t < T; ++t)
    {
        const double tau = is_swa ? 1.0 : static_cast<double>(_tau[t]);
        for (uint32_t h = 0u; h < NH; ++h)
        {
            double *qh = _q.data() + (static_cast<size_t>(t) * NH + h) * D;
            const float *scale = q_clip + static_cast<size_t>(h) * D;
            for (uint32_t d = 0u; d < D; ++d)
            {
                qh[d] *= static_cast<double>(scale[d]);
            }
            const double norm = std::sqrt(dot(qh, qh, D));
            if (norm > qk_clip)
            {
                const double k = qk_clip / norm;
                for (uint32_t d = 0u; d < D; ++d)
                {
                    qh[d] *= k;
                }
            }
            if (!is_swa)
            {
                for (uint32_t d = 0u; d < D; ++d)
                {
                    qh[d] *= tau;
                }
            }
            double *rh = _r.data() + (static_cast<size_t>(t) * NH + h) * g.d_rel;
            const float *rscale = rel_clip + static_cast<size_t>(h) * g.d_rel;
            for (uint32_t d = 0u; d < g.d_rel; ++d)
            {
                rh[d] *= static_cast<double>(rscale[d]);
            }
            const double rnorm = std::sqrt(dot(rh, rh, g.d_rel));
            if (rnorm > rel_clip_value)
            {
                const double k = rel_clip_value / rnorm;
                for (uint32_t d = 0u; d < g.d_rel; ++d)
                {
                    rh[d] *= k;
                }
            }
            if (!is_swa)
            {
                for (uint32_t d = 0u; d < g.d_rel; ++d)
                {
                    rh[d] *= tau;
                }
            }
        }
        for (uint32_t h = 0u; h < NKV; ++h)
        {
            double *kh = _k.data() + (static_cast<size_t>(t) * NKV + h) * D;
            const double knorm = std::sqrt(dot(kh, kh, D));
            if (knorm > qk_clip)
            {
                const double k = qk_clip / knorm;
                for (uint32_t d = 0u; d < D; ++d)
                {
                    kh[d] *= k;
                }
            }
            double *vh = _v.data() + (static_cast<size_t>(t) * NKV + h) * D;
            const double scale = unit_rms_scale(vh, D, eps);
            for (uint32_t d = 0u; d < D; ++d)
            {
                vh[d] *= scale;
            }
        }
    }

    // ---- 7. KV append -----------------------------------------------------
    for (uint32_t t = 0u; t < T; ++t)
    {
        const uint32_t pos = _position + t;
        const uint32_t slot = kv_index(il, pos);
        auto &k_cache = _k_cache[il];
        auto &v_cache = _v_cache[il];
        std::memcpy(k_cache.data() + static_cast<size_t>(slot) * KV,
                    _k.data() + static_cast<size_t>(t) * KV,
                    static_cast<size_t>(KV) * sizeof(double));
        std::memcpy(v_cache.data() + static_cast<size_t>(slot) * KV,
                    _v.data() + static_cast<size_t>(t) * KV,
                    static_cast<size_t>(KV) * sizeof(double));
    }

    // ---- 8. Relative bias + zero-sink attention ---------------------------
    const float *rel_bias = w.tensor(Inkling2TensorRole::attn_rel_bias, ip);
    if (rel_bias == nullptr)
    {
        return err(StatusCode::internal_error, "missing attn_rel_bias", "attn_rel_bias");
    }
    const uint32_t EREL = g.rel_extent;
    for (uint32_t t = 0u; t < T; ++t)
    {
        for (uint32_t h = 0u; h < NH; ++h)
        {
            const double *rh = _r.data() + (static_cast<size_t>(t) * NH + h) * g.d_rel;
            const double sink = _sinks[static_cast<size_t>(t) * NH + h];
            double *bias = _bias.data() + (static_cast<size_t>(t) * NH + h) * (EREL + 1u);
            for (uint32_t d = 0u; d < EREL; ++d)
            {
                const float *row = rel_bias + static_cast<size_t>(d) * g.d_rel;
                double sum = 0.0;
                for (uint32_t i = 0u; i < g.d_rel; ++i)
                {
                    sum += rh[i] * static_cast<double>(row[i]);
                }
                bias[d] = sum - sink;
            }
            bias[EREL] = -sink;
        }
    }

    const uint32_t group = NH / NKV;
    const double inv_sqrt_dim = 1.0 / std::sqrt(static_cast<double>(D));
    const auto &k_cache = _k_cache[il];
    const auto &v_cache = _v_cache[il];
    for (uint32_t t = 0u; t < T; ++t)
    {
        const uint32_t pos_q = _position + t;
        const uint32_t k_begin = is_swa
                                     ? (pos_q + 1u > g.sliding_window_size ? pos_q + 1u - g.sliding_window_size : 0u)
                                     : 0u;
        for (uint32_t h = 0u; h < NH; ++h)
        {
            const uint32_t kv_head = h / group;
            const double *qh = _q.data() + (static_cast<size_t>(t) * NH + h) * D;
            const double *bias = _bias.data() + (static_cast<size_t>(t) * NH + h) * (EREL + 1u);
            double running_max = 0.0;
            double running_sum = 1.0;
            std::fill(_attn_acc.begin(), _attn_acc.end(), 0.0);
            for (uint32_t k = k_begin; k <= pos_q; ++k)
            {
                const uint32_t slot = kv_index(il, k);
                const double *kh = k_cache.data() + static_cast<size_t>(slot) * KV +
                                   static_cast<size_t>(kv_head) * D;
                const uint32_t distance = pos_q - k;
                const uint32_t bias_index = distance < EREL ? distance : EREL;
                const double score = dot(qh, kh, D) * inv_sqrt_dim + bias[bias_index];
                if (score > running_max)
                {
                    const double correction = std::exp(running_max - score);
                    running_sum *= correction;
                    for (uint32_t d = 0u; d < D; ++d)
                    {
                        _attn_acc[d] *= correction;
                    }
                    running_max = score;
                }
                const double p = std::exp(score - running_max);
                running_sum += p;
                const double *vh = v_cache.data() + static_cast<size_t>(slot) * KV +
                                   static_cast<size_t>(kv_head) * D;
                for (uint32_t d = 0u; d < D; ++d)
                {
                    _attn_acc[d] += p * vh[d];
                }
            }
            const double inv_sum = running_sum != 0.0 ? 1.0 / running_sum : 0.0;
            double *out_head = _attn_out.data() + (static_cast<size_t>(t) * Q) +
                               static_cast<size_t>(h) * D;
            for (uint32_t d = 0u; d < D; ++d)
            {
                out_head[d] = _attn_acc[d] * inv_sum;
            }
        }
    }

    // ---- 9. Output gate, projection, post-conv, block boundary -------------
    const float *wgate = w.tensor(Inkling2TensorRole::attn_gate, ip);
    const float *wo = w.tensor(Inkling2TensorRole::attn_o, ip);
    const float *post_conv = w.tensor(Inkling2TensorRole::attn_post_conv, ip);
    if (wgate == nullptr || wo == nullptr || post_conv == nullptr)
    {
        return err(StatusCode::internal_error, "missing attention output weight", "attn_gate/output/post_conv");
    }
    project(wgate, Q, H, _attn_in[0].data(), T, _gate.data());
    for (uint32_t i = 0u; i < static_cast<size_t>(T) * Q; ++i)
    {
        _attn_out[i] *= sigmoid(_gate[i]);
    }
    project(wo, H, Q, _attn_out.data(), T, _conv_scratch.data());
    const uint32_t post_offset = 2u * KV;
    load_history(il, post_offset, H, _hist_scratch.data());
    ref_inkling2_shortconv4(_conv_scratch.data(), T, H, post_conv, nullptr, 0u, 0u,
                            _hist_scratch.data(), _cur.data(), hist_out.data(), KERNEL, false);
    store_history(il, post_offset, H, hist_out.data());

    if ((ip % g.attn_res_block_size) == 0u)
    {
        if (_num_blocks >= _blocks.size() / (static_cast<size_t>(T) * H))
        {
            return err(StatusCode::internal_error, "AttnRes block stack overflow");
        }
        std::memcpy(_blocks.data() + static_cast<size_t>(_num_blocks) * T * H, _inp_sa.data(),
                    static_cast<size_t>(T) * H * sizeof(double));
        ++_num_blocks;
    }
    else
    {
        for (size_t i = 0u; i < static_cast<size_t>(T) * H; ++i)
        {
            _cur[i] = _inp_sa[i] + _cur[i];
        }
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Per-layer MoE FFN sub-block (section 3.6).
// ---------------------------------------------------------------------------
Status Inkling2MockRefSession::run_moe(uint32_t pass, uint32_t ip, uint32_t il, uint32_t T) noexcept
{
    const auto &g = _geometry;
    const auto &w = *_weights;
    const uint32_t H = g.hidden_size;
    const uint32_t I = g.moe_intermediate_size;
    const uint32_t E = g.moe_num_experts;
    const double eps = static_cast<double>(g.rms_norm_eps);
    std::memcpy(_ffn_inp.data(), _cur.data(), static_cast<size_t>(T) * H * sizeof(double));

    const float *res_query = w.tensor(Inkling2TensorRole::ffn_res_query, ip);
    if (res_query == nullptr)
    {
        return err(StatusCode::internal_error, "missing ffn_res_query", "ffn_res_query");
    }
    if (auto s = mix_blocks(_num_blocks, _cur.data(), T, res_query, 1u, _mix_out.data()); !s.ok())
    {
        return s;
    }
    std::memcpy(_cur.data(), _mix_out.data(), static_cast<size_t>(T) * H * sizeof(double));

    if (pass > 0u && g.is_core_layer(ip))
    {
        const float *down = w.tensor(Inkling2TensorRole::loop_ffn_ctrl_down, ip);
        const float *gain = w.tensor(Inkling2TensorRole::loop_ffn_ctrl_gain, ip);
        const float *forget = w.tensor(Inkling2TensorRole::loop_ffn_ctrl_forget, ip);
        if (down == nullptr || gain == nullptr || forget == nullptr)
        {
            return err(StatusCode::internal_error, "missing loop ffn control weight", "loop_ffn_ctrl_*");
        }
        ref_inkling2_loop_control(_cur.data(), _messages.data() + static_cast<size_t>(3u) * T * H,
                                  T, H, down, gain, forget, g.loop_gate_rank, eps, _cur.data());
    }

    const float *ffn_norm = w.tensor(Inkling2TensorRole::ffn_norm, ip);
    const float *gate_inp = w.tensor(Inkling2TensorRole::ffn_gate_inp, ip);
    const float *post_conv = w.tensor(Inkling2TensorRole::ffn_post_conv, ip);
    if (ffn_norm == nullptr || gate_inp == nullptr || post_conv == nullptr)
    {
        return err(StatusCode::internal_error, "missing MoE weight", "ffn_norm/gate_inp/post_conv");
    }
    ref_inkling2_rmsnorm(_cur.data(), T, H, ffn_norm, eps, _moe_x.data());

    const float *bias = w.has_expert_bias ? w.tensor(Inkling2TensorRole::exp_probs_b, ip) : nullptr;
    std::fill(_moe_out.begin(), _moe_out.begin() + static_cast<size_t>(T) * H, 0.0);
    luisa::vector<double> router_weights(g.moe_top_k, 0.0);
    luisa::vector<double> logits(E, 0.0);
    luisa::vector<float> logits_f32(E, 0.0f);
    luisa::vector<uint32_t> indices(g.moe_top_k, 0u);
    for (uint32_t t = 0u; t < T; ++t)
    {
        const double *xr = _moe_x.data() + static_cast<size_t>(t) * H;
        for (uint32_t e = 0u; e < E; ++e)
        {
            const float *row = gate_inp + static_cast<size_t>(e) * H;
            double sum = 0.0;
            for (uint32_t k = 0u; k < H; ++k)
            {
                sum += xr[k] * static_cast<double>(row[k]);
            }
            logits[e] = sum;
        }
        for (uint32_t e = 0u; e < E; ++e)
        {
            logits_f32[e] = static_cast<float>(logits[e]);
        }
        ref_inkling2_moe_router_topk(logits_f32.data(), bias, E, g.moe_top_k, g.route_scale,
                                     indices.data(), router_weights.data());
        double *out_row = _moe_out.data() + static_cast<size_t>(t) * H;
        for (uint32_t k = 0u; k < g.moe_top_k; ++k)
        {
            const uint32_t expert = indices[k];
            const float *wgu = w.expert_gate_up(ip, expert);
            const float *wd = w.expert_down(ip, expert);
            if (wgu == nullptr || wd == nullptr)
            {
                return err(StatusCode::internal_error, "missing routed expert weight", "ffn_*_exps");
            }
            // gate_up = x @ Wgu^T over [2I, H]
            for (uint32_t r = 0u; r < g.gate_up_cols(); ++r)
            {
                const float *row = wgu + static_cast<size_t>(r) * H;
                double sum = 0.0;
                for (uint32_t i = 0u; i < H; ++i)
                {
                    sum += xr[i] * static_cast<double>(row[i]);
                }
                _expert_gu[r] = sum;
            }
            ref_inkling2_situ(_expert_gu.data(), 1u, I, g.situ_beta, g.situ_linear_beta,
                              _expert_act.data());
            const double weight = router_weights[k];
            for (uint32_t r = 0u; r < H; ++r)
            {
                const float *row = wd + static_cast<size_t>(r) * I;
                double sum = 0.0;
                for (uint32_t i = 0u; i < I; ++i)
                {
                    sum += _expert_act[i] * static_cast<double>(row[i]);
                }
                out_row[r] += weight * sum;
            }
        }
    }

    const uint32_t offset = 2u * g.kv_dim() + H;
    luisa::vector<double> hist_out(static_cast<size_t>(g.conv_history_length()) * g.conv_channels(), 0.0);
    load_history(il, offset, H, _hist_scratch.data());
    ref_inkling2_shortconv4(_moe_out.data(), T, H, post_conv, nullptr, 0u, 0u,
                            _hist_scratch.data(), _cur.data(), hist_out.data(),
                            g.sconv_kernel_size, false);
    store_history(il, offset, H, hist_out.data());
    for (size_t i = 0u; i < static_cast<size_t>(T) * H; ++i)
    {
        _cur[i] = _ffn_inp[i] + _cur[i];
    }
    return Status::success();
}

Status Inkling2MockRefSession::run_layer(uint32_t pass, uint32_t ip, uint32_t T) noexcept
{
    const auto &g = _geometry;
    const auto &w = *_weights;
    const uint32_t H = g.hidden_size;
    const uint32_t il = g.virtual_layer_slot(pass, ip);
    std::memcpy(_inp_sa.data(), _cur.data(), static_cast<size_t>(T) * H * sizeof(double));

    // Cross-pass messages (pass > 0 only): mix(bank..., bank_out, msg_query).
    if (pass > 0u && g.is_core_layer(ip))
    {
        const float *query = w.tensor(Inkling2TensorRole::loop_msg_query, ip);
        if (query == nullptr)
        {
            return err(StatusCode::internal_error, "missing loop_msg_query", "loop_msg_query");
        }
        const uint32_t bank_blocks = _bank_count;
        if (bank_blocks > g.max_bank_blocks())
        {
            return err(StatusCode::internal_error, "cross-pass bank is too large", "bank");
        }
        _state_ptrs.clear();
        for (uint32_t b = 0u; b < bank_blocks; ++b)
        {
            _state_ptrs.push_back(_bank.data() + static_cast<size_t>(b) * T * H);
        }
        _state_ptrs.push_back(_bank_out.data());
        if (auto s = mix_states(_state_ptrs.data(), bank_blocks + 1u, T, query, 4u,
                                _messages.data());
            !s.ok())
        {
            return s;
        }
    }

    if (auto s = run_attention(pass, ip, il, T); !s.ok())
    {
        return s;
    }
    if (auto s = run_moe(pass, ip, il, T); !s.ok())
    {
        return s;
    }
    ++_layer_visits;
    return Status::success();
}

Status Inkling2MockRefSession::run(luisa::span<const uint32_t> tokens,
                                   luisa::vector<float> *logits_out) noexcept
{
    const auto &g = _geometry;
    const auto &w = *_weights;
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    const uint32_t H = g.hidden_size;
    if (T == 0u)
    {
        return err(StatusCode::invalid_argument, "empty token batch");
    }
    if (T > _max_prefill_chunk)
    {
        return err(StatusCode::invalid_argument, "token batch exceeds max_prefill_chunk",
                   std::to_string(T).c_str());
    }
    if (_position + T > _max_context)
    {
        return err(StatusCode::out_of_memory, "context window exceeded", std::to_string(_position + T).c_str());
    }
    for (uint32_t t = 0u; t < T; ++t)
    {
        if (tokens[t] >= g.vocab_size_unpadded)
        {
            return err(StatusCode::invalid_argument, "token id outside the vocabulary",
                       std::to_string(tokens[t]).c_str());
        }
    }
    _current_tokens = T;
    for (uint32_t t = 0u; t < T; ++t)
    {
        _tau[t] = static_cast<double>(g.position_log_scale(_position + t));
    }

    // ---- embedding + token norm -------------------------------------------
    const float *embd = w.tensor(Inkling2TensorRole::token_embd, kInkling2GlobalLayer);
    const float *tok_norm = w.tensor(Inkling2TensorRole::token_embd_norm, kInkling2GlobalLayer);
    if (embd == nullptr || tok_norm == nullptr)
    {
        return err(StatusCode::internal_error, "missing embedding weight", "token_embd");
    }
    for (uint32_t t = 0u; t < T; ++t)
    {
        const float *row = embd + static_cast<size_t>(tokens[t]) * H;
        double *dst = _cur.data() + static_cast<size_t>(t) * H;
        for (uint32_t d = 0u; d < H; ++d)
        {
            dst[d] = static_cast<double>(row[d]);
        }
    }
    ref_inkling2_rmsnorm(_cur.data(), T, H, tok_norm,
                         static_cast<double>(g.rms_norm_eps), _attn_in[0].data());
    std::memcpy(_cur.data(), _attn_in[0].data(), static_cast<size_t>(T) * H * sizeof(double));

    // ---- prelude ----------------------------------------------------------
    _num_blocks = 0u;
    _bank_count = 0u;
    for (uint32_t ip = 0u; ip < g.loop_core_start; ++ip)
    {
        if (auto s = run_layer(0u, ip, T); !s.ok())
        {
            return s;
        }
    }
    std::memcpy(_prelude.data(), _cur.data(), static_cast<size_t>(T) * H * sizeof(double));
    std::memcpy(_prelude_blocks.data(), _blocks.data(),
                static_cast<size_t>(_num_blocks) * T * H * sizeof(double));
    _num_prelude_blocks = _num_blocks;

    // ---- looped core ------------------------------------------------------
    for (uint32_t pass = 0u; pass < g.loop_num_passes; ++pass)
    {
        if (pass > 0u)
        {
            std::memcpy(_bank_out.data(), _cur.data(), static_cast<size_t>(T) * H * sizeof(double));
            const uint32_t bank_count = _num_blocks > _num_prelude_blocks + 1u
                                            ? _num_blocks - _num_prelude_blocks - 1u
                                            : 0u;
            _bank_count = bank_count;
            if (bank_count > 0u)
            {
                _bank.resize(static_cast<size_t>(bank_count) * T * H);
                std::memcpy(_bank.data(),
                            _blocks.data() + static_cast<size_t>(_num_prelude_blocks + 1u) * T * H,
                            static_cast<size_t>(bank_count) * T * H * sizeof(double));
            }
            std::memcpy(_cur.data(), _prelude.data(), static_cast<size_t>(T) * H * sizeof(double));
            std::memcpy(_blocks.data(), _prelude_blocks.data(),
                        static_cast<size_t>(_num_prelude_blocks) * T * H * sizeof(double));
            _num_blocks = _num_prelude_blocks;
        }
        for (uint32_t ip = g.loop_core_start; ip < g.loop_core_end; ++ip)
        {
            if (auto s = run_layer(pass, ip, T); !s.ok())
            {
                return s;
            }
        }
    }

    // ---- epilogue ---------------------------------------------------------
    for (uint32_t ip = g.loop_core_end; ip < g.num_physical_layers; ++ip)
    {
        if (auto s = run_layer(0u, ip, T); !s.ok())
        {
            return s;
        }
    }

    // ---- output head ------------------------------------------------------
    const float *out_query = w.tensor(Inkling2TensorRole::output_res_query, kInkling2GlobalLayer);
    const float *out_norm = w.tensor(Inkling2TensorRole::output_norm, kInkling2GlobalLayer);
    const float *out_weight = w.tensor(Inkling2TensorRole::output, kInkling2GlobalLayer);
    if (out_query == nullptr || out_norm == nullptr || out_weight == nullptr)
    {
        return err(StatusCode::internal_error, "missing output head weight", "output");
    }
    if (auto s = mix_blocks(_num_blocks, _cur.data(), T, out_query, 1u, _mix_out.data()); !s.ok())
    {
        return s;
    }
    std::memcpy(_cur.data(), _mix_out.data(), static_cast<size_t>(T) * H * sizeof(double));
    ref_inkling2_rmsnorm(_cur.data(), T, H, out_norm, static_cast<double>(g.rms_norm_eps),
                         _moe_x.data());

    if (logits_out != nullptr)
    {
        const double *last = _moe_x.data() + static_cast<size_t>(T - 1u) * H;
        const uint32_t V = g.vocab_size_unpadded;
        for (uint32_t v = 0u; v < V; ++v)
        {
            const float *row = out_weight + static_cast<size_t>(v) * H;
            double sum = 0.0;
            for (uint32_t d = 0u; d < H; ++d)
            {
                sum += last[d] * static_cast<double>(row[d]);
            }
            _logits[v] = sum;
        }
        ref_inkling2_logit_softcap(_logits.data(), V, g.final_logit_softcap);
        logits_out->resize(V);
        for (uint32_t v = 0u; v < V; ++v)
        {
            (*logits_out)[v] = static_cast<float>(_logits[v]);
        }
    }
    _position += T;
    return Status::success();
}

Status Inkling2MockRefSession::prefill(luisa::span<const uint32_t> tokens,
                                       luisa::vector<float> *logits_out) noexcept
{
    if (tokens.empty())
    {
        return err(StatusCode::invalid_argument, "empty prompt");
    }
    uint32_t offset = 0u;
    while (offset < tokens.size())
    {
        const uint32_t count = static_cast<uint32_t>(
            std::min<size_t>(_max_prefill_chunk, tokens.size() - offset));
        const bool last = (offset + count == tokens.size());
        const auto piece = luisa::span<const uint32_t>{tokens.data() + offset, count};
        if (auto s = run(piece, last ? logits_out : nullptr); !s.ok())
        {
            return s;
        }
        offset += count;
    }
    return Status::success();
}

Status Inkling2MockRefSession::decode(uint32_t token, luisa::vector<float> *logits_out) noexcept
{
    return run(luisa::span<const uint32_t>{&token, 1u}, logits_out);
}

}// namespace luisa::inkling2
