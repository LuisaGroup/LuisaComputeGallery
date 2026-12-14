// Inkling-2-Mini -- FP64 reference oracle tests (host-only, no device).
//
// Every oracle is checked against an INDEPENDENT naive implementation written
// directly from 01_architecture_and_math.md section 3, and the boundary rules that
// the engine depends on are pinned explicitly:
//  - AttnRes mixing is permutation invariant over the depth states and reduces to
//    the normalized current state for a single state;
//  - the cross-pass control gate with zero gain/forget weights is the identity;
//  - the dynamic shortconv4 taps are the MIRROR of the static taps;
//  - the zero-sink softmax denominator carries the extra exp(0 - max) term;
//  - the router's bias only participates in SELECTION, never in the weights;
//  - SiTU is the exact beta/lb softcapped product;
//  - the logit softcap is skipped when the cap is 0.
#include "ut/ut.hpp"

#include <cmath>
#include <cstring>

#include <luisa/core/stl/vector.h>

#include "inference/inkling_2_mini/inkling2_reference.h"

using namespace luisa;
using namespace luisa::inkling2;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

struct Rng
{
    uint64_t state{0x9E3779B97F4A7C15ull};
    double next(double amplitude)
    {
        state ^= state >> 12u;
        state ^= state << 25u;
        state ^= state >> 27u;
        const uint64_t value = state * 0x2545F4914F6CDD1Dull;
        const double unit = static_cast<double>(value >> 11u) * (1.0 / 9007199254740992.0);
        return (unit - 0.5) * 2.0 * amplitude;
    }
};

}// namespace

int main()
{
    "rmsnorm_oracle"_test = [] {
        constexpr uint32_t rows = 3u;
        constexpr uint32_t dim = 64u;
        Rng rng;
        luisa::vector<double> x(rows * dim);
        luisa::vector<float> weight(dim);
        for (auto &v : x)
        {
            v = rng.next(2.0);
        }
        for (auto &v : weight)
        {
            v = static_cast<float>(0.5 + 0.5 * std::fabs(rng.next(1.0)));
        }
        constexpr double eps = 1.0e-6;
        luisa::vector<double> y(rows * dim);
        ref_inkling2_rmsnorm(x.data(), rows, dim, weight.data(), eps, y.data());
        for (uint32_t r = 0u; r < rows; ++r)
        {
            double sum = 0.0;
            for (uint32_t d = 0u; d < dim; ++d)
            {
                sum += x[r * dim + d] * x[r * dim + d];
            }
            const double scale = 1.0 / std::sqrt(sum / dim + eps);
            for (uint32_t d = 0u; d < dim; ++d)
            {
                const double expected = x[r * dim + d] * scale * weight[d];
                expect(std::fabs(y[r * dim + d] - expected) < 1.0e-12);
            }
        }
        // Unit-weight RMSNorm (no gamma) has unit RMS by construction.
        ref_inkling2_rmsnorm(x.data(), rows, dim, nullptr, eps, y.data());
        for (uint32_t r = 0u; r < rows; ++r)
        {
            double sum = 0.0;
            for (uint32_t d = 0u; d < dim; ++d)
            {
                sum += y[r * dim + d] * y[r * dim + d];
            }
            const double rms = std::sqrt(sum / dim);
            expect(std::fabs(rms - 1.0) < 1.0e-5);
        }
    };

    "attn_res_mix_oracle"_test = [] {
        constexpr uint32_t states = 4u;
        constexpr uint32_t rows = 5u;
        constexpr uint32_t dim = 32u;
        constexpr uint32_t queries = 3u;
        Rng rng;
        luisa::vector<double> state_data(states * rows * dim);
        for (auto &v : state_data)
        {
            v = rng.next(2.0);
        }
        luisa::vector<float> query(queries * dim);
        for (auto &v : query)
        {
            v = static_cast<float>(rng.next(1.0));
        }
        luisa::vector<double> out(queries * rows * dim);
        ref_inkling2_attn_res_mix(state_data.data(), states, rows, dim, query.data(), queries,
                                  out.data());
        // Naive: normalize each state, score, softmax, weighted sum.
        luisa::vector<double> normed(states * rows * dim);
        for (uint32_t s = 0u; s < states; ++s)
        {
            for (uint32_t t = 0u; t < rows; ++t)
            {
                double sum = 0.0;
                for (uint32_t d = 0u; d < dim; ++d)
                {
                    const double v = state_data[(s * rows + t) * dim + d];
                    sum += v * v;
                }
                const double scale = 1.0 / std::sqrt(sum / dim + 1.0e-6);
                for (uint32_t d = 0u; d < dim; ++d)
                {
                    normed[(s * rows + t) * dim + d] = state_data[(s * rows + t) * dim + d] * scale;
                }
            }
        }
        for (uint32_t q = 0u; q < queries; ++q)
        {
            for (uint32_t t = 0u; t < rows; ++t)
            {
                luisa::vector<double> scores(states, 0.0);
                double max_score = -1.0e300;
                for (uint32_t s = 0u; s < states; ++s)
                {
                    double sum = 0.0;
                    for (uint32_t d = 0u; d < dim; ++d)
                    {
                        sum += normed[(s * rows + t) * dim + d] * query[q * dim + d];
                    }
                    scores[s] = sum / std::sqrt(static_cast<double>(dim));
                    max_score = std::max(max_score, scores[s]);
                }
                double total = 0.0;
                for (uint32_t s = 0u; s < states; ++s)
                {
                    scores[s] = std::exp(scores[s] - max_score);
                    total += scores[s];
                }
                for (uint32_t d = 0u; d < dim; ++d)
                {
                    double sum = 0.0;
                    for (uint32_t s = 0u; s < states; ++s)
                    {
                        sum += scores[s] / total * normed[(s * rows + t) * dim + d];
                    }
                    expect(std::fabs(out[(q * rows + t) * dim + d] - sum) < 1.0e-10);
                }
            }
        }
        // Permuting the state list must not change the result.
        luisa::vector<double> reversed(states * rows * dim);
        for (uint32_t s = 0u; s < states; ++s)
        {
            std::memcpy(reversed.data() + s * rows * dim,
                        state_data.data() + (states - 1u - s) * rows * dim,
                        rows * dim * sizeof(double));
        }
        luisa::vector<double> out_reversed(queries * rows * dim);
        ref_inkling2_attn_res_mix(reversed.data(), states, rows, dim, query.data(), queries,
                                  out_reversed.data());
        for (size_t i = 0u; i < out.size(); ++i)
        {
            expect(std::fabs(out[i] - out_reversed[i]) < 1.0e-12);
        }
        // A single state is exactly that state (softmax of one score == 1).
        luisa::vector<double> single(dim);
        for (uint32_t d = 0u; d < dim; ++d)
        {
            single[d] = state_data[d];
        }
        luisa::vector<double> single_out(dim);
        ref_inkling2_attn_res_mix(single.data(), 1u, 1u, dim, query.data(), 1u, single_out.data());
        luisa::vector<double> expected(dim);
        ref_inkling2_rmsnorm(single.data(), 1u, dim, nullptr, 1.0e-6, expected.data());
        for (uint32_t d = 0u; d < dim; ++d)
        {
            expect(std::fabs(single_out[d] - expected[d]) < 1.0e-12);
        }
    };

    "loop_control_oracle"_test = [] {
        constexpr uint32_t rows = 3u;
        constexpr uint32_t dim = 16u;
        constexpr uint32_t rank = 8u;
        Rng rng;
        luisa::vector<double> x(rows * dim);
        luisa::vector<double> msg(rows * dim);
        for (auto &v : x)
        {
            v = rng.next(2.0);
        }
        for (auto &v : msg)
        {
            v = rng.next(2.0);
        }
        luisa::vector<float> down(rank * 2u * dim);
        luisa::vector<float> gain(dim * rank);
        luisa::vector<float> forget(dim * rank);
        for (auto &v : down)
        {
            v = static_cast<float>(rng.next(1.0));
        }
        for (auto &v : gain)
        {
            v = static_cast<float>(rng.next(1.0));
        }
        for (auto &v : forget)
        {
            v = static_cast<float>(rng.next(1.0));
        }
        luisa::vector<double> out(rows * dim);
        ref_inkling2_loop_control(x.data(), msg.data(), rows, dim, down.data(), gain.data(),
                                  forget.data(), rank, 1.0e-6, out.data());
        // Naive recomputation for the first token.
        {
            double sx = 0.0;
            double sm = 0.0;
            for (uint32_t d = 0u; d < dim; ++d)
            {
                sx += x[d] * x[d];
                sm += msg[d] * msg[d];
            }
            sx = 1.0 / std::sqrt(sx / dim + 1.0e-6);
            sm = 1.0 / std::sqrt(sm / dim + 1.0e-6);
            luisa::vector<double> h(rank, 0.0);
            for (uint32_t r = 0u; r < rank; ++r)
            {
                double sum = 0.0;
                for (uint32_t k = 0u; k < dim; ++k)
                {
                    sum += down[r * 2u * dim + k] * x[k] * sx;
                    sum += down[r * 2u * dim + dim + k] * msg[k] * sm;
                }
                h[r] = sum;
            }
            for (uint32_t d = 0u; d < dim; ++d)
            {
                double g = 0.0;
                double f = 0.0;
                for (uint32_t r = 0u; r < rank; ++r)
                {
                    g += gain[d * rank + r] * h[r];
                    f += forget[d * rank + r] * h[r];
                }
                const double expected = (1.0 - std::tanh(f)) * x[d] + std::tanh(g) * msg[d];
                expect(std::fabs(out[d] - expected) < 1.0e-10);
            }
        }
        // Zero gain/forget weights => exact identity.
        std::fill(gain.begin(), gain.end(), 0.0f);
        std::fill(forget.begin(), forget.end(), 0.0f);
        ref_inkling2_loop_control(x.data(), msg.data(), rows, dim, down.data(), gain.data(),
                                  forget.data(), rank, 1.0e-6, out.data());
        for (size_t i = 0u; i < x.size(); ++i)
        {
            expect(std::fabs(out[i] - x[i]) < 1.0e-12);
        }
    };

    "shortconv4_oracle"_test = [] {
        constexpr uint32_t rows = 4u;
        constexpr uint32_t channels = 8u;
        constexpr uint32_t kernel = 4u;
        constexpr uint32_t dyn_dim = 4u;
        constexpr uint32_t dyn_heads = 2u;
        Rng rng;
        luisa::vector<double> x(rows * channels);
        luisa::vector<double> history((kernel - 1u) * channels);
        luisa::vector<float> weight(channels * kernel);
        for (auto &v : x)
        {
            v = rng.next(1.0);
        }
        for (auto &v : history)
        {
            v = rng.next(1.0);
        }
        for (auto &v : weight)
        {
            v = static_cast<float>(0.1 + 0.2 * std::fabs(rng.next(1.0)));
        }
        luisa::vector<double> out(rows * channels);
        luisa::vector<double> new_history((kernel - 1u) * channels);
        ref_inkling2_shortconv4(x.data(), rows, channels, weight.data(), nullptr, 0u, 0u,
                                history.data(), out.data(), new_history.data(), kernel, false);
        // Naive padded-sequence convolution with the static taps in lag order.
        luisa::vector<double> padded((rows + kernel - 1u) * channels);
        for (uint32_t j = 0u; j + 1u < kernel; ++j)
        {
            for (uint32_t c = 0u; c < channels; ++c)
            {
                padded[j * channels + c] = history[j * channels + c];
            }
        }
        for (uint32_t t = 0u; t < rows; ++t)
        {
            for (uint32_t c = 0u; c < channels; ++c)
            {
                padded[(kernel - 1u + t) * channels + c] = x[t * channels + c];
            }
        }
        const double inv_scale = 1.0 / std::sqrt(static_cast<double>(kernel) + 1.0);
        for (uint32_t t = 0u; t < rows; ++t)
        {
            for (uint32_t c = 0u; c < channels; ++c)
            {
                double acc = 0.0;
                for (uint32_t j = 0u; j < kernel; ++j)
                {
                    acc += padded[(t + j) * channels + c] * weight[c * kernel + j];
                }
                expect(std::fabs(out[t * channels + c] -
                                 (x[t * channels + c] + acc) * inv_scale) < 1.0e-12);
            }
        }
        // New history is the last (kernel - 1) rows of the padded sequence.
        for (uint32_t j = 0u; j + 1u < kernel; ++j)
        {
            for (uint32_t c = 0u; c < channels; ++c)
            {
                expect(std::fabs(new_history[j * channels + c] -
                                 padded[(rows + j) * channels + c]) < 1.0e-12);
            }
        }
        // Dynamic taps are the MIRROR of the static taps.
        luisa::vector<double> dyn(rows * dyn_heads * kernel);
        for (auto &v : dyn)
        {
            v = rng.next(0.5);
        }
        luisa::vector<double> out_dyn(rows * channels);
        ref_inkling2_shortconv4(x.data(), rows, channels, weight.data(), dyn.data(), dyn_dim,
                                dyn_heads, history.data(), out_dyn.data(), new_history.data(),
                                kernel, true);
        const double inv_scale_dyn = 1.0 / std::sqrt(2.0 * static_cast<double>(kernel) + 1.0);
        for (uint32_t t = 0u; t < rows; ++t)
        {
            for (uint32_t c = 0u; c < channels; ++c)
            {
                double acc = 0.0;
                for (uint32_t j = 0u; j < kernel; ++j)
                {
                    acc += padded[(t + j) * channels + c] * weight[c * kernel + j];
                }
                const uint32_t head = c / dyn_dim;
                for (uint32_t lag = 0u; lag < kernel; ++lag)
                {
                    acc += padded[(t + (kernel - 1u - lag)) * channels + c] *
                           dyn[(t * dyn_heads + head) * kernel + lag];
                }
                expect(std::fabs(out_dyn[t * channels + c] -
                                 (x[t * channels + c] + acc) * inv_scale_dyn) < 1.0e-12);
            }
        }
    };

    "rel_attention_oracle"_test = [] {
        constexpr uint32_t head_dim = 8u;
        constexpr uint32_t n_head = 4u;
        constexpr uint32_t n_kv_head = 2u;
        constexpr uint32_t kv_dim = n_kv_head * head_dim;
        constexpr uint32_t positions = 6u;
        constexpr uint32_t rel_extent = 4u;
        Rng rng;
        luisa::vector<double> q(n_head * head_dim);
        luisa::vector<double> k_cache(positions * kv_dim);
        luisa::vector<double> v_cache(positions * kv_dim);
        luisa::vector<double> bias(rel_extent + 1u);
        for (auto &v : q)
        {
            v = rng.next(1.0);
        }
        for (auto &v : k_cache)
        {
            v = rng.next(1.0);
        }
        for (auto &v : v_cache)
        {
            v = rng.next(1.0);
        }
        for (auto &v : bias)
        {
            v = rng.next(0.5);
        }
        const uint32_t pos_q = positions - 1u;
        const uint32_t q_head = 3u;
        luisa::vector<double> out(head_dim);
        ref_inkling2_rel_attention(q.data(), k_cache.data(), v_cache.data(), kv_dim, head_dim,
                                   n_head, n_kv_head, q_head, pos_q, 0u, bias.data(), rel_extent,
                                   out.data());
        // Naive: enumerate keys, include the virtual zero-value sink.
        const uint32_t kv_head = q_head / (n_head / n_kv_head);
        luisa::vector<double> scores;
        luisa::vector<const double *> values;
        for (uint32_t k = 0u; k <= pos_q; ++k)
        {
            double sum = 0.0;
            for (uint32_t d = 0u; d < head_dim; ++d)
            {
                sum += q[q_head * head_dim + d] * k_cache[k * kv_dim + kv_head * head_dim + d];
            }
            const uint32_t distance = pos_q - k;
            const uint32_t index = distance < rel_extent ? distance : rel_extent;
            scores.push_back(sum / std::sqrt(static_cast<double>(head_dim)) + bias[index]);
            values.push_back(v_cache.data() + k * kv_dim + kv_head * head_dim);
        }
        double max_score = 0.0;// the sink's score is 0
        for (double s : scores)
        {
            max_score = std::max(max_score, s);
        }
        double total = std::exp(-max_score);
        for (double s : scores)
        {
            total += std::exp(s - max_score);
        }
        for (uint32_t d = 0u; d < head_dim; ++d)
        {
            double acc = 0.0;
            for (size_t k = 0u; k < scores.size(); ++k)
            {
                acc += std::exp(scores[k] - max_score) * values[k][d];
            }
            expect(std::fabs(out[d] - acc / total) < 1.0e-10);
        }
        // With all-zero queries the distribution is uniform over the sink + keys.
        std::fill(q.begin(), q.end(), 0.0);
        std::fill(bias.begin(), bias.end(), 0.0);
        ref_inkling2_rel_attention(q.data(), k_cache.data(), v_cache.data(), kv_dim, head_dim,
                                   n_head, n_kv_head, q_head, pos_q, 0u, bias.data(), rel_extent,
                                   out.data());
        for (uint32_t d = 0u; d < head_dim; ++d)
        {
            double sum = 0.0;
            for (uint32_t k = 0u; k <= pos_q; ++k)
            {
                sum += v_cache[k * kv_dim + kv_head * head_dim + d];
            }
            expect(std::fabs(out[d] - sum / static_cast<double>(pos_q + 2u)) < 1.0e-12);
        }
    };

    "router_oracle"_test = [] {
        constexpr uint32_t experts = 10u;
        constexpr uint32_t top_k = 3u;
        luisa::vector<float> logits(experts, 0.0f);
        // Two ties on purpose: the lowest index must win.
        logits[2] = 4.0f;
        logits[5] = 4.0f;
        logits[1] = 3.0f;
        luisa::vector<uint32_t> indices(top_k, 0u);
        luisa::vector<double> weights(top_k, 0.0);
        ref_inkling2_moe_router_topk(logits.data(), nullptr, experts, top_k, 8.0f, indices.data(),
                                     weights.data());
        expect(indices[0] == 2u);
        expect(indices[1] == 5u);
        expect(indices[2] == 1u);
        // The weights are the UNBIASED sigmoid probabilities renormalized to
        // route_scale, i.e. they sum to 8.
        double sum = 0.0;
        for (double w : weights)
        {
            sum += w;
        }
        expect(std::fabs(sum - 8.0) < 1.0e-10);
        const double p2 = 1.0 / (1.0 + std::exp(-4.0));
        const double p5 = p2;
        const double p1 = 1.0 / (1.0 + std::exp(-3.0));
        const double denom = p2 + p5 + p1;
        expect(std::fabs(weights[0] - 8.0 * p2 / denom) < 1.0e-10);
        expect(std::fabs(weights[2] - 8.0 * p1 / denom) < 1.0e-10);
        // A bias changes ONLY the selection: expert 9 (+5) wins even though its
        // probability stays low, and the reported weight is still the unbiased p.
        luisa::vector<float> bias(experts, 0.0f);
        bias[9] = 5.0f;
        ref_inkling2_moe_router_topk(logits.data(), bias.data(), experts, top_k, 8.0f,
                                     indices.data(), weights.data());
        expect(indices[0] == 9u);
        const double p9 = 1.0 / (1.0 + std::exp(0.0));
        const double denom2 = p9 + p2 + p5;
        expect(std::fabs(weights[0] - 8.0 * p9 / denom2) < 1.0e-10);
    };

    "situ_oracle"_test = [] {
        constexpr uint32_t rows = 2u;
        constexpr uint32_t intermediate = 5u;
        Rng rng;
        luisa::vector<double> gate_up(rows * 2u * intermediate);
        for (auto &v : gate_up)
        {
            v = rng.next(30.0);// large values exercise both softcaps
        }
        luisa::vector<double> out(rows * intermediate);
        ref_inkling2_situ(gate_up.data(), rows, intermediate, 4.0f, 25.0f, out.data());
        for (uint32_t r = 0u; r < rows; ++r)
        {
            for (uint32_t i = 0u; i < intermediate; ++i)
            {
                const double g = gate_up[r * 2u * intermediate + i];
                const double u = gate_up[r * 2u * intermediate + intermediate + i];
                const double expected = 4.0 * std::tanh(g / 4.0) * (1.0 / (1.0 + std::exp(-g))) *
                                        25.0 * std::tanh(u / 25.0);
                expect(std::fabs(out[r * intermediate + i] - expected) < 1.0e-12);
            }
        }
        // The activation is bounded by lb * beta (|tanh| <= 1, sigmoid <= 1).
        for (double v : out)
        {
            expect(std::fabs(v) <= 4.0 * 25.0 + 1.0e-9);
        }
    };

    "logit_softcap_oracle"_test = [] {
        luisa::vector<double> logits = {0.0, 1.0, -1.0, 100.0, -100.0};
        luisa::vector<double> copy = logits;
        ref_inkling2_logit_softcap(logits.data(), static_cast<uint32_t>(logits.size()), 0.0f);
        for (size_t i = 0u; i < logits.size(); ++i)
        {
            expect(logits[i] == copy[i]);// cap 0 means disabled
        }
        ref_inkling2_logit_softcap(logits.data(), static_cast<uint32_t>(logits.size()), 30.0f);
        for (size_t i = 0u; i < logits.size(); ++i)
        {
            const double expected = 30.0 * std::tanh(copy[i] / 30.0);
            expect(std::fabs(logits[i] - expected) < 1.0e-12);
            expect(std::fabs(logits[i]) < 30.0);
        }
    };

    return 0;
}
