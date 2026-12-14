// Inkling-2-Mini -- portable LuisaCompute DSL operator implementation.
#include "inference/inkling_2_mini/inkling2_dsl_ops.h"

#include <utility>

#include <luisa/dsl/sugar.h>

namespace luisa::inkling2
{

using namespace luisa::compute;

namespace
{

[[nodiscard]] Status err_ops(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

[[nodiscard]] inline auto flat_id() noexcept
{
    return dispatch_y() * dispatch_size().x + dispatch_x();
}

}// namespace

// ---------------------------------------------------------------------------
// Factories.
// ---------------------------------------------------------------------------
namespace
{

[[nodiscard]] KInkRmsNorm make_rmsnorm_kernel(uint32_t block) noexcept
{
    const uint32_t warps = block / 32u;
    KInkRmsNorm kernel = [block, warps](BufferFloat x, BufferFloat w, BufferFloat y,
                                        Var<uint> rows, Var<uint> dim, Var<float> eps,
                                        Var<uint> has_weight) noexcept {
        set_block_size(block, 1u, 1u);
        set_warp_size(32u);
        set_name("inkling2_rmsnorm_rows");
        Shared<float> partial{warps};
        const auto linear = flat_id();
        const auto row = linear / block;
        const auto tid = linear % block;
        const auto lane = tid % 32u;
        const auto wid = tid / 32u;
        $if (row < rows & dim > 0u) {
            const auto base = row * dim;
            Var<float> sumsq = def(0.0f);
            $for (i, tid, dim, block) {
                const auto v = x.read(base + i);
                sumsq += v * v;
            };
            sumsq = warp_active_sum(sumsq);
            $if (lane == 0u) { partial[wid] = sumsq; };
            sync_block();
            sumsq = def(0.0f);
            $for (i, 0u, warps, 1u) { sumsq += partial[i]; };
            const auto scale = 1.0f / sqrt(sumsq / cast<float>(dim) + eps);
            $for (i, tid, dim, block) {
                Var<float> v = x.read(base + i) * scale;
                $if (has_weight != 0u) { v *= w.read(i); };
                y.write(base + i, v);
            };
        };
    };
    return kernel;
}

// One block per (query, token): normalize every depth state, score, softmax and
// accumulate. The four depth states of the canonical model make this a tiny
// L2-resident kernel.
[[nodiscard]] KInkMix make_mix_kernel(uint32_t block) noexcept
{
    const uint32_t warps = block / 32u;
    KInkMix kernel = [block, warps](BufferFloat states, BufferFloat cur, BufferFloat query,
                                    BufferFloat out, Var<uint> num_blocks, Var<uint> tokens,
                                    Var<uint> dim, Var<uint> num_queries, Var<float> eps) noexcept {
        set_block_size(block, 1u, 1u);
        set_warp_size(32u);
        set_name("inkling2_attn_res_mix");
        Shared<float> partial{warps};
        Shared<float> scales{8u};
        Shared<float> scores{8u};
        const auto linear = flat_id();
        const auto item = linear / block;
        const auto tid = linear % block;
        const auto lane = tid % 32u;
        const auto wid = tid / 32u;
        const auto q = item / tokens;
        const auto t = item % tokens;
        $if (item < num_queries * tokens & dim > 0u) {
            const auto states_total = num_blocks + 1u;
            // 1. Per-state unit RMS scales (identical in every thread).
            $for (r, 0u, states_total, 1u) {
                Var<float> sumsq = def(0.0f);
                $if (r < num_blocks) {
                    const auto base = (r * tokens + t) * dim;
                    $for (i, tid, dim, block) {
                        const auto v = states.read(base + i);
                        sumsq += v * v;
                    };
                } $else {
                    const auto base = t * dim;
                    $for (i, tid, dim, block) {
                        const auto v = cur.read(base + i);
                        sumsq += v * v;
                    };
                };
                sumsq = warp_active_sum(sumsq);
                $if (lane == 0u) { partial[wid] = sumsq; };
                sync_block();
                sumsq = def(0.0f);
                $for (i, 0u, warps, 1u) { sumsq += partial[i]; };
                $if (tid == 0u) { scales[r] = 1.0f / sqrt(sumsq / cast<float>(dim) + eps); };
                sync_block();
            };
            // 2. Depth attention scores.
            const auto query_base = q * dim;
            $for (r, 0u, states_total, 1u) {
                Var<float> acc = def(0.0f);
                $if (r < num_blocks) {
                    const auto base = (r * tokens + t) * dim;
                    $for (i, tid, dim, block) {
                        acc += states.read(base + i) * query.read(query_base + i);
                    };
                } $else {
                    const auto base = t * dim;
                    $for (i, tid, dim, block) {
                        acc += cur.read(base + i) * query.read(query_base + i);
                    };
                };
                acc = warp_active_sum(acc);
                $if (lane == 0u) { partial[wid] = acc; };
                sync_block();
                acc = def(0.0f);
                $for (i, 0u, warps, 1u) { acc += partial[i]; };
                $if (tid == 0u) {
                    scores[r] = acc * scales[r] / sqrt(cast<float>(dim));
                };
                sync_block();
            };
            // 3. Softmax over the depth states (shared values, same in every thread).
            $if (tid == 0u) {
                Var<float> max_score = scores[0];
                $for (r, 1u, states_total, 1u) { max_score = max(max_score, scores[r]); };
                Var<float> denom = def(0.0f);
                $for (r, 0u, states_total, 1u) { denom += exp(scores[r] - max_score); };
                const auto inv_denom = 1.0f / denom;
                $for (r, 0u, states_total, 1u) {
                    scores[r] = exp(scores[r] - max_score) * inv_denom;
                };
            };
            sync_block();
            // 4. Weighted accumulation of the normalized states.
            const auto out_base = (q * tokens + t) * dim;
            $for (i, tid, dim, block) {
                Var<float> acc = def(0.0f);
                $for (r, 0u, states_total, 1u) {
                    Var<float> v = def(0.0f);
                    $if (r < num_blocks) {
                        v = states.read((r * tokens + t) * dim + i);
                    } $else {
                        v = cur.read(t * dim + i);
                    };
                    acc += scores[r] * v * scales[r];
                };
                out.write(out_base + i, acc);
            };
        };
    };
    return kernel;
}

// One block per token: out[t] = [RMSNorm(cur); RMSNorm(msg)].
[[nodiscard]] KInkCtrlConcat make_ctrl_concat_kernel(uint32_t block) noexcept
{
    const uint32_t warps = block / 32u;
    KInkCtrlConcat kernel = [block, warps](BufferFloat cur, BufferFloat msg, BufferFloat out,
                                           Var<uint> tokens, Var<uint> dim,
                                           Var<float> eps) noexcept {
        set_block_size(block, 1u, 1u);
        set_warp_size(32u);
        set_name("inkling2_loop_ctrl_norm_concat");
        Shared<float> partial{2u * warps};
        const auto linear = flat_id();
        const auto t = linear / block;
        const auto tid = linear % block;
        const auto lane = tid % 32u;
        const auto wid = tid / 32u;
        $if (t < tokens & dim > 0u) {
            const auto base = t * dim;
            Var<float> sx = def(0.0f);
            Var<float> sm = def(0.0f);
            $for (i, tid, dim, block) {
                const auto xv = cur.read(base + i);
                const auto mv = msg.read(base + i);
                sx += xv * xv;
                sm += mv * mv;
            };
            sx = warp_active_sum(sx);
            sm = warp_active_sum(sm);
            $if (lane == 0u) {
                partial[wid] = sx;
                partial[warps + wid] = sm;
            };
            sync_block();
            sx = def(0.0f);
            sm = def(0.0f);
            $for (i, 0u, warps, 1u) {
                sx += partial[i];
                sm += partial[warps + i];
            };
            const auto scale_x = 1.0f / sqrt(sx / cast<float>(dim) + eps);
            const auto scale_m = 1.0f / sqrt(sm / cast<float>(dim) + eps);
            const auto out_base = t * 2u * dim;
            $for (i, tid, dim, block) {
                out.write(out_base + i, cur.read(base + i) * scale_x);
                out.write(out_base + dim + i, msg.read(base + i) * scale_m);
            };
        };
    };
    return kernel;
}

[[nodiscard]] KInkCtrlApply make_ctrl_apply_kernel() noexcept
{
    KInkCtrlApply kernel = [](BufferFloat x, BufferFloat msg, BufferFloat gain, BufferFloat forget,
                              BufferFloat out, Var<uint> count) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_loop_ctrl_apply");
        const auto i = flat_id();
        $if (i < count) {
            out.write(i, (1.0f - tanh(forget.read(i))) * x.read(i) +
                             tanh(gain.read(i)) * msg.read(i));
        };
    };
    return kernel;
}

// Causal depthwise conv4 with optional dynamic (mirrored) taps, slot history and
// an optional fused residual add.
[[nodiscard]] KInkShortConv make_shortconv_kernel() noexcept
{
    KInkShortConv kernel = [](BufferFloat x, BufferFloat weight, BufferFloat dyn,
                              BufferFloat hist_in, BufferFloat out, BufferFloat hist_out,
                              BufferFloat residual, Var<uint> tokens, Var<uint> channels,
                              Var<uint> kernel_size, Var<uint> hist_stride,
                              Var<uint> dyn_heads, Var<uint> dyn_dim, Var<uint> has_dynamic,
                              Var<uint> has_residual, Var<float> inv_scale) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_shortconv4");
        const auto i = flat_id();
        const auto total = tokens * channels;
        $if (i < total) {
            const auto t = i / channels;
            const auto c = i % channels;
            const auto history = kernel_size - 1u;
            Var<float> acc = def(0.0f);
            $for (j, 0u, kernel_size, 1u) {
                const auto index = t + j;
                Var<float> v = def(0.0f);
                $if (index < history) {
                    v = hist_in.read(index * hist_stride + c);
                } $else {
                    v = x.read((index - history) * channels + c);
                };
                acc += v * weight.read(c * kernel_size + j);
            };
            $if (has_dynamic != 0u) {
                const auto head = min(c / max(dyn_dim, 1u), dyn_heads - 1u);
                $for (lag, 0u, kernel_size, 1u) {
                    // Mirrored taps: lag 0 reads the CURRENT token.
                    const auto index = t + history - lag;
                    Var<float> v = def(0.0f);
                    $if (index < history) {
                        v = hist_in.read(index * hist_stride + c);
                    } $else {
                        v = x.read((index - history) * channels + c);
                    };
                    acc += v * dyn.read((t * dyn_heads + head) * kernel_size + lag);
                };
            };
            Var<float> v = (x.read(i) + acc) * inv_scale;
            $if (has_residual != 0u) { v += residual.read(i); };
            out.write(i, v);
        };
    };
    return kernel;
}

// Standalone shortconv4 history update: runs AFTER the convolution dispatch,
// one thread per channel, buffering the 3 old slots in registers BEFORE writing
// so in-place updates (hist_in == hist_out) are race-free for every T >= 1.
[[nodiscard]] KInkConvHistory make_conv_history_kernel() noexcept
{
    KInkConvHistory kernel = [](BufferFloat x, BufferFloat hist_in, BufferFloat hist_out,
                                Var<uint> tokens, Var<uint> channels, Var<uint> hist_stride,
                                Var<uint> /*history*/) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_shortconv4_history");
        const auto c = flat_id();
        $if (c < channels) {
            Local<float> old_h{3u};
            $for (j, 0u, 3u, 1u) {
                old_h[j] = hist_in.read(j * hist_stride + c);
            };
            $for (j, 0u, 3u, 1u) {
                const auto index = tokens + j;
                Var<float> v = def(0.0f);
                $if (index < 3u) {
                    v = old_h[index];
                } $else {
                    v = x.read((index - 3u) * channels + c);
                };
                hist_out.write(j * hist_stride + c, v);
            };
        };
    };
    return kernel;
}

// One warp per (row, head). mode: 0 = Q, 1 = K, 2 = V, 3 = R.
[[nodiscard]] KInkHeadClip make_clip_kernel() noexcept
{
    KInkHeadClip kernel = [](BufferFloat x, BufferFloat scale, BufferFloat tau, Var<uint> rows,
                             Var<uint> heads, Var<uint> width, Var<uint> mode, Var<float> clip,
                             Var<uint> has_scale, Var<uint> has_tau, Var<float> eps) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(32u);
        set_name("inkling2_head_clip");
        const auto linear = flat_id();
        const auto item = linear / 32u;
        const auto tid = linear % 32u;
        $if (item < rows * heads & width > 0u) {
            const auto row = item / heads;
            const auto head = item % heads;
            const auto base = item * width;
            Var<float> tau_value = def(1.0f);
            $if (has_tau != 0u) { tau_value = tau.read(row); };
            $if (mode == 2u) {
                // V: unit-weight RMSNorm per head (no gamma, no clip).
                Var<float> sumsq = def(0.0f);
                $for (d, tid, width, 32u) {
                    const auto v = x.read(base + d);
                    sumsq += v * v;
                };
                sumsq = warp_active_sum(sumsq);
                const auto rms = 1.0f / sqrt(sumsq / cast<float>(width) + eps);
                $for (d, tid, width, 32u) {
                    x.write(base + d, x.read(base + d) * rms);
                };
            } $else {
                Var<float> sumsq = def(0.0f);
                $if (has_scale != 0u) {
                    $for (d, tid, width, 32u) {
                        const auto v = x.read(base + d) * scale.read(head * width + d);
                        x.write(base + d, v);
                        sumsq += v * v;
                    };
                } $else {
                    $for (d, tid, width, 32u) {
                        const auto v = x.read(base + d);
                        sumsq += v * v;
                    };
                };
                sumsq = warp_active_sum(sumsq);
                const auto norm = sqrt(sumsq);
                const auto factor = ite(norm > clip, clip / norm, 1.0f);
                const auto post = ite(has_tau != 0u, factor * tau_value, factor);
                $for (d, tid, width, 32u) {
                    x.write(base + d, x.read(base + d) * post);
                };
            };
        };
    };
    return kernel;
}

[[nodiscard]] KInkKvAppend make_kv_append_kernel() noexcept
{
    KInkKvAppend kernel = [](BufferFloat k_src, BufferFloat v_src, BufferFloat k_cache,
                             BufferFloat v_cache, Var<uint> pos0, Var<uint> tokens,
                             Var<uint> kv_dim, Var<uint> ring_capacity,
                             Var<uint> is_ring) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_kv_append");
        const auto i = flat_id();
        $if (i < tokens * kv_dim) {
            const auto t = i / kv_dim;
            const auto d = i % kv_dim;
            const auto pos = pos0 + t;
            const auto slot = ite(is_ring != 0u, pos % ring_capacity, pos);
            k_cache.write(slot * kv_dim + d, k_src.read(i));
            v_cache.write(slot * kv_dim + d, v_src.read(i));
        };
    };
    return kernel;
}

[[nodiscard]] KInkRelBias make_bias_kernel() noexcept
{
    KInkRelBias kernel = [](BufferFloat r, BufferFloat table, BufferFloat sinks, BufferFloat out,
                            Var<uint> tokens, Var<uint> heads, Var<uint> rel_dim,
                            Var<uint> extent) noexcept {
        set_block_size(128u, 1u, 1u);
        set_name("inkling2_rel_bias");
        const auto i = flat_id();
        $if (i < tokens * heads) {
            const auto rbase = i * rel_dim;
            const auto obase = i * (extent + 1u);
            const auto sink = sinks.read(i);
            $for (d, 0u, extent, 1u) {
                Var<float> acc = def(0.0f);
                $for (k, 0u, rel_dim, 1u) {
                    acc += r.read(rbase + k) * table.read(d * rel_dim + k);
                };
                out.write(obase + d, acc - sink);
            };
            out.write(obase + extent, -sink);
        };
    };
    return kernel;
}

// One warp per (token, head): lanes split the key range of an online softmax that
// starts from the virtual zero sink, then the warp merges the 32 partials.
[[nodiscard]] KInkAttention make_attention_kernel(uint32_t head_dim) noexcept
{
    KInkAttention kernel = [head_dim](BufferFloat q, BufferFloat k_cache, BufferFloat v_cache,
                                      BufferFloat bias, BufferFloat gate, BufferFloat out,
                                      Var<uint> tokens, Var<uint> pos0, Var<uint> heads,
                                      Var<uint> kv_heads, Var<uint> head_dim_arg,
                                      Var<uint> kv_dim, Var<uint> rel_extent, Var<uint> window,
                                      Var<uint> ring_capacity, Var<uint> is_swa) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(32u);
        set_name("inkling2_rel_attention");
        Shared<float> sh_max{32u};
        Shared<float> sh_sum{32u};
        Shared<float> sh_meta{2u};
        Shared<float> sh_acc{32u * head_dim};
        const auto linear = flat_id();
        const auto item = linear / 32u;
        const auto lane = linear % 32u;
        $if (item < tokens * heads & head_dim_arg == head_dim) {
            const auto t = item / heads;
            const auto h = item % heads;
            const auto group = heads / kv_heads;
            const auto kv_head = h / group;
            const auto pos_q = pos0 + t;
            const auto kv_base = kv_head * head_dim;
            const auto q_base = item * head_dim;
            const auto bias_base = item * (rel_extent + 1u);
            const auto window_begin = ite(pos_q + 1u > window, pos_q + 1u - window, 0u);
            const auto k_begin = ite(is_swa != 0u, window_begin, 0u);
            Var<float> m = def(-1.0e30f);
            Var<float> l = def(0.0f);
            Local<float> acc{head_dim};
            $for (d, 0u, head_dim, 1u) { acc[d] = 0.0f; };
            $for (k, k_begin + lane, pos_q + 1u, 32u) {
                const auto slot = ite(is_swa != 0u, k % ring_capacity, k);
                const auto distance = pos_q - k;
                const auto bias_index = ite(distance < rel_extent, distance, rel_extent);
                Var<float> score = def(0.0f);
                $for (d, 0u, head_dim, 1u) {
                    score += q.read(q_base + d) * k_cache.read(slot * kv_dim + kv_base + d);
                };
                score = score / sqrt(cast<float>(head_dim)) + bias.read(bias_base + bias_index);
                const auto new_max = ite(l > 0.0f, max(m, score), score);
                const auto correction = ite(l > 0.0f, exp(m - new_max), 0.0f);
                const auto p = exp(score - new_max);
                l = l * correction + p;
                m = new_max;
                $for (d, 0u, head_dim, 1u) {
                    acc[d] = acc[d] * correction +
                             p * v_cache.read(slot * kv_dim + kv_base + d);
                };
            };
            sh_max[lane] = m;
            sh_sum[lane] = l;
            $for (d, 0u, head_dim, 1u) { sh_acc[lane * head_dim + d] = acc[d]; };
            sync_block();
            // Warp merge: add the virtual zero sink (score = 0, value = 0) ONCE.
            $if (lane == 0u) {
                Var<float> m_total = def(0.0f);
                $for (i, 0u, 32u, 1u) {
                    $if (sh_sum[i] > 0.0f) { m_total = max(m_total, sh_max[i]); };
                };
                Var<float> l_total = exp(-m_total);
                $for (i, 0u, 32u, 1u) {
                    $if (sh_sum[i] > 0.0f) { l_total += sh_sum[i] * exp(sh_max[i] - m_total); };
                };
                sh_meta[0] = m_total;
                sh_meta[1] = 1.0f / l_total;
            };
            sync_block();
            const auto m_total = sh_meta[0];
            const auto inv_total = sh_meta[1];
            $for (d, lane, head_dim, 32u) {
                Var<float> a = def(0.0f);
                $for (i, 0u, 32u, 1u) {
                    $if (sh_sum[i] > 0.0f) {
                        a += sh_acc[i * head_dim + d] * exp(sh_max[i] - m_total);
                    };
                };
                a *= inv_total;
                // Sigmoid output gate (wqkv_gate) fused into the epilogue.
                a *= 1.0f / (1.0f + exp(-gate.read(q_base + d)));
                out.write(q_base + d, a);
            };
        };
    };
    return kernel;
}

// One block per token: sigmoid + optional bias + deterministic top-k.
[[nodiscard]] KInkRouter make_router_kernel(uint32_t block) noexcept
{
    KInkRouter kernel = [block](BufferFloat logits, BufferFloat bias, BufferUInt indices,
                                BufferFloat weights, Var<uint> tokens, Var<uint> experts,
                                Var<uint> top_k, Var<float> route_scale,
                                Var<uint> has_bias) noexcept {
        set_block_size(block, 1u, 1u);
        set_warp_size(32u);
        set_name("inkling2_moe_router_topk");
        Shared<float> probs{256u};
        Shared<float> sel{256u};
        const auto linear = flat_id();
        const auto t = linear / block;
        const auto tid = linear % block;
        $if (t < tokens) {
            const auto base = t * experts;
            $for (e, tid, experts, block) {
                const auto p = 1.0f / (1.0f + exp(-logits.read(base + e)));
                probs[e] = p;
                sel[e] = ite(has_bias != 0u, p + bias.read(e), p);
            };
            sync_block();
            $if (tid == 0u) {
                Var<float> sum = def(0.0f);
                $for (k, 0u, top_k, 1u) {
                    Var<uint> best = def(0u);
                    Var<float> best_value = def(-1.0e30f);
                    $for (e, 0u, experts, 1u) {
                        const auto s = sel[e];
                        $if (s > best_value) {
                            best_value = s;
                            best = e;
                        };
                    };
                    const auto p = probs[best];
                    indices.write(t * top_k + k, best);
                    weights.write(t * top_k + k, p);
                    sum += p;
                    sel[best] = -1.0e30f;// remove the winner; the lowest index wins a tie
                };
                const auto scale = route_scale / (sum + 1.0e-20f);
                $for (k, 0u, top_k, 1u) {
                    weights.write(t * top_k + k, weights.read(t * top_k + k) * scale);
                };
            };
        };
    };
    return kernel;
}

[[nodiscard]] KInkSitu make_situ_kernel() noexcept
{
    KInkSitu kernel = [](BufferFloat gate_up, BufferFloat out, Var<uint> rows,
                         Var<uint> intermediate, Var<float> beta,
                         Var<float> linear_beta) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_situ");
        const auto i = flat_id();
        $if (i < rows * intermediate) {
            const auto row = i / intermediate;
            const auto col = i % intermediate;
            const auto g = gate_up.read(row * 2u * intermediate + col);
            const auto u = gate_up.read(row * 2u * intermediate + intermediate + col);
            const auto act_g = beta * tanh(g / beta) * (1.0f / (1.0f + exp(-g)));
            const auto act_u = ite(linear_beta > 0.0f, linear_beta * tanh(u / linear_beta), u);
            out.write(i, act_g * act_u);
        };
    };
    return kernel;
}

[[nodiscard]] KInkGather make_gather_kernel() noexcept
{
    KInkGather kernel = [](BufferFloat src, BufferUInt index, BufferFloat dst, Var<uint> rows,
                           Var<uint> cols) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_gather_rows");
        const auto i = flat_id();
        $if (i < rows * cols) {
            const auto r = i / cols;
            const auto c = i % cols;
            dst.write(i, src.read(index.read(r) * cols + c));
        };
    };
    return kernel;
}

[[nodiscard]] KInkScatter make_scatter_kernel() noexcept
{
    KInkScatter kernel = [](BufferFloat src, BufferUInt row_index, BufferFloat dst, Var<uint> rows,
                            Var<uint> cols) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_scatter_rows");
        const auto i = flat_id();
        $if (i < rows * cols) {
            const auto r = i / cols;
            const auto c = i % cols;
            dst.write(row_index.read(r) * cols + c, src.read(i));
        };
    };
    return kernel;
}

[[nodiscard]] KInkMoeReduce make_moe_reduce_kernel() noexcept
{
    KInkMoeReduce kernel = [](BufferFloat grouped, BufferFloat weights, BufferUInt slot_rows,
                              BufferFloat out, Var<uint> tokens, Var<uint> top_k,
                              Var<uint> hidden) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_moe_reduce");
        const auto i = flat_id();
        $if (i < tokens * hidden) {
            const auto t = i / hidden;
            const auto d = i % hidden;
            Var<float> acc = def(0.0f);
            $for (k, 0u, top_k, 1u) {
                acc += weights.read(t * top_k + k) *
                       grouped.read(slot_rows.read(t * top_k + k) * hidden + d);
            };
            out.write(i, acc);
        };
    };
    return kernel;
}

[[nodiscard]] KInkSoftcap make_softcap_kernel() noexcept
{
    KInkSoftcap kernel = [](BufferFloat logits, Var<uint> count, Var<float> cap) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("inkling2_logit_softcap");
        const auto i = flat_id();
        $if (i < count) {
            const auto v = logits.read(i);
            logits.write(i, ite(cap > 0.0f, cap * tanh(v / cap), v));
        };
    };
    return kernel;
}

}// namespace

// ---------------------------------------------------------------------------
// Creation.
// ---------------------------------------------------------------------------
Result<Inkling2DslOps::Ptr> Inkling2DslOps::create(compute::Device &device,
                                                   const Inkling2Geometry &geometry,
                                                   Inkling2WeightFormat format,
                                                   uint32_t w4_group) noexcept
{
    using R = Result<Ptr>;
    if (auto s = geometry.validate(); !s.ok())
    {
        return R::failure(s);
    }
    if (geometry.sconv_kernel_size != 4u)
    {
        return R::failure(err_ops(StatusCode::unsupported,
                                  "the Inkling-2 shortconv4 kernels specialize kernel_size == 4",
                                  std::to_string(geometry.sconv_kernel_size).c_str()));
    }
    if (geometry.head_dim > 256u)
    {
        return R::failure(err_ops(StatusCode::unsupported,
                                  "head_dim above 256 exceeds the 32 KiB shared-memory budget",
                                  std::to_string(geometry.head_dim).c_str()));
    }
    if (geometry.moe_num_experts > 256u)
    {
        return R::failure(err_ops(StatusCode::unsupported,
                                  "the router kernel supports at most 256 experts",
                                  std::to_string(geometry.moe_num_experts).c_str()));
    }
    if (!device.backend_name().empty() && device.compute_warp_size() != 32u)
    {
        return R::failure(err_ops(StatusCode::unsupported,
                                  "this operator set requires a 32-lane warp",
                                  luisa::string{device.backend_name()}));
    }
    const auto qwen_format = static_cast<luisa::inference::dsl::QwenWeightFormat>(
        static_cast<uint32_t>(format));
    Ptr ops{new (luisa::allocate_with_allocator<Inkling2DslOps>()) Inkling2DslOps{}};
    ops->_dummy = device.create_buffer<float>(1u);
    ops->_geometry = geometry;
    ops->_format = format;
    ops->_group = format == Inkling2WeightFormat::bf16 ? 0u
                 : format == Inkling2WeightFormat::fp8_e4m3 ? 64u
                 : format == Inkling2WeightFormat::q8_0 ? 32u
                                                        : w4_group;
    ops->_gemv_shader = device.compile(luisa::inference::dsl::make_qwen_gemv_kernel(
        qwen_format, luisa::inference::dsl::QwenMatmulEpilogue::none));
    ops->_gemm_shader = device.compile(luisa::inference::dsl::make_qwen_gemm_kernel(
        qwen_format, luisa::inference::dsl::QwenMatmulEpilogue::none));
    if (format != Inkling2WeightFormat::bf16)
    {
        ops->_bf16_gemv_shader = device.compile(luisa::inference::dsl::make_qwen_gemv_kernel(
            luisa::inference::dsl::QwenWeightFormat::bf16,
            luisa::inference::dsl::QwenMatmulEpilogue::none));
        ops->_bf16_gemm_shader = device.compile(luisa::inference::dsl::make_qwen_gemm_kernel(
            luisa::inference::dsl::QwenWeightFormat::bf16,
            luisa::inference::dsl::QwenMatmulEpilogue::none));
    }
    ops->_embed_shader = device.compile(
        luisa::inference::dsl::make_qwen_embedding_kernel(qwen_format));
    ops->_add_shader = device.compile(luisa::inference::dsl::make_qwen_residual_add_kernel());
    ops->_copy_shader = device.compile(luisa::inference::dsl::make_qwen_copy_kernel());
    ops->_zero_shader = device.compile(luisa::inference::dsl::make_qwen_zero_fill_kernel());
    ops->_rmsnorm_shader = device.compile(make_rmsnorm_kernel(128u));
    ops->_mix_shader = device.compile(make_mix_kernel(128u));
    ops->_ctrl_concat_shader = device.compile(make_ctrl_concat_kernel(128u));
    ops->_ctrl_apply_shader = device.compile(make_ctrl_apply_kernel());
    ops->_conv_shader = device.compile(make_shortconv_kernel());
    ops->_clip_shader = device.compile(make_clip_kernel());
    ops->_kv_append_shader = device.compile(make_kv_append_kernel());
    ops->_bias_shader = device.compile(make_bias_kernel());
    ops->_attn_shader = device.compile(make_attention_kernel(geometry.head_dim));
    ops->_router_shader = device.compile(make_router_kernel(128u));
    ops->_situ_shader = device.compile(make_situ_kernel());
    ops->_gather_shader = device.compile(make_gather_kernel());
    ops->_moe_reduce_shader = device.compile(make_moe_reduce_kernel());
    ops->_scatter_shader = device.compile(make_scatter_kernel());
    ops->_hist_shader = device.compile(make_conv_history_kernel());
    ops->_softcap_shader = device.compile(make_softcap_kernel());
    return R::success(std::move(ops));
}

Result<Inkling2DslOps::Ptr> Inkling2DslOps::create_shared(compute::Device &device,
                                                          uint32_t head_dim,
                                                          Inkling2WeightFormat format,
                                                          uint32_t w4_group) noexcept
{
    using R = Result<Ptr>;
    if (head_dim == 0u || head_dim % 32u != 0u || head_dim > 256u)
    {
        return R::failure(err_ops(StatusCode::unsupported,
                                  "head_dim must be a multiple of 32 and <= 256",
                                  std::to_string(head_dim).c_str()));
    }
    if (!device.backend_name().empty() && device.compute_warp_size() != 32u)
    {
        return R::failure(err_ops(StatusCode::unsupported,
                                  "this operator set requires a 32-lane warp",
                                  luisa::string{device.backend_name()}));
    }
    const auto qwen_format = static_cast<luisa::inference::dsl::QwenWeightFormat>(
        static_cast<uint32_t>(format));
    Ptr ops{new (luisa::allocate_with_allocator<Inkling2DslOps>()) Inkling2DslOps{}};
    ops->_dummy = device.create_buffer<float>(1u);
    ops->_format = format;
    ops->_group = format == Inkling2WeightFormat::bf16 ? 0u
                  : format == Inkling2WeightFormat::fp8_e4m3 ? 64u
                  : format == Inkling2WeightFormat::q8_0 ? 32u
                                                         : w4_group;
    // A default-constructed Shader registers itself in the device's intrusive
    // shader list; assigning over it without unlinking corrupts that list.
    // Compile into temporaries and swap (the temporary's destructor unlinks
    // the default entry cleanly).
    {
        auto s = device.compile(luisa::inference::dsl::make_qwen_gemv_kernel(
            qwen_format, luisa::inference::dsl::QwenMatmulEpilogue::none));
        ops->_gemv_shader = std::move(s);
    }
    {
        auto s = device.compile(luisa::inference::dsl::make_qwen_gemm_kernel(
            qwen_format, luisa::inference::dsl::QwenMatmulEpilogue::none));
        ops->_gemm_shader = std::move(s);
    }
    if (format != Inkling2WeightFormat::bf16)
    {
        auto s = device.compile(luisa::inference::dsl::make_qwen_gemv_kernel(
            luisa::inference::dsl::QwenWeightFormat::bf16,
            luisa::inference::dsl::QwenMatmulEpilogue::none));
        ops->_bf16_gemv_shader = std::move(s);
        auto t = device.compile(luisa::inference::dsl::make_qwen_gemm_kernel(
            luisa::inference::dsl::QwenWeightFormat::bf16,
            luisa::inference::dsl::QwenMatmulEpilogue::none));
        ops->_bf16_gemm_shader = std::move(t);
    }
    {
        auto s = device.compile(luisa::inference::dsl::make_qwen_embedding_kernel(qwen_format));
        ops->_embed_shader = std::move(s);
    }
    if (format != Inkling2WeightFormat::bf16)
    {
        auto s = device.compile(luisa::inference::dsl::make_qwen_embedding_kernel(
            luisa::inference::dsl::QwenWeightFormat::bf16));
        ops->_bf16_embed_shader = std::move(s);
    }
    {
        auto s = device.compile(luisa::inference::dsl::make_qwen_residual_add_kernel());
        ops->_add_shader = std::move(s);
    }
    {
        auto s = device.compile(luisa::inference::dsl::make_qwen_copy_kernel());
        ops->_copy_shader = std::move(s);
    }
    {
        auto s = device.compile(luisa::inference::dsl::make_qwen_zero_fill_kernel());
        ops->_zero_shader = std::move(s);
    }
    {
        auto s = device.compile(make_rmsnorm_kernel(128u));
        ops->_rmsnorm_shader = std::move(s);
    }
    {
        auto s = device.compile(make_kv_append_kernel());
        ops->_kv_append_shader = std::move(s);
    }
    {
        auto s = device.compile(make_gather_kernel());
        ops->_gather_shader = std::move(s);
    }
    {
        auto s = device.compile(make_softcap_kernel());
        ops->_softcap_shader = std::move(s);
    }
    return R::success(std::move(ops));
}

Result<std::pair<uint32_t, uint32_t>> Inkling2DslOps::plan_items(uint64_t items,
                                                                uint32_t block) noexcept
{
    if (block == 0u || block % 32u != 0u)
    {
        return Result<std::pair<uint32_t, uint32_t>>::failure(
            err_ops(StatusCode::invalid_argument, "block size must be a nonzero multiple of 32"));
    }
    if (items == 0u)
    {
        return Result<std::pair<uint32_t, uint32_t>>::success({0u, 1u});
    }
    const uint64_t threads = items;
    if (threads > 0xFFFFFFFFull)
    {
        return Result<std::pair<uint32_t, uint32_t>>::failure(
            err_ops(StatusCode::out_of_memory, "dispatch exceeds the 32-bit thread envelope"));
    }
    const uint64_t blocks = (threads + block - 1u) / block;
    uint64_t gx = blocks > 65535ull ? 65535ull : blocks;
    const uint64_t per_row = gx * block;
    uint64_t gy = (threads + per_row - 1u) / per_row;
    if (gy == 0u)
    {
        gy = 1u;
    }
    if (gy > 0xFFFFFFFFull)
    {
        return Result<std::pair<uint32_t, uint32_t>>::failure(
            err_ops(StatusCode::out_of_memory, "dispatch exceeds the 32-bit grid envelope"));
    }
    return Result<std::pair<uint32_t, uint32_t>>::success(
        {static_cast<uint32_t>(gx * block), static_cast<uint32_t>(gy)});
}

// ---------------------------------------------------------------------------
// Shared packed-weight operators.
// ---------------------------------------------------------------------------
Status Inkling2DslOps::packed_matmul(compute::CommandList &cmd, compute::BufferView<float> x,
                                     compute::BufferView<uint32_t> w,
                                     compute::BufferView<float> scales,
                                     compute::BufferView<float> y, uint32_t rows,
                                     uint32_t outputs, uint32_t contraction) noexcept
{
    return packed_matmul_with_format(cmd, _format, _group, x, w, scales, y, rows, outputs,
                                     contraction);
}

Status Inkling2DslOps::packed_matmul_with_format(compute::CommandList &cmd,
                                                 Inkling2WeightFormat storage, uint32_t group,
                                                 compute::BufferView<float> x,
                                                 compute::BufferView<uint32_t> w,
                                                 compute::BufferView<float> scales,
                                                 compute::BufferView<float> y, uint32_t rows,
                                                 uint32_t outputs, uint32_t contraction) noexcept
{
    if (rows == 0u || outputs == 0u || contraction == 0u)
    {
        return Status::success();
    }
    const bool use_bf16_fallback = (storage == Inkling2WeightFormat::bf16 &&
                                    _format != Inkling2WeightFormat::bf16);
    if (!use_bf16_fallback && storage != _format)
    {
        return err_ops(StatusCode::invalid_argument,
                       "packed_matmul storage format does not match compiled shader");
    }
    // A BF16 matmul has no scale buffer at all; every kernel binding must still
    // reference a live buffer, so an absent scale view falls back to the dummy.
    const auto scales_view = static_cast<bool>(scales) ? scales : _dummy.view();
    const uint32_t eff_group = use_bf16_fallback ? 0u : (group != 0u ? group : _group);
    if (rows <= luisa::inference::dsl::kQwenGemvMaxM)
    {
        auto plan = luisa::inference::dsl::plan_qwen_gemv_dispatch(rows, outputs, contraction);
        if (!plan.ok())
        {
            return plan.status;
        }
        auto &shader = use_bf16_fallback ? _bf16_gemv_shader : _gemv_shader;
        cmd << shader(x, w, scales_view, _dummy, y, rows, outputs, contraction, eff_group)
                   .dispatch(luisa::inference::dsl::qwen_dispatch_threads(*plan.value));
        return Status::success();
    }
    auto plan = luisa::inference::dsl::plan_qwen_gemm_dispatch(rows, outputs, contraction);
    if (!plan.ok())
    {
        return plan.status;
    }
    auto &shader = use_bf16_fallback ? _bf16_gemm_shader : _gemm_shader;
    cmd << shader(x, w, scales_view, _dummy, y, rows, outputs, contraction, eff_group,
                  plan.value->padded_cols)
               .dispatch(plan.value->total_x, plan.value->total_y);
    return Status::success();
}

Status Inkling2DslOps::embed(compute::CommandList &cmd, compute::BufferView<uint32_t> ids,
                             compute::BufferView<uint32_t> table, compute::BufferView<float> scales,
                             compute::BufferView<float> out, uint32_t tokens, uint32_t hidden,
                             uint32_t vocab) noexcept
{
    return embed_with_format(cmd, _format, _group, ids, table, scales, out, tokens, hidden, vocab);
}

Status Inkling2DslOps::embed_with_format(compute::CommandList &cmd, Inkling2WeightFormat storage,
                                         uint32_t group, compute::BufferView<uint32_t> ids,
                                         compute::BufferView<uint32_t> table,
                                         compute::BufferView<float> scales,
                                         compute::BufferView<float> out, uint32_t tokens,
                                         uint32_t hidden, uint32_t vocab) noexcept
{
    if (tokens == 0u || hidden == 0u)
    {
        return Status::success();
    }
    const bool use_bf16_fallback =
        (storage == Inkling2WeightFormat::bf16 && _format != Inkling2WeightFormat::bf16);
    if (!use_bf16_fallback && storage != _format)
    {
        return err_ops(StatusCode::invalid_argument,
                       "embed storage format does not match the compiled shader");
    }
    auto plan = luisa::inference::dsl::plan_qwen_embedding_dispatch(tokens, hidden);
    if (!plan.ok())
    {
        return plan.status;
    }
    const auto scales_view = static_cast<bool>(scales) ? scales : _dummy.view();
    const uint32_t eff_group = use_bf16_fallback ? 0u : (group != 0u ? group : _group);
    auto &shader = use_bf16_fallback ? _bf16_embed_shader : _embed_shader;
    cmd << shader(ids, table, scales_view, out, tokens, hidden, vocab, eff_group,
                  plan.value->padded_cols)
               .dispatch(plan.value->total_x, plan.value->total_y);
    return Status::success();
}

Status Inkling2DslOps::add(compute::CommandList &cmd, compute::BufferView<float> a,
                           compute::BufferView<float> b, compute::BufferView<float> out,
                           uint32_t count) noexcept
{
    if (count == 0u)
    {
        return Status::success();
    }
    auto plan = luisa::inference::dsl::plan_qwen_threads(count, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _add_shader(a, b, out, count)
               .dispatch(luisa::inference::dsl::qwen_dispatch_threads(*plan.value));
    return Status::success();
}

Status Inkling2DslOps::copy(compute::CommandList &cmd, compute::BufferView<float> src,
                            compute::BufferView<float> dst, uint32_t count) noexcept
{
    if (count == 0u)
    {
        return Status::success();
    }
    auto plan = luisa::inference::dsl::plan_qwen_threads(count, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _copy_shader(src, dst, count)
               .dispatch(luisa::inference::dsl::qwen_dispatch_threads(*plan.value));
    return Status::success();
}

Status Inkling2DslOps::zero_fill(compute::CommandList &cmd, compute::BufferView<float> dst,
                                 uint32_t count) noexcept
{
    if (count == 0u)
    {
        return Status::success();
    }
    auto plan = luisa::inference::dsl::plan_qwen_threads(count, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _zero_shader(dst, count)
               .dispatch(luisa::inference::dsl::qwen_dispatch_threads(*plan.value));
    return Status::success();
}

// ---------------------------------------------------------------------------
// Inkling-2 operators.
// ---------------------------------------------------------------------------
Status Inkling2DslOps::rmsnorm_rows(compute::CommandList &cmd, compute::BufferView<float> x,
                                    compute::BufferView<float> weight,
                                    compute::BufferView<float> y, uint32_t rows, uint32_t dim,
                                    float eps, bool has_weight) noexcept
{
    if (rows == 0u || dim == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(rows) * 128u, 128u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _rmsnorm_shader(x, has_weight ? weight : x, y, rows, dim, eps, has_weight ? 1u : 0u)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::attn_res_mix(compute::CommandList &cmd, compute::BufferView<float> states,
                                    compute::BufferView<float> cur,
                                    compute::BufferView<float> query,
                                    compute::BufferView<float> out, uint32_t num_blocks,
                                    uint32_t tokens, uint32_t dim, uint32_t num_queries,
                                    float eps) noexcept
{
    if (tokens == 0u || dim == 0u || num_queries == 0u)
    {
        return Status::success();
    }
    if (num_blocks > 7u)
    {
        return err_ops(StatusCode::invalid_argument, "at most 7 depth blocks are supported",
                       std::to_string(num_blocks).c_str());
    }
    auto plan = plan_items(static_cast<uint64_t>(num_queries) * tokens * 128u, 128u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _mix_shader(states, cur, query, out, num_blocks, tokens, dim, num_queries, eps)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::ctrl_concat(compute::CommandList &cmd, compute::BufferView<float> cur,
                                   compute::BufferView<float> msg, compute::BufferView<float> out,
                                   uint32_t tokens, uint32_t dim, float eps) noexcept
{
    if (tokens == 0u || dim == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(tokens) * 128u, 128u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _ctrl_concat_shader(cur, msg, out, tokens, dim, eps)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::ctrl_apply(compute::CommandList &cmd, compute::BufferView<float> x,
                                  compute::BufferView<float> msg, compute::BufferView<float> gain,
                                  compute::BufferView<float> forget,
                                  compute::BufferView<float> out, uint32_t count) noexcept
{
    if (count == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(count, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _ctrl_apply_shader(x, msg, gain, forget, out, count)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::shortconv4(compute::CommandList &cmd, compute::BufferView<float> x,
                                  compute::BufferView<float> weight,
                                  compute::BufferView<float> dyn,
                                  compute::BufferView<float> history_in,
                                  compute::BufferView<float> history_out,
                                  compute::BufferView<float> residual,
                                  compute::BufferView<float> out, uint32_t tokens,
                                  uint32_t channels, uint32_t dyn_heads, uint32_t dyn_dim,
                                  uint32_t history_stride, bool has_dynamic, bool has_residual,
                                  float inv_scale) noexcept
{
    if (tokens == 0u || channels == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(tokens) * channels, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _conv_shader(x, weight, has_dynamic ? dyn : weight, history_in, out,
                        history_in,// the history write moved to its own dispatch below
                        has_residual ? residual : history_in, tokens, channels,
                        _geometry.sconv_kernel_size, history_stride, dyn_heads, dyn_dim,
                        has_dynamic ? 1u : 0u, has_residual ? 1u : 0u, inv_scale)
               .dispatch(plan.value->first, plan.value->second);
    // History update (ordered after the convolution on the same stream; 1 thread/channel).
    const uint32_t history_length = _geometry.sconv_kernel_size - 1u;
    auto history_plan = plan_items(static_cast<uint64_t>(channels), 256u);
    if (!history_plan.ok())
    {
        return history_plan.status;
    }
    cmd << _hist_shader(x, history_in, history_out, tokens, channels, history_stride,
                        history_length)
               .dispatch(history_plan.value->first, history_plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::head_clip(compute::CommandList &cmd, compute::BufferView<float> x,
                                 compute::BufferView<float> scale, compute::BufferView<float> tau,
                                 uint32_t rows, uint32_t heads, uint32_t width, uint32_t mode,
                                 float clip, bool has_scale, bool has_tau, float eps) noexcept
{
    if (rows == 0u || heads == 0u || width == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(rows) * heads * 32u, 32u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _clip_shader(x, has_scale ? scale : x, has_tau ? tau : _dummy.view(), rows, heads, width,
                        mode, clip, has_scale ? 1u : 0u, has_tau ? 1u : 0u, eps)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::kv_append(compute::CommandList &cmd, compute::BufferView<float> k_src,
                                 compute::BufferView<float> v_src,
                                 compute::BufferView<float> k_cache,
                                 compute::BufferView<float> v_cache, uint32_t pos0,
                                 uint32_t tokens, uint32_t kv_dim, uint32_t ring_capacity,
                                 bool is_ring) noexcept
{
    if (tokens == 0u || kv_dim == 0u)
    {
        return Status::success();
    }
    if (is_ring && ring_capacity == 0u)
    {
        return err_ops(StatusCode::invalid_argument, "ring capacity must be nonzero");
    }
    auto plan = plan_items(static_cast<uint64_t>(tokens) * kv_dim, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _kv_append_shader(k_src, v_src, k_cache, v_cache, pos0, tokens, kv_dim, ring_capacity,
                             is_ring ? 1u : 0u)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::rel_bias(compute::CommandList &cmd, compute::BufferView<float> r,
                                compute::BufferView<float> table,
                                compute::BufferView<float> sinks, compute::BufferView<float> out,
                                uint32_t tokens, uint32_t heads, uint32_t rel_dim,
                                uint32_t extent) noexcept
{
    if (tokens == 0u || heads == 0u || extent == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(tokens) * heads, 128u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _bias_shader(r, table, sinks, out, tokens, heads, rel_dim, extent)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::rel_attention(compute::CommandList &cmd, compute::BufferView<float> q,
                                     compute::BufferView<float> k_cache,
                                     compute::BufferView<float> v_cache,
                                     compute::BufferView<float> bias,
                                     compute::BufferView<float> gate,
                                     compute::BufferView<float> out, uint32_t tokens,
                                     uint32_t pos0, uint32_t heads, uint32_t kv_heads,
                                     uint32_t head_dim, uint32_t kv_dim, uint32_t rel_extent,
                                     uint32_t window, uint32_t ring_capacity,
                                     bool is_swa) noexcept
{
    if (tokens == 0u || heads == 0u || head_dim != _geometry.head_dim)
    {
        return err_ops(StatusCode::invalid_argument, "attention geometry mismatch");
    }
    auto plan = plan_items(static_cast<uint64_t>(tokens) * heads * 32u, 32u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _attn_shader(q, k_cache, v_cache, bias, gate, out, tokens, pos0, heads, kv_heads,
                        head_dim, kv_dim, rel_extent, window, ring_capacity, is_swa ? 1u : 0u)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::router_topk(compute::CommandList &cmd, compute::BufferView<float> logits,
                                   compute::BufferView<float> bias,
                                   compute::BufferView<uint32_t> indices,
                                   compute::BufferView<float> weights, uint32_t tokens,
                                   uint32_t experts, uint32_t top_k, float route_scale,
                                   bool has_bias) noexcept
{
    if (tokens == 0u || experts == 0u || top_k == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(tokens) * 128u, 128u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _router_shader(logits, bias, indices, weights, tokens, experts, top_k, route_scale,
                          has_bias ? 1u : 0u)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::situ(compute::CommandList &cmd, compute::BufferView<float> gate_up,
                            compute::BufferView<float> out, uint32_t rows, uint32_t intermediate,
                            float beta, float linear_beta) noexcept
{
    if (rows == 0u || intermediate == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(rows) * intermediate, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _situ_shader(gate_up, out, rows, intermediate, beta, linear_beta)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::gather_rows(compute::CommandList &cmd, compute::BufferView<float> src,
                                   compute::BufferView<uint32_t> index,
                                   compute::BufferView<float> dst, uint32_t rows,
                                   uint32_t cols) noexcept
{
    if (rows == 0u || cols == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(rows) * cols, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _gather_shader(src, index, dst, rows, cols)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::scatter_rows(compute::CommandList &cmd, compute::BufferView<float> src,
                                    compute::BufferView<uint32_t> row_index,
                                    compute::BufferView<float> dst, uint32_t rows,
                                    uint32_t cols) noexcept
{
    if (rows == 0u || cols == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(rows) * cols, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _scatter_shader(src, row_index, dst, rows, cols)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::moe_reduce(compute::CommandList &cmd, compute::BufferView<float> grouped,
                                  compute::BufferView<float> weights,
                                  compute::BufferView<uint32_t> slot_rows,
                                  compute::BufferView<float> out, uint32_t tokens,
                                  uint32_t top_k, uint32_t hidden) noexcept
{
    if (tokens == 0u || top_k == 0u || hidden == 0u)
    {
        return Status::success();
    }
    auto plan = plan_items(static_cast<uint64_t>(tokens) * hidden, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _moe_reduce_shader(grouped, weights, slot_rows, out, tokens, top_k, hidden)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status Inkling2DslOps::logit_softcap(compute::CommandList &cmd, compute::BufferView<float> logits,
                                     uint32_t count, float cap) noexcept
{
    if (count == 0u || !(cap > 0.0f))
    {
        return Status::success();
    }
    auto plan = plan_items(count, 256u);
    if (!plan.ok())
    {
        return plan.status;
    }
    cmd << _softcap_shader(logits, count, cap)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

}// namespace luisa::inkling2
