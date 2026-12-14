// Inkling-2-Mini DSpark drafter -- DSL operator implementation.
#include "inference/inkling_2_mini/inkling2_dspark_ops.h"

#include <cstdio>

#include <luisa/dsl/sugar.h>

namespace luisa::inkling2
{

using namespace luisa::compute;

namespace
{


using KDsRope = compute::Kernel2D<void(compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                       uint32_t, uint32_t, uint32_t, float)>;
using KDsHeadNorm = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                           uint32_t, uint32_t, uint32_t, float)>;
using KDsBlockInput = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;
using KDsAttn = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                       compute::Buffer<float>, compute::Buffer<float>,
                                       compute::Buffer<float>, compute::Buffer<float>,
                                       uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                       uint32_t)>;
using KDsSwiglu = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                         compute::Buffer<float>, uint32_t)>;
using KDsTapMix = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                         compute::Buffer<float>, compute::Buffer<float>,
                                         uint32_t, uint32_t, uint32_t, float)>;
using KDsGru = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                      compute::Buffer<float>, uint32_t)>;
using KDsCombine = compute::Kernel2D<void(compute::Buffer<float>, uint32_t,
                                          compute::Buffer<uint32_t>, compute::Buffer<float>,
                                          compute::Buffer<float>, compute::Buffer<float>,
                                          compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                          float, uint32_t)>;

[[nodiscard]] Status err_ops(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

[[nodiscard]] inline auto flat_id() noexcept
{
    return dispatch_y() * dispatch_size().x + dispatch_x();
}

// One warp per (row, head): rotate the NeoX pairs (i, i + rope_dim/2).
[[nodiscard]] KDsRope make_rope_kernel(uint32_t head_dim) noexcept
{
    KDsRope kernel = [head_dim](BufferFloat x, Var<uint> rows, Var<uint> heads, Var<uint> hd,
                      Var<uint> rope_dim, Var<uint> pos0, Var<uint> head_dim_arg,
                      Var<float> theta) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(32u);
        set_name("dspark_rope_heads");
        const auto linear = flat_id();
        const auto item = linear / 32u;
        const auto lane = linear % 32u;
        $if (item < rows * heads & hd == head_dim & head_dim_arg == head_dim) {
            const auto row = item / heads;
            const auto base = item * head_dim;
            const auto pos = cast<float>(pos0 + row);
            const auto half = rope_dim / 2u;
            $for (i, lane, half, 32u) {
                const auto inv_freq = pow(theta, -cast<float>(2u * i) / cast<float>(rope_dim));
                const auto angle = pos * inv_freq;
                const auto c = cos(angle);
                const auto s = sin(angle);
                const auto x0 = x.read(base + i);
                const auto x1 = x.read(base + i + half);
                x.write(base + i, x0 * c - x1 * s);
                x.write(base + i + half, x0 * s + x1 * c);
            };
        };
    };
    return kernel;
}

// One warp per (row, head): weighted RMSNorm in place.
[[nodiscard]] KDsHeadNorm make_head_norm_kernel(uint32_t head_dim) noexcept
{
    KDsHeadNorm kernel = [head_dim](BufferFloat x, BufferFloat w, Var<uint> rows, Var<uint> heads,
                      Var<uint> hd, Var<float> eps) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(32u);
        set_name("dspark_head_norm");
        const auto linear = flat_id();
        const auto item = linear / 32u;
        const auto lane = linear % 32u;
        $if (item < rows * heads & hd == head_dim) {
            const auto base = item * head_dim;
            Var<float> sumsq = def(0.0f);
            $for (d, lane, head_dim, 32u) {
                const auto v = x.read(base + d);
                sumsq += v * v;
            };
            sumsq = warp_active_sum(sumsq);
            const auto scale = 1.0f / sqrt(sumsq / cast<float>(head_dim) + eps);
            $for (d, lane, head_dim, 32u) {
                x.write(base + d, x.read(base + d) * scale * w.read(d));
            };
        };
    };
    return kernel;
}

// Elementwise: out[0] = embd[0] (already normed), out[t>0] = mask[t-1].
[[nodiscard]] KDsBlockInput make_block_input_kernel() noexcept
{
    KDsBlockInput kernel = [](BufferFloat embd, BufferFloat mask, BufferFloat out, Var<uint> drafts,
              Var<uint> hidden, Var<uint> mask_rows) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("dspark_block_input");
        const auto i = flat_id();
        $if (i < drafts * hidden) {
            const auto t = i / hidden;
            const auto h = i % hidden;
            $if (t == 0u) {
                out.write(i, embd.read(h));
            } $else {
                // mask_rows == 1: the unsloth shared mask vector serves every
                // draft slot; mainline has one row per slot.
                const auto mask_row = ite(mask_rows == 1u, 0u, t - 1u);
                $if (mask_row < mask_rows) {
                    out.write(i, mask.read(mask_row * hidden + h));
                };
            };
        };
    };
    return kernel;
}

// One warp per (block token, q head). Keys: cache [window_begin, pos0) plus the
// whole block's own K/V (non-causal). SWA layers use the anchor's window for
// every query of the block (block-uniform mask row).
[[nodiscard]] KDsAttn make_block_attention_kernel(uint32_t head_dim) noexcept
{
    KDsAttn kernel = [head_dim](BufferFloat q, BufferFloat block_k, BufferFloat block_v, BufferFloat k_cache,
                      BufferFloat v_cache, BufferFloat out, Var<uint> drafts, Var<uint> pos0,
                      Var<uint> heads, Var<uint> kv_heads, Var<uint> kv_dim, Var<uint> window,
                      Var<uint> is_swa) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(32u);
        set_name("dspark_block_attention");
        Shared<float> sh_max{32u};
        Shared<float> sh_sum{32u};
        Shared<float> sh_meta{2u};
        Shared<float> sh_acc{32u * head_dim};
        const auto linear = flat_id();
        const auto item = linear / 32u;
        const auto lane = linear % 32u;
        $if (item < drafts * heads) {
            const auto t = item / heads;
            const auto h = item % heads;
            const auto group = heads / kv_heads;
            const auto kv_head = h / group;
            const auto kv_base = kv_head * head_dim;
            const auto q_base = item * head_dim;
            // Block-uniform window: derived from the ANCHOR position pos0.
            const auto window_begin = ite(pos0 + 1u > window, pos0 + 1u - window, 0u);
            const auto k_begin = ite(is_swa != 0u, window_begin, 0u);
            Var<float> m = def(-1.0e30f);
            Var<float> l = def(0.0f);
            Local<float> acc{head_dim};
            $for (d, 0u, head_dim, 1u) { acc[d] = 0.0f; };
            // Cached context keys.
            $for (k, k_begin + lane, pos0, 32u) {
                Var<float> score = def(0.0f);
                $for (d, 0u, head_dim, 1u) {
                    score += q.read(q_base + d) * k_cache.read(k * kv_dim + kv_base + d);
                };
                score = score / sqrt(cast<float>(head_dim));
                const auto new_max = ite(l > 0.0f, max(m, score), score);
                const auto correction = ite(l > 0.0f, exp(m - new_max), 0.0f);
                const auto p = exp(score - new_max);
                l = l * correction + p;
                m = new_max;
                $for (d, 0u, head_dim, 1u) {
                    acc[d] = acc[d] * correction + p * v_cache.read(k * kv_dim + kv_base + d);
                };
            };
            // The block's own keys: every query sees the whole block.
            $for (k, lane, drafts, 32u) {
                Var<float> score = def(0.0f);
                $for (d, 0u, head_dim, 1u) {
                    score += q.read(q_base + d) * block_k.read(k * kv_dim + kv_base + d);
                };
                score = score / sqrt(cast<float>(head_dim));
                const auto new_max = ite(l > 0.0f, max(m, score), score);
                const auto correction = ite(l > 0.0f, exp(m - new_max), 0.0f);
                const auto p = exp(score - new_max);
                l = l * correction + p;
                m = new_max;
                $for (d, 0u, head_dim, 1u) {
                    acc[d] = acc[d] * correction + p * block_v.read(k * kv_dim + kv_base + d);
                };
            };
            sh_max[lane] = m;
            sh_sum[lane] = l;
            $for (d, 0u, head_dim, 1u) { sh_acc[lane * head_dim + d] = acc[d]; };
            sync_block();
            $if (lane == 0u) {
                Var<float> m_total = def(-1.0e30f);
                $for (i, 0u, 32u, 1u) {
                    $if (sh_sum[i] > 0.0f) { m_total = max(m_total, sh_max[i]); };
                };
                Var<float> l_total = def(0.0f);
                $for (i, 0u, 32u, 1u) {
                    $if (sh_sum[i] > 0.0f) { l_total += sh_sum[i] * exp(sh_max[i] - m_total); };
                };
                sh_meta[0] = m_total;
                sh_meta[1] = ite(l_total > 0.0f, 1.0f / l_total, 0.0f);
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
                out.write(q_base + d, a * inv_total);
            };
        };
    };
    return kernel;
}

[[nodiscard]] KDsSwiglu make_swiglu_kernel() noexcept
{
    KDsSwiglu kernel = [](BufferFloat gate, BufferFloat up, BufferFloat out, Var<uint> count) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("dspark_swiglu");
        const auto i = flat_id();
        $if (i < count) {
            const auto g = gate.read(i);
            out.write(i, g / (1.0f + exp(-g)) * up.read(i));
        };
    };
    return kernel;
}

// One block (128 threads) per token: mix the taps, RMSNorm, apply the norm weight.
[[nodiscard]] KDsTapMix make_tap_mix_kernel(uint32_t block) noexcept
{
    const uint32_t warps = block / 32u;
    KDsTapMix kernel = [block, warps](BufferFloat feats, BufferFloat mix, BufferFloat norm, BufferFloat out,
                          Var<uint> tokens, Var<uint> taps, Var<uint> hidden,
                          Var<float> eps) noexcept {
        set_block_size(block, 1u, 1u);
        set_warp_size(32u);
        set_name("dspark_tap_mix");
        Shared<float> partial{warps};
        const auto linear = flat_id();
        const auto t = linear / block;
        const auto tid = linear % block;
        const auto lane = tid % 32u;
        const auto wid = tid / 32u;
        $if (t < tokens) {
            const auto base = t * hidden;
            // mixed[h] = sum_j mix[j] * feats[t, j, h]
            $for (h, tid, hidden, block) {
                Var<float> acc = def(0.0f);
                $for (j, 0u, taps, 1u) {
                    acc += mix.read(j) * feats.read((t * taps + j) * hidden + h);
                };
                out.write(base + h, acc);
            };
            sync_block();
            Var<float> sumsq = def(0.0f);
            $for (h, tid, hidden, block) {
                const auto v = out.read(base + h);
                sumsq += v * v;
            };
            sumsq = warp_active_sum(sumsq);
            $if (lane == 0u) { partial[wid] = sumsq; };
            sync_block();
            sumsq = def(0.0f);
            $for (i, 0u, warps, 1u) { sumsq += partial[i]; };
            const auto scale = 1.0f / sqrt(sumsq / cast<float>(hidden) + eps);
            $for (h, tid, hidden, block) {
                out.write(base + h, out.read(base + h) * scale * norm.read(h));
            };
        };
    };
    return kernel;
}

// One block: GRU state update + tanh output over the rank.
[[nodiscard]] KDsGru make_gru_kernel(uint32_t block) noexcept
{
    KDsGru kernel = [block](BufferFloat gru, BufferFloat state, BufferFloat markov,
                   Var<uint> rank) noexcept {
        set_block_size(block, 1u, 1u);
        set_name("dspark_gru_step");
        const auto linear = flat_id();
        const auto r = linear;// one block only; grid covers rank
        $if (r < rank) {
            const auto gate = 1.0f / (1.0f + exp(-gru.read(r)));
            const auto cand = tanh(gru.read(rank + r));
            state.write(r, gate * state.read(r) + (1.0f - gate) * cand);
            markov.write(r, tanh(gru.read(2u * rank + r)));
        };
    };
    return kernel;
}

// One warp per vocabulary row: col[v] = softcap(base + w2[v] . markov + b[v]).
// w2 is packed BF16 (2 codes/word) or Q8_0 (4 int8 codes/word + f32 scale/32).
[[nodiscard]] KDsCombine make_combine_kernel(bool q8) noexcept
{
    KDsCombine kernel = [q8](BufferFloat base, Var<uint> slot, BufferUInt w2, BufferFloat w2_scales,
                BufferFloat w2_bias, BufferFloat markov, BufferFloat col, Var<uint> vocab,
                Var<uint> rank, Var<uint> has_bias, Var<float> cap,
                Var<uint> base_stride) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(32u);
        set_name("dspark_markov_combine");
        const auto linear = flat_id();
        const auto v = linear / 32u;
        const auto lane = linear % 32u;
        $if (v < vocab) {
            Var<float> acc = def(0.0f);
            $if (q8) {
                const auto words_per_row = rank / 4u;
                const auto row_base = v * words_per_row;
                $for (w, lane, words_per_row, 32u) {
                    const auto word = w2.read(row_base + w);
                    const auto scale = w2_scales.read(v * (rank / 32u) + w / 8u);
                    $for (c, 0u, 4u, 1u) {
                        const auto code = (word >> (8u * c)) & 0xFFu;
                        const auto value = cast<float>(cast<int>(code ^ 0x80u) - 128) * scale;
                        acc += value * markov.read(w * 4u + c);
                    };
                };
            } $else {
                const auto words_per_row = rank / 2u;
                const auto row_base = v * words_per_row;
                $for (w, lane, words_per_row, 32u) {
                    const auto word = w2.read(row_base + w);
                    const auto lo = as<float>((word & 0xFFFFu) << 16u);
                    const auto hi = as<float>(word & 0xFFFF0000u);
                    acc += lo * markov.read(w * 2u) + hi * markov.read(w * 2u + 1u);
                };
            };
            acc = warp_active_sum(acc);
            $if (lane == 0u) {
                Var<float> x = base.read(slot * base_stride + v) + acc;
                $if (has_bias != 0u) { x += w2_bias.read(v); };
                $if (cap > 0.0f) { x = cap * tanh(x / cap); };
                col.write(v, x);
            };
        };
    };
    return kernel;
}

}// namespace

Result<DsparkOps::Ptr> DsparkOps::create(compute::Device &device, const DsparkGeometry &geometry,
                                         Inkling2DslOps &shared) noexcept
{
    using R = Result<Ptr>;
    if (auto s = geometry.validate(); !s.ok()) { return R::failure(s); }
    if (!device.backend_name().empty() && device.compute_warp_size() != 32u)
    {
        return R::failure(err_ops(StatusCode::unsupported,
                                  "the DSpark operator set requires a 32-lane warp",
                                  luisa::string{device.backend_name()}));
    }
    Ptr ops{new (luisa::allocate_with_allocator<DsparkOps>()) DsparkOps{}};
    ops->_geometry = geometry;
    ops->_shared = &shared;
    ops->_rope_shader = device.compile(make_rope_kernel(geometry.head_dim));
    ops->_head_norm_shader = device.compile(make_head_norm_kernel(geometry.head_dim));
    ops->_block_input_shader = device.compile(make_block_input_kernel());
    ops->_attn_shader = device.compile(make_block_attention_kernel(geometry.head_dim));
    ops->_swiglu_shader = device.compile(make_swiglu_kernel());
    ops->_tap_mix_shader = device.compile(make_tap_mix_kernel(128u));
    ops->_gru_shader = device.compile(make_gru_kernel(256u));
    ops->_combine_bf16_shader = device.compile(make_combine_kernel(false));
    ops->_combine_q8_shader = device.compile(make_combine_kernel(true));
    return R::success(std::move(ops));
}

Result<std::pair<uint32_t, uint32_t>> DsparkOps::plan_items(uint64_t items, uint32_t block) noexcept
{
    using R = Result<std::pair<uint32_t, uint32_t>>;
    if (block == 0u || block % 32u != 0u)
    {
        return R::failure(err_ops(StatusCode::invalid_argument,
                                  "block size must be a nonzero multiple of 32"));
    }
    if (items == 0u) { return R::success({0u, 1u}); }
    if (items > 0xFFFFFFFFull)
    {
        return R::failure(err_ops(StatusCode::out_of_memory, "dispatch exceeds the thread envelope"));
    }
    const uint64_t blocks = (items + block - 1u) / block;
    const uint64_t gx = blocks > 65535ull ? 65535ull : blocks;
    const uint64_t per_row = gx * block;
    uint64_t gy = (items + per_row - 1u) / per_row;
    if (gy == 0u) { gy = 1u; }
    if (gy > 0xFFFFFFFFull)
    {
        return R::failure(err_ops(StatusCode::out_of_memory, "dispatch exceeds the grid envelope"));
    }
    return R::success({static_cast<uint32_t>(gx * block), static_cast<uint32_t>(gy)});
}

Status DsparkOps::rope_heads(compute::CommandList &cmd, compute::BufferView<float> x,
                             uint32_t rows, uint32_t heads, uint32_t pos0) noexcept
{
    if (rows == 0u || heads == 0u) { return Status::success(); }
    auto plan = plan_items(static_cast<uint64_t>(rows) * heads * 32u, 32u);
    if (!plan.ok()) { return plan.status; }
    if (plan.value->first == 0u) { return Status::success(); }
    cmd << _rope_shader(x, rows, heads, _geometry.head_dim, _geometry.rope_dim, pos0,
                        _geometry.head_dim, _geometry.rope_theta)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status DsparkOps::head_norm(compute::CommandList &cmd, compute::BufferView<float> x,
                            compute::BufferView<float> weight, uint32_t rows,
                            uint32_t heads) noexcept
{
    if (rows == 0u || heads == 0u) { return Status::success(); }
    auto plan = plan_items(static_cast<uint64_t>(rows) * heads * 32u, 32u);
    if (!plan.ok()) { return plan.status; }
    cmd << _head_norm_shader(x, weight, rows, heads, _geometry.head_dim, _geometry.rms_eps)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status DsparkOps::block_input(compute::CommandList &cmd, compute::BufferView<float> embd,
                              compute::BufferView<float> mask, compute::BufferView<float> out,
                              uint32_t drafts) noexcept
{
    auto plan = plan_items(static_cast<uint64_t>(drafts) * _geometry.hidden, 256u);
    if (!plan.ok()) { return plan.status; }
    // Use the shape table of mask_embd: mainline [mask_rows, H], unsloth [1, H]
    // (the shared mask vector serves every draft slot).
    uint32_t mask_rows = 1u, mask_cols = 0u;
    if (!dspark_tensor_shape(DsparkRole::mask_embd, 0u, _geometry, mask_rows, mask_cols))
    {
        mask_rows = _geometry.has_markov_context ? _geometry.mask_rows() : 1u;
    }
    cmd << _block_input_shader(embd, mask, out, drafts, _geometry.hidden, mask_rows)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status DsparkOps::block_attention(compute::CommandList &cmd, compute::BufferView<float> q,
                                  compute::BufferView<float> block_k,
                                  compute::BufferView<float> block_v,
                                  compute::BufferView<float> k_cache,
                                  compute::BufferView<float> v_cache,
                                  compute::BufferView<float> out, uint32_t drafts, uint32_t pos0,
                                  bool is_swa) noexcept
{
    auto plan = plan_items(static_cast<uint64_t>(drafts) * _geometry.num_heads * 32u, 32u);
    if (!plan.ok()) { return plan.status; }
    cmd << _attn_shader(q, block_k, block_v, k_cache, v_cache, out, drafts, pos0,
                        _geometry.num_heads, _geometry.num_kv_heads, _geometry.kv_dim(),
                        is_swa ? _geometry.swa_window_effective : 0u, is_swa ? 1u : 0u)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status DsparkOps::swiglu(compute::CommandList &cmd, compute::BufferView<float> gate,
                         compute::BufferView<float> up, compute::BufferView<float> out,
                         uint32_t count) noexcept
{
    if (count == 0u) { return Status::success(); }
    auto plan = plan_items(count, 256u);
    if (!plan.ok()) { return plan.status; }
    cmd << _swiglu_shader(gate, up, out, count)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status DsparkOps::tap_mix(compute::CommandList &cmd, compute::BufferView<float> feats,
                          compute::BufferView<float> mix, compute::BufferView<float> norm,
                          compute::BufferView<float> out, uint32_t tokens) noexcept
{
    if (tokens == 0u) { return Status::success(); }
    auto plan = plan_items(static_cast<uint64_t>(tokens) * 128u, 128u);
    if (!plan.ok()) { return plan.status; }
    cmd << _tap_mix_shader(feats, mix, norm, out, tokens, _geometry.num_taps(), _geometry.hidden,
                           _geometry.rms_eps)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status DsparkOps::gru_step(compute::CommandList &cmd, compute::BufferView<float> gru,
                           compute::BufferView<float> state,
                           compute::BufferView<float> markov) noexcept
{
    auto plan = plan_items(_geometry.markov_rank, 256u);
    if (!plan.ok()) { return plan.status; }
    cmd << _gru_shader(gru, state, markov, _geometry.markov_rank)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status DsparkOps::markov_combine(compute::CommandList &cmd, compute::BufferView<float> base,
                                 uint32_t slot, compute::BufferView<uint32_t> w2,
                                 compute::BufferView<float> w2_scales,
                                 compute::BufferView<float> w2_bias,
                                 compute::BufferView<float> markov,
                                 compute::BufferView<float> col,
                                 Inkling2WeightFormat w2_storage) noexcept
{
    if (w2_storage != Inkling2WeightFormat::bf16 && w2_storage != Inkling2WeightFormat::q8_0)
    {
        return err_ops(StatusCode::unsupported,
                       "markov_combine supports bf16 and q8_0 packed weights only");
    }
    auto plan = plan_items(static_cast<uint64_t>(_geometry.vocab) * 32u, 32u);
    if (!plan.ok()) { return plan.status; }
    auto &shader = w2_storage == Inkling2WeightFormat::q8_0 ? _combine_q8_shader
                                                           : _combine_bf16_shader;
    cmd << shader(base, slot, w2, w2_scales, w2_bias, markov, col, _geometry.vocab,
                  _geometry.markov_rank, static_cast<bool>(w2_bias) ? 1u : 0u,
                  _geometry.softcap, _geometry.vocab_padded)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

}// namespace luisa::inkling2
