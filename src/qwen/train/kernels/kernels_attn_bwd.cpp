#include "train/kernels/kernels_attn_bwd.h"

#include "train/kernels/common.h"

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {
constexpr uint32_t kThreads = 128u;
constexpr uint32_t kMaxHeadDim = 256u;
constexpr uint32_t kDimsPerThread = kMaxHeadDim / kThreads;

[[nodiscard]] Var<uint> key_visible(const BufferInt &doc_ids, Var<uint> use_doc_ids,
                                    Var<int> query_doc, Var<uint> key) noexcept {
    Var<uint> visible = def(1u);
    $if (use_doc_ids != 0u) {
        visible = ite(doc_ids.read(key) == query_doc, 1u, 0u);
    };
    return visible;
}
}// namespace

TrainAttnGatedFwdKernel make_attn_gated_train_fwd_kernel() noexcept {
    TrainAttnGatedFwdKernel kernel = [](BufferFloat q, BufferFloat k, BufferFloat v,
                                        BufferFloat gate, BufferInt doc_ids,
                                        BufferFloat out, BufferFloat o_raw, BufferFloat lse,
                                        Var<uint> tokens, Var<uint> q_heads, Var<uint> kv_heads,
                                        Var<uint> head_dim, Var<float> scale,
                                        Var<uint> use_doc_ids) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_attn_gated_fwd");
        Shared<float> score_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < tokens * q_heads & head_dim > 0u & head_dim <= kMaxHeadDim) {
            const auto i = row / q_heads;
            const auto h = row % q_heads;
            const auto kvh = h / (q_heads / kv_heads);
            const auto q_base = row * head_dim;
            Var<int> query_doc = def(0);
            $if (use_doc_ids != 0u) { query_doc = doc_ids.read(i); };
            Local<float> acc{kDimsPerThread};
            for (uint32_t c = 0u; c < kDimsPerThread; ++c) { acc[c] = 0.0f; }
            Var<float> run_m = def(-3.0e38f);
            Var<float> run_l = def(0.0f);
            $for (j, 0u, i + 1u) {
                const auto visible = key_visible(doc_ids, use_doc_ids, query_doc, j);
                $if (visible != 0u) {
                    const auto kv_base = (j * kv_heads + kvh) * head_dim;
                    Var<float> score = def(0.0f);
                    $for (d, tid, head_dim, kThreads) {
                        score += q.read(q_base + d) * k.read(kv_base + d);
                    };
                    score = detail::block_sum<kThreads>(score, score_partial);
                    // Every lane has consumed score_partial before the next key.
                    sync_block();
                    score *= scale;
                    const auto new_m = max(run_m, score);
                    const auto correction = exp(run_m - new_m);
                    const auto p = exp(score - new_m);
                    run_l = run_l * correction + p;
                    for (uint32_t c = 0u; c < kDimsPerThread; ++c) {
                        const auto d = tid + c * kThreads;
                        $if (d < head_dim) {
                            acc[c] = acc[c] * correction + p * v.read(kv_base + d);
                        };
                    }
                    run_m = new_m;
                };
            };
            const auto inv_l = 1.0f / run_l;
            $if (tid == 0u) { lse.write(row, run_m + log(run_l)); };
            for (uint32_t c = 0u; c < kDimsPerThread; ++c) {
                const auto d = tid + c * kThreads;
                $if (d < head_dim) {
                    const auto value = acc[c] * inv_l;
                    o_raw.write(q_base + d, value);
                    out.write(q_base + d, value * detail::sigmoid(gate.read(q_base + d)));
                };
            }
        };
    };
    return kernel;
}

TrainAttnGateAndDBwdKernel make_attn_gate_and_d_bwd_kernel() noexcept {
    TrainAttnGateAndDBwdKernel kernel = [](BufferFloat dout, BufferFloat gate, BufferFloat o_raw,
                                           BufferFloat do_raw, BufferFloat dgate, BufferFloat row_d,
                                           Var<uint> tokens, Var<uint> q_heads,
                                           Var<uint> head_dim) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_attn_gate_and_d_bwd");
        Shared<float> partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < tokens * q_heads & head_dim > 0u) {
            const auto base = row * head_dim;
            Var<float> sum = def(0.0f);
            $for (d, tid, head_dim, kThreads) {
                const auto index = base + d;
                const auto s = detail::sigmoid(gate.read(index));
                const auto dor = dout.read(index) * s;
                do_raw.write(index, dor);
                dgate.write(index, dout.read(index) * o_raw.read(index) * s * (1.0f - s));
                sum += dor * o_raw.read(index);
            };
            sum = detail::block_sum<kThreads>(sum, partial);
            $if (tid == 0u) { row_d.write(row, sum); };
        };
    };
    return kernel;
}

TrainAttnDqBwdKernel make_attn_dq_bwd_kernel() noexcept {
    TrainAttnDqBwdKernel kernel = [](BufferFloat q, BufferFloat k, BufferFloat v,
                                     BufferFloat do_raw, BufferFloat lse, BufferInt doc_ids,
                                     BufferFloat row_d, BufferFloat dq,
                                     Var<uint> tokens, Var<uint> q_heads, Var<uint> kv_heads,
                                     Var<uint> head_dim, Var<float> scale,
                                     Var<uint> use_doc_ids) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_attn_dq_bwd");
        Shared<float> score_partial{kThreads / 32u};
        Shared<float> dp_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < tokens * q_heads & head_dim > 0u & head_dim <= kMaxHeadDim) {
            const auto i = row / q_heads;
            const auto h = row % q_heads;
            const auto kvh = h / (q_heads / kv_heads);
            const auto q_base = row * head_dim;
            Var<int> query_doc = def(0);
            $if (use_doc_ids != 0u) { query_doc = doc_ids.read(i); };
            Local<float> acc{kDimsPerThread};
            for (uint32_t c = 0u; c < kDimsPerThread; ++c) { acc[c] = 0.0f; }
            $for (j, 0u, i + 1u) {
                const auto visible = key_visible(doc_ids, use_doc_ids, query_doc, j);
                $if (visible != 0u) {
                    const auto kv_base = (j * kv_heads + kvh) * head_dim;
                    Var<float> score = def(0.0f);
                    Var<float> dp = def(0.0f);
                    $for (d, tid, head_dim, kThreads) {
                        score += q.read(q_base + d) * k.read(kv_base + d);
                        dp += do_raw.read(q_base + d) * v.read(kv_base + d);
                    };
                    score = detail::block_sum<kThreads>(score, score_partial);
                    dp = detail::block_sum<kThreads>(dp, dp_partial);
                    sync_block();
                    const auto p = exp(score * scale - lse.read(row));
                    const auto ds = scale * p * (dp - row_d.read(row));
                    for (uint32_t c = 0u; c < kDimsPerThread; ++c) {
                        const auto d = tid + c * kThreads;
                        $if (d < head_dim) { acc[c] += ds * k.read(kv_base + d); };
                    }
                };
            };
            for (uint32_t c = 0u; c < kDimsPerThread; ++c) {
                const auto d = tid + c * kThreads;
                $if (d < head_dim) { dq.write(q_base + d, acc[c]); };
            }
        };
    };
    return kernel;
}

TrainAttnDkDvBwdKernel make_attn_dk_dv_bwd_kernel() noexcept {
    TrainAttnDkDvBwdKernel kernel = [](BufferFloat q, BufferFloat k, BufferFloat v,
                                       BufferFloat do_raw, BufferFloat lse, BufferInt doc_ids,
                                       BufferFloat row_d, BufferFloat dk, BufferFloat dv,
                                       Var<uint> tokens, Var<uint> q_heads, Var<uint> kv_heads,
                                       Var<uint> head_dim, Var<float> scale,
                                       Var<uint> use_doc_ids) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_attn_dk_dv_bwd");
        Shared<float> score_partial{kThreads / 32u};
        Shared<float> dp_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < tokens * kv_heads & head_dim > 0u & head_dim <= kMaxHeadDim) {
            const auto j = row / kv_heads;
            const auto kvh = row % kv_heads;
            const auto ratio = q_heads / kv_heads;
            const auto kv_base = row * head_dim;
            Var<int> key_doc = def(0);
            $if (use_doc_ids != 0u) { key_doc = doc_ids.read(j); };
            Local<float> acc_k{kDimsPerThread};
            Local<float> acc_v{kDimsPerThread};
            for (uint32_t c = 0u; c < kDimsPerThread; ++c) {
                acc_k[c] = 0.0f;
                acc_v[c] = 0.0f;
            }
            $for (h, kvh * ratio, (kvh + 1u) * ratio) {
                $for (i, j, tokens) {
                    Var<uint> visible = def(1u);
                    $if (use_doc_ids != 0u) { visible = ite(doc_ids.read(i) == key_doc, 1u, 0u); };
                    $if (visible != 0u) {
                        const auto q_row = i * q_heads + h;
                        const auto q_base = q_row * head_dim;
                        Var<float> score = def(0.0f);
                        Var<float> dp = def(0.0f);
                        $for (d, tid, head_dim, kThreads) {
                            score += q.read(q_base + d) * k.read(kv_base + d);
                            dp += do_raw.read(q_base + d) * v.read(kv_base + d);
                        };
                        score = detail::block_sum<kThreads>(score, score_partial);
                        dp = detail::block_sum<kThreads>(dp, dp_partial);
                        sync_block();
                        const auto p = exp(score * scale - lse.read(q_row));
                        const auto ds = scale * p * (dp - row_d.read(q_row));
                        for (uint32_t c = 0u; c < kDimsPerThread; ++c) {
                            const auto d = tid + c * kThreads;
                            $if (d < head_dim) {
                                acc_k[c] += ds * q.read(q_base + d);
                                acc_v[c] += p * do_raw.read(q_base + d);
                            };
                        }
                    };
                };
            };
            for (uint32_t c = 0u; c < kDimsPerThread; ++c) {
                const auto d = tid + c * kThreads;
                $if (d < head_dim) {
                    dk.write(kv_base + d, acc_k[c]);
                    dv.write(kv_base + d, acc_v[c]);
                };
            }
        };
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
