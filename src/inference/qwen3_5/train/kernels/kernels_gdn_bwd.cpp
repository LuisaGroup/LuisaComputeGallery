#include "train/kernels/kernels_gdn_bwd.h"

#include "train/kernels/common.h"

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kRecurrentThreads = 128u;
constexpr uint32_t kMaxRecurrentHeadDim = 128u;

[[nodiscard]] Var<uint> same_document(const BufferInt &doc_ids, Var<uint> use_doc_ids,
                                      Var<uint> a, Var<uint> b) noexcept {
    Var<uint> same = def(1u);
    $if (use_doc_ids != 0u) { same = ite(doc_ids.read(a) == doc_ids.read(b), 1u, 0u); };
    return same;
}

[[nodiscard]] Var<float> softplus(Var<float> x, Var<float> threshold) noexcept {
    Var<float> result = def(x);
    $if (x <= threshold) { result = log(1.0f + exp(x)); };
    return result;
}

}// namespace

TrainGdnConvFwdKernel make_gdn_conv1d_train_fwd_kernel() noexcept {
    TrainGdnConvFwdKernel kernel = [](BufferFloat src, BufferFloat weight, BufferInt doc_ids,
                                      BufferFloat out, BufferFloat u, Var<uint> tokens,
                                      Var<uint> channels, Var<uint> kernel_size,
                                      Var<uint> use_doc_ids) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_conv1d_fwd");
        const auto id = detail::linear_id();
        $if (id < tokens * channels & kernel_size > 0u) {
            const auto t = id / channels;
            const auto c = id % channels;
            Var<float> sum = def(0.0f);
            $for (j, kernel_size) {
                $if (t + j + 1u >= kernel_size) {
                    const auto s = t + j + 1u - kernel_size;
                    $if (same_document(doc_ids, use_doc_ids, t, s) != 0u) {
                        sum += src.read(s * channels + c) * weight.read(c * kernel_size + j);
                    };
                };
            };
            u.write(id, sum);
            out.write(id, detail::silu(sum));
        };
    };
    return kernel;
}

TrainGdnConvDsrcKernel make_gdn_conv1d_bwd_dsrc_kernel() noexcept {
    TrainGdnConvDsrcKernel kernel = [](BufferFloat weight, BufferFloat u, BufferInt doc_ids,
                                       BufferFloat dy, BufferFloat dsrc, Var<uint> tokens,
                                       Var<uint> channels, Var<uint> kernel_size,
                                       Var<uint> use_doc_ids) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_conv1d_bwd_dsrc");
        const auto id = detail::linear_id();
        $if (id < tokens * channels & kernel_size > 0u) {
            const auto t = id / channels;
            const auto c = id % channels;
            Var<float> sum = def(0.0f);
            $for (j, kernel_size) {
                const auto s = t + kernel_size - 1u - j;
                $if (s < tokens & same_document(doc_ids, use_doc_ids, t, s) != 0u) {
                    const auto index = s * channels + c;
                    const auto du = dy.read(index) * detail::silu_grad(u.read(index));
                    sum += du * weight.read(c * kernel_size + j);
                };
            };
            dsrc.write(id, sum);
        };
    };
    return kernel;
}

TrainGdnConvDwPartialKernel make_gdn_conv1d_bwd_dw_partial_kernel() noexcept {
    TrainGdnConvDwPartialKernel kernel = [](BufferFloat src, BufferFloat u, BufferInt doc_ids,
                                            BufferFloat dy, BufferFloat partial, Var<uint> tokens,
                                            Var<uint> channels, Var<uint> kernel_size,
                                            Var<uint> num_row_blocks, Var<uint> rows_per_block,
                                            Var<uint> use_doc_ids) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_conv1d_bwd_dw_partial");
        const auto block = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (block < num_row_blocks & rows_per_block > 0u) {
            const auto count = channels * kernel_size;
            const auto row0 = block * rows_per_block;
            const auto row1 = min(tokens, row0 + rows_per_block);
            $for (index, tid, count, kThreads) {
                const auto c = index / kernel_size;
                const auto j = index % kernel_size;
                Var<float> sum = def(0.0f);
                $for (t, row0, row1) {
                    $if (t + j + 1u >= kernel_size) {
                        const auto s = t + j + 1u - kernel_size;
                        $if (same_document(doc_ids, use_doc_ids, t, s) != 0u) {
                            const auto ui = t * channels + c;
                            const auto du = dy.read(ui) * detail::silu_grad(u.read(ui));
                            sum += du * src.read(s * channels + c);
                        };
                    };
                };
                partial.write(block * count + index, sum);
            };
        };
    };
    return kernel;
}

TrainGdnConvDwReduceKernel make_gdn_conv1d_bwd_dw_reduce_kernel() noexcept {
    TrainGdnConvDwReduceKernel kernel = [](BufferFloat partial, BufferFloat dw,
                                           Var<uint> count, Var<uint> num_row_blocks,
                                           Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_conv1d_bwd_dw_reduce");
        const auto id = detail::linear_id();
        $if (id < count) {
            Var<float> sum = def(0.0f);
            $for (block, num_row_blocks) { sum += partial.read(block * count + id); };
            $if (accumulate != 0u) { sum += dw.read(id); };
            dw.write(id, sum);
        };
    };
    return kernel;
}

TrainGdnConvDwFusedKernel make_gdn_conv1d_bwd_dw_fused_kernel() noexcept {
    TrainGdnConvDwFusedKernel kernel = [](BufferFloat src, BufferFloat u, BufferInt doc_ids,
                                          BufferFloat dy, BufferFloat dw, Var<uint> tokens,
                                          Var<uint> channels, Var<uint> kernel_size,
                                          Var<uint> use_doc_ids, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_conv1d_bwd_dw_fused");
        const auto count = channels * kernel_size;
        const auto index = detail::linear_id();
        $if (index < count & kernel_size > 0u) {
            const auto c = index / kernel_size;
            const auto j = index % kernel_size;
            Var<float> sum = def(0.0f);
            $for (t, tokens) {
                $if (t + j + 1u >= kernel_size) {
                    const auto s = t + j + 1u - kernel_size;
                    $if (same_document(doc_ids, use_doc_ids, t, s) != 0u) {
                        const auto ui = t * channels + c;
                        const auto du = dy.read(ui) * detail::silu_grad(u.read(ui));
                        sum += du * src.read(s * channels + c);
                    };
                };
            };
            $if (accumulate != 0u) { sum += dw.read(index); };
            dw.write(index, sum);
        };
    };
    return kernel;
}

TrainGdnGatesFwdKernel make_gdn_gates_train_fwd_kernel() noexcept {
    TrainGdnGatesFwdKernel kernel = [](BufferFloat a, BufferFloat b, BufferFloat a_log,
                                       BufferFloat dt_bias, BufferFloat beta, BufferFloat g,
                                       Var<uint> tokens, Var<uint> heads,
                                       Var<float> threshold) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_gates_fwd");
        const auto id = detail::linear_id();
        $if (id < tokens * heads & heads > 0u) {
            const auto h = id % heads;
            beta.write(id, detail::sigmoid(b.read(id)));
            g.write(id, -exp(a_log.read(h)) * softplus(a.read(id) + dt_bias.read(h), threshold));
        };
    };
    return kernel;
}

TrainGdnGatesDaDbKernel make_gdn_gates_bwd_da_db_kernel() noexcept {
    TrainGdnGatesDaDbKernel kernel = [](BufferFloat a, BufferFloat b, BufferFloat a_log,
                                        BufferFloat dt_bias, BufferFloat d_beta, BufferFloat d_g,
                                        BufferFloat da, BufferFloat db, Var<uint> tokens,
                                        Var<uint> heads, Var<float> threshold) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_gates_bwd_da_db");
        const auto id = detail::linear_id();
        $if (id < tokens * heads & heads > 0u) {
            const auto h = id % heads;
            const auto bt = detail::sigmoid(b.read(id));
            db.write(id, d_beta.read(id) * bt * (1.0f - bt));
            const auto av = a.read(id) + dt_bias.read(h);
            const auto sig_av = ite(av > threshold, 1.0f, detail::sigmoid(av));
            da.write(id, d_g.read(id) * (-exp(a_log.read(h))) * sig_av);
        };
    };
    return kernel;
}

TrainGdnGatesDparamPartialKernel make_gdn_gates_bwd_dparam_partial_kernel() noexcept {
    TrainGdnGatesDparamPartialKernel kernel = [](BufferFloat da, BufferFloat d_g, BufferFloat g,
                                                 BufferFloat partial, Var<uint> tokens,
                                                 Var<uint> heads, Var<uint> num_row_blocks,
                                                 Var<uint> rows_per_block) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_gates_bwd_dparam_partial");
        const auto block = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (block < num_row_blocks & rows_per_block > 0u) {
            const auto row0 = block * rows_per_block;
            const auto row1 = min(tokens, row0 + rows_per_block);
            $for (index, tid, 2u * heads, kThreads) {
                const auto h = index % heads;
                Var<float> sum = def(0.0f);
                $for (t, row0, row1) {
                    const auto i = t * heads + h;
                    sum += ite(index < heads, da.read(i), d_g.read(i) * g.read(i));
                };
                partial.write(block * (2u * heads) + index, sum);
            };
        };
    };
    return kernel;
}

TrainGdnGatesDparamReduceKernel make_gdn_gates_bwd_dparam_reduce_kernel() noexcept {
    TrainGdnGatesDparamReduceKernel kernel = [](BufferFloat partial, BufferFloat d_a_log,
                                                BufferFloat d_dt_bias, Var<uint> heads,
                                                Var<uint> num_row_blocks,
                                                Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_gates_bwd_dparam_reduce");
        const auto id = detail::linear_id();
        $if (id < 2u * heads) {
            const auto h = id % heads;
            Var<float> sum = def(0.0f);
            $for (block, num_row_blocks) { sum += partial.read(block * (2u * heads) + id); };
            $if (id < heads) {
                $if (accumulate != 0u) { sum += d_dt_bias.read(h); };
                d_dt_bias.write(h, sum);
            } $else {
                $if (accumulate != 0u) { sum += d_a_log.read(h); };
                d_a_log.write(h, sum);
            };
        };
    };
    return kernel;
}

TrainGdnGatesBwdFusedKernel make_gdn_gates_bwd_fused_kernel() noexcept {
    TrainGdnGatesBwdFusedKernel kernel = [](BufferFloat a, BufferFloat b, BufferFloat a_log,
                                            BufferFloat dt_bias, BufferFloat d_beta, BufferFloat d_g,
                                            BufferFloat da, BufferFloat db, BufferFloat g,
                                            BufferFloat d_a_log, BufferFloat d_dt_bias,
                                            Var<uint> tokens, Var<uint> heads,
                                            Var<float> threshold, Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_gates_bwd_fused");
        // One lane per head writes da/db and reduces d_dt_bias/d_a_log in
        // ascending token order with zero cross-thread global-memory hazards.
        $for (h, thread_x(), heads, kThreads) {
            const auto neg_exp_a = -exp(a_log.read(h));
            const auto dtb = dt_bias.read(h);
            Var<float> sum_dt = def(0.0f);
            Var<float> sum_a = def(0.0f);
            $for (t, tokens) {
                const auto i = t * heads + h;
                const auto bt = detail::sigmoid(b.read(i));
                db.write(i, d_beta.read(i) * bt * (1.0f - bt));
                const auto av = a.read(i) + dtb;
                const auto sig_av = ite(av > threshold, 1.0f, detail::sigmoid(av));
                const auto da_v = d_g.read(i) * neg_exp_a * sig_av;
                da.write(i, da_v);
                sum_dt += da_v;
                sum_a += d_g.read(i) * g.read(i);
            };
            $if (accumulate != 0u) {
                sum_dt += d_dt_bias.read(h);
                sum_a += d_a_log.read(h);
            };
            d_dt_bias.write(h, sum_dt);
            d_a_log.write(h, sum_a);
        };
    };
    return kernel;
}

TrainGdnQkNormFwdKernel make_gdn_qk_norm_train_fwd_kernel() noexcept {
    TrainGdnQkNormFwdKernel kernel = [](BufferFloat conv_out, BufferFloat q, BufferFloat k,
                                        BufferFloat v_out, Var<uint> tokens, Var<uint> qk_heads,
                                        Var<uint> head_dim, Var<uint> v_channels,
                                        Var<float> eps, Var<float> q_scale,
                                        Var<uint> copy_v) noexcept {
        set_block_size(kRecurrentThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_gdn_qk_norm_fwd");
        Shared<float> q_partial{kRecurrentThreads / 32u};
        Shared<float> k_partial{kRecurrentThreads / 32u};
        const auto row = detail::linear_id() / kRecurrentThreads;
        const auto tid = thread_x();
        $if (row < tokens * qk_heads & head_dim > 0u) {
            const auto t = row / qk_heads;
            const auto h = row % qk_heads;
            const auto stride = 2u * qk_heads * head_dim + v_channels;
            const auto qs = t * stride + h * head_dim;
            const auto ks = qs + qk_heads * head_dim;
            const auto dst = row * head_dim;
            Var<float> qss = def(0.0f);
            Var<float> kss = def(0.0f);
            $for (d, tid, head_dim, kRecurrentThreads) {
                const auto qv = conv_out.read(qs + d);
                const auto kv = conv_out.read(ks + d);
                qss += qv * qv;
                kss += kv * kv;
            };
            const auto qi = rsqrt(detail::block_sum<kRecurrentThreads>(qss, q_partial) + eps);
            const auto ki = rsqrt(detail::block_sum<kRecurrentThreads>(kss, k_partial) + eps);
            $for (d, tid, head_dim, kRecurrentThreads) {
                q.write(dst + d, conv_out.read(qs + d) * qi * q_scale);
                k.write(dst + d, conv_out.read(ks + d) * ki);
            };
            $if (copy_v != 0u & h == 0u) {
                const auto vs = t * stride + 2u * qk_heads * head_dim;
                $for (d, tid, v_channels, kRecurrentThreads) {
                    v_out.write(t * v_channels + d, conv_out.read(vs + d));
                };
            };
        };
    };
    return kernel;
}

TrainGdnQkNormBwdKernel make_gdn_qk_norm_bwd_kernel() noexcept {
    TrainGdnQkNormBwdKernel kernel = [](BufferFloat conv_out, BufferFloat dq, BufferFloat dk,
                                        BufferFloat d_v, BufferFloat d_conv_out,
                                        Var<uint> tokens, Var<uint> qk_heads,
                                        Var<uint> head_dim, Var<uint> v_channels,
                                        Var<float> eps, Var<float> q_scale,
                                        Var<uint> has_d_v) noexcept {
        set_block_size(kRecurrentThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_gdn_qk_norm_bwd");
        Shared<float> qss_partial{kRecurrentThreads / 32u};
        Shared<float> kss_partial{kRecurrentThreads / 32u};
        Shared<float> qdot_partial{kRecurrentThreads / 32u};
        Shared<float> kdot_partial{kRecurrentThreads / 32u};
        const auto row = detail::linear_id() / kRecurrentThreads;
        const auto tid = thread_x();
        $if (row < tokens * qk_heads & head_dim > 0u) {
            const auto t = row / qk_heads;
            const auto h = row % qk_heads;
            const auto stride = 2u * qk_heads * head_dim + v_channels;
            const auto qs = t * stride + h * head_dim;
            const auto ks = qs + qk_heads * head_dim;
            const auto src = row * head_dim;
            Var<float> qss = def(0.0f);
            Var<float> kss = def(0.0f);
            Var<float> qdot = def(0.0f);
            Var<float> kdot = def(0.0f);
            $for (d, tid, head_dim, kRecurrentThreads) {
                const auto qv = conv_out.read(qs + d);
                const auto kv = conv_out.read(ks + d);
                qss += qv * qv;
                kss += kv * kv;
                qdot += dq.read(src + d) * qv;
                kdot += dk.read(src + d) * kv;
            };
            qss = detail::block_sum<kRecurrentThreads>(qss, qss_partial);
            kss = detail::block_sum<kRecurrentThreads>(kss, kss_partial);
            qdot = detail::block_sum<kRecurrentThreads>(qdot, qdot_partial);
            kdot = detail::block_sum<kRecurrentThreads>(kdot, kdot_partial);
            const auto qi = rsqrt(qss + eps);
            const auto ki = rsqrt(kss + eps);
            $for (d, tid, head_dim, kRecurrentThreads) {
                const auto qv = conv_out.read(qs + d);
                const auto kv = conv_out.read(ks + d);
                d_conv_out.write(qs + d, q_scale * qi * (dq.read(src + d) - qv * qdot * qi * qi));
                d_conv_out.write(ks + d, ki * (dk.read(src + d) - kv * kdot * ki * ki));
            };
            const auto vs = t * stride + 2u * qk_heads * head_dim;
            $if (h == 0u) {
                $for (d, tid, v_channels, kRecurrentThreads) {
                    Var<float> grad = def(0.0f);
                    $if (has_d_v != 0u) { grad = d_v.read(t * v_channels + d); };
                    d_conv_out.write(vs + d, grad);
                };
            };
        };
    };
    return kernel;
}

TrainGdnRecurrentFwdKernel make_gdn_recurrent_train_fwd_kernel() noexcept {
    TrainGdnRecurrentFwdKernel kernel = [](BufferFloat q, BufferFloat k, BufferFloat v,
                                           BufferFloat beta, BufferFloat g,
                                           BufferFloat initial_state, BufferInt doc_ids,
                                           BufferFloat chunk_states, BufferFloat out,
                                           BufferFloat final_state, Var<uint> tokens,
                                           Var<uint> v_heads, Var<uint> qk_heads,
                                           Var<uint> head_dim, Var<uint> num_chunks,
                                           Var<uint> chunk_size, Var<uint> use_doc_ids) noexcept {
        set_block_size(kRecurrentThreads, 1u, 1u);
        set_name("qwen_train_gdn_recurrent_fwd");
        Shared<float> q_t{kMaxRecurrentHeadDim};
        Shared<float> k_t{kMaxRecurrentHeadDim};
        Shared<float> err_t{kMaxRecurrentHeadDim};
        const auto vh = detail::linear_id() / kRecurrentThreads;
        const auto vi = thread_x();
        $if (vh < v_heads & head_dim > 0u & head_dim <= kMaxRecurrentHeadDim & chunk_size > 0u) {
            const auto state_size = head_dim * head_dim;
            const auto state_base = vh * state_size;
            Local<float> state{kMaxRecurrentHeadDim};
            $if (vi < head_dim) {
                $for (ki, head_dim) { state[ki] = initial_state.read(state_base + ki * head_dim + vi); };
            };
            $for (chunk, num_chunks) {
                const auto checkpoint_base = (chunk * v_heads + vh) * state_size;
                $for (ki, head_dim) {
                    $if (vi < head_dim) { chunk_states.write(checkpoint_base + ki * head_dim + vi, state[ki]); };
                };
                const auto t0 = chunk * chunk_size;
                const auto t1 = min(tokens, t0 + chunk_size);
                $for (t, t0, t1) {
                    const auto qkh = vh % qk_heads;
                    const auto qk_row = (t * qk_heads + qkh) * head_dim;
                    const auto v_row = (t * v_heads + vh) * head_dim;
                    $if (vi < head_dim) {
                        q_t[vi] = q.read(qk_row + vi);
                        k_t[vi] = k.read(qk_row + vi);
                    };
                    sync_block();
                    Var<uint> reset = def(0u);
                    $if (use_doc_ids != 0u & t > 0u) { reset = ite(doc_ids.read(t) != doc_ids.read(t - 1u), 1u, 0u); };
                    const auto th = t * v_heads + vh;
                    const auto alpha = exp(g.read(th));
                    const auto bt = beta.read(th);
                    Var<float> sk = def(0.0f);
                    $if (vi < head_dim) {
                        $for (ki, head_dim) {
                            state[ki] = ite(reset != 0u, 0.0f, alpha * state[ki]);
                            sk += state[ki] * k_t.read(ki);
                        };
                        err_t[vi] = v.read(v_row + vi) - sk;
                    };
                    sync_block();
                    $if (vi < head_dim) {
                        Var<float> o = def(0.0f);
                        $for (ki, head_dim) {
                            state[ki] += bt * k_t.read(ki) * err_t.read(vi);
                            o += q_t.read(ki) * state[ki];
                        };
                        out.write(v_row + vi, o);
                    };
                    sync_block();
                };
            };
            $for (ki, head_dim) {
                $if (vi < head_dim) { final_state.write(state_base + ki * head_dim + vi, state[ki]); };
            };
        };
    };
    return kernel;
}

TrainGdnRecurrentBwdKernel make_gdn_recurrent_bwd_kernel() noexcept {
    TrainGdnRecurrentBwdKernel kernel = [](BufferFloat q, BufferFloat k, BufferFloat v,
                                           BufferFloat beta, BufferFloat g, BufferInt doc_ids,
                                           BufferFloat dout, BufferFloat chunk_states,
                                           BufferFloat scratch_s_dec, BufferFloat scratch_ds,
                                           BufferFloat dq_vh, BufferFloat dk_vh, BufferFloat dv,
                                           BufferFloat dbeta, BufferFloat dg,
                                           BufferFloat d_initial_state, Var<uint> tokens,
                                           Var<uint> v_heads, Var<uint> qk_heads,
                                           Var<uint> head_dim, Var<uint> num_chunks,
                                           Var<uint> chunk_size, Var<uint> use_doc_ids) noexcept {
        set_block_size(kRecurrentThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_gdn_recurrent_bwd");
        Shared<float> q_t{kMaxRecurrentHeadDim};
        Shared<float> k_t{kMaxRecurrentHeadDim};
        Shared<float> do_t{kMaxRecurrentHeadDim};
        Shared<float> err_t{kMaxRecurrentHeadDim};
        Shared<float> d_err_t{kMaxRecurrentHeadDim};
        Shared<float> beta_partial{kRecurrentThreads / 32u};
        Shared<float> g_partial{kRecurrentThreads / 32u};
        const auto vh = detail::linear_id() / kRecurrentThreads;
        const auto tid = thread_x();
        $if (vh < v_heads & head_dim > 0u & head_dim <= kMaxRecurrentHeadDim & chunk_size > 0u) {
            const auto state_size = head_dim * head_dim;
            const auto state_base = vh * state_size;
            Local<float> replay{kMaxRecurrentHeadDim};
            // The future adjoint is zero before the last token. Initializing the
            // scratch here makes the backward factory self-contained for T=0 too.
            $if (tid < head_dim) {
                $for (ki, head_dim) { scratch_ds.write(state_base + ki * head_dim + tid, 0.0f); };
            };
            sync_block();
            $for (reverse_chunk, num_chunks) {
                const auto chunk = num_chunks - 1u - reverse_chunk;
                const auto t0 = chunk * chunk_size;
                const auto t1 = min(tokens, t0 + chunk_size);
                const auto checkpoint_base = (chunk * v_heads + vh) * state_size;
                $if (tid < head_dim) {
                    $for (ki, head_dim) { replay[ki] = chunk_states.read(checkpoint_base + ki * head_dim + tid); };
                };

                // Replay this chunk and retain every pre-update decayed state.
                $for (t, t0, t1) {
                    const auto qkh = vh % qk_heads;
                    const auto qk_row = (t * qk_heads + qkh) * head_dim;
                    const auto v_row = (t * v_heads + vh) * head_dim;
                    $if (tid < head_dim) { k_t[tid] = k.read(qk_row + tid); };
                    sync_block();
                    Var<uint> reset = def(0u);
                    $if (use_doc_ids != 0u & t > 0u) { reset = ite(doc_ids.read(t) != doc_ids.read(t - 1u), 1u, 0u); };
                    const auto th = t * v_heads + vh;
                    const auto alpha = exp(g.read(th));
                    const auto bt = beta.read(th);
                    const auto slot_base = (vh * chunk_size + (t - t0)) * state_size;
                    Var<float> sk = def(0.0f);
                    $if (tid < head_dim) {
                        $for (ki, head_dim) {
                            replay[ki] = ite(reset != 0u, 0.0f, alpha * replay[ki]);
                            scratch_s_dec.write(slot_base + ki * head_dim + tid, replay[ki]);
                            sk += replay[ki] * k_t.read(ki);
                        };
                        err_t[tid] = v.read(v_row + tid) - sk;
                    };
                    sync_block();
                    $if (tid < head_dim) {
                        $for (ki, head_dim) { replay[ki] += bt * k_t.read(ki) * err_t.read(tid); };
                    };
                    sync_block();
                };

                // Exact reverse adjoint. First each lane owns a state column;
                // after the barrier it owns a row, eliminating q/k reductions.
                $for (rr, 0u, t1 - t0) {
                    const auto t = t1 - 1u - rr;
                    const auto qkh = vh % qk_heads;
                    const auto qk_row = (t * qk_heads + qkh) * head_dim;
                    const auto v_row = (t * v_heads + vh) * head_dim;
                    const auto th = t * v_heads + vh;
                    const auto bt = beta.read(th);
                    const auto alpha = exp(g.read(th));
                    const auto slot_base = (vh * chunk_size + (t - t0)) * state_size;
                    $if (tid < head_dim) {
                        q_t[tid] = q.read(qk_row + tid);
                        k_t[tid] = k.read(qk_row + tid);
                        do_t[tid] = dout.read(v_row + tid);
                    };
                    sync_block();
                    Var<float> err = def(0.0f);
                    Var<float> derr = def(0.0f);
                    Var<float> beta_sum = def(0.0f);
                    $if (tid < head_dim) {
                        $for (ki, head_dim) {
                            const auto index = slot_base + ki * head_dim + tid;
                            const auto s_dec = scratch_s_dec.read(index);
                            err += s_dec * k_t.read(ki);
                            const auto ds_index = state_base + ki * head_dim + tid;
                            const auto ds = scratch_ds.read(ds_index) + q_t.read(ki) * do_t.read(tid);
                            scratch_ds.write(ds_index, ds);
                            derr += ds * k_t.read(ki);
                            beta_sum += ds * k_t.read(ki);
                        };
                        err = v.read(v_row + tid) - err;
                        derr *= bt;
                        err_t[tid] = err;
                        d_err_t[tid] = derr;
                        dv.write(v_row + tid, derr);
                    };
                    beta_sum = detail::block_sum<kRecurrentThreads>(beta_sum * err, beta_partial);
                    $if (tid == 0u) { dbeta.write(th, beta_sum); };
                    sync_block();

                    Var<float> dq_sum = def(0.0f);
                    Var<float> dk_sum = def(0.0f);
                    Var<float> g_sum = def(0.0f);
                    Var<uint> reset = def(0u);
                    $if (use_doc_ids != 0u & t > 0u) { reset = ite(doc_ids.read(t) != doc_ids.read(t - 1u), 1u, 0u); };
                    $if (tid < head_dim) {
                        $for (vi, head_dim) {
                            const auto dec_index = slot_base + tid * head_dim + vi;
                            const auto ds_index = state_base + tid * head_dim + vi;
                            const auto s_dec = scratch_s_dec.read(dec_index);
                            const auto ds = scratch_ds.read(ds_index);
                            const auto s_t = s_dec + bt * k_t.read(tid) * err_t.read(vi);
                            dq_sum += s_t * do_t.read(vi);
                            dk_sum += bt * ds * err_t.read(vi) - s_dec * d_err_t.read(vi);
                            const auto ds_dec = ds - k_t.read(tid) * d_err_t.read(vi);
                            g_sum += ds_dec * s_dec;
                            scratch_ds.write(ds_index, ite(reset != 0u, 0.0f, alpha * ds_dec));
                        };
                        dq_vh.write(v_row + tid, dq_sum);
                        dk_vh.write(v_row + tid, dk_sum);
                    };
                    g_sum = detail::block_sum<kRecurrentThreads>(g_sum, g_partial);
                    $if (tid == 0u) { dg.write(th, g_sum); };
                    sync_block();
                };
            };
            $for (vi, head_dim) {
                $if (tid < head_dim) {
                    d_initial_state.write(state_base + tid * head_dim + vi,
                                          scratch_ds.read(state_base + tid * head_dim + vi));
                };
            };
        };
    };
    return kernel;
}

TrainGdnRecurrentReduceQkKernel make_gdn_recurrent_reduce_qk_kernel() noexcept {
    TrainGdnRecurrentReduceQkKernel kernel = [](BufferFloat dq_vh, BufferFloat dk_vh,
                                                BufferFloat dq, BufferFloat dk,
                                                Var<uint> tokens, Var<uint> v_heads,
                                                Var<uint> qk_heads, Var<uint> head_dim) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_gdn_recurrent_reduce_qk");
        const auto id = detail::linear_id();
        $if (id < tokens * qk_heads * head_dim & qk_heads > 0u) {
            const auto d = id % head_dim;
            const auto qkh = (id / head_dim) % qk_heads;
            const auto t = id / (qk_heads * head_dim);
            Var<float> q_sum = def(0.0f);
            Var<float> k_sum = def(0.0f);
            $for (vh, qkh, v_heads, qk_heads) {
                const auto index = (t * v_heads + vh) * head_dim + d;
                q_sum += dq_vh.read(index);
                k_sum += dk_vh.read(index);
            };
            dq.write(id, q_sum);
            dk.write(id, k_sum);
        };
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
