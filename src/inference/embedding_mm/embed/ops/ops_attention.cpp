// embedding_mm engine -- Attention operator implementations.
// Bidirectional/sliding GQA scores, row softmax and P*V delegate to
// lc-inference-common; Conformer audio attention ops stay model-specific here.
#include "embedding_mm/embed/ops/ops_attention.h"
#include "inference/common/kernels/dense_ops.h"

#include <luisa/dsl/sugar.h>

namespace luisa::embed_mm {

GQAScoresKernel make_gqa_scores_kernel() noexcept {
    return luisa::inference::dsl::make_dense_gqa_scores_kernel();
}

SoftmaxRowKernel make_softmax_row_kernel() noexcept {
    return luisa::inference::dsl::make_dense_softmax_row_kernel();
}

GQAPvKernel make_gqa_pv_kernel() noexcept {
    return luisa::inference::dsl::make_dense_gqa_pv_kernel();
}

AudioScaleQKKernel make_audio_scale_qk_kernel() noexcept {
    using namespace luisa::compute;

    AudioScaleQKKernel kernel = [](BufferFloat q,
                                   BufferFloat k,
                                   BufferFloat per_dim_scale,
                                   Var<uint> T,
                                   Var<uint> num_heads,
                                   Var<uint> head_dim,
                                   Var<float> q_scale,
                                   Var<float> k_scale) noexcept {
        set_block_size(128u, 1u, 1u);
        set_name("audio_scale_qk");

        Var ch = dispatch_x();
        Var t = dispatch_y();

        Var H = num_heads * head_dim;
        $if (ch < H & t < T) {
            Var d = ch % head_dim;
            Var pds = per_dim_scale.read(d);
            Var sp = def(0.0f);
            $if (pds > 20.0f) {
                sp = pds;
            }
            $else {
                sp = log(1.0f + exp(pds));
            };

            Var q_idx = t * H + ch;
            q.write(q_idx, q.read(q_idx) * (q_scale * sp));
            k.write(q_idx, k.read(q_idx) * k_scale);
        };
    };
    return kernel;
}

AudioChunkedAttentionKernel make_audio_chunked_attention_kernel() noexcept {
    using namespace luisa::compute;

    AudioChunkedAttentionKernel kernel = [](BufferFloat q,
                                            BufferFloat k,
                                            BufferFloat v,
                                            BufferFloat rel_k,
                                            BufferFloat out_attn,
                                            Var<uint> T,
                                            Var<uint> num_heads,
                                            Var<uint> head_dim,
                                            Var<uint> chunk_size,
                                            Var<float> softcap) noexcept {
        set_block_size(8u, 16u, 1u);
        set_name("audio_chunked_attention");

        Var h = dispatch_x();
        Var t_q = dispatch_y();

        $if (h < num_heads & t_q < T) {
            Var H = num_heads * head_dim;
            Var b = t_q / chunk_size;
            Var i = t_q % chunk_size;

            Local<float> logits{24u};
            Local<uint> valids{24u};

            Var max_logit = def(-1e9f);

            $for (j, 24u) {
                Var t_k = b.cast<int>() * chunk_size.cast<int>() - 12 + j.cast<int>();
                Var is_valid = (t_k >= 0) & (t_k < T.cast<int>()) & (j <= 12u + i) & (j > i);
                valids[j] = is_valid.cast<uint>();

                Var logit = def(-1e9f);
                $if (is_valid) {
                    Var ac = def(0.0f);
                    $for (d, head_dim) {
                        Var q_val = q.read(t_q * H + h * head_dim + d);
                        Var k_val = k.read(t_k.cast<uint>() * H + h * head_dim + d);
                        ac += q_val * k_val;
                    };

                    Var p = j - i;
                    Var bd = def(0.0f);
                    $if (p < 13u) {
                        $for (d, head_dim) {
                            Var q_val = q.read(t_q * H + h * head_dim + d);
                            Var rk_val = rel_k.read(p * H + h * head_dim + d);
                            bd += q_val * rk_val;
                        };
                    };

                    logit = tanh((ac + bd) * (1.0f / softcap)) * softcap;
                    $if (logit > max_logit) {
                        max_logit = logit;
                    };
                };
                logits[j] = logit;
            };

            Var sum_exp = def(0.0f);
            $for (j, 24u) {
                $if (valids[j] != 0u) {
                    sum_exp += exp(logits[j] - max_logit);
                };
            };
            Var inv_sum_exp = 1.0f / max(sum_exp, 1e-12f);

            $for (d, head_dim) {
                Var acc = def(0.0f);
                $for (j, 24u) {
                    $if (valids[j] != 0u) {
                        Var t_k = (b.cast<int>() * chunk_size.cast<int>() - 12 + j.cast<int>()).cast<uint>();
                        Var weight = exp(logits[j] - max_logit) * inv_sum_exp;
                        Var v_val = v.read(t_k * H + h * head_dim + d);
                        acc += weight * v_val;
                    };
                };
                out_attn.write(t_q * H + h * head_dim + d, acc);
            };
        };
    };
    return kernel;
}

}// namespace luisa::embed_mm
