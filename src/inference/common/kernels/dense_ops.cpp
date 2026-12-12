// Shared dense FP32 transformer DSL kernels implementation.
#include "inference/common/kernels/dense_ops.h"

#include <luisa/dsl/sugar.h>

namespace luisa::inference::dsl {

GemmKnKernel make_gemm_kn_kernel() noexcept {
    using namespace luisa::compute;

    GemmKnKernel kernel = [](BufferFloat A, BufferFloat B, BufferFloat C,
                             Var<uint> M, Var<uint> N, Var<uint> K) noexcept {
        set_block_size(kGemmKnTileSize, kGemmKnTileSize, 1u);
        set_name("inference_gemm_kn");

        Shared<float> s_a{kGemmKnTileSize * kGemmKnTileSize};
        Shared<float> s_b{kGemmKnTileSize * kGemmKnTileSize};

        Var col = dispatch_x();
        Var row = dispatch_y();
        Var tx = thread_x();
        Var ty = thread_y();

        Var acc = def(0.0f);
        Var k_slab = def(0u);

        $while (k_slab < K) {
            Var a_k = k_slab + tx;
            Var a_val = def(0.0f);
            $if (row < M & a_k < K) {
                a_val = A.read(row * K + a_k);
            };
            s_a[ty * kGemmKnTileSize + tx] = a_val;

            Var b_k = k_slab + ty;
            Var b_val = def(0.0f);
            $if (col < N & b_k < K) {
                b_val = B.read(b_k * N + col);
            };
            s_b[ty * kGemmKnTileSize + tx] = b_val;

            sync_block();

            Var k = def(0u);
            $while (k < kGemmKnTileSize) {
                acc += s_a[ty * kGemmKnTileSize + k] * s_b[k * kGemmKnTileSize + tx];
                k += 1u;
            };

            sync_block();
            k_slab += kGemmKnTileSize;
        };

        $if (row < M & col < N) {
            C.write(row * N + col, acc);
        };
    };
    return kernel;
}

GemmKnBiasKernel make_gemm_kn_bias_kernel() noexcept {
    using namespace luisa::compute;

    GemmKnBiasKernel kernel = [](BufferFloat A, BufferFloat B, BufferFloat bias, BufferFloat C,
                                 Var<uint> M, Var<uint> N, Var<uint> K) noexcept {
        set_block_size(kGemmKnTileSize, kGemmKnTileSize, 1u);
        set_name("inference_gemm_kn_bias");

        Shared<float> s_a{kGemmKnTileSize * kGemmKnTileSize};
        Shared<float> s_b{kGemmKnTileSize * kGemmKnTileSize};

        Var col = dispatch_x();
        Var row = dispatch_y();
        Var tx = thread_x();
        Var ty = thread_y();

        Var acc = def(0.0f);
        Var k_slab = def(0u);

        $while (k_slab < K) {
            Var a_k = k_slab + tx;
            Var a_val = def(0.0f);
            $if (row < M & a_k < K) {
                a_val = A.read(row * K + a_k);
            };
            s_a[ty * kGemmKnTileSize + tx] = a_val;

            Var b_k = k_slab + ty;
            Var b_val = def(0.0f);
            $if (col < N & b_k < K) {
                b_val = B.read(b_k * N + col);
            };
            s_b[ty * kGemmKnTileSize + tx] = b_val;

            sync_block();

            Var k = def(0u);
            $while (k < kGemmKnTileSize) {
                acc += s_a[ty * kGemmKnTileSize + k] * s_b[k * kGemmKnTileSize + tx];
                k += 1u;
            };

            sync_block();
            k_slab += kGemmKnTileSize;
        };

        $if (row < M & col < N) {
            C.write(row * N + col, acc + bias.read(col));
        };
    };
    return kernel;
}

DenseRMSNormKernel make_dense_rmsnorm_kernel() noexcept {
    using namespace luisa::compute;

    DenseRMSNormKernel kernel = [](BufferFloat x, BufferFloat y, BufferFloat gamma,
                                   Var<uint> H, Var<float> eps) noexcept {
        set_block_size(kDenseNormBlock, 1u, 1u);
        set_name("inference_dense_rmsnorm");

        Shared<float> red{kDenseNormBlock};

        Var tx = thread_x();
        Var bs = block_size().x;
        Var row = dispatch_id().y * (dispatch_size().x / bs) + dispatch_id().x / bs;
        Var base = row * H;
        Var Hf = H.cast<float>();

        auto block_sum = [&](Var<float> partial) noexcept {
            red[tx] = partial;
            sync_block();
            for (auto stride = kDenseNormBlock / 2u; stride > 0u; stride >>= 1u) {
                $if (tx < stride) {
                    red[tx] += red[tx + stride];
                };
                sync_block();
            };
            Var total = red[0u];
            sync_block();
            return total;
        };

        Var s = def(0.0f);
        Var h = tx;
        $while (h < H) {
            Var v = x.read(base + h);
            s += v * v;
            h += bs;
        };
        Var mean_sq = block_sum(s) / Hf;
        Var inv_rms = 1.0f / sqrt(mean_sq + eps);

        h = tx;
        $while (h < H) {
            Var v = x.read(base + h);
            Var g = gamma.read(h);
            y.write(base + h, v * inv_rms * g);
            h += bs;
        };
    };
    return kernel;
}

DenseRMSNormNoWeightKernel make_dense_rmsnorm_no_weight_kernel() noexcept {
    using namespace luisa::compute;

    DenseRMSNormNoWeightKernel kernel = [](BufferFloat x, BufferFloat y,
                                           Var<uint> H, Var<float> eps) noexcept {
        set_block_size(kDenseNormBlock, 1u, 1u);
        set_name("inference_dense_rmsnorm_no_weight");

        Shared<float> red{kDenseNormBlock};

        Var tx = thread_x();
        Var bs = block_size().x;
        Var row = dispatch_id().y * (dispatch_size().x / bs) + dispatch_id().x / bs;
        Var base = row * H;
        Var Hf = H.cast<float>();

        auto block_sum = [&](Var<float> partial) noexcept {
            red[tx] = partial;
            sync_block();
            for (auto stride = kDenseNormBlock / 2u; stride > 0u; stride >>= 1u) {
                $if (tx < stride) {
                    red[tx] += red[tx + stride];
                };
                sync_block();
            };
            Var total = red[0u];
            sync_block();
            return total;
        };

        Var s = def(0.0f);
        Var h = tx;
        $while (h < H) {
            Var v = x.read(base + h);
            s += v * v;
            h += bs;
        };
        Var mean_sq = block_sum(s) / Hf;
        Var inv_rms = 1.0f / sqrt(mean_sq + eps);

        h = tx;
        $while (h < H) {
            Var v = x.read(base + h);
            y.write(base + h, v * inv_rms);
            h += bs;
        };
    };
    return kernel;
}

DenseL2NormalizeKernel make_dense_l2_normalize_kernel() noexcept {
    using namespace luisa::compute;

    DenseL2NormalizeKernel kernel = [](BufferFloat x, BufferFloat y, Var<uint> D) noexcept {
        set_block_size(kDenseNormBlock, 1u, 1u);
        set_name("inference_dense_l2_normalize");

        Shared<float> red{kDenseNormBlock};

        Var tx = thread_x();
        Var bs = block_size().x;
        Var row = dispatch_id().y * (dispatch_size().x / bs) + dispatch_id().x / bs;
        Var base = row * D;

        auto block_sum = [&](Var<float> partial) noexcept {
            red[tx] = partial;
            sync_block();
            for (auto stride = kDenseNormBlock / 2u; stride > 0u; stride >>= 1u) {
                $if (tx < stride) {
                    red[tx] += red[tx + stride];
                };
                sync_block();
            };
            Var total = red[0u];
            sync_block();
            return total;
        };

        Var s = def(0.0f);
        Var d = tx;
        $while (d < D) {
            Var v = x.read(base + d);
            s += v * v;
            d += bs;
        };
        Var sum_sq = block_sum(s);
        Var inv_norm = 1.0f / max(sqrt(sum_sq), 1e-12f);

        d = tx;
        $while (d < D) {
            Var v = x.read(base + d);
            y.write(base + d, v * inv_norm);
            d += bs;
        };
    };
    return kernel;
}

DenseRoPE1DKernel make_dense_rope_1d_kernel() noexcept {
    using namespace luisa::compute;

    DenseRoPE1DKernel kernel = [](BufferFloat input, BufferFloat output,
                                  Var<uint> S, Var<uint> num_heads,
                                  Var<uint> head_dim, Var<float> rope_theta) noexcept {
        set_block_size(kDenseRopeBlock, 1u, 1u);
        set_name("inference_dense_rope_1d");

        Var half_dim = head_dim / 2u;
        Var idx = dispatch_x();
        Var total_pairs = dispatch_size().x;

        $if (idx < total_pairs) {
            Var c = idx % half_dim;
            Var rem = idx / half_dim;
            Var h = rem % num_heads;
            Var token_idx = rem / num_heads;
            Var pos = token_idx % S;

            Var base_offset = (token_idx * num_heads + h) * head_dim;
            Var idx1 = base_offset + c;
            Var idx2 = base_offset + c + half_dim;

            Var freq_exp = (-2.0f * c.cast<float>()) / head_dim.cast<float>();
            Var theta = pos.cast<float>() * pow(rope_theta, freq_exp);

            Var cos_theta = cos(theta);
            Var sin_theta = sin(theta);

            Var v1 = input.read(idx1);
            Var v2 = input.read(idx2);

            output.write(idx1, v1 * cos_theta - v2 * sin_theta);
            output.write(idx2, v2 * cos_theta + v1 * sin_theta);
        };
    };
    return kernel;
}

DenseAxialRoPE2DKernel make_dense_axial_rope_2d_kernel() noexcept {
    using namespace luisa::compute;

    DenseAxialRoPE2DKernel kernel = [](BufferFloat qk_in, BufferFloat qk_out, BufferInt pos_ids,
                                       Var<uint> num_heads, Var<uint> head_dim, Var<float> rope_theta) noexcept {
        set_block_size(16u, 16u, 1u);
        set_name("inference_dense_axial_rope_2d");

        Var c = dispatch_x();
        Var y = dispatch_y();
        Var total_y = dispatch_size().y;

        $if (c < 16u & y < total_y) {
            Var h = y % num_heads;
            Var p = y / num_heads;

            Var px = pos_ids.read(p * 2u + 0u);
            Var py = pos_ids.read(p * 2u + 1u);

            Var exp_val = (2.0f * c.cast<float>()) / 32.0f;
            Var inv_freq = 1.0f / pow(rope_theta, exp_val);

            Var head_base = p * (num_heads * head_dim) + h * head_dim;

            $if (px >= 0 & py >= 0) {
                Var theta_x = px.cast<float>() * inv_freq;
                Var cos_x = cos(theta_x);
                Var sin_x = sin(theta_x);

                Var theta_y = py.cast<float>() * inv_freq;
                Var cos_y = cos(theta_y);
                Var sin_y = sin(theta_y);

                Var v0 = qk_in.read(head_base + c);
                Var v1 = qk_in.read(head_base + c + 16u);
                qk_out.write(head_base + c, v0 * cos_x - v1 * sin_x);
                qk_out.write(head_base + c + 16u, v1 * cos_x + v0 * sin_x);

                Var w0 = qk_in.read(head_base + 32u + c);
                Var w1 = qk_in.read(head_base + 48u + c);
                qk_out.write(head_base + 32u + c, w0 * cos_y - w1 * sin_y);
                qk_out.write(head_base + 48u + c, w1 * cos_y + w0 * sin_y);
            }
            $else {
                qk_out.write(head_base + c, 0.0f);
                qk_out.write(head_base + c + 16u, 0.0f);
                qk_out.write(head_base + 32u + c, 0.0f);
                qk_out.write(head_base + 48u + c, 0.0f);
            };
        };
    };
    return kernel;
}

DenseGQAScoresKernel make_dense_gqa_scores_kernel() noexcept {
    using namespace luisa::compute;

    DenseGQAScoresKernel kernel = [](BufferFloat q, BufferFloat k, BufferFloat mask, BufferFloat logits,
                                     Var<uint> S, Var<uint> num_q_heads, Var<uint> num_kv_heads,
                                     Var<uint> head_dim, Var<float> scale,
                                     Var<uint> is_sliding, Var<uint> sliding_window, Var<float> neg_large,
                                     Var<uint> row_offset) noexcept {
        set_block_size(16u, 16u, 1u);
        set_name("inference_dense_gqa_scores");

        Var ki = dispatch_x();
        Var y_local = dispatch_y();
        Var total_y = dispatch_size().y;

        $if (ki < S & y_local < total_y) {
            Var y = y_local + row_offset;
            Var qi = y % S;
            Var head_batch = y / S;
            Var h_q = head_batch % num_q_heads;
            Var b = head_batch / num_q_heads;

            Var group_size = num_q_heads / num_kv_heads;
            Var h_kv = h_q / group_size;

            Var q_base = (b * S + qi) * (num_q_heads * head_dim) + h_q * head_dim;
            Var k_base = (b * S + ki) * (num_kv_heads * head_dim) + h_kv * head_dim;

            Var dot = def(0.0f);
            Var d = def(0u);
            $while (d < head_dim) {
                dot += q.read(q_base + d) * k.read(k_base + d);
                d += 1u;
            };

            Var score = dot * scale;

            Var is_masked = def(mask.read(b * S + ki) == 0.0f);
            $if (is_sliding != 0u) {
                Var diff = def(0u);
                $if (qi > ki) {
                    diff = qi - ki;
                }
                $else {
                    diff = ki - qi;
                };
                $if (diff > sliding_window) {
                    is_masked = true;
                };
            };
            $if (is_masked) {
                score = neg_large;
            };

            logits.write(y_local * S + ki, score);
        };
    };
    return kernel;
}

DenseSoftmaxRowKernel make_dense_softmax_row_kernel() noexcept {
    using namespace luisa::compute;

    DenseSoftmaxRowKernel kernel = [](BufferFloat logits, Var<uint> S) noexcept {
        set_block_size(kDenseAttentionBlock, 1u, 1u);
        set_name("inference_dense_softmax_row");

        Shared<float> red{kDenseAttentionBlock};

        Var tx = thread_x();
        Var bs = block_size().x;
        Var row = dispatch_id().y * (dispatch_size().x / bs) + dispatch_id().x / bs;
        Var base = row * S;

        auto block_max = [&](Var<float> partial) noexcept {
            red[tx] = partial;
            sync_block();
            for (auto stride = kDenseAttentionBlock / 2u; stride > 0u; stride >>= 1u) {
                $if (tx < stride) {
                    red[tx] = max(red[tx], red[tx + stride]);
                };
                sync_block();
            };
            Var total = red[0u];
            sync_block();
            return total;
        };

        auto block_sum = [&](Var<float> partial) noexcept {
            red[tx] = partial;
            sync_block();
            for (auto stride = kDenseAttentionBlock / 2u; stride > 0u; stride >>= 1u) {
                $if (tx < stride) {
                    red[tx] += red[tx + stride];
                };
                sync_block();
            };
            Var total = red[0u];
            sync_block();
            return total;
        };

        Var m = def(-1e30f);
        Var i = tx;
        $while (i < S) {
            m = max(m, logits.read(base + i));
            i += bs;
        };
        Var row_max = block_max(m);

        Var s = def(0.0f);
        i = tx;
        $while (i < S) {
            Var val = exp(logits.read(base + i) - row_max);
            logits.write(base + i, val);
            s += val;
            i += bs;
        };
        Var row_sum = block_sum(s);
        Var inv_sum = 1.0f / max(row_sum, 1e-12f);

        i = tx;
        $while (i < S) {
            logits.write(base + i, logits.read(base + i) * inv_sum);
            i += bs;
        };
    };
    return kernel;
}

DenseGQAPvKernel make_dense_gqa_pv_kernel() noexcept {
    using namespace luisa::compute;

    DenseGQAPvKernel kernel = [](BufferFloat v, BufferFloat logits, BufferFloat out,
                                 Var<uint> S, Var<uint> num_q_heads, Var<uint> num_kv_heads,
                                 Var<uint> head_dim, Var<uint> row_offset) noexcept {
        set_block_size(16u, 16u, 1u);
        set_name("inference_dense_gqa_pv");

        Var d = dispatch_x();
        Var y_local = dispatch_y();
        Var total_y = dispatch_size().y;

        $if (d < head_dim & y_local < total_y) {
            Var y = y_local + row_offset;
            Var qi = y % S;
            Var head_batch = y / S;
            Var h_q = head_batch % num_q_heads;
            Var b = head_batch / num_q_heads;

            Var group_size = num_q_heads / num_kv_heads;
            Var h_kv = h_q / group_size;

            Var sum = def(0.0f);
            Var ki = def(0u);
            $while (ki < S) {
                Var w = logits.read(y_local * S + ki);
                Var v_base = (b * S + ki) * (num_kv_heads * head_dim) + h_kv * head_dim;
                sum += w * v.read(v_base + d);
                ki += 1u;
            };

            Var out_base = (b * S + qi) * (num_q_heads * head_dim) + h_q * head_dim;
            out.write(out_base + d, sum);
        };
    };
    return kernel;
}

}// namespace luisa::inference::dsl
