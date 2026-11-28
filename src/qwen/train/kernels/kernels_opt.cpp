#include "train/kernels/kernels_opt.h"

#include "train/kernels/common.h"

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kQuantBlock = 256u;

[[nodiscard]] Var<float> adamw_update(const BufferFloat &master, const BufferFloat &m1,
                                      const BufferFloat &m2, const BufferFloat &grad,
                                      Var<uint> index, Var<float> clip,
                                      Var<float> lr, Var<float> beta1, Var<float> beta2,
                                      Var<float> bc1, Var<float> bc2, Var<float> eps,
                                      Var<float> weight_decay) noexcept {
    const auto old_w = master.read(index);
    const auto g = grad.read(index) * clip;
    const auto new_m = beta1 * m1.read(index) + (1.0f - beta1) * g;
    const auto new_v = beta2 * m2.read(index) + (1.0f - beta2) * g * g;
    m1.write(index, new_m);
    m2.write(index, new_v);
    const auto w = old_w - lr * weight_decay * old_w;
    return w - lr * (new_m / bc1) / (sqrt(new_v / bc2) + eps);
}

}// namespace

TrainGradNormSqPartialKernel make_grad_norm_sq_partial_kernel() noexcept {
    TrainGradNormSqPartialKernel kernel = [](BufferFloat grad, BufferFloat partial,
                                             Var<uint> count, Var<uint> partial_offset,
                                             Var<uint> elements_per_block) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_grad_norm_sq_partial");
        Shared<float> sums{kThreads / 32u};
        const auto block = detail::linear_id() / kThreads;
        $if (elements_per_block > 0u) {
            const auto begin = block * elements_per_block;
            const auto end = min(count, begin + elements_per_block);
            Var<float> sum = def(0.0f);
            $for (i, begin + thread_x(), end, kThreads) {
                const auto g = grad.read(i);
                sum += g * g;
            };
            sum = detail::block_sum<kThreads>(sum, sums);
            $if (thread_x() == 0u & begin < count) { partial.write(partial_offset + block, sum); };
        };
    };
    return kernel;
}

TrainGradNormFinalizeKernel make_grad_norm_finalize_kernel() noexcept {
    TrainGradNormFinalizeKernel kernel = [](BufferFloat partial, BufferFloat out_stats,
                                            Var<uint> partial_count,
                                            Var<float> max_norm) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_grad_norm_finalize");
        Shared<float> sums{kThreads / 32u};
        Var<float> sum = def(0.0f);
        $for (i, thread_x(), partial_count, kThreads) { sum += partial.read(i); };
        sum = detail::block_sum<kThreads>(sum, sums);
        $if (thread_x() == 0u) {
            const auto norm = sqrt(sum);
            const auto clip = ite(max_norm > 0.0f & norm > max_norm,
                                  max_norm / (norm + 1e-6f), 1.0f);
            out_stats.write(0u, norm);
            out_stats.write(1u, clip);
        };
    };
    return kernel;
}

TrainZeroF32Kernel make_zero_f32_kernel() noexcept {
    TrainZeroF32Kernel kernel = [](BufferFloat buffer, Var<uint> count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_zero_f32");
        const auto id = detail::linear_id();
        $if (id < count) { buffer.write(id, 0.0f); };
    };
    return kernel;
}

TrainAdamWStepKernel make_adamw_step_kernel(bool write_bf16, bool zero_grad, bool write_compute_f32) noexcept {
    TrainAdamWStepKernel kernel = [write_bf16, zero_grad, write_compute_f32](
                                      BufferFloat master, BufferFloat m1, BufferFloat m2,
                                      BufferFloat grad, BufferFloat stats,
                                      BufferFloat compute_f32, BufferUInt compute_bf16,
                                      Var<uint> count, Var<float> lr, Var<float> beta1,
                                      Var<float> beta2, Var<float> bc1, Var<float> bc2,
                                      Var<float> eps, Var<float> weight_decay) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name(write_bf16 ? "qwen_train_adamw_step_bf16" : "qwen_train_adamw_step_f32");
        const auto pair = detail::linear_id();
        $if (pair * 2u < count) {
            const auto clip = stats.read(1u);
            for (uint32_t j = 0u; j < 2u; ++j) {
                const auto i = pair * 2u + j;
                $if (i < count) {
                    const auto w = adamw_update(master, m1, m2, grad, i, clip, lr,
                                                beta1, beta2, bc1, bc2, eps, weight_decay);
                    master.write(i, w);
                    if (!write_bf16 && write_compute_f32) { compute_f32.write(i, w); }
                    if (zero_grad) { grad.write(i, 0.0f); }
                };
            }
            if (write_bf16) {
                // Re-read both updated FP32 values so exactly one word store
                // covers the pair (including a ragged final element).
                Var<uint> packed = def(0u);
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const auto i = pair * 2u + j;
                    $if (i < count) {
                        // master already contains the updated FP32 value.
                        packed |= detail::f32_to_bf16_rne(master.read(i)) << (16u * j);
                    };
                }
                compute_bf16.write(pair, packed);
            }
        };
    };
    return kernel;
}

TrainAdamW8BitStepKernel make_adamw_8bit_step_kernel(bool write_bf16, bool zero_grad, bool write_compute_f32) noexcept {
    TrainAdamW8BitStepKernel kernel = [write_bf16, zero_grad, write_compute_f32](
                                          BufferFloat master, BufferUInt m1_words,
                                          BufferUInt m2_words, BufferFloat m1_scales,
                                          BufferFloat m2_scales, BufferFloat grad,
                                          BufferFloat stats, BufferFloat compute_f32,
                                          BufferUInt compute_bf16, Var<uint> count,
                                          Var<float> lr, Var<float> beta1, Var<float> beta2,
                                          Var<float> bc1, Var<float> bc2, Var<float> eps,
                                          Var<float> weight_decay) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name(write_bf16 ? "qwen_train_adamw_8bit_step_bf16" : "qwen_train_adamw_8bit_step_f32");
        Shared<float> new_m1{kQuantBlock};
        Shared<float> new_m2{kQuantBlock};
        Shared<uint> m1_codes{kQuantBlock};
        Shared<uint> m2_codes{kQuantBlock};
        Shared<uint> bf16_codes{kQuantBlock};
        Shared<float> max_m1_partial{kThreads / 32u};
        Shared<float> max_m2_partial{kThreads / 32u};
        const auto block = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        const auto i = block * kQuantBlock + tid;
        new_m1[tid] = 0.0f;
        new_m2[tid] = 0.0f;
        m1_codes[tid] = 0u;
        m2_codes[tid] = 0u;
        bf16_codes[tid] = 0u;
        $if (i < count) {
            const auto shift = (i & 3u) * 8u;
            const auto old_m1_code = (m1_words.read(i >> 2u) >> shift) & 0xFFu;
            const auto old_m2_code = (m2_words.read(i >> 2u) >> shift) & 0xFFu;
            Var<int> signed_m1 = def(cast<int>(old_m1_code));
            $if (old_m1_code >= 128u) { signed_m1 -= 256; };
            const auto old_m1_scale = m1_scales.read(block);
            const auto old_m2_scale = m2_scales.read(block);
            const auto old_m1 = ite(old_m1_scale == 0.0f, 0.0f,
                                    cast<float>(signed_m1) * old_m1_scale);
            const auto old_m2 = ite(old_m2_scale == 0.0f, 0.0f,
                                    cast<float>(old_m2_code) * old_m2_scale);
            const auto g = grad.read(i) * stats.read(1u);
            new_m1[tid] = beta1 * old_m1 + (1.0f - beta1) * g;
            new_m2[tid] = beta2 * old_m2 + (1.0f - beta2) * g * g;
        };
        const auto max_m1 = detail::block_max<kThreads>(abs(new_m1.read(tid)), max_m1_partial);
        const auto max_m2 = detail::block_max<kThreads>(new_m2.read(tid), max_m2_partial);
        const auto scale1 = max_m1 / 127.0f;
        const auto scale2 = max_m2 / 255.0f;
        $if (tid == 0u & block * kQuantBlock < count) {
            m1_scales.write(block, scale1);
            m2_scales.write(block, scale2);
        };
        $if (i < count) {
            const auto m = new_m1.read(tid);
            const auto v = new_m2.read(tid);
            Var<int> q1 = def(0);
            Var<int> q2 = def(0);
            $if (scale1 != 0.0f) { q1 = cast<int>(round(clamp(m / scale1, -127.0f, 127.0f))); };
            $if (scale2 != 0.0f) { q2 = cast<int>(round(clamp(v / scale2, 0.0f, 255.0f))); };
            m1_codes[tid] = cast<uint>(q1) & 0xFFu;
            m2_codes[tid] = cast<uint>(q2) & 0xFFu;
            const auto old_w = master.read(i);
            const auto w = old_w - lr * weight_decay * old_w -
                           lr * (m / bc1) / (sqrt(v / bc2) + eps);
            master.write(i, w);
            if (write_bf16) { bf16_codes[tid] = detail::f32_to_bf16_rne(w); }
            else if (write_compute_f32) { compute_f32.write(i, w); }
            if (zero_grad) { grad.write(i, 0.0f); }
        };
        sync_block();
        $if (tid < 64u & block * 64u + tid < (count + 3u) / 4u) {
            Var<uint> word1 = def(0u);
            Var<uint> word2 = def(0u);
            for (uint32_t j = 0u; j < 4u; ++j) {
                word1 |= m1_codes.read(tid * 4u + j) << (j * 8u);
                word2 |= m2_codes.read(tid * 4u + j) << (j * 8u);
            }
            const auto word = block * 64u + tid;
            m1_words.write(word, word1);
            m2_words.write(word, word2);
        };
        if (write_bf16) {
            $if (tid < 128u & block * 256u + tid * 2u < count) {
                const auto word = bf16_codes.read(tid * 2u) |
                                  (bf16_codes.read(tid * 2u + 1u) << 16u);
                compute_bf16.write((block * 256u + tid * 2u) >> 1u, word);
            };
        }
    };
    return kernel;
}

TrainSgdStepKernel make_sgd_step_kernel(bool has_momentum, bool nesterov,
                                        bool write_bf16, bool zero_grad, bool write_compute_f32) noexcept {
    TrainSgdStepKernel kernel = [has_momentum, nesterov, write_bf16, zero_grad, write_compute_f32](
                                    BufferFloat master, BufferFloat momentum_buffer,
                                    BufferFloat grad, BufferFloat stats,
                                    BufferFloat compute_f32, BufferUInt compute_bf16,
                                    Var<uint> count, Var<float> lr, Var<float> momentum,
                                    Var<float> weight_decay, Var<uint> step) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name(write_bf16 ? "qwen_train_sgd_step_bf16" : "qwen_train_sgd_step_f32");
        const auto pair = detail::linear_id();
        $if (pair * 2u < count) {
            const auto clip = stats.read(1u);
            for (uint32_t j = 0u; j < 2u; ++j) {
                const auto i = pair * 2u + j;
                $if (i < count) {
                    const auto old_w = master.read(i);
                    const auto g = grad.read(i) * clip + weight_decay * old_w;
                    Var<float> update = def(g);
                    if (has_momentum) {
                        const auto buf = ite(step == 1u, g, momentum * momentum_buffer.read(i) + g);
                        momentum_buffer.write(i, buf);
                        if (nesterov) { update = g + momentum * buf; }
                        else { update = buf; }
                    }
                    const auto w = old_w - lr * update;
                    master.write(i, w);
                    if (!write_bf16 && write_compute_f32) { compute_f32.write(i, w); }
                    if (zero_grad) { grad.write(i, 0.0f); }
                };
            }
            if (write_bf16) {
                Var<uint> packed = def(0u);
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const auto i = pair * 2u + j;
                    $if (i < count) {
                        packed |= detail::f32_to_bf16_rne(master.read(i)) << (16u * j);
                    };
                }
                compute_bf16.write(pair, packed);
            }
        };
    };
    return kernel;
}

TrainGradNormSqPartialVec4Kernel make_grad_norm_sq_partial_vec4_kernel() noexcept {
    TrainGradNormSqPartialVec4Kernel kernel = [](BufferFloat4 grad, BufferFloat partial,
                                                 Var<uint> count, Var<uint> partial_offset,
                                                 Var<uint> elements_per_block) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_grad_norm_sq_partial_vec4");
        Shared<float> sums{kThreads / 32u};
        const auto block = detail::linear_id() / kThreads;
        const auto vectors_per_block = elements_per_block / 4u;
        const auto begin = block * vectors_per_block;
        const auto end = min(count, begin + vectors_per_block);
        Var<float> sum = def(0.0f);
        $for (i, begin + thread_x(), end, kThreads) {
            const auto g = grad.read(i);
            sum += dot(g, g);
        };
        sum = detail::block_sum<kThreads>(sum, sums);
        $if (thread_x() == 0u & begin < count) { partial.write(partial_offset + block, sum); };
    };
    return kernel;
}

TrainGradNormFinalizeDevKernel make_grad_norm_finalize_dev_kernel() noexcept {
    TrainGradNormFinalizeDevKernel kernel = [](BufferFloat partial, BufferFloat out_stats,
                                               BufferFloat step_params, Var<uint> partial_count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_grad_norm_finalize_dev");
        Shared<float> sums{kThreads / 32u};
        Var<float> sum = def(0.0f);
        $for (i, thread_x(), partial_count, kThreads) { sum += partial.read(i); };
        sum = detail::block_sum<kThreads>(sum, sums);
        $if (thread_x() == 0u) {
            const auto norm = sqrt(sum);
            const auto max_norm = step_params.read(4u);
            const auto clip = ite(max_norm > 0.0f & norm > max_norm,
                                  max_norm / (norm + 1e-6f), 1.0f);
            out_stats.write(0u, norm);
            out_stats.write(1u, clip);
        };
    };
    return kernel;
}

TrainZeroF32Vec4Kernel make_zero_f32_vec4_kernel() noexcept {
    TrainZeroF32Vec4Kernel kernel = [](BufferFloat4 buffer, Var<uint> count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_zero_f32_vec4");
        const auto id = detail::linear_id();
        $if (id < count) { buffer.write(id, make_float4(0.0f)); };
    };
    return kernel;
}

TrainAdamWStepVec4Kernel make_adamw_step_vec4_kernel(bool write_bf16, bool write_compute_f32,
                                                     bool zero_grad, bool use_step_buf) noexcept {
    TrainAdamWStepVec4Kernel kernel = [write_bf16, write_compute_f32, zero_grad, use_step_buf](
                                          BufferFloat4 master, BufferFloat4 m1, BufferFloat4 m2,
                                          BufferFloat4 grad, BufferFloat stats, BufferFloat step_params,
                                          BufferFloat4 compute_f32, BufferUInt2 compute_bf16,
                                          Var<uint> count, Var<float> beta1, Var<float> beta2,
                                          Var<float> eps, Var<float> weight_decay, Var<float> lr_scalar,
                                          Var<float> bc1_scalar, Var<float> bc2_scalar) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name(write_bf16 ? "qwen_train_adamw_step_vec4_bf16" : "qwen_train_adamw_step_vec4_f32");
        const auto i = detail::linear_id();
        $if (i < count) {
            const auto lr = use_step_buf ? step_params.read(0u) : lr_scalar;
            const auto bc1 = use_step_buf ? step_params.read(1u) : bc1_scalar;
            const auto bc2 = use_step_buf ? step_params.read(2u) : bc2_scalar;
            const auto clip = stats.read(1u);
            const auto old_w = master.read(i);
            const auto g = grad.read(i) * clip;
            const auto new_m = beta1 * m1.read(i) + (1.0f - beta1) * g;
            const auto new_v = beta2 * m2.read(i) + (1.0f - beta2) * g * g;
            m1.write(i, new_m);
            m2.write(i, new_v);
            const auto decayed = old_w - lr * weight_decay * old_w;
            const auto w = decayed - lr * (new_m / bc1) / (sqrt(new_v / bc2) + eps);
            master.write(i, w);
            if (write_bf16) {
                compute_bf16.write(i, make_uint2(
                                          detail::f32_to_bf16_rne(w.x) | (detail::f32_to_bf16_rne(w.y) << 16u),
                                          detail::f32_to_bf16_rne(w.z) | (detail::f32_to_bf16_rne(w.w) << 16u)));
            } else if (write_compute_f32) {
                compute_f32.write(i, w);
            }
            if (zero_grad) { grad.write(i, make_float4(0.0f)); }
        };
    };
    return kernel;
}

TrainAdamW8BitStepVec4Kernel make_adamw_8bit_step_vec4_kernel(bool write_bf16, bool write_compute_f32,
                                                               bool zero_grad, bool use_step_buf) noexcept {
    TrainAdamW8BitStepVec4Kernel kernel = [write_bf16, write_compute_f32, zero_grad, use_step_buf](
                                              BufferFloat4 master, BufferUInt m1_words, BufferUInt m2_words,
                                              BufferFloat m1_scales, BufferFloat m2_scales, BufferFloat4 grad,
                                              BufferFloat stats, BufferFloat step_params, BufferFloat4 compute_f32,
                                              BufferUInt2 compute_bf16, Var<uint> count,
                                              Var<float> beta1, Var<float> beta2, Var<float> eps,
                                              Var<float> weight_decay, Var<float> lr_scalar,
                                              Var<float> bc1_scalar, Var<float> bc2_scalar) noexcept {
        constexpr uint32_t threads = 64u;
        set_block_size(threads, 1u, 1u);
        set_warp_size(32u);
        set_name(write_bf16 ? "qwen_train_adamw_8bit_step_vec4_bf16" : "qwen_train_adamw_8bit_step_vec4_f32");
        Shared<float> max_m1_partial{threads / 32u};
        Shared<float> max_m2_partial{threads / 32u};
        const auto block = detail::linear_id() / threads;
        const auto tid = thread_x();
        $if (block < count) {
            const auto i = block * threads + tid;
            const auto lr = use_step_buf ? step_params.read(0u) : lr_scalar;
            const auto bc1 = use_step_buf ? step_params.read(1u) : bc1_scalar;
            const auto bc2 = use_step_buf ? step_params.read(2u) : bc2_scalar;
            const auto old_word1 = m1_words.read(i);
            const auto old_word2 = m2_words.read(i);
            const auto old_scale1 = m1_scales.read(block);
            const auto old_scale2 = m2_scales.read(block);
            auto decode_signed = [](Var<uint> word, uint32_t lane, Var<float> scale) noexcept {
                const auto code = (word >> (lane * 8u)) & 0xffu;
                Var<int> signed_code = def(cast<int>(code));
                $if (code >= 128u) { signed_code -= 256; };
                return ite(scale == 0.0f, 0.0f, cast<float>(signed_code) * scale);
            };
            auto decode_unsigned = [](Var<uint> word, uint32_t lane, Var<float> scale) noexcept {
                const auto code = (word >> (lane * 8u)) & 0xffu;
                return ite(scale == 0.0f, 0.0f, cast<float>(code) * scale);
            };
            const auto old_m = make_float4(decode_signed(old_word1, 0u, old_scale1),
                                           decode_signed(old_word1, 1u, old_scale1),
                                           decode_signed(old_word1, 2u, old_scale1),
                                           decode_signed(old_word1, 3u, old_scale1));
            const auto old_v = make_float4(decode_unsigned(old_word2, 0u, old_scale2),
                                           decode_unsigned(old_word2, 1u, old_scale2),
                                           decode_unsigned(old_word2, 2u, old_scale2),
                                           decode_unsigned(old_word2, 3u, old_scale2));
            const auto g = grad.read(i) * stats.read(1u);
            const auto new_m = beta1 * old_m + (1.0f - beta1) * g;
            const auto new_v = beta2 * old_v + (1.0f - beta2) * g * g;
            const auto local_m = compute::max(compute::max(abs(new_m.x), abs(new_m.y)), compute::max(abs(new_m.z), abs(new_m.w)));
            const auto local_v = compute::max(compute::max(new_v.x, new_v.y), compute::max(new_v.z, new_v.w));
            const auto max_m = detail::block_max<threads>(local_m, max_m1_partial);
            const auto max_v = detail::block_max<threads>(local_v, max_m2_partial);
            const auto scale1 = max_m / 127.0f;
            const auto scale2 = max_v / 255.0f;
            $if (tid == 0u) {
                m1_scales.write(block, scale1);
                m2_scales.write(block, scale2);
            };
            auto quantize_signed = [](Var<float> value, Var<float> scale) noexcept {
                Var<int> q = def(0);
                $if (scale != 0.0f) { q = cast<int>(round(clamp(value / scale, -127.0f, 127.0f))); };
                return cast<uint>(q) & 0xffu;
            };
            auto quantize_unsigned = [](Var<float> value, Var<float> scale) noexcept {
                Var<int> q = def(0);
                $if (scale != 0.0f) { q = cast<int>(round(clamp(value / scale, 0.0f, 255.0f))); };
                return cast<uint>(q) & 0xffu;
            };
            const auto word1 = quantize_signed(new_m.x, scale1) |
                               (quantize_signed(new_m.y, scale1) << 8u) |
                               (quantize_signed(new_m.z, scale1) << 16u) |
                               (quantize_signed(new_m.w, scale1) << 24u);
            const auto word2 = quantize_unsigned(new_v.x, scale2) |
                               (quantize_unsigned(new_v.y, scale2) << 8u) |
                               (quantize_unsigned(new_v.z, scale2) << 16u) |
                               (quantize_unsigned(new_v.w, scale2) << 24u);
            m1_words.write(i, word1);
            m2_words.write(i, word2);
            const auto old_w = master.read(i);
            const auto w = old_w - lr * weight_decay * old_w -
                           lr * (new_m / bc1) / (sqrt(new_v / bc2) + eps);
            master.write(i, w);
            if (write_bf16) {
                compute_bf16.write(i, make_uint2(
                                          detail::f32_to_bf16_rne(w.x) | (detail::f32_to_bf16_rne(w.y) << 16u),
                                          detail::f32_to_bf16_rne(w.z) | (detail::f32_to_bf16_rne(w.w) << 16u)));
            } else if (write_compute_f32) {
                compute_f32.write(i, w);
            }
            if (zero_grad) { grad.write(i, make_float4(0.0f)); }
        };
    };
    return kernel;
}

TrainSgdStepVec4Kernel make_sgd_step_vec4_kernel(bool has_momentum, bool nesterov,
                                                 bool write_bf16, bool write_compute_f32,
                                                 bool zero_grad, bool use_step_buf) noexcept {
    TrainSgdStepVec4Kernel kernel = [has_momentum, nesterov, write_bf16, write_compute_f32, zero_grad, use_step_buf](
                                        BufferFloat4 master, BufferFloat4 momentum_buffer, BufferFloat4 grad,
                                        BufferFloat stats, BufferFloat step_params, BufferFloat4 compute_f32,
                                        BufferUInt2 compute_bf16, Var<uint> count, Var<float> lr_scalar,
                                        Var<float> momentum, Var<float> weight_decay, Var<uint> step) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name(write_bf16 ? "qwen_train_sgd_step_vec4_bf16" : "qwen_train_sgd_step_vec4_f32");
        const auto i = detail::linear_id();
        $if (i < count) {
            const auto lr = use_step_buf ? step_params.read(0u) : lr_scalar;
            const auto first_step = use_step_buf ? step_params.read(3u) > 0.5f : step == 1u;
            const auto old_w = master.read(i);
            const auto g = grad.read(i) * stats.read(1u) + weight_decay * old_w;
            Var<float4> update = def(g);
            if (has_momentum) {
                const auto buf = ite(first_step, g, momentum * momentum_buffer.read(i) + g);
                momentum_buffer.write(i, buf);
                update = nesterov ? g + momentum * buf : buf;
            }
            const auto w = old_w - lr * update;
            master.write(i, w);
            if (write_bf16) {
                compute_bf16.write(i, make_uint2(
                                          detail::f32_to_bf16_rne(w.x) | (detail::f32_to_bf16_rne(w.y) << 16u),
                                          detail::f32_to_bf16_rne(w.z) | (detail::f32_to_bf16_rne(w.w) << 16u)));
            } else if (write_compute_f32) {
                compute_f32.write(i, w);
            }
            if (zero_grad) { grad.write(i, make_float4(0.0f)); }
        };
    };
    return kernel;
}

TrainSyncALogKernel make_sync_a_log_to_ssm_a_kernel() noexcept {
    TrainSyncALogKernel kernel = [](BufferFloat a_log, BufferFloat ssm_a,
                                    Var<uint> count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_sync_a_log_to_ssm_a");
        const auto id = detail::linear_id();
        $if (id < count) { ssm_a.write(id, -exp(a_log.read(id))); };
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
