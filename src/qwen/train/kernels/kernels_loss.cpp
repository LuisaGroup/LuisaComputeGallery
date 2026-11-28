#include "train/kernels/kernels_loss.h"

#include "train/kernels/common.h"

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {
constexpr uint32_t kThreads = 256u;

template<typename WeightBuffer>
void lm_head_fwd_body(const BufferFloat &hidden, const WeightBuffer &weight,
                      const BufferFloat &logits, Var<uint> rows, Var<uint> hidden_dim,
                      Var<uint> vocab, Var<uint> vocab_offset,
                      Var<uint> vocab_count) noexcept {
    const auto id = detail::linear_id();
    $if (id < rows * vocab_count & hidden_dim > 0u) {
        const auto row = id / vocab_count;
        const auto n = id % vocab_count;
        Var<float> sum = def(0.0f);
        $for (k, hidden_dim) { sum += hidden.read(row * hidden_dim + k) * weight.read(n * hidden_dim + k); };
        logits.write(row * vocab + vocab_offset + n, sum);
    };
}

template<typename WeightBuffer>
void lm_head_dgrad_body(const BufferFloat &dlogits, const WeightBuffer &weight,
                        const BufferFloat &d_hidden, Var<uint> rows,
                        Var<uint> hidden_dim, Var<uint> vocab,
                        Var<uint> vocab_offset, Var<uint> vocab_count,
                        Var<uint> accumulate) noexcept {
    const auto id = detail::linear_id();
    $if (id < rows * hidden_dim & hidden_dim > 0u) {
        const auto row = id / hidden_dim;
        const auto k = id % hidden_dim;
        Var<float> sum = def(0.0f);
        $if (accumulate != 0u) { sum = d_hidden.read(id); };
        $for (n, vocab_count) {
            sum += dlogits.read(row * vocab + vocab_offset + n) * weight.read(n * hidden_dim + k);
        };
        d_hidden.write(id, sum);
    };
}

}// namespace

TrainCrossEntropyFwdBwdKernel make_cross_entropy_fwd_bwd_kernel() noexcept {
    TrainCrossEntropyFwdBwdKernel kernel = [](BufferFloat logits, BufferInt targets,
                                              BufferFloat loss_per_row, BufferFloat valid_flag,
                                              BufferFloat dlogits, Var<uint> rows,
                                              Var<uint> vocab, Var<int> ignore_index,
                                              Var<float> label_smoothing) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_cross_entropy_fwd_bwd_raw");
        Shared<float> max_partial{kThreads / 32u};
        Shared<float> exp_partial{kThreads / 32u};
        Shared<float> logit_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        $if (row < rows & vocab > 0u) {
            const auto base = row * vocab;
            const auto target = targets.read(row);
            $if (target == ignore_index) {
                $if (tid == 0u) {
                    loss_per_row.write(row, 0.0f);
                    valid_flag.write(row, 0.0f);
                };
                $for (v, tid, vocab, kThreads) { dlogits.write(base + v, 0.0f); };
            } $else {
                Var<float> local_max = def(-3.402823466e+38f);
                $for (v, tid, vocab, kThreads) { local_max = max(local_max, logits.read(base + v)); };
                const auto max_v = detail::block_max<kThreads>(local_max, max_partial);
                Var<float> local_exp = def(0.0f);
                Var<float> local_logits = def(0.0f);
                $for (v, tid, vocab, kThreads) {
                    const auto x = logits.read(base + v);
                    local_exp += exp(x - max_v);
                    local_logits += x;
                };
                const auto sum_exp = detail::block_sum<kThreads>(local_exp, exp_partial);
                const auto sum_logits = detail::block_sum<kThreads>(local_logits, logit_partial);
                const auto lse = max_v + log(sum_exp);
                const auto mean_logits = sum_logits / cast<float>(vocab);
                const auto target_logit = logits.read(base + cast<uint>(target));
                const auto loss = (1.0f - label_smoothing) * (lse - target_logit) +
                                  label_smoothing * (lse - mean_logits);
                $if (tid == 0u) {
                    loss_per_row.write(row, loss);
                    valid_flag.write(row, 1.0f);
                };
                $for (v, tid, vocab, kThreads) {
                    const auto p = exp(logits.read(base + v) - lse);
                    const auto indicator = ite(v == cast<uint>(target), 1.0f, 0.0f);
                    dlogits.write(base + v, p - (1.0f - label_smoothing) * indicator -
                                                label_smoothing / cast<float>(vocab));
                };
            };
        };
    };
    return kernel;
}

TrainCrossEntropyReduceLossKernel make_cross_entropy_reduce_loss_kernel() noexcept {
    TrainCrossEntropyReduceLossKernel kernel = [](BufferFloat loss_per_row,
                                                  BufferFloat valid_flag,
                                                  BufferFloat total_loss,
                                                  BufferFloat inv_valid,
                                                  Var<uint> rows, Var<float> grad_scale) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_cross_entropy_reduce_loss");
        Shared<float> loss_partial{kThreads / 32u};
        Shared<float> valid_partial{kThreads / 32u};
        Var<float> loss = def(0.0f);
        Var<float> valid = def(0.0f);
        $for (row, thread_x(), rows, kThreads) {
            loss += loss_per_row.read(row);
            valid += valid_flag.read(row);
        };
        loss = detail::block_sum<kThreads>(loss, loss_partial);
        valid = detail::block_sum<kThreads>(valid, valid_partial);
        $if (thread_x() == 0u) {
            const auto inv = ite(valid > 0.0f, 1.0f / valid, 0.0f);
            total_loss.write(0u, loss * inv);
            inv_valid.write(0u, inv * grad_scale);
        };
    };
    return kernel;
}

TrainScaleBufferByDeviceScalarKernel make_scale_buffer_by_device_scalar_kernel() noexcept {
    TrainScaleBufferByDeviceScalarKernel kernel = [](BufferFloat buffer,
                                                     BufferFloat scalar,
                                                     Var<uint> count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_scale_buffer_by_device_scalar");
        const auto id = detail::linear_id();
        $if (id < count) { buffer.write(id, buffer.read(id) * scalar.read(0u)); };
    };
    return kernel;
}

TrainLmHeadChunkFwdF32Kernel make_lm_head_chunk_fwd_f32_kernel() noexcept {
    TrainLmHeadChunkFwdF32Kernel kernel = [](BufferFloat hidden, BufferFloat weight,
                                             BufferFloat logits, Var<uint> rows,
                                             Var<uint> hidden_dim, Var<uint> vocab,
                                             Var<uint> vocab_offset,
                                             Var<uint> vocab_count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_lm_head_chunk_fwd_f32");
        lm_head_fwd_body(hidden, weight, logits, rows, hidden_dim, vocab, vocab_offset, vocab_count);
    };
    return kernel;
}

TrainLmHeadChunkFwdBf16Kernel make_lm_head_chunk_fwd_bf16_kernel() noexcept {
    TrainLmHeadChunkFwdBf16Kernel kernel = [](BufferFloat hidden, BufferUInt weight,
                                              BufferFloat logits, Var<uint> rows,
                                              Var<uint> hidden_dim, Var<uint> vocab,
                                              Var<uint> vocab_offset,
                                              Var<uint> vocab_count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_lm_head_chunk_fwd_bf16");
        const auto id = detail::linear_id();
        $if (id < rows * vocab_count & hidden_dim > 0u) {
            const auto row = id / vocab_count;
            const auto n = id % vocab_count;
            Var<float> sum = def(0.0f);
            $for (k, hidden_dim) {
                sum += hidden.read(row * hidden_dim + k) * detail::bf16_at(weight, n * hidden_dim + k);
            };
            logits.write(row * vocab + vocab_offset + n, sum);
        };
    };
    return kernel;
}

TrainLmHeadChunkDgradF32Kernel make_lm_head_chunk_dgrad_f32_kernel() noexcept {
    TrainLmHeadChunkDgradF32Kernel kernel = [](BufferFloat dlogits, BufferFloat weight,
                                               BufferFloat d_hidden, Var<uint> rows,
                                               Var<uint> hidden_dim, Var<uint> vocab,
                                               Var<uint> vocab_offset, Var<uint> vocab_count,
                                               Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_lm_head_chunk_dgrad_f32");
        lm_head_dgrad_body(dlogits, weight, d_hidden, rows, hidden_dim, vocab,
                           vocab_offset, vocab_count, accumulate);
    };
    return kernel;
}

TrainLmHeadChunkDgradBf16Kernel make_lm_head_chunk_dgrad_bf16_kernel() noexcept {
    TrainLmHeadChunkDgradBf16Kernel kernel = [](BufferFloat dlogits, BufferUInt weight,
                                                BufferFloat d_hidden, Var<uint> rows,
                                                Var<uint> hidden_dim, Var<uint> vocab,
                                                Var<uint> vocab_offset, Var<uint> vocab_count,
                                                Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_lm_head_chunk_dgrad_bf16");
        const auto id = detail::linear_id();
        $if (id < rows * hidden_dim & hidden_dim > 0u) {
            const auto row = id / hidden_dim;
            const auto k = id % hidden_dim;
            Var<float> sum = def(0.0f);
            $if (accumulate != 0u) { sum = d_hidden.read(id); };
            $for (n, vocab_count) {
                sum += dlogits.read(row * vocab + vocab_offset + n) *
                       detail::bf16_at(weight, n * hidden_dim + k);
            };
            d_hidden.write(id, sum);
        };
    };
    return kernel;
}

TrainLmHeadChunkWgradKernel make_lm_head_chunk_wgrad_kernel() noexcept {
    TrainLmHeadChunkWgradKernel kernel = [](BufferFloat dlogits, BufferFloat hidden,
                                            BufferFloat dw, Var<uint> rows,
                                            Var<uint> hidden_dim, Var<uint> vocab,
                                            Var<uint> vocab_offset, Var<uint> vocab_count,
                                            Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_name("qwen_train_lm_head_chunk_wgrad");
        const auto id = detail::linear_id();
        $if (id < vocab_count * hidden_dim & hidden_dim > 0u) {
            const auto n = id / hidden_dim;
            const auto k = id % hidden_dim;
            Var<float> sum = def(0.0f);
            $if (accumulate != 0u) { sum = dw.read(id); };
            $for (row, rows) {
                sum += dlogits.read(row * vocab + vocab_offset + n) * hidden.read(row * hidden_dim + k);
            };
            dw.write(id, sum);
        };
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
