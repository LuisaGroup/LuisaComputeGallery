#include "train/kernels/kernels_loss.h"

#include "train/kernels/common.h"

#include <array>

namespace luisa::qwen::train::kernels {

using namespace luisa::compute;
namespace {
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kTileM = 64u;
constexpr uint32_t kTileN = 64u;
constexpr uint32_t kTileK = 16u;
constexpr uint32_t kRegistersPerThread = 4u;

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

[[nodiscard]] Var<float> lm_head_weight_at(const BufferFloat &weight, Var<uint> index) noexcept {
    return weight.read(index);
}

[[nodiscard]] Var<float> lm_head_weight_at(const BufferUInt &weight, Var<uint> index) noexcept {
    return detail::bf16_at(weight, index);
}

// Compute a 64x64 output tile with a 16-wide reduction step. Each of the 256
// threads owns a compile-time-indexed 4x4 register tile. A and B use K-major
// [reduction_lane][output_row] storage to avoid shared-memory bank conflicts.
// The same FMA loop serves forward, dgrad and wgrad without dynamically indexed
// local arrays.
template<typename WeightBuffer>
void lm_head_tiled_fwd_body(const BufferFloat &hidden, const WeightBuffer &weight,
                            const BufferFloat &logits, Var<uint> rows,
                            Var<uint> hidden_dim, Var<uint> vocab,
                            Var<uint> vocab_offset, Var<uint> vocab_count,
                            Shared<float> &sa, Shared<float> &sb) noexcept {
    const auto column_blocks = vocab_count / kTileN + ite(vocab_count % kTileN != 0u, 1u, 0u);
    const auto block = detail::linear_id() / kThreads;
    const auto col0 = (block % column_blocks) * kTileN;
    const auto row0 = (block / column_blocks) * kTileM;
    const auto tid = thread_x();
    const auto tx = tid & 15u;
    const auto ty = tid >> 4u;
    $if (row0 < rows & col0 < vocab_count & hidden_dim > 0u) {
        std::array<Var<float>, 16> acc{};
        for (uint32_t i = 0u; i < acc.size(); ++i) { acc[i] = 0.0f; }
        $for (k0, 0u, hidden_dim, kTileK) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const auto index = tid + i * kThreads;
                const auto tile_row = index / kTileK;
                const auto tile_k = index % kTileK;
                const auto k = k0 + tile_k;
                const auto row = row0 + tile_row;
                const auto col = col0 + tile_row;
                Var<float> a = def(0.0f);
                Var<float> b = def(0.0f);
                $if (row < rows & k < hidden_dim) { a = hidden.read(row * hidden_dim + k); };
                $if (col < vocab_count & k < hidden_dim) {
                    b = lm_head_weight_at(weight, col * hidden_dim + k);
                };
                sa[tile_k * kTileM + tile_row] = a;
                sb[tile_k * kTileN + tile_row] = b;
            }
            sync_block();
            for (uint32_t k = 0u; k < kTileK; ++k) {
                std::array<Var<float>, kRegistersPerThread> a{};
                std::array<Var<float>, kRegistersPerThread> b{};
                for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
                    a[r] = sa.read(k * kTileM + ty * kRegistersPerThread + r);
                    b[r] = sb.read(k * kTileN + tx * kRegistersPerThread + r);
                }
                for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
                    for (uint32_t c = 0u; c < kRegistersPerThread; ++c) {
                        acc[r * kRegistersPerThread + c] += a[r] * b[c];
                    }
                }
            }
            sync_block();
        };
        for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
            const auto row = row0 + ty * kRegistersPerThread + r;
            for (uint32_t c = 0u; c < kRegistersPerThread; ++c) {
                const auto col = col0 + tx * kRegistersPerThread + c;
                $if (row < rows & col < vocab_count) {
                    logits.write(row * vocab + vocab_offset + col,
                                 acc[r * kRegistersPerThread + c]);
                };
            }
        }
    };
}

template<typename WeightBuffer>
void lm_head_tiled_dgrad_body(const BufferFloat &dlogits, const WeightBuffer &weight,
                              const BufferFloat &d_hidden, Var<uint> rows,
                              Var<uint> hidden_dim, Var<uint> vocab,
                              Var<uint> vocab_offset, Var<uint> vocab_count,
                              Var<uint> accumulate, Shared<float> &sa,
                              Shared<float> &sb) noexcept {
    const auto column_blocks = hidden_dim / kTileN + ite(hidden_dim % kTileN != 0u, 1u, 0u);
    const auto block = detail::linear_id() / kThreads;
    const auto col0 = (block % column_blocks) * kTileN;
    const auto row0 = (block / column_blocks) * kTileM;
    const auto tid = thread_x();
    const auto tx = tid & 15u;
    const auto ty = tid >> 4u;
    $if (row0 < rows & col0 < hidden_dim & vocab_count > 0u) {
        std::array<Var<float>, 16> acc{};
        for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
            const auto row = row0 + ty * kRegistersPerThread + r;
            for (uint32_t c = 0u; c < kRegistersPerThread; ++c) {
                const auto col = col0 + tx * kRegistersPerThread + c;
                const auto i = r * kRegistersPerThread + c;
                acc[i] = 0.0f;
                $if (accumulate != 0u & row < rows & col < hidden_dim) {
                    acc[i] = d_hidden.read(row * hidden_dim + col);
                };
            }
        }
        $for (n0, 0u, vocab_count, kTileK) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const auto index = tid + i * kThreads;
                const auto tile_row = index / kTileK;
                const auto tile_n = index % kTileK;
                const auto n = n0 + tile_n;
                const auto row = row0 + tile_row;
                const auto col = col0 + tile_row;
                Var<float> a = def(0.0f);
                Var<float> b = def(0.0f);
                $if (row < rows & n < vocab_count) {
                    a = dlogits.read(row * vocab + vocab_offset + n);
                };
                $if (n < vocab_count & col < hidden_dim) {
                    b = lm_head_weight_at(weight, n * hidden_dim + col);
                };
                sa[tile_n * kTileM + tile_row] = a;
                sb[tile_n * kTileN + tile_row] = b;
            }
            sync_block();
            for (uint32_t n = 0u; n < kTileK; ++n) {
                std::array<Var<float>, kRegistersPerThread> a{};
                std::array<Var<float>, kRegistersPerThread> b{};
                for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
                    a[r] = sa.read(n * kTileM + ty * kRegistersPerThread + r);
                    b[r] = sb.read(n * kTileN + tx * kRegistersPerThread + r);
                }
                for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
                    for (uint32_t c = 0u; c < kRegistersPerThread; ++c) {
                        acc[r * kRegistersPerThread + c] += a[r] * b[c];
                    }
                }
            }
            sync_block();
        };
        for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
            const auto row = row0 + ty * kRegistersPerThread + r;
            for (uint32_t c = 0u; c < kRegistersPerThread; ++c) {
                const auto col = col0 + tx * kRegistersPerThread + c;
                $if (row < rows & col < hidden_dim) {
                    d_hidden.write(row * hidden_dim + col,
                                   acc[r * kRegistersPerThread + c]);
                };
            }
        }
    };
}

void lm_head_tiled_wgrad_body(const BufferFloat &dlogits, const BufferFloat &hidden,
                              const BufferFloat &dw, Var<uint> rows,
                              Var<uint> hidden_dim, Var<uint> vocab,
                              Var<uint> vocab_offset, Var<uint> vocab_count,
                              Var<uint> accumulate, Shared<float> &sa,
                              Shared<float> &sb) noexcept {
    const auto column_blocks = hidden_dim / kTileN + ite(hidden_dim % kTileN != 0u, 1u, 0u);
    const auto block = detail::linear_id() / kThreads;
    const auto col0 = (block % column_blocks) * kTileN;
    const auto row0 = (block / column_blocks) * kTileM;
    const auto tid = thread_x();
    const auto tx = tid & 15u;
    const auto ty = tid >> 4u;
    $if (row0 < vocab_count & col0 < hidden_dim & rows > 0u) {
        std::array<Var<float>, 16> acc{};
        for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
            const auto row = row0 + ty * kRegistersPerThread + r;
            for (uint32_t c = 0u; c < kRegistersPerThread; ++c) {
                const auto col = col0 + tx * kRegistersPerThread + c;
                const auto i = r * kRegistersPerThread + c;
                acc[i] = 0.0f;
                $if (accumulate != 0u & row < vocab_count & col < hidden_dim) {
                    acc[i] = dw.read(row * hidden_dim + col);
                };
            }
        }
        $for (m0, 0u, rows, kTileK) {
            for (uint32_t i = 0u; i < 4u; ++i) {
                const auto index = tid + i * kThreads;
                const auto tile_row = index / kTileK;
                const auto tile_m = index % kTileK;
                const auto m = m0 + tile_m;
                const auto n = row0 + tile_row;
                const auto k = col0 + tile_row;
                Var<float> a = def(0.0f);
                Var<float> b = def(0.0f);
                $if (m < rows & n < vocab_count) {
                    a = dlogits.read(m * vocab + vocab_offset + n);
                };
                $if (m < rows & k < hidden_dim) {
                    b = hidden.read(m * hidden_dim + k);
                };
                sa[tile_m * kTileM + tile_row] = a;
                sb[tile_m * kTileN + tile_row] = b;
            }
            sync_block();
            for (uint32_t m = 0u; m < kTileK; ++m) {
                std::array<Var<float>, kRegistersPerThread> a{};
                std::array<Var<float>, kRegistersPerThread> b{};
                for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
                    a[r] = sa.read(m * kTileM + ty * kRegistersPerThread + r);
                    b[r] = sb.read(m * kTileN + tx * kRegistersPerThread + r);
                }
                for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
                    for (uint32_t c = 0u; c < kRegistersPerThread; ++c) {
                        acc[r * kRegistersPerThread + c] += a[r] * b[c];
                    }
                }
            }
            sync_block();
        };
        for (uint32_t r = 0u; r < kRegistersPerThread; ++r) {
            const auto n = row0 + ty * kRegistersPerThread + r;
            for (uint32_t c = 0u; c < kRegistersPerThread; ++c) {
                const auto k = col0 + tx * kRegistersPerThread + c;
                $if (n < vocab_count & k < hidden_dim) {
                    dw.write(n * hidden_dim + k, acc[r * kRegistersPerThread + c]);
                };
            }
        }
    };
}

}// namespace

TrainCountValidTargetsKernel make_count_valid_targets_kernel() noexcept {
    TrainCountValidTargetsKernel kernel = [](BufferInt targets, BufferFloat inv_valid,
                                             Var<uint> rows, Var<int> ignore_index,
                                             Var<float> grad_scale) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_count_valid_targets");
        Shared<float> valid_partial{kThreads / 32u};
        Var<float> valid = def(0.0f);
        $for (row, thread_x(), rows, kThreads) {
            valid += ite(targets.read(row) != ignore_index, 1.0f, 0.0f);
        };
        valid = detail::block_sum<kThreads>(valid, valid_partial);
        $if (thread_x() == 0u) {
            const auto inv = ite(valid > 0.0f, 1.0f / valid, 0.0f);
            inv_valid.write(0u, inv * grad_scale);
        };
    };
    return kernel;
}

TrainCountValidTargetsDevKernel make_count_valid_targets_dev_kernel() noexcept {
    TrainCountValidTargetsDevKernel kernel = [](BufferInt targets, BufferFloat inv_valid,
                                                BufferFloat step_params, Var<uint> rows,
                                                Var<int> ignore_index) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_count_valid_targets_dev");
        Shared<float> valid_partial{kThreads / 32u};
        Var<float> valid = def(0.0f);
        $for (row, thread_x(), rows, kThreads) {
            valid += ite(targets.read(row) != ignore_index, 1.0f, 0.0f);
        };
        valid = detail::block_sum<kThreads>(valid, valid_partial);
        $if (thread_x() == 0u) {
            const auto inv = ite(valid > 0.0f, 1.0f / valid, 0.0f);
            inv_valid.write(0u, inv * step_params.read(5u));
        };
    };
    return kernel;
}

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

TrainCrossEntropyFwdBwdScaledKernel make_cross_entropy_fwd_bwd_scaled_kernel() noexcept {
    TrainCrossEntropyFwdBwdScaledKernel kernel = [](BufferFloat logits, BufferInt targets,
                                                    BufferFloat inv_valid,
                                                    BufferFloat loss_per_row,
                                                    BufferFloat valid_flag,
                                                    BufferFloat dlogits, Var<uint> rows,
                                                    Var<uint> vocab, Var<int> ignore_index,
                                                    Var<float> label_smoothing) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_cross_entropy_fwd_bwd_scaled");
        Shared<float> max_partial{kThreads / 32u};
        Shared<float> exp_partial{kThreads / 32u};
        Shared<float> logit_partial{kThreads / 32u};
        const auto row = detail::linear_id() / kThreads;
        const auto tid = thread_x();
        const auto scale = inv_valid.read(0u);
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
                    dlogits.write(base + v, (p - (1.0f - label_smoothing) * indicator -
                                             label_smoothing / cast<float>(vocab)) * scale);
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

TrainCrossEntropyReduceLossDevKernel make_cross_entropy_reduce_loss_dev_kernel() noexcept {
    TrainCrossEntropyReduceLossDevKernel kernel = [](BufferFloat loss_per_row,
                                                     BufferFloat valid_flag,
                                                     BufferFloat total_loss,
                                                     BufferFloat inv_valid,
                                                     BufferFloat step_params,
                                                     Var<uint> rows) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_cross_entropy_reduce_loss_dev");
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
            inv_valid.write(0u, inv * step_params.read(5u));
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

TrainLmHeadChunkFwdF32Kernel make_lm_head_chunk_tiled_fwd_f32_kernel() noexcept {
    TrainLmHeadChunkFwdF32Kernel kernel = [](BufferFloat hidden, BufferFloat weight,
                                             BufferFloat logits, Var<uint> rows,
                                             Var<uint> hidden_dim, Var<uint> vocab,
                                             Var<uint> vocab_offset,
                                             Var<uint> vocab_count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_lm_head_chunk_tiled_fwd_f32");
        Shared<float> sa{kTileM * kTileK};
        Shared<float> sb{kTileN * kTileK};
        lm_head_tiled_fwd_body(hidden, weight, logits, rows, hidden_dim, vocab,
                               vocab_offset, vocab_count, sa, sb);
    };
    return kernel;
}

TrainLmHeadChunkFwdBf16Kernel make_lm_head_chunk_tiled_fwd_bf16_kernel() noexcept {
    TrainLmHeadChunkFwdBf16Kernel kernel = [](BufferFloat hidden, BufferUInt weight,
                                              BufferFloat logits, Var<uint> rows,
                                              Var<uint> hidden_dim, Var<uint> vocab,
                                              Var<uint> vocab_offset,
                                              Var<uint> vocab_count) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_lm_head_chunk_tiled_fwd_bf16");
        Shared<float> sa{kTileM * kTileK};
        Shared<float> sb{kTileN * kTileK};
        lm_head_tiled_fwd_body(hidden, weight, logits, rows, hidden_dim, vocab,
                               vocab_offset, vocab_count, sa, sb);
    };
    return kernel;
}

TrainLmHeadChunkDgradF32Kernel make_lm_head_chunk_tiled_dgrad_f32_kernel() noexcept {
    TrainLmHeadChunkDgradF32Kernel kernel = [](BufferFloat dlogits, BufferFloat weight,
                                               BufferFloat d_hidden, Var<uint> rows,
                                               Var<uint> hidden_dim, Var<uint> vocab,
                                               Var<uint> vocab_offset, Var<uint> vocab_count,
                                               Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_lm_head_chunk_tiled_dgrad_f32");
        Shared<float> sa{kTileM * kTileK};
        Shared<float> sb{kTileN * kTileK};
        lm_head_tiled_dgrad_body(dlogits, weight, d_hidden, rows, hidden_dim, vocab,
                                 vocab_offset, vocab_count, accumulate, sa, sb);
    };
    return kernel;
}

TrainLmHeadChunkDgradBf16Kernel make_lm_head_chunk_tiled_dgrad_bf16_kernel() noexcept {
    TrainLmHeadChunkDgradBf16Kernel kernel = [](BufferFloat dlogits, BufferUInt weight,
                                                BufferFloat d_hidden, Var<uint> rows,
                                                Var<uint> hidden_dim, Var<uint> vocab,
                                                Var<uint> vocab_offset, Var<uint> vocab_count,
                                                Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_lm_head_chunk_tiled_dgrad_bf16");
        Shared<float> sa{kTileM * kTileK};
        Shared<float> sb{kTileN * kTileK};
        lm_head_tiled_dgrad_body(dlogits, weight, d_hidden, rows, hidden_dim, vocab,
                                 vocab_offset, vocab_count, accumulate, sa, sb);
    };
    return kernel;
}

TrainLmHeadChunkWgradKernel make_lm_head_chunk_tiled_wgrad_kernel() noexcept {
    TrainLmHeadChunkWgradKernel kernel = [](BufferFloat dlogits, BufferFloat hidden,
                                            BufferFloat dw, Var<uint> rows,
                                            Var<uint> hidden_dim, Var<uint> vocab,
                                            Var<uint> vocab_offset, Var<uint> vocab_count,
                                            Var<uint> accumulate) noexcept {
        set_block_size(kThreads, 1u, 1u);
        set_warp_size(32u);
        set_name("qwen_train_lm_head_chunk_tiled_wgrad");
        Shared<float> sa{kTileM * kTileK};
        Shared<float> sb{kTileN * kTileK};
        lm_head_tiled_wgrad_body(dlogits, hidden, dw, rows, hidden_dim, vocab,
                                 vocab_offset, vocab_count, accumulate, sa, sb);
    };
    return kernel;
}

}// namespace luisa::qwen::train::kernels
