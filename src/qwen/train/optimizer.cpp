#include "train/optimizer.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "qwen/dsl_ops.h"

namespace luisa::qwen::train {
namespace {

using namespace luisa::compute;
constexpr uint32_t kGradElementsPerBlock = 4096u;

[[nodiscard]] Status invalid(luisa::string message) {
    return Status::error(StatusCode::invalid_argument, std::move(message));
}

template<typename Dispatch>
[[nodiscard]] Status dispatch(Stream &stream, uint64_t threads, uint32_t block,
                              Dispatch &&make_dispatch) {
    if (threads == 0u) { return Status::success(); }
    auto plan = dsl::plan_qwen_threads(threads, block);
    if (!plan.ok()) { return std::move(plan.status); }
    stream << make_dispatch(plan.value->total_x, plan.value->total_y);
    return Status::success();
}

[[nodiscard]] uint32_t grad_blocks(uint64_t count) noexcept {
    return static_cast<uint32_t>(count / kGradElementsPerBlock +
                                 (count % kGradElementsPerBlock != 0u ? 1u : 0u));
}

}// namespace

Status Optimizer::create(Device &device, Stream &stream, const TrainingConfig &config) noexcept {
    if (auto status = config.validate(); !status.ok()) { return status; }
    _device = &device;
    _config = config;
    _grad_partial = device.compile(kernels::make_grad_norm_sq_partial_kernel());
    _grad_finalize = device.compile(kernels::make_grad_norm_finalize_kernel());
    _zero = device.compile(kernels::make_zero_f32_kernel());
    _adamw_f32 = device.compile(kernels::make_adamw_step_kernel(false, true));
    _adamw_bf16 = device.compile(kernels::make_adamw_step_kernel(true, true));
    _adamw_8bit_f32 = device.compile(kernels::make_adamw_8bit_step_kernel(false, true));
    _adamw_8bit_bf16 = device.compile(kernels::make_adamw_8bit_step_kernel(true, true));
    for (uint32_t momentum = 0u; momentum < 2u; ++momentum) {
        for (uint32_t nesterov = 0u; nesterov < 2u; ++nesterov) {
            for (uint32_t bf16 = 0u; bf16 < 2u; ++bf16) {
                const uint32_t index = momentum | (nesterov << 1u) | (bf16 << 2u);
                _sgd[index] = device.compile(kernels::make_sgd_step_kernel(
                    momentum != 0u, nesterov != 0u, bf16 != 0u, true));
            }
        }
    }
    _sync_a_log = device.compile(kernels::make_sync_a_log_to_ssm_a_kernel());
    _stats = device.create_buffer<float>(2u);
    _dummy_f32 = device.create_buffer<float>(1u);
    _dummy_u32 = device.create_buffer<uint32_t>(1u);
    const float initial[] = {0.0f, 1.0f};
    stream << _stats.copy_from(luisa::span{initial}) << synchronize();
    return Status::success();
}

Status Optimizer::compute_grad_norm(Stream &stream, ParameterRegistry &registry,
                                    float max_norm) {
    if (_device == nullptr) { return invalid("Optimizer::create must be called first"); }
    uint64_t total_partials = 0u;
    for (const auto &entry : registry.entries()) {
        if (!entry.requires_grad) { continue; }
        if (entry.role == QwenTensorRole::token_embd) {
            for (const auto &shard : entry.shards) {
                if (shard.grad.size() > UINT32_MAX) { return invalid("gradient shard exceeds uint32 kernel indexing"); }
                total_partials += grad_blocks(shard.grad.size());
            }
        } else {
            if (entry.grad.size() > UINT32_MAX) { return invalid("gradient parameter exceeds uint32 kernel indexing"); }
            total_partials += grad_blocks(entry.grad.size());
        }
    }
    if (total_partials > UINT32_MAX || total_partials > std::numeric_limits<size_t>::max()) {
        return invalid("too many global-grad-norm partials");
    }
    const size_t needed = std::max<size_t>(static_cast<size_t>(total_partials), 1u);
    if (needed > _partial_capacity) {
        stream << synchronize();
        _partials = _device->create_buffer<float>(needed);
        _partial_capacity = needed;
    }
    uint32_t offset = 0u;
    auto append = [&](BufferView<float> grad) -> Status {
        const uint32_t count = static_cast<uint32_t>(grad.size());
        const uint32_t blocks = grad_blocks(count);
        if (auto status = dispatch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, [&](uint x, uint y) {
                return _grad_partial(grad, _partials, count, offset, kGradElementsPerBlock).dispatch(x, y);
            }); !status.ok()) { return status; }
        offset += blocks;
        return Status::success();
    };
    for (auto &entry : registry.entries()) {
        if (!entry.requires_grad) { continue; }
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                if (auto status = append(shard.grad); !status.ok()) { return status; }
            }
        } else if (auto status = append(entry.grad); !status.ok()) { return status; }
    }
    return dispatch(stream, 256u, 256u, [&](uint x, uint y) {
        return _grad_finalize(_partials, _stats, offset, max_norm).dispatch(x, y);
    });
}

Status Optimizer::_step_one(Stream &stream, BufferView<float> master,
                            BufferView<float> grad, BufferView<float> m1,
                            BufferView<float> m2, BufferView<uint32_t> m1_u8,
                            BufferView<uint32_t> m2_u8,
                            BufferView<float> m1_scales, BufferView<float> m2_scales,
                            const ParamComputeView &compute_w, uint64_t element_offset,
                            uint64_t count, float weight_decay, float lr,
                            uint32_t step_index) {
    if (count == 0u) { return Status::success(); }
    if (count > UINT32_MAX || master.size() < count || grad.size() < count) {
        return invalid("optimizer parameter extent exceeds the portable kernel envelope");
    }
    const uint32_t n = static_cast<uint32_t>(count);
    const bool write_bf16 = compute_w.storage == WeightStorage::bf16_packed;
    BufferView<float> compute_f32 = _dummy_f32.view();
    BufferView<uint32_t> compute_bf16 = _dummy_u32.view();
    if (write_bf16) {
        if ((element_offset & 1u) != 0u) {
            return Status::error(StatusCode::unsupported, "BF16 optimizer shards require an even element offset");
        }
        const size_t word_offset = static_cast<size_t>(element_offset / 2u);
        const size_t words = static_cast<size_t>((count + 1u) / 2u);
        if (compute_w.packed.size() < word_offset + words) { return invalid("BF16 compute weight view is too small"); }
        compute_bf16 = compute_w.packed.subview(word_offset, words);
    } else if (compute_w.storage == WeightStorage::f32_dense) {
        if (compute_w.f32.size() < element_offset + count) { return invalid("F32 compute weight view is too small"); }
        compute_f32 = compute_w.f32.subview(static_cast<size_t>(element_offset), static_cast<size_t>(count));
    } else {
        return Status::error(StatusCode::unsupported, "optimizer compute weights must be F32 or packed BF16");
    }

    const bool use_8bit = _config.optimizer_kind == OptimizerKind::adamw_8bit ||
                          (_config.optimizer_kind == OptimizerKind::adamw && _config.adamw.blockwise_8bit);
    if (_config.optimizer_kind == OptimizerKind::adamw || _config.optimizer_kind == OptimizerKind::adamw_8bit) {
        const auto &cfg = _config.adamw;
        const float bc1 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta1), static_cast<long double>(step_index)));
        const float bc2 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta2), static_cast<long double>(step_index)));
        if (use_8bit) {
            const size_t words = static_cast<size_t>((count + 3u) / 4u);
            const size_t blocks = static_cast<size_t>((count + 255u) / 256u);
            if (m1_u8.size() < words || m2_u8.size() < words ||
                m1_scales.size() < blocks || m2_scales.size() < blocks) {
                return invalid("8-bit AdamW state extent is too small");
            }
            return dispatch(stream, blocks * 256u, 256u, [&](uint x, uint y) {
                auto command = write_bf16
                                   ? _adamw_8bit_bf16(master, m1_u8, m2_u8, m1_scales, m2_scales,
                                                      grad, _stats, compute_f32, compute_bf16, n, lr,
                                                      cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps,
                                                      weight_decay)
                                   : _adamw_8bit_f32(master, m1_u8, m2_u8, m1_scales, m2_scales,
                                                     grad, _stats, compute_f32, compute_bf16, n, lr,
                                                     cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps,
                                                     weight_decay);
                return std::move(command).dispatch(x, y);
            });
        }
        if (m1.size() < count || m2.size() < count) { return invalid("FP32 AdamW state extent is too small"); }
        const uint64_t pairs = (count + 1u) / 2u;
        return dispatch(stream, pairs, 256u, [&](uint x, uint y) {
            auto command = write_bf16
                               ? _adamw_bf16(master, m1, m2, grad, _stats, compute_f32, compute_bf16,
                                             n, lr, cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps, weight_decay)
                               : _adamw_f32(master, m1, m2, grad, _stats, compute_f32, compute_bf16,
                                            n, lr, cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps, weight_decay);
            return std::move(command).dispatch(x, y);
        });
    }

    const auto &cfg = _config.sgd;
    const bool has_momentum = cfg.momentum != 0.0f;
    if (has_momentum && m1.size() < count) { return invalid("SGD momentum state extent is too small"); }
    const auto momentum = has_momentum ? m1 : _dummy_f32.view();
    const uint32_t shader_index = (has_momentum ? 1u : 0u) |
                                  ((has_momentum && cfg.nesterov) ? 2u : 0u) |
                                  (write_bf16 ? 4u : 0u);
    const uint64_t pairs = (count + 1u) / 2u;
    return dispatch(stream, pairs, 256u, [&](uint x, uint y) {
        return _sgd[shader_index](master, momentum, grad, _stats, compute_f32, compute_bf16,
                                  n, lr, cfg.momentum, weight_decay, step_index).dispatch(x, y);
    });
}

Status Optimizer::step(Stream &stream, ParameterRegistry &registry,
                       float lr, uint64_t step_index) {
    if (_device == nullptr) { return invalid("Optimizer::create must be called first"); }
    if (!(lr >= 0.0f) || step_index == 0u || step_index > UINT32_MAX) {
        return invalid("optimizer step requires lr>=0 and a one-based uint32 step index");
    }
    for (auto &entry : registry.entries()) {
        if (!entry.requires_grad) { continue; }
        const float wd = entry.apply_weight_decay
                             ? (_config.optimizer_kind == OptimizerKind::sgd ? _config.sgd.weight_decay
                                                                             : _config.adamw.weight_decay)
                             : 0.0f;
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                if (auto status = _step_one(stream, shard.master_f32, shard.grad,
                                            shard.opt_m1, shard.opt_m2, shard.opt_m1_u8,
                                            shard.opt_m2_u8, shard.opt_m1_scales,
                                            shard.opt_m2_scales, entry.compute_w,
                                            shard.spec.elem_offset, shard.spec.elem_count,
                                            wd, lr, static_cast<uint32_t>(step_index)); !status.ok()) { return status; }
            }
            continue;
        }
        if (auto status = _step_one(stream, entry.master_f32, entry.grad,
                                    entry.opt_m1, entry.opt_m2, entry.opt_m1_u8,
                                    entry.opt_m2_u8, entry.opt_m1_scales,
                                    entry.opt_m2_scales, entry.compute_w, 0u,
                                    entry.element_count, wd, lr,
                                    static_cast<uint32_t>(step_index)); !status.ok()) { return status; }
        if (entry.is_a_log_param) {
            if (entry.compute_w.storage != WeightStorage::f32_dense) {
                return Status::error(StatusCode::unsupported, "gdn_a compute storage must be F32 ssm_a");
            }
            if (auto status = dispatch(stream, entry.element_count, 256u, [&](uint x, uint y) {
                    return _sync_a_log(entry.master_f32, entry.compute_w.f32,
                                       static_cast<uint32_t>(entry.element_count)).dispatch(x, y);
                }); !status.ok()) { return status; }
        }
    }
    return Status::success();
}

Status Optimizer::zero_grad(Stream &stream, ParameterRegistry &registry) {
    if (_device == nullptr) { return invalid("Optimizer::create must be called first"); }
    auto clear = [&](BufferView<float> grad) -> Status {
        if (grad.size() > UINT32_MAX) { return invalid("gradient extent exceeds uint32 kernel indexing"); }
        return dispatch(stream, grad.size(), 256u, [&](uint x, uint y) {
            return _zero(grad, static_cast<uint32_t>(grad.size())).dispatch(x, y);
        });
    };
    for (auto &entry : registry.entries()) {
        if (!entry.requires_grad) { continue; }
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                if (auto status = clear(shard.grad); !status.ok()) { return status; }
            }
        } else if (auto status = clear(entry.grad); !status.ok()) { return status; }
    }
    return Status::success();
}

}// namespace luisa::qwen::train
