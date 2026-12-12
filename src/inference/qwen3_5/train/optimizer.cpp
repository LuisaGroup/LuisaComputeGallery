#include "train/optimizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <cstring>

#include <luisa/backends/ext/pinned_memory_ext.hpp>

#include "inference/common/kernels/dsl_ops.h"

namespace luisa::qwen::train {
namespace {

using namespace luisa::compute;
constexpr uint32_t kGradElementsPerBlock = 4096u;
constexpr uint32_t kOptThreads = 256u;
constexpr uint32_t kOpt8BitThreads = 64u;

[[nodiscard]] Status invalid(luisa::string message) {
    return Status::error(StatusCode::invalid_argument, std::move(message));
}

template<typename Dispatch>
[[nodiscard]] Status dispatch(QwenCommandBatch &batch, uint64_t threads, uint32_t block,
                              Dispatch &&make_dispatch) {
    if (threads == 0u) { return Status::success(); }
    auto plan = dsl::plan_qwen_threads(threads, block);
    if (!plan.ok()) { return std::move(plan.status); }
    batch << make_dispatch(plan.value->total_x, plan.value->total_y);
    return Status::success();
}

[[nodiscard]] uint32_t grad_blocks(uint64_t count) noexcept {
    return static_cast<uint32_t>(count / kGradElementsPerBlock +
                                 (count % kGradElementsPerBlock != 0u ? 1u : 0u));
}

[[nodiscard]] bool vector_f32_compatible(uint64_t count) noexcept {
    return count != 0u && count % 4u == 0u && count <= UINT32_MAX;
}

}// namespace

Status Optimizer::create(Device &device, Stream &stream, const TrainingConfig &config) noexcept {
    if (auto status = config.validate(); !status.ok()) { return status; }
    _device = &device;
    _config = config;
    _fused_opt = query_runtime_switches().fused_opt;
    _grad_partial = device.compile(kernels::make_grad_norm_sq_partial_kernel());
    _grad_finalize_dev = device.compile(kernels::make_grad_norm_finalize_dev_kernel());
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
    if (_fused_opt) {
        _grad_partial_vec4 = device.compile(kernels::make_grad_norm_sq_partial_vec4_kernel());
        _zero_vec4 = device.compile(kernels::make_zero_f32_vec4_kernel());
        _adamw_vec4_f32 = device.compile(kernels::make_adamw_step_vec4_kernel(false, false, true, true));
        _adamw_vec4_f32_shadow = device.compile(kernels::make_adamw_step_vec4_kernel(false, true, true, true));
        _adamw_vec4_bf16 = device.compile(kernels::make_adamw_step_vec4_kernel(true, false, true, true));
        _adamw_8bit_vec4_f32 = device.compile(kernels::make_adamw_8bit_step_vec4_kernel(false, false, true, true));
        _adamw_8bit_vec4_f32_shadow = device.compile(kernels::make_adamw_8bit_step_vec4_kernel(false, true, true, true));
        _adamw_8bit_vec4_bf16 = device.compile(kernels::make_adamw_8bit_step_vec4_kernel(true, false, true, true));
        for (uint32_t momentum = 0u; momentum < 2u; ++momentum) {
            for (uint32_t nesterov = 0u; nesterov < 2u; ++nesterov) {
                for (uint32_t bf16 = 0u; bf16 < 2u; ++bf16) {
                    for (uint32_t shadow = 0u; shadow < (bf16 == 0u ? 2u : 1u); ++shadow) {
                        const uint32_t index = momentum | (nesterov << 1u) | (bf16 << 2u) | (shadow << 3u);
                        _sgd_vec4[index] = device.compile(kernels::make_sgd_step_vec4_kernel(
                            momentum != 0u, nesterov != 0u, bf16 != 0u, shadow != 0u, true, true));
                    }
                }
            }
        }
    }
    _sync_a_log = device.compile(kernels::make_sync_a_log_to_ssm_a_kernel());
    _stats = device.create_buffer<float>(2u);
    _step_params = device.create_buffer<float>(8u);
    _dummy_f32 = device.create_buffer<float>(1u);
    _dummy_u32 = device.create_buffer<uint32_t>(1u);
    _dummy_f32_vec4 = device.create_buffer<float4>(1u);
    _dummy_u32_vec2 = device.create_buffer<uint2>(1u);
    _pinned_step_ready = false;
    _step_params_uploaded = false;
    _step_params_inflight = 0u;
    if (auto *pinned = device.extension<PinnedMemoryExt>()) {
        _pinned_ext = pinned;
        PinnedMemoryOption option;
        option.write_combined = true;
        bool all_ok = true;
        for (auto &slot : _pinned_step_params) {
            slot = pinned->allocate_pinned_memory<float>(8u, option);
            all_ok &= static_cast<bool>(slot);
        }
        if (all_ok) {
            _pinned_step_ready = true;
        } else {
            for (auto &slot : _pinned_step_params) { slot = Buffer<float>{}; }
        }
    }
    const float initial_stats[] = {0.0f, 1.0f};
    const float initial_step[] = {0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    stream << _stats.copy_from(luisa::span{initial_stats})
           << _step_params.copy_from(luisa::span{initial_step}) << synchronize();
    return Status::success();
}

Status Optimizer::_validate_step(float lr, uint64_t step_index) const noexcept {
    if (_device == nullptr) { return invalid("Optimizer::create must be called first"); }
    if (!(std::isfinite(lr) && lr >= 0.0f) || step_index == 0u || step_index > UINT32_MAX) {
        return invalid("optimizer step requires finite lr>=0 and a one-based uint32 step index");
    }
    return Status::success();
}

Status Optimizer::upload_step_params(Stream &stream, float lr, uint64_t step_index,
                                     float max_norm, float grad_scale) {
    if (auto status = _validate_step(lr, step_index); !status.ok()) { return status; }
    if (!(std::isfinite(max_norm) && max_norm >= 0.0f &&
          std::isfinite(grad_scale) && grad_scale >= 0.0f)) {
        return invalid("optimizer max_norm and grad_scale must be finite and nonnegative");
    }
    if (_step_params_uploaded && lr == _last_lr && step_index == _last_step &&
        max_norm == _last_max_norm && grad_scale == _last_grad_scale) {
        return Status::success();
    }
    const auto &cfg = _config.adamw;
    const float bc1 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta1), static_cast<long double>(step_index)));
    const float bc2 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta2), static_cast<long double>(step_index)));
    const std::array<float, 8u> values{lr, bc1, bc2, step_index == 1u ? 1.0f : 0.0f,
                                       max_norm, grad_scale, 0.0f, 0.0f};
    if (_pinned_step_ready) {
        if (_step_params_inflight >= 4u) {
            stream << synchronize();
            _step_params_inflight = 0u;
        }
        auto &slot = _pinned_step_params[_step_params_inflight++];
        std::memcpy(slot.native_handle(), values.data(), sizeof(values));
        _pinned_ext->flush_range(slot.handle(), 0u, sizeof(values));
        // Stream-ordered copy from persistent pinned ring: no synchronize stall.
        stream << slot.view().copy_to(_step_params.view());
    } else {
        stream << _step_params.copy_from(luisa::span<const float>{values.data(), values.size()})
               << synchronize();
    }
    _step_params_uploaded = true;
    _last_lr = lr;
    _last_step = step_index;
    _last_max_norm = max_norm;
    _last_grad_scale = grad_scale;
    return Status::success();
}

bool Optimizer::_use_slabs(const ParameterRegistry &registry) const noexcept {
    if (!_fused_opt || !registry.device_allocated()) { return false; }
    for (size_t i = 0u; i < registry.plan().slabs.size(); ++i) {
        if (registry.plan().slabs[i].trainable && !registry.slab_all_trainable(i)) { return false; }
    }
    return true;
}

size_t Optimizer::_required_partials(const ParameterRegistry &registry) const noexcept {
    uint64_t total = 0u;
    if (_use_slabs(registry)) {
        for (const auto &slab : registry.plan().slabs) {
            if (slab.trainable) { total += grad_blocks(slab.grad_elements); }
        }
        for (const auto &entry : registry.entries()) {
            if (entry.requires_grad && entry.role == QwenTensorRole::token_embd) {
                for (const auto &shard : entry.shards) { total += grad_blocks(shard.grad.size()); }
            }
        }
    } else {
        for (const auto &entry : registry.entries()) {
            if (!entry.requires_grad) { continue; }
            if (entry.role == QwenTensorRole::token_embd) {
                for (const auto &shard : entry.shards) { total += grad_blocks(shard.grad.size()); }
            } else {
                total += grad_blocks(entry.grad.size());
            }
        }
    }
    return static_cast<size_t>(std::max<uint64_t>(total, 1u));
}

Status Optimizer::reserve(Stream &stream, const ParameterRegistry &registry) {
    if (_device == nullptr) { return invalid("Optimizer::create must be called first"); }
    const size_t needed = _required_partials(registry);
    if (needed > _partial_capacity) {
        stream << synchronize();
        _partials = _device->create_buffer<float>(needed);
        _partial_capacity = needed;
    }
    return Status::success();
}

bool Optimizer::capture_compatible(const ParameterRegistry &registry) const noexcept {
    if (!_use_slabs(registry) || !_step_params) { return false; }
    const bool use_8bit = _config.optimizer_kind == OptimizerKind::adamw_8bit ||
                          (_config.optimizer_kind == OptimizerKind::adamw && _config.adamw.blockwise_8bit);
    for (const auto &entry : registry.entries()) {
        if (!entry.requires_grad || entry.role != QwenTensorRole::token_embd) { continue; }
        for (const auto &shard : entry.shards) {
            if (!vector_f32_compatible(shard.grad.size()) ||
                (use_8bit && shard.grad.size() % kAdamW8BitBlockElements != 0u)) { return false; }
        }
    }
    return true;
}

Status Optimizer::compute_grad_norm(Stream &stream, ParameterRegistry &registry,
                                    float max_norm) {
    if (auto status = upload_step_params(stream, _last_lr, _last_step, max_norm, _last_grad_scale); !status.ok()) { return status; }
    if (auto status = reserve(stream, registry); !status.ok()) { return status; }
    QwenCommandBatch batch{stream};
    if (auto status = compute_grad_norm(batch, registry, max_norm); !status.ok()) { return status; }
    batch.flush(false);
    return Status::success();
}

Status Optimizer::compute_grad_norm(QwenCommandBatch &batch, ParameterRegistry &registry,
                                    float max_norm) {
    if (_device == nullptr) { return invalid("Optimizer::create must be called first"); }
    if (!(std::isfinite(max_norm) && max_norm >= 0.0f)) { return invalid("gradient max_norm must be finite and nonnegative"); }
    if (max_norm != _last_max_norm) { return invalid("upload_step_params must upload max_norm before recording grad norm"); }
    const size_t needed = _required_partials(registry);
    if (needed > _partial_capacity) { return invalid("Optimizer::reserve must size partials before recording grad norm"); }
    uint32_t offset = 0u;
    auto append_scalar = [&](BufferView<float> grad) -> Status {
        if (grad.size() > UINT32_MAX) { return invalid("gradient extent exceeds uint32 kernel indexing"); }
        const uint32_t count = static_cast<uint32_t>(grad.size());
        const uint32_t blocks = grad_blocks(count);
        if (auto status = dispatch(batch, static_cast<uint64_t>(blocks) * 256u, 256u, [&](uint x, uint y) {
                return _grad_partial(grad, _partials, count, offset, kGradElementsPerBlock).dispatch(x, y);
            }); !status.ok()) { return status; }
        offset += blocks;
        return Status::success();
    };
    auto append_vec4 = [&](BufferView<float> grad) -> Status {
        if (!vector_f32_compatible(grad.size())) { return append_scalar(grad); }
        const uint32_t count = static_cast<uint32_t>(grad.size() / 4u);
        const uint32_t blocks = grad_blocks(grad.size());
        if (auto status = dispatch(batch, static_cast<uint64_t>(blocks) * 256u, 256u, [&](uint x, uint y) {
                return _grad_partial_vec4(grad.as<float4>(), _partials, count, offset, kGradElementsPerBlock).dispatch(x, y);
            }); !status.ok()) { return status; }
        offset += blocks;
        return Status::success();
    };
    if (_use_slabs(registry)) {
        for (size_t i = 0u; i < registry.plan().slabs.size(); ++i) {
            if (!registry.plan().slabs[i].trainable) { continue; }
            if (auto status = append_scalar(registry.device_slab(i).grad.view()); !status.ok()) { return status; }
        }
        for (auto &entry : registry.entries()) {
            if (!entry.requires_grad || entry.role != QwenTensorRole::token_embd) { continue; }
            for (auto &shard : entry.shards) {
                if (auto status = append_scalar(shard.grad); !status.ok()) { return status; }
            }
        }
    } else {
        for (auto &entry : registry.entries()) {
            if (!entry.requires_grad) { continue; }
            if (entry.role == QwenTensorRole::token_embd) {
                for (auto &shard : entry.shards) {
                    if (auto status = append_scalar(shard.grad); !status.ok()) { return status; }
                }
            } else if (auto status = append_scalar(entry.grad); !status.ok()) { return status; }
        }
    }
    return dispatch(batch, 256u, 256u, [&](uint x, uint y) {
        return _grad_finalize_dev(_partials, _stats, _step_params, offset).dispatch(x, y);
    });
}

Status Optimizer::_step_one(QwenCommandBatch &batch, BufferView<float> master,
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
            return dispatch(batch, blocks * 256u, 256u, [&](uint x, uint y) {
                auto command = write_bf16
                                   ? _adamw_8bit_bf16(master, m1_u8, m2_u8, m1_scales, m2_scales,
                                                      grad, _stats, compute_f32, compute_bf16, n, lr,
                                                      cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps, weight_decay)
                                   : _adamw_8bit_f32(master, m1_u8, m2_u8, m1_scales, m2_scales,
                                                     grad, _stats, compute_f32, compute_bf16, n, lr,
                                                     cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps, weight_decay);
                return std::move(command).dispatch(x, y);
            });
        }
        if (m1.size() < count || m2.size() < count) { return invalid("FP32 AdamW state extent is too small"); }
        const uint64_t pairs = (count + 1u) / 2u;
        return dispatch(batch, pairs, 256u, [&](uint x, uint y) {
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
    return dispatch(batch, pairs, 256u, [&](uint x, uint y) {
        return _sgd[shader_index](master, momentum, grad, _stats, compute_f32, compute_bf16,
                                  n, lr, cfg.momentum, weight_decay, step_index).dispatch(x, y);
    });
}

Status Optimizer::_step_vec4(QwenCommandBatch &batch, BufferView<float> master,
                             BufferView<float> grad, BufferView<float> m1,
                             BufferView<float> m2, BufferView<uint32_t> m1_u8,
                             BufferView<uint32_t> m2_u8, BufferView<float> m1_scales,
                             BufferView<float> m2_scales, const ParamComputeView &compute_w,
                             uint64_t element_offset, uint64_t count, float weight_decay,
                             float lr, uint32_t step_index, bool write_compute_f32) {
    if (!vector_f32_compatible(count) || master.size() < count || grad.size() < count) {
        return invalid("vectorized optimizer requires a nonempty multiple-of-four uint32 extent");
    }
    const bool write_bf16 = compute_w.storage == WeightStorage::bf16_packed;
    auto compute_f32 = _dummy_f32_vec4.view();
    auto compute_bf16 = _dummy_u32_vec2.view();
    if (write_bf16) {
        if ((element_offset & 3u) != 0u) { return invalid("vectorized BF16 optimizer requires four-element alignment"); }
        const size_t word_offset = static_cast<size_t>(element_offset / 2u);
        const size_t words = static_cast<size_t>(count / 2u);
        if (compute_w.packed.size() < word_offset + words) { return invalid("vectorized BF16 compute weight view is too small"); }
        compute_bf16 = compute_w.packed.subview(word_offset, words).as<uint2>();
    } else if (compute_w.storage == WeightStorage::f32_dense) {
        if (write_compute_f32) {
            if (compute_w.f32.size() < element_offset + count) { return invalid("vectorized F32 compute weight view is too small"); }
            compute_f32 = compute_w.f32.subview(static_cast<size_t>(element_offset), static_cast<size_t>(count)).as<float4>();
        }
    } else {
        return Status::error(StatusCode::unsupported, "vectorized optimizer compute weights must be F32 or packed BF16");
    }
    const auto master4 = master.subview(0u, static_cast<size_t>(count)).as<float4>();
    const auto grad4 = grad.subview(0u, static_cast<size_t>(count)).as<float4>();
    const auto m1_4 = m1 ? m1.subview(0u, static_cast<size_t>(count)).as<float4>() : _dummy_f32_vec4.view();
    const auto m2_4 = m2 ? m2.subview(0u, static_cast<size_t>(count)).as<float4>() : _dummy_f32_vec4.view();
    const bool use_8bit = _config.optimizer_kind == OptimizerKind::adamw_8bit ||
                          (_config.optimizer_kind == OptimizerKind::adamw && _config.adamw.blockwise_8bit);
    if (_config.optimizer_kind == OptimizerKind::adamw || _config.optimizer_kind == OptimizerKind::adamw_8bit) {
        const auto &cfg = _config.adamw;
        const float bc1 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta1), static_cast<long double>(step_index)));
        const float bc2 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta2), static_cast<long double>(step_index)));
        if (use_8bit) {
            if (count % kAdamW8BitBlockElements != 0u) { return invalid("vectorized 8-bit AdamW requires 256-element blocks"); }
            const uint64_t blocks = count / kAdamW8BitBlockElements;
            if (m1_u8.size() < count / 4u || m2_u8.size() < count / 4u ||
                m1_scales.size() < blocks || m2_scales.size() < blocks) {
                return invalid("vectorized 8-bit AdamW state extent is too small");
            }
            return dispatch(batch, blocks * kOpt8BitThreads, kOpt8BitThreads, [&](uint x, uint y) {
                if (write_bf16) {
                    return _adamw_8bit_vec4_bf16(master4, m1_u8, m2_u8, m1_scales, m2_scales,
                                                 grad4, _stats, _step_params, compute_f32, compute_bf16,
                                                 static_cast<uint32_t>(blocks), cfg.beta1, cfg.beta2,
                                                 cfg.eps, weight_decay, lr, bc1, bc2).dispatch(x, y);
                }
                if (write_compute_f32) {
                    return _adamw_8bit_vec4_f32_shadow(master4, m1_u8, m2_u8, m1_scales, m2_scales,
                                                       grad4, _stats, _step_params, compute_f32, compute_bf16,
                                                       static_cast<uint32_t>(blocks), cfg.beta1, cfg.beta2,
                                                       cfg.eps, weight_decay, lr, bc1, bc2).dispatch(x, y);
                }
                return _adamw_8bit_vec4_f32(master4, m1_u8, m2_u8, m1_scales, m2_scales,
                                            grad4, _stats, _step_params, compute_f32, compute_bf16,
                                            static_cast<uint32_t>(blocks), cfg.beta1, cfg.beta2,
                                            cfg.eps, weight_decay, lr, bc1, bc2).dispatch(x, y);
            });
        }
        if (m1.size() < count || m2.size() < count) { return invalid("vectorized FP32 AdamW state extent is too small"); }
        const uint32_t vectors = static_cast<uint32_t>(count / 4u);
        return dispatch(batch, vectors, kOptThreads, [&](uint x, uint y) {
            if (write_bf16) {
                return _adamw_vec4_bf16(master4, m1_4, m2_4, grad4, _stats, _step_params,
                                        compute_f32, compute_bf16, vectors, cfg.beta1, cfg.beta2,
                                        cfg.eps, weight_decay, lr, bc1, bc2).dispatch(x, y);
            }
            if (write_compute_f32) {
                return _adamw_vec4_f32_shadow(master4, m1_4, m2_4, grad4, _stats, _step_params,
                                              compute_f32, compute_bf16, vectors, cfg.beta1, cfg.beta2,
                                              cfg.eps, weight_decay, lr, bc1, bc2).dispatch(x, y);
            }
            return _adamw_vec4_f32(master4, m1_4, m2_4, grad4, _stats, _step_params,
                                   compute_f32, compute_bf16, vectors, cfg.beta1, cfg.beta2,
                                   cfg.eps, weight_decay, lr, bc1, bc2).dispatch(x, y);
        });
    }

    const auto &cfg = _config.sgd;
    const bool has_momentum = cfg.momentum != 0.0f;
    if (has_momentum && m1.size() < count) { return invalid("vectorized SGD momentum state extent is too small"); }
    const uint32_t shader_index = (has_momentum ? 1u : 0u) |
                                  ((has_momentum && cfg.nesterov) ? 2u : 0u) |
                                  (write_bf16 ? 4u : 0u) |
                                  ((!write_bf16 && write_compute_f32) ? 8u : 0u);
    const uint32_t vectors = static_cast<uint32_t>(count / 4u);
    return dispatch(batch, vectors, kOptThreads, [&](uint x, uint y) {
        return _sgd_vec4[shader_index](master4, m1_4, grad4, _stats, _step_params,
                                       compute_f32, compute_bf16, vectors, lr, cfg.momentum,
                                       weight_decay, step_index).dispatch(x, y);
    });
}

Status Optimizer::_step_entries(QwenCommandBatch &batch, ParameterRegistry &registry,
                                float lr, uint32_t step_index) {
    for (auto &entry : registry.entries()) {
        if (!entry.requires_grad) { continue; }
        const float wd = entry.apply_weight_decay
                             ? (_config.optimizer_kind == OptimizerKind::sgd ? _config.sgd.weight_decay : _config.adamw.weight_decay)
                             : 0.0f;
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                if (auto status = _step_one(batch, shard.master_f32, shard.grad,
                                            shard.opt_m1, shard.opt_m2, shard.opt_m1_u8,
                                            shard.opt_m2_u8, shard.opt_m1_scales,
                                            shard.opt_m2_scales, entry.compute_w,
                                            shard.spec.elem_offset, shard.spec.elem_count,
                                            wd, lr, step_index); !status.ok()) { return status; }
            }
            continue;
        }
        if (auto status = _step_one(batch, entry.master_f32, entry.grad,
                                    entry.opt_m1, entry.opt_m2, entry.opt_m1_u8,
                                    entry.opt_m2_u8, entry.opt_m1_scales,
                                    entry.opt_m2_scales, entry.compute_w, 0u,
                                    entry.element_count, wd, lr, step_index); !status.ok()) { return status; }
        if (entry.is_a_log_param) {
            if (entry.compute_w.storage != WeightStorage::f32_dense) {
                return Status::error(StatusCode::unsupported, "gdn_a compute storage must be F32 ssm_a");
            }
            if (auto status = dispatch(batch, entry.element_count, 256u, [&](uint x, uint y) {
                    return _sync_a_log(entry.master_f32, entry.compute_w.f32,
                                       static_cast<uint32_t>(entry.element_count)).dispatch(x, y);
                }); !status.ok()) { return status; }
        }
    }
    return Status::success();
}

Status Optimizer::_step_slabs(QwenCommandBatch &batch, ParameterRegistry &registry,
                              float lr, uint32_t step_index) {
    for (size_t i = 0u; i < registry.plan().slabs.size(); ++i) {
        const auto &layout = registry.plan().slabs[i];
        if (!layout.trainable) { continue; }
        auto &slab = registry.device_slab(i);
        ParamComputeView compute;
        compute.storage = layout.is_bf16_compute ? WeightStorage::bf16_packed : WeightStorage::f32_dense;
        if (layout.is_bf16_compute) { compute.packed = slab.compute_bf16.view(); }
        else if (layout.is_a_log_slab) { compute.f32 = slab.compute_f32.view(); }
        else { compute.f32 = slab.master_f32.view(); }
        const float wd = layout.apply_weight_decay
                             ? (_config.optimizer_kind == OptimizerKind::sgd ? _config.sgd.weight_decay : _config.adamw.weight_decay)
                             : 0.0f;
        if (auto status = _step_vec4(batch, slab.master_f32.view(), slab.grad.view(),
                                     slab.opt_m1 ? slab.opt_m1.view() : BufferView<float>{},
                                     slab.opt_m2 ? slab.opt_m2.view() : BufferView<float>{},
                                     slab.opt_m1_u8 ? slab.opt_m1_u8.view() : BufferView<uint32_t>{},
                                     slab.opt_m2_u8 ? slab.opt_m2_u8.view() : BufferView<uint32_t>{},
                                     slab.opt_m1_scales ? slab.opt_m1_scales.view() : BufferView<float>{},
                                     slab.opt_m2_scales ? slab.opt_m2_scales.view() : BufferView<float>{},
                                     compute, 0u, layout.master_elements, wd, lr, step_index,
                                     false); !status.ok()) { return status; }
        if (layout.is_a_log_slab) {
            if (auto status = dispatch(batch, layout.master_elements, 256u, [&](uint x, uint y) {
                    return _sync_a_log(slab.master_f32, slab.compute_f32,
                                       static_cast<uint32_t>(layout.master_elements)).dispatch(x, y);
                }); !status.ok()) { return status; }
        }
    }
    const bool use_8bit = _config.optimizer_kind == OptimizerKind::adamw_8bit ||
                          (_config.optimizer_kind == OptimizerKind::adamw && _config.adamw.blockwise_8bit);
    for (auto &entry : registry.entries()) {
        if (!entry.requires_grad || entry.role != QwenTensorRole::token_embd) { continue; }
        const float wd = entry.apply_weight_decay
                             ? (_config.optimizer_kind == OptimizerKind::sgd ? _config.sgd.weight_decay : _config.adamw.weight_decay)
                             : 0.0f;
        for (auto &shard : entry.shards) {
            if (vector_f32_compatible(shard.grad.size()) &&
                (!use_8bit || shard.grad.size() % kAdamW8BitBlockElements == 0u)) {
                if (auto status = _step_vec4(batch, shard.master_f32, shard.grad,
                                             shard.opt_m1, shard.opt_m2, shard.opt_m1_u8,
                                             shard.opt_m2_u8, shard.opt_m1_scales,
                                             shard.opt_m2_scales, entry.compute_w,
                                             shard.spec.elem_offset, shard.spec.elem_count,
                                             wd, lr, step_index,
                                             entry.compute_w.storage == WeightStorage::f32_dense); !status.ok()) { return status; }
            } else if (auto status = _step_one(batch, shard.master_f32, shard.grad,
                                               shard.opt_m1, shard.opt_m2, shard.opt_m1_u8,
                                               shard.opt_m2_u8, shard.opt_m1_scales,
                                               shard.opt_m2_scales, entry.compute_w,
                                               shard.spec.elem_offset, shard.spec.elem_count,
                                               wd, lr, step_index); !status.ok()) { return status; }
        }
    }
    return Status::success();
}

Status Optimizer::step(Stream &stream, ParameterRegistry &registry,
                       float lr, uint64_t step_index) {
    if (auto status = upload_step_params(stream, lr, step_index, _last_max_norm, _last_grad_scale); !status.ok()) { return status; }
    if (auto status = reserve(stream, registry); !status.ok()) { return status; }
    QwenCommandBatch batch{stream};
    if (auto status = step(batch, registry, lr, step_index); !status.ok()) { return status; }
    batch.flush(false);
    return Status::success();
}

Status Optimizer::step(QwenCommandBatch &batch, ParameterRegistry &registry,
                       float lr, uint64_t step_index) {
    if (auto status = _validate_step(lr, step_index); !status.ok()) { return status; }
    if (lr != _last_lr || step_index != _last_step) {
        return invalid("upload_step_params must upload lr/step before recording optimizer step");
    }
    return _use_slabs(registry) ? _step_slabs(batch, registry, lr, static_cast<uint32_t>(step_index))
                                : _step_entries(batch, registry, lr, static_cast<uint32_t>(step_index));
}

Status Optimizer::zero_grad(Stream &stream, ParameterRegistry &registry) {
    if (_device == nullptr) { return invalid("Optimizer::create must be called first"); }
    QwenCommandBatch batch{stream};
    if (auto status = zero_grad(batch, registry); !status.ok()) { return status; }
    batch.flush(false);
    return Status::success();
}

Status Optimizer::zero_grad(QwenCommandBatch &batch, ParameterRegistry &registry) {
    if (_device == nullptr) { return invalid("Optimizer::create must be called first"); }
    auto clear_scalar = [&](BufferView<float> grad) -> Status {
        if (grad.size() > UINT32_MAX) { return invalid("gradient extent exceeds uint32 kernel indexing"); }
        return dispatch(batch, grad.size(), 256u, [&](uint x, uint y) {
            return _zero(grad, static_cast<uint32_t>(grad.size())).dispatch(x, y);
        });
    };
    auto clear_vec4 = [&](BufferView<float> grad) -> Status {
        if (!vector_f32_compatible(grad.size())) { return clear_scalar(grad); }
        return dispatch(batch, grad.size() / 4u, 256u, [&](uint x, uint y) {
            return _zero_vec4(grad.as<float4>(), static_cast<uint32_t>(grad.size() / 4u)).dispatch(x, y);
        });
    };
    if (_use_slabs(registry)) {
        for (size_t i = 0u; i < registry.plan().slabs.size(); ++i) {
            if (!registry.plan().slabs[i].trainable) { continue; }
            if (auto status = clear_vec4(registry.device_slab(i).grad.view()); !status.ok()) { return status; }
        }
        for (auto &entry : registry.entries()) {
            if (!entry.requires_grad || entry.role != QwenTensorRole::token_embd) { continue; }
            for (auto &shard : entry.shards) {
                if (auto status = clear_vec4(shard.grad); !status.ok()) { return status; }
            }
        }
        return Status::success();
    }
    for (auto &entry : registry.entries()) {
        if (!entry.requires_grad) { continue; }
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                if (auto status = clear_scalar(shard.grad); !status.ok()) { return status; }
            }
        } else if (auto status = clear_scalar(entry.grad); !status.ok()) { return status; }
    }
    return Status::success();
}

}// namespace luisa::qwen::train
