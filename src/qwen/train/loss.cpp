#include "train/loss.h"

#include <algorithm>
#include <limits>

#include "qwen/dsl_ops.h"

namespace luisa::qwen::train {
namespace {

using namespace luisa::compute;

[[nodiscard]] Status invalid(luisa::string message) {
    return Status::error(StatusCode::invalid_argument, std::move(message));
}

[[nodiscard]] bool kernel_count(uint64_t count, uint32_t &out) noexcept {
    if (count > UINT32_MAX) { return false; }
    out = static_cast<uint32_t>(count);
    return true;
}

template<typename Dispatch>
[[nodiscard]] Status dispatch(Stream &stream, uint64_t threads, uint32_t block,
                              luisa::string_view name, Dispatch &&make_dispatch) {
    if (threads == 0u) { return Status::success(); }
    auto plan = dsl::plan_qwen_threads(threads, block);
    if (!plan.ok()) { return std::move(plan.status); }
    stream << make_dispatch(plan.value->total_x, plan.value->total_y);
    static_cast<void>(name);
    return Status::success();
}

[[nodiscard]] Status validate_loss_args(uint32_t vocab, float label_smoothing) {
    if (vocab == 0u) { return invalid("cross-entropy vocab must be nonzero"); }
    if (!(label_smoothing >= 0.0f && label_smoothing < 1.0f)) {
        return invalid("cross-entropy label_smoothing must be in [0,1)");
    }
    return Status::success();
}

}// namespace

Status CrossEntropyLoss::create(Device &device) noexcept {
    _device = &device;
    _cross_entropy = device.compile(kernels::make_cross_entropy_fwd_bwd_kernel());
    _reduce = device.compile(kernels::make_cross_entropy_reduce_loss_kernel());
    _scale = device.compile(kernels::make_scale_buffer_by_device_scalar_kernel());
    _lm_fwd_f32 = device.compile(kernels::make_lm_head_chunk_fwd_f32_kernel());
    _lm_fwd_bf16 = device.compile(kernels::make_lm_head_chunk_fwd_bf16_kernel());
    _lm_dgrad_f32 = device.compile(kernels::make_lm_head_chunk_dgrad_f32_kernel());
    _lm_dgrad_bf16 = device.compile(kernels::make_lm_head_chunk_dgrad_bf16_kernel());
    _lm_wgrad = device.compile(kernels::make_lm_head_chunk_wgrad_kernel());
    _inv_valid = device.create_buffer<float>(1u);
    return Status::success();
}

Status CrossEntropyLoss::_ensure_scratch(Stream &stream, uint32_t rows,
                                         uint32_t vocab, uint32_t chunk_rows,
                                         bool chunked) {
    if (_device == nullptr) { return invalid("CrossEntropyLoss::create must be called first"); }
    const size_t row_need = std::max<size_t>(rows, 1u);
    size_t chunk_need = 1u;
    if (chunked) {
        if (chunk_rows == 0u) { return invalid("chunk_rows must be nonzero"); }
        const uint32_t actual_rows = std::min(chunk_rows, std::max(rows, 1u));
        uint64_t count64 = 0;
        if (!checked_mul(static_cast<uint64_t>(actual_rows), static_cast<uint64_t>(vocab), count64) ||
            count64 > UINT32_MAX || count64 > std::numeric_limits<size_t>::max()) {
            return invalid("chunked LM-head scratch exceeds the portable kernel envelope");
        }
        chunk_need = static_cast<size_t>(count64);
    }
    if (row_need != _row_capacity || chunk_need > _chunk_capacity) {
        // Previously recorded commands may still borrow the old scratch.
        stream << synchronize();
        if (row_need != _row_capacity) {
            _loss_per_row = _device->create_buffer<float>(row_need);
            _valid_flag = _device->create_buffer<float>(row_need);
            _row_capacity = row_need;
        }
        if (chunk_need > _chunk_capacity) {
            _chunk_logits = _device->create_buffer<float>(chunk_need);
            _chunk_dlogits = _device->create_buffer<float>(chunk_need);
            _chunk_capacity = chunk_need;
        }
    }
    return Status::success();
}

Status CrossEntropyLoss::compute_from_logits(
    Stream &stream, BufferView<float> logits, BufferView<int32_t> targets,
    uint32_t rows, uint32_t vocab, int32_t ignore_index,
    float label_smoothing, BufferView<float> loss_out,
    BufferView<float> dlogits_out, float grad_scale) {
    if (auto status = validate_loss_args(vocab, label_smoothing); !status.ok()) { return status; }
    if (rows != 0u && vocab > UINT32_MAX / rows) {
        return invalid("full cross-entropy row*vocab exceeds the portable uint32 kernel envelope; use chunked LM-head");
    }
    if (logits.size() < static_cast<size_t>(rows) * vocab ||
        dlogits_out.size() < static_cast<size_t>(rows) * vocab ||
        targets.size() < rows || loss_out.size() < 1u) {
        return invalid("cross-entropy buffer extent is too small");
    }
    if (auto status = _ensure_scratch(stream, rows, vocab, 1u, false); !status.ok()) { return status; }
    if (auto status = dispatch(stream, static_cast<uint64_t>(rows) * 256u, 256u, "cross entropy", [&](uint x, uint y) {
            return _cross_entropy(logits, targets, _loss_per_row, _valid_flag, dlogits_out,
                                  rows, vocab, ignore_index, label_smoothing).dispatch(x, y);
        }); !status.ok()) { return status; }
    if (auto status = dispatch(stream, 256u, 256u, "cross entropy reduce", [&](uint x, uint y) {
            return _reduce(_loss_per_row, _valid_flag, loss_out, _inv_valid, rows, grad_scale).dispatch(x, y);
        }); !status.ok()) { return status; }
    return dispatch(stream, static_cast<uint64_t>(rows) * vocab, 256u, "cross entropy normalize", [&](uint x, uint y) {
        return _scale(dlogits_out, _inv_valid, rows * vocab).dispatch(x, y);
    });
}

Status CrossEntropyLoss::compute_chunked_lm_head(
    Stream &stream, BufferView<float> hidden,
    luisa::span<const LmHeadShard> lm_head_shards,
    BufferView<int32_t> targets, uint32_t rows, uint32_t hidden_dim,
    uint32_t vocab, uint32_t chunk_rows, int32_t ignore_index,
    float label_smoothing, BufferView<float> loss_out,
    BufferView<float> d_hidden_out, bool accumulate_dw, float grad_scale,
    bool backward) {
    if (auto status = validate_loss_args(vocab, label_smoothing); !status.ok()) { return status; }
    if (hidden_dim == 0u || chunk_rows == 0u || lm_head_shards.empty()) {
        return invalid("chunked LM-head requires hidden_dim, chunk_rows and at least one shard");
    }
    if (hidden.size() < static_cast<size_t>(rows) * hidden_dim ||
        (backward && d_hidden_out.size() < static_cast<size_t>(rows) * hidden_dim) ||
        targets.size() < rows || loss_out.size() < 1u) {
        return invalid("chunked LM-head input/output extent is too small");
    }
    uint32_t covered = 0u;
    for (const auto &shard : lm_head_shards) {
        if (shard.vocab_count == 0u || shard.vocab_offset != covered ||
            shard.vocab_count > vocab - std::min(vocab, covered) ||
            (backward && shard.requires_grad &&
             shard.grad.size() < static_cast<size_t>(shard.vocab_count) * hidden_dim)) {
            return invalid("LM-head shards must form a contiguous vocabulary cover with valid gradients");
        }
        const size_t weight_elements = static_cast<size_t>(shard.vocab_count) * hidden_dim;
        if (shard.weights.storage == WeightStorage::f32_dense) {
            if (shard.weights.f32.size() < weight_elements) { return invalid("F32 LM-head shard is too small"); }
        } else if (shard.weights.storage == WeightStorage::bf16_packed) {
            if (((static_cast<uint64_t>(shard.vocab_offset) * hidden_dim) & 1u) != 0u) {
                return Status::error(StatusCode::unsupported, "BF16 LM-head shards require an even global element offset");
            }
            if (shard.weights.packed.size() < (weight_elements + 1u) / 2u) { return invalid("BF16 LM-head shard is too small"); }
        } else {
            return Status::error(StatusCode::unsupported, "chunked LM-head supports only F32 and packed BF16 weights");
        }
        covered += shard.vocab_count;
    }
    if (covered != vocab) { return invalid("LM-head shards do not cover the requested vocabulary"); }
    if (auto status = _ensure_scratch(stream, rows, vocab, chunk_rows, true); !status.ok()) { return status; }

    const uint32_t passes = backward ? 2u : 1u;
    for (uint32_t pass = 0u; pass < passes; ++pass) {
        for (uint32_t row0 = 0u; row0 < rows; row0 += chunk_rows) {
            const uint32_t current = std::min(chunk_rows, rows - row0);
            const auto h = hidden.subview(static_cast<size_t>(row0) * hidden_dim,
                                          static_cast<size_t>(current) * hidden_dim);
            const auto t = targets.subview(row0, current);
            const auto count = current * vocab;
            const auto logits = _chunk_logits.view(0, count);
            const auto dlogits = _chunk_dlogits.view(0, count);
            for (const auto &shard : lm_head_shards) {
                if (auto status = dispatch(stream, static_cast<uint64_t>(current) * shard.vocab_count,
                                           256u, "chunked LM-head forward", [&](uint x, uint y) {
                        if (shard.weights.storage == WeightStorage::f32_dense) {
                            return _lm_fwd_f32(h, shard.weights.f32, logits, current, hidden_dim,
                                               vocab, shard.vocab_offset, shard.vocab_count).dispatch(x, y);
                        }
                        return _lm_fwd_bf16(h, shard.weights.packed, logits, current, hidden_dim,
                                            vocab, shard.vocab_offset, shard.vocab_count).dispatch(x, y);
                    }); !status.ok()) { return status; }
            }
            if (auto status = dispatch(stream, static_cast<uint64_t>(current) * 256u,
                                       256u, "chunked cross entropy", [&](uint x, uint y) {
                    return _cross_entropy(logits, t, _loss_per_row.view(row0, current),
                                          _valid_flag.view(row0, current), dlogits, current, vocab,
                                          ignore_index, label_smoothing).dispatch(x, y);
                }); !status.ok()) { return status; }
            if (!backward || pass == 0u) { continue; }
            if (auto status = dispatch(stream, count, 256u, "chunked cross entropy normalize", [&](uint x, uint y) {
                    return _scale(dlogits, _inv_valid, count).dispatch(x, y);
                }); !status.ok()) { return status; }
            auto dh = d_hidden_out.subview(static_cast<size_t>(row0) * hidden_dim,
                                           static_cast<size_t>(current) * hidden_dim);
            for (size_t shard_index = 0u; shard_index < lm_head_shards.size(); ++shard_index) {
                const auto &shard = lm_head_shards[shard_index];
                if (auto status = dispatch(stream, static_cast<uint64_t>(current) * hidden_dim,
                                           256u, "chunked LM-head dgrad", [&](uint x, uint y) {
                        if (shard.weights.storage == WeightStorage::f32_dense) {
                            return _lm_dgrad_f32(dlogits, shard.weights.f32, dh, current, hidden_dim,
                                                 vocab, shard.vocab_offset, shard.vocab_count,
                                                 shard_index == 0u ? 0u : 1u).dispatch(x, y);
                        }
                        return _lm_dgrad_bf16(dlogits, shard.weights.packed, dh, current, hidden_dim,
                                              vocab, shard.vocab_offset, shard.vocab_count,
                                              shard_index == 0u ? 0u : 1u).dispatch(x, y);
                    }); !status.ok()) { return status; }
                if (!shard.requires_grad) { continue; }
                const uint32_t accumulate = (accumulate_dw || row0 != 0u) ? 1u : 0u;
                if (auto status = dispatch(stream, static_cast<uint64_t>(shard.vocab_count) * hidden_dim,
                                           256u, "chunked LM-head wgrad", [&](uint x, uint y) {
                        return _lm_wgrad(dlogits, h, shard.grad, current, hidden_dim, vocab,
                                         shard.vocab_offset, shard.vocab_count, accumulate).dispatch(x, y);
                    }); !status.ok()) { return status; }
            }
        }
        if (pass == 0u) {
            if (auto status = dispatch(stream, 256u, 256u, "chunked cross entropy reduce", [&](uint x, uint y) {
                    return _reduce(_loss_per_row, _valid_flag, loss_out, _inv_valid, rows, grad_scale).dispatch(x, y);
                }); !status.ok()) { return status; }
        }
    }
    return Status::success();
}

}// namespace luisa::qwen::train
