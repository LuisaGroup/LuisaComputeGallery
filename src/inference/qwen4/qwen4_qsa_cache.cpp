// Qwen4-35B-A3B engine layer -- QSA cache implementation (Plan 03A section
// 2.4B). See qwen4_qsa_cache.h for the full contract.
//
// Never throws, no RTTI, fail-closed: every ordinary failure is a Status.

#include "inference/qwen4/qwen4_qsa_cache.h"

#include <algorithm>

#include <luisa/core/logging.h>

namespace luisa::qwen4 {

namespace {

[[nodiscard]] Status err_invalid_qsa(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}

}// namespace

// ---------------------------------------------------------------------------
// Qwen4QsaCache
// ---------------------------------------------------------------------------
Result<Qwen4QsaCache::Ptr> Qwen4QsaCache::create(
    compute::Device &device, compute::Stream &stream, const Qwen4Geometry &geometry,
    uint32_t layer_count, uint32_t max_context, luisa::qwen::QwenKvDType kv_dtype,
    uint64_t page_bytes_hint) noexcept {
    using R = Result<Ptr>;
    if (auto s = geometry.validate(); !s.ok()) { return R::failure(s); }
    if (layer_count == 0u) {
        return R::failure(err_invalid_qsa("QSA cache requires layer_count >= 1", "layer_count"));
    }
    if (max_context == 0u || max_context > geometry.max_context_native) {
        return R::failure(err_invalid_qsa("QSA cache max_context out of range", "max_context"));
    }
    const uint32_t block_size = geometry.qsa_block_size;
    const uint32_t idx_dim = geometry.qsa_idx_head_dim;
    if (block_size < 2u || idx_dim == 0u) {
        return R::failure(err_invalid_qsa("QSA block_size/idx_head_dim unusable", "geometry"));
    }
    // max_blocks = max(1, max_context / block_size): the number of complete
    // 4-token groups a full context can produce.
    const uint32_t max_blocks =
        std::max(1u, max_context / block_size);
    const uint64_t compressed_floats =
        static_cast<uint64_t>(layer_count) * max_blocks * idx_dim;
    const uint64_t tail_floats =
        static_cast<uint64_t>(layer_count) * (block_size - 1u) * idx_dim;
    if (compressed_floats > 0xFFFFFFFFull || tail_floats > 0xFFFFFFFFull) {
        return R::failure(Status::error(StatusCode::out_of_memory,
                                        "QSA indexer cache exceeds the uint32 element envelope",
                                        "compressed_k"));
    }

    Ptr cache{new (luisa::allocate_with_allocator<Qwen4QsaCache>()) Qwen4QsaCache{}};
    cache->_geometry = geometry;
    cache->_layer_count = layer_count;
    cache->_max_context = max_context;
    cache->_max_blocks = max_blocks;
    cache->_block_size = block_size;
    cache->_idx_head_dim = idx_dim;
    cache->_kv_len = 0u;

    // Main KV: values_per_token = qsa_kv_heads * qsa_head_dim; the native
    // layout of the dtype (f32 -> position_major, bf16/fp8 -> blocked64).
    if (auto s = cache->_kv.create(device, stream, max_context, geometry.qsa_kv_dim(),
                                   layer_count, page_bytes_hint, kv_dtype,
                                   geometry.qsa_kv_heads,
                                   luisa::qwen::qwen_kv_native_layout(kv_dtype));
        !s.ok()) {
        return R::failure(s);
    }

    // Dense indexer buffers.
    cache->_compressed_k = device.create_buffer<float>(compressed_floats);
    cache->_raw_k_tail = device.create_buffer<float>(tail_floats);
    if (!cache->_compressed_k || !cache->_raw_k_tail) {
        return R::failure(Status::error(StatusCode::out_of_memory,
                                        "QSA indexer cache buffer allocation failed",
                                        "compressed_k/raw_k_tail"));
    }
    // raw_k_tail starts zeroed so a fresh cache never exposes stale raw keys.
    cache->_tail_zero.assign(tail_floats, 0.0f);
    stream << cache->_raw_k_tail.copy_from(luisa::span{cache->_tail_zero}) << compute::synchronize();
    return R::success(std::move(cache));
}

compute::BufferView<float> Qwen4QsaCache::k_view(uint32_t qsa_layer) const noexcept {
    return _kv.k_view(qsa_layer);
}
compute::BufferView<float> Qwen4QsaCache::v_view(uint32_t qsa_layer) const noexcept {
    return _kv.v_view(qsa_layer);
}
compute::BufferView<uint32_t> Qwen4QsaCache::k_word_view(uint32_t qsa_layer) const noexcept {
    return _kv.k_word_view(qsa_layer);
}
compute::BufferView<uint32_t> Qwen4QsaCache::v_word_view(uint32_t qsa_layer) const noexcept {
    return _kv.v_word_view(qsa_layer);
}
compute::BufferView<float> Qwen4QsaCache::k_scale_view(uint32_t qsa_layer) const noexcept {
    return _kv.k_scale_view(qsa_layer);
}
compute::BufferView<float> Qwen4QsaCache::v_scale_view(uint32_t qsa_layer) const noexcept {
    return _kv.v_scale_view(qsa_layer);
}
compute::BufferView<float> Qwen4QsaCache::compressed_k_view(uint32_t qsa_layer) const noexcept {
    return _compressed_k.view(static_cast<size_t>(qsa_layer) * _max_blocks * _idx_head_dim,
                              static_cast<size_t>(_max_blocks) * _idx_head_dim);
}
compute::BufferView<float> Qwen4QsaCache::raw_k_tail_view(uint32_t qsa_layer) const noexcept {
    return _raw_k_tail.view(static_cast<size_t>(qsa_layer) * (_block_size - 1u) * _idx_head_dim,
                            static_cast<size_t>(_block_size - 1u) * _idx_head_dim);
}

Status Qwen4QsaCache::ensure_capacity(compute::Stream &stream, uint32_t total_tokens) noexcept {
    return _kv.ensure_capacity(stream, total_tokens);
}

Status Qwen4QsaCache::advance(uint32_t added_tokens) noexcept {
    if (added_tokens > _max_context || _kv_len > _max_context - added_tokens) {
        return err_invalid_qsa("QSA advance would exceed max_context", "kv_len");
    }
    _kv_len += added_tokens;
    return Status::success();
}

Status Qwen4QsaCache::reset(compute::Stream &stream) noexcept {
    // The allocator drains the stream before unmapping; the tail zeroing rides
    // the same stream afterwards, so the whole reset is complete on return.
    if (auto s = _kv.reset(stream); !s.ok()) { return s; }
    stream << _raw_k_tail.copy_from(luisa::span<const float>{_tail_zero.data(), _tail_zero.size()})
           << compute::synchronize();
    _kv_len = 0u;
    return Status::success();
}

Status Qwen4QsaCache::allocate_snapshot(compute::Device &device,
                                        Qwen4QsaSnapshot &snap) const noexcept {
    const uint64_t tail_floats =
        static_cast<uint64_t>(_layer_count) * (_block_size - 1u) * _idx_head_dim;
    if (snap.allocated) {
        if (snap.raw_k_tail_backup.size() == tail_floats) { return Status::success(); }
        return err_invalid_qsa("QSA snapshot buffer has a foreign size", "snapshot");
    }
    snap.raw_k_tail_backup = device.create_buffer<float>(tail_floats);
    if (!snap.raw_k_tail_backup) {
        return Status::error(StatusCode::out_of_memory,
                             "QSA snapshot backup allocation failed", "raw_k_tail_backup");
    }
    snap.device_bytes = tail_floats * sizeof(float);
    snap.allocated = true;
    return Status::success();
}

Status Qwen4QsaCache::capture_snapshot(compute::CommandList &cmd,
                                       Qwen4QsaSnapshot &snap) const noexcept {
    if (!snap.allocated ||
        snap.raw_k_tail_backup.size() !=
            static_cast<size_t>(_layer_count) * (_block_size - 1u) * _idx_head_dim) {
        return err_invalid_qsa("QSA snapshot not allocated for this cache", "snapshot");
    }
    cmd << snap.raw_k_tail_backup.copy_from(_raw_k_tail);
    snap.kv_len = _kv_len;
    snap.compressed_blocks = compressed_blocks();
    snap.tail_len = tail_len();
    snap.group_start_pos = group_start_pos();
    return Status::success();
}

Status Qwen4QsaCache::restore_snapshot(compute::CommandList &cmd,
                                       const Qwen4QsaSnapshot &snap) noexcept {
    if (!snap.allocated ||
        snap.raw_k_tail_backup.size() !=
            static_cast<size_t>(_layer_count) * (_block_size - 1u) * _idx_head_dim) {
        return err_invalid_qsa("QSA snapshot not allocated for this cache", "snapshot");
    }
    if (snap.kv_len > _max_context || snap.tail_len != snap.kv_len % _block_size ||
        snap.compressed_blocks != snap.kv_len / _block_size ||
        snap.group_start_pos != snap.compressed_blocks * _block_size) {
        return err_invalid_qsa("QSA snapshot bookkeeping is inconsistent", "snapshot");
    }
    cmd << _raw_k_tail.copy_from(snap.raw_k_tail_backup);
    _kv_len = snap.kv_len;
    return Status::success();
}

uint64_t Qwen4QsaCache::indexer_cache_bytes() const noexcept {
    return (_compressed_k.size() + _raw_k_tail.size()) * sizeof(float);
}

}// namespace luisa::qwen4
