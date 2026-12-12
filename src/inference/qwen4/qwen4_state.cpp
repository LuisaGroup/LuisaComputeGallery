// Qwen4-35B-A3B engine layer -- unified per-sequence state implementation
// (Plan 03A). See qwen4_state.h for the full contract.
//
// Never throws, no RTTI, fail-closed: every ordinary failure is a Status.

#include "inference/qwen4/qwen4_state.h"

#include "inference/common/kernels/dsl_ops.h"

namespace luisa::qwen4 {

namespace {

[[nodiscard]] Status err_invalid_state(luisa::string message,
                                       luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}

}// namespace

// ---------------------------------------------------------------------------
// Qwen4SequenceState
// ---------------------------------------------------------------------------
Result<Qwen4SequenceState::Ptr> Qwen4SequenceState::create(
    compute::Device &device, compute::Stream &stream, const Qwen4Geometry &geometry,
    const Config &config) noexcept {
    using R = Result<Ptr>;
    if (auto s = geometry.validate(); !s.ok()) { return R::failure(s); }
    if (config.max_context == 0u || config.max_context > geometry.max_context_native) {
        return R::failure(err_invalid_state("state max_context out of range", "max_context"));
    }
    const uint32_t num_gdn = geometry.num_gdn_layers();
    const uint32_t gdn_state_w =
        geometry.gdn_v_heads * geometry.gdn_head_dim * geometry.gdn_head_dim;
    const uint32_t gdn_ring_w = (geometry.gdn_conv_kernel - 1u) * geometry.gdn_qkv_dim();
    const uint32_t ple_ring_w = (geometry.ple_conv_kernel - 1u) * geometry.ple_conv_dilation *
                                geometry.stream_width();
    const uint64_t gdn_recurrent_floats = static_cast<uint64_t>(num_gdn) * gdn_state_w;
    const uint64_t gdn_ring_floats = static_cast<uint64_t>(num_gdn) * gdn_ring_w;
    if (gdn_recurrent_floats > 0xFFFFFFFFull || gdn_ring_floats > 0xFFFFFFFFull ||
        ple_ring_w > 0xFFFFFFFFull) {
        return R::failure(Status::error(StatusCode::out_of_memory,
                                        "sequence state exceeds the uint32 element envelope",
                                        "gdn_state"));
    }

    Ptr state{new (luisa::allocate_with_allocator<Qwen4SequenceState>()) Qwen4SequenceState{}};
    state->_geometry = geometry;
    state->_max_context = config.max_context;
    state->_enable_mtp = config.enable_mtp;
    state->_pos = 0u;
    state->_ple_token_history = qwen4_ple_initial_history(
        Qwen4PleHashParams::default_for_geometry(geometry));

    state->_gdn_recurrent = device.create_buffer<float>(gdn_recurrent_floats);
    state->_gdn_conv_ring = device.create_buffer<float>(gdn_ring_floats);
    state->_ple_conv_ring = device.create_buffer<float>(ple_ring_w);
    state->_ple_conv_ring_scratch = device.create_buffer<float>(ple_ring_w);
    if (!state->_gdn_recurrent || !state->_gdn_conv_ring || !state->_ple_conv_ring ||
        !state->_ple_conv_ring_scratch) {
        return R::failure(Status::error(StatusCode::out_of_memory,
                                        "sequence state buffer allocation failed", "state"));
    }
    auto qsa = Qwen4QsaCache::create(device, stream, geometry, geometry.num_qsa_layers(),
                                     config.max_context, config.kv_dtype,
                                     config.page_bytes_hint);
    if (!qsa.ok()) { return R::failure(qsa.status); }
    state->_qsa = std::move(*qsa.value);

    // Zero-fill shader for reset() (the shared Qwen zero-fill kernel).
    state->_zero_fill = device.compile(luisa::qwen::dsl::make_qwen_zero_fill_kernel());

    if (auto s = state->reset(stream); !s.ok()) { return R::failure(s); }
    return R::success(std::move(state));
}

Status Qwen4SequenceState::reset(compute::Stream &stream) noexcept {
    // Zero every device state buffer on the stream. The QSA reset drains the
    // stream itself (sparse unmap contract); the zero-fill dispatches of the
    // dense buffers are recorded first and ride the same synchronization.
    const auto zero = [&](compute::Buffer<float> &buf) noexcept {
        const auto n = static_cast<uint32_t>(buf.size());
        if (n == 0u) { return; }
        auto plan = luisa::qwen::dsl::plan_qwen_threads(n, 256u);
        if (!plan.ok()) { return; }// sizes were validated at create
        stream << _zero_fill(buf.view(), n).dispatch(
            luisa::qwen::dsl::qwen_dispatch_threads(*plan.value));
    };
    zero(_gdn_recurrent);
    zero(_gdn_conv_ring);
    zero(_ple_conv_ring);
    zero(_ple_conv_ring_scratch);
    if (auto s = _qsa->reset(stream); !s.ok()) { return s; }
    stream << compute::synchronize();
    _pos = 0u;
    _ple_token_history =
        qwen4_ple_initial_history(Qwen4PleHashParams::default_for_geometry(_geometry));
    return Status::success();
}

Status Qwen4SequenceState::advance(uint32_t added_tokens) noexcept {
    if (added_tokens > _max_context || _pos > _max_context - added_tokens) {
        return err_invalid_state("state advance would exceed max_context", "pos");
    }
    if (auto s = _qsa->advance(added_tokens); !s.ok()) { return s; }
    _pos += added_tokens;
    return Status::success();
}

Status Qwen4SequenceState::allocate_snapshot(compute::Device &device,
                                             Qwen4StateSnapshot &snap) const noexcept {
    if (!_enable_mtp) {
        return err_invalid_state("snapshots require enable_mtp == true (Rule 3 zero-cost)",
                                 "snapshot");
    }
    const uint64_t gdn_recurrent_floats = _gdn_recurrent.size();
    const uint64_t gdn_ring_floats = _gdn_conv_ring.size();
    const uint64_t ple_ring_floats = _ple_conv_ring.size();
    if (snap.allocated) {
        if (snap.gdn_recurrent_backup.size() == gdn_recurrent_floats &&
            snap.gdn_conv_ring_backup.size() == gdn_ring_floats &&
            snap.ple_conv_ring_backup.size() == ple_ring_floats) {
            return Status::success();
        }
        return err_invalid_state("state snapshot buffers have foreign sizes", "snapshot");
    }
    snap.gdn_recurrent_backup = device.create_buffer<float>(gdn_recurrent_floats);
    snap.gdn_conv_ring_backup = device.create_buffer<float>(gdn_ring_floats);
    snap.ple_conv_ring_backup = device.create_buffer<float>(ple_ring_floats);
    if (!snap.gdn_recurrent_backup || !snap.gdn_conv_ring_backup || !snap.ple_conv_ring_backup) {
        return Status::error(StatusCode::out_of_memory,
                             "state snapshot buffer allocation failed", "snapshot");
    }
    if (auto s = _qsa->allocate_snapshot(device, snap.qsa_snapshot); !s.ok()) { return s; }
    snap.device_bytes = (gdn_recurrent_floats + gdn_ring_floats + ple_ring_floats) *
                            sizeof(float) +
                        snap.qsa_snapshot.device_bytes;
    snap.allocated = true;
    return Status::success();
}

Status Qwen4SequenceState::capture_snapshot(compute::CommandList &cmd,
                                            Qwen4StateSnapshot &snap) noexcept {
    if (!snap.allocated) {
        return err_invalid_state("state snapshot not allocated", "snapshot");
    }
    if (snap.gdn_recurrent_backup.size() != _gdn_recurrent.size() ||
        snap.gdn_conv_ring_backup.size() != _gdn_conv_ring.size() ||
        snap.ple_conv_ring_backup.size() != _ple_conv_ring.size()) {
        return err_invalid_state("state snapshot buffers have foreign sizes", "snapshot");
    }
    cmd << snap.gdn_recurrent_backup.copy_from(_gdn_recurrent)
        << snap.gdn_conv_ring_backup.copy_from(_gdn_conv_ring)
        << snap.ple_conv_ring_backup.copy_from(_ple_conv_ring);
    if (auto s = _qsa->capture_snapshot(cmd, snap.qsa_snapshot); !s.ok()) { return s; }
    snap.ple_token_history = _ple_token_history;
    snap.pos = _pos;
    return Status::success();
}

Status Qwen4SequenceState::restore_snapshot(compute::CommandList &cmd,
                                            const Qwen4StateSnapshot &snap) noexcept {
    if (!snap.allocated) {
        return err_invalid_state("state snapshot not allocated", "snapshot");
    }
    if (snap.gdn_recurrent_backup.size() != _gdn_recurrent.size() ||
        snap.gdn_conv_ring_backup.size() != _gdn_conv_ring.size() ||
        snap.ple_conv_ring_backup.size() != _ple_conv_ring.size()) {
        return err_invalid_state("state snapshot buffers have foreign sizes", "snapshot");
    }
    if (snap.pos != snap.qsa_snapshot.kv_len) {
        return err_invalid_state("state snapshot pos disagrees with the QSA kv_len",
                                 "snapshot");
    }
    cmd << _gdn_recurrent.copy_from(snap.gdn_recurrent_backup)
        << _gdn_conv_ring.copy_from(snap.gdn_conv_ring_backup)
        << _ple_conv_ring.copy_from(snap.ple_conv_ring_backup);
    if (auto s = _qsa->restore_snapshot(cmd, snap.qsa_snapshot); !s.ok()) { return s; }
    _ple_token_history = snap.ple_token_history;
    _pos = snap.pos;
    return Status::success();
}

compute::BufferView<float> Qwen4SequenceState::gdn_recurrent_view(
    uint32_t gdn_layer) const noexcept {
    const auto w = static_cast<size_t>(gdn_state_width());
    return _gdn_recurrent.view(static_cast<size_t>(gdn_layer) * w, w);
}
compute::BufferView<float> Qwen4SequenceState::gdn_conv_ring_view(
    uint32_t gdn_layer) const noexcept {
    const auto w = static_cast<size_t>(gdn_conv_ring_width());
    return _gdn_conv_ring.view(static_cast<size_t>(gdn_layer) * w, w);
}

uint64_t Qwen4SequenceState::gdn_state_bytes() const noexcept {
    return (_gdn_recurrent.size() + _gdn_conv_ring.size()) * sizeof(float);
}
uint64_t Qwen4SequenceState::ple_state_bytes() const noexcept {
    return (_ple_conv_ring.size() + _ple_conv_ring_scratch.size()) * sizeof(float);
}

}// namespace luisa::qwen4
