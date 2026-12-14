// Inkling-2-Mini -- per-sequence recurrent state implementation.
#include "inference/inkling_2_mini/inkling2_state.h"

#include "inference/inkling_2_mini/inkling2_dsl_ops.h"
#include "inference/inkling_2_mini/inkling2_reference.h"

namespace luisa::inkling2
{

namespace
{

[[nodiscard]] Status err_state(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

}// namespace

Result<Inkling2SequenceState::Ptr> Inkling2SequenceState::create(compute::Device &device,
                                                                const Inkling2Geometry &geometry,
                                                                uint32_t max_context,
                                                                uint32_t max_prefill_chunk) noexcept
{
    using R = Result<Ptr>;
    if (auto s = geometry.validate(); !s.ok())
    {
        return R::failure(s);
    }
    if (max_context == 0u || max_prefill_chunk == 0u || max_prefill_chunk > max_context)
    {
        return R::failure(err_state(StatusCode::invalid_argument,
                                    "max_context / max_prefill_chunk are invalid",
                                    std::to_string(max_context).c_str()));
    }
    // The partition is over VIRTUAL cache slots: the looped core layers appear
    // once per pass, so the number of full-attention virtual slots is larger than
    // the number of full-attention physical layers.
    uint32_t full_count = 0u;
    uint32_t swa_count = 0u;
    for (uint32_t il = 0u; il < geometry.num_virtual_layers(); ++il)
    {
        if (geometry.is_swa_virtual(il))
        {
            ++swa_count;
        }
        else
        {
            ++full_count;
        }
    }
    const uint32_t kv_dim = geometry.kv_dim();
    const uint32_t conv_length = geometry.conv_history_length();
    const uint32_t conv_channels = geometry.conv_channels();
    const uint32_t capacity = inkling2_swa_ring_capacity(geometry, max_context, max_prefill_chunk);
    if (capacity == 0u)
    {
        return R::failure(err_state(StatusCode::invalid_argument, "the SWA ring capacity is zero"));
    }
    Ptr state{new (luisa::allocate_with_allocator<Inkling2SequenceState>()) Inkling2SequenceState{}};
    state->_geometry = geometry;
    state->_max_context = max_context;
    state->_max_prefill_chunk = max_prefill_chunk;
    state->_swa_capacity = capacity;
    state->_full_slot_count = full_count;
    state->_full_index.assign(geometry.num_virtual_layers(), ~0u);
    state->_swa_index.assign(geometry.num_virtual_layers(), ~0u);
    uint32_t full_index = 0u;
    uint32_t swa_index = 0u;
    for (uint32_t il = 0u; il < geometry.num_virtual_layers(); ++il)
    {
        if (geometry.is_swa_virtual(il))
        {
            state->_swa_index[il] = swa_index++;
        }
        else
        {
            state->_full_index[il] = full_index++;
        }
    }
    if (full_index != full_count || swa_index != swa_count)
    {
        return R::failure(err_state(StatusCode::internal_error, "KV slot partition mismatch"));
    }
    const uint64_t full_elements = static_cast<uint64_t>(full_count) * max_context * kv_dim;
    const uint64_t swa_elements = static_cast<uint64_t>(swa_count) * capacity * kv_dim;
    const uint64_t conv_elements = static_cast<uint64_t>(geometry.num_virtual_layers()) *
                                   conv_length * conv_channels;
    if (full_elements == 0u || swa_elements == 0u || conv_elements == 0u)
    {
        return R::failure(err_state(StatusCode::internal_error, "empty recurrent state geometry"));
    }
    state->_k_full = device.create_buffer<float>(full_elements);
    state->_v_full = device.create_buffer<float>(full_elements);
    state->_k_swa = device.create_buffer<float>(swa_elements);
    state->_v_swa = device.create_buffer<float>(swa_elements);
    state->_conv_history = device.create_buffer<float>(conv_elements);
    state->_full_kv_bytes = full_elements * 2u * sizeof(float);
    state->_swa_kv_bytes = swa_elements * 2u * sizeof(float);
    state->_kv_bytes = state->_full_kv_bytes + state->_swa_kv_bytes;
    state->_conv_bytes = conv_elements * sizeof(float);
    return R::success(std::move(state));
}

Status Inkling2SequenceState::reset(compute::Stream &stream) noexcept
{
    // Zero every recurrent buffer in bounded chunks (reset is a rare operation, so
    // a host staging copy is preferred over another device shader).
    constexpr uint32_t chunk = 1u << 20u;
    luisa::vector<float> zeros(chunk, 0.0f);
    auto zero_buffer = [&](compute::BufferView<float> view) noexcept {
        const uint64_t total = view.size();
        compute::CommandList cmd;
        for (uint64_t offset = 0u; offset < total; offset += chunk)
        {
            const uint32_t count = static_cast<uint32_t>(
                total - offset < chunk ? total - offset : chunk);
            cmd << view.subview(offset, count)
                       .copy_from(luisa::span<const float>{zeros.data(), count});
        }
        stream << cmd.commit();
    };
    zero_buffer(_k_full.view());
    zero_buffer(_v_full.view());
    zero_buffer(_k_swa.view());
    zero_buffer(_v_swa.view());
    zero_buffer(_conv_history.view());
    stream << compute::synchronize();
    return Status::success();
}

uint32_t Inkling2SequenceState::full_slot_index(uint32_t il) const noexcept
{
    return il < _full_index.size() ? _full_index[il] : ~0u;
}

uint32_t Inkling2SequenceState::swa_slot_index(uint32_t il) const noexcept
{
    return il < _swa_index.size() ? _swa_index[il] : ~0u;
}

compute::BufferView<float> Inkling2SequenceState::k_view(uint32_t il) const noexcept
{
    const uint32_t kv_dim = _geometry.kv_dim();
    if (_geometry.is_swa_virtual(il))
    {
        const uint64_t offset = static_cast<uint64_t>(_swa_index[il]) * _swa_capacity * kv_dim;
        return _k_swa.view().subview(offset, static_cast<size_t>(_swa_capacity) * kv_dim);
    }
    const uint64_t offset = static_cast<uint64_t>(_full_index[il]) * _max_context * kv_dim;
    return _k_full.view().subview(offset, static_cast<size_t>(_max_context) * kv_dim);
}

compute::BufferView<float> Inkling2SequenceState::v_view(uint32_t il) const noexcept
{
    const uint32_t kv_dim = _geometry.kv_dim();
    if (_geometry.is_swa_virtual(il))
    {
        const uint64_t offset = static_cast<uint64_t>(_swa_index[il]) * _swa_capacity * kv_dim;
        return _v_swa.view().subview(offset, static_cast<size_t>(_swa_capacity) * kv_dim);
    }
    const uint64_t offset = static_cast<uint64_t>(_full_index[il]) * _max_context * kv_dim;
    return _v_full.view().subview(offset, static_cast<size_t>(_max_context) * kv_dim);
}

compute::BufferView<float> Inkling2SequenceState::conv_history_view(uint32_t il) const noexcept
{
    const uint64_t length = _geometry.conv_history_length();
    const uint64_t channels = _geometry.conv_channels();
    return _conv_history.view().subview(static_cast<uint64_t>(il) * length * channels,
                                        static_cast<size_t>(length * channels));
}

}// namespace luisa::inkling2
