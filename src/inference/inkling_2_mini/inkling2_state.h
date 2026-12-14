#pragma once
// Inkling-2-Mini -- per-sequence recurrent state.
//
// The looped schedule owns 48 virtual cache slots (16 in the mock presets):
// eight of them are full-attention layers with a LINEAR cache indexed by the
// absolute position, the rest are sliding-window layers served by a chunk-safe
// RING of min(max_context, align_up_64(window + max_prefill_chunk)) positions,
// so a whole prefill chunk can be appended before attention reads it back.
// Every virtual slot additionally owns four independent shortconv4 history rings
// (k_conv, v_conv, attn_post_conv, ffn_post_conv) packed into one dense buffer.
//
// All state is FP32: the storage decision of the KV cache (f32 vs bf16/blocked64)
// is deliberately left at f32 here, because the Inkling-2 attention kernel reads
// the cache directly with the zero-sink online softmax and a narrow KV dtype was
// not validated on this path. This is reported by the engine info, never hidden.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/inkling_2_mini/inkling2_common.h"

namespace luisa::inkling2
{

class Inkling2SequenceState
{
public:
    struct Deleter
    {
        void operator()(Inkling2SequenceState *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Inkling2SequenceState, Deleter>;

    [[nodiscard]] static Result<Ptr> create(compute::Device &device, const Inkling2Geometry &geometry,
                                            uint32_t max_context,
                                            uint32_t max_prefill_chunk) noexcept;
    ~Inkling2SequenceState() noexcept = default;
    Inkling2SequenceState(const Inkling2SequenceState &) = delete;
    Inkling2SequenceState &operator=(const Inkling2SequenceState &) = delete;

    // Zero every KV slot and every shortconv4 history ring.
    [[nodiscard]] Status reset(compute::Stream &stream) noexcept;

    [[nodiscard]] uint32_t max_context() const noexcept { return _max_context; }
    [[nodiscard]] uint32_t max_prefill_chunk() const noexcept { return _max_prefill_chunk; }
    [[nodiscard]] uint32_t swa_capacity() const noexcept { return _swa_capacity; }
    [[nodiscard]] uint32_t full_slot_count() const noexcept { return _full_slot_count; }

    // Index of the virtual slot inside the full-attention / SWA cache buffers.
    [[nodiscard]] uint32_t full_slot_index(uint32_t il) const noexcept;
    [[nodiscard]] uint32_t swa_slot_index(uint32_t il) const noexcept;
    // Slot-local K/V regions of one virtual slot (already offset into the cache).
    [[nodiscard]] compute::BufferView<float> k_view(uint32_t il) const noexcept;
    [[nodiscard]] compute::BufferView<float> v_view(uint32_t il) const noexcept;
    // One virtual slot's shortconv4 history: [conv_history_length, conv_channels].
    [[nodiscard]] compute::BufferView<float> conv_history_view(uint32_t il) const noexcept;

    [[nodiscard]] uint64_t full_kv_bytes() const noexcept { return _full_kv_bytes; }
    [[nodiscard]] uint64_t swa_kv_bytes() const noexcept { return _swa_kv_bytes; }
    [[nodiscard]] uint64_t kv_bytes() const noexcept { return _kv_bytes; }
    [[nodiscard]] uint64_t conv_bytes() const noexcept { return _conv_bytes; }
    [[nodiscard]] uint64_t total_bytes() const noexcept { return _kv_bytes + _conv_bytes; }

private:
    Inkling2SequenceState() noexcept = default;

    Inkling2Geometry _geometry{};
    uint32_t _max_context{0u};
    uint32_t _max_prefill_chunk{0u};
    uint32_t _swa_capacity{0u};
    uint32_t _full_slot_count{0u};
    uint64_t _full_kv_bytes{0u};
    uint64_t _swa_kv_bytes{0u};
    uint64_t _kv_bytes{0u};
    uint64_t _conv_bytes{0u};
    compute::Buffer<float> _k_full{};
    compute::Buffer<float> _v_full{};
    compute::Buffer<float> _k_swa{};
    compute::Buffer<float> _v_swa{};
    compute::Buffer<float> _conv_history{};
    // il -> index inside the full / SWA cache (UINT32_MAX when not applicable).
    luisa::vector<uint32_t> _full_index{};
    luisa::vector<uint32_t> _swa_index{};
};

}// namespace luisa::inkling2
