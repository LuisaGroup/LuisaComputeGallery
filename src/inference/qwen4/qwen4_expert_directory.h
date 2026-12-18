#pragma once
// Qwen4-35B-A3B engine layer -- expert device directory (Plan 01 section 10,
// README section 5.2). Namespace luisa::qwen4.
//
// The directory is a Qwen4-owned, READ-ONLY device registry of every routed
// expert blob:
//
//  * one compute::BindlessArray slot per (layer, expert) plus the optional MTP
//    channel. Each slot refers to the WHOLE expert blob (a stable virtual
//    word view obtained from ReadOnlyBufferManager::get_virtual_word_view), so
//    Qwen4ExpertLayout supplies the gate/up/down/scales offsets in-kernel;
//  * on CUDA additionally one raw device-address table (uint64 words, same
//    slot order) for the NVRTC realization. Entries are built from the
//    manager's native device base plus the blob byte offset with checked
//    64-bit arithmetic; a zero base fails the whole build closed.
//
// The directory NEVER grants residency. A slot's address is valid only while
// the expert is resident (Persistent) or while an acquired ExpertWaveGuard
// covers it (Offload); the host R1/R2 admission decision remains mandatory
// (README section 5.1). Because the address-producing fields are stable for
// the whole schedule lifetime (dense arenas never move; sparse virtual arenas
// keep their reserved address range across map/unmap/remap) the directory is
// written ONCE after schedule and never refreshed during eviction.
//
// No bindless update is ever recorded into a captured command list: build()
// submits one BindlessArray::update() on the caller's stream and synchronizes
// before returning, so every later dispatch (or graph capture) sees a clean
// bindless array.
//
// Library code never throws and never uses RTTI; ordinary failures are Status.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_weights.h"
#include "inference/common/read_only_buffer_manager.h"

namespace luisa::qwen4
{

// One directory slot: a whole expert blob (virtual view + layout offsets).
// The bindless slot and the CUDA raw-address entry share the slot number:
//   slot(layer, is_mtp, expert_id) = is_mtp ? trunk_slots + expert_id
//                                           : layer * experts_per_layer + expert_id
struct Qwen4ExpertDirectoryEntry {
    uint64_t device_address{0u}; // CUDA: blob first-byte address (0 otherwise)
    uint32_t layer{0u};
    uint32_t expert_id{0u};
    uint32_t flags{0u}; // bit0: valid entry; bit1: is_mtp
};

class Qwen4ExpertDirectory
{
public:
    struct Deleter {
        void operator()(Qwen4ExpertDirectory *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4ExpertDirectory, Deleter>;

    // Build the directory from an already-scheduled store.
    //  * Iterates every (layer, expert) and the optional MTP channel, resolves
    //    each expert's stable virtual word view, validates its byte size
    //    against the layout, one bindless slot per blob.
    //  * On CUDA also fills the raw address table (checked base + offset,
    //    rejects zero bases).
    //  * Submits the single BindlessArray::update() and synchronizes BEFORE
    //    returning, so the directory is safe to expose to dispatches and graph
    //    capture.
    // Fail closed: the slot count must fit the device bindless heap capacity;
    // any missing / short / misaligned blob or zero CUDA address fails the
    // build without partially exposing a directory.
    [[nodiscard]] static Result<Ptr> build(compute::Device &device, compute::Stream &stream,
                                           const Qwen4WeightStore &store) noexcept;
    // Explicit-blob construction (used by build() and by operator-level tests):
    // `blob_views` has one whole-blob word view per slot in directory slot
    // order, each exactly blob_bytes long. On CUDA `cuda_addresses` must hold
    // one nonzero device address per slot (validated by
    // validate_address_table()); on other backends it is ignored.
    [[nodiscard]] static Result<Ptr> build_from_blobs(
        compute::Device &device, compute::Stream &stream, uint64_t blob_bytes,
        uint32_t num_layers, uint32_t experts_per_layer, bool has_mtp,
        luisa::span<const compute::BufferView<uint32_t>> blob_views,
        luisa::span<const uint64_t> cuda_addresses) noexcept;
    ~Qwen4ExpertDirectory() noexcept = default;
    Qwen4ExpertDirectory(const Qwen4ExpertDirectory &) = delete;
    Qwen4ExpertDirectory &operator=(const Qwen4ExpertDirectory &) = delete;

    // Total slots = num_layers * experts_per_layer + (has_mtp ? experts_per_layer : 0).
    [[nodiscard]] uint32_t slot_count() const noexcept { return _slot_count; }
    [[nodiscard]] uint32_t trunk_slot_count() const noexcept { return _trunk_slots; }
    [[nodiscard]] uint32_t experts_per_layer() const noexcept { return _experts_per_layer; }
    [[nodiscard]] bool has_mtp() const noexcept { return _has_mtp; }
    [[nodiscard]] bool has_cuda_address_table() const noexcept { return static_cast<bool>(_address_table); }
    // Slot index of one expert.
    [[nodiscard]] uint32_t slot_of(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept {
        return is_mtp ? _trunk_slots + expert_id : layer * _experts_per_layer + expert_id;
    }
    // The bindless array bound by the grouped MoE kernels (its slot order is
    // the directory's). Valid after build().
    [[nodiscard]] const compute::BindlessArray &bindless() const noexcept { return _bindless; }
    // CUDA-only raw address table: uint64 words [slot_count()], same slot order
    // as bindless(). Every entry is the blob's first-byte device address (the
    // layout offsets are added in-kernel). Empty on DX / VK.
    [[nodiscard]] compute::BufferView<uint64_t> address_table() const noexcept { return _address_table.view(); }
    // Host-side copy of the address table (diagnostics / tests); empty on
    // backends without the CUDA address contract.
    [[nodiscard]] const luisa::vector<uint64_t> &host_address_table() const noexcept { return _host_addresses; }
    // Host-side slot metadata (one entry per slot).
    [[nodiscard]] const luisa::vector<Qwen4ExpertDirectoryEntry> &entries() const noexcept { return _entries; }

    // Fail-closed validation of the raw CUDA address table (invalid / zero
    // addresses and 64-bit checked offset arithmetic). Exposed for host unit
    // tests; build() runs the same checks per slot.
    [[nodiscard]] static Status validate_address_table(luisa::span<const uint64_t> addresses,
                                                       uint64_t blob_bytes) noexcept;

    // Remote-memory accounting: bytes of this directory's device storage
    // (bindless array's internal footprint is backend-owned and not exposed, so
    // the tracked figure is the CUDA address table bytes; documented in
    // Qwen4Engine::memory_snapshot()).
    [[nodiscard]] uint64_t tracked_device_bytes() const noexcept { return _tracked_bytes; }

private:
    Qwen4ExpertDirectory() noexcept = default;

    compute::BindlessArray _bindless{};
    compute::Buffer<uint64_t> _address_table{};
    luisa::vector<uint64_t> _host_addresses{};
    luisa::vector<Qwen4ExpertDirectoryEntry> _entries{};
    uint32_t _slot_count{0u};
    uint32_t _trunk_slots{0u};
    uint32_t _experts_per_layer{0u};
    bool _has_mtp{false};
    uint64_t _tracked_bytes{0u};
};

}// namespace luisa::qwen4