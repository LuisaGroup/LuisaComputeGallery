// Qwen4-35B-A3B engine layer -- expert device directory implementation
// (PR-6A, Plan 01 section 10). See qwen4_expert_directory.h.

#include "inference/qwen4/qwen4_expert_directory.h"

#include <luisa/runtime/rhi/command.h>

namespace luisa::qwen4
{

namespace
{

[[nodiscard]] Status dir_error(StatusCode code, luisa::string message, luisa::string detail = {}) noexcept
{
    return Status::error(code, std::move(message), std::move(detail));
}

// Checked `base + offset < limit` style arithmetic (overflow -> false).
[[nodiscard]] bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept
{
    if (a > UINT64_MAX - b) { return false; }
    out = a + b;
    return true;
}

}// namespace

Status Qwen4ExpertDirectory::validate_address_table(luisa::span<const uint64_t> addresses,
                                                    uint64_t blob_bytes) noexcept
{
    if (addresses.empty())
    {
        return dir_error(StatusCode::invalid_argument, "expert directory address table is empty", "addresses");
    }
    if (blob_bytes == 0u)
    {
        return dir_error(StatusCode::invalid_argument, "expert directory blob size is zero", "blob_bytes");
    }
    for (size_t i = 0u; i < addresses.size(); ++i)
    {
        const uint64_t addr = addresses[i];
        if (addr == 0u)
        {
            return dir_error(StatusCode::internal_error,
                             luisa::format("expert directory address table slot {} is zero", i),
                             "addresses");
        }
        uint64_t end = 0u;
        if (!checked_add_u64(addr, blob_bytes, end))
        {
            return dir_error(StatusCode::internal_error,
                             luisa::format("expert directory address table slot {} overflows", i),
                             "addresses");
        }
    }
    return Status::success();
}

Result<Qwen4ExpertDirectory::Ptr> Qwen4ExpertDirectory::build(
    compute::Device &device, compute::Stream &stream, const Qwen4WeightStore &store
) noexcept
{
    using R = Result<Ptr>;
    const auto &g = store.geometry();
    const uint32_t layers = g.num_layers;
    const uint32_t experts = g.moe_num_experts;
    const bool has_mtp = store.has_mtp();
    const uint64_t trunk_slots64 = static_cast<uint64_t>(layers) * experts;
    const uint64_t total_slots64 = trunk_slots64 + (has_mtp ? experts : 0u);
    if (layers == 0u || experts == 0u || total_slots64 > UINT32_MAX)
    {
        return R::failure(dir_error(StatusCode::invalid_argument, "invalid expert directory geometry", "geometry"));
    }
    const uint32_t total_slots = static_cast<uint32_t>(total_slots64);
    const auto &layout = store.expert_layout();
    if (layout.total_bytes == 0u || layout.total_bytes > SIZE_MAX)
    {
        return R::failure(dir_error(StatusCode::invalid_argument, "expert directory requires a nonzero blob layout", "expert_layout"));
    }
    // Gather one stable virtual view per slot (no residency force, no LRU).
    luisa::vector<compute::BufferView<uint32_t>> views(static_cast<size_t>(total_slots));
    luisa::vector<uint64_t> addresses;
    const bool is_cuda = luisa::string_view{device.backend_name()} == "cuda";
    if (is_cuda) { luisa::vector_resize(addresses, static_cast<size_t>(total_slots)); }
    const auto fill = [&](uint32_t layer, bool is_mtp, uint32_t expert_id, uint32_t slot) -> Status {
        auto vv = store.expert_virtual_view(layer, is_mtp, expert_id);
        if (!vv.ok()) { return std::move(vv.status); }
        if (vv.value->byte_size != layout.total_bytes ||
            vv.value->view.size() != static_cast<size_t>(layout.total_bytes / sizeof(uint32_t)))
        {
            return dir_error(StatusCode::internal_error,
                             luisa::format("expert blob size {} does not match the layout {}", vv.value->byte_size, layout.total_bytes),
                             "expert_virtual_view");
        }
        views[slot] = vv.value->view;
        if (is_cuda) { addresses[slot] = vv.value->device_address; }
        return Status::success();
    };
    for (uint32_t layer = 0u; layer < layers; ++layer)
    {
        for (uint32_t e = 0u; e < experts; ++e)
        {
            if (auto s = fill(layer, false, e, layer * experts + e); !s.ok()) { return R::failure(std::move(s)); }
        }
    }
    if (has_mtp)
    {
        for (uint32_t e = 0u; e < experts; ++e)
        {
            if (auto s = fill(0u, true, e, static_cast<uint32_t>(trunk_slots64) + e); !s.ok())
            {
                return R::failure(std::move(s));
            }
        }
    }
    return build_from_blobs(device, stream, layout.total_bytes, layers, experts, has_mtp,
                            luisa::span<const compute::BufferView<uint32_t>>{views},
                            luisa::span<const uint64_t>{addresses});
}

Result<Qwen4ExpertDirectory::Ptr> Qwen4ExpertDirectory::build_from_blobs(
    compute::Device &device, compute::Stream &stream, uint64_t blob_bytes,
    uint32_t num_layers, uint32_t experts_per_layer, bool has_mtp,
    luisa::span<const compute::BufferView<uint32_t>> blob_views,
    luisa::span<const uint64_t> cuda_addresses
) noexcept
{
    using R = Result<Ptr>;
    if (num_layers == 0u || experts_per_layer == 0u)
    {
        return R::failure(dir_error(StatusCode::invalid_argument, "expert directory requires a nonzero layer/expert geometry", "geometry"));
    }
    const uint64_t trunk_slots64 = static_cast<uint64_t>(num_layers) * experts_per_layer;
    const uint64_t total_slots64 = trunk_slots64 + (has_mtp ? experts_per_layer : 0u);
    if (total_slots64 > UINT32_MAX)
    {
        return R::failure(dir_error(StatusCode::invalid_argument, "expert directory slot count exceeds uint32", "geometry"));
    }
    const uint32_t total_slots = static_cast<uint32_t>(total_slots64);
    const uint32_t trunk_slots = static_cast<uint32_t>(trunk_slots64);
    if (blob_bytes == 0u || blob_bytes % sizeof(uint32_t) != 0u)
    {
        return R::failure(dir_error(StatusCode::invalid_argument, "expert directory requires a nonzero word-aligned blob layout", "blob_bytes"));
    }
    if (blob_views.size() != static_cast<size_t>(total_slots))
    {
        return R::failure(dir_error(StatusCode::invalid_argument,
                                    luisa::format("expert directory expects {} blob views, got {}", total_slots, blob_views.size()),
                                    "blob_views"));
    }
    const size_t expected_words = static_cast<size_t>(blob_bytes / sizeof(uint32_t));
    for (size_t i = 0u; i < blob_views.size(); ++i)
    {
        if (!static_cast<bool>(blob_views[i]) || blob_views[i].size() != expected_words)
        {
            return R::failure(dir_error(StatusCode::invalid_argument,
                                        luisa::format("expert directory blob view {} does not cover the layout", i),
                                        "blob_views"));
        }
    }
    const bool is_cuda = luisa::string_view{device.backend_name()} == "cuda";
    if (is_cuda)
    {
        if (cuda_addresses.size() != static_cast<size_t>(total_slots))
        {
            return R::failure(dir_error(StatusCode::invalid_argument,
                                        luisa::format("expert directory expects {} CUDA addresses, got {}", total_slots, cuda_addresses.size()),
                                        "cuda_addresses"));
        }
        if (auto s = validate_address_table(cuda_addresses, blob_bytes); !s.ok())
        {
            return R::failure(std::move(s));
        }
    }

    Ptr dir{new (luisa::allocate_with_allocator<Qwen4ExpertDirectory>()) Qwen4ExpertDirectory{}};
    dir->_slot_count = total_slots;
    dir->_trunk_slots = trunk_slots;
    dir->_experts_per_layer = experts_per_layer;
    dir->_has_mtp = has_mtp;
    dir->_entries.resize(static_cast<size_t>(total_slots));

    // One bindless slot per complete expert blob. The bindless array is
    // created BEFORE any slot lookup: an oversized slot count fails closed here
    // (the backend asserts its heap capacity at create_bindless_array).
    dir->_bindless = device.create_bindless_array(static_cast<size_t>(total_slots));
    if (!dir->_bindless)
    {
        return R::failure(dir_error(StatusCode::unsupported, "device failed to create the expert bindless directory", "create_bindless_array"));
    }
    for (uint32_t slot = 0u; slot < total_slots; ++slot)
    {
        // One bindless slot points at the WHOLE expert blob. Qwen4ExpertLayout
        // offsets address the gate/up/down/scales sub-regions in-kernel.
        dir->_bindless.emplace_on_update(slot, blob_views[slot]);
        Qwen4ExpertDirectoryEntry e;
        e.layer = slot < trunk_slots ? slot / experts_per_layer : 0u;
        e.expert_id = slot < trunk_slots ? slot % experts_per_layer : slot - trunk_slots;
        e.flags = 1u | (slot >= trunk_slots ? 2u : 0u);
        e.device_address = is_cuda ? cuda_addresses[slot] : 0u;
        dir->_entries[slot] = e;
    }
    // Upload the CUDA raw address table (device buffer + host copy) BEFORE the
    // bindless update so both complete before the directory is exposed.
    if (is_cuda)
    {
        luisa::vector_resize(dir->_host_addresses, static_cast<size_t>(total_slots));
        for (uint32_t slot = 0u; slot < total_slots; ++slot) { dir->_host_addresses[slot] = cuda_addresses[slot]; }
        dir->_address_table = device.create_buffer<uint64_t>(static_cast<size_t>(total_slots));
        if (!dir->_address_table)
        {
            return R::failure(dir_error(StatusCode::out_of_memory, "expert directory address table allocation failed", "address_table"));
        }
        dir->_tracked_bytes = static_cast<uint64_t>(total_slots) * sizeof(uint64_t);
        stream << dir->_address_table.view().copy_from(luisa::span<const uint64_t>{dir->_host_addresses});
    }
    // Submit and synchronize the single initial bindless update BEFORE exposing
    // the directory: every later dispatch / graph capture observes a clean
    // bindless array, and no bindless update is ever recorded into a captured
    // command list.
    stream << dir->_bindless.update() << compute::synchronize();
    if (dir->_bindless.dirty())
    {
        return R::failure(dir_error(StatusCode::internal_error, "expert directory bindless array is still dirty after update", "bindless"));
    }
    return R::success(std::move(dir));
}

}// namespace luisa::qwen4