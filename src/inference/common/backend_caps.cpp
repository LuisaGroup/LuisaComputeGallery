// Qwen3.5-4B backend capability probe. See qwen/caps.h for the contract.
//
// Everything here reads already-cached backend state (no device work is issued
// except the one-element sparse-buffer probe the KV allocator also performs).
// Every field answers "is the fast path actually available on THIS device?",
// because the alternative -- inferring it from the backend name -- is how an
// accelerator silently never engages.

#include "inference/common/backend_caps.h"

#include <algorithm>

#include <luisa/backends/ext/cuda/cuda_graph_ext.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/backends/ext/cuda/cuda_pdl_ext.h>
#include <luisa/backends/ext/vk_extension_ext.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/device_memory_info.h>
#include <luisa/runtime/sparse_buffer.h>

#include "inference/common/kv_cache_allocator.h"

namespace luisa::inference {

namespace {

// Capability values are reported in 32-bit fields; a driver limit above 4 GiB
// saturates instead of wrapping (no consumer compares against such a value).
[[nodiscard]] uint32_t saturate_u32(uint64_t value) noexcept {
    return static_cast<uint32_t>(std::min<uint64_t>(value, 0xFFFFFFFFull));
}

// Append one caveat without dropping the previous ones.
void add_note(luisa::string &notes, luisa::string_view note) noexcept {
    if (!notes.empty()) { notes += "; "; }
    notes += note;
}

// Parse a decimal answer of device.query() into a u64. The pinned backends
// answer numeric properties as plain decimal text and an unknown property as an
// empty string, so "empty" and "not a number" both yield false instead of 0
// being mistaken for a measured value.
[[nodiscard]] bool query_u64(compute::Device &device, luisa::string_view key,
                             uint64_t &out) noexcept {
    const auto answer = luisa::string{device.query(key)};
    if (answer.empty()) { return false; }
    uint64_t value = 0u;
    for (auto c : answer) {
        if (c < '0' || c > '9') { return false; }
        if (value > (UINT64_MAX - static_cast<uint64_t>(c - '0')) / 10u) { return false; }
        value = value * 10u + static_cast<uint64_t>(c - '0');
    }
    out = value;
    return true;
}

}// namespace

bool qwen_query_device_memory(compute::Device &device,
                              uint64_t &total_bytes,
                              uint64_t &free_bytes) noexcept {
    total_bytes = 0u;
    free_bytes = 0u;
    if (!device) { return false; }
    const auto backend = luisa::string_view{device.backend_name()};
    if (backend == "cuda") {
        (void)query_u64(device, "total_memory", total_bytes);
        (void)query_u64(device, "free_memory", free_bytes);
        if (total_bytes > 0u && free_bytes > total_bytes) {
            free_bytes = total_bytes;
        }
        return total_bytes > 0u || free_bytes > 0u;
    }
    if (backend == "dx" || backend == "vk" || backend == "vulkan") {
        const auto encoded = luisa::string{device.query(compute::DeviceMemoryInfo::query_name)};
        if (const auto info = compute::DeviceMemoryInfo::decode(encoded); info.has_value()) {
            if (info->total_bytes.has_value()) {
                total_bytes = *info->total_bytes;
            }
            const bool has_budget_headroom =
                info->local_budget_bytes.has_value() && info->local_usage_bytes.has_value();
            const uint64_t budget_headroom =
                has_budget_headroom && *info->local_budget_bytes > *info->local_usage_bytes
                    ? (*info->local_budget_bytes - *info->local_usage_bytes)
                    : 0u;
            if (info->free_bytes.has_value()) {
                // Vulkan VK_EXT_memory_budget reports device-local heap headroom;
                // on Windows DXGI also reports the per-process WDDM budget, so
                // clamp to the tighter of the two when both are present.
                free_bytes = has_budget_headroom
                                 ? std::min(*info->free_bytes, budget_headroom)
                                 : *info->free_bytes;
            } else if (has_budget_headroom) {
                // DX12 reports DedicatedVideoMemory + DXGI per-process local
                // budget/usage; budget - usage is the live local headroom.
                free_bytes = budget_headroom;
            }
            if (total_bytes > 0u && free_bytes > total_bytes) {
                free_bytes = total_bytes;
            }
            return total_bytes > 0u || free_bytes > 0u;
        }
    }
    return false;
}

QwenBackendCaps qwen_probe_backend_caps(compute::Device &device) noexcept {
    QwenBackendCaps caps;
    if (!device) {
        // Host-only call site (device-free unit test, or a failed create). Every
        // field stays false/0, which IS the "unknown" answer the callers gate on.
        caps.notes = "no device: all capabilities unknown (false/0)";
        return caps;
    }
    caps.backend_name = luisa::string{device.backend_name()};
    caps.warp_size = static_cast<uint32_t>(device.compute_warp_size());
    caps.max_shared_memory_bytes = saturate_u32(device.compute_max_shared_memory_size());
    caps.memory_granularity_bytes = saturate_u32(device.memory_granularity());

    // ------------------------------------------------------------------
    // Architecture identity, L2 size, clusters, VK allocation count.
    //
    // Every one of these is recorded through a REAL query/extension API or
    // explicitly reported as unavailable. The pinned LuisaCompute implements
    // exactly these DeviceInterface::query() keys:
    //   cuda (cuda_device.cpp:1586-1634): device_name, shader_bfloat16,
    //       total_memory, free_memory, multi_processor_count
    //       (multi_processor_count is added by
    //       patches/luisa-cuda-multiprocessor-query.patch: a real
    //       cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) answer
    //       in decimal text, empty on driver failure and without a warning)
    //   dx   (LCDevice.cpp:1002-1026):    device_name,
    //       dx_cluster_acceleration_structure, buffer_device_address,
    //       shader_bfloat16
    //   vk   (device.cpp:3354-3411):      shader_untyped_pointers,
    //       opacity_micromap*, vk_cluster_acceleration_structure,
    //       shader_device_clock, buffer_device_address, motion_blur,
    //       shader_int64, shader_bfloat16,
    //       timeline_semaphore_max_value_difference
    // and an UNKNOWN key logs "Unknown device property '...'" on CUDA and DX.
    // There is therefore no key for a CUDA architecture/toolkit version, none
    // for the L2 size, none for thread-block clusters / cluster launch control,
    // no SM count on DX/VK, and no VK maxMemoryAllocationCount (the value lives
    // in the VK backend's VkPhysicalDeviceProperties and in neither
    // VulkanExtensionStatusExt nor any query). Probing an invented key would emit
    // a warning and return nothing, so those fields stay 0/false and the notes
    // say exactly why: a reader must never conclude "the hardware lacks it" from
    // them.
    // ------------------------------------------------------------------
    if (qwen_query_device_memory(device, caps.total_memory_bytes, caps.free_memory_bytes)) {
        if (luisa::string_view{caps.backend_name} == "cuda") {
            if (caps.total_memory_bytes > 0u) {
                add_note(caps.notes,
                         "total_memory is the one tier signal the CUDA query exposes");
            }
            if (caps.free_memory_bytes > 0u) {
                add_note(caps.notes,
                         "free_memory is a live cuMemGetInfo-backed query used by the "
                         "Inkling-2 16 GiB VRAM budget");
            }
        } else {
            add_note(caps.notes,
                     "total_memory_bytes and free_memory_bytes come from "
                     "DeviceMemoryInfo (memory_info.v1: DXGI/VK_EXT_memory_budget)");
        }
    }
    {
        // Nothing here can be answered on any pinned backend; say it once.
        add_note(caps.notes,
                 "cuda_arch/cuda_toolkit_version, l2_cache_bytes and cluster_launch/"
                 "cluster_launch_control have no query or extension in the pinned "
                 "LuisaCompute; 0/false means 'not queryable', never 'the device lacks it'");
    }

    // Sparse-buffer support and the mapping granularity. This is the same probe
    // QwenKvCacheAllocator::create() performs; doing it here as well keeps the
    // capability record honest even when nobody creates an engine allocator
    // (example_qwen, benchmark harnesses). Failure is a normal answer here: the
    // allocator fails closed on its own.
    //
    // EXCEPT on the CPU `fallback` backend, which is the one case where the probe
    // is not a recoverable failure but a crash: FallbackDevice::
    // create_sparse_buffer() returns an invalid SparseBufferCreationInfo whose
    // element_stride is 0, and the SparseBuffer<T> constructor computes
    // total_size_bytes / element_stride, i.e. a hard integer divide-by-zero in
    // release builds. There is nothing to probe, so the answer is recorded
    // directly: the KV allocator selects its dense host-memory implementation on
    // this backend BY NAME (QwenKvCacheAllocator::create).
    if (luisa::string_view{caps.backend_name} == "fallback") {
        caps.sparse_buffer = false;
        caps.sparse_tile_bytes = 0u;
        add_note(caps.notes,
                 "fallback backend has no sparse-buffer support: KV allocator uses "
                 "dense host-memory buffers");
    } else {
        auto probe = device.create_sparse_buffer<float>(1u);
        if (probe) {
            caps.sparse_buffer = true;
            caps.sparse_tile_bytes = saturate_u32(probe.tile_size_bytes());
        } else {
            add_note(caps.notes,
                     "no sparse-buffer support: the KV allocator will fail closed");
        }
        probe = compute::SparseBuffer<float>{};
    }

    // CUDA graph. device.extension<T>() returns nullptr when the running
    // backend does not implement the extension, so this single check is also the
    // "wrong backend" answer -- do not parse the backend name for it.
    if (auto *graph = device.extension<compute::CudaGraphExt>()) {
        caps.cuda_graph = true;
        const auto gpu = graph->capabilities();
        caps.cuda_graph_conditional_nodes = gpu.conditional_nodes;
        caps.cuda_graph_device_launch = gpu.device_launch;
        caps.cuda_graph_programmatic_edges = gpu.programmatic_edges;
        if (!gpu.conditional_nodes) {
            // Replay is otherwise still available; only the whole-step loop
            // shape that needs a conditional node is unavailable.
            add_note(caps.notes,
                     "CUDA graph without conditional nodes: dynamic replay loops "
                     "must stay host-driven");
        }
    }

    // Programmatic dependent launch. pdl_supported() is false on any device
    // below sm_90, and opt_plan/04 requires the PDL path to be SKIPPED and
    // logged in that case, never asserted.
    if (auto *pdl = device.extension<compute::CUDAPdlStreamExt>()) {
        caps.pdl = pdl->pdl_supported();
    }

    // cp.async: a static property of the backend implementation (see caps.h).
    caps.async_copy_native = luisa::string_view{caps.backend_name} == "cuda";
    // Vulkan optional-extension negotiation. Gate on the Vulkan backend so
    // non-Vulkan backends (CUDA/DX) do not emit an "Unknown device extension"
    // warning on every probe while keeping every field false/0 fail-closed.
    if (const auto bn = luisa::string_view{caps.backend_name}; bn == "vk" || bn == "vulkan") {
        if (auto *vk_status = device.extension<compute::VulkanExtensionStatusExt>()) {
            caps.vk_max_memory_allocation_count =
                vk_status->capability_status().max_memory_allocation_count;
            // "enabled" (the extension is on the logical device, so a split-barrier
            // kernel compiles and runs) vs "active" (a compiled shader already declared
            // SPV_EXT_split_barrier). Phase 9c LCV-3 needs the first answer to decide
            // whether the split path may be attempted at all.
            caps.split_barrier_enabled =
                vk_status->is_enabled("VK_EXT_shader_split_barrier");
            caps.split_barrier = vk_status->is_active("VK_EXT_shader_split_barrier");
            // VK_KHR_cooperative_matrix and VK_NV_cooperative_vector are negotiated
            // inside the Vulkan backend (it picks KHR -> NV2 -> NV, and requires the
            // Vulkan memory model + replicated composites for vectors), OUTSIDE the
            // optional-extension registry. They are therefore read through
            // VulkanExtensionStatusExt::cooperative_status(), which reports the
            // recorded negotiation instead of the registry's "unknown name" answer
            // (phase 9c LCV-1; before that patch these two fields were always false
            // on a device that had both extensions enabled).
            const auto cooperative = vk_status->cooperative_status();
            caps.cooperative_vector = cooperative.vector_enabled;
            caps.cooperative_vector_fp32_config = cooperative.vector_fp32_config;
            caps.cooperative_vector_usable =
                cooperative.vector_enabled && cooperative.vector_fp32_config;
            caps.cooperative_vector_config_count = cooperative.vector_config_count;
            caps.cooperative_matrix = cooperative.matrix_enabled;
            caps.cooperative_matrix_extension = cooperative.matrix_extension;
            // ---- Vulkan matrix cores (plan P0-2) -------------------------------
            // Same record, three more answers: the integer dot product feature the
            // DP4A GEMM needs, and the two cooperative-matrix configurations a prefill
            // GEMM can be built from. `vk_coopmat_bf16` is the CONJUNCTION the kernel
            // has to read (extension + BF16 component type + the queried shape), not
            // the extension bit alone.
            caps.vk_integer_dot_product = cooperative.integer_dot_product_enabled;
            caps.vk_coopmat_enabled =
                cooperative.matrix_enabled && cooperative.matrix_config_count != 0u;
            caps.vk_coopmat_config_count = cooperative.matrix_config_count;
            caps.vk_coopmat_bf16 =
                cooperative.matrix_enabled && cooperative.matrix_bf16_supported &&
                cooperative.bfloat16_coopmat_enabled;
            caps.vk_coopmat_fp16 = cooperative.matrix_enabled && cooperative.matrix_fp16_supported;
            // INT8 cooperative matrix additionally needs shaderInt8 for the int8_t
            // operand type; the backend reports the queried configuration but not that
            // feature bit, so it is read as "the shape exists" and the kernel
            // compilation is the final gate (fail closed at create time).
            caps.vk_coopmat_int8 = cooperative.matrix_enabled &&
                                   cooperative.matrix_int8_supported;
            caps.vk_coopmat_bf16_m = cooperative.matrix_bf16_m;
            caps.vk_coopmat_bf16_n = cooperative.matrix_bf16_n;
            caps.vk_coopmat_bf16_k = cooperative.matrix_bf16_k;
            caps.vk_coopmat_int8_m = cooperative.matrix_int8_m;
            caps.vk_coopmat_int8_n = cooperative.matrix_int8_n;
            caps.vk_coopmat_int8_k = cooperative.matrix_int8_k;
            if (cooperative.vector_enabled && !cooperative.vector_fp32_config) {
                add_note(caps.notes,
                         "VK_NV_cooperative_vector is ENABLED but the driver enumerates no "
                         "FLOAT32/FLOAT32/FLOAT32/FLOAT32 transpose=false configuration, which is "
                         "the only one the SPIR-V codegen can emit: the extension is negotiated, "
                         "not usable (cooperative_vector_usable=false)");
            }
            if (cooperative.vector_physical_support && !cooperative.vector_enabled) {
                add_note(caps.notes,
                         "VK_NV_cooperative_vector is supported by the device but was not "
                         "enabled: SPV_NV_cooperative_vector needs vulkanMemoryModel + "
                         "vulkanMemoryModelDeviceScope and SPV_EXT_replicated_composites");
            }
            if (!caps.cooperative_matrix) {
                add_note(caps.notes,
                         "no cooperative-matrix extension was enabled on this device "
                         "(no qwen kernel emits one either way)");
            }
            if (caps.cooperative_matrix && !caps.vk_coopmat_enabled) {
                add_note(caps.notes,
                         "VK_KHR_cooperative_matrix is enabled but the driver enumerates no "
                         "configuration: no cooperative-matrix kernel can be built");
            }
            if (caps.cooperative_matrix && !caps.vk_coopmat_bf16) {
                add_note(caps.notes,
                         "no usable 16x16x16 BF16 cooperative-matrix configuration "
                         "(matrix_bf16_supported && shaderBFloat16CooperativeMatrix): the BF16 "
                         "prefill GEMM keeps the DP4A / DSL MT path");
            }
            if (!caps.vk_integer_dot_product) {
                add_note(caps.notes,
                         "VK_KHR_shader_integer_dot_product is not enabled: dsl::dot4x8 and the "
                         "DP4A prefill GEMM fall back to the portable bitfield sequence");
            }
            if (!caps.split_barrier_enabled) {
                add_note(caps.notes,
                         "VK_EXT_shader_split_barrier is not enabled on this device: a "
                         "split-barrier kernel cannot compile, stage boundaries keep the full "
                         "sync_block() path");
            }
        }
    }
    // Parallelism: ask CUDA for its real SM count; DX and VK implement no
    // "multi_processor_count" key (probing it on DX logs a warning), so record
    // 0 / "unqueryable" directly without guessing.
    {
        uint64_t sm = 0u;
        if (luisa::string_view{caps.backend_name} == "cuda" &&
            query_u64(device, "multi_processor_count", sm) && sm != 0u) {
            caps.sm_count = saturate_u32(sm);
            caps.sm_count_source = "device_query:multi_processor_count";
        } else {
            caps.sm_count = 0u;
            caps.sm_count_source = "unqueryable";
            add_note(caps.notes,
                     "this backend exposes no SM-count query "
                     "(DeviceInterface::query(\"multi_processor_count\")): sm_count is 0 "
                     "(unqueryable), so blocks/SM is reported as unavailable and the "
                     "split-KV bound uses its documented default instead of a guess");
        }
    }

    // ------------------------------------------------------------------
    // DirectStorage + pinned host memory (plan 01 section 3.2).
    //
    // Both answers come from the runtime itself: query_dstorage_capabilities()
    // reports exactly what the backend negotiated, and extension<PinnedMemoryExt>()
    // is non-null only when that backend implements the pinned ring. Nothing here
    // is inferred from the backend name, so an upload-only or GDS-less backend
    // keeps the transfer code on the stream-copy route.
    {
        const auto ds = device.query_dstorage_capabilities();
        caps.dstorage_upload = ds.supports_upload;
        caps.dstorage_download = ds.supports_download;
        caps.dstorage_upload_hardware_direct_io = ds.upload_hardware_direct_io;
        caps.dstorage_download_hardware_direct_io = ds.download_hardware_direct_io;
        caps.dstorage_host_allocation = ds.supports_host_allocation;
        caps.dstorage_zero_copy_host_download = ds.supports_zero_copy_host_download;
        caps.dstorage_external_host_download = ds.supports_external_host_download;
        caps.dstorage_device_registration = ds.supports_device_registration;
        caps.dstorage_gpu_decompression = ds.gpu_decompression;
        caps.dstorage_upload_file_offset_alignment = ds.upload_file_offset_alignment;
        caps.dstorage_download_file_offset_alignment = ds.download_file_offset_alignment;
        caps.dstorage_download_file_size_alignment = ds.download_file_size_alignment;
        caps.dstorage_download_device_offset_alignment = ds.download_device_offset_alignment;
        caps.dstorage_supported_compressions = ds.supported_compressions;
        if (!caps.dstorage_upload && !caps.dstorage_download) {
            add_note(caps.notes,
                     "this backend reports no DirectStorage stream direction: bulk weight "
                     "transfers stay on sliced BufferView::copy_from and nothing is "
                     "silently upgraded");
        }
        caps.pinned_memory_ext = device.extension<compute::PinnedMemoryExt>() != nullptr;
        if (!caps.pinned_memory_ext) {
            add_note(caps.notes,
                     "no PinnedMemoryExt: the low-latency decode download ring is "
                     "unavailable and callers must use the ordinary readback path");
        }
    }

    return caps;
}

void qwen_fill_kv_page_caps(QwenBackendCaps &caps,
                            const QwenKvCacheAllocator &kv) noexcept {
    caps.kv_page_bytes = kv.page_size_bytes();
    caps.kv_tiles_per_page = kv.tiles_per_page();
    caps.kv_pages_per_region = kv.pages_per_region();
    caps.kv_heap_slots = kv.heap_slot_count();
    caps.kv_elements_per_word = kv.elements_per_word();
    caps.kv_region_words = kv.region_words();
    caps.kv_payload_bytes = kv.payload_bytes();
    caps.kv_min_commit_pages = kv.min_commit_pages();
}

void qwen_log_backend_caps(const QwenBackendCaps &caps) noexcept {
    // An unavailable value is printed as the word "unknown" / "n/a" instead of a
    // bare 0, because a 0 in a benchmark log reads as a measured zero.
    const auto u32_or = [](uint32_t value) {
        return value == 0u ? luisa::string{"unknown"} : luisa::format("{}", value);
    };
    const auto u64_or = [](uint64_t value) {
        return value == 0ull ? luisa::string{"unknown"} : luisa::format("{}", value);
    };
    LUISA_INFO("Qwen backend caps:\n"
               "  device: backend '{}', warp {}, max shared {} B, memory granularity {} B, "
               "total memory {} B, free memory {} B\n"
               "  architecture: cuda arch '{}', cuda toolkit {}, L2 {} B, "
               "cluster launch {}, cluster launch control {} (0/false = not queryable)\n"
                 "  parallelism: sm count {}, source '{}' (0 = unqueryable, never a guess)\n"
               "  sparse: supported {}, tile {} B -> kv page {} B, {} tiles/page, "
               "{} pages/region, {} heap slots, vk maxMemoryAllocationCount {} "
               "(0 = unqueryable, the allocator keeps its 4096 hint)\n"
               "  cuda graph: available {}, conditional nodes {}, device launch {}, "
               "programmatic edges {}\n"
               "  accelerators: pdl {}, native async copy {}, split barrier used {} (enabled {}), "
               "cooperative vector {} (fp32 config {}, usable {}, {} configs), "
               "cooperative matrix {} (extension '{}', enabled never emitted)\n"
               "  vk matrix cores: integer dot product {}, coopmat enabled {} ({} configs), "
               "bf16 {} ({}x{}x{}), fp16 {}, int8 {} ({}x{}x{})\n"
               "  direct storage: upload {} (hw direct io {}, file offset align {}, "
               "compressions {:#x}), download {} (hw direct io {}, file offset align {}, "
               "size align {}, device offset align {}), host allocation {}, "
               "zero-copy host {}, external host {}, device registration {}, "
               "gpu decompression {}\n"
                 "  pinned memory ext: {}\n"
               "  notes: {}",
               caps.backend_name, caps.warp_size, caps.max_shared_memory_bytes,
               caps.memory_granularity_bytes, u64_or(caps.total_memory_bytes),
               u64_or(caps.free_memory_bytes),
               caps.cuda_arch.empty() ? luisa::string_view{"unknown"} : luisa::string_view{caps.cuda_arch},
               u32_or(caps.cuda_toolkit_version), u32_or(caps.l2_cache_bytes),
               caps.cluster_launch, caps.cluster_launch_control,
                 u32_or(caps.sm_count),
                 caps.sm_count_source.empty() ? luisa::string_view{"unqueryable"}
                                              : luisa::string_view{caps.sm_count_source},
               caps.sparse_buffer, caps.sparse_tile_bytes,
               caps.kv_page_bytes, caps.kv_tiles_per_page, caps.kv_pages_per_region,
               caps.kv_heap_slots, u32_or(caps.vk_max_memory_allocation_count),
               caps.cuda_graph, caps.cuda_graph_conditional_nodes,
               caps.cuda_graph_device_launch, caps.cuda_graph_programmatic_edges, caps.pdl,
               caps.async_copy_native, caps.split_barrier, caps.split_barrier_enabled,
                 caps.cooperative_vector,
               caps.cooperative_vector_fp32_config, caps.cooperative_vector_usable,
               caps.cooperative_vector_config_count, caps.cooperative_matrix,
               caps.cooperative_matrix_extension.empty()
                   ? luisa::string_view{"none"}
                   : luisa::string_view{caps.cooperative_matrix_extension},
               caps.vk_integer_dot_product, caps.vk_coopmat_enabled,
               u32_or(caps.vk_coopmat_config_count), caps.vk_coopmat_bf16,
               caps.vk_coopmat_bf16_m, caps.vk_coopmat_bf16_n, caps.vk_coopmat_bf16_k,
               caps.vk_coopmat_fp16, caps.vk_coopmat_int8, caps.vk_coopmat_int8_m,
               caps.vk_coopmat_int8_n, caps.vk_coopmat_int8_k,
               caps.dstorage_upload, caps.dstorage_upload_hardware_direct_io,
               caps.dstorage_upload_file_offset_alignment,
               caps.dstorage_supported_compressions,
               caps.dstorage_download, caps.dstorage_download_hardware_direct_io,
               caps.dstorage_download_file_offset_alignment,
               caps.dstorage_download_file_size_alignment,
               caps.dstorage_download_device_offset_alignment,
               caps.dstorage_host_allocation, caps.dstorage_zero_copy_host_download,
               caps.dstorage_external_host_download, caps.dstorage_device_registration,
               caps.dstorage_gpu_decompression, caps.pinned_memory_ext,
               caps.notes.empty() ? luisa::string_view{"none"} : luisa::string_view{caps.notes});
}

}// namespace luisa::inference
