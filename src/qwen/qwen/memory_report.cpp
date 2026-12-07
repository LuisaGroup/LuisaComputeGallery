// Qwen3.5-4B shared engine layer -- memory report logging.
// See qwen/memory_report.h for the contract.

#include "qwen/memory_report.h"

#include <luisa/core/logging.h>

namespace luisa::qwen {

namespace {

// Permille -> the report prints one decimal place, so a "0.3 %" waste is
// visible instead of rounding to "0 %".
[[nodiscard]] uint64_t permille_of(uint64_t part, uint64_t whole) noexcept {
    if (whole == 0u) { return 0u; }
    return (part * 1000ull) / whole;
}

}// namespace

void qwen_log_memory_report(const QwenMemoryReport &report) noexcept {
    const auto waste = report.weight_padding_bytes + report.weight_slack_bytes;
    const auto waste_permille = permille_of(waste, report.weight_requested_bytes);
    LUISA_INFO(
        "Qwen memory report:\n"
        "  host arena: used {} B, capacity {} B, slabs {}, allocations {}, peak {} B\n"
        "  host blobs: default {} B, fixed {} B, transient peak {} B, per-step bounce {} B\n"
        "  device page: {} B\n"
        "  weights: arena {} B / requested {} B, {}.{} % waste (padding {} B, slack {} B), {} slabs\n"
        "  workspace: {} B, GDN state {} B, MTP {} B\n"
        "  kv: virtual {} B, committed {} B, heap slots {}, spare heaps {}\n"
        "  total device allocations: {}, device bytes: {}\n"
        "  upload paths: direct-from-file {} B, pinned-from-host {} B, sidecar {} B",
        report.host_arena_used, report.host_arena_capacity,
        report.host_arena_slabs, report.host_arena_allocations, report.host_arena_peak,
        report.host_default_blob_bytes, report.host_fixed_blob_bytes,
        report.host_transient_peak, report.host_bounce_bytes,
        report.device_page_bytes,
        report.weight_arena_bytes, report.weight_requested_bytes,
        waste_permille / 10ull, waste_permille % 10ull,
        report.weight_padding_bytes, report.weight_slack_bytes, report.weight_slabs,
        report.workspace_arena_bytes, report.state_arena_bytes, report.mtp_arena_bytes,
        report.kv_virtual_bytes, report.kv_committed_bytes,
        report.kv_heap_slots, report.kv_spare_heaps,
        report.total_device_allocations, report.device_bytes,
        report.upload_direct_from_file_bytes,
        report.upload_pinned_from_host_bytes,
        report.upload_sidecar_bytes);
}

}// namespace luisa::qwen
