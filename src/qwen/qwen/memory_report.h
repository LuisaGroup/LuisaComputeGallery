#pragma once
// Qwen3.5-4B shared engine layer -- memory accounting report (host-only).
//
// opt_plan/10-memory-optimization.md: every gate of the memory work is a
// NUMBER (host allocation count, device allocation count, padding, slack,
// bytes that took each upload path). This header is the single struct those
// numbers travel in, so a measurement can never be reported from a private
// counter that the next refactor silently drops.
//
// Rules:
//  - Host-only: no DSL types are required here (device numbers are plain
//    integers filled by whoever owns the arena).
//  - Zero means "not measured" (device-free test, feature not built), never
//    "measured as zero", except where a zero is the real answer (slack).
//  - One Info-level block, printed by example_qwen --memory-report and appended
//    as CSV columns by qwen_benchmark_append_csv.

#include <cstdint>

#include <luisa/core/stl/string.h>

namespace luisa::qwen {

struct QwenMemoryReport {
    // ---- host ------------------------------------------------------------
    uint64_t host_arena_used{0};
    uint64_t host_arena_capacity{0};
    uint64_t host_arena_slabs{0};
    uint64_t host_arena_allocations{0};
    uint64_t host_arena_peak{0};
    uint64_t host_default_blob_bytes{0};
    uint64_t host_fixed_blob_bytes{0};
    uint64_t host_transient_peak{0};
    // The documented <=64 B per-step scalar bounce of the decode/prefill id
    // staging (qwen/weights.h "what counts as an upload"). Counted so the
    // "100 % of the payload went through dstorage" gate is falsifiable.
    uint64_t host_bounce_bytes{0};

    // ---- device ----------------------------------------------------------
    uint32_t device_page_bytes{0};
    uint64_t weight_arena_bytes{0};
    uint64_t weight_requested_bytes{0};
    uint64_t weight_padding_bytes{0};
    uint64_t weight_slack_bytes{0};
    uint64_t weight_slabs{0};
    uint64_t workspace_arena_bytes{0};
    uint64_t state_arena_bytes{0};
    uint64_t mtp_arena_bytes{0};
    uint64_t kv_virtual_bytes{0};
    uint64_t kv_committed_bytes{0};
    uint64_t kv_heap_slots{0};
    uint64_t kv_spare_heaps{0};
    uint64_t total_device_allocations{0};
    uint64_t device_bytes{0};

    // ---- upload path split (qwen/ds_upload) ------------------------------
    uint64_t upload_direct_from_file_bytes{0};
    uint64_t upload_pinned_from_host_bytes{0};
    uint64_t upload_sidecar_bytes{0};
};

// ONE Info-level multi-line block (never per-field logging: the values are only
// meaningful together and a benchmark log has to stay greppable).
void qwen_log_memory_report(const QwenMemoryReport &report) noexcept;

}// namespace luisa::qwen
