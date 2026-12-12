#pragma once
// Qwen4-35B-A3B engine layer -- QSA (Qwen Sparse Attention) cache (Plan 03A
// section 2.4B, with the transactional rollback contract of Plan 04 section 3.2).
//
// One Qwen4QsaCache owns the complete indexer + main-KV state of `layer_count`
// QSA layers (10 for the trunk, 1 for the MTP draft layer):
//
//  * Main KV cache: a luisa::qwen::QwenKvCacheAllocator sparse virtual buffer
//    with layer_count K regions and layer_count V regions
//    (values_per_token = geometry.qsa_kv_dim() = qsa_kv_heads * qsa_head_dim).
//    The default dtype is f32 + position_major (the MVP exactness reference);
//    bf16 + blocked64 and fp8_e4m3 + blocked64 are equally supported (the
//    allocator owns the fp8 per-(kv_head, 64-position block) scale arrays).
//
//  * Compressed index-key cache: ONE dense device buffer
//    compressed_k[layer_count][max_blocks][qsa_idx_head_dim] FP32 with
//    max_blocks = max(1, max_context / qsa_block_size). Entry b of a layer is
//    the mean-pooled, (1+w)-RMSNormed, group-start-RoPEd key of complete
//    4-token block b (see qwen4_dsl_ops ref_qwen4_qsa_compress_groups).
//
//  * Incomplete-group raw tail: ONE dense device buffer
//    raw_k_tail[layer_count][qsa_block_size - 1][qsa_idx_head_dim] FP32 holding
//    the up to 3 un-normalized, un-rotated raw index keys of the currently
//    incomplete 4-token group, plus the host bookkeeping scalars
//    kv_len / compressed_blocks / tail_len / group_start_pos
//    (compressed_blocks = kv_len / block_size, tail_len = kv_len % block_size,
//    group_start_pos = compressed_blocks * block_size -- all derived from
//    kv_len, kept explicit in the snapshot for a self-describing restore).
//
// Transactional snapshot & restore (Plan 04 section 3.2): capture_snapshot
// records a device-to-device copy of raw_k_tail into the snapshot's backup
// buffer and copies the host scalars; restore_snapshot records the D2D restore
// and reinstates the host scalars. The main KV rows and compressed_k blocks at
// positions >= the restored kv_len are NEVER read after a restore (the logical
// length bounds every consumer) and are overwritten by the replay, so they
// need no backup -- exactly the inventory of Plan 04 section 3.2.
//
// Lifetime: the cache retains Device/Stream handles; every stream operation
// must use the creation stream (the QwenKvCacheAllocator contract). Library
// code never throws and never uses RTTI; ordinary failures are Status values.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/common/kv_cache_allocator.h"

namespace luisa::qwen4 {

// ---------------------------------------------------------------------------
// Transactional QSA snapshot (Plan 04 section 3.2). Owns the device backup of
// raw_k_tail plus the host scalar inventory. allocate_snapshot() sizes it;
// capture_snapshot()/restore_snapshot() move data. Movable, non-copyable.
// ---------------------------------------------------------------------------
struct Qwen4QsaSnapshot {
    compute::Buffer<float> raw_k_tail_backup{};// [layer_count, block_size-1, idx_head_dim]
    uint32_t kv_len{0};
    uint32_t compressed_blocks{0};
    uint32_t tail_len{0};
    uint32_t group_start_pos{0};
    uint64_t device_bytes{0};
    bool allocated{false};
};

class Qwen4QsaCache {
public:
    struct Deleter {
        void operator()(Qwen4QsaCache *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Qwen4QsaCache, Deleter>;

    // Validate the geometry, create the sparse main-KV allocator
    // (values_per_token = g.qsa_kv_dim(), kv_heads = g.qsa_kv_heads, the
    // native layout of `kv_dtype`), and allocate the dense compressed_k and
    // raw_k_tail buffers. raw_k_tail starts zeroed; compressed_k is written
    // before it is ever read (the logical block count bounds every read).
    // Fails closed: invalid_argument for an unusable geometry, unsupported /
    // out_of_memory propagated from the allocator or the buffer allocations.
    [[nodiscard]] static Result<Ptr> create(
        compute::Device &device, compute::Stream &stream, const Qwen4Geometry &geometry,
        uint32_t layer_count, uint32_t max_context,
        luisa::qwen::QwenKvDType kv_dtype = luisa::qwen::QwenKvDType::f32,
        uint64_t page_bytes_hint = 0u) noexcept;
    ~Qwen4QsaCache() noexcept = default;
    Qwen4QsaCache(const Qwen4QsaCache &) = delete;
    Qwen4QsaCache &operator=(const Qwen4QsaCache &) = delete;
    Qwen4QsaCache(Qwen4QsaCache &&) = delete;
    Qwen4QsaCache &operator=(Qwen4QsaCache &&) = delete;

    // ---- device views (all FP32 views; packed dtypes bit-cast in-kernel) ----
    // Main KV region of one QSA layer (the allocator's page-aligned views; a
    // captured view stays valid across growth and reset).
    [[nodiscard]] compute::BufferView<float> k_view(uint32_t qsa_layer) const noexcept;
    [[nodiscard]] compute::BufferView<float> v_view(uint32_t qsa_layer) const noexcept;
    // Packed word views (bf16/fp8 blocked64 addressing); identical memory.
    [[nodiscard]] compute::BufferView<uint32_t> k_word_view(uint32_t qsa_layer) const noexcept;
    [[nodiscard]] compute::BufferView<uint32_t> v_word_view(uint32_t qsa_layer) const noexcept;
    // fp8_e4m3 only: dense per-(kv_head, 64-position block) scale arrays.
    [[nodiscard]] compute::BufferView<float> k_scale_view(uint32_t qsa_layer) const noexcept;
    [[nodiscard]] compute::BufferView<float> v_scale_view(uint32_t qsa_layer) const noexcept;
    // Compressed index keys of one layer: [max_blocks, qsa_idx_head_dim] FP32.
    [[nodiscard]] compute::BufferView<float> compressed_k_view(uint32_t qsa_layer) const noexcept;
    // Incomplete-group raw tail of one layer: [block_size-1, qsa_idx_head_dim].
    [[nodiscard]] compute::BufferView<float> raw_k_tail_view(uint32_t qsa_layer) const noexcept;

    // ---- capacity / bookkeeping ---------------------------------------------
    // Commit main-KV residency for `total_tokens` context positions (forwards
    // to the allocator; the compressed/tail buffers are fully allocated at
    // create). tokens <= kv_len() is a no-op inside the allocator.
    [[nodiscard]] Status ensure_capacity(compute::Stream &stream, uint32_t total_tokens) noexcept;
    // Commit `added_tokens` logical tokens (called AFTER the appends and the
    // group compression of those tokens were recorded). Pure host bookkeeping:
    // kv_len += added; the compressed/tail counters derive from kv_len.
    // Fails closed (invalid_argument) when the result would exceed
    // max_context().
    [[nodiscard]] Status advance(uint32_t added_tokens) noexcept;
    // New-session reset: drains the stream, unmaps the main-KV residency,
    // zeroes raw_k_tail and returns the bookkeeping to kv_len == 0.
    [[nodiscard]] Status reset(compute::Stream &stream) noexcept;

    // ---- transactional snapshot & restore (Plan 04 section 3.2) -------------
    // Allocate the snapshot's raw_k_tail backup buffer. Idempotent: an already
    // allocated snapshot of the right size is kept.
    [[nodiscard]] Status allocate_snapshot(compute::Device &device,
                                           Qwen4QsaSnapshot &snap) const noexcept;
    // Record the D2D copy raw_k_tail -> snap.raw_k_tail_backup into `cmd` and
    // copy the host scalars. The caller submits `cmd` on the cache stream;
    // the host scalars describe the state AFTER all previously recorded work.
    [[nodiscard]] Status capture_snapshot(compute::CommandList &cmd,
                                          Qwen4QsaSnapshot &snap) const noexcept;
    // Record the D2D restore snap.raw_k_tail_backup -> raw_k_tail into `cmd`
    // and reinstate the host scalars (kv_len, compressed_blocks, tail_len,
    // group_start_pos). Main-KV rows and compressed blocks past the restored
    // kv_len are dead (never read) and are overwritten by the replay.
    [[nodiscard]] Status restore_snapshot(compute::CommandList &cmd,
                                          const Qwen4QsaSnapshot &snap) noexcept;

    // ---- accessors ------------------------------------------------------------
    [[nodiscard]] uint32_t kv_len() const noexcept { return _kv_len; }
    [[nodiscard]] uint32_t compressed_blocks() const noexcept {
        return _kv_len / _block_size;
    }
    [[nodiscard]] uint32_t tail_len() const noexcept { return _kv_len % _block_size; }
    [[nodiscard]] uint32_t group_start_pos() const noexcept {
        return _kv_len - (_kv_len % _block_size);
    }
    [[nodiscard]] uint32_t max_context() const noexcept { return _max_context; }
    [[nodiscard]] uint32_t max_blocks() const noexcept { return _max_blocks; }
    [[nodiscard]] uint32_t layer_count() const noexcept { return _layer_count; }
    [[nodiscard]] uint32_t block_size() const noexcept { return _block_size; }
    [[nodiscard]] uint32_t idx_head_dim() const noexcept { return _idx_head_dim; }
    [[nodiscard]] luisa::qwen::QwenKvDType kv_dtype() const noexcept { return _kv.kv_dtype(); }
    [[nodiscard]] luisa::qwen::QwenKvLayout kv_layout() const noexcept { return _kv.kv_layout(); }
    [[nodiscard]] const Qwen4Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] const luisa::qwen::QwenKvCacheAllocator &kv_allocator() const noexcept {
        return _kv;
    }
    // Bytes physically resident in the main-KV sparse cache right now.
    [[nodiscard]] uint64_t kv_committed_bytes() const noexcept { return _kv.committed_bytes(); }
    // Dense indexer bytes (compressed_k + raw_k_tail), fully allocated.
    [[nodiscard]] uint64_t indexer_cache_bytes() const noexcept;

private:
    Qwen4QsaCache() noexcept = default;

    Qwen4Geometry _geometry{};
    luisa::qwen::QwenKvCacheAllocator _kv{};
    compute::Buffer<float> _compressed_k{};// [L, max_blocks, idx_head_dim]
    compute::Buffer<float> _raw_k_tail{};  // [L, block_size-1, idx_head_dim]
    luisa::vector<float> _tail_zero{};     // host zero image for reset()
    uint32_t _layer_count{0};
    uint32_t _max_context{0};
    uint32_t _max_blocks{0};
    uint32_t _block_size{0};
    uint32_t _idx_head_dim{0};
    uint32_t _kv_len{0};
};

}// namespace luisa::qwen4
