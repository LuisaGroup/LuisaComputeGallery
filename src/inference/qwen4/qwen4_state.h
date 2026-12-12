#pragma once
// Qwen4-35B-A3B engine layer -- unified per-sequence mutable state (Plan 03A,
// with the transactional rollback inventory of Plan 04 section 3.2).
//
// One Qwen4SequenceState owns EVERYTHING a trunk forward pass mutates for one
// sequence:
//
//  * GDN state (geometry.num_gdn_layers() layers):
//      - gdn_recurrent  [num_gdn, gdn_v_heads, gdn_head_dim, gdn_head_dim] FP32
//        delta-rule state, key-first [k][v], zero-initialized on reset().
//      - gdn_conv_ring  [num_gdn, gdn_conv_kernel - 1, gdn_qkv_dim] FP32
//        history of the last 3 pre-conv QKV samples, zero-initialized on
//        reset().
//  * QSA state: one Qwen4QsaCache for geometry.num_qsa_layers() trunk layers
//    (main KV + compressed index keys + incomplete-group raw tail).
//  * PLE state (geometry.ple_layer):
//      - ple_conv_ring / ple_conv_ring_scratch
//        [(ple_conv_kernel - 1) * ple_conv_dilation, stream_width] FP32
//        (9 samples of the dilation-3 conv4 history), zero-initialized on
//        reset(); the scratch is the ping-pong target of
//        ple_dilated_conv4_silu_add.
//      - ple_token_history: the host 16-byte 2-token n-gram predecessor
//        history, reset to qwen4_ple_initial_history() on reset().
//  * Logical position pos (== the trunk QSA cache kv_len).
//
// Transactional snapshot & restore (Plan 04 section 3.2): the snapshot is
// allocated ONLY when the state was created with enable_mtp == true (Rule 3:
// zero snapshot bytes when MTP is off -- allocate_snapshot fails closed
// otherwise). capture_snapshot records D2D copies of gdn_recurrent,
// gdn_conv_ring, the QSA raw tail and ple_conv_ring plus the host scalars
// (ple_token_history, pos, QSA bookkeeping); restore_snapshot records the D2D
// restores and reinstates every host scalar. Main-KV rows and compressed
// index blocks past the restored position are dead and replay-overwritten, so
// they carry no backup (exactly the Plan 04 inventory).
//
// Library code never throws and never uses RTTI; ordinary failures are Status.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_ngram.h"
#include "inference/qwen4/qwen4_qsa_cache.h"

namespace luisa::qwen4 {

// ---------------------------------------------------------------------------
// Transactional whole-state snapshot (Plan 04 section 3.2). Owns the device
// backups; the host scalars ride along by value. Movable, non-copyable.
// ---------------------------------------------------------------------------
struct Qwen4StateSnapshot {
    compute::Buffer<float> gdn_recurrent_backup{}; // [num_gdn * v_heads * D * D]
    compute::Buffer<float> gdn_conv_ring_backup{}; // [num_gdn * (K-1) * QKV]
    Qwen4QsaSnapshot qsa_snapshot{};
    compute::Buffer<float> ple_conv_ring_backup{}; // [(K-1)*dilation * C*H]
    Qwen4PleTokenHistory ple_token_history{};
    uint32_t pos{0};
    uint64_t device_bytes{0};
    bool allocated{false};
};

class Qwen4SequenceState {
public:
    struct Deleter {
        void operator()(Qwen4SequenceState *p) const noexcept {
            luisa::delete_with_allocator(p);
        }
    };
    using Ptr = luisa::unique_ptr<Qwen4SequenceState, Deleter>;

    struct Config {
        uint32_t max_context{0};// required: [1, geometry.max_context_native]
        luisa::qwen::QwenKvDType kv_dtype{luisa::qwen::QwenKvDType::f32};
        uint64_t page_bytes_hint{0};
        // Rule 3: snapshot buffers exist only when MTP is enabled.
        bool enable_mtp{false};
    };

    // Allocate every state buffer (zeroed) and the trunk QSA cache. Fails
    // closed on an unusable geometry/budget (invalid_argument /
    // out_of_memory / unsupported propagated from the QSA cache).
    [[nodiscard]] static Result<Ptr> create(compute::Device &device, compute::Stream &stream,
                                            const Qwen4Geometry &geometry,
                                            const Config &config) noexcept;
    ~Qwen4SequenceState() noexcept = default;
    Qwen4SequenceState(const Qwen4SequenceState &) = delete;
    Qwen4SequenceState &operator=(const Qwen4SequenceState &) = delete;
    Qwen4SequenceState(Qwen4SequenceState &&) = delete;
    Qwen4SequenceState &operator=(Qwen4SequenceState &&) = delete;

    // New-session reset: zero every device state buffer, reset the QSA cache,
    // restore the PLE EOS predecessor history and set pos = 0. The stream is
    // synchronized before returning, so the zero images are complete.
    [[nodiscard]] Status reset(compute::Stream &stream) noexcept;

    // Commit `added_tokens` logical tokens: pos += added and the trunk QSA
    // cache advances with the same count (the two can never drift apart).
    [[nodiscard]] Status advance(uint32_t added_tokens) noexcept;

    // ---- transactional snapshot & restore (MTP only) -------------------------
    // Fails closed (invalid_argument) when the state was created with
    // enable_mtp == false. Idempotent for a correctly sized snapshot.
    [[nodiscard]] Status allocate_snapshot(compute::Device &device,
                                           Qwen4StateSnapshot &snap) const noexcept;
    [[nodiscard]] Status capture_snapshot(compute::CommandList &cmd,
                                          Qwen4StateSnapshot &snap) noexcept;
    [[nodiscard]] Status restore_snapshot(compute::CommandList &cmd,
                                          const Qwen4StateSnapshot &snap) noexcept;

    // ---- device views ---------------------------------------------------------
    // GDN state of one GDN layer (0-based GDN index, not the trunk layer id).
    [[nodiscard]] compute::BufferView<float> gdn_recurrent_view(uint32_t gdn_layer) const noexcept;
    [[nodiscard]] compute::BufferView<float> gdn_conv_ring_view(uint32_t gdn_layer) const noexcept;
    [[nodiscard]] compute::BufferView<float> ple_conv_ring_view() const noexcept {
        return _ple_conv_ring.view();
    }
    [[nodiscard]] compute::BufferView<float> ple_conv_ring_scratch_view() const noexcept {
        return _ple_conv_ring_scratch.view();
    }
    [[nodiscard]] Qwen4QsaCache &qsa() noexcept { return *_qsa; }
    [[nodiscard]] const Qwen4QsaCache &qsa() const noexcept { return *_qsa; }

    // ---- host state -----------------------------------------------------------
    [[nodiscard]] uint32_t pos() const noexcept { return _pos; }
    [[nodiscard]] const Qwen4PleTokenHistory &ple_token_history() const noexcept {
        return _ple_token_history;
    }
    // The engine updates the predecessor history after resolving a batch
    // (qwen4_ple_resolve_triples / the PLE provider both produce it).
    void set_ple_token_history(const Qwen4PleTokenHistory &history) noexcept {
        _ple_token_history = history;
    }

    // ---- configuration --------------------------------------------------------
    [[nodiscard]] const Qwen4Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] uint32_t max_context() const noexcept { return _max_context; }
    [[nodiscard]] bool mtp_enabled() const noexcept { return _enable_mtp; }
    [[nodiscard]] uint32_t gdn_state_width() const noexcept {
        return _geometry.gdn_v_heads * _geometry.gdn_head_dim * _geometry.gdn_head_dim;
    }
    [[nodiscard]] uint32_t gdn_conv_ring_width() const noexcept {
        return (_geometry.gdn_conv_kernel - 1u) * _geometry.gdn_qkv_dim();
    }
    [[nodiscard]] uint32_t ple_conv_ring_width() const noexcept {
        return (_geometry.ple_conv_kernel - 1u) * _geometry.ple_conv_dilation *
               _geometry.stream_width();
    }

    // ---- memory accounting (Plan 05 Qwen4MemSnapshot) -------------------------
    [[nodiscard]] uint64_t gdn_state_bytes() const noexcept;
    [[nodiscard]] uint64_t ple_state_bytes() const noexcept;
    [[nodiscard]] uint64_t qsa_kv_committed_bytes() const noexcept {
        return _qsa->kv_committed_bytes();
    }
    [[nodiscard]] uint64_t qsa_indexer_bytes() const noexcept {
        return _qsa->indexer_cache_bytes();
    }
    // Device bytes owned by a snapshot (0 for an unallocated one).
    [[nodiscard]] static uint64_t snapshot_bytes(const Qwen4StateSnapshot &snap) noexcept {
        return snap.device_bytes;
    }

private:
    Qwen4SequenceState() noexcept = default;

    Qwen4Geometry _geometry{};
    uint32_t _max_context{0};
    bool _enable_mtp{false};
    uint32_t _pos{0};
    Qwen4PleTokenHistory _ple_token_history{};
    compute::Buffer<float> _gdn_recurrent{};
    compute::Buffer<float> _gdn_conv_ring{};
    Qwen4QsaCache::Ptr _qsa{};
    compute::Buffer<float> _ple_conv_ring{};
    compute::Buffer<float> _ple_conv_ring_scratch{};
    // Zero-fill shader (compiled once at create) for reset().
    compute::Shader1D<compute::Buffer<float>, uint32_t> _zero_fill{};
};

}// namespace luisa::qwen4
