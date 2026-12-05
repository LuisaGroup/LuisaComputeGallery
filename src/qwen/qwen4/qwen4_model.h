#pragma once
// Qwen4-35B-A3B engine layer -- checkpoint contract: two-file GGUF loading,
// the frozen tensor manifest, and strict fail-closed model validation (Plan 01
// sections 1.2/1.3).
// Host-only: no DSL/runtime device includes.
//
// GgufSplitSet opens a checkpoint from a primary path plus an optional --ple
// override:
//  - split.no/split.count metadata is honored: a 2-file split's file 1 derives
//    its "-00002-of-00002.gguf" sibling (FAIL CLOSED when missing) unless an
//    explicit --ple override is given (then split 2 is skipped cleanly);
//  - a single-file GGUF is accepted when it carries per_layer_token_embd.weight
//    itself or the override supplies it.
//
// Qwen4Model::load() freezes the Phase-0 manifest: EVERY required tensor's
// presence, GGUF-ne-order shape and dtype is validated fail-closed (mtp.*
// only when enable_mtp == true; unknown tensors are rejected unless they are
// vision.* and vision ignoring is allowed). Geometry comes from qwen4.*
// metadata written by the mock writer, or falls back to the canonical defaults
// when no qwen4.* keys exist at all.

#include <cstdint>
#include <utility>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "qwen4/qwen4_common.h"
#include "qwen/gguf.h"

namespace luisa::qwen4 {

// The GGUF name of the PLE/Engram table tensor (lives in split 2 or in the
// --ple override file).
inline constexpr luisa::string_view kQwen4PleTensorName = "per_layer_token_embd.weight";

// ---------------------------------------------------------------------------
// Two-file GGUF checkpoint set.
// ---------------------------------------------------------------------------
class GgufSplitSet {
public:
    // Open + cross-validate the split set. Never throws; every inconsistency
    // (missing sibling, wrong split numbering, missing table) is a Status.
    [[nodiscard]] static Result<GgufSplitSet> open(
        const luisa::filesystem::path &model_path,
        const luisa::filesystem::path &ple_override_path = {});
    GgufSplitSet() noexcept = default;
    GgufSplitSet(GgufSplitSet &&) noexcept = default;
    GgufSplitSet &operator=(GgufSplitSet &&) noexcept = default;
    GgufSplitSet(const GgufSplitSet &) = delete;
    GgufSplitSet &operator=(const GgufSplitSet &) = delete;

    [[nodiscard]] luisa::qwen::GgufReader &primary() noexcept { return *_primary; }
    [[nodiscard]] const luisa::qwen::GgufReader &primary() const noexcept { return *_primary; }
    // Reader owning per_layer_token_embd.weight (the override/split-2 reader,
    // or the primary reader for a single-file checkpoint).
    [[nodiscard]] luisa::qwen::GgufReader &ple_reader() noexcept { return *_ple_reader; }
    [[nodiscard]] const luisa::qwen::GgufReader &ple_reader() const noexcept { return *_ple_reader; }
    [[nodiscard]] bool ple_is_override() const noexcept { return _ple_is_override; }
    [[nodiscard]] const luisa::qwen::GgufTensorInfo *ple_tensor() const noexcept;
    // Search primary first, then the PLE reader. {nullptr, nullptr} when absent.
    [[nodiscard]] std::pair<luisa::qwen::GgufReader *, const luisa::qwen::GgufTensorInfo *>
    find_tensor(luisa::string_view name) noexcept;

private:
    luisa::unique_ptr<luisa::qwen::GgufReader, luisa::qwen::GgufReaderDeleter> _primary;
    luisa::unique_ptr<luisa::qwen::GgufReader, luisa::qwen::GgufReaderDeleter> _ple_owned;
    luisa::qwen::GgufReader *_ple_reader{nullptr};
    bool _ple_is_override{false};
};

// ---------------------------------------------------------------------------
// Tensor roles (the frozen persistent inventory, shared with Plans 02-04) and
// deterministic GGUF tensor names.
// ---------------------------------------------------------------------------
enum class Qwen4TensorRole : uint32_t {
    // Global (layer == kQwen4GlobalLayer).
    token_embd = 0,
    lm_head,
    final_hc_norm,
    final_hc_down,
    final_hc_up,
    // Per-layer hyper-connections.
    attn_hc_norm,
    attn_hc_down,
    attn_hc_up,
    attn_hc_inject,
    moe_hc_norm,
    moe_hc_down,
    moe_hc_up,
    moe_hc_inject,
    // PLE projections / norms / convolution (layer == geometry.ple_layer).
    ple_k_proj,
    ple_v_proj,
    ple_k_norm,
    ple_v_norm,
    ple_conv_norm,
    ple_conv_weight,
    // GDN layers.
    gdn_qkv_proj,
    gdn_z_proj,
    gdn_b_proj,
    gdn_a_proj,
    gdn_conv1d_weight,
    gdn_a_log,
    gdn_dt_bias,
    gdn_out_norm,
    gdn_out_proj,
    // QSA layers.
    qsa_q_gate_proj,
    qsa_k_proj,
    qsa_v_proj,
    qsa_q_norm,
    qsa_k_norm,
    qsa_o_proj,
    qsa_idx_proj,
    qsa_idx_q_norm,
    qsa_idx_k_norm,
    // MoE persistent (every layer).
    moe_router,
    moe_shared_gate_proj,
    moe_shared_up_proj,
    moe_shared_down_proj,
    moe_shared_expert_gate,
    // MTP (single extra layer, layer == kQwen4GlobalLayer).
    mtp_fc_hidden_norm,
    mtp_fc_emb_norm,
    mtp_fc_hidden,
    mtp_fc_embedding,
    mtp_attn_hc_norm,
    mtp_attn_hc_down,
    mtp_attn_hc_up,
    mtp_attn_hc_inject,
    mtp_qsa_q_gate_proj,
    mtp_qsa_k_proj,
    mtp_qsa_v_proj,
    mtp_qsa_q_norm,
    mtp_qsa_k_norm,
    mtp_qsa_o_proj,
    mtp_qsa_idx_proj,
    mtp_qsa_idx_q_norm,
    mtp_qsa_idx_k_norm,
    mtp_moe_hc_norm,
    mtp_moe_hc_down,
    mtp_moe_hc_up,
    mtp_moe_hc_inject,
    mtp_moe_router,
    mtp_moe_shared_gate_proj,
    mtp_moe_shared_up_proj,
    mtp_moe_shared_down_proj,
    mtp_moe_shared_expert_gate,
    mtp_final_hc_norm,
    mtp_final_hc_down,
    mtp_final_hc_up,
    count,
};

inline constexpr uint32_t kQwen4GlobalLayer = ~0u;

[[nodiscard]] luisa::string_view qwen4_tensor_role_name(Qwen4TensorRole role) noexcept;
// Deterministic GGUF tensor name of a persistent role. Per-layer roles use
// "blk.<layer>.<fragment>"; global roles a fixed name; MTP roles "mtp.<...>".
// Returns an empty string for an out-of-range role.
[[nodiscard]] luisa::string qwen4_persistent_tensor_name(Qwen4TensorRole role,
                                                         uint32_t layer = kQwen4GlobalLayer);
// Routed expert tensor name; `part` is "gate", "up" or "down" (anything else
// yields an empty string).
[[nodiscard]] luisa::string qwen4_routed_expert_tensor_name(uint32_t layer, bool is_mtp,
                                                            uint32_t expert_id,
                                                            luisa::string_view part);

// One required persistent tensor of the frozen manifest. `dims` is GGUF ne
// order (matrices {K, N}; the depthwise conv {kernel, channels}; 1-D {n}).
// rows/cols are the math shape (matrix [rows=N, cols=K]; 1-D cols == 1; the
// conv reports rows=channels, cols=kernel).
struct Qwen4RequiredTensor {
    Qwen4TensorRole role{Qwen4TensorRole::token_embd};
    uint32_t layer{kQwen4GlobalLayer};
    Qwen4TensorScope scope{Qwen4TensorScope::trunk};
    luisa::vector<uint64_t> dims;
    uint64_t rows{0};
    uint64_t cols{0};
    bool is_matrix{false};// false: 1-D norm/bias or the depthwise conv (dense F32)
};

// The complete persistent manifest for a geometry (trunk + optionally MTP).
// Deterministic order: globals, then per-layer roles in layer order, then MTP.
[[nodiscard]] luisa::vector<Qwen4RequiredTensor>
qwen4_required_persistent_tensors(const Qwen4Geometry &g, bool include_mtp) noexcept;

// Math shape [rows, cols] of a persistent role (cols == 1 for 1-D tensors).
[[nodiscard]] std::pair<uint64_t, uint64_t>
qwen4_persistent_tensor_shape(Qwen4TensorRole role, const Qwen4Geometry &g) noexcept;

// ---------------------------------------------------------------------------
// Qwen4Model: the validated checkpoint manifest.
// ---------------------------------------------------------------------------
struct Qwen4TensorRef {
    Qwen4TensorRole role{Qwen4TensorRole::token_embd};
    uint32_t layer{kQwen4GlobalLayer};
    Qwen4TensorScope scope{Qwen4TensorScope::trunk};
    luisa::string name;
    luisa::vector<uint64_t> dims;// GGUF ne order
    uint32_t gguf_type{0};
    uint64_t data_size{0};
};

class Qwen4Model {
public:
    // Strict fail-closed validation of the whole checkpoint (see header note).
    [[nodiscard]] static Result<Qwen4Model> load(const GgufSplitSet &gguf, bool enable_mtp,
                                                 bool allow_vision_ignore = true);

    [[nodiscard]] const Qwen4Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] const Qwen4PleHashParams &hash_params() const noexcept { return _hash; }
    // True only when MTP was requested AND validated present.
    [[nodiscard]] bool has_mtp() const noexcept { return _has_mtp; }
    [[nodiscard]] luisa::span<const Qwen4TensorRef> persistent_tensors() const noexcept {
        return _persistent;
    }
    // 3 refs per (layer, expert): gate, up, down (trunk first, then MTP).
    [[nodiscard]] luisa::span<const Qwen4TensorRef> expert_tensors() const noexcept {
        return _experts;
    }
    [[nodiscard]] const Qwen4TensorRef &ple_tensor() const noexcept { return _ple; }
    [[nodiscard]] const Qwen4TensorRef *find(Qwen4TensorRole role,
                                             uint32_t layer = kQwen4GlobalLayer) const noexcept;

private:
    Qwen4Geometry _geometry{};
    Qwen4PleHashParams _hash{};
    bool _has_mtp{false};
    luisa::vector<Qwen4TensorRef> _persistent;
    luisa::vector<Qwen4TensorRef> _experts;
    Qwen4TensorRef _ple;
};

}// namespace luisa::qwen4
