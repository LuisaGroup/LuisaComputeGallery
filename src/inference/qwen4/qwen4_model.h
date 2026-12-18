#pragma once
// Qwen4-35B-A3B engine layer -- checkpoint contract: N-file GGUF shard sets, an
// optional standalone PLE table and an optional EXTERNAL MTP file, the frozen
// tensor manifest, and strict fail-closed model validation (Plan 01 sections
// 1.2/1.3).
// Host-only: no DSL/runtime device includes.
//
// GgufSplitSet opens a checkpoint from a primary path plus an optional --ple
// override and an optional external MTP file:
//  - split.no/split.count metadata is honored for ANY number of shards (2..16):
//    the FIRST file of the set derives every "-0000i-of-0000N.gguf" sibling,
//    validates each sibling's split.no/split.count, the declared
//    split.tensors.count total (when present) and cross-shard tensor-name
//    uniqueness, and FAILS CLOSED on a missing/misnumbered/inconsistent shard;
//  - the shard that owns per_layer_token_embd.weight is the PLE reader. It may
//    be the last shard (the 2-file layout), a later trunk-continuation shard
//    (the real 3-file BF16 layout: trunk 1, trunk 2, table) or the primary;
//  - an explicit --ple override always wins: its table is used, a bundled table
//    is ignored, and a missing bundled table shard is tolerated only on this
//    explicit path (the manifest still fails closed if trunk tensors are
//    missing);
//  - a single-file GGUF is accepted when it carries per_layer_token_embd.weight
//    itself or the override supplies it;
//  - an external MTP file must be a single-file GGUF (split.count absent/1),
//    declare the same general.architecture and the same qwen4.* geometry as the
//    primary, carry MTP-shaped tensors (mtp.* or the converter's blk.<n>.nextn.*)
//    and must not redefine a canonical mtp.* tensor that a shard already owns.
//    When present it is AUTHORITATIVE for every mtp.* lookup: a missing MTP
//    tensor is reported, never silently satisfied from a trunk shard.
//
// Qwen4Model::load() freezes the Phase-0 manifest: EVERY required tensor's
// presence, GGUF-ne-order shape and dtype is validated fail-closed (mtp.* only
// when enable_mtp == true; unknown tensors are rejected unless they are
// vision.* and vision ignoring is allowed). Required tensors are looked up across
// ALL shards (trunk tensors may live in any split). Geometry comes from qwen4.*
// metadata written by the mock writer, or falls back to the canonical defaults
// when no qwen4.* keys exist at all.
//
// The real Unsloth qwen4exp converter writes a DIFFERENT tensor decomposition
// (output_hc_* / hc_*_down_inject / ssm_* / stacked ffn_*_exps / nextn.*). It is
// supported through a host-only source map: every canonical tensor carries one
// or more Qwen4TensorSource windows (real name + row/column window + optional
// value transform) and is decoded to the frozen canonical FP32 layout before it
// reaches the device. The engine never sees real names or shapes.

#include <cstdint>
#include <utility>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/common/gguf.h"

namespace luisa::qwen4
{

// The GGUF name of the PLE/Engram table tensor (lives in one shard or in the
// --ple override file).
inline constexpr luisa::string_view kQwen4PleTensorName = "per_layer_token_embd.weight";

// Upper bound on the number of GGUF split files one checkpoint may declare;
// keeps shard derivation bounded (the real BF16 set uses 3, Q8 uses 2).
inline constexpr uint32_t kQwen4MaxSplitFiles = 16u;

// ---------------------------------------------------------------------------
// N-file GGUF checkpoint set (trunk shards + PLE table + optional MTP file).
// ---------------------------------------------------------------------------
class GgufSplitSet
{
public:
    // Open + cross-validate the shard set. Never throws; every inconsistency
    // (missing sibling, wrong split numbering, duplicate tensors, missing table,
    // foreign MTP file) is a Status.
    [[nodiscard]] static Result<GgufSplitSet> open(
        const luisa::filesystem::path &model_path,
        const luisa::filesystem::path& ple_override_path = {},
        const luisa::filesystem::path& mtp_path          = {}
    );

    // Re-open the exact same shard/override/MTP paths as a NEW owned set.
    // Used by lazy weight factories that must not borrow the caller's set.
    [[nodiscard]] Result<GgufSplitSet> reopen() const;
    GgufSplitSet() noexcept = default;
    GgufSplitSet(GgufSplitSet &&) noexcept = default;
    GgufSplitSet &operator=(GgufSplitSet &&) noexcept = default;
    GgufSplitSet(const GgufSplitSet &) = delete;
    GgufSplitSet &operator=(const GgufSplitSet &) = delete;

    [[nodiscard]] luisa::qwen::GgufReader&       primary() noexcept { return *_shards.front(); }
    [[nodiscard]] const luisa::qwen::GgufReader& primary() const noexcept { return *_shards.front(); }
    // Every opened trunk shard, in split.no order (shard 0 == primary).
    [[nodiscard]] uint32_t shard_count() const noexcept
    {
        return static_cast<uint32_t>(_shards.size());
    }
    // Number of OPENED trunk shards; with --ple a removed table shard may be
    // omitted, so this can be smaller than the declared split.count.
    [[nodiscard]] uint32_t                 split_count() const noexcept { return shard_count(); }
    [[nodiscard]] luisa::qwen::GgufReader& shard(uint32_t index) noexcept
    {
        return *_shards[index];
    }
    [[nodiscard]] const luisa::qwen::GgufReader& shard(uint32_t index) const noexcept
    {
        return *_shards[index];
    }
    // Reader owning per_layer_token_embd.weight (an override, a shard, or the
    // primary reader for a single-file checkpoint).
    [[nodiscard]] luisa::qwen::GgufReader &ple_reader() noexcept { return *_ple_reader; }
    [[nodiscard]] const luisa::qwen::GgufReader &ple_reader() const noexcept { return *_ple_reader; }
    [[nodiscard]] bool ple_is_override() const noexcept { return _ple_is_override; }
    // True when the PLE reader is one of the trunk shards (single-file layout or
    // a bundled table shard), false for a --ple override.
    [[nodiscard]] bool                               ple_is_shard() const noexcept { return !_ple_is_override; }
    [[nodiscard]] const luisa::qwen::GgufTensorInfo *ple_tensor() const noexcept;
    // Search every trunk shard in split order, then the PLE override. This is
    // the canonical lookup: required trunk tensors may live in any shard.
    // {nullptr, nullptr} when absent.
    [[nodiscard]] std::pair<luisa::qwen::GgufReader *, const luisa::qwen::GgufTensorInfo *>
    find_tensor(luisa::string_view name) noexcept;
    [[nodiscard]] std::pair<const luisa::qwen::GgufReader*, const luisa::qwen::GgufTensorInfo*>
    find_tensor(luisa::string_view name) const noexcept;
    // External MTP file accessors. `mtp_reader()` is only valid when
    // has_external_mtp() is true.
    [[nodiscard]] bool                           has_external_mtp() const noexcept { return _mtp_reader != nullptr; }
    [[nodiscard]] luisa::qwen::GgufReader&       mtp_reader() noexcept { return *_mtp_reader; }
    [[nodiscard]] const luisa::qwen::GgufReader& mtp_reader() const noexcept { return *_mtp_reader; }
    // Authoritative MTP lookup: the external file when one was supplied (a miss
    // there is a miss, never a trunk fallback), otherwise the trunk shards.
    [[nodiscard]] std::pair<luisa::qwen::GgufReader*, const luisa::qwen::GgufTensorInfo*>
    find_mtp_tensor(luisa::string_view name) noexcept;
    [[nodiscard]] std::pair<const luisa::qwen::GgufReader*, const luisa::qwen::GgufTensorInfo*>
    find_mtp_tensor(luisa::string_view name) const noexcept;

private:
    luisa::vector<luisa::unique_ptr<luisa::qwen::GgufReader, luisa::qwen::GgufReaderDeleter>> _shards;
    luisa::vector<luisa::qwen::GgufReader*>                                                   _shard_ptrs;
    luisa::unique_ptr<luisa::qwen::GgufReader, luisa::qwen::GgufReaderDeleter> _ple_owned;
    luisa::unique_ptr<luisa::qwen::GgufReader, luisa::qwen::GgufReaderDeleter>                _mtp_owned;
    luisa::qwen::GgufReader *_ple_reader{nullptr};
    luisa::qwen::GgufReader*                                                                  _mtp_reader{ nullptr };
    bool _ple_is_override{false};
    luisa::filesystem::path                                                                   _model_path{};
    luisa::filesystem::path                                                                   _ple_override_path{};
    luisa::filesystem::path                                                                   _mtp_path{};
};

// ---------------------------------------------------------------------------
// Tensor roles (the frozen persistent inventory, shared with Plans 02-04) and
// deterministic GGUF tensor names.
// ---------------------------------------------------------------------------
enum class Qwen4TensorRole : uint32_t
{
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
[[nodiscard]] luisa::string qwen4_persistent_tensor_name(Qwen4TensorRole role, uint32_t layer = kQwen4GlobalLayer);
// Routed expert tensor name; `part` is "gate", "up" or "down" (anything else
// yields an empty string).
[[nodiscard]] luisa::string qwen4_routed_expert_tensor_name(uint32_t layer, bool is_mtp, uint32_t expert_id, luisa::string_view part);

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
// Checkpoint layouts and per-role source descriptors.
// ---------------------------------------------------------------------------
enum class Qwen4CheckpointLayout : uint32_t
{
    canonical = 0, // frozen canonical manifest (mock / canonical tensor names)
    qwen4exp  = 1, // real Unsloth qwen4exp converter decomposition
};
[[nodiscard]] luisa::string_view
qwen4_checkpoint_layout_name(Qwen4CheckpointLayout layout) noexcept;

// Host-side transforms applied to a decoded source before it is packed into the
// canonical device layout (bit flags; permutations run before elementwise
// transforms). They let one generic reader cover every real decomposition.
enum class Qwen4TensorTransform : uint32_t
{
    none            = 0u,
    minus_one       = 1u << 0u, // folded gamma (w + 1) -> canonical w
    negate_log      = 1u << 1u, // ssm_a = -exp(A_log) -> canonical A_log = log(-x)
    v_head_rows     = 1u << 2u, // tiled V-head rows -> canonical grouped rows
    v_head_cols     = 1u << 3u, // tiled V-head columns -> canonical grouped columns
    v_head_channels = 1u << 4u, // GDN conv V channels tiled -> grouped
    v_head_vector   = 1u << 5u, // tiled 1-D GDN V vector (A_log / dt_bias)
};
// NOTE: deliberately NOT an operator| overload. A namespace-scope operator|
// in luisa::qwen4 would hide the DSL's bitwise operators inside every kernel in
// this namespace (Var<uint> | uint). Use this named combinator instead.
[[nodiscard]] constexpr Qwen4TensorTransform
combine_transforms(Qwen4TensorTransform a, Qwen4TensorTransform b) noexcept
{
    return static_cast<Qwen4TensorTransform>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}
[[nodiscard]] constexpr bool
has_transform(Qwen4TensorTransform value, Qwen4TensorTransform bit) noexcept
{
    return (static_cast<uint32_t>(value) & static_cast<uint32_t>(bit)) != 0u;
}

// One GGUF tensor (or a window of one) that supplies a canonical tensor.
// `row_offset/row_count` index the source's flattened row space: a 2-D source
// has N rows, a 1-D source has one row of K elements, and a 3-D expert stack
// has expert-major rows [E, N] so expert e starts at e*N. `col_offset/col_count`
// index the source row's K elements. Multiple sources concatenate along
// canonical rows in order.
struct Qwen4TensorSource {
    luisa::string        name;
    uint64_t             row_offset{ 0 };
    uint64_t             row_count{ 0 };
    uint64_t             col_offset{ 0 };
    uint64_t             col_count{ 0 };
    Qwen4TensorTransform transform{ Qwen4TensorTransform::none };
    bool                 mtp{ false }; // authoritative external MTP lookup first
};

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
    // Where the canonical tensor is read from (one or more row-concatenated
    // sources); `name` above stays the logical canonical name.
    luisa::vector<Qwen4TensorSource> sources;
};

class Qwen4Model
{
public:
    // Strict fail-closed validation of the whole checkpoint (see header note).
    [[nodiscard]] static Result<Qwen4Model> load(const GgufSplitSet& gguf, bool enable_mtp, bool allow_vision_ignore = true);

    [[nodiscard]] const Qwen4Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] Qwen4CheckpointLayout     layout() const noexcept { return _layout; }
    [[nodiscard]] const Qwen4PleHashParams &hash_params() const noexcept { return _hash; }
    // True only when MTP was requested AND validated present.
    [[nodiscard]] bool has_mtp() const noexcept { return _has_mtp; }
    [[nodiscard]] luisa::span<const Qwen4TensorRef> persistent_tensors() const noexcept
    {
        return _persistent;
    }
    // 3 refs per (layer, expert): gate, up, down (trunk first, then MTP).
    [[nodiscard]] luisa::span<const Qwen4TensorRef> expert_tensors() const noexcept
    {
        return _experts;
    }
    [[nodiscard]] const Qwen4TensorRef &ple_tensor() const noexcept { return _ple; }
    [[nodiscard]] const Qwen4TensorRef* find(Qwen4TensorRole role, uint32_t layer = kQwen4GlobalLayer) const noexcept;

private:
    Qwen4Geometry _geometry{};
    Qwen4PleHashParams _hash{};
    Qwen4CheckpointLayout         _layout{ Qwen4CheckpointLayout::canonical };
    bool _has_mtp{false};
    luisa::vector<Qwen4TensorRef> _persistent;
    luisa::vector<Qwen4TensorRef> _experts;
    Qwen4TensorRef _ple;
};

// Host-only fail-closed source/destination weight-format gate (no device).
// A Q8_0 checkpoint may only be scheduled with Qwen4WeightFormat::q8_0: the
// store re-packs from FP32, so asking for bf16/fp8/w4 would silently DEQUANTIZE
// every Q8_0 matrix (memory blow-up plus quality loss) instead of reporting the
// mismatch. The other direction is intentional and allowed: asking for q8_0 (or
// fp8/w4) on a BF16/F32 checkpoint is an explicit host-side quantization
// request, never a silent conversion. Called by Qwen4WeightStore::create() and
// by example_qwen4 before any device is created.
[[nodiscard]] Status qwen4_validate_checkpoint_weight_format(const Qwen4Model& model, Qwen4WeightFormat format, bool allow_lossy_requant = false) noexcept;

// Host-only source decoding used by Qwen4WeightStore and the relayout tests.
// Returns the canonical row-major FP32 image of `ref` ([rows, cols], flat),
// applying every source window and value transform. No device work, no engine
// dependency: this is the single implementation the store and the tests share.
[[nodiscard]] Result<luisa::vector<float>> qwen4_decode_persistent_f32(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry,
    const Qwen4TensorRef& ref
) noexcept;
[[nodiscard]] Result<luisa::vector<float>> qwen4_decode_expert_f32(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry,
    const Qwen4TensorRef& ref
) noexcept;

}// namespace luisa::qwen4
