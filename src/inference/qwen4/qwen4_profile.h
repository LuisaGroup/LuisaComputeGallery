#pragma once
// Qwen4-35B-A3B engine layer -- expert routing profile sidecar (PR-9A).
//
// The profile is a small versioned JSON document recording, per trunk/MTP
// expert, the cumulative count of forward passes in which the expert was
// selected (unique hits, one increment per layer/forward even when several
// tokens of a batched forward route to the same expert) plus the checkpoint
// geometry and a canonical checkpoint fingerprint. It is used to:
//   * pin the hottest feasible expert prefix per layer (pinned units are
//     always uploaded and never evicted; the planner reserves the remaining
//     dynamic fraction + at least one maximum runtime wave);
//   * write an updated profile after a successful synchronized run through a
//     temporary file + atomic replace, so a failed run never destroys the last
//     good profile.
//
// Fail-closed contract: malformed JSON, unsupported schema version, wrong
// geometry / expert counts, duplicated sparse hit entries, overflowing hit
// counts, or a fingerprint that does not match the loaded checkpoint are
// rejected with a Status. A profile from a different model is never silently
// accepted. Zero fingerprints are only accepted when a caller explicitly opts
// into an unverified fixture (Qwen4ProfileValidationPolicy), never by default.

#include <cstdint>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_model.h"

namespace luisa::qwen4
{

// Current schema version written by save_expert_profile(); any other value
// in a loaded file is rejected.
inline constexpr uint32_t kQwen4ExpertProfileSchemaVersion = 1u;

// One expert's cumulative unique hit count.
struct Qwen4ExpertHitCount
{
    uint32_t layer{0u};   // 0-based trunk layer
    bool     is_mtp{false};
    uint32_t expert_id{0u};
    uint64_t hits{0u};
};

// Canonical checkpoint fingerprint: a 64-bit FNV-1a hash over the sorted
// tensor names, GGUF element types and dimensions (not a user path). Stable
// across shard file moves/renames and different from any other model.
struct Qwen4CheckpointFingerprint
{
    uint64_t hash{0u};
    uint64_t tensor_count{0u};
    [[nodiscard]] luisa::string hex() const;
};

// Fingerprint one GGUF split set: every tensor in the opened trunk shards, plus
// the PLE override table (only when it is an override, i.e. not already one of
// the trunk shards) and the external MTP file (when supplied). The canonical
// tensor set is deduplicated by (name, type, dims) so a table bundled in a
// shard is counted exactly once. Fails closed when a tensor name repeats or the
// reader is empty.
[[nodiscard]] Result<Qwen4CheckpointFingerprint> qwen4_checkpoint_fingerprint(
    const GgufSplitSet& gguf
) noexcept;
// The SAME canonical tensor set as qwen4_checkpoint_fingerprint(gguf) over a
// validated model manifest: persistent refs + routed expert refs + the PLE
// table, each counted exactly once (the PLE table is a dedicated ref outside
// persistent_tensors(); if a future manifest also embeds it, an identical
// descriptor is not counted twice). For canonical-layout checkpoints this is
// identical to qwen4_checkpoint_fingerprint(gguf); for the qwen4exp source map
// the GGUF function hashes raw converter tensors while the manifest exposes
// canonical tensors, so the two hashes are distinct by design. Also used for
// mock checkpoints (which have no GGUF files). Fails closed on an
// empty/degenerate manifest (no persistent/expert refs or no PLE table). Kept
// source-compatible with the original value-returning signature; the status
// out-param reports the fail-closed reason without broad API churn.
[[nodiscard]] Qwen4CheckpointFingerprint qwen4_checkpoint_fingerprint_from_model(
    const Qwen4Model& model, Status* status_out = nullptr
) noexcept;

// Validation policy for parse/load/validate_against.
//   verified      : default. Both the expected checkpoint fingerprint and the
//                   profile's fingerprint must be non-zero and identical.
//   explicit_mock : explicit opt-in for fixture/mock checkpoints that have no
//                   real GGUF tensor identity. Accepts a zero expected
//                   fingerprint; the profile fingerprint must still match
//                   exactly (zero only when expected is zero), geometry and
//                   hit table are still fully validated.
enum class Qwen4ProfileValidationPolicy : uint32_t
{
    verified = 0,
    explicit_mock = 1,
};

struct Qwen4ExpertProfile
{
    uint32_t schema_version{kQwen4ExpertProfileSchemaVersion};
    Qwen4CheckpointFingerprint checkpoint{};
    Qwen4Geometry geometry{};
    uint32_t trunk_layers{0u};
    uint32_t experts_per_layer{0u};
    bool     has_mtp{false};
    // source run metadata (free-form strings written by the producing run)
    luisa::string source_backend;
    luisa::string source_weight_format;
    luisa::string source_note;
    // [trunk_layers * experts_per_layer + (has_mtp ? experts_per_layer : 0)]
    // indexed by (is_mtp ? trunk_layers * experts : layer * experts + id).
    luisa::vector<uint64_t> hits;
    // Non-zero only when the file carried a duplicate/invalid entry count;
    // load rejects those before this struct is returned.

    [[nodiscard]] uint64_t hit_at(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept;
    // In-memory accumulation; saturates at UINT64_MAX (persisted profiles are
    // always parsed strictly and reject overflow/duplicates instead).
    void add_hits(uint32_t layer, bool is_mtp, uint32_t expert_id, uint64_t delta) noexcept;

    // Build an empty (all-zero) profile for a geometry/fingerprint.
    [[nodiscard]] static Result<Qwen4ExpertProfile> make_empty(
        const Qwen4Geometry& geometry, bool include_mtp,
        Qwen4CheckpointFingerprint checkpoint
    ) noexcept;

    // Validate schema/geometry/counts and that the fingerprint matches
    // `expected`. By default `expected` and the profile's checkpoint must both
    // be non-empty and identical; Qwen4ProfileValidationPolicy::explicit_mock
    // is the only way to accept a zero fingerprint (explicit fixture path).
    [[nodiscard]] Status validate_against(
        const Qwen4Geometry& expected_geometry, bool expected_has_mtp,
        Qwen4CheckpointFingerprint expected,
        Qwen4ProfileValidationPolicy policy = Qwen4ProfileValidationPolicy::verified
    ) const noexcept;
};

// Parse a profile JSON document. Rejects malformed JSON, unsupported schema
// version, overflowed/negative/non-integer hit counts, duplicated sparse
// expert entries (same layer/is_mtp/expert_id), and geometry/fingerprint
// mismatch. See Qwen4ProfileValidationPolicy for the explicit zero-fingerprint
// fixture opt-in.
[[nodiscard]] Result<Qwen4ExpertProfile> parse_expert_profile(
    luisa::string_view json,
    const Qwen4Geometry& expected_geometry, bool expected_has_mtp,
    Qwen4CheckpointFingerprint expected,
    Qwen4ProfileValidationPolicy policy = Qwen4ProfileValidationPolicy::verified
) noexcept;

// Serialize a profile to a deterministic JSON document (sorted expert order).
[[nodiscard]] Result<luisa::string> serialize_expert_profile(
    const Qwen4ExpertProfile& profile
) noexcept;

// Load a profile from disk with the same validation as parse_expert_profile.
[[nodiscard]] Result<Qwen4ExpertProfile> load_expert_profile(
    const luisa::filesystem::path& path,
    const Qwen4Geometry& expected_geometry, bool expected_has_mtp,
    Qwen4CheckpointFingerprint expected,
    Qwen4ProfileValidationPolicy policy = Qwen4ProfileValidationPolicy::verified
) noexcept;

// Atomically write a profile: write a sibling temporary file with a unique
// suffix (created exclusively), flush/commit it to storage, then replace
// `<path>` with an atomic OS rename (MoveFileExW(REPLACE_EXISTING |
// WRITE_THROUGH) on Windows, rename() on POSIX). The old destination is never
// removed before a successful replacement; on any failure it is untouched and
// the temporary file is removed.
[[nodiscard]] Status save_expert_profile_atomic(
    const luisa::filesystem::path& path,
    const Qwen4ExpertProfile& profile
) noexcept;

// Hot-expert selection for one layer: experts sorted by (hits desc, expert_id
// asc), restricted to experts with hits > 0 (or all when include_zero is
// true). The planner pins the largest feasible prefix per layer.
struct Qwen4HotExpertRank
{
    uint32_t expert_id{0u};
    uint64_t hits{0u};
};
[[nodiscard]] luisa::vector<Qwen4HotExpertRank> qwen4_rank_hot_experts(
    const Qwen4ExpertProfile& profile, uint32_t layer, bool is_mtp
) noexcept;

}// namespace luisa::qwen4