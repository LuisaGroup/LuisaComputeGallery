// Qwen4-35B-A3B expert routing profile sidecar (PR-9A): fingerprinting, JSON
// (de)serialization with strict fail-closed validation, atomic save, and the
// hot-expert ranking helper.

#include "inference/qwen4/qwen4_profile.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

#include <yyjson.h>

#include "inference/common/gguf.h"
#include <luisa/core/stl/unordered_map.h>

namespace luisa::qwen4
{

using luisa::qwen::GgufReader;
using luisa::qwen::GgufTensorInfo;

namespace
{

// 64-bit FNV-1a over canonical tensor descriptors (sorted by name). The hash
// never includes file paths, shard counts or on-disk offsets, so moving or
// re-splitting the checkpoint leaves the fingerprint unchanged while any
// name/type/shape change alters it.
struct FingerprintBuilder
{
    uint64_t hash{1469598103934665603ull};
    uint64_t count{0u};
    luisa::vector<luisa::string> lines;
    // Canonical tensor descriptors are keyed by name; a repeated name (even
    // with a different type/dims) is an ambiguous/corrupt tensor set and is
    // rejected. The PLE table can be part of a trunk shard and also exposed as
    // a dedicated model/manifest ref; callers that know both refer to the same
    // tensor use add_if_absent() to count it exactly once.
    luisa::unordered_map<luisa::string, luisa::string> seen;

    [[nodiscard]] static luisa::string make_line(luisa::string_view name, uint32_t type, luisa::span<const uint64_t> dims)
    {
        luisa::string line{name};
        line += '|';
        line += std::to_string(type);
        for (const auto d : dims)
        {
            line += '|';
            line += std::to_string(d);
        }
        return line;
    }
    // Returns false when the descriptor is already present (duplicate).
    [[nodiscard]] bool add(luisa::string_view name, uint32_t type, luisa::span<const uint64_t> dims) noexcept
    {
        auto line = make_line(name, type, dims);
        if (seen.find(luisa::string{name}) != seen.end())
        {
            return false;
        }
        seen.emplace(luisa::string{name}, line);
        lines.emplace_back(std::move(line));
        return true;
    }
    // Adds the descriptor only when neither the name nor an identical
    // descriptor was seen before. Returns:
    //   +1 added, 0 identical descriptor already counted (skipped), -1 conflict.
    [[nodiscard]] int add_if_absent(luisa::string_view name, uint32_t type, luisa::span<const uint64_t> dims) noexcept
    {
        auto line = make_line(name, type, dims);
        const auto it = seen.find(luisa::string{name});
        if (it == seen.end())
        {
            seen.emplace(luisa::string{name}, line);
            lines.emplace_back(std::move(line));
            return 1;
        }
        if (it->second == line)
        {
            return 0;
        }
        return -1;
    }
    [[nodiscard]] Qwen4CheckpointFingerprint finish() noexcept
    {
        std::sort(lines.begin(), lines.end(), [](const luisa::string& a, const luisa::string& b) noexcept {
            return a < b;
        });
        for (const auto& l : lines)
        {
            for (const char c : l)
            {
                hash ^= static_cast<uint64_t>(static_cast<unsigned char>(c));
                hash *= 1099511628211ull;
            }
            hash ^= 0x1full; // line separator
            hash *= 1099511628211ull;
        }
        Qwen4CheckpointFingerprint fp;
        fp.hash = hash;
        fp.tensor_count = static_cast<uint64_t>(lines.size());
        return fp;
    }
};

[[nodiscard]] uint64_t next_temp_suffix() noexcept
{
    static std::atomic<uint64_t> counter{0u};
#ifdef _WIN32
    const uint64_t pid = static_cast<uint64_t>(::GetCurrentProcessId());
#else
    const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
    const uint64_t seq = ++counter;
    // 64-bit FNV-1a of (pid, counter, address) for entropy without needing a
    // clock/time API call.
    uint64_t mix = 1469598103934665603ull;
    const auto fold = [&](uint64_t v) {
        for (uint32_t i = 0u; i < 8u; ++i)
        {
            mix ^= (v >> (i * 8u)) & 0xffu;
            mix *= 1099511628211ull;
        }
    };
    fold(pid);
    fold(seq);
    fold(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&counter)));
    return mix;
}

[[nodiscard]] luisa::filesystem::path unique_temp_path(const luisa::filesystem::path& path) noexcept
{
    const uint64_t suffix = next_temp_suffix();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx.tmp", static_cast<unsigned long long>(suffix));
    luisa::filesystem::path tmp = path;
    tmp += ".";
    tmp += buf;
    return tmp;
}

[[nodiscard]] std::FILE* open_path(const luisa::filesystem::path& path, const char* mode) noexcept
{
#ifdef _WIN32
    wchar_t wmode[8];
    size_t mi = 0u;
    while (mode[mi] != '\0' && mi + 1u < sizeof(wmode) / sizeof(wmode[0]))
    {
        wmode[mi] = static_cast<wchar_t>(static_cast<unsigned char>(mode[mi]));
        ++mi;
    }
    wmode[mi] = L'\0';
    return _wfopen(path.c_str(), wmode);
#else
    return std::fopen(path.c_str(), mode);
#endif
}

[[nodiscard]] bool read_file_text(const luisa::filesystem::path& path, luisa::string& out) noexcept
{
    std::FILE* f = open_path(path, "rb");
    if (f == nullptr) { return false; }
    if (std::fseek(f, 0, SEEK_END) != 0)
    {
        std::fclose(f);
        return false;
    }
    const long size = std::ftell(f);
    if (size < 0)
    {
        std::fclose(f);
        return false;
    }
    std::rewind(f);
    out.resize(static_cast<size_t>(size));
    const size_t got = size > 0 ? std::fread(out.data(), 1u, static_cast<size_t>(size), f) : 0u;
    std::fclose(f);
    return got == static_cast<size_t>(size);
}

} // namespace

luisa::string Qwen4CheckpointFingerprint::hex() const
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(hash));
    return luisa::string{buf};
}

[[nodiscard]] Result<Qwen4CheckpointFingerprint> qwen4_checkpoint_fingerprint(
    const GgufSplitSet& gguf
) noexcept
{
    FingerprintBuilder b;
    const auto dup_error = [](const char* message) {
        return Result<Qwen4CheckpointFingerprint>::failure(
            Status::error(StatusCode::invalid_argument, message, "gguf")
        );
    };
    for (uint32_t s = 0u; s < gguf.shard_count(); ++s)
    {
        const auto& reader = gguf.shard(s);
        for (const auto& t : reader.tensors())
        {
            // A --ple override replaces the bundled table: the shard's ignored
            // copy is not part of the effective checkpoint identity, and the
            // override reader below contributes the single canonical table.
            if (gguf.ple_is_override() && t.name == kQwen4PleTensorName) { continue; }
            if (!b.add(t.name, t.type, luisa::span<const uint64_t>{t.dims.data(), t.dims.size()}))
            {
                return dup_error("duplicate tensor name in checkpoint to fingerprint");
            }
        }
    }
    // The PLE override table (when present) is part of the checkpoint identity.
    if (gguf.ple_is_override())
    {
        for (const auto& t : gguf.ple_reader().tensors())
        {
            if (!b.add(t.name, t.type, luisa::span<const uint64_t>{t.dims.data(), t.dims.size()}))
            {
                return dup_error("duplicate tensor name in PLE override to fingerprint");
            }
        }
    }
    if (gguf.has_external_mtp())
    {
        for (const auto& t : gguf.mtp_reader().tensors())
        {
            if (!b.add(t.name, t.type, luisa::span<const uint64_t>{t.dims.data(), t.dims.size()}))
            {
                return dup_error("duplicate tensor name in external MTP file to fingerprint");
            }
        }
    }
    if (b.lines.empty())
    {
        return Result<Qwen4CheckpointFingerprint>::failure(
            Status::error(StatusCode::internal_error, "checkpoint has no tensors to fingerprint", "gguf")
        );
    }
    return Result<Qwen4CheckpointFingerprint>::success(b.finish());
}

[[nodiscard]] Qwen4CheckpointFingerprint qwen4_checkpoint_fingerprint_from_model(
    const Qwen4Model& model, Status* status_out
) noexcept
{
    const auto fail = [&](StatusCode code, const char* message, const char* detail) {
        if (status_out != nullptr)
        {
            *status_out = Status::error(code, message, detail);
        }
        return Qwen4CheckpointFingerprint{};
    };
    if (status_out != nullptr) { *status_out = Status::success(); }
    const auto persistent = model.persistent_tensors();
    const auto experts    = model.expert_tensors();
    const auto& ple       = model.ple_tensor();
    if (persistent.empty() || experts.empty() || ple.name.empty())
    {
        return fail(StatusCode::internal_error, "model manifest is empty and cannot be fingerprinted", "model");
    }
    // Same canonical tensor set as qwen4_checkpoint_fingerprint(): persistent +
    // routed expert refs + the PLE table exactly once. The PLE table is a
    // dedicated ref outside persistent_tensors(); if a future manifest also
    // embeds it in persistent/expert refs, an identical descriptor is counted
    // once while a conflicting one fails closed.
    FingerprintBuilder b;
    for (const auto& ref : persistent)
    {
        const auto dims = luisa::span<const uint64_t>{ref.dims.data(), ref.dims.size()};
        if (!b.add(ref.name, ref.gguf_type, dims))
        {
            return fail(StatusCode::invalid_argument, "duplicate tensor name in model manifest", ref.name.c_str());
        }
    }
    for (const auto& ref : experts)
    {
        const auto dims = luisa::span<const uint64_t>{ref.dims.data(), ref.dims.size()};
        if (!b.add(ref.name, ref.gguf_type, dims))
        {
            return fail(StatusCode::invalid_argument, "duplicate tensor name in model manifest", ref.name.c_str());
        }
    }
    const auto ple_dims = luisa::span<const uint64_t>{ple.dims.data(), ple.dims.size()};
    if (const auto r = b.add_if_absent(ple.name, ple.gguf_type, ple_dims); r < 0)
    {
        return fail(StatusCode::invalid_argument, "PLE tensor descriptor conflicts with the model manifest", ple.name.c_str());
    }
    if (b.lines.empty())
    {
        return fail(StatusCode::internal_error, "model manifest has no tensors to fingerprint", "model");
    }
    return b.finish();
}

namespace
{

// Canonical index of one expert in a profile: trunk first, then MTP.
[[nodiscard]] uint64_t profile_index(uint32_t trunk_layers, uint32_t experts_per_layer,
                                     uint32_t layer, bool is_mtp, uint32_t expert_id) noexcept
{
    const uint64_t trunk = static_cast<uint64_t>(trunk_layers) * experts_per_layer;
    return is_mtp ? trunk + expert_id
                  : static_cast<uint64_t>(layer) * experts_per_layer + expert_id;
}

[[nodiscard]] uint64_t profile_count(uint32_t trunk_layers, uint32_t experts_per_layer, bool has_mtp) noexcept
{
    const uint64_t trunk = static_cast<uint64_t>(trunk_layers) * experts_per_layer;
    return trunk + (has_mtp ? experts_per_layer : 0u);
}

} // namespace

uint64_t Qwen4ExpertProfile::hit_at(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept
{
    if (experts_per_layer == 0u || (!is_mtp && layer >= trunk_layers) ||
        (is_mtp && (!has_mtp || layer != 0u)) || expert_id >= experts_per_layer)
    {
        return 0u;
    }
    const uint64_t idx = profile_index(trunk_layers, experts_per_layer, layer, is_mtp, expert_id);
    return idx < hits.size() ? hits[static_cast<size_t>(idx)] : 0u;
}

void Qwen4ExpertProfile::add_hits(uint32_t layer, bool is_mtp, uint32_t expert_id, uint64_t delta) noexcept
{
    if (experts_per_layer == 0u || (!is_mtp && layer >= trunk_layers) ||
        (is_mtp && (!has_mtp || layer != 0u)) || expert_id >= experts_per_layer || delta == 0u)
    {
        return;
    }
    const uint64_t idx = profile_index(trunk_layers, experts_per_layer, layer, is_mtp, expert_id);
    if (idx < hits.size())
    {
        auto& v = hits[static_cast<size_t>(idx)];
        v = (v > UINT64_MAX - delta) ? UINT64_MAX : v + delta;
    }
}

Result<Qwen4ExpertProfile> Qwen4ExpertProfile::make_empty(
    const Qwen4Geometry& geometry, bool include_mtp, Qwen4CheckpointFingerprint checkpoint
) noexcept
{
    Qwen4ExpertProfile p;
    p.schema_version = kQwen4ExpertProfileSchemaVersion;
    p.checkpoint = checkpoint;
    p.geometry = geometry;
    p.trunk_layers = geometry.num_layers;
    p.experts_per_layer = geometry.moe_num_experts;
    p.has_mtp = include_mtp;
    const uint64_t n = profile_count(p.trunk_layers, p.experts_per_layer, p.has_mtp);
    if (p.trunk_layers == 0u || p.experts_per_layer == 0u ||
        n > 100000000ull) // 100M entries is far beyond any real model
    {
        return Result<Qwen4ExpertProfile>::failure(
            Status::error(StatusCode::invalid_argument, "invalid geometry for an expert profile", "geometry")
        );
    }
    p.hits.assign(static_cast<size_t>(n), 0u);
    return Result<Qwen4ExpertProfile>::success(std::move(p));
}

Status Qwen4ExpertProfile::validate_against(
    const Qwen4Geometry& expected_geometry, bool expected_has_mtp,
    Qwen4CheckpointFingerprint expected,
    Qwen4ProfileValidationPolicy policy
) const noexcept
{
    if (schema_version != kQwen4ExpertProfileSchemaVersion)
    {
        return Status::error(StatusCode::unsupported,
                             "unsupported expert profile schema version", "schema_version");
    }
    if (trunk_layers != expected_geometry.num_layers ||
        experts_per_layer != expected_geometry.moe_num_experts ||
        has_mtp != expected_has_mtp ||
        geometry.num_layers != expected_geometry.num_layers ||
        geometry.moe_num_experts != expected_geometry.moe_num_experts ||
        geometry.moe_top_k != expected_geometry.moe_top_k ||
        geometry.hidden_size != expected_geometry.hidden_size ||
        geometry.moe_intermediate_size != expected_geometry.moe_intermediate_size ||
        geometry.vocab_size != expected_geometry.vocab_size)
    {
        return Status::error(StatusCode::unvalidated,
                             "expert profile geometry does not match the checkpoint", "geometry");
    }
    // A hash without a tensor count (or vice versa) is never a valid identity.
    if ((checkpoint.hash == 0u) != (checkpoint.tensor_count == 0u))
    {
        return Status::error(StatusCode::unvalidated,
                             "expert profile checkpoint fingerprint is incomplete", "fingerprint");
    }
    if ((expected.hash == 0u) != (expected.tensor_count == 0u))
    {
        return Status::error(StatusCode::unvalidated,
                             "expected checkpoint fingerprint is incomplete", "fingerprint");
    }
    if (policy == Qwen4ProfileValidationPolicy::explicit_mock)
    {
        // Explicit fixture/mock path: a zero expected fingerprint is allowed,
        // but only against a zero profile fingerprint. A nonzero expected
        // fingerprint must still match both fields exactly.
        if (expected.hash == 0u)
        {
            if (checkpoint.hash != 0u)
            {
                return Status::error(StatusCode::unvalidated,
                                     "expert profile checkpoint fingerprint does not match this mock model", "fingerprint");
            }
        }
        else if (checkpoint.hash != expected.hash || checkpoint.tensor_count != expected.tensor_count)
        {
            return Status::error(StatusCode::unvalidated,
                                 "expert profile checkpoint fingerprint does not match this model", "fingerprint");
        }
    }
    else
    {
        // Verified path: real checkpoints must carry a non-zero fingerprint and
        // the profile must match both the hash and the tensor count. A zero
        // expected fingerprint is rejected rather than silently skipping the
        // identity check.
        if (expected.hash == 0u || expected.tensor_count == 0u)
        {
            return Status::error(StatusCode::unvalidated,
                                 "cannot verify an expert profile against an empty checkpoint fingerprint", "fingerprint");
        }
        if (checkpoint.hash == 0u || checkpoint.tensor_count == 0u)
        {
            return Status::error(StatusCode::unvalidated,
                                 "expert profile checkpoint fingerprint is empty", "fingerprint");
        }
        if (checkpoint.hash != expected.hash || checkpoint.tensor_count != expected.tensor_count)
        {
            return Status::error(StatusCode::unvalidated,
                                 "expert profile checkpoint fingerprint does not match this model", "fingerprint");
        }
    }
    const uint64_t n = profile_count(trunk_layers, experts_per_layer, has_mtp);
    if (hits.size() != static_cast<size_t>(n))
    {
        return Status::error(StatusCode::unvalidated,
                             "expert profile hit table size does not match the geometry", "hits");
    }
    return Status::success();
}

namespace
{

[[nodiscard]] bool read_u64_json(yyjson_val* obj, const char* key, uint64_t& out) noexcept
{
    auto* v = yyjson_obj_get(obj, key);
    if (v == nullptr || !yyjson_is_uint(v))
    {
        if (v != nullptr && yyjson_is_sint(v))
        {
            const auto s = yyjson_get_sint(v);
            if (s < 0) { return false; }
            out = static_cast<uint64_t>(s);
            return true;
        }
        return false;
    }
    out = yyjson_get_uint(v);
    return true;
}

[[nodiscard]] bool read_u32_json(yyjson_val* obj, const char* key, uint32_t& out) noexcept
{
    uint64_t v = 0u;
    if (!read_u64_json(obj, key, v) || v > UINT32_MAX) { return false; }
    out = static_cast<uint32_t>(v);
    return true;
}

[[nodiscard]] bool read_bool_json(yyjson_val* obj, const char* key, bool& out) noexcept
{
    auto* v = yyjson_obj_get(obj, key);
    if (v == nullptr || !yyjson_is_bool(v)) { return false; }
    out = yyjson_get_bool(v);
    return true;
}

[[nodiscard]] luisa::string read_str_json(yyjson_val* obj, const char* key) noexcept
{
    auto* v = yyjson_obj_get(obj, key);
    if (v == nullptr || !yyjson_is_str(v)) { return {}; }
    return luisa::string{yyjson_get_str(v), yyjson_get_len(v)};
}

} // namespace

Result<Qwen4ExpertProfile> parse_expert_profile(
    luisa::string_view json,
    const Qwen4Geometry& expected_geometry, bool expected_has_mtp,
    Qwen4CheckpointFingerprint expected,
    Qwen4ProfileValidationPolicy policy
) noexcept
{
    const auto fail = [](StatusCode code, const char* msg, const char* detail) {
        return Result<Qwen4ExpertProfile>::failure(Status::error(code, msg, detail));
    };
    yyjson_read_err err{};
    yyjson_doc* doc = yyjson_read_opts(const_cast<char*>(json.data()), json.size(),
                                       YYJSON_READ_NOFLAG, nullptr, &err);
    if (doc == nullptr)
    {
        return fail(StatusCode::io_error, "malformed expert profile JSON", "json");
    }
    struct DocGuard
    {
        yyjson_doc* d;
        ~DocGuard() { yyjson_doc_free(d); }
    } guard{doc};
    yyjson_val* root = yyjson_doc_get_root(doc);
    if (root == nullptr || !yyjson_is_obj(root))
    {
        return fail(StatusCode::io_error, "expert profile root must be a JSON object", "json");
    }
    Qwen4ExpertProfile p;
    uint64_t schema = 0u;
    if (!read_u64_json(root, "schema_version", schema))
    {
        return fail(StatusCode::io_error, "expert profile is missing schema_version", "schema_version");
    }
    if (schema != kQwen4ExpertProfileSchemaVersion)
    {
        return fail(StatusCode::unsupported, "unsupported expert profile schema version", "schema_version");
    }
    p.schema_version = static_cast<uint32_t>(schema);
    auto* cp = yyjson_obj_get(root, "checkpoint");
    if (cp == nullptr || !yyjson_is_obj(cp))
    {
        return fail(StatusCode::io_error, "expert profile is missing the checkpoint object", "checkpoint");
    }
    if (!read_u64_json(cp, "hash", p.checkpoint.hash) ||
        !read_u64_json(cp, "tensor_count", p.checkpoint.tensor_count))
    {
        return fail(StatusCode::io_error, "expert profile checkpoint fingerprint is malformed", "checkpoint");
    }
    auto* geom = yyjson_obj_get(root, "geometry");
    if (geom == nullptr || !yyjson_is_obj(geom))
    {
        return fail(StatusCode::io_error, "expert profile is missing the geometry object", "geometry");
    }
    if (!read_u32_json(geom, "num_layers", p.geometry.num_layers) ||
        !read_u32_json(geom, "experts_per_layer", p.geometry.moe_num_experts) ||
        !read_u32_json(geom, "moe_top_k", p.geometry.moe_top_k) ||
        !read_u32_json(geom, "hidden_size", p.geometry.hidden_size) ||
        !read_u32_json(geom, "moe_intermediate_size", p.geometry.moe_intermediate_size) ||
        !read_u32_json(geom, "vocab_size", p.geometry.vocab_size))
    {
        return fail(StatusCode::io_error, "expert profile geometry is malformed", "geometry");
    }
    if (p.geometry.num_layers == 0u || p.geometry.moe_num_experts == 0u)
    {
        return fail(StatusCode::invalid_argument, "expert profile geometry has zero layers or experts", "geometry");
    }
    p.trunk_layers = p.geometry.num_layers;
    p.experts_per_layer = p.geometry.moe_num_experts;
    p.has_mtp = read_bool_json(root, "has_mtp", p.has_mtp) ? p.has_mtp : false;
    p.source_backend = read_str_json(root, "source_backend");
    p.source_weight_format = read_str_json(root, "source_weight_format");
    p.source_note = read_str_json(root, "source_note");
    const uint64_t n = profile_count(p.trunk_layers, p.experts_per_layer, p.has_mtp);
    if (n == 0u || n > 100000000ull)
    {
        return fail(StatusCode::invalid_argument, "expert profile table size is out of range", "hits");
    }
    // Accept either a dense flat array [uint64...] of length n or the sparse
    // object form [{"layer","is_mtp","expert_id","hits"}...]. The sparse form
    // rejects duplicate (layer,is_mtp,expert_id) keys and overflowing counts
    // instead of summing/saturating them.
    p.hits.assign(static_cast<size_t>(n), 0u);
    auto* hits = yyjson_obj_get(root, "hits");
    if (hits != nullptr && yyjson_is_arr(hits))
    {
        const size_t count = yyjson_arr_size(hits);
        if (count > static_cast<size_t>(n))
        {
            return fail(StatusCode::invalid_argument, "expert profile has too many hit entries", "hits");
        }
        bool all_uint = count > 0u;
        for (size_t i = 0u; i < count; ++i)
        {
            if (!yyjson_is_uint(yyjson_arr_get(hits, i))) { all_uint = false; break; }
        }
        if (all_uint)
        {
            if (count != static_cast<size_t>(n))
            {
                return fail(StatusCode::unvalidated, "expert profile hit array size does not match the geometry", "hits");
            }
            for (size_t i = 0u; i < count; ++i)
            {
                p.hits[i] = yyjson_get_uint(yyjson_arr_get(hits, i));
            }
        }
        else
        {
            // An empty array is the sparse representation of an all-zero
            // profile (serialize_expert_profile writes no entries when every
            // count is zero), so it leaves the zero-initialized hit table as is.
            // Sparse entries: each (layer, is_mtp, expert_id) key must appear
            // at most once, and the count must fit in uint64 without overflow.
            luisa::vector<uint8_t> seen(static_cast<size_t>(n), 0u);
            for (size_t i = 0u; i < count; ++i)
            {
                auto* e = yyjson_arr_get(hits, i);
                if (e == nullptr || !yyjson_is_obj(e))
                {
                    return fail(StatusCode::io_error, "expert profile hit entry is malformed", "hits");
                }
                uint32_t layer = 0u, expert = 0u;
                uint64_t hv = 0u;
                bool mtp = false;
                if (!read_u32_json(e, "layer", layer) || !read_u32_json(e, "expert_id", expert) ||
                    !read_u64_json(e, "hits", hv) || !read_bool_json(e, "is_mtp", mtp))
                {
                    return fail(StatusCode::io_error, "expert profile hit entry is malformed", "hits");
                }
                if ((!mtp && layer >= p.trunk_layers) || (mtp && (!p.has_mtp || layer != 0u)) ||
                    expert >= p.experts_per_layer)
                {
                    return fail(StatusCode::unvalidated, "expert profile hit entry is out of range", "hits");
                }
                const uint64_t idx = profile_index(p.trunk_layers, p.experts_per_layer, layer, mtp, expert);
                if (seen[static_cast<size_t>(idx)] != 0u)
                {
                    return fail(StatusCode::invalid_argument, "expert profile has a duplicate hit entry", "hits");
                }
                seen[static_cast<size_t>(idx)] = 1u;
                // A single entry cannot overflow uint64, but reject any slot
                // already carrying a count rather than saturating the sum.
                auto& slot = p.hits[static_cast<size_t>(idx)];
                if (slot > UINT64_MAX - hv)
                {
                    return fail(StatusCode::invalid_argument, "expert profile hit count overflow", "hits");
                }
                slot += hv;
            }
        }
    }
    else
    {
        return fail(StatusCode::io_error, "expert profile is missing the hits array", "hits");
    }
    if (auto s = p.validate_against(expected_geometry, expected_has_mtp, expected, policy); !s.ok())
    {
        return Result<Qwen4ExpertProfile>::failure(std::move(s));
    }
    // The remaining geometry fields of the profile are informational; keep the
    // expected geometry so later consumers agree.
    p.geometry = expected_geometry;
    return Result<Qwen4ExpertProfile>::success(std::move(p));
}

Result<luisa::string> serialize_expert_profile(const Qwen4ExpertProfile& profile) noexcept
{
    yyjson_mut_doc* doc = yyjson_mut_doc_new(nullptr);
    if (doc == nullptr)
    {
        return Result<luisa::string>::failure(
            Status::error(StatusCode::out_of_memory, "cannot allocate the profile JSON document", "yyjson")
        );
    }
    auto* root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_uint(doc, root, "schema_version", profile.schema_version);
    auto* cp = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_val(doc, root, "checkpoint", cp);
    yyjson_mut_obj_add_uint(doc, cp, "hash", profile.checkpoint.hash);
    yyjson_mut_obj_add_uint(doc, cp, "tensor_count", profile.checkpoint.tensor_count);
    auto* geom = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_val(doc, root, "geometry", geom);
    yyjson_mut_obj_add_uint(doc, geom, "num_layers", profile.trunk_layers);
    yyjson_mut_obj_add_uint(doc, geom, "experts_per_layer", profile.experts_per_layer);
    yyjson_mut_obj_add_uint(doc, geom, "moe_top_k", profile.geometry.moe_top_k);
    yyjson_mut_obj_add_uint(doc, geom, "hidden_size", profile.geometry.hidden_size);
    yyjson_mut_obj_add_uint(doc, geom, "moe_intermediate_size", profile.geometry.moe_intermediate_size);
    yyjson_mut_obj_add_uint(doc, geom, "vocab_size", profile.geometry.vocab_size);
    yyjson_mut_obj_add_bool(doc, root, "has_mtp", profile.has_mtp);
    yyjson_mut_obj_add_strn(doc, root, "source_backend", profile.source_backend.data(), profile.source_backend.size());
    yyjson_mut_obj_add_strn(doc, root, "source_weight_format", profile.source_weight_format.data(), profile.source_weight_format.size());
    yyjson_mut_obj_add_strn(doc, root, "source_note", profile.source_note.data(), profile.source_note.size());
    // Sparse entries only (hits > 0), deterministic order (canonical index).
    auto* hits = yyjson_mut_arr(doc);
    yyjson_mut_obj_add_val(doc, root, "hits", hits);
    for (uint32_t layer = 0u; layer < profile.trunk_layers; ++layer)
    {
        for (uint32_t e = 0u; e < profile.experts_per_layer; ++e)
        {
            const auto h = profile.hit_at(layer, false, e);
            if (h == 0u) { continue; }
            auto* entry = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_uint(doc, entry, "layer", layer);
            yyjson_mut_obj_add_bool(doc, entry, "is_mtp", false);
            yyjson_mut_obj_add_uint(doc, entry, "expert_id", e);
            yyjson_mut_obj_add_uint(doc, entry, "hits", h);
            yyjson_mut_arr_add_val(hits, entry);
        }
    }
    if (profile.has_mtp)
    {
        for (uint32_t e = 0u; e < profile.experts_per_layer; ++e)
        {
            const auto h = profile.hit_at(0u, true, e);
            if (h == 0u) { continue; }
            auto* entry = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_uint(doc, entry, "layer", 0u);
            yyjson_mut_obj_add_bool(doc, entry, "is_mtp", true);
            yyjson_mut_obj_add_uint(doc, entry, "expert_id", e);
            yyjson_mut_obj_add_uint(doc, entry, "hits", h);
            yyjson_mut_arr_add_val(hits, entry);
        }
    }
    size_t len = 0u;
    char* json = yyjson_mut_write(doc, YYJSON_WRITE_PRETTY | YYJSON_WRITE_NEWLINE_AT_END, &len);
    if (json == nullptr)
    {
        yyjson_mut_doc_free(doc);
        return Result<luisa::string>::failure(
            Status::error(StatusCode::out_of_memory, "cannot serialize the profile JSON", "yyjson")
        );
    }
    luisa::string out{json, len};
    std::free(json);
    yyjson_mut_doc_free(doc);
    return Result<luisa::string>::success(std::move(out));
}

Result<Qwen4ExpertProfile> load_expert_profile(
    const luisa::filesystem::path& path,
    const Qwen4Geometry& expected_geometry, bool expected_has_mtp,
    Qwen4CheckpointFingerprint expected,
    Qwen4ProfileValidationPolicy policy
) noexcept
{
    luisa::string text;
    if (!read_file_text(path, text))
    {
        return Result<Qwen4ExpertProfile>::failure(
            Status::error(StatusCode::io_error, "cannot read the expert profile file", path.string().c_str())
        );
    }
    return parse_expert_profile(luisa::string_view{text.data(), text.size()},
                                expected_geometry, expected_has_mtp, expected, policy);
}

namespace
{

struct TempFileGuard
{
    luisa::filesystem::path path;
    bool active{false};
    ~TempFileGuard() noexcept
    {
        if (active && !path.empty())
        {
            std::error_code ec;
            luisa::filesystem::remove(path, ec);
        }
    }
};

// Write `bytes` into a fresh sibling temporary file with an exclusive create
// and commit it to storage. Returns the created path in `out_tmp` on success.
[[nodiscard]] Status write_unique_temp_file(
    const luisa::filesystem::path& path, luisa::string_view bytes,
    luisa::filesystem::path& out_tmp, bool& created
) noexcept
{
    created = false;
    constexpr int kMaxAttempts = 32;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt)
    {
        luisa::filesystem::path tmp = unique_temp_path(path);
#ifdef _WIN32
        // CREATE_NEW fails when the path already exists, so a retry never
        // clobbers an unrelated or stale temporary file.
        HANDLE h = ::CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE)
        {
            const DWORD err = ::GetLastError();
            if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS)
            {
                continue; // extremely unlikely suffix collision
            }
            return Status::error(StatusCode::io_error, "cannot create the temporary profile file", tmp.string().c_str());
        }
        const char* data = bytes.data();
        size_t remaining = bytes.size();
        bool write_ok = true;
        while (remaining > 0u)
        {
            DWORD chunk = static_cast<DWORD>(std::min<size_t>(remaining, 1u << 20));
            DWORD done = 0u;
            if (::WriteFile(h, data, chunk, &done, nullptr) == 0 || done == 0u)
            {
                write_ok = false;
                break;
            }
            data += done;
            remaining -= done;
        }
        bool commit_ok = write_ok && ::FlushFileBuffers(h) != 0;
        if (::CloseHandle(h) == 0) { commit_ok = false; }
        if (!commit_ok)
        {
            ::DeleteFileW(tmp.c_str());
            return Status::error(StatusCode::io_error, "failed to write the temporary profile file", tmp.string().c_str());
        }
#else
        const int raw_fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
        if (raw_fd < 0)
        {
            if (errno == EEXIST) { continue; }
            return Status::error(StatusCode::io_error, "cannot create the temporary profile file", tmp.string().c_str());
        }
        const char* data = bytes.data();
        size_t remaining = bytes.size();
        bool write_ok = true;
        while (remaining > 0u)
        {
            const ssize_t n = ::write(raw_fd, data, remaining);
            if (n < 0)
            {
                if (errno == EINTR) { continue; }
                write_ok = false;
                break;
            }
            data += n;
            remaining -= static_cast<size_t>(n);
        }
        bool commit_ok = write_ok && ::fsync(raw_fd) == 0;
        if (::close(raw_fd) != 0) { commit_ok = false; }
        if (!commit_ok)
        {
            ::unlink(tmp.c_str());
            return Status::error(StatusCode::io_error, "failed to write the temporary profile file", tmp.string().c_str());
        }
#endif
        out_tmp = std::move(tmp);
        created = true;
        return Status::success();
    }
    return Status::error(StatusCode::io_error, "cannot allocate a unique temporary profile file name", path.string().c_str());
}

} // namespace

Status save_expert_profile_atomic(
    const luisa::filesystem::path& path,
    const Qwen4ExpertProfile& profile
) noexcept
{
    auto json = serialize_expert_profile(profile);
    if (!json.ok()) { return std::move(json.status); }
    luisa::filesystem::path tmp_path;
    bool created = false;
    if (auto s = write_unique_temp_file(path, luisa::string_view{*json.value}, tmp_path, created); !s.ok())
    {
        return std::move(s);
    }
    TempFileGuard guard{std::move(tmp_path), created};
    // Atomic replace. Windows uses MoveFileExW(MOVEFILE_REPLACE_EXISTING |
    // MOVEFILE_WRITE_THROUGH), which atomically replaces an existing
    // destination (and fails without touching it when the destination is
    // locked or otherwise unreplaceable). POSIX rename() replaces atomically
    // on the same filesystem (the temporary file is a sibling). The previous
    // destination is never removed before a successful replacement.
#ifdef _WIN32
    if (::MoveFileExW(guard.path.c_str(), path.c_str(),
                      MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) == 0)
    {
        const DWORD err = ::GetLastError();
        char detail[64];
        std::snprintf(detail, sizeof(detail), "%s (win32=%lu)", path.string().c_str(),
                      static_cast<unsigned long>(err));
        return Status::error(StatusCode::io_error, "failed to replace the expert profile file", detail);
    }
#else
    if (::rename(guard.path.c_str(), path.c_str()) != 0)
    {
        const int err = errno;
        char detail[64];
        std::snprintf(detail, sizeof(detail), "%s (errno=%d)", path.string().c_str(), err);
        return Status::error(StatusCode::io_error, "failed to replace the expert profile file", detail);
    }
#endif
    guard.active = false; // moved into place; nothing to clean up
    return Status::success();
}

luisa::vector<Qwen4HotExpertRank> qwen4_rank_hot_experts(
    const Qwen4ExpertProfile& profile, uint32_t layer, bool is_mtp
) noexcept
{
    luisa::vector<Qwen4HotExpertRank> out;
    if (profile.experts_per_layer == 0u) { return out; }
    if ((!is_mtp && layer >= profile.trunk_layers) || (is_mtp && (!profile.has_mtp || layer != 0u)))
    {
        return out;
    }
    out.reserve(profile.experts_per_layer);
    for (uint32_t e = 0u; e < profile.experts_per_layer; ++e)
    {
        const auto h = profile.hit_at(layer, is_mtp, e);
        out.push_back(Qwen4HotExpertRank{e, h});
    }
    std::sort(out.begin(), out.end(), [](const Qwen4HotExpertRank& a, const Qwen4HotExpertRank& b) noexcept {
        if (a.hits != b.hits) { return a.hits > b.hits; }
        return a.expert_id < b.expert_id;
    });
    return out;
}

}// namespace luisa::qwen4