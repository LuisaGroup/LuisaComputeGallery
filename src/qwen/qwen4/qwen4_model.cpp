// Qwen4-35B-A3B engine layer -- checkpoint contract implementation.
// Strict fail-closed validation; no exceptions, no RTTI.
#include "qwen4/qwen4_model.h"

#include <algorithm>
#include <cstring>

#include <luisa/core/logging.h>

namespace luisa::qwen4 {
namespace {

using luisa::qwen::GgufReader;
using luisa::qwen::GgufTensorInfo;
using luisa::qwen::GgufTensorType;

// ---------------------------------------------------------------------------
// Role table
// ---------------------------------------------------------------------------
enum class RoleClass : uint8_t {
    global,    // fixed name, layer == kQwen4GlobalLayer
    layer_all, // every trunk layer (HC + MoE persistent)
    layer_ple, // only geometry.ple_layer
    layer_gdn, // GDN layers
    layer_qsa, // QSA layers
    mtp,       // "mtp."-prefixed single-layer roles
};

struct RoleInfo {
    luisa::string_view name;
    luisa::string_view fragment;
    RoleClass cls;
};

constexpr RoleInfo kRoleInfos[] = {
    // global
    {"token_embd", "token_embd.weight", RoleClass::global},
    {"lm_head", "output.weight", RoleClass::global},
    {"final_hc_norm", "final_hc_norm.weight", RoleClass::global},
    {"final_hc_down", "final_hc_down.weight", RoleClass::global},
    {"final_hc_up", "final_hc_up.weight", RoleClass::global},
    // per-layer hyper-connections
    {"attn_hc_norm", "attn_hc_norm.weight", RoleClass::layer_all},
    {"attn_hc_down", "attn_hc_down.weight", RoleClass::layer_all},
    {"attn_hc_up", "attn_hc_up.weight", RoleClass::layer_all},
    {"attn_hc_inject", "attn_hc_inject.weight", RoleClass::layer_all},
    {"moe_hc_norm", "moe_hc_norm.weight", RoleClass::layer_all},
    {"moe_hc_down", "moe_hc_down.weight", RoleClass::layer_all},
    {"moe_hc_up", "moe_hc_up.weight", RoleClass::layer_all},
    {"moe_hc_inject", "moe_hc_inject.weight", RoleClass::layer_all},
    // PLE (layer == geometry.ple_layer)
    {"ple_k_proj", "ple_k_proj.weight", RoleClass::layer_ple},
    {"ple_v_proj", "ple_v_proj.weight", RoleClass::layer_ple},
    {"ple_k_norm", "ple_k_norm.weight", RoleClass::layer_ple},
    {"ple_v_norm", "ple_v_norm.weight", RoleClass::layer_ple},
    {"ple_conv_norm", "ple_conv_norm.weight", RoleClass::layer_ple},
    {"ple_conv_weight", "ple_conv1d.weight", RoleClass::layer_ple},
    // GDN
    {"gdn_qkv_proj", "gdn_qkv.weight", RoleClass::layer_gdn},
    {"gdn_z_proj", "gdn_z.weight", RoleClass::layer_gdn},
    {"gdn_b_proj", "gdn_b.weight", RoleClass::layer_gdn},
    {"gdn_a_proj", "gdn_a.weight", RoleClass::layer_gdn},
    {"gdn_conv1d_weight", "gdn_conv1d.weight", RoleClass::layer_gdn},
    {"gdn_a_log", "gdn_a_log", RoleClass::layer_gdn},
    {"gdn_dt_bias", "gdn_dt.bias", RoleClass::layer_gdn},
    {"gdn_out_norm", "gdn_out_norm.weight", RoleClass::layer_gdn},
    {"gdn_out_proj", "gdn_out.weight", RoleClass::layer_gdn},
    // QSA
    {"qsa_q_gate_proj", "qsa_q_gate.weight", RoleClass::layer_qsa},
    {"qsa_k_proj", "qsa_k.weight", RoleClass::layer_qsa},
    {"qsa_v_proj", "qsa_v.weight", RoleClass::layer_qsa},
    {"qsa_q_norm", "qsa_q_norm.weight", RoleClass::layer_qsa},
    {"qsa_k_norm", "qsa_k_norm.weight", RoleClass::layer_qsa},
    {"qsa_o_proj", "qsa_o.weight", RoleClass::layer_qsa},
    {"qsa_idx_proj", "qsa_idx.weight", RoleClass::layer_qsa},
    {"qsa_idx_q_norm", "qsa_idx_q_norm.weight", RoleClass::layer_qsa},
    {"qsa_idx_k_norm", "qsa_idx_k_norm.weight", RoleClass::layer_qsa},
    // MoE persistent
    {"moe_router", "moe_router.weight", RoleClass::layer_all},
    {"moe_shared_gate_proj", "moe_shared_gate.weight", RoleClass::layer_all},
    {"moe_shared_up_proj", "moe_shared_up.weight", RoleClass::layer_all},
    {"moe_shared_down_proj", "moe_shared_down.weight", RoleClass::layer_all},
    {"moe_shared_expert_gate", "moe_shared_expert_gate.weight", RoleClass::layer_all},
    // MTP
    {"mtp_fc_hidden_norm", "mtp.fc_hidden_norm.weight", RoleClass::mtp},
    {"mtp_fc_emb_norm", "mtp.fc_emb_norm.weight", RoleClass::mtp},
    {"mtp_fc_hidden", "mtp.fc_hidden.weight", RoleClass::mtp},
    {"mtp_fc_embedding", "mtp.fc_embedding.weight", RoleClass::mtp},
    {"mtp_attn_hc_norm", "mtp.attn_hc_norm.weight", RoleClass::mtp},
    {"mtp_attn_hc_down", "mtp.attn_hc_down.weight", RoleClass::mtp},
    {"mtp_attn_hc_up", "mtp.attn_hc_up.weight", RoleClass::mtp},
    {"mtp_attn_hc_inject", "mtp.attn_hc_inject.weight", RoleClass::mtp},
    {"mtp_qsa_q_gate_proj", "mtp.qsa_q_gate.weight", RoleClass::mtp},
    {"mtp_qsa_k_proj", "mtp.qsa_k.weight", RoleClass::mtp},
    {"mtp_qsa_v_proj", "mtp.qsa_v.weight", RoleClass::mtp},
    {"mtp_qsa_q_norm", "mtp.qsa_q_norm.weight", RoleClass::mtp},
    {"mtp_qsa_k_norm", "mtp.qsa_k_norm.weight", RoleClass::mtp},
    {"mtp_qsa_o_proj", "mtp.qsa_o.weight", RoleClass::mtp},
    {"mtp_qsa_idx_proj", "mtp.qsa_idx.weight", RoleClass::mtp},
    {"mtp_qsa_idx_q_norm", "mtp.qsa_idx_q_norm.weight", RoleClass::mtp},
    {"mtp_qsa_idx_k_norm", "mtp.qsa_idx_k_norm.weight", RoleClass::mtp},
    {"mtp_moe_hc_norm", "mtp.moe_hc_norm.weight", RoleClass::mtp},
    {"mtp_moe_hc_down", "mtp.moe_hc_down.weight", RoleClass::mtp},
    {"mtp_moe_hc_up", "mtp.moe_hc_up.weight", RoleClass::mtp},
    {"mtp_moe_hc_inject", "mtp.moe_hc_inject.weight", RoleClass::mtp},
    {"mtp_moe_router", "mtp.moe_router.weight", RoleClass::mtp},
    {"mtp_moe_shared_gate_proj", "mtp.moe_shared_gate.weight", RoleClass::mtp},
    {"mtp_moe_shared_up_proj", "mtp.moe_shared_up.weight", RoleClass::mtp},
    {"mtp_moe_shared_down_proj", "mtp.moe_shared_down.weight", RoleClass::mtp},
    {"mtp_moe_shared_expert_gate", "mtp.moe_shared_expert_gate.weight", RoleClass::mtp},
    {"mtp_final_hc_norm", "mtp.final_hc_norm.weight", RoleClass::mtp},
    {"mtp_final_hc_down", "mtp.final_hc_down.weight", RoleClass::mtp},
    {"mtp_final_hc_up", "mtp.final_hc_up.weight", RoleClass::mtp},
};
static_assert(sizeof(kRoleInfos) / sizeof(kRoleInfos[0]) ==
              static_cast<size_t>(Qwen4TensorRole::count));

[[nodiscard]] constexpr const RoleInfo &role_info(Qwen4TensorRole role) noexcept {
    return kRoleInfos[static_cast<size_t>(role)];
}

[[nodiscard]] constexpr bool role_is_conv(Qwen4TensorRole role) noexcept {
    return role == Qwen4TensorRole::gdn_conv1d_weight || role == Qwen4TensorRole::ple_conv_weight;
}

}// namespace

[[nodiscard]] luisa::string_view qwen4_tensor_role_name(Qwen4TensorRole role) noexcept {
    if (static_cast<size_t>(role) >= static_cast<size_t>(Qwen4TensorRole::count)) {
        return "unknown";
    }
    return role_info(role).name;
}

[[nodiscard]] luisa::string qwen4_persistent_tensor_name(Qwen4TensorRole role, uint32_t layer) {
    if (static_cast<size_t>(role) >= static_cast<size_t>(Qwen4TensorRole::count)) { return {}; }
    const auto &info = role_info(role);
    luisa::string out;
    switch (info.cls) {
        case RoleClass::global:
            out = info.fragment;
            break;
        case RoleClass::mtp:
            out = info.fragment;
            break;
        default: {
            if (layer == kQwen4GlobalLayer) { return {}; }
            out = "blk.";
            out += std::to_string(layer);
            out += ".";
            out += info.fragment;
            break;
        }
    }
    return out;
}

[[nodiscard]] luisa::string qwen4_routed_expert_tensor_name(uint32_t layer, bool is_mtp,
                                                            uint32_t expert_id,
                                                            luisa::string_view part) {
    if (part != "gate" && part != "up" && part != "down") { return {}; }
    luisa::string out;
    if (is_mtp) {
        out = "mtp.expert.";
    } else {
        out = "blk.";
        out += std::to_string(layer);
        out += ".expert.";
    }
    out += std::to_string(expert_id);
    out += ".";
    out += part;
    out += ".weight";
    return out;
}

[[nodiscard]] std::pair<uint64_t, uint64_t>
qwen4_persistent_tensor_shape(Qwen4TensorRole role, const Qwen4Geometry &g) noexcept {
    const uint64_t H = g.hidden_size;
    const uint64_t C = g.hc_streams;
    const uint64_t B = g.hc_bottleneck;
    const uint64_t SW = C * H;
    switch (role) {
        case Qwen4TensorRole::token_embd:
        case Qwen4TensorRole::lm_head: return {g.vocab_size, H};
        case Qwen4TensorRole::final_hc_norm: return {SW, 1u};
        case Qwen4TensorRole::final_hc_down: return {B, SW};
        case Qwen4TensorRole::final_hc_up: return {SW, B};
        case Qwen4TensorRole::attn_hc_norm:
        case Qwen4TensorRole::moe_hc_norm: return {SW, 1u};
        case Qwen4TensorRole::attn_hc_down:
        case Qwen4TensorRole::moe_hc_down: return {B, SW};
        case Qwen4TensorRole::attn_hc_up:
        case Qwen4TensorRole::moe_hc_up: return {SW, B};
        case Qwen4TensorRole::attn_hc_inject:
        case Qwen4TensorRole::moe_hc_inject: return {C, SW};
        case Qwen4TensorRole::ple_k_proj: return {SW, g.ple_embed_dim()};
        case Qwen4TensorRole::ple_v_proj: return {H, g.ple_embed_dim()};
        case Qwen4TensorRole::ple_k_norm:
        case Qwen4TensorRole::ple_v_norm: return {H, 1u};
        case Qwen4TensorRole::ple_conv_norm: return {SW, 1u};
        case Qwen4TensorRole::ple_conv_weight: return {SW, g.ple_conv_kernel};
        case Qwen4TensorRole::gdn_qkv_proj: return {g.gdn_qkv_dim(), H};
        case Qwen4TensorRole::gdn_z_proj: return {g.gdn_v_dim(), H};
        case Qwen4TensorRole::gdn_b_proj:
        case Qwen4TensorRole::gdn_a_proj: return {g.gdn_v_heads, H};
        case Qwen4TensorRole::gdn_conv1d_weight: return {g.gdn_qkv_dim(), g.gdn_conv_kernel};
        case Qwen4TensorRole::gdn_a_log:
        case Qwen4TensorRole::gdn_dt_bias: return {g.gdn_v_heads, 1u};
        case Qwen4TensorRole::gdn_out_norm: return {g.gdn_head_dim, 1u};
        case Qwen4TensorRole::gdn_out_proj: return {H, g.gdn_v_dim()};
        case Qwen4TensorRole::qsa_q_gate_proj: return {2u * g.qsa_q_dim(), H};
        case Qwen4TensorRole::qsa_k_proj:
        case Qwen4TensorRole::qsa_v_proj: return {g.qsa_kv_dim(), H};
        case Qwen4TensorRole::qsa_q_norm:
        case Qwen4TensorRole::qsa_k_norm: return {g.qsa_head_dim, 1u};
        case Qwen4TensorRole::qsa_o_proj: return {H, g.qsa_q_dim()};
        case Qwen4TensorRole::qsa_idx_proj: return {g.qsa_idx_dim(), H};
        case Qwen4TensorRole::qsa_idx_q_norm:
        case Qwen4TensorRole::qsa_idx_k_norm: return {g.qsa_idx_head_dim, 1u};
        case Qwen4TensorRole::moe_router: return {g.moe_num_experts, H};
        case Qwen4TensorRole::moe_shared_gate_proj:
        case Qwen4TensorRole::moe_shared_up_proj: return {g.moe_shared_intermediate_size, H};
        case Qwen4TensorRole::moe_shared_down_proj: return {H, g.moe_shared_intermediate_size};
        case Qwen4TensorRole::moe_shared_expert_gate: return {1u, H};
        case Qwen4TensorRole::mtp_fc_hidden_norm: return {SW, 1u};
        case Qwen4TensorRole::mtp_fc_emb_norm: return {H, 1u};
        case Qwen4TensorRole::mtp_fc_hidden: return {H, SW};
        case Qwen4TensorRole::mtp_fc_embedding: return {H, H};
        case Qwen4TensorRole::mtp_attn_hc_norm:
        case Qwen4TensorRole::mtp_moe_hc_norm: return {SW, 1u};
        case Qwen4TensorRole::mtp_attn_hc_down:
        case Qwen4TensorRole::mtp_moe_hc_down: return {B, SW};
        case Qwen4TensorRole::mtp_attn_hc_up:
        case Qwen4TensorRole::mtp_moe_hc_up: return {SW, B};
        case Qwen4TensorRole::mtp_attn_hc_inject:
        case Qwen4TensorRole::mtp_moe_hc_inject: return {C, SW};
        case Qwen4TensorRole::mtp_qsa_q_gate_proj: return {2u * g.qsa_q_dim(), H};
        case Qwen4TensorRole::mtp_qsa_k_proj:
        case Qwen4TensorRole::mtp_qsa_v_proj: return {g.qsa_kv_dim(), H};
        case Qwen4TensorRole::mtp_qsa_q_norm:
        case Qwen4TensorRole::mtp_qsa_k_norm: return {g.qsa_head_dim, 1u};
        case Qwen4TensorRole::mtp_qsa_o_proj: return {H, g.qsa_q_dim()};
        case Qwen4TensorRole::mtp_qsa_idx_proj: return {g.qsa_idx_dim(), H};
        case Qwen4TensorRole::mtp_qsa_idx_q_norm:
        case Qwen4TensorRole::mtp_qsa_idx_k_norm: return {g.qsa_idx_head_dim, 1u};
        case Qwen4TensorRole::mtp_moe_router: return {g.moe_num_experts, H};
        case Qwen4TensorRole::mtp_moe_shared_gate_proj:
        case Qwen4TensorRole::mtp_moe_shared_up_proj: return {g.moe_shared_intermediate_size, H};
        case Qwen4TensorRole::mtp_moe_shared_down_proj: return {H, g.moe_shared_intermediate_size};
        case Qwen4TensorRole::mtp_moe_shared_expert_gate: return {1u, H};
        case Qwen4TensorRole::mtp_final_hc_norm: return {SW, 1u};
        case Qwen4TensorRole::mtp_final_hc_down: return {B, SW};
        case Qwen4TensorRole::mtp_final_hc_up: return {SW, B};
        case Qwen4TensorRole::count: break;
    }
    return {0u, 0u};
}

[[nodiscard]] luisa::vector<Qwen4RequiredTensor>
qwen4_required_persistent_tensors(const Qwen4Geometry &g, bool include_mtp) noexcept {
    luisa::vector<Qwen4RequiredTensor> out;
    const auto append = [&](Qwen4TensorRole role, uint32_t layer) {
        Qwen4RequiredTensor t;
        t.role = role;
        t.layer = layer;
        t.scope = role_info(role).cls == RoleClass::mtp ? Qwen4TensorScope::mtp
                                                        : Qwen4TensorScope::trunk;
        const auto [rows, cols] = qwen4_persistent_tensor_shape(role, g);
        t.rows = rows;
        t.cols = cols;
        t.is_matrix = cols > 1u && !role_is_conv(role);
        if (role_is_conv(role)) {
            // Depthwise conv: GGUF ne order {kernel, channels}.
            t.dims = {cols, rows};
        } else if (cols == 1u) {
            t.dims = {rows};
        } else {
            // Matrix: GGUF ne order {K, N}.
            t.dims = {cols, rows};
        }
        out.emplace_back(std::move(t));
    };
    // Globals first (enum order).
    for (size_t i = 0; i < static_cast<size_t>(Qwen4TensorRole::count); ++i) {
        const auto role = static_cast<Qwen4TensorRole>(i);
        if (role_info(role).cls == RoleClass::global) { append(role, kQwen4GlobalLayer); }
    }
    // Then per-layer roles in layer order (role enum order within a layer).
    for (uint32_t layer = 0u; layer < g.num_layers; ++layer) {
        for (size_t i = 0; i < static_cast<size_t>(Qwen4TensorRole::count); ++i) {
            const auto role = static_cast<Qwen4TensorRole>(i);
            const auto cls = role_info(role).cls;
            bool applies = false;
            switch (cls) {
                case RoleClass::layer_all: applies = true; break;
                case RoleClass::layer_ple: applies = layer == g.ple_layer; break;
                case RoleClass::layer_gdn: applies = g.is_gdn_layer(layer); break;
                case RoleClass::layer_qsa: applies = g.is_qsa_layer(layer); break;
                default: break;
            }
            if (applies) { append(role, layer); }
        }
    }
    // Then MTP (single pseudo-layer).
    if (include_mtp) {
        for (size_t i = 0; i < static_cast<size_t>(Qwen4TensorRole::count); ++i) {
            const auto role = static_cast<Qwen4TensorRole>(i);
            if (role_info(role).cls == RoleClass::mtp) { append(role, kQwen4GlobalLayer); }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// GgufSplitSet
// ---------------------------------------------------------------------------
[[nodiscard]] const GgufTensorInfo *GgufSplitSet::ple_tensor() const noexcept {
    return _ple_reader != nullptr ? _ple_reader->find(kQwen4PleTensorName) : nullptr;
}

[[nodiscard]] std::pair<GgufReader *, const GgufTensorInfo *>
GgufSplitSet::find_tensor(luisa::string_view name) noexcept {
    if (_primary != nullptr) {
        if (const auto *t = _primary->find(name); t != nullptr) { return {_primary.get(), t}; }
    }
    if (_ple_reader != nullptr && _ple_reader != _primary.get()) {
        if (const auto *t = _ple_reader->find(name); t != nullptr) { return {_ple_reader, t}; }
    }
    return {nullptr, nullptr};
}

[[nodiscard]] Result<GgufSplitSet> GgufSplitSet::open(
    const luisa::filesystem::path &model_path, const luisa::filesystem::path &ple_override_path) {
    auto primary_res = GgufReader::open(model_path);
    if (!primary_res.ok()) { return Result<GgufSplitSet>::failure(std::move(primary_res.status)); }
    GgufSplitSet out;
    out._primary = std::move(*primary_res.value);
    GgufReader &primary = *out._primary;
    const auto split_count = primary.meta_u64("split.count");
    const auto split_no = primary.meta_u64("split.no");

    // ---- explicit --ple override: always wins, split 2 is skipped cleanly ----
    if (!ple_override_path.empty()) {
        auto ple_res = GgufReader::open(ple_override_path);
        if (!ple_res.ok()) {
            return Result<GgufSplitSet>::failure(
                StatusCode::io_error,
                "cannot open --ple override: " + ple_res.status.message,
                luisa::to_string(ple_override_path));
        }
        if ((*ple_res.value)->find(kQwen4PleTensorName) == nullptr) {
            return Result<GgufSplitSet>::failure(
                StatusCode::not_found, "--ple override lacks per_layer_token_embd.weight",
                luisa::to_string(ple_override_path));
        }
        out._ple_owned = std::move(*ple_res.value);
        out._ple_reader = out._ple_owned.get();
        out._ple_is_override = true;
        if (split_count.value_or(1u) > 1u) {
            LUISA_INFO("qwen4: --ple override supplied; the bundled split-2 table file is skipped");
        }
        return Result<GgufSplitSet>::success(std::move(out));
    }

    if (split_count.value_or(1u) > 1u) {
        // Multi-file checkpoint: this must be split 1 of exactly 2.
        if (*split_count != 2u) {
            return Result<GgufSplitSet>::failure(
                StatusCode::unsupported, "only two-file GGUF splits are supported",
                luisa::to_string(model_path));
        }
        if (split_no.value_or(0u) != 0u) {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "model path is not split 1 of the set (pass the -00001-of-00002 file)",
                luisa::to_string(model_path));
        }
        const auto filename = luisa::to_string(model_path.filename());
        const auto pos = filename.find("-00001-of-");
        if (pos == luisa::string::npos) {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "split checkpoint filename does not follow the -00001-of-00002 pattern",
                luisa::to_string(model_path));
        }
        luisa::string sibling_name = filename;
        sibling_name.replace(pos, 10u, "-00002-of-");
        luisa::filesystem::path sibling_path;
        if (!luisa::path_from_narrow(sibling_name, sibling_path)) {
            return Result<GgufSplitSet>::failure(StatusCode::invalid_argument,
                                                 "cannot derive the split-2 sibling path",
                                                 luisa::to_string(model_path));
        }
        sibling_path = model_path.parent_path() / sibling_path.filename();
        std::error_code ec;
        if (!luisa::filesystem::exists(sibling_path, ec)) {
            return Result<GgufSplitSet>::failure(
                StatusCode::not_found,
                "GGUF split 2 (per_layer_token_embd.weight) is missing; pass --ple <file> to "
                "supply a standalone table",
                luisa::to_string(sibling_path));
        }
        auto ple_res = GgufReader::open(sibling_path);
        if (!ple_res.ok()) { return Result<GgufSplitSet>::failure(std::move(ple_res.status)); }
        const auto ple_no = (*ple_res.value)->meta_u64("split.no");
        const auto ple_count = (*ple_res.value)->meta_u64("split.count");
        if (ple_no.value_or(0u) != 1u || ple_count.value_or(0u) != 2u) {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "split-2 file has inconsistent split.no/split.count metadata",
                luisa::to_string(sibling_path));
        }
        if ((*ple_res.value)->find(kQwen4PleTensorName) == nullptr) {
            return Result<GgufSplitSet>::failure(
                StatusCode::not_found, "split-2 file lacks per_layer_token_embd.weight",
                luisa::to_string(sibling_path));
        }
        out._ple_owned = std::move(*ple_res.value);
        out._ple_reader = out._ple_owned.get();
        return Result<GgufSplitSet>::success(std::move(out));
    }

    // Single-file checkpoint: the table must live inside it.
    if (primary.find(kQwen4PleTensorName) != nullptr) {
        out._ple_reader = &primary;
        return Result<GgufSplitSet>::success(std::move(out));
    }
    return Result<GgufSplitSet>::failure(
        StatusCode::not_found,
        "checkpoint has no per_layer_token_embd.weight; pass --ple <file> to supply a "
        "standalone table",
        luisa::to_string(model_path));
}

// ---------------------------------------------------------------------------
// Qwen4Model::load
// ---------------------------------------------------------------------------
namespace {

// Geometry metadata keys written by the mock GGUF writer. When NONE of them is
// present the canonical defaults apply; when ANY is present the full set is
// required (fail closed on a partial set).
[[nodiscard]] Result<Qwen4Geometry> geometry_from_gguf(const GgufReader &reader) {
    bool any = false;
    for (const auto &[key, value] : reader.metadata_entries()) {
        if (key.starts_with("qwen4.")) {
            any = true;
            break;
        }
    }
    if (!any) { return Result<Qwen4Geometry>::success(Qwen4Geometry::canonical()); }
    Qwen4Geometry g;
    const auto get_u32 = [&](const char *key, uint32_t &dst) -> Status {
        const auto v = reader.meta_u64(key);
        if (!v.has_value() || *v > UINT32_MAX) {
            return Status::error(StatusCode::not_found,
                                 "missing or invalid Qwen4 geometry metadata key", key);
        }
        dst = static_cast<uint32_t>(*v);
        return Status::success();
    };
    Status st = Status::success();
    const auto step = [&](const char *key, uint32_t &dst) {
        if (st.ok()) { st = get_u32(key, dst); }
    };
    step("qwen4.hidden_size", g.hidden_size);
    step("qwen4.hc_streams", g.hc_streams);
    step("qwen4.hc_bottleneck", g.hc_bottleneck);
    step("qwen4.num_layers", g.num_layers);
    step("qwen4.qsa_interval", g.qsa_interval);
    step("qwen4.ple_layer", g.ple_layer);
    step("qwen4.vocab_size", g.vocab_size);
    step("qwen4.gdn_qk_heads", g.gdn_qk_heads);
    step("qwen4.gdn_v_heads", g.gdn_v_heads);
    step("qwen4.gdn_head_dim", g.gdn_head_dim);
    step("qwen4.gdn_conv_kernel", g.gdn_conv_kernel);
    step("qwen4.qsa_q_heads", g.qsa_q_heads);
    step("qwen4.qsa_kv_heads", g.qsa_kv_heads);
    step("qwen4.qsa_head_dim", g.qsa_head_dim);
    step("qwen4.qsa_rope_dims", g.qsa_rope_dims);
    step("qwen4.qsa_idx_q_heads", g.qsa_idx_q_heads);
    step("qwen4.qsa_idx_head_dim", g.qsa_idx_head_dim);
    step("qwen4.qsa_block_size", g.qsa_block_size);
    step("qwen4.qsa_top_k_blocks", g.qsa_top_k_blocks);
    step("qwen4.moe_num_experts", g.moe_num_experts);
    step("qwen4.moe_top_k", g.moe_top_k);
    step("qwen4.moe_intermediate_size", g.moe_intermediate_size);
    step("qwen4.moe_shared_intermediate_size", g.moe_shared_intermediate_size);
    step("qwen4.ple_bigram_heads", g.ple_bigram_heads);
    step("qwen4.ple_trigram_heads", g.ple_trigram_heads);
    step("qwen4.ple_head_dim", g.ple_head_dim);
    step("qwen4.ple_conv_kernel", g.ple_conv_kernel);
    step("qwen4.ple_conv_dilation", g.ple_conv_dilation);
    if (!st.ok()) { return Result<Qwen4Geometry>::failure(std::move(st)); }
    if (const auto v = reader.meta_u64("qwen4.max_context_native"); v.has_value()) {
        g.max_context_native = *v;
    } else {
        return Result<Qwen4Geometry>::failure(StatusCode::not_found,
                                              "missing Qwen4 geometry metadata key",
                                              "qwen4.max_context_native");
    }
    if (const auto v = reader.meta_u64("qwen4.ple_table_rows"); v.has_value()) {
        g.ple_table_rows = *v;
    } else {
        return Result<Qwen4Geometry>::failure(StatusCode::not_found,
                                              "missing Qwen4 geometry metadata key",
                                              "qwen4.ple_table_rows");
    }
    if (const auto v = reader.meta_bool("qwen4.has_mtp"); v.has_value()) {
        g.has_mtp = *v;
    } else if (const auto v = reader.meta_u64("qwen4.has_mtp"); v.has_value()) {
        g.has_mtp = *v != 0u;
    } else {
        return Result<Qwen4Geometry>::failure(StatusCode::not_found,
                                              "missing Qwen4 geometry metadata key",
                                              "qwen4.has_mtp");
    }
    if (auto s = g.validate(); !s.ok()) { return Result<Qwen4Geometry>::failure(std::move(s)); }
    return Result<Qwen4Geometry>::success(g);
}

[[nodiscard]] Result<Qwen4PleHashParams> hash_params_from_gguf(const GgufReader &reader,
                                                               const Qwen4Geometry &g) {
    const bool any = reader.metadata("qwen4.ple.multipliers") != nullptr ||
                     reader.metadata("qwen4.ple.primes") != nullptr ||
                     reader.metadata("qwen4.ple.offsets") != nullptr;
    if (!any) {
        auto p = Qwen4PleHashParams::default_for_geometry(g);
        if (auto s = p.validate(g); !s.ok()) { return Result<Qwen4PleHashParams>::failure(std::move(s)); }
        return Result<Qwen4PleHashParams>::success(p);
    }
    Qwen4PleHashParams p{};
    const auto read_i64_array = [&](const char *key, auto *dst, uint32_t count) -> Status {
        const auto arr = reader.meta_array(key);
        if (!arr.has_value() || arr->size() != count) {
            return Status::error(StatusCode::not_found,
                                 "missing or wrong-length Qwen4 PLE metadata array", key);
        }
        for (uint32_t i = 0u; i < count; ++i) {
            const auto &v = (*arr)[i];
            int64_t x = 0;
            switch (v.type) {
                case luisa::qwen::GgufMetaType::i8:
                case luisa::qwen::GgufMetaType::i16:
                case luisa::qwen::GgufMetaType::i32:
                case luisa::qwen::GgufMetaType::i64: x = v.i64; break;
                case luisa::qwen::GgufMetaType::u8:
                case luisa::qwen::GgufMetaType::u16:
                case luisa::qwen::GgufMetaType::u32:
                case luisa::qwen::GgufMetaType::u64:
                    if (v.u64 > static_cast<uint64_t>(INT64_MAX)) {
                        return Status::error(StatusCode::invalid_argument,
                                             "Qwen4 PLE metadata value out of range", key);
                    }
                    x = static_cast<int64_t>(v.u64);
                    break;
                default:
                    return Status::error(StatusCode::invalid_argument,
                                         "Qwen4 PLE metadata array is not integral", key);
            }
            dst[i] = x;
        }
        return Status::success();
    };
    if (auto s = read_i64_array("qwen4.ple.multipliers", p.multipliers, 3u); !s.ok()) {
        return Result<Qwen4PleHashParams>::failure(std::move(s));
    }
    if (auto s = read_i64_array("qwen4.ple.primes", p.primes, 16u); !s.ok()) {
        return Result<Qwen4PleHashParams>::failure(std::move(s));
    }
    int64_t offsets_signed[16];
    if (auto s = read_i64_array("qwen4.ple.offsets", offsets_signed, 16u); !s.ok()) {
        return Result<Qwen4PleHashParams>::failure(std::move(s));
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (offsets_signed[i] < 0) {
            return Result<Qwen4PleHashParams>::failure(StatusCode::invalid_argument,
                                                       "negative Qwen4 PLE offset",
                                                       "qwen4.ple.offsets");
        }
        p.offsets[i] = static_cast<uint64_t>(offsets_signed[i]);
    }
    const auto eos = reader.meta_i64("qwen4.ple.eos_token_id");
    const auto pad = reader.meta_i64("qwen4.ple.pad_token_id");
    if (!eos.has_value() || !pad.has_value()) {
        return Result<Qwen4PleHashParams>::failure(StatusCode::not_found,
                                                   "missing Qwen4 PLE sentinel metadata",
                                                   "qwen4.ple.eos_token_id");
    }
    p.ple_eos_token_id = *eos;
    p.ple_pad_token_id = *pad;
    if (auto s = p.validate(g); !s.ok()) { return Result<Qwen4PleHashParams>::failure(std::move(s)); }
    return Result<Qwen4PleHashParams>::success(p);
}

// Allowed source dtypes for a manifest tensor.
[[nodiscard]] bool dtype_allowed(const Qwen4RequiredTensor &t, uint32_t gguf_type) noexcept {
    const auto f32 = static_cast<uint32_t>(GgufTensorType::f32);
    const auto bf16 = static_cast<uint32_t>(GgufTensorType::bf16);
    const auto q8_0 = static_cast<uint32_t>(GgufTensorType::q8_0);
    if (t.is_matrix) { return gguf_type == f32 || gguf_type == bf16 || gguf_type == q8_0; }
    return gguf_type == f32 || gguf_type == bf16;
}

[[nodiscard]] bool ple_dtype_allowed(uint32_t gguf_type) noexcept {
    return gguf_type == static_cast<uint32_t>(GgufTensorType::bf16) ||
           gguf_type == static_cast<uint32_t>(GgufTensorType::q8_0) ||
           gguf_type == static_cast<uint32_t>(GgufTensorType::q5_1) ||
           gguf_type == static_cast<uint32_t>(GgufTensorType::iq4_nl);
}

}// namespace

[[nodiscard]] Result<Qwen4Model> Qwen4Model::load(const GgufSplitSet &gguf, bool enable_mtp,
                                                  bool allow_vision_ignore) {
    const auto fail = [](StatusCode code, luisa::string message, luisa::string detail = {}) {
        return Result<Qwen4Model>::failure(code, std::move(message), std::move(detail));
    };
    auto geometry_res = geometry_from_gguf(gguf.primary());
    if (!geometry_res.ok()) { return Result<Qwen4Model>::failure(std::move(geometry_res.status)); }
    Qwen4Model model;
    model._geometry = *geometry_res.value;
    const auto &g = model._geometry;
    // Architecture identity (when declared) must be qwen4.
    if (const auto arch = gguf.primary().meta_string("general.architecture"); arch.has_value()) {
        if (*arch != "qwen4") {
            return fail(StatusCode::unvalidated, "general.architecture is not qwen4",
                        luisa::string{*arch});
        }
    }
    auto hash_res = hash_params_from_gguf(gguf.primary(), g);
    if (!hash_res.ok()) { return Result<Qwen4Model>::failure(std::move(hash_res.status)); }
    model._hash = *hash_res.value;

    // ---- persistent manifest -------------------------------------------------
    const auto required = qwen4_required_persistent_tensors(g, enable_mtp);
    model._persistent.reserve(required.size());
    for (const auto &req : required) {
        const auto name = qwen4_persistent_tensor_name(req.role, req.layer);
        if (name.empty()) {
            return fail(StatusCode::internal_error, "unnamed persistent role",
                        luisa::string{qwen4_tensor_role_name(req.role)});
        }
        const auto *info = gguf.primary().find(name);
        if (info == nullptr) {
            return fail(StatusCode::not_found, "required Qwen4 tensor missing", name);
        }
        if (info->dims.size() != req.dims.size() ||
            !std::equal(info->dims.begin(), info->dims.end(), req.dims.begin())) {
            return fail(StatusCode::invalid_argument,
                        "Qwen4 tensor shape does not match the geometry", name);
        }
        if (!dtype_allowed(req, info->type)) {
            return fail(StatusCode::unsupported,
                        "unsupported Qwen4 tensor dtype " +
                            luisa::string{luisa::qwen::gguf_tensor_type_name(info->type)},
                        name);
        }
        Qwen4TensorRef ref;
        ref.role = req.role;
        ref.layer = req.layer;
        ref.scope = req.scope;
        ref.name = name;
        ref.dims = info->dims;
        ref.gguf_type = info->type;
        ref.data_size = info->data_size;
        model._persistent.emplace_back(std::move(ref));
    }
    model._has_mtp = enable_mtp;

    // ---- routed experts -------------------------------------------------------
    const uint32_t trunk_layers = g.num_layers;
    const uint64_t trunk_experts = static_cast<uint64_t>(trunk_layers) * g.moe_num_experts;
    const uint64_t mtp_experts = enable_mtp ? g.moe_num_experts : 0u;
    model._experts.reserve(static_cast<size_t>((trunk_experts + mtp_experts) * 3u));
    const auto add_expert = [&](uint32_t layer, bool is_mtp, uint32_t expert) -> Status {
        for (const auto *part : {"gate", "up", "down"}) {
            const auto name = qwen4_routed_expert_tensor_name(layer, is_mtp, expert, part);
            const auto *info = gguf.primary().find(name);
            if (info == nullptr) {
                return Status::error(StatusCode::not_found, "required Qwen4 expert tensor missing",
                                     name);
            }
            const bool is_down = part[0] == 'd';
            const uint64_t rows = is_down ? g.hidden_size : g.moe_intermediate_size;
            const uint64_t cols = is_down ? g.moe_intermediate_size : g.hidden_size;
            const uint64_t want_dims[2] = {cols, rows};
            if (info->dims.size() != 2u || info->dims[0] != want_dims[0] ||
                info->dims[1] != want_dims[1]) {
                return Status::error(StatusCode::invalid_argument,
                                     "Qwen4 expert tensor shape does not match the geometry", name);
            }
            if (info->type != static_cast<uint32_t>(GgufTensorType::f32) &&
                info->type != static_cast<uint32_t>(GgufTensorType::bf16) &&
                info->type != static_cast<uint32_t>(GgufTensorType::q8_0)) {
                return Status::error(
                    StatusCode::unsupported,
                    "unsupported Qwen4 expert tensor dtype " +
                        luisa::string{luisa::qwen::gguf_tensor_type_name(info->type)},
                    name);
            }
            Qwen4TensorRef ref;
            ref.role = Qwen4TensorRole::count;// experts are not persistent roles
            ref.layer = is_mtp ? kQwen4GlobalLayer : layer;
            ref.scope = is_mtp ? Qwen4TensorScope::mtp : Qwen4TensorScope::trunk;
            ref.name = name;
            ref.dims = info->dims;
            ref.gguf_type = info->type;
            ref.data_size = info->data_size;
            model._experts.emplace_back(std::move(ref));
        }
        return Status::success();
    };
    for (uint32_t layer = 0u; layer < trunk_layers; ++layer) {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e) {
            if (auto s = add_expert(layer, false, e); !s.ok()) {
                return Result<Qwen4Model>::failure(std::move(s));
            }
        }
    }
    if (enable_mtp) {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e) {
            if (auto s = add_expert(0u, true, e); !s.ok()) {
                return Result<Qwen4Model>::failure(std::move(s));
            }
        }
    }

    // ---- PLE table -------------------------------------------------------------
    {
        const auto *info = gguf.ple_tensor();
        if (info == nullptr) {
            return fail(StatusCode::not_found, "PLE table tensor is not available",
                        luisa::string{kQwen4PleTensorName});
        }
        const uint64_t want_dims[2] = {g.ple_head_dim, g.ple_table_rows};
        if (info->dims.size() != 2u || info->dims[0] != want_dims[0] ||
            info->dims[1] != want_dims[1]) {
            return fail(StatusCode::invalid_argument,
                        "PLE table shape is not [ple_head_dim, ple_table_rows]",
                        luisa::string{kQwen4PleTensorName});
        }
        if (!ple_dtype_allowed(info->type)) {
            return fail(StatusCode::unsupported,
                        "unsupported PLE table dtype " +
                            luisa::string{luisa::qwen::gguf_tensor_type_name(info->type)},
                        luisa::string{kQwen4PleTensorName});
        }
        Qwen4TensorRef ref;
        ref.role = Qwen4TensorRole::count;
        ref.layer = kQwen4GlobalLayer;
        ref.scope = Qwen4TensorScope::ple_table;
        ref.name = luisa::string{kQwen4PleTensorName};
        ref.dims = info->dims;
        ref.gguf_type = info->type;
        ref.data_size = info->data_size;
        model._ple = std::move(ref);
        // A DEDICATED table file (split 2 or a --ple override) carries exactly
        // the table and nothing else; a single-file checkpoint is exempt.
        if (&gguf.ple_reader() != &gguf.primary() && gguf.ple_reader().tensors().size() != 1u) {
            return fail(StatusCode::invalid_argument,
                        "PLE table file carries unexpected extra tensors",
                        luisa::string{kQwen4PleTensorName});
        }
    }

    // ---- unknown-tensor rejection ----------------------------------------------
    // Every primary tensor must be a manifest tensor, an mtp.* tensor (ignored
    // only when MTP is disabled), or a vision.* tensor (ignored only when the
    // caller allows it). Anything else fails closed.
    luisa::vector<luisa::string_view> known_names;
    known_names.reserve(model._persistent.size() + model._experts.size() + 1u);
    for (const auto &r : model._persistent) { known_names.emplace_back(r.name); }
    for (const auto &r : model._experts) { known_names.emplace_back(r.name); }
    if (&gguf.ple_reader() == &gguf.primary()) {
        // Single-file checkpoint: the table lives in the primary reader.
        known_names.emplace_back(kQwen4PleTensorName);
    }
    std::sort(known_names.begin(), known_names.end());
    const auto known = [&](luisa::string_view name) {
        return std::binary_search(known_names.begin(), known_names.end(), name);
    };
    for (const auto &t : gguf.primary().tensors()) {
        if (known(t.name)) { continue; }
        if (t.name.starts_with("mtp.")) {
            if (!enable_mtp) { continue; }// optional MTP, cleanly ignored
            return fail(StatusCode::not_found,
                        "checkpoint declares mtp.* tensors but the manifest rejected them", t.name);
        }
        if (t.name.starts_with("vision.")) {
            if (allow_vision_ignore) { continue; }
            return fail(StatusCode::unsupported,
                        "vision tensors are present but vision ignoring is disabled", t.name);
        }
        return fail(StatusCode::invalid_argument, "unexpected tensor in Qwen4 checkpoint", t.name);
    }
    return Result<Qwen4Model>::success(std::move(model));
}

[[nodiscard]] const Qwen4TensorRef *Qwen4Model::find(Qwen4TensorRole role, uint32_t layer) const noexcept {
    for (const auto &r : _persistent) {
        if (r.role == role && r.layer == layer) { return &r; }
    }
    return nullptr;
}

}// namespace luisa::qwen4
