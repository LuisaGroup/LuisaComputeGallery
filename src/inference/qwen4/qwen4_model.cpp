// Qwen4-35B-A3B engine layer -- checkpoint contract implementation.
// Strict fail-closed validation; no exceptions, no RTTI.
#include "inference/qwen4/qwen4_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <luisa/core/logging.h>

namespace luisa::qwen4
{
namespace
{

using luisa::qwen::GgufReader;
using luisa::qwen::GgufTensorInfo;
using luisa::qwen::GgufTensorType;

// ---------------------------------------------------------------------------
// Role table
// ---------------------------------------------------------------------------
enum class RoleClass : uint8_t
{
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
static_assert(sizeof(kRoleInfos) / sizeof(kRoleInfos[0]) == static_cast<size_t>(Qwen4TensorRole::count));

[[nodiscard]] constexpr const RoleInfo& role_info(Qwen4TensorRole role) noexcept
{
    return kRoleInfos[static_cast<size_t>(role)];
}

[[nodiscard]] constexpr bool role_is_conv(Qwen4TensorRole role) noexcept
{
    return role == Qwen4TensorRole::gdn_conv1d_weight || role == Qwen4TensorRole::ple_conv_weight;
}

}// namespace

[[nodiscard]] luisa::string_view qwen4_tensor_role_name(Qwen4TensorRole role) noexcept
{
    if (static_cast<size_t>(role) >= static_cast<size_t>(Qwen4TensorRole::count))
    {
        return "unknown";
    }
    return role_info(role).name;
}

[[nodiscard]] luisa::string_view
qwen4_checkpoint_layout_name(Qwen4CheckpointLayout layout) noexcept
{
    switch (layout)
    {
    case Qwen4CheckpointLayout::canonical:
        return "canonical";
    case Qwen4CheckpointLayout::qwen4exp:
        return "qwen4exp";
    }
    return "unknown";
}

[[nodiscard]] luisa::string qwen4_persistent_tensor_name(Qwen4TensorRole role, uint32_t layer)
{
    if (static_cast<size_t>(role) >= static_cast<size_t>(Qwen4TensorRole::count)) { return {}; }
    const auto &info = role_info(role);
    luisa::string out;
    switch (info.cls)
    {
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

[[nodiscard]] luisa::string qwen4_routed_expert_tensor_name(uint32_t layer, bool is_mtp, uint32_t expert_id, luisa::string_view part)
{
    if (part != "gate" && part != "up" && part != "down") { return {}; }
    luisa::string out;
    if (is_mtp)
    {
        out = "mtp.expert.";
    }
    else
    {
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
qwen4_persistent_tensor_shape(Qwen4TensorRole role, const Qwen4Geometry& g) noexcept
{
    const uint64_t H = g.hidden_size;
    const uint64_t C = g.hc_streams;
    const uint64_t B = g.hc_bottleneck;
    const uint64_t SW = C * H;
    switch (role)
    {
        case Qwen4TensorRole::token_embd:
    case Qwen4TensorRole::lm_head:
        return { g.vocab_size, H };
    case Qwen4TensorRole::final_hc_norm:
        return { SW, 1u };
    case Qwen4TensorRole::final_hc_down:
        return { B, SW };
    case Qwen4TensorRole::final_hc_up:
        return { SW, B };
        case Qwen4TensorRole::attn_hc_norm:
    case Qwen4TensorRole::moe_hc_norm:
        return { SW, 1u };
        case Qwen4TensorRole::attn_hc_down:
    case Qwen4TensorRole::moe_hc_down:
        return { B, SW };
        case Qwen4TensorRole::attn_hc_up:
    case Qwen4TensorRole::moe_hc_up:
        return { SW, B };
        case Qwen4TensorRole::attn_hc_inject:
    case Qwen4TensorRole::moe_hc_inject:
        return { C, SW };
    case Qwen4TensorRole::ple_k_proj:
        return { SW, g.ple_embed_dim() };
    case Qwen4TensorRole::ple_v_proj:
        return { H, g.ple_embed_dim() };
        case Qwen4TensorRole::ple_k_norm:
    case Qwen4TensorRole::ple_v_norm:
        return { SW, 1u };
    case Qwen4TensorRole::ple_conv_norm:
        return { SW, 1u };
    case Qwen4TensorRole::ple_conv_weight:
        return { SW, g.ple_conv_kernel };
    case Qwen4TensorRole::gdn_qkv_proj:
        return { g.gdn_qkv_dim(), H };
    case Qwen4TensorRole::gdn_z_proj:
        return { g.gdn_v_dim(), H };
        case Qwen4TensorRole::gdn_b_proj:
    case Qwen4TensorRole::gdn_a_proj:
        return { g.gdn_v_heads, H };
    case Qwen4TensorRole::gdn_conv1d_weight:
        return { g.gdn_qkv_dim(), g.gdn_conv_kernel };
        case Qwen4TensorRole::gdn_a_log:
    case Qwen4TensorRole::gdn_dt_bias:
        return { g.gdn_v_heads, 1u };
    case Qwen4TensorRole::gdn_out_norm:
        return { g.gdn_head_dim, 1u };
    case Qwen4TensorRole::gdn_out_proj:
        return { H, g.gdn_v_dim() };
    case Qwen4TensorRole::qsa_q_gate_proj:
        return { 2u * g.qsa_q_dim(), H };
        case Qwen4TensorRole::qsa_k_proj:
    case Qwen4TensorRole::qsa_v_proj:
        return { g.qsa_kv_dim(), H };
        case Qwen4TensorRole::qsa_q_norm:
    case Qwen4TensorRole::qsa_k_norm:
        return { g.qsa_head_dim, 1u };
    case Qwen4TensorRole::qsa_o_proj:
        return { H, g.qsa_q_dim() };
    case Qwen4TensorRole::qsa_idx_proj:
        return { g.qsa_idx_dim(), H };
        case Qwen4TensorRole::qsa_idx_q_norm:
    case Qwen4TensorRole::qsa_idx_k_norm:
        return { g.qsa_idx_head_dim, 1u };
    case Qwen4TensorRole::moe_router:
        return { g.moe_num_experts, H };
        case Qwen4TensorRole::moe_shared_gate_proj:
    case Qwen4TensorRole::moe_shared_up_proj:
        return { g.moe_shared_intermediate_size, H };
    case Qwen4TensorRole::moe_shared_down_proj:
        return { H, g.moe_shared_intermediate_size };
    case Qwen4TensorRole::moe_shared_expert_gate:
        return { 1u, H };
    case Qwen4TensorRole::mtp_fc_hidden_norm:
        return { SW, 1u };
    case Qwen4TensorRole::mtp_fc_emb_norm:
        return { H, 1u };
    case Qwen4TensorRole::mtp_fc_hidden:
        return { H, H };
    case Qwen4TensorRole::mtp_fc_embedding:
        return { H, H };
        case Qwen4TensorRole::mtp_attn_hc_norm:
    case Qwen4TensorRole::mtp_moe_hc_norm:
        return { SW, 1u };
        case Qwen4TensorRole::mtp_attn_hc_down:
    case Qwen4TensorRole::mtp_moe_hc_down:
        return { B, SW };
        case Qwen4TensorRole::mtp_attn_hc_up:
    case Qwen4TensorRole::mtp_moe_hc_up:
        return { SW, B };
        case Qwen4TensorRole::mtp_attn_hc_inject:
    case Qwen4TensorRole::mtp_moe_hc_inject:
        return { C, SW };
    case Qwen4TensorRole::mtp_qsa_q_gate_proj:
        return { 2u * g.qsa_q_dim(), H };
        case Qwen4TensorRole::mtp_qsa_k_proj:
    case Qwen4TensorRole::mtp_qsa_v_proj:
        return { g.qsa_kv_dim(), H };
        case Qwen4TensorRole::mtp_qsa_q_norm:
    case Qwen4TensorRole::mtp_qsa_k_norm:
        return { g.qsa_head_dim, 1u };
    case Qwen4TensorRole::mtp_qsa_o_proj:
        return { H, g.qsa_q_dim() };
    case Qwen4TensorRole::mtp_qsa_idx_proj:
        return { g.qsa_idx_dim(), H };
        case Qwen4TensorRole::mtp_qsa_idx_q_norm:
    case Qwen4TensorRole::mtp_qsa_idx_k_norm:
        return { g.qsa_idx_head_dim, 1u };
    case Qwen4TensorRole::mtp_moe_router:
        return { g.moe_num_experts, H };
        case Qwen4TensorRole::mtp_moe_shared_gate_proj:
    case Qwen4TensorRole::mtp_moe_shared_up_proj:
        return { g.moe_shared_intermediate_size, H };
    case Qwen4TensorRole::mtp_moe_shared_down_proj:
        return { H, g.moe_shared_intermediate_size };
    case Qwen4TensorRole::mtp_moe_shared_expert_gate:
        return { 1u, H };
    case Qwen4TensorRole::mtp_final_hc_norm:
        return { SW, 1u };
    case Qwen4TensorRole::mtp_final_hc_down:
        return { B, SW };
    case Qwen4TensorRole::mtp_final_hc_up:
        return { SW, B };
    case Qwen4TensorRole::count:
        break;
    }
    return {0u, 0u};
}

[[nodiscard]] luisa::vector<Qwen4RequiredTensor>
qwen4_required_persistent_tensors(const Qwen4Geometry& g, bool include_mtp) noexcept
{
    luisa::vector<Qwen4RequiredTensor> out;
    const auto append = [&](Qwen4TensorRole role, uint32_t layer) {
        Qwen4RequiredTensor t;
        t.role = role;
        t.layer = layer;
        t.scope                 = role_info(role).cls == RoleClass::mtp ? Qwen4TensorScope::mtp : Qwen4TensorScope::trunk;
        const auto [rows, cols] = qwen4_persistent_tensor_shape(role, g);
        t.rows = rows;
        t.cols = cols;
        t.is_matrix = cols > 1u && !role_is_conv(role);
        if (role_is_conv(role))
        {
            // Depthwise conv: GGUF ne order {kernel, channels}.
            t.dims = {cols, rows};
        }
        else if (cols == 1u)
        {
            t.dims = {rows};
        }
        else
        {
            // Matrix: GGUF ne order {K, N}.
            t.dims = {cols, rows};
        }
        out.emplace_back(std::move(t));
    };
    // Globals first (enum order).
    for (size_t i = 0; i < static_cast<size_t>(Qwen4TensorRole::count); ++i)
    {
        const auto role = static_cast<Qwen4TensorRole>(i);
        if (role_info(role).cls == RoleClass::global) { append(role, kQwen4GlobalLayer); }
    }
    // Then per-layer roles in layer order (role enum order within a layer).
    for (uint32_t layer = 0u; layer < g.num_layers; ++layer)
    {
        for (size_t i = 0; i < static_cast<size_t>(Qwen4TensorRole::count); ++i)
        {
            const auto role = static_cast<Qwen4TensorRole>(i);
            const auto cls = role_info(role).cls;
            bool applies = false;
            switch (cls)
            {
            case RoleClass::layer_all:
                applies = true;
                break;
            case RoleClass::layer_ple:
                applies = layer == g.ple_layer;
                break;
            case RoleClass::layer_gdn:
                applies = g.is_gdn_layer(layer);
                break;
            case RoleClass::layer_qsa:
                applies = g.is_qsa_layer(layer);
                break;
            default:
                break;
            }
            if (applies) { append(role, layer); }
        }
    }
    // Then MTP (single pseudo-layer).
    if (include_mtp)
    {
        for (size_t i = 0; i < static_cast<size_t>(Qwen4TensorRole::count); ++i)
        {
            const auto role = static_cast<Qwen4TensorRole>(i);
            if (role_info(role).cls == RoleClass::mtp) { append(role, kQwen4GlobalLayer); }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// GgufSplitSet
// ---------------------------------------------------------------------------
namespace
{

// Zero-padded 5-digit GGUF split counter ("00001").
[[nodiscard]] luisa::string split_counter(uint32_t value)
{
    luisa::string out(5u, '0');
    for (uint32_t i = 0u; i < 5u; ++i)
    {
        out[4u - i] = static_cast<char>('0' + static_cast<char>(value % 10u));
        value /= 10u;
    }
    return out;
}

[[nodiscard]] bool parse_split_counter(luisa::string_view digits, uint32_t& out) noexcept
{
    if (digits.size() != 5u) { return false; }
    uint32_t v = 0u;
    for (const char c : digits)
    {
        if (c < '0' || c > '9') { return false; }
        v = v * 10u + static_cast<uint32_t>(c - '0');
    }
    out = v;
    return true;
}

[[nodiscard]] bool is_integral_meta(luisa::qwen::GgufMetaType type) noexcept
{
    using luisa::qwen::GgufMetaType;
    switch (type)
    {
    case GgufMetaType::u8:
    case GgufMetaType::i8:
    case GgufMetaType::u16:
    case GgufMetaType::i16:
    case GgufMetaType::u32:
    case GgufMetaType::i32:
    case GgufMetaType::u64:
    case GgufMetaType::i64:
    case GgufMetaType::boolean:
        return true;
    default:
        return false;
    }
}

// The real Unsloth qwen4exp converter names its single MTP/NextN layer
// "blk.<block_count - 1>.nextn.*" instead of the canonical "mtp.*" manifest.
[[nodiscard]] bool is_nextn_tensor_name(luisa::string_view name) noexcept
{
    return name.starts_with("blk.") &&
           name.find(".nextn.") != luisa::string_view::npos;
}

} // namespace

[[nodiscard]] const GgufTensorInfo* GgufSplitSet::ple_tensor() const noexcept
{
    return _ple_reader != nullptr ? _ple_reader->find(kQwen4PleTensorName) : nullptr;
}

[[nodiscard]] std::pair<GgufReader *, const GgufTensorInfo *>
GgufSplitSet::find_tensor(luisa::string_view name) noexcept
{
    for (auto* reader : _shard_ptrs)
    {
        if (const auto* t = reader->find(name); t != nullptr) { return { reader, t }; }
    }
    if (_ple_is_override)
    {
        if (const auto* t = _ple_owned->find(name); t != nullptr) { return { _ple_owned.get(), t }; }
    }
    return {nullptr, nullptr};
}

[[nodiscard]] std::pair<const GgufReader*, const GgufTensorInfo*>
GgufSplitSet::find_tensor(luisa::string_view name) const noexcept
{
    for (const auto& reader : _shards)
    {
        if (const auto* t = reader->find(name); t != nullptr) { return { reader.get(), t }; }
    }
    if (_ple_is_override)
    {
        if (const auto* t = _ple_owned->find(name); t != nullptr) { return { _ple_owned.get(), t }; }
    }
    return { nullptr, nullptr };
}

[[nodiscard]] std::pair<GgufReader*, const GgufTensorInfo*>
GgufSplitSet::find_mtp_tensor(luisa::string_view name) noexcept
{
    // An external MTP file is AUTHORITATIVE: a miss there never falls back to a
    // trunk shard, so a partially supplied MTP set fails closed instead of mixing
    // two different weight revisions.
    if (_mtp_reader != nullptr)
    {
        if (const auto* t = _mtp_reader->find(name); t != nullptr) { return { _mtp_reader, t }; }
        return { nullptr, nullptr };
    }
    return find_tensor(name);
}

[[nodiscard]] std::pair<const GgufReader*, const GgufTensorInfo*>
GgufSplitSet::find_mtp_tensor(luisa::string_view name) const noexcept
{
    if (_mtp_reader != nullptr)
    {
        if (const auto* t = _mtp_reader->find(name); t != nullptr) { return { _mtp_reader, t }; }
        return { nullptr, nullptr };
    }
    return find_tensor(name);
}

[[nodiscard]] Result<GgufSplitSet> GgufSplitSet::open(
    const luisa::filesystem::path& model_path, const luisa::filesystem::path& ple_override_path,
    const luisa::filesystem::path& mtp_path
)
{
    auto primary_res = GgufReader::open(model_path);
    if (!primary_res.ok()) { return Result<GgufSplitSet>::failure(std::move(primary_res.status)); }
    GgufSplitSet out;
    out._model_path        = model_path;
    out._ple_override_path = ple_override_path;
    out._mtp_path          = mtp_path;
    out._shards.emplace_back(std::move(*primary_res.value));
    GgufReader& primary = *out._shards.front();

    const auto split_count_meta = primary.meta_u64("split.count");
    const auto split_no_meta    = primary.meta_u64("split.no");
    if (split_count_meta.has_value() && *split_count_meta == 0u)
    {
        return Result<GgufSplitSet>::failure(StatusCode::invalid_argument, "GGUF split.count is zero", luisa::to_string(model_path));
    }
    uint32_t declared_count = 1u;
    if (split_count_meta.has_value())
    {
        if (*split_count_meta > kQwen4MaxSplitFiles)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::unsupported,
                "GGUF split set declares more than the supported shard maximum",
                luisa::to_string(model_path)
            );
        }
        declared_count = static_cast<uint32_t>(*split_count_meta);
    }
    uint32_t split_no = 0u;
    if (split_no_meta.has_value())
    {
        if (*split_no_meta > UINT32_MAX)
        {
            return Result<GgufSplitSet>::failure(StatusCode::invalid_argument, "GGUF split.no is out of range", luisa::to_string(model_path));
        }
        split_no = static_cast<uint32_t>(*split_no_meta);
    }
    if (split_no >= declared_count)
    {
        return Result<GgufSplitSet>::failure(StatusCode::invalid_argument, "GGUF split.no is outside [0, split.count)", luisa::to_string(model_path));
    }
    if (declared_count == 1u && split_no != 0u)
    {
        return Result<GgufSplitSet>::failure(StatusCode::invalid_argument, "GGUF declares split.no without a multi-file split.count", luisa::to_string(model_path));
    }

    bool skipped_shard = false;
    if (declared_count > 1u)
    {
        // This must be split 1 of the set; every sibling is derived from its name.
        if (split_no != 0u)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "model path is not split 1 of the set (pass the -00001-of-0000N file)",
                luisa::to_string(model_path)
            );
        }
        const auto filename = luisa::to_string(model_path.filename());
        const auto pos      = filename.find("-00001-of-");
        if (pos == luisa::string::npos)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "split checkpoint filename does not follow the -00001-of-0000N pattern",
                luisa::to_string(model_path)
            );
        }
        const luisa::string_view name_view{ filename };
        uint32_t                 filename_count = 0u;
        if (!parse_split_counter(name_view.substr(pos + 10u, 5u), filename_count) ||
            filename_count != declared_count)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "checkpoint filename split count does not match split.count",
                luisa::to_string(model_path)
            );
        }
        const auto suffix = name_view.substr(pos + 15u);
        if (suffix.empty() || suffix.front() != '.')
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "split checkpoint filename has no extension after -00001-of-0000N",
                luisa::to_string(model_path)
            );
        }
        const auto prefix = name_view.substr(0u, pos);
        for (uint32_t i = 1u; i < declared_count; ++i)
        {
            luisa::string sibling_name{ prefix };
            sibling_name += "-";
            sibling_name += split_counter(i + 1u);
            sibling_name += "-of-";
            sibling_name += split_counter(declared_count);
            sibling_name += suffix;
            luisa::filesystem::path sibling_path;
            if (!luisa::path_from_narrow(sibling_name, sibling_path))
            {
                return Result<GgufSplitSet>::failure(StatusCode::invalid_argument, "cannot derive a split sibling path", sibling_name);
            }
            sibling_path = model_path.parent_path() / sibling_path.filename();
            std::error_code ec;
            if (!luisa::filesystem::exists(sibling_path, ec))
            {
                if (ple_override_path.empty())
                {
                    return Result<GgufSplitSet>::failure(
                        StatusCode::not_found,
                        "GGUF split file is missing (only --ple may supply a standalone table; "
                        "trunk shards are still required)",
                        luisa::to_string(sibling_path)
                    );
                }
                // Preserve the historical standalone-table workflow: with an explicit
                // --ple, a missing sibling is assumed to have been the table shard. The
                // manifest still fails closed if that shard actually carried trunk tensors.
                LUISA_WARNING("qwen4: GGUF split file {} is missing; --ple was supplied, "
                              "assuming it was the table shard",
                              sibling_name);
                skipped_shard = true;
                continue;
            }
            auto sibling_res = GgufReader::open(sibling_path);
            if (!sibling_res.ok()) { return Result<GgufSplitSet>::failure(std::move(sibling_res.status)); }
            const auto& sibling       = **sibling_res.value;
            const auto  sibling_no    = sibling.meta_u64("split.no");
            const auto  sibling_count = sibling.meta_u64("split.count");
            if (!sibling_no.has_value() || *sibling_no != i)
            {
                return Result<GgufSplitSet>::failure(
                    StatusCode::invalid_argument, "split file has split.no different from its position",
                    luisa::to_string(sibling_path)
                );
            }
            if (!sibling_count.has_value() || *sibling_count != declared_count)
            {
                return Result<GgufSplitSet>::failure(
                    StatusCode::invalid_argument, "split file has an inconsistent split.count",
                    luisa::to_string(sibling_path)
                );
            }
            out._shards.emplace_back(std::move(*sibling_res.value));
        }

        // The optional split.tensors.count is the converter's total across the whole
        // set; verify it against the opened shards (real BF16: 912 = 446 + 465 + 1).
        uint64_t declared_total = 0u;
        bool     any_total      = false;
        bool     all_total      = true;
        bool     total_conflict = false;
        for (const auto& shard : out._shards)
        {
            if (const auto total = shard->meta_u64("split.tensors.count"); total.has_value())
            {
                if (!any_total)
                {
                    any_total      = true;
                    declared_total = *total;
                }
                else if (*total != declared_total)
                {
                    total_conflict = true;
                }
            }
            else
            {
                all_total = false;
            }
        }
        if (total_conflict)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument, "split.tensors.count differs between split files",
                luisa::to_string(model_path)
            );
        }
        if (any_total)
        {
            if (!all_total)
            {
                if (!skipped_shard)
                {
                    return Result<GgufSplitSet>::failure(
                        StatusCode::invalid_argument,
                        "split.tensors.count is declared by only some split files",
                        luisa::to_string(model_path)
                    );
                }
                LUISA_WARNING("qwen4: split.tensors.count cannot be verified while a split file is missing");
            }
            else if (skipped_shard)
            {
                // The declared total spans every file of the set; it cannot be verified
                // while one is missing (the manifest still fails closed if that file
                // carried trunk tensors instead of the table).
                LUISA_WARNING("qwen4: split.tensors.count cannot be verified while a split file is missing");
            }
            else
            {
                uint64_t total = 0u;
                for (const auto& shard : out._shards)
                {
                    total += shard->tensors().size();
                }
                if (total != declared_total)
                {
                    return Result<GgufSplitSet>::failure(
                        StatusCode::invalid_argument,
                        "split.tensors.count does not match the sum of the shard tensor counts",
                        luisa::to_string(model_path)
                    );
                }
            }
        }
    }

    // Cross-shard tensor-name uniqueness: every canonical name must resolve to
    // exactly one tensor (a duplicate is a corrupt or misassembled set).
    luisa::unordered_map<luisa::string, uint32_t> owners;
    owners.reserve(1024u);
    for (uint32_t i = 0u; i < out._shards.size(); ++i)
    {
        for (const auto& t : out._shards[i]->tensors())
        {
            if (owners.find(t.name) != owners.end())
            {
                return Result<GgufSplitSet>::failure(
                    StatusCode::invalid_argument, "tensor is declared by more than one GGUF split file",
                    t.name
                );
            }
            owners.emplace(t.name, i);
        }
    }

    // The PLE/Engram table may live in ANY shard: the 2-file layout puts it last,
    // the real 3-file BF16 layout puts two trunk shards before it, and a
    // single-file checkpoint carries it next to the trunk.
    GgufReader* ple_owner = nullptr;
    for (auto& shard : out._shards)
    {
        if (shard->find(kQwen4PleTensorName) != nullptr)
        {
            if (ple_owner != nullptr)
            {
                return Result<GgufSplitSet>::failure(
                    StatusCode::invalid_argument,
                    "per_layer_token_embd.weight is declared by more than one shard",
                    luisa::to_string(model_path)
                );
            }
            ple_owner = shard.get();
        }
    }

    if (!ple_override_path.empty())
    {
        auto ple_res = GgufReader::open(ple_override_path);
        if (!ple_res.ok())
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::io_error, "cannot open --ple override: " + ple_res.status.message,
                luisa::to_string(ple_override_path)
            );
        }
        if ((*ple_res.value)->find(kQwen4PleTensorName) == nullptr)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::not_found, "--ple override lacks per_layer_token_embd.weight",
                luisa::to_string(ple_override_path)
            );
        }
        out._ple_owned = std::move(*ple_res.value);
        out._ple_reader = out._ple_owned.get();
        out._ple_is_override = true;
        if (ple_owner != nullptr && ple_owner != out._shards.front().get())
        {
            LUISA_INFO("qwen4: --ple override supplied; the bundled table shard is ignored");
        }
        else if (declared_count > 1u)
        {
            LUISA_INFO("qwen4: --ple override supplied; the bundled split table is skipped");
        }
    }
    else if (ple_owner != nullptr)
    {
        out._ple_reader = ple_owner;
    }
    else
    {
        return Result<GgufSplitSet>::failure(
            StatusCode::not_found,
            "checkpoint has no per_layer_token_embd.weight; pass --ple <file> to supply a "
            "standalone table",
            luisa::to_string(model_path)
        );
    }

    // Optional external MTP file (a standalone NextN/MTP weight container).
    if (!mtp_path.empty())
    {
        auto mtp_res = GgufReader::open(mtp_path);
        if (!mtp_res.ok())
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::io_error, "cannot open external MTP file: " + mtp_res.status.message,
                luisa::to_string(mtp_path)
            );
        }
        GgufReader& mtp = **mtp_res.value;
        if (const auto count = mtp.meta_u64("split.count"); count.has_value() && *count != 1u)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "external MTP file must be a single-file GGUF (split.count is not 1)",
                luisa::to_string(mtp_path)
            );
        }
        if (const auto no = mtp.meta_u64("split.no"); no.has_value() && *no != 0u)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument, "external MTP file has a nonzero split.no",
                luisa::to_string(mtp_path)
            );
        }
        if (mtp.find(kQwen4PleTensorName) != nullptr)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument, "a PLE table file was passed as --mtp-file",
                luisa::to_string(mtp_path)
            );
        }
        const auto model_arch = primary.meta_string("general.architecture");
        const auto mtp_arch   = mtp.meta_string("general.architecture");
        if (model_arch.has_value() && mtp_arch.has_value() && *model_arch != *mtp_arch)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::invalid_argument,
                "external MTP general.architecture does not match the model",
                luisa::to_string(mtp_path)
            );
        }
        // Geometry identity: every integral qwen4.*/qwen4exp.* key declared by both
        // files must agree (the real converter writes qwen4exp.*; canonical files
        // write qwen4.*).
        for (const auto& [key, value] : primary.metadata_entries())
        {
            if ((!key.starts_with("qwen4.") && !key.starts_with("qwen4exp.")) ||
                !is_integral_meta(value.type))
            {
                continue;
            }
            const auto* other = mtp.metadata(key);
            if (other == nullptr) { continue; }
            if (!is_integral_meta(other->type))
            {
                return Result<GgufSplitSet>::failure(
                    StatusCode::invalid_argument, "external MTP metadata type mismatch", luisa::string{ key }
                );
            }
            const auto a = primary.meta_u64(key);
            const auto b = mtp.meta_u64(key);
            if (!a.has_value() || !b.has_value() || *a != *b)
            {
                return Result<GgufSplitSet>::failure(
                    StatusCode::invalid_argument, "external MTP geometry does not match the model", luisa::string{ key }
                );
            }
        }
        // Structural check: the file must actually be an MTP/NextN container.
        size_t canonical_mtp = 0u;
        size_t nextn         = 0u;
        for (const auto& t : mtp.tensors())
        {
            if (t.name.starts_with("mtp.")) { ++canonical_mtp; }
            if (is_nextn_tensor_name(t.name)) { ++nextn; }
        }
        if (canonical_mtp == 0u && nextn == 0u)
        {
            return Result<GgufSplitSet>::failure(
                StatusCode::not_found,
                "external MTP file carries neither mtp.* nor blk.<n>.nextn.* tensors",
                luisa::to_string(mtp_path)
            );
        }
        // A canonical mtp.* tensor may not be defined by both a shard and the
        // external file: two revisions of the same MTP layer would be ambiguous.
        for (const auto& t : mtp.tensors())
        {
            if (!t.name.starts_with("mtp.")) { continue; }
            for (const auto& shard : out._shards)
            {
                if (shard->find(t.name) != nullptr)
                {
                    return Result<GgufSplitSet>::failure(
                        StatusCode::invalid_argument,
                        "MTP tensor is defined by both a trunk shard and the external MTP file",
                        t.name
                    );
                }
            }
        }
        out._mtp_owned  = std::move(*mtp_res.value);
        out._mtp_reader = out._mtp_owned.get();
    }

    out._shard_ptrs.reserve(out._shards.size());
    for (auto& shard : out._shards)
    {
        out._shard_ptrs.emplace_back(shard.get());
        }
        return Result<GgufSplitSet>::success(std::move(out));
    }

[[nodiscard]] Result<GgufSplitSet> GgufSplitSet::reopen() const
{
    if (_model_path.empty()) [[unlikely]]
    {
            return Result<GgufSplitSet>::failure(
            StatusCode::invalid_argument, "cannot reopen a default-constructed GGUF split set",
            "model_path"
        );
        }
    return open(_model_path, _ple_override_path, _mtp_path);
}

// ---------------------------------------------------------------------------
// Qwen4Model::load
// ---------------------------------------------------------------------------
namespace
{

// The engine's fixed RoPE theta (qwen4_engine.cpp / qwen4_mtp.cpp); the real
// metadata must agree instead of silently using a different rope.
constexpr float kQwen4expRopeTheta = 1.0e7f;
// The engine's fixed RMSNorm epsilon (qwen4_engine.cpp / qwen4_mtp.cpp);
// the real metadata must agree instead of using a different epsilon.
constexpr float kQwen4expNormEps = 1.0e-6f;
// The PLE hash contract has 16 heads; metadata arrays must not exceed this.
constexpr uint32_t kQwen4PleHeadCount = 16u;
// Device PLE row ids are uint32; llama.cpp also rejects offsets/sizes
// beyond INT32_MAX. Keep the same bound before any narrowing cast.
constexpr uint64_t kQwen4MaxPleRowId = 0x7FFFFFFFull;

[[nodiscard]] Result<uint32_t> meta_u32_required(const GgufReader& reader, luisa::string_view key)
{
    const auto v = reader.meta_u64(key);
    if (!v.has_value() || *v > UINT32_MAX)
    {
        return Result<uint32_t>::failure(StatusCode::not_found, "missing or invalid Qwen4 metadata key", luisa::string{ key });
    }
    return Result<uint32_t>::success(static_cast<uint32_t>(*v));
}

[[nodiscard]] Result<uint64_t> meta_u64_required(const GgufReader& reader, luisa::string_view key)
{
    const auto v = reader.meta_u64(key);
    if (!v.has_value())
    {
        return Result<uint64_t>::failure(StatusCode::not_found, "missing Qwen4 metadata key", luisa::string{ key });
    }
    return Result<uint64_t>::success(*v);
}

[[nodiscard]] Result<int64_t> meta_i64_required(const GgufReader& reader, luisa::string_view key)
{
    const auto v = reader.meta_i64(key);
    if (!v.has_value())
    {
        return Result<int64_t>::failure(StatusCode::not_found, "missing or non-integral Qwen4 metadata key", luisa::string{ key });
    }
    return Result<int64_t>::success(*v);
}

[[nodiscard]] Result<bool> meta_bool_required(const GgufReader& reader, luisa::string_view key)
{
    if (const auto v = reader.meta_bool(key); v.has_value())
    {
        return Result<bool>::success(*v);
    }
    if (const auto v = reader.meta_u64(key); v.has_value())
    {
        return Result<bool>::success(*v != 0u);
    }
    return Result<bool>::failure(StatusCode::not_found, "missing Qwen4 metadata key", luisa::string{ key });
}

[[nodiscard]] bool has_metadata_prefix(const GgufReader& reader, luisa::string_view prefix)
{
    for (const auto& [key, value] : reader.metadata_entries())
    {
        if (key.starts_with(prefix)) { return true; }
    }
    return false;
}

[[nodiscard]] Result<int64_t> integral_meta_value(const luisa::qwen::GgufMetaValue& v, luisa::string_view key)
{
    switch (v.type)
    {
    case luisa::qwen::GgufMetaType::i8:
    case luisa::qwen::GgufMetaType::i16:
    case luisa::qwen::GgufMetaType::i32:
    case luisa::qwen::GgufMetaType::i64:
        return Result<int64_t>::success(v.i64);
    case luisa::qwen::GgufMetaType::u8:
    case luisa::qwen::GgufMetaType::u16:
    case luisa::qwen::GgufMetaType::u32:
    case luisa::qwen::GgufMetaType::u64:
        if (v.u64 > static_cast<uint64_t>(INT64_MAX))
        {
            return Result<int64_t>::failure(StatusCode::invalid_argument, "Qwen4 metadata value out of range", luisa::string{ key });
        }
        return Result<int64_t>::success(static_cast<int64_t>(v.u64));
    case luisa::qwen::GgufMetaType::boolean:
        return Result<int64_t>::success(v.u64 != 0u ? 1 : 0);
    default:
        return Result<int64_t>::failure(StatusCode::invalid_argument, "Qwen4 metadata array is not integral", luisa::string{ key });
    }
}

[[nodiscard]] Result<luisa::vector<int64_t>>
meta_i64_array_required(const GgufReader& reader, luisa::string_view key, uint32_t expected_count)
{
    const auto arr = reader.meta_array(key);
    if (!arr.has_value() || (expected_count != 0u && arr->size() != expected_count))
    {
        return Result<luisa::vector<int64_t>>::failure(
            StatusCode::not_found,
            expected_count == 0u ? "missing Qwen4 metadata array" : "missing or wrong-length Qwen4 metadata array",
            luisa::string{ key }
        );
    }
    luisa::vector<int64_t> out;
    out.reserve(arr->size());
    for (const auto& v : *arr)
    {
        auto x = integral_meta_value(v, luisa::string{ key });
        if (!x.ok()) { return Result<luisa::vector<int64_t>>::failure(std::move(x.status)); }
        out.emplace_back(*x.value);
    }
    return Result<luisa::vector<int64_t>>::success(std::move(out));
}

[[nodiscard]] Result<luisa::vector<bool>>
meta_bool_array_required(const GgufReader& reader, luisa::string_view key, uint32_t expected_count)
{
    auto ints = meta_i64_array_required(reader, key, expected_count);
    if (!ints.ok()) { return Result<luisa::vector<bool>>::failure(std::move(ints.status)); }
    luisa::vector<bool> out;
    out.reserve(ints.value->size());
    for (const int64_t v : *ints.value)
    {
        if (v != 0 && v != 1)
        {
            return Result<luisa::vector<bool>>::failure(
                StatusCode::invalid_argument, "Qwen4 boolean metadata array is not 0/1", luisa::string{ key }
            );
        }
        out.emplace_back(v != 0);
    }
    return Result<luisa::vector<bool>>::success(std::move(out));
}

// ---------------------------------------------------------------------------
// Layout detection + geometry parsing
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4CheckpointLayout> detect_checkpoint_layout(const GgufReader& reader)
{
    const auto arch           = reader.meta_string("general.architecture");
    const bool exp_keys       = has_metadata_prefix(reader, "qwen4exp.");
    const bool canonical_keys = has_metadata_prefix(reader, "qwen4.");
    const bool exp_arch       = arch.has_value() && *arch == "qwen4exp";
    const bool canonical_arch = arch.has_value() && *arch == "qwen4";
    if ((exp_keys || exp_arch) && (canonical_keys || canonical_arch))
    {
        return Result<Qwen4CheckpointLayout>::failure(
            StatusCode::invalid_argument,
            "checkpoint mixes qwen4.* and qwen4exp.* metadata", "general.architecture"
        );
    }
    if (exp_keys || exp_arch)
    {
        return Result<Qwen4CheckpointLayout>::success(Qwen4CheckpointLayout::qwen4exp);
    }
    // The canonical mock and metadata-less fixtures use the canonical layout.
    return Result<Qwen4CheckpointLayout>::success(Qwen4CheckpointLayout::canonical);
}

// Geometry metadata keys written by the mock GGUF writer. When NONE of them is
// present the canonical defaults apply; when ANY is present the full set is
// required (fail closed on a partial set).
[[nodiscard]] Result<Qwen4Geometry> geometry_from_canonical_gguf(const GgufReader& reader)
{
    if (!has_metadata_prefix(reader, "qwen4."))
    {
        return Result<Qwen4Geometry>::success(Qwen4Geometry::canonical());
        }
    Qwen4Geometry g;
    Status st = Status::success();
    const auto step = [&](const char *key, uint32_t &dst) {
        if (!st.ok()) { return; }
        auto v = meta_u32_required(reader, luisa::string{ key });
        if (!v.ok())
        {
            st = std::move(v.status);
            return;
        }
        dst = *v.value;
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
    auto max_context = meta_u64_required(reader, "qwen4.max_context_native");
    if (!max_context.ok()) { return Result<Qwen4Geometry>::failure(std::move(max_context.status)); }
    g.max_context_native = *max_context.value;
    auto table_rows      = meta_u64_required(reader, "qwen4.ple_table_rows");
    if (!table_rows.ok()) { return Result<Qwen4Geometry>::failure(std::move(table_rows.status)); }
    g.ple_table_rows = *table_rows.value;
    auto has_mtp     = meta_bool_required(reader, "qwen4.has_mtp");
    if (!has_mtp.ok()) { return Result<Qwen4Geometry>::failure(std::move(has_mtp.status)); }
    g.has_mtp = *has_mtp.value;
    if (auto s = g.validate(); !s.ok()) { return Result<Qwen4Geometry>::failure(std::move(s)); }
    return Result<Qwen4Geometry>::success(g);
}

// The real Unsloth qwen4exp converter. Every key is required; nothing falls
// back to the canonical defaults when a qwen4exp checkpoint is present.
[[nodiscard]] Result<Qwen4Geometry> geometry_from_qwen4exp_gguf(const GgufSplitSet& gguf)
{
    const auto&   reader = gguf.primary();
    Qwen4Geometry g;
    Status        st   = Status::success();
    const auto    step = [&](const char* key, uint32_t& dst) {
        if (!st.ok()) { return; }
        auto v = meta_u32_required(reader, luisa::string{ key });
        if (!v.ok())
        {
            st = std::move(v.status);
            return;
        }
        dst = *v.value;
    };
    uint32_t block_count            = 0u;
    uint32_t nextn_layers           = 0u;
    uint32_t heads_per_ngram        = 0u;
    uint32_t ngram_size             = 0u;
    uint32_t ssm_inner_size         = 0u;
    uint32_t rope_dimension_count   = 0u;
    uint32_t attention_value_length = 0u;
    uint32_t attention_key_length   = 0u;
    uint32_t indexer_top_k          = 0u;
    step("qwen4exp.block_count", block_count);
    step("qwen4exp.nextn_predict_layers", nextn_layers);
    step("qwen4exp.embedding_length", g.hidden_size);
    step("qwen4exp.hyper_connection.count", g.hc_streams);
    step("qwen4exp.hyper_connection.low_rank", g.hc_bottleneck);
    step("qwen4exp.full_attention_interval", g.qsa_interval);
    step("qwen4exp.ssm.group_count", g.gdn_qk_heads);
    step("qwen4exp.ssm.time_step_rank", g.gdn_v_heads);
    step("qwen4exp.ssm.state_size", g.gdn_head_dim);
    step("qwen4exp.ssm.conv_kernel", g.gdn_conv_kernel);
    step("qwen4exp.ssm.inner_size", ssm_inner_size);
    step("qwen4exp.attention.head_count", g.qsa_q_heads);
    step("qwen4exp.attention.head_count_kv", g.qsa_kv_heads);
    step("qwen4exp.attention.key_length", attention_key_length);
    step("qwen4exp.attention.value_length", attention_value_length);
    step("qwen4exp.rope.dimension_count", rope_dimension_count);
    step("qwen4exp.attention.indexer.head_count", g.qsa_idx_q_heads);
    step("qwen4exp.attention.indexer.key_length", g.qsa_idx_head_dim);
    step("qwen4exp.attention.indexer.top_k", indexer_top_k);
    step("qwen4exp.expert_count", g.moe_num_experts);
    step("qwen4exp.expert_used_count", g.moe_top_k);
    step("qwen4exp.expert_feed_forward_length", g.moe_intermediate_size);
    step("qwen4exp.expert_shared_feed_forward_length", g.moe_shared_intermediate_size);
    step("qwen4exp.ple.heads_per_ngram", heads_per_ngram);
    step("qwen4exp.ple.ngram_size", ngram_size);
    step("qwen4exp.ple.conv_kernel", g.ple_conv_kernel);
    step("qwen4exp.embedding_length_per_layer_input", g.ple_head_dim);
    if (!st.ok()) { return Result<Qwen4Geometry>::failure(std::move(st)); }
    // The PLE lookup hard-codes a bigram+trigram hash over exactly 16 heads.
    // Anything else must fail closed instead of silently hashing a different
    // n-gram order.
    if (ngram_size != 3u)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument,
            "qwen4exp PLE hash requires ngram_size == 3",
            "qwen4exp.ple.ngram_size"
        );
    }
    if (static_cast<uint64_t>(heads_per_ngram) * 2u != kQwen4PleHeadCount)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument,
            "qwen4exp PLE hash requires heads_per_ngram * 2 == 16",
            "qwen4exp.ple.heads_per_ngram"
        );
    }
    auto context_length = meta_u64_required(reader, "qwen4exp.context_length");
    if (!context_length.ok())
    {
        return Result<Qwen4Geometry>::failure(std::move(context_length.status));
    }
    g.max_context_native = *context_length.value;

    // The two PLE head counts both come from heads_per_ngram (8 bigram + 8
    // trigram = the canonical 16 heads).
    g.ple_bigram_heads  = heads_per_ngram;
    g.ple_trigram_heads = heads_per_ngram;
    g.qsa_head_dim      = attention_key_length;
    if (nextn_layers > 1u)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::unsupported, "qwen4exp declares more than one NextN layer",
            "qwen4exp.nextn_predict_layers"
        );
    }
    if (block_count <= nextn_layers)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument, "qwen4exp block_count is not above nextn_predict_layers",
            "qwen4exp.block_count"
        );
    }
    g.num_layers = block_count - nextn_layers;
    g.has_mtp    = nextn_layers != 0u;

    // PLE layer list: exactly one zero-based decoder layer, and it must be GDN.
    auto ple_layers = meta_i64_array_required(reader, "qwen4exp.ple.layers", 1u);
    if (!ple_layers.ok()) { return Result<Qwen4Geometry>::failure(std::move(ple_layers.status)); }
    const int64_t ple_layer_value = (*ple_layers.value)[0];
    if (ple_layer_value < 0 ||
        static_cast<uint64_t>(ple_layer_value) >= g.num_layers)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument, "qwen4exp PLE layer is out of range",
            "qwen4exp.ple.layers"
        );
    }
    g.ple_layer = static_cast<uint32_t>(ple_layer_value);
    if (!g.is_gdn_layer(g.ple_layer))
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument, "qwen4exp PLE layer is not a GDN layer",
            "qwen4exp.ple.layers"
        );
    }

    // Vocab and PLE table rows come from the real tensors, not from defaults.
    const auto* token_embd = gguf.find_tensor("token_embd.weight").second;
    if (token_embd == nullptr || token_embd->dims.size() != 2u ||
        token_embd->dims[1] > UINT32_MAX)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::not_found, "qwen4exp checkpoint has no usable token_embd.weight",
            "token_embd.weight"
        );
    }
    g.vocab_size = static_cast<uint32_t>(token_embd->dims[1]);
    if (const auto tokens = reader.meta_array("tokenizer.ggml.tokens");
        tokens.has_value() && tokens->size() != g.vocab_size)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument,
            "qwen4exp tokenizer token count differs from token_embd rows",
            "tokenizer.ggml.tokens"
        );
    }
    const auto* ple_table = gguf.ple_tensor();
    if (ple_table == nullptr || ple_table->dims.size() != 2u ||
        ple_table->dims[0] != g.ple_head_dim)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument,
            "qwen4exp PLE table is not [embedding_length_per_layer_input, rows]",
            luisa::string{ kQwen4PleTensorName }
        );
    }
    g.ple_table_rows = ple_table->dims[1];

    // qsa_block_size / top-k blocks from compress_ratios + indexer_top_k.
    auto ratios = meta_i64_array_required(reader, "qwen4exp.attention.compress_ratios", g.num_layers + nextn_layers);
    if (!ratios.ok()) { return Result<Qwen4Geometry>::failure(std::move(ratios.status)); }
    const uint32_t first_qsa = g.qsa_interval == 0u ? UINT32_MAX : g.qsa_interval - 1u;
    if (first_qsa >= g.num_layers || (*ratios.value)[first_qsa] <= 0)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument,
            "qwen4exp compress_ratios do not describe a QSA layer",
            "qwen4exp.attention.compress_ratios"
        );
    }
    g.qsa_block_size = static_cast<uint32_t>((*ratios.value)[first_qsa]);
    if (indexer_top_k == 0u || indexer_top_k % g.qsa_block_size != 0u)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument,
            "qwen4exp indexer top_k is not a whole number of compression blocks",
            "qwen4exp.attention.indexer.top_k"
        );
    }
    g.qsa_top_k_blocks = indexer_top_k / g.qsa_block_size;

    // Per-layer hybrid cross-checks.
    auto recurrent = meta_bool_array_required(reader, "qwen4exp.attention.recurrent_layers", g.num_layers + nextn_layers);
    if (!recurrent.ok()) { return Result<Qwen4Geometry>::failure(std::move(recurrent.status)); }
    for (uint32_t i = 0u; i < g.num_layers; ++i)
    {
        if ((*recurrent.value)[i] != g.is_gdn_layer(i))
        {
            return Result<Qwen4Geometry>::failure(
                StatusCode::invalid_argument,
                "qwen4exp recurrent_layers disagree with full_attention_interval",
                "qwen4exp.attention.recurrent_layers"
            );
        }
        const int64_t want = g.is_qsa_layer(i) ? static_cast<int64_t>(g.qsa_block_size) : 0;
        if ((*ratios.value)[i] != want)
        {
            return Result<Qwen4Geometry>::failure(
                StatusCode::invalid_argument,
                "qwen4exp compress_ratios disagree with the QSA layer pattern",
                "qwen4exp.attention.compress_ratios"
            );
        }
    }
    for (uint32_t i = g.num_layers; i < g.num_layers + nextn_layers; ++i)
    {
        if ((*recurrent.value)[i])
        {
            return Result<Qwen4Geometry>::failure(
                StatusCode::invalid_argument, "qwen4exp NextN layer must be full attention",
                "qwen4exp.attention.recurrent_layers"
            );
        }
        if ((*ratios.value)[i] != static_cast<int64_t>(g.qsa_block_size))
        {
            return Result<Qwen4Geometry>::failure(
                StatusCode::invalid_argument, "qwen4exp NextN compress ratio is wrong",
                "qwen4exp.attention.compress_ratios"
            );
        }
    }

    // Widths, rope and PLE lengths.
    if (ssm_inner_size != g.gdn_v_dim())
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument, "qwen4exp ssm.inner_size != v_heads * head_dim",
            "qwen4exp.ssm.inner_size"
        );
    }
    if (attention_value_length != attention_key_length)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument, "qwen4exp attention key/value lengths differ",
            "qwen4exp.attention.value_length"
        );
    }
    g.qsa_rope_dims      = rope_dimension_count;
    const auto rope_base = reader.meta_f64("qwen4exp.rope.freq_base");
    if (!rope_base.has_value() ||
        static_cast<float>(*rope_base) != kQwen4expRopeTheta)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::unsupported, "qwen4exp rope.freq_base does not match the engine theta",
            "qwen4exp.rope.freq_base"
        );
    }

    const auto norm_eps =
        reader.meta_f64("qwen4exp.attention.layer_norm_rms_epsilon");
    if (!norm_eps.has_value() ||
        static_cast<float>(*norm_eps) != kQwen4expNormEps)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::unsupported,
            "qwen4exp layer_norm_rms_epsilon does not match the engine epsilon",
            "qwen4exp.attention.layer_norm_rms_epsilon"
        );
    }
    if (const auto sections = meta_i64_array_required(reader, "qwen4exp.rope.dimension_sections", 0u);
        sections.ok())
    {
        if (sections.value->size() < 3u || sections.value->size() > 4u)
        {
            return Result<Qwen4Geometry>::failure(
                StatusCode::invalid_argument, "qwen4exp rope.dimension_sections has a bad length",
                "qwen4exp.rope.dimension_sections"
            );
        }
        int64_t sum = 0;
        for (size_t i = 0u; i < 3u && i < sections.value->size(); ++i)
        {
            if ((*sections.value)[i] < 0)
            {
                return Result<Qwen4Geometry>::failure(
                    StatusCode::invalid_argument, "negative qwen4exp rope section",
                    "qwen4exp.rope.dimension_sections"
                );
            }
            sum += (*sections.value)[i];
        }
        if (sections.value->size() == 4u && (*sections.value)[3] != 0)
        {
            return Result<Qwen4Geometry>::failure(
                StatusCode::invalid_argument, "qwen4exp rope text section is not 0",
                "qwen4exp.rope.dimension_sections"
            );
        }
        if (sum * 2 != static_cast<int64_t>(g.qsa_rope_dims))
        {
            return Result<Qwen4Geometry>::failure(
                StatusCode::invalid_argument, "qwen4exp rope sections do not split the rotary width",
                "qwen4exp.rope.dimension_sections"
            );
        }
    }
    else
    {
        return Result<Qwen4Geometry>::failure(std::move(sections.status));
    }
    if (g.ple_head_dim == 0u || g.ple_head_dim % 32u != 0u ||
        g.ple_bigram_heads == 0u || g.ple_trigram_heads == 0u ||
        g.ple_conv_kernel == 0u)
    {
        return Result<Qwen4Geometry>::failure(
            StatusCode::invalid_argument, "qwen4exp PLE geometry is invalid",
            "qwen4exp.ple"
        );
    }
    g.ple_conv_dilation = ngram_size;
    if (auto s = g.validate(); !s.ok()) { return Result<Qwen4Geometry>::failure(std::move(s)); }
    return Result<Qwen4Geometry>::success(g);
}

[[nodiscard]] Result<Qwen4Geometry> geometry_from_gguf(
    const GgufSplitSet& gguf, Qwen4CheckpointLayout layout
)
{
    if (layout == Qwen4CheckpointLayout::qwen4exp)
    {
        return geometry_from_qwen4exp_gguf(gguf);
    }
    return geometry_from_canonical_gguf(gguf.primary());
}

// ---------------------------------------------------------------------------
// PLE hash metadata
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4PleHashParams> hash_params_from_gguf(
    const GgufReader& reader, const Qwen4Geometry& g, Qwen4CheckpointLayout layout
)
{
    const bool any_canonical = reader.metadata("qwen4.ple.multipliers") != nullptr ||
                     reader.metadata("qwen4.ple.primes") != nullptr ||
                     reader.metadata("qwen4.ple.offsets") != nullptr;
    const bool any_exp       = reader.metadata("qwen4exp.ple.layer_multipliers") != nullptr ||
                               reader.metadata("qwen4exp.ple.head_vocab_sizes") != nullptr ||
                               reader.metadata("qwen4exp.ple.head_offsets") != nullptr;
    if (layout == Qwen4CheckpointLayout::canonical && !any_canonical && !any_exp)
    {
        auto p = Qwen4PleHashParams::default_for_geometry(g);
        if (auto s = p.validate(g); !s.ok())
        {
            return Result<Qwen4PleHashParams>::failure(std::move(s));
        }
        return Result<Qwen4PleHashParams>::success(p);
    }
    Qwen4PleHashParams p{};
    if (layout == Qwen4CheckpointLayout::qwen4exp || any_exp)
    {
        auto mult = meta_i64_array_required(reader, "qwen4exp.ple.layer_multipliers", 3u);
        if (!mult.ok()) { return Result<Qwen4PleHashParams>::failure(std::move(mult.status)); }
        auto sizes = meta_i64_array_required(reader, "qwen4exp.ple.head_vocab_sizes", kQwen4PleHeadCount);
        if (!sizes.ok()) { return Result<Qwen4PleHashParams>::failure(std::move(sizes.status)); }
        auto offsets = meta_i64_array_required(reader, "qwen4exp.ple.head_offsets", kQwen4PleHeadCount);
        if (!offsets.ok()) { return Result<Qwen4PleHashParams>::failure(std::move(offsets.status)); }
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            if ((*mult.value)[i] < 0)
            {
                return Result<Qwen4PleHashParams>::failure(
                    StatusCode::invalid_argument, "negative qwen4exp PLE multiplier",
                    "qwen4exp.ple.layer_multipliers"
                );
            }
            p.multipliers[i] = static_cast<uint64_t>((*mult.value)[i]);
        }
        for (uint32_t i = 0u; i < kQwen4PleHeadCount; ++i)
        {
            if ((*sizes.value)[i] <= 0 ||
                (*offsets.value)[i] < 0)
            {
                return Result<Qwen4PleHashParams>::failure(
                    StatusCode::invalid_argument, "invalid qwen4exp PLE head size/offset",
                    "qwen4exp.ple.head_vocab_sizes"
                );
            }
            p.primes[i]  = (*sizes.value)[i];
            p.offsets[i] = static_cast<uint64_t>((*offsets.value)[i]);
        }
        auto eos = meta_i64_required(reader, "qwen4exp.ple.eos_token_id");
        if (!eos.ok()) { return Result<Qwen4PleHashParams>::failure(std::move(eos.status)); }
        p.ple_eos_token_id = *eos.value;
        // Text-only decision (report D2/§9): the PLE image token is a multimodal
        // placeholder, not a text-generation reset; pad resets on the PLE EOS.
        p.ple_pad_token_id = p.ple_eos_token_id;
        if (const auto image = reader.meta_u64("qwen4exp.ple.image_token_id");
            image.has_value() && *image >= g.vocab_size)
        {
            return Result<Qwen4PleHashParams>::failure(
                StatusCode::invalid_argument, "qwen4exp PLE image token is outside the vocab",
                "qwen4exp.ple.image_token_id"
            );
        }
    }
    else
    {
        auto read_array = [&](const char* key, int64_t* dst, uint32_t count) -> Status {
        const auto arr = reader.meta_array(key);
            if (!arr.has_value() || arr->size() != count)
            {
                return Status::error(StatusCode::not_found, "missing or wrong-length Qwen4 PLE metadata array", luisa::string{ key });
        }
            for (uint32_t i = 0u; i < count; ++i)
            {
                auto x = integral_meta_value((*arr)[i], luisa::string{ key });
                if (!x.ok()) { return std::move(x.status); }
                dst[i] = *x.value;
        }
        return Status::success();
    };
        int64_t multipliers_signed[3];
        if (auto s = read_array("qwen4.ple.multipliers", multipliers_signed, 3u); !s.ok())
        {
        return Result<Qwen4PleHashParams>::failure(std::move(s));
    }
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            // Canonical mock metadata stores the uint64 multiplier bit pattern in an int64.
            p.multipliers[i] = static_cast<uint64_t>(multipliers_signed[i]);
        }
        if (auto s = read_array("qwen4.ple.primes", p.primes, 16u); !s.ok())
        {
        return Result<Qwen4PleHashParams>::failure(std::move(s));
    }
    int64_t offsets_signed[16];
        if (auto s = read_array("qwen4.ple.offsets", offsets_signed, 16u); !s.ok())
        {
        return Result<Qwen4PleHashParams>::failure(std::move(s));
    }
        for (uint32_t i = 0u; i < 16u; ++i)
        {
            if (offsets_signed[i] < 0)
            {
                return Result<Qwen4PleHashParams>::failure(
                    StatusCode::invalid_argument, "negative Qwen4 PLE offset",
                    "qwen4.ple.offsets"
                );
        }
        p.offsets[i] = static_cast<uint64_t>(offsets_signed[i]);
    }
    const auto eos = reader.meta_i64("qwen4.ple.eos_token_id");
    const auto pad = reader.meta_i64("qwen4.ple.pad_token_id");
        if (!eos.has_value() || !pad.has_value())
        {
            return Result<Qwen4PleHashParams>::failure(
                StatusCode::not_found, "missing Qwen4 PLE sentinel metadata",
                "qwen4.ple.eos_token_id"
            );
    }
    p.ple_eos_token_id = *eos;
    p.ple_pad_token_id = *pad;
    }
    if (auto s = p.validate(g); !s.ok())
    {
        return Result<Qwen4PleHashParams>::failure(std::move(s));
    }
    return Result<Qwen4PleHashParams>::success(p);
}

// Allowed source dtypes for a manifest tensor.
[[nodiscard]] bool dtype_allowed(const Qwen4RequiredTensor& t, uint32_t gguf_type) noexcept
{
    const auto f32 = static_cast<uint32_t>(GgufTensorType::f32);
    const auto bf16 = static_cast<uint32_t>(GgufTensorType::bf16);
    const auto q8_0 = static_cast<uint32_t>(GgufTensorType::q8_0);
    const auto f16  = static_cast<uint32_t>(GgufTensorType::f16);
    if (t.is_matrix) { return gguf_type == f32 || gguf_type == bf16 || gguf_type == q8_0; }
    // 1-D norms/conv also accept F16: the real Q8_0 trunk stores its PLE
    // depthwise convolution as F16 and the reader widens it exactly.
    return gguf_type == f32 || gguf_type == bf16 || gguf_type == f16;
}

[[nodiscard]] bool ple_dtype_allowed(uint32_t gguf_type) noexcept
{
    return gguf_type == static_cast<uint32_t>(GgufTensorType::bf16) ||
           gguf_type == static_cast<uint32_t>(GgufTensorType::q8_0) ||
           gguf_type == static_cast<uint32_t>(GgufTensorType::q5_1) ||
           gguf_type == static_cast<uint32_t>(GgufTensorType::iq4_nl);
}

// ---------------------------------------------------------------------------
// Canonical target dimensions and GGUF source geometry
// ---------------------------------------------------------------------------
struct CanonicalDims {
    uint64_t rows{ 0 }; // N
    uint64_t cols{ 0 }; // K
};

// ref.dims is canonical GGUF ne order: {K, N} for matrices and conv, {N} for 1-D.
[[nodiscard]] CanonicalDims canonical_dims(luisa::span<const uint64_t> dims) noexcept
{
    if (dims.size() == 1u) { return { 1u, dims[0] }; }
    if (dims.size() == 2u) { return { dims[1], dims[0] }; }
    return {};
}

struct SourceDims {
    uint64_t rows{ 0 }; // flattened source row count (E*N for a 3-D stack)
    uint64_t cols{ 0 }; // K
    uint64_t experts{ 1u };
};

// 1-D source: one row of K elements. 2-D: N rows of K. 3-D: E*N rows of K
// (expert-major).
[[nodiscard]] Result<SourceDims> source_dims(const GgufTensorInfo& info)
{
    uint64_t elements = 0u;
    if (!luisa::qwen::checked_mul(info.dims.empty() ? 0u : info.dims[0], info.dims.size() >= 2u ? info.dims[1] : 1u, elements))
    {
        return Result<SourceDims>::failure(StatusCode::invalid_argument, "GGUF source dimensions overflow", info.name);
    }
    if (info.dims.size() == 1u)
    {
        return Result<SourceDims>::success(SourceDims{ 1u, info.dims[0], 1u });
    }
    if (info.dims.size() == 2u)
    {
        return Result<SourceDims>::success(SourceDims{ info.dims[1], info.dims[0], 1u });
    }
    if (info.dims.size() == 3u)
    {
        uint64_t rows = 0u;
        if (!luisa::qwen::checked_mul(info.dims[1], info.dims[2], rows))
        {
            return Result<SourceDims>::failure(StatusCode::invalid_argument, "3-D GGUF source dimensions overflow", info.name);
        }
        return Result<SourceDims>::success(SourceDims{ rows, info.dims[0], info.dims[2] });
    }
    return Result<SourceDims>::failure(StatusCode::unsupported, "unsupported GGUF source rank", info.name);
}

// ---------------------------------------------------------------------------
// Source descriptors: canonical layout and the real qwen4exp mapping
// ---------------------------------------------------------------------------
[[nodiscard]] Qwen4TensorSource make_source(luisa::string name, uint64_t row_offset, uint64_t row_count, uint64_t col_offset, uint64_t col_count, Qwen4TensorTransform transform, bool mtp)
{
    Qwen4TensorSource s;
    s.name       = std::move(name);
    s.row_offset = row_offset;
    s.row_count  = row_count;
    s.col_offset = col_offset;
    s.col_count  = col_count;
    s.transform  = transform;
    s.mtp        = mtp;
    return s;
}

[[nodiscard]] Qwen4TensorSource canonical_source(const Qwen4RequiredTensor& req)
{
    if (req.dims.size() == 1u)
    {
        return make_source(qwen4_persistent_tensor_name(req.role, req.layer), 0u, 1u, 0u, req.dims[0], Qwen4TensorTransform::none, req.scope == Qwen4TensorScope::mtp);
    }
    return make_source(qwen4_persistent_tensor_name(req.role, req.layer), 0u, req.dims[1], 0u, req.dims[0], Qwen4TensorTransform::none, req.scope == Qwen4TensorScope::mtp);
}

[[nodiscard]] luisa::string real_layer_prefix(uint32_t layer)
{
    luisa::string s = "blk.";
    s += std::to_string(layer);
    s += ".";
    return s;
}

[[nodiscard]] Status fill_persistent_sources(const Qwen4Geometry& g, Qwen4CheckpointLayout layout, const Qwen4RequiredTensor& req, luisa::vector<Qwen4TensorSource>& out)
{
    out.clear();
    if (layout == Qwen4CheckpointLayout::canonical)
    {
        out.emplace_back(canonical_source(req));
        return Status::success();
    }
    const uint64_t H      = g.hidden_size;
    const uint64_t C      = g.hc_streams;
    const uint64_t B      = g.hc_bottleneck;
    const uint64_t SW     = g.stream_width();
    const bool     is_mtp = req.scope == Qwen4TensorScope::mtp;
    const uint32_t layer  = is_mtp ? g.num_layers : req.layer;
    const auto     prefix = real_layer_prefix(layer);
    const auto     src    = [&](luisa::string name, uint64_t ro, uint64_t rc, uint64_t co, uint64_t cc,
                                Qwen4TensorTransform tr = Qwen4TensorTransform::none) {
        out.emplace_back(make_source(std::move(name), ro, rc, co, cc, tr, is_mtp));
    };
    const auto rename = [&](luisa::string        name,
                            Qwen4TensorTransform tr = Qwen4TensorTransform::none) {
        const auto dims = canonical_dims(req.dims);
        src(std::move(name), 0u, dims.rows, 0u, dims.cols, tr);
    };
    const auto row_slice = [&](luisa::string name, uint64_t ro, uint64_t rc,
                               Qwen4TensorTransform tr = Qwen4TensorTransform::none) {
        const auto dims = canonical_dims(req.dims);
        src(std::move(name), ro, rc, 0u, dims.cols, tr);
    };
    const auto norm = [&](luisa::string name) {
        const auto dims = canonical_dims(req.dims);
        src(std::move(name), 0u, 1u, 0u, dims.cols, Qwen4TensorTransform::minus_one);
    };
    switch (req.role)
    {
    case Qwen4TensorRole::token_embd:
        rename("token_embd.weight");
        return Status::success();
    case Qwen4TensorRole::lm_head:
        rename("output.weight");
        return Status::success();
    case Qwen4TensorRole::final_hc_norm:
        norm("output_hc_norm.weight");
        return Status::success();
    case Qwen4TensorRole::final_hc_down:
        rename("output_hc_down.weight");
        return Status::success();
    case Qwen4TensorRole::final_hc_up:
        rename("output_hc_up.weight");
        return Status::success();
    case Qwen4TensorRole::attn_hc_norm:
        norm(prefix + "hc_attn_norm.weight");
        return Status::success();
    case Qwen4TensorRole::attn_hc_down:
        row_slice(prefix + "hc_attn_down_inject.weight", 0u, B);
        return Status::success();
    case Qwen4TensorRole::attn_hc_inject:
        row_slice(prefix + "hc_attn_down_inject.weight", B, C);
        return Status::success();
    case Qwen4TensorRole::attn_hc_up:
        rename(prefix + "hc_attn_up.weight");
        return Status::success();
    case Qwen4TensorRole::moe_hc_norm:
        norm(prefix + "hc_ffn_norm.weight");
        return Status::success();
    case Qwen4TensorRole::moe_hc_down:
        row_slice(prefix + "hc_ffn_down_inject.weight", 0u, B);
        return Status::success();
    case Qwen4TensorRole::moe_hc_inject:
        row_slice(prefix + "hc_ffn_down_inject.weight", B, C);
        return Status::success();
    case Qwen4TensorRole::moe_hc_up:
        rename(prefix + "hc_ffn_up.weight");
        return Status::success();
    case Qwen4TensorRole::moe_router:
        rename(prefix + "ffn_gate_inp.weight");
        return Status::success();
    case Qwen4TensorRole::moe_shared_gate_proj:
        rename(prefix + "ffn_gate_shexp.weight");
        return Status::success();
    case Qwen4TensorRole::moe_shared_up_proj:
        rename(prefix + "ffn_up_shexp.weight");
        return Status::success();
    case Qwen4TensorRole::moe_shared_down_proj:
        rename(prefix + "ffn_down_shexp.weight");
        return Status::success();
    case Qwen4TensorRole::moe_shared_expert_gate:
        src(prefix + "ffn_gate_inp_shexp.weight", 0u, 1u, 0u, H);
        return Status::success();
    case Qwen4TensorRole::gdn_qkv_proj: {
        // q, k rows 0:2*q_dim (no transform); v rows 2*q_dim:qkv_dim (tiled).
        const uint64_t qk = 2u * g.gdn_q_dim();
        const uint64_t v  = g.gdn_v_dim();
        src(prefix + "attn_qkv_gate.weight", 0u, qk, 0u, H);
        src(prefix + "attn_qkv_gate.weight", qk, v, 0u, H,
            Qwen4TensorTransform::v_head_rows);
        return Status::success();
    }
    case Qwen4TensorRole::gdn_z_proj:
        src(prefix + "attn_qkv_gate.weight", g.gdn_qkv_dim(), g.gdn_v_dim(), 0u, H,
            Qwen4TensorTransform::v_head_rows);
        return Status::success();
    case Qwen4TensorRole::gdn_b_proj:
        src(prefix + "ssm_beta_alpha.weight", 0u, g.gdn_v_heads, 0u, H,
            Qwen4TensorTransform::v_head_rows);
        return Status::success();
    case Qwen4TensorRole::gdn_a_proj:
        src(prefix + "ssm_beta_alpha.weight", g.gdn_v_heads, g.gdn_v_heads, 0u, H,
            Qwen4TensorTransform::v_head_rows);
        return Status::success();
    case Qwen4TensorRole::gdn_conv1d_weight: {
        const auto dims = canonical_dims(req.dims);
        src(prefix + "ssm_conv1d.weight", 0u, dims.rows, 0u, dims.cols,
            Qwen4TensorTransform::v_head_channels);
        return Status::success();
    }
    case Qwen4TensorRole::gdn_a_log:
        src(prefix + "ssm_a", 0u, 1u, 0u, g.gdn_v_heads,
            combine_transforms(Qwen4TensorTransform::v_head_vector, Qwen4TensorTransform::negate_log));
        return Status::success();
    case Qwen4TensorRole::gdn_dt_bias:
        src(prefix + "ssm_dt.bias", 0u, 1u, 0u, g.gdn_v_heads,
            Qwen4TensorTransform::v_head_vector);
        return Status::success();
    case Qwen4TensorRole::gdn_out_norm:
        rename(prefix + "ssm_norm.weight");
        return Status::success();
    case Qwen4TensorRole::gdn_out_proj:
        src(prefix + "ssm_out.weight", 0u, H, 0u, g.gdn_v_dim(),
            Qwen4TensorTransform::v_head_cols);
        return Status::success();
    case Qwen4TensorRole::qsa_q_gate_proj:
        rename(prefix + "attn_q.weight");
        return Status::success();
    case Qwen4TensorRole::qsa_k_proj:
        rename(prefix + "attn_k.weight");
        return Status::success();
    case Qwen4TensorRole::qsa_v_proj:
        rename(prefix + "attn_v.weight");
        return Status::success();
    case Qwen4TensorRole::qsa_q_norm:
        norm(prefix + "attn_q_norm.weight");
        return Status::success();
    case Qwen4TensorRole::qsa_k_norm:
        norm(prefix + "attn_k_norm.weight");
        return Status::success();
    case Qwen4TensorRole::qsa_o_proj:
        rename(prefix + "attn_output.weight");
        return Status::success();
    case Qwen4TensorRole::qsa_idx_proj: {
        const uint64_t q = g.qsa_idx_q_heads * g.qsa_idx_head_dim;
        const uint64_t k = g.qsa_idx_head_dim;
        src(prefix + "indexer.q_proj.weight", 0u, q, 0u, H);
        src(prefix + "indexer.k_proj.weight", 0u, k, 0u, H);
        return Status::success();
    }
    case Qwen4TensorRole::qsa_idx_q_norm:
        norm(prefix + "indexer.q_norm.weight");
        return Status::success();
    case Qwen4TensorRole::qsa_idx_k_norm:
        norm(prefix + "indexer.k_norm.weight");
        return Status::success();
    case Qwen4TensorRole::ple_k_proj:
        rename(prefix + "ple_key.weight");
        return Status::success();
    case Qwen4TensorRole::ple_v_proj:
        rename(prefix + "ple_value.weight");
        return Status::success();
    case Qwen4TensorRole::ple_k_norm:
        norm(prefix + "ple_norm_key.weight");
        return Status::success();
    case Qwen4TensorRole::ple_v_norm:
        norm(prefix + "ple_norm_query.weight");
        return Status::success();
    case Qwen4TensorRole::ple_conv_norm:
        norm(prefix + "ple_norm_conv.weight");
        return Status::success();
    case Qwen4TensorRole::ple_conv_weight: {
        const auto dims = canonical_dims(req.dims);
        src(prefix + "ple_conv1d.weight", 0u, dims.rows, 0u, dims.cols);
        return Status::success();
    }
    case Qwen4TensorRole::mtp_fc_hidden_norm:
        norm(prefix + "nextn.hnorm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_fc_emb_norm:
        norm(prefix + "nextn.enorm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_fc_hidden:
        // eh_proj columns [H, 2H) are the fc_hidden half (converter cat
        // order is [fc_embedding, fc_hidden] on dim=1).
        src(prefix + "nextn.eh_proj.weight", 0u, H, H, H);
        return Status::success();
    case Qwen4TensorRole::mtp_fc_embedding:
        src(prefix + "nextn.eh_proj.weight", 0u, H, 0u, H);
        return Status::success();
    case Qwen4TensorRole::mtp_attn_hc_norm:
        norm(prefix + "hc_attn_norm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_attn_hc_down:
        row_slice(prefix + "hc_attn_down_inject.weight", 0u, B);
        return Status::success();
    case Qwen4TensorRole::mtp_attn_hc_inject:
        row_slice(prefix + "hc_attn_down_inject.weight", B, C);
        return Status::success();
    case Qwen4TensorRole::mtp_attn_hc_up:
        rename(prefix + "hc_attn_up.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_qsa_q_gate_proj:
        rename(prefix + "attn_q.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_qsa_k_proj:
        rename(prefix + "attn_k.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_qsa_v_proj:
        rename(prefix + "attn_v.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_qsa_q_norm:
        norm(prefix + "attn_q_norm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_qsa_k_norm:
        norm(prefix + "attn_k_norm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_qsa_o_proj:
        rename(prefix + "attn_output.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_qsa_idx_proj: {
        const uint64_t q = g.qsa_idx_q_heads * g.qsa_idx_head_dim;
        const uint64_t k = g.qsa_idx_head_dim;
        src(prefix + "indexer.q_proj.weight", 0u, q, 0u, H);
        src(prefix + "indexer.k_proj.weight", 0u, k, 0u, H);
        return Status::success();
    }
    case Qwen4TensorRole::mtp_qsa_idx_q_norm:
        norm(prefix + "indexer.q_norm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_qsa_idx_k_norm:
        norm(prefix + "indexer.k_norm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_moe_hc_norm:
        norm(prefix + "hc_ffn_norm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_moe_hc_down:
        row_slice(prefix + "hc_ffn_down_inject.weight", 0u, B);
        return Status::success();
    case Qwen4TensorRole::mtp_moe_hc_inject:
        row_slice(prefix + "hc_ffn_down_inject.weight", B, C);
        return Status::success();
    case Qwen4TensorRole::mtp_moe_hc_up:
        rename(prefix + "hc_ffn_up.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_moe_router:
        rename(prefix + "ffn_gate_inp.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_moe_shared_gate_proj:
        rename(prefix + "ffn_gate_shexp.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_moe_shared_up_proj:
        rename(prefix + "ffn_up_shexp.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_moe_shared_down_proj:
        rename(prefix + "ffn_down_shexp.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_moe_shared_expert_gate:
        src(prefix + "ffn_gate_inp_shexp.weight", 0u, 1u, 0u, H);
        return Status::success();
    case Qwen4TensorRole::mtp_final_hc_norm:
        norm(prefix + "nextn.hc_head_norm.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_final_hc_down:
        rename(prefix + "nextn.hc_head_down.weight");
        return Status::success();
    case Qwen4TensorRole::mtp_final_hc_up:
        rename(prefix + "nextn.hc_head_up.weight");
        return Status::success();
    case Qwen4TensorRole::count:
        break;
    }
    return Status::error(StatusCode::internal_error, "unmapped canonical persistent role", luisa::string{ qwen4_tensor_role_name(req.role) });
}

[[nodiscard]] Status fill_expert_sources(const Qwen4Geometry& g, Qwen4CheckpointLayout layout, uint32_t layer, bool is_mtp, uint32_t expert, luisa::string_view part, luisa::vector<Qwen4TensorSource>& out)
{
    out.clear();
    const uint64_t H       = g.hidden_size;
    const uint64_t I       = g.moe_intermediate_size;
    const bool     is_down = part[0] == 'd';
    const uint64_t rows    = is_down ? H : I;
    const uint64_t cols    = is_down ? I : H;
    if (layout == Qwen4CheckpointLayout::canonical)
    {
        out.emplace_back(make_source(qwen4_routed_expert_tensor_name(layer, is_mtp, expert, part), 0u, rows, 0u, cols, Qwen4TensorTransform::none, is_mtp));
        return Status::success();
    }
    const auto    real_layer = is_mtp ? g.num_layers : layer;
    luisa::string name       = real_layer_prefix(real_layer);
    name += is_down ? "ffn_down_exps.weight" : "ffn_up_exps.weight";
    if (!is_down && part == "gate") { name = real_layer_prefix(real_layer) + "ffn_gate_exps.weight"; }
    out.emplace_back(make_source(std::move(name), static_cast<uint64_t>(expert) * rows, rows, 0u, cols, Qwen4TensorTransform::none, is_mtp));
    return Status::success();
}

[[nodiscard]] Status validate_source_window(const Qwen4TensorRef& ref, const Qwen4TensorSource& source, const GgufTensorInfo& info, bool matrix_role, uint64_t& row_sum) noexcept
{
    auto geom = source_dims(info);
    if (!geom.ok()) { return std::move(geom.status); }
    if (source.row_count == 0u || source.col_count == 0u)
    {
        return Status::error(StatusCode::invalid_argument, "empty Qwen4 source window", source.name);
    }
    if (source.row_offset + source.row_count > geom.value->rows ||
        source.col_offset + source.col_count > geom.value->cols)
    {
        return Status::error(StatusCode::invalid_argument, "Qwen4 source window leaves the GGUF tensor", source.name);
    }
    if (!dtype_allowed(Qwen4RequiredTensor{ ref.role, ref.layer, ref.scope, {}, 0u, 0u, matrix_role }, info.type))
    {
        return Status::error(StatusCode::unsupported, "unsupported Qwen4 source dtype " + luisa::string{ luisa::qwen::gguf_tensor_type_name(info.type) }, source.name);
    }
    row_sum += source.row_count;
    return Status::success();
}

// ---------------------------------------------------------------------------
// Host decoding of one source window (shared by the store and the tests)
// ---------------------------------------------------------------------------
[[nodiscard]] std::pair<GgufReader*, const GgufTensorInfo*>
resolve_source(GgufSplitSet& gguf, const Qwen4TensorSource& source)
{
    return source.mtp ? gguf.find_mtp_tensor(source.name) : gguf.find_tensor(source.name);
}

// Decode `rows` full source rows starting at absolute source row `row0`.
[[nodiscard]] Status read_source_rows_full(GgufReader& reader, const GgufTensorInfo& info, uint64_t cols, uint64_t row0, uint64_t rows, luisa::vector<float>& out) noexcept
{
    constexpr uint64_t kChunkBytes = 8ull * 1024ull * 1024ull;
    uint64_t           chunk_rows  = cols == 0u ? 1u : kChunkBytes / (cols * 4u);
    if (chunk_rows == 0u) { chunk_rows = 1u; }
    if (chunk_rows > rows) { chunk_rows = rows; }
    luisa::vector_resize(out, static_cast<size_t>(rows * cols));
    luisa::vector<std::byte> raw;
    const auto               f32  = static_cast<uint32_t>(GgufTensorType::f32);
    const auto               f16  = static_cast<uint32_t>(GgufTensorType::f16);
    const auto               bf16 = static_cast<uint32_t>(GgufTensorType::bf16);
    const auto               q8_0 = static_cast<uint32_t>(GgufTensorType::q8_0);
    if (info.type == q8_0 && cols % 32u != 0u)
    {
        return Status::error(StatusCode::invalid_argument, "Q8_0 source row requires K % 32 == 0", info.name);
    }
    for (uint64_t done = 0u; done < rows; done += chunk_rows)
    {
        const uint64_t n     = std::min<uint64_t>(chunk_rows, rows - done);
        const uint64_t elems = n * cols;
        float*         dst   = out.data() + done * cols;
        if (info.type == f32)
        {
            if (auto s = reader.read_tensor_bytes_at(
                    info, (row0 + done) * cols * 4u,
                    luisa::span<std::byte>{ reinterpret_cast<std::byte*>(dst),
                                            static_cast<size_t>(elems * 4u) }
                );
                !s.ok())
            {
                return s;
            }
        }
        else if (info.type == f16 || info.type == bf16)
        {
            luisa::vector_resize(raw, static_cast<size_t>(elems * 2u));
            if (auto s = reader.read_tensor_bytes_at(info, (row0 + done) * cols * 2u, raw);
                !s.ok())
            {
                return s;
            }
            for (uint64_t i = 0u; i < elems; ++i)
            {
                const auto lo   = static_cast<uint32_t>(static_cast<uint8_t>(raw[2u * i]));
                const auto hi   = static_cast<uint32_t>(static_cast<uint8_t>(raw[2u * i + 1u]));
                const auto bits = static_cast<uint16_t>(lo | (hi << 8u));
                dst[i]          = info.type == f16 ? luisa::qwen::fp16_to_f32(bits) : luisa::qwen::bf16_to_f32(bits);
            }
        }
        else if (info.type == q8_0)
        {
            const uint64_t row_bytes = (cols / 32u) * luisa::qwen::kQ8_0BlockBytes;
            luisa::vector_resize(raw, static_cast<size_t>(n * row_bytes));
            if (auto s = reader.read_tensor_bytes_at(info, (row0 + done) * row_bytes, raw);
                !s.ok())
            {
                return s;
            }
            const uint64_t blocks = elems / 32u;
            for (uint64_t b = 0u; b < blocks; ++b)
            {
                const std::byte* block = raw.data() + b * luisa::qwen::kQ8_0BlockBytes;
                uint16_t         bits  = 0u;
                std::memcpy(&bits, block, 2u);
                const float scale = luisa::qwen::fp16_to_f32(bits);
                for (uint32_t j = 0u; j < 32u; ++j)
                {
                    dst[b * 32u + j] = scale * static_cast<float>(static_cast<int8_t>(block[2u + j]));
                }
            }
        }
        else
        {
            return Status::error(StatusCode::unsupported, "unsupported Qwen4 source dtype", info.name);
        }
    }
    return Status::success();
}

[[nodiscard]] Status read_source_window(GgufReader& reader, const GgufTensorInfo& info, const Qwen4TensorSource& source, luisa::vector<float>& out) noexcept
{
    auto geom = source_dims(info);
    if (!geom.ok()) { return std::move(geom.status); }
    luisa::vector<float> full;
    if (auto s = read_source_rows_full(reader, info, geom.value->cols, source.row_offset, source.row_count, full);
        !s.ok())
    {
        return s;
    }
    if (source.col_offset == 0u && source.col_count == geom.value->cols)
    {
        out = std::move(full);
        return Status::success();
    }
    luisa::vector_resize(out, static_cast<size_t>(source.row_count * source.col_count));
    for (uint64_t r = 0u; r < source.row_count; ++r)
    {
        std::memcpy(out.data() + r * source.col_count, full.data() + r * geom.value->cols + source.col_offset, static_cast<size_t>(source.col_count * 4u));
    }
    return Status::success();
}

// Tiled V-head order -> canonical grouped order. The converter wrote
// tiled[vi * n_k_heads + kh] = grouped[kh * n_v_per_k + vi]; reading canonical
// head g therefore gathers source head (g % per_k) * n_k_heads + g / per_k.
[[nodiscard]] uint64_t v_head_source_index(uint64_t canonical_head, uint32_t n_k_heads, uint32_t n_v_per_k) noexcept
{
    return (canonical_head % n_v_per_k) * n_k_heads + canonical_head / n_v_per_k;
}

[[nodiscard]] Status permute_v_head_rows(luisa::span<float> values, uint64_t rows, uint64_t cols, uint32_t n_k_heads, uint32_t n_v_heads, uint64_t head_dim) noexcept
{
    if (n_k_heads == 0u || n_v_heads == 0u || n_v_heads % n_k_heads != 0u ||
        rows != static_cast<uint64_t>(n_v_heads) * head_dim || cols == 0u)
    {
        return Status::error(StatusCode::invalid_argument, "v_head_rows does not match the GDN head geometry", "v_head_rows");
    }
    const uint32_t       per_k = n_v_heads / n_k_heads;
    luisa::vector<float> tmp;
    luisa::vector_resize(tmp, values.size());
    std::memcpy(tmp.data(), values.data(), values.size_bytes());
    const uint64_t row_stride = cols;
    for (uint64_t g = 0u; g < n_v_heads; ++g)
    {
        const uint64_t t = v_head_source_index(g, n_k_heads, per_k);
        std::memcpy(values.data() + g * head_dim * row_stride, tmp.data() + t * head_dim * row_stride, static_cast<size_t>(head_dim * row_stride * 4u));
    }
    return Status::success();
}

[[nodiscard]] Status permute_v_head_cols(luisa::span<float> values, uint64_t rows, uint64_t cols, uint32_t n_k_heads, uint32_t n_v_heads, uint64_t head_dim) noexcept
{
    if (n_k_heads == 0u || n_v_heads == 0u || n_v_heads % n_k_heads != 0u ||
        cols != static_cast<uint64_t>(n_v_heads) * head_dim || rows == 0u)
    {
        return Status::error(StatusCode::invalid_argument, "v_head_cols does not match the GDN head geometry", "v_head_cols");
    }
    const uint32_t       per_k = n_v_heads / n_k_heads;
    luisa::vector<float> tmp;
    luisa::vector_resize(tmp, values.size());
    std::memcpy(tmp.data(), values.data(), values.size_bytes());
    for (uint64_t r = 0u; r < rows; ++r)
    {
        float*       dst = values.data() + r * cols;
        const float* src = tmp.data() + r * cols;
        for (uint64_t g = 0u; g < n_v_heads; ++g)
        {
            const uint64_t t = v_head_source_index(g, n_k_heads, per_k);
            std::memcpy(dst + g * head_dim, src + t * head_dim, static_cast<size_t>(head_dim * 4u));
        }
    }
    return Status::success();
}

[[nodiscard]] Status permute_v_head_vector(luisa::span<float> values, uint32_t n_k_heads, uint32_t n_v_heads, uint64_t head_dim) noexcept
{
    if (n_k_heads == 0u || n_v_heads == 0u || n_v_heads % n_k_heads != 0u ||
        values.size() != static_cast<size_t>(n_v_heads) * head_dim)
    {
        return Status::error(StatusCode::invalid_argument, "v_head_vector does not match the GDN head geometry", "v_head_vector");
    }
    const uint32_t       per_k = n_v_heads / n_k_heads;
    luisa::vector<float> tmp;
    luisa::vector_resize(tmp, values.size());
    std::memcpy(tmp.data(), values.data(), values.size_bytes());
    for (uint64_t g = 0u; g < n_v_heads; ++g)
    {
        const uint64_t t = v_head_source_index(g, n_k_heads, per_k);
        std::memcpy(values.data() + g * head_dim, tmp.data() + t * head_dim, static_cast<size_t>(head_dim * 4u));
    }
    return Status::success();
}

[[nodiscard]] Status permute_v_head_channels(luisa::span<float> values, uint64_t channels, uint64_t kernel, const Qwen4Geometry& g) noexcept
{
    if (kernel != g.gdn_conv_kernel || channels != g.gdn_qkv_dim())
    {
        return Status::error(StatusCode::invalid_argument, "v_head_channels does not match the GDN conv geometry", "v_head_channels");
    }
    const uint64_t v_offset   = 2u * g.gdn_q_dim();
    const uint64_t v_channels = g.gdn_v_dim();
    if (v_offset + v_channels > channels)
    {
        return Status::error(StatusCode::internal_error, "GDN conv channel geometry is invalid", "v_head_channels");
    }
    luisa::vector<float> tmp;
    luisa::vector_resize(tmp, values.size());
    std::memcpy(tmp.data(), values.data(), values.size_bytes());
    const uint32_t n_k      = g.gdn_qk_heads;
    const uint32_t n_v      = g.gdn_v_heads;
    const uint32_t per_k    = n_v / n_k;
    const uint64_t head_dim = g.gdn_head_dim;
    for (uint64_t g = 0u; g < n_v; ++g)
    {
        const uint64_t t = v_head_source_index(g, n_k, per_k);
        std::memcpy(values.data() + (v_offset + g * head_dim) * kernel, tmp.data() + (v_offset + t * head_dim) * kernel, static_cast<size_t>(head_dim * kernel * 4u));
    }
    return Status::success();
}

[[nodiscard]] Status apply_source_transform(luisa::span<float> values, uint64_t rows, uint64_t cols, Qwen4TensorTransform transform, const Qwen4Geometry& g) noexcept
{
    if (has_transform(transform, Qwen4TensorTransform::v_head_rows))
    {
        if (rows % g.gdn_v_heads != 0u)
        {
            return Status::error(StatusCode::invalid_argument, "v_head_rows source is not a multiple of the V-head count", "v_head_rows");
        }
        const uint64_t head_dim = rows / g.gdn_v_heads;
        if (head_dim != 1u && head_dim != g.gdn_head_dim)
        {
            return Status::error(StatusCode::invalid_argument, "v_head_rows source head_dim is not 1 or gdn_head_dim", "v_head_rows");
        }
        if (auto s = permute_v_head_rows(values, rows, cols, g.gdn_qk_heads, g.gdn_v_heads, head_dim);
            !s.ok())
        {
            return s;
        }
    }
    if (has_transform(transform, Qwen4TensorTransform::v_head_cols))
    {
        if (cols % g.gdn_v_heads != 0u)
        {
            return Status::error(StatusCode::invalid_argument, "v_head_cols source is not a multiple of the V-head count", "v_head_cols");
        }
        const uint64_t head_dim = cols / g.gdn_v_heads;
        if (head_dim != g.gdn_head_dim)
        {
            return Status::error(StatusCode::invalid_argument, "v_head_cols source head_dim is not gdn_head_dim", "v_head_cols");
        }
        if (auto s = permute_v_head_cols(values, rows, cols, g.gdn_qk_heads, g.gdn_v_heads, head_dim);
            !s.ok())
        {
            return s;
        }
    }
    if (has_transform(transform, Qwen4TensorTransform::v_head_vector))
    {
        if (values.size() != g.gdn_v_heads && values.size() != g.gdn_v_dim())
        {
            return Status::error(StatusCode::invalid_argument, "v_head_vector source is not a GDN V-head vector", "v_head_vector");
        }
        const uint64_t head_dim = values.size() / g.gdn_v_heads;
        if (auto s = permute_v_head_vector(values, g.gdn_qk_heads, g.gdn_v_heads, head_dim);
            !s.ok())
        {
            return s;
        }
    }
    if (has_transform(transform, Qwen4TensorTransform::v_head_channels))
    {
        if (auto s = permute_v_head_channels(values, rows, cols, g); !s.ok()) { return s; }
    }
    if (has_transform(transform, Qwen4TensorTransform::negate_log))
    {
        for (auto& v : values)
        {
            if (!(v < 0.0f) || !std::isfinite(v))
            {
                return Status::error(StatusCode::invalid_argument, "negate_log source value is not a finite negative number", "ssm_a");
            }
            v = std::log(-v);
        }
    }
    if (has_transform(transform, Qwen4TensorTransform::minus_one))
    {
        for (auto& v : values)
        {
            v -= 1.0f;
        }
    }
    return Status::success();
}

[[nodiscard]] Result<luisa::vector<float>> decode_ref_f32(GgufSplitSet& gguf, const Qwen4Geometry& g, const Qwen4TensorRef& ref)
{
    const auto dims = canonical_dims(ref.dims);
    if (dims.rows == 0u || dims.cols == 0u)
    {
        return Result<luisa::vector<float>>::failure(
            StatusCode::internal_error, "canonical tensor dimensions are empty", ref.name
        );
    }
    // Fast path: one source already covering the whole canonical tensor. Decode
    // straight into the returned vector (no full-size `out` + `part` copy).
    if (ref.sources.size() == 1u)
    {
        const auto& source = ref.sources.front();
        if (source.row_offset == 0u && source.row_count == dims.rows &&
            source.col_offset == 0u && source.col_count == dims.cols)
        {
            auto [reader, info] = resolve_source(gguf, source);
            if (info == nullptr)
            {
                return Result<luisa::vector<float>>::failure(
                    StatusCode::not_found, "Qwen4 source tensor missing", source.name
                );
            }
            auto geom = source_dims(*info);
            if (!geom.ok())
            {
                return Result<luisa::vector<float>>::failure(std::move(geom.status));
            }
            // A column slice (offset 0, shorter width) must use the general path:
            // its GGUF row stride is still the full source width.
            if (geom.value->rows == dims.rows && geom.value->cols == dims.cols)
            {
                luisa::vector<float> part;
                if (auto s = read_source_rows_full(*reader, *info, geom.value->cols, 0u, dims.rows, part);
                    !s.ok())
                {
                    return Result<luisa::vector<float>>::failure(std::move(s));
                }
                if (part.size() != dims.rows * dims.cols)
                {
                    return Result<luisa::vector<float>>::failure(
                        StatusCode::internal_error, "Qwen4 source read produced the wrong size",
                        source.name
                    );
                }
                if (auto s = apply_source_transform(part, dims.rows, dims.cols, source.transform, g);
                    !s.ok())
                {
                    return Result<luisa::vector<float>>::failure(std::move(s));
                }
                return Result<luisa::vector<float>>::success(std::move(part));
            }
        }
    }
    luisa::vector<float> out;
    luisa::vector_resize(out, static_cast<size_t>(dims.rows * dims.cols));
    uint64_t row0 = 0u;
    for (const auto& source : ref.sources)
    {
        auto [reader, info] = resolve_source(gguf, source);
        if (info == nullptr)
        {
            return Result<luisa::vector<float>>::failure(
                StatusCode::not_found, "Qwen4 source tensor missing", source.name
            );
        }
        if (source.row_count == 0u || source.col_count != dims.cols)
        {
            return Result<luisa::vector<float>>::failure(
                StatusCode::invalid_argument, "Qwen4 source column window is wrong", source.name
            );
        }
        luisa::vector<float> part;
        if (auto s = read_source_window(*reader, *info, source, part); !s.ok())
        {
            return Result<luisa::vector<float>>::failure(std::move(s));
        }
        if (part.size() != source.row_count * source.col_count)
        {
            return Result<luisa::vector<float>>::failure(
                StatusCode::internal_error, "Qwen4 source read produced the wrong size",
                source.name
            );
        }
        if (auto s = apply_source_transform(part, source.row_count, source.col_count, source.transform, g);
            !s.ok())
        {
            return Result<luisa::vector<float>>::failure(std::move(s));
        }
        if (row0 + source.row_count > dims.rows)
        {
            return Result<luisa::vector<float>>::failure(
                StatusCode::invalid_argument, "Qwen4 source rows exceed the canonical tensor",
                source.name
            );
        }
        std::memcpy(out.data() + row0 * dims.cols, part.data(), static_cast<size_t>(part.size() * 4u));
        row0 += source.row_count;
    }
    if (row0 != dims.rows)
    {
        return Result<luisa::vector<float>>::failure(
            StatusCode::invalid_argument, "Qwen4 source rows do not fill the canonical tensor",
            ref.name
        );
    }
    return Result<luisa::vector<float>>::success(std::move(out));
}

}// namespace

[[nodiscard]] Result<luisa::vector<float>> qwen4_decode_persistent_f32(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry, const Qwen4TensorRef& ref
) noexcept
{
    return decode_ref_f32(gguf, geometry, ref);
}

[[nodiscard]] Result<luisa::vector<float>> qwen4_decode_expert_f32(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry, const Qwen4TensorRef& ref
) noexcept
{
    return decode_ref_f32(gguf, geometry, ref);
}

[[nodiscard]] Result<Qwen4Model> Qwen4Model::load(const GgufSplitSet& gguf, bool enable_mtp, bool allow_vision_ignore)
{
    const auto fail = [](StatusCode code, luisa::string message, luisa::string detail = {}) {
        return Result<Qwen4Model>::failure(code, std::move(message), std::move(detail));
    };
    auto layout_res = detect_checkpoint_layout(gguf.primary());
    if (!layout_res.ok())
    {
        return Result<Qwen4Model>::failure(std::move(layout_res.status));
    }
    const auto layout       = *layout_res.value;
    auto       geometry_res = geometry_from_gguf(gguf, layout);
    if (!geometry_res.ok())
    {
        return Result<Qwen4Model>::failure(std::move(geometry_res.status));
    }
    Qwen4Model model;
    model._layout   = layout;
    model._geometry = *geometry_res.value;
    const auto &g = model._geometry;
    if (const auto arch = gguf.primary().meta_string("general.architecture"); arch.has_value())
    {
        if (layout == Qwen4CheckpointLayout::qwen4exp)
        {
            if (*arch != "qwen4exp")
            {
                return fail(StatusCode::unvalidated, "qwen4exp metadata is stamped with a different architecture", luisa::string{ *arch });
        }
    }
        else if (*arch != "qwen4")
        {
            return fail(StatusCode::unvalidated, "general.architecture is not qwen4", luisa::string{ *arch });
        }
    }
    auto hash_res = hash_params_from_gguf(gguf.primary(), g, layout);
    if (!hash_res.ok())
    {
        return Result<Qwen4Model>::failure(std::move(hash_res.status));
    }
    model._hash = *hash_res.value;
    // A canonical manifest cannot consume the real qwen4exp NextN names; report
    // the layout mismatch directly instead of a generic missing mtp.* tensor.
    if (layout == Qwen4CheckpointLayout::canonical && enable_mtp && gguf.has_external_mtp())
    {
        for (const auto& t : gguf.mtp_reader().tensors())
        {
            if (t.name.find(".nextn.") != luisa::string::npos)
            {
                return fail(StatusCode::unsupported, "external MTP file uses the qwen4exp NextN layer; "
                                                     "the canonical manifest cannot use it",
                            "nextn");
            }
        }
    }

    auto& gguf_mut = const_cast<GgufSplitSet&>(gguf);

    // Resolve every source of one canonical tensor, validate its window and
    // dtype, and aggregate the ref's source dtype for the weight-format gate.
    const auto make_ref = [&](Qwen4TensorRole role, uint32_t layer, Qwen4TensorScope scope,
                              const Qwen4RequiredTensor& req, const luisa::string& name,
                              luisa::vector<Qwen4TensorSource> sources)
        -> Result<Qwen4TensorRef> {
        if (sources.empty())
        {
            return Result<Qwen4TensorRef>::failure(
                StatusCode::internal_error, "canonical tensor has no sources", name
            );
        }
        const auto     dims = canonical_dims(req.dims);
        Qwen4TensorRef ref;
        ref.role             = role;
        ref.layer            = layer;
        ref.scope            = scope;
        ref.name             = name;
        ref.dims             = req.dims;
        uint64_t row_sum     = 0u;
        uint32_t source_type = 0u;
        bool     have_type   = false;
        for (const auto& source : sources)
        {
            auto [reader, info] = resolve_source(gguf_mut, source);
            if (info == nullptr)
            {
                return Result<Qwen4TensorRef>::failure(
                    StatusCode::not_found, "Qwen4 source tensor missing", source.name
                );
            }
            if (source.col_count != dims.cols)
            {
                return Result<Qwen4TensorRef>::failure(
                    StatusCode::invalid_argument,
                    "Qwen4 source column window does not match the canonical tensor",
                    source.name
                );
            }
            if (auto s = validate_source_window(ref, source, *info, req.is_matrix, row_sum);
                !s.ok())
            {
                return Result<Qwen4TensorRef>::failure(std::move(s));
            }
            if (!have_type || info->type == static_cast<uint32_t>(GgufTensorType::q8_0))
            {
                source_type = info->type;
                have_type   = true;
            }
            ref.data_size += info->data_size;
        }
        if (row_sum != dims.rows)
        {
            return Result<Qwen4TensorRef>::failure(
                StatusCode::invalid_argument,
                "Qwen4 source rows do not fill the canonical tensor", name
            );
        }
        ref.gguf_type = source_type;
        ref.sources   = std::move(sources);
        return Result<Qwen4TensorRef>::success(std::move(ref));
    };

    // ---- persistent manifest -------------------------------------------------
    const auto required = qwen4_required_persistent_tensors(g, enable_mtp);
    model._persistent.reserve(required.size());
    for (const auto& req : required)
    {
        const auto name = qwen4_persistent_tensor_name(req.role, req.layer);
        if (name.empty())
        {
            return fail(StatusCode::internal_error, "unnamed persistent role", luisa::string{ qwen4_tensor_role_name(req.role) });
        }
        luisa::vector<Qwen4TensorSource> sources;
        if (auto s = fill_persistent_sources(g, layout, req, sources); !s.ok())
        {
            return Result<Qwen4Model>::failure(std::move(s));
        }
        auto ref = make_ref(req.role, req.layer, req.scope, req, name, std::move(sources));
        if (!ref.ok()) { return Result<Qwen4Model>::failure(std::move(ref.status)); }
        model._persistent.emplace_back(std::move(*ref.value));
    }
    model._has_mtp = enable_mtp;

    // ---- routed experts -------------------------------------------------------
    const uint32_t trunk_layers = g.num_layers;
    const uint64_t trunk_experts = static_cast<uint64_t>(trunk_layers) * g.moe_num_experts;
    const uint64_t mtp_experts = enable_mtp ? g.moe_num_experts : 0u;
    model._experts.reserve(static_cast<size_t>((trunk_experts + mtp_experts) * 3u));
    const auto add_expert = [&](uint32_t layer, bool is_mtp, uint32_t expert) -> Status {
        for (const auto* part : { "gate", "up", "down" })
        {
            const bool is_down = part[0] == 'd';
            const uint64_t rows = is_down ? g.hidden_size : g.moe_intermediate_size;
            const uint64_t cols = is_down ? g.moe_intermediate_size : g.hidden_size;
            const auto          name    = qwen4_routed_expert_tensor_name(layer, is_mtp, expert, part);
            Qwen4RequiredTensor req;
            req.role      = Qwen4TensorRole::count; // experts are not persistent roles
            req.layer     = is_mtp ? kQwen4GlobalLayer : layer;
            req.scope     = is_mtp ? Qwen4TensorScope::mtp : Qwen4TensorScope::trunk;
            req.rows      = rows;
            req.cols      = cols;
            req.is_matrix = true;
            req.dims      = { cols, rows };
            luisa::vector<Qwen4TensorSource> sources;
            if (auto s = fill_expert_sources(g, layout, layer, is_mtp, expert, part, sources);
                !s.ok())
            {
                return s;
            }
            auto ref = make_ref(req.role, req.layer, req.scope, req, name, std::move(sources));
            if (!ref.ok()) { return std::move(ref.status); }
            model._experts.emplace_back(std::move(*ref.value));
        }
        return Status::success();
    };
    for (uint32_t layer = 0u; layer < trunk_layers; ++layer)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            if (auto s = add_expert(layer, false, e); !s.ok())
            {
                return Result<Qwen4Model>::failure(std::move(s));
            }
        }
    }
    if (enable_mtp)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            if (auto s = add_expert(0u, true, e); !s.ok())
            {
                return Result<Qwen4Model>::failure(std::move(s));
            }
        }
    }

    // ---- PLE table -------------------------------------------------------------
    {
        const auto *info = gguf.ple_tensor();
        if (info == nullptr)
        {
            return fail(StatusCode::not_found, "PLE table tensor is not available", luisa::string{ kQwen4PleTensorName });
        }
        const uint64_t want_dims[2] = {g.ple_head_dim, g.ple_table_rows};
        if (info->dims.size() != 2u || info->dims[0] != want_dims[0] ||
            info->dims[1] != want_dims[1])
        {
            return fail(StatusCode::invalid_argument, "PLE table shape is not [ple_head_dim, ple_table_rows]", luisa::string{ kQwen4PleTensorName });
        }
        if (!ple_dtype_allowed(info->type))
        {
            return fail(StatusCode::unsupported, "unsupported PLE table dtype " + luisa::string{ luisa::qwen::gguf_tensor_type_name(info->type) }, luisa::string{ kQwen4PleTensorName });
        }
        Qwen4TensorRef ref;
        ref.role = Qwen4TensorRole::count;
        ref.layer = kQwen4GlobalLayer;
        ref.scope = Qwen4TensorScope::ple_table;
        ref.name = luisa::string{kQwen4PleTensorName};
        ref.dims = info->dims;
        ref.gguf_type = info->type;
        ref.data_size = info->data_size;
        ref.sources.emplace_back(make_source(luisa::string{ kQwen4PleTensorName }, 0u, info->dims[1], 0u, info->dims[0], Qwen4TensorTransform::none, false));
        model._ple = std::move(ref);
        // A standalone --ple override is a DEDICATED table file: it must carry
        // exactly the table and nothing else. A table living in a shard may share
        // that shard with trunk tensors (the N-shard generalization); any unknown
        // extra tensor there is still caught by the scan below.
        if (gguf.ple_is_override() && gguf.ple_reader().tensors().size() != 1u)
        {
            return fail(StatusCode::invalid_argument, "--ple override carries unexpected extra tensors", luisa::string{ kQwen4PleTensorName });
        }
    }

    // ---- unknown-tensor rejection ----------------------------------------------
    // Known source names of every consumed ref. The NextN layer's names are
    // additionally collected even when MTP is disabled so the complete layer can
    // be ignored cleanly (the real trunk bundles it).
    luisa::vector<luisa::string_view> known_names;
    known_names.reserve(model._persistent.size() + model._experts.size() + 2u);
    for (const auto& r : model._persistent)
    {
        for (const auto& s : r.sources)
        {
            known_names.emplace_back(s.name);
        }
    }
    for (const auto& r : model._experts)
    {
        for (const auto& s : r.sources)
        {
            known_names.emplace_back(s.name);
        }
    }
        known_names.emplace_back(kQwen4PleTensorName);
    std::sort(known_names.begin(), known_names.end());
    const auto known = [&](luisa::string_view name) {
        return std::binary_search(known_names.begin(), known_names.end(), name);
    };

    luisa::vector<luisa::string> mtp_layer_names;
    const auto                   collect_mtp_sources = [&]() {
        if (layout != Qwen4CheckpointLayout::qwen4exp) { return; }
        for (const auto& req : qwen4_required_persistent_tensors(g, true))
        {
            if (req.scope != Qwen4TensorScope::mtp) { continue; }
            luisa::vector<Qwen4TensorSource> sources;
            if (fill_persistent_sources(g, layout, req, sources).ok())
            {
                for (const auto& s : sources)
                {
                    mtp_layer_names.emplace_back(s.name);
                }
            }
        }
        for (const auto* part : { "gate", "up", "down" })
        {
            luisa::vector<Qwen4TensorSource> sources;
            if (fill_expert_sources(g, layout, g.num_layers, true, 0u, part, sources).ok())
            {
                for (const auto& s : sources)
                {
                    mtp_layer_names.emplace_back(s.name);
                }
            }
        }
        std::sort(mtp_layer_names.begin(), mtp_layer_names.end());
        mtp_layer_names.erase(std::unique(mtp_layer_names.begin(), mtp_layer_names.end()), mtp_layer_names.end());
    };
    collect_mtp_sources();
    const auto is_mtp_layer_tensor = [&](luisa::string_view name) {
        if (layout != Qwen4CheckpointLayout::qwen4exp) { return name.starts_with("mtp."); }
        luisa::string prefix = "blk.";
        prefix += std::to_string(g.num_layers);
        prefix += ".";
        return name.starts_with(prefix) ||
               name.find(".nextn.") != luisa::string_view::npos;
    };
    const auto is_known_mtp_tensor = [&](luisa::string_view name) {
        return std::binary_search(mtp_layer_names.begin(), mtp_layer_names.end(), name);
    };

    const auto scan = [&](const GgufReader& reader, bool is_mtp_file) -> Status {
        for (const auto& t : reader.tensors())
        {
        if (known(t.name)) { continue; }
            if (t.name.starts_with("vision."))
            {
                if (allow_vision_ignore) { continue; }
                return Status::error(StatusCode::unsupported, "vision tensors are present but vision ignoring is disabled", t.name);
            }
            if (is_mtp_file)
            {
                if (!enable_mtp) { continue; } // external MTP, cleanly ignored
                return Status::error(StatusCode::invalid_argument, "unexpected tensor in external MTP file", t.name);
            }
            if (layout == Qwen4CheckpointLayout::qwen4exp)
            {
                if (is_mtp_layer_tensor(t.name))
                {
                    if (!enable_mtp) { continue; } // complete NextN layer, ignored
                    if (is_known_mtp_tensor(t.name)) { continue; }
                    return Status::error(StatusCode::invalid_argument, "unmapped tensor in the qwen4exp NextN layer", t.name);
                }
                if (t.name.starts_with("mtp."))
                {
                    return Status::error(StatusCode::invalid_argument, "canonical mtp.* tensor in a qwen4exp checkpoint", t.name);
                }
                return Status::error(StatusCode::invalid_argument, "unexpected tensor in Qwen4 checkpoint", t.name);
            }
            if (t.name.starts_with("mtp."))
            {
            if (!enable_mtp) { continue; }// optional MTP, cleanly ignored
                return Status::error(StatusCode::not_found, "checkpoint declares mtp.* tensors but the manifest rejected them", t.name);
        }
            return Status::error(StatusCode::invalid_argument, "unexpected tensor in Qwen4 checkpoint", t.name);
        }
        return Status::success();
    };
    for (uint32_t i = 0u; i < gguf.shard_count(); ++i)
    {
        if (auto s = scan(gguf.shard(i), false); !s.ok())
        {
            return Result<Qwen4Model>::failure(std::move(s));
        }
    }
    if (gguf.has_external_mtp() && enable_mtp)
    {
        if (auto s = scan(gguf.mtp_reader(), true); !s.ok())
        {
            return Result<Qwen4Model>::failure(std::move(s));
        }
    }
    return Result<Qwen4Model>::success(std::move(model));
}

[[nodiscard]] Status qwen4_validate_checkpoint_weight_format(const Qwen4Model& model, Qwen4WeightFormat format, bool allow_lossy_requant) noexcept
{
    if (format == Qwen4WeightFormat::q8_0) { return Status::success(); }
    // PR-2: the explicit opt-in only lifts the Q8_0-source rejection; the
    // BF16/F32 source behavior (accepted for every destination) is unchanged.
    if (allow_lossy_requant) { return Status::success(); }
    const auto q8 = static_cast<uint32_t>(GgufTensorType::q8_0);
    const auto check = [format](const Qwen4TensorRef& ref) -> Status {
        if (ref.gguf_type != static_cast<uint32_t>(GgufTensorType::q8_0))
        {
            return Status::success();
        }
        return Status::error(
            StatusCode::unsupported,
            "checkpoint stores tensors as Q8_0; scheduling with --weight-format " +
                luisa::string{ qwen4_weight_format_name(format) } +
                " would silently dequantize them (pass --weight-format q8_0)",
            ref.name
        );
    };
    for (const auto& ref : model.persistent_tensors())
    {
        if (auto s = check(ref); !s.ok()) { return s; }
    }
    for (const auto& ref : model.expert_tensors())
    {
        if (auto s = check(ref); !s.ok()) { return s; }
    }
    return Status::success();
}

[[nodiscard]] const Qwen4TensorRef* Qwen4Model::find(Qwen4TensorRole role, uint32_t layer) const noexcept
{
    for (const auto& r : _persistent)
    {
        if (r.role == role && r.layer == layer) { return &r; }
    }
    return nullptr;
}

}// namespace luisa::qwen4
