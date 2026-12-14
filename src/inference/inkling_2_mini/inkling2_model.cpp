// Inkling-2-Mini -- checkpoint manifest, host weights and GGUF loader.
#include "inference/inkling_2_mini/inkling2_model.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "inference/common/dtypes.h"

namespace luisa::inkling2
{

using luisa::inference::GgufReader;
using luisa::inference::GgufTensorInfo;
using luisa::inference::GgufTensorType;

namespace
{

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

struct RoleInfo
{
    Inkling2TensorRole role;
    const char *name;
    const char *gguf_suffix;
    bool per_layer;
    bool loop_core;
};

// Table order MUST match the Inkling2TensorRole enumerator order.
constexpr RoleInfo kRoleTable[] = {
    {Inkling2TensorRole::token_embd, "token_embd", "token_embd.weight", false, false},
    {Inkling2TensorRole::token_embd_norm, "token_embd_norm", "token_embd_norm.weight", false, false},
    {Inkling2TensorRole::output, "output", "output.weight", false, false},
    {Inkling2TensorRole::output_norm, "output_norm", "output_norm.weight", false, false},
    {Inkling2TensorRole::output_res_query, "output_res_query", "output_res_query.weight", false, false},
    {Inkling2TensorRole::attn_norm, "attn_norm", "attn_norm.weight", true, false},
    {Inkling2TensorRole::attn_q_inp_norm, "attn_q_inp_norm", "attn_q_inp_norm.weight", true, false},
    {Inkling2TensorRole::attn_k_inp_norm, "attn_k_inp_norm", "attn_k_inp_norm.weight", true, false},
    {Inkling2TensorRole::attn_v_inp_norm, "attn_v_inp_norm", "attn_v_inp_norm.weight", true, false},
    {Inkling2TensorRole::attn_k_conv_proj, "attn_k_conv_proj", "attn_k_conv_proj.weight", true, false},
    {Inkling2TensorRole::attn_v_conv_proj, "attn_v_conv_proj", "attn_v_conv_proj.weight", true, false},
    {Inkling2TensorRole::attn_res_query, "attn_res_query", "attn_res_query.weight", true, false},
    {Inkling2TensorRole::attn_q, "attn_q", "attn_q.weight", true, false},
    {Inkling2TensorRole::attn_k, "attn_k", "attn_k.weight", true, false},
    {Inkling2TensorRole::attn_v, "attn_v", "attn_v.weight", true, false},
    {Inkling2TensorRole::attn_o, "attn_o", "attn_output.weight", true, false},
    {Inkling2TensorRole::attn_gate, "attn_gate", "attn_gate.weight", true, false},
    {Inkling2TensorRole::attn_q_clip, "attn_q_clip", "attn_q_clip.weight", true, false},
    {Inkling2TensorRole::attn_sink_proj, "attn_sink_proj", "attn_sink_proj.weight", true, false},
    {Inkling2TensorRole::attn_rel, "attn_rel", "attn_rel.weight", true, false},
    {Inkling2TensorRole::attn_rel_bias, "attn_rel_bias", "attn_rel_bias.weight", true, false},
    {Inkling2TensorRole::attn_rel_clip, "attn_rel_clip", "attn_rel_clip.weight", true, false},
    {Inkling2TensorRole::attn_k_conv, "attn_k_conv", "attn_k_conv.weight", true, false},
    {Inkling2TensorRole::attn_v_conv, "attn_v_conv", "attn_v_conv.weight", true, false},
    {Inkling2TensorRole::attn_post_conv, "attn_post_conv", "attn_post_conv.weight", true, false},
    {Inkling2TensorRole::ffn_res_query, "ffn_res_query", "ffn_res_query.weight", true, false},
    {Inkling2TensorRole::ffn_norm, "ffn_norm", "ffn_norm.weight", true, false},
    {Inkling2TensorRole::ffn_gate_inp, "ffn_gate_inp", "ffn_gate_inp.weight", true, false},
    {Inkling2TensorRole::exp_probs_b, "exp_probs_b", "exp_probs_b.bias", true, false},
    {Inkling2TensorRole::ffn_post_conv, "ffn_post_conv", "ffn_post_conv.weight", true, false},
    {Inkling2TensorRole::loop_msg_query, "loop_msg_query", "loop_msg_query.weight", true, true},
    {Inkling2TensorRole::loop_q_ctrl_down, "loop_q_ctrl_down", "loop_q_ctrl_down.weight", true, true},
    {Inkling2TensorRole::loop_q_ctrl_gain, "loop_q_ctrl_gain", "loop_q_ctrl_gain.weight", true, true},
    {Inkling2TensorRole::loop_q_ctrl_forget, "loop_q_ctrl_forget", "loop_q_ctrl_forget.weight", true, true},
    {Inkling2TensorRole::loop_k_ctrl_down, "loop_k_ctrl_down", "loop_k_ctrl_down.weight", true, true},
    {Inkling2TensorRole::loop_k_ctrl_gain, "loop_k_ctrl_gain", "loop_k_ctrl_gain.weight", true, true},
    {Inkling2TensorRole::loop_k_ctrl_forget, "loop_k_ctrl_forget", "loop_k_ctrl_forget.weight", true, true},
    {Inkling2TensorRole::loop_v_ctrl_down, "loop_v_ctrl_down", "loop_v_ctrl_down.weight", true, true},
    {Inkling2TensorRole::loop_v_ctrl_gain, "loop_v_ctrl_gain", "loop_v_ctrl_gain.weight", true, true},
    {Inkling2TensorRole::loop_v_ctrl_forget, "loop_v_ctrl_forget", "loop_v_ctrl_forget.weight", true, true},
    {Inkling2TensorRole::loop_ffn_ctrl_down, "loop_ffn_ctrl_down", "loop_ffn_ctrl_down.weight", true, true},
    {Inkling2TensorRole::loop_ffn_ctrl_gain, "loop_ffn_ctrl_gain", "loop_ffn_ctrl_gain.weight", true, true},
    {Inkling2TensorRole::loop_ffn_ctrl_forget, "loop_ffn_ctrl_forget", "loop_ffn_ctrl_forget.weight", true, true},
    {Inkling2TensorRole::ffn_gate_up_exps, "ffn_gate_up_exps", "ffn_gate_up_exps.weight", true, false},
    {Inkling2TensorRole::ffn_down_exps, "ffn_down_exps", "ffn_down_exps.weight", true, false},
};

static_assert(sizeof(kRoleTable) / sizeof(kRoleTable[0]) == kInkling2RoleCount);

[[nodiscard]] const RoleInfo &role_info(Inkling2TensorRole role) noexcept
{
    const auto index = static_cast<uint32_t>(role);
    return kRoleTable[index < kInkling2RoleCount ? index : 0u];
}

// Tensor name prefixes that belong to capabilities this text-only engine does
// not implement; they are tolerated (ignored) instead of failing the open.
[[nodiscard]] bool is_ignorable_tensor_name(luisa::string_view name) noexcept
{
    static constexpr luisa::string_view prefixes[] = {
        "mmproj", "v.", "vision", "mtp", "nextn", "dspark", "rope_freqs"};
    for (const auto prefix : prefixes)
    {
        if (name.size() >= prefix.size() && name.substr(0u, prefix.size()) == prefix)
        {
            return true;
        }
    }
    // NVFP4 outer-scale companions (per-expert scales). They are only meaningful
    // for NVFP4 payloads, which this reader rejects by type; a checkpoint whose
    // main tensors are supported simply ignores them.
    constexpr luisa::string_view scale_suffixes[] = {
        ".ffn_gate_up_exps.scale", ".ffn_down_exps.scale"};
    for (const auto suffix : scale_suffixes)
    {
        if (name.size() >= suffix.size() &&
            name.substr(name.size() - suffix.size(), suffix.size()) == suffix)
        {
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool dtype_supported(uint32_t type) noexcept
{
    return type == static_cast<uint32_t>(GgufTensorType::f32) ||
           type == static_cast<uint32_t>(GgufTensorType::f16) ||
           type == static_cast<uint32_t>(GgufTensorType::bf16) ||
           type == static_cast<uint32_t>(GgufTensorType::q8_0);
}

}// namespace

// ---------------------------------------------------------------------------
// Role helpers.
// ---------------------------------------------------------------------------
luisa::string_view inkling2_tensor_role_name(Inkling2TensorRole role) noexcept
{
    return role_info(role).name;
}

bool inkling2_role_is_per_layer(Inkling2TensorRole role) noexcept
{
    return role_info(role).per_layer;
}

bool inkling2_role_is_loop_core(Inkling2TensorRole role) noexcept
{
    return role_info(role).loop_core;
}

bool inkling2_role_is_dense_f32(Inkling2TensorRole role) noexcept
{
    switch (role)
    {
        case Inkling2TensorRole::token_embd_norm:
        case Inkling2TensorRole::output_norm:
        case Inkling2TensorRole::output_res_query:
        case Inkling2TensorRole::attn_norm:
        case Inkling2TensorRole::attn_q_inp_norm:
        case Inkling2TensorRole::attn_k_inp_norm:
        case Inkling2TensorRole::attn_v_inp_norm:
        case Inkling2TensorRole::attn_res_query:
        case Inkling2TensorRole::attn_q_clip:
        case Inkling2TensorRole::attn_rel_bias:
        case Inkling2TensorRole::attn_rel_clip:
        case Inkling2TensorRole::attn_k_conv:
        case Inkling2TensorRole::attn_v_conv:
        case Inkling2TensorRole::attn_post_conv:
        case Inkling2TensorRole::ffn_res_query:
        case Inkling2TensorRole::ffn_norm:
        case Inkling2TensorRole::exp_probs_b:
        case Inkling2TensorRole::ffn_post_conv:
        case Inkling2TensorRole::loop_msg_query: return true;
        default: return false;
    }
}

bool inkling2_role_exists_for_layer(Inkling2TensorRole role, uint32_t layer,
                                    const Inkling2Geometry &geometry) noexcept
{
    const auto &info = role_info(role);
    if (!info.per_layer)
    {
        return true;
    }
    if (layer >= geometry.num_physical_layers)
    {
        return false;
    }
    if (info.loop_core)
    {
        return geometry.is_core_layer(layer);
    }
    const bool swa = geometry.is_swa_layer(layer);
    switch (role)
    {
        case Inkling2TensorRole::attn_norm: return swa;
        case Inkling2TensorRole::attn_q_inp_norm:
        case Inkling2TensorRole::attn_k_inp_norm:
        case Inkling2TensorRole::attn_v_inp_norm:
        case Inkling2TensorRole::attn_k_conv_proj:
        case Inkling2TensorRole::attn_v_conv_proj: return !swa;
        case Inkling2TensorRole::attn_res_query: return layer != 0u;
        default: return true;
    }
}

luisa::string inkling2_tensor_gguf_name(Inkling2TensorRole role, uint32_t layer,
                                        const Inkling2Geometry &geometry) noexcept
{
    if (!inkling2_role_exists_for_layer(role, layer, geometry))
    {
        return {};
    }
    const auto &info = role_info(role);
    luisa::string name;
    if (info.per_layer)
    {
        name = "blk.";
        name += std::to_string(layer).c_str();
        name += ".";
    }
    name += info.gguf_suffix;
    return name;
}

bool inkling2_tensor_shape(Inkling2TensorRole role, uint32_t layer,
                           const Inkling2Geometry &geometry,
                           uint32_t &rows_out, uint32_t &cols_out) noexcept
{
    if (!inkling2_role_exists_for_layer(role, layer, geometry))
    {
        return false;
    }
    const uint32_t H = geometry.hidden_size;
    const uint32_t E = geometry.moe_num_experts;
    const uint32_t I = geometry.moe_intermediate_size;
    const uint32_t Q = geometry.q_dim();
    const uint32_t KV = geometry.kv_dim();
    const uint32_t K = geometry.sconv_kernel_size;
    switch (role)
    {
        case Inkling2TensorRole::token_embd:
        case Inkling2TensorRole::output:
            rows_out = geometry.vocab_size_padded;
            cols_out = H;
            return true;
        case Inkling2TensorRole::token_embd_norm:
        case Inkling2TensorRole::output_norm:
            rows_out = 1u;
            cols_out = H;
            return true;
        case Inkling2TensorRole::output_res_query:
        case Inkling2TensorRole::ffn_res_query:
            rows_out = 1u;
            cols_out = H;
            return true;
        case Inkling2TensorRole::attn_norm:
        case Inkling2TensorRole::attn_q_inp_norm:
        case Inkling2TensorRole::attn_k_inp_norm:
        case Inkling2TensorRole::attn_v_inp_norm:
        case Inkling2TensorRole::ffn_norm:
            rows_out = 1u;
            cols_out = H;
            return true;
        case Inkling2TensorRole::attn_res_query:
            rows_out = geometry.is_swa_layer(layer) ? 1u : 3u;
            cols_out = H;
            return true;
        case Inkling2TensorRole::attn_q:
        case Inkling2TensorRole::attn_gate:
            rows_out = Q;
            cols_out = H;
            return true;
        case Inkling2TensorRole::attn_k:
        case Inkling2TensorRole::attn_v:
            rows_out = KV;
            cols_out = H;
            return true;
        case Inkling2TensorRole::attn_o:
            rows_out = H;
            cols_out = Q;
            return true;
        case Inkling2TensorRole::attn_q_clip:
            rows_out = geometry.num_attention_heads;
            cols_out = geometry.head_dim;
            return true;
        case Inkling2TensorRole::attn_sink_proj:
            rows_out = geometry.num_attention_heads;
            cols_out = H;
            return true;
        case Inkling2TensorRole::attn_rel:
            rows_out = geometry.rel_dim();
            cols_out = H;
            return true;
        case Inkling2TensorRole::attn_rel_bias:
            rows_out = geometry.rel_extent;
            cols_out = geometry.d_rel;
            return true;
        case Inkling2TensorRole::attn_rel_clip:
            rows_out = geometry.num_attention_heads;
            cols_out = geometry.d_rel;
            return true;
        case Inkling2TensorRole::attn_k_conv:
        case Inkling2TensorRole::attn_v_conv:
            rows_out = KV;
            cols_out = K;
            return true;
        case Inkling2TensorRole::attn_post_conv:
        case Inkling2TensorRole::ffn_post_conv:
            rows_out = H;
            cols_out = K;
            return true;
        case Inkling2TensorRole::attn_k_conv_proj:
        case Inkling2TensorRole::attn_v_conv_proj:
            rows_out = K * geometry.num_kv_heads;
            cols_out = H;
            return true;
        case Inkling2TensorRole::ffn_gate_inp:
            rows_out = E;
            cols_out = H;
            return true;
        case Inkling2TensorRole::exp_probs_b:
            rows_out = 1u;
            cols_out = E;
            return true;
        case Inkling2TensorRole::loop_msg_query:
            rows_out = 4u;
            cols_out = H;
            return true;
        case Inkling2TensorRole::loop_q_ctrl_down:
        case Inkling2TensorRole::loop_k_ctrl_down:
        case Inkling2TensorRole::loop_v_ctrl_down:
        case Inkling2TensorRole::loop_ffn_ctrl_down:
            rows_out = geometry.loop_gate_rank;
            cols_out = 2u * H;
            return true;
        case Inkling2TensorRole::loop_q_ctrl_gain:
        case Inkling2TensorRole::loop_q_ctrl_forget:
        case Inkling2TensorRole::loop_k_ctrl_gain:
        case Inkling2TensorRole::loop_k_ctrl_forget:
        case Inkling2TensorRole::loop_v_ctrl_gain:
        case Inkling2TensorRole::loop_v_ctrl_forget:
        case Inkling2TensorRole::loop_ffn_ctrl_gain:
        case Inkling2TensorRole::loop_ffn_ctrl_forget:
            rows_out = H;
            cols_out = geometry.loop_gate_rank;
            return true;
        case Inkling2TensorRole::ffn_gate_up_exps:
            rows_out = E * geometry.gate_up_cols();
            cols_out = H;
            return true;
        case Inkling2TensorRole::ffn_down_exps:
            rows_out = E * H;
            cols_out = I;
            return true;
        case Inkling2TensorRole::count:
            break;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Dense F32 master weights.
// ---------------------------------------------------------------------------
void Inkling2HostWeights::allocate(const Inkling2Geometry &g) noexcept
{
    geometry = g;
    const uint64_t slots = static_cast<uint64_t>(kInkling2RoleCount) *
                           (static_cast<uint64_t>(g.num_physical_layers) + 1u);
    persistent.clear();
    persistent.resize(static_cast<size_t>(slots));
    experts_gate_up.clear();
    experts_down.clear();
    experts_gate_up.resize(g.num_physical_layers);
    experts_down.resize(g.num_physical_layers);
    const uint64_t expert_elements_gu = static_cast<uint64_t>(g.moe_num_experts) *
                                        g.gate_up_cols() * g.hidden_size;
    const uint64_t expert_elements_down = static_cast<uint64_t>(g.moe_num_experts) *
                                          g.hidden_size * g.moe_intermediate_size;
    for (uint32_t ip = 0u; ip < g.num_physical_layers; ++ip)
    {
        experts_gate_up[ip].resize(static_cast<size_t>(expert_elements_gu));
        experts_down[ip].resize(static_cast<size_t>(expert_elements_down));
    }
}

namespace
{

[[nodiscard]] size_t host_weight_slot(size_t role, uint32_t layer, uint32_t num_layers) noexcept
{
    const uint32_t slot = layer == kInkling2GlobalLayer ? num_layers : layer;
    return role * (static_cast<size_t>(num_layers) + 1u) + slot;
}

}// namespace

float *Inkling2HostWeights::tensor(Inkling2TensorRole role, uint32_t layer) noexcept
{
    const auto index = host_weight_slot(static_cast<size_t>(role), layer, geometry.num_physical_layers);
    if (index >= persistent.size() || persistent[index].empty())
    {
        return nullptr;
    }
    return persistent[index].data();
}

const float *Inkling2HostWeights::tensor(Inkling2TensorRole role, uint32_t layer) const noexcept
{
    const auto index = host_weight_slot(static_cast<size_t>(role), layer, geometry.num_physical_layers);
    if (index >= persistent.size() || persistent[index].empty())
    {
        return nullptr;
    }
    return persistent[index].data();
}

float *Inkling2HostWeights::expert_gate_up(uint32_t layer, uint32_t expert) noexcept
{
    if (layer >= experts_gate_up.size())
    {
        return nullptr;
    }
    const uint64_t per_expert = static_cast<uint64_t>(geometry.gate_up_cols()) * geometry.hidden_size;
    if ((static_cast<uint64_t>(expert) + 1u) * per_expert > experts_gate_up[layer].size())
    {
        return nullptr;
    }
    return experts_gate_up[layer].data() + static_cast<uint64_t>(expert) * per_expert;
}

const float *Inkling2HostWeights::expert_gate_up(uint32_t layer, uint32_t expert) const noexcept
{
    return const_cast<Inkling2HostWeights *>(this)->expert_gate_up(layer, expert);
}

float *Inkling2HostWeights::expert_down(uint32_t layer, uint32_t expert) noexcept
{
    if (layer >= experts_down.size())
    {
        return nullptr;
    }
    const uint64_t per_expert = static_cast<uint64_t>(geometry.hidden_size) * geometry.moe_intermediate_size;
    if ((static_cast<uint64_t>(expert) + 1u) * per_expert > experts_down[layer].size())
    {
        return nullptr;
    }
    return experts_down[layer].data() + static_cast<uint64_t>(expert) * per_expert;
}

const float *Inkling2HostWeights::expert_down(uint32_t layer, uint32_t expert) const noexcept
{
    return const_cast<Inkling2HostWeights *>(this)->expert_down(layer, expert);
}

uint64_t Inkling2HostWeights::host_bytes() const noexcept
{
    uint64_t bytes = 0u;
    for (const auto &tensor : persistent)
    {
        bytes += tensor.size() * sizeof(float);
    }
    for (const auto &tensor : experts_gate_up)
    {
        bytes += tensor.size() * sizeof(float);
    }
    for (const auto &tensor : experts_down)
    {
        bytes += tensor.size() * sizeof(float);
    }
    return bytes;
}

// ---------------------------------------------------------------------------
// GGUF checkpoint.
// ---------------------------------------------------------------------------
Inkling2Model::~Inkling2Model() noexcept = default;

const GgufTensorInfo *Inkling2Model::tensor(Inkling2TensorRole role, uint32_t layer) const noexcept
{
    const uint32_t slot = layer == kInkling2GlobalLayer ? _geometry.num_physical_layers : layer;
    if (slot > _geometry.num_physical_layers)
    {
        return nullptr;
    }
    const auto index = static_cast<size_t>(role) * (static_cast<size_t>(_geometry.num_physical_layers) + 1u) + slot;
    return index < _tensors.size() ? _tensors[index] : nullptr;
}

const GgufTensorInfo *Inkling2Model::expert_tensor(uint32_t layer, bool gate_up) const noexcept
{
    if (layer >= _geometry.num_physical_layers)
    {
        return nullptr;
    }
    const auto &table = gate_up ? _expert_gate_up : _expert_down;
    return layer < table.size() ? table[layer] : nullptr;
}

Result<Inkling2Model::Ptr> Inkling2Model::load(const luisa::filesystem::path &path) noexcept
{
    auto reader = GgufReader::open(path);
    if (!reader.ok())
    {
        return Result<Ptr>::failure(reader.status);
    }
    Ptr model{new (luisa::allocate_with_allocator<Inkling2Model>()) Inkling2Model{}};
    model->_gguf = std::move(*reader.value);
    model->_path = luisa::to_string(path);
    if (auto s = model->validate_manifest(); !s.ok())
    {
        return Result<Ptr>::failure(std::move(s));
    }
    return Result<Ptr>::success(std::move(model));
}

Status Inkling2Model::validate_manifest() noexcept
{
    const auto &gguf = *_gguf;
    // ---- architecture ------------------------------------------------------
    auto architecture = gguf.meta_string("general.architecture");
    if (!architecture)
    {
        return err(StatusCode::invalid_argument, "checkpoint has no general.architecture metadata");
    }
    if (*architecture != kInkling2Architecture)
    {
        return err(StatusCode::invalid_argument,
                   "checkpoint architecture is not inkling2_loop",
                   luisa::string{*architecture});
    }
    if (auto split_count = gguf.meta_u64("split.count"); split_count && *split_count > 1u)
    {
        return err(StatusCode::unsupported,
                   "split checkpoints are not supported by this build (pass the first shard of a "
                   "single-file checkpoint instead)",
                   std::to_string(*split_count).c_str());
    }

    // ---- geometry ----------------------------------------------------------
    Inkling2Geometry g;
    const luisa::string prefix{kInkling2Architecture};
    auto key = [&prefix](const char *suffix) { return prefix + "." + suffix; };
    auto require_u64 = [&](const char *suffix, uint32_t &field) -> Status {
        const auto name = key(suffix);
        const auto value = gguf.meta_u64(name);
        if (!value)
        {
            return err(StatusCode::invalid_argument, "missing required metadata key", name);
        }
        if (*value > 0xFFFFFFFFull)
        {
            return err(StatusCode::invalid_argument, "metadata value does not fit uint32", name);
        }
        field = static_cast<uint32_t>(*value);
        return Status::success();
    };
    auto require_f32 = [&](const char *suffix, float &field) -> Status {
        const auto name = key(suffix);
        const auto value = gguf.meta_f64(name);
        if (!value)
        {
            return err(StatusCode::invalid_argument, "missing required metadata key", name);
        }
        field = static_cast<float>(*value);
        return Status::success();
    };
    if (auto s = require_u64("embedding_length", g.hidden_size); !s.ok()) { return s; }
    if (auto s = require_u64("block_count", g.num_physical_layers); !s.ok()) { return s; }
    if (auto s = require_u64("loop.start", g.loop_core_start); !s.ok()) { return s; }
    if (auto s = require_u64("loop.end", g.loop_core_end); !s.ok()) { return s; }
    if (auto s = require_u64("loop.count", g.loop_num_passes); !s.ok()) { return s; }
    if (auto s = require_u64("loop.gate_rank", g.loop_gate_rank); !s.ok()) { return s; }
    if (auto varying = gguf.meta_bool(key("loop.varying")))
    {
        g.loop_varying = *varying;
    }
    if (auto s = require_u64("attn_res.block_size", g.attn_res_block_size); !s.ok()) { return s; }
    if (auto s = require_u64("attention.head_count", g.num_attention_heads); !s.ok()) { return s; }
    if (auto s = require_u64("attention.head_count_kv", g.num_kv_heads); !s.ok()) { return s; }
    if (auto s = require_u64("attention.key_length", g.head_dim); !s.ok()) { return s; }
    if (auto s = require_u64("attention.sliding_window", g.sliding_window_size); !s.ok()) { return s; }
    if (auto s = require_u64("attention.relative_length", g.d_rel); !s.ok()) { return s; }
    if (auto s = require_u64("attention.relative_extent", g.rel_extent); !s.ok()) { return s; }
    if (auto s = require_f32("attention.qk_clip", g.qk_l2_clip); !s.ok()) { return s; }
    if (auto s = require_f32("attention.relative_clip", g.rel_l2_clip); !s.ok()) { return s; }
    if (auto s = require_u64("attention.log_scale_floor", g.log_scale_floor); !s.ok()) { return s; }
    if (auto s = require_f32("attention.log_scale_alpha", g.log_scale_alpha); !s.ok()) { return s; }
    if (auto s = require_u64("shortconv.l_cache", g.sconv_kernel_size); !s.ok()) { return s; }
    if (auto s = require_f32("attention.layer_norm_rms_epsilon", g.rms_norm_eps); !s.ok()) { return s; }
    if (auto s = require_u64("expert_count", g.moe_num_experts); !s.ok()) { return s; }
    if (auto s = require_u64("expert_used_count", g.moe_top_k); !s.ok()) { return s; }
    if (auto s = require_u64("expert_feed_forward_length", g.moe_intermediate_size); !s.ok()) { return s; }
    if (auto s = require_f32("activation.situ_beta", g.situ_beta); !s.ok()) { return s; }
    if (auto s = require_f32("activation.situ_linear_beta", g.situ_linear_beta); !s.ok()) { return s; }
    if (auto s = require_f32("expert_weights_scale", g.route_scale); !s.ok()) { return s; }
    if (auto s = require_u64("vocab_size", g.vocab_size_padded); !s.ok()) { return s; }
    if (auto s = require_u64("vocab_size_unpadded", g.vocab_size_unpadded); !s.ok()) { return s; }
    if (auto s = require_f32("final_logit_softcapping", g.final_logit_softcap); !s.ok()) { return s; }
    if (auto value = gguf.meta_u64(key("context_length")))
    {
        g.max_context_native = static_cast<uint32_t>(*value);
    }
    else
    {
        g.max_context_native = 0u;
    }
    if (auto value = gguf.meta_u64("tokenizer.ggml.eos_token_id"))
    {
        g.eos_token_id = static_cast<uint32_t>(*value);
    }
    if (auto value = gguf.meta_u64("tokenizer.ggml.padding_token_id"))
    {
        g.pad_token_id = static_cast<uint32_t>(*value);
    }
    // Sliding-window pattern: accept the explicit GGUF array when present,
    // otherwise derive it from the AttnRes block size (the canonical rule).
    g.layer_is_swa.clear();
    g.layer_is_swa.resize(g.num_physical_layers);
    bool have_pattern = false;
    if (auto pattern = gguf.meta_array(key("attention.sliding_window_pattern")))
    {
        if (pattern->size() != g.num_physical_layers)
        {
            return err(StatusCode::invalid_argument,
                       "attention.sliding_window_pattern length does not match block_count",
                       key("attention.sliding_window_pattern"));
        }
        for (size_t i = 0u; i < pattern->size(); ++i)
        {
            g.layer_is_swa[i] = (*pattern)[i].u64 != 0u ? 1u : 0u;
        }
        have_pattern = true;
    }
    if (!have_pattern)
    {
        for (uint32_t ip = 0u; ip < g.num_physical_layers; ++ip)
        {
            const bool full = g.attn_res_block_size != 0u &&
                              (ip % g.attn_res_block_size) == (g.attn_res_block_size - 1u);
            g.layer_is_swa[ip] = full ? 0u : 1u;
        }
    }
    if (auto s = g.validate(); !s.ok())
    {
        return s;
    }
    _geometry = g;

    // ---- tensors ------------------------------------------------------------
    const uint32_t num_layers = g.num_physical_layers;
    _tensors.assign(static_cast<size_t>(kInkling2RoleCount) * (num_layers + 1u), nullptr);
    _expert_gate_up.assign(num_layers, nullptr);
    _expert_down.assign(num_layers, nullptr);

    const auto &all = gguf.tensors();
    bool exp_bias_present = false;
    for (const auto &info : all)
    {
        // Route known names to slots.
        bool matched = false;
        if (info.name.size() > 4u && info.name.substr(0u, 4u) == "blk.")
        {
            const auto dot = info.name.find('.', 4u);
            if (dot != luisa::string::npos)
            {
                const luisa::string index_text = info.name.substr(4u, dot - 4u);
                bool numeric = !index_text.empty();
                for (char c : index_text)
                {
                    if (c < '0' || c > '9')
                    {
                        numeric = false;
                        break;
                    }
                }
                if (numeric)
                {
                    const auto layer = static_cast<uint32_t>(std::strtoul(index_text.c_str(), nullptr, 10));
                    if (layer < num_layers)
                    {
                        const luisa::string suffix = info.name.substr(dot + 1u);
                        for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
                        {
                            const auto role = static_cast<Inkling2TensorRole>(r);
                            if (suffix != role_info(role).gguf_suffix)
                            {
                                continue;
                            }
                            matched = true;
                            if (role == Inkling2TensorRole::ffn_gate_up_exps)
                            {
                                if (_expert_gate_up[layer] != nullptr)
                                {
                                    return err(StatusCode::invalid_argument, "duplicate tensor", info.name);
                                }
                                _expert_gate_up[layer] = &info;
                            }
                            else if (role == Inkling2TensorRole::ffn_down_exps)
                            {
                                if (_expert_down[layer] != nullptr)
                                {
                                    return err(StatusCode::invalid_argument, "duplicate tensor", info.name);
                                }
                                _expert_down[layer] = &info;
                            }
                            else
                            {
                                const auto slot = static_cast<size_t>(r) * (num_layers + 1u) + layer;
                                if (_tensors[slot] != nullptr)
                                {
                                    return err(StatusCode::invalid_argument, "duplicate tensor", info.name);
                                }
                                _tensors[slot] = &info;
                                if (role == Inkling2TensorRole::exp_probs_b)
                                {
                                    exp_bias_present = true;
                                }
                            }
                            break;
                        }
                        if (!matched && !is_ignorable_tensor_name(info.name))
                        {
                            return err(StatusCode::unsupported,
                                       "unexpected per-layer tensor name (not part of the inkling2_loop manifest)",
                                       info.name);
                        }
                    }
                    else
                    {
                        return err(StatusCode::invalid_argument, "tensor block index out of range", info.name);
                    }
                }
            }
        }
        else
        {
            for (uint32_t r = 0u; r < 5u; ++r)// the five global roles
            {
                const auto role = static_cast<Inkling2TensorRole>(r);
                if (info.name != role_info(role).gguf_suffix)
                {
                    continue;
                }
                matched = true;
                const auto slot = static_cast<size_t>(r) * (num_layers + 1u) + num_layers;
                if (_tensors[slot] != nullptr)
                {
                    return err(StatusCode::invalid_argument, "duplicate tensor", info.name);
                }
                _tensors[slot] = &info;
                break;
            }
            if (!matched && !is_ignorable_tensor_name(info.name))
            {
                return err(StatusCode::unsupported,
                           "unexpected global tensor name (not part of the inkling2_loop manifest)",
                           info.name);
            }
        }
    }

    // ---- required tensors, shapes and dtypes --------------------------------
    auto check_tensor = [&](const GgufTensorInfo &info, uint32_t rows, uint32_t cols) -> Status {
        if (!dtype_supported(info.type))
        {
            return err(StatusCode::unsupported,
                       "unsupported GGUF tensor type for this checkpoint (K-quants / I-quants / NVFP4 "
                       "need the common/gguf dequantizer extension)",
                       info.name + ": " + luisa::string{luisa::inference::gguf_tensor_type_name(info.type)});
        }
        // GGUF ne order is {K, N} for a 2-D tensor and {K} for a dense vector.
        const bool dense = rows == 1u;
        if (dense)
        {
            if (info.dims.size() != 1u || info.dims[0] != cols)
            {
                return err(StatusCode::invalid_argument, "tensor ne-shape mismatch (dense)", info.name);
            }
        }
        else
        {
            if (info.dims.size() != 2u || info.dims[0] != cols || info.dims[1] != rows)
            {
                return err(StatusCode::invalid_argument, "tensor ne-shape mismatch", info.name);
            }
        }
        if (info.element_count != static_cast<uint64_t>(rows) * cols)
        {
            return err(StatusCode::invalid_argument, "tensor element count mismatch", info.name);
        }
        return Status::success();
    };

    for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
    {
        const auto role = static_cast<Inkling2TensorRole>(r);
        if (role == Inkling2TensorRole::ffn_gate_up_exps || role == Inkling2TensorRole::ffn_down_exps)
        {
            continue;
        }
        const auto &info = role_info(role);
        const uint32_t layer_count = info.per_layer ? num_layers : 1u;
        for (uint32_t layer_index = 0u; layer_index < layer_count; ++layer_index)
        {
            const uint32_t slot_layer = info.per_layer ? layer_index : kInkling2GlobalLayer;
            if (!inkling2_role_exists_for_layer(role, slot_layer, g))
            {
                continue;
            }
            const auto *resolved = tensor(role, slot_layer);
            if (role == Inkling2TensorRole::exp_probs_b)
            {
                if (resolved == nullptr)
                {
                    continue;// optional
                }
            }
            else if (resolved == nullptr)
            {
                return err(StatusCode::not_found, "required tensor is missing",
                           inkling2_tensor_gguf_name(role, slot_layer, g));
            }
            uint32_t rows = 0u;
            uint32_t cols = 0u;
            if (!inkling2_tensor_shape(role, slot_layer, g, rows, cols))
            {
                return err(StatusCode::internal_error, "manifest shape table is incomplete",
                             luisa::string{inkling2_tensor_role_name(role)});
            }
            if (auto s = check_tensor(*resolved, rows, cols); !s.ok())
            {
                return s;
            }
            _persistent_bytes += resolved->data_size;
        }
    }

    const uint64_t gu_rows = static_cast<uint64_t>(g.moe_num_experts) * g.gate_up_cols();
    const uint64_t down_rows = static_cast<uint64_t>(g.moe_num_experts) * g.hidden_size;
    for (uint32_t ip = 0u; ip < num_layers; ++ip)
    {
        if (_expert_gate_up[ip] == nullptr || _expert_down[ip] == nullptr)
        {
            return err(StatusCode::not_found, "required routed-expert tensor is missing",
                         luisa::string{"blk."} + std::to_string(ip).c_str() +
                           ".ffn_{gate_up,down}_exps.weight");
        }
        const auto *gu = _expert_gate_up[ip];
        const auto *down = _expert_down[ip];
        if (!dtype_supported(gu->type))
        {
            return err(StatusCode::unsupported, "unsupported routed-expert tensor type",
                       gu->name + ": " + luisa::string{luisa::inference::gguf_tensor_type_name(gu->type)});
        }
        if (!dtype_supported(down->type))
        {
            return err(StatusCode::unsupported, "unsupported routed-expert tensor type",
                       down->name + ": " + luisa::string{luisa::inference::gguf_tensor_type_name(down->type)});
        }
        if (gu->dims.size() != 3u || gu->dims[0] != g.hidden_size ||
            gu->dims[1] != g.gate_up_cols() || gu->dims[2] != g.moe_num_experts ||
            gu->element_count != gu_rows * g.hidden_size)
        {
            return err(StatusCode::invalid_argument, "routed gate_up tensor ne-shape mismatch", gu->name);
        }
        if (down->dims.size() != 3u || down->dims[0] != g.moe_intermediate_size ||
            down->dims[1] != g.hidden_size || down->dims[2] != g.moe_num_experts ||
            down->element_count != down_rows * g.moe_intermediate_size)
        {
            return err(StatusCode::invalid_argument, "routed down tensor ne-shape mismatch", down->name);
        }
        _offload_bytes += gu->data_size + down->data_size;
    }

    _has_expert_bias = exp_bias_present;
    return Status::success();
}

Status Inkling2Model::read_rows_f32(const GgufTensorInfo &tensor, uint64_t row0,
                                    uint64_t row_count, uint64_t cols,
                                    luisa::span<float> out) noexcept
{
    if (row_count == 0u || cols == 0u)
    {
        return Status::success();
    }
    if (out.size() < row_count * cols)
    {
        return err(StatusCode::invalid_argument, "row-range output span is too small", tensor.name);
    }
    const uint64_t first_element = row0 * cols;
    const uint64_t element_count = row_count * cols;
    if (first_element + element_count > tensor.element_count)
    {
        return err(StatusCode::invalid_argument, "row range leaves the tensor", tensor.name);
    }
    const auto type = static_cast<GgufTensorType>(tensor.type);
    uint64_t byte_offset = 0u;
    uint64_t byte_count = 0u;
    switch (type)
    {
        case GgufTensorType::f32:
            byte_offset = first_element * 4u;
            byte_count = element_count * 4u;
            break;
        case GgufTensorType::f16:
        case GgufTensorType::bf16:
            byte_offset = first_element * 2u;
            byte_count = element_count * 2u;
            break;
        case GgufTensorType::q8_0:
            if (cols % luisa::inference::kQ8_0BlockSize != 0u)
            {
                return err(StatusCode::invalid_argument,
                           "Q8_0 row-range reads require cols % 32 == 0", tensor.name);
            }
            byte_offset = (first_element / luisa::inference::kQ8_0BlockSize) * luisa::inference::kQ8_0BlockBytes;
            byte_count = (element_count / luisa::inference::kQ8_0BlockSize) * luisa::inference::kQ8_0BlockBytes;
            break;
        default:
            return err(StatusCode::unsupported, "row-range read of an unsupported GGUF type",
                       tensor.name + ": " + luisa::string{luisa::inference::gguf_tensor_type_name(tensor.type)});
    }
    luisa::vector<std::byte> raw;
    raw.resize(static_cast<size_t>(byte_count));
    if (auto s = _gguf->read_tensor_bytes_at(tensor, byte_offset,
                                             luisa::span<std::byte>{raw.data(), raw.size()});
        !s.ok())
    {
        return s;
    }
    switch (type)
    {
        case GgufTensorType::f32:
        {
            std::memcpy(out.data(), raw.data(), static_cast<size_t>(byte_count));
            return Status::success();
        }
        case GgufTensorType::f16:
        {
            const auto *source = reinterpret_cast<const uint16_t *>(raw.data());
            for (uint64_t i = 0u; i < element_count; ++i)
            {
                out[i] = luisa::inference::fp16_to_f32(source[i]);
            }
            return Status::success();
        }
        case GgufTensorType::bf16:
        {
            const auto *source = reinterpret_cast<const uint16_t *>(raw.data());
            for (uint64_t i = 0u; i < element_count; ++i)
            {
                out[i] = luisa::inference::bf16_to_f32(source[i]);
            }
            return Status::success();
        }
        case GgufTensorType::q8_0:
        {
            const uint64_t blocks = element_count / luisa::inference::kQ8_0BlockSize;
            const auto *bytes = raw.data();
            for (uint64_t b = 0u; b < blocks; ++b)
            {
                const auto *block = bytes + b * luisa::inference::kQ8_0BlockBytes;
                uint16_t scale_bits = 0u;
                std::memcpy(&scale_bits, block, sizeof(uint16_t));
                const float scale = luisa::inference::fp16_to_f32(scale_bits);
                const auto *codes = reinterpret_cast<const int8_t *>(block + 2u);
                float *dst = out.data() + b * luisa::inference::kQ8_0BlockSize;
                for (uint32_t i = 0u; i < luisa::inference::kQ8_0BlockSize; ++i)
                {
                    dst[i] = scale * static_cast<float>(codes[i]);
                }
            }
            return Status::success();
        }
        default: break;
    }
    return err(StatusCode::internal_error, "unreachable GGUF decode path", tensor.name);
}

luisa::string Inkling2Model::summary() const
{
    const auto &g = _geometry;
    luisa::string text;
    text += "Inkling-2-Mini inkling2_loop: H=";
    text += std::to_string(g.hidden_size).c_str();
    text += " physical_layers=";
    text += std::to_string(g.num_physical_layers).c_str();
    text += " virtual_visits=";
    text += std::to_string(g.num_virtual_layers()).c_str();
    text += " core=[";
    text += std::to_string(g.loop_core_start).c_str();
    text += ",";
    text += std::to_string(g.loop_core_end).c_str();
    text += ")x";
    text += std::to_string(g.loop_num_passes).c_str();
    text += " experts=";
    text += std::to_string(g.moe_num_experts).c_str();
    text += " top_k=";
    text += std::to_string(g.moe_top_k).c_str();
    text += " vocab=";
    text += std::to_string(g.vocab_size_unpadded).c_str();
    text += "/";
    text += std::to_string(g.vocab_size_padded).c_str();
    text += " persistent_bytes=";
    text += std::to_string(_persistent_bytes).c_str();
    text += " expert_bytes=";
    text += std::to_string(_offload_bytes).c_str();
    return text;
}

}// namespace luisa::inkling2
