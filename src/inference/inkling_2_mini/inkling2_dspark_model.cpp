// Inkling-2-Mini DSpark drafter -- GGUF manifest validation and row decoding.
#include "inference/inkling_2_mini/inkling2_dspark_model.h"

#include <cstring>
#include <initializer_list>
#include <utility>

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

[[nodiscard]] luisa::string layer_name(luisa::string_view stem, uint32_t layer)
{
    luisa::string name{"blk."};
    name += std::to_string(layer).c_str();
    name += ".";
    name += stem;
    return name;
}

// Exact GGUF tensor name of (role, layer); empty when the role is not stored
// under a canonical name (variant-specific names are resolved in the loader).
[[nodiscard]] luisa::string role_gguf_name(DsparkRole role, uint32_t layer)
{
    switch (role)
    {
        case DsparkRole::output_norm: return "output_norm.weight";
        case DsparkRole::token_embd_norm: return "token_embd_norm.weight";
        case DsparkRole::mask_embd: return "mask_embd.weight";
        case DsparkRole::markov_w1: return "markov_w1.weight";
        case DsparkRole::markov_w2: return "markov_w2.weight";
        case DsparkRole::markov_w2_bias: return "markov_w2.bias";
        case DsparkRole::markov_ctx_mix: return "markov_ctx_mix.weight";
        case DsparkRole::markov_ctx_norm: return "markov_ctx_norm.weight";
        case DsparkRole::joint_proj: return "joint_proj.weight";
        case DsparkRole::joint_proj_bias: return "joint_proj.bias";
        case DsparkRole::dspark_fuse: return "dspark_fuse.weight";
        case DsparkRole::dspark_norm: return "dspark_norm.weight";
        case DsparkRole::dspark_hidden_out_w: return "dspark_hidden_out.weight";
        case DsparkRole::dspark_hidden_out_b: return "dspark_hidden_out.bias";
        case DsparkRole::attn_norm: return layer_name("attn_norm.weight", layer);
        case DsparkRole::attn_q: return layer_name("attn_q.weight", layer);
        case DsparkRole::attn_k: return layer_name("attn_k.weight", layer);
        case DsparkRole::attn_v: return layer_name("attn_v.weight", layer);
        case DsparkRole::attn_o: return layer_name("attn_output.weight", layer);
        case DsparkRole::attn_q_norm: return layer_name("attn_q_norm.weight", layer);
        case DsparkRole::attn_k_norm: return layer_name("attn_k_norm.weight", layer);
        case DsparkRole::ffn_norm: return layer_name("ffn_norm.weight", layer);
        case DsparkRole::ffn_gate: return layer_name("ffn_gate.weight", layer);
        case DsparkRole::ffn_up: return layer_name("ffn_up.weight", layer);
        case DsparkRole::ffn_down: return layer_name("ffn_down.weight", layer);
        case DsparkRole::ctx_mix: return layer_name("ctx_mix.weight", layer);
        case DsparkRole::ctx_norm: return layer_name("ctx_norm.weight", layer);
        case DsparkRole::attn_k_ctx: return layer_name("attn_k_ctx.weight", layer);
        case DsparkRole::attn_v_ctx: return layer_name("attn_v_ctx.weight", layer);
        case DsparkRole::attn_k_ctx_norm: return layer_name("attn_k_ctx_norm.weight", layer);
        case DsparkRole::dflare_norm: return layer_name("dflare_norm.weight", layer);
        case DsparkRole::count: break;
    }
    return {};
}

}// namespace

luisa::string_view dspark_role_name(DsparkRole role) noexcept
{
    switch (role)
    {
        case DsparkRole::output_norm: return "output_norm";
        case DsparkRole::token_embd_norm: return "token_embd_norm";
        case DsparkRole::mask_embd: return "mask_embd";
        case DsparkRole::markov_w1: return "markov_w1";
        case DsparkRole::markov_w2: return "markov_w2";
        case DsparkRole::markov_w2_bias: return "markov_w2_bias";
        case DsparkRole::markov_ctx_mix: return "markov_ctx_mix";
        case DsparkRole::markov_ctx_norm: return "markov_ctx_norm";
        case DsparkRole::joint_proj: return "joint_proj";
        case DsparkRole::joint_proj_bias: return "joint_proj_bias";
        case DsparkRole::dspark_fuse: return "dspark_fuse";
        case DsparkRole::dspark_norm: return "dspark_norm";
        case DsparkRole::dspark_hidden_out_w: return "dspark_hidden_out_w";
        case DsparkRole::dspark_hidden_out_b: return "dspark_hidden_out_b";
        case DsparkRole::attn_norm: return "attn_norm";
        case DsparkRole::attn_q: return "attn_q";
        case DsparkRole::attn_k: return "attn_k";
        case DsparkRole::attn_v: return "attn_v";
        case DsparkRole::attn_o: return "attn_o";
        case DsparkRole::attn_q_norm: return "attn_q_norm";
        case DsparkRole::attn_k_norm: return "attn_k_norm";
        case DsparkRole::ffn_norm: return "ffn_norm";
        case DsparkRole::ffn_gate: return "ffn_gate";
        case DsparkRole::ffn_up: return "ffn_up";
        case DsparkRole::ffn_down: return "ffn_down";
        case DsparkRole::ctx_mix: return "ctx_mix";
        case DsparkRole::ctx_norm: return "ctx_norm";
        case DsparkRole::attn_k_ctx: return "attn_k_ctx";
        case DsparkRole::attn_v_ctx: return "attn_v_ctx";
        case DsparkRole::attn_k_ctx_norm: return "attn_k_ctx_norm";
        case DsparkRole::dflare_norm: return "dflare_norm";
        case DsparkRole::count: break;
    }
    return "unknown";
}

bool dspark_role_is_per_layer(DsparkRole role) noexcept
{
    return static_cast<uint32_t>(role) >= static_cast<uint32_t>(DsparkRole::attn_norm);
}

bool dspark_role_is_dense_f32(DsparkRole role) noexcept
{
    switch (role)
    {
        case DsparkRole::output_norm:
        case DsparkRole::token_embd_norm:
        case DsparkRole::markov_w2_bias:
        case DsparkRole::markov_ctx_mix:
        case DsparkRole::markov_ctx_norm:
        case DsparkRole::joint_proj_bias:
        case DsparkRole::dspark_fuse:
        case DsparkRole::dspark_norm:
        case DsparkRole::dspark_hidden_out_b:
        case DsparkRole::attn_norm:
        case DsparkRole::attn_q_norm:
        case DsparkRole::attn_k_norm:
        case DsparkRole::ffn_norm:
        case DsparkRole::ctx_mix:
        case DsparkRole::ctx_norm:
        case DsparkRole::attn_k_ctx_norm:
        case DsparkRole::dflare_norm:
            return true;
        default:
            return false;
    }
}

bool dspark_tensor_shape(DsparkRole role, uint32_t layer, const DsparkGeometry &g,
                         uint32_t &rows_out, uint32_t &cols_out) noexcept
{
    const bool per_layer = dspark_role_is_per_layer(role);
    if (per_layer && layer >= g.num_layers) { return false; }
    const bool mainline = g.has_markov_context;
    // Variant gating.
    switch (role)
    {
        case DsparkRole::token_embd_norm:
        case DsparkRole::markov_w2:
        case DsparkRole::markov_w2_bias:
        case DsparkRole::markov_ctx_mix:
        case DsparkRole::markov_ctx_norm:
        case DsparkRole::ctx_mix:
        case DsparkRole::ctx_norm:
            if (!mainline) { return false; }
            break;
        case DsparkRole::attn_k_ctx:
        case DsparkRole::attn_v_ctx:
        case DsparkRole::attn_k_ctx_norm:
            // Present in BOTH shipped variants (mainline AND Unsloth); optional
            // only for synthetic/legacy fixtures that omit them.
            if (!g.has_ctx_projections) { return false; }
            break;
        case DsparkRole::dspark_fuse:
        case DsparkRole::dspark_norm:
        case DsparkRole::dspark_hidden_out_w:
        case DsparkRole::dspark_hidden_out_b:
        case DsparkRole::dflare_norm:
            if (mainline) { return false; }
            break;
        default: break;
    }
    const uint32_t H = g.hidden, F = g.ffn_hidden, R = g.markov_rank, T = g.num_taps();
    // The unsloth export stores a single shared mask vector [H]; the mainline
    // export stores one row per draft slot [H, block_size-1].
    switch (role)
    {
        case DsparkRole::output_norm:
        case DsparkRole::token_embd_norm:
        case DsparkRole::markov_ctx_norm:
        case DsparkRole::dspark_norm:
        case DsparkRole::attn_norm:
        case DsparkRole::ffn_norm:
        case DsparkRole::ctx_norm:
        case DsparkRole::dflare_norm:
            rows_out = 1u; cols_out = H; return true;
        case DsparkRole::mask_embd:
            rows_out = mainline ? g.mask_rows() : 1u; cols_out = H; return true;
        case DsparkRole::markov_w1:
            rows_out = mainline ? g.vocab : g.vocab_padded; cols_out = R; return true;
        case DsparkRole::markov_w2:
            rows_out = g.vocab; cols_out = R; return true;
        case DsparkRole::markov_w2_bias:
            rows_out = 1u; cols_out = g.vocab; return true;
        case DsparkRole::markov_ctx_mix:
        case DsparkRole::ctx_mix:
            rows_out = 1u; cols_out = T; return true;
        case DsparkRole::joint_proj:
            rows_out = 3u * R; cols_out = g.joint_cols(); return true;
        case DsparkRole::joint_proj_bias:
            rows_out = 1u; cols_out = 3u * R; return true;
        case DsparkRole::dspark_fuse:
            // One softmax mix row per decoder layer plus the context row.
            rows_out = g.num_layers + 1u; cols_out = T; return true;
        case DsparkRole::dspark_hidden_out_w:
            // latent [R] -> hidden correction [H]
            rows_out = H; cols_out = R; return true;
        case DsparkRole::dspark_hidden_out_b:
            rows_out = 1u; cols_out = H; return true;
        case DsparkRole::attn_q:
            rows_out = g.q_dim(); cols_out = H; return true;
        case DsparkRole::attn_k:
        case DsparkRole::attn_v:
        case DsparkRole::attn_k_ctx:
        case DsparkRole::attn_v_ctx:
            rows_out = g.kv_dim(); cols_out = H; return true;
        case DsparkRole::attn_o:
            rows_out = H; cols_out = g.q_dim(); return true;
        case DsparkRole::attn_q_norm:
        case DsparkRole::attn_k_norm:
        case DsparkRole::attn_k_ctx_norm:
            rows_out = 1u; cols_out = g.head_dim; return true;
        case DsparkRole::ffn_gate:
        case DsparkRole::ffn_up:
            rows_out = F; cols_out = H; return true;
        case DsparkRole::ffn_down:
            rows_out = H; cols_out = F; return true;
        case DsparkRole::count: break;
    }
    return false;
}

Status DsparkGeometry::validate() const noexcept
{
    if (hidden == 0u || num_layers == 0u || ffn_hidden == 0u)
    {
        return err(StatusCode::invalid_argument, "dflash geometry has a zero dimension");
    }
    if (num_heads == 0u || num_kv_heads == 0u || num_heads % num_kv_heads != 0u)
    {
        return err(StatusCode::invalid_argument, "dflash head counts must divide (GQA)");
    }
    if (head_dim == 0u || head_dim % 32u != 0u || head_dim > 256u)
    {
        return err(StatusCode::unsupported,
                   "the DSpark head kernels need head_dim % 32 == 0 and <= 256",
                   std::to_string(head_dim).c_str());
    }
    if (rope_dim == 0u || rope_dim > head_dim || rope_dim % 2u != 0u)
    {
        return err(StatusCode::invalid_argument, "rope.dimension_count must be even and <= head_dim");
    }
    if (block_size < 2u || block_size > 64u)
    {
        return err(StatusCode::unsupported, "dflash.block_size outside [2, 64]",
                   std::to_string(block_size).c_str());
    }
    if (markov_rank == 0u || markov_rank % 32u != 0u)
    {
        return err(StatusCode::unsupported, "markov_rank must be a nonzero multiple of 32");
    }
    if (target_layers.empty() || target_layers.size() > 8u)
    {
        return err(StatusCode::unsupported, "target_layers must hold 1..8 taps");
    }
    if (layer_is_swa.size() != num_layers)
    {
        return err(StatusCode::invalid_argument, "sliding_window_pattern length != block_count");
    }
    if (vocab == 0u || vocab > vocab_padded)
    {
        return err(StatusCode::invalid_argument, "vocab sizes are inconsistent");
    }
    if (sample_from_anchor)
    {
        return err(StatusCode::unsupported,
                   "this build implements the Inkling-2 block layout (anchor slot 0 is not sampled)");
    }
    if (!(rms_eps > 0.0f) || !(rope_theta > 0.0f))
    {
        return err(StatusCode::invalid_argument, "rms epsilon / rope theta must be positive");
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Host weights container.
// ---------------------------------------------------------------------------
void DsparkHostWeights::allocate(const DsparkGeometry &g, uint32_t w1_cols) noexcept
{
    geometry = g;
    markov_w1_rows = w1_cols;
    persistent.assign(static_cast<size_t>(kDsparkRoleCount) * (g.num_layers + 1u), {});
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? g.num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            uint32_t rows = 0u, cols = 0u;
            if (!dspark_tensor_shape(role, s, g, rows, cols)) { continue; }
            if (role == DsparkRole::markov_w1) { rows = w1_cols; }
            persistent[static_cast<size_t>(r) * (g.num_layers + 1u) +
                       (per_layer ? s : g.num_layers)]
                .assign(static_cast<size_t>(rows) * cols, 0.0f);
        }
    }
}

float *DsparkHostWeights::tensor(DsparkRole role, uint32_t layer) noexcept
{
    const auto slot = dspark_role_is_per_layer(role) ? layer : geometry.num_layers;
    auto &v = persistent[static_cast<size_t>(role) * (geometry.num_layers + 1u) + slot];
    return v.empty() ? nullptr : v.data();
}

const float *DsparkHostWeights::tensor(DsparkRole role, uint32_t layer) const noexcept
{
    const auto slot = dspark_role_is_per_layer(role) ? layer : geometry.num_layers;
    const auto &v = persistent[static_cast<size_t>(role) * (geometry.num_layers + 1u) + slot];
    return v.empty() ? nullptr : v.data();
}

uint64_t DsparkHostWeights::host_bytes() const noexcept
{
    uint64_t total = 0u;
    for (const auto &v : persistent) { total += v.size() * sizeof(float); }
    return total;
}

// ---------------------------------------------------------------------------
// Loader.
// ---------------------------------------------------------------------------
DsparkModel::~DsparkModel() noexcept = default;

Result<DsparkModel::Ptr> DsparkModel::load(const luisa::filesystem::path &path) noexcept
{
    using R = Result<Ptr>;
    auto opened = GgufReader::open(path);
    if (!opened.ok()) { return R::failure(opened.status); }
    Ptr model{new (luisa::allocate_with_allocator<DsparkModel>()) DsparkModel{}};
    model->_gguf = std::move(*opened.value);
    model->_path = luisa::to_string(path);
    const auto &gguf = *model->_gguf;
    const auto arch = gguf.meta_string("general.architecture");
    if (!arch.has_value() || *arch != kDsparkArchitecture)
    {
        return R::failure(err(StatusCode::unsupported,
                              "not a dflash/DSpark drafter checkpoint (general.architecture)",
                              luisa::string{arch.value_or("<missing>")}));
    }
    if (auto split = gguf.meta_u64("general.split.count"); split.value_or(1u) > 1u)
    {
        return R::failure(err(StatusCode::unsupported, "split drafter checkpoints are not supported"));
    }
    auto &g = model->_geometry;
    const auto require_u64 = [&](const char *key, uint32_t &dst) -> Status {
        const auto v = gguf.meta_u64(key);
        if (!v.has_value() || *v > 0xFFFFFFFFull)
        {
            return err(StatusCode::invalid_argument, "missing/invalid dflash metadata key", key);
        }
        dst = static_cast<uint32_t>(*v);
        return Status::success();
    };
    for (const auto &[key, dst] : std::initializer_list<std::pair<const char *, uint32_t *>>{
             {"dflash.embedding_length", &g.hidden},
             {"dflash.block_count", &g.num_layers},
             {"dflash.feed_forward_length", &g.ffn_hidden},
             {"dflash.attention.head_count", &g.num_heads},
             {"dflash.attention.head_count_kv", &g.num_kv_heads},
             {"dflash.attention.key_length", &g.head_dim},
             {"dflash.rope.dimension_count", &g.rope_dim},
             {"dflash.block_size", &g.block_size}})
    {
        if (auto s = require_u64(key, *dst); !s.ok()) { return R::failure(s); }
    }
    // Vocabulary: the unsloth export carries both keys; the mainline export
    // only has the tokenizer tables, so the padded size falls back to the
    // markov_w1 row count and the unpadded size to the token array length.
    if (auto v = gguf.meta_u64("dflash.vocab_size_unpadded"); v.has_value())
    {
        g.vocab = static_cast<uint32_t>(*v);
    }
    else if (const auto tokens = gguf.meta_array("tokenizer.ggml.tokens"); tokens.has_value())
    {
        g.vocab = static_cast<uint32_t>(tokens->size());
    }
    else
    {
        return R::failure(err(StatusCode::invalid_argument,
                              "neither dflash.vocab_size_unpadded nor tokenizer.ggml.tokens present"));
    }
    if (auto v = gguf.meta_u64("dflash.vocab_size"); v.has_value())
    {
        g.vocab_padded = static_cast<uint32_t>(*v);
    }
    else if (const auto *w1 = gguf.find("markov_w1.weight");
             w1 != nullptr && w1->dims.size() == 2u)
    {
        g.vocab_padded = static_cast<uint32_t>(w1->dims[1]);
    }
    else
    {
        g.vocab_padded = g.vocab;
    }
    if (auto v = gguf.meta_u64("dflash.dspark.markov_rank"); v.has_value())
    {
        g.markov_rank = static_cast<uint32_t>(*v);
    }
    else if (const auto *w1 = gguf.find("markov_w1.weight"); w1 != nullptr && !w1->dims.empty())
    {
        g.markov_rank = static_cast<uint32_t>(w1->dims[0]);
    }
    else
    {
        return R::failure(err(StatusCode::invalid_argument,
                              "checkpoint has no DSpark Markov head (markov_w1.weight)"));
    }
    g.rope_theta = static_cast<float>(gguf.meta_f64("dflash.rope.freq_base").value_or(1.0e6));
    g.rms_eps = static_cast<float>(
        gguf.meta_f64("dflash.attention.layer_norm_rms_epsilon").value_or(1.0e-6));
    g.softcap = static_cast<float>(gguf.meta_f64("dflash.final_logit_softcapping").value_or(0.0));
    g.has_markov_context = gguf.meta_bool("dflash.has_markov_context").value_or(false);
    g.sample_from_anchor = gguf.meta_bool("dflash.sample_from_anchor").value_or(true);
    g.eos_id = static_cast<uint32_t>(gguf.meta_u64("tokenizer.ggml.eos_token_id").value_or(0xFFFFFFFFull));
    g.pad_id = static_cast<uint32_t>(gguf.meta_u64("tokenizer.ggml.padding_token_id").value_or(g.eos_id));
    if (auto causal = gguf.meta_bool("dflash.attention.causal"); causal.value_or(false))
    {
        return R::failure(err(StatusCode::unsupported,
                              "this build implements the non-causal DSpark block attention only"));
    }
    // Sliding window + per-layer pattern.
    g.sliding_window = static_cast<uint32_t>(gguf.meta_u64("dflash.attention.sliding_window").value_or(0u));
    if (g.sliding_window > 0u)
    {
        const auto pattern = gguf.meta_array("dflash.attention.sliding_window_pattern");
        if (!pattern.has_value() || pattern->size() != g.num_layers)
        {
            return R::failure(err(StatusCode::invalid_argument,
                                  "sliding_window_pattern missing or wrong length"));
        }
        g.layer_is_swa.resize(g.num_layers);
        for (uint32_t i = 0u; i < g.num_layers; ++i)
        {
            g.layer_is_swa[i] = (*pattern)[i].u64 != 0u ? 1u : 0u;
        }
        // Block-uniform window: every query of the block uses the anchor's
        // window. Mainline exports already carry the +1 (1025); the older
        // unsloth export stores the plain window (1024).
        g.swa_window_effective = g.sliding_window + (g.sliding_window % 2u == 0u ? 1u : 0u);
    }
    else
    {
        g.layer_is_swa.assign(g.num_layers, 0u);
    }
    // Target taps.
    const auto taps = gguf.meta_array("dflash.target_layers");
    if (!taps.has_value() || taps->empty())
    {
        return R::failure(err(StatusCode::invalid_argument, "dflash.target_layers missing/empty"));
    }
    for (const auto &v : *taps)
    {
        if (v.i64 < 0 || v.i64 > 0xFFFFFFFFll)
        {
            return R::failure(err(StatusCode::invalid_argument, "target_layers entry out of range"));
        }
        g.target_layers.push_back(static_cast<uint32_t>(v.i64));
    }
    if (auto s = g.validate(); !s.ok()) { return R::failure(s); }
    if (auto s = model->validate_manifest(); !s.ok()) { return R::failure(s); }
    return R::success(std::move(model));
}

Status DsparkModel::validate_manifest() noexcept
{
    auto &g = _geometry;
    const auto &gguf = *_gguf;
    _tensors.assign(static_cast<size_t>(kDsparkRoleCount) * (g.num_layers + 1u), nullptr);
    const bool mainline = g.has_markov_context;
    // Detect the context K/V projection triple (attn_k_ctx, attn_v_ctx,
    // attn_k_ctx_norm). Both real variants carry all 9 tensors; a partial set
    // fails closed, an absent set keeps the legacy attn_k/attn_v fallback.
    {
        bool any = false;
        bool all = true;
        for (uint32_t il = 0u; il < g.num_layers; ++il)
        {
            for (const auto role : {DsparkRole::attn_k_ctx, DsparkRole::attn_v_ctx,
                                    DsparkRole::attn_k_ctx_norm})
            {
                const auto name = role_gguf_name(role, il);
                if (gguf.find(name) != nullptr)
                {
                    any = true;
                }
                else
                {
                    all = false;
                }
            }
        }
        if (any && !all)
        {
            return err(StatusCode::invalid_argument,
                       "partial context-projection set (attn_k_ctx/attn_v_ctx/attn_k_ctx_norm)");
        }
        g.has_ctx_projections = any && all;
    }
    // Variant cross-checks (fail closed on a mixture of both formats).
    if (!mainline && gguf.find("markov_ctx_norm.weight") != nullptr)
    {
        return err(StatusCode::invalid_argument,
                   "markov_ctx_norm.weight present but has_markov_context is not true");
    }
    if (mainline && gguf.find("dspark_fuse.weight") != nullptr)
    {
        return err(StatusCode::invalid_argument,
                   "mainline drafter must not carry the unsloth dspark_fuse encoder");
    }
    // The fused (unsloth) layout requires the softmax fuse table, the shared
    // mask vector and the latent->hidden correction head.
    if (!mainline)
    {
        for (const char *name : {"dspark_fuse.weight", "dspark_norm.weight",
                                 "dspark_hidden_out.weight", "dspark_hidden_out.bias",
                                 "mask_embd.weight"})
        {
            if (gguf.find(name) == nullptr)
            {
                return err(StatusCode::invalid_argument,
                           "fused (unsloth) drafter tensor missing", name);
            }
        }
        const auto *fuse = gguf.find("dspark_fuse.weight");
        if (fuse->dims.size() != 2u || fuse->dims[0] != g.num_taps() ||
            fuse->dims[1] != g.num_layers + 1u)
        {
            return err(StatusCode::invalid_argument,
                       "dspark_fuse must be [taps, layers+1]", "dspark_fuse.weight");
        }
    }
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? g.num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            uint32_t rows = 0u, cols = 0u;
            if (!dspark_tensor_shape(role, s, g, rows, cols)) { continue; }
            const auto name = role_gguf_name(role, s);
            const auto *info = gguf.find(name);
            if (info == nullptr)
            {
                // markov_w2.bias is optional even on mainline (llama.cpp marks
                // it TENSOR_NOT_REQUIRED); every other shaped role is required.
                if (role == DsparkRole::markov_w2_bias) { continue; }
                return err(StatusCode::invalid_argument, "required drafter tensor missing", name);
            }
            // ne order is [K, N]; compare against the math shape [rows, cols].
            // 1-D vectors are stored [cols]; matrices [K, N] (markov_w2.bias
            // is a [vocab] vector even though its math shape is [1, vocab]).
            const bool is_vector = rows == 1u || role == DsparkRole::markov_w2_bias;
            const bool ok_shape =
                (is_vector && info->dims.size() == 1u && info->dims[0] == cols) ||
                (!is_vector && info->dims.size() == 2u && info->dims[0] == cols &&
                 info->dims[1] == rows);
            if (!ok_shape)
            {
                return err(StatusCode::invalid_argument, "drafter tensor ne-shape mismatch", name);
            }
            if (info->element_count != static_cast<uint64_t>(rows) * cols)
            {
                return err(StatusCode::invalid_argument, "drafter tensor element count mismatch", name);
            }
            const auto type = static_cast<GgufTensorType>(info->type);
            if (dspark_role_is_dense_f32(role))
            {
                if (type != GgufTensorType::f32)
                {
                    return err(StatusCode::unsupported,
                               "norms/mixes/biases must be stored F32",
                               name + ": " + luisa::string{luisa::inference::gguf_tensor_type_name(info->type)});
                }
            }
            else
            {
                if (type != GgufTensorType::bf16 && type != GgufTensorType::q8_0 &&
                    type != GgufTensorType::f32 && type != GgufTensorType::f16)
                {
                    return err(StatusCode::unsupported,
                               "unsupported drafter projection quantization (only BF16/Q8_0/F16/F32)",
                               name + ": " + luisa::string{luisa::inference::gguf_tensor_type_name(info->type)});
                }
                if (type == GgufTensorType::q8_0 && cols % luisa::inference::kQ8_0BlockSize != 0u)
                {
                    return err(StatusCode::invalid_argument,
                               "Q8_0 projection needs K % 32 == 0", name);
                }
            }
            _tensors[static_cast<size_t>(r) * (g.num_layers + 1u) + (per_layer ? s : g.num_layers)] = info;
            _weight_bytes += info->data_size;
        }
    }
    return Status::success();
}

const GgufTensorInfo *DsparkModel::tensor(DsparkRole role, uint32_t layer) const noexcept
{
    const auto slot = dspark_role_is_per_layer(role) ? layer : _geometry.num_layers;
    if (slot > _geometry.num_layers) { return nullptr; }
    return _tensors[static_cast<size_t>(role) * (_geometry.num_layers + 1u) + slot];
}

Status DsparkModel::read_rows_f32(const GgufTensorInfo &info, uint64_t row0,
                                  uint64_t row_count, uint64_t cols,
                                  luisa::span<float> out) noexcept
{
    if (row_count == 0u || cols == 0u) { return Status::success(); }
    if (out.size() < row_count * cols)
    {
        return err(StatusCode::invalid_argument, "row-range output span is too small", info.name);
    }
    const uint64_t first = row0 * cols;
    const uint64_t count = row_count * cols;
    if (first + count > info.element_count)
    {
        return err(StatusCode::invalid_argument, "row range leaves the tensor", info.name);
    }
    const auto type = static_cast<GgufTensorType>(info.type);
    uint64_t byte_offset = 0u, byte_count = 0u;
    switch (type)
    {
        case GgufTensorType::f32:
            byte_offset = first * 4u; byte_count = count * 4u; break;
        case GgufTensorType::f16:
        case GgufTensorType::bf16:
            byte_offset = first * 2u; byte_count = count * 2u; break;
        case GgufTensorType::q8_0:
            if (cols % luisa::inference::kQ8_0BlockSize != 0u)
            {
                return err(StatusCode::invalid_argument,
                           "Q8_0 row-range reads require cols % 32 == 0", info.name);
            }
            byte_offset = (first / luisa::inference::kQ8_0BlockSize) * luisa::inference::kQ8_0BlockBytes;
            byte_count = (count / luisa::inference::kQ8_0BlockSize) * luisa::inference::kQ8_0BlockBytes;
            break;
        default:
            return err(StatusCode::unsupported, "row-range read of an unsupported GGUF type", info.name);
    }
    luisa::vector<std::byte> raw(static_cast<size_t>(byte_count));
    if (auto s = _gguf->read_tensor_bytes_at(info, byte_offset,
                                             luisa::span<std::byte>{raw.data(), raw.size()});
        !s.ok())
    {
        return s;
    }
    switch (type)
    {
        case GgufTensorType::f32:
            std::memcpy(out.data(), raw.data(), static_cast<size_t>(byte_count));
            return Status::success();
        case GgufTensorType::f16:
        {
            const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
            for (uint64_t i = 0u; i < count; ++i) { out[i] = luisa::inference::fp16_to_f32(src[i]); }
            return Status::success();
        }
        case GgufTensorType::bf16:
        {
            const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
            for (uint64_t i = 0u; i < count; ++i) { out[i] = luisa::inference::bf16_to_f32(src[i]); }
            return Status::success();
        }
        case GgufTensorType::q8_0:
        {
            const uint64_t blocks = count / luisa::inference::kQ8_0BlockSize;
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
    return err(StatusCode::internal_error, "unreachable GGUF decode path", info.name);
}

Result<DsparkHostWeights> DsparkModel::read_host_weights() noexcept
{
    using R = Result<DsparkHostWeights>;
    const auto *w1 = tensor(DsparkRole::markov_w1, 0u);
    if (w1 == nullptr)
    {
        return R::failure(err(StatusCode::internal_error, "markov_w1 missing after validation"));
    }
    const uint32_t w1_rows = static_cast<uint32_t>(w1->dims[1]);
    DsparkHostWeights weights;
    weights.allocate(_geometry, w1_rows);
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? _geometry.num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            const auto *info = tensor(role, s);
            if (info == nullptr) { continue; }
            float *dst = weights.tensor(role, s);
            uint32_t rows = 0u, cols = 0u;
            if (!dspark_tensor_shape(role, s, _geometry, rows, cols) || dst == nullptr)
            {
                return R::failure(err(StatusCode::internal_error, "host tensor slot missing",
                                      luisa::string{dspark_role_name(role)}));
            }
            if (role == DsparkRole::markov_w1) { rows = w1_rows; }
            if (auto st = read_rows_f32(*info, 0u, rows, cols,
                                        luisa::span<float>{dst, static_cast<size_t>(rows) * cols});
                !st.ok())
            {
                return R::failure(st);
            }
        }
    }
    return R::success(std::move(weights));
}

luisa::string DsparkModel::summary() const
{
    const auto &g = _geometry;
    luisa::string text;
    text += "Inkling-2-Mini DSpark drafter (";
    text += g.has_markov_context ? "mainline" : "unsloth";
    text += "): H=";
    text += std::to_string(g.hidden).c_str();
    text += " layers=";
    text += std::to_string(g.num_layers).c_str();
    text += " heads=";
    text += std::to_string(g.num_heads).c_str();
    text += "/";
    text += std::to_string(g.num_kv_heads).c_str();
    text += " head_dim=";
    text += std::to_string(g.head_dim).c_str();
    text += " ffn=";
    text += std::to_string(g.ffn_hidden).c_str();
    text += " block=";
    text += std::to_string(g.block_size).c_str();
    text += " rank=";
    text += std::to_string(g.markov_rank).c_str();
    text += " taps=";
    text += std::to_string(g.num_taps()).c_str();
    text += " swa_window=";
    text += std::to_string(g.swa_window_effective).c_str();
    text += " vocab=";
    text += std::to_string(g.vocab).c_str();
    text += "/";
    text += std::to_string(g.vocab_padded).c_str();
    text += " weight_bytes=";
    text += std::to_string(_weight_bytes).c_str();
    return text;
}

}// namespace luisa::inkling2
