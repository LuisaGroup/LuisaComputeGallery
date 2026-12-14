#pragma once
// Inkling-2-Mini -- checkpoint manifest, host weight container and GGUF loader.
//
// Host-only module: it never includes a device header, so the manifest/geometry
// tests run without a GPU.
//
// Two representations live here:
//  1. Inkling2HostWeights -- dense F32 master weights of ONE checkpoint, keyed
//     by (role, physical layer) with the expert tensors stacked per layer. It is
//     what the deterministic mock checkpoints generate, what the FP64 reference
//     session consumes and what the weight store packs into the device ABI.
//  2. Inkling2Model -- a validated open GGUF checkpoint of architecture
//     "inkling2_loop". It validates EVERY required tensor name, ne-shape and
//     dtype against the mainline manifest and fails closed on anything it cannot
//     represent (K-quants / I-quants / NVFP4 are reported by name, never
//     silently reinterpreted). Row-range reads let the expert pager fetch one
//     expert of one layer without decoding the whole stacked tensor.
//
// The manifest is the one documented in 01_architecture_and_math.md section 4.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/gguf.h"
#include "inference/inkling_2_mini/inkling2_common.h"

namespace luisa::inkling2
{

// ---------------------------------------------------------------------------
// Tensor roles. `layer` is the PHYSICAL layer index (0..L_phys-1); the global
// roles use kInkling2GlobalLayer.
// ---------------------------------------------------------------------------
enum class Inkling2TensorRole : uint32_t
{
    // global
    token_embd = 0,
    token_embd_norm,
    output,
    output_norm,
    output_res_query,
    // per physical layer
    attn_norm,        // SWA layers only
    attn_q_inp_norm,  // full-attention layers only
    attn_k_inp_norm,  // full-attention layers only
    attn_v_inp_norm,  // full-attention layers only
    attn_k_conv_proj, // full-attention layers only ([K_conv*n_kv, H])
    attn_v_conv_proj, // full-attention layers only
    attn_res_query,   // every layer except ip == 0
    attn_q,
    attn_k,
    attn_v,
    attn_o,
    attn_gate,
    attn_q_clip,   // [n_head, head_dim] dense F32
    attn_sink_proj,// [n_head, H]
    attn_rel,      // [n_head*d_rel, H]
    attn_rel_bias, // [rel_extent, d_rel] dense F32
    attn_rel_clip, // [n_head, d_rel] dense F32
    attn_k_conv,   // [kv_dim, K_conv] dense F32
    attn_v_conv,   // [kv_dim, K_conv] dense F32
    attn_post_conv,// [H, K_conv] dense F32
    ffn_res_query,
    ffn_norm,
    ffn_gate_inp,// [E, H]
    exp_probs_b, // [1, E] dense F32 (optional: use_gate_bias)
    ffn_post_conv,
    // loop core only (ip in [loop_core_start, loop_core_end))
    loop_msg_query,// [4, H]
    loop_q_ctrl_down,
    loop_q_ctrl_gain,
    loop_q_ctrl_forget,
    loop_k_ctrl_down,
    loop_k_ctrl_gain,
    loop_k_ctrl_forget,
    loop_v_ctrl_down,
    loop_v_ctrl_gain,
    loop_v_ctrl_forget,
    loop_ffn_ctrl_down,
    loop_ffn_ctrl_gain,
    loop_ffn_ctrl_forget,
    // stacked routed experts (offloaded; never a persistent tensor)
    ffn_gate_up_exps,// [E, 2*I, H]
    ffn_down_exps,   // [E, H, I]
    count,
};

inline constexpr uint32_t kInkling2RoleCount = static_cast<uint32_t>(Inkling2TensorRole::count);
inline constexpr uint32_t kInkling2GlobalLayer = 0xFFFFFFFFu;

[[nodiscard]] luisa::string_view inkling2_tensor_role_name(Inkling2TensorRole role) noexcept;
// Exact GGUF tensor name of (role, layer) for this geometry ("" when the role
// does not exist for that layer, e.g. attn_norm on a full-attention layer).
[[nodiscard]] luisa::string inkling2_tensor_gguf_name(Inkling2TensorRole role, uint32_t layer,
                                                      const Inkling2Geometry &geometry) noexcept;
// True when the role exists for this layer in this geometry.
[[nodiscard]] bool inkling2_role_exists_for_layer(Inkling2TensorRole role, uint32_t layer,
                                                  const Inkling2Geometry &geometry) noexcept;
// True when the role exists once per PHYSICAL layer (false for the five global
// roles: token_embd, token_embd_norm, output, output_norm, output_res_query).
[[nodiscard]] bool inkling2_role_is_per_layer(Inkling2TensorRole role) noexcept;
// True for the loop-core-only roles (13 per core physical layer).
[[nodiscard]] bool inkling2_role_is_loop_core(Inkling2TensorRole role) noexcept;
// True when the role is stored as dense FP32 (norms, clips, depthwise
// convolutions, residual/loop queries, the rel-bias table, the router bias)
// rather than in the packed weight ABI.
[[nodiscard]] bool inkling2_role_is_dense_f32(Inkling2TensorRole role) noexcept;

// Math shape [rows, cols] of one persistent tensor (rows == output rows, cols ==
// contracted K). Dense 1-D vectors use rows == 1. Returns false when the role
// does not exist for the layer.
[[nodiscard]] bool inkling2_tensor_shape(Inkling2TensorRole role, uint32_t layer,
                                         const Inkling2Geometry &geometry,
                                         uint32_t &rows_out, uint32_t &cols_out) noexcept;

// ---------------------------------------------------------------------------
// Dense F32 master weights (mock checkpoints, the FP64 oracle and the packer).
// ---------------------------------------------------------------------------
struct Inkling2HostWeights
{
    Inkling2Geometry geometry{};
    // persistent[(role * (L_phys + 1)) + layer_slot]; layer_slot == L_phys holds
    // the global roles. Empty means "this tensor does not exist".
    luisa::vector<luisa::vector<float>> persistent{};
    // Stacked routed experts, per layer: [E][2I][H] and [E][H][I].
    luisa::vector<luisa::vector<float>> experts_gate_up{};// one entry per physical layer
    luisa::vector<luisa::vector<float>> experts_down{};
    // [{arch}.expert_gate_bias] flag: exp_probs_b participates in the top-k
    // selection score.
    bool has_expert_bias{true};

    void allocate(const Inkling2Geometry &geometry) noexcept;
    [[nodiscard]] bool valid() const noexcept { return persistent.size() == kInkling2RoleCount * (geometry.num_physical_layers + 1u); }
    [[nodiscard]] float *tensor(Inkling2TensorRole role, uint32_t layer) noexcept;
    [[nodiscard]] const float *tensor(Inkling2TensorRole role, uint32_t layer) const noexcept;
    [[nodiscard]] float *expert_gate_up(uint32_t layer, uint32_t expert) noexcept;
    [[nodiscard]] const float *expert_gate_up(uint32_t layer, uint32_t expert) const noexcept;
    [[nodiscard]] float *expert_down(uint32_t layer, uint32_t expert) noexcept;
    [[nodiscard]] const float *expert_down(uint32_t layer, uint32_t expert) const noexcept;
    // Total bytes of the dense F32 weights (for reporting).
    [[nodiscard]] uint64_t host_bytes() const noexcept;
};

// ---------------------------------------------------------------------------
// GGUF checkpoint.
// ---------------------------------------------------------------------------
class Inkling2Model
{
public:
    struct Deleter
    {
        void operator()(Inkling2Model *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Inkling2Model, Deleter>;

    // Open + fully validate one inkling2_loop GGUF file. Split checkpoints
    // (general.split.count > 1) and quantized types this reader cannot represent
    // fail closed with an explicit diagnostic.
    [[nodiscard]] static Result<Ptr> load(const luisa::filesystem::path &path) noexcept;
    ~Inkling2Model() noexcept;
    Inkling2Model(const Inkling2Model &) = delete;
    Inkling2Model &operator=(const Inkling2Model &) = delete;

    [[nodiscard]] const Inkling2Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] const luisa::inference::GgufReader &gguf() const noexcept { return *_gguf; }
    [[nodiscard]] bool has_expert_bias() const noexcept { return _has_expert_bias; }
    [[nodiscard]] luisa::string_view path() const noexcept { return _path; }

    // Resolved tensor of (role, layer); nullptr when it does not exist. Persistent
    // roles only (expert tensors are addressed through expert_tensor()).
    [[nodiscard]] const luisa::inference::GgufTensorInfo *tensor(Inkling2TensorRole role, uint32_t layer) const noexcept;
    [[nodiscard]] const luisa::inference::GgufTensorInfo *expert_tensor(uint32_t layer, bool gate_up) const noexcept;

    // Decode rows [row0, row0 + row_count) of a 2-D tensor with `cols` K elements
    // per row into FP32. Supported source types: F32, F16, BF16 and Q8_0 (whole
    // 32-element blocks; `cols % 32 == 0`). Used by the expert pager so loading
    // one expert never decodes the whole stacked tensor.
    [[nodiscard]] Status read_rows_f32(const luisa::inference::GgufTensorInfo &tensor,
                                       uint64_t row0, uint64_t row_count, uint64_t cols,
                                       luisa::span<float> out) noexcept;

    // Human-readable manifest summary (tensor counts, bytes per residency class).
    [[nodiscard]] luisa::string summary() const;

private:
    Inkling2Model() noexcept = default;
    [[nodiscard]] Status validate_manifest() noexcept;

    luisa::unique_ptr<luisa::inference::GgufReader, luisa::inference::GgufReaderDeleter> _gguf;
    Inkling2Geometry _geometry{};
    luisa::string _path;
    // [kInkling2RoleCount][L_phys + 1] resolved tensor pointers.
    luisa::vector<const luisa::inference::GgufTensorInfo *> _tensors;
    luisa::vector<const luisa::inference::GgufTensorInfo *> _expert_gate_up;
    luisa::vector<const luisa::inference::GgufTensorInfo *> _expert_down;
    bool _has_expert_bias{false};
    uint64_t _persistent_bytes{0u};
    uint64_t _offload_bytes{0u};
};

}// namespace luisa::inkling2
