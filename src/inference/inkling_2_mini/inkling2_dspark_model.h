#pragma once
// Inkling-2-Mini DSpark drafter -- checkpoint manifest, host weights and the
// GGUF loader for the REAL files shipped in data/inkling-2-mini
// (architecture "dflash", DSpark Markov/RNN-head variant).
//
// Host-only module: it never includes a device header, so the manifest tests
// run without a GPU.
//
// The drafter is a 3-layer DFlash block decoder plus a semi-autoregressive
// Markov head. It borrows the target's token embeddings and LM head (neither is
// in these files); this standalone build substitutes a deterministic synthetic
// embedding/output table (documented, fail-visible in the CLI report) so the
// full device pipeline runs against the real BF16 / Q8_0 projections.
//
// Supported file variants (auto-detected, everything else fails closed):
//  * mainline  ("has_markov_context" = true, per-block ctx_mix, markov_w2 +
//    bias, mask_embd [H, block_size-1], joint_proj [2H+2R, 3R]);
//  * unsloth   (dspark_fuse 4x4 feature fusion, dflare_norm + hidden_out
//    encoder, padded markov_w1 [R, vocab_padded], joint_proj [H+2R, 3R]).
// Projections may be BF16 (bit-exact passthrough) or Q8_0 (block scales kept
// EXACTLY, codes packed 4/word); norms/biases are dense F32.
//
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/gguf.h"
#include "inference/inkling_2_mini/inkling2_common.h"

namespace luisa::inkling2
{

// GGUF architecture string of the drafter files.
inline constexpr luisa::string_view kDsparkArchitecture = "dflash";

struct DsparkGeometry
{
    uint32_t hidden{0u};              // dflash.embedding_length
    uint32_t num_layers{0u};          // dflash.block_count
    uint32_t ffn_hidden{0u};          // dflash.feed_forward_length
    uint32_t num_heads{0u};           // dflash.attention.head_count
    uint32_t num_kv_heads{0u};        // dflash.attention.head_count_kv
    uint32_t head_dim{0u};            // dflash.attention.key_length == value_length
    uint32_t rope_dim{0u};            // dflash.rope.dimension_count (NeoX pairs)
    float rope_theta{0.0f};           // dflash.rope.freq_base
    float rms_eps{0.0f};              // dflash.attention.layer_norm_rms_epsilon
    float softcap{0.0f};              // dflash.final_logit_softcapping
    uint32_t sliding_window{0u};      // dflash.attention.sliding_window (raw value)
    // Effective window used by the block-uniform mask: every query of a draft
    // block attends with the ANCHOR's window (mainline block_uniform = true).
    // The raw value already carries the +1 on mainline files; the older unsloth
    // export (1024) is bumped by one, matching llama.cpp's n_swa += 1 rule.
    uint32_t swa_window_effective{0u};
    luisa::vector<uint8_t> layer_is_swa;// sliding_window_pattern (1 = SWA)
    uint32_t block_size{0u};          // dflash.block_size (8: anchor + 7 drafts)
    uint32_t markov_rank{0u};         // dflash.dspark.markov_rank (256)
    luisa::vector<uint32_t> target_layers;// dflash.target_layers (4 taps)
    uint32_t vocab_padded{0u};        // dflash.vocab_size (201024)
    uint32_t vocab{0u};               // dflash.vocab_size_unpadded (200058)
    uint32_t eos_id{0u};              // tokenizer.ggml.eos_token_id
    uint32_t pad_id{0u};              // tokenizer.ggml.padding_token_id (optional)
    bool has_markov_context{false};   // mainline RNN-head variant
    // Both shipped variants carry the context K/V projections
    // (attn_k_ctx / attn_v_ctx / attn_k_ctx_norm); legacy/synthetic Unsloth
    // fixtures may omit them, in which case the attn_k/attn_v/attn_k_norm
    // fallback is used. Detected from the GGUF manifest by the loader.
    bool has_ctx_projections{false};
    bool sample_from_anchor{false};   // dflash.sample_from_anchor (must be false here)

    [[nodiscard]] uint32_t q_dim() const noexcept { return num_heads * head_dim; }
    [[nodiscard]] uint32_t kv_dim() const noexcept { return num_kv_heads * head_dim; }
    [[nodiscard]] uint32_t num_taps() const noexcept { return static_cast<uint32_t>(target_layers.size()); }
    [[nodiscard]] uint32_t mask_rows() const noexcept { return block_size - 1u; }
    // joint_proj contracted width (both variants):
    //   [state R | w1_prev R | features 2H] = 2H + 2R.
    // mainline features = [hidden_i | f_rnn]; unsloth features = [hidden_i |
    // context] where context is the softmax-fused target-feature mix of the
    // last committed position (dspark_norm row of the fuse table).
    [[nodiscard]] uint32_t joint_cols() const noexcept
    {
        return 2u * hidden + 2u * markov_rank;
    }
    [[nodiscard]] bool is_swa(uint32_t il) const noexcept
    {
        return il < layer_is_swa.size() && layer_is_swa[il] != 0u;
    }
    [[nodiscard]] Status validate() const noexcept;
};

// ---------------------------------------------------------------------------
// Tensor roles. Layer-scoped roles use il in [0, num_layers); the rest are
// global. Roles absent from a detected variant resolve to nullptr / empty.
// ---------------------------------------------------------------------------
enum class DsparkRole : uint32_t
{
    // global
    output_norm = 0,
    token_embd_norm,// mainline only
    mask_embd,      // [H, block_size-1]
    markov_w1,      // [R, vocab_markov] (padded on unsloth)
    markov_w2,      // mainline only [R, vocab]
    markov_w2_bias, // mainline only [vocab]
    markov_ctx_mix, // mainline only [T]
    markov_ctx_norm,// mainline only [H]
    joint_proj,     // [3R, joint_cols]
    joint_proj_bias,// [3R]
    dspark_fuse,    // unsloth only [4, 4]
    dspark_norm,    // unsloth only [H]
    dspark_hidden_out_w,// unsloth only [H, R] (latent -> hidden correction)
    dspark_hidden_out_b,// unsloth only [H]
    // per layer
    attn_norm,
    attn_q,
    attn_k,
    attn_v,
    attn_o,
    attn_q_norm,// [head_dim]
    attn_k_norm,// [head_dim]
    ffn_norm,
    ffn_gate,
    ffn_up,
    ffn_down,
    ctx_mix,      // mainline only [T]
    ctx_norm,     // mainline only [H]
    attn_k_ctx,   // mainline only [kv_dim, H]
    attn_v_ctx,   // mainline only [kv_dim, H]
    attn_k_ctx_norm,// mainline only [head_dim]
    dflare_norm,  // unsloth only [H]
    count,
};

inline constexpr uint32_t kDsparkRoleCount = static_cast<uint32_t>(DsparkRole::count);

[[nodiscard]] luisa::string_view dspark_role_name(DsparkRole role) noexcept;
[[nodiscard]] bool dspark_role_is_per_layer(DsparkRole role) noexcept;
// True for roles stored as dense FP32 (norms, mixes, biases, the 4x4 fusion).
[[nodiscard]] bool dspark_role_is_dense_f32(DsparkRole role) noexcept;
// Math shape [rows, cols] (rows = outputs, cols = contracted K); 1-D tensors
// use rows == 1. False when the role does not exist for this layer/variant.
[[nodiscard]] bool dspark_tensor_shape(DsparkRole role, uint32_t layer,
                                       const DsparkGeometry &geometry,
                                       uint32_t &rows_out, uint32_t &cols_out) noexcept;

// ---------------------------------------------------------------------------
// Dense F32 master weights of one drafter checkpoint (the FP64 oracle consumes
// these; the device store packs them into the shared packed-weight ABI).
// ---------------------------------------------------------------------------
struct DsparkHostWeights
{
    DsparkGeometry geometry{};
    // persistent[role * (L + 1) + slot]; slot == L holds the global roles.
    luisa::vector<luisa::vector<float>> persistent{};
    // markov_w1 rows are padded to vocab_padded on unsloth files; this is the
    // stored row count (vocab on mainline).
    uint32_t markov_w1_rows{0u};

    void allocate(const DsparkGeometry &geometry, uint32_t markov_w1_cols) noexcept;
    [[nodiscard]] float *tensor(DsparkRole role, uint32_t layer) noexcept;
    [[nodiscard]] const float *tensor(DsparkRole role, uint32_t layer) const noexcept;
    [[nodiscard]] uint64_t host_bytes() const noexcept;
};

// ---------------------------------------------------------------------------
// Validated open GGUF checkpoint.
// ---------------------------------------------------------------------------
class DsparkModel
{
public:
    struct Deleter
    {
        void operator()(DsparkModel *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<DsparkModel, Deleter>;

    // Open + fully validate one dflash/DSpark GGUF (both shipped variants).
    // Split checkpoints, K-quants and unknown architectures fail closed by name.
    [[nodiscard]] static Result<Ptr> load(const luisa::filesystem::path &path) noexcept;
    ~DsparkModel() noexcept;
    DsparkModel(const DsparkModel &) = delete;
    DsparkModel &operator=(const DsparkModel &) = delete;

    [[nodiscard]] const DsparkGeometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] const luisa::inference::GgufReader &gguf() const noexcept { return *_gguf; }
    [[nodiscard]] luisa::string_view path() const noexcept { return _path; }
    [[nodiscard]] bool is_mainline() const noexcept { return _geometry.has_markov_context; }

    // Resolved tensor of (role, layer); nullptr when absent in this variant.
    [[nodiscard]] const luisa::inference::GgufTensorInfo *tensor(DsparkRole role,
                                                               uint32_t layer) const noexcept;

    // Decode rows [row0, row0+row_count) of a [rows, cols] tensor to FP32
    // (F32 / F16 / BF16 / Q8_0; Q8_0 needs cols % 32 == 0).
    [[nodiscard]] Status read_rows_f32(const luisa::inference::GgufTensorInfo &tensor,
                                       uint64_t row0, uint64_t row_count, uint64_t cols,
                                       luisa::span<float> out) noexcept;
    // Decode EVERY persistent tensor into the dense F32 master container.
    [[nodiscard]] Result<DsparkHostWeights> read_host_weights() noexcept;

    [[nodiscard]] luisa::string summary() const;

private:
    DsparkModel() noexcept = default;
    [[nodiscard]] Status validate_manifest() noexcept;

    luisa::unique_ptr<luisa::inference::GgufReader, luisa::inference::GgufReaderDeleter> _gguf;
    DsparkGeometry _geometry{};
    luisa::string _path;
    // [kDsparkRoleCount][L + 1] resolved tensor pointers.
    luisa::vector<const luisa::inference::GgufTensorInfo *> _tensors;
    uint64_t _weight_bytes{0u};
};

}// namespace luisa::inkling2
