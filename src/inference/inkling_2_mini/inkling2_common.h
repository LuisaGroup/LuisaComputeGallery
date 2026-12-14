#pragma once
// Inkling-2-Mini (GGUF architecture "inkling2_loop") inference engine -- host
// geometry, loop schedule and shared option contract.
//
// This header is HOST-ONLY: it never includes luisa/runtime, luisa/dsl or any
// device header, so the pure-host unit tests can use it without a device.
//
// The model is a LOOPED transformer, which is the structural difference from the
// other engines of this repository: 24 physical weight layers are executed as 48
// layer VISITS (prelude 0..5, three passes over the core [6, 18), epilogue
// 18..23). Weights, attention, the router and the MoE experts are indexed by the
// PHYSICAL layer, while the KV cache, the shortconv4 history and every other
// piece of recurrent state is indexed by the VIRTUAL cache slot. Two cross-pass
// mechanisms exist only for core visits of pass > 0: (a) the depth bank handed to
// Block Attention Residuals (blocks[prelude+1 ..]), and (b) the four low-rank
// control gates (Q, K, V, FFN) that mix the previous pass into the current
// residual stream.
//
// Everything here is pure host arithmetic validated fail-closed; the device side
// lives in inkling2_dsl_ops.*, the engine in inkling2_engine.*.
//
// Library code never throws and never uses RTTI: every failure is a Status.
#include <cstdint>

#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/status.h"

namespace luisa::inkling2
{

using luisa::inference::Result;
using luisa::inference::Status;
using luisa::inference::StatusCode;

// ---------------------------------------------------------------------------
// Weight storage selection. The numeric values are IDENTICAL to
// luisa::inference::dsl::QwenWeightFormat (bf16 = 0, fp8_e4m3 = 1, q8_0 = 2,
// w4 = 3) so the common packed-matmul kernels and the common host packers can be
// reused without a translation table -- see inkling2_weight_format_to_dsl().
// The storage ABI itself is the one documented in inference/common/dtypes.h:
//   bf16     2 BF16 codes / word, no scales;
//   fp8_e4m3 4 E4M3 codes / word + one FP32 scale per 64 K elements / row;
//   q8_0     4 signed int8 codes / word + one FP32 scale per 32 K elements / row;
//   w4_a16   8 signed int4 codes / word + one FP32 scale per `w4_group` K
//            elements / row (canonical group 64, see Inkling2WeightConfig).
// ---------------------------------------------------------------------------
enum class Inkling2WeightFormat : uint32_t
{
    bf16 = 0,
    fp8_e4m3 = 1,
    q8_0 = 2,
    w4_a16 = 3,
};

[[nodiscard]] luisa::string_view inkling2_weight_format_name(Inkling2WeightFormat format) noexcept;
// Fail-closed parser for "bf16", "fp8_e4m3"/"fp8", "q8_0"/"q8", "w4_a16"/"w4".
[[nodiscard]] Result<Inkling2WeightFormat> parse_inkling2_weight_format(luisa::string_view name) noexcept;
// Codes packed into one 32-bit word: 2 (bf16), 4 (fp8_e4m3), 4 (q8_0), 8 (w4).
[[nodiscard]] constexpr uint32_t inkling2_weight_pack(Inkling2WeightFormat format) noexcept
{
    return format == Inkling2WeightFormat::bf16 ? 2u
           : format == Inkling2WeightFormat::w4_a16 ? 8u
                                                    : 4u;
}

// Kernel realization of the backend operator set. `dsl` is the portable
// LuisaCompute realization (DX12 / Vulkan / CUDA). `cuda_nvrtc` is the
// hand-written CUDA realization of the plan (Phase 5); this implementation
// reports it fail-closed as StatusCode::unsupported instead of silently falling
// back to DSL (see inkling2_backend_ops.h).
enum class Inkling2KernelMode : uint32_t
{
    dsl = 0,
    cuda_nvrtc = 1,
};

[[nodiscard]] luisa::string_view inkling2_kernel_mode_name(Inkling2KernelMode mode) noexcept;
[[nodiscard]] Result<Inkling2KernelMode> parse_inkling2_kernel_mode(luisa::string_view name) noexcept;

// Deterministic router-locality shaping for --mock-perf (host-side bias of the
// mock experts' router weights). Every mode still executes the REAL device
// router kernel and the REAL D2H sync + LRU cache; only the bias changes.
enum class Inkling2MockRouterPattern : uint32_t
{
    natural = 0,// unmodified mock router weights (near-uniform experts)
    hot = 1,    // exp_probs_b[0..top_k) = +4: the same few experts stay hot
    zipf = 2,   // Zipfian bias across the experts: realistic locality
    cold = 3,   // rotating bias: every step misses (PCIe / remap stress)
};

[[nodiscard]] luisa::string_view inkling2_mock_router_pattern_name(Inkling2MockRouterPattern pattern) noexcept;
[[nodiscard]] Result<Inkling2MockRouterPattern> parse_inkling2_mock_router_pattern(luisa::string_view name) noexcept;

// ---------------------------------------------------------------------------
// Canonical Inkling-2-Mini text-backbone geometry.
//
// Every field maps 1:1 onto a GGUF metadata key of the mainline
// "inkling2_loop" manifest (the key name is in the trailing comment). The three
// presets are:
//   canonical()            24 physical layers / 48 visits, 2304 hidden, 128 experts
//   mock_small()           8 / 16, 128 hidden, 16 experts  (FP64 oracle parity)
//   mock_offload_stress()  8 / 16, 512 hidden, 32 experts  (tight-VRAM LRU waves)
// ---------------------------------------------------------------------------
struct Inkling2Geometry
{
    uint32_t hidden_size{0};// {arch}.embedding_length
    uint32_t num_physical_layers{0};// {arch}.block_count
    uint32_t loop_core_start{0};// {arch}.loop.start (inclusive)
    uint32_t loop_core_end{0};// {arch}.loop.end (exclusive)
    uint32_t loop_num_passes{0};// {arch}.loop.count
    uint32_t loop_gate_rank{0};// {arch}.loop.gate_rank
    bool loop_varying{false};// {arch}.loop.varying (must be false)
    uint32_t attn_res_block_size{0};// {arch}.attn_res.block_size
    uint32_t num_attention_heads{0};// {arch}.attention.head_count
    uint32_t num_kv_heads{0};// {arch}.attention.head_count_kv
    uint32_t head_dim{0};// {arch}.attention.key_length / value_length
    uint32_t sliding_window_size{0};// {arch}.attention.sliding_window
    // One flag per PHYSICAL layer: true == sliding-window attention layer.
    // The last layer of every AttnRes block is a full-attention layer, i.e.
    // is_swa(ip) == (ip % attn_res_block_size != attn_res_block_size - 1), which
    // reproduces the canonical pattern ({5, 11, 17, 23} are full).
    luisa::vector<uint8_t> layer_is_swa;
    uint32_t d_rel{0};// {arch}.attention.relative_length
    uint32_t rel_extent{0};// {arch}.attention.relative_extent
    float qk_l2_clip{0.0f};// {arch}.attention.qk_clip
    float rel_l2_clip{0.0f};// {arch}.attention.relative_clip
    uint32_t log_scale_floor{0};// {arch}.attention.log_scale_floor
    float log_scale_alpha{0.0f};// {arch}.attention.log_scale_alpha
    uint32_t sconv_kernel_size{0};// {arch}.shortconv.l_cache
    float rms_norm_eps{0.0f};// {arch}.attention.layer_norm_rms_epsilon
    uint32_t moe_num_experts{0};// {arch}.expert_count
    uint32_t moe_top_k{0};// {arch}.expert_used_count
    uint32_t moe_intermediate_size{0};// {arch}.expert_feed_forward_length
    float situ_beta{0.0f};// {arch}.activation.situ_beta
    float situ_linear_beta{0.0f};// {arch}.activation.situ_linear_beta
    float route_scale{0.0f};// {arch}.expert_weights_scale
    uint32_t vocab_size_padded{0};// {arch}.vocab_size
    uint32_t vocab_size_unpadded{0};// {arch}.vocab_size_unpadded
    float final_logit_softcap{0.0f};// {arch}.final_logit_softcapping
    uint32_t max_context_native{0};// {arch}.context_length
    uint32_t eos_token_id{0};// tokenizer.ggml.eos_token_id
    uint32_t pad_token_id{0};// tokenizer.ggml.padding_token_id

    [[nodiscard]] static Inkling2Geometry canonical() noexcept;
    [[nodiscard]] static Inkling2Geometry mock_small() noexcept;
    [[nodiscard]] static Inkling2Geometry mock_offload_stress() noexcept;

    // Fail-closed structural validation (see 01_architecture_and_math.md section
    // 1). The returned Status names the first violated invariant.
    [[nodiscard]] Status validate() const noexcept;

    // ---- derived geometry ------------------------------------------------
    [[nodiscard]] uint32_t core_length() const noexcept { return loop_core_end - loop_core_start; }
    // L_virt = L_phys + (passes - 1) * core_len (48 canonical, 16 mock).
    [[nodiscard]] uint32_t num_virtual_layers() const noexcept
    {
        return num_physical_layers + (loop_num_passes - 1u) * core_length();
    }
    // Physical layer of a virtual cache slot (see section 2.1 of the plan).
    [[nodiscard]] uint32_t layer_phys(uint32_t il) const noexcept;
    // Virtual cache slot of (pass, physical core layer).
    [[nodiscard]] uint32_t virtual_layer_slot(uint32_t pass, uint32_t ip) const noexcept;
    [[nodiscard]] bool is_swa_layer(uint32_t ip) const noexcept
    {
        return ip < layer_is_swa.size() && layer_is_swa[ip] != 0u;
    }
    [[nodiscard]] bool is_swa_virtual(uint32_t il) const noexcept { return is_swa_layer(layer_phys(il)); }
    [[nodiscard]] bool is_core_layer(uint32_t ip) const noexcept
    {
        return ip >= loop_core_start && ip < loop_core_end;
    }
    // Number of completed block-residual snapshots (L_phys / B_res: 4 canonical).
    [[nodiscard]] uint32_t num_blocks() const noexcept { return attn_res_block_size == 0u ? 0u : num_physical_layers / attn_res_block_size; }
    // Depth-bank size handed between passes (core_len / B_res: 2 canonical).
    [[nodiscard]] uint32_t max_bank_blocks() const noexcept { return attn_res_block_size == 0u ? 0u : core_length() / attn_res_block_size; }
    [[nodiscard]] uint32_t q_dim() const noexcept { return num_attention_heads * head_dim; }
    [[nodiscard]] uint32_t kv_dim() const noexcept { return num_kv_heads * head_dim; }
    [[nodiscard]] uint32_t rel_dim() const noexcept { return num_attention_heads * d_rel; }
    // Shortconv4 channels owned by one virtual slot:
    // [k_conv (kv_dim) | v_conv (kv_dim) | attn_post_conv (H) | ffn_post_conv (H)].
    [[nodiscard]] uint32_t conv_channels() const noexcept { return 2u * kv_dim() + 2u * hidden_size; }
    [[nodiscard]] uint32_t conv_history_length() const noexcept { return sconv_kernel_size == 0u ? 0u : sconv_kernel_size - 1u; }
    [[nodiscard]] uint32_t full_layer_count() const noexcept;
    [[nodiscard]] uint32_t swa_layer_count() const noexcept { return num_physical_layers - full_layer_count(); }
    [[nodiscard]] uint32_t gate_up_cols() const noexcept { return 2u * moe_intermediate_size; }

    // Log-scaled full-attention position factor
    //   tau(pos) = 1 + alpha * ln(max(1, (pos + 1) / floor)).
    [[nodiscard]] float position_log_scale(uint32_t pos) const noexcept;

    // Equal geometry (used by the tests and the mock round-trip).
    [[nodiscard]] bool operator==(const Inkling2Geometry &rhs) const noexcept;
    [[nodiscard]] bool operator!=(const Inkling2Geometry &rhs) const noexcept { return !(*this == rhs); }
};

// ---------------------------------------------------------------------------
// Host weight packing (round-to-nearest, deterministic).
//
// Packs a row-per-output [rows, cols] FP32 matrix into the packed weight ABI of
// `format` (see the enum note at the top of this header). Geometry is validated
// fail-closed: bf16 needs an even element count, fp8 pads the last quad with
// zero, q8_0 requires cols % 32 == 0, w4 requires cols % 8 == 0 and
// cols % w4_group == 0. `scales` is filled for every scaled format (bf16 leaves
// it empty). The quantizers are plain round-to-nearest with a per-group max-abs
// scale, which is what the mock checkpoints and the offline GGUF converter use;
// real checkpoints keep their own quantization for q8_0 and only use this path
// when the requested engine format differs from the stored one.
// ---------------------------------------------------------------------------
[[nodiscard]] Result<uint64_t> inkling2_packed_matrix_words(Inkling2WeightFormat format,
                                                            uint64_t cols, uint64_t rows) noexcept;
[[nodiscard]] Result<uint64_t> inkling2_matrix_scale_count(Inkling2WeightFormat format,
                                                           uint64_t cols, uint64_t rows,
                                                           uint32_t w4_group) noexcept;
[[nodiscard]] Status inkling2_pack_matrix_rtn(Inkling2WeightFormat format,
                                              luisa::span<const float> values,
                                              uint64_t cols, uint64_t rows, uint32_t w4_group,
                                              luisa::vector<uint32_t> &words_out,
                                              luisa::vector<float> &scales_out) noexcept;
// Exact host decode of one packed element (device parity / diagnostics).
[[nodiscard]] float inkling2_decode_packed_element(Inkling2WeightFormat format,
                                                   luisa::span<const uint32_t> words,
                                                   luisa::span<const float> scales,
                                                   uint64_t cols, uint32_t w4_group,
                                                   uint64_t row, uint64_t col) noexcept;

// ---------------------------------------------------------------------------
// Packed host tensor + atomic per-expert blob geometry.
//
// One routed expert is ONE named offload buffer with 256-byte-aligned sub-regions
//   [ W_gate_up | W_down | scales_gate_up | scales_down ]
// so the expert is always resident or evicted atomically (Rule 1). W_gate_up is
// [2*I, H] (rows [0, I) gate, rows [I, 2I) up) and W_down is [H, I].
// ---------------------------------------------------------------------------
struct Inkling2PackedHostTensor
{
    luisa::vector<uint32_t> words{};
    luisa::vector<float> scales{};
};

struct Inkling2ExpertLayout
{
    Inkling2WeightFormat format{Inkling2WeightFormat::bf16};
    uint32_t scale_group{0u};
    uint64_t gate_up_rows{0u};
    uint64_t gate_up_cols{0u};
    uint64_t down_rows{0u};
    uint64_t down_cols{0u};
    uint64_t gate_up_word_offset{0u};
    uint64_t gate_up_words{0u};
    uint64_t down_word_offset{0u};
    uint64_t down_words{0u};
    uint64_t scales_gate_up_word_offset{0u};
    uint64_t scales_gate_up_words{0u};
    uint64_t scales_down_word_offset{0u};
    uint64_t scales_down_words{0u};
    uint64_t total_bytes{0u};

    [[nodiscard]] static Result<Inkling2ExpertLayout> compute(const Inkling2Geometry &geometry,
                                                              Inkling2WeightFormat format,
                                                              uint32_t w4_group) noexcept;
};

// GGUF metadata prefix of this architecture.
inline constexpr luisa::string_view kInkling2Architecture = "inkling2_loop";
// Prompt/token markers of the Inkling-2 tokenizer (text-only mode).
inline constexpr uint32_t kInkling2ImageContentToken = 200005u;// <|content_image|>

// ---------------------------------------------------------------------------
// Weight store configuration (Rule 1: persistent trunk + sparse offloaded MoE).
// ---------------------------------------------------------------------------
struct Inkling2WeightConfig
{
    Inkling2WeightFormat format{Inkling2WeightFormat::bf16};
    // W4 scale group along K. Canonical 64 keeps the loop control gain/forget
    // matrices (K = loop_gate_rank = 64) packable; 128 would force those three
    // narrow matrices to bf16 (see the storage guardrail in 02 section 1.2).
    uint32_t w4_group{64};
    // Rule 1: routed experts are ReadOnlyBufferType::Offload sparse units.
    bool disable_offload{false};
    // Hard device budget for persistent arenas + mapped sparse MoE pages.
    uint64_t vram_budget_bytes{0};// 0 = auto (derived from the backend default)
    // Strict "only load and keep if used": nothing is pre-loaded.
    float preallocate_budget_ratio{0.0f};
    float lru_weight{1.0f};
    float importance_weight{0.0f};
    float frequency_boost{0.0f};
    bool pack_small_buffers{false};
    // Server-side sparse tile size (2 MiB CUDA / 64 KiB DX12+Vulkan). Probed by
    // the engine; kept here so the pure-host planner is testable.
    uint32_t sparse_tile_bytes{0};

    [[nodiscard]] Status validate() const noexcept;
};

[[nodiscard]] luisa::string_view inkling2_weight_config_summary(const Inkling2WeightConfig &config) noexcept;

}// namespace luisa::inkling2
