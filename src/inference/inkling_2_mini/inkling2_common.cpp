// Inkling-2-Mini -- pure-host geometry, loop schedule and option parsing.
#include "inference/inkling_2_mini/inkling2_common.h"

#include <cmath>
#include <cstdio>

#include "inference/common/dtypes.h"

namespace luisa::inkling2
{

namespace
{

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

[[nodiscard]] bool finite_positive(float v) noexcept
{
    return std::isfinite(v) && v > 0.0f;
}

[[nodiscard]] bool is_power_of_two(uint32_t v) noexcept
{
    return v != 0u && (v & (v - 1u)) == 0u;
}

}// namespace

// ---------------------------------------------------------------------------
// Name tables / parsers.
// ---------------------------------------------------------------------------
luisa::string_view inkling2_weight_format_name(Inkling2WeightFormat format) noexcept
{
    switch (format)
    {
        case Inkling2WeightFormat::bf16: return "bf16";
        case Inkling2WeightFormat::fp8_e4m3: return "fp8_e4m3";
        case Inkling2WeightFormat::q8_0: return "q8_0";
        case Inkling2WeightFormat::w4_a16: return "w4_a16";
    }
    return "unknown";
}

Result<Inkling2WeightFormat> parse_inkling2_weight_format(luisa::string_view name) noexcept
{
    if (name == "bf16" || name == "bfloat16")
    {
        return Result<Inkling2WeightFormat>::success(Inkling2WeightFormat::bf16);
    }
    if (name == "fp8" || name == "fp8_e4m3" || name == "fp8-e4m3")
    {
        return Result<Inkling2WeightFormat>::success(Inkling2WeightFormat::fp8_e4m3);
    }
    if (name == "q8_0" || name == "q8")
    {
        return Result<Inkling2WeightFormat>::success(Inkling2WeightFormat::q8_0);
    }
    if (name == "w4_a16" || name == "w4" || name == "int4")
    {
        return Result<Inkling2WeightFormat>::success(Inkling2WeightFormat::w4_a16);
    }
    return Result<Inkling2WeightFormat>::failure(
        err(StatusCode::invalid_argument,
            "unknown weight format (expected bf16, fp8_e4m3, q8_0 or w4_a16)",
            luisa::string{name}));
}

luisa::string_view inkling2_kernel_mode_name(Inkling2KernelMode mode) noexcept
{
    switch (mode)
    {
        case Inkling2KernelMode::dsl: return "dsl";
        case Inkling2KernelMode::cuda_nvrtc: return "cuda_nvrtc";
    }
    return "unknown";
}

Result<Inkling2KernelMode> parse_inkling2_kernel_mode(luisa::string_view name) noexcept
{
    if (name == "dsl")
    {
        return Result<Inkling2KernelMode>::success(Inkling2KernelMode::dsl);
    }
    if (name == "cuda_nvrtc" || name == "nvrtc" || name == "cuda")
    {
        return Result<Inkling2KernelMode>::success(Inkling2KernelMode::cuda_nvrtc);
    }
    return Result<Inkling2KernelMode>::failure(
        err(StatusCode::invalid_argument,
            "unknown kernel mode (expected dsl or cuda_nvrtc)",
            luisa::string{name}));
}

luisa::string_view inkling2_mock_router_pattern_name(Inkling2MockRouterPattern pattern) noexcept
{
    switch (pattern)
    {
        case Inkling2MockRouterPattern::natural: return "natural";
        case Inkling2MockRouterPattern::hot: return "hot";
        case Inkling2MockRouterPattern::zipf: return "zipf";
        case Inkling2MockRouterPattern::cold: return "cold";
    }
    return "unknown";
}

Result<Inkling2MockRouterPattern> parse_inkling2_mock_router_pattern(luisa::string_view name) noexcept
{
    if (name == "natural")
    {
        return Result<Inkling2MockRouterPattern>::success(Inkling2MockRouterPattern::natural);
    }
    if (name == "hot")
    {
        return Result<Inkling2MockRouterPattern>::success(Inkling2MockRouterPattern::hot);
    }
    if (name == "zipf")
    {
        return Result<Inkling2MockRouterPattern>::success(Inkling2MockRouterPattern::zipf);
    }
    if (name == "cold")
    {
        return Result<Inkling2MockRouterPattern>::success(Inkling2MockRouterPattern::cold);
    }
    return Result<Inkling2MockRouterPattern>::failure(
        err(StatusCode::invalid_argument,
            "unknown mock router pattern (expected natural, hot, zipf or cold)",
            luisa::string{name}));
}

// ---------------------------------------------------------------------------
// Geometry presets.
// ---------------------------------------------------------------------------
namespace
{

// Shared initializer for the two mock presets: the last layer of every AttnRes
// block is a full-attention layer, so is_swa(ip) == (ip % B_res != B_res - 1).
void fill_swa_pattern(Inkling2Geometry &g) noexcept
{
    g.layer_is_swa.clear();
    g.layer_is_swa.resize(g.num_physical_layers);
    for (uint32_t ip = 0u; ip < g.num_physical_layers; ++ip)
    {
        const bool full = g.attn_res_block_size != 0u &&
                          (ip % g.attn_res_block_size) == (g.attn_res_block_size - 1u);
        g.layer_is_swa[ip] = full ? 0u : 1u;
    }
}

}// namespace

Inkling2Geometry Inkling2Geometry::canonical() noexcept
{
    Inkling2Geometry g;
    g.hidden_size = 2304u;
    g.num_physical_layers = 24u;
    g.loop_core_start = 6u;
    g.loop_core_end = 18u;
    g.loop_num_passes = 3u;
    g.loop_gate_rank = 64u;
    g.loop_varying = false;
    g.attn_res_block_size = 6u;
    g.num_attention_heads = 24u;
    g.num_kv_heads = 8u;
    g.head_dim = 128u;
    g.sliding_window_size = 1024u;
    fill_swa_pattern(g);
    g.d_rel = 16u;
    g.rel_extent = 1024u;
    g.qk_l2_clip = 22.627417f;// 16 * sqrt(2)
    g.rel_l2_clip = 8.0f;
    g.log_scale_floor = 8192u;
    g.log_scale_alpha = 0.1f;
    g.sconv_kernel_size = 4u;
    g.rms_norm_eps = 1.0e-6f;
    g.moe_num_experts = 128u;
    g.moe_top_k = 8u;
    g.moe_intermediate_size = 1152u;
    g.situ_beta = 4.0f;
    g.situ_linear_beta = 25.0f;
    g.route_scale = 8.0f;
    g.vocab_size_padded = 201024u;
    g.vocab_size_unpadded = 200058u;
    g.final_logit_softcap = 30.0f;
    g.max_context_native = 1048576u;
    g.eos_token_id = 200006u;
    g.pad_token_id = 199999u;
    return g;
}

Inkling2Geometry Inkling2Geometry::mock_small() noexcept
{
    Inkling2Geometry g;
    g.hidden_size = 128u;
    g.num_physical_layers = 8u;
    g.loop_core_start = 2u;
    g.loop_core_end = 6u;
    g.loop_num_passes = 3u;
    g.loop_gate_rank = 16u;
    g.loop_varying = false;
    g.attn_res_block_size = 2u;
    g.num_attention_heads = 4u;
    g.num_kv_heads = 2u;
    g.head_dim = 32u;
    g.sliding_window_size = 16u;
    fill_swa_pattern(g);
    g.d_rel = 8u;
    g.rel_extent = 16u;
    g.qk_l2_clip = 22.627417f;
    g.rel_l2_clip = 8.0f;
    g.log_scale_floor = 64u;
    g.log_scale_alpha = 0.1f;
    g.sconv_kernel_size = 4u;
    g.rms_norm_eps = 1.0e-6f;
    g.moe_num_experts = 16u;
    g.moe_top_k = 4u;
    g.moe_intermediate_size = 64u;
    g.situ_beta = 4.0f;
    g.situ_linear_beta = 25.0f;
    g.route_scale = 8.0f;
    g.vocab_size_padded = 520u;
    g.vocab_size_unpadded = 500u;
    g.final_logit_softcap = 30.0f;
    g.max_context_native = 4096u;
    g.eos_token_id = 499u;// V_unpad - 1
    g.pad_token_id = 498u;
    return g;
}

Inkling2Geometry Inkling2Geometry::mock_offload_stress() noexcept
{
    Inkling2Geometry g = Inkling2Geometry::mock_small();
    g.hidden_size = 512u;
    g.loop_gate_rank = 32u;
    g.num_attention_heads = 8u;
    g.num_kv_heads = 4u;
    g.head_dim = 64u;
    g.sliding_window_size = 32u;
    g.d_rel = 8u;
    g.rel_extent = 32u;
    g.moe_num_experts = 32u;
    g.moe_top_k = 4u;
    g.moe_intermediate_size = 256u;
    g.vocab_size_padded = 1040u;
    g.vocab_size_unpadded = 1024u;
    g.eos_token_id = 1023u;
    g.pad_token_id = 1022u;
    g.max_context_native = 4096u;
    return g;
}

// ---------------------------------------------------------------------------
// Validation.
// ---------------------------------------------------------------------------
Status Inkling2Geometry::validate() const noexcept
{
    if (hidden_size == 0u || hidden_size % 32u != 0u)
    {
        return err(StatusCode::invalid_argument, "hidden_size must be a nonzero multiple of 32", "hidden_size");
    }
    if (num_physical_layers == 0u)
    {
        return err(StatusCode::invalid_argument, "num_physical_layers must be > 0", "num_physical_layers");
    }
    if (moe_intermediate_size == 0u || moe_intermediate_size % 32u != 0u)
    {
        return err(StatusCode::invalid_argument, "moe_intermediate_size must be a nonzero multiple of 32", "moe_intermediate_size");
    }
    if (num_attention_heads == 0u || num_kv_heads == 0u)
    {
        return err(StatusCode::invalid_argument, "attention head counts must be > 0", "attention");
    }
    if (num_attention_heads % num_kv_heads != 0u)
    {
        return err(StatusCode::invalid_argument, "num_attention_heads must be a multiple of num_kv_heads", "attention");
    }
    if (head_dim == 0u || head_dim % 32u != 0u)
    {
        return err(StatusCode::invalid_argument, "head_dim must be a nonzero multiple of 32", "head_dim");
    }
    if (d_rel == 0u || rel_extent == 0u || sliding_window_size == 0u)
    {
        return err(StatusCode::invalid_argument, "d_rel, rel_extent and sliding_window_size must be > 0", "attention");
    }
    if (sconv_kernel_size < 2u || sconv_kernel_size > 64u)
    {
        return err(StatusCode::invalid_argument, "sconv_kernel_size must be in [2, 64]", "sconv_kernel_size");
    }
    if (attn_res_block_size == 0u || num_physical_layers % attn_res_block_size != 0u)
    {
        return err(StatusCode::invalid_argument, "num_physical_layers must be a multiple of attn_res_block_size", "attn_res_block_size");
    }
    if (loop_core_start == 0u || loop_core_end <= loop_core_start || loop_core_end > num_physical_layers)
    {
        return err(StatusCode::invalid_argument, "require 0 < loop_core_start < loop_core_end <= num_physical_layers", "loop");
    }
    if (loop_core_start % attn_res_block_size != 0u || loop_core_end % attn_res_block_size != 0u)
    {
        return err(StatusCode::invalid_argument, "loop_core_start and loop_core_end must be multiples of attn_res_block_size", "loop");
    }
    if (loop_varying)
    {
        return err(StatusCode::unsupported, "loop.varying checkpoints are not supported (fixed-pass looped transformer only)", "loop.varying");
    }
    if (loop_num_passes < 2u)
    {
        return err(StatusCode::invalid_argument, "loop_num_passes must be >= 2", "loop_num_passes");
    }
    if (loop_gate_rank == 0u || loop_gate_rank % 8u != 0u)
    {
        return err(StatusCode::invalid_argument, "loop_gate_rank must be a nonzero multiple of 8", "loop_gate_rank");
    }
    if (layer_is_swa.size() != num_physical_layers)
    {
        return err(StatusCode::invalid_argument, "layer_is_swa must hold one flag per physical layer", "layer_is_swa");
    }
    if (moe_num_experts == 0u || moe_top_k == 0u || moe_top_k > moe_num_experts)
    {
        return err(StatusCode::invalid_argument, "require 0 < moe_top_k <= moe_num_experts", "moe");
    }
    if (vocab_size_unpadded == 0u || vocab_size_unpadded > vocab_size_padded)
    {
        return err(StatusCode::invalid_argument, "require 0 < vocab_size_unpadded <= vocab_size_padded", "vocab");
    }
    if (!finite_positive(rms_norm_eps) || !finite_positive(qk_l2_clip) || !finite_positive(rel_l2_clip) ||
        !finite_positive(situ_beta) || !finite_positive(situ_linear_beta))
    {
        return err(StatusCode::invalid_argument, "rms_norm_eps, qk/rel clip and SiTU betas must be finite and > 0", "scalars");
    }
    if (!std::isfinite(log_scale_alpha) || log_scale_alpha < 0.0f)
    {
        return err(StatusCode::invalid_argument, "log_scale_alpha must be finite and >= 0", "log_scale_alpha");
    }
    if (log_scale_floor < 1u)
    {
        return err(StatusCode::invalid_argument, "log_scale_floor must be >= 1", "log_scale_floor");
    }
    if (!finite_positive(route_scale))
    {
        return err(StatusCode::invalid_argument, "route_scale must be finite and > 0", "route_scale");
    }
    if (!std::isfinite(final_logit_softcap) || final_logit_softcap < 0.0f)
    {
        return err(StatusCode::invalid_argument, "final_logit_softcap must be finite and >= 0", "final_logit_softcap");
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Loop schedule.
// ---------------------------------------------------------------------------
uint32_t Inkling2Geometry::layer_phys(uint32_t il) const noexcept
{
    if (il < num_physical_layers)
    {
        return il;
    }
    const uint32_t core = core_length();
    if (core == 0u)
    {
        return 0u;
    }
    return loop_core_start + (il - num_physical_layers) % core;
}

uint32_t Inkling2Geometry::virtual_layer_slot(uint32_t pass, uint32_t ip) const noexcept
{
    if (pass == 0u)
    {
        return ip;
    }
    return num_physical_layers + (pass - 1u) * core_length() + (ip - loop_core_start);
}

uint32_t Inkling2Geometry::full_layer_count() const noexcept
{
    uint32_t count = 0u;
    for (uint32_t ip = 0u; ip < layer_is_swa.size(); ++ip)
    {
        if (layer_is_swa[ip] == 0u)
        {
            ++count;
        }
    }
    return count;
}

float Inkling2Geometry::position_log_scale(uint32_t pos) const noexcept
{
    if (log_scale_alpha <= 0.0f || log_scale_floor == 0u)
    {
        return 1.0f;
    }
    const double ratio = (static_cast<double>(pos) + 1.0) / static_cast<double>(log_scale_floor);
    const double clamped = ratio > 1.0 ? ratio : 1.0;
    return static_cast<float>(1.0 + static_cast<double>(log_scale_alpha) * std::log(clamped));
}

bool Inkling2Geometry::operator==(const Inkling2Geometry &rhs) const noexcept
{
    if (hidden_size != rhs.hidden_size || num_physical_layers != rhs.num_physical_layers ||
        loop_core_start != rhs.loop_core_start || loop_core_end != rhs.loop_core_end ||
        loop_num_passes != rhs.loop_num_passes || loop_gate_rank != rhs.loop_gate_rank ||
        loop_varying != rhs.loop_varying || attn_res_block_size != rhs.attn_res_block_size ||
        num_attention_heads != rhs.num_attention_heads || num_kv_heads != rhs.num_kv_heads ||
        head_dim != rhs.head_dim || sliding_window_size != rhs.sliding_window_size ||
        d_rel != rhs.d_rel || rel_extent != rhs.rel_extent ||
        qk_l2_clip != rhs.qk_l2_clip || rel_l2_clip != rhs.rel_l2_clip ||
        log_scale_floor != rhs.log_scale_floor || log_scale_alpha != rhs.log_scale_alpha ||
        sconv_kernel_size != rhs.sconv_kernel_size || rms_norm_eps != rhs.rms_norm_eps ||
        moe_num_experts != rhs.moe_num_experts || moe_top_k != rhs.moe_top_k ||
        moe_intermediate_size != rhs.moe_intermediate_size || situ_beta != rhs.situ_beta ||
        situ_linear_beta != rhs.situ_linear_beta || route_scale != rhs.route_scale ||
        vocab_size_padded != rhs.vocab_size_padded || vocab_size_unpadded != rhs.vocab_size_unpadded ||
        final_logit_softcap != rhs.final_logit_softcap ||
        max_context_native != rhs.max_context_native ||
        eos_token_id != rhs.eos_token_id || pad_token_id != rhs.pad_token_id)
    {
        return false;
    }
    if (layer_is_swa.size() != rhs.layer_is_swa.size())
    {
        return false;
    }
    for (size_t i = 0u; i < layer_is_swa.size(); ++i)
    {
        if (layer_is_swa[i] != rhs.layer_is_swa[i])
        {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Weight configuration validation.
// ---------------------------------------------------------------------------
Status Inkling2WeightConfig::validate() const noexcept
{
    if (format == Inkling2WeightFormat::w4_a16)
    {
        if (w4_group != 32u && w4_group != 64u && w4_group != 128u)
        {
            return err(StatusCode::invalid_argument, "w4_group must be 32, 64 or 128", "w4_group");
        }
    }
    if (!std::isfinite(preallocate_budget_ratio) || preallocate_budget_ratio < 0.0f || preallocate_budget_ratio > 1.0f)
    {
        return err(StatusCode::invalid_argument, "preallocate_budget_ratio must be finite and in [0, 1]", "preallocate_budget_ratio");
    }
    if (!std::isfinite(lru_weight) || lru_weight < 0.0f ||
        !std::isfinite(importance_weight) || importance_weight < 0.0f ||
        (lru_weight + importance_weight) <= 0.0f)
    {
        return err(StatusCode::invalid_argument, "lru_weight/importance_weight must be finite, non-negative and not both zero", "eviction");
    }
    if (!std::isfinite(frequency_boost) || frequency_boost < 0.0f)
    {
        return err(StatusCode::invalid_argument, "frequency_boost must be finite and >= 0", "frequency_boost");
    }
    if (sparse_tile_bytes != 0u && (sparse_tile_bytes % 4u != 0u || !is_power_of_two(sparse_tile_bytes / 4u)))
    {
        return err(StatusCode::invalid_argument, "sparse_tile_bytes must be a whole number of power-of-two words", "sparse_tile_bytes");
    }
    return Status::success();
}

luisa::string_view inkling2_weight_config_summary(const Inkling2WeightConfig &config) noexcept
{
    switch (config.format)
    {
        case Inkling2WeightFormat::bf16: return "bf16, no scales";
        case Inkling2WeightFormat::fp8_e4m3: return "fp8_e4m3, group 64";
        case Inkling2WeightFormat::q8_0: return "q8_0, group 32";
        case Inkling2WeightFormat::w4_a16: return config.w4_group == 32u ? "w4_a16, group 32"
                                                                        : config.w4_group == 128u ? "w4_a16, group 128"
                                                                                                  : "w4_a16, group 64";
    }
    return "unknown";
}


// ---------------------------------------------------------------------------
// Host weight packing.
// ---------------------------------------------------------------------------
namespace
{

[[nodiscard]] bool scaled_format(Inkling2WeightFormat format) noexcept
{
    return format != Inkling2WeightFormat::bf16;
}

}// namespace

Result<uint64_t> inkling2_packed_matrix_words(Inkling2WeightFormat format,
                                              uint64_t cols, uint64_t rows) noexcept
{
    if (cols == 0u || rows == 0u)
    {
        return Result<uint64_t>::failure(err(StatusCode::invalid_argument,
                                             "packed matrix geometry must be nonzero", "geometry"));
    }
    const uint64_t elements = cols * rows;
    const uint32_t pack = inkling2_weight_pack(format);
    if (format == Inkling2WeightFormat::bf16 && (elements % 2u) != 0u)
    {
        return Result<uint64_t>::failure(err(StatusCode::invalid_argument,
                                             "bf16 packing requires an even element count", "cols"));
    }
    if (format == Inkling2WeightFormat::q8_0 && cols % 32u != 0u)
    {
        return Result<uint64_t>::failure(err(StatusCode::invalid_argument,
                                             "q8_0 requires cols % 32 == 0", "cols"));
    }
    if (format == Inkling2WeightFormat::w4_a16 && cols % 8u != 0u)
    {
        return Result<uint64_t>::failure(err(StatusCode::invalid_argument,
                                             "w4_a16 requires cols % 8 == 0", "cols"));
    }
    return Result<uint64_t>::success((elements + pack - 1u) / pack);
}

Result<uint64_t> inkling2_matrix_scale_count(Inkling2WeightFormat format,
                                             uint64_t cols, uint64_t rows,
                                             uint32_t w4_group) noexcept
{
    switch (format)
    {
        case Inkling2WeightFormat::bf16: return Result<uint64_t>::success(0u);
        case Inkling2WeightFormat::fp8_e4m3:
            return Result<uint64_t>::success(rows * ((cols + 63u) / 64u));
        case Inkling2WeightFormat::q8_0:
            if (cols % 32u != 0u)
            {
                return Result<uint64_t>::failure(err(StatusCode::invalid_argument,
                                                     "q8_0 requires cols % 32 == 0", "cols"));
            }
            return Result<uint64_t>::success(rows * (cols / 32u));
        case Inkling2WeightFormat::w4_a16:
            if (w4_group == 0u || cols % w4_group != 0u)
            {
                return Result<uint64_t>::failure(err(StatusCode::invalid_argument,
                                                     "w4_a16 requires cols % w4_group == 0", "cols"));
            }
            return Result<uint64_t>::success(rows * (cols / w4_group));
    }
    return Result<uint64_t>::failure(err(StatusCode::invalid_argument, "unknown weight format", "format"));
}

Status inkling2_pack_matrix_rtn(Inkling2WeightFormat format,
                               luisa::span<const float> values,
                               uint64_t cols, uint64_t rows, uint32_t w4_group,
                               luisa::vector<uint32_t> &words_out,
                               luisa::vector<float> &scales_out) noexcept
{
    if (values.size() < cols * rows)
    {
        return err(StatusCode::invalid_argument, "packed matrix source span is too small", "values");
    }
    auto words = inkling2_packed_matrix_words(format, cols, rows);
    if (!words.ok())
    {
        return words.status;
    }
    auto scales = inkling2_matrix_scale_count(format, cols, rows, w4_group);
    if (!scales.ok())
    {
        return scales.status;
    }
    for (uint64_t i = 0u; i < cols * rows; ++i)
    {
        if (!std::isfinite(values[i]))
        {
            return err(StatusCode::invalid_argument, "packed matrix source contains a non-finite value", "values");
        }
    }
    words_out.assign(static_cast<size_t>(*words.value), 0u);
    scales_out.assign(static_cast<size_t>(*scales.value), 0.f);
    const uint32_t pack = inkling2_weight_pack(format);
    const uint32_t scale_group = format == Inkling2WeightFormat::fp8_e4m3 ? 64u
                                 : format == Inkling2WeightFormat::q8_0   ? 32u
                                 : format == Inkling2WeightFormat::w4_a16 ? w4_group
                                                                          : 0u;
    for (uint64_t row = 0u; row < rows; ++row)
    {
        const float *source = values.data() + row * cols;
        uint32_t *row_words = words_out.data() + row * ((cols + pack - 1u) / pack);
        if (format == Inkling2WeightFormat::bf16)
        {
            for (uint64_t k = 0u; k < cols; k += 2u)
            {
                const uint32_t lo = luisa::inference::f32_to_bf16(source[k]);
                const uint32_t hi = (k + 1u < cols) ? luisa::inference::f32_to_bf16(source[k + 1u]) : 0u;
                row_words[k / 2u] = lo | (hi << 16u);
            }
            continue;
        }
        const uint64_t groups = (cols + scale_group - 1u) / scale_group;
        for (uint64_t g = 0u; g < groups; ++g)
        {
            const uint64_t k_begin = g * scale_group;
            const uint64_t k_end = k_begin + scale_group < cols ? k_begin + scale_group : cols;
            float max_abs = 0.0f;
            for (uint64_t k = k_begin; k < k_end; ++k)
            {
                const float a = std::fabs(source[k]);
                max_abs = a > max_abs ? a : max_abs;
            }
            float scale = 0.0f;
            if (max_abs > 0.0f)
            {
                scale = format == Inkling2WeightFormat::fp8_e4m3 ? max_abs / luisa::inference::kFp8E4M3Max
                        : format == Inkling2WeightFormat::q8_0  ? max_abs / 127.0f
                                                                : max_abs / 7.0f;
            }
            scales_out[static_cast<size_t>(row * groups + g)] = scale;
            const float inv_scale = scale > 0.0f ? 1.0f / scale : 0.0f;
            for (uint64_t k = k_begin; k < k_end; ++k)
            {
                const float v = source[k] * inv_scale;
                const uint32_t shift = static_cast<uint32_t>((k % pack) * (32u / pack));
                if (format == Inkling2WeightFormat::fp8_e4m3)
                {
                    const uint32_t code = luisa::inference::f32_to_fp8_e4m3(v);
                    row_words[k / pack] |= code << shift;
                }
                else if (format == Inkling2WeightFormat::q8_0)
                {
                    int code = static_cast<int>(std::lrint(v));
                    code = code < -127 ? -127 : (code > 127 ? 127 : code);
                    row_words[k / pack] |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(code)))) << shift;
                }
                else// w4_a16
                {
                    int code = static_cast<int>(std::lrint(v));
                    code = code < -8 ? -8 : (code > 7 ? 7 : code);
                    row_words[k / pack] |= (static_cast<uint32_t>(code) & 0xFu) << shift;
                }
            }
        }
    }
    return Status::success();
}

float inkling2_decode_packed_element(Inkling2WeightFormat format,
                                     luisa::span<const uint32_t> words,
                                     luisa::span<const float> scales,
                                     uint64_t cols, uint32_t w4_group,
                                     uint64_t row, uint64_t col) noexcept
{
    const uint32_t pack = inkling2_weight_pack(format);
    if (col >= cols)
    {
        return 0.0f;
    }
    const uint64_t words_per_row = (cols + pack - 1u) / pack;
    const uint64_t index = row * words_per_row + col / pack;
    if (index >= words.size())
    {
        return 0.0f;
    }
    const uint32_t word = words[static_cast<size_t>(index)];
    const uint32_t shift = static_cast<uint32_t>((col % pack) * (32u / pack));
    switch (format)
    {
        case Inkling2WeightFormat::bf16:
        {
            const uint32_t bits = (word >> shift) & 0xFFFFu;
            return luisa::inference::bf16_to_f32(static_cast<uint16_t>(bits));
        }
        case Inkling2WeightFormat::fp8_e4m3:
        {
            const float scale = scales[static_cast<size_t>(row * ((cols + 63u) / 64u) + col / 64u)];
            return luisa::inference::fp8_e4m3_to_f32(static_cast<uint8_t>((word >> shift) & 0xFFu)) * scale;
        }
        case Inkling2WeightFormat::q8_0:
        {
            const float scale = scales[static_cast<size_t>(row * (cols / 32u) + col / 32u)];
            return static_cast<float>(static_cast<int8_t>((word >> shift) & 0xFFu)) * scale;
        }
        case Inkling2WeightFormat::w4_a16:
        {
            const float scale = scales[static_cast<size_t>(row * (cols / w4_group) + col / w4_group)];
            const int code = static_cast<int>(((word >> shift) & 0xFu) ^ 0x8u) - 8;
            return static_cast<float>(code) * scale;
        }
    }
    return 0.0f;
}


// ---------------------------------------------------------------------------
// Atomic per-expert blob layout.
// ---------------------------------------------------------------------------
namespace
{

[[nodiscard]] uint64_t align_up_256(uint64_t value) noexcept
{
    return (value + 255ull) & ~255ull;
}

}// namespace

Result<Inkling2ExpertLayout> Inkling2ExpertLayout::compute(const Inkling2Geometry &geometry,
                                                           Inkling2WeightFormat format,
                                                           uint32_t w4_group) noexcept
{
    if (auto s = geometry.validate(); !s.ok())
    {
        return Result<Inkling2ExpertLayout>::failure(s);
    }
    Inkling2ExpertLayout layout;
    layout.format = format;
    layout.scale_group = format == Inkling2WeightFormat::fp8_e4m3 ? 64u
                       : format == Inkling2WeightFormat::q8_0    ? 32u
                       : format == Inkling2WeightFormat::w4_a16  ? w4_group
                                                                 : 0u;
    layout.gate_up_rows = geometry.gate_up_cols();
    layout.gate_up_cols = geometry.hidden_size;
    layout.down_rows = geometry.hidden_size;
    layout.down_cols = geometry.moe_intermediate_size;
    auto gate_up_words = inkling2_packed_matrix_words(format, layout.gate_up_cols, layout.gate_up_rows);
    if (!gate_up_words.ok())
    {
        return Result<Inkling2ExpertLayout>::failure(gate_up_words.status);
    }
    auto down_words = inkling2_packed_matrix_words(format, layout.down_cols, layout.down_rows);
    if (!down_words.ok())
    {
        return Result<Inkling2ExpertLayout>::failure(down_words.status);
    }
    auto gate_up_scales = inkling2_matrix_scale_count(format, layout.gate_up_cols, layout.gate_up_rows, w4_group);
    if (!gate_up_scales.ok())
    {
        return Result<Inkling2ExpertLayout>::failure(gate_up_scales.status);
    }
    auto down_scales = inkling2_matrix_scale_count(format, layout.down_cols, layout.down_rows, w4_group);
    if (!down_scales.ok())
    {
        return Result<Inkling2ExpertLayout>::failure(down_scales.status);
    }
    layout.gate_up_word_offset = 0u;
    layout.gate_up_words = *gate_up_words.value;
    layout.down_word_offset = align_up_256(layout.gate_up_words * 4u) / 4u;
    layout.down_words = *down_words.value;
    layout.scales_gate_up_word_offset = align_up_256((layout.down_word_offset + layout.down_words) * 4u) / 4u;
    layout.scales_gate_up_words = *gate_up_scales.value;
    layout.scales_down_word_offset = align_up_256((layout.scales_gate_up_word_offset + layout.scales_gate_up_words) * 4u) / 4u;
    layout.scales_down_words = *down_scales.value;
    layout.total_bytes = align_up_256((layout.scales_down_word_offset + layout.scales_down_words) * 4u);
    if (layout.total_bytes == 0u)
    {
        return Result<Inkling2ExpertLayout>::failure(
            err(StatusCode::invalid_argument, "expert blob geometry is empty", "geometry"));
    }
    return Result<Inkling2ExpertLayout>::success(layout);
}

}// namespace luisa::inkling2
