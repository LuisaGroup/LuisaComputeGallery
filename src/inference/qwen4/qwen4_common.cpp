// Qwen4-35B-A3B engine layer -- common host contract implementation.
// No exceptions, no RTTI; every recoverable failure is a Status.
#include "inference/qwen4/qwen4_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "inference/common/gguf.h"

namespace luisa::qwen4
{

// ---------------------------------------------------------------------------
// Enum names / parsers
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::string_view qwen4_kernel_mode_name(Qwen4KernelMode mode) noexcept
{
    switch (mode)
    {
    case Qwen4KernelMode::dsl:
        return "dsl";
    case Qwen4KernelMode::cuda_nvrtc:
        return "cuda_nvrtc";
    }
    return "unknown";
}

[[nodiscard]] Result<Qwen4KernelMode> parse_qwen4_kernel_mode(luisa::string_view name) noexcept
{
    if (name == "dsl") { return Result<Qwen4KernelMode>::success(Qwen4KernelMode::dsl); }
    if (name == "cuda_nvrtc" || name == "nvrtc")
    {
        return Result<Qwen4KernelMode>::success(Qwen4KernelMode::cuda_nvrtc);
    }
    return Result<Qwen4KernelMode>::failure(StatusCode::invalid_argument, "unknown Qwen4 kernel mode", luisa::string{ name });
}

[[nodiscard]] luisa::string_view qwen4_ngram_mode_name(Qwen4NgramMode mode) noexcept
{
    switch (mode)
    {
    case Qwen4NgramMode::host_fiber:
        return "host_fiber";
    case Qwen4NgramMode::device_shader:
        return "device_shader";
    }
    return "unknown";
}

[[nodiscard]] Result<Qwen4NgramMode> parse_qwen4_ngram_mode(luisa::string_view name) noexcept
{
    if (name == "host_fiber" || name == "host")
    {
        return Result<Qwen4NgramMode>::success(Qwen4NgramMode::host_fiber);
    }
    if (name == "device_shader" || name == "device")
    {
        return Result<Qwen4NgramMode>::success(Qwen4NgramMode::device_shader);
    }
    return Result<Qwen4NgramMode>::failure(StatusCode::invalid_argument, "unknown Qwen4 n-gram mode", luisa::string{ name });
}

[[nodiscard]] luisa::string_view qwen4_weight_format_name(Qwen4WeightFormat format) noexcept
{
    switch (format)
    {
    case Qwen4WeightFormat::bf16:
        return "bf16";
    case Qwen4WeightFormat::fp8_e4m3:
        return "fp8_e4m3";
    case Qwen4WeightFormat::q8_0:
        return "q8_0";
    case Qwen4WeightFormat::w4_a16:
        return "w4_a16";
    }
    return "unknown";
}

[[nodiscard]] Result<Qwen4WeightFormat> parse_qwen4_weight_format(luisa::string_view name) noexcept
{
    if (name == "bf16") { return Result<Qwen4WeightFormat>::success(Qwen4WeightFormat::bf16); }
    if (name == "fp8" || name == "fp8_e4m3" || name == "e4m3")
    {
        return Result<Qwen4WeightFormat>::success(Qwen4WeightFormat::fp8_e4m3);
    }
    if (name == "q8_0" || name == "q8")
    {
        return Result<Qwen4WeightFormat>::success(Qwen4WeightFormat::q8_0);
    }
    if (name == "w4_a16" || name == "w4" || name == "w4a16")
    {
        return Result<Qwen4WeightFormat>::success(Qwen4WeightFormat::w4_a16);
    }
    return Result<Qwen4WeightFormat>::failure(StatusCode::invalid_argument, "unknown Qwen4 weight format", luisa::string{ name });
}

[[nodiscard]] WeightStorage qwen4_weight_format_storage(Qwen4WeightFormat format) noexcept
{
    switch (format)
    {
    case Qwen4WeightFormat::bf16:
        return WeightStorage::bf16_packed;
    case Qwen4WeightFormat::fp8_e4m3:
        return WeightStorage::fp8_packed;
    case Qwen4WeightFormat::q8_0:
        return WeightStorage::q8_0_packed;
    case Qwen4WeightFormat::w4_a16:
        return WeightStorage::w4_packed;
    }
    return WeightStorage::f32_dense;
}

[[nodiscard]] uint32_t qwen4_weight_format_default_group(Qwen4WeightFormat format) noexcept
{
    switch (format)
    {
    case Qwen4WeightFormat::bf16:
        return 0u;
    case Qwen4WeightFormat::fp8_e4m3:
        return luisa::qwen::kFp8GroupSize;
    case Qwen4WeightFormat::q8_0:
        return luisa::qwen::kQ8_0BlockSize;
    case Qwen4WeightFormat::w4_a16:
        return 64u;
    }
    return 0u;
}

[[nodiscard]] luisa::string_view qwen4_ple_format_name(Qwen4PleFormat format) noexcept
{
    switch (format)
    {
    case Qwen4PleFormat::bf16:
        return "bf16";
    case Qwen4PleFormat::q8_0:
        return "q8_0";
    case Qwen4PleFormat::q5_1:
        return "q5_1";
    case Qwen4PleFormat::iq4_nl:
        return "iq4_nl";
    }
    return "unknown";
}

[[nodiscard]] Result<Qwen4PleFormat> parse_qwen4_ple_format(luisa::string_view name) noexcept
{
    if (name == "bf16") { return Result<Qwen4PleFormat>::success(Qwen4PleFormat::bf16); }
    if (name == "q8_0" || name == "q8") { return Result<Qwen4PleFormat>::success(Qwen4PleFormat::q8_0); }
    if (name == "q5_1" || name == "q5") { return Result<Qwen4PleFormat>::success(Qwen4PleFormat::q5_1); }
    if (name == "iq4_nl" || name == "iq4") { return Result<Qwen4PleFormat>::success(Qwen4PleFormat::iq4_nl); }
    return Result<Qwen4PleFormat>::failure(StatusCode::invalid_argument, "unknown Qwen4 PLE format", luisa::string{ name });
}

[[nodiscard]] uint32_t qwen4_ple_format_gguf_type(Qwen4PleFormat format) noexcept
{
    using luisa::qwen::GgufTensorType;
    switch (format)
    {
    case Qwen4PleFormat::bf16:
        return static_cast<uint32_t>(GgufTensorType::bf16);
    case Qwen4PleFormat::q8_0:
        return static_cast<uint32_t>(GgufTensorType::q8_0);
    case Qwen4PleFormat::q5_1:
        return static_cast<uint32_t>(GgufTensorType::q5_1);
    case Qwen4PleFormat::iq4_nl:
        return static_cast<uint32_t>(GgufTensorType::iq4_nl);
    }
    return static_cast<uint32_t>(GgufTensorType::bf16);
}

[[nodiscard]] uint64_t qwen4_ple_row_bytes(Qwen4PleFormat format, uint32_t head_dim) noexcept
{
    const uint64_t blocks = head_dim / 32u;
    switch (format)
    {
    case Qwen4PleFormat::bf16:
        return static_cast<uint64_t>(head_dim) * 2u;
    case Qwen4PleFormat::q8_0:
        return blocks * luisa::qwen::kQ8_0BlockBytes;
    case Qwen4PleFormat::q5_1:
        return blocks * luisa::qwen::kQ5_1BlockBytes;
    case Qwen4PleFormat::iq4_nl:
        return blocks * luisa::qwen::kIQ4_NLBlockBytes;
    }
    return 0u;
}

[[nodiscard]] luisa::string_view qwen4_norm_convention_name(Qwen4NormConvention conv) noexcept
{
    switch (conv)
    {
    case Qwen4NormConvention::direct:
        return "direct";
    case Qwen4NormConvention::one_plus_w:
        return "one_plus_w";
    }
    return "unknown";
}

[[nodiscard]] Result<Qwen4NormConvention> parse_qwen4_norm_convention(luisa::string_view name) noexcept
{
    if (name == "direct") { return Result<Qwen4NormConvention>::success(Qwen4NormConvention::direct); }
    if (name == "one_plus_w" || name == "1+w")
    {
        return Result<Qwen4NormConvention>::success(Qwen4NormConvention::one_plus_w);
    }
    return Result<Qwen4NormConvention>::failure(StatusCode::invalid_argument, "unknown Qwen4 norm convention", luisa::string{ name });
}

[[nodiscard]] luisa::string_view qwen4_tensor_scope_name(Qwen4TensorScope scope) noexcept
{
    switch (scope)
    {
    case Qwen4TensorScope::trunk:
        return "trunk";
    case Qwen4TensorScope::ple_table:
        return "ple_table";
    case Qwen4TensorScope::mtp:
        return "mtp";
    case Qwen4TensorScope::vision:
        return "vision";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Qwen4Geometry
// ---------------------------------------------------------------------------
[[nodiscard]] Qwen4Geometry Qwen4Geometry::mock_small(bool with_mtp) noexcept
{
    Qwen4Geometry g;
    g.hidden_size = 128u;
    g.hc_streams = 4u;
    g.hc_bottleneck = 32u;
    g.num_layers = 4u;
    g.qsa_interval = 4u;
    g.ple_layer = 1u;
    g.vocab_size = 256u;
    g.max_context_native = 1024u;
    g.gdn_qk_heads = 2u;
    g.gdn_v_heads = 4u;
    g.gdn_head_dim = 32u;
    g.gdn_conv_kernel = 4u;
    g.qsa_q_heads = 4u;
    g.qsa_kv_heads = 2u;
    g.qsa_head_dim = 32u;
    g.qsa_rope_dims = 16u;
    g.qsa_idx_q_heads = 2u;
    g.qsa_idx_head_dim = 32u;
    g.qsa_block_size = 4u;
    g.qsa_top_k_blocks = 4u;
    g.moe_num_experts = 16u;
    g.moe_top_k = 4u;
    g.moe_intermediate_size = 64u;
    g.moe_shared_intermediate_size = 64u;
    g.ple_bigram_heads = 8u;
    g.ple_trigram_heads = 8u;
    g.ple_head_dim = 32u;
    g.ple_table_rows = 4096u;
    g.ple_conv_kernel = 4u;
    g.ple_conv_dilation = 3u;
    g.has_mtp = with_mtp;
    return g;
}

[[nodiscard]] Qwen4Geometry Qwen4Geometry::mock_offload_stress(bool with_mtp) noexcept
{
    Qwen4Geometry g;
    g.hidden_size = 256u;
    g.hc_streams = 4u;
    g.hc_bottleneck = 64u;
    g.num_layers = 4u;
    g.qsa_interval = 4u;
    g.ple_layer = 1u;
    g.vocab_size = 256u;
    g.max_context_native = 512u;
    g.gdn_qk_heads = 4u;
    g.gdn_v_heads = 8u;
    g.gdn_head_dim = 32u;
    g.gdn_conv_kernel = 4u;
    g.qsa_q_heads = 4u;
    g.qsa_kv_heads = 2u;
    g.qsa_head_dim = 64u;
    g.qsa_rope_dims = 16u;
    g.qsa_idx_q_heads = 2u;
    g.qsa_idx_head_dim = 32u;
    g.qsa_block_size = 4u;
    g.qsa_top_k_blocks = 4u;
    g.moe_num_experts = 32u;
    g.moe_top_k = 4u;
    g.moe_intermediate_size = 512u;
    g.moe_shared_intermediate_size = 128u;
    g.ple_bigram_heads = 8u;
    g.ple_trigram_heads = 8u;
    g.ple_head_dim = 32u;
    g.ple_table_rows = 4096u;
    g.ple_conv_kernel = 4u;
    g.ple_conv_dilation = 3u;
    g.has_mtp = with_mtp;
    return g;
}

[[nodiscard]] Status Qwen4Geometry::validate() const noexcept
{
    const auto bad = [](const char *what) {
        return Status::error(StatusCode::invalid_argument, "invalid Qwen4 geometry", what);
    };
    if (hidden_size == 0u) { return bad("hidden_size"); }
    if (hc_streams == 0u) { return bad("hc_streams"); }
    if (hc_bottleneck == 0u) { return bad("hc_bottleneck"); }
    if (num_layers == 0u) { return bad("num_layers"); }
    if (qsa_interval == 0u || num_layers % qsa_interval != 0u) { return bad("qsa_interval"); }
    if (ple_layer >= num_layers) { return bad("ple_layer"); }
    if (is_qsa_layer(ple_layer)) { return bad("ple_layer must be a GDN layer"); }
    if (vocab_size < 2u) { return bad("vocab_size"); }
    if (max_context_native == 0u) { return bad("max_context_native"); }
    if (gdn_qk_heads == 0u || gdn_v_heads == 0u || gdn_head_dim == 0u || gdn_conv_kernel == 0u)
    {
        return bad("gdn");
    }
    if (gdn_v_heads % gdn_qk_heads != 0u) { return bad("gdn_v_heads % gdn_qk_heads"); }
    if (qsa_q_heads == 0u || qsa_kv_heads == 0u || qsa_head_dim == 0u) { return bad("qsa"); }
    if (qsa_q_heads % qsa_kv_heads != 0u) { return bad("qsa_q_heads % qsa_kv_heads"); }
    if (qsa_rope_dims == 0u || qsa_rope_dims > qsa_head_dim || qsa_rope_dims % 2u != 0u)
    {
        return bad("qsa_rope_dims");
    }
    if (qsa_idx_q_heads == 0u || qsa_idx_head_dim == 0u) { return bad("qsa_idx"); }
    if (qsa_block_size == 0u || qsa_top_k_blocks == 0u) { return bad("qsa_blocks"); }
    if (moe_num_experts == 0u) { return bad("moe_num_experts"); }
    if (moe_top_k == 0u || moe_top_k > moe_num_experts) { return bad("moe_top_k"); }
    if (moe_intermediate_size == 0u || moe_shared_intermediate_size == 0u) { return bad("moe"); }
    if (ple_bigram_heads == 0u || ple_trigram_heads == 0u) { return bad("ple_heads"); }
    if (ple_head_dim == 0u || ple_head_dim % 32u != 0u) { return bad("ple_head_dim"); }
    if (ple_table_rows == 0u) { return bad("ple_table_rows"); }
    if (ple_conv_kernel == 0u || ple_conv_dilation == 0u) { return bad("ple_conv"); }
    // Derived widths must stay inside uint32.
    if (static_cast<uint64_t>(hc_streams) * hidden_size > UINT32_MAX) { return bad("stream_width"); }
    if (static_cast<uint64_t>(ple_num_heads()) * ple_head_dim > UINT32_MAX) { return bad("ple_embed_dim"); }
    if (static_cast<uint64_t>(gdn_qkv_dim()) > UINT32_MAX) { return bad("gdn_qkv_dim"); }
    if (static_cast<uint64_t>(qsa_idx_dim()) > UINT32_MAX) { return bad("qsa_idx_dim"); }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Qwen4PleHashParams
// ---------------------------------------------------------------------------
namespace
{

[[nodiscard]] constexpr uint64_t splitmix64_next(uint64_t& s) noexcept
{
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

[[nodiscard]] bool is_prime_u32(uint32_t v) noexcept
{
    if (v < 2u) { return false; }
    if (v % 2u == 0u) { return v == 2u; }
    for (uint32_t d = 3u; static_cast<uint64_t>(d) * d <= v; d += 2u)
    {
        if (v % d == 0u) { return false; }
    }
    return true;
}

}// namespace

[[nodiscard]] Qwen4PleHashParams Qwen4PleHashParams::default_for_geometry(const Qwen4Geometry& g) noexcept
{
    Qwen4PleHashParams p;
    // Three deterministic odd 64-bit multipliers (fixed seed; the real
    // checkpoint's values arrive through qwen4.ple.* GGUF metadata).
    uint64_t s = 0x5157454E34484D43ull;// "QWEN4HMC"
    for (auto& m : p.multipliers)
    {
        m = splitmix64_next(s) | 1ull;
    }
    // The 16 largest distinct primes <= ple_table_rows / 16 (their sum is then
    // <= 16 * (rows / 16) <= rows by construction).
    uint64_t base64 = g.ple_table_rows / 16ull;
    if (base64 > 0xFFFFFFull) { base64 = 0xFFFFFFull; }
    uint32_t candidate = static_cast<uint32_t>(base64);
    uint32_t found = 0u;
    while (found < 16u && candidate >= 2u)
    {
        if (is_prime_u32(candidate))
        {
            p.primes[found] = static_cast<int64_t>(candidate);
            ++found;
        }
        --candidate;
    }
    // Tiny-table fallback: keep walking up from the base for the remaining
    // heads (validate() reports if the sum then exceeds the table).
    candidate = static_cast<uint32_t>(base64) + 1u;
    while (found < 16u && candidate < 0xFFFFFFu)
    {
        bool used = false;
        for (uint32_t i = 0u; i < found; ++i)
        {
            if (p.primes[i] == static_cast<int64_t>(candidate))
            {
                used = true;
                break;
        }
        }
        if (!used && is_prime_u32(candidate))
        {
            p.primes[found] = static_cast<int64_t>(candidate);
            ++found;
        }
        ++candidate;
    }
    uint64_t acc = 0u;
    for (uint32_t i = 0u; i < 16u; ++i)
    {
        p.offsets[i] = acc;
        acc += static_cast<uint64_t>(p.primes[i]);
    }
    p.ple_eos_token_id = static_cast<int64_t>(g.vocab_size) - 1;
    p.ple_pad_token_id = g.vocab_size >= 2u ? static_cast<int64_t>(g.vocab_size) - 2 : static_cast<int64_t>(g.vocab_size) - 1;
    return p;
}

[[nodiscard]] Status Qwen4PleHashParams::validate(const Qwen4Geometry& g) const noexcept
{
    const auto bad = [](const char *what) {
        return Status::error(StatusCode::invalid_argument, "invalid Qwen4 PLE hash params", what);
    };
    // Device PLE row ids are uint32; llama.cpp rejects anything beyond INT32_MAX.
    if (g.ple_table_rows > 0x7FFFFFFFull)
    {
        return bad("ple_table_rows exceeds INT32_MAX");
    }
    for (uint32_t i = 0u; i < 3u; ++i)
    {
        if ((multipliers[i] & 1ull) == 0ull) { return bad("multipliers must be odd"); }
    }
    uint64_t sum = 0u;
    for (uint32_t i = 0u; i < 16u; ++i)
    {
        const int64_t pr = primes[i];
        if (pr < 2 || pr >= (1ll << 24)) { return bad("primes out of range"); }
        if (!is_prime_u32(static_cast<uint32_t>(pr))) { return bad("primes must be prime"); }
        for (uint32_t j = 0u; j < i; ++j)
        {
            if (primes[j] == pr) { return bad("primes must be distinct"); }
        }
        sum += static_cast<uint64_t>(pr);
    }
    if (sum > g.ple_table_rows) { return bad("sum(primes) exceeds ple_table_rows"); }
    uint64_t acc = 0u;
    for (uint32_t i = 0u; i < 16u; ++i)
    {
        if (offsets[i] != acc) { return bad("offsets must be the exact prime prefix sums"); }
        if (offsets[i] > 0x7FFFFFFFull - static_cast<uint64_t>(primes[i]))
        {
            return bad("PLE offset+size exceeds INT32_MAX");
        }
        acc += static_cast<uint64_t>(primes[i]);
    }
    if (ple_eos_token_id < 0 || ple_eos_token_id >= static_cast<int64_t>(g.vocab_size))
    {
        return bad("ple_eos_token_id");
    }
    if (ple_pad_token_id < 0 || ple_pad_token_id >= static_cast<int64_t>(g.vocab_size))
    {
        return bad("ple_pad_token_id");
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Qwen4WeightConfig
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4WeightConfig::validate() const noexcept
{
    const auto bad = [](const char *what) {
        return Status::error(StatusCode::invalid_argument, "invalid Qwen4 weight config", what);
    };
    if (max_reserved_bytes == 0u) { return bad("max_reserved_bytes"); }
    if (max_arena_bytes == 0u) { return bad("max_arena_bytes"); }
    if (!std::isfinite(lru_weight) || lru_weight < 0.0f) { return bad("lru_weight"); }
    if (!std::isfinite(importance_weight) || importance_weight < 0.0f) { return bad("importance_weight"); }
    if (lru_weight + importance_weight <= 0.0f) { return bad("lru_weight + importance_weight"); }
    if (!std::isfinite(preallocate_budget_ratio) || preallocate_budget_ratio < 0.0f ||
        preallocate_budget_ratio > 1.0f)
    {
        return bad("preallocate_budget_ratio");
    }
    if (format == Qwen4WeightFormat::w4_a16 && w4_group != 32u && w4_group != 64u && w4_group != 128u)
    {
        return bad("w4_group");
    }
    if (host_cache_bytes > (1ull << 40))
    {
        return bad("host_cache_bytes");
    }
    if (!std::isfinite(dynamic_resident_ratio) || dynamic_resident_ratio < 0.0f ||
        dynamic_resident_ratio > 1.0f)
    {
        return bad("dynamic_resident_ratio");
    }
    if (factory_inflight_bytes_limit > (1ull << 40))
    {
        return bad("factory_inflight_bytes_limit");
    }
    if (host_content_cache_bytes > (1ull << 40))
    {
        return bad("host_content_cache_bytes");
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Matrix <-> storage ABI codecs
// ---------------------------------------------------------------------------
[[nodiscard]] Status qwen4_pack_matrix_f32(luisa::span<const float> values, uint64_t k, uint64_t n, Qwen4WeightFormat format, uint32_t group, luisa::span<uint32_t> words_out, luisa::span<float> scales_out) noexcept
{
    using namespace luisa::qwen;
    uint64_t elements = 0;
    if (k == 0u || n == 0u || !checked_mul(k, n, elements) ||
        static_cast<uint64_t>(values.size()) != elements)
    {
        return Status::error(StatusCode::invalid_argument, "qwen4 pack: matrix shape mismatch", "values");
    }
    for (uint64_t i = 0; i < elements; ++i)
    {
        if (!std::isfinite(values[i]))
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: non-finite matrix value", "values");
        }
    }
    switch (format)
    {
        case Qwen4WeightFormat::bf16: {
        if (static_cast<uint64_t>(words_out.size()) != (elements + 1u) / 2u)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: bf16 word count mismatch", "words_out");
            }
        if (!scales_out.empty())
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: bf16 takes no scales", "scales_out");
            }
            // Pack the pairs straight into the words (low element in the low
            // half, an odd trailing element zero-padded in the high half):
            // bit-identical to pack_bf16_pairs without a per-element code buffer.
            const uint64_t words = (elements + 1u) / 2u;
        for (uint64_t w = 0; w < words; ++w)
        {
                const uint32_t lo = f32_to_bf16(values[2u * w]);
                const uint32_t hi = (2u * w + 1u < elements) ? f32_to_bf16(values[2u * w + 1u]) : 0u;
                words_out[w] = lo | (hi << 16u);
            }
            return Status::success();
        }
        case Qwen4WeightFormat::fp8_e4m3: {
            const uint64_t groups_per_row = fp8_group_count(k);
            uint64_t scale_count = 0;
            if (!checked_mul(groups_per_row, n, scale_count) ||
            static_cast<uint64_t>(scales_out.size()) != scale_count)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: fp8 scale count mismatch", "scales_out");
            }
        if (static_cast<uint64_t>(words_out.size()) != (elements + 3u) / 4u)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: fp8 word count mismatch", "words_out");
            }
        if (k % 4u == 0u)
        {
                // Word-aligned rows: quantize directly into the packed words. A
                // 64-element group always starts on a word boundary and the byte
                // lanes are exactly pack_fp8_quads' little-endian quad order, so
                // no per-byte code buffer is needed.
            for (uint64_t row = 0; row < n; ++row)
            {
                    const float *src = values.data() + row * k;
                    uint32_t *dst = words_out.data() + row * k / 4u;
                    float *sc = scales_out.data() + row * groups_per_row;
                for (uint64_t g = 0; g < groups_per_row; ++g)
                {
                        const uint64_t begin = g * kFp8GroupSize;
                        const uint64_t end = std::min<uint64_t>(begin + kFp8GroupSize, k);
                        float max_abs = 0.0f;
                    for (uint64_t i = begin; i < end; ++i)
                    {
                            max_abs = std::max(max_abs, std::fabs(src[i]));
                        }
                        const float scale = max_abs / kFp8E4M3Max;
                        sc[g] = scale;
                    if (scale == 0.0f)
                    {
                        for (uint64_t w = begin / 4u; w < end / 4u; ++w)
                        {
                            dst[w] = 0u;
                        }
                            continue;
                        }
                    for (uint64_t w = begin / 4u; w < end / 4u; ++w)
                    {
                            uint32_t word = 0u;
                        for (uint32_t lane = 0u; lane < 4u; ++lane)
                        {
                                word |= static_cast<uint32_t>(
                                        f32_to_fp8_e4m3(src[4u * w + lane] / scale)
                                    )
                                        << (8u * lane);
                            }
                            dst[w] = word;
                        }
                    }
                }
                return Status::success();
            }
            luisa::vector<uint8_t> codes;
            luisa::vector_resize(codes, static_cast<size_t>(elements));
        for (uint64_t row = 0; row < n; ++row)
        {
                const float *src = values.data() + row * k;
                uint8_t *dst = codes.data() + row * k;
                float *sc = scales_out.data() + row * groups_per_row;
            for (uint64_t g = 0; g < groups_per_row; ++g)
            {
                    const uint64_t begin = g * kFp8GroupSize;
                    const uint64_t end = std::min<uint64_t>(begin + kFp8GroupSize, k);
                    float max_abs = 0.0f;
                for (uint64_t i = begin; i < end; ++i)
                {
                        max_abs = std::max(max_abs, std::fabs(src[i]));
                    }
                    const float scale = max_abs / kFp8E4M3Max;
                    sc[g] = scale;
                if (scale == 0.0f)
                {
                    for (uint64_t i = begin; i < end; ++i)
                    {
                        dst[i] = 0u;
                    }
                        continue;
                    }
                for (uint64_t i = begin; i < end; ++i)
                {
                        dst[i] = f32_to_fp8_e4m3(src[i] / scale);
                    }
                }
            }
            return pack_fp8_quads(codes, words_out);
        }
        case Qwen4WeightFormat::q8_0: {
        if (k % kQ8_0BlockSize != 0u)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: q8_0 requires K % 32 == 0", "k");
            }
            const uint64_t groups_per_row = q8_0_group_count(k);
            uint64_t scale_count = 0;
            if (!checked_mul(groups_per_row, n, scale_count) ||
            static_cast<uint64_t>(scales_out.size()) != scale_count)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: q8_0 scale count mismatch", "scales_out");
            }
        if (static_cast<uint64_t>(words_out.size()) != elements / 4u)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: q8_0 word count mismatch", "words_out");
            }
            std::byte block[kQ8_0BlockBytes];
        for (uint64_t row = 0; row < n; ++row)
        {
            for (uint64_t b = 0; b < groups_per_row; ++b)
            {
                if (auto s = quantize_q8_0_block(values.data() + row * k + b * kQ8_0BlockSize, block);
                    !s.ok())
                {
                        return s;
                    }
                    const uint64_t gidx = row * groups_per_row + b;
                    const auto lo = static_cast<uint32_t>(static_cast<uint8_t>(block[0]));
                    const auto hi = static_cast<uint32_t>(static_cast<uint8_t>(block[1]));
                    scales_out[gidx] = fp16_to_f32(static_cast<uint16_t>(lo | (hi << 8u)));
                    const uint64_t word_base = (row * k + b * kQ8_0BlockSize) / 4u;
                for (uint64_t w = 0; w < kQ8_0BlockSize / 4u; ++w)
                {
                        uint32_t word = 0;
                    for (uint32_t j = 0; j < 4u; ++j)
                    {
                            word |= static_cast<uint32_t>(static_cast<uint8_t>(block[2u + w * 4u + j]))
                                    << (8u * j);
                        }
                        words_out[word_base + w] = word;
                    }
                }
            }
            return Status::success();
        }
        case Qwen4WeightFormat::w4_a16: {
            const uint32_t g = group == 0u ? qwen4_weight_format_default_group(format) : group;
            if (auto s = validate_w4_geometry(k, g); !s.ok()) { return s; }
            const uint64_t groups_per_row = w4_group_count(k, g);
            uint64_t scale_count = 0;
            if (!checked_mul(groups_per_row, n, scale_count) ||
            static_cast<uint64_t>(scales_out.size()) != scale_count)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: w4 scale count mismatch", "scales_out");
            }
        if (static_cast<uint64_t>(words_out.size()) != elements / kW4CodesPerWord)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 pack: w4 word count mismatch", "words_out");
            }
            W4ClipSearchConfig cfg;
            cfg.group = g;
            return pack_w4_matrix(values, k, n, cfg, words_out, scales_out, nullptr);
        }
    }
    return Status::error(StatusCode::invalid_argument, "qwen4 pack: unknown format", "format");
}

[[nodiscard]] Status qwen4_dequant_matrix_f32(luisa::span<const uint32_t> words, luisa::span<const float> scales, uint64_t k, uint64_t n, Qwen4WeightFormat format, uint32_t group, luisa::span<float> out) noexcept
{
    using namespace luisa::qwen;
    uint64_t elements = 0;
    if (k == 0u || n == 0u || !checked_mul(k, n, elements) ||
        static_cast<uint64_t>(out.size()) != elements)
    {
        return Status::error(StatusCode::invalid_argument, "qwen4 dequant: matrix shape mismatch", "out");
    }
    switch (format)
    {
        case Qwen4WeightFormat::bf16: {
            const uint64_t packed_words = (elements + 1u) / 2u;
        if (static_cast<uint64_t>(words.size()) != packed_words)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 dequant: bf16 word count mismatch", "words");
            }
            // Unpack straight out of the words (same little-endian halves as
            // unpack_bf16_pairs) without a per-element code buffer.
        for (uint64_t i = 0; i < elements; ++i)
        {
                const uint32_t word = words[static_cast<size_t>(i / 2u)];
                out[i] = bf16_to_f32(static_cast<uint16_t>((word >> (16u * (i & 1u))) & 0xffffu));
            }
        if ((elements & 1u) != 0u && (words[packed_words - 1u] >> 16u) != 0u)
        {
            return Status::error(StatusCode::invalid_argument, "bf16 unpack padding half is nonzero", "packed");
            }
            return Status::success();
        }
        case Qwen4WeightFormat::fp8_e4m3: {
            const uint64_t packed_words = (elements + 3u) / 4u;
        if (static_cast<uint64_t>(words.size()) != packed_words)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 dequant: fp8 word count mismatch", "words");
            }
            const uint64_t groups_per_row = fp8_group_count(k);
            uint64_t scale_count = 0;
            if (!checked_mul(groups_per_row, n, scale_count) ||
            static_cast<uint64_t>(scales.size()) != scale_count)
        {
            return Status::error(StatusCode::invalid_argument, "qwen4 dequant: fp8 scale count mismatch", "scales");
            }
            // Unpack straight out of the words (elem = row * k + i addresses the
            // same byte lane unpack_fp8_quads would produce) without a per-element
            // code buffer; this also handles k % 4 != 0.
        for (uint64_t row = 0; row < n; ++row)
        {
            for (uint64_t i = 0; i < k; ++i)
            {
                    const uint64_t elem = row * k + i;
                    const uint32_t word = words[static_cast<size_t>(elem / 4u)];
                    const auto code =
                        static_cast<uint8_t>((word >> (8u * (elem & 3u))) & 0xFFu);
                    const float scale = scales[row * groups_per_row + i / kFp8GroupSize];
                    out[row * k + i] = fp8_e4m3_to_f32(code) * scale;
                }
            }
        if ((elements & 3u) != 0u)
        {
                const uint32_t last = words[packed_words - 1u];
            for (uint32_t b = static_cast<uint32_t>(elements & 3u); b < 4u; ++b)
            {
                if (((last >> (8u * b)) & 0xFFu) != 0u)
                {
                    return Status::error(StatusCode::invalid_argument, "fp8 unpack padding byte is nonzero", "packed");
                    }
                }
            }
            return Status::success();
        }
        case Qwen4WeightFormat::q8_0: {
            return dequantize_q8_0_matrix(words, scales, k, n, out);
        }
        case Qwen4WeightFormat::w4_a16: {
            const uint32_t g = group == 0u ? qwen4_weight_format_default_group(format) : group;
            return dequantize_w4_matrix(words, scales, k, n, g, out);
        }
    }
    return Status::error(StatusCode::invalid_argument, "qwen4 dequant: unknown format", "format");
}

}// namespace luisa::qwen4
