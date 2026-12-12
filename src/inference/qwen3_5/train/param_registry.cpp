#include "train/param_registry.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include <luisa/runtime/stream.h>

namespace luisa::qwen::train
{
namespace
{

[[nodiscard]] Status invalid(luisa::string message, luisa::string detail = {})
{
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}

[[nodiscard]] bool add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept
{
    return checked_add(a, b, out);
}

[[nodiscard]] bool scale_u64(uint64_t value, uint64_t scale, uint64_t& out) noexcept
{
    return checked_mul(value, scale, out);
}

[[nodiscard]] Status validate_geometry(const Qwen35Geometry& g)
{
    const uint64_t values[] = {
        g.hidden, g.layers, g.ffn, g.vocab, g.q_heads, g.kv_heads, g.head_dim,
        g.q_proj_n, g.kv_proj_n, g.o_proj_k, g.gdn_qk_heads, g.gdn_v_heads,
        g.gdn_head_dim, g.gdn_qkv_n, g.gdn_z_n, g.gdn_gate_n, g.gdn_out_k,
        g.conv_kernel, g.full_attention_interval
    };
    for (const uint64_t value : values)
    {
        if (value == 0) { return invalid("Qwen geometry dimensions and full_attention_interval must be non-zero"); }
    }
    return Status::success();
}

[[nodiscard]] Status append_role(luisa::vector<ParamEntry>& entries, const Qwen35Geometry& geom, QwenTensorRole role, uint64_t layer)
{
    auto dims_result = qwen_training_tensor_dims(geom, role);
    if (!dims_result.ok()) { return std::move(dims_result.status); }
    ParamEntry entry;
    entry.name    = qwen_tensor_name(role, layer);
    entry.hf_name = qwen_hf_param_name(role, layer);
    if (entry.name.empty() || entry.hf_name.empty()) { return invalid("cannot name Qwen training parameter"); }
    entry.role  = role;
    entry.layer = layer;
    entry.dims  = std::move(*dims_result.value);
    if (!checked_element_count(luisa::span<const uint64_t>{ entry.dims }, entry.element_count))
    {
        return invalid("Qwen training parameter element count overflows uint64", entry.name);
    }
    entry.apply_weight_decay = qwen_role_apply_weight_decay(role);
    entry.is_a_log_param     = role == QwenTensorRole::gdn_a;
    entries.emplace_back(std::move(entry));
    return Status::success();
}

[[nodiscard]] uint32_t lora_target_bit(QwenTensorRole role) noexcept
{
    using R = QwenTensorRole;
    switch (role)
    {
    case R::attn_q:
    case R::attn_k:
    case R::attn_v:
    case R::attn_output:
        return kLoraTargetAttn;
    case R::gdn_qkv:
    case R::gdn_gate:
    case R::gdn_alpha:
    case R::gdn_beta:
    case R::gdn_out:
        return kLoraTargetGdn;
    case R::ffn_gate:
    case R::ffn_up:
    case R::ffn_down:
        return kLoraTargetFfn;
    default:
        return 0u;
    }
}

[[nodiscard]] luisa::string lora_param_name(luisa::string_view base, bool is_b)
{
    constexpr luisa::string_view suffix{".weight"};
    if (base.size() < suffix.size() || base.substr(base.size() - suffix.size()) != suffix) { return {}; }
    auto result = luisa::string{base.substr(0u, base.size() - suffix.size())};
    result += is_b ? ".lora_B.weight" : ".lora_A.weight";
    return result;
}

[[nodiscard]] Status append_lora_pair(luisa::vector<ParamEntry>& entries, const ParamEntry& base, uint32_t rank)
{
    if (base.dims.size() != 2u) { return invalid("LoRA target must be a rank-two [K,N] matrix", base.name); }
    const auto k = base.dims[0];
    const auto n = base.dims[1];
    for (uint32_t side = 0u; side < 2u; ++side)
    {
        const bool is_b = side != 0u;
        ParamEntry entry;
        entry.role = base.role;
        entry.layer = base.layer;
        entry.name = lora_param_name(base.name, is_b);
        entry.hf_name = lora_param_name(base.hf_name, is_b);
        if (entry.name.empty() || entry.hf_name.empty()) { return invalid("cannot name LoRA adapter parameter", base.name); }
        entry.dims = is_b ? luisa::vector<uint64_t>{rank, n} : luisa::vector<uint64_t>{k, rank};
        if (!checked_element_count(luisa::span<const uint64_t>{entry.dims}, entry.element_count))
        {
            return invalid("LoRA adapter element count overflows uint64", entry.name);
        }
        entry.requires_grad = true;
        entry.apply_weight_decay = true;
        entry.is_lora_param = true;
        entry.lora_is_b = is_b;
        entries.emplace_back(std::move(entry));
    }
    return Status::success();
}

[[nodiscard]] uint64_t split_mix64(uint64_t& state) noexcept
{
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

[[nodiscard]] Status initialize_lora(compute::Stream& stream, const ParamEntry& entry, uint64_t seed, size_t entry_index)
{
    if (!entry.is_lora_param || !entry.master_f32) { return invalid("LoRA entry has no allocated FP32 master", entry.name); }
    if (entry.lora_is_b || entry.dims.size() != 2u) { return Status::success(); }
    constexpr size_t chunk_elements = (16u * 1024u * 1024u) / sizeof(float);
    const float bound = 1.0f / std::sqrt(static_cast<float>(entry.dims[0]));
    uint64_t rng = seed ^ (0xd1b54a32d192ed03ULL * static_cast<uint64_t>(entry_index + 1u));
    luisa::vector<float> host;
    for (size_t offset = 0u; offset < entry.master_f32.size();)
    {
        const size_t count = std::min(chunk_elements, entry.master_f32.size() - offset);
        host.resize(count);
        for (auto& value : host)
        {
            // Use the high 24 bits for a deterministic binary32 U[0,1) draw.
            const auto bits = static_cast<uint32_t>(split_mix64(rng) >> 40u);
            const float unit = static_cast<float>(bits) * (1.0f / 16777216.0f);
            value = (2.0f * unit - 1.0f) * bound;
        }
        stream << entry.master_f32.subview(offset, count).copy_from(luisa::span<const float>{host})
               << compute::synchronize();
        offset += count;
    }
    return Status::success();
}

struct Placement {
    uint32_t slab{ kNoParameterSlab };
    uint64_t offset{ 0 };
};

[[nodiscard]] Status place_elements(luisa::vector<ParameterArenaSlab>& slabs, uint64_t ParameterArenaSlab::* field, uint64_t count, uint64_t alignment, uint64_t element_bytes, uint64_t max_slab_bytes, Placement& placement)
{
    if (count == 0) { return Status::success(); }
    if (slabs.empty()) { slabs.emplace_back(); }
    uint32_t slab_index = static_cast<uint32_t>(slabs.size() - 1);
    uint64_t offset     = 0;
    if (!checked_align_up(slabs.back().*field, alignment, offset))
    {
        return invalid("parameter arena offset overflows uint64");
    }
    uint64_t end   = 0;
    uint64_t bytes = 0;
    if (!checked_add(offset, count, end) || !checked_mul(end, element_bytes, bytes))
    {
        return invalid("parameter arena slab size overflows uint64");
    }
    if (bytes > max_slab_bytes)
    {
        slabs.emplace_back();
        if (slabs.size() > UINT32_MAX) { return invalid("parameter arena has too many slabs"); }
        slab_index = static_cast<uint32_t>(slabs.size() - 1);
        offset     = 0;
        end        = count;
        if (!checked_mul(end, element_bytes, bytes) || bytes > max_slab_bytes)
        {
            return invalid("one parameter exceeds the maximum arena slab size");
        }
    }
    slabs.back().*field = end;
    placement.slab      = slab_index;
    placement.offset    = offset;
    return Status::success();
}

[[nodiscard]] uint64_t block_count(uint64_t elements) noexcept
{
    return elements / kAdamW8BitBlockElements + (elements % kAdamW8BitBlockElements != 0 ? 1u : 0u);
}

[[nodiscard]] uint64_t packed_byte_word_count(uint64_t elements) noexcept
{
    return elements / 4u + (elements % 4u != 0u ? 1u : 0u);
}

[[nodiscard]] bool dense_f32_role(QwenTensorRole role) noexcept
{
    return !qwen_role_apply_weight_decay(role);
}

template <typename T>
[[nodiscard]] Status zero_buffer(compute::Stream& stream, compute::Buffer<T>& buffer)
{
    if (!buffer) { return Status::success(); }
    constexpr size_t chunk_elements = 1u << 20;
    luisa::vector<T> zeros(std::min<size_t>(buffer.size(), chunk_elements), T{});
    for (size_t offset = 0; offset < buffer.size();)
    {
        const size_t count = std::min<size_t>(chunk_elements, buffer.size() - offset);
        // Recycle the bounded CUDA staging allocation before queuing the next
        // chunk; large arenas otherwise overflow the 64 MiB upload pool.
        stream << buffer.view(offset, count).copy_from(luisa::span<const T>{ zeros.data(), count })
               << compute::synchronize();
        offset += count;
    }
    return Status::success();
}

[[nodiscard]] Status initialize_master(compute::Stream& stream, const QwenDeviceTensor& source, QwenTensorRole role, uint64_t source_offset, compute::BufferView<float> destination, luisa::string_view parameter_name)
{
    constexpr uint64_t chunk_elements = 1u << 20;
    const uint64_t     count          = destination.size();
    if (source_offset > source.element_count || count > source.element_count - source_offset)
    {
        return invalid("source weight extent does not cover the master parameter", luisa::string{ parameter_name });
    }
    luisa::vector<float>    host_values;
    luisa::vector<uint32_t> host_packed;
    for (uint64_t offset = 0; offset < count; offset += chunk_elements)
    {
        const uint64_t current = std::min<uint64_t>(chunk_elements, count - offset);
        host_values.resize(static_cast<size_t>(current));
        if (source.storage == WeightStorage::f32_dense)
        {
            stream << source.f32.view(static_cast<size_t>(source_offset + offset), static_cast<size_t>(current))
                          .copy_to(luisa::span<float>{ host_values })
                   << compute::synchronize();
        }
        else if (source.storage == WeightStorage::bf16_packed)
        {
            const uint64_t source_element = source_offset + offset;
            if ((source_element & 1u) != 0u)
            {
                return Status::error(StatusCode::unsupported, "BF16 master initialization requires an even source element offset", luisa::string{ parameter_name });
            }
            const size_t words = static_cast<size_t>((current + 1u) / 2u);
            host_packed.resize(words);
            const auto packed = packed_view_of(source);
            stream << packed.subview(static_cast<size_t>(source_element / 2u), words)
                          .copy_to(luisa::span<uint32_t>{ host_packed })
                   << compute::synchronize();
            for (uint64_t i = 0; i < current; ++i)
            {
                const uint32_t word                 = host_packed[static_cast<size_t>(i / 2u)];
                const auto     code                 = static_cast<uint16_t>((i & 1u) == 0u ? word & 0xffffu : word >> 16u);
                host_values[static_cast<size_t>(i)] = bf16_to_f32(code);
            }
        }
        else
        {
            return Status::error(StatusCode::unsupported, "training master initialization supports only F32 and packed BF16 source weights", luisa::string{ parameter_name });
        }
        if (role == QwenTensorRole::gdn_a)
        {
            for (float& value : host_values)
            {
                if (!std::isfinite(value) || value >= 0.0f)
                {
                    return invalid("GGUF ssm_a must be finite and strictly negative", luisa::string{ parameter_name });
                }
                value = ssm_a_to_a_log(value);
            }
        }
        stream << destination.subview(static_cast<size_t>(offset), static_cast<size_t>(current))
                      .copy_from(luisa::span<const float>{ host_values })
               << compute::synchronize();
    }
    return Status::success();
}

} // namespace

[[nodiscard]] Result<VocabShardPlan> plan_vocab_shards(
    uint64_t vocab, uint64_t hidden, uint64_t max_storage_buffer_range, uint32_t min_shards
)
{
    if (vocab == 0 || hidden == 0)
    {
        return Result<VocabShardPlan>::failure(StatusCode::invalid_argument, "vocab and hidden must be non-zero");
    }
    if (max_storage_buffer_range == 0)
    {
        return Result<VocabShardPlan>::failure(StatusCode::invalid_argument, "max_storage_buffer_range must be non-zero");
    }
    uint64_t row_bytes   = 0;
    uint64_t total_bytes = 0;
    if (!checked_mul(hidden, sizeof(float), row_bytes) || !checked_mul(row_bytes, vocab, total_bytes))
    {
        return Result<VocabShardPlan>::failure(StatusCode::invalid_argument, "vocab shard byte size overflows uint64");
    }
    const uint64_t effective_limit = std::min<uint64_t>(max_storage_buffer_range, static_cast<uint64_t>(INT32_MAX));
    if (row_bytes > effective_limit)
    {
        return Result<VocabShardPlan>::failure(StatusCode::invalid_argument, "one vocabulary row exceeds maxStorageBufferRange or INT32_MAX");
    }
    const uint64_t max_rows    = effective_limit / row_bytes;
    const uint64_t needed      = vocab / max_rows + (vocab % max_rows != 0 ? 1u : 0u);
    const uint64_t automatic   = total_bytes > (1ULL << 30) ? std::min<uint64_t>(4u, vocab) : 1u;
    uint64_t       shard_count = std::max<uint64_t>(needed, std::max<uint64_t>(automatic, min_shards));
    if (shard_count > vocab)
    {
        return Result<VocabShardPlan>::failure(StatusCode::invalid_argument, "vocab shard count cannot exceed the vocabulary size");
    }
    if (shard_count > UINT32_MAX || shard_count > std::numeric_limits<size_t>::max())
    {
        return Result<VocabShardPlan>::failure(StatusCode::out_of_memory, "vocab shard count is not representable");
    }

    VocabShardPlan plan;
    plan.vocab                    = vocab;
    plan.hidden                   = hidden;
    plan.max_storage_buffer_range = max_storage_buffer_range;
    plan.shards.reserve(static_cast<size_t>(shard_count));
    const uint64_t base         = vocab / shard_count;
    const uint64_t remainder    = vocab % shard_count;
    uint64_t       vocab_offset = 0;
    for (uint64_t i = 0; i < shard_count; ++i)
    {
        const uint64_t count = base + (i < remainder ? 1u : 0u);
        VocabShardSpec shard;
        shard.vocab_offset = vocab_offset;
        shard.vocab_count  = count;
        shard.hidden       = hidden;
        if (!checked_mul(vocab_offset, hidden, shard.elem_offset) ||
            !checked_mul(count, hidden, shard.elem_count) ||
            !checked_mul(shard.elem_count, sizeof(float), shard.fp32_bytes))
        {
            return Result<VocabShardPlan>::failure(StatusCode::invalid_argument, "vocab shard offset overflows uint64");
        }
        if (shard.fp32_bytes > effective_limit)
        {
            return Result<VocabShardPlan>::failure(StatusCode::internal_error, "internal vocab shard bound violation");
        }
        plan.shards.emplace_back(shard);
        vocab_offset += count;
    }
    return Result<VocabShardPlan>::success(std::move(plan));
}

[[nodiscard]] Result<luisa::vector<uint64_t>> qwen_training_tensor_dims(
    const Qwen35Geometry& g, QwenTensorRole role
)
{
    using R = QwenTensorRole;
    luisa::vector<uint64_t> dims;
    switch (role)
    {
    case R::token_embd:
        dims = { g.hidden, g.vocab };
        break;
    case R::output_norm:
    case R::attn_norm:
    case R::post_attention_norm:
        dims = { g.hidden };
        break;
    case R::ffn_gate:
    case R::ffn_up:
        dims = { g.hidden, g.ffn };
        break;
    case R::ffn_down:
        dims = { g.ffn, g.hidden };
        break;
    case R::attn_q:
        dims = { g.hidden, g.q_proj_n };
        break;
    case R::attn_k:
    case R::attn_v:
        dims = { g.hidden, g.kv_proj_n };
        break;
    case R::attn_output:
        dims = { g.o_proj_k, g.hidden };
        break;
    case R::attn_q_norm:
    case R::attn_k_norm:
        dims = { g.head_dim };
        break;
    case R::gdn_qkv:
        dims = { g.hidden, g.gdn_qkv_n };
        break;
    case R::gdn_gate:
        dims = { g.hidden, g.gdn_z_n };
        break;
    case R::gdn_alpha:
    case R::gdn_beta:
        dims = { g.hidden, g.gdn_gate_n };
        break;
    case R::gdn_out:
        dims = { g.gdn_out_k, g.hidden };
        break;
    case R::gdn_conv1d:
        dims = { g.conv_kernel, g.gdn_qkv_n };
        break;
    case R::gdn_a:
    case R::gdn_dt_bias:
        dims = { g.gdn_v_heads };
        break;
    case R::gdn_norm:
        dims = { g.gdn_head_dim };
        break;
    default:
        return Result<luisa::vector<uint64_t>>::failure(StatusCode::invalid_argument, "unknown Qwen tensor role");
    }
    uint64_t elements = 0;
    if (!checked_element_count(luisa::span<const uint64_t>{ dims }, elements))
    {
        return Result<luisa::vector<uint64_t>>::failure(StatusCode::invalid_argument, "Qwen tensor dimensions overflow uint64");
    }
    return Result<luisa::vector<uint64_t>>::success(std::move(dims));
}

[[nodiscard]] luisa::string qwen_hf_param_name(QwenTensorRole role, uint64_t layer)
{
    using R = QwenTensorRole;
    if (role == R::token_embd) { return "model.embed_tokens.weight"; }
    if (role == R::output_norm) { return "model.norm.weight"; }
    if (layer == UINT64_MAX) { return {}; }
    const auto prefix = luisa::string{ "model.layers." } + luisa::string{ std::to_string(layer) } + ".";
    switch (role)
    {
    case R::attn_norm:
        return prefix + "input_layernorm.weight";
    case R::post_attention_norm:
        return prefix + "post_attention_layernorm.weight";
    case R::ffn_gate:
        return prefix + "mlp.gate_proj.weight";
    case R::ffn_up:
        return prefix + "mlp.up_proj.weight";
    case R::ffn_down:
        return prefix + "mlp.down_proj.weight";
    case R::attn_q:
        return prefix + "self_attn.q_proj.weight";
    case R::attn_k:
        return prefix + "self_attn.k_proj.weight";
    case R::attn_v:
        return prefix + "self_attn.v_proj.weight";
    case R::attn_output:
        return prefix + "self_attn.o_proj.weight";
    case R::attn_q_norm:
        return prefix + "self_attn.q_norm.weight";
    case R::attn_k_norm:
        return prefix + "self_attn.k_norm.weight";
    case R::gdn_qkv:
        return prefix + "linear_attn.in_proj_qkv.weight";
    case R::gdn_gate:
        return prefix + "linear_attn.in_proj_z.weight";
    case R::gdn_alpha:
        return prefix + "linear_attn.in_proj_a.weight";
    case R::gdn_beta:
        return prefix + "linear_attn.in_proj_b.weight";
    case R::gdn_out:
        return prefix + "linear_attn.out_proj.weight";
    case R::gdn_conv1d:
        return prefix + "linear_attn.conv1d.weight";
    case R::gdn_a:
        return prefix + "linear_attn.A_log";
    case R::gdn_dt_bias:
        return prefix + "linear_attn.dt_bias";
    case R::gdn_norm:
        return prefix + "linear_attn.norm.weight";
    default:
        return {};
    }
}

[[nodiscard]] bool qwen_role_apply_weight_decay(QwenTensorRole role) noexcept
{
    using R = QwenTensorRole;
    switch (role)
    {
    case R::output_norm:
    case R::attn_norm:
    case R::post_attention_norm:
    case R::attn_q_norm:
    case R::attn_k_norm:
    case R::gdn_norm:
    case R::gdn_conv1d:
    case R::gdn_a:
    case R::gdn_dt_bias:
        return false;
    default:
        return true;
    }
}

[[nodiscard]] float ssm_a_to_a_log(float value) noexcept { return std::log(-value); }
[[nodiscard]] float a_log_to_ssm_a(float value) noexcept { return -std::exp(value); }

[[nodiscard]] Result<luisa::vector<ParamEntry>> build_parameter_inventory(const Qwen35Geometry& geom)
{
    if (auto status = validate_geometry(geom); !status.ok())
    {
        return Result<luisa::vector<ParamEntry>>::failure(std::move(status));
    }
    luisa::vector<ParamEntry> entries;
    entries.reserve(static_cast<size_t>(2 + geom.layers * 14));
    if (auto status = append_role(entries, geom, QwenTensorRole::token_embd, UINT64_MAX); !status.ok())
    {
        return Result<luisa::vector<ParamEntry>>::failure(std::move(status));
    }
    if (auto status = append_role(entries, geom, QwenTensorRole::output_norm, UINT64_MAX); !status.ok())
    {
        return Result<luisa::vector<ParamEntry>>::failure(std::move(status));
    }
    constexpr QwenTensorRole shared[] = {
        QwenTensorRole::attn_norm, QwenTensorRole::post_attention_norm,
        QwenTensorRole::ffn_gate, QwenTensorRole::ffn_up, QwenTensorRole::ffn_down
    };
    constexpr QwenTensorRole attention[] = {
        QwenTensorRole::attn_q, QwenTensorRole::attn_k, QwenTensorRole::attn_v,
        QwenTensorRole::attn_output, QwenTensorRole::attn_q_norm, QwenTensorRole::attn_k_norm
    };
    constexpr QwenTensorRole gdn[] = {
        QwenTensorRole::gdn_qkv, QwenTensorRole::gdn_gate, QwenTensorRole::gdn_alpha,
        QwenTensorRole::gdn_beta, QwenTensorRole::gdn_out, QwenTensorRole::gdn_conv1d,
        QwenTensorRole::gdn_a, QwenTensorRole::gdn_dt_bias, QwenTensorRole::gdn_norm
    };
    for (uint64_t layer = 0; layer < geom.layers; ++layer)
    {
        for (const auto role : shared)
        {
            if (auto status = append_role(entries, geom, role, layer); !status.ok())
            {
                return Result<luisa::vector<ParamEntry>>::failure(std::move(status));
            }
        }
        if (is_full_attention_layer(geom, layer))
        {
            for (const auto role : attention)
            {
                if (auto status = append_role(entries, geom, role, layer); !status.ok())
                {
                    return Result<luisa::vector<ParamEntry>>::failure(std::move(status));
                }
            }
        }
        else
        {
            for (const auto role : gdn)
            {
                if (auto status = append_role(entries, geom, role, layer); !status.ok())
                {
                    return Result<luisa::vector<ParamEntry>>::failure(std::move(status));
                }
            }
        }
    }
    return Result<luisa::vector<ParamEntry>>::success(std::move(entries));
}

[[nodiscard]] Result<ParameterArenaPlan> plan_parameter_arena(
    luisa::span<const ParamEntry> entries, const TrainingConfig& cfg,
    uint64_t max_storage_buffer_range, uint64_t max_slab_bytes
)
{
    if (auto status = cfg.validate(); !status.ok()) { return Result<ParameterArenaPlan>::failure(std::move(status)); }
    if (max_slab_bytes < kParameterAlignmentElements * sizeof(float))
    {
        return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "max_slab_bytes is too small for aligned FP32 parameters");
    }
    if (entries.empty())
    {
        return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "parameter inventory must not be empty");
    }
    const ParamEntry* embedding = nullptr;
    for (const auto& entry : entries)
    {
        uint64_t dimension_elements = 0;
        if (entry.element_count == 0 || !checked_element_count(luisa::span<const uint64_t>{ entry.dims }, dimension_elements) ||
            dimension_elements != entry.element_count)
        {
            return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "parameter dimensions do not match element_count", entry.name);
        }
        if (entry.role == QwenTensorRole::token_embd)
        {
            if (embedding != nullptr)
            {
                return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "tied token_embd must be registered exactly once");
            }
            embedding = &entry;
        }
    }
    if (embedding == nullptr)
    {
        return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "parameter inventory has no token_embd");
    }
    if (embedding->dims.size() != 2)
    {
        return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "token_embd must have [hidden, vocab] dimensions");
    }

    ParameterArenaPlan plan;
    auto vocab_result = plan_vocab_shards(embedding->dims[1], embedding->dims[0], max_storage_buffer_range);
    if (!vocab_result.ok()) { return Result<ParameterArenaPlan>::failure(std::move(vocab_result.status)); }
    plan.vocab = std::move(*vocab_result.value);
    plan.entries.resize(entries.size());
    const bool opt_adam = cfg.optimizer_kind == OptimizerKind::adamw || cfg.optimizer_kind == OptimizerKind::adamw_8bit;
    const bool opt_8bit = cfg.optimizer_kind == OptimizerKind::adamw_8bit || (cfg.optimizer_kind == OptimizerKind::adamw && cfg.adamw.blockwise_8bit);
    const bool opt_sgd_momentum = cfg.optimizer_kind == OptimizerKind::sgd && cfg.sgd.momentum != 0.0f;
    const bool lora_mode = cfg.lora.enabled;

    struct GroupKey {
        bool trainable;
        bool weight_decay;
        bool bf16;
        bool a_log;
        [[nodiscard]] bool operator==(const GroupKey&) const noexcept = default;
    };
    luisa::vector<GroupKey> groups;
    auto append_slab = [&](GroupKey key) -> uint32_t {
        ParameterArenaSlab slab;
        slab.trainable = key.trainable;
        slab.apply_weight_decay = key.weight_decay;
        slab.is_bf16_compute = key.bf16;
        slab.is_a_log_slab = key.a_log;
        plan.slabs.emplace_back(slab);
        groups.emplace_back(key);
        return static_cast<uint32_t>(plan.slabs.size() - 1u);
    };

    for (size_t i = 0; i < entries.size(); ++i)
    {
        const auto& entry = entries[i];
        auto& layout = plan.entries[i];
        layout.parameter_index = i;
        layout.elem_count = entry.element_count;
        uint64_t bytes = 0;
        const bool allocate_master = !lora_mode || entry.requires_grad || entry.is_a_log_param;
        if (!scale_u64(entry.element_count, sizeof(float), bytes) ||
            !add_u64(plan.total_parameter_elements, entry.element_count, plan.total_parameter_elements) ||
            (allocate_master && !add_u64(plan.master_fp32_bytes, bytes, plan.master_fp32_bytes)))
        {
            return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "parameter memory total overflows uint64", entry.name);
        }
        if (entry.requires_grad &&
            (!add_u64(plan.trainable_parameter_elements, entry.element_count, plan.trainable_parameter_elements) ||
             !add_u64(plan.grad_fp32_bytes, bytes, plan.grad_fp32_bytes)))
        {
            return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "trainable memory total overflows uint64", entry.name);
        }
        // Non-LoRA accounting is intentionally unchanged. In LoRA mode base
        // compute views are borrowed and LoRA FP32 compute aliases its master,
        // so neither is a second arena allocation.
        if (!lora_mode)
        {
            if (cfg.precision.compute == ComputePrecision::bf16 && qwen_role_apply_weight_decay(entry.role))
            {
                uint64_t compute_bytes = 0;
                if (!scale_u64(entry.element_count, sizeof(uint16_t), compute_bytes) ||
                    !add_u64(plan.bf16_compute_bytes, compute_bytes, plan.bf16_compute_bytes))
                {
                    return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "BF16 memory total overflows uint64");
                }
            }
            else if (!add_u64(plan.fp32_compute_bytes, bytes, plan.fp32_compute_bytes))
            {
                return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "FP32 compute memory total overflows uint64");
            }
        }
        if (entry.role == QwenTensorRole::token_embd || (lora_mode && !allocate_master)) { continue; }

        const GroupKey key{entry.requires_grad, entry.apply_weight_decay,
                           !lora_mode && cfg.precision.compute == ComputePrecision::bf16 && qwen_role_apply_weight_decay(entry.role),
                           entry.is_a_log_param};
        uint32_t slab_index = kNoParameterSlab;
        for (size_t n = groups.size(); n > 0u; --n)
        {
            if (groups[n - 1u] == key) { slab_index = static_cast<uint32_t>(n - 1u); break; }
        }
        if (slab_index == kNoParameterSlab) { slab_index = append_slab(key); }
        auto* slab = &plan.slabs[slab_index];
        uint64_t offset = 0;
        const uint64_t alignment = entry.requires_grad ? kAdamW8BitBlockElements : kParameterAlignmentElements;
        if (!checked_align_up(slab->master_elements, alignment, offset))
        {
            return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "parameter arena offset overflows uint64", entry.name);
        }
        uint64_t end = 0;
        if (!checked_add(offset, entry.element_count, end))
        {
            return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "parameter arena extent overflows uint64", entry.name);
        }
        if (entry.requires_grad && !checked_align_up(end, kAdamW8BitBlockElements, end))
        {
            return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "parameter arena padding overflows uint64", entry.name);
        }
        uint64_t slab_bytes = 0;
        bool fits = scale_u64(end, sizeof(float), slab_bytes) && slab_bytes <= max_slab_bytes;
        if (!fits && slab->master_elements != 0u)
        {
            slab_index = append_slab(key);
            slab = &plan.slabs[slab_index];
            offset = 0u;
            end = entry.element_count;
            if (entry.requires_grad && !checked_align_up(end, kAdamW8BitBlockElements, end))
            {
                return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "parameter arena padding overflows uint64", entry.name);
            }
            fits = scale_u64(end, sizeof(float), slab_bytes) && slab_bytes <= max_slab_bytes;
        }
        if (!fits)
        {
            return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument,
                                                       "one padded non-embedding parameter exceeds max_slab_bytes", entry.name);
        }
        layout.slab_index = slab_index;
        layout.elem_offset = offset;
        slab->master_elements = end;
        if (!entry.requires_grad) { continue; }

        layout.grad_slab_index = slab_index;
        layout.grad_elem_offset = offset;
        slab->grad_elements = end;
        if (key.bf16) { slab->compute_bf16_words = end / 2u; }
        if (key.a_log) { slab->compute_f32_elements = end; }
        if (opt_adam || opt_sgd_momentum)
        {
            layout.opt_m1_slab_index = slab_index;
            layout.opt_m1_elem_offset = opt_8bit ? offset / 4u : offset;
            slab->opt_m1_elements = opt_8bit ? end / 4u : end;
        }
        if (opt_adam)
        {
            layout.opt_m2_slab_index = slab_index;
            layout.opt_m2_elem_offset = opt_8bit ? offset / 4u : offset;
            slab->opt_m2_elements = opt_8bit ? end / 4u : end;
        }
        if (opt_8bit)
        {
            layout.opt_m1_scale_slab_index = slab_index;
            layout.opt_m2_scale_slab_index = slab_index;
            layout.opt_m1_scale_offset = offset / kAdamW8BitBlockElements;
            layout.opt_m2_scale_offset = offset / kAdamW8BitBlockElements;
            slab->opt_m1_scale_elements = end / kAdamW8BitBlockElements;
            slab->opt_m2_scale_elements = end / kAdamW8BitBlockElements;
            uint64_t code_bytes = 0;
            uint64_t scale_bytes = 0;
            if (!scale_u64(entry.element_count, 2, code_bytes) ||
                !scale_u64(block_count(entry.element_count), 2 * sizeof(float), scale_bytes) ||
                !add_u64(plan.optimizer_8bit_bytes, code_bytes, plan.optimizer_8bit_bytes) ||
                !add_u64(plan.optimizer_scale_fp32_bytes, scale_bytes, plan.optimizer_scale_fp32_bytes))
            {
                return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "8-bit optimizer memory total overflows uint64");
            }
        }
        else
        {
            const uint64_t states = opt_adam ? 2u : (opt_sgd_momentum ? 1u : 0u);
            uint64_t optimizer_bytes = 0;
            if (!scale_u64(entry.element_count, states * sizeof(float), optimizer_bytes) ||
                !add_u64(plan.optimizer_fp32_bytes, optimizer_bytes, plan.optimizer_fp32_bytes))
            {
                return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "optimizer memory total overflows uint64");
            }
        }
    }

    if (embedding->requires_grad)
    {
        uint64_t code_bytes = 0;
        uint64_t scale_bytes = 0;
        uint64_t optimizer_bytes = 0;
        if (opt_8bit)
        {
            if (!scale_u64(embedding->element_count, 2, code_bytes))
            {
                return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "8-bit embedding optimizer size overflows uint64");
            }
            for (const auto& shard : plan.vocab.shards)
            {
                uint64_t one = 0;
                if (!scale_u64(block_count(shard.elem_count), 2 * sizeof(float), one) ||
                    !add_u64(scale_bytes, one, scale_bytes))
                {
                    return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "8-bit embedding scale size overflows uint64");
                }
            }
            if (!add_u64(plan.optimizer_8bit_bytes, code_bytes, plan.optimizer_8bit_bytes) ||
                !add_u64(plan.optimizer_scale_fp32_bytes, scale_bytes, plan.optimizer_scale_fp32_bytes))
            {
                return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "8-bit embedding optimizer total overflows uint64");
            }
        }
        else
        {
            const uint64_t states = opt_adam ? 2u : (opt_sgd_momentum ? 1u : 0u);
            if (!scale_u64(embedding->element_count, states * sizeof(float), optimizer_bytes) ||
                !add_u64(plan.optimizer_fp32_bytes, optimizer_bytes, plan.optimizer_fp32_bytes))
            {
                return Result<ParameterArenaPlan>::failure(StatusCode::invalid_argument, "embedding optimizer memory total overflows uint64");
            }
        }
    }
    return Result<ParameterArenaPlan>::success(std::move(plan));
}

[[nodiscard]] Result<ParameterRegistry> ParameterRegistry::build_plan(
    const Qwen35Geometry& geom, const TrainingConfig& cfg, uint64_t max_storage_buffer_range
)
{
    if (auto status = cfg.validate(); !status.ok()) { return Result<ParameterRegistry>::failure(std::move(status)); }
    auto inventory = build_parameter_inventory(geom);
    if (!inventory.ok()) { return Result<ParameterRegistry>::failure(std::move(inventory.status)); }
    ParameterRegistry registry;
    registry._geometry                 = geom;
    registry._config                   = cfg;
    registry._max_storage_buffer_range = max_storage_buffer_range;
    registry._entries                  = std::move(*inventory.value);
    if (cfg.lora.enabled)
    {
        const auto base_count = registry._entries.size();
        registry._entries.reserve(base_count * 3u);
        for (size_t i = 0u; i < base_count; ++i) { registry._entries[i].requires_grad = false; }
        for (size_t i = 0u; i < base_count; ++i)
        {
            const auto& base = registry._entries[i];
            const auto bit = lora_target_bit(base.role);
            if (bit != 0u && (cfg.lora.target_mask & bit) != 0u)
            {
                if (auto status = append_lora_pair(registry._entries, base, cfg.lora.rank); !status.ok())
                {
                    return Result<ParameterRegistry>::failure(std::move(status));
                }
            }
        }
    }
    auto plan                          = plan_parameter_arena(registry._entries, cfg, max_storage_buffer_range);
    if (!plan.ok()) { return Result<ParameterRegistry>::failure(std::move(plan.status)); }
    registry._plan = std::move(*plan.value);
    return Result<ParameterRegistry>::success(std::move(registry));
}

[[nodiscard]] Status ParameterRegistry::_replan()
{
    auto plan = plan_parameter_arena(_entries, _config, _max_storage_buffer_range);
    if (!plan.ok()) { return std::move(plan.status); }
    _plan = std::move(*plan.value);
    return Status::success();
}

[[nodiscard]] Status ParameterRegistry::set_requires_grad(luisa::string_view name, bool requires_grad)
{
    if (_allocation_failed) { return invalid("parameter registry is fail-closed after an allocation failure"); }
    auto* entry = find(name);
    if (entry == nullptr) { return Status::error(StatusCode::not_found, "training parameter not found", luisa::string{ name }); }
    return set_requires_grad(entry->role, entry->layer, requires_grad);
}

[[nodiscard]] Status ParameterRegistry::set_requires_grad(QwenTensorRole role, uint64_t layer, bool requires_grad)
{
    if (_allocation_failed) { return invalid("parameter registry is fail-closed after an allocation failure"); }
    bool found = false;
    bool changed = false;
    for (auto& entry : _entries)
    {
        if (entry.role == role && entry.layer == layer)
        {
            if (_allocated && requires_grad && !entry.requires_grad)
            {
                const bool has_storage = entry.role == QwenTensorRole::token_embd
                                             ? !entry.shards.empty() && entry.shards.front().grad
                                             : static_cast<bool>(entry.grad);
                if (!has_storage)
                {
                    return invalid("cannot unfreeze a parameter whose gradient/optimizer storage was not allocated");
                }
            }
            changed |= entry.requires_grad != requires_grad;
            entry.requires_grad = requires_grad;
            found               = true;
        }
    }
    if (!found) { return Status::error(StatusCode::not_found, "training parameter role/layer not found"); }
    // Freezing after allocation is a dispatch mask: retained storage keeps the
    // arena views stable and lets a later unfreeze resume without reallocating.
    if (changed) { ++_requires_grad_epoch; }
    return _allocated ? Status::success() : _replan();
}

[[nodiscard]] Status ParameterRegistry::freeze_all()
{
    if (_allocation_failed) { return invalid("parameter registry is fail-closed after an allocation failure"); }
    bool changed = false;
    for (auto& entry : _entries)
    {
        changed |= entry.requires_grad;
        entry.requires_grad = false;
    }
    if (changed) { ++_requires_grad_epoch; }
    return _allocated ? Status::success() : _replan();
}

[[nodiscard]] Status ParameterRegistry::unfreeze_layer(uint64_t layer)
{
    if (_allocation_failed) { return invalid("parameter registry is fail-closed after an allocation failure"); }
    bool found = false;
    bool changed = false;
    for (auto& entry : _entries)
    {
        if (entry.layer == layer)
        {
            if (_allocated && !entry.requires_grad && !entry.grad)
            {
                return invalid("cannot unfreeze a layer whose gradient/optimizer storage was not allocated");
            }
            changed |= !entry.requires_grad;
            entry.requires_grad = true;
            found               = true;
        }
    }
    if (!found) { return Status::error(StatusCode::not_found, "decoder layer not found"); }
    if (changed) { ++_requires_grad_epoch; }
    return _allocated ? Status::success() : _replan();
}

[[nodiscard]] bool ParameterRegistry::slab_all_trainable(size_t slab_index) const noexcept
{
    if (!_allocated || slab_index >= _plan.slabs.size() || !_plan.slabs[slab_index].trainable) { return false; }
    for (size_t i = 0; i < _entries.size(); ++i)
    {
        if (_plan.entries[i].slab_index == slab_index && !_entries[i].requires_grad) { return false; }
    }
    return true;
}

[[nodiscard]] const ParamEntry* ParameterRegistry::find(luisa::string_view name) const noexcept
{
    for (const auto& entry : _entries)
    {
        if (entry.name == name || entry.hf_name == name) { return &entry; }
    }
    return nullptr;
}

[[nodiscard]] ParamEntry* ParameterRegistry::find(luisa::string_view name) noexcept
{
    for (auto& entry : _entries)
    {
        if (entry.name == name || entry.hf_name == name) { return &entry; }
    }
    return nullptr;
}

[[nodiscard]] ParamEntry* ParameterRegistry::lora_a(QwenTensorRole role, uint64_t layer) noexcept
{
    for (auto& entry : _entries)
    {
        if (entry.is_lora_param && !entry.lora_is_b && entry.role == role && entry.layer == layer) { return &entry; }
    }
    return nullptr;
}

[[nodiscard]] ParamEntry* ParameterRegistry::lora_b(QwenTensorRole role, uint64_t layer) noexcept
{
    for (auto& entry : _entries)
    {
        if (entry.is_lora_param && entry.lora_is_b && entry.role == role && entry.layer == layer) { return &entry; }
    }
    return nullptr;
}

[[nodiscard]] Status ParameterRegistry::allocate_device(compute::Device& device, compute::Stream& stream, const QwenDeviceWeights& weights)
{
    if (auto status = check_training_enabled(); !status.ok()) { return status; }
    if (_allocated) { return invalid("parameter registry device storage is already allocated"); }
    if (_allocation_failed) { return invalid("parameter registry is fail-closed after an earlier allocation failure"); }
    const bool opt_8bit         = _uses_8bit_optimizer(_config);
    const bool opt_adam         = _config.optimizer_kind == OptimizerKind::adamw || _config.optimizer_kind == OptimizerKind::adamw_8bit;
    const bool opt_sgd_momentum = _config.optimizer_kind == OptimizerKind::sgd && _config.sgd.momentum != 0.0f;

    // Validate the complete borrowed-weight contract before making any device
    // allocation. Quantized base weights are accepted only as frozen LoRA bases.
    for (const auto& entry : _entries)
    {
        if (entry.is_lora_param)
        {
            if (!_config.lora.enabled || entry.dims.size() != 2u ||
                (entry.lora_is_b ? entry.dims[0] : entry.dims[1]) != _config.lora.rank)
            {
                return invalid("LoRA adapter shape does not match TrainingConfig", entry.name);
            }
            continue;
        }
        const auto* source = weights.find(entry.role, entry.layer);
        if (source == nullptr) { return Status::error(StatusCode::not_found, "borrowed source weight not found", entry.name); }
        if (source->element_count != entry.element_count || source->dims.size() != entry.dims.size() ||
            !std::equal(source->dims.begin(), source->dims.end(), entry.dims.begin()))
        {
            return invalid("borrowed source weight shape differs from the training inventory", entry.name);
        }
        if (source->storage == WeightStorage::f32_dense)
        {
            if (!source->f32 || source->f32.size() < entry.element_count) { return invalid("borrowed F32 source buffer is too small", entry.name); }
        }
        else if (source->storage == WeightStorage::bf16_packed)
        {
            if (_config.precision.compute != ComputePrecision::bf16 || dense_f32_role(entry.role))
            {
                return Status::error(StatusCode::unsupported, "BF16 source is incompatible with this parameter or compute precision", entry.name);
            }
            if (packed_element_count(*source) < (entry.element_count + 1u) / 2u) { return invalid("borrowed BF16 source buffer is too small", entry.name); }
        }
        else if (_config.lora.enabled && !entry.requires_grad && entry.dims.size() == 2u &&
                 (source->storage == WeightStorage::q8_0_packed || source->storage == WeightStorage::fp8_packed))
        {
            const bool q8 = source->storage == WeightStorage::q8_0_packed;
            const auto k = entry.dims[0];
            const auto n = entry.dims[1];
            const uint32_t group = source->group == 0u ? (q8 ? 32u : 64u) : source->group;
            if (group != (q8 ? 32u : 64u) || (q8 && k % 32u != 0u) || k % 4u != 0u)
            {
                return Status::error(StatusCode::unsupported, "quantized LoRA base has an incompatible K/group layout", entry.name);
            }
            const auto expected_gpr = q8 ? k / 32u : (k + 63u) / 64u;
            const auto gpr = source->groups_per_row == 0u ? expected_gpr : source->groups_per_row;
            if (gpr != expected_gpr || packed_element_count(*source) < (entry.element_count + 3u) / 4u ||
                scales_view_of(*source).size() < n * gpr)
            {
                return invalid("borrowed quantized source buffer/scale extent is too small", entry.name);
            }
        }
        else
        {
            return Status::error(StatusCode::unsupported, "training supports only F32/BF16 weights, or frozen Q8_0/FP8 LoRA bases", entry.name);
        }
    }

    _device_slabs.clear();
    _device_shards.clear();
    _device_slabs.reserve(_plan.slabs.size());
    for (const auto& slab : _plan.slabs)
    {
        ParameterDeviceSlab device_slab;
        if (slab.master_elements != 0) { device_slab.master_f32 = device.create_buffer<float>(slab.master_elements); }
        if (slab.compute_bf16_words != 0) { device_slab.compute_bf16 = device.create_buffer<uint32_t>(slab.compute_bf16_words); }
        if (slab.compute_f32_elements != 0) { device_slab.compute_f32 = device.create_buffer<float>(slab.compute_f32_elements); }
        if (slab.grad_elements != 0) { device_slab.grad = device.create_buffer<float>(slab.grad_elements); }
        if (slab.opt_m1_elements != 0)
        {
            if (opt_8bit) { device_slab.opt_m1_u8 = device.create_buffer<uint32_t>(slab.opt_m1_elements); }
            else
            {
                device_slab.opt_m1 = device.create_buffer<float>(slab.opt_m1_elements);
            }
        }
        if (slab.opt_m2_elements != 0)
        {
            if (opt_8bit) { device_slab.opt_m2_u8 = device.create_buffer<uint32_t>(slab.opt_m2_elements); }
            else
            {
                device_slab.opt_m2 = device.create_buffer<float>(slab.opt_m2_elements);
            }
        }
        if (slab.opt_m1_scale_elements != 0) { device_slab.opt_m1_scales = device.create_buffer<float>(slab.opt_m1_scale_elements); }
        if (slab.opt_m2_scale_elements != 0) { device_slab.opt_m2_scales = device.create_buffer<float>(slab.opt_m2_scale_elements); }
        _device_slabs.emplace_back(std::move(device_slab));
    }
    const ParamEntry* embedding = nullptr;
    for (const auto& entry : _entries)
    {
        if (entry.role == QwenTensorRole::token_embd) { embedding = &entry; }
    }
    _device_shards.reserve(_plan.vocab.shards.size());
    for (const auto& spec : _plan.vocab.shards)
    {
        ParameterDeviceShard shard;
        if (!_config.lora.enabled || (embedding != nullptr && embedding->requires_grad))
        {
            shard.master_f32 = device.create_buffer<float>(spec.elem_count);
        }
        if (embedding != nullptr && embedding->requires_grad)
        {
            shard.grad = device.create_buffer<float>(spec.elem_count);
            if (opt_adam || opt_sgd_momentum)
            {
                if (opt_8bit) { shard.opt_m1_u8 = device.create_buffer<uint32_t>(packed_byte_word_count(spec.elem_count)); }
                else
                {
                    shard.opt_m1 = device.create_buffer<float>(spec.elem_count);
                }
            }
            if (opt_adam)
            {
                if (opt_8bit) { shard.opt_m2_u8 = device.create_buffer<uint32_t>(packed_byte_word_count(spec.elem_count)); }
                else
                {
                    shard.opt_m2 = device.create_buffer<float>(spec.elem_count);
                }
            }
            if (opt_8bit)
            {
                shard.opt_m1_scales = device.create_buffer<float>(block_count(spec.elem_count));
                shard.opt_m2_scales = device.create_buffer<float>(block_count(spec.elem_count));
            }
        }
        _device_shards.emplace_back(std::move(shard));
    }

    _borrowed_weight_bytes = 0u;
    for (size_t i = 0; i < _entries.size(); ++i)
    {
        auto&       entry       = _entries[i];
        const auto& layout      = _plan.entries[i];
        const QwenDeviceTensor* source = nullptr;
        if (entry.is_lora_param)
        {
            entry.compute_w.storage = WeightStorage::f32_dense;
        }
        else
        {
            source = weights.find(entry.role, entry.layer);
            if (source->storage == WeightStorage::f32_dense) {
                _borrowed_weight_bytes += source->f32.size() * sizeof(float);
            } else {
                _borrowed_weight_bytes += packed_view_of(*source).size() * sizeof(uint32_t);
                _borrowed_weight_bytes += scales_view_of(*source).size() * sizeof(float);
            }
            entry.compute_w.storage = source->storage;
            if (source->storage == WeightStorage::f32_dense)
            {
                entry.compute_w.f32 = source->f32.view(0, static_cast<size_t>(entry.element_count));
            }
            else
            {
                entry.compute_w.packed = packed_view_of(*source);
                entry.compute_w.scales = scales_view_of(*source);
                entry.compute_w.group = source->group == 0u
                    ? (source->storage == WeightStorage::q8_0_packed ? 32u :
                       source->storage == WeightStorage::fp8_packed ? 64u : 0u)
                    : source->group;
            }
        }
        if (entry.role == QwenTensorRole::token_embd)
        {
            entry.shards.clear();
            entry.shards.reserve(_device_shards.size());
            for (size_t shard_index = 0; shard_index < _device_shards.size(); ++shard_index)
            {
                auto&      device_shard = _device_shards[shard_index];
                ParamShard shard;
                shard.spec       = _plan.vocab.shards[shard_index];
                if (device_shard.master_f32) { shard.master_f32 = device_shard.master_f32.view(); }
                if (device_shard.grad) { shard.grad = device_shard.grad.view(); }
                if (device_shard.opt_m1) { shard.opt_m1 = device_shard.opt_m1.view(); }
                if (device_shard.opt_m2) { shard.opt_m2 = device_shard.opt_m2.view(); }
                if (device_shard.opt_m1_u8) { shard.opt_m1_u8 = device_shard.opt_m1_u8.view(); }
                if (device_shard.opt_m2_u8) { shard.opt_m2_u8 = device_shard.opt_m2_u8.view(); }
                if (device_shard.opt_m1_scales) { shard.opt_m1_scales = device_shard.opt_m1_scales.view(); }
                if (device_shard.opt_m2_scales) { shard.opt_m2_scales = device_shard.opt_m2_scales.view(); }
                entry.shards.emplace_back(std::move(shard));
            }
            continue;
        }
        if (layout.slab_index == kNoParameterSlab) { continue; }
        auto& master_slab = _device_slabs[layout.slab_index];
        entry.master_f32  = master_slab.master_f32.view(static_cast<size_t>(layout.elem_offset), static_cast<size_t>(entry.element_count));
        if (entry.requires_grad)
        {
            if (entry.is_lora_param)
            {
                entry.compute_w.f32 = entry.master_f32;
            }
            else if (source->storage == WeightStorage::bf16_packed)
            {
                entry.compute_w.packed = master_slab.compute_bf16.view(static_cast<size_t>(layout.elem_offset / 2u),
                                                                       static_cast<size_t>((entry.element_count + 1u) / 2u));
            }
            else if (entry.is_a_log_param)
            {
                entry.compute_w.f32 = master_slab.compute_f32.view(static_cast<size_t>(layout.elem_offset),
                                                                   static_cast<size_t>(entry.element_count));
            }
            else
            {
                entry.compute_w.f32 = entry.master_f32;
            }
        }
        if (entry.requires_grad)
        {
            entry.grad = _device_slabs[layout.grad_slab_index].grad.view(static_cast<size_t>(layout.grad_elem_offset), static_cast<size_t>(entry.element_count));
            if (layout.opt_m1_slab_index != kNoParameterSlab)
            {
                auto& slab = _device_slabs[layout.opt_m1_slab_index];
                if (opt_8bit)
                {
                    entry.opt_m1_u8     = slab.opt_m1_u8.view(static_cast<size_t>(layout.opt_m1_elem_offset), static_cast<size_t>(packed_byte_word_count(entry.element_count)));
                    entry.opt_m1_scales = _device_slabs[layout.opt_m1_scale_slab_index].opt_m1_scales.view(static_cast<size_t>(layout.opt_m1_scale_offset), static_cast<size_t>(block_count(entry.element_count)));
                }
                else
                {
                    entry.opt_m1 = slab.opt_m1.view(static_cast<size_t>(layout.opt_m1_elem_offset), static_cast<size_t>(entry.element_count));
                }
            }
            if (layout.opt_m2_slab_index != kNoParameterSlab)
            {
                auto& slab = _device_slabs[layout.opt_m2_slab_index];
                if (opt_8bit)
                {
                    entry.opt_m2_u8     = slab.opt_m2_u8.view(static_cast<size_t>(layout.opt_m2_elem_offset), static_cast<size_t>(packed_byte_word_count(entry.element_count)));
                    entry.opt_m2_scales = _device_slabs[layout.opt_m2_scale_slab_index].opt_m2_scales.view(static_cast<size_t>(layout.opt_m2_scale_offset), static_cast<size_t>(block_count(entry.element_count)));
                }
                else
                {
                    entry.opt_m2 = slab.opt_m2.view(static_cast<size_t>(layout.opt_m2_elem_offset), static_cast<size_t>(entry.element_count));
                }
            }
        }
    }

    for (auto& slab : _device_slabs)
    {
        if (auto status = zero_buffer(stream, slab.master_f32); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, slab.compute_bf16); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, slab.compute_f32); !status.ok()) { return status; }
    }
    for (auto& shard : _device_shards)
    {
        if (auto status = zero_buffer(stream, shard.master_f32); !status.ok()) { return status; }
    }
    for (size_t entry_index = 0u; entry_index < _entries.size(); ++entry_index)
    {
        const auto& entry = _entries[entry_index];
        if (entry.is_lora_param)
        {
            if (auto status = initialize_lora(stream, entry, _config.seed, entry_index); !status.ok())
            {
                _allocation_failed = true;
                return status;
            }
            continue;
        }
        const auto* source = weights.find(entry.role, entry.layer);
        if (entry.role == QwenTensorRole::token_embd)
        {
            for (const auto& shard : entry.shards)
            {
                if (!shard.master_f32) { continue; }
                if (auto status = initialize_master(stream, *source, entry.role, shard.spec.elem_offset, shard.master_f32, entry.name); !status.ok())
                {
                    _allocation_failed = true;
                    return status;
                }
            }
        }
        else
        {
            if (entry.master_f32)
            {
                if (auto status = initialize_master(stream, *source, entry.role, 0, entry.master_f32, entry.name); !status.ok())
                {
                    _allocation_failed = true;
                    return status;
                }
            }
            if (entry.requires_grad && source->storage == WeightStorage::bf16_packed)
            {
                const auto words = static_cast<size_t>((entry.element_count + 1u) / 2u);
                stream << packed_view_of(*source).subview(0u, words).copy_to(entry.compute_w.packed);
            }
            else if (entry.requires_grad && entry.is_a_log_param)
            {
                stream << source->f32.view(0u, static_cast<size_t>(entry.element_count)).copy_to(entry.compute_w.f32);
            }
        }
    }
    for (auto& slab : _device_slabs)
    {
        if (auto status = zero_buffer(stream, slab.grad); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, slab.opt_m1); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, slab.opt_m2); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, slab.opt_m1_u8); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, slab.opt_m2_u8); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, slab.opt_m1_scales); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, slab.opt_m2_scales); !status.ok()) { return status; }
    }
    for (auto& shard : _device_shards)
    {
        if (auto status = zero_buffer(stream, shard.grad); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, shard.opt_m1); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, shard.opt_m2); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, shard.opt_m1_u8); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, shard.opt_m2_u8); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, shard.opt_m1_scales); !status.ok()) { return status; }
        if (auto status = zero_buffer(stream, shard.opt_m2_scales); !status.ok()) { return status; }
    }
    _allocated = true;
    return Status::success();
}

} // namespace luisa::qwen::train
