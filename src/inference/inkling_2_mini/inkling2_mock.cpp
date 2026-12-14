// Inkling-2-Mini -- deterministic mock checkpoints, GGUF writer and the
// procedural full-scale performance weight provider.
#include "inference/inkling_2_mini/inkling2_mock.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "inference/common/dtypes.h"

namespace luisa::inkling2
{

namespace
{

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

[[nodiscard]] Status open_file_for_write(const luisa::filesystem::path &path, std::FILE *&file) noexcept
{
    const auto text = luisa::to_string(path);
    if (text.empty())
    {
        return err(StatusCode::io_error, "cannot convert the output path", "<empty>");
    }
#ifdef _WIN32
    if (fopen_s(&file, text.c_str(), "wb") != 0)
    {
        file = nullptr;
    }
#else
    file = std::fopen(text.c_str(), "wb");
#endif
    if (file == nullptr)
    {
        return err(StatusCode::io_error, "cannot open the GGUF file for writing", text);
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Deterministic hashing (SplitMix64).
// ---------------------------------------------------------------------------
[[nodiscard]] uint64_t splitmix64(uint64_t &state) noexcept
{
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31u);
}

// Stable per-element key: (seed, role, layer, row, col) -> 64-bit state.
[[nodiscard]] uint64_t element_key(uint64_t seed, uint32_t role, uint32_t layer,
                                   uint32_t row, uint32_t col) noexcept
{
    uint64_t state = seed;
    state ^= static_cast<uint64_t>(role) * 0x9E3779B97F4A7C15ull;
    state ^= (static_cast<uint64_t>(layer) + 1u) * 0xC2B2AE3D27D4EB4Full;
    state ^= (static_cast<uint64_t>(row) + 1u) * 0x165667B19E3779F9ull;
    state ^= (static_cast<uint64_t>(col) + 1u) * 0x27D4EB2F165667C5ull;
    return state;
}

// Uniform [0, 1).
[[nodiscard]] double unit_interval(uint64_t key) noexcept
{
    return static_cast<double>(splitmix64(key) >> 11u) * (1.0 / 9007199254740992.0);
}

// Symmetric range [-a, a).
[[nodiscard]] float symmetric(uint64_t key, double amplitude) noexcept
{
    return static_cast<float>((unit_interval(key) - 0.5) * 2.0 * amplitude);
}

[[nodiscard]] double matrix_amplitude(uint32_t cols) noexcept
{
    return cols == 0u ? 0.0 : 0.25 / std::sqrt(static_cast<double>(cols));
}

// ---------------------------------------------------------------------------
// Per-role mock value generation.
// ---------------------------------------------------------------------------
[[nodiscard]] float mock_value(Inkling2TensorRole role, uint32_t layer, uint32_t row, uint32_t col,
                               uint32_t cols, const Inkling2Geometry &geometry,
                               const Inkling2MockConfig &config) noexcept
{
    const uint64_t key = element_key(config.seed, static_cast<uint32_t>(role), layer, row, col);
    switch (role)
    {
        case Inkling2TensorRole::token_embd:
        case Inkling2TensorRole::output: return symmetric(key, matrix_amplitude(cols));
        case Inkling2TensorRole::token_embd_norm:
        case Inkling2TensorRole::output_norm:
        case Inkling2TensorRole::attn_norm:
        case Inkling2TensorRole::attn_q_inp_norm:
        case Inkling2TensorRole::attn_k_inp_norm:
        case Inkling2TensorRole::attn_v_inp_norm:
        case Inkling2TensorRole::ffn_norm: return static_cast<float>(0.95 + 0.1 * unit_interval(key));
        case Inkling2TensorRole::attn_q_clip:
        case Inkling2TensorRole::attn_rel_clip: return 1.0f;
        case Inkling2TensorRole::attn_rel_bias: return symmetric(key, 0.1);
        case Inkling2TensorRole::attn_k_conv:
        case Inkling2TensorRole::attn_v_conv:
        case Inkling2TensorRole::attn_post_conv:
        case Inkling2TensorRole::ffn_post_conv: return symmetric(key, 0.2);
        case Inkling2TensorRole::output_res_query:
        case Inkling2TensorRole::attn_res_query:
        case Inkling2TensorRole::ffn_res_query:
        case Inkling2TensorRole::loop_msg_query: return symmetric(key, 0.5);
        case Inkling2TensorRole::exp_probs_b:
        {
            const uint32_t experts = geometry.moe_num_experts;
            if (col >= experts)
            {
                return 0.0f;
            }
            switch (config.router_pattern)
            {
                case Inkling2MockRouterPattern::natural: return 0.0f;
                case Inkling2MockRouterPattern::hot:
                    return col < geometry.moe_top_k ? 4.0f : 0.0f;
                case Inkling2MockRouterPattern::zipf:
                {
                    // Zipfian decay: bias = 2 - 3 * ln(1+r)/ln(1+E), so the
                    // lowest expert ids stay hot and the tail is suppressed.
                    const double ratio = std::log(1.0 + static_cast<double>(col)) /
                                         std::log(1.0 + static_cast<double>(experts));
                    return static_cast<float>(2.0 - 3.0 * ratio);
                }
                case Inkling2MockRouterPattern::cold:
                {
                    // Deterministic per-layer bias with no hot set: every expert
                    // of the layer is nearly equally likely, so a tight budget
                    // produces misses on almost every step.
                    return static_cast<float>(static_cast<int>(col % 5u) - 2) * 0.5f;
                }
            }
            return 0.0f;
        }
        default: return symmetric(key, matrix_amplitude(cols));
    }
}

[[nodiscard]] float mock_expert_value(uint32_t layer, uint32_t expert, bool gate_up,
                                      uint32_t row, uint32_t col, uint32_t cols,
                                      const Inkling2MockConfig &config) noexcept
{
    // Role slots 0x100 / 0x101 keep the expert streams disjoint from every
    // persistent role stream.
    const uint32_t role = gate_up ? 0x100u : 0x101u;
    uint64_t state = config.seed;
    state ^= static_cast<uint64_t>(role) * 0x9E3779B97F4A7C15ull;
    state ^= (static_cast<uint64_t>(layer) + 1u) * 0xC2B2AE3D27D4EB4Full;
    state ^= (static_cast<uint64_t>(expert) + 1u) * 0x165667B19E3779F9ull;
    state ^= (static_cast<uint64_t>(row) + 1u) * 0x27D4EB2F165667C5ull;
    state ^= (static_cast<uint64_t>(col) + 1u) * 0x85EBCA77C2B2AE63ull;
    return symmetric(state, matrix_amplitude(cols));
}

// ---------------------------------------------------------------------------
// GGUF writer (v3, little endian, F32 / BF16 payloads).
// ---------------------------------------------------------------------------
class GgufWriter
{
public:
    void u8(uint8_t v) { _bytes.push_back(static_cast<std::byte>(v)); }
    void u32(uint32_t v)
    {
        for (uint32_t i = 0u; i < 4u; ++i)
        {
            u8(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu));
        }
    }
    void u64(uint64_t v)
    {
        for (uint32_t i = 0u; i < 8u; ++i)
        {
            u8(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu));
        }
    }
    void f32(float v)
    {
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void str(luisa::string_view text)
    {
        u64(text.size());
        for (char c : text)
        {
            u8(static_cast<uint8_t>(c));
        }
    }
    void pad_to(uint64_t alignment)
    {
        while ((_bytes.size() % alignment) != 0u)
        {
            u8(0u);
        }
    }
    [[nodiscard]] size_t size() const noexcept { return _bytes.size(); }
    [[nodiscard]] const luisa::vector<std::byte> &bytes() const noexcept { return _bytes; }

private:
    luisa::vector<std::byte> _bytes;
};

struct WriterTensor
{
    luisa::string name;
    luisa::vector<uint64_t> dims;
    uint32_t type{0u};
    Inkling2TensorRole role{Inkling2TensorRole::count};
    uint32_t layer{kInkling2GlobalLayer};
    bool expert{false};
    bool gate_up{false};
    uint32_t rows{0u};
    uint32_t cols{0u};
    uint64_t byte_offset{0u};
    uint64_t byte_size{0u};
};

}// namespace

void inkling2_mock_fill_persistent(Inkling2TensorRole role, uint32_t layer,
                                   const Inkling2Geometry &geometry, const Inkling2MockConfig &config,
                                   uint32_t rows_total, uint32_t row0, uint32_t row_count,
                                   uint32_t cols, float *out) noexcept
{
    if (out == nullptr || cols == 0u || row0 >= rows_total || row_count == 0u)
    {
        return;
    }
    const uint32_t rows = row0 + row_count <= rows_total ? row_count : rows_total - row0;
    for (uint32_t r = 0u; r < rows; ++r)
    {
        float *dst = out + static_cast<size_t>(r) * cols;
        const uint32_t row = row0 + r;
        for (uint32_t c = 0u; c < cols; ++c)
        {
            dst[c] = mock_value(role, layer, row, c, cols, geometry, config);
        }
    }
}

void inkling2_mock_fill_expert(uint32_t layer, uint32_t expert, bool gate_up,
                               const Inkling2Geometry &geometry, const Inkling2MockConfig &config,
                               float *out) noexcept
{
    if (out == nullptr)
    {
        return;
    }
    const uint32_t rows = gate_up ? geometry.gate_up_cols() : geometry.hidden_size;
    const uint32_t cols = gate_up ? geometry.hidden_size : geometry.moe_intermediate_size;
    for (uint32_t r = 0u; r < rows; ++r)
    {
        float *dst = out + static_cast<size_t>(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c)
        {
            dst[c] = mock_expert_value(layer, expert, gate_up, r, c, cols, config);
        }
    }
}

// ---------------------------------------------------------------------------
// Inkling2MockCheckpoint.
// ---------------------------------------------------------------------------
Result<Inkling2MockCheckpoint> Inkling2MockCheckpoint::generate(const Inkling2Geometry &geometry,
                                                               const Inkling2MockConfig &config) noexcept
{
    if (auto s = geometry.validate(); !s.ok())
    {
        return Result<Inkling2MockCheckpoint>::failure(s);
    }
    Inkling2MockCheckpoint mock;
    mock._config = config;
    mock._weights.allocate(geometry);
    mock._weights.has_expert_bias = config.expert_bias;

    uint64_t fingerprint = 0xCBF29CE484222325ull;
    auto mix_fingerprint = [&fingerprint](const float *data, uint64_t count) {
        for (uint64_t i = 0u; i < count; ++i)
        {
            uint32_t bits = 0u;
            std::memcpy(&bits, data + i, sizeof(bits));
            fingerprint ^= static_cast<uint64_t>(bits);
            fingerprint *= 0x100000001B3ull;
        }
    };

    for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
    {
        const auto role = static_cast<Inkling2TensorRole>(r);
        if (role == Inkling2TensorRole::ffn_gate_up_exps || role == Inkling2TensorRole::ffn_down_exps)
        {
            continue;
        }
        const bool per_layer = inkling2_role_is_per_layer(role);
        const uint32_t layer_count = per_layer ? geometry.num_physical_layers : 1u;
        for (uint32_t li = 0u; li < layer_count; ++li)
        {
            const uint32_t layer = per_layer ? li : kInkling2GlobalLayer;
            if (!inkling2_role_exists_for_layer(role, layer, geometry))
            {
                continue;
            }
            if (role == Inkling2TensorRole::exp_probs_b && !config.expert_bias)
            {
                continue;// absent from the checkpoint
            }
            uint32_t rows = 0u;
            uint32_t cols = 0u;
            if (!inkling2_tensor_shape(role, layer, geometry, rows, cols))
            {
                return Result<Inkling2MockCheckpoint>::failure(
                    err(StatusCode::internal_error, "mock generation could not size a manifest tensor",
 luisa::string{inkling2_tensor_role_name(role)}));
            }
            auto &storage = mock._weights.persistent[static_cast<size_t>(r) *
                                                         (geometry.num_physical_layers + 1u) +
                                                     (layer == kInkling2GlobalLayer
                                                          ? geometry.num_physical_layers
                                                          : layer)];
            storage.assign(static_cast<size_t>(rows) * cols, 0.0f);
            inkling2_mock_fill_persistent(role, layer, geometry, config, rows, 0u, rows, cols, storage.data());
            mix_fingerprint(storage.data(), storage.size());
        }
    }
    for (uint32_t ip = 0u; ip < geometry.num_physical_layers; ++ip)
    {
        auto &gate_up = mock._weights.experts_gate_up[ip];
        auto &down = mock._weights.experts_down[ip];
        const uint32_t gu_rows = geometry.gate_up_cols();
        const uint32_t gu_cols = geometry.hidden_size;
        const uint32_t down_rows = geometry.hidden_size;
        const uint32_t down_cols = geometry.moe_intermediate_size;
        for (uint32_t e = 0u; e < geometry.moe_num_experts; ++e)
        {
            float *gu = gate_up.data() + static_cast<uint64_t>(e) * gu_rows * gu_cols;
            float *dn = down.data() + static_cast<uint64_t>(e) * down_rows * down_cols;
            inkling2_mock_fill_expert(ip, e, true, geometry, config, gu);
            inkling2_mock_fill_expert(ip, e, false, geometry, config, dn);
            mix_fingerprint(gu, static_cast<uint64_t>(gu_rows) * gu_cols);
            mix_fingerprint(dn, static_cast<uint64_t>(down_rows) * down_cols);
        }
    }
    mock._fingerprint = fingerprint;
    return Result<Inkling2MockCheckpoint>::success(std::move(mock));
}

Status Inkling2MockCheckpoint::write_gguf(const luisa::filesystem::path &path, bool use_bf16) const
{
    const auto &g = _weights.geometry;
    const uint32_t payload_type = use_bf16
                                      ? static_cast<uint32_t>(luisa::inference::GgufTensorType::bf16)
                                      : static_cast<uint32_t>(luisa::inference::GgufTensorType::f32);
    const uint32_t element_bytes = use_bf16 ? 2u : 4u;

    // ---- enumerate the tensors of the manifest ------------------------------
    luisa::vector<WriterTensor> tensors;
    for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
    {
        const auto role = static_cast<Inkling2TensorRole>(r);
        if (role == Inkling2TensorRole::ffn_gate_up_exps || role == Inkling2TensorRole::ffn_down_exps)
        {
            continue;
        }
        const bool per_layer = inkling2_role_is_per_layer(role);
        const uint32_t layer_count = per_layer ? g.num_physical_layers : 1u;
        for (uint32_t li = 0u; li < layer_count; ++li)
        {
            const uint32_t layer = per_layer ? li : kInkling2GlobalLayer;
            if (!inkling2_role_exists_for_layer(role, layer, g))
            {
                continue;
            }
            if (_weights.tensor(role, layer) == nullptr)
            {
                continue;
            }
            uint32_t rows = 0u;
            uint32_t cols = 0u;
            if (!inkling2_tensor_shape(role, layer, g, rows, cols))
            {
                return err(StatusCode::internal_error, "mock writer could not size a manifest tensor",
            luisa::string{inkling2_tensor_role_name(role)});
            }
            WriterTensor t;
            t.name = inkling2_tensor_gguf_name(role, layer, g);
            t.role = role;
            t.layer = layer;
            t.rows = rows;
            t.cols = cols;
            t.type = payload_type;
            t.dims.push_back(cols);
            if (rows > 1u)
            {
                t.dims.push_back(rows);
            }
            t.byte_size = static_cast<uint64_t>(rows) * cols * element_bytes;
            tensors.push_back(std::move(t));
        }
    }
    for (uint32_t ip = 0u; ip < g.num_physical_layers; ++ip)
    {
        for (uint32_t which = 0u; which < 2u; ++which)
        {
            const bool gate_up = which == 0u;
            WriterTensor t;
            t.name = luisa::string{"blk."} + std::to_string(ip).c_str() +
                     (gate_up ? ".ffn_gate_up_exps.weight" : ".ffn_down_exps.weight");
            t.expert = true;
            t.gate_up = gate_up;
            t.layer = ip;
            t.type = payload_type;
            if (gate_up)
            {
                t.cols = g.hidden_size;
                t.rows = g.moe_num_experts * g.gate_up_cols();
                t.dims = {t.cols, g.gate_up_cols(), g.moe_num_experts};
            }
            else
            {
                t.cols = g.moe_intermediate_size;
                t.rows = g.moe_num_experts * g.hidden_size;
                t.dims = {t.cols, g.hidden_size, g.moe_num_experts};
            }
            t.byte_size = static_cast<uint64_t>(t.rows) * t.cols * element_bytes;
            tensors.push_back(std::move(t));
        }
    }

    constexpr uint64_t alignment = 32u;
    uint64_t data_offset = 0u;
    for (auto &t : tensors)
    {
        data_offset = (data_offset + alignment - 1u) & ~(alignment - 1u);
        t.byte_offset = data_offset;
        data_offset += t.byte_size;
    }

    // ---- metadata -----------------------------------------------------------
    GgufWriter kvs;
    uint64_t kv_count = 0u;
    auto kv_u32 = [&kvs, &kv_count](luisa::string_view key, uint32_t value) {
        kvs.str(key);
        kvs.u32(static_cast<uint32_t>(luisa::inference::GgufMetaType::u32));
        kvs.u32(value);
        ++kv_count;
    };
    auto kv_f32 = [&kvs, &kv_count](luisa::string_view key, float value) {
        kvs.str(key);
        kvs.u32(static_cast<uint32_t>(luisa::inference::GgufMetaType::f32));
        kvs.f32(value);
        ++kv_count;
    };
    auto kv_str = [&kvs, &kv_count](luisa::string_view key, luisa::string_view value) {
        kvs.str(key);
        kvs.u32(static_cast<uint32_t>(luisa::inference::GgufMetaType::string));
        kvs.str(value);
        ++kv_count;
    };
    auto kv_bool = [&kvs, &kv_count](luisa::string_view key, bool value) {
        kvs.str(key);
        kvs.u32(static_cast<uint32_t>(luisa::inference::GgufMetaType::boolean));
        kvs.u8(value ? 1u : 0u);
        ++kv_count;
    };
    const luisa::string arch{kInkling2Architecture};
    kv_str("general.architecture", arch);
    kv_str("general.name", "Inkling-2-Mini mock");
    kv_str("general.file_type", use_bf16 ? "Mostly BF16" : "All F32");
    kv_u32("general.quantization_version", 2u);
    kv_u32("general.alignment", static_cast<uint32_t>(alignment));
    kv_u32((arch + ".block_count").c_str(), g.num_physical_layers);
    kv_u32((arch + ".embedding_length").c_str(), g.hidden_size);
    kv_u32((arch + ".context_length").c_str(), g.max_context_native);
    kv_u32((arch + ".vocab_size").c_str(), g.vocab_size_padded);
    kv_u32((arch + ".vocab_size_unpadded").c_str(), g.vocab_size_unpadded);
    kv_u32((arch + ".loop.start").c_str(), g.loop_core_start);
    kv_u32((arch + ".loop.end").c_str(), g.loop_core_end);
    kv_u32((arch + ".loop.count").c_str(), g.loop_num_passes);
    kv_u32((arch + ".loop.gate_rank").c_str(), g.loop_gate_rank);
    kv_bool((arch + ".loop.varying").c_str(), g.loop_varying);
    kv_u32((arch + ".attn_res.block_size").c_str(), g.attn_res_block_size);
    kv_u32((arch + ".attention.head_count").c_str(), g.num_attention_heads);
    kv_u32((arch + ".attention.head_count_kv").c_str(), g.num_kv_heads);
    kv_u32((arch + ".attention.key_length").c_str(), g.head_dim);
    kv_u32((arch + ".attention.value_length").c_str(), g.head_dim);
    kv_u32((arch + ".attention.sliding_window").c_str(), g.sliding_window_size);
    kv_u32((arch + ".attention.relative_length").c_str(), g.d_rel);
    kv_u32((arch + ".attention.relative_extent").c_str(), g.rel_extent);
    kv_f32((arch + ".attention.qk_clip").c_str(), g.qk_l2_clip);
    kv_f32((arch + ".attention.relative_clip").c_str(), g.rel_l2_clip);
    kv_u32((arch + ".attention.log_scale_floor").c_str(), g.log_scale_floor);
    kv_f32((arch + ".attention.log_scale_alpha").c_str(), g.log_scale_alpha);
    kv_f32((arch + ".attention.layer_norm_rms_epsilon").c_str(), g.rms_norm_eps);
    kv_u32((arch + ".shortconv.l_cache").c_str(), g.sconv_kernel_size);
    kv_u32((arch + ".expert_count").c_str(), g.moe_num_experts);
    kv_u32((arch + ".expert_used_count").c_str(), g.moe_top_k);
    kv_u32((arch + ".expert_feed_forward_length").c_str(), g.moe_intermediate_size);
    kv_f32((arch + ".activation.situ_beta").c_str(), g.situ_beta);
    kv_f32((arch + ".activation.situ_linear_beta").c_str(), g.situ_linear_beta);
    kv_f32((arch + ".expert_weights_scale").c_str(), g.route_scale);
    kv_f32((arch + ".final_logit_softcapping").c_str(), g.final_logit_softcap);
    {
        const luisa::string key = arch + ".attention.sliding_window_pattern";
        kvs.str(key);
        kvs.u32(static_cast<uint32_t>(luisa::inference::GgufMetaType::array));
        kvs.u32(static_cast<uint32_t>(luisa::inference::GgufMetaType::u32));
        kvs.u64(g.layer_is_swa.size());
        for (uint8_t flag : g.layer_is_swa)
        {
            kvs.u32(flag != 0u ? 1u : 0u);
        }
        ++kv_count;
    }
    kv_u32("tokenizer.ggml.eos_token_id", g.eos_token_id);
    kv_u32("tokenizer.ggml.padding_token_id", g.pad_token_id);
    kv_str("tokenizer.ggml.model", "gpt2");

    // ---- header -------------------------------------------------------------
    GgufWriter header;
    header.u32(0x46554747u);// 'GGUF'
    header.u32(3u);
    header.u64(tensors.size());
    header.u64(kv_count);
    for (const auto byte : kvs.bytes())
    {
        header.u8(static_cast<uint8_t>(byte));
    }
    for (const auto &t : tensors)
    {
        header.str(t.name);
        header.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims)
        {
            header.u64(d);
        }
        header.u32(t.type);
        header.u64(t.byte_offset);
    }
    header.pad_to(alignment);

    // ---- payloads -----------------------------------------------------------
    std::FILE *file = nullptr;
    if (auto s = open_file_for_write(path, file); !s.ok())
    {
        return s;
    }
    if (std::fwrite(header.bytes().data(), 1u, header.size(), file) != header.size())
    {
        std::fclose(file);
        return err(StatusCode::io_error, "cannot write the mock GGUF header", luisa::to_string(path));
    }
    uint64_t written = header.size();

    constexpr uint32_t chunk_rows = 64u;
    luisa::vector<float> scratch;
    luisa::vector<std::byte> payload;
    auto write_payload = [&](const float *source, uint32_t rows, uint32_t cols) -> bool {
        payload.resize(static_cast<size_t>(rows) * cols * element_bytes);
        if (use_bf16)
        {
            auto *codes = reinterpret_cast<uint16_t *>(payload.data());
            for (uint32_t r = 0u; r < rows; ++r)
            {
                for (uint32_t c = 0u; c < cols; ++c)
                {
                    codes[static_cast<size_t>(r) * cols + c] =
                        luisa::inference::f32_to_bf16(source[static_cast<size_t>(r) * cols + c]);
                }
            }
        }
        else
        {
            std::memcpy(payload.data(), source, payload.size());
        }
        if (std::fwrite(payload.data(), 1u, payload.size(), file) != payload.size())
        {
            return false;
        }
        written += payload.size();
        return true;
    };

    for (const auto &t : tensors)
    {
        while (written < t.byte_offset)
        {
            const uint8_t zero = 0u;
            const uint64_t padding = t.byte_offset - written;
            const uint64_t step = padding < 64u ? padding : 64u;
            for (uint64_t i = 0u; i < step; ++i)
            {
                if (std::fwrite(&zero, 1u, 1u, file) != 1u)
                {
                    std::fclose(file);
                    return err(StatusCode::io_error, "cannot pad the mock GGUF", luisa::to_string(path));
                }
            }
            written += step;
        }
        if (t.expert)
        {
            const uint32_t rows_per_expert = t.gate_up ? g.gate_up_cols() : g.hidden_size;
            scratch.resize(static_cast<size_t>(rows_per_expert) * t.cols);
            for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
            {
                inkling2_mock_fill_expert(t.layer, e, t.gate_up, g, _config, scratch.data());
                if (!write_payload(scratch.data(), rows_per_expert, t.cols))
                {
                    std::fclose(file);
                    return err(StatusCode::io_error, "cannot write a mock expert payload", t.name);
                }
            }
            continue;
        }
        const float *source = _weights.tensor(t.role, t.layer);
        if (source == nullptr)
        {
            std::fclose(file);
            return err(StatusCode::internal_error, "mock tensor payload is missing", t.name);
        }
        for (uint32_t row0 = 0u; row0 < t.rows; row0 += chunk_rows)
        {
            const uint32_t rows = row0 + chunk_rows <= t.rows ? chunk_rows : t.rows - row0;
            if (!write_payload(source + static_cast<size_t>(row0) * t.cols, rows, t.cols))
            {
                std::fclose(file);
                return err(StatusCode::io_error, "cannot write a mock tensor payload", t.name);
            }
        }
    }
    std::fclose(file);
    return Status::success();
}

// ---------------------------------------------------------------------------
// Inkling2PerfMockProvider.
// ---------------------------------------------------------------------------
Result<Inkling2PerfMockProvider::Ptr> Inkling2PerfMockProvider::create(
    const Inkling2Geometry &geometry, const Inkling2MockConfig &config,
    Inkling2WeightFormat format, uint32_t w4_group) noexcept
{
    if (auto s = geometry.validate(); !s.ok())
    {
        return Result<Ptr>::failure(s);
    }
    auto layout = Inkling2ExpertLayout::compute(geometry, format, w4_group);
    if (!layout.ok())
    {
        return Result<Ptr>::failure(layout.status);
    }
    Ptr provider{new (luisa::allocate_with_allocator<Inkling2PerfMockProvider>()) Inkling2PerfMockProvider{}};
    provider->_geometry = geometry;
    provider->_config = config;
    provider->_format = format;
    provider->_w4_group = w4_group;
    provider->_expert_layout = *layout.value;

    // ---- pooled packed prototype expert (one blob, copied on every page-in) --
    const auto &l = provider->_expert_layout;
    Inkling2PackedHostTensor gate_up;
    Inkling2PackedHostTensor down;
    luisa::vector<float> scratch(static_cast<size_t>(geometry.gate_up_cols()) * geometry.hidden_size);
    inkling2_mock_fill_expert(0u, 0u, true, geometry, config, scratch.data());
    if (auto s = inkling2_pack_matrix_rtn(format, scratch, layout.value->gate_up_cols,
                                          layout.value->gate_up_rows, w4_group,
                                          gate_up.words, gate_up.scales);
        !s.ok())
    {
        return Result<Ptr>::failure(s);
    }
    scratch.resize(static_cast<size_t>(geometry.hidden_size) * geometry.moe_intermediate_size);
    inkling2_mock_fill_expert(0u, 0u, false, geometry, config, scratch.data());
    if (auto s = inkling2_pack_matrix_rtn(format, scratch, layout.value->down_cols,
                                          layout.value->down_rows, w4_group,
                                          down.words, down.scales);
        !s.ok())
    {
        return Result<Ptr>::failure(s);
    }
    provider->_prototype.assign(static_cast<size_t>(l.total_bytes), std::byte{0u});
    auto *proto_words = reinterpret_cast<uint32_t *>(provider->_prototype.data());
    std::memcpy(proto_words + l.gate_up_word_offset, gate_up.words.data(),
                gate_up.words.size() * sizeof(uint32_t));
    std::memcpy(proto_words + l.down_word_offset, down.words.data(),
                down.words.size() * sizeof(uint32_t));
    if (!gate_up.scales.empty())
    {
        std::memcpy(proto_words + l.scales_gate_up_word_offset, gate_up.scales.data(),
                    gate_up.scales.size() * sizeof(float));
    }
    if (!down.scales.empty())
    {
        std::memcpy(proto_words + l.scales_down_word_offset, down.scales.data(),
                    down.scales.size() * sizeof(float));
    }
    return Result<Ptr>::success(std::move(provider));
}

Result<Inkling2PackedHostTensor> Inkling2PerfMockProvider::packed_persistent(
    Inkling2TensorRole role, uint32_t layer, Inkling2WeightFormat target_format,
    uint32_t target_group) const noexcept
{
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    if (!inkling2_tensor_shape(role, layer, _geometry, rows, cols))
    {
        return Result<Inkling2PackedHostTensor>::failure(
            err(StatusCode::invalid_argument, "role/layer has no manifest shape",
                luisa::string{inkling2_tensor_role_name(role)}));
    }
    const uint32_t eff_group = target_format == Inkling2WeightFormat::bf16 ? 0u
                               : target_format == Inkling2WeightFormat::fp8_e4m3 ? 64u
                               : target_format == Inkling2WeightFormat::q8_0 ? 32u
                                                                             : target_group;
    auto words = inkling2_packed_matrix_words(target_format, cols, rows);
    auto scale_count = inkling2_matrix_scale_count(target_format, cols, rows, eff_group);
    if (!words.ok())
    {
        return Result<Inkling2PackedHostTensor>::failure(words.status);
    }
    if (!scale_count.ok())
    {
        return Result<Inkling2PackedHostTensor>::failure(scale_count.status);
    }
    Inkling2PackedHostTensor out;
    out.words.assign(static_cast<size_t>(*words.value), 0u);
    out.scales.assign(static_cast<size_t>(*scale_count.value), 0.0f);
    const uint32_t words_per_row = (cols + inkling2_weight_pack(target_format) - 1u) /
                                   inkling2_weight_pack(target_format);
    const uint32_t scales_per_row = target_format == Inkling2WeightFormat::bf16 ? 0u
                                     : target_format == Inkling2WeightFormat::fp8_e4m3
                                         ? (cols + 63u) / 64u
                                     : target_format == Inkling2WeightFormat::q8_0
                                         ? cols / 32u
                                         : cols / eff_group;
    constexpr uint32_t chunk_rows = 64u;
    // Large persistent tables (e.g. 201024-row token_embd / output) would take
    // seconds to hash element-by-element in --mock-perf. Synthesize one 256-row
    // packed tile and replicate it with finite-safe per-tile sign-bit tags so
    // startup stays sub-second while every device buffer has real full shape.
    constexpr uint32_t kFastTileRows = 256u;
    if (rows > kFastTileRows * 2u)
    {
        luisa::vector<float> tile_f32(static_cast<size_t>(kFastTileRows) * cols);
        inkling2_mock_fill_persistent(role, layer, _geometry, _config, rows, 0u, kFastTileRows, cols,
                                      tile_f32.data());
        Inkling2PackedHostTensor tile;
        if (auto s = inkling2_pack_matrix_rtn(target_format, tile_f32, cols, kFastTileRows,
                                              eff_group, tile.words, tile.scales);
            !s.ok())
        {
            return Result<Inkling2PackedHostTensor>::failure(s);
        }
        const uint32_t sign_mask = target_format == Inkling2WeightFormat::bf16      ? 0x80008000u
                                   : target_format == Inkling2WeightFormat::fp8_e4m3 ? 0x80808080u
                                                                                     : 0xFFFFFFFFu;
        for (uint32_t row0 = 0u; row0 < rows; row0 += kFastTileRows)
        {
            const uint32_t count = row0 + kFastTileRows <= rows ? kFastTileRows : rows - row0;
            uint32_t *dst_w = out.words.data() + static_cast<size_t>(row0) * words_per_row;
            std::memcpy(dst_w, tile.words.data(),
                        static_cast<size_t>(count) * words_per_row * sizeof(uint32_t));
            if (row0 != 0u && words_per_row > 0u)
            {
                uint64_t key = element_key(_config.seed, static_cast<uint32_t>(role), layer, row0, 0u);
                const uint32_t tag = static_cast<uint32_t>(splitmix64(key)) & sign_mask;
                dst_w[0] ^= tag;
            }
            if (scales_per_row > 0u)
            {
                std::memcpy(out.scales.data() + static_cast<size_t>(row0) * scales_per_row,
                            tile.scales.data(),
                            static_cast<size_t>(count) * scales_per_row * sizeof(float));
            }
        }
        return Result<Inkling2PackedHostTensor>::success(std::move(out));
    }
    luisa::vector<float> scratch;
    Inkling2PackedHostTensor chunk;
    for (uint32_t row0 = 0u; row0 < rows; row0 += chunk_rows)
    {
        const uint32_t chunk_count = row0 + chunk_rows <= rows ? chunk_rows : rows - row0;
        scratch.resize(static_cast<size_t>(chunk_count) * cols);
        inkling2_mock_fill_persistent(role, layer, _geometry, _config, rows, row0, chunk_count, cols,
                                      scratch.data());
        if (auto s = inkling2_pack_matrix_rtn(target_format, scratch, cols, chunk_count, eff_group,
                                              chunk.words, chunk.scales);
            !s.ok())
        {
            return Result<Inkling2PackedHostTensor>::failure(s);
        }
        std::memcpy(out.words.data() + static_cast<size_t>(row0) * words_per_row,
                    chunk.words.data(), chunk.words.size() * sizeof(uint32_t));
        if (scales_per_row > 0u)
        {
            std::memcpy(out.scales.data() + static_cast<size_t>(row0) * scales_per_row,
                        chunk.scales.data(), chunk.scales.size() * sizeof(float));
        }
    }
    return Result<Inkling2PackedHostTensor>::success(std::move(out));
}

Result<luisa::vector<float>> Inkling2PerfMockProvider::dense_persistent(
    Inkling2TensorRole role, uint32_t layer) const noexcept
{
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    if (!inkling2_tensor_shape(role, layer, _geometry, rows, cols))
    {
        return Result<luisa::vector<float>>::failure(
            err(StatusCode::invalid_argument, "role/layer has no manifest shape",
 luisa::string{inkling2_tensor_role_name(role)}));
    }
    luisa::vector<float> out(static_cast<size_t>(rows) * cols, 0.0f);
    inkling2_mock_fill_persistent(role, layer, _geometry, _config, rows, 0u, rows, cols, out.data());
    return Result<luisa::vector<float>>::success(std::move(out));
}

Result<luisa::vector<std::byte>> Inkling2PerfMockProvider::expert_blob(uint32_t layer,
                                                                      uint32_t expert) const noexcept
{
    if (layer >= _geometry.num_physical_layers || expert >= _geometry.moe_num_experts)
    {
        return Result<luisa::vector<std::byte>>::failure(
            err(StatusCode::invalid_argument, "expert id out of range",
                std::to_string(layer).c_str() + luisa::string{":"} + std::to_string(expert).c_str()));
    }
    auto blob = _prototype;
    // Per-(layer, expert) tag: makes every expert's bytes distinct without
    // materializing (or even generating) a full expert per page-in.
    // For float-encoded weights (bf16/fp8_e4m3), flip sign bits ONLY so we
    // never manufacture NaN or Inf bit patterns.
    uint64_t key = element_key(_config.seed, 0x102u, layer, expert, 0u);
    auto *words = reinterpret_cast<uint32_t *>(blob.data());
    const auto &l = _expert_layout;
    const uint32_t mask = _format == Inkling2WeightFormat::bf16      ? 0x80008000u
                          : _format == Inkling2WeightFormat::fp8_e4m3 ? 0x80808080u
                                                                      : 0xFFFFFFFFu;
    constexpr uint32_t tag_words = 8u;
    for (uint32_t i = 0u; i < tag_words; ++i)
    {
        const uint32_t tag = static_cast<uint32_t>(splitmix64(key)) & mask;
        words[l.gate_up_word_offset + i] ^= tag;
        words[l.down_word_offset + i] ^= tag;
    }
    if (l.scales_gate_up_words > 0u)
    {
        auto *scales = reinterpret_cast<float *>(words + l.scales_gate_up_word_offset);
        scales[0] = scales[0] > 0.0f ? scales[0] : 1.0f;
        auto *down_scales = reinterpret_cast<float *>(words + l.scales_down_word_offset);
        down_scales[0] = down_scales[0] > 0.0f ? down_scales[0] : 1.0f;
    }
    return Result<luisa::vector<std::byte>>::success(std::move(blob));
}

}// namespace luisa::inkling2
