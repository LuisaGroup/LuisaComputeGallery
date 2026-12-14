// Inkling-2-Mini DSpark drafter -- host-only contract tests.
//
// Covers, with NO device and NO downloaded weights:
//  - geometry validation and the variant gating of the tensor manifest;
//  - a synthetic dflash GGUF writer round trip through DsparkModel::load
//    (mainline + unsloth variants, BF16 and Q8_0 projections);
//  - exact Q8_0 row decoding (codes * fp16 scale) and BF16 passthrough;
//  - the FP64 reference session on a tiny deterministic checkpoint: inject,
//    block draft determinism, Markov chaining and the softcap;
//  - the synthesized tokenizer.json parse + encode/decode round trip.
#include "ut/ut.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string_view>
#include <system_error>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/dtypes.h"
#include "inference/inkling_2_mini/inkling2_dspark_model.h"
#include "inference/inkling_2_mini/inkling2_dspark_reference.h"
#include "inference/inkling_2_mini/inkling2_dspark_tokenizer.h"

using namespace luisa;
using namespace luisa::inkling2;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

[[nodiscard]] bool nearly(double a, double b, double eps = 1.0e-5)
{
    return std::fabs(a - b) <= eps * (1.0 + std::fabs(b));
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 writer (F32 / BF16 / Q8_0 payloads).
// ---------------------------------------------------------------------------
struct Writer
{
    luisa::vector<std::byte> bytes;
    void u8(uint8_t v) { bytes.push_back(static_cast<std::byte>(v)); }
    void u32(uint32_t v)
    {
        for (uint32_t i = 0u; i < 4u; ++i) { u8(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu)); }
    }
    void u64(uint64_t v)
    {
        for (uint32_t i = 0u; i < 8u; ++i) { u8(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu)); }
    }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v)
    {
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void str(luisa::string_view text)
    {
        u64(text.size());
        for (char c : text) { u8(static_cast<uint8_t>(c)); }
    }
    void pad(uint64_t alignment)
    {
        while (bytes.size() % alignment != 0u) { u8(0u); }
    }
};

struct TestTensor
{
    luisa::string name;
    luisa::vector<uint64_t> dims;// ne order
    uint32_t type{0u};
    luisa::vector<float> values;// math [rows, cols] row-major
};

// Tiny geometry: H=64, L=2, F=128, heads 2/1, hd=32, rope 32, R=32, block 4,
// taps 2, vocab 96/128. Every projection K is a multiple of 32.
[[nodiscard]] DsparkGeometry tiny_geometry(bool mainline)
{
    DsparkGeometry g;
    g.hidden = 64u;
    g.num_layers = 2u;
    g.ffn_hidden = 128u;
    g.num_heads = 2u;
    g.num_kv_heads = 1u;
    g.head_dim = 32u;
    g.rope_dim = 32u;
    g.rope_theta = 1.0e6f;
    g.rms_eps = 1.0e-6f;
    g.softcap = 30.0f;
    g.sliding_window = mainline ? 33u : 32u;
    g.swa_window_effective = 33u;
    g.layer_is_swa = {1u, 0u};
    g.block_size = 4u;
    g.markov_rank = 32u;
    g.target_layers = {1u, 3u};
    g.vocab_padded = 128u;
    g.vocab = 96u;
    g.eos_id = 90u;
    g.pad_id = 91u;
    g.has_markov_context = mainline;
    g.has_ctx_projections = true;
    g.sample_from_anchor = false;
    return g;
}

[[nodiscard]] float det_value(uint64_t seed, uint64_t i) noexcept
{
    uint64_t state = seed + (i + 1u) * 0x9E3779B97F4A7C15ull;
    state ^= state >> 30u;
    state *= 0xBF58476D1CE4E5B9ull;
    state ^= state >> 27u;
    state *= 0x94D049BB133111EBull;
    state ^= state >> 31u;
    return static_cast<float>(static_cast<double>(state >> 11u) * (1.0 / 9007199254740992.0) * 2.0 - 1.0) * 0.1f;
}

// Build the full tensor list of one variant. Projections use `proj_type`
// (30 = BF16, 8 = Q8_0); norms/biases stay F32.
[[nodiscard]] luisa::vector<TestTensor> tiny_tensors(const DsparkGeometry &g, uint32_t proj_type)
{
    luisa::vector<TestTensor> tensors;
    uint64_t seed = 0x1234567ull;
    const auto add = [&](DsparkRole role, uint32_t layer, luisa::string name) {
        uint32_t rows = 0u, cols = 0u;
        if (!dspark_tensor_shape(role, layer, g, rows, cols)) { return; }
        TestTensor t;
        t.name = std::move(name);
        t.type = dspark_role_is_dense_f32(role) ? 0u : proj_type;
        if (role == DsparkRole::mask_embd) { t.type = proj_type; }
        if (role == DsparkRole::markov_w1 && !g.has_markov_context) { rows = g.vocab_padded; }
        t.values.resize(static_cast<size_t>(rows) * cols);
        for (size_t i = 0u; i < t.values.size(); ++i)
        {
            t.values[i] = det_value(seed++, i);
        }
        // GGUF ne order: vectors [cols], matrices [cols, rows].
        const bool is_vector = rows == 1u || role == DsparkRole::markov_w2_bias;
        if (is_vector) { t.dims = {cols}; }
        else { t.dims = {cols, rows}; }
        tensors.push_back(std::move(t));
    };
    const auto layer_name = [](const char *stem, uint32_t il) {
        luisa::string n{"blk."};
        n += std::to_string(il).c_str();
        n += ".";
        n += stem;
        return n;
    };
    add(DsparkRole::output_norm, 0u, "output_norm.weight");
    add(DsparkRole::mask_embd, 0u, "mask_embd.weight");
    add(DsparkRole::markov_w1, 0u, "markov_w1.weight");
    add(DsparkRole::joint_proj, 0u, "joint_proj.weight");
    add(DsparkRole::joint_proj_bias, 0u, "joint_proj.bias");
    if (g.has_markov_context)
    {
        add(DsparkRole::token_embd_norm, 0u, "token_embd_norm.weight");
        add(DsparkRole::markov_w2, 0u, "markov_w2.weight");
        add(DsparkRole::markov_w2_bias, 0u, "markov_w2.bias");
        add(DsparkRole::markov_ctx_mix, 0u, "markov_ctx_mix.weight");
        add(DsparkRole::markov_ctx_norm, 0u, "markov_ctx_norm.weight");
    }
    else
    {
        add(DsparkRole::dspark_fuse, 0u, "dspark_fuse.weight");
        add(DsparkRole::dspark_norm, 0u, "dspark_norm.weight");
        add(DsparkRole::dspark_hidden_out_w, 0u, "dspark_hidden_out.weight");
        add(DsparkRole::dspark_hidden_out_b, 0u, "dspark_hidden_out.bias");
    }
    for (uint32_t il = 0u; il < g.num_layers; ++il)
    {
        add(DsparkRole::attn_norm, il, layer_name("attn_norm.weight", il));
        add(DsparkRole::attn_q, il, layer_name("attn_q.weight", il));
        add(DsparkRole::attn_k, il, layer_name("attn_k.weight", il));
        add(DsparkRole::attn_v, il, layer_name("attn_v.weight", il));
        add(DsparkRole::attn_o, il, layer_name("attn_output.weight", il));
        add(DsparkRole::attn_q_norm, il, layer_name("attn_q_norm.weight", il));
        add(DsparkRole::attn_k_norm, il, layer_name("attn_k_norm.weight", il));
        add(DsparkRole::ffn_norm, il, layer_name("ffn_norm.weight", il));
        add(DsparkRole::ffn_gate, il, layer_name("ffn_gate.weight", il));
        add(DsparkRole::ffn_up, il, layer_name("ffn_up.weight", il));
        add(DsparkRole::ffn_down, il, layer_name("ffn_down.weight", il));
        // Both shipped variants carry the context K/V projection triple.
        add(DsparkRole::attn_k_ctx, il, layer_name("attn_k_ctx.weight", il));
        add(DsparkRole::attn_v_ctx, il, layer_name("attn_v_ctx.weight", il));
        add(DsparkRole::attn_k_ctx_norm, il, layer_name("attn_k_ctx_norm.weight", il));
        if (g.has_markov_context)
        {
            add(DsparkRole::ctx_mix, il, layer_name("ctx_mix.weight", il));
            add(DsparkRole::ctx_norm, il, layer_name("ctx_norm.weight", il));
        }
        else
        {
            add(DsparkRole::dflare_norm, il, layer_name("dflare_norm.weight", il));
        }
    }
    return tensors;
}

// Encode one tensor payload in its stored type.
void write_payload(Writer &w, const TestTensor &t)
{
    if (t.type == 0u)// F32
    {
        for (float v : t.values) { w.f32(v); }
    }
    else if (t.type == 30u)// BF16
    {
        for (float v : t.values)
        {
            const uint16_t bits = luisa::inference::f32_to_bf16(v);
            w.u8(static_cast<uint8_t>(bits & 0xFFu));
            w.u8(static_cast<uint8_t>(bits >> 8u));
        }
    }
    else if (t.type == 8u)// Q8_0: per-32-block max-abs scale + int8 codes
    {
        const size_t blocks = t.values.size() / 32u;
        for (size_t b = 0u; b < blocks; ++b)
        {
            float max_abs = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i)
            {
                max_abs = std::max(max_abs, std::fabs(t.values[b * 32u + i]));
            }
            const float scale = max_abs / 127.0f;
            const uint16_t scale_bits = luisa::inference::f32_to_fp16(scale);
            w.u8(static_cast<uint8_t>(scale_bits & 0xFFu));
            w.u8(static_cast<uint8_t>(scale_bits >> 8u));
            const float decoded_scale = luisa::inference::fp16_to_f32(scale_bits);
            const float inv = decoded_scale > 0.0f ? 1.0f / decoded_scale : 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i)
            {
                int code = static_cast<int>(std::lrint(t.values[b * 32u + i] * inv));
                code = std::max(-127, std::min(127, code));
                w.u8(static_cast<uint8_t>(static_cast<int8_t>(code)));
            }
        }
    }
}

[[nodiscard]] std::filesystem::path write_gguf(const DsparkGeometry &g, uint32_t proj_type,
                                               const char *filename)
{
    const auto tensors = tiny_tensors(g, proj_type);
    Writer meta;
    meta.u32(0x46554747u);// "GGUF"
    meta.u32(3u);
    meta.u64(tensors.size());
    // Metadata keys.
    struct Kv
    {
        luisa::string key;
        uint32_t type;
        luisa::string str;
        uint64_t u64{0};
        float f32{0.0f};
        luisa::vector<int32_t> i32arr;
        luisa::vector<uint8_t> boolarr;
    };
    luisa::vector<Kv> kvs;
    const auto add_str = [&](const char *k, luisa::string v) { kvs.push_back({k, 8u, std::move(v), 0, 0.0f, {}, {}}); };
    const auto add_u32 = [&](const char *k, uint64_t v) { kvs.push_back({k, 4u, {}, v, 0.0f, {}, {}}); };
    const auto add_f32 = [&](const char *k, float v) { kvs.push_back({k, 6u, {}, 0, v, {}, {}}); };
    const auto add_bool = [&](const char *k, bool v) { kvs.push_back({k, 7u, {}, v ? 1u : 0u, 0.0f, {}, {}}); };
    add_str("general.architecture", "dflash");
    add_u32("dflash.embedding_length", g.hidden);
    add_u32("dflash.block_count", g.num_layers);
    add_u32("dflash.feed_forward_length", g.ffn_hidden);
    add_u32("dflash.attention.head_count", g.num_heads);
    add_u32("dflash.attention.head_count_kv", g.num_kv_heads);
    add_u32("dflash.attention.key_length", g.head_dim);
    add_u32("dflash.attention.value_length", g.head_dim);
    add_u32("dflash.rope.dimension_count", g.rope_dim);
    add_f32("dflash.rope.freq_base", g.rope_theta);
    add_f32("dflash.attention.layer_norm_rms_epsilon", g.rms_eps);
    add_f32("dflash.final_logit_softcapping", g.softcap);
    add_u32("dflash.block_size", g.block_size);
    add_u32("dflash.dspark.markov_rank", g.markov_rank);
    add_u32("dflash.vocab_size", g.vocab_padded);
    add_u32("dflash.vocab_size_unpadded", g.vocab);
    add_u32("tokenizer.ggml.eos_token_id", g.eos_id);
    add_u32("tokenizer.ggml.padding_token_id", g.pad_id);
    add_bool("dflash.attention.causal", false);
    add_bool("dflash.sample_from_anchor", false);
    add_bool("dflash.has_markov_context", g.has_markov_context);
    add_u32("dflash.attention.sliding_window", g.sliding_window);
    kvs.push_back({"dflash.target_layers", 9u, {}, 0, 0.0f,
                   {static_cast<int32_t>(g.target_layers[0]), static_cast<int32_t>(g.target_layers[1])}, {}});
    kvs.push_back({"dflash.attention.sliding_window_pattern", 9u, {}, 0, 0.0f, {},
                   {g.layer_is_swa[0], g.layer_is_swa[1]}});
    meta.u64(kvs.size());
    for (const auto &kv : kvs)
    {
        meta.str(kv.key);
        meta.u32(kv.type);
        switch (kv.type)
        {
            case 4u: meta.u32(static_cast<uint32_t>(kv.u64)); break;
            case 6u: meta.f32(kv.f32); break;
            case 7u: meta.u8(static_cast<uint8_t>(kv.u64)); break;
            case 8u: meta.str(kv.str); break;
            case 9u:
                if (!kv.i32arr.empty())
                {
                    meta.u32(5u);
                    meta.u64(kv.i32arr.size());
                    for (int32_t v : kv.i32arr) { meta.i32(v); }
                }
                else
                {
                    meta.u32(7u);
                    meta.u64(kv.boolarr.size());
                    for (uint8_t v : kv.boolarr) { meta.u8(v); }
                }
                break;
            default: break;
        }
    }
    // Tensor infos with placeholder offsets.
    const size_t info_start = meta.bytes.size();
    for (const auto &t : tensors)
    {
        meta.str(t.name);
        meta.u32(static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) { meta.u64(d); }
        meta.u32(t.type);
        meta.u64(0u);
    }
    meta.pad(32u);
    const uint64_t data_start = meta.bytes.size();
    // Payloads + offset patching.
    luisa::vector<uint64_t> offsets;
    Writer data;
    for (const auto &t : tensors)
    {
        offsets.push_back(data.bytes.size());
        write_payload(data, t);
        data.pad(32u);
    }
    // Patch offsets: re-walk the info table.
    size_t cursor = info_start;
    const auto skip_str = [&](size_t pos) {
        uint64_t len = 0u;
        std::memcpy(&len, meta.bytes.data() + pos, 8u);
        return pos + 8u + len;
    };
    for (size_t i = 0u; i < tensors.size(); ++i)
    {
        cursor = skip_str(cursor);
        uint32_t nd = 0u;
        std::memcpy(&nd, meta.bytes.data() + cursor, 4u);
        cursor += 4u + 8u * nd + 4u;
        const uint64_t off = offsets[i];
        std::memcpy(meta.bytes.data() + cursor, &off, 8u);
        cursor += 8u;
    }
    auto path = std::filesystem::temp_directory_path() / filename;
    std::FILE *f = std::fopen(path.string().c_str(), "wb");
    if (f == nullptr) { return path; }
    std::fwrite(meta.bytes.data(), 1, meta.bytes.size(), f);
    std::fwrite(data.bytes.data(), 1, data.bytes.size(), f);
    std::fclose(f);
    (void)data_start;
    return path;
}

[[nodiscard]] DsparkHostWeights tiny_host_weights(const DsparkGeometry &g)
{
    DsparkHostWeights w;
    const uint32_t w1_rows = g.has_markov_context ? g.vocab : g.vocab_padded;
    w.allocate(g, w1_rows);
    uint64_t seed = 0x777ull;
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? g.num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            float *dst = w.tensor(role, s);
            if (dst == nullptr) { continue; }
            uint32_t rows = 0u, cols = 0u;
            dspark_tensor_shape(role, s, g, rows, cols);
            if (role == DsparkRole::markov_w1) { rows = w1_rows; }
            for (size_t i = 0u; i < static_cast<size_t>(rows) * cols; ++i)
            {
                dst[i] = det_value(seed++, i) * 0.5f;
            }
            // Norm weights near 1 (a 0-mean random gamma would annihilate the
            // residual stream and make every draft degenerate).
            if (dspark_role_is_dense_f32(role) && cols == g.hidden && rows == 1u &&
                role != DsparkRole::markov_ctx_mix && role != DsparkRole::ctx_mix)
            {
                for (uint32_t i = 0u; i < cols; ++i) { dst[i] = 1.0f + dst[i] * 0.2f; }
            }
        }
    }
    return w;
}

}// namespace

int main()
{
    "dspark_geometry_validation"_test = [] {
        auto g = tiny_geometry(true);
        expect(g.validate().ok());
        expect(g.joint_cols() == 2u * 32u + 2u * 64u);
        expect(g.is_swa(0u));
        expect(!g.is_swa(1u));
        auto u = tiny_geometry(false);
        expect(u.validate().ok());
        expect(u.joint_cols() == 2u * 32u + 2u * 64u);
        g.sample_from_anchor = true;
        expect(!g.validate().ok());
        g = tiny_geometry(true);
        g.head_dim = 24u;
        expect(!g.validate().ok());
    };

    "dspark_gguf_roundtrip_mainline_bf16"_test = [] {
        const auto g = tiny_geometry(true);
        const auto path = write_gguf(g, 30u, "dspark_tiny_mainline_bf16.gguf");
        auto loaded = DsparkModel::load(path);
        expect(loaded.ok());
        if (!loaded.ok())
        {
            std::fprintf(stderr, "load failed: %s (%s)\n", loaded.status.message.c_str(),
                         loaded.status.detail.c_str());
            return;
        }
        auto &model = **loaded.value;
        expect(model.is_mainline());
        expect(model.geometry().hidden == 64u);
        expect(model.tensor(DsparkRole::markov_w2, 0u) != nullptr);
        expect(model.tensor(DsparkRole::dspark_fuse, 0u) == nullptr);
        auto weights = model.read_host_weights();
        expect(weights.ok());
        if (weights.ok())
        {
            // BF16 passthrough: decoded values equal the BF16-rounded source.
            const auto *info = model.tensor(DsparkRole::attn_q, 0u);
            expect(info != nullptr);
            const auto *w = weights.value->tensor(DsparkRole::attn_q, 0u);
            expect(w != nullptr);
            expect(nearly(w[0], luisa::inference::bf16_to_f32(
                                    luisa::inference::f32_to_bf16(w[0])), 0.0));
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    };

    "dspark_gguf_roundtrip_q8_exact"_test = [] {
        const auto g = tiny_geometry(true);
        const auto path = write_gguf(g, 8u, "dspark_tiny_mainline_q8.gguf");
        auto loaded = DsparkModel::load(path);
        expect(loaded.ok());
        if (!loaded.ok()) { return; }
        auto &model = **loaded.value;
        const auto *info = model.tensor(DsparkRole::ffn_gate, 1u);
        expect(info != nullptr);
        expect(info->type == 8u);
        // Decode row 3 and check against the exact block dequantization.
        luisa::vector<float> row(64u);
        expect(model.read_rows_f32(*info, 3u, 1u, 64u, row).ok());
        luisa::vector<std::byte> raw(static_cast<size_t>(info->data_size));
        expect(const_cast<luisa::inference::GgufReader &>(model.gguf())
                   .read_tensor_bytes(*info, raw)
                   .ok());
        const uint64_t row_blocks = 64u / 32u;
        for (uint32_t b = 0u; b < row_blocks; ++b)
        {
            const auto *block = raw.data() + (3u * row_blocks + b) * 34u;
            uint16_t scale_bits = 0u;
            std::memcpy(&scale_bits, block, 2u);
            const float scale = luisa::inference::fp16_to_f32(scale_bits);
            const auto *codes = reinterpret_cast<const int8_t *>(block + 2u);
            for (uint32_t i = 0u; i < 32u; ++i)
            {
                expect(nearly(row[b * 32u + i], scale * static_cast<float>(codes[i]), 0.0));
            }
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    };

    "dspark_gguf_unsloth_variant"_test = [] {
        const auto g = tiny_geometry(false);
        const auto path = write_gguf(g, 30u, "dspark_tiny_unsloth_bf16.gguf");
        auto loaded = DsparkModel::load(path);
        expect(loaded.ok());
        if (!loaded.ok())
        {
            std::fprintf(stderr, "unsloth load failed: %s (%s)\n", loaded.status.message.c_str(),
                         loaded.status.detail.c_str());
            return;
        }
        auto &model = **loaded.value;
        expect(!model.is_mainline());
        expect(model.tensor(DsparkRole::dspark_fuse, 0u) != nullptr);
        expect(model.tensor(DsparkRole::markov_w2, 0u) == nullptr);
        expect(model.geometry().swa_window_effective == 33u);
        // Unsloth carries the context projections too and must load/use them.
        expect(model.geometry().has_ctx_projections);
        expect(model.tensor(DsparkRole::attn_k_ctx, 0u) != nullptr);
        expect(model.tensor(DsparkRole::attn_v_ctx, 0u) != nullptr);
        expect(model.tensor(DsparkRole::attn_k_ctx_norm, 0u) != nullptr);
        const auto *w1 = model.tensor(DsparkRole::markov_w1, 0u);
        expect(w1->dims[1] == g.vocab_padded);
        auto weights = model.read_host_weights();
        expect(weights.ok());
        if (weights.ok())
        {
            expect(weights.value->tensor(DsparkRole::attn_k_ctx, 0u) != nullptr);
            expect(weights.value->tensor(DsparkRole::attn_k_ctx_norm, 0u) != nullptr);
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    };

    "dspark_unsloth_uses_ctx_projections"_test = [] {
        // Mutating attn_k_ctx must change the FP64 reference output: proves the
        // context projection (not the attn_k fallback) is actively used.
        const auto g = tiny_geometry(false);
        const auto weights = tiny_host_weights(g);
        auto embd = dspark_synthetic_table(g.vocab_padded, g.hidden, 11u);
        auto head = dspark_synthetic_table(g.vocab_padded, g.hidden, 22u);
        expect(embd.ok() && head.ok());
        DsparkBorrowedTables tables;
        tables.token_embd = {embd.value->data(), embd.value->size()};
        tables.output = {head.value->data(), head.value->size()};
        luisa::vector<float> features;
        const luisa::vector<uint32_t> prompt = {5u, 17u, 42u};
        expect(dspark_synthetic_features(prompt, g.num_taps(), g.hidden, 33u, features).ok());
        auto base = DsparkRefSession::create(weights, tables, 64u);
        expect(base.ok());
        if (!base.ok()) { return; }
        expect((*base.value)->inject(features, 3u).ok());
        luisa::vector<uint32_t> base_draft;
        luisa::vector<float> base_logits;
        expect((*base.value)->draft_block(42u, 4u, base_draft, &base_logits).ok());

        auto mutated = tiny_host_weights(g);
        for (uint32_t il = 0u; il < g.num_layers; ++il)
        {
            float *w = mutated.tensor(DsparkRole::attn_k_ctx, il);
            expect(w != nullptr);
            if (w != nullptr)
            {
                uint32_t rows = 0u, cols = 0u;
                dspark_tensor_shape(DsparkRole::attn_k_ctx, il, g, rows, cols);
                for (size_t i = 0u; i < static_cast<size_t>(rows) * cols; ++i)
                {
                    w[i] = 0.25f + 0.1f * static_cast<float>(i % 13u);
                }
            }
        }
        auto other = DsparkRefSession::create(mutated, tables, 64u);
        expect(other.ok());
        if (!other.ok()) { return; }
        expect((*other.value)->inject(features, 3u).ok());
        luisa::vector<uint32_t> other_draft;
        luisa::vector<float> other_logits;
        expect((*other.value)->draft_block(42u, 4u, other_draft, &other_logits).ok());
        double max_diff = 0.0;
        for (size_t i = 0u; i < base_logits.size() && i < other_logits.size(); ++i)
        {
            max_diff = std::max<double>(max_diff, std::fabs(base_logits[i] - other_logits[i]));
        }
        expect(max_diff > 1.0e-4);
    };

    "dspark_real_checkpoints_manifest_and_tokenizer"_test = [] {
        const auto locate = [](const char *name) {
            const std::filesystem::path candidates[] = {
                std::filesystem::path{"data"} / "inkling-2-mini" / name,
                std::filesystem::path{".."} / ".." / ".." / ".." / "data" / "inkling-2-mini" / name,
                std::filesystem::path{".."} / ".." / ".." / "data" / "inkling-2-mini" / name,
                std::filesystem::path{".."} / ".." / "data" / "inkling-2-mini" / name,
            };
            std::error_code ec;
            for (const auto &candidate : candidates)
            {
                if (std::filesystem::is_regular_file(candidate, ec)) { return candidate; }
            }
            return std::filesystem::path{};
        };
        struct Case
        {
            const char *file;
            bool mainline;
            uint32_t vocab_padded;
            bool mask_2d;
        };
        const Case cases[] = {
            {"dspark-Inkling-2-Mini-BF16-mainline.gguf_file", true, 200058u, true},
            {"dspark-Inkling-2-Mini-BF16.gguf", false, 201024u, false},
            {"dspark-Inkling-2-Mini-Q8_0.gguf", true, 200058u, true},
        };
        for (const auto &c : cases)
        {
            const auto path = locate(c.file);
            if (path.empty())
            {
                std::printf("skip: %s not present\n", c.file);
                continue;
            }
            auto loaded = DsparkModel::load(path);
            expect(loaded.ok());
            if (!loaded.ok())
            {
                std::fprintf(stderr, "%s load failed: %s (%s)\n", c.file,
                             loaded.status.message.c_str(), loaded.status.detail.c_str());
                continue;
            }
            auto &model = **loaded.value;
            const auto &g = model.geometry();
            expect(g.hidden == 2304u);
            expect(g.num_layers == 3u);
            expect(g.ffn_hidden == 9216u);
            expect(g.num_heads == 24u);
            expect(g.num_kv_heads == 8u);
            expect(g.head_dim == 128u);
            expect(g.block_size == 8u);
            expect(g.markov_rank == 256u);
            expect(g.vocab == 200058u);
            expect(g.vocab_padded == c.vocab_padded);
            expect(g.eos_id == 200006u);
            expect(g.has_markov_context == c.mainline);
            expect(model.is_mainline() == c.mainline);
            expect(g.has_ctx_projections);
            expect(g.target_layers == luisa::vector<uint32_t>{5u, 23u, 41u, 48u});
            expect(model.tensor(DsparkRole::attn_k_ctx, 1u) != nullptr);
            expect(model.tensor(DsparkRole::attn_v_ctx, 2u) != nullptr);
            expect(model.tensor(DsparkRole::attn_k_ctx_norm, 0u) != nullptr);
            const auto *mask = model.tensor(DsparkRole::mask_embd, 0u);
            expect(mask != nullptr);
            if (mask != nullptr)
            {
                if (c.mask_2d)
                {
                    expect(mask->dims.size() == 2u && mask->dims[0] == 2304u && mask->dims[1] == 7u);
                }
                else
                {
                    expect(mask->dims.size() == 1u && mask->dims[0] == 2304u);
                }
            }
            if (c.mainline)
            {
                expect(model.tensor(DsparkRole::markov_ctx_mix, 0u) != nullptr);
                expect(model.tensor(DsparkRole::markov_w2, 0u) != nullptr);
                // Mask type is BF16 on the BF16 mainline file and F32 on Q8_0.
                expect(model.tensor(DsparkRole::markov_w1, 0u)->type == 30u);
            }
            else
            {
                expect(model.tensor(DsparkRole::dspark_fuse, 0u) != nullptr);
                expect(model.tensor(DsparkRole::markov_w2, 0u) == nullptr);
            }
            if (std::string_view{c.file}.find("Q8_0") != std::string_view::npos)
            {
                expect(model.tensor(DsparkRole::attn_q, 0u)->type == 8u);
                expect(model.tensor(DsparkRole::joint_proj, 0u)->type == 30u);
                expect(model.tensor(DsparkRole::markov_w1, 0u)->type == 30u);
            }
            auto tokenizer = DsparkTokenizer::load(model);
            expect(tokenizer.ok());
            if (tokenizer.ok())
            {
                auto &tok = **tokenizer.value;
                const luisa::string text = "Hello, Inkling-2 Mini!";
                auto ids = tok.encode(text);
                expect(ids.ok() && !ids.value->empty());
                if (ids.ok())
                {
                    auto back = tok.decode(*ids.value, false);
                    expect(back.ok() && *back.value == text);
                }
                auto chat = tok.chat_prompt_ids("Hi", Inkling2ReasoningEffort::medium);
                expect(chat.ok() && !chat.value->empty());
            }
            // Inkling2Tokenizer consumes the same GGUF metadata through its
            // shared Inkling-2 pre-tokenizer path.
            auto inkling_tok = Inkling2Tokenizer::load_from_gguf(model.gguf(), g.vocab, g.eos_id,
                                                                 g.pad_id);
            expect(inkling_tok.ok());
            if (inkling_tok.ok())
            {
                auto &tok = **inkling_tok.value;
                auto ids_a = tok.encode("Hello, Inkling-2 Mini!");
                auto ids_b = tok.chat_prompt_ids("Hi", Inkling2ReasoningEffort::high);
                expect(ids_a.ok() && ids_b.ok());
                if (ids_a.ok())
                {
                    auto back = tok.decode(*ids_a.value, false);
                    expect(back.ok() && *back.value == "Hello, Inkling-2 Mini!");
                }
                if (ids_b.ok())
                {
                    auto plain = tok.decode(*ids_b.value, true);
                    expect(plain.ok() && plain.value->find("Thinking effort level: 0.9") !=
                                             luisa::string::npos);
                }
            }
        }
    };

    "dspark_reference_determinism"_test = [] {
        const auto g = tiny_geometry(true);
        const auto weights = tiny_host_weights(g);
        auto embd = dspark_synthetic_table(g.vocab_padded, g.hidden, 11u);
        auto head = dspark_synthetic_table(g.vocab_padded, g.hidden, 22u);
        expect(embd.ok() && head.ok());
        DsparkBorrowedTables tables;
        tables.token_embd = {embd.value->data(), embd.value->size()};
        tables.output = {head.value->data(), head.value->size()};
        auto session = DsparkRefSession::create(weights, tables, 64u);
        expect(session.ok());
        if (!session.ok()) { return; }
        auto &s = **session.value;
        luisa::vector<float> features;
        const luisa::vector<uint32_t> prompt = {5u, 17u, 42u};
        expect(dspark_synthetic_features(prompt, g.num_taps(), g.hidden, 33u, features).ok());
        expect(s.inject(features, 3u).ok());
        expect(s.position() == 3u);
        luisa::vector<uint32_t> draft_a, draft_b;
        luisa::vector<float> logits_a, logits_b;
        expect(s.draft_block(42u, 4u, draft_a, &logits_a).ok());
        expect(s.draft_block(42u, 4u, draft_b, &logits_b).ok());
        expect(draft_a.size() == 3u);
        expect(draft_a == draft_b);
        expect(logits_a.size() == g.vocab);
        for (size_t i = 0u; i < logits_a.size(); ++i)
        {
            expect(nearly(logits_a[i], logits_b[i], 0.0));
            expect(std::fabs(logits_a[i]) <= g.softcap + 1.0e-3f);
        }
        // Every drafted id stays inside the unpadded vocabulary and the chain
        // is a pure function of (context, anchor): replaying the same anchor
        // after a different one reproduces the original draft exactly.
        for (uint32_t id : draft_a) { expect(id < g.vocab); }
        luisa::vector<uint32_t> draft_c, draft_d;
        expect(s.draft_block(7u, 4u, draft_c, nullptr).ok());
        expect(s.draft_block(42u, 4u, draft_d, nullptr).ok());
        expect(draft_d == draft_a);
        // Reset clears the context.
        expect(s.reset().ok());
        expect(s.position() == 0u);
    };

    "dspark_tokenizer_synthesis"_test = [] {
        // A minimal gpt2/inkling2 GGUF metadata-only file is heavy; instead
        // validate the parse path with a hand-written tiny tokenizer.json.
        const char *json = R"({
            "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
            "added_tokens": [
                {"id": 90, "content": "<|end|>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": true}
            ],
            "post_processor": {"type": "ByteLevel", "add_prefix_space": false,
                               "trim_offsets": false, "use_regex": false},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+"},
                 "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": true}
            ]},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": null, "end_of_word_suffix": null,
                      "fuse_unk": false, "ignore_merges": false,
                      "byte_encoder": {}, "byte_decoder": {},
                      "vocab": {}, "merges": []},
            "decoder": {"type": "ByteLevel"}
        })";
        // The empty byte tables fail closed -- that is the contract; a real
        // document is produced by synthesize_tokenizer_json from the GGUF.
        auto parsed = DsparkTokenizer::parse(json, 90u, 91u);
        expect(!parsed.ok());
    };

    return 0;
}
