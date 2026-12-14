// Inkling-2-Mini DSpark drafter -- device end-to-end parity test.
//
// Runs the REAL device engine (packed BF16 / Q8_0 / mixed storage) against the
// FP64 host reference on tiny deterministic checkpoints and on the real
// data/inkling-2-mini/dspark-* files when present:
//  - mainline BF16/Q8_0 host weights;
//  - Unsloth variant (mask_rows == 1, attn_k_ctx / attn_v_ctx / attn_k_ctx_norm);
//  - mixed Q8_0 projections + BF16 Markov head GGUF (native preservation);
//  - large vocabulary (>65535) folded-grid dispatch;
//  - partial-chunk and 65-token inject;
//  - coupled target tap capture + shared packed borrowed tables;
//  - real data/inkling-2-mini/ checkpoints vs the FP64 reference.
// Usage: test_inkling2_dspark_e2e <backend> (dx|vk|cuda).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string_view>
#include <system_error>

#include <luisa/core/stl/vector.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/dtypes.h"
#include "inference/inkling_2_mini/inkling2_dspark_engine.h"
#include "inference/inkling_2_mini/inkling2_dspark_model.h"
#include "inference/inkling_2_mini/inkling2_dspark_reference.h"
#include "inference/inkling_2_mini/inkling2_dspark_tokenizer.h"
#include "inference/inkling_2_mini/inkling2_engine.h"
#include "inference/inkling_2_mini/inkling2_mock.h"

using namespace luisa;
using namespace luisa::inkling2;

namespace
{

int failures = 0;

void check(bool ok, const char *what)
{
    if (!ok)
    {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
    else
    {
        std::printf("ok: %s\n", what);
    }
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

[[nodiscard]] DsparkGeometry tiny_geometry(bool mainline = true)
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
            if (dspark_role_is_dense_f32(role) && cols == g.hidden && rows == 1u &&
                role != DsparkRole::markov_ctx_mix && role != DsparkRole::ctx_mix)
            {
                for (uint32_t i = 0u; i < cols; ++i) { dst[i] = 1.0f + dst[i] * 0.2f; }
            }
        }
    }
    return w;
}

// Fast deterministic FP32 borrowed table: one hashed 256-row tile replicated
// with finite per-row sign/offset tags (avoids hashing 463M entries per table).
[[nodiscard]] luisa::vector<float> fast_synthetic_fp32(uint32_t rows, uint32_t cols,
                                                      uint64_t seed)
{
    const uint32_t tile_rows = std::min(rows, 256u);
    auto tile = dspark_synthetic_table(tile_rows, cols, seed);
    if (!tile.ok())
    {
        std::fprintf(stderr, "synthetic table failed\n");
        std::abort();
    }
    luisa::vector<float> out(static_cast<size_t>(rows) * cols);
    for (uint32_t row0 = 0u; row0 < rows; row0 += tile_rows)
    {
        const uint32_t count = std::min(tile_rows, rows - row0);
        std::memcpy(out.data() + static_cast<size_t>(row0) * cols, tile.value->data(),
                    static_cast<size_t>(count) * cols * sizeof(float));
        if (row0 != 0u && cols != 0u)
        {
            out[static_cast<size_t>(row0) * cols] =
                -out[static_cast<size_t>(row0) * cols] + 1.0e-4f * static_cast<float>(row0 % 97u);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 writer for synthetic dflash checkpoints.
// ---------------------------------------------------------------------------
struct Writer
{
    luisa::vector<std::byte> bytes;
    void u8(uint8_t v) { bytes.push_back(static_cast<std::byte>(v)); }
    void u32(uint32_t v) { for (uint32_t i = 0u; i < 4u; ++i) { u8(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu)); } }
    void u64(uint64_t v) { for (uint32_t i = 0u; i < 8u; ++i) { u8(static_cast<uint8_t>((v >> (8u * i)) & 0xFFu)); } }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void f32(float v) { uint32_t bits = 0u; std::memcpy(&bits, &v, 4u); u32(bits); }
    void str(luisa::string_view text) { u64(text.size()); for (char c : text) { u8(static_cast<uint8_t>(c)); } }
    void pad(uint64_t alignment) { while (bytes.size() % alignment != 0u) { u8(0u); } }
};

struct TestTensor
{
    luisa::string name;
    luisa::vector<uint64_t> dims;
    uint32_t type{0u};
    luisa::vector<uint8_t> payload;
};

void encode_payload(TestTensor &t, const float *values, size_t count)
{
    if (t.type == 0u)
    {
        t.payload.resize(count * 4u);
        std::memcpy(t.payload.data(), values, count * 4u);
    }
    else if (t.type == 30u)
    {
        t.payload.resize(count * 2u);
        for (size_t i = 0u; i < count; ++i)
        {
            const uint16_t bits = luisa::inference::f32_to_bf16(values[i]);
            t.payload[i * 2u] = static_cast<uint8_t>(bits & 0xFFu);
            t.payload[i * 2u + 1u] = static_cast<uint8_t>(bits >> 8u);
        }
    }
    else if (t.type == 8u)
    {
        const size_t blocks = count / 32u;
        t.payload.resize(blocks * 34u);
        for (size_t b = 0u; b < blocks; ++b)
        {
            float max_abs = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) { max_abs = std::max(max_abs, std::fabs(values[b * 32u + i])); }
            const float scale = max_abs / 127.0f;
            const uint16_t scale_bits = luisa::inference::f32_to_fp16(scale);
            uint8_t *block = t.payload.data() + b * 34u;
            block[0] = static_cast<uint8_t>(scale_bits & 0xFFu);
            block[1] = static_cast<uint8_t>(scale_bits >> 8u);
            const float decoded = luisa::inference::fp16_to_f32(scale_bits);
            const float inv = decoded > 0.0f ? 1.0f / decoded : 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i)
            {
                int code = static_cast<int>(std::lrint(values[b * 32u + i] * inv));
                code = std::max(-127, std::min(127, code));
                block[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(code));
            }
        }
    }
}

[[nodiscard]] luisa::vector<TestTensor> build_test_tensors(const DsparkGeometry &g,
                                                           const DsparkHostWeights &w,
                                                           bool mixed_native, uint32_t uniform_type)
{
    luisa::vector<TestTensor> tensors;
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? g.num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            uint32_t rows = 0u, cols = 0u;
            if (!dspark_tensor_shape(role, s, g, rows, cols)) { continue; }
            const float *values = w.tensor(role, s);
            if (values == nullptr) { continue; }
            if (role == DsparkRole::markov_w1) { rows = w.markov_w1_rows; }
            TestTensor t;
            // name built explicitly below
            luisa::string_view gguf_stem;
            switch (role)
            {
                case DsparkRole::output_norm: gguf_stem = "output_norm.weight"; break;
                case DsparkRole::token_embd_norm: gguf_stem = "token_embd_norm.weight"; break;
                case DsparkRole::mask_embd: gguf_stem = "mask_embd.weight"; break;
                case DsparkRole::markov_w1: gguf_stem = "markov_w1.weight"; break;
                case DsparkRole::markov_w2: gguf_stem = "markov_w2.weight"; break;
                case DsparkRole::markov_w2_bias: gguf_stem = "markov_w2.bias"; break;
                case DsparkRole::markov_ctx_mix: gguf_stem = "markov_ctx_mix.weight"; break;
                case DsparkRole::markov_ctx_norm: gguf_stem = "markov_ctx_norm.weight"; break;
                case DsparkRole::joint_proj: gguf_stem = "joint_proj.weight"; break;
                case DsparkRole::joint_proj_bias: gguf_stem = "joint_proj.bias"; break;
                case DsparkRole::dspark_fuse: gguf_stem = "dspark_fuse.weight"; break;
                case DsparkRole::dspark_norm: gguf_stem = "dspark_norm.weight"; break;
                case DsparkRole::dspark_hidden_out_w: gguf_stem = "dspark_hidden_out.weight"; break;
                case DsparkRole::dspark_hidden_out_b: gguf_stem = "dspark_hidden_out.bias"; break;
                case DsparkRole::attn_norm: gguf_stem = "attn_norm.weight"; break;
                case DsparkRole::attn_q: gguf_stem = "attn_q.weight"; break;
                case DsparkRole::attn_k: gguf_stem = "attn_k.weight"; break;
                case DsparkRole::attn_v: gguf_stem = "attn_v.weight"; break;
                case DsparkRole::attn_o: gguf_stem = "attn_output.weight"; break;
                case DsparkRole::attn_q_norm: gguf_stem = "attn_q_norm.weight"; break;
                case DsparkRole::attn_k_norm: gguf_stem = "attn_k_norm.weight"; break;
                case DsparkRole::ffn_norm: gguf_stem = "ffn_norm.weight"; break;
                case DsparkRole::ffn_gate: gguf_stem = "ffn_gate.weight"; break;
                case DsparkRole::ffn_up: gguf_stem = "ffn_up.weight"; break;
                case DsparkRole::ffn_down: gguf_stem = "ffn_down.weight"; break;
                case DsparkRole::ctx_mix: gguf_stem = "ctx_mix.weight"; break;
                case DsparkRole::ctx_norm: gguf_stem = "ctx_norm.weight"; break;
                case DsparkRole::attn_k_ctx: gguf_stem = "attn_k_ctx.weight"; break;
                case DsparkRole::attn_v_ctx: gguf_stem = "attn_v_ctx.weight"; break;
                case DsparkRole::attn_k_ctx_norm: gguf_stem = "attn_k_ctx_norm.weight"; break;
                case DsparkRole::dflare_norm: gguf_stem = "dflare_norm.weight"; break;
                default: break;
            }
            if (per_layer)
            {
                t.name = luisa::string{"blk."};
                t.name += std::to_string(s).c_str();
                t.name += ".";
                t.name += gguf_stem;
            }
            else
            {
                t.name = luisa::string{gguf_stem};
            }
            const bool dense = dspark_role_is_dense_f32(role);
            if (dense)
            {
                t.type = 0u;
            }
            else if (role == DsparkRole::mask_embd)
            {
                t.type = (uniform_type == 30u || mixed_native) ? 30u : 0u;
            }
            else if (mixed_native)
            {
                const bool markov = role == DsparkRole::markov_w1 || role == DsparkRole::markov_w2 ||
                                    role == DsparkRole::joint_proj;
                t.type = markov ? 30u : 8u;
            }
            else
            {
                t.type = uniform_type;
            }
            const bool is_vector = rows == 1u || role == DsparkRole::markov_w2_bias;
            if (is_vector) { t.dims = {cols}; }
            else { t.dims = {cols, rows}; }
            encode_payload(t, values, static_cast<size_t>(rows) * cols);
            tensors.push_back(std::move(t));
        }
    }
    return tensors;
}

struct MetaKv
{
    luisa::string key;
    uint32_t type;
    luisa::string str;
    uint64_t u64{0u};
    float f32{0.0f};
    luisa::vector<int32_t> i32arr;
    luisa::vector<uint8_t> boolarr;
};

[[nodiscard]] std::filesystem::path write_dspark_gguf(const DsparkGeometry &g,
                                                     const DsparkHostWeights &w,
                                                     bool mixed_native, uint32_t uniform_type,
                                                     const char *filename)
{
    const auto tensors = build_test_tensors(g, w, mixed_native, uniform_type);
    Writer meta;
    meta.u32(0x46554747u);
    meta.u32(3u);
    meta.u64(tensors.size());
    luisa::vector<MetaKv> kvs;
    const auto add_str = [&](const char *k, luisa::string v) { kvs.push_back({k, 8u, std::move(v), 0u, 0.0f, {}, {}}); };
    const auto add_u32 = [&](const char *k, uint64_t v) { kvs.push_back({k, 4u, {}, v, 0.0f, {}, {}}); };
    const auto add_f32 = [&](const char *k, float v) { kvs.push_back({k, 6u, {}, 0u, v, {}, {}}); };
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
    kvs.push_back({"dflash.target_layers", 9u, {}, 0u, 0.0f,
                   {static_cast<int32_t>(g.target_layers[0]), static_cast<int32_t>(g.target_layers[1])}, {}});
    kvs.push_back({"dflash.attention.sliding_window_pattern", 9u, {}, 0u, 0.0f, {}, g.layer_is_swa});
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
    Writer data;
    luisa::vector<uint64_t> offsets;
    for (const auto &t : tensors)
    {
        offsets.push_back(data.bytes.size());
        for (auto b : t.payload) { data.bytes.push_back(static_cast<std::byte>(b)); }
        data.pad(32u);
    }
    size_t cursor = info_start;
    for (size_t i = 0u; i < tensors.size(); ++i)
    {
        uint64_t len = 0u;
        std::memcpy(&len, meta.bytes.data() + cursor, 8u);
        cursor += 8u + len;
        uint32_t nd = 0u;
        std::memcpy(&nd, meta.bytes.data() + cursor, 4u);
        cursor += 4u + 8u * nd + 4u;
        const uint64_t off = offsets[i];
        std::memcpy(meta.bytes.data() + cursor, &off, 8u);
        cursor += 8u;
    }
    auto path = std::filesystem::temp_directory_path() / filename;
    std::FILE *f = std::fopen(path.string().c_str(), "wb");
    if (f != nullptr)
    {
        std::fwrite(meta.bytes.data(), 1, meta.bytes.size(), f);
        std::fwrite(data.bytes.data(), 1, data.bytes.size(), f);
        std::fclose(f);
    }
    return path;
}

[[nodiscard]] std::filesystem::path find_data_file(const char *name)
{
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
    return {};
}

void run_format(compute::Device &device, compute::Stream &stream, const DsparkHostWeights &weights,
                const DsparkBorrowedTables &tables, Inkling2WeightFormat format, const char *tag)
{
    const auto &g = weights.geometry;
    const char *format_name = format == Inkling2WeightFormat::bf16 ? "bf16" : "q8_0";
    DsparkEngineOptions options;
    options.format = format;
    options.max_context = 64u;
    auto engine = DsparkEngine::create_from_host(device, stream, weights, tables, options);
    check(engine.ok(), "engine create");
    if (!engine.ok())
    {
        std::fprintf(stderr, "  %s/%s (%s)\n", tag, format_name, engine.status.message.c_str(),
                     engine.status.detail.c_str());
        return;
    }
    auto ref = DsparkRefSession::create(weights, tables, 64u);
    check(ref.ok(), "reference create");
    if (!ref.ok()) { return; }
    const luisa::vector<uint32_t> prompt = {5u, 17u, 42u};
    luisa::vector<float> features;
    check(dspark_synthetic_features(prompt, g.num_taps(), g.hidden, 33u, features).ok(),
          "synthetic features");
    check((*engine.value)->inject(features, 3u).ok(), "device inject");
    check((*ref.value)->inject(features, 3u).ok(), "reference inject");
    luisa::vector<uint32_t> dev_draft, ref_draft;
    luisa::vector<float> dev_logits, ref_logits;
    check((*engine.value)->draft_block(42u, 4u, dev_draft, &dev_logits).ok(), "device draft");
    check((*ref.value)->draft_block(42u, 4u, ref_draft, &ref_logits).ok(), "reference draft");
    check(dev_draft.size() == 3u, "draft size");
    if (format == Inkling2WeightFormat::bf16)
    {
        check(dev_draft == ref_draft, "bf16 greedy ids match the FP64 reference");
        double max_diff = 0.0;
        for (size_t i = 0u; i < ref_logits.size() && i < dev_logits.size(); ++i)
        {
            max_diff = std::max<double>(max_diff, std::fabs(dev_logits[i] - ref_logits[i]));
        }
        std::printf("  %s %s logits max_diff=%.5f\n", tag, format_name, max_diff);
        check(max_diff < 0.05, "bf16 logits within tolerance");
    }
    else
    {
        bool finite = true;
        for (float v : dev_logits)
        {
            finite = finite && std::isfinite(v) && std::fabs(v) <= g.softcap + 1.0e-2f;
        }
        check(finite, "q8_0 logits finite and softcap-bounded");
        luisa::vector<uint32_t> again;
        check((*engine.value)->draft_block(42u, 4u, again, nullptr).ok(), "q8_0 repeat draft");
        check(again == dev_draft, "q8_0 deterministic");
    }
    luisa::vector<float> anchor;
    check((*engine.value)->anchor_logits(anchor).ok(), "anchor logits");
    check(anchor.size() == g.vocab, "anchor logits size");
}

// Target geometry matching the tiny drafter geometry (hidden=64, vocab 96/128).
[[nodiscard]] Inkling2Geometry tiny_target_geometry()
{
    Inkling2Geometry g;
    g.hidden_size = 64u;
    g.num_physical_layers = 4u;
    g.loop_core_start = 2u;
    g.loop_core_end = 4u;
    g.loop_num_passes = 2u;
    g.loop_gate_rank = 16u;
    g.loop_varying = false;
    g.attn_res_block_size = 2u;
    g.num_attention_heads = 2u;
    g.num_kv_heads = 1u;
    g.head_dim = 32u;
    g.sliding_window_size = 16u;
    g.layer_is_swa.assign(g.num_physical_layers, 1u);
    for (uint32_t ip = 0u; ip < g.num_physical_layers; ++ip)
    {
        g.layer_is_swa[ip] = (ip % g.attn_res_block_size == g.attn_res_block_size - 1u) ? 0u : 1u;
    }
    g.d_rel = 8u;
    g.rel_extent = 8u;
    g.qk_l2_clip = 22.627417f;
    g.rel_l2_clip = 8.0f;
    g.log_scale_floor = 64u;
    g.log_scale_alpha = 0.1f;
    g.sconv_kernel_size = 4u;
    g.rms_norm_eps = 1.0e-6f;
    g.moe_num_experts = 4u;
    g.moe_top_k = 2u;
    g.moe_intermediate_size = 32u;
    g.situ_beta = 4.0f;
    g.situ_linear_beta = 25.0f;
    g.route_scale = 8.0f;
    g.vocab_size_padded = 128u;
    g.vocab_size_unpadded = 96u;
    g.final_logit_softcap = 30.0f;
    g.max_context_native = 256u;
    g.eos_token_id = 90u;
    g.pad_token_id = 91u;
    return g;
}

}// namespace

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char *backend = argc > 1 ? argv[1] : "dx";
    compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    std::printf("backend: %s\n", backend);
    const auto g = tiny_geometry(true);
    const auto weights = tiny_host_weights(g);
    auto embd = fast_synthetic_fp32(g.vocab_padded, g.hidden, 11u);
    auto head = fast_synthetic_fp32(g.vocab_padded, g.hidden, 22u);
    DsparkBorrowedTables tables;
    tables.token_embd = {embd.data(), embd.size()};
    tables.output = {head.data(), head.size()};
    run_format(device, stream, weights, tables, Inkling2WeightFormat::bf16, "mainline");
    run_format(device, stream, weights, tables, Inkling2WeightFormat::q8_0, "mainline");

    // ---- Unsloth variant: mask_rows == 1 + attn_k_ctx/attn_v_ctx -----------
    {
        const auto ug = tiny_geometry(false);
        uint32_t mask_rows = 0u, mask_cols = 0u;
        check(dspark_tensor_shape(DsparkRole::mask_embd, 0u, ug, mask_rows, mask_cols) &&
                  mask_rows == 1u,
              "unsloth mask_embd has a single shared row");
        const auto uw = tiny_host_weights(ug);
        run_format(device, stream, uw, tables, Inkling2WeightFormat::bf16, "unsloth");
    }

    // ---- Partial-chunk / 65-token inject (D5) ------------------------------
    {
        DsparkEngineOptions options;
        options.format = Inkling2WeightFormat::bf16;
        options.max_context = 128u;
        auto engine = DsparkEngine::create_from_host(device, stream, weights, tables, options);
        check(engine.ok(), "inject chunking engine create");
        if (engine.ok())
        {
            const luisa::vector<uint32_t> prompt(65u, 7u);
            luisa::vector<float> features;
            check(dspark_synthetic_features(prompt, g.num_taps(), g.hidden, 55u, features).ok(),
                  "65-token features");
            auto ref = DsparkRefSession::create(weights, tables, 128u);
            check(ref.ok(), "inject chunking reference create");
            if (ref.ok())
            {
                check((*engine.value)->inject(features, 65u).ok(), "inject 65 tokens");
                check((*ref.value)->inject(features, 65u).ok(), "reference inject 65 tokens");
                luisa::vector<uint32_t> d1, d2;
                luisa::vector<float> l1, l2;
                check((*engine.value)->draft_block(11u, 4u, d1, &l1).ok(), "65-token device draft");
                check((*ref.value)->draft_block(11u, 4u, d2, &l2).ok(), "65-token reference draft");
                check(d1 == d2, "65-token greedy ids match");
                double max_diff = 0.0;
                for (size_t i = 0u; i < l1.size() && i < l2.size(); ++i)
                {
                    max_diff = std::max<double>(max_diff, std::fabs(l1[i] - l2[i]));
                }
                std::printf("  65-token inject logits max_diff=%.5f\n", max_diff);
                check(max_diff < 0.05, "65-token logits within tolerance");
            }
        }
    }

    // ---- Mixed GGUF: Q8_0 projections + BF16 Markov head (D7) --------------
    {
        const auto path = write_dspark_gguf(g, weights, true, 0u, "dspark_tiny_mixed.gguf");
        auto loaded = DsparkModel::load(path);
        check(loaded.ok(), "mixed GGUF load");
        if (loaded.ok())
        {
            auto hw = (*loaded.value)->read_host_weights();
            check(hw.ok(), "mixed GGUF host weights");
            if (hw.ok())
            {
                DsparkEngineOptions options;
                options.format = Inkling2WeightFormat::bf16;// native preservation wins
                options.max_context = 64u;
                options.preserve_native_format = true;
                auto engine = DsparkEngine::create(device, stream, **loaded.value, tables, options);
                check(engine.ok(), "mixed engine create");
                if (engine.ok())
                {
                    check((*engine.value)->info().mixed_precision, "mixed storage detected");
                    check(!(*engine.value)->info().requantized, "mixed storage not requantized");
                    check((*engine.value)->info().weight_format == Inkling2WeightFormat::q8_0,
                          "mixed engine primary format is q8_0");
                    auto ref = DsparkRefSession::create(*hw.value, tables, 64u);
                    check(ref.ok(), "mixed reference create");
                    if (ref.ok())
                    {
                        const luisa::vector<uint32_t> prompt = {5u, 17u, 42u};
                        luisa::vector<float> features;
                        check(dspark_synthetic_features(prompt, g.num_taps(), g.hidden, 33u, features).ok(),
                              "mixed features");
                        check((*engine.value)->inject(features, 3u).ok(), "mixed device inject");
                        check((*ref.value)->inject(features, 3u).ok(), "mixed reference inject");
                        luisa::vector<uint32_t> dd, rd;
                        luisa::vector<float> dl, rl;
                        check((*engine.value)->draft_block(42u, 4u, dd, &dl).ok(), "mixed device draft");
                        check((*ref.value)->draft_block(42u, 4u, rd, &rl).ok(), "mixed reference draft");
                        check(dd == rd, "mixed greedy ids match");
                        double max_diff = 0.0;
                        for (size_t i = 0u; i < dl.size() && i < rl.size(); ++i)
                        {
                            max_diff = std::max<double>(max_diff, std::fabs(dl[i] - rl[i]));
                        }
                        std::printf("  mixed logits max_diff=%.5f\n", max_diff);
                        check(max_diff < 0.15, "mixed logits within tolerance");
                    }
                }
            }
        }
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }

    // ---- Large vocabulary (>65535) folded-grid dispatch (D1) ---------------
    {
        auto lg = tiny_geometry(true);
        lg.vocab = 65550u;
        lg.vocab_padded = 65600u;
        const auto lw = tiny_host_weights(lg);
        auto le = fast_synthetic_fp32(lg.vocab_padded, lg.hidden, 11u);
        auto lh = fast_synthetic_fp32(lg.vocab_padded, lg.hidden, 22u);
        DsparkBorrowedTables lt;
        lt.token_embd = {le.data(), le.size()};
        lt.output = {lh.data(), lh.size()};
        DsparkEngineOptions options;
        options.format = Inkling2WeightFormat::bf16;
        options.max_context = 64u;
        auto engine = DsparkEngine::create_from_host(device, stream, lw, lt, options);
        check(engine.ok(), "large-vocab engine create");
        if (engine.ok())
        {
            auto ref = DsparkRefSession::create(lw, lt, 64u);
            check(ref.ok(), "large-vocab reference create");
            if (ref.ok())
            {
                const luisa::vector<uint32_t> prompt = {5u, 17u, 42u};
                luisa::vector<float> features;
                check(dspark_synthetic_features(prompt, lg.num_taps(), lg.hidden, 33u, features).ok(),
                      "large-vocab features");
                check((*engine.value)->inject(features, 3u).ok(), "large-vocab device inject");
                check((*ref.value)->inject(features, 3u).ok(), "large-vocab reference inject");
                luisa::vector<uint32_t> dd, rd;
                luisa::vector<float> dl, rl;
                check((*engine.value)->draft_block(42u, 4u, dd, &dl).ok(), "large-vocab device draft");
                check((*ref.value)->draft_block(42u, 4u, rd, &rl).ok(), "large-vocab reference draft");
                check(dl.size() == lg.vocab && rl.size() == lg.vocab, "large-vocab logits size");
                check(dd == rd, "large-vocab greedy ids match");
                double max_diff = 0.0;
                double tail_max_diff = 0.0;
                uint32_t tail_nonzero = 0u;
                for (uint32_t i = 0u; i < lg.vocab && i < dl.size() && i < rl.size(); ++i)
                {
                    const double d = std::fabs(dl[i] - rl[i]);
                    max_diff = std::max(max_diff, d);
                    if (i >= 65535u)
                    {
                        tail_max_diff = std::max(tail_max_diff, d);
                        if (std::fabs(dl[i]) > 1.0e-4f) { ++tail_nonzero; }
                    }
                }
                std::printf("  large-vocab logits max_diff=%.5f tail(>=65535) max_diff=%.5f nonzero=%u\n",
                            max_diff, tail_max_diff, tail_nonzero);
                check(tail_nonzero > 0u, "large-vocab rows >= 65535 are non-zero");
                check(max_diff < 0.08 && tail_max_diff < 0.08,
                      "large-vocab folded-grid logits match the FP64 reference");
            }
        }
    }

    // ---- Coupled tap capture + shared packed borrowed tables ---------------
    {
        const auto tg = tiny_target_geometry();
        auto mock_result = Inkling2MockCheckpoint::generate(tg);
        check(mock_result.ok(), "coupled mock checkpoint");
        if (mock_result.ok())
        {
            Inkling2EngineOptions eopts;
            eopts.weights.format = Inkling2WeightFormat::bf16;
            eopts.max_context = 64u;
            eopts.max_prefill_chunk = 8u;
            eopts.weights.vram_budget_bytes = 64ull * 1024ull * 1024ull;
            eopts.capture_taps = true;
            eopts.tap_layers = {1u, 3u};
            auto engine = Inkling2Engine::create_from_mock(device, stream, *mock_result.value, eopts);
            check(engine.ok(), "coupled target engine create");
            if (engine.ok())
            {
                auto &target = **engine.value;
                const luisa::vector<uint32_t> prompt = {5u, 17u, 42u};
                luisa::vector<float> logits;
                check(target.prefill(prompt, &logits).ok(), "coupled target prefill");
                luisa::vector<float> features;
                check(target.read_taps(0u, 3u, features).ok(), "coupled read_taps");
                check(features.size() == 3u * 2u * tg.hidden_size, "coupled taps size");
                bool finite = true;
                for (float v : features) { finite = finite && std::isfinite(v); }
                check(finite, "coupled taps finite");
                bool taps_differ = false;
                for (uint32_t h = 0u; h < tg.hidden_size; ++h)
                {
                    if (std::fabs(features[h] - features[tg.hidden_size + h]) > 1.0e-6f)
                    {
                        taps_differ = true;
                        break;
                    }
                }
                check(taps_differ, "coupled taps capture distinct layers");
                const auto *te = target.persistent_tensor(Inkling2TensorRole::token_embd,
                                                          kInkling2GlobalLayer);
                const auto *ou = target.persistent_tensor(Inkling2TensorRole::output,
                                                          kInkling2GlobalLayer);
                check(te != nullptr && ou != nullptr && !te->is_dense && !ou->is_dense,
                      "coupled target exposes packed token_embd/output");
                if (te != nullptr && ou != nullptr && !te->is_dense && !ou->is_dense)
                {
                    DsparkPackedBorrowedTables borrowed;
                    const auto to_packed = [](const Inkling2PersistentTensor *t) {
                        DsparkPackedTable out;
                        out.words = t->data;
                        out.scales = t->scales;
                        out.storage = t->storage;
                        out.group = t->scale_group;
                        out.rows = t->rows;
                        out.cols = t->cols;
                        return out;
                    };
                    borrowed.token_embd = to_packed(te);
                    borrowed.output = to_packed(ou);
                    DsparkEngineOptions dopts;
                    dopts.format = Inkling2WeightFormat::bf16;
                    dopts.max_context = 64u;
                    auto drafter = DsparkEngine::create_from_host_with_packed_tables(
                        device, stream, weights, borrowed, dopts);
                    check(drafter.ok(), "coupled drafter (packed borrowed tables) create");
                    if (drafter.ok())
                    {
                        check((*drafter.value)->info().table_bytes == 0u,
                              "coupled borrowed tables allocate no duplicate copy");
                        check((*drafter.value)->inject(features, 3u).ok(), "coupled drafter inject");
                        luisa::vector<uint32_t> drafted;
                        luisa::vector<float> dl;
                        check((*drafter.value)->draft_block(42u, 4u, drafted, &dl).ok(),
                              "coupled drafter draft");
                        check(drafted.size() == 3u && dl.size() == g.vocab, "coupled draft shapes");
                        bool dfin = true;
                        for (float v : dl) { dfin = dfin && std::isfinite(v); }
                        check(dfin, "coupled draft logits finite");
                    }
                }
            }
        }
    }

    // ---- Real data/inkling-2-mini/ checkpoints ------------------------------
    {
        struct Case
        {
            const char *file;
            bool mainline;
            uint32_t vocab_padded;
        };
        const Case cases[] = {
            {"dspark-Inkling-2-Mini-BF16-mainline.gguf_file", true, 200058u},
            {"dspark-Inkling-2-Mini-BF16.gguf", false, 201024u},
            {"dspark-Inkling-2-Mini-Q8_0.gguf", true, 200058u},
        };
        const bool any_present =
            !find_data_file(cases[0].file).empty() || !find_data_file(cases[1].file).empty() ||
            !find_data_file(cases[2].file).empty();
        if (!any_present)
        {
            std::printf("skip: data/inkling-2-mini not present\n");
        }
        else
        {
            const uint32_t table_rows = 201024u;
            const uint32_t table_cols = 2304u;
            auto real_embd = fast_synthetic_fp32(table_rows, table_cols, 0x1A2B3C4D5E6F7788ull);
            auto real_head = fast_synthetic_fp32(table_rows, table_cols, 0x7788665544332211ull);
            DsparkBorrowedTables real_tables;
            real_tables.token_embd = {real_embd.data(), real_embd.size()};
            real_tables.output = {real_head.data(), real_head.size()};
            luisa::vector<float> mainline_bf16_logits;
            for (const auto &c : cases)
            {
                const auto path = find_data_file(c.file);
                if (path.empty())
                {
                    std::printf("skip: %s not present\n", c.file);
                    continue;
                }
                auto loaded = DsparkModel::load(path);
                check(loaded.ok(), "real checkpoint load");
                if (!loaded.ok())
                {
                    std::fprintf(stderr, "  %s: %s (%s)\n", c.file,
                                 loaded.status.message.c_str(), loaded.status.detail.c_str());
                    continue;
                }
                auto &model = **loaded.value;
                const auto &rg = model.geometry();
                check(rg.has_ctx_projections, "real checkpoint has ctx projections");
                auto tokenizer = DsparkTokenizer::load(model);
                check(tokenizer.ok(), "real checkpoint tokenizer");
                if (!tokenizer.ok()) { continue; }
                auto prompt_ids = (*tokenizer.value)->chat_prompt_ids(
                    "Hi", Inkling2ReasoningEffort::medium);
                check(prompt_ids.ok() && !prompt_ids.value->empty(), "real checkpoint chat prompt");
                if (!prompt_ids.ok()) { continue; }
                constexpr uint32_t max_ctx = 64u;
                luisa::vector<float> features;
                check(dspark_synthetic_features(*prompt_ids.value, rg.num_taps(), rg.hidden,
                                                0x99AABBCCDDEEFF00ull, features)
                          .ok(),
                      "real checkpoint features");
                auto hw = model.read_host_weights();
                check(hw.ok(), "real checkpoint host weights");
                if (!hw.ok()) { continue; }
                auto ref = DsparkRefSession::create(*hw.value, real_tables, max_ctx);
                check(ref.ok(), "real checkpoint reference create");
                if (!ref.ok()) { continue; }
                DsparkEngineOptions options;
                options.format = Inkling2WeightFormat::bf16;
                options.max_context = max_ctx;
                options.preserve_native_format = true;
                const double create_begin = std::clock();
                auto engine = DsparkEngine::create(device, stream, model, real_tables, options);
                const double create_ms =
                    1000.0 * static_cast<double>(std::clock() - create_begin) /
                    static_cast<double>(CLOCKS_PER_SEC);
                check(engine.ok(), "real checkpoint engine create");
                if (!engine.ok())
                {
                    std::fprintf(stderr, "  %s engine: %s (%s)\n", c.file,
                                 engine.status.message.c_str(), engine.status.detail.c_str());
                    continue;
                }
                check(!(*engine.value)->info().requantized, "real checkpoint bit-exact storage");
                check((*engine.value)->inject(features,
                                              static_cast<uint32_t>(prompt_ids.value->size()))
                          .ok(),
                      "real checkpoint device inject");
                check((*ref.value)->inject(features,
                                           static_cast<uint32_t>(prompt_ids.value->size()))
                          .ok(),
                      "real checkpoint reference inject");
                const uint32_t anchor = prompt_ids.value->back();
                // drafts = 4: compare against the FP64 reference.
                const double dev_begin = std::clock();
                luisa::vector<uint32_t> dd4, rd4;
                luisa::vector<float> dl4, rl4;
                check((*engine.value)->draft_block(anchor, 4u, dd4, &dl4).ok(),
                      "real checkpoint device draft 4");
                const double dev_ms = 1000.0 * static_cast<double>(std::clock() - dev_begin) /
                                      static_cast<double>(CLOCKS_PER_SEC);
                const double ref_begin = std::clock();
                check((*ref.value)->draft_block(anchor, 4u, rd4, &rl4).ok(),
                      "real checkpoint reference draft 4");
                const double ref_ms = 1000.0 * static_cast<double>(std::clock() - ref_begin) /
                                      static_cast<double>(CLOCKS_PER_SEC);
                check(dl4.size() == 200058u && rl4.size() == 200058u,
                      "real checkpoint logits size 200058");
                check(dd4.size() == 3u && rd4.size() == 3u, "real checkpoint draft sizes");
                check(dd4 == rd4, "real checkpoint greedy ids match the FP64 reference");
                bool finite = true;
                double max_diff = 0.0;
                double tail_max_diff = 0.0;
                uint32_t tail_nonzero = 0u;
                for (uint32_t i = 0u; i < dl4.size() && i < rl4.size(); ++i)
                {
                    finite = finite && std::isfinite(dl4[i]);
                    const double d = std::fabs(dl4[i] - rl4[i]);
                    max_diff = std::max(max_diff, d);
                    if (i >= 65535u)
                    {
                        tail_max_diff = std::max(tail_max_diff, d);
                        if (std::fabs(dl4[i]) > 1.0e-4f) { ++tail_nonzero; }
                    }
                }
                std::printf("  %s create=%.0f ms draft4 dev=%.0f ms ref=%.0f ms max_diff=%.5f "
                            "tail_max_diff=%.5f tail_nonzero=%u ids=[%u %u %u]\n",
                            c.file, create_ms, dev_ms, ref_ms, max_diff, tail_max_diff,
                            tail_nonzero, dd4.empty() ? 0u : dd4[0], dd4.size() > 1u ? dd4[1] : 0u,
                            dd4.size() > 2u ? dd4[2] : 0u);
                check(finite, "real checkpoint logits finite across 200058 entries");
                check(tail_nonzero > 1000u, "real checkpoint vocab rows >= 65535 are non-zero");
                check(max_diff < 0.5 && tail_max_diff < 0.5,
                      "real checkpoint logits match the FP64 reference");
                // drafts = 8 (full block) device smoke: finite logits too.
                luisa::vector<uint32_t> dd8;
                luisa::vector<float> dl8;
                check((*engine.value)->draft_block(anchor, 8u, dd8, &dl8).ok(),
                      "real checkpoint device draft 8");
                check(dd8.size() == 7u, "real checkpoint draft 8 size");
                bool fin8 = dl8.size() == 200058u;
                for (float v : dl8) { fin8 = fin8 && std::isfinite(v); }
                check(fin8, "real checkpoint draft 8 logits finite");
                if (c.mainline && std::string_view{c.file}.find("BF16") != std::string_view::npos)
                {
                    mainline_bf16_logits = dl4;
                }
                else if (c.mainline && !mainline_bf16_logits.empty() && dl4.size() == 200058u)
                {
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0u; i < dl4.size(); ++i)
                    {
                        dot += static_cast<double>(mainline_bf16_logits[i]) * dl4[i];
                        na += static_cast<double>(mainline_bf16_logits[i]) * mainline_bf16_logits[i];
                        nb += static_cast<double>(dl4[i]) * dl4[i];
                    }
                    const double cosine = dot / std::sqrt(std::max(na * nb, 1.0e-30));
                    std::printf("  cross-variant cosine(BF16 mainline, Q8_0 mainline)=%.5f\n",
                                cosine);
                    check(cosine > 0.9, "cross-variant mainline logits consistent");
                }
            }
        }
    }

    if (failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);
}
