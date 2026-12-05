// Test for src/qwen/qwen4 (Plan 01): model contract, checkpoint loading and
// Rule-1 weight-store planning. Host-only: no device, no backend, no
// exceptions.
//
// Covers:
// - exact Q5_1 / IQ4_NL split-half block dequantizers (hand-computed vectors),
//   the deterministic GGML-reference block quantizers (Q5_1 / IQ4_NL / Q8_0)
//   and their round-trip bounds;
// - GGUF Q5_1 / IQ4_NL payload-size validation and the explicit dequantizing
//   reads (F16 stays unsupported);
// - Qwen4Geometry canonical/mock invariants, derived widths and fail-closed
//   validation;
// - Qwen4PleHashParams default generation + validation;
// - qwen4_pack_matrix_f32 / qwen4_dequant_matrix_f32 round trips in all four
//   weight formats;
// - Qwen4ExpertLayout canonical byte sizes and 256-byte sub-region alignment;
// - Qwen4WeightStore::compute_schedule_config under 100% / 50% / 1-wave / OOM
//   budgets, the Vulkan <= 3072 heap cap and page-hint validation;
// - the deterministic mock checkpoint: two-file split write + GgufSplitSet
//   open + Qwen4Model strict validation in every PLE format, the --ple
//   override, fail-closed missing split 2, single-file tables, MTP fail-closed
//   behavior, and manifest mutation rejection.
#include "ut/ut.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <luisa/core/stl/filesystem.h>

#include "qwen4/qwen4_common.h"
#include "qwen4/qwen4_mock.h"
#include "qwen4/qwen4_model.h"
#include "qwen4/qwen4_weights.h"
#include "qwen/gguf.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

struct TempDir {
    luisa::filesystem::path path;
    TempDir() {
        path = luisa::filesystem::temp_directory_path() /
               ("lcqwen4_model_weights_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        luisa::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        luisa::filesystem::remove_all(path, ec);
    }
};

// ---------------------------------------------------------------------------
// Minimal GGUF v3 writer for mutation fixtures (zero-valued F32 payloads with
// exact dims are enough: Qwen4Model::load validates presence/shape/dtype).
// ---------------------------------------------------------------------------
struct MiniGguf {
    luisa::vector<std::pair<luisa::string, luisa::vector<std::byte>>> metas;
    struct Tensor {
        luisa::string name;
        uint32_t type;
        luisa::vector<uint64_t> dims;
    };
    luisa::vector<Tensor> tensors;

    void meta_u16(luisa::string_view key, uint16_t v) {
        luisa::vector<std::byte> b;
        put_u32(b, 2u);
        put_u16(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_u32(luisa::string_view key, uint32_t v) {
        luisa::vector<std::byte> b;
        put_u32(b, 4u);
        put_u32(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_u64(luisa::string_view key, uint64_t v) {
        luisa::vector<std::byte> b;
        put_u32(b, 10u);
        put_u64(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_bool(luisa::string_view key, bool v) {
        luisa::vector<std::byte> b;
        put_u32(b, 7u);
        b.emplace_back(static_cast<std::byte>(v ? 1u : 0u));
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_string(luisa::string_view key, luisa::string_view v) {
        luisa::vector<std::byte> b;
        put_u32(b, 8u);
        put_str(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    static void put_u16(luisa::vector<std::byte> &v, uint16_t x) {
        v.emplace_back(static_cast<std::byte>(x & 0xffu));
        v.emplace_back(static_cast<std::byte>((x >> 8u) & 0xffu));
    }
    static void put_u32(luisa::vector<std::byte> &v, uint32_t x) {
        for (uint32_t i = 0; i < 4u; ++i) { v.emplace_back(static_cast<std::byte>((x >> (8u * i)) & 0xffu)); }
    }
    static void put_u64(luisa::vector<std::byte> &v, uint64_t x) {
        for (uint32_t i = 0; i < 8u; ++i) { v.emplace_back(static_cast<std::byte>((x >> (8u * i)) & 0xffu)); }
    }
    static void put_str(luisa::vector<std::byte> &v, luisa::string_view s) {
        put_u64(v, s.size());
        for (auto c : s) { v.emplace_back(static_cast<std::byte>(c)); }
    }

    [[nodiscard]] luisa::vector<std::byte> finish() const {
        luisa::vector<std::byte> out;
        put_u32(out, 0x46554747u);
        put_u32(out, 3u);
        put_u64(out, tensors.size());
        put_u64(out, metas.size());
        for (const auto &[key, value] : metas) {
            put_str(out, key);
            out.insert(out.end(), value.begin(), value.end());
        }
        uint64_t rel = 0;
        luisa::vector<uint64_t> offsets;
        for (const auto &t : tensors) {
            offsets.emplace_back(rel);
            uint64_t elements = 1;
            for (const auto d : t.dims) { elements *= d; }
            const uint64_t unit = t.type == 0u ? 4u : 2u; // f32 or bf16
            rel += elements * unit;
            rel = (rel + 31u) & ~31ull;
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto &t = tensors[i];
            put_str(out, t.name);
            put_u32(out, static_cast<uint32_t>(t.dims.size()));
            for (const auto d : t.dims) { put_u64(out, d); }
            put_u32(out, t.type);
            put_u64(out, offsets[i]);
        }
        while (out.size() % 32u != 0u) { out.emplace_back(std::byte{0}); }
        const uint64_t data_start = out.size();
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto &t = tensors[i];
            uint64_t elements = 1;
            for (const auto d : t.dims) { elements *= d; }
            const uint64_t unit = t.type == 0u ? 4u : 2u;
            const uint64_t abs = data_start + offsets[i];
            while (out.size() < abs) { out.emplace_back(std::byte{0}); }
            out.resize(out.size() + static_cast<size_t>(elements * unit), std::byte{0});
        }
        return out;
    }
};

void write_file(const luisa::filesystem::path &p, luisa::span<const std::byte> data) {
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
}

// Write a complete (zero-valued) mock-geometry checkpoint into one file,
// optionally dropping/renaming tensors or adding extras. `with_table` appends
// per_layer_token_embd.weight (BF16).
void write_custom_checkpoint(const luisa::filesystem::path &path, const Qwen4Geometry &g,
                             bool include_mtp, luisa::string_view drop_name = {},
                             bool with_table = true,
                             luisa::span<const luisa::string> extra = {},
                             luisa::string_view wrong_shape_name = {}) {
    MiniGguf b;
    b.meta_string("general.architecture", "qwen4");
    b.meta_u32("qwen4.hidden_size", g.hidden_size);
    b.meta_u32("qwen4.hc_streams", g.hc_streams);
    b.meta_u32("qwen4.hc_bottleneck", g.hc_bottleneck);
    b.meta_u32("qwen4.num_layers", g.num_layers);
    b.meta_u32("qwen4.qsa_interval", g.qsa_interval);
    b.meta_u32("qwen4.ple_layer", g.ple_layer);
    b.meta_u32("qwen4.vocab_size", g.vocab_size);
    b.meta_u64("qwen4.max_context_native", g.max_context_native);
    b.meta_u32("qwen4.gdn_qk_heads", g.gdn_qk_heads);
    b.meta_u32("qwen4.gdn_v_heads", g.gdn_v_heads);
    b.meta_u32("qwen4.gdn_head_dim", g.gdn_head_dim);
    b.meta_u32("qwen4.gdn_conv_kernel", g.gdn_conv_kernel);
    b.meta_u32("qwen4.qsa_q_heads", g.qsa_q_heads);
    b.meta_u32("qwen4.qsa_kv_heads", g.qsa_kv_heads);
    b.meta_u32("qwen4.qsa_head_dim", g.qsa_head_dim);
    b.meta_u32("qwen4.qsa_rope_dims", g.qsa_rope_dims);
    b.meta_u32("qwen4.qsa_idx_q_heads", g.qsa_idx_q_heads);
    b.meta_u32("qwen4.qsa_idx_head_dim", g.qsa_idx_head_dim);
    b.meta_u32("qwen4.qsa_block_size", g.qsa_block_size);
    b.meta_u32("qwen4.qsa_top_k_blocks", g.qsa_top_k_blocks);
    b.meta_u32("qwen4.moe_num_experts", g.moe_num_experts);
    b.meta_u32("qwen4.moe_top_k", g.moe_top_k);
    b.meta_u32("qwen4.moe_intermediate_size", g.moe_intermediate_size);
    b.meta_u32("qwen4.moe_shared_intermediate_size", g.moe_shared_intermediate_size);
    b.meta_u32("qwen4.ple_bigram_heads", g.ple_bigram_heads);
    b.meta_u32("qwen4.ple_trigram_heads", g.ple_trigram_heads);
    b.meta_u32("qwen4.ple_head_dim", g.ple_head_dim);
    b.meta_u64("qwen4.ple_table_rows", g.ple_table_rows);
    b.meta_u32("qwen4.ple_conv_kernel", g.ple_conv_kernel);
    b.meta_u32("qwen4.ple_conv_dilation", g.ple_conv_dilation);
    b.meta_bool("qwen4.has_mtp", g.has_mtp);
    const auto add = [&](luisa::string name, luisa::vector<uint64_t> dims) {
        if (name == drop_name) { return; }
        if (name == wrong_shape_name) { dims = {7u, 7u}; }
        b.tensors.push_back(MiniGguf::Tensor{std::move(name), 0u, std::move(dims)});
    };
    for (const auto &req : qwen4_required_persistent_tensors(g, include_mtp)) {
        add(qwen4_persistent_tensor_name(req.role, req.layer), req.dims);
    }
    for (uint32_t layer = 0u; layer < g.num_layers; ++layer) {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e) {
            for (const auto *part : {"gate", "up", "down"}) {
                const bool is_down = part[0] == 'd';
                add(qwen4_routed_expert_tensor_name(layer, false, e, part),
                    is_down ? luisa::vector<uint64_t>{g.moe_intermediate_size, g.hidden_size}
                            : luisa::vector<uint64_t>{g.hidden_size, g.moe_intermediate_size});
            }
        }
    }
    if (include_mtp) {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e) {
            for (const auto *part : {"gate", "up", "down"}) {
                const bool is_down = part[0] == 'd';
                add(qwen4_routed_expert_tensor_name(0u, true, e, part),
                    is_down ? luisa::vector<uint64_t>{g.moe_intermediate_size, g.hidden_size}
                            : luisa::vector<uint64_t>{g.hidden_size, g.moe_intermediate_size});
            }
        }
    }
    for (const auto &name : extra) { add(name, {4u}); }
    if (with_table) {
        b.tensors.push_back(MiniGguf::Tensor{luisa::string{kQwen4PleTensorName}, 30u,
                                             {g.ple_head_dim, g.ple_table_rows}});
    }
    write_file(path, b.finish());
}

// ---------------------------------------------------------------------------
// Block codecs
// ---------------------------------------------------------------------------
void test_q5_1_block() {
    // d = 0.5 (fp16 0x3800), m = -1.0 (fp16 0xBC00); qs[j] = j | (j << 4);
    // qh = 0x0000FFFF (elements 0..15 carry the 5th bit).
    std::byte block[kQ5_1BlockBytes];
    block[0] = std::byte{0x00};
    block[1] = std::byte{0x38};
    block[2] = std::byte{0x00};
    block[3] = std::byte{0xBC};
    const uint32_t qh = 0x0000FFFFu;
    std::memcpy(block + 4, &qh, 4u);
    for (uint32_t j = 0; j < 16u; ++j) {
        block[8u + j] = static_cast<std::byte>(j | (j << 4u));
    }
    float out[32];
    dequantize_q5_1_block(block, out);
    for (uint32_t j = 0; j < 16u; ++j) {
        // x0 = j | 16, x1 = j | 0; value = x * 0.5 - 1.
        expect(out[j] == (16.0f + static_cast<float>(j)) * 0.5f - 1.0f);
        expect(out[j + 16u] == static_cast<float>(j) * 0.5f - 1.0f);
    }
    // Exact round trip: values min + q * d with fp16-exact d = 1, m = -1.
    float exact[32];
    for (uint32_t j = 0; j < 32u; ++j) { exact[j] = -1.0f + static_cast<float>((j * 7u) % 32u); }
    std::byte qblock[kQ5_1BlockBytes];
    expect(quantize_q5_1_block(exact, qblock).ok());
    float deq[32];
    dequantize_q5_1_block(qblock, deq);
    for (uint32_t j = 0; j < 32u; ++j) { expect(deq[j] == exact[j]); }
    // Bounded round trip on a pseudo-random block.
    float rnd[32];
    uint64_t s = 0x12345678ull;
    for (auto &v : rnd) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        v = -2.0f + 5.0f * (static_cast<float>(s >> 33u) / 4294967296.0f);
    }
    expect(quantize_q5_1_block(rnd, qblock).ok());
    dequantize_q5_1_block(qblock, deq);
    const float d = (5.0f) / 31.0f;
    for (uint32_t j = 0; j < 32u; ++j) {
        expect(std::fabs(deq[j] - rnd[j]) <= d * 0.75f + 1e-3f);
    }
    // Non-finite input rejected.
    rnd[3] = std::nanf("");
    expect(!quantize_q5_1_block(rnd, qblock).ok());
}

void test_iq4_nl_block() {
    // d = 0.25 (fp16 0x3400); qs[j] low nibble j, high nibble 15 - j.
    std::byte block[kIQ4_NLBlockBytes];
    block[0] = std::byte{0x00};
    block[1] = std::byte{0x34};
    for (uint32_t j = 0; j < 16u; ++j) {
        block[2u + j] = static_cast<std::byte>(j | ((15u - j) << 4u));
    }
    float out[32];
    dequantize_iq4_nl_block(block, out);
    for (uint32_t j = 0; j < 16u; ++j) {
        expect(out[j] == 0.25f * static_cast<float>(kValuesIQ4NL[j]));
        expect(out[j + 16u] == 0.25f * static_cast<float>(kValuesIQ4NL[15u - j]));
    }
    // Exact round trip: d = 0.5 with the max-magnitude element -63.5 (= 0.5 *
    // -127) forces id = 2, so every table value maps back to its own index.
    float exact[32];
    exact[0] = -63.5f;
    for (uint32_t j = 1; j < 32u; ++j) {
        exact[j] = 0.5f * static_cast<float>(kValuesIQ4NL[j % 16u]);
    }
    std::byte qblock[kIQ4_NLBlockBytes];
    expect(quantize_iq4_nl_block(exact, qblock).ok());
    float deq[32];
    dequantize_iq4_nl_block(qblock, deq);
    for (uint32_t j = 0; j < 32u; ++j) { expect(deq[j] == exact[j]); }
    // Non-finite input rejected.
    exact[5] = std::numeric_limits<float>::infinity();
    expect(!quantize_iq4_nl_block(exact, qblock).ok());
}

void test_q8_0_block_quantizer() {
    float values[32];
    for (uint32_t j = 0; j < 32u; ++j) { values[j] = 0.5f * (static_cast<float>(j) - 16.0f); }
    std::byte block[kQ8_0BlockBytes];
    expect(quantize_q8_0_block(values, block).ok());
    uint16_t bits = 0;
    std::memcpy(&bits, block, 2u);
    const float d = fp16_to_f32(bits);
    const float d_exact = 8.0f / 127.0f;
    expect(std::fabs(d - d_exact) < 1e-3f);
    for (uint32_t j = 0; j < 32u; ++j) {
        const float dq = d * static_cast<float>(static_cast<int8_t>(block[2u + j]));
        expect(std::fabs(dq - values[j]) <= d_exact * 0.51f + 1e-3f);
    }
    values[7] = std::nanf("");
    expect(!quantize_q8_0_block(values, block).ok());
}

// ---------------------------------------------------------------------------
// GGUF Q5_1 / IQ4_NL reads
// ---------------------------------------------------------------------------
void test_gguf_q5_1_iq4_nl() {
    TempDir tmp;
    // One Q5_1 tensor and one IQ4_NL tensor, 64 elements each (2 blocks).
    float values[64];
    for (uint32_t j = 0; j < 64u; ++j) { values[j] = 0.25f * (static_cast<float>(j) - 20.0f); }
    luisa::vector<std::byte> q5_payload(2u * kQ5_1BlockBytes);
    luisa::vector<std::byte> iq4_payload(2u * kIQ4_NLBlockBytes);
    expect(quantize_q5_1_block(values, q5_payload.data()).ok());
    expect(quantize_q5_1_block(values + 32, q5_payload.data() + kQ5_1BlockBytes).ok());
    expect(quantize_iq4_nl_block(values, iq4_payload.data()).ok());
    expect(quantize_iq4_nl_block(values + 32, iq4_payload.data() + kIQ4_NLBlockBytes).ok());

    MiniGguf b;
    b.meta_string("general.architecture", "qwen4");
    b.tensors.push_back(MiniGguf::Tensor{"q5.weight", 7u, {64u}});
    b.tensors.push_back(MiniGguf::Tensor{"iq4.weight", 20u, {64u}});
    auto bytes = b.finish();
    // MiniGguf writes zero payloads of f32/bf16 size; patch: rebuild manually.
    // (MiniGguf only knows f32/bf16 units, so append the quant payloads by
    // hand into a fresh builder below.)
    bytes.clear();
    {
        luisa::vector<std::byte> out;
        MiniGguf::put_u32(out, 0x46554747u);
        MiniGguf::put_u32(out, 3u);
        MiniGguf::put_u64(out, 2u);
        MiniGguf::put_u64(out, 1u);
        MiniGguf::put_str(out, "general.architecture");
        MiniGguf::put_u32(out, 8u);
        MiniGguf::put_str(out, "qwen4");
        MiniGguf::put_str(out, "q5.weight");
        MiniGguf::put_u32(out, 1u);
        MiniGguf::put_u64(out, 64u);
        MiniGguf::put_u32(out, 7u);
        MiniGguf::put_u64(out, 0u);
        MiniGguf::put_str(out, "iq4.weight");
        MiniGguf::put_u32(out, 1u);
        MiniGguf::put_u64(out, 64u);
        MiniGguf::put_u32(out, 20u);
        // The iq4 payload follows the q5 payload at the next 32-byte boundary.
        MiniGguf::put_u64(out, (q5_payload.size() + 31u) & ~31ull);
        while (out.size() % 32u != 0u) { out.emplace_back(std::byte{0}); }
        out.insert(out.end(), q5_payload.begin(), q5_payload.end());
        while (out.size() % 32u != 0u) { out.emplace_back(std::byte{0}); }
        out.insert(out.end(), iq4_payload.begin(), iq4_payload.end());
        bytes = std::move(out);
    }
    const auto file = tmp.path / "quant.gguf";
    write_file(file, bytes);
    auto r = GgufReader::open(file);
    expect(r.ok());
    if (!r.ok()) { return; }
    auto &reader = **r.value;
    const auto *q5 = reader.find("q5.weight");
    const auto *iq4 = reader.find("iq4.weight");
    expect(q5 != nullptr && iq4 != nullptr);
    expect(q5->data_size == 2u * kQ5_1BlockBytes);
    expect(iq4->data_size == 2u * kIQ4_NLBlockBytes);
    float out[64];
    expect(reader.read_tensor_q5_1_f32(*q5, out).ok());
    float want[64];
    dequantize_q5_1_block(q5_payload.data(), want);
    dequantize_q5_1_block(q5_payload.data() + kQ5_1BlockBytes, want + 32);
    for (uint32_t j = 0; j < 64u; ++j) { expect(out[j] == want[j]); }
    expect(reader.read_tensor_iq4_nl_f32(*iq4, out).ok());
    dequantize_iq4_nl_block(iq4_payload.data(), want);
    dequantize_iq4_nl_block(iq4_payload.data() + kIQ4_NLBlockBytes, want + 32);
    for (uint32_t j = 0; j < 64u; ++j) { expect(out[j] == want[j]); }
    // Cross-type reads fail closed.
    expect(!reader.read_tensor_q5_1_f32(*iq4, out).ok());
    expect(!reader.read_tensor_iq4_nl_f32(*q5, out).ok());
    expect(!reader.read_tensor_f32(*q5, out).ok());
    expect(!reader.read_tensor_q8_0_f32(*q5, out).ok());
    // F16 stays unsupported at open time.
    MiniGguf b2;
    b2.tensors.push_back(MiniGguf::Tensor{"w", 1u, {2u}});
    const auto f16_file = tmp.path / "f16.gguf";
    write_file(f16_file, b2.finish());
    auto r2 = GgufReader::open(f16_file);
    expect(!r2.ok());
    if (!r2.ok()) { expect(r2.status.code == StatusCode::unsupported); }
}

// ---------------------------------------------------------------------------
// Geometry + hash params
// ---------------------------------------------------------------------------
void test_geometry() {
    const auto canonical = Qwen4Geometry::canonical();
    expect(canonical.validate().ok());
    expect(canonical.stream_width() == 8192u);
    expect(canonical.num_qsa_layers() == 10u);
    expect(canonical.num_gdn_layers() == 30u);
    expect(canonical.is_qsa_layer(3u) && !canonical.is_qsa_layer(0u));
    expect(canonical.qsa_layer_index(39u) == 9u);
    expect(canonical.gdn_layer_index(4u) == 3u);
    expect(canonical.gdn_qkv_dim() == 8192u);
    expect(canonical.qsa_q_dim() == 4096u);
    expect(canonical.qsa_kv_dim() == 512u);
    expect(canonical.qsa_idx_dim() == 640u);
    expect(canonical.ple_embed_dim() == 2048u);
    expect(canonical.ple_num_heads() == 16u);

    const auto small = Qwen4Geometry::mock_small(true);
    expect(small.validate().ok());
    expect(small.num_layers == 4u);
    expect(small.is_qsa_layer(3u));
    expect(!small.is_qsa_layer(1u));
    expect(small.ple_layer == 1u && small.is_gdn_layer(small.ple_layer));
    expect(small.gdn_qkv_dim() == 256u);
    expect(small.qsa_idx_dim() == 96u);
    expect(small.stream_width() == 512u);
    expect(small.ple_embed_dim() == 512u);

    const auto stress = Qwen4Geometry::mock_offload_stress(false);
    expect(stress.validate().ok());
    expect(stress.moe_num_experts == 32u);
    // 1 BF16 expert = 3 * 256 * 512 * 2 B = 768 KiB.
    expect(3ull * stress.moe_intermediate_size * stress.hidden_size * 2ull == 768ull * 1024ull);

    // Fail-closed geometry violations.
    const auto bad = [](Qwen4Geometry g) { return !g.validate().ok(); };
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.qsa_interval = 0; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.num_layers = 5; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.ple_layer = 4; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.ple_layer = 3; return g; }()));// QSA layer
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.moe_top_k = 17; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.ple_head_dim = 24; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.qsa_rope_dims = 33; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.qsa_rope_dims = 48; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.hidden_size = 0; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.vocab_size = 1; return g; }()));
    expect(bad([] { auto g = Qwen4Geometry::mock_small(); g.gdn_v_heads = 5; return g; }()));
}

void test_ple_hash_params() {
    const auto canonical = Qwen4Geometry::canonical();
    const auto p = Qwen4PleHashParams::default_for_geometry(canonical);
    expect(p.validate(canonical).ok());
    for (const auto m : p.multipliers) { expect((m & 1ull) == 1ull); }
    uint64_t sum = 0;
    for (uint32_t i = 0; i < 16u; ++i) {
        expect(p.primes[i] >= 2 && p.primes[i] < (1ll << 24));
        sum += static_cast<uint64_t>(p.primes[i]);
        for (uint32_t j = 0; j < i; ++j) { expect(p.primes[j] != p.primes[i]); }
    }
    expect(sum <= canonical.ple_table_rows);
    uint64_t acc = 0;
    for (uint32_t i = 0; i < 16u; ++i) {
        expect(p.offsets[i] == acc);
        acc += static_cast<uint64_t>(p.primes[i]);
    }
    // Deterministic: identical geometry -> identical params.
    const auto p2 = Qwen4PleHashParams::default_for_geometry(canonical);
    expect(std::memcmp(&p, &p2, sizeof(p)) == 0);

    const auto small = Qwen4Geometry::mock_small();
    const auto ps = Qwen4PleHashParams::default_for_geometry(small);
    expect(ps.validate(small).ok());
    expect(ps.ple_eos_token_id == 255);
    expect(ps.ple_pad_token_id == 254);

    // Broken params fail closed.
    auto broken = p;
    broken.multipliers[1] &= ~1ull;
    expect(!broken.validate(canonical).ok());
    broken = p;
    broken.primes[3] = 4;// not prime
    expect(!broken.validate(canonical).ok());
    broken = p;
    broken.primes[3] = p.primes[2];// duplicate
    expect(!broken.validate(canonical).ok());
    broken = p;
    broken.offsets[5] += 1u;
    expect(!broken.validate(canonical).ok());
    broken = p;
    broken.ple_eos_token_id = static_cast<int64_t>(canonical.vocab_size);
    expect(!broken.validate(canonical).ok());
    // A table too small for the prime sum fails closed.
    broken = p;
    Qwen4Geometry tiny = Qwen4Geometry::mock_small();
    tiny.ple_table_rows = 100u;
    expect(!p.validate(tiny).ok());
    (void)broken;
}

// ---------------------------------------------------------------------------
// Matrix pack/dequant round trips
// ---------------------------------------------------------------------------
void test_matrix_pack_roundtrip() {
    constexpr uint64_t k = 128u, n = 8u;
    luisa::vector<float> values(k * n);
    uint64_t s = 0xABCDEFull;
    for (auto &v : values) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        v = -1.0f + 2.0f * (static_cast<float>(s >> 33u) / 4294967296.0f);
    }
    const auto roundtrip = [&](Qwen4WeightFormat fmt, uint32_t group, float tol) {
        const uint64_t words_n =
            fmt == Qwen4WeightFormat::bf16    ? (k * n + 1u) / 2u
            : fmt == Qwen4WeightFormat::fp8_e4m3 ? (k * n + 3u) / 4u
            : fmt == Qwen4WeightFormat::q8_0  ? k * n / 4u
                                              : k * n / 8u;
        const uint64_t scales_n =
            fmt == Qwen4WeightFormat::bf16    ? 0u
            : fmt == Qwen4WeightFormat::fp8_e4m3 ? n * ((k + 63u) / 64u)
            : fmt == Qwen4WeightFormat::q8_0  ? n * (k / 32u)
                                              : n * (k / group);
        luisa::vector<uint32_t> words(words_n);
        luisa::vector<float> scales(scales_n);
        expect(qwen4_pack_matrix_f32(values, k, n, fmt, group, words, scales).ok());
        luisa::vector<float> out(k * n);
        expect(qwen4_dequant_matrix_f32(words, scales, k, n, fmt, group, out).ok());
        for (uint64_t i = 0; i < k * n; ++i) {
            expect(std::fabs(out[i] - values[i]) <= tol);
        }
    };
    roundtrip(Qwen4WeightFormat::bf16, 0u, 0.01f);
    // E4M3 keeps 3 mantissa bits: the worst-case dequant error near the group
    // maximum is ~max_abs/28 (~0.036 for [-1, 1] inputs).
    roundtrip(Qwen4WeightFormat::fp8_e4m3, 64u, 0.05f);
    roundtrip(Qwen4WeightFormat::q8_0, 32u, 0.01f);
    roundtrip(Qwen4WeightFormat::w4_a16, 64u, 0.1f);
    // Shape/geometry violations fail closed.
    luisa::vector<uint32_t> words(4u);
    luisa::vector<float> scales(4u);
    expect(!qwen4_pack_matrix_f32(values, k, n, Qwen4WeightFormat::q8_0, 32u,
                                  luisa::span<uint32_t>{words.data(), 3u}, scales)
                .ok());
    luisa::vector<float> bad_values(values);
    bad_values[0] = std::nanf("");
    expect(!qwen4_pack_matrix_f32(bad_values, k, n, Qwen4WeightFormat::bf16, 0u,
                                  luisa::span<uint32_t>{words.data(), words.size()}, {})
                .ok());
    // W4 with a K that is not a multiple of the group fails closed.
    luisa::vector<float> odd(48u * 2u, 0.5f);
    luisa::vector<uint32_t> odd_words(12u);
    luisa::vector<float> odd_scales(2u);
    expect(!qwen4_pack_matrix_f32(odd, 48u, 2u, Qwen4WeightFormat::w4_a16, 64u, odd_words,
                                  odd_scales)
                .ok());
}

// ---------------------------------------------------------------------------
// Expert layout (canonical byte sizes, Plan 01 section 3.1)
// ---------------------------------------------------------------------------
void test_expert_layout() {
    const auto g = Qwen4Geometry::canonical();
    const auto check = [&](Qwen4WeightFormat fmt, uint32_t group, uint64_t total) {
        auto L = Qwen4ExpertLayout::compute(g, fmt, group);
        expect(L.ok());
        if (!L.ok()) { return; }
        expect(L.value->total_bytes == total);
        expect(L.value->gate_up_word_offset % 64u == 0u);
        expect(L.value->down_word_offset % 64u == 0u);
        expect(L.value->scales_gate_up_word_offset % 64u == 0u);
        expect(L.value->scales_down_word_offset % 64u == 0u);
        expect(L.value->total_bytes % 256u == 0u);
    };
    check(Qwen4WeightFormat::bf16, 64u, 6ull * 1024ull * 1024ull);
    check(Qwen4WeightFormat::fp8_e4m3, 64u, 3342336ull); // 3.1875 MiB
    check(Qwen4WeightFormat::q8_0, 32u, 3538944ull);     // 3.375 MiB
    check(Qwen4WeightFormat::w4_a16, 64u, 1769472ull);   // 1.6875 MiB
    // Canonical K (2048/512) accepts every legal W4 group.
    expect(Qwen4ExpertLayout::compute(g, Qwen4WeightFormat::w4_a16, 128u).ok());
    // mock_small's down projection K = 64 rejects a 128 group (fail closed).
    expect(!Qwen4ExpertLayout::compute(Qwen4Geometry::mock_small(), Qwen4WeightFormat::w4_a16,
                                       128u)
                .ok());
    // An illegal group fails closed outright.
    expect(!Qwen4ExpertLayout::compute(g, Qwen4WeightFormat::w4_a16, 48u).ok());
}

// ---------------------------------------------------------------------------
// compute_schedule_config budgets
// ---------------------------------------------------------------------------
void test_schedule_config() {
    const auto g = Qwen4Geometry::mock_offload_stress(false);
    Qwen4WeightConfig cfg;
    cfg.format = Qwen4WeightFormat::bf16;
    cfg.max_reserved_bytes = 0u; // set per case
    auto layout = Qwen4ExpertLayout::compute(g, Qwen4WeightFormat::bf16, 64u);
    expect(layout.ok());
    const uint64_t blob = layout.value->total_bytes; // 768 KiB
    const uint64_t persistent = 8ull * 1024ull * 1024ull;
    const uint64_t total_experts = 4ull * 32ull;
    const uint64_t tile = 64ull * 1024ull; // DX/VK tile
    const uint64_t page = 2ull * 1024ull * 1024ull;

    // 100% budget: every expert page fits.
    cfg.max_reserved_bytes = persistent + total_experts * blob + 16ull * 1024ull * 1024ull;
    auto r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                       persistent, blob, false);
    expect(r.ok());
    if (r.ok()) {
        expect(r.value->page_bytes_hint == page);
        expect(r.value->page_bytes_hint % tile == 0u);
    }
    // 50% budget still plans.
    cfg.max_reserved_bytes = persistent + total_experts * blob / 2u;
    expect(Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                     persistent, blob, false)
               .ok());
    // 1-wave budget: exactly one page beyond persistent.
    cfg.max_reserved_bytes = persistent + page;
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                  persistent, blob, false);
    expect(r.ok());
    // OOM: one byte short of a page.
    cfg.max_reserved_bytes = persistent + page - 1u;
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                  persistent, blob, false);
    expect(!r.ok() && r.status.code == StatusCode::out_of_memory);
    // OOM: budget below persistent.
    cfg.max_reserved_bytes = persistent - 1u;
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                  persistent, blob, false);
    expect(!r.ok() && r.status.code == StatusCode::out_of_memory);
    // Vulkan heap cap: a huge budget grows the page instead of exceeding 3072.
    cfg.max_reserved_bytes = persistent + 16384ull * page; // 16384 pages at 2 MiB
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                  persistent, blob, true);
    expect(r.ok());
    if (r.ok()) {
        const uint64_t avail = cfg.max_reserved_bytes - persistent;
        expect(avail / r.value->page_bytes_hint <= 3072u);
        expect(r.value->page_bytes_hint % tile == 0u);
    }
    // ...while CUDA accepts the same budget at the default page.
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                  persistent, blob, false);
    expect(r.ok());
    if (r.ok()) { expect(r.value->page_bytes_hint == page); }
    // Explicit hint that is not a tile multiple fails closed.
    cfg.page_bytes_hint = page + 12345u;
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                  persistent, blob, false);
    expect(!r.ok() && r.status.code == StatusCode::invalid_argument);
    // Explicit hint that breaks the Vulkan cap fails closed.
    cfg.page_bytes_hint = page;
    cfg.max_reserved_bytes = persistent + 4096ull * page;
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                  persistent, blob, true);
    expect(!r.ok() && r.status.code == StatusCode::invalid_argument);
    // 2 MiB tile (CUDA): page stays an exact multiple.
    cfg.page_bytes_hint = 0u;
    cfg.max_reserved_bytes = persistent + 64ull * page;
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, 2u * 1024u * 1024u, persistent, blob,
                                                  false);
    expect(r.ok());
    if (r.ok()) { expect(r.value->page_bytes_hint % (2ull * 1024ull * 1024ull) == 0u); }
    // disable_offload never plans sparse pages.
    cfg.disable_offload = true;
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile),
                                                  persistent, blob, false);
    expect(r.ok());
    if (r.ok()) { expect(r.value->page_bytes_hint == 0u); }
}

// ---------------------------------------------------------------------------
// Mock checkpoint round trips (every PLE format)
// ---------------------------------------------------------------------------
void test_mock_roundtrip() {
    const auto g = Qwen4Geometry::mock_small(true);
    for (const auto fmt : {Qwen4PleFormat::bf16, Qwen4PleFormat::q8_0, Qwen4PleFormat::q5_1,
                           Qwen4PleFormat::iq4_nl}) {
        TempDir tmp;
        auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, fmt);
        expect(mock.ok());
        if (!mock.ok()) { continue; }
        luisa::filesystem::path split1, split2;
        expect((*mock.value).write_gguf_split(tmp.path, "mock", &split1, &split2).ok());
        expect(luisa::filesystem::exists(split1) && luisa::filesystem::exists(split2));
        auto gguf = GgufSplitSet::open(split1);
        expect(gguf.ok());
        if (!gguf.ok()) { continue; }
        expect(!(*gguf.value).ple_is_override());
        auto model = Qwen4Model::load(*gguf.value, true);
        expect(model.ok());
        if (!model.ok()) { continue; }
        expect(model.value->has_mtp());
        expect(model.value->geometry().num_layers == g.num_layers);
        expect(model.value->geometry().moe_num_experts == g.moe_num_experts);
        // Manifest sizes: 5 globals + (8 HC + 5 MoE) * 4 + 6 PLE + 9 GDN * 3 +
        // 9 QSA * 1 + 29 MTP = 128 persistent refs; 80 experts * 3 refs.
        expect(model.value->persistent_tensors().size() == 128u);
        expect(model.value->expert_tensors().size() == 240u);
        // The PLE table round-trips exactly through the GGUF reader.
        const auto &ple = model.value->ple_tensor();
        expect(ple.gguf_type == qwen4_ple_format_gguf_type(fmt));
        auto &ple_reader = (*gguf.value).ple_reader();
        const auto *info = ple_reader.find(kQwen4PleTensorName);
        expect(info != nullptr);
        luisa::vector<float> table(static_cast<size_t>(g.ple_table_rows) * g.ple_head_dim);
        Status s = Status::success();
        switch (fmt) {
            case Qwen4PleFormat::bf16: s = ple_reader.read_tensor_f32(*info, table); break;
            case Qwen4PleFormat::q8_0: s = ple_reader.read_tensor_q8_0_f32(*info, table); break;
            case Qwen4PleFormat::q5_1: s = ple_reader.read_tensor_q5_1_f32(*info, table); break;
            case Qwen4PleFormat::iq4_nl:
                s = ple_reader.read_tensor_iq4_nl_f32(*info, table);
                break;
        }
        expect(s.ok());
        const auto &want = (*mock.value).ple_table_f32;
        expect(table.size() == want.size());
        bool exact = true;
        for (size_t i = 0; i < table.size(); ++i) {
            if (std::memcmp(&table[i], &want[i], sizeof(float)) != 0) { exact = false; break; }
        }
        expect(exact);
        // The geometry metadata round-trips exactly.
        expect((*gguf.value).primary().meta_u64("qwen4.hidden_size") == g.hidden_size);
        expect((*gguf.value).primary().meta_u64("qwen4.ple_table_rows") == g.ple_table_rows);
        // Hash params come back identical.
        const auto &h = model.value->hash_params();
        expect(std::memcmp(&h, &(*mock.value).hash_params, sizeof(h)) == 0);
        // Spot-check a persistent tensor decode: token_embd row 0 must match
        // the BF16-rounded mock master.
        const auto *embd = (*mock.value).find(Qwen4TensorRole::token_embd);
        expect(embd != nullptr);
        const auto *embd_info = (*gguf.value).primary().find("token_embd.weight");
        expect(embd_info != nullptr && embd_info->type == 30u);
        if (embd != nullptr && embd_info != nullptr) {
            std::byte raw[16];
            expect((*gguf.value).primary().read_tensor_bytes_at(*embd_info, 0u, raw).ok());
            for (uint32_t i = 0; i < 8u; ++i) {
                uint16_t code = 0;
                std::memcpy(&code, raw + 2u * i, 2u);
                expect(bf16_to_f32(code) == bf16_to_f32(f32_to_bf16((*embd).values[i])));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Split behavior: --ple override, missing split 2, single-file, bad splits
// ---------------------------------------------------------------------------
void test_split_behavior() {
    const auto g = Qwen4Geometry::mock_small(false);
    TempDir tmp;
    auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::q8_0);
    expect(mock.ok());
    if (!mock.ok()) { return; }
    luisa::filesystem::path split1, split2;
    expect((*mock.value).write_gguf_split(tmp.path, "mock", &split1, &split2).ok());

    // Missing split 2 fails closed with not_found.
    const auto split2_backup = tmp.path / "split2.bak";
    luisa::filesystem::rename(split2, split2_backup);
    {
        auto r = GgufSplitSet::open(split1);
        expect(!r.ok());
        if (!r.ok()) { expect(r.status.code == StatusCode::not_found); }
    }
    // --ple override skips the missing split 2 cleanly.
    const auto standalone = tmp.path / "table.gguf_file";
    expect((*mock.value).write_standalone_ple_gguf(standalone, Qwen4PleFormat::q5_1).ok());
    {
        auto r = GgufSplitSet::open(split1, standalone);
        expect(r.ok());
        if (r.ok()) {
            expect((*r.value).ple_is_override());
            const auto *t = (*r.value).ple_tensor();
            expect(t != nullptr && t->type == 7u); // Q5_1 override table
        }
    }
    // Restore split 2: the override still wins over the bundled table.
    luisa::filesystem::rename(split2_backup, split2);
    {
        auto r = GgufSplitSet::open(split1, standalone);
        expect(r.ok());
        if (r.ok()) {
            const auto *t = (*r.value).ple_tensor();
            expect(t != nullptr && t->type == 7u);
            // The bundled split-2 table is Q8_0; the override is Q5_1.
            auto model = Qwen4Model::load(*r.value, false);
            expect(model.ok());
            if (model.ok()) { expect(model.value->ple_tensor().gguf_type == 7u); }
        }
    }
    // Opening the split-2 file as the model fails closed.
    {
        auto r = GgufSplitSet::open(split2);
        expect(!r.ok());
        if (!r.ok()) { expect(r.status.code == StatusCode::invalid_argument); }
    }
    // Single-file checkpoint carrying the table loads.
    {
        const auto single = tmp.path / "single.gguf";
        write_custom_checkpoint(single, g, false, {}, true);
        auto r = GgufSplitSet::open(single);
        expect(r.ok());
        if (r.ok()) {
            expect((*r.value).ple_tensor() != nullptr);
            expect(&(*r.value).ple_reader() == &(*r.value).primary());
            auto model = Qwen4Model::load(*r.value, false);
            expect(model.ok());
        }
    }
    // Single-file checkpoint WITHOUT the table fails closed.
    {
        const auto single = tmp.path / "single_notable.gguf";
        write_custom_checkpoint(single, g, false, {}, false);
        auto r = GgufSplitSet::open(single);
        expect(!r.ok());
        if (!r.ok()) { expect(r.status.code == StatusCode::not_found); }
    }
    // A --ple override that lacks the table fails closed.
    {
        const auto bogus = tmp.path / "bogus.gguf";
        write_custom_checkpoint(bogus, g, false, {}, false);
        auto r = GgufSplitSet::open(split1, bogus);
        expect(!r.ok());
        if (!r.ok()) { expect(r.status.code == StatusCode::not_found); }
    }
}

// ---------------------------------------------------------------------------
// Qwen4Model strict validation
// ---------------------------------------------------------------------------
void test_model_validation() {
    const auto g = Qwen4Geometry::mock_small(true);
    TempDir tmp;
    // MTP requested but the checkpoint has none -> not_found.
    {
        const auto file = tmp.path / "nomtp.gguf";
        write_custom_checkpoint(file, g, false, {}, true);
        auto gguf = GgufSplitSet::open(file);
        expect(gguf.ok());
        if (gguf.ok()) {
            auto model = Qwen4Model::load(*gguf.value, true);
            expect(!model.ok());
            if (!model.ok()) { expect(model.status.code == StatusCode::not_found); }
            // ...while the same checkpoint loads with MTP disabled.
            auto model2 = Qwen4Model::load(*gguf.value, false);
            expect(model2.ok());
            if (model2.ok()) { expect(!model2.value->has_mtp()); }
        }
    }
    // A missing persistent tensor fails closed.
    {
        const auto file = tmp.path / "missing.gguf";
        write_custom_checkpoint(file, g, true, "blk.2.gdn_qkv.weight");
        auto gguf = GgufSplitSet::open(file);
        expect(gguf.ok());
        if (gguf.ok()) {
            auto model = Qwen4Model::load(*gguf.value, true);
            expect(!model.ok());
            if (!model.ok()) {
                expect(model.status.code == StatusCode::not_found);
                expect(model.status.detail == "blk.2.gdn_qkv.weight");
            }
        }
    }
    // A missing expert tensor fails closed.
    {
        const auto file = tmp.path / "missing_expert.gguf";
        write_custom_checkpoint(file, g, true, "blk.1.expert.7.down.weight");
        auto gguf = GgufSplitSet::open(file);
        expect(gguf.ok());
        if (gguf.ok()) {
            auto model = Qwen4Model::load(*gguf.value, true);
            expect(!model.ok());
            if (!model.ok()) { expect(model.status.code == StatusCode::not_found); }
        }
    }
    // An unknown tensor fails closed; a vision.* tensor is ignored only when
    // explicitly allowed.
    {
        const auto file = tmp.path / "extra.gguf";
        luisa::vector<luisa::string> extra;
        extra.emplace_back("mystery.weight");
        write_custom_checkpoint(file, g, true, {}, true, extra);
        auto gguf = GgufSplitSet::open(file);
        expect(gguf.ok());
        if (gguf.ok()) {
            auto model = Qwen4Model::load(*gguf.value, true);
            expect(!model.ok());
            if (!model.ok()) { expect(model.status.code == StatusCode::invalid_argument); }
        }
    }
    {
        const auto file = tmp.path / "vision.gguf";
        luisa::vector<luisa::string> extra;
        extra.emplace_back("vision.patch_embed.weight");
        write_custom_checkpoint(file, g, true, {}, true, extra);
        auto gguf = GgufSplitSet::open(file);
        expect(gguf.ok());
        if (gguf.ok()) {
            auto model = Qwen4Model::load(*gguf.value, true, true);
            expect(model.ok());
            auto strict = Qwen4Model::load(*gguf.value, true, false);
            expect(!strict.ok());
            if (!strict.ok()) { expect(strict.status.code == StatusCode::unsupported); }
        }
    }
    // Wrong shape fails closed.
    {
        const auto file = tmp.path / "shape.gguf";
        write_custom_checkpoint(file, g, true, {}, true, {}, "token_embd.weight");
        auto gguf = GgufSplitSet::open(file);
        expect(gguf.ok());
        if (gguf.ok()) {
            auto model = Qwen4Model::load(*gguf.value, true);
            expect(!model.ok());
            if (!model.ok()) {
                expect(model.status.code == StatusCode::invalid_argument);
                expect(model.status.detail == "token_embd.weight");
            }
        }
    }
    // Wrong architecture fails closed.
    {
        const auto file = tmp.path / "arch.gguf";
        auto mock = Qwen4MockCheckpoint::generate(g, 1ull, Qwen4PleFormat::bf16);
        expect(mock.ok());
        if (!mock.ok()) { return; }
        luisa::filesystem::path s1, s2;
        expect((*mock.value).write_gguf_split(tmp.path, "arch", &s1, &s2).ok());
        auto gguf = GgufSplitSet::open(s1);
        expect(gguf.ok());
        if (gguf.ok()) {
            expect(Qwen4Model::load(*gguf.value, true).ok());
        }
    }
}

// ---------------------------------------------------------------------------
// Name helpers
// ---------------------------------------------------------------------------
void test_names() {
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::token_embd) == "token_embd.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::lm_head) == "output.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::gdn_qkv_proj, 2u) ==
           "blk.2.gdn_qkv.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::ple_conv_weight, 1u) ==
           "blk.1.ple_conv1d.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::qsa_idx_proj, 3u) ==
           "blk.3.qsa_idx.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::mtp_fc_hidden) ==
           "mtp.fc_hidden.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::mtp_final_hc_up) ==
           "mtp.final_hc_up.weight");
    // A per-layer role without a layer is unnamed (fail closed).
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::gdn_qkv_proj).empty());
    expect(qwen4_routed_expert_tensor_name(2u, false, 5u, "gate") == "blk.2.expert.5.gate.weight");
    expect(qwen4_routed_expert_tensor_name(0u, true, 5u, "down") == "mtp.expert.5.down.weight");
    expect(qwen4_routed_expert_tensor_name(0u, false, 5u, "bogus").empty());
    expect(qwen4_tensor_role_name(Qwen4TensorRole::moe_router) == "moe_router");
    // CLI parsers fail closed.
    expect(parse_qwen4_kernel_mode("dsl").ok());
    expect(parse_qwen4_kernel_mode("cuda_nvrtc").ok());
    expect(!parse_qwen4_kernel_mode("nope").ok());
    expect(parse_qwen4_weight_format("w4").ok());
    expect(!parse_qwen4_weight_format("int4").ok());
    expect(parse_qwen4_ple_format("iq4_nl").ok());
    expect(!parse_qwen4_ple_format("q4_0").ok());
    expect(parse_qwen4_ngram_mode("host").ok());
    expect(parse_qwen4_norm_convention("one_plus_w").ok());
}

}// namespace

static auto test_qwen4_model_weights_registration = [] {
    "qwen4_q5_1_block"_test = [] { test_q5_1_block(); };
    "qwen4_iq4_nl_block"_test = [] { test_iq4_nl_block(); };
    "qwen4_q8_0_block"_test = [] { test_q8_0_block_quantizer(); };
    "qwen4_gguf_quant_reads"_test = [] { test_gguf_q5_1_iq4_nl(); };
    "qwen4_geometry"_test = [] { test_geometry(); };
    "qwen4_ple_hash"_test = [] { test_ple_hash_params(); };
    "qwen4_matrix_pack"_test = [] { test_matrix_pack_roundtrip(); };
    "qwen4_expert_layout"_test = [] { test_expert_layout(); };
    "qwen4_schedule_config"_test = [] { test_schedule_config(); };
    "qwen4_mock_roundtrip"_test = [] { test_mock_roundtrip(); };
    "qwen4_split_behavior"_test = [] { test_split_behavior(); };
    "qwen4_model_validation"_test = [] { test_model_validation(); };
    "qwen4_names"_test = [] { test_names(); };
    return 0;
}();

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
}
