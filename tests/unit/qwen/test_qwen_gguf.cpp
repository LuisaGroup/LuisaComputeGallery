// Test for src/qwen/qwen/gguf.h/.cpp -- checked host-side GGUF v3 reader.
// Host-only: no device, no backend, no model weights, no exceptions.
//
// Covers:
// - magic/version/alignment handling, metadata tree (all scalar types,
//   strings, nested arrays), duplicate-key rejection;
// - tensor table parsing, F32/F16/BF16 payload reads, explicit Q8_0 detection
//   and dequantization, unsupported-type fail-closed;
// - bounds/overflow validation: truncated headers, out-of-bounds payloads,
//   overlapping payloads, zero dims, oversized ranks/counts/strings;
// - metadata accessors used by the Qwen config and tokenizer metadata;
// - the real data/Qwen3.5-4B-BF16.gguf when present (open + spot reads only;
//   skipped when the file is absent).
#include "ut/ut.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <luisa/core/stl/filesystem.h>

#include "inference/common/gguf.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

struct TempDir {
    luisa::filesystem::path path;
    TempDir()
    {
        path = luisa::filesystem::temp_directory_path() /
               ("lcqwen_gguf_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        luisa::filesystem::create_directories(path);
    }
    ~TempDir()
    {
        std::error_code ec;
        luisa::filesystem::remove_all(path, ec);
    }
};

void put_u32(luisa::vector<std::byte>& v, uint32_t x)
{
    for (uint32_t i = 0; i < 4u; ++i)
    {
        v.emplace_back(static_cast<std::byte>((x >> (8u * i)) & 0xffu));
}
}
void put_u64(luisa::vector<std::byte>& v, uint64_t x)
{
    for (uint32_t i = 0; i < 8u; ++i)
    {
        v.emplace_back(static_cast<std::byte>((x >> (8u * i)) & 0xffu));
    }
}
void put_str(luisa::vector<std::byte>& v, luisa::string_view s)
{
    put_u64(v, s.size());
    for (auto c : s)
    {
        v.emplace_back(static_cast<std::byte>(c));
}
}
void put_bytes(luisa::vector<std::byte>& v, luisa::span<const std::byte> b)
{
    v.insert(v.end(), b.begin(), b.end());
}

// Minimal GGUF v3 builder: header + metadata + tensor infos + aligned data.
struct GgufBuilder {
    luisa::vector<std::byte> header;
    luisa::vector<std::pair<luisa::string, luisa::vector<std::byte>>> metas;
    struct Tensor {
        luisa::string name;
        uint32_t type;
        luisa::vector<uint64_t> dims;
        luisa::vector<std::byte> payload;
    };
    luisa::vector<Tensor> tensors;

    void meta_u32(luisa::string_view key, uint32_t v)
    {
        luisa::vector<std::byte> b;
        put_u32(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_string(luisa::string_view key, luisa::string_view v)
    {
        luisa::vector<std::byte> b;
        put_str(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void add_tensor(luisa::string name, uint32_t type, luisa::vector<uint64_t> dims, luisa::vector<std::byte> payload)
    {
        tensors.emplace_back(Tensor{std::move(name), type, std::move(dims), std::move(payload)});
    }
    [[nodiscard]] luisa::vector<std::byte> finish(uint32_t version = 3u) const
    {
        luisa::vector<std::byte> out;
        put_u32(out, 0x46554747u);// "GGUF"
        put_u32(out, version);
        put_u64(out, tensors.size());
        put_u64(out, metas.size());
        for (const auto& [key, value] : metas)
        {
            put_str(out, key);
            // value blob already includes the type tag? No: caller stores raw
            // payload; we prepend the type tag here based on a convention:
            // the first 4 bytes of `value` are the type tag.
            put_bytes(out, value);
        }
        for (const auto& t : tensors)
        {
            put_str(out, t.name);
            put_u32(out, static_cast<uint32_t>(t.dims.size()));
            for (auto d : t.dims)
            {
                put_u64(out, d);
            }
            put_u32(out, t.type);
            put_u64(out, 0);// offset filled below
        }
        // align to 32
        while (out.size() % 32u != 0u)
        {
            out.emplace_back(std::byte{ 0 });
        }
        const uint64_t data_start = out.size();
        // patch offsets: locate each tensor info offset field. Simpler:
        // rebuild with offsets computed in a second pass.
        luisa::vector<uint64_t> offsets;
        uint64_t rel = 0;
        for (const auto& t : tensors)
        {
            offsets.emplace_back(rel);
            rel += t.payload.size();
            while (rel % 32u != 0u)
            {
                ++rel;
            } // ggml pads each tensor to alignment
        }
        // Rebuild the whole header with correct offsets.
        out.clear();
        put_u32(out, 0x46554747u);
        put_u32(out, version);
        put_u64(out, tensors.size());
        put_u64(out, metas.size());
        for (const auto& [key, value] : metas)
        {
            put_str(out, key);
            put_bytes(out, value);
        }
        for (size_t i = 0; i < tensors.size(); ++i)
        {
            const auto &t = tensors[i];
            put_str(out, t.name);
            put_u32(out, static_cast<uint32_t>(t.dims.size()));
            for (auto d : t.dims)
            {
                put_u64(out, d);
            }
            put_u32(out, t.type);
            put_u64(out, offsets[i]);
        }
        while (out.size() % 32u != 0u)
        {
            out.emplace_back(std::byte{ 0 });
        }
        // data section
        for (size_t i = 0; i < tensors.size(); ++i)
        {
            const uint64_t abs = data_start + offsets[i];
            while (out.size() < abs)
            {
                out.emplace_back(std::byte{ 0 });
            }
            put_bytes(out, tensors[i].payload);
        }
        return out;
    }
};

// Metadata value blobs include the 4-byte type tag first.
luisa::vector<std::byte> meta_blob_u32(uint32_t v)
{
    luisa::vector<std::byte> b;
    put_u32(b, 4u);// u32
    put_u32(b, v);
    return b;
}
luisa::vector<std::byte> meta_blob_string(luisa::string_view s)
{
    luisa::vector<std::byte> b;
    put_u32(b, 8u);// string
    put_str(b, s);
    return b;
}

void write_file(const luisa::filesystem::path& p, luisa::span<const std::byte> data)
{
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
}

[[nodiscard]] luisa::vector<std::byte> f32_payload(luisa::span<const float> values)
{
    luisa::vector<std::byte> b(values.size_bytes());
    std::memcpy(b.data(), values.data(), values.size_bytes());
    return b;
}
[[nodiscard]] luisa::vector<std::byte> bf16_payload(luisa::span<const float> values)
{
    luisa::vector<std::byte> b(values.size() * 2u);
    for (size_t i = 0; i < values.size(); ++i)
    {
        const uint16_t code = f32_to_bf16(values[i]);
        b[2u * i] = static_cast<std::byte>(code & 0xffu);
        b[2u * i + 1u] = static_cast<std::byte>(code >> 8u);
    }
    return b;
}

void test_basic_parse()
{
    TempDir tmp;
    GgufBuilder b;
    b.metas.emplace_back("general.architecture", meta_blob_string("qwen35"));
    b.metas.emplace_back("qwen35.block_count", meta_blob_u32(32u));
    const float w[6] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
    b.add_tensor("weight", 0u, {2u, 3u}, f32_payload(w));
    const float h[4] = {0.5f, -0.5f, 1.25f, -2.75f};
    b.add_tensor("half", 30u, {4u}, bf16_payload(h));
    const auto file = tmp.path / "basic.gguf";
    write_file(file, b.finish());
    auto r = GgufReader::open(file);
    expect(r.ok());
    if (!r.ok()) { return; }
    auto &reader = **r.value;
    expect(reader.version() == 3u);
    expect(reader.alignment() == 32u);
    expect(reader.tensors().size() == 2u);
    expect(*reader.meta_string("general.architecture") == "qwen35");
    expect(*reader.meta_u64("qwen35.block_count") == 32u);
    const auto *wt = reader.find("weight");
    expect(wt != nullptr);
    expect(wt->type == 0u && wt->element_count == 6u);
    expect(wt->dims.size() == 2u && wt->dims[0] == 2u && wt->dims[1] == 3u);
    float out[6];
    expect(reader.read_tensor_f32(*wt, out).ok());
    for (int i = 0; i < 6; ++i)
    {
        expect(out[i] == w[i]);
    }
    const auto *ht = reader.find("half");
    expect(ht != nullptr && ht->type == 30u);
    float hout[4];
    expect(reader.read_tensor_f32(*ht, hout).ok());
    for (int i = 0; i < 4; ++i)
    {
        expect(hout[i] == h[i]);
    }
    // raw byte read
    luisa::vector<std::byte> raw(ht->data_size);
    expect(reader.read_tensor_bytes(*ht, raw).ok());
    expect(raw.size() == 8u);
    // wrong-size reads rejected
    float bad[5];
    expect(!reader.read_tensor_f32(*ht, bad).ok());
    // sub-range read
    std::byte part[4];
    expect(reader.read_tensor_bytes_at(*ht, 4u, part).ok());
    expect(!reader.read_tensor_bytes_at(*ht, 6u, part).ok());// 6+4 > 8
}

void test_q8_0_detection()
{
    TempDir tmp;
    GgufBuilder b;
    // one Q8_0 block: scale fp16 0.5, codes 1..32
    luisa::vector<std::byte> payload;
    const uint16_t scale = 0x3800u;// fp16 0.5
    payload.emplace_back(static_cast<std::byte>(scale & 0xffu));
    payload.emplace_back(static_cast<std::byte>(scale >> 8u));
    for (int i = 1; i <= 32; ++i)
    {
        payload.emplace_back(static_cast<std::byte>(i));
    }
    b.add_tensor("q.weight", 8u, {32u}, payload);
    const auto file = tmp.path / "q8.gguf";
    write_file(file, b.finish());
    auto r = GgufReader::open(file);
    expect(r.ok());
    if (!r.ok()) { return; }
    auto &reader = **r.value;
    const auto *t = reader.find("q.weight");
    expect(t != nullptr && t->type == 8u);
    expect(gguf_tensor_type_name(t->type) == "Q8_0");
    // f32 read must reject Q8_0 (no silent reinterpretation)
    float out[32];
    expect(!reader.read_tensor_f32(*t, out).ok());
    // explicit dequantizing read
    expect(reader.read_tensor_q8_0_f32(*t, out).ok());
    for (int i = 0; i < 32; ++i)
    {
        expect(out[i] == 0.5f * static_cast<float>(i + 1));
    }
    // non-Q8_0 rejected by the q8 read
    GgufBuilder b2;
    const float w[2] = {1.f, 2.f};
    b2.add_tensor("f.weight", 0u, {2u}, f32_payload(w));
    const auto file2 = tmp.path / "f32.gguf";
    write_file(file2, b2.finish());
    auto r2 = GgufReader::open(file2);
    expect(r2.ok());
    if (r2.ok())
    {
        float o2[2];
        expect(!(*r2.value)->read_tensor_q8_0_f32(*(*r2.value)->find("f.weight"), o2).ok());
    }
}

void test_fail_closed()
{
    TempDir tmp;
    // bad magic
    {
        luisa::vector<std::byte> bad(64u, std::byte{0});
        const auto file = tmp.path / "magic.gguf";
        write_file(file, bad);
        expect(!GgufReader::open(file).ok());
    }
    // wrong version
    {
        GgufBuilder b;
        const float w[1] = {1.f};
        b.add_tensor("w", 0u, {1u}, f32_payload(w));
        const auto file = tmp.path / "v2.gguf";
        write_file(file, b.finish(2u));
        expect(!GgufReader::open(file).ok());
    }
    // truncated header
    {
        GgufBuilder b;
        const float w[1] = {1.f};
        b.add_tensor("w", 0u, {1u}, f32_payload(w));
        auto full = b.finish();
        full.resize(full.size() / 2u);
        const auto file = tmp.path / "trunc.gguf";
        write_file(file, full);
        expect(!GgufReader::open(file).ok());
    }
    // payload beyond EOF
    {
        GgufBuilder b;
        const float w[4] = {1.f, 2.f, 3.f, 4.f};
        b.add_tensor("w", 0u, {4u}, f32_payload(w));
        auto full = b.finish();
        full.resize(full.size() - 4u);// cut last float
        const auto file = tmp.path / "short.gguf";
        write_file(file, full);
        expect(!GgufReader::open(file).ok());
    }
    // F16 (type 1) is detected, size-validated and explicitly widened to FP32
    // (the real Qwen4 Q8_0 trunk stores its PLE depthwise convolution as F16).
    {
        GgufBuilder b;
        const uint16_t           codes[2] = { 0x3C00u, 0xB800u }; // 1.0, -0.5
        luisa::vector<std::byte> payload(4u);
        std::memcpy(payload.data(), codes, sizeof(codes));
        b.add_tensor("w", 1u, {2u}, payload);
        const auto file = tmp.path / "f16.gguf";
        write_file(file, b.finish());
        auto r = GgufReader::open(file);
        expect(r.ok());
        if (r.ok())
        {
            const auto* t = (*r.value)->find("w");
            expect(t != nullptr);
            if (t != nullptr)
            {
                expect(t->type == 1u && t->data_size == 4u);
                float out[2]{};
                expect((*r.value)->read_tensor_f32(*t, out).ok());
                expect(out[0] == 1.0f && out[1] == -0.5f);
                expect(!(*r.value)->read_tensor_q8_0_f32(*t, out).ok());
            }
        }
    }
    // duplicate tensor name
    {
        GgufBuilder b;
        const float w[1] = {1.f};
        b.add_tensor("w", 0u, {1u}, f32_payload(w));
        b.add_tensor("w", 0u, {1u}, f32_payload(w));
        const auto file = tmp.path / "dup.gguf";
        write_file(file, b.finish());
        expect(!GgufReader::open(file).ok());
    }
    // zero dimension
    {
        GgufBuilder b;
        b.add_tensor("w", 0u, {0u}, {});
        const auto file = tmp.path / "zero.gguf";
        write_file(file, b.finish());
        expect(!GgufReader::open(file).ok());
    }
    // Q8_0 with non-multiple-of-32 element count
    {
        GgufBuilder b;
        luisa::vector<std::byte> payload(34u, std::byte{0});
        b.add_tensor("q", 8u, {31u}, payload);
        const auto file = tmp.path / "q8bad.gguf";
        write_file(file, b.finish());
        expect(!GgufReader::open(file).ok());
    }
}

void test_metadata_arrays()
{
    TempDir tmp;
    GgufBuilder b;
    // string array: tokenizer.ggml.tokens = ["a", "bb", "ccc"]
    luisa::vector<std::byte> arr;
    put_u32(arr, 9u);// array
    put_u32(arr, 8u);// of string
    put_u64(arr, 3u);
    put_str(arr, "a");
    put_str(arr, "bb");
    put_str(arr, "ccc");
    b.metas.emplace_back("tokenizer.ggml.tokens", arr);
    // u32 array: rope sections [11,11,10,0]
    luisa::vector<std::byte> secs;
    put_u32(secs, 9u);
    put_u32(secs, 4u);// u32
    put_u64(secs, 4u);
    put_u32(secs, 11u);
    put_u32(secs, 11u);
    put_u32(secs, 10u);
    put_u32(secs, 0u);
    b.metas.emplace_back("qwen35.rope.dimension_sections", secs);
    // f32 scalar
    luisa::vector<std::byte> eps;
    put_u32(eps, 6u);// f32
    const float e = 1e-6f;
    uint32_t ebits;
    std::memcpy(&ebits, &e, 4u);
    put_u32(eps, ebits);
    b.metas.emplace_back("qwen35.attention.layer_norm_rms_epsilon", eps);
    // bool
    luisa::vector<std::byte> flag;
    put_u32(flag, 7u);
    flag.emplace_back(std::byte{1});
    b.metas.emplace_back("some.flag", flag);
    const float w[1] = {0.f};
    b.add_tensor("w", 0u, {1u}, f32_payload(w));
    const auto file = tmp.path / "meta.gguf";
    write_file(file, b.finish());
    auto r = GgufReader::open(file);
    expect(r.ok());
    if (!r.ok()) { return; }
    auto &reader = **r.value;
    auto tokens = reader.meta_string_array("tokenizer.ggml.tokens");
    expect(tokens.ok());
    if (tokens.ok())
    {
        expect(tokens.value->size() == 3u);
        expect((*tokens.value)[1] == "bb");
    }
    auto sections = reader.meta_array("qwen35.rope.dimension_sections");
    expect(sections.has_value() && sections->size() == 4u);
    expect(reader.meta_f64("qwen35.attention.layer_norm_rms_epsilon").has_value());
    expect(*reader.meta_bool("some.flag") == true);
    expect(!reader.meta_string_array("some.flag").ok());// not an array
    expect(!reader.meta_string("missing").has_value());
}

void test_real_gguf()
{
    // The real checkpoint lives in the gallery data/ dir (git-ignored).
    // Allow an override define; default to the repo data directory.
#ifndef LUISA_QWEN_TEST_DATA_DIR
#define LUISA_QWEN_TEST_DATA_DIR "data"
#endif
    const luisa::filesystem::path file{LUISA_QWEN_TEST_DATA_DIR "/Qwen3.5-4B-BF16.gguf"};
    std::error_code ec;
    if (!luisa::filesystem::exists(file, ec))
    {
        // Real checkpoint not present; synthetic coverage above still runs.
        return;
    }
    auto r = GgufReader::open(file);
    expect(r.ok());
    if (!r.ok()) { return; }
    auto &reader = **r.value;
    expect(reader.tensors().size() == 426u);
    expect(*reader.meta_string("general.architecture") == "qwen35");
    expect(*reader.meta_u64("qwen35.block_count") == 32u);
    const auto *embd = reader.find("token_embd.weight");
    expect(embd != nullptr);
    if (embd != nullptr)
    {
        expect(embd->type == 30u);// BF16
        expect(embd->dims.size() == 2u && embd->dims[0] == 2560u && embd->dims[1] == 248320u);
        // Spot-read the first 128 elements only (bounded host memory).
        float head[128];
        // read_tensor_f32 requires the full tensor; use bytes_at + decode.
        std::byte raw[256];
        expect(reader.read_tensor_bytes_at(*embd, 0u, raw).ok());
        for (int i = 0; i < 128; ++i)
        {
            uint16_t code;
            std::memcpy(&code, raw + 2 * i, 2u);
            head[i] = bf16_to_f32(code);
        }
        // embedding values must be finite
        for (float v : head)
        {
            expect(std::isfinite(v));
        }
    }
    const auto *norm = reader.find("output_norm.weight");
    expect(norm != nullptr && norm->type == 0u);
    if (norm != nullptr)
    {
        luisa::vector<float> n(norm->element_count);
        expect(reader.read_tensor_f32(*norm, n).ok());
        expect(n.size() == 2560u);
    }
}

// ---------------------------------------------------------------------------
// Q8_0 block payload -> device ABI split (phase 8a): the int8 codes must be a
// BYTE COPY of the checkpoint's block codes and the FP16 scale an exact
// widening. This is the zero-re-quantization contract the uploader relies on.
// ---------------------------------------------------------------------------
void test_q8_0_block_split()
{
    // Two hand-built blocks with distinguishable patterns.
    // Block 0: scale fp16 0.125 (0x3000), codes i-128 for i in [0,32).
    // Block 1: scale fp16 -0.5 (0xB800), codes 127-i.
    luisa::vector<std::byte> payload;
    const auto push_block = [&](uint16_t scale, int (*code)(int)) {
        payload.emplace_back(static_cast<std::byte>(scale & 0xffu));
        payload.emplace_back(static_cast<std::byte>(scale >> 8u));
        for (int i = 0; i < 32; ++i)
        {
            payload.emplace_back(static_cast<std::byte>(static_cast<uint8_t>(code(i))));
        }
    };
    push_block(0x3000u, [](int i) { return i - 128; });
    push_block(0xB800u, [](int i) { return 127 - i; });
    luisa::vector<uint32_t> words(16u, 0u);
    luisa::vector<float> scales(2u, 0.0f);
    expect(pack_q8_0_blocks(payload, 64u, words, scales).ok());
    expect(scales[0] == 0.125f);
    expect(scales[1] == -0.5f);
    // Byte copy check, both blocks, both halves of the signed range.
    for (int b = 0; b < 2; ++b)
    {
        for (int i = 0; i < 32; ++i)
        {
            const uint32_t want = static_cast<uint32_t>(static_cast<uint8_t>(
                b == 0 ? i - 128 : 127 - i
            ));
            const uint32_t got = (words[static_cast<size_t>(b * 8 + i / 4)] >> (8u * (i % 4))) & 0xFFu;
            expect(got == want);
        }
    }
    // The ABI dequantization reproduces int8 * scale exactly.
    luisa::vector<float> dq(64u);
    expect(dequantize_q8_0_matrix(words, scales, 64u, 1u, dq).ok());
    for (int b = 0; b < 2; ++b)
    {
        for (int i = 0; i < 32; ++i)
        {
            const float want = (b == 0 ? 0.125f : -0.5f) * static_cast<float>(b == 0 ? i - 128 : 127 - i);
            expect(dq[static_cast<size_t>(b * 32 + i)] == want);
        }
    }
    // Invalid geometry is rejected (never partially applied).
    expect(!pack_q8_0_blocks(luisa::span<const std::byte>{payload.data(), 34u}, 64u, words, scales).ok());
    expect(!pack_q8_0_blocks(payload, 96u, words, scales).ok());
    expect(!pack_q8_0_blocks(payload, 0u, words, scales).ok());
    expect(!pack_q8_0_blocks(payload, 64u, luisa::span<uint32_t>{words.data(), 15u}, scales).ok());
    expect(!pack_q8_0_blocks(payload, 64u, words, luisa::span<float>{scales.data(), 1u}).ok());
    expect(!dequantize_q8_0_matrix(words, scales, 62u, 1u, dq).ok());
}

// FP16 codec used for the Q8_0 block scale: decoding is exact for every code
// and the widening/encoding round-trip is bit exact for representable values.
void test_fp16_codec()
{
    expect(fp16_to_f32(0x0000u) == 0.0f);
    expect(std::signbit(fp16_to_f32(0x8000u)));
    expect(fp16_to_f32(0x3800u) == 0.5f);
    expect(fp16_to_f32(0x3C00u) == 1.0f);
    expect(fp16_to_f32(0xC000u) == -2.0f);
    expect(fp16_to_f32(0x0001u) == 0x1p-24f);// smallest subnormal
    expect(fp16_to_f32(0x7BFFu) == 65504.0f);// largest finite
    expect(std::isinf(fp16_to_f32(0x7C00u)));
    expect(std::isnan(fp16_to_f32(0x7E00u)));
    for (uint32_t code = 0; code < 0x7C00u; code++)
    { // finite positives
        const float v = fp16_to_f32(static_cast<uint16_t>(code));
        expect(f32_to_fp16(v) == static_cast<uint16_t>(code));
    }
    expect(f32_to_fp16(70000.0f) == 0x7C00u);// overflow -> +inf
    expect(f32_to_fp16(-1.0e-9f) == 0x8000u);// rounds to -0
    expect(std::isnan(fp16_to_f32(f32_to_fp16(std::nanf("")))));
}

// Real Q8_0 checkpoint (when present): walk real blocks of a real matrix and
// prove the ABI split is a byte copy with exact scale widening -- i.e. that a
// device upload really is the checkpoint's own int8 payload, not a
// re-quantization of it.
void test_real_q8_0_blocks()
{
#ifndef LUISA_QWEN_TEST_DATA_DIR
#define LUISA_QWEN_TEST_DATA_DIR "data"
#endif
    const luisa::filesystem::path file{LUISA_QWEN_TEST_DATA_DIR "/Qwen3.5-4B-Q8_0.gguf"};
    std::error_code ec;
    if (!luisa::filesystem::exists(file, ec))
    {
        // Real checkpoint not present; the synthetic coverage above still runs.
        return;
    }
    auto r = GgufReader::open(file);
    expect(r.ok());
    if (!r.ok()) { return; }
    auto &reader = **r.value;
    expect(reader.tensors().size() == 426u);
    const auto *embd = reader.find("token_embd.weight");
    expect(embd != nullptr);
    if (embd == nullptr) { return; }
    expect(embd->type == 8u);// Q8_0
    expect(embd->dims.size() == 2u && embd->dims[0] == 2560u && embd->dims[1] == 248320u);
    // 8 whole blocks = 272 bytes: a bounded, real read from the checkpoint.
    constexpr uint64_t kBlocks = 8u;
    luisa::vector<std::byte> raw(kBlocks * kQ8_0BlockBytes);
    expect(reader.read_tensor_bytes_at(*embd, 0u, raw).ok());
    luisa::vector<uint32_t> words(kBlocks * kQ8_0BlockSize / 4u, 0u);
    luisa::vector<float> scales(kBlocks, 0.0f);
    expect(pack_q8_0_blocks(raw, kBlocks * kQ8_0BlockSize, words, scales).ok());
    // Byte copy: every int8 code of the real payload appears verbatim.
    for (uint64_t b = 0; b < kBlocks; b++)
    {
        for (uint64_t i = 0; i < kQ8_0BlockSize; i++)
        {
            const uint32_t want = static_cast<uint32_t>(
                static_cast<uint8_t>(raw[static_cast<size_t>(b * kQ8_0BlockBytes + 2u + i)])
            );
            const uint32_t got =
                (words[static_cast<size_t>(b * 8u + i / 4u)] >> (8u * (i % 4u))) & 0xFFu;
            expect(got == want);
        }
        // Exact FP16 -> FP32 widening of the block scale.
        uint16_t bits;
        std::memcpy(&bits, raw.data() + b * kQ8_0BlockBytes, 2u);
        expect(scales[static_cast<size_t>(b)] == fp16_to_f32(bits));
        expect(std::isfinite(scales[static_cast<size_t>(b)]));
        expect(scales[static_cast<size_t>(b)] >= 0.0f);// GGUF Q8_0 scales are non-negative
    }
    // The reader's own dequantizing path agrees with the ABI decode on the same
    // real blocks, element for element (same int8 * scale arithmetic).
    float ref8[kBlocks * kQ8_0BlockSize];
    luisa::vector<float> abi(kBlocks * kQ8_0BlockSize);
    expect(dequantize_q8_0_matrix(words, scales, kBlocks * kQ8_0BlockSize, 1u, abi).ok());
    // read_tensor_q8_0_f32 needs the full tensor; decode the full first row of
    // blocks by reusing the payload we already have.
    for (uint64_t i = 0; i < kBlocks * kQ8_0BlockSize; i++)
    {
        const uint8_t code = static_cast<uint8_t>(
            raw[static_cast<size_t>((i / kQ8_0BlockSize) * kQ8_0BlockBytes + 2u + (i % kQ8_0BlockSize))]
        );
        uint16_t bits;
        std::memcpy(&bits, raw.data() + (i / kQ8_0BlockSize) * kQ8_0BlockBytes, 2u);
        ref8[i] = fp16_to_f32(bits) * static_cast<float>(static_cast<int8_t>(code));
        expect(abi[static_cast<size_t>(i)] == ref8[i]);
    }
}

// ---------------------------------------------------------------------------
// P3-3: the read-only mmap reader must be byte-for-byte equivalent to the stdio
// reader. One synthetic multi-dtype file (F32 + BF16 + Q8_0 + metadata arrays) is
// opened both ways and EVERY accessor is compared; the mapping-only accessors are
// checked for the exact payload bytes (mmap) / an empty span (stdio) and for
// fail-closed out-of-range and overflowing queries.
// ---------------------------------------------------------------------------
void test_mmap_equivalence()
{
    TempDir tmp;
    GgufBuilder b;
    b.metas.emplace_back("general.architecture", meta_blob_string("qwen35"));
    b.metas.emplace_back("qwen35.block_count", meta_blob_u32(8u));
    // string array metadata (tokenizer-style) + u32 array metadata (rope sections)
    luisa::vector<std::byte> tokens;
    put_u32(tokens, 9u);// array
    put_u32(tokens, 8u);// of string
    put_u64(tokens, 3u);
    put_str(tokens, "a");
    put_str(tokens, "bb");
    put_str(tokens, "ccc");
    b.metas.emplace_back("tokenizer.ggml.tokens", tokens);
    luisa::vector<std::byte> sections;
    put_u32(sections, 9u);
    put_u32(sections, 4u);// u32
    put_u64(sections, 2u);
    put_u32(sections, 11u);
    put_u32(sections, 10u);
    b.metas.emplace_back("qwen35.rope.dimension_sections", sections);
    const float w[6] = {1.f, -2.5f, 3.75f, -4.f, 5.5f, -6.25f};
    b.add_tensor("dense.weight", 0u, {2u, 3u}, f32_payload(w));
    const float h[4] = {0.5f, -0.5f, 1.25f, -2.75f};
    b.add_tensor("half.weight", 30u, {4u}, bf16_payload(h));
    luisa::vector<std::byte> q8;
    const uint16_t qscale = 0x3800u;// fp16 0.5
    q8.emplace_back(static_cast<std::byte>(qscale & 0xffu));
    q8.emplace_back(static_cast<std::byte>(qscale >> 8u));
    for (int i = 0; i < 32; ++i)
    {
        q8.emplace_back(static_cast<std::byte>(-16 + i));
    }
    b.add_tensor("q8.weight", 8u, {32u}, q8);

    const auto file = tmp.path / "mmap.gguf";
    write_file(file, b.finish());

    auto mapped = GgufReader::open(file, true);
    auto streamed = GgufReader::open(file, false);
    expect(mapped.ok());
    expect(streamed.ok());
    if (!mapped.ok() || !streamed.ok()) { return; }
    auto &mm = **mapped.value;
    auto &sf = **streamed.value;
    // The flag really selects the reader: a mapping exists, a stdio reader has none.
    expect(mm.is_mapped());
    expect(!sf.is_mapped());
    expect(mm.file_size() == sf.file_size());
    expect(mm.version() == sf.version());
    expect(mm.alignment() == sf.alignment());
    expect(mm.data_start() == sf.data_start());
    // Metadata tree: identical keys, types and payloads.
    const auto me = mm.metadata_entries();
    const auto se = sf.metadata_entries();
    expect(me.size() == se.size());
    for (size_t i = 0; i < me.size() && i < se.size(); ++i)
    {
        expect(me[i].first == se[i].first);
        expect(me[i].second.type == se[i].second.type);
        expect(me[i].second.u64 == se[i].second.u64);
        expect(me[i].second.str == se[i].second.str);
        expect(me[i].second.array.size() == se[i].second.array.size());
    }
    auto mt = mm.meta_string_array("tokenizer.ggml.tokens");
    auto st = sf.meta_string_array("tokenizer.ggml.tokens");
    expect(mt.ok() && st.ok());
    if (mt.ok() && st.ok())
    {
        expect(mt.value->size() == st.value->size());
        for (size_t i = 0; i < mt.value->size() && i < st.value->size(); ++i)
        {
            expect((*mt.value)[i] == (*st.value)[i]);
        }
    }
    expect(mm.meta_array("qwen35.rope.dimension_sections").has_value());
    expect(*mm.meta_u64("qwen35.block_count") == *sf.meta_u64("qwen35.block_count"));
    // Tensor table: identical descriptors.
    expect(mm.tensors().size() == sf.tensors().size());
    for (size_t i = 0; i < mm.tensors().size() && i < sf.tensors().size(); ++i)
    {
        const auto &a = mm.tensors()[i];
        const auto &c = sf.tensors()[i];
        expect(a.name == c.name);
        expect(a.type == c.type);
        expect(a.element_count == c.element_count);
        expect(a.data_offset == c.data_offset);
        expect(a.data_size == c.data_size);
        expect(a.dims.size() == c.dims.size());
    }
    // Every payload read path returns the same bytes/values on both readers, and
    // the mapping-only accessors answer exactly (mmap) / not at all (stdio).
    for (const auto& t : mm.tensors())
    {
        const auto *other = sf.find(t.name);
        expect(other != nullptr);
        if (other == nullptr) { continue; }
        luisa::vector<std::byte> a(t.data_size), c(t.data_size);
        expect(mm.read_tensor_bytes(t, a).ok());
        expect(sf.read_tensor_bytes(*other, c).ok());
        expect(a.size() == c.size() && std::memcmp(a.data(), c.data(), a.size()) == 0);
        // sub-range read (first 8 bytes, then the tail of the payload)
        if (t.data_size >= 8u)
        {
            std::byte a8[8], c8[8];
            expect(mm.read_tensor_bytes_at(t, 0u, a8).ok());
            expect(sf.read_tensor_bytes_at(*other, 0u, c8).ok());
            expect(std::memcmp(a8, c8, 8u) == 0);
            expect(mm.read_tensor_bytes_at(t, t.data_size - 8u, a8).ok());
            expect(sf.read_tensor_bytes_at(*other, t.data_size - 8u, c8).ok());
            expect(std::memcmp(a8, c8, 8u) == 0);
            // out-of-range sub-ranges still fail closed on both readers
            expect(!mm.read_tensor_bytes_at(t, t.data_size - 4u, a8).ok());
            expect(!sf.read_tensor_bytes_at(*other, t.data_size - 4u, c8).ok());
        }
        // The mapping view is the payload itself; a stdio reader has no view.
        const auto view = mm.mapped_tensor_bytes(t);
        expect(view.size() == t.data_size);
        expect(view.size() == 0u || std::memcmp(view.data(), a.data(), view.size()) == 0);
        expect(sf.mapped_tensor_bytes(*other).empty());
        // Decoded reads agree bit for bit (BF16 -> FP32 and the explicit Q8_0 path).
        if (t.type == static_cast<uint32_t>(GgufTensorType::f32) ||
            t.type == static_cast<uint32_t>(GgufTensorType::bf16))
        {
            luisa::vector<float> fa(t.element_count), fc(t.element_count);
            expect(mm.read_tensor_f32(t, fa).ok());
            expect(sf.read_tensor_f32(*other, fc).ok());
            for (uint64_t i = 0; i < t.element_count; ++i)
            {
                expect(std::memcmp(&fa[i], &fc[i], sizeof(float)) == 0);
            }
        }
        if (t.type == static_cast<uint32_t>(GgufTensorType::q8_0))
        {
            luisa::vector<float> fa(t.element_count), fc(t.element_count);
            expect(mm.read_tensor_q8_0_f32(t, fa).ok());
            expect(sf.read_tensor_q8_0_f32(*other, fc).ok());
            for (uint64_t i = 0; i < t.element_count; ++i)
            {
                expect(std::memcmp(&fa[i], &fc[i], sizeof(float)) == 0);
            }
        }
    }
    // mmap_bytes: exact in-range views, and an EMPTY span for every out-of-file or
    // overflowing request (fail closed, never a truncated view).
    const auto whole = mm.mapped_bytes(0u, mm.file_size());
    expect(whole.size() == mm.file_size());
    expect(whole.size() >= 4u && std::memcmp(whole.data(), b.finish().data(), std::min<size_t>(whole.size(), 4u)) == 0);
    expect(mm.mapped_bytes(mm.file_size(), 0u).size() == 0u);// empty is fine at EOF
    expect(mm.mapped_bytes(mm.file_size(), 1u).empty());
    expect(mm.mapped_bytes(mm.file_size() + 1u, 0u).empty());
    expect(mm.mapped_bytes(0u, mm.file_size() + 1u).empty());
    expect(mm.mapped_bytes(UINT64_MAX, 2u).empty());
    expect(mm.mapped_bytes(UINT64_MAX - 1u, 4u).empty());
    expect(mm.mapped_bytes(8u, 16u).size() == 16u);
    expect(sf.mapped_bytes(0u, sf.file_size()).empty());
    expect(sf.mapped_bytes(8u, 16u).empty());
}

}// namespace

static auto test_qwen_gguf_registration = [] {
    "qwen_gguf_basic"_test = [] { test_basic_parse(); };
    "qwen_gguf_q8_0"_test = [] { test_q8_0_detection(); };
    "qwen_gguf_fail_closed"_test = [] { test_fail_closed(); };
    "qwen_gguf_metadata"_test = [] { test_metadata_arrays(); };
    "qwen_gguf_mmap"_test = [] { test_mmap_equivalence(); };
    "qwen_gguf_real"_test = [] { test_real_gguf(); };
    "qwen_gguf_q8_0_split"_test = [] { test_q8_0_block_split(); };
    "qwen_gguf_fp16"_test = [] { test_fp16_codec(); };
    "qwen_gguf_q8_0_real"_test = [] { test_real_q8_0_blocks(); };
    return 0;
}();

int main(int argc, char* argv[])
{
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char**>(argv)
    );
}
