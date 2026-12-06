// Qwen4-35B-A3B engine layer -- deterministic mock checkpoint generator.
// SplitMix64-driven, no exceptions; every failure is a Status.
#include "qwen4/qwen4_mock.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <io.h>
#endif

namespace luisa::qwen4 {
namespace {

using luisa::qwen::bf16_to_f32;
using luisa::qwen::checked_mul;
using luisa::qwen::dequantize_iq4_nl_block;
using luisa::qwen::dequantize_q5_1_block;
using luisa::qwen::f32_to_bf16;
using luisa::qwen::fp16_to_f32;
using luisa::qwen::quantize_iq4_nl_block;
using luisa::qwen::quantize_q5_1_block;
using luisa::qwen::quantize_q8_0_block;

// Fixture size cap: the mock is a test fixture generator, never a way to
// materialize the canonical 60 GiB checkpoint on host.
constexpr uint64_t kMaxMockElements = 256ull * 1024ull * 1024ull;// 1 GiB of FP32

struct SplitMix64 {
    uint64_t s;
    [[nodiscard]] uint64_t next() noexcept {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    // Uniform in [lo, hi) with 53-bit mantissa resolution.
    [[nodiscard]] float uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    void fill(luisa::span<float> out, float lo, float hi) noexcept {
        for (auto &v : out) { v = uniform(lo, hi); }
    }
};

[[nodiscard]] bool role_is_norm(Qwen4TensorRole role) noexcept {
    switch (role) {
        case Qwen4TensorRole::gdn_a_log:
        case Qwen4TensorRole::gdn_dt_bias: return false;
        default: break;
    }
    // 1-D roles other than a_log/dt_bias are norms (hc/ple/qsa/gdn_out norms).
    const auto name = qwen4_tensor_role_name(role);
    return name.find("norm") != luisa::string_view::npos;
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 writer (little-endian, 32-byte data alignment).
// ---------------------------------------------------------------------------
struct GgufOut {
    luisa::vector<std::byte> bytes;
    void u16(uint16_t v) {
        bytes.emplace_back(static_cast<std::byte>(v & 0xffu));
        bytes.emplace_back(static_cast<std::byte>((v >> 8u) & 0xffu));
    }
    void u32(uint32_t v) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            bytes.emplace_back(static_cast<std::byte>((v >> (8u * i)) & 0xffu));
        }
    }
    void u64(uint64_t v) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            bytes.emplace_back(static_cast<std::byte>((v >> (8u * i)) & 0xffu));
        }
    }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    void str(luisa::string_view s) {
        u64(s.size());
        for (const char c : s) { bytes.emplace_back(static_cast<std::byte>(c)); }
    }
    void pad32() {
        while (bytes.size() % 32u != 0u) { bytes.emplace_back(std::byte{0}); }
    }
};

struct GgufKv {
    luisa::string key;
    luisa::vector<std::byte> encoded;// type tag (u32) + value payload
};

void kv_u16(luisa::vector<GgufKv> &out, luisa::string_view key, uint16_t v) {
    GgufOut e;
    e.u32(2u);
    e.u16(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_u32(luisa::vector<GgufKv> &out, luisa::string_view key, uint32_t v) {
    GgufOut e;
    e.u32(4u);
    e.u32(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_u64(luisa::vector<GgufKv> &out, luisa::string_view key, uint64_t v) {
    GgufOut e;
    e.u32(10u);
    e.u64(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_i64(luisa::vector<GgufKv> &out, luisa::string_view key, int64_t v) {
    GgufOut e;
    e.u32(11u);
    e.i64(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_bool(luisa::vector<GgufKv> &out, luisa::string_view key, bool v) {
    GgufOut e;
    e.u32(7u);
    e.bytes.emplace_back(static_cast<std::byte>(v ? 1u : 0u));
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_string(luisa::vector<GgufKv> &out, luisa::string_view key, luisa::string_view v) {
    GgufOut e;
    e.u32(8u);
    e.str(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_i64_array(luisa::vector<GgufKv> &out, luisa::string_view key, luisa::span<const int64_t> v) {
    GgufOut e;
    e.u32(9u);
    e.u32(11u);
    e.u64(v.size());
    for (const auto x : v) { e.i64(x); }
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_u64_array(luisa::vector<GgufKv> &out, luisa::string_view key, luisa::span<const uint64_t> v) {
    GgufOut e;
    e.u32(9u);
    e.u32(10u);
    e.u64(v.size());
    for (const auto x : v) { e.u64(x); }
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}

struct GgufTensorEntry {
    luisa::string name;
    uint32_t type{0};
    luisa::vector<uint64_t> dims;
    luisa::vector<std::byte> payload;
};

[[nodiscard]] Status write_gguf_file(const luisa::filesystem::path &path,
                                     const luisa::vector<GgufKv> &metas,
                                     const luisa::vector<GgufTensorEntry> &tensors) noexcept {
    GgufOut h;
    h.u32(0x46554747u);// "GGUF"
    h.u32(3u);
    h.u64(tensors.size());
    h.u64(metas.size());
    for (const auto &kv : metas) {
        h.str(kv.key);
        h.bytes.insert(h.bytes.end(), kv.encoded.begin(), kv.encoded.end());
    }
    uint64_t rel = 0u;
    luisa::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto &t : tensors) {
        offsets.emplace_back(rel);
        rel += t.payload.size();
        rel = (rel + 31u) & ~31ull;
    }
    for (size_t i = 0u; i < tensors.size(); ++i) {
        const auto &t = tensors[i];
        h.str(t.name);
        h.u32(static_cast<uint32_t>(t.dims.size()));
        for (const auto d : t.dims) { h.u64(d); }
        h.u32(t.type);
        h.u64(offsets[i]);
    }
    h.pad32();
    const uint64_t data_start = h.bytes.size();
#ifdef _WIN32
    std::FILE *f = _wfopen(path.c_str(), L"wb");
#else
    std::FILE *f = std::fopen(path.c_str(), "wb");
#endif
    if (f == nullptr) {
        return Status::error(StatusCode::io_error, "cannot create GGUF file",
                             luisa::to_string(path));
    }
    const auto write_bytes = [&](const void *data, size_t size) -> bool {
        return size == 0u || std::fwrite(data, 1u, size, f) == size;
    };
    bool ok = write_bytes(h.bytes.data(), h.bytes.size());
    uint64_t pos = data_start;
    for (size_t i = 0u; ok && i < tensors.size(); ++i) {
        const auto &t = tensors[i];
        const uint64_t abs = data_start + offsets[i];
        while (pos < abs) {
            const std::byte zero{0};
            if (!write_bytes(&zero, 1u)) { ok = false; break; }
            ++pos;
        }
        if (ok && !write_bytes(t.payload.data(), t.payload.size())) { ok = false; }
        pos += t.payload.size();
    }
    if (std::fclose(f) != 0) { ok = false; }
    if (!ok) {
        return Status::error(StatusCode::io_error, "GGUF file write failed",
                             luisa::to_string(path));
    }
    return Status::success();
}

[[nodiscard]] luisa::vector<std::byte> encode_f32(luisa::span<const float> values) {
    luisa::vector<std::byte> out;
    luisa::vector_resize(out, values.size_bytes());
    std::memcpy(out.data(), values.data(), values.size_bytes());
    return out;
}

[[nodiscard]] luisa::vector<std::byte> encode_bf16(luisa::span<const float> values) {
    luisa::vector<std::byte> out;
    luisa::vector_resize(out, values.size() * 2u);// every byte is written below
    for (size_t i = 0u; i < values.size(); ++i) {
        const uint16_t code = f32_to_bf16(values[i]);
        out[2u * i] = static_cast<std::byte>(code & 0xffu);
        out[2u * i + 1u] = static_cast<std::byte>((code >> 8u) & 0xffu);
    }
    return out;
}

[[nodiscard]] Status encode_ple_bytes(Qwen4PleFormat fmt, luisa::span<const float> values,
                                      luisa::vector<std::byte> &out) noexcept {
    using namespace luisa::qwen;
    out.clear();
    if (fmt == Qwen4PleFormat::bf16) {
        out = encode_bf16(values);
        return Status::success();
    }
    if (values.size() % 32u != 0u) {
        return Status::error(StatusCode::invalid_argument,
                             "PLE table element count is not a multiple of 32", "ple_table");
    }
    const uint64_t blocks = values.size() / 32u;
    const uint64_t block_bytes = fmt == Qwen4PleFormat::q8_0    ? kQ8_0BlockBytes
                                 : fmt == Qwen4PleFormat::q5_1  ? kQ5_1BlockBytes
                                                                : kIQ4_NLBlockBytes;
    // Every block writer below fills its whole block, so no zero fill is needed.
    luisa::vector_resize(out, static_cast<size_t>(blocks * block_bytes));
    for (uint64_t b = 0u; b < blocks; ++b) {
        const float *src = values.data() + b * 32u;
        std::byte *dst = out.data() + b * block_bytes;
        Status s = Status::success();
        switch (fmt) {
            case Qwen4PleFormat::q8_0: s = quantize_q8_0_block(src, dst); break;
            case Qwen4PleFormat::q5_1: s = quantize_q5_1_block(src, dst); break;
            case Qwen4PleFormat::iq4_nl: s = quantize_iq4_nl_block(src, dst); break;
            default: break;
        }
        if (!s.ok()) { return s; }
    }
    return Status::success();
}

[[nodiscard]] Status decode_ple_bytes(Qwen4PleFormat fmt, luisa::span<const std::byte> bytes,
                                      luisa::span<float> out) noexcept {
    using namespace luisa::qwen;
    if (out.size() % 32u != 0u && fmt != Qwen4PleFormat::bf16) {
        return Status::error(StatusCode::invalid_argument,
                             "PLE table element count is not a multiple of 32", "ple_table");
    }
    if (fmt == Qwen4PleFormat::bf16) {
        if (bytes.size() != out.size() * 2u) {
            return Status::error(StatusCode::invalid_argument, "PLE byte size mismatch", "ple_table");
        }
        for (size_t i = 0u; i < out.size(); ++i) {
            const auto lo = static_cast<uint32_t>(static_cast<uint8_t>(bytes[2u * i]));
            const auto hi = static_cast<uint32_t>(static_cast<uint8_t>(bytes[2u * i + 1u]));
            out[i] = bf16_to_f32(static_cast<uint16_t>(lo | (hi << 8u)));
        }
        return Status::success();
    }
    const uint64_t block_bytes = fmt == Qwen4PleFormat::q8_0    ? kQ8_0BlockBytes
                                 : fmt == Qwen4PleFormat::q5_1  ? kQ5_1BlockBytes
                                                                : kIQ4_NLBlockBytes;
    const uint64_t blocks = out.size() / 32u;
    if (bytes.size() != blocks * block_bytes) {
        return Status::error(StatusCode::invalid_argument, "PLE byte size mismatch", "ple_table");
    }
    for (uint64_t b = 0u; b < blocks; ++b) {
        const std::byte *src = bytes.data() + b * block_bytes;
        float *dst = out.data() + b * 32u;
        switch (fmt) {
            case Qwen4PleFormat::q8_0:
                for (uint32_t j = 0u; j < 32u; ++j) {
                    uint16_t bits = 0;
                    std::memcpy(&bits, src, 2u);
                    dst[j] = fp16_to_f32(bits) *
                             static_cast<float>(static_cast<int8_t>(src[2u + j]));
                }
                break;
            case Qwen4PleFormat::q5_1: dequantize_q5_1_block(src, dst); break;
            case Qwen4PleFormat::iq4_nl: dequantize_iq4_nl_block(src, dst); break;
            default: break;
        }
    }
    return Status::success();
}

}// namespace

// ---------------------------------------------------------------------------
// Qwen4MockCheckpoint
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4MockCheckpoint>
Qwen4MockCheckpoint::generate(const Qwen4Geometry &geom, uint64_t seed,
                              Qwen4PleFormat ple_format,
                              Qwen4NormConvention norm_conv) noexcept {
    if (auto s = geom.validate(); !s.ok()) {
        return Result<Qwen4MockCheckpoint>::failure(std::move(s));
    }
    // Size cap (fail closed, never a silent partial checkpoint).
    uint64_t total_elements = geom.ple_table_rows * geom.ple_head_dim;
    for (uint32_t layer = 0u; layer < geom.num_layers; ++layer) {
        total_elements += 3ull * geom.moe_intermediate_size * geom.hidden_size * geom.moe_num_experts;
    }
    if (geom.has_mtp) {
        total_elements += 3ull * geom.moe_intermediate_size * geom.hidden_size * geom.moe_num_experts;
    }
    const auto required = qwen4_required_persistent_tensors(geom, geom.has_mtp);
    for (const auto &req : required) { total_elements += req.rows * req.cols; }
    if (total_elements > kMaxMockElements) {
        return Result<Qwen4MockCheckpoint>::failure(
            StatusCode::out_of_memory,
            "mock checkpoint exceeds the fixture size cap; use a scaled geometry",
            "generate");
    }

    Qwen4MockCheckpoint out;
    out.geometry = geom;
    out.has_mtp = geom.has_mtp;
    out.norm_convention = norm_conv;
    out.ple_format = ple_format;
    out.hash_params = Qwen4PleHashParams::default_for_geometry(geom);
    if (auto s = out.hash_params.validate(geom); !s.ok()) {
        return Result<Qwen4MockCheckpoint>::failure(std::move(s));
    }

    SplitMix64 rng{seed};
    const auto fill_matrix = [&](luisa::span<float> values, uint64_t k) {
        const float s = 0.5f / std::sqrt(static_cast<float>(k));
        rng.fill(values, -s, s);
    };
    // Persistent tensors.
    out.persistent.reserve(required.size());
    for (const auto &req : required) {
        MockTensor t;
        t.role = req.role;
        t.layer = req.layer;
        t.rows = req.rows;
        t.cols = req.cols;
        luisa::vector_resize(t.values, static_cast<size_t>(req.rows * req.cols));
        luisa::span<float> values{t.values};
        if (req.role == Qwen4TensorRole::gdn_a_log) {
            rng.fill(values, -1.5f, -0.5f);
        } else if (req.role == Qwen4TensorRole::gdn_dt_bias) {
            rng.fill(values, -0.5f, 0.5f);
        } else if (req.cols == 1u && role_is_norm(req.role)) {
            if (norm_conv == Qwen4NormConvention::one_plus_w) {
                rng.fill(values, -0.1f, 0.1f);
            } else {
                rng.fill(values, 0.9f, 1.1f);
            }
        } else {
            fill_matrix(values, req.cols);
        }
        out.persistent.emplace_back(std::move(t));
    }
    // Routed experts.
    const auto fill_experts = [&](uint32_t layer, bool is_mtp) {
        for (uint32_t e = 0u; e < geom.moe_num_experts; ++e) {
            MockExpert x;
            x.layer = layer;
            x.expert_id = e;
            x.is_mtp = is_mtp;
            const uint64_t mat = static_cast<uint64_t>(geom.moe_intermediate_size) * geom.hidden_size;
            luisa::vector_resize(x.gate, static_cast<size_t>(mat));
            luisa::vector_resize(x.up, static_cast<size_t>(mat));
            luisa::vector_resize(x.down, static_cast<size_t>(mat));
            fill_matrix(x.gate, geom.hidden_size);
            fill_matrix(x.up, geom.hidden_size);
            fill_matrix(x.down, geom.moe_intermediate_size);
            out.experts.emplace_back(std::move(x));
        }
    };
    for (uint32_t layer = 0u; layer < geom.num_layers; ++layer) { fill_experts(layer, false); }
    if (geom.has_mtp) { fill_experts(0u, true); }
    // PLE table (master -> encoded bytes -> exact dequantized reference).
    {
        luisa::vector<float> master;
        luisa::vector_resize(master,
                             static_cast<size_t>(geom.ple_table_rows) * geom.ple_head_dim);
        rng.fill(master, -0.5f, 0.5f);
        if (auto s = encode_ple_bytes(ple_format, master, out.ple_table_bytes); !s.ok()) {
            return Result<Qwen4MockCheckpoint>::failure(std::move(s));
        }
        luisa::vector_resize(out.ple_table_f32, master.size());
        if (auto s = decode_ple_bytes(ple_format, out.ple_table_bytes, out.ple_table_f32);
            !s.ok()) {
            return Result<Qwen4MockCheckpoint>::failure(std::move(s));
        }
    }
    return Result<Qwen4MockCheckpoint>::success(std::move(out));
}

[[nodiscard]] const Qwen4MockCheckpoint::MockTensor *
Qwen4MockCheckpoint::find(Qwen4TensorRole role, uint32_t layer) const noexcept {
    for (const auto &t : persistent) {
        if (t.role == role && t.layer == layer) { return &t; }
    }
    return nullptr;
}

[[nodiscard]] const Qwen4MockCheckpoint::MockExpert *
Qwen4MockCheckpoint::find_expert(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept {
    for (const auto &x : experts) {
        if (x.layer == layer && x.is_mtp == is_mtp && x.expert_id == expert_id) { return &x; }
    }
    return nullptr;
}

[[nodiscard]] Result<luisa::vector<std::byte>>
Qwen4MockCheckpoint::encode_ple_table(Qwen4PleFormat fmt) const noexcept {
    if (fmt == ple_format) {
        return Result<luisa::vector<std::byte>>::success(ple_table_bytes);
    }
    luisa::vector<std::byte> out;
    if (auto s = encode_ple_bytes(fmt, ple_table_f32, out); !s.ok()) {
        return Result<luisa::vector<std::byte>>::failure(std::move(s));
    }
    return Result<luisa::vector<std::byte>>::success(std::move(out));
}

namespace {

// Shared metadata: full qwen4.* geometry + hash contract.
void write_geometry_metadata(luisa::vector<GgufKv> &metas, const Qwen4Geometry &g,
                             const Qwen4PleHashParams &p) {
    kv_string(metas, "general.architecture", "qwen4");
    kv_u32(metas, "qwen4.hidden_size", g.hidden_size);
    kv_u32(metas, "qwen4.hc_streams", g.hc_streams);
    kv_u32(metas, "qwen4.hc_bottleneck", g.hc_bottleneck);
    kv_u32(metas, "qwen4.num_layers", g.num_layers);
    kv_u32(metas, "qwen4.qsa_interval", g.qsa_interval);
    kv_u32(metas, "qwen4.ple_layer", g.ple_layer);
    kv_u32(metas, "qwen4.vocab_size", g.vocab_size);
    kv_u64(metas, "qwen4.max_context_native", g.max_context_native);
    kv_u32(metas, "qwen4.gdn_qk_heads", g.gdn_qk_heads);
    kv_u32(metas, "qwen4.gdn_v_heads", g.gdn_v_heads);
    kv_u32(metas, "qwen4.gdn_head_dim", g.gdn_head_dim);
    kv_u32(metas, "qwen4.gdn_conv_kernel", g.gdn_conv_kernel);
    kv_u32(metas, "qwen4.qsa_q_heads", g.qsa_q_heads);
    kv_u32(metas, "qwen4.qsa_kv_heads", g.qsa_kv_heads);
    kv_u32(metas, "qwen4.qsa_head_dim", g.qsa_head_dim);
    kv_u32(metas, "qwen4.qsa_rope_dims", g.qsa_rope_dims);
    kv_u32(metas, "qwen4.qsa_idx_q_heads", g.qsa_idx_q_heads);
    kv_u32(metas, "qwen4.qsa_idx_head_dim", g.qsa_idx_head_dim);
    kv_u32(metas, "qwen4.qsa_block_size", g.qsa_block_size);
    kv_u32(metas, "qwen4.qsa_top_k_blocks", g.qsa_top_k_blocks);
    kv_u32(metas, "qwen4.moe_num_experts", g.moe_num_experts);
    kv_u32(metas, "qwen4.moe_top_k", g.moe_top_k);
    kv_u32(metas, "qwen4.moe_intermediate_size", g.moe_intermediate_size);
    kv_u32(metas, "qwen4.moe_shared_intermediate_size", g.moe_shared_intermediate_size);
    kv_u32(metas, "qwen4.ple_bigram_heads", g.ple_bigram_heads);
    kv_u32(metas, "qwen4.ple_trigram_heads", g.ple_trigram_heads);
    kv_u32(metas, "qwen4.ple_head_dim", g.ple_head_dim);
    kv_u64(metas, "qwen4.ple_table_rows", g.ple_table_rows);
    kv_u32(metas, "qwen4.ple_conv_kernel", g.ple_conv_kernel);
    kv_u32(metas, "qwen4.ple_conv_dilation", g.ple_conv_dilation);
    kv_bool(metas, "qwen4.has_mtp", g.has_mtp);
    int64_t multipliers_signed[3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        multipliers_signed[i] = static_cast<int64_t>(p.multipliers[i]);
    }
    kv_i64_array(metas, "qwen4.ple.multipliers",
                 luisa::span<const int64_t>{multipliers_signed, 3u});
    kv_i64_array(metas, "qwen4.ple.primes", luisa::span<const int64_t>{p.primes, 16u});
    kv_u64_array(metas, "qwen4.ple.offsets", luisa::span<const uint64_t>{p.offsets, 16u});
    kv_i64(metas, "qwen4.ple.eos_token_id", p.ple_eos_token_id);
    kv_i64(metas, "qwen4.ple.pad_token_id", p.ple_pad_token_id);
}

}// namespace

[[nodiscard]] Status Qwen4MockCheckpoint::write_gguf_split(
    const luisa::filesystem::path &dir, luisa::string_view prefix,
    luisa::filesystem::path *out_split1, luisa::filesystem::path *out_split2) const noexcept {
    std::error_code ec;
    luisa::filesystem::create_directories(dir, ec);
    if (ec) {
        return Status::error(StatusCode::io_error, "cannot create mock checkpoint directory",
                             luisa::to_string(dir));
    }
    // ---- split 1 -------------------------------------------------------------
    luisa::vector<GgufKv> metas;
    kv_string(metas, "general.name", "qwen4-mock");
    kv_u16(metas, "split.no", 0u);
    kv_u16(metas, "split.count", 2u);
    write_geometry_metadata(metas, geometry, hash_params);
    luisa::vector<GgufTensorEntry> tensors;
    tensors.reserve(persistent.size() + experts.size() * 3u);
    for (const auto &t : persistent) {
        GgufTensorEntry e;
        e.name = qwen4_persistent_tensor_name(t.role, t.layer);
        const auto [rows, cols] = qwen4_persistent_tensor_shape(t.role, geometry);
        if (cols > 1u && t.role != Qwen4TensorRole::gdn_conv1d_weight &&
            t.role != Qwen4TensorRole::ple_conv_weight) {
            e.type = 30u;// BF16 matrices
            e.dims = {cols, rows};
            e.payload = encode_bf16(t.values);
        } else if (cols == 1u) {
            e.type = 0u;// F32 1-D
            e.dims = {rows};
            e.payload = encode_f32(t.values);
        } else {
            e.type = 0u;// F32 depthwise conv, ne order {kernel, channels}
            e.dims = {cols, rows};
            e.payload = encode_f32(t.values);
        }
        tensors.emplace_back(std::move(e));
    }
    for (const auto &x : experts) {
        const uint64_t H = geometry.hidden_size;
        const uint64_t I = geometry.moe_intermediate_size;
        const auto add = [&](luisa::string_view part, const luisa::vector<float> &values,
                             uint64_t rows, uint64_t cols) {
            GgufTensorEntry e;
            e.name = qwen4_routed_expert_tensor_name(x.layer, x.is_mtp, x.expert_id, part);
            e.type = 30u;
            e.dims = {cols, rows};
            e.payload = encode_bf16(values);
            tensors.emplace_back(std::move(e));
        };
        add("gate", x.gate, I, H);
        add("up", x.up, I, H);
        add("down", x.down, H, I);
    }
    luisa::filesystem::path split1 = dir / (luisa::string{prefix} + "-00001-of-00002.gguf");
    if (auto s = write_gguf_file(split1, metas, tensors); !s.ok()) { return s; }
    // ---- split 2 -------------------------------------------------------------
    luisa::vector<GgufKv> metas2;
    kv_string(metas2, "general.architecture", "qwen4");
    kv_u16(metas2, "split.no", 1u);
    kv_u16(metas2, "split.count", 2u);
    luisa::vector<GgufTensorEntry> tensors2;
    GgufTensorEntry table;
    table.name = luisa::string{kQwen4PleTensorName};
    table.type = qwen4_ple_format_gguf_type(ple_format);
    table.dims = {geometry.ple_head_dim, geometry.ple_table_rows};
    table.payload = ple_table_bytes;
    tensors2.emplace_back(std::move(table));
    luisa::filesystem::path split2 = dir / (luisa::string{prefix} + "-00002-of-00002.gguf");
    if (auto s = write_gguf_file(split2, metas2, tensors2); !s.ok()) { return s; }
    if (out_split1 != nullptr) { *out_split1 = split1; }
    if (out_split2 != nullptr) { *out_split2 = split2; }
    return Status::success();
}

[[nodiscard]] Status Qwen4MockCheckpoint::write_standalone_ple_gguf(
    const luisa::filesystem::path &path, Qwen4PleFormat fmt) const noexcept {
    auto encoded = encode_ple_table(fmt);
    if (!encoded.ok()) { return std::move(encoded.status); }
    // Mimic the shipped engram *.gguf_file tables: stamped as slot 2 of 2.
    luisa::vector<GgufKv> metas;
    kv_string(metas, "general.architecture", "qwen4");
    kv_u16(metas, "split.no", 1u);
    kv_u16(metas, "split.count", 2u);
    luisa::vector<GgufTensorEntry> tensors;
    GgufTensorEntry table;
    table.name = luisa::string{kQwen4PleTensorName};
    table.type = qwen4_ple_format_gguf_type(fmt);
    table.dims = {geometry.ple_head_dim, geometry.ple_table_rows};
    table.payload = std::move(*encoded.value);
    tensors.emplace_back(std::move(table));
    return write_gguf_file(path, metas, tensors);
}

}// namespace luisa::qwen4
