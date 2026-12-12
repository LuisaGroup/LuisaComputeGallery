// Qwen4-35B-A3B engine layer -- deterministic mock checkpoint generator.
// SplitMix64-driven, no exceptions; every failure is a Status.
#include "inference/qwen4/qwen4_mock.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <io.h>
#endif

namespace luisa::qwen4
{
namespace
{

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
    [[nodiscard]] uint64_t next() noexcept
    {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31u);
    }
    // Uniform in [lo, hi) with 53-bit mantissa resolution.
    [[nodiscard]] float uniform(float lo, float hi) noexcept
    {
        const double u = static_cast<double>(next() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(lo + (hi - lo) * u);
    }
    void fill(luisa::span<float> out, float lo, float hi) noexcept
    {
        for (auto& v : out)
        {
            v = uniform(lo, hi);
        }
    }
};

[[nodiscard]] bool role_is_norm(Qwen4TensorRole role) noexcept
{
    switch (role)
    {
        case Qwen4TensorRole::gdn_a_log:
    case Qwen4TensorRole::gdn_dt_bias:
        return false;
    default:
        break;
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
    void                     u16(uint16_t v)
    {
        bytes.emplace_back(static_cast<std::byte>(v & 0xffu));
        bytes.emplace_back(static_cast<std::byte>((v >> 8u) & 0xffu));
    }
    void u32(uint32_t v)
    {
        for (uint32_t i = 0u; i < 4u; ++i)
        {
            bytes.emplace_back(static_cast<std::byte>((v >> (8u * i)) & 0xffu));
        }
    }
    void u64(uint64_t v)
    {
        for (uint32_t i = 0u; i < 8u; ++i)
        {
            bytes.emplace_back(static_cast<std::byte>((v >> (8u * i)) & 0xffu));
        }
    }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    void str(luisa::string_view s)
    {
        u64(s.size());
        for (const char c : s)
        {
            bytes.emplace_back(static_cast<std::byte>(c));
    }
    }
    void pad32()
    {
        while (bytes.size() % 32u != 0u)
        {
            bytes.emplace_back(std::byte{ 0 });
        }
    }
};

struct GgufKv {
    luisa::string key;
    luisa::vector<std::byte> encoded;// type tag (u32) + value payload
};

void kv_u16(luisa::vector<GgufKv>& out, luisa::string_view key, uint16_t v)
{
    GgufOut e;
    e.u32(2u);
    e.u16(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_u32(luisa::vector<GgufKv>& out, luisa::string_view key, uint32_t v)
{
    GgufOut e;
    e.u32(4u);
    e.u32(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_u64(luisa::vector<GgufKv>& out, luisa::string_view key, uint64_t v)
{
    GgufOut e;
    e.u32(10u);
    e.u64(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_i64(luisa::vector<GgufKv>& out, luisa::string_view key, int64_t v)
{
    GgufOut e;
    e.u32(11u);
    e.i64(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_bool(luisa::vector<GgufKv>& out, luisa::string_view key, bool v)
{
    GgufOut e;
    e.u32(7u);
    e.bytes.emplace_back(static_cast<std::byte>(v ? 1u : 0u));
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_string(luisa::vector<GgufKv>& out, luisa::string_view key, luisa::string_view v)
{
    GgufOut e;
    e.u32(8u);
    e.str(v);
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_i64_array(luisa::vector<GgufKv>& out, luisa::string_view key, luisa::span<const int64_t> v)
{
    GgufOut e;
    e.u32(9u);
    e.u32(11u);
    e.u64(v.size());
    for (const auto x : v)
    {
        e.i64(x);
    }
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}
void kv_u64_array(luisa::vector<GgufKv>& out, luisa::string_view key, luisa::span<const uint64_t> v)
{
    GgufOut e;
    e.u32(9u);
    e.u32(10u);
    e.u64(v.size());
    for (const auto x : v)
    {
        e.u64(x);
    }
    out.push_back(GgufKv{luisa::string{key}, std::move(e.bytes)});
}

struct GgufTensorEntry {
    luisa::string name;
    uint32_t type{0};
    luisa::vector<uint64_t> dims;
    luisa::vector<std::byte> payload;
};

[[nodiscard]] Status write_gguf_file(const luisa::filesystem::path& path, const luisa::vector<GgufKv>& metas, const luisa::vector<GgufTensorEntry>& tensors) noexcept
{
    GgufOut h;
    h.u32(0x46554747u);// "GGUF"
    h.u32(3u);
    h.u64(tensors.size());
    h.u64(metas.size());
    for (const auto& kv : metas)
    {
        h.str(kv.key);
        h.bytes.insert(h.bytes.end(), kv.encoded.begin(), kv.encoded.end());
    }
    uint64_t rel = 0u;
    luisa::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors)
    {
        offsets.emplace_back(rel);
        rel += t.payload.size();
        rel = (rel + 31u) & ~31ull;
    }
    for (size_t i = 0u; i < tensors.size(); ++i)
    {
        const auto &t = tensors[i];
        h.str(t.name);
        h.u32(static_cast<uint32_t>(t.dims.size()));
        for (const auto d : t.dims)
        {
            h.u64(d);
        }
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
    if (f == nullptr)
    {
        return Status::error(StatusCode::io_error, "cannot create GGUF file", luisa::to_string(path));
    }
    const auto write_bytes = [&](const void *data, size_t size) -> bool {
        return size == 0u || std::fwrite(data, 1u, size, f) == size;
    };
    bool ok = write_bytes(h.bytes.data(), h.bytes.size());
    uint64_t pos = data_start;
    for (size_t i = 0u; ok && i < tensors.size(); ++i)
    {
        const auto &t = tensors[i];
        const uint64_t abs = data_start + offsets[i];
        while (pos < abs)
        {
            const std::byte zero{0};
            if (!write_bytes(&zero, 1u))
            {
                ok = false;
                break;
            }
            ++pos;
        }
        if (ok && !write_bytes(t.payload.data(), t.payload.size())) { ok = false; }
        pos += t.payload.size();
    }
    if (std::fclose(f) != 0) { ok = false; }
    if (!ok)
    {
        return Status::error(StatusCode::io_error, "GGUF file write failed", luisa::to_string(path));
    }
    return Status::success();
}

[[nodiscard]] luisa::vector<std::byte> encode_f32(luisa::span<const float> values)
{
    luisa::vector<std::byte> out;
    luisa::vector_resize(out, values.size_bytes());
    std::memcpy(out.data(), values.data(), values.size_bytes());
    return out;
}

[[nodiscard]] luisa::vector<std::byte> encode_bf16(luisa::span<const float> values)
{
    luisa::vector<std::byte> out;
    luisa::vector_resize(out, values.size() * 2u);// every byte is written below
    for (size_t i = 0u; i < values.size(); ++i)
    {
        const uint16_t code = f32_to_bf16(values[i]);
        out[2u * i] = static_cast<std::byte>(code & 0xffu);
        out[2u * i + 1u] = static_cast<std::byte>((code >> 8u) & 0xffu);
    }
    return out;
}

[[nodiscard]] Status encode_ple_bytes(Qwen4PleFormat fmt, luisa::span<const float> values, luisa::vector<std::byte>& out) noexcept
{
    using namespace luisa::qwen;
    out.clear();
    if (fmt == Qwen4PleFormat::bf16)
    {
        out = encode_bf16(values);
        return Status::success();
    }
    if (values.size() % 32u != 0u)
    {
        return Status::error(StatusCode::invalid_argument, "PLE table element count is not a multiple of 32", "ple_table");
    }
    const uint64_t blocks = values.size() / 32u;
    const uint64_t block_bytes = fmt == Qwen4PleFormat::q8_0 ? kQ8_0BlockBytes : fmt == Qwen4PleFormat::q5_1 ? kQ5_1BlockBytes :
                                                                                                               kIQ4_NLBlockBytes;
    // Every block writer below fills its whole block, so no zero fill is needed.
    luisa::vector_resize(out, static_cast<size_t>(blocks * block_bytes));
    for (uint64_t b = 0u; b < blocks; ++b)
    {
        const float *src = values.data() + b * 32u;
        std::byte *dst = out.data() + b * block_bytes;
        Status s = Status::success();
        switch (fmt)
        {
        case Qwen4PleFormat::q8_0:
            s = quantize_q8_0_block(src, dst);
            break;
        case Qwen4PleFormat::q5_1:
            s = quantize_q5_1_block(src, dst);
            break;
        case Qwen4PleFormat::iq4_nl:
            s = quantize_iq4_nl_block(src, dst);
            break;
        default:
            break;
        }
        if (!s.ok()) { return s; }
    }
    return Status::success();
}

[[nodiscard]] Status decode_ple_bytes(Qwen4PleFormat fmt, luisa::span<const std::byte> bytes, luisa::span<float> out) noexcept
{
    using namespace luisa::qwen;
    if (out.size() % 32u != 0u && fmt != Qwen4PleFormat::bf16)
    {
        return Status::error(StatusCode::invalid_argument, "PLE table element count is not a multiple of 32", "ple_table");
    }
    if (fmt == Qwen4PleFormat::bf16)
    {
        if (bytes.size() != out.size() * 2u)
        {
            return Status::error(StatusCode::invalid_argument, "PLE byte size mismatch", "ple_table");
        }
        for (size_t i = 0u; i < out.size(); ++i)
        {
            const auto lo = static_cast<uint32_t>(static_cast<uint8_t>(bytes[2u * i]));
            const auto hi = static_cast<uint32_t>(static_cast<uint8_t>(bytes[2u * i + 1u]));
            out[i] = bf16_to_f32(static_cast<uint16_t>(lo | (hi << 8u)));
        }
        return Status::success();
    }
    const uint64_t block_bytes = fmt == Qwen4PleFormat::q8_0 ? kQ8_0BlockBytes : fmt == Qwen4PleFormat::q5_1 ? kQ5_1BlockBytes :
                                                                                                               kIQ4_NLBlockBytes;
    const uint64_t blocks = out.size() / 32u;
    if (bytes.size() != blocks * block_bytes)
    {
        return Status::error(StatusCode::invalid_argument, "PLE byte size mismatch", "ple_table");
    }
    for (uint64_t b = 0u; b < blocks; ++b)
    {
        const std::byte *src = bytes.data() + b * block_bytes;
        float *dst = out.data() + b * 32u;
        switch (fmt)
        {
            case Qwen4PleFormat::q8_0:
            for (uint32_t j = 0u; j < 32u; ++j)
            {
                    uint16_t bits = 0;
                    std::memcpy(&bits, src, 2u);
                    dst[j] = fp16_to_f32(bits) *
                             static_cast<float>(static_cast<int8_t>(src[2u + j]));
                }
                break;
        case Qwen4PleFormat::q5_1:
            dequantize_q5_1_block(src, dst);
            break;
        case Qwen4PleFormat::iq4_nl:
            dequantize_iq4_nl_block(src, dst);
            break;
        default:
            break;
        }
    }
    return Status::success();
}

}// namespace

// ---------------------------------------------------------------------------
// Qwen4MockCheckpoint
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4MockCheckpoint>
Qwen4MockCheckpoint::generate(const Qwen4Geometry& geom, uint64_t seed, Qwen4PleFormat ple_format, Qwen4NormConvention norm_conv) noexcept
{
    if (auto s = geom.validate(); !s.ok())
    {
        return Result<Qwen4MockCheckpoint>::failure(std::move(s));
    }
    // Size cap (fail closed, never a silent partial checkpoint).
    uint64_t total_elements = geom.ple_table_rows * geom.ple_head_dim;
    for (uint32_t layer = 0u; layer < geom.num_layers; ++layer)
    {
        total_elements += 3ull * geom.moe_intermediate_size * geom.hidden_size * geom.moe_num_experts;
    }
    if (geom.has_mtp)
    {
        total_elements += 3ull * geom.moe_intermediate_size * geom.hidden_size * geom.moe_num_experts;
    }
    const auto required = qwen4_required_persistent_tensors(geom, geom.has_mtp);
    for (const auto& req : required)
    {
        total_elements += req.rows * req.cols;
    }
    if (total_elements > kMaxMockElements)
    {
        return Result<Qwen4MockCheckpoint>::failure(
            StatusCode::out_of_memory,
            "mock checkpoint exceeds the fixture size cap; use a scaled geometry",
            "generate"
        );
    }

    Qwen4MockCheckpoint out;
    out.geometry = geom;
    out.has_mtp = geom.has_mtp;
    out.norm_convention = norm_conv;
    out.ple_format = ple_format;
    out.hash_params = Qwen4PleHashParams::default_for_geometry(geom);
    // The canonical GGUF stores multipliers as signed int64 and the real
    // converter's values are positive; keep the fixture in the same range.
    for (auto& m : out.hash_params.multipliers)
    {
        m &= 0x7FFFFFFFFFFFFFFFull;
        if (m == 0u) { m = 1u; }
    }
    if (auto s = out.hash_params.validate(geom); !s.ok())
    {
        return Result<Qwen4MockCheckpoint>::failure(std::move(s));
    }

    SplitMix64 rng{seed};
    const auto fill_matrix = [&](luisa::span<float> values, uint64_t k) {
        const float s = 0.5f / std::sqrt(static_cast<float>(k));
        rng.fill(values, -s, s);
    };
    // Persistent tensors.
    out.persistent.reserve(required.size());
    for (const auto& req : required)
    {
        MockTensor t;
        t.role = req.role;
        t.layer = req.layer;
        t.rows = req.rows;
        t.cols = req.cols;
        luisa::vector_resize(t.values, static_cast<size_t>(req.rows * req.cols));
        luisa::span<float> values{t.values};
        if (req.role == Qwen4TensorRole::gdn_a_log)
        {
            rng.fill(values, -1.5f, -0.5f);
        }
        else if (req.role == Qwen4TensorRole::gdn_dt_bias)
        {
            rng.fill(values, -0.5f, 0.5f);
        }
        else if (req.cols == 1u && role_is_norm(req.role))
        {
            if (norm_conv == Qwen4NormConvention::one_plus_w)
            {
                rng.fill(values, -0.1f, 0.1f);
            }
            else
            {
                rng.fill(values, 0.9f, 1.1f);
            }
        }
        else
        {
            fill_matrix(values, req.cols);
        }
        out.persistent.emplace_back(std::move(t));
    }
    // Routed experts.
    const auto fill_experts = [&](uint32_t layer, bool is_mtp) {
        for (uint32_t e = 0u; e < geom.moe_num_experts; ++e)
        {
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
    for (uint32_t layer = 0u; layer < geom.num_layers; ++layer)
    {
        fill_experts(layer, false);
    }
    if (geom.has_mtp) { fill_experts(0u, true); }
    // PLE table (master -> encoded bytes -> exact dequantized reference).
    {
        luisa::vector<float> master;
        luisa::vector_resize(master, static_cast<size_t>(geom.ple_table_rows) * geom.ple_head_dim);
        rng.fill(master, -0.5f, 0.5f);
        if (auto s = encode_ple_bytes(ple_format, master, out.ple_table_bytes); !s.ok())
        {
            return Result<Qwen4MockCheckpoint>::failure(std::move(s));
        }
        luisa::vector_resize(out.ple_table_f32, master.size());
        if (auto s = decode_ple_bytes(ple_format, out.ple_table_bytes, out.ple_table_f32);
            !s.ok())
        {
            return Result<Qwen4MockCheckpoint>::failure(std::move(s));
        }
    }
    return Result<Qwen4MockCheckpoint>::success(std::move(out));
}

[[nodiscard]] const Qwen4MockCheckpoint::MockTensor *
Qwen4MockCheckpoint::find(Qwen4TensorRole role, uint32_t layer) const noexcept
{
    for (const auto& t : persistent)
    {
        if (t.role == role && t.layer == layer) { return &t; }
    }
    return nullptr;
}

[[nodiscard]] const Qwen4MockCheckpoint::MockExpert *
Qwen4MockCheckpoint::find_expert(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept
{
    for (const auto& x : experts)
    {
        if (x.layer == layer && x.is_mtp == is_mtp && x.expert_id == expert_id) { return &x; }
    }
    return nullptr;
}

[[nodiscard]] Result<luisa::vector<std::byte>>
Qwen4MockCheckpoint::encode_ple_table(Qwen4PleFormat fmt) const noexcept
{
    if (fmt == ple_format)
    {
        return Result<luisa::vector<std::byte>>::success(ple_table_bytes);
    }
    luisa::vector<std::byte> out;
    if (auto s = encode_ple_bytes(fmt, ple_table_f32, out); !s.ok())
    {
        return Result<luisa::vector<std::byte>>::failure(std::move(s));
    }
    return Result<luisa::vector<std::byte>>::success(std::move(out));
}

namespace
{

// Shared metadata: full qwen4.* geometry + hash contract.
void write_geometry_metadata(luisa::vector<GgufKv>& metas, const Qwen4Geometry& g, const Qwen4PleHashParams& p)
{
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
    for (uint32_t i = 0u; i < 3u; ++i)
    {
        multipliers_signed[i] = static_cast<int64_t>(p.multipliers[i]);
    }
    kv_i64_array(metas, "qwen4.ple.multipliers", luisa::span<const int64_t>{ multipliers_signed, 3u });
    kv_i64_array(metas, "qwen4.ple.primes", luisa::span<const int64_t>{p.primes, 16u});
    kv_u64_array(metas, "qwen4.ple.offsets", luisa::span<const uint64_t>{p.offsets, 16u});
    kv_i64(metas, "qwen4.ple.eos_token_id", p.ple_eos_token_id);
    kv_i64(metas, "qwen4.ple.pad_token_id", p.ple_pad_token_id);
}

}// namespace

[[nodiscard]] Status Qwen4MockCheckpoint::write_gguf_split(
    const luisa::filesystem::path &dir, luisa::string_view prefix,
    luisa::filesystem::path* out_split1, luisa::filesystem::path* out_split2
) const noexcept
{
    std::error_code ec;
    luisa::filesystem::create_directories(dir, ec);
    if (ec)
    {
        return Status::error(StatusCode::io_error, "cannot create mock checkpoint directory", luisa::to_string(dir));
    }
    // ---- split 1 -------------------------------------------------------------
    luisa::vector<GgufKv> metas;
    kv_string(metas, "general.name", "qwen4-mock");
    kv_u16(metas, "split.no", 0u);
    kv_u16(metas, "split.count", 2u);
    write_geometry_metadata(metas, geometry, hash_params);
    luisa::vector<GgufTensorEntry> tensors;
    tensors.reserve(persistent.size() + experts.size() * 3u);
    for (const auto& t : persistent)
    {
        GgufTensorEntry e;
        e.name = qwen4_persistent_tensor_name(t.role, t.layer);
        const auto [rows, cols] = qwen4_persistent_tensor_shape(t.role, geometry);
        if (cols > 1u && t.role != Qwen4TensorRole::gdn_conv1d_weight &&
            t.role != Qwen4TensorRole::ple_conv_weight)
        {
            e.type = 30u;// BF16 matrices
            e.dims = {cols, rows};
            e.payload = encode_bf16(t.values);
        }
        else if (cols == 1u)
        {
            e.type = 0u;// F32 1-D
            e.dims = {rows};
            e.payload = encode_f32(t.values);
        }
        else
        {
            e.type = 0u;// F32 depthwise conv, ne order {kernel, channels}
            e.dims = {cols, rows};
            e.payload = encode_f32(t.values);
        }
        tensors.emplace_back(std::move(e));
    }
    for (const auto& x : experts)
    {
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

// ---------------------------------------------------------------------------
// qwen4exp fixture writer helpers
// ---------------------------------------------------------------------------
void kv_f32(luisa::vector<GgufKv>& out, luisa::string_view key, float v)
{
    GgufOut e;
    e.u32(6u);
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    e.u32(bits);
    out.push_back(GgufKv{ luisa::string{ key }, std::move(e.bytes) });
}

void kv_bool_array(luisa::vector<GgufKv>& out, luisa::string_view key, luisa::span<const uint8_t> v)
{
    GgufOut e;
    e.u32(9u);
    e.u32(7u);
    e.u64(v.size());
    for (const uint8_t x : v)
    {
        e.bytes.emplace_back(static_cast<std::byte>(x != 0u ? 1u : 0u));
    }
    out.push_back(GgufKv{ luisa::string{ key }, std::move(e.bytes) });
}

void kv_u32_array(luisa::vector<GgufKv>& out, luisa::string_view key, luisa::span<const uint32_t> v)
{
    GgufOut e;
    e.u32(9u);
    e.u32(4u);
    e.u64(v.size());
    for (const auto x : v)
    {
        e.u32(x);
    }
    out.push_back(GgufKv{ luisa::string{ key }, std::move(e.bytes) });
}

// The converter wrote tiled V-head order: tiled[vi*n_k + kh] = grouped[kh*per + vi].
uint64_t forward_v_head_index(uint64_t grouped_head, uint32_t n_k_heads, uint32_t n_v_per_k) noexcept
{
    return (grouped_head % n_v_per_k) * n_k_heads + grouped_head / n_v_per_k;
}

void forward_permute_rows(luisa::span<float> values, uint64_t rows, uint64_t cols, uint32_t n_k, uint32_t n_v, uint64_t head_dim)
{
    const uint32_t       per = n_v / n_k;
    luisa::vector<float> tmp;
    luisa::vector_resize(tmp, values.size());
    std::memcpy(tmp.data(), values.data(), values.size_bytes());
    for (uint64_t g = 0u; g < n_v; ++g)
    {
        const uint64_t t = forward_v_head_index(g, n_k, per);
        std::memcpy(values.data() + t * head_dim * cols, tmp.data() + g * head_dim * cols, static_cast<size_t>(head_dim * cols * 4u));
    }
}

void forward_permute_cols(luisa::span<float> values, uint64_t rows, uint64_t cols, uint32_t n_k, uint32_t n_v, uint64_t head_dim)
{
    const uint32_t       per = n_v / n_k;
    luisa::vector<float> tmp;
    luisa::vector_resize(tmp, values.size());
    std::memcpy(tmp.data(), values.data(), values.size_bytes());
    for (uint64_t r = 0u; r < rows; ++r)
    {
        for (uint64_t g = 0u; g < n_v; ++g)
        {
            const uint64_t t = forward_v_head_index(g, n_k, per);
            std::memcpy(values.data() + r * cols + t * head_dim, tmp.data() + r * cols + g * head_dim, static_cast<size_t>(head_dim * 4u));
        }
    }
}

void forward_permute_vector(luisa::span<float> values, uint32_t n_k, uint32_t n_v, uint64_t head_dim)
{
    const uint32_t       per = n_v / n_k;
    luisa::vector<float> tmp;
    luisa::vector_resize(tmp, values.size());
    std::memcpy(tmp.data(), values.data(), values.size_bytes());
    for (uint64_t g = 0u; g < n_v; ++g)
    {
        const uint64_t t = forward_v_head_index(g, n_k, per);
        std::memcpy(values.data() + t * head_dim, tmp.data() + g * head_dim, static_cast<size_t>(head_dim * 4u));
    }
}

void forward_permute_channels(luisa::span<float> values, uint64_t channels, uint64_t kernel, uint64_t channel_offset, uint32_t n_k, uint32_t n_v, uint64_t head_dim)
{
    const uint32_t       per = n_v / n_k;
    luisa::vector<float> tmp;
    luisa::vector_resize(tmp, values.size());
    std::memcpy(tmp.data(), values.data(), values.size_bytes());
    for (uint64_t g = 0u; g < n_v; ++g)
    {
        const uint64_t t = forward_v_head_index(g, n_k, per);
        std::memcpy(values.data() + (channel_offset + t * head_dim) * kernel, tmp.data() + (channel_offset + g * head_dim) * kernel, static_cast<size_t>(head_dim * kernel * 4u));
    }
}

[[nodiscard]] luisa::vector<float> plus_one(luisa::span<const float> v)
{
    luisa::vector<float> out;
    luisa::vector_resize(out, v.size());
    for (size_t i = 0u; i < v.size(); ++i)
    {
        out[i] = v[i] + 1.0f;
    }
    return out;
}

void write_qwen4exp_metadata(luisa::vector<GgufKv>& metas, const Qwen4Geometry& g, const Qwen4PleHashParams& p, bool has_mtp, uint32_t heads_per_ngram, uint32_t ngram_size, float norm_eps)
{
    kv_string(metas, "general.architecture", "qwen4exp");
    kv_string(metas, "general.name", "qwen4-mock-qwen4exp");
    kv_u32(metas, "general.file_type", 32u);
    const uint32_t block_count = g.num_layers + (has_mtp ? 1u : 0u);
    kv_u32(metas, "qwen4exp.block_count", block_count);
    kv_u32(metas, "qwen4exp.nextn_predict_layers", has_mtp ? 1u : 0u);
    kv_u64(metas, "qwen4exp.context_length", g.max_context_native);
    kv_u32(metas, "qwen4exp.embedding_length", g.hidden_size);
    kv_u32(metas, "qwen4exp.attention.head_count", g.qsa_q_heads);
    kv_u32(metas, "qwen4exp.attention.head_count_kv", g.qsa_kv_heads);
    kv_u32(metas, "qwen4exp.attention.key_length", g.qsa_head_dim);
    kv_u32(metas, "qwen4exp.attention.value_length", g.qsa_head_dim);
    kv_u32(metas, "qwen4exp.rope.dimension_count", g.qsa_rope_dims);
    kv_f32(metas, "qwen4exp.rope.freq_base", 1.0e7f);
    kv_f32(metas, "qwen4exp.attention.layer_norm_rms_epsilon", norm_eps);
    kv_u32(metas, "qwen4exp.expert_count", g.moe_num_experts);
    kv_u32(metas, "qwen4exp.expert_used_count", g.moe_top_k);
    kv_u32(metas, "qwen4exp.expert_feed_forward_length", g.moe_intermediate_size);
    kv_u32(metas, "qwen4exp.expert_shared_feed_forward_length", g.moe_shared_intermediate_size);
    kv_u32(metas, "qwen4exp.ssm.conv_kernel", g.gdn_conv_kernel);
    kv_u32(metas, "qwen4exp.ssm.state_size", g.gdn_head_dim);
    kv_u32(metas, "qwen4exp.ssm.group_count", g.gdn_qk_heads);
    kv_u32(metas, "qwen4exp.ssm.time_step_rank", g.gdn_v_heads);
    kv_u32(metas, "qwen4exp.ssm.inner_size", g.gdn_v_dim());
    kv_u32(metas, "qwen4exp.full_attention_interval", g.qsa_interval);
    kv_u32(metas, "qwen4exp.hyper_connection.count", g.hc_streams);
    kv_u32(metas, "qwen4exp.hyper_connection.low_rank", g.hc_bottleneck);
    kv_u32(metas, "qwen4exp.attention.indexer.head_count", g.qsa_idx_q_heads);
    kv_u32(metas, "qwen4exp.attention.indexer.key_length", g.qsa_idx_head_dim);
    kv_u32(metas, "qwen4exp.attention.indexer.top_k", g.qsa_top_k_blocks * g.qsa_block_size);
    luisa::vector<uint8_t>  recurrent;
    luisa::vector<uint32_t> ratios;
    luisa::vector_resize(recurrent, block_count);
    luisa::vector_resize(ratios, block_count);
    for (uint32_t i = 0u; i < block_count; ++i)
    {
        const bool nextn = i >= g.num_layers;
        recurrent[i]     = static_cast<uint8_t>((!nextn && g.is_gdn_layer(i)) ? 1u : 0u);
        const bool qsa   = nextn || g.is_qsa_layer(i);
        ratios[i]        = qsa ? g.qsa_block_size : 0u;
    }
    kv_bool_array(metas, "qwen4exp.attention.recurrent_layers", luisa::span<const uint8_t>{ recurrent.data(), recurrent.size() });
    kv_u32_array(metas, "qwen4exp.attention.compress_ratios", luisa::span<const uint32_t>{ ratios.data(), ratios.size() });
    const int64_t rope_sections[4] = {
        g.qsa_rope_dims == 64u ? 11 : static_cast<int64_t>(g.qsa_rope_dims / 2u),
        g.qsa_rope_dims == 64u ? 11 : 0,
        g.qsa_rope_dims == 64u ? 10 : 0,
        0
    };
    kv_i64_array(metas, "qwen4exp.rope.dimension_sections", luisa::span<const int64_t>{ rope_sections, 4u });
    const int64_t ple_layers[1] = { static_cast<int64_t>(g.ple_layer) };
    kv_i64_array(metas, "qwen4exp.ple.layers", luisa::span<const int64_t>{ ple_layers, 1u });
    kv_u32(metas, "qwen4exp.ple.ngram_size", ngram_size);
    kv_u32(metas, "qwen4exp.ple.heads_per_ngram", heads_per_ngram);
    kv_u32(metas, "qwen4exp.ple.conv_kernel", g.ple_conv_kernel);
    kv_u32(metas, "qwen4exp.ple.eos_token_id", static_cast<uint32_t>(p.ple_eos_token_id));
    kv_u32(metas, "qwen4exp.ple.image_token_id", g.vocab_size >= 4u ? g.vocab_size - 3u : 0u);
    kv_u32(metas, "qwen4exp.embedding_length_per_layer_input", g.ple_head_dim);
    int64_t multipliers[3];
    for (uint32_t i = 0u; i < 3u; ++i)
    {
        multipliers[i] = static_cast<int64_t>(p.multipliers[i]);
    }
    kv_i64_array(metas, "qwen4exp.ple.layer_multipliers", luisa::span<const int64_t>{ multipliers, 3u });
    kv_i64_array(metas, "qwen4exp.ple.head_vocab_sizes", luisa::span<const int64_t>{ p.primes, 16u });
    int64_t offsets[16];
    for (uint32_t i = 0u; i < 16u; ++i)
    {
        offsets[i] = static_cast<int64_t>(p.offsets[i]);
    }
    kv_i64_array(metas, "qwen4exp.ple.head_offsets", luisa::span<const int64_t>{ offsets, 16u });
}

[[nodiscard]] Status Qwen4MockCheckpoint::write_gguf_qwen4exp(
    const luisa::filesystem::path& dir, luisa::string_view prefix, bool include_mtp,
    bool external_mtp, luisa::string_view extra_tensor,
    luisa::filesystem::path* out_trunk, luisa::filesystem::path* out_table,
    luisa::filesystem::path* out_mtp, uint32_t metadata_heads_per_ngram,
    uint32_t metadata_ngram_size, float metadata_norm_eps
) const noexcept
{
    if (external_mtp && !include_mtp)
    {
        return Status::error(StatusCode::invalid_argument, "external MTP requires a model with an MTP layer", "include_mtp");
    }
    std::error_code ec;
    luisa::filesystem::create_directories(dir, ec);
    if (ec)
    {
        return Status::error(StatusCode::io_error, "cannot create mock checkpoint directory", luisa::to_string(dir));
    }
    const auto&    g            = geometry;
    const auto&    p            = hash_params;
    const float    metadata_eps = metadata_norm_eps != 0.0f ? metadata_norm_eps : 1.0e-6f;
    const uint32_t metadata_heads =
        metadata_heads_per_ngram != 0u ? metadata_heads_per_ngram : g.ple_bigram_heads;
    const uint32_t metadata_ngram =
        metadata_ngram_size != 0u ? metadata_ngram_size : g.ple_conv_dilation;
    const uint64_t H   = g.hidden_size;
    const uint64_t C   = g.hc_streams;
    const uint64_t B   = g.hc_bottleneck;
    const uint64_t SW  = g.stream_width();
    const uint64_t I   = g.moe_intermediate_size;
    const uint64_t E   = g.moe_num_experts;
    const uint32_t NK  = g.gdn_qk_heads;
    const uint32_t VH  = g.gdn_v_heads;
    const uint64_t HD  = g.gdn_head_dim;
    const uint64_t QK  = 2u * g.gdn_q_dim();
    const uint64_t QKV = g.gdn_qkv_dim();
    const uint64_t VD  = g.gdn_v_dim();
    const uint32_t mid = g.num_layers / 2u;

    struct Entry {
        uint32_t        layer;
        GgufTensorEntry tensor;
    };
    luisa::vector<Entry> shard0, shard1, table_tensors, mtp_tensors;

    const auto add = [](luisa::vector<Entry>& dst, uint32_t layer, luisa::string name,
                        luisa::vector<uint64_t> dims, luisa::span<const float> values,
                        uint32_t type) -> Status {
        uint64_t elements = 1u;
        for (const auto d : dims)
        {
            elements *= d;
        }
        if (elements != values.size())
        {
            return Status::error(StatusCode::internal_error, "qwen4exp fixture tensor size mismatch", name);
        }
        GgufTensorEntry e;
        e.name    = std::move(name);
        e.type    = type;
        e.dims    = std::move(dims);
        e.payload = type == 30u ? encode_bf16(values) : encode_f32(values);
        dst.push_back(Entry{ layer, std::move(e) });
        return Status::success();
    };
    const auto add_matrix = [&](luisa::vector<Entry>& dst, uint32_t layer, luisa::string name,
                                uint64_t rows, uint64_t cols, luisa::span<const float> values)
        -> Status {
        return add(dst, layer, std::move(name), { cols, rows }, values, 0u);
    };
    const auto add_dense = [&](luisa::vector<Entry>& dst, uint32_t layer, luisa::string name,
                               luisa::span<const float> values) -> Status {
        return add(dst, layer, std::move(name), { static_cast<uint64_t>(values.size()) }, values, 0u);
    };
    const auto add_conv = [&](luisa::vector<Entry>& dst, uint32_t layer, luisa::string name,
                              uint64_t channels, uint64_t kernel,
                              luisa::span<const float> values) -> Status {
        return add(dst, layer, std::move(name), { kernel, channels }, values, 0u);
    };
    const auto add_3d = [&](luisa::vector<Entry>& dst, uint32_t layer, luisa::string name,
                            uint64_t k, uint64_t n, uint64_t experts,
                            luisa::span<const float> values) -> Status {
        return add(dst, layer, std::move(name), { k, n, experts }, values, 0u);
    };

    // ---- globals --------------------------------------------------------------
    {
        const auto* tok        = find(Qwen4TensorRole::token_embd, kQwen4GlobalLayer);
        const auto* head       = find(Qwen4TensorRole::lm_head, kQwen4GlobalLayer);
        const auto* final_norm = find(Qwen4TensorRole::final_hc_norm, kQwen4GlobalLayer);
        const auto* final_down = find(Qwen4TensorRole::final_hc_down, kQwen4GlobalLayer);
        const auto* final_up   = find(Qwen4TensorRole::final_hc_up, kQwen4GlobalLayer);
        if (tok == nullptr || head == nullptr || final_norm == nullptr ||
            final_down == nullptr || final_up == nullptr)
        {
            return Status::error(StatusCode::internal_error, "mock globals are incomplete", "qwen4exp");
        }
        if (auto s = add_matrix(shard0, 0u, "token_embd.weight", g.vocab_size, H, tok->values);
            !s.ok())
        {
            return s;
        }
        if (auto s = add_matrix(shard0, 0u, "output.weight", g.vocab_size, H, head->values);
            !s.ok())
        {
            return s;
        }
        const auto norm = plus_one(final_norm->values);
        if (auto s = add_dense(shard0, 0u, "output_hc_norm.weight", norm); !s.ok()) { return s; }
        if (auto s = add_matrix(shard0, 0u, "output_hc_down.weight", B, SW, final_down->values);
            !s.ok())
        {
            return s;
        }
        if (auto s = add_matrix(shard0, 0u, "output_hc_up.weight", SW, B, final_up->values);
            !s.ok())
        {
            return s;
        }
    }

    // ---- one decoder layer (trunk or NextN) in the real decomposition ---------
    const auto emit_layer = [&](uint32_t real_layer, bool is_mtp,
                                luisa::vector<Entry>& dst) -> Status {
        const uint32_t role_layer = is_mtp ? kQwen4GlobalLayer : real_layer;
        const auto     pre        = luisa::string{ "blk." } + luisa::string{ std::to_string(real_layer) } + ".";
        const auto     get        = [&](Qwen4TensorRole role) -> const luisa::vector<float>* {
            const auto* t = find(role, role_layer);
            return t == nullptr ? nullptr : &t->values;
        };
        const auto norm = [&](luisa::string_view name, Qwen4TensorRole role) -> Status {
            const auto* v = get(role);
            if (v == nullptr)
            {
                return Status::error(StatusCode::internal_error, "mock norm missing", luisa::string{ name });
            }
            auto values = plus_one(*v);
            return add_dense(dst, real_layer, luisa::string{ name }, values);
        };
        const auto matrix = [&](luisa::string_view name, Qwen4TensorRole role, uint64_t rows,
                                uint64_t cols) -> Status {
            const auto* v = get(role);
            if (v == nullptr)
            {
                return Status::error(StatusCode::internal_error, "mock matrix missing", luisa::string{ name });
            }
            return add_matrix(dst, real_layer, luisa::string{ name }, rows, cols, *v);
        };

        // Hyper-connections: the converter fuses hc_down + hc_inject on dim 0.
        const auto r_attn_hc_norm =
            is_mtp ? Qwen4TensorRole::mtp_attn_hc_norm : Qwen4TensorRole::attn_hc_norm;
        const auto r_attn_hc_down =
            is_mtp ? Qwen4TensorRole::mtp_attn_hc_down : Qwen4TensorRole::attn_hc_down;
        const auto r_attn_hc_inject =
            is_mtp ? Qwen4TensorRole::mtp_attn_hc_inject : Qwen4TensorRole::attn_hc_inject;
        const auto r_attn_hc_up =
            is_mtp ? Qwen4TensorRole::mtp_attn_hc_up : Qwen4TensorRole::attn_hc_up;
        const auto r_moe_hc_norm =
            is_mtp ? Qwen4TensorRole::mtp_moe_hc_norm : Qwen4TensorRole::moe_hc_norm;
        const auto r_moe_hc_down =
            is_mtp ? Qwen4TensorRole::mtp_moe_hc_down : Qwen4TensorRole::moe_hc_down;
        const auto r_moe_hc_inject =
            is_mtp ? Qwen4TensorRole::mtp_moe_hc_inject : Qwen4TensorRole::moe_hc_inject;
        const auto r_moe_hc_up =
            is_mtp ? Qwen4TensorRole::mtp_moe_hc_up : Qwen4TensorRole::moe_hc_up;
        const auto r_router =
            is_mtp ? Qwen4TensorRole::mtp_moe_router : Qwen4TensorRole::moe_router;
        const auto r_shared_gate        = is_mtp ? Qwen4TensorRole::mtp_moe_shared_gate_proj : Qwen4TensorRole::moe_shared_gate_proj;
        const auto r_shared_up          = is_mtp ? Qwen4TensorRole::mtp_moe_shared_up_proj : Qwen4TensorRole::moe_shared_up_proj;
        const auto r_shared_down        = is_mtp ? Qwen4TensorRole::mtp_moe_shared_down_proj : Qwen4TensorRole::moe_shared_down_proj;
        const auto r_shared_expert_gate = is_mtp ? Qwen4TensorRole::mtp_moe_shared_expert_gate : Qwen4TensorRole::moe_shared_expert_gate;
        if (auto s = norm(pre + "hc_attn_norm.weight", r_attn_hc_norm); !s.ok()) { return s; }
        if (auto s = norm(pre + "hc_ffn_norm.weight", r_moe_hc_norm); !s.ok()) { return s; }
        const auto fused_hc = [&](luisa::string_view name, Qwen4TensorRole down_role,
                                  Qwen4TensorRole inject_role) -> Status {
            const auto* down   = get(down_role);
            const auto* inject = get(inject_role);
            if (down == nullptr || inject == nullptr ||
                down->size() != B * SW || inject->size() != C * SW)
            {
                return Status::error(StatusCode::internal_error, "mock HC tensors are wrong", luisa::string{ name });
            }
            luisa::vector<float> fused;
            luisa::vector_resize(fused, static_cast<size_t>((B + C) * SW));
            std::memcpy(fused.data(), down->data(), static_cast<size_t>(B * SW * 4u));
            std::memcpy(fused.data() + B * SW, inject->data(), static_cast<size_t>(C * SW * 4u));
            return add_matrix(dst, real_layer, luisa::string{ name }, B + C, SW, fused);
        };
        if (auto s = fused_hc(pre + "hc_attn_down_inject.weight", r_attn_hc_down, r_attn_hc_inject);
            !s.ok())
        {
            return s;
        }
        if (auto s = fused_hc(pre + "hc_ffn_down_inject.weight", r_moe_hc_down, r_moe_hc_inject);
            !s.ok())
        {
            return s;
        }
        if (auto s = matrix(pre + "hc_attn_up.weight", r_attn_hc_up, SW, B); !s.ok())
        {
            return s;
        }
        if (auto s = matrix(pre + "hc_ffn_up.weight", r_moe_hc_up, SW, B); !s.ok()) { return s; }
        if (auto s = matrix(pre + "ffn_gate_inp.weight", r_router, E, H); !s.ok()) { return s; }
        if (auto s = matrix(pre + "ffn_gate_shexp.weight", r_shared_gate, I, H); !s.ok())
        {
            return s;
        }
        if (auto s = matrix(pre + "ffn_up_shexp.weight", r_shared_up, I, H); !s.ok())
        {
            return s;
        }
        if (auto s = matrix(pre + "ffn_down_shexp.weight", r_shared_down, H, I); !s.ok())
        {
            return s;
        }
        {
            const auto* gate = get(r_shared_expert_gate);
            if (gate == nullptr || gate->size() != H)
            {
                return Status::error(StatusCode::internal_error, "mock shared-expert gate is wrong", "ffn_gate_inp_shexp");
            }
            // Real GGUF stores this gate as a 1-D [H] tensor.
            if (auto s = add_dense(dst, real_layer, pre + "ffn_gate_inp_shexp.weight", *gate);
                !s.ok())
            {
                return s;
            }
        }
        // Routed experts: one 3-D [K, N, E] stack per part, expert-major.
        for (const auto* part : { "gate", "up", "down" })
        {
            const bool           is_down = part[0] == 'd';
            const uint64_t       rows    = is_down ? H : I;
            const uint64_t       cols    = is_down ? I : H;
            luisa::vector<float> stacked;
            luisa::vector_resize(stacked, static_cast<size_t>(rows * cols * E));
            for (uint32_t e = 0u; e < E; ++e)
            {
                const auto* x = find_expert(is_mtp ? 0u : real_layer, is_mtp, e);
                if (x == nullptr)
                {
                    return Status::error(StatusCode::internal_error, "mock expert is missing", luisa::string{ std::to_string(e) });
                }
                const auto& v = is_down ? x->down : (part[0] == 'g' ? x->gate : x->up);
                if (v.size() != rows * cols)
                {
                    return Status::error(StatusCode::internal_error, "mock expert size is wrong", luisa::string{ std::to_string(e) });
                }
                std::memcpy(stacked.data() + static_cast<size_t>(e * rows * cols), v.data(), static_cast<size_t>(rows * cols * 4u));
            }
            luisa::string name = pre;
            name += is_down ? "ffn_down_exps.weight" : (part[0] == 'g' ? "ffn_gate_exps.weight" : "ffn_up_exps.weight");
            if (auto s = add_3d(dst, real_layer, std::move(name), cols, rows, E, stacked);
                !s.ok())
            {
                return s;
            }
        }

        if (is_mtp)
        {
            // NextN head: hnorm/enorm are folded gammas; eh_proj is
            // cat([fc_embedding, fc_hidden], dim=1) with the new [H,H] halves.
            const auto* hnorm     = get(Qwen4TensorRole::mtp_fc_hidden_norm);
            const auto* enorm     = get(Qwen4TensorRole::mtp_fc_emb_norm);
            const auto* fc_emb    = get(Qwen4TensorRole::mtp_fc_embedding);
            const auto* fc_hid    = get(Qwen4TensorRole::mtp_fc_hidden);
            const auto* head_norm = get(Qwen4TensorRole::mtp_final_hc_norm);
            const auto* head_down = get(Qwen4TensorRole::mtp_final_hc_down);
            const auto* head_up   = get(Qwen4TensorRole::mtp_final_hc_up);
            if (hnorm == nullptr || enorm == nullptr || fc_emb == nullptr ||
                fc_hid == nullptr || head_norm == nullptr || head_down == nullptr ||
                head_up == nullptr)
            {
                return Status::error(StatusCode::internal_error, "mock NextN tensors are incomplete", "mtp");
            }
            if (auto s = add_dense(dst, real_layer, pre + "nextn.hnorm.weight", plus_one(*hnorm));
                !s.ok())
            {
                return s;
            }
            if (auto s = add_dense(dst, real_layer, pre + "nextn.enorm.weight", plus_one(*enorm));
                !s.ok())
            {
                return s;
            }
            if (fc_emb->size() != H * H || fc_hid->size() != H * H)
            {
                return Status::error(StatusCode::internal_error, "mock NextN projections are not [H,H]", "eh_proj");
            }
            luisa::vector<float> eh;
            luisa::vector_resize(eh, static_cast<size_t>(H * 2u * H));
            for (uint64_t r = 0u; r < H; ++r)
            {
                std::memcpy(eh.data() + r * 2u * H, fc_emb->data() + r * H, static_cast<size_t>(H * 4u));
                std::memcpy(eh.data() + r * 2u * H + H, fc_hid->data() + r * H, static_cast<size_t>(H * 4u));
            }
            if (auto s = add_matrix(dst, real_layer, pre + "nextn.eh_proj.weight", H, 2u * H, eh);
                !s.ok())
            {
                return s;
            }
            if (auto s = add_dense(dst, real_layer, pre + "nextn.hc_head_norm.weight", plus_one(*head_norm));
                !s.ok())
            {
                return s;
            }
            if (auto s = add_matrix(dst, real_layer, pre + "nextn.hc_head_down.weight", B, SW, *head_down);
                !s.ok())
            {
                return s;
            }
            if (auto s = add_matrix(dst, real_layer, pre + "nextn.hc_head_up.weight", SW, B, *head_up);
                !s.ok())
            {
                return s;
            }
        }

        const bool qsa = is_mtp || g.is_qsa_layer(real_layer);
        if (qsa)
        {
            const auto     r_q      = is_mtp ? Qwen4TensorRole::mtp_qsa_q_gate_proj : Qwen4TensorRole::qsa_q_gate_proj;
            const auto     r_k      = is_mtp ? Qwen4TensorRole::mtp_qsa_k_proj : Qwen4TensorRole::qsa_k_proj;
            const auto     r_v      = is_mtp ? Qwen4TensorRole::mtp_qsa_v_proj : Qwen4TensorRole::qsa_v_proj;
            const auto     r_qn     = is_mtp ? Qwen4TensorRole::mtp_qsa_q_norm : Qwen4TensorRole::qsa_q_norm;
            const auto     r_kn     = is_mtp ? Qwen4TensorRole::mtp_qsa_k_norm : Qwen4TensorRole::qsa_k_norm;
            const auto     r_o      = is_mtp ? Qwen4TensorRole::mtp_qsa_o_proj : Qwen4TensorRole::qsa_o_proj;
            const auto     r_idx    = is_mtp ? Qwen4TensorRole::mtp_qsa_idx_proj : Qwen4TensorRole::qsa_idx_proj;
            const auto     r_idx_qn = is_mtp ? Qwen4TensorRole::mtp_qsa_idx_q_norm : Qwen4TensorRole::qsa_idx_q_norm;
            const auto     r_idx_kn = is_mtp ? Qwen4TensorRole::mtp_qsa_idx_k_norm : Qwen4TensorRole::qsa_idx_k_norm;
            const uint64_t q_rows   = 2u * g.qsa_q_dim();
            const uint64_t kv_rows  = g.qsa_kv_dim();
            const uint64_t o_rows   = H;
            const uint64_t o_cols   = g.qsa_q_dim();
            if (auto s = matrix(pre + "attn_q.weight", r_q, q_rows, H); !s.ok()) { return s; }
            if (auto s = matrix(pre + "attn_k.weight", r_k, kv_rows, H); !s.ok()) { return s; }
            if (auto s = matrix(pre + "attn_v.weight", r_v, kv_rows, H); !s.ok()) { return s; }
            if (auto s = matrix(pre + "attn_output.weight", r_o, o_rows, o_cols); !s.ok())
            {
                return s;
            }
            if (auto s = norm(pre + "attn_q_norm.weight", r_qn); !s.ok()) { return s; }
            if (auto s = norm(pre + "attn_k_norm.weight", r_kn); !s.ok()) { return s; }
            const auto*    idx        = get(r_idx);
            const uint64_t idx_q_rows = g.qsa_idx_q_heads * g.qsa_idx_head_dim;
            const uint64_t idx_k_rows = g.qsa_idx_head_dim;
            if (idx == nullptr || idx->size() != (idx_q_rows + idx_k_rows) * H)
            {
                return Status::error(StatusCode::internal_error, "mock indexer projection is wrong", pre + "indexer");
            }
            const auto q_part = luisa::span<const float>{ idx->data(),
                                                          static_cast<size_t>(idx_q_rows * H) };
            const auto k_part = luisa::span<const float>{ idx->data() + idx_q_rows * H,
                                                          static_cast<size_t>(idx_k_rows * H) };
            if (auto s = add_matrix(dst, real_layer, pre + "indexer.q_proj.weight", idx_q_rows, H, q_part);
                !s.ok())
            {
                return s;
            }
            if (auto s = add_matrix(dst, real_layer, pre + "indexer.k_proj.weight", idx_k_rows, H, k_part);
                !s.ok())
            {
                return s;
            }
            if (auto s = norm(pre + "indexer.q_norm.weight", r_idx_qn); !s.ok()) { return s; }
            if (auto s = norm(pre + "indexer.k_norm.weight", r_idx_kn); !s.ok()) { return s; }
        }
        else if (g.is_gdn_layer(real_layer))
        {
            const auto* qkv      = get(Qwen4TensorRole::gdn_qkv_proj);
            const auto* z        = get(Qwen4TensorRole::gdn_z_proj);
            const auto* b        = get(Qwen4TensorRole::gdn_b_proj);
            const auto* a        = get(Qwen4TensorRole::gdn_a_proj);
            const auto* a_log    = get(Qwen4TensorRole::gdn_a_log);
            const auto* dt       = get(Qwen4TensorRole::gdn_dt_bias);
            const auto* conv     = get(Qwen4TensorRole::gdn_conv1d_weight);
            const auto* out_norm = get(Qwen4TensorRole::gdn_out_norm);
            const auto* out      = get(Qwen4TensorRole::gdn_out_proj);
            if (qkv == nullptr || z == nullptr || b == nullptr || a == nullptr ||
                a_log == nullptr || dt == nullptr || conv == nullptr ||
                out_norm == nullptr || out == nullptr ||
                qkv->size() != QKV * H || z->size() != VD * H ||
                b->size() != VH * H || a->size() != VH * H ||
                a_log->size() != VH || dt->size() != VH ||
                conv->size() != QKV * g.gdn_conv_kernel ||
                out_norm->size() != HD || out->size() != H * VD)
            {
                return Status::error(StatusCode::internal_error, "mock GDN tensors are wrong", pre);
            }
            // qkv + z: q/k rows unchanged, V rows tiled, z rows tiled.
            luisa::vector<float> fused;
            luisa::vector_resize(fused, static_cast<size_t>((QKV + VD) * H));
            std::memcpy(fused.data(), qkv->data(), static_cast<size_t>(QK * H * 4u));
            luisa::vector<float> v_part;
            luisa::vector_resize(v_part, static_cast<size_t>(VD * H));
            std::memcpy(v_part.data(), qkv->data() + QK * H, static_cast<size_t>(VD * H * 4u));
            forward_permute_rows(v_part, VD, H, NK, VH, HD);
            std::memcpy(fused.data() + QK * H, v_part.data(), static_cast<size_t>(VD * H * 4u));
            luisa::vector<float> z_part;
            luisa::vector_resize(z_part, static_cast<size_t>(VD * H));
            std::memcpy(z_part.data(), z->data(), static_cast<size_t>(VD * H * 4u));
            forward_permute_rows(z_part, VD, H, NK, VH, HD);
            std::memcpy(fused.data() + QKV * H, z_part.data(), static_cast<size_t>(VD * H * 4u));
            if (auto s = add_matrix(dst, real_layer, pre + "attn_qkv_gate.weight", QKV + VD, H, fused);
                !s.ok())
            {
                return s;
            }
            // beta + alpha in one [2*VH, H] tensor, each half tiled.
            luisa::vector<float> beta_alpha;
            luisa::vector_resize(beta_alpha, static_cast<size_t>(2u * VH * H));
            luisa::vector<float> b_part(*b);
            luisa::vector<float> a_part(*a);
            forward_permute_rows(b_part, VH, H, NK, VH, 1u);
            forward_permute_rows(a_part, VH, H, NK, VH, 1u);
            std::memcpy(beta_alpha.data(), b_part.data(), static_cast<size_t>(VH * H * 4u));
            std::memcpy(beta_alpha.data() + VH * H, a_part.data(), static_cast<size_t>(VH * H * 4u));
            if (auto s = add_matrix(dst, real_layer, pre + "ssm_beta_alpha.weight", 2u * VH, H, beta_alpha);
                !s.ok())
            {
                return s;
            }
            // A_log is stored as -exp(A_log), tiled.
            luisa::vector<float> a_log_values(*a_log);
            forward_permute_vector(a_log_values, NK, VH, 1u);
            for (auto& v : a_log_values)
            {
                v = -std::exp(v);
            }
            if (auto s = add_dense(dst, real_layer, pre + "ssm_a", a_log_values); !s.ok())
            {
                return s;
            }
            luisa::vector<float> dt_values(*dt);
            forward_permute_vector(dt_values, NK, VH, 1u);
            if (auto s = add_dense(dst, real_layer, pre + "ssm_dt.bias", dt_values); !s.ok())
            {
                return s;
            }
            luisa::vector<float> conv_values(*conv);
            forward_permute_channels(conv_values, QKV, g.gdn_conv_kernel, QK, NK, VH, HD);
            if (auto s = add_conv(dst, real_layer, pre + "ssm_conv1d.weight", QKV, g.gdn_conv_kernel, conv_values);
                !s.ok())
            {
                return s;
            }
            if (auto s = add_dense(dst, real_layer, pre + "ssm_norm.weight", *out_norm);
                !s.ok())
            {
                return s;
            }
            luisa::vector<float> out_values(*out);
            forward_permute_cols(out_values, H, VD, NK, VH, HD);
            if (auto s = add_matrix(dst, real_layer, pre + "ssm_out.weight", H, VD, out_values);
                !s.ok())
            {
                return s;
            }
        }
        else
        {
            return Status::error(StatusCode::internal_error, "mock layer is neither GDN nor QSA", pre);
        }

        if (!is_mtp && real_layer == g.ple_layer)
        {
            const auto*    ple_key   = get(Qwen4TensorRole::ple_k_proj);
            const auto*    ple_value = get(Qwen4TensorRole::ple_v_proj);
            const auto*    ple_kn    = get(Qwen4TensorRole::ple_k_norm);
            const auto*    ple_vn    = get(Qwen4TensorRole::ple_v_norm);
            const auto*    ple_cn    = get(Qwen4TensorRole::ple_conv_norm);
            const auto*    ple_conv  = get(Qwen4TensorRole::ple_conv_weight);
            const uint64_t PE        = g.ple_embed_dim();
            if (ple_key == nullptr || ple_value == nullptr || ple_kn == nullptr ||
                ple_vn == nullptr || ple_cn == nullptr || ple_conv == nullptr ||
                ple_key->size() != SW * PE || ple_value->size() != H * PE ||
                ple_kn->size() != SW || ple_vn->size() != SW || ple_cn->size() != SW ||
                ple_conv->size() != SW * g.ple_conv_kernel)
            {
                return Status::error(StatusCode::internal_error, "mock PLE tensors are wrong", pre);
            }
            if (auto s = add_matrix(dst, real_layer, pre + "ple_key.weight", SW, PE, *ple_key);
                !s.ok())
            {
                return s;
            }
            if (auto s = add_matrix(dst, real_layer, pre + "ple_value.weight", H, PE, *ple_value);
                !s.ok())
            {
                return s;
            }
            if (auto s = add_dense(dst, real_layer, pre + "ple_norm_key.weight", plus_one(*ple_kn));
                !s.ok())
            {
                return s;
            }
            if (auto s = add_dense(dst, real_layer, pre + "ple_norm_query.weight", plus_one(*ple_vn));
                !s.ok())
            {
                return s;
            }
            if (auto s = add_dense(dst, real_layer, pre + "ple_norm_conv.weight", plus_one(*ple_cn));
                !s.ok())
            {
                return s;
            }
            if (auto s = add_conv(dst, real_layer, pre + "ple_conv1d.weight", SW, g.ple_conv_kernel, *ple_conv);
                !s.ok())
            {
                return s;
            }
        }
        return Status::success();
    };

    for (uint32_t layer = 0u; layer < g.num_layers; ++layer)
    {
        auto& dst = layer < mid ? shard0 : shard1;
        if (auto s = emit_layer(layer, false, dst); !s.ok()) { return s; }
    }
    if (include_mtp)
    {
        auto& dst = external_mtp ? mtp_tensors : shard1;
        if (auto s = emit_layer(g.num_layers, true, dst); !s.ok()) { return s; }
    }
    if (external_mtp)
    {
        const auto* tok  = find(Qwen4TensorRole::token_embd, kQwen4GlobalLayer);
        const auto* head = find(Qwen4TensorRole::lm_head, kQwen4GlobalLayer);
        if (tok == nullptr || head == nullptr)
        {
            return Status::error(StatusCode::internal_error, "mock globals are incomplete", "qwen4exp mtp");
        }
        if (auto s = add_matrix(mtp_tensors, 0u, "token_embd.weight", g.vocab_size, H, tok->values);
            !s.ok())
        {
            return s;
        }
        if (auto s = add_matrix(mtp_tensors, 0u, "output.weight", g.vocab_size, H, head->values);
            !s.ok())
        {
            return s;
        }
    }
    {
        GgufTensorEntry table;
        table.name    = luisa::string{ kQwen4PleTensorName };
        table.type    = qwen4_ple_format_gguf_type(ple_format);
        table.dims    = { geometry.ple_head_dim, geometry.ple_table_rows };
        table.payload = ple_table_bytes;
        table_tensors.push_back(Entry{ 0u, std::move(table) });
    }

    if (!extra_tensor.empty())
    {
        const float zero = 0.0f;
        if (auto s = add(shard0, 0u, luisa::string{ extra_tensor }, { 1u }, luisa::span<const float>{ &zero, 1u }, 0u);
            !s.ok())
        {
            return s;
        }
    }
    const uint64_t total   = shard0.size() + shard1.size() + table_tensors.size();
    const auto     entries = [](const luisa::vector<Entry>& src) {
        luisa::vector<GgufTensorEntry> out;
        out.reserve(src.size());
        for (const auto& e : src)
        {
            out.push_back(e.tensor);
        }
        return out;
    };
    const auto write_shard = [&](luisa::string_view name, bool geometry_meta, uint32_t split_no,
                                 const luisa::vector<Entry>& src) -> Status {
        luisa::vector<GgufKv> metas;
        if (geometry_meta)
        {
            write_qwen4exp_metadata(metas, g, p, include_mtp, metadata_heads, metadata_ngram, metadata_eps);
        }
        kv_u16(metas, "split.no", static_cast<uint16_t>(split_no));
        kv_u16(metas, "split.count", 3u);
        kv_u64(metas, "split.tensors.count", total);
        return write_gguf_file(dir / luisa::string{ name }, metas, entries(src));
    };
    const auto shard1_name = luisa::string{ prefix } + "-00001-of-00003.gguf";
    const auto shard2_name = luisa::string{ prefix } + "-00002-of-00003.gguf";
    const auto shard3_name = luisa::string{ prefix } + "-00003-of-00003.gguf";
    if (auto s = write_shard(shard1_name, true, 0u, shard0); !s.ok()) { return s; }
    if (auto s = write_shard(shard2_name, false, 1u, shard1); !s.ok()) { return s; }
    if (auto s = write_shard(shard3_name, false, 2u, table_tensors); !s.ok()) { return s; }
    if (out_trunk != nullptr) { *out_trunk = dir / shard1_name; }
    if (out_table != nullptr) { *out_table = dir / shard3_name; }
    if (external_mtp)
    {
        luisa::vector<GgufKv> metas;
        write_qwen4exp_metadata(metas, g, p, true, metadata_heads, metadata_ngram, metadata_eps);
        const auto name = luisa::string{ prefix } + "-mtp.gguf";
        if (auto s = write_gguf_file(dir / name, metas, entries(mtp_tensors)); !s.ok())
        {
            return s;
        }
        if (out_mtp != nullptr) { *out_mtp = dir / name; }
    }
    else if (out_mtp != nullptr)
    {
        out_mtp->clear();
    }
    return Status::success();
}

[[nodiscard]] Status Qwen4MockCheckpoint::write_standalone_ple_gguf(
    const luisa::filesystem::path& path, Qwen4PleFormat fmt
) const noexcept
{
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
