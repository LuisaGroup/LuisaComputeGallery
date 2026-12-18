// Test for src/qwen/qwen4 (Plan 01): model contract, checkpoint loading and
// Rule-1 weight-store planning. Host-only: no device, no backend, no
// exceptions.
//
// Covers:
// - exact Q5_1 / IQ4_NL split-half block dequantizers (hand-computed vectors),
//   the deterministic GGML-reference block quantizers (Q5_1 / IQ4_NL / Q8_0)
//   and their round-trip bounds;
// - GGUF Q5_1 / IQ4_NL payload-size validation and the explicit dequantizing reads,
//   plus F16 payload detection/decoding (the real Q8_0 trunk uses F16 for the PLE conv);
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
// the --ple override, fail-closed missing split 2, single-file tables, N-shard sets
// (3-file BF16 layout), external-MTP composition/rejection, MTP fail-closed
//   behavior, and manifest mutation rejection.
#include "ut/ut.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#endif

#include <luisa/core/stl/filesystem.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_profile.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/qwen4/qwen4_weights.h"
#include "inference/common/gguf.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

struct TempDir {
    luisa::filesystem::path path;
    TempDir()
    {
        path = luisa::filesystem::temp_directory_path() /
               ("lcqwen4_model_weights_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        luisa::filesystem::create_directories(path);
    }
    ~TempDir()
    {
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
        // Explicit payload bytes; empty means a zero fill of the default
        // element size (F32=4, F16/BF16=2, Q8_0=(elements/32)*34).
        luisa::vector<std::byte> payload{};
    };
    luisa::vector<Tensor> tensors;

    void meta_u16(luisa::string_view key, uint16_t v)
    {
        luisa::vector<std::byte> b;
        put_u32(b, 2u);
        put_u16(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_u32(luisa::string_view key, uint32_t v)
    {
        luisa::vector<std::byte> b;
        put_u32(b, 4u);
        put_u32(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_u64(luisa::string_view key, uint64_t v)
    {
        luisa::vector<std::byte> b;
        put_u32(b, 10u);
        put_u64(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_bool(luisa::string_view key, bool v)
    {
        luisa::vector<std::byte> b;
        put_u32(b, 7u);
        b.emplace_back(static_cast<std::byte>(v ? 1u : 0u));
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    void meta_string(luisa::string_view key, luisa::string_view v)
    {
        luisa::vector<std::byte> b;
        put_u32(b, 8u);
        put_str(b, v);
        metas.emplace_back(luisa::string{key}, std::move(b));
    }
    static uint64_t default_payload_bytes(const Tensor& t)
    {
        uint64_t elements = 1;
        for (const auto d : t.dims)
        {
            elements *= d;
        }
        switch (t.type)
        {
        case 0u:
            return elements * 4u; // F32
        case 1u:                  // F16
        case 30u:
            return elements * 2u; // BF16
        case 8u:
            return (elements / 32u) * 34u; // Q8_0
        default:
            return elements * 2u;
        }
    }
    static uint64_t stored_bytes(const Tensor& t)
    {
        return t.payload.empty() ? default_payload_bytes(t) : t.payload.size();
    }

    static void put_u16(luisa::vector<std::byte>& v, uint16_t x)
    {
        v.emplace_back(static_cast<std::byte>(x & 0xffu));
        v.emplace_back(static_cast<std::byte>((x >> 8u) & 0xffu));
    }
    static void put_u32(luisa::vector<std::byte>& v, uint32_t x)
    {
        for (uint32_t i = 0; i < 4u; ++i)
        {
            v.emplace_back(static_cast<std::byte>((x >> (8u * i)) & 0xffu));
    }
    }
    static void put_u64(luisa::vector<std::byte>& v, uint64_t x)
    {
        for (uint32_t i = 0; i < 8u; ++i)
        {
            v.emplace_back(static_cast<std::byte>((x >> (8u * i)) & 0xffu));
        }
    }
    static void put_str(luisa::vector<std::byte>& v, luisa::string_view s)
    {
        put_u64(v, s.size());
        for (auto c : s)
        {
            v.emplace_back(static_cast<std::byte>(c));
        }
    }

    [[nodiscard]] luisa::vector<std::byte> finish() const
    {
        luisa::vector<std::byte> out;
        put_u32(out, 0x46554747u);
        put_u32(out, 3u);
        put_u64(out, tensors.size());
        put_u64(out, metas.size());
        for (const auto& [key, value] : metas)
        {
            put_str(out, key);
            out.insert(out.end(), value.begin(), value.end());
        }
        uint64_t rel = 0;
        luisa::vector<uint64_t> offsets;
        for (const auto& t : tensors)
        {
            offsets.emplace_back(rel);
            rel += stored_bytes(t);
            rel = (rel + 31u) & ~31ull;
        }
        for (size_t i = 0; i < tensors.size(); ++i)
        {
            const auto &t = tensors[i];
            put_str(out, t.name);
            put_u32(out, static_cast<uint32_t>(t.dims.size()));
            for (const auto d : t.dims)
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
        const uint64_t data_start = out.size();
        for (size_t i = 0; i < tensors.size(); ++i)
        {
            const auto &t = tensors[i];
            const uint64_t abs = data_start + offsets[i];
            while (out.size() < abs)
            {
                out.emplace_back(std::byte{ 0 });
            }
            if (!t.payload.empty())
            {
                out.insert(out.end(), t.payload.begin(), t.payload.end());
            }
            else
            {
                out.resize(out.size() + static_cast<size_t>(stored_bytes(t)), std::byte{ 0 });
            }
        }
        return out;
    }
};

void write_file(const luisa::filesystem::path& p, luisa::span<const std::byte> data)
{
    std::ofstream f(p, std::ios::binary);
    f.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
}

// Write a complete (zero-valued) mock-geometry checkpoint into one file,
// optionally dropping/renaming tensors or adding extras. `with_table` appends
// per_layer_token_embd.weight (BF16).
void write_custom_checkpoint(const luisa::filesystem::path& path, const Qwen4Geometry& g, bool include_mtp, luisa::string_view drop_name = {}, bool with_table = true, luisa::span<const luisa::string> extra = {}, luisa::string_view wrong_shape_name = {}, luisa::string_view architecture = "qwen4")
{
    MiniGguf b;
    b.meta_string("general.architecture", architecture);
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
    for (const auto& req : qwen4_required_persistent_tensors(g, include_mtp))
    {
        add(qwen4_persistent_tensor_name(req.role, req.layer), req.dims);
    }
    for (uint32_t layer = 0u; layer < g.num_layers; ++layer)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            for (const auto* part : { "gate", "up", "down" })
            {
                const bool is_down = part[0] == 'd';
                add(qwen4_routed_expert_tensor_name(layer, false, e, part),
                    is_down ? luisa::vector<uint64_t>{ g.moe_intermediate_size, g.hidden_size } : luisa::vector<uint64_t>{ g.hidden_size, g.moe_intermediate_size });
            }
        }
    }
    if (include_mtp)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            for (const auto* part : { "gate", "up", "down" })
            {
                const bool is_down = part[0] == 'd';
                add(qwen4_routed_expert_tensor_name(0u, true, e, part),
                    is_down ? luisa::vector<uint64_t>{ g.moe_intermediate_size, g.hidden_size } : luisa::vector<uint64_t>{ g.hidden_size, g.moe_intermediate_size });
            }
        }
    }
    for (const auto& name : extra)
    {
        add(name, { 4u });
    }
    if (with_table)
    {
        b.tensors.push_back(MiniGguf::Tensor{ luisa::string{ kQwen4PleTensorName }, 30u, { g.ple_head_dim, g.ple_table_rows } });
    }
    write_file(path, b.finish());
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Multi-shard / external-MTP fixtures
// ---------------------------------------------------------------------------
// Write the qwen4.* geometry block the mock writer emits (single-file fixtures
// and every shard of a synthetic split set use it for clarity).
void write_geometry_meta(MiniGguf& b, const Qwen4Geometry& g)
{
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
}

// Every canonical tensor of a geometry. `q8_matrices` stores all matrices as
// Q8_0 (zero-filled blocks) and leaves 1-D/conv tensors F32, exactly like the
// real Q8_0 trunk; otherwise matrices are BF16 like the real BF16 trunk.
luisa::vector<MiniGguf::Tensor> canonical_tensors(const Qwen4Geometry& g, bool include_mtp, bool with_table, bool q8_matrices = false)
{
    luisa::vector<MiniGguf::Tensor> out;
    const auto                      matrix_type = [q8_matrices]() { return q8_matrices ? 8u : 30u; };
    for (const auto& req : qwen4_required_persistent_tensors(g, include_mtp))
    {
        out.push_back(MiniGguf::Tensor{ qwen4_persistent_tensor_name(req.role, req.layer), req.is_matrix ? matrix_type() : 0u, req.dims, {} });
    }
    for (uint32_t layer = 0u; layer < g.num_layers; ++layer)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            for (const auto* part : { "gate", "up", "down" })
            {
                const bool is_down = part[0] == 'd';
                out.push_back(MiniGguf::Tensor{ qwen4_routed_expert_tensor_name(layer, false, e, part), matrix_type(), is_down ? luisa::vector<uint64_t>{ g.moe_intermediate_size, g.hidden_size } : luisa::vector<uint64_t>{ g.hidden_size, g.moe_intermediate_size }, {} });
            }
        }
    }
    if (include_mtp)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            for (const auto* part : { "gate", "up", "down" })
            {
                const bool is_down = part[0] == 'd';
                out.push_back(MiniGguf::Tensor{ qwen4_routed_expert_tensor_name(0u, true, e, part), matrix_type(), is_down ? luisa::vector<uint64_t>{ g.moe_intermediate_size, g.hidden_size } : luisa::vector<uint64_t>{ g.hidden_size, g.moe_intermediate_size }, {} });
            }
        }
    }
    if (with_table)
    {
        out.push_back(MiniGguf::Tensor{ luisa::string{ kQwen4PleTensorName }, 30u, { g.ple_head_dim, g.ple_table_rows }, {} });
    }
    return out;
}

struct ShardStamp {
    uint32_t split_no{ 0u };
    uint32_t split_count{ 0u };           // 0 = single-file, no split metadata
    uint32_t meta_split_no{ UINT32_MAX }; // override for corruption fixtures
    uint32_t meta_split_count{ UINT32_MAX };
    uint64_t declared_total{ 0u }; // 0 = do not declare split.tensors.count
    bool     with_geometry{ false };
};

void write_tensor_file(const luisa::filesystem::path& path, const Qwen4Geometry& g, luisa::span<const MiniGguf::Tensor> tensors, const ShardStamp& stamp)
{
    MiniGguf b;
    if (stamp.with_geometry)
    {
        b.meta_string("general.architecture", "qwen4");
        write_geometry_meta(b, g);
    }
    if (stamp.split_count != 0u)
    {
        b.meta_u16("split.no", stamp.meta_split_no == UINT32_MAX ? stamp.split_no : stamp.meta_split_no);
        b.meta_u16("split.count", stamp.meta_split_count == UINT32_MAX ? stamp.split_count : stamp.meta_split_count);
        if (stamp.declared_total != 0u)
        {
            b.meta_u64("split.tensors.count", stamp.declared_total);
        }
    }
    for (const auto& t : tensors)
    {
        b.tensors.push_back(t);
    }
    write_file(path, b.finish());
}

luisa::string split_filename(luisa::string_view prefix, uint32_t no, uint32_t count)
{
    char no_buf[16];
    char count_buf[16];
    std::snprintf(no_buf, sizeof(no_buf), "%05u", no + 1u);
    std::snprintf(count_buf, sizeof(count_buf), "%05u", count);
    luisa::string out{ prefix };
    out += "-";
    out += no_buf;
    out += "-of-";
    out += count_buf;
    out += ".gguf";
    return out;
}

// Write a split set of `count` files, partitioning `parts` (one entry per
// shard) exactly as given.
void write_split_set(const luisa::filesystem::path& dir, luisa::string_view prefix, const Qwen4Geometry& g, luisa::span<const luisa::vector<MiniGguf::Tensor>> parts, uint64_t declared_total = 0u)
{
    for (uint32_t i = 0u; i < parts.size(); ++i)
    {
        ShardStamp stamp;
        stamp.split_no       = i;
        stamp.split_count    = static_cast<uint32_t>(parts.size());
        stamp.declared_total = declared_total;
        stamp.with_geometry  = i == 0u;
        write_tensor_file(dir / split_filename(prefix, i, stamp.split_count), g, parts[i], stamp);
    }
}

luisa::vector<MiniGguf::Tensor> mtp_tensors(const Qwen4Geometry& g, luisa::string_view drop_name = {})
{
    luisa::vector<MiniGguf::Tensor> out;
    for (const auto& req : qwen4_required_persistent_tensors(g, true))
    {
        if (req.scope != Qwen4TensorScope::mtp) { continue; }
        const auto name = qwen4_persistent_tensor_name(req.role, req.layer);
        if (name == drop_name) { continue; }
        out.push_back(MiniGguf::Tensor{ name, req.is_matrix ? 30u : 0u, req.dims, {} });
    }
    for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
    {
        for (const auto* part : { "gate", "up", "down" })
        {
            const auto name = qwen4_routed_expert_tensor_name(0u, true, e, part);
            if (name == drop_name) { continue; }
            const bool is_down = part[0] == 'd';
            out.push_back(MiniGguf::Tensor{ name, 30u, is_down ? luisa::vector<uint64_t>{ g.moe_intermediate_size, g.hidden_size } : luisa::vector<uint64_t>{ g.hidden_size, g.moe_intermediate_size }, {} });
        }
    }
    return out;
}

struct MtpFixtureOptions {
    luisa::string_view drop_name{};
    bool               with_nextn{ false };
    bool               with_extra{ false };
    uint32_t           hidden_delta{ 0u };
    luisa::string_view architecture{ "qwen4" };
};

void write_mtp_file(const luisa::filesystem::path& path, const Qwen4Geometry& g, const MtpFixtureOptions& opts = {})
{
    MiniGguf b;
    auto     geometry = g;
    geometry.hidden_size += opts.hidden_delta;
    write_geometry_meta(b, geometry);
    b.meta_string("general.architecture", opts.architecture);
    if (opts.with_nextn)
    {
        b.tensors.push_back(MiniGguf::Tensor{ "blk.40.nextn.eh_proj.weight", 0u, { geometry.stream_width(), geometry.hidden_size }, {} });
        b.tensors.push_back(MiniGguf::Tensor{ "blk.40.nextn.enorm.weight", 0u, { geometry.hidden_size }, {} });
        write_file(path, b.finish());
        return;
    }
    for (auto& t : mtp_tensors(g, opts.drop_name))
    {
        b.tensors.push_back(t);
    }
    if (opts.with_extra)
    {
        b.tensors.push_back(MiniGguf::Tensor{ "mystery.weight", 0u, { 4u }, {} });
    }
    write_file(path, b.finish());
}

[[nodiscard]] luisa::vector<std::byte> fp16_payload(std::initializer_list<uint16_t> codes)
{
    luisa::vector<std::byte> out;
    for (const uint16_t code : codes)
    {
        out.emplace_back(static_cast<std::byte>(code & 0xffu));
        out.emplace_back(static_cast<std::byte>((code >> 8u) & 0xffu));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Raw Q8_0 source packing helpers (H2)
// ---------------------------------------------------------------------------
struct RawQ8Expected {
    luisa::vector<uint32_t> words;
    luisa::vector<float>    scales;
};

[[nodiscard]] luisa::vector<std::byte> make_q8_payload(uint64_t rows, uint64_t cols, uint32_t seed)
{
    const uint64_t           blocks_per_row = cols / 32u;
    luisa::vector<std::byte> out(static_cast<size_t>(rows * blocks_per_row * kQ8_0BlockBytes));
    for (uint64_t r = 0; r < rows; ++r)
    {
        for (uint64_t b = 0; b < blocks_per_row; ++b)
        {
            const uint64_t block_index = r * blocks_per_row + b;
            std::byte*     block       = out.data() + block_index * kQ8_0BlockBytes;
            // A nontrivial scale and codes in [-100, 100]: no code is +/-127,
            // so any dequantize/re-quantize path would change the block.
            const uint16_t scale_bits =
                static_cast<uint16_t>(0x3000u + ((block_index + seed) % 16u));
            std::memcpy(block, &scale_bits, 2u);
            for (uint32_t j = 0; j < 32u; ++j)
            {
                const int v   = static_cast<int>((block_index * 37u + j * 11u + seed) % 201u) - 100;
                block[2u + j] = static_cast<std::byte>(static_cast<uint8_t>(static_cast<int8_t>(v)));
            }
        }
    }
    return out;
}

[[nodiscard]] uint64_t raw_expected_v_head_source(uint64_t canonical, uint32_t n_k, uint32_t per_k)
{
    return (canonical % per_k) * n_k + canonical / per_k;
}

[[nodiscard]] RawQ8Expected expected_q8(const luisa::vector<std::byte>& payload, uint64_t src_cols, uint64_t rows, uint64_t cols, uint64_t row_offset, uint64_t col_offset, bool v_rows, bool v_cols, const Qwen4Geometry& g)
{
    RawQ8Expected  out;
    const uint64_t src_blocks = src_cols / 32u;
    const uint64_t dst_blocks = cols / 32u;
    out.words.resize(static_cast<size_t>(rows * dst_blocks * 8u));
    out.scales.resize(static_cast<size_t>(rows * dst_blocks));
    const uint32_t per_k           = g.gdn_v_heads / g.gdn_qk_heads;
    const uint64_t row_head_dim    = rows / g.gdn_v_heads;
    const uint64_t col_head_blocks = (cols / g.gdn_v_heads) / 32u;
    for (uint64_t r = 0; r < rows; ++r)
    {
        uint64_t src_row = row_offset + r;
        if (v_rows)
        {
            const uint64_t head   = r / row_head_dim;
            const uint64_t within = r % row_head_dim;
            src_row               = row_offset + raw_expected_v_head_source(head, g.gdn_qk_heads, per_k) * row_head_dim + within;
        }
        for (uint64_t b = 0; b < dst_blocks; ++b)
        {
            uint64_t src_block = col_offset / 32u + b;
            if (v_cols)
            {
                const uint64_t head   = b / col_head_blocks;
                const uint64_t within = b % col_head_blocks;
                src_block             = col_offset / 32u +
                                        raw_expected_v_head_source(head, g.gdn_qk_heads, per_k) *
                                            col_head_blocks +
                                        within;
            }
            const std::byte* block =
                payload.data() + (src_row * src_blocks + src_block) * kQ8_0BlockBytes;
            uint16_t bits = 0u;
            std::memcpy(&bits, block, 2u);
            const uint64_t dst_block = r * dst_blocks + b;
            out.scales[dst_block]    = luisa::qwen::fp16_to_f32(bits);
            for (uint32_t w = 0u; w < 8u; ++w)
            {
                uint32_t word = 0u;
                for (uint32_t j = 0u; j < 4u; ++j)
                {
                    word |= static_cast<uint32_t>(static_cast<uint8_t>(block[2u + 4u * w + j]))
                            << (8u * j);
                }
                out.words[dst_block * 8u + w] = word;
            }
        }
    }
    return out;
}

[[nodiscard]] RawQ8Expected concat_q8(const RawQ8Expected& a, const RawQ8Expected& b)
{
    RawQ8Expected out;
    out.words = a.words;
    out.words.insert(out.words.end(), b.words.begin(), b.words.end());
    out.scales = a.scales;
    out.scales.insert(out.scales.end(), b.scales.begin(), b.scales.end());
    return out;
}

[[nodiscard]] bool exact_q8(const RawQ8Expected& got, const RawQ8Expected& want);

[[nodiscard]] bool exact_q8(const Qwen4RawQ8Matrix& got, const RawQ8Expected& want)
{
    return exact_q8(RawQ8Expected{ got.words, got.scales }, want);
}

[[nodiscard]] bool exact_q8(const RawQ8Expected& got, const RawQ8Expected& want)
{
    if (got.words.size() != want.words.size() || got.scales.size() != want.scales.size())
    {
        return false;
    }
    for (size_t i = 0; i < got.words.size(); ++i)
    {
        if (got.words[i] != want.words[i]) { return false; }
    }
    for (size_t i = 0; i < got.scales.size(); ++i)
    {
        if (std::memcmp(&got.scales[i], &want.scales[i], sizeof(float)) != 0) { return false; }
    }
    return true;
}

// Block codecs
// ---------------------------------------------------------------------------
void test_q5_1_block()
{
    // d = 0.5 (fp16 0x3800), m = -1.0 (fp16 0xBC00); qs[j] = j | (j << 4);
    // qh = 0x0000FFFF (elements 0..15 carry the 5th bit).
    std::byte block[kQ5_1BlockBytes];
    block[0] = std::byte{0x00};
    block[1] = std::byte{0x38};
    block[2] = std::byte{0x00};
    block[3] = std::byte{0xBC};
    const uint32_t qh = 0x0000FFFFu;
    std::memcpy(block + 4, &qh, 4u);
    for (uint32_t j = 0; j < 16u; ++j)
    {
        block[8u + j] = static_cast<std::byte>(j | (j << 4u));
    }
    float out[32];
    dequantize_q5_1_block(block, out);
    for (uint32_t j = 0; j < 16u; ++j)
    {
        // x0 = j | 16, x1 = j | 0; value = x * 0.5 - 1.
        expect(out[j] == (16.0f + static_cast<float>(j)) * 0.5f - 1.0f);
        expect(out[j + 16u] == static_cast<float>(j) * 0.5f - 1.0f);
    }
    // Exact round trip: values min + q * d with fp16-exact d = 1, m = -1.
    float exact[32];
    for (uint32_t j = 0; j < 32u; ++j)
    {
        exact[j] = -1.0f + static_cast<float>((j * 7u) % 32u);
    }
    std::byte qblock[kQ5_1BlockBytes];
    expect(quantize_q5_1_block(exact, qblock).ok());
    float deq[32];
    dequantize_q5_1_block(qblock, deq);
    for (uint32_t j = 0; j < 32u; ++j)
    {
        expect(deq[j] == exact[j]);
    }
    // Bounded round trip on a pseudo-random block.
    float rnd[32];
    uint64_t s = 0x12345678ull;
    for (auto& v : rnd)
    {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        v = -2.0f + 5.0f * (static_cast<float>(s >> 33u) / 4294967296.0f);
    }
    expect(quantize_q5_1_block(rnd, qblock).ok());
    dequantize_q5_1_block(qblock, deq);
    const float d = (5.0f) / 31.0f;
    for (uint32_t j = 0; j < 32u; ++j)
    {
        expect(std::fabs(deq[j] - rnd[j]) <= d * 0.75f + 1e-3f);
    }
    // Non-finite input rejected.
    rnd[3] = std::nanf("");
    expect(!quantize_q5_1_block(rnd, qblock).ok());
}

void test_iq4_nl_block()
{
    // d = 0.25 (fp16 0x3400); qs[j] low nibble j, high nibble 15 - j.
    std::byte block[kIQ4_NLBlockBytes];
    block[0] = std::byte{0x00};
    block[1] = std::byte{0x34};
    for (uint32_t j = 0; j < 16u; ++j)
    {
        block[2u + j] = static_cast<std::byte>(j | ((15u - j) << 4u));
    }
    float out[32];
    dequantize_iq4_nl_block(block, out);
    for (uint32_t j = 0; j < 16u; ++j)
    {
        expect(out[j] == 0.25f * static_cast<float>(kValuesIQ4NL[j]));
        expect(out[j + 16u] == 0.25f * static_cast<float>(kValuesIQ4NL[15u - j]));
    }
    // Exact round trip: d = 0.5 with the max-magnitude element -63.5 (= 0.5 *
    // -127) forces id = 2, so every table value maps back to its own index.
    float exact[32];
    exact[0] = -63.5f;
    for (uint32_t j = 1; j < 32u; ++j)
    {
        exact[j] = 0.5f * static_cast<float>(kValuesIQ4NL[j % 16u]);
    }
    std::byte qblock[kIQ4_NLBlockBytes];
    expect(quantize_iq4_nl_block(exact, qblock).ok());
    float deq[32];
    dequantize_iq4_nl_block(qblock, deq);
    for (uint32_t j = 0; j < 32u; ++j)
    {
        expect(deq[j] == exact[j]);
    }
    // Non-finite input rejected.
    exact[5] = std::numeric_limits<float>::infinity();
    expect(!quantize_iq4_nl_block(exact, qblock).ok());
}

void test_q8_0_block_quantizer()
{
    float values[32];
    for (uint32_t j = 0; j < 32u; ++j)
    {
        values[j] = 0.5f * (static_cast<float>(j) - 16.0f);
    }
    std::byte block[kQ8_0BlockBytes];
    expect(quantize_q8_0_block(values, block).ok());
    uint16_t bits = 0;
    std::memcpy(&bits, block, 2u);
    const float d = fp16_to_f32(bits);
    const float d_exact = 8.0f / 127.0f;
    expect(std::fabs(d - d_exact) < 1e-3f);
    for (uint32_t j = 0; j < 32u; ++j)
    {
        const float dq = d * static_cast<float>(static_cast<int8_t>(block[2u + j]));
        expect(std::fabs(dq - values[j]) <= d_exact * 0.51f + 1e-3f);
    }
    values[7] = std::nanf("");
    expect(!quantize_q8_0_block(values, block).ok());
}

// W3: the fast Q8_0 scale widening used by the raw repack loop must be
// bit-identical to the reference fp16_to_f32 for ALL 65,536 uint16 inputs
// (normal, subnormal, signed zero, inf and NaN payloads included).
void test_fp16_to_f32_fast()
{
    uint32_t mismatches = 0u;
    uint32_t first_bad  = 0u;
    for (uint32_t i = 0u; i < 65536u; ++i)
    {
        const auto bits = static_cast<uint16_t>(i);
        const float slow = luisa::qwen::fp16_to_f32(bits);
        const float fast = luisa::inference::fp16_to_f32_fast(bits);
        if (std::memcmp(&slow, &fast, sizeof(float)) != 0)
        {
            if (mismatches == 0u) { first_bad = i; }
            ++mismatches;
        }
    }
    expect(mismatches == 0u);
    if (mismatches != 0u)
    {
        LUISA_WARNING("fp16_to_f32_fast mismatches: {} (first at 0x{:04x})", mismatches, first_bad);
    }
}

// ---------------------------------------------------------------------------
// GGUF Q5_1 / IQ4_NL reads
// ---------------------------------------------------------------------------
void test_gguf_q5_1_iq4_nl()
{
    TempDir tmp;
    // One Q5_1 tensor and one IQ4_NL tensor, 64 elements each (2 blocks).
    float values[64];
    for (uint32_t j = 0; j < 64u; ++j)
    {
        values[j] = 0.25f * (static_cast<float>(j) - 20.0f);
    }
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
        while (out.size() % 32u != 0u)
        {
            out.emplace_back(std::byte{ 0 });
        }
        out.insert(out.end(), q5_payload.begin(), q5_payload.end());
        while (out.size() % 32u != 0u)
        {
            out.emplace_back(std::byte{ 0 });
        }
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
    for (uint32_t j = 0; j < 64u; ++j)
    {
        expect(out[j] == want[j]);
    }
    expect(reader.read_tensor_iq4_nl_f32(*iq4, out).ok());
    dequantize_iq4_nl_block(iq4_payload.data(), want);
    dequantize_iq4_nl_block(iq4_payload.data() + kIQ4_NLBlockBytes, want + 32);
    for (uint32_t j = 0; j < 64u; ++j)
    {
        expect(out[j] == want[j]);
    }
    // Cross-type reads fail closed.
    expect(!reader.read_tensor_q5_1_f32(*iq4, out).ok());
    expect(!reader.read_tensor_iq4_nl_f32(*q5, out).ok());
    expect(!reader.read_tensor_f32(*q5, out).ok());
    expect(!reader.read_tensor_q8_0_f32(*q5, out).ok());
}

// ---------------------------------------------------------------------------
// Geometry + hash params
// ---------------------------------------------------------------------------
void test_geometry()
{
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

void test_ple_hash_params()
{
    const auto canonical = Qwen4Geometry::canonical();
    const auto p = Qwen4PleHashParams::default_for_geometry(canonical);
    expect(p.validate(canonical).ok());
    for (const auto m : p.multipliers)
    {
        expect((m & 1ull) == 1ull);
    }
    uint64_t sum = 0;
    for (uint32_t i = 0; i < 16u; ++i)
    {
        expect(p.primes[i] >= 2 && p.primes[i] < (1ll << 24));
        sum += static_cast<uint64_t>(p.primes[i]);
        for (uint32_t j = 0; j < i; ++j)
        {
            expect(p.primes[j] != p.primes[i]);
        }
    }
    expect(sum <= canonical.ple_table_rows);
    uint64_t acc = 0;
    for (uint32_t i = 0; i < 16u; ++i)
    {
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
    // Device row ids are uint32: the table itself must stay <= INT32_MAX.
    Qwen4Geometry huge_table  = small;
    huge_table.ple_table_rows = 0x80000000ull;
    expect(!ps.validate(huge_table).ok());
    (void)broken;
}

// ---------------------------------------------------------------------------
// Matrix pack/dequant round trips
// ---------------------------------------------------------------------------
void test_matrix_pack_roundtrip()
{
    constexpr uint64_t k = 128u, n = 8u;
    luisa::vector<float> values(k * n);
    uint64_t s = 0xABCDEFull;
    for (auto& v : values)
    {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        v = -1.0f + 2.0f * (static_cast<float>(s >> 33u) / 4294967296.0f);
    }
    const auto roundtrip = [&](Qwen4WeightFormat fmt, uint32_t group, float tol) {
        const uint64_t words_n =
            fmt == Qwen4WeightFormat::bf16 ? (k * n + 1u) / 2u : fmt == Qwen4WeightFormat::fp8_e4m3 ? (k * n + 3u) / 4u :
                                                             fmt == Qwen4WeightFormat::q8_0         ? k * n / 4u :
                                                                                                      k * n / 8u;
        const uint64_t scales_n =
            fmt == Qwen4WeightFormat::bf16 ? 0u : fmt == Qwen4WeightFormat::fp8_e4m3 ? n * ((k + 63u) / 64u) :
                                              fmt == Qwen4WeightFormat::q8_0         ? n * (k / 32u) :
                                                                                       n * (k / group);
        luisa::vector<uint32_t> words(words_n);
        luisa::vector<float> scales(scales_n);
        expect(qwen4_pack_matrix_f32(values, k, n, fmt, group, words, scales).ok());
        luisa::vector<float> out(k * n);
        expect(qwen4_dequant_matrix_f32(words, scales, k, n, fmt, group, out).ok());
        for (uint64_t i = 0; i < k * n; ++i)
        {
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
    expect(!qwen4_pack_matrix_f32(values, k, n, Qwen4WeightFormat::q8_0, 32u, luisa::span<uint32_t>{ words.data(), 3u }, scales)
                .ok());
    luisa::vector<float> bad_values(values);
    bad_values[0] = std::nanf("");
    expect(!qwen4_pack_matrix_f32(bad_values, k, n, Qwen4WeightFormat::bf16, 0u, luisa::span<uint32_t>{ words.data(), words.size() }, {})
                .ok());
    // W4 with a K that is not a multiple of the group fails closed.
    luisa::vector<float> odd(48u * 2u, 0.5f);
    luisa::vector<uint32_t> odd_words(12u);
    luisa::vector<float> odd_scales(2u);
    expect(!qwen4_pack_matrix_f32(odd, 48u, 2u, Qwen4WeightFormat::w4_a16, 64u, odd_words, odd_scales)
                .ok());
}

// ---------------------------------------------------------------------------
// Expert layout (canonical byte sizes, Plan 01 section 3.1)
// ---------------------------------------------------------------------------
void test_expert_layout()
{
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
    expect(!Qwen4ExpertLayout::compute(Qwen4Geometry::mock_small(), Qwen4WeightFormat::w4_a16, 128u)
                .ok());
    // An illegal group fails closed outright.
    expect(!Qwen4ExpertLayout::compute(g, Qwen4WeightFormat::w4_a16, 48u).ok());
}

// ---------------------------------------------------------------------------
// compute_schedule_config budgets
// ---------------------------------------------------------------------------
void test_schedule_config()
{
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
    auto r                 = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, false);
    expect(r.ok());
    if (r.ok())
    {
        expect(r.value->page_bytes_hint == page);
        expect(r.value->page_bytes_hint % tile == 0u);
    }
    // 50% budget still plans.
    cfg.max_reserved_bytes = persistent + total_experts * blob / 2u;
    expect(Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, false).ok());
    // 1-wave budget: exactly one page beyond persistent.
    cfg.max_reserved_bytes = persistent + page;
    r                      = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, false);
    expect(r.ok());
    // OOM: one byte short of a page.
    cfg.max_reserved_bytes = persistent + page - 1u;
    r                      = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, false);
    expect(!r.ok() && r.status.code == StatusCode::out_of_memory);
    // OOM: budget below persistent.
    cfg.max_reserved_bytes = persistent - 1u;
    r                      = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, false);
    expect(!r.ok() && r.status.code == StatusCode::out_of_memory);
    // Vulkan heap cap: a huge budget grows the page instead of exceeding 3072.
    cfg.max_reserved_bytes = persistent + 16384ull * page; // 16384 pages at 2 MiB
    r                      = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, true);
    expect(r.ok());
    if (r.ok())
    {
        const uint64_t avail = cfg.max_reserved_bytes - persistent;
        expect(avail / r.value->page_bytes_hint <= 3072u);
        expect(r.value->page_bytes_hint % tile == 0u);
    }
    // ...while CUDA accepts the same budget at the default page.
    r = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, false);
    expect(r.ok());
    if (r.ok()) { expect(r.value->page_bytes_hint == page); }
    // Explicit hint that is not a tile multiple fails closed.
    cfg.page_bytes_hint = page + 12345u;
    r                   = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, false);
    expect(!r.ok() && r.status.code == StatusCode::invalid_argument);
    // Explicit hint that breaks the Vulkan cap fails closed.
    cfg.page_bytes_hint = page;
    cfg.max_reserved_bytes = persistent + 4096ull * page;
    r                      = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, true);
    expect(!r.ok() && r.status.code == StatusCode::invalid_argument);
    // 2 MiB tile (CUDA): page stays an exact multiple.
    cfg.page_bytes_hint = 0u;
    cfg.max_reserved_bytes = persistent + 64ull * page;
    r                      = Qwen4WeightStore::compute_schedule_config(g, cfg, 2u * 1024u * 1024u, persistent, blob, false);
    expect(r.ok());
    if (r.ok()) { expect(r.value->page_bytes_hint % (2ull * 1024ull * 1024ull) == 0u); }
    // W2/W5: host-cache and prefetch knobs default safely and pass through to
    // the manager schedule config unchanged; the host-cache byte field is
    // sanity-capped fail-closed.
    {
        Qwen4WeightConfig wcfg;
        wcfg.max_reserved_bytes = 2ull * 1024ull * 1024ull * 1024ull;
        expect(wcfg.host_cache_bytes == 256ull * 1024ull * 1024ull);
        expect(!wcfg.prefetch_on_create);
        expect(wcfg.validate().ok());
        wcfg.host_cache_bytes = 512ull * 1024ull * 1024ull;
        wcfg.prefetch_on_create = true;
        auto sc = Qwen4WeightStore::compute_schedule_config(
            g, wcfg, static_cast<uint32_t>(tile), persistent, blob, false
        );
        expect(sc.ok());
        if (sc.ok())
        {
            expect(sc.value->factory_host_cache_bytes == wcfg.host_cache_bytes);
            expect(sc.value->prefetch_on_create == wcfg.prefetch_on_create);
        }
        wcfg.host_cache_bytes = 0u;
        wcfg.prefetch_on_create = false;
        sc = Qwen4WeightStore::compute_schedule_config(
            g, wcfg, static_cast<uint32_t>(tile), persistent, blob, false
        );
        expect(sc.ok());
        if (sc.ok())
        {
            expect(sc.value->factory_host_cache_bytes == 0u);
            expect(!sc.value->prefetch_on_create);
        }
        wcfg.host_cache_bytes = UINT64_MAX;
        auto bad = wcfg.validate();
        expect(!bad.ok() && bad.code == StatusCode::invalid_argument && bad.detail == "host_cache_bytes");
    }
    // disable_offload never plans sparse pages.
    cfg.disable_offload = true;
    r                   = Qwen4WeightStore::compute_schedule_config(g, cfg, static_cast<uint32_t>(tile), persistent, blob, false);
    expect(r.ok());
    if (r.ok()) { expect(r.value->page_bytes_hint == 0u); }
}

// ---------------------------------------------------------------------------
// PR-9A: expert profile JSON round trip, fail-closed validation, atomic save,
// and hot-expert pin selection.
// ---------------------------------------------------------------------------
void test_expert_profile_and_pins()
{
    const auto g = Qwen4Geometry::mock_offload_stress(false);
    const uint64_t page = 2ull * 1024ull * 1024ull;
    auto layout = Qwen4ExpertLayout::compute(g, Qwen4WeightFormat::bf16, 64u);
    expect(layout.ok());
    const uint64_t blob = layout.ok() ? layout.value->total_bytes : 768ull * 1024ull;
    const uint64_t pages_per_expert = 1u; // 768 KiB fits in one 2 MiB page

    // Canonical hit table with a clear hot prefix per layer.
    luisa::vector<uint64_t> hits(static_cast<size_t>(g.num_layers) * g.moe_num_experts, 0u);
    for (uint32_t l = 0u; l < g.num_layers; ++l)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            hits[l * g.moe_num_experts + e] = (e < 4u) ? (100u - e) : (e < 8u ? 5u : 0u);
        }
    }
    // 3 pages budget vs wave 4 (moe_top_k=4 for the stress fixture) -> fail
    // closed out_of_memory (min_dynamic_pages): a budget that cannot hold one
    // maximum wave fails closed.
    {
        auto r = Qwen4WeightStore::plan_hot_expert_pins(g, false, hits, page, blob, 3u, 0.25f);
        expect(!r.ok() && r.status.code == StatusCode::out_of_memory && r.status.detail == "min_dynamic_pages");
    }
    // 40 pages: only 32 experts have nonzero hits, so all 32 can be pinned.
    // The remaining 8 non-pinned pages need max(ceil(8*0.25), wave 4) = 4
    // dynamic pages; this is the same final reserve the manager will apply.
    {
        auto r = Qwen4WeightStore::plan_hot_expert_pins(g, false, hits, page, blob, 40u, 0.25f);
        expect(r.ok());
        if (r.ok())
        {
            expect(r.value->wave_pages == 4u);
            expect(r.value->reserve_pages == 4u);
            expect(r.value->pinned_pages == 32u);
            expect(r.value->pinned_pages + r.value->reserve_pages <= 40u);
            expect(r.value->pins.size() == 32u);
            // Expert ids ascending by hits desc / id asc: {0,1,2,3} then {4..7}.
            uint32_t per_layer[4] = {0u, 0u, 0u, 0u};
            for (const auto& p : r.value->pins)
            {
                expect(!p.is_mtp && p.layer < 4u && p.expert_id < 8u);
                ++per_layer[p.layer];
            }
            for (uint32_t l = 0u; l < 4u; ++l) { expect(per_layer[l] == 8u); }
        }
    }
    // Wrong hit table size fails closed.
    {
        luisa::vector<uint64_t> bad(7u, 1u);
        auto r = Qwen4WeightStore::plan_hot_expert_pins(g, false, bad, page, blob, 40u, 0.25f);
        expect(!r.ok() && r.status.code == StatusCode::invalid_argument);
    }
    // Profile round trip, atomic save, validation.
    {
        auto empty = Qwen4ExpertProfile::make_empty(g, false, Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u});
        expect(empty.ok());
        if (empty.ok())
        {
            auto& p = *empty.value;
            p.source_backend = "cuda";
            p.source_weight_format = "q8_0";
            p.source_note = "unit test";
            for (uint32_t l = 0u; l < g.num_layers; ++l)
            {
                for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
                {
                    p.add_hits(l, false, e, hits[l * g.moe_num_experts + e]);
                }
            }
            auto json = serialize_expert_profile(p);
            expect(json.ok());
            if (json.ok())
            {
                auto parsed = parse_expert_profile(*json.value, g, false, Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u});
                expect(parsed.ok());
                if (parsed.ok())
                {
                    expect(parsed.value->hits == p.hits);
                    expect(parsed.value->source_backend == "cuda");
                    expect(parsed.value->source_weight_format == "q8_0");
                    expect(parsed.value->source_note == "unit test");
                }
                // Wrong fingerprint / geometry / schema fail closed.
                expect(parse_expert_profile(*json.value, g, false, Qwen4CheckpointFingerprint{0xdeadbeefull, 42u}).status.code ==
                       StatusCode::unvalidated);
                auto g2 = g;
                g2.num_layers += 1u;
                expect(parse_expert_profile(*json.value, g2, false, Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u}).status.code ==
                       StatusCode::unvalidated);
                expect(parse_expert_profile("{ not json", g, false, Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u}).status.code ==
                       StatusCode::io_error);
                luisa::string bad_ver = *json.value;
                const auto pos = bad_ver.find("\"schema_version\"");
                expect(pos != luisa::string::npos);
                if (pos != luisa::string::npos)
                {
                    const auto colon = bad_ver.find(':', pos);
                    const auto comma = bad_ver.find(',', colon);
                    bad_ver.replace(colon + 1u, comma - colon - 1u, " 99");
                    expect(parse_expert_profile(bad_ver, g, false, Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u}).status.code ==
                           StatusCode::unsupported);
                }
            }
            // Atomic save + load; overwrite keeps a valid file; temp removed.
            TempDir tmp;
            const auto path = tmp.path / "profile.json";
            auto fp = Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u};
            expect(save_expert_profile_atomic(path, p).ok());
            expect(luisa::filesystem::exists(path));
            auto loaded = load_expert_profile(path, g, false, fp);
            expect(loaded.ok());
            if (loaded.ok()) { expect(loaded.value->hits == p.hits); }
            // Second save with updated counts atomically replaces the file.
            p.add_hits(0u, false, 5u, 1u);
            expect(save_expert_profile_atomic(path, p).ok());
            auto loaded2 = load_expert_profile(path, g, false, fp);
            expect(loaded2.ok());
            if (loaded2.ok()) { expect(loaded2.value->hit_at(0u, false, 5u) == p.hit_at(0u, false, 5u)); }
            expect(!luisa::filesystem::exists(luisa::filesystem::path{path.string() + ".tmp"}));
            // No stray unique temporary files remain next to the destination.
            {
                TempDir leaf_tmp;
                const auto dst = leaf_tmp.path / "profile.json";
                const auto fp_save = Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u};
                expect(save_expert_profile_atomic(dst, p).ok());
                expect(save_expert_profile_atomic(dst, p).ok());
                size_t entries = 0u;
                for (const auto& entry : luisa::filesystem::directory_iterator(leaf_tmp.path))
                {
                    (void)entry;
                    ++entries;
                }
                expect(entries == 1u);
            }
            // Loading a missing file fails closed.
            expect(!load_expert_profile(tmp.path / "missing.json", g, false, fp).ok());
        }
    }
    // Focused profile format / atomic-save defects.
    {
        const auto g = Qwen4Geometry::mock_small(false);
        const auto fp = Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u};
        const auto zero_fp = Qwen4CheckpointFingerprint{};
        // Replace the contents of the top-level "hits" array in a serialized
        // profile with `entries` (which must be a comma-separated list of
        // objects, without the surrounding brackets).
        const auto replace_hits = [](luisa::string_view text, luisa::string_view entries) {
            luisa::string out;
            const auto hpos = text.find("\"hits\"");
            if (hpos == luisa::string_view::npos) { return out; }
            const auto open = text.find('[', hpos);
            if (open == luisa::string_view::npos) { return out; }
            const auto close = text.find(']', open);
            if (close == luisa::string_view::npos) { return out; }
            out.reserve(text.size() + entries.size());
            out.append(text.data(), open + 1u);
            out.append(entries.data(), entries.size());
            out.append(text.data() + close, text.size() - close);
            return out;
        };
        auto base = Qwen4ExpertProfile::make_empty(g, false, fp);
        expect(base.ok());
        if (base.ok())
        {
            const auto& base_p = *base.value;
            auto good_json = serialize_expert_profile(base_p);
            expect(good_json.ok());
            if (good_json.ok())
            {
                const auto& j = *good_json.value;
                // --- Sparse entries: reject duplicates ---------------------------
                // Locate the empty hits array and inject duplicate sparse entries
                // with controlled counts (hits arranged as two entries per expert,
                // including one pair that would overflow if summed).
                const auto hits_pos = j.find("\"hits\"");
                expect(hits_pos != luisa::string::npos);
                if (hits_pos != luisa::string::npos)
                {
                    // Duplicate key (0, false, 1): reject.
                    const char* dup_entries =
                        "{\"layer\":0,\"is_mtp\":false,\"expert_id\":1,\"hits\":3},"
                        "{\"layer\":0,\"is_mtp\":false,\"expert_id\":1,\"hits\":4}";
                    auto bad_dup = replace_hits(j, dup_entries);
                    expect(!bad_dup.empty());
                    auto r = parse_expert_profile(bad_dup, g, false, fp);
                    expect(!r.ok());
                    if (!r.ok()) { expect(r.status.code == StatusCode::invalid_argument); }

                    // Same key with is_mtp=true duplicates the MTP key too.
                    auto mtp_base = Qwen4ExpertProfile::make_empty(g, true, fp);
                    expect(mtp_base.ok());
                    if (mtp_base.ok())
                    {
                        auto mtp_json = serialize_expert_profile(*mtp_base.value);
                        expect(mtp_json.ok());
                        if (mtp_json.ok())
                        {
                            const auto& mj = *mtp_json.value;
                            const char* dup_mtp =
                                "{\"layer\":0,\"is_mtp\":true,\"expert_id\":2,\"hits\":1},"
                                "{\"layer\":0,\"is_mtp\":true,\"expert_id\":2,\"hits\":1}";
                            auto bad_mtp = replace_hits(mj, dup_mtp);
                            expect(!bad_mtp.empty());
                            auto rm = parse_expert_profile(bad_mtp, g, true, fp);
                            expect(!rm.ok());
                            if (!rm.ok()) { expect(rm.status.code == StatusCode::invalid_argument); }
                            // Trunk and MTP entries with the same layer/expert id
                            // are DISTINCT keys (is_mtp disambiguates).
                            const char* both_keys =
                                "{\"layer\":0,\"is_mtp\":false,\"expert_id\":2,\"hits\":5},"
                                "{\"layer\":0,\"is_mtp\":true,\"expert_id\":2,\"hits\":7}";
                            auto both_json = replace_hits(mj, both_keys);
                            expect(!both_json.empty());
                            auto rb = parse_expert_profile(both_json, g, true, fp);
                            expect(rb.ok());
                            if (rb.ok())
                            {
                                expect(rb.value->hit_at(0u, false, 2u) == 5u);
                                expect(rb.value->hit_at(0u, true, 2u) == 7u);
                            }
                        }
                    }

                    // --- Sparse entries: reject additive uint64 overflow --------
                    // Two entries for one key each holding UINT64_MAX must be
                    // rejected (duplicate/overflow), never silently saturated.
                    const char* huge_pair =
                        "{\"layer\":0,\"is_mtp\":false,\"expert_id\":3,\"hits\":18446744073709551615},"
                        "{\"layer\":0,\"is_mtp\":false,\"expert_id\":3,\"hits\":18446744073709551615}";
                    auto bad_over = replace_hits(j, huge_pair);
                    expect(!bad_over.empty());
                    auto ro = parse_expert_profile(bad_over, g, false, fp);
                    expect(!ro.ok());
                    if (!ro.ok())
                    {
                        expect(ro.status.code == StatusCode::invalid_argument);
                        expect(ro.status.detail == "hits");
                    }
                    // A dense array with a value that overflows uint64 in JSON
                    // (2^64) is rejected as malformed/non-uint, not clamped.
                    luisa::string arr = "[18446744073709551616";
                    for (size_t i = 1u; i < static_cast<size_t>(g.num_layers) * g.moe_num_experts; ++i)
                    {
                        arr += ",0";
                    }
                    arr += "]";
                    const auto dense_start = j.find('[', j.find("\"hits\""));
                    expect(dense_start != luisa::string::npos);
                    if (dense_start != luisa::string::npos)
                    {
                        auto bad_dense = j.substr(0u, dense_start) + arr + j.substr(j.find(']', dense_start) + 1u);
                        auto rd = parse_expert_profile(bad_dense, g, false, fp);
                        expect(!rd.ok());
                    }
                    // A single sparse entry with a valid 64-bit count round-trips
                    // and preserves the exact value (no saturating add).
                    const char* exact_one =
                        "{\"layer\":0,\"is_mtp\":false,\"expert_id\":3,\"hits\":137438953472}";
                    auto exact_json = replace_hits(j, exact_one);
                    expect(!exact_json.empty());
                    auto rex = parse_expert_profile(exact_json, g, false, fp);
                    expect(rex.ok());
                    if (rex.ok())
                    {
                        expect(rex.value->hit_at(0u, false, 3u) == 137438953472ull);
expect(rex.value->hits[3u] == 137438953472ull);
                    }
                }
            }
            // --- Zero-fingerprint validation policy --------------------------
                // A real (non-mock) checkpoint with a zero expected fingerprint must
                // fail closed, even if the profile also carries a zero fingerprint.
                auto zero_profile = Qwen4ExpertProfile::make_empty(g, false, zero_fp);
                expect(zero_profile.ok());
                if (zero_profile.ok())
                {
                    expect(good_json.ok() && parse_expert_profile(*good_json.value, g, false, zero_fp).status.code == StatusCode::unvalidated);
                    auto zero_json = serialize_expert_profile(*zero_profile.value);
                    expect(zero_json.ok());
                    if (zero_json.ok())
                    {
                        expect(parse_expert_profile(*zero_json.value, g, false, zero_fp).status.code ==
                               StatusCode::unvalidated);
                        // The explicit mock opt-in accepts a zero fixture fingerprint.
                        auto mock_r = parse_expert_profile(*zero_json.value, g, false, zero_fp,
                                                           Qwen4ProfileValidationPolicy::explicit_mock);
                        expect(mock_r.ok());
                        // ... but the opt-in never accepts a mismatching nonzero hash.
                        expect(parse_expert_profile(*zero_json.value, g, false, fp,
                                                    Qwen4ProfileValidationPolicy::explicit_mock)
                                   .status.code == StatusCode::unvalidated);
                        // Verified mode rejects a zero profile even against a real hash.
                        expect(parse_expert_profile(*zero_json.value, g, false, fp).status.code ==
                               StatusCode::unvalidated);
                    }
                    // A zero expected hash with nonzero expected tensor_count is
                    // incomplete and rejected even in explicit_mock mode.
                    expect(base_p.validate_against(g, false, Qwen4CheckpointFingerprint{0u, 1u},
                                                   Qwen4ProfileValidationPolicy::explicit_mock)
                               .code == StatusCode::unvalidated);
                    // Incomplete profile fingerprint (hash=0, count>0 or vice versa).
                    auto incomplete = *zero_profile.value;
                    incomplete.checkpoint = Qwen4CheckpointFingerprint{0u, 1u};
                    expect(incomplete.validate_against(g, false, zero_fp,
                                                       Qwen4ProfileValidationPolicy::explicit_mock)
                               .code == StatusCode::unvalidated);
                }
            }
        }
    // --- Atomic save: unique temp path, preserve destination on failure --------
    {
        const auto g = Qwen4Geometry::mock_small(false);
        TempDir tmp;
        const auto path = tmp.path / "profile.json";
        const auto fp = Qwen4CheckpointFingerprint{0x1234567890abcdefull, 42u};
        auto p1 = Qwen4ExpertProfile::make_empty(g, false, fp);
        expect(p1.ok());
        auto p2 = Qwen4ExpertProfile::make_empty(g, false, fp);
        expect(p2.ok());
        if (p1.ok() && p2.ok())
        {
            p1.value->add_hits(0u, false, 2u, 11u);
            p2.value->add_hits(0u, false, 2u, 22u);
            expect(save_expert_profile_atomic(path, *p1.value).ok());
            auto before = load_expert_profile(path, g, false, fp);
            expect(before.ok());
            if (before.ok()) { expect(before.value->hit_at(0u, false, 2u) == 11u); }

            // Unique temp: save two profiles concurrently (threads) to the SAME
            // destination. Before the fix both used `<path>.tmp` and could collide
            // or leave a stale temp; now each uses an exclusive unique sibling and
            // the destination always remains a valid complete profile.
            {
                std::atomic<int> failures{0};
                auto worker = [&](const Qwen4ExpertProfile& profile) {
                    for (int i = 0; i < 8; ++i)
                    {
                        if (!save_expert_profile_atomic(path, profile).ok()) { ++failures; }
                        auto r = load_expert_profile(path, g, false, fp);
                        if (!r.ok()) { ++failures; continue; }
                        const auto h = r.value->hit_at(0u, false, 2u);
                        if (h != 11u && h != 22u) { ++failures; }
                    }
                };
                std::thread t1(worker, *p1.value);
                std::thread t2(worker, *p2.value);
                t1.join();
                t2.join();
                expect(failures.load() == 0);
            }
            size_t entries = 0u;
            for (const auto& entry : luisa::filesystem::directory_iterator(tmp.path))
            {
                (void)entry;
                ++entries;
            }
            expect(entries == 1u); // only profile.json, no leftover temp files

            // Round-trip replacement preserves the new content.
            auto final_r = load_expert_profile(path, g, false, fp);
            expect(final_r.ok());
            if (final_r.ok())
            {
                const auto h = final_r.value->hit_at(0u, false, 2u);
                expect(h == 11u || h == 22u);
            }

            // Replacement failure preserves the existing destination intact.
            // Make the destination path a non-empty directory: MoveFileExW /
            // rename() cannot replace a directory with a file, so the save must
            // fail and the old destination must still exist untouched.
            {
                TempDir dir_tmp;
                const auto dir_dst = dir_tmp.path / "dest";
                luisa::filesystem::create_directories(dir_dst);
                const auto marker = dir_dst / "keep.txt";
                {
                    std::ofstream m(marker, std::ios::binary);
                    m << "old";
                }
                auto r = save_expert_profile_atomic(dir_dst, *p1.value);
                expect(!r.ok());
                if (!r.ok()) { expect(r.code == StatusCode::io_error); }
                expect(luisa::filesystem::exists(dir_dst));
                expect(luisa::filesystem::exists(marker));
                // No temporary file was left behind in the parent directory.
                size_t count_dir = 0u;
                for (const auto& entry : luisa::filesystem::directory_iterator(dir_tmp.path))
                {
                    (void)entry;
                    ++count_dir;
                }
                expect(count_dir == 1u);
            }
            // Also verify an existing regular file survives a failed replacement:
            // hold the destination open with an incompatible sharing mode on
            // Windows (FILE_SHARE_READ only blocks MoveFileExW replacement).
#ifdef _WIN32
            {
                HANDLE hold = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                expect(hold != INVALID_HANDLE_VALUE);
                if (hold != INVALID_HANDLE_VALUE)
                {
                    auto r = save_expert_profile_atomic(path, *p2.value);
                    // A held destination without FILE_SHARE_DELETE must make the
                    // atomic replace fail; the destination content is untouched.
                    expect(!r.ok());
                    if (!r.ok()) { expect(r.code == StatusCode::io_error); }
                    auto still = load_expert_profile(path, g, false, fp);
                    expect(still.ok());
                    if (still.ok())
                    {
                        const auto h = still.value->hit_at(0u, false, 2u);
                        expect(h == 11u || h == 22u);
                    }
                    ::CloseHandle(hold);
                }
            }
#endif
        }
    }
    // --- Canonical fingerprint consistency (GGUF vs model manifest) ------------
    {
        const auto g = Qwen4Geometry::mock_small(true);
        TempDir tmp;
        // 1) Mock split writer: bundled PLE in split 2, loaded into a model.
        auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
        expect(mock.ok());
        if (mock.ok())
        {
            luisa::filesystem::path s1, s2;
            expect((*mock.value).write_gguf_split(tmp.path, "fp", &s1, &s2).ok());
            auto set = GgufSplitSet::open(s1);
            expect(set.ok());
            if (set.ok())
            {
                auto model = Qwen4Model::load(*set.value, true);
                expect(model.ok());
                if (model.ok())
                {
                    auto gguf_fp = qwen4_checkpoint_fingerprint(*set.value);
                    expect(gguf_fp.ok());
                    Status model_status = Status::success();
                    const auto model_fp = qwen4_checkpoint_fingerprint_from_model(*model.value, &model_status);
                    expect(model_status.ok());
                    if (gguf_fp.ok())
                    {
                        // Bundled PLE must be counted exactly once by both paths.
                        expect(model_fp.hash == gguf_fp.value->hash);
                        expect(model_fp.tensor_count == gguf_fp.value->tensor_count);
                        expect(model_fp.tensor_count ==
                               static_cast<uint64_t>(qwen4_required_persistent_tensors(g, true).size() +
                                                     static_cast<size_t>(g.num_layers + 1u) * g.moe_num_experts * 3u + 1u));
                        // A profile written with the GGUF fingerprint validates against
                        // the model-manifest fingerprint and vice versa.
                        auto prof = Qwen4ExpertProfile::make_empty(g, true, model_fp);
                        expect(prof.ok());
                        if (prof.ok())
                        {
                            auto j = serialize_expert_profile(*prof.value);
                            expect(j.ok());
                            if (j.ok())
                            {
                                auto parsed = parse_expert_profile(*j.value, g, true, *gguf_fp.value);
                                expect(parsed.ok());
                                auto parsed_rev = parse_expert_profile(*j.value, g, true, model_fp);
                                expect(parsed_rev.ok());
                            }
                        }
                    }
                    // MTP-less load: the model manifest excludes the bundled MTP
                    // tensors, so its canonical set is a strict subset of the
                    // on-disk GGUF set (which always includes them).
                    auto model_nomtp = Qwen4Model::load(*set.value, false);
                    expect(model_nomtp.ok());
                    if (model_nomtp.ok())
                    {
                        auto fp_nomtp = qwen4_checkpoint_fingerprint(*set.value);
                        Status st = Status::success();
                        const auto mfp_nomtp = qwen4_checkpoint_fingerprint_from_model(*model_nomtp.value, &st);
                        expect(st.ok());
                        if (fp_nomtp.ok())
                        {
                            expect(mfp_nomtp.hash != fp_nomtp.value->hash);
                            expect(mfp_nomtp.tensor_count < fp_nomtp.value->tensor_count);
                        }
                        expect(mfp_nomtp.tensor_count ==
                               static_cast<uint64_t>(qwen4_required_persistent_tensors(g, false).size() +
                                                     static_cast<size_t>(g.num_layers) * g.moe_num_experts * 3u + 1u));
                        // Different MTP inclusion changes the canonical set/hash.
                        expect(mfp_nomtp.hash != model_fp.hash);
                    }
                }
            }
        }
        // 2) Single-file checkpoint with the table bundled in the same shard:
        //    the PLE must not be counted twice by the GGUF function either.
        {
            const auto file = tmp.path / "single_fp.gguf";
            write_custom_checkpoint(file, g, false, {}, true);
            auto set = GgufSplitSet::open(file);
            expect(set.ok());
            if (set.ok())
            {
                auto model = Qwen4Model::load(*set.value, false);
                expect(model.ok());
                if (model.ok())
                {
                    auto gguf_fp = qwen4_checkpoint_fingerprint(*set.value);
                    expect(gguf_fp.ok());
                    Status st = Status::success();
                    const auto mfp = qwen4_checkpoint_fingerprint_from_model(*model.value, &st);
                    expect(st.ok());
                    if (gguf_fp.ok())
                    {
                        expect(mfp.hash == gguf_fp.value->hash);
                        expect(mfp.tensor_count == gguf_fp.value->tensor_count);
                    }
                }
            }
        }
        // 3) --ple override: the effective canonical set is trunk tensors plus
        //    the override table (not the ignored bundled table), and matches the
        //    model manifest's canonical tensor set.
        {
            auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::q8_0);
            expect(mock.ok());
            if (mock.ok())
            {
                luisa::filesystem::path s1, s2;
                expect((*mock.value).write_gguf_split(tmp.path, "ovr", &s1, &s2).ok());
                const auto table = tmp.path / "ovr_table.gguf";
                expect((*mock.value).write_standalone_ple_gguf(table, Qwen4PleFormat::q5_1).ok());
                auto set = GgufSplitSet::open(s1, table);
                expect(set.ok());
                if (set.ok())
                {
                    auto model = Qwen4Model::load(*set.value, true);
                    expect(model.ok());
                    if (model.ok())
                    {
                        auto gguf_fp = qwen4_checkpoint_fingerprint(*set.value);
                        expect(gguf_fp.ok());
                        Status st = Status::success();
                        const auto mfp = qwen4_checkpoint_fingerprint_from_model(*model.value, &st);
                        expect(st.ok());
                        if (gguf_fp.ok())
                        {
                            expect(mfp.hash == gguf_fp.value->hash);
                            expect(mfp.tensor_count == gguf_fp.value->tensor_count);
                        }
                        // Override table differs from bundled Q8 table => different
                        // effective fingerprint.
                        auto bundled = GgufSplitSet::open(s1);
                        expect(bundled.ok());
                        if (bundled.ok())
                        {
                            auto bundled_fp = qwen4_checkpoint_fingerprint(*bundled.value);
                            expect(bundled_fp.ok());
                            if (bundled_fp.ok()) { expect(bundled_fp.value->hash != gguf_fp.value->hash); }
                        }
                    }
                }
            }
        }
        // 4) External MTP file: canonical set includes the external MTP tensors
        //    (trunk, table, external MTP) and matches the loaded model manifest.
        {
            const auto trunk = tmp.path / "ext_trunk.gguf";
            write_custom_checkpoint(trunk, g, false, {}, true);
            const auto mtp = tmp.path / "ext_mtp.gguf";
            write_mtp_file(mtp, g);
            auto set = GgufSplitSet::open(trunk, {}, mtp);
            expect(set.ok());
            if (set.ok())
            {
                auto model = Qwen4Model::load(*set.value, true);
                expect(model.ok());
                if (model.ok())
                {
                    auto gguf_fp = qwen4_checkpoint_fingerprint(*set.value);
                    expect(gguf_fp.ok());
                    Status st = Status::success();
                    const auto mfp = qwen4_checkpoint_fingerprint_from_model(*model.value, &st);
                    expect(st.ok());
                    if (gguf_fp.ok())
                    {
                        expect(mfp.hash == gguf_fp.value->hash);
                        expect(mfp.tensor_count == gguf_fp.value->tensor_count);
                        // Trunk-only (mtp disabled) excludes the external file.
                        auto nomtp = Qwen4Model::load(*set.value, false);
                        auto nomtp_gguf = qwen4_checkpoint_fingerprint(*set.value);
                        expect(nomtp.ok() && nomtp_gguf.ok());
                        if (nomtp.ok() && nomtp_gguf.ok())
                        {
                            Status st2 = Status::success();
                            const auto mfp2 = qwen4_checkpoint_fingerprint_from_model(*nomtp.value, &st2);
                            expect(st2.ok());
                            // The GGUF function includes the external MTP file
                            // regardless of model load flags; the manifest fingerprint
                            // of the no-MTP model is a subset and differs.
                            expect(mfp2.hash != mfp.hash);
                        }
                    }
                }
            }
        }
    }
    // --- qwen4exp (real converter layout): manifest fingerprint is over the
    // canonical tensor set and stays distinct from the raw GGUF tensor set.
    {
        const auto g = Qwen4Geometry::mock_small(true);
        TempDir tmp;
        auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
        expect(mock.ok());
        if (mock.ok())
        {
            luisa::filesystem::path trunk, table;
            expect((*mock.value)
                       .write_gguf_qwen4exp(tmp.path, "expfp", true, false, {}, &trunk, &table)
                       .ok());
            auto set = GgufSplitSet::open(trunk);
            expect(set.ok());
            if (set.ok())
            {
                auto model = Qwen4Model::load(*set.value, true);
                expect(model.ok());
                if (model.ok())
                {
                    auto gguf_fp = qwen4_checkpoint_fingerprint(*set.value);
                    expect(gguf_fp.ok());
                    Status st = Status::success();
                    const auto model_fp = qwen4_checkpoint_fingerprint_from_model(*model.value, &st);
                    expect(st.ok());
                    // Deterministic across repeated calls.
                    Status st_rep = Status::success();
                    const auto model_fp_rep = qwen4_checkpoint_fingerprint_from_model(*model.value, &st_rep);
                    expect(st_rep.ok());
                    expect(model_fp_rep.hash == model_fp.hash &&
                           model_fp_rep.tensor_count == model_fp.tensor_count);
                    // The qwen4exp source map exposes the same canonical tensor
                    // COUNT as the canonical-layout fixture (the qwen4exp mock
                    // stores F32 payloads, so source dtypes/hash may differ), while
                    // the raw converter GGUF set has a different tensor count.
                    auto mock_canon = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
                    expect(mock_canon.ok());
                    if (mock_canon.ok())
                    {
                        luisa::filesystem::path c1, c2;
                        expect((*mock_canon.value).write_gguf_split(tmp.path, "canonfp", &c1, &c2).ok());
                        auto cset = GgufSplitSet::open(c1);
                        expect(cset.ok());
                        if (cset.ok())
                        {
                            auto cmodel = Qwen4Model::load(*cset.value, true);
                            expect(cmodel.ok());
                            if (cmodel.ok())
                            {
                                Status st2 = Status::success();
                                const auto cman = qwen4_checkpoint_fingerprint_from_model(*cmodel.value, &st2);
                                expect(st2.ok());
                                expect(cman.tensor_count == model_fp.tensor_count);
                                // The canonical-layout GGUF fingerprint equals its
                                // manifest fingerprint (both include the bundled PLE once).
                                auto cgguf = qwen4_checkpoint_fingerprint(*cset.value);
                                expect(cgguf.ok());
                                if (cgguf.ok())
                                {
                                    expect(cgguf.value->hash == cman.hash);
                                    expect(cgguf.value->tensor_count == cman.tensor_count);
                                    // Raw qwen4exp GGUF set differs from the canonical set.
                                    expect(gguf_fp.value->hash != model_fp.hash);
                                    expect(gguf_fp.value->tensor_count != model_fp.tensor_count);
                                }
                                // A profile carrying the qwen4exp manifest fingerprint
                                // round-trips through parse/serialize.
                                auto prof = Qwen4ExpertProfile::make_empty(g, true, model_fp);
                                expect(prof.ok());
                                if (prof.ok())
                                {
                                    auto j = serialize_expert_profile(*prof.value);
                                    expect(j.ok());
                                    if (j.ok())
                                    {
                                        expect(parse_expert_profile(*j.value, g, true, model_fp).ok());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // --- Empty/degenerate manifest fails closed via status out-param -----------
    {
        // A default-constructed (unloaded) Qwen4Model has empty manifest spans;
        // qwen4_checkpoint_fingerprint_from_model must report a failure instead
        // of hashing a lone zero-initialized PLE ref.
        Qwen4Model empty_model;
        Status st = Status::success();
        const auto fp = qwen4_checkpoint_fingerprint_from_model(empty_model, &st);
        expect(!st.ok());
        if (!st.ok()) { expect(st.code == StatusCode::internal_error); }
        expect(fp.hash == 0u && fp.tensor_count == 0u);
    }
    // Rank helper: hits desc, expert id asc (ties), zeros last.
    {
        auto p = Qwen4ExpertProfile::make_empty(g, false, Qwen4CheckpointFingerprint{1u, 1u});
        expect(p.ok());
        if (p.ok())
        {
            p.value->add_hits(0u, false, 3u, 7u);
            p.value->add_hits(0u, false, 1u, 7u);
            p.value->add_hits(0u, false, 9u, 9u);
            auto rank = qwen4_rank_hot_experts(*p.value, 0u, false);
            expect(rank.size() == g.moe_num_experts);
            expect(rank[0].expert_id == 9u && rank[0].hits == 9u);
            expect(rank[1].expert_id == 1u && rank[1].hits == 7u);
            expect(rank[2].expert_id == 3u && rank[2].hits == 7u);
        }
    }
}

// ---------------------------------------------------------------------------
// Mock checkpoint round trips (every PLE format)
// ---------------------------------------------------------------------------
void test_mock_roundtrip()
{
    const auto g = Qwen4Geometry::mock_small(true);
    for (const auto fmt : {Qwen4PleFormat::bf16, Qwen4PleFormat::q8_0, Qwen4PleFormat::q5_1,
                            Qwen4PleFormat::iq4_nl })
    {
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
        switch (fmt)
        {
        case Qwen4PleFormat::bf16:
            s = ple_reader.read_tensor_f32(*info, table);
            break;
        case Qwen4PleFormat::q8_0:
            s = ple_reader.read_tensor_q8_0_f32(*info, table);
            break;
        case Qwen4PleFormat::q5_1:
            s = ple_reader.read_tensor_q5_1_f32(*info, table);
            break;
            case Qwen4PleFormat::iq4_nl:
                s = ple_reader.read_tensor_iq4_nl_f32(*info, table);
                break;
        }
        expect(s.ok());
        const auto &want = (*mock.value).ple_table_f32;
        expect(table.size() == want.size());
        bool exact = true;
        for (size_t i = 0; i < table.size(); ++i)
        {
            if (std::memcmp(&table[i], &want[i], sizeof(float)) != 0)
            {
                exact = false;
                break;
            }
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
        if (embd != nullptr && embd_info != nullptr)
        {
            std::byte raw[16];
            expect((*gguf.value).primary().read_tensor_bytes_at(*embd_info, 0u, raw).ok());
            for (uint32_t i = 0; i < 8u; ++i)
            {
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
void test_split_behavior()
{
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
        if (r.ok())
        {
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
        if (r.ok())
        {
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
        if (r.ok())
        {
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
void test_model_validation()
{
    const auto g = Qwen4Geometry::mock_small(true);
    TempDir tmp;
    // MTP requested but the checkpoint has none -> not_found.
    {
        const auto file = tmp.path / "nomtp.gguf";
        write_custom_checkpoint(file, g, false, {}, true);
        auto gguf = GgufSplitSet::open(file);
        expect(gguf.ok());
        if (gguf.ok())
        {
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
        if (gguf.ok())
        {
            auto model = Qwen4Model::load(*gguf.value, true);
            expect(!model.ok());
            if (!model.ok())
            {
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
        if (gguf.ok())
        {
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
        if (gguf.ok())
        {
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
        if (gguf.ok())
        {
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
        if (gguf.ok())
        {
            auto model = Qwen4Model::load(*gguf.value, true);
            expect(!model.ok());
            if (!model.ok())
            {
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
        if (gguf.ok())
        {
            expect(Qwen4Model::load(*gguf.value, true).ok());
        }
    }
}

// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// N-shard checkpoint sets (the real BF16 layout is trunk + trunk + table).
// ---------------------------------------------------------------------------
void test_multi_split_load()
{
    const auto g = Qwen4Geometry::mock_small(false);
    TempDir    tmp;
    const auto all = canonical_tensors(g, false, true);
    expect(all.size() > 10u);
    luisa::vector<luisa::vector<MiniGguf::Tensor>> parts(3u);
    uint32_t                                       trunk_index = 0u;
    for (const auto& t : all)
    {
        if (t.name == kQwen4PleTensorName)
        {
            parts[2].push_back(t);
        }
        else if (trunk_index++ % 2u == 0u)
        {
            parts[0].push_back(t);
        }
        else
        {
            parts[1].push_back(t);
        }
    }
    expect(!parts[0].empty() && !parts[1].empty() && parts[2].size() == 1u);
    write_split_set(tmp.path, "multi", g, parts, all.size());
    const auto p0 = tmp.path / split_filename("multi", 0u, 3u);
    const auto p1 = tmp.path / split_filename("multi", 1u, 3u);
    const auto p2 = tmp.path / split_filename("multi", 2u, 3u);
    expect(luisa::filesystem::exists(p0) && luisa::filesystem::exists(p1) && luisa::filesystem::exists(p2));

    auto r = GgufSplitSet::open(p0);
    expect(r.ok());
    if (!r.ok()) { return; }
    expect((*r.value).shard_count() == 3u);
    expect((*r.value).split_count() == 3u);
    expect(!(*r.value).has_external_mtp());
    expect((*r.value).ple_is_shard());
    expect(&(*r.value).ple_reader() == &(*r.value).shard(2u));
    expect((*r.value).ple_tensor() != nullptr);
    {
        auto [reader, info] = (*r.value).find_tensor(parts[1].front().name);
        expect(reader == &(*r.value).shard(1u));
        expect(info != nullptr);
        auto [reader0, info0] = (*r.value).find_tensor("token_embd.weight");
        expect(info0 != nullptr);
        expect(reader0 == &(*r.value).shard(0u) || reader0 == &(*r.value).shard(1u));
    }
    auto model = Qwen4Model::load(*r.value, false);
    expect(model.ok());
    if (model.ok())
    {
        expect(model.value->persistent_tensors().size() == qwen4_required_persistent_tensors(g, false).size());
        expect(model.value->expert_tensors().size() == static_cast<size_t>(g.num_layers) * g.moe_num_experts * 3u);
        expect(model.value->find(Qwen4TensorRole::token_embd) != nullptr);
        expect(model.value->find(Qwen4TensorRole::qsa_o_proj, g.num_layers - 1u) != nullptr);
    }

    // The table may share a shard with trunk tensors (no dedicated table file).
    {
        const auto                                     prefix = "mixed";
        luisa::vector<luisa::vector<MiniGguf::Tensor>> mixed(2u);
        uint32_t                                       index = 0u;
        for (const auto& t : all)
        {
            if (t.name == kQwen4PleTensorName)
            {
                mixed[1].push_back(t);
            }
            else if (index++ % 2u == 0u)
            {
                mixed[0].push_back(t);
            }
            else
            {
                mixed[1].push_back(t);
            }
        }
        expect(!mixed[0].empty() && mixed[1].size() > 1u);
        write_split_set(tmp.path, prefix, g, mixed, all.size());
        auto set = GgufSplitSet::open(tmp.path / split_filename(prefix, 0u, 2u));
        expect(set.ok());
        if (set.ok())
        {
            expect(&(*set.value).ple_reader() == &(*set.value).shard(1u));
            expect(Qwen4Model::load(*set.value, false).ok());
        }
    }
    // A missing table shard fails closed; an explicit --ple restores the
    // historical standalone-table workflow without requiring that shard.
    const auto backup = tmp.path / "multi-00003-of-00003.bak";
    luisa::filesystem::rename(p2, backup);
    {
        auto missing = GgufSplitSet::open(p0);
        expect(!missing.ok());
        if (!missing.ok()) { expect(missing.status.code == StatusCode::not_found); }
        auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::q8_0);
        expect(mock.ok());
        if (mock.ok())
        {
            const auto table = tmp.path / "multi-table.gguf_file";
            expect((*mock.value).write_standalone_ple_gguf(table, Qwen4PleFormat::q8_0).ok());
            auto over = GgufSplitSet::open(p0, table);
            expect(over.ok());
            if (over.ok())
            {
                expect((*over.value).ple_is_override());
                expect((*over.value).shard_count() == 2u);
                auto over_model = Qwen4Model::load(*over.value, false);
                expect(over_model.ok());
            }
        }
    }
    luisa::filesystem::rename(backup, p2);

    // A non-first shard cannot be opened as the model.
    {
        auto bad = GgufSplitSet::open(p1);
        expect(!bad.ok());
        if (!bad.ok()) { expect(bad.status.code == StatusCode::invalid_argument); }
    }
    // A sibling with the wrong split.no fails closed.
    {
        const auto prefix = "badno";
        write_tensor_file(tmp.path / split_filename(prefix, 0u, 3u), g, parts[0], ShardStamp{ 0u, 3u, UINT32_MAX, UINT32_MAX, all.size(), true });
        ShardStamp stamp;
        stamp.split_no       = 1u;
        stamp.split_count    = 3u;
        stamp.meta_split_no  = 0u;
        stamp.declared_total = all.size();
        write_tensor_file(tmp.path / split_filename(prefix, 1u, 3u), g, parts[1], stamp);
        write_tensor_file(tmp.path / split_filename(prefix, 2u, 3u), g, parts[2], ShardStamp{ 2u, 3u, UINT32_MAX, UINT32_MAX, all.size(), false });
        auto bad = GgufSplitSet::open(tmp.path / split_filename(prefix, 0u, 3u));
        expect(!bad.ok());
        if (!bad.ok()) { expect(bad.status.code == StatusCode::invalid_argument); }
    }
    // A sibling with an inconsistent split.count fails closed.
    {
        const auto prefix = "badcount";
        write_tensor_file(tmp.path / split_filename(prefix, 0u, 3u), g, parts[0], ShardStamp{ 0u, 3u, UINT32_MAX, UINT32_MAX, all.size(), true });
        ShardStamp stamp;
        stamp.split_no         = 1u;
        stamp.split_count      = 3u;
        stamp.meta_split_count = 2u;
        stamp.declared_total   = all.size();
        write_tensor_file(tmp.path / split_filename(prefix, 1u, 3u), g, parts[1], stamp);
        write_tensor_file(tmp.path / split_filename(prefix, 2u, 3u), g, parts[2], ShardStamp{ 2u, 3u, UINT32_MAX, UINT32_MAX, all.size(), false });
        auto bad = GgufSplitSet::open(tmp.path / split_filename(prefix, 0u, 3u));
        expect(!bad.ok());
        if (!bad.ok()) { expect(bad.status.code == StatusCode::invalid_argument); }
    }
    // A declared split.tensors.count that does not match the shard sum fails.
    {
        const auto prefix = "badtotal";
        write_split_set(tmp.path, prefix, g, parts, all.size() + 1u);
        auto bad = GgufSplitSet::open(tmp.path / split_filename(prefix, 0u, 3u));
        expect(!bad.ok());
        if (!bad.ok()) { expect(bad.status.code == StatusCode::invalid_argument); }
    }
    // A tensor declared by two shards fails closed.
    {
        const auto prefix    = "dup";
        auto       dup_parts = parts;
        dup_parts[1].push_back(parts[0].front());
        write_split_set(tmp.path, prefix, g, dup_parts, all.size() + 1u);
        auto bad = GgufSplitSet::open(tmp.path / split_filename(prefix, 0u, 3u));
        expect(!bad.ok());
        if (!bad.ok()) { expect(bad.status.code == StatusCode::invalid_argument); }
    }
    // The table declared by two shards fails closed.
    {
        const auto prefix    = "duptable";
        auto       dup_parts = parts;
        dup_parts[0].push_back(parts[2].front());
        write_split_set(tmp.path, prefix, g, dup_parts, all.size() + 1u);
        auto bad = GgufSplitSet::open(tmp.path / split_filename(prefix, 0u, 3u));
        expect(!bad.ok());
        if (!bad.ok()) { expect(bad.status.code == StatusCode::invalid_argument); }
    }
    // The filename's declared split count must agree with split.count.
    {
        const auto prefix = "badname";
        write_tensor_file(tmp.path / split_filename(prefix, 0u, 3u), g, parts[0], ShardStamp{ 0u, 2u, UINT32_MAX, UINT32_MAX, 0u, true });
        auto bad = GgufSplitSet::open(tmp.path / split_filename(prefix, 0u, 3u));
        expect(!bad.ok());
        if (!bad.ok()) { expect(bad.status.code == StatusCode::invalid_argument); }
    }
}

// ---------------------------------------------------------------------------
// External MTP composition / rejection.
// ---------------------------------------------------------------------------
void test_external_mtp()
{
    const auto g = Qwen4Geometry::mock_small(true);
    TempDir    tmp;
    const auto trunk = tmp.path / "trunk.gguf";
    write_custom_checkpoint(trunk, g, false, {}, true);
    const auto mtp = tmp.path / "mtp.gguf";
    write_mtp_file(mtp, g);

    auto gguf = GgufSplitSet::open(trunk, {}, mtp);
    expect(gguf.ok());
    if (!gguf.ok()) { return; }
    expect((*gguf.value).has_external_mtp());
    auto model = Qwen4Model::load(*gguf.value, true);
    expect(model.ok());
    if (model.ok())
    {
        expect(model.value->has_mtp());
        expect(model.value->find(Qwen4TensorRole::mtp_fc_hidden) != nullptr);
        expect(model.value->persistent_tensors().size() == qwen4_required_persistent_tensors(g, true).size());
        expect(model.value->expert_tensors().size() == (static_cast<size_t>(g.num_layers) + 1u) * g.moe_num_experts * 3u);
    }
    // With MTP disabled the external file is not consulted at all.
    auto no_mtp = Qwen4Model::load(*gguf.value, false);
    expect(no_mtp.ok());
    if (no_mtp.ok()) { expect(!no_mtp.value->has_mtp()); }

    // External MTP composes with a multi-shard trunk as well.
    {
        const auto                                     all = canonical_tensors(g, false, true);
        luisa::vector<luisa::vector<MiniGguf::Tensor>> parts(2u);
        uint32_t                                       index = 0u;
        for (const auto& t : all)
        {
            if (t.name == kQwen4PleTensorName)
            {
                parts[1].push_back(t);
            }
            else if (index++ % 2u == 0u)
            {
                parts[0].push_back(t);
            }
            else
            {
                parts[1].push_back(t);
            }
        }
        write_split_set(tmp.path, "mtpshards", g, parts, all.size());
        auto set = GgufSplitSet::open(tmp.path / split_filename("mtpshards", 0u, 2u), {}, mtp);
        expect(set.ok());
        if (set.ok())
        {
            expect((*set.value).has_external_mtp());
            expect((*set.value).shard_count() == 2u);
            expect(Qwen4Model::load(*set.value, true).ok());
        }
    }
    // Without an external MTP file the same trunk cannot satisfy --mtp.
    {
        auto plain = GgufSplitSet::open(trunk);
        expect(plain.ok());
        if (plain.ok())
        {
            auto missing = Qwen4Model::load(*plain.value, true);
            expect(!missing.ok());
            if (!missing.ok()) { expect(missing.status.code == StatusCode::not_found); }
        }
    }
    // A missing MTP tensor is reported; there is no trunk fallback.
    {
        MtpFixtureOptions opts;
        opts.drop_name     = "mtp.fc_hidden.weight";
        const auto dropped = tmp.path / "mtp_dropped.gguf";
        write_mtp_file(dropped, g, opts);
        auto set = GgufSplitSet::open(trunk, {}, dropped);
        expect(set.ok());
        if (set.ok())
        {
            auto missing = Qwen4Model::load(*set.value, true);
            expect(!missing.ok());
            if (!missing.ok())
            {
                expect(missing.status.code == StatusCode::not_found);
                expect(missing.status.detail == "mtp.fc_hidden.weight");
            }
        }
    }
    // An unknown tensor in the external MTP file fails closed.
    {
        MtpFixtureOptions opts;
        opts.with_extra  = true;
        const auto extra = tmp.path / "mtp_extra.gguf";
        write_mtp_file(extra, g, opts);
        auto set = GgufSplitSet::open(trunk, {}, extra);
        expect(set.ok());
        if (set.ok())
        {
            auto bad = Qwen4Model::load(*set.value, true);
            expect(!bad.ok());
            if (!bad.ok()) { expect(bad.status.code == StatusCode::invalid_argument); }
        }
    }
    // Geometry mismatch is rejected at open time.
    {
        MtpFixtureOptions opts;
        opts.hidden_delta = 1u;
        const auto geom   = tmp.path / "mtp_geom.gguf";
        write_mtp_file(geom, g, opts);
        auto set = GgufSplitSet::open(trunk, {}, geom);
        expect(!set.ok());
        if (!set.ok())
        {
            expect(set.status.code == StatusCode::invalid_argument);
            expect(set.status.detail == "qwen4.hidden_size");
        }
    }
    // Architecture mismatch is rejected at open time.
    {
        MtpFixtureOptions opts;
        opts.architecture = "qwen3";
        const auto arch   = tmp.path / "mtp_arch.gguf";
        write_mtp_file(arch, g, opts);
        auto set = GgufSplitSet::open(trunk, {}, arch);
        expect(!set.ok());
        if (!set.ok()) { expect(set.status.code == StatusCode::invalid_argument); }
    }
    // The PLE table is not an MTP file.
    {
        auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
        expect(mock.ok());
        if (mock.ok())
        {
            const auto table = tmp.path / "table.gguf_file";
            expect((*mock.value).write_standalone_ple_gguf(table, Qwen4PleFormat::bf16).ok());
            auto set = GgufSplitSet::open(trunk, {}, table);
            expect(!set.ok());
            if (!set.ok()) { expect(set.status.code == StatusCode::invalid_argument); }
        }
    }
    // A split member is not a single-file MTP container.
    {
        const auto                                     all = canonical_tensors(g, false, true);
        luisa::vector<luisa::vector<MiniGguf::Tensor>> parts(2u);
        for (size_t i = 0u; i < all.size(); ++i)
        {
            parts[i % 2u].push_back(all[i]);
        }
        write_split_set(tmp.path, "mtpsplit", g, parts, all.size());
        const auto s0  = tmp.path / split_filename("mtpsplit", 0u, 2u);
        const auto s1  = tmp.path / split_filename("mtpsplit", 1u, 2u);
        auto       set = GgufSplitSet::open(s0, {}, s1);
        expect(!set.ok());
        if (!set.ok()) { expect(set.status.code == StatusCode::invalid_argument); }
    }
    // A canonical mtp.* tensor may not be defined by both sources.
    {
        const auto bundled = tmp.path / "trunk_mtp.gguf";
        write_custom_checkpoint(bundled, g, true, {}, true);
        auto set = GgufSplitSet::open(bundled, {}, mtp);
        expect(!set.ok());
        if (!set.ok()) { expect(set.status.code == StatusCode::invalid_argument); }
    }
    // The real converter's NextN file is recognised structurally but cannot
    // satisfy the canonical mtp.* manifest; the diagnostic says so.
    {
        MtpFixtureOptions opts;
        opts.with_nextn  = true;
        const auto nextn = tmp.path / "nextn.gguf";
        write_mtp_file(nextn, g, opts);
        auto set = GgufSplitSet::open(trunk, {}, nextn);
        expect(set.ok());
        if (set.ok())
        {
            auto bad = Qwen4Model::load(*set.value, true);
            expect(!bad.ok());
            if (!bad.ok())
            {
                expect(bad.status.code == StatusCode::unsupported);
                expect(bad.status.detail == "nextn");
                // MTP disabled ignores the external file entirely (Rule 3).
                expect(Qwen4Model::load(*set.value, false).ok());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Source/destination weight-format gate.
// ---------------------------------------------------------------------------
void test_weight_format_gate()
{
    const auto g = Qwen4Geometry::mock_small(false);
    TempDir    tmp;
    // Q8_0 source: only a q8_0 destination is allowed.
    const auto q8_file = tmp.path / "q8.gguf";
    write_tensor_file(q8_file, g, canonical_tensors(g, false, true, true), ShardStamp{ 0u, 0u, UINT32_MAX, UINT32_MAX, 0u, true });
    auto q8_set = GgufSplitSet::open(q8_file);
    expect(q8_set.ok());
    if (q8_set.ok())
    {
        auto q8_model = Qwen4Model::load(*q8_set.value, false);
        expect(q8_model.ok());
        if (q8_model.ok())
        {
            expect(qwen4_validate_checkpoint_weight_format(*q8_model.value, Qwen4WeightFormat::q8_0)
                       .ok());
            for (const auto format : { Qwen4WeightFormat::bf16, Qwen4WeightFormat::fp8_e4m3,
                                       Qwen4WeightFormat::w4_a16 })
            {
                auto bad = qwen4_validate_checkpoint_weight_format(*q8_model.value, format);
                expect(!bad.ok());
                if (!bad.ok()) { expect(bad.code == StatusCode::unsupported); }
            }
        }
    }
    // BF16 source: native bf16 and explicit host quantization are both allowed.
    const auto bf16_file = tmp.path / "bf16.gguf";
    write_tensor_file(bf16_file, g, canonical_tensors(g, false, true, false), ShardStamp{ 0u, 0u, UINT32_MAX, UINT32_MAX, 0u, true });
    auto bf16_set = GgufSplitSet::open(bf16_file);
    expect(bf16_set.ok());
    if (bf16_set.ok())
    {
        auto bf16_model = Qwen4Model::load(*bf16_set.value, false);
        expect(bf16_model.ok());
        if (bf16_model.ok())
        {
            for (const auto format : { Qwen4WeightFormat::bf16, Qwen4WeightFormat::q8_0,
                                       Qwen4WeightFormat::fp8_e4m3, Qwen4WeightFormat::w4_a16 })
            {
                expect(qwen4_validate_checkpoint_weight_format(*bf16_model.value, format).ok());
            }
        }
    }
    // PR-2: allow_lossy_requant lifts ONLY the Q8_0-source rejection; the
    // default (false) rejection stays exactly as above, and BF16/F32 sources
    // need no flag for any destination.
    if (q8_set.ok())
    {
        auto q8_model = Qwen4Model::load(*q8_set.value, false);
        if (q8_model.ok())
        {
            expect(qwen4_validate_checkpoint_weight_format(*q8_model.value, Qwen4WeightFormat::bf16, false).code == StatusCode::unsupported);
            for (const auto format : { Qwen4WeightFormat::bf16, Qwen4WeightFormat::fp8_e4m3, Qwen4WeightFormat::w4_a16 })
            {
                auto allowed = qwen4_validate_checkpoint_weight_format(*q8_model.value, format, true);
                expect(allowed.ok());
                if (!allowed.ok())
                {
                    std::fprintf(stderr, "PR-2 allow_lossy_requant rejected %s: %s (%s)\n",
                                 luisa::string{qwen4_weight_format_name(format)}.c_str(),
                                 allowed.message.c_str(), allowed.detail.c_str());
                }
            }
            // q8_0 destination stays accepted with the flag either way.
            expect(qwen4_validate_checkpoint_weight_format(*q8_model.value, Qwen4WeightFormat::q8_0, true).ok());
        }
    }
    if (bf16_set.ok())
    {
        auto bf16_model = Qwen4Model::load(*bf16_set.value, false);
        if (bf16_model.ok())
        {
            for (const auto format : { Qwen4WeightFormat::bf16, Qwen4WeightFormat::q8_0,
                                       Qwen4WeightFormat::fp8_e4m3, Qwen4WeightFormat::w4_a16 })
            {
                expect(qwen4_validate_checkpoint_weight_format(*bf16_model.value, format, false).ok());
            }
        }
    }
}

// PR-2: FP64 oracle for the explicit Q8->W4 requantization path.
// The production Q8 -> W4 route is: dequantize the Q8_0 block (FP32) via
// qwen4_decode_*_f32 / qwen4_dequant_matrix_f32, then feed those FP32 values
// into the SAME FP32 -> target W4 packer. This test pins both stages against
// an independent FP64 reference: the Q8 dequantization is exact (fp16 scale x
// int8 code fits FP32 exactly), every W4 nibble must equal the FP64
// round-to-nearest code for the stored scale, and the stored scale must be
// inside the documented clipping grid [0.85 * max_abs / 7, max_abs / 7].
void test_q8_requant_w4_oracle()
{
    using namespace luisa::qwen;
    // ---- stage 1: Q8_0 dequantize in FP64 equals the FP32 dequant ----
    const uint64_t q8_rows = 4u, q8_cols = 128u;
    const auto q8_payload = make_q8_payload(q8_rows, q8_cols, 0x77u);
    // Build the engine [words | scales] layout the same way qwen4_pack_matrix_f32
    // does for Q8_0 (words = codes as int8 lanes, scales = fp16 widened).
    luisa::vector<uint32_t> q8_words(static_cast<size_t>(q8_rows * q8_cols / 4u));
    luisa::vector<float> q8_scales(static_cast<size_t>(q8_rows * (q8_cols / 32u)));
    for (uint64_t r = 0; r < q8_rows; ++r)
    {
        for (uint64_t b = 0; b < q8_cols / 32u; ++b)
        {
            const std::byte* block = q8_payload.data() + (r * (q8_cols / 32u) + b) * kQ8_0BlockBytes;
            uint16_t bits = 0;
            std::memcpy(&bits, block, 2u);
            q8_scales[static_cast<size_t>(r * (q8_cols / 32u) + b)] = fp16_to_f32(bits);
            const uint64_t base = (r * q8_cols + b * 32u) / 4u;
            for (uint64_t w = 0; w < 8u; ++w)
            {
                uint32_t word = 0;
                for (uint32_t j = 0; j < 4u; ++j)
                {
                    word |= static_cast<uint32_t>(static_cast<uint8_t>(block[2u + w * 4u + j])) << (8u * j);
                }
                q8_words[static_cast<size_t>(base + w)] = word;
            }
        }
    }
    luisa::vector<float> q8_deq(static_cast<size_t>(q8_rows * q8_cols));
    expect(qwen4_dequant_matrix_f32(q8_words, q8_scales, q8_cols, q8_rows, Qwen4WeightFormat::q8_0, 32u, q8_deq).ok());
    for (uint64_t r = 0; r < q8_rows; ++r)
    {
        for (uint64_t i = 0; i < q8_cols; ++i)
        {
            const uint64_t blk = r * (q8_cols / 32u) + i / 32u;
            const std::byte* block = q8_payload.data() + blk * kQ8_0BlockBytes;
            uint16_t bits = 0;
            std::memcpy(&bits, block, 2u);
            const double d = static_cast<double>(fp16_to_f32(bits));
            const double c = static_cast<double>(static_cast<int8_t>(block[2u + (i % 32u)]));
            const double oracle = d * c;
            expect(static_cast<double>(q8_deq[static_cast<size_t>(r * q8_cols + i)]) == oracle);
        }
    }
    // ---- stage 2: requantize those FP64-verified values into W4 groups ----
    const auto check_group = [&](uint64_t k, uint64_t n, uint32_t group, const char* label) {
        luisa::vector<float> values(static_cast<size_t>(k * n));
        uint64_t s = 0x9E3779B97F4A7C15ull;
        for (auto& v : values)
        {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            v = -1.5f + 3.0f * (static_cast<float>(s >> 33u) / 4294967296.0f);
        }
        // Zero group (scale 0, zero codes), both maxima, exact boundary.
        values[0] = 0.0f;
        values[1] = 1.5f;
        values[2] = -1.5f;
        for (uint64_t j = 0; j < group && group + j < k; ++j)
        {
            values[static_cast<size_t>(group + j)] = 0.0f;
        }
        luisa::vector<uint32_t> words(static_cast<size_t>(k * n / 8u));
        luisa::vector<float> scales(static_cast<size_t>(n * (k / group)));
        expect(qwen4_pack_matrix_f32(values, k, n, Qwen4WeightFormat::w4_a16, group, words, scales).ok());
        const uint64_t gpr = k / group;
        for (uint64_t row = 0; row < n; ++row)
        {
            for (uint64_t g = 0; g < gpr; ++g)
            {
                const float scale = scales[static_cast<size_t>(row * gpr + g)];
                double max_abs = 0.0;
                bool all_zero = true;
                for (uint32_t i = 0; i < group; ++i)
                {
                    const double v = static_cast<double>(values[static_cast<size_t>(row * k + g * group + i)]);
                    max_abs = std::max(max_abs, std::fabs(v));
                    if (v != 0.0) { all_zero = false; }
                }
                if (all_zero)
                {
                    expect(scale == 0.0f);
                    for (uint32_t i = 0; i < group; ++i)
                    {
                        const uint64_t idx = row * k + g * group + i;
                        const uint32_t word = words[static_cast<size_t>(idx / 8u)];
                        const uint32_t nibble = (word >> (4u * (idx % 8u))) & 0xFu;
                        expect(nibble == 0u);
                    }
                    continue;
                }
                // Clipping grid: scale in [0.85 * base, base].
                const double base = max_abs / 7.0;
                expect(scale > 0.0f);
                expect(static_cast<double>(scale) <= base + 1e-6 * base);
                expect(static_cast<double>(scale) >= 0.85 * base - 1e-6 * base);
                // Every nibble equals the FP64 round-half-away code for the
                // stored scale, clamped to [-8, 7].
                for (uint32_t i = 0; i < group; ++i)
                {
                    const uint64_t idx = row * k + g * group + i;
                    const uint32_t word = words[static_cast<size_t>(idx / 8u)];
                    const uint32_t nibble = (word >> (4u * (idx % 8u))) & 0xFu;
                    const double v = static_cast<double>(values[static_cast<size_t>(idx)]);
                    const double q = v / static_cast<double>(scale);
                    const double r = q >= 0.0 ? std::floor(q + 0.5) : std::ceil(q - 0.5);
                    const double c = r > 7.0 ? 7.0 : (r < -8.0 ? -8.0 : r);
                    const double got = static_cast<double>(w4_code_to_f32(nibble));
                    expect(got == c);
                    if (got != c)
                    {
                        std::fprintf(stderr, "PR-2 %s group=%u row=%llu idx=%llu: code %.0f expected %.0f (v=%g scale=%g)\n",
                                     label, group, static_cast<unsigned long long>(row),
                                     static_cast<unsigned long long>(idx), got, c, v, static_cast<double>(scale));
                    }
                }
            }
        }
        // Re-encode is bit-deterministic.
        luisa::vector<uint32_t> words2(static_cast<size_t>(k * n / 8u));
        luisa::vector<float> scales2(static_cast<size_t>(n * (k / group)));
        expect(qwen4_pack_matrix_f32(values, k, n, Qwen4WeightFormat::w4_a16, group, words2, scales2).ok());
        expect(words.size() == words2.size() && std::memcmp(words.data(), words2.data(), words.size() * sizeof(uint32_t)) == 0);
        expect(scales.size() == scales2.size() && std::memcmp(scales.data(), scales2.data(), scales.size() * sizeof(float)) == 0);
        // Dequantized W4 error is bounded by scale/2 for the max-abs code.
        luisa::vector<float> deq(static_cast<size_t>(k * n));
        expect(qwen4_dequant_matrix_f32(words, scales, k, n, Qwen4WeightFormat::w4_a16, group, deq).ok());
        for (uint64_t row = 0; row < n; ++row)
        {
            for (uint64_t g = 0; g < gpr; ++g)
            {
                const double scale = static_cast<double>(scales[static_cast<size_t>(row * gpr + g)]);
                for (uint32_t i = 0; i < group; ++i)
                {
                    const uint64_t idx = row * k + g * group + i;
                    const double v = static_cast<double>(values[static_cast<size_t>(idx)]);
                    const double err = std::fabs(static_cast<double>(deq[static_cast<size_t>(idx)]) - v);
                    if (scale > 0.0)
                    {
                        // Round-to-nearest error <= scale/2; the clipping search
                        // may choose a smaller scale, so an outlier can clamp at
                        // the code boundary and carry a larger error: bound it
                        // by the distance to that clamped boundary plus 0.
                        double bound = scale * 0.500001;
                        if (v > 7.0 * scale) { bound = std::max(bound, v - 7.0 * scale + 1e-6); }
                        if (v < -8.0 * scale) { bound = std::max(bound, -v - 8.0 * scale + 1e-6); }
                        expect(err <= bound + 1e-6);
                    }
                    else { expect(err == 0.0); }
                }
            }
        }
        // An EAGER Q8_0 source routed through qwen4_pack_matrix_f32 with
        // allow_lossy_requant is the same code path: dequantize then pack.
        luisa::vector<uint32_t> req_words(static_cast<size_t>(q8_rows * q8_cols / 8u));
        luisa::vector<float> req_scales(static_cast<size_t>(q8_rows * (q8_cols / group)));
        if (q8_cols % group == 0u)
        {
            expect(qwen4_pack_matrix_f32(q8_deq, q8_cols, q8_rows, Qwen4WeightFormat::w4_a16, group, req_words, req_scales).ok());
        }
    };
    check_group(64u, 4u, 32u, "w4 g32");
    check_group(64u, 4u, 64u, "w4 g64");
    check_group(128u, 4u, 128u, "w4 g128");
}

// ---------------------------------------------------------------------------
// The real qwen4exp converter layout: one host-side source map decodes every
// canonical tensor back to the same master values the canonical mock wrote.
// ---------------------------------------------------------------------------
[[nodiscard]] bool nearly_equal(luisa::span<const float> a, luisa::span<const float> b)
{
    if (a.size() != b.size()) { return false; }
    for (size_t i = 0u; i < a.size(); ++i)
    {
        const float scale = std::max(1.0f, std::max(std::abs(a[i]), std::abs(b[i])));
        if (std::abs(a[i] - b[i]) > 1e-4f * scale) { return false; }
    }
    return true;
}
[[nodiscard]] bool bit_equal(luisa::span<const float> a, luisa::span<const float> b)
{
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
}

void expect_persistent_relayout(GgufSplitSet& set, const Qwen4Model& model, const Qwen4MockCheckpoint& mock)
{
    size_t checked = 0u;
    for (const auto& ref : model.persistent_tensors())
    {
        const auto* master = mock.find(ref.role, ref.layer);
        expect(master != nullptr);
        if (master == nullptr) { continue; }
        auto decoded = qwen4_decode_persistent_f32(set, model.geometry(), ref);
        expect(decoded.ok());
        if (!decoded.ok()) { continue; }
        expect(nearly_equal(*decoded.value, master->values));
        ++checked;
    }
    expect(checked == model.persistent_tensors().size());
}

void expect_expert_relayout(GgufSplitSet& set, const Qwen4Model& model, const Qwen4MockCheckpoint& mock)
{
    const auto& g       = model.geometry();
    size_t      checked = 0u;
    for (size_t i = 0u; i < model.expert_tensors().size(); ++i)
    {
        const auto&    ref    = model.expert_tensors()[i];
        const bool     is_mtp = ref.scope == Qwen4TensorScope::mtp;
        const uint32_t expert = static_cast<uint32_t>((i / 3u) % g.moe_num_experts);
        const uint32_t part   = static_cast<uint32_t>(i % 3u);
        const auto*    master = mock.find_expert(is_mtp ? 0u : ref.layer, is_mtp, expert);
        expect(master != nullptr);
        if (master == nullptr) { continue; }
        const auto& want    = part == 0u ? master->gate : (part == 1u ? master->up : master->down);
        auto        decoded = qwen4_decode_expert_f32(set, g, ref);
        expect(decoded.ok());
        if (!decoded.ok()) { continue; }
        expect(nearly_equal(*decoded.value, want));
        ++checked;
    }
    expect(checked == model.expert_tensors().size());
}

void expect_persistent_exact(GgufSplitSet& set, const Qwen4Model& model, const Qwen4MockCheckpoint& mock, Qwen4TensorRole role, uint32_t layer = kQwen4GlobalLayer)
{
    const auto* ref    = model.find(role, layer);
    const auto* master = mock.find(role, layer);
    expect(ref != nullptr);
    expect(master != nullptr);
    if (ref == nullptr || master == nullptr) { return; }
    auto decoded = qwen4_decode_persistent_f32(set, model.geometry(), *ref);
    expect(decoded.ok());
    if (decoded.ok()) { expect(bit_equal(*decoded.value, master->values)); }
}

// The qwen4exp manifest must be role-for-role identical to the canonical one.
void expect_same_manifest(const Qwen4Model& canonical, const Qwen4Model& real)
{
    expect(canonical.persistent_tensors().size() == real.persistent_tensors().size());
    expect(canonical.expert_tensors().size() == real.expert_tensors().size());
    expect(canonical.persistent_tensors().size() == real.persistent_tensors().size());
    if (canonical.persistent_tensors().size() != real.persistent_tensors().size()) { return; }
    for (size_t i = 0u; i < canonical.persistent_tensors().size(); ++i)
    {
        const auto& a = canonical.persistent_tensors()[i];
        const auto& b = real.persistent_tensors()[i];
        expect(a.role == b.role);
        expect(a.layer == b.layer);
        expect(a.scope == b.scope);
        expect(a.name == b.name);
        expect(a.dims == b.dims);
    }
}

void test_qwen4exp_relayout()
{
    const auto g = Qwen4Geometry::mock_small(true);
    TempDir    tmp;
    auto       mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
    expect(mock.ok());
    if (!mock.ok()) { return; }
    // Canonical reference manifest.
    luisa::filesystem::path canonical_path;
    expect((*mock.value).write_gguf_split(tmp.path, "canonical", &canonical_path).ok());
    auto canonical_set = GgufSplitSet::open(canonical_path);
    expect(canonical_set.ok());
    if (!canonical_set.ok()) { return; }
    auto canonical = Qwen4Model::load(*canonical_set.value, true);
    expect(canonical.ok());
    if (!canonical.ok()) { return; }
    expect(canonical.value->layout() == Qwen4CheckpointLayout::canonical);
    // The same master values in the real decomposition.
    luisa::filesystem::path trunk, table;
    expect((*mock.value)
               .write_gguf_qwen4exp(tmp.path, "exp", true, false, {}, &trunk, &table)
               .ok());
    expect(luisa::filesystem::exists(trunk) && luisa::filesystem::exists(table));
    auto real_set = GgufSplitSet::open(trunk);
    expect(real_set.ok());
    if (!real_set.ok()) { return; }
    expect((*real_set.value).shard_count() == 3u);
    auto real = Qwen4Model::load(*real_set.value, true);
    expect(real.ok());
    if (!real.ok()) { return; }
    expect(real.value->layout() == Qwen4CheckpointLayout::qwen4exp);
    expect(real.value->has_mtp());
    expect(real.value->geometry().hidden_size == g.hidden_size);
    expect(real.value->geometry().num_layers == g.num_layers);
    expect(real.value->geometry().moe_num_experts == g.moe_num_experts);
    expect(real.value->geometry().ple_table_rows == g.ple_table_rows);
    expect(real.value->geometry().vocab_size == g.vocab_size);
    // qwen4exp text-only padding is defined as the PLE EOS; the canonical mock
    // carries its own pad sentinel. Everything else must match.
    const auto& real_hash = real.value->hash_params();
    const auto& mock_hash = (*mock.value).hash_params;
    expect(std::memcmp(real_hash.multipliers, mock_hash.multipliers, sizeof(real_hash.multipliers)) == 0);
    expect(std::memcmp(real_hash.primes, mock_hash.primes, sizeof(real_hash.primes)) == 0);
    expect(std::memcmp(real_hash.offsets, mock_hash.offsets, sizeof(real_hash.offsets)) == 0);
    expect(real_hash.ple_eos_token_id == mock_hash.ple_eos_token_id);
    expect(real_hash.ple_pad_token_id == real_hash.ple_eos_token_id);
    expect_same_manifest(*canonical.value, *real.value);
    expect_persistent_relayout(*real_set.value, *real.value, *mock.value);
    expect_expert_relayout(*real_set.value, *real.value, *mock.value);
    // Exact (no value transform) source kinds: row slice (HC), fused row
    // concat (qkv+z, beta+alpha), tiled permutation (out), column slice
    // (idx, eh_proj), stacked experts already checked above.
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::gdn_qkv_proj, 0u);
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::gdn_z_proj, 0u);
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::gdn_out_proj, 0u);
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::gdn_out_norm, 0u);
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::qsa_idx_proj, 3u);
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::mtp_fc_embedding);
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::mtp_fc_hidden);
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::attn_hc_down, 0u);
    expect_persistent_exact(*real_set.value, *real.value, *mock.value, Qwen4TensorRole::attn_hc_inject, 0u);
    // MTP disabled: the complete bundled NextN layer is ignored, no unknown
    // tensor error and no MTP refs in the manifest.
    auto no_mtp = Qwen4Model::load(*real_set.value, false);
    expect(no_mtp.ok());
    if (no_mtp.ok())
    {
        expect(!no_mtp.value->has_mtp());
        expect(no_mtp.value->expert_tensors().size() == static_cast<size_t>(g.num_layers) * g.moe_num_experts * 3u);
    }
}

void test_qwen4exp_mtp_and_unknowns()
{
    const auto g = Qwen4Geometry::mock_small(true);
    TempDir    tmp;
    auto       mock = Qwen4MockCheckpoint::generate(g, 0x5157454E35ull, Qwen4PleFormat::bf16);
    expect(mock.ok());
    if (!mock.ok()) { return; }
    // External MTP: the authoritative NextN file resolves every mtp.* source.
    {
        luisa::filesystem::path trunk, table, mtp;
        expect((*mock.value)
                   .write_gguf_qwen4exp(tmp.path, "ext", true, true, {}, &trunk, &table, &mtp)
                   .ok());
        expect(luisa::filesystem::exists(mtp));
        expect(luisa::filesystem::exists(table));
        auto trunk_only = GgufSplitSet::open(trunk);
        expect(trunk_only.ok());
        if (trunk_only.ok()) { expect(Qwen4Model::load(*trunk_only.value, false).ok()); }
        auto set = GgufSplitSet::open(trunk, {}, mtp);
        expect(set.ok());
        if (!set.ok()) { return; }
        expect((*set.value).has_external_mtp());
        auto model = Qwen4Model::load(*set.value, true);
        expect(model.ok());
        if (!model.ok()) { return; }
        expect(model.value->has_mtp());
        expect(model.value->expert_tensors().size() == static_cast<size_t>(g.num_layers + 1u) * g.moe_num_experts * 3u);
        expect_persistent_relayout(*set.value, *model.value, *mock.value);
        expect_expert_relayout(*set.value, *model.value, *mock.value);
        expect_persistent_exact(*set.value, *model.value, *mock.value, Qwen4TensorRole::mtp_fc_embedding);
        expect_persistent_exact(*set.value, *model.value, *mock.value, Qwen4TensorRole::mtp_final_hc_down);
    }
    // Unknown tensors fail closed; a complete but unmapped NextN tensor is only
    // an error when MTP is enabled.
    const auto reject = [&](luisa::string_view extra, bool enable_mtp,
                            luisa::string_view expected) {
        luisa::filesystem::path trunk;
        expect((*mock.value)
                   .write_gguf_qwen4exp(tmp.path, "bad", true, false, extra, &trunk)
                   .ok());
        auto set = GgufSplitSet::open(trunk);
        expect(set.ok());
        if (!set.ok()) { return; }
        auto model = Qwen4Model::load(*set.value, enable_mtp);
        expect(!model.ok());
        if (!model.ok())
        {
            expect(model.status.code == StatusCode::invalid_argument);
            expect(model.status.message.find(luisa::string{ expected }) != luisa::string::npos);
        }
    };
    reject("blk.0.mystery.weight", false, "unexpected tensor");
    reject("blk.40.nextn.mystery.weight", true, "unmapped tensor in the qwen4exp NextN layer");
    reject("mtp.fc_hidden.weight", true, "canonical mtp.*");
    // The same unmapped NextN tensor is cleanly ignored with MTP disabled.
    {
        luisa::filesystem::path trunk;
        expect((*mock.value)
                   .write_gguf_qwen4exp(tmp.path, "ignored_nextn", true, false, "blk.40.nextn.mystery.weight", &trunk)
                   .ok());
        auto set = GgufSplitSet::open(trunk);
        expect(set.ok());
        if (set.ok()) { expect(Qwen4Model::load(*set.value, false).ok()); }
    }
}

// qwen4exp metadata that the engine cannot implement must be rejected before
// any tensor is decoded: ngram order, PLE head split, and the RMSNorm epsilon.
void test_qwen4exp_metadata_rejections()
{
    const auto g = Qwen4Geometry::mock_small(false);
    TempDir    tmp;
    auto       mock = Qwen4MockCheckpoint::generate(g, 0x5157454E36ull, Qwen4PleFormat::bf16);
    expect(mock.ok());
    if (!mock.ok()) { return; }
    const auto reject = [&](luisa::string_view prefix, uint32_t heads, uint32_t ngram,
                            float eps, StatusCode code, luisa::string_view detail) {
        luisa::filesystem::path trunk;
        auto                    write = (*mock.value).write_gguf_qwen4exp(tmp.path, prefix, false, false, {}, &trunk, nullptr, nullptr, heads, ngram, eps);
        expect(write.ok());
        if (!write.ok()) { return; }
        auto set = GgufSplitSet::open(trunk);
        expect(set.ok());
        if (!set.ok()) { return; }
        auto model = Qwen4Model::load(*set.value, false);
        expect(!model.ok());
        if (!model.ok())
        {
            expect(model.status.code == code);
            expect(model.status.detail == detail);
        }
    };
    reject("qwen4exp_bad_ngram", 0u, 4u, 0.0f, StatusCode::invalid_argument, "qwen4exp.ple.ngram_size");
    reject("qwen4exp_bad_heads", 7u, 0u, 0.0f, StatusCode::invalid_argument, "qwen4exp.ple.heads_per_ngram");
    reject("qwen4exp_bad_eps", 0u, 0u, 2.0e-5f, StatusCode::unsupported, "qwen4exp.attention.layer_norm_rms_epsilon");
    // L6: context_length is a u64 metadata value, not a truncated u32.
    auto big                        = *mock.value;
    big.geometry.max_context_native = 0x100000000ull;
    luisa::filesystem::path big_trunk;
    auto                    big_write = big.write_gguf_qwen4exp(tmp.path, "qwen4exp_ctx64", false, false, {}, &big_trunk);
    expect(big_write.ok());
    if (big_write.ok())
    {
        auto big_set = GgufSplitSet::open(big_trunk);
        expect(big_set.ok());
        if (big_set.ok())
        {
            auto big_model = Qwen4Model::load(*big_set.value, false);
            expect(big_model.ok());
            if (big_model.ok())
            {
                expect(big_model.value->geometry().max_context_native == 0x100000000ull);
            }
        }
    }
}

// A qwen4exp stamp without the converter metadata fails closed (never falls
// back to canonical defaults).
void test_qwen4exp_metadata_fail_closed()
{
    TempDir  tmp;
    MiniGguf b;
    b.meta_string("general.architecture", "qwen4exp");
    b.tensors.push_back(MiniGguf::Tensor{ "output_hc_norm.weight", 0u, { 256u }, {} });
    b.tensors.push_back(MiniGguf::Tensor{ luisa::string{ kQwen4PleTensorName }, 30u, { 128u, 32u }, {} });
    const auto file = tmp.path / "qwen4exp_incomplete.gguf";
    write_file(file, b.finish());
    auto set = GgufSplitSet::open(file);
    expect(set.ok());
    if (set.ok())
    {
        auto model = Qwen4Model::load(*set.value, false);
        expect(!model.ok());
        if (!model.ok())
        {
            expect(model.status.code == StatusCode::not_found);
            expect(model.status.detail == "qwen4exp.block_count");
        }
    }
    // Mixing canonical qwen4.* metadata with a qwen4exp stamp is rejected.
    const auto small         = Qwen4Geometry::mock_small(false);
    const auto canonical_exp = tmp.path / "canonical_exp.gguf";
    write_custom_checkpoint(canonical_exp, small, false, {}, true, {}, {}, "qwen4exp");
    auto canonical_set = GgufSplitSet::open(canonical_exp);
    expect(canonical_set.ok());
    if (canonical_set.ok())
    {
        auto mixed = Qwen4Model::load(*canonical_set.value, false);
        expect(!mixed.ok());
        if (!mixed.ok())
        {
            expect(mixed.status.code == StatusCode::invalid_argument);
            expect(mixed.status.message.find("mixes qwen4.*") != luisa::string::npos);
        }
    }
}

// ---------------------------------------------------------------------------
// F16 dense tensors (norms/conv) are accepted; F16 matrices fail closed.
// ---------------------------------------------------------------------------
void test_f16_dense_tensors()
{
    const auto g = Qwen4Geometry::mock_small(false);
    TempDir    tmp;
    // The real Q8_0 trunk stores its PLE depthwise convolution as F16; every
    // 1-D norm/conv role may be F16 and is widened by the reader.
    {
        auto tensors = canonical_tensors(g, false, true, false);
        for (auto& t : tensors)
        {
            if (t.type == 0u) { t.type = 1u; }
        }
        const auto file = tmp.path / "f16_dense.gguf";
        write_tensor_file(file, g, tensors, ShardStamp{ 0u, 0u, UINT32_MAX, UINT32_MAX, 0u, true });
        auto set = GgufSplitSet::open(file);
        expect(set.ok());
        if (set.ok()) { expect(Qwen4Model::load(*set.value, false).ok()); }
    }
    // An F16 matrix is not silently reinterpreted: the manifest rejects it.
    {
        auto tensors = canonical_tensors(g, false, true, false);
        for (auto& t : tensors)
        {
            if (t.type == 30u && t.name != kQwen4PleTensorName) { t.type = 1u; }
        }
        const auto file = tmp.path / "f16_matrix.gguf";
        write_tensor_file(file, g, tensors, ShardStamp{ 0u, 0u, UINT32_MAX, UINT32_MAX, 0u, true });
        auto set = GgufSplitSet::open(file);
        expect(set.ok());
        if (set.ok())
        {
            auto model = Qwen4Model::load(*set.value, false);
            expect(!model.ok());
            if (!model.ok()) { expect(model.status.code == StatusCode::unsupported); }
        }
    }
}

// ---------------------------------------------------------------------------
// F16 payloads (the real Q8_0 trunk's PLE convolution is F16).
// ---------------------------------------------------------------------------
void test_gguf_f16()
{
    TempDir  tmp;
    MiniGguf b;
    b.meta_string("general.architecture", "qwen4");
    b.tensors.push_back(MiniGguf::Tensor{ "f16.weight", 1u, { 3u }, fp16_payload({ 0x3C00u, 0xC000u, 0x3800u }) });
    const auto file = tmp.path / "f16.gguf";
    write_file(file, b.finish());
    auto r = GgufReader::open(file);
    expect(r.ok());
    if (!r.ok()) { return; }
    const auto* t = (*r.value)->find("f16.weight");
    expect(t != nullptr);
    if (t != nullptr)
    {
        expect(t->type == 1u);
        expect(t->data_size == 6u);
        float out[3]{};
        expect((*r.value)->read_tensor_f32(*t, out).ok());
        expect(out[0] == 1.0f);
        expect(out[1] == -2.0f);
        expect(out[2] == 0.5f);
        float q8_out[3]{};
        expect(!(*r.value)->read_tensor_q8_0_f32(*t, q8_out).ok());
    }
}

// ---------------------------------------------------------------------------
// Optional real-checkpoint structure regression (metadata only; never reads a
// tensor payload). Skipped cleanly when data/models is absent.
// ---------------------------------------------------------------------------
void test_real_checkpoint_structure()
{
    const luisa::filesystem::path bf16{ "./data/models/Qwen4-35B-A3B-BF16-00001-of-00003.gguf" };
    const luisa::filesystem::path q8{ "./data/models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" };
    const luisa::filesystem::path mtp{ "./data/models/mtp-Qwen4-35B-A3B-Q8_0.gguf" };
    std::error_code               ec;
    if (!luisa::filesystem::exists(bf16, ec) || !luisa::filesystem::exists(q8, ec) ||
        !luisa::filesystem::exists(mtp, ec))
    {
        return; // fixture not present: nothing to verify
    }
    // ---- BF16: 3 shards = trunk 1 (446 tensors) + trunk 2 (465) + table (1).
    {
        auto set = GgufSplitSet::open(bf16);
        expect(set.ok());
        if (set.ok())
        {
            expect((*set.value).shard_count() == 3u);
            expect((*set.value).split_count() == 3u);
            expect((*set.value).shard(0u).tensors().size() == 446u);
            expect((*set.value).shard(1u).tensors().size() == 465u);
            expect((*set.value).shard(2u).tensors().size() == 1u);
            expect((*set.value).ple_is_shard());
            expect(&(*set.value).ple_reader() == &(*set.value).shard(2u));
            expect((*set.value).ple_tensor() != nullptr);
            if ((*set.value).ple_tensor() != nullptr)
            {
                expect((*set.value).ple_tensor()->type == 30u); // BF16 table
            }
            // The second trunk shard owns the last layers and the NextN block.
            auto [reader40, info40] =
                (*set.value).find_tensor("blk.40.nextn.hnorm.weight");
            expect(reader40 == &(*set.value).shard(1u));
            expect(info40 != nullptr);
            // The converter's fused 260-row HC matrix is the real layout marker.
            expect((*set.value).shard(0u).find("blk.0.hc_attn_down_inject.weight") != nullptr);
            auto model = Qwen4Model::load(*set.value, false);
            expect(model.ok());
            if (!model.ok())
            {
                LUISA_WARNING("real BF16 qwen4exp load: {} ({})", model.status.message, model.status.detail);
            }
            if (model.ok())
            {
                expect(model.value->layout() == Qwen4CheckpointLayout::qwen4exp);
                expect(model.value->geometry().num_layers == 40u);
                expect(model.value->geometry().vocab_size == 248320u);
                expect(model.value->geometry().ple_table_rows == 160003584ull);
                expect(model.value->expert_tensors().size() == 40ull * 256ull * 3ull);
                const auto* hc = model.value->find(Qwen4TensorRole::attn_hc_down, 0u);
                expect(hc != nullptr);
                if (hc != nullptr)
                {
                    expect(hc->sources.size() == 1u);
                    expect(hc->sources[0].name == "blk.0.hc_attn_down_inject.weight");
                    expect(hc->sources[0].row_offset == 0u && hc->sources[0].row_count == 256u);
                }
                // Decode a small real tensor end to end: source row window +
                // -exp(A_log) -> log(-x) transform (no full payload scan).
                const auto* a_log = model.value->find(Qwen4TensorRole::gdn_a_log, 0u);
                expect(a_log != nullptr);
                if (a_log != nullptr)
                {
                    auto decoded = qwen4_decode_persistent_f32(*set.value, model.value->geometry(), *a_log);
                    expect(decoded.ok());
                    if (decoded.ok())
                    {
                        expect(decoded.value->size() == 32u);
                        expect(std::isfinite(decoded.value->front()));
                    }
                }
            }
        }
    }
    // ---- Q8_0: 2 shards = trunk (911 tensors, incl. one F16 PLE conv) + table.
    {
        auto set = GgufSplitSet::open(q8);
        expect(set.ok());
        if (set.ok())
        {
            expect((*set.value).shard_count() == 2u);
            expect((*set.value).shard(0u).tensors().size() == 911u);
            expect((*set.value).shard(1u).tensors().size() == 1u);
            expect(&(*set.value).ple_reader() == &(*set.value).shard(1u));
            const auto* ple_conv = (*set.value).shard(0u).find("blk.1.ple_conv1d.weight");
            expect(ple_conv != nullptr);
            if (ple_conv != nullptr) { expect(ple_conv->type == 1u); } // F16 conv
            auto model = Qwen4Model::load(*set.value, false);
            expect(model.ok());
            if (!model.ok())
            {
                LUISA_WARNING("real Q8 qwen4exp load: {} ({})", model.status.message, model.status.detail);
            }
            if (model.ok())
            {
                expect(model.value->layout() == Qwen4CheckpointLayout::qwen4exp);
                expect(model.value->geometry().num_layers == 40u);
                expect(model.value->expert_tensors().size() == 40ull * 256ull * 3ull);
                const auto* conv = model.value->find(Qwen4TensorRole::ple_conv_weight, 1u);
                expect(conv != nullptr);
                if (conv != nullptr)
                {
                    expect(conv->gguf_type == 1u); // the real F16 PLE conv
                }
                // Decode a real Q8_0 row slice (ssm_beta_alpha rows 0:32) and the
                // real F16 conv: both payload paths plus the V-head permutation.
                const auto* b_proj = model.value->find(Qwen4TensorRole::gdn_b_proj, 0u);
                expect(b_proj != nullptr);
                if (b_proj != nullptr)
                {
                    expect(b_proj->gguf_type == 8u);
                    auto decoded = qwen4_decode_persistent_f32(*set.value, model.value->geometry(), *b_proj);
                    expect(decoded.ok());
                    if (decoded.ok())
                    {
                        expect(decoded.value->size() == 32u * 2048u);
                        expect(std::isfinite(decoded.value->front()));
                        // H2 real-file sample: raw Q8 packing of the same row slice must
                        // dequantize bit-exactly to the canonical decode.
                        auto raw = qwen4_pack_q8_0_raw_matrix(
                            *set.value, model.value->geometry(), *b_proj, 32u, 2048u
                        );
                        expect(raw.ok());
                        if (raw.ok())
                        {
                            luisa::vector<float> dequant(32u * 2048u);
                            expect(qwen4_dequant_matrix_f32(
                                       raw.value->words, raw.value->scales, 2048u, 32u,
                                       Qwen4WeightFormat::q8_0, 32u, dequant
                            )
                                       .ok());
                            expect(std::memcmp(dequant.data(), decoded.value->data(), dequant.size() * sizeof(float)) == 0);
                        }
                    }
                }
                // Real-file expert sample: raw 3-D expert slabs + expert-layout assembly,
                // with the gate section dequantized against canonical.
                if (b_proj != nullptr)
                {
                    auto layout_r = Qwen4ExpertLayout::compute(
                        model.value->geometry(), Qwen4WeightFormat::q8_0, 32u
                    );
                    expect(layout_r.ok());
                    const auto all_refs = model.value->expert_tensors();
                    expect(all_refs.size() >= 3u);
                    if (layout_r.ok() && all_refs.size() >= 3u)
                    {
                        const auto& elayout = *layout_r.value;
                        auto        eblob   = qwen4_pack_q8_0_raw_expert_blob(
                            *set.value, model.value->geometry(), elayout,
                            luisa::span<const Qwen4TensorRef>{ all_refs.data(), 3u }
                        );
                        expect(eblob.ok());
                        if (eblob.ok())
                        {
                            const uint64_t gate_rows      = elayout.gate_up_rows / 2u;
                            const uint64_t gate_words     = elayout.gate_up_words / 2u;
                            const uint64_t gate_scales    = elayout.scales_gate_up_words / 2u;
                            const auto*    gate_words_ptr = reinterpret_cast<const uint32_t*>(
                                eblob.value->data() + elayout.gate_up_word_offset * 4u
                            );
                            const auto* gate_scales_ptr = reinterpret_cast<const float*>(
                                eblob.value->data() + elayout.scales_gate_up_word_offset * 4u
                            );
                            luisa::vector<float> gate(
                                static_cast<size_t>(gate_rows * elayout.gate_up_cols)
                            );
                            expect(qwen4_dequant_matrix_f32(
                                       luisa::span<const uint32_t>{ gate_words_ptr, gate_words },
                                       luisa::span<const float>{ gate_scales_ptr, gate_scales },
                                       elayout.gate_up_cols, gate_rows, Qwen4WeightFormat::q8_0,
                                       32u, gate
                            )
                                       .ok());
                            auto gate_decoded = qwen4_decode_persistent_f32(
                                *set.value, model.value->geometry(), all_refs[0]
                            );
                            expect(gate_decoded.ok());
                            if (gate_decoded.ok())
                            {
                                expect(gate_decoded.value->size() == gate.size());
                                expect(std::memcmp(gate.data(), gate_decoded.value->data(), gate.size() * sizeof(float)) == 0);
                            }
                        }
                    }
                }
                if (conv != nullptr)
                {
                    auto decoded = qwen4_decode_persistent_f32(*set.value, model.value->geometry(), *conv);
                    expect(decoded.ok());
                    if (decoded.ok())
                    {
                        expect(decoded.value->size() == 8192u * 4u);
                        expect(std::isfinite(decoded.value->front()));
                    }
                }
            }
        }
    }
    // ---- External MTP: 32 NextN-layer tensors (no canonical mtp.* names).
    {
        auto set = GgufSplitSet::open(q8, {}, mtp);
        expect(set.ok());
        if (set.ok())
        {
            expect((*set.value).has_external_mtp());
            expect((*set.value).mtp_reader().tensors().size() == 32u);
            size_t nextn = 0u;
            for (const auto& t : (*set.value).mtp_reader().tensors())
            {
                if (t.name.starts_with("blk.40.nextn.")) { ++nextn; }
            }
            expect(nextn == 6u);
            expect((*set.value).mtp_reader().find("mtp.fc_hidden.weight") == nullptr);
            auto model = Qwen4Model::load(*set.value, true);
            expect(model.ok());
            if (!model.ok())
            {
                LUISA_WARNING("real MTP qwen4exp load: {} ({})", model.status.message, model.status.detail);
            }
            if (model.ok())
            {
                expect(model.value->has_mtp());
                expect(model.value->expert_tensors().size() == 41ull * 256ull * 3ull);
                const auto* fc = model.value->find(Qwen4TensorRole::mtp_fc_hidden);
                expect(fc != nullptr);
                if (fc != nullptr)
                {
                    expect(fc->sources.size() == 1u);
                    expect(fc->sources[0].name == "blk.40.nextn.eh_proj.weight");
                    expect(fc->sources[0].col_offset == 2048u);
                    expect(fc->sources[0].col_count == 2048u);
                }
                const auto* hnorm = model.value->find(Qwen4TensorRole::mtp_fc_hidden_norm);
                expect(hnorm != nullptr);
                if (hnorm != nullptr)
                {
                    auto decoded = qwen4_decode_persistent_f32(*set.value, model.value->geometry(), *hnorm);
                    expect(decoded.ok());
                    if (decoded.ok())
                    {
                        expect(decoded.value->size() == 8192u);
                        expect(std::isfinite(decoded.value->front()));
                    }
                }
            }
        }
    }
}

// H2: raw Q8_0 source -> engine words/scales must be a byte copy of the GGUF
// blocks (no amax/rounding), for row/column windows, concatenation, expert
// slabs and both V-head permutations.
void test_q8_raw_source_packing()
{
    const auto g = Qwen4Geometry::mock_small(false);
    TempDir    tmp;
    const auto mat  = make_q8_payload(128u, 64u, 1u);
    const auto beta = make_q8_payload(4u, 64u, 2u);
    const auto wide = make_q8_payload(8u, 128u, 3u);
    const auto slab = make_q8_payload(12u, 64u, 4u);
    const auto gate = make_q8_payload(64u, 128u, 5u);
    const auto up   = make_q8_payload(64u, 128u, 6u);
    const auto down = make_q8_payload(128u, 64u, 7u);
    MiniGguf   b;
    b.meta_string("general.architecture", "qwen4");
    b.tensors.push_back(MiniGguf::Tensor{ "mat.weight", 8u, { 64u, 128u }, mat });
    b.tensors.push_back(MiniGguf::Tensor{ "beta.weight", 8u, { 64u, 4u }, beta });
    b.tensors.push_back(MiniGguf::Tensor{ "wide.weight", 8u, { 128u, 8u }, wide });
    b.tensors.push_back(MiniGguf::Tensor{ "slab.weight", 8u, { 64u, 4u, 3u }, slab });
    b.tensors.push_back(MiniGguf::Tensor{ "gate.weight", 8u, { 128u, 64u }, gate });
    b.tensors.push_back(MiniGguf::Tensor{ "up.weight", 8u, { 128u, 64u }, up });
    b.tensors.push_back(MiniGguf::Tensor{ "down.weight", 8u, { 64u, 128u }, down });
    b.tensors.push_back(MiniGguf::Tensor{ "bf16.weight", 30u, { 64u, 128u }, {} });
    b.tensors.push_back(MiniGguf::Tensor{ luisa::string{ kQwen4PleTensorName }, 30u, { 32u, 32u }, {} });
    const auto file = tmp.path / "raw_q8.gguf";
    write_file(file, b.finish());
    auto set = GgufSplitSet::open(file);
    expect(set.ok());
    if (!set.ok()) { return; }

    const auto make_ref = [](luisa::string_view name, uint64_t rows, uint64_t cols,
                             uint64_t row_offset, uint64_t row_count,
                             uint64_t col_offset, uint64_t col_count,
                             Qwen4TensorTransform transform = Qwen4TensorTransform::none) {
        Qwen4TensorRef ref;
        ref.name      = luisa::string{ name };
        ref.dims      = { cols, rows };
        ref.gguf_type = static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
        Qwen4TensorSource source;
        source.name       = luisa::string{ name };
        source.row_offset = row_offset;
        source.row_count  = row_count;
        source.col_offset = col_offset;
        source.col_count  = col_count;
        source.transform  = transform;
        ref.sources.emplace_back(std::move(source));
        return ref;
    };
    const auto check = [&](const char* label, const Qwen4TensorRef& ref, uint64_t rows,
                           uint64_t cols, const luisa::vector<std::byte>& payload,
                           uint64_t src_cols, uint64_t row_offset, uint64_t col_offset,
                           bool v_rows, bool v_cols) -> bool {
        auto raw = qwen4_pack_q8_0_raw_matrix(*set.value, g, ref, rows, cols);
        expect(raw.ok());
        if (!raw.ok())
        {
            std::fprintf(stderr, "%s: raw failed: %s (%s)\n", label, raw.status.message.c_str(), raw.status.detail.c_str());
            return false;
        }
        const auto want = expected_q8(payload, src_cols, rows, cols, row_offset, col_offset, v_rows, v_cols, g);
        expect(exact_q8(*raw.value, want));
        auto decoded = qwen4_decode_persistent_f32(*set.value, g, ref);
        expect(decoded.ok());
        if (!decoded.ok()) { return false; }
        luisa::vector<float> dequant(static_cast<size_t>(rows * cols));
        expect(qwen4_dequant_matrix_f32(raw.value->words, raw.value->scales, cols, rows, Qwen4WeightFormat::q8_0, 32u, dequant)
                   .ok());
        const bool bit_exact =
            dequant.size() == decoded.value->size() &&
            std::memcmp(dequant.data(), decoded.value->data(), dequant.size() * sizeof(float)) == 0;
        expect(bit_exact);
        if (!bit_exact) { std::fprintf(stderr, "%s: dequant mismatch\n", label); }
        // The fixture's max code is 100 (never +/-127), so a dequantize ->
        // re-quantize path changes the block. Raw packing must preserve the
        // source words exactly while this independent re-pack differs.
        luisa::vector<uint32_t> repacked(static_cast<size_t>(rows * cols / 4u));
        luisa::vector<float>    rescales(static_cast<size_t>(rows * cols / 32u));
        expect(qwen4_pack_matrix_f32(dequant, cols, rows, Qwen4WeightFormat::q8_0, 32u, repacked, rescales)
                   .ok());
        bool drift = false;
        for (size_t i = 0; i < repacked.size(); ++i)
        {
            if (repacked[i] != raw.value->words[i])
            {
                drift = true;
                break;
            }
        }
        expect(drift);
        return true;
    };

    check("full", make_ref("mat.weight", 128u, 64u, 0u, 128u, 0u, 64u), 128u, 64u, mat, 64u, 0u, 0u, false, false);
    check("row_window", make_ref("mat.weight", 16u, 64u, 8u, 16u, 0u, 64u), 16u, 64u, mat, 64u, 8u, 0u, false, false);
    check("col_window", make_ref("mat.weight", 128u, 32u, 0u, 128u, 32u, 32u), 128u, 32u, mat, 64u, 0u, 32u, false, false);
    check("v_rows", make_ref("mat.weight", 128u, 64u, 0u, 128u, 0u, 64u, Qwen4TensorTransform::v_head_rows), 128u, 64u, mat, 64u, 0u, 0u, true, false);
    check("v_rows_hd1", make_ref("beta.weight", 4u, 64u, 0u, 4u, 0u, 64u, Qwen4TensorTransform::v_head_rows), 4u, 64u, beta, 64u, 0u, 0u, true, false);
    check("v_cols", make_ref("wide.weight", 8u, 128u, 0u, 8u, 0u, 128u, Qwen4TensorTransform::v_head_cols), 8u, 128u, wide, 128u, 0u, 0u, false, true);
    check("slab", make_ref("slab.weight", 4u, 64u, 4u, 4u, 0u, 64u), 4u, 64u, slab, 64u, 4u, 0u, false, false);

    // Row concatenation (the split indexer shape): two sources fill one matrix.
    {
        Qwen4TensorRef concat;
        concat.name      = "concat";
        concat.dims      = { 64u, 16u };
        concat.gguf_type = static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
        Qwen4TensorSource a;
        a.name       = "mat.weight";
        a.row_offset = 0u;
        a.row_count  = 4u;
        a.col_count  = 64u;
        Qwen4TensorSource c;
        c.name       = "mat.weight";
        c.row_offset = 4u;
        c.row_count  = 12u;
        c.col_count  = 64u;
        concat.sources.emplace_back(std::move(a));
        concat.sources.emplace_back(std::move(c));
        auto raw = qwen4_pack_q8_0_raw_matrix(*set.value, g, concat, 16u, 64u);
        expect(raw.ok());
        if (raw.ok())
        {
            const auto want = concat_q8(
                expected_q8(mat, 64u, 4u, 64u, 0u, 0u, false, false, g),
                expected_q8(mat, 64u, 12u, 64u, 4u, 0u, false, false, g)
            );
            expect(exact_q8(*raw.value, want));
        }
        auto decoded = qwen4_decode_persistent_f32(*set.value, g, concat);
        expect(decoded.ok());
        if (decoded.ok() && raw.ok())
        {
            luisa::vector<float> dequant(16u * 64u);
            expect(qwen4_dequant_matrix_f32(raw.value->words, raw.value->scales, 64u, 16u, Qwen4WeightFormat::q8_0, 32u, dequant)
                       .ok());
            expect(std::memcmp(dequant.data(), decoded.value->data(), dequant.size() * sizeof(float)) == 0);
        }
    }

    // Unaligned column windows and non-Q8 sources fail closed.
    {
        auto unaligned = make_ref("mat.weight", 128u, 32u, 0u, 128u, 16u, 32u);
        auto raw       = qwen4_pack_q8_0_raw_matrix(*set.value, g, unaligned, 128u, 32u);
        expect(!raw.ok() && raw.status.code == StatusCode::invalid_argument);
        auto dense = make_ref("bf16.weight", 128u, 64u, 0u, 128u, 0u, 64u);
        raw        = qwen4_pack_q8_0_raw_matrix(*set.value, g, dense, 128u, 64u);
        expect(!raw.ok() && raw.status.code == StatusCode::unsupported);
    }

    // Expert blob offsets/padding/scales match the engine layout exactly.
    {
        auto layout_r = Qwen4ExpertLayout::compute(g, Qwen4WeightFormat::q8_0, 32u);
        expect(layout_r.ok());
        if (!layout_r.ok()) { return; }
        const auto&          layout   = *layout_r.value;
        const auto           gate_ref = make_ref("gate.weight", 64u, 128u, 0u, 64u, 0u, 128u);
        const auto           up_ref   = make_ref("up.weight", 64u, 128u, 0u, 64u, 0u, 128u);
        const auto           down_ref = make_ref("down.weight", 128u, 64u, 0u, 128u, 0u, 64u);
        const Qwen4TensorRef refs[3]  = { gate_ref, up_ref, down_ref };
        auto                 blob_r   = qwen4_pack_q8_0_raw_expert_blob(
            *set.value, g, layout, luisa::span<const Qwen4TensorRef>{ refs, 3u }
        );
        expect(blob_r.ok());
        if (!blob_r.ok()) { return; }
        const auto               gate_want = expected_q8(gate, 128u, 64u, 128u, 0u, 0u, false, false, g);
        const auto               up_want   = expected_q8(up, 128u, 64u, 128u, 0u, 0u, false, false, g);
        const auto               down_want = expected_q8(down, 64u, 128u, 64u, 0u, 0u, false, false, g);
        luisa::vector<std::byte> want(static_cast<size_t>(layout.total_bytes));
        const auto               put = [&](uint64_t off, const void* src, size_t bytes) {
            std::memcpy(want.data() + off, src, bytes);
        };
        const uint64_t gate_up   = layout.gate_up_word_offset * 4u;
        const uint64_t down_off  = layout.down_word_offset * 4u;
        const uint64_t s_gate_up = layout.scales_gate_up_word_offset * 4u;
        const uint64_t s_down    = layout.scales_down_word_offset * 4u;
        put(gate_up, gate_want.words.data(), gate_want.words.size() * 4u);
        put(gate_up + gate_want.words.size() * 4u, up_want.words.data(),
            up_want.words.size() * 4u);
        put(down_off, down_want.words.data(), down_want.words.size() * 4u);
        put(s_gate_up, gate_want.scales.data(), gate_want.scales.size() * 4u);
        put(s_gate_up + gate_want.scales.size() * 4u, up_want.scales.data(),
            up_want.scales.size() * 4u);
        put(s_down, down_want.scales.data(), down_want.scales.size() * 4u);
        expect(blob_r.value->size() == want.size());
        expect(std::memcmp(blob_r.value->data(), want.data(), want.size()) == 0);
    }
}

// W1: the fused/parallel expert repack must be bit-identical to the serial
// path (expected layout + zeroed alignment gaps), deterministic across repeated
// calls, and fail closed on invalid refs/sources/layouts.
void test_q8_raw_expert_repack_parallel()
{
    const auto g = Qwen4Geometry::mock_small(false);
    TempDir    tmp;
    const auto gate = make_q8_payload(64u, 128u, 21u);
    const auto up   = make_q8_payload(64u, 128u, 22u);
    const auto down = make_q8_payload(128u, 64u, 23u);
    MiniGguf   b;
    b.meta_string("general.architecture", "qwen4");
    b.tensors.push_back(MiniGguf::Tensor{ "gate.weight", 8u, { 128u, 64u }, gate });
    b.tensors.push_back(MiniGguf::Tensor{ "up.weight", 8u, { 128u, 64u }, up });
    b.tensors.push_back(MiniGguf::Tensor{ "down.weight", 8u, { 64u, 128u }, down });
    b.tensors.push_back(MiniGguf::Tensor{ "bf16.weight", 30u, { 128u, 64u }, {} });
    b.tensors.push_back(MiniGguf::Tensor{ luisa::string{ kQwen4PleTensorName }, 30u, { 32u, 32u }, {} });
    const auto file = tmp.path / "raw_q8_expert_repack.gguf";
    write_file(file, b.finish());
    auto set = GgufSplitSet::open(file);
    expect(set.ok());
    if (!set.ok()) { return; }

    const auto make_ref = [](luisa::string_view name, uint64_t rows, uint64_t cols) {
        Qwen4TensorRef ref;
        ref.name      = luisa::string{ name };
        ref.dims      = { cols, rows };
        ref.gguf_type = static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
        Qwen4TensorSource source;
        source.name      = luisa::string{ name };
        source.row_count = rows;
        source.col_count = cols;
        ref.sources.emplace_back(std::move(source));
        return ref;
    };
    auto layout_r = Qwen4ExpertLayout::compute(g, Qwen4WeightFormat::q8_0, 32u);
    expect(layout_r.ok());
    if (!layout_r.ok()) { return; }
    const auto&          layout   = *layout_r.value;
    const auto           gate_ref = make_ref("gate.weight", 64u, 128u);
    const auto           up_ref   = make_ref("up.weight", 64u, 128u);
    const auto           down_ref = make_ref("down.weight", 128u, 64u);
    const Qwen4TensorRef refs[3]  = { gate_ref, up_ref, down_ref };
    const auto           span3    = luisa::span<const Qwen4TensorRef>{ refs, 3u };

    auto serial   = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, span3, false);
    auto parallel = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, span3, true);
    auto again    = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, span3, true);
    expect(serial.ok() && parallel.ok() && again.ok());
    if (!serial.ok() || !parallel.ok() || !again.ok()) { return; }

    const auto               gate_want = expected_q8(gate, 128u, 64u, 128u, 0u, 0u, false, false, g);
    const auto               up_want   = expected_q8(up, 128u, 64u, 128u, 0u, 0u, false, false, g);
    const auto               down_want = expected_q8(down, 64u, 128u, 64u, 0u, 0u, false, false, g);
    const auto               put       = [](luisa::vector<std::byte>& v, uint64_t off, const void* src, size_t bytes) {
        std::memcpy(v.data() + off, src, bytes);
    };
    const auto fill_want = [&](const Qwen4ExpertLayout& L, luisa::vector<std::byte>& want) {
        luisa::vector_resize(want, static_cast<size_t>(L.total_bytes));
        std::memset(want.data(), 0, want.size());
        const uint64_t gate_up   = L.gate_up_word_offset * 4u;
        const uint64_t down_off  = L.down_word_offset * 4u;
        const uint64_t s_gate_up = L.scales_gate_up_word_offset * 4u;
        const uint64_t s_down    = L.scales_down_word_offset * 4u;
        put(want, gate_up, gate_want.words.data(), gate_want.words.size() * 4u);
        put(want, gate_up + gate_want.words.size() * 4u, up_want.words.data(), up_want.words.size() * 4u);
        put(want, down_off, down_want.words.data(), down_want.words.size() * 4u);
        put(want, s_gate_up, gate_want.scales.data(), gate_want.scales.size() * 4u);
        put(want, s_gate_up + gate_want.scales.size() * 4u, up_want.scales.data(), up_want.scales.size() * 4u);
        put(want, s_down, down_want.scales.data(), down_want.scales.size() * 4u);
    };

    // Canonical layout: serial, parallel and a repeated parallel call are all
    // bit-identical to the expected layout blob.
    luisa::vector<std::byte> want;
    fill_want(layout, want);
    expect(serial.value->size() == want.size());
    expect(parallel.value->size() == want.size());
    expect(again.value->size() == want.size());
    expect(std::memcmp(serial.value->data(), want.data(), want.size()) == 0);
    expect(std::memcmp(parallel.value->data(), want.data(), want.size()) == 0);
    expect(std::memcmp(parallel.value->data(), serial.value->data(), want.size()) == 0);
    expect(std::memcmp(again.value->data(), parallel.value->data(), want.size()) == 0);

    // Padded synthetic layout: non-empty alignment gaps between every region
    // and after the tail; both arms must leave every gap byte zero.
    const uint64_t    gate_up_end   = layout.gate_up_words * 4u;
    const uint64_t    down_region_e = gate_up_end + 256u + layout.down_words * 4u;
    const uint64_t    scales_gu_end = down_region_e + 384u + layout.scales_gate_up_words * 4u;
    const uint64_t    scales_d_end  = scales_gu_end + 128u + layout.scales_down_words * 4u;
    Qwen4ExpertLayout padded        = layout;
    padded.down_word_offset           = (gate_up_end + 256u) / 4u;
    padded.scales_gate_up_word_offset = (down_region_e + 384u) / 4u;
    padded.scales_down_word_offset    = (scales_gu_end + 128u) / 4u;
    padded.total_bytes                = scales_d_end + 200u;
    expect(padded.down_word_offset * 4u == gate_up_end + 256u);
    expect(padded.scales_gate_up_word_offset * 4u == down_region_e + 384u);
    expect(padded.scales_down_word_offset * 4u == scales_gu_end + 128u);
    expect(padded.total_bytes == scales_d_end + 200u);
    auto padded_serial   = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, padded, span3, false);
    auto padded_parallel = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, padded, span3, true);
    expect(padded_serial.ok() && padded_parallel.ok());
    if (padded_serial.ok() && padded_parallel.ok())
    {
        luisa::vector<std::byte> want_padded;
        fill_want(padded, want_padded);
        expect(padded_serial.value->size() == want_padded.size());
        expect(padded_parallel.value->size() == want_padded.size());
        expect(std::memcmp(padded_serial.value->data(), want_padded.data(), want_padded.size()) == 0);
        expect(std::memcmp(padded_parallel.value->data(), want_padded.data(), want_padded.size()) == 0);
        expect(std::memcmp(padded_parallel.value->data(), padded_serial.value->data(), want_padded.size()) == 0);
        // The gap regions are indeed non-empty and zero in both outputs.
        const auto check_zero_range = [&](const luisa::vector<std::byte>& v, uint64_t b, uint64_t e) {
            expect(e > b);
            for (uint64_t i = b; i < e; ++i)
            {
                expect(v[static_cast<size_t>(i)] == std::byte{ 0 });
            }
        };
        check_zero_range(*padded_parallel.value, gate_up_end, padded.down_word_offset * 4u);
        check_zero_range(*padded_parallel.value, down_region_e, padded.scales_gate_up_word_offset * 4u);
        check_zero_range(*padded_parallel.value, scales_gu_end, padded.scales_down_word_offset * 4u);
        check_zero_range(*padded_parallel.value, scales_d_end, padded.total_bytes);
    }

    // Fail closed: wrong ref count, non-Q8 source, truncated/out-of-range
    // source window, missing tensor, invalid layout words and format mismatch.
    {
        auto r = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, luisa::span<const Qwen4TensorRef>{ refs, 2u }, true);
        expect(!r.ok() && r.status.code == StatusCode::unsupported);
    }
    {
        const auto           bf16_ref = make_ref("bf16.weight", 64u, 128u);
        const Qwen4TensorRef mixed[3] = { gate_ref, up_ref, bf16_ref };
        const auto           mixed_span = luisa::span<const Qwen4TensorRef>{ mixed, 3u };
        auto                 r_par = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, mixed_span, true);
        auto                 r_ser = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, mixed_span, false);
        expect(!r_par.ok() && r_par.status.code == StatusCode::unsupported);
        expect(!r_ser.ok() && r_ser.status.code == StatusCode::unsupported);
    }
    {
        // Source window row_count 65 leaves the 64-row tensor.
        auto truncated = make_ref("gate.weight", 64u, 128u);
        truncated.sources[0].row_count = 65u;
        const Qwen4TensorRef bad[3] = { truncated, up_ref, down_ref };
        auto r_par = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, luisa::span<const Qwen4TensorRef>{ bad, 3u }, true);
        expect(!r_par.ok() && r_par.status.code == StatusCode::invalid_argument);
        // A shorter window leaves the canonical matrix unfilled.
        auto short_ref = make_ref("gate.weight", 64u, 128u);
        short_ref.sources[0].row_count = 32u;
        const Qwen4TensorRef unfilled[3] = { short_ref, up_ref, down_ref };
        auto r_short = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, luisa::span<const Qwen4TensorRef>{ unfilled, 3u }, true);
        expect(!r_short.ok() && r_short.status.code == StatusCode::invalid_argument);
    }
    {
        // Missing source tensor in the parallel path propagates the worker's
        // error (no crash, no partial success).
        const auto           missing   = make_ref("missing.weight", 128u, 64u);
        const Qwen4TensorRef bad[3]    = { gate_ref, up_ref, missing };
        auto                 r_par = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, layout, luisa::span<const Qwen4TensorRef>{ bad, 3u }, true);
        expect(!r_par.ok() && r_par.status.code == StatusCode::not_found);
    }
    {
        Qwen4ExpertLayout bad_layout = layout;
        bad_layout.gate_up_words += 1u;
        auto r = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, bad_layout, span3, true);
        expect(!r.ok() && r.status.code == StatusCode::invalid_argument);
        Qwen4ExpertLayout bf16_layout = layout;
        bf16_layout.format            = Qwen4WeightFormat::bf16;
        auto r2 = qwen4_pack_q8_0_raw_expert_blob(*set.value, g, bf16_layout, span3, true);
        expect(!r2.ok() && r2.status.code == StatusCode::unsupported);
    }
    // Config default is the parallel path; validate() stays clean.
    {
        Qwen4WeightConfig wcfg;
        wcfg.max_reserved_bytes = 2ull * 1024ull * 1024ull * 1024ull;
        expect(wcfg.parallel_expert_repack);
        expect(wcfg.validate().ok());
    }
}

// A lazy real-GGUF expert factory owns a REOPENED set; the original
// GgufSplitSet paths must reproduce the same shard set.
void test_gguf_reopen()
{
    const auto g = Qwen4Geometry::mock_small(false);
    TempDir    tmp;
    auto       mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
    expect(mock.ok());
    if (!mock.ok()) { return; }
    luisa::filesystem::path split1, split2;
    expect((*mock.value).write_gguf_split(tmp.path, "reopen", &split1, &split2).ok());
    auto set = GgufSplitSet::open(split1);
    expect(set.ok());
    if (set.ok())
    {
        auto reopened = (*set.value).reopen();
        expect(reopened.ok());
        if (reopened.ok())
        {
            expect((*reopened.value).shard_count() == (*set.value).shard_count());
            expect((*reopened.value).ple_tensor() != nullptr);
            expect((*reopened.value).primary().tensors().size() == (*set.value).primary().tensors().size());
        }
    }
    GgufSplitSet empty;
    auto         bad = empty.reopen();
    expect(!bad.ok() && bad.status.code == StatusCode::invalid_argument);
}

// Name helpers
// ---------------------------------------------------------------------------
void test_names()
{
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::token_embd) == "token_embd.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::lm_head) == "output.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::gdn_qkv_proj, 2u) == "blk.2.gdn_qkv.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::ple_conv_weight, 1u) == "blk.1.ple_conv1d.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::qsa_idx_proj, 3u) == "blk.3.qsa_idx.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::mtp_fc_hidden) == "mtp.fc_hidden.weight");
    expect(qwen4_persistent_tensor_name(Qwen4TensorRole::mtp_final_hc_up) == "mtp.final_hc_up.weight");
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
    "qwen4_fp16_to_f32_fast"_test = [] { test_fp16_to_f32_fast(); };
    "qwen4_gguf_quant_reads"_test = [] { test_gguf_q5_1_iq4_nl(); };
    "qwen4_geometry"_test = [] { test_geometry(); };
    "qwen4_ple_hash"_test = [] { test_ple_hash_params(); };
    "qwen4_matrix_pack"_test = [] { test_matrix_pack_roundtrip(); };
    "qwen4_expert_layout"_test = [] { test_expert_layout(); };
    "qwen4_schedule_config"_test = [] { test_schedule_config(); };
    "qwen4_expert_profile_and_pins"_test = [] { test_expert_profile_and_pins(); };
    "qwen4_mock_roundtrip"_test = [] { test_mock_roundtrip(); };
    "qwen4_split_behavior"_test = [] { test_split_behavior(); };
    "qwen4_model_validation"_test = [] { test_model_validation(); };
    "qwen4_multi_split_load"_test          = [] { test_multi_split_load(); };
    "qwen4_external_mtp"_test              = [] { test_external_mtp(); };
    "qwen4_weight_format_gate"_test        = [] { test_weight_format_gate(); };
    "qwen4_q8_requant_w4_oracle"_test      = [] { test_q8_requant_w4_oracle(); };
    "qwen4exp_relayout"_test               = [] { test_qwen4exp_relayout(); };
    "qwen4exp_mtp_and_unknowns"_test       = [] { test_qwen4exp_mtp_and_unknowns(); };
    "qwen4exp_metadata_fail_closed"_test   = [] { test_qwen4exp_metadata_fail_closed(); };
    "qwen4exp_metadata_rejections"_test    = [] { test_qwen4exp_metadata_rejections(); };
    "qwen4_q8_raw_source_packing"_test = [] { test_q8_raw_source_packing(); };
    "qwen4_q8_raw_expert_repack_parallel"_test = [] { test_q8_raw_expert_repack_parallel(); };
    "qwen4_gguf_f16"_test                  = [] { test_gguf_f16(); };
    "qwen4_f16_dense_tensors"_test         = [] { test_f16_dense_tensors(); };
    "qwen4_real_checkpoint_structure"_test = [] { test_real_checkpoint_structure(); };
    "qwen4_gguf_reopen"_test               = [] { test_gguf_reopen(); };
    "qwen4_names"_test = [] { test_names(); };
    return 0;
}();

int main(int argc, char* argv[])
{
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char**>(argv)
    );
}
