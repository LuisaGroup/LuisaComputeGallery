// Qwen4-35B-A3B engine layer -- device weight store implementation.
// Rule 1: only routed MoE experts are offloadable; everything else is
// persistent. No exceptions, no RTTI.
#include "qwen4/qwen4_weights.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <luisa/core/logging.h>

namespace luisa::qwen4 {
namespace {

using luisa::qwen::ReadOnlyBufferManager;
using luisa::qwen::ReadOnlyBufferRequest;
using luisa::qwen::ReadOnlyBufferScheduleConfig;
using luisa::qwen::ReadOnlyBufferType;

constexpr uint64_t kMinPageBytes = 2ull * 1024ull * 1024ull;
constexpr uint64_t kBlobAlignment = 256ull;
// Vulkan maxMemoryAllocationCount safety cap (Plan 01 section 3.2).
constexpr uint64_t kVulkanMaxPageHeaps = 3072ull;

[[nodiscard]] constexpr uint64_t ceil_div_u64(uint64_t a, uint64_t b) noexcept {
    return a / b + (a % b != 0u ? 1u : 0u);
}

[[nodiscard]] constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

// Packed-word count of `elements` values in `format`.
[[nodiscard]] uint64_t packed_words(uint64_t elements, Qwen4WeightFormat format) noexcept {
    switch (format) {
        case Qwen4WeightFormat::bf16: return (elements + 1u) / 2u;
        case Qwen4WeightFormat::fp8_e4m3: return (elements + 3u) / 4u;
        case Qwen4WeightFormat::q8_0: return elements / 4u;
        case Qwen4WeightFormat::w4_a16: return elements / 8u;
    }
    return 0u;
}

[[nodiscard]] uint64_t scale_floats(uint64_t k, uint64_t n, Qwen4WeightFormat format,
                                    uint32_t group) noexcept {
    switch (format) {
        case Qwen4WeightFormat::bf16: return 0u;
        case Qwen4WeightFormat::fp8_e4m3: return n * luisa::qwen::fp8_group_count(k);
        case Qwen4WeightFormat::q8_0: return n * luisa::qwen::q8_0_group_count(k);
        case Qwen4WeightFormat::w4_a16: return n * luisa::qwen::w4_group_count(k, group);
    }
    return 0u;
}

[[nodiscard]] bool role_is_f32_kind(Qwen4TensorRole role, uint64_t cols) noexcept {
    return cols == 1u || role == Qwen4TensorRole::gdn_conv1d_weight ||
           role == Qwen4TensorRole::ple_conv_weight;
}

// ---------------------------------------------------------------------------
// Host-side accumulation of one packed matrix (chunked packing).
// ---------------------------------------------------------------------------
struct MatrixPackTarget {
    Qwen4WeightFormat format{Qwen4WeightFormat::bf16};
    uint32_t group{0};
    uint64_t k{0};
    uint64_t n{0};
    luisa::vector<uint32_t> words;
    luisa::vector<float> scales;

    [[nodiscard]] Status init(Qwen4WeightFormat fmt, uint32_t grp, uint64_t k_,
                              uint64_t n_) noexcept {
        format = fmt;
        group = grp;
        k = k_;
        n = n_;
        uint64_t elements = 0;
        if (k == 0u || n == 0u || !luisa::qwen::checked_mul(k, n, elements)) {
            return Status::error(StatusCode::invalid_argument, "invalid matrix geometry", "k/n");
        }
        if (format == Qwen4WeightFormat::q8_0 && k % 32u != 0u) {
            return Status::error(StatusCode::invalid_argument, "q8_0 requires K % 32 == 0", "k");
        }
        if (format == Qwen4WeightFormat::w4_a16) {
            if (auto s = luisa::qwen::validate_w4_geometry(k, group); !s.ok()) { return s; }
        }
        // Chunked packing places chunks at word offsets derived from row
        // boundaries; whole-word chunks need K to be word-aligned.
        if ((format == Qwen4WeightFormat::bf16 && k % 2u != 0u) ||
            (format == Qwen4WeightFormat::fp8_e4m3 && k % 4u != 0u)) {
            return Status::error(StatusCode::invalid_argument,
                                 "chunked packing requires a word-aligned K", "k");
        }
        // Every word/scale of the target is rewritten by add_chunk() before it
        // is read (the chunk offsets tile the whole matrix), so the zero fill of
        // assign() is pure overhead.
        luisa::vector_resize(words, static_cast<size_t>(packed_words(elements, format)));
        luisa::vector_resize(scales, static_cast<size_t>(scale_floats(k, n, format, group)));
        return Status::success();
    }

    [[nodiscard]] Status add_chunk(uint64_t row0, luisa::span<const float> values) noexcept {
        if (k == 0u || values.size() % k != 0u) {
            return Status::error(StatusCode::invalid_argument, "chunk is not whole rows", "values");
        }
        const uint64_t rows = values.size() / k;
        if (row0 + rows > n) {
            return Status::error(StatusCode::invalid_argument, "chunk out of range", "row0");
        }
        const uint64_t elements = values.size();
        const uint64_t groups_per_row = scale_floats(k, 1u, format, group);
        luisa::span<uint32_t> word_dst;
        luisa::span<float> scale_dst;
        switch (format) {
            case Qwen4WeightFormat::bf16:
                word_dst = luisa::span<uint32_t>{words}.subspan(static_cast<size_t>(row0 * k / 2u),
                                                                static_cast<size_t>(elements / 2u));
                break;
            case Qwen4WeightFormat::fp8_e4m3:
            case Qwen4WeightFormat::q8_0:
                word_dst = luisa::span<uint32_t>{words}.subspan(static_cast<size_t>(row0 * k / 4u),
                                                                static_cast<size_t>(elements / 4u));
                break;
            case Qwen4WeightFormat::w4_a16:
                word_dst = luisa::span<uint32_t>{words}.subspan(static_cast<size_t>(row0 * k / 8u),
                                                                static_cast<size_t>(elements / 8u));
                break;
        }
        if (groups_per_row != 0u) {
            scale_dst = luisa::span<float>{scales}.subspan(
                static_cast<size_t>(row0 * groups_per_row),
                static_cast<size_t>(rows * groups_per_row));
        }
        return qwen4_pack_matrix_f32(values, k, rows, format, group, word_dst, scale_dst);
    }
};

// Decode a GGUF matrix (F32/BF16/Q8_0 source) chunk by chunk into FP32 rows.
// fn(row0, rows, values) is invoked per chunk; a chunk failure aborts.
template<typename F>
[[nodiscard]] Status read_matrix_chunks(luisa::qwen::GgufReader &reader,
                                        const luisa::qwen::GgufTensorInfo &info, uint64_t k,
                                        uint64_t n, F &&fn) noexcept {
    constexpr uint64_t kChunkBytes = 8ull * 1024ull * 1024ull;
    uint64_t chunk_rows = kChunkBytes / (k * 4u);
    if (chunk_rows == 0u) { chunk_rows = 1u; }
    if (chunk_rows > n) { chunk_rows = n; }
    luisa::vector<float> buf;
    luisa::vector_resize(buf, static_cast<size_t>(chunk_rows * k));
    luisa::vector<std::byte> raw;
    const auto f32 = static_cast<uint32_t>(luisa::qwen::GgufTensorType::f32);
    const auto bf16 = static_cast<uint32_t>(luisa::qwen::GgufTensorType::bf16);
    const auto q8_0 = static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
    if (info.type == q8_0 && k % 32u != 0u) {
        return Status::error(StatusCode::invalid_argument,
                             "Q8_0 source matrix requires K % 32 == 0", info.name);
    }
    for (uint64_t row0 = 0u; row0 < n; row0 += chunk_rows) {
        const uint64_t rows = std::min<uint64_t>(chunk_rows, n - row0);
        const uint64_t elems = rows * k;
        if (info.type == f32) {
            if (auto s = reader.read_tensor_bytes_at(
                    info, row0 * k * 4u,
                    luisa::span<std::byte>{reinterpret_cast<std::byte *>(buf.data()),
                                           static_cast<size_t>(elems * 4u)});
                !s.ok()) {
                return s;
            }
        } else if (info.type == bf16) {
            luisa::vector_resize(raw, static_cast<size_t>(elems * 2u));
            if (auto s = reader.read_tensor_bytes_at(info, row0 * k * 2u, raw); !s.ok()) {
                return s;
            }
            for (uint64_t i = 0u; i < elems; ++i) {
                const auto lo = static_cast<uint32_t>(static_cast<uint8_t>(raw[2u * i]));
                const auto hi = static_cast<uint32_t>(static_cast<uint8_t>(raw[2u * i + 1u]));
                buf[static_cast<size_t>(i)] =
                    luisa::qwen::bf16_to_f32(static_cast<uint16_t>(lo | (hi << 8u)));
            }
        } else if (info.type == q8_0) {
            const uint64_t row_bytes = (k / 32u) * luisa::qwen::kQ8_0BlockBytes;
            luisa::vector_resize(raw, static_cast<size_t>(rows * row_bytes));
            if (auto s = reader.read_tensor_bytes_at(info, row0 * row_bytes, raw); !s.ok()) {
                return s;
            }
            const uint64_t blocks = elems / 32u;
            for (uint64_t b = 0u; b < blocks; ++b) {
                const std::byte *src = raw.data() + b * luisa::qwen::kQ8_0BlockBytes;
                uint16_t bits = 0;
                std::memcpy(&bits, src, 2u);
                const float scale = luisa::qwen::fp16_to_f32(bits);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    buf[static_cast<size_t>(b * 32u + j)] =
                        scale * static_cast<float>(static_cast<int8_t>(src[2u + j]));
                }
            }
        } else {
            return Status::error(StatusCode::unsupported, "unsupported matrix source dtype",
                                 info.name);
        }
        if (auto s =
                fn(row0, rows, luisa::span<const float>{buf.data(), static_cast<size_t>(elems)});
            !s.ok()) {
            return s;
        }
    }
    return Status::success();
}

// Decode a whole GGUF matrix to FP32 (experts: a single expert is ~12 MiB).
[[nodiscard]] Status read_matrix_f32(luisa::qwen::GgufReader &reader,
                                     const luisa::qwen::GgufTensorInfo &info, uint64_t k,
                                     uint64_t n, luisa::vector<float> &out) noexcept {
    luisa::vector_resize(out, static_cast<size_t>(k * n));
    return read_matrix_chunks(reader, info, k, n,
                              [&](uint64_t row0, uint64_t rows, luisa::span<const float> v) {
                                  std::memcpy(out.data() + row0 * k, v.data(), v.size_bytes());
                                  return Status::success();
                              });
}

// Per-tensor build record: the packed blob plus the metadata needed to
// resolve views after schedule().
struct PersistentBuild {
    Qwen4TensorRole role{Qwen4TensorRole::token_embd};
    uint32_t layer{kQwen4GlobalLayer};
    luisa::string name;
    uint64_t rows{0};
    uint64_t cols{0};
    bool is_f32{false};
    uint64_t data_words{0};
    uint64_t scales_word_offset{0};
    uint64_t scales_words{0};
    luisa::vector<std::byte> blob;
};

// Pack one matrix (from a full FP32 image) into a [words | scales] blob.
[[nodiscard]] Status build_matrix_blob(luisa::span<const float> values, uint64_t k, uint64_t n,
                                       Qwen4WeightFormat format, uint32_t group,
                                       PersistentBuild &out) noexcept {
    MatrixPackTarget target;
    if (auto s = target.init(format, group, k, n); !s.ok()) { return s; }
    if (auto s = target.add_chunk(0u, values); !s.ok()) { return s; }
    const uint64_t data_bytes = target.words.size() * 4u;
    const uint64_t scales_off = align_up_u64(data_bytes, kBlobAlignment);
    const uint64_t scales_bytes = target.scales.size() * 4u;
    out.data_words = target.words.size();
    out.scales_word_offset = scales_off / 4u;
    out.scales_words = target.scales.size();
    // Every byte is either memcpy'd or explicitly zeroed below, so the result is
    // bit-identical to the former `assign(total, 0)` without the extra multi-MB
    // host-RAM pass.
    luisa::vector_resize(out.blob, static_cast<size_t>(scales_off + scales_bytes));
    std::memcpy(out.blob.data(), target.words.data(), data_bytes);
    if (scales_off > data_bytes) {
        std::memset(out.blob.data() + data_bytes, 0, static_cast<size_t>(scales_off - data_bytes));
    }
    if (scales_bytes != 0u) {
        std::memcpy(out.blob.data() + scales_off, target.scales.data(), scales_bytes);
    }
    return Status::success();
}

// Assemble one expert blob [gate_up | down | scales_gate_up | scales_down]
// from the three FP32 matrices (Plan 01 section 3.1).
[[nodiscard]] Status build_expert_blob(const Qwen4ExpertLayout &layout,
                                       luisa::span<const float> gate, luisa::span<const float> up,
                                       luisa::span<const float> down,
                                       luisa::vector<std::byte> &blob) noexcept {
    const uint64_t H = layout.gate_up_cols;
    const uint64_t I = layout.down_cols;
    MatrixPackTarget gate_t, up_t, down_t;
    if (auto s = gate_t.init(layout.format, layout.scale_group, H, I); !s.ok()) { return s; }
    if (auto s = up_t.init(layout.format, layout.scale_group, H, I); !s.ok()) { return s; }
    if (auto s = down_t.init(layout.format, layout.scale_group, I, H); !s.ok()) { return s; }
    if (auto s = gate_t.add_chunk(0u, gate); !s.ok()) { return s; }
    if (auto s = up_t.add_chunk(0u, up); !s.ok()) { return s; }
    if (auto s = down_t.add_chunk(0u, down); !s.ok()) { return s; }
    luisa::vector_resize(blob, static_cast<size_t>(layout.total_bytes));
    std::byte *const dst = blob.data();
    // Zero ONLY the alignment gaps: every other byte is memcpy'd below, so the
    // result is bit-identical to the former whole-blob zero fill.
    const auto put = [dst](uint64_t dst_byte_off, const void *src, size_t src_bytes) {
        std::memcpy(dst + dst_byte_off, src, src_bytes);
    };
    const auto zero_gap = [dst](uint64_t begin, uint64_t end) {
        if (end > begin) { std::memset(dst + begin, 0, static_cast<size_t>(end - begin)); }
    };
    const uint64_t gate_up_off = layout.gate_up_word_offset * 4u;
    const uint64_t down_off = layout.down_word_offset * 4u;
    const uint64_t scales_gate_up_off = layout.scales_gate_up_word_offset * 4u;
    const uint64_t scales_down_off = layout.scales_down_word_offset * 4u;
    const uint64_t gate_bytes = gate_t.words.size() * 4u;
    const uint64_t up_bytes = up_t.words.size() * 4u;
    const uint64_t down_bytes = down_t.words.size() * 4u;
    const uint64_t gate_scale_bytes = gate_t.scales.size() * 4u;
    const uint64_t up_scale_bytes = up_t.scales.size() * 4u;
    const uint64_t down_scale_bytes = down_t.scales.size() * 4u;
    // gate_up = [gate rows | up rows] concatenated.
    put(gate_up_off, gate_t.words.data(), static_cast<size_t>(gate_bytes));
    put(gate_up_off + gate_bytes, up_t.words.data(), static_cast<size_t>(up_bytes));
    uint64_t filled = gate_up_off + gate_bytes + up_bytes;
    zero_gap(filled, down_off);
    put(down_off, down_t.words.data(), static_cast<size_t>(down_bytes));
    filled = down_off + down_bytes;
    zero_gap(filled, scales_gate_up_off);
    if (gate_scale_bytes != 0u) {
        put(scales_gate_up_off, gate_t.scales.data(), static_cast<size_t>(gate_scale_bytes));
        put(scales_gate_up_off + gate_scale_bytes, up_t.scales.data(),
            static_cast<size_t>(up_scale_bytes));
        filled = scales_gate_up_off + gate_scale_bytes + up_scale_bytes;
        zero_gap(filled, scales_down_off);
        put(scales_down_off, down_t.scales.data(), static_cast<size_t>(down_scale_bytes));
        filled = scales_down_off + down_scale_bytes;
    }
    zero_gap(filled, layout.total_bytes);
    return Status::success();
}

[[nodiscard]] luisa::vector<std::byte> f32_blob(luisa::span<const float> values) {
    luisa::vector<std::byte> out;
    luisa::vector_resize(out, values.size_bytes());
    std::memcpy(out.data(), values.data(), values.size_bytes());
    return out;
}

struct StoreBuild {
    luisa::vector<ReadOnlyBufferRequest> requests;
    luisa::vector<PersistentBuild> persistent;
    uint64_t persistent_bytes{0};
};

void add_persistent_request(StoreBuild &build, PersistentBuild &&pb) {
    // Measure the blob BEFORE moving it out: copying it into the request (the
    // old behavior) held two full copies of every persistent tensor at once.
    const uint64_t blob_bytes = pb.blob.size();
    ReadOnlyBufferRequest req;
    req.name = pb.name;
    req.host_data = std::move(pb.blob);
    req.type = ReadOnlyBufferType::Persistent;
    req.alignment = static_cast<uint32_t>(kBlobAlignment);
    build.persistent_bytes += align_up_u64(blob_bytes, kBlobAlignment);
    build.requests.emplace_back(std::move(req));
    build.persistent.emplace_back(std::move(pb));
}

void add_expert_request(StoreBuild &build, luisa::string name, luisa::vector<std::byte> blob,
                        bool disable_offload, uint32_t group_id) {
    ReadOnlyBufferRequest req;
    req.name = std::move(name);
    req.host_data = std::move(blob);
    req.type = disable_offload ? ReadOnlyBufferType::Persistent : ReadOnlyBufferType::Offload;
    req.alignment = static_cast<uint32_t>(kBlobAlignment);
    req.group_id = group_id;
    req.importance = 1.0f;
    if (disable_offload) {
        build.persistent_bytes += align_up_u64(req.host_data.size(), kBlobAlignment);
    }
    build.requests.emplace_back(std::move(req));
}

[[nodiscard]] luisa::string expert_buffer_name(uint32_t layer, bool is_mtp, uint32_t expert_id) {
    luisa::string out;
    if (is_mtp) {
        out = "MTP.E";
    } else {
        out = "L";
        out += std::to_string(layer).c_str();
        out += ".E";
    }
    out += std::to_string(expert_id).c_str();
    return out;
}

}// namespace

// ---------------------------------------------------------------------------
// Qwen4ExpertLayout
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4ExpertLayout> Qwen4ExpertLayout::compute(const Qwen4Geometry &g,
                                                                   Qwen4WeightFormat format,
                                                                   uint32_t w4_group) noexcept {
    Qwen4ExpertLayout L;
    L.format = format;
    L.scale_group = format == Qwen4WeightFormat::w4_a16
                        ? w4_group
                        : qwen4_weight_format_default_group(format);
    L.gate_up_rows = 2ull * g.moe_intermediate_size;
    L.gate_up_cols = g.hidden_size;
    L.down_rows = g.hidden_size;
    L.down_cols = g.moe_intermediate_size;
    if (format == Qwen4WeightFormat::q8_0 &&
        (L.gate_up_cols % 32u != 0u || L.down_cols % 32u != 0u)) {
        return Result<Qwen4ExpertLayout>::failure(StatusCode::invalid_argument,
                                                  "q8_0 expert layout requires K % 32 == 0",
                                                  "hidden/intermediate");
    }
    if (format == Qwen4WeightFormat::w4_a16) {
        if (auto s = luisa::qwen::validate_w4_geometry(L.gate_up_cols, L.scale_group); !s.ok()) {
            return Result<Qwen4ExpertLayout>::failure(std::move(s));
        }
        if (auto s = luisa::qwen::validate_w4_geometry(L.down_cols, L.scale_group); !s.ok()) {
            return Result<Qwen4ExpertLayout>::failure(std::move(s));
        }
    }
    L.gate_up_words = packed_words(L.gate_up_rows * L.gate_up_cols, format);
    L.down_words = packed_words(L.down_rows * L.down_cols, format);
    L.scales_gate_up_words = scale_floats(L.gate_up_cols, L.gate_up_rows, format, L.scale_group);
    L.scales_down_words = scale_floats(L.down_cols, L.down_rows, format, L.scale_group);
    uint64_t off = 0u;
    L.gate_up_word_offset = 0u;
    off = L.gate_up_words * 4u;
    off = align_up_u64(off, kBlobAlignment);
    L.down_word_offset = off / 4u;
    off += L.down_words * 4u;
    off = align_up_u64(off, kBlobAlignment);
    L.scales_gate_up_word_offset = off / 4u;
    off += L.scales_gate_up_words * 4u;
    off = align_up_u64(off, kBlobAlignment);
    L.scales_down_word_offset = off / 4u;
    off += L.scales_down_words * 4u;
    L.total_bytes = align_up_u64(off, kBlobAlignment);
    return Result<Qwen4ExpertLayout>::success(L);
}

// ---------------------------------------------------------------------------
// compute_schedule_config (pure host)
// ---------------------------------------------------------------------------
[[nodiscard]] Result<ReadOnlyBufferScheduleConfig>
Qwen4WeightStore::compute_schedule_config(const Qwen4Geometry &geom, const Qwen4WeightConfig &cfg,
                                          uint32_t tile_size_bytes, uint64_t persistent_bytes,
                                          uint64_t expert_blob_bytes, bool is_vulkan) noexcept {
    (void)geom;
    if (auto s = cfg.validate(); !s.ok()) {
        return Result<ReadOnlyBufferScheduleConfig>::failure(std::move(s));
    }
    if (tile_size_bytes == 0u || tile_size_bytes % sizeof(uint32_t) != 0u) {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::invalid_argument, "backend tile size is not a usable word count",
            "tile_size_bytes");
    }
    if (cfg.max_reserved_bytes < persistent_bytes) {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::out_of_memory,
            luisa::format("budget {} B cannot hold the persistent weight set ({} B)",
                          cfg.max_reserved_bytes, persistent_bytes),
            "max_reserved_bytes");
    }
    ReadOnlyBufferScheduleConfig out;
    out.max_reserved_bytes = cfg.max_reserved_bytes;
    out.max_arena_bytes = std::max<uint64_t>(cfg.max_arena_bytes, kMinPageBytes);
    out.lru_weight = cfg.lru_weight;
    out.importance_weight = cfg.importance_weight;
    out.preallocate_budget_ratio = cfg.preallocate_budget_ratio;
    out.pack_small_buffers = true;
    if (cfg.disable_offload) {
        // Persistent-only mode: no sparse pages are planned at all.
        out.page_bytes_hint = 0u;
        return Result<ReadOnlyBufferScheduleConfig>::success(out);
    }
    if (expert_blob_bytes == 0u) {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::invalid_argument, "expert blob size is zero", "expert_blob_bytes");
    }
    uint64_t page = 0u;
    if (cfg.page_bytes_hint != 0u) {
        if (cfg.page_bytes_hint % tile_size_bytes != 0u) {
            return Result<ReadOnlyBufferScheduleConfig>::failure(
                StatusCode::invalid_argument,
                luisa::format("page_bytes_hint {} is not an exact multiple of the backend tile "
                              "size {} B",
                              cfg.page_bytes_hint, tile_size_bytes),
                "page_bytes_hint");
        }
        page = cfg.page_bytes_hint;
    } else {
        // Smallest tile-multiple page that holds one whole expert blob.
        const uint64_t want =
            std::max<uint64_t>({kMinPageBytes, static_cast<uint64_t>(tile_size_bytes),
                                expert_blob_bytes});
        page = align_up_u64(want, tile_size_bytes);
    }
    const uint64_t available = cfg.max_reserved_bytes - persistent_bytes;
    if (available < page) {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::out_of_memory,
            luisa::format("budget {} B holds the persistent set ({} B) but not one expert page "
                          "({} B)",
                          cfg.max_reserved_bytes, persistent_bytes, page),
            "max_reserved_bytes");
    }
    uint64_t pages = available / page;
    if (is_vulkan) {
        if (cfg.page_bytes_hint != 0u) {
            if (pages > kVulkanMaxPageHeaps) {
                return Result<ReadOnlyBufferScheduleConfig>::failure(
                    StatusCode::invalid_argument,
                    luisa::format("page_bytes_hint {} would need {} sparse heaps, above the "
                                  "Vulkan cap of {}; raise the hint",
                                  page, pages, kVulkanMaxPageHeaps),
                    "page_bytes_hint");
            }
        } else {
            // Grow the page (staying an exact tile multiple) until the heap
            // count fits the Vulkan allocation cap.
            while (available / page > kVulkanMaxPageHeaps && page <= (UINT64_MAX / 2u)) {
                page *= 2u;
            }
            pages = available / page;
        }
    }
    if (pages == 0u) {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::out_of_memory, "the offload budget buys zero expert pages",
            "max_reserved_bytes");
    }
    out.page_bytes_hint = page;
    out.max_arena_bytes = std::max<uint64_t>(out.max_arena_bytes, page);
    return Result<ReadOnlyBufferScheduleConfig>::success(out);
}

// ---------------------------------------------------------------------------
// create / create_from_mock
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4WeightStore::Ptr> Qwen4WeightStore::create(
    compute::Device &device, compute::Stream &stream, const GgufSplitSet &gguf,
    const Qwen4Model &model, const Qwen4WeightConfig &config) noexcept {
    if (auto s = config.validate(); !s.ok()) { return Result<Ptr>::failure(std::move(s)); }
    const auto &g = model.geometry();
    auto layout_res = Qwen4ExpertLayout::compute(g, config.format, config.w4_group);
    if (!layout_res.ok()) { return Result<Ptr>::failure(std::move(layout_res.status)); }
    const auto &layout = *layout_res.value;

      // Rule 3: the engine forces config.enable_mtp to its resolved flag, so
      // the disabled path schedules ZERO mtp.* persistent/offloaded buffers.
      const bool include_mtp = model.has_mtp() && config.enable_mtp;
      StoreBuild build;
      // Persistent tensors: decode from the checkpoint and pack.
      for (const auto &ref : model.persistent_tensors()) {
          if (!include_mtp && ref.scope == Qwen4TensorScope::mtp) { continue; }
          const auto *info = gguf.primary().find(ref.name);
          if (info == nullptr) {
              return Result<Ptr>::failure(StatusCode::not_found, "manifest tensor missing", ref.name);
          }
        PersistentBuild pb;
        pb.role = ref.role;
        pb.layer = ref.layer;
        pb.name = ref.name;
        const auto [rows, cols] = qwen4_persistent_tensor_shape(ref.role, g);
        pb.rows = rows;
        pb.cols = cols;
        pb.is_f32 = role_is_f32_kind(ref.role, cols);
        if (pb.is_f32) {
            luisa::vector<float> values;
            luisa::vector_resize(values, static_cast<size_t>(info->element_count));
            if (auto s = const_cast<luisa::qwen::GgufReader &>(gguf.primary())
                             .read_tensor_f32(*info, values);
                !s.ok()) {
                return Result<Ptr>::failure(std::move(s));
            }
            pb.blob = f32_blob(values);
        } else {
            MatrixPackTarget target;
            if (auto s = target.init(config.format, config.w4_group, cols, rows); !s.ok()) {
                return Result<Ptr>::failure(std::move(s));
            }
            if (auto s = read_matrix_chunks(
                    const_cast<luisa::qwen::GgufReader &>(gguf.primary()), *info, cols, rows,
                    [&](uint64_t row0, uint64_t, luisa::span<const float> v) {
                        return target.add_chunk(row0, v);
                    });
                !s.ok()) {
                return Result<Ptr>::failure(std::move(s));
            }
            const uint64_t data_bytes = target.words.size() * 4u;
            const uint64_t scales_off = align_up_u64(data_bytes, kBlobAlignment);
            const uint64_t scales_bytes = target.scales.size() * 4u;
            pb.data_words = target.words.size();
            pb.scales_word_offset = scales_off / 4u;
            pb.scales_words = target.scales.size();
            // Every byte is either memcpy'd or explicitly zeroed below (the
            // alignment gap between the words and the scales is the only one),
            // so this is bit-identical to the former whole-blob zero fill.
            luisa::vector_resize(pb.blob, static_cast<size_t>(scales_off + scales_bytes));
            std::memcpy(pb.blob.data(), target.words.data(), data_bytes);
            if (scales_off > data_bytes) {
                std::memset(pb.blob.data() + data_bytes, 0,
                            static_cast<size_t>(scales_off - data_bytes));
            }
            if (scales_bytes != 0u) {
                std::memcpy(pb.blob.data() + scales_off, target.scales.data(), scales_bytes);
            }
        }
        add_persistent_request(build, std::move(pb));
    }
      // Routed experts.
      const uint64_t trunk_experts = static_cast<uint64_t>(g.num_layers) * g.moe_num_experts;
      const uint64_t total_experts = trunk_experts + (include_mtp ? g.moe_num_experts : 0u);
    luisa::vector<luisa::string> expert_names(static_cast<size_t>(total_experts));
    // Reused across all (layers x experts) packings: one allocation instead of
    // three per expert (10,240+ experts on the canonical checkpoint).
    luisa::vector<float> gate, up, down;
    const auto pack_expert = [&](uint32_t layer, bool is_mtp, uint32_t e) -> Status {
        const uint64_t H = g.hidden_size;
        const uint64_t I = g.moe_intermediate_size;
        const auto load = [&](luisa::string_view part, luisa::vector<float> &dst, uint64_t k,
                              uint64_t n) -> Status {
            const auto name = qwen4_routed_expert_tensor_name(layer, is_mtp, e, part);
            auto [reader, info] = const_cast<GgufSplitSet &>(gguf).find_tensor(name);
            if (info == nullptr) {
                return Status::error(StatusCode::not_found, "expert tensor missing", name);
            }
            return read_matrix_f32(*reader, *info, k, n, dst);
        };
        if (auto s = load("gate", gate, H, I); !s.ok()) { return s; }
        if (auto s = load("up", up, H, I); !s.ok()) { return s; }
        if (auto s = load("down", down, I, H); !s.ok()) { return s; }
        luisa::vector<std::byte> blob;
        if (auto s = build_expert_blob(layout, gate, up, down, blob); !s.ok()) { return s; }
        const uint64_t idx = is_mtp ? trunk_experts + e : static_cast<uint64_t>(layer) * g.moe_num_experts + e;
        expert_names[static_cast<size_t>(idx)] = expert_buffer_name(layer, is_mtp, e);
        add_expert_request(build, expert_names[static_cast<size_t>(idx)], std::move(blob),
                           config.disable_offload, is_mtp ? 0x40000000u : layer);
        return Status::success();
    };
    for (uint32_t layer = 0u; layer < g.num_layers; ++layer) {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e) {
            if (auto s = pack_expert(layer, false, e); !s.ok()) {
                return Result<Ptr>::failure(std::move(s));
            }
        }
    }
      if (include_mtp) {
          for (uint32_t e = 0u; e < g.moe_num_experts; ++e) {
              if (auto s = pack_expert(0u, true, e); !s.ok()) {
                  return Result<Ptr>::failure(std::move(s));
              }
          }
      }

    Ptr store{new (luisa::allocate_with_allocator<Qwen4WeightStore>()) Qwen4WeightStore{}};
    store->_geometry = g;
    store->_format = config.format;
    store->_expert_layout = layout;
          store->_has_mtp = include_mtp;
    store->_total_experts = total_experts;
    store->_experts_per_layer = g.moe_num_experts;
    store->_expert_names = std::move(expert_names);
    store->_expert_importance_ema.assign(static_cast<size_t>(total_experts), 1.0f);
    if (auto s = store->schedule_impl(device, stream, std::move(build.requests), config,
                                      build.persistent_bytes, layout.total_bytes);
        !s.ok()) {
        return Result<Ptr>::failure(std::move(s));
    }
    // Resolve the persistent views (always resident; stable until reset()).
    store->_persistent.reserve(build.persistent.size());
    store->_persistent_roles.reserve(build.persistent.size());
    store->_persistent_layers.reserve(build.persistent.size());
    for (const auto &pb : build.persistent) {
        Qwen4PersistentTensor t;
        t.rows = static_cast<uint32_t>(pb.rows);
        t.cols = static_cast<uint32_t>(pb.cols);
        t.is_f32 = pb.is_f32;
        if (pb.is_f32) {
            auto view = store->_manager.get_buffer_view<float>(pb.name);
            if (!view.ok()) { return Result<Ptr>::failure(std::move(view.status)); }
            t.f32 = *view.value;
            t.storage = WeightStorage::f32_dense;
        } else {
            auto view = store->_manager.get_buffer_view<uint32_t>(pb.name);
            if (!view.ok()) { return Result<Ptr>::failure(std::move(view.status)); }
            t.data = view.value->subview(0u, static_cast<size_t>(pb.data_words));
            if (pb.scales_words != 0u) {
                t.scales = view.value
                               ->subview(static_cast<size_t>(pb.scales_word_offset),
                                         static_cast<size_t>(pb.scales_words))
                               .as<float>();
            }
            t.storage = qwen4_weight_format_storage(config.format);
            t.scale_group = config.format == Qwen4WeightFormat::w4_a16
                                ? config.w4_group
                                : qwen4_weight_format_default_group(config.format);
        }
        store->_persistent.emplace_back(t);
        store->_persistent_roles.emplace_back(pb.role);
        store->_persistent_layers.emplace_back(pb.layer);
    }
    store->_persistent_bytes = store->_manager.stats().persistent_bytes;
    store->_offload_logical_bytes = layout.total_bytes * total_experts;
    store->rebuild_persistent_index();
    store->init_hot_scratch();
    return Result<Ptr>::success(std::move(store));
}

[[nodiscard]] Result<Qwen4WeightStore::Ptr> Qwen4WeightStore::create_from_mock(
    compute::Device &device, compute::Stream &stream, const Qwen4MockCheckpoint &mock,
    const Qwen4WeightConfig &config) noexcept {
    if (auto s = config.validate(); !s.ok()) { return Result<Ptr>::failure(std::move(s)); }
    const auto &g = mock.geometry;
    auto layout_res = Qwen4ExpertLayout::compute(g, config.format, config.w4_group);
    if (!layout_res.ok()) { return Result<Ptr>::failure(std::move(layout_res.status)); }
    const auto &layout = *layout_res.value;
    // Rule 3: the engine forces config.enable_mtp to its resolved flag, so
    // the disabled path schedules ZERO mtp.* persistent/offloaded buffers.
    const bool include_mtp = mock.has_mtp && config.enable_mtp;
      StoreBuild build;
      for (const auto &t : mock.persistent) {
          if (!include_mtp && t.role >= Qwen4TensorRole::mtp_fc_hidden_norm &&
              t.role <= Qwen4TensorRole::mtp_final_hc_up) {
              continue;
          }
          PersistentBuild pb;
          pb.role = t.role;
          pb.layer = t.layer;
          pb.name = qwen4_persistent_tensor_name(t.role, t.layer);
          pb.rows = t.rows;
          pb.cols = t.cols;
          pb.is_f32 = role_is_f32_kind(t.role, t.cols);
        if (pb.is_f32) {
            pb.blob = f32_blob(t.values);
        } else if (auto s = build_matrix_blob(t.values, t.cols, t.rows, config.format,
                                              config.w4_group, pb);
                   !s.ok()) {
            return Result<Ptr>::failure(std::move(s));
        }
        add_persistent_request(build, std::move(pb));
    }
      const uint64_t trunk_experts = static_cast<uint64_t>(g.num_layers) * g.moe_num_experts;
      const uint64_t total_experts = trunk_experts + (include_mtp ? g.moe_num_experts : 0u);
      luisa::vector<luisa::string> expert_names(static_cast<size_t>(total_experts));
      for (const auto &x : mock.experts) {
          if (!include_mtp && x.is_mtp) { continue; }
          luisa::vector<std::byte> blob;
          if (auto s = build_expert_blob(layout, x.gate, x.up, x.down, blob); !s.ok()) {
              return Result<Ptr>::failure(std::move(s));
          }
        const uint64_t idx =
            x.is_mtp ? trunk_experts + x.expert_id
                     : static_cast<uint64_t>(x.layer) * g.moe_num_experts + x.expert_id;
        expert_names[static_cast<size_t>(idx)] = expert_buffer_name(x.layer, x.is_mtp, x.expert_id);
        add_expert_request(build, expert_names[static_cast<size_t>(idx)], std::move(blob),
                           config.disable_offload, x.is_mtp ? 0x40000000u : x.layer);
    }

    Ptr store{new (luisa::allocate_with_allocator<Qwen4WeightStore>()) Qwen4WeightStore{}};
    store->_geometry = g;
    store->_format = config.format;
    store->_expert_layout = layout;
          store->_has_mtp = include_mtp;
    store->_total_experts = total_experts;
    store->_experts_per_layer = g.moe_num_experts;
    store->_expert_names = std::move(expert_names);
    store->_expert_importance_ema.assign(static_cast<size_t>(total_experts), 1.0f);
    if (auto s = store->schedule_impl(device, stream, std::move(build.requests), config,
                                      build.persistent_bytes, layout.total_bytes);
        !s.ok()) {
        return Result<Ptr>::failure(std::move(s));
    }
    store->_persistent.reserve(build.persistent.size());
    store->_persistent_roles.reserve(build.persistent.size());
    store->_persistent_layers.reserve(build.persistent.size());
    for (const auto &pb : build.persistent) {
        Qwen4PersistentTensor t;
        t.rows = static_cast<uint32_t>(pb.rows);
        t.cols = static_cast<uint32_t>(pb.cols);
        t.is_f32 = pb.is_f32;
        if (pb.is_f32) {
            auto view = store->_manager.get_buffer_view<float>(pb.name);
            if (!view.ok()) { return Result<Ptr>::failure(std::move(view.status)); }
            t.f32 = *view.value;
            t.storage = WeightStorage::f32_dense;
        } else {
            auto view = store->_manager.get_buffer_view<uint32_t>(pb.name);
            if (!view.ok()) { return Result<Ptr>::failure(std::move(view.status)); }
            t.data = view.value->subview(0u, static_cast<size_t>(pb.data_words));
            if (pb.scales_words != 0u) {
                t.scales = view.value
                               ->subview(static_cast<size_t>(pb.scales_word_offset),
                                         static_cast<size_t>(pb.scales_words))
                               .as<float>();
            }
            t.storage = qwen4_weight_format_storage(config.format);
            t.scale_group = config.format == Qwen4WeightFormat::w4_a16
                                ? config.w4_group
                                : qwen4_weight_format_default_group(config.format);
        }
        store->_persistent.emplace_back(t);
        store->_persistent_roles.emplace_back(pb.role);
        store->_persistent_layers.emplace_back(pb.layer);
    }
    store->_persistent_bytes = store->_manager.stats().persistent_bytes;
    store->_offload_logical_bytes = layout.total_bytes * total_experts;
    store->rebuild_persistent_index();
    store->init_hot_scratch();
    return Result<Ptr>::success(std::move(store));
}

// ---------------------------------------------------------------------------
// schedule_impl
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4WeightStore::schedule_impl(
    compute::Device &device, compute::Stream &stream,
    luisa::vector<ReadOnlyBufferRequest> &&requests, const Qwen4WeightConfig &config,
    uint64_t persistent_bytes, uint64_t expert_blob_bytes) noexcept {
    bool has_offload = false;
    for (const auto &r : requests) {
        if (r.type == ReadOnlyBufferType::Offload) { has_offload = true; break; }
    }
    uint32_t tile_bytes = static_cast<uint32_t>(kMinPageBytes);
    if (has_offload) {
        auto probe = device.create_sparse_buffer<uint32_t>(1u);
        if (!probe) {
            return Status::error(
                StatusCode::unsupported,
                "backend has no sparse-buffer support; pass --no-offload to host every expert "
                "persistently (fails closed when they do not fit)",
                "create_sparse_buffer<uint32_t>");
        }
        tile_bytes = static_cast<uint32_t>(probe.tile_size_bytes());
        probe = compute::SparseBuffer<uint32_t>{};
    }
    const bool is_vulkan = luisa::string_view{device.backend_name()} == "vk";
    auto sched = compute_schedule_config(_geometry, config, tile_bytes, persistent_bytes,
                                         expert_blob_bytes, is_vulkan);
    if (!sched.ok()) { return std::move(sched.status); }
    if (auto s = _manager.schedule(device, stream, std::move(requests), *sched.value); !s.ok()) {
        return s;
    }
    // Wave size: the number of experts that can be simultaneously resident.
    // Sub-page-packed formats conservatively assume one page per expert (a
    // scattered wave may touch one bin per expert).
    const auto stats = _manager.stats();
    if (has_offload) {
        const uint64_t pages_per_expert =
            std::max<uint64_t>(1u, ceil_div_u64(expert_blob_bytes, stats.page_size_bytes));
        const uint64_t wave = stats.max_physical_pages / pages_per_expert;
        _max_wave_experts =
            static_cast<uint32_t>(std::min<uint64_t>(_experts_per_layer, wave));
    } else {
        _max_wave_experts = _experts_per_layer;
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------
[[nodiscard]] const Qwen4PersistentTensor *
Qwen4WeightStore::persistent(Qwen4TensorRole role, uint32_t layer) const noexcept {
    const auto r = static_cast<uint32_t>(role);
    if (r >= _persistent_role_count) { return nullptr; }
    const uint32_t layer_slot = layer == kQwen4GlobalLayer ? _geometry.num_layers : layer;
    if (layer_slot > _geometry.num_layers) { return nullptr; }
    const size_t slot = static_cast<size_t>(layer_slot) * _persistent_role_count + r;
    if (slot >= _persistent_index.size()) { return nullptr; }
    const uint32_t idx = _persistent_index[slot];
    return idx == UINT32_MAX ? nullptr : &_persistent[idx];
}

void Qwen4WeightStore::rebuild_persistent_index() noexcept {
    // The role dimension adapts to the enum: one slot past the largest role the
    // store actually registered (a new Qwen4TensorRole value just widens it).
    uint32_t role_count = 0u;
    for (const auto role : _persistent_roles) {
        role_count = std::max(role_count, static_cast<uint32_t>(role) + 1u);
    }
    _persistent_role_count = role_count;
    const size_t slots =
        (static_cast<size_t>(_geometry.num_layers) + 1u) * static_cast<size_t>(role_count);
    if (_persistent_index.size() != slots) { luisa::vector_resize(_persistent_index, slots); }
    std::fill(_persistent_index.begin(), _persistent_index.end(), UINT32_MAX);
    for (size_t i = 0u; i < _persistent_roles.size(); ++i) {
        const uint32_t layer = i < _persistent_layers.size() ? _persistent_layers[i]
                                                            : kQwen4GlobalLayer;
        const uint32_t layer_slot = layer == kQwen4GlobalLayer ? _geometry.num_layers : layer;
        if (layer_slot > _geometry.num_layers) { continue; }
        auto &slot = _persistent_index[static_cast<size_t>(layer_slot) * role_count +
                                       static_cast<uint32_t>(_persistent_roles[i])];
        // First registration wins, exactly like the former linear scan.
        if (slot == UINT32_MAX) { slot = static_cast<uint32_t>(i); }
    }
}

void Qwen4WeightStore::init_hot_scratch() noexcept {
    luisa::vector_resize(_wave_seen_stamp, static_cast<size_t>(_experts_per_layer));
    std::fill(_wave_seen_stamp.begin(), _wave_seen_stamp.end(), 0u);
    _wave_stamp = 0u;
    _wave_unique_ids.clear();
    _wave_names.clear();
    luisa::vector_resize(_hit_stamp, static_cast<size_t>(_experts_per_layer));
    std::fill(_hit_stamp.begin(), _hit_stamp.end(), 0u);
    _hit_epoch = 0u;
    // 1.0f matches ReadOnlyBufferRequest::importance, so an unchanged score never
    // has to be pushed to the manager.
    luisa::vector_resize(_expert_importance_last, static_cast<size_t>(_total_experts));
    std::fill(_expert_importance_last.begin(), _expert_importance_last.end(), 1.0f);
}

[[nodiscard]] const luisa::string &Qwen4WeightStore::expert_name(uint32_t layer, bool is_mtp,
                                                                 uint32_t expert_id) const noexcept {
    static const luisa::string kEmpty;
    const uint64_t trunk = static_cast<uint64_t>(_geometry.num_layers) * _experts_per_layer;
    const uint64_t idx =
        is_mtp ? trunk + expert_id : static_cast<uint64_t>(layer) * _experts_per_layer + expert_id;
    if (idx >= _expert_names.size()) { return kEmpty; }
    return _expert_names[static_cast<size_t>(idx)];
}

[[nodiscard]] bool Qwen4WeightStore::is_expert_resident(uint32_t layer, bool is_mtp,
                                                        uint32_t expert_id) const noexcept {
    if (is_mtp && !_has_mtp) { return false; }
    if (!is_mtp && layer >= _geometry.num_layers) { return false; }
    if (expert_id >= _experts_per_layer) { return false; }
    return _manager.is_resident(expert_name(layer, is_mtp, expert_id));
}

[[nodiscard]] Result<Qwen4WeightStore::ExpertWaveGuard> Qwen4WeightStore::acquire_expert_wave(
    uint32_t layer, bool is_mtp, luisa::span<const uint32_t> expert_ids) noexcept {
    if (is_mtp && !_has_mtp) {
        return Result<ExpertWaveGuard>::failure(StatusCode::invalid_argument,
                                                "MTP experts requested but the store has no MTP",
                                                "is_mtp");
    }
    if (!is_mtp && layer >= _geometry.num_layers) {
        return Result<ExpertWaveGuard>::failure(StatusCode::invalid_argument,
                                                "expert wave layer out of range", "layer");
    }
    // Deduplicate, preserving first-seen order; validate ids. The scratch is
    // member state: one call stamp per expert instead of a fresh O(experts)
    // zeroed array (and a fresh id/name list) on every wave.
    auto &unique_ids = _wave_unique_ids;
    unique_ids.clear();
    ++_wave_stamp;
    if (_wave_stamp == 0u) {// wrapped: restart the epoch from a clean stamp array
        std::fill(_wave_seen_stamp.begin(), _wave_seen_stamp.end(), 0u);
        _wave_stamp = 1u;
    }
    const uint32_t stamp = _wave_stamp;
    for (const uint32_t e : expert_ids) {
        if (e >= _experts_per_layer) {
            return Result<ExpertWaveGuard>::failure(StatusCode::invalid_argument,
                                                    "expert id out of range", "expert_ids");
        }
        if (_wave_seen_stamp[e] != stamp) {
            _wave_seen_stamp[e] = stamp;
            unique_ids.emplace_back(e);
        }
    }
    if (unique_ids.empty()) {
        return Result<ExpertWaveGuard>::failure(StatusCode::invalid_argument,
                                                "expert wave is empty", "expert_ids");
    }
    if (unique_ids.size() > _max_wave_experts) {
        return Result<ExpertWaveGuard>::failure(
            StatusCode::out_of_memory,
            luisa::format("expert wave of {} exceeds the maximum of {} simultaneous experts",
                          unique_ids.size(), _max_wave_experts),
            "expert_ids");
    }
    const auto before = _manager.stats();
    uint64_t hits = 0u;
    auto &names = _wave_names;
    names.clear();
    names.reserve(unique_ids.size());
    for (const uint32_t e : unique_ids) {
        const auto &name = expert_name(layer, is_mtp, e);
        names.emplace_back(name);
        if (_manager.is_resident(name)) { ++hits; }
    }
    if (auto s = _manager.prepare(names); !s.ok()) {
        return Result<ExpertWaveGuard>::failure(std::move(s));
    }
    ExpertWaveGuard guard;
    guard._store = this;
    guard._layer = layer;
    guard._is_mtp = is_mtp;
    guard._pins.reserve(unique_ids.size());
    guard._views.reserve(unique_ids.size());
    for (const uint32_t e : unique_ids) {
        const auto &name = expert_name(layer, is_mtp, e);
        auto pin = _manager.acquire_pinned(name);
        if (!pin.ok()) { return Result<ExpertWaveGuard>::failure(std::move(pin.status)); }
        guard._pins.emplace_back(std::move(*pin.value));
        auto blob = _manager.get_buffer_view<uint32_t>(name);
        if (!blob.ok()) { return Result<ExpertWaveGuard>::failure(std::move(blob.status)); }
        Qwen4ExpertViews v;
        v.layer = layer;
        v.expert_id = e;
        v.is_mtp = is_mtp;
        const auto &L = _expert_layout;
        v.gate_up = blob.value->subview(static_cast<size_t>(L.gate_up_word_offset),
                                        static_cast<size_t>(L.gate_up_words));
        v.down = blob.value->subview(static_cast<size_t>(L.down_word_offset),
                                     static_cast<size_t>(L.down_words));
        if (L.scales_gate_up_words != 0u) {
            v.scales_gate_up =
                blob.value
                    ->subview(static_cast<size_t>(L.scales_gate_up_word_offset),
                              static_cast<size_t>(L.scales_gate_up_words))
                    .as<float>();
            v.scales_down =
                blob.value
                    ->subview(static_cast<size_t>(L.scales_down_word_offset),
                              static_cast<size_t>(L.scales_down_words))
                    .as<float>();
        }
        guard._views.emplace_back(v);
    }
    const auto after = _manager.stats();
    guard._cache_hits = hits;
    guard._cache_misses = unique_ids.size() - hits;
    guard._evictions_delta = after.eviction_count - before.eviction_count;
    guard._upload_bytes_delta = after.upload_bytes - before.upload_bytes;
    _cache_hits += hits;
    _cache_misses += unique_ids.size() - hits;
    return Result<ExpertWaveGuard>::success(std::move(guard));
}

[[nodiscard]] Status Qwen4WeightStore::record_router_hits(
    uint32_t layer, bool is_mtp, luisa::span<const uint32_t> expert_ids) noexcept {
    if (is_mtp && !_has_mtp) {
        return Status::error(StatusCode::invalid_argument, "MTP router hits without MTP", "is_mtp");
    }
    if (!is_mtp && layer >= _geometry.num_layers) {
        return Status::error(StatusCode::invalid_argument, "router hit layer out of range", "layer");
    }
    const uint64_t trunk = static_cast<uint64_t>(_geometry.num_layers) * _experts_per_layer;
    const uint64_t base = is_mtp ? trunk : static_cast<uint64_t>(layer) * _experts_per_layer;
    // O(K) hit marking with an epoch stamp (no O(experts * K) rescan and no
    // per-call O(experts) clear of the scratch array).
    ++_hit_epoch;
    if (_hit_epoch == 0u) {// wrapped: restart the epoch from a clean stamp array
        std::fill(_hit_stamp.begin(), _hit_stamp.end(), 0u);
        _hit_epoch = 1u;
    }
    const uint32_t epoch = _hit_epoch;
    for (const uint32_t id : expert_ids) {
        if (id < _experts_per_layer) { _hit_stamp[id] = epoch; }
    }
    for (uint32_t e = 0u; e < _experts_per_layer; ++e) {
        const bool hit = _hit_stamp[e] == epoch;
        auto &ema = _expert_importance_ema[static_cast<size_t>(base + e)];
        ema = 0.95f * ema + 0.05f * (hit ? 1.0f : 0.0f);
        const float importance = std::min(10.0f, std::max(0.05f, ema));
        auto &last = _expert_importance_last[static_cast<size_t>(base + e)];
        if (importance == last) { continue; }// the manager already holds this score
        last = importance;
        if (auto s = _manager.set_importance(expert_name(layer, is_mtp, e), importance); !s.ok()) {
            return s;
        }
    }
    return Status::success();
}

[[nodiscard]] luisa::qwen::ReadOnlyBufferStats Qwen4WeightStore::buffer_stats() const noexcept {
    return _manager.stats();
}

void Qwen4WeightStore::trim_free_heaps() noexcept { _manager.trim_free_heaps(); }

}// namespace luisa::qwen4
