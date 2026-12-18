// Qwen4-35B-A3B engine layer -- device weight store implementation.
// Rule 1: only routed MoE experts are offloadable; everything else is
// persistent. No exceptions, no RTTI.
#include "inference/qwen4/qwen4_weights.h"
#include "inference/qwen4/qwen4_profile.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#include <marl/scheduler.h>
#include <luisa/core/fiber.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/optional.h>

namespace luisa::qwen4
{

// Host-side resources of the raw Q8_0 expert repack (W1):
// - raw[3]: one reusable GGUF read scratch per matrix worker (grow-only across
//   chunks and sources within one expert job). Concurrent expert jobs own
//   independent resources so their scratch can never alias;
// - read_mutex: serializes the non-mmap GGUF stdio fallback, whose FILE* is
//   shared; mapped readers are lock-free and concurrent;
// - owned_scheduler: bound lazily only when parallel repacking is requested
//   and the calling thread has no fiber scheduler yet (the engine's PLE
//   provider normally binds one on the same thread first). It is bound on the
//   calling thread and unbound on destruction, like the ngram provider.
struct Qwen4RawPackResources {
    luisa::vector<std::byte>                raw[3];
    std::mutex                              read_mutex;
    luisa::optional<luisa::fiber::scheduler> owned_scheduler{luisa::nullopt};
    std::thread::id                         scheduler_thread{};
    // Per-expert jobs own their raw[] scratch, but non-mapped GGUF readers
    // still share FILE state across jobs. The request factory points this at
    // the context-wide mutex; standalone/eager packing keeps the local mutex.
    std::mutex                             *read_mutex_override{nullptr};
    [[nodiscard]] std::mutex *read_mutex_for_io() noexcept {
        return read_mutex_override != nullptr ? read_mutex_override : &read_mutex;
    }

    // True when the caller may dispatch fibers for the three matrix jobs.
    // Binds the owned 3-worker scheduler on first use when no scheduler is
    // already bound to this thread.
    [[nodiscard]] bool parallel_ready() noexcept
    {
        if (marl::Scheduler::get() != nullptr) { return true; }
        const auto self = std::this_thread::get_id();
        if (owned_scheduler.has_value()) { return scheduler_thread == self; }
        owned_scheduler.emplace(3u);
        scheduler_thread = self;
        return true;
    }
};

// Lifetime-safe context for lazy real-GGUF expert factories: it owns a REOPENED
// shard set (never borrows the caller's GgufSplitSet) plus copies of the
// geometry, expert layout and expert source descriptors. GGUF/model callers may
// therefore be destroyed before the engine.
struct Qwen4LazyExpertContext {
    GgufSplitSet                  gguf;
    Qwen4Geometry                 geometry{};
    Qwen4ExpertLayout             layout{};
    luisa::vector<Qwen4TensorRef> refs; // parallel to model.expert_tensors()
    bool                          parallel_expert_repack{true};
    uint64_t                      fingerprint_hash{0u}; // PR-9C content-cache key prefix
    Qwen4RawPackResources         raw_pack;
    // The manager may produce different experts concurrently. Mapped GGUF
    // reads are independent; a non-mapped stdio fallback is serialized as a
    // whole factory so its shared reader state cannot race between experts.
    std::mutex                   nonmapped_factory_mutex;
};

Qwen4WeightStore::~Qwen4WeightStore() noexcept = default;

namespace
{

using luisa::qwen::ReadOnlyBufferManager;
using luisa::qwen::ReadOnlyBufferPlannerPolicy;
using luisa::qwen::ReadOnlyBufferRequest;
using luisa::qwen::ReadOnlyBufferScheduleConfig;
using luisa::qwen::ReadOnlyBufferType;

constexpr uint64_t kMinPageBytes = 2ull * 1024ull * 1024ull;
constexpr uint64_t kBlobAlignment = 256ull;
// Vulkan maxMemoryAllocationCount safety cap (Plan 01 section 3.2).
constexpr uint64_t kVulkanMaxPageHeaps = 3072ull;

[[nodiscard]] constexpr uint64_t ceil_div_u64(uint64_t a, uint64_t b) noexcept
{
    return a / b + (a % b != 0u ? 1u : 0u);
}

[[nodiscard]] constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept
{
    return (v + a - 1u) & ~(a - 1u);
}

// Packed-word count of `elements` values in `format`.
[[nodiscard]] uint64_t packed_words(uint64_t elements, Qwen4WeightFormat format) noexcept
{
    switch (format)
    {
    case Qwen4WeightFormat::bf16:
        return (elements + 1u) / 2u;
    case Qwen4WeightFormat::fp8_e4m3:
        return (elements + 3u) / 4u;
    case Qwen4WeightFormat::q8_0:
        return elements / 4u;
    case Qwen4WeightFormat::w4_a16:
        return elements / 8u;
    }
    return 0u;
}

[[nodiscard]] uint64_t scale_floats(uint64_t k, uint64_t n, Qwen4WeightFormat format, uint32_t group) noexcept
{
    switch (format)
    {
    case Qwen4WeightFormat::bf16:
        return 0u;
    case Qwen4WeightFormat::fp8_e4m3:
        return n * luisa::qwen::fp8_group_count(k);
    case Qwen4WeightFormat::q8_0:
        return n * luisa::qwen::q8_0_group_count(k);
    case Qwen4WeightFormat::w4_a16:
        return n * luisa::qwen::w4_group_count(k, group);
    }
    return 0u;
}

[[nodiscard]] bool role_is_f32_kind(Qwen4TensorRole role, uint64_t cols) noexcept
{
    return cols == 1u || role == Qwen4TensorRole::gdn_conv1d_weight ||
           role == Qwen4TensorRole::ple_conv_weight;
}

// ---------------------------------------------------------------------------
// Host-side accumulation of one packed matrix (chunked packing).
// ---------------------------------------------------------------------------
// Validate one packed matrix geometry (k cols, n rows) and return its element
// count. Shared by the vector-backed target, the span-backed target and the
// expert blob layout so they all reject the same malformed shapes.
[[nodiscard]] Status validate_matrix_pack_geometry(
    Qwen4WeightFormat format, uint32_t group, uint64_t k, uint64_t n, uint64_t& elements
) noexcept
{
    elements = 0u;
    if (k == 0u || n == 0u || !luisa::qwen::checked_mul(k, n, elements))
    {
        return Status::error(StatusCode::invalid_argument, "invalid matrix geometry", "k/n");
    }
    if (format == Qwen4WeightFormat::q8_0 && k % 32u != 0u)
    {
        return Status::error(StatusCode::invalid_argument, "q8_0 requires K % 32 == 0", "k");
    }
    if (format == Qwen4WeightFormat::w4_a16)
    {
        if (auto s = luisa::qwen::validate_w4_geometry(k, group); !s.ok()) { return s; }
    }
    // Chunked packing places chunks at word offsets derived from row
    // boundaries; whole-word chunks need K to be word-aligned.
    if ((format == Qwen4WeightFormat::bf16 && k % 2u != 0u) ||
        (format == Qwen4WeightFormat::fp8_e4m3 && k % 4u != 0u))
    {
        return Status::error(StatusCode::invalid_argument, "chunked packing requires a word-aligned K", "k");
    }
    return Status::success();
}

// Pack `values` (whole rows starting at canonical row `row0`) into whole-matrix
// words/scales destinations. Shared by MatrixPackTarget (vector-backed) and
// MatrixSpanTarget (packs straight into an expert blob sub-region).
[[nodiscard]] Status pack_matrix_f32_rows(
    luisa::span<uint32_t> words, luisa::span<float> scales,
    uint64_t row0, luisa::span<const float> values,
    uint64_t k, uint64_t n, Qwen4WeightFormat format, uint32_t group
) noexcept
{
    if (k == 0u || values.size() % k != 0u)
    {
        return Status::error(StatusCode::invalid_argument, "chunk is not whole rows", "values");
    }
    const uint64_t rows = values.size() / k;
    if (row0 > n || rows > n - row0)
    {
        return Status::error(StatusCode::invalid_argument, "chunk out of range", "row0");
    }
    const uint64_t elements = values.size();
    const uint64_t groups_per_row = scale_floats(k, 1u, format, group);
    luisa::span<uint32_t> word_dst;
    luisa::span<float> scale_dst;
    switch (format)
    {
    case Qwen4WeightFormat::bf16:
        word_dst = words.subspan(static_cast<size_t>(row0 * k / 2u), static_cast<size_t>(elements / 2u));
        break;
    case Qwen4WeightFormat::fp8_e4m3:
    case Qwen4WeightFormat::q8_0:
        word_dst = words.subspan(static_cast<size_t>(row0 * k / 4u), static_cast<size_t>(elements / 4u));
        break;
    case Qwen4WeightFormat::w4_a16:
        word_dst = words.subspan(static_cast<size_t>(row0 * k / 8u), static_cast<size_t>(elements / 8u));
        break;
    }
    if (groups_per_row != 0u)
    {
        scale_dst = scales.subspan(
            static_cast<size_t>(row0 * groups_per_row),
            static_cast<size_t>(rows * groups_per_row)
        );
    }
    return qwen4_pack_matrix_f32(values, k, rows, format, group, word_dst, scale_dst);
}

struct MatrixPackTarget {
    Qwen4WeightFormat format{Qwen4WeightFormat::bf16};
    uint32_t group{0};
    uint64_t k{0};
    uint64_t n{0};
    luisa::vector<uint32_t> words;
    luisa::vector<float> scales;

    [[nodiscard]] Status init(Qwen4WeightFormat fmt, uint32_t grp, uint64_t k_, uint64_t n_) noexcept
    {
        uint64_t elements = 0u;
        if (auto s = validate_matrix_pack_geometry(fmt, grp, k_, n_, elements); !s.ok()) { return s; }
        format = fmt;
        group = grp;
        k = k_;
        n = n_;
        // Every word/scale of the target is rewritten by add_chunk() before it
        // is read (the chunk offsets tile the whole matrix), so the zero fill of
        // assign() is pure overhead.
        luisa::vector_resize(words, static_cast<size_t>(packed_words(elements, format)));
        luisa::vector_resize(scales, static_cast<size_t>(scale_floats(k, n, format, group)));
        return Status::success();
    }

    [[nodiscard]] Status add_chunk(uint64_t row0, luisa::span<const float> values) noexcept
    {
        return pack_matrix_f32_rows(
            luisa::span<uint32_t>{words}, luisa::span<float>{scales},
            row0, values, k, n, format, group
        );
    }
};

// Span-backed matrix pack target: packs chunks straight into an expert blob
// sub-region (no intermediate words/scales vectors, no post-pack memcpy).
struct MatrixSpanTarget {
    Qwen4WeightFormat format{Qwen4WeightFormat::bf16};
    uint32_t group{0};
    uint64_t k{0};
    uint64_t n{0};
    luisa::span<uint32_t> words;
    luisa::span<float> scales;

    [[nodiscard]] Status init(
        Qwen4WeightFormat fmt, uint32_t grp, uint64_t k_, uint64_t n_,
        luisa::span<uint32_t> words_, luisa::span<float> scales_
    ) noexcept
    {
        uint64_t elements = 0u;
        if (auto s = validate_matrix_pack_geometry(fmt, grp, k_, n_, elements); !s.ok()) { return s; }
        if (static_cast<uint64_t>(words_.size()) != packed_words(elements, fmt) ||
            static_cast<uint64_t>(scales_.size()) != scale_floats(k_, n_, fmt, grp))
        {
            return Status::error(StatusCode::internal_error, "matrix destination has the wrong words/scales size", "target");
        }
        format = fmt;
        group = grp;
        k = k_;
        n = n_;
        words = words_;
        scales = scales_;
        return Status::success();
    }

    [[nodiscard]] Status add_chunk(uint64_t row0, luisa::span<const float> values) noexcept
    {
        return pack_matrix_f32_rows(words, scales, row0, values, k, n, format, group);
    }
};

template<typename T>
[[nodiscard]] luisa::span<T> blob_span(
    luisa::vector<std::byte>& blob, uint64_t byte_off, uint64_t count
) noexcept
{
    if (count == 0u) { return {}; }
    return luisa::span<T>{
        reinterpret_cast<T*>(blob.data() + byte_off), static_cast<size_t>(count)
    };
}

// One validated expert blob layout: gate/up/down word and scale sub-regions
// (byte offsets + element counts) derived from a Qwen4ExpertLayout. Every
// sub-region is 4-byte aligned, ordered, disjoint and inside total_bytes; all
// remaining bytes are alignment gaps that must be explicitly zeroed so the
// output blob is bit-identical regardless of previous vector contents.
struct ExpertBlobPacking {
    Qwen4WeightFormat format{Qwen4WeightFormat::bf16};
    uint32_t scale_group{0};
    uint64_t gate_cols{0};// K of gate/up (hidden_size)
    uint64_t gate_rows{0};// N of gate/up (moe_intermediate_size)
    uint64_t down_cols{0};// K of down (moe_intermediate_size)
    uint64_t down_rows{0};// N of down (hidden_size)
    uint64_t gate_words{0};
    uint64_t up_words{0};
    uint64_t down_words{0};
    uint64_t gate_scales{0};// float counts
    uint64_t up_scales{0};
    uint64_t down_scales{0};
    uint64_t gate_off{0};
    uint64_t up_off{0};
    uint64_t down_off{0};
    uint64_t gate_scale_off{0};
    uint64_t up_scale_off{0};
    uint64_t down_scale_off{0};
    uint64_t gate_bytes{0};
    uint64_t up_bytes{0};
    uint64_t down_bytes{0};
    uint64_t gate_scale_bytes{0};
    uint64_t up_scale_bytes{0};
    uint64_t down_scale_bytes{0};
    uint64_t total_bytes{0};

    [[nodiscard]] static Status compute(const Qwen4ExpertLayout& layout, ExpertBlobPacking& out) noexcept
    {
        out = ExpertBlobPacking{};
        const auto bad = [](const char* what) {
            return Status::error(StatusCode::invalid_argument, "invalid expert blob layout", what);
        };
        const uint64_t H = layout.gate_up_cols;
        const uint64_t I = layout.down_cols;
        if (H == 0u || I == 0u || I > UINT64_MAX / 2u ||
            layout.down_rows != H || layout.gate_up_rows != 2u * I)
        {
            return bad("geometry");
        }
        uint64_t gate_elements = 0u, down_elements = 0u;
        if (auto s = validate_matrix_pack_geometry(layout.format, layout.scale_group, H, I, gate_elements);
            !s.ok())
        {
            return s;
        }
        if (auto s = validate_matrix_pack_geometry(layout.format, layout.scale_group, I, H, down_elements);
            !s.ok())
        {
            return s;
        }
        out.format = layout.format;
        out.scale_group = layout.scale_group;
        out.gate_cols = H;
        out.gate_rows = I;
        out.down_cols = I;
        out.down_rows = H;
        out.gate_words = packed_words(gate_elements, layout.format);
        out.up_words = out.gate_words;
        out.down_words = packed_words(down_elements, layout.format);
        out.gate_scales = scale_floats(H, I, layout.format, layout.scale_group);
        out.up_scales = out.gate_scales;
        out.down_scales = scale_floats(I, H, layout.format, layout.scale_group);
        uint64_t gate_up_words = 0u, gate_up_scales = 0u;
        if (!luisa::qwen::checked_add(out.gate_words, out.up_words, gate_up_words) ||
            !luisa::qwen::checked_add(out.gate_scales, out.up_scales, gate_up_scales) ||
            gate_up_words != layout.gate_up_words ||
            out.down_words != layout.down_words ||
            gate_up_scales != layout.scales_gate_up_words ||
            out.down_scales != layout.scales_down_words)
        {
            return bad("words/scales");
        }
        if (!luisa::qwen::checked_mul(out.gate_words, 4u, out.gate_bytes) ||
            !luisa::qwen::checked_mul(out.up_words, 4u, out.up_bytes) ||
            !luisa::qwen::checked_mul(out.down_words, 4u, out.down_bytes) ||
            !luisa::qwen::checked_mul(out.gate_scales, 4u, out.gate_scale_bytes) ||
            !luisa::qwen::checked_mul(out.up_scales, 4u, out.up_scale_bytes) ||
            !luisa::qwen::checked_mul(out.down_scales, 4u, out.down_scale_bytes) ||
            !luisa::qwen::checked_mul(layout.gate_up_word_offset, 4u, out.gate_off) ||
            !luisa::qwen::checked_mul(layout.down_word_offset, 4u, out.down_off) ||
            !luisa::qwen::checked_mul(layout.scales_gate_up_word_offset, 4u, out.gate_scale_off) ||
            !luisa::qwen::checked_mul(layout.scales_down_word_offset, 4u, out.down_scale_off))
        {
            return bad("byte offsets");
        }
        uint64_t gate_up_end = 0u, down_end = 0u, gate_up_scale_end = 0u, down_scale_end = 0u;
        if (!luisa::qwen::checked_add(out.gate_off, out.gate_bytes, out.up_off) ||
            !luisa::qwen::checked_add(out.up_off, out.up_bytes, gate_up_end) ||
            !luisa::qwen::checked_add(out.down_off, out.down_bytes, down_end) ||
            !luisa::qwen::checked_add(out.gate_scale_off, out.gate_scale_bytes, out.up_scale_off) ||
            !luisa::qwen::checked_add(out.up_scale_off, out.up_scale_bytes, gate_up_scale_end) ||
            !luisa::qwen::checked_add(out.down_scale_off, out.down_scale_bytes, down_scale_end) ||
            out.down_off < gate_up_end ||
            out.gate_scale_off < down_end ||
            out.down_scale_off < gate_up_scale_end ||
            down_scale_end > layout.total_bytes ||
            layout.total_bytes > SIZE_MAX)
        {
            return bad("sub-region bounds");
        }
        out.total_bytes = layout.total_bytes;
        return Status::success();
    }

    // Zero every byte outside the packed sub-regions (including any prefix
    // before gate_up_word_offset). Called after resizing the blob to
    // total_bytes and before the regions are written.
    void zero_gaps(luisa::vector<std::byte>& blob) const noexcept
    {
        std::byte* const dst = blob.data();
        const auto zero = [dst](uint64_t begin, uint64_t end) noexcept {
            if (end > begin) { std::memset(dst + begin, 0, static_cast<size_t>(end - begin)); }
        };
        zero(0u, gate_off);
        zero(up_off + up_bytes, down_off);
        zero(down_off + down_bytes, gate_scale_off);
        zero(up_scale_off + up_scale_bytes, down_scale_off);
        zero(down_scale_off + down_scale_bytes, total_bytes);
    }
};

// ---------------------------------------------------------------------------
// Raw Q8_0 source packing (H2)
// ---------------------------------------------------------------------------
[[nodiscard]] Status raw_q8_source_dims(const luisa::qwen::GgufTensorInfo& info, uint64_t& rows, uint64_t& cols) noexcept
{
    if (info.dims.empty())
    {
        return Status::error(StatusCode::invalid_argument, "empty Q8_0 source dimensions", info.name);
    }
    cols = info.dims[0];
    if (cols == 0u || cols % luisa::qwen::kQ8_0BlockSize != 0u)
    {
        return Status::error(StatusCode::unsupported, "Q8_0 source row is not a whole number of 32-element blocks", info.name);
    }
    if (info.dims.size() == 1u)
    {
        rows = 1u;
    }
    else if (info.dims.size() == 2u)
    {
        rows = info.dims[1];
    }
    else if (info.dims.size() == 3u)
    {
        if (!luisa::qwen::checked_mul(info.dims[1], info.dims[2], rows))
        {
            return Status::error(StatusCode::invalid_argument, "3-D Q8_0 source dimensions overflow", info.name);
        }
    }
    else
    {
        return Status::error(StatusCode::unsupported, "unsupported Q8_0 source rank", info.name);
    }
    if (rows == 0u)
    {
        return Status::error(StatusCode::invalid_argument, "empty Q8_0 source", info.name);
    }
    return Status::success();
}

[[nodiscard]] uint64_t raw_v_head_source_index(uint64_t canonical_head, uint32_t n_k_heads, uint32_t n_v_per_k) noexcept
{
    return (canonical_head % n_v_per_k) * n_k_heads + canonical_head / n_v_per_k;
}

[[nodiscard]] Status pack_q8_matrix_raw_impl(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry, const Qwen4TensorRef& ref,
    uint64_t rows, uint64_t cols, luisa::span<uint32_t> words,
    luisa::span<float> scales, luisa::vector<std::byte>& raw_scratch,
    std::mutex* read_mutex
) noexcept
{
    if (rows == 0u || cols == 0u || cols % luisa::qwen::kQ8_0BlockSize != 0u)
    {
        return Status::error(StatusCode::invalid_argument, "raw Q8_0 matrix requires a non-empty 32-aligned K", ref.name);
    }
    uint64_t elements = 0u;
    if (!luisa::qwen::checked_mul(rows, cols, elements) ||
        static_cast<uint64_t>(words.size()) != elements / 4u ||
        static_cast<uint64_t>(scales.size()) != elements / luisa::qwen::kQ8_0BlockSize)
    {
        return Status::error(StatusCode::internal_error, "raw Q8_0 destination has the wrong words/scales size", ref.name);
    }
    const uint64_t dst_blocks_per_row = cols / luisa::qwen::kQ8_0BlockSize;
    uint64_t       dst_row0           = 0u;
    for (const auto& source : ref.sources)
    {
        auto [reader, info] = source.mtp ? gguf.find_mtp_tensor(source.name) : gguf.find_tensor(source.name);
        if (info == nullptr)
        {
            return Status::error(StatusCode::not_found, "Q8_0 source tensor missing", source.name);
        }
        if (info->type != static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0))
        {
            return Status::error(StatusCode::unsupported, "raw Q8_0 packing requires a Q8_0 source", source.name);
        }
        uint64_t src_rows = 0u, src_cols = 0u;
        if (auto s = raw_q8_source_dims(*info, src_rows, src_cols); !s.ok()) { return s; }
        if (source.row_count == 0u || source.col_count != cols ||
            source.col_offset % luisa::qwen::kQ8_0BlockSize != 0u ||
            source.col_count % luisa::qwen::kQ8_0BlockSize != 0u)
        {
            return Status::error(StatusCode::invalid_argument, "raw Q8_0 source window is not 32-block aligned", source.name);
        }
        if (source.row_offset + source.row_count > src_rows ||
            source.col_offset + source.col_count > src_cols)
        {
            return Status::error(StatusCode::invalid_argument, "raw Q8_0 source window leaves the tensor", source.name);
        }
        const auto transform = source.transform;
        if (has_transform(transform, Qwen4TensorTransform::minus_one) ||
            has_transform(transform, Qwen4TensorTransform::negate_log) ||
            has_transform(transform, Qwen4TensorTransform::v_head_vector) ||
            has_transform(transform, Qwen4TensorTransform::v_head_channels))
        {
            return Status::error(StatusCode::unsupported, "raw Q8_0 packing cannot apply a dense value transform", source.name);
        }
        const bool permute_rows = has_transform(transform, Qwen4TensorTransform::v_head_rows);
        const bool permute_cols = has_transform(transform, Qwen4TensorTransform::v_head_cols);
        if (permute_rows && permute_cols)
        {
            return Status::error(StatusCode::unsupported, "raw Q8_0 packing does not combine V-head row/column transforms", source.name);
        }
        const uint32_t n_k             = geometry.gdn_qk_heads;
        const uint32_t n_v             = geometry.gdn_v_heads;
        uint64_t       row_head_dim    = 0u;
        uint64_t       col_head_blocks = 0u;
        if (permute_rows)
        {
            if (n_k == 0u || n_v == 0u || n_v % n_k != 0u ||
                source.row_count % n_v != 0u ||
                source.col_offset != 0u || source.col_count != src_cols ||
                cols != src_cols)
            {
                return Status::error(StatusCode::unsupported, "raw Q8_0 v_head_rows window is unsupported", source.name);
            }
            row_head_dim = source.row_count / n_v;
            if (row_head_dim != 1u && row_head_dim != geometry.gdn_head_dim)
            {
                return Status::error(StatusCode::unsupported, "raw Q8_0 v_head_rows head_dim is not 1 or gdn_head_dim", source.name);
            }
        }
        if (permute_cols)
        {
            if (n_k == 0u || n_v == 0u || n_v % n_k != 0u ||
                cols % n_v != 0u)
            {
                return Status::error(StatusCode::unsupported, "raw Q8_0 v_head_cols window is unsupported", source.name);
            }
            const uint64_t col_head_dim = cols / n_v;
            if (col_head_dim != geometry.gdn_head_dim ||
                col_head_dim % luisa::qwen::kQ8_0BlockSize != 0u ||
                source.col_offset != 0u || source.col_count != src_cols ||
                source.row_count != rows || ref.sources.size() != 1u)
            {
                return Status::error(StatusCode::unsupported, "raw Q8_0 v_head_cols window is unsupported", source.name);
            }
            col_head_blocks = col_head_dim / luisa::qwen::kQ8_0BlockSize;
        }
        const uint64_t src_blocks_per_row = src_cols / luisa::qwen::kQ8_0BlockSize;
        const uint64_t src_row_bytes      = src_blocks_per_row * luisa::qwen::kQ8_0BlockBytes;
        uint64_t       window_bytes       = 0u;
        if (!luisa::qwen::checked_mul(source.row_count, src_row_bytes, window_bytes))
        {
            return Status::error(StatusCode::invalid_argument, "Q8_0 source window overflows", source.name);
        }
        const uint64_t src_block_base = source.col_offset / luisa::qwen::kQ8_0BlockSize;
        const uint32_t per_k          = n_v == 0u || n_k == 0u ? 0u : n_v / n_k;
        const auto     copy_row       = [&](uint64_t dst_row, const std::byte* src_row) {
            const uint64_t dst_scale_base = dst_row * dst_blocks_per_row;
            const uint64_t dst_word_base  = dst_scale_base * (luisa::qwen::kQ8_0BlockSize / 4u);
            // One 32-byte little-endian code copy per block (4 codes per word,
            // low element first), and the fast bit-identical scale widening.
            const auto store_block = [&](uint64_t dst_block, const std::byte* block) noexcept {
                uint16_t bits = 0u;
                std::memcpy(&bits, block, 2u);
                scales[dst_scale_base + dst_block] = luisa::qwen::fp16_to_f32_fast(bits);
                uint32_t* const dst =
                    words.data() + dst_word_base + dst_block * (luisa::qwen::kQ8_0BlockSize / 4u);
                if constexpr (std::endian::native == std::endian::little)
                {
                    std::memcpy(dst, block + 2u, luisa::qwen::kQ8_0BlockSize);
                }
                else
                {
                    for (uint32_t w = 0u; w < luisa::qwen::kQ8_0BlockSize / 4u; ++w)
                    {
                        const std::byte* codes = block + 2u + w * 4u;
                        uint32_t         word  = 0u;
                        for (uint32_t j = 0u; j < 4u; ++j)
                        {
                            word |= static_cast<uint32_t>(static_cast<uint8_t>(codes[j]))
                                    << (8u * j);
                        }
                        dst[w] = word;
                    }
                }
            };
            if (!permute_cols)
            {
                const std::byte* block = src_row + src_block_base * luisa::qwen::kQ8_0BlockBytes;
                for (uint64_t b = 0u; b < dst_blocks_per_row; ++b,
                              block += luisa::qwen::kQ8_0BlockBytes)
                {
                    store_block(b, block);
                }
            }
            else
            {
                for (uint64_t b = 0u; b < dst_blocks_per_row; ++b)
                {
                    const uint64_t head   = b / col_head_blocks;
                    const uint64_t within = b % col_head_blocks;
                    const uint64_t t      = raw_v_head_source_index(head, n_k, per_k);
                    const std::byte* block =
                        src_row + (src_block_base + t * col_head_blocks + within) *
                                      luisa::qwen::kQ8_0BlockBytes;
                    store_block(b, block);
                }
            }
        };
        // Mapped readers are lock-free concurrent memcpys; the stdio fallback
        // shares one FILE*, so only that path takes the read mutex.
        const auto read_at = [&](uint64_t offset, luisa::span<std::byte> out) noexcept -> Status {
            if (reader->is_mapped() || read_mutex == nullptr)
            {
                return reader->read_tensor_bytes_at(*info, offset, out);
            }
            std::lock_guard<std::mutex> lock{*read_mutex};
            return reader->read_tensor_bytes_at(*info, offset, out);
        };
        if (permute_rows)
        {
            luisa::vector_resize(raw_scratch, static_cast<size_t>(window_bytes));
            if (auto s = read_at(source.row_offset * src_row_bytes, raw_scratch); !s.ok())
            {
                return s;
            }
            for (uint64_t d = 0u; d < source.row_count; ++d)
            {
                const uint64_t head    = d / row_head_dim;
                const uint64_t within  = d % row_head_dim;
                const uint64_t t       = raw_v_head_source_index(head, n_k, per_k);
                const uint64_t src_rel = t * row_head_dim + within;
                copy_row(dst_row0 + d, raw_scratch.data() + src_rel * src_row_bytes);
            }
        }
        else
        {
            const uint64_t chunk_rows =
                std::max<uint64_t>(1u, (8ull * 1024ull * 1024ull) / std::max<uint64_t>(1u, src_row_bytes));
            for (uint64_t done = 0u; done < source.row_count; done += chunk_rows)
            {
                const uint64_t n = std::min(chunk_rows, source.row_count - done);
                luisa::vector_resize(raw_scratch, static_cast<size_t>(n * src_row_bytes));
                if (auto s = read_at((source.row_offset + done) * src_row_bytes, raw_scratch); !s.ok())
                {
                    return s;
                }
                for (uint64_t r = 0u; r < n; ++r)
                {
                    copy_row(dst_row0 + done + r, raw_scratch.data() + r * src_row_bytes);
                }
            }
        }
        dst_row0 += source.row_count;
    }
    if (dst_row0 != rows)
    {
        return Status::error(StatusCode::invalid_argument, "raw Q8_0 source rows do not fill the canonical matrix", ref.name);
    }
    return Status::success();
}

// Pack the three routed-expert matrices straight into their disjoint
// Qwen4ExpertLayout sub-regions of `blob` (no intermediate matrix vectors and
// no post-pack memcpy). With `parallel` the gate/up/down packs run concurrently
// (one fiber per matrix, each with its own read scratch and disjoint
// destination span); the blob is bit-identical either way.
[[nodiscard]] Status build_q8_expert_blob_raw(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry, const Qwen4ExpertLayout& layout,
    luisa::span<const Qwen4TensorRef> refs, luisa::vector<std::byte>& blob,
    bool parallel, Qwen4RawPackResources& resources
) noexcept
{
    if (layout.format != Qwen4WeightFormat::q8_0 || refs.size() != 3u)
    {
        return Status::error(StatusCode::unsupported, "raw Q8_0 expert packing requires three Q8_0 refs", "expert");
    }
    ExpertBlobPacking p;
    if (auto s = ExpertBlobPacking::compute(layout, p); !s.ok()) { return s; }
    luisa::vector_resize(blob, static_cast<size_t>(p.total_bytes));
    p.zero_gaps(blob);
    auto gate_words  = blob_span<uint32_t>(blob, p.gate_off, p.gate_words);
    auto up_words    = blob_span<uint32_t>(blob, p.up_off, p.up_words);
    auto down_words  = blob_span<uint32_t>(blob, p.down_off, p.down_words);
    auto gate_scales = blob_span<float>(blob, p.gate_scale_off, p.gate_scales);
    auto up_scales   = blob_span<float>(blob, p.up_scale_off, p.up_scales);
    auto down_scales = blob_span<float>(blob, p.down_scale_off, p.down_scales);
    const auto pack_one = [&](uint32_t job) noexcept -> Status {
        switch (job)
        {
        case 0u:
            return pack_q8_matrix_raw_impl(gguf, geometry, refs[0], p.gate_rows, p.gate_cols,
                                           gate_words, gate_scales, resources.raw[0], resources.read_mutex_for_io());
        case 1u:
            return pack_q8_matrix_raw_impl(gguf, geometry, refs[1], p.gate_rows, p.gate_cols,
                                           up_words, up_scales, resources.raw[1], resources.read_mutex_for_io());
        default:
            return pack_q8_matrix_raw_impl(gguf, geometry, refs[2], p.down_rows, p.down_cols,
                                           down_words, down_scales, resources.raw[2], resources.read_mutex_for_io());
        }
    };
    Status results[3];
    if (parallel && resources.parallel_ready())
    {
        luisa::fiber::parallel(3u, [&](uint32_t job) noexcept { results[job] = pack_one(job); });
    }
    else
    {
        results[0] = pack_one(0u);
        results[1] = pack_one(1u);
        results[2] = pack_one(2u);
    }
    for (uint32_t job = 0u; job < 3u; ++job)
    {
        if (!results[job].ok()) { return results[job]; }
    }
    return Status::success();
}

// Decode a GGUF matrix (F32/BF16/Q8_0 source) chunk by chunk into FP32 rows.
// fn(row0, rows, values) is invoked per chunk; a chunk failure aborts.
template<typename F>
[[nodiscard]] Status read_matrix_chunks(luisa::qwen::GgufReader& reader, const luisa::qwen::GgufTensorInfo& info, uint64_t k, uint64_t n, F&& fn) noexcept
{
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
    if (info.type == q8_0 && k % 32u != 0u)
    {
        return Status::error(StatusCode::invalid_argument, "Q8_0 source matrix requires K % 32 == 0", info.name);
    }
    for (uint64_t row0 = 0u; row0 < n; row0 += chunk_rows)
    {
        const uint64_t rows = std::min<uint64_t>(chunk_rows, n - row0);
        const uint64_t elems = rows * k;
        if (info.type == f32)
        {
            if (auto s = reader.read_tensor_bytes_at(
                    info, row0 * k * 4u,
                    luisa::span<std::byte>{reinterpret_cast<std::byte *>(buf.data()),
                                            static_cast<size_t>(elems * 4u) }
                );
                !s.ok())
            {
                return s;
            }
        }
        else if (info.type == bf16)
        {
            luisa::vector_resize(raw, static_cast<size_t>(elems * 2u));
            if (auto s = reader.read_tensor_bytes_at(info, row0 * k * 2u, raw); !s.ok())
            {
                return s;
            }
            for (uint64_t i = 0u; i < elems; ++i)
            {
                const auto lo = static_cast<uint32_t>(static_cast<uint8_t>(raw[2u * i]));
                const auto hi = static_cast<uint32_t>(static_cast<uint8_t>(raw[2u * i + 1u]));
                buf[static_cast<size_t>(i)] =
                    luisa::qwen::bf16_to_f32(static_cast<uint16_t>(lo | (hi << 8u)));
            }
        }
        else if (info.type == q8_0)
        {
            const uint64_t row_bytes = (k / 32u) * luisa::qwen::kQ8_0BlockBytes;
            luisa::vector_resize(raw, static_cast<size_t>(rows * row_bytes));
            if (auto s = reader.read_tensor_bytes_at(info, row0 * row_bytes, raw); !s.ok())
            {
                return s;
            }
            const uint64_t blocks = elems / 32u;
            for (uint64_t b = 0u; b < blocks; ++b)
            {
                const std::byte *src = raw.data() + b * luisa::qwen::kQ8_0BlockBytes;
                uint16_t bits = 0;
                std::memcpy(&bits, src, 2u);
                const float scale = luisa::qwen::fp16_to_f32(bits);
                for (uint32_t j = 0u; j < 32u; ++j)
                {
                    buf[static_cast<size_t>(b * 32u + j)] =
                        scale * static_cast<float>(static_cast<int8_t>(src[2u + j]));
                }
            }
        }
        else
        {
            return Status::error(StatusCode::unsupported, "unsupported matrix source dtype", info.name);
        }
        if (auto s =
                fn(row0, rows, luisa::span<const float>{buf.data(), static_cast<size_t>(elems)});
            !s.ok())
        {
            return s;
        }
    }
    return Status::success();
}

// Decode a whole GGUF matrix to FP32 (experts: a single expert is ~12 MiB).
[[nodiscard]] Status read_matrix_f32(luisa::qwen::GgufReader& reader, const luisa::qwen::GgufTensorInfo& info, uint64_t k, uint64_t n, luisa::vector<float>& out) noexcept
{
    luisa::vector_resize(out, static_cast<size_t>(k * n));
    return read_matrix_chunks(reader, info, k, n, [&](uint64_t row0, uint64_t rows, luisa::span<const float> v) {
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
[[nodiscard]] Status build_matrix_blob(luisa::span<const float> values, uint64_t k, uint64_t n, Qwen4WeightFormat format, uint32_t group, PersistentBuild& out) noexcept
{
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
    if (scales_off > data_bytes)
    {
        std::memset(out.blob.data() + data_bytes, 0, static_cast<size_t>(scales_off - data_bytes));
    }
    if (scales_bytes != 0u)
    {
        std::memcpy(out.blob.data() + scales_off, target.scales.data(), scales_bytes);
    }
    return Status::success();
}

// Assemble one expert blob [gate_up | down | scales_gate_up | scales_down]
// from the three FP32 matrices (Plan 01 section 3.1). Packs straight into the
// validated blob sub-regions (no intermediate words/scales vectors and no
// post-pack memcpy); alignment gaps are explicitly zeroed so the blob is
// bit-identical to the former whole-blob zero fill.
[[nodiscard]] Status build_expert_blob(const Qwen4ExpertLayout& layout, luisa::span<const float> gate, luisa::span<const float> up, luisa::span<const float> down, luisa::vector<std::byte>& blob) noexcept
{
    ExpertBlobPacking p;
    if (auto s = ExpertBlobPacking::compute(layout, p); !s.ok()) { return s; }
    uint64_t gate_elements = 0u, down_elements = 0u;
    if (!luisa::qwen::checked_mul(p.gate_rows, p.gate_cols, gate_elements) ||
        !luisa::qwen::checked_mul(p.down_rows, p.down_cols, down_elements) ||
        static_cast<uint64_t>(gate.size()) != gate_elements ||
        static_cast<uint64_t>(up.size()) != gate_elements ||
        static_cast<uint64_t>(down.size()) != down_elements)
    {
        return Status::error(StatusCode::invalid_argument, "expert matrix size does not match the layout", "values");
    }
    luisa::vector_resize(blob, static_cast<size_t>(p.total_bytes));
    p.zero_gaps(blob);
    MatrixSpanTarget gate_t, up_t, down_t;
    if (auto s = gate_t.init(p.format, p.scale_group, p.gate_cols, p.gate_rows,
                             blob_span<uint32_t>(blob, p.gate_off, p.gate_words),
                             blob_span<float>(blob, p.gate_scale_off, p.gate_scales));
        !s.ok())
    {
        return s;
    }
    if (auto s = up_t.init(p.format, p.scale_group, p.gate_cols, p.gate_rows,
                           blob_span<uint32_t>(blob, p.up_off, p.up_words),
                           blob_span<float>(blob, p.up_scale_off, p.up_scales));
        !s.ok())
    {
        return s;
    }
    if (auto s = down_t.init(p.format, p.scale_group, p.down_cols, p.down_rows,
                             blob_span<uint32_t>(blob, p.down_off, p.down_words),
                             blob_span<float>(blob, p.down_scale_off, p.down_scales));
        !s.ok())
    {
        return s;
    }
    if (auto s = gate_t.add_chunk(0u, gate); !s.ok()) { return s; }
    if (auto s = up_t.add_chunk(0u, up); !s.ok()) { return s; }
    return down_t.add_chunk(0u, down);
}

// True when every opened reader maps its file, so payload reads from worker
// fibers are lock-free concurrent memcpys (the stdio fallback shares a FILE*).
[[nodiscard]] bool gguf_all_mapped(const GgufSplitSet& gguf) noexcept
{
    for (uint32_t i = 0u; i < gguf.shard_count(); ++i)
    {
        if (!gguf.shard(i).is_mapped()) { return false; }
    }
    if (gguf.ple_is_override() && !gguf.ple_reader().is_mapped()) { return false; }
    if (gguf.has_external_mtp() && !gguf.mtp_reader().is_mapped()) { return false; }
    return true;
}

// Decode + pack ONE expert on demand from the context's own GGUF mapping
// straight into the caller-provided blob (W2: in-place factory reusing the
// manager's pooled block capacity across misses). Every payload byte and every
// alignment gap is overwritten, so stale bytes from a previous tenant are
// fully replaced.
[[nodiscard]] Status build_lazy_expert_blob_into(
    Qwen4LazyExpertContext& ctx, uint64_t expert_index, luisa::vector<std::byte>& blob,
    Qwen4RawPackResources* job_resources = nullptr
) noexcept
{
    auto &resources = job_resources != nullptr ? *job_resources : ctx.raw_pack;
    if (expert_index >= ctx.refs.size() / 3u) [[unlikely]]
    {
        return Status::error(StatusCode::internal_error, "lazy expert index is out of range", "expert_index");
    }
    if (ctx.layout.format == Qwen4WeightFormat::q8_0)
    {
        const auto* r0 = &ctx.refs[expert_index * 3u];
        const bool  all_q8 =
            r0[0].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0) &&
            r0[1].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0) &&
            r0[2].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
        const bool any_q8 =
            r0[0].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0) ||
            r0[1].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0) ||
            r0[2].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
        if (all_q8)
        {
            return build_q8_expert_blob_raw(
                ctx.gguf, ctx.geometry, ctx.layout,
                luisa::span<const Qwen4TensorRef>{ r0, 3u }, blob,
                ctx.parallel_expert_repack, resources
            );
        }
        if (any_q8) [[unlikely]]
        {
            return Status::error(
                StatusCode::unsupported,
                "expert mixes Q8_0 and non-Q8_0 sources; refusing to re-quantize Q8_0",
                "expert"
            );
        }
    }
    ExpertBlobPacking p;
    if (auto s = ExpertBlobPacking::compute(ctx.layout, p); !s.ok())
    {
        return s;
    }
    luisa::vector_resize(blob, static_cast<size_t>(p.total_bytes));
    p.zero_gaps(blob);
    const auto pack_part = [&](uint32_t part) noexcept -> Status {
        const uint64_t rows = part == 2u ? p.down_rows : p.gate_rows;
        const uint64_t cols = part == 2u ? p.down_cols : p.gate_cols;
        uint64_t       expect = 0u;
        if (!luisa::qwen::checked_mul(rows, cols, expect))
        {
            return Status::error(StatusCode::internal_error, "expert matrix geometry overflows", "expert");
        }
        auto decoded = qwen4_decode_expert_f32(ctx.gguf, ctx.geometry, ctx.refs[expert_index * 3u + part]);
        if (!decoded.ok()) { return std::move(decoded.status); }
        if (decoded.value->size() != static_cast<size_t>(expect)) [[unlikely]]
        {
            return Status::error(StatusCode::internal_error, "decoded expert matrix has the wrong size", "expert");
        }
        const uint64_t word_off  = part == 0u ? p.gate_off : (part == 1u ? p.up_off : p.down_off);
        const uint64_t word_cnt  = part == 0u ? p.gate_words : (part == 1u ? p.up_words : p.down_words);
        const uint64_t scale_off = part == 0u ? p.gate_scale_off : (part == 1u ? p.up_scale_off : p.down_scale_off);
        const uint64_t scale_cnt = part == 0u ? p.gate_scales : (part == 1u ? p.up_scales : p.down_scales);
        MatrixSpanTarget target;
        if (auto s = target.init(p.format, p.scale_group, cols, rows,
                                 blob_span<uint32_t>(blob, word_off, word_cnt),
                                 blob_span<float>(blob, scale_off, scale_cnt));
            !s.ok())
        {
            return s;
        }
        return target.add_chunk(0u, *decoded.value);
    };
    Status     results[3];
    const bool parallel =
        ctx.parallel_expert_repack && gguf_all_mapped(ctx.gguf) && resources.parallel_ready();
    if (parallel)
    {
        luisa::fiber::parallel(3u, [&](uint32_t part) noexcept { results[part] = pack_part(part); });
    }
    else
    {
        results[0] = pack_part(0u);
        results[1] = pack_part(1u);
        results[2] = pack_part(2u);
    }
    for (uint32_t part = 0u; part < 3u; ++part)
    {
        if (!results[part].ok())
        {
            return results[part];
        }
    }
    return Status::success();
}

[[nodiscard]] luisa::vector<std::byte> f32_blob(luisa::span<const float> values)
{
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

void add_persistent_request(StoreBuild& build, PersistentBuild&& pb)
{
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

void add_expert_request(StoreBuild& build, luisa::string name, luisa::vector<std::byte> blob, bool disable_offload, uint32_t group_id)
{
    ReadOnlyBufferRequest req;
    req.name = std::move(name);
    req.host_data = std::move(blob);
    req.type = disable_offload ? ReadOnlyBufferType::Persistent : ReadOnlyBufferType::Offload;
    req.alignment = static_cast<uint32_t>(kBlobAlignment);
    req.group_id = group_id;
    req.importance = 1.0f;
    if (disable_offload)
    {
        build.persistent_bytes += align_up_u64(req.host_data.size(), kBlobAlignment);
    }
    build.requests.emplace_back(std::move(req));
}

[[nodiscard]] luisa::string expert_buffer_name(uint32_t layer, bool is_mtp, uint32_t expert_id)
{
    luisa::string out;
    if (is_mtp)
    {
        out = "MTP.E";
    }
    else
    {
        out = "L";
        out += std::to_string(layer).c_str();
        out += ".E";
    }
    out += std::to_string(expert_id).c_str();
    return out;
}

}// namespace

[[nodiscard]] Result<Qwen4RawQ8Matrix> qwen4_pack_q8_0_raw_matrix(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry, const Qwen4TensorRef& ref,
    uint64_t rows, uint64_t cols
) noexcept
{
    Qwen4RawQ8Matrix out;
    uint64_t         elements = 0u;
    if (!luisa::qwen::checked_mul(rows, cols, elements))
    {
        return Result<Qwen4RawQ8Matrix>::failure(
            StatusCode::invalid_argument, "raw Q8_0 matrix geometry overflows", ref.name
        );
    }
    luisa::vector_resize(out.words, static_cast<size_t>(elements / 4u));
    luisa::vector_resize(out.scales, static_cast<size_t>(elements / luisa::qwen::kQ8_0BlockSize));
    luisa::vector<std::byte> raw_scratch;
    if (auto s = pack_q8_matrix_raw_impl(gguf, geometry, ref, rows, cols, out.words, out.scales, raw_scratch, nullptr);
        !s.ok())
    {
        return Result<Qwen4RawQ8Matrix>::failure(std::move(s));
    }
    return Result<Qwen4RawQ8Matrix>::success(std::move(out));
}

[[nodiscard]] Result<luisa::vector<std::byte>> qwen4_pack_q8_0_raw_expert_blob(
    GgufSplitSet& gguf, const Qwen4Geometry& geometry, const Qwen4ExpertLayout& layout,
    luisa::span<const Qwen4TensorRef> refs, bool parallel
) noexcept
{
    // Standalone entry point: local reusable resources. When `parallel` is set
    // and no fiber scheduler is bound to this thread, the resources bind a
    // temporary 3-worker scheduler for the duration of the call.
    Qwen4RawPackResources    resources;
    luisa::vector<std::byte> blob;
    if (auto s = build_q8_expert_blob_raw(gguf, geometry, layout, refs, blob, parallel, resources); !s.ok())
    {
        return Result<luisa::vector<std::byte>>::failure(std::move(s));
    }
    return Result<luisa::vector<std::byte>>::success(std::move(blob));
}

// ---------------------------------------------------------------------------
// Qwen4ExpertLayout
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4ExpertLayout> Qwen4ExpertLayout::compute(const Qwen4Geometry& g, Qwen4WeightFormat format, uint32_t w4_group) noexcept
{
    Qwen4ExpertLayout L;
    L.format = format;
    L.scale_group  = format == Qwen4WeightFormat::w4_a16 ? w4_group : qwen4_weight_format_default_group(format);
    L.gate_up_rows = 2ull * g.moe_intermediate_size;
    L.gate_up_cols = g.hidden_size;
    L.down_rows = g.hidden_size;
    L.down_cols = g.moe_intermediate_size;
    if (format == Qwen4WeightFormat::q8_0 &&
        (L.gate_up_cols % 32u != 0u || L.down_cols % 32u != 0u))
    {
        return Result<Qwen4ExpertLayout>::failure(StatusCode::invalid_argument, "q8_0 expert layout requires K % 32 == 0", "hidden/intermediate");
    }
    if (format == Qwen4WeightFormat::w4_a16)
    {
        if (auto s = luisa::qwen::validate_w4_geometry(L.gate_up_cols, L.scale_group); !s.ok())
        {
            return Result<Qwen4ExpertLayout>::failure(std::move(s));
        }
        if (auto s = luisa::qwen::validate_w4_geometry(L.down_cols, L.scale_group); !s.ok())
        {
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
Qwen4WeightStore::compute_schedule_config(const Qwen4Geometry& geom, const Qwen4WeightConfig& cfg, uint32_t tile_size_bytes, uint64_t persistent_bytes, uint64_t expert_blob_bytes, bool is_vulkan) noexcept
{
    if (auto s = cfg.validate(); !s.ok())
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(std::move(s));
    }
    if (tile_size_bytes == 0u || tile_size_bytes % sizeof(uint32_t) != 0u)
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::invalid_argument, "backend tile size is not a usable word count",
            "tile_size_bytes"
        );
    }
    if (cfg.max_reserved_bytes < persistent_bytes)
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::out_of_memory,
            luisa::format("budget {} B cannot hold the persistent weight set ({} B)", cfg.max_reserved_bytes, persistent_bytes),
            "max_reserved_bytes"
        );
    }
    ReadOnlyBufferScheduleConfig out;
    out.max_reserved_bytes = cfg.max_reserved_bytes;
    out.max_arena_bytes = std::max<uint64_t>(cfg.max_arena_bytes, kMinPageBytes);
    out.lru_weight = cfg.lru_weight;
    out.importance_weight = cfg.importance_weight;
    out.preallocate_budget_ratio = cfg.preallocate_budget_ratio;
    out.pack_small_buffers = true;
    out.factory_host_cache_bytes = cfg.host_cache_bytes;
    out.prefetch_on_create = cfg.prefetch_on_create;
    // PR-9A: Qwen4 always uses the balanced_groups planner policy with the
    // layer as group_id (MTP its own group). The dynamic reserve leaves
    // (ratio or the profile-guided default 0.25) of the non-pinned pages
    // outside static preallocation plus at least one maximum decode wave
    // (one page per selected top-k expert, conservatively pages_per_expert
    // pages each).
    out.planner_policy = ReadOnlyBufferPlannerPolicy::balanced_groups;
    const float reserve_ratio =
        cfg.dynamic_resident_ratio > 0.0f
            ? cfg.dynamic_resident_ratio
            : (cfg.profile_guided_residency ? 0.25f : 0.0f);
    out.dynamic_reserve_ratio = reserve_ratio;
    out.factory_inflight_bytes_limit = cfg.factory_inflight_bytes_limit;
    out.release_factory_host_data_after_upload = cfg.host_content_cache_bytes > 0u;
    out.host_content_cache_bytes = cfg.host_content_cache_bytes;
    out.enable_async_prefetch = cfg.enable_async_prefetch;
    if (cfg.disable_offload)
    {
        // Persistent-only mode: no sparse pages are planned at all.
        out.page_bytes_hint = 0u;
        return Result<ReadOnlyBufferScheduleConfig>::success(out);
    }
    if (expert_blob_bytes == 0u)
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::invalid_argument, "expert blob size is zero", "expert_blob_bytes"
        );
    }
    uint64_t page = 0u;
    if (cfg.page_bytes_hint != 0u)
    {
        if (cfg.page_bytes_hint % tile_size_bytes != 0u)
        {
            return Result<ReadOnlyBufferScheduleConfig>::failure(
                StatusCode::invalid_argument,
                luisa::format("page_bytes_hint {} is not an exact multiple of the backend tile "
                              "size {} B",
                              cfg.page_bytes_hint, tile_size_bytes),
                "page_bytes_hint"
            );
        }
        page = cfg.page_bytes_hint;
    }
    else
    {
        // Smallest tile-multiple page that holds one whole expert blob.
        const uint64_t want =
            std::max<uint64_t>({kMinPageBytes, static_cast<uint64_t>(tile_size_bytes),
                                expert_blob_bytes});
        page = align_up_u64(want, tile_size_bytes);
    }
    const uint64_t available = cfg.max_reserved_bytes - persistent_bytes;
    if (available < page)
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::out_of_memory,
            luisa::format("budget {} B holds the persistent set ({} B) but not one expert page "
                          "({} B)",
                          cfg.max_reserved_bytes, persistent_bytes, page),
            "max_reserved_bytes"
        );
    }
    uint64_t pages = available / page;
    if (is_vulkan)
    {
        if (cfg.page_bytes_hint != 0u)
        {
            if (pages > kVulkanMaxPageHeaps)
            {
                return Result<ReadOnlyBufferScheduleConfig>::failure(
                    StatusCode::invalid_argument,
                    luisa::format("page_bytes_hint {} would need {} sparse heaps, above the "
                                  "Vulkan cap of {}; raise the hint",
                                  page, pages, kVulkanMaxPageHeaps),
                    "page_bytes_hint"
                );
            }
        }
        else
        {
            // Grow the page (staying an exact tile multiple) until the heap
            // count fits the Vulkan allocation cap.
            while (available / page > kVulkanMaxPageHeaps && page <= (UINT64_MAX / 2u))
            {
                page *= 2u;
            }
            pages = available / page;
        }
    }
    if (pages == 0u)
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(
            StatusCode::out_of_memory, "the offload budget buys zero expert pages",
            "max_reserved_bytes"
        );
    }
    out.page_bytes_hint = page;
    out.max_arena_bytes = std::max<uint64_t>(out.max_arena_bytes, page);
    // PR-9A: profile-guided mode reserves at least one maximum decode wave
    // (moe_top_k experts) of non-pinned pages outside static preallocation.
    if (cfg.profile_guided_residency || !cfg.profile_hits.empty())
    {
        const uint64_t pages_per_expert = std::max<uint64_t>(1u, ceil_div_u64(expert_blob_bytes, page));
        const uint64_t wave_pages = pages_per_expert * std::max<uint32_t>(geom.moe_top_k, 1u);
        if (wave_pages > pages)
        {
            return Result<ReadOnlyBufferScheduleConfig>::failure(
                StatusCode::out_of_memory,
                luisa::format("profile-guided residency needs {} expert pages for one maximum wave, "
                              "but the budget buys only {}",
                              wave_pages, pages),
                "min_dynamic_pages"
            );
        }
        out.min_dynamic_pages = static_cast<uint32_t>(wave_pages);
    }
    return Result<ReadOnlyBufferScheduleConfig>::success(out);
}

// PR-9A: choose the largest feasible hot-expert prefix per group from a
// canonical hit table, leaving the dynamic reserve (ratio + one maximum wave)
// for runtime waves. Groups are trunk layers (0..num_layers-1) plus the MTP
// channel (index num_layers). Round-robin across groups, each group ranked by
// (hits desc, expert_id asc), skipping zero-hit experts.
[[nodiscard]] Result<Qwen4WeightStore::ResidencyPlan> Qwen4WeightStore::plan_hot_expert_pins(
    const Qwen4Geometry& geometry, bool has_mtp,
    luisa::span<const uint64_t> profile_hits,
    uint64_t page_bytes, uint64_t expert_blob_bytes,
    uint64_t max_physical_pages, float dynamic_reserve_ratio
) noexcept
{
    ResidencyPlan plan;
    const uint64_t experts = geometry.moe_num_experts;
    if (page_bytes == 0u || expert_blob_bytes == 0u || experts == 0u)
    {
        return Result<ResidencyPlan>::failure(
            Status::error(StatusCode::invalid_argument, "hot-expert planning needs a nonzero page and expert geometry", "geometry")
        );
    }
    const uint64_t pages_per_expert = std::max<uint64_t>(1u, ceil_div_u64(expert_blob_bytes, page_bytes));
    if (pages_per_expert > UINT32_MAX)
    {
        return Result<ResidencyPlan>::failure(
            Status::error(StatusCode::invalid_argument, "expert blob is too many pages", "expert_blob_bytes")
        );
    }
    plan.pages_per_expert = static_cast<uint32_t>(pages_per_expert);
    plan.max_physical_pages = static_cast<uint32_t>(std::min<uint64_t>(max_physical_pages, UINT32_MAX));
    const uint64_t wave_pages = pages_per_expert * std::max<uint32_t>(geometry.moe_top_k, 1u);
    if (wave_pages > max_physical_pages)
    {
        return Result<ResidencyPlan>::failure(
            Status::error(StatusCode::out_of_memory,
                          "the residency budget cannot hold one maximum expert wave",
                          "min_dynamic_pages")
        );
    }
    if (!std::isfinite(dynamic_reserve_ratio) || dynamic_reserve_ratio < 0.0f ||
        dynamic_reserve_ratio > 1.0f)
    {
        return Result<ResidencyPlan>::failure(Status::error(
            StatusCode::invalid_argument, "dynamic reserve ratio must be finite and in [0, 1]",
            "dynamic_reserve_ratio"));
    }
    const double ratio = dynamic_reserve_ratio > 0.0f
                             ? static_cast<double>(dynamic_reserve_ratio)
                             : 0.25;
    plan.wave_pages = static_cast<uint32_t>(std::min<uint64_t>(wave_pages, UINT32_MAX));
    const uint32_t group_count = geometry.num_layers + (has_mtp ? 1u : 0u);
    const uint64_t expected_hits = static_cast<uint64_t>(group_count) * experts;
    if (profile_hits.size() != expected_hits)
    {
        return Result<ResidencyPlan>::failure(
            Status::error(StatusCode::invalid_argument,
                          "profile hit table size does not match the geometry",
                          "profile_hits")
        );
    }
    // Per-group ranked expert lists (hits > 0 only).
    struct GroupRank
    {
        luisa::vector<uint32_t> ids;
    };
    luisa::vector<GroupRank> ranks(static_cast<size_t>(group_count));
    for (uint32_t gi = 0u; gi < group_count; ++gi)
    {
        const bool is_mtp = gi == geometry.num_layers;
        luisa::vector<Qwen4HotExpertRank> list;
        list.reserve(static_cast<size_t>(experts));
        for (uint32_t e = 0u; e < experts; ++e)
        {
            const uint64_t h = profile_hits[static_cast<size_t>(gi) * experts + e];
            if (h > 0u) { list.push_back(Qwen4HotExpertRank{e, h}); }
        }
        std::sort(list.begin(), list.end(), [](const Qwen4HotExpertRank& a, const Qwen4HotExpertRank& b) noexcept {
            if (a.hits != b.hits) { return a.hits > b.hits; }
            return a.expert_id < b.expert_id;
        });
        ranks[gi].ids.reserve(list.size());
        for (const auto& r : list) { ranks[gi].ids.push_back(r.expert_id); }
    }
    luisa::vector<size_t> cursor(static_cast<size_t>(group_count), 0u);
    luisa::vector<uint32_t> group_pages(static_cast<size_t>(group_count), 0u);
    uint64_t pinned_pages = 0u;
    while (true)
    {
        size_t best = group_count;
        uint32_t best_pages = UINT32_MAX;
        for (uint32_t gi = 0u; gi < group_count; ++gi)
        {
            if (cursor[gi] >= ranks[gi].ids.size()) { continue; }
            if (group_pages[gi] < best_pages)
            {
                best_pages = group_pages[gi];
                best = gi;
            }
        }
        if (best == group_count) { break; }
        const uint64_t candidate_pinned = pinned_pages + pages_per_expert;
        if (candidate_pinned > max_physical_pages) { break; }
        const uint64_t candidate_non_pinned = max_physical_pages - candidate_pinned;
        const uint64_t candidate_ratio_reserve = static_cast<uint64_t>(std::ceil(
            static_cast<double>(candidate_non_pinned) * ratio));
        const uint64_t candidate_reserve =
            std::max<uint64_t>(wave_pages, candidate_ratio_reserve);
        // Use the same non-pinned base as plan_read_only_buffers. A candidate
        // is feasible only when the pages left after pinning can themselves
        // hold both the fractional reserve and one maximum wave.
        if (candidate_reserve > candidate_non_pinned) { break; }
        const uint32_t e = ranks[best].ids[cursor[best]++];
        group_pages[best] += static_cast<uint32_t>(pages_per_expert);
        pinned_pages += pages_per_expert;
        Qwen4ExpertPin pin;
        pin.is_mtp = best == geometry.num_layers;
        pin.layer = pin.is_mtp ? 0u : best;
        pin.expert_id = e;
        plan.pins.push_back(pin);
    }
    const uint64_t final_non_pinned = max_physical_pages - pinned_pages;
    const uint64_t final_ratio_reserve = static_cast<uint64_t>(std::ceil(
        static_cast<double>(final_non_pinned) * ratio));
    const uint64_t final_reserve = std::max<uint64_t>(wave_pages, final_ratio_reserve);
    plan.reserve_pages = static_cast<uint32_t>(std::min<uint64_t>(final_reserve, UINT32_MAX));
    plan.pinned_pages = static_cast<uint32_t>(std::min<uint64_t>(pinned_pages, UINT32_MAX));
    return Result<ResidencyPlan>::success(std::move(plan));
}

// PR-9A: resolve the hot-expert pin set for one schedule AFTER the request
// vector is built (it needs the exact persistent footprint for the page
// geometry). Explicit config.pinned_experts entries are validated and used
// directly; otherwise a non-empty config.profile_hits table runs
// plan_hot_expert_pins against the real page geometry and updates the
// schedule config's dynamic reserve / minimum wave. Matching expert requests
// get pinned=true (always uploaded at create, never evicted).
[[nodiscard]] Status resolve_store_pins(
    luisa::vector<ReadOnlyBufferRequest>& requests, const Qwen4Geometry& geometry, bool has_mtp,
    const Qwen4WeightConfig& config, uint64_t persistent_bytes, uint64_t expert_blob_bytes,
    uint32_t tile_bytes, bool is_vulkan, ReadOnlyBufferScheduleConfig* schedule_config
) noexcept
{
    const uint64_t experts = geometry.moe_num_experts;
    if (config.disable_offload || experts == 0u) { return Status::success(); }
    luisa::vector<uint64_t> pinned;
    const bool has_explicit_pins = !config.pinned_experts.empty();
    const bool has_profile_hits = !config.profile_hits.empty();
    uint64_t page = 0u;
    uint64_t max_pages = 0u;
    uint64_t pages_per_expert = 0u;
    uint64_t wave_pages = 0u;
    float ratio = 0.0f;
    if (has_explicit_pins || has_profile_hits)
    {
        auto sched = Qwen4WeightStore::compute_schedule_config(
            geometry, config, tile_bytes, persistent_bytes, expert_blob_bytes, is_vulkan);
        if (!sched.ok()) { return std::move(sched.status); }
        page = sched.value->page_bytes_hint;
        if (page == 0u || config.max_reserved_bytes < persistent_bytes)
        {
            return Status::error(StatusCode::out_of_memory,
                                 "cannot size the hot-expert pins", "max_reserved_bytes");
        }
        max_pages = (config.max_reserved_bytes - persistent_bytes) / page;
        pages_per_expert = std::max<uint64_t>(1u, ceil_div_u64(expert_blob_bytes, page));
        wave_pages = pages_per_expert * std::max<uint32_t>(geometry.moe_top_k, 1u);
        if (wave_pages > max_pages)
        {
            return Status::error(StatusCode::out_of_memory,
                                 "pinned experts plus one maximum wave exceed the residency budget",
                                 has_explicit_pins ? "pinned_experts" : "min_dynamic_pages");
        }
        ratio = config.dynamic_resident_ratio > 0.0f ? config.dynamic_resident_ratio : 0.25f;
    }
    if (has_explicit_pins)
    {
        for (const auto& pin : config.pinned_experts)
        {
            const bool valid_mtp_layer = pin.layer == 0u || pin.layer == kQwen4GlobalLayer;
            if ((pin.is_mtp && (!has_mtp || !valid_mtp_layer || pin.expert_id >= experts)) ||
                (!pin.is_mtp && (pin.layer >= geometry.num_layers || pin.expert_id >= experts)))
            {
                return Status::error(StatusCode::invalid_argument,
                                     "explicit expert pin is outside the store geometry",
                                     "pinned_experts");
            }
            pinned.push_back(pin.is_mtp
                                 ? static_cast<uint64_t>(geometry.num_layers) * experts + pin.expert_id
                                 : static_cast<uint64_t>(pin.layer) * experts + pin.expert_id);
        }
    }
    else if (has_profile_hits)
    {
        auto plan = Qwen4WeightStore::plan_hot_expert_pins(
            geometry, has_mtp,
            luisa::span<const uint64_t>{config.profile_hits.data(), config.profile_hits.size()},
            page, expert_blob_bytes, max_pages, ratio);
        if (!plan.ok()) { return std::move(plan.status); }
        const uint64_t trunk = static_cast<uint64_t>(geometry.num_layers) * experts;
        for (const auto& pin : plan.value->pins)
        {
            pinned.push_back(pin.is_mtp ? trunk + pin.expert_id
                                        : static_cast<uint64_t>(pin.layer) * experts + pin.expert_id);
        }
    }
    if (schedule_config != nullptr && (has_explicit_pins || has_profile_hits))
    {
        schedule_config->dynamic_reserve_ratio = ratio;
        schedule_config->min_dynamic_pages = std::max<uint32_t>(
            schedule_config->min_dynamic_pages,
            static_cast<uint32_t>(std::min<uint64_t>(wave_pages, UINT32_MAX)));
    }
    if (pinned.empty()) { return Status::success(); }
    std::sort(pinned.begin(), pinned.end());
    pinned.erase(std::unique(pinned.begin(), pinned.end()), pinned.end());
    if (has_explicit_pins)
    {
        if (pinned.size() > max_pages / pages_per_expert)
        {
            return Status::error(StatusCode::out_of_memory,
                                 "explicit expert pins exceed the residency budget",
                                 "pinned_experts");
        }
        const uint64_t pinned_pages = static_cast<uint64_t>(pinned.size()) * pages_per_expert;
        const uint64_t non_pinned = max_pages - pinned_pages;
        const uint64_t ratio_pages = static_cast<uint64_t>(std::ceil(
            static_cast<double>(non_pinned) * static_cast<double>(ratio)));
        const uint64_t required_dynamic = std::max<uint64_t>(wave_pages, ratio_pages);
        if (required_dynamic > non_pinned)
        {
            return Status::error(StatusCode::out_of_memory,
                                 "explicit expert pins leave insufficient pages for the dynamic reserve and one maximum wave",
                                 "pinned_experts");
        }
    }
    for (auto& req : requests)
    {
        if (req.type != ReadOnlyBufferType::Offload || req.pinned) { continue; }
        // Parse the canonical expert name "L<layer>.E<id>" / "MTP.E<id>".
        const bool is_mtp = req.name.rfind("MTP.E", 0u) == 0u;
        uint64_t canonical = UINT64_MAX;
        if (is_mtp)
        {
            const char* p = req.name.data() + 5u;
            char* end = nullptr;
            const unsigned long id = std::strtoul(p, &end, 10);
            if (end != p && *end == '\0' && id < experts)
            {
                canonical = static_cast<uint64_t>(geometry.num_layers) * experts + id;
            }
        }
        else if (!req.name.empty() && req.name[0] == 'L')
        {
            const char* dot = std::strchr(req.name.data() + 1u, '.');
            if (dot != nullptr && dot[1] == 'E')
            {
                char* end = nullptr;
                const unsigned long layer = std::strtoul(req.name.data() + 1u, &end, 10);
                if (end == dot)
                {
                    char* end2 = nullptr;
                    const unsigned long id = std::strtoul(dot + 2u, &end2, 10);
                    if (end2 != dot + 2u && *end2 == '\0' && layer < geometry.num_layers && id < experts)
                    {
                        canonical = static_cast<uint64_t>(layer) * experts + id;
                    }
                }
            }
        }
        if (canonical != UINT64_MAX &&
            std::binary_search(pinned.begin(), pinned.end(), canonical))
        {
            req.pinned = true;
        }
    }
    return Status::success();
}

void add_lazy_expert_request(StoreBuild& build, luisa::string name, uint64_t blob_bytes, Qwen4LazyExpertContext* context, uint64_t expert_index, uint32_t group_id, bool with_content_key = false)
{
    ReadOnlyBufferRequest req;
    req.name                   = std::move(name);
    req.byte_size              = blob_bytes;
    if (with_content_key && context != nullptr)
    {
        // PR-9C: packed-content cache key = checkpoint fingerprint + expert
        // index + destination format/group (layout generation is implicit in
        // the blob size/format). Empty only when caching is disabled.
        req.content_key = luisa::format("e{:016x}:{}:{}:{}",
                                        static_cast<unsigned long long>(context->fingerprint_hash),
                                        static_cast<unsigned long long>(expert_index),
                                        static_cast<unsigned>(context->layout.format),
                                        static_cast<unsigned>(context->layout.scale_group));
    }
    req.host_data_factory_into = [context, expert_index](luisa::vector<std::byte>& out) noexcept {
        // raw_pack.raw[] is per-job scratch: sharing it between concurrent
        // experts corrupts their GGUF reads and can also free the same buffer
        // storage from multiple fibers. Only the fallback FILE lock is shared.
        Qwen4RawPackResources job_resources;
        job_resources.read_mutex_override = &context->raw_pack.read_mutex;
        if (!gguf_all_mapped(context->gguf)) {
            std::lock_guard<std::mutex> fallback_lock{context->nonmapped_factory_mutex};
            return build_lazy_expert_blob_into(*context, expert_index, out, &job_resources);
        }
        return build_lazy_expert_blob_into(*context, expert_index, out, &job_resources);
    };
    req.type       = ReadOnlyBufferType::Offload;
    req.alignment  = static_cast<uint32_t>(kBlobAlignment);
    req.group_id   = group_id;
    req.importance = 1.0f;
    build.requests.emplace_back(std::move(req));
}

// ---------------------------------------------------------------------------
// create / create_from_mock
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4WeightStore::Ptr> Qwen4WeightStore::create(
    compute::Device &device, compute::Stream &stream, const GgufSplitSet &gguf,
    const Qwen4Model& model, const Qwen4WeightConfig& config
) noexcept
{
    if (auto s = config.validate(); !s.ok()) { return Result<Ptr>::failure(std::move(s)); }
    // Fail closed BEFORE any device work when the requested destination format
    // would silently dequantize a Q8_0 checkpoint (bf16/fp8/w4 from Q8_0).
    if (auto s = qwen4_validate_checkpoint_weight_format(model, config.format, config.allow_lossy_requant); !s.ok())
    {
        return Result<Ptr>::failure(std::move(s));
    }
    auto&       gguf_mut   = const_cast<GgufSplitSet&>(gguf);
    const auto &g = model.geometry();
    auto layout_res = Qwen4ExpertLayout::compute(g, config.format, config.w4_group);
    if (!layout_res.ok()) { return Result<Ptr>::failure(std::move(layout_res.status)); }
    const auto &layout = *layout_res.value;

    // Rule 3: the engine forces config.enable_mtp to its resolved flag, so
    // the disabled path schedules ZERO mtp.* persistent/offloaded buffers.
    const bool include_mtp = model.has_mtp() && config.enable_mtp;
    StoreBuild build;
    // One reusable read scratch across every persistent tensor instead of a
    // fresh raw vector per matrix/source/chunk.
    luisa::vector<std::byte> persistent_raw_scratch;
    // Persistent tensors: decode from the checkpoint and pack.
    for (const auto& ref : model.persistent_tensors())
    {
        if (!include_mtp && ref.scope == Qwen4TensorScope::mtp) { continue; }
        PersistentBuild pb;
        pb.role = ref.role;
        pb.layer = ref.layer;
        pb.name = ref.name;
        const auto [rows, cols] = qwen4_persistent_tensor_shape(ref.role, g);
        pb.rows = rows;
        pb.cols = cols;
        pb.is_f32 = role_is_f32_kind(ref.role, cols);
        if (pb.is_f32)
        {
            auto decoded = qwen4_decode_persistent_f32(gguf_mut, g, ref);
            if (!decoded.ok()) { return Result<Ptr>::failure(std::move(decoded.status)); }
            if (decoded.value->size() != static_cast<size_t>(rows * cols))
            {
                return Result<Ptr>::failure(
                    StatusCode::internal_error, "decoded dense tensor has the wrong size",
                    ref.name
                );
            }
            pb.blob = f32_blob(*decoded.value);
        }
        else
        {
            MatrixPackTarget target;
            if (auto s = target.init(config.format, config.w4_group, cols, rows); !s.ok())
            {
                return Result<Ptr>::failure(std::move(s));
            }
            // H2: a Q8_0 source packed to Q8_0 copies the stored blocks verbatim.
            // Never dequantize/re-quantize a Q8 source; unsupported raw cases fail closed.
            const bool raw_q8 = config.format == Qwen4WeightFormat::q8_0 &&
                                ref.gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
            if (raw_q8)
            {
                if (auto s = pack_q8_matrix_raw_impl(gguf_mut, g, ref, rows, cols, target.words, target.scales, persistent_raw_scratch, nullptr);
                    !s.ok())
                {
                    return Result<Ptr>::failure(std::move(s));
                }
            }
            else
            {
                auto decoded = qwen4_decode_persistent_f32(gguf_mut, g, ref);
                if (!decoded.ok()) { return Result<Ptr>::failure(std::move(decoded.status)); }
                if (decoded.value->size() != static_cast<size_t>(rows * cols))
                {
                    return Result<Ptr>::failure(
                        StatusCode::internal_error, "decoded matrix has the wrong size", ref.name
                    );
                }
                if (auto s = target.add_chunk(0u, *decoded.value); !s.ok())
                {
                    return Result<Ptr>::failure(std::move(s));
                }
            }
            const uint64_t data_bytes = target.words.size() * 4u;
            const uint64_t scales_off = align_up_u64(data_bytes, kBlobAlignment);
            const uint64_t scales_bytes = target.scales.size() * 4u;
            pb.data_words = target.words.size();
            pb.scales_word_offset = scales_off / 4u;
            pb.scales_words = target.scales.size();
            luisa::vector_resize(pb.blob, static_cast<size_t>(scales_off + scales_bytes));
            std::memcpy(pb.blob.data(), target.words.data(), data_bytes);
            if (scales_off > data_bytes)
            {
                std::memset(pb.blob.data() + data_bytes, 0, static_cast<size_t>(scales_off - data_bytes));
            }
            if (scales_bytes != 0u)
            {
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
    const auto expert_refs = model.expert_tensors();
    if (expert_refs.size() != static_cast<size_t>(total_experts * 3u))
    {
        return Result<Ptr>::failure(
            StatusCode::internal_error, "expert manifest size does not match the geometry",
            "expert_tensors"
        );
    }
    // Lazy real-GGUF offload: each Offload expert gets a factory that owns a
    // REOPENED shard set (never borrows the caller's), so GGUF/model callers
    // may be destroyed before the engine. Persistent (--no-offload) experts
    // stay eager, exactly like mocks.
    luisa::unique_ptr<Qwen4LazyExpertContext> lazy_context;
    if (!config.disable_offload)
    {
        auto reopened = gguf.reopen();
        if (!reopened.ok())
        {
            return Result<Ptr>::failure(std::move(reopened.status));
        }
        lazy_context           = luisa::make_unique<Qwen4LazyExpertContext>();
        lazy_context->gguf     = std::move(*reopened.value);
        lazy_context->geometry = g;
        lazy_context->layout   = layout;
        lazy_context->parallel_expert_repack = config.parallel_expert_repack;
        lazy_context->fingerprint_hash = qwen4_checkpoint_fingerprint_from_model(model).hash;
        lazy_context->refs.reserve(expert_refs.size());
        for (const auto& ref : expert_refs)
        {
            lazy_context->refs.emplace_back(ref);
        }
    }
    // Reused by the eager (--no-offload / mock-free) Q8_0 expert repack below:
    // per-worker read scratch and the 3-job fiber fan-out.
    Qwen4RawPackResources raw_pack_resources;
    luisa::vector<float> gate, up, down;
    const auto pack_expert = [&](uint32_t layer, bool is_mtp, uint32_t e) -> Status {
        const uint64_t idx                     = is_mtp ? trunk_experts + e : static_cast<uint64_t>(layer) * g.moe_num_experts + e;
        const auto     name                    = expert_buffer_name(layer, is_mtp, e);
        expert_names[static_cast<size_t>(idx)] = name;
        if (lazy_context)
        {
            add_lazy_expert_request(build, name, layout.total_bytes, lazy_context.get(), idx, is_mtp ? 0x40000000u : layer,
                                    config.host_content_cache_bytes > 0u);
            return Status::success();
            }
        if (config.format == Qwen4WeightFormat::q8_0)
        {
            const auto* r0 = &expert_refs[idx * 3u];
            const bool  all_q8 =
                r0[0].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0) &&
                r0[1].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0) &&
                r0[2].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
            const bool any_q8 =
                r0[0].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0) ||
                r0[1].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0) ||
                r0[2].gguf_type == static_cast<uint32_t>(luisa::qwen::GgufTensorType::q8_0);
            if (all_q8)
            {
                luisa::vector<std::byte> blob;
                if (auto s = build_q8_expert_blob_raw(
                        gguf_mut, g, layout, luisa::span<const Qwen4TensorRef>{ r0, 3u }, blob,
                        config.parallel_expert_repack, raw_pack_resources
                    );
                    !s.ok())
                {
                    return s;
                }
                add_expert_request(build, name, std::move(blob), config.disable_offload, is_mtp ? 0x40000000u : layer);
                return Status::success();
            }
            if (any_q8) [[unlikely]]
            {
                return Status::error(
                    StatusCode::unsupported,
                    "expert mixes Q8_0 and non-Q8_0 sources; refusing to re-quantize Q8_0",
                    name
                );
            }
        }
        const auto decode = [&](size_t part, luisa::vector<float>& dst) -> Status {
            auto decoded =
                qwen4_decode_expert_f32(gguf_mut, g, expert_refs[idx * 3u + part]);
            if (!decoded.ok()) { return std::move(decoded.status); }
            dst = std::move(*decoded.value);
            return Status::success();
        };
        if (auto s = decode(0u, gate); !s.ok()) { return s; }
        if (auto s = decode(1u, up); !s.ok()) { return s; }
        if (auto s = decode(2u, down); !s.ok()) { return s; }
        luisa::vector<std::byte> blob;
        if (auto s = build_expert_blob(layout, gate, up, down, blob); !s.ok()) { return s; }
        add_expert_request(build, name, std::move(blob), config.disable_offload, is_mtp ? 0x40000000u : layer);
        return Status::success();
    };
    for (uint32_t layer = 0u; layer < g.num_layers; ++layer)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            if (auto s = pack_expert(layer, false, e); !s.ok())
            {
                return Result<Ptr>::failure(std::move(s));
            }
        }
    }
    if (include_mtp)
    {
        for (uint32_t e = 0u; e < g.moe_num_experts; ++e)
        {
            if (auto s = pack_expert(0u, true, e); !s.ok())
            {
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
    store->_expert_hit_counts.assign(static_cast<size_t>(total_experts), 0u);
    // Factory callbacks capture this context; it must outlive the manager.
    store->_lazy_experts = std::move(lazy_context);
    {
        const bool is_vulkan = luisa::string_view{device.backend_name()} == "vk";
        uint32_t tile_bytes = static_cast<uint32_t>(kMinPageBytes);
        bool has_offload_request = false;
        for (const auto& r : build.requests)
        {
            if (r.type == ReadOnlyBufferType::Offload) { has_offload_request = true; break; }
        }
        if (has_offload_request)
        {
            auto probe = device.create_sparse_buffer<uint32_t>(1u);
            if (!probe)
            {
                return Result<Ptr>::failure(StatusCode::unsupported,
                    "backend has no sparse-buffer support; pass --no-offload to host every expert "
                    "persistently (fails closed when they do not fit)",
                    "create_sparse_buffer<uint32_t>");
            }
            tile_bytes = static_cast<uint32_t>(probe.tile_size_bytes());
        }
        ReadOnlyBufferScheduleConfig sched_cfg{};
        if (auto ps = compute_schedule_config(g, config, tile_bytes, build.persistent_bytes, layout.total_bytes, is_vulkan); ps.ok())
        {
            sched_cfg = *ps.value;
        }
        else
        {
            return Result<Ptr>::failure(std::move(ps.status));
        }
        if (auto s = resolve_store_pins(build.requests, g, include_mtp, config, build.persistent_bytes, layout.total_bytes,
                                        tile_bytes, is_vulkan, &sched_cfg); !s.ok())
        {
            return Result<Ptr>::failure(std::move(s));
        }
        if (auto s = store->schedule_impl(device, stream, std::move(build.requests), config, build.persistent_bytes, layout.total_bytes, &sched_cfg);
            !s.ok())
        {
            return Result<Ptr>::failure(std::move(s));
        }
    }
    // Resolve the persistent views (always resident; stable until reset()).
    store->_persistent.reserve(build.persistent.size());
    store->_persistent_roles.reserve(build.persistent.size());
    store->_persistent_layers.reserve(build.persistent.size());
    for (const auto& pb : build.persistent)
    {
        Qwen4PersistentTensor t;
        t.rows = static_cast<uint32_t>(pb.rows);
        t.cols = static_cast<uint32_t>(pb.cols);
        t.is_f32 = pb.is_f32;
        if (pb.is_f32)
        {
            auto view = store->_manager.get_buffer_view<float>(pb.name);
            if (!view.ok()) { return Result<Ptr>::failure(std::move(view.status)); }
            t.f32 = *view.value;
            t.storage = WeightStorage::f32_dense;
        }
        else
        {
            auto view = store->_manager.get_buffer_view<uint32_t>(pb.name);
            if (!view.ok()) { return Result<Ptr>::failure(std::move(view.status)); }
            t.data = view.value->subview(0u, static_cast<size_t>(pb.data_words));
            if (pb.scales_words != 0u)
            {
                t.scales = view.value
                               ->subview(static_cast<size_t>(pb.scales_word_offset), static_cast<size_t>(pb.scales_words))
                               .as<float>();
            }
            t.storage = qwen4_weight_format_storage(config.format);
            t.scale_group = config.format == Qwen4WeightFormat::w4_a16 ? config.w4_group : qwen4_weight_format_default_group(config.format);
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
    const Qwen4WeightConfig& config
) noexcept
{
    if (auto s = config.validate(); !s.ok()) { return Result<Ptr>::failure(std::move(s)); }
    const auto &g = mock.geometry;
    auto layout_res = Qwen4ExpertLayout::compute(g, config.format, config.w4_group);
    if (!layout_res.ok()) { return Result<Ptr>::failure(std::move(layout_res.status)); }
    const auto &layout = *layout_res.value;
    // Rule 3: the engine forces config.enable_mtp to its resolved flag, so
    // the disabled path schedules ZERO mtp.* persistent/offloaded buffers.
    const bool include_mtp = mock.has_mtp && config.enable_mtp;
    StoreBuild build;
    for (const auto& t : mock.persistent)
    {
        if (!include_mtp && t.role >= Qwen4TensorRole::mtp_fc_hidden_norm &&
            t.role <= Qwen4TensorRole::mtp_final_hc_up)
        {
            continue;
        }
        PersistentBuild pb;
        pb.role = t.role;
        pb.layer = t.layer;
        pb.name = qwen4_persistent_tensor_name(t.role, t.layer);
        pb.rows = t.rows;
        pb.cols = t.cols;
        pb.is_f32 = role_is_f32_kind(t.role, t.cols);
        if (pb.is_f32)
        {
            pb.blob = f32_blob(t.values);
        }
        else if (auto s = build_matrix_blob(t.values, t.cols, t.rows, config.format, config.w4_group, pb); !s.ok())
        {
            return Result<Ptr>::failure(std::move(s));
        }
        add_persistent_request(build, std::move(pb));
    }
    const uint64_t trunk_experts = static_cast<uint64_t>(g.num_layers) * g.moe_num_experts;
    const uint64_t total_experts = trunk_experts + (include_mtp ? g.moe_num_experts : 0u);
    luisa::vector<luisa::string> expert_names(static_cast<size_t>(total_experts));
    for (const auto& x : mock.experts)
    {
        if (!include_mtp && x.is_mtp) { continue; }
        luisa::vector<std::byte> blob;
        if (auto s = build_expert_blob(layout, x.gate, x.up, x.down, blob); !s.ok())
        {
            return Result<Ptr>::failure(std::move(s));
        }
        const uint64_t idx =
            x.is_mtp ? trunk_experts + x.expert_id : static_cast<uint64_t>(x.layer) * g.moe_num_experts + x.expert_id;
        expert_names[static_cast<size_t>(idx)] = expert_buffer_name(x.layer, x.is_mtp, x.expert_id);
        add_expert_request(build, expert_names[static_cast<size_t>(idx)], std::move(blob), config.disable_offload, x.is_mtp ? 0x40000000u : x.layer);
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
    store->_expert_hit_counts.assign(static_cast<size_t>(total_experts), 0u);
    {
        const bool is_vulkan = luisa::string_view{device.backend_name()} == "vk";
        uint32_t tile_bytes = static_cast<uint32_t>(kMinPageBytes);
        bool has_offload_request = false;
        for (const auto& r : build.requests)
        {
            if (r.type == ReadOnlyBufferType::Offload) { has_offload_request = true; break; }
        }
        if (has_offload_request)
        {
            auto probe = device.create_sparse_buffer<uint32_t>(1u);
            if (!probe)
            {
                return Result<Ptr>::failure(StatusCode::unsupported,
                    "backend has no sparse-buffer support; pass --no-offload to host every expert "
                    "persistently (fails closed when they do not fit)",
                    "create_sparse_buffer<uint32_t>");
            }
            tile_bytes = static_cast<uint32_t>(probe.tile_size_bytes());
        }
        ReadOnlyBufferScheduleConfig sched_cfg{};
        if (auto ps = compute_schedule_config(g, config, tile_bytes, build.persistent_bytes, layout.total_bytes, is_vulkan); ps.ok())
        {
            sched_cfg = *ps.value;
        }
        else
        {
            return Result<Ptr>::failure(std::move(ps.status));
        }
        if (auto s = resolve_store_pins(build.requests, g, include_mtp, config, build.persistent_bytes, layout.total_bytes,
                                        tile_bytes, is_vulkan, &sched_cfg); !s.ok())
        {
            return Result<Ptr>::failure(std::move(s));
        }
        if (auto s = store->schedule_impl(device, stream, std::move(build.requests), config, build.persistent_bytes, layout.total_bytes, &sched_cfg);
            !s.ok())
        {
            return Result<Ptr>::failure(std::move(s));
        }
    }
    store->_persistent.reserve(build.persistent.size());
    store->_persistent_roles.reserve(build.persistent.size());
    store->_persistent_layers.reserve(build.persistent.size());
    for (const auto& pb : build.persistent)
    {
        Qwen4PersistentTensor t;
        t.rows = static_cast<uint32_t>(pb.rows);
        t.cols = static_cast<uint32_t>(pb.cols);
        t.is_f32 = pb.is_f32;
        if (pb.is_f32)
        {
            auto view = store->_manager.get_buffer_view<float>(pb.name);
            if (!view.ok()) { return Result<Ptr>::failure(std::move(view.status)); }
            t.f32 = *view.value;
            t.storage = WeightStorage::f32_dense;
        }
        else
        {
            auto view = store->_manager.get_buffer_view<uint32_t>(pb.name);
            if (!view.ok()) { return Result<Ptr>::failure(std::move(view.status)); }
            t.data = view.value->subview(0u, static_cast<size_t>(pb.data_words));
            if (pb.scales_words != 0u)
            {
                t.scales = view.value
                               ->subview(static_cast<size_t>(pb.scales_word_offset), static_cast<size_t>(pb.scales_words))
                               .as<float>();
            }
            t.storage = qwen4_weight_format_storage(config.format);
            t.scale_group = config.format == Qwen4WeightFormat::w4_a16 ? config.w4_group : qwen4_weight_format_default_group(config.format);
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
    uint64_t persistent_bytes, uint64_t expert_blob_bytes,
    const luisa::qwen::ReadOnlyBufferScheduleConfig* schedule_override
) noexcept
{
    bool has_offload = false;
    for (const auto& r : requests)
    {
        if (r.type == ReadOnlyBufferType::Offload)
        {
            has_offload = true;
            break;
        }
    }
    uint32_t tile_bytes = static_cast<uint32_t>(kMinPageBytes);
    if (has_offload)
    {
        auto probe = device.create_sparse_buffer<uint32_t>(1u);
        if (!probe)
        {
            return Status::error(
                StatusCode::unsupported,
                "backend has no sparse-buffer support; pass --no-offload to host every expert "
                "persistently (fails closed when they do not fit)",
                "create_sparse_buffer<uint32_t>"
            );
        }
        tile_bytes = static_cast<uint32_t>(probe.tile_size_bytes());
        probe = compute::SparseBuffer<uint32_t>{};
    }
    const bool is_vulkan = luisa::string_view{device.backend_name()} == "vk";
    ReadOnlyBufferScheduleConfig sched_value{};
    if (schedule_override != nullptr)
    {
        sched_value = *schedule_override;
    }
    else
    {
        auto sched = compute_schedule_config(_geometry, config, tile_bytes, persistent_bytes, expert_blob_bytes, is_vulkan);
        if (!sched.ok()) { return std::move(sched.status); }
        sched_value = *sched.value;
    }
    if (auto s = _manager.schedule(device, stream, std::move(requests), sched_value); !s.ok())
    {
        return s;
    }
    // W7: resolve expert_index -> manager buffer_index once for the whole
    // schedule so record_router_hits can batch index-based importance updates
    // without per-expert name formatting or hashing.
    _expert_buffer_indices.assign(static_cast<size_t>(_total_experts), UINT32_MAX);
    for (uint64_t idx = 0u; idx < _total_experts; ++idx)
    {
        const auto& name = _expert_names[static_cast<size_t>(idx)];
        if (name.empty()) { continue; }
        auto info = _manager.buffer_info(name);
        if (!info.ok())
        {
            return Status::error(
                StatusCode::internal_error,
                "scheduled expert buffer is missing from the manager",
                name
            );
        }
        _expert_buffer_indices[static_cast<size_t>(idx)] = info.value->buffer_index;
    }
    // Wave size: the number of experts that can be simultaneously resident.
    // Sub-page-packed formats conservatively assume one page per expert (a
    // scattered wave may touch one bin per expert).
    const auto stats = _manager.stats();
    if (has_offload)
    {
        const uint64_t pages_per_expert =
            std::max<uint64_t>(1u, ceil_div_u64(expert_blob_bytes, stats.page_size_bytes));
        const uint64_t wave = stats.max_physical_pages / pages_per_expert;
        _max_wave_experts =
            static_cast<uint32_t>(std::min<uint64_t>(_experts_per_layer, wave));
    }
    else
    {
        _max_wave_experts = _experts_per_layer;
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------
[[nodiscard]] const Qwen4PersistentTensor *
Qwen4WeightStore::persistent(Qwen4TensorRole role, uint32_t layer) const noexcept
{
    const auto r = static_cast<uint32_t>(role);
    if (r >= _persistent_role_count) { return nullptr; }
    const uint32_t layer_slot = layer == kQwen4GlobalLayer ? _geometry.num_layers : layer;
    if (layer_slot > _geometry.num_layers) { return nullptr; }
    const size_t slot = static_cast<size_t>(layer_slot) * _persistent_role_count + r;
    if (slot >= _persistent_index.size()) { return nullptr; }
    const uint32_t idx = _persistent_index[slot];
    return idx == UINT32_MAX ? nullptr : &_persistent[idx];
}

void Qwen4WeightStore::rebuild_persistent_index() noexcept
{
    // The role dimension adapts to the enum: one slot past the largest role the
    // store actually registered (a new Qwen4TensorRole value just widens it).
    uint32_t role_count = 0u;
    for (const auto role : _persistent_roles)
    {
        role_count = std::max(role_count, static_cast<uint32_t>(role) + 1u);
    }
    _persistent_role_count = role_count;
    const size_t slots =
        (static_cast<size_t>(_geometry.num_layers) + 1u) * static_cast<size_t>(role_count);
    if (_persistent_index.size() != slots) { luisa::vector_resize(_persistent_index, slots); }
    std::fill(_persistent_index.begin(), _persistent_index.end(), UINT32_MAX);
    for (size_t i = 0u; i < _persistent_roles.size(); ++i)
    {
        const uint32_t layer      = i < _persistent_layers.size() ? _persistent_layers[i] : kQwen4GlobalLayer;
        const uint32_t layer_slot = layer == kQwen4GlobalLayer ? _geometry.num_layers : layer;
        if (layer_slot > _geometry.num_layers) { continue; }
        auto& slot = _persistent_index[static_cast<size_t>(layer_slot) * role_count + static_cast<uint32_t>(_persistent_roles[i])];
        // First registration wins, exactly like the former linear scan.
        if (slot == UINT32_MAX) { slot = static_cast<uint32_t>(i); }
    }
}

void Qwen4WeightStore::init_hot_scratch() noexcept
{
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
    _importance_update_indices.clear();
    _importance_update_indices.reserve(static_cast<size_t>(_experts_per_layer));
    _importance_update_values.clear();
    _importance_update_values.reserve(static_cast<size_t>(_experts_per_layer));
}

[[nodiscard]] const luisa::string& Qwen4WeightStore::expert_name(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept
{
    static const luisa::string kEmpty;
    const uint64_t trunk = static_cast<uint64_t>(_geometry.num_layers) * _experts_per_layer;
    const uint64_t idx =
        is_mtp ? trunk + expert_id : static_cast<uint64_t>(layer) * _experts_per_layer + expert_id;
    if (idx >= _expert_names.size()) { return kEmpty; }
    return _expert_names[static_cast<size_t>(idx)];
}

[[nodiscard]] bool Qwen4WeightStore::is_expert_resident(uint32_t layer, bool is_mtp, uint32_t expert_id) const noexcept
{
    if (is_mtp && !_has_mtp) { return false; }
    if (!is_mtp && layer >= _geometry.num_layers) { return false; }
    if (expert_id >= _experts_per_layer) { return false; }
    return _manager.is_resident(expert_name(layer, is_mtp, expert_id));
}

// PR-6A: stable virtual view of one expert blob (no residency force, no LRU).
[[nodiscard]] Result<Qwen4WeightStore::ExpertVirtualView> Qwen4WeightStore::expert_virtual_view(
    uint32_t layer, bool is_mtp, uint32_t expert_id
) const noexcept
{
    if (is_mtp && !_has_mtp)
    {
        return Result<ExpertVirtualView>::failure(
            StatusCode::invalid_argument, "MTP expert requested but the store has no MTP", "is_mtp"
        );
    }
    if (!is_mtp && layer >= _geometry.num_layers)
    {
        return Result<ExpertVirtualView>::failure(
            StatusCode::invalid_argument, "expert layer out of range", "layer"
        );
    }
    if (expert_id >= _experts_per_layer)
    {
        return Result<ExpertVirtualView>::failure(
            StatusCode::invalid_argument, "expert id out of range", "expert_id"
        );
    }
    const auto& name = expert_name(layer, is_mtp, expert_id);
    if (name.empty())
    {
        return Result<ExpertVirtualView>::failure(
            StatusCode::not_found, "expert blob is absent from the store", name
        );
    }
    uint64_t byte_size = 0u;
    auto vv = _manager.get_virtual_word_view(name, byte_size);
    if (!vv.ok()) { return Result<ExpertVirtualView>::failure(std::move(vv.status)); }
    ExpertVirtualView out;
    out.view = vv.value->view;
    out.device_address = vv.value->native_device_address;
    out.byte_size = byte_size;
    return Result<ExpertVirtualView>::success(out);
}

[[nodiscard]] Result<Qwen4WeightStore::ExpertWaveGuard> Qwen4WeightStore::acquire_expert_wave(
    uint32_t layer, bool is_mtp, luisa::span<const uint32_t> expert_ids
) noexcept
{
    if (is_mtp && !_has_mtp)
    {
        return Result<ExpertWaveGuard>::failure(StatusCode::invalid_argument, "MTP experts requested but the store has no MTP", "is_mtp");
    }
    if (!is_mtp && layer >= _geometry.num_layers)
    {
        return Result<ExpertWaveGuard>::failure(StatusCode::invalid_argument, "expert wave layer out of range", "layer");
    }
    // Deduplicate, preserving first-seen order; validate ids. The scratch is
    // member state: one call stamp per expert instead of a fresh O(experts)
    // zeroed array (and a fresh id/name list) on every wave.
    auto &unique_ids = _wave_unique_ids;
    unique_ids.clear();
    ++_wave_stamp;
    if (_wave_stamp == 0u)
    { // wrapped: restart the epoch from a clean stamp array
        std::fill(_wave_seen_stamp.begin(), _wave_seen_stamp.end(), 0u);
        _wave_stamp = 1u;
    }
    const uint32_t stamp = _wave_stamp;
    for (const uint32_t e : expert_ids)
    {
        if (e >= _experts_per_layer)
        {
            return Result<ExpertWaveGuard>::failure(StatusCode::invalid_argument, "expert id out of range", "expert_ids");
        }
        if (_wave_seen_stamp[e] != stamp)
        {
            _wave_seen_stamp[e] = stamp;
            unique_ids.emplace_back(e);
        }
    }
    if (unique_ids.empty())
    {
        return Result<ExpertWaveGuard>::failure(StatusCode::invalid_argument, "expert wave is empty", "expert_ids");
    }
    if (unique_ids.size() > _max_wave_experts)
    {
        return Result<ExpertWaveGuard>::failure(
            StatusCode::out_of_memory,
            luisa::format("expert wave of {} exceeds the maximum of {} simultaneous experts", unique_ids.size(), _max_wave_experts),
            "expert_ids"
        );
    }
    const auto before = _manager.stats();
    uint64_t hits = 0u;
    auto &names = _wave_names;
    names.clear();
    names.reserve(unique_ids.size());
    for (const uint32_t e : unique_ids)
    {
        const auto &name = expert_name(layer, is_mtp, e);
        names.emplace_back(name);
        if (_manager.is_resident(name)) { ++hits; }
    }
    if (auto s = _manager.prepare(names); !s.ok())
    {
        return Result<ExpertWaveGuard>::failure(std::move(s));
    }
    ExpertWaveGuard guard;
    guard._store = this;
    guard._layer = layer;
    guard._is_mtp = is_mtp;
    guard._pins.reserve(unique_ids.size());
    guard._views.reserve(unique_ids.size());
    guard._unit_indices.reserve(unique_ids.size());
    for (const uint32_t e : unique_ids)
    {
        const auto &name = expert_name(layer, is_mtp, e);
        auto pin = _manager.acquire_pinned(name);
        if (!pin.ok()) { return Result<ExpertWaveGuard>::failure(std::move(pin.status)); }
        guard._pins.emplace_back(std::move(*pin.value));
        auto blob = _manager.get_buffer_view<uint32_t>(name);
        if (!blob.ok()) { return Result<ExpertWaveGuard>::failure(std::move(blob.status)); }
        // PR-7B: the manager unit of this expert, so mark_submitted() can
        // assign the wave reader fence to every unit of the wave.
        if (auto info = _manager.buffer_info(name); info.ok())
        {
            // Persistent experts have no sparse unit (kInvalidUnitIndex): they
            // are never evicted, so they carry no reader fence.
            if (info.value->unit_index != luisa::qwen::kInvalidUnitIndex &&
                std::find(guard._unit_indices.begin(), guard._unit_indices.end(),
                          info.value->unit_index) == guard._unit_indices.end())
            {
                guard._unit_indices.emplace_back(info.value->unit_index);
            }
        }
        else
        {
            return Result<ExpertWaveGuard>::failure(std::move(info.status));
        }
        Qwen4ExpertViews v;
        v.layer = layer;
        v.expert_id = e;
        v.is_mtp = is_mtp;
        const auto &L = _expert_layout;
        v.gate_up     = blob.value->subview(static_cast<size_t>(L.gate_up_word_offset), static_cast<size_t>(L.gate_up_words));
        v.down        = blob.value->subview(static_cast<size_t>(L.down_word_offset), static_cast<size_t>(L.down_words));
        if (L.scales_gate_up_words != 0u)
        {
            v.scales_gate_up =
                blob.value
                    ->subview(static_cast<size_t>(L.scales_gate_up_word_offset), static_cast<size_t>(L.scales_gate_up_words))
                    .as<float>();
            v.scales_down =
                blob.value
                    ->subview(static_cast<size_t>(L.scales_down_word_offset), static_cast<size_t>(L.scales_down_words))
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

uint64_t Qwen4WeightStore::ExpertWaveGuard::mark_submitted() noexcept
{
    if (_store == nullptr || _submitted || _unit_indices.empty()) { return 0u; }
    _submitted = true;
    return _store->_manager.mark_units_reader_fenced(
        luisa::span<const uint32_t>{_unit_indices.data(), _unit_indices.size()}
    );
}

[[nodiscard]] Status Qwen4WeightStore::record_router_hits(
    uint32_t layer, bool is_mtp, luisa::span<const uint32_t> expert_ids
) noexcept
{
    if (is_mtp && !_has_mtp)
    {
        return Status::error(StatusCode::invalid_argument, "MTP router hits without MTP", "is_mtp");
    }
    if (!is_mtp && layer >= _geometry.num_layers)
    {
        return Status::error(StatusCode::invalid_argument, "router hit layer out of range", "layer");
    }
    const uint64_t trunk = static_cast<uint64_t>(_geometry.num_layers) * _experts_per_layer;
    const uint64_t base = is_mtp ? trunk : static_cast<uint64_t>(layer) * _experts_per_layer;
    // O(K) hit marking with an epoch stamp (no O(experts * K) rescan and no
    // per-call O(experts) clear of the scratch array).
    ++_hit_epoch;
    if (_hit_epoch == 0u)
    { // wrapped: restart the epoch from a clean stamp array
        std::fill(_hit_stamp.begin(), _hit_stamp.end(), 0u);
        _hit_epoch = 1u;
    }
    const uint32_t epoch = _hit_epoch;
    for (const uint32_t id : expert_ids)
    {
        if (id < _experts_per_layer) { _hit_stamp[id] = epoch; }
    }
    const bool have_index_map = _expert_buffer_indices.size() == static_cast<size_t>(_total_experts);
    if (!have_index_map) [[unlikely]]
    {
        return Status::error(
            StatusCode::internal_error,
            "expert importance index map was not built at schedule time",
            "expert_buffer_indices"
        );
    }
    auto& update_indices = _importance_update_indices;
    auto& update_values  = _importance_update_values;
    update_indices.clear();
    update_values.clear();
    for (uint32_t e = 0u; e < _experts_per_layer; ++e)
    {
        const bool hit = _hit_stamp[e] == epoch;
        if (hit && base + e < _expert_hit_counts.size())
        {
            // PR-9A: cumulative unique hit count (one increment per forward
            // in which the expert was selected, independent of the EMA).
            auto& hc = _expert_hit_counts[static_cast<size_t>(base + e)];
            if (hc != UINT64_MAX) { ++hc; }
        }
        auto &ema = _expert_importance_ema[static_cast<size_t>(base + e)];
        ema = 0.95f * ema + 0.05f * (hit ? 1.0f : 0.0f);
        const float importance = std::min(10.0f, std::max(0.05f, ema));
        auto &last = _expert_importance_last[static_cast<size_t>(base + e)];
        if (importance == last) { continue; }// the manager already holds this score
        last = importance;
        const uint32_t buffer_index = _expert_buffer_indices[static_cast<size_t>(base + e)];
        if (buffer_index == UINT32_MAX) [[unlikely]]
        {
            return Status::error(
                StatusCode::internal_error,
                "expert buffer index is missing for the router hit layer",
                "expert_buffer_indices"
            );
        }
        update_indices.emplace_back(buffer_index);
        update_values.emplace_back(importance);
    }
    if (!update_indices.empty())
    {
        if (auto s = _manager.set_importance_by_index(
                luisa::span<const uint32_t>{ update_indices },
                luisa::span<const float>{ update_values }
            );
            !s.ok())
        {
            return s;
        }
    }
    return Status::success();
}

[[nodiscard]] luisa::qwen::ReadOnlyBufferStats Qwen4WeightStore::buffer_stats() const noexcept
{
    return _manager.stats();
}

void Qwen4WeightStore::trim_free_heaps() noexcept { _manager.trim_free_heaps(); }

}// namespace luisa::qwen4
