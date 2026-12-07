// Qwen3.5-4B shared engine layer -- streaming device weight upload.
// One tensor at a time, bounded host staging, recoverable failures only.
#include "qwen/weights.h"

#include "qwen/ds_sidecar.h"
#include "qwen/mtp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace luisa::qwen {
namespace {

constexpr uint64_t kMinChunkBytes = 64ull * 1024ull;
constexpr uint64_t kMaxChunkBytes = 64ull * 1024ull * 1024ull;

[[nodiscard]] uint64_t clamp_chunk_bytes(uint64_t requested) noexcept {
    const uint64_t c = std::clamp<uint64_t>(requested, kMinChunkBytes, kMaxChunkBytes);
    return c & ~15ull;// multiple of 16 (uint32 words / fp8 quads / f32)
}

// Upload `bytes` (host staging) into a float buffer in bounded chunks.
[[nodiscard]] Status upload_f32_stream(compute::Stream &stream, compute::Buffer<float> &dst,
                                       GgufReader &reader, const GgufTensorInfo &info,
                                       luisa::vector<float> &staging) {
    const uint64_t total = info.element_count;
    uint64_t done = 0;
    while (done < total) {
        const uint64_t n = std::min<uint64_t>(staging.size(), total - done);
        if (info.type == static_cast<uint32_t>(GgufTensorType::f32)) {
            if (auto s = reader.read_tensor_bytes_at(
                    info, done * 4u,
                    luisa::span<std::byte>{reinterpret_cast<std::byte *>(staging.data()),
                                           static_cast<size_t>(n * 4u)});
                !s.ok()) {
                return s;
            }
        } else {// BF16 -> explicit decode
            luisa::vector<uint16_t> raw(static_cast<size_t>(n));
            if (auto s = reader.read_tensor_bytes_at(
                    info, done * 2u,
                    luisa::span<std::byte>{reinterpret_cast<std::byte *>(raw.data()),
                                           static_cast<size_t>(n * 2u)});
                !s.ok()) {
                return s;
            }
            for (uint64_t i = 0; i < n; ++i) { staging[i] = bf16_to_f32(raw[i]); }
        }
        stream << dst.view(static_cast<size_t>(done), static_cast<size_t>(n))
                      .copy_from(luisa::span<const float>{staging.data(), static_cast<size_t>(n)});
        done += n;
    }
    return Status::success();
}

}// namespace

// ---------------------------------------------------------------------------
// Host packers
// ---------------------------------------------------------------------------
[[nodiscard]] Status pack_bf16_tensor(luisa::span<const std::byte> bytes,
                                      uint64_t element_count,
                                      luisa::span<uint32_t> packed_out) noexcept {
    uint64_t expect_bytes = 0;
    if (!checked_mul(element_count, 2u, expect_bytes) ||
        static_cast<uint64_t>(bytes.size()) != expect_bytes) {
        return Status::error(StatusCode::invalid_argument,
                             "bf16 payload byte size mismatch", "bytes");
    }
    const uint64_t words = (element_count + 1u) / 2u;
    if (static_cast<uint64_t>(packed_out.size()) != words) {
        return Status::error(StatusCode::invalid_argument,
                             "bf16 packed output size mismatch", "packed_out");
    }
    // Endian-explicit: GGUF BF16 codes are little-endian uint16 on disk; the
    // ABI word is lo | hi<<16 with the low element first.
    for (uint64_t w = 0; w < words; ++w) {
        uint32_t word = 0;
        for (uint32_t h = 0; h < 2u; ++h) {
            const uint64_t i = 2u * w + h;
            if (i < element_count) {
                const auto lo = static_cast<uint32_t>(bytes[2u * i]);
                const auto hi = static_cast<uint32_t>(bytes[2u * i + 1u]);
                word |= (lo | (hi << 8u)) << (16u * h);
            }
        }
        packed_out[w] = word;
    }
    return Status::success();
}

[[nodiscard]] Status quantize_fp8_row(luisa::span<const float> values,
                                      luisa::span<uint8_t> codes_out,
                                      luisa::span<float> scales_out) noexcept {
    const uint64_t k = values.size();
    if (static_cast<uint64_t>(codes_out.size()) != k) {
        return Status::error(StatusCode::invalid_argument,
                             "fp8 row codes output size mismatch", "codes_out");
    }
    const uint64_t groups = fp8_group_count(k);
    if (static_cast<uint64_t>(scales_out.size()) != groups) {
        return Status::error(StatusCode::invalid_argument,
                             "fp8 row scales output size mismatch", "scales_out");
    }
    for (uint64_t i = 0; i < k; ++i) {
        if (!std::isfinite(values[i])) {
            return Status::error(StatusCode::invalid_argument,
                                 "fp8 quantization input is not finite", "values");
        }
    }
    for (uint64_t g = 0; g < groups; ++g) {
        const uint64_t begin = g * kFp8GroupSize;
        const uint64_t end = std::min<uint64_t>(begin + kFp8GroupSize, k);
        float max_abs = 0.0f;
        for (uint64_t i = begin; i < end; ++i) {
            max_abs = std::max(max_abs, std::abs(values[i]));
        }
        // scale = max_abs / 448; zero groups get scale 0 and all-zero codes.
        const float scale = max_abs / kFp8E4M3Max;
        scales_out[g] = scale;
        if (scale == 0.0f) {
            for (uint64_t i = begin; i < end; ++i) { codes_out[i] = 0u; }
            continue;
        }
        for (uint64_t i = begin; i < end; ++i) {
            // values[i]/scale is bounded by 448 in exact math; the encoder
            // saturates any rounding overshoot to +/-448 as well.
            codes_out[i] = f32_to_fp8_e4m3(values[i] / scale);
        }
    }
    return Status::success();
}

[[nodiscard]] Status quantize_fp8_matrix(luisa::span<const float> values,
                                         uint64_t k, uint64_t n,
                                         luisa::span<uint32_t> packed_out,
                                         luisa::span<float> scales_out) noexcept {
    uint64_t elements = 0;
    if (!checked_mul(k, n, elements) || static_cast<uint64_t>(values.size()) != elements) {
        return Status::error(StatusCode::invalid_argument,
                             "fp8 matrix value count mismatch", "values");
    }
    const uint64_t words = (elements + 3u) / 4u;
    if (static_cast<uint64_t>(packed_out.size()) != words) {
        return Status::error(StatusCode::invalid_argument,
                             "fp8 matrix packed output size mismatch", "packed_out");
    }
    uint64_t groups_per_row = 0, scale_count = 0;
    groups_per_row = fp8_group_count(k);
    if (!checked_mul(groups_per_row, n, scale_count) ||
        static_cast<uint64_t>(scales_out.size()) != scale_count) {
        return Status::error(StatusCode::invalid_argument,
                             "fp8 matrix scales output size mismatch", "scales_out");
    }
    if (k == 0u || n == 0u) { return Status::success(); }
    luisa::vector<uint8_t> row_codes(static_cast<size_t>(k));
    for (uint64_t row = 0; row < n; ++row) {
        const auto row_values = values.subspan(static_cast<size_t>(row * k), static_cast<size_t>(k));
        const auto row_scales = scales_out.subspan(static_cast<size_t>(row * groups_per_row),
                                                   static_cast<size_t>(groups_per_row));
        if (auto s = quantize_fp8_row(row_values, row_codes, row_scales); !s.ok()) { return s; }
        // Pack this row's codes into the global quad stream. K is even for
        // every matrix in this model, but the packer handles any K: rows are
        // concatenated in element order before quad packing.
        for (uint64_t i = 0; i < k; ++i) {
            const uint64_t global = row * k + i;
            const uint64_t w = global / 4u;
            const uint32_t shift = 8u * (global % 4u);
            if (shift == 0u) { packed_out[w] = 0u; }
            packed_out[w] |= static_cast<uint32_t>(row_codes[i]) << shift;
        }
    }
    return Status::success();
}

[[nodiscard]] Status dequantize_fp8_matrix(luisa::span<const uint32_t> packed,
                                           luisa::span<const float> scales,
                                           uint64_t k, uint64_t n,
                                           luisa::span<float> out) noexcept {
    uint64_t elements = 0;
    if (!checked_mul(k, n, elements) || static_cast<uint64_t>(out.size()) != elements) {
        return Status::error(StatusCode::invalid_argument,
                             "fp8 dequant output size mismatch", "out");
    }
    if (static_cast<uint64_t>(packed.size()) != (elements + 3u) / 4u) {
        return Status::error(StatusCode::invalid_argument,
                             "fp8 dequant packed size mismatch", "packed");
    }
    const uint64_t groups_per_row = fp8_group_count(k);
    uint64_t scale_count = 0;
    if (!checked_mul(groups_per_row, n, scale_count) ||
        static_cast<uint64_t>(scales.size()) != scale_count) {
        return Status::error(StatusCode::invalid_argument,
                             "fp8 dequant scales size mismatch", "scales");
    }
    for (uint64_t row = 0; row < n; ++row) {
        for (uint64_t i = 0; i < k; ++i) {
            const uint64_t global = row * k + i;
            const uint8_t code = static_cast<uint8_t>((packed[global / 4u] >> (8u * (global % 4u))) & 0xffu);
            const float scale = scales[row * groups_per_row + i / kFp8GroupSize];
            out[global] = fp8_e4m3_to_f32(code) * scale;
        }
    }
    return Status::success();
}

// Device upload
// ---------------------------------------------------------------------------
namespace {

// One tensor's upload plan: the classification, the exact device byte ranges and
// which of the two transport paths moves the payload (opt_plan/10 section 3b.3).
struct TensorPlan {
    const QwenTensorRef *ref{nullptr};
    WeightStorage storage{WeightStorage::f32_dense};
    uint64_t element_count{0};
    uint64_t words{0};          // packed uint32 words (bf16/fp8)
    uint64_t groups_per_row{0}; // fp8 only
    uint64_t scale_count{0};    // fp8 only
    uint64_t f32_bytes{0};
    uint64_t packed_bytes{0};
    uint64_t scales_bytes{0};
    uint64_t total_bytes{0};
    bool direct_from_file{false};
    // Arena placement.
    compute::BufferView<float> f32;
    compute::BufferView<uint32_t> packed;
    compute::BufferView<float> scales;
};

[[nodiscard]] bool is_f32_type(uint32_t type) noexcept {
    return type == static_cast<uint32_t>(GgufTensorType::f32);
}

[[nodiscard]] uint64_t device_page_of(compute::Device &device) noexcept {
    const auto granularity = static_cast<uint64_t>(device.memory_granularity());
    if (granularity != 0u && (granularity & (granularity - 1u)) == 0u) { return granularity; }
    return 64ull * 1024ull;
}

// Max batch entries before the pipeline is flushed. DX coalesces a homogeneous
// unordered batch, so a handful of large batches beats a thousand tiny ones; the
// limit only keeps the builder (and the native queue) bounded.
constexpr uint64_t kMaxBatchEntries = 2048u;

// Host staging blocks for Path B (a small ring, opt_plan/10 section 3b.7): a
// block is reused only after the pipeline has synchronized, so the ring size is
// the number of chunks allowed in flight before that stall.
constexpr uint32_t kHostBlocks = 16u;

}// namespace

[[nodiscard]] Result<QwenDeviceWeights> QwenDeviceWeights::upload_refs(
    compute::Device &device, compute::Stream &stream,
    const GgufReader &reader, luisa::span<const QwenTensorRef> refs,
    const QwenWeightUploadOptions &options,
    QwenWeightUploadReport *report) {
    using R = Result<QwenDeviceWeights>;
    QwenDeviceWeights weights;
    QwenWeightUploadReport local_report;
    auto &rep = report != nullptr ? *report : local_report;
    rep = QwenWeightUploadReport{};
    const uint64_t chunk_bytes = clamp_chunk_bytes(options.chunk_bytes);
    // The reader is logically const for payload reads; the API takes a
    // non-const reader because FILE* positioning is internal state.
    auto &mutable_reader = const_cast<GgufReader &>(reader);

    // ---- the only transport: the DStorageExt pipeline --------------------
    QwenDSUploadOptions ds_options;
    ds_options.wait = options.upload.wait;
    ds_options.sidecar = options.upload.sidecar;
    ds_options.ds_chunk_bytes = options.upload.ds_chunk_bytes;
    ds_options.ds_inflight_bytes = options.upload.ds_inflight_bytes;
    ds_options.ds_priority = options.upload.ds_priority;
    QwenDStorageCaps ds_caps;
    auto pipeline_result = QwenDStoragePipeline::create(device, ds_options, &ds_caps);
    if (!pipeline_result.ok()) {
        return R::failure(std::move(pipeline_result.status));
    }
    auto pipeline = std::move(*pipeline_result.value);
    if (auto s = pipeline->open_source_file(reader.path().string()); !s.ok()) {
        return R::failure(std::move(s));
    }
    const uint64_t direct_chunk = pipeline->chunk_bytes();

    // ---- pass 1: classify every tensor and compute its exact byte ranges ---
    luisa::vector<TensorPlan> plans;
    plans.reserve(refs.size());
    uint64_t payload_bytes = 0;
    for (const auto &ref : refs) {
        const auto &info = *ref.info;
        auto storage = classify_weight_storage(info.name, info.type, info.dims, options.fp8);
        if (!storage.ok()) { return R::failure(std::move(storage.status)); }
        TensorPlan plan;
        plan.ref = &ref;
        plan.storage = *storage.value;
        plan.element_count = info.element_count;
        const bool source_f32 = is_f32_type(info.type);
        if (plan.storage == WeightStorage::f32_dense) {
            if (static_cast<uint32_t>(GgufTensorType::f32) != info.type &&
                static_cast<uint32_t>(GgufTensorType::bf16) != info.type) {
                return R::failure(StatusCode::unsupported,
                                  "dense F32 upload requires an F32/BF16 source "
                                  "(Q8_0 needs explicit dequantization)",
                                  info.name);
            }
            plan.f32_bytes = info.element_count * 4u;
            // F32 source: the GGUF bytes ARE the device bytes -> Path A.
            // BF16 source: explicit BF16->F32 decode -> Path B.
            plan.direct_from_file = source_f32;
            plan.total_bytes = plan.f32_bytes;
        } else if (plan.storage == WeightStorage::bf16_packed) {
            // Raw copy of the GGUF BF16 payload into the uint32 pair ABI (the
            // byte layout is identical on a little-endian host) -> Path A.
            plan.words = (info.element_count + 1u) / 2u;
            plan.packed_bytes = plan.words * 4u;
            plan.direct_from_file = true;
            plan.total_bytes = plan.packed_bytes;
        } else {
            if (info.dims.size() != 2u) {
                return R::failure(StatusCode::internal_error,
                                  "fp8 storage selected for a non-matrix tensor", info.name);
            }
            const uint64_t k = info.dims[0];
            const uint64_t n = info.dims[1];
            plan.words = (info.element_count + 3u) / 4u;
            plan.groups_per_row = fp8_group_count(k);
            if (!checked_mul(plan.groups_per_row, n, plan.scale_count)) {
                return R::failure(StatusCode::invalid_argument,
                                  "fp8 scale count overflow", info.name);
            }
            if (k % 4u != 0u) {
                return R::failure(StatusCode::unsupported,
                                  "fp8 streaming requires K % 4 == 0 (row quad alignment)",
                                  info.name);
            }
            plan.packed_bytes = plan.words * 4u;
            plan.scales_bytes = plan.scale_count * 4u;
            // Quantisation happens on the CPU at load time: Path B.
            plan.direct_from_file = false;
            plan.total_bytes = plan.packed_bytes + plan.scales_bytes;
        }
        payload_bytes += plan.total_bytes;
        plans.emplace_back(std::move(plan));
    }

    // ---- arena(s) --------------------------------------------------------
    QwenDeviceArenaOptions arena_options;
    arena_options.slab_bytes_cap = options.slab_bytes;
    const auto page_bytes = device_page_of(device);
    // Size-desc/name-asc placement (opt_plan/10 section 3.2): the large,
    // page-aligned slabs are carved first and the small tensors fill the tail.
    luisa::vector<uint32_t> order(plans.size());
    for (uint32_t i = 0; i < order.size(); ++i) { order[i] = i; }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (plans[a].total_bytes != plans[b].total_bytes) {
            return plans[a].total_bytes > plans[b].total_bytes;
        }
        return plans[a].ref->info->name < plans[b].ref->info->name;
    });
    if (options.gather) {
        QwenDeviceArena arena;
        if (auto s = arena.create(device, static_cast<uint32_t>(page_bytes), arena_options,
                                  "weights");
            !s.ok()) {
            return R::failure(std::move(s));
        }
        weights._arenas.emplace_back(std::move(arena));
    } else {
        // One arena per tensor: the A/B switch for the layout, not for the
        // transport (every byte still travels through dstorage).
        weights._arenas.reserve(plans.size());
        for (size_t i = 0; i < plans.size(); ++i) {
            QwenDeviceArena arena;
            if (auto s = arena.create(device, static_cast<uint32_t>(page_bytes), arena_options,
                                      plans[i].ref->info->name);
                !s.ok()) {
                return R::failure(std::move(s));
            }
            weights._arenas.emplace_back(std::move(arena));
        }
    }
    for (auto index : order) {
        auto &plan = plans[index];
        const auto &name = plan.ref->info->name;
        auto &arena = options.gather ? weights._arenas.front() : weights._arenas[index];
        // Tensors at or above the arena threshold are page aligned (relative
        // waste <= page/size); smaller ones use the 256 B quantum.
        const auto allocate = [&](uint64_t bytes, luisa::string_view tag)
            -> Result<QwenDeviceArena::Allocation> {
            return bytes >= page_bytes * 8u ?
                       arena.allocate_page_aligned(bytes, tag) :
                       arena.allocate(bytes, 256u, tag);
        };
        if (plan.f32_bytes != 0u) {
            auto alloc = allocate(plan.f32_bytes, name);
            if (!alloc.ok()) { return R::failure(std::move(alloc.status)); }
            plan.f32 = alloc.value->bytes.as<float>();
        }
        if (plan.packed_bytes != 0u) {
            auto alloc = allocate(plan.packed_bytes, luisa::string{name} + ".packed");
            if (!alloc.ok()) { return R::failure(std::move(alloc.status)); }
            plan.packed = alloc.value->bytes.as<uint32_t>();
        }
        if (plan.scales_bytes != 0u) {
            auto alloc = allocate(plan.scales_bytes, luisa::string{name} + ".scales");
            if (!alloc.ok()) { return R::failure(std::move(alloc.status)); }
            plan.scales = alloc.value->bytes.as<float>();
        }
    }

    // ---- the tensor list, in model order --------------------------------
    weights._tensors.reserve(plans.size());
    for (auto &plan : plans) {
        const auto &info = *plan.ref->info;
        QwenDeviceTensor t;
        t.role = plan.ref->role;
        t.layer = plan.ref->layer;
        t.name = info.name;
        t.storage = plan.storage;
        t.dims = info.dims;
        t.element_count = plan.element_count;
        t.f32 = plan.f32;
        t.packed = plan.packed;
        t.scales = plan.scales;
        t.groups_per_row = plan.groups_per_row;
        weights._tensors.emplace_back(std::move(t));
        switch (plan.storage) {
            case WeightStorage::f32_dense: rep.f32_count++; break;
            case WeightStorage::bf16_packed: rep.bf16_count++; break;
            case WeightStorage::fp8_packed: rep.fp8_count++; break;
        }
        rep.device_bytes += plan.total_bytes;
        rep.tensor_count++;
    }

    // ---- Path C: the optional compressed sidecar -------------------------
    // Validated against the GGUF before a single request is issued; a stale or
    // truncated container is `invalid_argument`, never a silent raw read.
    QwenDsSidecar sidecar;
    bool use_sidecar = false;
    if (options.upload.sidecar) {
        const auto sidecar_path = qwen_ds_sidecar_path(reader.path());
        std::error_code ec;
        if (std::filesystem::exists(sidecar_path, ec)) {
            auto opened = QwenDsSidecar::open(sidecar_path);
            if (!opened.ok()) { return R::failure(std::move(opened.status)); }
            if (auto s = opened.value->validate_against(reader, refs); !s.ok()) {
                return R::failure(std::move(s));
            }
            if (auto s = pipeline->open_sidecar_file(sidecar_path.string()); !s.ok()) {
                return R::failure(std::move(s));
            }
            sidecar = std::move(*opened.value);
            use_sidecar = true;
        }
    }

    // ---- Path A: direct file -> device, one batch per source object -------
    {
        uint64_t tag = 1u;
        uint64_t entries = 0u;
        pipeline->begin_batch(tag, /*unordered=*/true);
        for (auto &plan : plans) {
            if (!plan.direct_from_file) { continue; }
            const auto &info = *plan.ref->info;
            // A Path C entry replaces the raw reads of this tensor chunk by chunk
            // (the chunk table was validated to tile the destination exactly).
            const QwenDsSidecarEntry *compressed = nullptr;
            if (use_sidecar) {
                const auto ordinal = static_cast<uint32_t>(plan.ref->info - reader.tensors().data());
                for (const auto &entry : sidecar.entries()) {
                    if (entry.ordinal == ordinal) {
                        compressed = &entry;
                        break;
                    }
                }
                if (compressed != nullptr && compressed->uncompressed_bytes != plan.total_bytes) {
                    return R::failure(StatusCode::invalid_argument,
                                      ".dsgk entry size does not match the tensor", info.name);
                }
            }
            if (compressed != nullptr) {
                for (const auto &chunk : compressed->chunks) {
                    compute::ByteBufferView range = plan.f32_bytes != 0u ?
                                                        compute::ByteBufferView{
                                                            plan.f32.subview(
                                                                static_cast<size_t>(chunk.dst_offset / 4u),
                                                                static_cast<size_t>(chunk.uncompressed_bytes / 4u))} :
                                                        compute::ByteBufferView{
                                                            plan.packed.subview(
                                                                static_cast<size_t>(chunk.dst_offset / 4u),
                                                                static_cast<size_t>((chunk.uncompressed_bytes + 3u) / 4u))};
                    auto s = pipeline->add_sidecar(chunk.compressed_offset,
                                                   chunk.compressed_bytes, range);
                    if (!s.ok()) { return R::failure(std::move(s)); }
                    entries++;
                    if (entries >= kMaxBatchEntries ||
                        pipeline->batch_bytes() + chunk.compressed_bytes >
                            pipeline->inflight_bytes()) {
                        if (auto sub = pipeline->submit_batch(); !sub.ok()) {
                            return R::failure(std::move(sub));
                        }
                        pipeline->begin_batch(++tag, true);
                        entries = 0u;
                    }
                }
                continue;
            }
            const uint64_t bytes_per_element = is_f32_type(info.type) ? 4u : 2u;
            const uint64_t total_bytes = plan.total_bytes;
            for (uint64_t offset = 0; offset < total_bytes; offset += direct_chunk) {
                const uint64_t bytes = std::min(direct_chunk, total_bytes - offset);
                compute::ByteBufferView dst = plan.f32_bytes != 0u ?
                                                  compute::ByteBufferView{plan.f32} :
                                                  compute::ByteBufferView{plan.packed};
                // Byte sub-range of the destination arena slice.
                const auto element_offset = offset / bytes_per_element;
                const auto element_count = bytes / bytes_per_element;
                compute::ByteBufferView range = plan.f32_bytes != 0u ?
                                                    compute::ByteBufferView{
                                                        plan.f32.subview(static_cast<size_t>(element_offset),
                                                                         static_cast<size_t>(element_count))} :
                                                    compute::ByteBufferView{
                                                        plan.packed.subview(static_cast<size_t>(element_offset / 2u),
                                                                            static_cast<size_t>((element_count + 1u) / 2u))};
                auto s = pipeline->add_file(info.data_offset + offset, bytes, range);
                if (!s.ok()) { return R::failure(std::move(s)); }
                static_cast<void>(dst);
                entries++;
                // Flow control (section 3b.4): never hand the native queue more
                // than the in-flight watermark at once, otherwise one 8 GiB batch
                // overflows it.
                if (entries >= kMaxBatchEntries ||
                    pipeline->batch_bytes() + direct_chunk > pipeline->inflight_bytes()) {
                    if (auto sub = pipeline->submit_batch(); !sub.ok()) {
                        return R::failure(std::move(sub));
                    }
                    pipeline->begin_batch(++tag, true);
                    entries = 0u;
                }
            }
        }
        if (auto s = pipeline->submit_batch(); !s.ok()) { return R::failure(std::move(s)); }
    }

    // ---- Path B: host staging block -> device ----------------------------
    {
        // Exact size of the largest Path B transfer: a dense tensor moves at most
        // `chunk_bytes`, an FP8 chunk moves its packed words plus its per-row
        // scales. Sizing the block ring once avoids a mid-load reallocation (and
        // makes an undersized block a real bug rather than a routine case).
        uint64_t staging_block_bytes = chunk_bytes;
        for (const auto &plan : plans) {
            if (plan.direct_from_file || plan.storage != WeightStorage::fp8_packed) { continue; }
            const uint64_t k = plan.ref->info->dims[0];
            const uint64_t rows = std::max<uint64_t>(1u, chunk_bytes / (4u * std::max<uint64_t>(k, 1u)));
            const uint64_t elems = rows * k;
            const uint64_t packed = ((elems + 3u) / 4u) * 4u;
            const uint64_t scales = rows * plan.groups_per_row * 4u;
            staging_block_bytes = std::max(staging_block_bytes, packed + scales);
        }
        QwenUploadStaging staging;
        bool configured = false;
        luisa::vector<uint32_t> blocks;
        uint32_t next_block = 0u;
        uint32_t in_flight = 0u;
        uint64_t tag = 1000u;
        const auto host_block = [&](uint64_t bytes) -> Result<uint32_t> {
            if (blocks.empty()) {
                const auto block_bytes = std::max(bytes, staging_block_bytes);
                for (uint32_t i = 0; i < kHostBlocks; ++i) {
                    auto b = pipeline->allocate_host_block(block_bytes);
                    if (!b.ok()) { return b; }
                    blocks.emplace_back(*b.value);
                }
            } else if (pipeline->host_block_bytes(blocks.front()) < bytes) {
                return Result<uint32_t>::failure(
                    StatusCode::internal_error,
                    "host staging block is smaller than the requested chunk", "dstorage");
            }
            if (in_flight == kHostBlocks) {
                // The oldest block is still being DMA'd: this is the ONLY place
                // the loader needs back-pressure bookkeeping (section 3b.7).
                if (auto s = pipeline->synchronize(); !s.ok()) { return Result<uint32_t>::failure(std::move(s)); }
                in_flight = 0u;
            }
            const auto block = blocks[next_block];
            next_block = (next_block + 1u) % kHostBlocks;
            in_flight++;
            return Result<uint32_t>::success(block);
        };

        for (auto &plan : plans) {
            if (plan.direct_from_file) { continue; }
            // The staging set is sized ONCE, before the first converted tensor
            // needs it (a pure Path A load therefore allocates none of it).
            if (!configured) {
                staging.configure(chunk_bytes);
                configured = true;
            }
            const auto &info = *plan.ref->info;
            if (plan.storage == WeightStorage::f32_dense) {
                // BF16 -> F32 explicit decode, written into host memory.
                const uint64_t elems_per_chunk = chunk_bytes / 4u;
                for (uint64_t done = 0; done < info.element_count; done += elems_per_chunk) {
                    const uint64_t n = std::min(elems_per_chunk, info.element_count - done);
                    if (n * 2u > staging.u16_view.capacity()) {
                        return R::failure(StatusCode::internal_error,
                                          "staging buffer is smaller than the chunk", info.name);
                    }
                    staging.u16_view.resize(static_cast<size_t>(n * 2u));
                    if (auto s = mutable_reader.read_tensor_bytes_at(
                            info, done * 2u, staging.u16_view.span());
                        !s.ok()) {
                        return R::failure(std::move(s));
                    }
                    staging.f32_view.resize(static_cast<size_t>(n * 4u));
                    auto f32_out = staging.f32_view.as_span<float>();
                    const auto raw = staging.u16_view.as_span<uint16_t>();
                    for (uint64_t i = 0; i < n; ++i) { f32_out[i] = bf16_to_f32(raw[i]); }
                    auto block = host_block(n * 4u);
                    if (!block.ok()) { return R::failure(std::move(block.status)); }
                    auto dst = pipeline->host_block(*block.value);
                    std::memcpy(dst.data(), f32_out.data(), static_cast<size_t>(n * 4u));
                    pipeline->begin_batch(++tag, true);
                    auto add = pipeline->add_host(
                        *block.value, 0u, n * 4u,
                        compute::ByteBufferView{
                            plan.f32.subview(static_cast<size_t>(done), static_cast<size_t>(n))});
                    if (!add.ok()) { return R::failure(std::move(add)); }
                    if (auto s = pipeline->submit_batch(); !s.ok()) { return R::failure(std::move(s)); }
                }
                continue;
            }
            // FP8 E4M3: decode a bounded set of rows, quantize, pack.
            const uint64_t k = info.dims[0];
            const uint64_t n = info.dims[1];
            const uint64_t groups_per_row = plan.groups_per_row;
            const uint64_t rows_per_chunk = std::max<uint64_t>(1u, chunk_bytes / (4u * std::max<uint64_t>(k, 1u)));
            for (uint64_t row = 0; row < n; row += rows_per_chunk) {
                const uint64_t rows = std::min(rows_per_chunk, n - row);
                const uint64_t elems = rows * k;
                staging.f32_view.resize(static_cast<size_t>(elems * 4u));
                auto row_values = staging.f32_view.as_span<float>();
                const uint64_t elem_off = row * k;
                if (is_f32_type(info.type)) {
                    if (auto s = mutable_reader.read_tensor_bytes_at(
                            info, elem_off * 4u,
                            luisa::span<std::byte>{reinterpret_cast<std::byte *>(row_values.data()),
                                                   static_cast<size_t>(elems * 4u)});
                        !s.ok()) {
                        return R::failure(std::move(s));
                    }
                } else {
                    staging.u16_view.resize(static_cast<size_t>(elems * 2u));
                    if (auto s = mutable_reader.read_tensor_bytes_at(
                            info, elem_off * 2u, staging.u16_view.span());
                        !s.ok()) {
                        return R::failure(std::move(s));
                    }
                    const auto raw = staging.u16_view.as_span<uint16_t>();
                    for (uint64_t i = 0; i < elems; ++i) { row_values[i] = bf16_to_f32(raw[i]); }
                }
                // Quantize row by row into a contiguous code block, then pack.
                staging.bytes.resize(static_cast<size_t>(elems));
                auto block_codes = staging.bytes.as_span<uint8_t>();
                staging.u32_view.resize(static_cast<size_t>(rows * groups_per_row * 4u));
                auto scale_staging = staging.u32_view.as_span<float>();
                for (uint64_t r = 0; r < rows; ++r) {
                    if (auto s = quantize_fp8_row(
                            luisa::span<const float>{row_values.data() + r * k, static_cast<size_t>(k)},
                            luisa::span<uint8_t>{block_codes.data() + r * k, static_cast<size_t>(k)},
                            luisa::span<float>{scale_staging.data() + r * groups_per_row,
                                               static_cast<size_t>(groups_per_row)});
                        !s.ok()) {
                        return R::failure(std::move(s));
                    }
                }
                const uint64_t global_begin = row * k;
                const uint64_t word_begin = global_begin / 4u;
                const uint64_t words = (elems + 3u) / 4u;
                const uint64_t packed_bytes = words * 4u;
                const uint64_t scales_bytes = rows * groups_per_row * 4u;
                // Both ranges come out of the SAME host block: packed words
                // first, scales after them (still disjoint destinations).
                const uint64_t scales_offset = packed_bytes;
                auto block = host_block(scales_offset + scales_bytes);
                if (!block.ok()) { return R::failure(std::move(block.status)); }
                auto dst = pipeline->host_block(*block.value);
                auto *packed_out = reinterpret_cast<uint32_t *>(dst.data());
                auto *scales_out = reinterpret_cast<float *>(dst.data() + scales_offset);
                std::memset(packed_out, 0, static_cast<size_t>(packed_bytes));
                for (uint64_t i = 0; i < elems; ++i) {
                    const uint64_t global = global_begin + i;
                    packed_out[global / 4u - word_begin] |=
                        static_cast<uint32_t>(block_codes[i]) << (8u * (global % 4u));
                }
                std::memcpy(scales_out, scale_staging.data(), static_cast<size_t>(scales_bytes));
                pipeline->begin_batch(++tag, true);
                if (auto s = pipeline->add_host(
                        *block.value, 0u, packed_bytes,
                        compute::ByteBufferView{plan.packed.subview(static_cast<size_t>(word_begin),
                                                                   static_cast<size_t>(words))});
                    !s.ok()) {
                    return R::failure(std::move(s));
                }
                if (auto s = pipeline->add_host(
                        *block.value, scales_offset, scales_bytes,
                        compute::ByteBufferView{plan.scales.subview(static_cast<size_t>(row * groups_per_row),
                                                                   static_cast<size_t>(rows * groups_per_row))});
                    !s.ok()) {
                    return R::failure(std::move(s));
                }
                if (auto s = pipeline->submit_batch(); !s.ok()) { return R::failure(std::move(s)); }
            }
            rep.diagnostics.emplace_back(Diagnostic{
                DiagnosticSeverity::info, "fp8_quantized",
                "matrix quantized from " + luisa::string{gguf_tensor_type_name(info.type)} +
                    " to FP8 E4M3 at load time (per-row groups of 64, FP32 scales): " +
                    plan.ref->info->name});
        }
        rep.host_staging_bytes = staging.f32_view.capacity() + staging.u32_view.capacity() +
                                 staging.u16_view.capacity() + staging.bytes.capacity();
        rep.host_staging_allocations = configured ? 4u : 0u;
    }

    // ---- barrier ---------------------------------------------------------
    weights._pipeline = std::move(pipeline);
    if (options.upload.wait) {
        if (auto s = weights.wait_ready(); !s.ok()) { return R::failure(std::move(s)); }
    } else {
        weights._ready = false;
    }

    // ---- report ----------------------------------------------------------
    rep.paths = weights._pipeline->paths();
    if (options.gather) {
        const auto &stats = weights._arenas.front().stats();
        rep.arena_bytes = stats.resolved_bytes;
        rep.arena_slabs = stats.slab_count;
        rep.padding_bytes = stats.padding_bytes;
        rep.slack_bytes = stats.slack_bytes;
    } else {
        for (const auto &arena : weights._arenas) {
            rep.arena_bytes += arena.stats().resolved_bytes;
            rep.arena_slabs += arena.stats().slab_count;
            rep.padding_bytes += arena.stats().padding_bytes;
            rep.slack_bytes += arena.stats().slack_bytes;
        }
    }
    static_cast<void>(payload_bytes);
    return R::success(std::move(weights));
}


[[nodiscard]] Result<QwenDeviceWeights> QwenDeviceWeights::upload(
    compute::Device &device, compute::Stream &stream, const GgufReader &reader,
    const Qwen35Model &model, const QwenWeightUploadOptions &options,
    QwenWeightUploadReport *report) {
    return upload_refs(device, stream, reader, model.tensors(), options, report);
}

[[nodiscard]] Result<QwenDeviceWeights> QwenDeviceWeights::upload_nextn(
    compute::Device &device, compute::Stream &stream, const GgufReader &reader,
    const QwenWeightUploadOptions &options, QwenWeightUploadReport *report) {
    using R = Result<QwenDeviceWeights>;
    const auto eligibility = probe_mtp_eligibility(reader);
    if (!eligibility.benchmark_feasible) {
        return R::failure(StatusCode::unsupported,
                          "NextN upload requires a complete draft and validated target trunk",
                          eligibility.reason);
    }
    struct Spec {
        const char *suffix;
        QwenTensorRole role;
        bool required;
    };
    static constexpr Spec specs[] = {
        {"eh_proj.weight", QwenTensorRole::gdn_qkv, true},
        {"enorm.weight", QwenTensorRole::gdn_norm, true},
        {"hnorm.weight", QwenTensorRole::gdn_a, true},
        {"shared_head.norm.weight", QwenTensorRole::output_norm, true},
        {"attn_norm.weight", QwenTensorRole::attn_norm, true},
        {"post_attention_norm.weight", QwenTensorRole::post_attention_norm, true},
        {"attn_q.weight", QwenTensorRole::attn_q, true},
        {"attn_k.weight", QwenTensorRole::attn_k, true},
        {"attn_v.weight", QwenTensorRole::attn_v, true},
        {"attn_output.weight", QwenTensorRole::attn_output, true},
        {"attn_q_norm.weight", QwenTensorRole::attn_q_norm, true},
        {"attn_k_norm.weight", QwenTensorRole::attn_k_norm, true},
        {"ffn_gate.weight", QwenTensorRole::ffn_gate, true},
        {"ffn_up.weight", QwenTensorRole::ffn_up, true},
        {"ffn_down.weight", QwenTensorRole::ffn_down, true},
        {"token_embd.weight", QwenTensorRole::token_embd, false},
        {"output.weight", QwenTensorRole::token_embd, false},
    };
    luisa::vector<QwenTensorRef> refs;
    for (const auto &spec : specs) {
        const auto name = luisa::string{"blk.32."} + spec.suffix;
        const auto *info = reader.find(name);
        if (info == nullptr) {
            if (spec.required) {
                return R::failure(StatusCode::unsupported, "required NextN tensor disappeared after validation", name);
            }
            continue;
        }
        refs.emplace_back(QwenTensorRef{spec.role, kMtpDraftBlockIndex, info});
    }
    return upload_refs(device, stream, reader, luisa::span<const QwenTensorRef>{refs}, options, report);
}

void QwenUploadStaging::configure(uint64_t chunk) noexcept {
    if (configured) { return; }
    chunk_bytes = chunk;
    // reserve(), not resize(): rule R2 -- the live size is set per chunk by the
    // conversion code, the allocation happens exactly once here.
    f32_view.reserve(static_cast<size_t>(chunk));
    u32_view.reserve(static_cast<size_t>(chunk));
    u16_view.reserve(static_cast<size_t>(chunk));
    bytes.reserve(static_cast<size_t>(chunk));
    configured = true;
    allocations = 4u;
}


[[nodiscard]] Status QwenDeviceWeights::wait_ready() {
    if (_ready) { return Status::success(); }
    if (_pipeline != nullptr) {
        if (auto s = _pipeline->wait_ready(); !s.ok()) { return s; }
    }
    // Views are final from here on: nothing else may be carved out of the slabs.
    for (auto &arena : _arenas) { arena.seal(); }
    _ready = true;
    return Status::success();
}

[[nodiscard]] const QwenDeviceTensor *QwenDeviceWeights::find(luisa::string_view name) const noexcept {
    for (const auto &t : _tensors) {
        if (t.name == name) { return &t; }
    }
    return nullptr;
}

[[nodiscard]] const QwenDeviceTensor *QwenDeviceWeights::find(QwenTensorRole role,
                                                              uint64_t layer) const noexcept {
    for (const auto &t : _tensors) {
        if (t.role == role && t.layer == layer) { return &t; }
    }
    return nullptr;
}

}// namespace luisa::qwen
