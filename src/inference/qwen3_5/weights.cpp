// Qwen3.5-4B shared engine layer -- streaming device weight upload.
// One tensor at a time, bounded host staging, recoverable failures only.
#include "inference/qwen3_5/weights.h"

#include "inference/qwen3_5/mtp.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <string>
#include <thread>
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
                                       luisa::vector<float> &staging,
                                       luisa::vector<uint16_t> &decode_staging) {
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
        } else {// BF16 -> explicit decode (reusing the caller's staging vector)
            decode_staging.resize(static_cast<size_t>(n));
            if (auto s = reader.read_tensor_bytes_at(
                    info, done * 2u,
                    luisa::span<std::byte>{reinterpret_cast<std::byte *>(decode_staging.data()),
                                           static_cast<size_t>(n * 2u)});
                !s.ok()) {
                return s;
            }
            for (uint64_t i = 0; i < n; ++i) { staging[static_cast<size_t>(i)] = bf16_to_f32(decode_staging[static_cast<size_t>(i)]); }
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

// ---- P3-3: parallel Q8_0 unpack -------------------------------------------
// The Q8_0 ABI packer walks 34-byte blocks independently, so a large chunk can be
// split into DISJOINT block ranges packed by up to four host threads. Every block
// lands in exactly the same output words/scales whatever the thread count, so the
// device bytes are bit-identical to the single-threaded pack (deterministic).
constexpr uint64_t kParallelQ8_0BlockThreshold = 8192ull;
constexpr unsigned kMaxQ8_0PackThreads = 4u;

[[nodiscard]] Status pack_q8_0_blocks_parallel(luisa::span<const std::byte> raw,
                                            uint64_t blocks,
                                            luisa::span<uint32_t> words,
                                            luisa::span<float> scales) noexcept {
    constexpr uint64_t kWordsPerBlock = kQ8_0BlockSize / 4u;// 8 words per block
    // Extents are validated ONCE, before any slice is taken: a worker subspan must
    // stay inside the caller's buffers, so an overflowing or short span is a
    // recoverable failure here instead of an out-of-bounds write inside a thread.
    uint64_t expect_bytes = 0, expect_words = 0;
    if (!checked_mul(blocks, kQ8_0BlockBytes, expect_bytes) ||
        !checked_mul(blocks, kWordsPerBlock, expect_words)) {
        return Status::error(StatusCode::invalid_argument,
                             "q8_0 block count overflows the payload size", "blocks");
    }
    if (static_cast<uint64_t>(raw.size()) != expect_bytes ||
        static_cast<uint64_t>(words.size()) != expect_words ||
        static_cast<uint64_t>(scales.size()) != blocks) {
        return Status::error(StatusCode::invalid_argument,
                             "q8_0 payload/word/scale extents do not match the block count",
                             "blocks");
    }
    if (blocks == 0u) { return Status::success(); }
    if (blocks < kParallelQ8_0BlockThreshold) {
        return pack_q8_0_blocks(raw, blocks * kQ8_0BlockSize, words, scales);
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n_threads = std::min<unsigned>(
        kMaxQ8_0PackThreads, std::max<unsigned>(1u, hw));
    if (n_threads <= 1u) {
        return pack_q8_0_blocks(raw, blocks * kQ8_0BlockSize, words, scales);
    }
    // One slot per worker: each thread only ever writes its OWN entry, so the
    // status hand-off after joining needs no lock (and no exception).
    Status worker_status[kMaxQ8_0PackThreads];
    auto worker = [&](unsigned index) {
        const uint64_t begin = blocks * index / n_threads;
        const uint64_t end = blocks * (index + 1u) / n_threads;
        if (begin >= end) {
            worker_status[index] = Status::success();
            return;
        }
        const uint64_t slice_blocks = end - begin;
        worker_status[index] = pack_q8_0_blocks(
            raw.subspan(static_cast<size_t>(begin * kQ8_0BlockBytes),
                        static_cast<size_t>(slice_blocks * kQ8_0BlockBytes)),
            slice_blocks * kQ8_0BlockSize,
            words.subspan(static_cast<size_t>(begin * kWordsPerBlock),
                          static_cast<size_t>(slice_blocks * kWordsPerBlock)),
            scales.subspan(static_cast<size_t>(begin), static_cast<size_t>(slice_blocks)));
    };
    std::thread workers[kMaxQ8_0PackThreads];
    unsigned started = 0u;
    for (unsigned i = 0u; i < n_threads; ++i) {
        workers[i] = std::thread{worker, i};
        ++started;
    }
    for (unsigned i = 0u; i < started; ++i) { workers[i].join(); }
    for (unsigned i = 0u; i < started; ++i) {
        if (!worker_status[i].ok()) { return worker_status[i]; }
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

// ---------------------------------------------------------------------------
// Device upload
// ---------------------------------------------------------------------------
[[nodiscard]] Result<QwenDeviceWeights> QwenDeviceWeights::upload_refs(
    compute::Device &device, compute::Stream &stream,
    const GgufReader &reader, luisa::span<const QwenTensorRef> refs,
    const QwenWeightUploadOptions &options,
    QwenWeightUploadReport *report) {
    QwenDeviceWeights weights;
    // Declared AFTER weights: on any early failure return this guard is
    // destroyed FIRST and quiesces borrowed staging copies before the partial
    // device tensors are released. Successful uploads retain the caller-sync
    // contract and pay no extra full-stream wait here.
    struct FailureSync {
        compute::Stream &stream;
        bool completed{false};
        ~FailureSync() noexcept {
            if (!completed) { stream.synchronize(); }
        }
    } failure_sync{stream};
    QwenWeightUploadReport local_report;
    auto &rep = report != nullptr ? *report : local_report;
    rep = QwenWeightUploadReport{};
    rep.mmap_used = reader.is_mapped();
    const uint64_t chunk_bytes = clamp_chunk_bytes(options.chunk_bytes);
    // The reader is logically const for payload reads; the API takes a
    // non-const reader because FILE* positioning is internal state.
    auto &mutable_reader = const_cast<GgufReader &>(reader);
    // P3-3: the staging buffers live OUTSIDE the tensor loop. A 16 MiB chunk owns
    // multi-MiB vectors, and the previous per-tensor/per-chunk allocation churned
    // hundreds of megabytes through the host allocator for no reason. Sizing below
    // is `resize` on demand, so a small tensor still allocates only what it needs.
    luisa::vector<std::byte> raw_buf;      // FILE* payload staging (mapped: unused)
    luisa::vector<uint16_t> decode_buf;    // BF16 -> FP32 decode staging
    luisa::vector<uint32_t> word_buf;      // packed words of one chunk
    luisa::vector<float> scale_buf;        // packed scales of one chunk
    luisa::vector<float> f32_buf;          // dense FP32 staging / FP8 row decode
    luisa::vector<uint8_t> code_buf;       // FP8 row codes of one chunk
    luisa::vector<uint32_t> quad_buf;      // FP8 quad staging of one row block
    constexpr bool kHostLittleEndian = std::endian::native == std::endian::little;

      for (const auto &ref : refs) {
          const auto &info = *ref.info;
          // OFFLINE merged input projection (opt_plan/03 section 3): a tensor that a
          // merged matrix covers is NOT uploaded at all. The merged payload holds the
          // same bytes (a merged row IS the source row), so the session's device
          // footprint stays the same instead of doubling, and every consumer keeps
          // binding its segment alias (see append_merged_projections).
          if (options.projection_pack != nullptr &&
              projection_pack_covers(*options.projection_pack->manifest, ref.role, ref.layer)) {
              rep.projection_pack_skipped_tensors++;
              continue;
          }
          auto storage = classify_weight_storage(info.name, info.type, info.dims, options.fp8, options.q8_0);
        if (!storage.ok()) { return Result<QwenDeviceWeights>::failure(std::move(storage.status)); }
        QwenDeviceTensor t;
        t.role = ref.role;
        t.layer = ref.layer;
        t.name = info.name;
        t.storage = *storage.value;
        t.dims = info.dims;
        t.element_count = info.element_count;

        if (t.storage == WeightStorage::f32_dense) {
            t.f32 = device.create_buffer<float>(static_cast<size_t>(info.element_count));
            if (!t.f32) {
                return Result<QwenDeviceWeights>::failure(StatusCode::out_of_memory,
                                                          "device buffer allocation failed", t.name);
            }
            t.f32.set_name(t.name.c_str());
            if (info.type != static_cast<uint32_t>(GgufTensorType::f32) &&
                info.type != static_cast<uint32_t>(GgufTensorType::bf16)) {
                return Result<QwenDeviceWeights>::failure(
                    StatusCode::unsupported,
                    "dense F32 upload requires an F32/BF16 source (Q8_0 needs explicit dequantization)",
                    t.name);
            }
            // P3-3 zero-copy: an F32 payload that is already float-aligned inside
            // the mapping is uploaded slice by slice STRAIGHT from the map -- no
            // staging vector, no payload copy at all.
            const auto mapped = reader.mapped_tensor_bytes(info);
            const bool zero_copy =
                info.type == static_cast<uint32_t>(GgufTensorType::f32) &&
                mapped.size() == info.element_count * 4u &&
                (reinterpret_cast<uintptr_t>(mapped.data()) % alignof(float)) == 0u;
            if (zero_copy) {
                const auto *src = reinterpret_cast<const float *>(mapped.data());
                const uint64_t chunk_elems = std::max<uint64_t>(1u, chunk_bytes / 4u);
                uint64_t done = 0;
                while (done < info.element_count) {
                    const uint64_t n = std::min<uint64_t>(chunk_elems, info.element_count - done);
                    stream << t.f32.view(static_cast<size_t>(done), static_cast<size_t>(n))
                                  .copy_from(luisa::span<const float>{src + done,
                                                                      static_cast<size_t>(n)});
                    done += n;
                }
                rep.zero_copy_tensors++;
            } else {
                f32_buf.resize(static_cast<size_t>(
                    std::max<uint64_t>(1u, chunk_bytes / 4u)));
                if (auto s = upload_f32_stream(stream, t.f32, mutable_reader, info,
                                               f32_buf, decode_buf);
                    !s.ok()) {
                    return Result<QwenDeviceWeights>::failure(std::move(s));
                }
            }
            rep.f32_count++;
            rep.device_bytes += info.element_count * 4u;
        } else if (t.storage == WeightStorage::bf16_packed) {
            // Raw copy of the GGUF BF16 payload into the uint32 pair ABI.
            const uint64_t words = (info.element_count + 1u) / 2u;
            t.packed = device.create_buffer<uint32_t>(static_cast<size_t>(words));
            if (!t.packed) {
                return Result<QwenDeviceWeights>::failure(StatusCode::out_of_memory,
                                                          "device buffer allocation failed", t.name);
            }
            t.packed.set_name(t.name.c_str());
            // P3-3 zero-copy: on a little-endian host the GGUF BF16 payload IS the
            // ABI word stream (two codes per word, low element first), so a mapped,
            // word-aligned, even-length payload uploads straight from the map.
            const auto mapped = reader.mapped_tensor_bytes(info);
            const bool zero_copy =
                kHostLittleEndian &&
                info.element_count % 2u == 0u &&
                mapped.size() == words * 4u &&
                (reinterpret_cast<uintptr_t>(mapped.data()) % alignof(uint32_t)) == 0u;
            if (zero_copy) {
                const auto *src = reinterpret_cast<const uint32_t *>(mapped.data());
                const uint64_t chunk_words = std::max<uint64_t>(1u, chunk_bytes / 4u);
                uint64_t word_off = 0;
                while (word_off < words) {
                    const uint64_t n = std::min<uint64_t>(chunk_words, words - word_off);
                    stream << t.packed.view(static_cast<size_t>(word_off), static_cast<size_t>(n))
                                  .copy_from(luisa::span<const uint32_t>{src + word_off,
                                                                         static_cast<size_t>(n)});
                    word_off += n;
                }
                rep.zero_copy_tensors++;
            } else {
                const uint64_t chunk_words = std::max<uint64_t>(1u, chunk_bytes / 4u);
                word_buf.resize(static_cast<size_t>(chunk_words));
                uint64_t done = 0;// elements
                while (done < info.element_count) {
                    const uint64_t n = std::min<uint64_t>(chunk_words * 2u,
                                                          info.element_count - done);
                    const uint64_t chunk_words_here = (n + 1u) / 2u;
                    // A mapped payload is packed straight out of the map; only a
                    // std::FILE* reader needs the raw staging copy.
                    luisa::span<const std::byte> raw;
                    if (!mapped.empty() && mapped.size() == info.element_count * 2u) {
                        raw = mapped.subspan(static_cast<size_t>(done * 2u),
                                             static_cast<size_t>(n * 2u));
                    } else {
                        raw_buf.resize(static_cast<size_t>(n * 2u));
                        if (auto s = mutable_reader.read_tensor_bytes_at(info, done * 2u, raw_buf);
                            !s.ok()) {
                            return Result<QwenDeviceWeights>::failure(std::move(s));
                        }
                        raw = luisa::span<const std::byte>{raw_buf.data(), raw_buf.size()};
                    }
                    if (auto s = pack_bf16_tensor(raw, n,
                                                  luisa::span<uint32_t>{word_buf.data(),
                                                                        static_cast<size_t>(chunk_words_here)});
                        !s.ok()) {
                        return Result<QwenDeviceWeights>::failure(std::move(s));
                    }
                    const uint64_t word_off = done / 2u;
                    stream << t.packed.view(static_cast<size_t>(word_off), static_cast<size_t>(chunk_words_here))
                                  .copy_from(luisa::span<const uint32_t>{word_buf.data(),
                                                                         static_cast<size_t>(chunk_words_here)});
                    done += n;
                }
            }
            rep.bf16_count++;
            rep.device_bytes += words * 4u;
        } else if (t.storage == WeightStorage::q8_0_packed) {
            // NATIVE Q8_0: the GGUF int8 block codes are copied verbatim into
            // the 4-codes-per-word ABI and each block's FP16 scale is widened
            // exactly to FP32. ZERO host re-quantization: the device words are
            // byte-identical to the checkpoint payload.
            if (info.dims.size() != 2u) {
                return Result<QwenDeviceWeights>::failure(
                    StatusCode::internal_error,
                    "q8_0 storage selected for a non-matrix tensor", t.name);
            }
            const uint64_t k = info.dims[0];
            const uint64_t n = info.dims[1];
            if (k == 0u || k % kQ8_0BlockSize != 0u) {
                return Result<QwenDeviceWeights>::failure(
                    StatusCode::unsupported,
                    "q8_0 upload requires K % 32 == 0 (whole blocks and whole 8-word groups)",
                    t.name);
            }
            const uint64_t words = info.element_count / 4u;
            const uint64_t groups_per_row = q8_0_group_count(k);
            uint64_t scale_count = 0;
            if (!checked_mul(groups_per_row, n, scale_count)) {
                return Result<QwenDeviceWeights>::failure(StatusCode::invalid_argument,
                                                          "q8_0 scale count overflow", t.name);
            }
            t.packed = device.create_buffer<uint32_t>(static_cast<size_t>(words));
            t.scales = device.create_buffer<float>(static_cast<size_t>(scale_count));
            if (!t.packed || !t.scales) {
                return Result<QwenDeviceWeights>::failure(StatusCode::out_of_memory,
                                                          "device buffer allocation failed", t.name);
            }
            t.packed.set_name(t.name.c_str());
            t.scales.set_name((t.name + ".scales").c_str());
            t.groups_per_row = groups_per_row;
            // Stream WHOLE blocks: chunk = min(blocks remaining, blocks that fit
            // the staging budget). A block is 34 bytes, so the chunk boundary is
            // always a block boundary and no block is ever split.
            const uint64_t blocks = info.element_count / kQ8_0BlockSize;
            const uint64_t blocks_per_chunk = std::max<uint64_t>(
                1u, chunk_bytes / kQ8_0BlockBytes);
            // P3-3: a mapped payload is packed straight out of the read-only map
            // (no raw staging copy at all); the packer itself runs on up to four
            // host threads for large chunks (see pack_q8_0_blocks_parallel).
            const auto mapped = reader.mapped_tensor_bytes(info);
            const bool mapped_source = !mapped.empty() &&
                                       mapped.size() == blocks * kQ8_0BlockBytes;
            const bool parallel = blocks_per_chunk >= kParallelQ8_0BlockThreshold;
            uint64_t block = 0;
            while (block < blocks) {
                const uint64_t chunk_blocks = std::min<uint64_t>(blocks_per_chunk, blocks - block);
                const uint64_t chunk_elems = chunk_blocks * kQ8_0BlockSize;
                luisa::span<const std::byte> raw_slice;
                if (mapped_source) {
                    raw_slice = mapped.subspan(static_cast<size_t>(block * kQ8_0BlockBytes),
                                               static_cast<size_t>(chunk_blocks * kQ8_0BlockBytes));
                } else {
                    raw_buf.resize(static_cast<size_t>(chunk_blocks * kQ8_0BlockBytes));
                    if (auto s = mutable_reader.read_tensor_bytes_at(
                            info, block * kQ8_0BlockBytes, raw_buf);
                        !s.ok()) {
                        return Result<QwenDeviceWeights>::failure(std::move(s));
                    }
                    raw_slice = luisa::span<const std::byte>{raw_buf.data(), raw_buf.size()};
                }
                word_buf.resize(static_cast<size_t>(chunk_elems / 4u));
                scale_buf.resize(static_cast<size_t>(chunk_blocks));
                const auto word_slice = luisa::span<uint32_t>{word_buf.data(), word_buf.size()};
                const auto scale_slice = luisa::span<float>{scale_buf.data(), scale_buf.size()};
                if (auto s = parallel ? pack_q8_0_blocks_parallel(raw_slice, chunk_blocks,
                                                                  word_slice, scale_slice)
                                      : pack_q8_0_blocks(raw_slice, chunk_elems,
                                                         word_slice, scale_slice);
                    !s.ok()) {
                    return Result<QwenDeviceWeights>::failure(std::move(s));
                }
                const uint64_t word_off = (block * kQ8_0BlockSize) / 4u;
                stream << t.packed.view(static_cast<size_t>(word_off),
                                        static_cast<size_t>(word_buf.size()))
                              .copy_from(luisa::span<const uint32_t>{word_buf.data(),
                                                                     word_buf.size()});
                stream << t.scales.view(static_cast<size_t>(block),
                                        static_cast<size_t>(scale_buf.size()))
                              .copy_from(luisa::span<const float>{scale_buf.data(),
                                                                  scale_buf.size()});
                block += chunk_blocks;
            }
            if (mapped_source) { rep.zero_copy_tensors++; }
            rep.q8_0_count++;
            rep.device_bytes += words * 4u + scale_count * 4u;
        } else {
            // FP8 E4M3: quantize from the BF16/F32 source at load time.
            // Matrices only: dims [K, N].
            if (info.dims.size() != 2u) {
                return Result<QwenDeviceWeights>::failure(
                    StatusCode::internal_error,
                    "fp8 storage selected for a non-matrix tensor", t.name);
            }
            const uint64_t k = info.dims[0];
            const uint64_t n = info.dims[1];
            const uint64_t words = (info.element_count + 3u) / 4u;
            const uint64_t groups_per_row = fp8_group_count(k);
            uint64_t scale_count = 0;
            if (!checked_mul(groups_per_row, n, scale_count)) {
                return Result<QwenDeviceWeights>::failure(StatusCode::invalid_argument,
                                                          "fp8 scale count overflow", t.name);
            }
            t.packed = device.create_buffer<uint32_t>(static_cast<size_t>(words));
            t.scales = device.create_buffer<float>(static_cast<size_t>(scale_count));
            if (!t.packed || !t.scales) {
                return Result<QwenDeviceWeights>::failure(StatusCode::out_of_memory,
                                                          "device buffer allocation failed", t.name);
            }
            t.packed.set_name(t.name.c_str());
            t.scales.set_name((t.name + ".scales").c_str());
            t.groups_per_row = groups_per_row;
            // Stream row-blocks: decode a bounded set of rows to FP32,
            // quantize, upload packed words + scales. Rows are processed in
            // order so the global quad stream stays deterministic. A mapped
            // payload is decoded STRAIGHT out of the read-only map (P3-3): no raw
            // staging copy, and an F32 source that is float-aligned is used in
            // place instead of being copied into the staging vector.
            const uint64_t rows_per_chunk = std::max<uint64_t>(1u, chunk_bytes / (4u * std::max<uint64_t>(k, 1u)));
            const auto mapped = reader.mapped_tensor_bytes(info);
            const uint64_t mapped_bytes_per_element =
                info.type == static_cast<uint32_t>(GgufTensorType::f32) ? 4u : 2u;
            const bool mapped_source = !mapped.empty() &&
                                       mapped.size() == info.element_count * mapped_bytes_per_element;
            auto &packed_staging = quad_buf;
            bool fp8_zero_copy = false;// payload consumed straight out of the map
            uint64_t row = 0;
            while (row < n) {
                const uint64_t rows = std::min<uint64_t>(rows_per_chunk, n - row);
                const uint64_t elems = rows * k;
                const uint64_t elem_off = row * k;
                luisa::span<const float> row_values;
                if (info.type == static_cast<uint32_t>(GgufTensorType::f32) && mapped_source &&
                    (reinterpret_cast<uintptr_t>(mapped.data()) % alignof(float)) == 0u) {
                    // In-place view of the mapped FP32 payload (no copy at all).
                    row_values = luisa::span<const float>{
                        reinterpret_cast<const float *>(mapped.data()) + elem_off,
                        static_cast<size_t>(elems)};
                    fp8_zero_copy = true;
                } else {
                    f32_buf.resize(static_cast<size_t>(elems));
                    if (info.type == static_cast<uint32_t>(GgufTensorType::f32)) {
                        if (mapped_source) {
                            std::memcpy(f32_buf.data(), mapped.data() + elem_off * 4u,
                                        static_cast<size_t>(elems * 4u));
                        } else if (auto s = mutable_reader.read_tensor_bytes_at(
                                       info, elem_off * 4u,
                                       luisa::span<std::byte>{reinterpret_cast<std::byte *>(f32_buf.data()),
                                                              static_cast<size_t>(elems * 4u)});
                                   !s.ok()) {
                            return Result<QwenDeviceWeights>::failure(std::move(s));
                        }
                    } else {
                        // BF16 source: decode the codes STRAIGHT out of the map when it
                        // is 2-byte aligned (the common case), else stage them first.
                        const bool direct = mapped_source &&
                                            (reinterpret_cast<uintptr_t>(mapped.data()) % alignof(uint16_t)) == 0u;
                        f32_buf.resize(static_cast<size_t>(elems));
                        if (direct) {
                            const auto *codes = reinterpret_cast<const uint16_t *>(mapped.data()) + elem_off;
                            for (uint64_t i = 0; i < elems; ++i) {
                                f32_buf[static_cast<size_t>(i)] = bf16_to_f32(codes[i]);
                            }
                        } else {
                            decode_buf.resize(static_cast<size_t>(elems));
                            if (auto s = mutable_reader.read_tensor_bytes_at(
                                    info, elem_off * 2u,
                                    luisa::span<std::byte>{reinterpret_cast<std::byte *>(decode_buf.data()),
                                                           static_cast<size_t>(elems * 2u)});
                                !s.ok()) {
                                return Result<QwenDeviceWeights>::failure(std::move(s));
                            }
                            for (uint64_t i = 0; i < elems; ++i) {
                                f32_buf[static_cast<size_t>(i)] = bf16_to_f32(decode_buf[static_cast<size_t>(i)]);
                            }
                        }
                        fp8_zero_copy = mapped_source;
                    }
                    row_values = luisa::span<const float>{f32_buf.data(), static_cast<size_t>(elems)};
                }
                // Quantize row by row into packed uint32 quads + FP32 scales.
                // Each row starts on a quad boundary when K % 4 == 0 (all Qwen3.5
                // matrices), so disjoint row ranges can be quantized and packed in
                // parallel with bit-identical results.
                const uint64_t global_begin = row * k;
                const uint64_t global_end = global_begin + elems;
                const uint64_t word_begin = global_begin / 4u;
                const uint64_t word_end = (global_end + 3u) / 4u;
                if (global_begin % 4u != 0u) {
                    return Result<QwenDeviceWeights>::failure(
                        StatusCode::unsupported,
                        "fp8 streaming requires K % 4 == 0 (row quad alignment)", t.name);
                }
                scale_buf.resize(static_cast<size_t>(rows * groups_per_row));
                packed_staging.assign(static_cast<size_t>(word_end - word_begin), 0u);
                constexpr unsigned kMaxFp8Threads = 8u;
                const unsigned hw = std::thread::hardware_concurrency();
                const unsigned n_threads = (rows >= 32u && (k % 4u) == 0u)
                                               ? std::min<unsigned>(kMaxFp8Threads, std::max<unsigned>(1u, hw))
                                               : 1u;
                if (n_threads > 1u) {
                    const uint64_t words_per_row = k / 4u;
                    Status worker_status[kMaxFp8Threads];
                    auto worker = [&](unsigned index) {
                        const uint64_t r_begin = rows * index / n_threads;
                        const uint64_t r_end = rows * (index + 1u) / n_threads;
                        luisa::vector<uint8_t> row_codes(static_cast<size_t>(k));
                        for (uint64_t r = r_begin; r < r_end; ++r) {
                            auto s = quantize_fp8_row(
                                row_values.subspan(static_cast<size_t>(r * k), static_cast<size_t>(k)),
                                luisa::span<uint8_t>{row_codes.data(), static_cast<size_t>(k)},
                                luisa::span<float>{scale_buf.data() + r * groups_per_row,
                                                   static_cast<size_t>(groups_per_row)});
                            if (!s.ok()) {
                                worker_status[index] = std::move(s);
                                return;
                            }
                            uint32_t *dst_words = packed_staging.data() + r * words_per_row;
                            for (uint64_t w = 0; w < words_per_row; ++w) {
                                const uint64_t base = w * 4u;
                                dst_words[w] = static_cast<uint32_t>(row_codes[base]) |
                                               (static_cast<uint32_t>(row_codes[base + 1u]) << 8u) |
                                               (static_cast<uint32_t>(row_codes[base + 2u]) << 16u) |
                                               (static_cast<uint32_t>(row_codes[base + 3u]) << 24u);
                            }
                        }
                        worker_status[index] = Status::success();
                    };
                    std::thread workers[kMaxFp8Threads];
                    for (unsigned i = 0u; i < n_threads; ++i) { workers[i] = std::thread{worker, i}; }
                    for (unsigned i = 0u; i < n_threads; ++i) { workers[i].join(); }
                    for (unsigned i = 0u; i < n_threads; ++i) {
                        if (!worker_status[i].ok()) {
                            return Result<QwenDeviceWeights>::failure(std::move(worker_status[i]));
                        }
                    }
                } else {
                    code_buf.resize(static_cast<size_t>(elems));
                    for (uint64_t r = 0; r < rows; ++r) {
                        if (auto s = quantize_fp8_row(
                                row_values.subspan(static_cast<size_t>(r * k), static_cast<size_t>(k)),
                                luisa::span<uint8_t>{code_buf.data() + r * k, static_cast<size_t>(k)},
                                luisa::span<float>{scale_buf.data() + r * groups_per_row,
                                                   static_cast<size_t>(groups_per_row)});
                            !s.ok()) {
                            return Result<QwenDeviceWeights>::failure(std::move(s));
                        }
                    }
                    for (uint64_t i = 0; i < elems; ++i) {
                        const uint64_t global = global_begin + i;
                        packed_staging[static_cast<size_t>(global / 4u - word_begin)] |=
                            static_cast<uint32_t>(code_buf[static_cast<size_t>(i)]) << (8u * (global % 4u));
                    }
                }
                stream << t.packed.view(static_cast<size_t>(word_begin),
                                        static_cast<size_t>(word_end - word_begin))
                              .copy_from(luisa::span<const uint32_t>{packed_staging.data(),
                                                                     packed_staging.size()});
                stream << t.scales.view(static_cast<size_t>(row * groups_per_row),
                                        static_cast<size_t>(rows * groups_per_row))
                              .copy_from(luisa::span<const float>{scale_buf.data(),
                                                                  scale_buf.size()});
                row += rows;
            }
            if (fp8_zero_copy) { rep.zero_copy_tensors++; }
            rep.fp8_count++;
            rep.device_bytes += words * 4u + scale_count * 4u;
            rep.diagnostics.emplace_back(Diagnostic{
                DiagnosticSeverity::info, "fp8_quantized",
                "matrix quantized from " + luisa::string{gguf_tensor_type_name(info.type)} +
                    " to FP8 E4M3 at load time (per-row groups of 64, FP32 scales): " + t.name});
        }
          rep.tensor_count++;
          weights._tensors.emplace_back(std::move(t));
      }
      // OFFLINE merged input projections: append the merged matrices and their
      // per-segment aliases AFTER the ordinary tensors, so `find()` returns the
      // alias for every replaced role and the merged parent stays reachable through
      // merged_parent_of(). Nothing was appended on a failure.
      if (options.projection_pack != nullptr) {
          const auto &pack = *options.projection_pack;
          if (auto s = append_merged_projections(device, stream, pack.dir, *pack.manifest,
                                                weights._tensors, chunk_bytes, &rep);
              !s.ok()) {
              return Result<QwenDeviceWeights>::failure(std::move(s));
          }
          rep.projection_pack_format = luisa::string{weight_storage_name(pack.manifest->storage)};
          weights._projection_pack_source = pack.manifest->source_name;
          weights._projection_pack_format = rep.projection_pack_format;
          rep.diagnostics.emplace_back(Diagnostic{
              DiagnosticSeverity::info, "projection_pack",
              luisa::format("offline merged input projections: {} matrices, {} segment aliases "
                            "(sub-views, no duplicated bytes), {} source tensors skipped, "
                            "format {}",
                            rep.projection_pack_matrices, rep.projection_pack_segments,
                            rep.projection_pack_skipped_tensors, rep.projection_pack_format)});
      }
      failure_sync.completed = true;
    if (rep.q8_0_count != 0u) {
        rep.diagnostics.emplace_back(Diagnostic{
            DiagnosticSeverity::info, "q8_0_native",
            luisa::format("Q8_0 matrices uploaded as the checkpoint's own int8 block codes "
                          "(byte copy) with exact FP16->FP32 scale widening: {} matrices, "
                          "zero re-quantization",
                          rep.q8_0_count)});
    }
    return Result<QwenDeviceWeights>::success(std::move(weights));
}

  [[nodiscard]] Result<QwenDeviceWeights> QwenDeviceWeights::upload(
      compute::Device &device, compute::Stream &stream, const GgufReader &reader,
      const Qwen35Model &model, const QwenWeightUploadOptions &options,
      QwenWeightUploadReport *report) {
      // OFFLINE merged input projections (opt_plan/03 section 3 + D5). Every gate
      // that can be decided from the model + manifest is decided HERE, before a
      // single byte is uploaded: the pack must describe exactly the canonical
      // inventory of THIS model and must have been built in the format this upload
      // produces. A pack of the wrong format/geometry is a recoverable failure, never
      // a silent re-interpretation.
      if (options.projection_pack != nullptr) {
          using R = Result<QwenDeviceWeights>;
          const auto &pack = *options.projection_pack;
          if (pack.manifest == nullptr) {
                              return R::failure(StatusCode::invalid_argument,
                                  "projection pack pointer is set but its manifest is null");
          }
          auto inventory = qwen35_merged_projection_inventory(model);
          if (!inventory.ok()) { return R::failure(std::move(inventory.status)); }
          if (auto s = validate_projection_pack_manifest(*pack.manifest, *inventory.value); !s.ok()) {
              return R::failure(std::move(s));
          }
          const auto want = options.q8_0 ? WeightStorage::q8_0_packed
                            : options.fp8 ? WeightStorage::fp8_packed
                                          : WeightStorage::bf16_packed;
          if (pack.manifest->storage != want) {
              return R::failure(Status::error(
                  StatusCode::invalid_argument,
                  "the projection pack was built in a different weight format than this "
                  "variant uploads (refusing to re-quantize a merged matrix)",
                  luisa::string{weight_storage_name(pack.manifest->storage)} + " vs " +
                      luisa::string{weight_storage_name(want)}));
          }
      }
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
      // The draft block is never merged (the merged projection inventory covers the
      // 32 trunk layers), so the NextN upload must NOT consume the pack: it would
      // otherwise append a second copy of every merged matrix.
      auto draft_options = options;
      draft_options.projection_pack = nullptr;
      return upload_refs(device, stream, reader, luisa::span<const QwenTensorRef>{refs}, draft_options, report);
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
          // A merged MATRIX is never the answer to a role lookup: its segments keep
          // the roles and their aliases are what consumers bind. The parent is
          // reachable through merged_parent_of()/merged_matrices().
          if (t.merge_kind != QwenMergeKind::none) { continue; }
          if (t.role == role && t.layer == layer) { return &t; }
      }
      return nullptr;
  }

  [[nodiscard]] const QwenDeviceTensor *QwenDeviceWeights::merged_parent_of(
      const QwenDeviceTensor &t) const noexcept {
      if (t.merge_parent_index >= _tensors.size()) { return nullptr; }
      const auto &parent = _tensors[static_cast<size_t>(t.merge_parent_index)];
      return &parent;
  }

  [[nodiscard]] luisa::vector<const QwenDeviceTensor *> QwenDeviceWeights::merged_matrices() const noexcept {
      luisa::vector<const QwenDeviceTensor *> out;
      for (const auto &t : _tensors) {
          if (t.merge_kind != QwenMergeKind::none) { out.emplace_back(&t); }
      }
      return out;
  }

  }// namespace luisa::qwen
