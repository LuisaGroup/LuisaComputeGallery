// Qwen3.5-4B shared engine layer -- optional GDeflate sidecar (`.dsgk`).
// See qwen/ds_sidecar.h for the container layout.

#include "qwen/ds_sidecar.h"

#include <algorithm>
#include <cstring>
#include <cstdio>

#include <luisa/backends/ext/dstorage_ext.hpp>
#include <luisa/core/logging.h>
#include <luisa/runtime/device.h>

namespace luisa::qwen {

namespace {

constexpr uint32_t kHeaderBytes = 4u + 4u + 4u + 8u + 4u + 4u;// magic..reserved
constexpr uint32_t kTensorEntryBytes = 4u + 8u + 8u + 4u;
constexpr uint32_t kChunkEntryBytes = 8u + 4u + 8u + 4u;

struct Cursor {
    const std::byte *data{nullptr};
    uint64_t size{0};
    uint64_t pos{0};
    [[nodiscard]] bool remaining(uint64_t bytes) const noexcept {
        return pos <= size && bytes <= size - pos;
    }
    template<typename T>
    [[nodiscard]] bool read(T &out) noexcept {
        if (!remaining(sizeof(T))) { return false; }
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }
    [[nodiscard]] bool read_bytes(void *out, uint64_t bytes) noexcept {
        if (!remaining(bytes)) { return false; }
        std::memcpy(out, data + pos, static_cast<size_t>(bytes));
        pos += bytes;
        return true;
    }
};

template<typename T>
void append(std::byte *dst, uint64_t &offset, const T &value) noexcept {
    std::memcpy(dst + offset, &value, sizeof(T));
    offset += sizeof(T);
}

[[nodiscard]] Status read_whole_file(const luisa::filesystem::path &path,
                                     QwenStagingBlob &out) noexcept {
    std::FILE *file = nullptr;
#ifdef _WIN32
    file = _wfopen(path.c_str(), L"rb");
#else
    file = std::fopen(path.c_str(), "rb");
#endif
    if (file == nullptr) {
        return Status::error(StatusCode::io_error, "cannot open the .dsgk sidecar",
                             luisa::string{path.string()});
    }
#ifdef _WIN32
    if (_fseeki64(file, 0, SEEK_END) != 0) {
#else
    if (std::fseek(file, 0, SEEK_END) != 0) {
#endif
        std::fclose(file);
        return Status::error(StatusCode::io_error, "cannot seek the .dsgk sidecar",
                             luisa::string{path.string()});
    }
#ifdef _WIN32
    const auto size = _ftelli64(file);
#else
    const auto size = std::ftell(file);
#endif
    if (size <= 0 || static_cast<uint64_t>(size) > kQwenDsgkMaxFileBytes) {
        std::fclose(file);
        return Status::error(StatusCode::invalid_argument, "implausible .dsgk size",
                             luisa::string{path.string()});
    }
#ifdef _WIN32
    if (_fseeki64(file, 0, SEEK_SET) != 0) {
#else
    if (std::fseek(file, 0, SEEK_SET) != 0) {
#endif
        std::fclose(file);
        return Status::error(StatusCode::io_error, "cannot rewind the .dsgk sidecar",
                             luisa::string{path.string()});
    }
    out.resize(static_cast<size_t>(size));
    const auto read = std::fread(out.data(), 1u, out.size(), file);
    std::fclose(file);
    if (read != out.size()) {
        return Status::error(StatusCode::io_error, "short read on the .dsgk sidecar",
                             luisa::string{path.string()});
    }
    return Status::success();
}

}// namespace

luisa::filesystem::path qwen_ds_sidecar_path(const luisa::filesystem::path &gguf_path) noexcept {
    auto path = gguf_path;
    path.replace_extension(".dsgk");
    return path;
}

Result<QwenDsSidecar> QwenDsSidecar::open(const luisa::filesystem::path &path) {
    using R = Result<QwenDsSidecar>;
    QwenDsSidecar sidecar;
    if (auto s = read_whole_file(path, sidecar._bytes); !s.ok()) {
        return R::failure(std::move(s));
    }
    const auto *bytes = sidecar._bytes.data();
    const auto total = sidecar._bytes.size();
    if (total < kHeaderBytes) {
        return R::failure(StatusCode::invalid_argument, "truncated .dsgk header",
                          luisa::string{path.string()});
    }
    Cursor cur{bytes, total, 0u};
    char magic[4]{};
    if (!cur.read_bytes(magic, 4u) || std::memcmp(magic, "DSGK", 4u) != 0) {
        return R::failure(StatusCode::invalid_argument, "not a .dsgk container (bad magic)",
                          luisa::string{path.string()});
    }
    uint32_t version = 0, codec = 0, tensor_count = 0, reserved = 0;
    uint64_t uncompressed_total = 0;
    if (!cur.read(version) || !cur.read(codec) || !cur.read(uncompressed_total) ||
        !cur.read(tensor_count) || !cur.read(reserved)) {
        return R::failure(StatusCode::invalid_argument, "truncated .dsgk header",
                          luisa::string{path.string()});
    }
    if (version != kQwenDsgkVersion) {
        return R::failure(StatusCode::unsupported, "unsupported .dsgk version",
                          luisa::string{path.string()});
    }
    if (codec != kQwenDsgkCodecGDeflate) {
        return R::failure(StatusCode::unsupported, "unsupported .dsgk codec",
                          luisa::string{path.string()});
    }
    if (tensor_count == 0u || tensor_count > kGgufMaxTensorCount) {
        return R::failure(StatusCode::invalid_argument, ".dsgk tensor count out of range",
                          luisa::string{path.string()});
    }
    sidecar._codec = codec;
    sidecar._uncompressed_total = uncompressed_total;

    // ---- tensor table -----------------------------------------------------
    sidecar._entries.reserve(tensor_count);
    luisa::vector<uint32_t> chunk_counts;
    chunk_counts.reserve(tensor_count);
    uint64_t total_chunks = 0u;
    for (uint32_t i = 0; i < tensor_count; ++i) {
        QwenDsSidecarEntry entry;
        if (!cur.read(entry.ordinal) || !cur.read(entry.gguf_offset) ||
            !cur.read(entry.uncompressed_bytes) || !cur.read(chunk_counts.emplace_back())) {
            return R::failure(StatusCode::invalid_argument, "truncated .dsgk tensor table",
                              luisa::string{path.string()});
        }
        if (chunk_counts.back() == 0u ||
            chunk_counts.back() > (1u << 24u)) {
            return R::failure(StatusCode::invalid_argument, ".dsgk chunk count out of range",
                              luisa::string{path.string()});
        }
        total_chunks += chunk_counts.back();
        sidecar._entries.emplace_back(std::move(entry));
    }
    // ---- chunk table ------------------------------------------------------
    if (!cur.remaining(total_chunks * kChunkEntryBytes)) {
        return R::failure(StatusCode::invalid_argument, "truncated .dsgk chunk table",
                          luisa::string{path.string()});
    }
    const auto payload_start = cur.pos + total_chunks * kChunkEntryBytes;
    if (payload_start > total) {
        return R::failure(StatusCode::invalid_argument, ".dsgk payload offset out of range",
                          luisa::string{path.string()});
    }
    for (uint32_t i = 0; i < tensor_count; ++i) {
        auto &entry = sidecar._entries[i];
        entry.chunks.reserve(chunk_counts[i]);
        uint64_t tiled = 0u;
        for (uint32_t c = 0; c < chunk_counts[i]; ++c) {
            QwenDsSidecarChunk chunk;
            if (!cur.read(chunk.dst_offset) || !cur.read(chunk.uncompressed_bytes) ||
                !cur.read(chunk.compressed_offset) || !cur.read(chunk.compressed_bytes)) {
                return R::failure(StatusCode::invalid_argument, "truncated .dsgk chunk entry",
                                  luisa::string{path.string()});
            }
            if (chunk.uncompressed_bytes == 0u || chunk.compressed_bytes == 0u) {
                return R::failure(StatusCode::invalid_argument, "empty .dsgk chunk",
                                  luisa::string{path.string()});
            }
            // The chunk table must tile the destination exactly, in order.
            if (chunk.dst_offset != tiled) {
                return R::failure(StatusCode::invalid_argument,
                                  ".dsgk chunk table does not tile the tensor",
                                  luisa::string{path.string()});
            }
            tiled += chunk.uncompressed_bytes;
            // Compressed bytes must live inside the payload region.
            if (chunk.compressed_offset < payload_start ||
                chunk.compressed_bytes > total - chunk.compressed_offset) {
                return R::failure(StatusCode::invalid_argument,
                                  ".dsgk compressed range out of bounds",
                                  luisa::string{path.string()});
            }
            entry.chunks.emplace_back(chunk);
        }
        if (tiled != entry.uncompressed_bytes) {
            return R::failure(StatusCode::invalid_argument,
                              ".dsgk chunk table size mismatch", luisa::string{path.string()});
        }
    }
    sidecar._payload_total = total - payload_start;
    return R::success(std::move(sidecar));
}

Status QwenDsSidecar::validate_against(const GgufReader &reader,
                                       luisa::span<const QwenTensorRef> refs) const {
    if (_entries.empty()) {
        return Status::error(StatusCode::invalid_argument, "the .dsgk sidecar is not open");
    }
    // One entry per uploadable tensor, in GGUF order, and each entry must describe
    // the tensor the loader is about to move.
    uint64_t total = 0u;
    for (const auto &entry : _entries) {
        if (entry.ordinal >= reader.tensors().size()) {
            return Status::error(StatusCode::invalid_argument,
                                 ".dsgk ordinal is outside the GGUF tensor table", "dsgk");
        }
        const auto &info = reader.tensors()[entry.ordinal];
        if (info.data_offset != entry.gguf_offset ||
            info.data_size != entry.uncompressed_bytes) {
            return Status::error(StatusCode::invalid_argument,
                                 ".dsgk entry does not match the GGUF tensor (stale sidecar)",
                                 luisa::string{info.name});
        }
        total += entry.uncompressed_bytes;
    }
    for (const auto &ref : refs) {
        if (ref.info == nullptr) { continue; }
        const auto ordinal = static_cast<uint32_t>(ref.info - reader.tensors().data());
        const auto it = std::find_if(_entries.begin(), _entries.end(),
                                     [ordinal](const QwenDsSidecarEntry &e) {
                                         return e.ordinal == ordinal;
                                     });
        // Not every tensor is compressed (converted payloads are not); an entry
        // that exists must match, a missing one simply means "raw read".
        if (it != _entries.end() && it->gguf_offset != ref.info->data_offset) {
            return Status::error(StatusCode::invalid_argument,
                                 ".dsgk entry does not match the uploaded tensor",
                                 luisa::string{ref.info->name});
        }
    }
    static_cast<void>(total);
    return Status::success();
}

Status qwen_write_ds_sidecar(const luisa::filesystem::path &out, const GgufReader &reader,
                             luisa::span<const QwenTensorRef> refs,
                             QwenDsCompressor &compressor,
                             const QwenDsSidecarWriteOptions &options,
                             uint64_t *payload_out) {
    auto &mutable_reader = const_cast<GgufReader &>(reader);
    const auto chunk_bytes = std::max<uint64_t>(options.chunk_bytes, 1ull << 20u);

    // ---- plan every tensor that the uploader moves with Path A ------------
    struct Planned {
        uint32_t ordinal{0};
        uint64_t gguf_offset{0};
        uint64_t bytes{0};
        luisa::vector<QwenDsSidecarChunk> chunks;
    };
    luisa::vector<Planned> planned;
    luisa::vector<std::byte> source;
    luisa::vector<std::byte> compressed;
    uint64_t uncompressed_total = 0u;
    uint64_t payload_total = 0u;
    for (const auto &ref : refs) {
        if (ref.info == nullptr) { continue; }
        const auto &info = *ref.info;
        const auto storage = classify_weight_storage(info.name, info.type, info.dims, false);
        if (!storage.ok()) { return storage.status; }
        // Only the raw-layout tensors: BF16-packed payloads and F32-stored ones.
        const bool raw_dense = *storage.value == WeightStorage::f32_dense &&
                               info.type == static_cast<uint32_t>(GgufTensorType::f32);
        const bool raw_packed = *storage.value == WeightStorage::bf16_packed;
        if (!raw_dense && !raw_packed) { continue; }
        Planned plan;
        plan.ordinal = static_cast<uint32_t>(ref.info - reader.tensors().data());
        plan.gguf_offset = info.data_offset;
        plan.bytes = info.data_size;
        for (uint64_t offset = 0; offset < plan.bytes; offset += chunk_bytes) {
            const auto bytes = std::min(chunk_bytes, plan.bytes - offset);
            const auto bound = compressor.compress_bound(static_cast<size_t>(bytes));
            source.resize(static_cast<size_t>(bytes));
            if (auto s = mutable_reader.read_tensor_bytes_at(info, offset, luisa::span<std::byte>{source});
                !s.ok()) {
                return s;
            }
            compressed.resize(bound == 0u ? static_cast<size_t>(bytes) : bound);
            const auto written = compressor.compress(source.data(), static_cast<size_t>(bytes),
                                                     compressed.data(), compressed.size());
            if (written == 0u) {
                return Status::error(StatusCode::unsupported,
                                     "the codec failed to compress a .dsgk chunk", info.name);
            }
            QwenDsSidecarChunk chunk;
            chunk.dst_offset = offset;
            chunk.uncompressed_bytes = static_cast<uint32_t>(bytes);
            chunk.compressed_offset = 0u;// patched below
            chunk.compressed_bytes = static_cast<uint32_t>(written);
            plan.chunks.emplace_back(chunk);
            payload_total += written;
        }
        uncompressed_total += plan.bytes;
        planned.emplace_back(std::move(plan));
    }
    if (planned.empty()) {
        return Status::error(StatusCode::invalid_argument,
                             "no raw-layout tensor to pack into a .dsgk", "dsgk");
    }

    // ---- write header + tables + payload ---------------------------------
    uint64_t total_chunks = 0u;
    for (const auto &p : planned) { total_chunks += p.chunks.size(); }
    uint64_t header_bytes = kHeaderBytes;
    header_bytes += uint64_t{planned.size()} * kTensorEntryBytes;
    header_bytes += total_chunks * kChunkEntryBytes;
    const auto file_bytes = header_bytes + payload_total;
    QwenStagingBlob image;
    image.resize(static_cast<size_t>(file_bytes));
    uint64_t cursor = 0u;
    // header
    std::memcpy(image.data() + cursor, "DSGK", 4u);
    cursor += 4u;
    const uint32_t version = kQwenDsgkVersion;
    const uint32_t codec = kQwenDsgkCodecGDeflate;
    const uint32_t tensor_count = static_cast<uint32_t>(planned.size());
    const uint32_t reserved = 0u;
    append(image.data(), cursor, version);
    append(image.data(), cursor, codec);
    append(image.data(), cursor, uncompressed_total);
    append(image.data(), cursor, tensor_count);
    append(image.data(), cursor, reserved);
    // tensor table (chunk_count only; the chunk tables follow)
    for (const auto &p : planned) {
        const auto chunk_count = static_cast<uint32_t>(p.chunks.size());
        append(image.data(), cursor, p.ordinal);
        append(image.data(), cursor, p.gguf_offset);
        append(image.data(), cursor, p.bytes);
        append(image.data(), cursor, chunk_count);
    }
    // chunk table with the compressed offsets patched in
    uint64_t payload_offset = header_bytes;
    for (auto &p : planned) {
        for (auto &chunk : p.chunks) {
            chunk.compressed_offset = payload_offset;
            payload_offset += chunk.compressed_bytes;
        }
    }
    for (const auto &p : planned) {
        for (const auto &chunk : p.chunks) {
            append(image.data(), cursor, chunk.dst_offset);
            append(image.data(), cursor, chunk.uncompressed_bytes);
            append(image.data(), cursor, chunk.compressed_offset);
            append(image.data(), cursor, chunk.compressed_bytes);
        }
    }
    if (cursor != header_bytes) {
        return Status::error(StatusCode::internal_error,
                             ".dsgk header size mismatch", "dsgk");
    }
    // payload (compress again in the same order; the second pass keeps the peak
    // host footprint at one chunk instead of the whole container)
    for (const auto &p : planned) {
        const auto &info = reader.tensors()[p.ordinal];
        for (const auto &chunk : p.chunks) {
            source.resize(static_cast<size_t>(chunk.uncompressed_bytes));
            if (auto s = mutable_reader.read_tensor_bytes_at(info, chunk.dst_offset,
                                                             luisa::span<std::byte>{source});
                !s.ok()) {
                return s;
            }
            compressed.resize(static_cast<size_t>(chunk.compressed_bytes));
            const auto written = compressor.compress(source.data(), source.size(),
                                                     compressed.data(), compressed.size());
            if (written != chunk.compressed_bytes) {
                return Status::error(StatusCode::internal_error,
                                     "non-deterministic codec output while writing .dsgk",
                                     luisa::string{info.name});
            }
            std::memcpy(image.data() + chunk.compressed_offset, compressed.data(), written);
        }
    }
    std::FILE *file = nullptr;
#ifdef _WIN32
    file = _wfopen(out.c_str(), L"wb");
#else
    file = std::fopen(out.c_str(), "wb");
#endif
    if (file == nullptr) {
        return Status::error(StatusCode::io_error, "cannot create the .dsgk sidecar",
                             luisa::string{out.string()});
    }
    const auto written = std::fwrite(image.data(), 1u, image.size(), file);
    std::fclose(file);
    if (written != image.size()) {
        return Status::error(StatusCode::io_error, "short write on the .dsgk sidecar",
                             luisa::string{out.string()});
    }
    if (payload_out != nullptr) { *payload_out = payload_total; }
    LUISA_INFO("wrote .dsgk sidecar '{}': {} tensor(s), {} compressed bytes for "
               "{} uncompressed bytes ({}x)",
               out.string(), planned.size(), payload_total, uncompressed_total,
               uncompressed_total == 0u ? 0.0 :
                                          static_cast<double>(uncompressed_total) /
                                              static_cast<double>(payload_total));
    return Status::success();
}

namespace {

// Adapts the extension's stateful codec to the container writer.
class DStorageDsCompressor final : public QwenDsCompressor {
private:
    luisa::unique_ptr<compute::DStorageCompressor> _codec;

public:
    explicit DStorageDsCompressor(luisa::unique_ptr<compute::DStorageCompressor> codec) noexcept
        : _codec{std::move(codec)} {}
    [[nodiscard]] size_t compress_bound(size_t input_bytes) const noexcept override {
        return _codec->compress_bound(input_bytes);
    }
    [[nodiscard]] size_t compress(const void *src, size_t src_bytes,
                                  void *dst, size_t dst_capacity) noexcept override {
        return _codec->compress(src, src_bytes, dst, dst_capacity);
    }
};

}// namespace

void QwenDsCompressorDeleter::operator()(QwenDsCompressor *compressor) const noexcept {
    if (compressor == nullptr) { return; }
    luisa::delete_with_allocator(compressor);
}

Result<QwenDsCompressorPtr> qwen_make_dstorage_compressor(compute::Device &device,
                                                          uint32_t quality,
                                                          uint32_t threads) {
    using R = Result<QwenDsCompressorPtr>;
    if (!device) {
        return R::failure(StatusCode::invalid_argument,
                          "the .dsgk packer needs a device for the GDeflate codec", "dsgk");
    }
    auto *ext = device.extension<compute::DStorageExt>();
    if (ext == nullptr) {
        return R::failure(StatusCode::unsupported,
                          "the backend has no DStorageExt, so no GDeflate codec is available",
                          luisa::string{device.backend_name()});
    }
    if ((ext->query_capabilities().supported_compressions & (1u << 1u)) == 0u) {
        return R::failure(StatusCode::unsupported,
                          "the backend does not support GDeflate compression",
                          luisa::string{device.backend_name()});
    }
    const auto q = quality == 0u ? compute::DStorageCompressionQuality::Fastest :
                                 (quality == 1u ? compute::DStorageCompressionQuality::Default :
                                                  compute::DStorageCompressionQuality::Best);
    auto codec = ext->create_compressor(compute::DStorageCompression::GDeflate, q, threads);
    if (!codec) {
        return R::failure(StatusCode::unsupported,
                          "create_compressor(GDeflate) returned null",
                          luisa::string{device.backend_name()});
    }
    auto *adapter = luisa::new_with_allocator<DStorageDsCompressor>(std::move(codec));
    return R::success(QwenDsCompressorPtr{adapter});
}

}// namespace luisa::qwen
