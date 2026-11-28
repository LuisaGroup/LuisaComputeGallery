#include "train/checkpoint.h"

#include <yyjson.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace luisa::qwen::train {
namespace {

using JsonDoc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;
using MutJsonDoc = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;
struct WriterDeleter {
    void operator()(char *p) const noexcept { std::free(p); }
};
using WriterText = std::unique_ptr<char, WriterDeleter>;

[[nodiscard]] luisa::string path_text(const luisa::filesystem::path &path) {
    const auto text = path.string();
    return luisa::string{text.c_str(), text.size()};
}

[[nodiscard]] Status invalid(luisa::string message, luisa::string detail = {}) {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}

[[nodiscard]] Status io_error(luisa::string message, const luisa::filesystem::path &path) {
    return Status::error(StatusCode::io_error, std::move(message), path_text(path));
}

[[nodiscard]] Status unsupported(luisa::string message) {
    return Status::error(StatusCode::unsupported, std::move(message));
}

[[nodiscard]] std::FILE *open_file(const luisa::filesystem::path &path, bool write) noexcept {
#ifdef _WIN32
    return ::_wfopen(path.c_str(), write ? L"wb" : L"rb");
#else
    return std::fopen(path.c_str(), write ? "wb" : "rb");
#endif
}

class FileHandle {
public:
    FileHandle() noexcept = default;
    explicit FileHandle(std::FILE *file) noexcept : _file{file} {}
    ~FileHandle() noexcept { reset(); }
    FileHandle(const FileHandle &) = delete;
    FileHandle &operator=(const FileHandle &) = delete;
    FileHandle(FileHandle &&other) noexcept : _file{other._file} { other._file = nullptr; }
    FileHandle &operator=(FileHandle &&other) noexcept {
        if (this != &other) {
            reset();
            _file = other._file;
            other._file = nullptr;
        }
        return *this;
    }
    [[nodiscard]] std::FILE *get() const noexcept { return _file; }
    [[nodiscard]] explicit operator bool() const noexcept { return _file != nullptr; }
    void reset() noexcept {
        if (_file != nullptr) { std::fclose(_file); }
        _file = nullptr;
    }
    [[nodiscard]] Status close(const luisa::filesystem::path &path, bool flush) noexcept {
        if (_file == nullptr) { return Status::success(); }
        if (flush) {
            if (std::fflush(_file) != 0) {
                reset();
                return io_error("cannot flush checkpoint file", path);
            }
#ifdef _WIN32
            if (::_commit(::_fileno(_file)) != 0) {
                reset();
                return io_error("cannot commit checkpoint file to storage", path);
            }
#else
            if (::fsync(::fileno(_file)) != 0) {
                reset();
                return io_error("cannot fsync checkpoint file", path);
            }
#endif
        }
        if (std::fclose(_file) != 0) {
            _file = nullptr;
            return io_error("cannot close checkpoint file", path);
        }
        _file = nullptr;
        return Status::success();
    }

private:
    std::FILE *_file{nullptr};
};

[[nodiscard]] Status read_exact(std::FILE *file, luisa::span<std::byte> out,
                                const luisa::filesystem::path &path) {
    if (out.empty()) { return Status::success(); }
    const auto count = std::fread(out.data(), 1u, out.size(), file);
    if (count != out.size()) { return io_error("checkpoint file is truncated or unreadable", path); }
    return Status::success();
}

[[nodiscard]] Status seek_file(std::FILE *file, uint64_t offset,
                               const luisa::filesystem::path &path) {
    if (offset > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return invalid("checkpoint file offset exceeds int64");
    }
#ifdef _WIN32
    const int result = ::_fseeki64(file, static_cast<int64_t>(offset), SEEK_SET);
#else
    const int result = ::fseeko(file, static_cast<off_t>(offset), SEEK_SET);
#endif
    if (result != 0) { return io_error("cannot seek checkpoint file", path); }
    return Status::success();
}

[[nodiscard]] Status skip_file(std::FILE *file, uint64_t count,
                               const luisa::filesystem::path &path) {
    if (count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return invalid("checkpoint skip extent exceeds int64");
    }
#ifdef _WIN32
    const int result = ::_fseeki64(file, static_cast<int64_t>(count), SEEK_CUR);
#else
    const int result = ::fseeko(file, static_cast<off_t>(count), SEEK_CUR);
#endif
    if (result != 0) { return io_error("cannot seek checkpoint payload", path); }
    return Status::success();
}

template<size_t N>
[[nodiscard]] std::array<std::byte, N> encode_le(uint64_t value) noexcept {
    std::array<std::byte, N> bytes{};
    for (size_t i = 0u; i < N; ++i) {
        bytes[i] = static_cast<std::byte>((value >> (i * 8u)) & 0xffu);
    }
    return bytes;
}

[[nodiscard]] uint64_t decode_le(luisa::span<const std::byte> bytes) noexcept {
    uint64_t value = 0u;
    for (size_t i = 0u; i < bytes.size(); ++i) {
        value |= static_cast<uint64_t>(std::to_integer<uint8_t>(bytes[i])) << (i * 8u);
    }
    return value;
}

[[nodiscard]] luisa::string shard_filename(luisa::string_view prefix, uint32_t index,
                                           uint32_t count, luisa::string_view suffix) {
    char text[96];
    std::snprintf(text, sizeof(text), "%.*s%05u-of-%05u%.*s",
                  static_cast<int>(prefix.size()), prefix.data(), index + 1u, count,
                  static_cast<int>(suffix.size()), suffix.data());
    return luisa::string{text};
}

struct ShardInfo {
    luisa::string filename;
    luisa::string kind;
    uint64_t bytes{0u};
    uint64_t hash{kFnv1a64OffsetBasis};
};

class OutputFile {
public:
    OutputFile() noexcept = default;
    ~OutputFile() noexcept = default;
    OutputFile(const OutputFile &) = delete;
    OutputFile &operator=(const OutputFile &) = delete;

    [[nodiscard]] Status open(luisa::filesystem::path path) {
        _path = std::move(path);
        _file = FileHandle{open_file(_path, true)};
        if (!_file) { return io_error("cannot create checkpoint shard", _path); }
        _bytes = 0u;
        _hash = kFnv1a64OffsetBasis;
        return Status::success();
    }

    [[nodiscard]] Status write(luisa::span<const std::byte> bytes) {
        if (bytes.empty()) { return Status::success(); }
        if (std::fwrite(bytes.data(), 1u, bytes.size(), _file.get()) != bytes.size()) {
            return io_error("cannot write checkpoint shard", _path);
        }
        if (bytes.size() > UINT64_MAX - _bytes) { return invalid("checkpoint shard size overflows uint64"); }
        _bytes += bytes.size();
        _hash = fnv1a64_update(_hash, bytes);
        return Status::success();
    }

    [[nodiscard]] Status close(ShardInfo *info = nullptr) {
        if (auto status = _file.close(_path, true); !status.ok()) { return status; }
        if (info != nullptr) {
            info->filename = path_text(_path.filename());
            info->bytes = _bytes;
            info->hash = _hash;
        }
        return Status::success();
    }

private:
    luisa::filesystem::path _path;
    FileHandle _file;
    uint64_t _bytes{0u};
    uint64_t _hash{kFnv1a64OffsetBasis};
};

template<typename Writer>
[[nodiscard]] Status write_u8(Writer &writer, uint8_t value) {
    const std::array<std::byte, 1u> bytes{static_cast<std::byte>(value)};
    return writer.write(luisa::span<const std::byte>{bytes.data(), bytes.size()});
}

template<typename Writer>
[[nodiscard]] Status write_u32(Writer &writer, uint32_t value) {
    const auto bytes = encode_le<4u>(value);
    return writer.write(luisa::span<const std::byte>{bytes.data(), bytes.size()});
}

template<typename Writer>
[[nodiscard]] Status write_u64(Writer &writer, uint64_t value) {
    const auto bytes = encode_le<8u>(value);
    return writer.write(luisa::span<const std::byte>{bytes.data(), bytes.size()});
}

[[nodiscard]] Status write_bytes(OutputFile &writer, const void *data, size_t size) {
    return writer.write(luisa::span<const std::byte>{static_cast<const std::byte *>(data), size});
}

[[nodiscard]] luisa::string hash_text(uint64_t hash) {
    static constexpr char digits[] = "0123456789abcdef";
    luisa::string out(16u, '0');
    for (uint32_t i = 0u; i < 16u; ++i) {
        out[15u - i] = digits[(hash >> (i * 4u)) & 0xfu];
    }
    return out;
}

[[nodiscard]] bool parse_hash(luisa::string_view text, uint64_t &out) noexcept {
    if (text.size() != 16u) { return false; }
    uint64_t value = 0u;
    for (const char c : text) {
        uint32_t digit = 0u;
        if (c >= '0' && c <= '9') { digit = static_cast<uint32_t>(c - '0'); }
        else if (c >= 'a' && c <= 'f') { digit = static_cast<uint32_t>(c - 'a' + 10); }
        else if (c >= 'A' && c <= 'F') { digit = static_cast<uint32_t>(c - 'A' + 10); }
        else { return false; }
        value = (value << 4u) | digit;
    }
    out = value;
    return true;
}

[[nodiscard]] bool read_u64_json(yyjson_val *object, const char *key, uint64_t &out) noexcept {
    auto *value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_uint(value)) { return false; }
    out = yyjson_get_uint(value);
    return true;
}

[[nodiscard]] bool read_double_json(yyjson_val *object, const char *key, double &out) noexcept {
    auto *value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_num(value)) { return false; }
    out = yyjson_get_num(value);
    return std::isfinite(out);
}

[[nodiscard]] Status read_small_text(const luisa::filesystem::path &path,
                                     luisa::string &out, uint64_t max_bytes = 64ull * 1024ull * 1024ull) {
    std::error_code ec;
    const auto size = luisa::filesystem::file_size(path, ec);
    if (ec) { return io_error("cannot stat checkpoint metadata", path); }
    if (size == 0u || size > max_bytes || size > std::numeric_limits<size_t>::max()) {
        return invalid("checkpoint metadata size is invalid", path_text(path));
    }
    FileHandle file{open_file(path, false)};
    if (!file) { return io_error("cannot open checkpoint metadata", path); }
    out.resize(static_cast<size_t>(size));
    return read_exact(file.get(),
                      luisa::span<std::byte>{reinterpret_cast<std::byte *>(out.data()), out.size()}, path);
}

struct ModelPiece {
    size_t entry_index{0u};
    uint32_t vocab_shard{UINT32_MAX};
    luisa::string name;
    luisa::vector<uint64_t> dims;
    luisa::string dtype;
    uint64_t element_offset{0u};
    uint64_t element_count{0u};
    uint64_t data_offset{0u};
    uint64_t bytes{0u};
};
using ModelShardPlan = luisa::vector<ModelPiece>;

// Reserve metadata space inside (not in addition to) the 2 GiB file cap. The
// complete 4B inventory needs far less than 1 MiB per shard; the exact header
// length is checked again after serialization, so this can never silently
// produce an over-cap file even for a future larger inventory.
inline constexpr uint64_t kModelHeaderReserveBytes = 1024ull * 1024ull;
inline constexpr uint64_t kModelPayloadShardBytes = kCheckpointShardBytes - 8u - kModelHeaderReserveBytes;

[[nodiscard]] Status model_piece(const ParameterRegistry &registry, size_t entry_index,
                                 uint32_t vocab_shard, uint64_t element_offset,
                                 uint64_t element_count, luisa::span<const uint64_t> dims,
                                 ModelPiece &piece) {
    const auto &entry = registry.entries()[entry_index];
    piece.entry_index = entry_index;
    piece.vocab_shard = vocab_shard;
    piece.dims.assign(dims.begin(), dims.end());
    piece.element_offset = element_offset;
    piece.element_count = element_count;
    uint64_t element_bytes = 0u;
    if (entry.compute_w.storage == WeightStorage::f32_dense) {
        piece.dtype = "F32";
        element_bytes = 4u;
    } else if (entry.compute_w.storage == WeightStorage::bf16_packed) {
        piece.dtype = "BF16";
        element_bytes = 2u;
        if ((element_offset & 1u) != 0u) {
            return unsupported("BF16 checkpoint shards require even element offsets");
        }
    } else {
        return unsupported("checkpoint compute weights must be F32 or packed BF16");
    }
    if (!checked_mul(element_count, element_bytes, piece.bytes)) {
        return invalid("checkpoint tensor byte size overflows uint64", entry.name);
    }
    piece.name = entry.hf_name;
    if (vocab_shard != UINT32_MAX) {
        char suffix[32];
        std::snprintf(suffix, sizeof(suffix), ".shard%05u", vocab_shard);
        piece.name += suffix;
    }
    return Status::success();
}

[[nodiscard]] Status build_model_plan(const ParameterRegistry &registry,
                                      luisa::vector<ModelShardPlan> &shards) {
    shards.clear();
    shards.emplace_back();
    uint64_t payload_bytes = 0u;
    auto append = [&](ModelPiece piece) -> Status {
        if (piece.bytes > kModelPayloadShardBytes) {
            return invalid("one checkpoint tensor piece exceeds the 2 GiB shard bound", piece.name);
        }
        if (!shards.back().empty() && piece.bytes > kModelPayloadShardBytes - payload_bytes) {
            shards.emplace_back();
            payload_bytes = 0u;
        }
        piece.data_offset = payload_bytes;
        payload_bytes += piece.bytes;
        shards.back().emplace_back(std::move(piece));
        return Status::success();
    };
    const auto entries = registry.entries();
    for (size_t i = 0u; i < entries.size(); ++i) {
        const auto &entry = entries[i];
        if (registry.config().lora.enabled && !entry.is_lora_param) { continue; }
        const auto element_bytes = entry.compute_w.storage == WeightStorage::bf16_packed ? 2u : 4u;
        uint64_t total_bytes = 0u;
        if (!checked_mul(entry.element_count, element_bytes, total_bytes)) {
            return invalid("checkpoint tensor byte size overflows uint64", entry.name);
        }
        if (entry.role == QwenTensorRole::token_embd && total_bytes > kModelPayloadShardBytes) {
            if (entry.shards.empty()) { return invalid("oversized token_embd has no checkpoint shards"); }
            for (size_t s = 0u; s < entry.shards.size(); ++s) {
                const auto &shard = entry.shards[s];
                auto dims = entry.dims;
                if (dims.size() != 2u) { return invalid("token_embd checkpoint shape must be rank two"); }
                dims[1] = shard.spec.vocab_count;
                ModelPiece piece;
                if (auto status = model_piece(registry, i, static_cast<uint32_t>(s),
                                              shard.spec.elem_offset, shard.spec.elem_count,
                                              luisa::span<const uint64_t>{dims}, piece);
                    !status.ok()) { return status; }
                if (auto status = append(std::move(piece)); !status.ok()) { return status; }
            }
        } else {
            ModelPiece piece;
            if (auto status = model_piece(registry, i, UINT32_MAX, 0u, entry.element_count,
                                          luisa::span<const uint64_t>{entry.dims}, piece);
                !status.ok()) { return status; }
            if (auto status = append(std::move(piece)); !status.ok()) { return status; }
        }
    }
    if (shards.size() > UINT32_MAX) { return invalid("too many model checkpoint shards"); }
    return Status::success();
}

[[nodiscard]] Status make_safetensors_header(const ModelShardPlan &plan,
                                             luisa::string &header) {
    MutJsonDoc doc{yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free};
    if (!doc) { return Status::error(StatusCode::out_of_memory, "cannot allocate safetensors JSON document"); }
    auto *root = yyjson_mut_obj(doc.get());
    if (root == nullptr) { return Status::error(StatusCode::out_of_memory, "cannot allocate safetensors JSON root"); }
    yyjson_mut_doc_set_root(doc.get(), root);
    bool ok = true;
    for (const auto &piece : plan) {
        auto *tensor = yyjson_mut_obj(doc.get());
        auto *shape = yyjson_mut_arr(doc.get());
        auto *offsets = yyjson_mut_arr(doc.get());
        ok = ok && tensor != nullptr && shape != nullptr && offsets != nullptr;
        if (!ok) { break; }
        for (const auto dim : piece.dims) { ok = yyjson_mut_arr_add_uint(doc.get(), shape, dim) && ok; }
        ok = yyjson_mut_obj_add_strncpy(doc.get(), tensor, "dtype", piece.dtype.data(), piece.dtype.size()) && ok;
        ok = yyjson_mut_obj_add(tensor, yyjson_mut_strcpy(doc.get(), "shape"), shape) && ok;
        ok = yyjson_mut_arr_add_uint(doc.get(), offsets, piece.data_offset) && ok;
        uint64_t end = 0u;
        ok = ok && checked_add(piece.data_offset, piece.bytes, end);
        ok = yyjson_mut_arr_add_uint(doc.get(), offsets, end) && ok;
        ok = yyjson_mut_obj_add(tensor, yyjson_mut_strcpy(doc.get(), "data_offsets"), offsets) && ok;
        ok = yyjson_mut_obj_add(root,
                                yyjson_mut_strncpy(doc.get(), piece.name.data(), piece.name.size()), tensor) && ok;
        if (!ok) { break; }
    }
    if (!ok) { return Status::error(StatusCode::out_of_memory, "cannot construct safetensors JSON header"); }
    size_t length = 0u;
    WriterText text{yyjson_mut_write(doc.get(), YYJSON_WRITE_NOFLAG, &length)};
    if (!text) { return Status::error(StatusCode::out_of_memory, "cannot serialize safetensors JSON header"); }
    header.assign(text.get(), length);
    while ((header.size() & 7u) != 0u) { header.push_back(' '); }
    return Status::success();
}

template<typename T>
[[nodiscard]] luisa::span<const std::byte> raw_span(const luisa::vector<T> &values, size_t bytes) noexcept {
    return {reinterpret_cast<const std::byte *>(values.data()), bytes};
}

template<typename T>
[[nodiscard]] luisa::span<std::byte> raw_span(luisa::vector<T> &values, size_t bytes) noexcept {
    return {reinterpret_cast<std::byte *>(values.data()), bytes};
}

template<typename Writer, typename T>
[[nodiscard]] Status write_view(Writer &writer, compute::Stream &stream,
                                compute::BufferView<T> view, luisa::filesystem::path path) {
    constexpr uint64_t element_bytes = sizeof(T);
    const uint64_t chunk_elements = kCheckpointChunkBytes / element_bytes;
    luisa::vector<T> host;
    for (uint64_t offset = 0u; offset < view.size();) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(chunk_elements, view.size() - offset));
        host.resize(count);
        stream << view.subview(static_cast<size_t>(offset), count).copy_to(luisa::span<T>{host})
               << compute::synchronize();
        if (auto status = writer.write(raw_span(host, count * sizeof(T))); !status.ok()) { return status; }
        offset += count;
    }
    return Status::success();
}

[[nodiscard]] Status write_model_payload(OutputFile &writer, compute::Stream &stream,
                                         const ParameterRegistry &registry,
                                         const ModelPiece &piece,
                                         const luisa::filesystem::path &path) {
    const auto &entry = registry.entries()[piece.entry_index];
    if (entry.compute_w.storage == WeightStorage::f32_dense) {
        auto view = entry.compute_w.f32.subview(static_cast<size_t>(piece.element_offset),
                                                static_cast<size_t>(piece.element_count));
        return write_view(writer, stream, view, path);
    }
    const uint64_t word_offset = piece.element_offset / 2u;
    const uint64_t words = (piece.element_count + 1u) / 2u;
    uint64_t remaining_bytes = piece.bytes;
    luisa::vector<uint32_t> host;
    constexpr uint64_t chunk_words = kCheckpointChunkBytes / sizeof(uint32_t);
    for (uint64_t offset = 0u; offset < words;) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(chunk_words, words - offset));
        host.resize(count);
        stream << entry.compute_w.packed.subview(static_cast<size_t>(word_offset + offset), count)
                      .copy_to(luisa::span<uint32_t>{host})
               << compute::synchronize();
        const auto bytes = static_cast<size_t>(std::min<uint64_t>(remaining_bytes, count * sizeof(uint32_t)));
        if (auto status = writer.write(raw_span(host, bytes)); !status.ok()) { return status; }
        remaining_bytes -= bytes;
        offset += count;
    }
    return remaining_bytes == 0u ? Status::success() : invalid("BF16 checkpoint payload extent mismatch", entry.name);
}

[[nodiscard]] Status save_model_shards(compute::Stream &stream, const ParameterRegistry &registry,
                                       const luisa::filesystem::path &dir,
                                       const luisa::vector<ModelShardPlan> &plans,
                                       luisa::vector<ShardInfo> &infos) {
    infos.clear();
    const auto shard_count = static_cast<uint32_t>(plans.size());
    for (uint32_t index = 0u; index < shard_count; ++index) {
        const auto filename = shard_filename("model-", index, shard_count, ".safetensors");
        const auto path = dir / filename.c_str();
        luisa::string header;
        if (auto status = make_safetensors_header(plans[index], header); !status.ok()) { return status; }
        uint64_t payload_bytes = 0u;
        if (!plans[index].empty()) {
            const auto &last = plans[index].back();
            if (!checked_add(last.data_offset, last.bytes, payload_bytes) ||
                header.size() > kModelHeaderReserveBytes ||
                8u + header.size() + payload_bytes > kCheckpointShardBytes) {
                return invalid("safetensors header and payload exceed the 2 GiB shard bound", filename);
            }
        }
        OutputFile writer;
        if (auto status = writer.open(path); !status.ok()) { return status; }
        if (auto status = write_u64(writer, header.size()); !status.ok()) { return status; }
        if (auto status = write_bytes(writer, header.data(), header.size()); !status.ok()) { return status; }
        for (const auto &piece : plans[index]) {
            if (auto status = write_model_payload(writer, stream, registry, piece, path); !status.ok()) { return status; }
        }
        ShardInfo info;
        info.kind = "weights";
        if (auto status = writer.close(&info); !status.ok()) { return status; }
        info.filename = filename;
        infos.emplace_back(std::move(info));
    }
    return Status::success();
}

struct OptimRecordPlan {
    size_t entry_index{0u};
    uint32_t vocab_shard{UINT32_MAX};
    uint64_t master_bytes{0u};
    uint64_t m1_bytes{0u};
    uint64_t m2_bytes{0u};
    uint64_t m1_scale_bytes{0u};
    uint64_t m2_scale_bytes{0u};
    [[nodiscard]] uint64_t payload_bytes() const noexcept {
        return master_bytes + m1_bytes + m2_bytes + m1_scale_bytes + m2_scale_bytes;
    }
};

[[nodiscard]] OptimRecordPlan make_optim_record(const ParameterRegistry &registry,
                                                size_t entry_index, uint32_t vocab_shard) {
    const auto &entry = registry.entries()[entry_index];
    OptimRecordPlan plan;
    plan.entry_index = entry_index;
    plan.vocab_shard = vocab_shard;
    if (vocab_shard == UINT32_MAX) {
        plan.master_bytes = entry.master_f32.size() * sizeof(float);
        plan.m1_bytes = entry.opt_m1.size() * sizeof(float) + entry.opt_m1_u8.size() * sizeof(uint32_t);
        plan.m2_bytes = entry.opt_m2.size() * sizeof(float) + entry.opt_m2_u8.size() * sizeof(uint32_t);
        plan.m1_scale_bytes = entry.opt_m1_scales.size() * sizeof(float);
        plan.m2_scale_bytes = entry.opt_m2_scales.size() * sizeof(float);
    } else {
        const auto &shard = entry.shards[vocab_shard];
        plan.master_bytes = shard.master_f32.size() * sizeof(float);
        plan.m1_bytes = shard.opt_m1.size() * sizeof(float) + shard.opt_m1_u8.size() * sizeof(uint32_t);
        plan.m2_bytes = shard.opt_m2.size() * sizeof(float) + shard.opt_m2_u8.size() * sizeof(uint32_t);
        plan.m1_scale_bytes = shard.opt_m1_scales.size() * sizeof(float);
        plan.m2_scale_bytes = shard.opt_m2_scales.size() * sizeof(float);
    }
    return plan;
}

[[nodiscard]] Status build_optim_plan(const ParameterRegistry &registry,
                                      luisa::vector<OptimRecordPlan> &records,
                                      uint64_t &logical_bytes, uint32_t &shard_count) {
    records.clear();
    logical_bytes = 0u;
    for (size_t i = 0u; i < registry.entries().size(); ++i) {
        const auto &entry = registry.entries()[i];
        if (registry.config().lora.enabled && !entry.is_lora_param) { continue; }
        if (entry.role == QwenTensorRole::token_embd) {
            for (size_t s = 0u; s < entry.shards.size(); ++s) {
                if (s > UINT32_MAX) { return invalid("too many token_embd optimizer shards"); }
                records.emplace_back(make_optim_record(registry, i, static_cast<uint32_t>(s)));
            }
        } else {
            records.emplace_back(make_optim_record(registry, i, UINT32_MAX));
        }
    }
    if (records.empty() || records.size() > UINT32_MAX) { return invalid("checkpoint optimizer record count is invalid"); }
    for (const auto &record : records) {
        const auto &entry = registry.entries()[record.entry_index];
        uint64_t header_bytes = 0u;
        if (!checked_add(4u + 4u + 1u + 6u * 8u, entry.name.size(), header_bytes) ||
            !checked_add(header_bytes, record.payload_bytes(), header_bytes) ||
            !checked_add(logical_bytes, header_bytes, logical_bytes)) {
            return invalid("checkpoint optimizer stream size overflows uint64");
        }
    }
    constexpr uint64_t header_file_bytes = 8u + 4u + 4u + 4u;
    const uint64_t payload_cap = kCheckpointShardBytes - header_file_bytes;
    const uint64_t count = (logical_bytes + payload_cap - 1u) / payload_cap;
    if (count == 0u || count > UINT32_MAX) { return invalid("checkpoint optimizer shard count is invalid"); }
    shard_count = static_cast<uint32_t>(count);
    return Status::success();
}

class OptimShardWriter {
public:
    [[nodiscard]] Status open(const luisa::filesystem::path &dir, OptimizerKind kind,
                              uint32_t record_count, uint32_t shard_count,
                              uint64_t logical_bytes) {
        _dir = &dir;
        _kind = kind;
        _record_count = record_count;
        _shard_count = shard_count;
        _logical_remaining = logical_bytes;
        return _open_next();
    }

    [[nodiscard]] Status write(luisa::span<const std::byte> bytes) {
        size_t offset = 0u;
        while (offset < bytes.size()) {
            if (_payload_bytes == _payload_cap()) {
                if (auto status = _close_current(); !status.ok()) { return status; }
                if (auto status = _open_next(); !status.ok()) { return status; }
            }
            const auto available = static_cast<size_t>(std::min<uint64_t>(_payload_cap() - _payload_bytes,
                                                                          bytes.size() - offset));
            if (auto status = _file.write(bytes.subspan(offset, available)); !status.ok()) { return status; }
            _payload_bytes += available;
            offset += available;
        }
        if (bytes.size() > _logical_remaining) { return invalid("optimizer checkpoint stream exceeds its planned size"); }
        _logical_remaining -= bytes.size();
        return Status::success();
    }

    [[nodiscard]] Status close(luisa::vector<ShardInfo> &infos) {
        if (_logical_remaining != 0u) { return invalid("optimizer checkpoint stream is shorter than planned"); }
        if (auto status = _close_current(); !status.ok()) { return status; }
        infos = std::move(_infos);
        return infos.size() == _shard_count ? Status::success() : invalid("optimizer checkpoint shard count mismatch");
    }

private:
    [[nodiscard]] static constexpr uint64_t _payload_cap() noexcept { return kCheckpointShardBytes - 20u; }
    [[nodiscard]] Status _open_next() {
        if (_next_index >= _shard_count) { return invalid("optimizer checkpoint exceeds planned shard count"); }
        const auto filename = shard_filename("optim-", _next_index, _shard_count, ".bin");
        ++_next_index;
        if (auto status = _file.open(*_dir / filename.c_str()); !status.ok()) { return status; }
        _payload_bytes = 0u;
        static constexpr std::array<std::byte, 8u> magic{
            std::byte{'Q'}, std::byte{'O'}, std::byte{'P'}, std::byte{'T'},
            std::byte{'0'}, std::byte{'0'}, std::byte{'0'}, std::byte{'1'}};
        if (auto status = _file.write(luisa::span<const std::byte>{magic.data(), magic.size()}); !status.ok()) { return status; }
        if (auto status = write_u32(_file, 1u); !status.ok()) { return status; }
        if (auto status = write_u32(_file, static_cast<uint32_t>(_kind)); !status.ok()) { return status; }
        if (auto status = write_u32(_file, _record_count); !status.ok()) { return status; }
        return Status::success();
    }
    [[nodiscard]] Status _close_current() {
        ShardInfo info;
        info.kind = "optim";
        if (auto status = _file.close(&info); !status.ok()) { return status; }
        _infos.emplace_back(std::move(info));
        return Status::success();
    }

    const luisa::filesystem::path *_dir{nullptr};
    OptimizerKind _kind{OptimizerKind::adamw};
    uint32_t _record_count{0u};
    uint32_t _shard_count{0u};
    uint32_t _next_index{0u};
    uint64_t _payload_bytes{0u};
    uint64_t _logical_remaining{0u};
    OutputFile _file;
    luisa::vector<ShardInfo> _infos;
};

[[nodiscard]] Status write_optim_header(OptimShardWriter &writer, const ParameterRegistry &registry,
                                        const OptimRecordPlan &record) {
    const auto &entry = registry.entries()[record.entry_index];
    if (entry.name.size() > UINT32_MAX) { return invalid("optimizer parameter name is too long"); }
    if (auto status = write_u32(writer, static_cast<uint32_t>(entry.name.size())); !status.ok()) { return status; }
    if (auto status = writer.write(luisa::span<const std::byte>{reinterpret_cast<const std::byte *>(entry.name.data()), entry.name.size()}); !status.ok()) { return status; }
    const uint32_t shard_index = record.vocab_shard == UINT32_MAX ? 0u : record.vocab_shard;
    if (auto status = write_u32(writer, shard_index); !status.ok()) { return status; }
    if (auto status = write_u8(writer, entry.requires_grad ? 1u : 0u); !status.ok()) { return status; }
    const uint64_t element_count = record.vocab_shard == UINT32_MAX
                                       ? entry.element_count
                                       : entry.shards[record.vocab_shard].spec.elem_count;
    const uint64_t fields[] = {element_count, record.master_bytes, record.m1_bytes,
                               record.m2_bytes, record.m1_scale_bytes, record.m2_scale_bytes};
    for (const auto value : fields) {
        if (auto status = write_u64(writer, value); !status.ok()) { return status; }
    }
    return Status::success();
}

[[nodiscard]] Status write_optim_payload(OptimShardWriter &writer, compute::Stream &stream,
                                         const ParameterRegistry &registry,
                                         const OptimRecordPlan &record) {
    const auto &entry = registry.entries()[record.entry_index];
    const auto write_states = [&](compute::BufferView<float> master,
                                  compute::BufferView<float> m1, compute::BufferView<float> m2,
                                  compute::BufferView<uint32_t> m1_u8, compute::BufferView<uint32_t> m2_u8,
                                  compute::BufferView<float> m1_scales, compute::BufferView<float> m2_scales) -> Status {
        if (auto status = write_view(writer, stream, master, {}); !status.ok()) { return status; }
        if (m1_u8.size() != 0u) {
            if (auto status = write_view(writer, stream, m1_u8, {}); !status.ok()) { return status; }
        } else if (auto status = write_view(writer, stream, m1, {}); !status.ok()) { return status; }
        if (m2_u8.size() != 0u) {
            if (auto status = write_view(writer, stream, m2_u8, {}); !status.ok()) { return status; }
        } else if (auto status = write_view(writer, stream, m2, {}); !status.ok()) { return status; }
        if (auto status = write_view(writer, stream, m1_scales, {}); !status.ok()) { return status; }
        return write_view(writer, stream, m2_scales, {});
    };
    if (record.vocab_shard == UINT32_MAX) {
        return write_states(entry.master_f32, entry.opt_m1, entry.opt_m2,
                            entry.opt_m1_u8, entry.opt_m2_u8,
                            entry.opt_m1_scales, entry.opt_m2_scales);
    }
    const auto &shard = entry.shards[record.vocab_shard];
    return write_states(shard.master_f32, shard.opt_m1, shard.opt_m2,
                        shard.opt_m1_u8, shard.opt_m2_u8,
                        shard.opt_m1_scales, shard.opt_m2_scales);
}

[[nodiscard]] Status save_optim_shards(compute::Stream &stream, const ParameterRegistry &registry,
                                       const luisa::filesystem::path &dir,
                                       const luisa::vector<OptimRecordPlan> &records,
                                       uint32_t shard_count, uint64_t logical_bytes,
                                       luisa::vector<ShardInfo> &infos) {
    OptimShardWriter writer;
    if (auto status = writer.open(dir, registry.config().optimizer_kind,
                                  static_cast<uint32_t>(records.size()), shard_count, logical_bytes);
        !status.ok()) { return status; }
    for (const auto &record : records) {
        if (auto status = write_optim_header(writer, registry, record); !status.ok()) { return status; }
        if (auto status = write_optim_payload(writer, stream, registry, record); !status.ok()) { return status; }
    }
    return writer.close(infos);
}

[[nodiscard]] Status add_geometry(yyjson_mut_doc *doc, yyjson_mut_val *root,
                                  const Qwen35Geometry &g) {
    auto *geometry = yyjson_mut_obj(doc);
    if (geometry == nullptr) { return Status::error(StatusCode::out_of_memory, "cannot allocate checkpoint geometry"); }
#define QWEN_CKPT_GEOMETRY_FIELD(field)                                                           \
    do {                                                                                          \
        if (!yyjson_mut_obj_add_real(doc, geometry, #field, static_cast<double>(g.field))) {       \
            return Status::error(StatusCode::out_of_memory, "cannot serialize checkpoint geometry"); \
        }                                                                                         \
    } while (false)
#define QWEN_CKPT_GEOMETRY_UINT(field)                                                            \
    do {                                                                                          \
        if (!yyjson_mut_obj_add_uint(doc, geometry, #field, g.field)) {                            \
            return Status::error(StatusCode::out_of_memory, "cannot serialize checkpoint geometry"); \
        }                                                                                         \
    } while (false)
    QWEN_CKPT_GEOMETRY_UINT(hidden);
    QWEN_CKPT_GEOMETRY_UINT(layers);
    QWEN_CKPT_GEOMETRY_UINT(ffn);
    QWEN_CKPT_GEOMETRY_UINT(vocab);
    QWEN_CKPT_GEOMETRY_UINT(q_heads);
    QWEN_CKPT_GEOMETRY_UINT(kv_heads);
    QWEN_CKPT_GEOMETRY_UINT(head_dim);
    QWEN_CKPT_GEOMETRY_UINT(q_proj_n);
    QWEN_CKPT_GEOMETRY_UINT(kv_proj_n);
    QWEN_CKPT_GEOMETRY_UINT(o_proj_k);
    QWEN_CKPT_GEOMETRY_UINT(rope_dims);
    QWEN_CKPT_GEOMETRY_FIELD(rope_theta);
    QWEN_CKPT_GEOMETRY_UINT(gdn_qk_heads);
    QWEN_CKPT_GEOMETRY_UINT(gdn_v_heads);
    QWEN_CKPT_GEOMETRY_UINT(gdn_head_dim);
    QWEN_CKPT_GEOMETRY_UINT(gdn_qkv_n);
    QWEN_CKPT_GEOMETRY_UINT(gdn_z_n);
    QWEN_CKPT_GEOMETRY_UINT(gdn_gate_n);
    QWEN_CKPT_GEOMETRY_UINT(gdn_out_k);
    QWEN_CKPT_GEOMETRY_UINT(conv_kernel);
    QWEN_CKPT_GEOMETRY_UINT(full_attention_interval);
    QWEN_CKPT_GEOMETRY_FIELD(rms_eps);
    QWEN_CKPT_GEOMETRY_UINT(context_length);
#undef QWEN_CKPT_GEOMETRY_UINT
#undef QWEN_CKPT_GEOMETRY_FIELD
    if (!yyjson_mut_obj_add(root, yyjson_mut_strcpy(doc, "geometry"), geometry)) {
        return Status::error(StatusCode::out_of_memory, "cannot append checkpoint geometry");
    }
    return Status::success();
}

[[nodiscard]] Status save_manifest(const luisa::filesystem::path &dir, const Trainer &trainer,
                                   uint64_t step, const DatasetCursor *cursor, float last_loss,
                                   const luisa::vector<ShardInfo> &model_infos,
                                   const luisa::vector<ShardInfo> &optim_infos) {
    if (!std::isfinite(last_loss)) { return invalid("checkpoint last_loss must be finite"); }
    auto config_json = trainer.config().to_json();
    if (!config_json.ok()) { return std::move(config_json.status); }
    JsonDoc config_doc{yyjson_read(config_json.value->data(), config_json.value->size(), YYJSON_READ_NOFLAG),
                       &yyjson_doc_free};
    if (!config_doc) { return invalid("internal TrainingConfig JSON cannot be parsed"); }
    MutJsonDoc doc{yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free};
    if (!doc) { return Status::error(StatusCode::out_of_memory, "cannot allocate checkpoint manifest"); }
    auto *root = yyjson_mut_obj(doc.get());
    if (root == nullptr) { return Status::error(StatusCode::out_of_memory, "cannot allocate checkpoint manifest root"); }
    yyjson_mut_doc_set_root(doc.get(), root);
    bool ok = yyjson_mut_obj_add_uint(doc.get(), root, "format_version", 1u) &&
              yyjson_mut_obj_add_uint(doc.get(), root, "step", step) &&
              yyjson_mut_obj_add_real(doc.get(), root, "last_loss", static_cast<double>(last_loss));
    if (!ok) { return Status::error(StatusCode::out_of_memory, "cannot serialize checkpoint scalars"); }
    if (auto status = add_geometry(doc.get(), root, trainer.geometry()); !status.ok()) { return status; }
    auto *config = yyjson_val_mut_copy(doc.get(), yyjson_doc_get_root(config_doc.get()));
    if (config == nullptr || !yyjson_mut_obj_add(root, yyjson_mut_strcpy(doc.get(), "config"), config)) {
        return Status::error(StatusCode::out_of_memory, "cannot copy TrainingConfig into checkpoint manifest");
    }
    DatasetCursor empty_cursor{};
    const auto &c = cursor == nullptr ? empty_cursor : *cursor;
    auto *cursor_object = yyjson_mut_obj(doc.get());
    if (cursor_object == nullptr ||
        !yyjson_mut_obj_add_uint(doc.get(), cursor_object, "epoch", c.epoch) ||
        !yyjson_mut_obj_add_uint(doc.get(), cursor_object, "doc_position", c.doc_position) ||
        !yyjson_mut_obj_add_uint(doc.get(), cursor_object, "batch_index", c.batch_index) ||
        !yyjson_mut_obj_add_uint(doc.get(), cursor_object, "rng_state", c.rng_state) ||
        !yyjson_mut_obj_add_uint(doc.get(), cursor_object, "token_offset", c.token_offset) ||
        !yyjson_mut_obj_add(root, yyjson_mut_strcpy(doc.get(), "dataset_cursor"), cursor_object)) {
        return Status::error(StatusCode::out_of_memory, "cannot serialize checkpoint dataset cursor");
    }
    auto *shards = yyjson_mut_arr(doc.get());
    if (shards == nullptr) { return Status::error(StatusCode::out_of_memory, "cannot allocate checkpoint shard list"); }
    const auto append_info = [&](const ShardInfo &info) -> bool {
        auto *object = yyjson_mut_obj(doc.get());
        const auto checksum = hash_text(info.hash);
        return object != nullptr &&
               yyjson_mut_obj_add_strncpy(doc.get(), object, "filename", info.filename.data(), info.filename.size()) &&
               yyjson_mut_obj_add_strncpy(doc.get(), object, "kind", info.kind.data(), info.kind.size()) &&
               yyjson_mut_obj_add_uint(doc.get(), object, "bytes", info.bytes) &&
               yyjson_mut_obj_add_strncpy(doc.get(), object, "fnv1a64", checksum.data(), checksum.size()) &&
               yyjson_mut_arr_append(shards, object);
    };
    for (const auto &info : model_infos) {
        if (!append_info(info)) { return Status::error(StatusCode::out_of_memory, "cannot serialize model shard record"); }
    }
    for (const auto &info : optim_infos) {
        if (!append_info(info)) { return Status::error(StatusCode::out_of_memory, "cannot serialize optimizer shard record"); }
    }
    if (!yyjson_mut_obj_add(root, yyjson_mut_strcpy(doc.get(), "shards"), shards)) {
        return Status::error(StatusCode::out_of_memory, "cannot append checkpoint shard list");
    }
    size_t length = 0u;
    WriterText text{yyjson_mut_write(doc.get(), YYJSON_WRITE_PRETTY, &length)};
    if (!text) { return Status::error(StatusCode::out_of_memory, "cannot serialize checkpoint manifest"); }
    const auto path = dir / "manifest.json";
    OutputFile writer;
    if (auto status = writer.open(path); !status.ok()) { return status; }
    if (auto status = write_bytes(writer, text.get(), length); !status.ok()) { return status; }
    return writer.close();
}

[[nodiscard]] Status remove_tree(const luisa::filesystem::path &path) {
    std::error_code ec;
    luisa::filesystem::remove_all(path, ec);
    if (ec) { return io_error("cannot remove stale checkpoint staging directory", path); }
    return Status::success();
}

[[nodiscard]] Status atomic_commit(const luisa::filesystem::path &dir,
                                   const luisa::filesystem::path &staging) {
    auto backup = dir;
    backup += ".bak";
    std::error_code ec;
    const bool exists = luisa::filesystem::exists(dir, ec);
    if (ec) { return io_error("cannot query checkpoint destination", dir); }
    luisa::filesystem::remove_all(backup, ec);
    if (ec) { return io_error("cannot remove stale checkpoint backup", backup); }
    if (exists) {
        luisa::filesystem::rename(dir, backup, ec);
        if (ec) { return io_error("cannot move previous checkpoint to backup", dir); }
        luisa::filesystem::rename(staging, dir, ec);
        if (ec) {
            std::error_code restore_ec;
            luisa::filesystem::rename(backup, dir, restore_ec);
            return io_error(restore_ec ? "cannot install checkpoint and cannot restore its backup"
                                       : "cannot install staged checkpoint; previous checkpoint restored",
                            dir);
        }
        luisa::filesystem::remove_all(backup, ec);
        if (ec) { return io_error("checkpoint committed but backup removal failed", backup); }
    } else {
        luisa::filesystem::rename(staging, dir, ec);
        if (ec) { return io_error("cannot rename staged checkpoint into place", dir); }
    }
    return Status::success();
}

struct ManifestData {
    uint64_t step{0u};
    float last_loss{0.0f};
    DatasetCursor cursor{};
    luisa::vector<ShardInfo> shards;
};

[[nodiscard]] Status verify_shard(const luisa::filesystem::path &dir, const ShardInfo &info) {
    if (info.filename.empty() || info.filename == "." || info.filename == ".." ||
        info.filename.find('/') != luisa::string::npos || info.filename.find('\\') != luisa::string::npos) {
        return invalid("checkpoint shard filename is not a plain relative filename", info.filename);
    }
    const auto path = dir / info.filename.c_str();
    std::error_code ec;
    const auto actual_size = luisa::filesystem::file_size(path, ec);
    if (ec) { return io_error("cannot stat checkpoint shard", path); }
    if (actual_size != info.bytes) { return invalid("checkpoint shard size does not match manifest", info.filename); }
    if (info.bytes > kCheckpointShardBytes) { return invalid("checkpoint shard exceeds the 2 GiB file bound", info.filename); }
    FileHandle file{open_file(path, false)};
    if (!file) { return io_error("cannot open checkpoint shard", path); }
    luisa::vector<std::byte> chunk(static_cast<size_t>(kCheckpointChunkBytes));
    uint64_t hash = kFnv1a64OffsetBasis;
    uint64_t remaining = info.bytes;
    while (remaining != 0u) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(remaining, chunk.size()));
        if (auto status = read_exact(file.get(), luisa::span<std::byte>{chunk.data(), count}, path); !status.ok()) { return status; }
        hash = fnv1a64_update(hash, luisa::span<const std::byte>{chunk.data(), count});
        remaining -= count;
    }
    if (hash != info.hash) { return invalid("checkpoint shard FNV-1a-64 checksum mismatch", info.filename); }
    return Status::success();
}

[[nodiscard]] Status parse_manifest(const luisa::filesystem::path &dir, const Trainer &trainer,
                                    ManifestData &manifest) {
    luisa::string text;
    if (auto status = read_small_text(dir / "manifest.json", text); !status.ok()) { return status; }
    JsonDoc doc{yyjson_read(text.data(), text.size(), YYJSON_READ_NOFLAG), &yyjson_doc_free};
    if (!doc) { return invalid("checkpoint manifest is malformed JSON"); }
    auto *root = yyjson_doc_get_root(doc.get());
    if (root == nullptr || !yyjson_is_obj(root)) { return invalid("checkpoint manifest root must be an object"); }
    uint64_t version = 0u;
    double loss = 0.0;
    if (!read_u64_json(root, "format_version", version) || version != 1u ||
        !read_u64_json(root, "step", manifest.step) ||
        !read_double_json(root, "last_loss", loss)) {
        return invalid("checkpoint manifest version, step, or last_loss is invalid");
    }
    manifest.last_loss = static_cast<float>(loss);
    auto *geometry = yyjson_obj_get(root, "geometry");
    if (geometry == nullptr || !yyjson_is_obj(geometry)) { return invalid("checkpoint manifest geometry is missing"); }
    Qwen35Geometry saved{};
#define QWEN_CKPT_READ_GEOMETRY_UINT(field)                                      \
    do {                                                                         \
        if (!read_u64_json(geometry, #field, saved.field)) {                      \
            return invalid("checkpoint geometry field is missing or invalid", #field); \
        }                                                                        \
    } while (false)
    QWEN_CKPT_READ_GEOMETRY_UINT(hidden);
    QWEN_CKPT_READ_GEOMETRY_UINT(layers);
    QWEN_CKPT_READ_GEOMETRY_UINT(ffn);
    QWEN_CKPT_READ_GEOMETRY_UINT(vocab);
    QWEN_CKPT_READ_GEOMETRY_UINT(q_heads);
    QWEN_CKPT_READ_GEOMETRY_UINT(kv_heads);
    QWEN_CKPT_READ_GEOMETRY_UINT(head_dim);
    QWEN_CKPT_READ_GEOMETRY_UINT(q_proj_n);
    QWEN_CKPT_READ_GEOMETRY_UINT(kv_proj_n);
    QWEN_CKPT_READ_GEOMETRY_UINT(o_proj_k);
    QWEN_CKPT_READ_GEOMETRY_UINT(rope_dims);
    if (!read_double_json(geometry, "rope_theta", saved.rope_theta)) { return invalid("checkpoint rope_theta is invalid"); }
    QWEN_CKPT_READ_GEOMETRY_UINT(gdn_qk_heads);
    QWEN_CKPT_READ_GEOMETRY_UINT(gdn_v_heads);
    QWEN_CKPT_READ_GEOMETRY_UINT(gdn_head_dim);
    QWEN_CKPT_READ_GEOMETRY_UINT(gdn_qkv_n);
    QWEN_CKPT_READ_GEOMETRY_UINT(gdn_z_n);
    QWEN_CKPT_READ_GEOMETRY_UINT(gdn_gate_n);
    QWEN_CKPT_READ_GEOMETRY_UINT(gdn_out_k);
    QWEN_CKPT_READ_GEOMETRY_UINT(conv_kernel);
    QWEN_CKPT_READ_GEOMETRY_UINT(full_attention_interval);
    if (!read_double_json(geometry, "rms_eps", saved.rms_eps)) { return invalid("checkpoint rms_eps is invalid"); }
    QWEN_CKPT_READ_GEOMETRY_UINT(context_length);
#undef QWEN_CKPT_READ_GEOMETRY_UINT
    const auto &g = trainer.geometry();
    const bool geometry_equal = saved.hidden == g.hidden && saved.layers == g.layers &&
                                saved.ffn == g.ffn && saved.vocab == g.vocab &&
                                saved.q_heads == g.q_heads && saved.kv_heads == g.kv_heads &&
                                saved.head_dim == g.head_dim && saved.q_proj_n == g.q_proj_n &&
                                saved.kv_proj_n == g.kv_proj_n && saved.o_proj_k == g.o_proj_k &&
                                saved.rope_dims == g.rope_dims && saved.rope_theta == g.rope_theta &&
                                saved.gdn_qk_heads == g.gdn_qk_heads && saved.gdn_v_heads == g.gdn_v_heads &&
                                saved.gdn_head_dim == g.gdn_head_dim && saved.gdn_qkv_n == g.gdn_qkv_n &&
                                saved.gdn_z_n == g.gdn_z_n && saved.gdn_gate_n == g.gdn_gate_n &&
                                saved.gdn_out_k == g.gdn_out_k && saved.conv_kernel == g.conv_kernel &&
                                saved.full_attention_interval == g.full_attention_interval &&
                                saved.rms_eps == g.rms_eps && saved.context_length == g.context_length;
    if (!geometry_equal) { return invalid("checkpoint geometry is incompatible with the live Trainer"); }
    auto *config_value = yyjson_obj_get(root, "config");
    if (config_value == nullptr || !yyjson_is_obj(config_value)) { return invalid("checkpoint TrainingConfig is missing"); }
    size_t config_length = 0u;
    WriterText config_text{yyjson_val_write(config_value, YYJSON_WRITE_NOFLAG, &config_length)};
    if (!config_text) { return Status::error(StatusCode::out_of_memory, "cannot serialize checkpoint TrainingConfig for validation"); }
    auto config = TrainingConfig::from_json(luisa::string_view{config_text.get(), config_length});
    if (!config.ok()) { return std::move(config.status); }
    const bool saved_8bit = config.value->optimizer_kind == OptimizerKind::adamw_8bit ||
                            (config.value->optimizer_kind == OptimizerKind::adamw && config.value->adamw.blockwise_8bit);
    const bool live_8bit = trainer.config().optimizer_kind == OptimizerKind::adamw_8bit ||
                           (trainer.config().optimizer_kind == OptimizerKind::adamw && trainer.config().adamw.blockwise_8bit);
    if (config.value->optimizer_kind != trainer.config().optimizer_kind || saved_8bit != live_8bit) {
        return invalid("checkpoint optimizer kind is incompatible with the live Trainer");
    }
    if (config.value->lora.enabled != trainer.config().lora.enabled ||
        (config.value->lora.enabled &&
         (config.value->lora.rank != trainer.config().lora.rank ||
          config.value->lora.alpha != trainer.config().lora.alpha ||
          config.value->lora.target_mask != trainer.config().lora.target_mask))) {
        return invalid("checkpoint LoRA configuration is incompatible with the live Trainer");
    }
    auto *cursor = yyjson_obj_get(root, "dataset_cursor");
    if (cursor == nullptr || !yyjson_is_obj(cursor) ||
        !read_u64_json(cursor, "epoch", manifest.cursor.epoch) ||
        !read_u64_json(cursor, "doc_position", manifest.cursor.doc_position) ||
        !read_u64_json(cursor, "batch_index", manifest.cursor.batch_index) ||
        !read_u64_json(cursor, "rng_state", manifest.cursor.rng_state) ||
        !read_u64_json(cursor, "token_offset", manifest.cursor.token_offset)) {
        return invalid("checkpoint dataset cursor is missing or invalid");
    }
    auto *shards = yyjson_obj_get(root, "shards");
    if (shards == nullptr || !yyjson_is_arr(shards) || yyjson_arr_size(shards) == 0u) {
        return invalid("checkpoint shard list is missing or empty");
    }
    manifest.shards.clear();
    yyjson_val *value = nullptr;
    yyjson_arr_iter iter = yyjson_arr_iter_with(shards);
    while ((value = yyjson_arr_iter_next(&iter)) != nullptr) {
        if (!yyjson_is_obj(value)) { return invalid("checkpoint shard record must be an object"); }
        auto *filename = yyjson_obj_get(value, "filename");
        auto *kind = yyjson_obj_get(value, "kind");
        auto *checksum = yyjson_obj_get(value, "fnv1a64");
        ShardInfo info;
        if (filename == nullptr || !yyjson_is_str(filename) || kind == nullptr || !yyjson_is_str(kind) ||
            checksum == nullptr || !yyjson_is_str(checksum) ||
            !read_u64_json(value, "bytes", info.bytes)) {
            return invalid("checkpoint shard record has invalid fields");
        }
        info.filename.assign(yyjson_get_str(filename), yyjson_get_len(filename));
        info.kind.assign(yyjson_get_str(kind), yyjson_get_len(kind));
        if ((info.kind != "weights" && info.kind != "optim") ||
            !parse_hash(luisa::string_view{yyjson_get_str(checksum), yyjson_get_len(checksum)}, info.hash)) {
            return invalid("checkpoint shard kind or checksum is invalid", info.filename);
        }
        for (const auto &prior : manifest.shards) {
            if (prior.filename == info.filename) { return invalid("duplicate checkpoint shard filename", info.filename); }
        }
        manifest.shards.emplace_back(std::move(info));
    }
    return Status::success();
}

[[nodiscard]] const ShardInfo *find_shard(const ManifestData &manifest, luisa::string_view filename,
                                          luisa::string_view kind) noexcept {
    for (const auto &info : manifest.shards) {
        if (info.filename == filename && info.kind == kind) { return &info; }
    }
    return nullptr;
}

[[nodiscard]] Status preflight_model(const luisa::filesystem::path &dir,
                                     const ParameterRegistry &registry,
                                     const luisa::vector<ModelShardPlan> &plans,
                                     const ManifestData &manifest,
                                     luisa::vector<uint64_t> &header_lengths) {
    header_lengths.clear();
    const auto count = static_cast<uint32_t>(plans.size());
    for (uint32_t index = 0u; index < count; ++index) {
        const auto filename = shard_filename("model-", index, count, ".safetensors");
        const auto *info = find_shard(manifest, filename, "weights");
        if (info == nullptr) { return invalid("checkpoint model shard is absent from manifest", filename); }
        const auto path = dir / filename.c_str();
        FileHandle file{open_file(path, false)};
        if (!file) { return io_error("cannot open model safetensors shard", path); }
        std::array<std::byte, 8u> length_bytes{};
        if (auto status = read_exact(file.get(), luisa::span<std::byte>{length_bytes.data(), length_bytes.size()}, path); !status.ok()) { return status; }
        const auto header_length = decode_le(luisa::span<const std::byte>{length_bytes.data(), length_bytes.size()});
        if (header_length == 0u || header_length > 64ull * 1024ull * 1024ull ||
            header_length > info->bytes - std::min<uint64_t>(info->bytes, 8u) ||
            8u + header_length > info->bytes || header_length > std::numeric_limits<size_t>::max()) {
            return invalid("safetensors header length is invalid", filename);
        }
        luisa::string header;
        header.resize(static_cast<size_t>(header_length));
        if (auto status = read_exact(file.get(), luisa::span<std::byte>{reinterpret_cast<std::byte *>(header.data()), header.size()}, path); !status.ok()) { return status; }
        JsonDoc doc{yyjson_read(header.data(), header.size(), YYJSON_READ_NOFLAG), &yyjson_doc_free};
        if (!doc) { return invalid("safetensors header is malformed JSON", filename); }
        auto *root = yyjson_doc_get_root(doc.get());
        if (root == nullptr || !yyjson_is_obj(root) || yyjson_obj_size(root) != plans[index].size()) {
            return invalid("safetensors tensor inventory does not match the Trainer", filename);
        }
        uint64_t expected_payload = 0u;
        for (const auto &piece : plans[index]) {
            auto *tensor = yyjson_obj_get(root, piece.name.c_str());
            auto *dtype = tensor == nullptr ? nullptr : yyjson_obj_get(tensor, "dtype");
            auto *shape = tensor == nullptr ? nullptr : yyjson_obj_get(tensor, "shape");
            auto *offsets = tensor == nullptr ? nullptr : yyjson_obj_get(tensor, "data_offsets");
            if (tensor == nullptr || !yyjson_is_obj(tensor) || dtype == nullptr || !yyjson_is_str(dtype) ||
                !yyjson_equals_strn(dtype, piece.dtype.data(), piece.dtype.size()) ||
                shape == nullptr || !yyjson_is_arr(shape) || yyjson_arr_size(shape) != piece.dims.size() ||
                offsets == nullptr || !yyjson_is_arr(offsets) || yyjson_arr_size(offsets) != 2u) {
                return invalid("safetensors tensor metadata is missing or invalid", piece.name);
            }
            for (size_t d = 0u; d < piece.dims.size(); ++d) {
                auto *dim = yyjson_arr_get(shape, d);
                if (dim == nullptr || !yyjson_is_uint(dim) || yyjson_get_uint(dim) != piece.dims[d]) {
                    return invalid("safetensors tensor shape mismatch", piece.name);
                }
            }
            auto *begin = yyjson_arr_get(offsets, 0u);
            auto *end = yyjson_arr_get(offsets, 1u);
            uint64_t piece_end = 0u;
            if (begin == nullptr || end == nullptr || !yyjson_is_uint(begin) || !yyjson_is_uint(end) ||
                yyjson_get_uint(begin) != piece.data_offset ||
                !checked_add(piece.data_offset, piece.bytes, piece_end) || yyjson_get_uint(end) != piece_end) {
                return invalid("safetensors data offsets mismatch", piece.name);
            }
            expected_payload = piece_end;
        }
        if (info->bytes - 8u - header_length != expected_payload) {
            return invalid("safetensors payload size does not match its metadata", filename);
        }
        header_lengths.emplace_back(header_length);
        static_cast<void>(registry);
    }
    return Status::success();
}

[[nodiscard]] Status read_model_f32(std::FILE *file, compute::Stream &stream,
                                    compute::BufferView<float> view,
                                    const luisa::filesystem::path &path) {
    luisa::vector<float> host;
    constexpr uint64_t chunk_elements = kCheckpointChunkBytes / sizeof(float);
    for (uint64_t offset = 0u; offset < view.size();) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(chunk_elements, view.size() - offset));
        host.resize(count);
        if (auto status = read_exact(file, raw_span(host, count * sizeof(float)), path); !status.ok()) { return status; }
        stream << view.subview(static_cast<size_t>(offset), count).copy_from(luisa::span<const float>{host})
               << compute::synchronize();
        offset += count;
    }
    return Status::success();
}

[[nodiscard]] Status read_model_piece(std::FILE *file, compute::Stream &stream,
                                      ParameterRegistry &registry, const ModelPiece &piece,
                                      const luisa::filesystem::path &path) {
    auto &entry = registry.entries()[piece.entry_index];
    if (entry.compute_w.storage == WeightStorage::f32_dense) {
        auto view = entry.compute_w.f32.subview(static_cast<size_t>(piece.element_offset),
                                                static_cast<size_t>(piece.element_count));
        return read_model_f32(file, stream, view, path);
    }
    const uint64_t word_offset = piece.element_offset / 2u;
    const uint64_t words = (piece.element_count + 1u) / 2u;
    uint64_t remaining_bytes = piece.bytes;
    luisa::vector<uint32_t> host;
    constexpr uint64_t chunk_words = kCheckpointChunkBytes / sizeof(uint32_t);
    for (uint64_t offset = 0u; offset < words;) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(chunk_words, words - offset));
        host.assign(count, 0u);
        const auto bytes = static_cast<size_t>(std::min<uint64_t>(remaining_bytes, count * sizeof(uint32_t)));
        if (auto status = read_exact(file, raw_span(host, bytes), path); !status.ok()) { return status; }
        stream << entry.compute_w.packed.subview(static_cast<size_t>(word_offset + offset), count)
                      .copy_from(luisa::span<const uint32_t>{host})
               << compute::synchronize();
        remaining_bytes -= bytes;
        offset += count;
    }
    return remaining_bytes == 0u ? Status::success() : invalid("BF16 checkpoint restore extent mismatch", entry.name);
}

[[nodiscard]] Status restore_model(const luisa::filesystem::path &dir, compute::Stream &stream,
                                   ParameterRegistry &registry,
                                   const luisa::vector<ModelShardPlan> &plans,
                                   const luisa::vector<uint64_t> &header_lengths) {
    const auto count = static_cast<uint32_t>(plans.size());
    for (uint32_t index = 0u; index < count; ++index) {
        const auto filename = shard_filename("model-", index, count, ".safetensors");
        const auto path = dir / filename.c_str();
        FileHandle file{open_file(path, false)};
        if (!file) { return io_error("cannot reopen model safetensors shard", path); }
        for (const auto &piece : plans[index]) {
            const uint64_t offset = 8u + header_lengths[index] + piece.data_offset;
            if (auto status = seek_file(file.get(), offset, path); !status.ok()) { return status; }
            if (auto status = read_model_piece(file.get(), stream, registry, piece, path); !status.ok()) { return status; }
        }
    }
    return Status::success();
}

class OptimLogicalReader {
public:
    [[nodiscard]] Status open(const luisa::filesystem::path &dir, const ManifestData &manifest,
                              OptimizerKind expected_kind, uint32_t record_count,
                              uint32_t shard_count, uint64_t logical_bytes) {
        _dir = &dir;
        _manifest = &manifest;
        _kind = expected_kind;
        _record_count = record_count;
        _shard_count = shard_count;
        _remaining = logical_bytes;
        _index = 0u;
        return _open_current();
    }

    [[nodiscard]] Status read(luisa::span<std::byte> out) {
        size_t offset = 0u;
        while (offset < out.size()) {
            if (_current_remaining == 0u) {
                _file.reset();
                ++_index;
                if (auto status = _open_current(); !status.ok()) { return status; }
            }
            const auto count = static_cast<size_t>(std::min<uint64_t>(_current_remaining, out.size() - offset));
            const auto path = *_dir / _current_filename.c_str();
            if (auto status = read_exact(_file.get(), out.subspan(offset, count), path); !status.ok()) { return status; }
            offset += count;
            _current_remaining -= count;
            _remaining -= count;
        }
        return Status::success();
    }

    [[nodiscard]] Status skip(uint64_t bytes) {
        if (bytes > _remaining) { return invalid("optimizer checkpoint payload skip exceeds logical stream"); }
        uint64_t left = bytes;
        while (left != 0u) {
            if (_current_remaining == 0u) {
                _file.reset();
                ++_index;
                if (auto status = _open_current(); !status.ok()) { return status; }
            }
            const auto count = std::min(left, _current_remaining);
            const auto path = *_dir / _current_filename.c_str();
            if (auto status = skip_file(_file.get(), count, path); !status.ok()) { return status; }
            left -= count;
            _current_remaining -= count;
            _remaining -= count;
        }
        return Status::success();
    }

    [[nodiscard]] Status read_u8(uint8_t &value) {
        std::array<std::byte, 1u> bytes{};
        if (auto status = read(luisa::span<std::byte>{bytes.data(), bytes.size()}); !status.ok()) { return status; }
        value = std::to_integer<uint8_t>(bytes[0]);
        return Status::success();
    }
    [[nodiscard]] Status read_u32(uint32_t &value) {
        std::array<std::byte, 4u> bytes{};
        if (auto status = read(luisa::span<std::byte>{bytes.data(), bytes.size()}); !status.ok()) { return status; }
        value = static_cast<uint32_t>(decode_le(luisa::span<const std::byte>{bytes.data(), bytes.size()}));
        return Status::success();
    }
    [[nodiscard]] Status read_u64(uint64_t &value) {
        std::array<std::byte, 8u> bytes{};
        if (auto status = read(luisa::span<std::byte>{bytes.data(), bytes.size()}); !status.ok()) { return status; }
        value = decode_le(luisa::span<const std::byte>{bytes.data(), bytes.size()});
        return Status::success();
    }
    [[nodiscard]] uint64_t remaining() const noexcept { return _remaining; }
    [[nodiscard]] uint64_t current_remaining() const noexcept { return _current_remaining; }

private:
    [[nodiscard]] Status _open_current() {
        if (_index >= _shard_count) {
            return _remaining == 0u ? Status::success() : invalid("optimizer checkpoint logical stream is truncated");
        }
        _current_filename = shard_filename("optim-", _index, _shard_count, ".bin");
        const auto *info = find_shard(*_manifest, _current_filename, "optim");
        if (info == nullptr || info->bytes < 20u) { return invalid("optimizer shard is absent or too short", _current_filename); }
        const auto path = *_dir / _current_filename.c_str();
        _file = FileHandle{open_file(path, false)};
        if (!_file) { return io_error("cannot open optimizer checkpoint shard", path); }
        std::array<std::byte, 20u> header{};
        if (auto status = read_exact(_file.get(), luisa::span<std::byte>{header.data(), header.size()}, path); !status.ok()) { return status; }
        static constexpr std::array<std::byte, 8u> magic{
            std::byte{'Q'}, std::byte{'O'}, std::byte{'P'}, std::byte{'T'},
            std::byte{'0'}, std::byte{'0'}, std::byte{'0'}, std::byte{'1'}};
        if (std::memcmp(header.data(), magic.data(), magic.size()) != 0 ||
            decode_le(luisa::span<const std::byte>{header.data() + 8u, 4u}) != 1u ||
            decode_le(luisa::span<const std::byte>{header.data() + 12u, 4u}) != static_cast<uint32_t>(_kind) ||
            decode_le(luisa::span<const std::byte>{header.data() + 16u, 4u}) != _record_count) {
            return invalid("optimizer checkpoint header or optimizer kind mismatch", _current_filename);
        }
        _current_remaining = info->bytes - 20u;
        return Status::success();
    }

    const luisa::filesystem::path *_dir{nullptr};
    const ManifestData *_manifest{nullptr};
    OptimizerKind _kind{OptimizerKind::adamw};
    uint32_t _record_count{0u};
    uint32_t _shard_count{0u};
    uint32_t _index{0u};
    uint64_t _remaining{0u};
    uint64_t _current_remaining{0u};
    luisa::string _current_filename;
    FileHandle _file;
};

[[nodiscard]] Status read_and_validate_optim_record(OptimLogicalReader &reader,
                                                    const ParameterRegistry &registry,
                                                    const OptimRecordPlan &record) {
    const auto &entry = registry.entries()[record.entry_index];
    uint32_t name_length = 0u;
    if (auto status = reader.read_u32(name_length); !status.ok()) { return status; }
    if (name_length != entry.name.size()) { return invalid("optimizer checkpoint parameter name length mismatch", entry.name); }
    luisa::string name(name_length, '\0');
    if (auto status = reader.read(luisa::span<std::byte>{reinterpret_cast<std::byte *>(name.data()), name.size()}); !status.ok()) { return status; }
    if (name != entry.name) { return invalid("optimizer checkpoint parameter name/order mismatch", entry.name); }
    uint32_t shard_index = 0u;
    uint8_t requires_grad = 0u;
    if (auto status = reader.read_u32(shard_index); !status.ok()) { return status; }
    if (auto status = reader.read_u8(requires_grad); !status.ok()) { return status; }
    const auto expected_shard = record.vocab_shard == UINT32_MAX ? 0u : record.vocab_shard;
    if (shard_index != expected_shard || requires_grad > 1u || (requires_grad != 0u) != entry.requires_grad) {
        return invalid("optimizer checkpoint shard index or requires_grad mismatch", entry.name);
    }
    const uint64_t expected[] = {
        record.vocab_shard == UINT32_MAX ? entry.element_count : entry.shards[record.vocab_shard].spec.elem_count,
        record.master_bytes, record.m1_bytes, record.m2_bytes,
        record.m1_scale_bytes, record.m2_scale_bytes};
    for (const auto expected_value : expected) {
        uint64_t actual = 0u;
        if (auto status = reader.read_u64(actual); !status.ok()) { return status; }
        if (actual != expected_value) { return invalid("optimizer checkpoint state extent mismatch", entry.name); }
    }
    return Status::success();
}

[[nodiscard]] Status preflight_optim(const luisa::filesystem::path &dir,
                                     const ParameterRegistry &registry,
                                     const luisa::vector<OptimRecordPlan> &records,
                                     const ManifestData &manifest, uint32_t shard_count,
                                     uint64_t logical_bytes) {
    OptimLogicalReader reader;
    if (auto status = reader.open(dir, manifest, registry.config().optimizer_kind,
                                  static_cast<uint32_t>(records.size()), shard_count, logical_bytes);
        !status.ok()) { return status; }
    for (const auto &record : records) {
        if (auto status = read_and_validate_optim_record(reader, registry, record); !status.ok()) { return status; }
        if (auto status = reader.skip(record.payload_bytes()); !status.ok()) { return status; }
    }
    if (reader.remaining() != 0u || reader.current_remaining() != 0u) {
        return invalid("optimizer checkpoint contains trailing or unreferenced bytes");
    }
    return Status::success();
}

template<typename T>
[[nodiscard]] Status read_optim_view(OptimLogicalReader &reader, compute::Stream &stream,
                                     compute::BufferView<T> view) {
    luisa::vector<T> host;
    constexpr uint64_t chunk_elements = kCheckpointChunkBytes / sizeof(T);
    for (uint64_t offset = 0u; offset < view.size();) {
        const auto count = static_cast<size_t>(std::min<uint64_t>(chunk_elements, view.size() - offset));
        host.resize(count);
        if (auto status = reader.read(raw_span(host, count * sizeof(T))); !status.ok()) { return status; }
        stream << view.subview(static_cast<size_t>(offset), count).copy_from(luisa::span<const T>{host})
               << compute::synchronize();
        offset += count;
    }
    return Status::success();
}

[[nodiscard]] Status restore_optim_payload(OptimLogicalReader &reader, compute::Stream &stream,
                                           ParameterRegistry &registry, const OptimRecordPlan &record) {
    auto &entry = registry.entries()[record.entry_index];
    const auto restore_states = [&](compute::BufferView<float> master,
                                    compute::BufferView<float> m1, compute::BufferView<float> m2,
                                    compute::BufferView<uint32_t> m1_u8, compute::BufferView<uint32_t> m2_u8,
                                    compute::BufferView<float> m1_scales, compute::BufferView<float> m2_scales) -> Status {
        if (auto status = read_optim_view(reader, stream, master); !status.ok()) { return status; }
        if (m1_u8.size() != 0u) {
            if (auto status = read_optim_view(reader, stream, m1_u8); !status.ok()) { return status; }
        } else if (auto status = read_optim_view(reader, stream, m1); !status.ok()) { return status; }
        if (m2_u8.size() != 0u) {
            if (auto status = read_optim_view(reader, stream, m2_u8); !status.ok()) { return status; }
        } else if (auto status = read_optim_view(reader, stream, m2); !status.ok()) { return status; }
        if (auto status = read_optim_view(reader, stream, m1_scales); !status.ok()) { return status; }
        return read_optim_view(reader, stream, m2_scales);
    };
    if (record.vocab_shard == UINT32_MAX) {
        return restore_states(entry.master_f32, entry.opt_m1, entry.opt_m2,
                              entry.opt_m1_u8, entry.opt_m2_u8,
                              entry.opt_m1_scales, entry.opt_m2_scales);
    }
    auto &shard = entry.shards[record.vocab_shard];
    return restore_states(shard.master_f32, shard.opt_m1, shard.opt_m2,
                          shard.opt_m1_u8, shard.opt_m2_u8,
                          shard.opt_m1_scales, shard.opt_m2_scales);
}

[[nodiscard]] Status restore_optim(const luisa::filesystem::path &dir, compute::Stream &stream,
                                   ParameterRegistry &registry,
                                   const luisa::vector<OptimRecordPlan> &records,
                                   const ManifestData &manifest, uint32_t shard_count,
                                   uint64_t logical_bytes) {
    OptimLogicalReader reader;
    if (auto status = reader.open(dir, manifest, registry.config().optimizer_kind,
                                  static_cast<uint32_t>(records.size()), shard_count, logical_bytes);
        !status.ok()) { return status; }
    for (const auto &record : records) {
        if (auto status = read_and_validate_optim_record(reader, registry, record); !status.ok()) { return status; }
        if (auto status = restore_optim_payload(reader, stream, registry, record); !status.ok()) { return status; }
    }
    return reader.remaining() == 0u && reader.current_remaining() == 0u
               ? Status::success()
               : invalid("optimizer restore left trailing bytes");
}

[[nodiscard]] Status validate_manifest_shard_inventory(const luisa::vector<ModelShardPlan> &model_plans,
                                                       uint32_t optim_shards,
                                                       const ManifestData &manifest) {
    if (manifest.shards.size() != model_plans.size() + optim_shards) {
        return invalid("checkpoint manifest shard count does not match the expected inventory");
    }
    const auto model_count = static_cast<uint32_t>(model_plans.size());
    for (uint32_t i = 0u; i < model_count; ++i) {
        if (find_shard(manifest, shard_filename("model-", i, model_count, ".safetensors"), "weights") == nullptr) {
            return invalid("checkpoint model shard inventory mismatch");
        }
    }
    for (uint32_t i = 0u; i < optim_shards; ++i) {
        if (find_shard(manifest, shard_filename("optim-", i, optim_shards, ".bin"), "optim") == nullptr) {
            return invalid("checkpoint optimizer shard inventory mismatch");
        }
    }
    return Status::success();
}

}// namespace

uint64_t fnv1a64_update(uint64_t hash, luisa::span<const std::byte> data) noexcept {
    for (const auto byte : data) {
        hash ^= static_cast<uint64_t>(std::to_integer<uint8_t>(byte));
        hash *= kFnv1a64Prime;
    }
    return hash;
}

Status save_checkpoint_stream(compute::Stream &stream, const Trainer &trainer,
                              const luisa::filesystem::path &dir, const DatasetCursor *cursor,
                              float last_loss) {
    if (dir.empty()) { return invalid("checkpoint directory must not be empty"); }
    if (!trainer.parameters().device_allocated()) { return invalid("cannot checkpoint an unallocated ParameterRegistry"); }
    stream << compute::synchronize();
    luisa::vector<ModelShardPlan> model_plans;
    if (auto status = build_model_plan(trainer.parameters(), model_plans); !status.ok()) { return status; }
    luisa::vector<OptimRecordPlan> optim_records;
    uint64_t optim_logical_bytes = 0u;
    uint32_t optim_shard_count = 0u;
    if (auto status = build_optim_plan(trainer.parameters(), optim_records,
                                       optim_logical_bytes, optim_shard_count);
        !status.ok()) { return status; }
    auto staging = dir;
    staging += ".tmp";
    if (auto status = remove_tree(staging); !status.ok()) { return status; }
    std::error_code ec;
    luisa::filesystem::create_directories(staging, ec);
    if (ec) { return io_error("cannot create checkpoint staging directory", staging); }

    luisa::vector<ShardInfo> model_infos;
    luisa::vector<ShardInfo> optim_infos;
    Status status = save_model_shards(stream, trainer.parameters(), staging, model_plans, model_infos);
    if (status.ok()) {
        status = save_optim_shards(stream, trainer.parameters(), staging, optim_records,
                                   optim_shard_count, optim_logical_bytes, optim_infos);
    }
    if (status.ok()) {
        status = save_manifest(staging, trainer, trainer.global_step(), cursor, last_loss,
                               model_infos, optim_infos);
    }
    if (!status.ok()) {
        std::error_code cleanup_ec;
        luisa::filesystem::remove_all(staging, cleanup_ec);
        return status;
    }
    return atomic_commit(dir, staging);
}

Status load_checkpoint_stream(compute::Stream &stream, Trainer &trainer,
                              const luisa::filesystem::path &dir, DatasetCursor *cursor_out,
                              float *last_loss_out) {
    if (dir.empty()) { return invalid("checkpoint directory must not be empty"); }
    if (!trainer.parameters().device_allocated()) { return invalid("cannot load into an unallocated ParameterRegistry"); }
    ManifestData manifest;
    if (auto status = parse_manifest(dir, trainer, manifest); !status.ok()) { return status; }
    // This loop deliberately precedes every device synchronization, download,
    // upload, optimizer reset and scheduler mutation. A corrupt checkpoint is
    // therefore observationally inert with respect to live training state.
    for (const auto &info : manifest.shards) {
        if (auto status = verify_shard(dir, info); !status.ok()) { return status; }
    }
    luisa::vector<ModelShardPlan> model_plans;
    if (auto status = build_model_plan(trainer.parameters(), model_plans); !status.ok()) { return status; }
    luisa::vector<OptimRecordPlan> optim_records;
    uint64_t optim_logical_bytes = 0u;
    uint32_t optim_shard_count = 0u;
    if (auto status = build_optim_plan(trainer.parameters(), optim_records,
                                       optim_logical_bytes, optim_shard_count);
        !status.ok()) { return status; }
    if (auto status = validate_manifest_shard_inventory(model_plans, optim_shard_count, manifest); !status.ok()) { return status; }
    luisa::vector<uint64_t> model_header_lengths;
    if (auto status = preflight_model(dir, trainer.parameters(), model_plans, manifest,
                                      model_header_lengths);
        !status.ok()) { return status; }
    if (auto status = preflight_optim(dir, trainer.parameters(), optim_records, manifest,
                                      optim_shard_count, optim_logical_bytes);
        !status.ok()) { return status; }

    stream << compute::synchronize();
    if (auto status = restore_model(dir, stream, trainer.parameters(), model_plans,
                                    model_header_lengths);
        !status.ok()) { return status; }
    if (auto status = restore_optim(dir, stream, trainer.parameters(), optim_records, manifest,
                                    optim_shard_count, optim_logical_bytes);
        !status.ok()) { return status; }
    if (auto status = trainer.zero_grad(); !status.ok()) { return status; }
    stream << compute::synchronize();
    trainer.set_global_step(manifest.step);
    if (cursor_out != nullptr) { *cursor_out = manifest.cursor; }
    if (last_loss_out != nullptr) { *last_loss_out = manifest.last_loss; }
    return Status::success();
}

}// namespace luisa::qwen::train
