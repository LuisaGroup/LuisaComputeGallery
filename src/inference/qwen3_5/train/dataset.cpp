#include "train/dataset.h"

#include <yyjson.h>

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "inference/common/gguf_bpe_tokenizer.h"
#include "train/trainer.h"

namespace luisa::qwen::train {
namespace {

using JsonDoc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;

[[nodiscard]] Status invalid(luisa::string message, luisa::string detail = {}) {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}

[[nodiscard]] luisa::string path_text(const luisa::filesystem::path &path) {
    const auto text = path.string();
    return luisa::string{text.c_str(), text.size()};
}

[[nodiscard]] Status io_error(luisa::string message, const luisa::filesystem::path &path) {
    return Status::error(StatusCode::io_error, std::move(message), path_text(path));
}

[[nodiscard]] Result<Dataset> dataset_failure(Status status) {
    return Result<Dataset>::failure(std::move(status));
}

[[nodiscard]] luisa::string_view marker_or_default(
    const luisa::string &marker, luisa::string_view fallback) noexcept {
    return marker.empty() ? fallback : luisa::string_view{marker};
}

class MappedFile {
public:
    MappedFile() noexcept = default;
    ~MappedFile() noexcept { reset(); }
    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;
    MappedFile(MappedFile &&other) noexcept { swap(other); }
    MappedFile &operator=(MappedFile &&other) noexcept {
        if (this != &other) {
            reset();
            swap(other);
        }
        return *this;
    }

    [[nodiscard]] Status open(const luisa::filesystem::path &path) noexcept {
        reset();
#ifdef _WIN32
        const HANDLE file = ::CreateFileW(
            path.c_str(), GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
            nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            return io_error("cannot open dataset mapping", path);
        }
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(file, &size) || size.QuadPart <= 0) {
            ::CloseHandle(file);
            return invalid("cannot map an empty or unreadable dataset file", path_text(path));
        }
        const HANDLE mapping = ::CreateFileMappingW(
            file, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
        if (mapping == nullptr) {
            ::CloseHandle(file);
            return io_error("cannot create dataset file mapping", path);
        }
        void *view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0u, 0u, 0u);
        if (view == nullptr) {
            ::CloseHandle(mapping);
            ::CloseHandle(file);
            return io_error("cannot map dataset file view", path);
        }
        _file = file;
        _mapping = mapping;
        _data = static_cast<const std::byte *>(view);
        _size = static_cast<uint64_t>(size.QuadPart);
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { return io_error("cannot open dataset mapping", path); }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            return invalid("cannot map an empty or unreadable dataset file", path_text(path));
        }
        const auto map_size = static_cast<size_t>(st.st_size);
        void *view = ::mmap(nullptr, map_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) {
            ::close(fd);
            return io_error("cannot map dataset file view", path);
        }
        // The mapping remains valid after closing the source descriptor.
        ::close(fd);
        _view = view;
        _data = static_cast<const std::byte *>(view);
        _size = static_cast<uint64_t>(map_size);
#endif
        return Status::success();
    }

    void reset() noexcept {
#ifdef _WIN32
        if (_data != nullptr) { ::UnmapViewOfFile(_data); }
        if (_mapping != nullptr) { ::CloseHandle(_mapping); }
        if (_file != nullptr && _file != INVALID_HANDLE_VALUE) { ::CloseHandle(_file); }
        _file = nullptr;
        _mapping = nullptr;
#else
        if (_view != nullptr && _view != MAP_FAILED) {
            ::munmap(_view, static_cast<size_t>(_size));
        }
        _view = nullptr;
#endif
        _data = nullptr;
        _size = 0u;
    }

    void swap(MappedFile &other) noexcept {
        std::swap(_data, other._data);
        std::swap(_size, other._size);
#ifdef _WIN32
        std::swap(_file, other._file);
        std::swap(_mapping, other._mapping);
#else
        std::swap(_view, other._view);
#endif
    }

    [[nodiscard]] const std::byte *data() const noexcept { return _data; }
    [[nodiscard]] uint64_t size() const noexcept { return _size; }

private:
    const std::byte *_data{nullptr};
    uint64_t _size{0u};
#ifdef _WIN32
    void *_file{nullptr};
    void *_mapping{nullptr};
#else
    void *_view{nullptr};
#endif
};

[[nodiscard]] uint32_t read_le32(const std::byte *p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

[[nodiscard]] uint64_t read_le64(const std::byte *p) noexcept {
    uint64_t value = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        value |= static_cast<uint64_t>(p[i]) << (i * 8u);
    }
    return value;
}

[[nodiscard]] std::array<char, 4> encode_le32(uint32_t value) noexcept {
    return {static_cast<char>(value & 0xffu),
            static_cast<char>((value >> 8u) & 0xffu),
            static_cast<char>((value >> 16u) & 0xffu),
            static_cast<char>((value >> 24u) & 0xffu)};
}

[[nodiscard]] std::array<char, 8> encode_le64(uint64_t value) noexcept {
    std::array<char, 8> bytes{};
    for (uint32_t i = 0u; i < 8u; ++i) {
        bytes[i] = static_cast<char>((value >> (i * 8u)) & 0xffu);
    }
    return bytes;
}

[[nodiscard]] Status append_encoded(
    const TextTokenizer &tok, luisa::string_view text, bool append_eos,
    TokenizedDocument &out, bool masked_document = false, uint8_t mask = 0u) {
    if (!tok.encode_fn) { return invalid("text tokenizer has no encode function"); }
    auto encoded = tok.encode_fn(text);
    if (!encoded.ok()) { return std::move(encoded.status); }
    auto &tokens = *encoded.value;
    out.tokens.insert(out.tokens.end(), tokens.begin(), tokens.end());
    if (masked_document) {
        out.loss_mask.insert(out.loss_mask.end(), tokens.size(), mask);
    }
    if (append_eos) {
        out.tokens.push_back(tok.eos_id);
        if (masked_document) { out.loss_mask.push_back(1u); }
    }
    return Status::success();
}

[[nodiscard]] Status parse_message_document(
    yyjson_val *messages, const TextTokenizer &tok, TokenizedDocument &out) {
    if (messages == nullptr || !yyjson_is_arr(messages) || yyjson_arr_size(messages) == 0u) {
        return invalid("JSONL messages must be a non-empty array", "messages");
    }
    const auto im_start = marker_or_default(tok.im_start_marker, "<|im_start|>");
    const auto im_end = marker_or_default(tok.im_end_marker, "<|im_end|>");
    yyjson_arr_iter iter = yyjson_arr_iter_with(messages);
    while (yyjson_val *turn = yyjson_arr_iter_next(&iter)) {
        if (!yyjson_is_obj(turn)) {
            return invalid("JSONL message turn must be an object", "messages");
        }
        yyjson_val *role = yyjson_obj_get(turn, "role");
        yyjson_val *content = yyjson_obj_get(turn, "content");
        if (role == nullptr || content == nullptr ||
            !yyjson_is_str(role) || !yyjson_is_str(content) ||
            yyjson_get_str(role) == nullptr || yyjson_get_str(content) == nullptr) {
            return invalid("JSONL message role and content must be strings", "messages");
        }
        const luisa::string_view role_text{yyjson_get_str(role), yyjson_get_len(role)};
        const luisa::string_view content_text{yyjson_get_str(content), yyjson_get_len(content)};
        const bool assistant = role_text == "assistant";

        luisa::string prefix;
        prefix.append(im_start.data(), im_start.size());
        prefix.append(role_text.data(), role_text.size());
        prefix.push_back('\n');
        if (auto s = append_encoded(tok, prefix, false, out, true, 0u); !s.ok()) { return s; }
        if (auto s = append_encoded(tok, content_text, false, out, true,
                                    assistant ? 1u : 0u);
            !s.ok()) {
            return s;
        }
        if (auto s = append_encoded(tok, im_end, false, out, true,
                                    assistant ? 1u : 0u);
            !s.ok()) {
            return s;
        }
        if (auto s = append_encoded(tok, "\n", false, out, true, 0u); !s.ok()) { return s; }
    }
    return Status::success();
}

[[nodiscard]] Status parse_token_array(yyjson_val *array, luisa::vector<uint32_t> &out) {
    if (array == nullptr || !yyjson_is_arr(array)) {
        return invalid("JSONL token field must be an array", "input_ids");
    }
    out.clear();
    out.reserve(yyjson_arr_size(array));
    yyjson_arr_iter iter = yyjson_arr_iter_with(array);
    while (yyjson_val *value = yyjson_arr_iter_next(&iter)) {
        if (!yyjson_is_uint(value) || yyjson_get_uint(value) > UINT32_MAX) {
            return invalid("JSONL token IDs must be uint32 values", "input_ids");
        }
        out.push_back(static_cast<uint32_t>(yyjson_get_uint(value)));
    }
    return Status::success();
}

[[nodiscard]] Status parse_pretokenized_document(
    yyjson_val *root, yyjson_val *ids, const TextTokenizer &tok,
    bool append_eos, TokenizedDocument &out) {
    if (auto s = parse_token_array(ids, out.tokens); !s.ok()) { return s; }
    yyjson_val *labels = yyjson_obj_get(root, "labels");
    if (labels != nullptr) {
        if (!yyjson_is_arr(labels) || yyjson_arr_size(labels) != out.tokens.size()) {
            return invalid("JSONL labels must have the same length as input_ids", "labels");
        }
        out.loss_mask.reserve(out.tokens.size());
        for (size_t i = 0u; i < out.tokens.size(); ++i) {
            yyjson_val *label = yyjson_arr_get(labels, i);
            if (!yyjson_is_int(label)) {
                return invalid("JSONL labels must be signed integer token IDs or -100", "labels");
            }
            const auto value = yyjson_get_sint(label);
            if (value == -100) {
                out.loss_mask.push_back(0u);
            } else {
                if (value < 0 || static_cast<uint64_t>(value) > UINT32_MAX ||
                    static_cast<uint32_t>(value) != out.tokens[i]) {
                    return invalid(
                        "unshifted JSONL labels must equal their token or be -100",
                        "labels");
                }
                out.loss_mask.push_back(1u);
            }
        }
    }
    if (append_eos) {
        out.tokens.push_back(tok.eos_id);
        if (!out.loss_mask.empty()) { out.loss_mask.push_back(1u); }
    }
    return Status::success();
}

[[nodiscard]] uint64_t epoch_initial_state(uint64_t seed, uint64_t epoch) noexcept {
    uint64_t epoch_state = epoch + 0x9e3779b97f4a7c15ull;
    const auto epoch_key = splitmix64_next(epoch_state);
    uint64_t state = seed ^ epoch_key;
    (void)splitmix64_next(state);
    return state;
}

[[nodiscard]] luisa::vector<size_t> epoch_permutation(
    size_t count, uint64_t seed, uint64_t epoch, uint64_t *final_state) {
    luisa::vector<size_t> order(count);
    for (size_t i = 0u; i < count; ++i) { order[i] = i; }
    uint64_t state = epoch_initial_state(seed, epoch);
    for (size_t i = count; i > 1u; --i) {
        const auto j = static_cast<size_t>(splitmix64_next(state) % i);
        std::swap(order[i - 1u], order[j]);
    }
    if (final_state != nullptr) { *final_state = state; }
    return order;
}

[[nodiscard]] bool same_cursor_position(const DatasetCursor &a, const DatasetCursor &b) noexcept {
    return a.epoch == b.epoch && a.doc_position == b.doc_position &&
           a.token_offset == b.token_offset;
}

}// namespace

TextTokenizer TextTokenizer::from_qwen(const QwenTokenizer &tok) {
    TextTokenizer out;
    out.encode_fn = [&tok](luisa::string_view text) {
        return tok.encode(text, false);
    };
    out.eos_id = tok.eos_id();
    out.pad_id = tok.pad_id();
    return out;
}

TextTokenizer TextTokenizer::byte_level(uint32_t eos_id, uint32_t pad_id) {
    TextTokenizer out;
    out.eos_id = eos_id;
    out.pad_id = pad_id;
    out.encode_fn = [eos_id](luisa::string_view text) {
        constexpr luisa::string_view start{"<|im_start|>"};
        constexpr luisa::string_view end{"<|im_end|>"};
        luisa::vector<uint32_t> ids;
        ids.reserve(text.size());
        size_t i = 0u;
        while (i < text.size()) {
            if (i + start.size() <= text.size() &&
                text.substr(i, start.size()) == start) {
                ids.push_back(258u);
                i += start.size();
            } else if (i + end.size() <= text.size() &&
                       text.substr(i, end.size()) == end) {
                ids.push_back(eos_id);
                i += end.size();
            } else {
                ids.push_back(static_cast<uint32_t>(
                    static_cast<unsigned char>(text[i])));
                ++i;
            }
        }
        return Result<luisa::vector<uint32_t>>::success(std::move(ids));
    };
    return out;
}

struct Dataset::Impl {
    luisa::vector<TokenizedDocument> documents;
    luisa::vector<uint64_t> offsets;
    MappedFile bin;
    bool mapped{false};
};

Dataset::Dataset() : _impl{luisa::make_unique<Impl>()} {}
Dataset::~Dataset() noexcept = default;
Dataset::Dataset(Dataset &&) noexcept = default;
Dataset &Dataset::operator=(Dataset &&) noexcept = default;

Result<Dataset> Dataset::from_documents(luisa::vector<TokenizedDocument> docs) {
    if (docs.empty()) {
        return dataset_failure(invalid("dataset must contain at least one document"));
    }
    for (const auto &doc : docs) {
        if (!doc.loss_mask.empty() && doc.loss_mask.size() != doc.tokens.size()) {
            return dataset_failure(invalid("document loss_mask must be empty or match tokens"));
        }
    }
    Dataset out;
    out._impl->documents = std::move(docs);
    return Result<Dataset>::success(std::move(out));
}

Result<Dataset> Dataset::load_txt(
    const luisa::filesystem::path &path, const TextTokenizer &tok, bool append_eos) {
    if (!tok.encode_fn) {
        return dataset_failure(invalid("text tokenizer has no encode function"));
    }
    std::ifstream input{path, std::ios::binary};
    if (!input) { return dataset_failure(io_error("cannot open text dataset", path)); }
    luisa::vector<TokenizedDocument> docs;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        if (line.empty()) { continue; }
        TokenizedDocument doc;
        if (auto s = append_encoded(tok, line, append_eos, doc); !s.ok()) {
            return dataset_failure(std::move(s));
        }
        docs.emplace_back(std::move(doc));
    }
    if (input.bad()) { return dataset_failure(io_error("cannot read text dataset", path)); }
    return from_documents(std::move(docs));
}

Result<Dataset> Dataset::load_jsonl(
    const luisa::filesystem::path &path, const TextTokenizer &tok, bool append_eos) {
    if (!tok.encode_fn) {
        return dataset_failure(invalid("text tokenizer has no encode function"));
    }
    std::ifstream input{path, std::ios::binary};
    if (!input) { return dataset_failure(io_error("cannot open JSONL dataset", path)); }
    luisa::vector<TokenizedDocument> docs;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        if (line.empty()) { continue; }
        JsonDoc json{yyjson_read(line.data(), line.size(), YYJSON_READ_NOFLAG),
                     &yyjson_doc_free};
        if (!json) {
            return dataset_failure(invalid("malformed JSONL record", "jsonl"));
        }
        yyjson_val *root = yyjson_doc_get_root(json.get());
        if (root == nullptr || !yyjson_is_obj(root)) {
            return dataset_failure(invalid("JSONL record root must be an object", "jsonl"));
        }
        yyjson_val *text = yyjson_obj_get(root, "text");
        yyjson_val *messages = yyjson_obj_get(root, "messages");
        yyjson_val *input_ids = yyjson_obj_get(root, "input_ids");
        yyjson_val *tokens = yyjson_obj_get(root, "tokens");
        const uint32_t schema_count = (text != nullptr ? 1u : 0u) +
                                      (messages != nullptr ? 1u : 0u) +
                                      (input_ids != nullptr || tokens != nullptr ? 1u : 0u);
        if (schema_count != 1u || (input_ids != nullptr && tokens != nullptr)) {
            return dataset_failure(invalid("unknown or ambiguous JSONL schema", "jsonl"));
        }
        TokenizedDocument doc;
        Status status = Status::success();
        if (text != nullptr) {
            if (!yyjson_is_str(text) || yyjson_get_str(text) == nullptr) {
                status = invalid("JSONL text must be a string", "text");
            } else {
                status = append_encoded(
                    tok, luisa::string_view{yyjson_get_str(text), yyjson_get_len(text)},
                    append_eos, doc);
            }
        } else if (messages != nullptr) {
            status = parse_message_document(messages, tok, doc);
        } else {
            status = parse_pretokenized_document(
                root, input_ids != nullptr ? input_ids : tokens, tok, append_eos, doc);
        }
        if (!status.ok()) { return dataset_failure(std::move(status)); }
        docs.emplace_back(std::move(doc));
    }
    if (input.bad()) { return dataset_failure(io_error("cannot read JSONL dataset", path)); }
    return from_documents(std::move(docs));
}

Result<Dataset> Dataset::load_bin_idx(
    const luisa::filesystem::path &bin_path, const luisa::filesystem::path &idx_path) {
    Dataset out;
    MappedFile idx;
    if (auto s = idx.open(idx_path); !s.ok()) { return dataset_failure(std::move(s)); }
    if (idx.size() < 16u) {
        return dataset_failure(invalid("truncated token index header", path_text(idx_path)));
    }
    constexpr std::byte magic[8] = {
        std::byte{'Q'}, std::byte{'I'}, std::byte{'D'}, std::byte{'X'},
        std::byte{'0'}, std::byte{'0'}, std::byte{'0'}, std::byte{'1'}};
    if (std::memcmp(idx.data(), magic, 8u) != 0) {
        return dataset_failure(invalid("invalid token index magic", path_text(idx_path)));
    }
    const auto doc_count = read_le64(idx.data() + 8u);
    if (doc_count == 0u || doc_count > std::numeric_limits<size_t>::max() - 1u) {
        return dataset_failure(invalid("invalid token index document count", path_text(idx_path)));
    }
    uint64_t offsets_bytes = 0u;
    uint64_t expected_size = 0u;
    if (!checked_mul(doc_count + 1u, sizeof(uint64_t), offsets_bytes) ||
        !checked_add(16u, offsets_bytes, expected_size) || expected_size != idx.size()) {
        return dataset_failure(invalid("token index size does not match its document count",
                                       path_text(idx_path)));
    }
    out._impl->offsets.reserve(static_cast<size_t>(doc_count) + 1u);
    uint64_t previous = 0u;
    for (uint64_t i = 0u; i <= doc_count; ++i) {
        const auto offset = read_le64(idx.data() + 16u + i * 8u);
        if ((i == 0u && offset != 0u) || (i != 0u && offset < previous)) {
            return dataset_failure(invalid("token index offsets are not monotonic from zero",
                                           path_text(idx_path)));
        }
        out._impl->offsets.push_back(offset);
        previous = offset;
    }
    if (auto s = out._impl->bin.open(bin_path); !s.ok()) { return dataset_failure(std::move(s)); }
    if ((out._impl->bin.size() & 3u) != 0u) {
        return dataset_failure(invalid("token binary size must be a multiple of uint32",
                                       path_text(bin_path)));
    }
    const auto bin_tokens = out._impl->bin.size() / sizeof(uint32_t);
    if (out._impl->offsets.back() > bin_tokens) {
        return dataset_failure(invalid("token index offset exceeds binary token count",
                                       path_text(idx_path)));
    }
    out._impl->mapped = true;
    return Result<Dataset>::success(std::move(out));
}

size_t Dataset::size() const noexcept {
    if (!_impl) { return 0u; }
    return _impl->mapped ? _impl->offsets.size() - 1u : _impl->documents.size();
}

Status Dataset::read_document(size_t index, TokenizedDocument &out) const {
    out = TokenizedDocument{};
    if (!_impl || index >= size()) {
        return invalid("dataset document index is out of range", "index");
    }
    if (!_impl->mapped) {
        out = _impl->documents[index];
        return Status::success();
    }
    const auto begin = _impl->offsets[index];
    const auto end = _impl->offsets[index + 1u];
    if (end < begin || end > _impl->bin.size() / sizeof(uint32_t)) {
        return invalid("mapped document offsets are invalid", "index");
    }
    const auto count = end - begin;
    if (count > std::numeric_limits<size_t>::max()) {
        return invalid("mapped document is too large for host memory", "index");
    }
    out.tokens.reserve(static_cast<size_t>(count));
    for (uint64_t i = begin; i < end; ++i) {
        out.tokens.push_back(read_le32(_impl->bin.data() + i * sizeof(uint32_t)));
    }
    return Status::success();
}

Status write_bin_idx_dataset(
    const luisa::filesystem::path &bin_path,
    const luisa::filesystem::path &idx_path,
    luisa::span<const luisa::vector<uint32_t>> docs) {
    if (docs.empty()) { return invalid("cannot write an empty token dataset", "docs"); }
    luisa::vector<uint64_t> offsets;
    offsets.reserve(docs.size() + 1u);
    offsets.push_back(0u);
    uint64_t total_tokens = 0u;
    for (const auto &doc : docs) {
        if (!checked_add(total_tokens, static_cast<uint64_t>(doc.size()), total_tokens)) {
            return invalid("token dataset size overflows uint64", "docs");
        }
        offsets.push_back(total_tokens);
    }
    std::ofstream bin{bin_path, std::ios::binary | std::ios::trunc};
    if (!bin) { return io_error("cannot create token binary", bin_path); }
    for (const auto &doc : docs) {
        for (const auto token : doc) {
            const auto bytes = encode_le32(token);
            bin.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
    }
    bin.flush();
    if (!bin) { return io_error("cannot write token binary", bin_path); }
    bin.close();

    std::ofstream idx{idx_path, std::ios::binary | std::ios::trunc};
    if (!idx) { return io_error("cannot create token index", idx_path); }
    idx.write("QIDX0001", 8);
    const auto count_bytes = encode_le64(static_cast<uint64_t>(docs.size()));
    idx.write(count_bytes.data(), static_cast<std::streamsize>(count_bytes.size()));
    for (const auto offset : offsets) {
        const auto bytes = encode_le64(offset);
        idx.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    idx.flush();
    if (!idx) { return io_error("cannot write token index", idx_path); }
    return Status::success();
}

uint64_t splitmix64_next(uint64_t &state) noexcept {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
}

luisa::vector<size_t> deterministic_epoch_permutation(
    size_t count, uint64_t seed, uint64_t epoch) {
    return epoch_permutation(count, seed, epoch, nullptr);
}

struct DataLoader::Impl {
    struct Entry {
        TokenBatch batch;
        DatasetCursor cursor;
        Status status;
        bool has_batch{false};
    };

    const Dataset *dataset{nullptr};
    DataLoaderConfig config{};
    Status permanent_status;
    luisa::vector<size_t> order;
    DatasetCursor producer_cursor{};
    DatasetCursor visible_cursor{};
    bool stopped{false};

    mutable std::mutex mutex;
    std::condition_variable ready_cv;
    std::condition_variable space_cv;
    std::thread worker;
    luisa::vector<Entry> ring;
    size_t ring_head{0u};
    size_t ring_count{0u};
    bool stop_requested{false};
    bool worker_done{false};
    bool consumer_terminal{false};
    Status consumer_terminal_status;
    DatasetCursor consumer_terminal_cursor{};

    Impl(const Dataset &ds, DataLoaderConfig cfg)
        : dataset{&ds}, config{std::move(cfg)} {
        permanent_status = validate_config();
        if (!permanent_status.ok()) { return; }
        if (config.prefetch_depth > 0u) { ring.resize(config.prefetch_depth); }
        reset(DatasetCursor{});
    }

    [[nodiscard]] Status validate_config() const {
        if (dataset == nullptr || dataset->size() == 0u) {
            return invalid("DataLoader requires a non-empty dataset", "dataset");
        }
        if (config.batch_size == 0u || config.seq_len == 0u) {
            return invalid("DataLoader batch_size and seq_len must be nonzero");
        }
        uint64_t total = 0u;
        if (!checked_mul(config.batch_size, config.seq_len, total) ||
            total > static_cast<uint64_t>(INT32_MAX) ||
            total > std::numeric_limits<size_t>::max()) {
            return invalid("DataLoader batch token extent exceeds int32/size_t");
        }
        if (config.pad_token_id < 0) {
            return invalid("DataLoader pad_token_id must be nonnegative", "pad_token_id");
        }
        return Status::success();
    }

    void reset(const DatasetCursor &cursor) {
        producer_cursor = cursor;
        producer_cursor.rng_state = 0u;
        order = config.shuffle
                    ? epoch_permutation(dataset->size(), config.seed,
                                        producer_cursor.epoch, &producer_cursor.rng_state)
                    : epoch_permutation(dataset->size(), 0u, 0u, &producer_cursor.rng_state);
        if (!config.shuffle) {
            for (size_t i = 0u; i < order.size(); ++i) { order[i] = i; }
        }
        visible_cursor = producer_cursor;
        ring_head = 0u;
        ring_count = 0u;
        worker_done = false;
        consumer_terminal = false;
        consumer_terminal_status = Status::success();
        consumer_terminal_cursor = producer_cursor;
        stopped = false;
    }

    [[nodiscard]] Status validate_cursor(const DatasetCursor &cursor) const {
        if (cursor.doc_position > dataset->size()) {
            return invalid("dataset cursor doc_position is out of range", "cursor");
        }
        if (cursor.token_offset != 0u) {
            if (cursor.doc_position >= dataset->size()) {
                return invalid("mid-document cursor must name a document", "cursor");
            }
            luisa::vector<size_t> sought_order = config.shuffle
                                                     ? deterministic_epoch_permutation(
                                                           dataset->size(), config.seed, cursor.epoch)
                                                     : luisa::vector<size_t>{};
            const auto doc_index = config.shuffle
                                       ? sought_order[static_cast<size_t>(cursor.doc_position)]
                                       : static_cast<size_t>(cursor.doc_position);
            TokenizedDocument doc;
            if (auto s = dataset->read_document(doc_index, doc); !s.ok()) { return s; }
            if (doc.tokens.size() < 2u || cursor.token_offset >= doc.tokens.size() - 1u) {
                return invalid("dataset cursor token_offset is out of range", "cursor");
            }
        }
        return Status::success();
    }

    [[nodiscard]] Status current_document(
        DatasetCursor &cursor, TokenizedDocument &doc, bool &has_document) const {
        has_document = false;
        while (true) {
            if (cursor.doc_position >= order.size()) {
                cursor.doc_position = order.size();
                cursor.token_offset = 0u;
                return Status::success();
            }
            const auto index = order[static_cast<size_t>(cursor.doc_position)];
            if (auto s = dataset->read_document(index, doc); !s.ok()) { return s; }
            if (doc.tokens.size() < 2u) {
                if (cursor.token_offset != 0u) {
                    return invalid("cursor names a document without training pairs", "cursor");
                }
                ++cursor.doc_position;
                continue;
            }
            const auto pairs = static_cast<uint64_t>(doc.tokens.size() - 1u);
            if (cursor.token_offset >= pairs) {
                return invalid("cursor token_offset exceeds the document pair count", "cursor");
            }
            has_document = true;
            return Status::success();
        }
    }

    [[nodiscard]] Status append_boundary(TokenBatch &batch, uint64_t value) const {
        if (value > static_cast<uint64_t>(INT32_MAX)) {
            return invalid("sequence boundary exceeds int32", "cu_seqlens");
        }
        const auto v = static_cast<int32_t>(value);
        if (batch.cu_seqlens.empty() || batch.cu_seqlens.back() != v) {
            batch.cu_seqlens.push_back(v);
        }
        return Status::success();
    }

    [[nodiscard]] Status emit_pair(
        const TokenizedDocument &doc, uint64_t pair, uint32_t position,
        int32_t doc_id, TokenBatch &batch, size_t output_index) const {
        if (pair + 1u >= doc.tokens.size() || doc.tokens[pair] > INT32_MAX ||
            doc.tokens[pair + 1u] > INT32_MAX) {
            return invalid("document token exceeds the int32 TokenBatch representation");
        }
        batch.input_ids[output_index] = static_cast<int32_t>(doc.tokens[pair]);
        const bool unmasked = doc.loss_mask.empty() || doc.loss_mask[pair + 1u] != 0u;
        batch.labels[output_index] = unmasked
                                         ? static_cast<int32_t>(doc.tokens[pair + 1u])
                                         : config.ignore_index;
        batch.position_ids[output_index] = static_cast<int32_t>(position);
        batch.doc_ids[output_index] = doc_id;
        return Status::success();
    }

    void pad_range(TokenBatch &batch, size_t begin, size_t end,
                   uint32_t row, bool packed) const {
        for (size_t i = begin; i < end; ++i) {
            batch.input_ids[i] = config.pad_token_id;
            batch.labels[i] = config.ignore_index;
            batch.position_ids[i] = packed ? 0 : static_cast<int32_t>(i - row * config.seq_len);
            batch.doc_ids[i] = packed ? -1 : static_cast<int32_t>(row);
        }
    }

    [[nodiscard]] Status collate(TokenBatch &result, bool &has_batch) {
        result = TokenBatch{};
        result.batch_size = 0u;
        has_batch = false;
        if (!permanent_status.ok()) { return permanent_status; }
        DatasetCursor next_cursor = producer_cursor;
        const bool packed = config.pack_sequences && query_runtime_switches().packed_attn;
        const auto total = static_cast<size_t>(config.batch_size) * config.seq_len;
        TokenBatch batch;
        batch.batch_size = config.batch_size;
        batch.seq_len = config.seq_len;
        batch.input_ids.resize(total);
        batch.labels.resize(total);
        batch.position_ids.resize(total);
        batch.doc_ids.resize(total);
        if (auto s = append_boundary(batch, 0u); !s.ok()) { return s; }

        uint64_t real_pairs = 0u;
        uint32_t real_rows = 0u;
        int32_t next_doc_id = 0;
        bool exhausted = false;
        for (uint32_t row = 0u; row < config.batch_size; ++row) {
            const auto row_base = static_cast<uint64_t>(row) * config.seq_len;
            if (auto s = append_boundary(batch, row_base); !s.ok()) { return s; }
            uint32_t local = 0u;
            bool row_has_document = false;
            while (local < config.seq_len) {
                TokenizedDocument doc;
                bool has_document = false;
                if (auto s = current_document(next_cursor, doc, has_document); !s.ok()) { return s; }
                if (!has_document) {
                    exhausted = true;
                    break;
                }
                row_has_document = true;
                const auto pairs = static_cast<uint64_t>(doc.tokens.size() - 1u);
                const auto remaining = pairs - next_cursor.token_offset;
                const auto capacity = static_cast<uint64_t>(config.seq_len - local);
                const auto count = static_cast<uint32_t>(std::min(remaining, capacity));
                if (count == 0u) { return invalid("internal zero-length document segment"); }
                if (next_doc_id == INT32_MAX) {
                    return invalid("too many document segments in one batch");
                }
                const int32_t doc_id = packed ? next_doc_id++ : static_cast<int32_t>(row);
                for (uint32_t j = 0u; j < count; ++j) {
                    const auto output = static_cast<size_t>(row_base + local + j);
                    // Every emitted segment is independently position-reset. A
                    // long document's next segment resumes at the next pair, so
                    // no shifted pair is lost and no segment exceeds seq_len.
                    const auto position = packed ? j : local + j;
                    if (auto s = emit_pair(doc, next_cursor.token_offset + j,
                                           position, doc_id, batch, output);
                        !s.ok()) {
                        return s;
                    }
                }
                local += count;
                real_pairs += count;
                next_cursor.token_offset += count;
                if (next_cursor.token_offset == pairs) {
                    ++next_cursor.doc_position;
                    next_cursor.token_offset = 0u;
                }
                if (auto s = append_boundary(batch, row_base + local); !s.ok()) { return s; }
                if (!packed) {
                    // Padded mode deliberately truncates the remainder of a
                    // document rather than carrying it into another row.
                    if (next_cursor.token_offset != 0u) {
                        ++next_cursor.doc_position;
                        next_cursor.token_offset = 0u;
                    }
                    break;
                }
            }
            if (row_has_document) { ++real_rows; }
            pad_range(batch, static_cast<size_t>(row_base + local),
                      static_cast<size_t>(row_base + config.seq_len), row, packed);
            if (auto s = append_boundary(batch, row_base + config.seq_len); !s.ok()) { return s; }
            if (!packed && exhausted) {
                // Continue initializing wholly padded rows, without reading.
                continue;
            }
        }
        if (next_cursor.doc_position >= order.size()) {
            next_cursor.doc_position = order.size();
            next_cursor.token_offset = 0u;
            exhausted = true;
        }
        const bool full = packed ? real_pairs == total : real_rows == config.batch_size;
        if (real_pairs != 0u && !(config.drop_last && exhausted && !full)) {
            if (next_cursor.batch_index == UINT64_MAX) {
                return invalid("dataset cursor batch_index overflows uint64");
            }
            ++next_cursor.batch_index;
            result = std::move(batch);
            has_batch = true;
        }
        producer_cursor = next_cursor;
        return Status::success();
    }

    [[nodiscard]] Status start_worker() {
        if (config.prefetch_depth == 0u) { return Status::success(); }
        stop_requested = false;
        worker_done = false;
        worker = std::thread([this] { worker_loop(); });
        return Status::success();
    }

    void worker_loop() noexcept {
        while (true) {
            {
                std::unique_lock lock{mutex};
                space_cv.wait(lock, [this] {
                    return stop_requested || worker_done || ring_count < ring.size();
                });
                if (stop_requested || worker_done) { return; }
            }
            Entry entry;
            entry.status = collate(entry.batch, entry.has_batch);
            entry.cursor = producer_cursor;
            {
                std::lock_guard lock{mutex};
                if (stop_requested) { return; }
                const auto tail = (ring_head + ring_count) % ring.size();
                ring[tail] = std::move(entry);
                ++ring_count;
                if (!ring[tail].status.ok() || !ring[tail].has_batch) { worker_done = true; }
            }
            ready_cv.notify_one();
        }
    }

    void stop_worker() noexcept {
        {
            std::lock_guard lock{mutex};
            stop_requested = true;
            stopped = true;
        }
        ready_cv.notify_all();
        space_cv.notify_all();
        if (worker.joinable()) { worker.join(); }
        std::lock_guard lock{mutex};
        ring_head = 0u;
        ring_count = 0u;
        worker_done = false;
    }

    [[nodiscard]] Status next_sync(TokenBatch &out, bool *has_batch) {
        std::lock_guard lock{mutex};
        if (stopped) {
            return Status::error(StatusCode::cancelled, "DataLoader is stopped");
        }
        bool has = false;
        auto status = collate(out, has);
        if (status.ok()) {
            visible_cursor = producer_cursor;
            if (!has) {
                out = TokenBatch{};
                out.batch_size = 0u;
            }
        }
        if (has_batch != nullptr) { *has_batch = status.ok() && has; }
        return status;
    }

    [[nodiscard]] Status terminal_next(TokenBatch &out, bool *has_batch) {
        out = TokenBatch{};
        out.batch_size = 0u;
        if (has_batch != nullptr) { *has_batch = false; }
        return consumer_terminal_status;
    }

    [[nodiscard]] Status next_async(TokenBatch &out, bool *has_batch) {
        std::unique_lock lock{mutex};
        if (consumer_terminal) { return terminal_next(out, has_batch); }
        ready_cv.wait(lock, [this] { return stop_requested || ring_count != 0u; });
        if (ring_count == 0u) {
            return Status::error(StatusCode::cancelled, "DataLoader is stopped");
        }
        Entry entry = std::move(ring[ring_head]);
        ring_head = (ring_head + 1u) % ring.size();
        --ring_count;
        space_cv.notify_one();
        if (entry.status.ok() && entry.has_batch) {
            out = std::move(entry.batch);
            visible_cursor = entry.cursor;
            if (has_batch != nullptr) { *has_batch = true; }
            return Status::success();
        }
        consumer_terminal = true;
        consumer_terminal_status = entry.status;
        consumer_terminal_cursor = entry.cursor;
        if (entry.status.ok()) { visible_cursor = entry.cursor; }
        return terminal_next(out, has_batch);
    }
};

DataLoader::DataLoader(const Dataset &dataset, DataLoaderConfig cfg)
    : _impl{luisa::make_unique<Impl>(dataset, std::move(cfg))} {
    if (_impl->permanent_status.ok()) {
        auto status = _impl->start_worker();
        if (!status.ok()) { _impl->permanent_status = std::move(status); }
    }
}

DataLoader::~DataLoader() noexcept { stop(); }

Status DataLoader::start_epoch(uint64_t epoch) {
    if (!_impl->permanent_status.ok()) { return _impl->permanent_status; }
    stop();
    DatasetCursor cursor;
    cursor.epoch = epoch;
    _impl->reset(cursor);
    return _impl->start_worker();
}

Status DataLoader::seek(const DatasetCursor &cursor) {
    if (!_impl->permanent_status.ok()) { return _impl->permanent_status; }
    if (auto s = _impl->validate_cursor(cursor); !s.ok()) { return s; }
    stop();
    _impl->reset(cursor);
    return _impl->start_worker();
}

Status DataLoader::next(TokenBatch &out, bool *has_batch) {
    if (has_batch != nullptr) { *has_batch = false; }
    if (!_impl) { return invalid("DataLoader is not initialized"); }
    if (!_impl->permanent_status.ok()) { return _impl->permanent_status; }
    return _impl->config.prefetch_depth == 0u
               ? _impl->next_sync(out, has_batch)
               : _impl->next_async(out, has_batch);
}

void DataLoader::stop() noexcept {
    if (_impl) { _impl->stop_worker(); }
}

DatasetCursor DataLoader::cursor() const noexcept {
    if (!_impl) { return {}; }
    std::lock_guard lock{_impl->mutex};
    return _impl->visible_cursor;
}

const DataLoaderConfig &DataLoader::config() const noexcept { return _impl->config; }

Status DataLoader::status() const {
    return _impl ? _impl->permanent_status : invalid("DataLoader is not initialized");
}

bool DataLoader::packing_enabled() const noexcept {
    return _impl && _impl->config.pack_sequences && query_runtime_switches().packed_attn;
}

}// namespace luisa::qwen::train
