#pragma once
// Qwen training data pipeline: host-only tokenization, JSONL/ChatML, portable
// mmap .bin/.idx datasets, deterministic shuffling, collation and prefetch.
// No device is created or referenced by this interface.

#include <cstddef>
#include <cstdint>
#include <functional>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/gguf_bpe_tokenizer.h"// QwenTokenizer (shared GGUF BPE tokenizer)
#include "train/training_config.h"

namespace luisa::qwen::train {

struct TokenBatch;

struct TextTokenizer {
    std::function<Result<luisa::vector<uint32_t>>(luisa::string_view)> encode_fn;
    uint32_t eos_id{0u};
    uint32_t pad_id{0u};
    // Empty marker names select the standard ChatML spellings at load time.
    luisa::string im_start_marker{"<|im_start|>"};
    luisa::string im_end_marker{"<|im_end|>"};

    // The tokenizer must outlive this adapter and every load using it.
    [[nodiscard]] static TextTokenizer from_qwen(const QwenTokenizer &tok);
    // Deterministic fixture tokenizer: bytes 0..255 map to themselves,
    // <|im_start|> maps to 258 and <|im_end|> maps to eos_id.
    [[nodiscard]] static TextTokenizer byte_level(uint32_t eos_id = 256u,
                                                   uint32_t pad_id = 257u);
};

struct TokenizedDocument {
    luisa::vector<uint32_t> tokens;
    // One entry per token when present: 1 permits loss when this token is the
    // next-token target, 0 maps that target to ignore_index. Empty = all 1.
    luisa::vector<uint8_t> loss_mask;
};

class Dataset {
public:
    Dataset();
    ~Dataset() noexcept;
    Dataset(Dataset &&) noexcept;
    Dataset &operator=(Dataset &&) noexcept;
    Dataset(const Dataset &) = delete;
    Dataset &operator=(const Dataset &) = delete;

    [[nodiscard]] static Result<Dataset> from_documents(
        luisa::vector<TokenizedDocument> docs);
    [[nodiscard]] static Result<Dataset> load_txt(
        const luisa::filesystem::path &path, const TextTokenizer &tok,
        bool append_eos = true);
    [[nodiscard]] static Result<Dataset> load_jsonl(
        const luisa::filesystem::path &path, const TextTokenizer &tok,
        bool append_eos = true);
    // .bin is a little-endian uint32 token stream. .idx is exactly
    // "QIDX0001", uint64 doc_count, then doc_count+1 little-endian uint64
    // token offsets. Documents are copied out of a persistent zero-copy view.
    [[nodiscard]] static Result<Dataset> load_bin_idx(
        const luisa::filesystem::path &bin_path,
        const luisa::filesystem::path &idx_path);

    [[nodiscard]] size_t size() const noexcept;
    [[nodiscard]] Status read_document(size_t index, TokenizedDocument &out) const;

private:
    struct Impl;
    luisa::unique_ptr<Impl> _impl;
};

[[nodiscard]] Status write_bin_idx_dataset(
    const luisa::filesystem::path &bin_path,
    const luisa::filesystem::path &idx_path,
    luisa::span<const luisa::vector<uint32_t>> docs);

struct DatasetCursor {
    uint64_t epoch{0u};
    uint64_t doc_position{0u};// index into the shuffled order of this epoch
    uint64_t batch_index{0u}; // successfully emitted batches in this epoch
    uint64_t rng_state{0u};   // SplitMix64 state snapshot for this epoch
    // Next shifted-pair offset when packing splits a document. This extension
    // makes a mid-document packed cursor sufficient for bit-exact resume.
    uint64_t token_offset{0u};
};

[[nodiscard]] uint64_t splitmix64_next(uint64_t &state) noexcept;
[[nodiscard]] luisa::vector<size_t> deterministic_epoch_permutation(
    size_t count, uint64_t seed, uint64_t epoch);

struct DataLoaderConfig {
    uint32_t batch_size{1u};
    uint32_t seq_len{128u};
    int32_t ignore_index{-100};
    int32_t pad_token_id{0};
    bool pack_sequences{true};
    bool drop_last{false};
    bool shuffle{true};
    uint64_t seed{1337u};
    uint32_t prefetch_depth{2u};// 0 = synchronous; otherwise ring capacity
};

class DataLoader {
public:
    // The dataset must outlive the loader. Invalid configuration is reported by
    // status() and by every next()/start_epoch()/seek() call.
    explicit DataLoader(const Dataset &dataset, DataLoaderConfig config = {});
    ~DataLoader() noexcept;
    DataLoader(const DataLoader &) = delete;
    DataLoader &operator=(const DataLoader &) = delete;
    DataLoader(DataLoader &&) = delete;
    DataLoader &operator=(DataLoader &&) = delete;

    [[nodiscard]] Status start_epoch(uint64_t epoch);
    [[nodiscard]] Status seek(const DatasetCursor &cursor);
    // On success, has_batch (when nonnull) is false at end-of-epoch. The
    // one-argument form represents EOF with an empty batch whose batch_size=0.
    [[nodiscard]] Status next(TokenBatch &out, bool *has_batch = nullptr);
    void stop() noexcept;

    // Only consumed batches affect this snapshot; producer prefetch is hidden.
    [[nodiscard]] DatasetCursor cursor() const noexcept;
    [[nodiscard]] const DataLoaderConfig &config() const noexcept;
    [[nodiscard]] Status status() const;
    [[nodiscard]] bool packing_enabled() const noexcept;

private:
    struct Impl;
    luisa::unique_ptr<Impl> _impl;
};

}// namespace luisa::qwen::train
