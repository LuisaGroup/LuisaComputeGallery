// Test for the Qwen training host data pipeline.
// This test covers:
// - txt/JSONL/ChatML tokenization and assistant-only next-token loss masking
// - portable mmap .bin/.idx round-trips and corruption refusal
// - deterministic packing, padded fallback, cursor resume and async prefetch

#include "ut/ut.hpp"

#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "train/dataset.h"
#include "train/trainer.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace luisa::qwen::train;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

class EnvGuard {
public:
    EnvGuard(const char *name, const char *value) : _name{name} {
        if (const char *old = std::getenv(name)) {
            _old = old;
            _had_old = true;
        }
#ifdef _WIN32
        _putenv_s(name, value);
#else
        setenv(name, value, 1);
#endif
    }
    ~EnvGuard() {
#ifdef _WIN32
        _putenv_s(_name, _had_old ? _old.c_str() : "");
#else
        if (_had_old) { setenv(_name, _old.c_str(), 1); }
        else { unsetenv(_name); }
#endif
    }

private:
    const char *_name;
    luisa::string _old;
    bool _had_old{false};
};

class TempDirectory {
public:
    TempDirectory() {
        std::error_code ec;
        luisa::filesystem::remove_all(root, ec);
        luisa::filesystem::create_directories(root, ec);
    }
    ~TempDirectory() {
        std::error_code ec;
        luisa::filesystem::remove_all(root, ec);
    }
    [[nodiscard]] luisa::filesystem::path path(const char *name) const {
        return root / name;
    }

    const luisa::filesystem::path root{luisa::filesystem::path{".kimix_cache"} /
                                       "test_dataset_tmp"};
};

[[nodiscard]] bool write_text(const luisa::filesystem::path &path, const std::string &text) {
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.flush();
    return static_cast<bool>(out);
}

[[nodiscard]] luisa::vector<uint8_t> read_bytes(const luisa::filesystem::path &path) {
    std::ifstream in{path, std::ios::binary | std::ios::ate};
    if (!in) { return {}; }
    const auto end = in.tellg();
    if (end < 0) { return {}; }
    luisa::vector<uint8_t> bytes(static_cast<size_t>(end));
    in.seekg(0, std::ios::beg);
    if (!bytes.empty()) {
        in.read(reinterpret_cast<char *>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    }
    if (!in) { return {}; }
    return bytes;
}

[[nodiscard]] bool write_bytes(const luisa::filesystem::path &path,
                               const luisa::vector<uint8_t> &bytes) {
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    if (!bytes.empty()) {
        out.write(reinterpret_cast<const char *>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    out.flush();
    return static_cast<bool>(out);
}

void store_le64(luisa::vector<uint8_t> &bytes, size_t offset, uint64_t value) {
    for (uint32_t i = 0u; i < 8u; ++i) {
        bytes[offset + i] = static_cast<uint8_t>((value >> (8u * i)) & 0xffu);
    }
}

[[nodiscard]] DataLoaderConfig host_config(uint32_t batch_size = 1u,
                                           uint32_t seq_len = 8u) {
    DataLoaderConfig cfg;
    cfg.batch_size = batch_size;
    cfg.seq_len = seq_len;
    cfg.pad_token_id = 257;
    cfg.pack_sequences = false;
    cfg.shuffle = false;
    cfg.prefetch_depth = 0u;
    return cfg;
}

void expect_cursor_equal(const DatasetCursor &a, const DatasetCursor &b) {
    expect(a.epoch == b.epoch);
    expect(a.doc_position == b.doc_position);
    expect(a.batch_index == b.batch_index);
    expect(a.rng_state == b.rng_state);
    expect(a.token_offset == b.token_offset);
}

void expect_batch_equal(const TokenBatch &a, const TokenBatch &b) {
    expect(a.input_ids == b.input_ids);
    expect(a.labels == b.labels);
    expect(a.position_ids == b.position_ids);
    expect(a.doc_ids == b.doc_ids);
    expect(a.cu_seqlens == b.cu_seqlens);
    expect(a.batch_size == b.batch_size);
    expect(a.seq_len == b.seq_len);
}

struct Snapshot {
    TokenBatch batch;
    DatasetCursor cursor;
};

void collect_remaining(DataLoader &loader, luisa::vector<Snapshot> &out) {
    while (true) {
        TokenBatch batch;
        bool has_batch = false;
        auto status = loader.next(batch, &has_batch);
        expect(status.ok()) << status.message;
        if (!status.ok() || !has_batch) { break; }
        out.push_back(Snapshot{std::move(batch), loader.cursor()});
    }
}

void append_plain_bytes(TokenizedDocument &doc, luisa::string_view text, uint8_t mask) {
    for (const char c : text) {
        doc.tokens.push_back(static_cast<unsigned char>(c));
        doc.loss_mask.push_back(mask);
    }
}

void append_expected_turn(TokenizedDocument &doc, luisa::string_view role,
                          luisa::string_view content) {
    doc.tokens.push_back(258u);
    doc.loss_mask.push_back(0u);
    append_plain_bytes(doc, role, 0u);
    append_plain_bytes(doc, "\n", 0u);
    const bool assistant = role == "assistant";
    append_plain_bytes(doc, content, assistant ? 1u : 0u);
    doc.tokens.push_back(256u);
    doc.loss_mask.push_back(assistant ? 1u : 0u);
    append_plain_bytes(doc, "\n", 0u);
}

[[nodiscard]] luisa::vector<TokenizedDocument> packing_documents() {
    luisa::vector<TokenizedDocument> docs;
    for (uint32_t d = 0u; d < 10u; ++d) {
        TokenizedDocument doc;
        const uint32_t length = d % 3u == 0u ? 12u : (d % 3u == 1u ? 4u : 7u);
        for (uint32_t i = 0u; i < length; ++i) {
            doc.tokens.push_back(1u + d * 16u + i);
        }
        docs.emplace_back(std::move(doc));
    }
    return docs;
}

}// namespace

static auto test_qwen_train_dataset_registration = [] {
    "qwen_train_dataset_txt_shift"_test = [] {
        TempDirectory tmp;
        const auto path = tmp.path("corpus.txt");
        expect(write_text(path, "ab\n\n c\r\n"));
        const auto tok = TextTokenizer::byte_level();
        auto loaded = Dataset::load_txt(path, tok, true);
        expect(loaded.ok()) << loaded.status.message;
        if (!loaded.ok()) { return; }
        const auto &dataset = *loaded.value;
        expect(dataset.size() == 2u);
        TokenizedDocument doc;
        expect(dataset.read_document(0u, doc).ok());
        expect(doc.tokens == luisa::vector<uint32_t>{97u, 98u, 256u});
        expect(dataset.read_document(1u, doc).ok());
        expect(doc.tokens == luisa::vector<uint32_t>{32u, 99u, 256u});
        expect(!dataset.read_document(2u, doc).ok());
        expect(!Dataset::load_txt(tmp.path("missing.txt"), tok).ok());
        expect(write_text(tmp.path("empty.txt"), "\n\r\n"));
        expect(!Dataset::load_txt(tmp.path("empty.txt"), tok).ok());

        auto cfg = host_config(1u, 3u);
        DataLoader loader{dataset, cfg};
        TokenBatch batch;
        bool has_batch = false;
        auto status = loader.next(batch, &has_batch);
        expect(status.ok()) << status.message;
        expect(has_batch);
        expect(batch.input_ids == luisa::vector<int32_t>{97, 98, 257});
        expect(batch.labels == luisa::vector<int32_t>{98, 256, -100});
        expect(batch.position_ids == luisa::vector<int32_t>{0, 1, 2});
        expect(batch.doc_ids == luisa::vector<int32_t>{0, 0, 0});
        expect(batch.cu_seqlens == luisa::vector<int32_t>{0, 2, 3});
    };

    "qwen_train_dataset_jsonl_text_and_tokens"_test = [] {
        TempDirectory tmp;
        const auto path = tmp.path("records.jsonl");
        expect(write_text(path,
                          "{\"text\":\"A\"}\n"
                          "{\"input_ids\":[1,2,3],\"labels\":[-100,2,3]}\n"
                          "{\"tokens\":[7,8]}\n"));
        const auto tok = TextTokenizer::byte_level();
        auto loaded = Dataset::load_jsonl(path, tok, true);
        expect(loaded.ok()) << loaded.status.message;
        if (!loaded.ok()) { return; }
        expect(loaded.value->size() == 3u);
        TokenizedDocument doc;
        expect(loaded.value->read_document(0u, doc).ok());
        expect(doc.tokens == luisa::vector<uint32_t>{65u, 256u});
        expect(doc.loss_mask.empty());
        expect(loaded.value->read_document(1u, doc).ok());
        expect(doc.tokens == luisa::vector<uint32_t>{1u, 2u, 3u, 256u});
        expect(doc.loss_mask == luisa::vector<uint8_t>{0u, 1u, 1u, 1u});
        expect(loaded.value->read_document(2u, doc).ok());
        expect(doc.tokens == luisa::vector<uint32_t>{7u, 8u, 256u});
        expect(doc.loss_mask.empty());
    };

    "qwen_train_dataset_chatml_assistant_only_mask"_test = [] {
        TempDirectory tmp;
        const auto path = tmp.path("chat.jsonl");
        expect(write_text(
            path,
            "{\"messages\":["
            "{\"role\":\"system\",\"content\":\"S\"},"
            "{\"role\":\"user\",\"content\":\"U1\"},"
            "{\"role\":\"assistant\",\"content\":\"A1\"},"
            "{\"role\":\"user\",\"content\":\"U2\"},"
            "{\"role\":\"assistant\",\"content\":\"A2\"}"
            "]}\n"));
        const auto tok = TextTokenizer::byte_level();
        auto loaded = Dataset::load_jsonl(path, tok, false);
        expect(loaded.ok()) << loaded.status.message;
        if (!loaded.ok()) { return; }
        TokenizedDocument actual;
        expect(loaded.value->read_document(0u, actual).ok());
        TokenizedDocument expected;
        append_expected_turn(expected, "system", "S");
        append_expected_turn(expected, "user", "U1");
        append_expected_turn(expected, "assistant", "A1");
        append_expected_turn(expected, "user", "U2");
        append_expected_turn(expected, "assistant", "A2");
        expect(actual.tokens == expected.tokens);
        expect(actual.loss_mask == expected.loss_mask);
        expect(actual.loss_mask.size() == actual.tokens.size());

        auto cfg = host_config(1u, static_cast<uint32_t>(actual.tokens.size() - 1u));
        DataLoader loader{*loaded.value, cfg};
        TokenBatch batch;
        bool has_batch = false;
        expect(loader.next(batch, &has_batch).ok());
        expect(has_batch);
        expect(batch.labels.size() + 1u == actual.tokens.size());
        bool mask_correct = true;
        for (size_t i = 0u; i < batch.labels.size(); ++i) {
            const auto wanted = actual.loss_mask[i + 1u] != 0u
                                    ? static_cast<int32_t>(actual.tokens[i + 1u])
                                    : -100;
            if (batch.input_ids[i] != static_cast<int32_t>(actual.tokens[i]) ||
                batch.labels[i] != wanted) {
                mask_correct = false;
                break;
            }
        }
        expect(mask_correct) << "every shifted prompt/header target must be -100";
    };

    "qwen_train_dataset_jsonl_fail_closed"_test = [] {
        TempDirectory tmp;
        const auto tok = TextTokenizer::byte_level();
        const std::array<std::string, 6> bad{
            "{not json\n",
            "{\"text\":3}\n",
            "{\"messages\":[{\"role\":3,\"content\":\"x\"}]}\n",
            "{\"unknown\":[]}\n",
            "{\"input_ids\":[1,-2]}\n",
            "{\"input_ids\":[1,2],\"labels\":[2,-100]}\n"};
        for (size_t i = 0u; i < bad.size(); ++i) {
            const auto path = tmp.path("bad.jsonl");
            expect(write_text(path, bad[i]));
            auto loaded = Dataset::load_jsonl(path, tok);
            expect(!loaded.ok());
            expect(loaded.status.code == StatusCode::invalid_argument);
        }
    };

    "qwen_train_dataset_mmap_roundtrip_and_corruption"_test = [] {
        TempDirectory tmp;
        const auto bin = tmp.path("tokens.bin");
        const auto idx = tmp.path("tokens.idx");
        luisa::vector<luisa::vector<uint32_t>> docs{
            {1u, 2u, 3u}, {}, {4u, 5u}};
        expect(write_bin_idx_dataset(
                   bin, idx, luisa::span<const luisa::vector<uint32_t>>{docs.data(), docs.size()})
                   .ok());
        auto loaded = Dataset::load_bin_idx(bin, idx);
        expect(loaded.ok()) << loaded.status.message;
        if (!loaded.ok()) { return; }
        expect(loaded.value->size() == 3u);
        for (size_t i = 0u; i < docs.size(); ++i) {
            TokenizedDocument doc;
            expect(loaded.value->read_document(i, doc).ok());
            expect(doc.tokens == docs[i]);
            expect(doc.loss_mask.empty());
        }

        auto bytes = read_bytes(idx);
        expect(bytes.size() == 48u);
        auto bad = bytes;
        bad[0] = static_cast<uint8_t>('X');
        expect(write_bytes(tmp.path("bad_magic.idx"), bad));
        auto rejected = Dataset::load_bin_idx(bin, tmp.path("bad_magic.idx"));
        expect(!rejected.ok());
        expect(rejected.status.code == StatusCode::invalid_argument);

        bad = bytes;
        bad.resize(bytes.size() - 1u);
        expect(write_bytes(tmp.path("truncated.idx"), bad));
        expect(!Dataset::load_bin_idx(bin, tmp.path("truncated.idx")).ok());

        bad = bytes;
        store_le64(bad, 24u, 4u);// offset[1] > offset[2] == 3
        expect(write_bytes(tmp.path("nonmonotonic.idx"), bad));
        expect(!Dataset::load_bin_idx(bin, tmp.path("nonmonotonic.idx")).ok());

        bad = bytes;
        store_le64(bad, 40u, 6u);// five tokens exist, offset[3] == 6
        expect(write_bytes(tmp.path("out_of_range.idx"), bad));
        expect(!Dataset::load_bin_idx(bin, tmp.path("out_of_range.idx")).ok());

        expect(write_text(tmp.path("odd.bin"), "abc"));
        expect(!Dataset::load_bin_idx(tmp.path("odd.bin"), idx).ok());
        expect(!Dataset::load_bin_idx(tmp.path("missing.bin"), idx).ok());
    };

    "qwen_train_dataset_sample_packing"_test = [] {
        EnvGuard packed_attention{"QWEN_TRAIN_PACKED_ATTN", "1"};
        luisa::vector<TokenizedDocument> docs(2u);
        docs[0].tokens = {10u, 11u, 12u};
        docs[1].tokens = {20u, 21u, 22u};
        auto dataset = Dataset::from_documents(std::move(docs));
        expect(dataset.ok());
        if (!dataset.ok()) { return; }
        auto cfg = host_config(1u, 4u);
        cfg.pack_sequences = true;
        DataLoader loader{*dataset.value, cfg};
        TokenBatch batch;
        bool has_batch = false;
        expect(loader.next(batch, &has_batch).ok());
        expect(has_batch);
        expect(batch.input_ids == luisa::vector<int32_t>{10, 11, 20, 21});
        expect(batch.labels == luisa::vector<int32_t>{11, 12, 21, 22});
        expect(batch.position_ids == luisa::vector<int32_t>{0, 1, 0, 1});
        expect(batch.doc_ids == luisa::vector<int32_t>{0, 0, 1, 1});
        expect(batch.cu_seqlens == luisa::vector<int32_t>{0, 2, 4});
        expect(batch.labels[1] == 12 && batch.labels[1] != 20)
            << "document A must never predict document B's first token";

        luisa::vector<TokenizedDocument> long_docs(1u);
        long_docs[0].tokens = {1u, 2u, 3u, 4u, 5u, 6u, 7u};
        auto long_dataset = Dataset::from_documents(std::move(long_docs));
        expect(long_dataset.ok());
        if (!long_dataset.ok()) { return; }
        DataLoader long_loader{*long_dataset.value, cfg};
        expect(long_loader.next(batch, &has_batch).ok());
        expect(batch.input_ids == luisa::vector<int32_t>{1, 2, 3, 4});
        expect(batch.labels == luisa::vector<int32_t>{2, 3, 4, 5});
        expect(long_loader.cursor().token_offset == 4u);
        expect(long_loader.next(batch, &has_batch).ok());
        expect(batch.input_ids == luisa::vector<int32_t>{5, 6, 257, 257});
        expect(batch.labels == luisa::vector<int32_t>{6, 7, -100, -100});
        expect(batch.position_ids == luisa::vector<int32_t>{0, 1, 0, 0});
    };

    "qwen_train_dataset_packed_attention_kill_switch"_test = [] {
        luisa::vector<TokenizedDocument> docs(2u);
        docs[0].tokens = {10u, 11u, 12u};
        docs[1].tokens = {20u, 21u, 22u};
        auto dataset = Dataset::from_documents(std::move(docs));
        expect(dataset.ok());
        if (!dataset.ok()) { return; }
        EnvGuard disable_packing{"QWEN_TRAIN_PACKED_ATTN", "0"};
        auto cfg = host_config(2u, 4u);
        cfg.pack_sequences = true;
        DataLoader loader{*dataset.value, cfg};
        expect(!loader.packing_enabled());
        TokenBatch batch;
        bool has_batch = false;
        expect(loader.next(batch, &has_batch).ok());
        expect(has_batch);
        expect(batch.input_ids == luisa::vector<int32_t>{10, 11, 257, 257,
                                                         20, 21, 257, 257});
        expect(batch.labels == luisa::vector<int32_t>{11, 12, -100, -100,
                                                      21, 22, -100, -100});
        expect(batch.position_ids == luisa::vector<int32_t>{0, 1, 2, 3, 0, 1, 2, 3});
        expect(batch.doc_ids == luisa::vector<int32_t>{0, 0, 0, 0, 1, 1, 1, 1});
        expect(batch.cu_seqlens == luisa::vector<int32_t>{0, 2, 4, 6, 8});
    };

    "qwen_train_dataset_splitmix64_determinism"_test = [] {
        uint64_t state = 0u;
        expect(splitmix64_next(state) == 0xe220a8397b1dcdafull);
        const auto a = deterministic_epoch_permutation(64u, 1337u, 4u);
        const auto b = deterministic_epoch_permutation(64u, 1337u, 4u);
        const auto other_epoch = deterministic_epoch_permutation(64u, 1337u, 5u);
        const auto other_seed = deterministic_epoch_permutation(64u, 1338u, 4u);
        expect(a == b);
        expect(a != other_epoch);
        expect(a != other_seed);
        bool identity = true;
        for (size_t i = 0u; i < a.size(); ++i) {
            if (a[i] >= a.size()) { identity = false; }
        }
        expect(identity);

        auto docs = packing_documents();
        auto dataset = Dataset::from_documents(std::move(docs));
        expect(dataset.ok());
        if (!dataset.ok()) { return; }
        auto cfg = host_config(2u, 5u);
        cfg.pack_sequences = true;
        cfg.shuffle = true;
        DataLoader first{*dataset.value, cfg};
        DataLoader second{*dataset.value, cfg};
        luisa::vector<Snapshot> x;
        luisa::vector<Snapshot> y;
        expect(first.start_epoch(7u).ok());
        expect(second.start_epoch(7u).ok());
        collect_remaining(first, x);
        collect_remaining(second, y);
        expect(x.size() == y.size() && !x.empty());
        const auto count = std::min(x.size(), y.size());
        for (size_t i = 0u; i < count; ++i) {
            expect_batch_equal(x[i].batch, y[i].batch);
            expect_cursor_equal(x[i].cursor, y[i].cursor);
        }
    };

    "qwen_train_dataset_mid_epoch_cursor_resume"_test = [] {
        EnvGuard packed_attention{"QWEN_TRAIN_PACKED_ATTN", "1"};
        auto docs = packing_documents();
        auto dataset = Dataset::from_documents(std::move(docs));
        expect(dataset.ok());
        if (!dataset.ok()) { return; }
        auto cfg = host_config(2u, 5u);
        cfg.pack_sequences = true;
        cfg.shuffle = true;
        cfg.seed = 0x12345678u;
        DataLoader uninterrupted{*dataset.value, cfg};
        expect(uninterrupted.start_epoch(2u).ok());
        for (uint32_t i = 0u; i < 2u; ++i) {
            TokenBatch batch;
            bool has_batch = false;
            expect(uninterrupted.next(batch, &has_batch).ok());
            expect(has_batch);
        }
        const auto saved = uninterrupted.cursor();
        expect(saved.batch_index == 2u);
        luisa::vector<Snapshot> expected;
        collect_remaining(uninterrupted, expected);
        expect(!expected.empty());

        DataLoader resumed{*dataset.value, cfg};
        expect(resumed.seek(saved).ok());
        expect_cursor_equal(resumed.cursor(), saved);
        luisa::vector<Snapshot> actual;
        collect_remaining(resumed, actual);
        expect(actual.size() == expected.size());
        const auto count = std::min(actual.size(), expected.size());
        for (size_t i = 0u; i < count; ++i) {
            expect_batch_equal(actual[i].batch, expected[i].batch);
            expect_cursor_equal(actual[i].cursor, expected[i].cursor);
        }
    };

    "qwen_train_dataset_async_prefetch_bit_identical"_test = [] {
        EnvGuard packed_attention{"QWEN_TRAIN_PACKED_ATTN", "1"};
        auto docs = packing_documents();
        auto dataset = Dataset::from_documents(std::move(docs));
        expect(dataset.ok());
        if (!dataset.ok()) { return; }
        auto sync_cfg = host_config(2u, 5u);
        sync_cfg.pack_sequences = true;
        sync_cfg.shuffle = true;
        sync_cfg.seed = 99u;
        auto async_cfg = sync_cfg;
        async_cfg.prefetch_depth = 2u;
        DataLoader synchronous{*dataset.value, sync_cfg};
        DataLoader asynchronous{*dataset.value, async_cfg};
        size_t compared = 0u;
        for (uint64_t epoch = 0u; epoch < 3u; ++epoch) {
            expect(synchronous.start_epoch(epoch).ok());
            expect(asynchronous.start_epoch(epoch).ok());
            expect_cursor_equal(synchronous.cursor(), asynchronous.cursor());
            while (true) {
                TokenBatch a;
                TokenBatch b;
                bool has_a = false;
                bool has_b = false;
                const auto sa = synchronous.next(a, &has_a);
                const auto sb = asynchronous.next(b, &has_b);
                expect(sa.ok()) << sa.message;
                expect(sb.ok()) << sb.message;
                if (!sa.ok() || !sb.ok()) { break; }
                expect(has_a == has_b);
                expect_cursor_equal(synchronous.cursor(), asynchronous.cursor());
                if (!has_a || !has_b) { break; }
                expect_batch_equal(a, b);
                ++compared;
            }
        }
        expect(compared > 10u);

        // Repeatedly seek and destroy while a worker has queued work. The saved
        // cursor names a real mid-epoch position from a synchronous run.
        expect(synchronous.start_epoch(4u).ok());
        TokenBatch ignored;
        bool has = false;
        expect(synchronous.next(ignored, &has).ok() && has);
        const auto saved = synchronous.cursor();
        TokenBatch expected;
        expect(synchronous.next(expected, &has).ok() && has);
        for (uint32_t i = 0u; i < 12u; ++i) {
            DataLoader rapid{*dataset.value, async_cfg};
            expect(rapid.seek(saved).ok());
            TokenBatch actual;
            bool actual_has = false;
            expect(rapid.next(actual, &actual_has).ok());
            expect(actual_has);
            expect_batch_equal(actual, expected);
        }
    };
    return 0;
}();

int main(int argc, char *argv[]) {
    std::error_code ec;
    luisa::filesystem::remove_all(
        luisa::filesystem::path{".kimix_cache"} / "test_dataset_tmp", ec);
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    luisa::filesystem::remove_all(
        luisa::filesystem::path{".kimix_cache"} / "test_dataset_tmp", ec);
}
