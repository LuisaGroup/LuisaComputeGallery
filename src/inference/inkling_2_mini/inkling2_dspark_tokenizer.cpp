// Inkling-2-Mini DSpark drafter -- GGUF BPE tokenizer adapter.
#include "inference/inkling_2_mini/inkling2_dspark_tokenizer.h"

#include <cstdio>
#include <cstdlib>

#include <yyjson.h>

namespace luisa::inkling2
{

namespace
{

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

struct MutJson
{
    yyjson_mut_doc *doc{nullptr};
    MutJson() noexcept : doc{yyjson_mut_doc_new(nullptr)} {}
    ~MutJson() noexcept
    {
        if (doc != nullptr) { yyjson_mut_doc_free(doc); }
    }
    MutJson(const MutJson &) = delete;
    MutJson &operator=(const MutJson &) = delete;
};

// GPT-2 bytes_to_unicode: byte -> vocab code point.
[[nodiscard]] uint32_t byte_to_cp(uint8_t b) noexcept
{
    const bool printable = (b >= 0x21u && b <= 0x7eu) || (b >= 0xa1u && b <= 0xacu) ||
                           (b >= 0xaeu && b <= 0xffu);
    if (printable) { return b; }
    uint32_t offset = 0;
    for (uint32_t k = 0; k < b; ++k)
    {
        const auto kb = static_cast<uint8_t>(k);
        const bool kp = (kb >= 0x21u && kb <= 0x7eu) || (kb >= 0xa1u && kb <= 0xacu) ||
                        (kb >= 0xaeu && kb <= 0xffu);
        if (!kp) { offset += 1; }
    }
    return 256u + offset;
}

void append_cp(luisa::string &out, uint32_t cp)
{
    if (cp < 0x80u)
    {
        out.push_back(static_cast<char>(cp));
    }
    else if (cp < 0x800u)
    {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    else
    {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

[[nodiscard]] bool is_special_piece(luisa::string_view piece) noexcept
{
    return piece.size() >= 4u && piece.substr(0, 2) == "<|" &&
           piece.substr(piece.size() - 2u) == "|>";
}

[[nodiscard]] bool contains_special_marker(luisa::string_view text) noexcept
{
    static constexpr luisa::string_view markers[] = {
        "<|message_", "<|content_", "<|end_message", "<|begin_", "<|unused"};
    for (const auto marker : markers)
    {
        if (text.find(marker) != luisa::string_view::npos) { return true; }
    }
    return false;
}

}// namespace

DsparkTokenizer::~DsparkTokenizer() noexcept = default;

Result<luisa::string> DsparkTokenizer::synthesize_tokenizer_json(
    const luisa::inference::GgufReader &gguf) noexcept
{
    using R = Result<luisa::string>;
    const auto model = gguf.meta_string("tokenizer.ggml.model");
    const auto pre = gguf.meta_string("tokenizer.ggml.pre");
    if (!model.has_value() || *model != "gpt2")
    {
        return R::failure(err(StatusCode::unsupported,
                              "tokenizer.ggml.model is not 'gpt2' (byte-level BPE only)",
                              luisa::string{model.value_or("<missing>")}));
    }
    if (!pre.has_value() || *pre != "inkling2")
    {
        return R::failure(err(StatusCode::unsupported,
                              "tokenizer.ggml.pre is not 'inkling2'",
                              luisa::string{pre.value_or("<missing>")}));
    }
    auto tokens = gguf.meta_string_array("tokenizer.ggml.tokens");
    if (!tokens.ok()) { return R::failure(tokens.status); }
    auto merges = gguf.meta_string_array("tokenizer.ggml.merges");
    if (!merges.ok()) { return R::failure(merges.status); }
    const auto types = gguf.meta_array("tokenizer.ggml.token_type");
    if (!types.has_value() || types->size() != tokens.value->size())
    {
        return R::failure(err(StatusCode::invalid_argument,
                              "token_type count does not match token count"));
    }
    MutJson mj;
    if (mj.doc == nullptr)
    {
        return R::failure(err(StatusCode::out_of_memory, "cannot allocate tokenizer JSON"));
    }
    auto *doc = mj.doc;
    auto *root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_str(doc, root, "version", "1.0");
    yyjson_mut_obj_add_null(doc, root, "truncation");
    yyjson_mut_obj_add_null(doc, root, "padding");
    yyjson_mut_obj_add_null(doc, root, "normalizer");
    // added_tokens: every CONTROL / USER_DEFINED / UNUSED <|...|> piece.
    auto *added = yyjson_mut_arr(doc);
    for (size_t id = 0; id < tokens.value->size(); ++id)
    {
        const auto &piece = (*tokens.value)[id];
        const auto type = (*types)[id].i64;
        const bool special = type == 3 || type == 4 || (type == 5 && is_special_piece(piece));
        if (!special) { continue; }
        auto *e = yyjson_mut_obj(doc);
        yyjson_mut_obj_add_uint(doc, e, "id", id);
        yyjson_mut_obj_add_strncpy(doc, e, "content", piece.data(), piece.size());
        yyjson_mut_obj_add_bool(doc, e, "single_word", false);
        yyjson_mut_obj_add_bool(doc, e, "lstrip", false);
        yyjson_mut_obj_add_bool(doc, e, "rstrip", false);
        yyjson_mut_obj_add_bool(doc, e, "normalized", false);
        yyjson_mut_obj_add_bool(doc, e, "special", true);
        yyjson_mut_arr_append(added, e);
    }
    yyjson_mut_obj_add(root, yyjson_mut_str(doc, "added_tokens"), added);
    // post_processor: ByteLevel, no automatic BOS/EOS.
    auto *post = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_str(doc, post, "type", "ByteLevel");
    yyjson_mut_obj_add_bool(doc, post, "add_prefix_space", false);
    yyjson_mut_obj_add_bool(doc, post, "trim_offsets", false);
    yyjson_mut_obj_add_bool(doc, post, "use_regex", false);
    yyjson_mut_obj_add(root, yyjson_mut_str(doc, "post_processor"), post);
    // pre_tokenizer: the exact GPT-2 Split pattern + ByteLevel (the in-tree
    // matcher implements precisely this pattern).
    auto *pre_obj = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_str(doc, pre_obj, "type", "Sequence");
    auto *pretoks = yyjson_mut_arr(doc);
    auto *split = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_str(doc, split, "type", "Split");
    auto *pattern = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_str(doc, pattern, "Regex",
                           "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+");
    yyjson_mut_obj_add(split, yyjson_mut_str(doc, "pattern"), pattern);
    yyjson_mut_obj_add_str(doc, split, "behavior", "Isolated");
    yyjson_mut_obj_add_bool(doc, split, "invert", false);
    yyjson_mut_arr_append(pretoks, split);
    auto *byte_level = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_str(doc, byte_level, "type", "ByteLevel");
    yyjson_mut_obj_add_bool(doc, byte_level, "add_prefix_space", false);
    yyjson_mut_obj_add_bool(doc, byte_level, "trim_offsets", false);
    yyjson_mut_obj_add_bool(doc, byte_level, "use_regex", true);
    yyjson_mut_arr_append(pretoks, byte_level);
    yyjson_mut_obj_add(pre_obj, yyjson_mut_str(doc, "pretokenizers"), pretoks);
    yyjson_mut_obj_add(root, yyjson_mut_str(doc, "pre_tokenizer"), pre_obj);
    // model: BPE with the GPT-2 byte codec, the exact vocab and merges.
    auto *model_obj = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_str(doc, model_obj, "type", "BPE");
    yyjson_mut_obj_add_null(doc, model_obj, "dropout");
    yyjson_mut_obj_add_null(doc, model_obj, "unk_token");
    yyjson_mut_obj_add_null(doc, model_obj, "continuing_subword_prefix");
    yyjson_mut_obj_add_null(doc, model_obj, "end_of_word_suffix");
    yyjson_mut_obj_add_bool(doc, model_obj, "fuse_unk", false);
    yyjson_mut_obj_add_bool(doc, model_obj, "ignore_merges", false);
    auto *byte_encoder = yyjson_mut_obj(doc);
    auto *byte_decoder = yyjson_mut_obj(doc);
    for (uint32_t b = 0; b < 256u; ++b)
    {
        luisa::string piece;
        append_cp(piece, byte_to_cp(static_cast<uint8_t>(b)));
        char key[8];
        std::snprintf(key, sizeof(key), "%u", b);
        yyjson_mut_obj_add_strncpy(doc, byte_encoder, key, piece.data(), piece.size());
        auto *dec_key = yyjson_mut_strncpy(doc, piece.data(), piece.size());
        auto *dec_val = yyjson_mut_uint(doc, b);
        if (dec_key == nullptr || dec_val == nullptr ||
            !yyjson_mut_obj_add(byte_decoder, dec_key, dec_val))
        {
            return R::failure(err(StatusCode::out_of_memory, "cannot build byte-decoder JSON"));
        }
    }
    yyjson_mut_obj_add(model_obj, yyjson_mut_str(doc, "byte_encoder"), byte_encoder);
    yyjson_mut_obj_add(model_obj, yyjson_mut_str(doc, "byte_decoder"), byte_decoder);
    auto *vocab_obj = yyjson_mut_obj(doc);
    for (size_t id = 0; id < tokens.value->size(); ++id)
    {
        const auto &piece = (*tokens.value)[id];
        auto *key = yyjson_mut_strncpy(doc, piece.data(), piece.size());
        auto *val = yyjson_mut_uint(doc, id);
        if (key == nullptr || val == nullptr || !yyjson_mut_obj_add(vocab_obj, key, val))
        {
            return R::failure(err(StatusCode::out_of_memory, "cannot build vocab JSON"));
        }
    }
    yyjson_mut_obj_add(model_obj, yyjson_mut_str(doc, "vocab"), vocab_obj);
    auto *merges_arr = yyjson_mut_arr(doc);
    for (const auto &m : *merges.value)
    {
        yyjson_mut_arr_add_strncpy(doc, merges_arr, m.data(), m.size());
    }
    yyjson_mut_obj_add(model_obj, yyjson_mut_str(doc, "merges"), merges_arr);
    yyjson_mut_obj_add(root, yyjson_mut_str(doc, "model"), model_obj);
    // decoder: ByteLevel.
    auto *decoder = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_str(doc, decoder, "type", "ByteLevel");
    yyjson_mut_obj_add(root, yyjson_mut_str(doc, "decoder"), decoder);

    size_t json_len = 0;
    char *json_text = yyjson_mut_write(doc, YYJSON_WRITE_NOFLAG, &json_len);
    if (json_text == nullptr)
    {
        return R::failure(err(StatusCode::out_of_memory, "cannot serialize tokenizer JSON"));
    }
    luisa::string json(json_text, json_len);
    std::free(json_text);
    return R::success(std::move(json));
}

Result<DsparkTokenizer::Ptr> DsparkTokenizer::parse(luisa::string_view tokenizer_json,
                                                    uint32_t eos_id, uint32_t pad_id) noexcept
{
    using R = Result<Ptr>;
    auto parsed = luisa::inference::Tokenizer::parse(tokenizer_json);
    if (!parsed.ok()) { return R::failure(parsed.status); }
    Ptr tokenizer{new (luisa::allocate_with_allocator<DsparkTokenizer>()) DsparkTokenizer{}};
    tokenizer->_tokenizer = std::move(*parsed.value);
    tokenizer->_eos_id = eos_id;
    tokenizer->_pad_id = pad_id;
    return R::success(std::move(tokenizer));
}

Result<DsparkTokenizer::Ptr> DsparkTokenizer::load(const DsparkModel &model) noexcept
{
    using R = Result<Ptr>;
    auto json = synthesize_tokenizer_json(model.gguf());
    if (!json.ok()) { return R::failure(json.status); }
    return parse(*json.value, model.geometry().eos_id, model.geometry().pad_id);
}

uint32_t DsparkTokenizer::vocab_size() const noexcept
{
    return _tokenizer != nullptr ? _tokenizer->vocab_size() : 0u;
}

bool DsparkTokenizer::is_stop_token(uint32_t id) const noexcept
{
    return id == _eos_id || id == _pad_id;
}

bool DsparkTokenizer::is_special(uint32_t id) const noexcept
{
    if (is_stop_token(id)) { return true; }
    if (_tokenizer == nullptr) { return false; }
    for (const auto &added : _tokenizer->added_tokens())
    {
        if (added.id == id) { return added.special; }
    }
    return false;
}

Result<luisa::vector<uint32_t>> DsparkTokenizer::encode(luisa::string_view text) const
{
    if (_tokenizer == nullptr)
    {
        return Result<luisa::vector<uint32_t>>::failure(
            err(StatusCode::internal_error, "tokenizer not loaded"));
    }
    return _tokenizer->encode(text, false);
}

Result<luisa::string> DsparkTokenizer::decode(luisa::span<const uint32_t> ids,
                                              bool skip_special_tokens) const
{
    if (_tokenizer == nullptr)
    {
        return Result<luisa::string>::failure(
            err(StatusCode::internal_error, "tokenizer not loaded"));
    }
    return _tokenizer->decode(ids, skip_special_tokens, true);
}

Result<luisa::vector<uint32_t>> DsparkTokenizer::chat_prompt_ids(
    luisa::string_view user_prompt, Inkling2ReasoningEffort effort) const
{
    using R = Result<luisa::vector<uint32_t>>;
    if (contains_special_marker(user_prompt))
    {
        return R::failure(err(StatusCode::invalid_argument,
                              "the prompt contains a raw special-token marker"));
    }
    // Mirror of the shipped Jinja template (single user turn, no tools):
    // effort system message, user text message, model header.
    luisa::string text;
    text += "<|message_system|><|content_text|>Thinking effort level: ";
    const float value = inkling2_reasoning_effort_value(effort);
    if (value == 0.0f)
    {
        text += "0";
    }
    else
    {
        char buffer[16];
        std::snprintf(buffer, sizeof(buffer), "%g", static_cast<double>(value));
        text += buffer;
    }
    text += "<|end_message|>";
    text += "<|message_user|><|content_text|>";
    text += user_prompt;
    text += "<|end_message|>";
    text += "<|message_model|>";
    return encode(text);
}

}// namespace luisa::inkling2
