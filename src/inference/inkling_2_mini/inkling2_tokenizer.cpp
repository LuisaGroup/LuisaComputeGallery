// Inkling-2-Mini -- tokenizer + chat wrapper implementation.
#include "inference/inkling_2_mini/inkling2_tokenizer.h"

#include <cmath>

#include "inference/common/gguf_bpe_tokenizer.h"

namespace luisa::inkling2
{

namespace
{

[[nodiscard]] Status err_tok(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

// The Inkling-2 special-token surface this text-only build understands.
constexpr luisa::string_view kSpecialPrefix = "<|";
constexpr luisa::string_view kUserMarker = "<|message_user|>";
constexpr luisa::string_view kAssistantMarker = "<|message_assistant|>";
constexpr luisa::string_view kEndMessage = "<|end_message|>";
constexpr luisa::string_view kModelEndSampling = "<|content_model_end_sampling|>";

[[nodiscard]] bool contains_special_marker(luisa::string_view text) noexcept
{
    static constexpr luisa::string_view markers[] = {
        "<|message_", "<|content_", "<|end_message", "<|begin_", "<|end_"};
    for (const auto marker : markers)
    {
        if (text.find(marker) != luisa::string_view::npos)
        {
            return true;
        }
    }
    return false;
}

}// namespace

luisa::string_view inkling2_reasoning_effort_name(Inkling2ReasoningEffort effort) noexcept
{
    switch (effort)
    {
        case Inkling2ReasoningEffort::none: return "none";
        case Inkling2ReasoningEffort::minimal: return "minimal";
        case Inkling2ReasoningEffort::low: return "low";
        case Inkling2ReasoningEffort::medium: return "medium";
        case Inkling2ReasoningEffort::high: return "high";
        case Inkling2ReasoningEffort::xhigh: return "xhigh";
        case Inkling2ReasoningEffort::max: return "max";
    }
    return "unknown";
}

Result<Inkling2ReasoningEffort> parse_inkling2_reasoning_effort(luisa::string_view name) noexcept
{
    if (name == "none") { return Result<Inkling2ReasoningEffort>::success(Inkling2ReasoningEffort::none); }
    if (name == "minimal") { return Result<Inkling2ReasoningEffort>::success(Inkling2ReasoningEffort::minimal); }
    if (name == "low") { return Result<Inkling2ReasoningEffort>::success(Inkling2ReasoningEffort::low); }
    if (name == "medium") { return Result<Inkling2ReasoningEffort>::success(Inkling2ReasoningEffort::medium); }
    if (name == "high") { return Result<Inkling2ReasoningEffort>::success(Inkling2ReasoningEffort::high); }
    if (name == "xhigh") { return Result<Inkling2ReasoningEffort>::success(Inkling2ReasoningEffort::xhigh); }
    if (name == "max") { return Result<Inkling2ReasoningEffort>::success(Inkling2ReasoningEffort::max); }
    return Result<Inkling2ReasoningEffort>::failure(
        err_tok(StatusCode::invalid_argument,
                "unknown reasoning effort (none|minimal|low|medium|high|xhigh|max)",
                luisa::string{name}));
}

float inkling2_reasoning_effort_value(Inkling2ReasoningEffort effort) noexcept
{
    switch (effort)
    {
        case Inkling2ReasoningEffort::none: return 0.0f;
        case Inkling2ReasoningEffort::minimal: return 0.1f;
        case Inkling2ReasoningEffort::low: return 0.2f;
        case Inkling2ReasoningEffort::medium: return 0.7f;
        case Inkling2ReasoningEffort::high: return 0.9f;
        case Inkling2ReasoningEffort::xhigh: return 0.99f;
        case Inkling2ReasoningEffort::max: return 0.99f;
    }
    return 0.0f;
}

Inkling2Tokenizer::~Inkling2Tokenizer() noexcept = default;

Result<Inkling2Tokenizer::Ptr> Inkling2Tokenizer::create_mock(const Inkling2Geometry &geometry) noexcept
{
    using R = Result<Ptr>;
    if (auto s = geometry.validate(); !s.ok())
    {
        return R::failure(s);
    }
    Ptr tokenizer{new (luisa::allocate_with_allocator<Inkling2Tokenizer>()) Inkling2Tokenizer{}};
    tokenizer->_geometry = geometry;
    tokenizer->_mock = true;
    tokenizer->_vocab_size = geometry.vocab_size_unpadded;
    tokenizer->_eos_id = geometry.eos_token_id;
    tokenizer->_pad_id = geometry.pad_token_id;
    tokenizer->_pieces.resize(geometry.vocab_size_unpadded);
    // 0..255 are the raw byte tokens; the rest are deterministic printable
    // placeholders so encode()/decode() round-trip arbitrary UTF-8 text.
    for (uint32_t i = 0u; i < geometry.vocab_size_unpadded; ++i)
    {
        if (i < 256u)
        {
            tokenizer->_pieces[i] = luisa::string(1u, static_cast<char>(i));
        }
        else
        {
            tokenizer->_pieces[i] = luisa::string{"<tok"} + std::to_string(i).c_str() + ">";
        }
    }
    return R::success(std::move(tokenizer));
}

Result<Inkling2Tokenizer::Ptr> Inkling2Tokenizer::load_from_gguf(Inkling2Model &model) noexcept
{
    using R = Result<Ptr>;
    Ptr tokenizer{new (luisa::allocate_with_allocator<Inkling2Tokenizer>()) Inkling2Tokenizer{}};
    tokenizer->_geometry = model.geometry();
    tokenizer->_mock = false;
    tokenizer->_vocab_size = model.geometry().vocab_size_unpadded;
    tokenizer->_eos_id = model.geometry().eos_token_id;
    tokenizer->_pad_id = model.geometry().pad_token_id;
    // The common GGUF BPE loader validates the vocabulary family; a checkpoint
    // outside the families it understands fails closed here instead of tokenizing
    // with a different pre-tokenizer.
    auto bpe = luisa::inference::QwenTokenizer::load(model.gguf(), model.geometry().vocab_size_unpadded);
    if (!bpe.ok())
    {
        return R::failure(Status::error(
            StatusCode::unsupported,
            "the GGUF tokenizer of this checkpoint is not supported by the in-tree BPE loader "
            "(text-only build); rerun with --mock for the procedural path",
            bpe.status.message));
    }
    tokenizer->_bpe = std::move(*bpe.value);
    return R::success(std::move(tokenizer));
}

bool Inkling2Tokenizer::is_stop_token(uint32_t id) const noexcept
{
    return id == _eos_id || id == _pad_id || id == _geometry.eos_token_id;
}

bool Inkling2Tokenizer::is_special(uint32_t id) const noexcept
{
    if (is_stop_token(id))
    {
        return true;
    }
    if (_mock)
    {
        return id >= 256u;
    }
    return _bpe != nullptr && _bpe->is_special(id);
}

Result<luisa::vector<uint32_t>> Inkling2Tokenizer::encode(luisa::string_view text) const
{
    if (_bpe != nullptr)
    {
        return _bpe->encode(text, false);
    }
    luisa::vector<uint32_t> ids;
    ids.reserve(text.size());
    for (const char c : text)
    {
        ids.push_back(static_cast<uint32_t>(static_cast<uint8_t>(c)));
    }
    return Result<luisa::vector<uint32_t>>::success(std::move(ids));
}

Result<luisa::string> Inkling2Tokenizer::decode(luisa::span<const uint32_t> ids,
                                               bool skip_special_tokens) const
{
    if (_bpe != nullptr)
    {
        return _bpe->decode(ids, skip_special_tokens);
    }
    luisa::string text;
    for (const uint32_t id : ids)
    {
        if (id >= _pieces.size())
        {
            return Result<luisa::string>::failure(
                err_tok(StatusCode::invalid_argument, "token id outside the vocabulary",
                        std::to_string(id).c_str()));
        }
        if (skip_special_tokens && is_special(id))
        {
            continue;
        }
        text += _pieces[id];
    }
    return Result<luisa::string>::success(std::move(text));
}

Result<luisa::vector<uint32_t>> Inkling2Tokenizer::chat_prompt_ids(
    luisa::string_view user_prompt, Inkling2ReasoningEffort effort) const
{
    if (contains_special_marker(user_prompt))
    {
        return Result<luisa::vector<uint32_t>>::failure(
            err_tok(StatusCode::invalid_argument,
                    "the prompt contains a raw special-token marker, which would spoof the chat wrapper"));
    }
    luisa::string text;
    text += kUserMarker;
    text += user_prompt;
    text += kEndMessage;
    text += kAssistantMarker;
    // Reasoning effort is emitted as a plain marker so the mock and the real
    // tokenizer both consume it without a template engine.
    text += "<|reasoning_effort_";
    text += inkling2_reasoning_effort_name(effort);
    text += "|>";
    return encode(text);
}

}// namespace luisa::inkling2
