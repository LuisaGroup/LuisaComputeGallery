// Qwen4-35B-A3B engine layer -- tokenizer & reasoning-effort chat wrapper
// implementation. See qwen4_tokenizer.h for the contract.
//
// Never throws, no RTTI; ordinary failures are Status values.

#include "inference/qwen4/qwen4_tokenizer.h"

#include <algorithm>
#include <cstring>

namespace luisa::qwen4 {

namespace {

// The multimodal media placeholder markers rejected in text-only mode
// (qwen_doc section 6.10).
constexpr luisa::string_view kMediaMarkers[] = {
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
};

// The generation_config.json EOS ids of Qwen4-35B-A3B.
constexpr uint32_t kGenerationEosIds[] = {248046u, 248044u};

[[nodiscard]] bool contains_marker(luisa::string_view text, luisa::string_view marker) noexcept {
    return text.find(marker) != luisa::string_view::npos;
}

[[nodiscard]] Status err_invalid(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_unsupported(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::unsupported, std::move(message), std::move(detail));
}

void add_stop_id(luisa::vector<uint32_t> &stop_ids, uint64_t vocab, uint32_t id) {
    if (static_cast<uint64_t>(id) >= vocab) { return; }
    if (std::find(stop_ids.begin(), stop_ids.end(), id) == stop_ids.end()) {
        stop_ids.emplace_back(id);
    }
}

}// namespace

// ---------------------------------------------------------------------------
// Qwen4ReasoningEffort
// ---------------------------------------------------------------------------
[[nodiscard]] luisa::string_view
qwen4_reasoning_effort_name(Qwen4ReasoningEffort effort) noexcept {
    switch (effort) {
        case Qwen4ReasoningEffort::off: return "off";
        case Qwen4ReasoningEffort::low: return "low";
        case Qwen4ReasoningEffort::high: return "high";
        case Qwen4ReasoningEffort::xhigh: return "xhigh";
    }
    return "unknown";
}

[[nodiscard]] Result<Qwen4ReasoningEffort>
parse_qwen4_reasoning_effort(luisa::string_view name) noexcept {
    if (name == "off") { return Result<Qwen4ReasoningEffort>::success(Qwen4ReasoningEffort::off); }
    if (name == "low") { return Result<Qwen4ReasoningEffort>::success(Qwen4ReasoningEffort::low); }
    if (name == "high") { return Result<Qwen4ReasoningEffort>::success(Qwen4ReasoningEffort::high); }
    if (name == "xhigh") {
        return Result<Qwen4ReasoningEffort>::success(Qwen4ReasoningEffort::xhigh);
    }
    return Result<Qwen4ReasoningEffort>::failure(
        StatusCode::invalid_argument,
        luisa::string{"unknown reasoning effort (expected off|low|high|xhigh): "} +
            luisa::string{name},
        "reasoning_effort");
}

// ---------------------------------------------------------------------------
// Qwen4Tokenizer
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4Tokenizer::Ptr>
Qwen4Tokenizer::load_from_gguf(const luisa::qwen::GgufReader &reader, const Qwen4Geometry &geom,
                               const Qwen4PleHashParams &ple_params) noexcept {
    using R = Result<Ptr>;
    if (auto s = ple_params.validate(geom); !s.ok()) { return R::failure(std::move(s)); }
    auto base = luisa::qwen::QwenTokenizer::load(reader, geom.vocab_size);
    if (!base.ok()) { return R::failure(std::move(base.status)); }
    Ptr tok{new (luisa::allocate_with_allocator<Qwen4Tokenizer>()) Qwen4Tokenizer{}};
    tok->_base = std::move(*base.value);
    tok->_vocab = geom.vocab_size;
    tok->_ple_eos = ple_params.ple_eos_token_id;
    tok->_ple_pad = ple_params.ple_pad_token_id;
    // Generation stop set: the generation_config EOS ids (when in vocab) plus
    // the GGUF eos_token_id. The PLE sentinel is deliberately NOT added.
    for (const uint32_t id : kGenerationEosIds) { add_stop_id(tok->_stop_ids, tok->_vocab, id); }
    add_stop_id(tok->_stop_ids, tok->_vocab, tok->_base->eos_id());
    // Media placeholder ids present in this vocabulary (rejected on encode).
    for (const auto marker : kMediaMarkers) {
        if (auto id = tok->_base->token_to_id(marker); id.has_value()) {
            tok->_media_ids.emplace_back(*id);
        }
    }
    return R::success(std::move(tok));
}

[[nodiscard]] Result<Qwen4Tokenizer::Ptr>
Qwen4Tokenizer::create_mock(const Qwen4Geometry &geom,
                            const Qwen4PleHashParams &ple_params) noexcept {
    using R = Result<Ptr>;
    if (auto s = ple_params.validate(geom); !s.ok()) { return R::failure(std::move(s)); }
    if (geom.vocab_size < 256u) {
        return R::failure(err_invalid("the mock tokenizer needs vocab_size >= 256",
                                      "vocab_size"));
    }
    Ptr tok{new (luisa::allocate_with_allocator<Qwen4Tokenizer>()) Qwen4Tokenizer{}};
    tok->_vocab = geom.vocab_size;
    tok->_ple_eos = ple_params.ple_eos_token_id;
    tok->_ple_pad = ple_params.ple_pad_token_id;
    // Mock generation stop: the top-3 vocab id stands in for <|im_end|> (the
    // byte-level path never produces it: bytes only cover [0, 256) and the
    // reserved ids are rejected). The generation_config ids join the set
    // whenever the mock vocabulary is large enough to contain them.
    const uint64_t mock_im_end = geom.vocab_size - 3u;
    if (static_cast<int64_t>(mock_im_end) == tok->_ple_eos ||
        static_cast<int64_t>(mock_im_end) == tok->_ple_pad) {
        return R::failure(err_invalid(
            "mock generation stop id collides with the PLE sentinels; adjust the hash params",
            "ple_eos_token_id"));
    }
    add_stop_id(tok->_stop_ids, tok->_vocab, static_cast<uint32_t>(mock_im_end));
    for (const uint32_t id : kGenerationEosIds) { add_stop_id(tok->_stop_ids, tok->_vocab, id); }
    return R::success(std::move(tok));
}

[[nodiscard]] bool Qwen4Tokenizer::is_stop_token(uint32_t id) const noexcept {
    return std::find(_stop_ids.begin(), _stop_ids.end(), id) != _stop_ids.end();
}

[[nodiscard]] bool Qwen4Tokenizer::is_special(uint32_t id) const noexcept {
    if (is_stop_token(id)) { return true; }
    if (static_cast<int64_t>(id) == _ple_eos || static_cast<int64_t>(id) == _ple_pad) {
        return true;
    }
    if (std::find(_media_ids.begin(), _media_ids.end(), id) != _media_ids.end()) { return true; }
    if (_base != nullptr) { return _base->is_special(id); }
    // Mock path: ids outside the byte range are unused/reserved entries.
    return static_cast<uint64_t>(id) >= 256u;
}

[[nodiscard]] Status Qwen4Tokenizer::_check_media_text(luisa::string_view text) const noexcept {
    for (const auto marker : kMediaMarkers) {
        if (contains_marker(text, marker)) {
            return err_unsupported(
                luisa::string{"multimodal media placeholder tokens are rejected in text-only "
                              "mode: "} +
                    luisa::string{marker},
                luisa::string{marker});
        }
    }
    return Status::success();
}

[[nodiscard]] Status Qwen4Tokenizer::_check_media_ids(luisa::span<const uint32_t> ids) const noexcept {
    for (const uint32_t id : ids) {
        if (std::find(_media_ids.begin(), _media_ids.end(), id) != _media_ids.end()) {
            return err_unsupported(
                "multimodal media placeholder token id rejected in text-only mode",
                luisa::string{std::to_string(id).c_str()});
        }
    }
    return Status::success();
}

[[nodiscard]] Result<luisa::vector<uint32_t>> Qwen4Tokenizer::encode(luisa::string_view text) const {
    using R = Result<luisa::vector<uint32_t>>;
    if (auto s = _check_media_text(text); !s.ok()) { return R::failure(std::move(s)); }
    if (_base != nullptr) {
        auto ids = _base->encode(text, false);
        if (!ids.ok()) { return R::failure(std::move(ids.status)); }
        if (auto s = _check_media_ids(*ids.value); !s.ok()) { return R::failure(std::move(s)); }
        return ids;
    }
    // Mock byte-level path: token id == byte value, reserved ids unencodable.
    luisa::vector<uint32_t> out;
    out.reserve(text.size());
    for (const char ch : text) {
        const auto id = static_cast<uint32_t>(static_cast<uint8_t>(ch));
        if (is_special(id)) {
            return R::failure(err_invalid(
                "byte maps to a reserved mock token id (PLE sentinel / mock stop)",
                luisa::string{std::to_string(id).c_str()}));
        }
        out.emplace_back(id);
    }
    return R::success(std::move(out));
}

[[nodiscard]] Result<luisa::string> Qwen4Tokenizer::decode(luisa::span<const uint32_t> ids,
                                                           bool skip_special_tokens) const {
    using R = Result<luisa::string>;
    if (_base != nullptr) { return _base->decode(ids, skip_special_tokens, false); }
    luisa::string out;
    for (const uint32_t id : ids) {
        // Mock is_special covers every id >= 256, so a surviving id is a
        // plain byte value in [0, 256).
        if (is_special(id)) {
            if (skip_special_tokens) { continue; }
            return R::failure(err_invalid("special mock token id in decode", luisa::string{std::to_string(id).c_str()}));
        }
        out.push_back(static_cast<char>(static_cast<uint8_t>(id & 0xffu)));
    }
    return R::success(std::move(out));
}

[[nodiscard]] Result<luisa::string>
Qwen4Tokenizer::_chat_prompt_text(luisa::string_view user_prompt,
                                  Qwen4ReasoningEffort effort) const {
    using R = Result<luisa::string>;
    if (user_prompt.find("<|im_start|>") != luisa::string_view::npos ||
        user_prompt.find("<|im_end|>") != luisa::string_view::npos) {
        return R::failure(err_invalid(
            "chat prompt must not contain the <|im_start|>/<|im_end|> control markers "
            "(the wrapper is not spoofable by prompt text)",
            "user_prompt"));
    }
    if (auto s = _check_media_text(user_prompt); !s.ok()) { return R::failure(std::move(s)); }
    luisa::string out;
    out.reserve(user_prompt.size() + 96u);
    out += "<|im_start|>user\n";
    out += user_prompt;
    if (effort != Qwen4ReasoningEffort::off) {
        // Reasoning-effort soft switch inside the user turn (the deterministic
        // Qwen4 wrapper convention; see the header note).
        out += " /reasoning:";
        out += qwen4_reasoning_effort_name(effort);
    }
    out += "<|im_end|>\n<|im_start|>assistant\n";
    if (effort == Qwen4ReasoningEffort::off) {
        out += "<think>\n\n</think>\n\n";
    } else {
        out += "<think>\n";
    }
    return R::success(std::move(out));
}

[[nodiscard]] Result<luisa::string>
Qwen4Tokenizer::chat_prompt_text(luisa::string_view user_prompt,
                                 Qwen4ReasoningEffort effort) const {
    return _chat_prompt_text(user_prompt, effort);
}

[[nodiscard]] Result<luisa::vector<uint32_t>>
Qwen4Tokenizer::chat_prompt_ids(luisa::string_view user_prompt,
                                Qwen4ReasoningEffort effort) const {
    auto text = _chat_prompt_text(user_prompt, effort);
    if (!text.ok()) { return Result<luisa::vector<uint32_t>>::failure(std::move(text.status)); }
    return encode(*text.value);
}

}// namespace luisa::qwen4
