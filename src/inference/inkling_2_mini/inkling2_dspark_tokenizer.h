#pragma once
// Inkling-2-Mini DSpark drafter -- real GGUF BPE tokenizer + chat wrapper.
//
// The drafter files carry the FULL Inkling-2 vocabulary (200058 pieces,
// 424413 merges, tokenizer.ggml.model = "gpt2", pre = "inkling2"). The common
// QwenTokenizer only validates the qwen35/qwen4 pre-tokenizer families, so this
// adapter synthesizes the equivalent HF tokenizer.json document (GPT-2
// byte-level BPE, the exact GPT-2 Split pattern, the <|...|> special tokens as
// added tokens) and feeds it to the proven in-tree Tokenizer::parse engine.
//
// The chat wrapper mirrors the shipped Jinja template for the single-turn
// text case:
//   <|message_system|><|content_text|>Thinking effort level: E<|end_message|>
//   <|message_user|><|content_text|>PROMPT<|end_message|>
//   <|message_model|>
// (generation then continues with <|content_thinking|> or <|content_text|>).
//
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/tokenizer_core.h"
#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_dspark_model.h"
#include "inference/inkling_2_mini/inkling2_tokenizer.h"// Inkling2ReasoningEffort

namespace luisa::inkling2
{

class DsparkTokenizer
{
public:
    struct Deleter
    {
        void operator()(DsparkTokenizer *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<DsparkTokenizer, Deleter>;

    // Build from the drafter GGUF metadata (fails closed on a foreign family).
    [[nodiscard]] static Result<Ptr> load(const DsparkModel &model) noexcept;
    // Build from an already-synthesized tokenizer.json document (tests).
    [[nodiscard]] static Result<Ptr> parse(luisa::string_view tokenizer_json,
                                           uint32_t eos_id, uint32_t pad_id) noexcept;
    ~DsparkTokenizer() noexcept;

    [[nodiscard]] uint32_t vocab_size() const noexcept;
    [[nodiscard]] uint32_t eos_id() const noexcept { return _eos_id; }
    [[nodiscard]] uint32_t pad_id() const noexcept { return _pad_id; }
    [[nodiscard]] bool is_stop_token(uint32_t id) const noexcept;
    [[nodiscard]] bool is_special(uint32_t id) const noexcept;

    [[nodiscard]] Result<luisa::vector<uint32_t>> encode(luisa::string_view text) const;
    [[nodiscard]] Result<luisa::string> decode(luisa::span<const uint32_t> ids,
                                               bool skip_special_tokens = true) const;
    // Single-turn chat prompt (effort system message + user message + model
    // header). Rejects prompts containing raw special-token markers.
    [[nodiscard]] Result<luisa::vector<uint32_t>> chat_prompt_ids(
        luisa::string_view user_prompt, Inkling2ReasoningEffort effort) const;

    // Synthesize the HF tokenizer.json document from GGUF metadata (exposed
    // for the unit tests / tooling).
    [[nodiscard]] static Result<luisa::string> synthesize_tokenizer_json(
        const luisa::inference::GgufReader &gguf) noexcept;

private:
    DsparkTokenizer() noexcept = default;
    luisa::unique_ptr<luisa::inference::Tokenizer, luisa::inference::TokenizerDeleter> _tokenizer;
    uint32_t _eos_id{0u};
    uint32_t _pad_id{0u};
};

}// namespace luisa::inkling2
