#pragma once
// Inkling-2-Mini -- tokenizer + chat wrapper.
//
// Text-only deliverable:
//  * create_mock(): a deterministic byte-level tokenizer for the mock
//    checkpoints (token id i maps to byte/UTF-8 fragment i, with the EOS/PAD ids
//    of the geometry reserved near the top of the unpadded vocabulary). It exists
//    so the whole pipeline (chat wrapper -> prefill -> decode -> detokenize) runs
//    without a checkpoint.
//  * load_from_gguf(): the real o200k-style BPE vocabulary of an
//    inkling2_loop GGUF. This build reuses the common GGUF BPE loader and fails
//    CLOSED with an explicit diagnostic when the vocabulary does not match the
//    pre-tokenizer family the common loader validates -- it never silently
//    substitutes a different tokenization.
//  * The chat wrapper mirrors the single-turn template of the reference model
//    (system/user/assistant markers + reasoning effort), and rejects raw special
//    token strings in the user prompt so a prompt cannot spoof the wrapper.
//
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/gguf_bpe_tokenizer.h"
#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_model.h"

namespace luisa::inkling2
{

// Thinking effort knob of the chat template (plan section 5.3).
enum class Inkling2ReasoningEffort : uint32_t
{
    none = 0,
    minimal,
    low,
    medium,
    high,
    xhigh,
    max,
};

[[nodiscard]] luisa::string_view inkling2_reasoning_effort_name(Inkling2ReasoningEffort effort) noexcept;
[[nodiscard]] Result<Inkling2ReasoningEffort> parse_inkling2_reasoning_effort(luisa::string_view name) noexcept;
// Numeric effort the template emits (0, 0.1, 0.2, 0.7, 0.9, 0.99, 0.99).
[[nodiscard]] float inkling2_reasoning_effort_value(Inkling2ReasoningEffort effort) noexcept;

class Inkling2Tokenizer
{
public:
    struct Deleter
    {
        void operator()(Inkling2Tokenizer *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Inkling2Tokenizer, Deleter>;

    [[nodiscard]] static Result<Ptr> create_mock(const Inkling2Geometry &geometry) noexcept;
    // `model` must stay alive only for this call.
    [[nodiscard]] static Result<Ptr> load_from_gguf(Inkling2Model &model) noexcept;
    ~Inkling2Tokenizer() noexcept;
    Inkling2Tokenizer(const Inkling2Tokenizer &) = delete;
    Inkling2Tokenizer &operator=(const Inkling2Tokenizer &) = delete;

    [[nodiscard]] uint32_t vocab_size() const noexcept { return _vocab_size; }
    [[nodiscard]] uint32_t eos_id() const noexcept { return _eos_id; }
    [[nodiscard]] uint32_t pad_id() const noexcept { return _pad_id; }
    [[nodiscard]] bool is_mock() const noexcept { return _mock; }
    [[nodiscard]] bool is_stop_token(uint32_t id) const noexcept;
    [[nodiscard]] bool is_special(uint32_t id) const noexcept;

    [[nodiscard]] Result<luisa::vector<uint32_t>> encode(luisa::string_view text) const;
    [[nodiscard]] Result<luisa::string> decode(luisa::span<const uint32_t> ids,
                                              bool skip_special_tokens = true) const;

    // Single-turn chat prompt of the Inkling-2 template. Rejects prompts that
    // contain raw special-token strings.
    [[nodiscard]] Result<luisa::vector<uint32_t>> chat_prompt_ids(
        luisa::string_view user_prompt, Inkling2ReasoningEffort effort) const;

private:
    Inkling2Tokenizer() noexcept = default;

    Inkling2Geometry _geometry{};
    bool _mock{false};
    uint32_t _vocab_size{0u};
    uint32_t _eos_id{0u};
    uint32_t _pad_id{0u};
    // Mock vocabulary: id -> UTF-8 piece (ids >= 256 are reserved specials).
    luisa::vector<luisa::string> _pieces;
    // Real vocabulary (GGUF): the common BPE tokenizer.
    luisa::unique_ptr<luisa::inference::QwenTokenizer,
                      luisa::inference::QwenTokenizerDeleter>
        _bpe;
};

}// namespace luisa::inkling2
