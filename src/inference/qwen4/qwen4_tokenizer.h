#pragma once
// Qwen4-35B-A3B engine layer -- tokenizer & reasoning-effort chat wrapper
// (Plan 04A; qwen_doc section 6.1/6.10).
// Host-only: no DSL/runtime device includes.
//
// Qwen4Tokenizer wraps the proven Qwen3.5 BPE base (luisa::qwen::QwenTokenizer:
// exact GPT-2 byte-level BPE over the Qwen3.5 248,320-token vocabulary) and
// adds the Qwen4-specific contract:
//
//  * Generation stop IDs are the generation_config.json EOS set
//    {248046, 248044} (when they fall inside the vocabulary) PLUS the GGUF
//    tokenizer.ggml.eos_token_id. is_stop_token() consults ONLY this set.
//  * The PLE / Engram segment-boundary sentinel (ple_eos_token_id, from the
//    Qwen4PleHashParams) is tracked SEPARATELY: it is never inserted into the
//    generation stop set, and is_stop_token() never reports it (the two EOS
//    concepts of qwen_doc section 6.1 stay distinct even if a checkpoint
//    happens to give them the same numeric id).
//  * Text-only mode explicitly REJECTS the multimodal media placeholder
//    tokens <|image_pad|>, <|video_pad|>, <|vision_start|>, <|vision_end|>
//    with StatusCode::unsupported (qwen_doc section 6.10): both when the raw
//    marker text appears in an encode() input and when a media token id would
//    appear in the encoded output.
//  * chat_prompt_ids() renders the deterministic single-user-turn Qwen4 chat
//    wrapper with a reasoning-effort soft switch:
//      off:           <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
//                     <think>\n\n</think>\n\n
//      low/high/xhigh:<|im_start|>user\n{prompt} /reasoning:{name}<|im_end|>\n
//                     <|im_start|>assistant\n<think>\n
//    The special markers are encoded as their exact single control-token IDs
//    (the base BPE matches added tokens longest-first and never splits them);
//    a user prompt containing any special-token marker text is rejected so the
//    wrapper can never be spoofed.
//
// create_mock() builds a deterministic byte-level tokenizer for --mock mode
// (no GGUF tokenizer tables needed): token id == byte value for every byte
// whose id is not reserved. The reserved ids are the two PLE sentinels
// (ple_eos / ple_pad from the hash params) and the mock generation stop id
// (vocab_size - 3, standing in for <|im_end|>; the {248046, 248044} ids join
// the stop set too whenever the mock vocabulary is large enough to contain
// them). Reserved ids are never produced by encode() (a byte that maps to one
// fails closed) and are skipped by decode(..., skip_special = true).
//
// Library code never throws and never uses RTTI. Ordinary failures are
// reported as Status.

#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/common/gguf.h"
#include "inference/common/gguf_bpe_tokenizer.h"

namespace luisa::qwen4 {

// Reasoning effort of the Qwen4 chat wrapper (qwen_doc README "Thinking
// Control"): off disables thinking entirely (enable_thinking=False), the
// default is high.
enum class Qwen4ReasoningEffort : uint8_t {
    off = 0,
    low = 1,
    high = 2,
    xhigh = 3,
};
[[nodiscard]] luisa::string_view
qwen4_reasoning_effort_name(Qwen4ReasoningEffort effort) noexcept;
// "off", "low", "high", "xhigh". Anything else fails closed.
[[nodiscard]] Result<Qwen4ReasoningEffort>
parse_qwen4_reasoning_effort(luisa::string_view name) noexcept;

class Qwen4Tokenizer {
public:
    struct Deleter {
        void operator()(Qwen4Tokenizer *p) const noexcept {
            luisa::delete_with_allocator(p);
        }
    };
    using Ptr = luisa::unique_ptr<Qwen4Tokenizer, Deleter>;

    // Load the exact Qwen3.5 BPE base from an open GGUF reader (the full
    // tokenizer.ggml.* tables must be present and valid) and freeze the Qwen4
    // stop/media/PLE-EOS contract against `geom` / `ple_params`. Fails closed
    // when the base tokenizer is invalid or the PLE sentinels are outside the
    // vocabulary.
    [[nodiscard]] static Result<Ptr> load_from_gguf(const luisa::qwen::GgufReader &reader,
                                                    const Qwen4Geometry &geom,
                                                    const Qwen4PleHashParams &ple_params) noexcept;
    // Deterministic byte-level mock tokenizer (see the header note). Requires
    // geom.vocab_size >= 256 and fails closed when the reserved ids collide.
    [[nodiscard]] static Result<Ptr> create_mock(const Qwen4Geometry &geom,
                                                 const Qwen4PleHashParams &ple_params) noexcept;

    ~Qwen4Tokenizer() noexcept = default;
    Qwen4Tokenizer(const Qwen4Tokenizer &) = delete;
    Qwen4Tokenizer &operator=(const Qwen4Tokenizer &) = delete;

    [[nodiscard]] bool is_mock() const noexcept { return _base == nullptr; }
    [[nodiscard]] uint64_t vocab_size() const noexcept { return _vocab; }

    // Generation stop set (generation_config EOS ids + GGUF eos_token_id).
    // NEVER contains the PLE sentinel unless the checkpoint's own generation
    // EOS numerically equals it.
    [[nodiscard]] bool is_stop_token(uint32_t id) const noexcept;
    [[nodiscard]] luisa::span<const uint32_t> stop_token_ids() const noexcept {
        return _stop_ids;
    }
    // The PLE / Engram segment-boundary sentinel (tracked separately from the
    // generation stop set; see the header note).
    [[nodiscard]] int64_t ple_eos_token_id() const noexcept { return _ple_eos; }
    [[nodiscard]] int64_t ple_pad_token_id() const noexcept { return _ple_pad; }
    // Control / special ids: the stop set, the PLE sentinels, the media
    // placeholder ids found in the vocabulary, and (GGUF path) every
    // CONTROL/USER_DEFINED token of the base tokenizer.
    [[nodiscard]] bool is_special(uint32_t id) const noexcept;

    // UTF-8 text -> token ids. The four media placeholder markers are
    // rejected with StatusCode::unsupported (text-only mode); on the GGUF path
    // an encoded media token id is rejected the same way.
    [[nodiscard]] Result<luisa::vector<uint32_t>> encode(luisa::string_view text) const;
    // Token ids -> text. Special tokens are skipped when skip_special_tokens;
    // a non-skipped special id or an out-of-vocabulary id fails closed.
    [[nodiscard]] Result<luisa::string> decode(luisa::span<const uint32_t> ids,
                                               bool skip_special_tokens = true) const;
    // The deterministic single-user-turn wrapper (see the header note). A
    // prompt containing special-token marker text is rejected
    // (invalid_argument); media markers are unsupported.
    [[nodiscard]] Result<luisa::vector<uint32_t>>
    chat_prompt_ids(luisa::string_view user_prompt,
                    Qwen4ReasoningEffort effort = Qwen4ReasoningEffort::high) const;
    [[nodiscard]] Result<luisa::string>
    chat_prompt_text(luisa::string_view user_prompt,
                     Qwen4ReasoningEffort effort = Qwen4ReasoningEffort::high) const;

    // The wrapped Qwen3.5 base tokenizer (nullptr on the mock path).
    [[nodiscard]] const luisa::qwen::QwenTokenizer *base() const noexcept { return _base.get(); }

private:
    Qwen4Tokenizer() noexcept = default;

    [[nodiscard]] Status _check_media_text(luisa::string_view text) const noexcept;
    [[nodiscard]] Status _check_media_ids(luisa::span<const uint32_t> ids) const noexcept;
    [[nodiscard]] Result<luisa::string> _chat_prompt_text(luisa::string_view user_prompt,
                                                          Qwen4ReasoningEffort effort) const;

    luisa::qwen::QwenTokenizer::Ptr _base{};// nullptr -> mock byte-level path
    uint64_t _vocab{0};
    int64_t _ple_eos{0};
    int64_t _ple_pad{0};
    luisa::vector<uint32_t> _stop_ids; // generation stop set (sorted, unique)
    luisa::vector<uint32_t> _media_ids;// media placeholder ids present in the vocab
};

}// namespace luisa::qwen4
