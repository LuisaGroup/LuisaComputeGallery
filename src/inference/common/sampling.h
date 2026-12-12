#pragma once
// src/inference/common -- host token sampling (greedy argmax / categorical
// sampler chain) shared by every autoregressive engine (Qwen3.5, Qwen4 and
// future ones such as Gemma).
//
// Host-only: no DSL/runtime device includes in this header. The device-side
// counterpart of this exact chain lives in
// src/inference/common/kernels/dsl_ops.h (qwen_sample_* helpers), and both use
// the same counter-based SplitMix64 rule, so a validated sampler produces the
// same accept/reject decisions on host and device.
//
// Library code never throws: every failure is a Status/Result value.
#include <cstdint>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include "inference/common/status.h"

namespace luisa::inference {

// Host greedy selection with deterministic lowest-index tie breaking. Kept
// outside the operators so all four variants share exactly the same sampler.
[[nodiscard]] Result<uint32_t> qwen_argmax(luisa::span<const float> logits) noexcept;

// Reproducible categorical sampling over FP32 logits. temperature == 0 is the
// exact qwen_argmax path; positive finite temperatures apply softmax(logits/T).
// `draw_index` is the absolute generated-token index, not a decode-call count:
// counter-based SplitMix64 randomness therefore stays reproducible across
// prefill chunking and speculative replay. No mutable RNG state is required.
//
// The sampler CHAIN (plan P1-4) is, in this order and on the SURVIVING set:
//   1. temperature  -- p_i ∝ exp((l_i - max_logit) / T);
//   2. min_p        -- keep i iff p_i >= min_p * p_argmax, equivalently
//                      l_i >= max_logit + T * log(min_p) (the argmax always
//                      survives, and min_p == 1 keeps exactly the max-tied set);
//   3. top_k        -- keep the top_k highest-logit survivors (deterministic
//                      lowest-index tie break at the k-th value);
//   4. top_p        -- sort the survivors by (logit desc, index asc), normalize
//                      their weights and keep the smallest prefix whose
//                      cumulative probability is >= top_p (always >= 1 token).
// The categorical draw then uses uniform_open01(seed, draw_index) over the
// final set. The DEFAULTS disable every filter, in which case this function is
// bit-identical to the pre-P1-4 reference (index-order cumulative scan over the
// whole vocabulary), so existing callers and recorded outputs are unchanged.
struct QwenSampleOptions {
    float temperature{0.0f};
    uint32_t top_k{0u};  // 0 = disabled (full vocab)
    float top_p{1.0f};   // 1.0 = disabled; (0, 1] nucleus cutoff
    float min_p{0.0f};   // 0.0 = disabled; [0, 1] relative-to-max cutoff
    uint64_t seed{0x51f15eED1234abcdull};
};
// Fail-closed validation of the filter parameters (temperature finite and >= 0,
// top_p finite in (0, 1], min_p finite in [0, 1]). `top_k` is accepted as any
// value and simply clamps to the vocabulary size. Returns a Status whose
// `detail` names the offending field; `qwen_sample` applies the same rules, so
// a caller that validates up front produces the same accept/reject decision as
// the sampler itself (and as the device-side sampler chain).
[[nodiscard]] Status validate_qwen_sample_options(const QwenSampleOptions &options) noexcept;
[[nodiscard]] Result<uint32_t> qwen_sample(
    luisa::span<const float> logits, const QwenSampleOptions &options,
    uint64_t draw_index) noexcept;

}// namespace luisa::inference

#include "inference/common/compat.h"
