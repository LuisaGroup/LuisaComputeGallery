// Qwen3.5-4B CPU `fallback` backend realizations -- implementation.
//
// Every kernel below pins `set_warp_size(1u)` (the only value LuisaCompute's
// FallbackDevice accepts) and NONE of them reads a warp intrinsic. The INFERENCE
// kernels (1..11 in fallback_dsl_ops.h) additionally declare no `Shared<T>` and
// call no `sync_block()`, so the fallback LLVM generator emits its flat per-thread
// loop instead of the coroutine-per-thread barrier path; a whole row / head /
// value-column chunk is owned by ONE thread and its reductions run serially in
// ascending index order.
//
// BLOCK SIZE: the kernels pin 32-thread blocks, not 1-thread blocks, because
// LuisaCompute's `luisa_compute_validate_block_size()` rejects any block whose
// thread count is not a multiple of 32 (asserted in src/dsl/builtin.cpp). With
// warp size 1 the 32 threads of a block are INDEPENDENT (no lane id, no
// collective, no barrier), so the mapping is still exactly one work item per
// thread and the planners use `plan_qwen_threads(count, 32u)`; the rounded-up tail
// threads guard themselves out with the same `id < count` predicate every Qwen
// operator uses. Only the two optional device-sampler kernels at the end
// keep the reference block geometry and replace the warp reduction with a
// Shared<T> binary tree.
//
// The math, the layouts, the epilogues, the guards and the launch envelopes are
// the ones of "inference/common/kernels/dsl_ops.cpp"; where this file needs a device helper that the
// reference keeps private to its own translation unit (qwen_rope_pair,
// qwen_kv_load_at, the E4M3/Q8_0/W4 decoders, the sampler filter context, ...)
// the helper is copied VERBATIM into an anonymous namespace so the two
// realizations cannot drift apart in arithmetic.
#include "inference/common/kernels/fallback_ops.h"

#include <luisa/dsl/sugar.h>

#include "inference/common/host_core.h"// kFp8E4M3Max -- the one host constant the KV codec mirrors

namespace luisa::inference::dsl {

using namespace luisa::compute;

// ---------------------------------------------------------------------------
// Status helpers (the shared inference::Status/Result contract; identical to the ones
// dsl_ops.cpp keeps private to its own translation unit).
// ---------------------------------------------------------------------------
namespace {

[[nodiscard]] Status err_invalid(luisa::string msg) {
    return Status::error(StatusCode::invalid_argument, std::move(msg));
}
[[nodiscard]] Status err_overflow(luisa::string msg) {
    return Status::error(StatusCode::invalid_argument, std::move(msg), "overflow");
}

// Checked uint64 -> uint32 for kernel scalar arguments.
[[nodiscard]] Result<uint32_t> checked_u32(uint64_t v, const char *what) {
    if (v > 0xFFFFFFFFull) {
        return Result<uint32_t>::failure(
            err_overflow(luisa::string{what} + " exceeds the uint32 kernel envelope"));
    }
    return Result<uint32_t>::success(static_cast<uint32_t>(v));
}

// Checked product (fail-closed on uint64 overflow AND the uint32 envelope).
[[nodiscard]] Result<uint64_t> checked_product_u32(uint64_t a, uint64_t b, const char *what) {
    if (a != 0u && b > 0xFFFFFFFFull / a) {
        return Result<uint64_t>::failure(
            err_overflow(luisa::string{what} + " product exceeds the uint32 envelope"));
    }
    return Result<uint64_t>::success(a * b);
}

// The fail-closed packed-row geometry contract shared by the fused FFN decode and
// the GDN alpha/beta gate GEMV: whole packed words along K (bf16: K % 2 == 0,
// fp8_e4m3/q8_0: K % 4 == 0, w4: K % 8 == 0), a positive 4-aligned fp8 scale
// group, and the canonical Q8_0/W4 group validation. This is the same rule set
// plan_qwen_ffn_decode_dispatch applies, so a geometry accepted by the reference
// planner is accepted here (and vice versa).
[[nodiscard]] Status validate_qwen_fallback_packed_row(uint64_t k, QwenWeightFormat format,
                                                       uint32_t group) {
    const uint64_t pack = qwen_weight_pack(format);
    if (k == 0u || k % pack != 0u) {
        return err_invalid("fallback packed row: K is not a whole number of packed words");
    }
    if (format == QwenWeightFormat::fp8_e4m3 && (group == 0u || group % 4u != 0u)) {
        return err_invalid("fallback fp8 row: the scale group must be a positive multiple of 4");
    }
    if (format == QwenWeightFormat::q8_0) {
        if (auto s = validate_qwen_q8_0_geometry(k, group); !s.ok()) { return s; }
    }
    if (format == QwenWeightFormat::w4) {
        if (auto s = validate_qwen_w4_geometry(k, group); !s.ok()) { return s; }
    }
    return Status::success();
}

}// namespace

// ---------------------------------------------------------------------------
// Device-side helpers (recorded into the AST; no host state). Verbatim copies of
// the dsl_ops.cpp helpers of the same name -- an anonymous namespace gives them
// internal linkage, so the two translation units cannot collide.
// ---------------------------------------------------------------------------
namespace {

// Linear id for a (possibly flattened) 1D launch. dispatch_size() is the TOTAL
// thread count per dimension.
[[nodiscard]] auto qwen_linear_id() noexcept {
    return dispatch_y() * dispatch_size().x + dispatch_x();
}

// Exact bf16 -> fp32.
[[nodiscard]] auto qwen_bf16_to_f32(Var<uint32_t> bits) noexcept {
    return as<float>(bits << 16u);
}

// Exact E4M3 -> fp32 (finite codes incl. subnormals; S.1111.111 -> NaN).
[[nodiscard]] auto qwen_fp8_e4m3_to_f32(Var<uint32_t> code) noexcept {
    Var<uint32_t> sign = (code >> 7u) & 1u;
    Var<uint32_t> exp = (code >> 3u) & 0xFu;
    Var<uint32_t> mant = code & 0x7u;
    Var<uint32_t> out_bits = def(0u);
    $if (exp == 0u) {
        $if (mant != 0u) {
            Var<uint32_t> m = def(mant);
            Var<uint32_t> e = def(0u);
            $while ((m & 0x8u) == 0u) {
                m = m << 1u;
                e += 1u;
            };
            m = m & 0x7u;
            out_bits = (sign << 31u) | ((127u - 7u - e + 1u) << 23u) | (m << 20u);
        } $else {
            out_bits = sign << 31u;
        };
    } $elif (exp == 0xFu & mant == 0x7u) {
        out_bits = (sign << 31u) | 0x7FC00000u;
    } $else {
        out_bits = (sign << 31u) | ((exp + 127u - 7u) << 23u) | (mant << 20u);
    };
    return as<float>(out_bits);
}

// BRANCHLESS, LUT-FREE E4M3 -> fp32; bit-identical to the reference conversion for
// every one of the 256 codes (see dsl_ops.cpp for the derivation).
[[nodiscard]] auto qwen_fp8_e4m3_to_f32_branchless(Var<uint32_t> code) noexcept {
    constexpr auto kMagic = 0x3C800000u;// 2^-6
    const auto sign = code >> 7u;
    const auto sign_bits = sign << 31u;
    const auto exp = (code >> 3u) & 0xFu;
    const auto mant = code & 0x7u;
    const auto mag = as<float>(kMagic | (mant << 20u)) - as<float>(kMagic);
    const auto sub = ite(sign != 0u, -mag, mag);
    const auto normal = as<float>(sign_bits | ((exp + 120u) << 23u) | (mant << 20u));
    const auto finite = ite(exp == 0u, sub, normal);
    return ite(exp == 0xFu & mant == 0x7u, as<float>(sign_bits | 0x7FC00000u), finite);
}

// SIGNED int8 code -> fp32 (Q8_0): exactly ((code ^ 0x80) - 128).
[[nodiscard]] auto qwen_q8_0_to_f32(Var<uint32_t> code) noexcept {
    return cast<float>(cast<int>((code & 0xFFu) ^ 0x80u) - 128);
}

// SIGNED int4 nibble -> fp32 (W4A16): exactly ((code ^ 8) - 8).
[[nodiscard]] auto qwen_w4_to_f32(Var<uint32_t> code) noexcept {
    return cast<float>(cast<int>((code & 0xFu) ^ 0x8u) - 8);
}

// Kernel-name suffix per weight format (same tags as the reference factories).
[[nodiscard]] constexpr const char *qwen_format_name_suffix(QwenWeightFormat format) noexcept {
    return format == QwenWeightFormat::bf16 ? "_bf16"
           : format == QwenWeightFormat::fp8_e4m3 ? "_fp8"
           : format == QwenWeightFormat::w4 ? "_w4"
                                            : "_q8_0";
}

// One byte of a packed 4-codes-per-word weight -> fp32 CODE VALUE (no scale).
[[nodiscard]] auto qwen_scaled_byte_to_f32(Var<uint32_t> byte, QwenWeightFormat format) noexcept {
    if (format == QwenWeightFormat::q8_0) { return qwen_q8_0_to_f32(byte); }
    return qwen_fp8_e4m3_to_f32_branchless(byte);
}

// Decode one packed weight element. `format` is a compile-time host value.
// fp8/q8_0/w4 scale index = row_scale_base + k_index / group.
[[nodiscard]] auto qwen_read_weight(const BufferVar<uint32_t> &packed,
                                    const BufferVar<float> &scales,
                                    Var<uint32_t> index, Var<uint32_t> row_scale_base,
                                    Var<uint32_t> k_index, Var<uint32_t> group,
                                    QwenWeightFormat format) noexcept {
    if (format == QwenWeightFormat::bf16) {
        const auto word = packed.read(index >> 1u);
        const auto bits = (word >> ((index & 1u) * 16u)) & 0xFFFFu;
        return qwen_bf16_to_f32(bits);
    }
    if (format == QwenWeightFormat::w4) {
        const auto word = packed.read(index >> 3u);
        const auto code = (word >> ((index & 7u) * 4u)) & 0xFu;
        return qwen_w4_to_f32(code) * scales.read(row_scale_base + k_index / group);
    }
    const auto word = packed.read(index >> 2u);
    const auto code = (word >> ((index & 3u) * 8u)) & 0xFFu;
    const auto scale = scales.read(row_scale_base + k_index / group);
    if (format == QwenWeightFormat::q8_0) {
        return qwen_q8_0_to_f32(code) * scale;
    }
    return qwen_fp8_e4m3_to_f32(code) * scale;
}

[[nodiscard]] auto qwen_silu(Var<float> x) noexcept {
    return x / (1.0f + exp(-x));
}
[[nodiscard]] auto qwen_sigmoid(Var<float> x) noexcept {
    return 1.0f / (1.0f + exp(-x));
}

// The two-argument minimum of two uint Vars without relying on overload
// resolution between the DSL's `min` and `std::min` (they have the same
// signature for identical argument types).
[[nodiscard]] inline Var<uint32_t> qwen_min_u32(Var<uint32_t> a, Var<uint32_t> b) noexcept {
    Var<uint32_t> result = a;
    $if (b < a) { result = b; };
    return result;
}

// NeoX rotate-half partial RoPE for one pair (p, p+half) of a head row.
// inv_freq[p] = theta^(-2p/rope_dim); text mRoPE collapses to one scalar position.
[[nodiscard]] auto qwen_rope_pair(Var<float> x0, Var<float> x1, Var<float> pos,
                                  Var<uint> pair, Var<uint> rope_dim, Var<float> theta) noexcept {
    const auto angle = pos * exp2(log2(theta) * (-cast<float>(2u * pair) / cast<float>(rope_dim)));
    const auto c = cos(angle);
    const auto s = sin(angle);
    return compose(x0 * c - x1 * s, x0 * s + x1 * c);
}

}// namespace

// ---------------------------------------------------------------------------
// KV-cache addressing (the device mirror of qwen/kv_cache_layout.h). Identical to
// the reference helpers: the dtype (one FP32 code per word vs two BF16 / four
// FP8 codes per word) and the layout (position-major vs 64-position blocked,
// head-major) are decided here and nowhere else.
// ---------------------------------------------------------------------------
namespace {

// Code index of (position, kv_head, channel) inside one K or V region.
[[nodiscard]] inline auto qwen_kv_code_index(Var<uint> pos, Var<uint> head, Var<uint> channel,
                                             Var<uint> kv_heads, Var<uint> head_dim,
                                             Var<uint> cache_capacity, bool blocked) noexcept {
    if (!blocked) {
        return Var<uint>{pos * (kv_heads * head_dim) + head * head_dim + channel};
    }
    const auto blocks = (cache_capacity + (qwen_kv_position_block - 1u)) / qwen_kv_position_block;
    const auto head_stride = blocks * (qwen_kv_position_block * head_dim);
    return Var<uint>{head * head_stride +
                     (pos / qwen_kv_position_block) * (qwen_kv_position_block * head_dim) +
                     (pos % qwen_kv_position_block) * head_dim + channel};
}

// Stored value of one code with the dtype's own codec (no scale applied yet).
[[nodiscard]] inline auto qwen_kv_code_value(const BufferFloat &cache, Var<uint> code,
                                             QwenKvStorage kv) noexcept {
    if (!kv.packed_words()) { return Var<float>{cache.read(code)}; }
    const auto word = as<uint>(cache.read(code / kv.elements_per_word()));
    const auto shift = (code % kv.elements_per_word()) * (8u * qwen_kv_element_bytes(kv.dtype));
    if (kv.dtype == QwenKvDType::bf16) {
        return Var<float>{qwen_bf16_to_f32((word >> shift) & 0xFFFFu)};
    }
    return Var<float>{qwen_fp8_e4m3_to_f32_branchless((word >> shift) & 0xFFu)};
}

// The FP32 scale of the (kv_head, 64-position block) a position belongs to, or 1
// for an unscaled dtype (the branch folds away, the dummy buffer is never read).
[[nodiscard]] inline auto qwen_kv_scale_at(const BufferFloat &scale, Var<uint> head, Var<uint> pos,
                                           Var<uint> cache_capacity, QwenKvStorage kv) noexcept {
    if (!kv.scaled()) { return Var<float>{1.0f}; }
    const auto blocks = (cache_capacity + (qwen_kv_position_block - 1u)) / qwen_kv_position_block;
    return Var<float>{scale.read(head * blocks + pos / qwen_kv_position_block)};
}

// Index + decode + scale in one step: the only way the attention kernels read a
// cached K/V value (all three dtypes, both layouts).
[[nodiscard]] inline auto qwen_kv_load_at(const BufferFloat &cache, const BufferFloat &scale,
                                          Var<uint> pos, Var<uint> head, Var<uint> channel,
                                          Var<uint> kv_heads, Var<uint> head_dim,
                                          Var<uint> cache_capacity, QwenKvStorage kv) noexcept {
    const auto code = qwen_kv_code_index(pos, head, channel, kv_heads, head_dim,
                                         cache_capacity, kv.blocked());
    return Var<float>{qwen_kv_code_value(cache, code, kv) *
                      qwen_kv_scale_at(scale, head, pos, cache_capacity, kv)};
}

// Blocked64 code index of (head, block, position-in-block, channel) with the block
// index kept symbolic (the fp8 append owns one block and must not recompute it
// from the position).
[[nodiscard]] inline auto qwen_kv_blocked_code(Var<uint> head, Var<uint> block,
                                               Var<uint> pos_in_block, Var<uint> channel,
                                               Var<uint> head_dim, Var<uint> block_count) noexcept {
    return Var<uint>{((head * block_count + block) * qwen_kv_position_block + pos_in_block) *
                         head_dim +
                     channel};
}

// Round a NON-NEGATIVE float to the nearest INTEGER-valued float, ties to even.
[[nodiscard]] inline auto qwen_rne_nonneg(Var<float> x) noexcept {
    const auto fl = floor(x);
    const auto frac = x - fl;
    const auto fl_i = cast<uint>(fl);
    const auto up = (frac > 0.5f) | ((frac == 0.5f) & ((fl_i & 1u) != 0u));
    return Var<uint>{ite(up, fl_i + 1u, fl_i)};
}

// FP32 -> E4M3FN code, bit-identical to inference::f32_to_fp8_e4m3 (RNE, saturation of
// magnitudes >= 448 to 0x7e, +/-0 preserved, NaN -> 0x7f, +/-inf saturated).
[[nodiscard]] inline auto qwen_fp8_e4m3_from_f32(Var<float> v) noexcept {
    const auto bits = as<uint>(v);
    const auto sign = (bits >> 24u) & 0x80u;
    const auto abs_bits = bits & 0x7FFFFFFFu;
    const auto mag = as<float>(abs_bits);
    const auto is_nan = abs_bits > 0x7F800000u;
    const auto scaled_raw = mag * 512.0f;
    const auto scaled = ite(scaled_raw > 262144.0f, 262144.0f, scaled_raw);
    const auto units = qwen_rne_nonneg(scaled);
    Var<uint> code = def(0u);
    $if (units >= 229376u) {
        code = 0x7eu;
    } $else {
        $if (units < 8u) {
            code = units;
        } $else {
            const auto units_f = cast<float>(units);
            const auto p = cast<int>((as<uint>(units_f) >> 23u) & 0xFFu) - 127;
            const auto shift = cast<uint>(3 - p);
            const auto mul = as<float>((shift + 127u) << 23u);
            Var<uint> q = qwen_rne_nonneg(units_f * mul);
            Var<int> biased = p - 2;
            $if (q == 16u) {
                q = 8u;
                biased = biased + 1;
            };
            code = ite(biased > 15, 0x7eu,
                       ite(biased <= 0, q, (cast<uint>(biased) << 3u) | (q - 8u)));
        };
    };
    return Var<uint>{ite(is_nan, 0x7fu, sign | code)};
}

// FP8 code of a value stored with `scale`; a non-positive scale is the "never
// written" sentinel, which is only ever combined with exactly-zero values.
[[nodiscard]] inline auto qwen_fp8_code_scaled(Var<float> v, Var<float> scale) noexcept {
    const auto usable = scale > 0.0f;
    const auto safe_scale = ite(usable, scale, 1.0f);
    return Var<uint>{qwen_fp8_e4m3_from_f32(ite(usable, v / safe_scale, 0.0f))};
}

// The block scale a maximum magnitude implies: max_abs / 448 (0 for an all-zero
// block). ONE rounded reciprocal multiply, exactly like the reference.
[[nodiscard]] inline auto qwen_kv_block_scale_from_max(Var<float> max_abs) noexcept {
    return Var<float>{ite(max_abs > 0.0f, max_abs * kQwenKvInvFp8Max, 0.0f)};
}

// True for a finite value; a non-finite one contributes 448 to the block maximum.
[[nodiscard]] inline auto qwen_kv_counts_for_max(Var<float> v) noexcept {
    const auto m = ite(v < 0.0f, -v, v);
    return Var<bool>{m > -3.402823466e38f & m < 3.402823466e38f};
}

}// namespace

// ---------------------------------------------------------------------------
// CPU-oriented packed dot products.
//
// A single thread owns one whole output row, so there is no warp reduction to
// amortize and the only thing that matters is issuing independent FP32
// multiplies and touching each packed weight word / scale exactly once:
//   * bf16          : 4 packed words (8 K elements) per step in 4 independent
//                     accumulators + a word tail;
//   * q8_0          : one FP32 block scale per 8 words (GGUF block 32), 8 words
//                     decoded into 4 accumulators, the block sum scaled ONCE;
//   * fp8_e4m3 / w4 : one FP32 scale per scale group, the group's products
//                     summed in 4 accumulators and scaled ONCE.
// Any geometry outside those fast paths (ragged K or group) falls back to the
// exact per-element decode of the reference qwen_matmul_dot.
// ---------------------------------------------------------------------------
namespace {

// Exact per-element dot (qwen_matmul_dot with begin = 0, step = 1).
[[nodiscard]] auto qwen_fallback_dot_scalar(const BufferVar<float> &x, const BufferVar<uint32_t> &w,
                                            const BufferVar<float> &scales,
                                            Var<uint> x_base, Var<uint> w_base, Var<uint> scale_base,
                                            Var<uint> k, Var<uint> group,
                                            QwenWeightFormat format) noexcept {
    Var<float> acc = def(0.0f);
    $for (ki, k) {
        const auto xv = x.read(x_base + ki);
        const auto wv = qwen_read_weight(w, scales, w_base + ki, scale_base, ki, group, format);
        acc += xv * wv;
    };
    return acc;
}

// bf16: 4 words (8 elements) per step, four independent accumulators.
[[nodiscard]] auto qwen_fallback_dot_bf16_pairs(const BufferVar<float> &x, const BufferVar<uint32_t> &w,
                                                Var<uint> x_base, Var<uint> w_base,
                                                Var<uint> words) noexcept {
    // `w_base` is an ELEMENT index (the output row's first weight); bf16 packs
    // two codes per 32-bit word, so the word base is w_base / 2.
    const auto word_base = w_base / 2u;
    Var<float> a0 = def(0.0f), a1 = def(0.0f), a2 = def(0.0f), a3 = def(0.0f);
    Var<float> tail = def(0.0f);
    $for (q, words >> 2u) {
        const auto wi = q * 4u;
        const auto ki = wi * 2u;
        const auto w0 = w.read(word_base + wi + 0u);
        const auto w1 = w.read(word_base + wi + 1u);
        const auto w2 = w.read(word_base + wi + 2u);
        const auto w3 = w.read(word_base + wi + 3u);
        a0 += x.read(x_base + ki + 0u) * qwen_bf16_to_f32(w0 & 0xFFFFu);
        a0 += x.read(x_base + ki + 1u) * qwen_bf16_to_f32(w0 >> 16u);
        a1 += x.read(x_base + ki + 2u) * qwen_bf16_to_f32(w1 & 0xFFFFu);
        a1 += x.read(x_base + ki + 3u) * qwen_bf16_to_f32(w1 >> 16u);
        a2 += x.read(x_base + ki + 4u) * qwen_bf16_to_f32(w2 & 0xFFFFu);
        a2 += x.read(x_base + ki + 5u) * qwen_bf16_to_f32(w2 >> 16u);
        a3 += x.read(x_base + ki + 6u) * qwen_bf16_to_f32(w3 & 0xFFFFu);
        a3 += x.read(x_base + ki + 7u) * qwen_bf16_to_f32(w3 >> 16u);
    };
    $for (wi, (words >> 2u) * 4u, words) {
        const auto wv = w.read(word_base + wi);
        const auto ki = wi * 2u;
        tail += x.read(x_base + ki + 0u) * qwen_bf16_to_f32(wv & 0xFFFFu);
        tail += x.read(x_base + ki + 1u) * qwen_bf16_to_f32(wv >> 16u);
    };
    return Var<float>{((a0 + a1) + (a2 + a3)) + tail};
}

// q8_0 (K % 32 == 0, group == 32): one block scale load per 8 words.
[[nodiscard]] auto qwen_fallback_dot_q8_blocks(const BufferVar<float> &x, const BufferVar<uint32_t> &w,
                                               const BufferVar<float> &scales,
                                               Var<uint> x_base, Var<uint> w_base, Var<uint> scale_base,
                                               Var<uint> k) noexcept {
    // `w_base` is an ELEMENT index; q8_0 packs four codes per word.
    const auto w0_base = w_base / 4u;
    Var<float> acc = def(0.0f);
    $for (blk, k >> 5u) {
        const auto s = scales.read(scale_base + blk);
        const auto wb = w0_base + blk * 8u;
        const auto kb = x_base + blk * 32u;
        const auto w0 = w.read(wb + 0u);
        const auto w1 = w.read(wb + 1u);
        const auto w2 = w.read(wb + 2u);
        const auto w3 = w.read(wb + 3u);
        const auto w4 = w.read(wb + 4u);
        const auto w5 = w.read(wb + 5u);
        const auto w6 = w.read(wb + 6u);
        const auto w7 = w.read(wb + 7u);
        Var<float> b0 = def(0.0f), b1 = def(0.0f), b2 = def(0.0f), b3 = def(0.0f);
        b0 += x.read(kb + 0u) * qwen_q8_0_to_f32(w0 & 0xFFu);
        b0 += x.read(kb + 1u) * qwen_q8_0_to_f32((w0 >> 8u) & 0xFFu);
        b0 += x.read(kb + 2u) * qwen_q8_0_to_f32((w0 >> 16u) & 0xFFu);
        b0 += x.read(kb + 3u) * qwen_q8_0_to_f32((w0 >> 24u) & 0xFFu);
        b1 += x.read(kb + 4u) * qwen_q8_0_to_f32(w1 & 0xFFu);
        b1 += x.read(kb + 5u) * qwen_q8_0_to_f32((w1 >> 8u) & 0xFFu);
        b1 += x.read(kb + 6u) * qwen_q8_0_to_f32((w1 >> 16u) & 0xFFu);
        b1 += x.read(kb + 7u) * qwen_q8_0_to_f32((w1 >> 24u) & 0xFFu);
        b2 += x.read(kb + 8u) * qwen_q8_0_to_f32(w2 & 0xFFu);
        b2 += x.read(kb + 9u) * qwen_q8_0_to_f32((w2 >> 8u) & 0xFFu);
        b2 += x.read(kb + 10u) * qwen_q8_0_to_f32((w2 >> 16u) & 0xFFu);
        b2 += x.read(kb + 11u) * qwen_q8_0_to_f32((w2 >> 24u) & 0xFFu);
        b3 += x.read(kb + 12u) * qwen_q8_0_to_f32(w3 & 0xFFu);
        b3 += x.read(kb + 13u) * qwen_q8_0_to_f32((w3 >> 8u) & 0xFFu);
        b3 += x.read(kb + 14u) * qwen_q8_0_to_f32((w3 >> 16u) & 0xFFu);
        b3 += x.read(kb + 15u) * qwen_q8_0_to_f32((w3 >> 24u) & 0xFFu);
        b0 += x.read(kb + 16u) * qwen_q8_0_to_f32(w4 & 0xFFu);
        b0 += x.read(kb + 17u) * qwen_q8_0_to_f32((w4 >> 8u) & 0xFFu);
        b0 += x.read(kb + 18u) * qwen_q8_0_to_f32((w4 >> 16u) & 0xFFu);
        b0 += x.read(kb + 19u) * qwen_q8_0_to_f32((w4 >> 24u) & 0xFFu);
        b1 += x.read(kb + 20u) * qwen_q8_0_to_f32(w5 & 0xFFu);
        b1 += x.read(kb + 21u) * qwen_q8_0_to_f32((w5 >> 8u) & 0xFFu);
        b1 += x.read(kb + 22u) * qwen_q8_0_to_f32((w5 >> 16u) & 0xFFu);
        b1 += x.read(kb + 23u) * qwen_q8_0_to_f32((w5 >> 24u) & 0xFFu);
        b2 += x.read(kb + 24u) * qwen_q8_0_to_f32(w6 & 0xFFu);
        b2 += x.read(kb + 25u) * qwen_q8_0_to_f32((w6 >> 8u) & 0xFFu);
        b2 += x.read(kb + 26u) * qwen_q8_0_to_f32((w6 >> 16u) & 0xFFu);
        b2 += x.read(kb + 27u) * qwen_q8_0_to_f32((w6 >> 24u) & 0xFFu);
        b3 += x.read(kb + 28u) * qwen_q8_0_to_f32(w7 & 0xFFu);
        b3 += x.read(kb + 29u) * qwen_q8_0_to_f32((w7 >> 8u) & 0xFFu);
        b3 += x.read(kb + 30u) * qwen_q8_0_to_f32((w7 >> 16u) & 0xFFu);
        b3 += x.read(kb + 31u) * qwen_q8_0_to_f32((w7 >> 24u) & 0xFFu);
        acc += ((b0 + b1) + (b2 + b3)) * s;
    };
    return acc;
}

// fp8_e4m3 (K % 4 == 0, group > 0, group % 4 == 0): one scale load per group.
[[nodiscard]] auto qwen_fallback_dot_fp8_groups(const BufferVar<float> &x, const BufferVar<uint32_t> &w,
                                                const BufferVar<float> &scales,
                                                Var<uint> x_base, Var<uint> w_base, Var<uint> scale_base,
                                                Var<uint> k, Var<uint> group) noexcept {
    // `w_base` is an ELEMENT index; fp8_e4m3 packs four codes per word.
    const auto word_base = w_base / 4u;
    Var<float> acc = def(0.0f);
    const auto words = k >> 2u;
    const auto group_words = group >> 2u;
    const auto groups = (k + group - 1u) / group;
    $for (gi, groups) {
        const auto s = scales.read(scale_base + gi);
        const auto w_begin = gi * group_words;
        const auto w_end = qwen_min_u32(w_begin + group_words, words);
        Var<float> b0 = def(0.0f), b1 = def(0.0f), b2 = def(0.0f), b3 = def(0.0f);
        $for (wi, w_begin, w_end) {
            const auto word = w.read(word_base + wi);
            const auto ki = wi * 4u;
            b0 += x.read(x_base + ki + 0u) * qwen_fp8_e4m3_to_f32_branchless(word & 0xFFu);
            b1 += x.read(x_base + ki + 1u) * qwen_fp8_e4m3_to_f32_branchless((word >> 8u) & 0xFFu);
            b2 += x.read(x_base + ki + 2u) * qwen_fp8_e4m3_to_f32_branchless((word >> 16u) & 0xFFu);
            b3 += x.read(x_base + ki + 3u) * qwen_fp8_e4m3_to_f32_branchless((word >> 24u) & 0xFFu);
        };
        acc += ((b0 + b1) + (b2 + b3)) * s;
    };
    return acc;
}

// w4 (K % 8 == 0, group > 0, group % 8 == 0): one scale load per group, 8 signed
// int4 codes per word.
[[nodiscard]] auto qwen_fallback_dot_w4_groups(const BufferVar<float> &x, const BufferVar<uint32_t> &w,
                                               const BufferVar<float> &scales,
                                               Var<uint> x_base, Var<uint> w_base, Var<uint> scale_base,
                                               Var<uint> k, Var<uint> group) noexcept {
    // `w_base` is an ELEMENT index; w4 packs eight codes per word.
    const auto word_base = w_base / 8u;
    Var<float> acc = def(0.0f);
    const auto words = k >> 3u;
    const auto group_words = group >> 3u;
    const auto groups = (k + group - 1u) / group;
    $for (gi, groups) {
        const auto s = scales.read(scale_base + gi);
        const auto w_begin = gi * group_words;
        const auto w_end = qwen_min_u32(w_begin + group_words, words);
        Var<float> b0 = def(0.0f), b1 = def(0.0f), b2 = def(0.0f), b3 = def(0.0f);
$for (wi, w_begin, w_end) {
              const auto word = w.read(word_base + wi);
              const auto ki = wi * 8u;
              b0 += x.read(x_base + ki + 0u) * qwen_w4_to_f32(word & 0xFu);
            b0 += x.read(x_base + ki + 1u) * qwen_w4_to_f32((word >> 4u) & 0xFu);
            b1 += x.read(x_base + ki + 2u) * qwen_w4_to_f32((word >> 8u) & 0xFu);
            b1 += x.read(x_base + ki + 3u) * qwen_w4_to_f32((word >> 12u) & 0xFu);
            b2 += x.read(x_base + ki + 4u) * qwen_w4_to_f32((word >> 16u) & 0xFu);
            b2 += x.read(x_base + ki + 5u) * qwen_w4_to_f32((word >> 20u) & 0xFu);
            b3 += x.read(x_base + ki + 6u) * qwen_w4_to_f32((word >> 24u) & 0xFu);
            b3 += x.read(x_base + ki + 7u) * qwen_w4_to_f32((word >> 28u) & 0xFu);
        };
        acc += ((b0 + b1) + (b2 + b3)) * s;
    };
    return acc;
}

// The single-stream packed dot every GEMV/GEMM/gate row uses.
[[nodiscard]] auto qwen_fallback_dot_packed(const BufferVar<float> &x, const BufferVar<uint32_t> &w,
                                            const BufferVar<float> &scales,
                                            Var<uint> x_base, Var<uint> w_base, Var<uint> scale_base,
                                            Var<uint> k, Var<uint> group,
                                            QwenWeightFormat format) noexcept {
    Var<float> acc = def(0.0f);
    if (format == QwenWeightFormat::bf16) {
        $if ((k & 1u) == 0u) {
            acc = qwen_fallback_dot_bf16_pairs(x, w, x_base, w_base, k >> 1u);
        } $else {
            acc = qwen_fallback_dot_scalar(x, w, scales, x_base, w_base, scale_base, k, group, format);
        };
    } else if (format == QwenWeightFormat::w4) {
        $if ((k & 7u) == 0u & group > 0u & (group & 7u) == 0u) {
            acc = qwen_fallback_dot_w4_groups(x, w, scales, x_base, w_base, scale_base, k, group);
        } $else {
            acc = qwen_fallback_dot_scalar(x, w, scales, x_base, w_base, scale_base, k, group, format);
        };
    } else if (format == QwenWeightFormat::q8_0) {
        $if ((k & 31u) == 0u & group == 32u) {
            acc = qwen_fallback_dot_q8_blocks(x, w, scales, x_base, w_base, scale_base, k);
        } $else {
            acc = qwen_fallback_dot_scalar(x, w, scales, x_base, w_base, scale_base, k, group, format);
        };
    } else {
        $if ((k & 3u) == 0u & group > 0u & (group & 3u) == 0u) {
            acc = qwen_fallback_dot_fp8_groups(x, w, scales, x_base, w_base, scale_base, k, group);
        } $else {
            acc = qwen_fallback_dot_scalar(x, w, scales, x_base, w_base, scale_base, k, group, format);
        };
    }
    return acc;
}

// The TWO-stream packed dot of the fused FFN decode: gate and up share ONE pass
// over x (every activation element is loaded once per K and feeds both streams),
// with the same word unrolling / scale hoisting as the single-stream form.
void qwen_fallback_dot_packed_dual(const BufferVar<float> &x,
                                   const BufferVar<uint32_t> &gw, const BufferVar<float> &gs,
                                   const BufferVar<uint32_t> &uw, const BufferVar<float> &us,
                                   Var<uint> x_base, Var<uint> w_base, Var<uint> scale_base,
                                   Var<uint> k, Var<uint> group, QwenWeightFormat format,
                                   Var<float> &gate_acc, Var<float> &up_acc) noexcept {
    // `w_base` is an ELEMENT index; the packed word base depends on the format.
    const auto word_base = w_base / (format == QwenWeightFormat::bf16 ? 2u
                           : format == QwenWeightFormat::w4      ? 8u
                                                                 : 4u);
    Var<float> g = def(0.0f);
    Var<float> u = def(0.0f);
    if (format == QwenWeightFormat::bf16) {
        $if ((k & 1u) == 0u) {
            const auto words = k >> 1u;
            Var<float> g0 = def(0.0f), g1 = def(0.0f), g2 = def(0.0f), g3 = def(0.0f);
            Var<float> u0 = def(0.0f), u1 = def(0.0f), u2 = def(0.0f), u3 = def(0.0f);
            $for (q, words >> 2u) {
                const auto wi = q * 4u;
                const auto ki = wi * 2u;
                const auto x0 = x.read(x_base + ki + 0u);
                const auto x1 = x.read(x_base + ki + 1u);
                const auto x2 = x.read(x_base + ki + 2u);
                const auto x3 = x.read(x_base + ki + 3u);
                const auto x4 = x.read(x_base + ki + 4u);
                const auto x5 = x.read(x_base + ki + 5u);
                const auto x6 = x.read(x_base + ki + 6u);
                const auto x7 = x.read(x_base + ki + 7u);
                const auto gw0 = gw.read(word_base + wi + 0u);
                const auto gw1 = gw.read(word_base + wi + 1u);
                const auto gw2 = gw.read(word_base + wi + 2u);
                const auto gw3 = gw.read(word_base + wi + 3u);
                const auto uw0 = uw.read(word_base + wi + 0u);
                const auto uw1 = uw.read(word_base + wi + 1u);
                const auto uw2 = uw.read(word_base + wi + 2u);
                const auto uw3 = uw.read(word_base + wi + 3u);
                g0 += x0 * qwen_bf16_to_f32(gw0 & 0xFFFFu);
                g0 += x1 * qwen_bf16_to_f32(gw0 >> 16u);
                g1 += x2 * qwen_bf16_to_f32(gw1 & 0xFFFFu);
                g1 += x3 * qwen_bf16_to_f32(gw1 >> 16u);
                g2 += x4 * qwen_bf16_to_f32(gw2 & 0xFFFFu);
                g2 += x5 * qwen_bf16_to_f32(gw2 >> 16u);
                g3 += x6 * qwen_bf16_to_f32(gw3 & 0xFFFFu);
                g3 += x7 * qwen_bf16_to_f32(gw3 >> 16u);
                u0 += x0 * qwen_bf16_to_f32(uw0 & 0xFFFFu);
                u0 += x1 * qwen_bf16_to_f32(uw0 >> 16u);
                u1 += x2 * qwen_bf16_to_f32(uw1 & 0xFFFFu);
                u1 += x3 * qwen_bf16_to_f32(uw1 >> 16u);
                u2 += x4 * qwen_bf16_to_f32(uw2 & 0xFFFFu);
                u2 += x5 * qwen_bf16_to_f32(uw2 >> 16u);
                u3 += x6 * qwen_bf16_to_f32(uw3 & 0xFFFFu);
                u3 += x7 * qwen_bf16_to_f32(uw3 >> 16u);
            };
            Var<float> g_tail = def(0.0f);
            Var<float> u_tail = def(0.0f);
            $for (wi, (words >> 2u) * 4u, words) {
                const auto ki = wi * 2u;
                const auto x0 = x.read(x_base + ki + 0u);
                const auto x1 = x.read(x_base + ki + 1u);
                const auto gwv = gw.read(word_base + wi);
                const auto uwv = uw.read(word_base + wi);
                g_tail += x0 * qwen_bf16_to_f32(gwv & 0xFFFFu);
                g_tail += x1 * qwen_bf16_to_f32(gwv >> 16u);
                u_tail += x0 * qwen_bf16_to_f32(uwv & 0xFFFFu);
                u_tail += x1 * qwen_bf16_to_f32(uwv >> 16u);
            };
            g = ((g0 + g1) + (g2 + g3)) + g_tail;
            u = ((u0 + u1) + (u2 + u3)) + u_tail;
        } $else {
            g = qwen_fallback_dot_scalar(x, gw, gs, x_base, w_base, scale_base, k, group, format);
            u = qwen_fallback_dot_scalar(x, uw, us, x_base, w_base, scale_base, k, group, format);
        };
    } else if (format == QwenWeightFormat::w4) {
        $if ((k & 7u) == 0u & group > 0u & (group & 7u) == 0u) {
            const auto words = k >> 3u;
            const auto group_words = group >> 3u;
            const auto groups = (k + group - 1u) / group;
            $for (gi, groups) {
                const auto sg = gs.read(scale_base + gi);
                const auto su = us.read(scale_base + gi);
                const auto w_begin = gi * group_words;
                const auto w_end = qwen_min_u32(w_begin + group_words, words);
                Var<float> g0 = def(0.0f), g1 = def(0.0f), g2 = def(0.0f), g3 = def(0.0f);
                Var<float> u0 = def(0.0f), u1 = def(0.0f), u2 = def(0.0f), u3 = def(0.0f);
                $for (wi, w_begin, w_end) {
                    const auto ki = wi * 8u;
                    const auto x0 = x.read(x_base + ki + 0u);
                    const auto x1 = x.read(x_base + ki + 1u);
                    const auto x2 = x.read(x_base + ki + 2u);
                    const auto x3 = x.read(x_base + ki + 3u);
                    const auto x4 = x.read(x_base + ki + 4u);
                    const auto x5 = x.read(x_base + ki + 5u);
                    const auto x6 = x.read(x_base + ki + 6u);
                    const auto x7 = x.read(x_base + ki + 7u);
                    const auto gwv = gw.read(word_base + wi);
                    const auto uwv = uw.read(word_base + wi);
                    g0 += x0 * qwen_w4_to_f32(gwv & 0xFu);
                    g0 += x1 * qwen_w4_to_f32((gwv >> 4u) & 0xFu);
                    g1 += x2 * qwen_w4_to_f32((gwv >> 8u) & 0xFu);
                    g1 += x3 * qwen_w4_to_f32((gwv >> 12u) & 0xFu);
                    g2 += x4 * qwen_w4_to_f32((gwv >> 16u) & 0xFu);
                    g2 += x5 * qwen_w4_to_f32((gwv >> 20u) & 0xFu);
                    g3 += x6 * qwen_w4_to_f32((gwv >> 24u) & 0xFu);
                    g3 += x7 * qwen_w4_to_f32((gwv >> 28u) & 0xFu);
                    u0 += x0 * qwen_w4_to_f32(uwv & 0xFu);
                    u0 += x1 * qwen_w4_to_f32((uwv >> 4u) & 0xFu);
                    u1 += x2 * qwen_w4_to_f32((uwv >> 8u) & 0xFu);
                    u1 += x3 * qwen_w4_to_f32((uwv >> 12u) & 0xFu);
                    u2 += x4 * qwen_w4_to_f32((uwv >> 16u) & 0xFu);
                    u2 += x5 * qwen_w4_to_f32((uwv >> 20u) & 0xFu);
                    u3 += x6 * qwen_w4_to_f32((uwv >> 24u) & 0xFu);
                    u3 += x7 * qwen_w4_to_f32((uwv >> 28u) & 0xFu);
                };
                g = g + ((g0 + g1) + (g2 + g3)) * sg;
                u = u + ((u0 + u1) + (u2 + u3)) * su;
            };
        } $else {
            g = qwen_fallback_dot_scalar(x, gw, gs, x_base, w_base, scale_base, k, group, format);
            u = qwen_fallback_dot_scalar(x, uw, us, x_base, w_base, scale_base, k, group, format);
        };
    } else if (format == QwenWeightFormat::q8_0) {
        $if ((k & 31u) == 0u & group == 32u) {
            // One FP32 block scale per 8 words (GGUF block 32), hoisted once.
            const auto group_words = group >> 2u;
            const auto groups = (k + group - 1u) / group;
            $for (gi, groups) {
                const auto sg = gs.read(scale_base + gi);
                const auto su = us.read(scale_base + gi);
                const auto w_begin = gi * group_words;
                Var<float> g0 = def(0.0f), g1 = def(0.0f), g2 = def(0.0f), g3 = def(0.0f);
                Var<float> u0 = def(0.0f), u1 = def(0.0f), u2 = def(0.0f), u3 = def(0.0f);
                $for (wi, w_begin, w_begin + group_words) {
                    const auto ki = wi * 4u;
                    const auto x0 = x.read(x_base + ki + 0u);
                    const auto x1 = x.read(x_base + ki + 1u);
                    const auto x2 = x.read(x_base + ki + 2u);
                    const auto x3 = x.read(x_base + ki + 3u);
                    const auto gwv = gw.read(word_base + wi);
                    const auto uwv = uw.read(word_base + wi);
                    g0 += x0 * qwen_q8_0_to_f32(gwv & 0xFFu);
                    g1 += x1 * qwen_q8_0_to_f32((gwv >> 8u) & 0xFFu);
                    g2 += x2 * qwen_q8_0_to_f32((gwv >> 16u) & 0xFFu);
                    g3 += x3 * qwen_q8_0_to_f32((gwv >> 24u) & 0xFFu);
                    u0 += x0 * qwen_q8_0_to_f32(uwv & 0xFFu);
                    u1 += x1 * qwen_q8_0_to_f32((uwv >> 8u) & 0xFFu);
                    u2 += x2 * qwen_q8_0_to_f32((uwv >> 16u) & 0xFFu);
                    u3 += x3 * qwen_q8_0_to_f32((uwv >> 24u) & 0xFFu);
                };
                g = g + ((g0 + g1) + (g2 + g3)) * sg;
                u = u + ((u0 + u1) + (u2 + u3)) * su;
            };
        } $else {
            g = qwen_fallback_dot_scalar(x, gw, gs, x_base, w_base, scale_base, k, group, format);
            u = qwen_fallback_dot_scalar(x, uw, us, x_base, w_base, scale_base, k, group, format);
        };
    } else {
        $if ((k & 3u) == 0u & group > 0u & (group & 3u) == 0u) {
            const auto words = k >> 2u;
            const auto group_words = group >> 2u;
            const auto groups = (k + group - 1u) / group;
            $for (gi, groups) {
                const auto sg = gs.read(scale_base + gi);
                const auto su = us.read(scale_base + gi);
                const auto w_begin = gi * group_words;
                const auto w_end = qwen_min_u32(w_begin + group_words, words);
                Var<float> g0 = def(0.0f), g1 = def(0.0f), g2 = def(0.0f), g3 = def(0.0f);
                Var<float> u0 = def(0.0f), u1 = def(0.0f), u2 = def(0.0f), u3 = def(0.0f);
                $for (wi, w_begin, w_end) {
                    const auto ki = wi * 4u;
                    const auto x0 = x.read(x_base + ki + 0u);
                    const auto x1 = x.read(x_base + ki + 1u);
                    const auto x2 = x.read(x_base + ki + 2u);
                    const auto x3 = x.read(x_base + ki + 3u);
                    const auto gwv = gw.read(word_base + wi);
                    const auto uwv = uw.read(word_base + wi);
                    g0 += x0 * qwen_fp8_e4m3_to_f32_branchless(gwv & 0xFFu);
                    g1 += x1 * qwen_fp8_e4m3_to_f32_branchless((gwv >> 8u) & 0xFFu);
                    g2 += x2 * qwen_fp8_e4m3_to_f32_branchless((gwv >> 16u) & 0xFFu);
                    g3 += x3 * qwen_fp8_e4m3_to_f32_branchless((gwv >> 24u) & 0xFFu);
                    u0 += x0 * qwen_fp8_e4m3_to_f32_branchless(uwv & 0xFFu);
                    u1 += x1 * qwen_fp8_e4m3_to_f32_branchless((uwv >> 8u) & 0xFFu);
                    u2 += x2 * qwen_fp8_e4m3_to_f32_branchless((uwv >> 16u) & 0xFFu);
                    u3 += x3 * qwen_fp8_e4m3_to_f32_branchless((uwv >> 24u) & 0xFFu);
                };
                g = g + ((g0 + g1) + (g2 + g3)) * sg;
                u = u + ((u0 + u1) + (u2 + u3)) * su;
            };
        } $else {
            g = qwen_fallback_dot_scalar(x, gw, gs, x_base, w_base, scale_base, k, group, format);
            u = qwen_fallback_dot_scalar(x, uw, us, x_base, w_base, scale_base, k, group, format);
        };
    }
    gate_acc = g;
    up_acc = u;
}

}// namespace

// ---------------------------------------------------------------------------
// 1. Zero-centered RMSNorm, one thread per row.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenRmsNormKernel make_qwen_fallback_rmsnorm_kernel(
    QwenNormEpilogue epilogue) noexcept {
    QwenRmsNormKernel kernel = [epilogue](BufferFloat x, BufferFloat w, BufferFloat residual,
                                          BufferFloat y, BufferFloat sum_out,
                                          Var<uint> rows, Var<uint> dim, Var<float> eps) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(1u);
        set_name(epilogue == QwenNormEpilogue::residual ? "qwen_fallback_rmsnorm_residual"
                 : epilogue == QwenNormEpilogue::snapshot ? "qwen_fallback_rmsnorm_snapshot"
                                                          : "qwen_fallback_rmsnorm");
        const auto row = qwen_linear_id();
        $if (row < rows & dim > 0u) {
            const auto base = row * dim;
            // Pass 1: sum of squares (and the epilogue's own store, exactly like
            // the reference: residual = x + residual, snapshot = the bit-exact
            // copy of x).
            Var<float> sumsq = def(0.0f);
            $for (i, dim) {
                Var<float> v = x.read(base + i);
                if (epilogue == QwenNormEpilogue::residual) {
                    v += residual.read(base + i);
                    sum_out.write(base + i, v);
                } else if (epilogue == QwenNormEpilogue::snapshot) {
                    sum_out.write(base + i, v);
                }
                sumsq += v * v;
            };
            const auto inv = rsqrt(sumsq / cast<float>(dim) + eps);
            // Pass 2: normalize. plain re-reads x; residual/snapshot normalize the
            // value this thread just stored in sum_out. The direct (pre-added)
            // GGUF norm weight is multiplied, never 1+w.
            $for (i, dim) {
                const auto v = epilogue == QwenNormEpilogue::plain
                                   ? x.read(base + i)
                                   : sum_out.read(base + i);
                y.write(base + i, v * inv * w.read(i));
            };
        };
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_rmsnorm_dispatch(
    uint64_t rows, uint64_t dim) noexcept {
    if (dim > 0xFFFFFFFFull) {
        return Result<QwenLaunch1D>::failure(err_overflow("fallback norm dim exceeds uint32"));
    }
    const auto n = checked_product_u32(rows, dim, "fallback norm elements");
    if (!n.ok()) { return Result<QwenLaunch1D>::failure(n.status); }
    auto plan = plan_qwen_threads(rows, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 2. Packed GEMV, one thread per output row.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGemvKernel make_qwen_fallback_gemv_kernel(
    QwenWeightFormat format, QwenMatmulEpilogue epilogue) noexcept {
    QwenGemvKernel kernel = [format, epilogue](BufferFloat x, BufferUInt w, BufferFloat scales,
                                               BufferFloat residual, BufferFloat y,
                                               Var<uint> m, Var<uint> n, Var<uint> k,
                                               Var<uint> group) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(1u);
        set_name(luisa::string{"qwen_fallback_gemv"} + qwen_format_name_suffix(format));
        const auto col = qwen_linear_id();
        $if (col < n & k > 0u & m > 0u) {
            const auto w_base = col * k;
            Var<uint> scale_base = def(0u);
            if (format != QwenWeightFormat::bf16) {
                scale_base = col * ((k + group - 1u) / group);
            }
            $for (mi, m) {
                const auto acc = qwen_fallback_dot_packed(x, w, scales, mi * k, w_base, scale_base,
                                                          k, group, format);
                const auto idx = mi * n + col;
                Var<float> v = acc;
                if (epilogue == QwenMatmulEpilogue::residual) {
                    v += residual.read(idx);
                }
                y.write(idx, v);
            };
        };
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gemv_dispatch(
    uint64_t m, uint64_t n, uint64_t k) noexcept {
    if (m == 0u || m > kQwenGemvMaxM) {
        return Result<QwenLaunch1D>::failure(err_invalid("gemv M must be in [1,4]"));
    }
    const auto xk = checked_product_u32(m, k, "gemv x");
    if (!xk.ok()) { return Result<QwenLaunch1D>::failure(xk.status); }
    const auto wn = checked_product_u32(n, k, "gemv weights");
    if (!wn.ok()) { return Result<QwenLaunch1D>::failure(wn.status); }
    const auto yn = checked_product_u32(m, n, "gemv output");
    if (!yn.ok()) { return Result<QwenLaunch1D>::failure(yn.status); }
    auto plan = plan_qwen_threads(n, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 3. Packed GEMM prefill, one thread per output element. Same (row, col)
// recovery from the folded 2D plan (padded_cols stride) as the reference.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGemmKernel make_qwen_fallback_gemm_kernel(
    QwenWeightFormat format, QwenMatmulEpilogue epilogue) noexcept {
    QwenGemmKernel kernel = [format, epilogue](BufferFloat x, BufferUInt w, BufferFloat scales,
                                               BufferFloat residual, BufferFloat y,
                                               Var<uint> m, Var<uint> n, Var<uint> k,
                                               Var<uint> group, Var<uint> padded_cols) noexcept {
        set_block_size(16u, 16u, 1u);
        set_warp_size(1u);
        set_name(luisa::string{"qwen_fallback_gemm"} + qwen_format_name_suffix(format));
        const auto linear = qwen_linear_id();
        const auto row = linear / padded_cols;
        const auto col = linear % padded_cols;
        $if (row < m & col < n & k > 0u) {
            Var<uint> scale_base = def(0u);
            if (format != QwenWeightFormat::bf16) {
                scale_base = col * ((k + group - 1u) / group);
            }
            const auto acc = qwen_fallback_dot_packed(x, w, scales, row * k, col * k, scale_base,
                                                      k, group, format);
            const auto idx = row * n + col;
            Var<float> v = acc;
            if (epilogue == QwenMatmulEpilogue::residual) {
                v += residual.read(idx);
            }
            y.write(idx, v);
        };
    };
    return kernel;
}

// ---------------------------------------------------------------------------
// 4. Fused FFN decode: gate + up in ONE pass over x, then silu(gate)*up.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenFfnDecodeKernel make_qwen_fallback_ffn_decode_kernel(
    QwenWeightFormat format) noexcept {
    QwenFfnDecodeKernel kernel = [format](BufferFloat x, BufferUInt gate_w,
                                          BufferFloat gate_scales, BufferUInt up_w,
                                          BufferFloat up_scales, BufferFloat out,
                                          Var<uint> f, Var<uint> k, Var<uint> group) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(1u);
        set_name(luisa::string{"qwen_fallback_ffn_decode"} + qwen_format_name_suffix(format));
        const auto row = qwen_linear_id();
        $if (row < f & k > 0u) {
            const auto w_base = row * k;
            Var<uint> scale_base = def(0u);
            if (format != QwenWeightFormat::bf16) {
                scale_base = row * ((k + group - 1u) / group);
            }
            Var<float> gate_acc = def(0.0f);
            Var<float> up_acc = def(0.0f);
            qwen_fallback_dot_packed_dual(x, gate_w, gate_scales, up_w, up_scales,
                                         0u, w_base, scale_base, k, group, format,
                                         gate_acc, up_acc);
            out.write(row, qwen_silu(gate_acc) * up_acc);
        };
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_ffn_decode_dispatch(
    uint64_t f, uint64_t k, QwenWeightFormat format, uint32_t group) noexcept {
    if (auto s = validate_qwen_fallback_packed_row(k, format, group); !s.ok()) {
        return Result<QwenLaunch1D>::failure(std::move(s));
    }
    const auto xk = checked_product_u32(1u, k, "fused FFN x");
    if (!xk.ok()) { return Result<QwenLaunch1D>::failure(xk.status); }
    const auto wn = checked_product_u32(f, k, "fused FFN weights");
    if (!wn.ok()) { return Result<QwenLaunch1D>::failure(wn.status); }
    auto plan = plan_qwen_threads(f, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 5. Fused attention prepare (split + QK RMSNorm + partial RoPE + KV append).
// One thread per (token, head, kind) row; the whole head belongs to that thread,
// so each RoPE pair is evaluated ONCE (one qwen_rope_pair for BOTH channels) and
// the unrotated tail is a straight copy of the normalized value.
// ---------------------------------------------------------------------------
namespace {

void qwen_fallback_attn_prepare_body(
    const BufferFloat &q_proj, const BufferFloat &k_proj, const BufferFloat &v_proj,
    const BufferFloat &q_norm_w, const BufferFloat &k_norm_w, const BufferInt &positions,
    const BufferFloat &q_out, const BufferFloat &gate_out,
    const BufferFloat &k_out, const BufferFloat &v_out,
    const BufferFloat &k_cache, const BufferFloat &v_cache,
    Var<uint> base, Var<uint> tokens, Var<uint> q_heads, Var<uint> kv_heads,
    Var<uint> head_dim, Var<uint> rope_dim, Var<float> theta, Var<float> eps,
    Var<uint> cache_capacity, Var<uint> q_rows, Var<uint> k_rows, Var<uint> v_rows,
    bool implicit, bool append_kv, QwenKvStorage kv) noexcept {
    set_block_size(32u, 1u, 1u);
    set_warp_size(1u);
    const auto row_id = qwen_linear_id();
    const auto total_rows = q_rows + k_rows + v_rows;
    // One thread per (token, head, kind) row; kind order Q, K, V (reference).
    $if (row_id < total_rows & head_dim > 0u & tokens > 0u) {
        Var<uint> kind = def(0u);// 0 = Q, 1 = K, 2 = V
        Var<uint> row = def(row_id);
        $if (row >= q_rows) {
            row -= q_rows;
            kind = 1u;
            $if (row >= k_rows) {
                row -= k_rows;
                kind = 2u;
            };
        };
        Var<uint> heads = q_heads;
        $if (kind != 0u) { heads = kv_heads; };
        const auto t = row / heads;
        const auto h = row % heads;
        const auto pos = implicit ? cast<float>(base + t) : cast<float>(positions.read(t));
        // The rotated prefix is [0, rope_dim) in (p, p + rope_dim/2) pairs; the
        // tail [rope_dim, head_dim) passes through. `rope_dim` must be even and
        // <= head_dim (validate_qwen_config / validate_qwen_attn_prepare_inputs).
        const auto half = rope_dim / 2u;
        $if (kind == 0u) {
            // Q row: source stride 2*head_dim per head ([Q|gate]).
            const auto src = (t * q_heads + h) * (2u * head_dim);
            const auto dst = (t * q_heads + h) * head_dim;
            Var<float> sumsq = def(0.0f);
            $for (i, head_dim) {
                const auto v = q_proj.read(src + i);
                sumsq += v * v;
            };
            const auto inv = rsqrt(sumsq / cast<float>(head_dim) + eps);
            $for (p, half) {
                const auto x0 = q_proj.read(src + p) * inv * q_norm_w.read(p);
                const auto x1 = q_proj.read(src + p + half) * inv * q_norm_w.read(p + half);
                const auto rr = qwen_rope_pair(x0, x1, pos, p, rope_dim, theta);
                q_out.write(dst + p, rr.get<0>());
                q_out.write(dst + p + half, rr.get<1>());
            };
            $for (i, rope_dim, head_dim) {
                q_out.write(dst + i, q_proj.read(src + i) * inv * q_norm_w.read(i));
            };
            // Gate: raw copy, no norm/rope.
            $for (i, head_dim) {
                gate_out.write(dst + i, q_proj.read(src + head_dim + i));
            };
        } $else {
            const auto src = (t * kv_heads + h) * head_dim;
            const auto dst = src;
            $if (kind == 1u) {
                Var<float> sumsq = def(0.0f);
                $for (i, head_dim) {
                    const auto v = k_proj.read(src + i);
                    sumsq += v * v;
                };
                const auto inv = rsqrt(sumsq / cast<float>(head_dim) + eps);
                $for (p, half) {
                    const auto x0 = k_proj.read(src + p) * inv * k_norm_w.read(p);
                    const auto x1 = k_proj.read(src + p + half) * inv * k_norm_w.read(p + half);
                    const auto rr = qwen_rope_pair(x0, x1, pos, p, rope_dim, theta);
                    const auto k_lo = rr.get<0>();
                    const auto k_hi = rr.get<1>();
                    k_out.write(dst + p, k_lo);
                    k_out.write(dst + p + half, k_hi);
                    if (append_kv) {
                        // Inline append exists for the FP32 element view only (a
                        // packed store needs both codes of a word in one thread;
                        // the factories assert that).
                        $if (base + t < cache_capacity) {
                            k_cache.write(qwen_kv_code_index(base + t, h, p, kv_heads, head_dim,
                                                             cache_capacity, kv.blocked()),
                                          k_lo);
                            k_cache.write(qwen_kv_code_index(base + t, h, p + half, kv_heads,
                                                             head_dim, cache_capacity, kv.blocked()),
                                          k_hi);
                        };
                    }
                };
                $for (i, rope_dim, head_dim) {
                    const auto v = k_proj.read(src + i) * inv * k_norm_w.read(i);
                    k_out.write(dst + i, v);
                    if (append_kv) {
                        $if (base + t < cache_capacity) {
                            k_cache.write(qwen_kv_code_index(base + t, h, i, kv_heads, head_dim,
                                                             cache_capacity, kv.blocked()),
                                          v);
                        };
                    }
                };
            } $else {
                $for (i, head_dim) {
                    const auto v = v_proj.read(src + i);
                    v_out.write(dst + i, v);
                    if (append_kv) {
                        $if (base + t < cache_capacity) {
                            v_cache.write(qwen_kv_code_index(base + t, h, i, kv_heads, head_dim,
                                                             cache_capacity, kv.blocked()),
                                          v);
                        };
                    }
                };
            };
        };
    };
}

}// namespace

[[nodiscard]] QwenAttnPrepareKernel make_qwen_fallback_attn_prepare_kernel(
    bool append_kv, bool implicit_position_ramp, QwenKvStorage kv) noexcept {
    // A packed cache is appended through make_qwen_kv_append_packed_kernel (two
    // adjacent channels share a word); same refusal as the reference factory.
    LUISA_ASSERT(!append_kv || !kv.packed_words(),
                 "make_qwen_fallback_attn_prepare_kernel cannot append a packed KV cache inline");
    QwenAttnPrepareKernel kernel = [append_kv, implicit_position_ramp, kv](
                                       BufferFloat q_proj, BufferFloat k_proj, BufferFloat v_proj,
                                       BufferFloat q_norm_w, BufferFloat k_norm_w, BufferInt positions,
                                       BufferFloat q_out, BufferFloat gate_out,
                                       BufferFloat k_out, BufferFloat v_out,
                                       BufferFloat k_cache, BufferFloat v_cache,
                                       Var<uint> tokens, Var<uint> q_heads, Var<uint> kv_heads,
                                       Var<uint> head_dim, Var<uint> rope_dim,
                                       Var<float> theta, Var<float> eps,
                                       Var<uint> pos0, Var<uint> cache_capacity,
                                       Var<uint> q_rows, Var<uint> k_rows,
                                       Var<uint> v_rows) noexcept {
        set_name(append_kv ? "qwen_fallback_attn_prepare_append"
                           : "qwen_fallback_attn_prepare");
        qwen_fallback_attn_prepare_body(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, positions,
                                        q_out, gate_out, k_out, v_out, k_cache, v_cache,
                                        pos0, tokens, q_heads, kv_heads, head_dim, rope_dim,
                                        theta, eps, cache_capacity, q_rows, k_rows, v_rows,
                                        implicit_position_ramp, append_kv, kv);
    };
    return kernel;
}

[[nodiscard]] QwenAttnPrepareDevKernel make_qwen_fallback_attn_prepare_dev_kernel(
    bool append_kv, QwenKvStorage kv) noexcept {
    LUISA_ASSERT(!append_kv || !kv.packed_words(),
                 "make_qwen_fallback_attn_prepare_dev_kernel cannot append a packed KV cache inline");
    QwenAttnPrepareDevKernel kernel = [append_kv, kv](
                                          BufferFloat q_proj, BufferFloat k_proj, BufferFloat v_proj,
                                          BufferFloat q_norm_w, BufferFloat k_norm_w,
                                          BufferInt positions,
                                          BufferFloat q_out, BufferFloat gate_out,
                                          BufferFloat k_out, BufferFloat v_out,
                                          BufferFloat k_cache, BufferFloat v_cache,
                                          BufferUInt state,
                                          Var<uint> tokens, Var<uint> q_heads, Var<uint> kv_heads,
                                          Var<uint> head_dim, Var<uint> rope_dim,
                                          Var<float> theta, Var<float> eps,
                                          Var<uint> cache_capacity,
                                          Var<uint> q_rows, Var<uint> k_rows,
                                          Var<uint> v_rows) noexcept {
        set_name("qwen_fallback_attn_prepare_dev");
        // A decode step always writes its own K/V at the device-resident position,
        // so append is unconditional and the ramp is implicit; the `positions`
        // buffer stays bound (the caller passes the id staging view) and is never
        // read -- exactly like make_qwen_attn_prepare_dev_kernel.
        qwen_fallback_attn_prepare_body(q_proj, k_proj, v_proj, q_norm_w, k_norm_w, positions,
                                        q_out, gate_out, k_out, v_out, k_cache, v_cache,
                                        state.read(qwen_dec_state_position),
                                        tokens, q_heads, kv_heads, head_dim, rope_dim, theta, eps,
                                        cache_capacity, q_rows, k_rows, v_rows,
                                        true, append_kv, kv);
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_attn_prepare_dispatch(
    uint64_t tokens, const QwenDslConfig &cfg) noexcept {
    const auto heads = static_cast<uint64_t>(cfg.q_heads) + 2u * cfg.kv_heads;
    const auto rows = checked_product_u32(tokens, heads, "fallback attention prepare rows");
    if (!rows.ok()) { return Result<QwenLaunch1D>::failure(rows.status); }
    auto plan = plan_qwen_threads(*rows.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 6. FP8 E4M3 KV append with online per-(kv_head, 64-position block) scales.
// One thread per (touched block, kv_head): the reference's two phases run
// serially, so the block maximum is an in-thread maximum and the scale-grow
// decision plus the whole-prefix rewrite produce the same words and scales as the
// block-cooperative realization (no cross-lane race exists to guard against).
// ---------------------------------------------------------------------------
namespace {

void qwen_fallback_kv_append_fp8_region(const BufferFloat &src, const BufferUInt &cache,
                                        const BufferFloat &scale_buf,
                                        Var<uint> head, Var<uint> block,
                                        Var<uint> new_begin, Var<uint> new_end,
                                        Var<uint> base_pos, Var<uint> head_dim,
                                        Var<uint> kv_heads, Var<uint> block_count) noexcept {
    const auto row_words = head_dim / 4u;// 4 E4M3 codes per word
    const auto scale_slot = head * block_count + block;
    // ---- phase 1: maximum magnitude over the NEW rows ----------------------
    Var<float> block_max = def(0.0f);
    $for (i, new_begin * row_words, new_end * row_words) {
        const auto pos_in_block = i / row_words;
        const auto c = (i % row_words) * 4u;
        const auto row = block * qwen_kv_position_block + pos_in_block - base_pos;
        const auto base = (row * kv_heads + head) * head_dim + c;
        for (uint32_t j = 0u; j < 4u; j++) {
            const auto value = src.read(base + j);
            const auto magnitude = ite(value < 0.0f, -value, value);
            // A non-finite value contributes one full-scale unit, so even an
            // inf/NaN-only block keeps a positive scale and its invalid code
            // instead of becoming a zero row.
            block_max = max(block_max, ite(qwen_kv_counts_for_max(value), magnitude,
                                           static_cast<float>(kFp8E4M3Max)));
        }
    };
    // ---- phase 2: publish the scale, then write (or rewrite) the words -----
    const auto old_scale = scale_buf.read(scale_slot);
    const auto new_scale = max(old_scale, qwen_kv_block_scale_from_max(block_max));
    scale_buf.write(scale_slot, new_scale);
    // `grows` is exactly "max_abs > 448*old": a block whose maximum does not grow
    // keeps its scale AND every earlier byte.
    const auto first_word = ite(new_scale > old_scale, 0u, new_begin * row_words);
    $for (i, first_word, new_end * row_words) {
        const auto pos_in_block = i / row_words;
        const auto c = (i % row_words) * 4u;
        const auto code = qwen_kv_blocked_code(head, block, pos_in_block, c, head_dim, block_count);
        Var<uint> word = def(0u);
        $if (pos_in_block < new_begin) {
            // Stored earlier: re-encode the SAME value against the new scale, so no
            // old code is ever left paired with a new scale.
            const auto old_word = cache.read(code / 4u);
            for (uint32_t j = 0u; j < 4u; j++) {
                const auto value =
                    qwen_fp8_e4m3_to_f32_branchless((old_word >> (8u * j)) & 0xFFu) * old_scale;
                word = word | (qwen_fp8_code_scaled(value, new_scale) << (8u * j));
            }
        } $else {
            const auto row = block * qwen_kv_position_block + pos_in_block - base_pos;
            const auto base = (row * kv_heads + head) * head_dim + c;
            for (uint32_t j = 0u; j < 4u; j++) {
                word = word | (qwen_fp8_code_scaled(src.read(base + j), new_scale) << (8u * j));
            }
        };
        cache.write(code / 4u, word);
    };
}

}// namespace

[[nodiscard]] QwenKvAppendFp8Kernel make_qwen_fallback_kv_append_fp8_kernel(
    QwenKvStorage kv, bool device_state) noexcept {
    LUISA_ASSERT(kv.scaled() && kv.blocked(),
                 "make_qwen_fallback_kv_append_fp8_kernel requires the fp8_e4m3 + blocked64 storage");
    QwenKvAppendFp8Kernel kernel = [device_state](BufferFloat k, BufferFloat v,
                                                  BufferUInt k_cache, BufferUInt v_cache,
                                                  BufferFloat k_scale, BufferFloat v_scale,
                                                  BufferUInt state, Var<uint> tokens,
                                                  Var<uint> kv_heads, Var<uint> head_dim,
                                                  Var<uint> pos0, Var<uint> cache_capacity) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(1u);
        set_name(device_state ? "qwen_fallback_kv_append_fp8_dev"
                              : "qwen_fallback_kv_append_fp8");
        const auto base_pos = ite(device_state, state.read(qwen_dec_state_position), pos0);
        // Touched blocks of the batch: the first one may start mid-block.
        const auto block_count = (cache_capacity + (qwen_kv_position_block - 1u)) /
                                 qwen_kv_position_block;
        const auto touched = (base_pos % qwen_kv_position_block + tokens +
                              (qwen_kv_position_block - 1u)) /
                             qwen_kv_position_block;
        const auto block_id = qwen_linear_id();
        $if (block_id < touched * kv_heads & tokens > 0u & head_dim > 0u & kv_heads > 0u) {
            const auto head = block_id % kv_heads;
            const auto block = base_pos / qwen_kv_position_block + block_id / kv_heads;
            const auto block_start = block * qwen_kv_position_block;
            // ite() rather than max()/min() on two uint Vars (they would bind to
            // std::max/std::min, which need operator<).
            const auto new_begin = ite(base_pos > block_start, base_pos, block_start) - block_start;
            const auto end_pos = ite(base_pos + tokens < block_start + qwen_kv_position_block,
                                     base_pos + tokens,
                                     block_start + qwen_kv_position_block);
            const auto new_end = end_pos - block_start;
            $if (new_end > new_begin) {
                // K then V, each through its own scale buffer (reference order).
                qwen_fallback_kv_append_fp8_region(k, k_cache, k_scale, head, block,
                                                   new_begin, new_end, base_pos, head_dim,
                                                   kv_heads, block_count);
                qwen_fallback_kv_append_fp8_region(v, v_cache, v_scale, head, block,
                                                   new_begin, new_end, base_pos, head_dim,
                                                   kv_heads, block_count);
            };
        };
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_kv_append_fp8_dispatch(
    uint64_t pos0, uint64_t tokens, uint64_t kv_heads, QwenKvStorage kv) noexcept {
    if (!kv.scaled() || !kv.blocked()) {
        return Result<QwenLaunch1D>::failure(
            err_invalid("the fp8 online-scale append requires the fp8_e4m3 + blocked64 storage"));
    }
    if (kv_heads == 0u) {
        return Result<QwenLaunch1D>::failure(err_invalid("KV append needs kv_heads >= 1"));
    }
    if (tokens == 0u) { return Result<QwenLaunch1D>::success(QwenLaunch1D{}); }
    if (pos0 > 0xFFFFFFFFull || tokens > 0xFFFFFFFFull - pos0) {
        return Result<QwenLaunch1D>::failure(err_overflow("KV append position exceeds uint32"));
    }
    const uint64_t touched = (pos0 % qwen_kv_position_block + tokens +
                              (qwen_kv_position_block - 1u)) /
                             qwen_kv_position_block;
    const auto blocks = checked_product_u32(touched, kv_heads, "fp8 kv append blocks");
    if (!blocks.ok()) { return Result<QwenLaunch1D>::failure(blocks.status); }
    auto plan = plan_qwen_threads(*blocks.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->work_items = *blocks.value;
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 7. Single-query GQA decode attention with the sigmoid output gate.
// One thread per q_head: the query row is cached once, then every key runs the
// reference FP32 online softmax over the whole head_dim (running max, correction,
// weight, running sum, rescaled accumulator).
// ---------------------------------------------------------------------------
namespace {

void qwen_fallback_attn_decode_body(const BufferFloat &q, const BufferFloat &gate,
                                    const BufferFloat &k_cache, const BufferFloat &v_cache,
                                    const BufferFloat &k_scale, const BufferFloat &v_scale,
                                    const BufferFloat &out, Var<uint> kv_len,
                                    Var<uint> q_heads, Var<uint> kv_heads,
                                    Var<uint> head_dim, Var<float> scale,
                                    Var<uint> capacity, QwenKvStorage kv) noexcept {
    set_block_size(32u, 1u, 1u);
    set_warp_size(1u);
    const auto h = qwen_linear_id();
    $if (h < q_heads & head_dim > 0u & head_dim <= 256u & kv_heads > 0u & kv_len > 0u) {
        const auto kvh = h / (q_heads / kv_heads);
        const auto q_base = h * head_dim;
        const auto nkeys = qwen_min_u32(kv_len, capacity);// defensive clamp
        // The query row is read ONCE and reused for every key (a 32-lane warp
        // reloaded it per key on the GPU path).
        Local<float> q_local{256u};// decode validator: head_dim <= 256
        Local<float> acc{256u};
        $for (d, head_dim) {
            q_local[d] = q.read(q_base + d);
            acc[d] = 0.0f;
        };
        Var<float> run_m = def(-3.0e38f);
        Var<float> run_l = def(0.0f);
        $for (key, nkeys) {
            Var<float> partial = def(0.0f);
            $for (d, head_dim) {
                partial += q_local[d] * qwen_kv_load_at(k_cache, k_scale, key, kvh, d, kv_heads,
                                                       head_dim, capacity, kv);
            };
            const auto score = partial * scale;
            const auto new_m = max(run_m, score);
            const auto corr = exp(run_m - new_m);
            const auto p = exp(score - new_m);
            run_l = run_l * corr + p;
            $for (d, head_dim) {
                acc[d] = acc[d] * corr +
                         p * qwen_kv_load_at(v_cache, v_scale, key, kvh, d, kv_heads, head_dim,
                                             capacity, kv);
            };
            run_m = new_m;
        };
        const auto inv_l = 1.0f / run_l;
        $for (d, head_dim) {
            out.write(q_base + d, acc[d] * inv_l * qwen_sigmoid(gate.read(q_base + d)));
        };
    };
}

}// namespace

[[nodiscard]] QwenAttnDecodeKernel make_qwen_fallback_attn_decode_kernel(
    QwenKvStorage kv) noexcept {
    QwenAttnDecodeKernel kernel = [kv](BufferFloat q, BufferFloat gate,
                                       BufferFloat k_cache, BufferFloat v_cache,
                                       BufferFloat k_scale, BufferFloat v_scale,
                                       BufferFloat out, Var<uint> q_heads, Var<uint> kv_heads,
                                       Var<uint> head_dim, Var<float> scale, Var<uint> kv_len,
                                       Var<uint> capacity) noexcept {
        set_name("qwen_fallback_attn_decode");
        qwen_fallback_attn_decode_body(q, gate, k_cache, v_cache, k_scale, v_scale, out, kv_len,
                                       q_heads, kv_heads, head_dim, scale, capacity, kv);
    };
    return kernel;
}

[[nodiscard]] QwenAttnDecodeDevKernel make_qwen_fallback_attn_decode_dev_kernel(
    QwenKvStorage kv) noexcept {
    QwenAttnDecodeDevKernel kernel = [kv](BufferFloat q, BufferFloat gate,
                                          BufferFloat k_cache, BufferFloat v_cache,
                                          BufferFloat k_scale, BufferFloat v_scale,
                                          BufferFloat out, BufferUInt state,
                                          Var<uint> q_heads, Var<uint> kv_heads,
                                          Var<uint> head_dim, Var<float> scale,
                                          Var<uint> capacity) noexcept {
        set_name("qwen_fallback_attn_decode_dev");
        // The step's prepare appended its own K/V at state[position], so the
        // readable prefix is state[kv_len] (== position + 1 by contract).
        qwen_fallback_attn_decode_body(q, gate, k_cache, v_cache, k_scale, v_scale, out,
                                       state.read(qwen_dec_state_kv_len),
                                       q_heads, kv_heads, head_dim, scale, capacity, kv);
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_attn_decode_dispatch(
    uint64_t q_heads) noexcept {
    auto plan = plan_qwen_threads(q_heads, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 8. GDN alpha/beta decode gates: one thread per (head, kind) row of 2*heads.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGdnDecodeGatesKernel make_qwen_fallback_gdn_decode_gates_kernel(
    QwenWeightFormat format) noexcept {
    QwenGdnDecodeGatesKernel kernel = [format](
        BufferFloat x, BufferUInt alpha_w, BufferFloat alpha_scales,
        BufferUInt beta_w, BufferFloat beta_scales, BufferFloat ssm_a,
        BufferFloat dt_bias, BufferFloat beta_out, BufferFloat g_out,
        Var<uint> k, Var<uint> heads, Var<uint> group,
        Var<float> softplus_threshold) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(1u);
        set_name(luisa::string{"qwen_fallback_gdn_decode_gates"} +
                 qwen_format_name_suffix(format));
        const auto row = qwen_linear_id();
        $if (row < heads * 2u & heads > 0u & k > 0u) {
            const auto is_beta = row >= heads;
            Var<uint> h = def(row);
            $if (is_beta) { h = row - heads; };
            const auto w_base = h * k;
            Var<uint> scale_base = def(0u);
            if (format != QwenWeightFormat::bf16) {
                scale_base = h * ((k + group - 1u) / group);
            }
            Var<float> acc = def(0.0f);
            $if (is_beta) {
                acc = qwen_fallback_dot_packed(x, beta_w, beta_scales, 0u, w_base, scale_base,
                                               k, group, format);
            } $else {
                acc = qwen_fallback_dot_packed(x, alpha_w, alpha_scales, 0u, w_base, scale_base,
                                               k, group, format);
            };
            $if (is_beta) {
                beta_out.write(h, qwen_sigmoid(acc));
            } $else {
                const auto av = acc + dt_bias.read(h);
                Var<float> sp = def(0.0f);
                $if (av > softplus_threshold) {
                    sp = av;
                } $else {
                    sp = log(1.0f + exp(av));
                };
                g_out.write(h, ssm_a.read(h) * sp);
            };
        };
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_decode_gates_dispatch(
    uint64_t heads, uint64_t k, QwenWeightFormat format, uint32_t group) noexcept {
    const auto rows = checked_product_u32(heads, 2u, "gdn decode gate rows");
    if (!rows.ok()) { return Result<QwenLaunch1D>::failure(rows.status); }
    if (auto s = validate_qwen_fallback_packed_row(k, format, group); !s.ok()) {
        return Result<QwenLaunch1D>::failure(std::move(s));
    }
    const auto wn = checked_product_u32(heads, k, "gdn decode gate weights");
    if (!wn.ok()) { return Result<QwenLaunch1D>::failure(wn.status); }
    auto plan = plan_qwen_threads(*rows.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 9. GDN Q/K L2 norm (+ Q scale): one thread per (token, qk_head), both rows.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGdnQkNormKernel make_qwen_fallback_gdn_qk_l2norm_kernel() noexcept {
    QwenGdnQkNormKernel kernel = [](BufferFloat conv_out, BufferFloat q_out, BufferFloat k_out,
                                    Var<uint> tokens, Var<uint> qk_heads, Var<uint> head_dim,
                                    Var<uint> v_channels, Var<float> eps, Var<float> q_scale,
                                    Var<uint> rows) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(1u);
        set_name("qwen_fallback_gdn_qk_l2norm");
        const auto row = qwen_linear_id();
        $if (row < rows & head_dim > 0u & tokens > 0u) {
            const auto t = row / qk_heads;
            const auto h = row % qk_heads;
            const auto stride = 2u * qk_heads * head_dim + v_channels;
            const auto q_src = t * stride + h * head_dim;
            const auto k_src = q_src + qk_heads * head_dim;
            const auto dst = (t * qk_heads + h) * head_dim;
            Var<float> q_ss = def(0.0f);
            Var<float> k_ss = def(0.0f);
            $for (i, head_dim) {
                const auto qv = conv_out.read(q_src + i);
                const auto kv = conv_out.read(k_src + i);
                q_ss += qv * qv;
                k_ss += kv * kv;
            };
            // FLA/HF l2norm: x * rsqrt(sum(x*x) + eps) -- eps INSIDE the rsqrt.
            const auto q_inv = rsqrt(q_ss + eps);
            const auto k_inv = rsqrt(k_ss + eps);
            $for (i, head_dim) {
                q_out.write(dst + i, conv_out.read(q_src + i) * q_inv * q_scale);
                k_out.write(dst + i, conv_out.read(k_src + i) * k_inv);
            };
        };
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_qk_norm_dispatch(
    uint64_t tokens, uint64_t qk_heads) noexcept {
    const auto rows = checked_product_u32(tokens, qk_heads, "gdn qk rows");
    if (!rows.ok()) { return Result<QwenLaunch1D>::failure(rows.status); }
    auto plan = plan_qwen_threads(*rows.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 10. GDN delta-rule recurrence. `head_dim` is split into chunks of
// `qwen_fallback_v_chunk` (32) value columns; one thread owns one chunk of one V
// head and walks the token axis in causal order, so every reduction is an
// in-thread serial dot over the key axis and no shared staging or barrier is
// needed. Recurrence (identical to qwen_gdn_recurrent_body):
//   S <- S * exp(g) ;  err = beta * (v - <S, k>) ;  S += k^T err ;  o = <S, q>
// with the reference indices (state h*hd*hd + k*hd + v_col, V source at
// v_offset + h*hd of the packed conv output, output (t*v_heads + h)*hd + v_col,
// V head h paired with QK head h % qk_heads).
// ---------------------------------------------------------------------------
namespace {

// One token of one 16-column (`ArrayFloat<16u>` = 1 cache line / 1 AVX-512 zmm)
// value chunk (full-chunk fast path).
void qwen_fallback_gdn_recurrent_chunk16(const BufferFloat &q, const BufferFloat &k,
                                         const BufferFloat &conv_out, const BufferFloat &state,
                                         const BufferFloat &out,
                                         Var<uint> v0, Var<uint> qk_row,
                                         Var<float> alpha, Var<float> bt,
                                         Var<uint> s_base, Var<uint> conv_base, Var<uint> out_base,
                                         Var<uint> head_dim) noexcept {
    const auto aligned16 = (head_dim & 15u) == 0u;
    const auto hd16 = head_dim >> 4u;
    const auto s_base16 = (s_base + v0) >> 4u;
    // Pass 1: dot = <S_old, k>; err = beta * (v - alpha * dot) without writing S yet.
    ArrayFloat<16u> dot;
    $for (j, 16u) { dot[j] = 0.0f; };
    $if (aligned16) {
        $for (ki, head_dim) {
            const auto kv = k.read(qk_row + ki);
            const auto idx = (s_base16 + ki * hd16) << 4u;
            $for (j, 16u) {
                dot[j] = fma(state.read(idx + j), kv, dot[j]);
            };
        };
    } $else {
        $for (ki, head_dim) {
            const auto kv = k.read(qk_row + ki);
            const auto idx = s_base + ki * head_dim + v0;
            $for (j, 16u) {
                dot[j] = fma(state.read(idx + j), kv, dot[j]);
            };
        };
    };
    ArrayFloat<16u> err;
    $for (j, 16u) {
        err[j] = bt * (conv_out.read(conv_base + v0 + j) - dot[j] * alpha);
    };
    // Pass 2: single fused state update S_new = S_old * alpha + k^T * err, plus o = <S_new, q>.
    ArrayFloat<16u> out_acc;
    $for (j, 16u) { out_acc[j] = 0.0f; };
    $if (aligned16) {
        $for (ki, head_dim) {
            const auto kv = k.read(qk_row + ki);
            const auto qv = q.read(qk_row + ki);
            const auto idx = (s_base16 + ki * hd16) << 4u;
            $for (j, 16u) {
                const auto s_new = fma(kv, err[j], state.read(idx + j) * alpha);
                state.write(idx + j, s_new);
                out_acc[j] = fma(s_new, qv, out_acc[j]);
            };
        };
    } $else {
        $for (ki, head_dim) {
            const auto kv = k.read(qk_row + ki);
            const auto qv = q.read(qk_row + ki);
            const auto idx = s_base + ki * head_dim + v0;
            $for (j, 16u) {
                const auto s_new = fma(kv, err[j], state.read(idx + j) * alpha);
                state.write(idx + j, s_new);
                out_acc[j] = fma(s_new, qv, out_acc[j]);
            };
        };
    };
    $for (j, 16u) {
        out.write(out_base + v0 + j, out_acc[j]);
    };
}

// Ragged-tail scalar fallback when `head_dim` is not a multiple of 4.
void qwen_fallback_gdn_recurrent_chunk_tail(const BufferFloat &q, const BufferFloat &k,
                                            const BufferFloat &conv_out, const BufferFloat &state,
                                            const BufferFloat &out,
                                            Var<uint> width, Var<uint> v0, Var<uint> qk_row,
                                            Var<float> alpha, Var<float> bt,
                                            Var<uint> s_base, Var<uint> conv_base, Var<uint> out_base,
                                            Var<uint> head_dim,
                                            Local<float> &dot, Local<float> &err,
                                            Local<float> &out_acc) noexcept {
    $for (j, width) {
        dot[j] = 0.0f;
        out_acc[j] = 0.0f;
    };
    $for (ki, head_dim) {
        const auto kv = k.read(qk_row + ki);
        $for (j, width) {
            const auto idx = s_base + ki * head_dim + v0 + j;
            const auto s = state.read(idx) * alpha;
            state.write(idx, s);
            dot[j] = dot[j] + s * kv;
        };
    };
    $for (j, width) {
        err[j] = bt * (conv_out.read(conv_base + v0 + j) - dot[j]);
    };
    $for (ki, head_dim) {
        const auto kv = k.read(qk_row + ki);
        const auto qv = q.read(qk_row + ki);
        $for (j, width) {
            const auto idx = s_base + ki * head_dim + v0 + j;
            const auto s = state.read(idx) + kv * err[j];
            state.write(idx, s);
            out_acc[j] = out_acc[j] + s * qv;
        };
    };
    $for (j, width) {
        out.write(out_base + v0 + j, out_acc[j]);
    };
}

}// namespace

[[nodiscard]] QwenGdnRecurrentKernel make_qwen_fallback_gdn_recurrent_kernel() noexcept {
    QwenGdnRecurrentKernel kernel = [](BufferFloat q, BufferFloat k, BufferFloat conv_out,
                                       BufferFloat beta, BufferFloat g, BufferFloat state,
                                       BufferFloat out, Var<uint> tokens, Var<uint> v_heads,
                                       Var<uint> head_dim, Var<uint> qk_heads,
                                       Var<uint> v_offset) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(1u);
        set_name("qwen_fallback_gdn_recurrent");
        constexpr uint32_t kChunk = qwen_fallback_v_chunk;
        const auto lin = qwen_linear_id();
        const auto bid = lin >> 5u;
        const auto tx = lin & 31u;
        const auto v_chunks = (head_dim + (kChunk - 1u)) / kChunk;
        const auto total_chunks = v_heads * v_chunks;
        // 2 active chunks per block -> 128 blocks for 32 heads x 8 chunks (128 >= 4*32,
        // so AkrFastThreadPool disables SMT spin_after_work while keeping 4 blocks/core).
        $if (tx < 2u & tokens > 0u & head_dim > 0u & v_heads > 0u & qk_heads > 0u) {
            const auto cid = bid * 2u + tx;
            $if (cid < total_chunks) {
                const auto h = cid / v_chunks;
                const auto v0 = (cid % v_chunks) * kChunk;
                // GGUF V-side tensors are TILED: V head h pairs with QK head h % qk_heads.
                const auto qkh = h % qk_heads;
                const auto s_base = h * head_dim * head_dim;
                const auto v_src_base = v_offset + h * head_dim;
                const auto c_stride = v_offset + v_heads * head_dim;
                $if (v0 + kChunk <= head_dim) {
                    $for (t, tokens) {
                        const auto th = t * v_heads + h;
                        const auto alpha = exp(g.read(th));
                        const auto bt = beta.read(th);
                        const auto qk_row = (t * qk_heads + qkh) * head_dim;
                        const auto conv_base = t * c_stride + v_src_base;
                        const auto out_base = th * head_dim;
                        qwen_fallback_gdn_recurrent_chunk16(q, k, conv_out, state, out,
                                                            v0, qk_row, alpha, bt,
                                                            s_base, conv_base, out_base, head_dim);
                    };
                } $else {
                    Local<float> dot{kChunk};
                    Local<float> err{kChunk};
                    Local<float> out_acc{kChunk};
                    $for (t, tokens) {
                        const auto th = t * v_heads + h;
                        const auto alpha = exp(g.read(th));
                        const auto bt = beta.read(th);
                        const auto qk_row = (t * qk_heads + qkh) * head_dim;
                        const auto conv_base = t * c_stride + v_src_base;
                        const auto out_base = th * head_dim;
                        qwen_fallback_gdn_recurrent_chunk_tail(q, k, conv_out, state, out,
                                                               head_dim - v0, v0, qk_row, alpha, bt,
                                                               s_base, conv_base, out_base, head_dim,
                                                               dot, err, out_acc);
                    };
                };
            };
        };
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_recurrent_dispatch(
    uint64_t v_heads, uint64_t head_dim) noexcept {
    if (v_heads == 0u || head_dim == 0u) {
        return Result<QwenLaunch1D>::failure(
            err_invalid("fallback GDN recurrence needs v_heads >= 1 and head_dim >= 1"));
    }
    const uint64_t v_chunks = (head_dim + (qwen_fallback_v_chunk - 1u)) / qwen_fallback_v_chunk;
    const auto total_chunks = checked_product_u32(v_heads, v_chunks, "fallback gdn recurrent chunks");
    if (!total_chunks.ok()) { return Result<QwenLaunch1D>::failure(total_chunks.status); }
    const uint64_t blocks = (*total_chunks.value + 1ull) / 2ull;
    const auto threads = checked_product_u32(blocks, 32ull, "fallback gdn recurrent threads");
    if (!threads.ok()) { return Result<QwenLaunch1D>::failure(threads.status); }
    auto plan = plan_qwen_threads(*threads.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 11. GDN gated output RMSNorm, one thread per (token, v_head).
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGdnGatedNormKernel make_qwen_fallback_gdn_gated_norm_kernel() noexcept {
    QwenGdnGatedNormKernel kernel = [](BufferFloat o, BufferFloat z, BufferFloat norm_w,
                                       BufferFloat out, Var<uint> tokens, Var<uint> heads,
                                       Var<uint> head_dim, Var<float> eps) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(1u);
        set_name("qwen_fallback_gdn_gated_norm");
        const auto row = qwen_linear_id();
        $if (row < tokens * heads & head_dim > 0u) {
            const auto base = row * head_dim;
            Var<float> sumsq = def(0.0f);
            $for (i, head_dim) {
                const auto v = o.read(base + i);
                sumsq += v * v;
            };
            const auto inv = rsqrt(sumsq / cast<float>(head_dim) + eps);
            // DIRECT weight (not 1+w); norm BEFORE the SiLU(z) gate.
            $for (i, head_dim) {
                out.write(base + i,
                          o.read(base + i) * inv * norm_w.read(i) * qwen_silu(z.read(base + i)));
            };
        };
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_gated_norm_dispatch(
    uint64_t tokens, uint64_t heads) noexcept {
    const auto rows = checked_product_u32(tokens, heads, "gdn gated norm rows");
    if (!rows.ok()) { return Result<QwenLaunch1D>::failure(rows.status); }
    auto plan = plan_qwen_threads(*rows.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 12. Device-sampler filtered chain. The radix histogram and the tie counter keep
// the reference launch geometry (64 blocks x qwen_sample_radix_lanes threads) so
// QwenDeviceSamplePlan is untouched; only the block reduction changes: instead of
// warp_active_sum + one shared slot per warp, a 256-lane binary tree in a 2 KiB
// Shared staging pair (one uint + one float per lane) reduces one bin (or the tie
// count) at a time. Counts are exact integers; the FP32 weight totals are summed
// in tree order rather than warp order.
// ---------------------------------------------------------------------------
namespace {

// fp32 order-preserving key (strictly monotonic for every non-NaN value).
[[nodiscard]] Var<uint32_t> qwen_sample_sortable_u32(Var<float> value) noexcept {
    const auto bits = as<uint32_t>(value);
    return select(bits ^ 0x80000000u, bits ^ 0xFFFFFFFFu, (bits & 0x80000000u) != 0u);
}

// exp(x) with 32-bit arithmetic and NO transcendental (see dsl_ops.cpp: the
// Vulkan fast-math `exp` is not accurate enough for the tail probabilities).
[[nodiscard]] Var<float> qwen_sample_exp(Var<float> x) noexcept {
    const auto y = max(x, -87.0f) * (1.0f / 256.0f);
    const auto p0 = 1.0f + y * (1.0f + y * (0.5f + y * (1.0f / 6.0f + y * (1.0f / 24.0f +
                                        y * (1.0f / 120.0f + y * (1.0f / 720.0f))))));
    auto p = p0;
    for (uint32_t i = 0u; i < 8u; i++) { p = p * p; }
    return p;
}

// exp((l - max)/T) with the min_p cutoff and the "+inf owns the mass" rule.
[[nodiscard]] Var<float> qwen_sample_weight(Var<float> logit, Var<float> max_logit,
                                            Var<float> inv_temperature, Var<float> cutoff,
                                            Var<uint32_t> max_is_inf) noexcept {
    Var<float> weight = 0.0f;
    $if (max_is_inf != 0u) {
        $if (logit == as<float>(0x7F800000u)) { weight = 1.0f; };
    }
    $else {
        $if (logit >= cutoff & logit > as<float>(0xFF800000u)) {
            weight = qwen_sample_exp((logit - max_logit) * inv_temperature);
        };
    };
    return weight;
}

// 1 when the token carries mass under the min_p / -inf / +inf rules (the
// predicate qwen_sample_weight encodes, without the exponential).
[[nodiscard]] Var<uint32_t> qwen_sample_survives_basic(Var<float> logit, Var<float> cutoff,
                                                       Var<uint32_t> max_is_inf) noexcept {
    Var<uint32_t> keep = 0u;
    $if (max_is_inf != 0u) {
        $if (logit == as<float>(0x7F800000u)) { keep = 1u; };
    }
    $else {
        $if (logit >= cutoff & logit > as<float>(0xFF800000u)) { keep = 1u; };
    };
    return keep;
}

// The resolved cut as a predicate (active == 0, the fast path, keeps everything).
[[nodiscard]] Var<uint32_t> qwen_sample_cut_keep(Var<uint32_t> key, Var<uint32_t> index,
                                                 Var<uint32_t> active, Var<uint32_t> thresh_u,
                                                 Var<uint32_t> include_ties,
                                                 Var<uint32_t> tie_max_idx) noexcept {
    Var<uint32_t> keep = 1u;
    $if (active != 0u) {
        keep = 0u;
        $if (key > thresh_u) { keep = 1u; };
        $if (key == thresh_u & include_ties != 0u & index <= tie_max_idx) { keep = 1u; };
    };
    return keep;
}

// The per-element context of the FINAL filter plus the weight rule it refines.
struct QwenSampleMassCtx {
    Var<float> max_logit;
    Var<float> inv_temperature;
    Var<float> cutoff;
    Var<uint32_t> max_is_inf;
    Var<uint32_t> filter_active;
    Var<uint32_t> final_thresh_u;
    Var<uint32_t> final_include_ties;
    Var<uint32_t> final_tie_max_idx;
};

[[nodiscard]] QwenSampleMassCtx qwen_sample_mass_ctx(Var<float> max_logit,
                                                     Var<float> inv_temperature,
                                                     Var<float> cutoff,
                                                     const BufferUInt &filter_u) noexcept {
    QwenSampleMassCtx ctx{max_logit, inv_temperature, cutoff, Var<uint32_t>{0u},
                          filter_u.read(qwen_sample_s_filter_active),
                          filter_u.read(qwen_sample_s_final_thresh_u),
                          filter_u.read(qwen_sample_s_final_include_ties),
                          filter_u.read(qwen_sample_s_final_tie_max_idx)};
    $if (max_logit == as<float>(0x7F800000u)) { ctx.max_is_inf = 1u; };
    return ctx;
}

// Built by every kernel that CONSUMES the published max/cutoff.
[[nodiscard]] QwenSampleMassCtx qwen_sample_published_mass_ctx(const BufferFloat &params_f,
                                                               const BufferUInt &filter_u,
                                                               const BufferFloat &filter_f) noexcept {
    const auto max_logit = params_f.read(qwen_sample_f_max);
    const auto temperature = params_f.read(qwen_sample_f_temperature);
    return qwen_sample_mass_ctx(max_logit, 1.0f / temperature,
                                filter_f.read(qwen_sample_sf_min_p_cutoff), filter_u);
}

// Everything a filtered pass reads: the published weight context plus the top_k /
// top_p scratch it descends from and the top_k set the top_p descent is limited to.
struct QwenSampleFilterCtx {
    QwenSampleMassCtx mass;
    Var<uint32_t> status;
    Var<uint32_t> top_k;
    Var<uint32_t> k_active;
    Var<uint32_t> k_prefix;
    Var<uint32_t> k_rem;
    Var<uint32_t> k_thresh_u;
    Var<uint32_t> k_include_ties;
    Var<uint32_t> k_tie_max_idx;
    Var<uint32_t> p_prefix;
    Var<uint32_t> p_thresh_u;
    Var<uint32_t> p_tie_count;
    Var<uint32_t> strict_above_cnt;
    Var<float> p_rem;

    [[nodiscard]] Var<uint32_t> k_set_keep(Var<uint32_t> key, Var<uint32_t> index) const noexcept {
        Var<uint32_t> keep = 1u;
        $if (k_active != 0u) {
            keep = 0u;
            $if (key > k_thresh_u) { keep = 1u; };
            $if (key == k_thresh_u & k_include_ties != 0u & index <= k_tie_max_idx) { keep = 1u; };
        };
        return keep;
    }
};

[[nodiscard]] QwenSampleFilterCtx qwen_sample_filter_ctx(const BufferFloat &params_f,
                                                         const BufferUInt &params_u,
                                                         const BufferUInt &filter_u,
                                                         const BufferFloat &filter_f,
                                                         Var<uint> vocab) noexcept {
    QwenSampleFilterCtx ctx{qwen_sample_published_mass_ctx(params_f, filter_u, filter_f),
                            params_u.read(qwen_sample_u_status),
                            params_u.read(qwen_sample_u_top_k),
                            Var<uint32_t>{0u},
                            filter_u.read(qwen_sample_s_k_prefix),
                            filter_u.read(qwen_sample_s_k_rem),
                            filter_u.read(qwen_sample_s_k_thresh_u),
                            filter_u.read(qwen_sample_s_k_include_ties),
                            filter_u.read(qwen_sample_s_k_tie_max_idx),
                            filter_u.read(qwen_sample_s_p_prefix),
                            filter_u.read(qwen_sample_s_p_thresh_u),
                            filter_u.read(qwen_sample_s_p_tie_count),
                            filter_u.read(qwen_sample_s_strict_above_cnt),
                            filter_f.read(qwen_sample_sf_p_rem)};
    $if (ctx.top_k > 0u & ctx.top_k < vocab) { ctx.k_active = 1u; };
    return ctx;
}

// One radix bin: stage the 256 per-lane partials and fold them with a binary tree
// (the warp_active_sum + per-warp-slot reduction of the GPU realization, replaced
// by a barrier-safe 2 KiB staging array on the warp-size-1 device).
void qwen_fallback_sample_emit_bins(Shared<uint32_t> &s_cnt, Shared<float> &s_w,
                                    Local<uint32_t> &cnt, Local<float> &wsum,
                                    const BufferUInt &radix_cnt, const BufferFloat &radix_w,
                                    Var<uint32_t> block) noexcept {
    const auto tid = thread_x();
    for (uint32_t b = 0u; b < qwen_sample_radix_bins; b++) {
        s_cnt[tid] = cnt[b];
        s_w[tid] = wsum[b];
        sync_block();
        for (uint32_t stride = qwen_sample_radix_lanes / 2u; stride != 0u; stride >>= 1u) {
            Var<uint32_t> c = 0u;
            Var<float> w = 0.0f;
            $if (tid < stride) {
                c = s_cnt.read(tid) + s_cnt.read(tid + stride);
                w = s_w.read(tid) + s_w.read(tid + stride);
            };
            sync_block();
            $if (tid < stride) {
                s_cnt[tid] = c;
                s_w[tid] = w;
            };
            sync_block();
        }
        $if (tid == 0u) {
            radix_cnt.write(block * qwen_sample_radix_bins + b, s_cnt.read(0u));
            radix_w.write(block * qwen_sample_radix_bins + b, s_w.read(0u));
        };
        // The next bin reuses the staging arrays.
        sync_block();
    }
}

// The tie counter's single tree reduction (exact integer counts).
void qwen_fallback_sample_emit_count(Shared<uint32_t> &s_cnt, Var<uint32_t> count,
                                     const BufferUInt &radix_cnt, Var<uint32_t> block) noexcept {
    const auto tid = thread_x();
    s_cnt[tid] = count;
    sync_block();
    for (uint32_t stride = qwen_sample_radix_lanes / 2u; stride != 0u; stride >>= 1u) {
        Var<uint32_t> c = 0u;
        $if (tid < stride) {
            c = s_cnt.read(tid) + s_cnt.read(tid + stride);
        };
        sync_block();
        $if (tid < stride) { s_cnt[tid] = c; };
        sync_block();
    }
    $if (tid == 0u) { radix_cnt.write(block, s_cnt.read(0u)); };
}

}// namespace

[[nodiscard]] QwenSampleRadixHistKernel make_qwen_fallback_sample_radix_hist_kernel() noexcept {
    QwenSampleRadixHistKernel kernel = [](BufferFloat logits, BufferFloat params_f,
                                          BufferUInt params_u, BufferUInt filter_u,
                                          BufferFloat filter_f, BufferUInt radix_cnt,
                                          BufferFloat radix_w, Var<uint> vocab, Var<uint> shift,
                                          Var<uint> mask, Var<uint> mode) noexcept {
        set_block_size(qwen_sample_radix_lanes, 1u, 1u);
        set_warp_size(1u);
        set_name("qwen_fallback_sample_radix_hist");
        // 2 KiB of staging: one uint counter and one float weight per lane.
        Shared<uint> s_cnt{qwen_sample_radix_lanes};
        Shared<float> s_w{qwen_sample_radix_lanes};
        Local<uint> cnt{qwen_sample_radix_bins};
        Local<float> wsum{qwen_sample_radix_bins};
        const auto block = qwen_linear_id() / qwen_sample_radix_lanes;
        const auto start = qwen_linear_id();
        for (uint32_t b = 0u; b < qwen_sample_radix_bins; b++) {
            cnt[b] = 0u;
            wsum[b] = 0.0f;
        }
        const auto ctx = qwen_sample_filter_ctx(params_f, params_u, filter_u, filter_f, vocab);
        // The prefix this pass descends from; pass 0 (shift 28) always starts from
        // the empty prefix. Both are functions of the recorded scalars, so the node
        // stays per-token invariant.
        Var<uint> prefix = 0u;
        $if (shift == 28u) {
            prefix = 0u;
        }
        $else {
            $if (mode == qwen_sample_mode_top_k) {
                prefix = ctx.k_prefix;
            }
            $else {
                prefix = ctx.p_prefix;
            };
        };
        $if (ctx.status == qwen_sample_status_ok) {
            $for (i, start, vocab, uint32_t{qwen_sample_radix_threads}) {
                const auto logit = logits.read(i);
                const auto key = qwen_sample_sortable_u32(logit);
                Var<uint> keep = qwen_sample_survives_basic(logit, ctx.mass.cutoff,
                                                            ctx.mass.max_is_inf);
                $if (mode == qwen_sample_mode_top_p) { keep = keep & ctx.k_set_keep(key, i); };
                $if ((key & mask) != prefix) { keep = 0u; };
                $if (keep != 0u) {
                    const auto bin = (key >> shift) & 15u;
                    const auto weight = qwen_sample_weight(logit, ctx.mass.max_logit,
                                                           ctx.mass.inv_temperature,
                                                           ctx.mass.cutoff, ctx.mass.max_is_inf);
                    for (uint32_t b = 0u; b < qwen_sample_radix_bins; b++) {
                        $if (bin == b) {
                            cnt[b] = cnt[b] + 1u;
                            wsum[b] = wsum[b] + weight;
                        };
                    }
                };
            };
        };
        // Zero-atomic block reduction of the 16 bins through the shared tree.
        qwen_fallback_sample_emit_bins(s_cnt, s_w, cnt, wsum, radix_cnt, radix_w, block);
    };
    return kernel;
}

[[nodiscard]] QwenSampleTieCountKernel make_qwen_fallback_sample_tie_count_kernel() noexcept {
    QwenSampleTieCountKernel kernel = [](BufferFloat logits, BufferFloat params_f,
                                         BufferUInt params_u, BufferUInt filter_u,
                                         BufferFloat filter_f, BufferUInt radix_cnt,
                                         Var<uint> vocab, Var<uint> mode) noexcept {
        set_block_size(qwen_sample_radix_lanes, 1u, 1u);
        set_warp_size(1u);
        set_name("qwen_fallback_sample_tie_count");
        Shared<uint> s_cnt{qwen_sample_radix_lanes};
        const auto tid = thread_x();
        const auto block = qwen_linear_id() / qwen_sample_radix_lanes;
        const auto chunk = (vocab + (qwen_sample_radix_blocks - 1u)) / qwen_sample_radix_blocks;
        const auto begin = block * chunk;
        const auto end = qwen_min_u32(begin + chunk, vocab);
        const auto ctx = qwen_sample_filter_ctx(params_f, params_u, filter_u, filter_f, vocab);
        Var<uint> thresh = ctx.p_thresh_u;
        $if (mode == qwen_sample_mode_top_k) { thresh = ctx.k_thresh_u; };
        Var<uint> count = 0u;
        $if (ctx.status == qwen_sample_status_ok & thresh != 0u) {
            $for (i, begin + tid, end, uint32_t{qwen_sample_radix_lanes}) {
                const auto logit = logits.read(i);
                Var<uint> hit = qwen_sample_survives_basic(logit, ctx.mass.cutoff,
                                                           ctx.mass.max_is_inf);
                $if (mode == qwen_sample_mode_top_p) {
                    hit = hit & ctx.k_set_keep(qwen_sample_sortable_u32(logit), i);
                };
                $if (qwen_sample_sortable_u32(logit) != thresh) { hit = 0u; };
                count = count + hit;
            };
        };
        qwen_fallback_sample_emit_count(s_cnt, count, radix_cnt, block);
    };
    return kernel;
}

// ---------------------------------------------------------------------------
// 13. SIMD-vectorized (`float4` + `uint4` + `fma`) & bubble-free fallback
// kernels for CPU inference.
// ---------------------------------------------------------------------------
[[nodiscard]] bool qwen_fallback_vec4_supported(
    uint64_t k, QwenWeightFormat format, uint32_t group) noexcept {
    if (k == 0u) { return false; }
    if (format == QwenWeightFormat::bf16) {
        return (k % 8u) == 0u;
    }
    if (format == QwenWeightFormat::q8_0) {
        return (k % 32u) == 0u && group == 32u;
    }
    if (format == QwenWeightFormat::fp8_e4m3) {
        return (k % 16u) == 0u && group >= 16u && (group % 16u) == 0u;
    }
    return false;
}

[[nodiscard]] uint32_t qwen_fallback_vec4_row_vecs(
    uint64_t k, QwenWeightFormat format) noexcept {
    const uint64_t elems_per_u4 = qwen_weight_pack(format) * 4ull;
    return static_cast<uint32_t>(k / elems_per_u4);
}

namespace {

[[nodiscard]] inline Var<float> qwen_hsum4(Var<float4> v) noexcept {
    return (v.x + v.y) + (v.z + v.w);
}

// Sign-extend 4 packed int8 bytes in one uint32 -> float4 using pure vector shifts.
[[nodiscard]] inline Var<float4> qwen_q8_word_to_f32x4(Var<uint> word) noexcept {
    const auto wi = make_int4(cast<int>(word));
    return cast<float4>((wi << make_int4(24, 16, 8, 0)) >> 24);
}

[[nodiscard]] inline Var<float4> qwen_fp8_word_to_f32x4(Var<uint> word) noexcept {
    return make_float4(
        qwen_fp8_e4m3_to_f32_branchless(word & 0xFFu),
        qwen_fp8_e4m3_to_f32_branchless((word >> 8u) & 0xFFu),
        qwen_fp8_e4m3_to_f32_branchless((word >> 16u) & 0xFFu),
        qwen_fp8_e4m3_to_f32_branchless((word >> 24u) & 0xFFu));
}

// Single-row vectorized dot (`M = 1`), zero vgather, explicit fma(float4).
[[nodiscard]] Var<float> qwen_fallback_dot1_vec4(
    const BufferVar<float4> &x4, const BufferVar<uint4> &w4, const BufferVar<float> &scales,
    Var<uint> row, Var<uint> k, Var<uint> group, Var<uint> vecs,
    QwenWeightFormat format) noexcept {
    const auto w_base = row * vecs;
    if (format == QwenWeightFormat::bf16) {
        Var<float4> ae = def(make_float4(0.0f));
        Var<float4> ao = def(make_float4(0.0f));
        $for (vi, vecs) {
            const auto x0 = x4.read(vi * 2u + 0u);
            const auto x1 = x4.read(vi * 2u + 1u);
            const auto xe = make_float4(x0.x, x0.z, x1.x, x1.z);
            const auto xo = make_float4(x0.y, x0.w, x1.y, x1.w);
            const auto wv = w4.read(w_base + vi);
            ae = fma(xe, as<float4>(wv << 16u), ae);
            ao = fma(xo, as<float4>(wv & 0xFFFF0000u), ao);
        };
        return qwen_hsum4(ae + ao);
    }
    if (format == QwenWeightFormat::q8_0) {
        const auto blocks = k >> 5u;
        const auto s_base = row * blocks;
        Var<float4> acc = def(make_float4(0.0f));
        $for (blk, blocks) {
            const auto xb = blk * 8u;
            const auto wb = w_base + blk * 2u;
            const auto wa = w4.read(wb + 0u);
            const auto wb_v = w4.read(wb + 1u);
            const auto s = make_float4(scales.read(s_base + blk));
            Var<float4> b0 = x4.read(xb + 0u) * qwen_q8_word_to_f32x4(wa.x);
            Var<float4> b1 = x4.read(xb + 1u) * qwen_q8_word_to_f32x4(wa.y);
            Var<float4> b2 = x4.read(xb + 2u) * qwen_q8_word_to_f32x4(wa.z);
            Var<float4> b3 = x4.read(xb + 3u) * qwen_q8_word_to_f32x4(wa.w);
            b0 = fma(x4.read(xb + 4u), qwen_q8_word_to_f32x4(wb_v.x), b0);
            b1 = fma(x4.read(xb + 5u), qwen_q8_word_to_f32x4(wb_v.y), b1);
            b2 = fma(x4.read(xb + 6u), qwen_q8_word_to_f32x4(wb_v.z), b2);
            b3 = fma(x4.read(xb + 7u), qwen_q8_word_to_f32x4(wb_v.w), b3);
            acc = fma((b0 + b1) + (b2 + b3), s, acc);
        };
        return qwen_hsum4(acc);
    }
    // fp8_e4m3 (k % 16 == 0, group % 16 == 0, group >= 16).
    const auto g_vecs = group >> 4u;
    const auto groups = k / group;
    const auto s_base = row * groups;
    Var<float4> acc = def(make_float4(0.0f));
    $for (gi, groups) {
        const auto s = make_float4(scales.read(s_base + gi));
        const auto v_begin = gi * g_vecs;
        Var<float4> b0 = def(make_float4(0.0f));
        Var<float4> b1 = def(make_float4(0.0f));
        $for (vi, v_begin, v_begin + g_vecs) {
            const auto xb = vi * 4u;
            const auto wv = w4.read(w_base + vi);
            b0 = fma(x4.read(xb + 0u), qwen_fp8_word_to_f32x4(wv.x), b0);
            b1 = fma(x4.read(xb + 1u), qwen_fp8_word_to_f32x4(wv.y), b1);
            b0 = fma(x4.read(xb + 2u), qwen_fp8_word_to_f32x4(wv.z), b0);
            b1 = fma(x4.read(xb + 3u), qwen_fp8_word_to_f32x4(wv.w), b1);
        };
        acc = fma(b0 + b1, s, acc);
    };
    return qwen_hsum4(acc);
}

// 4-row simultaneous vectorized dot (`M = 1`): loads `x4` ONCE for 4 output rows.
void qwen_fallback_dot4_vec4(
    const BufferVar<float4> &x4, const BufferVar<uint4> &w4, const BufferVar<float> &scales,
    Var<uint> row0, Var<uint> k, Var<uint> group, Var<uint> vecs, QwenWeightFormat format,
    Var<float> &o0, Var<float> &o1, Var<float> &o2, Var<float> &o3) noexcept {
    const auto wb0 = row0 * vecs;
    const auto wb1 = wb0 + vecs;
    const auto wb2 = wb1 + vecs;
    const auto wb3 = wb2 + vecs;
    if (format == QwenWeightFormat::bf16) {
        Var<float4> ae0 = def(make_float4(0.0f)), ao0 = def(make_float4(0.0f));
        Var<float4> ae1 = def(make_float4(0.0f)), ao1 = def(make_float4(0.0f));
        Var<float4> ae2 = def(make_float4(0.0f)), ao2 = def(make_float4(0.0f));
        Var<float4> ae3 = def(make_float4(0.0f)), ao3 = def(make_float4(0.0f));
        $for (vi, vecs) {
            const auto x0 = x4.read(vi * 2u + 0u);
            const auto x1 = x4.read(vi * 2u + 1u);
            const auto xe = make_float4(x0.x, x0.z, x1.x, x1.z);
            const auto xo = make_float4(x0.y, x0.w, x1.y, x1.w);
            const auto v0 = w4.read(wb0 + vi);
            ae0 = fma(xe, as<float4>(v0 << 16u), ae0);
            ao0 = fma(xo, as<float4>(v0 & 0xFFFF0000u), ao0);
            const auto v1 = w4.read(wb1 + vi);
            ae1 = fma(xe, as<float4>(v1 << 16u), ae1);
            ao1 = fma(xo, as<float4>(v1 & 0xFFFF0000u), ao1);
            const auto v2 = w4.read(wb2 + vi);
            ae2 = fma(xe, as<float4>(v2 << 16u), ae2);
            ao2 = fma(xo, as<float4>(v2 & 0xFFFF0000u), ao2);
            const auto v3 = w4.read(wb3 + vi);
            ae3 = fma(xe, as<float4>(v3 << 16u), ae3);
            ao3 = fma(xo, as<float4>(v3 & 0xFFFF0000u), ao3);
        };
        o0 = qwen_hsum4(ae0 + ao0);
        o1 = qwen_hsum4(ae1 + ao1);
        o2 = qwen_hsum4(ae2 + ao2);
        o3 = qwen_hsum4(ae3 + ao3);
        return;
    }
    if (format == QwenWeightFormat::q8_0) {
        const auto blocks = k >> 5u;
        const auto sb0 = row0 * blocks;
        const auto sb1 = sb0 + blocks;
        const auto sb2 = sb1 + blocks;
        const auto sb3 = sb2 + blocks;
        Var<float4> a0 = def(make_float4(0.0f)), a1 = def(make_float4(0.0f));
        Var<float4> a2 = def(make_float4(0.0f)), a3 = def(make_float4(0.0f));
        $for (blk, blocks) {
            const auto xb = blk * 8u;
            const auto x0 = x4.read(xb + 0u);
            const auto x1 = x4.read(xb + 1u);
            const auto x2 = x4.read(xb + 2u);
            const auto x3 = x4.read(xb + 3u);
            const auto x4v = x4.read(xb + 4u);
            const auto x5 = x4.read(xb + 5u);
            const auto x6 = x4.read(xb + 6u);
            const auto x7 = x4.read(xb + 7u);
            const auto off = blk * 2u;
            const auto accum_row = [&](Var<uint> wb, Var<uint> sb, Var<float4> &acc) noexcept {
                const auto wa = w4.read(wb + off + 0u);
                const auto wbv = w4.read(wb + off + 1u);
                const auto s = make_float4(scales.read(sb + blk));
                Var<float4> b0 = x0 * qwen_q8_word_to_f32x4(wa.x);
                Var<float4> b1 = x1 * qwen_q8_word_to_f32x4(wa.y);
                Var<float4> b2 = x2 * qwen_q8_word_to_f32x4(wa.z);
                Var<float4> b3 = x3 * qwen_q8_word_to_f32x4(wa.w);
                b0 = fma(x4v, qwen_q8_word_to_f32x4(wbv.x), b0);
                b1 = fma(x5, qwen_q8_word_to_f32x4(wbv.y), b1);
                b2 = fma(x6, qwen_q8_word_to_f32x4(wbv.z), b2);
                b3 = fma(x7, qwen_q8_word_to_f32x4(wbv.w), b3);
                acc = fma((b0 + b1) + (b2 + b3), s, acc);
            };
            accum_row(wb0, sb0, a0);
            accum_row(wb1, sb1, a1);
            accum_row(wb2, sb2, a2);
            accum_row(wb3, sb3, a3);
        };
        o0 = qwen_hsum4(a0);
        o1 = qwen_hsum4(a1);
        o2 = qwen_hsum4(a2);
        o3 = qwen_hsum4(a3);
        return;
    }
    // fp8_e4m3
    const auto g_vecs = group >> 4u;
    const auto groups = k / group;
    const auto sb0 = row0 * groups;
    const auto sb1 = sb0 + groups;
    const auto sb2 = sb1 + groups;
    const auto sb3 = sb2 + groups;
    Var<float4> a0 = def(make_float4(0.0f)), a1 = def(make_float4(0.0f));
    Var<float4> a2 = def(make_float4(0.0f)), a3 = def(make_float4(0.0f));
    $for (gi, groups) {
        const auto v_begin = gi * g_vecs;
        Var<float4> b0 = def(make_float4(0.0f)), b1 = def(make_float4(0.0f));
        Var<float4> b2 = def(make_float4(0.0f)), b3 = def(make_float4(0.0f));
        $for (vi, v_begin, v_begin + g_vecs) {
            const auto xb = vi * 4u;
            const auto x0 = x4.read(xb + 0u);
            const auto x1 = x4.read(xb + 1u);
            const auto x2 = x4.read(xb + 2u);
            const auto x3 = x4.read(xb + 3u);
            const auto step = [&](Var<uint> wb, Var<float4> &b) noexcept {
                const auto wv = w4.read(wb + vi);
                b = fma(x0, qwen_fp8_word_to_f32x4(wv.x), b);
                b = fma(x1, qwen_fp8_word_to_f32x4(wv.y), b);
                b = fma(x2, qwen_fp8_word_to_f32x4(wv.z), b);
                b = fma(x3, qwen_fp8_word_to_f32x4(wv.w), b);
            };
            step(wb0, b0);
            step(wb1, b1);
            step(wb2, b2);
            step(wb3, b3);
        };
        a0 = fma(b0, make_float4(scales.read(sb0 + gi)), a0);
        a1 = fma(b1, make_float4(scales.read(sb1 + gi)), a1);
        a2 = fma(b2, make_float4(scales.read(sb2 + gi)), a2);
        a3 = fma(b3, make_float4(scales.read(sb3 + gi)), a3);
    };
    o0 = qwen_hsum4(a0);
    o1 = qwen_hsum4(a1);
    o2 = qwen_hsum4(a2);
    o3 = qwen_hsum4(a3);
}

// 2-row dual-stream (gate + up) vectorized dot (`M = 1`): 4 weight streams sharing one `x4`.
void qwen_fallback_dot2_dual_vec4(
    const BufferVar<float4> &x4,
    const BufferVar<uint4> &gw4, const BufferVar<float> &gs,
    const BufferVar<uint4> &uw4, const BufferVar<float> &us,
    Var<uint> row0, Var<uint> k, Var<uint> group, Var<uint> vecs, QwenWeightFormat format,
    Var<float> &g0_out, Var<float> &u0_out, Var<float> &g1_out, Var<float> &u1_out) noexcept {
    const auto wb0 = row0 * vecs;
    const auto wb1 = wb0 + vecs;
    if (format == QwenWeightFormat::bf16) {
        Var<float4> ge0 = def(make_float4(0.0f)), go0 = def(make_float4(0.0f));
        Var<float4> ue0 = def(make_float4(0.0f)), uo0 = def(make_float4(0.0f));
        Var<float4> ge1 = def(make_float4(0.0f)), go1 = def(make_float4(0.0f));
        Var<float4> ue1 = def(make_float4(0.0f)), uo1 = def(make_float4(0.0f));
        $for (vi, vecs) {
            const auto x0 = x4.read(vi * 2u + 0u);
            const auto x1 = x4.read(vi * 2u + 1u);
            const auto xe = make_float4(x0.x, x0.z, x1.x, x1.z);
            const auto xo = make_float4(x0.y, x0.w, x1.y, x1.w);
            const auto gv0 = gw4.read(wb0 + vi);
            ge0 = fma(xe, as<float4>(gv0 << 16u), ge0);
            go0 = fma(xo, as<float4>(gv0 & 0xFFFF0000u), go0);
            const auto uv0 = uw4.read(wb0 + vi);
            ue0 = fma(xe, as<float4>(uv0 << 16u), ue0);
            uo0 = fma(xo, as<float4>(uv0 & 0xFFFF0000u), uo0);
            const auto gv1 = gw4.read(wb1 + vi);
            ge1 = fma(xe, as<float4>(gv1 << 16u), ge1);
            go1 = fma(xo, as<float4>(gv1 & 0xFFFF0000u), go1);
            const auto uv1 = uw4.read(wb1 + vi);
            ue1 = fma(xe, as<float4>(uv1 << 16u), ue1);
            uo1 = fma(xo, as<float4>(uv1 & 0xFFFF0000u), uo1);
        };
        g0_out = qwen_hsum4(ge0 + go0);
        u0_out = qwen_hsum4(ue0 + uo0);
        g1_out = qwen_hsum4(ge1 + go1);
        u1_out = qwen_hsum4(ue1 + uo1);
        return;
    }
    if (format == QwenWeightFormat::q8_0) {
        const auto blocks = k >> 5u;
        const auto sb0 = row0 * blocks;
        const auto sb1 = sb0 + blocks;
        Var<float4> ga0 = def(make_float4(0.0f)), ua0 = def(make_float4(0.0f));
        Var<float4> ga1 = def(make_float4(0.0f)), ua1 = def(make_float4(0.0f));
        $for (blk, blocks) {
            const auto xb = blk * 8u;
            const auto x0 = x4.read(xb + 0u);
            const auto x1 = x4.read(xb + 1u);
            const auto x2 = x4.read(xb + 2u);
            const auto x3 = x4.read(xb + 3u);
            const auto x4v = x4.read(xb + 4u);
            const auto x5 = x4.read(xb + 5u);
            const auto x6 = x4.read(xb + 6u);
            const auto x7 = x4.read(xb + 7u);
            const auto off = blk * 2u;
            const auto accum_stream = [&](const BufferVar<uint4> &w, const BufferVar<float> &sc,
                                          Var<uint> wb, Var<uint> sb, Var<float4> &acc) noexcept {
                const auto wa = w.read(wb + off + 0u);
                const auto wbv = w.read(wb + off + 1u);
                const auto s = make_float4(sc.read(sb + blk));
                Var<float4> b0 = x0 * qwen_q8_word_to_f32x4(wa.x);
                Var<float4> b1 = x1 * qwen_q8_word_to_f32x4(wa.y);
                Var<float4> b2 = x2 * qwen_q8_word_to_f32x4(wa.z);
                Var<float4> b3 = x3 * qwen_q8_word_to_f32x4(wa.w);
                b0 = fma(x4v, qwen_q8_word_to_f32x4(wbv.x), b0);
                b1 = fma(x5, qwen_q8_word_to_f32x4(wbv.y), b1);
                b2 = fma(x6, qwen_q8_word_to_f32x4(wbv.z), b2);
                b3 = fma(x7, qwen_q8_word_to_f32x4(wbv.w), b3);
                acc = fma((b0 + b1) + (b2 + b3), s, acc);
            };
            accum_stream(gw4, gs, wb0, sb0, ga0);
            accum_stream(uw4, us, wb0, sb0, ua0);
            accum_stream(gw4, gs, wb1, sb1, ga1);
            accum_stream(uw4, us, wb1, sb1, ua1);
        };
        g0_out = qwen_hsum4(ga0);
        u0_out = qwen_hsum4(ua0);
        g1_out = qwen_hsum4(ga1);
        u1_out = qwen_hsum4(ua1);
        return;
    }
    // fp8_e4m3
    const auto g_vecs = group >> 4u;
    const auto groups = k / group;
    const auto sb0 = row0 * groups;
    const auto sb1 = sb0 + groups;
    Var<float4> ga0 = def(make_float4(0.0f)), ua0 = def(make_float4(0.0f));
    Var<float4> ga1 = def(make_float4(0.0f)), ua1 = def(make_float4(0.0f));
    $for (gi, groups) {
        const auto v_begin = gi * g_vecs;
        Var<float4> gb0 = def(make_float4(0.0f)), ub0 = def(make_float4(0.0f));
        Var<float4> gb1 = def(make_float4(0.0f)), ub1 = def(make_float4(0.0f));
        $for (vi, v_begin, v_begin + g_vecs) {
            const auto xb = vi * 4u;
            const auto x0 = x4.read(xb + 0u);
            const auto x1 = x4.read(xb + 1u);
            const auto x2 = x4.read(xb + 2u);
            const auto x3 = x4.read(xb + 3u);
            const auto step = [&](const BufferVar<uint4> &w, Var<uint> wb, Var<float4> &b) noexcept {
                const auto wv = w.read(wb + vi);
                b = fma(x0, qwen_fp8_word_to_f32x4(wv.x), b);
                b = fma(x1, qwen_fp8_word_to_f32x4(wv.y), b);
                b = fma(x2, qwen_fp8_word_to_f32x4(wv.z), b);
                b = fma(x3, qwen_fp8_word_to_f32x4(wv.w), b);
            };
            step(gw4, wb0, gb0);
            step(uw4, wb0, ub0);
            step(gw4, wb1, gb1);
            step(uw4, wb1, ub1);
        };
        ga0 = fma(gb0, make_float4(gs.read(sb0 + gi)), ga0);
        ua0 = fma(ub0, make_float4(us.read(sb0 + gi)), ua0);
        ga1 = fma(gb1, make_float4(gs.read(sb1 + gi)), ga1);
        ua1 = fma(ub1, make_float4(us.read(sb1 + gi)), ua1);
    };
    g0_out = qwen_hsum4(ga0);
    u0_out = qwen_hsum4(ua0);
    g1_out = qwen_hsum4(ga1);
    u1_out = qwen_hsum4(ua1);
}

// Register-blocked multi-row prefill dot (`BM = 4` or `BM = 8`) for ONE column `col`.
// Loads and decodes each weight vector ONCE across all `BM` M-rows.
template<uint32_t BM>
void qwen_fallback_gemm_bm_col_vec4(
    const BufferVar<float4> &x4, const BufferVar<uint4> &w4, const BufferVar<float> &scales,
    Var<uint> m0, Var<uint> m, Var<uint> col, Var<uint> k, Var<uint> group, Var<uint> vecs,
    QwenWeightFormat format, Var<float> (&out_vals)[BM]) noexcept {
    static_assert(BM == 4u || BM == 8u || BM == 16u);
    const auto k4 = k >> 2u;
    const auto w_base = col * vecs;
    Var<uint> xb_row[BM];
    for (uint32_t r = 0u; r < BM; ++r) {
        xb_row[r] = qwen_min_u32(m0 + r, m - 1u) * k4;
    }
    Var<float4> acc[BM];
    for (uint32_t r = 0u; r < BM; ++r) {
        acc[r] = def(make_float4(0.0f));
    }
    if (format == QwenWeightFormat::bf16) {
        $for (vi, vecs) {
            const auto wv = w4.read(w_base + vi);
            const auto lo = as<float4>(wv << 16u);
            const auto hi = as<float4>(wv & 0xFFFF0000u);
            // Interleave lo/hi ONCE into two contiguous float4s, amortized over BM rows.
            const auto wf0 = make_float4(lo.x, hi.x, lo.y, hi.y);
            const auto wf1 = make_float4(lo.z, hi.z, lo.w, hi.w);
            const auto k_off0 = vi * 2u;
            const auto k_off1 = k_off0 + 1u;
            for (uint32_t r = 0u; r < BM; ++r) {
                acc[r] = fma(x4.read(xb_row[r] + k_off0), wf0, acc[r]);
                acc[r] = fma(x4.read(xb_row[r] + k_off1), wf1, acc[r]);
            }
        };
    } else if (format == QwenWeightFormat::q8_0) {
        const auto blocks = k >> 5u;
        const auto s_base = col * blocks;
        $for (blk, blocks) {
            const auto wb = w_base + blk * 2u;
            const auto wa = w4.read(wb + 0u);
            const auto wbv = w4.read(wb + 1u);
            const auto s = make_float4(scales.read(s_base + blk));
            const auto kb = blk * 8u;
            const auto wf0 = qwen_q8_word_to_f32x4(wa.x);
            const auto wf1 = qwen_q8_word_to_f32x4(wa.y);
            const auto wf2 = qwen_q8_word_to_f32x4(wa.z);
            const auto wf3 = qwen_q8_word_to_f32x4(wa.w);
            Var<float4> b[BM];
            for (uint32_t r = 0u; r < BM; ++r) {
                const auto xr = xb_row[r] + kb;
                b[r] = x4.read(xr + 0u) * wf0;
                b[r] = fma(x4.read(xr + 1u), wf1, b[r]);
                b[r] = fma(x4.read(xr + 2u), wf2, b[r]);
                b[r] = fma(x4.read(xr + 3u), wf3, b[r]);
            }
            const auto wf4 = qwen_q8_word_to_f32x4(wbv.x);
            const auto wf5 = qwen_q8_word_to_f32x4(wbv.y);
            const auto wf6 = qwen_q8_word_to_f32x4(wbv.z);
            const auto wf7 = qwen_q8_word_to_f32x4(wbv.w);
            for (uint32_t r = 0u; r < BM; ++r) {
                const auto xr = xb_row[r] + kb;
                b[r] = fma(x4.read(xr + 4u), wf4, b[r]);
                b[r] = fma(x4.read(xr + 5u), wf5, b[r]);
                b[r] = fma(x4.read(xr + 6u), wf6, b[r]);
                b[r] = fma(x4.read(xr + 7u), wf7, b[r]);
                acc[r] = fma(b[r], s, acc[r]);
            }
        };
    } else {
        // fp8_e4m3
        const auto g_vecs = group >> 4u;
        const auto groups = k / group;
        const auto s_base = col * groups;
        $for (gi, groups) {
            const auto s = make_float4(scales.read(s_base + gi));
            const auto v_begin = gi * g_vecs;
            Var<float4> b[BM];
            for (uint32_t r = 0u; r < BM; ++r) {
                b[r] = def(make_float4(0.0f));
            }
            $for (vi, v_begin, v_begin + g_vecs) {
                const auto wv = w4.read(w_base + vi);
                const auto wf0 = qwen_fp8_word_to_f32x4(wv.x);
                const auto wf1 = qwen_fp8_word_to_f32x4(wv.y);
                const auto wf2 = qwen_fp8_word_to_f32x4(wv.z);
                const auto wf3 = qwen_fp8_word_to_f32x4(wv.w);
                const auto kb = vi * 4u;
                for (uint32_t r = 0u; r < BM; ++r) {
                    const auto xr = xb_row[r] + kb;
                    b[r] = fma(x4.read(xr + 0u), wf0, b[r]);
                    b[r] = fma(x4.read(xr + 1u), wf1, b[r]);
                    b[r] = fma(x4.read(xr + 2u), wf2, b[r]);
                    b[r] = fma(x4.read(xr + 3u), wf3, b[r]);
                }
            };
            for (uint32_t r = 0u; r < BM; ++r) {
                acc[r] = fma(b[r], s, acc[r]);
            }
        };
    }
    for (uint32_t r = 0u; r < BM; ++r) {
        out_vals[r] = qwen_hsum4(acc[r]);
    }
}

void qwen_fallback_gdn_conv_silu_body(
    const BufferFloat &src, const BufferFloat &weight, const BufferFloat &ring,
    const BufferFloat &out, Var<uint> base, Var<uint> tokens, Var<uint> channels,
    Var<uint> kernel_size) noexcept {
    set_block_size(32u, 1u, 1u);
    set_warp_size(1u);
    const auto lin = qwen_linear_id();
    const auto bid = lin >> 5u;
    const auto tx = lin & 31u;
    const auto grid_blocks = max(dispatch_size().x >> 5u, 1u);
    const auto ch_per_block = (channels + grid_blocks - 1u) / grid_blocks;
    const auto c_begin = bid * ch_per_block;
    const auto c_end = min(c_begin + ch_per_block, channels);
    $if (kernel_size >= 2u & tokens > 0u) {
        Var<uint> c = c_begin + tx;
        $while (c < c_end) {
            $if (kernel_size == 4u) {
                const auto w_base = c * 4u;
                const auto w0 = weight.read(w_base + 0u);
                const auto w1 = weight.read(w_base + 1u);
                const auto w2 = weight.read(w_base + 2u);
                const auto w3 = weight.read(w_base + 3u);
                const auto r_base = c * 3u;
                Var<float> h0 = def(0.0f);
                Var<float> h1 = def(0.0f);
                Var<float> h2 = def(0.0f);
                $if (base >= 3u) { h0 = ring.read(r_base + ((base - 3u) % 3u)); };
                $if (base >= 2u) { h1 = ring.read(r_base + ((base - 2u) % 3u)); };
                $if (base >= 1u) { h2 = ring.read(r_base + ((base - 1u) % 3u)); };
                $for (t, tokens) {
                    const auto cur = src.read(t * channels + c);
                    const auto acc = fma(w3, cur, fma(w2, h2, fma(w1, h1, w0 * h0)));
                    out.write(t * channels + c, qwen_silu(acc));
                    h0 = h1;
                    h1 = h2;
                    h2 = cur;
                };
                const auto end = base + tokens;
                $if (tokens >= 1u) { ring.write(r_base + ((end - 1u) % 3u), h2); };
                $if (tokens >= 2u) { ring.write(r_base + ((end - 2u) % 3u), h1); };
                $if (tokens >= 3u) { ring.write(r_base + ((end - 3u) % 3u), h0); };
            } $else {
                const auto rw = kernel_size - 1u;
                $for (t, tokens) {
                    const auto p = base + t;
                    Var<float> acc = def(0.0f);
                    $for (j, kernel_size) {
                        const auto signed_pos = cast<int>(p) - cast<int>(rw) + cast<int>(j);
                        Var<float> xv = def(0.0f);
                        $if (signed_pos >= 0) {
                            const auto abs_pos = cast<uint>(signed_pos);
                            $if (abs_pos < base) {
                                xv = ring.read(c * rw + (abs_pos % rw));
                            } $else {
                                xv = src.read((abs_pos - base) * channels + c);
                            };
                        };
                        acc += weight.read(c * kernel_size + j) * xv;
                    };
                    out.write(t * channels + c, qwen_silu(acc));
                    ring.write(c * rw + (p % rw), src.read(t * channels + c));
                };
            };
            c += 32u;
        };
    };
}

}// namespace

[[nodiscard]] QwenFallbackGemvVec4Kernel make_qwen_fallback_gemv_vec4_kernel(
    QwenWeightFormat format, QwenMatmulEpilogue epilogue) noexcept {
    QwenFallbackGemvVec4Kernel kernel =
        [format, epilogue](BufferFloat4 x4, BufferUInt4 w4, BufferFloat scales,
                           BufferFloat residual, BufferFloat y,
                           Var<uint> n, Var<uint> k, Var<uint> group,
                           Var<uint> vecs, Var<uint> active_threads) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(luisa::string{"qwen_fallback_gemv_vec4"} +
                     qwen_format_name_suffix(format) +
                     (epilogue == QwenMatmulEpilogue::residual ? "_res" : ""));
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            const auto total_groups = (n + 3u) >> 2u;
            const auto g_begin = bid * active_threads;
            const auto g_end = min(g_begin + active_threads, total_groups);
            $if (k > 0u) {
                Var<uint> g = g_begin + tx;
                $while (g < g_end) {
                    const auto row0 = g * 4u;
                    $if (row0 + 3u < n) {
                        Var<float> o0 = def(0.0f), o1 = def(0.0f), o2 = def(0.0f), o3 = def(0.0f);
                        qwen_fallback_dot4_vec4(x4, w4, scales, row0, k, group, vecs, format,
                                                o0, o1, o2, o3);
                        if (epilogue == QwenMatmulEpilogue::residual) {
                            o0 += residual.read(row0 + 0u);
                            o1 += residual.read(row0 + 1u);
                            o2 += residual.read(row0 + 2u);
                            o3 += residual.read(row0 + 3u);
                        }
                        y.write(row0 + 0u, o0);
                        y.write(row0 + 1u, o1);
                        y.write(row0 + 2u, o2);
                        y.write(row0 + 3u, o3);
                    } $elif (row0 < n) {
                        $for (r, row0, n) {
                            Var<float> v = qwen_fallback_dot1_vec4(x4, w4, scales, r, k, group, vecs, format);
                            if (epilogue == QwenMatmulEpilogue::residual) {
                                v += residual.read(r);
                            }
                            y.write(r, v);
                        };
                    };
                    g += 32u;
                };
            };
        };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gemv_vec4_dispatch(
    uint64_t n, uint64_t k, QwenWeightFormat format, uint32_t group,
    uint32_t &active_threads_out) noexcept {
    if (!qwen_fallback_vec4_supported(k, format, group)) {
        return Result<QwenLaunch1D>::failure(err_invalid("fallback gemv_vec4 geometry unsupported"));
    }
    const auto wn = checked_product_u32(n, k, "fallback gemv_vec4 weights");
    if (!wn.ok()) { return Result<QwenLaunch1D>::failure(wn.status); }
    // Keep grid_count a multiple of 32 AND >= 128 (when enough groups exist) so
    // AkrFastThreadPool disables SMT spin_after_work (avoiding 32-LP spin
    // preemption spikes) while providing fine-grained work stealing and zero
    // tail-wave imbalance.
    const uint64_t total_groups = (n + 3ull) / 4ull;
    const uint64_t target_blocks = (n > 16384ull) ? 512ull
                                   : ((n >= 4096ull) ? 256ull
                                      : ((n >= 2048ull) ? 160ull : 128ull));
    const uint64_t blocks = std::min(total_groups, target_blocks);
    const uint64_t groups_per_block = (total_groups + blocks - 1ull) / blocks;
    const auto gpb_u32 = checked_u32(groups_per_block, "fallback gemv groups_per_block");
    if (!gpb_u32.ok()) { return Result<QwenLaunch1D>::failure(gpb_u32.status); }
    active_threads_out = *gpb_u32.value;
    const auto threads = checked_product_u32(blocks, 32ull, "fallback gemv_vec4 threads");
    if (!threads.ok()) { return Result<QwenLaunch1D>::failure(threads.status); }
    auto plan = plan_qwen_threads(*threads.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

[[nodiscard]] QwenFallbackFfnDecodeVec4Kernel make_qwen_fallback_ffn_decode_vec4_kernel(
    QwenWeightFormat format) noexcept {
    QwenFallbackFfnDecodeVec4Kernel kernel =
        [format](BufferFloat4 x4, BufferUInt4 gate_w4, BufferFloat gate_scales,
                 BufferUInt4 up_w4, BufferFloat up_scales, BufferFloat out,
                 Var<uint> f, Var<uint> k, Var<uint> group, Var<uint> vecs) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(luisa::string{"qwen_fallback_ffn_decode_vec4"} + qwen_format_name_suffix(format));
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            const auto grid_blocks = max(dispatch_size().x >> 5u, 1u);
            const auto total_pairs = (f + 1u) >> 1u;
            const auto pairs_per_block = (total_pairs + grid_blocks - 1u) / grid_blocks;
            const auto p_begin = bid * pairs_per_block;
            const auto p_end = min(p_begin + pairs_per_block, total_pairs);
            $if (k > 0u) {
                Var<uint> p = p_begin + tx;
                $while (p < p_end) {
                    const auto row0 = p * 2u;
                    $if (row0 + 1u < f) {
                        Var<float> g0 = def(0.0f), u0 = def(0.0f), g1 = def(0.0f), u1 = def(0.0f);
                        qwen_fallback_dot2_dual_vec4(x4, gate_w4, gate_scales, up_w4, up_scales,
                                                     row0, k, group, vecs, format, g0, u0, g1, u1);
                        out.write(row0 + 0u, qwen_silu(g0) * u0);
                        out.write(row0 + 1u, qwen_silu(g1) * u1);
                    } $elif (row0 < f) {
                        const auto g0 = qwen_fallback_dot1_vec4(x4, gate_w4, gate_scales, row0, k, group, vecs, format);
                        const auto u0 = qwen_fallback_dot1_vec4(x4, up_w4, up_scales, row0, k, group, vecs, format);
                        out.write(row0, qwen_silu(g0) * u0);
                    };
                    p += 32u;
                };
            };
        };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_ffn_decode_vec4_dispatch(
    uint64_t f, uint64_t k, QwenWeightFormat format, uint32_t group) noexcept {
    if (!qwen_fallback_vec4_supported(k, format, group)) {
        return Result<QwenLaunch1D>::failure(err_invalid("fallback ffn_decode_vec4 geometry unsupported"));
    }
    const auto wn = checked_product_u32(f, k, "fallback ffn_decode_vec4 weights");
    if (!wn.ok()) { return Result<QwenLaunch1D>::failure(wn.status); }
    const uint64_t total_pairs = (f + 1ull) / 2ull;
    const uint64_t target_blocks = (f >= 4096ull) ? 288ull : ((f >= 1024ull) ? 128ull : 32ull);
    const uint64_t blocks = std::min(total_pairs, target_blocks);
    const auto threads = checked_product_u32(blocks, 32ull, "fallback ffn_decode_vec4 threads");
    if (!threads.ok()) { return Result<QwenLaunch1D>::failure(threads.status); }
    auto plan = plan_qwen_threads(*threads.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

[[nodiscard]] QwenFallbackGdnDecodeGatesVec4Kernel make_qwen_fallback_gdn_decode_gates_vec4_kernel(
    QwenWeightFormat format) noexcept {
    QwenFallbackGdnDecodeGatesVec4Kernel kernel =
        [format](BufferFloat4 x4, BufferUInt4 alpha_w4, BufferFloat alpha_scales,
                 BufferUInt4 beta_w4, BufferFloat beta_scales,
                 BufferFloat ssm_a, BufferFloat dt_bias,
                 BufferFloat beta_out, BufferFloat g_out,
                 Var<uint> k, Var<uint> heads, Var<uint> group,
                 Var<float> softplus_threshold, Var<uint> vecs) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(luisa::string{"qwen_fallback_gdn_decode_gates_vec4"} +
                     qwen_format_name_suffix(format));
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            // 2 active rows per block -> 32 blocks for 64 rows (full 32-core utilization).
            $if (tx < 2u & heads > 0u & k > 0u) {
                const auto row = bid * 2u + tx;
                $if (row < heads * 2u) {
                    const auto is_beta = row >= heads;
                    Var<uint> h = def(row);
                    $if (is_beta) { h = row - heads; };
                    Var<float> acc = def(0.0f);
                    $if (is_beta) {
                        acc = qwen_fallback_dot1_vec4(x4, beta_w4, beta_scales, h, k, group, vecs, format);
                    } $else {
                        acc = qwen_fallback_dot1_vec4(x4, alpha_w4, alpha_scales, h, k, group, vecs, format);
                    };
                    $if (is_beta) {
                        beta_out.write(h, qwen_sigmoid(acc));
                    } $else {
                        const auto av = acc + dt_bias.read(h);
                        Var<float> sp = def(0.0f);
                        $if (av > softplus_threshold) {
                            sp = av;
                        } $else {
                            sp = log(1.0f + exp(av));
                        };
                        g_out.write(h, ssm_a.read(h) * sp);
                    };
                };
            };
        };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_decode_gates_vec4_dispatch(
    uint64_t heads, uint64_t k, QwenWeightFormat format, uint32_t group) noexcept {
    if (!qwen_fallback_vec4_supported(k, format, group)) {
        return Result<QwenLaunch1D>::failure(err_invalid("fallback gdn_decode_gates_vec4 geometry unsupported"));
    }
    const auto rows = checked_product_u32(heads, 2ull, "fallback gdn gate rows");
    if (!rows.ok()) { return Result<QwenLaunch1D>::failure(rows.status); }
    const uint64_t blocks = (*rows.value + 1ull) / 2ull;
    const auto threads = checked_product_u32(blocks, 32ull, "fallback gdn gate threads");
    if (!threads.ok()) { return Result<QwenLaunch1D>::failure(threads.status); }
    auto plan = plan_qwen_threads(*threads.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

[[nodiscard]] QwenFallbackGemmVec4Kernel make_qwen_fallback_gemm_vec4_kernel(
    QwenWeightFormat format, QwenMatmulEpilogue epilogue) noexcept {
    QwenFallbackGemmVec4Kernel kernel =
        [format, epilogue](BufferFloat4 x4, BufferUInt4 w4, BufferFloat scales,
                           BufferFloat residual, BufferFloat y,
                           Var<uint> m, Var<uint> n, Var<uint> k,
                           Var<uint> group, Var<uint> vecs, Var<uint> n_blocks) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(luisa::string{"qwen_fallback_gemm_vec4"} +
                     qwen_format_name_suffix(format) +
                     (epilogue == QwenMatmulEpilogue::residual ? "_res" : ""));
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            $if (n_blocks > 0u & m > 0u & k > 0u) {
                constexpr uint32_t kMChunk = 64u;
                const auto mc = bid / n_blocks;
                const auto nb = bid % n_blocks;
                const auto m_begin = mc * kMChunk;
                const auto m_end = min(m_begin + kMChunk, m);
                const auto cols_per_block = (n + n_blocks - 1u) / n_blocks;
                const auto c_begin = nb * cols_per_block;
                const auto c_end = min(c_begin + cols_per_block, n);
                $if (m_begin < m_end) {
                    Var<uint> col = c_begin + tx;
                    $while (col < c_end) {
                        Var<uint> m0 = m_begin;
                        $while (m0 < m_end) {
                            const auto write_tile = [&](auto &vals, uint32_t bm_count) noexcept {
                                for (uint32_t r = 0u; r < bm_count; ++r) {
                                    const auto row = m0 + r;
                                    $if (row < m_end) {
                                        const auto idx = row * n + col;
                                        Var<float> v = vals[r];
                                        if (epilogue == QwenMatmulEpilogue::residual) {
                                            v += residual.read(idx);
                                        }
                                        y.write(idx, v);
                                    };
                                }
                            };
                            $if (m0 + 4u < m_end) {
                                Var<float> vals[8u];
                                qwen_fallback_gemm_bm_col_vec4<8u>(x4, w4, scales, m0, m_end, col, k, group,
                                                                   vecs, format, vals);
                                write_tile(vals, 8u);
                            } $else {
                                Var<float> vals[4u];
                                qwen_fallback_gemm_bm_col_vec4<4u>(x4, w4, scales, m0, m_end, col, k, group,
                                                                   vecs, format, vals);
                                write_tile(vals, 4u);
                            };
                            m0 += qwen_fallback_gemm_bm;
                        };
                        col += 32u;
                    };
                };
            };
        };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gemm_vec4_dispatch(
    uint64_t m, uint64_t n, uint64_t k, QwenWeightFormat format, uint32_t group,
    uint32_t &n_blocks_out) noexcept {
    if (m == 0u || n == 0u || !qwen_fallback_vec4_supported(k, format, group)) {
        return Result<QwenLaunch1D>::failure(err_invalid("fallback gemm_vec4 geometry unsupported"));
    }
    const auto xk = checked_product_u32(m, k, "fallback gemm_vec4 x");
    if (!xk.ok()) { return Result<QwenLaunch1D>::failure(xk.status); }
    const auto wn = checked_product_u32(n, k, "fallback gemm_vec4 weights");
    if (!wn.ok()) { return Result<QwenLaunch1D>::failure(wn.status); }
    const auto yn = checked_product_u32(m, n, "fallback gemm_vec4 output");
    if (!yn.ok()) { return Result<QwenLaunch1D>::failure(yn.status); }
    // Keep up to 64 M-rows in a single column-strip task so each weight row
    // (2.8..18.4 KiB) stays L1D-resident across all BM=8 tiles inside the strip.
    constexpr uint64_t kMChunk = 64ull;
    const uint64_t m_chunks = (m + kMChunk - 1ull) / kMChunk;
    const uint64_t target_blocks = (n >= 9216ull) ? 288ull
                                   : ((n >= 4096ull) ? 256ull
                                      : ((n >= 2048ull) ? 160ull : 128ull));
    uint64_t n_blocks = std::max<uint64_t>(1ull, (target_blocks + m_chunks - 1ull) / m_chunks);
    if (n_blocks > n) { n_blocks = n; }
    const auto nb_u32 = checked_u32(n_blocks, "fallback gemm_vec4 n_blocks");
    if (!nb_u32.ok()) { return Result<QwenLaunch1D>::failure(nb_u32.status); }
    n_blocks_out = *nb_u32.value;
    const auto blocks = checked_product_u32(m_chunks, n_blocks, "fallback gemm_vec4 blocks");
    if (!blocks.ok()) { return Result<QwenLaunch1D>::failure(blocks.status); }
    const auto threads = checked_product_u32(*blocks.value, 32ull, "fallback gemm_vec4 threads");
    if (!threads.ok()) { return Result<QwenLaunch1D>::failure(threads.status); }
    auto plan = plan_qwen_threads(*threads.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

[[nodiscard]] QwenFallbackFfnPrefillVec4Kernel make_qwen_fallback_ffn_prefill_vec4_kernel(
    QwenWeightFormat format) noexcept {
    QwenFallbackFfnPrefillVec4Kernel kernel =
        [format](BufferFloat4 x4, BufferUInt4 gate_w4, BufferFloat gate_scales,
                 BufferUInt4 up_w4, BufferFloat up_scales, BufferFloat out,
                 Var<uint> m, Var<uint> f, Var<uint> k,
                 Var<uint> group, Var<uint> vecs, Var<uint> n_blocks) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(luisa::string{"qwen_fallback_ffn_prefill_vec4"} +
                     qwen_format_name_suffix(format));
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            $if (n_blocks > 0u & m > 0u & k > 0u) {
                constexpr uint32_t kMChunk = 64u;
                const auto mc = bid / n_blocks;
                const auto nb = bid % n_blocks;
                const auto m_begin = mc * kMChunk;
                const auto m_end = min(m_begin + kMChunk, m);
                const auto cols_per_block = (f + n_blocks - 1u) / n_blocks;
                const auto c_begin = nb * cols_per_block;
                const auto c_end = min(c_begin + cols_per_block, f);
                $if (m_begin < m_end) {
                    Var<uint> col = c_begin + tx;
                    $while (col < c_end) {
                        Var<uint> m0 = m_begin;
                        $while (m0 < m_end) {
                            const auto write_swiglu = [&](auto &g_vals, auto &u_vals, uint32_t bm_count) noexcept {
                                for (uint32_t r = 0u; r < bm_count; ++r) {
                                    const auto row = m0 + r;
                                    $if (row < m_end) {
                                        out.write(row * f + col, qwen_silu(g_vals[r]) * u_vals[r]);
                                    };
                                }
                            };
                            $if (m0 + 4u < m_end) {
                                Var<float> g_vals[8u];
                                Var<float> u_vals[8u];
                                qwen_fallback_gemm_bm_col_vec4<8u>(x4, gate_w4, gate_scales, m0, m_end, col,
                                                                   k, group, vecs, format, g_vals);
                                qwen_fallback_gemm_bm_col_vec4<8u>(x4, up_w4, up_scales, m0, m_end, col,
                                                                   k, group, vecs, format, u_vals);
                                write_swiglu(g_vals, u_vals, 8u);
                            } $else {
                                Var<float> g_vals[4u];
                                Var<float> u_vals[4u];
                                qwen_fallback_gemm_bm_col_vec4<4u>(x4, gate_w4, gate_scales, m0, m_end, col,
                                                                   k, group, vecs, format, g_vals);
                                qwen_fallback_gemm_bm_col_vec4<4u>(x4, up_w4, up_scales, m0, m_end, col,
                                                                   k, group, vecs, format, u_vals);
                                write_swiglu(g_vals, u_vals, 4u);
                            };
                            m0 += qwen_fallback_gemm_bm;
                        };
                        col += 32u;
                    };
                };
            };
        };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_ffn_prefill_vec4_dispatch(
    uint64_t m, uint64_t f, uint64_t k, QwenWeightFormat format, uint32_t group,
    uint32_t &n_blocks_out) noexcept {
    return plan_qwen_fallback_gemm_vec4_dispatch(m, f, k, format, group, n_blocks_out);
}

[[nodiscard]] QwenGdnConvKernel make_qwen_fallback_gdn_conv_silu_kernel() noexcept {
    QwenGdnConvKernel kernel = [](BufferFloat src, BufferFloat weight, BufferFloat ring,
                                  BufferFloat out, Var<uint> tokens, Var<uint> channels,
                                  Var<uint> kernel_size, Var<uint> pos0) noexcept {
        set_name("qwen_fallback_gdn_conv_silu");
        qwen_fallback_gdn_conv_silu_body(src, weight, ring, out, pos0, tokens, channels, kernel_size);
    };
    return kernel;
}

[[nodiscard]] QwenGdnConvDevKernel make_qwen_fallback_gdn_conv_silu_dev_kernel() noexcept {
    QwenGdnConvDevKernel kernel = [](BufferFloat src, BufferFloat weight, BufferFloat ring,
                                     BufferFloat out, BufferUInt state, Var<uint> tokens,
                                     Var<uint> channels, Var<uint> kernel_size) noexcept {
        set_name("qwen_fallback_gdn_conv_silu_dev");
        qwen_fallback_gdn_conv_silu_body(src, weight, ring, out,
                                         state.read(qwen_dec_state_position),
                                         tokens, channels, kernel_size);
    };
    return kernel;
}

[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_conv_dispatch(
    uint64_t channels) noexcept {
    const uint64_t raw_blocks = (channels + 31ull) / 32ull;
    const uint64_t blocks = std::min<uint64_t>(raw_blocks, 256ull);
    const auto threads = checked_product_u32(std::max<uint64_t>(1ull, blocks), 32ull,
                                             "fallback gdn conv threads");
    if (!threads.ok()) { return Result<QwenLaunch1D>::failure(threads.status); }
    auto plan = plan_qwen_threads(*threads.value, 32u);
    if (!plan.ok()) { return plan; }
    plan.value->warp_size = qwen_fallback_warp_size;
    return plan;
}

// ---------------------------------------------------------------------------
// 14. Native-width SIMD (16-lane AVX-512 / 2x8 AVX2) fallback kernels.
// ---------------------------------------------------------------------------
[[nodiscard]] bool qwen_fallback_simd16_supported(
    uint64_t k, QwenWeightFormat format, uint32_t group) noexcept {
    if (k == 0u || (k % 32u) != 0u) { return false; }
    if (format == QwenWeightFormat::q8_0) { return group == 32u; }
    if (format == QwenWeightFormat::bf16) { return true; }
    return false;
}

namespace {

using BufferByte = compute::BufferVar<byte>;

[[nodiscard]] inline Var<float> qwen_hsum16(const ArrayFloat<16u> &a) noexcept {
    const auto s0 = (a[0u] + a[1u]) + (a[2u] + a[3u]);
    const auto s1 = (a[4u] + a[5u]) + (a[6u] + a[7u]);
    const auto s2 = (a[8u] + a[9u]) + (a[10u] + a[11u]);
    const auto s3 = (a[12u] + a[13u]) + (a[14u] + a[15u]);
    return (s0 + s1) + (s2 + s3);
}

[[nodiscard]] inline Var<float> qwen_hsum16_pair(const ArrayFloat<16u> &a,
                                                 const ArrayFloat<16u> &b) noexcept {
    ArrayFloat<16u> c;
    $for (j, 16u) { c[j] = a[j] + b[j]; };
    return qwen_hsum16(c);
}

// ---- Q8_0 (`Buffer<float>` + `Buffer<byte>` + `Buffer<float>` scales) -----
[[nodiscard]] Var<float> qwen_fallback_dot1_q8(
    const BufferFloat &x, const BufferByte &w, const BufferFloat &scales,
    Var<uint> row, Var<uint> k) noexcept {
    const auto blocks = k >> 5u;
    const auto sb = row * blocks;
    ArrayFloat<16u> acc;
    $for (j, 16u) { acc[j] = 0.0f; };
    $for (blk, blocks) {
        const auto xb = blk << 5u;
        const auto wb = (sb + blk) << 5u;
        const auto s = scales.read(sb + blk);
        $for (j, 16u) {
            const auto t = fma(x.read(xb + (16u + j)), cast<float>(w.read(wb + (16u + j))),
                               x.read(xb + j) * cast<float>(w.read(wb + j)));
            acc[j] = fma(t, s, acc[j]);
        };
    };
    return qwen_hsum16(acc);
}

void qwen_fallback_dot4_q8(
    const BufferFloat &x, const BufferByte &w, const BufferFloat &scales,
    Var<uint> row0, Var<uint> k,
    Var<float> &o0, Var<float> &o1, Var<float> &o2, Var<float> &o3) noexcept {
    const auto blocks = k >> 5u;
    const auto sb0 = row0 * blocks;
    const auto sb1 = sb0 + blocks;
    const auto sb2 = sb1 + blocks;
    const auto sb3 = sb2 + blocks;
    ArrayFloat<16u> a0, a1, a2, a3;
    $for (j, 16u) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
        a2[j] = 0.0f;
        a3[j] = 0.0f;
    };
    $for (blk, blocks) {
        const auto xb = blk << 5u;
        const auto wb0 = (sb0 + blk) << 5u;
        const auto wb1 = (sb1 + blk) << 5u;
        const auto wb2 = (sb2 + blk) << 5u;
        const auto wb3 = (sb3 + blk) << 5u;
        const auto s0 = scales.read(sb0 + blk);
        const auto s1 = scales.read(sb1 + blk);
        const auto s2 = scales.read(sb2 + blk);
        const auto s3 = scales.read(sb3 + blk);
        $for (j, 16u) {
            const auto xv0 = x.read(xb + j);
            const auto xv1 = x.read(xb + (16u + j));
            a0[j] = fma(fma(xv1, cast<float>(w.read(wb0 + (16u + j))),
                            xv0 * cast<float>(w.read(wb0 + j))), s0, a0[j]);
            a1[j] = fma(fma(xv1, cast<float>(w.read(wb1 + (16u + j))),
                            xv0 * cast<float>(w.read(wb1 + j))), s1, a1[j]);
            a2[j] = fma(fma(xv1, cast<float>(w.read(wb2 + (16u + j))),
                            xv0 * cast<float>(w.read(wb2 + j))), s2, a2[j]);
            a3[j] = fma(fma(xv1, cast<float>(w.read(wb3 + (16u + j))),
                            xv0 * cast<float>(w.read(wb3 + j))), s3, a3[j]);
        };
    };
    o0 = qwen_hsum16(a0);
    o1 = qwen_hsum16(a1);
    o2 = qwen_hsum16(a2);
    o3 = qwen_hsum16(a3);
}

void qwen_fallback_dot2_dual_q8(
    const BufferFloat &x,
    const BufferByte &gw, const BufferFloat &gs,
    const BufferByte &uw, const BufferFloat &us,
    Var<uint> row0, Var<uint> k,
    Var<float> &g0, Var<float> &u0, Var<float> &g1, Var<float> &u1) noexcept {
    const auto blocks = k >> 5u;
    const auto sb0 = row0 * blocks;
    const auto sb1 = sb0 + blocks;
    ArrayFloat<16u> ag0, au0, ag1, au1;
    $for (j, 16u) {
        ag0[j] = 0.0f;
        au0[j] = 0.0f;
        ag1[j] = 0.0f;
        au1[j] = 0.0f;
    };
    $for (blk, blocks) {
        const auto xb = blk << 5u;
        const auto wb0 = (sb0 + blk) << 5u;
        const auto wb1 = (sb1 + blk) << 5u;
        const auto sg0 = gs.read(sb0 + blk);
        const auto su0 = us.read(sb0 + blk);
        const auto sg1 = gs.read(sb1 + blk);
        const auto su1 = us.read(sb1 + blk);
        $for (j, 16u) {
            const auto xv0 = x.read(xb + j);
            const auto xv1 = x.read(xb + (16u + j));
            ag0[j] = fma(fma(xv1, cast<float>(gw.read(wb0 + (16u + j))),
                             xv0 * cast<float>(gw.read(wb0 + j))), sg0, ag0[j]);
            au0[j] = fma(fma(xv1, cast<float>(uw.read(wb0 + (16u + j))),
                             xv0 * cast<float>(uw.read(wb0 + j))), su0, au0[j]);
            ag1[j] = fma(fma(xv1, cast<float>(gw.read(wb1 + (16u + j))),
                             xv0 * cast<float>(gw.read(wb1 + j))), sg1, ag1[j]);
            au1[j] = fma(fma(xv1, cast<float>(uw.read(wb1 + (16u + j))),
                             xv0 * cast<float>(uw.read(wb1 + j))), su1, au1[j]);
        };
    };
    g0 = qwen_hsum16(ag0);
    u0 = qwen_hsum16(au0);
    g1 = qwen_hsum16(ag1);
    u1 = qwen_hsum16(au1);
}

// Register-blocked Q8_0 GEMM column: decodes and pre-scales 32 int8 weights
// ONCE per block across all BM M-rows (`wf = float(w) * scale`). Keeping the
// `r = 0..BM-1` loop INSIDE `$for (j, 16u)` forces LLVM to vectorize
// contiguously along `j` into 512-bit `%zmm` registers (zero vpermt2ps).
template<uint32_t BM, bool FullTile>
void qwen_fallback_gemm_bm_col_q8(
    const BufferFloat &x, const BufferByte &w, const BufferFloat &scales,
    Var<uint> m0, Var<uint> m, Var<uint> col, Var<uint> k,
    Var<float> out_vals[BM]) noexcept {
    const auto blocks = k >> 5u;
    const auto s_base = col * blocks;
    const auto rb0 = m0 * blocks;
    Var<uint> rb_row[BM];
    ArrayFloat<16u> acc[BM];
    for (uint32_t r = 0u; r < BM; ++r) {
        if constexpr (!FullTile) {
            rb_row[r] = min(m0 + r, m - 1u) * blocks;
        }
        $for (j, 16u) { acc[r][j] = 0.0f; };
    }
    $for (blk, blocks) {
        const auto wb = (s_base + blk) << 5u;
        const auto s = scales.read(s_base + blk);
        const auto xb0 = (rb0 + blk) << 5u;
        $for (j, 16u) {
            const auto wf0 = cast<float>(w.read(wb + j)) * s;
            const auto wf1 = cast<float>(w.read(wb + (16u + j))) * s;
            for (uint32_t r = 0u; r < BM; ++r) {
                const auto xr = [&]() noexcept {
                    if constexpr (FullTile) {
                        return xb0 + r * k;
                    } else {
                        return (rb_row[r] + blk) << 5u;
                    }
                }();
                acc[r][j] = fma(x.read(xr + (16u + j)), wf1,
                                fma(x.read(xr + j), wf0, acc[r][j]));
            }
        };
    };
    for (uint32_t r = 0u; r < BM; ++r) {
        out_vals[r] = qwen_hsum16(acc[r]);
    }
}

// Dual-stream register-blocked Q8_0 GEMM (`BM` rows x 2 weight streams):
// shares every `x` load across 2 weight rows (either 2 adjacent output columns
// in GEMM, or gate+up in fused FFN prefill), doubling FMA-per-load density
// while keeping all 16 AVX-512 accumulators + 4 weight vectors inside 32 ZMMs.
template<uint32_t BM>
void qwen_fallback_gemm_bm_dual_q8(
    const BufferFloat &x,
    const BufferByte &wA, const BufferFloat &scalesA, Var<uint> colA,
    const BufferByte &wB, const BufferFloat &scalesB, Var<uint> colB,
    Var<uint> m0, Var<uint> m, Var<uint> k,
    Var<float> outA[BM], Var<float> outB[BM]) noexcept {
    const auto blocks = k >> 5u;
    const auto baseA = colA * blocks;
    const auto baseB = colB * blocks;
    Var<uint> rb_row[BM];
    ArrayFloat<16u> accA[BM];
    ArrayFloat<16u> accB[BM];
    for (uint32_t r = 0u; r < BM; ++r) {
        rb_row[r] = min(m0 + r, m - 1u) * blocks;
        $for (j, 16u) {
            accA[r][j] = 0.0f;
            accB[r][j] = 0.0f;
        };
    }
    $for (blk, blocks) {
        const auto wbA = (baseA + blk) << 5u;
        const auto wbB = (baseB + blk) << 5u;
        const auto sA = scalesA.read(baseA + blk);
        const auto sB = scalesB.read(baseB + blk);
        $for (j, 16u) {
            const auto wfA0 = cast<float>(wA.read(wbA + j)) * sA;
            const auto wfA1 = cast<float>(wA.read(wbA + (16u + j))) * sA;
            const auto wfB0 = cast<float>(wB.read(wbB + j)) * sB;
            const auto wfB1 = cast<float>(wB.read(wbB + (16u + j))) * sB;
            for (uint32_t r = 0u; r < BM; ++r) {
                const auto xr = (rb_row[r] + blk) << 5u;
                const auto xv0 = x.read(xr + j);
                const auto xv1 = x.read(xr + (16u + j));
                accA[r][j] = fma(xv1, wfA1, fma(xv0, wfA0, accA[r][j]));
                accB[r][j] = fma(xv1, wfB1, fma(xv0, wfB0, accB[r][j]));
            }
        };
    };
    for (uint32_t r = 0u; r < BM; ++r) {
        outA[r] = qwen_hsum16(accA[r]);
        outB[r] = qwen_hsum16(accB[r]);
    }
}

// ---- BF16 (`Buffer<float>` + `Buffer<ushort>`) ----------------------------
[[nodiscard]] inline Var<float> qwen_bf16_u16_to_f32(Var<ushort> u) noexcept {
    return as<float>(cast<uint>(u) << 16u);
}

[[nodiscard]] Var<float> qwen_fallback_dot1_bf16(
    const BufferFloat &x, const BufferUShort &w,
    Var<uint> row, Var<uint> k) noexcept {
    const auto blocks = k >> 5u;
    const auto rb = row * blocks;
    ArrayFloat<16u> a0, a1;
    $for (j, 16u) {
        a0[j] = 0.0f;
        a1[j] = 0.0f;
    };
    $for (blk, blocks) {
        const auto xb = blk << 5u;
        const auto wb = (rb + blk) << 5u;
        $for (j, 16u) {
            a0[j] = fma(x.read(xb + j), qwen_bf16_u16_to_f32(w.read(wb + j)), a0[j]);
            a1[j] = fma(x.read(xb + (16u + j)),
                        qwen_bf16_u16_to_f32(w.read(wb + (16u + j))), a1[j]);
        };
    };
    return qwen_hsum16_pair(a0, a1);
}

void qwen_fallback_dot4_bf16(
    const BufferFloat &x, const BufferUShort &w,
    Var<uint> row0, Var<uint> k,
    Var<float> &o0, Var<float> &o1, Var<float> &o2, Var<float> &o3) noexcept {
    const auto blocks = k >> 5u;
    const auto rb0 = row0 * blocks;
    const auto rb1 = rb0 + blocks;
    const auto rb2 = rb1 + blocks;
    const auto rb3 = rb2 + blocks;
    ArrayFloat<16u> a0a, a0b, a1a, a1b, a2a, a2b, a3a, a3b;
    $for (j, 16u) {
        a0a[j] = 0.0f; a0b[j] = 0.0f;
        a1a[j] = 0.0f; a1b[j] = 0.0f;
        a2a[j] = 0.0f; a2b[j] = 0.0f;
        a3a[j] = 0.0f; a3b[j] = 0.0f;
    };
    $for (blk, blocks) {
        const auto xb = blk << 5u;
        const auto wb0 = (rb0 + blk) << 5u;
        const auto wb1 = (rb1 + blk) << 5u;
        const auto wb2 = (rb2 + blk) << 5u;
        const auto wb3 = (rb3 + blk) << 5u;
        $for (j, 16u) {
            const auto xv0 = x.read(xb + j);
            const auto xv1 = x.read(xb + (16u + j));
            a0a[j] = fma(xv0, qwen_bf16_u16_to_f32(w.read(wb0 + j)), a0a[j]);
            a0b[j] = fma(xv1, qwen_bf16_u16_to_f32(w.read(wb0 + (16u + j))), a0b[j]);
            a1a[j] = fma(xv0, qwen_bf16_u16_to_f32(w.read(wb1 + j)), a1a[j]);
            a1b[j] = fma(xv1, qwen_bf16_u16_to_f32(w.read(wb1 + (16u + j))), a1b[j]);
            a2a[j] = fma(xv0, qwen_bf16_u16_to_f32(w.read(wb2 + j)), a2a[j]);
            a2b[j] = fma(xv1, qwen_bf16_u16_to_f32(w.read(wb2 + (16u + j))), a2b[j]);
            a3a[j] = fma(xv0, qwen_bf16_u16_to_f32(w.read(wb3 + j)), a3a[j]);
            a3b[j] = fma(xv1, qwen_bf16_u16_to_f32(w.read(wb3 + (16u + j))), a3b[j]);
        };
    };
    o0 = qwen_hsum16_pair(a0a, a0b);
    o1 = qwen_hsum16_pair(a1a, a1b);
    o2 = qwen_hsum16_pair(a2a, a2b);
    o3 = qwen_hsum16_pair(a3a, a3b);
}

void qwen_fallback_dot2_dual_bf16(
    const BufferFloat &x, const BufferUShort &gw, const BufferUShort &uw,
    Var<uint> row0, Var<uint> k,
    Var<float> &g0, Var<float> &u0, Var<float> &g1, Var<float> &u1) noexcept {
    const auto blocks = k >> 5u;
    const auto rb0 = row0 * blocks;
    const auto rb1 = rb0 + blocks;
    ArrayFloat<16u> ag0a, ag0b, au0a, au0b, ag1a, ag1b, au1a, au1b;
    $for (j, 16u) {
        ag0a[j] = 0.0f; ag0b[j] = 0.0f;
        au0a[j] = 0.0f; au0b[j] = 0.0f;
        ag1a[j] = 0.0f; ag1b[j] = 0.0f;
        au1a[j] = 0.0f; au1b[j] = 0.0f;
    };
    $for (blk, blocks) {
        const auto xb = blk << 5u;
        const auto wb0 = (rb0 + blk) << 5u;
        const auto wb1 = (rb1 + blk) << 5u;
        $for (j, 16u) {
            const auto xv0 = x.read(xb + j);
            const auto xv1 = x.read(xb + (16u + j));
            ag0a[j] = fma(xv0, qwen_bf16_u16_to_f32(gw.read(wb0 + j)), ag0a[j]);
            ag0b[j] = fma(xv1, qwen_bf16_u16_to_f32(gw.read(wb0 + (16u + j))), ag0b[j]);
            au0a[j] = fma(xv0, qwen_bf16_u16_to_f32(uw.read(wb0 + j)), au0a[j]);
            au0b[j] = fma(xv1, qwen_bf16_u16_to_f32(uw.read(wb0 + (16u + j))), au0b[j]);
            ag1a[j] = fma(xv0, qwen_bf16_u16_to_f32(gw.read(wb1 + j)), ag1a[j]);
            ag1b[j] = fma(xv1, qwen_bf16_u16_to_f32(gw.read(wb1 + (16u + j))), ag1b[j]);
            au1a[j] = fma(xv0, qwen_bf16_u16_to_f32(uw.read(wb1 + j)), au1a[j]);
            au1b[j] = fma(xv1, qwen_bf16_u16_to_f32(uw.read(wb1 + (16u + j))), au1b[j]);
        };
    };
    g0 = qwen_hsum16_pair(ag0a, ag0b);
    u0 = qwen_hsum16_pair(au0a, au0b);
    g1 = qwen_hsum16_pair(ag1a, ag1b);
    u1 = qwen_hsum16_pair(au1a, au1b);
}

template<uint32_t BM, bool FullTile>
void qwen_fallback_gemm_bm_col_bf16(
    const BufferFloat &x, const BufferUShort &w,
    Var<uint> m0, Var<uint> m, Var<uint> col, Var<uint> k,
    Var<float> out_vals[BM]) noexcept {
    const auto blocks = k >> 5u;
    const auto c_base = col * blocks;
    const auto rb0 = m0 * blocks;
    Var<uint> rb_row[BM];
    ArrayFloat<16u> acc[BM];
    for (uint32_t r = 0u; r < BM; ++r) {
        if constexpr (!FullTile) {
            rb_row[r] = min(m0 + r, m - 1u) * blocks;
        }
        $for (j, 16u) { acc[r][j] = 0.0f; };
    }
    $for (blk, blocks) {
        const auto wb = (c_base + blk) << 5u;
        const auto xb0 = (rb0 + blk) << 5u;
        $for (j, 16u) {
            const auto wf0 = qwen_bf16_u16_to_f32(w.read(wb + j));
            const auto wf1 = qwen_bf16_u16_to_f32(w.read(wb + (16u + j)));
            for (uint32_t r = 0u; r < BM; ++r) {
                const auto xr = [&]() noexcept {
                    if constexpr (FullTile) {
                        return xb0 + r * k;
                    } else {
                        return (rb_row[r] + blk) << 5u;
                    }
                }();
                acc[r][j] = fma(x.read(xr + (16u + j)), wf1,
                                fma(x.read(xr + j), wf0, acc[r][j]));
            }
        };
    };
    for (uint32_t r = 0u; r < BM; ++r) {
        out_vals[r] = qwen_hsum16(acc[r]);
    }
}

template<uint32_t BM>
void qwen_fallback_gemm_bm_dual_bf16(
    const BufferFloat &x,
    const BufferUShort &wA, Var<uint> colA,
    const BufferUShort &wB, Var<uint> colB,
    Var<uint> m0, Var<uint> m, Var<uint> k,
    Var<float> outA[BM], Var<float> outB[BM]) noexcept {
    const auto blocks = k >> 5u;
    const auto baseA = colA * blocks;
    const auto baseB = colB * blocks;
    Var<uint> rb_row[BM];
    ArrayFloat<16u> accA[BM];
    ArrayFloat<16u> accB[BM];
    for (uint32_t r = 0u; r < BM; ++r) {
        rb_row[r] = min(m0 + r, m - 1u) * blocks;
        $for (j, 16u) {
            accA[r][j] = 0.0f;
            accB[r][j] = 0.0f;
        };
    }
    $for (blk, blocks) {
        const auto wbA = (baseA + blk) << 5u;
        const auto wbB = (baseB + blk) << 5u;
        $for (j, 16u) {
            const auto wfA0 = qwen_bf16_u16_to_f32(wA.read(wbA + j));
            const auto wfA1 = qwen_bf16_u16_to_f32(wA.read(wbA + (16u + j)));
            const auto wfB0 = qwen_bf16_u16_to_f32(wB.read(wbB + j));
            const auto wfB1 = qwen_bf16_u16_to_f32(wB.read(wbB + (16u + j)));
            for (uint32_t r = 0u; r < BM; ++r) {
                const auto xr = (rb_row[r] + blk) << 5u;
                const auto xv0 = x.read(xr + j);
                const auto xv1 = x.read(xr + (16u + j));
                accA[r][j] = fma(xv1, wfA1, fma(xv0, wfA0, accA[r][j]));
                accB[r][j] = fma(xv1, wfB1, fma(xv0, wfB0, accB[r][j]));
            }
        };
    };
    for (uint32_t r = 0u; r < BM; ++r) {
        outA[r] = qwen_hsum16(accA[r]);
        outB[r] = qwen_hsum16(accB[r]);
    }
}

}// namespace

// ---- 14a. Q8_0 kernels ----------------------------------------------------
[[nodiscard]] QwenFallbackGemvQ8Kernel make_qwen_fallback_gemv_q8_kernel(
    QwenMatmulEpilogue epilogue) noexcept {
    QwenFallbackGemvQ8Kernel kernel =
        [epilogue](BufferFloat x, BufferByte w, BufferFloat scales,
                   BufferFloat residual, BufferFloat y,
                   Var<uint> n, Var<uint> k, Var<uint> active_threads) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(epilogue == QwenMatmulEpilogue::residual
                         ? "qwen_fallback_gemv_q8_res"
                         : "qwen_fallback_gemv_q8");
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            const auto total_groups = (n + 3u) >> 2u;
            const auto g_begin = bid * active_threads;
            const auto g_end = min(g_begin + active_threads, total_groups);
            $if (k > 0u) {
                Var<uint> g = g_begin + tx;
                $while (g < g_end) {
                    const auto row0 = g * 4u;
                    $if (row0 + 3u < n) {
                        Var<float> o0 = def(0.0f), o1 = def(0.0f), o2 = def(0.0f), o3 = def(0.0f);
                        qwen_fallback_dot4_q8(x, w, scales, row0, k, o0, o1, o2, o3);
                        if (epilogue == QwenMatmulEpilogue::residual) {
                            o0 += residual.read(row0 + 0u);
                            o1 += residual.read(row0 + 1u);
                            o2 += residual.read(row0 + 2u);
                            o3 += residual.read(row0 + 3u);
                        }
                        y.write(row0 + 0u, o0);
                        y.write(row0 + 1u, o1);
                        y.write(row0 + 2u, o2);
                        y.write(row0 + 3u, o3);
                    } $elif (row0 < n) {
                        $for (r, row0, n) {
                            Var<float> v = qwen_fallback_dot1_q8(x, w, scales, r, k);
                            if (epilogue == QwenMatmulEpilogue::residual) {
                                v += residual.read(r);
                            }
                            y.write(r, v);
                        };
                    };
                    g += 32u;
                };
            };
        };
    return kernel;
}

[[nodiscard]] QwenFallbackFfnDecodeQ8Kernel make_qwen_fallback_ffn_decode_q8_kernel() noexcept {
    QwenFallbackFfnDecodeQ8Kernel kernel =
        [](BufferFloat x, BufferByte gate_w, BufferFloat gate_scales,
           BufferByte up_w, BufferFloat up_scales, BufferFloat out,
           Var<uint> f, Var<uint> k) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name("qwen_fallback_ffn_decode_q8");
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            const auto grid_blocks = max(dispatch_size().x >> 5u, 1u);
            const auto total_pairs = (f + 1u) >> 1u;
            const auto pairs_per_block = (total_pairs + grid_blocks - 1u) / grid_blocks;
            const auto p_begin = bid * pairs_per_block;
            const auto p_end = min(p_begin + pairs_per_block, total_pairs);
            $if (k > 0u) {
                Var<uint> p = p_begin + tx;
                $while (p < p_end) {
                    const auto row0 = p * 2u;
                    $if (row0 + 1u < f) {
                        Var<float> g0 = def(0.0f), u0 = def(0.0f), g1 = def(0.0f), u1 = def(0.0f);
                        qwen_fallback_dot2_dual_q8(x, gate_w, gate_scales, up_w, up_scales,
                                                   row0, k, g0, u0, g1, u1);
                        out.write(row0 + 0u, qwen_silu(g0) * u0);
                        out.write(row0 + 1u, qwen_silu(g1) * u1);
                    } $elif (row0 < f) {
                        const auto g = qwen_fallback_dot1_q8(x, gate_w, gate_scales, row0, k);
                        const auto u = qwen_fallback_dot1_q8(x, up_w, up_scales, row0, k);
                        out.write(row0, qwen_silu(g) * u);
                    };
                    p += 32u;
                };
            };
        };
    return kernel;
}

[[nodiscard]] QwenFallbackGdnDecodeGatesQ8Kernel
make_qwen_fallback_gdn_decode_gates_q8_kernel() noexcept {
    QwenFallbackGdnDecodeGatesQ8Kernel kernel =
        [](BufferFloat x, BufferByte alpha_w, BufferFloat alpha_scales,
           BufferByte beta_w, BufferFloat beta_scales,
           BufferFloat ssm_a, BufferFloat dt_bias,
           BufferFloat beta_out, BufferFloat g_out,
           Var<uint> k, Var<uint> heads, Var<float> softplus_threshold) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name("qwen_fallback_gdn_decode_gates_q8");
            const auto lin = qwen_linear_id();
            const auto h = lin >> 5u;
            const auto tx = lin & 31u;
            $if (h < heads & tx < 2u & k > 0u) {
                $if (tx == 0u) {
                    const auto raw = qwen_fallback_dot1_q8(x, alpha_w, alpha_scales, h, k);
                    const auto av = raw + dt_bias.read(h);
                    Var<float> sp = def(0.0f);
                    $if (av > softplus_threshold) {
                        sp = av;
                    } $else {
                        sp = log(1.0f + exp(av));
                    };
                    g_out.write(h, ssm_a.read(h) * sp);
                } $else {
                    const auto raw = qwen_fallback_dot1_q8(x, beta_w, beta_scales, h, k);
                    beta_out.write(h, qwen_sigmoid(raw));
                };
            };
        };
    return kernel;
}

[[nodiscard]] QwenFallbackGemmQ8Kernel make_qwen_fallback_gemm_q8_kernel(
    QwenMatmulEpilogue epilogue) noexcept {
    QwenFallbackGemmQ8Kernel kernel =
        [epilogue](BufferFloat x, BufferByte w, BufferFloat scales,
                   BufferFloat residual, BufferFloat y,
                   Var<uint> m, Var<uint> n, Var<uint> k, Var<uint> n_blocks) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(epilogue == QwenMatmulEpilogue::residual
                         ? "qwen_fallback_gemm_q8_res"
                         : "qwen_fallback_gemm_q8");
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            $if (n_blocks > 0u & m > 0u & k > 0u) {
                constexpr uint32_t kMChunk = 64u;
                const auto mc = bid / n_blocks;
                const auto nb = bid % n_blocks;
                const auto m_begin = mc * kMChunk;
                const auto m_end = min(m_begin + kMChunk, m);
                const auto total_pairs = (n + 1u) >> 1u;
                const auto pairs_per_block = (total_pairs + n_blocks - 1u) / n_blocks;
                const auto p_begin = nb * pairs_per_block;
                const auto p_end = min(p_begin + pairs_per_block, total_pairs);
                $if (m_begin < m_end) {
                    Var<uint> p = p_begin + tx;
                    $while (p < p_end) {
                        const auto col0 = p * 2u;
                        Var<uint> m0 = m_begin;
                        $while (m0 < m_end) {
                            const auto write_col = [&](Var<uint> col, auto &vals, uint32_t bm_count) noexcept {
                                for (uint32_t r = 0u; r < bm_count; ++r) {
                                    const auto row = m0 + r;
                                    $if (row < m_end) {
                                        const auto idx = row * n + col;
                                        Var<float> v = vals[r];
                                        if (epilogue == QwenMatmulEpilogue::residual) {
                                            v += residual.read(idx);
                                        }
                                        y.write(idx, v);
                                    };
                                }
                            };
                            $if (col0 + 1u < n) {
                                $if (m0 + 4u < m_end) {
                                    Var<float> v0[8u], v1[8u];
                                    qwen_fallback_gemm_bm_dual_q8<8u>(
                                        x, w, scales, col0, w, scales, col0 + 1u, m0, m_end, k, v0, v1);
                                    write_col(col0, v0, 8u);
                                    write_col(col0 + 1u, v1, 8u);
                                } $else {
                                    Var<float> v0[4u], v1[4u];
                                    qwen_fallback_gemm_bm_dual_q8<4u>(
                                        x, w, scales, col0, w, scales, col0 + 1u, m0, m_end, k, v0, v1);
                                    write_col(col0, v0, 4u);
                                    write_col(col0 + 1u, v1, 4u);
                                };
                            } $else {
                                $if (m0 + 4u < m_end) {
                                    Var<float> vals[8u];
                                    qwen_fallback_gemm_bm_col_q8<8u, false>(x, w, scales, m0, m_end, col0, k, vals);
                                    write_col(col0, vals, 8u);
                                } $else {
                                    Var<float> vals[4u];
                                    qwen_fallback_gemm_bm_col_q8<4u, false>(x, w, scales, m0, m_end, col0, k, vals);
                                    write_col(col0, vals, 4u);
                                };
                            };
                            m0 += qwen_fallback_gemm_bm;
                        };
                        p += 32u;
                    };
                };
            };
        };
    return kernel;
}

[[nodiscard]] QwenFallbackFfnPrefillQ8Kernel make_qwen_fallback_ffn_prefill_q8_kernel() noexcept {
    QwenFallbackFfnPrefillQ8Kernel kernel =
        [](BufferFloat x, BufferByte gate_w, BufferFloat gate_scales,
           BufferByte up_w, BufferFloat up_scales, BufferFloat out,
           Var<uint> m, Var<uint> f, Var<uint> k, Var<uint> n_blocks) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name("qwen_fallback_ffn_prefill_q8");
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            $if (n_blocks > 0u & m > 0u & k > 0u) {
                constexpr uint32_t kMChunk = 64u;
                const auto mc = bid / n_blocks;
                const auto nb = bid % n_blocks;
                const auto m_begin = mc * kMChunk;
                const auto m_end = min(m_begin + kMChunk, m);
                const auto cols_per_block = (f + n_blocks - 1u) / n_blocks;
                const auto c_begin = nb * cols_per_block;
                const auto c_end = min(c_begin + cols_per_block, f);
                $if (m_begin < m_end) {
                    Var<uint> col = c_begin + tx;
                    $while (col < c_end) {
                        Var<uint> m0 = m_begin;
                        $while (m0 < m_end) {
                            const auto write_swiglu = [&](auto &g_vals, auto &u_vals, uint32_t bm_count) noexcept {
                                for (uint32_t r = 0u; r < bm_count; ++r) {
                                    const auto row = m0 + r;
                                    $if (row < m_end) {
                                        out.write(row * f + col, qwen_silu(g_vals[r]) * u_vals[r]);
                                    };
                                }
                            };
                            $if (m0 + 4u < m_end) {
                                Var<float> g_vals[8u];
                                Var<float> u_vals[8u];
                                qwen_fallback_gemm_bm_dual_q8<8u>(
                                    x, gate_w, gate_scales, col, up_w, up_scales, col,
                                    m0, m_end, k, g_vals, u_vals);
                                write_swiglu(g_vals, u_vals, 8u);
                            } $else {
                                Var<float> g_vals[4u];
                                Var<float> u_vals[4u];
                                qwen_fallback_gemm_bm_dual_q8<4u>(
                                    x, gate_w, gate_scales, col, up_w, up_scales, col,
                                    m0, m_end, k, g_vals, u_vals);
                                write_swiglu(g_vals, u_vals, 4u);
                            };
                            m0 += qwen_fallback_gemm_bm;
                        };
                        col += 32u;
                    };
                };
            };
        };
    return kernel;
}

// ---- 14b. BF16 kernels ----------------------------------------------------
[[nodiscard]] QwenFallbackGemvBf16Kernel make_qwen_fallback_gemv_bf16_kernel(
    QwenMatmulEpilogue epilogue) noexcept {
    QwenFallbackGemvBf16Kernel kernel =
        [epilogue](BufferFloat x, BufferUShort w,
                   BufferFloat residual, BufferFloat y,
                   Var<uint> n, Var<uint> k, Var<uint> active_threads) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(epilogue == QwenMatmulEpilogue::residual
                         ? "qwen_fallback_gemv_bf16_res"
                         : "qwen_fallback_gemv_bf16");
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            const auto total_groups = (n + 3u) >> 2u;
            const auto g_begin = bid * active_threads;
            const auto g_end = min(g_begin + active_threads, total_groups);
            $if (k > 0u) {
                Var<uint> g = g_begin + tx;
                $while (g < g_end) {
                    const auto row0 = g * 4u;
                    $if (row0 + 3u < n) {
                        Var<float> o0 = def(0.0f), o1 = def(0.0f), o2 = def(0.0f), o3 = def(0.0f);
                        qwen_fallback_dot4_bf16(x, w, row0, k, o0, o1, o2, o3);
                        if (epilogue == QwenMatmulEpilogue::residual) {
                            o0 += residual.read(row0 + 0u);
                            o1 += residual.read(row0 + 1u);
                            o2 += residual.read(row0 + 2u);
                            o3 += residual.read(row0 + 3u);
                        }
                        y.write(row0 + 0u, o0);
                        y.write(row0 + 1u, o1);
                        y.write(row0 + 2u, o2);
                        y.write(row0 + 3u, o3);
                    } $elif (row0 < n) {
                        $for (r, row0, n) {
                            Var<float> v = qwen_fallback_dot1_bf16(x, w, r, k);
                            if (epilogue == QwenMatmulEpilogue::residual) {
                                v += residual.read(r);
                            }
                            y.write(r, v);
                        };
                    };
                    g += 32u;
                };
            };
        };
    return kernel;
}

[[nodiscard]] QwenFallbackFfnDecodeBf16Kernel make_qwen_fallback_ffn_decode_bf16_kernel() noexcept {
    QwenFallbackFfnDecodeBf16Kernel kernel =
        [](BufferFloat x, BufferUShort gate_w, BufferUShort up_w, BufferFloat out,
           Var<uint> f, Var<uint> k) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name("qwen_fallback_ffn_decode_bf16");
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            const auto grid_blocks = max(dispatch_size().x >> 5u, 1u);
            const auto total_pairs = (f + 1u) >> 1u;
            const auto pairs_per_block = (total_pairs + grid_blocks - 1u) / grid_blocks;
            const auto p_begin = bid * pairs_per_block;
            const auto p_end = min(p_begin + pairs_per_block, total_pairs);
            $if (k > 0u) {
                Var<uint> p = p_begin + tx;
                $while (p < p_end) {
                    const auto row0 = p * 2u;
                    $if (row0 + 1u < f) {
                        Var<float> g0 = def(0.0f), u0 = def(0.0f), g1 = def(0.0f), u1 = def(0.0f);
                        qwen_fallback_dot2_dual_bf16(x, gate_w, up_w, row0, k, g0, u0, g1, u1);
                        out.write(row0 + 0u, qwen_silu(g0) * u0);
                        out.write(row0 + 1u, qwen_silu(g1) * u1);
                    } $elif (row0 < f) {
                        const auto g = qwen_fallback_dot1_bf16(x, gate_w, row0, k);
                        const auto u = qwen_fallback_dot1_bf16(x, up_w, row0, k);
                        out.write(row0, qwen_silu(g) * u);
                    };
                    p += 32u;
                };
            };
        };
    return kernel;
}

[[nodiscard]] QwenFallbackGdnDecodeGatesBf16Kernel
make_qwen_fallback_gdn_decode_gates_bf16_kernel() noexcept {
    QwenFallbackGdnDecodeGatesBf16Kernel kernel =
        [](BufferFloat x, BufferUShort alpha_w, BufferUShort beta_w,
           BufferFloat ssm_a, BufferFloat dt_bias,
           BufferFloat beta_out, BufferFloat g_out,
           Var<uint> k, Var<uint> heads, Var<float> softplus_threshold) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name("qwen_fallback_gdn_decode_gates_bf16");
            const auto lin = qwen_linear_id();
            const auto h = lin >> 5u;
            const auto tx = lin & 31u;
            $if (h < heads & tx < 2u & k > 0u) {
                $if (tx == 0u) {
                    const auto raw = qwen_fallback_dot1_bf16(x, alpha_w, h, k);
                    const auto av = raw + dt_bias.read(h);
                    Var<float> sp = def(0.0f);
                    $if (av > softplus_threshold) {
                        sp = av;
                    } $else {
                        sp = log(1.0f + exp(av));
                    };
                    g_out.write(h, ssm_a.read(h) * sp);
                } $else {
                    const auto raw = qwen_fallback_dot1_bf16(x, beta_w, h, k);
                    beta_out.write(h, qwen_sigmoid(raw));
                };
            };
        };
    return kernel;
}

[[nodiscard]] QwenFallbackGemmBf16Kernel make_qwen_fallback_gemm_bf16_kernel(
    QwenMatmulEpilogue epilogue) noexcept {
    QwenFallbackGemmBf16Kernel kernel =
        [epilogue](BufferFloat x, BufferUShort w,
                   BufferFloat residual, BufferFloat y,
                   Var<uint> m, Var<uint> n, Var<uint> k, Var<uint> n_blocks) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name(epilogue == QwenMatmulEpilogue::residual
                         ? "qwen_fallback_gemm_bf16_res"
                         : "qwen_fallback_gemm_bf16");
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            $if (n_blocks > 0u & m > 0u & k > 0u) {
                constexpr uint32_t kMChunk = 64u;
                const auto mc = bid / n_blocks;
                const auto nb = bid % n_blocks;
                const auto m_begin = mc * kMChunk;
                const auto m_end = min(m_begin + kMChunk, m);
                const auto total_pairs = (n + 1u) >> 1u;
                const auto pairs_per_block = (total_pairs + n_blocks - 1u) / n_blocks;
                const auto p_begin = nb * pairs_per_block;
                const auto p_end = min(p_begin + pairs_per_block, total_pairs);
                $if (m_begin < m_end) {
                    Var<uint> p = p_begin + tx;
                    $while (p < p_end) {
                        const auto col0 = p * 2u;
                        Var<uint> m0 = m_begin;
                        $while (m0 < m_end) {
                            const auto write_col = [&](Var<uint> col, auto &vals, uint32_t bm_count) noexcept {
                                for (uint32_t r = 0u; r < bm_count; ++r) {
                                    const auto row = m0 + r;
                                    $if (row < m_end) {
                                        const auto idx = row * n + col;
                                        Var<float> v = vals[r];
                                        if (epilogue == QwenMatmulEpilogue::residual) {
                                            v += residual.read(idx);
                                        }
                                        y.write(idx, v);
                                    };
                                }
                            };
                            $if (col0 + 1u < n) {
                                $if (m0 + 4u < m_end) {
                                    Var<float> v0[8u], v1[8u];
                                    qwen_fallback_gemm_bm_dual_bf16<8u>(
                                        x, w, col0, w, col0 + 1u, m0, m_end, k, v0, v1);
                                    write_col(col0, v0, 8u);
                                    write_col(col0 + 1u, v1, 8u);
                                } $else {
                                    Var<float> v0[4u], v1[4u];
                                    qwen_fallback_gemm_bm_dual_bf16<4u>(
                                        x, w, col0, w, col0 + 1u, m0, m_end, k, v0, v1);
                                    write_col(col0, v0, 4u);
                                    write_col(col0 + 1u, v1, 4u);
                                };
                            } $else {
                                $if (m0 + 4u < m_end) {
                                    Var<float> vals[8u];
                                    qwen_fallback_gemm_bm_col_bf16<8u, false>(x, w, m0, m_end, col0, k, vals);
                                    write_col(col0, vals, 8u);
                                } $else {
                                    Var<float> vals[4u];
                                    qwen_fallback_gemm_bm_col_bf16<4u, false>(x, w, m0, m_end, col0, k, vals);
                                    write_col(col0, vals, 4u);
                                };
                            };
                            m0 += qwen_fallback_gemm_bm;
                        };
                        p += 32u;
                    };
                };
            };
        };
    return kernel;
}

[[nodiscard]] QwenFallbackFfnPrefillBf16Kernel
make_qwen_fallback_ffn_prefill_bf16_kernel() noexcept {
    QwenFallbackFfnPrefillBf16Kernel kernel =
        [](BufferFloat x, BufferUShort gate_w, BufferUShort up_w, BufferFloat out,
           Var<uint> m, Var<uint> f, Var<uint> k, Var<uint> n_blocks) noexcept {
            set_block_size(32u, 1u, 1u);
            set_warp_size(1u);
            set_name("qwen_fallback_ffn_prefill_bf16");
            const auto lin = qwen_linear_id();
            const auto bid = lin >> 5u;
            const auto tx = lin & 31u;
            $if (n_blocks > 0u & m > 0u & k > 0u) {
                constexpr uint32_t kMChunk = 64u;
                const auto mc = bid / n_blocks;
                const auto nb = bid % n_blocks;
                const auto m_begin = mc * kMChunk;
                const auto m_end = min(m_begin + kMChunk, m);
                const auto cols_per_block = (f + n_blocks - 1u) / n_blocks;
                const auto c_begin = nb * cols_per_block;
                const auto c_end = min(c_begin + cols_per_block, f);
                $if (m_begin < m_end) {
                    Var<uint> col = c_begin + tx;
                    $while (col < c_end) {
                        Var<uint> m0 = m_begin;
                        $while (m0 < m_end) {
                            const auto write_swiglu = [&](auto &g_vals, auto &u_vals, uint32_t bm_count) noexcept {
                                for (uint32_t r = 0u; r < bm_count; ++r) {
                                    const auto row = m0 + r;
                                    $if (row < m_end) {
                                        out.write(row * f + col, qwen_silu(g_vals[r]) * u_vals[r]);
                                    };
                                }
                            };
                            $if (m0 + 4u < m_end) {
                                Var<float> g_vals[8u];
                                Var<float> u_vals[8u];
                                qwen_fallback_gemm_bm_dual_bf16<8u>(
                                    x, gate_w, col, up_w, col, m0, m_end, k, g_vals, u_vals);
                                write_swiglu(g_vals, u_vals, 8u);
                            } $else {
                                Var<float> g_vals[4u];
                                Var<float> u_vals[4u];
                                qwen_fallback_gemm_bm_dual_bf16<4u>(
                                    x, gate_w, col, up_w, col, m0, m_end, k, g_vals, u_vals);
                                write_swiglu(g_vals, u_vals, 4u);
                            };
                            m0 += qwen_fallback_gemm_bm;
                        };
                        col += 32u;
                    };
                };
            };
        };
    return kernel;
}

}// namespace luisa::inference::dsl
