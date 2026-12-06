// Qwen4-35B-A3B engine layer -- Rule 2 dual-mode N-gram (PLE / Engram)
// subsystem (Plan 02). See qwen4_ngram.h for the full contract.
//
// Never throws, no RTTI, fail-closed everywhere: there is NO silent fallback
// from device mode to host mode (an over-budget device table is an
// out_of_memory Status advising --ngram-mode host, never a mode switch).

#include "qwen4/qwen4_ngram.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <thread>

#include <marl/scheduler.h>

#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/dsl/sugar.h>

namespace luisa::qwen4 {

namespace {

using namespace luisa::compute;

[[nodiscard]] double elapsed_ms(std::chrono::steady_clock::time_point a,
                                std::chrono::steady_clock::time_point b) noexcept {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Parse a decimal device.query() answer (empty / non-numeric -> false), the
// same convention as qwen/caps.cpp.
[[nodiscard]] bool query_u64(compute::Device &device, luisa::string_view key,
                             uint64_t &out) noexcept {
    const auto answer = luisa::string{device.query(key)};
    if (answer.empty()) { return false; }
    uint64_t value = 0u;
    for (auto c : answer) {
        if (c < '0' || c > '9') { return false; }
        if (value > (UINT64_MAX - static_cast<uint64_t>(c - '0')) / 10u) { return false; }
        value = value * 10u + static_cast<uint64_t>(c - '0');
    }
    out = value;
    return true;
}

// ---------------------------------------------------------------------------
// Host 32-bit-limb arithmetic (the exact twin of the shader helpers below).
// ---------------------------------------------------------------------------
// Full 64-bit product of two u32 as (lo, hi), 16-bit limbs, all wrapping-safe.
inline void mul_u32_full_host(uint32_t a, uint32_t b, uint32_t &lo, uint32_t &hi) noexcept {
    const uint32_t a0 = a & 0xFFFFu, a1 = a >> 16u;
    const uint32_t b0 = b & 0xFFFFu, b1 = b >> 16u;
    const uint32_t c0 = a0 * b0;
    const uint32_t c1 = a0 * b1;
    const uint32_t c2 = a1 * b0;
    const uint32_t c3 = a1 * b1;
    const uint32_t t = (c0 >> 16u) + (c1 & 0xFFFFu) + (c2 & 0xFFFFu);
    lo = (c0 & 0xFFFFu) | (t << 16u);
    hi = c3 + (c1 >> 16u) + (c2 >> 16u) + (t >> 16u);
}
// (a_hi:a_lo) * (b_hi:b_lo) mod 2^64 via limb products + wrapping cross terms.
inline void mul_u64_wrapping_host(uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi,
                                  uint32_t &lo, uint32_t &hi) noexcept {
    uint32_t ll_lo = 0u, ll_hi = 0u;
    mul_u32_full_host(a_lo, b_lo, ll_lo, ll_hi);
    const uint32_t cross = a_lo * b_hi + a_hi * b_lo;// mod 2^32 by construction
    lo = ll_lo;
    hi = ll_hi + cross;
}

}// namespace

// ---------------------------------------------------------------------------
// A. Exact 64-bit hash & predecessor history.
// ---------------------------------------------------------------------------
Qwen4PleTokenHistory qwen4_ple_initial_history(const Qwen4PleHashParams &params) noexcept {
    return Qwen4PleTokenHistory{params.ple_eos_token_id, params.ple_eos_token_id};
}

uint64_t qwen4_ple_mix_hash(int64_t t0, int64_t t1, int64_t t2, uint32_t order,
                            const uint64_t mul[3]) noexcept {
    // uint64_t conversion of a negative int64 is well-defined (mod 2^64), so
    // the wrapping multiplies below are exact for every token value.
    const uint64_t t[3] = {static_cast<uint64_t>(t0), static_cast<uint64_t>(t1),
                           static_cast<uint64_t>(t2)};
    const uint32_t n = order < 1u ? 1u : (order > 3u ? 3u : order);
    uint64_t mixed = 0u;
    for (uint32_t i = 0u; i < n; ++i) { mixed ^= t[i] * mul[i]; }
    return mixed;
}

uint64_t qwen4_ple_row_id(uint64_t mixed_bits, int64_t prime_h, uint64_t offset_h) noexcept {
    if (prime_h <= 0) { return offset_h; }// defensive; validate() rejects this
    const int64_t s = std::bit_cast<int64_t>(mixed_bits);
    const int64_t p = prime_h;
    // C++ % truncates toward zero; shift into the mathematical [0, p) range.
    // INT64_MIN % p is well-defined (p != -1), so there is no UB anywhere.
    int64_t r = s % p;
    if (r < 0) { r += p; }
    return offset_h + static_cast<uint64_t>(r);
}

uint64_t qwen4_ple_row_id_limbs32(int64_t t0, int64_t t1, int64_t t2, uint32_t order,
                                  const uint64_t mul[3], int64_t prime_h,
                                  uint64_t offset_h) noexcept {
    if (prime_h <= 0) { return offset_h; }// defensive; validate() rejects this
    const uint64_t t[3] = {static_cast<uint64_t>(t0), static_cast<uint64_t>(t1),
                           static_cast<uint64_t>(t2)};
    const uint32_t n = order < 1u ? 1u : (order > 3u ? 3u : order);
    uint32_t mlo = 0u, mhi = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t plo = 0u, phi = 0u;
        mul_u64_wrapping_host(static_cast<uint32_t>(t[i]),
                              static_cast<uint32_t>(t[i] >> 32u),
                              static_cast<uint32_t>(mul[i]),
                              static_cast<uint32_t>(mul[i] >> 32u), plo, phi);
        mlo ^= plo;
        mhi ^= phi;
    }
    const bool is_neg = (mhi & 0x80000000u) != 0u;
    uint32_t alo = mlo, ahi = mhi;
    if (is_neg) {// two's-complement magnitude
        alo = ~mlo + 1u;
        ahi = ~mhi + (alo == 0u ? 1u : 0u);
    }
    // |s| mod p by byte-Horner: r < p < 2^24, so r * 256 + byte < 2^32 always.
    const uint32_t p = static_cast<uint32_t>(prime_h);
    uint32_t r = 0u;
    for (int k = 3; k >= 0; --k) { r = (r * 256u + ((ahi >> (k * 8)) & 0xFFu)) % p; }
    for (int k = 3; k >= 0; --k) { r = (r * 256u + ((alo >> (k * 8)) & 0xFFu)) % p; }
    if (is_neg && r != 0u) { r = p - r; }
    return offset_h + static_cast<uint64_t>(r);
}

void qwen4_ple_resolve_triples(luisa::span<const uint32_t> tokens,
                               const Qwen4PleHashParams &params,
                               Qwen4PleTokenHistory history_in,
                               luisa::span<int64_t> out_triples_3T,
                               Qwen4PleTokenHistory &history_out) noexcept {
    Qwen4PleTokenHistory history = history_in;
    const size_t n = tokens.size();
    for (size_t i = 0u; i < n; ++i) {
        const int64_t t0 = static_cast<int64_t>(tokens[i]);
        out_triples_3T[3u * i + 0u] = t0;
        out_triples_3T[3u * i + 1u] = history.prev1;
        out_triples_3T[3u * i + 2u] = history.prev2;
        if (t0 == params.ple_eos_token_id || t0 == params.ple_pad_token_id) {
            history = Qwen4PleTokenHistory{params.ple_eos_token_id, params.ple_eos_token_id};
        } else {
            history.prev2 = history.prev1;
            history.prev1 = t0;
        }
    }
    history_out = history;
}

Status qwen4_ple_dequantize_row(Qwen4PleFormat fmt, uint32_t head_dim,
                                luisa::span<const std::byte> src_row,
                                luisa::span<float> dst_row) noexcept {
    if (head_dim == 0u || head_dim % 32u != 0u) {
        return Status::error(StatusCode::invalid_argument,
                             "PLE head_dim must be a positive multiple of 32", "head_dim");
    }
    const uint64_t row_bytes = qwen4_ple_row_bytes(fmt, head_dim);
    if (src_row.size() != row_bytes) {
        return Status::error(StatusCode::invalid_argument,
                             "PLE source row byte size mismatch", "src_row");
    }
    if (dst_row.size() != head_dim) {
        return Status::error(StatusCode::invalid_argument,
                             "PLE destination row size mismatch", "dst_row");
    }
    const uint32_t blocks = head_dim / 32u;
    switch (fmt) {
        case Qwen4PleFormat::bf16: {
            for (uint32_t d = 0u; d < head_dim; ++d) {
                uint16_t bits = 0u;
                std::memcpy(&bits, src_row.data() + 2u * d, sizeof(bits));
                dst_row[d] = luisa::qwen::bf16_to_f32(bits);
            }
            return Status::success();
        }
        case Qwen4PleFormat::q8_0: {
            for (uint32_t b = 0u; b < blocks; ++b) {
                const std::byte *block = src_row.data() + b * luisa::qwen::kQ8_0BlockBytes;
                uint16_t d_bits = 0u;
                std::memcpy(&d_bits, block, sizeof(d_bits));
                const float d = luisa::qwen::fp16_to_f32(d_bits);
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const auto code = static_cast<int8_t>(static_cast<uint8_t>(block[2u + j]));
                    dst_row[b * 32u + j] = static_cast<float>(code) * d;
                }
            }
            return Status::success();
        }
        case Qwen4PleFormat::q5_1: {
            for (uint32_t b = 0u; b < blocks; ++b) {
                luisa::qwen::dequantize_q5_1_block(
                    src_row.data() + b * luisa::qwen::kQ5_1BlockBytes, dst_row.data() + b * 32u);
            }
            return Status::success();
        }
        case Qwen4PleFormat::iq4_nl: {
            for (uint32_t b = 0u; b < blocks; ++b) {
                luisa::qwen::dequantize_iq4_nl_block(
                    src_row.data() + b * luisa::qwen::kIQ4_NLBlockBytes, dst_row.data() + b * 32u);
            }
            return Status::success();
        }
    }
    return Status::error(StatusCode::invalid_argument, "unknown PLE format", "fmt");
}

Status ref_qwen4_ple_lookup(const Qwen4Geometry &g, const Qwen4PleHashParams &params,
                            Qwen4PleFormat fmt, luisa::span<const std::byte> table_bytes,
                            luisa::span<const uint32_t> tokens,
                            Qwen4PleTokenHistory history_in,
                            Qwen4PleTokenHistory &history_out,
                            luisa::span<float> out_ple) noexcept {
    if (auto s = params.validate(g); !s.ok()) { return s; }
    const uint32_t head_dim = g.ple_head_dim;
    const uint32_t num_heads = g.ple_num_heads();
    if (num_heads == 0u || num_heads > 16u) {
        return Status::error(StatusCode::invalid_argument,
                             "PLE head count must be in [1, 16]", "ple_num_heads");
    }
    const uint64_t row_bytes = qwen4_ple_row_bytes(fmt, head_dim);
    uint64_t expect = 0u;
    if (row_bytes == 0u || !luisa::qwen::checked_mul(g.ple_table_rows, row_bytes, expect)) {
        return Status::error(StatusCode::invalid_argument, "PLE table size overflow", "table");
    }
    if (table_bytes.size() != expect) {
        return Status::error(StatusCode::invalid_argument, "PLE table byte size mismatch",
                             "table_bytes");
    }
    const uint64_t embed = g.ple_embed_dim();
    if (out_ple.size() != tokens.size() * embed) {
        return Status::error(StatusCode::invalid_argument, "PLE output size mismatch", "out_ple");
    }
    luisa::vector<int64_t> triples;
    luisa::vector_resize(triples, 3u * tokens.size());
    qwen4_ple_resolve_triples(tokens, params, history_in, triples, history_out);
    luisa::vector<float> row;
    luisa::vector_resize(row, head_dim);
    for (size_t i = 0u; i < tokens.size(); ++i) {
        const int64_t t0 = triples[3u * i + 0u];
        const int64_t t1 = triples[3u * i + 1u];
        const int64_t t2 = triples[3u * i + 2u];
        for (uint32_t h = 0u; h < num_heads; ++h) {
            const uint32_t order = h < g.ple_bigram_heads ? 2u : 3u;
            const uint64_t mixed = qwen4_ple_mix_hash(t0, t1, t2, order, params.multipliers);
            const uint64_t rid = qwen4_ple_row_id(mixed, params.primes[h], params.offsets[h]);
            if (rid >= g.ple_table_rows) {
                return Status::error(StatusCode::internal_error,
                                     "PLE row id escapes the table", "row_id");
            }
            if (auto s = qwen4_ple_dequantize_row(
                    fmt, head_dim,
                    table_bytes.subspan(rid * row_bytes, row_bytes), row);
                !s.ok()) {
                return s;
            }
            float *dst = out_ple.data() + i * embed + h * head_dim;
            std::memcpy(dst, row.data(), head_dim * sizeof(float));
        }
    }
    return Status::success();
}

Status qwen4_ple_pack_hash_params(const Qwen4PleHashParams &params,
                                  luisa::span<uint32_t> out) noexcept {
    if (out.size() != kQwen4PleHashParamWords) {
        return Status::error(StatusCode::invalid_argument,
                             "PLE hash-param packing needs exactly 70 words", "out");
    }
    for (uint32_t i = 0u; i < 3u; ++i) {
        out[2u * i + 0u] = static_cast<uint32_t>(params.multipliers[i]);
        out[2u * i + 1u] = static_cast<uint32_t>(params.multipliers[i] >> 32u);
    }
    for (uint32_t h = 0u; h < 16u; ++h) {
        const uint64_t p = static_cast<uint64_t>(params.primes[h]);
        out[6u + 2u * h + 0u] = static_cast<uint32_t>(p);
        out[6u + 2u * h + 1u] = static_cast<uint32_t>(p >> 32u);
        out[38u + 2u * h + 0u] = static_cast<uint32_t>(params.offsets[h]);
        out[38u + 2u * h + 1u] = static_cast<uint32_t>(params.offsets[h] >> 32u);
    }
    return Status::success();
}

Status qwen4_ple_pack_triples(luisa::span<const int64_t> triples_3T,
                              luisa::span<uint32_t> out_pairs) noexcept {
    if (out_pairs.size() != triples_3T.size() * 2u) {
        return Status::error(StatusCode::invalid_argument,
                             "PLE triple packing needs exactly 2 words per value", "out_pairs");
    }
    for (size_t i = 0u; i < triples_3T.size(); ++i) {
        const uint64_t v = static_cast<uint64_t>(triples_3T[i]);
        out_pairs[2u * i + 0u] = static_cast<uint32_t>(v);
        out_pairs[2u * i + 1u] = static_cast<uint32_t>(v >> 32u);
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// B. Dispatch planner + DSL kernels.
// ---------------------------------------------------------------------------
Result<Qwen4PleWarpLaunch> qwen4_ple_plan_warp_dispatch(uint64_t warp_count) noexcept {
    constexpr uint64_t kWarpsPerBlock = 4u;
    constexpr uint64_t kBlockThreads = 128u;
    constexpr uint64_t kMaxGroups = 65535u;
    Qwen4PleWarpLaunch plan{};
    if (warp_count == 0u) { return Result<Qwen4PleWarpLaunch>::success(plan); }
    const uint64_t groups = (warp_count + kWarpsPerBlock - 1u) / kWarpsPerBlock;
    const uint64_t gx = std::min(groups, kMaxGroups);
    const uint64_t gy = (groups + gx - 1u) / gx;
    if (gy > kMaxGroups || groups > kMaxGroups * kMaxGroups) {
        return Result<Qwen4PleWarpLaunch>::failure(
            StatusCode::invalid_argument,
            "PLE warp dispatch exceeds the 65535-groups-per-dimension envelope", "warp_count");
    }
    plan.threads_x = static_cast<uint32_t>(gx * kBlockThreads);
    plan.threads_y = static_cast<uint32_t>(gy * kBlockThreads);
    plan.groups = static_cast<uint32_t>(groups);
    return Result<Qwen4PleWarpLaunch>::success(plan);
}

namespace {

// ---------------------------------------------------------------------------
// DSL helpers (recorded into the AST at compile time; pure 32-bit integer
// arithmetic so DXIL / SPIR-V / PTX are bit-identical -- no 64-bit div/mod).
// ---------------------------------------------------------------------------

// Full 64-bit product of two u32 as uint2(lo, hi); 16-bit limbs, wrapping-safe.
[[nodiscard]] auto ple_dsl_mul_u32_full(Expr<uint> a, Expr<uint> b) noexcept {
    const auto a0 = a & 0xFFFFu;
    const auto a1 = a >> 16u;
    const auto b0 = b & 0xFFFFu;
    const auto b1 = b >> 16u;
    const auto c0 = a0 * b0;
    const auto c1 = a0 * b1;
    const auto c2 = a1 * b0;
    const auto c3 = a1 * b1;
    const auto t = (c0 >> 16u) + (c1 & 0xFFFFu) + (c2 & 0xFFFFu);
    const auto lo = (c0 & 0xFFFFu) | (t << 16u);
    const auto hi = c3 + (c1 >> 16u) + (c2 >> 16u) + (t >> 16u);
    return make_uint2(lo, hi);
}

// (a.x:a.y) * (b.x:b.y) mod 2^64, limbs (lo, hi).
[[nodiscard]] auto ple_dsl_mul_u64_wrapping(Expr<uint2> a, Expr<uint2> b) noexcept {
    const auto ll = ple_dsl_mul_u32_full(a.x, b.x);
    const auto cross = a.x * b.y + a.y * b.x;// mod 2^32 by construction
    return make_uint2(ll.x, ll.y + cross);
}

// Exact IEEE FP16 -> FP32 (same integer construction as the host
// luisa::qwen::fp16_to_f32, including subnormal normalization and NaN payload
// preservation), so device and host agree bit-for-bit on every scale.
[[nodiscard]] auto ple_dsl_fp16_to_f32(Expr<uint> h) noexcept {
    const Var<uint> sign = (h & 0x8000u) << 16u;
    const Var<uint> exp = (h >> 10u) & 0x1Fu;
    const Var<uint> mant = h & 0x3FFu;
    Var<uint> out_bits = def(0u);
    $if (exp == 0u) {
        $if (mant == 0u) {
            out_bits = sign;// +/-0
        } $else {
            // Subnormal: value = mant * 2^-24; normalize into an FP32 normal
            // (identical integer construction to the host decoder).
            Var<uint> m = mant;
            Var<int> e = def(0);
            $while ((m & 0x400u) == 0u) {
                m = m << 1u;
                e = e - 1;
            };
            m = m & 0x3FFu;
            out_bits = sign | (cast<uint>(e + 113) << 23u) | (m << 13u);
        };
    } $elif (exp == 0x1Fu) {
        out_bits = sign | 0x7F800000u | (mant << 13u);// inf / NaN (payload kept)
    } $else {
        out_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    };
    return as<float>(out_bits);
}

// Byte / u16 loads at ABSOLUTE byte offsets inside a bindless uint32 shard.
// u16 offsets are always even for the four PLE row formats, so one aligned
// word read plus a shift is exact for every head_dim (including the 34/18-byte
// Q8_0 / IQ4_NL blocks of head_dim = 32 rows).
template<typename Buf>
[[nodiscard]] auto ple_dsl_read_u8(const Buf &buf, Expr<uint> byte_off) noexcept {
    const auto word = buf.read(byte_off >> 2u);
    return (word >> ((byte_off & 3u) * 8u)) & 0xFFu;
}
template<typename Buf>
[[nodiscard]] auto ple_dsl_read_u16(const Buf &buf, Expr<uint> byte_off) noexcept {
    const auto word = buf.read(byte_off >> 2u);
    return (word >> ((byte_off & 2u) * 8u)) & 0xFFFFu;
}

// kValuesIQ4NL[idx] as a signed int, LUT-free: four u32 constants hold the 16
// two's-complement bytes; two select levels pick the word, one shift the byte.
[[nodiscard]] auto ple_dsl_iq4nl_value(Expr<uint> idx) noexcept {
    constexpr uint32_t w0 = 0xBFAD9881u;// -127, -104, -83, -65
    constexpr uint32_t w1 = 0xF6EADDCFu;// -49, -35, -22, -10
    constexpr uint32_t w2 = 0x26190D01u;// 1, 13, 25, 38
    constexpr uint32_t w3 = 0x71594535u;// 53, 69, 89, 113
    const auto sel = idx >> 2u;
    const auto w = select(select(w0, w1, sel == 1u), select(w2, w3, sel == 3u),
                          (sel & 2u) != 0u);
    const auto byte = (w >> ((idx & 3u) * 8u)) & 0xFFu;
    return cast<int>(byte ^ 0x80u) - 128;
}

}// namespace

Qwen4PleNgramLookupKernel make_qwen4_ple_ngram_lookup_kernel() noexcept {
    return Qwen4PleNgramLookupKernel{
        [](BufferVar<uint32_t> triples, BufferVar<uint32_t> hash_params, BindlessVar shards,
           BufferVar<float> out_ple, UInt rows_per_shard, UInt row_bytes, UInt head_dim,
           UInt num_heads, UInt bigram_heads, UInt format_id, UInt token_count) noexcept {
            set_block_size(128u, 1u, 1u);
            set_name("qwen4_ple_ngram_lookup");
            // One 32-thread group per (token, head); pure lane arithmetic (no
            // warp collectives), so no warp-size pinning is needed.
            const UInt linear_thread = dispatch_y() * dispatch_size().x + dispatch_x();
            const UInt item = linear_thread / 32u;
            const UInt lane = dispatch_x() & 31u;
            $if (item < token_count * num_heads) {
                const UInt t = item / num_heads;
                const UInt h = item % num_heads;
                const UInt order = select(3u, 2u, h < bigram_heads);
                // mixed = XOR_{k < order} token_k * multiplier_k (mod 2^64).
                Var<uint> mlo = def(0u);
                Var<uint> mhi = def(0u);
                $for (k, 0u, order, 1u) {
                    const auto tlo = triples.read((t * 3u + k) * 2u + 0u);
                    const auto thi = triples.read((t * 3u + k) * 2u + 1u);
                    const auto mullo = hash_params.read(k * 2u + 0u);
                    const auto mulhi = hash_params.read(k * 2u + 1u);
                    const auto prod =
                        ple_dsl_mul_u64_wrapping(make_uint2(tlo, thi), make_uint2(mullo, mulhi));
                    mlo = mlo ^ prod.x;
                    mhi = mhi ^ prod.y;
                };
                const UInt prime = hash_params.read((3u + h) * 2u + 0u);// < 2^24
                const UInt off_lo = hash_params.read((3u + 16u + h) * 2u + 0u);
                // Signed-magnitude reduction: |s| mod p, negated when s < 0.
                const Bool is_neg = (mhi & 0x80000000u) != 0u;
                Var<uint> alo = mlo;
                Var<uint> ahi = mhi;
                $if (is_neg) {
                    alo = ~mlo + 1u;
                    ahi = ~mhi + select(0u, 1u, alo == 0u);
                };
                Var<uint> r = def(0u);
                $for (k, 0u, 4u, 1u) {
                    r = (r * 256u + ((ahi >> ((3u - k) * 8u)) & 0xFFu)) % prime;
                };
                $for (k, 0u, 4u, 1u) {
                    r = (r * 256u + ((alo >> ((3u - k) * 8u)) & 0xFFu)) % prime;
                };
                $if (is_neg & (r != 0u)) { r = prime - r; };
                const UInt row_id = off_lo + r;
                const UInt shard_id = row_id / rows_per_shard;
                const UInt local_row = row_id % rows_per_shard;
                const auto buf = shards.buffer<uint32_t>(shard_id);
                const UInt byte_base = local_row * row_bytes;
                const UInt out_base = t * (num_heads * head_dim) + h * head_dim;
                $for (d, lane, head_dim, 32u) {
                    Var<float> v = def(0.0f);
                    $if (format_id == 0u) {// BF16
                        const auto bits = ple_dsl_read_u16(buf, byte_base + d * 2u);
                        v = as<float>(bits << 16u);
                    } $elif (format_id == 1u) {// Q8_0
                        const UInt boff = byte_base + (d >> 5u) * 34u;
                        const auto dscale = ple_dsl_fp16_to_f32(ple_dsl_read_u16(buf, boff));
                        const auto code =
                            cast<int>(ple_dsl_read_u8(buf, boff + 2u + (d & 31u)) ^ 0x80u) - 128;
                        v = cast<float>(code) * dscale;
                    } $elif (format_id == 2u) {// Q5_1
                        const UInt boff = byte_base + (d >> 5u) * 24u;
                        const auto dscale = ple_dsl_fp16_to_f32(ple_dsl_read_u16(buf, boff));
                        const auto mscale = ple_dsl_fp16_to_f32(ple_dsl_read_u16(buf, boff + 2u));
                        const auto qh = buf.read((boff + 4u) >> 2u);// 4-byte aligned
                        const auto qb = ple_dsl_read_u8(buf, boff + 8u + (d & 15u));
                        const auto j = d & 31u;
                        const auto lo4 = select(qb & 0xFu, qb >> 4u, j >= 16u);
                        const auto code = lo4 | (((qh >> j) & 1u) << 4u);
                        v = cast<float>(code) * dscale + mscale;
                    } $else {// IQ4_NL
                        const UInt boff = byte_base + (d >> 5u) * 18u;
                        const auto dscale = ple_dsl_fp16_to_f32(ple_dsl_read_u16(buf, boff));
                        const auto qb = ple_dsl_read_u8(buf, boff + 2u + (d & 15u));
                        const auto j = d & 31u;
                        const auto idx = select(qb & 0xFu, qb >> 4u, j >= 16u);
                        v = cast<float>(ple_dsl_iq4nl_value(idx)) * dscale;
                    };
                    out_ple.write(out_base + d, v);
                };
            };
        }};
}

Qwen4PleKvNormGateKernel make_qwen4_ple_kv_norm_gate_kernel() noexcept {
    return Qwen4PleKvNormGateKernel{
        [](BufferVar<float> X, BufferVar<float> K, BufferVar<float> V, BufferVar<float> w_k,
           BufferVar<float> w_q, BufferVar<float> gv, UInt token_count, UInt streams,
           UInt hidden, Float eps, UInt one_plus_w) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_ple_kv_norm_gate");
            // One warp per (token, stream); block-uniform guards throughout.
            const UInt linear_thread = dispatch_y() * dispatch_size().x + dispatch_x();
            const UInt warp = linear_thread / 32u;
            const UInt lane = warp_lane_id();
            $if (warp < token_count * streams) {
                const UInt t = warp / streams;
                const UInt c = warp % streams;
                const UInt xc_base = t * (streams * hidden) + c * hidden;
                const UInt v_base = t * hidden;
                Var<float> sk = def(0.0f);
                Var<float> sx = def(0.0f);
                $for (i, lane, hidden, 32u) {
                    const auto kv = K.read(xc_base + i);
                    const auto xv = X.read(xc_base + i);
                    sk = sk + kv * kv;
                    sx = sx + xv * xv;
                };
                sk = warp_active_sum(sk);
                sx = warp_active_sum(sx);
                const auto rk = rsqrt(sk / cast<float>(hidden) + eps);
                const auto rx = rsqrt(sx / cast<float>(hidden) + eps);
                Var<float> dot = def(0.0f);
                $for (i, lane, hidden, 32u) {
                    Var<float> wke = w_k.read(i);
                    Var<float> wqe = w_q.read(i);
                    $if (one_plus_w != 0u) {
                        wke = wke + 1.0f;
                        wqe = wqe + 1.0f;
                    };
                    const auto nk = K.read(xc_base + i) * rk * wke;
                    const auto nq = X.read(xc_base + i) * rx * wqe;
                    dot = dot + nk * nq;
                };
                dot = warp_active_sum(dot);
                const auto d_c = dot / sqrt(cast<float>(hidden));
                const auto mag = sqrt(max(abs(d_c), 1.0e-6f));
                Var<float> g = def(0.0f);
                $if (d_c != 0.0f) { g = copysign(mag, d_c); };// sign(0) == 0
                const auto sig = 1.0f / (1.0f + exp(-g));
                $for (i, lane, hidden, 32u) {
                    gv.write(xc_base + i, sig * V.read(v_base + i));
                };
            };
        }};
}

Qwen4PleDilatedConvKernel make_qwen4_ple_dilated_conv4_silu_add_kernel() noexcept {
    return Qwen4PleDilatedConvKernel{
        [](BufferVar<float> gv, BufferVar<float> norm_conv_w, BufferVar<float> conv_w,
           BufferVar<float> history_in, BufferVar<float> X_inout, BufferVar<float> history_out,
           UInt token_count, UInt streams, UInt hidden, UInt kernel, UInt dilation, Float eps,
           UInt one_plus_w) noexcept {
            set_block_size(128u, 1u, 1u);
            set_warp_size(32u);
            set_name("qwen4_ple_dilated_conv4_silu_add");
            // One warp per (token, stream). The RMSNorm of every causally
            // reachable tap time is recomputed inside the warp (same lane
            // assignment and reduction order as the full prefill, so chunked
            // and full prefill agree bit-for-bit).
            Local<float> inv_rms{4u};
            const UInt linear_thread = dispatch_y() * dispatch_size().x + dispatch_x();
            const UInt warp = linear_thread / 32u;
            const UInt lane = warp_lane_id();
            $if (warp < token_count * streams) {
                const UInt t = warp / streams;
                const UInt c = warp % streams;
                const UInt ch_base = c * hidden;
                const UInt sw = streams * hidden;
                const UInt hist_len = (kernel - 1u) * dilation;
                // inv_rms[k] for tap k (time tau_k = t - (kernel-1-k)*dilation),
                // computed for every tau_k >= 0. tau is warp-uniform.
                $for (k, 0u, kernel, 1u) {
                    const Int tau = cast<int>(t) - cast<int>((kernel - 1u - k) * dilation);
                    $if (tau >= 0) {
                        const UInt base = cast<uint>(tau) * sw + ch_base;
                        Var<float> s = def(0.0f);
                        $for (i, lane, hidden, 32u) {
                            const auto v = gv.read(base + i);
                            s = s + v * v;
                        };
                        s = warp_active_sum(s);
                        inv_rms[k] = rsqrt(s / cast<float>(hidden) + eps);
                    };
                };
                $for (il, lane, hidden, 32u) {
                    const UInt ch = ch_base + il;
                    Var<float> wn = norm_conv_w.read(ch);
                    $if (one_plus_w != 0u) { wn = wn + 1.0f; };
                    // Depthwise causal conv over the normalized samples.
                    Var<float> conv = def(0.0f);
                    $for (k, 0u, kernel, 1u) {
                        const Int tau = cast<int>(t) - cast<int>((kernel - 1u - k) * dilation);
                        Var<float> sample = def(0.0f);
                        $if (tau >= 0) {
                            sample = gv.read(cast<uint>(tau) * sw + ch) * inv_rms[k] * wn;
                        } $else {
                            // history_in holds NORMALIZED samples; tau is in
                            // [-hist_len, -1] here, so the index is in range.
                            const UInt hidx = cast<uint>(cast<int>(hist_len) + tau);
                            sample = history_in.read(hidx * sw + ch);
                        };
                        conv = conv + conv_w.read(ch * kernel + k) * sample;
                    };
                    const auto gv_t = gv.read(t * sw + ch);
                    // SiLU(conv) = conv * sigmoid(conv).
                    const auto ple_out = gv_t + conv / (1.0f + exp(-conv));
                    const UInt xidx = t * sw + ch;
                    X_inout.write(xidx, X_inout.read(xidx) + ple_out);
                    // history_out[j] = the normalized sample at time T-hist_len+j.
                    const Int j = cast<int>(t) - (cast<int>(token_count) - cast<int>(hist_len));
                    $if ((j >= 0) & (j < cast<int>(hist_len))) {
                        history_out.write(cast<uint>(j) * sw + ch,
                                          gv_t * inv_rms[kernel - 1u] * wn);
                    };
                    // T < hist_len: the leading history_out entries shift over
                    // from history_in (handled once, by the t == 0 warps).
                    $if (t == 0u) {
                        $for (jj, 0u, hist_len, 1u) {
                            $if (cast<int>(jj) < cast<int>(hist_len) - cast<int>(token_count)) {
                                history_out.write(
                                    jj * sw + ch,
                                    history_in.read((jj + token_count) * sw + ch));
                            };
                        };
                    };
                };
            };
        }};
}

// ---------------------------------------------------------------------------
// C. FP64 CPU oracles of the downstream PLE block.
// ---------------------------------------------------------------------------
Status ref_qwen4_ple_kv_norm_gate(const Qwen4Geometry &g, float eps, Qwen4NormConvention conv,
                                  luisa::span<const float> X, luisa::span<const float> K,
                                  luisa::span<const float> V, luisa::span<const float> w_k,
                                  luisa::span<const float> w_q,
                                  luisa::span<float> gv_out) noexcept {
    const uint64_t C = g.hc_streams;
    const uint64_t H = g.hidden_size;
    const uint64_t sw = C * H;
    if (C == 0u || H == 0u || sw == 0u || X.size() % sw != 0u) {
        return Status::error(StatusCode::invalid_argument, "PLE gate shape mismatch", "X");
    }
    const uint64_t T = X.size() / sw;
    if (K.size() != X.size() || V.size() != T * H || w_k.size() != H || w_q.size() != H ||
        gv_out.size() != X.size()) {
        return Status::error(StatusCode::invalid_argument, "PLE gate shape mismatch", "shapes");
    }
    const bool one_plus = conv == Qwen4NormConvention::one_plus_w;
    const double inv_sqrt_h = 1.0 / std::sqrt(static_cast<double>(H));
    const double eps64 = static_cast<double>(eps);
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t c = 0u; c < C; ++c) {
            const uint64_t base = t * sw + c * H;
            double sk = 0.0, sx = 0.0;
            for (uint64_t i = 0u; i < H; ++i) {
                const double kv = K[base + i];
                const double xv = X[base + i];
                sk += kv * kv;
                sx += xv * xv;
            }
            const double rk = 1.0 / std::sqrt(sk / static_cast<double>(H) + eps64);
            const double rx = 1.0 / std::sqrt(sx / static_cast<double>(H) + eps64);
            double dot = 0.0;
            for (uint64_t i = 0u; i < H; ++i) {
                const double wke = one_plus ? 1.0 + w_k[i] : static_cast<double>(w_k[i]);
                const double wqe = one_plus ? 1.0 + w_q[i] : static_cast<double>(w_q[i]);
                dot += (K[base + i] * rk * wke) * (X[base + i] * rx * wqe);
            }
            const double d = dot * inv_sqrt_h;
            const double mag = std::sqrt(std::max(std::fabs(d), 1.0e-6));
            const double gg = d == 0.0 ? 0.0 : std::copysign(mag, d);
            const double sig = 1.0 / (1.0 + std::exp(-gg));
            for (uint64_t i = 0u; i < H; ++i) {
                gv_out[base + i] = static_cast<float>(sig * static_cast<double>(V[t * H + i]));
            }
        }
    }
    return Status::success();
}

Status ref_qwen4_ple_dilated_conv4_silu_add(const Qwen4Geometry &g, float eps,
                                            Qwen4NormConvention conv,
                                            luisa::span<const float> gv,
                                            luisa::span<const float> norm_conv_w,
                                            luisa::span<const float> conv_w,
                                            luisa::span<const float> history_in,
                                            luisa::span<float> X_inout,
                                            luisa::span<float> history_out) noexcept {
    const uint64_t C = g.hc_streams;
    const uint64_t H = g.hidden_size;
    const uint64_t K = g.ple_conv_kernel;
    const uint64_t D = g.ple_conv_dilation;
    const uint64_t sw = C * H;
    const uint64_t hist_len = (K - 1u) * D;
    if (C == 0u || H == 0u || K == 0u || D == 0u || sw == 0u || gv.size() % sw != 0u) {
        return Status::error(StatusCode::invalid_argument, "PLE conv shape mismatch", "gv");
    }
    const uint64_t T = gv.size() / sw;
    if (norm_conv_w.size() != sw || conv_w.size() != sw * K || history_in.size() != hist_len * sw ||
        history_out.size() != hist_len * sw || X_inout.size() != gv.size()) {
        return Status::error(StatusCode::invalid_argument, "PLE conv shape mismatch", "shapes");
    }
    const bool one_plus = conv == Qwen4NormConvention::one_plus_w;
    const double eps64 = static_cast<double>(eps);
    // Normalized samples as FLOAT (the exact values the device stores in its
    // FP32 history), so oracle-chunked == oracle-full bit-for-bit.
    luisa::vector<float> gn;
    luisa::vector_resize(gn, T * sw);
    luisa::vector<double> inv_rms;
    luisa::vector_resize(inv_rms, T * C);
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t c = 0u; c < C; ++c) {
            const uint64_t base = t * sw + c * H;
            double s = 0.0;
            for (uint64_t i = 0u; i < H; ++i) {
                const double v = gv[base + i];
                s += v * v;
            }
            inv_rms[t * C + c] = 1.0 / std::sqrt(s / static_cast<double>(H) + eps64);
        }
    }
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t c = 0u; c < C; ++c) {
            const uint64_t base = t * sw + c * H;
            for (uint64_t i = 0u; i < H; ++i) {
                const uint64_t ch = c * H + i;
                const double wn = one_plus ? 1.0 + norm_conv_w[ch]
                                           : static_cast<double>(norm_conv_w[ch]);
                gn[base + i] = static_cast<float>(gv[base + i] * inv_rms[t * C + c] * wn);
            }
        }
    }
    // Sample at time tau (negative -> history_in), channel ch, as float.
    const auto sample_at = [&](int64_t tau, uint64_t ch) noexcept -> float {
        if (tau >= 0) { return gn[static_cast<uint64_t>(tau) * sw + ch]; }
        return history_in[static_cast<uint64_t>(static_cast<int64_t>(hist_len) + tau) * sw + ch];
    };
    for (uint64_t t = 0u; t < T; ++t) {
        for (uint64_t ch = 0u; ch < sw; ++ch) {
            double conv_out = 0.0;
            for (uint64_t k = 0u; k < K; ++k) {
                const int64_t tau = static_cast<int64_t>(t) -
                                    static_cast<int64_t>((K - 1u - k) * D);
                conv_out += static_cast<double>(conv_w[ch * K + k]) *
                            static_cast<double>(sample_at(tau, ch));
            }
            const double gvt = gv[t * sw + ch];
            const double silu = conv_out / (1.0 + std::exp(-conv_out));
            X_inout[t * sw + ch] =
                static_cast<float>(static_cast<double>(X_inout[t * sw + ch]) + gvt + silu);
        }
    }
    for (uint64_t j = 0u; j < hist_len; ++j) {
        const int64_t src = static_cast<int64_t>(T) + static_cast<int64_t>(j) -
                            static_cast<int64_t>(hist_len);
        for (uint64_t ch = 0u; ch < sw; ++ch) {
            history_out[j * sw + ch] = sample_at(src, ch);
        }
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// D. Qwen4PleNgramProvider.
// ---------------------------------------------------------------------------
Result<Qwen4PleNgramProvider::Ptr> Qwen4PleNgramProvider::create_from_gguf(
    compute::Device &device, compute::Stream &stream, const GgufSplitSet &gguf,
    const Qwen4Model &model, const Qwen4NgramConfig &cfg,
    const Qwen4OptimizationCaps &opt_caps, uint32_t max_tokens_per_call) noexcept {
    const auto &g = model.geometry();
    const auto *info = gguf.ple_tensor();
    if (info == nullptr) {
        return Result<Ptr>::failure(StatusCode::not_found,
                                    "PLE table tensor is missing from the split set",
                                    luisa::string{kQwen4PleTensorName});
    }
    if (info->type != qwen4_ple_format_gguf_type(cfg.ple_format)) {
        return Result<Ptr>::failure(
            StatusCode::invalid_argument,
            "PLE tensor GGUF type does not match cfg.ple_format (no silent reformat)",
            luisa::string{info->name});
    }
    if (info->dims.size() != 2u || info->dims[0] != g.ple_head_dim ||
        info->dims[1] != g.ple_table_rows) {
        return Result<Ptr>::failure(StatusCode::invalid_argument,
                                    "PLE tensor dims do not match the geometry", info->name);
    }
    const uint64_t row_bytes = qwen4_ple_row_bytes(cfg.ple_format, g.ple_head_dim);
    uint64_t expect = 0u;
    if (row_bytes == 0u || !luisa::qwen::checked_mul(g.ple_table_rows, row_bytes, expect)) {
        return Result<Ptr>::failure(StatusCode::invalid_argument, "PLE table size overflow",
                                    "ple_table_rows");
    }
    if (info->data_size != expect) {
        return Result<Ptr>::failure(StatusCode::invalid_argument,
                                    "PLE tensor byte size does not match rows * row_bytes",
                                    info->name);
    }
    auto &reader = const_cast<luisa::qwen::GgufReader &>(gguf.ple_reader());
    luisa::span<const std::byte> bytes;
    luisa::vector<std::byte> owned;
    bool borrow = false;
    if (cfg.mode == Qwen4NgramMode::host_fiber && !cfg.host_preload_ram && reader.is_mapped()) {
        // Zero-copy path: keep the reader's read-only mmap (the split set must
        // outlive the provider; see the header note).
        bytes = reader.mapped_tensor_bytes(*info);
        if (bytes.size() != expect) {
            return Result<Ptr>::failure(StatusCode::io_error,
                                        "mapped PLE tensor span has the wrong size", info->name);
        }
        borrow = true;
    } else {
        luisa::vector_resize(owned, static_cast<size_t>(expect));
        if (auto s = reader.read_tensor_bytes(*info, owned); !s.ok()) {
            return Result<Ptr>::failure(std::move(s));
        }
        bytes = owned;
    }
    return _create(device, stream, g, model.hash_params(), cfg.ple_format, bytes, borrow, cfg,
                   opt_caps, max_tokens_per_call);
}

Result<Qwen4PleNgramProvider::Ptr> Qwen4PleNgramProvider::create_from_mock(
    compute::Device &device, compute::Stream &stream, const Qwen4MockCheckpoint &mock,
    const Qwen4NgramConfig &cfg, const Qwen4OptimizationCaps &opt_caps,
    uint32_t max_tokens_per_call) noexcept {
    if (cfg.ple_format != mock.ple_format) {
        return Result<Ptr>::failure(StatusCode::invalid_argument,
                                    "cfg.ple_format does not match the mock checkpoint encoding",
                                    luisa::string{qwen4_ple_format_name(mock.ple_format)});
    }
    const auto &g = mock.geometry;
    const uint64_t row_bytes = qwen4_ple_row_bytes(cfg.ple_format, g.ple_head_dim);
    uint64_t expect = 0u;
    if (row_bytes == 0u || !luisa::qwen::checked_mul(g.ple_table_rows, row_bytes, expect)) {
        return Result<Ptr>::failure(StatusCode::invalid_argument, "PLE table size overflow",
                                    "ple_table_rows");
    }
    if (mock.ple_table_bytes.size() != expect) {
        return Result<Ptr>::failure(StatusCode::invalid_argument,
                                    "mock PLE table byte size mismatch", "ple_table_bytes");
    }
    // Host mode always copies the mock bytes (the mock may die first); device
    // mode only reads them during the shard upload.
    const bool borrow = cfg.mode == Qwen4NgramMode::device_shader;
    return _create(device, stream, g, mock.hash_params, mock.ple_format, mock.ple_table_bytes,
                   borrow, cfg, opt_caps, max_tokens_per_call);
}

Result<Qwen4PleNgramProvider::Ptr> Qwen4PleNgramProvider::_create(
    compute::Device &device, compute::Stream &stream, const Qwen4Geometry &geometry,
    const Qwen4PleHashParams &params, Qwen4PleFormat fmt,
    luisa::span<const std::byte> table_bytes, bool borrow_table, const Qwen4NgramConfig &cfg,
    const Qwen4OptimizationCaps &opt_caps, uint32_t max_tokens_per_call) noexcept {
    if (auto s = geometry.validate(); !s.ok()) { return Result<Ptr>::failure(std::move(s)); }
    if (auto s = params.validate(geometry); !s.ok()) { return Result<Ptr>::failure(std::move(s)); }
    if (max_tokens_per_call == 0u) {
        return Result<Ptr>::failure(StatusCode::invalid_argument,
                                    "max_tokens_per_call must be positive", "max_tokens_per_call");
    }
    if (geometry.ple_num_heads() != 16u) {
        return Result<Ptr>::failure(StatusCode::invalid_argument,
                                    "the PLE hash contract fixes exactly 16 heads (8 bigram + 8 "
                                    "trigram)",
                                    "ple_num_heads");
    }
    if (geometry.ple_table_rows > UINT32_MAX) {
        return Result<Ptr>::failure(StatusCode::unsupported,
                                    "PLE table rows exceed the u32 row-id envelope",
                                    "ple_table_rows");
    }
    const uint64_t row_bytes = qwen4_ple_row_bytes(fmt, geometry.ple_head_dim);
    uint64_t table_total = 0u;
    if (row_bytes == 0u ||
        !luisa::qwen::checked_mul(geometry.ple_table_rows, row_bytes, table_total)) {
        return Result<Ptr>::failure(StatusCode::invalid_argument, "PLE table size overflow",
                                    "ple_table_rows");
    }
    if (table_bytes.size() != table_total) {
        return Result<Ptr>::failure(StatusCode::invalid_argument, "PLE table byte size mismatch",
                                    "table_bytes");
    }
    uint64_t staging_floats = 0u;
    if (!luisa::qwen::checked_mul(max_tokens_per_call,
                                  static_cast<uint64_t>(geometry.ple_embed_dim()),
                                  staging_floats)) {
        return Result<Ptr>::failure(StatusCode::invalid_argument, "PLE staging size overflow",
                                    "max_tokens_per_call");
    }

    auto p = Ptr{new (luisa::allocate_with_allocator<Qwen4PleNgramProvider>())
                     Qwen4PleNgramProvider{}};
    p->_geometry = geometry;
    p->_params = params;
    p->_mode = cfg.mode;
    p->_format = fmt;
    p->_caps = opt_caps;
    p->_head_dim = geometry.ple_head_dim;
    p->_num_heads = geometry.ple_num_heads();
    p->_bigram_heads = geometry.ple_bigram_heads;
    p->_ple_embed_dim = geometry.ple_embed_dim();
    p->_table_rows = geometry.ple_table_rows;
    p->_row_bytes = row_bytes;
    p->_max_tokens = max_tokens_per_call;
    p->_fiber_min_work_items = cfg.fiber_min_work_items;
    p->_host_async_overlap = cfg.host_async_overlap;
    p->_staging_floats = staging_floats;

    if (cfg.mode == Qwen4NgramMode::host_fiber) {
        if (borrow_table) {
            p->_table_view = table_bytes;
        } else {
            // Owned copy: one allocation, then a single bulk memcpy (the
            // destination is fully overwritten, so no zero fill is needed).
            luisa::vector_resize(p->_table_owned, table_bytes.size());
            std::memcpy(p->_table_owned.data(), table_bytes.data(), table_bytes.size());
            p->_table_view = p->_table_owned;
        }
        // Worker count: explicit or clamp(hw/2, 2, 8).
        uint32_t workers = cfg.worker_count;
        if (workers == 0u) {
            const auto hw = std::thread::hardware_concurrency();
            workers = std::clamp<uint32_t>(hw / 2u, 2u, 8u);
        }
        workers = std::max(workers, 1u);
        // Bind our own scheduler only when the creating thread has none (marl
        // allows exactly one bound scheduler per thread; an existing binding is
        // reused, see the header threading contract).
        if (marl::Scheduler::get() == nullptr) {
            p->_scheduler.emplace(workers);
        }
        p->_workers = luisa::fiber::worker_thread_count();
        // Persistent staging: pinned when the extension exists, else pageable.
        // write_combined is REQUIRED: on dx/vk the default option produces a
        // readback buffer, which is not a legal copy SOURCE (the H2D upload of
        // the gathered rows is exactly a CPU-write -> GPU-read upload buffer).
        if (auto ext = device.extension<compute::PinnedMemoryExt>()) {
            compute::PinnedMemoryOption pin_option{};
            pin_option.write_combined = true;
            p->_pinned_buf = ext->allocate_pinned_memory<float>(
                static_cast<size_t>(staging_floats), pin_option);
            if (p->_pinned_buf) {
                p->_pinned_ext = ext;
                p->_staging_ptr = static_cast<float *>(p->_pinned_buf.native_handle());
                p->_using_pinned = true;
            }
        }
        if (!p->_using_pinned) {
            luisa::vector_resize(p->_staging, static_cast<size_t>(staging_floats));
            p->_staging_ptr = p->_staging.data();
        }
        // Optional direct-mapped hot-row cache (Plan 06 Track F hook).
        if (opt_caps.host_hot_cache_rows > 0u) {
            p->_cache_partitions = p->_workers;
            p->_cache_per_partition =
                std::max<uint32_t>(1u, static_cast<uint32_t>(
                                           opt_caps.host_hot_cache_rows / p->_cache_partitions));
            const uint64_t slots =
                static_cast<uint64_t>(p->_cache_partitions) * p->_cache_per_partition;
            p->_cache_tags.assign(static_cast<size_t>(slots), UINT64_MAX);
            // Only the slots actually decoded are ever read (a tag equals a row
            // id exclusively after its row was written), so no zero fill.
            luisa::vector_resize(p->_cache_rows,
                                 static_cast<size_t>(slots) * p->_head_dim);
            p->_cache_hits_per_partition.assign(p->_cache_partitions, 0u);
        }
        return Result<Ptr>::success(std::move(p));
    }

    // ------------------------------------------------------------------
    // Device shader mode: fail-closed VRAM preflight BEFORE any allocation.
    // ------------------------------------------------------------------
    uint64_t budget = cfg.device_vram_budget_bytes;
    if (budget == 0u) {
        uint64_t total = 0u;
        if (query_u64(device, "total_memory", total) && total > 0u) {
            budget = total * 85u / 100u;
        }
    }
    if (budget > 0u && table_total > budget) {
        return Result<Ptr>::failure(
            StatusCode::out_of_memory,
            "PLE device table exceeds the VRAM budget; use --ngram-mode host (no silent "
            "fallback performed)",
            luisa::string{"table_bytes="} + std::to_string(table_total).c_str() +
                " budget=" + std::to_string(budget).c_str());
    }
    // Uniform row-aligned shards.
    const uint64_t rps64 =
        std::max<uint64_t>(1u, cfg.device_max_shard_bytes / row_bytes);
    const uint64_t rows = geometry.ple_table_rows;
    const uint64_t rows_per_shard = std::min<uint64_t>(rps64, rows);
    const uint64_t shard_count64 = (rows + rows_per_shard - 1u) / rows_per_shard;
    if (shard_count64 > 65536u) {
        return Result<Ptr>::failure(
            StatusCode::invalid_argument,
            "device_max_shard_bytes is too small: the shard count exceeds 65536; increase "
            "device_max_shard_bytes",
            "device_max_shard_bytes");
    }
    p->_rows_per_shard = static_cast<uint32_t>(rows_per_shard);
    // Upload every shard through ONE staging buffer: the buffer is reused for
    // the next shard only after the recorded copy has synchronized, so peak
    // staging host RAM is one shard instead of the whole table.
    luisa::vector<uint32_t> shard_staging;
    p->_shards.reserve(static_cast<size_t>(shard_count64));
    for (uint64_t s = 0u; s < shard_count64; ++s) {
        const uint64_t row0 = s * rows_per_shard;
        const uint64_t nrows = std::min<uint64_t>(rows_per_shard, rows - row0);
        const uint64_t bytes = nrows * row_bytes;
        const uint64_t words = (bytes + 3u) / 4u;
        luisa::vector_resize(shard_staging, static_cast<size_t>(words));
        if (bytes < words * 4u) {
            // Zero the tail padding of the final partial word BEFORE the memcpy,
            // which keeps the uploaded words bit-identical to a zero-filled
            // staging vector.
            shard_staging[static_cast<size_t>(words - 1u)] = 0u;
        }
        std::memcpy(shard_staging.data(), table_bytes.data() + row0 * row_bytes,
                    static_cast<size_t>(bytes));
        auto buf = device.create_buffer<uint32_t>(static_cast<size_t>(words));
        if (!buf) {
            return Result<Ptr>::failure(StatusCode::out_of_memory,
                                        "PLE shard buffer allocation failed", "shards");
        }
        stream << buf.copy_from(luisa::span<const uint32_t>{shard_staging})
               << compute::synchronize();
        p->_device_table_bytes += words * 4u;
        p->_shards.emplace_back(std::move(buf));
    }
    p->_bindless = device.create_bindless_array(static_cast<size_t>(shard_count64));
    for (uint32_t s = 0u; s < p->_shards.size(); ++s) {
        p->_bindless.emplace_on_update(s, p->_shards[s].view());
    }
    stream << p->_bindless.update() << compute::synchronize();
    // Hash params + triple staging + the lookup shader.
    uint32_t hp[kQwen4PleHashParamWords] = {};
    if (auto s = qwen4_ple_pack_hash_params(params,
                                            luisa::span<uint32_t>{hp, kQwen4PleHashParamWords});
        !s.ok()) {
        return Result<Ptr>::failure(std::move(s));
    }
    p->_hash_params_dev =
        device.create_buffer<uint32_t>(static_cast<size_t>(kQwen4PleHashParamWords));
    if (!p->_hash_params_dev) {
        return Result<Ptr>::failure(StatusCode::out_of_memory,
                                    "PLE hash-param buffer allocation failed", "hash_params");
    }
    stream << p->_hash_params_dev.copy_from(
                 luisa::span<const uint32_t>{hp, kQwen4PleHashParamWords})
           << compute::synchronize();
    p->_triples_dev = device.create_buffer<uint32_t>(
        static_cast<size_t>(max_tokens_per_call) * 6u);
    if (!p->_triples_dev) {
        return Result<Ptr>::failure(StatusCode::out_of_memory,
                                    "PLE triple buffer allocation failed", "triples");
    }
    luisa::vector_resize(p->_triple_pack, static_cast<size_t>(max_tokens_per_call) * 6u);
    p->_lookup_shader = device.compile(make_qwen4_ple_ngram_lookup_kernel());
    if (!p->_lookup_shader) {
        return Result<Ptr>::failure(StatusCode::internal_error,
                                    "PLE lookup shader compilation failed", "device_shader");
    }
    return Result<Ptr>::success(std::move(p));
}

Qwen4PleNgramProvider::~Qwen4PleNgramProvider() noexcept {
    if (_job.active) {
        _job.counter.wait();
        _job.active = false;
    }
    if (_upload_in_flight && _last_stream) {
        _last_stream.synchronize();
        _upload_in_flight = false;
    }
    // The owned scheduler (when engaged) unbinds on destruction; per the
    // header contract this runs on the creating thread.
}

uint64_t Qwen4PleNgramProvider::host_table_bytes() const noexcept {
    return _mode == Qwen4NgramMode::host_fiber ? _table_view.size() : 0u;
}

uint64_t Qwen4PleNgramProvider::pinned_staging_bytes() const noexcept {
    return _using_pinned ? _staging_floats * sizeof(float) : 0u;
}

Status Qwen4PleNgramProvider::_resolve_batch(luisa::span<const uint32_t> tokens,
                                             Qwen4PleTokenHistory history_in,
                                             Qwen4PleTokenHistory &history_out) noexcept {
    const auto t_begin = std::chrono::steady_clock::now();
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    luisa::vector_resize(_job.triples, 3u * T);
    qwen4_ple_resolve_triples(tokens, _params, history_in, _job.triples, history_out);
    if (_mode == Qwen4NgramMode::host_fiber) {
        const uint32_t N = T * _num_heads;
        luisa::vector_resize(_job.row_ids, N);
        for (uint32_t i = 0u; i < T; ++i) {
            const int64_t t0 = _job.triples[3u * i + 0u];
            const int64_t t1 = _job.triples[3u * i + 1u];
            const int64_t t2 = _job.triples[3u * i + 2u];
            for (uint32_t h = 0u; h < _num_heads; ++h) {
                const uint32_t order = h < _bigram_heads ? 2u : 3u;
                const uint64_t mixed = qwen4_ple_mix_hash(t0, t1, t2, order, _params.multipliers);
                _job.row_ids[i * _num_heads + h] =
                    qwen4_ple_row_id(mixed, _params.primes[h], _params.offsets[h]);
            }
        }
        for (const auto rid : _job.row_ids) {
            if (rid >= _table_rows) {
                return Status::error(StatusCode::internal_error,
                                     "PLE row id escapes the table (corrupt hash params)",
                                     "row_id");
            }
        }
        // Optional prefill dedup: sort item indices by row id and group the
        // destinations of every unique row.
        _job.dedup = _caps.enable_prefill_ngram_dedup && T >= 2u;
        _job.dedup_saved = 0u;
        _job.unique_rows.clear();
        _job.unique_begin.clear();
        _job.sorted_items.clear();
        if (_job.dedup) {
            luisa::vector_resize(_job.sorted_items, N);
            std::iota(_job.sorted_items.begin(), _job.sorted_items.end(), 0u);
            const auto &row_ids = _job.row_ids;
            std::sort(_job.sorted_items.begin(), _job.sorted_items.end(),
                      [&row_ids](uint32_t a, uint32_t b) noexcept {
                          if (row_ids[a] != row_ids[b]) { return row_ids[a] < row_ids[b]; }
                          return a < b;
                      });
            // unique_begin has exactly U+1 entries: the start offset of every
            // unique row's destination group, then N.
            for (uint32_t k = 0u; k < N; ++k) {
                const uint64_t rid = _job.row_ids[_job.sorted_items[k]];
                if (_job.unique_rows.empty() || _job.unique_rows.back() != rid) {
                    _job.unique_rows.push_back(rid);
                    _job.unique_begin.push_back(k);
                }
            }
            _job.unique_begin.push_back(N);
            _job.dedup_saved = N - static_cast<uint32_t>(_job.unique_rows.size());
            _job.work_items = static_cast<uint32_t>(_job.unique_rows.size());
        } else {
            _job.work_items = N;
        }
        // Hot-cache buckets: work item w joins bucket (row_id % partitions) so
        // each fiber job owns its cache partitions exclusively (lock-free and
        // deterministic).
        _job.bucket_items.clear();
        _job.bucket_begin.clear();
        if (_cache_partitions > 0u) {
            // Reused bucket scratch: sized once, then re-filled in place.
            auto &counts = _job.bucket_counts;
            luisa::vector_resize(counts, static_cast<size_t>(_cache_partitions));
            std::fill(counts.begin(), counts.end(), 0u);
            const auto item_row = [this](uint32_t item) noexcept -> uint64_t {
                return _job.dedup ? _job.unique_rows[item] : _job.row_ids[item];
            };
            for (uint32_t item = 0u; item < _job.work_items; ++item) {
                ++counts[static_cast<uint32_t>(item_row(item) % _cache_partitions)];
            }
            luisa::vector_resize(_job.bucket_begin,
                                 static_cast<size_t>(_cache_partitions) + 1u);
            _job.bucket_begin[0] = 0u;
            for (uint32_t b = 0u; b < _cache_partitions; ++b) {
                _job.bucket_begin[b + 1u] = _job.bucket_begin[b] + counts[b];
            }
            luisa::vector_resize(_job.bucket_items, _job.work_items);
            auto &cursor = _job.bucket_cursor;
            luisa::vector_resize(cursor, static_cast<size_t>(_cache_partitions));
            std::memcpy(cursor.data(), _job.bucket_begin.data(),
                        static_cast<size_t>(_cache_partitions) * sizeof(uint32_t));
            for (uint32_t item = 0u; item < _job.work_items; ++item) {
                const uint32_t b =
                    static_cast<uint32_t>(item_row(item) % _cache_partitions);
                _job.bucket_items[cursor[b]++] = item;
            }
        }
    }
    _job.token_count = T;
    _job.hash_ms = elapsed_ms(t_begin, std::chrono::steady_clock::now());
    return Status::success();
}

void Qwen4PleNgramProvider::_gather_item(uint32_t item) noexcept {
    const uint32_t hd = _head_dim;
    const uint32_t heads = _num_heads;
    float *staging = _staging_ptr;
    const auto dst_of = [&](uint32_t it) noexcept -> float * {
        return staging + static_cast<uint64_t>(it / heads) * _ple_embed_dim +
               static_cast<uint64_t>(it % heads) * hd;
    };
    const auto decode_into = [this](uint64_t rid, float *dst) noexcept {
        if (_cache_partitions == 0u) {
            // Direct decode (row bounds were validated in _resolve_batch).
            (void)qwen4_ple_dequantize_row(
                _format, _head_dim,
                _table_view.subspan(rid * _row_bytes, _row_bytes),
                luisa::span<float>{dst, _head_dim});
            return;
        }
        const uint32_t part = static_cast<uint32_t>(rid % _cache_partitions);
        const uint32_t slot =
            part * _cache_per_partition +
            static_cast<uint32_t>((rid / _cache_partitions) % _cache_per_partition);
        float *cached = _cache_rows.data() + static_cast<uint64_t>(slot) * _head_dim;
        if (_cache_tags[slot] == rid) {
            std::memcpy(dst, cached, _head_dim * sizeof(float));
            ++_cache_hits_per_partition[part];
            return;
        }
        (void)qwen4_ple_dequantize_row(
            _format, _head_dim, _table_view.subspan(rid * _row_bytes, _row_bytes),
            luisa::span<float>{cached, _head_dim});
        _cache_tags[slot] = rid;
        std::memcpy(dst, cached, _head_dim * sizeof(float));
    };
    if (_job.dedup) {
        const uint64_t rid = _job.unique_rows[item];
        const uint32_t b = _job.unique_begin[item];
        const uint32_t e = _job.unique_begin[item + 1u];
        float *dst0 = dst_of(_job.sorted_items[b]);
        decode_into(rid, dst0);
        for (uint32_t k = b + 1u; k < e; ++k) {
            std::memcpy(dst_of(_job.sorted_items[k]), dst0, hd * sizeof(float));
        }
    } else {
        decode_into(_job.row_ids[item], dst_of(item));
    }
}

void Qwen4PleNgramProvider::_gather_bucket(uint32_t bucket) noexcept {
    const uint32_t b = _job.bucket_begin[bucket];
    const uint32_t e = _job.bucket_begin[bucket + 1u];
    for (uint32_t k = b; k < e; ++k) { _gather_item(_job.bucket_items[k]); }
}

void Qwen4PleNgramProvider::_kickoff_gather() noexcept {
    _job.counter = luisa::fiber::counter{};
    for (auto &hits : _cache_hits_per_partition) { hits = 0u; }
    const uint32_t N = _job.work_items;
    const bool use_fiber = _host_async_overlap && N >= _fiber_min_work_items;
    _job.used_fiber = use_fiber;
    _job.kickoff = std::chrono::steady_clock::now();
    if (!use_fiber) {
        if (_cache_partitions > 0u) {
            for (uint32_t b = 0u; b < _cache_partitions; ++b) { _gather_bucket(b); }
        } else {
            for (uint32_t item = 0u; item < N; ++item) { _gather_item(item); }
        }
        return;
    }
    if (_cache_partitions > 0u) {
        luisa::fiber::async_parallel(_job.counter, _cache_partitions,
                                     [this](uint32_t b) noexcept { _gather_bucket(b); });
    } else {
        const uint32_t internal = std::max<uint32_t>(1u, N / _workers);
        luisa::fiber::async_parallel(_job.counter, N,
                                     [this](uint32_t item) noexcept { _gather_item(item); },
                                     internal);
    }
}

Status Qwen4PleNgramProvider::begin_lookup(luisa::span<const uint32_t> tokens,
                                           Qwen4PleTokenHistory history_in,
                                           Qwen4PleTokenHistory &history_out) noexcept {
    if (_job.active) {
        return Status::error(StatusCode::invalid_argument,
                             "begin_lookup called while a previous lookup is still pending",
                             "begin_lookup");
    }
    if (tokens.empty()) {
        return Status::error(StatusCode::invalid_argument, "empty token batch", "tokens");
    }
    if (tokens.size() > _max_tokens) {
        return Status::error(StatusCode::invalid_argument,
                             "token batch exceeds max_tokens_per_call", "tokens");
    }
    // Overwrite guard: the previous materialization borrowed the staging; make
    // sure its copy has completed before the gather overwrites it. Callers
    // must have submitted the recorded command list to that stream already.
    if (_upload_in_flight) {
        if (_last_stream) { _last_stream.synchronize(); }
        _upload_in_flight = false;
    }
    if (auto s = _resolve_batch(tokens, history_in, history_out); !s.ok()) { return s; }
    _job.active = true;
    if (_mode == Qwen4NgramMode::host_fiber) { _kickoff_gather(); }
    return Status::success();
}

Status Qwen4PleNgramProvider::finish_and_materialize(compute::Stream &stream,
                                                     compute::CommandList &cmdlist,
                                                     compute::BufferView<float> dst_ple,
                                                     LookupStats *stats) noexcept {
    if (!_job.active) {
        return Status::error(StatusCode::invalid_argument,
                             "finish_and_materialize without a pending begin_lookup",
                             "finish_and_materialize");
    }
    const uint32_t T = _job.token_count;
    const uint64_t n = static_cast<uint64_t>(T) * _ple_embed_dim;
    if (dst_ple.size() < n) {
        return Status::error(StatusCode::invalid_argument,
                             "dst_ple is smaller than tokens * ple_embed_dim", "dst_ple");
    }
    LookupStats st{};
    st.hash_ms = _job.hash_ms;
    std::chrono::steady_clock::time_point u0{};
    if (_mode == Qwen4NgramMode::host_fiber) {
        const auto w0 = std::chrono::steady_clock::now();
        _job.counter.wait();
        const auto w1 = std::chrono::steady_clock::now();
        st.wait_stall_ms = elapsed_ms(w0, w1);
        st.fiber_wall_ms = elapsed_ms(_job.kickoff, w1);
        u0 = w1;
        for (const auto hits : _cache_hits_per_partition) { st.cache_hits += hits; }
        st.dedup_saved_rows = _job.dedup_saved;
        st.rows_fetched = _job.work_items;
        st.workers_used = _job.used_fiber ? _workers : 1u;
        if (_using_pinned) {
            // Pure stream-ordered buffer copy: the pinned Buffer<float>'s
            // native_handle IS the host pointer the gather wrote into. Flush
            // the CPU writes first (a no-op on coherent backends; required for
            // non-coherent host-visible memory on vk).
            if (_pinned_ext != nullptr) {
                _pinned_ext->flush_range(_pinned_buf.handle(), 0u, n * sizeof(float));
            }
            cmdlist << dst_ple.subview(0u, n).copy_from(_pinned_buf.view(0u, n));
        } else {
            cmdlist << dst_ple.subview(0u, n).copy_from(
                luisa::span<const float>{_staging.data(), static_cast<size_t>(n)});
        }
        st.h2d_bytes = n * sizeof(float);
    } else {
        u0 = std::chrono::steady_clock::now();
        // Device mode: upload the resolved triples and dispatch the lookup.
        const uint32_t words = T * 6u;
        if (auto s = qwen4_ple_pack_triples(
                _job.triples,
                luisa::span<uint32_t>{_triple_pack.data(), static_cast<size_t>(words)});
            !s.ok()) {
            return s;
        }
        auto planned = qwen4_ple_plan_warp_dispatch(static_cast<uint64_t>(T) * _num_heads);
        if (!planned.ok()) { return std::move(planned.status); }
        cmdlist << _triples_dev.view(0u, words).copy_from(
            luisa::span<const uint32_t>{_triple_pack.data(), words});
        cmdlist << _lookup_shader(_triples_dev.view(0u, words), _hash_params_dev.view(),
                                  _bindless, dst_ple.subview(0u, n), _rows_per_shard,
                                  static_cast<uint32_t>(_row_bytes), _head_dim, _num_heads,
                                  _bigram_heads, static_cast<uint32_t>(_format), T)
                       .dispatch(planned.value->threads_x, planned.value->threads_y);
        st.h2d_bytes = static_cast<uint64_t>(words) * sizeof(uint32_t);
        st.rows_fetched = static_cast<uint64_t>(T) * _num_heads;
        st.workers_used = 0u;
    }
    st.upload_ms = elapsed_ms(u0, std::chrono::steady_clock::now());
    _job.active = false;
    _upload_in_flight = true;
    _last_stream = stream;
    if (stats != nullptr) { *stats = st; }
    return Status::success();
}

Status Qwen4PleNgramProvider::lookup_to_buffer(compute::Stream &stream,
                                               compute::BufferView<float> dst_ple,
                                               luisa::span<const uint32_t> tokens,
                                               Qwen4PleTokenHistory history_in,
                                               Qwen4PleTokenHistory &history_out,
                                               LookupStats *stats) noexcept {
    if (auto s = begin_lookup(tokens, history_in, history_out); !s.ok()) { return s; }
    compute::CommandList cmd{};
    if (auto s = finish_and_materialize(stream, cmd, dst_ple, stats); !s.ok()) {
        // Never leave a dangling pending job behind on an argument failure.
        _job.counter.wait();
        _job.active = false;
        return s;
    }
    stream << cmd.commit() << compute::synchronize();
    _upload_in_flight = false;
    return Status::success();
}

}// namespace luisa::qwen4
