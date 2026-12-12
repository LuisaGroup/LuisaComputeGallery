// Test for src/qwen/qwen4 (Plan 02): the dual-mode N-gram (PLE / Engram)
// subsystem. Host-only: the provider tests run on the CPU `fallback` backend
// (no GPU, no real checkpoint).
//
// Covers:
// - exact 64-bit hash edge cases (INT64_MIN, bit-63 set, negative tokens, 0,
//   vocab-1, primes < 2^24) against an independent unsigned-magnitude oracle;
// - 100,000 random triples proving qwen4_ple_row_id_limbs32 (the shader's
//   32-bit-limb algorithm) == qwen4_ple_row_id(qwen4_ple_mix_hash(...));
// - EOS / PAD predecessor-history reset semantics and chunked-vs-contiguous
//   2-token history equivalence;
// - row dequantization exactness across BF16 / Q8_0 / Q5_1 / IQ4_NL for
//   head_dim = 32 and head_dim = 128 against independent block decoders;
// - Qwen4PleNgramProvider host_fiber mode on the fallback device: oracle
//   parity in all four formats (head_dim 32 and 128), luisa::fiber
//   determinism across worker_count 1/2/4/8, hot-row cache parity, prefill
//   dedup parity, the inline/fiber threshold knob, GGUF mmap borrow, and
//   fail-closed argument handling;
// - device_shader mode fail-closed VRAM preflight (out_of_memory, never a
//   silent host fallback);
// - FP64 CPU oracles of the PLE gating + dilation-3 conv4 block: chunked vs
//   full-prefill exactness across 16 tokens (longer than the 9-sample
//   dilation-3 history) and an independent naive reimplementation;
// - PLE key/query RMS gammas: the real qwen4exp checkpoint carries one gamma
//   PER hyper-connection stream ([C*H] ple_norm_key/ple_norm_query) while the
//   legacy canonical manifest carried one shared [H] gamma. The gate must read
//   w_k[c*H + i] / w_q[c*H + i] for [C*H] weights, stay bit-identical for [H]
//   weights, and reject anything else -- pinned here against an independent
//   per-stream FP64 oracle.

#include "ut/ut.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include <luisa/core/stl/filesystem.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/qwen4/qwen4_ngram.h"
#include "inference/common/host_core.h"
#include "inference/common/gguf.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

// Deterministic xorshift64* RNG (identical data on every run).
struct Rng {
    uint64_t s{0x9E3779B97F4A7C15ull};
    uint64_t next64()
    {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    uint32_t next() { return static_cast<uint32_t>(next64() >> 32); }
    float u(float lo, float hi) { return lo + (hi - lo) * (float(next() >> 8) / 16777216.0f); }
    int64_t token(uint32_t vocab) { return static_cast<int64_t>(next() % vocab); }
};

luisa::string g_exe_path;

// The provider's host_fiber mode needs a Device handle for staging (pinned
// memory probe) and stream-ordered copies, so the provider sections run on the
// first usable backend (the math sections above are fully device-free). On a
// machine with no backend at all the provider sections report a skip instead
// of failing; the integration test covers them on dx / vk / cuda regardless.
struct ProbeDevice {
    compute::Context ctx;
    compute::Device dev;
    compute::Stream stream;
    luisa::string backend;
    ProbeDevice()
        : ctx{ g_exe_path }
    {
        const auto installed = ctx.installed_backends();
        for (const char* want : { "cuda", "dx", "vk", "fallback" })
        {
            bool found = false;
            for (const auto& name : installed)
            {
                if (name == want)
                {
                    found = true;
                    break;
                }
            }
            if (!found) { continue; }
            dev = ctx.create_device(want);
            if (dev)
            {
                backend = want;
                break;
            }
        }
        if (dev) { stream = dev.create_stream(); }
    }
    [[nodiscard]] bool ok() const noexcept { return static_cast<bool>(dev); }
};
using FallbackDevice = ProbeDevice;

[[nodiscard]] bool device_or_skip(const ProbeDevice& dc, const char* what)
{
    if (dc.ok()) { return true; }
    std::printf("[skip] %s: no compute backend available on this machine\n", what);
    return false;
}

// ---------------------------------------------------------------------------
// Independent hash oracle (unsigned-magnitude formulation; shares no code with
// the implementation's signed-% or limb paths).
// ---------------------------------------------------------------------------
uint64_t oracle_row_id(uint64_t mixed_bits, int64_t prime_h, uint64_t offset_h)
{
    const uint64_t p = static_cast<uint64_t>(prime_h);
    const bool neg = (mixed_bits >> 63u) != 0u;
    const uint64_t mag = neg ? (~mixed_bits + 1ull) : mixed_bits;
    const uint64_t r0 = mag % p;
    const uint64_t r = (neg && r0 != 0ull) ? p - r0 : r0;
    return offset_h + r;
}

uint64_t oracle_mix(int64_t t0, int64_t t1, int64_t t2, uint32_t order, const uint64_t mul[3])
{
    const uint64_t t[3] = {static_cast<uint64_t>(t0), static_cast<uint64_t>(t1),
                           static_cast<uint64_t>(t2)};
    uint64_t m = 0ull;
    for (uint32_t i = 0u; i < order && i < 3u; ++i)
    {
        m ^= t[i] * mul[i];
    }
    return m;
}

// ---------------------------------------------------------------------------
// Independent PLE row decoders (written straight from the GGML block layouts;
// they share only the fp16/bf16 bit codecs with the implementation).
// ---------------------------------------------------------------------------
void oracle_decode_row(Qwen4PleFormat fmt, uint32_t head_dim, const std::byte* src, float* dst)
{
    const uint32_t blocks = head_dim / 32u;
    switch (fmt)
    {
        case Qwen4PleFormat::bf16:
        for (uint32_t d = 0u; d < head_dim; ++d)
        {
                uint16_t b = 0u;
                std::memcpy(&b, src + 2u * d, 2u);
                dst[d] = bf16_to_f32(b);
            }
            return;
        case Qwen4PleFormat::q8_0:
        for (uint32_t b = 0u; b < blocks; ++b)
        {
                const std::byte *blk = src + b * 34u;
                uint16_t db = 0u;
                std::memcpy(&db, blk, 2u);
                const float d = fp16_to_f32(db);
            for (uint32_t j = 0u; j < 32u; ++j)
            {
                    const int code = static_cast<int>(static_cast<int8_t>(blk[2u + j]));
                    dst[b * 32u + j] = static_cast<float>(code) * d;
                }
            }
            return;
        case Qwen4PleFormat::q5_1:
        for (uint32_t b = 0u; b < blocks; ++b)
        {
                const std::byte *blk = src + b * 24u;
                uint16_t db = 0u, mb = 0u;
                uint32_t qh = 0u;
                std::memcpy(&db, blk + 0u, 2u);
                std::memcpy(&mb, blk + 2u, 2u);
                std::memcpy(&qh, blk + 4u, 4u);
                const float d = fp16_to_f32(db);
                const float m = fp16_to_f32(mb);
            for (uint32_t j = 0u; j < 16u; ++j)
            {
                    const uint32_t q = static_cast<uint8_t>(blk[8u + j]);
                    const uint32_t x0 = (q & 0xFu) | (((qh >> j) & 1u) << 4u);
                    const uint32_t x1 = (q >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
                    dst[b * 32u + j] = static_cast<float>(x0) * d + m;
                    dst[b * 32u + j + 16u] = static_cast<float>(x1) * d + m;
                }
            }
            return;
        case Qwen4PleFormat::iq4_nl:
        for (uint32_t b = 0u; b < blocks; ++b)
        {
                const std::byte *blk = src + b * 18u;
                uint16_t db = 0u;
                std::memcpy(&db, blk, 2u);
                const float d = fp16_to_f32(db);
            for (uint32_t j = 0u; j < 16u; ++j)
            {
                    const uint32_t q = static_cast<uint8_t>(blk[2u + j]);
                    dst[b * 32u + j] = d * static_cast<float>(kValuesIQ4NL[q & 0xFu]);
                    dst[b * 32u + j + 16u] = d * static_cast<float>(kValuesIQ4NL[q >> 4u]);
                }
            }
            return;
    }
}

// Encode one FP32 row into `fmt` bytes with the deterministic GGML-reference
// quantizers (head_dim % 32 == 0).
bool encode_row(Qwen4PleFormat fmt, luisa::span<const float> values, luisa::span<std::byte> out)
{
    const uint32_t head_dim = static_cast<uint32_t>(values.size());
    switch (fmt)
    {
        case Qwen4PleFormat::bf16:
        for (uint32_t d = 0u; d < head_dim; ++d)
        {
                const uint16_t b = f32_to_bf16(values[d]);
                std::memcpy(out.data() + 2u * d, &b, 2u);
            }
            return true;
        case Qwen4PleFormat::q8_0:
        for (uint32_t b = 0u; b < head_dim / 32u; ++b)
        {
            if (!quantize_q8_0_block(values.data() + b * 32u, out.data() + b * 34u).ok())
            {
                    return false;
                }
            }
            return true;
        case Qwen4PleFormat::q5_1:
        for (uint32_t b = 0u; b < head_dim / 32u; ++b)
        {
            if (!quantize_q5_1_block(values.data() + b * 32u, out.data() + b * 24u).ok())
            {
                    return false;
                }
            }
            return true;
        case Qwen4PleFormat::iq4_nl:
        for (uint32_t b = 0u; b < head_dim / 32u; ++b)
        {
            if (!quantize_iq4_nl_block(values.data() + b * 32u, out.data() + b * 18u).ok())
            {
                    return false;
                }
            }
            return true;
    }
    return false;
}

bool bit_equal(luisa::span<const float> a, luisa::span<const float> b)
{
    if (a.size() != b.size()) { return false; }
    for (size_t i = 0u; i < a.size(); ++i)
    {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) { return false; }
    }
    return true;
}

Qwen4Geometry ple_geometry_128()
{
    auto g = Qwen4Geometry::mock_small();
    g.ple_head_dim = 128u;
    return g;
}

Qwen4NgramConfig host_cfg(Qwen4PleFormat fmt, uint32_t workers)
{
    Qwen4NgramConfig cfg;
    cfg.mode = Qwen4NgramMode::host_fiber;
    cfg.ple_format = fmt;
    cfg.worker_count = workers;
    return cfg;
}

struct HostFixture {
    FallbackDevice dc;
    Qwen4Geometry g;
    Qwen4MockCheckpoint mock;
    explicit HostFixture(Qwen4PleFormat fmt, bool head128 = false)
        : g{ head128 ? ple_geometry_128() : Qwen4Geometry::mock_small() }
        , mock{ *Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, fmt).value }
    {
    }
};

luisa::vector<uint32_t> make_tokens(Rng& rng, uint32_t vocab, uint32_t n, bool with_eos_pad, int64_t eos, int64_t pad)
{
    luisa::vector<uint32_t> tokens(n);
    for (auto& t : tokens)
    {
        t = static_cast<uint32_t>(rng.token(vocab));
    }
    if (with_eos_pad && n >= 6u)
    {
        tokens[n / 3u] = static_cast<uint32_t>(eos);
        tokens[2u * n / 3u] = static_cast<uint32_t>(pad);
    }
    return tokens;
}

}// namespace

// ---------------------------------------------------------------------------
// 1. Hash edge cases.
// ---------------------------------------------------------------------------
void reg_hash_edge_cases()
{
    "hash_edge_cases"_test = [] {
        Qwen4Geometry g = Qwen4Geometry::mock_small();
        auto params = Qwen4PleHashParams::default_for_geometry(g);
        expect(params.validate(g).ok());

        const uint64_t edge_mixed[] = {
            0ull,
            1ull,
            0x8000000000000000ull,// INT64_MIN
            0x8000000000000001ull,
            0xFFFFFFFFFFFFFFFFull,// -1
            0x7FFFFFFFFFFFFFFFull,// INT64_MAX
            0x0000000080000000ull,// bit 31
            0x0000000100000000ull,// bit 32
            0xDEADBEEFCAFEBABEull,
        };
        for (const uint64_t m : edge_mixed)
        {
            for (uint32_t h = 0u; h < 16u; ++h)
            {
                const uint64_t want = oracle_row_id(m, params.primes[h], params.offsets[h]);
                expect(qwen4_ple_row_id(m, params.primes[h], params.offsets[h]) == want);
            }
        }
        // Every prime < 2^24, so even the tiny primes 2/3/5 must round-trip.
        for (const int64_t p : { int64_t{ 2 }, int64_t{ 3 }, int64_t{ 5 }, int64_t{ 16777213 } })
        {
            for (const uint64_t m : edge_mixed)
            {
                expect(qwen4_ple_row_id(m, p, 1000ull) == oracle_row_id(m, p, 1000ull));
            }
        }
        // mix_hash exactness on signed-extreme tokens.
        const int64_t tokens_edge[][3] = {
            {0, 0, 0},
            {std::numeric_limits<int64_t>::min(), 0, 0},
            {std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min(),
             std::numeric_limits<int64_t>::min()},
            {-1, -2, -3},
            {255, 254, 0},
            {std::numeric_limits<int64_t>::max(), -1, 1},
        };
        for (const auto& t : tokens_edge)
        {
            for (const uint32_t order : { 1u, 2u, 3u })
            {
                const uint64_t want = oracle_mix(t[0], t[1], t[2], order, params.multipliers);
                expect(qwen4_ple_mix_hash(t[0], t[1], t[2], order, params.multipliers) == want);
            }
        }
        // The initial history is the EOS sentinel pair.
        const auto init = qwen4_ple_initial_history(params);
        expect(init.prev2 == params.ple_eos_token_id);
        expect(init.prev1 == params.ple_eos_token_id);
    };
}

// ---------------------------------------------------------------------------
// 2. 100k random triples: 32-bit-limb shader math == int64 reference.
// ---------------------------------------------------------------------------
void reg_hash_limbs_parity()
{
    "hash_limbs32_parity_100k"_test = [] {
        Qwen4Geometry g = Qwen4Geometry::mock_small();
        auto params = Qwen4PleHashParams::default_for_geometry(g);
        Rng rng{0xC0FFEE123456789ull};
        uint64_t mismatches = 0u;
        for (uint32_t i = 0u; i < 100000u; ++i)
        {
            int64_t t[3];
            for (auto& v : t)
            {
                v = static_cast<int64_t>(rng.next64());
            }
            // Sprinkle the extreme cases through the random stream.
            if (i % 977u == 0u) { t[0] = std::numeric_limits<int64_t>::min(); }
            if (i % 1291u == 0u) { t[1] = -1; }
            if (i % 1597u == 0u) { t[2] = 0; }
            if (i % 2011u == 0u) { t[0] = static_cast<int64_t>(g.vocab_size) - 1; }
            if (i % 2551u == 0u) { t[1] = std::numeric_limits<int64_t>::max(); }
            const uint32_t order = (i % 2u == 0u) ? 2u : 3u;
            const uint32_t h = i % 16u;
            const uint64_t mixed = qwen4_ple_mix_hash(t[0], t[1], t[2], order, params.multipliers);
            const uint64_t want = qwen4_ple_row_id(mixed, params.primes[h], params.offsets[h]);
            const uint64_t got    = qwen4_ple_row_id_limbs32(t[0], t[1], t[2], order, params.multipliers, params.primes[h], params.offsets[h]);
            const uint64_t oracle = oracle_row_id(mixed, params.primes[h], params.offsets[h]);
            if (got != want || want != oracle) { ++mismatches; }
        }
        expect(mismatches == 0ull);
    };
}

// ---------------------------------------------------------------------------
// 3. EOS / PAD reset semantics + chunked history equivalence.
// ---------------------------------------------------------------------------
void reg_history_reset()
{
    "history_reset_semantics"_test = [] {
        Qwen4Geometry g = Qwen4Geometry::mock_small();
        auto params = Qwen4PleHashParams::default_for_geometry(g);
        const int64_t eos = params.ple_eos_token_id;
        const int64_t pad = params.ple_pad_token_id;
        // Hand-built sequence: a, b, EOS, c, d, PAD, e.
        luisa::vector<uint32_t> tokens = {10u, 20u, static_cast<uint32_t>(eos), 30u,
                                          40u, static_cast<uint32_t>(pad), 50u};
        luisa::vector<int64_t> triples(3u * tokens.size());
        Qwen4PleTokenHistory hout{};
        qwen4_ple_resolve_triples(tokens, params, qwen4_ple_initial_history(params), triples, hout);
        // Token 0: (a, eos, eos); token 1: (b, a, eos); token 2: (eos, b, a);
        // token 3: (c, eos, eos) [reset]; token 4: (d, c, eos);
        // token 5: (pad, d, c); token 6: (e, eos, eos) [reset].
        const int64_t want[][3] = {
            { 10, eos, eos },
            { 20, 10, eos },
            { eos, 20, 10 },
            { 30, eos, eos },
            { 40, 30, eos },
            { pad, 40, 30 },
            { 50, eos, eos },
        };
        for (size_t i = 0u; i < tokens.size(); ++i)
        {
            expect(triples[3u * i + 0u] == want[i][0]);
            expect(triples[3u * i + 1u] == want[i][1]);
            expect(triples[3u * i + 2u] == want[i][2]);
        }
        expect(hout.prev2 == eos);
        expect(hout.prev1 == 50);

        // Chunked at EVERY split point == contiguous (triples and final history).
        for (size_t split = 1u; split < tokens.size(); ++split)
        {
            luisa::vector<int64_t> t1(3u * split), t2(3u * (tokens.size() - split));
            Qwen4PleTokenHistory h1{}, h2{};
            qwen4_ple_resolve_triples(luisa::span<const uint32_t>{ tokens.data(), split }, params, qwen4_ple_initial_history(params), t1, h1);
            qwen4_ple_resolve_triples(
                luisa::span<const uint32_t>{tokens.data() + split, tokens.size() - split},
                params, h1, t2, h2
            );
            bool ok = h2.prev1 == hout.prev1 && h2.prev2 == hout.prev2;
            for (size_t i = 0u; i < split; ++i)
            {
                for (size_t k = 0u; k < 3u; ++k)
                {
                    ok = ok && t1[3u * i + k] == triples[3u * i + k];
            }
            }
            for (size_t i = 0u; i < tokens.size() - split; ++i)
            {
                for (size_t k = 0u; k < 3u; ++k)
                {
                    ok = ok && t2[3u * i + k] == triples[3u * (split + i) + k];
                }
            }
            expect(ok);
        }
    };
}

// ---------------------------------------------------------------------------
// 4. Row dequantization exactness (head_dim 32 and 128, all four formats).
// ---------------------------------------------------------------------------
void reg_dequant_rows()
{
    "dequant_row_exactness"_test = [] {
        Rng rng{0xB16B00B5ull};
        for (const uint32_t head_dim : { 32u, 128u })
        {
            for (const auto fmt : {Qwen4PleFormat::bf16, Qwen4PleFormat::q8_0,
                                    Qwen4PleFormat::q5_1, Qwen4PleFormat::iq4_nl })
            {
                const uint64_t rb = qwen4_ple_row_bytes(fmt, head_dim);
                // Hand-check the row-byte contract (the head_dim=32 catch:
                // Q8_0 = 34 B and IQ4_NL = 18 B are NOT 4-byte multiples).
                const uint64_t expect_rb =
                    head_dim == 32u ? (fmt == Qwen4PleFormat::bf16 ? 64u : fmt == Qwen4PleFormat::q8_0 ? 34u :
                                                                       fmt == Qwen4PleFormat::q5_1     ? 24u :
                                                                                                         18u) :
                                      (fmt == Qwen4PleFormat::bf16 ? 256u : fmt == Qwen4PleFormat::q8_0 ? 136u :
                                                                        fmt == Qwen4PleFormat::q5_1     ? 96u :
                                                                                                          72u);
                expect(rb == expect_rb);
                for (uint32_t trial = 0u; trial < 64u; ++trial)
                {
                    luisa::vector<float> values(head_dim);
                    for (auto& v : values)
                    {
                        v = rng.u(-3.0f, 3.0f);
                    }
                    luisa::vector<std::byte> bytes(static_cast<size_t>(rb));
                    expect(encode_row(fmt, values, bytes));
                    luisa::vector<float> got(head_dim), want(head_dim);
                    expect(qwen4_ple_dequantize_row(fmt, head_dim, bytes, got).ok());
                    oracle_decode_row(fmt, head_dim, bytes.data(), want.data());
                    expect(bit_equal(got, want));
                }
                // Fail-closed argument validation.
                luisa::vector<std::byte> bytes(static_cast<size_t>(rb));
                luisa::vector<float> row(head_dim);
                expect(!qwen4_ple_dequantize_row(fmt, head_dim + 1u, bytes, row).ok());
                expect(!qwen4_ple_dequantize_row(fmt, head_dim, bytes, luisa::span<float>{}).ok());
                expect(!qwen4_ple_dequantize_row(fmt, head_dim, luisa::span<const std::byte>{}, row)
                            .ok());
            }
        }
    };
}

// ---------------------------------------------------------------------------
// 5. Provider host_fiber mode on the fallback device.
// ---------------------------------------------------------------------------
void reg_provider_host_fiber()
{
    "provider_host_fiber_oracle_parity"_test = [] {
        for (const auto fmt : {Qwen4PleFormat::bf16, Qwen4PleFormat::q8_0,
                                Qwen4PleFormat::q5_1, Qwen4PleFormat::iq4_nl })
        {
            for (const bool head128 : { false, true })
            {
                HostFixture fx{fmt, head128};
                if (!device_or_skip(fx.dc, "provider_host_fiber_oracle_parity")) { return; }
                auto cfg = host_cfg(fmt, 0u);
                constexpr uint32_t kMaxTokens = 64u;
                auto created = Qwen4PleNgramProvider::create_from_mock(
                    fx.dc.dev, fx.dc.stream, fx.mock, cfg, Qwen4OptimizationCaps{}, kMaxTokens
                );
                expect(created.ok());
                if (!created.ok()) { continue; }
                auto provider = std::move(*created.value);
                expect(provider->host_table_bytes() == fx.mock.ple_table_bytes.size());
                expect(provider->mode() == Qwen4NgramMode::host_fiber);

                Rng rng{0xFEEDFACEull + static_cast<uint64_t>(fmt)};
                const auto     tokens = make_tokens(rng, fx.g.vocab_size, 37u, true, fx.mock.hash_params.ple_eos_token_id, fx.mock.hash_params.ple_pad_token_id);
                const uint32_t embed = fx.g.ple_embed_dim();

                // Oracle (single contiguous pass).
                luisa::vector<float> want(tokens.size() * embed);
                Qwen4PleTokenHistory oracle_h{};
                expect(ref_qwen4_ple_lookup(fx.g, fx.mock.hash_params, fmt, fx.mock.ple_table_bytes, tokens, qwen4_ple_initial_history(fx.mock.hash_params), oracle_h, want)
                           .ok());

                // Provider: one chunked call (13 tokens) + decode steps,
                // threading the 2-token history across calls.
                Qwen4PleTokenHistory h = qwen4_ple_initial_history(fx.mock.hash_params);
                luisa::vector<float> got(tokens.size() * embed);
                {
                    auto dst = fx.dc.dev.create_buffer<float>(13u * embed);
                    Qwen4PleTokenHistory h1{};
                    Qwen4PleNgramProvider::LookupStats stats{};
                    expect(provider
                               ->lookup_to_buffer(fx.dc.stream, dst.view(), luisa::span<const uint32_t>{ tokens.data(), 13u }, h, h1, &stats)
                               .ok());
                    h = h1;
                    expect(stats.rows_fetched == 13ull * 16ull);
                    expect(stats.hash_ms >= 0.0);
                    auto back = luisa::vector<float>(13u * embed);
                    fx.dc.stream << dst.view().copy_to(luisa::span{back})
                                 << compute::synchronize();
                    std::memcpy(got.data(), back.data(), back.size() * sizeof(float));
                }
                for (uint32_t i = 13u; i < tokens.size(); ++i)
                {
                    auto dst = fx.dc.dev.create_buffer<float>(embed);
                    Qwen4PleTokenHistory h1{};
                    expect(provider
                               ->lookup_to_buffer(fx.dc.stream, dst.view(), luisa::span<const uint32_t>{ tokens.data() + i, 1u }, h, h1)
                               .ok());
                    h = h1;
                    auto back = luisa::vector<float>(embed);
                    fx.dc.stream << dst.view().copy_to(luisa::span{back})
                                 << compute::synchronize();
                    std::memcpy(got.data() + i * embed, back.data(), embed * sizeof(float));
                }
                expect(bit_equal(got, want));
                expect(h.prev1 == oracle_h.prev1);
                expect(h.prev2 == oracle_h.prev2);
            }
        }
    };

    "provider_host_fiber_worker_determinism"_test = [] {
        HostFixture fx{Qwen4PleFormat::q5_1, true};
        if (!device_or_skip(fx.dc, "provider_host_fiber_worker_determinism")) { return; }
        Rng rng{0xDE7E12C0FFEEull};
        const auto tokens =
            make_tokens(rng, fx.g.vocab_size, 61u, true, fx.mock.hash_params.ple_eos_token_id, fx.mock.hash_params.ple_pad_token_id);
        const uint32_t embed = fx.g.ple_embed_dim();
        luisa::vector<float> reference(tokens.size() * embed);
        Qwen4PleTokenHistory h0{};
        expect(ref_qwen4_ple_lookup(fx.g, fx.mock.hash_params, fx.mock.ple_format, fx.mock.ple_table_bytes, tokens, qwen4_ple_initial_history(fx.mock.hash_params), h0, reference)
                   .ok());
        for (const uint32_t workers : { 1u, 2u, 4u, 8u })
        {
            auto cfg = host_cfg(fx.mock.ple_format, workers);
            cfg.fiber_min_work_items = 0u;// always take the fiber path
            auto created = Qwen4PleNgramProvider::create_from_mock(
                fx.dc.dev, fx.dc.stream, fx.mock, cfg, Qwen4OptimizationCaps{}, 64u
            );
            expect(created.ok());
            if (!created.ok()) { continue; }
            auto provider = std::move(*created.value);
            expect(provider->worker_count() == workers);
            auto dst = fx.dc.dev.create_buffer<float>(reference.size());
            Qwen4PleTokenHistory h{};
            Qwen4PleNgramProvider::LookupStats stats{};
            expect(provider
                       ->lookup_to_buffer(fx.dc.stream, dst.view(), tokens, qwen4_ple_initial_history(fx.mock.hash_params), h, &stats)
                       .ok());
            auto got = luisa::vector<float>(reference.size());
            fx.dc.stream << dst.view().copy_to(luisa::span{got}) << compute::synchronize();
            expect(bit_equal(got, reference));
            expect(stats.workers_used == workers);
        }
    };

    "provider_host_fiber_hot_cache_and_dedup"_test = [] {
        HostFixture fx{Qwen4PleFormat::iq4_nl, false};
        if (!device_or_skip(fx.dc, "provider_host_fiber_hot_cache_and_dedup")) { return; }
        const uint32_t embed = fx.g.ple_embed_dim();
        // 8-periodic tokens: only 8 distinct bigrams/trigrams exist, so the
        // dedup pass must elide most rows and the cache must stay hot.
        luisa::vector<uint32_t> tokens(48u);
        for (uint32_t i = 0u; i < tokens.size(); ++i)
        {
            tokens[i] = i % 8u;
        }
        tokens[20] = static_cast<uint32_t>(fx.mock.hash_params.ple_eos_token_id);
        luisa::vector<float> want(tokens.size() * embed);
        Qwen4PleTokenHistory h0{};
        expect(ref_qwen4_ple_lookup(fx.g, fx.mock.hash_params, fx.mock.ple_format, fx.mock.ple_table_bytes, tokens, qwen4_ple_initial_history(fx.mock.hash_params), h0, want)
                   .ok());

        const auto run_variant = [&](const Qwen4OptimizationCaps &caps,
                                     Qwen4PleNgramProvider::LookupStats *stats) {
            auto cfg = host_cfg(fx.mock.ple_format, 4u);
            auto created = Qwen4PleNgramProvider::create_from_mock(fx.dc.dev, fx.dc.stream, fx.mock, cfg, caps, 64u);
            expect(created.ok());
            auto provider = std::move(*created.value);
            auto dst = fx.dc.dev.create_buffer<float>(want.size());
            Qwen4PleTokenHistory h{};
            expect(provider
                       ->lookup_to_buffer(fx.dc.stream, dst.view(), tokens, qwen4_ple_initial_history(fx.mock.hash_params), h, stats)
                       .ok());
            auto got = luisa::vector<float>(want.size());
            fx.dc.stream << dst.view().copy_to(luisa::span{got}) << compute::synchronize();
            return got;
        };

        Qwen4PleNgramProvider::LookupStats plain_stats{};
        const auto plain = run_variant(Qwen4OptimizationCaps{}, &plain_stats);
        expect(bit_equal(plain, want));
        expect(plain_stats.dedup_saved_rows == 0ull);

        Qwen4OptimizationCaps dedup_caps{};
        dedup_caps.enable_prefill_ngram_dedup = true;
        Qwen4PleNgramProvider::LookupStats dedup_stats{};
        const auto dedup = run_variant(dedup_caps, &dedup_stats);
        expect(bit_equal(dedup, want));// dedup must not change any output value
        expect(dedup_stats.dedup_saved_rows > 0ull);
        expect(dedup_stats.rows_fetched + dedup_stats.dedup_saved_rows == static_cast<uint64_t>(tokens.size()) * 16ull);

        Qwen4OptimizationCaps cache_caps{};
        cache_caps.host_hot_cache_rows = 128u;
        Qwen4PleNgramProvider::LookupStats cache_stats{};
        const auto cached = run_variant(cache_caps, &cache_stats);
        expect(bit_equal(cached, want));// the hot-row cache must not change values

        // Second identical call through the SAME provider: the cache is hot.
        {
            auto cfg = host_cfg(fx.mock.ple_format, 4u);
            auto created = Qwen4PleNgramProvider::create_from_mock(fx.dc.dev, fx.dc.stream, fx.mock, cfg, cache_caps, 64u);
            expect(created.ok());
            auto provider = std::move(*created.value);
            auto dst = fx.dc.dev.create_buffer<float>(want.size());
            Qwen4PleTokenHistory h{};
            expect(provider
                       ->lookup_to_buffer(fx.dc.stream, dst.view(), tokens, qwen4_ple_initial_history(fx.mock.hash_params), h)
                       .ok());
            Qwen4PleTokenHistory h2{};
            Qwen4PleNgramProvider::LookupStats stats2{};
            expect(provider
                       ->lookup_to_buffer(fx.dc.stream, dst.view(), tokens, qwen4_ple_initial_history(fx.mock.hash_params), h2, &stats2)
                       .ok());
            expect(stats2.cache_hits > 0ull);
            auto got = luisa::vector<float>(want.size());
            fx.dc.stream << dst.view().copy_to(luisa::span{got}) << compute::synchronize();
            expect(bit_equal(got, want));
        }

        Qwen4OptimizationCaps both_caps{};
        both_caps.host_hot_cache_rows = 128u;
        both_caps.enable_prefill_ngram_dedup = true;
        const auto both = run_variant(both_caps, nullptr);
        expect(bit_equal(both, want));// dedup + cache combined
    };

    "provider_host_fiber_inline_threshold_and_preload"_test = [] {
        HostFixture fx{Qwen4PleFormat::q8_0, false};
        if (!device_or_skip(fx.dc, "provider_host_fiber_inline_threshold_and_preload")) { return; }
        const uint32_t embed = fx.g.ple_embed_dim();
        Rng rng{0x1119Eull};
        const auto tokens = make_tokens(rng, fx.g.vocab_size, 9u, false, 0, 0);
        luisa::vector<float> want(tokens.size() * embed);
        Qwen4PleTokenHistory h0{};
        expect(ref_qwen4_ple_lookup(fx.g, fx.mock.hash_params, fx.mock.ple_format, fx.mock.ple_table_bytes, tokens, qwen4_ple_initial_history(fx.mock.hash_params), h0, want)
                   .ok());
        const auto run = [&](uint32_t min_items, bool async_overlap, bool preload,
                             Qwen4PleNgramProvider::LookupStats *stats) {
            auto cfg = host_cfg(fx.mock.ple_format, 2u);
            cfg.fiber_min_work_items = min_items;
            cfg.host_async_overlap = async_overlap;
            cfg.host_preload_ram = preload;
            auto created             = Qwen4PleNgramProvider::create_from_mock(fx.dc.dev, fx.dc.stream, fx.mock, cfg, Qwen4OptimizationCaps{}, 64u);
            expect(created.ok());
            auto provider = std::move(*created.value);
            auto dst = fx.dc.dev.create_buffer<float>(want.size());
            Qwen4PleTokenHistory h{};
            expect(provider
                       ->lookup_to_buffer(fx.dc.stream, dst.view(), tokens, qwen4_ple_initial_history(fx.mock.hash_params), h, stats)
                       .ok());
            auto got = luisa::vector<float>(want.size());
            fx.dc.stream << dst.view().copy_to(luisa::span{got}) << compute::synchronize();
            return got;
        };
        // Inline path (threshold above the work count) == fiber path.
        Qwen4PleNgramProvider::LookupStats inline_stats{};
        expect(bit_equal(run(1000000u, true, false, &inline_stats), want));
        expect(inline_stats.workers_used == 1u);
        Qwen4PleNgramProvider::LookupStats fiber_stats{};
        expect(bit_equal(run(0u, true, false, &fiber_stats), want));
        expect(fiber_stats.workers_used >= 1u);
        // Overlap disabled (fully synchronous begin) == same values.
        Qwen4PleNgramProvider::LookupStats sync_stats{};
        expect(bit_equal(run(0u, false, false, &sync_stats), want));
        expect(sync_stats.workers_used == 1u);
        // Owned-RAM table == borrowed table.
        expect(bit_equal(run(0u, true, true, nullptr), want));
    };

    "provider_fail_closed_arguments"_test = [] {
        HostFixture fx{Qwen4PleFormat::bf16, false};
        if (!device_or_skip(fx.dc, "provider_fail_closed_arguments")) { return; }
        // Format mismatch is rejected (no silent reformat).
        {
            auto cfg = host_cfg(Qwen4PleFormat::q8_0, 1u);
            auto created = Qwen4PleNgramProvider::create_from_mock(
                fx.dc.dev, fx.dc.stream, fx.mock, cfg, Qwen4OptimizationCaps{}, 8u
            );
            expect(!created.ok());
            expect(created.status.code == StatusCode::invalid_argument);
        }
        auto cfg = host_cfg(fx.mock.ple_format, 1u);
        auto created = Qwen4PleNgramProvider::create_from_mock(
            fx.dc.dev, fx.dc.stream, fx.mock, cfg, Qwen4OptimizationCaps{}, 8u
        );
        expect(created.ok());
        if (!created.ok()) { return; }
        auto provider = std::move(*created.value);
        auto dst = fx.dc.dev.create_buffer<float>(8u * fx.g.ple_embed_dim());
        Qwen4PleTokenHistory h{};
        // Empty batch.
        expect(!provider
                    ->begin_lookup(luisa::span<const uint32_t>{}, qwen4_ple_initial_history(fx.mock.hash_params), h)
                    .ok());
        // Oversize batch.
        luisa::vector<uint32_t> too_many(9u, 1u);
        expect(!provider
                    ->begin_lookup(too_many, qwen4_ple_initial_history(fx.mock.hash_params), h)
                    .ok());
        // finish without begin.
        compute::CommandList cmd{};
        expect(!provider->finish_and_materialize(fx.dc.stream, cmd, dst.view()).ok());
        // begin twice without finish.
        const uint32_t one[1] = {3u};
        expect(provider
                   ->begin_lookup(luisa::span<const uint32_t>{ one, 1u }, qwen4_ple_initial_history(fx.mock.hash_params), h)
                   .ok());
        expect(!provider
                    ->begin_lookup(luisa::span<const uint32_t>{ one, 1u }, qwen4_ple_initial_history(fx.mock.hash_params), h)
                    .ok());
        // dst too small (the pending job survives an argument failure).
        auto small = fx.dc.dev.create_buffer<float>(4u);
        expect(!provider->finish_and_materialize(fx.dc.stream, cmd, small.view()).ok());
        // Drain the pending job so the provider destructs cleanly.
        auto ok_dst = fx.dc.dev.create_buffer<float>(fx.g.ple_embed_dim());
        expect(provider->finish_and_materialize(fx.dc.stream, cmd, ok_dst.view()).ok());
        fx.dc.stream << cmd.commit() << compute::synchronize();
    };

    "provider_device_mode_vram_preflight"_test = [] {
        HostFixture fx{Qwen4PleFormat::q8_0, false};
        if (!device_or_skip(fx.dc, "provider_device_mode_vram_preflight")) { return; }
        const uint64_t table_bytes = fx.mock.ple_table_bytes.size();
        // A budget one byte below the table must fail closed with
        // out_of_memory -- never a silent host-mode fallback.
        auto cfg = host_cfg(fx.mock.ple_format, 1u);
        cfg.mode = Qwen4NgramMode::device_shader;
        cfg.device_vram_budget_bytes = table_bytes - 1u;
        auto created = Qwen4PleNgramProvider::create_from_mock(
            fx.dc.dev, fx.dc.stream, fx.mock, cfg, Qwen4OptimizationCaps{}, 16u
        );
        expect(!created.ok());
        expect(created.status.code == StatusCode::out_of_memory);
        expect(created.status.message.find("--ngram-mode host") != luisa::string::npos);
        // A sufficient explicit budget passes the preflight.
        cfg.device_vram_budget_bytes = table_bytes;
        auto ok                      = Qwen4PleNgramProvider::create_from_mock(fx.dc.dev, fx.dc.stream, fx.mock, cfg, Qwen4OptimizationCaps{}, 16u);
        expect(ok.ok());
    };
}

// ---------------------------------------------------------------------------
// 6. Provider via a real GGUF split set (mmap borrow path).
// ---------------------------------------------------------------------------
void reg_provider_gguf()
{
    "provider_host_fiber_from_gguf"_test = [] {
        luisa::filesystem::path dir =
            luisa::filesystem::temp_directory_path() /
            ("lcqwen4_ngram_gguf_" + std::to_string(reinterpret_cast<uintptr_t>(&dir)));
        luisa::filesystem::create_directories(dir);
        struct Cleanup {
            luisa::filesystem::path p;
            ~Cleanup()
            {
                std::error_code ec;
                luisa::filesystem::remove_all(p, ec);
            }
        } cleanup{dir};

        auto mock = Qwen4MockCheckpoint::generate(Qwen4Geometry::mock_small(), 0xABCDEFull, Qwen4PleFormat::q5_1);
        expect(mock.ok());
        if (!mock.ok()) { return; }
        luisa::filesystem::path split1, split2;
        expect(mock.value->write_gguf_split(dir, "model", &split1, &split2).ok());
        auto gguf = GgufSplitSet::open(split1);
        expect(gguf.ok());
        if (!gguf.ok()) { return; }
        auto model = Qwen4Model::load(*gguf.value, false);
        expect(model.ok());
        if (!model.ok()) { return; }

        FallbackDevice dc;
        if (!device_or_skip(dc, "provider_host_fiber_from_gguf")) { return; }
        auto cfg = host_cfg(Qwen4PleFormat::q5_1, 2u);
        auto created = Qwen4PleNgramProvider::create_from_gguf(
            dc.dev, dc.stream, *gguf.value, *model.value, cfg, Qwen4OptimizationCaps{}, 32u
        );
        expect(created.ok());
        if (!created.ok()) { return; }
        auto provider = std::move(*created.value);
        expect(provider->host_table_bytes() == mock.value->ple_table_bytes.size());

        const auto &g = model.value->geometry();
        Rng rng{0x6666011ull};
        const auto           tokens = make_tokens(rng, g.vocab_size, 21u, true, model.value->hash_params().ple_eos_token_id, model.value->hash_params().ple_pad_token_id);
        const uint32_t embed = g.ple_embed_dim();
        luisa::vector<float> want(tokens.size() * embed);
        Qwen4PleTokenHistory h0{};
        expect(ref_qwen4_ple_lookup(g, model.value->hash_params(), Qwen4PleFormat::q5_1, mock.value->ple_table_bytes, tokens, qwen4_ple_initial_history(model.value->hash_params()), h0, want)
                   .ok());
        auto dst = dc.dev.create_buffer<float>(want.size());
        Qwen4PleTokenHistory h{};
        expect(provider
                   ->lookup_to_buffer(dc.stream, dst.view(), tokens, qwen4_ple_initial_history(model.value->hash_params()), h)
                   .ok());
        auto got = luisa::vector<float>(want.size());
        dc.stream << dst.view().copy_to(luisa::span{got}) << compute::synchronize();
        expect(bit_equal(got, want));

        // host_preload_ram = true forces the owned-copy read path through GGUF.
        auto cfg2 = host_cfg(Qwen4PleFormat::q5_1, 2u);
        cfg2.host_preload_ram = true;
        auto created2 = Qwen4PleNgramProvider::create_from_gguf(
            dc.dev, dc.stream, *gguf.value, *model.value, cfg2, Qwen4OptimizationCaps{}, 32u
        );
        expect(created2.ok());
        if (created2.ok())
        {
            auto provider2 = std::move(*created2.value);
            auto dst2 = dc.dev.create_buffer<float>(want.size());
            Qwen4PleTokenHistory h2{};
            expect(provider2
                       ->lookup_to_buffer(dc.stream, dst2.view(), tokens, qwen4_ple_initial_history(model.value->hash_params()), h2)
                       .ok());
            auto got2 = luisa::vector<float>(want.size());
            dc.stream << dst2.view().copy_to(luisa::span{got2}) << compute::synchronize();
            expect(bit_equal(got2, want));
        }
    };
}

// ---------------------------------------------------------------------------
// 7. FP64 CPU oracles: PLE gating + dilation-3 conv4 (chunked == full).
// ---------------------------------------------------------------------------
namespace
{

// Independent naive reimplementation of the whole PLE block (FP64), written
// directly from Plan 02 section 1.3 with an explicit combined history window.
void naive_ple_block(const Qwen4Geometry& g, float eps, Qwen4NormConvention conv, luisa::span<const float> X, luisa::span<const float> K, luisa::span<const float> V, luisa::span<const float> w_k, luisa::span<const float> w_q, luisa::span<const float> norm_conv_w, luisa::span<const float> conv_w, luisa::span<const float> history_in, luisa::span<float> X_out, luisa::span<float> gv_out, luisa::span<float> history_out)
{
    const uint64_t C = g.hc_streams, H = g.hidden_size;
    const uint64_t Kk = g.ple_conv_kernel, D = g.ple_conv_dilation;
    const uint64_t sw = C * H;
    const uint64_t hist_len = (Kk - 1u) * D;
    const uint64_t T = X.size() / sw;
    const bool one_plus = conv == Qwen4NormConvention::one_plus_w;
    for (uint64_t t = 0u; t < T; ++t)
    {
        for (uint64_t c = 0u; c < C; ++c)
        {
            double sk = 0.0, sx = 0.0;
            for (uint64_t i = 0u; i < H; ++i)
            {
                const double kv = K[t * sw + c * H + i];
                const double xv = X[t * sw + c * H + i];
                sk += kv * kv;
                sx += xv * xv;
            }
            const double rk = 1.0 / std::sqrt(sk / double(H) + double(eps));
            const double rx = 1.0 / std::sqrt(sx / double(H) + double(eps));
            double dot = 0.0;
            for (uint64_t i = 0u; i < H; ++i)
            {
                const double wke = one_plus ? 1.0 + w_k[i] : double(w_k[i]);
                const double wqe = one_plus ? 1.0 + w_q[i] : double(w_q[i]);
                dot += (K[t * sw + c * H + i] * rk * wke) * (X[t * sw + c * H + i] * rx * wqe);
            }
            const double d = dot / std::sqrt(double(H));
            const double mag = std::sqrt(std::max(std::fabs(d), 1.0e-6));
            const double gg = d == 0.0 ? 0.0 : std::copysign(mag, d);
            const double sig = 1.0 / (1.0 + std::exp(-gg));
            for (uint64_t i = 0u; i < H; ++i)
            {
                gv_out[t * sw + c * H + i] = float(sig * double(V[t * H + i]));
            }
        }
    }
    // gv RMSNorm per branch (double), stored as float (device history parity).
    luisa::vector<float> gn(T * sw);
    for (uint64_t t = 0u; t < T; ++t)
    {
        for (uint64_t c = 0u; c < C; ++c)
        {
            double s = 0.0;
            for (uint64_t i = 0u; i < H; ++i)
            {
                const double v = gv_out[t * sw + c * H + i];
                s += v * v;
            }
            const double inv = 1.0 / std::sqrt(s / double(H) + double(eps));
            for (uint64_t i = 0u; i < H; ++i)
            {
                const uint64_t ch = c * H + i;
                const double wn = one_plus ? 1.0 + norm_conv_w[ch] : double(norm_conv_w[ch]);
                gn[t * sw + ch] = float(double(gv_out[t * sw + ch]) * inv * wn);
            }
        }
    }
    // Explicit combined window [hist_len + T, sw].
    luisa::vector<float> window((hist_len + T) * sw);
    std::memcpy(window.data(), history_in.data(), hist_len * sw * sizeof(float));
    std::memcpy(window.data() + hist_len * sw, gn.data(), T * sw * sizeof(float));
    for (uint64_t t = 0u; t < T; ++t)
    {
        for (uint64_t ch = 0u; ch < sw; ++ch)
        {
            double conv_out = 0.0;
            for (uint64_t k = 0u; k < Kk; ++k)
            {
                const uint64_t pos = hist_len + t - (Kk - 1u - k) * D;
                conv_out += double(conv_w[ch * Kk + k]) * double(window[pos * sw + ch]);
            }
            const double gvt = gv_out[t * sw + ch];
            const double silu = conv_out / (1.0 + std::exp(-conv_out));
            X_out[t * sw + ch] = float(double(X[t * sw + ch]) + gvt + silu);
        }
    }
    std::memcpy(history_out.data(), window.data() + T * sw, hist_len * sw * sizeof(float));
}

}// namespace

void reg_ple_block_oracles()
{
    "ple_block_oracles_chunked_vs_full"_test = [] {
        const auto g = Qwen4Geometry::mock_small();
        const uint64_t C = g.hc_streams, H = g.hidden_size;
        const uint64_t sw = C * H;
        const uint64_t hist_len = (g.ple_conv_kernel - 1u) * g.ple_conv_dilation;// 9
        constexpr uint32_t T = 16u;
        constexpr float eps = 1.0e-6f;
        Rng rng{0x91EB10C5ull};
        luisa::vector<float> X(T * sw), K(T * sw), V(T * H), w_k(H), w_q(H), norm_w(sw),
            conv_w(sw * g.ple_conv_kernel), hist_in(hist_len * sw);
        for (auto& v : X)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : K)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : V)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : w_k)
        {
            v = rng.u(-0.1f, 0.1f);
        }
        for (auto& v : w_q)
        {
            v = rng.u(-0.1f, 0.1f);
        }
        for (auto& v : norm_w)
        {
            v = rng.u(-0.1f, 0.1f);
        }
        for (auto& v : conv_w)
        {
            v = rng.u(-0.5f, 0.5f);
        }
        for (auto& v : hist_in)
        {
            v = rng.u(-1.0f, 1.0f);
        }

        // Full prefill through the shipped oracles.
        luisa::vector<float> gv_full(T * sw), X_full(T * sw), hist_full(hist_len * sw);
        std::memcpy(X_full.data(), X.data(), X.size() * sizeof(float));
        expect(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::one_plus_w, X, K, V, w_k, w_q, gv_full)
                   .ok());
        expect(ref_qwen4_ple_dilated_conv4_silu_add(g, eps, Qwen4NormConvention::one_plus_w, gv_full, norm_w, conv_w, hist_in, X_full, hist_full)
                   .ok());

        // Independent naive reimplementation agrees within FP64 rounding.
        luisa::vector<float> gv_naive(T * sw), X_naive(T * sw), hist_naive(hist_len * sw);
        naive_ple_block(g, eps, Qwen4NormConvention::one_plus_w, X, K, V, w_k, w_q, norm_w, conv_w, hist_in, X_naive, gv_naive, hist_naive);
        const auto close = [](luisa::span<const float> a, luisa::span<const float> b) {
            if (a.size() != b.size()) { return false; }
            for (size_t i = 0u; i < a.size(); ++i)
            {
                if (std::fabs(a[i] - b[i]) > 1e-5f + 1e-5f * std::fabs(b[i])) { return false; }
            }
            return true;
        };
        expect(close(gv_full, gv_naive));
        expect(close(X_full, X_naive));
        expect(close(hist_full, hist_naive));

        // Chunked (1, 3, 5, 7) + single-token decode == full, bit-for-bit.
        struct ChunkResult {
            luisa::vector<float> gv;
            luisa::vector<float> X;
            luisa::vector<float> hist;
        };
        const auto run_chunked = [&](luisa::span<const uint32_t> chunk_sizes) {
            ChunkResult out{luisa::vector<float>(T * sw), luisa::vector<float>(T * sw),
                            luisa::vector<float>(hist_len * sw)};
            std::memcpy(out.X.data(), X.data(), X.size() * sizeof(float));
            std::memcpy(out.hist.data(), hist_in.data(), hist_in.size() * sizeof(float));
            uint32_t t0 = 0u;
            for (const uint32_t cs : chunk_sizes)
            {
                const auto xs = luisa::span<const float>{X.data() + t0 * sw, cs * sw};
                const auto ks = luisa::span<const float>{K.data() + t0 * sw, cs * sw};
                const auto vs = luisa::span<const float>{V.data() + t0 * H, cs * H};
                auto gv_chunk = luisa::span<float>{out.gv.data() + t0 * sw, cs * sw};
                auto X_chunk = luisa::span<float>{out.X.data() + t0 * sw, cs * sw};
                luisa::vector<float> hist_next(hist_len * sw);
                expect(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::one_plus_w, xs, ks, vs, w_k, w_q, gv_chunk)
                           .ok());
                expect(ref_qwen4_ple_dilated_conv4_silu_add(
                           g, eps, Qwen4NormConvention::one_plus_w, gv_chunk, norm_w, conv_w,
                           out.hist, X_chunk, hist_next
                )
                           .ok());
                std::memcpy(out.hist.data(), hist_next.data(), hist_next.size() * sizeof(float));
                t0 += cs;
            }
            expect(t0 == T);
            return out;
        };
        const luisa::vector<luisa::vector<uint32_t>> chunkings = {
            {1u, 3u, 5u, 7u},
            {15u, 1u},
            {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u},
        };
        for (const auto& chunks : chunkings)
        {
            auto out = run_chunked(chunks);
            expect(bit_equal(out.gv, gv_full));
            expect(bit_equal(out.X, X_full));
            expect(bit_equal(out.hist, hist_full));
        }
    };
}

// ---------------------------------------------------------------------------
// PLE key/query RMS gammas: per-stream ([C*H], the real qwen4exp checkpoint:
// blk.1.ple_norm_key / ple_norm_query are (8192,) = [H, C]) vs one shared [H]
// gamma (the legacy canonical manifest). Ground truth for the per-stream form:
// llama.cpp src/models/qwen4exp.cpp:1435-1443 (build_ple's grouped_norm
// normalizes one hc stream and scales it with that stream's own [H] gamma).
// ---------------------------------------------------------------------------
namespace
{

// Independent FP64 per-stream gate oracle (no shared code with the shipped
// ref: the gamma index is passed explicitly, never derived from the size).
void naive_gate_stream_gammas(const Qwen4Geometry& g, float eps, Qwen4NormConvention conv, luisa::span<const float> X, luisa::span<const float> K, luisa::span<const float> V, luisa::span<const float> w_k, luisa::span<const float> w_q, uint64_t gamma_stride, luisa::span<float> gv_out)
{
    const uint64_t C = g.hc_streams, H = g.hidden_size, sw = C * H;
    const uint64_t T        = X.size() / sw;
    const bool     one_plus = conv == Qwen4NormConvention::one_plus_w;
    for (uint64_t t = 0u; t < T; ++t)
    {
        for (uint64_t c = 0u; c < C; ++c)
        {
            double sk = 0.0, sx = 0.0;
            for (uint64_t i = 0u; i < H; ++i)
            {
                const double kv = K[t * sw + c * H + i];
                const double xv = X[t * sw + c * H + i];
                sk += kv * kv;
                sx += xv * xv;
            }
            const double rk  = 1.0 / std::sqrt(sk / double(H) + double(eps));
            const double rx  = 1.0 / std::sqrt(sx / double(H) + double(eps));
            double       dot = 0.0;
            for (uint64_t i = 0u; i < H; ++i)
            {
                const uint64_t gi  = c * gamma_stride + i;
                const double   wke = one_plus ? 1.0 + double(w_k[gi]) : double(w_k[gi]);
                const double   wqe = one_plus ? 1.0 + double(w_q[gi]) : double(w_q[gi]);
                dot += (K[t * sw + c * H + i] * rk * wke) * (X[t * sw + c * H + i] * rx * wqe);
            }
            const double d   = dot / std::sqrt(double(H));
            const double mag = std::sqrt(std::max(std::fabs(d), 1.0e-6));
            const double gg  = d == 0.0 ? 0.0 : std::copysign(mag, d);
            const double sig = 1.0 / (1.0 + std::exp(-gg));
            for (uint64_t i = 0u; i < H; ++i)
            {
                gv_out[t * sw + c * H + i] = float(sig * double(V[t * H + i]));
            }
        }
    }
}

} // namespace

void reg_ple_stream_gammas()
{
    "ple_stream_gammas_shape_dispatch"_test = [] {
        // [C*H] -> per-stream (stride H); [H] -> shared (stride 0); anything
        // else, and any w_k/w_q disagreement, is rejected.
        auto per_stream = qwen4_ple_gamma_stride(4u, 128u, 512u, 512u);
        expect(per_stream.ok());
        expect(per_stream.ok() && *per_stream.value == 128u);
        auto shared = qwen4_ple_gamma_stride(4u, 128u, 128u, 128u);
        expect(shared.ok() && *shared.value == 0u);
        expect(!qwen4_ple_gamma_stride(4u, 128u, 512u, 128u).ok());
        expect(!qwen4_ple_gamma_stride(4u, 128u, 300u, 300u).ok());
        expect(!qwen4_ple_gamma_stride(0u, 128u, 128u, 128u).ok());

        // The oracle fails closed on a weight length that is neither [H] nor
        // [C*H] (never a silent truncation of the per-stream gammas).
        const auto           g  = Qwen4Geometry::mock_small();
        const uint64_t       sw = uint64_t(g.hc_streams) * g.hidden_size;
        luisa::vector<float> X(sw, 0.5f), K(sw, 0.25f), V(g.hidden_size, 1.0f), gv(sw);
        luisa::vector<float> bad(sw - 1u, 0.1f);
        const auto           st = ref_qwen4_ple_kv_norm_gate(g, 1e-6f, Qwen4NormConvention::one_plus_w, X, K, V, bad, bad, gv);
        expect(!st.ok());
        expect(st.code == StatusCode::invalid_argument);
    };

    "ple_stream_gammas_per_stream_vs_naive"_test = [] {
        const auto           g = Qwen4Geometry::mock_small();
        const uint64_t       C = g.hc_streams, H = g.hidden_size, sw = C * H;
        constexpr uint32_t   T   = 5u;
        constexpr float      eps = 1.0e-6f;
        Rng                  rng{ 0x5EEDC0DEull };
        luisa::vector<float> X(T * sw), K(T * sw), V(T * H), w_k(sw), w_q(sw), gv(sw * T);
        for (auto& v : X)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : K)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : V)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        // DISTINCT gamma per stream: stream c is scaled by (0.2 + 0.6 * c).
        for (uint64_t c = 0u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                const float scale = 0.2f + 0.6f * float(c);
                w_k[c * H + i]    = scale * rng.u(-0.5f, 0.5f);
                w_q[c * H + i]    = scale * rng.u(-0.5f, 0.5f);
            }
        }
        // Give every stream a different energy so the variance is per stream too.
        for (uint64_t c = 0u; c < C; ++c)
        {
            const float amp = 1.0f + 3.0f * float(c);
            for (uint64_t t = 0u; t < T; ++t)
            {
                for (uint64_t i = 0u; i < H; ++i)
                {
                    X[t * sw + c * H + i] *= amp;
                    K[t * sw + c * H + i] *= 2.0f * amp;
                }
            }
        }
        expect(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::one_plus_w, X, K, V, w_k, w_q, gv)
                   .ok());
        luisa::vector<float> want(T * sw);
        naive_gate_stream_gammas(g, eps, Qwen4NormConvention::one_plus_w, X, K, V, w_k, w_q, H, want);
        for (size_t i = 0u; i < gv.size(); ++i)
        {
            expect(std::fabs(double(gv[i]) - double(want[i])) <= 1e-6 + 1e-6 * std::fabs(double(want[i])));
        }
        expect(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::direct, X, K, V, w_k, w_q, gv)
                   .ok());
        naive_gate_stream_gammas(g, eps, Qwen4NormConvention::direct, X, K, V, w_k, w_q, H, want);
        for (size_t i = 0u; i < gv.size(); ++i)
        {
            expect(std::fabs(double(gv[i]) - double(want[i])) <= 1e-6 + 1e-6 * std::fabs(double(want[i])));
        }
    };

    "ple_stream_gammas_equal_slices_match_shared"_test = [] {
        // Repeating one [H] gamma over the C streams must reproduce the legacy
        // shared-gamma path BIT-FOR-BIT (same FP64 operations, same order).
        const auto           g = Qwen4Geometry::mock_small();
        const uint64_t       C = g.hc_streams, H = g.hidden_size, sw = C * H;
        constexpr uint32_t   T   = 3u;
        constexpr float      eps = 1.0e-6f;
        Rng                  rng{ 0xA11CE5ull };
        luisa::vector<float> X(T * sw), K(T * sw), V(T * H), w_k_h(H), w_q_h(H), w_k_sw(sw),
            w_q_sw(sw);
        for (auto& v : X)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : K)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : V)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (auto& v : w_k_h)
        {
            v = rng.u(-0.1f, 0.1f);
        }
        for (auto& v : w_q_h)
        {
            v = rng.u(-0.1f, 0.1f);
        }
        for (uint64_t c = 0u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                w_k_sw[c * H + i] = w_k_h[i];
                w_q_sw[c * H + i] = w_q_h[i];
            }
        }
        luisa::vector<float> shared(T * sw), per_stream(T * sw);
        expect(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::one_plus_w, X, K, V, w_k_h, w_q_h, shared)
                   .ok());
        expect(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::one_plus_w, X, K, V, w_k_sw, w_q_sw, per_stream)
                   .ok());
        expect(shared.size() == per_stream.size());
        for (size_t i = 0u; i < shared.size(); ++i)
        {
            expect(shared[i] == per_stream[i]);
        }
    };

    "ple_stream_gammas_distinct_slices_differ_from_shared"_test = [] {
        // The failure mode this pins: reading only the first H weights of a
        // [C*H] checkpoint gamma (the old kernel) gives a different gate for
        // every stream but the first. Make streams 1..C-1 use a very different
        // gamma from stream 0 and require a large, unambiguous difference.
        const auto           g = Qwen4Geometry::mock_small();
        const uint64_t       C = g.hc_streams, H = g.hidden_size, sw = C * H;
        constexpr float      eps = 1.0e-6f;
        Rng                  rng{ 0xDEADBEEFull };
        luisa::vector<float> X(sw), K(sw), V(H), w_k(sw), w_q(sw);
        for (auto& v : X)
        {
            v = rng.u(0.5f, 1.0f);
        }
        for (auto& v : K)
        {
            v = rng.u(0.5f, 1.0f);
        }
        for (auto& v : V)
        {
            v = rng.u(-1.0f, 1.0f);
        }
        for (uint64_t c = 0u; c < C; ++c)
        {
            for (uint64_t i = 0u; i < H; ++i)
            {
                const float s  = c == 0u ? 1.0f : 8.0f; // 8x louder on streams 1..C-1
                w_k[c * H + i] = s;
                w_q[c * H + i] = s;
            }
        }
        luisa::vector<float> gv_per(sw), gv_first_only(sw);
        expect(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::direct, X, K, V, w_k, w_q, gv_per)
                   .ok());
        // What the old [H]-only indexing would have computed: the first slice.
        luisa::vector<float> w_k_h(w_k.begin(), w_k.begin() + H);
        luisa::vector<float> w_q_h(w_q.begin(), w_q.begin() + H);
        expect(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::direct, X, K, V, w_k_h, w_q_h, gv_first_only)
                   .ok());
        bool any_diff = false;
        for (size_t i = H; i < sw; ++i)
        {
            if (std::fabs(double(gv_per[i]) - double(gv_first_only[i])) > 1e-3) { any_diff = true; }
        }
        expect(any_diff); // C > 1 makes the two semantics distinguishable
        // Stream 0 is unaffected by the other streams' gammas.
        for (uint64_t i = 0u; i < H; ++i)
        {
            expect(std::fabs(double(gv_per[i]) - double(gv_first_only[i])) < 1e-6);
        }
    };
}

int main(int argc, char* argv[])
{
    if (argc > 0) { g_exe_path = argv[0]; }
    // The vendored Boost.UT runs "..."_test bodies eagerly at registration, so
    // the suites are registered explicitly here (after the exe path is known)
    // instead of through static-init registration objects.
    reg_hash_edge_cases();
    reg_hash_limbs_parity();
    reg_history_reset();
    reg_dequant_rows();
    reg_ple_block_oracles();
    reg_ple_stream_gammas();
    reg_provider_host_fiber();
    reg_provider_gguf();
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
}
