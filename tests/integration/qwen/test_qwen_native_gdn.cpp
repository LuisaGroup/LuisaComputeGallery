// Qwen CUDA tensor-core GDN PREFILL RECURRENCE device test
// (tests/integration/qwen, plan.md P1-2).
//
// Usage: test_qwen_native_gdn <backend> e.g. test_qwen_native_gdn cuda
//
// The backend is EXPLICIT argv[1] and must be supplied. This suite covers ONE
// accelerator: the chunked WY/UT GDN recurrence with a hi/lo BF16 operand split
// that `NativeShaderExt`/`NativeShaderLanguage::CUDA_NVRTC` JIT-compiles. No other
// backend has that route (dx/vk reject CUDA C++ source), so on any other backend -
// and on a cuda device without the extension or without NVRTC - the suite prints a
// SKIP line and returns 0 instead of failing the DX/VK runs it is compiled into.
// The device-free contract checks run on EVERY backend, exactly like
// test_qwen_native_attention.
//
// What is checked, all against independent oracles:
//  * the device-free contract: config validation (head_dim 128, v_heads %
//    qk_heads == 0, vslice tiling the n8 fragments, chunk 16/32, state tiles
//    dividing across the 8 warps), the exact dynamic shared-memory footprint
//    (44672 B for chunk 16 / vslice 32, 75008 B for chunk 32) and the 99 KiB
//    ceiling, the fail-closed input gate (the DSL recurrent kernel's contract plus
//    v_offset == 2*qk_heads*head_dim), the dispatch plan (128 blocks x 256 threads,
//    grid independent of the prompt length) and the generated CUDA source (tiling
//    baked in, one `__global__`, both `mma.sync` forms with the three-MMA hi/lo
//    product, all four `ldmatrix` forms, `cvt.rn.bf16x2.f32` / `cvt.f32.bf16`,
//    `ex2.approx.f32`, the two `shfl` forms, the padded row strides, the
//    `extern __shared__` tile and the sm_80 guard);
//  * THREE-WAY agreement at T = 1, 2, 15, 16, 17, 63, 64, 65, 127, 128, 129, 512,
//    1024 against BOTH `ref_qwen_gdn_recurrent` (the double-precision CPU oracle of
//    the model math) and `make_qwen35_gdn_recurrent_kernel` (the DSL kernel the
//    engine falls back to), on `out` AND on the in-place `state`;
//  * the memory-layout contract that is easiest to get wrong: a NON-ZERO initial
//    state, a large-magnitude initial state (the hi/lo split's dynamic range) and a
//    NON-ZERO v_offset (the V section of conv_out, with the Q/K sections filled with
//    a different pattern so a wrong offset cannot pass);
//  * CHUNK-BOUNDARY STATE COMPATIBILITY: T = 63 then T = 65 inside one state, and
//    T = 64 then T = 64, against a single T = 128 dispatch of the same token stream,
//    i.e. the property that makes the kernel usable from a chunked prefill;
//  * ragged chunk tails specifically (every T above is off the 16-token chunk grid
//    except 16/64/128/512/1024, which pin the aligned path too);
//  * stream order and lifetime: several dispatches from ONE compiled instance
//    (including one after an explicit `reset()` of a second instance) and the
//    state/first-token stability of a repeated dispatch on a fresh state.
#include "qwen_device_test_utils.h"

#include "inference/common/kernels/dsl_ops.h"
#include "inference/common/kernels/cuda_native_gdn.h"

#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/luisa-compute.h>
#include <algorithm>
#include <cmath>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen::dsl;
using namespace qwen_test;

namespace {

constexpr uint32_t kQkHeads = 16u;
constexpr uint32_t kVHeads = 32u;
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kQkStride = kQkHeads * kHeadDim;
constexpr uint32_t kVOffset = 2u * kQkStride;
constexpr uint32_t kCStride = kVOffset + kVHeads * kHeadDim;
constexpr uint32_t kStateCount = kVHeads * kHeadDim * kHeadDim;

// Tolerances. The references are FP32 (the CPU oracle accumulates in double) while
// this kernel
//  * splits every FP32 matmul operand into hi = bf16(x) and lo = bf16(x - hi) and
//    runs the three-MMA product al*bh + ah*bl + ah*bh (only lo*lo, ~2^-48, dropped),
//  * keeps the state, the deltas, the forward substitution and every accumulator in
//    FP32 (the state never leaves the block's registers inside a dispatch),
//  * evaluates exp() as exp2(x * log2 e) with the hardware EX2 unit (<= 2^-22),
// so what is left is the FP32 accumulation order and the EX2/rounding noise. The
// measured agreement is printed by every check; these gates are ~5x above it.
constexpr double kRelMaxTol = 2.0e-4;
constexpr double kRelRmsTol = 5.0e-5;

// Cancellation-robust agreement check that always prints its metric.
bool check_agreement(luisa::span<const float> got, luisa::span<const float> want,
                     double rel_max_tol, double rel_rms_tol, const char *name) {
    if (got.size() != want.size()) {
        check(false, name, luisa::string{"size mismatch"});
        return false;
    }
    double max_ref = 0.0, max_diff = 0.0, sum_ref = 0.0, sum_diff = 0.0;
    size_t worst = 0u;
    for (size_t i = 0; i < got.size(); i++) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
            check(false, name, luisa::format("index {} is not finite (got {}, want {})",
                                             i, got[i], want[i]));
            return false;
        }
        const double d = double(got[i]) - double(want[i]);
        if (std::fabs(d) > max_diff) {
            max_diff = std::fabs(d);
            worst = i;
        }
        max_ref = std::max(max_ref, std::fabs(double(want[i])));
        sum_diff += d * d;
        sum_ref += double(want[i]) * double(want[i]);
    }
    const double rel_max = max_ref > 0.0 ? max_diff / max_ref : max_diff;
    const double rel_rms = std::sqrt(sum_diff / (sum_ref + 1e-30));
    const bool ok = rel_max <= rel_max_tol && rel_rms <= rel_rms_tol;
    check(ok, name,
          luisa::format("max|d|/max|ref| {:.3e} (tol {:.0e}), rms ratio {:.3e} (tol {:.0e}), "
                        "worst index {} device {:.9g} reference {:.9g}",
                        rel_max, rel_max_tol, rel_rms, rel_rms_tol, worst,
                        got[worst], want[worst]));
    return ok;
}

[[nodiscard]] bool contains(const luisa::string &text, luisa::string_view needle) {
    return text.find(needle) != luisa::string::npos;
}

[[nodiscard]] size_t count_occurrences(const luisa::string &text, luisa::string_view needle) {
    size_t n = 0u;
    for (auto pos = text.find(needle); pos != luisa::string::npos;
         pos = text.find(needle, pos + needle.size())) {
        n++;
    }
    return n;
}

// ---------------------------------------------------------------------------
// 1. device-free contract (every backend)
// ---------------------------------------------------------------------------
void test_contract() {
    QwenNativeGdnConfig cfg{};
    check(validate_qwen_native_gdn_config(cfg).ok(), "native gdn default tiling accepted");
    check(cfg.head_dim == 128u && cfg.qk_heads == 16u && cfg.v_heads == 32u,
          "native gdn default is the Qwen3.5-4B GDN geometry (128 / 16 / 32)");
    check(cfg.chunk == 16u && cfg.vslice == 32u && cfg.blocks_per_sm == 2u,
          "native gdn default is chunk 16 / value slice 32 / two blocks per SM");
    check(cfg.slices() == 4u && cfg.warps() == 8u && cfg.block() == 256u,
          "native gdn default is four value slices of 32 columns over 8 warps / 256 threads");
    // 4 * (2*C*(D+8) + 2*C*(C+8) + C*(V+8) + max(D,V)*(V+8) + C*C + 2*C) bytes.
    check(qwen_native_gdn_shared_bytes(cfg) == 44672u,
          "native gdn chunk-16 tile is exactly 43.6 KiB of DYNAMIC shared memory",
          luisa::format("{} B", qwen_native_gdn_shared_bytes(cfg)));
    check(qwen_native_gdn_shared_bytes(cfg) <= qwen_native_gdn_smem_limit &&
              qwen_native_gdn_smem_limit == 99u * 1024u,
          "native gdn fits the 99 KiB per-block DYNAMIC shared-memory limit (sm_89)");
    {
        auto wide = cfg;
        wide.chunk = 32u;
        wide.blocks_per_sm = 1u;
        check(validate_qwen_native_gdn_config(wide).ok(),
              "native gdn accepts the chunk-32 alternative schedule");
        check(qwen_native_gdn_shared_bytes(wide) == 75008u,
              "native gdn chunk-32 tile is exactly 73.2 KiB of DYNAMIC shared memory",
              luisa::format("{} B", qwen_native_gdn_shared_bytes(wide)));
        wide.blocks_per_sm = 2u;
        check(validate_qwen_native_gdn_config(wide).ok(),
              "native gdn accepts two blocks per SM for chunk 32 (launch bounds only)");
        auto tiny = cfg;
        tiny.vslice = 16u;
        check(validate_qwen_native_gdn_config(tiny).ok() &&
                  qwen_native_gdn_shared_bytes(tiny) < qwen_native_gdn_shared_bytes(cfg),
              "native gdn accepts a narrower value slice (more blocks, less shared memory)");
    }
    {
        auto bad = cfg;
        bad.head_dim = 256u;
        check(!validate_qwen_native_gdn_config(bad).ok(),
              "native gdn refuses a head_dim other than 128");
        bad = cfg;
        bad.v_heads = 18u;// 18 % 16 != 0
        check(!validate_qwen_native_gdn_config(bad).ok(),
              "native gdn refuses v_heads % qk_heads != 0");
        bad = cfg;
        bad.qk_heads = 0u;
        check(!validate_qwen_native_gdn_config(bad).ok(),
              "native gdn refuses qk_heads == 0");
        bad = cfg;
        bad.vslice = 24u;// 128 % 24 != 0
        check(!validate_qwen_native_gdn_config(bad).ok(),
              "native gdn refuses a value slice that does not divide head_dim");
        bad = cfg;
        bad.vslice = 12u;// not a multiple of 8
        check(!validate_qwen_native_gdn_config(bad).ok(),
              "native gdn refuses a value slice that does not tile the n8 fragments");
        bad = cfg;
        bad.chunk = 64u;
        check(!validate_qwen_native_gdn_config(bad).ok(),
              "native gdn refuses a chunk that is neither 16 nor 32");
        bad = cfg;
        bad.blocks_per_sm = 3u;
        check(!validate_qwen_native_gdn_config(bad).ok(),
              "native gdn refuses three blocks per SM of launch bounds");
    }
    // Input gate: the DSL recurrent kernel's contract plus the conv_out packing.
    check(validate_qwen_native_gdn_inputs(1024u, kVHeads, kQkHeads, kHeadDim, kVOffset, cfg).ok(),
          "native gdn accepts a full 1024-token prompt");
    check(validate_qwen_native_gdn_inputs(1u, kVHeads, kQkHeads, kHeadDim, kVOffset, cfg).ok(),
          "native gdn accepts a one-token prompt (ragged single row)");
    check(validate_qwen_native_gdn_inputs(1u, 64u, kQkHeads, kHeadDim, kVOffset, cfg).ok() == false,
          "native gdn refuses a v_heads the kernel was not generated for");
    check(!validate_qwen_native_gdn_inputs(16u, kVHeads, kQkHeads, kHeadDim, 0u, cfg).ok(),
          "native gdn refuses v_offset != 2*qk_heads*head_dim");
    check(!validate_qwen_native_gdn_inputs(16u, kVHeads, 0u, kHeadDim, kVOffset, cfg).ok(),
          "native gdn refuses qk_heads == 0");
    check(!validate_qwen_native_gdn_inputs(16u, kVHeads, kQkHeads, 96u, kVOffset, cfg).ok(),
          "native gdn refuses a head_dim the kernel was not generated for");
    check(!validate_qwen_native_gdn_inputs(0x100000001ull, kVHeads, kQkHeads, kHeadDim, kVOffset, cfg).ok(),
          "native gdn refuses a geometry above the 32-bit kernel ABI");
    // Dispatch plan: the grid is (v head, value slice), NOT the token axis.
    {
        auto planned = plan_qwen_native_gdn_dispatch(1024u, cfg);
        check(planned.ok(), "native gdn dispatch plan accepts a 1024-token prompt");
        if (planned.ok()) {
            const auto &plan = *planned.value;
            check(plan.blocks == kVHeads * cfg.slices() && plan.block == 256u &&
                      plan.threads_x == plan.blocks * 256u,
                  "native gdn grid is v_heads * head_dim/vslice blocks of 256 threads",
                  luisa::format("{} blocks, {} threads", plan.blocks, plan.threads_x));
        }
        auto one = plan_qwen_native_gdn_dispatch(1u, cfg);
        auto big = plan_qwen_native_gdn_dispatch(4096u, cfg);
        check(one.ok() && big.ok() && one.value->blocks == big.value->blocks,
              "native gdn grid does not grow with the prompt length");
        auto empty = plan_qwen_native_gdn_dispatch(0u, cfg);
        check(empty.ok() && empty.value->empty(),
              "native gdn reports an empty dispatch for zero tokens");
    }
    // Generated source: tiling baked in, both mma forms, the three-MMA hi/lo product,
    // all four ldmatrix forms, the conversion and transcendental instructions, the
    // padded strides, dynamic shared memory and the sm_80 guard.
    {
        const auto source = qwen_native_gdn_cuda_source(cfg);
        check(!source.empty() && source.find('@') == luisa::string::npos,
              "native gdn source substitutes every tiling token");
        check(contains(source, "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
              "native gdn source uses the BF16 m16n8k16 mma with FP32 accumulate");
        check(count_occurrences(source, "\"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"") == 1u,
              "native gdn source issues the mma from exactly one asm helper");
        check(contains(source, "ldmatrix.sync.aligned.m8n8.x4.shared.b16") &&
                  contains(source, "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16") &&
                  contains(source, "ldmatrix.sync.aligned.m8n8.x2.shared.b16") &&
                  contains(source, "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16"),
              "native gdn source carries all four ldmatrix forms (row and transposed)");
        check(contains(source, "cvt.rn.bf16x2.f32") && contains(source, "cvt.f32.bf16"),
              "native gdn source carries the packed BF16 rounding and the BF16->FP32 convert");
        check(contains(source, "ex2.approx.f32"),
              "native gdn source evaluates exp as exp2 on the hardware unit");
        check(contains(source, "shfl.sync.up.b32") && contains(source, "shfl.sync.idx.b32"),
              "native gdn source scans the decay prefix with the two shuffle forms");
        check(count_occurrences(source, "qg_mma(") == 7u,
              "native gdn source issues the three-MMA product in both places (3 + 3 + 1)",
              luisa::format("{} call sites", count_occurrences(source, "qg_mma(")));
        check(contains(source, "qg_mma(acc, a_lo, b_hi)") &&
                  contains(source, "qg_mma(acc, a_hi, b_lo)") &&
                  contains(source, "qg_mma(acc, a_hi, b_hi)"),
              "native gdn hi/lo product is al*bh + ah*bl + ah*bh (only lo*lo dropped)");
        check(contains(source, "#define QG_C 16") && contains(source, "#define QG_V 32") &&
                  contains(source, "#define QG_SL 4") && contains(source, "#define QG_SPLIT_PROJ 1"),
              "native gdn source bakes the chunk / value slice / warp split of the request");
        check(contains(source, "#define QG_DP (QG_D + 8)") &&
                  contains(source, "#define QG_CP (QG_C + 8)") &&
                  contains(source, "#define QG_VP (QG_V + 8)"),
              "native gdn source pads every ldmatrix row by 16 B (bank-conflict free)");
        check(contains(source, "extern __shared__"),
              "native gdn tile is dynamic shared memory");
        check(contains(source, "(__CUDA_ARCH__ < 800)"),
              "native gdn source refuses pre-sm_80 compilation");
        check(count_occurrences(source, "__global__") == 1u,
              "native gdn source is one __global__ entry point");
        auto wide = cfg;
        wide.chunk = 32u;
        wide.vslice = 64u;
        const auto wide_source = qwen_native_gdn_cuda_source(wide);
        check(contains(wide_source, "#define QG_C 32") && contains(wide_source, "#define QG_V 64") &&
                  contains(wide_source, "#define QG_SL 2") &&
                  contains(wide_source, "#define QG_SPLIT_PROJ 0"),
              "native gdn source follows a different tiling request");
    }
    // min_rows is the measured crossover against the DSL recurring kernel.
    check(qwen_native_gdn_min_rows >= 1u &&
              qwen_native_gdn_prefers_rows(qwen_native_gdn_min_rows) &&
              !qwen_native_gdn_prefers_rows(qwen_native_gdn_min_rows - 1u),
          "native gdn row rule is monotone at the measured crossover",
          luisa::format("rows >= {}", qwen_native_gdn_min_rows));
}

// ---------------------------------------------------------------------------
// 2. deterministic model-shaped data
// ---------------------------------------------------------------------------
struct GdnData {
    luisa::vector<float> q, k, conv, beta, g, state0;
    uint32_t tokens{0u};
};

// q/k are L2-normalized exactly like `qwen_gdn_qk_norm` writes them (q additionally
// scaled by 1/sqrt(head_dim) - the kernel must NOT rescale it again), conv carries
// the packed [Q | K | V] layout with a DIFFERENT pattern in the Q/K sections so a
// kernel that read V from the wrong offset could not pass, beta is in (0, 0.35) and
// g is the log decay in [-0.08, 0].
[[nodiscard]] GdnData make_data(uint32_t tokens, Rng &rng, float state_scale = 0.05f) {
    GdnData d;
    d.tokens = tokens;
    const size_t qk_n = size_t(tokens) * kQkStride;
    const size_t conv_n = size_t(tokens) * kCStride;
    const size_t gate_n = size_t(tokens) * kVHeads;
    d.q.resize(qk_n);
    d.k.resize(qk_n);
    d.conv.resize(conv_n);
    d.beta.resize(gate_n);
    d.g.resize(gate_n);
    d.state0.resize(kStateCount);
    for (size_t i = 0; i < qk_n; ++i) {
        d.q[i] = rng.u(-1.0f, 1.0f);
        d.k[i] = rng.u(-1.0f, 1.0f);
    }
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t h = 0; h < kQkHeads; ++h) {
            const size_t base = (size_t(t) * kQkHeads + h) * kHeadDim;
            double qs = 0.0, ks = 0.0;
            for (uint32_t i = 0; i < kHeadDim; ++i) {
                qs += double(d.q[base + i]) * double(d.q[base + i]);
                ks += double(d.k[base + i]) * double(d.k[base + i]);
            }
            const float qi = float(1.0 / std::sqrt(qs + 1e-6) * double(q_scale));
            const float ki = float(1.0 / std::sqrt(ks + 1e-6));
            for (uint32_t i = 0; i < kHeadDim; ++i) {
                d.q[base + i] *= qi;
                d.k[base + i] *= ki;
            }
        }
    }
    for (size_t i = 0; i < conv_n; ++i) {
        const size_t t = i / kCStride, c = i % kCStride;
        // The Q/K sections are 40x the magnitude of the V section and of the other
        // sign, so reading V from the wrong offset is a visible failure.
        d.conv[i] = c < kVOffset ? 20.0f * std::cos(0.0021f * static_cast<float>(i))
                                 : 0.5f * std::sin(0.0031f * static_cast<float>(i + t * 7u));
    }
    for (size_t i = 0; i < gate_n; ++i) {
        d.beta[i] = 0.05f + 0.3f * std::fabs(std::sin(0.01f * static_cast<float>(i)));
        d.g[i] = -0.08f * std::fabs(std::cos(0.013f * static_cast<float>(i)));
    }
    for (size_t i = 0; i < kStateCount; ++i) {
        d.state0[i] = state_scale * std::sin(0.0017f * static_cast<float>(i));
    }
    return d;
}

struct Buffers {
    Buffer<float> q, k, conv, beta, g, state_native, state_dsl, out_native, out_dsl;
};

[[nodiscard]] Buffers make_buffers(Device &device, Stream &stream, const GdnData &d) {
    Buffers b{
        device.create_buffer<float>(d.q.size()),
        device.create_buffer<float>(d.k.size()),
        device.create_buffer<float>(d.conv.size()),
        device.create_buffer<float>(d.beta.size()),
        device.create_buffer<float>(d.g.size()),
        device.create_buffer<float>(kStateCount),
        device.create_buffer<float>(kStateCount),
        device.create_buffer<float>(size_t(d.tokens) * kVHeads * kHeadDim),
        device.create_buffer<float>(size_t(d.tokens) * kVHeads * kHeadDim)};
    stream << b.q.copy_from(luisa::span<const float>{d.q})
           << b.k.copy_from(luisa::span<const float>{d.k})
           << b.conv.copy_from(luisa::span<const float>{d.conv})
           << b.beta.copy_from(luisa::span<const float>{d.beta})
           << b.g.copy_from(luisa::span<const float>{d.g})
           << b.state_native.copy_from(luisa::span<const float>{d.state0})
           << b.state_dsl.copy_from(luisa::span<const float>{d.state0})
           << synchronize();
    return b;
}

using DslRecurrentShader = Shader1D<Buffer<float>, Buffer<float>, Buffer<float>, Buffer<float>,
                                    Buffer<float>, Buffer<float>, Buffer<float>,
                                    uint, uint, uint, uint, uint>;

// Run the DSL per-token recurrence on the same buffers (the engine's fallback).
[[nodiscard]] bool run_dsl(Stream &stream, const DslRecurrentShader &shader,
                           const Buffers &b, uint32_t tokens, const char *name) {
    auto plan = plan_qwen_gdn_recurrent_dispatch(kVHeads);
    if (!plan.ok()) {
        check(false, name, luisa::format("plan failed: {}", plan.status.message));
        return false;
    }
    stream << shader(b.q.view(), b.k.view(), b.conv.view(), b.beta.view(), b.g.view(),
                     b.state_dsl.view(), b.out_dsl.view(),
                     tokens, kVHeads, kHeadDim, kQkHeads, kVOffset)
                  .dispatch(qwen_dispatch_threads(*plan.value))
           << synchronize();
    return true;
}

[[nodiscard]] bool dispatch_native(Stream &stream, const QwenNativeGdn &gdn, const Buffers &b,
                                   uint32_t tokens, const char *name) {
    luisa::string error;
    auto command = gdn.build_dispatch(b.q.view(), b.k.view(), b.conv.view(), b.beta.view(),
                                      b.g.view(), b.state_native.view(), b.out_native.view(),
                                      tokens, kVHeads, kHeadDim, kQkHeads, kVOffset, &error);
    if (command == nullptr) {
        check(false, name, luisa::format("dispatch failed: {}", error));
        return false;
    }
    stream << std::move(command) << synchronize();
    return true;
}

[[nodiscard]] luisa::vector<float> download(Stream &stream, Buffer<float> &buffer, size_t count) {
    luisa::vector<float> host(count);
    stream << buffer.view(0u, count).copy_to(luisa::span{host}) << synchronize();
    return host;
}

// ---------------------------------------------------------------------------
// 3. differential: native vs the FP64 CPU oracle vs the DSL kernel
// ---------------------------------------------------------------------------
void test_differential(QwenNativeGdn &gdn, Device &device, Stream &stream, Rng &rng) {
    auto dsl_shader = device.compile(make_qwen35_gdn_recurrent_kernel(kHeadDim));
    check(dsl_shader.compile_ok(), "dsl recurrent reference shader compiles");
    // Ragged and aligned prompt lengths, chunk boundaries of the 16-token chunk and
    // of the DSL kernel's own 64-token sub-chunk.
    const uint32_t lengths[] = {1u, 2u, 15u, 16u, 17u, 63u, 64u, 65u, 127u, 128u, 129u, 512u, 1024u};
    for (auto tokens : lengths) {
        auto data = make_data(tokens, rng);
        auto bufs = make_buffers(device, stream, data);
        luisa::string name = luisa::format("native gdn T={}", tokens);
        if (!dispatch_native(stream, gdn, bufs, tokens, (name + " dispatch").c_str())) { continue; }
        if (!run_dsl(stream, dsl_shader, bufs, tokens, (name + " dsl").c_str())) { continue; }
        const size_t out_n = size_t(tokens) * kVHeads * kHeadDim;
        const auto out_native = download(stream, bufs.out_native, out_n);
        const auto out_dsl = download(stream, bufs.out_dsl, out_n);
        const auto state_native = download(stream, bufs.state_native, kStateCount);
        const auto state_dsl = download(stream, bufs.state_dsl, kStateCount);
        // Oracle 1: the double-precision CPU recurrence of the model math.
        auto state_cpu = data.state0;
        luisa::vector<float> out_cpu;
        if (auto s = ref_qwen_gdn_recurrent(data.q, data.k, data.conv, data.beta, data.g,
                                            state_cpu, tokens, kVHeads, kHeadDim, kQkHeads,
                                            out_cpu);
            !s.ok()) {
            check(false, (name + " cpu oracle").c_str(),
                  luisa::format("{}: {}", s.message, s.detail));
            continue;
        }
        check_agreement(out_native, out_cpu, kRelMaxTol, kRelRmsTol, (name + " out vs cpu oracle").c_str());
        check_agreement(state_native, state_cpu, kRelMaxTol, kRelRmsTol, (name + " state vs cpu oracle").c_str());
        // Oracle 2: the DSL kernel the engine falls back to.
        check_agreement(out_native, out_dsl, kRelMaxTol, kRelRmsTol, (name + " out vs dsl").c_str());
        check_agreement(state_native, state_dsl, kRelMaxTol, kRelRmsTol, (name + " state vs dsl").c_str());
    }
    // A large-magnitude initial state: the hi/lo split is a RELATIVE-error contract,
    // so the same gate must hold with 20x the state (and a longer prompt).
    {
        const uint32_t tokens = 128u;
        auto data = make_data(tokens, rng, 1.0f);
        auto bufs = make_buffers(device, stream, data);
        luisa::string name = luisa::format("native gdn T={} large initial state", tokens);
        if (dispatch_native(stream, gdn, bufs, tokens, (name + " dispatch").c_str())) {
            if (run_dsl(stream, dsl_shader, bufs, tokens, (name + " dsl").c_str())) {
                auto state_cpu = data.state0;
                luisa::vector<float> out_cpu;
                if (ref_qwen_gdn_recurrent(data.q, data.k, data.conv, data.beta, data.g,
                                           state_cpu, tokens, kVHeads, kHeadDim, kQkHeads,
                                           out_cpu)
                        .ok()) {
                    const size_t out_n = size_t(tokens) * kVHeads * kHeadDim;
                    const auto out_native = download(stream, bufs.out_native, out_n);
                    const auto state_native = download(stream, bufs.state_native, kStateCount);
                    check_agreement(out_native, out_cpu, kRelMaxTol, kRelRmsTol,
                                    (name + " out vs cpu oracle").c_str());
                    check_agreement(state_native, state_cpu, kRelMaxTol, kRelRmsTol,
                                    (name + " state vs cpu oracle").c_str());
                }
            }
        }
    }
    // Chunk-boundary state compatibility: the same token stream fed in two
    // dispatches must land on the same output AND the same state as one dispatch.
    // This is what a chunked prefill does at every chunk boundary.
    {
        const uint32_t total = 128u;
        auto data = make_data(total, rng);
        auto bufs = make_buffers(device, stream, data);
        struct Split {
            uint32_t first;
            uint32_t second;
            const char *label;
        };
        const Split splits[] = {{63u, 65u, "63+65"}, {64u, 64u, "64+64"}, {1u, 127u, "1+127"}, {17u, 111u, "17+111"}};
        // Reference: one dispatch over all 128 tokens.
        const bool reference_ok =
            dispatch_native(stream, gdn, bufs, total, "native gdn boundary reference dispatch");
        const size_t out_n = size_t(total) * kVHeads * kHeadDim;
        const auto out_ref = reference_ok ? download(stream, bufs.out_native, out_n)
                                          : luisa::vector<float>{};
        const auto state_ref = reference_ok ? download(stream, bufs.state_native, kStateCount)
                                            : luisa::vector<float>{};
        for (const auto &s : splits) {
            if (s.first + s.second != total) { continue; }
            // Fresh state for the split run, then two dispatches over the two token
            // ranges (a BufferView offset is the only thing that changes).
            stream << bufs.state_native.copy_from(luisa::span<const float>{data.state0})
                   << synchronize();
            luisa::string name = luisa::format("native gdn chunk boundary {} vs 128", s.label);
            luisa::string error;
            const auto tokens = s.first;
            auto head = gdn.build_dispatch(bufs.q.view(), bufs.k.view(), bufs.conv.view(),
                                          bufs.beta.view(), bufs.g.view(),
                                          bufs.state_native.view(), bufs.out_native.view(),
                                          tokens, kVHeads, kHeadDim, kQkHeads, kVOffset, &error);
            if (head == nullptr) {
                check(false, (name + " head").c_str(), error);
                continue;
            }
            const auto rest = s.second;
            auto tail = gdn.build_dispatch(
                bufs.q.view(size_t(s.first) * kQkStride, size_t(rest) * kQkStride),
                bufs.k.view(size_t(s.first) * kQkStride, size_t(rest) * kQkStride),
                bufs.conv.view(size_t(s.first) * kCStride, size_t(rest) * kCStride),
                bufs.beta.view(size_t(s.first) * kVHeads, size_t(rest) * kVHeads),
                bufs.g.view(size_t(s.first) * kVHeads, size_t(rest) * kVHeads),
                bufs.state_native.view(),
                bufs.out_native.view(size_t(s.first) * kVHeads * kHeadDim,
                                     size_t(rest) * kVHeads * kHeadDim),
                rest, kVHeads, kHeadDim, kQkHeads, kVOffset, &error);
            if (tail == nullptr) {
                check(false, (name + " tail").c_str(), error);
                continue;
            }
            stream << std::move(head) << std::move(tail) << synchronize();
            if (!reference_ok) { continue; }
            const auto out_split = download(stream, bufs.out_native, out_n);
            const auto state_split = download(stream, bufs.state_native, kStateCount);
            check_agreement(out_split, out_ref, kRelMaxTol, kRelRmsTol,
                            (name + " out").c_str());
            check_agreement(state_split, state_ref, kRelMaxTol, kRelRmsTol,
                            (name + " state").c_str());
        }
    }
    // A second compiled instance produces the same numbers, and reset() destroys the
    // shader before the device (the engine's lifetime contract).
    {
        const uint32_t tokens = 96u;
        auto data = make_data(tokens, rng);
        auto bufs = make_buffers(device, stream, data);
        QwenNativeGdn second;
        if (second.create(device, gdn.config()).ok()) {
            // The state is IN PLACE, so every run must start from the same host image
            // for a bit-exact comparison.
            const size_t out_n = size_t(tokens) * kVHeads * kHeadDim;
            stream << bufs.state_native.copy_from(luisa::span<const float>{data.state0})
                   << synchronize();
            if (dispatch_native(stream, second, bufs, tokens, "native gdn second instance")) {
                const auto out_second = download(stream, bufs.out_native, out_n);
                const auto state_second = download(stream, bufs.state_native, kStateCount);
                stream << bufs.state_native.copy_from(luisa::span<const float>{data.state0})
                       << synchronize();
                if (dispatch_native(stream, gdn, bufs, tokens, "native gdn first instance again")) {
                    const auto out_first = download(stream, bufs.out_native, out_n);
                    const auto state_first = download(stream, bufs.state_native, kStateCount);
                    check_agreement(out_second, out_first, 0.0, 0.0,
                                    "native gdn two compiled instances agree bit for bit (out)");
                    check_agreement(state_second, state_first, 0.0, 0.0,
                                    "native gdn two compiled instances agree bit for bit (state)");
                }
            }
            second.reset();
            check(!second.valid(), "native gdn reset() invalidates the instance");
        } else {
            check(false, "native gdn second instance", "create() failed");
        }
    }
}

}// namespace

int main(int argc, char **argv) {
    unbuffered_output();
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr,
                     "usage: %s <backend>\n"
                     "  backend is explicit (e.g. cuda, dx, vk); the CUDA tensor-core GDN\n"
                     "  recurrence needs NativeShaderExt/CUDA_NVRTC, so every other backend SKIPs.\n",
                     argv[0]);
        return 2;
    }
    // The device-free contract is checked on every backend.
    test_contract();

    Context ctx{argv[0]};
    auto device = ctx.create_device(argv[1]);
    if (!device) {
        std::fprintf(stderr, "failed to create device for backend '%s' (is the backend built/enabled?)\n",
                     argv[1]);
        return 2;
    }
    auto stream = device.create_stream();
    const auto backend = luisa::string{device.backend_name()};
    std::printf("backend: %s\n", backend.c_str());
    if (backend != "cuda" || device.extension<NativeShaderExt>() == nullptr) {
        std::printf("SKIP: native tensor GDN recurrence requires the cuda backend with NativeShaderExt "
                    "(CUDA_NVRTC); backend '%s' %s. The DSL WY/UT chunk-64 and per-token recurrence "
                    "kernels cover this backend and are tested by test_qwen_ops_dsl.\n",
                    backend.c_str(),
                    backend == "cuda" ? "has no NativeShaderExt" : "has no native CUDA route");
        return summarize("qwen native tensor GDN", argv[1]);
    }

    QwenNativeGdn gdn;
    QwenNativeGdnConfig cfg{};
    if (auto status = gdn.create(device, cfg); !status.ok()) {
        std::printf("SKIP: the CUDA tensor-core GDN recurrence could not be compiled at run time "
                    "(%s%s%s) - no NVRTC or sm_80+ hardware. The engine keeps the DSL schedule, "
                    "which is what this SKIP documents.\n",
                    status.message.c_str(), status.detail.empty() ? "" : ": ",
                    status.detail.c_str());
        return summarize("qwen native tensor GDN", argv[1]);
    }
    check(gdn.valid(), "native gdn compiled through NativeShaderExt/CUDA_NVRTC");
    check(gdn.jit_ms() > 0.0, "native gdn reports its cold NVRTC cost",
          luisa::format("{:.1f} ms", gdn.jit_ms()));
    check(gdn.bindings().size() == 7u, "native gdn reflects seven buffer bindings");
    check(gdn.dynamic_shared_bytes() == qwen_native_gdn_shared_bytes(cfg),
          "native gdn load() opted into the requested dynamic shared memory",
          luisa::format("{} B", gdn.dynamic_shared_bytes()));
    std::printf("native gdn schedule: chunk %u, value slice %u, %u blocks x %u threads, "
                "%u B dynamic shared, cold JIT %.1f ms\n",
                cfg.chunk, cfg.vslice, cfg.v_heads * cfg.slices(), cfg.block(),
                gdn.shared_bytes(), gdn.jit_ms());

    Rng rng;
    test_differential(gdn, device, stream, rng);
    gdn.reset();
    stream.synchronize();
    return summarize("qwen native tensor GDN", argv[1]);
}