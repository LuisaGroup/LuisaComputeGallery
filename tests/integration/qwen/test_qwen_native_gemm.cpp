// Qwen CUDA tensor-core PREFILL GEMM device test (tests/integration/qwen).
//
// Usage: test_qwen_native_gemm <backend>      e.g. test_qwen_native_gemm cuda
//
// The backend is EXPLICIT argv[1] and must be supplied. This suite covers ONE
// accelerator: the `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` prefill
// GEMM that `NativeShaderExt`/`NativeShaderLanguage::CUDA_NVRTC` JIT-compiles
// (opt_plan/09 N1a). No other backend has that route (dx/vk reject CUDA C++
// source, which the header documents), so on any other backend - and on a cuda
// device without the extension or without NVRTC - the suite prints a SKIP line
// and returns 0 instead of failing the DX/VK test runs it is compiled into.
//
// What is checked, all against independent oracles:
//  * the device-free contract: tiling/config validation, the fail-closed shape
//    gate, the dispatch plan, and the generated CUDA source (tiling baked in, one
//    `__global__`, the sm_80 guard);
//  * ragged M/N/K (16..129 rows, 32..130 columns, 8..72 reduction, plus the model
//    K = 2560) in BOTH epilogues against `ref_qwen_matmul` (double accumulation);
//  * the exactness property the accelerator relies on: against a reference run on
//    activations that were ALREADY rounded to BF16, the kernel must agree to FP32
//    reassociation only (<1e-4 relative), which separates implementation error
//    from the documented BF16 activation rounding;
//  * model-sized shapes against the DSL MT kernel and the reference GEMM;
//  * stream ordering and lifetime: several shapes dispatched back-to-back from ONE
//    compiled instance, an overwrite of a previously written result, a deferred
//    commit, and the residual epilogue with `y` aliasing the residual buffer;
//  * the extension is destroyed only after its dispatches completed.
//
// The same file also covers the SEPARATE CUDA native Tile IR FP8 GEMM
// (qwen/cuda_tile_gemm.h): its device-free contract, its fail-closed answer on
// every backend that cannot serve it, and - only when the process opted in with
// LUISA_CUDA_TILE_IR=1 - the typed-FP8 differential itself. When the opt-in is
// absent that arm prints a SKIP line and every other arm is unchanged.
#include "qwen_device_test_utils.h"

#include "inference/common/kernels/cuda_tile_gemm.h"
#include "inference/common/kernels/dsl_ops.h"
#include "inference/common/kernels/cuda_native_gemm.h"
#include "inference/common/kernels/vk_coopmat_gemm.h"
#include <luisa/backends/ext/vk_extension_ext.h>

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>

#include <algorithm>
#include <cmath>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen::dsl;
using namespace qwen_test;

namespace {

constexpr uint32_t kGroup = 64u;

// Tolerances. The synthetic data here is cancellation-dominated on purpose (the
// weights are ~3e-5 and the activations are O(1)), so an ELEMENT-WISE relative
// test says nothing: two different FP32 summation orders already disagree by 1e-4
// of an output whose magnitude is 1e-4 of its summands. Both gates below are
// therefore normalized by the largest reference element and its RMS, which is the
// well-conditioned part of the output - the same metric the prefill-GEMM benchmark
// reports.
//
//  * kOracleTol: agreement with the SAME activations already rounded to BF16,
//    i.e. accumulation order only. Measured max|d|/max|ref| = 1.4e-6, so 1e-4 is
//    a tight gate that fails on any decode, indexing or fragment-layout error.
//  * kFp32Tol: the documented deviation from the FP32-activation reference, which
//    is the single BF16 rounding of the activation at the shared-tile boundary.
//    Worst measured on this data is 4.7e-2 (K = 9216); 1e-1 leaves a factor 2.
//    On the real model the prefill is greedy-id identical (see
//    docs/examples/example_qwen.md).
constexpr float kOracleTol = 1e-4f;
constexpr float kFp32Tol = 1e-1f;

[[nodiscard]] float bf16_round(float v) noexcept {
    return host_bf16_bits_to_f32(host_f32_to_bf16_bits(v));
}

// Cancellation-robust agreement check that always prints its metric.
[[nodiscard]] bool check_agreement(luisa::span<const float> got, luisa::span<const float> want,
                                   float tol, const char *name) {
    if (got.size() != want.size()) {
        check(false, name, luisa::string{"size mismatch: got "} +
                               std::to_string(got.size()).c_str() + " want " +
                               std::to_string(want.size()).c_str());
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
    check(rel_max <= tol, name,
          luisa::format("max|d|/max|ref| {:.3e} (tol {:.0e}), rms ratio {:.3e}, worst index {} "
                        "device {:.9g} reference {:.9g}",
                        rel_max, tol, rel_rms, worst, got[worst], want[worst]));
    return rel_max <= tol;
}

// The generated translation unit carries ONE kernel per Q8_0 realization, each
// behind its own `#if QN_Q8 == ...` guard, so NVRTC compiles exactly one of them.
// A text assertion about "the kernel" therefore has to look at the text NVRTC
// really sees: this drops the arms `q8` disables (guard/`#endif` sentinels are
// `#if QN_Q8 == ...` and `#endif// QN_Q8 == ...` with the SAME condition text).
[[nodiscard]] luisa::string q8_effective_source(luisa::string_view text, uint32_t q8) {
    luisa::string out;
    size_t begin = 0u;
    bool dropping = false;
    luisa::string dropped_condition;
    while (begin <= text.size()) {
        auto end = text.find('\n', begin);
        if (end == luisa::string_view::npos) { end = text.size(); }
        auto line = text.substr(begin, end - begin);
        begin = end + 1u;
        auto starts_with = [&](luisa::string_view prefix) {
            return line.size() >= prefix.size() && line.substr(0u, prefix.size()) == prefix;
        };
        if (!dropping && starts_with("#if QN_Q8 ==")) {
            auto condition = luisa::string{line.substr(4u)};// after "#if "
            auto enabled = false;
            for (auto needle = condition.find("QN_Q8 == ");
                 needle != luisa::string::npos;
                 needle = condition.find("QN_Q8 == ", needle + 1u)) {
                // "QN_Q8 == " is nine characters, so the value is the NEXT one.
                const auto digit = needle + 9u < condition.size() ? condition[needle + 9u] : '\0';
                if (digit == static_cast<char>('0' + static_cast<int>(q8))) { enabled = true; }
            }
            if (!enabled) {
                dropping = true;
                dropped_condition = condition;
                continue;
            }
        } else if (dropping && starts_with("#endif// ")) {
            if (line.substr(9u) == dropped_condition) {
                dropping = false;
                dropped_condition.clear();
                continue;
            }
        }
        if (!dropping) {
            out.append(line);
            out.append("\n");
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. device-free contract

void test_contract() {
    QwenNativeGemmConfig cfg{};
    check(validate_qwen_native_gemm_config(cfg).ok(), "native gemm default tiling accepted");
    check(cfg.block() == 256u && cfg.warps == 8u, "native gemm default is 8 warps / 256 threads");

    {
        auto bad = cfg;
        bad.block_k = 16u;
        check(!validate_qwen_native_gemm_config(bad).ok(), "native gemm refuses a 16-wide k step");
    }
    {
        auto bad = cfg;
        bad.block_m = 96u;// 96 % 64 != 0 with 8 warps / 2 n-warps
        check(!validate_qwen_native_gemm_config(bad).ok(),
              "native gemm refuses a block tile the warp grid cannot cover");
    }
    {
        auto bad = cfg;
        bad.warps = 3u;
        check(!validate_qwen_native_gemm_config(bad).ok(), "native gemm refuses an odd warp count");
    }
    {
        // The 64x64/4-warp tile is a valid alternative configuration (the measured
        // small-M arm), so it must pass the same validator.
        QwenNativeGemmConfig alt{};
        alt.block_m = 64u;
        alt.block_n = 64u;
        alt.block_k = 32u;
        alt.warps = 4u;
        check(validate_qwen_native_gemm_config(alt).ok(), "native gemm accepts the 64x64x32/4-warp tile");
    }

    check(qwen_native_gemm_supported_format(QwenWeightFormat::bf16),
          "native gemm supports bf16 weights");
    check(qwen_native_gemm_supported_format(QwenWeightFormat::fp8_e4m3),
          "native gemm supports fp8 E4M3 weights (widened into the shared tile)");
    check(validate_qwen_native_gemm_shape(16u, 1024u, 2560u, QwenWeightFormat::fp8_e4m3).ok(),
          "native gemm shape gate accepts the fp8 model geometry");
    check(!validate_qwen_native_gemm_shape(16u, 1024u, 2558u, QwenWeightFormat::fp8_e4m3).ok(),
          "native gemm shape gate refuses fp8 K % 4 != 0 (a packed word would straddle a row)");
    check(!validate_qwen_native_gemm_shape(16u, 1024u, 2560u, QwenWeightFormat::fp8_e4m3, 62u).ok(),
          "native gemm shape gate refuses an fp8 scale group that is not a multiple of 4");
    check(!validate_qwen_native_gemm_shape(16u, 1024u, 2559u, QwenWeightFormat::bf16).ok(),
          "native gemm shape gate refuses an odd K (packed-word ABI)");
    check(!validate_qwen_native_gemm_shape(16u, 0u, 2560u, QwenWeightFormat::bf16).ok(),
          "native gemm shape gate refuses N = 0");
    check(validate_qwen_native_gemm_shape(16u, 1024u, 2560u, QwenWeightFormat::bf16).ok(),
          "native gemm shape gate accepts the model geometry");
    check(validate_qwen_native_gemm_shape(0u, 1024u, 2560u, QwenWeightFormat::bf16).ok(),
          "native gemm shape gate accepts M = 0 (empty dispatch)");

    {
        auto plan = plan_qwen_native_gemm_dispatch(1024u, 9216u, 2560u, cfg);
        check(plan.ok(), "native gemm plan M=1024 N=9216");
        check(plan.ok() && plan.value->blocks_x == 8u && plan.value->blocks_y == 144u &&
                  plan.value->threads_x == 8u * 256u && plan.value->blocks == 8u * 144u,
              "native gemm plan tiles M by 128 and N by 64");
    }
    {
        auto plan = plan_qwen_native_gemm_dispatch(0u, 9216u, 2560u, cfg);
        check(plan.ok() && plan.value->empty(), "native gemm plan with M = 0 is empty");
    }
    {
        auto plan = plan_qwen_native_gemm_dispatch(17u, 33u, 8u, cfg);
        check(plan.ok() && plan.value->blocks_x == 1u && plan.value->blocks_y == 1u,
              "native gemm plan covers a ragged M=17 N=33 K=8 in one block");
    }

    // The measured selection rule (narrow N keeps the DSL MT kernel).
    check(qwen_native_gemm_min_rows == 16u, "native gemm row floor is 16");
    check(!qwen_native_gemm_prefers_columns(32u),
          "native gemm leaves N=32 to the DSL MT kernel (measured)");
    check(qwen_native_gemm_prefers_columns(1024u) && qwen_native_gemm_prefers_columns(9216u),
          "native gemm takes N>=256");

    // Generated source: the tiling is baked in and there is exactly one kernel.
    {
        auto source = qwen_native_gemm_cuda_source(cfg, false);
        // One `__global__` per Q8_0 arm is in the TEMPLATE; QN_Q8 selects which
        // survive the preprocessor, and this is the text NVRTC really compiles.
        const auto effective = q8_effective_source(source, 0u);
        const auto count = [&](luisa::string_view needle) {
            size_t n = 0u;
            for (auto pos = effective.find(needle); pos != luisa::string::npos;
                 pos = effective.find(needle, pos + needle.size())) {
                n++;
            }
            return n;
        };
        check(count("__global__") == 1u,
              "the bf16 translation unit declares exactly one __global__ kernel");
        // The trailing space distinguishes the asm operand string from the same
        // text inside the sm_80 `#error` message.
        check(count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ") == 1u,
              "generated source issues m16n8k16 bf16 mma");
        check(count("cp.async") >= 2u, "generated source uses cp.async staged tiles");
        check(source.find("#define QN_BM 128\n") != luisa::string::npos &&
                  source.find("#define QN_BN 64\n") != luisa::string::npos &&
                  source.find("#define QN_BK 32\n") != luisa::string::npos &&
                  source.find("#define QN_BLOCK 256\n") != luisa::string::npos,
              "generated source carries the configured tiling");
        check(source.find("@") == luisa::string::npos, "generated source has no unsubstituted token");
        auto residual_source = qwen_native_gemm_cuda_source(cfg, true);
        check(residual_source.find("#define QN_RESIDUAL 1\n") != luisa::string::npos,
              "generated residual variant compiles the epilogue in");
        check(source.find("#define QN_RESIDUAL 0\n") != luisa::string::npos,
              "generated plain variant compiles the epilogue out");
        check(source.find("__CUDA_ARCH__ < 800") != luisa::string::npos,
              "generated source fails closed below sm_80");
        check(source.find("#define QN_FP8 0\n") != luisa::string::npos,
              "the bf16 source compiles the FP8 staging out");
        auto fp8_source = qwen_native_gemm_cuda_source(cfg, false, QwenWeightFormat::fp8_e4m3);
        check(fp8_source.find("#define QN_FP8 1\n") != luisa::string::npos &&
                  fp8_source.find("#define QN_GROUP 64\n") != luisa::string::npos,
              "the fp8 source compiles the E4M3 widening and its scale group in");
        check(fp8_source.find("0x3C800000u") != luisa::string::npos,
              "the fp8 source decodes E4M3 with the branchless magic-constant identity");

    // ---- Q8_0 realizations (plan P0-1) --------------------------------------
    check(qwen_native_gemm_supported_format(QwenWeightFormat::q8_0),
          "native gemm supports q8_0 weights (int8 tensor cores / dp4a / widened)");
    check(!qwen_native_gemm_supported_format(QwenWeightFormat::w4),
          "native gemm still refuses w4 storage");
    check(validate_qwen_native_gemm_shape(16u, 1024u, 2560u, QwenWeightFormat::q8_0, 32u).ok(),
          "native gemm shape gate accepts the q8_0 model geometry");
    check(!validate_qwen_native_gemm_shape(16u, 1024u, 2560u, QwenWeightFormat::q8_0, 64u).ok(),
          "native gemm shape gate refuses a q8_0 group that is not the 32-block");
    check(!validate_qwen_native_gemm_shape(16u, 1024u, 2548u, QwenWeightFormat::q8_0, 32u).ok(),
          "native gemm shape gate refuses q8_0 K % 32 != 0 (a k step must be a whole block)");
    {
        bool ok = qwen_native_q8_mode_name(QwenNativeQ8Mode::dp4a) == luisa::string_view{"dp4a"} &&
                  qwen_native_q8_mode_name(QwenNativeQ8Mode::int8_mma) == luisa::string_view{"int8_mma"} &&
                  qwen_native_q8_mode_name(QwenNativeQ8Mode::bf16_widen) == luisa::string_view{"bf16_widen"};
        ok = ok && parse_qwen_native_q8_mode("auto").ok() &&
             *parse_qwen_native_q8_mode("auto").value == QwenNativeQ8Mode::automatic &&
             parse_qwen_native_q8_mode("bf16").ok() &&
             *parse_qwen_native_q8_mode("bf16").value == QwenNativeQ8Mode::bf16_widen &&
             parse_qwen_native_q8_mode("dp4a").ok() &&
             *parse_qwen_native_q8_mode("dp4a").value == QwenNativeQ8Mode::dp4a &&
             parse_qwen_native_q8_mode("int8").ok() &&
             *parse_qwen_native_q8_mode("int8").value == QwenNativeQ8Mode::int8_mma;
        ok = ok && !parse_qwen_native_q8_mode("fp8").ok() &&
             !parse_qwen_native_q8_mode("").ok();
        check(ok, "q8 realization names and the CLI parser round-trip");
    }
    check(qwen_native_gemm_entry_name(QwenWeightFormat::q8_0, QwenNativeQ8Mode::int8_mma) ==
                  luisa::string_view{"qwen_native_gemm_q8_i8mma"} &&
              qwen_native_gemm_entry_name(QwenWeightFormat::q8_0, QwenNativeQ8Mode::dp4a) ==
                  luisa::string_view{"qwen_native_gemm_q8_dp4a"} &&
              qwen_native_gemm_entry_name(QwenWeightFormat::q8_0, QwenNativeQ8Mode::bf16_widen) ==
                  luisa::string_view{"qwen_native_gemm_q8_widen"},
          "each q8 realization has its own entry point");
    check(qwen_native_gemm_entry_name(QwenWeightFormat::q8_0, QwenNativeQ8Mode::automatic).empty(),
          "the automatic q8 request names no single kernel");
    {
        // The three generated sources: each bakes in ITS realization, the widening
        // arm reuses the BF16 m16n8k16 mma, the int8 arm issues the s8 m16n8k32 mma
        // over cp.async weight words with the butterfly amax reduction, and the dp4a
        // arm issues dp4a.s32.s32.
        auto cfg_widen = cfg;
        cfg_widen.q8_mode = QwenNativeQ8Mode::bf16_widen;
        auto src_widen = qwen_native_gemm_cuda_source(cfg_widen, false, QwenWeightFormat::q8_0);
        auto cfg_mma = cfg;
        cfg_mma.q8_mode = QwenNativeQ8Mode::int8_mma;
        auto src_mma = qwen_native_gemm_cuda_source(cfg_mma, false, QwenWeightFormat::q8_0);
        auto cfg_dp = cfg;
        cfg_dp.q8_mode = QwenNativeQ8Mode::dp4a;
        auto src_dp = qwen_native_gemm_cuda_source(cfg_dp, false, QwenWeightFormat::q8_0);
        const auto count = [](const luisa::string &text, luisa::string_view needle) {
            size_t n = 0u;
            for (auto pos = text.find(needle); pos != luisa::string::npos;
                 pos = text.find(needle, pos + needle.size())) {
                n++;
            }
            return n;
        };
        // The text NVRTC really compiles for each arm: the other two arms are
        // preprocessed out, so an assertion about "the kernel" means the one that runs.
        const auto widen_eff = q8_effective_source(src_widen, 1u);
        const auto mma_eff = q8_effective_source(src_mma, 2u);
        const auto dp_eff = q8_effective_source(src_dp, 3u);
        check(src_widen.find("#define QN_Q8 1\n") != luisa::string::npos &&
                  src_widen.find("#define QN_GROUP 32\n") != luisa::string::npos &&
                  src_widen.find("qwen_native_gemm_q8_widen") != luisa::string::npos &&
                  src_widen.find("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ") !=
                      luisa::string::npos,
              "the q8 bf16_widen source reuses the BF16 m16n8k16 mma with the 32-block group");
        check(src_mma.find("#define QN_Q8 2\n") != luisa::string::npos &&
                  src_mma.find("qwen_native_gemm_q8_i8mma") != luisa::string::npos &&
                  src_mma.find("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 ") !=
                      luisa::string::npos &&
                  // The dp4a/mma CALL SITES are what distinguishes the kernels: the asm helpers
                  // themselves live in the shared int8 helper block and compile into every q8 arm.
                  mma_eff.find("qn_mma_i8(d, a[mi], b[ni]);") != luisa::string::npos &&
                  mma_eff.find("qn_dp4a(av[") == luisa::string::npos,
              "the q8 int8_mma source issues the s8 m16n8k32 mma and no dp4a");
        check(src_mma.find("cp.async.cg.shared.global") != luisa::string::npos &&
                  src_mma.find("shfl.sync.bfly.b32") != luisa::string::npos &&
                  src_mma.find("ldmatrix.sync.aligned.m8n8.x4") != luisa::string::npos,
              "the q8 int8_mma source stages weights by cp.async and reduces amax by butterfly "
              "shuffles");
        check(src_dp.find("#define QN_Q8 3\n") != luisa::string::npos &&
                  src_dp.find("qwen_native_gemm_q8_dp4a") != luisa::string::npos &&
                  src_dp.find("dp4a.s32.s32") != luisa::string::npos &&
                  dp_eff.find("qn_dp4a(av[") != luisa::string::npos &&
                  dp_eff.find("qn_mma_i8(d, a[mi], b[ni]);") == luisa::string::npos,
              "the q8 dp4a source issues dp4a.s32.s32 and no int8 mma");
        check(count(widen_eff, "__global__") == 1u && count(mma_eff, "__global__") == 1u &&
                  count(dp_eff, "__global__") == 1u,
              "each q8 source declares exactly one __global__ kernel");
        check(src_widen.find("@") == luisa::string::npos &&
                  src_mma.find("@") == luisa::string::npos &&
                  src_dp.find("@") == luisa::string::npos,
              "the q8 sources have no unsubstituted token");
        check(qwen_native_gemm_cuda_source(cfg, false, QwenWeightFormat::q8_0).empty(),
              "the automatic q8 request has no single kernel (it is a host-side choice)");
        // BF16/FP8 storage is unaffected by the selector.
        auto cfg_bf16_nonauto = cfg;
        cfg_bf16_nonauto.q8_mode = QwenNativeQ8Mode::dp4a;
        check(qwen_native_gemm_cuda_source(cfg_bf16_nonauto, false, QwenWeightFormat::bf16)
                      .find("#define QN_Q8 0\n") != luisa::string::npos,
              "a bf16 source ignores the q8 selector");
    }
    {
        // The dp4a realization is a FIXED 64-row tile, so its plan tiles M by 64
        // while every other realization tiles by block_m.
        auto mma_plan = plan_qwen_native_gemm_dispatch(130u, 256u, 2560u, cfg,
                                                       QwenNativeQ8Mode::int8_mma);
        auto dp_plan = plan_qwen_native_gemm_dispatch(130u, 256u, 2560u, cfg, QwenNativeQ8Mode::dp4a);
        check(mma_plan.ok() && mma_plan.value->blocks_x == 2u,
              "the int8_mma plan tiles M by block_m (128)");
        check(dp_plan.ok() && dp_plan.value->blocks_x == 3u,
              "the dp4a plan tiles M by its fixed 64 rows");
        check(qwen_native_gemm_row_tile(cfg, QwenNativeQ8Mode::dp4a) == 64u &&
                  qwen_native_gemm_row_tile(cfg, QwenNativeQ8Mode::int8_mma) == cfg.block_m,
              "qwen_native_gemm_row_tile reports each realization's row tile");
    }
    check(qwen_native_q8_dp4a_max_rows == 64u,
          "the automatic q8 rule keeps dp4a for rows <= 64 (llama.cpp's MMQ boundary)");
    }
}

// ---------------------------------------------------------------------------
// 1b. device-free contract of the SHAPE-SPECIALIZED DISPATCH TABLES (plan P2-4)
// ---------------------------------------------------------------------------
// The tables are the measured policy, so they are pinned HERE, on the host, without
// a device: every row must be a legal tiling and the shape rule must answer exactly
// the rows the measurements selected. A drift in the rule changes which kernel runs
// for the model's projections, which no device run would attribute to the rule.
void test_dispatch_tables() {
    using F = QwenWeightFormat;
    const auto pinned = [](F f) {
        return qwen_native_gemm_bucket_override(f) < qwen_native_gemm_tuning_table(f).size();
    };
    // Every index the rule can answer is inside the format's table.
    {
        bool all_valid = true;
        for (auto f : {F::bf16, F::q8_0, F::fp8_e4m3}) {
            const auto table = qwen_native_gemm_tuning_table(f);
            all_valid = all_valid && !table.empty();
            for (uint64_t m : {0ull, 1ull, 16ull, 32ull, 33ull, 64ull, 128ull, 129ull, 256ull,
                               257ull, 1024ull, 4096ull}) {
                for (uint64_t n : {32ull, 256ull, 1024ull, 2560ull, 2561ull, 4096ull, 9216ull}) {
                    for (uint64_t k : {32ull, 2560ull, 9216ull}) {
                        all_valid = all_valid && qwen_native_gemm_tile_index_for(f, m, n, k) <
                                                     table.size();
                    }
                }
            }
        }
        check(all_valid,
              "qwen_native_gemm_tile_index_for always answers a legal row of the format's table");
    }
    // BF16: four rows, the measured geometries, every one legal.
    {
        const auto table = qwen_native_gemm_tuning_table(F::bf16);
        check(table.size() == 4u, "the bf16 tuning table has the four measured tiles");
        bool legal = true;
        for (auto i = 0u; i < table.size(); i++) {
            legal = legal && validate_qwen_native_gemm_config(table[i].cfg).ok();
            legal = legal && table[i].name != nullptr && table[i].name[0] != '\0';
        }
        check(legal, "every bf16 tuning-table tile passes validate_qwen_native_gemm_config");
        check(table.size() == 4u &&
                  luisa::string_view{table[0].name} == "default_128x64" &&
                  table[0].cfg.block_m == 128u && table[0].cfg.block_n == 64u &&
                  table[0].cfg.block_k == 32u && table[0].cfg.warps == 8u &&
                  luisa::string_view{table[1].name} == "wide_64x128" &&
                  table[1].cfg.block_m == 64u && table[1].cfg.block_n == 128u &&
                  table[1].cfg.warps == 8u &&
                  luisa::string_view{table[2].name} == "med_64x64" &&
                  table[2].cfg.block_m == 64u && table[2].cfg.block_n == 64u &&
                  table[2].cfg.warps == 4u &&
                  luisa::string_view{table[3].name} == "small_32x128" &&
                  table[3].cfg.block_m == 32u && table[3].cfg.block_n == 128u &&
                  table[3].cfg.warps == 4u,
              "the bf16 table is default_128x64 / wide_64x128 / med_64x64 / small_32x128");
    }
    // BF16 shape rule: M = 16/64/128/1024 across N = 1024/2560/9216.
    if (!pinned(F::bf16)) {
        struct Case { uint64_t m, n; uint32_t want; const char *why; };
        const Case cases[] = {
            {16u, 1024u, 3u, "bf16 M=16 N=1024 takes the 32x128 tile (one m16 fragment row set)"},
            {16u, 2560u, 3u, "bf16 M=16 N=2560 takes the 32x128 tile"},
            {16u, 9216u, 3u, "bf16 M=16 N=9216 takes the 32x128 tile"},
            {64u, 1024u, 3u, "bf16 M=64 N=1024 takes the 32x128 tile"},
            {64u, 2560u, 3u, "bf16 M=64 N=2560 takes the 32x128 tile"},
            {64u, 9216u, 2u, "bf16 M=64 N=9216 takes the 64x64 tile"},
            {128u, 1024u, 3u, "bf16 M=128 N=1024 takes the 32x128 tile"},
            {128u, 2560u, 3u, "bf16 M=128 N=2560 takes the 32x128 tile"},
            {128u, 9216u, 0u, "bf16 M=128 N=9216 takes the 128x64 default tile"},
            {1024u, 1024u, 0u, "bf16 M=1024 N=1024 keeps the 128x64 default tile"},
            {1024u, 2560u, 1u, "bf16 M=1024 N=2560 takes the 64x128 tile"},
            {1024u, 9216u, 1u, "bf16 M=1024 N=9216 takes the 64x128 tile"},
        };
        for (const auto &c : cases) {
            const auto idx = qwen_native_gemm_tile_index_for(F::bf16, c.m, c.n, 2560u);
            check(idx == c.want, c.why, luisa::format("row {} (expected {})", idx, c.want));
        }
    }
    // Q8_0 and FP8 E4M3: three rows (no 32x128 - it was measured on BF16 only).
    {
        for (auto f : {F::q8_0, F::fp8_e4m3}) {
            const auto table = qwen_native_gemm_tuning_table(f);
            bool legal = table.size() == 3u;
            for (auto i = 0u; i < table.size(); i++) {
                legal = legal && validate_qwen_native_gemm_config(table[i].cfg).ok() &&
                        luisa::string_view{table[i].name} != "";
            }
            legal = legal && luisa::string_view{table[0].name} == "default_128x64" &&
                    luisa::string_view{table[1].name} == "wide_64x128" &&
                    luisa::string_view{table[2].name} == "med_64x64";
            check(legal, "the q8_0 / fp8 tuning tables are the three measured tiles and every "
                         "one of them is legal",
                  luisa::string{qwen_weight_format_name(f)});
        }
        check(qwen_native_gemm_tuning_table(F::w4).empty(),
              "a format with no realization has no tuning table");
    }
    if (!pinned(F::q8_0)) {
        struct Case { uint64_t m, n; uint32_t want; const char *why; };
        const Case cases[] = {
            {16u, 2560u, 2u, "q8_0 M=16 N=2560 takes the 64x64 tile"},
            {128u, 2560u, 2u, "q8_0 M=128 N=2560 takes the 64x64 tile"},
            {1024u, 2560u, 0u, "q8_0 M=1024 N=2560 takes the 128x64 default tile"},
            {16u, 9216u, 1u, "q8_0 M=16 N=9216 takes the 64x128 tile"},
            {128u, 9216u, 0u, "q8_0 M=128 N=9216 takes the 128x64 default tile"},
            {1024u, 9216u, 0u, "q8_0 M=1024 N=9216 takes the 128x64 default tile"},
        };
        for (const auto &c : cases) {
            const auto idx = qwen_native_gemm_tile_index_for(F::q8_0, c.m, c.n, 2560u);
            check(idx == c.want, c.why, luisa::format("row {} (expected {})", idx, c.want));
        }
    }
    if (!pinned(F::fp8_e4m3)) {
        struct Case { uint64_t m, n; uint32_t want; const char *why; };
        const Case cases[] = {
            {16u, 9216u, 1u, "fp8 M=16 N=9216 takes the 64x128 tile"},
            {16u, 1024u, 0u, "fp8 M=16 N=1024 keeps the 128x64 default tile"},
            {128u, 1024u, 2u, "fp8 M=128 N=1024 takes the 64x64 tile"},
            {256u, 1024u, 2u, "fp8 M=256 N=1024 takes the 64x64 tile"},
            {512u, 1024u, 0u, "fp8 M=512 N=1024 keeps the 128x64 default tile"},
            // The measured rule's `(m <= 128 || n <= 1024)` disjunct puts the 128-row
            // boundary itself in the narrow-N bucket, so M=128 N=2560 takes the 64x64
            // tile instead of the default one.
            {128u, 2560u, 2u, "fp8 M=128 N=2560 takes the 64x64 tile (the 128-row boundary "
                              "belongs to the narrow bucket)"},
            {1024u, 9216u, 0u, "fp8 M=1024 N=9216 keeps the 128x64 default tile"},
        };
        for (const auto &c : cases) {
            const auto idx = qwen_native_gemm_tile_index_for(F::fp8_e4m3, c.m, c.n, 2560u);
            check(idx == c.want, c.why, luisa::format("row {} (expected {})", idx, c.want));
        }
    }
    // Fused SwiGLU tiles: two rows (128x64x32/8 warps and 64x64x32/4 warps).
    {
        check(qwen_native_gemm_swiglu_config().block_m == 128u &&
                  qwen_native_gemm_swiglu_config().block_n == 64u &&
                  qwen_native_gemm_swiglu_config().warps == 8u,
              "the shipped fused SwiGLU tile is 128x64x32 with 8 warps");
        const auto q8_rule = [](uint64_t m) { return (m <= 64u || m >= 256u) ? 1u : 0u; };
        const auto bf16_rule = [](uint64_t m) { return m <= 64u ? 1u : 0u; };
        bool ok = true;
        for (uint64_t m : {16ull, 32ull, 64ull, 65ull, 128ull, 255ull, 256ull, 1024ull}) {
            ok = ok && qwen_native_gemm_swiglu_tile_index_for(F::q8_0, m) == q8_rule(m) &&
                 qwen_native_gemm_swiglu_tile_index_for(F::bf16, m) == bf16_rule(m) &&
                 qwen_native_gemm_swiglu_tile_index_for(F::fp8_e4m3, m) == bf16_rule(m);
        }
        check(ok, "the fused SwiGLU rule selects the 64x64 tile for a small M (and, for q8_0, "
                  "for a large one)");
    }
    // ---- VULKAN cooperative-matrix table ---------------------------------------
    {
        const auto bf16 = qwen_vk_gemm_tuning_table(F::bf16);
        check(bf16.size() == 3u, "the vk bf16 tuning table has the three measured tiles");
        bool legal = true;
        for (auto i = 0u; i < bf16.size(); i++) {
            legal = legal && validate_qwen_vk_coopmat_config(bf16[i].cfg).ok();
        }
        legal = legal && luisa::string_view{bf16[0].name} == "default_64x64" &&
                bf16[0].cfg.block_m == 64u && bf16[0].cfg.block_n == 64u &&
                bf16[0].cfg.warps == 4u &&
                luisa::string_view{bf16[1].name} == "small_32x64" &&
                bf16[1].cfg.block_m == 32u && bf16[1].cfg.block_n == 64u &&
                bf16[1].cfg.warps == 2u &&
                luisa::string_view{bf16[2].name} == "wide_64x128" &&
                bf16[2].cfg.block_m == 64u && bf16[2].cfg.block_n == 128u &&
                bf16[2].cfg.warps == 8u;
        check(legal, "every vk bf16 tuning-table tile is legal and is the measured geometry");
        for (auto f : {F::q8_0, F::fp8_e4m3}) {
            const auto table = qwen_vk_gemm_tuning_table(f);
            check(table.size() == 1u && validate_qwen_vk_coopmat_config(table[0].cfg).ok() &&
                      luisa::string_view{table[0].name} == "default_64x64",
                  "the vk 8-bit tuning table has one legal default row",
                  luisa::string{qwen_weight_format_name(f)});
            check(qwen_vk_gemm_tile_index_for(f, 16u, 9216u, 2560u) == 0u &&
                      qwen_vk_gemm_tile_index_for(f, 256u, 9216u, 2560u) == 0u,
                  "every vk 8-bit shape keeps the default tile");
        }
        check(qwen_vk_gemm_tuning_table(F::w4).empty(),
              "a format with no vk realization has no tuning table");
        if (qwen_vk_gemm_bucket_override(F::bf16) == bf16.size()) {
            const auto idx = [](uint64_t m, uint64_t n) {
                return qwen_vk_gemm_tile_index_for(F::bf16, m, n, 2560u);
            };
            check(idx(16u, 4096u) == 1u,
                  "vk bf16 M=16 N=4096 takes the 32x64 tile (twice the workgroups)");
            check(idx(128u, 4096u) == 2u && idx(256u, 4096u) == 0u,
                  "vk bf16 M=128 N=4096 takes the 64x128 tile; M=256 keeps 64x64");
            check(idx(16u, 1024u) == 0u && idx(128u, 1024u) == 0u && idx(1024u, 9216u) == 0u,
                  "every other vk bf16 shape keeps the 64x64 default tile");
        }
        // Pinned rows: an index and a row name both resolve, and a typo is ignored.
        check(qwen_native_gemm_bucket_override(F::w4) == 0u &&
                  qwen_vk_gemm_bucket_override(F::w4) == 0u,
              "a format with no table pins nothing (an empty table answers size 0)");
    }
}

// ---------------------------------------------------------------------------
// helpers shared by the device cases
// ---------------------------------------------------------------------------
struct Sample {
    uint32_t m{0}, n{0}, k{0};
    luisa::vector<float> x;// [m, k] FP32
    luisa::vector<float> x_bf16;// the same activations, already BF16-rounded
    luisa::vector<uint32_t> words;// [n, k] packed BF16, 2 codes per word
    luisa::vector<float> scales;// unused by the BF16 realization
    luisa::vector<float> residual;// [m, n]
};

Sample make_sample(Rng &rng, uint32_t m, uint32_t n, uint32_t k) {
    Sample s;
    s.m = m;
    s.n = n;
    s.k = k;
    s.x.resize(size_t(m) * k);
    rng.fill(s.x, -1.f, 1.f);
    s.x_bf16.resize(s.x.size());
    for (size_t i = 0; i < s.x.size(); i++) { s.x_bf16[i] = bf16_round(s.x[i]); }
    s.words.resize(size_t(n) * k / 2u);
    for (auto &w : s.words) {
        // Same construction as the GEMV/GEMM suite: distinct BF16 codes per lane,
        // exponent 0x70 so every code is a normal, non-tiny value.
        const uint32_t lo = 0x3800u | (rng.next() & 0xffu) | ((rng.next() & 1u) << 15u);
        const uint32_t hi = 0x3800u | (rng.next() & 0xffu) | ((rng.next() & 1u) << 15u);
        w = lo | (hi << 16u);
    }
    s.scales.assign(1u, 0.f);
    s.residual.resize(size_t(m) * n);
    rng.fill(s.residual, -0.5f, 0.5f);
    return s;
}

// Dispatch one native GEMM into `y` (already uploaded) inside `stream`.
bool dispatch_native(Stream &stream, QwenNativeGemm &gemm, const Sample &s, bool residual,
                     Buffer<float> &bx, Buffer<uint32_t> &bw, Buffer<float> &bs,
                     Buffer<float> &br, Buffer<float> &by, const char *name) {
    auto command = gemm.build_dispatch(residual, bx.view(), bw.view(), bs.view(), br.view(),
                                       by.view(), s.m, s.n, s.k);
    if (command == nullptr) {
        check(false, name, "build_dispatch returned no command");
        return false;
    }
    stream << std::move(command) << synchronize();
    return true;
}

// Run the reference DSL GEMM (one thread per output) on the device: it is the
// FP32-activation oracle the engine's fallback path uses, and (fed the already
// BF16-rounded activations) the exactness oracle of the tensor-core kernel.
luisa::vector<float> run_dsl_gemm(Device &dev, Stream &stream, QwenWeightFormat format,
const Sample &s, luisa::span<const float> x, bool residual,
uint32_t group = kGroup) {
    auto bx = upload(dev, stream, luisa::vector<float>{x.begin(), x.end()});
    auto bw = upload(dev, stream, s.words);
    auto bs = upload(dev, stream, s.scales);
    auto br = upload(dev, stream, s.residual);
    auto by = dev.create_buffer<float>(size_t(s.m) * s.n);
    auto shader = dev.compile(make_qwen_gemm_kernel(
        format, residual ? QwenMatmulEpilogue::residual : QwenMatmulEpilogue::none));
    auto plan = plan_qwen_gemm_dispatch(s.m, s.n, s.k);
    if (!plan.ok()) { return {}; }
    luisa::vector<float> out;
    stream << shader(bx, bw, bs, br, by, s.m, s.n, s.k, group, plan.value->padded_cols)
     .dispatch(plan.value->total_x, plan.value->total_y)
     << synchronize();
    out = download(stream, by, size_t(s.m) * s.n);
    return out;
}

// ---------------------------------------------------------------------------
// 2. ragged differential vs the CPU oracle, both epilogues
// ---------------------------------------------------------------------------
void test_ragged(QwenNativeGemm &gemm, Device &dev, Stream &stream, Rng &rng) {
    struct Shape { uint32_t m, n, k; };
    const Shape shapes[] = {
        {16u, 256u, 2560u},// the smallest row count the accelerator takes
        {17u, 256u, 8u},   // ragged M and a K below one k step
        {31u, 257u, 40u},  // ragged N, K not a multiple of the 32-element step
        {64u, 256u, 72u},  // ragged K (8-aligned, not 32-aligned)
        {65u, 259u, 12u},  // K % 8 != 0 -> the 4-byte cp.async path
        {129u, 256u, 64u}, // two M blocks, the second ragged
        {16u, 1024u, 96u},
    };
    for (const auto &shape : shapes) {
        auto s = make_sample(rng, shape.m, shape.n, shape.k);
        for (bool residual : {false, true}) {
            auto bx = upload(dev, stream, s.x);
            auto bw = upload(dev, stream, s.words);
            auto bs = upload(dev, stream, s.scales);
            auto br = upload(dev, stream, s.residual);
            auto by = dev.create_buffer<float>(size_t(s.m) * s.n);
            luisa::string name = luisa::format("native gemm M={} N={} K={} {}", s.m, s.n, s.k,
                                               residual ? "residual" : "plain");
            if (!dispatch_native(stream, gemm, s, residual, bx, bw, bs, br, by, name.c_str())) {
                continue;
            }
            auto got = download(stream, by, size_t(s.m) * s.n);
            auto dev_ref = run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s, s.x, residual);
            // 1) implementation exactness: same activations, already BF16.
            auto bx_bf = upload(dev, stream, s.x_bf16);
            auto by_bf = dev.create_buffer<float>(size_t(s.m) * s.n);
            luisa::vector<float> got_bf;
            luisa::vector<float> oracle;
            if (dispatch_native(stream, gemm, s, residual, bx_bf, bw, bs, br, by_bf,
                                "native gemm bf16-x dispatch")) {
                got_bf = download(stream, by_bf, size_t(s.m) * s.n);
                oracle = run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s, s.x_bf16, residual);
                check_agreement(got_bf, oracle, kOracleTol, (name + " vs bf16-x oracle").c_str());
            }
            // 2) the documented tolerance against the FP32-activation reference.
            check_agreement(got, dev_ref, kFp32Tol, (name + " vs fp32 dsl gemm").c_str());
            // 3) the independent CPU double oracle, for the small shapes only.
            if (size_t(s.m) * s.n * s.k <= 8u * 1000u * 1000u) {
                const auto res_span = residual ? luisa::span<const float>{s.residual}
                                               : luisa::span<const float>{};
                luisa::vector<float> cpu_ref;
                luisa::vector<float> cpu_ref_bf;
                const bool ok_ref = ref_qwen_matmul(QwenWeightFormat::bf16, s.x, s.words, s.scales,
                                                    res_span, residual, s.m, s.n, s.k, kGroup, cpu_ref).ok();
                const bool ok_ref_bf = ref_qwen_matmul(QwenWeightFormat::bf16, s.x_bf16, s.words,
                                                       s.scales, res_span, residual, s.m, s.n, s.k,
                                                       kGroup, cpu_ref_bf).ok();
                if (ok_ref && ok_ref_bf) {
                    check_agreement(got_bf, cpu_ref_bf, kOracleTol,
                                    (name + " vs bf16-x cpu oracle").c_str());
                    check_agreement(got, cpu_ref, kFp32Tol,
                                    (name + " vs fp32 cpu oracle").c_str());
                    // The DSL GEMM on the BF16-rounded activation must be the very
                    // same function the CPU oracle computes, so this pins the
                    // reference itself, not only the accelerator.
                    check_agreement(oracle, cpu_ref_bf, kOracleTol,
                                    (name + " dsl-on-bf16-x vs cpu oracle").c_str());
                } else {
                    check(false, (name + " cpu oracle").c_str(), "ref_qwen_matmul refused the shape");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. model-sized shapes vs the DSL MT and reference GEMMs
// ---------------------------------------------------------------------------
void test_model_shapes(QwenNativeGemm &gemm, Device &dev, Stream &stream, Rng &rng) {
    struct Shape { uint32_t m, n, k; };
    const Shape shapes[] = {
        {256u, 1024u, 2560u},
        {64u, 9216u, 2560u},
    };
    for (const auto &shape : shapes) {
        auto s = make_sample(rng, shape.m, shape.n, shape.k);
        auto bx = upload(dev, stream, s.x);
        auto bx_bf = upload(dev, stream, s.x_bf16);
        auto bw = upload(dev, stream, s.words);
        auto bs = upload(dev, stream, s.scales);
        auto br = upload(dev, stream, s.residual);
        auto by = dev.create_buffer<float>(size_t(s.m) * s.n);
        auto by_bf = dev.create_buffer<float>(size_t(s.m) * s.n);
        luisa::string name = luisa::format("native gemm model M={} N={} K={}", s.m, s.n, s.k);
        if (!dispatch_native(stream, gemm, s, false, bx, bw, bs, br, by, name.c_str())) { continue; }
        dispatch_native(stream, gemm, s, false, bx_bf, bw, bs, br, by_bf,
                        "native gemm model bf16-x dispatch");
        auto got = download(stream, by, size_t(s.m) * s.n);
        auto got_bf = download(stream, by_bf, size_t(s.m) * s.n);
        const auto dsl_all = run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s, s.x, false);
        const auto dsl_bf = run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s, s.x_bf16, false);
        check_agreement(got_bf, dsl_bf, kOracleTol, (name + " vs bf16-x dsl gemm").c_str());
        check_agreement(got, dsl_all, kFp32Tol, (name + " vs fp32 dsl gemm").c_str());
        // The weight-reusing MT kernel must agree with the tensor-core kernel to the
        // same documented tolerance (both consume the same packed buffer).
        QwenGemmMtConfig mt_cfg{};
        auto mt_shader = dev.compile(make_qwen35_gemm_mt_kernel(
            mt_cfg, QwenWeightFormat::bf16, QwenMatmulEpilogue::none));
        auto mt_plan = plan_qwen35_gemm_mt_dispatch(s.m, s.n, s.k, QwenWeightFormat::bf16, kGroup, mt_cfg);
        if (mt_plan.ok()) {
            auto by_mt = dev.create_buffer<float>(size_t(s.m) * s.n);
            stream << mt_shader(bx, bw, bs, br, by_mt, s.m, s.n, s.k, kGroup,
                                mt_plan.value->column_blocks)
                          .dispatch(mt_plan.value->total_x, mt_plan.value->total_y)
                   << synchronize();
            auto got_mt = download(stream, by_mt, size_t(s.m) * s.n);
            check_agreement(got, got_mt, kFp32Tol,
                            (name + " vs dsl mt gemm").c_str());
        } else {
            check(false, (name + " mt plan").c_str(), mt_plan.status.detail);
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. the SHAPE-SPECIALIZED TABLE in table mode (plan P2-4)
// ---------------------------------------------------------------------------
// One object, several tiles: every (M, N) below selects a DIFFERENT row of
// qwen_native_gemm_tuning_table(bf16), and each dispatch must match the BF16-activation
// oracle exactly like the single-tile arm does. This is what proves the table is
// actually dispatched per shape instead of one tile serving everything.
void test_table_tiles(QwenNativeGemm &gemm, Device &dev, Stream &stream, Rng &rng) {
    if (gemm.tile_count() <= 1u) {
        std::printf("SKIP: the shape-specialized GEMM table is off (LUISA_QWEN_CUDA_GEMM_TILE "
                    "pins one tile), so there is no multi-tile dispatch to compare; the "
                    "single-tile arms above already covered the kernel.\n");
        return;
    }
    check(gemm.table_mode() && gemm.tile_count() == 4u,
          "the default bf16 object compiled the four-row tuning table",
          luisa::format("{} tile(s), table mode {}", gemm.tile_count(),
                        gemm.table_mode() ? "on" : "off"));
    struct Shape { uint32_t m, n, k; };
    // Small K keeps the GPU work trivial; every N crosses a measured N boundary (1024 /
    // 2560 / 4096) and every M a measured M boundary (32 / 64 / 128 / 256).
    const Shape shapes[] = {
        {16u, 1024u, 64u},
        {16u, 4096u, 64u},
        {64u, 1024u, 64u},
        {64u, 4096u, 64u},
        {128u, 1024u, 64u},
        {128u, 4096u, 64u},
        {256u, 1024u, 64u},
        {256u, 2560u, 64u},
        {256u, 4096u, 64u},
    };
    luisa::vector<uint32_t> tiles;// distinct (block_m, block_n) pairs, packed for the report
    bool all_rows_legal = true;
    for (const auto &shape : shapes) {
        const auto &tile = gemm.tile_config_for(shape.m, shape.n, shape.k);
        all_rows_legal = all_rows_legal && validate_qwen_native_gemm_config(tile).ok();
        const auto key = tile.block_m * 1024u + tile.block_n;
        bool known = false;
        for (auto t : tiles) { known = known || t == key; }
        if (!known) { tiles.emplace_back(key); }
        auto s = make_sample(rng, shape.m, shape.n, shape.k);
        auto bx = upload(dev, stream, s.x_bf16);
        auto bw = upload(dev, stream, s.words);
        auto bs = upload(dev, stream, s.scales);
        auto br = upload(dev, stream, s.residual);
        auto by = dev.create_buffer<float>(size_t(s.m) * s.n);
        luisa::string name = luisa::format("native gemm table M={} N={} K={} tile {}x{}x{}",
                                           s.m, s.n, s.k, tile.block_m, tile.block_n,
                                           tile.block_k);
        if (!dispatch_native(stream, gemm, s, false, bx, bw, bs, br, by, name.c_str())) {
            continue;
        }
        auto got = download(stream, by, size_t(s.m) * s.n);
        auto oracle = run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s, s.x_bf16, false);
        if (oracle.empty()) {
            check(false, (name + " dsl oracle").c_str(), "the reference GEMM did not run");
            continue;
        }
        check_agreement(got, oracle, kOracleTol, (name + " vs bf16-x oracle").c_str());
    }
    check(all_rows_legal,
          "every table row tile_config_for() selects for these shapes is a legal tiling");
    check(tiles.size() == 4u,
          "the table-mode object dispatched all four table rows over the shape set",
          luisa::format("{} distinct tile(s): {}x{}, {}x{}, {}x{}, {}x{}", tiles.size(),
                        tiles.empty() ? 0u : tiles[0] / 1024u,
                        tiles.empty() ? 0u : tiles[0] % 1024u,
                        tiles.size() < 2u ? 0u : tiles[1] / 1024u,
                        tiles.size() < 2u ? 0u : tiles[1] % 1024u,
                        tiles.size() < 3u ? 0u : tiles[2] / 1024u,
                        tiles.size() < 3u ? 0u : tiles[2] % 1024u,
                        tiles.size() < 4u ? 0u : tiles[3] / 1024u,
                        tiles.size() < 4u ? 0u : tiles[3] % 1024u));
    // The single-tile accessors keep their documented meaning in table mode: `config()`
    // is the caller's (default) tiling, `tile_count()` the table size.
    check(gemm.config().block_m == 128u && gemm.config().block_n == 64u &&
              gemm.config().warps == 8u,
          "config() still reports the default 128x64x32/8-warp tiling in table mode");
    check(gemm.tile_config(0u).block_m == 128u && gemm.tile_config(1u).block_m == 64u &&
              gemm.tile_config(2u).block_m == 64u && gemm.tile_config(3u).block_m == 32u,
          "tile_config(idx) enumerates the compiled table rows in bucket order");
    check(gemm.tile_config(gemm.tile_count()).block_m == gemm.config().block_m,
          "tile_config() past the last row answers config() instead of reading out of range");
}

// ---------------------------------------------------------------------------
// 4. sequencing, overwrite, deferred commit and y/residual aliasing
// ---------------------------------------------------------------------------
void test_sequence_and_lifetime(QwenNativeGemm &gemm, Device &dev, Stream &stream, Rng &rng) {
    // Several shapes dispatched back-to-back from ONE compiled instance, in ONE
    // command list, interleaved with a DSL kernel: stream order must hold and no
    // dispatch may leak into another.
    const uint32_t m1 = 64u, n1 = 1024u, k1 = 2560u;
    const uint32_t m2 = 32u, n2 = 512u, k2 = 40u;
    auto s1 = make_sample(rng, m1, n1, k1);
    auto s2 = make_sample(rng, m2, n2, k2);
    auto bw1 = upload(dev, stream, s1.words);
    auto bs1 = upload(dev, stream, s1.scales);
    auto br1 = upload(dev, stream, s1.residual);
    auto bw2 = upload(dev, stream, s2.words);
    auto bs2 = upload(dev, stream, s2.scales);
    auto br2 = upload(dev, stream, s2.residual);
    auto bx1 = upload(dev, stream, s1.x);
    auto bx2 = upload(dev, stream, s2.x);
    auto by1 = dev.create_buffer<float>(size_t(m1) * n1);
    auto by2 = dev.create_buffer<float>(size_t(m2) * n2);
    {
        auto c1 = gemm.build_dispatch(false, bx1.view(), bw1.view(), bs1.view(), br1.view(),
                                      by1.view(), m1, n1, k1);
        auto c2 = gemm.build_dispatch(true, bx2.view(), bw2.view(), bs2.view(), br2.view(),
                                      by2.view(), m2, n2, k2);
        // Deferred commit: both commands are built and held, then submitted in one
        // list, so the launcher's packed argument buffers must outlive the build call.
        check(c1 != nullptr && c2 != nullptr, "native gemm builds two commands up front");
        auto list = CommandList::create(2u);
        if (c1 != nullptr) { list << std::move(c1); }
        if (c2 != nullptr) { list << std::move(c2); }
        stream << list.commit() << synchronize();
    }
    auto got1 = download(stream, by1, size_t(m1) * n1);
    auto got2 = download(stream, by2, size_t(m2) * n2);
    check_agreement(got1, run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s1, s1.x, false),
                    kFp32Tol, "native gemm sequence arm 1 (plain)");
    check_agreement(got2, run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s2, s2.x, true),
                    kFp32Tol, "native gemm sequence arm 2 (residual)");

    // Overwrite: a second dispatch into the same y must replace, not accumulate.
    {
        auto s3 = make_sample(rng, 16u, 256u, 2560u);
        auto bw3 = upload(dev, stream, s3.words);
        auto bs3 = upload(dev, stream, s3.scales);
        auto br3 = upload(dev, stream, s3.residual);
        auto bx3 = upload(dev, stream, s3.x);
        auto by3 = dev.create_buffer<float>(size_t(s3.m) * s3.n);
        dispatch_native(stream, gemm, s3, true, bx3, bw3, bs3, br3, by3, "native gemm overwrite 1");
        auto first = download(stream, by3, size_t(s3.m) * s3.n);
        dispatch_native(stream, gemm, s3, false, bx3, bw3, bs3, br3, by3, "native gemm overwrite 2");
        auto second = download(stream, by3, size_t(s3.m) * s3.n);
        const auto plain = run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s3, s3.x, false);
        check_agreement(second, plain, kFp32Tol, "native gemm overwrite is not an accumulate");
        bool differs = false;
        for (size_t i = 0; i < first.size(); i++) { differs = differs || first[i] != second[i]; }
        check(differs, "native gemm residual and plain epilogues differ on the same buffer");
    }

    // Aliasing: `y` IS the residual buffer. Every output element is written by one
    // thread that reads its own residual slot first, so in-place must be exact.
    {
        auto s4 = make_sample(rng, 40u, 300u, 96u);
        auto bw4 = upload(dev, stream, s4.words);
        auto bs4 = upload(dev, stream, s4.scales);
        auto bx4 = upload(dev, stream, s4.x);
        auto by4 = upload(dev, stream, s4.residual);// holds the residual first
        dispatch_native(stream, gemm, s4, true, bx4, bw4, bs4, by4, by4, "native gemm alias dispatch");
        auto aliased = download(stream, by4, size_t(s4.m) * s4.n);
        check_agreement(aliased, run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s4, s4.x, true),
                        kFp32Tol, "native gemm y == residual aliasing");
    }

    // Lifetime: the shader must survive many dispatches and be destroyed only after
    // the stream that used it completed - exercised by the scope of `gemm` itself,
    // which main() destroys after the final synchronize.
    {
        auto s5 = make_sample(rng, 16u, 1024u, 32u);
        auto bw5 = upload(dev, stream, s5.words);
        auto bs5 = upload(dev, stream, s5.scales);
        auto br5 = upload(dev, stream, s5.residual);
        auto bx5 = upload(dev, stream, s5.x);
        auto by5 = dev.create_buffer<float>(size_t(s5.m) * s5.n);
        bool all_ok = true;
        for (uint32_t i = 0; i < 8u; i++) {
            all_ok = all_ok && dispatch_native(stream, gemm, s5, i % 2u == 1u, bx5, bw5, bs5, br5,
                                               by5, "native gemm repeat dispatch");
        }
        check(all_ok, "native gemm survives eight sequential dispatches from one instance");
        auto last = download(stream, by5, size_t(s5.m) * s5.n);
        // i == 7 took the residual epilogue (i % 2 == 1), so that is the arm to compare.
        check_agreement(last, run_dsl_gemm(dev, stream, QwenWeightFormat::bf16, s5, s5.x, true),
                        kFp32Tol, "native gemm eighth dispatch result (residual arm)");
    }
}


// ---------------------------------------------------------------------------
// 5. FP8 E4M3 realization: codes+scales widened into the shared tile
// ---------------------------------------------------------------------------
// The FP8 kernel decodes each packed code, multiplies by its group scale and rounds
// THAT product to BF16 on the way into shared memory. Its exact oracle is therefore
// a reference GEMM whose weights are already BF16(fp8(code) * scale) - built here on
// the host - run on the already-BF16 activations, which isolates implementation
// error (decode, scale index, fragment layout) from both roundings.
luisa::vector<uint32_t> widen_fp8_words(const Sample &s, uint32_t group) {
    const uint32_t groups_per_row = (s.k + group - 1u) / group;
    luisa::vector<uint32_t> words(size_t(s.n) * s.k / 2u, 0u);
    for (uint32_t n = 0; n < s.n; n++) {
        for (uint32_t k = 0; k < s.k; k += 2u) {
            unsigned packed[2];
            for (unsigned j = 0; j < 2u; j++) {
                const auto index = size_t(n) * s.k + k + j;
                const unsigned word = s.words[index >> 2u];
                const unsigned code = (word >> ((index & 3u) * 8u)) & 0xFFu;
                const float scale = s.scales[size_t(n) * groups_per_row + (k + j) / group];
                packed[j] = host_f32_to_bf16_bits(host_fp8_e4m3_bits_to_f32(
                                static_cast<uint8_t>(code)) * scale);
            }
            words[size_t(n) * s.k / 2u + k / 2u] = packed[0] | (packed[1] << 16u);
        }
    }
    return words;
}

void test_fp8(Device &dev, Stream &stream, Rng &rng) {
    constexpr uint32_t group = 64u;
    QwenNativeGemmConfig cfg{};
    QwenNativeGemm gemm;
    if (auto status = gemm.create(dev, QwenWeightFormat::fp8_e4m3, cfg); !status.ok()) {
        check(false, "native gemm fp8 create",
              luisa::format("{}: {}", status.message, status.detail));
        return;
    }
    check(gemm.valid() && gemm.is_fp8(), "native gemm compiles the fp8 E4M3 realization");
    check(gemm.has_residual(), "native gemm fp8 compiled the residual variant");

    struct Shape { uint32_t m, n, k; };
    const Shape shapes[] = {
        {16u, 256u, 2560u},
        {33u, 257u, 68u}, // ragged M/N, K % 32 != 0 but K % 4 == 0
        {65u, 300u, 12u}, // one partial scale group per row
        {16u, 1024u, 96u},
    };
    for (const auto &shape : shapes) {
        Sample s;
        s.m = shape.m;
        s.n = shape.n;
        s.k = shape.k;
        s.x.resize(size_t(s.m) * s.k);
        rng.fill(s.x, -1.f, 1.f);
        s.x_bf16.resize(s.x.size());
        for (size_t i = 0; i < s.x.size(); i++) { s.x_bf16[i] = bf16_round(s.x[i]); }
        luisa::vector<float> w(size_t(s.n) * s.k);
        rng.fill(w, -0.5f, 0.5f);
        if (!host_pack_matrix(QwenWeightFormat::fp8_e4m3, w, s.k, s.n, group,
                              s.words, s.scales).ok()) {
            check(false, "native gemm fp8 host pack", "host_pack_matrix refused the shape");
            continue;
        }
        s.residual.resize(size_t(s.m) * s.n);
        rng.fill(s.residual, -0.5f, 0.5f);
        const auto widened = widen_fp8_words(s, group);

        auto bx = upload(dev, stream, s.x);
        auto bx_bf = upload(dev, stream, s.x_bf16);
        auto bw = upload(dev, stream, s.words);
        auto bs = upload(dev, stream, s.scales);
        auto br = upload(dev, stream, s.residual);
        for (bool residual : {false, true}) {
            luisa::string name =
                luisa::format("native gemm fp8 M={} N={} K={} {}", s.m, s.n, s.k,
                              residual ? "residual" : "plain");
            auto by = dev.create_buffer<float>(size_t(s.m) * s.n);
            auto by_bf = dev.create_buffer<float>(size_t(s.m) * s.n);
            if (!dispatch_native(stream, gemm, s, residual, bx, bw, bs, br, by, name.c_str())) {
                continue;
            }
            dispatch_native(stream, gemm, s, residual, bx_bf, bw, bs, br, by_bf,
                            "native gemm fp8 bf16-x dispatch");
            auto got = download(stream, by, size_t(s.m) * s.n);
            auto got_bf = download(stream, by_bf, size_t(s.m) * s.n);
            // Exact oracle: BF16(fp8 * scale) weights, BF16 activations, double sum.
            const auto res_span = residual ? luisa::span<const float>{s.residual}
                                           : luisa::span<const float>{};
            luisa::vector<float> oracle;
            if (ref_qwen_matmul(QwenWeightFormat::bf16, s.x_bf16, widened, {},
                                res_span, residual, s.m, s.n, s.k, group, oracle).ok()) {
                check_agreement(got_bf, oracle, kOracleTol,
                                (name + " vs widened-bf16 cpu oracle").c_str());
            } else {
                check(false, (name + " widened oracle").c_str(), "oracle refused the shape");
            }
            // The DSL path (FP32 multiply of the decoded weight) differs only by the
            // BF16 widening of fp8*scale, so it uses the documented loose bound.
            auto dsl = run_dsl_gemm(dev, stream, QwenWeightFormat::fp8_e4m3, s, s.x, residual);
            check_agreement(got, dsl, kFp32Tol, (name + " vs fp8 dsl gemm").c_str());
        }
    }
    gemm.reset();
}


// ---------------------------------------------------------------------------
// 5b. Q8_0 realizations (plan P0-1): bf16_widen, dp4a and int8_mma
// ---------------------------------------------------------------------------
// A Q8_0 sample in the packed ABI the engine's weight upload produces: `words`
// holds 4 SIGNED int8 codes per uint32 (low byte first, the GGUF block payload
// verbatim) and `scales` one exact FP32 scale per 32-element K block per row, so
// the dequantized weight is int8(code) * scale[n * (k/32) + k/32]. Every 256-code
// value occurs, so both signs and the -128 extreme are exercised.
[[nodiscard]] Sample make_q8_sample(Rng &rng, uint32_t m, uint32_t n, uint32_t k) {
    Sample s;
    s.m = m;
    s.n = n;
    s.k = k;
    s.x.resize(size_t(m) * k);
    rng.fill(s.x, -1.f, 1.f);
    s.x_bf16.resize(s.x.size());
    for (size_t i = 0; i < s.x.size(); i++) { s.x_bf16[i] = bf16_round(s.x[i]); }
    s.words.resize(size_t(n) * k / 4u);
    for (auto &w : s.words) { w = rng.next(); }
    s.scales.resize(size_t(n) * (k / 32u));
    for (auto &v : s.scales) { v = rng.u(0.25f, 1.0f); }// strictly positive blocks
    s.residual.resize(size_t(m) * n);
    rng.fill(s.residual, -0.5f, 0.5f);
    return s;
}

// The activation the two INT8 realizations quantize on the DEVICE, reproduced on
// the host: for each intrinsic 32-element K block, amax over the block,
// d = amax/127 (0 for an all-zero block), q = clamp(rint(x * 127/amax), -127, 127)
// and the dequantized value q*d. Both divisions and the multiply are single FP32
// operations and cvt.rni is round-to-nearest-even, so this vector is bit-identical
// to what qn_store_a_i8 writes into the shared tile; a reference GEMM fed it is
// therefore the kernel's EXACT oracle (accumulation order only).
[[nodiscard]] luisa::vector<float> q8_quantize_activation(const luisa::vector<float> &x,
                                                         uint32_t m, uint32_t k) {
    luisa::vector<float> out(x.size(), 0.0f);
    for (uint32_t row = 0; row < m; row++) {
        for (uint32_t k0 = 0; k0 < k; k0 += 32u) {
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32u; j++) {
                const float v = std::fabs(x[size_t(row) * k + k0 + j]);
                amax = v > amax ? v : amax;
            }
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
            const float d = amax / 127.0f;
            for (uint32_t j = 0; j < 32u; j++) {
                const auto index = size_t(row) * k + k0 + j;
                int q = static_cast<int>(std::nearbyint(x[index] * inv));
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                out[index] = static_cast<float>(q) * d;
            }
        }
    }
    return out;
}

// Q8_0 codes -> packed BF16 words, i.e. exactly the shared B tile of the
// `bf16_widen` realization (qn_store_b_scaled_regs): BF16(int8(code) * scale),
// two codes per little-endian word.
[[nodiscard]] luisa::vector<uint32_t> widen_q8_words(const Sample &s) {
    luisa::vector<uint32_t> words(size_t(s.n) * s.k / 2u, 0u);
    for (uint32_t n = 0; n < s.n; n++) {
        for (uint32_t k = 0; k < s.k; k += 2u) {
            unsigned packed[2];
            for (unsigned j = 0; j < 2u; j++) {
                const auto index = size_t(n) * s.k + k + j;
                const unsigned word = s.words[index >> 2u];
                const unsigned code = (word >> ((index & 3u) * 8u)) & 0xFFu;
                const int v = static_cast<int>(code & 0x7Fu) - static_cast<int>(code & 0x80u);
                const float scale = s.scales[size_t(n) * (s.k / 32u) + (k + j) / 32u];
                packed[j] = host_f32_to_bf16_bits(static_cast<float>(v) * scale);
            }
            words[size_t(n) * s.k / 2u + k / 2u] = packed[0] | (packed[1] << 16u);
        }
    }
    return words;
}

// ---------------------------------------------------------------------------
// 5c. One differential case of one Q8_0 realization
// ---------------------------------------------------------------------------
// Two gates per case, both tight:
//  * the MODE's exact oracle, which isolates implementation error (code decode,
//    scale index, fragment layout, the da*db fold) from the numerics each mode
//    documents:
//      - bf16_widen: reference GEMM on BF16(int8*scale) weights and the
//        BF16-rounded activation,
//      - dp4a / int8_mma: reference GEMM on the SAME per-32-block int8-quantized
//        activation the device produced,
//  * the DSL GEMM (`make_qwen_gemm_kernel`, an independent FP32 implementation
//    that decodes each code) fed the same activation the device used.
void run_q8_case(QwenNativeGemm &gemm, QwenNativeQ8Mode mode, Device &dev, Stream &stream,
                 Rng &rng, uint32_t m, uint32_t n, uint32_t k, bool residual) {
    auto s = make_q8_sample(rng, m, n, k);
    auto bx = upload(dev, stream, s.x);
    auto bw = upload(dev, stream, s.words);
    auto bs = upload(dev, stream, s.scales);
    auto br = upload(dev, stream, s.residual);
    auto by = dev.create_buffer<float>(size_t(m) * n);
    luisa::string name = luisa::format("native q8 {} M={} N={} K={} {}",
                                       qwen_native_q8_mode_name(mode), m, n, k,
                                       residual ? "residual" : "plain");
    // The dispatch must take the realization this case names: that is the whole
    // point of the explicit modes.
    check(gemm.q8_mode_for_rows(m) == mode, (name + " selects its realization").c_str(),
          luisa::format("selects {}", qwen_native_q8_mode_name(gemm.q8_mode_for_rows(m))));
    if (!dispatch_native(stream, gemm, s, residual, bx, bw, bs, br, by, name.c_str())) {
        return;
    }
    auto got = download(stream, by, size_t(m) * n);
    const auto res_span = residual ? luisa::span<const float>{s.residual}
                                   : luisa::span<const float>{};
    luisa::vector<float> exact;
    luisa::vector<float> device_activation;
    luisa::string exact_label;
    if (mode == QwenNativeQ8Mode::bf16_widen) {
        const auto widened = widen_q8_words(s);
        if (!ref_qwen_matmul(QwenWeightFormat::bf16, s.x_bf16, widened, {}, res_span,
                             residual, m, n, k, 32u, exact)
                 .ok()) {
            check(false, (name + " widened oracle").c_str(), "ref_qwen_matmul refused the shape");
            return;
        }
        device_activation = s.x_bf16;
        exact_label = name + " vs widened-bf16 cpu oracle";
    } else {
        device_activation = q8_quantize_activation(s.x, m, k);
        if (!ref_qwen_matmul(QwenWeightFormat::q8_0, device_activation, s.words, s.scales,
                             res_span, residual, m, n, k, 32u, exact)
                 .ok()) {
            check(false, (name + " int8-activation oracle").c_str(),
                  "ref_qwen_matmul refused the shape");
            return;
        }
        exact_label = name + " vs int8-activation cpu oracle";
    }
    check_agreement(got, exact, kOracleTol, exact_label.c_str());
    // The two INT8 arms consume the weights EXACTLY as stored, so the DSL GEMM (an
    // independent implementation that decodes each code in FP32) run on the same
    // quantized activation must agree with them to FP32 reassociation. The
    // bf16_widen arm does not: it rounds int8*scale to BF16 in its shared tile, and
    // that weight rounding is exactly what its widened-BF16 CPU oracle above
    // reproduces, so comparing it with an exact int8 decode would only measure the
    // documented widening.
    if (mode != QwenNativeQ8Mode::bf16_widen) {
        auto dsl = run_dsl_gemm(dev, stream, QwenWeightFormat::q8_0, s, device_activation,
                                residual, 32u);
        check_agreement(got, dsl, kOracleTol, (name + " vs q8 dsl gemm").c_str());
    }
    if (mode == QwenNativeQ8Mode::bf16_widen) {
        auto dsl_fp32 = run_dsl_gemm(dev, stream, QwenWeightFormat::q8_0, s, s.x, residual, 32u);
        check_agreement(got, dsl_fp32, kFp32Tol, (name + " vs fp32-activation dsl gemm").c_str());
    }
}

// ---------------------------------------------------------------------------
// 5d. All three Q8_0 realizations over ragged M/N/K, both epilogues
// ---------------------------------------------------------------------------
void test_q8_modes(Device &dev, Stream &stream, Rng &rng) {
    struct Shape {
        uint32_t m, n, k;
    };
    // Ragged on purpose and covering both sides of every arm boundary: one block of
    // K, three blocks, a ragged M below/at/above the dp4a ceiling (64), a ragged N,
    // two M blocks with the second ragged, and the model K = 2560.
    const Shape shapes[] = {
        {16u, 256u, 2560u},
        {17u, 257u, 32u},
        {31u, 260u, 96u},
        {64u, 512u, 64u},
        {65u, 300u, 128u},
        {129u, 256u, 320u},
        {16u, 1024u, 96u},
    };
    for (auto mode : {QwenNativeQ8Mode::bf16_widen, QwenNativeQ8Mode::dp4a,
                      QwenNativeQ8Mode::int8_mma}) {
        QwenNativeGemmConfig cfg{};
        cfg.q8_mode = mode;
        QwenNativeGemm gemm;
        if (auto st = gemm.create(dev, QwenWeightFormat::q8_0, cfg); !st.ok()) {
            check(false, (luisa::format("native q8 {} create", qwen_native_q8_mode_name(mode))).c_str(),
                  luisa::format("{}: {}", st.message, st.detail));
            continue;
        }
        check(gemm.valid() && gemm.is_q8(), (luisa::format("native q8 {} compiles", qwen_native_q8_mode_name(mode))).c_str());
        check(gemm.variant_count() == 1u,
              (luisa::format("native q8 {} compiles exactly one realization", qwen_native_q8_mode_name(mode))).c_str());
        check(gemm.entry_point() == qwen_native_gemm_entry_name(QwenWeightFormat::q8_0, mode),
              (luisa::format("native q8 {} reflects its own entry point", qwen_native_q8_mode_name(mode))).c_str());
        std::printf("native q8 %s: entry '%s', cold JIT %.1f ms\n",
                    luisa::string{qwen_native_q8_mode_name(mode)}.c_str(),
                    luisa::string{gemm.entry_point()}.c_str(), gemm.jit_ms());
        for (const auto &shape : shapes) {
            for (bool residual : {false, true}) {
                run_q8_case(gemm, mode, dev, stream, rng, shape.m, shape.n, shape.k, residual);
            }
        }
        gemm.reset();
        check(!gemm.valid(), (luisa::format("native q8 {} reset() destroys the shaders", qwen_native_q8_mode_name(mode))).c_str());
    }
    // The AUTOMATIC request: ONE compiled realization (the measured winner) that
    // serves the whole prefill row range. A dispatch through it must still be exact,
    // so both ends of the measured range are differentially checked here.
    // selection cannot pass as "some kernel ran".
    {
        QwenNativeGemmConfig cfg{};
        QwenNativeGemm gemm;
        if (auto st = gemm.create(dev, QwenWeightFormat::q8_0, cfg); !st.ok()) {
            check(false, "native q8 automatic create", luisa::format("{}: {}", st.message, st.detail));
            return;
        }
        // The MEASURED default: one kernel (the widened-BF16 arm), which wins every
        // row count and shape of the prefill-GEMM arm of benchmark_qwen_decode. The
        // int8 tensor-core and dp4a arms stay explicit A/B requests.
        check(gemm.variant_count() == 1u,
              "native q8 automatic compiles exactly the measured realization");
        check(gemm.q8_mode_for_rows(16u) == qwen_native_q8_auto_mode &&
                  gemm.q8_mode_for_rows(1024u) == qwen_native_q8_auto_mode,
              "native q8 automatic answers with the measured realization at every row count");
        check(qwen_native_q8_auto_mode == QwenNativeQ8Mode::bf16_widen,
              "the measured q8 default is the widened-BF16 arm (no activation quantization)");
        check(gemm.entry_point(QwenNativeQ8Mode::bf16_widen) ==
                  luisa::string_view{"qwen_native_gemm_q8_widen"} &&
              gemm.entry_point(QwenNativeQ8Mode::int8_mma).empty() &&
              gemm.entry_point(QwenNativeQ8Mode::dp4a).empty(),
              "native q8 automatic compiles only the widened arm");
        std::printf("native q8 auto: entry '%s', cold JIT %.1f ms\n",
                    luisa::string{gemm.entry_point()}.c_str(), gemm.jit_ms());
        // The same object must serve the whole prefill row range.
        run_q8_case(gemm, QwenNativeQ8Mode::bf16_widen, dev, stream, rng, 16u, 256u, 2560u, false);
        run_q8_case(gemm, QwenNativeQ8Mode::bf16_widen, dev, stream, rng, 129u, 256u, 320u, true);
        check(gemm.q8_mode_for_rows(129u) == QwenNativeQ8Mode::bf16_widen,
              "native q8 automatic still answers bf16_widen after dispatching");
        gemm.reset();
    }
}

// ---------------------------------------------------------------------------
// 6. CUDA native Tile IR typed-FP8 prefill GEMM (qwen/cuda_tile_gemm.h)
// ---------------------------------------------------------------------------
// A DIFFERENT accelerator from the one above: the kernel is a Tile DSL capture
// compiled with tile::compile(Lowering::NATIVE) for the CUDA 13.4+ native route.
// It consumes the SAME packed uint32 FP8 weight buffer through
// `.as<tile::float8_e4m3fn>()` and it scales the BF16 partial dot AFTER the
// contraction, in FP32. Its exact oracle is therefore a different function from
// the native-shader kernel's (which scales each weight BEFORE the dot):
//  * `ref_tile_fp8_gemm` reproduces the kernel step by step - BF16 activations,
//    BF16(fp8) weights (an exact conversion), one double-precision partial dot
//    per 64-element K block, that partial multiplied by the FP32 group scale.
//    Agreement with it is FP32 accumulation order ONLY: the implementation-
//    exactness gate.
//  * `ref_qwen_matmul(fp8_e4m3, ...)` is the suite's FP32-activation reference,
//    so agreement with it is the documented BF16 ACTIVATION rounding - the loose
//    gate. The kernel never quantizes an activation to FP8 and never re-encodes
//    a weight.
//  * the same kernel fed the already-BF16-rounded activations must reproduce the
//    device result to FP32 reassociation, which separates the (expected)
//    activation rounding from any decode/index/layout error.
constexpr uint32_t kTileGroup = 64u;
// Measured on this suite's cancellation-dominated data: agreement with the
// decomposed oracle is FP32 reassociation (max|d|/max|ref| < 1e-6), so 1e-4 is a
// tight implementation gate; the deviation from the FP32-activation reference is
// the single BF16 activation rounding and shares kFp32Tol's envelope.
constexpr float kTileOracleTol = 1e-4f;
constexpr float kTileFp32Tol = 1e-1f;
// Host double-precision oracle budget (products); larger shapes are compared to
// the device-side DSL GEMM instead so the suite stays fast.
constexpr uint64_t kTileCpuOracleProducts = 40ull * 1000ull * 1000ull;

// One weight element exactly as the Tile kernel consumes it: BF16(fp8 code). The
// E4M3 -> BF16 conversion is exact, and the round-trip is spelled out to make
// that claim checkable rather than assumed.
[[nodiscard]] double tile_weight_at(const Sample &s, size_t n, size_t k) noexcept {
    const auto index = n * size_t(s.k) + k;
    const auto word = s.words[index >> 2u];
    const auto code = static_cast<uint8_t>((word >> ((index & 3u) * 8u)) & 0xFFu);
    return double(host_bf16_bits_to_f32(host_f32_to_bf16_bits(host_fp8_e4m3_bits_to_f32(code))));
}

// Exact oracle of the typed Tile kernel (see the note above).
[[nodiscard]] luisa::vector<float> ref_tile_fp8_gemm(const Sample &s, uint32_t group, bool residual) {
    const auto M = size_t(s.m), N = size_t(s.n), K = size_t(s.k);
    const auto groups = K / group;
    luisa::vector<float> y(M * N, 0.0f);
    luisa::vector<double> wr(K, 0.0);
    for (size_t n = 0; n < N; n++) {
        for (size_t k = 0; k < K; k++) { wr[k] = tile_weight_at(s, n, k); }
        for (size_t m = 0; m < M; m++) {
            double acc = 0.0;
            for (size_t g = 0; g < groups; g++) {
                double partial = 0.0;
                for (size_t j = 0; j < group; j++) {
                    const auto k = g * group + j;
                    partial += double(s.x_bf16[m * K + k]) * wr[k];
                }
                acc += partial * double(s.scales[n * groups + g]);
            }
            if (residual) { acc += double(s.residual[m * N + n]); }
            y[m * N + n] = static_cast<float>(acc);
        }
    }
    return y;
}

// FP8 E4M3 sample in the packed weight ABI: `words` is EXACTLY the buffer the
// existing native/DSL GEMMs read (n*k/4 little-endian words, low code first) and
// `scales` the FP32 group scales of the same allocation.
[[nodiscard]] Sample make_fp8_sample(Rng &rng, uint32_t m, uint32_t n, uint32_t k) {
    Sample s;
    s.m = m;
    s.n = n;
    s.k = k;
    s.x.resize(size_t(m) * k);
    rng.fill(s.x, -1.f, 1.f);
    s.x_bf16.resize(s.x.size());
    for (size_t i = 0; i < s.x.size(); i++) { s.x_bf16[i] = bf16_round(s.x[i]); }
    luisa::vector<float> w(size_t(n) * k);
    rng.fill(w, -0.5f, 0.5f);
    if (!host_pack_matrix(QwenWeightFormat::fp8_e4m3, w, k, n, kTileGroup, s.words, s.scales).ok()) {
        check(false, "cuda tile gemm fp8 sample", "host_pack_matrix refused the shape");
    }
    s.residual.resize(size_t(m) * n);
    rng.fill(s.residual, -0.5f, 0.5f);
    return s;
}

// ---------------------------------------------------------------------------
// 6a. device-free contract
// ---------------------------------------------------------------------------
void test_cuda_tile_contract() {
    QwenCudaTileGemmConfig cfg{};
    check(validate_qwen_cuda_tile_gemm_config(cfg).ok(), "cuda tile gemm default tiling accepted");
    check(cfg.tile_m == 64u && cfg.tile_n == 64u && cfg.tile_k == 64u && cfg.group == 64u,
          "cuda tile gemm default is 64x64x64 with the 64-element scale group");
    {
        auto bad = cfg;
        bad.tile_m = 96u;
        check(!validate_qwen_cuda_tile_gemm_config(bad).ok(),
              "cuda tile gemm refuses a non-power-of-two tile_m");
        bad = cfg;
        bad.tile_n = 256u;
        check(!validate_qwen_cuda_tile_gemm_config(bad).ok(),
              "cuda tile gemm refuses tile_n outside [16, 128]");
        bad = cfg;
        bad.tile_m = 128u;
        bad.tile_n = 128u;
        check(validate_qwen_cuda_tile_gemm_config(bad).ok(), "cuda tile gemm accepts 128x128x64");
        bad = cfg;
        bad.tile_k = 32u;
        check(!validate_qwen_cuda_tile_gemm_config(bad).ok(), "cuda tile gemm refuses a k step != 64");
        bad = cfg;
        bad.group = 32u;
        check(!validate_qwen_cuda_tile_gemm_config(bad).ok(),
              "cuda tile gemm refuses a scale group != 64");
    }

    check(qwen_cuda_tile_gemm_supported_format(QwenWeightFormat::fp8_e4m3),
          "cuda tile gemm takes fp8 E4M3 weight storage");
    check(!qwen_cuda_tile_gemm_supported_format(QwenWeightFormat::bf16) &&
              !qwen_cuda_tile_gemm_supported_format(QwenWeightFormat::q8_0) &&
              !qwen_cuda_tile_gemm_supported_format(QwenWeightFormat::w4),
          "cuda tile gemm refuses bf16/q8_0/w4 storage (never re-encodes a weight buffer)");

    check(validate_qwen_cuda_tile_gemm_shape(16u, 1024u, 2560u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate accepts the model geometry");
    check(validate_qwen_cuda_tile_gemm_shape(17u, 33u, 64u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate accepts ragged M/N and K = one k step");
    check(validate_qwen_cuda_tile_gemm_shape(65u, 129u, 128u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate accepts K = 128");
    check(!validate_qwen_cuda_tile_gemm_shape(16u, 1024u, 2560u, QwenWeightFormat::bf16).ok(),
          "cuda tile gemm shape gate refuses bf16 storage");
    check(!validate_qwen_cuda_tile_gemm_shape(16u, 1024u, 2560u, QwenWeightFormat::fp8_e4m3, 32u).ok(),
          "cuda tile gemm shape gate refuses a 32-element scale group");
    check(!validate_qwen_cuda_tile_gemm_shape(16u, 1024u, 2559u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate refuses a K tail");
    check(!validate_qwen_cuda_tile_gemm_shape(16u, 1024u, 32u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate refuses K below one k step");
    check(!validate_qwen_cuda_tile_gemm_shape(0u, 1024u, 2560u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate refuses M = 0 (no static Tile shape)");
    check(!validate_qwen_cuda_tile_gemm_shape(16u, 0u, 2560u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate refuses N = 0");
    check(!validate_qwen_cuda_tile_gemm_shape(0u, 0u, 0u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate refuses an all-zero shape");
    check(!validate_qwen_cuda_tile_gemm_shape(1u, 1024u, 1u << 21u, QwenWeightFormat::fp8_e4m3).ok(),
          "cuda tile gemm shape gate refuses an extent above the static bound");
    check(!validate_qwen_cuda_tile_gemm_shape(1u << 20u, 1u << 20u, 64u,
                                              QwenWeightFormat::fp8_e4m3)
               .ok(),
          "cuda tile gemm shape gate refuses a volume above the element bound");

    // The captured specialization is verified device-free on EVERY backend: the
    // kernel is a pure TileIR capture, so a malformed kernel would be caught here
    // instead of only at cuda compile time.
    {
        auto plain = capture_qwen_cuda_tile_gemm(cfg, 17u, 33u, 64u, false);
        check(plain.ok(), "cuda tile gemm plain capture verifies");
        check(plain.ok() && plain.kernel->function().name() == "qwen_cuda_tile_fp8_gemm",
              "cuda tile gemm plain capture is the plain specialization");
        check(plain.diagnostics.empty(), "cuda tile gemm plain capture has no diagnostics");
        auto residual_capture = capture_qwen_cuda_tile_gemm(cfg, 17u, 33u, 64u, true);
        check(residual_capture.ok(), "cuda tile gemm residual capture verifies");
        check(residual_capture.ok() &&
                  residual_capture.kernel->function().name() == "qwen_cuda_tile_fp8_gemm_residual",
              "cuda tile gemm residual capture is a separate specialization");
        auto wide = capture_qwen_cuda_tile_gemm(QwenCudaTileGemmConfig{128u, 128u, 64u, 64u}, 300u,
                                                200u, 128u, false);
        check(wide.ok(), "cuda tile gemm capture verifies for a 128x128 tiling and ragged extents");
        auto k_tail = capture_qwen_cuda_tile_gemm(cfg, 17u, 33u, 96u, false);
        check(!k_tail.ok() && !k_tail.kernel.has_value(),
              "cuda tile gemm capture refuses a K tail");
        auto bad_cfg = cfg;
        bad_cfg.group = 32u;
        auto bad_capture = capture_qwen_cuda_tile_gemm(bad_cfg, 17u, 33u, 64u, false);
        check(!bad_capture.ok() && !bad_capture.kernel.has_value(),
              "cuda tile gemm capture refuses a foreign scale group");
    }
}

// ---------------------------------------------------------------------------
// 6b. fail-closed answer when this backend cannot serve the accelerator
// ---------------------------------------------------------------------------
// Runs on every backend (dx/vk included) and touches no GPU work: `create()` must
// refuse before it reaches the probe, and the object must stay unusable.
void test_cuda_tile_fail_closed(Device &device, const char *backend, bool expected_cuda) {
    QwenCudaTileGemm gemm;
    auto status = gemm.create(device, QwenCudaTileGemmConfig{});
    if (expected_cuda) {
        // cuda: the answer depends on the run-time opt-in and the toolkit; both
        // arms are reported by the caller (see main), so only the invariant is
        // asserted here.
        check(gemm.valid() == status.ok(), "cuda tile gemm validity follows create()");
        return;
    }
    check(!status.ok(), "cuda tile gemm refuses a non-cuda backend");
    check(status.code == StatusCode::unsupported,
          "cuda tile gemm reports unsupported on a non-cuda backend");
    check(!gemm.valid(), "cuda tile gemm stays invalid on a non-cuda backend");
    check(gemm.compile_count() == 0u && gemm.shader_count() == 0u,
          "cuda tile gemm compiled nothing on a non-cuda backend");
    // build_dispatch on an invalid object must return nullptr with a diagnostic,
    // never a command and never an assertion.
    auto dummy_f = device.create_buffer<float>(1u);
    auto dummy_u = device.create_buffer<uint32_t>(1u);
    luisa::string error;
    auto command = gemm.build_dispatch(false, dummy_f.view(), dummy_u.view(), dummy_f.view(),
                                       dummy_f.view(), dummy_f.view(), 16u, 64u, 64u, &error);
    check(command == nullptr && !error.empty(),
          "cuda tile gemm builds no command on an invalid object");
    std::printf("cuda tile gemm on %s: SKIP (%s) - dx/vk reject FP8 Tile storage and keep "
                "their own GEMM paths.\n",
                backend, status.detail.empty() ? status.message.c_str() : status.detail.c_str());
}

// ---------------------------------------------------------------------------
// 6c. runtime differential (cuda + LUISA_CUDA_TILE_IR=1 only)
// ---------------------------------------------------------------------------
bool dispatch_cuda_tile(Stream &stream, QwenCudaTileGemm &gemm, bool residual, Buffer<float> &bx,
                        Buffer<uint32_t> &bw, Buffer<float> &bs, Buffer<float> &br,
                        Buffer<float> &by, uint32_t m, uint32_t n, uint32_t k, const char *name) {
    luisa::string error;
    auto command = gemm.build_dispatch(residual, bx.view(), bw.view(), bs.view(), br.view(), by.view(),
                                       m, n, k, &error);
    if (command == nullptr) {
        check(false, name, error.empty() ? luisa::string{"build_dispatch returned no command"} : error);
        return false;
    }
    stream << std::move(command) << synchronize();
    return true;
}

void run_cuda_tile_case(QwenCudaTileGemm &gemm, Device &dev, Stream &stream, const Sample &s,
                        bool residual) {
    luisa::string name = luisa::format("cuda tile gemm M={} N={} K={} {}", s.m, s.n, s.k,
                                       residual ? "residual" : "plain");
    auto bx = upload(dev, stream, s.x);
    auto bx_bf = upload(dev, stream, s.x_bf16);
    auto bw = upload(dev, stream, s.words);
    auto bs = upload(dev, stream, s.scales);
    auto br = upload(dev, stream, s.residual);
    auto by = dev.create_buffer<float>(size_t(s.m) * s.n);
    auto by_bf = dev.create_buffer<float>(size_t(s.m) * s.n);
    if (!dispatch_cuda_tile(stream, gemm, residual, bx, bw, bs, br, by, s.m, s.n, s.k,
                            name.c_str())) {
        return;
    }
    if (!dispatch_cuda_tile(stream, gemm, residual, bx_bf, bw, bs, br, by_bf, s.m, s.n, s.k,
                            "cuda tile gemm bf16-x dispatch")) {
        return;
    }
    auto got = download(stream, by, size_t(s.m) * s.n);
    auto got_bf = download(stream, by_bf, size_t(s.m) * s.n);
    // 0) The kernel's ONLY rounding is the activation's: feeding the activations
    //    already rounded to BF16 must reproduce the same result to reassociation.
    //    A decode/index/layout error would break this, not just widen it.
    check_agreement(got_bf, got, kTileOracleTol, (name + " bf16-x reproduces the result").c_str());
    // 1) Implementation exactness against the decomposed oracle.
    const auto work = uint64_t(s.m) * s.n * s.k;
    const auto res_span = residual ? luisa::span<const float>{s.residual} : luisa::span<const float>{};
    if (work <= kTileCpuOracleProducts) {
        check_agreement(got, ref_tile_fp8_gemm(s, kTileGroup, residual), kTileOracleTol,
                        (name + " vs decomposed bf16-partial oracle").c_str());
    }
    // 2) The documented deviation from the FP32-activation reference.
    luisa::vector<float> fp32_ref;
    if (ref_qwen_matmul(QwenWeightFormat::fp8_e4m3, s.x, s.words, s.scales, res_span, residual,
                        s.m, s.n, s.k, kTileGroup, fp32_ref)
            .ok()) {
        check_agreement(got, fp32_ref, kTileFp32Tol,
                        (name + " vs fp32-activation reference").c_str());
    } else {
        check(false, (name + " fp32 reference").c_str(), "ref_qwen_matmul refused the shape");
    }
    // 3) Large shapes additionally compare against the device-side DSL GEMM, the
    //    engine's own fallback, so the accelerator is never only self-consistent.
    if (work > kTileCpuOracleProducts) {
        auto dsl = run_dsl_gemm(dev, stream, QwenWeightFormat::fp8_e4m3, s, s.x, residual);
        check_agreement(got, dsl, kTileFp32Tol, (name + " vs fp8 dsl gemm").c_str());
    }
}

void test_cuda_tile_shapes(QwenCudaTileGemm &gemm, Device &dev, Stream &stream, Rng &rng) {
    struct Shape {
        uint32_t m, n, k;
    };
    // M is ALWAYS allowed to be ragged: the activation and output tiles are FP32,
    // and their partial tiles are ordinary bounds::zero masks. N is ragged only
    // where the target can compile a PARTIAL typed-FP8 tile load, which the
    // create-time probe measured (SM89 rejects it: NVRTC refuses FP8 Tile types
    // for partial tiles below SM90). Both facts are exercised below.
    const Shape shapes[] = {
        {17u, 64u, 64u},   // ragged M, one k step
        {65u, 128u, 128u}, // two M programs, two N programs, two k blocks
        {33u, 192u, 64u},  // ragged M, three N programs
        {16u, 256u, 2560u},// the model K (40 k blocks) with the host oracle
    };
    for (const auto &shape : shapes) {
        auto s = make_fp8_sample(rng, shape.m, shape.n, shape.k);
        for (bool residual : {false, true}) { run_cuda_tile_case(gemm, dev, stream, s, residual); }
    }
    // The largest model geometry: device-side oracles only (see run_cuda_tile_case).
    auto big = make_fp8_sample(rng, 64u, 1024u, 2560u);
    for (bool residual : {false, true}) { run_cuda_tile_case(gemm, dev, stream, big, residual); }

    // Ragged N: dispatched where the target supports the partial FP8 tile load,
    // and otherwise refused with a diagnostic instead of a broken shader. Both
    // arms are reported so a run on either kind of target is honest.
    const Shape ragged_columns[] = {{17u, 33u, 64u}, {65u, 129u, 128u}};
    for (const auto &shape : ragged_columns) {
        auto s = make_fp8_sample(rng, shape.m, shape.n, shape.k);
        luisa::string name = luisa::format("cuda tile gemm ragged-N M={} N={} K={}", s.m, s.n, s.k);
        if (gemm.supports_ragged_columns()) {
            for (bool residual : {false, true}) {
                run_cuda_tile_case(gemm, dev, stream, s, residual);
            }
        } else {
            auto bx = upload(dev, stream, s.x);
            auto bw = upload(dev, stream, s.words);
            auto bs = upload(dev, stream, s.scales);
            auto br = upload(dev, stream, s.residual);
            auto by = dev.create_buffer<float>(size_t(s.m) * s.n);
            luisa::string error;
            auto command = gemm.build_dispatch(false, bx.view(), bw.view(), bs.view(), br.view(),
                                               by.view(), s.m, s.n, s.k, &error);
            check(command == nullptr && error.find("ragged N") != luisa::string::npos,
                  (name + " refused on this target").c_str(), error);
        }
    }
}

void test_cuda_tile_shared_words(QwenCudaTileGemm &gemm, Device &dev, Stream &stream, Rng &rng) {
    QwenNativeGemm native;
    if (auto status = native.create(dev, QwenWeightFormat::fp8_e4m3, QwenNativeGemmConfig{});
        !status.ok()) {
        check(false, "cuda tile gemm shared-words arm needs the native fp8 gemm",
              luisa::format("{}: {}", status.message, status.detail));
        return;
    }
    auto s = make_fp8_sample(rng, 32u, 256u, 512u);// 8 k blocks, both epilogues cheap
    auto bx = upload(dev, stream, s.x);
    auto bw = upload(dev, stream, s.words);
    auto bs = upload(dev, stream, s.scales);
    auto br = upload(dev, stream, s.residual);
    auto by_tile = dev.create_buffer<float>(size_t(s.m) * s.n);
    auto by_native = dev.create_buffer<float>(size_t(s.m) * s.n);
    auto words_before = download(stream, bw, s.words.size());
    // ONE packed uint32 buffer feeds both implementations back to back. No
    // repacked copy exists: the Tile kernel only reinterprets the view.
    if (!dispatch_cuda_tile(stream, gemm, false, bx, bw, bs, br, by_tile, s.m, s.n, s.k,
                            "cuda tile gemm shared words")) {
        return;
    }
    auto command = native.build_dispatch(false, bx.view(), bw.view(), bs.view(), br.view(),
                                         by_native.view(), s.m, s.n, s.k);
    if (command == nullptr) {
        check(false, "cuda tile gemm shared-words arm", "native fp8 gemm built no command");
        return;
    }
    stream << std::move(command) << synchronize();
    auto tile_out = download(stream, by_tile, size_t(s.m) * s.n);
    auto native_out = download(stream, by_native, size_t(s.m) * s.n);
    auto words_after = download(stream, bw, s.words.size());
    check(words_before == words_after,
          "the packed FP8 words are untouched by both implementations (no transformed copy)");
    check_agreement(tile_out, native_out, kTileFp32Tol,
                    "cuda tile gemm vs native fp8 gemm on the same packed words");
    luisa::vector<float> fp32_ref;
    if (ref_qwen_matmul(QwenWeightFormat::fp8_e4m3, s.x, s.words, s.scales, {}, false, s.m, s.n, s.k,
                        kTileGroup, fp32_ref)
            .ok()) {
        check_agreement(tile_out, fp32_ref, kTileFp32Tol,
                        "cuda tile gemm shared-words arm vs fp32 reference");
        check_agreement(native_out, fp32_ref, kTileFp32Tol,
                        "native fp8 gemm shared-words arm vs fp32 reference");
    }
}

void test_cuda_tile_cache_and_alias(QwenCudaTileGemm &gemm, Device &dev, Stream &stream, Rng &rng) {
    // Shape cache: a shape that test_cuda_tile_shapes already dispatched must be
    // cached in BOTH epilogues, and a second dispatch must not compile again.
    const uint32_t m = 17u, n = 64u, k = 64u;
    check(gemm.has_shader(m, n, k, false), "cuda tile gemm cached the plain shader of its shape");
    check(gemm.has_shader(m, n, k, true), "cuda tile gemm cached the residual shader of its shape");
    auto compiled = gemm.compile_count();
    auto hits = gemm.cache_hits();
    auto s = make_fp8_sample(rng, m, n, k);
    auto bx = upload(dev, stream, s.x);
    auto bw = upload(dev, stream, s.words);
    auto bs = upload(dev, stream, s.scales);
    auto br = upload(dev, stream, s.residual);
    auto by = dev.create_buffer<float>(size_t(m) * n);
    for (uint32_t i = 0; i < 4u; i++) {
        dispatch_cuda_tile(stream, gemm, i % 2u == 1u, bx, bw, bs, br, by, m, n, k,
                           "cuda tile gemm cached dispatch");
    }
    check(gemm.compile_count() == compiled, "cuda tile gemm compiles nothing for a cached shape");
    check(gemm.cache_hits() == hits + 4u, "cuda tile gemm records four cache hits");
    check(gemm.shader_count() == compiled, "cuda tile gemm shader count equals its compile count");
    auto last = download(stream, by, size_t(m) * n);
    // i == 3 took the residual epilogue.
    check_agreement(last, ref_tile_fp8_gemm(s, kTileGroup, true), kTileOracleTol,
                    "cuda tile gemm fourth cached dispatch (residual)");

    // Residual aliasing: `y` IS the residual buffer. Each output tile is written
    // only after its own residual tile was loaded, so in-place is exact and the
    // native Tile path does not claim disjoint writes.
    {
        auto s4 = make_fp8_sample(rng, 40u, 128u, 128u);
        auto bx4 = upload(dev, stream, s4.x);
        auto bw4 = upload(dev, stream, s4.words);
        auto bs4 = upload(dev, stream, s4.scales);
        auto by4 = upload(dev, stream, s4.residual);// holds the residual first
        if (dispatch_cuda_tile(stream, gemm, true, bx4, bw4, bs4, by4, by4, s4.m, s4.n, s4.k,
                               "cuda tile gemm alias dispatch")) {
            auto aliased = download(stream, by4, size_t(s4.m) * s4.n);
            check_agreement(aliased, ref_tile_fp8_gemm(s4, kTileGroup, true), kTileOracleTol,
                            "cuda tile gemm y == residual aliasing");
        }
    }

    // Host validation never reaches a runtime assertion: a short view, a K tail
    // and a zero extent each return nullptr with a diagnostic.
    {
        luisa::string error;
        auto command = gemm.build_dispatch(false, bx.view(), bw.view(), bs.view(), br.view(), by.view(),
                                           m, n, k - 64u, &error);
        check(command == nullptr && !error.empty(), "cuda tile gemm refuses a K tail at dispatch");
        error.clear();
        auto short_view = by.view(0u, 1u);
        command = gemm.build_dispatch(false, bx.view(), bw.view(), bs.view(), br.view(), short_view,
                                      m, n, k, &error);
        check(command == nullptr && !error.empty(),
              "cuda tile gemm refuses a short output view at dispatch");
        error.clear();
        command = gemm.build_dispatch(false, bx.view(), bw.view(), bs.view(), br.view(), by.view(),
                                      0u, n, k, &error);
        check(command == nullptr && !error.empty(),
              "cuda tile gemm refuses M = 0 at dispatch");
        error.clear();
        auto empty_u = dev.create_buffer<uint32_t>(1u);
        command = gemm.build_dispatch(false, bx.view(), empty_u.view(), bs.view(), br.view(), by.view(),
                                      m, n, k, &error);
        check(command == nullptr && !error.empty(),
              "cuda tile gemm refuses a short weight view at dispatch");
    }
}
}// namespace


// ---------------------------------------------------------------------------
// VULKAN MATRIX CORES (plan P0-2): cooperative-matrix prefill GEMM + DP4A Q8_0 MT
// GEMM.
//
// These arms do not exist on cuda/dx, so on every other backend the suite asserts
// the FAIL-CLOSED contract instead: `create()` must reject a non-vk device with
// `unsupported`, and the DP4A object's shape gate must reject a non-Q8_0 format.
// On vk the two realizations are differential-tested against the CPU oracles the
// rest of this file already uses:
//  * cooperative matrix, BF16 storage: `ref_qwen_matmul` on the BF16-rounded
//    activation (the kernel's only rounding is the activation's),
//  * cooperative matrix, Q8_0: `ref_qwen_matmul` on the WIDENED weights (the exact
//    bf16 rounding of int8 * block scale) and the BF16 activation, i.e. the same
//    "widened-bf16" oracle the CUDA bf16_widen arm uses,
//  * cooperative matrix, FP8 E4M3: the documented FP32-activation reference (the
//    kernel rounds code * group-scale to bf16 on the way into its shared tile),
//  * DP4A Q8_0: `ref_qwen_matmul` on the SAME per-32-block int8-quantized activation
//    the kernel stages, plus the independent device-side DSL GEMM on it.
// Every case runs both epilogues (plain and residual) over ragged M/N/K.
void test_vk_coopmat_case(QwenVkCoopmatGemm &gemm, Device &dev, Stream &stream, Rng &rng,
                          uint32_t m, uint32_t n, uint32_t k, bool residual) {
    const bool q8 = gemm.format() == QwenWeightFormat::q8_0;
    const bool fp8 = gemm.format() == QwenWeightFormat::fp8_e4m3;
    const auto group = q8 ? 32u : (fp8 ? kGroup : 32u);
    // A Q8_0 sample is required for the q8_0 realization (the generic
    // make_sample() packs BF16), and its widened-BF16 oracle is the one the CUDA
    // bf16_widen arm already uses.
    Sample s{};
    Sample sb{};
    if (q8) {
        s = make_q8_sample(rng, m, n, k);
    } else if (fp8) {
        // FP8 packs FOUR codes per word, so make_sample()'s BF16 packing is not the
        // buffer this realization consumes: build it with the uploader's own packer,
        // exactly like test_fp8() does.
        sb.m = m;
        sb.n = n;
        sb.k = k;
        sb.x.resize(size_t(m) * k);
        rng.fill(sb.x, -1.f, 1.f);
        sb.x_bf16.resize(sb.x.size());
        for (size_t i = 0; i < sb.x.size(); i++) { sb.x_bf16[i] = bf16_round(sb.x[i]); }
        luisa::vector<float> w(size_t(n) * k);
        rng.fill(w, -0.5f, 0.5f);
        if (!host_pack_matrix(QwenWeightFormat::fp8_e4m3, w, k, n, group, sb.words,
                              sb.scales).ok()) {
            check(false, "vk coopmat fp8 host pack", "host_pack_matrix refused the shape");
            return;
        }
        sb.residual.resize(size_t(m) * n);
        rng.fill(sb.residual, -0.25f, 0.25f);
    } else {
        sb = make_sample(rng, m, n, k);
    }
    const auto &words = q8 ? s.words : sb.words;
    const auto &scales = q8 ? s.scales : sb.scales;
    const auto &residual_host = q8 ? s.residual : sb.residual;
    const auto &x_plain = q8 ? s.x : sb.x;
    const auto &x_bf16 = q8 ? s.x_bf16 : sb.x_bf16;
    auto bw = upload(dev, stream, words);
    auto bs = upload(dev, stream, scales);
    auto br = upload(dev, stream, residual_host);
    // The tile this shape really dispatches (plan P2-4 table mode) is part of the
    // check name, so a failure is attributable to one specialization.
    const auto &tile = gemm.tile_config_for(m, n, k);
    luisa::string name = luisa::format("vk coopmat {} M={} N={} K={} tile {}x{}x{} {}",
                                       qwen_weight_format_name(gemm.format()), m, n, k,
                                       tile.block_m, tile.block_n, tile.block_k,
                                       residual ? "residual" : "plain");
    const auto res_span = residual ? luisa::span<const float>{residual_host}
                                   : luisa::span<const float>{};
    const auto run = [&](luisa::span<const float> xh) {
        auto bx = upload(dev, stream, luisa::vector<float>{xh.begin(), xh.end()});
        auto by = dev.create_buffer<float>(size_t(m) * n);
        luisa::string error;
        auto command = gemm.build_dispatch(residual, bx.view(), bw.view(), bs.view(),
                                          br.view(), by.view(), m, n, k, &error);
        if (command == nullptr) {
            check(false, name.c_str(), error);
            return luisa::vector<float>{};
        }
        stream << std::move(command) << synchronize();
        return download(stream, by, size_t(m) * n);
    };
    auto got = run(x_plain);
    if (got.empty()) { return; }
    luisa::vector<float> exact;
    luisa::string label{name};
    if (q8) {
        const auto widened = widen_q8_words(s);
        if (!ref_qwen_matmul(QwenWeightFormat::bf16, x_bf16, widened, {}, res_span, residual,
                             m, n, k, 32u, exact)
                 .ok()) {
            check(false, (name + " widened oracle").c_str(), "ref_qwen_matmul refused the shape");
            return;
        }
        label += " vs widened-bf16 cpu oracle";
    } else if (fp8) {
        // Exact oracle: the shared tile the kernel stages is BF16(code * group_scale),
        // so `widen_fp8_words` reproduces it exactly and this gate isolates
        // implementation error from the documented widening.
        const auto widened = widen_fp8_words(sb, group);
        if (!ref_qwen_matmul(QwenWeightFormat::bf16, x_bf16, widened, {}, res_span, residual,
                             m, n, k, 32u, exact)
                 .ok()) {
            check(false, (name + " widened fp8 oracle").c_str(),
                  "ref_qwen_matmul refused the shape");
            return;
        }
        label += " vs widened-bf16 fp8 cpu oracle";
    } else {
        if (!ref_qwen_matmul(QwenWeightFormat::bf16, x_bf16, words, scales, res_span, residual,
                             m, n, k, 32u, exact)
                 .ok()) {
            check(false, (name + " bf16 oracle").c_str(), "ref_qwen_matmul refused the shape");
            return;
        }
        label += " vs bf16-x cpu oracle";
    }
    check_agreement(got, exact, kOracleTol, label.c_str());
    // The kernel must consume the activation it is handed: feeding the plain FP32
    // activation reproduces the same result to reassociation bound by the BF16
    // staging (only q8/bf16 have a bf16-only staging; fp8 rounds the weight too).
    auto got_bf = run(x_bf16);
    if (!got_bf.empty() && !fp8) {
        check_agreement(got_bf, got, kOracleTol, (name + " bf16-x reproduces the result").c_str());
    }
}

void test_vk_coopmat(Device &dev, Stream &stream, Rng &rng, const luisa::string &backend) {
    struct Shape { uint32_t m, n, k; };
    // Ragged everything: M below/above one 64-row block, N not a multiple of 64,
    // K a multiple of 8 that is not a multiple of the 32-element k step. The last two
    // rows are WIDE N (>= 4096) at a narrow/mid M, which is what selects the 32x64 and
    // the 64x128 rows of the shape-specialized table (plan P2-4), so the multi-tile
    // dispatch is differential-tested, not only compiled.
    const Shape bf16_shapes[] = {
        {16u, 256u, 2560u}, {17u, 256u, 64u}, {31u, 257u, 40u},
        {65u, 259u, 72u},   {129u, 256u, 64u}, {16u, 1024u, 96u},
        {16u, 4096u, 64u},  {128u, 4096u, 64u},
    };
    const Shape q8_shapes[] = {
        {16u, 256u, 2560u}, {17u, 320u, 64u}, {65u, 259u, 96u}, {129u, 256u, 128u},
    };
    // FP8 needs K % 8 == 0 (the bf16 staging) AND group(64) | K.
    const Shape fp8_shapes[] = {
        {16u, 256u, 2560u}, {17u, 320u, 64u}, {65u, 259u, 128u}, {129u, 256u, 576u},
    };
    const auto caps_supported = [](Device &d) {
        auto *st = d.extension<compute::VulkanExtensionStatusExt>();
        return st != nullptr && st->cooperative_status().matrix_bf16_supported &&
               st->cooperative_status().bfloat16_coopmat_enabled &&
               st->cooperative_status().matrix_bf16_m == 16u;
    };
    for (auto format : {QwenWeightFormat::bf16, QwenWeightFormat::q8_0, QwenWeightFormat::fp8_e4m3}) {
        QwenVkCoopmatGemm gemm;
        QwenVkCoopmatConfig cfg{};
        if (dev.extension<compute::VulkanExtensionStatusExt>() == nullptr) {
            auto st = gemm.create(dev, format, cfg);
            check(!st.ok() && st.code == StatusCode::unsupported &&
                      !gemm.valid(),
                  "vk coopmat gemm fails closed on a non-vk backend");
            continue;
        }
        cfg.fp8_group = kGroup;
        if (auto st = gemm.create(dev, format, cfg); !st.ok()) {
            const auto fmt_name = luisa::string{qwen_weight_format_name(format)};
            std::printf("SKIP: vk cooperative-matrix GEMM (%s): %s%s%s\n",
                        fmt_name.c_str(), st.message.c_str(),
                        st.detail.empty() ? "" : ": ", st.detail.c_str());
            check(!gemm.valid(), "vk coopmat gemm is invalid after a failed create");
            continue;
        }
        check(caps_supported(dev), "vk coopmat gemm created only with a usable 16x16x16 bf16 config");
        check(gemm.valid() && gemm.has_residual(), "vk coopmat gemm compiled both epilogues");
        check(gemm.bindings().size() == 5u, "vk coopmat gemm reflects five buffer bindings");
        check(gemm.bindings().size() == 5u &&
                  gemm.bindings()[0].usage == Usage::READ &&
                  gemm.bindings()[1].usage == Usage::READ &&
                  gemm.bindings()[2].usage == Usage::READ &&
                  gemm.bindings()[3].usage == Usage::READ &&
                  gemm.bindings()[4].usage == Usage::READ_WRITE,
              "vk coopmat gemm binding usages are x/w/scales/residual READ and y READ_WRITE");
        const auto fmt_name = luisa::string{qwen_weight_format_name(gemm.format())};
        std::printf("vk coopmat gemm: %s %u tile(s) %ux%ux%u default, %u warps, table mode %s, "
                    "cold JIT %.1f ms\n",
                    fmt_name.c_str(), gemm.tile_count(), gemm.config().block_m,
                    gemm.config().block_n, gemm.config().block_k, gemm.config().warps,
                    gemm.table_mode() ? "on" : "off", gemm.jit_ms());
        {
            // Table mode compiles one (plain, residual) pair per tuning-table row; a
            // pinned LUISA_QWEN_VK_GEMM_TILE compiles exactly that one tile instead.
            const auto vk_table = qwen_vk_gemm_tuning_table(format);
            check(gemm.tile_count() >= 1u &&
                      (!gemm.table_mode() || gemm.tile_count() == vk_table.size()),
                  "vk coopmat gemm compiled every tuning-table row (or exactly the pinned tile)",
                  luisa::format("{} tile(s), table {} row(s)", gemm.tile_count(),
                                vk_table.size()));
        }
        // The source is what glslang compiled: assert the tokens really substituted.
        auto source = qwen_vk_coopmat_gemm_glsl_source(cfg, true, format);
        check(source.find("GL_KHR_cooperative_matrix") != luisa::string::npos,
              "vk coopmat source requires GL_KHR_cooperative_matrix");
        check(source.find("@") == luisa::string::npos,
              "vk coopmat source has every placeholder substituted");
        check(source.find("coopMatMulAdd") != luisa::string::npos,
              "vk coopmat source emits coopMatMulAdd");
        const auto shapes = format == QwenWeightFormat::bf16 ? luisa::span<const Shape>{bf16_shapes}
                            : format == QwenWeightFormat::q8_0 ? luisa::span<const Shape>{q8_shapes}
                                                               : luisa::span<const Shape>{fp8_shapes};
        for (const auto &shape : shapes) {
            for (bool residual : {false, true}) {
                test_vk_coopmat_case(gemm, dev, stream, rng, shape.m, shape.n, shape.k, residual);
            }
        }
        stream << synchronize();
        gemm.reset();
        check(!gemm.valid(), "vk coopmat gemm reset() destroys the shader instances");
    }
}

void test_vk_dp4a(Device &dev, Stream &stream, Rng &rng, const luisa::string &backend) {
    struct Shape { uint32_t m, n, k; };
    const Shape shapes[] = {
        {16u, 256u, 2560u}, {17u, 320u, 64u}, {65u, 259u, 96u}, {129u, 256u, 128u},
    };
    QwenGemmDp4aConfig cfg{};
    // Device-free contract first: the DP4A GEMM has a Q8_0 realization ONLY, so any
    // other storage must be refused instead of silently running another GEMM.
    check(!validate_qwen35_gemm_mt_dp4a_shape(64u, 256u, 2560u, QwenWeightFormat::bf16, 32u).ok(),
          "dp4a gemm refuses BF16 weights");
    check(!validate_qwen35_gemm_mt_dp4a_shape(64u, 256u, 104u, QwenWeightFormat::q8_0, 32u).ok(),
          "dp4a gemm refuses a K that is not a whole number of Q8_0 blocks");
    check(validate_qwen35_gemm_mt_dp4a_shape(64u, 256u, 128u, QwenWeightFormat::q8_0, 32u).ok(),
          "dp4a gemm accepts K = 4 whole Q8_0 blocks");
    QwenGemmDp4aConfig bad{};
    bad.block_m = 32u;
    check(!validate_qwen35_gemm_mt_dp4a_config(bad).ok(),
          "dp4a gemm refuses a tiling other than its measured one");
    // The host reference the self-test CLI uses must agree with the type contract.
    for (uint32_t i = 0u; i < 64u; i++) {
        const uint32_t a = 0x01020304u * (i + 1u) ^ 0xA5A5A5A5u;
        const uint32_t b = 0x0F0F0F0Fu * (i + 7u);
        const int32_t acc = static_cast<int32_t>(i) - 32;
        int32_t expect = acc;
        for (uint32_t byte = 0u; byte < 4u; byte++) {
            const auto sa = static_cast<int32_t>((a >> (byte * 8u)) & 0x7Fu) -
                            static_cast<int32_t>((a >> (byte * 8u)) & 0x80u);
            const auto sbv = static_cast<int32_t>((b >> (byte * 8u)) & 0x7Fu) -
                             static_cast<int32_t>((b >> (byte * 8u)) & 0x80u);
            expect += sa * sbv;
        }
        check(qwen_dot4x8_reference_signed(a, b, acc) == expect,
              "dot4x8 host reference matches the byte decomposition");
    }
    if (dev.extension<compute::VulkanExtensionStatusExt>() == nullptr) {
        std::printf("SKIP: the DP4A Q8_0 MT GEMM is exercised on vk only (its realization "
                    "requires the integer dot product the Vulkan backend enables)\n");
        return;
    }
    auto *st = dev.extension<compute::VulkanExtensionStatusExt>();
    if (st == nullptr || !st->cooperative_status().integer_dot_product_enabled) {
        std::printf("SKIP: the device did not enable VK_KHR_shader_integer_dot_product\n");
        return;
    }
    auto shader = dev.compile(make_qwen35_gemm_mt_dp4a_kernel(cfg, QwenMatmulEpilogue::none));
    auto shader_res = dev.compile(make_qwen35_gemm_mt_dp4a_kernel(cfg, QwenMatmulEpilogue::residual));
    check(shader.compile_ok() && shader_res.compile_ok(), "dp4a gemm compiles on vk");
    if (!shader.compile_ok() || !shader_res.compile_ok()) { return; }
    for (const auto &shape : shapes) {
        for (bool residual : {false, true}) {
            auto s = make_q8_sample(rng, shape.m, shape.n, shape.k);
            auto bx = upload(dev, stream, s.x);
            auto bw = upload(dev, stream, s.words);
            auto bs = upload(dev, stream, s.scales);
            auto br = upload(dev, stream, s.residual);
            auto by = dev.create_buffer<float>(size_t(shape.m) * shape.n);
            auto plan = plan_qwen35_gemm_mt_dp4a_dispatch(shape.m, shape.n, shape.k,
                                                           QwenWeightFormat::q8_0, 32u, cfg);
            if (!plan.ok()) {
                check(false, "dp4a gemm plan", plan.status.message);
                continue;
            }
            luisa::string name = luisa::format("dp4a gemm M={} N={} K={} {}", shape.m,
                                               shape.n, shape.k, residual ? "residual" : "plain");
            const auto &p = *plan.value;
            if (residual) {
                stream << shader_res(bx, bw, bs, br, by, shape.m, shape.n, shape.k, 32u,
                                     p.column_blocks)
                              .dispatch(p.total_x, p.total_y)
                       << synchronize();
            } else {
                stream << shader(bx, bw, bs, br, by, shape.m, shape.n, shape.k, 32u,
                                 p.column_blocks)
                              .dispatch(p.total_x, p.total_y)
                       << synchronize();
            }
            auto got = download(stream, by, size_t(shape.m) * shape.n);
            const auto activation = q8_quantize_activation(s.x, shape.m, shape.k);
            const auto res_span = residual ? luisa::span<const float>{s.residual}
                                           : luisa::span<const float>{};
            luisa::vector<float> exact;
            if (!ref_qwen_matmul(QwenWeightFormat::q8_0, activation, s.words, s.scales, res_span,
                                 residual, shape.m, shape.n, shape.k, 32u, exact)
                     .ok()) {
                check(false, (name + " int8-activation oracle").c_str(),
                      "ref_qwen_matmul refused the shape");
                continue;
            }
            check_agreement(got, exact, kOracleTol, (name + " vs int8 cpu oracle").c_str());
            // ... and the independent device DSL GEMM on the same activation, which is
            // the engine's own fallback path.
            auto dsl = run_dsl_gemm(dev, stream, QwenWeightFormat::q8_0, s, activation, residual, 32u);
            check_agreement(got, dsl, kOracleTol, (name + " vs q8 dsl gemm").c_str());
        }
    }
}

// ---------------------------------------------------------------------------
// 5e. FUSED FFN gate+up SwiGLU GEMM (plan.md P1-3)
// ---------------------------------------------------------------------------
// One launch computes y = silu(x . w_gate) * (x . w_up) instead of two GEMMs plus
// the separate SwiGLU pass. The CUDA native kernel (QwenNativeGemm) and the Vulkan
// cooperative-matrix one (QwenVkCoopmatGemm) expose the SAME six-buffer
// build_swiglu_dispatch(), so every differential case below is written ONCE and
// instantiated for both.
//
// Gates, in increasing looseness:
//  * the UNFUSED pair: the SAME object's plain GEMM dispatched twice on the SAME
//    activation, then the SwiGLU on the host (`ref_qwen_swiglu`). Both arms share
//    weights, activation rounding and accumulation order, so agreement isolates the
//    epilogue arithmetic and the pair staging - this is the gate that fails if the
//    fused kernel reads w_up where w_gate belongs, pairs the wrong rows, or writes
//    `y` twice.
//  * the CPU double oracle on the WIDENED weights and the BF16 activation, for the
//    shapes small enough to afford it (the FP32-activation deviation of each
//    realization is documented in native_gemm_kernel.h / vk_coopmat_gemm_kernel.h and
//    is measured by the prefill-GEMM arm, not re-derived here).
void test_swiglu_contract() {
    // The fused CUDA tiling is a measured choice between two candidates; both must
    // obey the single-weight kernel's warp-grid rule, and the SHIPPED one must be one
    // of them (a typo in the default would otherwise only show up as an NVRTC error).
    const auto cfg = qwen_native_gemm_swiglu_config();
    check(validate_qwen_native_gemm_config(cfg).ok(),
          "fused swiglu tile obeys the native GEMM tile rules");
    const bool is_candidate =
        (cfg.block_m == 128u && cfg.block_n == 64u && cfg.warps == 8u) ||
        (cfg.block_m == 64u && cfg.block_n == 64u && cfg.warps == 4u);
    check(is_candidate && cfg.block_k == 32u,
          "fused swiglu tile is one of the two measured candidates",
          luisa::format("{}x{}x{}/{} warps", cfg.block_m, cfg.block_n, cfg.block_k, cfg.warps));
    // The shared-memory budget the fused kernel needs: 2 activation tiles + 2x2 weight
    // tiles of 20 words per row.
    const auto fused_smem = 2ull * cfg.block_m * (cfg.block_k / 2ull + 4ull) * 4ull +
                            4ull * cfg.block_n * (cfg.block_k / 2ull + 4ull) * 4ull;
    check(fused_smem <= 48ull * 1024ull, "fused swiglu shared-memory budget fits 48 KiB",
          luisa::format("{} B", fused_smem));
    // Which realizations have a fused variant, and which must answer "no kernel".
    check(qwen_native_gemm_swiglu_supported(QwenWeightFormat::bf16, QwenNativeQ8Mode::automatic),
          "fused swiglu supports bf16 storage");
    check(qwen_native_gemm_swiglu_supported(QwenWeightFormat::fp8_e4m3, QwenNativeQ8Mode::automatic),
          "fused swiglu supports fp8 E4M3 storage");
    check(qwen_native_gemm_swiglu_supported(QwenWeightFormat::q8_0, QwenNativeQ8Mode::bf16_widen),
          "fused swiglu supports the Q8_0 bf16_widen realization");
    check(!qwen_native_gemm_swiglu_supported(QwenWeightFormat::q8_0, QwenNativeQ8Mode::int8_mma) &&
              !qwen_native_gemm_swiglu_supported(QwenWeightFormat::q8_0, QwenNativeQ8Mode::dp4a),
          "the two int8 Q8_0 realizations have no fused swiglu variant (they keep 3 launches)");
    check(!qwen_native_gemm_swiglu_supported(QwenWeightFormat::w4, QwenNativeQ8Mode::automatic),
          "fused swiglu has no w4 realization");
    // Entry names are part of the contract (NVRTC reflects by name).
    check(qwen_native_gemm_swiglu_entry_name(QwenWeightFormat::bf16, QwenNativeQ8Mode::automatic) ==
              luisa::string_view{"qwen_native_gemm_swiglu_bf16"},
          "fused swiglu bf16 entry name");
    check(qwen_native_gemm_swiglu_entry_name(QwenWeightFormat::fp8_e4m3, QwenNativeQ8Mode::automatic) ==
              luisa::string_view{"qwen_native_gemm_swiglu_fp8"},
          "fused swiglu fp8 entry name");
    check(qwen_native_gemm_swiglu_entry_name(QwenWeightFormat::q8_0, QwenNativeQ8Mode::bf16_widen) ==
              luisa::string_view{"qwen_native_gemm_swiglu_q8_widen"},
          "fused swiglu q8_widen entry name");
    check(qwen_native_gemm_swiglu_entry_name(QwenWeightFormat::q8_0, QwenNativeQ8Mode::dp4a).empty() &&
              qwen_native_gemm_swiglu_entry_name(QwenWeightFormat::q8_0,
                                                 QwenNativeQ8Mode::automatic)
                  .empty(),
          "fused swiglu has no entry for an int8 or unresolved Q8_0 realization");
    // Generated source: exactly ONE kernel, the tiling baked in, no leftover token, and
    // the same closed (one-space) declaration order the launcher binds.
    const auto count_in = [](luisa::string_view text, luisa::string_view needle) {
        size_t n = 0u;
        for (auto pos = text.find(needle); pos != luisa::string::npos;
             pos = text.find(needle, pos + needle.size())) {
            n++;
        }
        return n;
    };
    {
        auto bf16_source = qwen_native_gemm_swiglu_cuda_source(cfg, QwenWeightFormat::bf16);
        check(!bf16_source.empty() && bf16_source.find("@") == luisa::string::npos,
              "fused swiglu bf16 source has every placeholder substituted");
        check(count_in(bf16_source, "__global__") == 1u,
              "fused swiglu source declares exactly one kernel");
        check(bf16_source.find(luisa::format("#define QN_BM {}\n", cfg.block_m)) !=
                  luisa::string::npos &&
                  bf16_source.find(luisa::format("#define QN_BN {}\n", cfg.block_n)) !=
                      luisa::string::npos &&
                  bf16_source.find(luisa::format("#define QN_WARPS {}\n", cfg.warps)) !=
                      luisa::string::npos,
              "fused swiglu source bakes in the measured tiling");
        check(bf16_source.find("#define QN_FP8 0\n") != luisa::string::npos &&
                  bf16_source.find("#define QN_Q8 0\n") != luisa::string::npos,
              "fused swiglu bf16 source selects neither widening");
        check(bf16_source.find("qwen_native_gemm_swiglu_bf16") != luisa::string::npos,
              "fused swiglu source carries its entry name");
        // The SwiGLU epilogue itself: FP32 divide by (1 + exp2(-g*log2e)), written once.
        check(bf16_source.find("qn_swiglu") != luisa::string::npos &&
                  bf16_source.find("ex2.approx.f32") != luisa::string::npos,
              "fused swiglu epilogue computes silu with the ex2 substitution");
        // Exactly ONE write per output element: the pair helper assigns p[0]/p[1] of
        // each (row-half, column-pair) position and nothing else stores to `y`.
        check(count_in(bf16_source, "p[0] = qn_swiglu(") == 2u &&
                  count_in(bf16_source, "p[1] = qn_swiglu(") == 2u &&
                  count_in(bf16_source, "y[(size_t)") == 0u,
              "fused swiglu epilogue writes each output element exactly once");
        // The single-weight source must be UNCHANGED by the fused template's existence.
        auto plain_source = qwen_native_gemm_cuda_source(QwenNativeGemmConfig{}, false,
                                                         QwenWeightFormat::bf16);
        check(q8_effective_source(plain_source, 0u).find("__global__") != luisa::string::npos &&
                  q8_effective_source(plain_source, 0u).find("qn_swiglu") == luisa::string::npos,
              "the single-weight source does not carry the fused kernel");
    }
    {
        auto fp8_source = qwen_native_gemm_swiglu_cuda_source(cfg, QwenWeightFormat::fp8_e4m3);
        check(fp8_source.find("#define QN_FP8 1\n") != luisa::string::npos &&
                  fp8_source.find("0x3C800000u") != luisa::string::npos,
              "fused swiglu fp8 source bakes in the branchless E4M3 decode");
        auto q8_cfg = cfg;
        q8_cfg.q8_mode = QwenNativeQ8Mode::bf16_widen;
        auto q8_source = qwen_native_gemm_swiglu_cuda_source(q8_cfg, QwenWeightFormat::q8_0);
        check(q8_source.find("#define QN_Q8 1\n") != luisa::string::npos &&
                  q8_source.find("qn_sext8") != luisa::string::npos,
              "fused swiglu q8 source bakes in the widened-int8 staging");
        // Fail closed: an unresolved ("automatic") Q8_0 request is never one kernel, and
        // an int8 realization has no fused source at all.
        check(qwen_native_gemm_swiglu_cuda_source(cfg, QwenWeightFormat::q8_0).empty(),
              "fused swiglu refuses an unresolved Q8_0 realization");
        auto int8_cfg = cfg;
        int8_cfg.q8_mode = QwenNativeQ8Mode::int8_mma;
        check(qwen_native_gemm_swiglu_cuda_source(int8_cfg, QwenWeightFormat::q8_0).empty(),
              "fused swiglu has no source for the int8 tensor-core realization");
    }
    // Vulkan: the shared-memory layout the fused cooperative-matrix kernel needs is the
    // 38,912 B of the plan (three bf16 staging tiles + two FP32 epilogue tiles).
    {
        QwenVkCoopmatConfig vk_cfg{};
        check(qwen_vk_coopmat_gemm_swiglu_shared_bytes(vk_cfg) == 38912u,
              "fused vk swiglu shares exactly 38,912 B",
              luisa::format("{} B", qwen_vk_coopmat_gemm_swiglu_shared_bytes(vk_cfg)));
        check(qwen_vk_coopmat_gemm_swiglu_shared_bytes(vk_cfg) <= 48u * 1024u,
              "fused vk swiglu fits the 48 KiB static shared budget");
        // MEASURED per-backend default: the Vulkan fused kernel loses 4-13 % at the
        // model's prefill shapes because its shared footprint halves the occupancy, so
        // the engine keeps the 3-launch chain unless the caller forces it. This asserts
        // the DECISION stays recorded (a silent flip would change every VK prefill).
        check(!qwen_vk_coopmat_swiglu_is_default,
              "the fused vk kernel is documented as NOT the measured default");
        check(qwen_vk_coopmat_gemm_swiglu_supported(QwenWeightFormat::bf16) &&
                  qwen_vk_coopmat_gemm_swiglu_supported(QwenWeightFormat::fp8_e4m3) &&
                  qwen_vk_coopmat_gemm_swiglu_supported(QwenWeightFormat::q8_0) &&
                  !qwen_vk_coopmat_gemm_swiglu_supported(QwenWeightFormat::w4),
              "fused vk swiglu supports bf16/fp8/q8_0 and nothing else");
        auto vk_source = qwen_vk_coopmat_gemm_swiglu_glsl_source(vk_cfg, QwenWeightFormat::bf16);
        check(!vk_source.empty() && vk_source.find("@") == luisa::string::npos,
              "fused vk swiglu source has every placeholder substituted");
        check(count_in(vk_source, "binding = ") == 6u,
              "fused vk swiglu declares six buffer bindings");
        check(vk_source.find("QvWg") != luisa::string::npos &&
                  vk_source.find("QvWu") != luisa::string::npos &&
                  vk_source.find("QvSg") != luisa::string::npos &&
                  vk_source.find("QvSu") != luisa::string::npos,
              "fused vk swiglu binds both weight streams and both scale streams");
        check(count_in(vk_source, "void main()") == 1u,
              "fused vk swiglu source declares exactly one entry point");
        // Eight coopMatMulAdds: four fragments for the gate, four for the up projection.
        check(count_in(vk_source, "coopMatMulAdd(") == 8u,
              "fused vk swiglu issues four gate + four up cooperative-matrix multiplies");
        // The two driver hazards P1-1 found: no bf16vec4 and no arrays of coopmat.
        check(vk_source.find("bf16vec4") == luisa::string::npos,
              "fused vk swiglu uses no bf16vec4 (NVIDIA 621.01 background crash)");
        check(vk_source.find("coopmat<") == luisa::string::npos ||
                  vk_source.find("] ag") == luisa::string::npos,
              "fused vk swiglu keeps its accumulators as scalar coopmat variables");
        // The single-weight source must be UNCHANGED by the fused template's existence.
        auto plain_vk = qwen_vk_coopmat_gemm_glsl_source(vk_cfg, false, QwenWeightFormat::bf16);
        check(plain_vk.find("qv_swiglu") == luisa::string::npos &&
                  count_in(plain_vk, "binding = ") == 5u,
              "the single-weight vk source does not carry the fused kernel");
    }
}

// The packed BF16 word stream that reproduces exactly what each realization stages
// into its shared tile (see the per-format widening helpers above).
[[nodiscard]] luisa::vector<uint32_t> swiglu_widened_words(const Sample &s, QwenWeightFormat format,
                                                          uint32_t group) {
    switch (format) {
        case QwenWeightFormat::fp8_e4m3: return widen_fp8_words(s, group);
        case QwenWeightFormat::q8_0: return widen_q8_words(s);
        default: return s.words;// bf16: the stored codes ARE the bf16 operands
    }
}

[[nodiscard]] Sample make_swiglu_sample(Rng &rng, QwenWeightFormat format, uint32_t m, uint32_t n,
                                        uint32_t k) {
    switch (format) {
        case QwenWeightFormat::q8_0: return make_q8_sample(rng, m, n, k);
        case QwenWeightFormat::fp8_e4m3: return make_fp8_sample(rng, m, n, k);
        default: return make_sample(rng, m, n, k);
    }
}

// One differential case of the fused kernel: `gemm` is a QwenNativeGemm or a
// QwenVkCoopmatGemm (same build_swiglu_dispatch signature).
template <typename Gemm>
void run_swiglu_case(Gemm &gemm, Device &dev, Stream &stream, Rng &rng, QwenWeightFormat format,
                     uint32_t group, uint32_t m, uint32_t n, uint32_t k, bool cpu_oracle) {
    auto gate = make_swiglu_sample(rng, format, m, n, k);
    auto up = make_swiglu_sample(rng, format, m, n, k);
    // The fused kernel reads ONE activation matrix for both projections.
    up.x = gate.x;
    up.x_bf16 = gate.x_bf16;
    const auto name = luisa::format("fused swiglu {} M={} N={} K={}",
                                    qwen_weight_format_name(format), m, n, k);
    auto bx = upload(dev, stream, gate.x);
    auto bwg = upload(dev, stream, gate.words);
    auto bsg = upload(dev, stream, gate.scales);
    auto bwu = upload(dev, stream, up.words);
    auto bsu = upload(dev, stream, up.scales);
    auto by = dev.create_buffer<float>(size_t(m) * n);
    luisa::string error;
    auto command = gemm.build_swiglu_dispatch(bx.view(), bwg.view(), bsg.view(), bwu.view(),
                                              bsu.view(), by.view(), m, n, k, &error);
    if (command == nullptr) {
        check(false, (name + " dispatch").c_str(), error);
        return;
    }
    stream << std::move(command) << synchronize();
    auto got = download(stream, by, size_t(m) * n);
    // ---- the UNFUSED arm: the same GEMM twice + SwiGLU on the host ---------------
    const auto run_plain = [&](Buffer<uint32_t> &w, Buffer<float> &sc, const char *label) {
        auto y = dev.create_buffer<float>(size_t(m) * n);
        luisa::string e;
        auto cmd = gemm.build_dispatch(false, bx.view(), w.view(), sc.view(), bx.view(), y.view(),
                                       m, n, k, &e);
        if (cmd == nullptr) {
            check(false, (name + " " + label + " dispatch").c_str(), e);
            return luisa::vector<float>{};
        }
        stream << std::move(cmd) << synchronize();
        return download(stream, y, size_t(m) * n);
    };
    auto gate_dev = run_plain(bwg, bsg, "gate");
    auto up_dev = run_plain(bwu, bsu, "up");
    if (!gate_dev.empty() && !up_dev.empty()) {
        luisa::vector<float> unfused;
        if (ref_qwen_swiglu(gate_dev, up_dev, unfused).ok()) {
            check_agreement(got, unfused, kOracleTol,
                            (name + " vs 2-GEMM + SwiGLU").c_str());
        } else {
            check(false, (name + " unfused").c_str(), "ref_qwen_swiglu refused the operands");
        }
    }
    // ---- CPU double oracle on the widened weights + BF16 activation --------------
    if (cpu_oracle) {
        const auto wg = swiglu_widened_words(gate, format, group);
        const auto wu = swiglu_widened_words(up, format, group);
        luisa::vector<float> gate_ref;
        luisa::vector<float> up_ref;
        luisa::vector<float> exact;
        const auto ok =
            ref_qwen_matmul(QwenWeightFormat::bf16, gate.x_bf16, wg, {}, {}, false, m, n, k, group,
                            gate_ref)
                .ok() &&
            ref_qwen_matmul(QwenWeightFormat::bf16, gate.x_bf16, wu, {}, {}, false, m, n, k, group,
                            up_ref)
                .ok();
        if (!ok || !ref_qwen_swiglu(gate_ref, up_ref, exact).ok()) {
            check(false, (name + " cpu oracle").c_str(), "the reference matmul refused the shape");
            return;
        }
        check_agreement(got, exact, kOracleTol, (name + " vs widened-bf16 cpu oracle").c_str());
    }
}

// Shapes: every prefill row count the accelerator takes (1..1024, aligned and ragged),
// every N convention of the model (256/300/1024/9216) and three K blocks, plus the
// real FFN geometry (N = 9216, K = 2560) which only gets the device oracle (a CPU
// double pass over 24 G products would dominate the suite).
struct SwigluShape {
    uint32_t m, n, k;
    bool cpu;
};
constexpr SwigluShape kSwigluShapes[] = {
    {1u, 256u, 256u, true},
    {15u, 300u, 512u, true},
    {16u, 256u, 256u, true},
    {17u, 300u, 512u, true},
    {63u, 256u, 256u, true},
    {64u, 300u, 256u, true},
    {65u, 256u, 256u, true},
    {129u, 256u, 128u, true},
    {256u, 300u, 64u, true},
    {1024u, 128u, 64u, true},
    {64u, 9216u, 2560u, false},
    {256u, 1024u, 2560u, false},
    {1024u, 9216u, 2560u, false},
};

void test_swiglu_cuda(Device &dev, Stream &stream, Rng &rng) {
    // BF16 (the stored codes ARE the mma operands).
    {
        QwenNativeGemm gemm;
        QwenNativeGemmConfig cfg{};
        if (auto status = gemm.create(dev, QwenWeightFormat::bf16, cfg); !status.ok()) {
            check(false, "fused swiglu bf16 create",
                  luisa::format("{}: {}", status.message, status.detail));
            return;
        }
        check(gemm.has_swiglu(), "native gemm compiles the fused SwiGLU kernel for bf16");
        std::printf("fused swiglu bf16: tile %ux%ux%u, %u warps, cold JIT %.1f ms\n",
                    gemm.swiglu_config().block_m, gemm.swiglu_config().block_n,
                    gemm.swiglu_config().block_k, gemm.swiglu_config().warps,
                    gemm.swiglu_jit_ms());
        for (const auto &shape : kSwigluShapes) {
            run_swiglu_case(gemm, dev, stream, rng, QwenWeightFormat::bf16, kGroup, shape.m,
                            shape.n, shape.k, shape.cpu);
        }
        gemm.reset();
        check(!gemm.has_swiglu(), "native gemm reset() drops the fused SwiGLU kernel");
    }
    // FP8 E4M3 (codes widened and group-scaled on the way into the shared tile).
    {
        QwenNativeGemm gemm;
        QwenNativeGemmConfig cfg{};
        if (auto status = gemm.create(dev, QwenWeightFormat::fp8_e4m3, cfg); !status.ok()) {
            check(false, "fused swiglu fp8 create",
                  luisa::format("{}: {}", status.message, status.detail));
        } else {
            check(gemm.has_swiglu(), "native gemm compiles the fused SwiGLU kernel for fp8");
            for (const auto &shape : kSwigluShapes) {
                run_swiglu_case(gemm, dev, stream, rng, QwenWeightFormat::fp8_e4m3, kGroup, shape.m,
                                shape.n, shape.k, shape.cpu);
            }
            gemm.reset();
        }
    }
    // Q8_0: the measured `bf16_widen` realization (what `auto` resolves to) has a fused
    // variant; the two int8 realizations must report NO fused kernel, so the engine
    // keeps the 3-launch chain for them.
    {
        QwenNativeGemm gemm;
        QwenNativeGemmConfig cfg{};
        if (auto status = gemm.create(dev, QwenWeightFormat::q8_0, cfg); !status.ok()) {
            check(false, "fused swiglu q8 create",
                  luisa::format("{}: {}", status.message, status.detail));
        } else {
            check(gemm.has_swiglu() && gemm.q8_mode_for_rows(16u) == QwenNativeQ8Mode::bf16_widen,
                  "native gemm compiles the fused SwiGLU kernel for Q8_0 (bf16_widen)");
            for (const auto &shape : kSwigluShapes) {
                run_swiglu_case(gemm, dev, stream, rng, QwenWeightFormat::q8_0, 32u, shape.m,
                                shape.n, shape.k, shape.cpu);
            }
            gemm.reset();
        }
        for (auto mode : {QwenNativeQ8Mode::int8_mma, QwenNativeQ8Mode::dp4a}) {
            auto explicit_cfg = cfg;
            explicit_cfg.q8_mode = mode;
            QwenNativeGemm int8_gemm;
            if (auto status = int8_gemm.create(dev, QwenWeightFormat::q8_0, explicit_cfg);
                !status.ok()) {
                check(false, (luisa::format("fused swiglu q8 {} create",
                                            qwen_native_q8_mode_name(mode)))
                                 .c_str(),
                      luisa::format("{}: {}", status.message, status.detail));
                continue;
            }
            check(!int8_gemm.has_swiglu(),
                  (luisa::format("native q8 {} has no fused SwiGLU kernel (3-launch fallback)",
                                 qwen_native_q8_mode_name(mode)))
                      .c_str());
            luisa::string error;
            auto bx = dev.create_buffer<float>(size_t(16u) * 64u);
            auto bw = dev.create_buffer<uint32_t>(size_t(256u) * 64u / 4u);
            auto bs = dev.create_buffer<float>(size_t(256u) * (64u / 32u));
            auto by = dev.create_buffer<float>(size_t(16u) * 256u);
            auto command = int8_gemm.build_swiglu_dispatch(bx.view(), bw.view(), bs.view(),
                                                           bw.view(), bs.view(), by.view(), 16u,
                                                           256u, 64u, &error);
            check(command == nullptr && !error.empty(),
                  "build_swiglu_dispatch refuses an object without the fused kernel");
            int8_gemm.reset();
        }
    }
}

void test_vk_coopmat_swiglu(Device &dev, Stream &stream, Rng &rng) {
    for (auto format : {QwenWeightFormat::bf16, QwenWeightFormat::q8_0, QwenWeightFormat::fp8_e4m3}) {
        const auto fmt_name = luisa::string{qwen_weight_format_name(format)};
        QwenVkCoopmatGemm gemm;
        QwenVkCoopmatConfig cfg{};
        cfg.fp8_group = kGroup;
        if (dev.extension<compute::VulkanExtensionStatusExt>() == nullptr) {
            // Non-VK backend: the object must fail closed and build no fused command.
            auto status = gemm.create(dev, format, cfg);
            check(!status.ok() && !gemm.valid(),
                  "vk coopmat fused swiglu fails closed on a non-vk backend");
            check(!gemm.has_swiglu(), "a failed vk coopmat create has no fused kernel");
            continue;
        }
        if (auto status = gemm.create(dev, format, cfg); !status.ok()) {
            std::printf("SKIP: vk coopmat fused swiglu (%s): %s%s%s\n", fmt_name.c_str(),
                        status.message.c_str(), status.detail.empty() ? "" : ": ",
                        status.detail.c_str());
            check(!gemm.valid() && !gemm.has_swiglu(),
                  "vk coopmat fused swiglu is invalid after a failed create");
            continue;
        }
        check(gemm.has_swiglu(), (luisa::format("vk coopmat compiles the fused SwiGLU kernel ({})",
                                                fmt_name))
                                     .c_str());
        check(qwen_vk_coopmat_gemm_swiglu_shared_bytes(gemm.config()) == 38912u,
              "vk coopmat fused swiglu keeps its 38,912 B shared footprint");
        std::printf("fused swiglu vk %s: tile %ux%ux%u, %u warps, %u B shared, cold JIT %.1f ms\n",
                    fmt_name.c_str(), gemm.config().block_m, gemm.config().block_n,
                    gemm.config().block_k, gemm.config().warps,
                    qwen_vk_coopmat_gemm_swiglu_shared_bytes(gemm.config()),
                    gemm.swiglu_jit_ms());
        const auto group = format == QwenWeightFormat::q8_0 ? 32u : kGroup;
        for (const auto &shape : kSwigluShapes) {
            // The FP8 realization needs group | K, which every measured shape satisfies.
            run_swiglu_case(gemm, dev, stream, rng, format, group, shape.m, shape.n, shape.k,
                            shape.cpu);
        }
        stream << synchronize();
        gemm.reset();
        check(!gemm.has_swiglu(), "vk coopmat reset() drops the fused SwiGLU kernel");
    }
}
int main(int argc, char **argv) {
    unbuffered_output();
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr,
                     "usage: %s <backend>\n"
                     "  backend is explicit (e.g. cuda, dx, vk); the CUDA tensor-core PREFILL GEMM\n"
                     "  needs NativeShaderExt/CUDA_NVRTC, so every other backend SKIPs.\n",
                     argv[0]);
        return 2;
    }
    // The device-free contract is checked on every backend.
    test_contract();
    // SHAPE-SPECIALIZED DISPATCH TABLES (plan P2-4): the measured tile tables and the
    // shape rules that select a row, on the host.
    test_dispatch_tables();
    // FUSED FFN gate+up SwiGLU GEMM (plan.md P1-3): device-free contract of both the
    // CUDA and the Vulkan fused kernels (sources, entry names, shared budget).
    test_swiglu_contract();
    test_cuda_tile_contract();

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
    // ---- VULKAN MATRIX CORES (plan P0-2) -------------------------------------
    // Runs on EVERY backend: on vk it differential-tests the cooperative-matrix
    // prefill GEMM and the DP4A Q8_0 MT GEMM against the CPU oracles above; on
    // cuda/dx it asserts that both fail closed instead of silently running
    // something else.
    {
        Rng vk_rng{0x5eed1234u};
        test_vk_coopmat(device, stream, vk_rng, backend);
        test_vk_dp4a(device, stream, vk_rng, backend);
        // FUSED FFN gate+up SwiGLU GEMM (plan.md P1-3), Vulkan arm: on vk it
        // differential-tests the fused cooperative-matrix kernel, off vk it asserts
        // the fail-closed answer.
        test_vk_coopmat_swiglu(device, stream, vk_rng);
    }

    if (backend != "cuda" || device.extension<NativeShaderExt>() == nullptr) {
        // The CUDA native Tile IR FP8 GEMM must ALSO answer fail-closed here, and
        // it must do so before any device work: this is the arm that keeps the
        // DX/VK suites green.
        test_cuda_tile_fail_closed(device, backend.c_str(), backend == "cuda");
        std::printf("SKIP: native tensor GEMM requires the cuda backend with NativeShaderExt "
                    "(CUDA_NVRTC); backend '%s' %s. The DSL MT/legacy GEMM covers this "
                    "backend and is tested by test_qwen_ops_dsl.\n",
                    backend.c_str(),
                    backend == "cuda" ? "has no NativeShaderExt" : "has no native CUDA route");
        return summarize("qwen native tensor gemm", argv[1]);
    }

    QwenNativeGemm gemm;
    QwenNativeGemmConfig cfg{};
    if (auto status = gemm.create(device, QwenWeightFormat::bf16, cfg); !status.ok()) {
        std::printf("SKIP: the CUDA tensor-core prefill GEMM could not be compiled at run time "
                    "(%s%s%s) - no NVRTC or sm_80+ hardware. The engine falls back to the DSL "
                    "MT kernel, which is what this SKIP documents.\n",
                    status.message.c_str(), status.detail.empty() ? "" : ": ",
                    status.detail.c_str());
        return summarize("qwen native tensor gemm", argv[1]);
    }
    check(gemm.valid(), "native gemm compiled through NativeShaderExt/CUDA_NVRTC");
    check(gemm.has_residual(), "native gemm compiled the residual variant");
    check(gemm.bindings().size() == 5u, "native gemm reflects five buffer bindings");
    check(gemm.bindings().size() == 5u &&
              gemm.bindings()[0].usage == Usage::READ &&
              gemm.bindings()[1].usage == Usage::READ &&
              gemm.bindings()[2].usage == Usage::READ &&
              gemm.bindings()[3].usage == Usage::READ &&
              gemm.bindings()[4].usage == Usage::READ_WRITE,
          "native gemm binding usages are x/w/scales/residual READ and y READ_WRITE");
    std::printf("native gemm: %s %u tile(s) %ux%ux%u default, %u warps, table mode %s, "
                "cold JIT %.1f ms\n",
                qwen_weight_format_name(gemm.format()), gemm.tile_count(),
                gemm.config().block_m, gemm.config().block_n, gemm.config().block_k,
                gemm.config().warps, gemm.table_mode() ? "on" : "off", gemm.jit_ms());

    Rng rng;
    test_ragged(gemm, device, stream, rng);
    test_model_shapes(gemm, device, stream, rng);
    // The shape-specialized table itself: several tiles from one object, each against
    // the BF16-activation oracle (plan P2-4).
    test_table_tiles(gemm, device, stream, rng);
    test_sequence_and_lifetime(gemm, device, stream, rng);
    test_fp8(device, stream, rng);
    
    // Q8_0 realizations (plan P0-1): the three arms, each on its own object and
    // then the automatic pair, over ragged M/N/K in both epilogues.
    test_q8_modes(device, stream, rng);
      // FUSED FFN gate+up SwiGLU GEMM (plan.md P1-3), CUDA arm: bf16, fp8 and Q8_0
      // (bf16_widen) differential cases, plus the fail-closed answer of the two int8
      // realizations.
      test_swiglu_cuda(device, stream, rng);

    // ---------------------------------------------------------------------
    // CUDA native Tile IR FP8 GEMM: a SEPARATE accelerator on a separate route.
    // Its absence (no opt-in, no CUDA 13.4+ toolchain, unsupported SM) must never
    // change the result of any arm above.
    // ---------------------------------------------------------------------
    {
        QwenCudaTileGemm tile_gemm;
        if (!qwen_cuda_tile_gemm_native_route_requested()) {
            auto status = tile_gemm.create(device, QwenCudaTileGemmConfig{});
            check(!status.ok() && !tile_gemm.valid(),
                  "cuda tile gemm refuses to build without LUISA_CUDA_TILE_IR=1");
            check(status.message.find("LUISA_CUDA_TILE_IR") != luisa::string::npos,
                  "cuda tile gemm names LUISA_CUDA_TILE_IR in its refusal");
            check(status.code == StatusCode::unsupported,
                  "cuda tile gemm reports unsupported when the route is not requested");
            std::printf("SKIP: the CUDA native Tile IR FP8 GEMM requires the run-time opt-in "
                        "LUISA_CUDA_TILE_IR=1 (set it to cover the typed-FP8 Tile arm); every "
                        "other arm above already ran and is unchanged.\n");
        } else if (auto status = tile_gemm.create(device, QwenCudaTileGemmConfig{}); !status.ok()) {
            check(false, "cuda tile gemm create", luisa::format("{}: {}", status.message, status.detail));
        } else {
            check(tile_gemm.valid(), "cuda tile gemm created on the CUDA native Tile IR route");
            check(tile_gemm.shader_count() == 0u,
                  "cuda tile gemm compiles lazily (the probe is not a shape shader)");
            check(tile_gemm.probe_ms() > 0.0, "cuda tile gemm timed its typed-FP8 compile probe");
            std::printf("cuda tile gemm: native Tile FP8 storage, tile %ux%ux%u, probe %.1f ms, "
                        "ragged-N %s\n",
                        tile_gemm.config().tile_m, tile_gemm.config().tile_n,
                        tile_gemm.config().tile_k, tile_gemm.probe_ms(),
                        tile_gemm.supports_ragged_columns() ?
                            "supported (partial FP8 tile load compiled)" :
                            "REFUSED (this target rejects partial FP8 tile loads; N must be a "
                            "multiple of tile_n)");
            test_cuda_tile_shapes(tile_gemm, device, stream, rng);
            test_cuda_tile_shared_words(tile_gemm, device, stream, rng);
            test_cuda_tile_cache_and_alias(tile_gemm, device, stream, rng);
            check(tile_gemm.compile_count() != 0u, "cuda tile gemm reported its lazy compiles");
            std::printf("cuda tile gemm: %u lazy compiles, %u cache hits, %.1f ms JIT\n",
                        tile_gemm.compile_count(), tile_gemm.cache_hits(), tile_gemm.jit_ms());
            stream << synchronize();
            tile_gemm.reset();
            check(!tile_gemm.valid(), "cuda tile gemm reset() destroys the cached shaders");
        }
    }

    // Destroy the native shaders explicitly (before the device) and prove the
    // object reports itself invalid afterwards.
    stream << synchronize();
    gemm.reset();
    check(!gemm.valid(), "native gemm reset() destroys the shader instances");
    return summarize("qwen native tensor gemm", argv[1]);
}
