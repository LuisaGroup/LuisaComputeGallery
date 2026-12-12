// Standalone Qwen4-35B-A3B microbenchmark, roofline, MoE offload sweep,
// N-gram/PLE sweep and zero-overhead verification suite (Plan 05 section 5).
//
// Usage:
//   benchmark_qwen4 <dx|vk|cuda> [--suite all|ops|offload|ngram|e2e]
//                   [--iters N] [--warmup N]
//                   [--format bf16|fp8_e4m3|q8_0|w4_a16]
//                   [--quick] [--out <dir>] [--help]
//
// Suites (Plan 05 section 5):
//   ops      DSL vs CUDA NVRTC A/B operator matrix at the canonical
//            Qwen4-35B-A3B dimensions (H=2048, C=4, SW=8192, B=32,
//            gdn 16/32 x 128, qsa 16/2 x 256, idx 4 x 256, block 4,
//            top-k 512, moe_intermediate 512): 4-stream hyper-connections,
//            GDN recurrence + chunk-64, QSA indexer scan at context
//            4K/32K/128K (+256K full), canonical head_dim=256 sparse main
//            attention, MoE expert forward at M = 1/2/4/8/64, untied LM head
//            GEMV. On cuda both kernel modes run on the SAME buffers and the
//            nvrtc/dsl speedup + max|delta| are printed; on dx/vk every NVRTC
//            arm prints an explicit SKIPPED line (never silently dropped).
//   offload  MoE offload sweep (Qwen4WeightStore + ReadOnlyBufferManager on
//            mock_offload_stress): formats x page hints (2/4/6 MiB) x
//            simulated hit rates (0/50/100%), reporting prepare_ms,
//            evictions, upload bytes and effective PCIe GB/s.
//   ngram    Qwen4PleNgramProvider sweep: T = 1/4/16/64 (+256 full) x
//            bf16/q8_0/q5_1/iq4_nl x host_fiber(workers 1/2/4/8) vs
//            device_shader, reporting hash/fiber/upload breakdowns, rows/ms
//            and h2d bytes.
//   e2e      Qwen4Engine (mock_small with MTP): prefill(T=32) + 16 decode
//            steps with MTP OFF vs MTP ON (draft_depth=3, temperature=0.8),
//            TTFT / TPOT / acceptance rate, Qwen4MemSnapshot, and the
//            QWEN4_ENABLE_BENCHMARK build status. With --out <dir> and a
//            QWEN4_ENABLE_BENCHMARK=1 build, exports steps.csv, kernels.csv,
//            memory.csv, summary.json and trace.json via
//            Qwen4BenchContext::export_all and prints the console summary.
//
// Timing discipline (identical to benchmark_qwen_decode): command recording
// is EXCLUDED from every sample; one sample = one command-list submission +
// one final stream synchronization. median/min/p95 use the same definitions
// (linear-interpolation p95, numpy "linear" / R type 7) as
// scripts/benchmark_qwen.py. Cache resistance: every weight/state matrix
// smaller than 64 MiB is rotated across independent replicas (target >= 128
// MiB of distinct addresses, capped at 8 replicas by VRAM; the exact replica
// count is printed in every RESULT row).
//
// C++23, no exceptions, no RTTI. Ordinary failures are Status values.
#include <luisa/luisa-compute.h>
#include <luisa/core/clock.h>
#include <luisa/core/stl/filesystem.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "qwen_device_test_utils.h"

#include "inference/qwen4/qwen4_backend_ops.h"
#include "inference/qwen4/qwen4_benchmark.h"
#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_engine.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_mtp.h"
#include "inference/qwen4/qwen4_ngram.h"
#include "inference/qwen4/qwen4_qsa_cache.h"
#include "inference/qwen4/qwen4_weights.h"
#include "inference/qwen3_5/engine.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace qwen_test;

namespace {

// ---------------------------------------------------------------------------
// Canonical Qwen4-35B-A3B dimensions (Plan 05 section 5.1).
// ---------------------------------------------------------------------------
constexpr uint32_t kH = 2048u;      // hidden size
constexpr uint32_t kC = 4u;         // hyper-connection streams
constexpr uint32_t kSW = 8192u;     // stream width C*H
constexpr uint32_t kB = 32u;        // HC bottleneck
constexpr uint32_t kGdnQk = 16u;    // GDN q/k heads
constexpr uint32_t kGdnVh = 32u;    // GDN v heads
constexpr uint32_t kGdnD = 128u;    // GDN head dim
constexpr uint32_t kQsaQh = 16u;    // QSA query heads
constexpr uint32_t kQsaKvh = 2u;    // QSA kv heads
constexpr uint32_t kQsaD = 256u;    // QSA head dim (canonical)
constexpr uint32_t kIdxQh = 4u;     // QSA indexer query heads
constexpr uint32_t kIdxD = 256u;    // QSA indexer head dim (canonical)
constexpr uint32_t kBlk = 4u;       // QSA block size
constexpr uint32_t kTopK = 512u;    // QSA selected blocks
constexpr uint32_t kMoeI = 512u;    // MoE intermediate size
constexpr uint32_t kLmVocab = 248320u;
constexpr float kEps = 1.0e-6f;
constexpr float kRopeTheta = 1.0e7f;
constexpr uint32_t kRopeDims = 64u;
// max_selected = top_k*block + block = 2052; row_stride = max_selected + 1.
constexpr uint32_t kMaxSelected = kTopK * kBlk + kBlk;
constexpr uint32_t kRowStride = kMaxSelected + 1u;

// ---------------------------------------------------------------------------
// CLI.
// ---------------------------------------------------------------------------
enum class Suite : uint32_t { all = 0, ops, offload, ngram, e2e };

struct Options {
    luisa::string backend;
    Suite suite{Suite::all};
    uint32_t iters{10u};
    uint32_t warmup{2u};
    bool iters_set{false};
    bool warmup_set{false};
    Qwen4WeightFormat format{Qwen4WeightFormat::bf16};
    bool quick{false};
    luisa::string out_dir;
    bool help{false};
};

[[nodiscard]] const char *kUsage =
    "usage: benchmark_qwen4 <dx|vk|cuda> [--suite all|ops|offload|ngram|e2e]\n"
    "                      [--iters N] [--warmup N]\n"
    "                      [--format bf16|fp8_e4m3|q8_0|w4_a16]\n"
    "                      [--quick] [--out <dir>] [--help]\n"
    "  --quick   compact iteration counts and lighter shapes for fast CI\n"
    "            (default --iters 4 --warmup 1; LM head N=65536; indexer\n"
    "            sweep up to 128K context; n-gram sweep up to T=64)\n";

[[nodiscard]] bool parse_u32(const char *s, uint32_t &out) {
    if (s == nullptr || *s == '\0') { return false; }
    char *end = nullptr;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (end == s || *end != '\0' || v == 0ul || v > 1000000ul) { return false; }
    out = static_cast<uint32_t>(v);
    return true;
}

[[nodiscard]] bool parse_cli(int argc, char **argv, Options &opt) {
    if (argc < 2) { return false; }
    for (int i = 1; i < argc; ++i) {
        const luisa::string_view arg{argv[i]};
        if (arg == "--help" || arg == "-h") {
            opt.help = true;
            return true;
        }
        if (arg == "--quick") {
            opt.quick = true;
        } else if (arg == "--suite") {
            if (++i >= argc) { return false; }
            const luisa::string_view v{argv[i]};
            if (v == "all") {
                opt.suite = Suite::all;
            } else if (v == "ops") {
                opt.suite = Suite::ops;
            } else if (v == "offload") {
                opt.suite = Suite::offload;
            } else if (v == "ngram") {
                opt.suite = Suite::ngram;
            } else if (v == "e2e") {
                opt.suite = Suite::e2e;
            } else {
                std::fprintf(stderr, "unknown --suite '%s'\n", argv[i]);
                return false;
            }
        } else if (arg == "--iters") {
            if (++i >= argc || !parse_u32(argv[i], opt.iters)) { return false; }
            opt.iters_set = true;
        } else if (arg == "--warmup") {
            if (++i >= argc || !parse_u32(argv[i], opt.warmup)) { return false; }
            opt.warmup_set = true;
        } else if (arg == "--format") {
            if (++i >= argc) { return false; }
            auto fmt = parse_qwen4_weight_format(argv[i]);
            if (!fmt.ok()) {
                std::fprintf(stderr, "unknown --format '%s'\n", argv[i]);
                return false;
            }
            opt.format = *fmt.value;
        } else if (arg == "--out") {
            if (++i >= argc) { return false; }
            opt.out_dir = argv[i];
        } else if (arg[0] == '-') {
            std::fprintf(stderr, "unknown option '%s'\n", argv[i]);
            return false;
        } else if (opt.backend.empty()) {
            opt.backend = argv[i];
        } else {
            std::fprintf(stderr, "unexpected positional argument '%s'\n", argv[i]);
            return false;
        }
    }
    if (opt.backend.empty()) { return false; }
    if (opt.quick) {
        if (!opt.iters_set) { opt.iters = 4u; }
        if (!opt.warmup_set) { opt.warmup = 1u; }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Statistics (identical definitions to benchmark_qwen_decode.cpp).
// ---------------------------------------------------------------------------
[[nodiscard]] double median(luisa::vector<double> v) {
    std::sort(v.begin(), v.end());
    const auto n = v.size();
    if (n == 0u) { return 0.0; }
    return n % 2u ? v[n / 2u] : (v[n / 2u - 1u] + v[n / 2u]) * 0.5;
}

[[nodiscard]] double percentile(luisa::vector<double> v, double pct) {
    if (v.empty()) { return 0.0; }
    std::sort(v.begin(), v.end());
    if (v.size() == 1u) { return v.front(); }
    const auto pos = static_cast<double>(v.size() - 1u) * pct / 100.0;
    const auto lo = static_cast<size_t>(std::floor(pos));
    const auto hi = static_cast<size_t>(std::ceil(pos));
    if (lo == hi) { return v[lo]; }
    return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

[[nodiscard]] double min_of(const luisa::vector<double> &v) {
    return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}

// ---------------------------------------------------------------------------
// RESULT rows + aligned summary tables.
// ---------------------------------------------------------------------------
struct ResultRow {
    luisa::string suite;
    luisa::string op;
    luisa::string mode;
    luisa::string backend;
    luisa::string shape;
    uint32_t iters{0u};
    uint32_t replicas{1u};
    double min_ms{0.0};
    double median_ms{0.0};
    double p95_ms{0.0};
    double gbps{0.0};   // effective GB/s at the median
    double gflops{0.0}; // effective GFLOP/s at the median
    double max_delta{-1.0}; // < 0 -> N/A
    bool ok{true};
};

void print_result_header() {
    std::printf("# RESULT columns: suite,op,mode,backend,shape,iters,replicas,"
                "min_ms,median_ms,p95_ms,eff_GBps,eff_GFLOPs,max_delta,status\n");
}

void print_result(const ResultRow &r) {
    char delta[32];
    if (r.max_delta >= 0.0) {
        std::snprintf(delta, sizeof(delta), "%.6g", r.max_delta);
    } else {
        std::snprintf(delta, sizeof(delta), "NA");
    }
    std::printf("RESULT,%s,%s,%s,%s,%s,%u,%u,%.9f,%.9f,%.9f,%.3f,%.3f,%s,%s\n",
                r.suite.c_str(), r.op.c_str(), r.mode.c_str(), r.backend.c_str(),
                r.shape.c_str(), r.iters, r.replicas, r.min_ms, r.median_ms, r.p95_ms,
                r.gbps, r.gflops, delta, r.ok ? "ok" : "FAILED");
    std::fflush(stdout);
}

void print_skip_nvrtc(const char *suite, const char *op, const char *shape,
                      const char *backend) {
    std::printf("SKIPPED,cuda_nvrtc,%s,%s,unsupported on %s\n", suite, op, shape, backend);
    std::printf("SKIPPED cuda_nvrtc (%s: unsupported on %s)\n", op, backend);
    std::fflush(stdout);
}

void print_ratio(const char *suite, const char *op, const char *shape, double dsl_ms,
                 double nvrtc_ms, double max_delta) {
    const double speedup = nvrtc_ms > 0.0 ? dsl_ms / nvrtc_ms : 0.0;
    char delta[32];
    if (max_delta >= 0.0) {
        std::snprintf(delta, sizeof(delta), "%.6g", max_delta);
    } else {
        std::snprintf(delta, sizeof(delta), "NA");
    }
    std::printf("RATIO,%s,%s,%s,speedup_dsl_over_nvrtc=%.3f,max_delta=%s\n", suite, op,
                shape, speedup, delta);
    std::fflush(stdout);
}

void print_summary_table(const char *suite, const Options &opt,
                         const luisa::vector<ResultRow> &rows) {
    std::printf("\n---- %s summary (backend=%s format=%s iters=%u warmup=%u%s) ----\n",
                suite, opt.backend.c_str(),
                luisa::string{qwen4_weight_format_name(opt.format)}.c_str(), opt.iters,
                opt.warmup, opt.quick ? " quick" : "");
    std::printf("%-22s %-10s %-22s %10s %10s %10s %9s %10s %11s %s\n", "op", "mode",
                "shape", "med_ms", "min_ms", "p95_ms", "GB/s", "GFLOP/s", "max|delta|",
                "status");
    for (const auto &r : rows) {
        char delta[16];
        if (r.max_delta >= 0.0) {
            std::snprintf(delta, sizeof(delta), "%.3g", r.max_delta);
        } else {
            std::snprintf(delta, sizeof(delta), "-");
        }
        std::printf("%-22s %-10s %-22s %10.6f %10.6f %10.6f %9.2f %10.2f %11s %s\n",
                    r.op.c_str(), r.mode.c_str(), r.shape.c_str(), r.median_ms, r.min_ms,
                    r.p95_ms, r.gbps, r.gflops, delta, r.ok ? "ok" : "FAILED");
    }
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------
// Shared benchmark context.
// ---------------------------------------------------------------------------
struct Bench {
    Device &dev;
    Stream &stream;
    const Options &opt;
    bool is_cuda{false};

    Bench(Device &d, Stream &s, const Options &o)
        : dev(d), stream(s), opt(o), is_cuda(o.backend == "cuda") {}

    // Times `record` (which records one iteration into a fresh CommandList;
    // iteration index selects the buffer replica). Recording is excluded from
    // every sample; one sample = one submit + one stream synchronization.
    template<typename F>
    [[nodiscard]] luisa::vector<double> time_arm(F &&record, bool &ok) {
        for (uint32_t w = 0u; w < opt.warmup; ++w) {
            CommandList cmd;
            record(cmd, w);
            stream << cmd.commit() << synchronize();
        }
        luisa::vector<double> samples;
        samples.reserve(opt.iters);
        for (uint32_t i = 0u; i < opt.iters; ++i) {
            CommandList cmd;
            record(cmd, i + opt.warmup);
            Clock clock;
            clock.tic();
            stream << cmd.commit() << synchronize();
            const double ms = clock.toc();
            if (!ok) { break; }
            samples.push_back(ms);
        }
        return samples;
    }

    [[nodiscard]] ResultRow make_row(luisa::string suite, luisa::string op,
                                     luisa::string mode, luisa::string shape,
                                     uint32_t replicas, double bytes, double flops,
                                     const luisa::vector<double> &samples, bool ok,
                                     double max_delta = -1.0) {
        ResultRow r;
        r.suite = std::move(suite);
        r.op = std::move(op);
        r.mode = std::move(mode);
        r.backend = opt.backend;
        r.shape = std::move(shape);
        r.iters = static_cast<uint32_t>(samples.size());
        r.replicas = replicas;
        r.ok = ok;
        r.max_delta = max_delta;
        if (!samples.empty()) {
            r.min_ms = min_of(samples);
            r.median_ms = median(samples);
            r.p95_ms = percentile(samples, 95.0);
            if (r.median_ms > 0.0) {
                r.gbps = bytes / r.median_ms * 1.0e-6;
                r.gflops = flops / r.median_ms * 1.0e-6;
            }
        }
        print_result(r);
        return r;
    }
};

// Cache-resistance replica policy: rotate across enough independent replicas
// to cover >= 128 MiB of distinct addresses (well past the 64 MiB L2 of the
// RTX 4080 SUPER), capped at 8 replicas by VRAM; single replica for matrices
// that already exceed 64 MiB.
[[nodiscard]] uint32_t replica_count_for(uint64_t bytes) {
    if (bytes == 0u || bytes >= 64ull * 1024ull * 1024ull) { return 1u; }
    const uint64_t target = 128ull * 1024ull * 1024ull;
    const uint64_t r = target / bytes + 1u;
    return static_cast<uint32_t>(std::min<uint64_t>(r, 8u));
}

// BufferView readback (the qwen_test::download helper takes a Buffer).
template<typename T>
[[nodiscard]] luisa::vector<T> download_view(Stream &stream, BufferView<T> view) {
    luisa::vector<T> out(view.size());
    if (view.size() != 0u) {
        stream << view.copy_to(luisa::span<T>{out}) << synchronize();
    }
    return out;
}

[[nodiscard]] bool all_finite(luisa::span<const float> v) {
    for (const float x : v) {
        if (!std::isfinite(x)) { return false; }
    }
    return true;
}

[[nodiscard]] double max_abs_delta(luisa::span<const float> a, luisa::span<const float> b) {
    if (a.size() != b.size()) { return -1.0; }
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(double(a[i]) - double(b[i]));
        if (d > m) { m = d; }
    }
    return m;
}

// Packed weight helper (same ABI as the engine's weight store).
struct PackedWeight {
    luisa::vector<uint32_t> words;
    luisa::vector<float> scales;
    luisa::vector<float> dequant; // [N, K] (empty when not requested)
};

[[nodiscard]] PackedWeight pack_weight(luisa::span<const float> w, uint32_t N, uint32_t K,
                                       Qwen4WeightFormat fmt, uint32_t group,
                                       bool want_dequant) {
    PackedWeight out;
    const uint64_t elements = static_cast<uint64_t>(N) * K;
    uint64_t words = 0u, scales = 0u;
    switch (fmt) {
        case Qwen4WeightFormat::bf16: words = (elements + 1u) / 2u; break;
        case Qwen4WeightFormat::fp8_e4m3:
            words = (elements + 3u) / 4u;
            scales = static_cast<uint64_t>(N) * ((K + 63u) / 64u);
            break;
        case Qwen4WeightFormat::q8_0:
            words = elements / 4u;
            scales = static_cast<uint64_t>(N) * (K / 32u);
            break;
        case Qwen4WeightFormat::w4_a16:
            words = elements / 8u;
            scales = static_cast<uint64_t>(N) * (K / group);
            break;
    }
    out.words.resize(static_cast<size_t>(words));
    out.scales.resize(static_cast<size_t>(scales));
    if (want_dequant) { out.dequant.resize(static_cast<size_t>(elements)); }
    const auto ps = qwen4_pack_matrix_f32(w, K, N, fmt, group, out.words, out.scales);
    check(ps.ok(), "pack matrix");
    if (want_dequant) {
        const auto ds =
            qwen4_dequant_matrix_f32(out.words, out.scales, K, N, fmt, group, out.dequant);
        check(ds.ok(), "dequant matrix");
    }
    return out;
}

// The canonical QSA geometry used by the QSA arms: the geometry defaults with
// the Plan-05 canonical indexer width (idx_head_dim = 256).
[[nodiscard]] Qwen4Geometry canonical_qsa_geometry() {
    Qwen4Geometry g;
    g.qsa_idx_head_dim = kIdxD;
    return g;
}

// L2-normalize every (t, head) row of a [T, heads*D] tensor in place. The real
// GDN pipeline feeds L2-normalized q/k to the recurrence (the delta rule is a
// contraction only for |k|^2 < 2, so unnormalized random rows would make the
// FP32-vs-FP64 comparison meaningless at head_dim = 128).
void l2_normalize_rows(luisa::vector<float> &x, uint32_t T, uint32_t heads, uint32_t D) {
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t h = 0u; h < heads; ++h) {
            const size_t base = (static_cast<size_t>(t) * heads + h) * D;
            double ss = 0.0;
            for (uint32_t d = 0u; d < D; ++d) { ss += double(x[base + d]) * x[base + d]; }
            const float inv = static_cast<float>(1.0 / std::sqrt(ss + 1.0e-12));
            for (uint32_t d = 0u; d < D; ++d) { x[base + d] *= inv; }
        }
    }
}

[[nodiscard]] float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Host RNE FP32 -> BF16 -> FP32 (the exact rounding the NVRTC tensor-core
// GEMM applies to its operands at the shared-tile boundary).
[[nodiscard]] float bf16_round_host(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const bool is_nan =
        ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x7FFFFFu) != 0u);
    const uint32_t rounded = (bits + (0x7FFFu + ((bits >> 16u) & 1u))) >> 16u;
    uint32_t out = (is_nan ? ((bits >> 16u) | 0x0040u) : rounded) << 16u;
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// ===========================================================================
// Suite 1: DSL vs CUDA NVRTC A/B operator matrix.
// ===========================================================================

// ---- arm 1: 4-stream hyper-connections ------------------------------------
void arm_hc(Bench &b, Qwen4BackendOps &dsl, Qwen4BackendOps *nv, luisa::vector<ResultRow> &rows) {
    Rng rng{0x4C0FFEEull};
    for (const uint32_t M : {1u, 64u}) {
        char shape[64];
        std::snprintf(shape, sizeof(shape), "M=%u", M);
        luisa::vector<float> X(M * kSW), w_norm(kSW), up_out(M * kSW), y(M * kH), inj(M * kC);
        rng.fill(X, -1.0f, 1.0f);
        rng.fill(w_norm, -0.2f, 0.2f);
        rng.fill(up_out, -2.0f, 2.0f);
        rng.fill(y, -1.0f, 1.0f);
        rng.fill(inj, -1.0f, 1.0f);
        const uint32_t replicas = replica_count_for(static_cast<uint64_t>(M) * kSW * 4u);
        // Replicas of the residual stream + up projection (the traffic).
        luisa::vector<Buffer<float>> X_bufs, up_bufs, out_bufs;
        for (uint32_t r = 0u; r < replicas; ++r) {
            X_bufs.emplace_back(upload(b.dev, b.stream, X));
            up_bufs.emplace_back(upload(b.dev, b.stream, up_out));
            out_bufs.emplace_back(b.dev.create_buffer<float>(M * kSW));
        }
        auto w_buf = upload(b.dev, b.stream, w_norm);
        auto y_buf = upload(b.dev, b.stream, y);
        auto inj_buf = upload(b.dev, b.stream, inj);
        auto norm_buf = b.dev.create_buffer<float>(M * kSW);
        auto mix_buf = b.dev.create_buffer<float>(M * kH);

        struct HcCase {
            const char *name;
            uint64_t bytes;
            uint64_t flops;
        };
        // bytes: rmsnorm reads X + w and writes norm; mix reads norm_X + up
        // and writes block_in; inject reads X + y + inj and writes X.
        const HcCase cases[3] = {
            {"hc_branch_rmsnorm", 2ull * M * kSW * 4u + kSW * 4u, 4ull * M * kSW},
            {"hc_gate_mix_avg", 2ull * M * kSW * 4u + static_cast<uint64_t>(M) * kH * 4u,
             4ull * M * kSW},
            {"hc_post_inject", 2ull * M * kSW * 4u + static_cast<uint64_t>(M) * kH * 4u +
                                   static_cast<uint64_t>(M) * kC * 4u,
             3ull * M * kSW},
        };
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            const auto &hc = cases[ci];
            auto run_mode = [&](Qwen4BackendOps &ops, const char *mode) -> ResultRow {
                bool ok = true;
                auto samples = b.time_arm(
                    [&](CommandList &cmd, uint32_t it) {
                        const uint32_t r = it % replicas;
                        Status st;
                        if (ci == 0u) {
                            st = ops.hc_branch_rmsnorm(cmd, X_bufs[r].view(), w_buf.view(),
                                                       norm_buf.view(), M, kC, kH, kEps,
                                                       Qwen4NormConvention::one_plus_w);
                        } else if (ci == 1u) {
                            st = ops.hc_gate_mix_avg(cmd, X_bufs[r].view(), up_bufs[r].view(),
                                                     mix_buf.view(), M, kC, kH);
                        } else {
                            st = ops.hc_post_inject(cmd, out_bufs[r].view(), y_buf.view(),
                                                    inj_buf.view(), M, kC, kH);
                        }
                        if (!st.ok()) {
                            check(false, "hc dispatch", st.message);
                            ok = false;
                        }
                    },
                    ok);
                return b.make_row("ops", hc.name, mode, shape, replicas,
                                  static_cast<double>(hc.bytes), static_cast<double>(hc.flops),
                                  samples, ok);
            };
            auto dsl_row = run_mode(dsl, "dsl");
            if (nv != nullptr) {
                auto nv_row = run_mode(*nv, "cuda_nvrtc");
                print_ratio("ops", hc.name, shape, dsl_row.median_ms, nv_row.median_ms, -1.0);
                rows.push_back(std::move(nv_row));
            } else {
                print_skip_nvrtc("ops", hc.name, shape, b.opt.backend.c_str());
            }
            rows.push_back(std::move(dsl_row));
        }
        // Correctness gate (once, on the dsl mode): FP64 oracles.
        {
            CommandList cmd;
            check(dsl.hc_branch_rmsnorm(cmd, X_bufs[0].view(), w_buf.view(), norm_buf.view(), M,
                                        kC, kH, kEps, Qwen4NormConvention::one_plus_w)
                      .ok(),
                  "hc rmsnorm gate dispatch");
            // The mix consumes the NORMALIZED stream (chained after the
            // rmsnorm in the same command list), matching the oracle.
            check(dsl.hc_gate_mix_avg(cmd, norm_buf.view(), up_bufs[0].view(), mix_buf.view(),
                                      M, kC, kH)
                      .ok(),
                  "hc mix gate dispatch");
            b.stream << out_bufs[0].copy_from(X_bufs[0]) << synchronize();
            check(dsl.hc_post_inject(cmd, out_bufs[0].view(), y_buf.view(), inj_buf.view(), M,
                                     kC, kH)
                      .ok(),
                  "hc inject gate dispatch");
            b.stream << cmd.commit() << synchronize();
            luisa::vector<float> norm_ref(M * kSW), mix_ref(M * kH), X_ref(M * kSW);
            check(ref_qwen4_hc_branch_rmsnorm(X, w_norm, kC, kH, kEps,
                                              Qwen4NormConvention::one_plus_w, norm_ref)
                      .ok(),
                  "hc rmsnorm oracle");
            // block_in[t, d] = (1/C) * sum_c sigmoid(up[t, c*H+d]) * norm_X[t, c*H+d]
            for (uint32_t t = 0u; t < M; ++t) {
                for (uint32_t d = 0u; d < kH; ++d) {
                    double acc = 0.0;
                    for (uint32_t c = 0u; c < kC; ++c) {
                        const double u = up_out[t * kSW + c * kH + d];
                        acc += (1.0 / (1.0 + std::exp(-u))) *
                               double(norm_ref[t * kSW + c * kH + d]);
                    }
                    mix_ref[t * kH + d] = static_cast<float>(acc / double(kC));
                }
            }
            std::memcpy(X_ref.data(), X.data(), X.size() * sizeof(float));
            check(ref_qwen4_hc_post_inject(X_ref, y, inj, kC, kH, X_ref).ok(),
                  "hc inject oracle");
            const auto norm_dev = download(b.stream, norm_buf, M * kSW);
            const auto mix_dev = download(b.stream, mix_buf, M * kH);
            const auto X_dev = download(b.stream, out_bufs[0], M * kSW);
            check(all_finite(norm_dev) && all_finite(mix_dev) && all_finite(X_dev),
                  "hc outputs finite");
            const double d0 = max_abs_delta(norm_dev, norm_ref);
            const double d1 = max_abs_delta(mix_dev, mix_ref);
            const double d2 = max_abs_delta(X_dev, X_ref);
            char msg[192];
            std::snprintf(msg, sizeof(msg), "M=%u max|delta| rmsnorm=%.3g mix=%.3g inject=%.3g",
                          M, d0, d1, d2);
            check(d0 < 1e-4 && d1 < 1e-3 && d2 < 1e-4, "hc dsl vs FP64 oracle", msg);
        }
    }
}

// ---- arm 2: GDN recurrence (M=1) + chunk-64 (M=64) -------------------------
void arm_gdn(Bench &b, Qwen4BackendOps &dsl, Qwen4BackendOps *nv, luisa::vector<ResultRow> &rows) {
    const uint32_t q_dim = kGdnQk * kGdnD; // 2048
    const uint32_t v_dim = kGdnVh * kGdnD; // 4096
    Rng rng{0x61D64ull};
    // ---- decode recurrence T = 1 ----
    {
        luisa::vector<float> q(q_dim), k(q_dim), v(v_dim), beta(kGdnVh), g(kGdnVh);
        rng.fill(q, -1.0f, 1.0f);
        rng.fill(k, -1.0f, 1.0f);
        rng.fill(v, -1.0f, 1.0f);
        l2_normalize_rows(q, 1u, kGdnQk, kGdnD);
        l2_normalize_rows(k, 1u, kGdnQk, kGdnD);
        rng.fill(beta, -2.0f, 2.0f);
        rng.fill(g, -2.0f, -0.5f);
        for (auto &x : beta) { x = sigmoid_host(x); }
        for (auto &x : g) { x = -std::exp(x); }
        auto q_buf = upload(b.dev, b.stream, q);
        auto k_buf = upload(b.dev, b.stream, k);
        auto v_buf = upload(b.dev, b.stream, v);
        auto beta_buf = upload(b.dev, b.stream, beta);
        auto g_buf = upload(b.dev, b.stream, g);
        const uint64_t state_floats = uint64_t(kGdnVh) * kGdnD * kGdnD;
        const uint32_t replicas = replica_count_for(state_floats * 4u);
        luisa::vector<Buffer<float>> state_bufs, out_bufs;
        luisa::vector<float> zero_state(state_floats, 0.0f);
        for (uint32_t r = 0u; r < replicas; ++r) {
            state_bufs.emplace_back(upload(b.dev, b.stream, zero_state));
            out_bufs.emplace_back(b.dev.create_buffer<float>(v_dim));
        }
        // Correctness gate vs the FP64 oracle from a zero state.
        {
            CommandList cmd;
            check(dsl.gdn_recurrent(cmd, q_buf.view(), k_buf.view(), v_buf.view(),
                                    beta_buf.view(), g_buf.view(), state_bufs[0].view(),
                                    out_bufs[0].view(), 1u, kGdnQk, kGdnVh, kGdnD)
                      .ok(),
                  "gdn recurrent gate dispatch");
            b.stream << cmd.commit() << synchronize();
            luisa::vector<float> state_ref(state_floats, 0.0f), out_ref(v_dim);
            check(ref_qwen4_gdn_recurrent(q, k, v, beta, g, state_ref, kGdnQk, kGdnVh, kGdnD,
                                          out_ref)
                      .ok(),
                  "gdn recurrent oracle");
            const auto out_dev = download(b.stream, out_bufs[0], v_dim);
            check(all_finite(out_dev), "gdn recurrent output finite");
            const double d = max_abs_delta(out_dev, out_ref);
            char msg[128];
            std::snprintf(msg, sizeof(msg), "T=1 max|delta|=%.3g vs FP64 oracle", d);
            check(d < 1e-4, "gdn recurrent dsl vs FP64 oracle", msg);
            // Re-zero the replica so the timed run starts from the same state.
            b.stream << state_bufs[0].copy_from(luisa::span<const float>{zero_state})
                     << synchronize();
        }
        const uint64_t flops = 6ull * kGdnVh * kGdnD * kGdnD; // model: 3 MACs/elem of S
        const uint64_t bytes = (2ull * q_dim + v_dim + 2ull * kGdnVh + v_dim) * 4u +
                               state_floats * 4u * 2u;
        bool ok = true;
        auto samples = b.time_arm(
            [&](CommandList &cmd, uint32_t it) {
                const uint32_t r = it % replicas;
                const auto st = dsl.gdn_recurrent(cmd, q_buf.view(), k_buf.view(), v_buf.view(),
                                                  beta_buf.view(), g_buf.view(),
                                                  state_bufs[r].view(), out_bufs[r].view(), 1u,
                                                  kGdnQk, kGdnVh, kGdnD);
                if (!st.ok()) {
                    check(false, "gdn recurrent dispatch", st.message);
                    ok = false;
                }
            },
            ok);
        auto dsl_row = b.make_row("ops", "gdn_recurrent", "dsl", "M=1", replicas,
                                  static_cast<double>(bytes), static_cast<double>(flops),
                                  samples, ok);
        rows.push_back(std::move(dsl_row));
        if (nv != nullptr) {
            bool ok2 = true;
            auto samples2 = b.time_arm(
                [&](CommandList &cmd, uint32_t it) {
                    const uint32_t r = it % replicas;
                    const auto st = nv->gdn_recurrent(cmd, q_buf.view(), k_buf.view(),
                                                      v_buf.view(), beta_buf.view(),
                                                      g_buf.view(), state_bufs[r].view(),
                                                      out_bufs[r].view(), 1u, kGdnQk, kGdnVh,
                                                      kGdnD);
                    if (!st.ok()) {
                        check(false, "gdn recurrent nvrtc dispatch", st.message);
                        ok2 = false;
                    }
                },
                ok2);
            auto nv_row = b.make_row("ops", "gdn_recurrent", "cuda_nvrtc", "M=1", replicas,
                                     static_cast<double>(bytes), static_cast<double>(flops),
                                     samples2, ok2);
            print_ratio("ops", "gdn_recurrent", "M=1", rows.back().median_ms,
                        nv_row.median_ms, -1.0);
            rows.push_back(std::move(nv_row));
        } else {
            print_skip_nvrtc("ops", "gdn_recurrent", "M=1", b.opt.backend.c_str());
        }
    }
    // ---- chunk-64 WY/UT prefill T = 64 ----
    {
        constexpr uint32_t T = 64u;
        luisa::vector<float> q(T * q_dim), k(T * q_dim), v(T * v_dim), beta(T * kGdnVh),
            g(T * kGdnVh);
        rng.fill(q, -1.0f, 1.0f);
        rng.fill(k, -1.0f, 1.0f);
        rng.fill(v, -1.0f, 1.0f);
        l2_normalize_rows(q, T, kGdnQk, kGdnD);
        l2_normalize_rows(k, T, kGdnQk, kGdnD);
        rng.fill(beta, -2.0f, 2.0f);
        rng.fill(g, -2.0f, -0.5f);
        for (auto &x : beta) { x = sigmoid_host(x); }
        for (auto &x : g) { x = -std::exp(x); }
        auto q_buf = upload(b.dev, b.stream, q);
        auto k_buf = upload(b.dev, b.stream, k);
        auto v_buf = upload(b.dev, b.stream, v);
        auto beta_buf = upload(b.dev, b.stream, beta);
        auto g_buf = upload(b.dev, b.stream, g);
        auto w_scratch = b.dev.create_buffer<float>(T * v_dim);
        auto v_new_scratch = b.dev.create_buffer<float>(T * v_dim);
        const uint64_t state_floats = uint64_t(kGdnVh) * kGdnD * kGdnD;
        const uint32_t replicas = replica_count_for(state_floats * 4u);
        luisa::vector<Buffer<float>> state_bufs, out_bufs;
        luisa::vector<float> zero_state(state_floats, 0.0f);
        for (uint32_t r = 0u; r < replicas; ++r) {
            state_bufs.emplace_back(upload(b.dev, b.stream, zero_state));
            out_bufs.emplace_back(b.dev.create_buffer<float>(T * v_dim));
        }
        // Correctness gate vs the FP64 oracle.
        {
            CommandList cmd;
            check(dsl.gdn_chunk64_wy_ut(cmd, q_buf.view(), k_buf.view(), v_buf.view(),
                                        beta_buf.view(), g_buf.view(), state_bufs[0].view(),
                                        w_scratch.view(), v_new_scratch.view(),
                                        out_bufs[0].view(), T, kGdnQk, kGdnVh, kGdnD)
                      .ok(),
                  "gdn chunk64 gate dispatch");
            b.stream << cmd.commit() << synchronize();
            luisa::vector<float> state_ref(state_floats, 0.0f), out_ref(T * v_dim);
            check(ref_qwen4_gdn_chunk64_wy_ut(q, k, v, beta, g, state_ref, kGdnQk, kGdnVh,
                                              kGdnD, out_ref)
                      .ok(),
                  "gdn chunk64 oracle");
            const auto out_dev = download(b.stream, out_bufs[0], T * v_dim);
            check(all_finite(out_dev), "gdn chunk64 output finite");
            const double d = max_abs_delta(out_dev, out_ref);
            char msg[128];
            std::snprintf(msg, sizeof(msg), "T=64 max|delta|=%.3g vs FP64 oracle", d);
            check(d < 1e-3, "gdn chunk64 dsl vs FP64 oracle", msg);
            b.stream << state_bufs[0].copy_from(luisa::span<const float>{zero_state})
                     << synchronize();
        }
        const uint64_t flops = 2ull * T * 3ull * kGdnVh * kGdnD * kGdnD; // coarse model
        const uint64_t bytes = (2ull * T * q_dim + 2ull * T * v_dim + 2ull * T * kGdnVh) * 4u +
                               state_floats * 4u * 2u;
        bool ok = true;
        auto samples = b.time_arm(
            [&](CommandList &cmd, uint32_t it) {
                const uint32_t r = it % replicas;
                const auto st = dsl.gdn_chunk64_wy_ut(
                    cmd, q_buf.view(), k_buf.view(), v_buf.view(), beta_buf.view(),
                    g_buf.view(), state_bufs[r].view(), w_scratch.view(),
                    v_new_scratch.view(), out_bufs[r].view(), T, kGdnQk, kGdnVh, kGdnD);
                if (!st.ok()) {
                    check(false, "gdn chunk64 dispatch", st.message);
                    ok = false;
                }
            },
            ok);
        auto dsl_row = b.make_row("ops", "gdn_chunk64_wy_ut", "dsl", "M=64", replicas,
                                  static_cast<double>(bytes), static_cast<double>(flops),
                                  samples, ok);
        rows.push_back(std::move(dsl_row));
        if (nv != nullptr) {
            bool ok2 = true;
            auto samples2 = b.time_arm(
                [&](CommandList &cmd, uint32_t it) {
                    const uint32_t r = it % replicas;
                    const auto st = nv->gdn_chunk64_wy_ut(
                        cmd, q_buf.view(), k_buf.view(), v_buf.view(), beta_buf.view(),
                        g_buf.view(), state_bufs[r].view(), w_scratch.view(),
                        v_new_scratch.view(), out_bufs[r].view(), T, kGdnQk, kGdnVh, kGdnD);
                    if (!st.ok()) {
                        check(false, "gdn chunk64 nvrtc dispatch", st.message);
                        ok2 = false;
                    }
                },
                ok2);
            auto nv_row = b.make_row("ops", "gdn_chunk64_wy_ut", "cuda_nvrtc", "M=64",
                                     replicas, static_cast<double>(bytes),
                                     static_cast<double>(flops), samples2, ok2);
            print_ratio("ops", "gdn_chunk64_wy_ut", "M=64", rows.back().median_ms,
                        nv_row.median_ms, -1.0);
            rows.push_back(std::move(nv_row));
        } else {
            print_skip_nvrtc("ops", "gdn_chunk64_wy_ut", "M=64", b.opt.backend.c_str());
        }
    }
}

// ---- arm 3: canonical-dims QSA pipeline correctness gate -------------------
// Exercises prepare -> kv_append -> idx_compress_groups -> score+topk ->
// sparse_attn at the canonical qsa_head_dim = 256 / idx_head_dim = 256 on
// every backend (this is the gate that covers the canonical-width indexer
// compress stage), differentially against the FP64 oracles.
void arm_qsa_canonical_gate(Bench &b, Qwen4BackendOps &dsl, Qwen4BackendOps *nv) {
    constexpr uint32_t T = 37u; // crosses nine 4-token groups + a 1-token tail
    auto g = canonical_qsa_geometry();
    auto cache_r = Qwen4QsaCache::create(b.dev, b.stream, g, 1u, 1024u);
    check(cache_r.ok(), "qsa canonical cache create",
          cache_r.ok() ? luisa::string{} : cache_r.status.message);
    if (!cache_r.ok()) { return; }
    auto cache = std::move(*cache_r.value);
    check(cache->ensure_capacity(b.stream, 1024u).ok(), "qsa canonical ensure_capacity");

    Rng rng{0x9A1256ull};
    luisa::vector<float> q_gate(T * 2u * kQsaQh * kQsaD), k_in(T * kQsaKvh * kQsaD),
        v_in(T * kQsaKvh * kQsaD), idx_qk(T * (kIdxQh + 1u) * kIdxD), q_norm(kQsaD),
        k_norm(kQsaD), idx_q_norm(kIdxD), idx_k_norm(kIdxD);
    rng.fill(q_gate, -1.0f, 1.0f);
    rng.fill(k_in, -1.0f, 1.0f);
    rng.fill(v_in, -1.0f, 1.0f);
    rng.fill(idx_qk, -1.0f, 1.0f);
    rng.fill(q_norm, -0.2f, 0.2f);
    rng.fill(k_norm, -0.2f, 0.2f);
    rng.fill(idx_q_norm, -0.2f, 0.2f);
    rng.fill(idx_k_norm, -0.2f, 0.2f);
    auto q_gate_buf = upload(b.dev, b.stream, q_gate);
    auto k_in_buf = upload(b.dev, b.stream, k_in);
    auto v_in_buf = upload(b.dev, b.stream, v_in);
    auto idx_qk_buf = upload(b.dev, b.stream, idx_qk);
    auto qn_buf = upload(b.dev, b.stream, q_norm);
    auto kn_buf = upload(b.dev, b.stream, k_norm);
    auto iqn_buf = upload(b.dev, b.stream, idx_q_norm);
    auto ikn_buf = upload(b.dev, b.stream, idx_k_norm);
    auto q_buf = b.dev.create_buffer<float>(T * kQsaQh * kQsaD);
    auto gate_buf = b.dev.create_buffer<float>(T * kQsaQh * kQsaD);
    auto k_buf = b.dev.create_buffer<float>(T * kQsaKvh * kQsaD);
    auto idx_q_buf = b.dev.create_buffer<float>(T * kIdxQh * kIdxD);
    auto idx_raw_buf = b.dev.create_buffer<float>(T * kIdxD);

    // FP64 oracle of the same chain (shared by both kernel modes).
    luisa::vector<float> q_ref(T * kQsaQh * kQsaD), gate_ref(T * kQsaQh * kQsaD),
        k_ref(T * kQsaKvh * kQsaD), idx_q_ref(T * kIdxQh * kIdxD), idx_raw_ref(T * kIdxD);
    check(ref_qwen4_qsa_prepare_qkv_idx(q_gate, k_in, idx_qk, q_norm, k_norm, idx_q_norm, 0u,
                                        kQsaQh, kQsaKvh, kQsaD, kIdxQh, kIdxD, kRopeDims,
                                        kRopeTheta, kEps, Qwen4NormConvention::one_plus_w,
                                        q_ref, gate_ref, k_ref, idx_q_ref, idx_raw_ref)
              .ok(),
          "qsa canonical oracle prepare");
    const uint32_t num_blocks = T / kBlk; // 9 complete groups
    luisa::vector<float> comp_ref(cache->max_blocks() * kIdxD, 0.0f),
        tail_ref((kBlk - 1u) * kIdxD, 0.0f);
    uint32_t tail_len = 0u, gsp = 0u;
    check(ref_qwen4_qsa_compress_groups(idx_raw_ref, tail_ref, tail_len, gsp, idx_k_norm,
                                        comp_ref, kBlk, kIdxD, kRopeDims, kRopeTheta, kEps,
                                        Qwen4NormConvention::one_plus_w)
              .ok(),
          "qsa canonical oracle compress");
    luisa::vector<int32_t> sel_ref(kRowStride, -1);
    check(ref_qwen4_qsa_select_topk(
              luisa::span<const float>{idx_q_ref.data() + (T - 1u) * kIdxQh * kIdxD,
                                       kIdxQh * kIdxD},
              luisa::span<const float>{comp_ref.data(), static_cast<size_t>(num_blocks) * kIdxD},
              T - 1u, kBlk, kTopK, kIdxQh, kIdxD, sel_ref, kRowStride)
              .ok(),
          "qsa canonical oracle select");
    luisa::vector<float> attn_ref(kQsaQh * kQsaD);
    {
        luisa::vector<float> k_cache(k_ref.begin(), k_ref.end());
        luisa::vector<float> v_cache(v_in.begin(), v_in.end());
        check(ref_qwen4_qsa_sparse_attn(
                  luisa::span<const float>{q_ref.data() + (T - 1u) * kQsaQh * kQsaD,
                                           kQsaQh * kQsaD},
                  luisa::span<const float>{gate_ref.data() + (T - 1u) * kQsaQh * kQsaD,
                                           kQsaQh * kQsaD},
                  k_cache, v_cache, sel_ref, kQsaQh, kQsaKvh, kQsaD, kMaxSelected, attn_ref)
                  .ok(),
              "qsa canonical oracle attn");
    }

    auto run_chain = [&](Qwen4BackendOps &ops, const char *mode) {
        // reset() unmaps the main-KV residency; ensure_capacity re-commits it
        // before the append (the engine does the same at session start).
        check(cache->reset(b.stream).ok(), "qsa canonical cache reset");
        check(cache->ensure_capacity(b.stream, 1024u).ok(),
              "qsa canonical ensure_capacity after reset");
        CommandList cmd;
        check(ops.qsa_prepare_qkv_idx(cmd, q_gate_buf.view(), k_in_buf.view(),
                                      idx_qk_buf.view(), qn_buf.view(), kn_buf.view(),
                                      iqn_buf.view(), q_buf.view(), gate_buf.view(),
                                      k_buf.view(), idx_q_buf.view(), idx_raw_buf.view(), T,
                                      0u, kQsaQh, kQsaKvh, kQsaD, kIdxQh, kIdxD, kRopeDims,
                                      kRopeTheta, kEps, Qwen4NormConvention::one_plus_w)
                  .ok(),
              "qsa canonical prepare dispatch");
        check(ops.qsa_kv_append(cmd, k_buf.view(), v_in_buf.view(), *cache, 0u, 0u, T).ok(),
              "qsa canonical kv append");
        check(ops.qsa_idx_compress_groups(cmd, idx_raw_buf.view(), *cache, 0u, ikn_buf.view(),
                                          T, kRopeDims, kRopeTheta, kEps,
                                          Qwen4NormConvention::one_plus_w)
                  .ok(),
              "qsa canonical compress dispatch");
        b.stream << cmd.commit() << synchronize();
        check(cache->advance(T).ok(), "qsa canonical advance");
        // Stage deltas vs the FP64 oracles.
        const auto q_dev = download(b.stream, q_buf, T * kQsaQh * kQsaD);
        const auto idxq_dev = download(b.stream, idx_q_buf, T * kIdxQh * kIdxD);
        auto comp_full = download_view(b.stream, cache->compressed_k_view(0u));
        luisa::vector<float> comp_dev(comp_full.begin(),
                                      comp_full.begin() + static_cast<size_t>(num_blocks) * kIdxD);
        luisa::vector<float> comp_ref_trim(comp_ref.begin(),
                                           comp_ref.begin() + num_blocks * kIdxD);
        char msg[192];
        std::snprintf(msg, sizeof(msg), "%s prepare q max|delta|=%.3g idx_q=%.3g", mode,
                      max_abs_delta(q_dev, q_ref), max_abs_delta(idxq_dev, idx_q_ref));
        check(all_finite(q_dev) && all_finite(idxq_dev), "qsa canonical prepare finite");
        check(max_abs_delta(q_dev, q_ref) < 1e-4 && max_abs_delta(idxq_dev, idx_q_ref) < 1e-4,
              "qsa canonical prepare vs FP64", msg);
        std::snprintf(msg, sizeof(msg), "%s compress(idx_head_dim=256) max|delta|=%.3g", mode,
                      max_abs_delta(comp_dev, comp_ref_trim));
        check(all_finite(comp_dev), "qsa canonical compress finite");
        check(max_abs_delta(comp_dev, comp_ref_trim) < 1e-4,
              "qsa canonical compress vs FP64 (idx_head_dim=256)", msg);
        // Score + top-k + sparse attention for the last query row. The score
        // scratch row must cover blocks_per_query = pos0/block_size + 1 (one
        // more than the complete-block count: the current incomplete group).
        auto scores_buf = b.dev.create_buffer<float>(num_blocks + 1u);
        auto sel_buf = b.dev.create_buffer<int>(kRowStride);
        auto attn_buf = b.dev.create_buffer<float>(kQsaQh * kQsaD);
        CommandList cmd2;
        check(ops.qsa_idx_score_and_topk(cmd2,
                                         idx_q_buf.view((T - 1u) * kIdxQh * kIdxD,
                                                        kIdxQh * kIdxD),
                                         cache->compressed_k_view(0u), scores_buf.view(),
                                         sel_buf.view(), 1u, T - 1u, num_blocks, kBlk, kTopK,
                                         kIdxQh, kIdxD, kRowStride)
                  .ok(),
              "qsa canonical score/topk dispatch");
        check(ops.qsa_sparse_attn(cmd2,
                                  q_buf.view((T - 1u) * kQsaQh * kQsaD, kQsaQh * kQsaD),
                                  gate_buf.view((T - 1u) * kQsaQh * kQsaD, kQsaQh * kQsaD),
                                  *cache, 0u, sel_buf.view(), attn_buf.view(), 1u, kQsaQh,
                                  kQsaKvh, kQsaD, kMaxSelected, kRowStride)
                  .ok(),
              "qsa canonical sparse attn dispatch");
        b.stream << cmd2.commit() << synchronize();
        const auto sel_dev = download(b.stream, sel_buf, kRowStride);
        bool sel_match = true;
        for (uint32_t i = 0u; i < kRowStride; ++i) {
            if (sel_dev[i] != sel_ref[i]) { sel_match = false; }
        }
        check(sel_match, "qsa canonical selection exact (dsl vs FP64)");
        const auto attn_dev = download(b.stream, attn_buf, kQsaQh * kQsaD);
        check(all_finite(attn_dev), "qsa canonical attn finite");
        std::snprintf(msg, sizeof(msg), "%s attn(head_dim=256) max|delta|=%.3g", mode,
                      max_abs_delta(attn_dev, attn_ref));
        check(max_abs_delta(attn_dev, attn_ref) < 1e-3,
              "qsa canonical sparse attn vs FP64 (head_dim=256)", msg);
        return attn_dev;
    };

    const auto dsl_attn = run_chain(dsl, "dsl");
    if (nv != nullptr) {
        const auto nv_attn = run_chain(*nv, "cuda_nvrtc");
        char msg[128];
        std::snprintf(msg, sizeof(msg), "head_dim=256 max|delta|=%.3g",
                      max_abs_delta(dsl_attn, nv_attn));
        check(max_abs_delta(dsl_attn, nv_attn) < 1e-3, "qsa canonical nvrtc vs dsl", msg);
    } else {
        print_skip_nvrtc("ops", "qsa_canonical_gate", "T=37", b.opt.backend.c_str());
    }
}

// ---- arm 4: QSA indexer scan scaling ---------------------------------------
void arm_qsa_indexer(Bench &b, Qwen4BackendOps &dsl, Qwen4BackendOps *nv,
                     luisa::vector<ResultRow> &rows) {
    luisa::vector<uint32_t> contexts{4096u, 32768u, 131072u};
    if (!b.opt.quick) { contexts.push_back(262144u); }
    Rng rng{0x1DEAull};
    for (const uint32_t ctx : contexts) {
        const uint32_t num_blocks = ctx / kBlk;
        const uint32_t pos0 = ctx - 1u;
        char shape[96];
        std::snprintf(shape, sizeof(shape), "ctx=%u;blocks=%u", ctx, num_blocks);
        luisa::vector<float> compressed(num_blocks * kIdxD), idx_q(kIdxQh * kIdxD);
        rng.fill(compressed, -1.0f, 1.0f);
        rng.fill(idx_q, -1.0f, 1.0f);
        const uint32_t replicas = replica_count_for(static_cast<uint64_t>(num_blocks) * kIdxD * 4u);
        luisa::vector<Buffer<float>> k_bufs;
        for (uint32_t r = 0u; r < replicas; ++r) {
            k_bufs.emplace_back(upload(b.dev, b.stream, compressed));
        }
        auto q_buf = upload(b.dev, b.stream, idx_q);
        auto scores_buf = b.dev.create_buffer<float>(num_blocks);
        auto sel_buf = b.dev.create_buffer<int>(kRowStride);
        // Correctness gate (dsl): exact selection match vs the FP64 oracle.
        {
            CommandList cmd;
            check(dsl.qsa_idx_score_and_topk(cmd, q_buf.view(), k_bufs[0].view(),
                                             scores_buf.view(), sel_buf.view(), 1u, pos0,
                                             num_blocks, kBlk, kTopK, kIdxQh, kIdxD,
                                             kRowStride)
                      .ok(),
                  "qsa indexer gate dispatch");
            b.stream << cmd.commit() << synchronize();
            luisa::vector<int32_t> sel_ref(kRowStride, -1);
            check(ref_qwen4_qsa_select_topk(idx_q, compressed, pos0, kBlk, kTopK, kIdxQh,
                                            kIdxD, sel_ref, kRowStride)
                      .ok(),
                  "qsa indexer oracle select");
            const auto sel_dev = download(b.stream, sel_buf, kRowStride);
            bool match = true;
            for (uint32_t i = 0u; i < kRowStride; ++i) {
                if (sel_dev[i] != sel_ref[i]) { match = false; }
            }
            char msg[128];
            std::snprintf(msg, sizeof(msg), "ctx=%u selection exact vs FP64", ctx);
            check(match, "qsa indexer selection", msg);
            const auto scores_dev = download(b.stream, scores_buf, num_blocks);
            check(all_finite(scores_dev), "qsa indexer scores finite");
        }
        const uint64_t bytes = static_cast<uint64_t>(num_blocks) * kIdxD * 4u +
                               static_cast<uint64_t>(num_blocks) * 8u +
                               kIdxQh * kIdxD * 4u + kRowStride * 4u;
        const uint64_t flops = static_cast<uint64_t>(num_blocks) * kIdxQh * kIdxD * 2u;
        auto run_mode = [&](Qwen4BackendOps &ops, const char *mode) -> ResultRow {
            bool ok = true;
            auto samples = b.time_arm(
                [&](CommandList &cmd, uint32_t it) {
                    const uint32_t r = it % replicas;
                    const auto st = ops.qsa_idx_score_and_topk(
                        cmd, q_buf.view(), k_bufs[r].view(), scores_buf.view(),
                        sel_buf.view(), 1u, pos0, num_blocks, kBlk, kTopK, kIdxQh, kIdxD,
                        kRowStride);
                    if (!st.ok()) {
                        check(false, "qsa indexer dispatch", st.message);
                        ok = false;
                    }
                },
                ok);
            return b.make_row("ops", "qsa_idx_score_and_topk", mode, shape, replicas,
                              static_cast<double>(bytes), static_cast<double>(flops),
                              samples, ok);
        };
        auto dsl_row = run_mode(dsl, "dsl");
        if (nv != nullptr) {
            auto nv_row = run_mode(*nv, "cuda_nvrtc");
            // Exact selection agreement between the two realizations.
            luisa::vector<int32_t> sel_dsl(kRowStride, -1), sel_nv(kRowStride, -1);
            {
                CommandList cmd;
                check(dsl.qsa_idx_score_and_topk(cmd, q_buf.view(), k_bufs[0].view(),
                                                 scores_buf.view(), sel_buf.view(), 1u, pos0,
                                                 num_blocks, kBlk, kTopK, kIdxQh, kIdxD,
                                                 kRowStride)
                          .ok(),
                      "qsa indexer dsl sel");
                b.stream << cmd.commit() << synchronize();
                const auto d = download(b.stream, sel_buf, kRowStride);
                std::copy(d.begin(), d.end(), sel_dsl.begin());
                check(nv->qsa_idx_score_and_topk(cmd, q_buf.view(), k_bufs[0].view(),
                                                 scores_buf.view(), sel_buf.view(), 1u, pos0,
                                                 num_blocks, kBlk, kTopK, kIdxQh, kIdxD,
                                                 kRowStride)
                          .ok(),
                      "qsa indexer nvrtc sel");
                b.stream << cmd.commit() << synchronize();
                const auto n = download(b.stream, sel_buf, kRowStride);
                std::copy(n.begin(), n.end(), sel_nv.begin());
            }
            bool match = true;
            for (uint32_t i = 0u; i < kRowStride; ++i) {
                if (sel_dsl[i] != sel_nv[i]) { match = false; }
            }
            check(match, "qsa indexer nvrtc vs dsl selection exact");
            print_ratio("ops", "qsa_idx_score_and_topk", shape, dsl_row.median_ms,
                        nv_row.median_ms, match ? 0.0 : -1.0);
            rows.push_back(std::move(nv_row));
        } else {
            print_skip_nvrtc("ops", "qsa_idx_score_and_topk", shape, b.opt.backend.c_str());
        }
        rows.push_back(std::move(dsl_row));
    }
}

// ---- arm 5: QSA sparse main attention at canonical head_dim = 256 ----------
void arm_qsa_sparse_attn(Bench &b, Qwen4BackendOps &dsl, Qwen4BackendOps *nv,
                         luisa::vector<ResultRow> &rows) {
    constexpr uint32_t ctx = 4096u; // cache capacity; selection saturates 2052 keys
    auto g = canonical_qsa_geometry();
    constexpr uint32_t replicas = 4u; // 4 x (8 MiB KV + 1 MiB indexer) = 36 MiB rotation
    luisa::vector<Qwen4QsaCache::Ptr> caches;
    Rng rng{0x5A5ull};
    luisa::vector<float> k_host(ctx * kQsaKvh * kQsaD), v_host(ctx * kQsaKvh * kQsaD),
        comp_host((ctx / kBlk) * kIdxD), idx_q(kIdxQh * kIdxD), q_host(kQsaQh * kQsaD),
        gate_host(kQsaQh * kQsaD);
    rng.fill(k_host, -1.0f, 1.0f);
    rng.fill(v_host, -1.0f, 1.0f);
    rng.fill(comp_host, -1.0f, 1.0f);
    rng.fill(idx_q, -1.0f, 1.0f);
    rng.fill(q_host, -1.0f, 1.0f);
    rng.fill(gate_host, -1.0f, 1.0f);
    bool caches_ok = true;
    for (uint32_t r = 0u; r < replicas; ++r) {
        auto cache_r = Qwen4QsaCache::create(b.dev, b.stream, g, 1u, ctx);
        check(cache_r.ok(), "qsa attn cache create",
              cache_r.ok() ? luisa::string{} : cache_r.status.message);
        if (!cache_r.ok()) {
            caches_ok = false;
            break;
        }
        auto cache = std::move(*cache_r.value);
        check(cache->ensure_capacity(b.stream, ctx).ok(), "qsa attn ensure_capacity");
        // position_major f32: [pos, kv_heads*head_dim] rows. The views span
        // exactly max_context rows (the cache was created with max_context =
        // ctx), so the host images fill them completely.
        b.stream << cache->k_view(0u).copy_from(luisa::span<const float>{k_host})
                 << cache->v_view(0u).copy_from(luisa::span<const float>{v_host})
                 << cache->compressed_k_view(0u).copy_from(luisa::span<const float>{comp_host})
                 << synchronize();
        caches.emplace_back(std::move(cache));
    }
    if (!caches_ok) { return; }
    auto q_buf = upload(b.dev, b.stream, q_host);
    auto gate_buf = upload(b.dev, b.stream, gate_host);
    auto idxq_buf = upload(b.dev, b.stream, idx_q);
    auto scores_buf = b.dev.create_buffer<float>(ctx / kBlk);
    auto sel_buf = b.dev.create_buffer<int>(kRowStride);
    auto out_buf = b.dev.create_buffer<float>(kQsaQh * kQsaD);
    const uint32_t pos0 = ctx - 1u;
    const uint32_t num_blocks = (ctx - 1u) / kBlk; // 1023 complete blocks
    // Build the selection once (valid = 512*4 + 4 = 2052 keys).
    {
        CommandList cmd;
        check(dsl.qsa_idx_score_and_topk(cmd, idxq_buf.view(), caches[0]->compressed_k_view(0u),
                                         scores_buf.view(), sel_buf.view(), 1u, pos0,
                                         num_blocks, kBlk, kTopK, kIdxQh, kIdxD, kRowStride)
                  .ok(),
              "qsa attn selection dispatch");
        b.stream << cmd.commit() << synchronize();
    }
    // Correctness gate: FP64 oracle on the same K/V/selection.
    {
        CommandList cmd;
        check(dsl.qsa_sparse_attn(cmd, q_buf.view(), gate_buf.view(), *caches[0], 0u,
                                  sel_buf.view(), out_buf.view(), 1u, kQsaQh, kQsaKvh, kQsaD,
                                  kMaxSelected, kRowStride)
                  .ok(),
              "qsa attn gate dispatch");
        b.stream << cmd.commit() << synchronize();
        const auto sel_dev = download(b.stream, sel_buf, kRowStride);
        luisa::vector<int32_t> sel(sel_dev.begin(), sel_dev.end());
        luisa::vector<float> attn_ref(kQsaQh * kQsaD);
        check(ref_qwen4_qsa_sparse_attn(q_host, gate_host, k_host, v_host, sel, kQsaQh,
                                        kQsaKvh, kQsaD, kMaxSelected, attn_ref)
                  .ok(),
              "qsa attn oracle");
        const auto attn_dev = download(b.stream, out_buf, kQsaQh * kQsaD);
        check(all_finite(attn_dev), "qsa sparse attn output finite (head_dim=256)");
        char msg[160];
        const double d = max_abs_delta(attn_dev, attn_ref);
        std::snprintf(msg, sizeof(msg), "head_dim=256 valid=2052 max|delta|=%.3g vs FP64", d);
        check(d < 1e-3, "qsa sparse attn dsl vs FP64 (head_dim=256)", msg);
    }
    const uint64_t bytes = static_cast<uint64_t>(kMaxSelected) * kQsaKvh * kQsaD * 4u * 2u +
                           3ull * kQsaQh * kQsaD * 4u;
    const uint64_t flops = 4ull * kQsaQh * kMaxSelected * kQsaD;
    auto run_mode = [&](Qwen4BackendOps &ops, const char *mode) -> ResultRow {
        bool ok = true;
        auto samples = b.time_arm(
            [&](CommandList &cmd, uint32_t it) {
                const uint32_t r = it % replicas;
                const auto st = ops.qsa_sparse_attn(cmd, q_buf.view(), gate_buf.view(),
                                                    *caches[r], 0u, sel_buf.view(),
                                                    out_buf.view(), 1u, kQsaQh, kQsaKvh,
                                                    kQsaD, kMaxSelected, kRowStride);
                if (!st.ok()) {
                    check(false, "qsa sparse attn dispatch", st.message);
                    ok = false;
                }
            },
            ok);
        return b.make_row("ops", "qsa_sparse_attn", mode, "M=1;head_dim=256;keys=2052",
                          replicas, static_cast<double>(bytes), static_cast<double>(flops),
                          samples, ok);
    };
    auto dsl_row = run_mode(dsl, "dsl");
    if (nv != nullptr) {
        auto nv_row = run_mode(*nv, "cuda_nvrtc");
        // Numerical agreement on the same buffers.
        CommandList cmd;
        check(nv->qsa_sparse_attn(cmd, q_buf.view(), gate_buf.view(), *caches[0], 0u,
                                  sel_buf.view(), out_buf.view(), 1u, kQsaQh, kQsaKvh, kQsaD,
                                  kMaxSelected, kRowStride)
                  .ok(),
              "qsa attn nvrtc gate dispatch");
        b.stream << cmd.commit() << synchronize();
        const auto nv_out = download(b.stream, out_buf, kQsaQh * kQsaD);
        CommandList cmd2;
        check(dsl.qsa_sparse_attn(cmd2, q_buf.view(), gate_buf.view(), *caches[0], 0u,
                                  sel_buf.view(), out_buf.view(), 1u, kQsaQh, kQsaKvh, kQsaD,
                                  kMaxSelected, kRowStride)
                  .ok(),
              "qsa attn dsl gate dispatch 2");
        b.stream << cmd2.commit() << synchronize();
        const auto dsl_out = download(b.stream, out_buf, kQsaQh * kQsaD);
        const double d = max_abs_delta(dsl_out, nv_out);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "head_dim=256 nvrtc vs dsl max|delta|=%.3g", d);
        check(d < 1e-3, "qsa sparse attn nvrtc vs dsl", msg);
        print_ratio("ops", "qsa_sparse_attn", "M=1;head_dim=256;keys=2052", dsl_row.median_ms,
                    nv_row.median_ms, d);
        rows.push_back(std::move(nv_row));
    } else {
        print_skip_nvrtc("ops", "qsa_sparse_attn", "M=1;head_dim=256;keys=2052",
                         b.opt.backend.c_str());
    }
    rows.push_back(std::move(dsl_row));
}

// ---- arm 6: MoE expert forward ---------------------------------------------
void arm_moe(Bench &b, Qwen4BackendOps &dsl, Qwen4BackendOps *nv, luisa::vector<ResultRow> &rows) {
    const auto fmt = b.opt.format;
    const uint32_t group = qwen4_weight_format_default_group(fmt);
    const luisa::string fmt_name_storage{qwen4_weight_format_name(fmt)};
    const char *fmt_name = fmt_name_storage.c_str();
    Rng rng{0x40E5ull};
    // gate rows [0, I), up rows [I, 2I) of the packed gate_up matrix.
    luisa::vector<float> gu(2u * kMoeI * kH), down(kH * kMoeI);
    rng.fill(gu, -0.05f, 0.05f);
    rng.fill(down, -0.05f, 0.05f);
    auto packed_gu = pack_weight(gu, 2u * kMoeI, kH, fmt, group, true);
    auto packed_dn = pack_weight(down, kH, kMoeI, fmt, group, true);
    const uint64_t blob_bytes =
        (packed_gu.words.size() + packed_dn.words.size()) * 4u +
        (packed_gu.scales.size() + packed_dn.scales.size()) * 4u;
    const uint32_t replicas = replica_count_for(blob_bytes);
    luisa::vector<Buffer<uint32_t>> gu_bufs, dn_bufs;
    luisa::vector<Buffer<float>> sgu_bufs, sdn_bufs;
    for (uint32_t r = 0u; r < replicas; ++r) {
        gu_bufs.emplace_back(upload(b.dev, b.stream, packed_gu.words));
        dn_bufs.emplace_back(upload(b.dev, b.stream, packed_dn.words));
        sgu_bufs.emplace_back(upload(b.dev, b.stream, packed_gu.scales));
        sdn_bufs.emplace_back(upload(b.dev, b.stream, packed_dn.scales));
    }
    std::printf("INFO,ops,moe_expert_forward,fmt=%s,blob_bytes=%llu,replicas=%u\n", fmt_name,
                static_cast<unsigned long long>(blob_bytes), replicas);
    for (const uint32_t M : {1u, 2u, 4u, 8u, 64u}) {
        char shape[96];
        std::snprintf(shape, sizeof(shape), "M=%u;H=2048;I=512;%s", M, fmt_name);
        luisa::vector<float> x(M * kH);
        rng.fill(x, -1.0f, 1.0f);
        auto x_buf = upload(b.dev, b.stream, x);
        auto gu_scratch = b.dev.create_buffer<float>(M * 2u * kMoeI);
        auto act_scratch = b.dev.create_buffer<float>(M * kMoeI);
        auto y_buf = b.dev.create_buffer<float>(M * kH);
        // FP64 oracle (once per M): swiglu(x @ Wgu^T) @ Wd^T on the dequant.
        // `tc` selects the tensor-core operand model (the NVRTC TC GEMM rounds
        // the activations AND the decoded weights to BF16 at the tile
        // boundary); the plain model feeds FP32 activations.
        auto make_oracle = [&](bool tc) {
            luisa::vector<float> x_o(x.size()), gu_w(packed_gu.dequant.size()),
                dn_w(packed_dn.dequant.size());
            if (tc) {
                for (size_t i = 0u; i < x_o.size(); ++i) { x_o[i] = bf16_round_host(x[i]); }
                for (size_t i = 0u; i < gu_w.size(); ++i) {
                    gu_w[i] = bf16_round_host(packed_gu.dequant[i]);
                }
                for (size_t i = 0u; i < dn_w.size(); ++i) {
                    dn_w[i] = bf16_round_host(packed_dn.dequant[i]);
                }
            } else {
                std::memcpy(x_o.data(), x.data(), x.size() * sizeof(float));
                std::memcpy(gu_w.data(), packed_gu.dequant.data(),
                            gu_w.size() * sizeof(float));
                std::memcpy(dn_w.data(), packed_dn.dequant.data(),
                            dn_w.size() * sizeof(float));
            }
            luisa::vector<float> gu_ref(M * 2u * kMoeI), act_ref(M * kMoeI), y_ref(M * kH);
            check(ref_qwen4_matmul(x_o, M, kH, gu_w, 2u * kMoeI, gu_ref).ok(),
                  "moe oracle gate_up");
            check(ref_qwen4_swiglu(gu_ref, kMoeI, act_ref).ok(), "moe oracle swiglu");
            if (tc) {
                // The down TC GEMM re-rounds its activation input to BF16.
                for (auto &a : act_ref) { a = bf16_round_host(a); }
            }
            check(ref_qwen4_matmul(act_ref, M, kMoeI, dn_w, kH, y_ref).ok(),
                  "moe oracle down");
            return y_ref;
        };
        const auto y_ref = make_oracle(false);
        const auto y_ref_tc = M >= 16u ? make_oracle(true) : luisa::vector<float>{};
        auto run_mode = [&](Qwen4BackendOps &ops, const char *mode, bool validate,
                            bool tc_path) -> ResultRow {
            bool ok = true;
            double delta = -1.0;
            if (validate) {
                CommandList cmd;
                const auto st = ops.moe_expert_forward(cmd, x_buf.view(), gu_bufs[0].view(),
                                                       sgu_bufs[0].view(), dn_bufs[0].view(),
                                                       sdn_bufs[0].view(), gu_scratch.view(),
                                                       act_scratch.view(), y_buf.view(), M,
                                                       kH, kMoeI);
                check(st.ok(), "moe expert gate dispatch", st.message);
                b.stream << cmd.commit() << synchronize();
                const auto y_dev = download(b.stream, y_buf, M * kH);
                check(all_finite(y_dev), "moe expert output finite");
                const auto &ref = tc_path ? y_ref_tc : y_ref;
                delta = max_abs_delta(y_dev, ref);
                char msg[160];
                std::snprintf(msg, sizeof(msg), "%s M=%u %s max|delta|=%.3g vs FP64%s", mode,
                              M, fmt_name, delta, tc_path ? " (bf16-operand TC model)" : "");
                // FP8/W4 dequant round-trip dominates the tolerance budget.
                const double tol = fmt == Qwen4WeightFormat::bf16 ? 1e-3 : 1e-2;
                check(delta >= 0.0 && delta < tol, "moe expert vs FP64 oracle", msg);
            }
            auto samples = b.time_arm(
                [&](CommandList &cmd, uint32_t it) {
                    const uint32_t r = it % replicas;
                    const auto st = ops.moe_expert_forward(
                        cmd, x_buf.view(), gu_bufs[r].view(), sgu_bufs[r].view(),
                        dn_bufs[r].view(), sdn_bufs[r].view(), gu_scratch.view(),
                        act_scratch.view(), y_buf.view(), M, kH, kMoeI);
                    if (!st.ok()) {
                        check(false, "moe expert dispatch", st.message);
                        ok = false;
                    }
                },
                ok);
            const uint64_t flops = 2ull * M * 3ull * kMoeI * kH;
            const uint64_t bytes = blob_bytes + static_cast<uint64_t>(M) * (kH * 2u + kMoeI * 3u) * 4u;
            return b.make_row("ops", "moe_expert_forward", mode, shape, replicas,
                              static_cast<double>(bytes), static_cast<double>(flops),
                              samples, ok, delta);
        };
        // NVRTC uses the fused single-CTA expert for M <= 4 (I <= 512) and the
        // multi-row GEMV / TC GEMM chain for M = 8 / 64; the DSL mode always
        // runs the clean chain. Both consume the SAME packed buffers. The
        // NVRTC M >= 16 path is the BF16 tensor-core GEMM, so its oracle is
        // the BF16-operand model.
        auto dsl_row = run_mode(dsl, "dsl", true, false);
        if (nv != nullptr) {
            auto nv_row = run_mode(*nv, "cuda_nvrtc", true, M >= 16u);
            print_ratio("ops", "moe_expert_forward", shape, dsl_row.median_ms,
                        nv_row.median_ms,
                        std::max(dsl_row.max_delta, nv_row.max_delta));
            rows.push_back(std::move(nv_row));
        } else {
            print_skip_nvrtc("ops", "moe_expert_forward", shape, b.opt.backend.c_str());
        }
        rows.push_back(std::move(dsl_row));
    }
}

// ---- arm 7: untied LM head GEMV ---------------------------------------------
void arm_lm_head(Bench &b, Qwen4BackendOps &dsl, Qwen4BackendOps *nv,
                 luisa::vector<ResultRow> &rows) {
    const auto fmt = b.opt.format;
    const uint32_t group = qwen4_weight_format_default_group(fmt);
    const luisa::string fmt_name_storage{qwen4_weight_format_name(fmt)};
    const char *fmt_name = fmt_name_storage.c_str();
    const uint32_t N = b.opt.quick ? 65536u : kLmVocab;
    const uint32_t K = kH;
    char shape[96];
    std::snprintf(shape, sizeof(shape), "M=1;K=2048;N=%u;%s%s", N, fmt_name,
                  b.opt.quick ? ";quick" : "");
    // Chunked host generation + packing (the full FP32 matrix would be 2 GiB
    // at N = 248320). Chunk 0's FP32 rows are kept for the oracle slice.
    constexpr uint32_t chunk_rows = 8192u;
    const uint32_t pack = fmt == Qwen4WeightFormat::bf16 ? 2u
                          : fmt == Qwen4WeightFormat::w4_a16 ? 8u
                                                             : 4u;
    const uint32_t scale_rows = fmt == Qwen4WeightFormat::bf16 ? 0u
                                : fmt == Qwen4WeightFormat::fp8_e4m3 ? (K + 63u) / 64u
                                : fmt == Qwen4WeightFormat::q8_0   ? K / 32u
                                                                   : K / group;
    const uint64_t total_words = static_cast<uint64_t>(N) * K / pack;
    const uint64_t total_scales = static_cast<uint64_t>(N) * scale_rows;
    luisa::vector<uint32_t> words(total_words);
    luisa::vector<float> scales(total_scales);
    Rng rng{0x1EADAull};
    for (uint32_t r0 = 0u; r0 < N; r0 += chunk_rows) {
        const uint32_t rows = std::min(chunk_rows, N - r0);
        luisa::vector<float> w(rows * K);
        rng.fill(w, -0.05f, 0.05f);
        luisa::vector<uint32_t> cw(rows * K / pack);
        luisa::vector<float> cs(rows * scale_rows);
        const auto ps = qwen4_pack_matrix_f32(w, K, rows, fmt, group, cw, cs);
        check(ps.ok(), "lm head pack chunk");
        std::memcpy(words.data() + static_cast<size_t>(r0) * K / pack, cw.data(),
                    cw.size() * sizeof(uint32_t));
        if (scale_rows > 0u) {
            std::memcpy(scales.data() + static_cast<size_t>(r0) * scale_rows, cs.data(),
                        cs.size() * sizeof(float));
        }
    }
    auto w_buf = upload(b.dev, b.stream, words);
    auto s_buf = upload(b.dev, b.stream, scales);
    luisa::vector<float> x(K);
    rng.fill(x, -1.0f, 1.0f);
    auto x_buf = upload(b.dev, b.stream, x);
    auto y_buf = b.dev.create_buffer<float>(N);
    // Oracle on the first chunk rows, consuming the DEQUANTIZED packed words
    // (the exact weights the kernel decodes; BF16 quantization of the raw
    // FP32 chunk would otherwise dominate the delta).
    const uint32_t oracle_rows = std::min(N, chunk_rows);
    {
        CommandList cmd;
        check(dsl.packed_gemv(cmd, x_buf.view(), w_buf.view(), s_buf.view(), y_buf.view(), 1u,
                              N, K)
                  .ok(),
              "lm head gate dispatch");
        b.stream << cmd.commit() << synchronize();
        luisa::vector<float> chunk0_dequant(static_cast<size_t>(oracle_rows) * K);
        const auto ds = qwen4_dequant_matrix_f32(
            luisa::span<const uint32_t>{words.data(),
                                        static_cast<size_t>(oracle_rows) * K / pack},
            luisa::span<const float>{scales.data(),
                                     static_cast<size_t>(oracle_rows) * scale_rows},
            K, oracle_rows, fmt, group, chunk0_dequant);
        check(ds.ok(), "lm head dequant oracle chunk");
        luisa::vector<float> y_ref(oracle_rows);
        check(ref_qwen4_matmul(x, 1u, K, chunk0_dequant, oracle_rows, y_ref).ok(),
              "lm head oracle");
        const auto y_dev = download(b.stream, y_buf, oracle_rows);
        check(all_finite(y_dev), "lm head output finite");
        const double d = max_abs_delta(y_dev, y_ref);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "N=%u %s first-%u-rows max|delta|=%.3g vs FP64", N,
                      fmt_name, oracle_rows, d);
        const double tol = fmt == Qwen4WeightFormat::bf16 ? 1e-3 : 1e-2;
        check(d < tol, "lm head dsl vs FP64 oracle", msg);
    }
    const uint64_t bytes = total_words * 4u + total_scales * 4u + (K + N) * 4u;
    const uint64_t flops = 2ull * N * K;
    auto run_mode = [&](Qwen4BackendOps &ops, const char *mode) -> ResultRow {
        bool ok = true;
        auto samples = b.time_arm(
            [&](CommandList &cmd, uint32_t) {
                const auto st = ops.packed_gemv(cmd, x_buf.view(), w_buf.view(), s_buf.view(),
                                                y_buf.view(), 1u, N, K);
                if (!st.ok()) {
                    check(false, "lm head dispatch", st.message);
                    ok = false;
                }
            },
            ok);
        return b.make_row("ops", "lm_head_gemv", mode, shape, 1u, static_cast<double>(bytes),
                          static_cast<double>(flops), samples, ok);
    };
    auto dsl_row = run_mode(dsl, "dsl");
    if (nv != nullptr) {
        auto nv_row = run_mode(*nv, "cuda_nvrtc");
        print_ratio("ops", "lm_head_gemv", shape, dsl_row.median_ms, nv_row.median_ms, -1.0);
        rows.push_back(std::move(nv_row));
    } else {
        print_skip_nvrtc("ops", "lm_head_gemv", shape, b.opt.backend.c_str());
    }
    rows.push_back(std::move(dsl_row));
    std::printf("INFO,ops,lm_head_gemv,N=%u,weight_mib=%.1f,replicas=1 (matrix > 64 MiB)\n",
                N, static_cast<double>(bytes) / 1048576.0);
}

int suite_ops(Device &dev, Stream &stream, const Options &opt) {
    std::printf("\n==== suite ops: DSL vs CUDA NVRTC A/B operator matrix ====\n");
    std::printf("canonical dims: H=%u C=%u SW=%u B=%u gdn=%ux%ux%u qsa=%ux%ux%u "
                "idx=%ux%u blk=%u topk=%u moe_I=%u\n",
                kH, kC, kSW, kB, kGdnQk, kGdnVh, kGdnD, kQsaQh, kQsaKvh, kQsaD, kIdxQh,
                kIdxD, kBlk, kTopK, kMoeI);
    Bench b(dev, stream, opt);
    Qwen4DslOps::Config cfg;
    cfg.format = opt.format;
    cfg.w4_group = qwen4_weight_format_default_group(opt.format);
    auto dsl_r = Qwen4BackendOps::create(dev, Qwen4KernelMode::dsl, cfg);
    check(dsl_r.ok(), "Qwen4BackendOps dsl create",
          dsl_r.ok() ? luisa::string{} : dsl_r.status.message);
    if (!dsl_r.ok()) { return 1; }
    auto dsl = std::move(*dsl_r.value);
    Qwen4BackendOps::Ptr nv{};
    if (b.is_cuda) {
        Clock jit;
        jit.tic();
        auto nv_r = Qwen4BackendOps::create(dev, Qwen4KernelMode::cuda_nvrtc, cfg);
        check(nv_r.ok(), "Qwen4BackendOps cuda_nvrtc create",
              nv_r.ok() ? luisa::string{} : nv_r.status.message);
        if (nv_r.ok()) {
            nv = std::move(*nv_r.value);
            std::printf("INFO,ops,cuda_nvrtc,jit_compile_ms=%.1f\n", jit.toc());
        }
    }
    luisa::vector<ResultRow> rows;
    arm_hc(b, *dsl, nv.get(), rows);
    arm_gdn(b, *dsl, nv.get(), rows);
    arm_qsa_canonical_gate(b, *dsl, nv.get());
    arm_qsa_indexer(b, *dsl, nv.get(), rows);
    arm_qsa_sparse_attn(b, *dsl, nv.get(), rows);
    arm_moe(b, *dsl, nv.get(), rows);
    arm_lm_head(b, *dsl, nv.get(), rows);
    print_summary_table("ops", opt, rows);
    return 0;
}

// ===========================================================================
// Suite 2: MoE offload sweep.
// ===========================================================================
int suite_offload(Device &dev, Stream &stream, const Options &opt) {
    std::printf("\n==== suite offload: MoE offload sweep (mock_offload_stress) ====\n");
    Bench b(dev, stream, opt);
    // Sparse probe: tile size (the only allowed skip).
    uint32_t tile_bytes = 0u;
    {
        auto probe = dev.create_sparse_buffer<uint32_t>(1u);
        if (!probe) {
            std::printf("SKIPPED,offload,all,backend %s has no sparse-buffer support\n",
                        opt.backend.c_str());
            return 0;
        }
        tile_bytes = probe.tile_size_bytes();
    }
    const auto g = Qwen4Geometry::mock_offload_stress(false);
    auto mock_r = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
    check(mock_r.ok(), "offload mock generate");
    if (!mock_r.ok()) { return 1; }
    auto &mock = *mock_r.value;
    luisa::vector<ResultRow> rows;
    const uint64_t mib = 1024ull * 1024ull;
    for (const auto fmt : {Qwen4WeightFormat::bf16, Qwen4WeightFormat::fp8_e4m3,
                           Qwen4WeightFormat::q8_0, Qwen4WeightFormat::w4_a16}) {
        const luisa::string fmt_name_storage{qwen4_weight_format_name(fmt)};
        const char *fmt_name = fmt_name_storage.c_str();
        Qwen4WeightConfig cfg;
        cfg.format = fmt;
        cfg.w4_group = qwen4_weight_format_default_group(fmt);
        // Probe pass: persistent footprint + auto page size + expert blob size.
        uint64_t persistent_bytes = 0u, auto_page = 0u, blob_bytes = 0u;
        {
            cfg.max_reserved_bytes = 4ull * 1024ull * mib;
            auto probe = Qwen4WeightStore::create_from_mock(dev, stream, mock, cfg);
            check(probe.ok(), "offload probe create",
                  probe.ok() ? luisa::string{} : probe.status.message);
            if (!probe.ok()) { continue; }
            persistent_bytes = (**probe.value).persistent_bytes();
            auto_page = (**probe.value).buffer_stats().page_size_bytes;
            blob_bytes = (**probe.value).expert_layout().total_bytes;
        }
        for (const uint64_t hint_mib : {2ull, 4ull, 6ull}) {
            const uint64_t hint = hint_mib * mib;
            char shape[96];
            std::snprintf(shape, sizeof(shape), "fmt=%s;page=%lluM", fmt_name,
                          static_cast<unsigned long long>(hint_mib));
            if (hint % tile_bytes != 0u) {
                std::printf("SKIPPED,offload,%s,page hint %llu MiB is not a tile multiple "
                            "(tile=%u B)\n",
                            shape, static_cast<unsigned long long>(hint_mib), tile_bytes);
                continue;
            }
            cfg.page_bytes_hint = hint;
            // Tight 4-page pool; preallocation DISABLED so every first touch
            // is a true miss and the simulated hit rates are real (with the
            // default ratio = 1.0 the create() pre-uploads the pool and every
            // wave would read as a hit).
            cfg.preallocate_budget_ratio = 0.0f;
            cfg.max_reserved_bytes = persistent_bytes + 4ull * hint;
            auto store_r = Qwen4WeightStore::create_from_mock(dev, stream, mock, cfg);
            check(store_r.ok(), "offload store create",
                  store_r.ok() ? luisa::string{} : store_r.status.message);
            if (!store_r.ok()) { continue; }
            auto &store = **store_r.value;
            std::printf("INFO,offload,%s,blob_KiB=%.0f,pool_pages=4,page_KiB=%llu,"
                        "max_wave_experts=%u,auto_page_KiB=%llu\n",
                        shape, blob_bytes / 1024.0,
                        static_cast<unsigned long long>(hint / 1024ull),
                        store.max_wave_experts(),
                        static_cast<unsigned long long>(auto_page / 1024ull));
            for (const uint32_t hit_pct : {0u, 50u, 100u}) {
                char full_shape[128];
                std::snprintf(full_shape, sizeof(full_shape), "%s;hit=%u", shape, hit_pct);
                luisa::vector<double> samples;
                uint64_t hits = 0u, misses = 0u, evictions = 0u, uploaded = 0u;
                bool ok = true;
                uint32_t cursor = 0u; // 0%% arm: rotating cursor over 128 experts
                for (uint32_t i = 0u; i < opt.iters; ++i) {
                    uint32_t layer = 0u;
                    uint32_t ids[4] = {0u, 1u, 2u, 3u};
                    if (hit_pct == 0u) {
                        // Strictly uncached rotating waves: cycle all 4 layers
                        // x 8 expert groups (32 distinct waves) so every
                        // wave's units were evicted since their last use --
                        // 100% miss + eviction regardless of page sharing.
                        layer = cursor % 4u;
                        const uint32_t base = ((cursor / 4u) * 4u) % 32u;
                        for (uint32_t j = 0u; j < 4u; ++j) { ids[j] = base + j; }
                        cursor += 1u;
                    } else if (hit_pct == 50u) {
                        // Overlapping stride-2 windows: consecutive waves share
                        // exactly 2 of 4 experts.
                        const uint32_t base = (2u * i) % 32u;
                        for (uint32_t j = 0u; j < 4u; ++j) { ids[j] = (base + j) % 32u; }
                    } else {
                        // All-resident steady state: the same wave every time.
                    }
                    Clock clock;
                    clock.tic();
                    {
                        auto wave = store.acquire_expert_wave(
                            layer, false, luisa::span<const uint32_t>{ids, 4u});
                        if (!wave.ok()) {
                            check(false, "offload wave acquire", wave.status.message);
                            ok = false;
                            break;
                        }
                        hits += wave.value->cache_hits();
                        misses += wave.value->cache_misses();
                        evictions += wave.value->evictions_delta();
                        uploaded += wave.value->upload_bytes_delta();
                        // The wave's "compute" is the upload itself; drain the
                        // stream so the sample covers the DMA completion.
                        stream.synchronize();
                    }
                    samples.push_back(clock.toc());
                }
                const double med = median(samples);
                const double gbps =
                    med > 0.0 ? (static_cast<double>(uploaded) / samples.size()) / med * 1.0e-6
                              : 0.0;
                ResultRow r;
                r.suite = "offload";
                r.op = "expert_wave_prepare";
                r.mode = "store";
                r.backend = opt.backend;
                r.shape = full_shape;
                r.iters = static_cast<uint32_t>(samples.size());
                r.replicas = 1u;
                r.min_ms = min_of(samples);
                r.median_ms = med;
                r.p95_ms = percentile(samples, 95.0);
                r.gbps = gbps;
                r.gflops = 0.0;
                r.ok = ok;
                print_result(r);
                std::printf("OFFLOAD_DETAIL,%s,waves=%u,hits=%llu,misses=%llu,"
                            "evictions=%llu,upload_MiB=%.2f,pcie_GBps=%.3f\n",
                            full_shape, r.iters, static_cast<unsigned long long>(hits),
                            static_cast<unsigned long long>(misses),
                            static_cast<unsigned long long>(evictions),
                            uploaded / 1048576.0, gbps);
                rows.push_back(std::move(r));
            }
        }
    }
    print_summary_table("offload", opt, rows);
    return 0;
}

// ===========================================================================
// Suite 3: N-gram / PLE host fiber vs device shader sweep.
// ===========================================================================
int suite_ngram(Device &dev, Stream &stream, const Options &opt) {
    std::printf("\n==== suite ngram: N-gram / PLE host fiber vs device shader ====\n");
    Bench b(dev, stream, opt);
    auto g = Qwen4Geometry::mock_small(false);
    g.ple_head_dim = 128u; // canonical PLE head width
    const uint32_t embed = g.ple_embed_dim(); // 16 * 128 = 2048
    luisa::vector<uint32_t> batch_sizes{1u, 4u, 16u, 64u};
    if (!opt.quick) { batch_sizes.push_back(256u); }
    luisa::vector<ResultRow> rows;
    for (const auto fmt : {Qwen4PleFormat::bf16, Qwen4PleFormat::q8_0, Qwen4PleFormat::q5_1,
                           Qwen4PleFormat::iq4_nl}) {
        const luisa::string fmt_name_storage{qwen4_ple_format_name(fmt)};
        const char *fmt_name = fmt_name_storage.c_str();
        auto mock_r = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, fmt);
        check(mock_r.ok(), "ngram mock generate");
        if (!mock_r.ok()) { continue; }
        auto &mock = *mock_r.value;
        // Deterministic token stream (with EOS/PAD predecessor resets).
        Rng rng{0xC0FFEE00ull + 17u * static_cast<uint32_t>(fmt)};
        luisa::vector<uint32_t> tokens(256u);
        for (auto &t : tokens) { t = rng.next() % g.vocab_size; }
        tokens[85] = static_cast<uint32_t>(mock.hash_params.ple_eos_token_id);
        tokens[170] = static_cast<uint32_t>(mock.hash_params.ple_pad_token_id);
        struct ModeCase {
            Qwen4NgramMode mode;
            uint32_t workers;
        };
        const ModeCase modes[5] = {
            {Qwen4NgramMode::host_fiber, 1u}, {Qwen4NgramMode::host_fiber, 2u},
            {Qwen4NgramMode::host_fiber, 4u}, {Qwen4NgramMode::host_fiber, 8u},
            {Qwen4NgramMode::device_shader, 0u},
        };
        for (const auto &mc : modes) {
            Qwen4NgramConfig cfg;
            cfg.mode = mc.mode;
            cfg.ple_format = fmt;
            cfg.worker_count = mc.workers;
            cfg.device_max_shard_bytes = 512ull * 1024ull; // sharded BindlessArray
            auto provider_r =
                Qwen4PleNgramProvider::create_from_mock(dev, stream, mock, cfg,
                                                        Qwen4OptimizationCaps{}, 256u);
            char mode_name[64];
            if (mc.mode == Qwen4NgramMode::host_fiber) {
                std::snprintf(mode_name, sizeof(mode_name), "host_fiber(w=%u)", mc.workers);
            } else {
                std::snprintf(mode_name, sizeof(mode_name), "device_shader");
            }
            check(provider_r.ok(), "ngram provider create",
                  provider_r.ok() ? luisa::string{} : provider_r.status.message);
            if (!provider_r.ok()) { continue; }
            auto provider = std::move(*provider_r.value);
            // Correctness spot check per (format, mode): T = 4 vs the CPU oracle.
            {
                luisa::vector<float> want(4u * embed);
                Qwen4PleTokenHistory oracle_h{};
                check(ref_qwen4_ple_lookup(g, mock.hash_params, fmt, mock.ple_table_bytes,
                                           luisa::span<const uint32_t>{tokens.data(), 4u},
                                           qwen4_ple_initial_history(mock.hash_params),
                                           oracle_h, want)
                          .ok(),
                      "ngram oracle lookup");
                auto dst = dev.create_buffer<float>(4u * embed);
                Qwen4PleTokenHistory h{};
                const auto st = provider->lookup_to_buffer(
                    stream, dst.view(), luisa::span<const uint32_t>{tokens.data(), 4u},
                    qwen4_ple_initial_history(mock.hash_params), h, nullptr);
                check(st.ok(), "ngram spot lookup");
                const auto got = download(stream, dst, 4u * embed);
                bool exact = got.size() == want.size();
                for (size_t i = 0u; exact && i < got.size(); ++i) {
                    exact = std::memcmp(&got[i], &want[i], sizeof(float)) == 0;
                }
                char msg[128];
                std::snprintf(msg, sizeof(msg), "%s fmt=%s T=4 bit-exact vs oracle", mode_name,
                              fmt_name);
                check(exact, "ngram lookup parity", msg);
            }
            for (const uint32_t T : batch_sizes) {
                char shape[96];
                std::snprintf(shape, sizeof(shape), "T=%u;fmt=%s", T, fmt_name);
                auto dst = dev.create_buffer<float>(T * embed);
                luisa::vector<double> samples;
                Qwen4PleNgramProvider::LookupStats last{};
                double hash_ms = 0.0, fiber_ms = 0.0, stall_ms = 0.0, upload_ms = 0.0;
                uint64_t h2d = 0u;
                bool ok = true;
                for (uint32_t w = 0u; w < opt.warmup; ++w) {
                    Qwen4PleTokenHistory h{};
                    const auto st = provider->lookup_to_buffer(
                        stream, dst.view(), luisa::span<const uint32_t>{tokens.data(), T},
                        qwen4_ple_initial_history(mock.hash_params), h, nullptr);
                    if (!st.ok()) {
                        check(false, "ngram warmup", st.message);
                        ok = false;
                    }
                }
                for (uint32_t i = 0u; ok && i < opt.iters; ++i) {
                    Qwen4PleTokenHistory h{};
                    Qwen4PleNgramProvider::LookupStats stats{};
                    Clock clock;
                    clock.tic();
                    const auto st = provider->lookup_to_buffer(
                        stream, dst.view(), luisa::span<const uint32_t>{tokens.data(), T},
                        qwen4_ple_initial_history(mock.hash_params), h, &stats);
                    const double ms = clock.toc();
                    if (!st.ok()) {
                        check(false, "ngram lookup", st.message);
                        ok = false;
                        break;
                    }
                    samples.push_back(ms);
                    last = stats;
                    hash_ms += stats.hash_ms;
                    fiber_ms += stats.fiber_wall_ms;
                    stall_ms += stats.wait_stall_ms;
                    upload_ms += stats.upload_ms;
                    h2d = stats.h2d_bytes;
                }
                const double med = median(samples);
                const double rows_per_ms =
                    med > 0.0 ? static_cast<double>(T) * 16.0 / med : 0.0;
                ResultRow r;
                r.suite = "ngram";
                r.op = "ple_lookup";
                r.mode = mode_name;
                r.backend = opt.backend;
                r.shape = shape;
                r.iters = static_cast<uint32_t>(samples.size());
                r.replicas = 1u;
                r.min_ms = min_of(samples);
                r.median_ms = med;
                r.p95_ms = percentile(samples, 95.0);
                r.gbps = med > 0.0 ? static_cast<double>(h2d) / med * 1.0e-6 : 0.0;
                r.gflops = rows_per_ms; // rows/ms in the GFLOP/s column (labeled)
                r.ok = ok;
                print_result(r);
                const uint32_t n = static_cast<uint32_t>(samples.size());
                std::printf("NGRAM_DETAIL,%s,%s,T=%u,hash_ms=%.6f,fiber_wall_ms=%.6f,"
                            "wait_stall_ms=%.6f,upload_ms=%.6f,total_ms=%.6f,rows_per_ms=%.1f,"
                            "h2d_bytes=%llu,workers_used=%u,shards=%u\n",
                            mode_name, fmt_name, T, n ? hash_ms / n : 0.0,
                            n ? fiber_ms / n : 0.0, n ? stall_ms / n : 0.0,
                            n ? upload_ms / n : 0.0, med, rows_per_ms,
                            static_cast<unsigned long long>(h2d), last.workers_used,
                            provider->shard_count());
                rows.push_back(std::move(r));
            }
        }
    }
    print_summary_table("ngram", opt, rows);
    return 0;
}

// ===========================================================================
// Suite 4: end-to-end mock engine + MTP + zero-overhead check.
// ===========================================================================
void print_mem_snapshot(const Qwen4MemSnapshot &m) {
    std::printf("MEM,vram_total_MiB=%.1f,persistent=%.1f,offload_resident=%.1f,"
                "free_heaps=%.1f,qsa_kv=%.1f,qsa_idx=%.1f,gdn=%.1f,ple=%.1f,act=%.1f,"
                "mtp=%.1f,host_offload=%.1f,host_ngram=%.1f,host_rss=%.1f\n",
                m.vram_total_tracked / 1048576.0, m.vram_persistent_weights / 1048576.0,
                m.vram_offload_resident / 1048576.0, m.vram_offload_free_heaps / 1048576.0,
                m.vram_qsa_kv_committed / 1048576.0, m.vram_qsa_indexer / 1048576.0,
                m.vram_gdn_state / 1048576.0, m.vram_ple_state / 1048576.0,
                m.vram_activations / 1048576.0, m.vram_mtp_state / 1048576.0,
                m.host_offload_weights / 1048576.0, m.host_ngram_table / 1048576.0,
                m.host_process_rss / 1048576.0);
}

[[nodiscard]] Qwen4EngineCreateInfo e2e_info(Qwen4KernelMode mode, bool enable_mtp) {
    Qwen4EngineCreateInfo info;
    info.options.kernel_mode = mode;
    info.options.weights.format = Qwen4WeightFormat::bf16;
    info.options.weights.max_reserved_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    info.options.ngram.mode = Qwen4NgramMode::host_fiber;
    info.options.ngram.ple_format = Qwen4PleFormat::bf16;
    info.options.enable_mtp = enable_mtp;
    info.norm_convention = Qwen4NormConvention::one_plus_w;
    info.kv_dtype = QwenKvDType::f32;
    info.max_prefill_chunk = 64u;
    info.qsa_query_chunk = 64u;
    info.bench_mode = Qwen4BenchTimingMode::async_phase;
    return info;
}

void run_e2e_mode(Bench &b, const Qwen4MockCheckpoint &mock, Qwen4KernelMode mode,
                  const char *mode_name, luisa::vector<ResultRow> &rows) {
    const auto &opt = b.opt;
    // Deterministic 32-token prompt (crosses QSA 4-token groups + PLE history).
    const uint32_t prompt_len = 32u;
    luisa::vector<uint32_t> prompt(prompt_len);
    for (uint32_t i = 0u; i < prompt_len; ++i) { prompt[i] = (i * 37u + 11u) % 251u; }
    prompt[13] = 255u; // mock PLE EOS sentinel
    const uint32_t decode_steps = 16u;

    // ---- MTP OFF: prefill(T=32) + 16 decode steps --------------------------
    double ttft_ms = 0.0, prefill_tok_s = 0.0;
    {
        auto info = e2e_info(mode, false);
        auto engine_r = Qwen4Engine::create_from_mock(b.dev, b.stream, mock, info);
        check(engine_r.ok(), "e2e engine create (mtp off)",
              engine_r.ok() ? luisa::string{} : engine_r.status.message);
        if (!engine_r.ok()) { return; }
        auto engine = std::move(*engine_r.value);
        std::printf("INFO,e2e,%s,startup_ms=%.1f,jit_ms=%.1f,max_wave_experts=%u\n",
                    mode_name, engine->info().startup_ms, engine->info().jit_compile_ms,
                    engine->info().max_wave_experts);
        luisa::vector<float> logits;
        Clock clock;
        clock.tic();
        const auto ps = engine->prefill(prompt, &logits);
        ttft_ms = clock.toc();
        check(ps.ok(), "e2e prefill", ps.message);
        if (!ps.ok()) { return; }
        prefill_tok_s = ttft_ms > 0.0 ? 1000.0 * prompt_len / ttft_ms : 0.0;
        auto next_r = qwen_argmax(logits);
        check(next_r.ok(), "e2e argmax");
        uint32_t next = next_r.ok() ? *next_r.value : 0u;
        luisa::vector<double> tpot;
        clock.tic();
        for (uint32_t i = 0u; i < decode_steps; ++i) {
            luisa::vector<float> step_logits;
            Clock step_clock;
            step_clock.tic();
            const auto ds = engine->decode(next, &step_logits);
            tpot.push_back(step_clock.toc());
            if (!ds.ok()) {
                check(false, "e2e decode", ds.message);
                break;
            }
            auto arg = qwen_argmax(step_logits);
            if (!arg.ok()) {
                check(false, "e2e argmax step");
                break;
            }
            next = *arg.value;
        }
        const double decode_wall = clock.toc();
        const double med_tpot = median(tpot);
        ResultRow r;
        r.suite = "e2e";
        r.op = "prefill_ttft";
        r.mode = mode_name;
        r.backend = opt.backend;
        r.shape = "T=32;mtp=off";
        r.iters = 1u;
        r.min_ms = ttft_ms;
        r.median_ms = ttft_ms;
        r.p95_ms = ttft_ms;
        r.gflops = prefill_tok_s; // tok/s in the GFLOP/s column (labeled)
        print_result(r);
        rows.push_back(r);
        r.op = "decode_tpot";
        r.shape = "T=1;mtp=off";
        r.iters = static_cast<uint32_t>(tpot.size());
        r.min_ms = min_of(tpot);
        r.median_ms = med_tpot;
        r.p95_ms = percentile(tpot, 95.0);
        r.gflops = med_tpot > 0.0 ? 1000.0 / med_tpot : 0.0; // tok/s
        print_result(r);
        rows.push_back(r);
        std::printf("E2E_DETAIL,%s,mtp=off,ttft_ms=%.3f,prefill_tok_s=%.1f,tpot_med_ms=%.3f,"
                    "decode_tok_s=%.1f,decode_wall_ms=%.3f\n",
                    mode_name, ttft_ms, prefill_tok_s, med_tpot,
                    med_tpot > 0.0 ? 1000.0 / med_tpot : 0.0, decode_wall);
        // Async wall row for the macro=0 vs macro=1 zero-overhead comparison.
        r.op = "async_wall";
        r.shape = "prefill32+decode16;mtp=off";
        r.iters = 1u;
        r.min_ms = ttft_ms + decode_wall;
        r.median_ms = ttft_ms + decode_wall;
        r.p95_ms = ttft_ms + decode_wall;
        r.gflops = 0.0;
        print_result(r);
        rows.push_back(r);
        print_mem_snapshot(engine->memory_snapshot());
    }
    // ---- MTP ON: draft_depth=3, stochastic temp=0.8 -------------------------
    {
        auto info = e2e_info(mode, true);
        auto engine_r = Qwen4Engine::create_from_mock(b.dev, b.stream, mock, info);
        check(engine_r.ok(), "e2e engine create (mtp on)",
              engine_r.ok() ? luisa::string{} : engine_r.status.message);
        if (!engine_r.ok()) { return; }
        auto engine = std::move(*engine_r.value);
        Qwen4MtpConfig mtp_cfg;
        mtp_cfg.draft_depth = 3u;
        mtp_cfg.sample_options.temperature = 0.8f;
        mtp_cfg.sample_options.seed = 0x5157454E34ull;
        auto exec_r = Qwen4MtpExecutor::create(*engine, mtp_cfg);
        check(exec_r.ok(), "e2e mtp executor create",
              exec_r.ok() ? luisa::string{} : exec_r.status.message);
        if (!exec_r.ok()) { return; }
        auto exec = std::move(*exec_r.value);
        uint32_t first = 0u;
        Clock clock;
        clock.tic();
        const auto ps = exec->prefill(prompt, first);
        const double mtp_ttft = clock.toc();
        check(ps.ok(), "e2e mtp prefill", ps.message);
        if (!ps.ok()) { return; }
        uint64_t emitted = 1u;
        uint32_t rounds = 0u;
        clock.tic();
        while (emitted < 1u + decode_steps) {
            auto round = exec->step_round();
            if (!round.ok()) {
                check(false, "e2e mtp step_round", round.status.message);
                break;
            }
            emitted += round.value->emitted_tokens.size();
            ++rounds;
        }
        const double mtp_wall = clock.toc();
        const auto &st = exec->stats();
        const double tok_s = mtp_wall > 0.0 ? 1000.0 * emitted / mtp_wall : 0.0;
        ResultRow r;
        r.suite = "e2e";
        r.op = "mtp_speculative";
        r.mode = mode_name;
        r.backend = opt.backend;
        r.shape = "T=32;draft=3;temp=0.8";
        r.iters = rounds;
        r.min_ms = 0.0;
        r.median_ms = rounds > 0u ? mtp_wall / rounds : 0.0;
        r.p95_ms = 0.0;
        r.gflops = tok_s; // tok/s in the GFLOP/s column (labeled)
        print_result(r);
        rows.push_back(r);
        std::printf("E2E_DETAIL,%s,mtp=on,ttft_ms=%.3f,rounds=%u,emitted=%llu,"
                    "accept_rate=%.3f,tokens_per_round=%.2f,draft_ms=%.2f,verify_ms=%.2f,"
                    "rollback_ms=%.2f,wall_ms=%.2f,tok_s=%.1f\n",
                    mode_name, mtp_ttft, rounds, static_cast<unsigned long long>(emitted),
                    st.acceptance_rate(), st.tokens_per_round(), st.total_draft_ms,
                    st.total_verify_ms, st.total_rollback_ms, mtp_wall, tok_s);
        print_mem_snapshot(engine->memory_snapshot());
#if QWEN4_ENABLE_BENCHMARK
        if (!opt.out_dir.empty()) {
            luisa::filesystem::path out_dir;
            if (!luisa::path_from_narrow(opt.out_dir.c_str(), out_dir)) {
                check(false, "e2e --out path invalid");
            } else {
                luisa::unordered_map<luisa::string, luisa::string> metadata;
                metadata.emplace("backend", opt.backend);
                metadata.emplace("kernel_mode", luisa::string{qwen4_kernel_mode_name(mode)});
                metadata.emplace("ngram_mode", "host_fiber");
                metadata.emplace("weight_format", "bf16");
                metadata.emplace("enable_mtp", "true");
                metadata.emplace("draft_depth", "3");
                metadata.emplace("suite", "e2e");
                metadata.emplace("quick", opt.quick ? "true" : "false");
                metadata.emplace("checkpoint", "mock_small");
                const auto es = engine->bench_context().export_all(out_dir, metadata);
                check(es.ok(), "e2e bench export_all", es.message);
                if (es.ok()) {
                    std::printf("benchmark: exported steps.csv kernels.csv memory.csv "
                                "summary.json trace.json to %s\n",
                                opt.out_dir.c_str());
                }
                std::printf("%s\n", engine->bench_context().format_console_summary().c_str());
            }
        }
#endif
    }
}

int suite_e2e(Device &dev, Stream &stream, const Options &opt) {
    std::printf("\n==== suite e2e: mock engine + MTP + zero-overhead check ====\n");
    Bench b(dev, stream, opt);
    auto mock_r =
        Qwen4MockCheckpoint::generate(Qwen4Geometry::mock_small(true), 0x5157454E34ull,
                                      Qwen4PleFormat::bf16);
    check(mock_r.ok(), "e2e mock generate");
    if (!mock_r.ok()) { return 1; }
    auto &mock = *mock_r.value;
    std::printf("QWEN4_ENABLE_BENCHMARK=%d\n", QWEN4_ENABLE_BENCHMARK);
#if QWEN4_ENABLE_BENCHMARK
    std::printf("bench context: Qwen4BenchContext active (async_phase default)\n");
#else
    std::printf("bench context: sizeof(NoopBenchContext)=%zu (zero-overhead build)\n",
                sizeof(NoopBenchContext));
#endif
    luisa::vector<ResultRow> rows;
    run_e2e_mode(b, mock, Qwen4KernelMode::dsl, "dsl", rows);
    if (b.is_cuda) {
        run_e2e_mode(b, mock, Qwen4KernelMode::cuda_nvrtc, "cuda_nvrtc", rows);
    } else {
        print_skip_nvrtc("e2e", "engine", "prefill+decode+mtp", opt.backend.c_str());
    }
    print_summary_table("e2e", opt, rows);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    unbuffered_output();
    Options opt;
    if (!parse_cli(argc, argv, opt)) {
        std::fprintf(stderr, "%s", kUsage);
        return 2;
    }
    if (opt.help) {
        std::printf("%s", kUsage);
        return 0;
    }
    Context context{argv[0]};
    auto device = context.create_device(opt.backend.c_str());
    if (!device) {
        std::fprintf(stderr, "failed to create device for backend '%s'\n",
                     opt.backend.c_str());
        return 2;
    }
    auto stream = device.create_stream();
    std::printf("benchmark_qwen4 backend=%s suite=%s iters=%u warmup=%u format=%s%s\n",
                opt.backend.c_str(),
                opt.suite == Suite::all      ? "all"
                : opt.suite == Suite::ops    ? "ops"
                : opt.suite == Suite::offload ? "offload"
                : opt.suite == Suite::ngram  ? "ngram"
                                             : "e2e",
                opt.iters, opt.warmup,
                luisa::string{qwen4_weight_format_name(opt.format)}.c_str(),
                opt.quick ? " quick" : "");
    print_result_header();
    if (opt.suite == Suite::all || opt.suite == Suite::ops) { suite_ops(device, stream, opt); }
    if (opt.suite == Suite::all || opt.suite == Suite::offload) {
        suite_offload(device, stream, opt);
    }
    if (opt.suite == Suite::all || opt.suite == Suite::ngram) {
        suite_ngram(device, stream, opt);
    }
    if (opt.suite == Suite::all || opt.suite == Suite::e2e) { suite_e2e(device, stream, opt); }
    stream.synchronize();
    std::printf("\nbenchmark_qwen4 on %s: %s (%d checks passed, %d failed)\n",
                opt.backend.c_str(), failures == 0 ? "ALL PASSED" : "FAILED", passes,
                failures);
    return failures == 0 ? 0 : 1;
}
