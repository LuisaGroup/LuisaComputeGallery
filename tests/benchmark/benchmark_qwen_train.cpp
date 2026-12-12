// Cache-resistant Qwen3.5 training backward/optimizer/step benchmark.
// Every arm performs real backward dispatches, cycles independent slab-backed
// replicas, synchronizes only at sample boundaries, and validates a finite,
// nonzero post-timing checksum. Vulkan always selects native XIR-to-SPIR-V.
#include <luisa/luisa-compute.h>
#include <luisa/core/clock.h>
#include <luisa/dsl/sugar.h>

#include "inference/common/kernels/dsl_ops.h"
#include "train/kernels/kernels_act_bwd.h"
#include "train/kernels/kernels_attn_bwd.h"
#include "train/kernels/kernels_embed_bwd.h"
#include "train/kernels/kernels_gdn_bwd.h"
#include "train/kernels/train_attn_executor.h"
#include "train/kernels/train_gdn_executor.h"
#include "train/kernels/kernels_gemm_bwd.h"
#include "train/kernels/kernels_loss.h"
#include "train/kernels/kernels_norm_bwd.h"
#include "train/kernels/kernels_opt.h"
#include "train/kernels/kernels_rope_bwd.h"
#include "train/kernels/train_gemm_executor.h"
#include "train/loss.h"
#include "train/trainer.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string_view>
#include <utility>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace luisa::qwen::train;
namespace kernels = luisa::qwen::train::kernels;

namespace {

constexpr uint64_t kReplicaTargetBytes = 64ull * 1024ull * 1024ull;
constexpr uint32_t kMaxReplicas = 512u;
constexpr size_t kMaxCopyBytes = 16ull * 1024ull * 1024ull;

[[nodiscard]] Status invalid(luisa::string message) {
    return Status::error(StatusCode::invalid_argument, std::move(message));
}

[[nodiscard]] constexpr uint32_t ceil_div(uint32_t x, uint32_t d) noexcept {
    return (x + d - 1u) / d;
}

[[nodiscard]] uint64_t splitmix64(uint64_t &state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
}

[[nodiscard]] float random_float(uint64_t &state, float bound) noexcept {
    const auto u = static_cast<float>((splitmix64(state) >> 40u) * (1.0 / 16777216.0));
    return (2.0f * u - 1.0f) * bound;
}

struct Options {
    luisa::string backend;
    bool all{false};
    bool gemm{false};
    bool attn{false};
    bool gdn{false};
    bool elem{false};
    bool loss{false};
    bool opt{false};
    bool step{false};
    uint32_t seq_len{256u};
    uint32_t batch_size{1u};
    uint32_t warmup{3u};
    uint32_t iters{10u};
    ComputePrecision precision{ComputePrecision::fp32};
    OptimizerKind optimizer{OptimizerKind::adamw};
    bool grad_ckpt{false};
    bool grad_ckpt_explicit{false};
    bool optimizer_explicit{false};
    double bandwidth{0.0};
    double peak_fp32_tflops{0.0};
    double peak_bf16_tflops{0.0};
    luisa::string model_tier{"mini"};
    uint32_t vocab{0u};
    luisa::string tier{"t16"};
    luisa::string device_tag{"unknown"};
    luisa::string csv;
};

void usage() {
    std::fputs(
        "benchmark_qwen_train <cuda|vk> [--all | --suite opt|elem|step | --gemm-bwd | --attn-bwd | --gdn-bwd | --elem-bwd | --loss-ce | --opt | --step-bench]\n"
        "  [--seq-len N] [--batch-size N] [--precision fp32|bf16] [--optimizer adamw|adamw_8bit]\n"
        "  [--grad-ckpt 0|1] [--warmup N] [--iters N] [--bandwidth GB_S]\n"
        "  [--peak-tflops FP32,BF16 | --peak-fp32-tflops FP32 --peak-bf16-tflops BF16]\n"
        "  [--model-tier mini|4b-slice] [--vocab N] [--tier t16|t32|t80] [--device-tag TAG] [--csv PATH]\n", stdout);
}

[[nodiscard]] bool parse_u32(luisa::string_view text, uint32_t &value) noexcept {
    uint64_t parsed = 0u;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || parsed > UINT32_MAX) { return false; }
    value = static_cast<uint32_t>(parsed);
    return true;
}

[[nodiscard]] bool parse_options(int argc, char **argv, Options &o) {
    if (argc < 2) { return false; }
    o.backend = argv[1];
    if (o.backend != "cuda" && o.backend != "vk") { return false; }
    for (int i = 2; i < argc; ++i) {
        const luisa::string_view flag{argv[i]};
        auto next = [&]() -> luisa::string_view {
            return ++i < argc ? luisa::string_view{argv[i]} : luisa::string_view{};
        };
        if (flag == "--all") { o.all = true; }
        else if (flag == "--gemm-bwd") { o.gemm = true; }
        else if (flag == "--attn-bwd") { o.attn = true; }
        else if (flag == "--gdn-bwd") { o.gdn = true; }
        else if (flag == "--elem-bwd") { o.elem = true; }
        else if (flag == "--loss-ce") { o.loss = true; }
        else if (flag == "--opt") { o.opt = true; }
        else if (flag == "--elem") { o.elem = true; }
        else if (flag == "--step-bench" || flag == "--step") { o.step = true; }
        else if (flag == "--suite") {
            const auto value = next();
            if (value == "opt") { o.opt = true; }
            else if (value == "elem") { o.elem = true; }
            else if (value == "step") { o.step = true; }
            else { return false; }
        }
        else if (flag == "--seq-len") { if (!parse_u32(next(), o.seq_len)) { return false; } }
        else if (flag == "--batch-size") { if (!parse_u32(next(), o.batch_size)) { return false; } }
        else if (flag == "--warmup") { if (!parse_u32(next(), o.warmup)) { return false; } }
        else if (flag == "--iters") { if (!parse_u32(next(), o.iters)) { return false; } }
        else if (flag == "--grad-ckpt") {
            uint32_t value = 0u;
            if (!parse_u32(next(), value) || value > 1u) { return false; }
            o.grad_ckpt = value != 0u;
            o.grad_ckpt_explicit = true;
        } else if (flag == "--precision") {
            const auto value = next();
            if (value == "fp32") { o.precision = ComputePrecision::fp32; }
            else if (value == "bf16") { o.precision = ComputePrecision::bf16; }
            else { return false; }
        } else if (flag == "--optimizer") {
            const auto value = next();
            if (value == "adamw") { o.optimizer = OptimizerKind::adamw; }
            else if (value == "adamw_8bit") { o.optimizer = OptimizerKind::adamw_8bit; }
            else { return false; }
            o.optimizer_explicit = true;
        } else if (flag == "--bandwidth") {
            const auto value = next();
            luisa::string copy{value};
            char *end = nullptr;
            o.bandwidth = std::strtod(copy.c_str(), &end);
            if (end != copy.c_str() + copy.size() || !std::isfinite(o.bandwidth) || o.bandwidth < 0.0) { return false; }
        } else if (flag == "--peak-tflops" || flag == "--peak-fp32-tflops" || flag == "--peak-bf16-tflops") {
            auto value = next();
            auto parse_peak = [](luisa::string_view text, double &peak) {
                luisa::string copy{text};
                char *end = nullptr;
                peak = std::strtod(copy.c_str(), &end);
                return end == copy.c_str() + copy.size() && std::isfinite(peak) && peak >= 0.0;
            };
            if (flag == "--peak-fp32-tflops") {
                if (!parse_peak(value, o.peak_fp32_tflops)) { return false; }
            } else if (flag == "--peak-bf16-tflops") {
                if (!parse_peak(value, o.peak_bf16_tflops)) { return false; }
            } else {
                const auto comma = value.find(',');
                if (comma == luisa::string_view::npos || value.find(',', comma + 1u) != luisa::string_view::npos ||
                    !parse_peak(value.substr(0u, comma), o.peak_fp32_tflops) ||
                    !parse_peak(value.substr(comma + 1u), o.peak_bf16_tflops)) { return false; }
            }
        } else if (flag == "--model-tier") {
            o.model_tier = next();
            if (o.model_tier != "mini" && o.model_tier != "4b-slice") { return false; }
        } else if (flag == "--vocab") {
            if (!parse_u32(next(), o.vocab)) { return false; }
        } else if (flag == "--tier") {
            o.tier = next();
            if (o.tier != "t16" && o.tier != "t32" && o.tier != "t80") { return false; }
        } else if (flag == "--device-tag") { o.device_tag = next(); }
        else if (flag == "--csv") { o.csv = next(); }
        else if (flag == "--help" || flag == "-h") { usage(); std::exit(0); }
        else { return false; }
    }
    if (o.all) { o.gemm = o.attn = o.gdn = o.elem = o.loss = o.opt = o.step = true; }
    if (!(o.gemm || o.attn || o.gdn || o.elem || o.loss || o.opt || o.step)) { o.all = o.gemm = o.attn = o.gdn = o.elem = o.loss = o.opt = o.step = true; }
    return o.iters > 0u && o.seq_len > 0u && o.batch_size > 0u && !o.device_tag.empty();
}

template<typename Dispatch>
[[nodiscard]] Status launch(Stream &stream, uint64_t threads, uint32_t block, Dispatch &&fn) {
    if (threads == 0u) { return Status::success(); }
    auto plan = qwen::dsl::plan_qwen_threads(threads, block);
    if (!plan.ok()) { return std::move(plan.status); }
    stream << fn(plan.value->total_x, plan.value->total_y);
    return Status::success();
}

template<typename T>
void copy_from_chunked(Stream &stream, BufferView<T> view, luisa::span<const T> host) {
    LUISA_ASSERT(host.size() == view.size(), "Chunked upload size mismatch.");
    const auto chunk_elements = std::max<size_t>(1u, kMaxCopyBytes / sizeof(T));
    for (size_t offset = 0u; offset < host.size();) {
        const auto count = std::min(chunk_elements, host.size() - offset);
        stream << view.subview(offset, count).copy_from(host.subspan(offset, count)) << synchronize();
        offset += count;
    }
}

template<typename T>
void copy_to_chunked(Stream &stream, BufferView<T> view, luisa::span<T> host) {
    LUISA_ASSERT(host.size() == view.size(), "Chunked download size mismatch.");
    const auto chunk_elements = std::max<size_t>(1u, kMaxCopyBytes / sizeof(T));
    for (size_t offset = 0u; offset < host.size();) {
        const auto count = std::min(chunk_elements, host.size() - offset);
        stream << view.subview(offset, count).copy_to(host.subspan(offset, count)) << synchronize();
        offset += count;
    }
}

template<typename T>
class Ring {
public:
    Ring(Device &device, Stream &stream, uint32_t replicas) noexcept
        : _device{&device}, _stream{&stream}, _replicas{replicas} {}

    [[nodiscard]] uint32_t replicas() const noexcept { return _replicas; }

    [[nodiscard]] luisa::vector<BufferView<T>> output(size_t count) {
        auto slab = _device->create_buffer<T>(count * _replicas);
        luisa::vector<BufferView<T>> views;
        views.reserve(_replicas);
        for (uint32_t r = 0u; r < _replicas; ++r) { views.emplace_back(slab.view(r * count, count)); }
        _slabs.emplace_back(std::move(slab));
        return views;
    }

    [[nodiscard]] luisa::vector<BufferView<T>> constant(size_t count, T value) {
        luisa::vector<T> host(count * _replicas, value);
        auto views = output(count);
        copy_from_chunked(*_stream, _slabs.back().view(), luisa::span<const T>{host});
        return views;
    }

    [[nodiscard]] luisa::vector<BufferView<T>> random(size_t count, uint64_t seed, float bound)
        requires(std::is_same_v<T, float>) {
        luisa::vector<T> host(count * _replicas);
        uint64_t state = seed;
        for (auto &v : host) { v = random_float(state, bound); }
        auto views = output(count);
        copy_from_chunked(*_stream, _slabs.back().view(), luisa::span<const T>{host});
        return views;
    }

    [[nodiscard]] luisa::vector<BufferView<T>> random_int(size_t count, uint64_t seed, int32_t modulus)
        requires(std::is_same_v<T, int32_t>) {
        luisa::vector<T> host(count * _replicas);
        uint64_t state = seed;
        for (auto &v : host) { v = static_cast<int32_t>(splitmix64(state) % static_cast<uint32_t>(modulus)); }
        auto views = output(count);
        copy_from_chunked(*_stream, _slabs.back().view(), luisa::span<const T>{host});
        return views;
    }

    [[nodiscard]] luisa::vector<BufferView<T>> positions(size_t count, uint32_t period)
        requires(std::is_same_v<T, int32_t>) {
        luisa::vector<T> host(count * _replicas);
        for (size_t i = 0u; i < host.size(); ++i) { host[i] = static_cast<int32_t>((i % count) % period); }
        auto views = output(count);
        copy_from_chunked(*_stream, _slabs.back().view(), luisa::span<const T>{host});
        return views;
    }

    [[nodiscard]] luisa::vector<BufferView<uint32_t>> packed_bf16(size_t count, uint32_t k, uint32_t n, uint64_t seed)
        requires(std::is_same_v<T, uint32_t>) {
        const size_t words = (count + 1u) / 2u;
        luisa::vector<uint32_t> host(words * _replicas);
        uint64_t state = seed;
        for (uint32_t r = 0u; r < _replicas; ++r) {
            luisa::vector<float> matrix(count);
            for (auto &v : matrix) { v = random_float(state, 0.04f); }
            luisa::vector<uint32_t> packed;
            luisa::vector<float> scales;
            auto status = qwen::dsl::host_pack_matrix(qwen::dsl::QwenWeightFormat::bf16, matrix, k, n, 0u, packed, scales);
            if (!status.ok() || packed.size() != words) { return {}; }
            std::copy(packed.begin(), packed.end(), host.begin() + static_cast<ptrdiff_t>(r * words));
        }
        auto views = output(words);
        copy_from_chunked(*_stream, _slabs.back().view(), luisa::span<const uint32_t>{host});
        return views;
    }

private:
    Device *_device;
    Stream *_stream;
    uint32_t _replicas;
    luisa::vector<Buffer<T>> _slabs;
};

struct Row {
    luisa::string arm;
    luisa::string shape;
    double min_ms{0.0};
    double median_ms{0.0};
    double p95_ms{0.0};
    double flops{0.0};
    double bytes{0.0};
    double tokens_per_sec{0.0};
    uint64_t vram_bytes{0u};
    double checksum{0.0};
};

[[nodiscard]] Status checksum(Stream &stream, BufferView<float> view, double &result) {
    luisa::vector<float> host(view.size());
    if (host.empty()) { return invalid("checksum view is empty"); }
    copy_to_chunked(stream, view, luisa::span<float>{host});
    long double sum = 0.0;
    bool any = false;
    for (size_t i = 0u; i < host.size(); ++i) {
        const float value = host[i];
        if (!std::isfinite(value)) { return invalid("benchmark produced NaN/Inf in checksum output"); }
        if (value != 0.0f) { any = true; }
        sum += std::abs(static_cast<long double>(value)) * (1u + (i & 3u));
    }
    if (!any || !std::isfinite(static_cast<double>(sum)) || sum <= 0.0) {
        return invalid("benchmark checksum is zero or non-finite");
    }
    result = static_cast<double>(sum);
    return Status::success();
}

[[nodiscard]] bool is_compute_roof_arm(luisa::string_view arm) noexcept {
    return arm == "gemm-dgrad" || arm == "gemm-wgrad" || arm == "attn-gated-bwd" ||
           arm == "gdn-recurrent-bwd" || arm == "loss-ce-lm-head-bwd" || arm == "step-bench";
}

void emit_row(const Options &o, const Row &row, std::FILE *csv) {
    const double tflops = row.median_ms > 0.0 ? row.flops / (row.median_ms * 1e9) : 0.0;
    const double gbs = row.median_ms > 0.0 ? row.bytes / (row.median_ms * 1e6) : 0.0;
    const double dram_roof = o.bandwidth > 0.0 ? 100.0 * gbs / o.bandwidth : 0.0;
    const double peak = o.precision == ComputePrecision::bf16 ? o.peak_bf16_tflops : o.peak_fp32_tflops;
    const double compute_roof = peak > 0.0 && row.flops > 0.0 ? 100.0 * tflops / peak : 0.0;
    const bool use_compute = is_compute_roof_arm(row.arm) && row.flops > 0.0 && peak > 0.0;
    const double roof = use_compute ? compute_roof : dram_roof;
    std::printf("%-24s %-42s min=%9.4f ms median=%9.4f p95=%9.4f TFLOP/s=%9.3f GB/s=%9.3f roof=%7.3f%% tok/s=%10.3f vram=%9.3fMiB checksum=%.9g\n",
                row.arm.c_str(), row.shape.c_str(), row.min_ms, row.median_ms, row.p95_ms,
                tflops, gbs, roof, row.tokens_per_sec, row.vram_bytes / 1048576.0, row.checksum);
    if (csv != nullptr) {
        std::fprintf(csv, "%s,%s,%s,%s,%s,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%s\n",
                     o.backend.c_str(), o.tier.c_str(), o.device_tag.c_str(), row.arm.c_str(), row.shape.c_str(),
                     row.min_ms, row.median_ms, row.p95_ms, tflops, gbs, roof, row.tokens_per_sec,
                     row.vram_bytes / 1048576.0, row.checksum, dram_roof, compute_roof,
                     use_compute ? "compute" : (o.bandwidth > 0.0 ? "dram" : "uncalibrated"));
        std::fflush(csv);
    }
}

[[nodiscard]] Status measure(Device &device, Stream &stream, const Options &o, std::FILE *csv,
                             luisa::string arm, luisa::string shape, uint32_t replicas,
                             double flops, double bytes,
                             const std::function<Status(uint32_t)> &record,
                             const std::function<BufferView<float>(uint32_t)> &check_view,
                             double tokens = 0.0, uint64_t vram_bytes = 0u, Row *out_row = nullptr) {
    static_cast<void>(device);
    luisa::vector<double> samples;
    samples.reserve(o.iters);
    const uint64_t total = static_cast<uint64_t>(o.warmup) + o.iters;
    for (uint64_t iteration = 0u; iteration < total; ++iteration) {
        const auto replica = static_cast<uint32_t>(iteration % replicas);
        Clock clock;
        if (iteration >= o.warmup) { clock.tic(); }
        if (auto status = record(replica); !status.ok()) { return status; }
        stream << synchronize();
        if (iteration >= o.warmup) { samples.emplace_back(clock.toc()); }
    }
    std::sort(samples.begin(), samples.end());
    Row row;
    row.arm = std::move(arm);
    row.shape = std::move(shape);
    row.min_ms = samples.front();
    row.median_ms = samples[samples.size() / 2u];
    row.p95_ms = samples[std::min(samples.size() - 1u, static_cast<size_t>(std::ceil(0.95 * samples.size())) - 1u)];
    row.flops = flops;
    row.bytes = bytes;
    row.tokens_per_sec = tokens > 0.0 && row.median_ms > 0.0 ? tokens * 1000.0 / row.median_ms : 0.0;
    row.vram_bytes = vram_bytes;
    if (auto status = checksum(stream, check_view(static_cast<uint32_t>((total - 1u) % replicas)), row.checksum); !status.ok()) { return status; }
    emit_row(o, row, csv);
    if (out_row != nullptr) { *out_row = row; }
    return Status::success();
}

[[nodiscard]] uint32_t replica_count(uint64_t bytes_per_replica) noexcept {
    const auto needed = static_cast<uint64_t>((kReplicaTargetBytes + bytes_per_replica - 1u) / bytes_per_replica);
    return static_cast<uint32_t>(std::max<uint64_t>(1u, std::min<uint64_t>(kMaxReplicas, needed)));
}

[[nodiscard]] Status bench_gemm(Device &device, Stream &stream, const Options &o, std::FILE *csv) {
    TrainGemmExecutor executor;
    if (auto status = executor.create(device); !status.ok()) { return status; }
    constexpr uint32_t shapes[][3] = {{64u, 2560u, 2560u}, {64u, 9216u, 2560u},
                                      {256u, 9216u, 2560u}};
    for (const auto &s : shapes) {
        const uint32_t M = s[0], N = s[1], K = s[2];
        const size_t xn = static_cast<size_t>(M) * K, yn = static_cast<size_t>(M) * N, wn = static_cast<size_t>(N) * K;
        const uint64_t weight_bytes = wn * (o.precision == ComputePrecision::bf16 ? 2u : 4u);
        const uint64_t bytes = (xn + yn) * 4u + weight_bytes;
        const auto replicas = replica_count(bytes + std::max(xn, wn) * 4u);
        Ring<float> ring{device, stream, replicas};
        Ring<uint32_t> packed_ring{device, stream, replicas};
        auto x = ring.random(xn, 0x1000u + N, 0.04f);
        auto dy = ring.random(yn, 0x2000u + N, 0.04f);
        auto dx = ring.output(xn);
        auto dw = ring.output(wn);
        luisa::vector<BufferView<float>> wf;
        luisa::vector<BufferView<uint32_t>> wp;
        if (o.precision == ComputePrecision::bf16) { wp = packed_ring.packed_bf16(wn, K, N, 0x3000u + N); }
        else { wf = ring.random(wn, 0x3000u + N, 0.04f); }
        if (o.precision == ComputePrecision::bf16 && wp.empty()) { return invalid("failed to pack BF16 GEMM benchmark weights"); }
        char shape[128];
        std::snprintf(shape, sizeof(shape), "M%u_N%u_K%u_%s", M, N, K, o.precision == ComputePrecision::bf16 ? "bf16" : "fp32");
        const double flops = 2.0 * M * N * K;
        if (auto status = measure(device, stream, o, csv, "gemm-dgrad", shape, replicas, flops, bytes + xn * 4u,
            [&](uint32_t r) -> Status {
                ParamComputeView weights;
                weights.storage = o.precision == ComputePrecision::bf16 ? WeightStorage::bf16_packed : WeightStorage::f32_dense;
                if (o.precision == ComputePrecision::bf16) { weights.packed = wp[r]; }
                else { weights.f32 = wf[r]; }
                return executor.dgrad(stream, dy[r], weights, dx[r], M, N, K, false);
            }, [&](uint32_t r) { return dx[r]; }); !status.ok()) { return status; }
        if (auto status = measure(device, stream, o, csv, "gemm-wgrad", shape, replicas, flops, bytes + wn * 4u,
            [&](uint32_t r) -> Status {
                return executor.wgrad(stream, dy[r], x[r], dw[r], M, N, K, o.precision, false);
            }, [&](uint32_t r) { return dw[r]; }); !status.ok()) { return status; }
    }
    return Status::success();
}

[[nodiscard]] Status bench_attention(Device &device, Stream &stream, const Options &o, std::FILE *csv) {
    TrainAttnExecutor executor;
    if (auto status = executor.create(device); !status.ok()) { return status; }
    constexpr uint32_t qh = 16u, kvh = 4u, hd = 256u;
    luisa::vector<uint32_t> lengths{128u, 256u};
    if (o.seq_len != 128u && o.seq_len != 256u) { lengths.emplace_back(o.seq_len); }
    for (uint32_t S : lengths) {
        const size_t qn = static_cast<size_t>(S) * qh * hd, kn = static_cast<size_t>(S) * kvh * hd;
        const uint64_t bytes = (7ull * qn + 3ull * kn + 5ull * S * qh) * 4u;
        const auto replicas = replica_count(bytes);
        Ring<float> ring{device, stream, replicas};
        Ring<int32_t> ints{device, stream, replicas};
        auto q = ring.random(qn, 0x4100u + S, 0.2f);
        auto k = ring.random(kn, 0x4200u + S, 0.2f);
        auto v = ring.random(kn, 0x4300u + S, 0.2f);
        auto gate = ring.random(qn, 0x4400u + S, 0.2f);
        auto dout = ring.random(qn, 0x4500u + S, 0.2f);
        auto norm_out = ring.output(qn);
        auto o_raw = ring.output(qn);
        auto lse = ring.output(static_cast<size_t>(S) * qh);
        auto dor = ring.output(qn);
        auto dgate = ring.output(qn);
        auto row_d = ring.output(static_cast<size_t>(S) * qh);
        auto dq = ring.output(qn);
        auto dk = ring.output(kn);
        auto dv = ring.output(kn);
        auto docs = ints.constant(S, 0);
        for (uint32_t r = 0u; r < replicas; ++r) {
            if (auto status = executor.forward(stream, q[r], k[r], v[r], gate[r], docs[r],
                                                norm_out[r], o_raw[r], lse[r], S, qh, kvh, hd,
                                                1.0f / std::sqrt(static_cast<float>(hd)), 1u,
                                                o.precision); !status.ok()) { return status; }
        }
        stream << synchronize();
        const double flops = 8.0 * S * S * qh * hd;
        char shape[96];
        std::snprintf(shape, sizeof(shape), "S%u_qh%u_kvh%u_hd%u", S, qh, kvh, hd);
        if (auto status = measure(device, stream, o, csv, "attn-gated-bwd", shape, replicas, flops, bytes,
            [&](uint32_t r) -> Status {
                return executor.backward(stream, q[r], k[r], v[r], gate[r], dout[r], docs[r],
                                          o_raw[r], lse[r], dor[r], dgate[r], row_d[r], dq[r], dk[r], dv[r],
                                          S, qh, kvh, hd, 1.0f / std::sqrt(static_cast<float>(hd)), 1u,
                                          o.precision);
            }, [&](uint32_t r) { return dq[r]; }); !status.ok()) { return status; }
    }
    return Status::success();
}

[[nodiscard]] Status bench_gdn(Device &device, Stream &stream, const Options &o, std::FILE *csv) {
    luisa::qwen::train::TrainGdnExecutor gdn_executor;
    if (auto status = gdn_executor.create(device); !status.ok()) { return status; }
    auto conv_fwd = device.compile(kernels::make_gdn_conv1d_train_fwd_kernel());
    auto conv_dsrc = device.compile(kernels::make_gdn_conv1d_bwd_dsrc_kernel());
    auto conv_partial = device.compile(kernels::make_gdn_conv1d_bwd_dw_partial_kernel());
    auto conv_reduce = device.compile(kernels::make_gdn_conv1d_bwd_dw_reduce_kernel());
    auto gates_fwd = device.compile(kernels::make_gdn_gates_train_fwd_kernel());
    auto gates_dadb = device.compile(kernels::make_gdn_gates_bwd_da_db_kernel());
    auto gates_partial = device.compile(kernels::make_gdn_gates_bwd_dparam_partial_kernel());
    auto gates_reduce = device.compile(kernels::make_gdn_gates_bwd_dparam_reduce_kernel());
    auto qk_bwd = device.compile(kernels::make_gdn_qk_norm_bwd_kernel());
    auto norm_fwd = device.compile(kernels::make_gdn_gated_norm_train_fwd_kernel());
    auto norm_dx = device.compile(kernels::make_gdn_gated_norm_bwd_dx_dz_kernel());
    auto norm_partial = device.compile(kernels::make_gdn_gated_norm_bwd_dw_partial_kernel());
    auto norm_reduce = device.compile(kernels::make_gdn_gated_norm_bwd_dw_reduce_kernel());
    constexpr uint32_t vh = 32u, qkh = 16u, hd = 128u, conv_k = 4u;
    constexpr uint32_t qkn = qkh * hd, vn = vh * hd, qkv_n = 2u * qkn + vn;
    luisa::vector<uint32_t> lengths{128u, 256u};
    if (o.seq_len != 128u && o.seq_len != 256u) { lengths.emplace_back(o.seq_len); }
    for (uint32_t S : lengths) {
        char shape[96];
        std::snprintf(shape, sizeof(shape), "S%u_vh%u_qkh%u_hd%u", S, vh, qkh, hd);
        // Depthwise causal convolution + SiLU backward and deterministic dW reduction.
        {
            const size_t n = static_cast<size_t>(S) * qkv_n, wn = static_cast<size_t>(qkv_n) * conv_k;
            const uint32_t blocks = ceil_div(S, 16u);
            const uint64_t bytes = (4ull * n + 2ull * wn + static_cast<uint64_t>(blocks) * wn) * 4u;
            const auto replicas = replica_count(bytes);
            Ring<float> ring{device, stream, replicas};
            Ring<int32_t> ints{device, stream, replicas};
            auto src = ring.random(n, 0x5100u + S, 0.1f);
            auto weight = ring.random(wn, 0x5200u + S, 0.1f);
            auto dy = ring.random(n, 0x5300u + S, 0.1f);
            auto out = ring.output(n);
            auto u = ring.output(n);
            auto dsrc = ring.output(n);
            auto partial = ring.output(static_cast<size_t>(blocks) * wn);
            auto dw = ring.output(wn);
            auto docs = ints.constant(S, 0);
            for (uint32_t r = 0u; r < replicas; ++r) {
                if (auto s = launch(stream, n, 256u, [&](uint gx, uint gy) {
                        return conv_fwd(src[r], weight[r], docs[r], out[r], u[r], S, qkv_n, conv_k, 1u).dispatch(gx, gy);
                    }); !s.ok()) { return s; }
            }
            stream << synchronize();
            if (auto status = measure(device, stream, o, csv, "gdn-conv1d-bwd", shape, replicas, 0.0, bytes,
                [&](uint32_t r) -> Status {
                    if (auto s = launch(stream, n, 256u, [&](uint gx, uint gy) {
                            return conv_dsrc(weight[r], u[r], docs[r], dy[r], dsrc[r], S, qkv_n, conv_k, 1u).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    if (auto s = launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, [&](uint gx, uint gy) {
                            return conv_partial(src[r], u[r], docs[r], dy[r], partial[r], S, qkv_n, conv_k, blocks, 16u, 1u).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    return launch(stream, wn, 256u, [&](uint gx, uint gy) {
                        return conv_reduce(partial[r], dw[r], static_cast<uint32_t>(wn), blocks, 0u).dispatch(gx, gy);
                    });
                }, [&](uint32_t r) { return dsrc[r]; }); !status.ok()) { return status; }
        }
        // Gate backward (softplus threshold and A_log/dt reductions).
        {
            const size_t n = static_cast<size_t>(S) * vh;
            const uint32_t blocks = ceil_div(S, 16u);
            const uint64_t bytes = (10ull * n + 4ull * vh + 2ull * blocks * vh) * 4u;
            const auto replicas = replica_count(bytes);
            Ring<float> ring{device, stream, replicas};
            auto a = ring.random(n, 0x5400u + S, 1.0f);
            auto b = ring.random(n, 0x5500u + S, 1.0f);
            auto a_log = ring.constant(vh, -1.0f);
            auto dt = ring.random(vh, 0x5600u + S, 0.1f);
            auto dbeta = ring.random(n, 0x5700u + S, 0.1f);
            auto dg = ring.random(n, 0x5800u + S, 0.1f);
            auto beta = ring.output(n);
            auto g = ring.output(n);
            auto da = ring.output(n);
            auto db = ring.output(n);
            auto da_log = ring.output(vh);
            auto ddt = ring.output(vh);
            auto partial = ring.output(static_cast<size_t>(blocks) * 2u * vh);
            for (uint32_t r = 0u; r < replicas; ++r) {
                if (auto s = launch(stream, n, 256u, [&](uint gx, uint gy) {
                        return gates_fwd(a[r], b[r], a_log[r], dt[r], beta[r], g[r], S, vh, 20.0f).dispatch(gx, gy);
                    }); !s.ok()) { return s; }
            }
            stream << synchronize();
            if (auto status = measure(device, stream, o, csv, "gdn-gates-bwd", shape, replicas, 0.0, bytes,
                [&](uint32_t r) -> Status {
                    if (auto s = launch(stream, n, 256u, [&](uint gx, uint gy) {
                            return gates_dadb(a[r], b[r], a_log[r], dt[r], dbeta[r], dg[r], da[r], db[r], S, vh, 20.0f).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    if (auto s = launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, [&](uint gx, uint gy) {
                            return gates_partial(da[r], dg[r], g[r], partial[r], S, vh, blocks, 16u).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    return launch(stream, 2u * vh, 256u, [&](uint gx, uint gy) {
                        return gates_reduce(partial[r], da_log[r], ddt[r], vh, blocks, 0u).dispatch(gx, gy);
                    });
                }, [&](uint32_t r) { return da[r]; }); !status.ok()) { return status; }
        }
        // Q/K L2 normalization backward plus V pass-through.
        {
            const size_t cn = static_cast<size_t>(S) * qkv_n, qn = static_cast<size_t>(S) * qkn, vn_count = static_cast<size_t>(S) * vn;
            const uint64_t bytes = (2ull * cn + 2ull * qn + 2ull * vn_count) * 4u;
            const auto replicas = replica_count(bytes);
            Ring<float> ring{device, stream, replicas};
            auto conv = ring.random(cn, 0x5900u + S, 0.1f);
            auto dq = ring.random(qn, 0x5a00u + S, 0.1f);
            auto dk = ring.random(qn, 0x5b00u + S, 0.1f);
            auto dv = ring.random(vn_count, 0x5c00u + S, 0.1f);
            auto dconv = ring.output(cn);
            if (auto status = measure(device, stream, o, csv, "gdn-qk-norm-bwd", shape, replicas, 0.0, bytes,
                [&](uint32_t r) -> Status {
                    return launch(stream, static_cast<uint64_t>(S) * qkh * 128u, 128u, [&](uint gx, uint gy) {
                        return qk_bwd(conv[r], dq[r], dk[r], dv[r], dconv[r], S, qkh, hd, vn,
                                      1e-6f, 1.0f / std::sqrt(static_cast<float>(hd)), 1u).dispatch(gx, gy);
                    });
                }, [&](uint32_t r) { return dconv[r]; }); !status.ok()) { return status; }
        }
        // Full delta-rule recurrence backward and tiled-head dQ/dK reduction.
        {
            const size_t qn = static_cast<size_t>(S) * qkn, vn_count = static_cast<size_t>(S) * vn;
            const size_t sn = static_cast<size_t>(vh) * hd * hd;
            const uint32_t chunks = ceil_div(S, kernels::kGdnChunkSize);
            const size_t gate_n = static_cast<size_t>(S) * vh;
            const uint64_t bytes = (4ull * qn + 6ull * vn_count + 6ull * gate_n + 3ull * chunks * sn + 2ull * sn) * 4u;
            const auto replicas = replica_count(bytes);
            Ring<float> ring{device, stream, replicas};
            Ring<int32_t> ints{device, stream, replicas};
            auto q = ring.random(qn, 0x5d00u + S, 0.05f);
            auto k = ring.random(qn, 0x5e00u + S, 0.05f);
            auto v = ring.random(vn_count, 0x5f00u + S, 0.05f);
            auto beta = ring.constant(gate_n, 0.5f);
            auto g = ring.constant(gate_n, -0.05f);
            auto initial = ring.constant(sn, 0.0f);
            auto dout = ring.random(vn_count, 0x6000u + S, 0.05f);
            auto docs = ints.constant(S, 0);
            auto chunk_states = ring.output(static_cast<size_t>(chunks) * sn);
            auto rec_out = ring.output(vn_count);
            auto final_state = ring.output(sn);
            auto scratch_dec = ring.output(static_cast<size_t>(vh) * kernels::kGdnChunkSize * hd * hd);
            auto scratch_ds = ring.output(sn);
            auto dq_vh = ring.output(vn_count);
            auto dk_vh = ring.output(vn_count);
            auto dv = ring.output(vn_count);
            auto dbeta = ring.output(gate_n);
            auto dg = ring.output(gate_n);
            auto di = ring.output(sn);
            auto dq = ring.output(qn);
            auto dk = ring.output(qn);
            for (uint32_t r = 0u; r < replicas; ++r) {
                if (auto s = gdn_executor.forward(stream, q[r], k[r], v[r], beta[r], g[r], initial[r],
                                                  docs[r], chunk_states[r], rec_out[r], final_state[r],
                                                  S, vh, qkh, hd, 1u); !s.ok()) { return s; }
            }
            stream << synchronize();
            if (auto status = measure(device, stream, o, csv, "gdn-recurrent-bwd", shape, replicas, 0.0, bytes,
                [&](uint32_t r) -> Status {
                    return gdn_executor.backward(stream, q[r], k[r], v[r], beta[r], g[r], docs[r],
                        dout[r], chunk_states[r], scratch_dec[r], scratch_ds[r], dq_vh[r], dk_vh[r],
                        dv[r], dbeta[r], dg[r], di[r], dq[r], dk[r], S, vh, qkh, hd, 1u);
                }, [&](uint32_t r) { return dv[r]; }); !status.ok()) { return status; }
        }
        // Per-head RMSNorm before SiLU(z), including deterministic dGamma.
        {
            const size_t n = static_cast<size_t>(S) * vn, rows = static_cast<size_t>(S) * vh;
            const uint32_t blocks = ceil_div(static_cast<uint32_t>(rows), 16u);
            const uint64_t bytes = (6ull * n + 2ull * hd + static_cast<uint64_t>(blocks) * hd) * 4u;
            const auto replicas = replica_count(bytes);
            Ring<float> ring{device, stream, replicas};
            auto rec = ring.random(n, 0x6100u + S, 0.1f);
            auto z = ring.random(n, 0x6200u + S, 0.1f);
            auto weight = ring.constant(hd, 1.0f);
            auto dy = ring.random(n, 0x6300u + S, 0.1f);
            auto out = ring.output(n);
            auto rstd = ring.output(rows);
            auto dout = ring.output(n);
            auto dz = ring.output(n);
            auto partial = ring.output(static_cast<size_t>(blocks) * hd);
            auto dw = ring.output(hd);
            for (uint32_t r = 0u; r < replicas; ++r) {
                if (auto s = launch(stream, rows * 256u, 256u, [&](uint gx, uint gy) {
                        return norm_fwd(rec[r], z[r], weight[r], out[r], rstd[r], static_cast<uint32_t>(rows), hd, 1e-6f).dispatch(gx, gy);
                    }); !s.ok()) { return s; }
            }
            stream << synchronize();
            if (auto status = measure(device, stream, o, csv, "gdn-gated-norm-bwd", shape, replicas, 0.0, bytes,
                [&](uint32_t r) -> Status {
                    if (auto s = launch(stream, rows * 256u, 256u, [&](uint gx, uint gy) {
                            return norm_dx(rec[r], z[r], weight[r], dy[r], dout[r], dz[r], rstd[r], static_cast<uint32_t>(rows), hd, 1e-6f).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    if (auto s = launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, [&](uint gx, uint gy) {
                            return norm_partial(rec[r], z[r], dy[r], rstd[r], partial[r], static_cast<uint32_t>(rows), hd, blocks, 16u).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    return launch(stream, hd, 256u, [&](uint gx, uint gy) {
                        return norm_reduce(partial[r], dw[r], hd, blocks, 0u).dispatch(gx, gy);
                    });
                }, [&](uint32_t r) { return dout[r]; }); !status.ok()) { return status; }
        }
    }
    return Status::success();
}

[[nodiscard]] Status bench_elementwise(Device &device, Stream &stream, const Options &o, std::FILE *csv) {
    constexpr uint32_t M = 256u, H = 2560u, F = 9216u;
    auto rms_fwd = device.compile(kernels::make_rmsnorm_train_fwd_kernel());
    auto rms_dx = device.compile(kernels::make_rmsnorm_dx_bwd_kernel(false));
    auto rms_partial = device.compile(kernels::make_rmsnorm_dw_partial_kernel());
    auto rms_reduce = device.compile(kernels::make_rmsnorm_dw_reduce_kernel());
    auto swiglu = device.compile(kernels::make_swiglu_split_bwd_kernel());
    auto rope = device.compile(kernels::make_rope_partial_bwd_kernel());
    auto embed_init = device.compile(kernels::make_embed_init_pairs_kernel());
    auto embed_hist = device.compile(kernels::make_embed_radix_histogram_kernel());
    auto embed_scan = device.compile(kernels::make_embed_radix_scan_kernel());
    auto embed_scatter = device.compile(kernels::make_embed_radix_scatter_kernel());
    auto embed_segments = device.compile(kernels::make_embed_find_segments_kernel());
            auto embed_add = device.compile(kernels::make_embed_segmented_scatter_add_kernel());
        auto embed_single = device.compile(kernels::make_embed_sort_and_segments_single_block_kernel());
    {
        const size_t n = static_cast<size_t>(M) * H;
        const uint32_t blocks = ceil_div(M, 16u);
        const uint64_t bytes = (5ull * n + 2ull * H + static_cast<uint64_t>(blocks) * H) * 4u;
        const auto replicas = replica_count(bytes);
        Ring<float> ring{device, stream, replicas};
        auto x = ring.random(n, 0x7100u, 0.1f);
        auto w = ring.constant(H, 1.0f);
        auto dy = ring.random(n, 0x7200u, 0.1f);
        auto y = ring.output(n);
        auto rstd = ring.output(M);
        auto dsum = ring.constant(1u, 0.0f);
        auto dx = ring.output(n);
        auto partial = ring.output(static_cast<size_t>(blocks) * H);
        auto dw = ring.output(H);
        for (uint32_t r = 0u; r < replicas; ++r) {
            if (auto s = launch(stream, static_cast<uint64_t>(M) * 256u, 256u, [&](uint gx, uint gy) {
                    return rms_fwd(x[r], w[r], y[r], rstd[r], M, H, 1e-6f).dispatch(gx, gy);
                }); !s.ok()) { return s; }
        }
        stream << synchronize();
        if (auto status = measure(device, stream, o, csv, "rmsnorm-bwd", "M256_H2560", replicas, 0.0, bytes,
            [&](uint32_t r) -> Status {
                if (auto s = launch(stream, static_cast<uint64_t>(M) * 256u, 256u, [&](uint gx, uint gy) {
                        return rms_dx(x[r], w[r], dy[r], dsum[r], dx[r], rstd[r], M, H, 1e-6f).dispatch(gx, gy);
                    }); !s.ok()) { return s; }
                if (auto s = launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, [&](uint gx, uint gy) {
                        return rms_partial(x[r], dy[r], rstd[r], partial[r], M, H, blocks, 16u).dispatch(gx, gy);
                    }); !s.ok()) { return s; }
                return launch(stream, H, 256u, [&](uint gx, uint gy) {
                    return rms_reduce(partial[r], dw[r], H, blocks, 0u).dispatch(gx, gy);
                });
            }, [&](uint32_t r) { return dx[r]; }); !status.ok()) { return status; }
    }
    {
        const size_t n = static_cast<size_t>(M) * F;
        const uint64_t bytes = 5ull * n * 4u;
        const auto replicas = replica_count(bytes);
        Ring<float> ring{device, stream, replicas};
        auto gate = ring.random(n, 0x7300u, 0.2f);
        auto up = ring.random(n, 0x7400u, 0.2f);
        auto dy = ring.random(n, 0x7500u, 0.2f);
        auto dgate = ring.output(n);
        auto dup = ring.output(n);
        if (auto status = measure(device, stream, o, csv, "swiglu-bwd", "M256_F9216", replicas, 0.0, bytes,
            [&](uint32_t r) -> Status {
                return launch(stream, n, 256u, [&](uint gx, uint gy) {
                    return swiglu(gate[r], up[r], dy[r], dgate[r], dup[r], static_cast<uint32_t>(n)).dispatch(gx, gy);
                });
            }, [&](uint32_t r) { return dgate[r]; }); !status.ok()) { return status; }
    }
    {
        constexpr uint32_t heads = 16u, hd = H / heads, rope_dims = 64u;
        const size_t n = static_cast<size_t>(M) * H;
        const uint64_t bytes = 2ull * n * 4u + M * 4u;
        const auto replicas = replica_count(bytes);
        Ring<float> ring{device, stream, replicas};
        Ring<int32_t> ints{device, stream, replicas};
        auto dy = ring.random(n, 0x7600u, 0.2f);
        auto dx = ring.output(n);
        auto pos = ints.positions(M, 97u);
        if (auto status = measure(device, stream, o, csv, "rope-bwd", "M256_H2560_heads16_rope64", replicas, 0.0, bytes,
            [&](uint32_t r) -> Status {
                return launch(stream, n, 256u, [&](uint gx, uint gy) {
                    return rope(dy[r], pos[r], dx[r], M, heads, hd, rope_dims, 1e7f).dispatch(gx, gy);
                });
            }, [&](uint32_t r) { return dx[r]; }); !status.ok()) { return status; }
    }
    {
        constexpr uint32_t V = 16384u;
        const bool fused_opt = query_runtime_switches().fused_opt && M <= 4096u;
        const size_t dout_n = static_cast<size_t>(M) * H, table_n = static_cast<size_t>(V) * H;
        constexpr uint32_t blocks = ceil_div(M, 256u);
        const uint64_t bytes = (dout_n + table_n) * 4u + 20ull * M * 4u;
        const auto replicas = replica_count(bytes);
        Ring<float> floats{device, stream, replicas};
        Ring<int32_t> ints{device, stream, replicas};
        Ring<uint32_t> uints{device, stream, replicas};
        auto ids = ints.random_int(M, 0x7700u, V);
        auto dout = floats.random(dout_n, 0x7800u, 0.1f);
        auto dw = floats.output(table_n);
        auto keys0 = uints.output(M), keys1 = uints.output(M);
        auto vals0 = uints.output(M), vals1 = uints.output(M);
        auto hist = uints.output(static_cast<size_t>(blocks) * 16u);
        auto prefix = uints.output(static_cast<size_t>(blocks) * 16u);
        auto seg_start = uints.output(M), seg_end = uints.output(M);
        auto seg_token = uints.output(M), seg_id = uints.output(M), num_seg = uints.output(1u);
        if (auto status = measure(device, stream, o, csv, "embed-bwd", "M256_H2560_V16384", replicas, 0.0, bytes,
            [&](uint32_t r) -> Status {
                if (fused_opt) {
                    if (auto s = launch(stream, 256u, 256u, [&](uint gx, uint gy) {
                            return embed_single(ids[r], keys0[r], vals0[r], seg_start[r], seg_end[r],
                                                seg_token[r], seg_id[r], num_seg[r], M).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    return launch(stream, dout_n, 256u, [&](uint gx, uint gy) {
                        return embed_add(vals0[r], seg_start[r], seg_end[r], seg_token[r], num_seg[r], dout[r], dw[r],
                                         M, H, 0u, V, 0u).dispatch(gx, gy);
                    });
                }
                if (auto s = launch(stream, M, 256u, [&](uint gx, uint gy) {
                        return embed_init(ids[r], keys0[r], vals0[r], M).dispatch(gx, gy);
                    }); !s.ok()) { return s; }
                for (uint32_t pass = 0u; pass < 8u; ++pass) {
                    const uint32_t shift = pass * 4u;
                    if (auto s = launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, [&](uint gx, uint gy) {
                            return embed_hist((pass & 1u) == 0u ? keys0[r] : keys1[r], hist[r], M, blocks, shift).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    if (auto s = launch(stream, 256u, 256u, [&](uint gx, uint gy) {
                            return embed_scan(hist[r], prefix[r], blocks).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    if (auto s = launch(stream, M, 256u, [&](uint gx, uint gy) {
                            if ((pass & 1u) == 0u) {
                                return embed_scatter(keys0[r], vals0[r], prefix[r], keys1[r], vals1[r], M, blocks, shift).dispatch(gx, gy);
                            }
                            return embed_scatter(keys1[r], vals1[r], prefix[r], keys0[r], vals0[r], M, blocks, shift).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                }
                if (auto s = launch(stream, 256u, 256u, [&](uint gx, uint gy) {
                        return embed_segments(keys0[r], seg_start[r], seg_end[r], seg_token[r], seg_id[r], num_seg[r], M).dispatch(gx, gy);
                    }); !s.ok()) { return s; }
                return launch(stream, dout_n, 256u, [&](uint gx, uint gy) {
                    return embed_add(vals0[r], seg_start[r], seg_end[r], seg_token[r], num_seg[r], dout[r], dw[r],
                                     M, H, 0u, V, 0u).dispatch(gx, gy);
                });
            }, [&](uint32_t r) { return dw[r]; }); !status.ok()) { return status; }
    }
    return Status::success();
}

[[nodiscard]] Status bench_loss(Device &device, Stream &stream, const Options &o, std::FILE *csv) {
    constexpr uint32_t M = 64u, H = 2560u, V = 16384u;
    const size_t hn = static_cast<size_t>(M) * H, wn = static_cast<size_t>(V) * H;
    const uint64_t weight_bytes = wn * (o.precision == ComputePrecision::bf16 ? 2u : 4u);
    const uint64_t bytes = 2ull * hn * 4u + weight_bytes + wn * 4u;
    const auto replicas = replica_count(bytes);
    Ring<float> ring{device, stream, replicas};
    Ring<int32_t> ints{device, stream, replicas};
    Ring<uint32_t> packed{device, stream, replicas};
    auto hidden = ring.random(hn, 0x8100u, 0.05f);
    auto targets = ints.random_int(M, 0x8200u, V);
    auto d_hidden = ring.output(hn);
    auto dw = ring.output(wn);
    auto loss_value = ring.output(1u);
    luisa::vector<BufferView<float>> wf;
    luisa::vector<BufferView<uint32_t>> wp;
    if (o.precision == ComputePrecision::bf16) { wp = packed.packed_bf16(wn, H, V, 0x8300u); }
    else { wf = ring.random(wn, 0x8300u, 0.02f); }
    if (o.precision == ComputePrecision::bf16 && wp.empty()) { return invalid("failed to pack BF16 LM-head weights"); }
    TrainGemmExecutor executor;
    if (auto status = executor.create(device); !status.ok()) { return status; }
    CrossEntropyLoss ce;
    if (auto status = ce.create(device); !status.ok()) { return status; }
    ce.set_gemm_hooks(executor.make_lm_head_hooks(o.precision));
    char shape[96];
    std::snprintf(shape, sizeof(shape), "M%u_H%u_V%u_%s", M, H, V, o.precision == ComputePrecision::bf16 ? "bf16" : "fp32");
    return measure(device, stream, o, csv, "loss-ce-lm-head-bwd", shape, replicas, 6.0 * M * H * V, bytes,
        [&](uint32_t r) -> Status {
            ParamComputeView compute;
            compute.storage = o.precision == ComputePrecision::bf16 ? WeightStorage::bf16_packed : WeightStorage::f32_dense;
            if (o.precision == ComputePrecision::bf16) { compute.packed = wp[r]; }
            else { compute.f32 = wf[r]; }
            LmHeadShard shard{compute, dw[r], 0u, V, true};
            return ce.compute_chunked_lm_head(stream, hidden[r], luisa::span<const LmHeadShard>{&shard, 1u}, targets[r],
                                              M, H, V, M, -100, 0.05f, loss_value[r], d_hidden[r], false, 1.0f, true);
        }, [&](uint32_t r) { return d_hidden[r]; });
}

[[nodiscard]] Status bench_optimizer(Device &device, Stream &stream, const Options &o, std::FILE *csv) {
    constexpr uint32_t N = 16u * 1024u * 1024u;
    constexpr uint32_t grad_blocks = ceil_div(N, 4096u);
    const bool fused = query_runtime_switches().fused_opt;
    auto norm_partial = device.compile(kernels::make_grad_norm_sq_partial_kernel());
    auto norm_final = device.compile(kernels::make_grad_norm_finalize_kernel());
    auto norm_partial4 = device.compile(kernels::make_grad_norm_sq_partial_vec4_kernel());
    auto norm_final_dev = device.compile(kernels::make_grad_norm_finalize_dev_kernel());
    auto adamw = device.compile(kernels::make_adamw_step_kernel(false, false, false));
    auto adamw8 = device.compile(kernels::make_adamw_8bit_step_kernel(false, false, false));
    auto sgd = device.compile(kernels::make_sgd_step_kernel(true, false, false, false, false));
    auto adamw4 = device.compile(kernels::make_adamw_step_vec4_kernel(false, false, false, true));
    auto adamw8_4 = device.compile(kernels::make_adamw_8bit_step_vec4_kernel(false, false, false, true));
    auto sgd4 = device.compile(kernels::make_sgd_step_vec4_kernel(true, false, false, false, false, true));
    auto make_steps = [&](Ring<float> &ring, float max_norm) {
        auto views = ring.output(8u);
        const std::array<float, 8u> values{1e-3f, 0.1f, 0.001f, 1.0f, max_norm, 1.0f, 0.0f, 0.0f};
        for (auto view : views) { stream << view.copy_from(luisa::span<const float>{values.data(), values.size()}); }
        stream << synchronize();
        return views;
    };
    {
        const auto replicas = replica_count(static_cast<uint64_t>(N) * 4u);
        Ring<float> ring{device, stream, replicas};
        auto grad = ring.random(N, 0x9100u, 0.01f);
        auto partial = ring.output(grad_blocks);
        auto stats = ring.output(2u);
        auto steps = make_steps(ring, 1.0f);
        if (auto status = measure(device, stream, o, csv, "grad-norm", fused ? "16M_params_64MiB_slab" : "16M_params_64MiB_scalar", replicas, 0.0, static_cast<double>(N) * 4u,
            [&](uint32_t r) -> Status {
                if (fused) {
                    if (auto s = launch(stream, static_cast<uint64_t>(grad_blocks) * 256u, 256u, [&](uint gx, uint gy) {
                            return norm_partial(grad[r], partial[r], N, 0u, 4096u).dispatch(gx, gy);
                        }); !s.ok()) { return s; }
                    return launch(stream, 256u, 256u, [&](uint gx, uint gy) {
                        return norm_final_dev(partial[r], stats[r], steps[r], grad_blocks).dispatch(gx, gy);
                    });
                }
                if (auto s = launch(stream, static_cast<uint64_t>(grad_blocks) * 256u, 256u, [&](uint gx, uint gy) {
                        return norm_partial(grad[r], partial[r], N, 0u, 4096u).dispatch(gx, gy);
                    }); !s.ok()) { return s; }
                return launch(stream, 256u, 256u, [&](uint gx, uint gy) {
                    return norm_final(partial[r], stats[r], grad_blocks, 1.0f).dispatch(gx, gy);
                });
            }, [&](uint32_t r) { return stats[r]; }); !status.ok()) { return status; }
    }
    {
        const auto replicas = replica_count(static_cast<uint64_t>(N) * 28u);
        Ring<float> ring{device, stream, replicas};
        Ring<uint32_t> uints{device, stream, replicas};
        auto master = ring.random(N, 0x9200u, 0.1f);
        auto grad = ring.random(N, 0x9300u, 0.01f);
        auto m1 = ring.constant(N, 0.0f);
        auto m2 = ring.constant(N, 0.0f);
        auto stats = ring.constant(2u, 1.0f);
        auto dummy_f = ring.output(4u);
        auto dummy_u = uints.constant(2u, 0u);
        auto steps = make_steps(ring, 1.0f);
        if (auto status = measure(device, stream, o, csv, "adamw", fused ? "16M_params_inplace_vec4" : "16M_params_inplace_scalar", replicas, 0.0, static_cast<double>(N) * 28u,
            [&](uint32_t r) -> Status {
                if (fused) {
                    return launch(stream, N / 4u, 256u, [&](uint gx, uint gy) {
                        return adamw4(master[r].as<float4>(), m1[r].as<float4>(), m2[r].as<float4>(),
                                      grad[r].as<float4>(), stats[r], steps[r], dummy_f[r].as<float4>(),
                                      dummy_u[r].as<uint2>(), N / 4u, 0.9f, 0.999f,
                                      1e-8f, 0.01f, 0.0f, 0.0f, 0.0f).dispatch(gx, gy);
                    });
                }
                return launch(stream, N / 2u, 256u, [&](uint gx, uint gy) {
                    return adamw(master[r], m1[r], m2[r], grad[r], stats[r], dummy_f[r], dummy_u[r], N,
                                 1e-3f, 0.9f, 0.999f, 0.1f, 0.001f, 1e-8f, 0.01f).dispatch(gx, gy);
                });
            }, [&](uint32_t r) { return master[r]; }); !status.ok()) { return status; }
    }
    {
        const auto replicas = replica_count(static_cast<uint64_t>(N) * 16u);
        Ring<float> ring{device, stream, replicas};
        Ring<uint32_t> uints{device, stream, replicas};
        auto master = ring.random(N, 0x9400u, 0.1f);
        auto grad = ring.random(N, 0x9500u, 0.01f);
        auto m1 = uints.constant(N / 4u, 0u);
        auto m2 = uints.constant(N / 4u, 0u);
        auto scale1 = ring.constant(N / 256u, 0.0f);
        auto scale2 = ring.constant(N / 256u, 0.0f);
        auto stats = ring.constant(2u, 1.0f);
        auto dummy_f = ring.output(4u);
        auto dummy_u = uints.constant(2u, 0u);
        auto steps = make_steps(ring, 1.0f);
        if (auto status = measure(device, stream, o, csv, "adamw-8bit", fused ? "16M_params_inplace_vec4" : "16M_params_inplace_scalar", replicas, 0.0, static_cast<double>(N) * 16u,
            [&](uint32_t r) -> Status {
                if (fused) {
                    return launch(stream, static_cast<uint64_t>(N / 256u) * 64u, 64u, [&](uint gx, uint gy) {
                        return adamw8_4(master[r].as<float4>(), m1[r], m2[r], scale1[r], scale2[r],
                                        grad[r].as<float4>(), stats[r], steps[r], dummy_f[r].as<float4>(),
                                        dummy_u[r].as<uint2>(), N / 256u, 0.9f, 0.999f,
                                        1e-8f, 0.01f, 0.0f, 0.0f, 0.0f).dispatch(gx, gy);
                    });
                }
                return launch(stream, N, 256u, [&](uint gx, uint gy) {
                    return adamw8(master[r], m1[r], m2[r], scale1[r], scale2[r], grad[r], stats[r], dummy_f[r], dummy_u[r], N,
                                  1e-3f, 0.9f, 0.999f, 0.1f, 0.001f, 1e-8f, 0.01f).dispatch(gx, gy);
                });
            }, [&](uint32_t r) { return master[r]; }); !status.ok()) { return status; }
    }
    {
        const auto replicas = replica_count(static_cast<uint64_t>(N) * 20u);
        Ring<float> ring{device, stream, replicas};
        Ring<uint32_t> uints{device, stream, replicas};
        auto master = ring.random(N, 0x9600u, 0.1f);
        auto grad = ring.random(N, 0x9700u, 0.01f);
        auto momentum = ring.constant(N, 0.0f);
        auto stats = ring.constant(2u, 1.0f);
        auto dummy_f = ring.output(4u);
        auto dummy_u = uints.constant(2u, 0u);
        auto steps = make_steps(ring, 1.0f);
        if (auto status = measure(device, stream, o, csv, "sgd", fused ? "16M_params_inplace_vec4" : "16M_params_inplace_scalar", replicas, 0.0, static_cast<double>(N) * 20u,
            [&](uint32_t r) -> Status {
                if (fused) {
                    return launch(stream, N / 4u, 256u, [&](uint gx, uint gy) {
                        return sgd4(master[r].as<float4>(), momentum[r].as<float4>(), grad[r].as<float4>(),
                                    stats[r], steps[r], dummy_f[r].as<float4>(), dummy_u[r].as<uint2>(),
                                    N / 4u, 0.0f, 0.9f, 0.01f, 0u).dispatch(gx, gy);
                    });
                }
                return launch(stream, N / 2u, 256u, [&](uint gx, uint gy) {
                    return sgd(master[r], momentum[r], grad[r], stats[r], dummy_f[r], dummy_u[r], N,
                               1e-3f, 0.9f, 0.01f, 1u).dispatch(gx, gy);
                });
            }, [&](uint32_t r) { return master[r]; }); !status.ok()) { return status; }
    }
    return Status::success();
}

[[nodiscard]] Qwen35Geometry step_geometry() {
    Qwen35Geometry g;
    g.hidden = 256u;
    g.layers = 2u;
    g.ffn = 512u;
    g.vocab = 1024u;
    g.q_heads = 8u;
    g.kv_heads = 2u;
    g.head_dim = 32u;
    g.rope_dims = 16u;
    g.gdn_qk_heads = 4u;
    g.gdn_v_heads = 8u;
    g.gdn_head_dim = 32u;
    g.conv_kernel = 4u;
    g.full_attention_interval = 2u;
    g.q_proj_n = 2u * g.q_heads * g.head_dim;
    g.kv_proj_n = g.kv_heads * g.head_dim;
    g.o_proj_k = g.q_heads * g.head_dim;
    g.gdn_qkv_n = (2u * g.gdn_qk_heads + g.gdn_v_heads) * g.gdn_head_dim;
    g.gdn_z_n = g.gdn_v_heads * g.gdn_head_dim;
    g.gdn_gate_n = g.gdn_v_heads;
    g.gdn_out_k = g.gdn_v_heads * g.gdn_head_dim;
    g.context_length = 8192u;
    return g;
}

[[nodiscard]] Qwen35Geometry step_geometry_4b_slice(uint32_t vocab_override) {
    Qwen35Geometry g;
    g.hidden = 2560u;
    g.layers = 4u;
    g.ffn = 9216u;
    g.vocab = vocab_override != 0u ? vocab_override : 62080u;
    g.q_heads = 16u;
    g.kv_heads = 4u;
    g.head_dim = 256u;
    g.rope_dims = 64u;
    g.gdn_qk_heads = 16u;
    g.gdn_v_heads = 32u;
    g.gdn_head_dim = 128u;
    g.conv_kernel = 4u;
    g.full_attention_interval = 4u;
    g.q_proj_n = 2u * g.q_heads * g.head_dim;
    g.kv_proj_n = g.kv_heads * g.head_dim;
    g.o_proj_k = g.q_heads * g.head_dim;
    g.gdn_qkv_n = (2u * g.gdn_qk_heads + g.gdn_v_heads) * g.gdn_head_dim;
    g.gdn_z_n = g.gdn_v_heads * g.gdn_head_dim;
    g.gdn_gate_n = g.gdn_v_heads;
    g.gdn_out_k = g.gdn_v_heads * g.gdn_head_dim;
    g.context_length = 8192u;
    return g;
}

[[nodiscard]] Status make_step_weights(Device &device, Stream &stream, const Qwen35Geometry &geometry,
                                       ComputePrecision precision, QwenDeviceWeights &weights) {
    auto inventory = build_parameter_inventory(geometry);
    if (!inventory.ok()) { return std::move(inventory.status); }
    luisa::vector<QwenDeviceTensor> tensors;
    uint64_t state = 0x123456789abcdefull;
    for (const auto &entry : *inventory.value) {
        luisa::vector<float> values(static_cast<size_t>(entry.element_count));
        const auto input_dim = entry.dims.empty() ? 1u : entry.dims.front();
        const float bound = entry.dims.size() == 2u ? std::max(0.025f, 0.35f / std::sqrt(static_cast<float>(input_dim))) : 0.08f;
        for (auto &v : values) { v = random_float(state, bound); }
        if (!entry.apply_weight_decay && entry.role != QwenTensorRole::gdn_a &&
            entry.role != QwenTensorRole::gdn_dt_bias && entry.role != QwenTensorRole::gdn_conv1d) {
            for (auto &v : values) { v = 1.0f + 0.1f * v; }
        }
        if (entry.role == QwenTensorRole::gdn_a) {
            for (auto &v : values) { v = -std::exp(-1.0f + v); }
        }
        QwenDeviceTensor tensor;
        tensor.role = entry.role;
        tensor.layer = entry.layer;
        tensor.name = entry.name;
        tensor.dims = entry.dims;
        tensor.element_count = entry.element_count;
        if (precision == ComputePrecision::bf16 && entry.apply_weight_decay) {
            tensor.storage = WeightStorage::bf16_packed;
            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            if (auto status = qwen::dsl::host_pack_matrix(qwen::dsl::QwenWeightFormat::bf16, values,
                                                          entry.dims[0], entry.dims[1], 0u, words, scales);
                !status.ok()) { return status; }
            tensor.packed = device.create_buffer<uint32_t>(words.size());
            copy_from_chunked(stream, tensor.packed.view(), luisa::span<const uint32_t>{words});
        } else {
            tensor.storage = WeightStorage::f32_dense;
            tensor.f32 = device.create_buffer<float>(values.size());
            copy_from_chunked(stream, tensor.f32.view(), luisa::span<const float>{values});
        }
        tensors.emplace_back(std::move(tensor));
    }
    weights = QwenDeviceWeights::from_device_tensors(std::move(tensors));
    return Status::success();
}

[[nodiscard]] Status bench_step(Device &device, Stream &stream, const Options &o, std::FILE *csv) {
    const bool is_4b_slice = o.model_tier == "4b-slice";
    auto geometry = is_4b_slice ? step_geometry_4b_slice(o.vocab) : step_geometry();
    if (!is_4b_slice && o.vocab != 0u) { geometry.vocab = o.vocab; }
    QwenDeviceWeights weights;
    if (auto status = make_step_weights(device, stream, geometry, o.precision, weights); !status.ok()) { return status; }
    TrainingConfig cfg;
    cfg.precision.compute = o.precision;
    cfg.optimizer_kind = is_4b_slice && !o.optimizer_explicit ? OptimizerKind::adamw_8bit : o.optimizer;
    cfg.micro_batch_size = o.batch_size;
    cfg.seq_len = o.seq_len;
    cfg.accum_steps = 1u;
    cfg.grad_checkpointing = o.grad_ckpt_explicit ? o.grad_ckpt : is_4b_slice;
    cfg.flush_layers = is_4b_slice ? 4u : 0u;
    // Trainer chooses the LM-head chunk from the 64 MiB scratch target,
    // clamped to [16,128] rows and rounded down to a multiple of 16.
    cfg.grad_clip = 1.0f;
    cfg.adamw.lr = 1e-4f;
    cfg.scheduler.kind = SchedulerKind::constant;
    cfg.scheduler.warmup_steps = 0u;
    cfg.scheduler.total_steps = static_cast<uint64_t>(o.warmup) + o.iters + 1u;
    cfg.scheduler.min_lr_ratio = 1.0;
    cfg.max_steps = cfg.scheduler.total_steps;
    cfg.log_interval = 0u;
    cfg.save_interval = 0u;
    auto created = Trainer::create(device, stream, geometry, weights, cfg);
    if (!created.ok()) { return std::move(created.status); }
    auto &trainer = **created.value;
    TokenBatch batch;
    batch.batch_size = o.batch_size;
    batch.seq_len = o.seq_len;
    const size_t count = static_cast<size_t>(o.batch_size) * o.seq_len;
    batch.input_ids.resize(count);
    batch.labels.resize(count);
    batch.position_ids.resize(count);
    batch.doc_ids.resize(count);
    uint64_t rng = 0x51f15eed1234abcdull;
    for (uint32_t b = 0u; b < o.batch_size; ++b) {
        for (uint32_t s = 0u; s < o.seq_len; ++s) {
            const size_t i = static_cast<size_t>(b) * o.seq_len + s;
            batch.input_ids[i] = static_cast<int32_t>(splitmix64(rng) % geometry.vocab);
            batch.labels[i] = (i % 29u) == 0u ? -100 : static_cast<int32_t>(splitmix64(rng) % geometry.vocab);
            batch.position_ids[i] = static_cast<int32_t>(s);
            batch.doc_ids[i] = static_cast<int32_t>(b);
        }
    }
    TrainProgress progress{};
    // One untimed setup step obtains the exact steady-state VRAM model before
    // the configured warmup/timing loop; all later steps use identical shapes.
    if (auto status = trainer.train_step(batch, &progress); !status.ok()) { return status; }
    uint64_t active = 0u;
    for (const auto &entry : trainer.parameters().entries()) {
        if (entry.dims.size() == 2u && entry.role != QwenTensorRole::gdn_conv1d) { active += entry.element_count; }
    }
    const double tokens = static_cast<double>(o.batch_size) * o.seq_len;
    double flops = (cfg.grad_checkpointing ? 8.0 : 6.0) * active * tokens;
    for (uint32_t layer = 0u; layer < geometry.layers; ++layer) {
        if (is_full_attention_layer(geometry, layer)) {
            flops += 6.0 * o.batch_size * o.seq_len * o.seq_len * geometry.q_heads * geometry.head_dim;
        } else {
            flops += 6.0 * tokens * geometry.gdn_v_heads * geometry.gdn_head_dim * geometry.gdn_head_dim;
        }
    }
    char shape[256];
    std::snprintf(shape, sizeof(shape), "S%u_B%u_%s_%s_ckpt%u_%s_L%u_H%u_F%u_V%u", o.seq_len, o.batch_size,
                  o.precision == ComputePrecision::bf16 ? "bf16" : "fp32",
                  cfg.optimizer_kind == OptimizerKind::adamw_8bit ? "adamw8" : "adamw", cfg.grad_checkpointing ? 1u : 0u,
                  is_4b_slice ? "4b_slice" : "mini", geometry.layers, geometry.hidden, geometry.ffn, geometry.vocab);
    Row step_row;
    if (auto status = measure(device, stream, o, csv, "step-bench", shape, 1u, flops, 0.0,
        [&](uint32_t) -> Status { return trainer.train_step(batch, &progress); },
        [&](uint32_t) { return trainer.parameters().entries().back().master_f32; },
        tokens, progress.vram_bytes, &step_row); !status.ok()) { return status; }
    const double tier_peak = o.tier == "t16" ? 100.0 : (o.tier == "t32" ? 200.0 : 400.0);
    const double calibrated_peak = o.precision == ComputePrecision::bf16 ? o.peak_bf16_tflops : o.peak_fp32_tflops;
    const double reference_peak = calibrated_peak > 0.0 ? calibrated_peak : tier_peak;
    const double achieved_tflops = step_row.median_ms > 0.0 ? flops / (step_row.median_ms * 1e9) : 0.0;
    const double mfu = 100.0 * achieved_tflops / reference_peak;
    std::printf("step FLOP model=%.9g FLOPs; median achieved=%.6f TFLOP/s; MFU=%.3f%% (reference %.1f TFLOP/s, %s)\n",
                flops, achieved_tflops, mfu, reference_peak,
                calibrated_peak > 0.0 ? "calibrated peak" : "tier placeholder, not calibrated");
    if (is_4b_slice) {
        std::printf("4b-slice projected 32-layer full-4B step: median=%.4f ms (layer-dominated 8x projection from %.4f ms)\n",
                    step_row.median_ms * 8.0, step_row.median_ms);
    }
    return Status::success();
}

// Remaining arms are above; keeping their workspaces scoped bounds peak VRAM.

} // namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Options options;
    if (!parse_options(argc, argv, options)) { usage(); return 1; }
    if (options.backend == "vk") {
#ifdef _WIN32
        _putenv("LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV=1");
#else
        setenv("LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV", "1", 1);
#endif
    }
    std::FILE *csv = nullptr;
    if (!options.csv.empty()) {
        csv = std::fopen(options.csv.c_str(), "wb");
        if (csv == nullptr) { std::fprintf(stderr, "cannot open CSV: %s\n", options.csv.c_str()); return 2; }
        std::fputs("backend,tier,device_tag,arm,shape,min_ms,median_ms,p95_ms,tflops,gb_s,roof_pct,tokens_per_sec,vram_mib,checksum,dram_roof_pct,compute_roof_pct,roof_kind\n", csv);
    }
    Context context{argv[0]};
    auto device = context.create_device(options.backend.c_str());
    if (!device) { std::fprintf(stderr, "backend '%s' unavailable\n", options.backend.c_str()); if (csv) std::fclose(csv); return 2; }
    auto stream = device.create_stream();
    Status status = Status::success();
    if (options.gemm) { status = bench_gemm(device, stream, options, csv); }
    if (status.ok() && options.attn) { status = bench_attention(device, stream, options, csv); }
    if (status.ok() && options.gdn) { status = bench_gdn(device, stream, options, csv); }
    if (status.ok() && options.elem) { status = bench_elementwise(device, stream, options, csv); }
    if (status.ok() && options.loss) { status = bench_loss(device, stream, options, csv); }
    if (status.ok() && options.opt) { status = bench_optimizer(device, stream, options, csv); }
    if (status.ok() && options.step) { status = bench_step(device, stream, options, csv); }
    if (!status.ok()) { std::fprintf(stderr, "benchmark failed: %s (%s)\n", status.message.c_str(), status.detail.c_str()); }
    if (csv != nullptr) { std::fclose(csv); }
    return status.ok() ? 0 : 2;
}
