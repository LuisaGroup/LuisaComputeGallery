// Test for independent Qwen training CPU backward oracles.
// This test covers:
// - FP64 central finite differences for every differentiable input/parameter
// - FP32 entry-point consistency on identical ragged fixtures
// - packed-document isolation, optimizer updates, clipping and 8-bit state coding

#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include "train/reference/ref_qwen_bwd.h"

using namespace luisa;
using namespace luisa::qwen::train::ref;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

constexpr double kStep = 1e-5;

struct Rng {
    uint64_t state{0x9e3779b97f4a7c15ull};
    [[nodiscard]] uint32_t next() noexcept {
        state ^= state >> 12u;
        state ^= state << 25u;
        state ^= state >> 27u;
        return static_cast<uint32_t>((state * 0x2545f4914f6cdd1dull) >> 32u);
    }
    // Snap every fixture to FP32. Thus double/float cases have identical inputs.
    [[nodiscard]] double uniform(double lo, double hi) noexcept {
        const double u = static_cast<double>(next() & 0xffffu) / 65536.0;
        return static_cast<double>(static_cast<float>(lo + (hi - lo) * u));
    }
};

template<typename T>
[[nodiscard]] vector<T> random_vector(size_t n, Rng &rng, double lo = -0.7, double hi = 0.7) {
    vector<T> values(n);
    for (auto &v : values) { v = static_cast<T>(rng.uniform(lo, hi)); }
    return values;
}

template<typename T, typename U>
[[nodiscard]] vector<T> cast_vector(const vector<U> &src) {
    vector<T> dst(src.size());
    std::transform(src.begin(), src.end(), dst.begin(), [](U v) { return static_cast<T>(v); });
    return dst;
}

template<typename T>
[[nodiscard]] double dot(const vector<T> &a, const vector<T> &b) {
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) { sum += static_cast<double>(a[i]) * static_cast<double>(b[i]); }
    return sum;
}

bool status_ok(const Status &status, const char *where) {
    expect(status.ok()) << where << ": " << status.message.c_str();
    return status.ok();
}

template<typename Loss>
void check_gradient(vector<double> &input, const vector<double> &analytic,
                    const char *name, Loss &&loss) {
    bool all = input.size() == analytic.size();
    expect(all) << name << ": gradient size mismatch";
    if (!all) { return; }
    double worst_rel = 0.0;
    double worst_abs = 0.0;
    for (size_t i = 0; i < input.size(); ++i) {
        const double original = input[i];
        input[i] = original + kStep;
        const double plus = loss();
        input[i] = original - kStep;
        const double minus = loss();
        input[i] = original;
        const double numerical = (plus - minus) / (2.0 * kStep);
        const double abs_err = std::abs(analytic[i] - numerical);
        const double rel_err = abs_err / std::max(std::max(std::abs(analytic[i]), std::abs(numerical)), 1e-300);
        const bool pass = std::isfinite(numerical) && (abs_err <= 1e-9 || rel_err <= 1e-7);
        worst_abs = std::max(worst_abs, abs_err);
        if (std::max(std::abs(analytic[i]), std::abs(numerical)) > 1e-8) {
            worst_rel = std::max(worst_rel, rel_err);
        }
        if (!pass) {
            expect(false) << name << "[" << i << "]: analytic=" << analytic[i]
                          << " numerical=" << numerical << " abs=" << abs_err << " rel=" << rel_err;
        }
        all = all && pass;
    }
    expect(all) << name << ": worst relative error " << worst_rel << ", worst absolute error " << worst_abs;
}

void check_float(const vector<float> &actual, const vector<double> &expected, const char *name) {
    bool all = actual.size() == expected.size();
    expect(all) << name << ": FP32 size mismatch";
    if (!all) { return; }
    double worst = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double diff = std::abs(static_cast<double>(actual[i]) - expected[i]);
        const double tolerance = 2e-5 + 5e-5 * std::abs(expected[i]);
        worst = std::max(worst, diff / tolerance);
        if (!(diff <= tolerance)) {
            expect(false) << name << "[" << i << "]: FP32=" << actual[i] << " FP64=" << expected[i]
                          << " difference=" << diff << " tolerance=" << tolerance;
            all = false;
        }
    }
    expect(all) << name << ": worst normalized FP32 difference " << worst;
}

void check_float_scalar(float actual, double expected, const char *name) {
    const double diff = std::abs(static_cast<double>(actual) - expected);
    expect(diff <= 2e-5 + 5e-5 * std::abs(expected)) << name << ": " << actual << " != " << expected;
}

void test_gemm() {
    constexpr uint32_t M = 3, N = 5, K = 7;
    Rng rng{11u};
    auto x = random_vector<double>(M * K, rng);
    auto w = random_vector<double>(N * K, rng);
    auto residual = random_vector<double>(M * N, rng, -0.3, 0.3);
    auto dy = random_vector<double>(M * N, rng);
    for (const bool has_residual : {false, true}) {
        const span<const double> r = has_residual ? span<const double>{residual} : span<const double>{};
        vector<double> y;
        if (!status_ok(ref_gemm_fwd<double>(x, w, r, has_residual, M, N, K, y), "gemm fwd")) { return; }
        auto loss = [&] {
            vector<double> value;
            auto s = ref_gemm_fwd<double>(x, w, r, has_residual, M, N, K, value);
            return s.ok() ? dot(value, dy) : std::numeric_limits<double>::quiet_NaN();
        };
        vector<double> dx, dw, dr;
        if (!status_ok(ref_gemm_bwd<double>(x, w, dy, has_residual, M, N, K, false, dx, dw, dr), "gemm bwd")) { return; }
        check_gradient(x, dx, has_residual ? "gemm residual dx" : "gemm plain dx", loss);
        check_gradient(w, dw, has_residual ? "gemm residual dw" : "gemm plain dw", loss);
        if (has_residual) { check_gradient(residual, dr, "gemm dresidual", loss); }
        expect(dr.size() == (has_residual ? residual.size() : 0u));

        auto xf = cast_vector<float>(x), wf = cast_vector<float>(w), rf = cast_vector<float>(residual), dyf = cast_vector<float>(dy);
        vector<float> yf, dxf, dwf, drf;
        const span<const float> r32 = has_residual ? span<const float>{rf} : span<const float>{};
        if (!status_ok(ref_gemm_fwd<float>(xf, wf, r32, has_residual, M, N, K, yf), "gemm FP32 fwd")) { return; }
        if (!status_ok(ref_gemm_bwd<float>(xf, wf, dyf, has_residual, M, N, K, false, dxf, dwf, drf), "gemm FP32 bwd")) { return; }
        check_float(yf, y, "gemm FP32 y");
        check_float(dxf, dx, "gemm FP32 dx");
        check_float(dwf, dw, "gemm FP32 dw");
        check_float(drf, dr, "gemm FP32 dr");
    }
    vector<double> accumulated(N * K, 0.125), dx, dr, base_dw;
    if (!status_ok(ref_gemm_bwd<double>(x, w, dy, true, M, N, K, false, dx, base_dw, dr), "gemm accumulate baseline")) { return; }
    auto expected = base_dw;
    for (auto &v : expected) { v += 0.125; }
    if (!status_ok(ref_gemm_bwd<double>(x, w, dy, true, M, N, K, true, dx, accumulated, dr), "gemm accumulate")) { return; }
    bool accum_ok = true;
    for (size_t i = 0; i < expected.size(); ++i) { accum_ok = accum_ok && std::abs(accumulated[i] - expected[i]) < 1e-12; }
    expect(accum_ok) << "gemm accumulate_dw must preserve the existing gradient";
}

void test_rmsnorm() {
    constexpr uint32_t R = 3, D = 5;
    constexpr double eps = 1e-5;
    Rng rng{22u};
    auto x = random_vector<double>(R * D, rng);
    auto w = random_vector<double>(D, rng, 0.6, 1.4);
    auto residual = random_vector<double>(R * D, rng, -0.4, 0.4);
    auto dy = random_vector<double>(R * D, rng);
    auto dsum = random_vector<double>(R * D, rng, -0.2, 0.2);
    for (const bool has_residual : {false, true}) {
        const span<const double> r = has_residual ? span<const double>{residual} : span<const double>{};
        const span<const double> ds = has_residual ? span<const double>{dsum} : span<const double>{};
        vector<double> y, sum;
        if (!status_ok(ref_rmsnorm_fwd<double>(x, w, r, has_residual, R, D, eps, y, sum), "rmsnorm fwd")) { return; }
        auto loss = [&] {
            vector<double> value, sum_value;
            auto s = ref_rmsnorm_fwd<double>(x, w, r, has_residual, R, D, eps, value, sum_value);
            if (!s.ok()) { return std::numeric_limits<double>::quiet_NaN(); }
            return dot(value, dy) + (has_residual ? dot(sum_value, dsum) : 0.0);
        };
        vector<double> dx, dr, dw;
        if (!status_ok(ref_rmsnorm_bwd<double>(x, w, r, dy, ds, has_residual, R, D, eps, false, dx, dr, dw), "rmsnorm bwd")) { return; }
        check_gradient(x, dx, has_residual ? "rmsnorm residual dx" : "rmsnorm plain dx", loss);
        check_gradient(w, dw, has_residual ? "rmsnorm residual dw" : "rmsnorm plain dw", loss);
        if (has_residual) { check_gradient(residual, dr, "rmsnorm dresidual", loss); }

        auto xf = cast_vector<float>(x), wf = cast_vector<float>(w), rf = cast_vector<float>(residual);
        auto dyf = cast_vector<float>(dy), dsf = cast_vector<float>(dsum);
        vector<float> yf, sumf, dxf, drf, dwf;
        const span<const float> r32 = has_residual ? span<const float>{rf} : span<const float>{};
        const span<const float> ds32 = has_residual ? span<const float>{dsf} : span<const float>{};
        if (!status_ok(ref_rmsnorm_fwd<float>(xf, wf, r32, has_residual, R, D, static_cast<float>(eps), yf, sumf), "rmsnorm FP32 fwd")) { return; }
        if (!status_ok(ref_rmsnorm_bwd<float>(xf, wf, r32, dyf, ds32, has_residual, R, D, static_cast<float>(eps), false, dxf, drf, dwf), "rmsnorm FP32 bwd")) { return; }
        check_float(yf, y, "rmsnorm FP32 y");
        check_float(sumf, sum, "rmsnorm FP32 sum");
        check_float(dxf, dx, "rmsnorm FP32 dx");
        check_float(drf, dr, "rmsnorm FP32 dr");
        check_float(dwf, dw, "rmsnorm FP32 dw");
    }
}

void test_rope() {
    constexpr uint32_t T = 4, H = 3, HD = 6, RD = 4;
    constexpr double theta = 10000.0;
    const vector<int32_t> positions{7, 2, 11, 2};
    Rng rng{33u};
    auto x = random_vector<double>(T * H * HD, rng);
    auto dy = random_vector<double>(T * H * HD, rng);
    vector<double> y;
    if (!status_ok(ref_rope_partial_fwd<double>(x, positions, T, H, HD, RD, theta, y), "rope fwd")) { return; }
    auto loss = [&] {
        vector<double> value;
        auto s = ref_rope_partial_fwd<double>(x, positions, T, H, HD, RD, theta, value);
        return s.ok() ? dot(value, dy) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dx;
    if (!status_ok(ref_rope_partial_bwd<double>(dy, positions, T, H, HD, RD, theta, dx), "rope bwd")) { return; }
    check_gradient(x, dx, "rope packed non-monotonic positions", loss);
    auto xf = cast_vector<float>(x), dyf = cast_vector<float>(dy);
    vector<float> yf, dxf;
    if (!status_ok(ref_rope_partial_fwd<float>(xf, positions, T, H, HD, RD, static_cast<float>(theta), yf), "rope FP32 fwd")) { return; }
    if (!status_ok(ref_rope_partial_bwd<float>(dyf, positions, T, H, HD, RD, static_cast<float>(theta), dxf), "rope FP32 bwd")) { return; }
    check_float(yf, y, "rope FP32 y");
    check_float(dxf, dx, "rope FP32 dx");
}

void test_attn_prepare() {
    constexpr uint32_t T = 3, QH = 2, KVH = 1, HD = 6, RD = 4;
    constexpr double theta = 10000.0, eps = 2e-5;
    const vector<int32_t> positions{9, 3, 5};
    Rng rng{44u};
    auto qp = random_vector<double>(T * QH * 2 * HD, rng);
    auto kp = random_vector<double>(T * KVH * HD, rng);
    auto qw = random_vector<double>(HD, rng, 0.7, 1.3);
    auto kw = random_vector<double>(HD, rng, 0.7, 1.3);
    auto dq = random_vector<double>(T * QH * HD, rng);
    auto dk = random_vector<double>(T * KVH * HD, rng);
    auto dg = random_vector<double>(T * QH * HD, rng);
    vector<double> q, k, gate;
    if (!status_ok(ref_attn_prepare_fwd<double>(qp, kp, qw, kw, positions, T, QH, KVH, HD, RD, theta, eps, q, k, gate), "attn prepare fwd")) { return; }
    auto loss = [&] {
        vector<double> qv, kv, gv;
        auto s = ref_attn_prepare_fwd<double>(qp, kp, qw, kw, positions, T, QH, KVH, HD, RD, theta, eps, qv, kv, gv);
        return s.ok() ? dot(qv, dq) + dot(kv, dk) + dot(gv, dg) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dqp, dkp, dqw, dkw;
    if (!status_ok(ref_attn_prepare_bwd<double>(qp, kp, qw, kw, positions, dq, dk, dg, T, QH, KVH, HD, RD, theta, eps, false, dqp, dkp, dqw, dkw), "attn prepare bwd")) { return; }
    check_gradient(qp, dqp, "attn prepare dq_proj including gate", loss);
    check_gradient(kp, dkp, "attn prepare dk_proj", loss);
    check_gradient(qw, dqw, "attn prepare dq_norm_w", loss);
    check_gradient(kw, dkw, "attn prepare dk_norm_w", loss);

    auto qpf = cast_vector<float>(qp), kpf = cast_vector<float>(kp), qwf = cast_vector<float>(qw), kwf = cast_vector<float>(kw);
    auto dqf = cast_vector<float>(dq), dkf = cast_vector<float>(dk), dgf = cast_vector<float>(dg);
    vector<float> qf, kf, gf, dqpf, dkpf, dqwf, dkwf;
    if (!status_ok(ref_attn_prepare_fwd<float>(qpf, kpf, qwf, kwf, positions, T, QH, KVH, HD, RD, static_cast<float>(theta), static_cast<float>(eps), qf, kf, gf), "attn prepare FP32 fwd")) { return; }
    if (!status_ok(ref_attn_prepare_bwd<float>(qpf, kpf, qwf, kwf, positions, dqf, dkf, dgf, T, QH, KVH, HD, RD, static_cast<float>(theta), static_cast<float>(eps), false, dqpf, dkpf, dqwf, dkwf), "attn prepare FP32 bwd")) { return; }
    check_float(qf, q, "attn prepare FP32 q");
    check_float(kf, k, "attn prepare FP32 k");
    check_float(gf, gate, "attn prepare FP32 gate");
    check_float(dqpf, dqp, "attn prepare FP32 dq_proj");
    check_float(dkpf, dkp, "attn prepare FP32 dk_proj");
    check_float(dqwf, dqw, "attn prepare FP32 dq_norm_w");
    check_float(dkwf, dkw, "attn prepare FP32 dk_norm_w");
}

void test_attn_gated() {
    constexpr uint32_t T = 5, QH = 4, KVH = 2, HD = 3;
    constexpr double scale = 0.57;
    const vector<int32_t> docs{0, 0, 1, 1, 1};
    Rng rng{55u};
    auto q = random_vector<double>(T * QH * HD, rng, -0.5, 0.5);
    auto k = random_vector<double>(T * KVH * HD, rng, -0.5, 0.5);
    auto v = random_vector<double>(T * KVH * HD, rng, -0.6, 0.6);
    auto gate = random_vector<double>(T * QH * HD, rng, -1.2, 1.2);
    auto dout = random_vector<double>(T * QH * HD, rng);
    vector<double> out, raw, lse;
    if (!status_ok(ref_attn_gated_fwd<double>(q, k, v, gate, docs, T, QH, KVH, HD, scale, out, raw, lse), "attn gated fwd")) { return; }
    auto loss = [&] {
        vector<double> value, rv, lv;
        auto s = ref_attn_gated_fwd<double>(q, k, v, gate, docs, T, QH, KVH, HD, scale, value, rv, lv);
        return s.ok() ? dot(value, dout) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dq, dk, dv, dgate;
    if (!status_ok(ref_attn_gated_bwd<double>(q, k, v, gate, raw, lse, docs, dout, T, QH, KVH, HD, scale, dq, dk, dv, dgate), "attn gated bwd")) { return; }
    check_gradient(q, dq, "attn GQA packed dq", loss);
    check_gradient(k, dk, "attn GQA packed dk", loss);
    check_gradient(v, dv, "attn GQA packed dv", loss);
    check_gradient(gate, dgate, "attn sigmoid dgate", loss);

    // Perturbing every K/V element in document zero cannot affect document one.
    auto k_changed = k, v_changed = v;
    for (uint32_t t = 0; t < 2; ++t) {
        for (uint32_t i = 0; i < KVH * HD; ++i) {
            k_changed[t * KVH * HD + i] += 3.0;
            v_changed[t * KVH * HD + i] -= 2.0;
        }
    }
    vector<double> changed, changed_raw, changed_lse;
    if (!status_ok(ref_attn_gated_fwd<double>(q, k_changed, v_changed, gate, docs, T, QH, KVH, HD, scale, changed, changed_raw, changed_lse), "attn doc isolation")) { return; }
    bool isolated = true;
    for (size_t i = 2u * QH * HD; i < out.size(); ++i) { isolated = isolated && out[i] == changed[i]; }
    expect(isolated) << "packed attention leaked K/V across document boundary";
    vector<double> single, single_raw, single_lse;
    if (!status_ok(ref_attn_gated_fwd<double>(q, k, v, gate, {}, T, QH, KVH, HD, scale, single, single_raw, single_lse), "attn empty docs")) { return; }
    expect(single.size() == out.size()) << "empty doc_ids selects the single-document path";

    auto qf = cast_vector<float>(q), kf = cast_vector<float>(k), vf = cast_vector<float>(v), gf = cast_vector<float>(gate), dof = cast_vector<float>(dout);
    vector<float> of, rawf, lsef, dqf, dkf, dvf, dgf;
    if (!status_ok(ref_attn_gated_fwd<float>(qf, kf, vf, gf, docs, T, QH, KVH, HD, static_cast<float>(scale), of, rawf, lsef), "attn FP32 fwd")) { return; }
    if (!status_ok(ref_attn_gated_bwd<float>(qf, kf, vf, gf, rawf, lsef, docs, dof, T, QH, KVH, HD, static_cast<float>(scale), dqf, dkf, dvf, dgf), "attn FP32 bwd")) { return; }
    check_float(of, out, "attn FP32 out");
    check_float(rawf, raw, "attn FP32 raw");
    check_float(lsef, lse, "attn FP32 lse");
    check_float(dqf, dq, "attn FP32 dq");
    check_float(dkf, dk, "attn FP32 dk");
    check_float(dvf, dv, "attn FP32 dv");
    check_float(dgf, dgate, "attn FP32 dgate");
}

void test_gdn_conv() {
    constexpr uint32_t T = 6, C = 5, K = 4;
    const vector<int32_t> docs{0, 0, 0, 1, 1, 2};
    Rng rng{66u};
    auto src = random_vector<double>(T * C, rng);
    auto w = random_vector<double>(C * K, rng, -0.5, 0.5);
    auto dy = random_vector<double>(T * C, rng);
    vector<double> y, u;
    if (!status_ok(ref_gdn_conv1d_fwd<double>(src, w, docs, T, C, K, y, u), "gdn conv fwd")) { return; }
    auto loss = [&] {
        vector<double> value, pre;
        auto s = ref_gdn_conv1d_fwd<double>(src, w, docs, T, C, K, value, pre);
        return s.ok() ? dot(value, dy) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dsrc, dw;
    if (!status_ok(ref_gdn_conv1d_bwd<double>(src, w, u, docs, dy, T, C, K, false, dsrc, dw), "gdn conv bwd")) { return; }
    check_gradient(src, dsrc, "gdn conv packed dsrc", loss);
    check_gradient(w, dw, "gdn conv channel-major dw", loss);
    auto srcf = cast_vector<float>(src), wf = cast_vector<float>(w), dyf = cast_vector<float>(dy);
    vector<float> yf, uf, dsrcf, dwf;
    if (!status_ok(ref_gdn_conv1d_fwd<float>(srcf, wf, docs, T, C, K, yf, uf), "gdn conv FP32 fwd")) { return; }
    if (!status_ok(ref_gdn_conv1d_bwd<float>(srcf, wf, uf, docs, dyf, T, C, K, false, dsrcf, dwf), "gdn conv FP32 bwd")) { return; }
    check_float(yf, y, "gdn conv FP32 y");
    check_float(uf, u, "gdn conv FP32 u");
    check_float(dsrcf, dsrc, "gdn conv FP32 dsrc");
    check_float(dwf, dw, "gdn conv FP32 dw");
}

void test_gdn_gates() {
    constexpr uint32_t T = 5, H = 3;
    constexpr double threshold = 20.0;
    Rng rng{77u};
    auto a = random_vector<double>(T * H, rng, -1.0, 1.0);
    auto b = random_vector<double>(T * H, rng, -1.5, 1.5);
    auto a_log = random_vector<double>(H, rng, -1.1, 0.25);
    auto dt_bias = random_vector<double>(H, rng, -0.4, 0.4);
    const std::array<double, T> av{-2.0, 0.5, 21.0, 25.0, 19.5};
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) { a[t * H + h] = av[t] - dt_bias[h] + 0.05 * h; }
    }
    auto dbeta = random_vector<double>(T * H, rng);
    auto dg = random_vector<double>(T * H, rng);
    vector<double> beta, g;
    if (!status_ok(ref_gdn_gates_fwd<double>(a, b, a_log, dt_bias, T, H, threshold, beta, g), "gdn gates fwd")) { return; }
    auto loss = [&] {
        vector<double> bv, gv;
        auto s = ref_gdn_gates_fwd<double>(a, b, a_log, dt_bias, T, H, threshold, bv, gv);
        return s.ok() ? dot(bv, dbeta) + dot(gv, dg) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> da, db, da_log, ddt;
    if (!status_ok(ref_gdn_gates_bwd<double>(a, b, a_log, dt_bias, dbeta, dg, T, H, threshold, da, db, da_log, ddt), "gdn gates bwd")) { return; }
    check_gradient(a, da, "gdn gates da softplus branches", loss);
    check_gradient(b, db, "gdn gates db", loss);
    check_gradient(a_log, da_log, "gdn gates master dA_log", loss);
    check_gradient(dt_bias, ddt, "gdn gates ddt_bias", loss);
    auto af = cast_vector<float>(a), bf = cast_vector<float>(b), alf = cast_vector<float>(a_log), dtf = cast_vector<float>(dt_bias);
    auto dbetaf = cast_vector<float>(dbeta), dgf = cast_vector<float>(dg);
    vector<float> betaf, gf, daf, dbf, dalf, ddtf;
    if (!status_ok(ref_gdn_gates_fwd<float>(af, bf, alf, dtf, T, H, static_cast<float>(threshold), betaf, gf), "gdn gates FP32 fwd")) { return; }
    if (!status_ok(ref_gdn_gates_bwd<float>(af, bf, alf, dtf, dbetaf, dgf, T, H, static_cast<float>(threshold), daf, dbf, dalf, ddtf), "gdn gates FP32 bwd")) { return; }
    check_float(betaf, beta, "gdn gates FP32 beta");
    check_float(gf, g, "gdn gates FP32 g");
    check_float(daf, da, "gdn gates FP32 da");
    check_float(dbf, db, "gdn gates FP32 db");
    check_float(dalf, da_log, "gdn gates FP32 dA_log");
    check_float(ddtf, ddt, "gdn gates FP32 ddt_bias");
}


void test_gdn_qk_norm() {
    constexpr uint32_t T = 3, H = 2, HD = 4, VC = 5;
    constexpr uint32_t STRIDE = 2 * H * HD + VC;
    constexpr double eps = 1e-4, q_scale = 0.35;
    Rng rng{88u};
    auto conv = random_vector<double>(T * STRIDE, rng, -0.8, 0.8);
    // One small-norm Q/K head exercises the exact eps-inside-rsqrt adjoint.
    for (uint32_t d = 0; d < HD; ++d) {
        conv[d] = static_cast<double>(static_cast<float>(2e-2 * (d + 1u)));
        conv[H * HD + d] = static_cast<double>(static_cast<float>(-1.4e-2 * (d + 1u)));
    }
    auto dq = random_vector<double>(T * H * HD, rng);
    auto dk = random_vector<double>(T * H * HD, rng);
    auto dv = random_vector<double>(T * VC, rng);
    vector<double> q, k;
    if (!status_ok(ref_gdn_qk_norm_fwd<double>(conv, T, H, HD, VC, eps, q_scale, q, k), "gdn qk norm fwd")) { return; }
    auto loss = [&] {
        vector<double> qv, kv;
        auto s = ref_gdn_qk_norm_fwd<double>(conv, T, H, HD, VC, eps, q_scale, qv, kv);
        if (!s.ok()) { return std::numeric_limits<double>::quiet_NaN(); }
        double value = dot(qv, dq) + dot(kv, dk);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t c = 0; c < VC; ++c) { value += conv[t * STRIDE + 2 * H * HD + c] * dv[t * VC + c]; }
        }
        return value;
    };
    vector<double> dconv;
    if (!status_ok(ref_gdn_qk_norm_bwd<double>(conv, dq, dk, dv, T, H, HD, VC, eps, q_scale, dconv), "gdn qk norm bwd")) { return; }
    check_gradient(conv, dconv, "gdn qk norm small/normal norms and V pass-through", loss);
    auto cf = cast_vector<float>(conv), dqf = cast_vector<float>(dq), dkf = cast_vector<float>(dk), dvf = cast_vector<float>(dv);
    vector<float> qf, kf, dcf;
    if (!status_ok(ref_gdn_qk_norm_fwd<float>(cf, T, H, HD, VC, static_cast<float>(eps), static_cast<float>(q_scale), qf, kf), "gdn qk norm FP32 fwd")) { return; }
    if (!status_ok(ref_gdn_qk_norm_bwd<float>(cf, dqf, dkf, dvf, T, H, HD, VC, static_cast<float>(eps), static_cast<float>(q_scale), dcf), "gdn qk norm FP32 bwd")) { return; }
    check_float(qf, q, "gdn qk norm FP32 q");
    check_float(kf, k, "gdn qk norm FP32 k");
    check_float(dcf, dconv, "gdn qk norm FP32 dconv");
}

void test_gdn_recurrent() {
    constexpr uint32_t T = 7, VH = 4, QKH = 2, HD = 3;
    const vector<int32_t> docs{0, 0, 0, 1, 1, 2, 2};
    Rng rng{99u};
    auto q = random_vector<double>(T * QKH * HD, rng, -0.45, 0.45);
    auto k = random_vector<double>(T * QKH * HD, rng, -0.45, 0.45);
    auto v = random_vector<double>(T * VH * HD, rng, -0.55, 0.55);
    auto beta = random_vector<double>(T * VH, rng, 0.15, 0.85);
    auto g = random_vector<double>(T * VH, rng, -0.9, -0.08);
    auto initial = random_vector<double>(VH * HD * HD, rng, -0.18, 0.18);
    auto dout = random_vector<double>(T * VH * HD, rng, -0.6, 0.6);
    vector<double> out, final_state;
    if (!status_ok(ref_gdn_recurrent_fwd<double>(q, k, v, beta, g, initial, docs, T, VH, QKH, HD, out, final_state), "gdn recurrent fwd")) { return; }
    auto loss = [&] {
        vector<double> value, fs;
        auto s = ref_gdn_recurrent_fwd<double>(q, k, v, beta, g, initial, docs, T, VH, QKH, HD, value, fs);
        return s.ok() ? dot(value, dout) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dq, dk, dv, db, dg, di;
    if (!status_ok(ref_gdn_recurrent_bwd<double>(q, k, v, beta, g, initial, docs, dout, T, VH, QKH, HD, dq, dk, dv, db, dg, di), "gdn recurrent bwd")) { return; }
    check_gradient(q, dq, "gdn recurrent tiled dq", loss);
    check_gradient(k, dk, "gdn recurrent tiled dk", loss);
    check_gradient(v, dv, "gdn recurrent dv", loss);
    check_gradient(beta, db, "gdn recurrent dbeta", loss);
    check_gradient(g, dg, "gdn recurrent dg", loss);
    check_gradient(initial, di, "gdn recurrent d_initial_state with packed resets", loss);

    auto changed_initial = initial;
    for (auto &x : changed_initial) { x += 0.7; }
    vector<double> changed, changed_final;
    if (!status_ok(ref_gdn_recurrent_fwd<double>(q, k, v, beta, g, changed_initial, docs, T, VH, QKH, HD, changed, changed_final), "gdn recurrent reset isolation")) { return; }
    bool isolated = true;
    for (size_t i = 3u * VH * HD; i < out.size(); ++i) { isolated = isolated && out[i] == changed[i]; }
    expect(isolated) << "GDN state leaked into a document after its reset";

    auto qf = cast_vector<float>(q), kf = cast_vector<float>(k), vf = cast_vector<float>(v);
    auto bf = cast_vector<float>(beta), gf = cast_vector<float>(g), iif = cast_vector<float>(initial), dof = cast_vector<float>(dout);
    vector<float> of, fsf, dqf, dkf, dvf, dbf, dgf, dif;
    if (!status_ok(ref_gdn_recurrent_fwd<float>(qf, kf, vf, bf, gf, iif, docs, T, VH, QKH, HD, of, fsf), "gdn recurrent FP32 fwd")) { return; }
    if (!status_ok(ref_gdn_recurrent_bwd<float>(qf, kf, vf, bf, gf, iif, docs, dof, T, VH, QKH, HD, dqf, dkf, dvf, dbf, dgf, dif), "gdn recurrent FP32 bwd")) { return; }
    check_float(of, out, "gdn recurrent FP32 out");
    check_float(fsf, final_state, "gdn recurrent FP32 final state");
    check_float(dqf, dq, "gdn recurrent FP32 dq");
    check_float(dkf, dk, "gdn recurrent FP32 dk");
    check_float(dvf, dv, "gdn recurrent FP32 dv");
    check_float(dbf, db, "gdn recurrent FP32 dbeta");
    check_float(dgf, dg, "gdn recurrent FP32 dg");
    check_float(dif, di, "gdn recurrent FP32 dinitial");
}

void test_gdn_gated_norm() {
    constexpr uint32_t T = 3, H = 2, HD = 5;
    constexpr double eps = 3e-5;
    Rng rng{111u};
    auto o = random_vector<double>(T * H * HD, rng);
    auto z = random_vector<double>(T * H * HD, rng, -1.5, 1.5);
    auto w = random_vector<double>(HD, rng, 0.6, 1.4);
    auto dy = random_vector<double>(T * H * HD, rng);
    vector<double> y;
    if (!status_ok(ref_gdn_gated_norm_fwd<double>(o, z, w, T, H, HD, eps, y), "gdn gated norm fwd")) { return; }
    auto loss = [&] {
        vector<double> value;
        auto s = ref_gdn_gated_norm_fwd<double>(o, z, w, T, H, HD, eps, value);
        return s.ok() ? dot(value, dy) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dout, dz, dw;
    if (!status_ok(ref_gdn_gated_norm_bwd<double>(o, z, w, dy, T, H, HD, eps, false, dout, dz, dw), "gdn gated norm bwd")) { return; }
    check_gradient(o, dout, "gdn norm-before-gate do", loss);
    check_gradient(z, dz, "gdn norm-before-gate dz", loss);
    check_gradient(w, dw, "gdn direct norm weight dw", loss);
    auto of = cast_vector<float>(o), zf = cast_vector<float>(z), wf = cast_vector<float>(w), dyf = cast_vector<float>(dy);
    vector<float> yf, dof, dzf, dwf;
    if (!status_ok(ref_gdn_gated_norm_fwd<float>(of, zf, wf, T, H, HD, static_cast<float>(eps), yf), "gdn gated norm FP32 fwd")) { return; }
    if (!status_ok(ref_gdn_gated_norm_bwd<float>(of, zf, wf, dyf, T, H, HD, static_cast<float>(eps), false, dof, dzf, dwf), "gdn gated norm FP32 bwd")) { return; }
    check_float(yf, y, "gdn gated norm FP32 y");
    check_float(dof, dout, "gdn gated norm FP32 do");
    check_float(dzf, dz, "gdn gated norm FP32 dz");
    check_float(dwf, dw, "gdn gated norm FP32 dw");
}

void test_swiglu() {
    Rng rng{122u};
    auto gate = random_vector<double>(17, rng, -2.0, 2.0);
    auto up = random_vector<double>(17, rng, -1.5, 1.5);
    auto dy = random_vector<double>(17, rng);
    gate[0] = 30.0;
    gate[1] = -30.0;
    gate[2] = 20.0;
    up[3] = -25.0;
    vector<double> y;
    if (!status_ok(ref_swiglu_fwd<double>(gate, up, y), "swiglu split fwd")) { return; }
    auto loss = [&] {
        vector<double> value;
        auto s = ref_swiglu_fwd<double>(gate, up, value);
        return s.ok() ? dot(value, dy) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dg, du;
    if (!status_ok(ref_swiglu_bwd<double>(gate, up, dy, dg, du), "swiglu split bwd")) { return; }
    check_gradient(gate, dg, "swiglu split dgate", loss);
    check_gradient(up, du, "swiglu split dup", loss);
    auto gf = cast_vector<float>(gate), uf = cast_vector<float>(up), dyf = cast_vector<float>(dy);
    vector<float> yf, dgf, duf;
    if (!status_ok(ref_swiglu_fwd<float>(gf, uf, yf), "swiglu split FP32 fwd")) { return; }
    if (!status_ok(ref_swiglu_bwd<float>(gf, uf, dyf, dgf, duf), "swiglu split FP32 bwd")) { return; }
    check_float(yf, y, "swiglu split FP32 y");
    check_float(dgf, dg, "swiglu split FP32 dgate");
    check_float(duf, du, "swiglu split FP32 dup");

    constexpr uint32_t M = 3, F = 5;
    auto proj = random_vector<double>(M * 2 * F, rng, -2.0, 2.0);
    auto fused_dy = random_vector<double>(M * F, rng);
    proj[1] = -30.0;
    proj[F + 2] = 25.0;
    vector<double> fused_y;
    if (!status_ok(ref_swiglu_fused_fwd<double>(proj, M, F, fused_y), "swiglu fused fwd")) { return; }
    auto fused_loss = [&] {
        vector<double> value;
        auto s = ref_swiglu_fused_fwd<double>(proj, M, F, value);
        return s.ok() ? dot(value, fused_dy) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dp;
    if (!status_ok(ref_swiglu_fused_bwd<double>(proj, fused_dy, M, F, dp), "swiglu fused bwd")) { return; }
    check_gradient(proj, dp, "swiglu fused dproj", fused_loss);
    auto pf = cast_vector<float>(proj), fdyf = cast_vector<float>(fused_dy);
    vector<float> fyf, dpf;
    if (!status_ok(ref_swiglu_fused_fwd<float>(pf, M, F, fyf), "swiglu fused FP32 fwd")) { return; }
    if (!status_ok(ref_swiglu_fused_bwd<float>(pf, fdyf, M, F, dpf), "swiglu fused FP32 bwd")) { return; }
    check_float(fyf, fused_y, "swiglu fused FP32 y");
    check_float(dpf, dp, "swiglu fused FP32 dproj");
}


void test_cross_entropy() {
    constexpr uint32_t M = 4, V = 7;
    const vector<int32_t> targets{3, -100, 6, 0};
    Rng rng{133u};
    auto original = random_vector<double>(M * V, rng, -2.0, 2.0);
    original[0] = 50.0;
    original[1] = -50.0;
    original[V + 2] = 50.0;
    original[2 * V + 5] = -50.0;
    original[3 * V + 6] = 50.0;
    for (const double smoothing : {0.0, 0.1}) {
        auto logits = original;
        double loss_value = 0.0;
        vector<double> dlogits;
        if (!status_ok(ref_cross_entropy_fwd_bwd<double>(logits, targets, M, V, -100, smoothing, loss_value, dlogits), "cross entropy fwd/bwd")) { return; }
        expect(std::isfinite(loss_value) && loss_value >= 0.0) << "cross entropy loss must be finite and non-negative";
        auto loss = [&] {
            double value = 0.0;
            vector<double> grad;
            auto s = ref_cross_entropy_fwd_bwd<double>(logits, targets, M, V, -100, smoothing, value, grad);
            return s.ok() ? value : std::numeric_limits<double>::quiet_NaN();
        };
        check_gradient(logits, dlogits, smoothing == 0.0 ? "cross entropy CE dlogits" : "cross entropy label smoothing dlogits", loss);
        bool ignored_zero = true;
        for (uint32_t v = 0; v < V; ++v) { ignored_zero = ignored_zero && dlogits[V + v] == 0.0; }
        expect(ignored_zero) << "ignored CE row must have exactly zero gradient";

        auto lf = cast_vector<float>(original);
        float lossf = 0.0f;
        vector<float> dlf;
        if (!status_ok(ref_cross_entropy_fwd_bwd<float>(lf, targets, M, V, -100, static_cast<float>(smoothing), lossf, dlf), "cross entropy FP32")) { return; }
        check_float_scalar(lossf, loss_value, "cross entropy FP32 loss");
        check_float(dlf, dlogits, "cross entropy FP32 dlogits");
    }
    const vector<int32_t> ignored{-100, -100, -100};
    vector<double> all_grad;
    double all_loss = 1.0;
    if (!status_ok(ref_cross_entropy_fwd_bwd<double>(span<const double>{original}.subspan(0, 3 * V), ignored, 3, V, -100, 0.1, all_loss, all_grad), "cross entropy all ignored")) { return; }
    expect(all_loss == 0.0) << "all-ignored CE loss must be zero";
    expect(std::all_of(all_grad.begin(), all_grad.end(), [](double v) { return v == 0.0; })) << "all-ignored CE gradients must be zero";
    const vector<int32_t> bad{0, 1, 2, V};
    double bad_loss = 0.0;
    expect(!ref_cross_entropy_fwd_bwd<double>(original, bad, M, V, -100, 0.0, bad_loss, all_grad).ok()) << "out-of-range valid target must fail closed";
}

void test_embedding() {
    constexpr uint32_t V = 5, H = 3;
    const vector<int32_t> ids{2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 4, 2, 1};
    Rng rng{144u};
    auto table = random_vector<double>(V * H, rng);
    auto dout = random_vector<double>(ids.size() * H, rng);
    vector<double> out;
    if (!status_ok(ref_embedding_fwd<double>(table, ids, V, H, out), "embedding fwd")) { return; }
    auto loss = [&] {
        vector<double> value;
        auto s = ref_embedding_fwd<double>(table, ids, V, H, value);
        return s.ok() ? dot(value, dout) : std::numeric_limits<double>::quiet_NaN();
    };
    vector<double> dt;
    if (!status_ok(ref_embedding_bwd<double>(ids, dout, V, H, dt), "embedding bwd")) { return; }
    check_gradient(table, dt, "embedding heavy duplicate dtable", loss);
    auto tf = cast_vector<float>(table), dof = cast_vector<float>(dout);
    vector<float> of, dtf;
    if (!status_ok(ref_embedding_fwd<float>(tf, ids, V, H, of), "embedding FP32 fwd")) { return; }
    if (!status_ok(ref_embedding_bwd<float>(ids, dof, V, H, dtf), "embedding FP32 bwd")) { return; }
    check_float(of, out, "embedding FP32 out");
    check_float(dtf, dt, "embedding FP32 dtable");
}

void test_grad_norm() {
    const vector<double> a{3.0, 4.0};
    const vector<double> b{12.0, 0.0, 0.0};
    const std::array<span<const double>, 2> grads{span<const double>{a}, span<const double>{b}};
    double norm = 0.0, clip = 0.0;
    if (!status_ok(ref_grad_norm<double>(span<const span<const double>>{grads}, 5.0, norm, clip), "grad norm active")) { return; }
    expect(std::abs(norm - 13.0) < 1e-14) << "global norm must include every slice";
    expect(std::abs(clip - 5.0 / (13.0 + 1e-6)) < 1e-15) << "active clipping scale mismatch";
    if (!status_ok(ref_grad_norm<double>(span<const span<const double>>{grads}, 20.0, norm, clip), "grad norm inactive")) { return; }
    expect(norm == 13.0 && clip == 1.0) << "inactive clipping must use scale one";
    if (!status_ok(ref_grad_norm<double>(span<const span<const double>>{grads}, 0.0, norm, clip), "grad norm disabled")) { return; }
    expect(clip == 1.0) << "non-positive max_norm disables clipping";
    const auto af = cast_vector<float>(a), bf = cast_vector<float>(b);
    const std::array<span<const float>, 2> gf{span<const float>{af}, span<const float>{bf}};
    float nf = 0.0f, cf = 0.0f;
    if (!status_ok(ref_grad_norm<float>(span<const span<const float>>{gf}, 5.0f, nf, cf), "grad norm FP32")) { return; }
    check_float_scalar(nf, 13.0, "grad norm FP32 norm");
    check_float_scalar(cf, 5.0 / (13.0 + 1e-6), "grad norm FP32 clip");
}

void test_adamw() {
    constexpr size_t N = 9;
    Rng rng{155u};
    const auto w0 = random_vector<double>(N, rng, -0.8, 0.8);
    const auto m0 = random_vector<double>(N, rng, -0.1, 0.1);
    auto v0 = random_vector<double>(N, rng, 0.01, 0.08);
    const auto grad = random_vector<double>(N, rng, -0.5, 0.5);
    for (const double wd : {0.0, 0.1}) {
        for (const double clip : {1.0, 0.25}) {
            RefAdamWConfig<double> cfg;
            cfg.lr = 0.01;
            cfg.beta1 = 0.9;
            cfg.beta2 = 0.99;
            cfg.eps = 1e-8;
            cfg.weight_decay = wd;
            auto w = w0, m = m0, v = v0;
            auto ew = w0, em = m0, ev = v0;
            for (uint64_t step = 1; step <= 3; ++step) {
                if (!status_ok(ref_adamw_step<double>(w, m, v, grad, step, cfg, clip), "AdamW step")) { return; }
                const double bc1 = 1.0 - std::pow(cfg.beta1, static_cast<double>(step));
                const double bc2 = 1.0 - std::pow(cfg.beta2, static_cast<double>(step));
                for (size_t i = 0; i < N; ++i) {
                    ew[i] -= cfg.lr * wd * ew[i];
                    const double g = grad[i] * clip;
                    em[i] = cfg.beta1 * em[i] + (1.0 - cfg.beta1) * g;
                    ev[i] = cfg.beta2 * ev[i] + (1.0 - cfg.beta2) * g * g;
                    ew[i] -= cfg.lr * (em[i] / bc1) / (std::sqrt(ev[i] / bc2) + cfg.eps);
                    expect(std::abs(w[i] - ew[i]) < 2e-14 && std::abs(m[i] - em[i]) < 2e-14 && std::abs(v[i] - ev[i]) < 2e-14) << "PyTorch-aligned AdamW analytical mismatch";
                }
            }
        }
    }
    RefAdamWConfig<double> cfg;
    cfg.lr = 0.005;
    cfg.beta2 = 0.99;
    cfg.weight_decay = 0.03;
    auto wd = w0, md = m0, vd = v0;
    auto wf = cast_vector<float>(w0), mf = cast_vector<float>(m0), vf = cast_vector<float>(v0), gf = cast_vector<float>(grad);
    RefAdamWConfig<float> cfgf;
    cfgf.lr = static_cast<float>(cfg.lr);
    cfgf.beta2 = static_cast<float>(cfg.beta2);
    cfgf.weight_decay = static_cast<float>(cfg.weight_decay);
    for (uint64_t step = 1; step <= 3; ++step) {
        if (!status_ok(ref_adamw_step<double>(wd, md, vd, grad, step, cfg, 0.4), "AdamW double consistency")) { return; }
        if (!status_ok(ref_adamw_step<float>(wf, mf, vf, gf, step, cfgf, 0.4f), "AdamW FP32 consistency")) { return; }
    }
    check_float(wf, wd, "AdamW FP32 weights");
    check_float(mf, md, "AdamW FP32 m1");
    check_float(vf, vd, "AdamW FP32 m2");
}

void test_adamw_8bit() {
    constexpr size_t N = 600;// two full blocks plus a ragged 88-element tail
    Rng rng{166u};
    const auto w0 = random_vector<double>(N, rng, -0.5, 0.5);
    const auto grad = random_vector<double>(N, rng, -0.35, 0.35);
    RefAdamWConfig<double> cfg;
    cfg.lr = 0.003;
    cfg.beta1 = 0.9;
    cfg.beta2 = 0.999;
    cfg.weight_decay = 0.01;
    auto w32 = w0, w8 = w0;
    vector<double> m32(N, 0.0), v32(N, 0.0);
    vector<int8_t> m8(N, 0);
    vector<uint8_t> v8(N, 0);
    const size_t blocks = (N + kAdamW8BitBlockElements - 1u) / kAdamW8BitBlockElements;
    vector<double> sm(blocks, 0.0), sv(blocks, 0.0);
    for (uint64_t step = 1; step <= 4; ++step) {
        if (!status_ok(ref_adamw_step<double>(w32, m32, v32, grad, step, cfg, 0.7), "AdamW FP32 comparison")) { return; }
        if (!status_ok(ref_adamw_8bit_step<double>(w8, m8, v8, sm, sv, grad, step, cfg, 0.7), "AdamW 8-bit step")) { return; }
    }
    double error2 = 0.0, base2 = 0.0;
    bool codes_ok = true;
    for (size_t i = 0; i < N; ++i) {
        error2 += (w8[i] - w32[i]) * (w8[i] - w32[i]);
        base2 += w32[i] * w32[i];
        codes_ok = codes_ok && m8[i] >= -127 && m8[i] <= 127;
    }
    const double rel_rms = std::sqrt(error2 / std::max(base2, 1e-300));
    expect(codes_ok) << "signed m1 codes must remain in [-127,127]";
    expect(rel_rms <= 1e-2) << "8-bit AdamW relative RMS weight error " << rel_rms;
    for (size_t b = 0; b < blocks; ++b) {
        expect(sm[b] > 0.0 && sv[b] > 0.0) << "nonzero blocks must have positive absmax scales";
        const size_t begin = b * kAdamW8BitBlockElements;
        const size_t end = std::min(N, begin + static_cast<size_t>(kAdamW8BitBlockElements));
        bool max_m = false, max_v = false;
        for (size_t i = begin; i < end; ++i) {
            max_m = max_m || std::abs(static_cast<int>(m8[i])) == 127;
            max_v = max_v || v8[i] == 255u;
        }
        expect(max_m && max_v) << "each absmax block must anchor signed 127 and unsigned 255";
    }

    vector<int8_t> zm(kAdamW8BitBlockElements, 0);
    vector<uint8_t> zv(kAdamW8BitBlockElements, 0);
    vector<double> zs1(1, 4.0), zs2(1, 4.0), zw(kAdamW8BitBlockElements, 0.2), zg(kAdamW8BitBlockElements, 0.0);
    if (!status_ok(ref_adamw_8bit_step<double>(zw, zm, zv, zs1, zs2, zg, 1, cfg), "AdamW 8-bit zero block")) { return; }
    expect(zs1[0] == 0.0 && zs2[0] == 0.0) << "zero blocks must have zero scale";
    expect(std::all_of(zm.begin(), zm.end(), [](int8_t q) { return q == 0; }) && std::all_of(zv.begin(), zv.end(), [](uint8_t q) { return q == 0; })) << "zero blocks must have zero codes";

    // FP32 public entry point with the same state and quantization contract.
    auto wd = w0;
    auto wf = cast_vector<float>(w0);
    vector<double> md1(blocks, 0.0), md2(blocks, 0.0);
    vector<float> mf1(blocks, 0.0f), mf2(blocks, 0.0f);
    vector<int8_t> mdq(N, 0), mfq(N, 0);
    vector<uint8_t> vdq(N, 0), vfq(N, 0);
    auto gf = cast_vector<float>(grad);
    RefAdamWConfig<float> cfgf;
    cfgf.lr = static_cast<float>(cfg.lr);
    cfgf.weight_decay = static_cast<float>(cfg.weight_decay);
    if (!status_ok(ref_adamw_8bit_step<double>(wd, mdq, vdq, md1, md2, grad, 1, cfg, 0.7), "AdamW 8-bit double wrapper ref")) { return; }
    if (!status_ok(ref_adamw_8bit_step<float>(wf, mfq, vfq, mf1, mf2, gf, 1, cfgf, 0.7f), "AdamW 8-bit FP32")) { return; }
    check_float(wf, wd, "AdamW 8-bit FP32 weights");
    check_float(mf1, md1, "AdamW 8-bit FP32 m1 scales");
    check_float(mf2, md2, "AdamW 8-bit FP32 m2 scales");
    expect(mfq == mdq && vfq == vdq) << "FP32/FP64 one-step quantization codes should agree";
}

void test_sgd() {
    constexpr size_t N = 7;
    Rng rng{177u};
    const auto w0 = random_vector<double>(N, rng, -0.8, 0.8);
    const auto grad = random_vector<double>(N, rng, -0.4, 0.4);
    for (const double wd : {0.0, 0.1}) {
        for (const bool nesterov : {false, true}) {
            RefSgdConfig<double> cfg;
            cfg.lr = 0.02;
            cfg.momentum = 0.9;
            cfg.weight_decay = wd;
            cfg.nesterov = nesterov;
            auto w = w0, expected = w0;
            vector<double> buf(N, 0.0), ebuf(N, 0.0);
            for (uint64_t step = 1; step <= 3; ++step) {
                if (!status_ok(ref_sgd_step<double>(w, buf, grad, step, cfg, 0.3), "SGD momentum step")) { return; }
                for (size_t i = 0; i < N; ++i) {
                    const double g = grad[i] * 0.3 + wd * expected[i];
                    ebuf[i] = step == 1u ? g : cfg.momentum * ebuf[i] + g;
                    const double update = nesterov ? g + cfg.momentum * ebuf[i] : ebuf[i];
                    expected[i] -= cfg.lr * update;
                    expect(std::abs(w[i] - expected[i]) < 2e-14 && std::abs(buf[i] - ebuf[i]) < 2e-14) << "SGD/Nesterov analytical mismatch";
                }
            }
        }
    }
    RefSgdConfig<double> plain;
    plain.lr = 0.1;
    auto w = w0;
    vector<double> buf(N, 0.0);
    if (!status_ok(ref_sgd_step<double>(w, buf, grad, 1, plain), "SGD no momentum")) { return; }
    bool plain_ok = true;
    for (size_t i = 0; i < N; ++i) { plain_ok = plain_ok && std::abs(w[i] - (w0[i] - 0.1 * grad[i])) < 2e-14; }
    expect(plain_ok) << "zero-momentum SGD must apply the plain gradient";

    RefSgdConfig<double> cfg;
    cfg.lr = 0.02;
    cfg.momentum = 0.9;
    cfg.weight_decay = 0.04;
    cfg.nesterov = true;
    auto wd = w0;
    vector<double> bd(N, 0.0);
    auto wf = cast_vector<float>(w0), gf = cast_vector<float>(grad);
    vector<float> bf(N, 0.0f);
    RefSgdConfig<float> cfgf;
    cfgf.lr = static_cast<float>(cfg.lr);
    cfgf.momentum = static_cast<float>(cfg.momentum);
    cfgf.weight_decay = static_cast<float>(cfg.weight_decay);
    cfgf.nesterov = true;
    for (uint64_t step = 1; step <= 3; ++step) {
        if (!status_ok(ref_sgd_step<double>(wd, bd, grad, step, cfg, 0.3), "SGD double consistency")) { return; }
        if (!status_ok(ref_sgd_step<float>(wf, bf, gf, step, cfgf, 0.3f), "SGD FP32")) { return; }
    }
    check_float(wf, wd, "SGD FP32 weights");
    check_float(bf, bd, "SGD FP32 momentum");
}

}// namespace

static auto test_qwen_train_ref_bwd_registration = [] {
    "qwen_ref_gemm_finite_diff"_test = [] { test_gemm(); };
    "qwen_ref_rmsnorm_finite_diff"_test = [] { test_rmsnorm(); };
    "qwen_ref_rope_finite_diff"_test = [] { test_rope(); };
    "qwen_ref_attn_prepare_finite_diff"_test = [] { test_attn_prepare(); };
    "qwen_ref_attn_gated_gqa_packed_finite_diff"_test = [] { test_attn_gated(); };
    "qwen_ref_gdn_conv_packed_finite_diff"_test = [] { test_gdn_conv(); };
    "qwen_ref_gdn_gates_master_param_finite_diff"_test = [] { test_gdn_gates(); };
    "qwen_ref_gdn_qk_norm_finite_diff"_test = [] { test_gdn_qk_norm(); };
    "qwen_ref_gdn_recurrent_packed_finite_diff"_test = [] { test_gdn_recurrent(); };
    "qwen_ref_gdn_gated_norm_finite_diff"_test = [] { test_gdn_gated_norm(); };
    "qwen_ref_swiglu_split_fused_finite_diff"_test = [] { test_swiglu(); };
    "qwen_ref_cross_entropy_finite_diff"_test = [] { test_cross_entropy(); };
    "qwen_ref_embedding_duplicates_finite_diff"_test = [] { test_embedding(); };
    "qwen_ref_grad_norm_optimizer_analytical"_test = [] {
        test_grad_norm();
        test_adamw();
        test_adamw_8bit();
        test_sgd();
    };
    return 0;
}();

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
}
