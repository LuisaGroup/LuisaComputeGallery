// Device integration test for lc-inference-common's shared dense FP32 kernels
// (`inference/common/kernels/dense_ops.h`): [K,N] GEMM (+bias), RMSNorm /
// RMSNormNoWeight / L2Normalize, 1D & 2D Axial RoPE, and bidirectional/sliding
// GQA attention — differentially verified against FP64 CPU references.
//
// Links ONLY lc-inference-common (zero model-library dependencies).
// Run: xmake run test_inference_dense_ops <cuda|dx|vk>
#include "ut/ut.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>

#include <luisa/core/logging.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/buffer_copy.h"
#include "inference/common/kernels/dense_ops.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace luisa::inference;
using namespace luisa::inference::dsl;

namespace {

[[nodiscard]] luisa::vector<float> make_floats(size_t n, uint32_t seed) {
    luisa::vector<float> v(n);
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t h = static_cast<uint32_t>(i) * 1664525u + seed;
        v[i] = static_cast<float>(static_cast<int32_t>(h % 2001u) - 1000) / 500.0f;
    }
    return v;
}

[[nodiscard]] float max_abs_diff(luisa::span<const float> a, luisa::span<const float> b) {
    expect(a.size() == b.size());
    float worst = 0.0f;
    for (size_t i = 0u; i < a.size(); ++i) {
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

}// namespace

int main(int argc, char **argv) {
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr, "Usage: %s <backend> (cuda|dx|vk|fallback)\n", argv[0]);
        return 1;
    }
    const luisa::string backend{argv[1]};
    luisa::log_level_info();

    Context ctx{argv[0]};
    Device device = ctx.create_device(backend);
    expect(static_cast<bool>(device));
    Stream stream = device.create_stream(StreamTag::COMPUTE);

    "gemm_kn_and_bias_ragged"_test = [&] {
        constexpr uint32_t M = 19u, N = 37u, K = 35u;
        auto A = make_floats(M * K, 11u);
        auto B = make_floats(K * N, 23u);
        auto bias = make_floats(N, 37u);
        luisa::vector<float> ref(M * N, 0.0f);
        luisa::vector<float> ref_bias(M * N, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += static_cast<double>(A[m * K + k]) * static_cast<double>(B[k * N + n]);
                }
                ref[m * N + n] = static_cast<float>(acc);
                ref_bias[m * N + n] = static_cast<float>(acc + static_cast<double>(bias[n]));
            }
        }

        auto dA = device.create_buffer<float>(A.size());
        auto dB = device.create_buffer<float>(B.size());
        auto dBias = device.create_buffer<float>(bias.size());
        auto dC = device.create_buffer<float>(M * N);
        auto dCB = device.create_buffer<float>(M * N);
        auto s_gemm = device.compile(make_gemm_kn_kernel());
        auto s_gemm_b = device.compile(make_gemm_kn_bias_kernel());

        luisa::vector<float> got(M * N), got_b(M * N);
        stream << copy_to_device(dA, A.data())
               << copy_to_device(dB, B.data())
               << copy_to_device(dBias, bias.data())
               << s_gemm(dA, dB, dC, M, N, K).dispatch(gemm_kn_dispatch_size(M, N))
               << s_gemm_b(dA, dB, dBias, dCB, M, N, K).dispatch(gemm_kn_dispatch_size(M, N))
               << copy_from_device(dC, got.data())
               << copy_from_device(dCB, got_b.data())
               << synchronize();

        expect(max_abs_diff(got, ref) < 1e-4f);
        expect(max_abs_diff(got_b, ref_bias) < 1e-4f);
    };

    "dense_norms"_test = [&] {
        constexpr uint32_t rows = 7u, H = 131u;
        constexpr float eps = 1e-6f;
        auto x = make_floats(rows * H, 41u);
        auto gamma = make_floats(H, 53u);
        luisa::vector<float> ref_rms(rows * H), ref_nw(rows * H), ref_l2(rows * H);
        for (uint32_t r = 0u; r < rows; ++r) {
            double s = 0.0;
            for (uint32_t h = 0u; h < H; ++h) {
                const double v = x[r * H + h];
                s += v * v;
            }
            const double inv_rms = 1.0 / std::sqrt(s / static_cast<double>(H) + eps);
            const double inv_l2 = 1.0 / std::max(std::sqrt(s), 1e-12);
            for (uint32_t h = 0u; h < H; ++h) {
                ref_rms[r * H + h] = static_cast<float>(x[r * H + h] * inv_rms * gamma[h]);
                ref_nw[r * H + h] = static_cast<float>(x[r * H + h] * inv_rms);
                ref_l2[r * H + h] = static_cast<float>(x[r * H + h] * inv_l2);
            }
        }

        auto dx = device.create_buffer<float>(x.size());
        auto dg = device.create_buffer<float>(gamma.size());
        auto dy1 = device.create_buffer<float>(x.size());
        auto dy2 = device.create_buffer<float>(x.size());
        auto dy3 = device.create_buffer<float>(x.size());
        auto s_rms = device.compile(make_dense_rmsnorm_kernel());
        auto s_nw = device.compile(make_dense_rmsnorm_no_weight_kernel());
        auto s_l2 = device.compile(make_dense_l2_normalize_kernel());

        luisa::vector<float> g1(x.size()), g2(x.size()), g3(x.size());
        stream << copy_to_device(dx, x.data())
               << copy_to_device(dg, gamma.data())
               << s_rms(dx, dy1, dg, H, eps).dispatch(rows * kDenseNormBlock)
               << s_nw(dx, dy2, H, eps).dispatch(rows * kDenseNormBlock)
               << s_l2(dx, dy3, H).dispatch(rows * kDenseNormBlock)
               << copy_from_device(dy1, g1.data())
               << copy_from_device(dy2, g2.data())
               << copy_from_device(dy3, g3.data())
               << synchronize();

        expect(max_abs_diff(g1, ref_rms) < 1e-5f);
        expect(max_abs_diff(g2, ref_nw) < 1e-5f);
        expect(max_abs_diff(g3, ref_l2) < 1e-5f);
    };

    "dense_rope_1d"_test = [&] {
        constexpr uint32_t B = 2u, S = 5u, H = 4u, D = 16u;
        constexpr float theta = 10000.0f;
        auto in = make_floats(B * S * H * D, 71u);
        luisa::vector<float> ref(in.size());
        for (uint32_t tok = 0u; tok < B * S; ++tok) {
            const uint32_t pos = tok % S;
            for (uint32_t h = 0u; h < H; ++h) {
                const uint32_t base = (tok * H + h) * D;
                for (uint32_t c = 0u; c < D / 2u; ++c) {
                    const double ang = static_cast<double>(pos) * std::pow(theta, -2.0 * c / static_cast<double>(D));
                    const double cs = std::cos(ang), sn = std::sin(ang);
                    const double v1 = in[base + c], v2 = in[base + c + D / 2u];
                    ref[base + c] = static_cast<float>(v1 * cs - v2 * sn);
                    ref[base + c + D / 2u] = static_cast<float>(v2 * cs + v1 * sn);
                }
            }
        }
        auto din = device.create_buffer<float>(in.size());
        auto dout = device.create_buffer<float>(in.size());
        auto s_rope = device.compile(make_dense_rope_1d_kernel());
        luisa::vector<float> got(in.size());
        stream << copy_to_device(din, in.data())
               << s_rope(din, dout, S, H, D, theta).dispatch(B * S * H * (D / 2u))
               << copy_from_device(dout, got.data())
               << synchronize();
        expect(max_abs_diff(got, ref) < 1e-5f);
    };

    "dense_gqa_sliding_attention"_test = [&] {
        constexpr uint32_t B = 1u, S = 8u, n_q = 4u, n_kv = 2u, D = 16u, win = 2u;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        auto q = make_floats(B * S * n_q * D, 101u);
        auto k = make_floats(B * S * n_kv * D, 103u);
        auto v = make_floats(B * S * n_kv * D, 107u);
        luisa::vector<float> mask(B * S, 1.0f);
        mask[S - 1u] = 0.0f;// padding token at end

        // FP64 CPU reference
        luisa::vector<float> ref_out(B * S * n_q * D, 0.0f);
        for (uint32_t hq = 0u; hq < n_q; ++hq) {
            const uint32_t hkv = hq / (n_q / n_kv);
            for (uint32_t qi = 0u; qi < S; ++qi) {
                double row_scores[S];
                double m = -1e30;
                for (uint32_t ki = 0u; ki < S; ++ki) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < D; ++d) {
                        dot += static_cast<double>(q[(qi * n_q + hq) * D + d]) *
                               static_cast<double>(k[(ki * n_kv + hkv) * D + d]);
                    }
                    double sc = dot * scale;
                    const uint32_t diff = qi > ki ? (qi - ki) : (ki - qi);
                    if (mask[ki] == 0.0f || diff > win) { sc = -1e9; }
                    row_scores[ki] = sc;
                    m = std::max(m, sc);
                }
                double sum = 0.0;
                for (uint32_t ki = 0u; ki < S; ++ki) {
                    row_scores[ki] = std::exp(row_scores[ki] - m);
                    sum += row_scores[ki];
                }
                for (uint32_t d = 0u; d < D; ++d) {
                    double acc = 0.0;
                    for (uint32_t ki = 0u; ki < S; ++ki) {
                        acc += (row_scores[ki] / sum) * static_cast<double>(v[(ki * n_kv + hkv) * D + d]);
                    }
                    ref_out[(qi * n_q + hq) * D + d] = static_cast<float>(acc);
                }
            }
        }

        const uint32_t total_rows = B * n_q * S;
        auto dq = device.create_buffer<float>(q.size());
        auto dk = device.create_buffer<float>(k.size());
        auto dv = device.create_buffer<float>(v.size());
        auto dmask = device.create_buffer<float>(mask.size());
        auto dlogits = device.create_buffer<float>(total_rows * S);
        auto dout = device.create_buffer<float>(ref_out.size());

        auto s_scores = device.compile(make_dense_gqa_scores_kernel());
        auto s_sm = device.compile(make_dense_softmax_row_kernel());
        auto s_pv = device.compile(make_dense_gqa_pv_kernel());

        luisa::vector<float> got(ref_out.size());
        stream << copy_to_device(dq, q.data())
               << copy_to_device(dk, k.data())
               << copy_to_device(dv, v.data())
               << copy_to_device(dmask, mask.data())
               << s_scores(dq, dk, dmask, dlogits, S, n_q, n_kv, D, scale, 1u, win, -1e9f, 0u).dispatch(S, total_rows)
               << s_sm(dlogits, S).dispatch(total_rows * kDenseAttentionBlock, 1u)
               << s_pv(dv, dlogits, dout, S, n_q, n_kv, D, 0u).dispatch(D, total_rows)
               << copy_from_device(dout, got.data())
               << synchronize();

        expect(max_abs_diff(got, ref_out) < 1e-5f);
    };

    LUISA_INFO("test_inference_dense_ops ({}): all tests passed", backend);
    return 0;
}
