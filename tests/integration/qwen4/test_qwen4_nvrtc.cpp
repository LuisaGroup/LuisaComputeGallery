// Test for src/qwen/qwen4 (Plan 03B): the CUDA native NVRTC operators of
// Qwen4NvrtcOps differentially tested against BOTH Qwen4DslOps and the FP64
// CPU oracles, plus the unified Qwen4BackendOps dual-mode dispatch.
//
// Explicit backend argv[1] (dx / vk / cuda); no skip, no fallback.
//
// On dx / vk (fail-closed contract):
// - Qwen4NvrtcOps::create and Qwen4BackendOps::create(device, cuda_nvrtc, ...)
//   BOTH return StatusCode::unsupported without crashing (never a silent DSL
//   fallback), and Qwen4BackendOps::create(device, dsl, ...) succeeds and
//   matches the FP64 oracle.
//
// On cuda (full differential parity):
// - embed_replicate4 / packed_gemv (M = 1, 2, 4, 7) / packed_gemm for ALL FOUR
//   weight formats: the tiled path (M = 1, 7) AND the mma.sync tensor-core
//   path (M = 16, 32, 65 with N = 128, K = 128), each vs the FP64 oracle and
//   vs Qwen4DslOps on the same buffers;
// - the fused single-CTA MoE expert kernel (M = 1, 2, 4 x I = 64, 512) vs the
//   unfused gate_up -> swiglu -> down chain (nvrtc AND dsl) and the FP64
//   oracle across all 4 formats;
// - HC branch RMSNorm (both conventions) + pre-mix + post-inject;
// - PLE kv_norm_gate + dilated_conv4_silu_add (chunked == full across 15
//   tokens, bit-for-bit);
// - GDN conv4+SiLU+L2norm (chunked == full bit-for-bit), gates, recurrent,
//   chunk-64 WY/UT (T = 70 ragged), sigmoid gated RMSNorm;
// - QSA prepare, KV append (f32 / bf16 / fp8, the packed appends bit-for-bit
//   vs qwen_kv_append_reference), compressed group update (chunked == full),
//   indexer score + top-K (10 > 4 AND 520 > 512), sparse GQA attention with
//   fused sigmoid(gate);
// - MoE router top-K, gather, SwiGLU, scatter-to-slots, reduce+shared, argmax;
// - Qwen4BackendOps parity: dsl vs cuda_nvrtc on the exact same buffers.

#include <cmath>
#include <cstring>

#include "qwen_device_test_utils.h"

#include "qwen4/qwen4_backend_ops.h"
#include "qwen4/qwen4_common.h"
#include "qwen4/qwen4_dsl_ops.h"
#include "qwen4/qwen4_ngram.h"
#include "qwen4/qwen4_nvrtc_ops.h"
#include "qwen4/qwen4_qsa_cache.h"
#include "qwen/kv_cache_layout.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace qwen_test;

namespace {

using compute::Buffer;
using compute::BufferView;
using compute::CommandList;
using compute::Device;
using compute::Stream;

[[nodiscard]] bool bit_equal(luisa::span<const float> a, luisa::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Host RNE FP32 -> BF16 -> FP32 (the exact rounding the tensor-core kernel
// applies to its operands at the shared-tile boundary).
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

struct PackedWeight {
    luisa::vector<uint32_t> words;
    luisa::vector<float> scales;
    luisa::vector<float> dequant;// [N, K]
};

PackedWeight pack_weight(const luisa::vector<float> &w, uint32_t N, uint32_t K,
                         Qwen4WeightFormat fmt, uint32_t group) {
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
    out.words.resize(words);
    out.scales.resize(scales);
    out.dequant.resize(elements);
    const auto ps = qwen4_pack_matrix_f32(w, K, N, fmt, group, out.words, out.scales);
    check(ps.ok(), "pack matrix");
    const auto ds = qwen4_dequant_matrix_f32(out.words, out.scales, K, N, fmt, group, out.dequant);
    check(ds.ok(), "dequant matrix");
    return out;
}

// The NVRTC + DSL ops pair over one format (differential testing on the exact
// same input buffers).
struct Pair {
    Qwen4NvrtcOps::Ptr nv;
    Qwen4DslOps::Ptr dsl;
    Pair(Device &dev, Qwen4WeightFormat fmt, uint32_t w4_group = 32u) {
        Qwen4DslOps::Config cfg;
        cfg.format = fmt;
        cfg.w4_group = w4_group;
        auto rn = Qwen4NvrtcOps::create(dev, cfg);
        check(rn.ok(), "Qwen4NvrtcOps::create",
              rn.ok() ? luisa::string{}
                      : luisa::string{rn.status.message} + " : " + rn.status.detail);
        if (rn.ok()) { nv = std::move(*rn.value); }
        auto rd = Qwen4DslOps::create(dev, cfg);
        check(rd.ok(), "Qwen4DslOps::create");
        if (rd.ok()) { dsl = std::move(*rd.value); }
    }
    explicit operator bool() const noexcept { return static_cast<bool>(nv) && static_cast<bool>(dsl); }
};

void test_weight_formats(Device &dev, Stream &stream) {
    constexpr uint32_t H = 128u, vocab = 64u;
    constexpr uint32_t K = 128u, N = 96u;
    Rng rng{0x3E16A4ull};
    for (const auto fmt : {Qwen4WeightFormat::bf16, Qwen4WeightFormat::fp8_e4m3,
                           Qwen4WeightFormat::q8_0, Qwen4WeightFormat::w4_a16}) {
        Pair ops(dev, fmt, 32u);
        if (!ops) { continue; }
        check(ops.nv->kernel_count() == 33u, "nvrtc kernel_count == 33");
        const char *fname = luisa::string{qwen4_weight_format_name(fmt)}.c_str();
        char label[192];
        // ---- embed_replicate4 ----
        {
            luisa::vector<float> table(vocab * H);
            rng.fill(table, -1.0f, 1.0f);
            auto packed = pack_weight(table, vocab, H, fmt, 32u);
            luisa::vector<uint32_t> ids(7u);
            for (auto &t : ids) { t = rng.next() % vocab; }
            auto ids_buf = upload(dev, stream, ids);
            auto table_buf = upload(dev, stream, packed.words);
            auto scales_buf = upload(dev, stream, packed.scales);
            auto X_nv = dev.create_buffer<float>(ids.size() * 4u * H);
            auto X_dsl = dev.create_buffer<float>(ids.size() * 4u * H);
            CommandList cmd;
            check(ops.nv->embed_replicate4(cmd, ids_buf.view(), table_buf.view(),
                                           scales_buf.view(), X_nv.view(),
                                           static_cast<uint32_t>(ids.size()), H, 4u, vocab)
                      .ok(),
                  "nvrtc embed dispatch");
            check(ops.dsl->embed_replicate4(cmd, ids_buf.view(), table_buf.view(),
                                            scales_buf.view(), X_dsl.view(),
                                            static_cast<uint32_t>(ids.size()), H, 4u, vocab)
                      .ok(),
                  "dsl embed dispatch");
            stream << cmd.commit() << compute::synchronize();
            luisa::vector<float> want(ids.size() * 4u * H);
            check(ref_qwen4_embed_replicate4(ids, packed.dequant, H, 4u, want).ok(),
                  "embed oracle");
            auto got_nv = download(stream, X_nv, want.size());
            std::snprintf(label, sizeof(label), "nvrtc embed_replicate4 [%s] vs oracle", fname);
            check_close(got_nv, want, 1e-5f, 1e-5f, label);
            std::snprintf(label, sizeof(label), "nvrtc embed_replicate4 [%s] vs dsl", fname);
            check_close(got_nv, download(stream, X_dsl, want.size()), 1e-6f, 1e-6f, label);
        }
        // ---- packed_gemv (tiled warp kernel) ----
        {
            luisa::vector<float> w(N * K);
            rng.fill(w, -1.0f, 1.0f);
            auto packed = pack_weight(w, N, K, fmt, 32u);
            auto w_buf = upload(dev, stream, packed.words);
            auto scales_buf = upload(dev, stream, packed.scales);
            for (const uint32_t M : {1u, 2u, 4u, 7u}) {
                luisa::vector<float> x(M * K), res(M * N);
                rng.fill(x, -1.0f, 1.0f);
                rng.fill(res, -1.0f, 1.0f);
                auto x_buf = upload(dev, stream, x);
                auto res_buf = upload(dev, stream, res);
                auto y_nv = dev.create_buffer<float>(M * N);
                auto y_dsl = dev.create_buffer<float>(M * N);
                CommandList cmd;
                check(ops.nv->packed_gemv(cmd, x_buf.view(), w_buf.view(), scales_buf.view(),
                                          y_nv.view(), M, N, K, res_buf.view())
                          .ok(),
                      "nvrtc gemv dispatch");
                check(ops.dsl->packed_gemv(cmd, x_buf.view(), w_buf.view(), scales_buf.view(),
                                           y_dsl.view(), M, N, K, res_buf.view())
                          .ok(),
                      "dsl gemv dispatch");
                stream << cmd.commit() << compute::synchronize();
                luisa::vector<float> want(M * N);
                check(ref_qwen4_matmul(x, M, K, packed.dequant, N, want, res).ok(),
                      "gemv oracle");
                auto got_nv = download(stream, y_nv, M * N);
                std::snprintf(label, sizeof(label), "nvrtc packed_gemv M=%u [%s] vs oracle", M,
                              fname);
                check_close(got_nv, want, 1e-4f, 1e-3f, label);
                std::snprintf(label, sizeof(label), "nvrtc packed_gemv M=%u [%s] vs dsl", M, fname);
                check_close(got_nv, download(stream, y_dsl, M * N), 1e-4f, 1e-3f, label);
            }
            // ---- packed_gemm: tiled path (M = 1, 7) ----
            for (const uint32_t M : {1u, 7u}) {
                luisa::vector<float> x(M * K);
                rng.fill(x, -1.0f, 1.0f);
                auto x_buf = upload(dev, stream, x);
                auto y_nv = dev.create_buffer<float>(M * N);
                auto y_dsl = dev.create_buffer<float>(M * N);
                CommandList cmd;
                check(ops.nv->packed_gemm(cmd, x_buf.view(), w_buf.view(), scales_buf.view(),
                                          y_nv.view(), M, N, K)
                          .ok(),
                      "nvrtc gemm tiled dispatch");
                check(ops.dsl->packed_gemm(cmd, x_buf.view(), w_buf.view(), scales_buf.view(),
                                           y_dsl.view(), M, N, K)
                          .ok(),
                      "dsl gemm dispatch");
                stream << cmd.commit() << compute::synchronize();
                luisa::vector<float> want(M * N);
                check(ref_qwen4_matmul(x, M, K, packed.dequant, N, want).ok(), "gemm oracle");
                auto got_nv = download(stream, y_nv, M * N);
                std::snprintf(label, sizeof(label), "nvrtc packed_gemm tiled M=%u [%s] vs oracle",
                              M, fname);
                check_close(got_nv, want, 1e-4f, 1e-3f, label);
                std::snprintf(label, sizeof(label), "nvrtc packed_gemm tiled M=%u [%s] vs dsl", M,
                              fname);
                check_close(got_nv, download(stream, y_dsl, M * N), 1e-4f, 1e-3f, label);
            }
        }
        // ---- packed_gemm: mma.sync tensor-core path (M = 16, 32, 65; N = 128, K = 128) ----
        {
            constexpr uint32_t NT = 128u;
            luisa::vector<float> w(NT * K);
            rng.fill(w, -1.0f, 1.0f);
            auto packed = pack_weight(w, NT, K, fmt, 32u);
            auto w_buf = upload(dev, stream, packed.words);
            auto scales_buf = upload(dev, stream, packed.scales);
            // BF16-rounded weights: the exact operands of the tensor-core kernel.
            luisa::vector<float> w_bf16(packed.dequant.size());
            for (size_t i = 0u; i < w_bf16.size(); ++i) {
                w_bf16[i] = bf16_round_host(packed.dequant[i]);
            }
            for (const uint32_t M : {16u, 32u, 65u}) {
                luisa::vector<float> x(M * K), res(M * NT);
                rng.fill(x, -1.0f, 1.0f);
                rng.fill(res, -1.0f, 1.0f);
                auto x_buf = upload(dev, stream, x);
                auto res_buf = upload(dev, stream, res);
                auto y_nv = dev.create_buffer<float>(M * NT);
                auto y_dsl = dev.create_buffer<float>(M * NT);
                CommandList cmd;
                check(ops.nv->packed_gemm(cmd, x_buf.view(), w_buf.view(), scales_buf.view(),
                                          y_nv.view(), M, NT, K, res_buf.view())
                          .ok(),
                      "nvrtc gemm tc dispatch");
                check(ops.dsl->packed_gemm(cmd, x_buf.view(), w_buf.view(), scales_buf.view(),
                                           y_dsl.view(), M, NT, K, res_buf.view())
                          .ok(),
                      "dsl gemm dispatch (tc shape)");
                stream << cmd.commit() << compute::synchronize();
                // Oracle on the BF16-rounded operands (the tc kernel rounds x
                // and the scaled weights to BF16 once at the tile boundary).
                luisa::vector<float> x_bf16(x.size());
                for (size_t i = 0u; i < x.size(); ++i) { x_bf16[i] = bf16_round_host(x[i]); }
                luisa::vector<float> want(M * NT);
                check(ref_qwen4_matmul(x_bf16, M, K, w_bf16, NT, want, res).ok(), "tc oracle");
                auto got_nv = download(stream, y_nv, M * NT);
                std::snprintf(label, sizeof(label), "nvrtc gemm tc M=%u [%s] vs bf16 oracle", M,
                              fname);
                check_close(got_nv, want, 1e-3f, 1e-3f, label);
                // Loose cross-check against the FP32-activation DSL kernel.
                std::snprintf(label, sizeof(label), "nvrtc gemm tc M=%u [%s] vs dsl", M, fname);
                check_close(got_nv, download(stream, y_dsl, M * NT), 0.3f, 5e-2f, label);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused single-CTA MoE expert kernel vs the unfused chain and the FP64 oracle.
// ---------------------------------------------------------------------------
void test_fused_moe_expert(Device &dev, Stream &stream) {
    constexpr uint32_t H = 128u;
    char label[192];
    for (const auto fmt : {Qwen4WeightFormat::bf16, Qwen4WeightFormat::fp8_e4m3,
                           Qwen4WeightFormat::q8_0, Qwen4WeightFormat::w4_a16}) {
        Pair ops(dev, fmt, 32u);
        if (!ops) { continue; }
        const char *fname = luisa::string{qwen4_weight_format_name(fmt)}.c_str();
        for (const uint32_t I : {64u, 512u}) {
            Rng rng{0xF05EDull + I * 7u + uint32_t(fmt)};
            luisa::vector<float> w_gu(2u * I * H), w_dn(H * I);
            rng.fill(w_gu, -0.5f, 0.5f);
            rng.fill(w_dn, -0.5f, 0.5f);
            auto gu = pack_weight(w_gu, 2u * I, H, fmt, 32u);
            auto dn = pack_weight(w_dn, H, I, fmt, 32u);
            auto gu_buf = upload(dev, stream, gu.words);
            auto gus_buf = upload(dev, stream, gu.scales);
            auto dn_buf = upload(dev, stream, dn.words);
            auto dns_buf = upload(dev, stream, dn.scales);
            for (const uint32_t M : {1u, 2u, 4u}) {
                luisa::vector<float> x(M * H);
                rng.fill(x, -1.0f, 1.0f);
                auto x_buf = upload(dev, stream, x);
                auto y_fused = dev.create_buffer<float>(M * H);
                auto y_chain = dev.create_buffer<float>(M * H);
                auto y_dsl = dev.create_buffer<float>(M * H);
                auto gateup_scratch = dev.create_buffer<float>(M * 2u * I);
                auto act_scratch = dev.create_buffer<float>(M * I);
                auto gateup_scratch2 = dev.create_buffer<float>(M * 2u * I);
                auto act_scratch2 = dev.create_buffer<float>(M * I);
                CommandList cmd;
                check(ops.nv->moe_expert_swiglu_down_fused(cmd, x_buf.view(), gu_buf.view(),
                                                            gus_buf.view(), dn_buf.view(),
                                                            dns_buf.view(), y_fused.view(), M, H,
                                                            I)
                          .ok(),
                      "nvrtc fused expert dispatch");
                check(ops.nv->moe_expert_forward(cmd, x_buf.view(), gu_buf.view(), gus_buf.view(),
                                                 dn_buf.view(), dns_buf.view(),
                                                 gateup_scratch.view(), act_scratch.view(),
                                                 y_chain.view(), M, H, I)
                          .ok(),
                      "nvrtc expert forward (fused path)");
                // Unfused DSL chain on the same buffers.
                check(ops.dsl->packed_gemv(cmd, x_buf.view(), gu_buf.view(), gus_buf.view(),
                                           gateup_scratch2.view(), M, 2u * I, H)
                          .ok(),
                      "dsl expert gate_up");
                check(ops.dsl->swiglu(cmd, gateup_scratch2.view(), act_scratch2.view(), M, I).ok(),
                      "dsl expert swiglu");
                check(ops.dsl->packed_gemv(cmd, act_scratch2.view(), dn_buf.view(), dns_buf.view(),
                                           y_dsl.view(), M, H, I)
                          .ok(),
                      "dsl expert down");
                stream << cmd.commit() << compute::synchronize();
                // FP64 oracle on the dequantized weights.
                luisa::vector<float> want(M * H);
                for (uint32_t m = 0u; m < M; ++m) {
                    luisa::vector<float> gate_up(2u * I), act(I), y(H);
                    check(ref_qwen4_matmul(luisa::span<const float>{x.data() + m * H, H}, 1u, H,
                                           gu.dequant, 2u * I, gate_up)
                              .ok(),
                          "expert oracle gate_up");
                    check(ref_qwen4_swiglu(gate_up, I, act).ok(), "expert oracle swiglu");
                    check(ref_qwen4_matmul(act, 1u, I, dn.dequant, H, y).ok(), "expert oracle down");
                    std::memcpy(want.data() + m * H, y.data(), H * sizeof(float));
                }
                auto got_fused = download(stream, y_fused, M * H);
                std::snprintf(label, sizeof(label), "fused expert M=%u I=%u [%s] vs oracle", M, I,
                              fname);
                check_close(got_fused, want, 1e-4f, 1e-3f, label);
                std::snprintf(label, sizeof(label), "fused expert M=%u I=%u [%s] forward==fused",
                              M, I, fname);
                check_exact(download(stream, y_chain, M * H), got_fused, label);
                std::snprintf(label, sizeof(label), "fused expert M=%u I=%u [%s] vs dsl chain", M,
                              I, fname);
                check_close(got_fused, download(stream, y_dsl, M * H), 1e-4f, 1e-3f, label);
            }
        }
    }
}

void test_hc(Device &dev, Stream &stream, Pair &ops) {
    constexpr uint32_t C = 4u, H = 128u, B = 32u, T = 9u;
    constexpr float eps = 1.0e-6f;
    const uint64_t sw = C * H;
    Rng rng{0x4C0FFEEull};
    luisa::vector<float> X(T * sw), w_norm(sw), w_down(B * sw), w_up(sw * B), w_inject(C * sw),
        y(T * H);
    rng.fill(X, -1.0f, 1.0f);
    rng.fill(w_norm, -0.2f, 0.2f);
    rng.fill(w_down, -0.3f, 0.3f);
    rng.fill(w_up, -0.3f, 0.3f);
    rng.fill(w_inject, -0.3f, 0.3f);
    rng.fill(y, -1.0f, 1.0f);
    auto X_buf = upload(dev, stream, X);
    auto wn_buf = upload(dev, stream, w_norm);
    auto wd_buf = upload(dev, stream, w_down);
    auto wu_buf = upload(dev, stream, w_up);
    auto wi_buf = upload(dev, stream, w_inject);
    auto y_buf = upload(dev, stream, y);
    char label[160];

    for (const auto conv : {Qwen4NormConvention::one_plus_w, Qwen4NormConvention::direct}) {
        const char *cname = luisa::string{qwen4_norm_convention_name(conv)}.c_str();
        auto norm_buf = dev.create_buffer<float>(T * sw);
        auto down_buf = dev.create_buffer<float>(T * B);
        auto r_buf = dev.create_buffer<float>(T * B);
        auto up_buf = dev.create_buffer<float>(T * sw);
        auto block_in_buf = dev.create_buffer<float>(T * H);
        auto inj_raw_buf = dev.create_buffer<float>(T * C);
        auto inj_buf = dev.create_buffer<float>(T * C);
        auto X_out_buf = dev.create_buffer<float>(T * sw);
        // The HC GEMMs run through the bf16 packed path of the SAME ops.
        auto down_packed = pack_weight(w_down, B, sw, Qwen4WeightFormat::bf16, 0u);
        auto up_packed = pack_weight(w_up, sw, B, Qwen4WeightFormat::bf16, 0u);
        auto inject_packed = pack_weight(w_inject, C, sw, Qwen4WeightFormat::bf16, 0u);
        auto downw_buf = upload(dev, stream, down_packed.words);
        auto upw_buf = upload(dev, stream, up_packed.words);
        auto injectw_buf = upload(dev, stream, inject_packed.words);
        auto dummy_scales = dev.create_buffer<float>(1u);
        CommandList cmd;
        check(ops.nv->hc_branch_rmsnorm(cmd, X_buf.view(), wn_buf.view(), norm_buf.view(), T, C, H,
                                        eps, conv)
                  .ok(),
              "nvrtc hc_branch_rmsnorm dispatch");
        check(ops.nv->packed_gemm(cmd, norm_buf.view(), downw_buf.view(), dummy_scales.view(),
                                  down_buf.view(), T, B, sw)
                  .ok(),
              "nvrtc hc down gemm");
        check(ops.nv->hc_silu_scale(cmd, down_buf.view(), r_buf.view(), T, B, C).ok(),
              "nvrtc hc_silu_scale dispatch");
        check(ops.nv->packed_gemm(cmd, r_buf.view(), upw_buf.view(), dummy_scales.view(),
                                  up_buf.view(), T, sw, B)
                  .ok(),
              "nvrtc hc up gemm");
        check(ops.nv->hc_gate_mix_avg(cmd, norm_buf.view(), up_buf.view(), block_in_buf.view(), T,
                                      C, H)
                  .ok(),
              "nvrtc hc_gate_mix_avg dispatch");
        check(ops.nv->packed_gemm(cmd, norm_buf.view(), injectw_buf.view(), dummy_scales.view(),
                                  inj_raw_buf.view(), T, C, sw)
                  .ok(),
              "nvrtc hc inject gemm");
        check(ops.nv->hc_scale_sigmoid2(cmd, inj_raw_buf.view(), inj_buf.view(), T, C).ok(),
              "nvrtc hc_scale_sigmoid2 dispatch");
        stream << X_out_buf.copy_from(X_buf) << compute::synchronize();
        check(ops.nv->hc_post_inject(cmd, X_out_buf.view(), y_buf.view(), inj_buf.view(), T, C, H)
                  .ok(),
              "nvrtc hc_post_inject dispatch");
        stream << cmd.commit() << compute::synchronize();

        luisa::vector<float> norm_ref(T * sw), block_in_ref(T * H), inj_ref(T * C), X_out_ref(T * sw);
        check(ref_qwen4_hc_branch_rmsnorm(X, w_norm, C, H, eps, conv, norm_ref).ok(),
              "hc norm oracle");
        check(ref_qwen4_hc_pre_mix(norm_ref, down_packed.dequant, up_packed.dequant,
                                   inject_packed.dequant, C, H, B, block_in_ref, inj_ref)
                  .ok(),
              "hc premix oracle");
        std::memcpy(X_out_ref.data(), X.data(), X.size() * sizeof(float));
        check(ref_qwen4_hc_post_inject(X_out_ref, y, inj_ref, C, H, X_out_ref).ok(),
              "hc postinject oracle");
        std::snprintf(label, sizeof(label), "nvrtc hc branch rmsnorm [%s]", cname);
        check_close(download(stream, norm_buf, T * sw), norm_ref, 1e-5f, 1e-4f, label);
        std::snprintf(label, sizeof(label), "nvrtc hc block_in [%s]", cname);
        check_close(download(stream, block_in_buf, T * H), block_in_ref, 1e-4f, 1e-3f, label);
        std::snprintf(label, sizeof(label), "nvrtc hc inject [%s]", cname);
        check_close(download(stream, inj_buf, T * C), inj_ref, 1e-4f, 1e-3f, label);
        std::snprintf(label, sizeof(label), "nvrtc hc post inject [%s]", cname);
        check_close(download(stream, X_out_buf, T * sw), X_out_ref, 1e-4f, 1e-3f, label);
    }
}

void test_ple(Device &dev, Stream &stream, Pair &ops) {
    const auto g = Qwen4Geometry::mock_small();
    const uint32_t C = g.hc_streams, H = g.hidden_size;
    const uint64_t sw = C * H;
    const uint32_t K = g.ple_conv_kernel, Dil = g.ple_conv_dilation;
    const uint64_t hist_len = uint64_t(K - 1u) * Dil;
    constexpr uint32_t T = 15u;// chunked (1, 2, 4, 8) == full
    constexpr float eps = 1.0e-6f;
    Rng rng{0x9E1Eull};
    luisa::vector<float> X(T * sw), K_in(T * sw), V(T * H), w_k(H), w_q(H), norm_w(sw),
        conv_w(sw * K), hist_in(hist_len * sw);
    rng.fill(X, -1.0f, 1.0f);
    rng.fill(K_in, -1.0f, 1.0f);
    rng.fill(V, -1.0f, 1.0f);
    rng.fill(w_k, -0.2f, 0.2f);
    rng.fill(w_q, -0.2f, 0.2f);
    rng.fill(norm_w, -0.2f, 0.2f);
    rng.fill(conv_w, -0.5f, 0.5f);
    rng.fill(hist_in, -1.0f, 1.0f);
    auto X_buf = upload(dev, stream, X);
    auto K_buf = upload(dev, stream, K_in);
    auto V_buf = upload(dev, stream, V);
    auto wk_buf = upload(dev, stream, w_k);
    auto wq_buf = upload(dev, stream, w_q);
    auto nw_buf = upload(dev, stream, norm_w);
    auto cw_buf = upload(dev, stream, conv_w);
    auto gv_buf = dev.create_buffer<float>(T * sw);
    auto hist_out_buf = dev.create_buffer<float>(hist_len * sw);
    auto hist_buf = upload(dev, stream, hist_in);
    {
        CommandList cmd;
        check(ops.nv->ple_kv_norm_gate(cmd, X_buf.view(), K_buf.view(), V_buf.view(), wk_buf.view(),
                                       wq_buf.view(), gv_buf.view(), T, C, H, eps,
                                       Qwen4NormConvention::one_plus_w)
                  .ok(),
              "nvrtc ple kv norm gate dispatch");
        check(ops.nv->ple_dilated_conv4_silu_add(cmd, gv_buf.view(), nw_buf.view(), cw_buf.view(),
                                                 hist_buf.view(), X_buf.view(),
                                                 hist_out_buf.view(), T, C, H, K, Dil, eps,
                                                 Qwen4NormConvention::one_plus_w)
                  .ok(),
              "nvrtc ple dilated conv dispatch");
        stream << cmd.commit() << compute::synchronize();
    }
    luisa::vector<float> gv_ref(T * sw), X_ref(X), hist_ref(hist_len * sw);
    check(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::one_plus_w, X, K_in, V, w_k, w_q,
                                     gv_ref)
              .ok(),
          "ple gate oracle");
    check(ref_qwen4_ple_dilated_conv4_silu_add(g, eps, Qwen4NormConvention::one_plus_w, gv_ref,
                                               norm_w, conv_w, hist_in, X_ref, hist_ref)
              .ok(),
          "ple conv oracle");
    check_close(download(stream, gv_buf, T * sw), gv_ref, 1e-5f, 1e-4f, "nvrtc ple kv norm gate");
    auto X_full = download(stream, X_buf, T * sw);
    check_close(X_full, X_ref, 1e-5f, 1e-4f, "nvrtc ple dilated conv X");
    check_close(download(stream, hist_out_buf, hist_len * sw), hist_ref, 1e-5f, 1e-4f,
                "nvrtc ple dilated conv history");

    // Chunked (1, 2, 4, 8) == full, bit-for-bit.
    auto Xc_buf = upload(dev, stream, X);
    auto hist_a = upload(dev, stream, hist_in);
    auto hist_b = dev.create_buffer<float>(hist_len * sw);
    uint32_t t0 = 0u;
    bool flip = false;
    Buffer<float> *last_hist = &hist_a;
    for (const uint32_t cs : {1u, 2u, 4u, 8u}) {
        auto &hin = flip ? hist_b : hist_a;
        auto &hout = flip ? hist_a : hist_b;
        CommandList cmd;
        check(ops.nv->ple_dilated_conv4_silu_add(cmd, gv_buf.view(t0 * sw, cs * sw), nw_buf.view(),
                                                 cw_buf.view(), hin.view(),
                                                 Xc_buf.view(t0 * sw, cs * sw), hout.view(), cs, C,
                                                 H, K, Dil, eps, Qwen4NormConvention::one_plus_w)
                  .ok(),
              "nvrtc ple conv chunk dispatch");
        stream << cmd.commit() << compute::synchronize();
        last_hist = &hout;
        flip = !flip;
        t0 += cs;
    }
    check(t0 == T, "ple chunk coverage");
    check_exact(download(stream, Xc_buf, T * sw), X_full, "nvrtc ple conv chunked X == full");
    auto hist_chunked = download(stream, *last_hist, hist_len * sw);
    check_exact(hist_chunked, download(stream, hist_out_buf, hist_len * sw),
                "nvrtc ple conv chunked history == full");
    check_close(hist_chunked, hist_ref, 1e-5f, 1e-4f, "nvrtc ple conv chunked history");
}

void test_gdn(Device &dev, Stream &stream, Pair &ops) {
    constexpr uint32_t qk = 2u, vh = 4u, D = 32u, KC = 4u, T = 70u;// 70 = ragged chunk tail
    constexpr float eps = 1.0e-6f;
    const uint64_t q_dim = qk * D, v_dim = vh * D, qkv = 2u * q_dim + v_dim;
    Rng rng{0x61D64ull};
    luisa::vector<float> qkv_in(T * qkv), conv_w(qkv * KC), hist_in((KC - 1u) * qkv), a(T * vh),
        b(T * vh), a_log(vh), dt_bias(vh), z(T * v_dim), out_w(D);
    rng.fill(qkv_in, -1.0f, 1.0f);
    rng.fill(conv_w, -0.5f, 0.5f);
    rng.fill(hist_in, -1.0f, 1.0f);
    rng.fill(a, -2.0f, 2.0f);
    rng.fill(b, -2.0f, 2.0f);
    rng.fill(a_log, -1.5f, -0.5f);
    rng.fill(dt_bias, -0.5f, 0.5f);
    rng.fill(z, -2.0f, 2.0f);
    rng.fill(out_w, 0.5f, 1.5f);

    auto qkv_buf = upload(dev, stream, qkv_in);
    auto convw_buf = upload(dev, stream, conv_w);
    auto hist_buf = upload(dev, stream, hist_in);
    auto a_buf = upload(dev, stream, a);
    auto b_buf = upload(dev, stream, b);
    auto alog_buf = upload(dev, stream, a_log);
    auto dtb_buf = upload(dev, stream, dt_bias);
    auto z_buf = upload(dev, stream, z);
    auto outw_buf = upload(dev, stream, out_w);
    auto q_buf = dev.create_buffer<float>(T * q_dim);
    auto k_buf = dev.create_buffer<float>(T * q_dim);
    auto v_buf = dev.create_buffer<float>(T * v_dim);
    auto beta_buf = dev.create_buffer<float>(T * vh);
    auto g_buf = dev.create_buffer<float>(T * vh);
    auto state_buf = dev.create_buffer<float>(vh * D * D);
    auto state2_buf = dev.create_buffer<float>(vh * D * D);
    auto out_buf = dev.create_buffer<float>(T * v_dim);
    auto out2_buf = dev.create_buffer<float>(T * v_dim);
    auto norm_out_buf = dev.create_buffer<float>(T * v_dim);
    auto w_scratch = dev.create_buffer<float>(T * v_dim);
    auto vnew_scratch = dev.create_buffer<float>(T * v_dim);
    {
        luisa::vector<float> zeros(vh * D * D, 0.0f);
        stream << state_buf.copy_from(luisa::span{zeros}) << state2_buf.copy_from(luisa::span{zeros})
               << compute::synchronize();
    }
    CommandList cmd;
    check(ops.nv->gdn_conv4_silu_l2norm(cmd, qkv_buf.view(), convw_buf.view(), hist_buf.view(),
                                        q_buf.view(), k_buf.view(), v_buf.view(), T, qk, vh, D, KC,
                                        eps)
              .ok(),
          "nvrtc gdn conv dispatch");
    check(ops.nv->gdn_gates(cmd, a_buf.view(), b_buf.view(), alog_buf.view(), dtb_buf.view(),
                            beta_buf.view(), g_buf.view(), T, vh)
              .ok(),
          "nvrtc gdn gates dispatch");
    check(ops.nv->gdn_recurrent(cmd, q_buf.view(), k_buf.view(), v_buf.view(), beta_buf.view(),
                                g_buf.view(), state_buf.view(), out_buf.view(), T, qk, vh, D)
              .ok(),
          "nvrtc gdn recurrent dispatch");
    check(ops.nv->gdn_chunk64_wy_ut(cmd, q_buf.view(), k_buf.view(), v_buf.view(), beta_buf.view(),
                                    g_buf.view(), state2_buf.view(), w_scratch.view(),
                                    vnew_scratch.view(), out2_buf.view(), T, qk, vh, D)
              .ok(),
          "nvrtc gdn chunk64 dispatch");
    check(ops.nv->gdn_sigmoid_gated_rmsnorm(cmd, out2_buf.view(), z_buf.view(), outw_buf.view(),
                                            norm_out_buf.view(), T, vh, D, eps)
              .ok(),
          "nvrtc gdn out norm dispatch");
    stream << cmd.commit() << compute::synchronize();

    luisa::vector<float> q_ref(T * q_dim), k_ref(T * q_dim), v_ref(T * v_dim),
        hist_ref((KC - 1u) * qkv), beta_ref(T * vh), g_ref(T * vh), state_ref(vh * D * D, 0.0f),
        out_ref(T * v_dim), state_ref2(vh * D * D, 0.0f), out_ref2(T * v_dim), norm_ref(T * v_dim);
    check(ref_qwen4_gdn_conv4_silu_l2norm(qkv_in, conv_w, hist_in, qk, vh, D, eps, q_ref, k_ref,
                                          v_ref, hist_ref)
              .ok(),
          "gdn conv oracle");
    check(ref_qwen4_gdn_gates(a, b, a_log, dt_bias, beta_ref, g_ref).ok(), "gdn gates oracle");
    check(ref_qwen4_gdn_recurrent(q_ref, k_ref, v_ref, beta_ref, g_ref, state_ref, qk, vh, D,
                                  out_ref)
              .ok(),
          "gdn recurrent oracle");
    check(ref_qwen4_gdn_chunk64_wy_ut(q_ref, k_ref, v_ref, beta_ref, g_ref, state_ref2, qk, vh, D,
                                      out_ref2)
              .ok(),
          "gdn chunk oracle");
    check(ref_qwen4_gdn_sigmoid_gated_rmsnorm(out_ref2, z, out_w, vh, D, eps, norm_ref).ok(),
          "gdn out norm oracle");

    check_close(download(stream, q_buf, T * q_dim), q_ref, 1e-5f, 1e-4f, "nvrtc gdn conv q");
    check_close(download(stream, k_buf, T * q_dim), k_ref, 1e-5f, 1e-4f, "nvrtc gdn conv k");
    check_close(download(stream, v_buf, T * v_dim), v_ref, 1e-5f, 1e-4f, "nvrtc gdn conv v");
    check_close(download(stream, beta_buf, T * vh), beta_ref, 1e-5f, 1e-4f, "nvrtc gdn beta");
    check_close(download(stream, g_buf, T * vh), g_ref, 1e-5f, 1e-4f, "nvrtc gdn g");
    check_close(download(stream, out_buf, T * v_dim), out_ref, 1e-4f, 1e-3f,
                "nvrtc gdn recurrent out");
    check_close(download(stream, state_buf, vh * D * D), state_ref, 1e-4f, 1e-3f,
                "nvrtc gdn recurrent state");
    check_close(download(stream, out2_buf, T * v_dim), out_ref, 1e-4f, 1e-3f,
                "nvrtc gdn chunk64 out vs recurrent oracle");
    check_close(download(stream, state2_buf, vh * D * D), state_ref, 1e-4f, 1e-3f,
                "nvrtc gdn chunk64 state vs recurrent oracle");
    check_close(download(stream, out2_buf, T * v_dim), out_ref2, 1e-4f, 1e-3f,
                "nvrtc gdn chunk64 out vs chunk oracle");
    check_close(download(stream, norm_out_buf, T * v_dim), norm_ref, 1e-4f, 1e-3f,
                "nvrtc gdn sigmoid gated rmsnorm");

    // Conv chunked (1, 4, 7, 16, 42) == full, bit-for-bit on device.
    {
        auto q_c = dev.create_buffer<float>(T * q_dim);
        auto k_c = dev.create_buffer<float>(T * q_dim);
        auto v_c = dev.create_buffer<float>(T * v_dim);
        auto hist_c = upload(dev, stream, hist_in);
        auto hist_next = dev.create_buffer<float>((KC - 1u) * qkv);
        uint32_t t0 = 0u;
        for (const uint32_t cs : {1u, 4u, 7u, 16u, 42u}) {
            CommandList ccmd;
            check(ops.nv->gdn_conv4_silu_l2norm(ccmd, qkv_buf.view(t0 * qkv, cs * qkv),
                                                convw_buf.view(), hist_c.view(),
                                                q_c.view(t0 * q_dim, cs * q_dim),
                                                k_c.view(t0 * q_dim, cs * q_dim),
                                                v_c.view(t0 * v_dim, cs * v_dim), cs, qk, vh, D, KC,
                                                eps)
                      .ok(),
                  "nvrtc gdn conv chunk dispatch");
            check(ops.nv->gdn_conv_ring_update(ccmd, qkv_buf.view(t0 * qkv, cs * qkv),
                                               hist_c.view(), hist_next.view(), cs, qkv, KC)
                      .ok(),
                  "nvrtc gdn ring update dispatch");
            stream << ccmd.commit() << compute::synchronize();
            stream << hist_c.copy_from(hist_next) << compute::synchronize();
            t0 += cs;
        }
        check(t0 == T, "nvrtc gdn conv chunk coverage");
        check_exact(download(stream, q_c, T * q_dim), download(stream, q_buf, T * q_dim),
                    "nvrtc gdn conv chunked q == full");
        check_exact(download(stream, k_c, T * q_dim), download(stream, k_buf, T * q_dim),
                    "nvrtc gdn conv chunked k == full");
        check_exact(download(stream, v_c, T * v_dim), download(stream, v_buf, T * v_dim),
                    "nvrtc gdn conv chunked v == full");
        check_exact(download(stream, hist_c, (KC - 1u) * qkv), hist_ref,
                    "nvrtc gdn conv chunked ring == full");
    }
    // DSL cross-check on the recurrent output (same inputs, same state start).
    {
        auto state3_buf = dev.create_buffer<float>(vh * D * D);
        auto out3_buf = dev.create_buffer<float>(T * v_dim);
        luisa::vector<float> zeros(vh * D * D, 0.0f);
        stream << state3_buf.copy_from(luisa::span{zeros}) << compute::synchronize();
        CommandList ccmd;
        check(ops.dsl->gdn_recurrent(ccmd, q_buf.view(), k_buf.view(), v_buf.view(),
                                     beta_buf.view(), g_buf.view(), state3_buf.view(),
                                     out3_buf.view(), T, qk, vh, D)
                  .ok(),
              "dsl gdn recurrent dispatch");
        stream << ccmd.commit() << compute::synchronize();
        check_close(download(stream, out_buf, T * v_dim), download(stream, out3_buf, T * v_dim),
                    1e-4f, 1e-3f, "nvrtc gdn recurrent vs dsl");
    }
}

// ---------------------------------------------------------------------------
// QSA end-to-end (f32 cache, chunked == full, top_k covers all) -- mirrors the
// DSL test's part A.
// ---------------------------------------------------------------------------
struct QsaInput {
    uint32_t T{0};
    luisa::vector<float> q_gate, k_in, v_in, idx_qk;
    luisa::vector<float> q_norm, k_norm, idx_q_norm, idx_k_norm;
};

QsaInput make_qsa_input(const Qwen4Geometry &g, uint32_t T, Rng &rng) {
    QsaInput in;
    in.T = T;
    const uint32_t qh = g.qsa_q_heads, kvh = g.qsa_kv_heads, D = g.qsa_head_dim;
    const uint32_t iqh = g.qsa_idx_q_heads, iD = g.qsa_idx_head_dim;
    in.q_gate.resize(T * 2u * qh * D);
    in.k_in.resize(T * kvh * D);
    in.v_in.resize(T * kvh * D);
    in.idx_qk.resize(T * (iqh + 1u) * iD);
    in.q_norm.resize(D);
    in.k_norm.resize(D);
    in.idx_q_norm.resize(iD);
    in.idx_k_norm.resize(iD);
    rng.fill(in.q_gate, -1.0f, 1.0f);
    rng.fill(in.k_in, -1.0f, 1.0f);
    rng.fill(in.v_in, -1.0f, 1.0f);
    rng.fill(in.idx_qk, -1.0f, 1.0f);
    rng.fill(in.q_norm, -0.2f, 0.2f);
    rng.fill(in.k_norm, -0.2f, 0.2f);
    rng.fill(in.idx_q_norm, -0.2f, 0.2f);
    rng.fill(in.idx_k_norm, -0.2f, 0.2f);
    return in;
}

struct QsaOracleResult {
    luisa::vector<float> q, gate, k, idx_q, idx_raw;
    luisa::vector<float> compressed;
    luisa::vector<float> tail;
    uint32_t tail_len{0}, group_start{0};
    luisa::vector<int32_t> selected;
    luisa::vector<float> attn;
};

QsaOracleResult qsa_oracle_pipeline(const Qwen4Geometry &g, const QsaInput &in, uint32_t pos0,
                                    uint32_t top_k_blocks) {
    const uint32_t qh = g.qsa_q_heads, kvh = g.qsa_kv_heads, D = g.qsa_head_dim;
    const uint32_t iqh = g.qsa_idx_q_heads, iD = g.qsa_idx_head_dim, bs = g.qsa_block_size;
    const uint32_t rope = g.qsa_rope_dims;
    const float theta = 1.0e7f, eps = 1.0e-6f;
    const uint32_t T = in.T;
    QsaOracleResult r;
    r.q.resize(T * qh * D);
    r.gate.resize(T * qh * D);
    r.k.resize(T * kvh * D);
    r.idx_q.resize(T * iqh * iD);
    r.idx_raw.resize(T * iD);
    check(ref_qwen4_qsa_prepare_qkv_idx(in.q_gate, in.k_in, in.idx_qk, in.q_norm, in.k_norm,
                                        in.idx_q_norm, pos0, qh, kvh, D, iqh, iD, rope, theta, eps,
                                        Qwen4NormConvention::one_plus_w, r.q, r.gate, r.k, r.idx_q,
                                        r.idx_raw)
              .ok(),
          "oracle qsa prepare");
    const uint32_t max_blocks = std::max(1u, (pos0 + T) / bs + 1u);
    r.compressed.assign(max_blocks * iD, 0.0f);
    r.tail.assign((bs - 1u) * iD, 0.0f);
    r.tail_len = 0u;
    r.group_start = 0u;
    check(ref_qwen4_qsa_compress_groups(r.idx_raw, r.tail, r.tail_len, r.group_start, in.idx_k_norm,
                                        r.compressed, bs, iD, rope, theta, eps,
                                        Qwen4NormConvention::one_plus_w)
              .ok(),
          "oracle qsa compress");
    const uint64_t max_selected = uint64_t(top_k_blocks) * bs + bs;
    const uint32_t row_stride = uint32_t(max_selected) + 1u;
    r.selected.assign(T * row_stride, -1);
    check(ref_qwen4_qsa_select_topk(r.idx_q, r.compressed, pos0, bs, top_k_blocks, iqh, iD,
                                    r.selected, row_stride)
              .ok(),
          "oracle qsa topk");
    r.attn.resize(T * qh * D);
    luisa::vector<float> k_cache((pos0 + T) * kvh * D, 0.0f), v_cache((pos0 + T) * kvh * D, 0.0f);
    std::memcpy(k_cache.data() + pos0 * kvh * D, r.k.data(), r.k.size() * sizeof(float));
    std::memcpy(v_cache.data() + pos0 * kvh * D, in.v_in.data(), in.v_in.size() * sizeof(float));
    check(ref_qwen4_qsa_sparse_attn(r.q, r.gate, k_cache, v_cache, r.selected, qh, kvh, D,
                                    uint32_t(max_selected), r.attn)
              .ok(),
          "oracle qsa attn");
    return r;
}

void test_qsa(Device &dev, Stream &stream, Pair &ops) {
    const auto g = Qwen4Geometry::mock_small();
    const uint32_t qh = g.qsa_q_heads, kvh = g.qsa_kv_heads, D = g.qsa_head_dim;
    const uint32_t iqh = g.qsa_idx_q_heads, iD = g.qsa_idx_head_dim, bs = g.qsa_block_size;
    const uint32_t rope = g.qsa_rope_dims;
    const float theta = 1.0e7f, eps = 1.0e-6f;

    constexpr uint32_t T = 13u, top_k = 4u, max_ctx = 64u;
    Rng rng{0xA5A0ull};
    auto in = make_qsa_input(g, T, rng);
    const uint64_t max_selected = uint64_t(top_k) * bs + bs;
    const uint32_t row_stride = uint32_t(max_selected) + 1u;

    auto run_device = [&](const luisa::vector<uint32_t> &chunks, Qwen4QsaCache &cache,
                          luisa::vector<float> &out_attn, luisa::vector<int32_t> &out_sel) {
        auto q_gate_buf = upload(dev, stream, in.q_gate);
        auto k_in_buf = upload(dev, stream, in.k_in);
        auto v_in_buf = upload(dev, stream, in.v_in);
        auto idx_qk_buf = upload(dev, stream, in.idx_qk);
        auto qn_buf = upload(dev, stream, in.q_norm);
        auto kn_buf = upload(dev, stream, in.k_norm);
        auto iqn_buf = upload(dev, stream, in.idx_q_norm);
        auto ikn_buf = upload(dev, stream, in.idx_k_norm);
        auto q_buf = dev.create_buffer<float>(T * qh * D);
        auto gate_buf = dev.create_buffer<float>(T * qh * D);
        auto k_buf = dev.create_buffer<float>(T * kvh * D);
        auto idx_q_buf = dev.create_buffer<float>(T * iqh * iD);
        auto idx_raw_buf = dev.create_buffer<float>(T * iD);
        auto scores_buf = dev.create_buffer<float>(T * ((max_ctx / bs) + 2u));
        auto sel_buf = dev.create_buffer<int>(T * row_stride);
        auto attn_buf = dev.create_buffer<float>(T * qh * D);
        check(cache.ensure_capacity(stream, max_ctx).ok(), "qsa ensure_capacity");
        uint32_t t0 = 0u;
        for (const uint32_t cs : chunks) {
            CommandList cmd;
            check(ops.nv->qsa_prepare_qkv_idx(cmd, q_gate_buf.view(t0 * 2u * qh * D, cs * 2u * qh * D),
                                              k_in_buf.view(t0 * kvh * D, cs * kvh * D),
                                              idx_qk_buf.view(t0 * (iqh + 1u) * iD, cs * (iqh + 1u) * iD),
                                              qn_buf.view(), kn_buf.view(), iqn_buf.view(),
                                              q_buf.view(t0 * qh * D, cs * qh * D),
                                              gate_buf.view(t0 * qh * D, cs * qh * D),
                                              k_buf.view(t0 * kvh * D, cs * kvh * D),
                                              idx_q_buf.view(t0 * iqh * iD, cs * iqh * iD),
                                              idx_raw_buf.view(t0 * iD, cs * iD), cs, t0, qh, kvh, D,
                                              iqh, iD, rope, theta, eps,
                                              Qwen4NormConvention::one_plus_w)
                      .ok(),
                  "nvrtc qsa prepare dispatch");
            check(ops.nv->qsa_kv_append(cmd, k_buf.view(t0 * kvh * D, cs * kvh * D),
                                        v_in_buf.view(t0 * kvh * D, cs * kvh * D), cache, 0u, t0,
                                        cs)
                      .ok(),
                  "nvrtc qsa kv append dispatch");
            check(ops.nv->qsa_idx_compress_groups(cmd, idx_raw_buf.view(t0 * iD, cs * iD), cache,
                                                  0u, ikn_buf.view(), cs, rope, theta, eps,
                                                  Qwen4NormConvention::one_plus_w)
                      .ok(),
                  "nvrtc qsa compress dispatch");
            check(ops.nv->qsa_idx_score_and_topk(
                      cmd, idx_q_buf.view(t0 * iqh * iD, cs * iqh * iD),
                      cache.compressed_k_view(0u),
                      scores_buf.view(t0 * ((max_ctx / bs) + 2u), cs * ((max_ctx / bs) + 2u)),
                      sel_buf.view(t0 * row_stride, cs * row_stride), cs, t0, (t0 + cs) / bs + 1u,
                      bs, top_k, iqh, iD, row_stride)
                      .ok(),
                  "nvrtc qsa score/topk dispatch");
            check(ops.nv->qsa_sparse_attn(cmd, q_buf.view(t0 * qh * D, cs * qh * D),
                                          gate_buf.view(t0 * qh * D, cs * qh * D), cache, 0u,
                                          sel_buf.view(t0 * row_stride, cs * row_stride),
                                          attn_buf.view(t0 * qh * D, cs * qh * D), cs, qh, kvh, D,
                                          uint32_t(max_selected), row_stride)
                      .ok(),
                  "nvrtc qsa sparse attn dispatch");
            stream << cmd.commit() << compute::synchronize();
            check(cache.advance(cs).ok(), "qsa advance");
            t0 += cs;
        }
        check(t0 == T, "qsa chunk coverage");
        out_attn = download(stream, attn_buf, T * qh * D);
        out_sel = download(stream, sel_buf, T * row_stride);
    };

    auto cache_full_r = Qwen4QsaCache::create(dev, stream, g, 1u, max_ctx);
    check(cache_full_r.ok(), "qsa cache create (full)");
    auto cache_chunk_r = Qwen4QsaCache::create(dev, stream, g, 1u, max_ctx);
    check(cache_chunk_r.ok(), "qsa cache create (chunk)");
    if (!cache_full_r.ok() || !cache_chunk_r.ok()) { return; }
    auto cache_full = std::move(*cache_full_r.value);
    auto cache_chunk = std::move(*cache_chunk_r.value);
    luisa::vector<float> attn_full, attn_chunk;
    luisa::vector<int32_t> sel_full, sel_chunk;
    run_device({T}, *cache_full, attn_full, sel_full);
    run_device({1u, 2u, 3u, 7u}, *cache_chunk, attn_chunk, sel_chunk);

    auto oracle = qsa_oracle_pipeline(g, in, 0u, top_k);
    check_exact(attn_chunk, attn_full, "nvrtc qsa chunked attn == full");
    {
        bool sel_same = sel_chunk.size() == sel_full.size();
        for (size_t i = 0u; sel_same && i < sel_chunk.size(); ++i) {
            sel_same = sel_chunk[i] == sel_full[i];
        }
        check(sel_same, "nvrtc qsa chunked selection == full");
    }
    check_close(attn_full, oracle.attn, 1e-4f, 1e-3f, "nvrtc qsa attn vs oracle");
    {
        bool sel_match = sel_full.size() == oracle.selected.size();
        for (size_t i = 0u; sel_match && i < sel_full.size(); ++i) {
            sel_match = sel_full[i] == oracle.selected[i];
        }
        check(sel_match, "nvrtc qsa selection == oracle");
    }
    // Sparse == dense causal (top_k covers all blocks here).
    {
        luisa::vector<float> dense(T * qh * D);
        luisa::vector<float> k_cache(T * kvh * D, 0.0f), v_cache(T * kvh * D, 0.0f);
        std::memcpy(k_cache.data(), oracle.k.data(), oracle.k.size() * sizeof(float));
        std::memcpy(v_cache.data(), in.v_in.data(), in.v_in.size() * sizeof(float));
        check(ref_qwen4_dense_causal_gqa_attn(oracle.q, oracle.gate, k_cache, v_cache, 0u, qh, kvh,
                                              D, dense)
                  .ok(),
              "dense oracle");
        check_close(attn_full, dense, 1e-4f, 1e-3f, "nvrtc qsa sparse == dense causal");
    }
    // compressed_k / tail vs oracle (written blocks only).
    {
        const uint32_t written = cache_full->compressed_blocks();
        check(written == 3u, "qsa written blocks");
        auto comp_dev = dev.create_buffer<float>(written * iD);
        auto tail_dev = dev.create_buffer<float>((bs - 1u) * iD);
        CommandList cmd;
        cmd << comp_dev.copy_from(cache_full->compressed_k_view(0u).subview(0u, written * iD))
            << tail_dev.copy_from(cache_full->raw_k_tail_view(0u));
        stream << cmd.commit() << compute::synchronize();
        check_close(download(stream, comp_dev, written * iD),
                    luisa::span<const float>{oracle.compressed.data(), written * iD}, 1e-5f, 1e-4f,
                    "nvrtc qsa compressed_k vs oracle");
        check_exact(download(stream, tail_dev, (bs - 1u) * iD), oracle.tail,
                    "nvrtc qsa raw tail vs oracle");
    }
}

void test_qsa_topk(Device &dev, Stream &stream, Pair &ops) {
    auto g_base = Qwen4Geometry::mock_small();
    g_base.max_context_native = 4096u;
    const uint32_t qh = g_base.qsa_q_heads, kvh = g_base.qsa_kv_heads, D = g_base.qsa_head_dim;
    const uint32_t iqh = g_base.qsa_idx_q_heads, iD = g_base.qsa_idx_head_dim;
    const uint32_t bs = g_base.qsa_block_size, rope = g_base.qsa_rope_dims;
    const float theta = 1.0e7f, eps = 1.0e-6f;
    char label[192];

    struct Case {
        uint32_t total_tokens;
        uint32_t query_begin;
        uint32_t top_k;
        uint32_t max_ctx;
        const char *name;
    };
    const Case cases[2] = {
        {40u, 37u, 4u, 64u, "topk 10 blocks > 4"},
        {2084u, 2080u, 512u, 4096u, "topk 520 blocks > 512"},
    };
    for (const auto &tc : cases) {
        Rng rng{0x709C00ull + tc.total_tokens};
        auto in = make_qsa_input(g_base, tc.total_tokens, rng);
        const uint32_t T = tc.total_tokens;
        const uint32_t Q = T - tc.query_begin;
        const uint64_t max_selected = uint64_t(tc.top_k) * bs + bs;
        const uint32_t row_stride = uint32_t(max_selected) + 1u;

        auto cache_r = Qwen4QsaCache::create(dev, stream, g_base, 1u, tc.max_ctx);
        check(cache_r.ok(), "qsa topk cache create");
        if (!cache_r.ok()) { continue; }
        auto cache = std::move(*cache_r.value);
        check(cache->ensure_capacity(stream, tc.max_ctx).ok(), "qsa topk ensure_capacity");

        auto q_gate_buf = upload(dev, stream, in.q_gate);
        auto k_in_buf = upload(dev, stream, in.k_in);
        auto v_in_buf = upload(dev, stream, in.v_in);
        auto idx_qk_buf = upload(dev, stream, in.idx_qk);
        auto qn_buf = upload(dev, stream, in.q_norm);
        auto kn_buf = upload(dev, stream, in.k_norm);
        auto iqn_buf = upload(dev, stream, in.idx_q_norm);
        auto ikn_buf = upload(dev, stream, in.idx_k_norm);
        auto q_buf = dev.create_buffer<float>(T * qh * D);
        auto gate_buf = dev.create_buffer<float>(T * qh * D);
        auto k_buf = dev.create_buffer<float>(T * kvh * D);
        auto idx_q_buf = dev.create_buffer<float>(T * iqh * iD);
        auto idx_raw_buf = dev.create_buffer<float>(T * iD);
        {
            CommandList cmd;
            check(ops.nv->qsa_prepare_qkv_idx(cmd, q_gate_buf.view(), k_in_buf.view(),
                                              idx_qk_buf.view(), qn_buf.view(), kn_buf.view(),
                                              iqn_buf.view(), q_buf.view(), gate_buf.view(),
                                              k_buf.view(), idx_q_buf.view(), idx_raw_buf.view(), T,
                                              0u, qh, kvh, D, iqh, iD, rope, theta, eps,
                                              Qwen4NormConvention::one_plus_w)
                      .ok(),
                  "nvrtc qsa topk prepare");
            check(ops.nv->qsa_kv_append(cmd, k_buf.view(), v_in_buf.view(), *cache, 0u, 0u, T).ok(),
                  "nvrtc qsa topk kv append");
            check(ops.nv->qsa_idx_compress_groups(cmd, idx_raw_buf.view(), *cache, 0u,
                                                  ikn_buf.view(), T, rope, theta, eps,
                                                  Qwen4NormConvention::one_plus_w)
                      .ok(),
                  "nvrtc qsa topk compress");
            stream << cmd.commit() << compute::synchronize();
            check(cache->advance(T).ok(), "qsa topk advance");
        }
        const uint32_t score_stride = (T - 1u) / bs + 2u;
        auto scores_buf = dev.create_buffer<float>(Q * score_stride);
        auto sel_buf = dev.create_buffer<int>(Q * row_stride);
        auto attn_buf = dev.create_buffer<float>(Q * qh * D);
        {
            CommandList cmd;
            check(ops.nv->qsa_idx_score_and_topk(
                      cmd, idx_q_buf.view(tc.query_begin * iqh * iD, Q * iqh * iD),
                      cache->compressed_k_view(0u), scores_buf.view(), sel_buf.view(), Q,
                      tc.query_begin, cache->compressed_blocks(), bs, tc.top_k, iqh, iD, row_stride)
                      .ok(),
                  "nvrtc qsa topk score/select");
            check(ops.nv->qsa_sparse_attn(cmd, q_buf.view(tc.query_begin * qh * D, Q * qh * D),
                                          gate_buf.view(tc.query_begin * qh * D, Q * qh * D),
                                          *cache, 0u, sel_buf.view(), attn_buf.view(), Q, qh, kvh,
                                          D, uint32_t(max_selected), row_stride)
                      .ok(),
                  "nvrtc qsa topk attn");
            stream << cmd.commit() << compute::synchronize();
        }
        // Oracle on the full prefix.
        luisa::vector<float> q_ref(T * qh * D), gate_ref(T * qh * D), k_ref(T * kvh * D),
            idx_q_ref(T * iqh * iD), idx_raw_ref(T * iD);
        check(ref_qwen4_qsa_prepare_qkv_idx(in.q_gate, in.k_in, in.idx_qk, in.q_norm, in.k_norm,
                                            in.idx_q_norm, 0u, qh, kvh, D, iqh, iD, rope, theta,
                                            eps, Qwen4NormConvention::one_plus_w, q_ref, gate_ref,
                                            k_ref, idx_q_ref, idx_raw_ref)
                  .ok(),
              "qsa topk oracle prepare");
        luisa::vector<float> comp_ref(cache->max_blocks() * iD, 0.0f),
            tail_ref((bs - 1u) * iD, 0.0f);
        uint32_t tail_len = 0u, gsp = 0u;
        check(ref_qwen4_qsa_compress_groups(idx_raw_ref, tail_ref, tail_len, gsp, in.idx_k_norm,
                                            comp_ref, bs, iD, rope, theta, eps,
                                            Qwen4NormConvention::one_plus_w)
                  .ok(),
              "qsa topk oracle compress");
        luisa::vector<int32_t> sel_ref(Q * row_stride, -1);
        check(ref_qwen4_qsa_select_topk(
                  luisa::span<const float>{idx_q_ref.data() + tc.query_begin * iqh * iD,
                                           Q * iqh * iD},
                  luisa::span<const float>{comp_ref.data(),
                                           static_cast<size_t>(cache->compressed_blocks()) * iD},
                  tc.query_begin, bs, tc.top_k, iqh, iD, sel_ref, row_stride)
                  .ok(),
              "qsa topk oracle select");
        luisa::vector<float> attn_ref(Q * qh * D);
        luisa::vector<float> k_cache(T * kvh * D), v_cache(T * kvh * D);
        std::memcpy(k_cache.data(), k_ref.data(), k_ref.size() * sizeof(float));
        std::memcpy(v_cache.data(), in.v_in.data(), in.v_in.size() * sizeof(float));
        check(ref_qwen4_qsa_sparse_attn(
                  luisa::span<const float>{q_ref.data() + tc.query_begin * qh * D, Q * qh * D},
                  luisa::span<const float>{gate_ref.data() + tc.query_begin * qh * D, Q * qh * D},
                  k_cache, v_cache, sel_ref, qh, kvh, D, uint32_t(max_selected), attn_ref)
                  .ok(),
              "qsa topk oracle attn");
        const auto sel_dev = download(stream, sel_buf, Q * row_stride);
        bool sel_match = sel_dev.size() == sel_ref.size();
        size_t first_diff = 0u;
        for (size_t i = 0u; sel_match && i < sel_dev.size(); ++i) {
            if (sel_dev[i] != sel_ref[i]) {
                sel_match = false;
                first_diff = i;
            }
        }
        std::snprintf(label, sizeof(label), "nvrtc qsa selection exact: %s", tc.name);
        check(sel_match, label,
              sel_match ? luisa::string{}
                        : luisa::string{"first diff at "} + std::to_string(first_diff).c_str());
        std::snprintf(label, sizeof(label), "nvrtc qsa attn: %s", tc.name);
        check_close(download(stream, attn_buf, Q * qh * D), attn_ref, 1e-4f, 1e-3f, label);
    }
}

void test_qsa_kv_dtypes(Device &dev, Stream &stream, Pair &ops) {
    const auto g = Qwen4Geometry::mock_small();
    const uint32_t qh = g.qsa_q_heads, kvh = g.qsa_kv_heads, D = g.qsa_head_dim;
    const uint32_t iqh = g.qsa_idx_q_heads, iD = g.qsa_idx_head_dim, bs = g.qsa_block_size;
    const uint32_t rope = g.qsa_rope_dims;
    const float theta = 1.0e7f, eps = 1.0e-6f;
    constexpr uint32_t T = 8u, top_k = 4u, max_ctx = 128u;

    for (const auto kv_dtype : {QwenKvDType::bf16, QwenKvDType::fp8_e4m3}) {
        const luisa::string dname_storage{qwen_kv_dtype_name(kv_dtype)};
        const char *dname = dname_storage.c_str();
        char label[192];
        Rng rng{0xC0FFEEull + uint32_t(kv_dtype)};
        auto in = make_qsa_input(g, T, rng);
        auto cache_r = Qwen4QsaCache::create(dev, stream, g, 1u, max_ctx, kv_dtype);
        check(cache_r.ok(), "qsa kv-dtype cache create");
        if (!cache_r.ok()) { continue; }
        auto cache = std::move(*cache_r.value);
        check(cache->ensure_capacity(stream, max_ctx).ok(), "qsa kv-dtype ensure_capacity");

        auto q_gate_buf = upload(dev, stream, in.q_gate);
        auto k_in_buf = upload(dev, stream, in.k_in);
        auto v_in_buf = upload(dev, stream, in.v_in);
        auto idx_qk_buf = upload(dev, stream, in.idx_qk);
        auto qn_buf = upload(dev, stream, in.q_norm);
        auto kn_buf = upload(dev, stream, in.k_norm);
        auto iqn_buf = upload(dev, stream, in.idx_q_norm);
        auto ikn_buf = upload(dev, stream, in.idx_k_norm);
        auto q_buf = dev.create_buffer<float>(T * qh * D);
        auto gate_buf = dev.create_buffer<float>(T * qh * D);
        auto k_buf = dev.create_buffer<float>(T * kvh * D);
        auto idx_q_buf = dev.create_buffer<float>(T * iqh * iD);
        auto idx_raw_buf = dev.create_buffer<float>(T * iD);
        {
            CommandList cmd;
            check(ops.nv->qsa_prepare_qkv_idx(cmd, q_gate_buf.view(), k_in_buf.view(),
                                              idx_qk_buf.view(), qn_buf.view(), kn_buf.view(),
                                              iqn_buf.view(), q_buf.view(), gate_buf.view(),
                                              k_buf.view(), idx_q_buf.view(), idx_raw_buf.view(), T,
                                              0u, qh, kvh, D, iqh, iD, rope, theta, eps,
                                              Qwen4NormConvention::one_plus_w)
                      .ok(),
                  "nvrtc qsa kv-dtype prepare");
            // Append the RAW k_in/v_in so the stored words can be validated
            // bit-for-bit against qwen_kv_append_reference.
            check(ops.nv->qsa_kv_append(cmd, k_in_buf.view(), v_in_buf.view(), *cache, 0u, 0u, T)
                      .ok(),
                  "nvrtc qsa kv-dtype append");
            check(ops.nv->qsa_idx_compress_groups(cmd, idx_raw_buf.view(), *cache, 0u,
                                                  ikn_buf.view(), T, rope, theta, eps,
                                                  Qwen4NormConvention::one_plus_w)
                      .ok(),
                  "nvrtc qsa kv-dtype compress");
            stream << cmd.commit() << compute::synchronize();
            check(cache->advance(T).ok(), "qsa kv-dtype advance");
        }
        // Validate the stored words + scales bit-for-bit against the reference.
        const auto &desc = cache->kv_allocator().layout_desc();
        const auto region_words = cache->kv_allocator().region_words();
        auto k_words_dev = dev.create_buffer<uint32_t>(region_words);
        auto v_words_dev = dev.create_buffer<uint32_t>(region_words);
        {
            CommandList cmd;
            cmd << k_words_dev.copy_from(cache->k_word_view(0u))
                << v_words_dev.copy_from(cache->v_word_view(0u));
            stream << cmd.commit() << compute::synchronize();
        }
        luisa::vector<uint32_t> k_words_ref(region_words, 0u), v_words_ref(region_words, 0u);
        luisa::vector<float> k_scales_ref(desc.scale_count, 0.0f),
            v_scales_ref(desc.scale_count, 0.0f);
        check(qwen_kv_append_reference(desc, in.k_in, 0u, T, k_scales_ref, k_words_ref).ok(),
              "kv append reference K");
        check(qwen_kv_append_reference(desc, in.v_in, 0u, T, v_scales_ref, v_words_ref).ok(),
              "kv append reference V");
        const auto k_words_got = download(stream, k_words_dev, region_words);
        const auto v_words_got = download(stream, v_words_dev, region_words);
        bool k_ok = k_words_got.size() == region_words;
        bool v_ok = v_words_got.size() == region_words;
        for (uint32_t h = 0u; h < kvh; ++h) {
            const uint64_t base_word = desc.word_index(desc.code_index(h, 0u, 0u));
            const uint64_t n_words =
                static_cast<uint64_t>(T) * desc.head_dim / desc.elements_per_word();
            for (uint64_t i = 0u; i < n_words; ++i) {
                if (k_words_got[base_word + i] != k_words_ref[base_word + i]) { k_ok = false; }
                if (v_words_got[base_word + i] != v_words_ref[base_word + i]) { v_ok = false; }
            }
        }
        std::snprintf(label, sizeof(label), "nvrtc qsa kv append words K [%s]", dname);
        check(k_ok, label);
        std::snprintf(label, sizeof(label), "nvrtc qsa kv append words V [%s]", dname);
        check(v_ok, label);
        if (desc.scaled()) {
            auto k_scales_dev = dev.create_buffer<float>(desc.scale_count);
            auto v_scales_dev = dev.create_buffer<float>(desc.scale_count);
            CommandList cmd;
            cmd << k_scales_dev.copy_from(cache->k_scale_view(0u))
                << v_scales_dev.copy_from(cache->v_scale_view(0u));
            stream << cmd.commit() << compute::synchronize();
            std::snprintf(label, sizeof(label), "nvrtc qsa kv scales K [%s]", dname);
            check_exact(download(stream, k_scales_dev, desc.scale_count), k_scales_ref, label);
            std::snprintf(label, sizeof(label), "nvrtc qsa kv scales V [%s]", dname);
            check_exact(download(stream, v_scales_dev, desc.scale_count), v_scales_ref, label);
        }
        // Attention over the quantized cache vs the FP64 oracle on the
        // dequantized values.
        const uint64_t max_selected = uint64_t(top_k) * bs + bs;
        const uint32_t row_stride = uint32_t(max_selected) + 1u;
        auto scores_buf = dev.create_buffer<float>(T * ((max_ctx / bs) + 2u));
        auto sel_buf = dev.create_buffer<int>(T * row_stride);
        auto attn_buf = dev.create_buffer<float>(T * qh * D);
        {
            CommandList cmd;
            check(ops.nv->qsa_idx_score_and_topk(cmd, idx_q_buf.view(),
                                                 cache->compressed_k_view(0u), scores_buf.view(),
                                                 sel_buf.view(), T, 0u, cache->compressed_blocks(),
                                                 bs, top_k, iqh, iD, row_stride)
                      .ok(),
                  "nvrtc qsa kv-dtype score/select");
            check(ops.nv->qsa_sparse_attn(cmd, q_buf.view(), gate_buf.view(), *cache, 0u,
                                          sel_buf.view(), attn_buf.view(), T, qh, kvh, D,
                                          uint32_t(max_selected), row_stride)
                      .ok(),
                  "nvrtc qsa kv-dtype attn");
            stream << cmd.commit() << compute::synchronize();
        }
        luisa::vector<float> k_dense(T * kvh * D), v_dense(T * kvh * D);
        for (uint32_t pos = 0u; pos < T; ++pos) {
            for (uint32_t h = 0u; h < kvh; ++h) {
                for (uint32_t c = 0u; c < D; ++c) {
                    const auto code = desc.code_index(h, pos, c);
                    const auto kword = k_words_ref[desc.word_index(code)];
                    const auto vword = v_words_ref[desc.word_index(code)];
                    const auto shift = desc.word_shift(code);
                    float kv, vv;
                    if (kv_dtype == QwenKvDType::bf16) {
                        kv = luisa::qwen::dsl::host_bf16_bits_to_f32(
                            uint16_t((kword >> shift) & 0xFFFFu));
                        vv = luisa::qwen::dsl::host_bf16_bits_to_f32(
                            uint16_t((vword >> shift) & 0xFFFFu));
                    } else {
                        const auto sc_k = k_scales_ref[desc.scale_index(h, pos)];
                        const auto sc_v = v_scales_ref[desc.scale_index(h, pos)];
                        kv = luisa::qwen::dsl::host_fp8_e4m3_bits_to_f32(
                                 uint8_t((kword >> shift) & 0xFFu)) *
                             sc_k;
                        vv = luisa::qwen::dsl::host_fp8_e4m3_bits_to_f32(
                                 uint8_t((vword >> shift) & 0xFFu)) *
                             sc_v;
                    }
                    k_dense[(pos * kvh + h) * D + c] = kv;
                    v_dense[(pos * kvh + h) * D + c] = vv;
                }
            }
        }
        luisa::vector<float> q_ref(T * qh * D), gate_ref(T * qh * D), k_ref(T * kvh * D),
            idx_q_ref(T * iqh * iD), idx_raw_ref(T * iD);
        check(ref_qwen4_qsa_prepare_qkv_idx(in.q_gate, in.k_in, in.idx_qk, in.q_norm, in.k_norm,
                                            in.idx_q_norm, 0u, qh, kvh, D, iqh, iD, rope, theta,
                                            eps, Qwen4NormConvention::one_plus_w, q_ref, gate_ref,
                                            k_ref, idx_q_ref, idx_raw_ref)
                  .ok(),
              "qsa kv-dtype oracle prepare");
        luisa::vector<float> comp_ref(cache->max_blocks() * iD, 0.0f),
            tail_ref((bs - 1u) * iD, 0.0f);
        uint32_t tail_len = 0u, gsp = 0u;
        check(ref_qwen4_qsa_compress_groups(idx_raw_ref, tail_ref, tail_len, gsp, in.idx_k_norm,
                                            comp_ref, bs, iD, rope, theta, eps,
                                            Qwen4NormConvention::one_plus_w)
                  .ok(),
              "qsa kv-dtype oracle compress");
        luisa::vector<int32_t> sel_ref(T * row_stride, -1);
        check(ref_qwen4_qsa_select_topk(
                  idx_q_ref,
                  luisa::span<const float>{comp_ref.data(),
                                           static_cast<size_t>(cache->compressed_blocks()) * iD},
                  0u, bs, top_k, iqh, iD, sel_ref, row_stride)
                  .ok(),
              "qsa kv-dtype oracle select");
        luisa::vector<float> attn_ref(T * qh * D);
        check(ref_qwen4_qsa_sparse_attn(q_ref, gate_ref, k_dense, v_dense, sel_ref, qh, kvh, D,
                                        uint32_t(max_selected), attn_ref)
                  .ok(),
              "qsa kv-dtype oracle attn");
        std::snprintf(label, sizeof(label), "nvrtc qsa sparse attn [%s kv]", dname);
        check_close(download(stream, attn_buf, T * qh * D), attn_ref, 1e-4f, 1e-3f, label);
    }
}

void test_moe(Device &dev, Stream &stream, Pair &ops) {
    constexpr uint32_t T = 5u, E = 4u, K = 2u, H = 64u, I = 32u, vocab = 257u, M = 4u;
    Rng rng{0x30E0ull};
    luisa::vector<float> logits(T * E);
    rng.fill(logits, -3.0f, 3.0f);
    logits[0u * E + 1u] = 2.0f;
    logits[0u * E + 2u] = 2.0f;
    auto logits_buf = upload(dev, stream, logits);
    auto idx_buf = dev.create_buffer<uint32_t>(T * K);
    auto w_buf = dev.create_buffer<float>(T * K);
    {
        CommandList cmd;
        check(ops.nv->moe_router_topk(cmd, logits_buf.view(), idx_buf.view(), w_buf.view(), T, E, K)
                  .ok(),
              "nvrtc moe router dispatch");
        stream << cmd.commit() << compute::synchronize();
    }
    luisa::vector<uint32_t> idx_ref(T * K);
    luisa::vector<float> w_ref(T * K);
    check(ref_qwen4_moe_router_topk(logits, E, K, idx_ref, w_ref).ok(), "moe router oracle");
    const auto idx_dev = download(stream, idx_buf, T * K);
    bool idx_match = idx_dev.size() == idx_ref.size();
    for (size_t i = 0u; idx_match && i < idx_dev.size(); ++i) { idx_match = idx_dev[i] == idx_ref[i]; }
    check(idx_match, "nvrtc moe router indices == oracle");
    check_close(download(stream, w_buf, T * K), w_ref, 1e-5f, 1e-4f, "nvrtc moe router weights");

    // Expert pipeline: x [T, H], per-expert gate_up [2I, H] / down [H, I].
    luisa::vector<float> x(T * H);
    rng.fill(x, -1.0f, 1.0f);
    luisa::vector<luisa::vector<float>> w_gate_up(E), w_down(E), w_gate_up_dq(E), w_down_dq(E);
    luisa::vector<luisa::vector<uint32_t>> gu_words(E), dn_words(E);
    luisa::vector<luisa::vector<float>> gu_scales(E), dn_scales(E);
    for (uint32_t e = 0u; e < E; ++e) {
        w_gate_up[e].resize(2u * I * H);
        w_down[e].resize(H * I);
        rng.fill(w_gate_up[e], -0.5f, 0.5f);
        rng.fill(w_down[e], -0.5f, 0.5f);
        auto p1 = pack_weight(w_gate_up[e], 2u * I, H, Qwen4WeightFormat::bf16, 0u);
        auto p2 = pack_weight(w_down[e], H, I, Qwen4WeightFormat::bf16, 0u);
        gu_words[e] = std::move(p1.words);
        gu_scales[e] = std::move(p1.scales);
        w_gate_up_dq[e] = std::move(p1.dequant);
        dn_words[e] = std::move(p2.words);
        dn_scales[e] = std::move(p2.scales);
        w_down_dq[e] = std::move(p2.dequant);
    }
    auto x_buf = upload(dev, stream, x);
    auto slot_outs_buf = dev.create_buffer<float>(T * K * H);
    {
        luisa::vector<float> zeros(T * K * H, 0.0f);
        stream << slot_outs_buf.copy_from(luisa::span{zeros}) << compute::synchronize();
    }
    auto shared_out_buf = dev.create_buffer<float>(T * H);
    auto gate_logit_buf = dev.create_buffer<float>(T);
    luisa::vector<float> shared_out(T * H), gate_logit(T);
    rng.fill(shared_out, -1.0f, 1.0f);
    rng.fill(gate_logit, -2.0f, 2.0f);
    stream << shared_out_buf.copy_from(luisa::span{shared_out})
           << gate_logit_buf.copy_from(luisa::span{gate_logit}) << compute::synchronize();
    auto final_buf = dev.create_buffer<float>(T * H);

    for (uint32_t e = 0u; e < E; ++e) {
        luisa::vector<uint32_t> perm, tok_ids, slot_ids;
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K; ++k) {
                if (idx_dev[t * K + k] == e) {
                    perm.push_back(t);
                    tok_ids.push_back(t);
                    slot_ids.push_back(k);
                }
            }
        }
        if (perm.empty()) { continue; }
        const uint32_t A = uint32_t(perm.size());
        auto perm_buf = upload(dev, stream, perm);
        auto tok_buf = upload(dev, stream, tok_ids);
        auto slot_buf = upload(dev, stream, slot_ids);
        auto gu_buf = upload(dev, stream, gu_words[e]);
        auto dn_buf = upload(dev, stream, dn_words[e]);
        auto dummy = dev.create_buffer<float>(1u);
        auto xg_buf = dev.create_buffer<float>(A * H);
        auto gateup_buf = dev.create_buffer<float>(A * 2u * I);
        auto act_buf = dev.create_buffer<float>(A * I);
        auto y_buf = dev.create_buffer<float>(A * H);
        CommandList cmd;
        check(ops.nv->moe_gather_tokens(cmd, x_buf.view(), perm_buf.view(), xg_buf.view(), A, H)
                  .ok(),
              "nvrtc moe gather dispatch");
        check(ops.nv->packed_gemm(cmd, xg_buf.view(), gu_buf.view(), dummy.view(),
                                  gateup_buf.view(), A, 2u * I, H)
                  .ok(),
              "nvrtc moe gate_up gemm");
        check(ops.nv->swiglu(cmd, gateup_buf.view(), act_buf.view(), A, I).ok(),
              "nvrtc moe swiglu dispatch");
        check(ops.nv->packed_gemm(cmd, act_buf.view(), dn_buf.view(), dummy.view(), y_buf.view(),
                                  A, H, I)
                  .ok(),
              "nvrtc moe down gemm");
        check(ops.nv->moe_scatter_to_slots(cmd, y_buf.view(), tok_buf.view(), slot_buf.view(),
                                           slot_outs_buf.view(), A, H, K)
                  .ok(),
              "nvrtc moe scatter dispatch");
        stream << cmd.commit() << compute::synchronize();
    }
    {
        CommandList cmd;
        check(ops.nv->moe_reduce_add_shared(cmd, slot_outs_buf.view(), w_buf.view(),
                                            shared_out_buf.view(), gate_logit_buf.view(),
                                            final_buf.view(), T, K, H)
                  .ok(),
              "nvrtc moe reduce dispatch");
        stream << cmd.commit() << compute::synchronize();
    }
    luisa::vector<float> slot_ref(T * K * H, 0.0f);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t e = idx_ref[t * K + k];
            luisa::vector<float> gate_up(2u * I), act(I), y(H);
            check(ref_qwen4_matmul(luisa::span<const float>{x.data() + t * H, H}, 1u, H,
                                   w_gate_up_dq[e], 2u * I, gate_up)
                      .ok(),
                  "moe oracle gate_up");
            check(ref_qwen4_swiglu(gate_up, I, act).ok(), "moe oracle swiglu");
            check(ref_qwen4_matmul(act, 1u, I, w_down_dq[e], H, y).ok(), "moe oracle down");
            for (uint32_t d = 0u; d < H; ++d) { slot_ref[(t * K + k) * H + d] = y[d]; }
        }
    }
    luisa::vector<float> final_ref(T * H);
    check(ref_qwen4_moe_reduce_add_shared(slot_ref, w_ref, shared_out, gate_logit, final_ref).ok(),
          "moe oracle reduce");
    check_close(download(stream, final_buf, T * H), final_ref, 1e-4f, 1e-3f,
                "nvrtc moe end-to-end vs oracle");

    // swiglu_split: separate gate/up tensors (the persistent shared-expert
    // projections), differential nvrtc vs dsl vs the host oracle.
    {
        constexpr uint32_t M3 = 37u, I3 = 96u;
        luisa::vector<float> gate(M3 * I3), up(M3 * I3), out_ref(M3 * I3);
        rng.fill(gate, -2.0f, 2.0f);
        rng.fill(up, -2.0f, 2.0f);
        auto gate_buf = upload(dev, stream, gate);
        auto up_buf = upload(dev, stream, up);
        auto out_nv = dev.create_buffer<float>(M3 * I3);
        auto out_dsl = dev.create_buffer<float>(M3 * I3);
        CommandList cmd;
        check(ops.nv->swiglu_split(cmd, gate_buf.view(), up_buf.view(), out_nv.view(), M3, I3)
                  .ok(),
              "nvrtc swiglu_split dispatch");
        check(ops.dsl->swiglu_split(cmd, gate_buf.view(), up_buf.view(), out_dsl.view(), M3, I3)
                  .ok(),
              "dsl swiglu_split dispatch");
        stream << cmd.commit() << compute::synchronize();
        for (size_t i = 0u; i < out_ref.size(); ++i) {
            const float g = gate[i];
            out_ref[i] = g / (1.0f + std::exp(-g)) * up[i];
        }
        check_close(download(stream, out_nv, M3 * I3), out_ref, 1e-5f, 1e-4f,
                    "nvrtc swiglu_split vs oracle");
        check_close(download(stream, out_dsl, M3 * I3), out_ref, 1e-5f, 1e-4f,
                    "dsl swiglu_split vs oracle");
    }

    // Argmax with an exact tie (lowest index wins).
    luisa::vector<float> logits2(M * vocab);
    rng.fill(logits2, -1.0f, 1.0f);
    logits2[0u * vocab + 100u] = 5.0f;
    logits2[0u * vocab + 200u] = 5.0f;
    logits2[1u * vocab + 42u] = 9.0f;
    auto logits2_buf = upload(dev, stream, logits2);
    auto am_buf = dev.create_buffer<uint32_t>(M);
    {
        CommandList cmd;
        check(ops.nv->argmax_f32(cmd, logits2_buf.view(), am_buf.view(), M, vocab).ok(),
              "nvrtc argmax dispatch");
        stream << cmd.commit() << compute::synchronize();
    }
    const auto am_dev = download(stream, am_buf, M);
    for (uint32_t m = 0u; m < M; ++m) {
        uint32_t best = 0u;
        for (uint32_t v = 1u; v < vocab; ++v) {
            if (logits2[m * vocab + v] > logits2[m * vocab + best]) { best = v; }
        }
        check(am_dev[m] == best, "nvrtc argmax == oracle (lowest-index tie-break)");
    }
    check(am_dev[0] == 100u, "nvrtc argmax tie-break lowest index");
}

// ---------------------------------------------------------------------------
// Qwen4BackendOps parity: dsl vs cuda_nvrtc on the exact same buffers.
// ---------------------------------------------------------------------------
void test_backend_parity(Device &dev, Stream &stream) {
    Qwen4DslOps::Config cfg;
    cfg.format = Qwen4WeightFormat::bf16;
    cfg.w4_group = 32u;
    auto rd = Qwen4BackendOps::create(dev, Qwen4KernelMode::dsl, cfg);
    check(rd.ok(), "backend ops dsl create");
    auto rn = Qwen4BackendOps::create(dev, Qwen4KernelMode::cuda_nvrtc, cfg);
    check(rn.ok(), "backend ops cuda_nvrtc create");
    if (!rd.ok() || !rn.ok()) { return; }
    auto dsl = std::move(*rd.value);
    auto nv = std::move(*rn.value);
    check(dsl->kernel_mode() == Qwen4KernelMode::dsl, "backend dsl kernel_mode");
    check(nv->kernel_mode() == Qwen4KernelMode::cuda_nvrtc, "backend nvrtc kernel_mode");
    check(dsl->weight_format() == nv->weight_format(), "backend weight_format parity");
    check(dsl->weight_group() == nv->weight_group(), "backend weight_group parity");
    check(nv->jit_compile_ms() > 0.0, "backend nvrtc jit_compile_ms > 0");

    constexpr uint32_t H = 128u, K = 128u, N = 96u, vocab = 64u, T = 5u;
    Rng rng{0xBA0C0ull};
    // embed + gemv + swiglu + hc_branch_rmsnorm through BOTH modes, same buffers.
    luisa::vector<float> table(vocab * H);
    rng.fill(table, -1.0f, 1.0f);
    auto packed = pack_weight(table, vocab, H, Qwen4WeightFormat::bf16, 0u);
    luisa::vector<uint32_t> ids(T);
    for (auto &t : ids) { t = rng.next() % vocab; }
    auto ids_buf = upload(dev, stream, ids);
    auto table_buf = upload(dev, stream, packed.words);
    auto scales_buf = upload(dev, stream, packed.scales);
    auto X_dsl = dev.create_buffer<float>(T * 4u * H);
    auto X_nv = dev.create_buffer<float>(T * 4u * H);
    CommandList cmd;
    check(dsl->embed_replicate4(cmd, ids_buf.view(), table_buf.view(), scales_buf.view(),
                                X_dsl.view(), T, H, 4u, vocab)
              .ok(),
          "backend dsl embed");
    check(nv->embed_replicate4(cmd, ids_buf.view(), table_buf.view(), scales_buf.view(),
                               X_nv.view(), T, H, 4u, vocab)
              .ok(),
          "backend nvrtc embed");
    stream << cmd.commit() << compute::synchronize();
    check_close(download(stream, X_nv, T * 4u * H), download(stream, X_dsl, T * 4u * H), 1e-6f,
                1e-6f, "backend parity embed dsl vs nvrtc");

    luisa::vector<float> w(N * K), x(2u * K);
    rng.fill(w, -1.0f, 1.0f);
    rng.fill(x, -1.0f, 1.0f);
    auto w2 = pack_weight(w, N, K, Qwen4WeightFormat::bf16, 0u);
    auto w_buf = upload(dev, stream, w2.words);
    auto x_buf = upload(dev, stream, x);
    auto dummy = dev.create_buffer<float>(1u);
    auto y_dsl = dev.create_buffer<float>(2u * N);
    auto y_nv = dev.create_buffer<float>(2u * N);
    CommandList cmd2;
    check(dsl->packed_gemv(cmd2, x_buf.view(), w_buf.view(), dummy.view(), y_dsl.view(), 2u, N, K)
              .ok(),
          "backend dsl gemv");
    check(nv->packed_gemv(cmd2, x_buf.view(), w_buf.view(), dummy.view(), y_nv.view(), 2u, N, K)
              .ok(),
          "backend nvrtc gemv");
    stream << cmd2.commit() << compute::synchronize();
    check_close(download(stream, y_nv, 2u * N), download(stream, y_dsl, 2u * N), 1e-4f, 1e-3f,
                "backend parity gemv dsl vs nvrtc");

    // moe_expert_forward through the unified dispatch (nvrtc takes the fused
    // kernel at M = 2, I = 64; dsl takes the 3-step chain).
    constexpr uint32_t I = 64u;
    luisa::vector<float> w_gu(2u * I * H), w_dn(H * I);
    rng.fill(w_gu, -0.5f, 0.5f);
    rng.fill(w_dn, -0.5f, 0.5f);
    auto gu = pack_weight(w_gu, 2u * I, H, Qwen4WeightFormat::bf16, 0u);
    auto dn = pack_weight(w_dn, H, I, Qwen4WeightFormat::bf16, 0u);
    auto gu_buf = upload(dev, stream, gu.words);
    auto dn_buf = upload(dev, stream, dn.words);
    luisa::vector<float> xe(2u * H);
    rng.fill(xe, -1.0f, 1.0f);
    auto xe_buf = upload(dev, stream, xe);
    auto ye_dsl = dev.create_buffer<float>(2u * H);
    auto ye_nv = dev.create_buffer<float>(2u * H);
    auto gu_s = dev.create_buffer<float>(2u * 2u * I);
    auto act_s = dev.create_buffer<float>(2u * I);
    CommandList cmd3;
    check(dsl->moe_expert_forward(cmd3, xe_buf.view(), gu_buf.view(), dummy.view(), dn_buf.view(),
                                  dummy.view(), gu_s.view(), act_s.view(), ye_dsl.view(), 2u, H, I)
              .ok(),
          "backend dsl expert forward");
    check(nv->moe_expert_forward(cmd3, xe_buf.view(), gu_buf.view(), dummy.view(), dn_buf.view(),
                                 dummy.view(), gu_s.view(), act_s.view(), ye_nv.view(), 2u, H, I)
              .ok(),
          "backend nvrtc expert forward");
    stream << cmd3.commit() << compute::synchronize();
    check_close(download(stream, ye_nv, 2u * H), download(stream, ye_dsl, 2u * H), 1e-4f, 1e-3f,
                "backend parity moe_expert_forward dsl chain vs nvrtc fused");
}

}// namespace

// ---------------------------------------------------------------------------
// Fail-closed checks (dx / vk): cuda_nvrtc is rejected with
// StatusCode::unsupported, and the DSL mode of Qwen4BackendOps works.
// ---------------------------------------------------------------------------
static void test_fail_closed(Device &dev, Stream &stream) {
    Qwen4DslOps::Config cfg;
    cfg.format = Qwen4WeightFormat::bf16;
    cfg.w4_group = 32u;
    {
        auto r = Qwen4NvrtcOps::create(dev, cfg);
        check(!r.ok(), "fail-closed: Qwen4NvrtcOps::create rejected on non-CUDA");
        check(!r.ok() && r.status.code == StatusCode::unsupported,
              "fail-closed: Qwen4NvrtcOps::create status is unsupported");
    }
    {
        auto r = Qwen4BackendOps::create(dev, Qwen4KernelMode::cuda_nvrtc, cfg);
        check(!r.ok(), "fail-closed: Qwen4BackendOps cuda_nvrtc rejected on non-CUDA");
        check(!r.ok() && r.status.code == StatusCode::unsupported,
              "fail-closed: Qwen4BackendOps cuda_nvrtc status is unsupported");
    }
    // The DSL mode of the unified dispatch works and matches the oracle.
    auto rb = Qwen4BackendOps::create(dev, Qwen4KernelMode::dsl, cfg);
    check(rb.ok(), "Qwen4BackendOps dsl create on non-CUDA");
    if (!rb.ok()) { return; }
    auto ops = std::move(*rb.value);
    check(ops->kernel_mode() == Qwen4KernelMode::dsl, "backend dsl kernel_mode");
    check(ops->weight_format() == Qwen4WeightFormat::bf16, "backend dsl weight_format");

    constexpr uint32_t H = 128u, vocab = 64u, T = 5u;
    Rng rng{0xFA11C105EDull};
    luisa::vector<float> table(vocab * H);
    rng.fill(table, -1.0f, 1.0f);
    auto packed = pack_weight(table, vocab, H, Qwen4WeightFormat::bf16, 0u);
    luisa::vector<uint32_t> ids(T);
    for (auto &t : ids) { t = rng.next() % vocab; }
    auto ids_buf = upload(dev, stream, ids);
    auto table_buf = upload(dev, stream, packed.words);
    auto scales_buf = upload(dev, stream, packed.scales);
    auto X_buf = dev.create_buffer<float>(T * 4u * H);
    CommandList cmd;
    check(ops->embed_replicate4(cmd, ids_buf.view(), table_buf.view(), scales_buf.view(),
                                X_buf.view(), T, H, 4u, vocab)
              .ok(),
          "backend dsl embed dispatch");
    // gemv through the unified dispatch.
    constexpr uint32_t K = 128u, N = 96u;
    luisa::vector<float> w(N * K), x(K);
    rng.fill(w, -1.0f, 1.0f);
    rng.fill(x, -1.0f, 1.0f);
    auto w2 = pack_weight(w, N, K, Qwen4WeightFormat::bf16, 0u);
    auto w_buf = upload(dev, stream, w2.words);
    auto x_buf = upload(dev, stream, x);
    auto dummy = dev.create_buffer<float>(1u);
    auto y_buf = dev.create_buffer<float>(N);
    check(ops->packed_gemv(cmd, x_buf.view(), w_buf.view(), dummy.view(), y_buf.view(), 1u, N, K)
              .ok(),
          "backend dsl gemv dispatch");
    stream << cmd.commit() << compute::synchronize();
    luisa::vector<float> want_X(T * 4u * H), want_y(N);
    check(ref_qwen4_embed_replicate4(ids, packed.dequant, H, 4u, want_X).ok(), "embed oracle");
    check(ref_qwen4_matmul(x, 1u, K, w2.dequant, N, want_y).ok(), "gemv oracle");
    check_close(download(stream, X_buf, want_X.size()), want_X, 1e-5f, 1e-5f,
                "backend dsl embed vs oracle");
    check_close(download(stream, y_buf, N), want_y, 1e-4f, 1e-3f, "backend dsl gemv vs oracle");
}

int main(int argc, char *argv[]) {
    unbuffered_output();
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr, "usage: %s <dx|vk|cuda>\n", argv[0]);
        return 2;
    }
    Context ctx{argv[0]};
    auto dev = ctx.create_device(argv[1]);
    if (!dev) {
        std::fprintf(stderr, "failed to create device for backend '%s'\n", argv[1]);
        return 2;
    }
    auto stream = dev.create_stream();
    const bool is_cuda = luisa::string_view{dev.backend_name()} == "cuda";
    std::printf("backend: %s\n", luisa::string(dev.backend_name()).c_str());

    if (!is_cuda) {
        // Fail-closed contract + the DSL mode of the unified dispatch.
        test_fail_closed(dev, stream);
        return summarize("qwen4 nvrtc (fail-closed)", argv[1]);
    }

    test_weight_formats(dev, stream);
    test_fused_moe_expert(dev, stream);
    {
        Pair ops(dev, Qwen4WeightFormat::bf16, 32u);
        if (ops) {
            test_hc(dev, stream, ops);
            test_ple(dev, stream, ops);
            test_gdn(dev, stream, ops);
            test_qsa(dev, stream, ops);
            test_qsa_topk(dev, stream, ops);
            test_qsa_kv_dtypes(dev, stream, ops);
            test_moe(dev, stream, ops);
        }
    }
    test_backend_parity(dev, stream);

    return summarize("qwen4 nvrtc", argv[1]);
}
