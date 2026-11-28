// Qwen M1b portable training operator device regression suite (Parts 1 and 2).
// Covers forward/backward operators, deterministic GDN recurrence and reductions,
// radix-segmented embedding, fused/chunked loss, and all portable optimizers on
// an explicitly selected backend. No checkpoint or native shader is required.
#include "qwen_device_test_utils.h"

#include "qwen/dsl_ops.h"
#include "train/kernels/kernels_act_bwd.h"
#include "train/kernels/kernels_attn_bwd.h"
#include "train/kernels/kernels_gemm_bwd.h"
#include "train/kernels/kernels_embed_bwd.h"
#include "train/kernels/kernels_gdn_bwd.h"
#include "train/kernels/kernels_loss.h"
#include "train/kernels/kernels_opt.h"
#include "train/kernels/kernels_norm_bwd.h"
#include "train/kernels/kernels_rope_bwd.h"
#include "train/reference/ref_qwen_bwd.h"
#include "train/loss.h"
#include "train/optimizer.h"

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <tuple>
#include <utility>

using namespace luisa;
using namespace luisa::compute;
using namespace qwen_test;
namespace kernels = luisa::qwen::train::kernels;
namespace ref = luisa::qwen::train::ref;
using luisa::qwen::dsl::QwenWeightFormat;
using luisa::qwen::dsl::host_decode_packed;
using luisa::qwen::dsl::host_f32_to_bf16_bits;
using luisa::qwen::dsl::host_pack_matrix;
using luisa::qwen::dsl::plan_qwen_threads;

namespace {

bool metrics(luisa::span<const float> got, luisa::span<const float> want,
             float max_abs_limit, float cosine_limit, const char *name) {
    if (got.size() != want.size()) {
        check(false, name, "size mismatch");
        return false;
    }
    double max_abs = 0.0;
    double dot = 0.0, got_sq = 0.0, want_sq = 0.0;
    size_t worst = 0u;
    bool finite = true;
    for (size_t i = 0u; i < got.size(); ++i) {
        const auto g = static_cast<double>(got[i]);
        const auto w = static_cast<double>(want[i]);
        if (!std::isfinite(g) || !std::isfinite(w)) { finite = false; }
        const auto error = std::abs(g - w);
        if (error > max_abs) {
            max_abs = error;
            worst = i;
        }
        dot += g * w;
        got_sq += g * g;
        want_sq += w * w;
    }
    double cosine = 1.0;
    if (got_sq > 0.0 || want_sq > 0.0) {
        cosine = got_sq > 0.0 && want_sq > 0.0 ? dot / std::sqrt(got_sq * want_sq) : 0.0;
    }
    const bool ok = finite && max_abs <= max_abs_limit && cosine >= cosine_limit;
    char detail[320];
    std::snprintf(detail, sizeof(detail),
                  "max_abs=%.9g (limit %.9g), cos=%.12g (limit %.12g), worst[%zu] got=%.9g want=%.9g",
                  max_abs, double(max_abs_limit), cosine, double(cosine_limit), worst,
                  got.empty() ? 0.0 : double(got[worst]), want.empty() ? 0.0 : double(want[worst]));
    check(ok, name, detail);
    return ok;
}

void status_ok(const luisa::qwen::Status &status, const char *name) {
    if (!status.ok()) { check(false, name, status.message); }
}

template<typename Dispatch>
void launch(Stream &stream, uint64_t thread_count, uint32_t block,
            const char *name, Dispatch &&dispatch) {
    auto plan = plan_qwen_threads(thread_count, block);
    if (!plan.ok()) {
        check(false, name, plan.status.message);
        return;
    }
    stream << dispatch(plan.value->total_x, plan.value->total_y);
}

constexpr uint32_t ceil_div(uint32_t x, uint32_t d) noexcept { return (x + d - 1u) / d; }

template<typename T>
luisa::vector<T> download_view(Stream &stream, BufferView<T> view) {
    luisa::vector<T> out(view.size());
    if (!out.empty()) { stream << view.copy_to(luisa::span{out}) << synchronize(); }
    return out;
}

luisa::vector<int32_t> packed_positions(uint32_t tokens, uint32_t period = 7u) {
    luisa::vector<int32_t> positions(tokens);
    for (uint32_t t = 0u; t < tokens; ++t) { positions[t] = static_cast<int32_t>(t % period); }
    return positions;
}

luisa::vector<int32_t> packed_docs(uint32_t tokens) {
    luisa::vector<int32_t> docs(tokens);
    for (uint32_t t = 0u; t < tokens; ++t) {
        docs[t] = t < 9u ? 10 : (t < 23u ? 20 : (t < 24u ? 30 : 40));
    }
    return docs;
}

void test_gemm(Device &dev, Stream &stream, Rng &rng) {
    auto fwd = dev.compile(kernels::make_train_gemm_f32_fwd_kernel(false));
    auto fwd_residual = dev.compile(kernels::make_train_gemm_f32_fwd_kernel(true));
    auto fwd_bf16 = dev.compile(kernels::make_train_gemm_bf16_fwd_kernel(false));
    auto dgrad = dev.compile(kernels::make_gemm_dgrad_f32_kernel());
    auto dgrad_bf16 = dev.compile(kernels::make_gemm_dgrad_bf16_kernel());
    auto wgrad = dev.compile(kernels::make_gemm_wgrad_f32_kernel());
    auto wgrad_partial = dev.compile(kernels::make_gemm_wgrad_split_m_partial_kernel());
    auto wgrad_reduce = dev.compile(kernels::make_gemm_wgrad_split_m_reduce_kernel());
    auto add = dev.compile(kernels::make_add_inplace_f32_kernel());
    auto dummy = dev.create_buffer<float>(1u);

    const uint32_t shapes[][3] = {{37u, 65u, 130u}, {32u, 2560u, 9216u}};
    for (const auto &shape : shapes) {
        const uint32_t M = shape[0], N = shape[1], K = shape[2];
        const bool model = M == 32u;
        const float bound = model ? 0.02f : 0.5f;
        luisa::vector<float> x(static_cast<size_t>(M) * K), w(static_cast<size_t>(N) * K);
        luisa::vector<float> dy(static_cast<size_t>(M) * N), residual(dy.size());
        rng.fill(x, -bound, bound);
        rng.fill(w, -bound, bound);
        rng.fill(dy, -bound, bound);
        rng.fill(residual, -bound, bound);
        luisa::vector<float> y_ref, y_plain_ref, dx_ref, dw_ref, dr_ref;
        status_ok(ref::ref_gemm_fwd<float>(x, w, residual, true, M, N, K, y_ref), "gemm fwd oracle");
        status_ok(ref::ref_gemm_fwd<float>(x, w, {}, false, M, N, K, y_plain_ref), "gemm plain oracle");
        status_ok(ref::ref_gemm_bwd<float>(x, w, dy, true, M, N, K, false,
                                           dx_ref, dw_ref, dr_ref), "gemm bwd oracle");
        auto bx = upload(dev, stream, x);
        auto bw = upload(dev, stream, w);
        auto bdy = upload(dev, stream, dy);
        auto br = upload(dev, stream, residual);
        auto by = dev.create_buffer<float>(dy.size());
        auto bdx = dev.create_buffer<float>(x.size());
        auto bdw = dev.create_buffer<float>(w.size());
        const uint32_t fwd_cb = ceil_div(N, 16u);
        const uint64_t fwd_threads = static_cast<uint64_t>(ceil_div(M, 16u)) * fwd_cb * 256u;
        launch(stream, fwd_threads, 256u, "gemm fwd plan", [&](uint xn, uint yn) {
            return fwd_residual(bx, bw, br, by, M, N, K, fwd_cb).dispatch(xn, yn);
        });
        char name[160];
        std::snprintf(name, sizeof(name), "gemm_f32_fwd residual M%u N%u K%u", M, N, K);
        metrics(download(stream, by, by.size()), y_ref, 1e-4f, 0.999999f, name);
        launch(stream, fwd_threads, 256u, "gemm plain plan", [&](uint xn, uint yn) {
            return fwd(bx, bw, dummy, by, M, N, K, fwd_cb).dispatch(xn, yn);
        });
        std::snprintf(name, sizeof(name), "gemm_f32_fwd plain M%u N%u K%u", M, N, K);
        metrics(download(stream, by, by.size()), y_plain_ref, 1e-4f, 0.999999f, name);

        const uint32_t out_cb = ceil_div(K, 16u);
        const uint64_t dx_threads = static_cast<uint64_t>(ceil_div(M, 16u)) * out_cb * 256u;
        launch(stream, dx_threads, 256u, "gemm dgrad plan", [&](uint xn, uint yn) {
            return dgrad(bdy, bw, bdx, M, N, K, out_cb, 0u).dispatch(xn, yn);
        });
        std::snprintf(name, sizeof(name), "gemm_dgrad_f32 M%u N%u K%u", M, N, K);
        metrics(download(stream, bdx, bdx.size()), dx_ref, 1e-4f, 0.999999f, name);
        launch(stream, dx_threads, 256u, "gemm dgrad accumulate plan", [&](uint xn, uint yn) {
            return dgrad(bdy, bw, bdx, M, N, K, out_cb, 1u).dispatch(xn, yn);
        });
        auto dx_twice = dx_ref;
        for (size_t i = 0u; i < dx_twice.size(); ++i) { dx_twice[i] += dx_ref[i]; }
        std::snprintf(name, sizeof(name), "gemm_dgrad_f32 accumulate M%u N%u K%u", M, N, K);
        metrics(download(stream, bdx, bdx.size()), dx_twice, 1e-4f, 0.999999f, name);

        const uint64_t dw_threads = static_cast<uint64_t>(ceil_div(N, 16u)) * out_cb * 256u;
        launch(stream, dw_threads, 256u, "gemm wgrad plan", [&](uint xn, uint yn) {
            return wgrad(bdy, bx, bdw, M, N, K, out_cb, 0u).dispatch(xn, yn);
        });
        std::snprintf(name, sizeof(name), "gemm_wgrad_f32 M%u N%u K%u", M, N, K);
        metrics(download(stream, bdw, bdw.size()), dw_ref, 1e-4f, 0.999999f, name);
        launch(stream, dw_threads, 256u, "gemm wgrad accumulate plan", [&](uint xn, uint yn) {
            return wgrad(bdy, bx, bdw, M, N, K, out_cb, 1u).dispatch(xn, yn);
        });
        auto dw_twice = dw_ref;
        for (size_t i = 0u; i < dw_twice.size(); ++i) { dw_twice[i] += dw_ref[i]; }
        std::snprintf(name, sizeof(name), "gemm_wgrad_f32 accumulate M%u N%u K%u", M, N, K);
        metrics(download(stream, bdw, bdw.size()), dw_twice, 1e-4f, 0.999999f, name);

        if (!model) {
            constexpr uint32_t split = 3u;
            const uint32_t rows_per_slice = ceil_div(M, split);
            auto partial = dev.create_buffer<float>(static_cast<size_t>(split) * N * K);
            const uint64_t tiles_per_slice = static_cast<uint64_t>(ceil_div(N, 16u)) * out_cb;
            launch(stream, split * tiles_per_slice * 256u, 256u, "gemm split partial plan", [&](uint xn, uint yn) {
                return wgrad_partial(bdy, bx, partial, M, N, K, split, rows_per_slice,
                                     out_cb, static_cast<uint32_t>(tiles_per_slice)).dispatch(xn, yn);
            });
            launch(stream, static_cast<uint64_t>(N) * K, 256u, "gemm split reduce plan", [&](uint xn, uint yn) {
                return wgrad_reduce(partial, bdw, N, K, split, 0u).dispatch(xn, yn);
            });
            metrics(download(stream, bdw, bdw.size()), dw_ref, 1e-4f, 0.999999f, "gemm_wgrad_split_m overwrite");
            launch(stream, static_cast<uint64_t>(N) * K, 256u, "gemm split reduce accumulate plan", [&](uint xn, uint yn) {
                return wgrad_reduce(partial, bdw, N, K, split, 1u).dispatch(xn, yn);
            });
            metrics(download(stream, bdw, bdw.size()), dw_twice, 1e-4f, 0.999999f, "gemm_wgrad_split_m accumulate");

            auto dr = dev.create_buffer<float>(dy.size());
            luisa::vector<float> zeros(dy.size(), 0.0f);
            stream << dr.copy_from(luisa::span{zeros}) << synchronize();
            launch(stream, dy.size(), 256u, "residual add plan", [&](uint xn, uint yn) {
                return add(dr, bdy, static_cast<uint32_t>(dy.size())).dispatch(xn, yn);
            });
            metrics(download(stream, dr, dr.size()), dr_ref, 1e-6f, 0.999999f, "gemm residual dR += dY");

            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            status_ok(host_pack_matrix(QwenWeightFormat::bf16, w, K, N, 0u, words, scales), "gemm BF16 pack");
            luisa::vector<float> decoded(w.size());
            for (size_t i = 0u; i < w.size(); ++i) {
                decoded[i] = host_decode_packed(QwenWeightFormat::bf16, words, {}, K, 0u, i);
            }
            luisa::vector<float> bf_y_ref, bf_dx_ref, bf_dw_ref, bf_dr_ref;
            status_ok(ref::ref_gemm_fwd<float>(x, decoded, {}, false, M, N, K, bf_y_ref), "gemm BF16 fwd oracle");
            status_ok(ref::ref_gemm_bwd<float>(x, decoded, dy, false, M, N, K, false,
                                               bf_dx_ref, bf_dw_ref, bf_dr_ref), "gemm BF16 bwd oracle");
            auto bwords = upload(dev, stream, words);
            launch(stream, fwd_threads, 256u, "gemm BF16 fwd plan", [&](uint xn, uint yn) {
                return fwd_bf16(bx, bwords, dummy, by, M, N, K, fwd_cb).dispatch(xn, yn);
            });
            metrics(download(stream, by, by.size()), bf_y_ref, 1e-4f, 0.999999f, "gemm_bf16_fwd decoded weights");
            launch(stream, dx_threads, 256u, "gemm BF16 dgrad plan", [&](uint xn, uint yn) {
                return dgrad_bf16(bdy, bwords, bdx, M, N, K, out_cb, 0u).dispatch(xn, yn);
            });
            metrics(download(stream, bdx, bdx.size()), bf_dx_ref, 1e-4f, 0.999999f, "gemm_dgrad_bf16 decoded weights");
        }
    }
}

void test_rmsnorm(Device &dev, Stream &stream, Rng &rng) {
    auto dx_plain = dev.compile(kernels::make_rmsnorm_dx_bwd_kernel(false));
    auto dx_dsum = dev.compile(kernels::make_rmsnorm_dx_bwd_kernel(true));
    auto partial_kernel = dev.compile(kernels::make_rmsnorm_dw_partial_kernel());
    auto reduce_kernel = dev.compile(kernels::make_rmsnorm_dw_reduce_kernel());
    auto dummy = dev.create_buffer<float>(1u);
    for (uint32_t dim : {128u, 256u, 2560u}) {
        for (uint32_t rows : {1u, 17u, 128u}) {
            for (uint32_t with_dsum = 0u; with_dsum < 2u; ++with_dsum) {
                const size_t count = static_cast<size_t>(rows) * dim;
                luisa::vector<float> x(count), dy(count), dsum(count), w(dim);
                rng.fill(x, -0.25f, 0.25f);
                rng.fill(dy, -0.25f, 0.25f);
                rng.fill(dsum, -0.25f, 0.25f);
                rng.fill(w, 0.5f, 1.5f);
                luisa::vector<float> dx_ref, dr_ref, dw_ref;
                status_ok(ref::ref_rmsnorm_bwd<float>(x, w, {}, dy, with_dsum ? dsum : luisa::vector<float>{},
                                                       false, rows, dim, 1e-6f, false, dx_ref, dr_ref, dw_ref),
                          "rmsnorm oracle");
                auto bx = upload(dev, stream, x);
                auto bw = upload(dev, stream, w);
                auto bdy = upload(dev, stream, dy);
                auto bds = upload(dev, stream, dsum);
                auto bdx = dev.create_buffer<float>(count);
                auto brstd = dev.create_buffer<float>(rows);
                auto bdw = dev.create_buffer<float>(dim);
                launch(stream, static_cast<uint64_t>(rows) * 256u, 256u, "rmsnorm dx plan", [&](uint xn, uint yn) {
                    if (with_dsum) {
                        return dx_dsum(bx, bw, bdy, bds, bdx, brstd, rows, dim, 1e-6f).dispatch(xn, yn);
                    }
                    return dx_plain(bx, bw, bdy, dummy, bdx, brstd, rows, dim, 1e-6f).dispatch(xn, yn);
                });
                const uint32_t rows_per_tile = 7u;
                const uint32_t blocks = ceil_div(rows, rows_per_tile);
                auto partial = dev.create_buffer<float>(static_cast<size_t>(blocks) * dim);
                launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, "rmsnorm partial plan", [&](uint xn, uint yn) {
                    return partial_kernel(bx, bdy, brstd, partial, rows, dim, blocks, rows_per_tile).dispatch(xn, yn);
                });
                launch(stream, dim, 256u, "rmsnorm reduce plan", [&](uint xn, uint yn) {
                    return reduce_kernel(partial, bdw, dim, blocks, 0u).dispatch(xn, yn);
                });
                char name[180];
                std::snprintf(name, sizeof(name), "rmsnorm_bwd%s dx rows%u dim%u", with_dsum ? " d_sum" : "", rows, dim);
                metrics(download(stream, bdx, count), dx_ref, 1e-5f, 0.999999f, name);
                std::snprintf(name, sizeof(name), "rmsnorm_bwd%s dw rows%u dim%u", with_dsum ? " d_sum" : "", rows, dim);
                metrics(download(stream, bdw, dim), dw_ref, 1e-5f, 0.999999f, name);
            }
        }
    }
}

void test_gdn_gated_norm(Device &dev, Stream &stream, Rng &rng) {
    auto dx_dz = dev.compile(kernels::make_gdn_gated_norm_bwd_dx_dz_kernel());
    auto partial_kernel = dev.compile(kernels::make_gdn_gated_norm_bwd_dw_partial_kernel());
    auto reduce_kernel = dev.compile(kernels::make_gdn_gated_norm_bwd_dw_reduce_kernel());
    for (uint32_t tokens : {17u, 64u}) {
        constexpr uint32_t heads = 32u, dim = 128u;
        const uint32_t rows = tokens * heads;
        const size_t count = static_cast<size_t>(rows) * dim;
        luisa::vector<float> o(count), z(count), dy(count), w(dim);
        rng.fill(o, -0.25f, 0.25f);
        rng.fill(z, -1.0f, 1.0f);
        rng.fill(dy, -0.25f, 0.25f);
        rng.fill(w, 0.5f, 1.5f);
        luisa::vector<float> do_ref, dz_ref, dw_ref;
        status_ok(ref::ref_gdn_gated_norm_bwd<float>(o, z, w, dy, tokens, heads, dim,
                                                      1e-6f, false, do_ref, dz_ref, dw_ref),
                  "gdn gated norm oracle");
        auto bo = upload(dev, stream, o);
        auto bz = upload(dev, stream, z);
        auto bw = upload(dev, stream, w);
        auto bdy = upload(dev, stream, dy);
        auto bdo = dev.create_buffer<float>(count);
        auto bdz = dev.create_buffer<float>(count);
        auto brstd = dev.create_buffer<float>(rows);
        auto bdw = dev.create_buffer<float>(dim);
        launch(stream, static_cast<uint64_t>(rows) * 256u, 256u, "gdn norm dx plan", [&](uint xn, uint yn) {
            return dx_dz(bo, bz, bw, bdy, bdo, bdz, brstd, rows, dim, 1e-6f).dispatch(xn, yn);
        });
        const uint32_t rows_per_tile = 13u, blocks = ceil_div(rows, rows_per_tile);
        auto partial = dev.create_buffer<float>(static_cast<size_t>(blocks) * dim);
        launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, "gdn norm partial plan", [&](uint xn, uint yn) {
            return partial_kernel(bo, bz, bdy, brstd, partial, rows, dim, blocks, rows_per_tile).dispatch(xn, yn);
        });
        launch(stream, dim, 256u, "gdn norm reduce plan", [&](uint xn, uint yn) {
            return reduce_kernel(partial, bdw, dim, blocks, 0u).dispatch(xn, yn);
        });
        char name[160];
        std::snprintf(name, sizeof(name), "gdn_gated_norm_bwd do T%u", tokens);
        metrics(download(stream, bdo, count), do_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "gdn_gated_norm_bwd dz T%u", tokens);
        metrics(download(stream, bdz, count), dz_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "gdn_gated_norm_bwd dw T%u", tokens);
        metrics(download(stream, bdw, dim), dw_ref, 1e-5f, 0.999999f, name);
    }
}

void test_rope(Device &dev, Stream &stream, Rng &rng) {
    auto shader = dev.compile(kernels::make_rope_partial_bwd_kernel());
    constexpr uint32_t tokens = 17u, heads = 16u, head_dim = 256u, rope_dim = 64u;
    const size_t count = static_cast<size_t>(tokens) * heads * head_dim;
    luisa::vector<float> dy(count), dx_ref;
    rng.fill(dy, -0.5f, 0.5f);
    auto positions = packed_positions(tokens);
    status_ok(ref::ref_rope_partial_bwd<float>(dy, positions, tokens, heads, head_dim,
                                                rope_dim, 1.0e7f, dx_ref), "rope oracle");
    auto bdy = upload(dev, stream, dy);
    auto bp = upload(dev, stream, positions);
    auto bdx = dev.create_buffer<float>(count);
    launch(stream, count, 256u, "rope plan", [&](uint xn, uint yn) {
        return shader(bdy, bp, bdx, tokens, heads, head_dim, rope_dim, 1.0e7f).dispatch(xn, yn);
    });
    metrics(download(stream, bdx, count), dx_ref, 1e-5f, 0.999999f, "rope_partial_bwd packed positions hd256 rope64");
}

void test_attn_prepare(Device &dev, Stream &stream, Rng &rng) {
    auto fwd = dev.compile(kernels::make_attn_prepare_train_fwd_kernel());
    auto bwd = dev.compile(kernels::make_attn_prepare_bwd_dx_kernel());
    auto partial_kernel = dev.compile(kernels::make_attn_prepare_bwd_dw_partial_kernel());
    auto reduce_kernel = dev.compile(kernels::make_attn_prepare_bwd_dw_reduce_kernel());
    constexpr uint32_t q_heads = 16u, kv_heads = 4u, head_dim = 256u, rope_dim = 64u;
    for (uint32_t tokens : {17u, 64u}) {
        const uint32_t q_rows = tokens * q_heads, k_rows = tokens * kv_heads;
        const size_t q_count = static_cast<size_t>(q_rows) * head_dim;
        const size_t k_count = static_cast<size_t>(k_rows) * head_dim;
        luisa::vector<float> q_proj(q_count * 2u), k_proj(k_count), qw(head_dim), kw(head_dim);
        luisa::vector<float> dq(q_count), dk(k_count), dgate(q_count);
        rng.fill(q_proj, -0.25f, 0.25f);
        rng.fill(k_proj, -0.25f, 0.25f);
        rng.fill(qw, 0.5f, 1.5f);
        rng.fill(kw, 0.5f, 1.5f);
        rng.fill(dq, -0.25f, 0.25f);
        rng.fill(dk, -0.25f, 0.25f);
        rng.fill(dgate, -0.25f, 0.25f);
        auto positions = packed_positions(tokens);
        luisa::vector<float> q_ref, k_ref, gate_ref;
        status_ok(ref::ref_attn_prepare_fwd<float>(q_proj, k_proj, qw, kw, positions,
                                                    tokens, q_heads, kv_heads, head_dim,
                                                    rope_dim, 1.0e7f, 1e-6f, q_ref, k_ref, gate_ref),
                  "attn prepare fwd oracle");
        luisa::vector<float> dqp_ref, dkp_ref, dqw_ref, dkw_ref;
        status_ok(ref::ref_attn_prepare_bwd<float>(q_proj, k_proj, qw, kw, positions, dq, dk, dgate,
                                                    tokens, q_heads, kv_heads, head_dim, rope_dim,
                                                    1.0e7f, 1e-6f, false, dqp_ref, dkp_ref, dqw_ref, dkw_ref),
                  "attn prepare bwd oracle");
        auto bqp = upload(dev, stream, q_proj);
        auto bkp = upload(dev, stream, k_proj);
        auto bqw = upload(dev, stream, qw);
        auto bkw = upload(dev, stream, kw);
        auto bp = upload(dev, stream, positions);
        auto bdq = upload(dev, stream, dq);
        auto bdk = upload(dev, stream, dk);
        auto bdg = upload(dev, stream, dgate);
        auto bq = dev.create_buffer<float>(q_count);
        auto bk = dev.create_buffer<float>(k_count);
        auto bg = dev.create_buffer<float>(q_count);
        auto brq = dev.create_buffer<float>(q_rows);
        auto brk = dev.create_buffer<float>(k_rows);
        const uint64_t row_threads = static_cast<uint64_t>(q_rows + k_rows) * 256u;
        launch(stream, row_threads, 256u, "attn prepare fwd plan", [&](uint xn, uint yn) {
            return fwd(bqp, bkp, bqw, bkw, bp, bq, bk, bg, brq, brk,
                       tokens, q_heads, kv_heads, head_dim, rope_dim, 1.0e7f, 1e-6f).dispatch(xn, yn);
        });
        char name[180];
        std::snprintf(name, sizeof(name), "attn_prepare_train_fwd q T%u", tokens);
        metrics(download(stream, bq, q_count), q_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "attn_prepare_train_fwd k T%u", tokens);
        metrics(download(stream, bk, k_count), k_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "attn_prepare_train_fwd gate T%u", tokens);
        metrics(download(stream, bg, q_count), gate_ref, 1e-5f, 0.999999f, name);

        auto bdqp = dev.create_buffer<float>(q_count * 2u);
        auto bdkp = dev.create_buffer<float>(k_count);
        launch(stream, row_threads, 256u, "attn prepare bwd plan", [&](uint xn, uint yn) {
            return bwd(bqp, bkp, bqw, bkw, bp, bdq, bdk, bdg, bdqp, bdkp, brq, brk,
                       tokens, q_heads, kv_heads, head_dim, rope_dim, 1.0e7f, 1e-6f).dispatch(xn, yn);
        });
        const uint32_t rows_per_tile = 1u, blocks = ceil_div(q_rows, rows_per_tile);
        auto q_partial = dev.create_buffer<float>(static_cast<size_t>(blocks) * head_dim);
        auto k_partial = dev.create_buffer<float>(static_cast<size_t>(blocks) * head_dim);
        launch(stream, static_cast<uint64_t>(blocks) * 2u * 256u, 256u, "attn prepare partial plan", [&](uint xn, uint yn) {
            return partial_kernel(bqp, bkp, bp, bdq, bdk, brq, brk, q_partial, k_partial,
                                  tokens, q_heads, kv_heads, head_dim, rope_dim, 1.0e7f,
                                  blocks, rows_per_tile).dispatch(xn, yn);
        });
        auto bdqw = dev.create_buffer<float>(head_dim);
        auto bdkw = dev.create_buffer<float>(head_dim);
        launch(stream, 2u * head_dim, 256u, "attn prepare reduce plan", [&](uint xn, uint yn) {
            return reduce_kernel(q_partial, k_partial, bdqw, bdkw, head_dim, blocks, 0u).dispatch(xn, yn);
        });
        std::snprintf(name, sizeof(name), "attn_prepare_bwd dq_proj T%u", tokens);
        metrics(download(stream, bdqp, q_count * 2u), dqp_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "attn_prepare_bwd dk_proj T%u", tokens);
        metrics(download(stream, bdkp, k_count), dkp_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "attn_prepare_bwd dq_norm_w T%u", tokens);
        metrics(download(stream, bdqw, head_dim), dqw_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "attn_prepare_bwd dk_norm_w T%u", tokens);
        metrics(download(stream, bdkw, head_dim), dkw_ref, 1e-5f, 0.999999f, name);
    }
}

void run_attention_case(Device &dev, Stream &stream, Rng &rng, uint32_t tokens,
                        bool packed, decltype(dev.compile(kernels::make_attn_gated_train_fwd_kernel())) &fwd,
                        decltype(dev.compile(kernels::make_attn_gate_and_d_bwd_kernel())) &gate_bwd,
                        decltype(dev.compile(kernels::make_attn_dq_bwd_kernel())) &dq_bwd,
                        decltype(dev.compile(kernels::make_attn_dk_dv_bwd_kernel())) &dk_dv_bwd) {
    constexpr uint32_t q_heads = 16u, kv_heads = 4u, head_dim = 256u;
    const size_t q_count = static_cast<size_t>(tokens) * q_heads * head_dim;
    const size_t kv_count = static_cast<size_t>(tokens) * kv_heads * head_dim;
    luisa::vector<float> q(q_count), k(kv_count), v(kv_count), gate(q_count), dout(q_count);
    rng.fill(q, -0.25f, 0.25f);
    rng.fill(k, -0.25f, 0.25f);
    rng.fill(v, -0.25f, 0.25f);
    rng.fill(gate, -1.0f, 1.0f);
    rng.fill(dout, -0.25f, 0.25f);
    auto docs = packed_docs(tokens);
    const auto empty_docs = luisa::vector<int32_t>{};
    const auto &oracle_docs = packed ? docs : empty_docs;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    luisa::vector<float> out_ref, raw_ref, lse_ref;
    status_ok(ref::ref_attn_gated_fwd<float>(q, k, v, gate, oracle_docs, tokens, q_heads,
                                              kv_heads, head_dim, scale, out_ref, raw_ref, lse_ref),
              "attention fwd oracle");
    luisa::vector<float> dq_ref, dk_ref, dv_ref, dgate_ref;
    status_ok(ref::ref_attn_gated_bwd<float>(q, k, v, gate, raw_ref, lse_ref, oracle_docs, dout,
                                              tokens, q_heads, kv_heads, head_dim, scale,
                                              dq_ref, dk_ref, dv_ref, dgate_ref), "attention bwd oracle");
    auto bq = upload(dev, stream, q);
    auto bk = upload(dev, stream, k);
    auto bv = upload(dev, stream, v);
    auto bg = upload(dev, stream, gate);
    auto bdocs = upload(dev, stream, docs);
    auto bdout = upload(dev, stream, dout);
    auto bout = dev.create_buffer<float>(q_count);
    auto braw = dev.create_buffer<float>(q_count);
    auto blse = dev.create_buffer<float>(static_cast<size_t>(tokens) * q_heads);
    const uint32_t use_docs = packed ? 1u : 0u;
    launch(stream, static_cast<uint64_t>(tokens) * q_heads * 128u, 128u, "attention fwd plan", [&](uint xn, uint yn) {
        return fwd(bq, bk, bv, bg, bdocs, bout, braw, blse, tokens, q_heads,
                   kv_heads, head_dim, scale, use_docs).dispatch(xn, yn);
    });
    char name[200];
    const char *tag = packed ? "packed" : "single-doc";
    std::snprintf(name, sizeof(name), "attn_gated_train_fwd out S%u %s", tokens, tag);
    metrics(download(stream, bout, q_count), out_ref, 1e-4f, 0.99999f, name);
    std::snprintf(name, sizeof(name), "attn_gated_train_fwd o_raw S%u %s", tokens, tag);
    metrics(download(stream, braw, q_count), raw_ref, 1e-4f, 0.99999f, name);
    std::snprintf(name, sizeof(name), "attn_gated_train_fwd lse S%u %s", tokens, tag);
    metrics(download(stream, blse, blse.size()), lse_ref, 1e-4f, 0.99999f, name);

    auto bdor = dev.create_buffer<float>(q_count);
    auto bdgate = dev.create_buffer<float>(q_count);
    auto browd = dev.create_buffer<float>(static_cast<size_t>(tokens) * q_heads);
    launch(stream, static_cast<uint64_t>(tokens) * q_heads * 128u, 128u, "attention gate plan", [&](uint xn, uint yn) {
        return gate_bwd(bdout, bg, braw, bdor, bdgate, browd, tokens, q_heads, head_dim).dispatch(xn, yn);
    });
    auto bdq = dev.create_buffer<float>(q_count);
    launch(stream, static_cast<uint64_t>(tokens) * q_heads * 128u, 128u, "attention dq plan", [&](uint xn, uint yn) {
        return dq_bwd(bq, bk, bv, bdor, blse, bdocs, browd, bdq, tokens, q_heads,
                      kv_heads, head_dim, scale, use_docs).dispatch(xn, yn);
    });
    auto bdk = dev.create_buffer<float>(kv_count);
    auto bdv = dev.create_buffer<float>(kv_count);
    launch(stream, static_cast<uint64_t>(tokens) * kv_heads * 128u, 128u, "attention dk dv plan", [&](uint xn, uint yn) {
        return dk_dv_bwd(bq, bk, bv, bdor, blse, bdocs, browd, bdk, bdv, tokens, q_heads,
                         kv_heads, head_dim, scale, use_docs).dispatch(xn, yn);
    });
    std::snprintf(name, sizeof(name), "attn_gated_bwd dq S%u %s", tokens, tag);
    metrics(download(stream, bdq, q_count), dq_ref, 1e-4f, 0.99999f, name);
    std::snprintf(name, sizeof(name), "attn_gated_bwd dk zero-cross-doc S%u %s", tokens, tag);
    metrics(download(stream, bdk, kv_count), dk_ref, 1e-4f, 0.99999f, name);
    std::snprintf(name, sizeof(name), "attn_gated_bwd dv zero-cross-doc S%u %s", tokens, tag);
    metrics(download(stream, bdv, kv_count), dv_ref, 1e-4f, 0.99999f, name);
    std::snprintf(name, sizeof(name), "attn_gated_bwd dgate S%u %s", tokens, tag);
    metrics(download(stream, bdgate, q_count), dgate_ref, 1e-4f, 0.99999f, name);
}

void test_attention(Device &dev, Stream &stream, Rng &rng) {
    auto fwd = dev.compile(kernels::make_attn_gated_train_fwd_kernel());
    auto gate_bwd = dev.compile(kernels::make_attn_gate_and_d_bwd_kernel());
    auto dq_bwd = dev.compile(kernels::make_attn_dq_bwd_kernel());
    auto dk_dv_bwd = dev.compile(kernels::make_attn_dk_dv_bwd_kernel());
    run_attention_case(dev, stream, rng, 17u, false, fwd, gate_bwd, dq_bwd, dk_dv_bwd);
    run_attention_case(dev, stream, rng, 64u, false, fwd, gate_bwd, dq_bwd, dk_dv_bwd);
    run_attention_case(dev, stream, rng, 64u, true, fwd, gate_bwd, dq_bwd, dk_dv_bwd);
}

void test_swiglu(Device &dev, Stream &stream, Rng &rng) {
    auto split = dev.compile(kernels::make_swiglu_split_bwd_kernel());
    auto fused = dev.compile(kernels::make_swiglu_fused_bwd_kernel());
    constexpr uint32_t M = 37u, F = 130u;
    const size_t count = static_cast<size_t>(M) * F;
    luisa::vector<float> gate(count), up(count), dy(count), proj(count * 2u);
    rng.fill(gate, -2.0f, 2.0f);
    rng.fill(up, -2.0f, 2.0f);
    rng.fill(dy, -1.0f, 1.0f);
    for (size_t i = 0u; i < count; i += 97u) { gate[i] = (i / 97u) % 2u ? -20.0f : 20.0f; }
    for (size_t i = 0u; i < count; ++i) {
        const auto row = i / F, col = i % F;
        proj[row * (2u * F) + col] = gate[i];
        proj[row * (2u * F) + F + col] = up[i];
    }
    luisa::vector<float> dgate_ref, dup_ref, dproj_ref;
    status_ok(ref::ref_swiglu_bwd<float>(gate, up, dy, dgate_ref, dup_ref), "swiglu split oracle");
    status_ok(ref::ref_swiglu_fused_bwd<float>(proj, dy, M, F, dproj_ref), "swiglu fused oracle");
    auto bg = upload(dev, stream, gate);
    auto bu = upload(dev, stream, up);
    auto bdy = upload(dev, stream, dy);
    auto bdg = dev.create_buffer<float>(count);
    auto bdu = dev.create_buffer<float>(count);
    launch(stream, count, 256u, "swiglu split plan", [&](uint xn, uint yn) {
        return split(bg, bu, bdy, bdg, bdu, static_cast<uint32_t>(count)).dispatch(xn, yn);
    });
    metrics(download(stream, bdg, count), dgate_ref, 1e-5f, 0.999999f, "swiglu_split_bwd dgate +/-20");
    metrics(download(stream, bdu, count), dup_ref, 1e-5f, 0.999999f, "swiglu_split_bwd dup +/-20");
    auto bp = upload(dev, stream, proj);
    auto bdp = dev.create_buffer<float>(count * 2u);
    launch(stream, count, 256u, "swiglu fused plan", [&](uint xn, uint yn) {
        return fused(bp, bdy, bdp, M, F).dispatch(xn, yn);
    });
    metrics(download(stream, bdp, count * 2u), dproj_ref, 1e-5f, 0.999999f, "swiglu_fused_bwd [gate|up] +/-20");
}

void test_gdn_conv_and_gates(Device &dev, Stream &stream, Rng &rng) {
    auto conv_fwd = dev.compile(kernels::make_gdn_conv1d_train_fwd_kernel());
    auto conv_dsrc = dev.compile(kernels::make_gdn_conv1d_bwd_dsrc_kernel());
    auto conv_partial = dev.compile(kernels::make_gdn_conv1d_bwd_dw_partial_kernel());
    auto conv_reduce = dev.compile(kernels::make_gdn_conv1d_bwd_dw_reduce_kernel());
    constexpr uint32_t T = 31u, K = 4u;
    auto docs = packed_docs(T);
    auto bdocs = upload(dev, stream, docs);
    for (uint32_t C : {128u, 512u}) {
        const size_t count = static_cast<size_t>(T) * C;
        luisa::vector<float> src(count), weight(static_cast<size_t>(C) * K), dy(count);
        rng.fill(src, -0.5f, 0.5f);
        rng.fill(weight, -0.25f, 0.25f);
        rng.fill(dy, -0.5f, 0.5f);
        luisa::vector<float> out_ref, u_ref, dsrc_ref, dw_ref;
        status_ok(ref::ref_gdn_conv1d_fwd<float>(src, weight, docs, T, C, K, out_ref, u_ref),
                  "gdn conv fwd oracle");
        status_ok(ref::ref_gdn_conv1d_bwd<float>(src, weight, u_ref, docs, dy, T, C, K,
                                                 false, dsrc_ref, dw_ref), "gdn conv bwd oracle");
        auto bsrc = upload(dev, stream, src);
        auto bw = upload(dev, stream, weight);
        auto bdy = upload(dev, stream, dy);
        auto bout = dev.create_buffer<float>(count);
        auto bu = dev.create_buffer<float>(count);
        auto bdsrc = dev.create_buffer<float>(count);
        auto bdw = dev.create_buffer<float>(weight.size());
        launch(stream, count, 256u, "gdn conv fwd plan", [&](uint xn, uint yn) {
            return conv_fwd(bsrc, bw, bdocs, bout, bu, T, C, K, 1u).dispatch(xn, yn);
        });
        launch(stream, count, 256u, "gdn conv dsrc plan", [&](uint xn, uint yn) {
            return conv_dsrc(bw, bu, bdocs, bdy, bdsrc, T, C, K, 1u).dispatch(xn, yn);
        });
        const uint32_t rows_per_block = 7u, blocks = ceil_div(T, rows_per_block);
        auto partial = dev.create_buffer<float>(static_cast<size_t>(blocks) * weight.size());
        launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, "gdn conv dw partial plan", [&](uint xn, uint yn) {
            return conv_partial(bsrc, bu, bdocs, bdy, partial, T, C, K, blocks,
                                rows_per_block, 1u).dispatch(xn, yn);
        });
        launch(stream, weight.size(), 256u, "gdn conv dw reduce plan", [&](uint xn, uint yn) {
            return conv_reduce(partial, bdw, static_cast<uint32_t>(weight.size()), blocks, 0u).dispatch(xn, yn);
        });
        char name[160];
        std::snprintf(name, sizeof(name), "gdn_conv1d_train_fwd out C%u packed", C);
        metrics(download(stream, bout, count), out_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "gdn_conv1d_train_fwd u C%u packed", C);
        metrics(download(stream, bu, count), u_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "gdn_conv1d_bwd dsrc C%u packed", C);
        metrics(download(stream, bdsrc, count), dsrc_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "gdn_conv1d_bwd dw C%u packed", C);
        metrics(download(stream, bdw, bdw.size()), dw_ref, 1e-5f, 0.999999f, name);
    }

    auto gates_fwd = dev.compile(kernels::make_gdn_gates_train_fwd_kernel());
    auto gates_da_db = dev.compile(kernels::make_gdn_gates_bwd_da_db_kernel());
    auto gates_partial = dev.compile(kernels::make_gdn_gates_bwd_dparam_partial_kernel());
    auto gates_reduce = dev.compile(kernels::make_gdn_gates_bwd_dparam_reduce_kernel());
    constexpr uint32_t GT = 37u, H = 32u;
    const size_t n = static_cast<size_t>(GT) * H;
    luisa::vector<float> a(n), b(n), a_log(H), dt(H), dbeta(n), dg(n);
    rng.fill(a, -3.0f, 3.0f);
    rng.fill(b, -4.0f, 4.0f);
    rng.fill(a_log, -2.0f, 1.0f);
    rng.fill(dt, -0.5f, 0.5f);
    rng.fill(dbeta, -0.5f, 0.5f);
    rng.fill(dg, -0.5f, 0.5f);
    for (size_t i = 0u; i < n; i += 11u) { a[i] = 22.0f + 0.01f * static_cast<float>(i % 5u); }
    luisa::vector<float> beta_ref, g_ref, da_ref, db_ref, da_log_ref, ddt_ref;
    status_ok(ref::ref_gdn_gates_fwd<float>(a, b, a_log, dt, GT, H, 20.0f, beta_ref, g_ref),
              "gdn gates fwd oracle");
    status_ok(ref::ref_gdn_gates_bwd<float>(a, b, a_log, dt, dbeta, dg, GT, H, 20.0f,
                                            da_ref, db_ref, da_log_ref, ddt_ref), "gdn gates bwd oracle");
    auto ba = upload(dev, stream, a);
    auto bb = upload(dev, stream, b);
    auto bal = upload(dev, stream, a_log);
    auto bdt = upload(dev, stream, dt);
    auto bdbeta = upload(dev, stream, dbeta);
    auto bdg = upload(dev, stream, dg);
    auto bbeta = dev.create_buffer<float>(n);
    auto bg = dev.create_buffer<float>(n);
    auto bda = dev.create_buffer<float>(n);
    auto bdb = dev.create_buffer<float>(n);
    auto bdal = dev.create_buffer<float>(H);
    auto bddt = dev.create_buffer<float>(H);
    launch(stream, n, 256u, "gdn gates fwd plan", [&](uint xn, uint yn) {
        return gates_fwd(ba, bb, bal, bdt, bbeta, bg, GT, H, 20.0f).dispatch(xn, yn);
    });
    launch(stream, n, 256u, "gdn gates da db plan", [&](uint xn, uint yn) {
        return gates_da_db(ba, bb, bal, bdt, bdbeta, bdg, bda, bdb, GT, H, 20.0f).dispatch(xn, yn);
    });
    constexpr uint32_t rows_per_block = 8u, blocks = ceil_div(GT, rows_per_block);
    auto partial = dev.create_buffer<float>(static_cast<size_t>(blocks) * 2u * H);
    launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, "gdn gates partial plan", [&](uint xn, uint yn) {
        return gates_partial(bda, bdg, bg, partial, GT, H, blocks, rows_per_block).dispatch(xn, yn);
    });
    launch(stream, 2u * H, 256u, "gdn gates reduce plan", [&](uint xn, uint yn) {
        return gates_reduce(partial, bdal, bddt, H, blocks, 0u).dispatch(xn, yn);
    });
    metrics(download(stream, bbeta, n), beta_ref, 1e-5f, 0.999999f, "gdn_gates_train_fwd beta threshold");
    metrics(download(stream, bg, n), g_ref, 1e-5f, 0.999999f, "gdn_gates_train_fwd g threshold");
    metrics(download(stream, bda, n), da_ref, 1e-5f, 0.999999f, "gdn_gates_bwd da threshold");
    metrics(download(stream, bdb, n), db_ref, 1e-5f, 0.999999f, "gdn_gates_bwd db threshold");
    metrics(download(stream, bdal, H), da_log_ref, 1e-5f, 0.999999f, "gdn_gates_bwd d_a_log");
    metrics(download(stream, bddt, H), ddt_ref, 1e-5f, 0.999999f, "gdn_gates_bwd d_dt_bias");
}

void test_gdn_qk_norm(Device &dev, Stream &stream, Rng &rng) {
    auto fwd = dev.compile(kernels::make_gdn_qk_norm_train_fwd_kernel());
    auto bwd = dev.compile(kernels::make_gdn_qk_norm_bwd_kernel());
    constexpr uint32_t T = 3u, H = 16u, D = 128u, V = 256u;
    constexpr uint32_t stride = 2u * H * D + V;
    const size_t conv_count = static_cast<size_t>(T) * stride;
    const size_t q_count = static_cast<size_t>(T) * H * D;
    luisa::vector<float> conv(conv_count), dq(q_count), dk(q_count), dv(static_cast<size_t>(T) * V);
    rng.fill(conv, -0.5f, 0.5f);
    rng.fill(dq, -0.5f, 0.5f);
    rng.fill(dk, -0.5f, 0.5f);
    rng.fill(dv, -0.5f, 0.5f);
    for (uint32_t d = 0u; d < 2u * D; ++d) { conv[d] *= 1e-8f; }
    luisa::vector<float> q_ref, k_ref, dconv_ref;
    status_ok(ref::ref_gdn_qk_norm_fwd<float>(conv, T, H, D, V, 1e-6f, 0.25f, q_ref, k_ref),
              "gdn qk norm fwd oracle");
    status_ok(ref::ref_gdn_qk_norm_bwd<float>(conv, dq, dk, dv, T, H, D, V,
                                              1e-6f, 0.25f, dconv_ref), "gdn qk norm bwd oracle");
    luisa::vector<float> v_ref(static_cast<size_t>(T) * V);
    for (uint32_t t = 0u; t < T; ++t) {
        std::copy_n(conv.begin() + static_cast<ptrdiff_t>(t * stride + 2u * H * D), V,
                    v_ref.begin() + static_cast<ptrdiff_t>(t * V));
    }
    auto bc = upload(dev, stream, conv);
    auto bdq = upload(dev, stream, dq);
    auto bdk = upload(dev, stream, dk);
    auto bdv = upload(dev, stream, dv);
    auto bq = dev.create_buffer<float>(q_count);
    auto bk = dev.create_buffer<float>(q_count);
    auto bv = dev.create_buffer<float>(v_ref.size());
    auto bdc = dev.create_buffer<float>(conv_count);
    launch(stream, static_cast<uint64_t>(T) * H * 128u, 128u, "gdn qk norm fwd plan", [&](uint xn, uint yn) {
        return fwd(bc, bq, bk, bv, T, H, D, V, 1e-6f, 0.25f, 1u).dispatch(xn, yn);
    });
    launch(stream, static_cast<uint64_t>(T) * H * 128u, 128u, "gdn qk norm bwd plan", [&](uint xn, uint yn) {
        return bwd(bc, bdq, bdk, bdv, bdc, T, H, D, V, 1e-6f, 0.25f, 1u).dispatch(xn, yn);
    });
    metrics(download(stream, bq, q_count), q_ref, 1e-5f, 0.999999f, "gdn_qk_norm_train_fwd q near-zero");
    metrics(download(stream, bk, q_count), k_ref, 1e-5f, 0.999999f, "gdn_qk_norm_train_fwd k near-zero");
    metrics(download(stream, bv, bv.size()), v_ref, 1e-5f, 0.999999f, "gdn_qk_norm_train_fwd contiguous v");
    metrics(download(stream, bdc, conv_count), dconv_ref, 1e-5f, 0.999999f, "gdn_qk_norm_bwd exact inv3 adjoint");
}

void test_gdn_recurrent(Device &dev, Stream &stream, Rng &rng) {
    auto fwd = dev.compile(kernels::make_gdn_recurrent_train_fwd_kernel());
    auto bwd = dev.compile(kernels::make_gdn_recurrent_bwd_kernel());
    auto reduce = dev.compile(kernels::make_gdn_recurrent_reduce_qk_kernel());
    constexpr uint32_t VH = 32u, QKH = 16u, C = kernels::kGdnChunkSize;
    for (const auto &test_case : {std::pair<uint32_t, uint32_t>{1u, 64u},
                                  {17u, 64u}, {64u, 64u}, {130u, 128u}}) {
        const uint32_t T = test_case.first, D = test_case.second;
        const size_t qn = static_cast<size_t>(T) * QKH * D;
        const size_t vn = static_cast<size_t>(T) * VH * D;
        const size_t sn = static_cast<size_t>(VH) * D * D;
        luisa::vector<float> q(qn), k(qn), v(vn), beta(static_cast<size_t>(T) * VH);
        luisa::vector<float> g(beta.size()), initial(sn), dout(vn);
        rng.fill(q, -0.15f, 0.15f);
        rng.fill(k, -0.15f, 0.15f);
        rng.fill(v, -0.2f, 0.2f);
        rng.fill(beta, 0.1f, 0.9f);
        rng.fill(g, -0.2f, -0.01f);
        rng.fill(initial, -0.02f, 0.02f);
        rng.fill(dout, -0.2f, 0.2f);
        luisa::vector<int32_t> docs(T);
        for (uint32_t t = 0u; t < T; ++t) {
            docs[t] = t < 1u ? 0 : (t < 17u ? 1 : (t < 64u ? 2 : (t < 65u ? 3 : 4)));
        }
        luisa::vector<float> out_ref, final_ref, dq_ref, dk_ref, dv_ref, dbeta_ref, dg_ref, di_ref;
        status_ok(ref::ref_gdn_recurrent_fwd<float>(q, k, v, beta, g, initial, docs, T, VH, QKH, D,
                                                    out_ref, final_ref), "gdn recurrent fwd oracle");
        status_ok(ref::ref_gdn_recurrent_bwd<float>(q, k, v, beta, g, initial, docs, dout,
                                                    T, VH, QKH, D, dq_ref, dk_ref, dv_ref,
                                                    dbeta_ref, dg_ref, di_ref), "gdn recurrent bwd oracle");
        auto bq = upload(dev, stream, q);
        auto bk = upload(dev, stream, k);
        auto bv = upload(dev, stream, v);
        auto bbeta = upload(dev, stream, beta);
        auto bg = upload(dev, stream, g);
        auto bi = upload(dev, stream, initial);
        auto bdocs = upload(dev, stream, docs);
        auto bdout = upload(dev, stream, dout);
        const uint32_t chunks = ceil_div(T, C);
        auto bchunks = dev.create_buffer<float>(static_cast<size_t>(chunks) * sn);
        auto bout = dev.create_buffer<float>(vn);
        auto bfinal = dev.create_buffer<float>(sn);
        launch(stream, static_cast<uint64_t>(VH) * 128u, 128u, "gdn recurrent fwd plan", [&](uint xn, uint yn) {
            return fwd(bq, bk, bv, bbeta, bg, bi, bdocs, bchunks, bout, bfinal,
                       T, VH, QKH, D, chunks, C, 1u).dispatch(xn, yn);
        });
        auto scratch_dec = dev.create_buffer<float>(static_cast<size_t>(VH) * C * D * D);
        luisa::vector<float> zeros(sn, 0.0f);
        auto scratch_ds = upload(dev, stream, zeros);
        auto bdq_vh = dev.create_buffer<float>(vn);
        auto bdk_vh = dev.create_buffer<float>(vn);
        auto bdv = dev.create_buffer<float>(vn);
        auto bdbeta = dev.create_buffer<float>(beta.size());
        auto bdg = dev.create_buffer<float>(beta.size());
        auto bdi = dev.create_buffer<float>(sn);
        launch(stream, static_cast<uint64_t>(VH) * 128u, 128u, "gdn recurrent bwd plan", [&](uint xn, uint yn) {
            return bwd(bq, bk, bv, bbeta, bg, bdocs, bdout, bchunks, scratch_dec,
                       scratch_ds, bdq_vh, bdk_vh, bdv, bdbeta, bdg, bdi,
                       T, VH, QKH, D, chunks, C, 1u).dispatch(xn, yn);
        });
        auto bdq = dev.create_buffer<float>(qn);
        auto bdk = dev.create_buffer<float>(qn);
        launch(stream, qn, 256u, "gdn recurrent reduce qk plan", [&](uint xn, uint yn) {
            return reduce(bdq_vh, bdk_vh, bdq, bdk, T, VH, QKH, D).dispatch(xn, yn);
        });
        char name[200];
        std::snprintf(name, sizeof(name), "gdn_recurrent_train_fwd out T%u D%u packed", T, D);
        metrics(download(stream, bout, vn), out_ref, 2e-4f, 0.99999f, name);
        std::snprintf(name, sizeof(name), "gdn_recurrent_train_fwd final T%u D%u", T, D);
        metrics(download(stream, bfinal, sn), final_ref, 2e-4f, 0.99999f, name);
        std::snprintf(name, sizeof(name), "gdn_recurrent_bwd dq vh%%16 T%u D%u", T, D);
        metrics(download(stream, bdq, qn), dq_ref, 2e-4f, 0.99999f, name);
        std::snprintf(name, sizeof(name), "gdn_recurrent_bwd dk vh%%16 T%u D%u", T, D);
        metrics(download(stream, bdk, qn), dk_ref, 2e-4f, 0.99999f, name);
        std::snprintf(name, sizeof(name), "gdn_recurrent_bwd dv T%u D%u", T, D);
        metrics(download(stream, bdv, vn), dv_ref, 2e-4f, 0.99999f, name);
        std::snprintf(name, sizeof(name), "gdn_recurrent_bwd dbeta T%u D%u", T, D);
        metrics(download(stream, bdbeta, bdbeta.size()), dbeta_ref, 2e-4f, 0.99999f, name);
        std::snprintf(name, sizeof(name), "gdn_recurrent_bwd dg T%u D%u", T, D);
        metrics(download(stream, bdg, bdg.size()), dg_ref, 2e-4f, 0.99999f, name);
        std::snprintf(name, sizeof(name), "gdn_recurrent_bwd d_initial_state T%u D%u", T, D);
        metrics(download(stream, bdi, sn), di_ref, 2e-4f, 0.99999f, name);
    }
}

void test_embedding(Device &dev, Stream &stream, Rng &rng) {
    auto fwd = dev.compile(kernels::make_embed_f32_fwd_kernel());
    auto init = dev.compile(kernels::make_embed_init_pairs_kernel());
    auto histogram = dev.compile(kernels::make_embed_radix_histogram_kernel());
    auto scan = dev.compile(kernels::make_embed_radix_scan_kernel());
    auto scatter = dev.compile(kernels::make_embed_radix_scatter_kernel());
    auto segments = dev.compile(kernels::make_embed_find_segments_kernel());
    auto scatter_add = dev.compile(kernels::make_embed_segmented_scatter_add_kernel());
    constexpr uint32_t N = 601u, H = 65u, V = 130u;
    luisa::vector<int32_t> ids(N);
    for (uint32_t i = 0u; i < N; ++i) { ids[i] = static_cast<int32_t>((i * 37u + 11u) % V); }
    for (uint32_t i = 0u; i < 64u; ++i) { ids[i] = 67; }
    luisa::vector<float> dout(static_cast<size_t>(N) * H), table(static_cast<size_t>(V) * H);
    rng.fill(dout, -0.25f, 0.25f);
    rng.fill(table, -0.5f, 0.5f);
    luisa::vector<float> out_ref, dw_ref;
    status_ok(ref::ref_embedding_fwd<float>(table, ids, V, H, out_ref), "embedding fwd oracle");
    status_ok(ref::ref_embedding_bwd<float>(ids, dout, V, H, dw_ref), "embedding bwd oracle");
    auto bids = upload(dev, stream, ids);
    auto bdout = upload(dev, stream, dout);
    luisa::vector<float> out0(out_ref.size(), 0.0f);
    auto bout = upload(dev, stream, out0);
    constexpr uint32_t split = 67u;
    luisa::vector<float> table0(table.begin(), table.begin() + static_cast<ptrdiff_t>(split * H));
    luisa::vector<float> table1(table.begin() + static_cast<ptrdiff_t>(split * H), table.end());
    auto bt0 = upload(dev, stream, table0);
    auto bt1 = upload(dev, stream, table1);
    launch(stream, out_ref.size(), 256u, "embed fwd shard0 plan", [&](uint xn, uint yn) {
        return fwd(bt0, bids, bout, N, H, 0u, split).dispatch(xn, yn);
    });
    launch(stream, out_ref.size(), 256u, "embed fwd shard1 plan", [&](uint xn, uint yn) {
        return fwd(bt1, bids, bout, N, H, split, V - split).dispatch(xn, yn);
    });
    metrics(download(stream, bout, bout.size()), out_ref, 1e-5f, 0.999999f, "embed_f32_fwd two vocab shards");

    auto run_backward = [&]() {
        auto keys_a = dev.create_buffer<uint32_t>(N);
        auto vals_a = dev.create_buffer<uint32_t>(N);
        auto keys_b = dev.create_buffer<uint32_t>(N);
        auto vals_b = dev.create_buffer<uint32_t>(N);
        launch(stream, N, 256u, "embed init pairs plan", [&](uint xn, uint yn) {
            return init(bids, keys_a, vals_a, N).dispatch(xn, yn);
        });
        constexpr uint32_t blocks = ceil_div(N, 256u);
        auto hist = dev.create_buffer<uint32_t>(static_cast<size_t>(blocks) * 16u);
        auto prefix = dev.create_buffer<uint32_t>(hist.size());
        for (uint32_t pass = 0u; pass < 8u; ++pass) {
            const uint32_t shift = pass * 4u;
            launch(stream, static_cast<uint64_t>(blocks) * 256u, 256u, "embed radix histogram plan", [&](uint xn, uint yn) {
                return histogram((pass & 1u) == 0u ? keys_a : keys_b, hist, N, blocks, shift).dispatch(xn, yn);
            });
            launch(stream, 256u, 256u, "embed radix scan plan", [&](uint xn, uint yn) {
                return scan(hist, prefix, blocks).dispatch(xn, yn);
            });
            launch(stream, N, 256u, "embed radix scatter plan", [&](uint xn, uint yn) {
                if ((pass & 1u) == 0u) {
                    return scatter(keys_a, vals_a, prefix, keys_b, vals_b, N, blocks, shift).dispatch(xn, yn);
                }
                return scatter(keys_b, vals_b, prefix, keys_a, vals_a, N, blocks, shift).dispatch(xn, yn);
            });
        }
        auto seg_start = dev.create_buffer<uint32_t>(N);
        auto seg_end = dev.create_buffer<uint32_t>(N);
        auto seg_token = dev.create_buffer<uint32_t>(N);
        auto seg_id = dev.create_buffer<uint32_t>(N);
        auto num_segments = dev.create_buffer<uint32_t>(1u);
        launch(stream, 256u, 256u, "embed find segments plan", [&](uint xn, uint yn) {
            return segments(keys_a, seg_start, seg_end, seg_token, seg_id, num_segments, N).dispatch(xn, yn);
        });
        auto dw0 = dev.create_buffer<float>(table0.size());
        auto dw1 = dev.create_buffer<float>(table1.size());
        launch(stream, static_cast<uint64_t>(N) * H, 256u, "embed segmented shard0 plan", [&](uint xn, uint yn) {
            return scatter_add(vals_a, seg_start, seg_end, seg_token, num_segments, bdout,
                               dw0, N, H, 0u, split, 0u).dispatch(xn, yn);
        });
        launch(stream, static_cast<uint64_t>(N) * H, 256u, "embed segmented shard1 plan", [&](uint xn, uint yn) {
            return scatter_add(vals_a, seg_start, seg_end, seg_token, num_segments, bdout,
                               dw1, N, H, split, V - split, 0u).dispatch(xn, yn);
        });
        auto host0 = download(stream, dw0, dw0.size());
        auto host1 = download(stream, dw1, dw1.size());
        luisa::vector<float> full;
        full.reserve(dw_ref.size());
        full.insert(full.end(), host0.begin(), host0.end());
        full.insert(full.end(), host1.begin(), host1.end());
        auto sorted = download(stream, keys_a, N);
        return std::pair<luisa::vector<float>, luisa::vector<uint32_t>>{std::move(full), std::move(sorted)};
    };
    auto run0 = run_backward();
    auto run1 = run_backward();
    metrics(run0.first, dw_ref, 1e-5f, 0.999999f, "embed_bwd radix 64x duplicates two shards");
    bool sorted_ok = true;
    for (uint32_t i = 1u; i < N; ++i) { sorted_ok &= run0.second[i - 1u] <= run0.second[i]; }
    check(sorted_ok, "embed_bwd eight-pass radix keys sorted");
    check(run0.first == run1.first && run0.second == run1.second,
          "embed_bwd bit-identical across repeated runs");
}

void test_cross_entropy(Device &dev, Stream &stream, Rng &rng) {
    luisa::qwen::train::CrossEntropyLoss loss;
    status_ok(loss.create(dev), "cross entropy host wrapper create");
    constexpr uint32_t rows = 7u, V = 257u;
    const size_t count = static_cast<size_t>(rows) * V;
    luisa::vector<float> logits(count);
    rng.fill(logits, -2.0f, 2.0f);
    for (size_t i = 0u; i < count; i += 19u) { logits[i] = (i / 19u) % 2u ? -50.0f : 50.0f; }
    luisa::vector<int32_t> targets(rows);
    for (uint32_t i = 0u; i < rows; ++i) { targets[i] = static_cast<int32_t>((i * 41u + 3u) % V); }
    targets[2] = -100;
    auto blogits = upload(dev, stream, logits);
    auto btargets = upload(dev, stream, targets);
    auto bloss = dev.create_buffer<float>(1u);
    auto bdlogits = dev.create_buffer<float>(count);
    for (float eps : {0.0f, 0.1f}) {
        float loss_ref = 0.0f;
        luisa::vector<float> dlogits_ref;
        status_ok(ref::ref_cross_entropy_fwd_bwd<float>(logits, targets, rows, V, -100,
                                                        eps, loss_ref, dlogits_ref), "cross entropy oracle");
        status_ok(loss.compute_from_logits(stream, blogits, btargets, rows, V, -100, eps,
                                           bloss, bdlogits), "cross entropy compute");
        luisa::vector<float> loss_want{loss_ref};
        char name[160];
        std::snprintf(name, sizeof(name), "cross_entropy full dlogits eps%.1f +/-50", eps);
        metrics(download(stream, bdlogits, count), dlogits_ref, 1e-5f, 0.999999f, name);
        std::snprintf(name, sizeof(name), "cross_entropy full loss eps%.1f ignore", eps);
        metrics(download(stream, bloss, 1u), loss_want, 1e-5f, 0.999999f, name);
    }
    luisa::vector<int32_t> ignored(rows, -100);
    auto bignored = upload(dev, stream, ignored);
    float ignored_loss_ref = 1.0f;
    luisa::vector<float> ignored_dlogits_ref;
    status_ok(ref::ref_cross_entropy_fwd_bwd<float>(logits, ignored, rows, V, -100,
                                                    0.1f, ignored_loss_ref, ignored_dlogits_ref), "all-ignore CE oracle");
    status_ok(loss.compute_from_logits(stream, blogits, bignored, rows, V, -100, 0.1f,
                                       bloss, bdlogits), "all-ignore CE compute");
    metrics(download(stream, bdlogits, count), ignored_dlogits_ref, 1e-5f, 0.999999f,
            "cross_entropy all-ignore zero dlogits");
    metrics(download(stream, bloss, 1u), luisa::vector<float>{0.0f}, 1e-5f, 0.999999f,
            "cross_entropy all-ignore zero loss");

    constexpr uint32_t R = 5u, H = 20u, CV = 67u, chunk = 2u;
    luisa::vector<float> hidden(static_cast<size_t>(R) * H), weight(static_cast<size_t>(CV) * H);
    rng.fill(hidden, -0.3f, 0.3f);
    rng.fill(weight, -0.2f, 0.2f);
    luisa::vector<int32_t> chunk_targets{1, 66, -100, 17, 42};
    luisa::vector<float> full_logits;
    status_ok(ref::ref_gemm_fwd<float>(hidden, weight, {}, false, R, CV, H, full_logits), "LM-head oracle");
    float chunk_loss_ref = 0.0f;
    luisa::vector<float> full_dlogits;
    status_ok(ref::ref_cross_entropy_fwd_bwd<float>(full_logits, chunk_targets, R, CV, -100,
                                                    0.1f, chunk_loss_ref, full_dlogits), "chunked CE oracle");
    luisa::vector<float> dh_ref, dw_ref, dr_ref;
    status_ok(ref::ref_gemm_bwd<float>(hidden, weight, full_dlogits, false, R, CV, H,
                                       false, dh_ref, dw_ref, dr_ref), "chunked LM-head bwd oracle");
    auto bh = upload(dev, stream, hidden);
    auto bw = upload(dev, stream, weight);
    auto bct = upload(dev, stream, chunk_targets);
    auto bdh = dev.create_buffer<float>(hidden.size());
    auto bdw = dev.create_buffer<float>(weight.size());
    luisa::qwen::train::ParamComputeView compute;
    compute.storage = luisa::qwen::WeightStorage::f32_dense;
    compute.f32 = bw.view();
    luisa::qwen::train::LmHeadShard shard{compute, bdw.view(), 0u, CV};
    status_ok(loss.compute_chunked_lm_head(stream, bh, luisa::span<const luisa::qwen::train::LmHeadShard>{&shard, 1u},
                                           bct, R, H, CV, chunk, -100, 0.1f, bloss, bdh, false),
              "chunked F32 LM-head compute");
    metrics(download(stream, bloss, 1u), luisa::vector<float>{chunk_loss_ref}, 1e-5f, 0.999999f,
            "cross_entropy chunked F32 LM-head loss");
    metrics(download(stream, bdh, bdh.size()), dh_ref, 1e-5f, 0.999999f,
            "cross_entropy chunked F32 LM-head d_hidden");
    metrics(download(stream, bdw, bdw.size()), dw_ref, 1e-5f, 0.999999f,
            "cross_entropy chunked F32 LM-head d_weight");

    luisa::vector<uint32_t> words;
    luisa::vector<float> scales;
    status_ok(host_pack_matrix(QwenWeightFormat::bf16, weight, H, CV, 0u, words, scales), "LM-head BF16 pack");
    luisa::vector<float> decoded(weight.size());
    for (size_t i = 0u; i < weight.size(); ++i) { decoded[i] = host_decode_packed(QwenWeightFormat::bf16, words, {}, H, 0u, i); }
    status_ok(ref::ref_gemm_fwd<float>(hidden, decoded, {}, false, R, CV, H, full_logits), "BF16 LM-head oracle");
    status_ok(ref::ref_cross_entropy_fwd_bwd<float>(full_logits, chunk_targets, R, CV, -100,
                                                    0.1f, chunk_loss_ref, full_dlogits), "BF16 chunked CE oracle");
    status_ok(ref::ref_gemm_bwd<float>(hidden, decoded, full_dlogits, false, R, CV, H,
                                       false, dh_ref, dw_ref, dr_ref), "BF16 chunked LM-head bwd oracle");
    auto bwords = upload(dev, stream, words);
    constexpr uint32_t split = 32u;
    auto bdw0 = dev.create_buffer<float>(static_cast<size_t>(split) * H);
    auto bdw1 = dev.create_buffer<float>(static_cast<size_t>(CV - split) * H);
    luisa::qwen::train::LmHeadShard shards[2];
    for (uint32_t s = 0u; s < 2u; ++s) {
        const uint32_t offset = s == 0u ? 0u : split;
        const uint32_t n = s == 0u ? split : CV - split;
        shards[s].weights.storage = luisa::qwen::WeightStorage::bf16_packed;
        shards[s].weights.packed = bwords.view(static_cast<size_t>(offset * H / 2u), static_cast<size_t>((n * H + 1u) / 2u));
        shards[s].grad = s == 0u ? bdw0.view() : bdw1.view();
        shards[s].vocab_offset = offset;
        shards[s].vocab_count = n;
    }
    status_ok(loss.compute_chunked_lm_head(stream, bh, luisa::span<const luisa::qwen::train::LmHeadShard>{shards, 2u},
                                           bct, R, H, CV, chunk, -100, 0.1f, bloss, bdh, false),
              "chunked BF16 two-shard LM-head compute");
    auto got_dw0 = download(stream, bdw0, bdw0.size());
    auto got_dw1 = download(stream, bdw1, bdw1.size());
    got_dw0.insert(got_dw0.end(), got_dw1.begin(), got_dw1.end());
    metrics(download(stream, bloss, 1u), luisa::vector<float>{chunk_loss_ref}, 1e-5f, 0.999999f,
            "cross_entropy chunked BF16 two-shard loss");
    metrics(download(stream, bdh, bdh.size()), dh_ref, 1e-5f, 0.999999f,
            "cross_entropy chunked BF16 two-shard d_hidden");
    metrics(got_dw0, dw_ref, 1e-5f, 0.999999f,
            "cross_entropy chunked BF16 two-shard d_weight");
}

void test_grad_norm_and_optimizers(Device &dev, Stream &stream, Rng &rng) {
    auto norm_partial = dev.compile(kernels::make_grad_norm_sq_partial_kernel());
    auto norm_finalize = dev.compile(kernels::make_grad_norm_finalize_kernel());
    auto adamw_f32 = dev.compile(kernels::make_adamw_step_kernel(false, true));
    auto adamw_bf16 = dev.compile(kernels::make_adamw_step_kernel(true, true));
    auto adamw8_f32 = dev.compile(kernels::make_adamw_8bit_step_kernel(false, true));
    auto adamw8_bf16 = dev.compile(kernels::make_adamw_8bit_step_kernel(true, true));
    auto sgd_nesterov = dev.compile(kernels::make_sgd_step_kernel(true, true, false, true));
    auto sync_a = dev.compile(kernels::make_sync_a_log_to_ssm_a_kernel());
    auto dummy_f = dev.create_buffer<float>(1u);
    auto dummy_u = dev.create_buffer<uint32_t>(1u);
    constexpr uint32_t N = 513u;

    luisa::vector<float> grad0(N), grad1(17u);
    rng.fill(grad0, -0.4f, 0.4f);
    rng.fill(grad1, -0.4f, 0.4f);
    auto bg0 = upload(dev, stream, grad0);
    auto bg1 = upload(dev, stream, grad1);
    constexpr uint32_t blocks0 = ceil_div(N, 4096u), blocks1 = ceil_div(17u, 4096u);
    auto partial = dev.create_buffer<float>(blocks0 + blocks1);
    auto stats = dev.create_buffer<float>(2u);
    launch(stream, static_cast<uint64_t>(blocks0) * 256u, 256u, "grad norm partial0", [&](uint xn, uint yn) {
        return norm_partial(bg0, partial, N, 0u, 4096u).dispatch(xn, yn);
    });
    launch(stream, static_cast<uint64_t>(blocks1) * 256u, 256u, "grad norm partial1", [&](uint xn, uint yn) {
        return norm_partial(bg1, partial, 17u, blocks0, 4096u).dispatch(xn, yn);
    });
    luisa::vector<luisa::span<const float>> grad_slices;
    grad_slices.emplace_back(grad0);
    grad_slices.emplace_back(grad1);
    for (float max_norm : {0.0f, 0.05f}) {
        float norm_ref = 0.0f, clip_ref = 1.0f;
        status_ok(ref::ref_grad_norm<float>(grad_slices, max_norm, norm_ref, clip_ref), "grad norm oracle");
        launch(stream, 256u, 256u, "grad norm finalize", [&](uint xn, uint yn) {
            return norm_finalize(partial, stats, blocks0 + blocks1, max_norm).dispatch(xn, yn);
        });
        auto got = download(stream, stats, 2u);
        luisa::vector<float> want{norm_ref, clip_ref};
        metrics(got, want, 1e-6f, 0.999999f, max_norm == 0.0f ? "grad_norm unclipped" : "grad_norm clipped device scale");
    }

    luisa::vector<float> weight(N), m1(N), m2(N), grad(N);
    rng.fill(weight, -0.5f, 0.5f);
    rng.fill(m1, -0.05f, 0.05f);
    rng.fill(m2, 0.0f, 0.05f);
    rng.fill(grad, -0.3f, 0.3f);
    ref::RefAdamWConfig<float> cfg;
    cfg.lr = 1e-3f;
    cfg.weight_decay = 0.01f;
    constexpr uint64_t step = 2u;
    constexpr float clip = 0.37f;
    const float bc1 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta1), static_cast<long double>(step)));
    const float bc2 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta2), static_cast<long double>(step)));
    auto ref_w = weight, ref_m1 = m1, ref_m2 = m2;
    status_ok(ref::ref_adamw_step<float>(ref_w, ref_m1, ref_m2, grad, step, cfg, clip), "AdamW oracle");
    luisa::vector<float> stats_host{0.0f, clip};
    auto opt_stats = upload(dev, stream, stats_host);
    auto upload_opt_inputs = [&] {
        auto bw = upload(dev, stream, weight);
        auto bm1 = upload(dev, stream, m1);
        auto bm2 = upload(dev, stream, m2);
        auto bg = upload(dev, stream, grad);
        return std::tuple<decltype(bw), decltype(bm1), decltype(bm2), decltype(bg)>{std::move(bw), std::move(bm1), std::move(bm2), std::move(bg)};
    };
    auto expected_bf16 = [](luisa::span<const float> values) {
        luisa::vector<uint32_t> words((values.size() + 1u) / 2u, 0u);
        for (size_t i = 0u; i < values.size(); ++i) {
            words[i / 2u] |= static_cast<uint32_t>(host_f32_to_bf16_bits(values[i])) << ((i & 1u) * 16u);
        }
        return words;
    };
    {
        auto [bw, bm1, bm2, bg] = upload_opt_inputs();
        auto compute = dev.create_buffer<float>(N);
        launch(stream, (N + 1u) / 2u, 256u, "AdamW f32 plan", [&](uint xn, uint yn) {
            return adamw_f32(bw, bm1, bm2, bg, opt_stats, compute, dummy_u, N,
                             cfg.lr, cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps,
                             cfg.weight_decay).dispatch(xn, yn);
        });
        metrics(download(stream, bw, N), ref_w, 1e-6f, 0.999999f, "adamw fused master clipped wd on");
        metrics(download(stream, bm1, N), ref_m1, 1e-6f, 0.999999f, "adamw fused m1");
        metrics(download(stream, bm2, N), ref_m2, 1e-6f, 0.999999f, "adamw fused m2");
        metrics(download(stream, compute, N), ref_w, 1e-6f, 0.999999f, "adamw FP32 compute shadow");
        metrics(download(stream, bg, N), luisa::vector<float>(N, 0.0f), 0.0f, 1.0f, "adamw fused zero grad");
    }
    {
        auto [bw, bm1, bm2, bg] = upload_opt_inputs();
        auto packed = dev.create_buffer<uint32_t>((N + 1u) / 2u);
        launch(stream, (N + 1u) / 2u, 256u, "AdamW bf16 plan", [&](uint xn, uint yn) {
            return adamw_bf16(bw, bm1, bm2, bg, opt_stats, dummy_f, packed, N,
                              cfg.lr, cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps,
                              cfg.weight_decay).dispatch(xn, yn);
        });
        auto got = download(stream, packed, packed.size());
        auto want = expected_bf16(ref_w);
        check(got == want, "adamw BF16 shadow host_f32_to_bf16_bits bit-exact");
    }
    {
        auto no_wd = cfg;
        no_wd.weight_decay = 0.0f;
        auto want = weight, want_m1 = m1, want_m2 = m2;
        status_ok(ref::ref_adamw_step<float>(want, want_m1, want_m2, grad, step, no_wd, clip), "AdamW no-WD oracle");
        auto [bw, bm1, bm2, bg] = upload_opt_inputs();
        launch(stream, (N + 1u) / 2u, 256u, "AdamW no-WD plan", [&](uint xn, uint yn) {
            return adamw_f32(bw, bm1, bm2, bg, opt_stats, dummy_f, dummy_u, N,
                             no_wd.lr, no_wd.beta1, no_wd.beta2, bc1, bc2,
                             no_wd.eps, 0.0f).dispatch(xn, yn);
        });
        metrics(download(stream, bw, N), want, 1e-6f, 0.999999f, "adamw weight decay off");
    }

    luisa::vector<int8_t> codes1(N);
    luisa::vector<uint8_t> codes2(N);
    for (uint32_t i = 0u; i < N; ++i) {
        codes1[i] = static_cast<int8_t>(static_cast<int32_t>(i % 201u) - 100);
        codes2[i] = static_cast<uint8_t>((i * 37u) % 201u);
    }
    constexpr uint32_t qblocks = ceil_div(N, 256u);
    luisa::vector<float> scales1(qblocks), scales2(qblocks);
    for (uint32_t b = 0u; b < qblocks; ++b) {
        scales1[b] = 0.0007f * static_cast<float>(b + 1u);
        scales2[b] = 0.00003f * static_cast<float>(b + 1u);
    }
    auto pack_codes = [](auto const &codes) {
        luisa::vector<uint32_t> words((codes.size() + 3u) / 4u, 0u);
        for (size_t i = 0u; i < codes.size(); ++i) {
            words[i / 4u] |= static_cast<uint32_t>(static_cast<uint8_t>(codes[i])) << ((i & 3u) * 8u);
        }
        return words;
    };
    auto ref8_w = weight, ref8_s1 = scales1, ref8_s2 = scales2;
    auto ref8_c1 = codes1;
    auto ref8_c2 = codes2;
    status_ok(ref::ref_adamw_8bit_step<float>(ref8_w, ref8_c1, ref8_c2, ref8_s1, ref8_s2,
                                              grad, step, cfg, clip), "8-bit AdamW oracle");
    status_ok(ref::ref_adamw_8bit_step<float>(ref8_w, ref8_c1, ref8_c2, ref8_s1, ref8_s2,
                                              grad, step + 1u, cfg, clip), "8-bit AdamW second-step oracle");
    const float next_bc1 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta1), static_cast<long double>(step + 1u)));
    const float next_bc2 = 1.0f - static_cast<float>(std::pow(static_cast<long double>(cfg.beta2), static_cast<long double>(step + 1u)));
    auto words1 = pack_codes(codes1), words2 = pack_codes(codes2);
    auto run_8bit = [&](bool bf16) {
        auto bw = upload(dev, stream, weight);
        auto bg = upload(dev, stream, grad);
        auto bc1w = upload(dev, stream, words1);
        auto bc2w = upload(dev, stream, words2);
        auto bs1 = upload(dev, stream, scales1);
        auto bs2 = upload(dev, stream, scales2);
        auto compute = dev.create_buffer<float>(N);
        auto packed = dev.create_buffer<uint32_t>((N + 1u) / 2u);
        launch(stream, static_cast<uint64_t>(qblocks) * 256u, 256u, "8-bit AdamW plan", [&](uint xn, uint yn) {
            if (bf16) {
                return adamw8_bf16(bw, bc1w, bc2w, bs1, bs2, bg, opt_stats, dummy_f, packed,
                                   N, cfg.lr, cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps,
                                   cfg.weight_decay).dispatch(xn, yn);
            }
            return adamw8_f32(bw, bc1w, bc2w, bs1, bs2, bg, opt_stats, compute, dummy_u,
                              N, cfg.lr, cfg.beta1, cfg.beta2, bc1, bc2, cfg.eps,
                              cfg.weight_decay).dispatch(xn, yn);
        });
        // The second step must decode the codes/scales quantized by the first.
        stream << bg.copy_from(luisa::span<const float>{grad}) << synchronize();
        launch(stream, static_cast<uint64_t>(qblocks) * 256u, 256u, "8-bit AdamW second-step plan", [&](uint xn, uint yn) {
            if (bf16) {
                return adamw8_bf16(bw, bc1w, bc2w, bs1, bs2, bg, opt_stats, dummy_f, packed,
                                   N, cfg.lr, cfg.beta1, cfg.beta2, next_bc1, next_bc2, cfg.eps,
                                   cfg.weight_decay).dispatch(xn, yn);
            }
            return adamw8_f32(bw, bc1w, bc2w, bs1, bs2, bg, opt_stats, compute, dummy_u,
                              N, cfg.lr, cfg.beta1, cfg.beta2, next_bc1, next_bc2, cfg.eps,
                              cfg.weight_decay).dispatch(xn, yn);
        });
        auto got_w = download(stream, bw, N);
        auto got_s1 = download(stream, bs1, qblocks);
        auto got_s2 = download(stream, bs2, qblocks);
        auto got_c1 = download(stream, bc1w, bc1w.size());
        auto got_c2 = download(stream, bc2w, bc2w.size());
        auto got_bf = download(stream, packed, packed.size());
        return std::tuple<luisa::vector<float>, luisa::vector<float>, luisa::vector<float>,
                          luisa::vector<uint32_t>, luisa::vector<uint32_t>, luisa::vector<uint32_t>>{
            std::move(got_w), std::move(got_s1), std::move(got_s2),
            std::move(got_c1), std::move(got_c2), std::move(got_bf)};
    };
    auto got8 = run_8bit(false);
    metrics(std::get<0>(got8), ref8_w, 1e-5f, 0.999999f, "adamw_8bit two-step current-update and packed decode");
    metrics(std::get<1>(got8), ref8_s1, 1e-6f, 0.999999f, "adamw_8bit m1 scales");
    metrics(std::get<2>(got8), ref8_s2, 1e-6f, 0.999999f, "adamw_8bit m2 scales");
    check(std::get<3>(got8) == pack_codes(ref8_c1) && std::get<4>(got8) == pack_codes(ref8_c2),
          "adamw_8bit packed signed/unsigned codes bit-exact");
    auto got8_bf = run_8bit(true);
    check(std::get<5>(got8_bf) == expected_bf16(ref8_w), "adamw_8bit BF16 shadow bit-exact");
    auto fp_w = weight;
    luisa::vector<float> fp_m1(N), fp_m2(N);
    for (uint32_t i = 0u; i < N; ++i) {
        const uint32_t b = i / 256u;
        fp_m1[i] = static_cast<float>(codes1[i]) * scales1[b];
        fp_m2[i] = static_cast<float>(codes2[i]) * scales2[b];
    }
    status_ok(ref::ref_adamw_step<float>(fp_w, fp_m1, fp_m2, grad, step, cfg, clip), "FP32-vs-8bit AdamW oracle");
    status_ok(ref::ref_adamw_step<float>(fp_w, fp_m1, fp_m2, grad, step + 1u, cfg, clip), "FP32-vs-8bit AdamW second-step oracle");
    double sq = 0.0, ref_sq = 0.0;
    for (uint32_t i = 0u; i < N; ++i) {
        const double d = static_cast<double>(std::get<0>(got8)[i]) - fp_w[i];
        sq += d * d;
        ref_sq += static_cast<double>(fp_w[i]) * fp_w[i];
    }
    const double rel_rms = std::sqrt(sq / std::max(ref_sq, 1e-30));
    check(rel_rms <= 1e-2, "adamw_8bit vs FP32 rel_rms <= 1e-2",
          luisa::string{"rel_rms="} + std::to_string(rel_rms).c_str());

    ref::RefSgdConfig<float> sgd_cfg;
    sgd_cfg.lr = 1e-3f;
    sgd_cfg.momentum = 0.9f;
    sgd_cfg.weight_decay = 0.01f;
    sgd_cfg.nesterov = true;
    auto sgd_w = weight, sgd_m = m1;
    status_ok(ref::ref_sgd_step<float>(sgd_w, sgd_m, grad, step, sgd_cfg, clip), "SGD oracle");
    {
        auto bw = upload(dev, stream, weight);
        auto bm = upload(dev, stream, m1);
        auto bg = upload(dev, stream, grad);
        launch(stream, (N + 1u) / 2u, 256u, "SGD plan", [&](uint xn, uint yn) {
            return sgd_nesterov(bw, bm, bg, opt_stats, dummy_f, dummy_u, N,
                                sgd_cfg.lr, sgd_cfg.momentum, sgd_cfg.weight_decay,
                                static_cast<uint32_t>(step)).dispatch(xn, yn);
        });
        metrics(download(stream, bw, N), sgd_w, 1e-6f, 0.999999f, "sgd clipped coupled-WD nesterov");
        metrics(download(stream, bm, N), sgd_m, 1e-6f, 0.999999f, "sgd momentum buffer");
    }
    luisa::vector<float> a_log(32u), ssm_ref(32u);
    rng.fill(a_log, -2.0f, 1.0f);
    for (uint32_t i = 0u; i < 32u; ++i) { ssm_ref[i] = -std::exp(a_log[i]); }
    auto ba = upload(dev, stream, a_log);
    auto bssm = dev.create_buffer<float>(32u);
    launch(stream, 32u, 256u, "A-log sync plan", [&](uint xn, uint yn) {
        return sync_a(ba, bssm, 32u).dispatch(xn, yn);
    });
    metrics(download(stream, bssm, 32u), ssm_ref, 1e-6f, 0.999999f, "gdn_a A_log to ssm_a sync");
}

void test_optimizer_registry_wrapper(Device &dev, Stream &stream, Rng &rng) {
    luisa::qwen::Qwen35Geometry g;
    g.hidden = 8u;
    g.layers = 1u;
    g.ffn = 16u;
    g.vocab = 20u;
    g.q_heads = 2u;
    g.kv_heads = 1u;
    g.head_dim = 4u;
    g.q_proj_n = 8u;
    g.kv_proj_n = 4u;
    g.o_proj_k = 8u;
    g.rope_dims = 4u;
    g.gdn_qk_heads = 2u;
    g.gdn_v_heads = 4u;
    g.gdn_head_dim = 4u;
    g.gdn_qkv_n = 32u;
    g.gdn_z_n = 16u;
    g.gdn_gate_n = 4u;
    g.gdn_out_k = 16u;
    g.conv_kernel = 4u;
    g.full_attention_interval = 2u;
    luisa::qwen::train::TrainingConfig cfg;
    cfg.precision.compute = luisa::qwen::train::ComputePrecision::fp32;
    cfg.optimizer_kind = luisa::qwen::train::OptimizerKind::adamw;
    auto registry = luisa::qwen::train::ParameterRegistry::build_plan(g, cfg);
    status_ok(registry.status, "optimizer wrapper registry plan");
    if (!registry.ok()) { return; }
    status_ok(registry.value->set_requires_grad("model.norm.weight", false), "freeze output norm");
    luisa::vector<luisa::qwen::QwenDeviceTensor> tensors;
    luisa::vector<float> frozen_want;
    for (const auto &entry : registry.value->entries()) {
        luisa::qwen::QwenDeviceTensor tensor;
        tensor.role = entry.role;
        tensor.layer = entry.layer;
        tensor.name = entry.name;
        tensor.dims = entry.dims;
        tensor.element_count = entry.element_count;
        tensor.storage = luisa::qwen::WeightStorage::f32_dense;
        luisa::vector<float> values(static_cast<size_t>(entry.element_count));
        rng.fill(values, -0.2f, 0.2f);
        if (entry.role == luisa::qwen::QwenTensorRole::gdn_a) {
            for (auto &x : values) { x = -0.5f - std::abs(x); }
        }
        if (entry.role == luisa::qwen::QwenTensorRole::output_norm) { frozen_want = values; }
        tensor.f32 = upload(dev, stream, values);
        tensors.emplace_back(std::move(tensor));
    }
    auto weights = luisa::qwen::QwenDeviceWeights::from_device_tensors(std::move(tensors));
    status_ok(registry.value->allocate_device(dev, stream, weights), "optimizer wrapper registry allocate");
    luisa::vector<luisa::vector<float>> host_grads;
    for (auto &entry : registry.value->entries()) {
        if (!entry.requires_grad) { continue; }
        if (entry.role == luisa::qwen::QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                host_grads.emplace_back(shard.grad.size(), 0.05f);
                stream << shard.grad.copy_from(luisa::span<const float>{host_grads.back()}) << synchronize();
            }
        } else {
            host_grads.emplace_back(entry.grad.size(), 0.05f);
            stream << entry.grad.copy_from(luisa::span<const float>{host_grads.back()}) << synchronize();
        }
    }
    luisa::vector<luisa::span<const float>> grad_slices;
    for (const auto &grad : host_grads) { grad_slices.emplace_back(grad); }
    luisa::qwen::train::Optimizer optimizer;
    status_ok(optimizer.create(dev, stream, cfg), "optimizer host wrapper create");
    for (float max_norm : {0.0f, 0.001f}) {
        float norm_ref = 0.0f, clip_ref = 1.0f;
        status_ok(ref::ref_grad_norm<float>(grad_slices, max_norm, norm_ref, clip_ref), "registry grad norm oracle");
        status_ok(optimizer.compute_grad_norm(stream, *registry.value, max_norm), "registry grad norm compute");
        auto got = download_view(stream, optimizer.stats());
        metrics(got, luisa::vector<float>{norm_ref, clip_ref}, 1e-6f, 0.999999f,
                max_norm == 0.0f ? "optimizer registry grad norm unclipped" : "optimizer registry grad norm clipped");
    }
    status_ok(optimizer.step(stream, *registry.value, 1e-3f, 1u), "optimizer registry step");
    auto *frozen = registry.value->find("model.norm.weight");
    check(frozen != nullptr && !frozen->requires_grad, "optimizer requires_grad mask installed");
    if (frozen != nullptr) {
        metrics(download_view(stream, frozen->master_f32), frozen_want,
                0.0f, 1.0f, "optimizer requires_grad=false master untouched");
        metrics(download_view(stream, frozen->compute_w.f32), frozen_want,
                0.0f, 1.0f, "optimizer requires_grad=false compute untouched");
    }
    auto *a_param = registry.value->find("model.layers.0.linear_attn.A_log");
    check(a_param != nullptr, "optimizer gdn_a registry entry");
    if (a_param != nullptr) {
        auto masters = download_view(stream, a_param->master_f32);
        auto ssm = download_view(stream, a_param->compute_w.f32);
        for (size_t i = 0u; i < masters.size(); ++i) { ssm[i] += std::exp(masters[i]); }
        metrics(ssm, luisa::vector<float>(masters.size(), 0.0f), 1e-6f, 0.999999f,
                "optimizer gdn_a post-step ssm_a synchronization");
        metrics(download_view(stream, a_param->grad),
                luisa::vector<float>(a_param->grad.size(), 0.0f), 0.0f, 1.0f,
                "optimizer fused step zeroes registry grad");
        luisa::vector<float> again(a_param->grad.size(), 0.25f);
        stream << a_param->grad.copy_from(luisa::span<const float>{again}) << synchronize();
        status_ok(optimizer.zero_grad(stream, *registry.value), "optimizer explicit zero_grad");
        metrics(download_view(stream, a_param->grad),
                luisa::vector<float>(a_param->grad.size(), 0.0f), 0.0f, 1.0f,
                "optimizer explicit zero_grad clears grad");
    }

    // Also exercise full ParameterRegistry + Optimizer routing for 8-bit AdamW
    // (BF16 compute shadow) and SGD+Nesterov (F32 compute).
    auto pack_bf16_words = [](const luisa::vector<float> &vals) {
        luisa::vector<uint32_t> words((vals.size() + 1u) / 2u, 0u);
        for (size_t i = 0u; i < vals.size(); ++i) {
            const uint32_t bits = luisa::qwen::dsl::host_f32_to_bf16_bits(vals[i]);
            words[i / 2u] |= bits << ((i & 1u) * 16u);
        }
        return words;
    };
    for (auto kind : {luisa::qwen::train::OptimizerKind::adamw_8bit,
                      luisa::qwen::train::OptimizerKind::sgd}) {
        luisa::qwen::train::TrainingConfig cfg2;
        cfg2.optimizer_kind = kind;
        cfg2.precision.compute = (kind == luisa::qwen::train::OptimizerKind::adamw_8bit)
                                     ? luisa::qwen::train::ComputePrecision::bf16
                                     : luisa::qwen::train::ComputePrecision::fp32;
        if (kind == luisa::qwen::train::OptimizerKind::sgd) {
            cfg2.sgd.lr = 1e-3f;
            cfg2.sgd.momentum = 0.9f;
            cfg2.sgd.nesterov = true;
            cfg2.sgd.weight_decay = 0.01f;
        }
        auto reg2 = luisa::qwen::train::ParameterRegistry::build_plan(g, cfg2);
        status_ok(reg2.status, "optimizer wrapper extra mode plan");
        if (!reg2.ok()) { continue; }
        luisa::vector<luisa::qwen::QwenDeviceTensor> tensors2;
        for (const auto &entry : reg2.value->entries()) {
            luisa::qwen::QwenDeviceTensor tensor;
            tensor.role = entry.role;
            tensor.layer = entry.layer;
            tensor.name = entry.name;
            tensor.dims = entry.dims;
            tensor.element_count = entry.element_count;
            luisa::vector<float> values(static_cast<size_t>(entry.element_count));
            rng.fill(values, -0.2f, 0.2f);
            if (entry.role == luisa::qwen::QwenTensorRole::gdn_a) {
                for (auto &x : values) { x = -0.5f - std::abs(x); }
            }
            const bool use_bf16 = (cfg2.precision.compute == luisa::qwen::train::ComputePrecision::bf16) &&
                                  entry.apply_weight_decay;
            if (use_bf16) {
                tensor.storage = luisa::qwen::WeightStorage::bf16_packed;
                auto packed = pack_bf16_words(values);
                tensor.packed = dev.create_buffer<uint32_t>(packed.size());
                stream << tensor.packed.copy_from(luisa::span<const uint32_t>{packed}) << synchronize();
            } else {
                tensor.storage = luisa::qwen::WeightStorage::f32_dense;
                tensor.f32 = upload(dev, stream, values);
            }
            tensors2.emplace_back(std::move(tensor));
        }
        auto weights2 = luisa::qwen::QwenDeviceWeights::from_device_tensors(std::move(tensors2));
        auto alloc_st = reg2.value->allocate_device(dev, stream, weights2);
        status_ok(alloc_st, "optimizer wrapper extra mode allocate");
        if (!alloc_st.ok()) { continue; }
        for (auto &entry : reg2.value->entries()) {
            if (!entry.requires_grad) { continue; }
            if (entry.role == luisa::qwen::QwenTensorRole::token_embd) {
                for (auto &shard : entry.shards) {
                    luisa::vector<float> gr(shard.grad.size(), 0.05f);
                    stream << shard.grad.copy_from(luisa::span<const float>{gr}) << synchronize();
                }
            } else {
                luisa::vector<float> gr(entry.grad.size(), 0.05f);
                stream << entry.grad.copy_from(luisa::span<const float>{gr}) << synchronize();
            }
        }
        luisa::qwen::train::Optimizer opt2;
        status_ok(opt2.create(dev, stream, cfg2), "optimizer wrapper extra mode create");
        status_ok(opt2.compute_grad_norm(stream, *reg2.value, 1.0f), "optimizer wrapper extra mode grad norm");
        status_ok(opt2.step(stream, *reg2.value, 1e-3f, 1u), "optimizer wrapper extra mode step 1");
        auto *emb = reg2.value->find("model.embed_tokens.weight");
        check(emb != nullptr && !emb->shards.empty(), "optimizer wrapper extra mode emb present");
        if (emb != nullptr && !emb->shards.empty() &&
            emb->compute_w.storage == luisa::qwen::WeightStorage::bf16_packed) {
            auto master_host = download_view(stream, emb->shards[0].master_f32);
            auto packed_host = download_view(stream, emb->compute_w.packed);
            check(packed_host == pack_bf16_words(master_host),
                  "optimizer wrapper adamw_8bit BF16 shadow matches updated master");
        }
        auto *a2 = reg2.value->find("model.layers.0.linear_attn.A_log");
        if (a2 != nullptr) {
            auto masters = download_view(stream, a2->master_f32);
            auto ssm = download_view(stream, a2->compute_w.f32);
            luisa::vector<float> want_ssm(masters.size());
            for (size_t i = 0u; i < masters.size(); ++i) { want_ssm[i] = -std::exp(masters[i]); }
            metrics(ssm, want_ssm, 1e-6f, 0.999999f,
                    kind == luisa::qwen::train::OptimizerKind::adamw_8bit
                        ? "optimizer wrapper adamw_8bit gdn_a sync"
                        : "optimizer wrapper sgd gdn_a sync");
        }
    }
}

}// namespace

int main(int argc, char **argv) {
    unbuffered_output();
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr, "usage: %s <backend>\n  backend is explicit: cuda or vk (no fallback).\n", argv[0]);
        return 2;
    }
    Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    if (!device) {
        std::fprintf(stderr, "failed to create device for backend '%s'.\n", argv[1]);
        return 2;
    }
    auto stream = device.create_stream();
    std::printf("Qwen M1b Part-1+2 training operators; backend: %s\n", device.backend_name().data());
    Rng rng;
    test_gemm(device, stream, rng);
    test_rmsnorm(device, stream, rng);
    test_gdn_gated_norm(device, stream, rng);
    test_rope(device, stream, rng);
    test_attn_prepare(device, stream, rng);
    test_attention(device, stream, rng);
    test_swiglu(device, stream, rng);
    test_gdn_conv_and_gates(device, stream, rng);
    test_gdn_qk_norm(device, stream, rng);
    test_gdn_recurrent(device, stream, rng);
    test_embedding(device, stream, rng);
    test_cross_entropy(device, stream, rng);
    test_grad_norm_and_optimizers(device, stream, rng);
    test_optimizer_registry_wrapper(device, stream, rng);
    return summarize("test_qwen_train_ops", argv[1]);
}
