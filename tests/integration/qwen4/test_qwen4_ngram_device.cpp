// Qwen4-35B-A3B N-gram (PLE / Engram) subsystem -- device regression test
// (Plan 02).
//
// Usage: test_qwen4_ngram_device <dx|vk|cuda> (explicit argv[1], no skip)
//
// Covers:
//  - Qwen4PleNgramProvider in BOTH host_fiber and device_shader modes across
//    ALL four PLE formats (BF16 / Q8_0 / Q5_1 / IQ4_NL) for head_dim = 32
//    (mock_small: Q8_0 rows are 34 B and IQ4_NL rows 18 B, NOT 4-byte
//    multiples) and head_dim = 128, with device_max_shard_bytes forced tiny so
//    the BindlessArray always holds >= 4 shards. Parity between host_fiber,
//    device_shader and the FP64-free CPU oracle is BIT-EXACT (every format
//    decodes through single-rounding products only).
//  - The Layer-0 overlap flow: begin_lookup -> unrelated GPU work ->
//    finish_and_materialize into a command list -> submit.
//  - Fail-closed device_vram_budget_bytes preflight: out_of_memory, never a
//    silent host-mode fallback.
//  - The downstream PLE block on GPU DSL kernels: per-branch RMSNorm +
//    signed-sqrt gate (make_qwen4_ple_kv_norm_gate_kernel) and the RMSNorm +
//    dilation-3 causal depthwise conv4 + SiLU residual add
//    (make_qwen4_ple_dilated_conv4_silu_add_kernel) against the FP64 CPU
//    oracles, plus chunked (1/3/5/6 and all-1) vs full-prefill BIT-EXACT
//    equivalence across 15 tokens (longer than the 9-sample history), for
//    hidden = 128 and hidden = 2048, in both norm conventions.

#include "qwen_device_test_utils.h"

#include <luisa/dsl/sugar.h>
#include <luisa/luisa-compute.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/qwen4/qwen4_ngram.h"

#include <cstring>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace qwen_test;

namespace
{

bool exact_f32(luisa::span<const float> got, luisa::span<const float> want, const char* name)
{
    if (got.size() != want.size())
    {
        check(false, name, "size mismatch");
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i)
    {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0)
        {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "index %zu: device=%.9g expected=%.9g (exact)", i, double(got[i]), double(want[i]));
            check(false, name, buf);
            return false;
        }
    }
    check(true, name);
    return true;
}

Qwen4Geometry ple_geometry(uint32_t head_dim)
{
    auto g = Qwen4Geometry::mock_small();
    g.ple_head_dim = head_dim;
    return g;
}

luisa::vector<uint32_t> make_tokens(Rng& rng, uint32_t vocab, uint32_t n, int64_t eos, int64_t pad)
{
    luisa::vector<uint32_t> tokens(n);
    for (auto& t : tokens)
    {
        t = static_cast<uint32_t>(rng.next() % vocab);
    }
    tokens[n / 3u] = static_cast<uint32_t>(eos);
    tokens[(2u * n) / 3u] = static_cast<uint32_t>(pad);
    return tokens;
}

// ---------------------------------------------------------------------------
// Lookup parity: host_fiber vs device_shader vs CPU oracle, all formats x
// head_dims, multi-shard bindless, overlap flow, stats sanity.
// ---------------------------------------------------------------------------
void test_lookup_parity(Device& dev, Stream& stream)
{
    constexpr uint32_t kMaxTokens = 64u;
    for (const auto fmt : {Qwen4PleFormat::bf16, Qwen4PleFormat::q8_0, Qwen4PleFormat::q5_1,
                            Qwen4PleFormat::iq4_nl })
    {
        for (const uint32_t head_dim : { 32u, 128u })
        {
            const auto g = ple_geometry(head_dim);
            auto mock_r = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, fmt);
            check(mock_r.ok(), "mock generate");
            if (!mock_r.ok()) { continue; }
            auto &mock = *mock_r.value;
            const uint32_t embed = g.ple_embed_dim();
            char label[160];

            Rng rng{0xC0FFEE00ull + 17u * static_cast<uint32_t>(fmt) + head_dim};
            const auto tokens = make_tokens(rng, g.vocab_size, 37u, mock.hash_params.ple_eos_token_id, mock.hash_params.ple_pad_token_id);
            // CPU oracle (single contiguous pass).
            luisa::vector<float> want(tokens.size() * embed);
            Qwen4PleTokenHistory oracle_h{};
            const auto oracle_status = ref_qwen4_ple_lookup(
                g, mock.hash_params, fmt, mock.ple_table_bytes, tokens,
                qwen4_ple_initial_history(mock.hash_params), oracle_h, want
            );
            check(oracle_status.ok(), "oracle lookup");

            // ---- host_fiber mode ------------------------------------------
            Qwen4NgramConfig host_cfg;
            host_cfg.mode = Qwen4NgramMode::host_fiber;
            host_cfg.ple_format = fmt;
            auto host_r = Qwen4PleNgramProvider::create_from_mock(
                dev, stream, mock, host_cfg, Qwen4OptimizationCaps{}, kMaxTokens
            );
            std::snprintf(label, sizeof(label), "host create fmt=%u hd=%u", static_cast<unsigned>(fmt), head_dim);
            check(host_r.ok(), label, host_r.ok() ? "" : host_r.status.message);
            if (!host_r.ok()) { continue; }
            auto host_provider = std::move(*host_r.value);
            luisa::vector<float> got_host;
            {
                auto dst = dev.create_buffer<float>(want.size());
                Qwen4PleTokenHistory h{};
                Qwen4PleNgramProvider::LookupStats stats{};
                const auto s = host_provider->lookup_to_buffer(
                    stream, dst.view(), tokens, qwen4_ple_initial_history(mock.hash_params), h,
                    &stats
                );
                check(s.ok(), "host lookup_to_buffer");
                got_host = download(stream, dst, want.size());
                std::snprintf(label, sizeof(label), "host == oracle fmt=%u hd=%u", static_cast<unsigned>(fmt), head_dim);
                exact_f32(got_host, want, label);
                std::snprintf(label, sizeof(label), "host history fmt=%u hd=%u", static_cast<unsigned>(fmt), head_dim);
                check(h.prev1 == oracle_h.prev1 && h.prev2 == oracle_h.prev2, label);
                check(stats.rows_fetched == static_cast<uint64_t>(tokens.size()) * 16u, "host rows_fetched");
                check(stats.h2d_bytes == want.size() * sizeof(float), "host h2d_bytes");
                check(stats.workers_used >= 1u, "host workers_used");
                check(host_provider->host_table_bytes() == mock.ple_table_bytes.size(), "host table bytes");
                check(host_provider->pinned_staging_bytes() == (host_provider->staging_is_pinned() ? uint64_t(kMaxTokens) * embed * sizeof(float) : 0u), "host pinned staging accounting");
            }

            // ---- device_shader mode (tiny shards -> >= 4 bindless slots) ---
            Qwen4NgramConfig dev_cfg;
            dev_cfg.mode = Qwen4NgramMode::device_shader;
            dev_cfg.ple_format = fmt;
            dev_cfg.device_max_shard_bytes = 16u * 1024u;
            auto dev_r = Qwen4PleNgramProvider::create_from_mock(
                dev, stream, mock, dev_cfg, Qwen4OptimizationCaps{}, kMaxTokens
            );
            std::snprintf(label, sizeof(label), "device create fmt=%u hd=%u", static_cast<unsigned>(fmt), head_dim);
            check(dev_r.ok(), label, dev_r.ok() ? "" : dev_r.status.message);
            if (!dev_r.ok()) { continue; }
            auto dev_provider = std::move(*dev_r.value);
            std::snprintf(label, sizeof(label), "shard count >= 4 fmt=%u hd=%u (got %u)", static_cast<unsigned>(fmt), head_dim, dev_provider->shard_count());
            check(dev_provider->shard_count() >= 4u, label);
            check(dev_provider->device_table_bytes() >= mock.ple_table_bytes.size(), "device table bytes");
            {
                auto dst = dev.create_buffer<float>(want.size());
                Qwen4PleTokenHistory h{};
                Qwen4PleNgramProvider::LookupStats stats{};
                const auto s = dev_provider->lookup_to_buffer(
                    stream, dst.view(), tokens, qwen4_ple_initial_history(mock.hash_params), h,
                    &stats
                );
                check(s.ok(), "device lookup_to_buffer");
                const auto got_dev = download(stream, dst, want.size());
                std::snprintf(label, sizeof(label), "device == oracle fmt=%u hd=%u", static_cast<unsigned>(fmt), head_dim);
                exact_f32(got_dev, want, label);
                std::snprintf(label, sizeof(label), "device == host fmt=%u hd=%u", static_cast<unsigned>(fmt), head_dim);
                exact_f32(got_dev, got_host, label);
                check(h.prev1 == oracle_h.prev1 && h.prev2 == oracle_h.prev2, "device history");
                check(stats.rows_fetched == static_cast<uint64_t>(tokens.size()) * 16u, "device rows_fetched");
                check(stats.h2d_bytes == tokens.size() * 6u * sizeof(uint32_t), "device h2d_bytes (triples)");
            }

            // ---- Layer-0 overlap flow: begin -> dummy GPU work -> finish ---
            {
                auto scratch = dev.create_buffer<float>(4096u);
                auto                 fill    = dev.compile(Kernel1D{ [](BufferVar<float> buf, Float v, UInt n) noexcept {
                    set_block_size(128u);
                    const UInt i = dispatch_x();
                    $if (i < n) { buf.write(i, v); };
                }});
                auto dst = dev.create_buffer<float>(want.size());
                CommandList cmd{};
                Qwen4PleTokenHistory h{};
                const auto sb = host_provider->begin_lookup(
                    tokens, qwen4_ple_initial_history(mock.hash_params), h
                );
                check(sb.ok(), "overlap begin_lookup (host)");
                // Unrelated Layer-0 GPU work while the fiber gather runs.
                stream << fill(scratch.view(), 1.0f, 4096u).dispatch(4096u);
                Qwen4PleNgramProvider::LookupStats stats{};
                const auto sf =
                    host_provider->finish_and_materialize(stream, cmd, dst.view(), &stats);
                check(sf.ok(), "overlap finish (host)");
                stream << cmd.commit() << compute::synchronize();
                const auto got = download(stream, dst, want.size());
                exact_f32(got, want, "overlap host == oracle");
                check(stats.fiber_wall_ms >= 0.0 && stats.wait_stall_ms >= 0.0, "overlap stats measured");

                CommandList cmd2{};
                Qwen4PleTokenHistory h2{};
                check(dev_provider->begin_lookup(tokens, qwen4_ple_initial_history(mock.hash_params), h2).ok(), "overlap begin_lookup (device)");
                stream << fill(scratch.view(), 2.0f, 4096u).dispatch(4096u);
                Qwen4PleNgramProvider::LookupStats stats2{};
                check(dev_provider->finish_and_materialize(stream, cmd2, dst.view(), &stats2).ok(), "overlap finish (device)");
                stream << cmd2.commit() << compute::synchronize();
                const auto got2 = download(stream, dst, want.size());
                exact_f32(got2, want, "overlap device == oracle");
            }

            // ---- chunked prefill + decode through the device provider -----
            {
                auto dst = dev.create_buffer<float>(want.size());
                Qwen4PleTokenHistory h = qwen4_ple_initial_history(mock.hash_params);
                luisa::vector<float> got(want.size());
                uint32_t t0 = 0u;
                for (const uint32_t cs : { 13u, 1u, 23u })
                {
                    auto s = dev_provider->lookup_to_buffer(
                        stream, dst.view(t0 * embed, cs * embed),
                        luisa::span<const uint32_t>{ tokens.data() + t0, cs }, h, h
                    );
                    check(s.ok(), "chunked device lookup");
                    auto part = download(stream, dst, want.size());
                    std::memcpy(got.data() + t0 * embed, part.data() + t0 * embed, cs * embed * sizeof(float));
                    t0 += cs;
                }
                // final single-token decode steps
                for (; t0 < tokens.size(); ++t0)
                {
                    auto s = dev_provider->lookup_to_buffer(
                        stream, dst.view(t0 * embed, embed),
                        luisa::span<const uint32_t>{ tokens.data() + t0, 1u }, h, h
                    );
                    check(s.ok(), "decode device lookup");
                    auto part = download(stream, dst, want.size());
                    std::memcpy(got.data() + t0 * embed, part.data() + t0 * embed, embed * sizeof(float));
                }
                exact_f32(got, want, "device chunked+decode == oracle");
                check(h.prev1 == oracle_h.prev1 && h.prev2 == oracle_h.prev2, "device chunked history");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wide dispatch: T = 17000 forces 68000 lookup warp-groups, past the 65535
// groups-per-dimension envelope, so the 2D grid flattening
// (min(groups, 65535), ceil(groups / 65535)) is genuinely exercised.
// ---------------------------------------------------------------------------
void test_wide_dispatch_flattening(Device& dev, Stream& stream)
{
    constexpr uint32_t T = 17000u;
    const auto g = ple_geometry(32u);
    auto mock_r = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::q8_0);
    check(mock_r.ok(), "mock generate (wide)");
    if (!mock_r.ok()) { return; }
    auto &mock = *mock_r.value;
    const uint32_t embed = g.ple_embed_dim();
    Rng rng{0x1DE0ull};
    luisa::vector<uint32_t> tokens(T);
    for (auto& t : tokens)
    {
        t = static_cast<uint32_t>(rng.next() % g.vocab_size);
    }
    tokens[T / 2u] = static_cast<uint32_t>(mock.hash_params.ple_eos_token_id);

    luisa::vector<float> want(tokens.size() * embed);
    Qwen4PleTokenHistory oracle_h{};
    check(ref_qwen4_ple_lookup(g, mock.hash_params, Qwen4PleFormat::q8_0, mock.ple_table_bytes, tokens, qwen4_ple_initial_history(mock.hash_params), oracle_h, want).ok(), "oracle lookup (wide)");

    Qwen4NgramConfig host_cfg;
    host_cfg.mode = Qwen4NgramMode::host_fiber;
    host_cfg.ple_format = Qwen4PleFormat::q8_0;
    auto host_r         = Qwen4PleNgramProvider::create_from_mock(dev, stream, mock, host_cfg, Qwen4OptimizationCaps{}, T);
    check(host_r.ok(), "host create (wide)");
    Qwen4NgramConfig dev_cfg;
    dev_cfg.mode = Qwen4NgramMode::device_shader;
    dev_cfg.ple_format = Qwen4PleFormat::q8_0;
    dev_cfg.device_max_shard_bytes = 16u * 1024u;
    auto dev_r                     = Qwen4PleNgramProvider::create_from_mock(dev, stream, mock, dev_cfg, Qwen4OptimizationCaps{}, T);
    check(dev_r.ok(), "device create (wide)");
    if (!host_r.ok() || !dev_r.ok()) { return; }
    auto host_provider = std::move(*host_r.value);
    auto dev_provider = std::move(*dev_r.value);
    check(dev_provider->shard_count() >= 4u, "wide shard count >= 4");

    auto dst = dev.create_buffer<float>(want.size());
    Qwen4PleTokenHistory h{};
    check(host_provider->lookup_to_buffer(stream, dst.view(), tokens, qwen4_ple_initial_history(mock.hash_params), h).ok(), "host lookup (wide)");
    const auto got_host = download(stream, dst, want.size());
    exact_f32(got_host, want, "wide host == oracle (flattened grid)");

    Qwen4PleTokenHistory h2{};
    check(dev_provider->lookup_to_buffer(stream, dst.view(), tokens, qwen4_ple_initial_history(mock.hash_params), h2).ok(), "device lookup (wide)");
    const auto got_dev = download(stream, dst, want.size());
    exact_f32(got_dev, want, "wide device == oracle (flattened grid)");
    exact_f32(got_dev, got_host, "wide device == host (flattened grid)");
}

// ---------------------------------------------------------------------------
// Fail-closed VRAM preflight.
// ---------------------------------------------------------------------------
void test_vram_fail_closed(Device& dev, Stream& stream)
{
    auto mock_r = Qwen4MockCheckpoint::generate(Qwen4Geometry::mock_small(), 0xBEEFull, Qwen4PleFormat::bf16);
    check(mock_r.ok(), "mock generate (vram)");
    if (!mock_r.ok()) { return; }
    const uint64_t table_bytes = mock_r.value->ple_table_bytes.size();
    Qwen4NgramConfig cfg;
    cfg.mode = Qwen4NgramMode::device_shader;
    cfg.ple_format = Qwen4PleFormat::bf16;
    cfg.device_vram_budget_bytes = table_bytes - 1u;
    auto r                       = Qwen4PleNgramProvider::create_from_mock(dev, stream, *mock_r.value, cfg, Qwen4OptimizationCaps{}, 16u);
    check(!r.ok(), "over-budget device table is refused");
    check(r.status.code == StatusCode::out_of_memory, "refusal is out_of_memory");
    check(r.status.message.find("--ngram-mode host") != luisa::string::npos, "refusal advises --ngram-mode host");
    cfg.device_vram_budget_bytes = table_bytes;
    auto ok                      = Qwen4PleNgramProvider::create_from_mock(dev, stream, *mock_r.value, cfg, Qwen4OptimizationCaps{}, 16u);
    check(ok.ok(), "exact-budget device table passes the preflight");
}

// ---------------------------------------------------------------------------
// Downstream PLE block: GPU DSL kernels vs FP64 oracles + chunked bit-exact.
// ---------------------------------------------------------------------------
void test_ple_block(Device& dev, Stream& stream, uint32_t hidden)
{
    auto g = Qwen4Geometry::mock_small();
    g.hidden_size = hidden;
    const uint32_t C = g.hc_streams;
    const uint32_t H = g.hidden_size;
    const uint32_t sw = C * H;
    const uint32_t K = g.ple_conv_kernel;
    const uint32_t D = g.ple_conv_dilation;
    const uint32_t hist_len = (K - 1u) * D;
    constexpr uint32_t T = 15u;
    constexpr float eps = 1.0e-6f;
    char label[160];

    Rng rng{0xB10C5EEDull + hidden};
    luisa::vector<float> X(T * sw), Km(T * sw), V(T * H), w_k(H), w_q(H), norm_w(sw),
        conv_w(sw * K), hist_in(hist_len * sw);
    rng.fill(X, -1.0f, 1.0f);
    rng.fill(Km, -1.0f, 1.0f);
    rng.fill(V, -1.0f, 1.0f);
    rng.fill(w_k, -0.1f, 0.1f);
    rng.fill(w_q, -0.1f, 0.1f);
    rng.fill(norm_w, -0.1f, 0.1f);
    rng.fill(conv_w, -0.5f, 0.5f);
    rng.fill(hist_in, -1.0f, 1.0f);

    auto gate_kernel = dev.compile(make_qwen4_ple_kv_norm_gate_kernel());
    auto conv_kernel = dev.compile(make_qwen4_ple_dilated_conv4_silu_add_kernel());
    const auto shared_stride = qwen4_ple_gamma_stride(C, H, w_k.size(), w_q.size());
    check(shared_stride.ok() && *shared_stride.value == 0u, "shared [H] gamma uses zero stride");
    if (!shared_stride.ok()) { return; }
    auto plan = qwen4_ple_plan_warp_dispatch(uint64_t(T) * C);
    check(plan.ok(), "warp dispatch plan");
    if (!plan.ok()) { return; }

    auto X_buf = upload(dev, stream, X);
    auto K_buf = upload(dev, stream, Km);
    auto V_buf = upload(dev, stream, V);
    auto wk_buf = upload(dev, stream, w_k);
    auto wq_buf = upload(dev, stream, w_q);
    auto norm_buf = upload(dev, stream, norm_w);
    auto convw_buf = upload(dev, stream, conv_w);
    auto hist_in_buf = upload(dev, stream, hist_in);
    auto gv_buf = dev.create_buffer<float>(T * sw);
    auto X_full_buf = upload(dev, stream, X);
    auto hist_full_buf = dev.create_buffer<float>(hist_len * sw);

    // ---- full prefill on device --------------------------------------------
    stream << gate_kernel(X_buf.view(), K_buf.view(), V_buf.view(), wk_buf.view(), wq_buf.view(), gv_buf.view(), T, C, H, eps, 1u, *shared_stride.value)
                    .dispatch(plan.value->threads_x, plan.value->threads_y)
           << conv_kernel(gv_buf.view(), norm_buf.view(), convw_buf.view(), hist_in_buf.view(), X_full_buf.view(), hist_full_buf.view(), T, C, H, K, D, eps, 1u)
                    .dispatch(plan.value->threads_x, plan.value->threads_y)
           << synchronize();
    const auto gv_dev = download(stream, gv_buf, T * sw);
    const auto X_dev = download(stream, X_full_buf, T * sw);
    const auto hist_dev = download(stream, hist_full_buf, hist_len * sw);

    // ---- FP64 CPU oracle ----------------------------------------------------
    luisa::vector<float> gv_ref(T * sw), X_ref(T * sw), hist_ref(hist_len * sw);
    std::memcpy(X_ref.data(), X.data(), X.size() * sizeof(float));
    check(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::one_plus_w, X, Km, V, w_k, w_q, gv_ref).ok(), "oracle gate");
    check(ref_qwen4_ple_dilated_conv4_silu_add(g, eps, Qwen4NormConvention::one_plus_w, gv_ref, norm_w, conv_w, hist_in, X_ref, hist_ref).ok(), "oracle conv");
    std::snprintf(label, sizeof(label), "gate device vs FP64 oracle (H=%u)", hidden);
    check_close(gv_dev, gv_ref, 1e-5f, 1e-4f, label);
    std::snprintf(label, sizeof(label), "conv+X device vs FP64 oracle (H=%u)", hidden);
    check_close(X_dev, X_ref, 1e-5f, 1e-4f, label);
    std::snprintf(label, sizeof(label), "history device vs FP64 oracle (H=%u)", hidden);
    check_close(hist_dev, hist_ref, 1e-5f, 1e-4f, label);

    // ---- chunked (1,3,5,6) vs full: BIT-EXACT on the same device ------------
    const auto run_chunked = [&](luisa::span<const uint32_t> chunks, uint32_t one_plus_w,
                                 luisa::vector<float> &gv_out, luisa::vector<float> &X_out,
                                 luisa::vector<float> &hist_out) {
        auto gv_c = dev.create_buffer<float>(T * sw);
        auto X_c = upload(dev, stream, X);
        auto hist_a = upload(dev, stream, hist_in);
        auto hist_b = dev.create_buffer<float>(hist_len * sw);
        uint32_t t0 = 0u;
        bool flip = false;
        for (const uint32_t cs : chunks)
        {
            auto hist_in_view = flip ? hist_b.view() : hist_a.view();
            auto hist_out_view = flip ? hist_a.view() : hist_b.view();
            stream << gate_kernel(X_c.view(t0 * sw, cs * sw), K_buf.view(t0 * sw, cs * sw), V_buf.view(t0 * H, cs * H), wk_buf.view(), wq_buf.view(), gv_c.view(t0 * sw, cs * sw), cs, C, H, eps, one_plus_w, *shared_stride.value)
                                .dispatch(plan.value->threads_x, plan.value->threads_y)
                   << conv_kernel(gv_c.view(t0 * sw, cs * sw), norm_buf.view(), convw_buf.view(), hist_in_view, X_c.view(t0 * sw, cs * sw), hist_out_view, cs, C, H, K, D, eps, one_plus_w)
                                .dispatch(plan.value->threads_x, plan.value->threads_y)
                   << synchronize();
            flip = !flip;
            t0 += cs;
        }
        gv_out = download(stream, gv_c, T * sw);
        X_out = download(stream, X_c, T * sw);
        auto &final_hist = flip ? hist_b : hist_a;
        hist_out = download(stream, final_hist, hist_len * sw);
    };
    luisa::vector<float> gv_c, X_c, hist_c;
    const uint32_t chunks_a[] = {1u, 3u, 5u, 6u};
    run_chunked(luisa::span<const uint32_t>{chunks_a, 4u}, 1u, gv_c, X_c, hist_c);
    std::snprintf(label, sizeof(label), "chunked(1,3,5,6) gv bit-exact (H=%u)", hidden);
    exact_f32(gv_c, gv_dev, label);
    std::snprintf(label, sizeof(label), "chunked(1,3,5,6) X bit-exact (H=%u)", hidden);
    exact_f32(X_c, X_dev, label);
    std::snprintf(label, sizeof(label), "chunked(1,3,5,6) history bit-exact (H=%u)", hidden);
    exact_f32(hist_c, hist_dev, label);
    const uint32_t chunks_b[] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
    run_chunked(luisa::span<const uint32_t>{chunks_b, 15u}, 1u, gv_c, X_c, hist_c);
    std::snprintf(label, sizeof(label), "decode(all-1) gv bit-exact (H=%u)", hidden);
    exact_f32(gv_c, gv_dev, label);
    std::snprintf(label, sizeof(label), "decode(all-1) X bit-exact (H=%u)", hidden);
    exact_f32(X_c, X_dev, label);
    std::snprintf(label, sizeof(label), "decode(all-1) history bit-exact (H=%u)", hidden);
    exact_f32(hist_c, hist_dev, label);

    // ---- direct (non 1+w) norm convention vs the FP64 oracle ----------------
    luisa::vector<float> gv_ref0(T * sw), X_ref0(T * sw), hist_ref0(hist_len * sw);
    std::memcpy(X_ref0.data(), X.data(), X.size() * sizeof(float));
    check(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::direct, X, Km, V, w_k, w_q, gv_ref0).ok(), "oracle gate (direct)");
    check(ref_qwen4_ple_dilated_conv4_silu_add(g, eps, Qwen4NormConvention::direct, gv_ref0, norm_w, conv_w, hist_in, X_ref0, hist_ref0).ok(), "oracle conv (direct)");
    auto gv_buf0 = dev.create_buffer<float>(T * sw);
    auto X_buf0 = upload(dev, stream, X);
    auto hist_buf0 = dev.create_buffer<float>(hist_len * sw);
    stream << gate_kernel(X_buf.view(), K_buf.view(), V_buf.view(), wk_buf.view(), wq_buf.view(), gv_buf0.view(), T, C, H, eps, 0u, *shared_stride.value)
                    .dispatch(plan.value->threads_x, plan.value->threads_y)
           << conv_kernel(gv_buf0.view(), norm_buf.view(), convw_buf.view(), hist_in_buf.view(), X_buf0.view(), hist_buf0.view(), T, C, H, K, D, eps, 0u)
                    .dispatch(plan.value->threads_x, plan.value->threads_y)
           << synchronize();
    std::snprintf(label, sizeof(label), "gate direct-convention vs oracle (H=%u)", hidden);
    check_close(download(stream, gv_buf0, T * sw), gv_ref0, 1e-5f, 1e-4f, label);

    // ---- per-stream gammas: the real qwen4exp checkpoint's [C*H] norm weights ---
    // w_k/w_q are ple_norm_key / ple_norm_query (8192,) = [H, C]; the kernel must
    // read w_k[c*H + i] for stream c (gamma_stride = H).
    {
        luisa::vector<float> w_k_sw(sw), w_q_sw(sw);
        for (uint32_t c = 0u; c < C; ++c)
        {
            const float scale = 0.25f + 0.5f * float(c);
            for (uint32_t i = 0u; i < H; ++i)
            {
                w_k_sw[c * H + i] = scale * w_k[i];
                w_q_sw[c * H + i] = (2.0f - scale) * w_q[i];
            }
        }
        auto wk_sw     = upload(dev, stream, w_k_sw);
        auto wq_sw     = upload(dev, stream, w_q_sw);
        auto gv_sw_buf = dev.create_buffer<float>(T * sw);
        stream << gate_kernel(X_buf.view(), K_buf.view(), V_buf.view(), wk_sw.view(), wq_sw.view(), gv_sw_buf.view(), T, C, H, eps, 1u, H)
                      .dispatch(plan.value->threads_x, plan.value->threads_y)
               << synchronize();
        luisa::vector<float> gv_sw_ref(T * sw);
        check(ref_qwen4_ple_kv_norm_gate(g, eps, Qwen4NormConvention::one_plus_w, X, Km, V, w_k_sw, w_q_sw, gv_sw_ref).ok(), "oracle gate (per-stream gammas)");
        std::snprintf(label, sizeof(label), "gate per-stream gammas vs FP64 oracle (H=%u)", hidden);
        const auto gv_sw = download(stream, gv_sw_buf, T * sw);
        check_close(gv_sw, gv_sw_ref, 1e-5f, 1e-4f, label);
        bool any_diff = false;
        for (uint32_t i = H; i < sw; ++i)
        {
            if (std::fabs(gv_sw[i] - gv_dev[i]) > 1e-3f) { any_diff = true; }
        }
        std::snprintf(label, sizeof(label), "gate per-stream gammas differ from shared (H=%u)", hidden);
        check(any_diff, label);
    }
    std::snprintf(label, sizeof(label), "conv direct-convention vs oracle (H=%u)", hidden);
    check_close(download(stream, X_buf0, T * sw), X_ref0, 1e-5f, 1e-4f, label);
    std::snprintf(label, sizeof(label), "history direct-convention vs oracle (H=%u)", hidden);
    check_close(download(stream, hist_buf0, hist_len * sw), hist_ref0, 1e-5f, 1e-4f, label);
}

}// namespace

int main(int argc, char** argv)
{
    unbuffered_output();
    if (argc < 2 || argv[1][0] == '\0')
    {
        std::fprintf(stderr, "usage: %s <dx|vk|cuda>\n"
                     "  backend is explicit; no default, no weights needed.\n",
                     argv[0]);
        return 2;
    }
    Context ctx{argv[0]};
    auto dev = ctx.create_device(argv[1]);
    if (!dev)
    {
        std::fprintf(stderr, "failed to create device for backend '%s'\n", argv[1]);
        return 2;
    }
    auto stream = dev.create_stream();
    std::printf("backend: %s\n", luisa::string(dev.backend_name()).c_str());

    test_lookup_parity(dev, stream);
    test_wide_dispatch_flattening(dev, stream);
    test_vram_fail_closed(dev, stream);
    test_ple_block(dev, stream, 128u);
    test_ple_block(dev, stream, 2048u);

    return summarize("qwen4 ngram/ple device", argv[1]);
}
