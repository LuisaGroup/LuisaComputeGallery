// Qwen4-35B-A3B weight store -- device regression test (Plan 01).
//
// Usage: test_qwen4_weights_device <dx|vk|cuda>   (explicit argv[1], no skip)
//
// Covers:
//  - Qwen4WeightStore::create from a real written mock GGUF split AND
//    create_from_mock, across BF16 / FP8 E4M3 / Q8_0 / W4A16: persistent
//    tensors read back BIT-EXACT against the host packers, expert waves read
//    back bit-exact through the resolved sub-region views, wave dedup and
//    hit/miss accounting, MTP expert waves.
//  - Tight-VRAM multi-wave eviction with mock_offload_stress (128 x 768 KiB
//    BF16 experts): waves churn the sparse pool, persistent tensors NEVER
//    evict (readback stays bit-exact after the churn), evicted experts reload
//    bit-identical, the wave-size contract fails closed before evicting.
//  - --no-offload (disable_offload): every expert persistent; create() fails
//    closed out_of_memory when they cannot fit.
//
// The ONLY allowed skip is a backend without sparse-buffer support.
#include "qwen_device_test_utils.h"

#include <luisa/luisa-compute.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/qwen4/qwen4_weights.h"
#include "inference/qwen4/qwen4_expert_directory.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace qwen_test;

namespace
{

struct TempDir {
    luisa::filesystem::path path;
    TempDir()
    {
        path = luisa::filesystem::temp_directory_path() /
               ("lcqwen4_weights_device_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        luisa::filesystem::create_directories(path);
    }
    ~TempDir()
    {
        std::error_code ec;
        luisa::filesystem::remove_all(path, ec);
    }
};

template<typename T>
[[nodiscard]] luisa::vector<T> download_view(Stream& stream, BufferView<T> view)
{
    luisa::vector<T> out(view.size());
    if (view.size() != 0u)
    {
        stream << view.copy_to(luisa::span<T>{out}) << synchronize();
    }
    return out;
}

bool exact_u32(luisa::span<const uint32_t> got, luisa::span<const uint32_t> want, const char* name)
{
    if (got.size() != want.size())
    {
        check(false, name, "size mismatch");
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i)
    {
        if (got[i] != want[i])
        {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "index %zu: device=0x%08x expected=0x%08x (exact)", i, got[i], want[i]);
            check(false, name, buf);
            return false;
        }
    }
    check(true, name);
    return true;
}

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

// Round every value through BF16 (the mock GGUF stores matrices as BF16).
[[nodiscard]] luisa::vector<float> bf16_rounded(luisa::span<const float> values)
{
    luisa::vector<float> out(values.size());
    for (size_t i = 0; i < values.size(); ++i)
    {
        out[i] = bf16_to_f32(f32_to_bf16(values[i]));
    }
    return out;
}

struct PackedMatrix {
    luisa::vector<uint32_t> words;
    luisa::vector<float> scales;
};

[[nodiscard]] PackedMatrix pack_expected(luisa::span<const float> values, uint64_t k, uint64_t n, Qwen4WeightFormat fmt, uint32_t group)
{
    PackedMatrix out;
    const uint64_t elements = k * n;
    const uint64_t words =
        fmt == Qwen4WeightFormat::bf16 ? (elements + 1u) / 2u : fmt == Qwen4WeightFormat::fp8_e4m3 ? (elements + 3u) / 4u :
                                                            fmt == Qwen4WeightFormat::q8_0         ? elements / 4u :
                                                                                                     elements / 8u;
    const uint64_t scales =
        fmt == Qwen4WeightFormat::bf16 ? 0u : fmt == Qwen4WeightFormat::fp8_e4m3 ? n * ((k + 63u) / 64u) :
                                          fmt == Qwen4WeightFormat::q8_0         ? n * (k / 32u) :
                                                                                   n * (k / group);
    out.words.resize(static_cast<size_t>(words));
    out.scales.resize(static_cast<size_t>(scales));
    const auto s = qwen4_pack_matrix_f32(values, k, n, fmt, group, out.words, out.scales);
    if (!s.ok())
    {
        check(false, "pack_expected", s.message);
    }
    return out;
}

// Verify one persistent tensor's device bytes against the expected packing.
void verify_persistent(Stream& stream, const Qwen4WeightStore& store, Qwen4TensorRole role, uint32_t layer, luisa::span<const float> values, uint64_t rows, uint64_t cols, Qwen4WeightFormat fmt, uint32_t group, bool source_is_bf16, const char* name)
{
    const auto *t = store.persistent(role, layer);
    if (t == nullptr)
    {
        check(false, name, "persistent tensor missing from the store");
        return;
    }
    if (t->is_f32)
    {
        auto got = download_view(stream, t->f32);
        exact_f32(got, values, name);
        return;
    }
    const auto src = source_is_bf16 ? bf16_rounded(values) : luisa::vector<float>{values.begin(), values.end()};
    const auto expected = pack_expected(src, cols, rows, fmt, group);
    auto got_words = download_view(stream, t->data);
    exact_u32(got_words, expected.words, name);
    if (!expected.scales.empty())
    {
        auto got_scales = download_view(stream, t->scales);
        exact_f32(got_scales, expected.scales, name);
    }
}

// Verify one expert wave's device bytes against the expected packing.
void verify_wave(Stream& stream, const Qwen4WeightStore::ExpertWaveGuard& guard, const Qwen4MockCheckpoint& mock, Qwen4WeightFormat fmt, uint32_t group, bool source_is_bf16, const char* name)
{
    const auto &views = guard.views();
    for (const auto& v : views)
    {
        const auto *x = mock.find_expert(v.layer, v.is_mtp, v.expert_id);
        if (x == nullptr)
        {
            check(false, name, "mock expert missing");
            return;
        }
        const auto gate = source_is_bf16 ? bf16_rounded(x->gate) : x->gate;
        const auto up = source_is_bf16 ? bf16_rounded(x->up) : x->up;
        const auto down = source_is_bf16 ? bf16_rounded(x->down) : x->down;
        const auto              gate_p       = pack_expected(gate, mock.geometry.hidden_size, mock.geometry.moe_intermediate_size, fmt, group);
        const auto              up_p         = pack_expected(up, mock.geometry.hidden_size, mock.geometry.moe_intermediate_size, fmt, group);
        const auto              down_p       = pack_expected(down, mock.geometry.moe_intermediate_size, mock.geometry.hidden_size, fmt, group);
        luisa::vector<uint32_t> want_gate_up = gate_p.words;
        want_gate_up.insert(want_gate_up.end(), up_p.words.begin(), up_p.words.end());
        auto got_gate_up = download_view(stream, v.gate_up);
        exact_u32(got_gate_up, want_gate_up, name);
        auto got_down = download_view(stream, v.down);
        exact_u32(got_down, down_p.words, name);
        if (!gate_p.scales.empty())
        {
            luisa::vector<float> want_scales = gate_p.scales;
            want_scales.insert(want_scales.end(), up_p.scales.begin(), up_p.scales.end());
            auto got_scales = download_view(stream, v.scales_gate_up);
            exact_f32(got_scales, want_scales, name);
            auto got_scales_down = download_view(stream, v.scales_down);
            exact_f32(got_scales_down, down_p.scales, name);
        }
    }
}

// One full-format pass over the mock_small checkpoint.
void run_format(Device& device, Stream& stream, Qwen4WeightFormat fmt, uint32_t group, const char* fmt_name)
{
    const auto g = Qwen4Geometry::mock_small(true);
    TempDir tmp;
    auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
    check(mock.ok(), "mock generate");
    if (!mock.ok()) { return; }
    luisa::filesystem::path split1, split2;
    check((*mock.value).write_gguf_split(tmp.path, "mock", &split1, &split2).ok(), "mock write split");
    auto gguf = GgufSplitSet::open(split1);
    check(gguf.ok(), "split open");
    if (!gguf.ok()) { return; }
    auto model = Qwen4Model::load(*gguf.value, true);
    check(model.ok(), "model load");
    if (!model.ok()) { return; }

    Qwen4WeightConfig cfg;
    cfg.format = fmt;
    cfg.w4_group = group;
    cfg.max_reserved_bytes = 2ull * 1024ull * 1024ull * 1024ull; // everything fits
    auto store = Qwen4WeightStore::create(device, stream, *gguf.value, *model.value, cfg);
    check(store.ok(), fmt_name);
    if (!store.ok())
    {
        std::printf("  create failed: %s\n", store.status.message.c_str());
        return;
    }
    auto &s = **store.value;
    // Persistent spot checks across every role family (GGUF BF16 source).
    verify_persistent(stream, s, Qwen4TensorRole::token_embd, kQwen4GlobalLayer, (*mock.value).find(Qwen4TensorRole::token_embd)->values, g.vocab_size, g.hidden_size, fmt, group, true, "persistent token_embd");
    verify_persistent(stream, s, Qwen4TensorRole::lm_head, kQwen4GlobalLayer, (*mock.value).find(Qwen4TensorRole::lm_head)->values, g.vocab_size, g.hidden_size, fmt, group, true, "persistent lm_head");
    verify_persistent(stream, s, Qwen4TensorRole::attn_hc_down, 2u, (*mock.value).find(Qwen4TensorRole::attn_hc_down, 2u)->values, g.hc_bottleneck, g.stream_width(), fmt, group, true, "persistent hc_down");
    verify_persistent(stream, s, Qwen4TensorRole::attn_hc_norm, 0u, (*mock.value).find(Qwen4TensorRole::attn_hc_norm, 0u)->values, g.stream_width(), 1u, fmt, group, false, "persistent hc_norm (f32)");
    verify_persistent(stream, s, Qwen4TensorRole::gdn_qkv_proj, 0u, (*mock.value).find(Qwen4TensorRole::gdn_qkv_proj, 0u)->values, g.gdn_qkv_dim(), g.hidden_size, fmt, group, true, "persistent gdn_qkv");
    verify_persistent(stream, s, Qwen4TensorRole::gdn_conv1d_weight, 0u, (*mock.value).find(Qwen4TensorRole::gdn_conv1d_weight, 0u)->values, g.gdn_qkv_dim(), g.gdn_conv_kernel, fmt, group, false, "persistent gdn_conv (f32)");
    verify_persistent(stream, s, Qwen4TensorRole::qsa_q_gate_proj, 3u, (*mock.value).find(Qwen4TensorRole::qsa_q_gate_proj, 3u)->values, 2u * g.qsa_q_dim(), g.hidden_size, fmt, group, true, "persistent qsa_q_gate");
    verify_persistent(stream, s, Qwen4TensorRole::moe_router, 1u, (*mock.value).find(Qwen4TensorRole::moe_router, 1u)->values, g.moe_num_experts, g.hidden_size, fmt, group, true, "persistent router");
    verify_persistent(stream, s, Qwen4TensorRole::ple_k_proj, 1u, (*mock.value).find(Qwen4TensorRole::ple_k_proj, 1u)->values, g.stream_width(), g.ple_embed_dim(), fmt, group, true, "persistent ple_k");
    verify_persistent(stream, s, Qwen4TensorRole::mtp_fc_hidden, kQwen4GlobalLayer, (*mock.value).find(Qwen4TensorRole::mtp_fc_hidden)->values, g.hidden_size, g.hidden_size, fmt, group, true, "persistent mtp_fc");
    // Expert wave: dedup + views + hit/miss accounting.
    {
        const uint32_t ids[] = {0u, 0u, 1u, 2u, 1u};
        auto wave = s.acquire_expert_wave(0u, false, ids);
        check(wave.ok(), "expert wave acquire");
        if (wave.ok())
        {
            check(wave.value->views().size() == 3u, "wave deduplicates ids");
            check(wave.value->cache_hits() + wave.value->cache_misses() == 3u, "wave hit/miss accounting");
            verify_wave(stream, *wave.value, *mock.value, fmt, group, true, "expert wave bytes");
        }
    }
    // Second acquire of the same experts: all hits, zero uploads.
    {
        const uint32_t ids[] = {0u, 1u, 2u};
        auto wave = s.acquire_expert_wave(0u, false, ids);
        check(wave.ok(), "expert wave reacquire");
        if (wave.ok())
        {
            check(wave.value->cache_hits() == 3u && wave.value->cache_misses() == 0u, "resident wave is all hits");
            check(wave.value->upload_bytes_delta() == 0u, "resident wave uploads nothing");
        }
    }
    // MTP expert wave.
    {
        const uint32_t ids[] = {3u, 4u};
        auto wave = s.acquire_expert_wave(0u, true, ids);
        check(wave.ok(), "mtp expert wave acquire");
        if (wave.ok())
        {
            check(wave.value->views().size() == 2u && wave.value->views()[0].is_mtp, "mtp wave views");
            verify_wave(stream, *wave.value, *mock.value, fmt, group, true, "mtp wave bytes");
        }
    }
    // Router-hit importance update is accepted.
    {
        const uint32_t hits[] = {1u, 5u};
        check(s.record_router_hits(0u, false, hits).ok(), "record_router_hits");
    }
    // create_from_mock: bytes come from the FP32 masters (no BF16 rounding).
    auto store2 = Qwen4WeightStore::create_from_mock(device, stream, *mock.value, cfg);
    check(store2.ok(), "create_from_mock");
    if (store2.ok())
    {
        const uint32_t ids[] = {0u, 1u};
        auto wave = (**store2.value).acquire_expert_wave(1u, false, ids);
        check(wave.ok(), "mock wave acquire");
        if (wave.ok())
        {
            verify_wave(stream, *wave.value, *mock.value, fmt, group, false, "mock wave bytes");
        }
        verify_persistent(stream, **store2.value, Qwen4TensorRole::moe_router, 0u, (*mock.value).find(Qwen4TensorRole::moe_router, 0u)->values, g.moe_num_experts, g.hidden_size, fmt, group, false, "mock persistent router");
    }
}

// Tight-VRAM multi-wave eviction stress with mock_offload_stress.
void run_offload_stress(Device& device, Stream& stream, uint32_t tile_bytes)
{
    const auto g = Qwen4Geometry::mock_offload_stress(false);
    TempDir tmp;
    auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
    check(mock.ok(), "stress mock generate");
    if (!mock.ok()) { return; }
    luisa::filesystem::path split1, split2;
    check((*mock.value).write_gguf_split(tmp.path, "stress", &split1, &split2).ok(), "stress write split");
    auto gguf = GgufSplitSet::open(split1);
    check(gguf.ok(), "stress split open");
    if (!gguf.ok()) { return; }
    auto model = Qwen4Model::load(*gguf.value, false);
    check(model.ok(), "stress model load");
    if (!model.ok()) { return; }

    Qwen4WeightConfig cfg;
    cfg.format = Qwen4WeightFormat::bf16;
    // Probe pass: learn the exact persistent footprint and the page size.
    uint64_t persistent_bytes = 0u;
    uint64_t page_bytes = 0u;
    {
        cfg.max_reserved_bytes = 4ull * 1024ull * 1024ull * 1024ull;
        auto probe = Qwen4WeightStore::create(device, stream, *gguf.value, *model.value, cfg);
        check(probe.ok(), "stress probe create");
        if (!probe.ok()) { return; }
        persistent_bytes = (**probe.value).persistent_bytes();
        page_bytes = (**probe.value).buffer_stats().page_size_bytes;
        check(persistent_bytes > 0u && page_bytes >= 2ull * 1024ull * 1024ull, "stress probe geometry");
        check((**probe.value).offload_logical_bytes() == 128ull * 768ull * 1024ull, "stress offload logical bytes = 96 MiB");
    }
    // Tight budget: persistent + exactly 8 expert pages.
    const uint64_t tight = persistent_bytes + 8ull * page_bytes;
    cfg.max_reserved_bytes = tight;
    auto store = Qwen4WeightStore::create(device, stream, *gguf.value, *model.value, cfg);
    check(store.ok(), "stress tight create");
    if (!store.ok())
    {
        std::printf("  tight create failed: %s\n", store.status.message.c_str());
        return;
    }
    auto &s = **store.value;
    check(s.max_wave_experts() == 8u, "stress max_wave_experts == 8");
    // A wave above the contract fails closed BEFORE evicting anything.
    {
        uint32_t ids[9];
        for (uint32_t i = 0u; i < 9u; ++i)
        {
            ids[i] = i;
        }
        const auto stats_before = s.buffer_stats();
        auto wave = s.acquire_expert_wave(0u, false, ids);
        check(!wave.ok() && wave.status.code == StatusCode::out_of_memory, "stress oversized wave is out_of_memory");
        check(s.buffer_stats().eviction_count == stats_before.eviction_count, "stress oversized wave evicted nothing");
    }
    // Churn: 6 waves of 8 experts over layers 0 and 1 (48 experts = 24+ pages
    // through an 8-page pool).
    uint64_t total_misses = 0u;
    for (uint32_t w = 0u; w < 6u; ++w)
    {
        const uint32_t layer = w < 4u ? 0u : 1u;
        const uint32_t base = (w % 4u) * 8u;
        uint32_t ids[8];
        for (uint32_t i = 0u; i < 8u; ++i)
        {
            ids[i] = base + i;
        }
        auto wave = s.acquire_expert_wave(layer, false, ids);
        check(wave.ok(), "stress wave acquire");
        if (!wave.ok()) { continue; }
        total_misses += wave.value->cache_misses();
        verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true, "stress wave bytes");
        // The guard is destroyed here (unpin) before the next wave.
    }
    const auto churned = s.buffer_stats();
    check(churned.eviction_count > 0u, "stress evictions happened");
    check(total_misses > 0u, "stress misses happened");
    // Persistent tensors NEVER evicted: readback still bit-exact after churn.
    verify_persistent(stream, s, Qwen4TensorRole::token_embd, kQwen4GlobalLayer, (*mock.value).find(Qwen4TensorRole::token_embd)->values, g.vocab_size, g.hidden_size, Qwen4WeightFormat::bf16, 64u, true, "stress persistent survives churn");
    verify_persistent(stream, s, Qwen4TensorRole::moe_router, 0u, (*mock.value).find(Qwen4TensorRole::moe_router, 0u)->values, g.moe_num_experts, g.hidden_size, Qwen4WeightFormat::bf16, 64u, true, "stress router survives churn");
    // Re-acquiring the first wave reloads evicted experts bit-identically.
    {
        const uint32_t ids[] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        auto wave = s.acquire_expert_wave(0u, false, ids);
        check(wave.ok(), "stress reload wave acquire");
        if (wave.ok())
        {
            check(wave.value->cache_misses() > 0u, "stress reload had misses");
            verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true, "stress reloaded bytes bit-identical");
        }
        check(s.buffer_stats().reload_count > 0u, "stress reload counter moved");
    }
    s.trim_free_heaps();
    stream.synchronize();

    // disable_offload: everything persistent.
    {
        Qwen4WeightConfig pcfg;
        pcfg.format = Qwen4WeightFormat::bf16;
        pcfg.disable_offload = true;
        pcfg.max_reserved_bytes = persistent_bytes + 128ull * 768ull * 1024ull +
                                  16ull * 1024ull * 1024ull;
        auto pstore = Qwen4WeightStore::create(device, stream, *gguf.value, *model.value, pcfg);
        check(pstore.ok(), "no-offload create");
        if (pstore.ok())
        {
            auto &ps = **pstore.value;
            check(ps.max_wave_experts() == g.moe_num_experts, "no-offload wave covers every expert");
            const uint32_t ids[] = {0u, 31u};
            auto wave = ps.acquire_expert_wave(2u, false, ids);
            check(wave.ok(), "no-offload wave acquire");
            if (wave.ok())
            {
                check(wave.value->cache_misses() == 0u, "no-offload experts always resident");
                verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true, "no-offload wave bytes");
            }
        }
        // ...and fails closed when the experts cannot fit.
        pcfg.max_reserved_bytes = persistent_bytes + 1024ull * 1024ull;
        auto too_small = Qwen4WeightStore::create(device, stream, *gguf.value, *model.value, pcfg);
        check(!too_small.ok() && too_small.status.code == StatusCode::out_of_memory, "no-offload OOM fails closed");
    }
    (void)tile_bytes;
}

// PR-7B: ExpertWaveGuard::mark_submitted() reader-fence contract and the
// manager's fenced eviction path under a tight budget (no full-stream
// synchronize fallback once every unit has a wave fence).
void run_wave_fence_tests(Device& device, Stream& stream)
{
    const auto g = Qwen4Geometry::mock_offload_stress(false);
    auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
    check(mock.ok(), "fence: mock generate");
    if (!mock.ok()) { return; }
    Qwen4WeightConfig cfg;
    cfg.format = Qwen4WeightFormat::bf16;
    cfg.max_reserved_bytes = 4ull * 1024ull * 1024ull * 1024ull;
    auto probe = Qwen4WeightStore::create_from_mock(device, stream, *mock.value, cfg);
    check(probe.ok(), "fence: probe create");
    if (!probe.ok()) { return; }
    const uint64_t persistent_bytes = (**probe.value).persistent_bytes();
    const uint64_t page_bytes = (**probe.value).buffer_stats().page_size_bytes;
    cfg.max_reserved_bytes = persistent_bytes + 8ull * page_bytes;
    auto store = Qwen4WeightStore::create_from_mock(device, stream, *mock.value, cfg);
    check(store.ok(), "fence: tight store create");
    if (!store.ok()) { return; }
    auto &s = **store.value;
    check(s.max_wave_experts() == 8u, "fence: max_wave_experts == 8");
    const uint32_t ids_a[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    const uint32_t ids_b[8] = {8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u};
    const uint32_t ids_c[8] = {16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u};
    {
        auto wave = s.acquire_expert_wave(0u, false, ids_a);
        check(wave.ok(), "fence: wave a acquire");
        if (!wave.ok()) { return; }
        // A never-submitted guard has no fence; the first mark_submitted()
        // signals the reader timeline and returns the assigned fence, and a
        // second call is a no-op returning 0.
        check(wave.value->mark_submitted() > 0u, "fence: mark_submitted returns a fence");
        check(wave.value->mark_submitted() == 0u, "fence: second mark_submitted is a no-op");
        auto moved = std::move(*wave.value);
        check(moved.mark_submitted() == 0u, "fence: moved-from mark_submitted is a no-op");
        verify_wave(stream, moved, *mock.value, Qwen4WeightFormat::bf16, 64u, true, "fence: wave a bytes");
    }
    const auto after_a = s.buffer_stats();
    check(after_a.reader_fence_count >= 1u, "fence: wave a signaled a reader fence");
    check(after_a.eviction_full_sync_count == 0u,
          "fence: wave a acquisition did not use the untracked full-stream fallback");
    // Second wave (8 more experts) still fits the 8-page budget: no eviction,
    // every unit carries its map+upload fence until the wave fences it.
    {
        auto wave = s.acquire_expert_wave(0u, false, ids_b);
        check(wave.ok(), "fence: wave b acquire");
        if (!wave.ok()) { return; }
        const auto mid = s.buffer_stats();
        check(mid.eviction_count == after_a.eviction_count, "fence: wave b fits without eviction");
        check(wave.value->mark_submitted() > 0u, "fence: wave b mark_submitted");
        verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true,
                    "fence: wave b bytes");
    }
    const auto after_b = s.buffer_stats();
    // Third wave under the same 8-page budget must evict wave a's units; the
    // eviction waits on their reader fence, never on a full-stream synchronize.
    {
        auto wave = s.acquire_expert_wave(0u, false, ids_c);
        check(wave.ok(), "fence: wave c acquire");
        if (!wave.ok()) { return; }
        const auto mid = s.buffer_stats();
        check(mid.eviction_count > after_b.eviction_count, "fence: wave c evicted earlier units");
        check(mid.eviction_full_sync_count == after_b.eviction_full_sync_count,
              "fence: fenced victims evict without the full-stream fallback");
        check(mid.reader_wait_count + mid.reader_wait_skipped_count >
                  after_b.reader_wait_count + after_b.reader_wait_skipped_count,
              "fence: eviction went through the reader-fence path");
        check(wave.value->mark_submitted() > 0u, "fence: wave c mark_submitted");
        verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true,
                    "fence: wave c bytes");
    }
    // Reload wave a (evicted units remap and are uploaded again): the fresh
    // map+upload fence is assigned before any view acquisition, so the next
    // acquisition does not full-sync.
    {
        auto wave = s.acquire_expert_wave(0u, false, ids_a);
        check(wave.ok(), "fence: wave a reload acquire");
        if (wave.ok())
        {
            wave.value->mark_submitted();
            verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true,
                        "fence: wave a reloaded bytes");
        }
    }
    const auto final_stats = s.buffer_stats();
    check(final_stats.eviction_full_sync_count == 0u,
          "fence: all three waves used the reader-fence path only");
    check(final_stats.reload_count > 0u, "fence: reloads happened");
    s.trim_free_heaps();
    stream.synchronize();
}

// PR-6A: expert device directory tests (persistent, sparse-resident,
// evicted/remapped VAs, MTP channel, invalid/zero addresses, slot mapping,
// bindless cleanliness after build).
void run_directory_tests(Device& device, Stream& stream)
{
    const bool is_cuda = luisa::string_view{device.backend_name()} == "cuda";
    // ---- (a) persistent store (disable_offload): all slots valid & stable --
    {
        const auto g = Qwen4Geometry::mock_small(false);
        auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
        check(mock.ok(), "dir: mock generate");
        if (!mock.ok()) { return; }
        Qwen4WeightConfig cfg;
        cfg.format = Qwen4WeightFormat::bf16;
        cfg.disable_offload = true;
        cfg.max_reserved_bytes = 2ull * 1024ull * 1024ull * 1024ull;
        auto store = Qwen4WeightStore::create_from_mock(device, stream, *mock.value, cfg);
        check(store.ok(), "dir: persistent store create");
        if (!store.ok()) { return; }
        auto dir = Qwen4ExpertDirectory::build(device, stream, **store.value);
        check(dir.ok(), "dir: persistent build");
        if (!dir.ok())
        {
            std::printf("  dir build failed: %s : %s\n", dir.status.message.c_str(),
                        dir.status.detail.c_str());
            return;
        }
        auto &d = **dir.value;
        const uint32_t E = g.moe_num_experts;
        const uint32_t L = g.num_layers;
        check(d.slot_count() == L * E, "dir: persistent slot count == layers*experts (no MTP)");
        check(!d.has_mtp(), "dir: persistent has_mtp false");
        check(d.slot_of(0u, false, 0u) == 0u, "dir: slot_of layer0 e0");
        check(d.slot_of(2u, false, 3u) == 2u * E + 3u, "dir: slot_of layer2 e3");
        check(d.entries().size() == d.slot_count(), "dir: entries sized");
        check(!d.bindless().dirty(), "dir: bindless clean after build");
        for (uint32_t layer = 0u; layer < L; ++layer)
        {
            for (uint32_t e = 0u; e < E; ++e)
            {
                const auto &ent = d.entries()[d.slot_of(layer, false, e)];
                check((ent.flags & 1u) != 0u, "dir: entry valid flag");
                check((ent.flags & 2u) == 0u, "dir: entry trunk flag");
                if (is_cuda)
                {
                    check(ent.device_address != 0u, "dir: persistent CUDA address nonzero");
                }
                else
                {
                    check(ent.device_address == 0u, "dir: non-CUDA device_address is 0");
                }
            }
        }
        if (is_cuda)
        {
            check(d.has_cuda_address_table(), "dir: CUDA address table present");
            check(d.address_table().size() == d.slot_count(), "dir: CUDA address table size");
            check(d.host_address_table().size() == d.slot_count(), "dir: host address table size");
            auto dev_addrs = download_view(stream, d.address_table());
            check(dev_addrs.size() == d.host_address_table().size(), "dir: downloaded address size");
            bool same = dev_addrs.size() == d.host_address_table().size();
            for (size_t i = 0u; same && i < dev_addrs.size(); ++i)
            {
                same = dev_addrs[i] == d.host_address_table()[i];
            }
            check(same, "dir: device address table == host table");
            auto vv = (**store.value).expert_virtual_view(1u, false, 2u);
            check(vv.ok(), "dir: store virtual view");
            if (vv.ok())
            {
                check(vv.value->device_address == d.host_address_table()[d.slot_of(1u, false, 2u)],
                      "dir: persistent address matches store virtual view");
            }
            check(d.tracked_device_bytes() == static_cast<uint64_t>(d.slot_count()) * sizeof(uint64_t),
                  "dir: tracked bytes == address table bytes");
        }
        else
        {
            check(!d.has_cuda_address_table(), "dir: non-CUDA has no address table");
            check(d.tracked_device_bytes() == 0u, "dir: non-CUDA tracked bytes 0");
        }
    }
    // ---- (b) MTP channel: slots include trunk + MTP, MTP flag set ----------
    {
        const auto g = Qwen4Geometry::mock_small(true);
        auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
        check(mock.ok(), "dir mtp: mock generate");
        if (!mock.ok()) { return; }
        Qwen4WeightConfig cfg;
        cfg.format = Qwen4WeightFormat::bf16;
        cfg.disable_offload = true;
        cfg.enable_mtp = true;
        cfg.max_reserved_bytes = 2ull * 1024ull * 1024ull * 1024ull;
        auto store = Qwen4WeightStore::create_from_mock(device, stream, *mock.value, cfg);
        check(store.ok(), "dir mtp: store create");
        if (!store.ok()) { return; }
        auto dir = Qwen4ExpertDirectory::build(device, stream, **store.value);
        check(dir.ok(), "dir mtp: build");
        if (!dir.ok()) { return; }
        auto &d = **dir.value;
        const uint32_t E = g.moe_num_experts;
        const uint32_t L = g.num_layers;
        check(d.has_mtp(), "dir mtp: has_mtp true");
        check(d.trunk_slot_count() == L * E, "dir mtp: trunk slot count");
        check(d.slot_count() == (L + 1u) * E, "dir mtp: total slots == (layers+1)*experts");
        check(d.slot_of(0u, true, 3u) == L * E + 3u, "dir mtp: mtp slot mapping");
        const auto &ment = d.entries()[d.slot_of(0u, true, 3u)];
        check((ment.flags & 1u) != 0u && (ment.flags & 2u) != 0u, "dir mtp: mtp entry flags");
        check(ment.layer == 0u && ment.expert_id == 3u, "dir mtp: mtp entry layer/expert");
    }
    // ---- (c) sparse Offload store: evicted/remapped VAs stay stable --------
    {
        const auto g = Qwen4Geometry::mock_offload_stress(false);
        auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
        check(mock.ok(), "dir sparse: mock generate");
        if (!mock.ok()) { return; }
        Qwen4WeightConfig cfg;
        cfg.format = Qwen4WeightFormat::bf16;
        cfg.max_reserved_bytes = 4ull * 1024ull * 1024ull * 1024ull;
        auto probe = Qwen4WeightStore::create_from_mock(device, stream, *mock.value, cfg);
        check(probe.ok(), "dir sparse: probe create");
        if (!probe.ok()) { return; }
        const uint64_t persistent_bytes = (**probe.value).persistent_bytes();
        const uint64_t page_bytes = (**probe.value).buffer_stats().page_size_bytes;
        cfg.max_reserved_bytes = persistent_bytes + 8ull * page_bytes;
        auto store = Qwen4WeightStore::create_from_mock(device, stream, *mock.value, cfg);
        check(store.ok(), "dir sparse: tight store create");
        if (!store.ok()) { return; }
        auto &s = **store.value;
        auto dir = Qwen4ExpertDirectory::build(device, stream, s);
        check(dir.ok(), "dir sparse: build on tight store");
        if (!dir.ok()) { return; }
        auto &d = **dir.value;
        check(d.slot_count() == g.num_layers * g.moe_num_experts, "dir sparse: slot count");
        luisa::vector<uint64_t> addr_before;
        if (is_cuda) { addr_before = d.host_address_table(); }
        for (uint32_t w = 0u; w < 6u; ++w)
        {
            const uint32_t layer = w < 4u ? 0u : 1u;
            const uint32_t base = (w % 4u) * 8u;
            uint32_t ids[8];
            for (uint32_t i = 0u; i < 8u; ++i) { ids[i] = base + i; }
            auto wave = s.acquire_expert_wave(layer, false, ids);
            check(wave.ok(), "dir sparse: wave acquire during churn");
            if (!wave.ok()) { continue; }
            verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true, "dir sparse: wave bytes after build");
        }
        stream.synchronize();
        check(s.buffer_stats().eviction_count > 0u, "dir sparse: churn evicted pages");
        if (is_cuda)
        {
            check(d.host_address_table() == addr_before, "dir sparse: address table stable across eviction/remap");
            auto dev_addrs = download_view(stream, d.address_table());
            check(dev_addrs == addr_before, "dir sparse: device address table stable across eviction/remap");
        }
        auto dir2 = Qwen4ExpertDirectory::build(device, stream, s);
        check(dir2.ok(), "dir sparse: rebuild");
        if (dir2.ok())
        {
            check((*dir2.value)->slot_count() == d.slot_count(), "dir sparse: rebuild slot count");
            if (is_cuda)
            {
                check((*dir2.value)->host_address_table() == d.host_address_table(),
                      "dir sparse: rebuild address table identical");
            }
        }
    }
    // ---- (d) invalid / zero address validation + bad blob views -----------
    {
        uint64_t good[4] = {0x1000ull, 0x2000ull, 0x3000ull, 0x4000ull};
        check(Qwen4ExpertDirectory::validate_address_table(luisa::span<const uint64_t>{good, 4u}, 256u).ok(),
              "dir: valid address table accepted");
        uint64_t zero[4] = {0x1000ull, 0x0ull, 0x3000ull, 0x4000ull};
        auto rz = Qwen4ExpertDirectory::validate_address_table(luisa::span<const uint64_t>{zero, 4u}, 256u);
        check(!rz.ok() && rz.code == StatusCode::internal_error, "dir: zero address rejected");
        uint64_t overflow[2] = {0xFFFFFFFFFFFFFF00ull, 0x1000ull};
        auto ro = Qwen4ExpertDirectory::validate_address_table(luisa::span<const uint64_t>{overflow, 2u}, 512u);
        check(!ro.ok(), "dir: 64-bit offset overflow rejected");
        auto re = Qwen4ExpertDirectory::validate_address_table(luisa::span<const uint64_t>{}, 256u);
        check(!re.ok() && re.code == StatusCode::invalid_argument, "dir: empty address table rejected");
        auto rb = Qwen4ExpertDirectory::validate_address_table(luisa::span<const uint64_t>{good, 4u}, 0u);
        check(!rb.ok() && rb.code == StatusCode::invalid_argument, "dir: zero blob size rejected");
        auto buf = device.create_buffer<uint32_t>(64u);
        compute::BufferView<uint32_t> views[2] = {buf.view(), buf.view()};
        auto bad_count = Qwen4ExpertDirectory::build_from_blobs(device, stream, 256u, 1u, 2u, false,
                                                                luisa::span<const compute::BufferView<uint32_t>>{views, 1u},
                                                                luisa::span<const uint64_t>{});
        check(!bad_count.ok() && bad_count.status.code == StatusCode::invalid_argument,
              "dir: blob view count mismatch rejected");
        compute::BufferView<uint32_t> small[2] = {buf.view(0u, 64u), buf.view(0u, 64u)};
        auto bad_size = Qwen4ExpertDirectory::build_from_blobs(device, stream, 512u, 1u, 2u, false,
                                                               luisa::span<const compute::BufferView<uint32_t>>{small, 2u},
                                                               luisa::span<const uint64_t>{});
        check(!bad_size.ok() && bad_size.status.code == StatusCode::invalid_argument,
              "dir: blob view size mismatch rejected");
        if (is_cuda)
        {
            uint64_t zero2[2] = {0u, 0u};
            auto bad_addr = Qwen4ExpertDirectory::build_from_blobs(
                device, stream, 256u, 1u, 2u, false,
                luisa::span<const compute::BufferView<uint32_t>>{views, 2u},
                luisa::span<const uint64_t>{zero2, 2u});
            check(!bad_addr.ok() && bad_addr.status.code == StatusCode::internal_error,
                  "dir: CUDA zero address build rejected");
        }
    }
}

}// namespace

int main(int argc, char** argv)
{
    unbuffered_output();
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <dx|vk|cuda>\n", argv[0]);
        return 2;
    }
    Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    if (!device)
    {
        std::fprintf(stderr, "failed to create device for backend '%s'\n", argv[1]);
        return 2;
    }
    auto stream = device.create_stream();
    // Probe sparse support: the only allowed skip.
    {
        auto probe = device.create_sparse_buffer<uint32_t>(1u);
        if (!probe)
        {
            std::printf("SKIP: backend '%s' has no sparse-buffer support\n", argv[1]);
            return 0;
        }
        std::printf("backend '%s' tile size: %llu B\n", argv[1], static_cast<unsigned long long>(probe.tile_size_bytes()));
    }
    run_format(device, stream, Qwen4WeightFormat::bf16, 64u, "create bf16");
    run_format(device, stream, Qwen4WeightFormat::fp8_e4m3, 64u, "create fp8");
    run_format(device, stream, Qwen4WeightFormat::q8_0, 32u, "create q8_0");
    run_format(device, stream, Qwen4WeightFormat::w4_a16, 32u, "create w4_a16");
    run_offload_stress(device, stream, 0u);
    run_wave_fence_tests(device, stream);
    run_directory_tests(device, stream);
    stream.synchronize();
    return summarize("qwen4 weights device", argv[1]);
}
