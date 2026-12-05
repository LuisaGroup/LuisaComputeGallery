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

#include "qwen4/qwen4_common.h"
#include "qwen4/qwen4_mock.h"
#include "qwen4/qwen4_model.h"
#include "qwen4/qwen4_weights.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace luisa::qwen4;
using namespace qwen_test;

namespace {

struct TempDir {
    luisa::filesystem::path path;
    TempDir() {
        path = luisa::filesystem::temp_directory_path() /
               ("lcqwen4_weights_device_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        luisa::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        luisa::filesystem::remove_all(path, ec);
    }
};

template<typename T>
[[nodiscard]] luisa::vector<T> download_view(Stream &stream, BufferView<T> view) {
    luisa::vector<T> out(view.size());
    if (view.size() != 0u) {
        stream << view.copy_to(luisa::span<T>{out}) << synchronize();
    }
    return out;
}

bool exact_u32(luisa::span<const uint32_t> got, luisa::span<const uint32_t> want,
                             const char *name) {
    if (got.size() != want.size()) {
        check(false, name, "size mismatch");
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != want[i]) {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "index %zu: device=0x%08x expected=0x%08x (exact)",
                          i, got[i], want[i]);
            check(false, name, buf);
            return false;
        }
    }
    check(true, name);
    return true;
}

bool exact_f32(luisa::span<const float> got, luisa::span<const float> want,
                             const char *name) {
    if (got.size() != want.size()) {
        check(false, name, "size mismatch");
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "index %zu: device=%.9g expected=%.9g (exact)", i,
                          double(got[i]), double(want[i]));
            check(false, name, buf);
            return false;
        }
    }
    check(true, name);
    return true;
}

// Round every value through BF16 (the mock GGUF stores matrices as BF16).
[[nodiscard]] luisa::vector<float> bf16_rounded(luisa::span<const float> values) {
    luisa::vector<float> out(values.size());
    for (size_t i = 0; i < values.size(); ++i) { out[i] = bf16_to_f32(f32_to_bf16(values[i])); }
    return out;
}

struct PackedMatrix {
    luisa::vector<uint32_t> words;
    luisa::vector<float> scales;
};

[[nodiscard]] PackedMatrix pack_expected(luisa::span<const float> values, uint64_t k, uint64_t n,
                                         Qwen4WeightFormat fmt, uint32_t group) {
    PackedMatrix out;
    const uint64_t elements = k * n;
    const uint64_t words =
        fmt == Qwen4WeightFormat::bf16     ? (elements + 1u) / 2u
        : fmt == Qwen4WeightFormat::fp8_e4m3 ? (elements + 3u) / 4u
        : fmt == Qwen4WeightFormat::q8_0   ? elements / 4u
                                           : elements / 8u;
    const uint64_t scales =
        fmt == Qwen4WeightFormat::bf16     ? 0u
        : fmt == Qwen4WeightFormat::fp8_e4m3 ? n * ((k + 63u) / 64u)
        : fmt == Qwen4WeightFormat::q8_0   ? n * (k / 32u)
                                           : n * (k / group);
    out.words.resize(static_cast<size_t>(words));
    out.scales.resize(static_cast<size_t>(scales));
    const auto s = qwen4_pack_matrix_f32(values, k, n, fmt, group, out.words, out.scales);
    if (!s.ok()) {
        check(false, "pack_expected", s.message);
    }
    return out;
}

// Verify one persistent tensor's device bytes against the expected packing.
void verify_persistent(Stream &stream, const Qwen4WeightStore &store, Qwen4TensorRole role,
                       uint32_t layer, luisa::span<const float> values, uint64_t rows,
                       uint64_t cols, Qwen4WeightFormat fmt, uint32_t group,
                       bool source_is_bf16, const char *name) {
    const auto *t = store.persistent(role, layer);
    if (t == nullptr) {
        check(false, name, "persistent tensor missing from the store");
        return;
    }
    if (t->is_f32) {
        auto got = download_view(stream, t->f32);
        exact_f32(got, values, name);
        return;
    }
    const auto src = source_is_bf16 ? bf16_rounded(values) : luisa::vector<float>{values.begin(), values.end()};
    const auto expected = pack_expected(src, cols, rows, fmt, group);
    auto got_words = download_view(stream, t->data);
    exact_u32(got_words, expected.words, name);
    if (!expected.scales.empty()) {
        auto got_scales = download_view(stream, t->scales);
        exact_f32(got_scales, expected.scales, name);
    }
}

// Verify one expert wave's device bytes against the expected packing.
void verify_wave(Stream &stream, const Qwen4WeightStore::ExpertWaveGuard &guard,
                 const Qwen4MockCheckpoint &mock, Qwen4WeightFormat fmt, uint32_t group,
                 bool source_is_bf16, const char *name) {
    const auto &views = guard.views();
    for (const auto &v : views) {
        const auto *x = mock.find_expert(v.layer, v.is_mtp, v.expert_id);
        if (x == nullptr) {
            check(false, name, "mock expert missing");
            return;
        }
        const auto gate = source_is_bf16 ? bf16_rounded(x->gate) : x->gate;
        const auto up = source_is_bf16 ? bf16_rounded(x->up) : x->up;
        const auto down = source_is_bf16 ? bf16_rounded(x->down) : x->down;
        const auto gate_p = pack_expected(gate, mock.geometry.hidden_size,
                                          mock.geometry.moe_intermediate_size, fmt, group);
        const auto up_p = pack_expected(up, mock.geometry.hidden_size,
                                        mock.geometry.moe_intermediate_size, fmt, group);
        const auto down_p = pack_expected(down, mock.geometry.moe_intermediate_size,
                                          mock.geometry.hidden_size, fmt, group);
        luisa::vector<uint32_t> want_gate_up = gate_p.words;
        want_gate_up.insert(want_gate_up.end(), up_p.words.begin(), up_p.words.end());
        auto got_gate_up = download_view(stream, v.gate_up);
        exact_u32(got_gate_up, want_gate_up, name);
        auto got_down = download_view(stream, v.down);
        exact_u32(got_down, down_p.words, name);
        if (!gate_p.scales.empty()) {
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
void run_format(Device &device, Stream &stream, Qwen4WeightFormat fmt, uint32_t group,
                const char *fmt_name) {
    const auto g = Qwen4Geometry::mock_small(true);
    TempDir tmp;
    auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
    check(mock.ok(), "mock generate");
    if (!mock.ok()) { return; }
    luisa::filesystem::path split1, split2;
    check((*mock.value).write_gguf_split(tmp.path, "mock", &split1, &split2).ok(),
          "mock write split");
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
    if (!store.ok()) {
        std::printf("  create failed: %s\n", store.status.message.c_str());
        return;
    }
    auto &s = **store.value;
    // Persistent spot checks across every role family (GGUF BF16 source).
    verify_persistent(stream, s, Qwen4TensorRole::token_embd, kQwen4GlobalLayer,
                      (*mock.value).find(Qwen4TensorRole::token_embd)->values,
                      g.vocab_size, g.hidden_size, fmt, group, true, "persistent token_embd");
    verify_persistent(stream, s, Qwen4TensorRole::lm_head, kQwen4GlobalLayer,
                      (*mock.value).find(Qwen4TensorRole::lm_head)->values, g.vocab_size,
                      g.hidden_size, fmt, group, true, "persistent lm_head");
    verify_persistent(stream, s, Qwen4TensorRole::attn_hc_down, 2u,
                      (*mock.value).find(Qwen4TensorRole::attn_hc_down, 2u)->values,
                      g.hc_bottleneck, g.stream_width(), fmt, group, true, "persistent hc_down");
    verify_persistent(stream, s, Qwen4TensorRole::attn_hc_norm, 0u,
                      (*mock.value).find(Qwen4TensorRole::attn_hc_norm, 0u)->values,
                      g.stream_width(), 1u, fmt, group, false, "persistent hc_norm (f32)");
    verify_persistent(stream, s, Qwen4TensorRole::gdn_qkv_proj, 0u,
                      (*mock.value).find(Qwen4TensorRole::gdn_qkv_proj, 0u)->values,
                      g.gdn_qkv_dim(), g.hidden_size, fmt, group, true, "persistent gdn_qkv");
    verify_persistent(stream, s, Qwen4TensorRole::gdn_conv1d_weight, 0u,
                      (*mock.value).find(Qwen4TensorRole::gdn_conv1d_weight, 0u)->values,
                      g.gdn_qkv_dim(), g.gdn_conv_kernel, fmt, group, false,
                      "persistent gdn_conv (f32)");
    verify_persistent(stream, s, Qwen4TensorRole::qsa_q_gate_proj, 3u,
                      (*mock.value).find(Qwen4TensorRole::qsa_q_gate_proj, 3u)->values,
                      2u * g.qsa_q_dim(), g.hidden_size, fmt, group, true, "persistent qsa_q_gate");
    verify_persistent(stream, s, Qwen4TensorRole::moe_router, 1u,
                      (*mock.value).find(Qwen4TensorRole::moe_router, 1u)->values,
                      g.moe_num_experts, g.hidden_size, fmt, group, true, "persistent router");
    verify_persistent(stream, s, Qwen4TensorRole::ple_k_proj, 1u,
                      (*mock.value).find(Qwen4TensorRole::ple_k_proj, 1u)->values,
                      g.stream_width(), g.ple_embed_dim(), fmt, group, true, "persistent ple_k");
    verify_persistent(stream, s, Qwen4TensorRole::mtp_fc_hidden, kQwen4GlobalLayer,
                      (*mock.value).find(Qwen4TensorRole::mtp_fc_hidden)->values,
                      g.hidden_size, g.stream_width(), fmt, group, true, "persistent mtp_fc");
    // Expert wave: dedup + views + hit/miss accounting.
    {
        const uint32_t ids[] = {0u, 0u, 1u, 2u, 1u};
        auto wave = s.acquire_expert_wave(0u, false, ids);
        check(wave.ok(), "expert wave acquire");
        if (wave.ok()) {
            check(wave.value->views().size() == 3u, "wave deduplicates ids");
            check(wave.value->cache_hits() + wave.value->cache_misses() == 3u,
                  "wave hit/miss accounting");
            verify_wave(stream, *wave.value, *mock.value, fmt, group, true, "expert wave bytes");
        }
    }
    // Second acquire of the same experts: all hits, zero uploads.
    {
        const uint32_t ids[] = {0u, 1u, 2u};
        auto wave = s.acquire_expert_wave(0u, false, ids);
        check(wave.ok(), "expert wave reacquire");
        if (wave.ok()) {
            check(wave.value->cache_hits() == 3u && wave.value->cache_misses() == 0u,
                  "resident wave is all hits");
            check(wave.value->upload_bytes_delta() == 0u, "resident wave uploads nothing");
        }
    }
    // MTP expert wave.
    {
        const uint32_t ids[] = {3u, 4u};
        auto wave = s.acquire_expert_wave(0u, true, ids);
        check(wave.ok(), "mtp expert wave acquire");
        if (wave.ok()) {
            check(wave.value->views().size() == 2u && wave.value->views()[0].is_mtp,
                  "mtp wave views");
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
    if (store2.ok()) {
        const uint32_t ids[] = {0u, 1u};
        auto wave = (**store2.value).acquire_expert_wave(1u, false, ids);
        check(wave.ok(), "mock wave acquire");
        if (wave.ok()) {
            verify_wave(stream, *wave.value, *mock.value, fmt, group, false, "mock wave bytes");
        }
        verify_persistent(stream, **store2.value, Qwen4TensorRole::moe_router, 0u,
                          (*mock.value).find(Qwen4TensorRole::moe_router, 0u)->values,
                          g.moe_num_experts, g.hidden_size, fmt, group, false,
                          "mock persistent router");
    }
}

// Tight-VRAM multi-wave eviction stress with mock_offload_stress.
void run_offload_stress(Device &device, Stream &stream, uint32_t tile_bytes) {
    const auto g = Qwen4Geometry::mock_offload_stress(false);
    TempDir tmp;
    auto mock = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16);
    check(mock.ok(), "stress mock generate");
    if (!mock.ok()) { return; }
    luisa::filesystem::path split1, split2;
    check((*mock.value).write_gguf_split(tmp.path, "stress", &split1, &split2).ok(),
          "stress write split");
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
        check(persistent_bytes > 0u && page_bytes >= 2ull * 1024ull * 1024ull,
              "stress probe geometry");
        check((**probe.value).offload_logical_bytes() == 128ull * 768ull * 1024ull,
              "stress offload logical bytes = 96 MiB");
    }
    // Tight budget: persistent + exactly 8 expert pages.
    const uint64_t tight = persistent_bytes + 8ull * page_bytes;
    cfg.max_reserved_bytes = tight;
    auto store = Qwen4WeightStore::create(device, stream, *gguf.value, *model.value, cfg);
    check(store.ok(), "stress tight create");
    if (!store.ok()) {
        std::printf("  tight create failed: %s\n", store.status.message.c_str());
        return;
    }
    auto &s = **store.value;
    check(s.max_wave_experts() == 8u, "stress max_wave_experts == 8");
    // A wave above the contract fails closed BEFORE evicting anything.
    {
        uint32_t ids[9];
        for (uint32_t i = 0u; i < 9u; ++i) { ids[i] = i; }
        const auto stats_before = s.buffer_stats();
        auto wave = s.acquire_expert_wave(0u, false, ids);
        check(!wave.ok() && wave.status.code == StatusCode::out_of_memory,
              "stress oversized wave is out_of_memory");
        check(s.buffer_stats().eviction_count == stats_before.eviction_count,
              "stress oversized wave evicted nothing");
    }
    // Churn: 6 waves of 8 experts over layers 0 and 1 (48 experts = 24+ pages
    // through an 8-page pool).
    uint64_t total_misses = 0u;
    for (uint32_t w = 0u; w < 6u; ++w) {
        const uint32_t layer = w < 4u ? 0u : 1u;
        const uint32_t base = (w % 4u) * 8u;
        uint32_t ids[8];
        for (uint32_t i = 0u; i < 8u; ++i) { ids[i] = base + i; }
        auto wave = s.acquire_expert_wave(layer, false, ids);
        check(wave.ok(), "stress wave acquire");
        if (!wave.ok()) { continue; }
        total_misses += wave.value->cache_misses();
        verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true,
                    "stress wave bytes");
        // The guard is destroyed here (unpin) before the next wave.
    }
    const auto churned = s.buffer_stats();
    check(churned.eviction_count > 0u, "stress evictions happened");
    check(total_misses > 0u, "stress misses happened");
    // Persistent tensors NEVER evicted: readback still bit-exact after churn.
    verify_persistent(stream, s, Qwen4TensorRole::token_embd, kQwen4GlobalLayer,
                      (*mock.value).find(Qwen4TensorRole::token_embd)->values, g.vocab_size,
                      g.hidden_size, Qwen4WeightFormat::bf16, 64u, true,
                      "stress persistent survives churn");
    verify_persistent(stream, s, Qwen4TensorRole::moe_router, 0u,
                      (*mock.value).find(Qwen4TensorRole::moe_router, 0u)->values,
                      g.moe_num_experts, g.hidden_size, Qwen4WeightFormat::bf16, 64u, true,
                      "stress router survives churn");
    // Re-acquiring the first wave reloads evicted experts bit-identically.
    {
        const uint32_t ids[] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        auto wave = s.acquire_expert_wave(0u, false, ids);
        check(wave.ok(), "stress reload wave acquire");
        if (wave.ok()) {
            check(wave.value->cache_misses() > 0u, "stress reload had misses");
            verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true,
                        "stress reloaded bytes bit-identical");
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
        if (pstore.ok()) {
            auto &ps = **pstore.value;
            check(ps.max_wave_experts() == g.moe_num_experts,
                  "no-offload wave covers every expert");
            const uint32_t ids[] = {0u, 31u};
            auto wave = ps.acquire_expert_wave(2u, false, ids);
            check(wave.ok(), "no-offload wave acquire");
            if (wave.ok()) {
                check(wave.value->cache_misses() == 0u, "no-offload experts always resident");
                verify_wave(stream, *wave.value, *mock.value, Qwen4WeightFormat::bf16, 64u, true,
                            "no-offload wave bytes");
            }
        }
        // ...and fails closed when the experts cannot fit.
        pcfg.max_reserved_bytes = persistent_bytes + 1024ull * 1024ull;
        auto too_small = Qwen4WeightStore::create(device, stream, *gguf.value, *model.value, pcfg);
        check(!too_small.ok() && too_small.status.code == StatusCode::out_of_memory,
              "no-offload OOM fails closed");
    }
    (void)tile_bytes;
}

}// namespace

int main(int argc, char **argv) {
    unbuffered_output();
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <dx|vk|cuda>\n", argv[0]);
        return 2;
    }
    Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    if (!device) {
        std::fprintf(stderr, "failed to create device for backend '%s'\n", argv[1]);
        return 2;
    }
    auto stream = device.create_stream();
    // Probe sparse support: the only allowed skip.
    {
        auto probe = device.create_sparse_buffer<uint32_t>(1u);
        if (!probe) {
            std::printf("SKIP: backend '%s' has no sparse-buffer support\n", argv[1]);
            return 0;
        }
        std::printf("backend '%s' tile size: %llu B\n", argv[1],
                    static_cast<unsigned long long>(probe.tile_size_bytes()));
    }
    run_format(device, stream, Qwen4WeightFormat::bf16, 64u, "create bf16");
    run_format(device, stream, Qwen4WeightFormat::fp8_e4m3, 64u, "create fp8");
    run_format(device, stream, Qwen4WeightFormat::q8_0, 32u, "create q8_0");
    run_format(device, stream, Qwen4WeightFormat::w4_a16, 32u, "create w4_a16");
    run_offload_stress(device, stream, 0u);
    stream.synchronize();
    return summarize("qwen4 weights device", argv[1]);
}
