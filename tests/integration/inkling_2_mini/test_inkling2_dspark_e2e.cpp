// Inkling-2-Mini DSpark drafter -- device end-to-end parity test.
//
// Runs the REAL device engine (packed BF16 and Q8_0 storage) against the FP64
// host reference on a tiny deterministic checkpoint: inject + block draft +
// Markov chain. Greedy token ids must match exactly; logits within FP32
// tolerance. Usage: test_inkling2_dspark_e2e <backend> (dx|vk|cuda).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <luisa/core/stl/vector.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/inkling_2_mini/inkling2_dspark_engine.h"
#include "inference/inkling_2_mini/inkling2_dspark_model.h"
#include "inference/inkling_2_mini/inkling2_dspark_reference.h"

using namespace luisa;
using namespace luisa::inkling2;

namespace
{

int failures = 0;

void check(bool ok, const char *what)
{
    if (!ok)
    {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
    else
    {
        std::printf("ok: %s\n", what);
    }
}

[[nodiscard]] float det_value(uint64_t seed, uint64_t i) noexcept
{
    uint64_t state = seed + (i + 1u) * 0x9E3779B97F4A7C15ull;
    state ^= state >> 30u;
    state *= 0xBF58476D1CE4E5B9ull;
    state ^= state >> 27u;
    state *= 0x94D049BB133111EBull;
    state ^= state >> 31u;
    return static_cast<float>(static_cast<double>(state >> 11u) * (1.0 / 9007199254740992.0) * 2.0 - 1.0) * 0.1f;
}

[[nodiscard]] DsparkGeometry tiny_geometry()
{
    DsparkGeometry g;
    g.hidden = 64u;
    g.num_layers = 2u;
    g.ffn_hidden = 128u;
    g.num_heads = 2u;
    g.num_kv_heads = 1u;
    g.head_dim = 32u;
    g.rope_dim = 32u;
    g.rope_theta = 1.0e6f;
    g.rms_eps = 1.0e-6f;
    g.softcap = 30.0f;
    g.sliding_window = 33u;
    g.swa_window_effective = 33u;
    g.layer_is_swa = {1u, 0u};
    g.block_size = 4u;
    g.markov_rank = 32u;
    g.target_layers = {1u, 3u};
    g.vocab_padded = 128u;
    g.vocab = 96u;
    g.eos_id = 90u;
    g.pad_id = 91u;
    g.has_markov_context = true;
    g.sample_from_anchor = false;
    return g;
}

[[nodiscard]] DsparkHostWeights tiny_host_weights(const DsparkGeometry &g)
{
    DsparkHostWeights w;
    w.allocate(g, g.vocab);
    uint64_t seed = 0x777ull;
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? g.num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            float *dst = w.tensor(role, s);
            if (dst == nullptr) { continue; }
            uint32_t rows = 0u, cols = 0u;
            dspark_tensor_shape(role, s, g, rows, cols);
            if (role == DsparkRole::markov_w1) { rows = g.vocab; }
            for (size_t i = 0u; i < static_cast<size_t>(rows) * cols; ++i)
            {
                dst[i] = det_value(seed++, i) * 0.5f;
            }
            if (dspark_role_is_dense_f32(role) && cols == g.hidden && rows == 1u &&
                role != DsparkRole::markov_ctx_mix && role != DsparkRole::ctx_mix)
            {
                for (uint32_t i = 0u; i < cols; ++i) { dst[i] = 1.0f + dst[i] * 0.2f; }
            }
        }
    }
    return w;
}

void run_format(compute::Device &device, compute::Stream &stream, const DsparkHostWeights &weights,
                const DsparkBorrowedTables &tables, Inkling2WeightFormat format)
{
    const auto &g = weights.geometry;
    const char *format_name = format == Inkling2WeightFormat::bf16 ? "bf16" : "q8_0";
    DsparkEngineOptions options;
    options.format = format;
    options.max_context = 64u;
    auto engine = DsparkEngine::create_from_host(device, stream, weights, tables, options);
    check(engine.ok(), "engine create");
    if (!engine.ok())
    {
        std::fprintf(stderr, "  %s (%s)\n", engine.status.message.c_str(),
                     engine.status.detail.c_str());
        return;
    }
    auto ref = DsparkRefSession::create(weights, tables, 64u);
    check(ref.ok(), "reference create");
    if (!ref.ok()) { return; }
    const luisa::vector<uint32_t> prompt = {5u, 17u, 42u};
    luisa::vector<float> features;
    check(dspark_synthetic_features(prompt, g.num_taps(), g.hidden, 33u, features).ok(),
          "synthetic features");
    check((*engine.value)->inject(features, 3u).ok(), "device inject");
    check((*ref.value)->inject(features, 3u).ok(), "reference inject");
    // Q8_0 storage requantizes the BF16-precision host weights, so the token
    // ids may legitimately differ; logits parity is checked only for BF16.
    luisa::vector<uint32_t> dev_draft, ref_draft;
    luisa::vector<float> dev_logits, ref_logits;
    check((*engine.value)->draft_block(42u, 4u, dev_draft, &dev_logits).ok(), "device draft");
    check((*ref.value)->draft_block(42u, 4u, ref_draft, &ref_logits).ok(), "reference draft");
    check(dev_draft.size() == 3u, "draft size");
    if (format == Inkling2WeightFormat::bf16)
    {
        bool ids_match = dev_draft == ref_draft;
        check(ids_match, "bf16 greedy ids match the FP64 reference");
        double max_diff = 0.0;
        for (size_t i = 0u; i < ref_logits.size() && i < dev_logits.size(); ++i)
        {
            max_diff = std::max<double>(max_diff, std::fabs(dev_logits[i] - ref_logits[i]));
        }
        std::printf("  %s logits max_diff=%.5f\n", format_name, max_diff);
        check(max_diff < 0.05, "bf16 logits within tolerance");
    }
    else
    {
        // Sanity: finite, softcap-bounded, deterministic.
        bool finite = true;
        for (float v : dev_logits)
        {
            finite = finite && std::isfinite(v) && std::fabs(v) <= g.softcap + 1.0e-2f;
        }
        check(finite, "q8_0 logits finite and softcap-bounded");
        luisa::vector<uint32_t> again;
        check((*engine.value)->draft_block(42u, 4u, again, nullptr).ok(), "q8_0 repeat draft");
        check(again == dev_draft, "q8_0 deterministic");
        std::printf("  q8_0 draft ids:");
        for (uint32_t id : dev_draft) { std::printf(" %u", id); }
        std::printf(" (ref:");
        for (uint32_t id : ref_draft) { std::printf(" %u", id); }
        std::printf(")\n");
    }
    // Anchor logits path.
    luisa::vector<float> anchor;
    check((*engine.value)->anchor_logits(anchor).ok(), "anchor logits");
    check(anchor.size() == g.vocab, "anchor logits size");
}

}// namespace

int main(int argc, char **argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char *backend = argc > 1 ? argv[1] : "dx";
    compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    std::printf("backend: %s\n", backend);
    const auto g = tiny_geometry();
    const auto weights = tiny_host_weights(g);
    auto embd = dspark_synthetic_table(g.vocab_padded, g.hidden, 11u);
    auto head = dspark_synthetic_table(g.vocab_padded, g.hidden, 22u);
    if (!embd.ok() || !head.ok())
    {
        std::fprintf(stderr, "synthetic tables failed\n");
        return 1;
    }
    DsparkBorrowedTables tables;
    tables.token_embd = {embd.value->data(), embd.value->size()};
    tables.output = {head.value->data(), head.value->size()};
    run_format(device, stream, weights, tables, Inkling2WeightFormat::bf16);
    run_format(device, stream, weights, tables, Inkling2WeightFormat::q8_0);
    if (failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    std::fflush(stdout);
    std::fflush(stderr);
    // The DX backend's static teardown races the driver DLL unload on this
    // machine; the test result is fully decided above, so exit without running
    // the global destructors (same pattern as other device smoke tests).
    std::_Exit(0);
}
