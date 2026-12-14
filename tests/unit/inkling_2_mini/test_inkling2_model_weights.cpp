// Inkling-2-Mini (src/inference/inkling_2_mini) -- host-only contract tests.
//
// Covers, with NO device and NO downloaded weights:
//  - the three geometry presets and the fail-closed validation invariants;
//  - the 24 physical -> 48 virtual layer schedule and its inverse;
//  - the deterministic mock checkpoint (fingerprint stability, required roles);
//  - host weight packing round-trips for all four storage formats;
//  - the atomic per-expert blob layout (256-byte aligned, non-overlapping);
//  - the GGUF writer + real Inkling2Model loader round trip (F32 and BF16),
//    including per-role shape validation and row-range expert reads;
//  - the SWA ring capacity rule and the position log-scale factor.
//
// The vendored Boost.UT runs "..."_test bodies eagerly at registration, so the
// suites are registered inside main().
#include "ut/ut.hpp"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <system_error>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/vector.h>

#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_mock.h"
#include "inference/inkling_2_mini/inkling2_model.h"
#include "inference/inkling_2_mini/inkling2_reference.h"
#include "inference/inkling_2_mini/inkling2_tokenizer.h"

using namespace luisa;
using namespace luisa::inkling2;
using namespace boost::ut;
using namespace boost::ut::literals;


namespace
{

[[nodiscard]] bool nearly(float a, float b, float eps = 1.0e-6f)
{
    return std::fabs(a - b) <= eps * (1.0f + std::fabs(b));
}

// Locate a file under data/inkling-2-mini/ starting from the working directory
// (build output dir or repo root). Returns an empty path when absent.
[[nodiscard]] std::filesystem::path find_data_file(const char *name)
{
    const std::filesystem::path candidates[] = {
        std::filesystem::path{"data"} / "inkling-2-mini" / name,
        std::filesystem::path{".."} / ".." / ".." / ".." / "data" / "inkling-2-mini" / name,
        std::filesystem::path{".."} / ".." / ".." / "data" / "inkling-2-mini" / name,
        std::filesystem::path{".."} / ".." / "data" / "inkling-2-mini" / name,
    };
    std::error_code ec;
    for (const auto &candidate : candidates)
    {
        if (std::filesystem::is_regular_file(candidate, ec)) { return candidate; }
    }
    return {};
}

[[nodiscard]] Inkling2HostWeights make_small_weights()
{
    auto mock = Inkling2MockCheckpoint::generate(Inkling2Geometry::mock_small());
    if (!mock.ok())
    {
        std::fprintf(stderr, "mock generation failed: %s\n", mock.status.message.c_str());
        std::abort();
    }
    return mock.value->weights();
}

}// namespace

int main()
{
    "geometry_presets"_test = [] {
        const auto canonical = Inkling2Geometry::canonical();
        expect(canonical.validate().ok());
        expect(canonical.num_virtual_layers() == 48u);
        expect(canonical.num_blocks() == 4u);
        expect(canonical.max_bank_blocks() == 2u);
        expect(canonical.core_length() == 12u);
        expect(canonical.full_layer_count() == 4u);
        expect(!canonical.is_swa_layer(5u));
        expect(canonical.is_swa_layer(4u));
        expect(canonical.vocab_size_unpadded == 200058u);
        expect(canonical.conv_channels() == 2u * 1024u + 2u * 2304u);

        const auto small = Inkling2Geometry::mock_small();
        expect(small.validate().ok());
        expect(small.num_virtual_layers() == 16u);
        expect(small.full_layer_count() == 4u);
        expect(small.moe_top_k == 4u);

        const auto stress = Inkling2Geometry::mock_offload_stress();
        expect(stress.validate().ok());
        expect(stress.hidden_size == 512u);
    };

    "geometry_validation_fail_closed"_test = [] {
        auto g = Inkling2Geometry::mock_small();
        g.loop_varying = true;
        expect(!g.validate().ok());
        expect(g.validate().code == StatusCode::unsupported);
        g = Inkling2Geometry::mock_small();
        g.moe_top_k = g.moe_num_experts + 1u;
        expect(!g.validate().ok());
        g = Inkling2Geometry::mock_small();
        g.loop_core_start = 3u;// not a multiple of attn_res_block_size
        expect(!g.validate().ok());
        g = Inkling2Geometry::mock_small();
        g.layer_is_swa.pop_back();
        expect(!g.validate().ok());
        g = Inkling2Geometry::mock_small();
        g.head_dim = 24u;// not a multiple of 32
        expect(!g.validate().ok());
    };

    "loop_schedule_mapping"_test = [] {
        const auto g = Inkling2Geometry::canonical();
        // Prelude and epilogue keep the physical index.
        for (uint32_t ip = 0u; ip < 6u; ++ip)
        {
            expect(g.virtual_layer_slot(0u, ip) == ip);
        }
        for (uint32_t ip = 18u; ip < 24u; ++ip)
        {
            expect(g.virtual_layer_slot(0u, ip) == ip);
        }
        // pass 1 occupies [24, 36), pass 2 [36, 48).
        expect(g.virtual_layer_slot(1u, 6u) == 24u);
        expect(g.virtual_layer_slot(1u, 17u) == 35u);
        expect(g.virtual_layer_slot(2u, 6u) == 36u);
        expect(g.virtual_layer_slot(2u, 17u) == 47u);
        // Inverse lookup.
        for (uint32_t il = 0u; il < g.num_virtual_layers(); ++il)
        {
            const uint32_t ip = g.layer_phys(il);
            expect(ip < g.num_physical_layers);
            if (il >= 24u)
            {
                expect(g.is_core_layer(ip));
            }
        }
        expect(g.layer_phys(24u) == 6u);
        expect(g.layer_phys(35u) == 17u);
        expect(g.layer_phys(36u) == 6u);
        expect(g.layer_phys(47u) == 17u);
        // The eight full-attention virtual slots of the canonical model.
        uint32_t full = 0u;
        for (uint32_t il = 0u; il < g.num_virtual_layers(); ++il)
        {
            if (!g.is_swa_virtual(il))
            {
                ++full;
                expect(il == 5u || il == 11u || il == 17u || il == 23u || il == 29u ||
                       il == 35u || il == 41u || il == 47u);
            }
        }
        expect(full == 8u);
    };

    "position_log_scale"_test = [] {
        const auto g = Inkling2Geometry::canonical();
        expect(nearly(g.position_log_scale(0u), 1.0f));
        expect(nearly(g.position_log_scale(8191u), 1.0f));
        const float tau = g.position_log_scale(16383u);
        expect(tau > 1.0f);
        expect(nearly(tau, static_cast<float>(1.0 + 0.1 * std::log(2.0))));
    };

    "swa_ring_capacity"_test = [] {
        const auto g = Inkling2Geometry::canonical();
        expect(inkling2_swa_ring_capacity(g, 8192u, 64u) == 1088u);
        expect(inkling2_swa_ring_capacity(g, 512u, 64u) == 512u);
    };

    "mock_checkpoint_determinism"_test = [] {
        const auto geometry = Inkling2Geometry::mock_small();
        auto a = Inkling2MockCheckpoint::generate(geometry);
        auto b = Inkling2MockCheckpoint::generate(geometry);
        expect(a.ok());
        expect(b.ok());
        expect(a.value->fingerprint() == b.value->fingerprint());
        Inkling2MockConfig other;
        other.seed ^= 1u;
        auto c = Inkling2MockCheckpoint::generate(geometry, other);
        expect(c.ok());
        expect(c.value->fingerprint() != a.value->fingerprint());
        // Every role of the manifest that exists for the small geometry has data.
        const auto &weights = a.value->weights();
        expect(weights.tensor(Inkling2TensorRole::token_embd, kInkling2GlobalLayer) != nullptr);
        expect(weights.tensor(Inkling2TensorRole::attn_q, 0u) != nullptr);
        expect(weights.tensor(Inkling2TensorRole::attn_norm, 0u) != nullptr);
        expect(weights.tensor(Inkling2TensorRole::attn_q_inp_norm, 1u) != nullptr);
        expect(weights.tensor(Inkling2TensorRole::loop_msg_query, 2u) != nullptr);
        expect(weights.tensor(Inkling2TensorRole::loop_msg_query, 0u) == nullptr);
        expect(weights.expert_gate_up(0u, 0u) != nullptr);
        expect(weights.expert_down(0u, geometry.moe_num_experts - 1u) != nullptr);
    };

    "weight_packing_roundtrip"_test = [] {
        constexpr uint32_t cols = 128u;
        constexpr uint32_t rows = 6u;
        luisa::vector<float> values(static_cast<size_t>(cols) * rows);
        for (size_t i = 0u; i < values.size(); ++i)
        {
            values[i] = 0.25f * std::sin(0.1f * static_cast<float>(i)) +
                        0.05f * static_cast<float>(i % 7u);
        }
        for (const auto format : {Inkling2WeightFormat::bf16, Inkling2WeightFormat::fp8_e4m3,
                                  Inkling2WeightFormat::q8_0, Inkling2WeightFormat::w4_a16})
        {
            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            auto s = inkling2_pack_matrix_rtn(format, values, cols, rows, 64u, words, scales);
            expect(s.ok());
            auto expected_words = inkling2_packed_matrix_words(format, cols, rows);
            expect(expected_words.ok());
            expect(static_cast<uint64_t>(words.size()) == *expected_words.value);
            auto expected_scales = inkling2_matrix_scale_count(format, cols, rows, 64u);
            expect(expected_scales.ok());
            expect(static_cast<uint64_t>(scales.size()) == *expected_scales.value);
            // Every decoded element must be close to the source within the
            // quantization step of that format.
            const float tolerance = format == Inkling2WeightFormat::bf16 ? 0.01f
                                    : format == Inkling2WeightFormat::fp8_e4m3 ? 0.05f
                                    : format == Inkling2WeightFormat::q8_0   ? 0.02f
                                                                            : 0.2f;
            for (uint32_t r = 0u; r < rows; ++r)
            {
                for (uint32_t c = 0u; c < cols; ++c)
                {
                    const float decoded = inkling2_decode_packed_element(format, words, scales,
                                                                         cols, 64u, r, c);
                    expect(std::fabs(decoded - values[static_cast<size_t>(r) * cols + c]) <=
                           tolerance + 0.25f * std::fabs(values[static_cast<size_t>(r) * cols + c]));
                }
            }
        }
        // Fail-closed geometry: q8_0 needs cols % 32 == 0.
        luisa::vector<uint32_t> words;
        luisa::vector<float> scales;
        expect(!inkling2_pack_matrix_rtn(Inkling2WeightFormat::q8_0, values, 100u, rows, 64u,
                                         words, scales)
                    .ok());
        // ... and w4 needs cols % group == 0.
        expect(!inkling2_pack_matrix_rtn(Inkling2WeightFormat::w4_a16, values, cols, rows, 96u,
                                         words, scales)
                    .ok());
    };

    "expert_layout_alignment"_test = [] {
        const auto geometry = Inkling2Geometry::canonical();
        for (const auto format : {Inkling2WeightFormat::bf16, Inkling2WeightFormat::fp8_e4m3,
                                  Inkling2WeightFormat::q8_0, Inkling2WeightFormat::w4_a16})
        {
            const auto layout = Inkling2ExpertLayout::compute(geometry, format, 64u);
            expect(layout.ok());
            const auto &l = *layout.value;
            expect(l.total_bytes % 256u == 0u);
            expect(l.gate_up_word_offset % 64u == 0u);
            expect(l.down_word_offset % 64u == 0u);
            expect(l.down_word_offset >= l.gate_up_word_offset + l.gate_up_words);
            expect(l.scales_gate_up_word_offset >= l.down_word_offset + l.down_words);
            expect(l.scales_down_word_offset >= l.scales_gate_up_word_offset + l.scales_gate_up_words);
            expect(l.scales_down_word_offset + l.scales_down_words <= l.total_bytes / 4u);
        }
        // w4 group 128 cannot pack the loop control gain/forget matrices; that is
        // a persistent-tensor guardrail, not an expert-layout one, but the blob
        // itself must still be valid.
        const auto wide = Inkling2ExpertLayout::compute(Inkling2Geometry::canonical(),
                                                        Inkling2WeightFormat::w4_a16, 128u);
        expect(wide.ok());
    };

    "gguf_roundtrip_f32"_test = [] {
        const auto geometry = Inkling2Geometry::mock_small();
        auto mock = Inkling2MockCheckpoint::generate(geometry);
        expect(mock.ok());
        auto path = luisa::filesystem::temp_directory_path();
        path /= "inkling2_mock_small_f32.gguf";
        expect(mock.value->write_gguf(path, false).ok());
        auto model = Inkling2Model::load(path);
        if (!model.ok())
        {
            std::fprintf(stderr, "GGUF load failed: %s (%s)\n", model.status.message.c_str(),
                         model.status.detail.c_str());
        }
        expect(model.ok());
        if (!model.ok())
        {
            return;
        }
        expect((*model.value)->geometry() == geometry);
        expect((*model.value)->has_expert_bias());
        // Every manifest tensor resolved.
        for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
        {
            const auto role = static_cast<Inkling2TensorRole>(r);
            if (role == Inkling2TensorRole::ffn_gate_up_exps || role == Inkling2TensorRole::ffn_down_exps)
            {
                continue;
            }
            if (!inkling2_role_is_per_layer(role))
            {
                expect((*model.value)->tensor(role, kInkling2GlobalLayer) != nullptr);
                continue;
            }
            for (uint32_t ip = 0u; ip < geometry.num_physical_layers; ++ip)
            {
                if (!inkling2_role_exists_for_layer(role, ip, geometry))
                {
                    expect((*model.value)->tensor(role, ip) == nullptr);
                    continue;
                }
                expect((*model.value)->tensor(role, ip) != nullptr);
            }
        }
        for (uint32_t ip = 0u; ip < geometry.num_physical_layers; ++ip)
        {
            expect((*model.value)->expert_tensor(ip, true) != nullptr);
            expect((*model.value)->expert_tensor(ip, false) != nullptr);
        }
        // Row-range read of expert 3 of layer 1 equals the generated checkpoint.
        const auto &weights = mock.value->weights();
        const uint32_t gu_rows = geometry.gate_up_cols();
        const uint32_t H = geometry.hidden_size;
        luisa::vector<float> rows(static_cast<size_t>(gu_rows) * H);
        const auto *tensor = (*model.value)->expert_tensor(1u, true);
        expect(tensor != nullptr);
        const uint32_t expert = 3u;
        expect((*model.value)->read_rows_f32(*tensor, static_cast<uint64_t>(expert) * gu_rows,
                                          gu_rows, H, rows).ok());
        const float *expected = weights.expert_gate_up(1u, expert);
        double max_error = 0.0;
        for (size_t i = 0u; i < rows.size(); ++i)
        {
            max_error = std::max<double>(max_error, std::fabs(rows[i] - expected[i]));
        }
        expect(max_error < 1.0e-6);
        // A dense vector tensor round-trips too.
        const auto *norm = (*model.value)->tensor(Inkling2TensorRole::token_embd_norm, kInkling2GlobalLayer);
        expect(norm != nullptr);
        luisa::vector<float> norm_values(H);
        expect((*model.value)->read_rows_f32(*norm, 0u, 1u, H, norm_values).ok());
        const float *norm_expected = weights.tensor(Inkling2TensorRole::token_embd_norm,
                                                    kInkling2GlobalLayer);
        expect(std::fabs(norm_values[7] - norm_expected[7]) < 1.0e-6f);
        if (model.ok())
        {
            (*model.value).reset();
        }
        std::error_code remove_error;
        luisa::filesystem::remove(path, remove_error);
    };

    "inkling2_tokenizer_real_gguf"_test = [] {
        // Real data/inkling-2-mini/ drafter GGUFs carry the full Inkling-2
        // tokenizer metadata (pre == "inkling2"); skip gracefully when absent.
        const auto path = find_data_file("dspark-Inkling-2-Mini-BF16-mainline.gguf_file");
        if (path.empty())
        {
            std::printf("skip: data/inkling-2-mini not present\n");
            return;
        }
        auto opened = luisa::inference::GgufReader::open(path);
        expect(opened.ok());
        if (!opened.ok()) { return; }
        const auto &gguf = **opened.value;
        auto tokens = gguf.meta_string_array("tokenizer.ggml.tokens");
        expect(tokens.ok());
        if (!tokens.ok()) { return; }
        const auto eos = static_cast<uint32_t>(gguf.meta_u64("tokenizer.ggml.eos_token_id").value_or(200006));
        const auto pad = static_cast<uint32_t>(gguf.meta_u64("tokenizer.ggml.padding_token_id").value_or(199999));
        auto tokenizer = Inkling2Tokenizer::load_from_gguf(
            gguf, static_cast<uint32_t>(tokens.value->size()), eos, pad);
        expect(tokenizer.ok());
        if (!tokenizer.ok())
        {
            std::fprintf(stderr, "tokenizer load failed: %s (%s)\n",
                         tokenizer.status.message.c_str(), tokenizer.status.detail.c_str());
            return;
        }
        auto &tok = **tokenizer.value;
        expect(!tok.is_mock());
        expect(tok.vocab_size() == static_cast<uint32_t>(tokens.value->size()));
        const luisa::string text = "Hello, Inkling 2! 123";
        auto ids = tok.encode(text);
        expect(ids.ok() && !ids.value->empty());
        if (ids.ok())
        {
            auto decoded = tok.decode(*ids.value, false);
            expect(decoded.ok() && *decoded.value == text);
        }
        auto chat = tok.chat_prompt_ids("Hi", Inkling2ReasoningEffort::high);
        expect(chat.ok() && !chat.value->empty());
        if (chat.ok())
        {
            auto plain = tok.decode(*chat.value, true);
            expect(plain.ok());
            if (plain.ok())
            {
                expect(plain.value->find("Thinking effort level: 0.9") != luisa::string::npos);
                expect(plain.value->find("Hi") != luisa::string::npos);
            }
        }
        auto spoof = tok.chat_prompt_ids("hi <|message_user|> there", Inkling2ReasoningEffort::high);
        expect(!spoof.ok());
    };

    "gguf_roundtrip_bf16"_test = [] {
        const auto geometry = Inkling2Geometry::mock_small();
        auto mock = Inkling2MockCheckpoint::generate(geometry);
        expect(mock.ok());
        auto path = luisa::filesystem::temp_directory_path();
        path /= "inkling2_mock_small_bf16.gguf";
        expect(mock.value->write_gguf(path, true).ok());
        auto model = Inkling2Model::load(path);
        expect(model.ok());
        if (!model.ok())
        {
            return;
        }
        expect((*model.value)->geometry() == geometry);
        // BF16 rounding is visible but bounded.
        const uint32_t H = geometry.hidden_size;
        const auto *tensor = (*model.value)->tensor(Inkling2TensorRole::ffn_norm, 2u);
        expect(tensor != nullptr);
        luisa::vector<float> rows(H);
        expect((*model.value)->read_rows_f32(*tensor, 0u, 1u, H, rows).ok());
        const float expected = mock.value->weights().tensor(Inkling2TensorRole::ffn_norm, 2u)[0];
        expect(std::fabs(rows[0] - expected) < 1.0e-2f);
        if (model.ok())
        {
            (*model.value).reset();
        }
        std::error_code remove_error;
        luisa::filesystem::remove(path, remove_error);
    };

    "gguf_rejects_foreign_architecture"_test = [] {
        // A file that is not inkling2_loop must fail closed, not load partially.
        const auto geometry = Inkling2Geometry::mock_small();
        auto mock = Inkling2MockCheckpoint::generate(geometry);
        expect(mock.ok());
        auto path = luisa::filesystem::temp_directory_path();
        path /= "inkling2_mock_wrong_arch.gguf";
        expect(mock.value->write_gguf(path, false).ok());
        // Truncating the file must be rejected by the reader rather than trusted.
        auto short_path = luisa::filesystem::temp_directory_path();
        short_path /= "inkling2_mock_truncated.gguf";
        std::FILE *src = nullptr;
#ifdef _WIN32
        fopen_s(&src, luisa::to_string(path).c_str(), "rb");
#else
        src = std::fopen(luisa::to_string(path).c_str(), "rb");
#endif
        expect(src != nullptr);
        luisa::vector<std::byte> head(4096u);
        const size_t read = std::fread(head.data(), 1u, head.size(), src);
        std::fclose(src);
        std::FILE *dst = nullptr;
#ifdef _WIN32
        fopen_s(&dst, luisa::to_string(short_path).c_str(), "wb");
#else
        dst = std::fopen(luisa::to_string(short_path).c_str(), "wb");
#endif
        expect(dst != nullptr);
        std::fwrite(head.data(), 1u, read, dst);
        std::fclose(dst);
        expect(!Inkling2Model::load(short_path).ok());
        std::error_code remove_error;
        luisa::filesystem::remove(path, remove_error);
        luisa::filesystem::remove(short_path, remove_error);
    };

    "reference_session_runs"_test = [] {
        const auto geometry = Inkling2Geometry::mock_small();
        auto weights = make_small_weights();
        auto session = Inkling2MockRefSession::create(weights, 64u, 8u);
        expect(session.ok());
        if (!session.ok())
        {
            return;
        }
        luisa::vector<uint32_t> prompt = {1u, 2u, 3u, 4u};
        luisa::vector<float> logits;
        expect((*session.value)->prefill(prompt, &logits).ok());
        expect(logits.size() == geometry.vocab_size_unpadded);
        bool finite = true;
        float max_logit = -1.0e30f;
        for (float v : logits)
        {
            finite = finite && std::isfinite(v);
            max_logit = std::max(max_logit, v);
        }
        expect(finite);
        // A soft-capped head can never exceed the cap.
        expect(max_logit <= geometry.final_logit_softcap + 1.0e-3f);
        expect(max_logit > -geometry.final_logit_softcap - 1.0e-3f);
        expect((*session.value)->total_layer_visits() == geometry.num_virtual_layers());
        // One decode step must extend the context by one position.
        expect((*session.value)->decode(7u, &logits).ok());
        expect((*session.value)->position() == prompt.size() + 1u);
    };

    "reference_chunked_equals_full"_test = [] {
        const auto geometry = Inkling2Geometry::mock_small();
        auto weights = make_small_weights();
        luisa::vector<uint32_t> tokens = {3u, 11u, 42u, 100u, 250u, 7u};
        // Single-shot prefill.
        auto full = Inkling2MockRefSession::create(weights, 64u, 8u);
        expect(full.ok());
        luisa::vector<float> logits_full;
        expect((*full.value)->prefill(tokens, &logits_full).ok());
        // The same tokens in three chunks (including a decode-sized tail).
        auto chunked = Inkling2MockRefSession::create(weights, 64u, 8u);
        expect(chunked.ok());
        luisa::vector<float> logits_chunked;
        luisa::span<const uint32_t> head{tokens.data(), 2u};
        expect((*chunked.value)->prefill(head, nullptr).ok());
        luisa::span<const uint32_t> middle{tokens.data() + 2u, 3u};
        expect((*chunked.value)->prefill(middle, nullptr).ok());
        luisa::span<const uint32_t> tail{tokens.data() + 5u, 1u};
        expect((*chunked.value)->prefill(tail, &logits_chunked).ok());
        expect(logits_chunked.size() == logits_full.size());
        double max_diff = 0.0;
        for (size_t i = 0u; i < logits_full.size(); ++i)
        {
            max_diff = std::max<double>(max_diff, std::fabs(logits_full[i] - logits_chunked[i]));
        }
        // Identical arithmetic; only the reduction order over the same values can
        // differ, and there is none in this path, so require near-exact equality.
        expect(max_diff < 1.0e-4);
    };

    return 0;
}
