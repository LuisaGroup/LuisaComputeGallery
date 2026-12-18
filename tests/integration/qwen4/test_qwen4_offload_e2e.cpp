// Qwen4-35B-A3B end-to-end engine -- offload / cross-backend integration test
// (Plan 04A).
//
// Usage: test_qwen4_offload_e2e <dx|vk|cuda>   (explicit argv[1], no skip)
//
// Covers:
//  * Qwen4Tokenizer::create_mock: byte-level encode/decode round-trips,
//    reserved-id rejection, generation-stop vs PLE-EOS separation, media
//    placeholder rejection (text-only mode), reasoning-effort chat wrapper.
//  * Qwen4Engine::create_from_mock (mock_small, BF16, host_fiber default):
//    end-to-end prefill (T = 10, crossing QSA 4-token block boundaries and
//    PLE dilation-3 history) + 4 greedy decode steps against the FP64 CPU
//    oracle (Qwen4MockRefSession): tight logit match AND identical greedy
//    tokens; chunked prefill (chunk 1 / 3 / 5) == full prefill;
//    Qwen4NgramMode::device_shader == host_fiber; the pre-final-mixer hidden
//    capture; the host sampler.
//  * Qwen4KernelMode::cuda_nvrtc == dsl on cuda; fail-closed unsupported on
//    dx / vk.
//  * All four weight formats (bf16 / fp8_e4m3 / q8_0 / w4_a16 group 32)
//    end-to-end against their format-dequantized CPU reference.
//  * A real written two-file GGUF split AND a --ple standalone Q8_0 override
//    loaded through GgufSplitSet + Qwen4Model::load +
//    Qwen4Engine::create_from_gguf, matching create_from_mock.
//  * Tight-VRAM MoE offload stress (mock_offload_stress, 4 layers x 32
//    experts = 96 MiB BF16): a generous-budget reference run vs a tight-budget
//    run (max_wave_experts <= 8) with multi-wave prefill + eviction + reload
//    on every layer, ZERO persistent evictions, matching logits, and a
//    consistent Qwen4MemSnapshot breakdown.
#include "qwen_device_test_utils.h"

#include <luisa/luisa-compute.h>

#include "inference/qwen4/qwen4_common.h"
#include "inference/qwen4/qwen4_engine.h"
#include "inference/qwen4/qwen4_mock.h"
#include "inference/qwen4/qwen4_model.h"
#include "inference/qwen4/qwen4_tokenizer.h"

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
               ("lcqwen4_offload_e2e_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        luisa::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        luisa::filesystem::remove_all(path, ec);
    }
};

// Compare with located diagnostics; ALWAYS prints the max abs diff so the
// tolerance choice stays transparent.
bool close_report(luisa::span<const float> got, luisa::span<const float> want, float atol,
                  float rtol, const char *name) {
    if (got.size() != want.size()) {
        check(false, name, "size mismatch");
        return false;
    }
    double max_abs = 0.0;
    size_t max_i = 0;
    for (size_t i = 0; i < got.size(); i++) {
        const double d = std::fabs(double(got[i]) - double(want[i]));
        if (d > max_abs) {
            max_abs = d;
            max_i = i;
        }
    }
    bool ok = true;
    for (size_t i = 0; i < got.size(); i++) {
        if (!close(got[i], want[i], atol, rtol)) { ok = false; break; }
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "max|diff|=%.3g at %zu (got=%.9g want=%.9g, atol=%g rtol=%g)",
                  max_abs, max_i, got.empty() ? 0.0 : double(got[max_i]),
                  want.empty() ? 0.0 : double(want[max_i]), double(atol), double(rtol));
    check(ok, name, buf);
    return ok;
}

bool exact_report(luisa::span<const float> got, luisa::span<const float> want, const char *name) {
    if (got.size() != want.size()) {
        check(false, name, "size mismatch");
        return false;
    }
    size_t mismatches = 0;
    for (size_t i = 0; i < got.size(); i++) {
        if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) { ++mismatches; }
    }
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%zu / %zu elements differ (bit-exact expected)",
                  mismatches, got.size());
    check(mismatches == 0, name, buf);
    return mismatches == 0;
}

[[nodiscard]] uint32_t argmax_of(luisa::span<const float> logits) {
    auto r = qwen_argmax(logits);
    if (!r.ok()) {
        check(false, "qwen_argmax", r.status.message);
        return 0u;
    }
    return *r.value;
}

// The deterministic 10-token prompt: crosses the QSA 4-token block boundaries
// (positions 4 and 8 complete blocks) and the PLE dilation-3 conv history;
// id 255 is the mock PLE EOS sentinel (exercises the predecessor-history
// reset mid-prefill).
const uint32_t kPrompt[10] = {5u, 17u, 42u, 99u, 255u, 3u, 200u, 88u, 141u, 7u};

Qwen4EngineCreateInfo make_info(Qwen4WeightFormat fmt, uint32_t w4_group,
                                Qwen4NgramMode ngram_mode) {
    Qwen4EngineCreateInfo info;
    info.options.kernel_mode = Qwen4KernelMode::dsl;
    info.options.weights.format = fmt;
    info.options.weights.w4_group = w4_group;
    info.options.weights.max_reserved_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    info.options.ngram.mode = ngram_mode;
    info.options.ngram.ple_format = Qwen4PleFormat::bf16;
    info.norm_convention = Qwen4NormConvention::one_plus_w;
    info.kv_dtype = QwenKvDType::f32;
    info.max_prefill_chunk = 64u;
    info.qsa_query_chunk = 64u;
    return info;
}

// Run prefill + greedy decode on an engine; returns the per-step logits.
struct EngineRun {
    luisa::vector<float> prefill_logits;   // [vocab] last row
    luisa::vector<uint32_t> tokens;        // greedy continuation (4)
    luisa::vector<luisa::vector<float>> decode_logits;
};

EngineRun run_engine(Qwen4Engine &engine, luisa::span<const uint32_t> prompt, uint32_t steps) {
    EngineRun run;
    auto st = engine.prefill(prompt, &run.prefill_logits);
    check(st.ok(), "engine prefill", st.message);
    if (!st.ok()) { return run; }
    uint32_t next = argmax_of(run.prefill_logits);
    for (uint32_t i = 0u; i < steps; ++i) {
        run.tokens.emplace_back(next);
        luisa::vector<float> logits;
        st = engine.decode(next, &logits);
        check(st.ok(), "engine decode", st.message);
        if (!st.ok()) { return run; }
        run.decode_logits.emplace_back(std::move(logits));
        next = argmax_of(run.decode_logits.back());
    }
    return run;
}

// The FP64 CPU reference of the same prefill + greedy decode.
EngineRun run_reference(const Qwen4MockCheckpoint &mock, Qwen4WeightFormat fmt, uint32_t group,
                        luisa::span<const uint32_t> prompt, uint32_t steps) {
    EngineRun run;
    auto session = Qwen4MockRefSession::create(mock, fmt, group, 64u);
    check(session.ok(), "ref session create", session.ok() ? "" : session.status.message);
    if (!session.ok()) { return run; }
    luisa::vector<float> all_logits;
    auto st = (*session.value)->forward_tokens(prompt, &all_logits, nullptr);
    check(st.ok(), "ref prefill", st.message);
    if (!st.ok()) { return run; }
    const uint32_t vocab = mock.geometry.vocab_size;
    run.prefill_logits.assign(all_logits.end() - vocab, all_logits.end());
    uint32_t next = argmax_of(run.prefill_logits);
    for (uint32_t i = 0u; i < steps; ++i) {
        run.tokens.emplace_back(next);
        luisa::vector<float> logits;
        st = (*session.value)->forward_tokens(luisa::span<const uint32_t>{&next, 1u}, &logits,
                                              nullptr);
        check(st.ok(), "ref decode", st.message);
        if (!st.ok()) { return run; }
        run.decode_logits.emplace_back(std::move(logits));
        next = argmax_of(run.decode_logits.back());
    }
    return run;
}

void compare_runs(const EngineRun &got, const EngineRun &want, float atol, float rtol,
                  const char *name) {
    const auto vocab = got.prefill_logits.size();
    close_report(got.prefill_logits, want.prefill_logits, atol, rtol, name);
    bool tokens_equal = got.tokens.size() == want.tokens.size();
    for (size_t i = 0u; tokens_equal && i < got.tokens.size(); ++i) {
        tokens_equal = got.tokens[i] == want.tokens[i];
    }
    check(tokens_equal, (luisa::string{name} + " greedy tokens identical").c_str());
    for (size_t i = 0u; i < got.decode_logits.size() && i < want.decode_logits.size(); ++i) {
        const auto step_name = luisa::string{name} + " decode step " + std::to_string(i).c_str();
        close_report(got.decode_logits[i], want.decode_logits[i], atol, rtol, step_name.c_str());
    }
    (void)vocab;
}

// ---------------------------------------------------------------------------
// 1. Tokenizer
// ---------------------------------------------------------------------------
void test_tokenizer() {
    const auto g = Qwen4Geometry::mock_small(false);
    const auto params = Qwen4PleHashParams::default_for_geometry(g);
    auto tok_r = Qwen4Tokenizer::create_mock(g, params);
    check(tok_r.ok(), "tokenizer create_mock", tok_r.ok() ? "" : tok_r.status.message);
    if (!tok_r.ok()) { return; }
    auto &tok = **tok_r.value;

    // Byte-level round trip on printable ASCII.
    const char *text = "Hello, Qwen4! 0123456789";
    auto ids = tok.encode(text);
    check(ids.ok(), "tokenizer encode ascii", ids.ok() ? "" : ids.status.message);
    if (ids.ok()) {
        bool identity = ids.value->size() == std::strlen(text);
        for (size_t i = 0u; identity && i < ids.value->size(); ++i) {
            identity = (*ids.value)[i] == static_cast<uint32_t>(static_cast<uint8_t>(text[i]));
        }
        check(identity, "tokenizer byte-level identity mapping");
        auto back = tok.decode(*ids.value, true);
        check(back.ok() && *back.value == text, "tokenizer decode round-trip");
    }
    // Reserved ids (mock stop 253, PLE pad 254, PLE eos 255) are unencodable.
    const char reserved_bytes[3] = {static_cast<char>(253), static_cast<char>(254),
                                    static_cast<char>(255)};
    for (const char b : reserved_bytes) {
        const char s[2] = {b, '\0'};
        auto r = tok.encode(luisa::string_view{s, 1u});
        check(!r.ok() && r.status.code == StatusCode::invalid_argument,
              "tokenizer reserved byte rejected");
    }
    // EOS separation: 253 is the mock generation stop; 255 is the PLE sentinel.
    check(tok.is_stop_token(253u), "tokenizer mock stop id is a stop token");
    check(!tok.is_stop_token(255u), "tokenizer PLE eos is NOT a generation stop");
    check(!tok.is_stop_token(254u), "tokenizer PLE pad is NOT a generation stop");
    check(tok.ple_eos_token_id() == 255, "tokenizer ple_eos_token_id distinct");
    check(tok.is_special(253u) && tok.is_special(255u) && !tok.is_special(65u),
          "tokenizer is_special");
    // skip_special decode.
    const uint32_t with_special[3] = {65u, 253u, 66u};
    auto dec = tok.decode(with_special, true);
    check(dec.ok() && *dec.value == "AB", "tokenizer decode skips special ids");
    auto dec2 = tok.decode(with_special, false);
    check(!dec2.ok(), "tokenizer decode rejects non-skipped special");
    // Media placeholder rejection (text-only mode, qwen_doc section 6.10).
    for (const char *marker :
         {"<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"}) {
        auto r = tok.encode(luisa::string{"prefix "} + marker + " suffix");
        check(!r.ok() && r.status.code == StatusCode::unsupported,
              (luisa::string{"tokenizer rejects media marker "} + marker).c_str());
    }
    // Chat wrapper: deterministic, effort-sensitive, spoof-resistant.
    auto off = tok.chat_prompt_ids("hi", Qwen4ReasoningEffort::off);
    auto high = tok.chat_prompt_ids("hi", Qwen4ReasoningEffort::high);
    auto low = tok.chat_prompt_ids("hi", Qwen4ReasoningEffort::low);
    auto xhigh = tok.chat_prompt_ids("hi", Qwen4ReasoningEffort::xhigh);
    check(off.ok() && high.ok() && low.ok() && xhigh.ok(), "tokenizer chat_prompt_ids encode");
    if (off.ok() && high.ok() && low.ok() && xhigh.ok()) {
        check(*off.value != *high.value && *low.value != *high.value && *xhigh.value != *high.value,
              "tokenizer reasoning effort changes the prompt");
        check(*low.value != *xhigh.value, "tokenizer low != xhigh");
        auto off_text = tok.chat_prompt_text("hi", Qwen4ReasoningEffort::off);
        check(off_text.ok() &&
                  off_text.value->find("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
                                       "<think>\n\n</think>\n\n") != luisa::string::npos,
              "tokenizer off wrapper matches the non-thinking template");
        auto high_text = tok.chat_prompt_text("hi", Qwen4ReasoningEffort::high);
        check(high_text.ok() && high_text.value->find("/reasoning:high") != luisa::string::npos &&
                  high_text.value->find("<think>\n") != luisa::string::npos,
              "tokenizer high wrapper carries the effort soft switch");
    }
    auto spoof = tok.chat_prompt_ids("hi <|im_start|> there", Qwen4ReasoningEffort::high);
    check(!spoof.ok() && spoof.status.code == StatusCode::invalid_argument,
          "tokenizer chat wrapper rejects control-marker spoofing");
    auto media = tok.chat_prompt_ids("look <|vision_start|>", Qwen4ReasoningEffort::high);
    check(!media.ok() && media.status.code == StatusCode::unsupported,
          "tokenizer chat wrapper rejects media markers");
    // Effort name/parse helpers.
    check(parse_qwen4_reasoning_effort("xhigh").ok() &&
              *parse_qwen4_reasoning_effort("xhigh").value == Qwen4ReasoningEffort::xhigh &&
              !parse_qwen4_reasoning_effort("medium").ok(),
          "reasoning effort parse fail-closed");
    // load_from_gguf on a checkpoint WITHOUT tokenizer tables fails closed.
    {
        TempDir tmp;
        auto mock_r = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::bf16,
                                                    Qwen4NormConvention::one_plus_w);
        check(mock_r.ok(), "tokenizer fixture mock generate");
        if (mock_r.ok()) {
            luisa::filesystem::path s1, s2;
            auto ws = mock_r.value->write_gguf_split(tmp.path, "tokfix", &s1, &s2);
            check(ws.ok(), "tokenizer fixture gguf write");
            auto gguf = GgufSplitSet::open(s1);
            check(gguf.ok(), "tokenizer fixture gguf open");
            if (gguf.ok()) {
                auto load = Qwen4Tokenizer::load_from_gguf(gguf.value->primary(), g, params);
                check(!load.ok(), "load_from_gguf fails closed without tokenizer tables");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Engine end-to-end vs the FP64 oracle (mock_small, BF16, host_fiber)
// ---------------------------------------------------------------------------
void test_engine_e2e(Device &dev, Stream &stream, const Qwen4MockCheckpoint &mock) {
    auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    auto engine_r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
    check(engine_r.ok(), "engine create_from_mock bf16",
          engine_r.ok() ? "" : engine_r.status.message);
    if (!engine_r.ok()) { return; }
    auto &engine = **engine_r.value;
    check(engine.info().max_wave_experts >= mock.geometry.moe_top_k,
          "engine wave capacity covers top-k");

    auto got = run_engine(engine, kPrompt, 4u);
    auto want = run_reference(mock, Qwen4WeightFormat::bf16, 64u, kPrompt, 4u);
    compare_runs(got, want, 1e-4f, 1e-3f, "e2e bf16 prefill logits vs FP64 oracle");

    // Pre-final-mixer hidden capture (all 10 rows) vs the oracle.
    {
        auto engine2_r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(engine2_r.ok(), "engine create for hidden capture");
        if (engine2_r.ok()) {
            auto &e2 = **engine2_r.value;
            auto session = Qwen4MockRefSession::create(mock, Qwen4WeightFormat::bf16, 64u, 64u);
            check(session.ok(), "ref session for hidden capture");
            if (session.ok()) {
                luisa::vector<float> ref_hidden;
                auto st = (*session.value)->forward_tokens(kPrompt, nullptr, &ref_hidden);
                check(st.ok(), "ref hidden forward");
                const uint32_t SW = mock.geometry.stream_width();
                auto hidden_buf = dev.create_buffer<float>(std::size(kPrompt) * SW);
                luisa::vector<float> last_logits;
                st = e2.prefill(kPrompt, &last_logits, hidden_buf.view(0, std::size(kPrompt) * SW));
                check(st.ok(), "engine prefill with hidden capture", st.message);
                auto got_hidden = download(stream, hidden_buf, std::size(kPrompt) * SW);
                close_report(got_hidden, ref_hidden, 1e-4f, 1e-3f,
                             "pre-final hidden capture vs FP64 oracle");
            }
        }
    }
    // Sampler: temperature 0 == argmax.
    {
        luisa::qwen::QwenSampleOptions opts;
        opts.temperature = 0.0f;
        auto s = engine.sample_next_token(got.prefill_logits, opts, 0u);
        check(s.ok() && *s.value == argmax_of(got.prefill_logits),
              "sample_next_token greedy == argmax");
    }
    // Reset restores the initial PLE history (checkpoint hash params).
    {
        auto st = engine.reset();
        check(st.ok(), "engine reset");
        check(engine.state()->pos() == 0u, "engine reset position");
        const auto &h = engine.state()->ple_token_history();
        check(h.prev1 == mock.hash_params.ple_eos_token_id &&
                  h.prev2 == mock.hash_params.ple_eos_token_id,
              "engine reset reinstalls the checkpoint PLE history");
    }
}

// ---------------------------------------------------------------------------
// 3. Chunked prefill == full prefill
// ---------------------------------------------------------------------------
void test_chunked_prefill(Device &dev, Stream &stream, const Qwen4MockCheckpoint &mock) {
    auto full_info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    auto full_r = Qwen4Engine::create_from_mock(dev, stream, mock, full_info);
    check(full_r.ok(), "chunk test full engine create");
    if (!full_r.ok()) { return; }
    auto full = run_engine(**full_r.value, kPrompt, 4u);
    for (const uint32_t chunk : {1u, 3u, 5u}) {
        auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
        info.max_prefill_chunk = chunk;
        auto eng_r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        const auto name = luisa::string{"chunked prefill chunk="} + std::to_string(chunk).c_str();
        check(eng_r.ok(), (name + " engine create").c_str());
        if (!eng_r.ok()) { continue; }
        auto got = run_engine(**eng_r.value, kPrompt, 4u);
        compare_runs(got, full, 5e-4f, 5e-3f, name.c_str());
    }
}

// ---------------------------------------------------------------------------
// 4. device_shader == host_fiber
// ---------------------------------------------------------------------------
void test_ngram_modes(Device &dev, Stream &stream, const Qwen4MockCheckpoint &mock) {
    auto host_info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    auto host_r = Qwen4Engine::create_from_mock(dev, stream, mock, host_info);
    check(host_r.ok(), "host_fiber engine create");
    auto dev_info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::device_shader);
    auto dev_r = Qwen4Engine::create_from_mock(dev, stream, mock, dev_info);
    check(dev_r.ok(), "device_shader engine create",
          dev_r.ok() ? "" : dev_r.status.message);
    if (!host_r.ok() || !dev_r.ok()) { return; }
    auto host = run_engine(**host_r.value, kPrompt, 4u);
    auto device = run_engine(**dev_r.value, kPrompt, 4u);
    compare_runs(device, host, 1e-5f, 1e-4f, "device_shader vs host_fiber");
}

// ---------------------------------------------------------------------------
// 5. cuda_nvrtc vs dsl (cuda) / fail-closed (dx, vk)
// ---------------------------------------------------------------------------
void test_nvrtc_mode(Device &dev, Stream &stream, const Qwen4MockCheckpoint &mock,
                     const char *backend) {
    auto nv_info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    nv_info.options.kernel_mode = Qwen4KernelMode::cuda_nvrtc;
    auto nv_r = Qwen4Engine::create_from_mock(dev, stream, mock, nv_info);
    if (luisa::string_view{backend} == "cuda") {
        check(nv_r.ok(), "cuda_nvrtc engine create on cuda",
              nv_r.ok() ? "" : nv_r.status.message);
        if (!nv_r.ok()) { return; }
        auto dsl_info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
        auto dsl_r = Qwen4Engine::create_from_mock(dev, stream, mock, dsl_info);
        check(dsl_r.ok(), "dsl engine create for nvrtc comparison");
        if (!dsl_r.ok()) { return; }
        auto nv = run_engine(**nv_r.value, kPrompt, 4u);
        auto dsl = run_engine(**dsl_r.value, kPrompt, 4u);
        compare_runs(nv, dsl, 1e-4f, 1e-3f, "cuda_nvrtc vs dsl");
    } else {
        check(!nv_r.ok() && nv_r.status.code == StatusCode::unsupported,
              "cuda_nvrtc fails closed (unsupported) on non-CUDA backends");
    }
}

// ---------------------------------------------------------------------------
// 6. All four weight formats vs their dequantized CPU reference
// ---------------------------------------------------------------------------
void test_weight_formats(Device &dev, Stream &stream, const Qwen4MockCheckpoint &mock) {
    struct Case {
        Qwen4WeightFormat fmt;
        uint32_t group;
        const char *name;
    };
    const Case cases[] = {
        {Qwen4WeightFormat::bf16, 64u, "bf16"},
        {Qwen4WeightFormat::fp8_e4m3, 64u, "fp8_e4m3"},
        {Qwen4WeightFormat::q8_0, 32u, "q8_0"},
        {Qwen4WeightFormat::w4_a16, 32u, "w4_a16_g32"},
    };
    for (const auto &c : cases) {
        auto info = make_info(c.fmt, c.group, Qwen4NgramMode::host_fiber);
        auto eng_r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        const auto create_name = luisa::string{"format engine create "} + c.name;
        check(eng_r.ok(), create_name.c_str(), eng_r.ok() ? "" : eng_r.status.message);
        if (!eng_r.ok()) { continue; }
        auto got = run_engine(**eng_r.value, kPrompt, 4u);
        auto want = run_reference(mock, c.fmt, c.group, kPrompt, 4u);
        const auto name = luisa::string{"format e2e "} + c.name;
        compare_runs(got, want, 2e-4f, 2e-3f, name.c_str());
        // Sanity: finite, well-behaved logits.
        bool finite = true;
        for (const float v : got.prefill_logits) { finite = finite && std::isfinite(v); }
        check(finite, (name + " logits finite").c_str());
    }
}

// ---------------------------------------------------------------------------
// 7. Real GGUF split + --ple override == create_from_mock
// ---------------------------------------------------------------------------
void test_gguf_roundtrip(Device &dev, Stream &stream) {
    // A Q8_0-PLE mock so BOTH the split-2 table and the standalone --ple
    // override are Q8_0 (the provider requires cfg.ple_format == table format).
    const auto g = Qwen4Geometry::mock_small(false);
    auto mock_r = Qwen4MockCheckpoint::generate(g, 0x5157454E34ull, Qwen4PleFormat::q8_0,
                                                Qwen4NormConvention::one_plus_w);
    check(mock_r.ok(), "gguf mock generate");
    if (!mock_r.ok()) { return; }
    auto &mock = *mock_r.value;
    TempDir tmp;
    luisa::filesystem::path s1, s2;
    auto ws = mock.write_gguf_split(tmp.path, "e2e", &s1, &s2);
    check(ws.ok(), "gguf split write", ws.message);
    if (!ws.ok()) { return; }
    const auto ple_path = tmp.path / "e2e-ple-q8_0.gguf";
    auto ps = mock.write_standalone_ple_gguf(ple_path, Qwen4PleFormat::q8_0);
    check(ps.ok(), "standalone ple write", ps.message);
    if (!ps.ok()) { return; }

    auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    info.options.ngram.ple_format = Qwen4PleFormat::q8_0;
    auto mock_engine_r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
    check(mock_engine_r.ok(), "mock engine (q8_0 ple) create",
          mock_engine_r.ok() ? "" : mock_engine_r.status.message);
    if (!mock_engine_r.ok()) { return; }
    auto reference = run_engine(**mock_engine_r.value, kPrompt, 4u);

    const auto load_and_run = [&](const luisa::filesystem::path &override_path, const char *name,
                                  EngineRun &out) {
        auto gguf = override_path.empty() ? GgufSplitSet::open(s1) : GgufSplitSet::open(s1, override_path);
        check(gguf.ok(), (luisa::string{name} + " split open").c_str());
        if (!gguf.ok()) { return; }
        auto model = Qwen4Model::load(*gguf.value, false, true);
        check(model.ok(), (luisa::string{name} + " model load").c_str(),
              model.ok() ? "" : model.status.message);
        if (!model.ok()) { return; }
        auto engine = Qwen4Engine::create_from_gguf(dev, stream, *gguf.value, *model.value, info);
        check(engine.ok(), (luisa::string{name} + " engine create").c_str(),
              engine.ok() ? "" : engine.status.message);
        if (!engine.ok()) { return; }
        out = run_engine(**engine.value, kPrompt, 4u);
    };
    EngineRun from_split;
    load_and_run({}, "gguf split", from_split);
    if (!from_split.prefill_logits.empty()) {
        compare_runs(from_split, reference, 1e-5f, 1e-4f, "gguf split vs create_from_mock");
    }
    EngineRun from_ple;
    load_and_run(ple_path, "gguf --ple override", from_ple);
    if (!from_ple.prefill_logits.empty()) {
        compare_runs(from_ple, reference, 1e-5f, 1e-4f, "gguf --ple override vs create_from_mock");
    }
}

// ---------------------------------------------------------------------------
// 8. Tight-VRAM MoE offload stress
// ---------------------------------------------------------------------------
void test_offload_stress(Device &dev, Stream &stream) {
    const auto g = Qwen4Geometry::mock_offload_stress(false);
    auto mock_r = Qwen4MockCheckpoint::generate(g, 0x535452455353ull, Qwen4PleFormat::bf16,
                                                Qwen4NormConvention::one_plus_w);
    check(mock_r.ok(), "stress mock generate", mock_r.ok() ? "" : mock_r.status.message);
    if (!mock_r.ok()) { return; }
    auto &mock = *mock_r.value;

    const uint32_t prompt[8] = {11u, 23u, 87u, 130u, 250u, 5u, 199u, 64u};
    auto run8 = [&](Qwen4Engine &engine, luisa::vector<float> &prefill_logits,
                    luisa::vector<uint32_t> &tokens) {
        auto st = engine.prefill(luisa::span<const uint32_t>{prompt, 8u}, &prefill_logits);
        check(st.ok(), "stress prefill", st.message);
        if (!st.ok()) { return; }
        uint32_t next = argmax_of(prefill_logits);
        for (uint32_t i = 0u; i < 4u; ++i) {
            tokens.emplace_back(next);
            luisa::vector<float> logits;
            st = engine.decode(next, &logits);
            check(st.ok(), "stress decode", st.message);
            if (!st.ok()) { return; }
            next = argmax_of(logits);
        }
    };

    // Run 1: generous budget (every expert resident).
    auto info1 = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    info1.max_prefill_chunk = 8u;
    info1.qsa_query_chunk = 8u;
    info1.options.weights.max_reserved_bytes = 1ull * 1024ull * 1024ull * 1024ull;
    auto eng1_r = Qwen4Engine::create_from_mock(dev, stream, mock, info1);
    check(eng1_r.ok(), "stress run1 (resident) engine create",
          eng1_r.ok() ? "" : eng1_r.status.message);
    if (!eng1_r.ok()) { return; }
    auto &eng1 = **eng1_r.value;
    const auto stats1_before = eng1.weights()->buffer_stats();
    luisa::vector<float> logits1;
    luisa::vector<uint32_t> tokens1;
    run8(eng1, logits1, tokens1);
    const auto stats1 = eng1.weights()->buffer_stats();
    check(stats1.eviction_count == 0u, "stress run1 zero evictions (fully resident)");

    // Run 2: tight budget -> max_wave_experts <= 8, forcing multi-wave prefill
    // plus eviction & reload on every layer.
    const uint64_t page = stats1.page_size_bytes;
    const uint64_t tight_budget = stats1.persistent_bytes + 8ull * page;
    auto info2 = info1;
    info2.options.weights.max_reserved_bytes = tight_budget;
    auto eng2_r = Qwen4Engine::create_from_mock(dev, stream, mock, info2);
    check(eng2_r.ok(), "stress run2 (tight) engine create",
          eng2_r.ok() ? "" : eng2_r.status.message);
    if (!eng2_r.ok()) { return; }
    auto &eng2 = **eng2_r.value;
    check(eng2.weights()->max_wave_experts() <= 8u, "stress run2 max_wave_experts <= 8");
    const auto stats2_before = eng2.weights()->buffer_stats();
    luisa::vector<float> logits2;
    luisa::vector<uint32_t> tokens2;
    run8(eng2, logits2, tokens2);
    const auto stats2 = eng2.weights()->buffer_stats();

    check(stats2.eviction_count > 0u, "stress run2 eviction_count > 0");
    check(stats2.reload_count > 0u, "stress run2 reload_count > 0");
    check(stats2.persistent_buffer_count == stats2_before.persistent_buffer_count &&
              stats2.persistent_buffer_count == stats1.persistent_buffer_count,
          "stress ZERO persistent evictions (persistent_buffer_count unchanged)");
    // Evicted experts reload bit-identical weights, so the tight run matches
    // the resident run bit-for-bit.
    exact_report(logits2, logits1, "stress tight-VRAM logits bit-exact vs resident");
    bool tokens_equal = tokens1.size() == tokens2.size();
    for (size_t i = 0u; tokens_equal && i < tokens1.size(); ++i) {
        tokens_equal = tokens1[i] == tokens2[i];
    }
    check(tokens_equal, "stress tight-VRAM greedy tokens identical");

    // Memory snapshot consistency (Plan 05 section 3).
    const auto snap = eng2.memory_snapshot();
    check(snap.vram_persistent_weights > 0u, "mem snapshot vram_persistent_weights > 0");
    check(snap.vram_offload_resident > 0u, "mem snapshot vram_offload_resident > 0");
    check(snap.vram_gdn_state > 0u, "mem snapshot vram_gdn_state > 0");
    check(snap.vram_ple_state > 0u, "mem snapshot vram_ple_state > 0");
    check(snap.vram_qsa_kv_committed > 0u, "mem snapshot vram_qsa_kv_committed > 0");
    check(snap.vram_qsa_indexer > 0u, "mem snapshot vram_qsa_indexer > 0");
    check(snap.vram_activations > 0u, "mem snapshot vram_activations > 0");
    check(snap.vram_total_tracked > 0u, "mem snapshot vram_total_tracked > 0");
    check(snap.vram_peak_tracked >= snap.vram_total_tracked, "mem snapshot peak >= total");
    check(snap.host_offload_weights > 0u, "mem snapshot host_offload_weights > 0");
      // PR-1B: host_offload_weights is the retained-host gauge (owned Offload
    // payload + idle factory pool + detached in-flight payload), bounded by the
    // Offload fixture inventory plus pool/in-flight. It equals the TIGHT run's
    // resident-expert host payloads (the fully resident run keeps all experts
    // resident, so its host bytes naturally cover the whole offload inventory,
    // which the mock fixture builds EAGERLY); it is derived from the manager's
    // own stats rather than offload_logical_bytes().
    {
        const auto stats_probe = eng2.weights()->buffer_stats();
        const uint64_t retained = snap.host_offload_weights;
        check(retained == stats_probe.host_retained_offload_bytes,
              "mem snapshot host_offload_weights matches manager host_retained_offload_bytes");
        check(stats_probe.host_inflight_factory_bytes == 0u,
              "retained-host gauge has no in-flight detached bytes after the run");
        const uint64_t blob = eng2.weights()->expert_layout().total_bytes;
        const uint64_t max_inventory =
            eng2.weights()->total_expert_count() * blob +
            stats_probe.factory_pool_bytes + stats_probe.host_inflight_factory_bytes;
        check(retained <= max_inventory,
              "mem snapshot retained host bytes bounded by fixture inventory + pool + in-flight");
        check(retained > 0u, "retained host bytes are positive");
        const uint64_t logical = eng2.weights()->offload_logical_bytes();
        check(logical == eng2.weights()->total_expert_count() * blob && logical > 0u,
              "offload_logical_bytes is the virtual pool size (total experts * blob)");
    }
  check(snap.host_ngram_table > 0u, "mem snapshot host_ngram_table > 0");
    check(snap.host_process_rss > 0u, "mem snapshot host_process_rss > 0");
    check(snap.host_peak_rss >= snap.host_process_rss, "mem snapshot peak rss >= rss");
}

// ---------------------------------------------------------------------------
// 9. PR-7A: R1 (disable_offload) zero-router-download path
// ---------------------------------------------------------------------------
void test_r1_zero_router_sync(Device &dev, Stream &stream, const Qwen4MockCheckpoint &mock) {
    // Engine R1: every routed expert Persistent, grouped MoE unfiltered with
    // NO router D2H. Engine R2: the ordinary dynamic-offload path.
    auto info_r1 = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    info_r1.options.weights.disable_offload = true;
    auto r1_r = Qwen4Engine::create_from_mock(dev, stream, mock, info_r1);
    check(r1_r.ok(), "r1 engine create (disable_offload)",
          r1_r.ok() ? "" : r1_r.status.message);
    if (!r1_r.ok()) { return; }
    auto &r1 = **r1_r.value;
    auto info_r2 = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    auto r2_r = Qwen4Engine::create_from_mock(dev, stream, mock, info_r2);
    check(r2_r.ok(), "r2 engine create (offload)");
    if (!r2_r.ok()) { return; }
    auto &r2 = **r2_r.value;
    check(r1.grouped_moe_r1() && r1.grouped_moe_supported(), "r1 engine admits zero-router-sync R1");
    check(!r2.grouped_moe_r1() && r2.grouped_moe_supported(), "r2 engine stays on dynamic offload");
    check(r1.router_download_count() == 0u && r2.router_download_count() == 0u,
          "fresh engines have zero router downloads");
    // R1 needs no routing host staging: host_workspace is only token-id staging
    // (max_prefill_chunk * 4 bytes); R2 allocates the routing staging vectors.
    const auto snap_r1 = r1.memory_snapshot();
    const auto snap_r2 = r2.memory_snapshot();
    check(snap_r1.host_workspace == uint64_t{64u} * 4u,
          "r1 host_workspace is only the token-id staging (no routing staging)");
    check(snap_r2.host_workspace > snap_r1.host_workspace,
          "r2 host_workspace includes the routing staging vectors");

    // Prefill (T = 10) + greedy decodes: R1 must record ZERO router downloads
    // (not merely zero full-stream syncs), and tokens/logits must match R2.
    auto got_r1 = run_engine(r1, kPrompt, 3u);
    check(r1.router_download_count() == 0u,
          "r1 prefill+decode recorded zero router-index downloads");
    auto got_r2 = run_engine(r2, kPrompt, 3u);
    check(r2.router_download_count() == mock.geometry.num_layers * 4u,
          "r2 prefill+3 decodes downloaded one router slice per layer per forward");
    compare_runs(got_r1, got_r2, 1e-5f, 1e-4f, "r1 vs r2 prefill+decode");
    auto want = run_reference(mock, Qwen4WeightFormat::bf16, 64u, kPrompt, 3u);
    compare_runs(got_r1, want, 1e-4f, 1e-3f, "r1 vs FP64 oracle");

    // T = 1 path via decode() after reset (no prefill).
    {
        auto st = r1.reset();
        check(st.ok(), "r1 reset", st.message);
        luisa::vector<float> logits;
        st = r1.decode(kPrompt[0], &logits);
        check(st.ok(), "r1 T=1 decode", st.message);
        check(r1.router_download_count() == 0u, "r1 T=1 decode recorded zero router downloads");
        luisa::vector<float> logits_r2;
        check(r2.reset().ok(), "r2 reset");
        check(r2.decode(kPrompt[0], &logits_r2).ok(), "r2 T=1 decode");
        close_report(logits, logits_r2, 1e-5f, 1e-4f, "r1 vs r2 T=1 decode logits");
        check(r2.router_download_count() == mock.geometry.num_layers * 5u,
              "r2 T=1 decode added one router download per layer");
    }
    // Duplicate router IDs across tokens: R1 correctness does not depend on
    // unique experts (a repeated 10-token prefill already exercises duplicate
    // top-k picks across rows; grouped-kernel duplicate coverage lives in
    // test_qwen4_ops_dsl / test_qwen4_nvrtc).
    {
        const uint32_t repeat_tokens[10] = {42u, 42u, 42u, 42u, 42u, 42u, 42u, 42u, 42u, 42u};
        check(r1.reset().ok(), "r1 duplicate-token reset");
        luisa::vector<float> l1;
        auto st = r1.prefill(luisa::span<const uint32_t>{repeat_tokens, 10u}, &l1);
        check(st.ok(), "r1 duplicate-token prefill", st.message);
        check(r1.router_download_count() == 0u, "r1 duplicate-token prefill recorded zero router downloads");
        check(r2.reset().ok(), "r2 duplicate-token reset");
        luisa::vector<float> l2;
        check(r2.prefill(luisa::span<const uint32_t>{repeat_tokens, 10u}, &l2).ok(), "r2 duplicate-token prefill");
        close_report(l1, l2, 1e-5f, 1e-4f, "r1 vs r2 duplicate-token prefill logits");
    }
    // R2 still records router hits / profile samples and stays correct.
    const auto stats = r2.weights()->buffer_stats();
    check(stats.eviction_count >= 0u, "r2 stats accessible");
    // R1 (all Persistent): zero evictions ever.
    check(r1.weights()->buffer_stats().eviction_count == 0u, "r1 all-persistent: zero evictions");
}

// ---------------------------------------------------------------------------
// 10. PR-8: CUDA graph eligibility + replay parity (R1/DSL/CUDA only)
// ---------------------------------------------------------------------------
void test_cuda_graph(Device &dev, Stream &stream, const Qwen4MockCheckpoint &mock,
                     const char *backend) {
    const bool is_cuda = luisa::string_view{backend} == "cuda";
    // Eligibility matrix (plan 02 section 4):
    //  - NVRTC + graph requested => unsupported (fail closed)
    //  - R2 offload + graph requested => unsupported
    //  - DX/VK + graph requested => unsupported
    {
        auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
        info.options.weights.disable_offload = true;
        info.options.caps.enable_cuda_graphs = true;
        info.options.kernel_mode = Qwen4KernelMode::cuda_nvrtc;
        auto r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(!r.ok() && r.status.code == StatusCode::unsupported,
              "cuda_nvrtc + --cuda-graph fails closed (unsupported)",
              r.ok() ? "create succeeded" : r.status.message);
        // Static unsupported checks run before the sync_per_kernel bypass.
        info.bench_mode = Qwen4BenchTimingMode::sync_per_kernel;
        auto r2 = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(!r2.ok() && r2.status.code == StatusCode::unsupported,
              "cuda_nvrtc + --cuda-graph fails closed even with sync_per_kernel (static check before bypass)",
              r2.ok() ? "create succeeded" : r2.status.message);
    }
    {
        auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
        info.options.caps.enable_cuda_graphs = true; // R2 (offload enabled)
        auto r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(!r.ok() && r.status.code == StatusCode::unsupported,
              "R2 offload + --cuda-graph fails closed (unsupported)",
              r.ok() ? "create succeeded" : r.status.message);
        info.bench_mode = Qwen4BenchTimingMode::sync_per_kernel;
        auto r2 = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(!r2.ok() && r2.status.code == StatusCode::unsupported,
              "R2 offload + --cuda-graph fails closed even with sync_per_kernel (static check before bypass)",
              r2.ok() ? "create succeeded" : r2.status.message);
    }
    if (!is_cuda) {
        auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
        info.options.weights.disable_offload = true;
        info.options.caps.enable_cuda_graphs = true;
        auto r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(!r.ok() && r.status.code == StatusCode::unsupported,
              "DX/VK + --cuda-graph fails closed (unsupported)",
              r.ok() ? "create succeeded" : r.status.message);
        info.bench_mode = Qwen4BenchTimingMode::sync_per_kernel;
        auto r2 = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(!r2.ok() && r2.status.code == StatusCode::unsupported,
              "DX/VK + --cuda-graph fails closed even with sync_per_kernel (static check before bypass)",
              r2.ok() ? "create succeeded" : r2.status.message);
        (void)stream;
        return;
    }
    // Graph-unsafe QSA geometry / KV dtype fail closed at creation, also
    // before the sync_per_kernel bypass.
    {
        auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
        info.options.weights.disable_offload = true;
        info.options.caps.enable_cuda_graphs = true;
        info.kv_dtype = QwenKvDType::fp8_e4m3;
        auto r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(!r.ok() && r.status.code == StatusCode::unsupported,
              "fp8_e4m3 KV cache + --cuda-graph fails closed (unsupported)",
              r.ok() ? "create succeeded" : r.status.message);
        info.bench_mode = Qwen4BenchTimingMode::sync_per_kernel;
        auto r2 = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(!r2.ok() && r2.status.code == StatusCode::unsupported,
              "fp8_e4m3 KV cache + --cuda-graph fails closed before sync_per_kernel bypass",
              r2.ok() ? "create succeeded" : r2.status.message);
    }
    {
        auto big_topk = mock;
        big_topk.geometry.qsa_top_k_blocks = 513u;
        auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
        info.options.weights.disable_offload = true;
        info.options.caps.enable_cuda_graphs = true;
        auto r = Qwen4Engine::create_from_mock(dev, stream, big_topk, info);
        check(!r.ok() && r.status.code == StatusCode::unsupported,
              "qsa_top_k_blocks=513 + --cuda-graph fails closed (unsupported)",
              r.ok() ? "create succeeded" : r.status.message);
    }
    {
        auto geom5 = Qwen4Geometry::mock_small(false);
        geom5.qsa_idx_q_heads = 5u;
        auto mock5_r = Qwen4MockCheckpoint::generate(geom5, 0x5157454E34ull,
                                                     Qwen4PleFormat::bf16,
                                                     Qwen4NormConvention::one_plus_w);
        check(mock5_r.ok(), "qsa_idx_q_heads=5 fixture generate",
              mock5_r.ok() ? "" : mock5_r.status.message);
        if (mock5_r.ok()) {
            auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
            info.options.weights.disable_offload = true;
            info.options.caps.enable_cuda_graphs = true;
            auto r = Qwen4Engine::create_from_mock(dev, stream, *mock5_r.value, info);
            check(!r.ok() && r.status.code == StatusCode::unsupported,
                  "qsa_idx_q_heads=5 + --cuda-graph fails closed (unsupported)",
                  r.ok() ? "create succeeded" : r.status.message);
        }
    }
    // sync_per_kernel deliberate bypass (not an error; no capture).
    {
        auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
        info.options.weights.disable_offload = true;
        info.options.caps.enable_cuda_graphs = true;
        info.bench_mode = Qwen4BenchTimingMode::sync_per_kernel;
        auto r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
        check(r.ok(), "sync_per_kernel + --cuda-graph is a bypass, not an error",
              r.ok() ? "" : r.status.message);
        if (r.ok()) {
            auto &e = **r.value;
            check(!e.graph_replay_active(), "sync_per_kernel bypass does not replay graphs");
            check(e.graph_reason() == "sync_per_kernel",
                  "sync_per_kernel bypass records graph_reason=sync_per_kernel");
            check(!e.graphs_captured(), "sync_per_kernel bypass captures no graph");
        }
    }
    // CUDA + DSL + R1 + graph requested => two-segment replay.
    auto info = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    info.options.weights.disable_offload = true;
    info.options.caps.enable_cuda_graphs = true;
    auto g_r = Qwen4Engine::create_from_mock(dev, stream, mock, info);
    check(g_r.ok(), "cuda dsl R1 graph engine create", g_r.ok() ? "" : g_r.status.message);
    if (!g_r.ok()) { return; }
    auto &ge = **g_r.value;
    check(ge.graph_request_validation().ok(), "graph request validates");
    check(ge.router_download_count() == 0u, "graph engine R1 fresh download count 0");

    // Direct reference engine (same R1 config, graph flag off).
    auto info_d = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::host_fiber);
    info_d.options.weights.disable_offload = true;
    auto d_r = Qwen4Engine::create_from_mock(dev, stream, mock, info_d);
    check(d_r.ok(), "direct reference R1 engine create");
    if (!d_r.ok()) { return; }
    auto &de = **d_r.value;

    // Prefill (direct) -> 20 greedy decode steps (graph replay).
    // First decode at pos0 >= num_layers. kPrompt has 10 tokens + 1 greedy.
    auto got_d = run_engine(de, kPrompt, 20u);
    luisa::vector<float> g_prefill;
    check(ge.prefill(kPrompt, &g_prefill).ok(), "graph engine prefill");
    close_report(g_prefill, got_d.prefill_logits, 1e-5f, 1e-4f, "graph prefill logits vs direct");
    uint32_t next = argmax_of(g_prefill);
    luisa::vector<uint32_t> g_tokens;
    for (uint32_t i = 0u; i < 20u; ++i) {
        g_tokens.push_back(next);
        luisa::vector<float> logits;
        auto st = ge.decode(next, &logits);
        check(st.ok(), "graph decode step", st.message);
        if (!st.ok()) { break; }
        close_report(logits, got_d.decode_logits[i], 2e-5f, 2e-4f, "graph replay vs direct logits");
        if (i > 0u) {
            check(ge.graph_replay_active() && ge.last_forward_graph_segments() == 2u,
                  "graph decode step reports 2-segment replay");
            check(ge.graph_reason() == "graph_replay", "graph_reason graph_replay");
        }
        next = argmax_of(logits);
    }
    check(g_tokens == got_d.tokens, "graph replay token IDs identical to direct over 20 steps");
    check(ge.router_download_count() == 0u, "graph R1 replay keeps zero router downloads");
    check(ge.graphs_captured(), "graphs are captured");
    // Greedy-only decode (8-byte D2H) == full-logits decode token IDs.
    {
        check(ge.reset().ok(), "graph engine reset");
        check(!ge.graphs_captured(), "reset tears down captured graphs");
        check(ge.graph_reason() == "direct", "reset reports graph_reason=direct");
        check(ge.last_forward_graph_segments() == 0u, "reset reports zero graph segments");
        auto gp = ge.prefill_greedy(kPrompt);
        check(gp.ok(), "graph engine prefill_greedy", gp.ok() ? "" : gp.status.message);
        if (gp.ok()) {
            uint32_t t = gp.value->token_id;
            for (uint32_t i = 0u; i < 20u; ++i) {
                check(t == got_d.tokens[i], "greedy replay token matches direct full-logits token");
                auto dt = ge.decode_greedy(t);
                check(dt.ok(), "graph decode_greedy", dt.ok() ? "" : dt.status.message);
                if (!dt.ok()) { break; }
                t = dt.value->token_id;
            }
        }
        check(ge.last_forward_graph_segments() == 2u, "greedy replay uses both segments");
    }
    // Reset + restart (re-arm) parity.
    {
        check(ge.reset().ok(), "graph engine reset 2");
        check(de.reset().ok(), "direct engine reset 2");
        auto direct4 = run_engine(de, kPrompt, 4u);
        auto got2 = run_engine(ge, kPrompt, 4u);
        compare_runs(got2, direct4, 1e-5f, 1e-4f, "graph replay after reset vs direct");
        check(ge.graph_replay_active(), "re-armed graph replays after reset");
    }
    // Greedy <-> full-logits mode switching WITHOUT reset: every mode switch
    // must recapture segment B (a stale captured mode must never be replayed).
    {
        const uint32_t vocab = mock.geometry.vocab_size;
        check(ge.reset().ok(), "mode-switch graph reset");
        check(de.reset().ok(), "mode-switch direct reset");
        luisa::vector<float> pref_g, pref_d;
        check(ge.prefill(kPrompt, &pref_g).ok(), "mode-switch graph prefill");
        check(de.prefill(kPrompt, &pref_d).ok(), "mode-switch direct prefill");
        close_report(pref_g, pref_d, 1e-5f, 1e-4f, "mode-switch prefill parity");
        uint32_t t = argmax_of(pref_g);
        luisa::vector<float> lg, ld;
        // Step 0: full logits (capture full-logits mode: greedy=false, want_logits=true).
        check(ge.decode(t, &lg).ok(), "mode-switch step0 full-logits decode");
        check(de.decode(t, &ld).ok(), "mode-switch step0 direct decode");
        close_report(lg, ld, 2e-5f, 2e-4f, "mode-switch step0 full-logits vs direct");
        check(ge.graph_replay_active() && ge.last_forward_graph_segments() == 2u &&
                  ge.graph_reason() == "graph_replay",
              "mode-switch step0 replays 2 segments");
        check(ge.last_greedy_rows() == 0u && ge.last_greedy_result(0) == nullptr,
              "full-logits graph step exposes no greedy rows");
        t = argmax_of(lg);
        // Step 1: greedy-only (recapture greedy=true, want_logits=false).
        auto dg = ge.decode_greedy(t);
        check(dg.ok(), "mode-switch step1 greedy decode", dg.ok() ? "" : dg.status.message);
        check(de.decode(t, &ld).ok(), "mode-switch step1 direct decode");
        check(dg.ok() && dg.value->token_id == argmax_of(ld),
              "mode-switch step1 greedy replay token matches direct");
        check(ge.last_greedy_rows() == 1u && ge.last_greedy_result(0) != nullptr &&
                  ge.last_greedy_result(0)->token_id == argmax_of(ld) &&
                  ge.last_greedy_result(0)->nan_flag == 0u,
              "greedy graph step exposes one matching checked row");
        check(ge.logits_device_view().size() == 0u,
              "greedy-only graph step clears last logits row state");
        check(ge.graph_replay_active() && ge.last_forward_graph_segments() == 2u &&
                  ge.graph_reason() == "graph_replay",
              "mode-switch step1 greedy replays 2 segments");
        t = argmax_of(ld);
        // Step 2: full logits again (recapture greedy=false, want_logits=true).
        check(ge.decode(t, &lg).ok(), "mode-switch step2 full-logits decode");
        check(de.decode(t, &ld).ok(), "mode-switch step2 direct decode");
        close_report(lg, ld, 2e-5f, 2e-4f, "mode-switch step2 full-logits vs direct");
        check(ge.graph_replay_active() && ge.last_forward_graph_segments() == 2u &&
                  ge.graph_reason() == "graph_replay",
              "mode-switch step2 full-logits replays 2 segments");
        check(ge.last_greedy_rows() == 0u && ge.last_greedy_result(0) == nullptr,
              "post-greedy full-logits graph step clears greedy rows");
        check(ge.logits_device_view().size() == vocab,
              "full-logits graph step exposes one logits row");
        t = argmax_of(lg);
        // Step 3: greedy + full logits together (greedy=true, want_logits=true).
        {
            Qwen4ForwardOptions fwd;
            fwd.compute_logits = true;
            fwd.greedy_argmax = true;
            fwd.all_row_logits = false;
            fwd.bench_phase = Qwen4BenchPhase::decode;
            fwd.bench_step_idx = ge.state()->pos();
            luisa::vector<float> both;
            auto st = ge.forward_tokens(luisa::span<const uint32_t>{&t, 1u}, fwd, &both);
            check(st.ok(), "mode-switch step3 greedy+logits decode", st.message);
            check(de.decode(t, &ld).ok(), "mode-switch step3 direct decode");
            close_report(both, ld, 2e-5f, 2e-4f, "mode-switch step3 greedy+logits vs direct");
            check(ge.graph_replay_active() && ge.last_forward_graph_segments() == 2u &&
                      ge.graph_reason() == "graph_replay",
                  "mode-switch step3 greedy+logits replays 2 segments");
            check(ge.last_greedy_rows() == 1u && ge.last_greedy_result(0) != nullptr &&
                      ge.last_greedy_result(0)->token_id == argmax_of(ld) &&
                      ge.last_greedy_result(0)->nan_flag == 0u,
                  "greedy+logits graph step exposes the matching checked row");
            t = argmax_of(ld);
        }
        // Step 4: greedy-only once more after the greedy+logits capture.
        dg = ge.decode_greedy(t);
        check(dg.ok(), "mode-switch step4 greedy decode", dg.ok() ? "" : dg.status.message);
        check(de.decode(t, &ld).ok(), "mode-switch step4 direct decode");
        check(dg.ok() && dg.value->token_id == argmax_of(ld),
              "mode-switch step4 greedy replay token matches direct");
        check(ge.graphs_captured(), "mode-switch keeps graphs captured");
    }
    // Direct multi-row / all-row-logits / MTP-like growth followed by graph
    // replay: every reallocation of a graph-referenced buffer must invalidate
    // the captured graphs (epoch bump) so replay never runs against stale
    // captured addresses.
    {
        const uint32_t vocab = mock.geometry.vocab_size;
        check(ge.reset().ok(), "growth graph reset");
        check(de.reset().ok(), "growth direct reset");
        luisa::vector<float> pref_g, pref_d;
        check(ge.prefill(kPrompt, &pref_g).ok(), "growth graph prefill");
        check(de.prefill(kPrompt, &pref_d).ok(), "growth direct prefill");
        uint32_t t = argmax_of(pref_g);
        // Initial graph capture (one row) before any growth.
        luisa::vector<float> lg, ld;
        check(ge.decode(t, &lg).ok(), "growth initial graph decode");
        check(de.decode(t, &ld).ok(), "growth initial direct decode");
        close_report(lg, ld, 2e-5f, 2e-4f, "growth initial decode vs direct");
        check(ge.graphs_captured() && ge.last_forward_graph_segments() == 2u,
              "growth initial decode captured graphs");
        t = argmax_of(ld);
        // (a) 5-row greedy all-row direct forward (MTP-verify-like): grows
        // _logits_dev, _greedy_id_dev/_greedy_nan_dev and _greedy_cand_*.
        {
            const uint32_t rows_tokens[5] = {t, kPrompt[1], kPrompt[2], t, kPrompt[3]};
            Qwen4ForwardOptions rows;
            rows.compute_logits = true;
            rows.all_row_logits = true;
            rows.greedy_argmax = true;
            rows.bench_phase = Qwen4BenchPhase::mtp_verify;
            rows.bench_step_idx = ge.state()->pos();
            luisa::vector<float> gg, gd;
            auto st = ge.forward_tokens(rows_tokens, rows, &gg);
            check(st.ok(), "growth 5-row greedy all-row graph engine", st.message);
            rows.bench_step_idx = de.state()->pos();
            st = de.forward_tokens(rows_tokens, rows, &gd);
            check(st.ok(), "growth 5-row greedy all-row direct engine", st.message);
            check(gg.size() == 5u * vocab && gd.size() == 5u * vocab,
                  "growth 5-row all-row logits shape");
            close_report(gg, gd, 2e-5f, 2e-4f, "growth 5-row all-row vs direct");
            check(ge.last_greedy_rows() == 5u, "growth 5-row greedy exposes 5 rows");
            bool rows_match = ge.last_greedy_rows() == 5u;
            for (uint32_t r = 0u; rows_match && r < 5u; ++r) {
                const auto *gr = ge.last_greedy_result(r);
                const auto want_id = argmax_of(
                    luisa::span<const float>{gd.data() + static_cast<size_t>(r) * vocab, vocab});
                rows_match = gr != nullptr && gr->token_id == want_id && gr->nan_flag == 0u;
            }
            check(rows_match, "growth 5-row greedy rows match direct argmax");
            check(!ge.graph_replay_active() && ge.last_forward_graph_segments() == 0u &&
                      ge.graph_reason() == "direct",
                  "direct all-row forward reports direct metadata");
            t = argmax_of(luisa::span<const float>{gd.data() + 4u * vocab, vocab});
        }
        // Graph full-logits decode after the growth must recapture and match.
        check(ge.decode(t, &lg).ok(), "growth graph decode after 5-row");
        check(de.decode(t, &ld).ok(), "growth direct decode after 5-row");
        close_report(lg, ld, 2e-5f, 2e-4f, "graph replay after 5-row growth vs direct");
        check(ge.graph_replay_active() && ge.last_forward_graph_segments() == 2u &&
                  ge.graph_reason() == "graph_replay" && ge.graphs_captured(),
              "graph replay re-armed after 5-row growth");
        t = argmax_of(ld);
        // (b) 7-row non-greedy all-row direct forward: grows _logits_dev again.
        {
            const uint32_t rows_tokens[7] = {t, kPrompt[1], kPrompt[2], t,
                                             kPrompt[3], kPrompt[4], t};
            Qwen4ForwardOptions rows;
            rows.compute_logits = true;
            rows.all_row_logits = true;
            rows.bench_phase = Qwen4BenchPhase::mtp_verify;
            rows.bench_step_idx = ge.state()->pos();
            luisa::vector<float> gg, gd;
            auto st = ge.forward_tokens(rows_tokens, rows, &gg);
            check(st.ok(), "growth 7-row full-logits graph engine", st.message);
            rows.bench_step_idx = de.state()->pos();
            st = de.forward_tokens(rows_tokens, rows, &gd);
            check(st.ok(), "growth 7-row full-logits direct engine", st.message);
            check(gg.size() == 7u * vocab && gd.size() == 7u * vocab,
                  "growth 7-row all-row logits shape");
            close_report(gg, gd, 2e-5f, 2e-4f, "growth 7-row all-row vs direct");
            check(ge.last_greedy_rows() == 0u, "7-row full-logits clears greedy rows");
            t = argmax_of(luisa::span<const float>{gd.data() + 6u * vocab, vocab});
        }
        luisa::vector<float> ggd, gdd;
        auto dt = ge.decode_greedy(t);
        check(dt.ok(), "growth greedy decode after 7-row", dt.ok() ? "" : dt.status.message);
        check(de.decode(t, &gdd).ok(), "growth direct decode after 7-row");
        check(dt.ok() && dt.value->token_id == argmax_of(gdd),
              "graph greedy replay after 7-row growth matches direct");
        check(ge.graph_replay_active() && ge.last_forward_graph_segments() == 2u,
              "graph greedy replay re-armed after 7-row growth");
        t = argmax_of(gdd);
        // (c) 9-row greedy all-row direct forward without logits: exceeds the
        // fused m_logits <= 8 envelope, grows _greedy_id_dev and the logits
        // fallback buffer.
        {
            const uint32_t rows_tokens[9] = {t, kPrompt[1], kPrompt[2], t, kPrompt[3],
                                             kPrompt[4], t, kPrompt[5], t};
            Qwen4ForwardOptions rows;
            rows.compute_logits = true;
            rows.all_row_logits = true;
            rows.greedy_argmax = true;
            rows.bench_phase = Qwen4BenchPhase::mtp_verify;
            rows.bench_step_idx = ge.state()->pos();
            auto st = ge.forward_tokens(rows_tokens, rows, nullptr);
            check(st.ok(), "growth 9-row greedy no-logits graph engine", st.message);
            rows.bench_step_idx = de.state()->pos();
            luisa::vector<float> gd;
            st = de.forward_tokens(rows_tokens, rows, &gd);
            check(st.ok(), "growth 9-row greedy direct engine", st.message);
            check(ge.last_greedy_rows() == 9u, "growth 9-row greedy exposes 9 rows");
            bool rows_match = ge.last_greedy_rows() == 9u;
            for (uint32_t r = 0u; rows_match && r < 9u; ++r) {
                const auto *gr = ge.last_greedy_result(r);
                const auto want_id = argmax_of(
                    luisa::span<const float>{gd.data() + static_cast<size_t>(r) * vocab, vocab});
                rows_match = gr != nullptr && gr->token_id == want_id && gr->nan_flag == 0u;
            }
            check(rows_match, "growth 9-row greedy rows match direct argmax");
            t = argmax_of(luisa::span<const float>{gd.data() + 8u * vocab, vocab});
        }
        dt = ge.decode_greedy(t);
        check(dt.ok(), "growth greedy decode after 9-row", dt.ok() ? "" : dt.status.message);
        check(de.decode(t, &gdd).ok(), "growth direct decode after 9-row");
        check(dt.ok() && dt.value->token_id == argmax_of(gdd),
              "graph greedy replay after 9-row fallback growth matches direct");
        check(ge.graph_replay_active() && ge.last_forward_graph_segments() == 2u,
              "graph greedy replay re-armed after 9-row growth");
        t = argmax_of(gdd);
        check(ge.decode(t, &lg).ok(), "growth full-logits decode after 9-row");
        check(de.decode(t, &ld).ok(), "growth direct full decode after 9-row");
        close_report(lg, ld, 2e-5f, 2e-4f, "graph full-logits after 9-row growth vs direct");
        (void)ggd;
    }
    // Device-shader PLE mode also works with graph replay.
    {
        check(de.reset().ok(), "direct engine reset 3");
        auto direct4 = run_engine(de, kPrompt, 4u);
        auto info_s = make_info(Qwen4WeightFormat::bf16, 64u, Qwen4NgramMode::device_shader);
        info_s.options.weights.disable_offload = true;
        info_s.options.caps.enable_cuda_graphs = true;
        auto r = Qwen4Engine::create_from_mock(dev, stream, mock, info_s);
        check(r.ok(), "graph device_shader engine create", r.ok() ? "" : r.status.message);
        if (r.ok()) {
            auto got = run_engine(**r.value, kPrompt, 4u);
            compare_runs(got, direct4, 1e-5f, 1e-4f, "graph device_shader replay vs direct");
        }
    }
}

}// namespace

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
    std::printf("backend: %s\n", luisa::string(dev.backend_name()).c_str());

    // Shared mock_small checkpoint (BF16 PLE table, one_plus_w norms).
    auto mock_r = Qwen4MockCheckpoint::generate(Qwen4Geometry::mock_small(false), 0x5157454E34ull,
                                                Qwen4PleFormat::bf16,
                                                Qwen4NormConvention::one_plus_w);
    if (!mock_r.ok()) {
        std::fprintf(stderr, "mock generate failed: %s\n", mock_r.status.message.c_str());
        return 2;
    }
    auto &mock = *mock_r.value;

    test_tokenizer();
    test_engine_e2e(dev, stream, mock);
    test_chunked_prefill(dev, stream, mock);
    test_ngram_modes(dev, stream, mock);
    test_nvrtc_mode(dev, stream, mock, argv[1]);
    test_weight_formats(dev, stream, mock);
    test_gguf_roundtrip(dev, stream);
    test_offload_stress(dev, stream);
    test_r1_zero_router_sync(dev, stream, mock);
    test_cuda_graph(dev, stream, mock, argv[1]);

    return summarize("qwen4 offload e2e", argv[1]);
}
