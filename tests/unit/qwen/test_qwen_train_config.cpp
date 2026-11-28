// Test for Qwen training configuration.
// This test covers:
// - complete default/custom JSON round-trips and fail-closed validation
// - runtime kill-switch/default switches and zero-size disabled profiler tags

#include "ut/ut.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>

#include "train/profile.h"
#include "train/training_config.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace luisa::qwen::train;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

void set_env(const char* name, const char* value)
{
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void clear_env(const char* name)
{
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

class EnvGuard
{
public:
    EnvGuard(const char* name, const char* value)
        : _name{ name }
    {
        if (const char* old = std::getenv(name))
        {
            _old     = old;
            _had_old = true;
        }
        set_env(name, value);
    }
    ~EnvGuard()
    {
        if (_had_old) { set_env(_name, _old.c_str()); }
        else
        {
            clear_env(_name);
        }
    }

private:
    const char*   _name;
    luisa::string _old;
    bool          _had_old{ false };
};

void expect_same_config(const TrainingConfig& a, const TrainingConfig& b)
{
    expect(a.optimizer_kind == b.optimizer_kind);
    expect(a.adamw.lr == b.adamw.lr);
    expect(a.adamw.beta1 == b.adamw.beta1);
    expect(a.adamw.beta2 == b.adamw.beta2);
    expect(a.adamw.eps == b.adamw.eps);
    expect(a.adamw.weight_decay == b.adamw.weight_decay);
    expect(a.adamw.blockwise_8bit == b.adamw.blockwise_8bit);
    expect(a.sgd.lr == b.sgd.lr);
    expect(a.sgd.momentum == b.sgd.momentum);
    expect(a.sgd.weight_decay == b.sgd.weight_decay);
    expect(a.sgd.nesterov == b.sgd.nesterov);
    expect(a.scheduler.kind == b.scheduler.kind);
    expect(a.scheduler.warmup_steps == b.scheduler.warmup_steps);
    expect(a.scheduler.total_steps == b.scheduler.total_steps);
    expect(a.scheduler.min_lr_ratio == b.scheduler.min_lr_ratio);
    expect(a.precision.compute == b.precision.compute);
    expect(a.precision.master_weights == b.precision.master_weights);
    expect(a.max_steps == b.max_steps);
    expect(a.micro_batch_size == b.micro_batch_size);
    expect(a.seq_len == b.seq_len);
    expect(a.accum_steps == b.accum_steps);
    expect(a.grad_clip == b.grad_clip);
    expect(a.label_smoothing == b.label_smoothing);
    expect(a.ignore_index == b.ignore_index);
    expect(a.grad_checkpointing == b.grad_checkpointing);
    expect(a.selective_checkpointing == b.selective_checkpointing);
    expect(a.lora.enabled == b.lora.enabled);
    expect(a.lora.rank == b.lora.rank);
    expect(a.lora.alpha == b.lora.alpha);
    expect(a.lora.target_mask == b.lora.target_mask);
    expect(a.pack_sequences == b.pack_sequences);
    expect(a.seed == b.seed);
    expect(a.log_interval == b.log_interval);
    expect(a.save_interval == b.save_interval);
    expect(a.flush_layers == b.flush_layers);
    expect(a.checkpoint_dir == b.checkpoint_dir);
}

} // namespace

static auto test_qwen_train_config_registration = [] {
    "qwen_train_config_default_json_roundtrip"_test = [] {
        TrainingConfig cfg;
        expect(cfg.validate().ok());
        auto json = cfg.to_json();
        expect(json.ok()) << json.status.message;
        if (!json.ok()) { return; }
        auto parsed = TrainingConfig::from_json(*json.value);
        expect(parsed.ok()) << parsed.status.message;
        if (parsed.ok()) { expect_same_config(cfg, *parsed.value); }
    };

    "qwen_train_config_custom_json_roundtrip"_test = [] {
        TrainingConfig cfg;
        cfg.optimizer_kind     = OptimizerKind::sgd;
        cfg.adamw              = { 2.5e-4f, 0.8f, 0.95f, 1e-7f, 0.125f, true };
        cfg.sgd                = { 3e-3f, 0.75f, 0.02f, true };
        cfg.scheduler          = { SchedulerKind::linear, 17, 999, 0.025 };
        cfg.precision          = { ComputePrecision::fp32, ComputePrecision::fp32 };
        cfg.max_steps          = 123456;
        cfg.micro_batch_size   = 3;
        cfg.seq_len            = 777;
        cfg.accum_steps        = 5;
        cfg.grad_clip          = 2.5f;
        cfg.label_smoothing    = 0.125f;
        cfg.ignore_index       = -77;
        cfg.grad_checkpointing = false;
        cfg.pack_sequences     = false;
        cfg.seed               = 0x123456789abcdef0ULL;
        cfg.log_interval       = 7;
        cfg.save_interval      = 91;
        cfg.flush_layers       = 2;
        cfg.checkpoint_dir     = "ckpt/\"quoted\"\\step";
        auto json              = cfg.to_json();
        expect(json.ok()) << json.status.message;
        if (!json.ok()) { return; }
        auto parsed = TrainingConfig::from_json(*json.value);
        expect(parsed.ok()) << parsed.status.message;
        if (parsed.ok()) { expect_same_config(cfg, *parsed.value); }
    };

    "qwen_train_config_fail_closed_validation"_test = [] {
        const auto rejects = [](TrainingConfig cfg) {
            return !cfg.validate().ok() && !cfg.to_json().ok();
        };
        expect(rejects([] { TrainingConfig c; c.adamw.lr = -1.0f; return c; }()));
        expect(rejects([] { TrainingConfig c; c.accum_steps = 0; return c; }()));
        expect(rejects([] { TrainingConfig c; c.seq_len = 0; return c; }()));
        expect(rejects([] { TrainingConfig c; c.micro_batch_size = 0; return c; }()));
        expect(rejects([] { TrainingConfig c; c.adamw.beta1 = 1.0f; return c; }()));
        expect(rejects([] { TrainingConfig c; c.adamw.beta2 = 1.0f; return c; }()));
        expect(rejects([] { TrainingConfig c; c.adamw.eps = 0.0f; return c; }()));
        expect(rejects([] { TrainingConfig c; c.adamw.weight_decay = -0.1f; return c; }()));
        expect(rejects([] { TrainingConfig c; c.sgd.momentum = 1.0f; return c; }()));
        expect(rejects([] { TrainingConfig c; c.sgd.nesterov = true; return c; }()));
        expect(rejects([] { TrainingConfig c; c.scheduler.total_steps = 0; return c; }()));
        expect(rejects([] { TrainingConfig c; c.scheduler.min_lr_ratio = 1.1; return c; }()));
        expect(rejects([] { TrainingConfig c; c.label_smoothing = 1.0f; return c; }()));
        expect(!rejects([] { TrainingConfig c; c.flush_layers = 0; return c; }()));
        expect(rejects([] { TrainingConfig c; c.precision.master_weights = ComputePrecision::bf16; return c; }()));
        expect(rejects([] { TrainingConfig c; c.grad_clip = std::numeric_limits<float>::infinity(); return c; }()));
        expect(!TrainingConfig::from_json("{not json").ok());
        expect(!TrainingConfig::from_json("{}").ok());
        TrainingConfig cfg;
        auto           json = cfg.to_json();
        expect(json.ok());
        if (json.ok())
        {
            auto       text     = *json.value;
            const auto position = text.find("\"adamw\"");
            expect(position != luisa::string::npos);
            if (position != luisa::string::npos)
            {
                text.replace(position, 7, "\"bogus\"");
                expect(!TrainingConfig::from_json(text).ok());
            }
        }
    };

    "qwen_train_config_lora_selective_json_and_validation"_test = [] {
        TrainingConfig cfg;
        cfg.lora.enabled = true;
        cfg.lora.rank = 24;
        cfg.lora.alpha = 48.0f;
        cfg.lora.target_mask = kLoraTargetAttn | kLoraTargetFfn;
        cfg.selective_checkpointing = true;
        expect(cfg.validate().ok());
        auto json = cfg.to_json();
        expect(json.ok()) << json.status.message;
        if (json.ok()) {
            auto parsed = TrainingConfig::from_json(*json.value);
            expect(parsed.ok()) << parsed.status.message;
            if (parsed.ok()) { expect_same_config(cfg, *parsed.value); }
            auto legacy = *json.value;
            auto lora_key = legacy.find("\"lora\"");
            auto selective_key = legacy.find("\"selective_checkpointing\"");
            expect(lora_key != luisa::string::npos && selective_key != luisa::string::npos);
            if (lora_key != luisa::string::npos && selective_key != luisa::string::npos) {
                legacy.replace(lora_key, 6, "\"xlora\""); // unknown pre-P6 keys are ignored
                selective_key = legacy.find("\"selective_checkpointing\"");
                legacy.replace(selective_key, luisa::string{"\"selective_checkpointing\""}.size(), "\"xselective_checkpointing\"");
                auto parsed_legacy = TrainingConfig::from_json(legacy);
                expect(parsed_legacy.ok()) << parsed_legacy.status.message;
                if (parsed_legacy.ok()) {
                    expect(!parsed_legacy.value->lora.enabled);
                    expect(!parsed_legacy.value->selective_checkpointing);
                }
            }
        }
        expect(![] { TrainingConfig c; c.selective_checkpointing = true; c.grad_checkpointing = false; return c; }().validate().ok());
        expect(![] { TrainingConfig c; c.lora.enabled = true; c.lora.rank = 0; return c; }().validate().ok());
        expect(![] { TrainingConfig c; c.lora.enabled = true; c.lora.rank = 257; return c; }().validate().ok());
        expect(![] { TrainingConfig c; c.lora.enabled = true; c.lora.alpha = 0.0f; return c; }().validate().ok());
        expect(![] { TrainingConfig c; c.lora.enabled = true; c.lora.alpha = std::numeric_limits<float>::infinity(); return c; }().validate().ok());
        expect(![] { TrainingConfig c; c.lora.enabled = true; c.lora.target_mask = 0; return c; }().validate().ok());
        expect(![] { TrainingConfig c; c.lora.enabled = true; c.lora.target_mask = 8; return c; }().validate().ok());
        auto valid = cfg.to_json();
        if (valid.ok()) {
            auto malformed = *valid.value;
            const luisa::string enabled{"\"enabled\": true"};
            const auto key = malformed.find(enabled);
            expect(key != luisa::string::npos);
            if (key != luisa::string::npos) {
                malformed.replace(key, enabled.size(), "\"enabled\": 1");
                expect(!TrainingConfig::from_json(malformed).ok());
            }
            auto wrong_type = *valid.value;
            const auto selective = wrong_type.find("\"selective_checkpointing\": true");
            expect(selective != luisa::string::npos);
            if (selective != luisa::string::npos) {
                wrong_type.replace(selective, luisa::string{"\"selective_checkpointing\": true"}.size(),
                                   "\"selective_checkpointing\": 1");
                expect(!TrainingConfig::from_json(wrong_type).ok());
            }
        }
    };

    "qwen_train_runtime_switches"_test = [] {
        {
            EnvGuard disable{ "QWEN_TRAIN_DISABLE", "1" };
            auto     status = check_training_enabled();
            expect(!status.ok());
            expect(status.code == StatusCode::unsupported);
            expect(query_runtime_switches().disable);
        }
        {
            EnvGuard   disable{ "QWEN_TRAIN_DISABLE", "0" };
            EnvGuard   deterministic{ "QWEN_TRAIN_DETERMINISTIC", "0" };
            EnvGuard   packed{ "QWEN_TRAIN_PACKED_ATTN", "0" };
            EnvGuard   fused{ "QWEN_TRAIN_FUSED_OPT", "0" };
            EnvGuard   graph{ "QWEN_TRAIN_GRAPH", "0" };
            EnvGuard   seq{ "QWEN_TRAIN_SEQ_LEN", "1024" };
            EnvGuard   flush{ "QWEN_TRAIN_FLUSH_LAYERS", "8" };
            const auto switches = query_runtime_switches();
            expect(check_training_enabled().ok());
            expect(!switches.deterministic);
            expect(!switches.packed_attn && !switches.fused_opt && !switches.graph_capture);
            expect(switches.seq_len_override == 1024);
            expect(switches.flush_layers_override == 8);
        }
    };

    "qwen_train_noop_profile_context"_test = [] {
#if !QWEN_TRAIN_ENABLE_PROFILE
        static_assert(sizeof(NoopProfileContext) <= 1);
        struct Holder {
            QWEN_PROF_DECLARE_CTX(context);
            uint32_t value{ 0 };
        };
        Holder holder;
        expect(sizeof(holder.context) <= 1);
        expect(holder.value == 0);
#else
        ProfileContext context{ ProfileMode::async_step, 2, 2, 4, 2 };
        context.begin_step(7);
        {
            QWEN_PROF_HOST_SCOPE(context, "host.data_wait", kProfileGlobalLayer);
        }
        context.record_mem("weights", 1234);
        context.end_step();
        expect(context.step_sample_count() == 1);
        expect(context.host_sample_count() == 1);
        expect(context.mem_sample_count() == 1);
        const auto directory = luisa::filesystem::temp_directory_path();
        const auto steps     = directory / "qwen_train_test_steps.csv";
        const auto kernels   = directory / "qwen_train_test_kernels.csv";
        const auto trace     = directory / "qwen_train_test_trace.json";
        const auto summary   = directory / "qwen_train_test_summary.json";
        expect(context.write_steps_csv(steps).ok());
        expect(context.write_kernels_csv(kernels).ok());
        expect(context.write_chrome_trace_json(trace).ok());
        expect(context.write_summary_json(summary, { { "backend", "host-test" } }).ok());
        expect(luisa::filesystem::exists(steps));
        expect(luisa::filesystem::exists(trace));
        std::error_code error;
        luisa::filesystem::remove(steps, error);
        luisa::filesystem::remove(kernels, error);
        luisa::filesystem::remove(trace, error);
        luisa::filesystem::remove(summary, error);
#endif
    };
    return 0;
}();

int main(int argc, char* argv[])
{
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char**>(argv)
    );
}
