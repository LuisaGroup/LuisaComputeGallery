// example_qwen_train -- explicit-backend Qwen3.5 training and deterministic
// fixture runner. --help/--version are host-only; training never falls back to
// another backend or silently substitutes a model, fixture, or checkpoint.
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <system_error>
#include <utility>

#include <yyjson.h>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/kernels/dsl_ops.h"
#include "inference/common/gguf.h"
#include "inference/qwen3_5/model.h"
#include "inference/common/gguf_bpe_tokenizer.h"
#include "inference/qwen3_5/weights.h"
#include "train/checkpoint.h"
#include "train/dataset.h"
#include "train/param_registry.h"
#include "train/trainer.h"
#include "train/training_config.h"

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace luisa::qwen::train;

namespace {

using JsonDoc = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;
using MutJsonDoc = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;
struct WriterDeleter {
    void operator()(char *p) const noexcept { std::free(p); }
};
using WriterText = std::unique_ptr<char, WriterDeleter>;

void print_usage() {
    std::fputs(
        "example_qwen_train -- Qwen3.5 portable training (LuisaCompute)\n"
        "\n"
        "usage:\n"
        "  example_qwen_train --help | --version\n"
        "  example_qwen_train --backend <cuda|vk> --model <path.gguf> --data <path> [options]\n"
        "  example_qwen_train --backend <cuda|vk> --fixture-dir <dir> --dump-dir <dir> [options]\n"
        "\n"
        "options:\n"
        "  --config <json>             complete TrainingConfig JSON\n"
        "  --model <path.gguf>         GGUF model and tokenizer\n"
        "  --data <txt|jsonl|bin>      training documents or pretokenized stream\n"
        "  --idx <path.idx>            document offsets for --data .bin\n"
        "  --steps N --epochs N        optimizer-step limit / dataset epochs\n"
        "  --lr F                      base learning rate\n"
        "  --optimizer adamw|adamw_8bit|sgd\n"
        "  --precision fp32|bf16       compute weights (master remains FP32)\n"
        "  --seq-len N --batch-size N --accum-steps N\n"
        "  --grad-clip F --weight-decay F --warmup-steps N --seed N\n"
        "  --no-grad-ckpt --no-pack --flush-layers N\n"
        "  --selective-ckpt            retain attention pre-FFN state, replay FFN only\n"
        "  --lora-rank N --lora-alpha F --lora-targets <all|attn|gdn|ffn|csv>\n"
        "  --q8-0                     upload native GGUF Q8_0 base weights (QLoRA)\n"
        "  --train-layers <csv>        freeze everything except these layer indices\n"
        "  --save-checkpoint <dir> --resume-checkpoint <dir> --save-interval N\n"
        "  --log-interval N --dump-profile <dir>\n"
        "  --fixture-dir <dir>         geometry.json/config.json/init_weights.bin/batches.bin\n"
        "  --dump-dir <dir>            step_metrics.json/grads_step1.bin/weights_final.bin\n"
        "  --stop-after-step N         stop at an exact optimizer-step boundary\n",
        stdout);
}

[[nodiscard]] Status invalid(luisa::string message, luisa::string detail = {}) {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}

[[nodiscard]] Status io_error(luisa::string message, const luisa::filesystem::path &path) {
    const auto text = path.string();
    return Status::error(StatusCode::io_error, std::move(message), luisa::string{text.c_str(), text.size()});
}

void print_status(const char *operation, const Status &status) {
    if (status.detail.empty()) {
        std::fprintf(stderr, "example_qwen_train: %s: %s\n", operation, status.message.c_str());
    } else {
        std::fprintf(stderr, "example_qwen_train: %s: %s (%s)\n", operation,
                     status.message.c_str(), status.detail.c_str());
    }
}

[[nodiscard]] std::FILE *open_file(const luisa::filesystem::path &path, bool write) noexcept {
#ifdef _WIN32
    return ::_wfopen(path.c_str(), write ? L"wb" : L"rb");
#else
    return std::fopen(path.c_str(), write ? "wb" : "rb");
#endif
}

class FileHandle {
public:
    explicit FileHandle(std::FILE *file = nullptr) noexcept : _file{file} {}
    ~FileHandle() noexcept { if (_file != nullptr) { std::fclose(_file); } }
    FileHandle(const FileHandle &) = delete;
    FileHandle &operator=(const FileHandle &) = delete;
    [[nodiscard]] std::FILE *get() const noexcept { return _file; }
    [[nodiscard]] explicit operator bool() const noexcept { return _file != nullptr; }
private:
    std::FILE *_file{nullptr};
};

[[nodiscard]] Status read_exact(std::FILE *file, void *data, size_t bytes,
                                const luisa::filesystem::path &path) {
    if (bytes != 0u && std::fread(data, 1u, bytes, file) != bytes) {
        return io_error("binary fixture is truncated or unreadable", path);
    }
    return Status::success();
}

[[nodiscard]] Status write_exact(std::FILE *file, const void *data, size_t bytes,
                                 const luisa::filesystem::path &path) {
    if (bytes != 0u && std::fwrite(data, 1u, bytes, file) != bytes) {
        return io_error("cannot write training dump", path);
    }
    return Status::success();
}

template<size_t N>
[[nodiscard]] std::array<std::byte, N> encode_le(uint64_t value) noexcept {
    std::array<std::byte, N> bytes{};
    for (size_t i = 0u; i < N; ++i) { bytes[i] = static_cast<std::byte>((value >> (i * 8u)) & 0xffu); }
    return bytes;
}

[[nodiscard]] uint64_t decode_le(const std::byte *bytes, size_t count) noexcept {
    uint64_t value = 0u;
    for (size_t i = 0u; i < count; ++i) { value |= static_cast<uint64_t>(std::to_integer<uint8_t>(bytes[i])) << (i * 8u); }
    return value;
}

[[nodiscard]] Status read_u32(std::FILE *file, uint32_t &value,
                              const luisa::filesystem::path &path) {
    std::array<std::byte, 4u> bytes{};
    if (auto status = read_exact(file, bytes.data(), bytes.size(), path); !status.ok()) { return status; }
    value = static_cast<uint32_t>(decode_le(bytes.data(), bytes.size()));
    return Status::success();
}

[[nodiscard]] Status read_u64(std::FILE *file, uint64_t &value,
                              const luisa::filesystem::path &path) {
    std::array<std::byte, 8u> bytes{};
    if (auto status = read_exact(file, bytes.data(), bytes.size(), path); !status.ok()) { return status; }
    value = decode_le(bytes.data(), bytes.size());
    return Status::success();
}

[[nodiscard]] Status write_u32(std::FILE *file, uint32_t value,
                               const luisa::filesystem::path &path) {
    const auto bytes = encode_le<4u>(value);
    return write_exact(file, bytes.data(), bytes.size(), path);
}

[[nodiscard]] Status write_u64(std::FILE *file, uint64_t value,
                               const luisa::filesystem::path &path) {
    const auto bytes = encode_le<8u>(value);
    return write_exact(file, bytes.data(), bytes.size(), path);
}

[[nodiscard]] Status read_text(const luisa::filesystem::path &path, luisa::string &text) {
    std::error_code ec;
    const auto size = luisa::filesystem::file_size(path, ec);
    if (ec) { return io_error("cannot stat JSON input", path); }
    if (size == 0u || size > 64ull * 1024ull * 1024ull || size > std::numeric_limits<size_t>::max()) {
        return invalid("JSON input size is invalid");
    }
    FileHandle file{open_file(path, false)};
    if (!file) { return io_error("cannot open JSON input", path); }
    text.resize(static_cast<size_t>(size));
    return read_exact(file.get(), text.data(), text.size(), path);
}

[[nodiscard]] Status make_path(luisa::string_view utf8, luisa::filesystem::path &path) {
    luisa::string copy{utf8};
    if (!luisa::path_from_utf8(copy, path)) { return invalid("path is not valid UTF-8", copy); }
    return Status::success();
}

[[nodiscard]] bool parse_u64(luisa::string_view text, uint64_t &value) noexcept {
    if (text.empty()) { return false; }
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

[[nodiscard]] bool parse_float(luisa::string_view text, float &value) noexcept {
    luisa::string copy{text};
    char *end = nullptr;
    value = std::strtof(copy.c_str(), &end);
    return end == copy.c_str() + copy.size() && end != copy.c_str() && std::isfinite(value);
}

struct CliArgs {
    luisa::string backend;
    luisa::string config;
    luisa::string model;
    luisa::string data;
    luisa::string idx;
    luisa::string fixture_dir;
    luisa::string dump_dir;
    luisa::string save_checkpoint;
    luisa::string resume_checkpoint;
    luisa::string dump_profile;
    luisa::string train_layers;
    luisa::optional<uint64_t> steps;
    luisa::optional<uint64_t> stop_after_step;
    luisa::optional<uint64_t> warmup_steps;
    luisa::optional<uint64_t> seed;
    luisa::optional<uint32_t> epochs;
    luisa::optional<uint32_t> seq_len;
    luisa::optional<uint32_t> batch_size;
    luisa::optional<uint32_t> accum_steps;
    luisa::optional<uint32_t> flush_layers;
    luisa::optional<uint32_t> save_interval;
    luisa::optional<uint32_t> log_interval;
    luisa::optional<float> lr;
    luisa::optional<float> grad_clip;
    luisa::optional<float> weight_decay;
    luisa::optional<uint32_t> lora_rank;
    luisa::optional<float> lora_alpha;
    luisa::optional<uint32_t> lora_target_mask;
    luisa::optional<OptimizerKind> optimizer;
    luisa::optional<ComputePrecision> precision;
    bool no_grad_checkpoint{false};
    bool selective_checkpoint{false};
    bool q8_0{false};
    bool no_pack{false};
};

[[nodiscard]] bool parse_args(int argc, char **argv, CliArgs &args, bool &early_exit, int &exit_code) {
    early_exit = false;
    exit_code = 0;
    for (int i = 1; i < argc; ++i) {
        const luisa::string_view option{argv[i]};
        if (option == "--help" || option == "-h") {
            print_usage();
            early_exit = true;
            return true;
        }
        if (option == "--version") {
            std::puts("example_qwen_train 1.0.0 (Qwen training M4)");
            early_exit = true;
            return true;
        }
        auto value = [&](luisa::string_view &out) -> bool {
            if (++i >= argc) {
                std::fprintf(stderr, "example_qwen_train: %.*s requires a value\n",
                             static_cast<int>(option.size()), option.data());
                return false;
            }
            out = luisa::string_view{argv[i]};
            return true;
        };
        auto set_string = [&](luisa::string &dst) -> bool {
            luisa::string_view text;
            if (!value(text)) { return false; }
            dst = text;
            return true;
        };
        auto set_u64 = [&](luisa::optional<uint64_t> &dst) -> bool {
            luisa::string_view text;
            uint64_t parsed = 0u;
            if (!value(text)) { return false; }
            if (!parse_u64(text, parsed)) {
                std::fprintf(stderr, "example_qwen_train: invalid unsigned integer for %.*s\n",
                             static_cast<int>(option.size()), option.data());
                return false;
            }
            dst = parsed;
            return true;
        };
        auto set_u32 = [&](luisa::optional<uint32_t> &dst) -> bool {
            luisa::optional<uint64_t> parsed;
            if (!set_u64(parsed)) { return false; }
            if (*parsed > UINT32_MAX) {
                std::fprintf(stderr, "example_qwen_train: value for %.*s exceeds uint32\n",
                             static_cast<int>(option.size()), option.data());
                return false;
            }
            dst = static_cast<uint32_t>(*parsed);
            return true;
        };
        auto set_float = [&](luisa::optional<float> &dst) -> bool {
            luisa::string_view text;
            float parsed = 0.0f;
            if (!value(text)) { return false; }
            if (!parse_float(text, parsed)) {
                std::fprintf(stderr, "example_qwen_train: invalid finite float for %.*s\n",
                             static_cast<int>(option.size()), option.data());
                return false;
            }
            dst = parsed;
            return true;
        };
        bool ok = true;
        if (option == "--backend") { ok = set_string(args.backend); }
        else if (option == "--config") { ok = set_string(args.config); }
        else if (option == "--model") { ok = set_string(args.model); }
        else if (option == "--data") { ok = set_string(args.data); }
        else if (option == "--idx") { ok = set_string(args.idx); }
        else if (option == "--fixture-dir") { ok = set_string(args.fixture_dir); }
        else if (option == "--dump-dir") { ok = set_string(args.dump_dir); }
        else if (option == "--save-checkpoint") { ok = set_string(args.save_checkpoint); }
        else if (option == "--resume-checkpoint") { ok = set_string(args.resume_checkpoint); }
        else if (option == "--dump-profile") { ok = set_string(args.dump_profile); }
        else if (option == "--train-layers") { ok = set_string(args.train_layers); }
        else if (option == "--steps") { ok = set_u64(args.steps); }
        else if (option == "--stop-after-step") { ok = set_u64(args.stop_after_step); }
        else if (option == "--warmup-steps") { ok = set_u64(args.warmup_steps); }
        else if (option == "--seed") { ok = set_u64(args.seed); }
        else if (option == "--epochs") { ok = set_u32(args.epochs); }
        else if (option == "--seq-len") { ok = set_u32(args.seq_len); }
        else if (option == "--batch-size") { ok = set_u32(args.batch_size); }
        else if (option == "--accum-steps") { ok = set_u32(args.accum_steps); }
        else if (option == "--flush-layers") { ok = set_u32(args.flush_layers); }
        else if (option == "--save-interval") { ok = set_u32(args.save_interval); }
        else if (option == "--log-interval") { ok = set_u32(args.log_interval); }
        else if (option == "--lr") { ok = set_float(args.lr); }
        else if (option == "--grad-clip") { ok = set_float(args.grad_clip); }
        else if (option == "--weight-decay") { ok = set_float(args.weight_decay); }
        else if (option == "--lora-rank") { ok = set_u32(args.lora_rank); }
        else if (option == "--lora-alpha") { ok = set_float(args.lora_alpha); }
        else if (option == "--lora-targets") {
            luisa::string_view text;
            ok = value(text);
            if (ok) {
                uint32_t mask = 0u;
                size_t begin = 0u;
                while (begin <= text.size()) {
                    const auto comma = text.find(',', begin);
                    const auto end = comma == luisa::string_view::npos ? text.size() : comma;
                    const auto item = text.substr(begin, end - begin);
                    if (item == "all" && text.size() == 3u) { mask = kLoraTargetAll; }
                    else if (item == "attn") { mask |= kLoraTargetAttn; }
                    else if (item == "gdn") { mask |= kLoraTargetGdn; }
                    else if (item == "ffn") { mask |= kLoraTargetFfn; }
                    else { ok = false; break; }
                    if (comma == luisa::string_view::npos) { break; }
                    begin = comma + 1u;
                }
                if (mask == 0u) { ok = false; }
                if (ok) { args.lora_target_mask = mask; }
            }
        }
        else if (option == "--no-grad-ckpt") { args.no_grad_checkpoint = true; }
        else if (option == "--selective-ckpt") { args.selective_checkpoint = true; }
        else if (option == "--q8-0") { args.q8_0 = true; }
        else if (option == "--no-pack") { args.no_pack = true; }
        else if (option == "--optimizer") {
            luisa::string_view text;
            ok = value(text);
            if (ok) {
                if (text == "adamw") { args.optimizer = OptimizerKind::adamw; }
                else if (text == "adamw_8bit") { args.optimizer = OptimizerKind::adamw_8bit; }
                else if (text == "sgd") { args.optimizer = OptimizerKind::sgd; }
                else { ok = false; }
            }
        } else if (option == "--precision") {
            luisa::string_view text;
            ok = value(text);
            if (ok) {
                if (text == "fp32") { args.precision = ComputePrecision::fp32; }
                else if (text == "bf16") { args.precision = ComputePrecision::bf16; }
                else { ok = false; }
            }
        } else {
            std::fprintf(stderr, "example_qwen_train: unknown option '%.*s'\n",
                         static_cast<int>(option.size()), option.data());
            ok = false;
        }
        if (!ok) {
            std::fputs("example_qwen_train: use --help for the supported options\n", stderr);
            exit_code = 1;
            return false;
        }
    }
    return true;
}

[[nodiscard]] Status load_base_config(const CliArgs &args, const luisa::filesystem::path *fixture_config,
                                      TrainingConfig &cfg) {
    luisa::string text;
    if (fixture_config != nullptr) {
        if (!args.config.empty()) { return invalid("--config is implicit in --fixture-dir; do not pass both"); }
        if (auto status = read_text(*fixture_config, text); !status.ok()) { return status; }
    } else if (!args.config.empty()) {
        luisa::filesystem::path path;
        if (auto status = make_path(args.config, path); !status.ok()) { return status; }
        if (auto status = read_text(path, text); !status.ok()) { return status; }
    } else {
        cfg = TrainingConfig{};
        return Status::success();
    }
    auto parsed = TrainingConfig::from_json(text);
    if (!parsed.ok()) { return std::move(parsed.status); }
    cfg = std::move(*parsed.value);
    return Status::success();
}

void apply_overrides(const CliArgs &args, TrainingConfig &cfg) {
    if (args.steps) { cfg.max_steps = *args.steps; cfg.scheduler.total_steps = *args.steps; }
    if (args.lr) { cfg.adamw.lr = *args.lr; cfg.sgd.lr = *args.lr; }
    if (args.optimizer) { cfg.optimizer_kind = *args.optimizer; }
    if (args.precision) { cfg.precision.compute = *args.precision; }
    if (args.seq_len) { cfg.seq_len = *args.seq_len; }
    if (args.batch_size) { cfg.micro_batch_size = *args.batch_size; }
    if (args.accum_steps) { cfg.accum_steps = *args.accum_steps; }
    if (args.grad_clip) { cfg.grad_clip = *args.grad_clip; }
    if (args.weight_decay) { cfg.adamw.weight_decay = *args.weight_decay; cfg.sgd.weight_decay = *args.weight_decay; }
    if (args.warmup_steps) { cfg.scheduler.warmup_steps = *args.warmup_steps; }
    if (args.seed) { cfg.seed = *args.seed; }
    if (args.no_grad_checkpoint) { cfg.grad_checkpointing = false; }
    if (args.lora_rank) { cfg.lora.enabled = true; cfg.lora.rank = *args.lora_rank; }
    if (args.lora_alpha) { cfg.lora.alpha = *args.lora_alpha; }
    if (args.lora_target_mask) { cfg.lora.target_mask = *args.lora_target_mask; }
    if (args.selective_checkpoint) { cfg.grad_checkpointing = true; cfg.selective_checkpointing = true; }
    if (args.no_pack) { cfg.pack_sequences = false; }
    if (args.flush_layers) { cfg.flush_layers = *args.flush_layers; }
    if (args.save_interval) { cfg.save_interval = *args.save_interval; }
    if (args.log_interval) { cfg.log_interval = *args.log_interval; }
    if (!args.save_checkpoint.empty()) { cfg.checkpoint_dir = args.save_checkpoint; }
}

[[nodiscard]] bool json_u64(yyjson_val *root, const char *name, uint64_t &out) noexcept {
    auto *value = yyjson_obj_get(root, name);
    if (value == nullptr || !yyjson_is_uint(value)) { return false; }
    out = yyjson_get_uint(value);
    return true;
}

[[nodiscard]] bool json_double(yyjson_val *root, const char *name, double &out) noexcept {
    auto *value = yyjson_obj_get(root, name);
    if (value == nullptr || !yyjson_is_num(value)) { return false; }
    out = yyjson_get_num(value);
    return std::isfinite(out);
}

[[nodiscard]] Status load_geometry(const luisa::filesystem::path &path, Qwen35Geometry &g) {
    luisa::string text;
    if (auto status = read_text(path, text); !status.ok()) { return status; }
    JsonDoc doc{yyjson_read(text.data(), text.size(), YYJSON_READ_NOFLAG), &yyjson_doc_free};
    if (!doc) { return invalid("fixture geometry.json is malformed"); }
    auto *root = yyjson_doc_get_root(doc.get());
    if (root == nullptr || !yyjson_is_obj(root)) { return invalid("fixture geometry.json root must be an object"); }
#define QWEN_FIXTURE_GEOMETRY_UINT(field) if (!json_u64(root, #field, g.field)) { return invalid("fixture geometry field is missing or invalid", #field); }
    QWEN_FIXTURE_GEOMETRY_UINT(hidden);
    QWEN_FIXTURE_GEOMETRY_UINT(layers);
    QWEN_FIXTURE_GEOMETRY_UINT(ffn);
    QWEN_FIXTURE_GEOMETRY_UINT(vocab);
    QWEN_FIXTURE_GEOMETRY_UINT(q_heads);
    QWEN_FIXTURE_GEOMETRY_UINT(kv_heads);
    QWEN_FIXTURE_GEOMETRY_UINT(head_dim);
    QWEN_FIXTURE_GEOMETRY_UINT(q_proj_n);
    QWEN_FIXTURE_GEOMETRY_UINT(kv_proj_n);
    QWEN_FIXTURE_GEOMETRY_UINT(o_proj_k);
    QWEN_FIXTURE_GEOMETRY_UINT(rope_dims);
    if (!json_double(root, "rope_theta", g.rope_theta)) { return invalid("fixture rope_theta is missing or invalid"); }
    QWEN_FIXTURE_GEOMETRY_UINT(gdn_qk_heads);
    QWEN_FIXTURE_GEOMETRY_UINT(gdn_v_heads);
    QWEN_FIXTURE_GEOMETRY_UINT(gdn_head_dim);
    QWEN_FIXTURE_GEOMETRY_UINT(gdn_qkv_n);
    QWEN_FIXTURE_GEOMETRY_UINT(gdn_z_n);
    QWEN_FIXTURE_GEOMETRY_UINT(gdn_gate_n);
    QWEN_FIXTURE_GEOMETRY_UINT(gdn_out_k);
    QWEN_FIXTURE_GEOMETRY_UINT(conv_kernel);
    QWEN_FIXTURE_GEOMETRY_UINT(full_attention_interval);
    if (!json_double(root, "rms_eps", g.rms_eps)) { return invalid("fixture rms_eps is missing or invalid"); }
    QWEN_FIXTURE_GEOMETRY_UINT(context_length);
#undef QWEN_FIXTURE_GEOMETRY_UINT
    return Status::success();
}

struct HostFixtureTensor {
    const ParamEntry *entry{nullptr};
    luisa::vector<float> values;
    bool seen{false};
};

struct HostLoraWeight {
    luisa::string name;
    luisa::vector<float> values;
};

[[nodiscard]] Status load_fixture_weights(Device &device, Stream &stream,
                                          const luisa::filesystem::path &path,
                                          const Qwen35Geometry &geometry,
                                          const TrainingConfig &cfg,
                                          QwenDeviceWeights &weights,
                                          luisa::vector<HostLoraWeight> &lora_initial) {
    // Building the plan here gives us the exact optional adapter inventory while
    // keeping QwenDeviceWeights limited to the read-only base model tensors.
    auto registry = ParameterRegistry::build_plan(geometry, cfg);
    if (!registry.ok()) { return std::move(registry.status); }
    const auto entries = registry.value->entries();
    size_t base_count = 0u, lora_count = 0u;
    for (const auto &entry : entries) { entry.is_lora_param ? ++lora_count : ++base_count; }
    FileHandle file{open_file(path, false)};
    if (!file) { return io_error("cannot open fixture init_weights.bin", path); }
    std::array<std::byte, 8u> magic{};
    if (auto status = read_exact(file.get(), magic.data(), magic.size(), path); !status.ok()) { return status; }
    if (std::memcmp(magic.data(), "QFIXW001", 8u) != 0) { return invalid("fixture init_weights.bin magic must be QFIXW001"); }
    uint32_t tensor_count = 0u;
    if (auto status = read_u32(file.get(), tensor_count, path); !status.ok()) { return status; }
    if (tensor_count != base_count && (!cfg.lora.enabled || tensor_count != entries.size())) {
        return invalid("fixture tensor count does not match the base or base+LoRA inventory");
    }
    luisa::vector<HostFixtureTensor> host(entries.size());
    for (uint32_t record = 0u; record < tensor_count; ++record) {
        uint32_t name_length = 0u;
        if (auto status = read_u32(file.get(), name_length, path); !status.ok()) { return status; }
        if (name_length == 0u || name_length > 4096u) { return invalid("fixture tensor name length is invalid"); }
        luisa::string name(name_length, '\0');
        if (auto status = read_exact(file.get(), name.data(), name.size(), path); !status.ok()) { return status; }
        size_t entry_index = entries.size();
        for (size_t i = 0u; i < entries.size(); ++i) {
            const auto &entry = entries[i];
            if (name == entry.hf_name || name == entry.name) {
                if (entry_index != entries.size()) { return invalid("ambiguous HF/GGUF fixture tensor name", name); }
                entry_index = i;
            }
        }
        if (entry_index == entries.size()) { return invalid("fixture tensor is absent from geometry/LoRA inventory", name); }
        auto &destination = host[entry_index];
        if (destination.seen) { return invalid("duplicate fixture tensor", name); }
        destination.seen = true;
        destination.entry = &entries[entry_index];
        uint32_t ndims = 0u;
        if (auto status = read_u32(file.get(), ndims, path); !status.ok()) { return status; }
        if (ndims != destination.entry->dims.size()) { return invalid("fixture tensor rank mismatch", name); }
        for (uint32_t d = 0u; d < ndims; ++d) {
            uint64_t dim = 0u;
            if (auto status = read_u64(file.get(), dim, path); !status.ok()) { return status; }
            if (dim != destination.entry->dims[d]) { return invalid("fixture tensor shape mismatch", name); }
        }
        uint64_t count = 0u;
        if (auto status = read_u64(file.get(), count, path); !status.ok()) { return status; }
        if (count != destination.entry->element_count || count > std::numeric_limits<size_t>::max()) {
            return invalid("fixture tensor element count mismatch", name);
        }
        destination.values.resize(static_cast<size_t>(count));
        if (auto status = read_exact(file.get(), destination.values.data(), destination.values.size() * sizeof(float), path); !status.ok()) { return status; }
    }
    size_t seen_lora = 0u;
    lora_initial.clear();
    for (size_t i = 0u; i < host.size(); ++i) {
        auto &source = host[i];
        const auto &entry = entries[i];
        if (entry.is_lora_param) {
            if (source.seen) {
                ++seen_lora;
                lora_initial.emplace_back(HostLoraWeight{entry.hf_name, std::move(source.values)});
            }
            continue; // adapters are initialized into registry masters after Trainer::create
        }
        if (!source.seen) { return invalid("fixture is missing a required base parameter", entry.name); }
    }
    if (seen_lora != 0u && seen_lora != lora_count) {
        return invalid("fixture must contain either no LoRA tensors or the complete A/B inventory");
    }

    luisa::vector<QwenDeviceTensor> tensors;
    tensors.reserve(base_count);
    for (size_t i = 0u; i < host.size(); ++i) {
        auto &source = host[i];
        const auto &entry = entries[i];
        if (entry.is_lora_param) { continue; }
        QwenDeviceTensor tensor;
        tensor.role = entry.role;
        tensor.layer = entry.layer;
        tensor.name = entry.name;
        tensor.dims = entry.dims;
        tensor.element_count = entry.element_count;
        const bool bf16 = cfg.precision.compute == ComputePrecision::bf16 && entry.apply_weight_decay;
        if (bf16) {
            tensor.storage = WeightStorage::bf16_packed;
            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            if (auto status = luisa::qwen::dsl::host_pack_matrix(
                    luisa::qwen::dsl::QwenWeightFormat::bf16, source.values,
                    entry.dims[0], entry.dims[1], 0u, words, scales);
                !status.ok()) { return status; }
            tensor.packed = device.create_buffer<uint32_t>(words.size());
            stream << tensor.packed.copy_from(luisa::span<const uint32_t>{words}) << synchronize();
        } else {
            tensor.storage = WeightStorage::f32_dense;
            tensor.f32 = device.create_buffer<float>(source.values.size());
            stream << tensor.f32.copy_from(luisa::span<const float>{source.values}) << synchronize();
        }
        tensors.emplace_back(std::move(tensor));
    }
    weights = QwenDeviceWeights::from_device_tensors(std::move(tensors));
    return Status::success();
}

[[nodiscard]] Status load_fixture_batches(const luisa::filesystem::path &path,
                                          const TrainingConfig &cfg,
                                          luisa::vector<TokenBatch> &batches) {
    FileHandle file{open_file(path, false)};
    if (!file) { return io_error("cannot open fixture batches.bin", path); }
    std::array<std::byte, 8u> magic{};
    if (auto status = read_exact(file.get(), magic.data(), magic.size(), path); !status.ok()) { return status; }
    if (std::memcmp(magic.data(), "QFIXB001", 8u) != 0) { return invalid("fixture batches.bin magic must be QFIXB001"); }
    uint32_t count = 0u, batch_size = 0u, seq_len = 0u;
    if (auto status = read_u32(file.get(), count, path); !status.ok()) { return status; }
    if (auto status = read_u32(file.get(), batch_size, path); !status.ok()) { return status; }
    if (auto status = read_u32(file.get(), seq_len, path); !status.ok()) { return status; }
    if (count == 0u || batch_size != cfg.micro_batch_size || seq_len != cfg.seq_len) {
        return invalid("fixture batch count/shape does not match TrainingConfig");
    }
    const uint64_t elements64 = static_cast<uint64_t>(batch_size) * seq_len;
    if (elements64 > std::numeric_limits<size_t>::max()) { return invalid("fixture batch extent overflows size_t"); }
    const auto elements = static_cast<size_t>(elements64);
    batches.clear();
    batches.reserve(count);
    for (uint32_t b = 0u; b < count; ++b) {
        TokenBatch batch;
        batch.batch_size = batch_size;
        batch.seq_len = seq_len;
        batch.input_ids.resize(elements);
        batch.labels.resize(elements);
        batch.position_ids.resize(elements);
        batch.doc_ids.resize(elements);
        if (auto status = read_exact(file.get(), batch.input_ids.data(), elements * sizeof(int32_t), path); !status.ok()) { return status; }
        if (auto status = read_exact(file.get(), batch.labels.data(), elements * sizeof(int32_t), path); !status.ok()) { return status; }
        if (auto status = read_exact(file.get(), batch.position_ids.data(), elements * sizeof(int32_t), path); !status.ok()) { return status; }
        if (auto status = read_exact(file.get(), batch.doc_ids.data(), elements * sizeof(int32_t), path); !status.ok()) { return status; }
        batches.emplace_back(std::move(batch));
    }
    return Status::success();
}

[[nodiscard]] Status dump_view(std::FILE *file, Stream &stream, BufferView<float> view,
                               const luisa::filesystem::path &path) {
    luisa::vector<float> host;
    constexpr size_t chunk = 1u << 20;
    for (size_t offset = 0u; offset < view.size();) {
        const auto count = std::min(chunk, view.size() - offset);
        host.resize(count);
        stream << view.subview(offset, count).copy_to(luisa::span<float>{host}) << synchronize();
        if (auto status = write_exact(file, host.data(), count * sizeof(float), path); !status.ok()) { return status; }
        offset += count;
    }
    return Status::success();
}

[[nodiscard]] Status dump_zeros(std::FILE *file, uint64_t count,
                                const luisa::filesystem::path &path) {
    luisa::vector<float> zeros(static_cast<size_t>(std::min<uint64_t>(count, 1u << 20)), 0.0f);
    uint64_t remaining = count;
    while (remaining != 0u) {
        const auto n = static_cast<size_t>(std::min<uint64_t>(remaining, zeros.size()));
        if (auto status = write_exact(file, zeros.data(), n * sizeof(float), path); !status.ok()) { return status; }
        remaining -= n;
    }
    return Status::success();
}

[[nodiscard]] Status dump_parameters(Stream &stream, ParameterRegistry &registry,
                                     const luisa::filesystem::path &path, bool gradients) {
    FileHandle file{open_file(path, true)};
    if (!file) { return io_error("cannot create parameter dump", path); }
    if (auto status = write_exact(file.get(), gradients ? "QFIXG001" : "QFIXW001", 8u, path); !status.ok()) { return status; }
    uint64_t dump_count = 0u;
    for (const auto &entry : registry.entries()) {
        if (!registry.config().lora.enabled || entry.is_lora_param) { ++dump_count; }
    }
    if (dump_count > UINT32_MAX) { return invalid("too many parameters for fixture dump"); }
    if (auto status = write_u32(file.get(), static_cast<uint32_t>(dump_count), path); !status.ok()) { return status; }
    for (auto &entry : registry.entries()) {
        if (registry.config().lora.enabled && !entry.is_lora_param) { continue; }
        if (entry.hf_name.size() > UINT32_MAX) { return invalid("parameter name is too long for fixture dump"); }
        if (auto status = write_u32(file.get(), static_cast<uint32_t>(entry.hf_name.size()), path); !status.ok()) { return status; }
        if (auto status = write_exact(file.get(), entry.hf_name.data(), entry.hf_name.size(), path); !status.ok()) { return status; }
        if (auto status = write_u64(file.get(), entry.element_count, path); !status.ok()) { return status; }
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                if (gradients && !entry.requires_grad) {
                    if (auto status = dump_zeros(file.get(), shard.spec.elem_count, path); !status.ok()) { return status; }
                } else if (auto status = dump_view(file.get(), stream,
                                                   gradients ? shard.grad : shard.master_f32, path);
                           !status.ok()) { return status; }
            }
        } else if (gradients && !entry.requires_grad) {
            if (auto status = dump_zeros(file.get(), entry.element_count, path); !status.ok()) { return status; }
        } else if (auto status = dump_view(file.get(), stream,
                                           gradients ? entry.grad : entry.master_f32, path);
                   !status.ok()) { return status; }
    }
    stream << synchronize();
    if (std::fflush(file.get()) != 0) { return io_error("cannot flush parameter dump", path); }
    return Status::success();
}

struct StepMetric {
    uint64_t step{0u};
    float loss{0.0f};
    float lr{0.0f};
    float grad_norm{0.0f};
};

[[nodiscard]] Status write_metrics(const luisa::filesystem::path &path,
                                   const luisa::vector<StepMetric> &metrics) {
    MutJsonDoc doc{yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free};
    if (!doc) { return Status::error(StatusCode::out_of_memory, "cannot allocate step metrics JSON"); }
    auto *root = yyjson_mut_arr(doc.get());
    if (root == nullptr) { return Status::error(StatusCode::out_of_memory, "cannot allocate step metrics root"); }
    yyjson_mut_doc_set_root(doc.get(), root);
    for (const auto &metric : metrics) {
        auto *object = yyjson_mut_obj(doc.get());
        if (object == nullptr ||
            !yyjson_mut_obj_add_uint(doc.get(), object, "step", metric.step) ||
            !yyjson_mut_obj_add_real(doc.get(), object, "loss", metric.loss) ||
            !yyjson_mut_obj_add_real(doc.get(), object, "lr", metric.lr) ||
            !yyjson_mut_obj_add_real(doc.get(), object, "grad_norm", metric.grad_norm) ||
            !yyjson_mut_arr_append(root, object)) {
            return Status::error(StatusCode::out_of_memory, "cannot append step metrics JSON");
        }
    }
    size_t length = 0u;
    WriterText text{yyjson_mut_write(doc.get(), YYJSON_WRITE_PRETTY, &length)};
    if (!text) { return Status::error(StatusCode::out_of_memory, "cannot serialize step metrics JSON"); }
    FileHandle file{open_file(path, true)};
    if (!file) { return io_error("cannot create step_metrics.json", path); }
    return write_exact(file.get(), text.get(), length, path);
}

[[nodiscard]] Status apply_layer_mask(Trainer &trainer, luisa::string_view csv) {
    if (csv.empty()) { return Status::success(); }
    if (trainer.config().lora.enabled) { return invalid("--train-layers cannot be combined with LoRA; use --lora-targets"); }
    if (auto status = trainer.parameters().freeze_all(); !status.ok()) { return status; }
    size_t begin = 0u;
    while (begin < csv.size()) {
        const auto comma = csv.find(',', begin);
        const auto end = comma == luisa::string_view::npos ? csv.size() : comma;
        const auto item = csv.substr(begin, end - begin);
        uint64_t layer = 0u;
        if (!parse_u64(item, layer) || layer >= trainer.geometry().layers) {
            return invalid("--train-layers contains an invalid layer index", luisa::string{item});
        }
        if (auto status = trainer.parameters().unfreeze_layer(layer); !status.ok()) { return status; }
        if (comma == luisa::string_view::npos) { break; }
        begin = comma + 1u;
    }
    return Status::success();
}

[[nodiscard]] Status save_named_checkpoint(Trainer &trainer, luisa::string_view name,
                                           const DatasetCursor *cursor, float loss) {
    luisa::filesystem::path path;
    if (auto status = make_path(name, path); !status.ok()) { return status; }
    return trainer.save_checkpoint(path, cursor, loss);
}

[[nodiscard]] Status load_named_checkpoint(Trainer &trainer, luisa::string_view name,
                                           DatasetCursor &cursor, float &loss) {
    luisa::filesystem::path path;
    if (auto status = make_path(name, path); !status.ok()) { return status; }
    return trainer.load_checkpoint(path, &cursor, &loss);
}

[[nodiscard]] Status write_profile(Trainer &trainer, luisa::string_view directory);

[[nodiscard]] Status run_fixture(Device &device, Stream &stream, const CliArgs &args,
                                 TrainingConfig cfg) {
    luisa::filesystem::path fixture_dir, dump_dir;
    if (auto status = make_path(args.fixture_dir, fixture_dir); !status.ok()) { return status; }
    if (auto status = make_path(args.dump_dir, dump_dir); !status.ok()) { return status; }
    Qwen35Geometry geometry{};
    if (auto status = load_geometry(fixture_dir / "geometry.json", geometry); !status.ok()) { return status; }
    QwenDeviceWeights weights;
    luisa::vector<HostLoraWeight> lora_initial;
    if (auto status = load_fixture_weights(device, stream, fixture_dir / "init_weights.bin",
                                           geometry, cfg, weights, lora_initial);
        !status.ok()) { return status; }
    luisa::vector<TokenBatch> batches;
    if (auto status = load_fixture_batches(fixture_dir / "batches.bin", cfg, batches); !status.ok()) { return status; }
    auto created = Trainer::create(device, stream, geometry, weights, cfg);
    if (!created.ok()) { return std::move(created.status); }
    auto &trainer = **created.value;
    for (const auto &initial : lora_initial) {
        auto *entry = trainer.parameters().find(initial.name);
        if (entry == nullptr || !entry->is_lora_param || entry->master_f32.size() != initial.values.size()) {
            return invalid("fixture LoRA tensor does not match the allocated adapter", initial.name);
        }
        stream << entry->master_f32.copy_from(luisa::span<const float>{initial.values});
    }
    stream << synchronize();
    if (auto status = apply_layer_mask(trainer, args.train_layers); !status.ok()) { return status; }

    uint64_t batch_cursor = 0u;
    float restored_loss = 0.0f;
    if (!args.resume_checkpoint.empty()) {
        DatasetCursor cursor{};
        if (auto status = load_named_checkpoint(trainer, args.resume_checkpoint, cursor, restored_loss); !status.ok()) { return status; }
        batch_cursor = cursor.batch_index;
    }
    std::error_code ec;
    luisa::filesystem::create_directories(dump_dir, ec);
    if (ec) { return io_error("cannot create fixture dump directory", dump_dir); }
    luisa::vector<StepMetric> metrics;
    bool wrote_grads = trainer.global_step() != 0u;
    float last_loss = restored_loss;
    bool stopped = false;
    while (!stopped && (cfg.max_steps == 0u || trainer.global_step() < cfg.max_steps)) {
        if (args.stop_after_step && trainer.global_step() >= *args.stop_after_step) { break; }
#if QWEN_TRAIN_ENABLE_PROFILE
        // Fixture mode drives the public micro-batch methods directly rather
        // than train_step, so bracket the equivalent optimizer step explicitly.
        trainer.profiler().begin_step(trainer.global_step());
#endif
        if (auto status = trainer.zero_grad(); !status.ok()) { return status; }
        float accumulated_loss = 0.0f;
        for (uint32_t micro = 0u; micro < cfg.accum_steps; ++micro) {
            const auto &batch = batches[static_cast<size_t>(batch_cursor % batches.size())];
            ++batch_cursor;
            float loss = 0.0f;
            if (auto status = trainer.forward_backward(batch, 1.0f / cfg.accum_steps, true, &loss); !status.ok()) { return status; }
            if (!std::isfinite(loss)) { return invalid("fixture produced a non-finite loss"); }
            accumulated_loss += loss;
        }
        if (!wrote_grads && trainer.global_step() == 0u) {
            if (auto status = dump_parameters(stream, trainer.parameters(), dump_dir / "grads_step1.bin", true); !status.ok()) { return status; }
            wrote_grads = true;
        }
        TrainProgress progress{};
        if (auto status = trainer.optimizer_step(&progress); !status.ok()) { return status; }
#if QWEN_TRAIN_ENABLE_PROFILE
        trainer.profiler().end_step();
#endif
        progress.loss = accumulated_loss / cfg.accum_steps;
        last_loss = progress.loss;
        metrics.emplace_back(StepMetric{progress.step, progress.loss, progress.lr, progress.grad_norm});
        if (cfg.log_interval != 0u && progress.step % cfg.log_interval == 0u) {
            std::printf("step=%llu loss=%.9g lr=%.9g grad_norm=%.9g ms=%.3f tok/s=%.3f vram=%llu (%.3f GiB)\n",
                        static_cast<unsigned long long>(progress.step), progress.loss,
                        progress.lr, progress.grad_norm, progress.elapsed_sec * 1000.0,
                        progress.tokens_per_sec, static_cast<unsigned long long>(progress.vram_bytes),
                        static_cast<double>(progress.vram_bytes) / 1073741824.0);
        }
        DatasetCursor cursor{};
        cursor.batch_index = batch_cursor;
        if (!args.save_checkpoint.empty() && cfg.save_interval != 0u &&
            progress.step % cfg.save_interval == 0u) {
            if (auto status = save_named_checkpoint(trainer, args.save_checkpoint, &cursor, last_loss); !status.ok()) { return status; }
        }
        if (args.stop_after_step && progress.step >= *args.stop_after_step) { stopped = true; }
    }
    if (!wrote_grads) {
        // A zero-step fixture still has a well-defined dump inventory; gradients
        // are zero and no optimizer update has occurred.
        if (auto status = trainer.zero_grad(); !status.ok()) { return status; }
        if (auto status = dump_parameters(stream, trainer.parameters(), dump_dir / "grads_step1.bin", true); !status.ok()) { return status; }
    }
    if (auto status = dump_parameters(stream, trainer.parameters(), dump_dir / "weights_final.bin", false); !status.ok()) { return status; }
    if (auto status = write_metrics(dump_dir / "step_metrics.json", metrics); !status.ok()) { return status; }
    if (!args.save_checkpoint.empty()) {
        DatasetCursor cursor{};
        cursor.batch_index = batch_cursor;
        if (auto status = save_named_checkpoint(trainer, args.save_checkpoint, &cursor, last_loss); !status.ok()) { return status; }
    }
    if (!args.dump_profile.empty()) {
        if (auto status = write_profile(trainer, args.dump_profile); !status.ok()) { return status; }
    }
    std::printf("fixture complete: steps=%llu batches=%llu last_loss=%.9g\n",
                static_cast<unsigned long long>(trainer.global_step()),
                static_cast<unsigned long long>(batch_cursor), last_loss);
    return Status::success();
}

[[nodiscard]] Status write_profile(Trainer &trainer, luisa::string_view directory) {
#if QWEN_TRAIN_ENABLE_PROFILE
    luisa::filesystem::path dir;
    if (auto status = make_path(directory, dir); !status.ok()) { return status; }
    std::error_code ec;
    luisa::filesystem::create_directories(dir, ec);
    if (ec) { return io_error("cannot create profile directory", dir); }
    if (auto status = trainer.profiler().write_steps_csv(dir / "steps.csv"); !status.ok()) { return status; }
    if (auto status = trainer.profiler().write_kernels_csv(dir / "kernels.csv"); !status.ok()) { return status; }
    if (auto status = trainer.profiler().write_chrome_trace_json(dir / "trace.json"); !status.ok()) { return status; }
    return trainer.profiler().write_summary_json(dir / "summary.json");
#else
    static_cast<void>(trainer);
    static_cast<void>(directory);
    return Status::error(StatusCode::unsupported,
                         "--dump-profile requires a qwen_train_profile build (QWEN_TRAIN_ENABLE_PROFILE=1)");
#endif
}

[[nodiscard]] Status run_normal(Device &device, Stream &stream, const CliArgs &args,
                                TrainingConfig cfg) {
    luisa::filesystem::path model_path, data_path, idx_path;
    if (auto status = make_path(args.model, model_path); !status.ok()) { return status; }
    if (auto status = make_path(args.data, data_path); !status.ok()) { return status; }
    auto reader = GgufReader::open(model_path);
    if (!reader.ok()) { return std::move(reader.status); }
    auto model = Qwen35Model::load(**reader.value);
    if (!model.ok()) { return std::move(model.status); }
    auto tokenizer = QwenTokenizer::load(**reader.value, model.value->config().geometry.vocab);
    if (!tokenizer.ok()) { return std::move(tokenizer.status); }
    QwenWeightUploadOptions upload_options;
    upload_options.q8_0 = args.q8_0;
    auto weights = QwenDeviceWeights::upload(device, stream, **reader.value, *model.value, upload_options);
    if (!weights.ok()) { return std::move(weights.status); }
    auto created = Trainer::create(device, stream, *model.value, *weights.value, cfg);
    if (!created.ok()) { return std::move(created.status); }
    auto &trainer = **created.value;
    if (auto status = apply_layer_mask(trainer, args.train_layers); !status.ok()) { return status; }

    const auto extension = data_path.extension().string();
    Result<Dataset> dataset = Result<Dataset>::failure(StatusCode::internal_error, "unset dataset");
    const auto text_tokenizer = TextTokenizer::from_qwen(**tokenizer.value);
    if (extension == ".txt") {
        dataset = Dataset::load_txt(data_path, text_tokenizer);
    } else if (extension == ".jsonl") {
        dataset = Dataset::load_jsonl(data_path, text_tokenizer);
    } else if (extension == ".bin") {
        if (args.idx.empty()) { return invalid("--data .bin requires --idx <path.idx>"); }
        if (auto status = make_path(args.idx, idx_path); !status.ok()) { return status; }
        dataset = Dataset::load_bin_idx(data_path, idx_path);
    } else {
        return invalid("--data extension must be .txt, .jsonl, or .bin");
    }
    if (!dataset.ok()) { return std::move(dataset.status); }
    DataLoaderConfig loader_config;
    loader_config.batch_size = cfg.micro_batch_size;
    loader_config.seq_len = cfg.seq_len;
    loader_config.ignore_index = cfg.ignore_index;
    loader_config.pad_token_id = static_cast<int32_t>((*tokenizer.value)->pad_id());
    loader_config.pack_sequences = cfg.pack_sequences;
    loader_config.seed = cfg.seed;
    loader_config.prefetch_depth = 2u;
    DataLoader loader{*dataset.value, loader_config};
    if (auto status = loader.status(); !status.ok()) { return status; }
    if (!args.resume_checkpoint.empty()) {
        DatasetCursor cursor{};
        float loss = 0.0f;
        if (auto status = load_named_checkpoint(trainer, args.resume_checkpoint, cursor, loss); !status.ok()) { return status; }
        if (auto status = loader.seek(cursor); !status.ok()) { return status; }
    }
    Status callback_status = Status::success();
    float last_loss = 0.0f;
    auto callback = [&](const TrainProgress &progress) {
        last_loss = progress.loss;
        if (cfg.log_interval != 0u && progress.step % cfg.log_interval == 0u) {
            std::printf("step=%llu loss=%.9g lr=%.9g grad_norm=%.9g ms=%.3f tok/s=%.3f vram=%llu (%.3f GiB)\n",
                        static_cast<unsigned long long>(progress.step), progress.loss,
                        progress.lr, progress.grad_norm, progress.elapsed_sec * 1000.0,
                        progress.tokens_per_sec, static_cast<unsigned long long>(progress.vram_bytes),
                        static_cast<double>(progress.vram_bytes) / 1073741824.0);
        }
        if (callback_status.ok() && !args.save_checkpoint.empty() && cfg.save_interval != 0u &&
            progress.step % cfg.save_interval == 0u) {
            const auto cursor = loader.cursor();
            callback_status = save_named_checkpoint(trainer, args.save_checkpoint, &cursor, progress.loss);
        }
    };
    if (auto status = trainer.fit(loader, args.epochs.value_or(1u), callback); !status.ok()) { return status; }
    if (!callback_status.ok()) { return callback_status; }
    if (!args.save_checkpoint.empty()) {
        const auto cursor = loader.cursor();
        if (auto status = save_named_checkpoint(trainer, args.save_checkpoint, &cursor, last_loss); !status.ok()) { return status; }
    }
    if (!args.dump_profile.empty()) {
        if (auto status = write_profile(trainer, args.dump_profile); !status.ok()) { return status; }
    }
    return Status::success();
}

}// namespace

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    CliArgs args;
    bool early_exit = false;
    int exit_code = 0;
    if (!parse_args(argc, argv, args, early_exit, exit_code)) { return exit_code; }
    if (early_exit) { return 0; }
    if (args.backend != "cuda" && args.backend != "vk") {
        std::fputs("example_qwen_train: training requires explicit --backend cuda|vk (no fallback)\n", stderr);
        return 1;
    }
    const bool fixture = !args.fixture_dir.empty() || !args.dump_dir.empty();
    if (fixture && (args.fixture_dir.empty() || args.dump_dir.empty())) {
        std::fputs("example_qwen_train: fixture mode requires both --fixture-dir and --dump-dir\n", stderr);
        return 1;
    }
    if (fixture && (!args.model.empty() || !args.data.empty() || !args.idx.empty())) {
        std::fputs("example_qwen_train: --model/--data/--idx cannot be combined with fixture mode\n", stderr);
        return 1;
    }
    if (!fixture && (args.model.empty() || args.data.empty())) {
        std::fputs("example_qwen_train: normal training requires --model and --data\n", stderr);
        return 1;
    }
    luisa::filesystem::path fixture_config_path;
    TrainingConfig cfg;
    Status status = Status::success();
    if (fixture) {
        status = make_path(args.fixture_dir, fixture_config_path);
        if (status.ok()) { fixture_config_path /= "config.json"; }
    }
    if (status.ok()) { status = load_base_config(args, fixture ? &fixture_config_path : nullptr, cfg); }
    if (!status.ok()) {
        print_status("configuration failed", status);
        return 2;
    }
    apply_overrides(args, cfg);
    if (auto valid = cfg.validate(); !valid.ok()) {
        print_status("configuration failed", valid);
        return 1;
    }

    Context context{argv[0]};
    auto device = context.create_device(args.backend.c_str());
    if (!device) {
        std::fprintf(stderr, "example_qwen_train: backend '%s' is unavailable\n", args.backend.c_str());
        return 2;
    }
    auto stream = device.create_stream();
    if (!stream) {
        std::fputs("example_qwen_train: cannot create stream\n", stderr);
        return 2;
    }
    status = fixture ? run_fixture(device, stream, args, cfg)
                     : run_normal(device, stream, args, cfg);
    if (!status.ok()) {
        print_status("training failed", status);
        return 2;
    }
    return 0;
}
