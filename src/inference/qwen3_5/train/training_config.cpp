#include "train/training_config.h"

#include <yyjson.h>

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <utility>

namespace luisa::qwen::train
{
namespace
{

using JsonDoc    = std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)>;
using MutJsonDoc = std::unique_ptr<yyjson_mut_doc, decltype(&yyjson_mut_doc_free)>;

struct WriterDeleter {
    void operator()(char* p) const noexcept { std::free(p); }
};
using WriterText = std::unique_ptr<char, WriterDeleter>;

[[nodiscard]] luisa::string_view precision_name(ComputePrecision value) noexcept
{
    switch (value)
    {
    case ComputePrecision::fp32:
        return "fp32";
    case ComputePrecision::bf16:
        return "bf16";
    }
    return "unknown";
}

[[nodiscard]] luisa::string_view optimizer_name(OptimizerKind value) noexcept
{
    switch (value)
    {
    case OptimizerKind::adamw:
        return "adamw";
    case OptimizerKind::adamw_8bit:
        return "adamw_8bit";
    case OptimizerKind::sgd:
        return "sgd";
    }
    return "unknown";
}

[[nodiscard]] luisa::string_view scheduler_name(SchedulerKind value) noexcept
{
    switch (value)
    {
    case SchedulerKind::constant:
        return "constant";
    case SchedulerKind::linear:
        return "linear";
    case SchedulerKind::cosine_with_warmup:
        return "cosine_with_warmup";
    }
    return "unknown";
}

[[nodiscard]] bool valid_precision(ComputePrecision value) noexcept
{
    return value == ComputePrecision::fp32 || value == ComputePrecision::bf16;
}

[[nodiscard]] bool valid_optimizer(OptimizerKind value) noexcept
{
    return value == OptimizerKind::adamw || value == OptimizerKind::adamw_8bit || value == OptimizerKind::sgd;
}

[[nodiscard]] bool valid_scheduler(SchedulerKind value) noexcept
{
    return value == SchedulerKind::constant || value == SchedulerKind::linear || value == SchedulerKind::cosine_with_warmup;
}

[[nodiscard]] Status invalid(luisa::string message, luisa::string detail = {})
{
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}

[[nodiscard]] bool read_number(yyjson_val* object, const char* key, float& out) noexcept
{
    auto* value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_num(value)) { return false; }
    out = static_cast<float>(yyjson_get_num(value));
    return true;
}

[[nodiscard]] bool read_number(yyjson_val* object, const char* key, double& out) noexcept
{
    auto* value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_num(value)) { return false; }
    out = yyjson_get_num(value);
    return true;
}

[[nodiscard]] bool read_u64(yyjson_val* object, const char* key, uint64_t& out) noexcept
{
    auto* value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_uint(value)) { return false; }
    out = yyjson_get_uint(value);
    return true;
}

[[nodiscard]] bool read_u32(yyjson_val* object, const char* key, uint32_t& out) noexcept
{
    uint64_t value = 0;
    if (!read_u64(object, key, value) || value > UINT32_MAX) { return false; }
    out = static_cast<uint32_t>(value);
    return true;
}

[[nodiscard]] bool read_i32(yyjson_val* object, const char* key, int32_t& out) noexcept
{
    auto* value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_int(value)) { return false; }
    const auto number = yyjson_get_sint(value);
    if (number < INT32_MIN || number > INT32_MAX) { return false; }
    out = static_cast<int32_t>(number);
    return true;
}

[[nodiscard]] bool read_bool(yyjson_val* object, const char* key, bool& out) noexcept
{
    auto* value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_bool(value)) { return false; }
    out = yyjson_get_bool(value);
    return true;
}

[[nodiscard]] bool read_precision(yyjson_val* object, const char* key, ComputePrecision& out) noexcept
{
    auto* value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_str(value) || yyjson_get_str(value) == nullptr) { return false; }
    if (yyjson_equals_str(value, "fp32"))
    {
        out = ComputePrecision::fp32;
        return true;
    }
    if (yyjson_equals_str(value, "bf16"))
    {
        out = ComputePrecision::bf16;
        return true;
    }
    return false;
}

[[nodiscard]] bool read_optimizer(yyjson_val* object, const char* key, OptimizerKind& out) noexcept
{
    auto* value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_str(value) || yyjson_get_str(value) == nullptr) { return false; }
    if (yyjson_equals_str(value, "adamw"))
    {
        out = OptimizerKind::adamw;
        return true;
    }
    if (yyjson_equals_str(value, "adamw_8bit"))
    {
        out = OptimizerKind::adamw_8bit;
        return true;
    }
    if (yyjson_equals_str(value, "sgd"))
    {
        out = OptimizerKind::sgd;
        return true;
    }
    return false;
}

[[nodiscard]] bool read_scheduler(yyjson_val* object, const char* key, SchedulerKind& out) noexcept
{
    auto* value = yyjson_obj_get(object, key);
    if (value == nullptr || !yyjson_is_str(value) || yyjson_get_str(value) == nullptr) { return false; }
    if (yyjson_equals_str(value, "constant"))
    {
        out = SchedulerKind::constant;
        return true;
    }
    if (yyjson_equals_str(value, "linear"))
    {
        out = SchedulerKind::linear;
        return true;
    }
    if (yyjson_equals_str(value, "cosine_with_warmup"))
    {
        out = SchedulerKind::cosine_with_warmup;
        return true;
    }
    return false;
}

[[nodiscard]] Result<TrainingConfig> parse_failure(const char* detail)
{
    return Result<TrainingConfig>::failure(StatusCode::invalid_argument, "training configuration JSON is malformed or has an invalid field", detail);
}

[[nodiscard]] bool env_text_equal(luisa::string_view value, luisa::string_view expected) noexcept
{
    if (value.size() != expected.size()) { return false; }
    for (size_t i = 0; i < value.size(); ++i)
    {
        char c = value[i];
        if (c >= 'A' && c <= 'Z') { c = static_cast<char>(c - 'A' + 'a'); }
        if (c != expected[i]) { return false; }
    }
    return true;
}

[[nodiscard]] bool query_flag(const char* name, bool default_value) noexcept
{
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') { return default_value; }
    const luisa::string_view value{ text };
    if (env_text_equal(value, "1") || env_text_equal(value, "true") ||
        env_text_equal(value, "yes") || env_text_equal(value, "on")) { return true; }
    if (env_text_equal(value, "0") || env_text_equal(value, "false") ||
        env_text_equal(value, "no") || env_text_equal(value, "off")) { return false; }
    return default_value;
}

[[nodiscard]] luisa::string query_text(const char* name, const char* default_value)
{
    const char* text = std::getenv(name);
    return luisa::string{ text == nullptr || *text == '\0' ? default_value : text };
}

[[nodiscard]] uint32_t query_u32(const char* name) noexcept
{
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0') { return 0; }
    uint64_t    value  = 0;
    const auto* end    = text + std::char_traits<char>::length(text);
    const auto  result = std::from_chars(text, end, value);
    if (result.ec != std::errc{} || result.ptr != end || value == 0 || value > UINT32_MAX) { return 0; }
    return static_cast<uint32_t>(value);
}

} // namespace

[[nodiscard]] Status TrainingConfig::validate() const noexcept
{
    if (!valid_optimizer(optimizer_kind)) { return invalid("unknown optimizer kind", "optimizer_kind"); }
    if (!valid_scheduler(scheduler.kind)) { return invalid("unknown scheduler kind", "scheduler.kind"); }
    if (!valid_precision(precision.compute)) { return invalid("unknown compute precision", "precision.compute"); }
    if (!valid_precision(precision.master_weights)) { return invalid("unknown master-weight precision", "precision.master_weights"); }

    const float finite_values[] = {
        adamw.lr, adamw.beta1, adamw.beta2, adamw.eps, adamw.weight_decay,
        sgd.lr, sgd.momentum, sgd.weight_decay, grad_clip, label_smoothing
    };
    for (const float value : finite_values)
    {
        if (!std::isfinite(value)) { return invalid("training configuration contains a non-finite float"); }
    }
    if (!std::isfinite(scheduler.min_lr_ratio)) { return invalid("scheduler minimum-LR ratio must be finite", "scheduler.min_lr_ratio"); }
    if (adamw.lr < 0.0f) { return invalid("AdamW learning rate must be non-negative", "adamw.lr"); }
    if (sgd.lr < 0.0f) { return invalid("SGD learning rate must be non-negative", "sgd.lr"); }
    if (adamw.beta1 < 0.0f || adamw.beta1 >= 1.0f) { return invalid("AdamW beta1 must be in [0, 1)", "adamw.beta1"); }
    if (adamw.beta2 < 0.0f || adamw.beta2 >= 1.0f) { return invalid("AdamW beta2 must be in [0, 1)", "adamw.beta2"); }
    if (adamw.eps <= 0.0f) { return invalid("AdamW epsilon must be positive", "adamw.eps"); }
    if (adamw.weight_decay < 0.0f) { return invalid("AdamW weight decay must be non-negative", "adamw.weight_decay"); }
    if (sgd.weight_decay < 0.0f) { return invalid("SGD weight decay must be non-negative", "sgd.weight_decay"); }
    if (sgd.momentum < 0.0f || sgd.momentum >= 1.0f) { return invalid("SGD momentum must be in [0, 1)", "sgd.momentum"); }
    if (sgd.nesterov && sgd.momentum == 0.0f) { return invalid("Nesterov SGD requires non-zero momentum", "sgd.nesterov"); }
    if (scheduler.min_lr_ratio < 0.0 || scheduler.min_lr_ratio > 1.0)
    {
        return invalid("scheduler minimum-LR ratio must be in [0, 1]", "scheduler.min_lr_ratio");
    }
    if (scheduler.total_steps == 0 && scheduler.kind != SchedulerKind::constant)
    {
        return invalid("linear and cosine schedulers require non-zero total_steps", "scheduler.total_steps");
    }
    if (micro_batch_size == 0) { return invalid("micro_batch_size must be non-zero", "micro_batch_size"); }
    if (seq_len == 0) { return invalid("seq_len must be non-zero", "seq_len"); }
    if (accum_steps == 0) { return invalid("accum_steps must be non-zero", "accum_steps"); }
    if (label_smoothing < 0.0f || label_smoothing >= 1.0f)
    {
        return invalid("label_smoothing must be in [0, 1)", "label_smoothing");
    }
    if (precision.master_weights != ComputePrecision::fp32)
    {
        return invalid("Phase 1 master weights must be FP32", "precision.master_weights");
    }
    if (selective_checkpointing && !grad_checkpointing)
    {
        return invalid("selective activation checkpointing requires grad_checkpointing", "selective_checkpointing");
    }
    if (lora.enabled)
    {
        if (lora.rank == 0u || lora.rank > 256u)
        {
            return invalid("LoRA rank must be in [1, 256]", "lora.rank");
        }
        if (!std::isfinite(lora.alpha) || lora.alpha <= 0.0f)
        {
            return invalid("LoRA alpha must be finite and positive", "lora.alpha");
        }
        if ((lora.target_mask & kLoraTargetAll) == 0u || (lora.target_mask & ~kLoraTargetAll) != 0u)
        {
            return invalid("LoRA target mask must be a nonzero subset of attention/GDN/FFN", "lora.target_mask");
        }
    }
    return Status::success();
}

[[nodiscard]] Result<luisa::string> TrainingConfig::to_json() const
{
    if (auto status = validate(); !status.ok()) { return Result<luisa::string>::failure(std::move(status)); }
    MutJsonDoc doc{ yyjson_mut_doc_new(nullptr), &yyjson_mut_doc_free };
    if (!doc) { return Result<luisa::string>::failure(StatusCode::out_of_memory, "cannot allocate training configuration JSON document"); }
    auto* root = yyjson_mut_obj(doc.get());
    if (root == nullptr) { return Result<luisa::string>::failure(StatusCode::out_of_memory, "cannot allocate training configuration JSON root"); }
    yyjson_mut_doc_set_root(doc.get(), root);

    bool  ok               = yyjson_mut_obj_add_str(doc.get(), root, "optimizer_kind", optimizer_name(optimizer_kind).data());
    auto* adamw_object     = yyjson_mut_obj_add_obj(doc.get(), root, "adamw");
    auto* sgd_object       = yyjson_mut_obj_add_obj(doc.get(), root, "sgd");
    auto* scheduler_object = yyjson_mut_obj_add_obj(doc.get(), root, "scheduler");
    auto* precision_object = yyjson_mut_obj_add_obj(doc.get(), root, "precision");
    auto* lora_object      = yyjson_mut_obj_add_obj(doc.get(), root, "lora");
    ok                     = ok && adamw_object != nullptr && sgd_object != nullptr && scheduler_object != nullptr && precision_object != nullptr && lora_object != nullptr;
    if (!ok) { return Result<luisa::string>::failure(StatusCode::out_of_memory, "cannot allocate training configuration JSON objects"); }

    ok = yyjson_mut_obj_add_real(doc.get(), adamw_object, "lr", adamw.lr) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), adamw_object, "beta1", adamw.beta1) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), adamw_object, "beta2", adamw.beta2) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), adamw_object, "eps", adamw.eps) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), adamw_object, "weight_decay", adamw.weight_decay) && ok;
    ok = yyjson_mut_obj_add_bool(doc.get(), adamw_object, "blockwise_8bit", adamw.blockwise_8bit) && ok;

    ok = yyjson_mut_obj_add_real(doc.get(), sgd_object, "lr", sgd.lr) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), sgd_object, "momentum", sgd.momentum) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), sgd_object, "weight_decay", sgd.weight_decay) && ok;
    ok = yyjson_mut_obj_add_bool(doc.get(), sgd_object, "nesterov", sgd.nesterov) && ok;

    ok = yyjson_mut_obj_add_str(doc.get(), scheduler_object, "kind", scheduler_name(scheduler.kind).data()) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), scheduler_object, "warmup_steps", scheduler.warmup_steps) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), scheduler_object, "total_steps", scheduler.total_steps) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), scheduler_object, "min_lr_ratio", scheduler.min_lr_ratio) && ok;

    ok = yyjson_mut_obj_add_str(doc.get(), precision_object, "compute", precision_name(precision.compute).data()) && ok;
    ok = yyjson_mut_obj_add_str(doc.get(), precision_object, "master_weights", precision_name(precision.master_weights).data()) && ok;

    ok = yyjson_mut_obj_add_bool(doc.get(), lora_object, "enabled", lora.enabled) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), lora_object, "rank", lora.rank) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), lora_object, "alpha", lora.alpha) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), lora_object, "target_mask", lora.target_mask) && ok;

    ok = yyjson_mut_obj_add_uint(doc.get(), root, "max_steps", max_steps) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), root, "micro_batch_size", micro_batch_size) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), root, "seq_len", seq_len) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), root, "accum_steps", accum_steps) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), root, "grad_clip", grad_clip) && ok;
    ok = yyjson_mut_obj_add_real(doc.get(), root, "label_smoothing", label_smoothing) && ok;
    ok = yyjson_mut_obj_add_sint(doc.get(), root, "ignore_index", ignore_index) && ok;
    ok = yyjson_mut_obj_add_bool(doc.get(), root, "grad_checkpointing", grad_checkpointing) && ok;
    ok = yyjson_mut_obj_add_bool(doc.get(), root, "selective_checkpointing", selective_checkpointing) && ok;
    ok = yyjson_mut_obj_add_bool(doc.get(), root, "pack_sequences", pack_sequences) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), root, "seed", seed) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), root, "log_interval", log_interval) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), root, "save_interval", save_interval) && ok;
    ok = yyjson_mut_obj_add_uint(doc.get(), root, "flush_layers", flush_layers) && ok;
    ok = yyjson_mut_obj_add_strncpy(doc.get(), root, "checkpoint_dir", checkpoint_dir.data(), checkpoint_dir.size()) && ok;
    if (!ok) { return Result<luisa::string>::failure(StatusCode::out_of_memory, "cannot append training configuration JSON fields"); }

    size_t     length = 0;
    WriterText text{ yyjson_mut_write(doc.get(), YYJSON_WRITE_PRETTY, &length) };
    if (!text) { return Result<luisa::string>::failure(StatusCode::out_of_memory, "cannot serialize training configuration JSON"); }
    return Result<luisa::string>::success(luisa::string{ text.get(), length });
}

[[nodiscard]] Result<TrainingConfig> TrainingConfig::from_json(luisa::string_view json)
{
    JsonDoc doc{ yyjson_read(json.data(), json.size(), YYJSON_READ_NOFLAG), &yyjson_doc_free };
    if (!doc) { return Result<TrainingConfig>::failure(StatusCode::invalid_argument, "malformed training configuration JSON"); }
    auto* root = yyjson_doc_get_root(doc.get());
    if (root == nullptr || !yyjson_is_obj(root)) { return parse_failure("root"); }
    auto* adamw_object     = yyjson_obj_get(root, "adamw");
    auto* sgd_object       = yyjson_obj_get(root, "sgd");
    auto* scheduler_object = yyjson_obj_get(root, "scheduler");
    auto* precision_object = yyjson_obj_get(root, "precision");
    if (adamw_object == nullptr || !yyjson_is_obj(adamw_object)) { return parse_failure("adamw"); }
    if (sgd_object == nullptr || !yyjson_is_obj(sgd_object)) { return parse_failure("sgd"); }
    if (scheduler_object == nullptr || !yyjson_is_obj(scheduler_object)) { return parse_failure("scheduler"); }
    if (precision_object == nullptr || !yyjson_is_obj(precision_object)) { return parse_failure("precision"); }

    TrainingConfig cfg;
    if (!read_optimizer(root, "optimizer_kind", cfg.optimizer_kind)) { return parse_failure("optimizer_kind"); }
    if (!read_number(adamw_object, "lr", cfg.adamw.lr) ||
        !read_number(adamw_object, "beta1", cfg.adamw.beta1) ||
        !read_number(adamw_object, "beta2", cfg.adamw.beta2) ||
        !read_number(adamw_object, "eps", cfg.adamw.eps) ||
        !read_number(adamw_object, "weight_decay", cfg.adamw.weight_decay) ||
        !read_bool(adamw_object, "blockwise_8bit", cfg.adamw.blockwise_8bit)) { return parse_failure("adamw"); }
    if (!read_number(sgd_object, "lr", cfg.sgd.lr) ||
        !read_number(sgd_object, "momentum", cfg.sgd.momentum) ||
        !read_number(sgd_object, "weight_decay", cfg.sgd.weight_decay) ||
        !read_bool(sgd_object, "nesterov", cfg.sgd.nesterov)) { return parse_failure("sgd"); }
    if (!read_scheduler(scheduler_object, "kind", cfg.scheduler.kind) ||
        !read_u64(scheduler_object, "warmup_steps", cfg.scheduler.warmup_steps) ||
        !read_u64(scheduler_object, "total_steps", cfg.scheduler.total_steps) ||
        !read_number(scheduler_object, "min_lr_ratio", cfg.scheduler.min_lr_ratio)) { return parse_failure("scheduler"); }
    if (!read_precision(precision_object, "compute", cfg.precision.compute) ||
        !read_precision(precision_object, "master_weights", cfg.precision.master_weights)) { return parse_failure("precision"); }
    if (!read_u64(root, "max_steps", cfg.max_steps) ||
        !read_u32(root, "micro_batch_size", cfg.micro_batch_size) ||
        !read_u32(root, "seq_len", cfg.seq_len) ||
        !read_u32(root, "accum_steps", cfg.accum_steps) ||
        !read_number(root, "grad_clip", cfg.grad_clip) ||
        !read_number(root, "label_smoothing", cfg.label_smoothing) ||
        !read_i32(root, "ignore_index", cfg.ignore_index) ||
        !read_bool(root, "grad_checkpointing", cfg.grad_checkpointing) ||
        !read_bool(root, "pack_sequences", cfg.pack_sequences) ||
        !read_u64(root, "seed", cfg.seed) ||
        !read_u32(root, "log_interval", cfg.log_interval) ||
        !read_u32(root, "save_interval", cfg.save_interval) ||
        !read_u32(root, "flush_layers", cfg.flush_layers)) { return parse_failure("training"); }
    auto* checkpoint = yyjson_obj_get(root, "checkpoint_dir");
    if (checkpoint == nullptr || !yyjson_is_str(checkpoint) || yyjson_get_str(checkpoint) == nullptr) { return parse_failure("checkpoint_dir"); }
    cfg.checkpoint_dir.assign(yyjson_get_str(checkpoint), yyjson_get_len(checkpoint));
    // P6 keys are optional so every pre-P6 fixture remains source-compatible.
    // When present, however, both the object and every field are strict.
    if (auto* selective = yyjson_obj_get(root, "selective_checkpointing"); selective != nullptr)
    {
        if (!yyjson_is_bool(selective)) { return parse_failure("selective_checkpointing"); }
        cfg.selective_checkpointing = yyjson_get_bool(selective);
    }
    if (auto* lora_object = yyjson_obj_get(root, "lora"); lora_object != nullptr)
    {
        if (!yyjson_is_obj(lora_object) ||
            !read_bool(lora_object, "enabled", cfg.lora.enabled) ||
            !read_u32(lora_object, "rank", cfg.lora.rank) ||
            !read_number(lora_object, "alpha", cfg.lora.alpha) ||
            !read_u32(lora_object, "target_mask", cfg.lora.target_mask))
        {
            return parse_failure("lora");
        }
    }
    if (auto status = cfg.validate(); !status.ok()) { return Result<TrainingConfig>::failure(std::move(status)); }
    return Result<TrainingConfig>::success(std::move(cfg));
}

[[nodiscard]] TrainingRuntimeSwitches query_runtime_switches() noexcept
{
    TrainingRuntimeSwitches result;
    result.disable               = query_flag("QWEN_TRAIN_DISABLE", false);
    result.precision             = query_text("QWEN_TRAIN_PRECISION", "bf16");
    result.attn_bwd = query_text("QWEN_TRAIN_ATTN_BWD", "flash");
    result.gdn_bwd               = query_text("QWEN_TRAIN_GDN_BWD", "chunk_wy");
    result.gemm_bwd              = query_text("QWEN_TRAIN_GEMM_BWD", "native");
    result.deterministic         = query_flag("QWEN_TRAIN_DETERMINISTIC", true);
    result.packed_attn           = query_flag("QWEN_TRAIN_PACKED_ATTN", true);
    result.fused_opt             = query_flag("QWEN_TRAIN_FUSED_OPT", true);
    result.graph_capture         = query_flag("QWEN_TRAIN_GRAPH", true);
    result.seq_len_override      = query_u32("QWEN_TRAIN_SEQ_LEN");
    result.flush_layers_override = query_u32("QWEN_TRAIN_FLUSH_LAYERS");
    return result;
}

[[nodiscard]] Status check_training_enabled() noexcept
{
    if (query_flag("QWEN_TRAIN_DISABLE", false))
    {
        return Status::error(StatusCode::unsupported, "Qwen training is disabled by QWEN_TRAIN_DISABLE=1", "QWEN_TRAIN_DISABLE");
    }
    return Status::success();
}

} // namespace luisa::qwen::train
