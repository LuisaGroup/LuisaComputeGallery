// Qwen M4 end-to-end training, atomic checkpoint and stability tests.
// Covers 64-sample FP32/BF16 overfit, bit-exact FP32/BF16+8-bit resume with
// asynchronous data prefetch, fail-closed corruption, QWEN_TRAIN_DISABLE, a
// 100-step VRAM plateau and ten repeated Trainer create/destroy cycles.
#include "qwen_device_test_utils.h"

#include "inference/common/kernels/dsl_ops.h"
#include "train/checkpoint.h"
#include "train/dataset.h"
#include "train/trainer.h"

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

using namespace luisa;
using namespace luisa::compute;
using namespace qwen_test;
using namespace luisa::qwen;
using namespace luisa::qwen::train;

namespace {

struct Fixture {
    Qwen35Geometry geometry{};
    TrainingConfig config{};
    QwenDeviceWeights weights;
};

struct TensorState {
    luisa::string name;
    luisa::vector<float> master;
    luisa::vector<float> compute_f32;
    luisa::vector<uint32_t> compute_packed;
    luisa::vector<float> m1;
    luisa::vector<float> m2;
    luisa::vector<uint32_t> m1_u8;
    luisa::vector<uint32_t> m2_u8;
    luisa::vector<float> m1_scales;
    luisa::vector<float> m2_scales;
};
using StateSnapshot = luisa::vector<TensorState>;

bool status_check(const Status &status, const char *name) {
    if (status.ok()) { return true; }
    check(false, name, status.message + (status.detail.empty() ? "" : " : " + status.detail));
    return false;
}

template<typename T>
luisa::vector<T> download_view(Stream &stream, BufferView<T> view) {
    luisa::vector<T> out(view.size());
    if (!out.empty()) { stream << view.copy_to(luisa::span<T>{out}) << synchronize(); }
    return out;
}

template<typename T>
void append_values(luisa::vector<T> &destination, const luisa::vector<T> &source) {
    destination.insert(destination.end(), source.begin(), source.end());
}

Qwen35Geometry mini_geometry() {
    Qwen35Geometry g;
    g.hidden = 64u;
    g.layers = 2u;
    g.ffn = 128u;
    g.vocab = 128u;
    g.q_heads = 4u;
    g.kv_heads = 2u;
    g.head_dim = 16u;
    g.rope_dims = 8u;
    g.gdn_qk_heads = 2u;
    g.gdn_v_heads = 4u;
    g.gdn_head_dim = 16u;
    g.conv_kernel = 4u;
    g.full_attention_interval = 2u;
    g.q_proj_n = 2u * g.q_heads * g.head_dim;
    g.kv_proj_n = g.kv_heads * g.head_dim;
    g.o_proj_k = g.q_heads * g.head_dim;
    g.gdn_qkv_n = (2u * g.gdn_qk_heads + g.gdn_v_heads) * g.gdn_head_dim;
    g.gdn_z_n = g.gdn_v_heads * g.gdn_head_dim;
    g.gdn_gate_n = g.gdn_v_heads;
    g.gdn_out_k = g.gdn_v_heads * g.gdn_head_dim;
    g.context_length = 1024u;
    return g;
}

TrainingConfig base_config(uint32_t seq_len, ComputePrecision precision) {
    TrainingConfig cfg;
    cfg.precision.compute = precision;
    cfg.optimizer_kind = OptimizerKind::adamw;
    cfg.micro_batch_size = 1u;
    cfg.seq_len = seq_len;
    cfg.accum_steps = 1u;
    cfg.grad_checkpointing = true;
    cfg.flush_layers = 1u;
    cfg.grad_clip = 1.0f;
    cfg.adamw.lr = 1e-3f;
    cfg.adamw.weight_decay = 0.0f;
    cfg.scheduler.kind = SchedulerKind::constant;
    cfg.scheduler.warmup_steps = 0u;
    cfg.scheduler.total_steps = 1000u;
    cfg.scheduler.min_lr_ratio = 1.0;
    cfg.pack_sequences = false;
    cfg.log_interval = 0u;
    cfg.save_interval = 0u;
    cfg.seed = 1337u;
    return cfg;
}

bool make_fixture(Device &device, Stream &stream, const TrainingConfig &cfg,
                  Fixture &fixture, uint64_t seed = 0x123456789abcdefull) {
    Rng rng;
    rng.s = seed;
    const auto geometry = mini_geometry();
    auto inventory = build_parameter_inventory(geometry);
    if (!status_check(inventory.status, "build E2E mini-Qwen inventory") || !inventory.ok()) { return false; }
    luisa::vector<QwenDeviceTensor> tensors;
    fixture.geometry = geometry;
    fixture.config = cfg;
    for (const auto &entry : *inventory.value) {
        luisa::vector<float> values(static_cast<size_t>(entry.element_count));
        const auto input_dim = entry.dims.empty() ? 1u : entry.dims.front();
        const float bound = entry.dims.size() == 2u
                                ? std::max(0.025f, 0.35f / std::sqrt(static_cast<float>(input_dim)))
                                : 0.08f;
        rng.fill(values, -bound, bound);
        if (!qwen_role_apply_weight_decay(entry.role) && entry.role != QwenTensorRole::gdn_a &&
            entry.role != QwenTensorRole::gdn_dt_bias && entry.role != QwenTensorRole::gdn_conv1d) {
            for (auto &v : values) { v = 1.0f + 0.1f * v; }
        }
        if (entry.role == QwenTensorRole::gdn_a) {
            for (auto &v : values) { v = -std::exp(-1.0f + v); }
        }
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
            if (!status_check(luisa::qwen::dsl::host_pack_matrix(
                                  luisa::qwen::dsl::QwenWeightFormat::bf16, values,
                                  entry.dims[0], entry.dims[1], 0u, words, scales),
                              "pack E2E BF16 tensor")) { return false; }
            tensor.packed = upload(device, stream, words);
        } else {
            tensor.storage = WeightStorage::f32_dense;
            tensor.f32 = upload(device, stream, values);
        }
        tensors.emplace_back(std::move(tensor));
    }
    fixture.weights = QwenDeviceWeights::from_device_tensors(std::move(tensors));
    return true;
}

Result<Dataset> make_dataset(uint32_t seq_len, uint64_t seed = 0x51f15eed1234abcdull) {
    Rng rng;
    rng.s = seed;
    luisa::vector<TokenizedDocument> documents;
    documents.reserve(64u);
    for (uint32_t d = 0u; d < 64u; ++d) {
        TokenizedDocument document;
        document.tokens.resize(seq_len + 1u);
        // Fixed synthetic arithmetic sequences. Every document has a random
        // starting token and a deterministic successor relation, so the 200-step
        // gate measures optimization/memorization rather than the irreducible
        // entropy of thousands of unrelated random input/target pairs.
        const uint32_t first = (rng.next() + d * 17u) % 128u;
        for (uint32_t i = 0u; i <= seq_len; ++i) {
            document.tokens[i] = (first + i) % 128u;
        }
        documents.emplace_back(std::move(document));
    }
    return Dataset::from_documents(std::move(documents));
}

DataLoaderConfig loader_config(const TrainingConfig &cfg, uint32_t batch_size,
                               bool shuffle, uint32_t prefetch = 2u) {
    DataLoaderConfig loader;
    loader.batch_size = batch_size;
    loader.seq_len = cfg.seq_len;
    loader.ignore_index = cfg.ignore_index;
    loader.pad_token_id = 0;
    loader.pack_sequences = false;
    loader.drop_last = true;
    loader.shuffle = shuffle;
    loader.seed = cfg.seed;
    loader.prefetch_depth = prefetch;
    return loader;
}

TokenBatch random_batch(uint32_t batch_size, uint32_t seq_len, uint64_t seed = 0xabcdef12345ull) {
    Rng rng;
    rng.s = seed;
    TokenBatch batch;
    batch.batch_size = batch_size;
    batch.seq_len = seq_len;
    const size_t count = static_cast<size_t>(batch_size) * seq_len;
    batch.input_ids.resize(count);
    batch.labels.resize(count);
    batch.position_ids.resize(count);
    batch.doc_ids.assign(count, 0);
    for (uint32_t b = 0u; b < batch_size; ++b) {
        for (uint32_t s = 0u; s < seq_len; ++s) {
            const size_t i = static_cast<size_t>(b) * seq_len + s;
            batch.input_ids[i] = static_cast<int32_t>(rng.next() % 128u);
            batch.labels[i] = static_cast<int32_t>(rng.next() % 128u);
            batch.position_ids[i] = static_cast<int32_t>(s);
        }
    }
    batch.cu_seqlens = {0, static_cast<int32_t>(seq_len)};
    return batch;
}

StateSnapshot snapshot(Stream &stream, ParameterRegistry &registry) {
    StateSnapshot result;
    for (auto &entry : registry.entries()) {
        TensorState state;
        state.name = entry.name;
        const auto append_entry = [&](auto &source) {
            append_values(state.master, download_view(stream, source.master_f32));
            append_values(state.m1, download_view(stream, source.opt_m1));
            append_values(state.m2, download_view(stream, source.opt_m2));
            append_values(state.m1_u8, download_view(stream, source.opt_m1_u8));
            append_values(state.m2_u8, download_view(stream, source.opt_m2_u8));
            append_values(state.m1_scales, download_view(stream, source.opt_m1_scales));
            append_values(state.m2_scales, download_view(stream, source.opt_m2_scales));
        };
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) { append_entry(shard); }
        } else {
            append_entry(entry);
        }
        if (entry.compute_w.storage == WeightStorage::f32_dense) {
            state.compute_f32 = download_view(stream, entry.compute_w.f32);
        } else {
            state.compute_packed = download_view(stream, entry.compute_w.packed);
        }
        result.emplace_back(std::move(state));
    }
    return result;
}

template<typename T>
bool same_bytes(const luisa::vector<T> &a, const luisa::vector<T> &b) noexcept {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

bool compare_snapshots(const StateSnapshot &a, const StateSnapshot &b,
                       const char *name, luisa::string &detail) {
    bool ok = a.size() == b.size();
    if (!ok) { detail = "snapshot entry count mismatch"; }
    for (size_t i = 0u; ok && i < a.size(); ++i) {
        const auto &x = a[i];
        const auto &y = b[i];
        const bool tensor_ok = x.name == y.name &&
                               same_bytes(x.master, y.master) &&
                               same_bytes(x.compute_f32, y.compute_f32) &&
                               same_bytes(x.compute_packed, y.compute_packed) &&
                               same_bytes(x.m1, y.m1) && same_bytes(x.m2, y.m2) &&
                               same_bytes(x.m1_u8, y.m1_u8) && same_bytes(x.m2_u8, y.m2_u8) &&
                               same_bytes(x.m1_scales, y.m1_scales) &&
                               same_bytes(x.m2_scales, y.m2_scales);
        if (!tensor_ok) {
            ok = false;
            detail = "first differing tensor: " + x.name;
        }
    }
    check(ok, name, detail);
    return ok;
}

bool finite_snapshot(const StateSnapshot &states) {
    for (const auto &state : states) {
        const auto finite = [](const luisa::vector<float> &values) {
            for (const auto value : values) { if (!std::isfinite(value)) { return false; } }
            return true;
        };
        if (!finite(state.master) || !finite(state.compute_f32) || !finite(state.m1) ||
            !finite(state.m2) || !finite(state.m1_scales) || !finite(state.m2_scales)) { return false; }
        for (const auto word : state.compute_packed) {
            if (!std::isfinite(bf16_to_f32(static_cast<uint16_t>(word & 0xffffu))) ||
                !std::isfinite(bf16_to_f32(static_cast<uint16_t>(word >> 16u)))) { return false; }
        }
    }
    return true;
}

bool test_overfit(Device &device, Stream &stream, ComputePrecision precision,
                  const char *name) {
    auto cfg = base_config(32u, precision);
    cfg.micro_batch_size = 8u;
    cfg.max_steps = 200u;
    cfg.scheduler.total_steps = 200u;
    cfg.scheduler.kind = SchedulerKind::constant;
    cfg.scheduler.warmup_steps = 5u;
    cfg.scheduler.min_lr_ratio = 1.0;
    cfg.adamw.lr = 3e-3f;
    cfg.grad_checkpointing = false;
    Fixture fixture;
    if (!make_fixture(device, stream, cfg, fixture, 0x123456789abcdefull)) { return false; }
    auto created = Trainer::create(device, stream, fixture.geometry, fixture.weights, cfg);
    if (!status_check(created.status, "create overfit Trainer") || !created.ok()) { return false; }
    auto &trainer = **created.value;
    auto dataset = make_dataset(32u);
    if (!status_check(dataset.status, "create 64-sample overfit dataset") || !dataset.ok()) { return false; }

    float initial_loss = std::numeric_limits<float>::quiet_NaN();
    {
        DataLoader initial_loader{*dataset.value, loader_config(cfg, 8u, false)};
        TokenBatch batch;
        bool has_batch = false;
        if (!status_check(initial_loader.start_epoch(0u), "start initial-loss epoch") ||
            !status_check(initial_loader.next(batch, &has_batch), "read initial-loss batch") ||
            !has_batch || !status_check(trainer.forward_only(batch, &initial_loss), "compute initial overfit loss")) { return false; }
    }
    const float expected = std::log(128.0f);
    check(std::isfinite(initial_loss) && initial_loss >= expected - 1.5f && initial_loss <= expected + 1.5f,
          precision == ComputePrecision::fp32 ? "FP32 initial loss near ln(vocab)" : "BF16 initial loss near ln(vocab)");

    DataLoader loader{*dataset.value, loader_config(cfg, 8u, false)};
    luisa::vector<TrainProgress> history;
    history.reserve(200u);
    const auto fit_status = trainer.fit(loader, 100u, [&](const TrainProgress &progress) {
        history.emplace_back(progress);
        if (progress.step == 1u || progress.step % 25u == 0u) {
            std::printf("  %s step=%llu loss=%.8g grad=%.8g\n", name,
                        static_cast<unsigned long long>(progress.step), progress.loss, progress.grad_norm);
        }
    });
    if (!status_check(fit_status, name) || history.size() != 200u) {
        check(false, "overfit completed exactly 200 optimizer steps");
        return false;
    }
    bool finite = std::isfinite(initial_loss);
    for (const auto &progress : history) {
        finite = finite && std::isfinite(progress.loss) && std::isfinite(progress.grad_norm);
    }
    float first_mean = 0.0f, last_mean = 0.0f;
    for (size_t i = 0u; i < 10u; ++i) {
        first_mean += history[i].loss;
        last_mean += history[history.size() - 10u + i].loss;
    }
    first_mean /= 10.0f;
    last_mean /= 10.0f;
    const float final_loss = history.back().loss;
    check(finite, precision == ComputePrecision::fp32 ? "FP32 overfit has zero NaN/Inf" : "BF16 overfit has zero NaN/Inf");
    check(final_loss < 0.05f,
          precision == ComputePrecision::fp32 ? "FP32 64-sample final loss < 0.05" : "BF16 64-sample final loss < 0.05",
          luisa::string{"final="} + std::to_string(final_loss).c_str());
    check(last_mean < first_mean * 0.1f,
          precision == ComputePrecision::fp32 ? "FP32 overfit has a clear decreasing trend" : "BF16 overfit has a clear decreasing trend");
    check(finite_snapshot(snapshot(stream, trainer.parameters())),
          precision == ComputePrecision::fp32 ? "FP32 final weights are finite" : "BF16 final weights are finite");
    return final_loss < 0.05f && finite;
}

Status run_steps(Trainer &trainer, DataLoader &loader, uint32_t steps,
                 bool start_epoch, TrainProgress &last) {
    if (start_epoch) {
        if (auto status = loader.start_epoch(0u); !status.ok()) { return status; }
    }
    for (uint32_t i = 0u; i < steps; ++i) {
        TokenBatch batch;
        bool has_batch = false;
        if (auto status = loader.next(batch, &has_batch); !status.ok()) { return status; }
        if (!has_batch) { return Status::error(StatusCode::invalid_argument, "resume dataset ended before requested steps"); }
        if (auto status = trainer.train_step(batch, &last); !status.ok()) { return status; }
    }
    return Status::success();
}

TrainingConfig resume_config(ComputePrecision precision, OptimizerKind optimizer,
                             uint32_t seq_len, uint32_t max_steps) {
    auto cfg = base_config(seq_len, precision);
    cfg.optimizer_kind = optimizer;
    cfg.micro_batch_size = 2u;
    cfg.max_steps = max_steps;
    cfg.scheduler.total_steps = max_steps;
    cfg.adamw.lr = 1e-3f;
    return cfg;
}

bool test_resume(Device &device, Stream &stream, const luisa::filesystem::path &root,
                 ComputePrecision precision, OptimizerKind optimizer,
                 uint32_t total_steps, uint32_t split_steps, const char *name) {
    const auto cfg = resume_config(precision, optimizer, 8u, total_steps);
    auto dataset = make_dataset(8u, 0x7777777777777777ull);
    if (!status_check(dataset.status, "create resume dataset") || !dataset.ok()) { return false; }
    TrainProgress reference_progress{};
    StateSnapshot reference;
    {
        Fixture fixture;
        if (!make_fixture(device, stream, cfg, fixture, 0x9988776655443322ull)) { return false; }
        auto trainer = Trainer::create(device, stream, fixture.geometry, fixture.weights, cfg);
        if (!status_check(trainer.status, "create uninterrupted resume Trainer") || !trainer.ok()) { return false; }
        DataLoader loader{*dataset.value, loader_config(cfg, 2u, true, 2u)};
        if (!status_check(run_steps(**trainer.value, loader, total_steps, true, reference_progress),
                          "run uninterrupted reference steps")) { return false; }
        reference = snapshot(stream, (*trainer.value)->parameters());
    }

    Fixture resumed_fixture;
    if (!make_fixture(device, stream, cfg, resumed_fixture, 0x9988776655443322ull)) { return false; }
    const auto checkpoint_dir = root / (precision == ComputePrecision::fp32 ? "resume-fp32" : "resume-bf16-8bit");
    TrainProgress split_progress{};
    {
        auto trainer = Trainer::create(device, stream, resumed_fixture.geometry, resumed_fixture.weights, cfg);
        if (!status_check(trainer.status, "create pre-checkpoint Trainer") || !trainer.ok()) { return false; }
        DataLoader loader{*dataset.value, loader_config(cfg, 2u, true, 2u)};
        if (!status_check(run_steps(**trainer.value, loader, split_steps, true, split_progress),
                          "run pre-checkpoint steps")) { return false; }
        const auto cursor = loader.cursor();
        if (!status_check((*trainer.value)->save_checkpoint(checkpoint_dir, &cursor, split_progress.loss),
                          "save atomic resume checkpoint")) { return false; }
        // Both the asynchronous loader and Trainer leave scope here. The next
        // scope constructs fresh objects and has no hidden producer/optimizer state.
    }

    TrainProgress resumed_progress{};
    StateSnapshot resumed;
    {
        auto trainer = Trainer::create(device, stream, resumed_fixture.geometry, resumed_fixture.weights, cfg);
        if (!status_check(trainer.status, "create fresh post-checkpoint Trainer") || !trainer.ok()) { return false; }
        DataLoader loader{*dataset.value, loader_config(cfg, 2u, true, 2u)};
        DatasetCursor restored_cursor{};
        float restored_loss = 0.0f;
        if (!status_check((*trainer.value)->load_checkpoint(checkpoint_dir, &restored_cursor, &restored_loss),
                          "load resume checkpoint into fresh Trainer")) { return false; }
        check((*trainer.value)->global_step() == split_steps &&
                  std::memcmp(&restored_loss, &split_progress.loss, sizeof(float)) == 0,
              "checkpoint restores exact step and last_loss");
        if (!status_check(loader.seek(restored_cursor), "seek fresh asynchronous loader to restored cursor") ||
            !status_check(run_steps(**trainer.value, loader, total_steps - split_steps, false, resumed_progress),
                          "run post-resume steps")) { return false; }
        resumed = snapshot(stream, (*trainer.value)->parameters());
    }
    luisa::string detail;
    bool ok = compare_snapshots(reference, resumed, name, detail);
    check(std::memcmp(&reference_progress.loss, &resumed_progress.loss, sizeof(float)) == 0,
          "resume final loss is bit-exact");
    check(std::memcmp(&reference_progress.grad_norm, &resumed_progress.grad_norm, sizeof(float)) == 0,
          "resume final grad_norm is bit-exact");
    check(reference_progress.step == resumed_progress.step && resumed_progress.step == total_steps,
          "resume final step is exact");
    return ok;
}

[[nodiscard]] std::FILE *open_rw(const luisa::filesystem::path &path) {
#ifdef _WIN32
    return ::_wfopen(path.c_str(), L"r+b");
#else
    return std::fopen(path.c_str(), "r+b");
#endif
}

bool flip_byte(const luisa::filesystem::path &path) {
    std::error_code ec;
    const auto size = luisa::filesystem::file_size(path, ec);
    if (ec || size < 2u) { return false; }
    std::FILE *file = open_rw(path);
    if (file == nullptr) { return false; }
    const auto offset = static_cast<int64_t>(size / 2u);
#ifdef _WIN32
    bool ok = ::_fseeki64(file, offset, SEEK_SET) == 0;
#else
    bool ok = ::fseeko(file, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
    int value = ok ? std::fgetc(file) : EOF;
    if (value == EOF) { ok = false; }
#ifdef _WIN32
    ok = ok && ::_fseeki64(file, offset, SEEK_SET) == 0;
#else
    ok = ok && ::fseeko(file, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
    if (ok) { ok = std::fputc(value ^ 1, file) != EOF && std::fflush(file) == 0; }
    if (std::fclose(file) != 0) { ok = false; }
    return ok;
}

bool copy_tree(const luisa::filesystem::path &source, const luisa::filesystem::path &destination) {
    std::error_code ec;
    luisa::filesystem::remove_all(destination, ec);
    if (ec) { return false; }
    luisa::filesystem::copy(source, destination, luisa::filesystem::copy_options::recursive, ec);
    return !ec;
}

bool test_corrupt_and_disable(Device &device, Stream &stream,
                              const luisa::filesystem::path &root) {
    auto cfg = resume_config(ComputePrecision::fp32, OptimizerKind::adamw, 8u, 2u);
    Fixture fixture;
    if (!make_fixture(device, stream, cfg, fixture, 0x66778899aabbccddull)) { return false; }
    auto trainer = Trainer::create(device, stream, fixture.geometry, fixture.weights, cfg);
    if (!status_check(trainer.status, "create corruption-test Trainer") || !trainer.ok()) { return false; }
    auto batch = random_batch(2u, 8u);
    TrainProgress progress{};
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (!status_check((*trainer.value)->train_step(batch, &progress), "train corruption-test steps")) { return false; }
    }
    const auto valid = root / "valid";
    DatasetCursor cursor{};
    cursor.epoch = 3u;
    cursor.batch_index = 2u;
    if (!status_check((*trainer.value)->save_checkpoint(valid, &cursor, progress.loss),
                      "save valid checkpoint for corruption tests")) { return false; }
    const auto before = snapshot(stream, (*trainer.value)->parameters());
    const auto corrupt_optim = root / "corrupt-optim";
    const auto corrupt_model = root / "corrupt-model";
    check(copy_tree(valid, corrupt_optim), "copy valid checkpoint for optimizer corruption");
    check(copy_tree(valid, corrupt_model), "copy valid checkpoint for model corruption");
    check(flip_byte(corrupt_optim / "optim-00001-of-00001.bin"), "flip one optimizer shard byte");
    check(flip_byte(corrupt_model / "model-00001-of-00001.safetensors"), "flip one model shard byte");

    const auto optim_status = (*trainer.value)->load_checkpoint(corrupt_optim);
    check(!optim_status.ok(), "corrupt optimizer shard is rejected fail-closed", optim_status.message);
    auto after = snapshot(stream, (*trainer.value)->parameters());
    luisa::string detail;
    compare_snapshots(before, after, "optimizer corruption leaves every live device state byte unchanged", detail);
    const auto model_status = (*trainer.value)->load_checkpoint(corrupt_model);
    check(!model_status.ok(), "corrupt model shard is rejected fail-closed", model_status.message);
    after = snapshot(stream, (*trainer.value)->parameters());
    compare_snapshots(before, after, "model corruption leaves every live device state byte unchanged", detail);

    const char *old = std::getenv("QWEN_TRAIN_DISABLE");
    luisa::string saved = old == nullptr ? "" : old;
#ifdef _WIN32
    _putenv("QWEN_TRAIN_DISABLE=1");
#else
    setenv("QWEN_TRAIN_DISABLE", "1", 1);
#endif
    auto refused = Trainer::create(device, stream, fixture.geometry, fixture.weights, cfg);
#ifdef _WIN32
    if (old == nullptr) { _putenv("QWEN_TRAIN_DISABLE="); }
    else { _putenv((luisa::string{"QWEN_TRAIN_DISABLE="} + saved).c_str()); }
#else
    if (old == nullptr) { unsetenv("QWEN_TRAIN_DISABLE"); }
    else { setenv("QWEN_TRAIN_DISABLE", saved.c_str(), 1); }
#endif
    check(!refused.ok() && refused.status.code == StatusCode::unsupported,
          "QWEN_TRAIN_DISABLE=1 refuses Trainer::create with unsupported");
    return true;
}

bool soak_sustained(Device &device, Stream &stream) {
    auto cfg = base_config(512u, ComputePrecision::fp32);
    cfg.max_steps = 100u;
    cfg.scheduler.total_steps = 100u;
    cfg.grad_checkpointing = true;
    cfg.flush_layers = 1u;
    cfg.adamw.lr = 1e-4f;
    Fixture fixture;
    if (!make_fixture(device, stream, cfg, fixture, 0x1020304050607080ull)) { return false; }
    auto trainer = Trainer::create(device, stream, fixture.geometry, fixture.weights, cfg);
    if (!status_check(trainer.status, "create sustained-soak Trainer") || !trainer.ok()) { return false; }
    auto batch = random_batch(1u, 512u, 0x2233445566778899ull);
    uint64_t plateau = 0u;
    bool finite = true;
    bool flat = true;
    for (uint32_t i = 0u; i < 100u; ++i) {
        TrainProgress progress{};
        if (!status_check((*trainer.value)->train_step(batch, &progress), "100-step sustained train_step")) { return false; }
        finite = finite && std::isfinite(progress.loss) && std::isfinite(progress.grad_norm) &&
                 finite_snapshot(snapshot(stream, (*trainer.value)->parameters()));
        if (progress.step == 2u) { plateau = progress.vram_bytes; }
        if (progress.step >= 3u && progress.vram_bytes != plateau) { flat = false; }
        if (progress.step % 10u == 0u) {
            std::printf("  soak step=%llu loss=%.8g grad=%.8g vram=%llu\n",
                        static_cast<unsigned long long>(progress.step), progress.loss,
                        progress.grad_norm, static_cast<unsigned long long>(progress.vram_bytes));
        }
    }
    check(finite, "100-step sustained run has zero NaN/Inf in loss, grad_norm and weights");
    check(flat && plateau != 0u, "100-step sustained VRAM plateau has exactly zero byte drift after step 2");
    return finite && flat;
}

bool soak_cycles(Device &device, Stream &stream) {
    auto cfg = base_config(16u, ComputePrecision::fp32);
    cfg.max_steps = 2u;
    cfg.scheduler.total_steps = 2u;
    cfg.adamw.lr = 1e-4f;
    auto batch = random_batch(1u, 16u, 0x1357924680abcdefull);
    uint64_t expected_vram = 0u;
    bool finite = true;
    bool identical = true;
    for (uint32_t iteration = 0u; iteration < 10u; ++iteration) {
        Fixture fixture;
        if (!make_fixture(device, stream, cfg, fixture, 0x1020304050607080ull + iteration)) { return false; }
        {
            auto trainer = Trainer::create(device, stream, fixture.geometry, fixture.weights, cfg);
            if (!status_check(trainer.status, "create repeated-lifetime Trainer") || !trainer.ok()) { return false; }
            TrainProgress progress{};
            for (uint32_t step = 0u; step < 2u; ++step) {
                if (!status_check((*trainer.value)->train_step(batch, &progress), "repeated-lifetime train_step")) { return false; }
                finite = finite && std::isfinite(progress.loss) && std::isfinite(progress.grad_norm);
            }
            finite = finite && finite_snapshot(snapshot(stream, (*trainer.value)->parameters()));
            if (iteration == 0u) { expected_vram = progress.vram_bytes; }
            else if (progress.vram_bytes != expected_vram) { identical = false; }
            // trainer is destroyed here, before the next iteration's fixture and
            // Trainer are constructed, while Device and Stream remain alive.
        }
    }
    check(finite, "10x Trainer create/destroy cycles have zero errors and NaN/Inf");
    check(identical && expected_vram != 0u, "10x Trainer create/destroy cycles report identical VRAM bytes");
    return finite && identical;
}

luisa::filesystem::path test_root(const char *backend) {
    std::error_code ec;
    auto root = luisa::filesystem::temp_directory_path(ec);
#ifdef _WIN32
    const auto pid = static_cast<unsigned long>(::_getpid());
#else
    const auto pid = static_cast<unsigned long>(::getpid());
#endif
    char name[128];
    std::snprintf(name, sizeof(name), "qwen_train_e2e_%s_%lu", backend, pid);
    root /= name;
    luisa::filesystem::remove_all(root, ec);
    luisa::filesystem::create_directories(root, ec);
    return root;
}

bool selected(const luisa::string &only, const char *name) {
    return only.empty() || only == name;
}

}// namespace

int main(int argc, char **argv) {
    unbuffered_output();
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr, "usage: %s <cuda|vk> [--soak] [--only <case>]\n", argv[0]);
        return 2;
    }
    if (std::strcmp(argv[1], "cuda") != 0 && std::strcmp(argv[1], "vk") != 0) {
        std::fprintf(stderr, "backend must be explicitly cuda or vk (no fallback)\n");
        return 2;
    }
    bool soak = false;
    luisa::string only;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--soak") == 0) { soak = true; }
        else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) { only = argv[++i]; }
        else {
            std::fprintf(stderr, "unknown or incomplete option: %s\n", argv[i]);
            return 2;
        }
    }
    Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    if (!device) {
        std::fprintf(stderr, "failed to create device for backend '%s'.\n", argv[1]);
        return 2;
    }
    auto stream = device.create_stream();
    std::printf("Qwen M4 E2E/checkpoint tests; backend: %s; mode: %s\n",
                device.backend_name().data(), soak ? "soak" : "default");
    const auto root = test_root(argv[1]);
    if (soak) {
        if (selected(only, "soak-run")) { soak_sustained(device, stream); }
        if (selected(only, "soak-cycles")) { soak_cycles(device, stream); }
    } else {
        if (selected(only, "overfit-fp32")) { test_overfit(device, stream, ComputePrecision::fp32, "FP32 64-sample overfit"); }
        if (selected(only, "overfit-bf16")) { test_overfit(device, stream, ComputePrecision::bf16, "BF16 64-sample overfit"); }
        if (selected(only, "resume-fp32")) {
            test_resume(device, stream, root, ComputePrecision::fp32, OptimizerKind::adamw,
                        20u, 10u, "FP32 AdamW + async prefetch resume is bit-for-bit exact");
        }
        if (selected(only, "resume-bf16")) {
            test_resume(device, stream, root, ComputePrecision::bf16, OptimizerKind::adamw_8bit,
                        10u, 5u, "BF16 + 8-bit AdamW resume is bit-for-bit exact");
        }
        if (selected(only, "corrupt")) { test_corrupt_and_disable(device, stream, root); }
    }
    std::error_code ec;
    luisa::filesystem::remove_all(root, ec);
    return summarize("test_qwen_train_e2e", argv[1]);
}
