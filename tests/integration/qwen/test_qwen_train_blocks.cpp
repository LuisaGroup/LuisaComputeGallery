// Qwen M2 block chain-rule integration tests.
// Covers finite-difference gradients for every parameter role, activation
// checkpointing, gradient accumulation, packed-document isolation, BF16 shadows,
// requires_grad masking and QWEN_TRAIN_DISABLE on an explicit cuda/vk backend.
#include "qwen_device_test_utils.h"

#include "inference/common/kernels/dsl_ops.h"
#include "train/trainer.h"

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

using namespace luisa;
using namespace luisa::compute;
using namespace qwen_test;
using namespace luisa::qwen;
using namespace luisa::qwen::train;

namespace {

struct TensorData {
    luisa::string name;
    uint64_t layer{UINT64_MAX};
    QwenTensorRole role{QwenTensorRole::token_embd};
    luisa::vector<float> values;
};
using Snapshot = luisa::vector<TensorData>;

struct Fixture {
    Qwen35Geometry geometry{};
    TrainingConfig config{};
    QwenDeviceWeights weights;
    luisa::vector<luisa::vector<float>> initial;
};

bool status_check(const Status &status, const char *name) {
    if (status.ok()) { return true; }
    check(false, name, status.message);
    return false;
}

template<typename T>
luisa::vector<T> download_view(Stream &stream, BufferView<T> view) {
    luisa::vector<T> out(view.size());
    if (!out.empty()) {
        stream << view.copy_to(luisa::span<T>{out}) << synchronize();
    }
    return out;
}

Qwen35Geometry derive_geometry(Qwen35Geometry g) {
    g.q_proj_n = 2u * g.q_heads * g.head_dim;
    g.kv_proj_n = g.kv_heads * g.head_dim;
    g.o_proj_k = g.q_heads * g.head_dim;
    g.gdn_qkv_n = (2u * g.gdn_qk_heads + g.gdn_v_heads) * g.gdn_head_dim;
    g.gdn_z_n = g.gdn_v_heads * g.gdn_head_dim;
    g.gdn_gate_n = g.gdn_v_heads;
    g.gdn_out_k = g.gdn_v_heads * g.gdn_head_dim;
    g.context_length = 256u;
    return g;
}

Qwen35Geometry gdn_geometry() {
    Qwen35Geometry g;
    g.layers = 1u;
    g.full_attention_interval = 2u;
    g.hidden = 32u;
    g.ffn = 64u;
    g.vocab = 64u;
    g.q_heads = 4u;
    g.kv_heads = 2u;
    g.head_dim = 16u;
    g.rope_dims = 8u;
    g.gdn_qk_heads = 2u;
    g.gdn_v_heads = 4u;
    g.gdn_head_dim = 16u;
    g.conv_kernel = 4u;
    return derive_geometry(g);
}

Qwen35Geometry attention_geometry() {
    auto g = gdn_geometry();
    g.full_attention_interval = 1u;
    return g;
}

Qwen35Geometry hybrid_geometry() {
    auto g = gdn_geometry();
    g.layers = 2u;
    g.full_attention_interval = 2u;
    g.hidden = 64u;
    g.ffn = 128u;
    g.vocab = 128u;
    return derive_geometry(g);
}

TrainingConfig test_config(uint32_t seq_len, ComputePrecision precision = ComputePrecision::fp32) {
    TrainingConfig cfg;
    cfg.precision.compute = precision;
    cfg.micro_batch_size = 1u;
    cfg.seq_len = seq_len;
    cfg.accum_steps = 1u;
    cfg.grad_checkpointing = true;
    cfg.flush_layers = 1u;
    cfg.grad_clip = 0.0f;
    cfg.adamw.lr = 1e-3f;
    cfg.adamw.weight_decay = 0.0f;
    cfg.scheduler.kind = SchedulerKind::constant;
    cfg.scheduler.warmup_steps = 0u;
    return cfg;
}

bool dense_f32_role(QwenTensorRole role) {
    return !qwen_role_apply_weight_decay(role);
}

bool make_fixture(Device &device, Stream &stream, const Qwen35Geometry &geometry,
                  const TrainingConfig &cfg, Rng &rng, Fixture &fixture,
                  bool q8_0 = false, bool fp8 = false) {
    auto inventory = build_parameter_inventory(geometry);
    if (!status_check(inventory.status, "build mini-Qwen inventory") || !inventory.ok()) {
        return false;
    }
    luisa::vector<QwenDeviceTensor> tensors;
    fixture.initial.clear();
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
        const bool matrix = entry.apply_weight_decay;
        const bool bf16 = !q8_0 && !fp8 && cfg.precision.compute == ComputePrecision::bf16 && !dense_f32_role(entry.role);
        if (q8_0 && matrix) {
            tensor.storage = WeightStorage::q8_0_packed;
            tensor.group = 32u;
            tensor.groups_per_row = entry.dims[0] / 32u;
            luisa::vector<uint8_t> codes(static_cast<size_t>(entry.element_count));
            luisa::vector<uint16_t> scale_bits(static_cast<size_t>(entry.element_count / 32u));
            for (auto &code : codes) { code = static_cast<uint8_t>(rng.next() & 0xffu); }
            for (auto &bits : scale_bits) {
                bits = luisa::qwen::f32_to_fp16(static_cast<float>(1u + (rng.next() & 0xffu)) / 4096.0f);
            }
            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            if (!status_check(luisa::qwen::dsl::host_pack_q8_0_codes(
                                  codes, scale_bits, entry.dims[0], entry.dims[1], words, scales),
                              "pack mini-Qwen Q8_0 tensor")) {
                return false;
            }
            tensor.packed = upload(device, stream, words);
            tensor.scales = upload(device, stream, scales);
        } else if (fp8 && matrix) {
            tensor.storage = WeightStorage::fp8_packed;
            tensor.group = 64u;
            tensor.groups_per_row = (entry.dims[0] + 63u) / 64u;
            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            if (!status_check(luisa::qwen::dsl::host_pack_matrix(
                                  luisa::qwen::dsl::QwenWeightFormat::fp8_e4m3, values,
                                  entry.dims[0], entry.dims[1], 64u, words, scales),
                              "pack mini-Qwen FP8 tensor")) {
                return false;
            }
            tensor.packed = upload(device, stream, words);
            tensor.scales = upload(device, stream, scales);
        } else if (bf16) {
            tensor.storage = WeightStorage::bf16_packed;
            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            if (!status_check(luisa::qwen::dsl::host_pack_matrix(luisa::qwen::dsl::QwenWeightFormat::bf16, values,
                                                    entry.dims[0], entry.dims[1], 0u, words, scales),
                              "pack mini-Qwen BF16 tensor")) {
                return false;
            }
            tensor.packed = upload(device, stream, words);
        } else {
            tensor.storage = WeightStorage::f32_dense;
            tensor.f32 = upload(device, stream, values);
        }
        fixture.initial.emplace_back(std::move(values));
        tensors.emplace_back(std::move(tensor));
    }
    fixture.weights = QwenDeviceWeights::from_device_tensors(std::move(tensors));
    return true;
}

TokenBatch make_batch(uint32_t batch_size, uint32_t seq_len, uint32_t vocab, Rng &rng) {
    TokenBatch batch;
    batch.batch_size = batch_size;
    batch.seq_len = seq_len;
    const size_t count = static_cast<size_t>(batch_size) * seq_len;
    batch.input_ids.resize(count);
    batch.labels.resize(count);
    for (size_t i = 0u; i < count; ++i) {
        batch.input_ids[i] = static_cast<int32_t>(rng.next() % vocab);
        batch.labels[i] = static_cast<int32_t>(rng.next() % vocab);
    }
    return batch;
}

TokenBatch slice_batch(const TokenBatch &batch, uint32_t first_sequence, uint32_t sequences) {
    TokenBatch out;
    out.batch_size = sequences;
    out.seq_len = batch.seq_len;
    const auto begin = static_cast<size_t>(first_sequence) * batch.seq_len;
    const auto count = static_cast<size_t>(sequences) * batch.seq_len;
    out.input_ids.insert(out.input_ids.end(), batch.input_ids.begin() + begin,
                         batch.input_ids.begin() + begin + count);
    out.labels.insert(out.labels.end(), batch.labels.begin() + begin,
                      batch.labels.begin() + begin + count);
    if (!batch.position_ids.empty()) {
        out.position_ids.insert(out.position_ids.end(), batch.position_ids.begin() + begin,
                                batch.position_ids.begin() + begin + count);
    }
    if (!batch.doc_ids.empty()) {
        out.doc_ids.insert(out.doc_ids.end(), batch.doc_ids.begin() + begin,
                           batch.doc_ids.begin() + begin + count);
    }
    return out;
}

Snapshot snapshot_master(Stream &stream, ParameterRegistry &registry) {
    Snapshot out;
    for (auto &entry : registry.entries()) {
        TensorData data;
        data.name = entry.name;
        data.layer = entry.layer;
        data.role = entry.role;
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                auto values = download_view(stream, shard.master_f32);
                data.values.insert(data.values.end(), values.begin(), values.end());
            }
        } else {
            data.values = download_view(stream, entry.master_f32);
        }
        out.emplace_back(std::move(data));
    }
    return out;
}

Snapshot snapshot_grads(Stream &stream, ParameterRegistry &registry) {
    Snapshot out;
    for (auto &entry : registry.entries()) {
        TensorData data;
        data.name = entry.name;
        data.layer = entry.layer;
        data.role = entry.role;
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                auto values = download_view(stream, shard.grad);
                data.values.insert(data.values.end(), values.begin(), values.end());
            }
        } else if (entry.requires_grad) {
            data.values = download_view(stream, entry.grad);
        }
        out.emplace_back(std::move(data));
    }
    return out;
}

bool compare_snapshots(const Snapshot &got, const Snapshot &want, float tolerance,
                       const char *prefix, bool exact = false) {
    bool ok = got.size() == want.size();
    check(ok, prefix, "snapshot entry counts match");
    if (!ok) { return false; }
    for (size_t e = 0u; e < got.size(); ++e) {
        double max_abs = 0.0;
        size_t worst = 0u;
        bool same_size = got[e].values.size() == want[e].values.size();
        if (same_size) {
            for (size_t i = 0u; i < got[e].values.size(); ++i) {
                const auto error = std::abs(static_cast<double>(got[e].values[i]) - want[e].values[i]);
                if (error > max_abs) {
                    max_abs = error;
                    worst = i;
                }
            }
        }
        const bool tensor_ok = same_size && (exact ? max_abs == 0.0 : max_abs <= tolerance);
        char name[320];
        std::snprintf(name, sizeof(name), "%s %s", prefix, got[e].name.c_str());
        char detail[256];
        std::snprintf(detail, sizeof(detail), "max_abs=%.9g worst[%zu] got=%.9g want=%.9g",
                      max_abs, worst,
                      got[e].values.empty() ? 0.0 : double(got[e].values[worst]),
                      want[e].values.empty() ? 0.0 : double(want[e].values[worst]));
        check(tensor_ok, name, detail);
        ok &= tensor_ok;
    }
    return ok;
}

void clear_view(Stream &stream, BufferView<float> view) {
    if (view.size() == 0u) { return; }
    luisa::vector<float> zeros(view.size(), 0.0f);
    stream << view.copy_from(luisa::span<const float>{zeros});
}

void clear_view(Stream &stream, BufferView<uint32_t> view) {
    if (view.size() == 0u) { return; }
    luisa::vector<uint32_t> zeros(view.size(), 0u);
    stream << view.copy_from(luisa::span<const uint32_t>{zeros});
}

void reset_trainer(Stream &stream, Trainer &trainer, const Fixture &fixture) {
    size_t index = 0u;
    for (auto &entry : trainer.parameters().entries()) {
        const auto &initial = fixture.initial[index++];
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                stream << shard.master_f32.copy_from(luisa::span<const float>{
                    initial.data() + shard.spec.elem_offset, static_cast<size_t>(shard.spec.elem_count)});
                clear_view(stream, shard.grad);
                clear_view(stream, shard.opt_m1);
                clear_view(stream, shard.opt_m2);
                clear_view(stream, shard.opt_m1_u8);
                clear_view(stream, shard.opt_m2_u8);
                clear_view(stream, shard.opt_m1_scales);
                clear_view(stream, shard.opt_m2_scales);
            }
        } else {
            luisa::vector<float> master = initial;
            if (entry.role == QwenTensorRole::gdn_a) {
                for (auto &v : master) { v = std::log(-v); }
            }
            stream << entry.master_f32.copy_from(luisa::span<const float>{master});
            clear_view(stream, entry.grad);
            clear_view(stream, entry.opt_m1);
            clear_view(stream, entry.opt_m2);
            clear_view(stream, entry.opt_m1_u8);
            clear_view(stream, entry.opt_m2_u8);
            clear_view(stream, entry.opt_m1_scales);
            clear_view(stream, entry.opt_m2_scales);
        }
        if (entry.compute_w.storage == WeightStorage::f32_dense) {
            stream << entry.compute_w.f32.copy_from(luisa::span<const float>{initial});
        } else {
            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            static_cast<void>(luisa::qwen::dsl::host_pack_matrix(luisa::qwen::dsl::QwenWeightFormat::bf16, initial,
                                                    entry.dims[0], entry.dims[1], 0u, words, scales));
            stream << entry.compute_w.packed.copy_from(luisa::span<const uint32_t>{words});
        }
    }
    stream << synchronize();
    trainer.set_global_step(0u);
}

bool finite_difference_geometry(Device &device, Stream &stream, const Qwen35Geometry &geometry,
                                uint32_t seq_len, Rng &rng, const char *name) {
    auto cfg = test_config(seq_len);
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, rng, fixture)) { return false; }
    auto result = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    if (!status_check(result.status, "Trainer::create finite-difference model") || !result.ok()) { return false; }
    auto &trainer = **result.value;
    auto batch = make_batch(1u, seq_len, static_cast<uint32_t>(geometry.vocab), rng);
    float analytical_loss = 0.0f;
    if (!status_check(trainer.zero_grad(), "finite-difference zero_grad") ||
        !status_check(trainer.forward_backward(batch, 1.0f, true, &analytical_loss),
                      "finite-difference analytical forward_backward")) {
        return false;
    }
    auto grads = snapshot_grads(stream, trainer.parameters());
    auto masters = snapshot_master(stream, trainer.parameters());
    constexpr float h = 2e-3f;
    bool all_ok = std::isfinite(analytical_loss);
    size_t entry_index = 0u;
    for (auto &entry : trainer.parameters().entries()) {
        const auto count = static_cast<size_t>(entry.element_count);
        luisa::vector<size_t> probes;
        if (entry.role == QwenTensorRole::token_embd) {
            for (size_t p = 0u; p < 6u; ++p) {
                const auto token = static_cast<size_t>(batch.input_ids[p % batch.input_ids.size()]);
                probes.emplace_back(token * geometry.hidden + (p * 17u + 3u) % geometry.hidden);
            }
        } else if (entry.role == QwenTensorRole::gdn_a || entry.role == QwenTensorRole::gdn_dt_bias) {
            for (size_t i = 0u; i < count; ++i) { probes.emplace_back(i); }
        } else {
            luisa::vector<size_t> order(count);
            for (size_t i = 0u; i < count; ++i) { order[i] = i; }
            const auto &analytical = grads[entry_index].values;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                const auto aa = std::abs(analytical[a]);
                const auto ab = std::abs(analytical[b]);
                return aa == ab ? a < b : aa > ab;
            });
            for (size_t p = 0u; p < std::min<size_t>(count, 8u); ++p) {
                probes.emplace_back(order[p]);
            }
        }
        double dot = 0.0, asq = 0.0, fsq = 0.0, worst_error = 0.0;
        size_t worst_probe = 0u;
        double worst_a = 0.0, worst_f = 0.0;
        bool tensor_ok = true;
        for (size_t p = 0u; p < probes.size(); ++p) {
            const auto index = probes[p];
            const float original = masters[entry_index].values[index];
            auto perturb = [&](float value) {
                if (entry.role == QwenTensorRole::token_embd) {
                    for (auto &shard : entry.shards) {
                        if (index >= shard.spec.elem_offset &&
                            index < shard.spec.elem_offset + shard.spec.elem_count) {
                            const auto local = static_cast<size_t>(index - shard.spec.elem_offset);
                            stream << shard.master_f32.subview(local, 1u).copy_from(
                                luisa::span<const float>{&value, 1u});
                        }
                    }
                } else {
                    stream << entry.master_f32.subview(index, 1u).copy_from(
                        luisa::span<const float>{&value, 1u});
                }
                if (entry.role != QwenTensorRole::gdn_a) {
                    stream << entry.compute_w.f32.subview(index, 1u).copy_from(
                        luisa::span<const float>{&value, 1u});
                }
                stream << synchronize();
            };
            perturb(original + h);
            float plus = 0.0f;
            const auto plus_status = trainer.forward_only(batch, &plus);
            perturb(original - h);
            float minus = 0.0f;
            const auto minus_status = trainer.forward_only(batch, &minus);
            perturb(original);
            if (!status_check(plus_status, "finite-difference L(w+h)") ||
                !status_check(minus_status, "finite-difference L(w-h)")) {
                return false;
            }
            const double analytical = grads[entry_index].values[index];
            const double numerical = (static_cast<double>(plus) - minus) / (2.0 * h);
            const double error = std::abs(analytical - numerical);
            const double tolerance = std::max(2e-3, 5e-2 * std::max(std::abs(analytical), std::abs(numerical)));
            if (error > tolerance || !std::isfinite(numerical)) { tensor_ok = false; }
            if (error > worst_error) {
                worst_error = error;
                worst_probe = index;
                worst_a = analytical;
                worst_f = numerical;
            }
            dot += analytical * numerical;
            asq += analytical * analytical;
            fsq += numerical * numerical;
        }
        const double cosine = asq > 0.0 && fsq > 0.0 ? dot / std::sqrt(asq * fsq) : 1.0;
        tensor_ok &= cosine >= 0.999;
        char test_name[360];
        std::snprintf(test_name, sizeof(test_name), "%s finite-diff %s", name, entry.name.c_str());
        char detail[400];
        std::snprintf(detail, sizeof(detail),
                      "cos=%.12g worst[%zu] analytical=%.9g central=%.9g abs_err=%.9g",
                      cosine, worst_probe, worst_a, worst_f, worst_error);
        check(tensor_ok, test_name, detail);
        all_ok &= tensor_ok;
        ++entry_index;
    }
    result.value->reset();
    return all_ok;
}

bool test_checkpoint_accum_and_packed(Device &device, Stream &stream, Rng &rng) {
    const auto geometry = hybrid_geometry();
    auto cfg = test_config(16u);
    cfg.accum_steps = 4u;
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, rng, fixture)) { return false; }
    auto result = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    if (!status_check(result.status, "Trainer::create checkpointed hybrid") || !result.ok()) { return false; }
    auto &trainer = **result.value;
    auto batch = make_batch(1u, 16u, static_cast<uint32_t>(geometry.vocab), rng);
    float loss_ckpt = 0.0f;
    if (!status_check(trainer.zero_grad(), "checkpoint zero_grad") ||
        !status_check(trainer.forward_backward(batch, 1.0f, true, &loss_ckpt), "checkpoint forward_backward")) {
        return false;
    }
    auto grad_ckpt = snapshot_grads(stream, trainer.parameters());
    result.value->reset();
    cfg.grad_checkpointing = false;
    auto plain_result = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    if (!status_check(plain_result.status, "Trainer::create uncheckpointed hybrid") || !plain_result.ok()) { return false; }
    auto &plain = **plain_result.value;
    float loss_plain = 0.0f;
    if (!status_check(plain.zero_grad(), "uncheckpointed zero_grad") ||
        !status_check(plain.forward_backward(batch, 1.0f, true, &loss_plain), "uncheckpointed forward_backward")) {
        return false;
    }
    auto grad_plain = snapshot_grads(stream, plain.parameters());
    check(std::abs(loss_ckpt - loss_plain) <= 1e-6f, "activation checkpoint loss parity");
    compare_snapshots(grad_plain, grad_ckpt, 1e-6f, "activation checkpoint gradient parity");

    auto four = make_batch(4u, 16u, static_cast<uint32_t>(geometry.vocab), rng);
    float full_loss = 0.0f;
    if (!status_check(plain.zero_grad(), "accumulation full zero_grad") ||
        !status_check(plain.forward_backward(four, 1.0f, true, &full_loss), "accumulation full forward_backward")) {
        return false;
    }
    auto full_grads = snapshot_grads(stream, plain.parameters());
    static_cast<void>(plain.zero_grad());
    float micro_loss_mean = 0.0f;
    for (uint32_t i = 0u; i < 4u; ++i) {
        float micro_loss = 0.0f;
        auto micro = slice_batch(four, i, 1u);
        if (!status_check(plain.forward_backward(micro, 0.25f, true, &micro_loss),
                          "accumulation micro forward_backward")) {
            return false;
        }
        micro_loss_mean += micro_loss * 0.25f;
    }
    auto micro_grads = snapshot_grads(stream, plain.parameters());
    check(std::abs(full_loss - micro_loss_mean) <= 1e-5f, "gradient accumulation mean loss parity");
    compare_snapshots(micro_grads, full_grads, 1e-5f, "gradient accumulation parity");

    reset_trainer(stream, plain, fixture);
    TrainProgress full_progress;
    if (!status_check(plain.train_step(four, &full_progress), "train_step split full accumulation batch")) { return false; }
    auto full_step_weights = snapshot_master(stream, plain.parameters());
    reset_trainer(stream, plain, fixture);
    TrainProgress sequential_progress;
    for (uint32_t i = 0u; i < 4u; ++i) {
        auto micro = slice_batch(four, i, 1u);
        if (!status_check(plain.train_step(micro, i == 3u ? &sequential_progress : nullptr),
                          "train_step sequential accumulation micro-batch")) {
            return false;
        }
    }
    auto sequential_weights = snapshot_master(stream, plain.parameters());
    compare_snapshots(sequential_weights, full_step_weights, 1e-5f, "train_step accumulation post-step weights");
    check(std::abs(full_progress.loss - sequential_progress.loss) <= 1e-5f,
          "train_step accumulation reported mean loss");

    TokenBatch doc_a = make_batch(1u, 7u, static_cast<uint32_t>(geometry.vocab), rng);
    TokenBatch doc_b = make_batch(1u, 9u, static_cast<uint32_t>(geometry.vocab), rng);
    doc_a.labels[6] = -100;
    TokenBatch packed;
    packed.batch_size = 1u;
    packed.seq_len = 16u;
    packed.input_ids = doc_a.input_ids;
    packed.input_ids.insert(packed.input_ids.end(), doc_b.input_ids.begin(), doc_b.input_ids.end());
    packed.labels = doc_a.labels;
    packed.labels.insert(packed.labels.end(), doc_b.labels.begin(), doc_b.labels.end());
    packed.position_ids.resize(16u);
    packed.doc_ids.resize(16u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        packed.position_ids[i] = static_cast<int32_t>(i < 7u ? i : i - 7u);
        packed.doc_ids[i] = i < 7u ? 0 : 1;
    }
    float loss_a = 0.0f, loss_b = 0.0f, loss_packed = 0.0f;
    static_cast<void>(plain.zero_grad());
    if (!status_check(plain.forward_backward(doc_a, 6.0f / 15.0f, true, &loss_a), "packed docA forward_backward") ||
        !status_check(plain.zero_grad(), "packed docB zero_grad") ||
        !status_check(plain.forward_backward(doc_b, 9.0f / 15.0f, true, &loss_b), "packed docB forward_backward")) {
        return false;
    }
    auto grads_b = snapshot_grads(stream, plain.parameters());
    static_cast<void>(plain.zero_grad());
    static_cast<void>(plain.forward_backward(doc_a, 6.0f / 15.0f, true, &loss_a));
    auto grads_a = snapshot_grads(stream, plain.parameters());
    for (size_t e = 0u; e < grads_a.size(); ++e) {
        for (size_t i = 0u; i < grads_a[e].values.size(); ++i) {
            grads_a[e].values[i] += grads_b[e].values[i];
        }
    }
    static_cast<void>(plain.zero_grad());
    if (!status_check(plain.forward_backward(packed, 1.0f, true, &loss_packed), "packed [docA|docB] forward_backward")) {
        return false;
    }
    auto grads_packed = snapshot_grads(stream, plain.parameters());
    const float weighted_loss = (6.0f * loss_a + 9.0f * loss_b) / 15.0f;
    check(std::abs(weighted_loss - loss_packed) <= 1e-5f, "packed document weighted loss parity");
    compare_snapshots(grads_packed, grads_a, 1e-5f, "packed document isolation");
    return true;
}

bool test_freeze_and_disable(Device &device, Stream &stream, Rng &rng) {
    const auto geometry = hybrid_geometry();
    auto cfg = test_config(16u);
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, rng, fixture)) { return false; }
    auto result = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    if (!status_check(result.status, "Trainer::create requires_grad test") || !result.ok()) { return false; }
    auto &trainer = **result.value;
    auto before = snapshot_master(stream, trainer.parameters());
    for (auto &entry : trainer.parameters().entries()) {
        if (entry.layer == 0u) {
            if (!status_check(trainer.parameters().set_requires_grad(entry.name, false),
                              "freeze layer 0 parameter")) {
                return false;
            }
        }
    }
    auto batch = make_batch(1u, 16u, static_cast<uint32_t>(geometry.vocab), rng);
    if (!status_check(trainer.train_step(batch), "train_step with frozen layer 0")) { return false; }
    auto after = snapshot_master(stream, trainer.parameters());
    bool frozen_exact = true;
    bool layer_one_updated = false;
    bool embedding_updated = false;
    for (size_t e = 0u; e < before.size(); ++e) {
        bool changed = false;
        for (size_t i = 0u; i < before[e].values.size(); ++i) {
            if (before[e].values[i] != after[e].values[i]) { changed = true; }
        }
        if (before[e].layer == 0u && changed) { frozen_exact = false; }
        if (before[e].layer == 1u && changed) { layer_one_updated = true; }
        if (before[e].role == QwenTensorRole::token_embd && changed) { embedding_updated = true; }
    }
    check(frozen_exact, "requires_grad frozen layer 0 weights are 0-ULP unchanged");
    check(layer_one_updated, "requires_grad layer 1 weights update");
    check(embedding_updated, "requires_grad tied token_embd updates");

    _putenv_s("QWEN_TRAIN_DISABLE", "1");
    auto disabled = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    _putenv_s("QWEN_TRAIN_DISABLE", "");
    check(!disabled.ok() && disabled.status.code == StatusCode::unsupported,
          "QWEN_TRAIN_DISABLE=1 refuses Trainer::create",
          disabled.status.message);
    return true;
}

bool test_bf16(Device &device, Stream &stream, Rng &rng) {
    const auto geometry = hybrid_geometry();
    auto cfg = test_config(16u, ComputePrecision::bf16);
    cfg.grad_clip = 1.0f;
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, rng, fixture)) { return false; }
    auto result = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    if (!status_check(result.status, "Trainer::create BF16 hybrid") || !result.ok()) { return false; }
    auto &trainer = **result.value;
    auto before = snapshot_master(stream, trainer.parameters());
    auto batch = make_batch(1u, 16u, static_cast<uint32_t>(geometry.vocab), rng);
    bool finite = true;
    for (uint32_t step = 0u; step < 3u; ++step) {
        TrainProgress progress;
        if (!status_check(trainer.train_step(batch, &progress), "BF16 train_step")) { return false; }
        finite &= std::isfinite(progress.loss) && std::isfinite(progress.grad_norm);
    }
    check(finite, "BF16 three-step finite loss and grad_norm");
    auto after = snapshot_master(stream, trainer.parameters());
    bool changed = false;
    bool shadows = true;
    size_t entry_index = 0u;
    for (auto &entry : trainer.parameters().entries()) {
        for (size_t i = 0u; i < before[entry_index].values.size(); ++i) {
            changed |= before[entry_index].values[i] != after[entry_index].values[i];
        }
        if (entry.compute_w.storage == WeightStorage::bf16_packed) {
            auto words = download_view(stream, entry.compute_w.packed);
            for (size_t i = 0u; i < after[entry_index].values.size(); ++i) {
                const auto word = words[i / 2u];
                const auto got = static_cast<uint16_t>(word >> ((i & 1u) * 16u));
                const auto want = luisa::qwen::dsl::host_f32_to_bf16_bits(after[entry_index].values[i]);
                if (got != want) { shadows = false; }
            }
        } else if (entry.role == QwenTensorRole::gdn_a) {
            auto compute = download_view(stream, entry.compute_w.f32);
            for (size_t i = 0u; i < compute.size(); ++i) {
                shadows &= std::abs(compute[i] + std::exp(after[entry_index].values[i])) <= 1e-6f;
            }
        }
        ++entry_index;
    }
    check(changed, "BF16 three-step master weights update");
    check(shadows, "BF16 compute shadows match master_f32 bit-exactly");
    return true;
}

using BitSnapshot = luisa::vector<uint32_t>;

template<typename T>
void append_bits(Stream &stream, BufferView<T> view, BitSnapshot &out) {
    if (!view || view.size() == 0u) { return; }
    auto host = download_view(stream, view);
    if constexpr (std::is_same_v<T, uint32_t>) {
        out.insert(out.end(), host.begin(), host.end());
    } else {
        static_assert(std::is_same_v<T, float>);
        for (float value : host) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &value, sizeof(bits));
            out.push_back(bits);
        }
    }
}

void initialize_adapters(Stream &stream, ParameterRegistry &registry, Rng &rng) {
    for (auto &entry : registry.entries()) {
        if (!entry.is_lora_param) { continue; }
        luisa::vector<float> values(static_cast<size_t>(entry.element_count));
        rng.fill(values, -0.08f, 0.08f);
        stream << entry.master_f32.copy_from(luisa::span<const float>{values});
    }
    stream << synchronize();
}

BitSnapshot frozen_base_bits(Stream &stream, ParameterRegistry &registry) {
    BitSnapshot out;
    for (auto &entry : registry.entries()) {
        if (entry.is_lora_param) { continue; }
        append_bits(stream, entry.master_f32, out);
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) { append_bits(stream, shard.master_f32, out); }
        }
        if (entry.compute_w.storage == WeightStorage::f32_dense) {
            append_bits(stream, entry.compute_w.f32, out);
        } else {
            append_bits(stream, entry.compute_w.packed, out);
            append_bits(stream, entry.compute_w.scales, out);
        }
    }
    return out;
}

bool test_lora_finite_difference(Device &device, Stream &stream, Rng &rng) {
    const auto geometry = hybrid_geometry();
    auto cfg = test_config(16u);
    cfg.lora.enabled = true;
    cfg.lora.rank = 4u;
    cfg.lora.alpha = 8.0f;
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, rng, fixture)) { return false; }
    auto created = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    if (!status_check(created.status, "LoRA finite-difference create") || !created.ok()) { return false; }
    auto &trainer = **created.value;
    initialize_adapters(stream, trainer.parameters(), rng);
    auto batch = make_batch(1u, 16u, static_cast<uint32_t>(geometry.vocab), rng);
    float loss = 0.0f;
    if (!status_check(trainer.zero_grad(), "LoRA finite-difference zero_grad") ||
        !status_check(trainer.forward_backward(batch, 1.0f, true, &loss),
                      "LoRA finite-difference forward_backward")) {
        return false;
    }
    bool all_ok = std::isfinite(loss);
    size_t checked_entries = 0u;
    constexpr float h = 6e-3f;
    for (auto &entry : trainer.parameters().entries()) {
        if (!entry.is_lora_param) { continue; }
        ++checked_entries;
        const auto analytical = download_view(stream, entry.grad);
        const auto master = download_view(stream, entry.master_f32);
        double dot = 0.0, asq = 0.0, fsq = 0.0, worst = 0.0;
        bool tensor_ok = analytical.size() == master.size() && !analytical.empty();
        const size_t probes[] = {0u, master.size() / 2u, master.size() - 1u};
        for (const auto index : probes) {
            const float original = master[index];
            auto perturb = [&](float value) {
                stream << entry.master_f32.subview(index, 1u).copy_from(luisa::span<const float>{&value, 1u})
                       << synchronize();
            };
            perturb(original + h);
            float plus = 0.0f;
            const auto plus_status = trainer.forward_only(batch, &plus);
            perturb(original - h);
            float minus = 0.0f;
            const auto minus_status = trainer.forward_only(batch, &minus);
            perturb(original);
            if (!status_check(plus_status, "LoRA finite-difference L(A+h)") ||
                !status_check(minus_status, "LoRA finite-difference L(A-h)")) {
                return false;
            }
            const double a = analytical[index];
            const double f = (static_cast<double>(plus) - minus) / (2.0 * h);
            const double error = std::abs(a - f);
            const double tolerance = std::max(2e-3, 6e-2 * std::max(std::abs(a), std::abs(f)));
            tensor_ok &= std::isfinite(f) && error <= tolerance;
            worst = std::max(worst, error);
            dot += a * f;
            asq += a * a;
            fsq += f * f;
        }
        const double cosine = asq > 0.0 && fsq > 0.0 ? dot / std::sqrt(asq * fsq) : 1.0;
        tensor_ok &= cosine >= 0.995;
        check(tensor_ok, entry.name.c_str(),
              luisa::format("LoRA finite-difference dA/dB cos={} worst_abs={}", cosine, worst));
        all_ok &= tensor_ok;
    }
    check(checked_entries == 30u, "LoRA finite-difference covers every hybrid projection A/B",
          luisa::format("entries={}", checked_entries));
    created.value->reset();
    return all_ok && checked_entries == 30u;
}

bool test_selective_checkpoint_parity(Device &device, Stream &stream, Rng &rng) {
    const auto geometry = hybrid_geometry();
    auto cfg = test_config(16u);
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, rng, fixture)) { return false; }
    auto batch = make_batch(1u, 16u, static_cast<uint32_t>(geometry.vocab), rng);
    Snapshot reference_grads;
    float reference_loss = 0.0f;
    for (uint32_t mode = 0u; mode < 3u; ++mode) {
        cfg.grad_checkpointing = mode != 0u;
        cfg.selective_checkpointing = mode == 2u;
        auto created = Trainer::create(device, stream, geometry, fixture.weights, cfg);
        if (!status_check(created.status, "selective checkpoint parity create") || !created.ok()) { return false; }
        auto &trainer = **created.value;
        float loss = 0.0f;
        if (!status_check(trainer.zero_grad(), "selective checkpoint parity zero_grad") ||
            !status_check(trainer.forward_backward(batch, 1.0f, true, &loss),
                          "selective checkpoint parity forward_backward")) {
            return false;
        }
        auto grads = snapshot_grads(stream, trainer.parameters());
        if (mode == 0u) {
            reference_loss = loss;
            reference_grads = std::move(grads);
        } else {
            check(std::abs(loss - reference_loss) <= 1e-6f,
                  mode == 1u ? "full checkpoint loss parity" : "selective checkpoint loss parity");
            compare_snapshots(reference_grads, grads, 1e-6f,
                              mode == 1u ? "full checkpoint gradients" : "selective checkpoint gradients");
        }
        created.value->reset();
    }
    return true;
}

bool test_qlora_step_and_checkpoint(Device &device, Stream &stream, Rng &rng) {
    const auto geometry = hybrid_geometry();
    auto cfg = test_config(16u, ComputePrecision::bf16);
    cfg.lora.enabled = true;
    cfg.lora.rank = 4u;
    cfg.lora.alpha = 8.0f;
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, rng, fixture, true)) { return false; }
    auto created = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    if (!status_check(created.status, "QLoRA create") || !created.ok()) { return false; }
    auto &trainer = **created.value;
    initialize_adapters(stream, trainer.parameters(), rng);
    const auto base_before = frozen_base_bits(stream, trainer.parameters());
    auto batch = make_batch(1u, 16u, static_cast<uint32_t>(geometry.vocab), rng);
    bool finite = true;
    for (uint32_t step = 0u; step < 2u; ++step) {
        TrainProgress progress;
        if (!status_check(trainer.train_step(batch, &progress), "QLoRA train_step")) { return false; }
        finite &= std::isfinite(progress.loss) && std::isfinite(progress.grad_norm);
    }
    check(finite, "QLoRA Q8_0 two-step finite loss/grad_norm");
    const auto base_after = frozen_base_bits(stream, trainer.parameters());
    check(base_before == base_after, "QLoRA frozen base remains 0-ULP unchanged");
    auto saved_adapters = snapshot_master(stream, trainer.parameters());
    bool adapter_changed = false;
    for (const auto &entry : trainer.parameters().entries()) {
        if (!entry.is_lora_param) { continue; }
        const auto values = download_view(stream, entry.master_f32);
        for (const auto value : values) { adapter_changed |= value != 0.0f; }
    }
    check(adapter_changed, "QLoRA adapter masters are populated and trainable");

    const auto directory = luisa::filesystem::temp_directory_path() / "qwen_train_p6_qlora_checkpoint";
    std::error_code ec;
    luisa::filesystem::remove_all(directory, ec);
    if (!status_check(trainer.save_checkpoint(directory), "QLoRA adapter checkpoint save")) { return false; }
    TrainProgress extra;
    if (!status_check(trainer.train_step(batch, &extra), "QLoRA post-checkpoint train_step") ||
        !status_check(trainer.load_checkpoint(directory), "QLoRA adapter checkpoint load")) {
        return false;
    }
    auto restored_adapters = snapshot_master(stream, trainer.parameters());
    compare_snapshots(saved_adapters, restored_adapters, 0.0f,
                      "QLoRA checkpoint adapter round-trip", true);
    check(trainer.global_step() == 2u, "QLoRA checkpoint restores global step");
    check(frozen_base_bits(stream, trainer.parameters()) == base_after,
          "QLoRA checkpoint leaves borrowed frozen base untouched");
    luisa::filesystem::remove_all(directory, ec);
    created.value->reset();
    return true;
}

bool test_fp8_qlora_step(Device &device, Stream &stream, Rng &rng) {
    const auto geometry = hybrid_geometry();
    auto cfg = test_config(16u, ComputePrecision::bf16);
    cfg.lora.enabled = true;
    cfg.lora.rank = 4u;
    cfg.lora.alpha = 8.0f;
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, rng, fixture, false, true)) { return false; }
    auto created = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    if (!status_check(created.status, "FP8 QLoRA create") || !created.ok()) { return false; }
    auto &trainer = **created.value;
    initialize_adapters(stream, trainer.parameters(), rng);
    const auto base_before = frozen_base_bits(stream, trainer.parameters());
    auto batch = make_batch(1u, 16u, static_cast<uint32_t>(geometry.vocab), rng);
    TrainProgress progress;
    if (!status_check(trainer.train_step(batch, &progress), "FP8 QLoRA train_step")) { return false; }
    check(std::isfinite(progress.loss) && std::isfinite(progress.grad_norm),
          "FP8 QLoRA finite loss/grad_norm");
    check(frozen_base_bits(stream, trainer.parameters()) == base_before,
          "FP8 QLoRA frozen base remains 0-ULP unchanged");
    created.value->reset();
    return true;
}

BitSnapshot run_three_step_snapshot(Device &device, Stream &stream, Rng seed,
                                    ComputePrecision precision, bool graph) {
    _putenv_s("QWEN_TRAIN_GRAPH", graph ? "1" : "0");
    const auto geometry = hybrid_geometry();
    auto cfg = test_config(16u, precision);
    cfg.grad_clip = 1.0f;
    Fixture fixture;
    if (!make_fixture(device, stream, geometry, cfg, seed, fixture)) { return {}; }
    auto created = Trainer::create(device, stream, geometry, fixture.weights, cfg);
    status_check(created.status, graph ? "graph parity create graph" : "graph parity create reference");
    if (!created.ok()) { return {}; }
    Rng batch_rng = seed;
    auto batch = make_batch(1u, 16u, static_cast<uint32_t>(geometry.vocab), batch_rng);
    BitSnapshot out;
    for (uint32_t step = 0u; step < 3u; ++step) {
        TrainProgress progress;
        if (!status_check((**created.value).train_step(batch, &progress),
                          graph ? "graph parity graph train_step" : "graph parity reference train_step")) { return {}; }
        for (float value : {progress.loss, progress.lr, progress.grad_norm}) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &value, sizeof(bits));
            out.push_back(bits);
        }
    }
    auto &registry = (**created.value).parameters();
    for (auto &entry : registry.entries()) {
        if (entry.role == QwenTensorRole::token_embd) {
            for (auto &shard : entry.shards) {
                append_bits(stream, shard.master_f32, out);
                append_bits(stream, shard.grad, out);
                append_bits(stream, shard.opt_m1, out);
                append_bits(stream, shard.opt_m2, out);
                append_bits(stream, shard.opt_m1_u8, out);
                append_bits(stream, shard.opt_m2_u8, out);
                append_bits(stream, shard.opt_m1_scales, out);
                append_bits(stream, shard.opt_m2_scales, out);
            }
        } else {
            append_bits(stream, entry.master_f32, out);
            append_bits(stream, entry.grad, out);
            append_bits(stream, entry.opt_m1, out);
            append_bits(stream, entry.opt_m2, out);
            append_bits(stream, entry.opt_m1_u8, out);
            append_bits(stream, entry.opt_m2_u8, out);
            append_bits(stream, entry.opt_m1_scales, out);
            append_bits(stream, entry.opt_m2_scales, out);
        }
        if (entry.compute_w.storage == WeightStorage::f32_dense) { append_bits(stream, entry.compute_w.f32, out); }
        else { append_bits(stream, entry.compute_w.packed, out); }
    }
    created.value->reset();
    return out;
}

void test_graph_bit_exact(Device &device, Stream &stream, Rng &rng) {
    const auto *old = std::getenv("QWEN_TRAIN_GRAPH");
    const luisa::string old_value = old == nullptr ? "" : old;
    for (auto precision : {ComputePrecision::fp32, ComputePrecision::bf16}) {
        auto reference = run_three_step_snapshot(device, stream, rng, precision, false);
        auto actual = run_three_step_snapshot(device, stream, rng, precision, true);
        size_t differing_bytes = reference.size() != actual.size() ? std::max(reference.size(), actual.size()) * 4u : 0u;
        if (reference.size() == actual.size()) {
            for (size_t i = 0u; i < reference.size(); ++i) {
                if (reference[i] != actual[i]) { differing_bytes += 4u; }
            }
        }
        check(differing_bytes == 0u,
              precision == ComputePrecision::fp32 ? "P5 FP32 graph vs non-graph 0 differing bytes" :
                                                   "P5 BF16 graph vs non-graph 0 differing bytes",
              luisa::format("differing_bytes={} words={}", differing_bytes, actual.size()));
    }
    _putenv_s("QWEN_TRAIN_GRAPH", old == nullptr ? "" : old_value.c_str());
}

}// namespace

int main(int argc, char **argv) {
    unbuffered_output();
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr, "usage: %s <backend>\n  backend is explicit: cuda or vk (no fallback).\n", argv[0]);
        return 2;
    }
    Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    if (!device) {
        std::fprintf(stderr, "failed to create device for backend '%s'.\n", argv[1]);
        return 2;
    }
    auto stream = device.create_stream();
    std::printf("Qwen M2 block chain-rule tests; backend: %s\n", device.backend_name().data());
    Rng rng;
    finite_difference_geometry(device, stream, gdn_geometry(), 12u, rng, "one-layer GDN");
    finite_difference_geometry(device, stream, attention_geometry(), 12u, rng, "one-layer full-attention");
    finite_difference_geometry(device, stream, hybrid_geometry(), 16u, rng, "two-layer hybrid");
    test_checkpoint_accum_and_packed(device, stream, rng);
    test_lora_finite_difference(device, stream, rng);
    test_selective_checkpoint_parity(device, stream, rng);
    test_qlora_step_and_checkpoint(device, stream, rng);
    test_fp8_qlora_step(device, stream, rng);
    test_bf16(device, stream, rng);
    test_graph_bit_exact(device, stream, rng);
    test_freeze_and_disable(device, stream, rng);
    return summarize("test_qwen_train_blocks", argv[1]);
}
