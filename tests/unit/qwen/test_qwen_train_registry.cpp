// Test for Qwen training parameter registry.
// This test covers:
// - frozen 4B/mini inventories, HF names, decay masks and A_log conversion
// - aligned arena slabs, requires_grad memory masking and vocab shard bounds

#include "ut/ut.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "train/param_registry.h"

using namespace luisa;
using namespace luisa::qwen;
using namespace luisa::qwen::train;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace
{

Qwen35Geometry mini_geometry()
{
    Qwen35Geometry g;
    g.hidden                  = 256;
    g.layers                  = 2;
    g.ffn                     = 512;
    g.vocab                   = 1024;
    g.q_heads                 = 4;
    g.kv_heads                = 2;
    g.head_dim                = 64;
    g.q_proj_n                = 512;
    g.kv_proj_n               = 128;
    g.o_proj_k                = 256;
    g.rope_dims               = 16;
    g.gdn_qk_heads            = 4;
    g.gdn_v_heads             = 8;
    g.gdn_head_dim            = 32;
    g.gdn_qkv_n               = 512;
    g.gdn_z_n                 = 256;
    g.gdn_gate_n              = 8;
    g.gdn_out_k               = 256;
    g.conv_kernel             = 4;
    g.full_attention_interval = 2;
    return g;
}

} // namespace

static auto test_qwen_train_registry_registration = [] {
    "qwen_train_registry_full_4b_inventory"_test = [] {
        TrainingConfig cfg;
        auto           registry = ParameterRegistry::build_plan(Qwen35Geometry{}, cfg);
        expect(registry.ok()) << registry.status.message;
        if (!registry.ok()) { return; }
        expect(registry.value->entries().size() == 426);
        uint32_t                     embeddings = 0;
        luisa::vector<luisa::string> canonical_names;
        luisa::vector<luisa::string> hf_names;
        for (const auto& entry : registry.value->entries())
        {
            expect(!entry.name.empty());
            expect(!entry.hf_name.empty());
            canonical_names.emplace_back(entry.name);
            hf_names.emplace_back(entry.hf_name);
            expect(entry.is_a_log_param == (entry.role == QwenTensorRole::gdn_a));
            if (entry.role == QwenTensorRole::token_embd)
            {
                ++embeddings;
                expect(entry.dims.size() == 2);
                expect(entry.dims[0] == 2560);
                expect(entry.dims[1] == 248320);
                expect(entry.hf_name == "model.embed_tokens.weight");
                expect(entry.shards.empty());
            }
            const bool matrix = entry.dims.size() == 2 && entry.role != QwenTensorRole::gdn_conv1d;
            expect(entry.apply_weight_decay == matrix) << entry.name;
            expect(entry.apply_weight_decay == qwen_role_apply_weight_decay(entry.role));
        }
        expect(embeddings == 1) << "tied token_embd/LM head must have one registration";
        std::sort(canonical_names.begin(), canonical_names.end());
        std::sort(hf_names.begin(), hf_names.end());
        expect(std::adjacent_find(canonical_names.begin(), canonical_names.end()) == canonical_names.end());
        expect(std::adjacent_find(hf_names.begin(), hf_names.end()) == hf_names.end());
        expect(std::find(hf_names.begin(), hf_names.end(), "lm_head.weight") == hf_names.end());
    };

    "qwen_train_registry_mini_inventory_and_hf_mapping"_test = [] {
        TrainingConfig cfg;
        auto           registry = ParameterRegistry::build_plan(mini_geometry(), cfg);
        expect(registry.ok()) << registry.status.message;
        if (!registry.ok()) { return; }
        expect(registry.value->entries().size() == 27);
        const auto* embedding = registry.value->find("model.embed_tokens.weight");
        expect(embedding != nullptr);
        expect(embedding != nullptr && embedding->name == "token_embd.weight");
        expect(qwen_hf_param_name(QwenTensorRole::output_norm) == "model.norm.weight");
        expect(qwen_hf_param_name(QwenTensorRole::attn_norm, 0) == "model.layers.0.input_layernorm.weight");
        expect(qwen_hf_param_name(QwenTensorRole::post_attention_norm, 0) == "model.layers.0.post_attention_layernorm.weight");
        expect(qwen_hf_param_name(QwenTensorRole::ffn_down, 0) == "model.layers.0.mlp.down_proj.weight");
        expect(qwen_hf_param_name(QwenTensorRole::attn_output, 1) == "model.layers.1.self_attn.o_proj.weight");
        expect(qwen_hf_param_name(QwenTensorRole::attn_q_norm, 1) == "model.layers.1.self_attn.q_norm.weight");
        expect(qwen_hf_param_name(QwenTensorRole::gdn_qkv, 0) == "model.layers.0.linear_attn.in_proj_qkv.weight");
        expect(qwen_hf_param_name(QwenTensorRole::gdn_gate, 0) == "model.layers.0.linear_attn.in_proj_z.weight");
        expect(qwen_hf_param_name(QwenTensorRole::gdn_alpha, 0) == "model.layers.0.linear_attn.in_proj_a.weight");
        expect(qwen_hf_param_name(QwenTensorRole::gdn_beta, 0) == "model.layers.0.linear_attn.in_proj_b.weight");
        expect(qwen_hf_param_name(QwenTensorRole::gdn_conv1d, 0) == "model.layers.0.linear_attn.conv1d.weight");
        expect(qwen_hf_param_name(QwenTensorRole::gdn_a, 0) == "model.layers.0.linear_attn.A_log");
        expect(qwen_hf_param_name(QwenTensorRole::gdn_dt_bias, 0) == "model.layers.0.linear_attn.dt_bias");
        expect(qwen_hf_param_name(QwenTensorRole::gdn_norm, 0) == "model.layers.0.linear_attn.norm.weight");
        expect(std::abs(a_log_to_ssm_a(ssm_a_to_a_log(-2.5f)) + 2.5f) < 1e-6f);
    };

    "qwen_train_registry_arena_alignment_and_vocab_shards"_test = [] {
        TrainingConfig cfg;
        auto           registry = ParameterRegistry::build_plan(Qwen35Geometry{}, cfg);
        expect(registry.ok()) << registry.status.message;
        if (!registry.ok()) { return; }
        const auto& plan = registry.value->plan();
        expect(plan.slab_count() < 64) << plan.slab_count();
        expect(!plan.slabs.empty());
        for (const auto& slab : plan.slabs)
        {
            expect(slab.master_bytes() <= kDefaultMaxParameterSlabBytes);
            expect(slab.grad_bytes() <= kDefaultMaxParameterSlabBytes);
        }
        for (const auto& entry : registry.value->entries())
        {
            const auto& layout = plan.entries[&entry - registry.value->entries().data()];
            expect(layout.elem_count == entry.element_count);
            if (entry.role == QwenTensorRole::token_embd) { continue; }
            expect(layout.slab_index != kNoParameterSlab);
            expect(layout.elem_offset % kParameterAlignmentElements == 0);
            expect(layout.grad_elem_offset % kParameterAlignmentElements == 0);
            expect(layout.opt_m1_elem_offset % kParameterAlignmentElements == 0);
            expect(layout.opt_m2_elem_offset % kParameterAlignmentElements == 0);
        }
        expect(plan.vocab.shards.size() == 4);
        uint64_t next_vocab = 0;
        for (const auto& shard : plan.vocab.shards)
        {
            expect(shard.vocab_offset == next_vocab);
            expect(shard.vocab_count != 0);
            expect(shard.fp32_bytes <= plan.vocab.max_storage_buffer_range);
            expect(shard.fp32_bytes <= static_cast<uint64_t>(INT32_MAX));
            expect(shard.elem_offset == shard.vocab_offset * shard.hidden);
            expect(shard.elem_count == shard.vocab_count * shard.hidden);
            next_vocab += shard.vocab_count;
        }
        expect(next_vocab == 248320);
        expect(!plan_vocab_shards(16, 256, 0).ok());
        expect(!plan_vocab_shards(16, 256, 16 * sizeof(float) - 1).ok());
        auto one_large_row = plan_vocab_shards(1, 300000000);
        expect(one_large_row.ok());
        if (one_large_row.ok()) { expect(one_large_row.value->shards.size() == 1); }
        auto tiny = plan_vocab_shards(17, 8, 64, 3);
        expect(tiny.ok());
        if (tiny.ok())
        {
            expect(tiny.value->shards.size() >= 4); // 17 rows at two rows per shard
            expect(tiny.value->shards.front().vocab_offset == 0);
            expect(tiny.value->shards.back().vocab_offset + tiny.value->shards.back().vocab_count == 17);
        }
    };

    "qwen_train_registry_requires_grad_memory_mask"_test = [] {
        TrainingConfig cfg;
        auto           registry = ParameterRegistry::build_plan(mini_geometry(), cfg);
        expect(registry.ok()) << registry.status.message;
        if (!registry.ok()) { return; }
        expect(registry.value->freeze_all().ok());
        expect(registry.value->plan().trainable_parameter_elements == 0);
        expect(registry.value->plan().grad_fp32_bytes == 0);
        expect(registry.value->plan().optimizer_fp32_bytes == 0);
        for (const auto& layout : registry.value->plan().entries)
        {
            expect(layout.grad_slab_index == kNoParameterSlab);
            expect(layout.opt_m1_slab_index == kNoParameterSlab);
            expect(layout.opt_m2_slab_index == kNoParameterSlab);
        }
        expect(registry.value->unfreeze_layer(0).ok());
        uint64_t expected_elements = 0;
        for (const auto& entry : registry.value->entries())
        {
            expect(entry.requires_grad == (entry.layer == 0));
            if (entry.requires_grad) { expected_elements += entry.element_count; }
        }
        expect(registry.value->plan().trainable_parameter_elements == expected_elements);
        expect(registry.value->plan().grad_fp32_bytes == expected_elements * sizeof(float));
        expect(registry.value->plan().optimizer_fp32_bytes == expected_elements * 2 * sizeof(float));
        expect(registry.value->set_requires_grad("token_embd.weight", true).ok());
        const auto* embedding = registry.value->find("token_embd.weight");
        expect(embedding != nullptr && embedding->requires_grad);
        expect(registry.value->plan().trainable_parameter_elements == expected_elements + embedding->element_count);
        expect(registry.value->set_requires_grad(QwenTensorRole::gdn_a, 0, false).ok());
        expect(!registry.value->set_requires_grad("does.not.exist", true).ok());
    };

    "qwen_train_registry_8bit_frozen_has_zero_optimizer"_test = [] {
        TrainingConfig cfg;
        cfg.optimizer_kind = OptimizerKind::adamw_8bit;
        auto registry      = ParameterRegistry::build_plan(mini_geometry(), cfg);
        expect(registry.ok()) << registry.status.message;
        if (!registry.ok()) { return; }
        expect(registry.value->plan().optimizer_8bit_bytes == registry.value->plan().trainable_parameter_elements * 2);
        expect(registry.value->plan().optimizer_fp32_bytes == 0);
        expect(registry.value->freeze_all().ok());
        expect(registry.value->plan().optimizer_8bit_bytes == 0);
        expect(registry.value->plan().optimizer_scale_fp32_bytes == 0);

        TrainingConfig sgd_cfg;
        sgd_cfg.optimizer_kind       = OptimizerKind::sgd;
        sgd_cfg.sgd.momentum         = 0.9f;
        sgd_cfg.adamw.blockwise_8bit = true; // unrelated AdamW state must not change SGD
        auto sgd                     = ParameterRegistry::build_plan(mini_geometry(), sgd_cfg);
        expect(sgd.ok()) << sgd.status.message;
        if (sgd.ok())
        {
            expect(sgd.value->plan().optimizer_8bit_bytes == 0);
            expect(sgd.value->plan().optimizer_scale_fp32_bytes == 0);
            expect(sgd.value->plan().optimizer_fp32_bytes == sgd.value->plan().trainable_parameter_elements * sizeof(float));
        }
    };
    "qwen_train_registry_lora_zero_master_inventory_and_budget"_test = [] {
        TrainingConfig cfg;
        cfg.lora.enabled = true;
        cfg.lora.rank = 16;
        cfg.lora.alpha = 32.0f;
        cfg.optimizer_kind = OptimizerKind::adamw_8bit;
        auto registry = ParameterRegistry::build_plan(Qwen35Geometry{}, cfg);
        expect(registry.ok()) << registry.status.message;
        if (!registry.ok()) { return; }
        size_t base_count = 0u, lora_count = 0u, trainable_slabs = 0u;
        uint64_t trainable_elements = 0u;
        for (const auto& entry : registry.value->entries()) {
            if (entry.is_lora_param) {
                ++lora_count;
                expect(entry.requires_grad);
                expect(entry.apply_weight_decay);
                expect(entry.dims.size() == 2u);
                expect(entry.hf_name.find(entry.lora_is_b ? ".lora_B.weight" : ".lora_A.weight") != luisa::string::npos);
                trainable_elements += entry.element_count;
                const auto& layout = registry.value->plan().entries[&entry - registry.value->entries().data()];
                expect(layout.slab_index != kNoParameterSlab);
            } else {
                ++base_count;
                expect(!entry.requires_grad);
                if (!entry.is_a_log_param && entry.role != QwenTensorRole::token_embd) {
                    const auto& layout = registry.value->plan().entries[&entry - registry.value->entries().data()];
                    expect(layout.slab_index == kNoParameterSlab) << entry.name;
                }
            }
        }
        expect(base_count == 426u);
        expect(lora_count == 496u);
        expect(registry.value->plan().trainable_parameter_elements == trainable_elements);
        for (const auto& slab : registry.value->plan().slabs) { trainable_slabs += slab.trainable ? 1u : 0u; }
        expect(trainable_slabs == 1u) << "all 496 adapters share one homogeneous FP32 slab";
        const auto& plan = registry.value->plan();
        expect(plan.master_fp32_bytes <= 128ull * 1024ull * 1024ull) << plan.master_fp32_bytes;
        expect(plan.fp32_memory_bytes() + plan.optimizer_8bit_bytes + plan.bf16_compute_bytes + plan.fp32_compute_bytes <= 500ull * 1024ull * 1024ull);
        expect(plan.bf16_compute_bytes == 0u && plan.fp32_compute_bytes == 0u);
        const auto* a = registry.value->lora_a(QwenTensorRole::ffn_gate, 0u);
        const auto* b = registry.value->lora_b(QwenTensorRole::ffn_gate, 0u);
        expect(a != nullptr && b != nullptr);
        if (a != nullptr && b != nullptr) {
            expect(a->dims.size() == 2u && a->dims[0] == 2560u && a->dims[1] == 16u);
            expect(b->dims.size() == 2u && b->dims[0] == 16u && b->dims[1] == 9216u);
            expect(a->hf_name == "model.layers.0.mlp.gate_proj.lora_A.weight");
            expect(b->name.find(".lora_B.weight") != luisa::string::npos);
        }
    };

    "qwen_train_registry_lora_target_mask"_test = [] {
        TrainingConfig cfg;
        cfg.lora.enabled = true;
        cfg.lora.target_mask = kLoraTargetAttn;
        auto registry = ParameterRegistry::build_plan(Qwen35Geometry{}, cfg);
        expect(registry.ok()) << registry.status.message;
        if (!registry.ok()) { return; }
        size_t count = 0u;
        for (const auto& entry : registry.value->entries()) {
            if (!entry.is_lora_param) { continue; }
            ++count;
            const auto role = entry.role;
            expect(role == QwenTensorRole::attn_q || role == QwenTensorRole::attn_k ||
                   role == QwenTensorRole::attn_v || role == QwenTensorRole::attn_output);
        }
        expect(count == 64u); // eight full-attention layers, four projections, A+B
    };
    return 0;
}();

int main(int argc, char* argv[])
{
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char**>(argv)
    );
}
