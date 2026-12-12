#include "train/trainer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <cstring>

#include <luisa/core/clock.h>
#include <luisa/core/stl/optional.h>
#include <luisa/backends/ext/cuda/cuda_graph_ext.h>
#include <luisa/backends/ext/vk_replay_ext.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>

#include "inference/common/command_batch.h"
#include "inference/common/kernels/dsl_ops.h"
#include "train/checkpoint.h"
#include "train/dataset.h"
#include "train/kernels/kernels_act_bwd.h"
#include "train/kernels/kernels_attn_bwd.h"
#include "train/kernels/kernels_embed_bwd.h"
#include "train/kernels/kernels_gdn_bwd.h"
#include "train/kernels/kernels_gemm_bwd.h"
#include "train/kernels/kernels_loss.h"
#include "train/kernels/kernels_norm_bwd.h"
#include "train/kernels/kernels_opt.h"
#include "train/kernels/kernels_rope_bwd.h"
#include "train/kernels/train_attn_executor.h"
#include "train/kernels/train_gdn_executor.h"
#include "train/kernels/train_gemm_executor.h"
#include "train/loss.h"
#include "train/optimizer.h"

namespace luisa::qwen::train {
namespace {

using namespace luisa::compute;

[[nodiscard]] Status invalid(luisa::string message) {
    return Status::error(StatusCode::invalid_argument, std::move(message));
}

[[nodiscard]] constexpr uint32_t ceil_div(uint32_t x, uint32_t d) noexcept {
    return (x + d - 1u) / d;
}

template<typename Kernel>
using ShaderFor = decltype(std::declval<Device &>().compile(std::declval<Kernel>()));

[[nodiscard]] Status validate_geometry(const Qwen35Geometry &g) {
    const uint64_t nonzero[] = {
        g.hidden, g.layers, g.ffn, g.vocab, g.q_heads, g.kv_heads, g.head_dim,
        g.q_proj_n, g.kv_proj_n, g.o_proj_k, g.gdn_qk_heads, g.gdn_v_heads,
        g.gdn_head_dim, g.gdn_qkv_n, g.gdn_z_n, g.gdn_gate_n, g.gdn_out_k,
        g.conv_kernel, g.full_attention_interval};
    for (auto v : nonzero) {
        if (v == 0u || v > UINT32_MAX) {
            return invalid("Qwen training geometry dimensions must be nonzero uint32 values");
        }
    }
    if (g.layers > UINT32_MAX || g.q_heads % g.kv_heads != 0u ||
        g.gdn_v_heads % g.gdn_qk_heads != 0u) {
        return invalid("Qwen training head counts must form integer GQA groups");
    }
    if (g.head_dim > 256u || g.gdn_head_dim > 128u) {
        return Status::error(StatusCode::unsupported,
                             "portable training attention head_dim <= 256 and GDN head_dim <= 128 are required");
    }
    if (g.rope_dims > g.head_dim || (g.rope_dims & 1u) != 0u ||
        !(std::isfinite(g.rope_theta) && g.rope_theta > 0.0) ||
        !(std::isfinite(g.rms_eps) && g.rms_eps > 0.0)) {
        return invalid("Qwen training RoPE/RMS geometry is invalid");
    }
    const auto qk_n = g.gdn_qk_heads * g.gdn_head_dim;
    const auto v_n = g.gdn_v_heads * g.gdn_head_dim;
    if (g.q_proj_n != 2u * g.q_heads * g.head_dim ||
        g.kv_proj_n != g.kv_heads * g.head_dim ||
        g.o_proj_k != g.q_heads * g.head_dim ||
        g.gdn_qkv_n != 2u * qk_n + v_n || g.gdn_z_n != v_n ||
        g.gdn_gate_n != g.gdn_v_heads || g.gdn_out_k != v_n) {
        return invalid("Qwen training derived projection dimensions are inconsistent");
    }
    return Status::success();
}

#define QWEN_TRAIN_CHECK(expr)                         \
    do {                                               \
        if (auto qwen_train_status = (expr);           \
            !qwen_train_status.ok()) {                 \
            return std::move(qwen_train_status);       \
        }                                              \
    } while (false)

}// namespace

struct Trainer::Impl {
    struct LayerWorkspace {
        Buffer<float> h_in;
        Buffer<float> x_norm;
        Buffer<float> h_mid;
        Buffer<float> ffn_norm;
        Buffer<float> h_replay;
        Buffer<float> proj_q;
        Buffer<float> proj_k;
        Buffer<float> proj_v;
        Buffer<float> aux;
        Buffer<float> q;
        Buffer<float> k;
        Buffer<float> v;
        Buffer<float> gate;
        Buffer<float> o_raw;
        Buffer<float> norm_out;
        Buffer<float> conv_u;
        Buffer<float> conv_out;
        Buffer<float> beta;
        Buffer<float> g;
        Buffer<float> rec_out;
        Buffer<float> rstd_q;
        Buffer<float> rstd_k;
        Buffer<float> rstd_norm;
        Buffer<float> lse;
        Buffer<float> chunk_states;
        Buffer<float> final_state;
        Buffer<float> ffn_gate;
        Buffer<float> ffn_up;
        Buffer<float> swiglu;
    };

    struct LayerGradWorkspace {
        Buffer<float> x_norm;
        Buffer<float> h_mid;
        Buffer<float> ffn_norm;
        Buffer<float> proj_q;
        Buffer<float> proj_k;
        Buffer<float> proj_v;
        Buffer<float> aux;
        Buffer<float> q;
        Buffer<float> k;
        Buffer<float> v;
        Buffer<float> gate;
        Buffer<float> o_raw;
        Buffer<float> norm_out;
        Buffer<float> conv_out;
        Buffer<float> beta;
        Buffer<float> g;
        Buffer<float> rec_out;
        Buffer<float> dq_vh;
        Buffer<float> dk_vh;
        Buffer<float> d_initial;
        Buffer<float> row_d;
        Buffer<float> rstd_q;
        Buffer<float> rstd_k;
        Buffer<float> rstd_norm;
        Buffer<float> ffn_gate;
        Buffer<float> ffn_up;
        Buffer<float> swiglu;
    };

    explicit Impl(Trainer &owner) noexcept : _prof{owner._prof} {}
    ~Impl() noexcept { destroy_graphs(); }

    Device *device{nullptr};
    Stream *stream{nullptr};
    Qwen35Geometry geometry{};
    TrainingConfig config{};
    ParameterRegistry registry;
    CrossEntropyLoss ce_loss;
    TrainAttnExecutor attn_executor;
    TrainGdnExecutor gdn_executor;
    TrainGemmExecutor gemm_executor;
    Optimizer optimizer;
    LrScheduler scheduler;
    uint64_t global_step{0u};
    uint32_t accum_index{0u};
    uint32_t capacity{0u};
    uint32_t tokens{0u};
    uint32_t loss_count{0u};
    uint64_t activation_bytes{0u};
    bool fused_opt{true};
    bool graph_capture{true};
    bool full_graph_disabled{false};
    bool skip_layer_flush{false};
    CudaGraphExt *cuda_graph_ext{nullptr};
    VulkanReplayExt *vk_replay_ext{nullptr};
    PinnedMemoryExt *pinned_memory_ext{nullptr};
    struct GraphCache {
        luisa::optional<CudaGraphInstance> cuda_graph;
        luisa::optional<CudaGraphExecInstance> cuda_exec;
        uint64_t vk_graph{0u};
        uint64_t tokens{UINT64_MAX};
        uint64_t epoch{UINT64_MAX};
    };
    GraphCache full_graph;
    GraphCache optimizer_graph;
    uint64_t full_graph_captures{0u};
    uint64_t full_graph_replays{0u};
    uint64_t optimizer_graph_captures{0u};
    uint64_t optimizer_graph_replays{0u};

#if QWEN_TRAIN_ENABLE_PROFILE
    ProfileContext &_prof;
#else
    NoopProfileContext &_prof;
#endif

    ShaderFor<kernels::TrainRmsNormFwdKernel> rms_fwd;
    ShaderFor<kernels::TrainRmsNormDxKernel> rms_dx[2];
    ShaderFor<kernels::TrainRmsNormDwPartialKernel> rms_dw_partial;
    ShaderFor<kernels::TrainNormDwReduceKernel> rms_dw_reduce;
    ShaderFor<kernels::TrainRmsNormDwFusedKernel> rms_dw_fused;
    ShaderFor<kernels::TrainGdnGatedNormFwdKernel> gdn_norm_fwd;
    ShaderFor<kernels::TrainGdnGatedNormDxDzKernel> gdn_norm_dx;
    ShaderFor<kernels::TrainGdnGatedNormDwPartialKernel> gdn_norm_dw_partial;
    ShaderFor<kernels::TrainNormDwReduceKernel> gdn_norm_dw_reduce;
    ShaderFor<kernels::TrainGdnGatedNormDwFusedKernel> gdn_norm_dw_fused;
    ShaderFor<kernels::TrainSwigluSplitFwdKernel> swiglu_fwd;
    ShaderFor<kernels::TrainSwigluSplitBwdKernel> swiglu_bwd;
    ShaderFor<kernels::TrainEmbedFwdKernel> embed_f32;
    ShaderFor<kernels::TrainEmbedBf16FwdKernel> embed_bf16;
    ShaderFor<kernels::TrainEmbedQuantFwdKernel> embed_q8_0;
    ShaderFor<kernels::TrainEmbedQuantFwdKernel> embed_fp8;
    ShaderFor<kernels::TrainScaleF32Kernel> lora_scale;
    ShaderFor<kernels::TrainEmbedInitPairsKernel> embed_init;
    ShaderFor<kernels::TrainEmbedRadixHistogramKernel> embed_hist;
    ShaderFor<kernels::TrainEmbedRadixScanKernel> embed_scan;
    ShaderFor<kernels::TrainEmbedRadixScatterKernel> embed_scatter;
    ShaderFor<kernels::TrainEmbedFindSegmentsKernel> embed_segments;
    ShaderFor<kernels::TrainEmbedSortAndSegmentsSingleBlockKernel> embed_sort_single;
    ShaderFor<kernels::TrainEmbedSegmentedScatterAddKernel> embed_add;
    ShaderFor<kernels::TrainAttnPrepareFwdKernel> attn_prepare_fwd;
    ShaderFor<kernels::TrainAttnPrepareBwdDxKernel> attn_prepare_dx;
    ShaderFor<kernels::TrainAttnPrepareBwdDwPartialKernel> attn_prepare_dw_partial;
    ShaderFor<kernels::TrainAttnPrepareBwdDwReduceKernel> attn_prepare_dw_reduce;
    ShaderFor<kernels::TrainAttnPrepareBwdDwFusedKernel> attn_prepare_dw_fused;
    ShaderFor<kernels::TrainGdnConvFwdKernel> gdn_conv_fwd;
    ShaderFor<kernels::TrainGdnConvDsrcKernel> gdn_conv_dsrc;
    ShaderFor<kernels::TrainGdnConvDwPartialKernel> gdn_conv_dw_partial;
    ShaderFor<kernels::TrainGdnConvDwReduceKernel> gdn_conv_dw_reduce;
    ShaderFor<kernels::TrainGdnConvDwFusedKernel> gdn_conv_dw_fused;
    ShaderFor<kernels::TrainGdnGatesFwdKernel> gdn_gates_fwd;
    ShaderFor<kernels::TrainGdnGatesDaDbKernel> gdn_gates_dadb;
    ShaderFor<kernels::TrainGdnGatesDparamPartialKernel> gdn_gates_partial;
    ShaderFor<kernels::TrainGdnGatesDparamReduceKernel> gdn_gates_reduce;
    ShaderFor<kernels::TrainGdnGatesBwdFusedKernel> gdn_gates_fused;
    ShaderFor<kernels::TrainGdnQkNormFwdKernel> gdn_qk_fwd;
    ShaderFor<kernels::TrainGdnQkNormBwdKernel> gdn_qk_bwd;
    ShaderFor<kernels::TrainZeroF32Kernel> zero_f32;

    Buffer<int32_t> input_ids;
    Buffer<int32_t> labels;
    Buffer<int32_t> positions;
    Buffer<int32_t> doc_ids;
    Buffer<int32_t> pinned_inputs[4];
    size_t pinned_input_capacity{0u};
    bool inputs_pending_sync{false};
    Buffer<float> pinned_readback;
    Buffer<float> loss_slots;
    Buffer<float> dummy_f32;
    Buffer<float> lora_mid;
    Buffer<float> lora_dmid;
    Buffer<float> initial_state;
    Buffer<float> final_norm;
    Buffer<float> final_input;
    Buffer<float> rstd_final;
    Buffer<float> d_h[2];
    Buffer<float> norm_partial[2];
    Buffer<float> conv_partial;
    Buffer<float> gate_partial;
    Buffer<float> discard_dw[2];
    Buffer<float> scratch_s_dec;
    Buffer<float> scratch_ds;
    Buffer<uint32_t> keys[2];
    Buffer<uint32_t> vals[2];
    Buffer<uint32_t> hist;
    Buffer<uint32_t> prefix;
    Buffer<uint32_t> seg_starts;
    Buffer<uint32_t> seg_ends;
    Buffer<uint32_t> seg_tokens;
    Buffer<uint32_t> seg_ids;
    Buffer<uint32_t> num_segments;

    luisa::vector<Buffer<float>> h_boundaries;
    luisa::vector<LayerWorkspace> layer_workspaces;
    luisa::vector<uint8_t> selective_keep;
    LayerWorkspace shared_workspace;
    LayerGradWorkspace grad;

    void destroy_graph(GraphCache &cache) noexcept {
        const bool occupied = cache.cuda_graph.has_value() || cache.cuda_exec.has_value() || cache.vk_graph != 0u;
        if (occupied && stream != nullptr) { stream->synchronize(); }
        cache.cuda_exec.reset();
        cache.cuda_graph.reset();
        if (cache.vk_graph != 0u && vk_replay_ext != nullptr) {
            const auto status = vk_replay_ext->destroy(cache.vk_graph);
            if (status != VulkanReplayStatus::SUCCESS) {
                LUISA_WARNING("qwen train: Vulkan replay destroy failed ({})", vulkan_replay_status_name(status));
            }
        }
        cache.vk_graph = 0u;
        cache.tokens = UINT64_MAX;
        cache.epoch = UINT64_MAX;
    }
    void destroy_graphs() noexcept {
        destroy_graph(full_graph);
        destroy_graph(optimizer_graph);
    }
    [[nodiscard]] Status replay_graph(GraphCache &cache, uint32_t graph_tokens,
                                      uint64_t epoch, bool &used, bool full) noexcept {
        used = false;
        if (cache.tokens != graph_tokens || cache.epoch != epoch) {
            destroy_graph(cache);
            return Status::success();
        }
        if (cache.cuda_exec.has_value()) {
            cuda_graph_ext->launch(cache.cuda_exec->handle().handle, stream->handle());
            used = true;
            if (full) { ++full_graph_replays; } else { ++optimizer_graph_replays; }
            return Status::success();
        }
        if (cache.vk_graph != 0u) {
            auto submission = vk_replay_ext->replay(cache.vk_graph);
            if (submission.status != VulkanReplayStatus::SUCCESS) {
                return Status::error(StatusCode::unsupported,
                                     luisa::format("qwen train Vulkan replay failed ({})",
                                                   vulkan_replay_status_name(submission.status)),
                                     submission.message);
            }
            used = true;
            if (full) { ++full_graph_replays; } else { ++optimizer_graph_replays; }
        }
        return Status::success();
    }
    [[nodiscard]] Status capture_or_submit(GraphCache &cache, QwenCommandBatch &batch,
                                           uint32_t graph_tokens, uint64_t epoch,
                                           bool full, bool &captured) {
        captured = false;
        auto list = batch.take_commands();
        if (list.empty()) { return invalid("cannot capture or submit an empty training graph"); }
        bool has_custom = false;
        for (const auto &command : list.commands()) {
            has_custom |= command->tag() == Command::Tag::ECustomCommand;
        }
        if (has_custom || (cuda_graph_ext == nullptr && vk_replay_ext == nullptr)) {
            *stream << list.commit();
            return Status::success();
        }
        if (cuda_graph_ext != nullptr) {
            auto graph = cuda_graph_ext->create_graph(std::move(list.commit()).command_list());
            if (graph.handle().handle == CudaGraphExt::invalid_handle) {
                return Status::error(StatusCode::unsupported, "CUDA training graph creation failed");
            }
            auto exec = cuda_graph_ext->instantiate(graph.handle().handle);
            if (exec.handle().handle == CudaGraphExt::invalid_handle) {
                return Status::error(StatusCode::unsupported, "CUDA training graph instantiation failed");
            }
            cache.cuda_graph.emplace(std::move(graph));
            cache.cuda_exec.emplace(std::move(exec));
            cuda_graph_ext->upload(cache.cuda_exec->handle().handle, stream->handle());
            cuda_graph_ext->launch(cache.cuda_exec->handle().handle, stream->handle());
        } else {
            auto recording = vk_replay_ext->record(stream->handle(), std::move(list));
            if (recording.status != VulkanReplayStatus::SUCCESS) {
                luisa::string detail = luisa::format("{}", vulkan_replay_reject_reason_name(recording.reason));
                return Status::error(StatusCode::unsupported,
                                     luisa::format("qwen train Vulkan replay recording failed ({})",
                                                   vulkan_replay_status_name(recording.status)),
                                     detail);
            }
            cache.vk_graph = recording.handle;
            auto submission = vk_replay_ext->replay(cache.vk_graph);
            if (submission.status != VulkanReplayStatus::SUCCESS) {
                return Status::error(StatusCode::unsupported, "initial Vulkan training replay failed", submission.message);
            }
        }
        cache.tokens = graph_tokens;
        cache.epoch = epoch;
        captured = true;
        if (full) { ++full_graph_captures; } else { ++optimizer_graph_captures; }
        LUISA_INFO("qwen train: captured {} {} graph (tokens={}, epoch={})",
                   full ? "full-step" : "optimizer", cuda_graph_ext != nullptr ? "CUDA" : "Vulkan",
                   graph_tokens, epoch);
        return Status::success();
    }

    [[nodiscard]] ParamEntry *param(QwenTensorRole role, uint64_t layer) noexcept {
        for (auto &entry : registry.entries()) {
            if (!entry.is_lora_param && entry.role == role && entry.layer == layer) { return &entry; }
        }
        return nullptr;
    }
    [[nodiscard]] const ParamEntry *param(QwenTensorRole role, uint64_t layer) const noexcept {
        for (const auto &entry : registry.entries()) {
            if (!entry.is_lora_param && entry.role == role && entry.layer == layer) { return &entry; }
        }
        return nullptr;
    }

    [[nodiscard]] bool layer_selective_keep_pre_ffn(uint32_t layer) const noexcept {
        return config.grad_checkpointing && config.selective_checkpointing &&
               layer < selective_keep.size() && selective_keep[layer] != 0u;
    }

    [[nodiscard]] Status compile_kernels() {
        auto &d = *device;
        for (uint32_t r = 0u; r < 2u; ++r) {
            rms_dx[r] = d.compile(kernels::make_rmsnorm_dx_bwd_kernel(r != 0u));
        }
        rms_fwd = d.compile(kernels::make_rmsnorm_train_fwd_kernel());
        rms_dw_partial = d.compile(kernels::make_rmsnorm_dw_partial_kernel());
        rms_dw_reduce = d.compile(kernels::make_rmsnorm_dw_reduce_kernel());
        gdn_norm_fwd = d.compile(kernels::make_gdn_gated_norm_train_fwd_kernel());
        gdn_norm_dx = d.compile(kernels::make_gdn_gated_norm_bwd_dx_dz_kernel());
        gdn_norm_dw_partial = d.compile(kernels::make_gdn_gated_norm_bwd_dw_partial_kernel());
        gdn_norm_dw_reduce = d.compile(kernels::make_gdn_gated_norm_bwd_dw_reduce_kernel());
        swiglu_fwd = d.compile(kernels::make_swiglu_split_train_fwd_kernel());
        swiglu_bwd = d.compile(kernels::make_swiglu_split_bwd_kernel());
        embed_f32 = d.compile(kernels::make_embed_f32_fwd_kernel());
        embed_bf16 = d.compile(kernels::make_embed_bf16_fwd_kernel());
        embed_q8_0 = d.compile(kernels::make_embed_q8_0_fwd_kernel());
        embed_fp8 = d.compile(kernels::make_embed_fp8_fwd_kernel());
        lora_scale = d.compile(kernels::make_scale_f32_kernel());
        embed_init = d.compile(kernels::make_embed_init_pairs_kernel());
        embed_hist = d.compile(kernels::make_embed_radix_histogram_kernel());
        embed_scan = d.compile(kernels::make_embed_radix_scan_kernel());
        embed_scatter = d.compile(kernels::make_embed_radix_scatter_kernel());
        embed_segments = d.compile(kernels::make_embed_find_segments_kernel());
        embed_add = d.compile(kernels::make_embed_segmented_scatter_add_kernel());
        attn_prepare_fwd = d.compile(kernels::make_attn_prepare_train_fwd_kernel());
        attn_prepare_dx = d.compile(kernels::make_attn_prepare_bwd_dx_kernel());
        attn_prepare_dw_partial = d.compile(kernels::make_attn_prepare_bwd_dw_partial_kernel());
        attn_prepare_dw_reduce = d.compile(kernels::make_attn_prepare_bwd_dw_reduce_kernel());
        gdn_conv_fwd = d.compile(kernels::make_gdn_conv1d_train_fwd_kernel());
        gdn_conv_dsrc = d.compile(kernels::make_gdn_conv1d_bwd_dsrc_kernel());
        gdn_conv_dw_partial = d.compile(kernels::make_gdn_conv1d_bwd_dw_partial_kernel());
        gdn_conv_dw_reduce = d.compile(kernels::make_gdn_conv1d_bwd_dw_reduce_kernel());
        gdn_gates_fwd = d.compile(kernels::make_gdn_gates_train_fwd_kernel());
        gdn_gates_dadb = d.compile(kernels::make_gdn_gates_bwd_da_db_kernel());
        gdn_gates_partial = d.compile(kernels::make_gdn_gates_bwd_dparam_partial_kernel());
        gdn_gates_reduce = d.compile(kernels::make_gdn_gates_bwd_dparam_reduce_kernel());
        gdn_qk_fwd = d.compile(kernels::make_gdn_qk_norm_train_fwd_kernel());
        gdn_qk_bwd = d.compile(kernels::make_gdn_qk_norm_bwd_kernel());
        zero_f32 = d.compile(kernels::make_zero_f32_kernel());
        if (fused_opt) {
            rms_dw_fused = d.compile(kernels::make_rmsnorm_dw_fused_kernel());
            gdn_norm_dw_fused = d.compile(kernels::make_gdn_gated_norm_bwd_dw_fused_kernel());
            embed_sort_single = d.compile(kernels::make_embed_sort_and_segments_single_block_kernel());
            attn_prepare_dw_fused = d.compile(kernels::make_attn_prepare_bwd_dw_fused_kernel());
            gdn_conv_dw_fused = d.compile(kernels::make_gdn_conv1d_bwd_dw_fused_kernel());
            gdn_gates_fused = d.compile(kernels::make_gdn_gates_bwd_fused_kernel());
        }
        QWEN_TRAIN_CHECK(attn_executor.create(d));
        QWEN_TRAIN_CHECK(gdn_executor.create(d));
        QWEN_TRAIN_CHECK(gemm_executor.create(d));
        QWEN_TRAIN_CHECK(ce_loss.create(d));
        ce_loss.set_gemm_hooks(gemm_executor.make_lm_head_hooks(config.precision.compute));
        QWEN_TRAIN_CHECK(optimizer.create(d, *stream, config));
        return Status::success();
    }

    template<typename Dispatch>
    [[nodiscard]] Status dispatch(QwenCommandBatch &batch, uint64_t thread_count,
                                  uint32_t block, luisa::string_view tag, uint32_t layer,
                                  uint64_t flops, uint64_t bytes, Dispatch &&make_command) {
        if (thread_count == 0u) { return Status::success(); }
        auto plan = dsl::plan_qwen_threads(thread_count, block);
        if (!plan.ok()) { return std::move(plan.status); }
        QWEN_PROF_GPU_DISPATCH(_prof, batch, tag, layer, flops, bytes,
                               make_command(plan.value->total_x, plan.value->total_y));
        return Status::success();
    }

    [[nodiscard]] Buffer<float> buffer_f32(uint64_t count) {
        const auto actual = std::max<uint64_t>(count, 1u);
        activation_bytes += actual * sizeof(float);
        return device->create_buffer<float>(static_cast<size_t>(actual));
    }
    [[nodiscard]] Buffer<int32_t> buffer_i32(uint64_t count) {
        const auto actual = std::max<uint64_t>(count, 1u);
        activation_bytes += actual * sizeof(int32_t);
        return device->create_buffer<int32_t>(static_cast<size_t>(actual));
    }
    [[nodiscard]] Buffer<uint32_t> buffer_u32(uint64_t count) {
        const auto actual = std::max<uint64_t>(count, 1u);
        activation_bytes += actual * sizeof(uint32_t);
        return device->create_buffer<uint32_t>(static_cast<size_t>(actual));
    }

    [[nodiscard]] Status allocate_workspace(LayerWorkspace &w, uint32_t m,
                                            bool attention, bool gdn, bool save_input,
                                            bool replay_output, bool with_ffn = true) {
        const auto H = static_cast<uint32_t>(geometry.hidden);
        const auto F = static_cast<uint32_t>(geometry.ffn);
        w.x_norm = buffer_f32(static_cast<uint64_t>(m) * H);
        w.h_mid = buffer_f32(static_cast<uint64_t>(m) * H);
        w.ffn_norm = buffer_f32(static_cast<uint64_t>(m) * H);
        if (with_ffn) {
            w.ffn_gate = buffer_f32(static_cast<uint64_t>(m) * F);
            w.ffn_up = buffer_f32(static_cast<uint64_t>(m) * F);
            w.swiglu = buffer_f32(static_cast<uint64_t>(m) * F);
        }
        if (save_input) { w.h_in = buffer_f32(static_cast<uint64_t>(m) * H); }
        if (replay_output) { w.h_replay = buffer_f32(static_cast<uint64_t>(m) * H); }
        if (attention) {
            const auto qp = static_cast<uint32_t>(geometry.q_proj_n);
            const auto kp = static_cast<uint32_t>(geometry.kv_proj_n);
            const auto qn = static_cast<uint32_t>(geometry.o_proj_k);
            if (!gdn) {
                w.proj_q = buffer_f32(static_cast<uint64_t>(m) * qp);
                w.proj_k = buffer_f32(static_cast<uint64_t>(m) * kp);
                w.proj_v = buffer_f32(static_cast<uint64_t>(m) * kp);
                w.q = buffer_f32(static_cast<uint64_t>(m) * qn);
                w.k = buffer_f32(static_cast<uint64_t>(m) * kp);
                w.v = buffer_f32(static_cast<uint64_t>(m) * kp);
                w.norm_out = buffer_f32(static_cast<uint64_t>(m) * qn);
            }
            w.gate = buffer_f32(static_cast<uint64_t>(m) * qn);
            w.o_raw = buffer_f32(static_cast<uint64_t>(m) * qn);
            w.rstd_q = buffer_f32(static_cast<uint64_t>(m) * geometry.q_heads);
            w.rstd_k = buffer_f32(static_cast<uint64_t>(m) * geometry.kv_heads);
            w.lse = buffer_f32(static_cast<uint64_t>(m) * geometry.q_heads);
        }
        if (gdn) {
            const auto qkv = static_cast<uint32_t>(geometry.gdn_qkv_n);
            const auto vn = static_cast<uint32_t>(geometry.gdn_out_k);
            const auto qkn = static_cast<uint32_t>(geometry.gdn_qk_heads * geometry.gdn_head_dim);
            const auto gh = static_cast<uint32_t>(geometry.gdn_gate_n);
            const auto state = geometry.gdn_v_heads * geometry.gdn_head_dim * geometry.gdn_head_dim;
            const auto chunks = ceil_div(m, TrainGdnExecutor::chunk_size());
            w.proj_q = buffer_f32(static_cast<uint64_t>(m) *
                                  (attention ? std::max<uint64_t>(qkv, geometry.q_proj_n) : qkv));
            w.proj_k = buffer_f32(static_cast<uint64_t>(m) *
                                  (attention ? std::max<uint64_t>(vn, geometry.kv_proj_n) : vn));
            w.proj_v = buffer_f32(static_cast<uint64_t>(m) *
                                  (attention ? std::max<uint64_t>(gh, geometry.kv_proj_n) : gh));
            w.aux = buffer_f32(static_cast<uint64_t>(m) * gh);
            w.q = buffer_f32(static_cast<uint64_t>(m) *
                             (attention ? std::max<uint64_t>(qkn, geometry.o_proj_k) : qkn));
            w.k = buffer_f32(static_cast<uint64_t>(m) *
                             (attention ? std::max<uint64_t>(qkn, geometry.kv_proj_n) : qkn));
            w.v = buffer_f32(static_cast<uint64_t>(m) *
                             (attention ? std::max<uint64_t>(vn, geometry.kv_proj_n) : vn));
            w.conv_u = buffer_f32(static_cast<uint64_t>(m) * qkv);
            w.conv_out = buffer_f32(static_cast<uint64_t>(m) * qkv);
            w.beta = buffer_f32(static_cast<uint64_t>(m) * gh);
            w.g = buffer_f32(static_cast<uint64_t>(m) * gh);
            w.rec_out = buffer_f32(static_cast<uint64_t>(m) * vn);
            w.norm_out = buffer_f32(static_cast<uint64_t>(m) *
                                    (attention ? std::max<uint64_t>(vn, geometry.o_proj_k) : vn));
            w.rstd_norm = buffer_f32(static_cast<uint64_t>(m) * geometry.gdn_v_heads);
            w.chunk_states = buffer_f32(static_cast<uint64_t>(chunks) * state);
            w.final_state = buffer_f32(state);
        }
        return Status::success();
    }

    [[nodiscard]] Status allocate_grad(uint32_t m) {
        const auto H = static_cast<uint32_t>(geometry.hidden);
        const auto F = static_cast<uint32_t>(geometry.ffn);
        const auto qp = static_cast<uint32_t>(std::max<uint64_t>(geometry.q_proj_n, geometry.gdn_qkv_n));
        const auto kp = static_cast<uint32_t>(std::max<uint64_t>(geometry.kv_proj_n, geometry.gdn_z_n));
        const auto vp = static_cast<uint32_t>(std::max<uint64_t>(geometry.kv_proj_n, geometry.gdn_gate_n));
        const auto qn = static_cast<uint32_t>(std::max<uint64_t>(geometry.o_proj_k,
                                                                  geometry.gdn_qk_heads * geometry.gdn_head_dim));
        const auto kn = static_cast<uint32_t>(std::max<uint64_t>(geometry.kv_proj_n,
                                                                  geometry.gdn_qk_heads * geometry.gdn_head_dim));
        const auto vn = static_cast<uint32_t>(std::max<uint64_t>(geometry.kv_proj_n, geometry.gdn_out_k));
        const auto on = static_cast<uint32_t>(std::max<uint64_t>(geometry.o_proj_k, geometry.gdn_out_k));
        const auto gh = static_cast<uint32_t>(geometry.gdn_gate_n);
        const auto state = geometry.gdn_v_heads * geometry.gdn_head_dim * geometry.gdn_head_dim;
        grad.x_norm = buffer_f32(static_cast<uint64_t>(m) * H);
        grad.h_mid = buffer_f32(static_cast<uint64_t>(m) * H);
        grad.ffn_norm = buffer_f32(static_cast<uint64_t>(m) * H);
        grad.proj_q = buffer_f32(static_cast<uint64_t>(m) * qp);
        grad.proj_k = buffer_f32(static_cast<uint64_t>(m) * kp);
        grad.proj_v = buffer_f32(static_cast<uint64_t>(m) * vp);
        grad.aux = buffer_f32(static_cast<uint64_t>(m) * gh);
        grad.q = buffer_f32(static_cast<uint64_t>(m) * qn);
        grad.k = buffer_f32(static_cast<uint64_t>(m) * kn);
        grad.v = buffer_f32(static_cast<uint64_t>(m) * vn);
        grad.gate = buffer_f32(static_cast<uint64_t>(m) * geometry.o_proj_k);
        grad.o_raw = buffer_f32(static_cast<uint64_t>(m) * geometry.o_proj_k);
        grad.norm_out = buffer_f32(static_cast<uint64_t>(m) * on);
        grad.conv_out = buffer_f32(static_cast<uint64_t>(m) * geometry.gdn_qkv_n);
        grad.beta = buffer_f32(static_cast<uint64_t>(m) * gh);
        grad.g = buffer_f32(static_cast<uint64_t>(m) * gh);
        grad.rec_out = buffer_f32(static_cast<uint64_t>(m) * geometry.gdn_out_k);
        grad.dq_vh = buffer_f32(static_cast<uint64_t>(m) * geometry.gdn_out_k);
        grad.dk_vh = buffer_f32(static_cast<uint64_t>(m) * geometry.gdn_out_k);
        grad.d_initial = buffer_f32(state);
        grad.row_d = buffer_f32(static_cast<uint64_t>(m) * geometry.q_heads);
        grad.rstd_q = buffer_f32(static_cast<uint64_t>(m) * geometry.q_heads);
        grad.rstd_k = buffer_f32(static_cast<uint64_t>(m) * geometry.kv_heads);
        grad.rstd_norm = buffer_f32(static_cast<uint64_t>(m) * std::max<uint64_t>(1u, geometry.gdn_v_heads));
        grad.ffn_gate = buffer_f32(static_cast<uint64_t>(m) * F);
        grad.ffn_up = buffer_f32(static_cast<uint64_t>(m) * F);
        grad.swiglu = buffer_f32(static_cast<uint64_t>(m) * F);
        return Status::success();
    }

    [[nodiscard]] Status ensure_capacity(uint32_t m) {
        if (m == 0u) { return invalid("TokenBatch must contain at least one token"); }
        if (m <= capacity) {
            if (tokens != m) { destroy_graph(full_graph); }
            tokens = m;
            return Status::success();
        }
        destroy_graphs();
        *stream << synchronize();
        inputs_pending_sync = false;
        optimizer.mark_synced();
        activation_bytes = 0u;
        const auto H = static_cast<uint32_t>(geometry.hidden);
        input_ids = buffer_i32(m);
        labels = buffer_i32(m);
        positions = buffer_i32(m);
        doc_ids = buffer_i32(m);
        pinned_input_capacity = 0u;
        if (pinned_memory_ext != nullptr) {
            PinnedMemoryOption option;
            option.write_combined = true;
            for (auto &pinned : pinned_inputs) { pinned = pinned_memory_ext->allocate_pinned_memory<int32_t>(m, option); }
            if (std::all_of(std::begin(pinned_inputs), std::end(pinned_inputs),
                            [](const auto &pinned) { return static_cast<bool>(pinned); })) {
                pinned_input_capacity = m;
            } else {
                for (auto &pinned : pinned_inputs) { pinned = Buffer<int32_t>{}; }
            }
        }
        final_norm = buffer_f32(static_cast<uint64_t>(m) * H);
        final_input = buffer_f32(static_cast<uint64_t>(m) * H);
        rstd_final = buffer_f32(m);
        d_h[0] = buffer_f32(static_cast<uint64_t>(m) * H);
        d_h[1] = buffer_f32(static_cast<uint64_t>(m) * H);
        dummy_f32 = buffer_f32(1u);
        if (config.lora.enabled) {
            const auto adapter_elements = static_cast<uint64_t>(m) * config.lora.rank;
            lora_mid = buffer_f32(adapter_elements);
            lora_dmid = buffer_f32(adapter_elements);
        }
        const auto state = geometry.gdn_v_heads * geometry.gdn_head_dim * geometry.gdn_head_dim;
        initial_state = buffer_f32(state);
        luisa::vector<float> zeros(static_cast<size_t>(state), 0.0f);
        *stream << initial_state.copy_from(luisa::span<const float>{zeros}) << synchronize();
        const auto max_norm_rows = static_cast<uint64_t>(m) *
                                   std::max<uint64_t>(geometry.gdn_v_heads,
                                                      std::max<uint64_t>(geometry.q_heads, geometry.kv_heads));
        const auto norm_blocks = ceil_div(static_cast<uint32_t>(max_norm_rows), 16u);
        const auto norm_dim = std::max<uint64_t>(geometry.hidden,
                                                 std::max<uint64_t>(geometry.head_dim, geometry.gdn_head_dim));
        norm_partial[0] = buffer_f32(static_cast<uint64_t>(norm_blocks) * norm_dim);
        norm_partial[1] = buffer_f32(static_cast<uint64_t>(norm_blocks) * norm_dim);
        const auto row_blocks = ceil_div(m, 16u);
        conv_partial = buffer_f32(static_cast<uint64_t>(row_blocks) * geometry.gdn_qkv_n * geometry.conv_kernel);
        gate_partial = buffer_f32(static_cast<uint64_t>(row_blocks) * 2u * geometry.gdn_gate_n);
        discard_dw[0] = buffer_f32(std::max<uint64_t>(geometry.head_dim, geometry.gdn_v_heads));
        discard_dw[1] = buffer_f32(std::max<uint64_t>(geometry.head_dim, geometry.gdn_v_heads));
        // Native WY/UT owns dS_chunks and all replay scratch internally. Keep
        // the full recurrent allocation only when it can actually be dispatched.
        const bool native_gdn = gdn_executor.native_available() && geometry.gdn_head_dim == kernels::native_gdn_head_dim;
        scratch_s_dec = native_gdn ? buffer_f32(1u) :
            buffer_f32(static_cast<uint64_t>(geometry.gdn_v_heads) * TrainGdnExecutor::chunk_size() *
                       geometry.gdn_head_dim * geometry.gdn_head_dim);
        scratch_ds = native_gdn ? buffer_f32(1u) : buffer_f32(state);
        for (auto &b : keys) { b = buffer_u32(m); }
        for (auto &b : vals) { b = buffer_u32(m); }
        hist = buffer_u32(static_cast<uint64_t>(ceil_div(m, 256u)) * 16u);
        prefix = buffer_u32(static_cast<uint64_t>(ceil_div(m, 256u)) * 16u);
        seg_starts = buffer_u32(m);
        seg_ends = buffer_u32(m);
        seg_tokens = buffer_u32(m);
        seg_ids = buffer_u32(m);
        num_segments = buffer_u32(1u);
        QWEN_TRAIN_CHECK(allocate_grad(m));
        h_boundaries.clear();
        layer_workspaces.clear();
        if (config.grad_checkpointing) {
            h_boundaries.reserve(static_cast<size_t>(geometry.layers));
            for (uint64_t l = 0u; l < geometry.layers; ++l) {
                h_boundaries.emplace_back(buffer_f32(static_cast<uint64_t>(m) * H));
            }
            QWEN_TRAIN_CHECK(allocate_workspace(shared_workspace, m, true, true, false, true));
            selective_keep.assign(static_cast<size_t>(geometry.layers), 0u);
            if (config.selective_checkpointing) {
                // Retain complete pre-FFN workspaces for as many full-attention
                // layers as fit a 1.25 GiB envelope (below the 1.6 GiB hard cap).
                // At 4B this selects 8 layers at S=1024 and 4 at S=2048.
                constexpr uint64_t budget = 1280ull * 1024ull * 1024ull;
                uint64_t used = 0u;
                layer_workspaces.resize(static_cast<size_t>(geometry.layers));
                for (uint32_t l = 0u; l < geometry.layers; ++l) {
                    if (!is_full_attention_layer(geometry, l)) { continue; }
                    LayerWorkspace candidate;
                    const auto before = activation_bytes;
                    QWEN_TRAIN_CHECK(allocate_workspace(candidate, m, true, false, false, false, false));
                    const auto cost = activation_bytes - before;
                    if (used + cost <= budget) {
                        selective_keep[l] = 1u;
                        used += cost;
                        layer_workspaces[l] = std::move(candidate);
                    } else {
                        activation_bytes = before;
                    }
                }
                LUISA_INFO("qwen train: selective checkpoint retains {} full-attention pre-FFN workspaces ({} MiB)",
                           std::count(selective_keep.begin(), selective_keep.end(), static_cast<uint8_t>(1u)),
                           used / (1024ull * 1024ull));
            }
        } else {
            layer_workspaces.reserve(static_cast<size_t>(geometry.layers));
            for (uint64_t l = 0u; l < geometry.layers; ++l) {
                LayerWorkspace w;
                QWEN_TRAIN_CHECK(allocate_workspace(w, m, is_full_attention_layer(geometry, l),
                                                    !is_full_attention_layer(geometry, l), true, false));
                layer_workspaces.emplace_back(std::move(w));
            }
        }
        capacity = m;
        tokens = m;
        QWEN_PROF_MEM_SAMPLE(_prof, "activation_resize", activation_bytes);
        QWEN_TRAIN_CHECK(ce_loss.prepare_chunked_lm_head(
            *stream, tokens, static_cast<uint32_t>(geometry.vocab),
            CrossEntropyLoss::recommend_chunk_rows(tokens, static_cast<uint32_t>(geometry.vocab))));
        return Status::success();
    }

    [[nodiscard]] Status upload_batch(const TokenBatch &batch) {
        uint64_t total = 0u;
        if (!checked_mul(batch.batch_size, batch.seq_len, total) || total == 0u || total > UINT32_MAX) {
            return invalid("TokenBatch batch_size*seq_len must be a nonzero uint32 token count");
        }
        if (batch.input_ids.size() != total || batch.labels.size() != total ||
            (!batch.position_ids.empty() && batch.position_ids.size() != total) ||
            (!batch.doc_ids.empty() && batch.doc_ids.size() != total)) {
            return invalid("TokenBatch tensor extents must equal batch_size*seq_len");
        }
        luisa::vector<int32_t> auto_positions;
        luisa::vector<int32_t> auto_docs;
        if (batch.position_ids.empty()) {
            auto_positions.resize(static_cast<size_t>(total));
            for (uint32_t b = 0u; b < batch.batch_size; ++b) {
                for (uint32_t s = 0u; s < batch.seq_len; ++s) {
                    auto_positions[static_cast<size_t>(b) * batch.seq_len + s] = static_cast<int32_t>(s);
                }
            }
        }
        if (batch.doc_ids.empty()) {
            auto_docs.resize(static_cast<size_t>(total));
            for (uint32_t b = 0u; b < batch.batch_size; ++b) {
                for (uint32_t s = 0u; s < batch.seq_len; ++s) {
                    auto_docs[static_cast<size_t>(b) * batch.seq_len + s] = static_cast<int32_t>(b);
                }
            }
        }
        const auto &pos = batch.position_ids.empty() ? auto_positions : batch.position_ids;
        const auto &docs = batch.doc_ids.empty() ? auto_docs : batch.doc_ids;
        for (size_t i = 0u; i < static_cast<size_t>(total); ++i) {
            if (batch.input_ids[i] < 0 || static_cast<uint64_t>(batch.input_ids[i]) >= geometry.vocab) {
                return invalid("TokenBatch input token is outside the model vocabulary");
            }
            if (batch.labels[i] != config.ignore_index &&
                (batch.labels[i] < 0 || static_cast<uint64_t>(batch.labels[i]) >= geometry.vocab)) {
                return invalid("TokenBatch label must be ignore_index or a vocabulary index");
            }
            if (pos[i] < 0) { return invalid("TokenBatch positions must be nonnegative"); }
        }
        QWEN_TRAIN_CHECK(ensure_capacity(static_cast<uint32_t>(total)));
        if (pinned_input_capacity >= total) {
            if (inputs_pending_sync) {
                *stream << synchronize();
                inputs_pending_sync = false;
                optimizer.mark_synced();
            }
            const size_t bytes = static_cast<size_t>(total) * sizeof(int32_t);
            std::memcpy(pinned_inputs[0].native_handle(), batch.input_ids.data(), bytes);
            std::memcpy(pinned_inputs[1].native_handle(), batch.labels.data(), bytes);
            std::memcpy(pinned_inputs[2].native_handle(), pos.data(), bytes);
            std::memcpy(pinned_inputs[3].native_handle(), docs.data(), bytes);
            for (auto &pinned : pinned_inputs) { pinned_memory_ext->flush_range(pinned.handle(), 0u, bytes); }
            *stream << pinned_inputs[0].view(0u, static_cast<size_t>(total)).copy_to(input_ids.view(0u, static_cast<size_t>(total)))
                    << pinned_inputs[1].view(0u, static_cast<size_t>(total)).copy_to(labels.view(0u, static_cast<size_t>(total)))
                    << pinned_inputs[2].view(0u, static_cast<size_t>(total)).copy_to(positions.view(0u, static_cast<size_t>(total)))
                    << pinned_inputs[3].view(0u, static_cast<size_t>(total)).copy_to(doc_ids.view(0u, static_cast<size_t>(total)));
            inputs_pending_sync = true;
        } else {
            *stream << input_ids.copy_from(luisa::span<const int32_t>{batch.input_ids})
                    << labels.copy_from(luisa::span<const int32_t>{batch.labels})
                    << positions.copy_from(luisa::span<const int32_t>{pos})
                    << doc_ids.copy_from(luisa::span<const int32_t>{docs})
                    << synchronize();
        }
        return Status::success();
    }

    [[nodiscard]] Status scale_lora(QwenCommandBatch &batch, BufferView<float> values,
                                    uint32_t count, luisa::string_view tag, uint32_t layer) {
        const float scale = config.lora.alpha / static_cast<float>(config.lora.rank);
        return dispatch(batch, count, 256u, tag, layer, 0u,
                        static_cast<uint64_t>(count) * sizeof(float), [&](uint gx, uint gy) {
                            return lora_scale(values, scale, count).dispatch(gx, gy);
                        });
    }

    [[nodiscard]] Status compute_lora_mid(QwenCommandBatch &batch, BufferView<float> x,
                                          const ParamEntry &a, uint32_t m, uint32_t k,
                                          uint32_t layer) {
        const auto r = config.lora.rank;
        batch.annotate("lora_mid_fwd").layer(layer);
        QWEN_TRAIN_CHECK(gemm_executor.forward(batch, x, a.compute_w, dummy_f32, lora_mid,
                                               m, r, k, false));
        return scale_lora(batch, lora_mid, m * r, "lora_mid_scale", layer);
    }

    [[nodiscard]] Status compute_lora_dmid(QwenCommandBatch &batch, BufferView<float> dy,
                                           const ParamEntry &b, uint32_t m, uint32_t n,
                                           uint32_t layer) {
        const auto r = config.lora.rank;
        batch.annotate("lora_dmid_dgrad").layer(layer);
        QWEN_TRAIN_CHECK(gemm_executor.dgrad(batch, dy, b.compute_w, lora_dmid,
                                             m, n, r, false));
        return scale_lora(batch, lora_dmid, m * r, "lora_dmid_scale", layer);
    }

    [[nodiscard]] Status gemm_forward(QwenCommandBatch &batch, BufferView<float> x,
                                      const ParamEntry &w, BufferView<float> residual,
                                      BufferView<float> y, uint32_t m, uint32_t n, uint32_t k,
                                      bool has_residual, luisa::string_view tag, uint32_t layer) {
        batch.annotate(tag).layer(layer);
        QWEN_TRAIN_CHECK(gemm_executor.forward(batch, x, w.compute_w, residual, y, m, n, k, has_residual));
        if (!config.lora.enabled) { return Status::success(); }
        auto *a = registry.lora_a(w.role, w.layer);
        auto *b = registry.lora_b(w.role, w.layer);
        if (a == nullptr && b == nullptr) { return Status::success(); }
        if (a == nullptr || b == nullptr) { return invalid("LoRA A/B inventory is incomplete"); }
        QWEN_TRAIN_CHECK(compute_lora_mid(batch, x, *a, m, k, layer));
        batch.annotate("lora_b_fwd_residual").layer(layer);
        return gemm_executor.forward(batch, lora_mid, b->compute_w, y, y, m, n,
                                     config.lora.rank, true);
    }

    [[nodiscard]] Status gemm_dgrad(QwenCommandBatch &batch, BufferView<float> dy,
                                    const ParamEntry &w, BufferView<float> dx,
                                    uint32_t m, uint32_t n, uint32_t k, bool accumulate,
                                    luisa::string_view tag, uint32_t layer) {
        batch.annotate(tag).layer(layer);
        QWEN_TRAIN_CHECK(gemm_executor.dgrad(batch, dy, w.compute_w, dx, m, n, k, accumulate));
        if (!config.lora.enabled) { return Status::success(); }
        auto *a = registry.lora_a(w.role, w.layer);
        auto *b = registry.lora_b(w.role, w.layer);
        if (a == nullptr && b == nullptr) { return Status::success(); }
        if (a == nullptr || b == nullptr) { return invalid("LoRA A/B inventory is incomplete"); }
        QWEN_TRAIN_CHECK(compute_lora_dmid(batch, dy, *b, m, n, layer));
        batch.annotate("lora_a_dgrad_accumulate").layer(layer);
        return gemm_executor.dgrad(batch, lora_dmid, a->compute_w, dx, m,
                                   config.lora.rank, k, true);
    }

    [[nodiscard]] Status gemm_wgrad(QwenCommandBatch &batch, BufferView<float> dy,
                                    BufferView<float> x, ParamEntry &w,
                                    uint32_t m, uint32_t n, uint32_t k,
                                    luisa::string_view tag, uint32_t layer) {
        if (w.requires_grad) {
            batch.annotate(tag).layer(layer);
            QWEN_TRAIN_CHECK(gemm_executor.wgrad(batch, dy, x, w.grad, m, n, k,
                                                 config.precision.compute, true));
        }
        if (!config.lora.enabled) { return Status::success(); }
        auto *a = registry.lora_a(w.role, w.layer);
        auto *b = registry.lora_b(w.role, w.layer);
        if (a == nullptr && b == nullptr) { return Status::success(); }
        if (a == nullptr || b == nullptr) { return invalid("LoRA A/B inventory is incomplete"); }
        QWEN_TRAIN_CHECK(compute_lora_mid(batch, x, *a, m, k, layer));
        batch.annotate("lora_b_wgrad").layer(layer);
        QWEN_TRAIN_CHECK(gemm_executor.wgrad(batch, dy, lora_mid, b->grad, m, n,
                                             config.lora.rank, ComputePrecision::fp32, true));
        QWEN_TRAIN_CHECK(compute_lora_dmid(batch, dy, *b, m, n, layer));
        batch.annotate("lora_a_wgrad").layer(layer);
        return gemm_executor.wgrad(batch, lora_dmid, x, a->grad, m,
                                   config.lora.rank, k, ComputePrecision::fp32, true);
    }

    [[nodiscard]] Status norm_forward(QwenCommandBatch &batch, BufferView<float> x,
                                      const ParamEntry &w, BufferView<float> y,
                                      BufferView<float> rstd, uint32_t rows, uint32_t dim,
                                      luisa::string_view tag, uint32_t layer) {
        return dispatch(batch, static_cast<uint64_t>(rows) * 256u, 256u, tag, layer, 0u,
                        (2ull * rows * dim + dim + rows) * sizeof(float), [&](uint gx, uint gy) {
                            return rms_fwd(x, w.compute_w.f32, y, rstd, rows, dim,
                                           static_cast<float>(geometry.rms_eps)).dispatch(gx, gy);
                        });
    }

    [[nodiscard]] Status norm_backward(QwenCommandBatch &batch, BufferView<float> x,
                                       ParamEntry &w, BufferView<float> dy,
                                       BufferView<float> dsum, BufferView<float> dx,
                                       BufferView<float> rstd, BufferView<float> partial,
                                       uint32_t rows, uint32_t dim, bool has_dsum,
                                       luisa::string_view tag, uint32_t layer) {
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(rows) * 256u, 256u, tag, layer, 0u,
                                  (5ull * rows * dim + dim) * sizeof(float), [&](uint gx, uint gy) {
                                      return has_dsum
                                                 ? rms_dx[1](x, w.compute_w.f32, dy, dsum, dx, rstd, rows, dim,
                                                             static_cast<float>(geometry.rms_eps)).dispatch(gx, gy)
                                                 : rms_dx[0](x, w.compute_w.f32, dy, dsum, dx, rstd, rows, dim,
                                                             static_cast<float>(geometry.rms_eps)).dispatch(gx, gy);
                                  }));
        if (!w.requires_grad) { return Status::success(); }
        constexpr uint32_t rows_per_tile = 16u;
        const auto blocks = ceil_div(rows, rows_per_tile);
        if (fused_opt && rows <= 256u) {
            return dispatch(batch, dim, 256u, "rmsnorm_dw_fused", layer, 0u,
                            (3ull * rows * dim) * sizeof(float), [&](uint gx, uint gy) {
                                return rms_dw_fused(x, dy, rstd, w.grad, rows, dim, 1u).dispatch(gx, gy);
                            });
        }
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(blocks) * 256u, 256u,
                                  "rmsnorm_dw_partial", layer, 0u,
                                  (3ull * rows * dim) * sizeof(float), [&](uint gx, uint gy) {
                                      return rms_dw_partial(x, dy, rstd, partial, rows, dim, blocks,
                                                            rows_per_tile).dispatch(gx, gy);
                                  }));
        return dispatch(batch, dim, 256u, "rmsnorm_dw_reduce", layer, 0u,
                        static_cast<uint64_t>(blocks) * dim * sizeof(float), [&](uint gx, uint gy) {
                            return rms_dw_reduce(partial, w.grad, dim, blocks, 1u).dispatch(gx, gy);
                        });
    }

    [[nodiscard]] Status forward_layer(QwenCommandBatch &batch, uint32_t layer,
                                       BufferView<float> input, BufferView<float> output,
                                       LayerWorkspace &w) {
        const auto m = tokens;
        const auto H = static_cast<uint32_t>(geometry.hidden);
        const auto F = static_cast<uint32_t>(geometry.ffn);
        const auto eps = static_cast<float>(geometry.rms_eps);
        auto ffn_gate = w.ffn_gate ? w.ffn_gate.view() : shared_workspace.ffn_gate.view();
        auto ffn_up = w.ffn_up ? w.ffn_up.view() : shared_workspace.ffn_up.view();
        auto swiglu = w.swiglu ? w.swiglu.view() : shared_workspace.swiglu.view();
        auto &an = *param(QwenTensorRole::attn_norm, layer);
        QWEN_TRAIN_CHECK(norm_forward(batch, input, an, w.x_norm, rstd_final, m, H,
                                      "attn_norm_fwd", layer));
        if (is_full_attention_layer(geometry, layer)) {
            const auto qh = static_cast<uint32_t>(geometry.q_heads);
            const auto kvh = static_cast<uint32_t>(geometry.kv_heads);
            const auto hd = static_cast<uint32_t>(geometry.head_dim);
            const auto qp = static_cast<uint32_t>(geometry.q_proj_n);
            const auto kp = static_cast<uint32_t>(geometry.kv_proj_n);
            const auto qn = static_cast<uint32_t>(geometry.o_proj_k);
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.x_norm, *param(QwenTensorRole::attn_q, layer),
                                          dummy_f32, w.proj_q, m, qp, H, false, "attn_q_fwd", layer));
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.x_norm, *param(QwenTensorRole::attn_k, layer),
                                          dummy_f32, w.proj_k, m, kp, H, false, "attn_k_fwd", layer));
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.x_norm, *param(QwenTensorRole::attn_v, layer),
                                          dummy_f32, w.v, m, kp, H, false, "attn_v_fwd", layer));
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * (qh + kvh) * 256u,
                                      256u, "attn_prepare_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return attn_prepare_fwd(w.proj_q, w.proj_k,
                                                                  param(QwenTensorRole::attn_q_norm, layer)->compute_w.f32,
                                                                  param(QwenTensorRole::attn_k_norm, layer)->compute_w.f32,
                                                                  positions, w.q, w.k, w.gate, w.rstd_q, w.rstd_k,
                                                                  m, qh, kvh, hd, static_cast<uint32_t>(geometry.rope_dims),
                                                                  static_cast<float>(geometry.rope_theta), eps).dispatch(gx, gy);
                                      }));
        QWEN_TRAIN_CHECK(attn_executor.forward(batch, w.q, w.k, w.v, w.gate, doc_ids,
                                                w.norm_out, w.o_raw, w.lse, m, qh, kvh, hd,
                                                1.0f / std::sqrt(static_cast<float>(hd)), 1u,
                                                config.precision.compute));
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.norm_out, *param(QwenTensorRole::attn_output, layer),
                                          input, w.h_mid, m, H, qn, true, "attn_output_fwd", layer));
        } else {
            const auto qkv = static_cast<uint32_t>(geometry.gdn_qkv_n);
            const auto vn = static_cast<uint32_t>(geometry.gdn_out_k);
            const auto gh = static_cast<uint32_t>(geometry.gdn_gate_n);
            const auto qkh = static_cast<uint32_t>(geometry.gdn_qk_heads);
            const auto vh = static_cast<uint32_t>(geometry.gdn_v_heads);
            const auto hd = static_cast<uint32_t>(geometry.gdn_head_dim);
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.x_norm, *param(QwenTensorRole::gdn_qkv, layer),
                                          dummy_f32, w.proj_q, m, qkv, H, false, "gdn_qkv_fwd", layer));
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.x_norm, *param(QwenTensorRole::gdn_gate, layer),
                                          dummy_f32, w.proj_k, m, vn, H, false, "gdn_z_fwd", layer));
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.x_norm, *param(QwenTensorRole::gdn_alpha, layer),
                                          dummy_f32, w.proj_v, m, gh, H, false, "gdn_alpha_fwd", layer));
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.x_norm, *param(QwenTensorRole::gdn_beta, layer),
                                          dummy_f32, w.aux, m, gh, H, false, "gdn_beta_fwd", layer));
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * qkv, 256u,
                                      "gdn_conv1d_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_conv_fwd(w.proj_q, param(QwenTensorRole::gdn_conv1d, layer)->compute_w.f32,
                                                              doc_ids, w.conv_out, w.conv_u, m, qkv,
                                                              static_cast<uint32_t>(geometry.conv_kernel), 1u).dispatch(gx, gy);
                                      }));
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * gh, 256u,
                                      "gdn_gates_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_gates_fwd(w.proj_v, w.aux,
                                                               param(QwenTensorRole::gdn_a, layer)->master_f32,
                                                               param(QwenTensorRole::gdn_dt_bias, layer)->compute_w.f32,
                                                               w.beta, w.g, m, gh, 20.0f).dispatch(gx, gy);
                                      }));
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * qkh * 128u, 128u,
                                      "gdn_qk_norm_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_qk_fwd(w.conv_out, w.q, w.k, w.v, m, qkh, hd, vn,
                                                            eps, 1.0f / std::sqrt(static_cast<float>(hd)), 1u).dispatch(gx, gy);
                                      }));
            QWEN_TRAIN_CHECK(gdn_executor.forward(batch, w.q, w.k, w.v, w.beta, w.g,
                                                  initial_state, doc_ids, w.chunk_states,
                                                  w.rec_out, w.final_state, m, vh, qkh, hd, 1u));
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * vh * 256u, 256u,
                                      "gdn_gated_norm_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_norm_fwd(w.rec_out, w.proj_k,
                                                              param(QwenTensorRole::gdn_norm, layer)->compute_w.f32,
                                                              w.norm_out, w.rstd_norm, m * vh, hd, eps).dispatch(gx, gy);
                                      }));
            QWEN_TRAIN_CHECK(gemm_forward(batch, w.norm_out, *param(QwenTensorRole::gdn_out, layer),
                                          input, w.h_mid, m, H, vn, true, "gdn_out_fwd", layer));
        }
        auto &pn = *param(QwenTensorRole::post_attention_norm, layer);
        QWEN_TRAIN_CHECK(norm_forward(batch, w.h_mid, pn, w.ffn_norm, rstd_final, m, H,
                                      "post_attention_norm_fwd", layer));
        QWEN_TRAIN_CHECK(gemm_forward(batch, w.ffn_norm, *param(QwenTensorRole::ffn_gate, layer),
                                      dummy_f32, ffn_gate, m, F, H, false, "ffn_gate_fwd", layer));
        QWEN_TRAIN_CHECK(gemm_forward(batch, w.ffn_norm, *param(QwenTensorRole::ffn_up, layer),
                                      dummy_f32, ffn_up, m, F, H, false, "ffn_up_fwd", layer));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * F, 256u,
                                  "swiglu_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return swiglu_fwd(ffn_gate, ffn_up, swiglu, m * F).dispatch(gx, gy);
                                  }));
        return gemm_forward(batch, swiglu, *param(QwenTensorRole::ffn_down, layer),
                            w.h_mid, output, m, H, F, true, "ffn_down_fwd", layer);
    }

    [[nodiscard]] Status recompute_selective_ffn(QwenCommandBatch &batch, uint32_t layer,
                                                  LayerWorkspace &w) {
        const auto m = tokens;
        const auto H = static_cast<uint32_t>(geometry.hidden);
        const auto F = static_cast<uint32_t>(geometry.ffn);
        auto ffn_gate = w.ffn_gate ? w.ffn_gate.view() : shared_workspace.ffn_gate.view();
        auto ffn_up = w.ffn_up ? w.ffn_up.view() : shared_workspace.ffn_up.view();
        auto swiglu = w.swiglu ? w.swiglu.view() : shared_workspace.swiglu.view();
        QWEN_TRAIN_CHECK(gemm_forward(batch, w.ffn_norm, *param(QwenTensorRole::ffn_gate, layer),
                                      dummy_f32, ffn_gate, m, F, H, false, "selective_ffn_gate_replay", layer));
        QWEN_TRAIN_CHECK(gemm_forward(batch, w.ffn_norm, *param(QwenTensorRole::ffn_up, layer),
                                      dummy_f32, ffn_up, m, F, H, false, "selective_ffn_up_replay", layer));
        return dispatch(batch, static_cast<uint64_t>(m) * F, 256u,
                        "selective_swiglu_replay", layer, 0u, 0u, [&](uint gx, uint gy) {
                            return swiglu_fwd(ffn_gate, ffn_up, swiglu, m * F).dispatch(gx, gy);
                        });
    }

    [[nodiscard]] Status forward(QwenCommandBatch &batch) {
        const auto H = static_cast<uint32_t>(geometry.hidden);
        auto &emb = *param(QwenTensorRole::token_embd, UINT64_MAX);
        BufferView<float> first = config.grad_checkpointing ? h_boundaries[0].view()
                                                            : layer_workspaces[0].h_in.view();
        for (const auto &shard : emb.shards) {
            const auto count = static_cast<uint32_t>(shard.spec.vocab_count);
            const auto offset = static_cast<uint32_t>(shard.spec.vocab_offset);
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(tokens) * H, 256u,
                                      "embedding_fwd", UINT32_MAX, 0u,
                                      static_cast<uint64_t>(tokens) * H * sizeof(float), [&](uint gx, uint gy) {
                                          if (emb.compute_w.storage == WeightStorage::f32_dense) {
                                              const auto table = emb.compute_w.f32.subview(
                                                  static_cast<size_t>(shard.spec.elem_offset),
                                                  static_cast<size_t>(shard.spec.elem_count));
                                              return embed_f32(table, input_ids, first, tokens, H, offset, count).dispatch(gx, gy);
                                          }
                                          if (emb.compute_w.storage == WeightStorage::bf16_packed) {
                                              const auto table = emb.compute_w.packed.subview(
                                                  static_cast<size_t>(shard.spec.elem_offset / 2u),
                                                  static_cast<size_t>((shard.spec.elem_count + 1u) / 2u));
                                              return embed_bf16(table, input_ids, first, tokens, H, offset, count).dispatch(gx, gy);
                                          }
                                          const auto group = emb.compute_w.group == 0u
                                              ? (emb.compute_w.storage == WeightStorage::q8_0_packed ? 32u : 64u)
                                              : emb.compute_w.group;
                                          const auto gpr = (H + group - 1u) / group;
                                          const auto table = emb.compute_w.packed.subview(
                                              static_cast<size_t>(shard.spec.elem_offset / 4u),
                                              static_cast<size_t>((shard.spec.elem_count + 3u) / 4u));
                                          const auto scales = emb.compute_w.scales.subview(
                                              static_cast<size_t>(shard.spec.vocab_offset * gpr),
                                              static_cast<size_t>(shard.spec.vocab_count * gpr));
                                          if (emb.compute_w.storage == WeightStorage::q8_0_packed) {
                                              return embed_q8_0(table, scales, input_ids, first, tokens, H,
                                                                offset, count, group).dispatch(gx, gy);
                                          }
                                          return embed_fp8(table, scales, input_ids, first, tokens, H,
                                                           offset, count, group).dispatch(gx, gy);
                                      }));
        }
        for (uint32_t l = 0u; l < geometry.layers; ++l) {
            auto &w = config.grad_checkpointing
                ? (layer_selective_keep_pre_ffn(l) ? layer_workspaces[l] : shared_workspace)
                : layer_workspaces[l];
            BufferView<float> input = config.grad_checkpointing ? h_boundaries[l].view()
                                                                : layer_workspaces[l].h_in.view();
            BufferView<float> output;
            if (l + 1u == geometry.layers) {
                output = final_input.view();
            } else if (config.grad_checkpointing) {
                output = h_boundaries[l + 1u].view();
            } else {
                output = layer_workspaces[l + 1u].h_in.view();
            }
            QWEN_TRAIN_CHECK(forward_layer(batch, l, input, output, w));
        }
        return norm_forward(batch, final_input, *param(QwenTensorRole::output_norm, UINT64_MAX),
                            final_norm, rstd_final, tokens, H, "output_norm_fwd", UINT32_MAX);
    }

    [[nodiscard]] Status backward_attention(QwenCommandBatch &batch, uint32_t layer,
                                            BufferView<float> input, LayerWorkspace &w) {
        const auto m = tokens;
        const auto H = static_cast<uint32_t>(geometry.hidden);
        const auto qh = static_cast<uint32_t>(geometry.q_heads);
        const auto kvh = static_cast<uint32_t>(geometry.kv_heads);
        const auto hd = static_cast<uint32_t>(geometry.head_dim);
        const auto qp = static_cast<uint32_t>(geometry.q_proj_n);
        const auto kp = static_cast<uint32_t>(geometry.kv_proj_n);
        const auto qn = static_cast<uint32_t>(geometry.o_proj_k);
        const auto eps = static_cast<float>(geometry.rms_eps);
        auto &out_w = *param(QwenTensorRole::attn_output, layer);
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.h_mid, out_w, grad.norm_out, m, H, qn,
                                    false, "attn_output_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.h_mid, w.norm_out, out_w, m, H, qn,
                                    "attn_output_wgrad", layer));
        QWEN_TRAIN_CHECK(attn_executor.backward(batch, w.q, w.k, w.v, w.gate, grad.norm_out,
                                                 doc_ids, w.o_raw, w.lse, grad.o_raw, grad.gate,
                                                 grad.row_d, grad.q, grad.k, grad.v, m, qh, kvh, hd,
                                                 1.0f / std::sqrt(static_cast<float>(hd)), 1u,
                                                 config.precision.compute));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * (qh + kvh) * 256u, 256u,
                                  "attn_prepare_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return attn_prepare_dx(w.proj_q, w.proj_k,
                                                             param(QwenTensorRole::attn_q_norm, layer)->compute_w.f32,
                                                             param(QwenTensorRole::attn_k_norm, layer)->compute_w.f32,
                                                             positions, grad.q, grad.k, grad.gate,
                                                             grad.proj_q, grad.proj_k, grad.rstd_q, grad.rstd_k,
                                                             m, qh, kvh, hd, static_cast<uint32_t>(geometry.rope_dims),
                                                             static_cast<float>(geometry.rope_theta), eps).dispatch(gx, gy);
                                  }));
        auto &qn_w = *param(QwenTensorRole::attn_q_norm, layer);
        auto &kn_w = *param(QwenTensorRole::attn_k_norm, layer);
        if (qn_w.requires_grad || kn_w.requires_grad) {
            constexpr uint32_t rows_per_tile = 16u;
            const auto qrows = m * qh;
            const auto krows = m * kvh;
            const auto blocks = ceil_div(std::max(qrows, krows), rows_per_tile);
            if (fused_opt && blocks == 1u) {
                auto dq = qn_w.requires_grad ? qn_w.grad : discard_dw[0].view();
                auto dk = kn_w.requires_grad ? kn_w.grad : discard_dw[1].view();
                QWEN_TRAIN_CHECK(dispatch(batch, 256u, 256u, "attn_norm_dw_fused", layer,
                                          0u, 0u, [&](uint gx, uint gy) {
                                              return attn_prepare_dw_fused(w.proj_q, w.proj_k, positions,
                                                                           grad.q, grad.k, grad.rstd_q, grad.rstd_k,
                                                                           dq, dk, m, qh, kvh, hd,
                                                                           static_cast<uint32_t>(geometry.rope_dims),
                                                                           static_cast<float>(geometry.rope_theta), 1u).dispatch(gx, gy);
                                          }));
            } else {
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(blocks) * 2u * 256u, 256u,
                                      "attn_norm_dw_partial", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return attn_prepare_dw_partial(w.proj_q, w.proj_k, positions,
                                                                         grad.q, grad.k, grad.rstd_q, grad.rstd_k,
                                                                         norm_partial[0], norm_partial[1], m, qh, kvh, hd,
                                                                         static_cast<uint32_t>(geometry.rope_dims),
                                                                         static_cast<float>(geometry.rope_theta), blocks,
                                                                         rows_per_tile).dispatch(gx, gy);
                                      }));
            auto dq = qn_w.requires_grad ? qn_w.grad : discard_dw[0].view();
            auto dk = kn_w.requires_grad ? kn_w.grad : discard_dw[1].view();
            QWEN_TRAIN_CHECK(dispatch(batch, 2u * hd, 256u, "attn_norm_dw_reduce", layer,
                                      0u, 0u, [&](uint gx, uint gy) {
                                          return attn_prepare_dw_reduce(norm_partial[0], norm_partial[1],
                                                                        dq, dk, hd, blocks, 1u).dispatch(gx, gy);
                                      }));
            }
        }
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.proj_q, *param(QwenTensorRole::attn_q, layer),
                                    grad.x_norm, m, qp, H, false, "attn_q_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.proj_k, *param(QwenTensorRole::attn_k, layer),
                                    grad.x_norm, m, kp, H, true, "attn_k_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.v, *param(QwenTensorRole::attn_v, layer),
                                    grad.x_norm, m, kp, H, true, "attn_v_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.proj_q, w.x_norm, *param(QwenTensorRole::attn_q, layer),
                                    m, qp, H, "attn_q_wgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.proj_k, w.x_norm, *param(QwenTensorRole::attn_k, layer),
                                    m, kp, H, "attn_k_wgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.v, w.x_norm, *param(QwenTensorRole::attn_v, layer),
                                    m, kp, H, "attn_v_wgrad", layer));
        return norm_backward(batch, input, *param(QwenTensorRole::attn_norm, layer),
                             grad.x_norm, grad.h_mid, d_h[1], grad.rstd_norm,
                             norm_partial[0], m, H, true, "attn_norm_bwd", layer);
    }

    [[nodiscard]] Status backward_gdn(QwenCommandBatch &batch, uint32_t layer,
                                      BufferView<float> input, LayerWorkspace &w) {
        const auto m = tokens;
        const auto H = static_cast<uint32_t>(geometry.hidden);
        const auto qkv = static_cast<uint32_t>(geometry.gdn_qkv_n);
        const auto vn = static_cast<uint32_t>(geometry.gdn_out_k);
        const auto gh = static_cast<uint32_t>(geometry.gdn_gate_n);
        const auto qkh = static_cast<uint32_t>(geometry.gdn_qk_heads);
        const auto vh = static_cast<uint32_t>(geometry.gdn_v_heads);
        const auto hd = static_cast<uint32_t>(geometry.gdn_head_dim);
        const auto eps = static_cast<float>(geometry.rms_eps);
        auto &out_w = *param(QwenTensorRole::gdn_out, layer);
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.h_mid, out_w, grad.norm_out, m, H, vn,
                                    false, "gdn_out_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.h_mid, w.norm_out, out_w, m, H, vn,
                                    "gdn_out_wgrad", layer));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * vh * 256u, 256u,
                                  "gdn_gated_norm_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return gdn_norm_dx(w.rec_out, w.proj_k,
                                                         param(QwenTensorRole::gdn_norm, layer)->compute_w.f32,
                                                         grad.norm_out, grad.rec_out, grad.proj_k,
                                                         grad.rstd_norm, m * vh, hd, eps).dispatch(gx, gy);
                                  }));
        auto &gdn_norm_w = *param(QwenTensorRole::gdn_norm, layer);
        if (gdn_norm_w.requires_grad) {
            constexpr uint32_t rows_per_tile = 16u;
            const auto rows = m * vh;
            const auto blocks = ceil_div(rows, rows_per_tile);
            if (fused_opt && blocks == 1u) {
                QWEN_TRAIN_CHECK(dispatch(batch, 256u, 256u, "gdn_gated_norm_dw_fused", layer,
                                          0u, 0u, [&](uint gx, uint gy) {
                                              return gdn_norm_dw_fused(w.rec_out, w.proj_k, grad.norm_out,
                                                                       grad.rstd_norm, gdn_norm_w.grad,
                                                                       rows, hd, 1u).dispatch(gx, gy);
                                          }));
            } else {
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(blocks) * 256u, 256u,
                                      "gdn_gated_norm_dw_partial", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_norm_dw_partial(w.rec_out, w.proj_k, grad.norm_out,
                                                                     grad.rstd_norm, norm_partial[0], rows, hd,
                                                                     blocks, rows_per_tile).dispatch(gx, gy);
                                      }));
            QWEN_TRAIN_CHECK(dispatch(batch, hd, 256u, "gdn_gated_norm_dw_reduce", layer,
                                      0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_norm_dw_reduce(norm_partial[0], gdn_norm_w.grad,
                                                                    hd, blocks, 1u).dispatch(gx, gy);
                                      }));
            }
        }
        QWEN_TRAIN_CHECK(gdn_executor.backward(batch, w.q, w.k, w.v, w.beta, w.g, doc_ids,
                                               grad.rec_out, w.chunk_states, scratch_s_dec, scratch_ds,
                                               grad.dq_vh, grad.dk_vh, grad.v, grad.beta, grad.g,
                                               grad.d_initial, grad.q, grad.k,
                                               m, vh, qkh, hd, 1u));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * qkh * 128u, 128u,
                                  "gdn_qk_norm_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return gdn_qk_bwd(w.conv_out, grad.q, grad.k, grad.v, grad.conv_out,
                                                        m, qkh, hd, vn, eps,
                                                        1.0f / std::sqrt(static_cast<float>(hd)), 1u).dispatch(gx, gy);
                                  }));
        auto &conv_w = *param(QwenTensorRole::gdn_conv1d, layer);
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * qkv, 256u,
                                  "gdn_conv1d_dsrc", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return gdn_conv_dsrc(conv_w.compute_w.f32, w.conv_u, doc_ids,
                                                           grad.conv_out, grad.proj_q, m, qkv,
                                                           static_cast<uint32_t>(geometry.conv_kernel), 1u).dispatch(gx, gy);
                                  }));
        if (conv_w.requires_grad) {
            constexpr uint32_t rows_per_block = 16u;
            const auto blocks = ceil_div(m, rows_per_block);
            if (fused_opt && m <= 256u) {
                QWEN_TRAIN_CHECK(dispatch(batch, qkv * static_cast<uint32_t>(geometry.conv_kernel),
                                          256u, "gdn_conv1d_dw_fused", layer, 0u, 0u, [&](uint gx, uint gy) {
                                              return gdn_conv_dw_fused(w.proj_q, w.conv_u, doc_ids, grad.conv_out,
                                                                       conv_w.grad, m, qkv,
                                                                       static_cast<uint32_t>(geometry.conv_kernel),
                                                                       1u, 1u).dispatch(gx, gy);
                                          }));
            } else {
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(blocks) * 256u, 256u,
                                      "gdn_conv1d_dw_partial", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_conv_dw_partial(w.proj_q, w.conv_u, doc_ids, grad.conv_out,
                                                                     conv_partial, m, qkv,
                                                                     static_cast<uint32_t>(geometry.conv_kernel), blocks,
                                                                     rows_per_block, 1u).dispatch(gx, gy);
                                      }));
            QWEN_TRAIN_CHECK(dispatch(batch, qkv * static_cast<uint32_t>(geometry.conv_kernel),
                                      256u, "gdn_conv1d_dw_reduce", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_conv_dw_reduce(conv_partial, conv_w.grad,
                                                                    qkv * static_cast<uint32_t>(geometry.conv_kernel),
                                                                    blocks, 1u).dispatch(gx, gy);
                                      }));
            }
        }
        auto &a_log = *param(QwenTensorRole::gdn_a, layer);
        auto &dt = *param(QwenTensorRole::gdn_dt_bias, layer);
        if (fused_opt && m <= 256u && (a_log.requires_grad || dt.requires_grad)) {
            auto da = a_log.requires_grad ? a_log.grad : discard_dw[0].view();
            auto ddt = dt.requires_grad ? dt.grad : discard_dw[1].view();
            QWEN_TRAIN_CHECK(dispatch(batch, 256u, 256u, "gdn_gates_bwd_fused", layer,
                                      0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_gates_fused(w.proj_v, w.aux, a_log.master_f32,
                                                                 dt.compute_w.f32, grad.beta, grad.g,
                                                                 grad.proj_v, grad.aux, w.g, da, ddt,
                                                                 m, gh, 20.0f, 1u).dispatch(gx, gy);
                                      }));
        } else {
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * gh, 256u,
                                      "gdn_gates_da_db", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_gates_dadb(w.proj_v, w.aux, a_log.master_f32,
                                                                dt.compute_w.f32, grad.beta, grad.g,
                                                                grad.proj_v, grad.aux, m, gh, 20.0f).dispatch(gx, gy);
                                      }));
            if (a_log.requires_grad || dt.requires_grad) {
                constexpr uint32_t rows_per_block = 16u;
                const auto gate_blocks = ceil_div(m, rows_per_block);
                QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(gate_blocks) * 256u, 256u,
                                          "gdn_gates_dparam_partial", layer, 0u, 0u, [&](uint gx, uint gy) {
                                              return gdn_gates_partial(grad.proj_v, grad.g, w.g, gate_partial,
                                                                       m, gh, gate_blocks, rows_per_block).dispatch(gx, gy);
                                          }));
                auto da = a_log.requires_grad ? a_log.grad : discard_dw[0].view();
                auto ddt = dt.requires_grad ? dt.grad : discard_dw[1].view();
                QWEN_TRAIN_CHECK(dispatch(batch, 2u * gh, 256u, "gdn_gates_dparam_reduce", layer,
                                          0u, 0u, [&](uint gx, uint gy) {
                                              return gdn_gates_reduce(gate_partial, da, ddt, gh, gate_blocks, 1u).dispatch(gx, gy);
                                          }));
            }
        }
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.proj_q, *param(QwenTensorRole::gdn_qkv, layer),
                                    grad.x_norm, m, qkv, H, false, "gdn_qkv_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.proj_k, *param(QwenTensorRole::gdn_gate, layer),
                                    grad.x_norm, m, vn, H, true, "gdn_z_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.proj_v, *param(QwenTensorRole::gdn_alpha, layer),
                                    grad.x_norm, m, gh, H, true, "gdn_alpha_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.aux, *param(QwenTensorRole::gdn_beta, layer),
                                    grad.x_norm, m, gh, H, true, "gdn_beta_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.proj_q, w.x_norm, *param(QwenTensorRole::gdn_qkv, layer),
                                    m, qkv, H, "gdn_qkv_wgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.proj_k, w.x_norm, *param(QwenTensorRole::gdn_gate, layer),
                                    m, vn, H, "gdn_z_wgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.proj_v, w.x_norm, *param(QwenTensorRole::gdn_alpha, layer),
                                    m, gh, H, "gdn_alpha_wgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.aux, w.x_norm, *param(QwenTensorRole::gdn_beta, layer),
                                    m, gh, H, "gdn_beta_wgrad", layer));
        return norm_backward(batch, input, *param(QwenTensorRole::attn_norm, layer),
                             grad.x_norm, grad.h_mid, d_h[1], grad.rstd_norm,
                             norm_partial[0], m, H, true, "attn_norm_bwd", layer);
    }

    [[nodiscard]] Status backward_layer(QwenCommandBatch &batch, uint32_t layer,
                                        BufferView<float> input, LayerWorkspace &w) {
        const auto m = tokens;
        const auto H = static_cast<uint32_t>(geometry.hidden);
        const auto F = static_cast<uint32_t>(geometry.ffn);
        auto ffn_gate = w.ffn_gate ? w.ffn_gate.view() : shared_workspace.ffn_gate.view();
        auto ffn_up = w.ffn_up ? w.ffn_up.view() : shared_workspace.ffn_up.view();
        auto swiglu = w.swiglu ? w.swiglu.view() : shared_workspace.swiglu.view();
        auto &down = *param(QwenTensorRole::ffn_down, layer);
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, d_h[0], down, grad.swiglu, m, H, F,
                                    false, "ffn_down_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, d_h[0], swiglu, down, m, H, F,
                                    "ffn_down_wgrad", layer));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * F, 256u,
                                  "swiglu_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return swiglu_bwd(ffn_gate, ffn_up, grad.swiglu,
                                                        grad.ffn_gate, grad.ffn_up, m * F).dispatch(gx, gy);
                                  }));
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.ffn_gate, *param(QwenTensorRole::ffn_gate, layer),
                                    grad.ffn_norm, m, F, H, false, "ffn_gate_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, grad.ffn_up, *param(QwenTensorRole::ffn_up, layer),
                                    grad.ffn_norm, m, F, H, true, "ffn_up_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.ffn_gate, w.ffn_norm,
                                    *param(QwenTensorRole::ffn_gate, layer), m, F, H,
                                    "ffn_gate_wgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, grad.ffn_up, w.ffn_norm,
                                    *param(QwenTensorRole::ffn_up, layer), m, F, H,
                                    "ffn_up_wgrad", layer));
        QWEN_TRAIN_CHECK(norm_backward(batch, w.h_mid, *param(QwenTensorRole::post_attention_norm, layer),
                                       grad.ffn_norm, d_h[0], grad.h_mid, grad.rstd_norm,
                                       norm_partial[0], m, H, true, "post_attention_norm_bwd", layer));
        if (is_full_attention_layer(geometry, layer)) {
            QWEN_TRAIN_CHECK(backward_attention(batch, layer, input, w));
        } else {
            QWEN_TRAIN_CHECK(backward_gdn(batch, layer, input, w));
        }
        std::swap(d_h[0], d_h[1]);
        return Status::success();
    }

    [[nodiscard]] Status embedding_backward(QwenCommandBatch &batch) {
        auto &emb = *param(QwenTensorRole::token_embd, UINT64_MAX);
        if (!emb.requires_grad) { return Status::success(); }
        const auto m = tokens;
        const auto H = static_cast<uint32_t>(geometry.hidden);
        uint32_t src = 0u;
        if (fused_opt && m <= 4096u) {
            QWEN_TRAIN_CHECK(dispatch(batch, 256u, 256u, "embed_sort_single_block", UINT32_MAX,
                                      0u, 0u, [&](uint gx, uint gy) {
                                          return embed_sort_single(input_ids, keys[0], vals[0], seg_starts,
                                                                   seg_ends, seg_tokens, seg_ids,
                                                                   num_segments, m).dispatch(gx, gy);
                                      }));
        } else {
            const auto blocks = ceil_div(m, 256u);
            QWEN_TRAIN_CHECK(dispatch(batch, m, 256u, "embed_init_pairs", UINT32_MAX,
                                      0u, 0u, [&](uint gx, uint gy) {
                                          return embed_init(input_ids, keys[0], vals[0], m).dispatch(gx, gy);
                                      }));
            for (uint32_t pass = 0u; pass < 8u; ++pass) {
                const auto dst = 1u - src;
                const auto shift = pass * 4u;
                QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(blocks) * 256u, 256u,
                                          "embed_radix_histogram", UINT32_MAX, 0u, 0u, [&](uint gx, uint gy) {
                                              return embed_hist(keys[src], hist, m, blocks, shift).dispatch(gx, gy);
                                          }));
                QWEN_TRAIN_CHECK(dispatch(batch, 256u, 256u, "embed_radix_scan", UINT32_MAX,
                                          0u, 0u, [&](uint gx, uint gy) {
                                              return embed_scan(hist, prefix, blocks).dispatch(gx, gy);
                                          }));
                QWEN_TRAIN_CHECK(dispatch(batch, m, 256u, "embed_radix_scatter", UINT32_MAX,
                                          0u, 0u, [&](uint gx, uint gy) {
                                              return embed_scatter(keys[src], vals[src], prefix, keys[dst], vals[dst],
                                                                   m, blocks, shift).dispatch(gx, gy);
                                          }));
                src = dst;
            }
            QWEN_TRAIN_CHECK(dispatch(batch, 256u, 256u, "embed_find_segments", UINT32_MAX,
                                      0u, 0u, [&](uint gx, uint gy) {
                                          return embed_segments(keys[src], seg_starts, seg_ends, seg_tokens,
                                                                seg_ids, num_segments, m).dispatch(gx, gy);
                                      }));
        }
        for (auto &shard : emb.shards) {
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * H, 256u,
                                      "embed_segmented_scatter_add", UINT32_MAX, 0u, 0u,
                                      [&](uint gx, uint gy) {
                                          return embed_add(vals[src], seg_starts, seg_ends, seg_tokens,
                                                           num_segments, d_h[0], shard.grad, m, H,
                                                           static_cast<uint32_t>(shard.spec.vocab_offset),
                                                           static_cast<uint32_t>(shard.spec.vocab_count), 1u).dispatch(gx, gy);
                                      }));
        }
        return Status::success();
    }

    [[nodiscard]] Status backward(QwenCommandBatch &batch) {
        const auto H = static_cast<uint32_t>(geometry.hidden);
        QWEN_TRAIN_CHECK(norm_backward(batch, final_input,
                                       *param(QwenTensorRole::output_norm, UINT64_MAX),
                                       d_h[0], dummy_f32, d_h[1], rstd_final,
                                       norm_partial[0], tokens, H, false,
                                       "output_norm_bwd", UINT32_MAX));
        std::swap(d_h[0], d_h[1]);
        for (uint32_t reverse = 0u; reverse < geometry.layers; ++reverse) {
            const auto layer = static_cast<uint32_t>(geometry.layers - 1u - reverse);
            auto &w = config.grad_checkpointing
                ? (layer_selective_keep_pre_ffn(layer) ? layer_workspaces[layer] : shared_workspace)
                : layer_workspaces[layer];
            BufferView<float> input = config.grad_checkpointing ? h_boundaries[layer].view()
                                                                : layer_workspaces[layer].h_in.view();
            if (config.grad_checkpointing) {
                QWEN_PROF_HOST_SCOPE(_prof, "recompute", layer);
                if (layer_selective_keep_pre_ffn(layer)) {
                    QWEN_TRAIN_CHECK(recompute_selective_ffn(batch, layer, w));
                } else {
                    QWEN_TRAIN_CHECK(forward_layer(batch, layer, input, w.h_replay, w));
                }
            }
            {
                QWEN_PROF_HOST_SCOPE(_prof, "bwd", layer);
                QWEN_TRAIN_CHECK(backward_layer(batch, layer, input, w));
            }
            if (!skip_layer_flush && config.flush_layers > 0u && (reverse + 1u) % config.flush_layers == 0u) {
                batch.flush(false);
            }
        }
        return embedding_backward(batch);
    }

    [[nodiscard]] Status lm_head(bool backward_pass, float grad_scale, uint32_t loss_index,
                                 QwenCommandBatch *batch = nullptr) {
        auto &emb = *param(QwenTensorRole::token_embd, UINT64_MAX);
        luisa::vector<LmHeadShard> shards;
        shards.reserve(emb.shards.size());
        for (auto &shard : emb.shards) {
            LmHeadShard out;
            out.weights.storage = emb.compute_w.storage;
            if (emb.compute_w.storage == WeightStorage::f32_dense) {
                out.weights.f32 = emb.compute_w.f32.subview(static_cast<size_t>(shard.spec.elem_offset),
                                                             static_cast<size_t>(shard.spec.elem_count));
            } else if (emb.compute_w.storage == WeightStorage::bf16_packed) {
                out.weights.packed = emb.compute_w.packed.subview(
                    static_cast<size_t>(shard.spec.elem_offset / 2u),
                    static_cast<size_t>((shard.spec.elem_count + 1u) / 2u));
            } else {
                out.weights.group = emb.compute_w.group;
                const auto group = emb.compute_w.group == 0u
                    ? (emb.compute_w.storage == WeightStorage::q8_0_packed ? 32u : 64u)
                    : emb.compute_w.group;
                const auto gpr = (static_cast<uint32_t>(geometry.hidden) + group - 1u) / group;
                out.weights.group = group;
                out.weights.packed = emb.compute_w.packed.subview(
                    static_cast<size_t>(shard.spec.elem_offset / 4u),
                    static_cast<size_t>((shard.spec.elem_count + 3u) / 4u));
                out.weights.scales = emb.compute_w.scales.subview(
                    static_cast<size_t>(shard.spec.vocab_offset * gpr),
                    static_cast<size_t>(shard.spec.vocab_count * gpr));
            }
            out.grad = shard.grad;
            out.vocab_offset = static_cast<uint32_t>(shard.spec.vocab_offset);
            out.vocab_count = static_cast<uint32_t>(shard.spec.vocab_count);
            out.requires_grad = emb.requires_grad;
            shards.emplace_back(out);
        }
        const auto chunk_rows = CrossEntropyLoss::recommend_chunk_rows(tokens, static_cast<uint32_t>(geometry.vocab));
        if (batch != nullptr) {
            return ce_loss.compute_chunked_lm_head(
                *batch, final_norm, luisa::span<const LmHeadShard>{shards}, labels, tokens,
                static_cast<uint32_t>(geometry.hidden), static_cast<uint32_t>(geometry.vocab),
                chunk_rows, config.ignore_index, config.label_smoothing,
                loss_slots.view(loss_index, 1u), backward_pass ? d_h[0].view() : dummy_f32.view(),
                true, grad_scale, backward_pass, optimizer.step_params());
        }
        return ce_loss.compute_chunked_lm_head(
            *stream, final_norm, luisa::span<const LmHeadShard>{shards}, labels, tokens,
            static_cast<uint32_t>(geometry.hidden), static_cast<uint32_t>(geometry.vocab),
            chunk_rows, config.ignore_index, config.label_smoothing,
            loss_slots.view(loss_index, 1u), backward_pass ? d_h[0].view() : dummy_f32.view(),
            true, grad_scale, backward_pass);
    }

    [[nodiscard]] Status forward_backward_impl(const TokenBatch &batch, float grad_scale,
                                               bool accumulate_grads, uint32_t loss_index,
                                               float *loss_out) {
        if (!(std::isfinite(grad_scale) && grad_scale >= 0.0f)) {
            return invalid("grad_scale must be finite and nonnegative");
        }
        if (loss_index >= config.accum_steps) { return invalid("loss slot exceeds accum_steps"); }
        const auto next_step = global_step + 1u;
        if (next_step == 0u || next_step > UINT32_MAX) { return invalid("training step index exceeds uint32"); }
        QWEN_TRAIN_CHECK(upload_batch(batch));
        QWEN_TRAIN_CHECK(optimizer.upload_step_params(*stream, static_cast<float>(scheduler.lr()),
                                                       next_step, config.grad_clip, grad_scale));
        QWEN_TRAIN_CHECK(optimizer.reserve(*stream, registry));
        QwenCommandBatch commands{*stream};
        if (!accumulate_grads) { QWEN_TRAIN_CHECK(optimizer.zero_grad(commands, registry)); }
        {
            QWEN_PROF_HOST_SCOPE(_prof, "fwd", UINT32_MAX);
            QWEN_TRAIN_CHECK(forward(commands));
        }
        QWEN_TRAIN_CHECK(lm_head(true, grad_scale, loss_index, &commands));
        QWEN_TRAIN_CHECK(backward(commands));
        commands.flush(false);
        if (loss_out != nullptr) {
            *stream << loss_slots.view(loss_index, 1u).copy_to(luisa::span<float>{loss_out, 1u})
                    << synchronize();
            inputs_pending_sync = false;
            optimizer.mark_synced();
        }
        return Status::success();
    }

    [[nodiscard]] Status finish_step(uint64_t next_step, float lr, TrainProgress *out) {
        float stats[2] = {};
        luisa::vector<float> losses(std::max<uint32_t>(loss_count, 1u), 0.0f);
        if (pinned_readback) {
            *stream << optimizer.stats().copy_to(pinned_readback.view(0u, 2u));
            if (loss_count > 0u) {
                *stream << loss_slots.view(0u, loss_count).copy_to(pinned_readback.view(2u, loss_count));
            }
            *stream << synchronize();
            inputs_pending_sync = false;
            optimizer.mark_synced();
            pinned_memory_ext->flush_range(pinned_readback.handle(), 0u,
                                           (2u + loss_count) * sizeof(float));
            const auto *host = static_cast<const float *>(pinned_readback.native_handle());
            std::copy_n(host, 2u, stats);
            if (loss_count > 0u) { std::copy_n(host + 2u, loss_count, losses.begin()); }
        } else {
            *stream << optimizer.stats().copy_to(luisa::span<float>{stats, 2u});
            if (loss_count > 0u) {
                *stream << loss_slots.view(0u, loss_count).copy_to(luisa::span<float>{losses});
            }
            *stream << synchronize();
            inputs_pending_sync = false;
            optimizer.mark_synced();
        }
        global_step = next_step;
        scheduler.step_next();
        accum_index = 0u;
        if (out != nullptr) {
            out->step = global_step;
            out->total_steps = config.max_steps;
            float loss = 0.0f;
            for (uint32_t i = 0u; i < loss_count; ++i) { loss += losses[i]; }
            out->loss = loss_count == 0u ? 0.0f : loss / static_cast<float>(loss_count);
            out->lr = lr;
            out->grad_norm = stats[0];
            const auto &plan = registry.plan();
            out->vram_bytes = plan.fp32_memory_bytes() + plan.optimizer_8bit_bytes +
                              plan.bf16_compute_bytes + plan.fp32_compute_bytes + activation_bytes +
                              gemm_executor.dequant_scratch_bytes() + gemm_executor.partial_scratch_bytes() +
                              ce_loss.scratch_bytes() +
                              (config.lora.enabled ? registry.borrowed_weight_bytes() : 0u);
        }
        loss_count = 0u;
        return Status::success();
    }

    [[nodiscard]] Status train_step_full_graph(const TokenBatch &batch, TrainProgress *out) {
        const auto lr = static_cast<float>(scheduler.lr());
        const auto next_step = global_step + 1u;
        if (next_step == 0u || next_step > UINT32_MAX) { return invalid("training step index exceeds uint32"); }
        QWEN_TRAIN_CHECK(upload_batch(batch));
        QWEN_TRAIN_CHECK(optimizer.upload_step_params(*stream, lr, next_step, config.grad_clip, 1.0f));
        QWEN_TRAIN_CHECK(optimizer.reserve(*stream, registry));
        bool used = false;
        QWEN_TRAIN_CHECK(replay_graph(full_graph, tokens, registry.requires_grad_epoch(), used, true));
        if (!used) {
            QwenCommandBatch commands{*stream};
            QWEN_TRAIN_CHECK(optimizer.zero_grad(commands, registry));
            QWEN_TRAIN_CHECK(forward(commands));
            QWEN_TRAIN_CHECK(lm_head(true, 1.0f, 0u, &commands));
            struct FlushGuard {
                bool &skip;
                explicit FlushGuard(bool &value) noexcept : skip{value} { skip = true; }
                ~FlushGuard() noexcept { skip = false; }
            } flush_guard{skip_layer_flush};
            QWEN_TRAIN_CHECK(backward(commands));
            QWEN_TRAIN_CHECK(optimizer.compute_grad_norm(commands, registry, config.grad_clip));
            QWEN_TRAIN_CHECK(optimizer.step(commands, registry, lr, next_step));
            bool captured = false;
            QWEN_TRAIN_CHECK(capture_or_submit(full_graph, commands, tokens,
                                               registry.requires_grad_epoch(), true, captured));
            if (!captured) { full_graph_disabled = true; }
        }
        loss_count = 1u;
        return finish_step(next_step, lr, out);
    }

    [[nodiscard]] TokenBatch micro_batch(const TokenBatch &batch, uint32_t index) const {
        TokenBatch out;
        out.batch_size = config.micro_batch_size;
        out.seq_len = batch.seq_len;
        const auto begin = static_cast<size_t>(index) * out.batch_size * out.seq_len;
        const auto count = static_cast<size_t>(out.batch_size) * out.seq_len;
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
        if (!batch.cu_seqlens.empty()) {
            // Translate global flattened offsets into this micro-batch. Padding
            // spans outside the slice are omitted; clipped spans retain their
            // exact in-slice boundaries.
            out.cu_seqlens.push_back(0);
            for (const auto boundary : batch.cu_seqlens) {
                if (boundary > static_cast<int32_t>(begin) &&
                    boundary < static_cast<int32_t>(begin + count)) {
                    out.cu_seqlens.push_back(boundary - static_cast<int32_t>(begin));
                }
            }
            if (out.cu_seqlens.back() != static_cast<int32_t>(count)) {
                out.cu_seqlens.push_back(static_cast<int32_t>(count));
            }
        }
        return out;
    }
};

Trainer::~Trainer() noexcept = default;

Result<luisa::unique_ptr<Trainer>> Trainer::create(Device &device, Stream &stream,
                                                   const Qwen35Model &model,
                                                   QwenDeviceWeights &weights,
                                                   const TrainingConfig &cfg) {
    return create(device, stream, model.config().geometry, weights, cfg);
}

Result<luisa::unique_ptr<Trainer>> Trainer::create(Device &device, Stream &stream,
                                                   const Qwen35Geometry &geometry,
                                                   QwenDeviceWeights &weights,
                                                   const TrainingConfig &cfg) {
    if (auto status = check_training_enabled(); !status.ok()) {
        return Result<luisa::unique_ptr<Trainer>>::failure(std::move(status));
    }
    if (auto status = cfg.validate(); !status.ok()) {
        return Result<luisa::unique_ptr<Trainer>>::failure(std::move(status));
    }
    if (auto status = validate_geometry(geometry); !status.ok()) {
        return Result<luisa::unique_ptr<Trainer>>::failure(std::move(status));
    }
    luisa::unique_ptr<Trainer> trainer{new Trainer{}};
    trainer->_impl = luisa::make_unique<Impl>(*trainer);
    auto &impl = *trainer->_impl;
    impl.device = &device;
    impl.stream = &stream;
    impl.geometry = geometry;
    impl.config = cfg;
    const auto switches = query_runtime_switches();
    impl.fused_opt = switches.fused_opt;
    impl.graph_capture = switches.graph_capture;
#if QWEN_TRAIN_ENABLE_PROFILE
    impl.graph_capture = false;
#else
    if (impl.graph_capture) {
        impl.cuda_graph_ext = device.extension<CudaGraphExt>();
        impl.vk_replay_ext = device.extension<VulkanReplayExt>();
        impl.pinned_memory_ext = device.extension<PinnedMemoryExt>();
    }
#endif
    if (switches.flush_layers_override != 0u) { impl.config.flush_layers = switches.flush_layers_override; }
    auto registry = ParameterRegistry::build_plan(geometry, impl.config);
    if (!registry.ok()) {
        return Result<luisa::unique_ptr<Trainer>>::failure(std::move(registry.status));
    }
    impl.registry = std::move(*registry.value);
    if (auto status = impl.registry.allocate_device(device, stream, weights); !status.ok()) {
        return Result<luisa::unique_ptr<Trainer>>::failure(std::move(status));
    }
    const double base_lr = cfg.optimizer_kind == OptimizerKind::sgd ? cfg.sgd.lr : cfg.adamw.lr;
    impl.scheduler = LrScheduler{cfg.scheduler, base_lr, 0u};
    impl.loss_slots = device.create_buffer<float>(cfg.accum_steps);
    if (impl.pinned_memory_ext != nullptr) {
        impl.pinned_readback = impl.pinned_memory_ext->allocate_pinned_memory<float>(2u + cfg.accum_steps);
    }
    if (auto status = impl.compile_kernels(); !status.ok()) {
        return Result<luisa::unique_ptr<Trainer>>::failure(std::move(status));
    }
    if (auto status = impl.optimizer.reserve(stream, impl.registry); !status.ok()) {
        return Result<luisa::unique_ptr<Trainer>>::failure(std::move(status));
    }
    uint64_t initial_tokens = 0u;
    if (!checked_mul(cfg.micro_batch_size, cfg.seq_len, initial_tokens) ||
        initial_tokens == 0u || initial_tokens > UINT32_MAX) {
        return Result<luisa::unique_ptr<Trainer>>::failure(
            StatusCode::invalid_argument, "initial training token capacity overflows uint32");
    }
    if (auto status = impl.ensure_capacity(static_cast<uint32_t>(initial_tokens)); !status.ok()) {
        return Result<luisa::unique_ptr<Trainer>>::failure(std::move(status));
    }
    return Result<luisa::unique_ptr<Trainer>>::success(std::move(trainer));
}

Status Trainer::zero_grad() {
    return _impl->optimizer.zero_grad(*_impl->stream, _impl->registry);
}

Status Trainer::forward_only(const TokenBatch &batch, float *loss_out) {
    if (loss_out == nullptr) { return invalid("forward_only requires a nonnull loss_out pointer"); }
    QWEN_TRAIN_CHECK(_impl->upload_batch(batch));
    QwenCommandBatch commands{*_impl->stream};
    {
        QWEN_PROF_HOST_SCOPE(_impl->_prof, "fwd", UINT32_MAX);
        QWEN_TRAIN_CHECK(_impl->forward(commands));
    }
    commands.flush(false);
    QWEN_TRAIN_CHECK(_impl->lm_head(false, 1.0f, 0u));
    *_impl->stream << _impl->loss_slots.view(0u, 1u).copy_to(luisa::span<float>{loss_out, 1u})
                   << synchronize();
    _impl->inputs_pending_sync = false;
    _impl->optimizer.mark_synced();
    return Status::success();
}

Status Trainer::forward_backward(const TokenBatch &batch, float grad_scale,
                                 bool accumulate_grads, float *loss_out) {
    auto status = _impl->forward_backward_impl(batch, grad_scale, accumulate_grads, 0u, loss_out);
    if (status.ok()) { _impl->loss_count = 1u; }
    return status;
}

Status Trainer::optimizer_step(TrainProgress *out) {
    auto &impl = *_impl;
    QWEN_PROF_HOST_SCOPE(impl._prof, "opt", UINT32_MAX);
    const auto lr = static_cast<float>(impl.scheduler.lr());
    const auto next_step = impl.global_step + 1u;
    if (next_step == 0u || next_step > UINT32_MAX) {
        return Status::error(StatusCode::unsupported, "portable optimizer step index exceeds uint32");
    }
    QWEN_TRAIN_CHECK(impl.optimizer.upload_step_params(*impl.stream, lr, next_step,
                                                       impl.config.grad_clip, 1.0f));
    QWEN_TRAIN_CHECK(impl.optimizer.reserve(*impl.stream, impl.registry));
    bool used = false;
    if (impl.graph_capture && impl.optimizer.capture_compatible(impl.registry)) {
        QWEN_TRAIN_CHECK(impl.replay_graph(impl.optimizer_graph, 0u,
                                           impl.registry.requires_grad_epoch(), used, false));
    }
    if (!used) {
        QwenCommandBatch commands{*impl.stream};
        QWEN_TRAIN_CHECK(impl.optimizer.compute_grad_norm(commands, impl.registry,
                                                           impl.config.grad_clip));
        QWEN_TRAIN_CHECK(impl.optimizer.step(commands, impl.registry, lr, next_step));
        if (impl.graph_capture && impl.optimizer.capture_compatible(impl.registry)) {
            bool captured = false;
            QWEN_TRAIN_CHECK(impl.capture_or_submit(impl.optimizer_graph, commands, 0u,
                                                    impl.registry.requires_grad_epoch(), false, captured));
        } else {
            commands.flush(false);
        }
    }
    return impl.finish_step(next_step, lr, out);
}

Status Trainer::train_step(const TokenBatch &batch, TrainProgress *out) {
    auto &impl = *_impl;
    QWEN_PROF_STEP_BEGIN(impl._prof, impl.global_step);
    Clock clock;
    clock.tic();
    Status status = Status::success();
    const auto full_accum_batch = static_cast<uint64_t>(impl.config.micro_batch_size) *
                                  impl.config.accum_steps;
    if (impl.config.accum_steps == 1u) {
        if (impl.graph_capture && !impl.full_graph_disabled && impl.optimizer.capture_compatible(impl.registry)) {
            status = impl.train_step_full_graph(batch, out);
        } else {
            if (auto s = impl.forward_backward_impl(batch, 1.0f, false, 0u, nullptr); !s.ok()) { status = std::move(s); }
            else {
                impl.loss_count = 1u;
                status = optimizer_step(out);
            }
        }
    } else if (batch.batch_size == full_accum_batch) {
        if (impl.accum_index != 0u) {
            status = invalid("cannot split a full accumulation batch while micro-batch accumulation is pending");
        } else if (auto s = zero_grad(); !s.ok()) {
            status = std::move(s);
        } else {
            for (uint32_t i = 0u; i < impl.config.accum_steps && status.ok(); ++i) {
                auto micro = impl.micro_batch(batch, i);
                status = impl.forward_backward_impl(micro, 1.0f / impl.config.accum_steps,
                                                    true, i, nullptr);
            }
            if (status.ok()) {
                impl.loss_count = impl.config.accum_steps;
                status = optimizer_step(out);
            }
        }
    } else if (batch.batch_size == impl.config.micro_batch_size) {
        if (impl.accum_index == 0u) {
            if (auto s = zero_grad(); !s.ok()) { status = std::move(s); }
        }
        if (status.ok()) {
            status = impl.forward_backward_impl(batch, 1.0f / impl.config.accum_steps,
                                                true, impl.accum_index, nullptr);
        }
        if (status.ok()) {
            ++impl.accum_index;
            if (impl.accum_index == impl.config.accum_steps) {
                impl.loss_count = impl.config.accum_steps;
                status = optimizer_step(out);
            } else if (out != nullptr) {
                *out = TrainProgress{};
                out->step = impl.global_step;
                out->total_steps = impl.config.max_steps;
                out->lr = static_cast<float>(impl.scheduler.lr());
            }
        }
    } else {
        status = invalid("TokenBatch batch_size does not match micro_batch_size or micro_batch_size*accum_steps");
    }
    if (status.ok() && out != nullptr) {
        out->elapsed_sec = clock.toc() / 1000.0;
        const auto tokens = static_cast<double>(batch.batch_size) * batch.seq_len;
        out->tokens_per_sec = out->elapsed_sec > 0.0 ? tokens / out->elapsed_sec : 0.0;
    }
    QWEN_PROF_STEP_END(impl._prof);
    return status;
}

Status Trainer::fit(DataLoader &train_loader, uint32_t epochs,
                    std::function<void(const TrainProgress &)> cb) {
    if (epochs == 0u) {
        return Status::error(StatusCode::invalid_argument,
                             "Trainer::fit requires epochs > 0", "epochs");
    }
    const uint64_t base_epoch = train_loader.cursor().epoch;
    for (uint32_t e = 0u; e < epochs; ++e) {
        // A loader positioned inside the starting epoch is an intentional
        // mid-epoch resume. Subsequent epochs advance monotonically.
        if (!(e == 0u && train_loader.cursor().batch_index > 0u)) {
            QWEN_TRAIN_CHECK(train_loader.start_epoch(base_epoch + e));
        }
        while (true) {
            if (_impl->config.max_steps > 0u &&
                _impl->global_step >= _impl->config.max_steps) {
                return Status::success();
            }
            TokenBatch batch;
            bool has_batch = false;
            Status next_status;
            {
                QWEN_PROF_HOST_SCOPE(_impl->_prof, "data_wait", UINT32_MAX);
                next_status = train_loader.next(batch, &has_batch);
            }
            QWEN_TRAIN_CHECK(std::move(next_status));
            if (!has_batch) { break; }
            TrainProgress progress{};
            QWEN_TRAIN_CHECK(train_step(batch, &progress));
            if (cb && _impl->accum_index == 0u) { cb(progress); }
            if (_impl->config.max_steps > 0u &&
                _impl->global_step >= _impl->config.max_steps) {
                return Status::success();
            }
        }
    }
    return Status::success();
}

Status Trainer::save_checkpoint(const luisa::filesystem::path &dir,
                                const DatasetCursor *cursor, float last_loss) const {
    if (_impl->accum_index != 0u || _impl->loss_count != 0u) {
        return invalid("cannot save a checkpoint while gradient accumulation is pending");
    }
    return save_checkpoint_stream(*_impl->stream, *this, dir, cursor, last_loss);
}

Status Trainer::load_checkpoint(const luisa::filesystem::path &dir,
                                DatasetCursor *cursor_out, float *last_loss_out) {
    QWEN_TRAIN_CHECK(load_checkpoint_stream(*_impl->stream, *this, dir, cursor_out, last_loss_out));
    _impl->accum_index = 0u;
    _impl->loss_count = 0u;
    return Status::success();
}

ParameterRegistry &Trainer::parameters() noexcept { return _impl->registry; }
const ParameterRegistry &Trainer::parameters() const noexcept { return _impl->registry; }
const TrainingConfig &Trainer::config() const noexcept { return _impl->config; }
const Qwen35Geometry &Trainer::geometry() const noexcept { return _impl->geometry; }
LrScheduler &Trainer::scheduler() noexcept { return _impl->scheduler; }
uint64_t Trainer::global_step() const noexcept { return _impl->global_step; }
void Trainer::set_global_step(uint64_t step) noexcept {
    _impl->global_step = step;
    _impl->scheduler.set_step(step);
}
#if QWEN_TRAIN_ENABLE_PROFILE
ProfileContext &Trainer::profiler() noexcept { return _impl->_prof; }
#endif

#undef QWEN_TRAIN_CHECK

}// namespace luisa::qwen::train
