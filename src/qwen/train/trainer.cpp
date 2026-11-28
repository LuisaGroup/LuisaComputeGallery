#include "train/trainer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include <luisa/core/clock.h>

#include "qwen/benchmark.h"
#include "qwen/dsl_ops.h"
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

    Device *device{nullptr};
    Stream *stream{nullptr};
    Qwen35Geometry geometry{};
    TrainingConfig config{};
    ParameterRegistry registry;
    CrossEntropyLoss ce_loss;
    Optimizer optimizer;
    LrScheduler scheduler;
    uint64_t global_step{0u};
    uint32_t accum_index{0u};
    uint32_t capacity{0u};
    uint32_t tokens{0u};
    uint32_t loss_count{0u};
    uint64_t activation_bytes{0u};

#if QWEN_TRAIN_ENABLE_PROFILE
    ProfileContext &_prof;
#else
    NoopProfileContext &_prof;
#endif

    ShaderFor<kernels::TrainGemmFwdF32Kernel> gemm_fwd_f32[2];
    ShaderFor<kernels::TrainGemmFwdBf16Kernel> gemm_fwd_bf16[2];
    ShaderFor<kernels::TrainGemmDgradF32Kernel> gemm_dgrad_f32;
    ShaderFor<kernels::TrainGemmDgradBf16Kernel> gemm_dgrad_bf16;
    ShaderFor<kernels::TrainGemmWgradKernel> gemm_wgrad_shader;
    ShaderFor<kernels::TrainRmsNormFwdKernel> rms_fwd;
    ShaderFor<kernels::TrainRmsNormDxKernel> rms_dx[2];
    ShaderFor<kernels::TrainRmsNormDwPartialKernel> rms_dw_partial;
    ShaderFor<kernels::TrainNormDwReduceKernel> rms_dw_reduce;
    ShaderFor<kernels::TrainGdnGatedNormFwdKernel> gdn_norm_fwd;
    ShaderFor<kernels::TrainGdnGatedNormDxDzKernel> gdn_norm_dx;
    ShaderFor<kernels::TrainGdnGatedNormDwPartialKernel> gdn_norm_dw_partial;
    ShaderFor<kernels::TrainNormDwReduceKernel> gdn_norm_dw_reduce;
    ShaderFor<kernels::TrainSwigluSplitFwdKernel> swiglu_fwd;
    ShaderFor<kernels::TrainSwigluSplitBwdKernel> swiglu_bwd;
    ShaderFor<kernels::TrainEmbedFwdKernel> embed_f32;
    ShaderFor<kernels::TrainEmbedBf16FwdKernel> embed_bf16;
    ShaderFor<kernels::TrainEmbedInitPairsKernel> embed_init;
    ShaderFor<kernels::TrainEmbedRadixHistogramKernel> embed_hist;
    ShaderFor<kernels::TrainEmbedRadixScanKernel> embed_scan;
    ShaderFor<kernels::TrainEmbedRadixScatterKernel> embed_scatter;
    ShaderFor<kernels::TrainEmbedFindSegmentsKernel> embed_segments;
    ShaderFor<kernels::TrainEmbedSegmentedScatterAddKernel> embed_add;
    ShaderFor<kernels::TrainAttnPrepareFwdKernel> attn_prepare_fwd;
    ShaderFor<kernels::TrainAttnPrepareBwdDxKernel> attn_prepare_dx;
    ShaderFor<kernels::TrainAttnPrepareBwdDwPartialKernel> attn_prepare_dw_partial;
    ShaderFor<kernels::TrainAttnPrepareBwdDwReduceKernel> attn_prepare_dw_reduce;
    ShaderFor<kernels::TrainAttnGatedFwdKernel> attn_fwd;
    ShaderFor<kernels::TrainAttnGateAndDBwdKernel> attn_gate_bwd;
    ShaderFor<kernels::TrainAttnDqBwdKernel> attn_dq;
    ShaderFor<kernels::TrainAttnDkDvBwdKernel> attn_dkdv;
    ShaderFor<kernels::TrainGdnConvFwdKernel> gdn_conv_fwd;
    ShaderFor<kernels::TrainGdnConvDsrcKernel> gdn_conv_dsrc;
    ShaderFor<kernels::TrainGdnConvDwPartialKernel> gdn_conv_dw_partial;
    ShaderFor<kernels::TrainGdnConvDwReduceKernel> gdn_conv_dw_reduce;
    ShaderFor<kernels::TrainGdnGatesFwdKernel> gdn_gates_fwd;
    ShaderFor<kernels::TrainGdnGatesDaDbKernel> gdn_gates_dadb;
    ShaderFor<kernels::TrainGdnGatesDparamPartialKernel> gdn_gates_partial;
    ShaderFor<kernels::TrainGdnGatesDparamReduceKernel> gdn_gates_reduce;
    ShaderFor<kernels::TrainGdnQkNormFwdKernel> gdn_qk_fwd;
    ShaderFor<kernels::TrainGdnQkNormBwdKernel> gdn_qk_bwd;
    ShaderFor<kernels::TrainGdnRecurrentFwdKernel> gdn_rec_fwd;
    ShaderFor<kernels::TrainGdnRecurrentBwdKernel> gdn_rec_bwd;
    ShaderFor<kernels::TrainGdnRecurrentReduceQkKernel> gdn_rec_reduce;
    ShaderFor<kernels::TrainZeroF32Kernel> zero_f32;

    Buffer<int32_t> input_ids;
    Buffer<int32_t> labels;
    Buffer<int32_t> positions;
    Buffer<int32_t> doc_ids;
    Buffer<float> loss_slots;
    Buffer<float> dummy_f32;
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
    LayerWorkspace shared_workspace;
    LayerGradWorkspace grad;

    [[nodiscard]] ParamEntry *param(QwenTensorRole role, uint64_t layer) noexcept {
        for (auto &entry : registry.entries()) {
            if (entry.role == role && entry.layer == layer) { return &entry; }
        }
        return nullptr;
    }
    [[nodiscard]] const ParamEntry *param(QwenTensorRole role, uint64_t layer) const noexcept {
        for (const auto &entry : registry.entries()) {
            if (entry.role == role && entry.layer == layer) { return &entry; }
        }
        return nullptr;
    }

    [[nodiscard]] Status compile_kernels() {
        auto &d = *device;
        for (uint32_t r = 0u; r < 2u; ++r) {
            gemm_fwd_f32[r] = d.compile(kernels::make_train_gemm_f32_fwd_kernel(r != 0u));
            gemm_fwd_bf16[r] = d.compile(kernels::make_train_gemm_bf16_fwd_kernel(r != 0u));
            rms_dx[r] = d.compile(kernels::make_rmsnorm_dx_bwd_kernel(r != 0u));
        }
        gemm_dgrad_f32 = d.compile(kernels::make_gemm_dgrad_f32_kernel());
        gemm_dgrad_bf16 = d.compile(kernels::make_gemm_dgrad_bf16_kernel());
        gemm_wgrad_shader = d.compile(kernels::make_gemm_wgrad_f32_kernel());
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
        attn_fwd = d.compile(kernels::make_attn_gated_train_fwd_kernel());
        attn_gate_bwd = d.compile(kernels::make_attn_gate_and_d_bwd_kernel());
        attn_dq = d.compile(kernels::make_attn_dq_bwd_kernel());
        attn_dkdv = d.compile(kernels::make_attn_dk_dv_bwd_kernel());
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
        gdn_rec_fwd = d.compile(kernels::make_gdn_recurrent_train_fwd_kernel());
        gdn_rec_bwd = d.compile(kernels::make_gdn_recurrent_bwd_kernel());
        gdn_rec_reduce = d.compile(kernels::make_gdn_recurrent_reduce_qk_kernel());
        zero_f32 = d.compile(kernels::make_zero_f32_kernel());
        QWEN_TRAIN_CHECK(ce_loss.create(d));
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
                                            bool replay_output) {
        const auto H = static_cast<uint32_t>(geometry.hidden);
        const auto F = static_cast<uint32_t>(geometry.ffn);
        w.x_norm = buffer_f32(static_cast<uint64_t>(m) * H);
        w.h_mid = buffer_f32(static_cast<uint64_t>(m) * H);
        w.ffn_norm = buffer_f32(static_cast<uint64_t>(m) * H);
        w.ffn_gate = buffer_f32(static_cast<uint64_t>(m) * F);
        w.ffn_up = buffer_f32(static_cast<uint64_t>(m) * F);
        w.swiglu = buffer_f32(static_cast<uint64_t>(m) * F);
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
            const auto chunks = ceil_div(m, kernels::kGdnChunkSize);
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
            tokens = m;
            return Status::success();
        }
        *stream << synchronize();
        activation_bytes = 0u;
        const auto H = static_cast<uint32_t>(geometry.hidden);
        input_ids = buffer_i32(m);
        labels = buffer_i32(m);
        positions = buffer_i32(m);
        doc_ids = buffer_i32(m);
        final_norm = buffer_f32(static_cast<uint64_t>(m) * H);
        final_input = buffer_f32(static_cast<uint64_t>(m) * H);
        rstd_final = buffer_f32(m);
        d_h[0] = buffer_f32(static_cast<uint64_t>(m) * H);
        d_h[1] = buffer_f32(static_cast<uint64_t>(m) * H);
        dummy_f32 = buffer_f32(1u);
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
        scratch_s_dec = buffer_f32(static_cast<uint64_t>(geometry.gdn_v_heads) * kernels::kGdnChunkSize *
                                   geometry.gdn_head_dim * geometry.gdn_head_dim);
        scratch_ds = buffer_f32(state);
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
        *stream << input_ids.copy_from(luisa::span<const int32_t>{batch.input_ids})
                << labels.copy_from(luisa::span<const int32_t>{batch.labels})
                << positions.copy_from(luisa::span<const int32_t>{pos})
                << doc_ids.copy_from(luisa::span<const int32_t>{docs})
                << synchronize();
        return Status::success();
    }

    [[nodiscard]] Status gemm_forward(QwenCommandBatch &batch, BufferView<float> x,
                                      const ParamEntry &w, BufferView<float> residual,
                                      BufferView<float> y, uint32_t m, uint32_t n, uint32_t k,
                                      bool has_residual, luisa::string_view tag, uint32_t layer) {
        const auto cb = ceil_div(n, 16u);
        const auto threads = static_cast<uint64_t>(ceil_div(m, 16u)) * cb * 256u;
        const auto flops = 2ull * m * n * k;
        const auto bytes = (static_cast<uint64_t>(m) * k + static_cast<uint64_t>(n) * k +
                            static_cast<uint64_t>(m) * n) * sizeof(float);
        return dispatch(batch, threads, 256u, tag, layer, flops, bytes, [&](uint gx, uint gy) {
            if (w.compute_w.storage == WeightStorage::f32_dense) {
                return has_residual
                           ? gemm_fwd_f32[1](x, w.compute_w.f32, residual, y, m, n, k, cb).dispatch(gx, gy)
                           : gemm_fwd_f32[0](x, w.compute_w.f32, residual, y, m, n, k, cb).dispatch(gx, gy);
            }
            return has_residual
                       ? gemm_fwd_bf16[1](x, w.compute_w.packed, residual, y, m, n, k, cb).dispatch(gx, gy)
                       : gemm_fwd_bf16[0](x, w.compute_w.packed, residual, y, m, n, k, cb).dispatch(gx, gy);
        });
    }

    [[nodiscard]] Status gemm_dgrad(QwenCommandBatch &batch, BufferView<float> dy,
                                    const ParamEntry &w, BufferView<float> dx,
                                    uint32_t m, uint32_t n, uint32_t k, bool accumulate,
                                    luisa::string_view tag, uint32_t layer) {
        const auto cb = ceil_div(k, 16u);
        const auto threads = static_cast<uint64_t>(ceil_div(m, 16u)) * cb * 256u;
        return dispatch(batch, threads, 256u, tag, layer, 2ull * m * n * k,
                        (static_cast<uint64_t>(m) * n + static_cast<uint64_t>(n) * k +
                         static_cast<uint64_t>(m) * k) * sizeof(float),
                        [&](uint gx, uint gy) {
                            if (w.compute_w.storage == WeightStorage::f32_dense) {
                                return gemm_dgrad_f32(dy, w.compute_w.f32, dx, m, n, k, cb,
                                                      accumulate ? 1u : 0u).dispatch(gx, gy);
                            }
                            return gemm_dgrad_bf16(dy, w.compute_w.packed, dx, m, n, k, cb,
                                                   accumulate ? 1u : 0u).dispatch(gx, gy);
                        });
    }

    [[nodiscard]] Status gemm_wgrad(QwenCommandBatch &batch, BufferView<float> dy,
                                    BufferView<float> x, ParamEntry &w,
                                    uint32_t m, uint32_t n, uint32_t k,
                                    luisa::string_view tag, uint32_t layer) {
        if (!w.requires_grad) { return Status::success(); }
        const auto cb = ceil_div(k, 16u);
        const auto threads = static_cast<uint64_t>(ceil_div(n, 16u)) * cb * 256u;
        return dispatch(batch, threads, 256u, tag, layer, 2ull * m * n * k,
                        (static_cast<uint64_t>(m) * n + static_cast<uint64_t>(m) * k +
                         static_cast<uint64_t>(n) * k) * sizeof(float),
                        [&](uint gx, uint gy) {
                            return gemm_wgrad_shader(dy, x, w.grad, m, n, k, cb, 1u).dispatch(gx, gy);
                        });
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
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * qh * 128u, 128u,
                                      "attn_gated_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return attn_fwd(w.q, w.k, w.v, w.gate, doc_ids, w.norm_out,
                                                          w.o_raw, w.lse, m, qh, kvh, hd,
                                                          1.0f / std::sqrt(static_cast<float>(hd)), 1u).dispatch(gx, gy);
                                      }));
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
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(vh) * 128u, 128u,
                                      "gdn_recurrent_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_rec_fwd(w.q, w.k, w.v, w.beta, w.g, initial_state,
                                                             doc_ids, w.chunk_states, w.rec_out, w.final_state,
                                                             m, vh, qkh, hd, ceil_div(m, kernels::kGdnChunkSize),
                                                             kernels::kGdnChunkSize, 1u).dispatch(gx, gy);
                                      }));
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
                                      dummy_f32, w.ffn_gate, m, F, H, false, "ffn_gate_fwd", layer));
        QWEN_TRAIN_CHECK(gemm_forward(batch, w.ffn_norm, *param(QwenTensorRole::ffn_up, layer),
                                      dummy_f32, w.ffn_up, m, F, H, false, "ffn_up_fwd", layer));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * F, 256u,
                                  "swiglu_fwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return swiglu_fwd(w.ffn_gate, w.ffn_up, w.swiglu, m * F).dispatch(gx, gy);
                                  }));
        return gemm_forward(batch, w.swiglu, *param(QwenTensorRole::ffn_down, layer),
                            w.h_mid, output, m, H, F, true, "ffn_down_fwd", layer);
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
                                          const auto table = emb.compute_w.packed.subview(
                                              static_cast<size_t>(shard.spec.elem_offset / 2u),
                                              static_cast<size_t>((shard.spec.elem_count + 1u) / 2u));
                                          return embed_bf16(table, input_ids, first, tokens, H, offset, count).dispatch(gx, gy);
                                      }));
        }
        for (uint32_t l = 0u; l < geometry.layers; ++l) {
            auto &w = config.grad_checkpointing ? shared_workspace : layer_workspaces[l];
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
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * qh * 128u, 128u,
                                  "attn_gate_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return attn_gate_bwd(grad.norm_out, w.gate, w.o_raw, grad.o_raw,
                                                           grad.gate, grad.row_d, m, qh, hd).dispatch(gx, gy);
                                  }));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * qh * 128u, 128u,
                                  "attn_dq_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return attn_dq(w.q, w.k, w.v, grad.o_raw, w.lse, doc_ids,
                                                     grad.row_d, grad.q, m, qh, kvh, hd,
                                                     1.0f / std::sqrt(static_cast<float>(hd)), 1u).dispatch(gx, gy);
                                  }));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * kvh * 128u, 128u,
                                  "attn_dkdv_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return attn_dkdv(w.q, w.k, w.v, grad.o_raw, w.lse, doc_ids,
                                                       grad.row_d, grad.k, grad.v, m, qh, kvh, hd,
                                                       1.0f / std::sqrt(static_cast<float>(hd)), 1u).dispatch(gx, gy);
                                  }));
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
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(vh) * 128u, 128u,
                                  "gdn_recurrent_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return gdn_rec_bwd(w.q, w.k, w.v, w.beta, w.g, doc_ids,
                                                         grad.rec_out, w.chunk_states, scratch_s_dec, scratch_ds,
                                                         grad.dq_vh, grad.dk_vh, grad.v, grad.beta, grad.g,
                                                         grad.d_initial, m, vh, qkh, hd,
                                                         ceil_div(m, kernels::kGdnChunkSize),
                                                         kernels::kGdnChunkSize, 1u).dispatch(gx, gy);
                                  }));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * qkh * hd, 256u,
                                  "gdn_recurrent_reduce_qk", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return gdn_rec_reduce(grad.dq_vh, grad.dk_vh, grad.q, grad.k,
                                                            m, vh, qkh, hd).dispatch(gx, gy);
                                  }));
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
        auto &a_log = *param(QwenTensorRole::gdn_a, layer);
        auto &dt = *param(QwenTensorRole::gdn_dt_bias, layer);
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * gh, 256u,
                                  "gdn_gates_da_db", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return gdn_gates_dadb(w.proj_v, w.aux, a_log.master_f32,
                                                            dt.compute_w.f32, grad.beta, grad.g,
                                                            grad.proj_v, grad.aux, m, gh, 20.0f).dispatch(gx, gy);
                                  }));
        if (a_log.requires_grad || dt.requires_grad) {
            constexpr uint32_t rows_per_block = 16u;
            const auto blocks = ceil_div(m, rows_per_block);
            QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(blocks) * 256u, 256u,
                                      "gdn_gates_dparam_partial", layer, 0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_gates_partial(grad.proj_v, grad.g, w.g, gate_partial,
                                                                   m, gh, blocks, rows_per_block).dispatch(gx, gy);
                                      }));
            auto da = a_log.requires_grad ? a_log.grad : discard_dw[0].view();
            auto ddt = dt.requires_grad ? dt.grad : discard_dw[1].view();
            QWEN_TRAIN_CHECK(dispatch(batch, 2u * gh, 256u, "gdn_gates_dparam_reduce", layer,
                                      0u, 0u, [&](uint gx, uint gy) {
                                          return gdn_gates_reduce(gate_partial, da, ddt, gh, blocks, 1u).dispatch(gx, gy);
                                      }));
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
        auto &down = *param(QwenTensorRole::ffn_down, layer);
        QWEN_TRAIN_CHECK(gemm_dgrad(batch, d_h[0], down, grad.swiglu, m, H, F,
                                    false, "ffn_down_dgrad", layer));
        QWEN_TRAIN_CHECK(gemm_wgrad(batch, d_h[0], w.swiglu, down, m, H, F,
                                    "ffn_down_wgrad", layer));
        QWEN_TRAIN_CHECK(dispatch(batch, static_cast<uint64_t>(m) * F, 256u,
                                  "swiglu_bwd", layer, 0u, 0u, [&](uint gx, uint gy) {
                                      return swiglu_bwd(w.ffn_gate, w.ffn_up, grad.swiglu,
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
        const auto blocks = ceil_div(m, 256u);
        QWEN_TRAIN_CHECK(dispatch(batch, m, 256u, "embed_init_pairs", UINT32_MAX,
                                  0u, 0u, [&](uint gx, uint gy) {
                                      return embed_init(input_ids, keys[0], vals[0], m).dispatch(gx, gy);
                                  }));
        uint32_t src = 0u;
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
            auto &w = config.grad_checkpointing ? shared_workspace : layer_workspaces[layer];
            BufferView<float> input = config.grad_checkpointing ? h_boundaries[layer].view()
                                                                : layer_workspaces[layer].h_in.view();
            if (config.grad_checkpointing) {
                QWEN_PROF_HOST_SCOPE(_prof, "recompute", layer);
                QWEN_TRAIN_CHECK(forward_layer(batch, layer, input, w.h_replay, w));
            }
            {
                QWEN_PROF_HOST_SCOPE(_prof, "bwd", layer);
                QWEN_TRAIN_CHECK(backward_layer(batch, layer, input, w));
            }
            if (config.flush_layers > 0u && (reverse + 1u) % config.flush_layers == 0u) {
                batch.flush(false);
            }
        }
        return embedding_backward(batch);
    }

    [[nodiscard]] Status lm_head(bool backward_pass, float grad_scale, uint32_t loss_index) {
        auto &emb = *param(QwenTensorRole::token_embd, UINT64_MAX);
        luisa::vector<LmHeadShard> shards;
        shards.reserve(emb.shards.size());
        for (auto &shard : emb.shards) {
            LmHeadShard out;
            out.weights.storage = emb.compute_w.storage;
            if (emb.compute_w.storage == WeightStorage::f32_dense) {
                out.weights.f32 = emb.compute_w.f32.subview(static_cast<size_t>(shard.spec.elem_offset),
                                                             static_cast<size_t>(shard.spec.elem_count));
            } else {
                out.weights.packed = emb.compute_w.packed.subview(
                    static_cast<size_t>(shard.spec.elem_offset / 2u),
                    static_cast<size_t>((shard.spec.elem_count + 1u) / 2u));
            }
            out.grad = shard.grad;
            out.vocab_offset = static_cast<uint32_t>(shard.spec.vocab_offset);
            out.vocab_count = static_cast<uint32_t>(shard.spec.vocab_count);
            out.requires_grad = emb.requires_grad;
            shards.emplace_back(out);
        }
        return ce_loss.compute_chunked_lm_head(
            *stream, final_norm, luisa::span<const LmHeadShard>{shards}, labels, tokens,
            static_cast<uint32_t>(geometry.hidden), static_cast<uint32_t>(geometry.vocab),
            std::min(tokens, 64u), config.ignore_index, config.label_smoothing,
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
        if (!accumulate_grads) { QWEN_TRAIN_CHECK(optimizer.zero_grad(*stream, registry)); }
        QWEN_TRAIN_CHECK(upload_batch(batch));
        QwenCommandBatch commands{*stream};
        {
            QWEN_PROF_HOST_SCOPE(_prof, "fwd", UINT32_MAX);
            QWEN_TRAIN_CHECK(forward(commands));
        }
        commands.flush(false);
        QWEN_TRAIN_CHECK(lm_head(true, grad_scale, loss_index));
        QWEN_TRAIN_CHECK(backward(commands));
        commands.flush(false);
        if (loss_out != nullptr) {
            *stream << loss_slots.view(loss_index, 1u).copy_to(luisa::span<float>{loss_out, 1u})
                    << synchronize();
        }
        return Status::success();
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
    auto registry = ParameterRegistry::build_plan(geometry, cfg);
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
    if (auto status = impl.compile_kernels(); !status.ok()) {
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
    QWEN_TRAIN_CHECK(impl.optimizer.compute_grad_norm(*impl.stream, impl.registry,
                                                       impl.config.grad_clip));
    const auto next_step = impl.global_step + 1u;
    if (next_step > UINT32_MAX) {
        return Status::error(StatusCode::unsupported, "portable optimizer step index exceeds uint32");
    }
    QWEN_TRAIN_CHECK(impl.optimizer.step(*impl.stream, impl.registry, lr, next_step));
    float stats[2] = {};
    luisa::vector<float> losses(std::max<uint32_t>(impl.loss_count, 1u), 0.0f);
    *impl.stream << impl.optimizer.stats().copy_to(luisa::span<float>{stats, 2u});
    if (impl.loss_count > 0u) {
        *impl.stream << impl.loss_slots.view(0u, impl.loss_count).copy_to(luisa::span<float>{losses});
    }
    *impl.stream << synchronize();
    impl.global_step = next_step;
    impl.scheduler.step_next();
    impl.accum_index = 0u;
    if (out != nullptr) {
        out->step = impl.global_step;
        out->total_steps = impl.config.max_steps;
        float loss = 0.0f;
        for (uint32_t i = 0u; i < impl.loss_count; ++i) { loss += losses[i]; }
        out->loss = impl.loss_count == 0u ? 0.0f : loss / static_cast<float>(impl.loss_count);
        out->lr = lr;
        out->grad_norm = stats[0];
        const auto &plan = impl.registry.plan();
        out->vram_bytes = plan.fp32_memory_bytes() + plan.optimizer_8bit_bytes +
                          plan.bf16_compute_bytes + plan.fp32_compute_bytes +
                          impl.activation_bytes;
    }
    impl.loss_count = 0u;
    return Status::success();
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
        if (auto s = zero_grad(); !s.ok()) { status = std::move(s); }
        else if (auto s = impl.forward_backward_impl(batch, 1.0f, true, 0u, nullptr); !s.ok()) { status = std::move(s); }
        else {
            impl.loss_count = 1u;
            status = optimizer_step(out);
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
