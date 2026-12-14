#pragma once
// Inkling-2-Mini -- independent FP64 (double accumulation) reference oracles and
// the complete stateful reference session.
//
// Host-only: this module never includes a device header and never allocates GPU
// memory. It is the semantic ground truth of the engine:
//  * every nontrivial operator of 01_architecture_and_math.md section 3 has a
//    standalone oracle here (mix / loop control / shortconv4 / relative attention
//    with sinks and zero-sink softmax / router / SiTU / logit softcap);
//  * Inkling2MockRefSession runs the WHOLE looped schedule (prelude, three core
//    passes with the cross-pass bank and the reset, epilogue, output head) over a
//    dense F32 mock checkpoint in double precision, maintaining the 48 virtual KV
//    slots and the shortconv4 history, so the engine's logits and its greedy token
//    sequence can be proven against it for single-shot prefill, chunked prefill
//    and multi-step decode.
//
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>

#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_model.h"

namespace luisa::inkling2
{

// Sliding-window ring capacity of one SWA virtual slot:
//   min(max_context, align_up_64(sliding_window + max_prefill_chunk))
// which is what guarantees that a whole prefill chunk can be appended before
// attention reads it back (02_memory_weights_and_mock.md section 3.1).
[[nodiscard]] uint32_t inkling2_swa_ring_capacity(const Inkling2Geometry &geometry,
                                                  uint32_t max_context,
                                                  uint32_t max_prefill_chunk) noexcept;

// ---------------------------------------------------------------------------
// Standalone operator oracles (double precision, no engine state).
// ---------------------------------------------------------------------------
// y = x * rsqrt(mean(x^2) + eps) [* w when `weight` is non-null].
void ref_inkling2_rmsnorm(const double *x, uint32_t rows, uint32_t dim, const float *weight,
                          double eps, double *y) noexcept;
// AttnRes depth mixing: `states` holds num_states = num_blocks + 1 raw [T, H]
// states (blocks first, current last); `query` is [n_queries, H]; `out` is
// [n_queries, T, H].
void ref_inkling2_attn_res_mix(const double *states, uint32_t num_states, uint32_t rows,
                               uint32_t dim, const float *query, uint32_t n_queries,
                               double *out) noexcept;
// Cross-pass control gate: out = (1 - tanh(forget)) * x + tanh(gain) * msg with
//   h = down @ [norm(x); norm(msg)], gain = gain_w @ h, forget = forget_w @ h.
void ref_inkling2_loop_control(const double *x, const double *msg, uint32_t rows, uint32_t dim,
                               const float *ctrl_down, const float *ctrl_gain,
                               const float *ctrl_forget, uint32_t rank, double eps,
                               double *out) noexcept;
// Causal shortconv4: out[t,c] = (x[t,c] + sum_j padded[t+j,c]*w_static[c,j]
//   [+ sum_lag padded[t+3-lag,c]*dyn[t, c/dyn_dim, lag]]) * inv_scale.
// `history_in`/`history_out` use the same channel stride as `x`.
void ref_inkling2_shortconv4(const double *x, uint32_t rows, uint32_t channels,
                             const float *w_static, const double *dyn, uint32_t dyn_dim,
                             uint32_t n_dyn_heads, const double *history_in, double *out,
                             double *history_out, uint32_t kernel, bool has_dynamic) noexcept;
// Zero-sink relative attention over a LINEAR kv cache (full-attention layers):
// scores from q/k_cache with the bias table, softmax including the virtual sink
// whose value is zero, then the weighted V sum for one (query position, head).
void ref_inkling2_rel_attention(const double *q, const double *k_cache, const double *v_cache,
                                uint32_t kv_dim, uint32_t head_dim, uint32_t n_head,
                                uint32_t n_kv_head, uint32_t q_head, uint32_t pos_q,
                                uint32_t k_begin, const double *bias_row, uint32_t rel_extent,
                                double *out_head) noexcept;
// sigmoid router + optional bias + top-k + unbiased renormalization * route_scale.
void ref_inkling2_moe_router_topk(const float *logits, const float *bias, uint32_t experts,
                                  uint32_t top_k, float route_scale, uint32_t *indices_out,
                                  double *weights_out) noexcept;
// SiTU activation over one expert's [rows, 2I] gate/up projection.
void ref_inkling2_situ(const double *gate_up, uint32_t rows, uint32_t intermediate,
                       float beta, float linear_beta, double *out) noexcept;
// x = cap * tanh(x / cap) in place (skipped when cap <= 0).
void ref_inkling2_logit_softcap(double *logits, uint32_t count, float cap) noexcept;

// ---------------------------------------------------------------------------
// Full looped reference session.
// ---------------------------------------------------------------------------
class Inkling2MockRefSession
{
public:
    struct Deleter
    {
        void operator()(Inkling2MockRefSession *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Inkling2MockRefSession, Deleter>;

    // `weights` must outlive the session.
    [[nodiscard]] static Result<Ptr> create(const Inkling2HostWeights &weights,
                                            uint32_t max_context,
                                            uint32_t max_prefill_chunk) noexcept;
    ~Inkling2MockRefSession() noexcept = default;
    Inkling2MockRefSession(const Inkling2MockRefSession &) = delete;
    Inkling2MockRefSession &operator=(const Inkling2MockRefSession &) = delete;

    [[nodiscard]] Status reset() noexcept;
    // Append `tokens` to the context and (when `logits_out` is non-null) return
    // the FP32 logits of the LAST appended token over [0, vocab_size_unpadded).
    [[nodiscard]] Status prefill(luisa::span<const uint32_t> tokens,
                                 luisa::vector<float> *logits_out) noexcept;
    [[nodiscard]] Status decode(uint32_t token, luisa::vector<float> *logits_out) noexcept;
    [[nodiscard]] uint32_t position() const noexcept { return _position; }
    [[nodiscard]] uint32_t max_context() const noexcept { return _max_context; }
    [[nodiscard]] uint32_t max_prefill_chunk() const noexcept { return _max_prefill_chunk; }
    [[nodiscard]] uint64_t total_layer_visits() const noexcept { return _layer_visits; }

private:
    Inkling2MockRefSession() noexcept = default;
    [[nodiscard]] Status run(luisa::span<const uint32_t> tokens, luisa::vector<float> *logits_out) noexcept;
    [[nodiscard]] Status run_layer(uint32_t pass, uint32_t ip, uint32_t token_count) noexcept;
    [[nodiscard]] Status run_attention(uint32_t pass, uint32_t ip, uint32_t il,
                                       uint32_t token_count) noexcept;
    [[nodiscard]] Status run_moe(uint32_t pass, uint32_t ip, uint32_t il,
                                 uint32_t token_count) noexcept;
    // Generic depth mixing over a raw state list (blocks + current).
    [[nodiscard]] Status mix_states(const double *const *states, uint32_t count,
                                    uint32_t token_count, const float *query,
                                    uint32_t n_queries, double *out) noexcept;
    // Depth mixing over the current block stack plus `cur`.
    [[nodiscard]] Status mix_blocks(uint32_t num_blocks, const double *cur, uint32_t token_count,
                                    const float *query, uint32_t n_queries, double *out) noexcept;
    void project(const float *weight, uint32_t rows, uint32_t cols, const double *x,
                 uint32_t row_count, double *y) const noexcept;
    // Copy the [history_length, channels] slice of a virtual slot's history at
    // `channel_offset` into `out` (and back).
    void load_history(uint32_t il, uint32_t channel_offset, uint32_t channels,
                      double *out) const noexcept;
    void store_history(uint32_t il, uint32_t channel_offset, uint32_t channels,
                       const double *in) noexcept;
    [[nodiscard]] uint32_t kv_index(uint32_t il, uint32_t pos) const noexcept;

    const Inkling2HostWeights *_weights{nullptr};
    Inkling2Geometry _geometry{};
    uint32_t _max_context{0u};
    uint32_t _max_prefill_chunk{0u};
    uint32_t _position{0u};
    uint32_t _current_tokens{0u};
    uint32_t _num_blocks{0u};
    uint32_t _num_prelude_blocks{0u};
    uint32_t _bank_count{0u};
    uint64_t _layer_visits{0u};

    // ---- per-step activations (reused) ------------------------------------
    luisa::vector<double> _cur;           // [T, H]
    luisa::vector<double> _inp_sa;        // [T, H]
    luisa::vector<double> _ffn_inp;       // [T, H]
    luisa::vector<double> _prelude;       // [T, H]
    luisa::vector<double> _blocks;        // [max_blocks, T, H]
    luisa::vector<double> _prelude_blocks;// [max_blocks, T, H] snapshot
    luisa::vector<double> _bank;          // [max_bank, T, H]
    luisa::vector<double> _bank_out;      // [T, H]
    luisa::vector<double> _messages;      // [4, T, H]
    luisa::vector<double> _mix_out;       // [4, T, H]
    luisa::vector<double> _mix_states;    // [(max_blocks + 1), T, H]
    luisa::vector<const double *> _state_ptrs;
    luisa::vector<double> _tau;           // [T]
    // attention workspace
    luisa::vector<double> _attn_in[3];// [T, H]
    luisa::vector<double> _q;         // [T, q_dim]
    luisa::vector<double> _k;         // [T, kv_dim]
    luisa::vector<double> _v;         // [T, kv_dim]
    luisa::vector<double> _conv_kv;   // [T, kv_dim]
    luisa::vector<double> _r;         // [T, rel_dim]
    luisa::vector<double> _sinks;     // [T, n_head]
    luisa::vector<double> _gate;      // [T, q_dim]
    luisa::vector<double> _dyn;       // [T, K_conv * n_kv]
    luisa::vector<double> _conv_scratch;// [T, C]
    luisa::vector<double> _hist_scratch;// [K_conv - 1, C]
    luisa::vector<double> _attn_out;  // [T, q_dim]
    luisa::vector<double> _attn_acc;  // [head_dim] online-softmax accumulator
    luisa::vector<double> _bias;      // [T, n_head, rel_extent + 1]
    luisa::vector<double> _moe_x;     // [T, H]
    luisa::vector<double> _moe_logits;// [T, E]
    luisa::vector<double> _moe_out;   // [T, H]
    luisa::vector<double> _expert_gu; // [T, 2I]
    luisa::vector<double> _expert_act;// [T, I]
    luisa::vector<double> _expert_y;  // [T, H]
    luisa::vector<uint32_t> _router_indices;// [T, top_k]
    luisa::vector<double> _router_weights;  // [T, top_k]
    luisa::vector<double> _logits;          // [V_unpad]

    // ---- recurrent state ---------------------------------------------------
    luisa::vector<luisa::vector<double>> _k_cache;
    luisa::vector<luisa::vector<double>> _v_cache;
    luisa::vector<double> _conv_history;// [L_virt][K_conv - 1][conv_channels]
};

}// namespace luisa::inkling2
