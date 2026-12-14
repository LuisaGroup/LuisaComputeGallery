#pragma once
// Inkling-2-Mini DSpark drafter -- independent FP64 reference session.
//
// Host-only ground truth of the drafter forward (llama.cpp dflash/dspark
// semantics, Inkling-2 RNN-head variant):
//  * inject(features): per-layer ctx mix -> RMSNorm -> K/V ctx projections ->
//    per-head K RMSNorm -> NeoX RoPE -> KV cache write (mainline); unsloth:
//    fuse(4x4) -> dspark_norm -> per-layer dflare_norm encoder -> shared K/V;
//    also produces f_rnn (mainline markov ctx mix) / hidden (unsloth
//    dspark_hidden_out) of the LAST context position.
//  * draft_block(anchor, k): input rows [normed anchor embedding, mask_0 ..
//    mask_{k-2}], 3 transformer layers with GQA attention over the injected
//    context plus the whole block (block-uniform anchor window on SWA layers,
//    non-causal inside the block), SwiGLU FFN, final RMSNorm, LM head, then the
//    Markov chain: state gate/cand/output GRU over [state | w1[prev] | hidden_i
//    (+ f_rnn)], bias = w2 @ tanh(out) (+ b), softcap(base + bias), greedy
//    argmax chaining.
//
// The borrowed target embedding / LM head are supplied by the caller as dense
// F32 tables (the standalone CLI uses a deterministic synthetic pair; the unit
// tests use small random tables shared with the device engine).
//
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>

#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_dspark_model.h"

namespace luisa::inkling2
{

// Borrowed target tables (rows per token id). Both must cover vocab_padded.
struct DsparkBorrowedTables
{
    luisa::span<const float> token_embd{};// [vocab_padded, H]
    luisa::span<const float> output{};    // [vocab_padded, H] (LM head rows)
};

// Deterministic synthetic borrowed tables (standalone mode). Values are a
// hash-based symmetric field in [-1, 1] scaled by 1/sqrt(H); NOT the real
// Inkling-2 target weights (which are not part of the drafter files).
[[nodiscard]] Result<luisa::vector<float>> dspark_synthetic_table(uint32_t rows, uint32_t cols,
                                                                uint64_t seed) noexcept;
// Packed BF16 form of dspark_synthetic_table: 2 BF16 codes per word, no scales
// (half the device footprint of the FP32 table; standalone --drafter default).
[[nodiscard]] Status dspark_synthetic_packed_bf16_table(uint32_t rows, uint32_t cols,
                                                        uint64_t seed,
                                                        luisa::vector<uint32_t> &words) noexcept;

// Deterministic synthetic target features for the standalone CLI: one
// [num_taps, H] block per token, hash-derived from (token id, tap, channel).
// NOT real target hidden states (the target model is not part of the drafter
// files); it exercises the exact inject/draft pipeline deterministically.
[[nodiscard]] Status dspark_synthetic_features(luisa::span<const uint32_t> tokens,
                                               uint32_t num_taps, uint32_t hidden,
                                               uint64_t seed,
                                               luisa::vector<float> &out) noexcept;

// NeoX rotate-half RoPE of one head row in place (pairs (i, i + rope_dim/2)).
void ref_dspark_rope(double *x, uint32_t head_dim, uint32_t rope_dim, uint32_t pos,
                     double theta) noexcept;

class DsparkRefSession
{
public:
    struct Deleter
    {
        void operator()(DsparkRefSession *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<DsparkRefSession, Deleter>;

    // `weights` and `tables` must outlive the session.
    [[nodiscard]] static Result<Ptr> create(const DsparkHostWeights &weights,
                                            const DsparkBorrowedTables &tables,
                                            uint32_t max_context) noexcept;
    ~DsparkRefSession() noexcept = default;

    [[nodiscard]] Status reset() noexcept;
    // Inject T context positions. features is [T, num_taps, H] (tap-major per
    // token, matching the target's layer_inp concatenation).
    [[nodiscard]] Status inject(luisa::span<const float> features, uint32_t tokens) noexcept;
    // Draft block of `drafts` positions (anchor + drafts-1 mask rows), greedy
    // Markov chain. Returns the drafted ids (size drafts-1) and, when requested,
    // the FINAL position's post-softcap logits over [0, vocab).
    [[nodiscard]] Status draft_block(uint32_t anchor_token, uint32_t drafts,
                                     luisa::vector<uint32_t> &tokens_out,
                                     luisa::vector<float> *final_logits_out) noexcept;
    // Base (pre-Markov) logits of the anchor slot of the last draft_block call
    // over [0, vocab) -- the standalone continuation signal.
    [[nodiscard]] Status anchor_logits(luisa::vector<float> &out) const noexcept;
    [[nodiscard]] uint32_t position() const noexcept { return _position; }
    [[nodiscard]] const DsparkGeometry &geometry() const noexcept { return _weights->geometry; }

private:
    DsparkRefSession() noexcept = default;
    [[nodiscard]] Status run_block(uint32_t anchor_token, uint32_t drafts) noexcept;
    void project(const float *w, uint32_t rows, uint32_t cols, const double *x,
                 uint32_t token_count, double *y) const noexcept;
    void rmsnorm(const double *x, uint32_t rows, uint32_t dim, const float *w,
                 double *y) const noexcept;
    void head_rmsnorm(double *x, uint32_t rows, uint32_t heads, const float *w) const noexcept;

    const DsparkHostWeights *_weights{nullptr};
    DsparkBorrowedTables _tables{};
    uint32_t _max_context{0u};
    uint32_t _position{0u};

    // KV caches: [L][max_context][kv_dim], linear (context only; the block's
    // own K/V live in the per-block scratch below).
    luisa::vector<luisa::vector<double>> _k_cache;
    luisa::vector<luisa::vector<double>> _v_cache;
    // f_rnn / unsloth hidden of the LAST injected position.
    luisa::vector<double> _context_state;// [H] mainline f_rnn, [R] unsloth hidden

    // per-block scratch
    luisa::vector<double> _cur;      // [B, H]
    luisa::vector<double> _norm;     // [B, H]
    luisa::vector<double> _q;        // [B, q_dim]
    luisa::vector<double> _k;        // [B, kv_dim]
    luisa::vector<double> _v;        // [B, kv_dim]
    luisa::vector<double> _attn;     // [B, q_dim]
    luisa::vector<double> _gate;     // [B, F]
    luisa::vector<double> _up;       // [B, F]
    luisa::vector<double> _ffn;      // [B, H]
    luisa::vector<double> _hidden;   // [B, H] post output_norm
    luisa::vector<double> _base;     // [B, vocab] LM-head logits
    luisa::vector<double> _state;    // [R]
    luisa::vector<double> _joint;    // [joint_cols]
    luisa::vector<double> _gru;      // [3R]
    luisa::vector<double> _bias;     // [vocab]
    luisa::vector<double> _col;      // [vocab]
    luisa::vector<uint32_t> _drafted;// [drafts-1]
    // inject scratch
    luisa::vector<double> _mix;      // [T, H]
    luisa::vector<double> _enc;      // [T, H] unsloth encoder stream
    luisa::vector<double> _proj_k;   // [T, kv_dim]
    luisa::vector<double> _proj_v;   // [T, kv_dim]
};

}// namespace luisa::inkling2
