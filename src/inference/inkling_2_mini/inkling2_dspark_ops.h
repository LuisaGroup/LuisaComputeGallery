#pragma once
// Inkling-2-Mini DSpark drafter -- portable DSL operator set.
//
// The packed BF16/Q8_0 matmuls, embedding gather, RMSNorm rows, residual add,
// copy and zero-fill are the SHARED proven kernels (Inkling2DslOps); this module
// adds the drafter-specific operators:
//
//   rope_heads      NeoX rotate-half RoPE over [rows, heads, head_dim] in place
//   head_norm       weighted per-head RMSNorm in place ([rows, heads, hd])
//   block_input     anchor (normed embedding) + mask rows -> [B, H]
//   block_attention GQA attention over the linear KV cache plus the block's own
//                   K/V; non-causal inside the block, block-uniform anchor
//                   window on SWA layers; one warp per (token, head)
//   swiglu          out = silu(gate) * up
//   tap_mix         out[t] = rmsnorm(sum_j mix[j] * feats[t, j]) * norm
//   gru_step        state = sigmoid(g0)*state + (1-sigmoid(g0))*tanh(g1);
//                   markov = tanh(g2)   (g = joint_proj @ joint + bias)
//   markov_combine  col = softcap(base_i + w2 @ markov + w2_bias)
//
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_dsl_ops.h"
#include "inference/inkling_2_mini/inkling2_dspark_model.h"

namespace luisa::inkling2
{

class DsparkOps
{
public:
    struct Deleter
    {
        void operator()(DsparkOps *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<DsparkOps, Deleter>;

    // `shared` provides the packed-matmul/embedding/rmsnorm/elementwise kernels
    // compiled for `format`; it must outlive this operator set.
    [[nodiscard]] static Result<Ptr> create(compute::Device &device, const DsparkGeometry &geometry,
                                            Inkling2DslOps &shared) noexcept;
    ~DsparkOps() noexcept = default;

    [[nodiscard]] Status rope_heads(compute::CommandList &cmd, compute::BufferView<float> x,
                                    uint32_t rows, uint32_t heads, uint32_t pos0) noexcept;
    [[nodiscard]] Status head_norm(compute::CommandList &cmd, compute::BufferView<float> x,
                                   compute::BufferView<float> weight, uint32_t rows,
                                   uint32_t heads) noexcept;
    // embd: [B, H] raw anchor embeddings (only row 0 is read); mask: [mask_rows, H].
    [[nodiscard]] Status block_input(compute::CommandList &cmd, compute::BufferView<float> embd,
                                     compute::BufferView<float> mask, compute::BufferView<float> out,
                                     uint32_t drafts) noexcept;
    // q [B, n_head, hd]; block_k/v [B, kv_dim]; caches [capacity, kv_dim].
    [[nodiscard]] Status block_attention(compute::CommandList &cmd, compute::BufferView<float> q,
                                         compute::BufferView<float> block_k,
                                         compute::BufferView<float> block_v,
                                         compute::BufferView<float> k_cache,
                                         compute::BufferView<float> v_cache,
                                         compute::BufferView<float> out, uint32_t drafts,
                                         uint32_t pos0, bool is_swa) noexcept;
    [[nodiscard]] Status swiglu(compute::CommandList &cmd, compute::BufferView<float> gate,
                                compute::BufferView<float> up, compute::BufferView<float> out,
                                uint32_t count) noexcept;
    // feats [tokens, taps, H]; mix [taps]; norm [H]; out [tokens, H].
    [[nodiscard]] Status tap_mix(compute::CommandList &cmd, compute::BufferView<float> feats,
                                 compute::BufferView<float> mix, compute::BufferView<float> norm,
                                 compute::BufferView<float> out, uint32_t tokens) noexcept;
    // gru [3R] (bias already added), state [R] in/out, markov [R] out.
    [[nodiscard]] Status gru_step(compute::CommandList &cmd, compute::BufferView<float> gru,
                                  compute::BufferView<float> state,
                                  compute::BufferView<float> markov) noexcept;
    // col[v] = softcap(base[i*base_stride+v] + w2[v,:] . markov + w2_bias[v]);
    // w2 packed; base_stride is the LM-head row pitch (vocab_padded).
    // `w2_storage` selects the BF16 or Q8_0 packed decode path.
    [[nodiscard]] Status markov_combine(compute::CommandList &cmd, compute::BufferView<float> base,
                                        uint32_t slot, compute::BufferView<uint32_t> w2,
                                        compute::BufferView<float> w2_scales,
                                        compute::BufferView<float> w2_bias,
                                        compute::BufferView<float> markov,
                                        compute::BufferView<float> col,
                                        Inkling2WeightFormat w2_storage) noexcept;

private:
    DsparkOps() noexcept = default;
    [[nodiscard]] static Result<std::pair<uint32_t, uint32_t>> plan_items(uint64_t items,
                                                                        uint32_t block) noexcept;

    DsparkGeometry _geometry{};
    Inkling2DslOps *_shared{nullptr};
    compute::Shader2D<compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                      uint32_t, float>
        _rope_shader;
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                      float>
        _head_norm_shader;
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      uint32_t, uint32_t, uint32_t>
        _block_input_shader;
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
        _attn_shader;
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      uint32_t>
        _swiglu_shader;
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      compute::Buffer<float>, uint32_t, uint32_t, uint32_t, float>
        _tap_mix_shader;
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      uint32_t>
        _gru_shader;
    compute::Shader2D<compute::Buffer<float>, uint32_t, compute::Buffer<uint32_t>,
                      compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      compute::Buffer<float>, uint32_t, uint32_t, uint32_t, float, uint32_t>
        _combine_bf16_shader;
    compute::Shader2D<compute::Buffer<float>, uint32_t, compute::Buffer<uint32_t>,
                      compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      compute::Buffer<float>, uint32_t, uint32_t, uint32_t, float, uint32_t>
        _combine_q8_shader;
};

}// namespace luisa::inkling2
