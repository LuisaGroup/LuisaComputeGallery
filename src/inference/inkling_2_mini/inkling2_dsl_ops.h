#pragma once
// Inkling-2-Mini -- portable LuisaCompute DSL operator set.
//
// Every kernel here is device-independent (DX12 / Vulkan / CUDA). The packed
// weight matmuls, the embedding gather, the elementwise add/copy/zero and the
// greedy argmax are the proven kernels of src/inference/common (they consume the
// exact same packed weight ABI); the Inkling-2-specific operators live here:
//
//   rmsnorm_rows   unit-weight or weighted RMSNorm (one block per row)
//   attn_res_mix   Block Attention Residuals depth mixing (block per (query, token))
//   ctrl_concat    [RMSNorm(cur); RMSNorm(msg)] for the cross-pass control gate
//   ctrl_apply     (1 - tanh(forget)) * x + tanh(gain) * msg
//   shortconv4     causal depthwise conv4 with optional DYNAMIC (mirrored) taps,
//                  slot history in/out and an optional fused residual epilogue
//   head_clip      Q/R (scale, L2 clip, tau) / K (L2 clip) / V (unit RMS) heads
//   kv_append      append K/V of a chunk into the full or ring SWA cache
//   rel_bias       relative-position bias table + learned per-query sink
//   rel_attention  zero-sink online-softmax attention with the sigmoid output gate
//   router_topk    sigmoid + optional bias + top-k + unbiased renormalization
//   situ           SiTU (beta * tanh(g/beta) * sigmoid(g)) * (lb * tanh(u/lb))
//   gather_rows    gather rows by an index list (MoE token gather, LM-head row)
//   moe_reduce     out[t] = sum_k w[t,k] * grouped[slot_rows[t,k]]
//   logit_softcap  x = cap * tanh(x / cap)
//
// All warp collectives pin a 32-lane warp and stay under block-uniform control
// flow; no kernel uses more than 32 KiB of shared memory; every launch is
// overflow-checked on the host and folded into a 2D grid beyond 65535 groups.
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/common/kernels/dsl_ops.h"
#include "inference/inkling_2_mini/inkling2_common.h"

namespace luisa::inkling2
{

// ---------------------------------------------------------------------------
// Kernel signatures (host-side factories; device-free declarations).
// ---------------------------------------------------------------------------
using KInkRmsNorm = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                           compute::Buffer<float>, uint32_t, uint32_t, float,
                                           uint32_t)>;
using KInkMix = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                       compute::Buffer<float>, compute::Buffer<float>, uint32_t,
                                       uint32_t, uint32_t, uint32_t, float)>;
using KInkCtrlConcat = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                              compute::Buffer<float>, uint32_t, uint32_t, float)>;
using KInkCtrlApply = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, uint32_t)>;
using KInkShortConv = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                             uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                             float)>;
using KInkConvHistory = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                               compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                               uint32_t)>;
using KInkHeadClip = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, uint32_t, uint32_t, uint32_t,
                                            uint32_t, float, uint32_t, uint32_t, float)>;
using KInkKvAppend = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t)>;
using KInkRelBias = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                           compute::Buffer<float>, compute::Buffer<float>,
                                           uint32_t, uint32_t, uint32_t, uint32_t)>;
using KInkAttention = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<float>, compute::Buffer<float>,
                                             uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                             uint32_t, uint32_t, uint32_t, uint32_t,
                                             uint32_t)>;
using KInkRouter = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                          compute::Buffer<uint32_t>, compute::Buffer<float>,
                                          uint32_t, uint32_t, uint32_t, float, uint32_t)>;
using KInkSitu = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>, uint32_t,
                                        uint32_t, float, float)>;
using KInkGather = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<uint32_t>,
                                          compute::Buffer<float>, uint32_t, uint32_t)>;
using KInkScatter = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<uint32_t>,
                                           compute::Buffer<float>, uint32_t, uint32_t)>;
using KInkMoeReduce = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                             compute::Buffer<uint32_t>, compute::Buffer<float>,
                                             uint32_t, uint32_t, uint32_t)>;
using KInkSoftcap = compute::Kernel2D<void(compute::Buffer<float>, uint32_t, float)>;

// Host launch plan of a flat (block-per-item or elementwise) dispatch.
struct Inkling2Launch
{
    uint32_t total_x{0u};
    uint32_t total_y{0u};
    uint32_t block{0u};
    [[nodiscard]] bool empty() const noexcept { return total_x == 0u || total_y == 0u; }
};

class Inkling2DslOps
{
public:
    struct Deleter
    {
        void operator()(Inkling2DslOps *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Inkling2DslOps, Deleter>;

    [[nodiscard]] static Result<Ptr> create(compute::Device &device, const Inkling2Geometry &geometry,
                                            Inkling2WeightFormat format, uint32_t w4_group) noexcept;
    // Shared-kernel-only construction (packed matmuls, embedding, RMSNorm rows,
    // kv_append, gather, softcap, add/copy/zero). The Inkling-2-specific kernels
    // are NOT compiled, so no looped-transformer geometry is required; callers
    // such as the DSpark drafter engine use this with their own geometry.
    [[nodiscard]] static Result<Ptr> create_shared(compute::Device &device, uint32_t head_dim,
                                                   Inkling2WeightFormat format,
                                                   uint32_t w4_group) noexcept;
    ~Inkling2DslOps() noexcept = default;
    Inkling2DslOps(const Inkling2DslOps &) = delete;
    Inkling2DslOps &operator=(const Inkling2DslOps &) = delete;

    [[nodiscard]] Inkling2WeightFormat weight_format() const noexcept { return _format; }
    [[nodiscard]] uint32_t weight_group() const noexcept { return _group; }

    // ---- shared packed-weight operators (common kernels) -------------------
    // y[m,n] = sum_k x[m,k] * W[n,k] (+ residual when provided). Chooses the
    // warp-per-row GEMV for M <= 4 and the tiled prefill GEMM otherwise.
    [[nodiscard]] Status packed_matmul(compute::CommandList &cmd,
                                       compute::BufferView<float> x, compute::BufferView<uint32_t> w,
                                       compute::BufferView<float> scales, compute::BufferView<float> y,
                                       uint32_t rows, uint32_t outputs, uint32_t contraction) noexcept;
    [[nodiscard]] Status packed_matmul_with_format(compute::CommandList &cmd,
                                                   Inkling2WeightFormat storage, uint32_t group,
                                                   compute::BufferView<float> x,
                                                   compute::BufferView<uint32_t> w,
                                                   compute::BufferView<float> scales,
                                                   compute::BufferView<float> y, uint32_t rows,
                                                   uint32_t outputs, uint32_t contraction) noexcept;
    // Packed embedding gather (no dequantized copy of the table).
    [[nodiscard]] Status embed(compute::CommandList &cmd, compute::BufferView<uint32_t> ids,
                               compute::BufferView<uint32_t> table, compute::BufferView<float> scales,
                               compute::BufferView<float> out, uint32_t tokens, uint32_t hidden,
                               uint32_t vocab) noexcept;
    // Embedding gather with explicit storage format: the compiled primary
    // format or its BF16 fallback (compiled whenever the primary format is not
    // bf16), so a packed borrowed table can be gathered directly.
    [[nodiscard]] Status embed_with_format(compute::CommandList &cmd,
                                           Inkling2WeightFormat storage, uint32_t group,
                                           compute::BufferView<uint32_t> ids,
                                           compute::BufferView<uint32_t> table,
                                           compute::BufferView<float> scales,
                                           compute::BufferView<float> out, uint32_t tokens,
                                           uint32_t hidden, uint32_t vocab) noexcept;
    [[nodiscard]] Status add(compute::CommandList &cmd, compute::BufferView<float> a,
                             compute::BufferView<float> b, compute::BufferView<float> out,
                             uint32_t count) noexcept;
    [[nodiscard]] Status copy(compute::CommandList &cmd, compute::BufferView<float> src,
                              compute::BufferView<float> dst, uint32_t count) noexcept;
    [[nodiscard]] Status zero_fill(compute::CommandList &cmd, compute::BufferView<float> dst,
                                   uint32_t count) noexcept;

    // ---- Inkling-2 operators ------------------------------------------------
    [[nodiscard]] Status rmsnorm_rows(compute::CommandList &cmd, compute::BufferView<float> x,
                                      compute::BufferView<float> weight, compute::BufferView<float> y,
                                      uint32_t rows, uint32_t dim, float eps,
                                      bool has_weight) noexcept;
    [[nodiscard]] Status attn_res_mix(compute::CommandList &cmd, compute::BufferView<float> states,
                                      compute::BufferView<float> cur, compute::BufferView<float> query,
                                      compute::BufferView<float> out, uint32_t num_blocks,
                                      uint32_t tokens, uint32_t dim, uint32_t num_queries,
                                      float eps) noexcept;
    [[nodiscard]] Status ctrl_concat(compute::CommandList &cmd, compute::BufferView<float> cur,
                                     compute::BufferView<float> msg, compute::BufferView<float> out,
                                     uint32_t tokens, uint32_t dim, float eps) noexcept;
    [[nodiscard]] Status ctrl_apply(compute::CommandList &cmd, compute::BufferView<float> x,
                                    compute::BufferView<float> msg, compute::BufferView<float> gain,
                                    compute::BufferView<float> forget, compute::BufferView<float> out,
                                    uint32_t count) noexcept;
    // Causal shortconv4. `history_in`/`history_out` are views starting at the
    // slot's stream offset; `history_stride` is the slot's full channel count.
    [[nodiscard]] Status shortconv4(compute::CommandList &cmd, compute::BufferView<float> x,
                                    compute::BufferView<float> weight, compute::BufferView<float> dyn,
                                    compute::BufferView<float> history_in,
                                    compute::BufferView<float> history_out,
                                    compute::BufferView<float> residual, compute::BufferView<float> out,
                                    uint32_t tokens, uint32_t channels, uint32_t dyn_heads,
                                    uint32_t dyn_dim, uint32_t history_stride, bool has_dynamic,
                                    bool has_residual, float inv_scale) noexcept;
    // mode: 0 = Q (scale + L2 clip + tau), 1 = K (L2 clip), 2 = V (unit RMS),
    //       3 = R (scale + L2 clip + tau). `clip` is applied for modes 0/1/3.
    [[nodiscard]] Status head_clip(compute::CommandList &cmd, compute::BufferView<float> x,
                                   compute::BufferView<float> scale, compute::BufferView<float> tau,
                                   uint32_t rows, uint32_t heads, uint32_t width, uint32_t mode,
                                   float clip, bool has_scale, bool has_tau, float eps) noexcept;
    [[nodiscard]] Status kv_append(compute::CommandList &cmd, compute::BufferView<float> k_src,
                                   compute::BufferView<float> v_src,
                                   compute::BufferView<float> k_cache,
                                   compute::BufferView<float> v_cache, uint32_t pos0, uint32_t tokens,
                                   uint32_t kv_dim, uint32_t ring_capacity, bool is_ring) noexcept;
    [[nodiscard]] Status rel_bias(compute::CommandList &cmd, compute::BufferView<float> r,
                                  compute::BufferView<float> table,
                                  compute::BufferView<float> sinks, compute::BufferView<float> out,
                                  uint32_t tokens, uint32_t heads, uint32_t rel_dim,
                                  uint32_t extent) noexcept;
    [[nodiscard]] Status rel_attention(compute::CommandList &cmd, compute::BufferView<float> q,
                                       compute::BufferView<float> k_cache,
                                       compute::BufferView<float> v_cache,
                                       compute::BufferView<float> bias,
                                       compute::BufferView<float> gate,
                                       compute::BufferView<float> out, uint32_t tokens,
                                       uint32_t pos0, uint32_t heads, uint32_t kv_heads,
                                       uint32_t head_dim, uint32_t kv_dim, uint32_t rel_extent,
                                       uint32_t window, uint32_t ring_capacity, bool is_swa) noexcept;
    [[nodiscard]] Status router_topk(compute::CommandList &cmd, compute::BufferView<float> logits,
                                     compute::BufferView<float> bias,
                                     compute::BufferView<uint32_t> indices,
                                     compute::BufferView<float> weights, uint32_t tokens,
                                     uint32_t experts, uint32_t top_k, float route_scale,
                                     bool has_bias) noexcept;
    [[nodiscard]] Status situ(compute::CommandList &cmd, compute::BufferView<float> gate_up,
                              compute::BufferView<float> out, uint32_t rows, uint32_t intermediate,
                              float beta, float linear_beta) noexcept;
    [[nodiscard]] Status gather_rows(compute::CommandList &cmd, compute::BufferView<float> src,
                                     compute::BufferView<uint32_t> index,
                                     compute::BufferView<float> dst, uint32_t rows,
                                     uint32_t cols) noexcept;
    // dst[row_index[r], :] = src[r, :] (MoE expert-output scatter into the slots).
    [[nodiscard]] Status scatter_rows(compute::CommandList &cmd, compute::BufferView<float> src,
                                      compute::BufferView<uint32_t> row_index,
                                      compute::BufferView<float> dst, uint32_t rows,
                                      uint32_t cols) noexcept;
    [[nodiscard]] Status moe_reduce(compute::CommandList &cmd, compute::BufferView<float> grouped,
                                    compute::BufferView<float> weights,
                                    compute::BufferView<uint32_t> slot_rows,
                                    compute::BufferView<float> out, uint32_t tokens,
                                    uint32_t top_k, uint32_t hidden) noexcept;
    [[nodiscard]] Status logit_softcap(compute::CommandList &cmd,
                                       compute::BufferView<float> logits, uint32_t count,
                                       float cap) noexcept;

private:
    Inkling2DslOps() noexcept = default;

    [[nodiscard]] static Result<std::pair<uint32_t, uint32_t>> plan_items(uint64_t items,
                                                                         uint32_t block) noexcept;

    Inkling2Geometry _geometry{};
    Inkling2WeightFormat _format{Inkling2WeightFormat::bf16};
    uint32_t _group{0u};

    // Compiled shaders. The argument lists mirror the kernel aliases above.
    compute::Buffer<float> _dummy{};

    compute::Shader1D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>
        _gemv_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
        _gemm_shader{};
    compute::Shader1D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>
        _bf16_gemv_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
        _bf16_gemm_shader{};
    compute::Shader2D<compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
        _embed_shader{};
    compute::Shader2D<compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
        _bf16_embed_shader{};
    compute::Shader1D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t>
        _add_shader{};
    compute::Shader1D<compute::Buffer<float>, compute::Buffer<float>, uint32_t>
        _copy_shader{};
    compute::Shader1D<compute::Buffer<float>, uint32_t>
        _zero_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float, uint32_t>
        _rmsnorm_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, float>
        _mix_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float>
        _ctrl_concat_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t>
        _ctrl_apply_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float>
        _conv_shader{};
 compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
 uint32_t, uint32_t, uint32_t, uint32_t>
 _hist_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t, uint32_t, float>
        _clip_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
        _kv_append_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t>
        _bias_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>
        _attn_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t, float, uint32_t>
        _router_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, uint32_t, uint32_t, float, float>
        _situ_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, uint32_t, uint32_t>
        _gather_shader{};
    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>, uint32_t, uint32_t, uint32_t>
        _moe_reduce_shader{};
 compute::Shader2D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<float>,
 uint32_t, uint32_t>
 _scatter_shader{};
    compute::Shader2D<compute::Buffer<float>, uint32_t, float>
        _softcap_shader{};
};

}// namespace luisa::inkling2
