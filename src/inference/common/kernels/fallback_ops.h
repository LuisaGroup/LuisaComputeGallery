#pragma once
// Qwen3.5-4B text-only inference -- CPU `fallback` backend realizations.
//
// ---------------------------------------------------------------------------
// WHY THIS FILE EXISTS
// ---------------------------------------------------------------------------
// LuisaCompute's `fallback` backend rejects every kernel whose
// `allowed_warp_size() != 1` (src/backends/fallback/fallback_device.cpp), and its
// LLVM code generator simulates block synchronization with LLVM COROUTINES: any
// kernel that contains a `sync_block()` is lowered to one coroutine per thread
// plus a resume/destroy scheduler, which is an order of magnitude slower than the
// plain flat per-thread loop it emits for a kernel without a barrier. The ordinary
// Qwen operators in "inference/common/kernels/dsl_ops.h" are warp-collective by design (one 32-lane
// warp per row, `warp_active_sum`/`warp_active_max`, shared staging + sync_block),
// so they can neither run nor perform on the fallback device.
//
// This header declares a DEDICATED group of warp-size-1 realizations of exactly
// the operators the decode/prefill engine needs on the CPU:
//
//   * every kernel pins `set_warp_size(1u)` and NEVER touches a warp intrinsic
//     (`warp_lane_id`, `warp_active_sum`, `warp_active_max`, `warp_read_lane`, ...);
//   * every INFERENCE kernel (1..11 below) uses NO `Shared<T>` and NO
//     `sync_block()`, so the fallback backend emits its fast flat loop. A whole
//     row (norm, QK-norm, gated norm, k/v head, attention head, GDN value column)
//     is therefore owned by ONE thread that runs the reduction serially;
//   * only the two optional device-sampler kernels (12a/12b) keep
//     `set_block_size(qwen_sample_radix_lanes, 1u, 1u)` and replace the warp
//     reduction with a `Shared<T>` binary tree, because the sampler's launch
//     geometry (`QwenDeviceSamplePlan`) is shared with the GPU path.
//
// BLOCK SIZE: 32, NOT 1. LuisaCompute's DSL validates every block size with
// luisa_compute_validate_block_size(), which requires a thread count that is a
// multiple of 32 (`set_block_size(1, 1, 1)` is REJECTED at build time), so each of
// these kernels pins a 32-thread block. With warp size 1 those 32 threads are
// completely INDEPENDENT -- no lane id, no collective, no barrier -- so a kernel
// still has exactly ONE work item per thread and the plans below use
// `plan_qwen_threads(count, 32u)` (the extra tail threads of the rounded launch
// guard themselves out, exactly like every other Qwen operator). The sampler
// kernels keep the reference 256-thread block.
//
// Everything else -- the weight-storage ABI (bf16 / fp8_e4m3 / q8_0 / w4), the
// KV-cache dtype/layout contract (QwenKvStorage), the per-operator math, the
// epilogues, the guards and the launch-plan envelope -- is IDENTICAL to the
// reference kernels in "inference/common/kernels/dsl_ops.cpp": the same `Qwen*Kernel` type aliases and
// the same helper types are reused, so a caller can swap a factory without
// changing a single argument, and the results differ only by FP32
// reassociation (a single thread sums a row in ascending index order instead of
// a 32-lane warp tree; the ordering is documented per operator below).
//
// NOT here on purpose (the reference realizations stay the only ones):
//   * packing/embedding gather, copy/residual utilities (already one thread per
//     element, no warp intrinsic -> they run unmodified on the fallback device);
//   * the WY/UT GDN chunk-64 prefill kernel (block-cooperative by construction:
//     it stages a chunk in shared memory);
//   * split-KV decode attention (block-cooperative) and the tiled prefill
//     attention; the fallback path uses the single-thread-per-head decode
//     realization below and the reference causal prefill where it is required.
#include "inference/common/kernels/dsl_ops.h"

namespace luisa::inference::dsl {

// ---------------------------------------------------------------------------
// Fallback geometry constants.
// ---------------------------------------------------------------------------
// Warp size every kernel in this group pins (the only value the fallback backend
// accepts; it is also what makes the plan's `warp_size` field exact).
inline constexpr uint32_t qwen_fallback_warp_size = 1u;
// Value-column chunk of the fallback GDN recurrence: one thread owns 16
// contiguous state columns (one 64 B cache line / one AVX-512 zmm vector) of
// ONE V head. Launched with one 32-thread block per V head (`v_heads` blocks =
// 32 blocks on 32 cores), with 8 active threads per block for `head_dim = 128`.
inline constexpr uint32_t qwen_fallback_v_chunk = 16u;

// ---------------------------------------------------------------------------
// 1. Zero-centered RMSNorm (FP32): y = x * rsqrt(mean(x^2)+eps) * w_direct.
// One thread per row of `dim`; identical three epilogues (plain / residual /
// snapshot) and the same `sum_out` contract as make_qwen_rmsnorm_kernel. The
// sum of squares is accumulated in ascending row order by the single owning
// thread (a 32-lane warp tree on the GPU path), and the second pass re-reads x
// (plain) or sum_out (residual/snapshot) exactly like the reference.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenRmsNormKernel make_qwen_fallback_rmsnorm_kernel(
    QwenNormEpilogue epilogue) noexcept;
// One thread per row (`plan_qwen_threads(rows, 32u)`). Fails closed when `dim` or
// `rows * dim` leaves the uint32 kernel index envelope.
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_rmsnorm_dispatch(
    uint64_t rows, uint64_t dim) noexcept;

// ---------------------------------------------------------------------------
// 2. Packed GEMV: y[m,n] = sum_k x[m,k]*W[n,k] (+residual[m,n]).
// One thread per output row `n` (blocks of 32 threads), FP32 accumulation over K
// in ascending order. The inner dot is the CPU-oriented
// `qwen_fallback_dot_packed`: a packed-WORD loop with independent FP32
// accumulators (4 words = 8 elements at a time for bf16, one FP32 scale load per
// 32-element q8_0 block / per scale group for q8_0, fp8_e4m3 and w4) and an exact
// per-element fallback for a ragged K/group. Same ABI, same epilogues, same
// `kQwenGemvMaxM` bound as make_qwen_gemv_kernel; the reduction order differs
// (single thread, ascending K) so results agree to FP32 reassociation.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGemvKernel make_qwen_fallback_gemv_kernel(
    QwenWeightFormat format, QwenMatmulEpilogue epilogue) noexcept;
// `plan_qwen_threads(n, 32u)` after the reference geometry checks (M in
// [1, kQwenGemvMaxM], m*k / n*k / m*n inside uint32).
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gemv_dispatch(
    uint64_t m, uint64_t n, uint64_t k) noexcept;

// ---------------------------------------------------------------------------
// 3. Packed GEMM prefill: identical (row, col) recovery and epilogue as
// make_qwen_gemm_kernel, one thread per output element, blocks of (16, 16, 1),
// calling the same CPU-oriented packed dot. Use the EXISTING
// plan_qwen_gemm_dispatch(rows, n, k) for the launch shape.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGemmKernel make_qwen_fallback_gemm_kernel(
    QwenWeightFormat format, QwenMatmulEpilogue epilogue) noexcept;

// ---------------------------------------------------------------------------
// 4. Fused FFN decode (gate + up + SwiGLU). One thread per FFN channel, ONE pass
// over x that feeds BOTH the gate and the up dot (so every activation element is
// loaded once per K), block-hoisted scales for q8_0/fp8_e4m3/w4 and 4-word
// unrolling for bf16; `out[row] = silu(gate_acc) * up_acc` exactly like
// make_qwen_ffn_decode_kernel.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenFfnDecodeKernel make_qwen_fallback_ffn_decode_kernel(
    QwenWeightFormat format) noexcept;
// `plan_qwen_threads(f, 32u)`; the SAME fail-closed format alignment contract as
// plan_qwen_ffn_decode_dispatch (whole packed words, q8_0 = group 32 geometry,
// w4 group in {32,64,128}, fp8 k % 4 == 0 with a 4-aligned group).
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_ffn_decode_dispatch(
    uint64_t f, uint64_t k, QwenWeightFormat format, uint32_t group) noexcept;

// ---------------------------------------------------------------------------
// 5. Fused attention prepare: [Q|gate] split + per-head QK RMSNorm + partial
// NeoX rotate-half RoPE (+ optional K/V append), one thread per
// (token, head, kind) row of the SAME total_rows = q_rows + k_rows + v_rows
// mapping (kind order Q, K, V). Because one thread owns the WHOLE head it
// evaluates each RoPE pair ONCE per pair index p (x0, x1, one qwen_rope_pair)
// and writes both channels, then passes the unrotated tail [rope_dim, head_dim)
// through -- the reference warp form recomputes the pair from two lanes.
// Position source: the `positions` buffer unless `implicit_position_ramp`
// (pos0 + t), and state[qwen_dec_state_position] for the device-state variant.
// Arithmetic, norm epilogue, gate copy, cache slot and the `base + t <
// cache_capacity` guard are the reference ones.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenAttnPrepareKernel make_qwen_fallback_attn_prepare_kernel(
    bool append_kv, bool implicit_position_ramp, QwenKvStorage kv) noexcept;
[[nodiscard]] QwenAttnPrepareDevKernel make_qwen_fallback_attn_prepare_dev_kernel(
    bool append_kv, QwenKvStorage kv) noexcept;
// `plan_qwen_threads(tokens * (cfg.q_heads + 2*cfg.kv_heads), 32u)`.
// NOTE: the config type is QwenDslConfig -- the type dsl_ops.h declares and the
// reference plan_qwen_attn_prepare_dispatch takes.
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_attn_prepare_dispatch(
    uint64_t tokens, const QwenDslConfig &cfg) noexcept;

// ---------------------------------------------------------------------------
// 6. FP8 E4M3 KV append with online per-(kv_head, 64-position block) scales.
// One thread per (touched 64-position block, kv_head) instead of one 128-thread
// CTA; the same two-phase algorithm as qwen_kv_append_fp8_region runs serially in
// that single thread, so the block maximum is a plain in-thread maximum (no
// warp/shared reduction) and the scale-grow decision plus the whole-prefix
// rewrite are bit-identical to the block-cooperative realization.
// K then V, same scale slots, same code index, same RNE E4M3 encode.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenKvAppendFp8Kernel make_qwen_fallback_kv_append_fp8_kernel(
    QwenKvStorage kv, bool device_state) noexcept;
// `plan_qwen_threads(blocks_touched * kv_heads, 32u)` with blocks_touched =
// ceil((pos0 mod 64 + tokens) / 64); the same fail-closed storage/geometry checks
// as plan_qwen_kv_append_fp8_dispatch.
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_kv_append_fp8_dispatch(
    uint64_t pos0, uint64_t tokens, uint64_t kv_heads, QwenKvStorage kv) noexcept;

// ---------------------------------------------------------------------------
// 7. Single-query GQA decode attention with the sigmoid output gate. One thread
// per q_head: the query row is cached once, then every key runs the same FP32
// online softmax (running max, correction, weight, running sum, rescaled
// accumulator) over the whole head_dim; `qwen_kv_load_at` handles all three KV
// dtypes (f32 / bf16 / fp8_e4m3) and both layouts (position_major / blocked64),
// including the per-(head, 64-block) FP8 scale. The key count comes from the host
// argument (reference) or state[qwen_dec_state_kv_len] (device-state variant),
// clamped to `capacity` in both.
// ---------------------------------------------------------------------------
[[nodiscard]] QwenAttnDecodeKernel make_qwen_fallback_attn_decode_kernel(
    QwenKvStorage kv) noexcept;
[[nodiscard]] QwenAttnDecodeDevKernel make_qwen_fallback_attn_decode_dev_kernel(
    QwenKvStorage kv) noexcept;
// `plan_qwen_threads(q_heads, 32u)`.
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_attn_decode_dispatch(
    uint64_t q_heads) noexcept;

// ---------------------------------------------------------------------------
// 8. GDN alpha/beta decode gates: one thread per (head, kind) row of
// `2 * heads`, packed dot over K, then the reference epilogues
//   beta = sigmoid(acc)
//   g    = ssm_a * softplus(acc + dt_bias)   (threshold branch preserved)
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGdnDecodeGatesKernel make_qwen_fallback_gdn_decode_gates_kernel(
    QwenWeightFormat format) noexcept;
// `plan_qwen_threads(heads * 2u, 32u)`; the same fail-closed format alignment
// contract as plan_qwen_fallback_ffn_decode_dispatch.
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_decode_gates_dispatch(
    uint64_t heads, uint64_t k, QwenWeightFormat format, uint32_t group) noexcept;

// ---------------------------------------------------------------------------
// 9. GDN Q/K L2 norm (+ Q scale): one thread per (token, qk_head) row, both the Q
// and the K row of that pair; FLA/HF form x * rsqrt(sum(x*x) + eps) with eps
// INSIDE the rsqrt, q additionally scaled by 1/sqrt(head_dim).
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGdnQkNormKernel make_qwen_fallback_gdn_qk_l2norm_kernel() noexcept;
// `plan_qwen_threads(tokens * qk_heads, 32u)`.
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_qk_norm_dispatch(
    uint64_t tokens, uint64_t qk_heads) noexcept;

// ---------------------------------------------------------------------------
// 10. GDN delta-rule recurrence (decode and recurrent prefill). `head_dim` is
// partitioned into contiguous chunks of `qwen_fallback_v_chunk` (32) value
// columns: one thread owns one chunk of one V head and walks the token axis in
// causal order, so the per-token decay / err / rank-1 update / output dot are
// per-thread serial reductions over the key axis (no shared staging, no barrier,
// no warp collective). State [v_heads, head_dim, head_dim] is read and written
// in place at the reference indices; the V head pairs with QK head
// `h % qk_heads` (tiled GGUF order) and the V source is the packed conv output at
// `v_offset + h*head_dim`. Exactly the reference recurrence
//   S <- S*exp(g) ;  err = beta*(v - <S,k>) ;  S += k^T err ;  o = S q
// with the per-thread FP32 order (alpha applied before the dot, beta factored
// into err).
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGdnRecurrentKernel make_qwen_fallback_gdn_recurrent_kernel() noexcept;
// `plan_qwen_threads(v_heads * ceil(head_dim / 32), 32u)`.
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_recurrent_dispatch(
    uint64_t v_heads, uint64_t head_dim) noexcept;

// ---------------------------------------------------------------------------
// 11. GDN gated output RMSNorm: one thread per (token, v_head) row;
// y = o * rsqrt(mean(o^2)+eps) * norm_w * silu(z), DIRECT weight, norm BEFORE
// the SiLU gate (identical to make_qwen_gdn_gated_norm_kernel).
// ---------------------------------------------------------------------------
[[nodiscard]] QwenGdnGatedNormKernel make_qwen_fallback_gdn_gated_norm_kernel() noexcept;
// `plan_qwen_threads(tokens * heads, 32u)`.
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_gated_norm_dispatch(
    uint64_t tokens, uint64_t heads) noexcept;

// ---------------------------------------------------------------------------
// 12. Device-sampler filtered chain (OPTIONAL; the only kernels here that use
// shared memory). The radix histogram and the tie counter keep the reference
// launch geometry -- 64 blocks x qwen_sample_radix_lanes(256) threads -- so
// QwenDeviceSamplePlan is unchanged, and replace the `warp_active_sum` block
// reduction with a Shared<T> binary tree (2 KiB: one uint + one float per lane)
// run once per radix bin / once for the tie count. Counts are exact integers;
// the FP32 weight totals are re-associated (tree order instead of warp order).
// ---------------------------------------------------------------------------
[[nodiscard]] QwenSampleRadixHistKernel make_qwen_fallback_sample_radix_hist_kernel() noexcept;
[[nodiscard]] QwenSampleTieCountKernel make_qwen_fallback_sample_tie_count_kernel() noexcept;

// ---------------------------------------------------------------------------
// 13. SIMD-vectorized (`float4` + `uint4` + `fma`) & bubble-free fallback
// kernels for CPU inference (BF16 / Q8_0 / FP8_E4M3).
//
// Motivation (measured by scripts/benchmark_qwen_fallback_profile.py):
//   * Scalar `Buffer<float>` / `Buffer<uint>` dots triggered `vgatherqps` and
//     zero `vfmadd` instructions in LLVM codegen;
//   * 32-row blocks left 33% tail-idle bubbles on `N = 2560` (80 blocks on 32
//     cores) and 93.75% idle cores on `gdn_gates` (2 blocks on 32 cores);
//   * 1-element-per-thread prefill GEMM re-read and re-dequantized weights M
//     times (32x amplification on P32).
// ---------------------------------------------------------------------------
[[nodiscard]] bool qwen_fallback_vec4_supported(
    uint64_t k, QwenWeightFormat format, uint32_t group) noexcept;

// Number of `uint4` packed weight vectors per row (`k / (pack * 4)`).
[[nodiscard]] uint32_t qwen_fallback_vec4_row_vecs(
    uint64_t k, QwenWeightFormat format) noexcept;

// 13a. Decode GEMV (`M = 1`): 4 rows per active thread, `active_threads` (4 for
// N <= 16384 -> 16 rows/block -> 160 blocks for N=2560; 16 for N > 16384 -> 64
// rows/block -> 3880 blocks for lm_head).
using QwenFallbackGemvVec4Kernel = compute::Kernel1D<
    compute::Buffer<float4>, compute::Buffer<uint4>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackGemvVec4Kernel make_qwen_fallback_gemv_vec4_kernel(
    QwenWeightFormat format, QwenMatmulEpilogue epilogue) noexcept;
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gemv_vec4_dispatch(
    uint64_t n, uint64_t k, QwenWeightFormat format, uint32_t group,
    uint32_t &active_threads_out) noexcept;

// 13b. Fused FFN decode (`M = 1`): 2 rows (4 weight streams: 2 gate + 2 up) per
// active thread, 8 active threads per block = 16 rows/block (576 blocks for F=9216).
using QwenFallbackFfnDecodeVec4Kernel = compute::Kernel1D<
    compute::Buffer<float4>, compute::Buffer<uint4>, compute::Buffer<float>,
    compute::Buffer<uint4>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackFfnDecodeVec4Kernel make_qwen_fallback_ffn_decode_vec4_kernel(
    QwenWeightFormat format) noexcept;
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_ffn_decode_vec4_dispatch(
    uint64_t f, uint64_t k, QwenWeightFormat format, uint32_t group) noexcept;

// 13c. GDN alpha/beta decode gates (`M = 1`): 2 rows per block -> 32 blocks for
// 64 rows (full 32-core utilization instead of 2 blocks).
using QwenFallbackGdnDecodeGatesVec4Kernel = compute::Kernel1D<
    compute::Buffer<float4>, compute::Buffer<uint4>, compute::Buffer<float>,
    compute::Buffer<uint4>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, float, uint32_t>;
[[nodiscard]] QwenFallbackGdnDecodeGatesVec4Kernel make_qwen_fallback_gdn_decode_gates_vec4_kernel(
    QwenWeightFormat format) noexcept;
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_decode_gates_vec4_dispatch(
    uint64_t heads, uint64_t k, QwenWeightFormat format, uint32_t group) noexcept;

// 13d. Register-blocked prefill GEMM (`M > 1`): BM = 8 rows per thread (with
// BM = 4 tail specialization), keeping all 8 AVX-512 accumulators in registers
// with zero spilling and 100% contiguous 512-bit FMA codegen.
inline constexpr uint32_t qwen_fallback_gemm_bm = 8u;
inline constexpr uint32_t qwen_fallback_gemm_bn = 16u;
using QwenFallbackGemmVec4Kernel = compute::Kernel1D<
    compute::Buffer<float4>, compute::Buffer<uint4>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackGemmVec4Kernel make_qwen_fallback_gemm_vec4_kernel(
    QwenWeightFormat format, QwenMatmulEpilogue epilogue) noexcept;
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gemm_vec4_dispatch(
    uint64_t m, uint64_t n, uint64_t k, QwenWeightFormat format, uint32_t group,
    uint32_t &n_blocks_out) noexcept;

// 13e. Fused prefill FFN (`M > 1`): gate + up + silu(gate)*up in one launch with
// BM = 8 weight reuse and L2-resident x reuse, eliminating intermediate writes
// and the separate SwiGLU dispatch.
using QwenFallbackFfnPrefillVec4Kernel = compute::Kernel1D<
    compute::Buffer<float4>, compute::Buffer<uint4>, compute::Buffer<float>,
    compute::Buffer<uint4>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackFfnPrefillVec4Kernel make_qwen_fallback_ffn_prefill_vec4_kernel(
    QwenWeightFormat format) noexcept;
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_ffn_prefill_vec4_dispatch(
    uint64_t m, uint64_t f, uint64_t k, QwenWeightFormat format, uint32_t group,
    uint32_t &n_blocks_out) noexcept;

// 13f. Fallback GDN depthwise conv1d + SiLU (`set_block_size(32, 1, 1)` -> 256
// blocks for conv_dim = 8192, plus register-cached kernel_size == 4 fast path).
[[nodiscard]] QwenGdnConvKernel make_qwen_fallback_gdn_conv_silu_kernel() noexcept;
[[nodiscard]] QwenGdnConvDevKernel make_qwen_fallback_gdn_conv_silu_dev_kernel() noexcept;
[[nodiscard]] Result<QwenLaunch1D> plan_qwen_fallback_gdn_conv_dispatch(
    uint64_t channels) noexcept;

// ---------------------------------------------------------------------------
// 14. Native-width SIMD (16-lane AVX-512 / 2x8 AVX2) fallback kernels using
// typed `Buffer<byte>` (Q8_0 -> `vpmovsxbd` + `vcvtdq2ps`) and `Buffer<ushort>`
// (BF16 -> `vpmovzxwd` + `vpslld $16`) with `Buffer<float>` activations and
// `ArrayFloat<16>` lane accumulators (zero gathers, zero bit-shift unpacking,
// full 512-bit FMA utilization, BM = 16 prefill register blocking).
// ---------------------------------------------------------------------------
[[nodiscard]] bool qwen_fallback_simd16_supported(
    uint64_t k, QwenWeightFormat format, uint32_t group) noexcept;

// 14a. Q8_0 (`Buffer<float>` + `Buffer<byte>` + `Buffer<float>` scales).
using QwenFallbackGemvQ8Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<byte>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackGemvQ8Kernel make_qwen_fallback_gemv_q8_kernel(
    QwenMatmulEpilogue epilogue) noexcept;

using QwenFallbackFfnDecodeQ8Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<byte>, compute::Buffer<float>,
    compute::Buffer<byte>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackFfnDecodeQ8Kernel make_qwen_fallback_ffn_decode_q8_kernel() noexcept;

using QwenFallbackGdnDecodeGatesQ8Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<byte>, compute::Buffer<float>,
    compute::Buffer<byte>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, float>;
[[nodiscard]] QwenFallbackGdnDecodeGatesQ8Kernel make_qwen_fallback_gdn_decode_gates_q8_kernel() noexcept;

using QwenFallbackGemmQ8Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<byte>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackGemmQ8Kernel make_qwen_fallback_gemm_q8_kernel(
    QwenMatmulEpilogue epilogue) noexcept;

using QwenFallbackFfnPrefillQ8Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<byte>, compute::Buffer<float>,
    compute::Buffer<byte>, compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackFfnPrefillQ8Kernel make_qwen_fallback_ffn_prefill_q8_kernel() noexcept;

// 14b. BF16 (`Buffer<float>` + `Buffer<ushort>`).
using QwenFallbackGemvBf16Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<ushort>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackGemvBf16Kernel make_qwen_fallback_gemv_bf16_kernel(
    QwenMatmulEpilogue epilogue) noexcept;

using QwenFallbackFfnDecodeBf16Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<ushort>,
    compute::Buffer<ushort>, compute::Buffer<float>,
    uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackFfnDecodeBf16Kernel make_qwen_fallback_ffn_decode_bf16_kernel() noexcept;

using QwenFallbackGdnDecodeGatesBf16Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<ushort>,
    compute::Buffer<ushort>,
    compute::Buffer<float>, compute::Buffer<float>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, float>;
[[nodiscard]] QwenFallbackGdnDecodeGatesBf16Kernel make_qwen_fallback_gdn_decode_gates_bf16_kernel() noexcept;

using QwenFallbackGemmBf16Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<ushort>,
    compute::Buffer<float>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackGemmBf16Kernel make_qwen_fallback_gemm_bf16_kernel(
    QwenMatmulEpilogue epilogue) noexcept;

using QwenFallbackFfnPrefillBf16Kernel = compute::Kernel1D<
    compute::Buffer<float>, compute::Buffer<ushort>,
    compute::Buffer<ushort>, compute::Buffer<float>,
    uint32_t, uint32_t, uint32_t, uint32_t>;
[[nodiscard]] QwenFallbackFfnPrefillBf16Kernel make_qwen_fallback_ffn_prefill_bf16_kernel() noexcept;

}// namespace luisa::inference::dsl

#include "inference/common/compat.h"
