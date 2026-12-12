#pragma once
// Qwen3.5-4B causal GQA PREFILL ATTENTION through the CUDA native-shader route
// (opt_plan/09 N1b). Namespace luisa::inference::dsl.
//
// This is the CUDA-only accelerator of the prefill attention: a real
// FlashAttention-2 kernel (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
// for both QK^T and P.V, FP32 online softmax, FP32 accumulators), hand-written in
// CUDA C++, compiled at run time by NVRTC through `NativeShaderExt`
// (`NativeShaderLanguage::CUDA_NVRTC`) and dispatched as a
// `NativeShaderDispatchCommand`. It is NOT part of the DSL/AST-to-XIR path, it does
// not exist on dx/vk (those keep `make_qwen35_attn_prefill_tiled_kernel`), and it is
// not tile::mma.
//
// Scope, deliberately:
//  * PREFILL ONLY (rows >= 1). Decode keeps its block-cooperative kernel, the
//    split-KV family and the static CUDA decode graph untouched (native commands
//    are never recorded into it).
//  * The argument ABI is EXACTLY the DSL tiled kernel's: q/gate [tokens, q_heads,
//    head_dim] FP32, k_cache/v_cache [capacity, kv_heads, head_dim] FP32, out
//    [tokens, q_heads, head_dim] FP32, plus (tokens, scale, pos0, kv_len, capacity)
//    as runtime scalars. No repacking, no layout change, no new buffer: the same
//    `QwenDeviceTensor`/KV cache feeds both paths, which is what makes them
//    directly differential-testable.
//  * The model geometry (head_dim 256, q_heads 16, kv_heads 4, i.e. a 4:1 GQA pack)
//    is a COMPILE-TIME constant of the generated kernel, exactly like the DSL tiled
//    kernel. A model with another geometry disables the path instead of falling back
//    per dispatch.
//  * Fail closed. `create()` returns a Status; anything the kernel cannot do
//    exactly (a different geometry, a device without the extension, an NVRTC or
//    reflection failure, a shared-memory budget below the tile) disables the whole
//    object and the engine keeps the DSL tiled kernel. There is no per-position or
//    per-length JIT: one compiled kernel serves every prompt length, position,
//    ragged tail and cache capacity, because tokens/pos0/kv_len/capacity stay
//    runtime scalars.
//
// Numerics (see native_attn_kernel.h for the device-side detail): Q and K are
// rounded FP32 -> BF16 once, the P = exp(...) weights are rounded to BF16 for the
// P.V mma, and both accumulations are FP32 with an FP32 running max/sum. Against
// the FP32 DSL tiled kernel and `ref_qwen_attn_prefill` this is a documented
// tolerance (relative RMS ~1e-3, relative max ~1e-2 on well-conditioned data), NOT
// bit equality; docs/examples/example_qwen.md carries the measured numbers.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/backends/ext/native_shader_ext.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/device.h>

#include "inference/common/host_core.h"
#include "inference/common/kernels/dsl_ops.h"

namespace luisa::inference::dsl {

// Block tiling of the tensor-core attention kernel.
//
// `head_dim = 256` is what shapes every other choice: one m16n8k16 fragment needs
// 16 query rows, and a [16 x 256] FP32 accumulator is 128 registers per lane, so a
// warp can hold EITHER its Q fragments OR a full-width output accumulator. The
// kernel therefore splits the head dimension across a WARP PAIR (each warp owns
// 128 channels, i.e. 64 accumulator registers per lane) and exchanges the two
// halves of the QK^T partial through one shared [q_tile x kv_tile] FP32 buffer per
// (q head, half). Both warps of the pair then run the identical FP32 softmax and
// build the identical BF16 P fragments, so the result is deterministic.
//
//  * q_tile: 16 query tokens per block (one m16 fragment). Fixed: two m16 fragments
//    would double the accumulator to 128 registers per lane.
//  * kv_tile: keys per iteration, 32 or 64. The tile lives in DYNAMIC shared memory
//    now (plan.md P1-1), so the parameter is no longer pinned to the 48 KiB static
//    ceiling; the ceiling is `qwen_native_attn_smem_limit` (99 KiB, the sm_89
//    per-block opt-in limit) and the device's own opt-in has the final word at
//    `load()`.
//  * stages: number of K/V pipeline slots. `2` double buffers K and V, so the
//    staging of tile i+1 lands in the slot tile i-1 was read from and the pipeline
//    runs on TWO barriers per tile instead of four. `1` keeps a single slot (three
//    barriers) and is the small-shared-memory / experiment setting. MEASURED on the
//    reference box (docs/examples/example_qwen.md): 32/2 is the fastest of the
//    measured combinations at every prompt length.
//  * The 4 q heads of one kv head are packed into one block (2 warps each), so one
//    K/V staging serves 4 x 16 query rows - the GQA dedup the DSL tiled kernel gets
//    from its 4 warps.
struct QwenNativeAttnConfig {
    uint32_t head_dim{256};
    uint32_t q_heads{16};
    uint32_t kv_heads{4};
    uint32_t q_tile{16};
    uint32_t kv_tile{64};
    // K/V pipeline slots (see the tiling comment above): 2 double buffers K and V.
    uint32_t stages{1};
    // q heads per kv head (the GQA pack of one block) and the warp count: one
      // warp pair per q head because of the head-dim split above.
    [[nodiscard]] constexpr uint32_t gqa() const noexcept {
        return kv_heads == 0u ? 0u : q_heads / kv_heads;
    }
    [[nodiscard]] constexpr uint32_t warps() const noexcept { return gqa() * 2u; }
    [[nodiscard]] constexpr uint32_t block() const noexcept { return warps() * 32u; }
    // Geometry identity: the tuning table compiles ONE specialization per distinct
    // configuration, so two buckets that share a geometry cost one JIT.
    [[nodiscard]] constexpr bool operator==(const QwenNativeAttnConfig &rhs) const noexcept {
        return head_dim == rhs.head_dim && q_heads == rhs.q_heads && kv_heads == rhs.kv_heads &&
               q_tile == rhs.q_tile && kv_tile == rhs.kv_tile && stages == rhs.stages;
    }
};

// Per-block shared-memory ceiling this realization accepts. The dynamic
// (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`) opt-in limit is 99 KiB on
// sm_89 and 227 KiB on sm_90, so 99 KiB is the strictest ceiling that still admits
// every sm_80+ device; `load()` additionally enforces the device's own opt-in,
// which is the fail-closed direction.
inline constexpr uint32_t qwen_native_attn_smem_limit = 99u * 1024u;

// Shared-memory bytes one block of this configuration requests DYNAMICALLY
// (`NativeShaderCompileInfo::dynamic_shared_memory_bytes`, i.e. the launch-time
// `sharedMemBytes` of every dispatch): `stages` BF16 K/V slots plus the per-half
// FP32 score exchange of the block's q heads.
[[nodiscard]] uint32_t qwen_native_attn_shared_bytes(const QwenNativeAttnConfig &cfg) noexcept;

// Query rows below which the DSL tiled kernel keeps prefill attention. MEASURED with
// benchmark_qwen_decode --prefill-attention (median of 30, one layer, full cache):
// the native kernel is SLOWER than the DSL tiled kernel at S = 1, 8 and 16
// (0.0167/0.0173/0.0216 ms vs 0.0116/0.0152/0.0185 ms: a 4-block launch of
// 16-token tiles with a single 32-key tile per block is all fixed cost and 15/16 of
// each query tile is masked off) and FASTER from S = 32 on (0.0219 vs 0.0256 ms, then
// 1.5x at 64, 2.5x at 128, 7.9x at 1024 and 10.1x at 4096). 32 is that measured
// crossover; below it the engine keeps the DSL tiled kernel, and a caller that wants
// the native kernel for a smaller tile can dispatch it directly (the device test does).
inline constexpr uint32_t qwen_native_attn_min_rows = 32u;

[[nodiscard]] constexpr bool qwen_native_attn_prefers_rows(uint64_t rows) noexcept {
    return rows >= qwen_native_attn_min_rows;
}

[[nodiscard]] Status validate_qwen_native_attn_config(const QwenNativeAttnConfig &cfg) noexcept;

// ---------------------------------------------------------------------------
// KV-LENGTH BUCKET TUNING TABLE (plan P2-4)
// ---------------------------------------------------------------------------
// The measured KV-length table, mirroring qwen_vk_attn_tuning_table(): one geometry
// per kv_len bucket, `create()` compiles one specialization per DISTINCT geometry and
// build_dispatch() takes the bucket of its kv_len. `max_kv_len` is the inclusive upper
// bound (the last row ignores it).
inline constexpr uint32_t qwen_native_attn_bucket_count = 2u;
struct QwenNativeAttnTuningEntry {
    const char *name;
    uint32_t max_kv_len;
    QwenNativeAttnConfig cfg;
};

[[nodiscard]] luisa::span<const QwenNativeAttnTuningEntry> qwen_native_attn_tuning_table() noexcept;
// The bucket a kv_len falls into, unless a bucket is pinned (see the override below).
[[nodiscard]] uint32_t qwen_native_attn_bucket_for(uint64_t kv_len) noexcept;
[[nodiscard]] const char *qwen_native_attn_bucket_name(uint32_t bucket) noexcept;

// `LUISA_QWEN_CUDA_ATTN_BUCKET=0|1|short|long` pins the bucket for an A/B run ("" or
// unset = the kv_len rule). Out-of-range values are ignored, so a typo can never
// disable the path; the unset answer is `qwen_native_attn_bucket_count`.
inline constexpr char qwen_native_attn_bucket_env[] = "LUISA_QWEN_CUDA_ATTN_BUCKET";
// Existing single-configuration A/B override (`LUISA_QWEN_CUDA_ATTN_TILE=64x1`): when it
// names a legal configuration the bucket table is bypassed and exactly that kernel is
// compiled.
inline constexpr char qwen_native_attn_tile_env[] = "LUISA_QWEN_CUDA_ATTN_TILE";
[[nodiscard]] uint32_t qwen_native_attn_bucket_override() noexcept;

// Number of DISTINCT geometries the table needs (the JIT budget).
[[nodiscard]] uint32_t qwen_native_attn_distinct_geometries() noexcept;

// Fail-closed input gate: the model geometry (head_dim/q_heads/kv_heads), the
// dynamic shared-memory ceiling, the 32-bit scalar ABI and the same causal/capacity
// contract the DSL kernels accept (`validate_qwen_attn_prefill_inputs`).
[[nodiscard]] Status validate_qwen_native_attn_inputs(uint64_t tokens, uint64_t pos0, uint64_t kv_len,
                                                      uint64_t capacity,
                                                      const QwenNativeAttnConfig &cfg) noexcept;

// Geometry of one launch: grid.x tiles the tokens (`q_tile` rows per block),
// grid.y is the kv head. The native dispatch command takes a THREAD count, so
// threads_x = blocks_x * block and the launcher's block size derives grid.x again.
struct QwenNativeAttnPlan {
    uint32_t blocks_x{0u};
    uint32_t blocks_y{0u};
    uint32_t block{0u};
    uint32_t threads_x{0u};
    uint64_t blocks{0u};
    [[nodiscard]] bool empty() const noexcept { return blocks == 0u; }
};

[[nodiscard]] Result<QwenNativeAttnPlan> plan_qwen_native_attn_dispatch(
    uint64_t tokens, const QwenNativeAttnConfig &cfg) noexcept;

// The CUDA C++ translation unit this module hands to NVRTC. Exposed so the host
// tests can assert the generated text carries the requested tiling and so a
// failure can be printed.
[[nodiscard]] luisa::string qwen_native_attn_cuda_source(const QwenNativeAttnConfig &cfg);

// Owner of the compiled tensor-core attention kernel of one engine.
//
// Lifetime: `create()` compiles through `NativeShaderExt`, `reset()`/
// ~QwenNativeAttn destroy the `NativeShader` instance (strictly before the
// `Device`), and every dispatch must have completed before that - the engine
// synchronizes before it tears the engine down, exactly like its DSL shaders.
// Non-copyable, non-movable: it is held by value by the engine.
class QwenNativeAttn {
private:
    // One specialization per DISTINCT geometry of the tuning table (`_geometry_count`).
    struct Geometry {
        QwenNativeAttnConfig cfg{};
        compute::NativeShader shader;
        uint32_t dynamic_smem_bytes{0u};
    };
    compute::NativeShaderExt *_ext{nullptr};
    Geometry _geometries[qwen_native_attn_bucket_count + 1u]{};
    uint32_t _geometry_count{0u};
    // Bucket -> geometry index of the table.
    uint32_t _bucket_geometry[qwen_native_attn_bucket_count]{};
    // TRUE when the object compiled the bucket table; FALSE when it compiled exactly
    // the one configuration it was asked for (a custom config in a test, or a
    // LUISA_QWEN_CUDA_ATTN_TILE override).
    bool _bucket_mode{false};
    // The session configuration: bucket 1's geometry in bucket mode (the default
    // 16x64 single-slot kernel `config()` has always reported), the requested one
    // otherwise.
    QwenNativeAttnConfig _cfg{};
    compute::NativeShaderResourceBinding _bindings[5]{};
    uint32_t _binding_count{0u};
    uint32_t _dynamic_smem_bytes{0u};
    double _jit_ms{0.0};
    luisa::string _entry_point;

public:
    QwenNativeAttn() noexcept = default;
    ~QwenNativeAttn() noexcept { reset(); }
    QwenNativeAttn(const QwenNativeAttn &) = delete;
    QwenNativeAttn &operator=(const QwenNativeAttn &) = delete;

    // Compile one specialization per DISTINCT tuning-table geometry. BUCKET MODE (plan
    // P2-4) is active when `cfg` is the default QwenNativeAttnConfig{} and
    // LUISA_QWEN_CUDA_ATTN_TILE pins no other configuration; anything else (a test with
    // kv_tile 32 / stages 2, a pinned override) compiles exactly that one kernel.
    // Fails closed: on any failure the object stays invalid (`valid() == false`) and
    // `detail` carries the NVRTC/reflection message. `jit_ms` records the measured COLD
    // compile cost of all specializations, which is what a caller reports honestly as
    // start-up latency (native shaders bypass ShaderSerializer, so there is no on-disk
    // cache).
    [[nodiscard]] Status create(compute::Device &device, const QwenNativeAttnConfig &cfg) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return _binding_count != 0u; }
    [[nodiscard]] const QwenNativeAttnConfig &config() const noexcept { return _cfg; }
    // TRUE when the object dispatches the KV-length table instead of one kernel.
    [[nodiscard]] bool bucket_mode() const noexcept { return _bucket_mode; }
    // Number of compiled specializations (the JIT budget actually paid).
    [[nodiscard]] uint32_t geometry_count() const noexcept { return _geometry_count; }
    // Geometry of `bucket` in bucket mode; `config()` otherwise (and for an
    // out-of-range bucket).
    [[nodiscard]] const QwenNativeAttnConfig &bucket_config(uint32_t bucket) const noexcept {
        return _bucket_mode && bucket < qwen_native_attn_bucket_count ?
                   _geometries[_bucket_geometry[bucket]].cfg :
                   _cfg;
    }
    // Dynamic shared-memory bytes of `bucket`'s specialization (bucket 1's in single
    // mode, i.e. the one `dynamic_shared_bytes()` reports).
    [[nodiscard]] uint32_t bucket_dynamic_shared_bytes(uint32_t bucket) const noexcept {
        return _bucket_mode && bucket < qwen_native_attn_bucket_count ?
                   _geometries[_bucket_geometry[bucket]].dynamic_smem_bytes :
                   _dynamic_smem_bytes;
    }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }
    [[nodiscard]] uint32_t shared_bytes() const noexcept { return qwen_native_attn_shared_bytes(_cfg); }
    // Dynamic shared-memory bytes the SESSION shader (bucket 1 in bucket mode) was
    // opted into at load().
    [[nodiscard]] uint32_t dynamic_shared_bytes() const noexcept { return _dynamic_smem_bytes; }
    [[nodiscard]] luisa::span<const compute::NativeShaderResourceBinding> bindings() const noexcept {
        return luisa::span<const compute::NativeShaderResourceBinding>{_bindings, _binding_count};
    }

    // Build one dispatch command. The views must cover the whole call: q/gate/out
    // [tokens, q_heads, head_dim], k_cache/v_cache [capacity, kv_heads, head_dim]. In
    // bucket mode `kv_len` selects the compiled specialization
    // (qwen_native_attn_bucket_for); otherwise the single compiled kernel is used.
    // Returns nullptr and fills `error` on a geometry the tiling cannot index -
    // callers validate with validate_qwen_native_attn_inputs() before dispatching, so
    // this is a defensive check, not a fallback path.
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_dispatch(
        const compute::BufferView<float> &q,
        const compute::BufferView<float> &gate,
        const compute::BufferView<float> &k_cache,
        const compute::BufferView<float> &v_cache,
        const compute::BufferView<float> &out,
        uint32_t tokens, float scale, uint32_t pos0, uint32_t kv_len, uint32_t capacity,
        luisa::string *error = nullptr) const noexcept;
};

}// namespace luisa::inference::dsl

#include "inference/common/compat.h"
