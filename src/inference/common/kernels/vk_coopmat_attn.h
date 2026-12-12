#pragma once
// Qwen3.5-4B VULKAN cooperative-matrix PREFILL ATTENTION (plan.md P1-1).
// Namespace luisa::inference::dsl.
//
// The Vulkan counterpart of native_attn.h: a real FlashAttention-2 kernel written
// against `GL_KHR_cooperative_matrix` (SPIR-V `OpCooperativeMatrixMulAddKHR`),
// hand-written in GLSL, compiled at run time by `NativeShaderExt`
// (`NativeShaderLanguage::GLSL`, Vulkan 1.3 / SPIR-V 1.6) and dispatched as a
// `NativeShaderDispatchCommand`. It is NOT part of the DSL/AST-to-XIR path and it does
// not exist on dx/cuda (those keep the DSL tiled kernel / native_attn.h).
//
// Scope, deliberately, identical to QwenNativeAttn's:
//  * PREFILL ONLY (rows >= qwen_vk_coopmat_attn_min_rows). Decode keeps its
//    block-cooperative / split-KV kernels untouched.
//  * The argument ABI is EXACTLY the DSL tiled kernel's: q/gate [tokens, q_heads,
//    head_dim] FP32, k_cache/v_cache [capacity, kv_heads, head_dim] FP32, out
//    [tokens, q_heads, head_dim] FP32, plus (tokens, scale, pos0, kv_len, capacity)
//    as runtime scalars. No repacking, no layout change, no new buffer: the same
//    `QwenDeviceTensor`/KV cache feeds both paths, which is what makes them directly
//    differential-testable.
//  * The model geometry (head_dim 256, q_heads 16, kv_heads 4, i.e. a 4:1 GQA pack) is
//    a COMPILE-TIME constant of the generated kernel. Another geometry disables the
//    path instead of falling back per dispatch.
//  * Fail closed. `create()` returns a Status; anything the kernel cannot do exactly
//    (a different geometry, a device without a 16x16x16 BF16 cooperative-matrix
//    configuration, a shared-memory budget the tile exceeds, a glslang/reflection
//    failure) disables the whole object and the engine keeps the DSL tiled kernel.
//
// WHY ONE WARP PER Q HEAD (and not the CUDA realization's warp pair)
//   At head_dim 256 a warp's FP32 output accumulator is [16 rows x 256 channels] = 16
//   `coopmat<float, Subgroup, 16, 16, Accumulator>` fragments. In a hand-written
//   `mma.sync` kernel that is 128 registers per lane and leaves no room for the Q
//   fragments, which is why native_attn_kernel.h splits the head dimension across a
//   warp pair and exchanges the two QK^T partials through shared memory. A
//   cooperative matrix is opaque: the per-lane layout belongs to the implementation,
//   so the same 16 fragments are simply 16 opaque values and the QK^T of a warp is the
//   COMPLETE 256-deep dot product - no sister warp, no score exchange, no barrier
//   between the score and the softmax.
//
// S-BUCKET TUNING TABLE
//   `qwen_vk_attn_tuning_table()` is the measured dispatch table: one geometry per
//   kv_len bucket (short / medium / long), selected by `qwen_vk_attn_bucket_for()`.
//   The table is data, not policy hidden in the kernel: `QwenVkCoopmatAttn::create`
//   compiles one GLSL specialization per DISTINCT geometry in it and
//   `build_dispatch(bucket, ...)` dispatches that specialization, so a measurement can
//   compare the buckets directly. `LUISA_QWEN_VK_ATTN_BUCKET` (0..count-1) pins one
//   bucket for an A/B run; unset means "use the table".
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

// Block geometry of one cooperative-matrix attention specialization.
//
// * q_tile: 16 query rows, one m16 fragment (the fixed cooperative-matrix M).
// * kv_tile: keys per iteration. 16 or 32; the shared tile is reused for K, then V,
//   then the next K (Vulkan caps a workgroup at 48 KiB of shared memory, so K/V
//   double buffering is not available), and the score/P tiles are per warp.
// * heads_per_block: q heads of the 4:1 GQA pack served by ONE workgroup, one warp
//   each. 4 is the traffic optimum (a K/V tile is staged once for four heads); 2
//   halves the shared-memory footprint at twice the global K/V traffic per workgroup.
struct QwenVkCoopmatAttnConfig {
    uint32_t head_dim{256};
    uint32_t q_heads{16};
    uint32_t kv_heads{4};
    uint32_t q_tile{16};
    uint32_t kv_tile{16};
    uint32_t heads_per_block{4};
    [[nodiscard]] constexpr uint32_t gqa() const noexcept {
        return kv_heads == 0u ? 0u : q_heads / kv_heads;
    }
    [[nodiscard]] constexpr uint32_t warps() const noexcept { return heads_per_block * 2u; }
    [[nodiscard]] constexpr uint32_t block() const noexcept { return warps() * 32u; }
    [[nodiscard]] constexpr bool operator==(const QwenVkCoopmatAttnConfig &rhs) const noexcept {
        return head_dim == rhs.head_dim && q_heads == rhs.q_heads && kv_heads == rhs.kv_heads &&
               q_tile == rhs.q_tile && kv_tile == rhs.kv_tile &&
               heads_per_block == rhs.heads_per_block;
    }
};

// Shared-memory bytes one workgroup of this geometry declares. The Vulkan backend
// reports the device's `maxComputeSharedMemorySize` (48 KiB on the reference box), and
// `create()` refuses a geometry above it - there is no dynamic-shared-memory opt-in on
// Vulkan, so this number is the hard budget.
[[nodiscard]] uint32_t qwen_vk_coopmat_attn_shared_bytes(const QwenVkCoopmatAttnConfig &cfg) noexcept;

// S buckets of the tuning table. The upper bound is the inclusive kv_len limit.
inline constexpr uint32_t qwen_vk_attn_bucket_count = 3u;
struct QwenVkAttnTuningEntry {
    const char *name;
    uint32_t max_kv_len;
    QwenVkCoopmatAttnConfig cfg;
};

// MEASURED table (benchmark_qwen_decode vk --prefill-attention, RTX 4080 SUPER); see
// docs/examples/example_qwen.md for the numbers behind each row. `create()` compiles
// one specialization per distinct geometry here, so adding a row costs one JIT.
[[nodiscard]] luisa::span<const QwenVkAttnTuningEntry> qwen_vk_attn_tuning_table() noexcept;
[[nodiscard]] uint32_t qwen_vk_attn_bucket_for(uint64_t kv_len) noexcept;
[[nodiscard]] const char *qwen_vk_attn_bucket_name(uint32_t bucket) noexcept;

// `LUISA_QWEN_VK_ATTN_BUCKET=0|1|2` pins the bucket for an A/B run ("" or unset =
// auto). Out-of-range values are ignored, so a typo can never disable the path.
inline constexpr char qwen_vk_attn_bucket_env[] = "LUISA_QWEN_VK_ATTN_BUCKET";
// Returns the pinned bucket, or `qwen_vk_attn_bucket_count` when nothing is pinned.
[[nodiscard]] uint32_t qwen_vk_attn_bucket_override() noexcept;

// Query rows below which the DSL tiled kernel keeps prefill attention. MEASURED with
// benchmark_qwen_decode vk --prefill-attention (2-warp head-dim split, scalar SSA
// coopmat fragments, 32-lane single-read softmax):
//   S = 128:  0.106 ms (coopmat short 16x32/2h) vs 0.184 ms (tiled) -> 1.74x faster
//   S = 512:  0.230 ms (coopmat med   16x16/4h) vs 0.814 ms (tiled) -> 3.54x faster
//   S = 1024: 0.591 ms (7.27 TF)                vs 2.370 ms (tiled) -> 4.01x faster
//   S = 4096: 4.568 ms (15.05 TF)               vs 25.30 ms (tiled) -> 5.54x faster
inline constexpr uint32_t qwen_vk_coopmat_attn_min_rows = 64u;
[[nodiscard]] constexpr bool qwen_vk_coopmat_attn_prefers_rows(uint64_t rows) noexcept {
    return rows >= qwen_vk_coopmat_attn_min_rows;
}

[[nodiscard]] Status validate_qwen_vk_coopmat_attn_config(const QwenVkCoopmatAttnConfig &cfg) noexcept;

// Fail-closed input gate: the model geometry, the shared-memory budget, the 32-bit
// scalar ABI and the same causal/capacity contract the DSL kernels accept.
[[nodiscard]] Status validate_qwen_vk_coopmat_attn_inputs(uint64_t tokens, uint64_t pos0,
                                                          uint64_t kv_len, uint64_t capacity,
                                                          const QwenVkCoopmatAttnConfig &cfg) noexcept;

// Geometry of one launch: grid.x tiles the tokens (q_tile rows per block), grid.y is
// the kv head times the head groups (`gqa / heads_per_block`). The native dispatch
// command takes a THREAD count, so threads_x = blocks_x * block.
struct QwenVkCoopmatAttnPlan {
    uint32_t blocks_x{0u};
    uint32_t blocks_y{0u};
    uint32_t block{0u};
    uint32_t threads_x{0u};
    uint64_t blocks{0u};
    [[nodiscard]] bool empty() const noexcept { return blocks == 0u; }
};
[[nodiscard]] Result<QwenVkCoopmatAttnPlan> plan_qwen_vk_coopmat_attn_dispatch(
    uint64_t tokens, const QwenVkCoopmatAttnConfig &cfg) noexcept;

// The GLSL translation unit this module hands to glslang. Exposed so the host tests
// can assert the generated text carries the requested geometry and so a failure can be
// printed.
[[nodiscard]] luisa::string qwen_vk_coopmat_attn_glsl_source(const QwenVkCoopmatAttnConfig &cfg);

// Number of distinct specializations the tuning table needs (the JIT budget).
[[nodiscard]] uint32_t qwen_vk_attn_distinct_geometries() noexcept;

// Owner of the compiled cooperative-matrix attention specializations of one engine.
//
// Lifetime: `create()` compiles through `NativeShaderExt`, `reset()`/
// ~QwenVkCoopmatAttn destroy the `NativeShader` instances (strictly before the
// `Device`), and every dispatch must have completed before that - the engine
// synchronizes before it tears the engine down, exactly like its DSL shaders.
// Non-copyable, non-movable: it is held by value by the engine.
class QwenVkCoopmatAttn {
private:
    // One entry per DISTINCT geometry of the tuning table (`_geometry_count`).
    struct Geometry {
        QwenVkCoopmatAttnConfig cfg;
        compute::NativeShader shader;
        uint32_t shared_bytes{0u};
    };
    compute::NativeShaderExt *_ext{nullptr};
    Geometry _geometries[qwen_vk_attn_bucket_count + 1u]{};
    uint32_t _geometry_count{0u};
    // Bucket -> geometry index of the table.
    uint32_t _bucket_geometry[qwen_vk_attn_bucket_count]{};
    compute::NativeShaderResourceBinding _bindings[5]{};
    uint32_t _binding_count{0u};
    double _jit_ms{0.0};
    luisa::string _entry_point;

public:
    QwenVkCoopmatAttn() noexcept = default;
    ~QwenVkCoopmatAttn() noexcept { reset(); }
    QwenVkCoopmatAttn(const QwenVkCoopmatAttn &) = delete;
    QwenVkCoopmatAttn &operator=(const QwenVkCoopmatAttn &) = delete;

    // Compile one specialization per distinct tuning-table geometry. Fails closed: on
    // any failure the object stays invalid (`valid() == false`) and `detail` carries
    // the glslang/capability message. `jit_ms` is the measured COLD compile cost of all
    // specializations, i.e. honest start-up latency.
    [[nodiscard]] Status create(compute::Device &device) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return _binding_count != 0u && _geometry_count != 0u; }
    [[nodiscard]] uint32_t geometry_count() const noexcept { return _geometry_count; }
    [[nodiscard]] const QwenVkCoopmatAttnConfig &config(uint32_t bucket) const noexcept {
        return _geometries[_bucket_geometry[bucket % qwen_vk_attn_bucket_count]].cfg;
    }
    [[nodiscard]] uint32_t shared_bytes(uint32_t bucket) const noexcept {
        return _geometries[_bucket_geometry[bucket % qwen_vk_attn_bucket_count]].shared_bytes;
    }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }
    [[nodiscard]] luisa::string_view entry_point() const noexcept {
        return luisa::string_view{_entry_point};
    }
    [[nodiscard]] luisa::span<const compute::NativeShaderResourceBinding> bindings() const noexcept {
        return luisa::span<const compute::NativeShaderResourceBinding>{_bindings, _binding_count};
    }

    // Build one dispatch command for `bucket` (which selects the tuning-table
    // geometry). The views must cover the whole call: q/gate/out [tokens, q_heads,
    // head_dim], k_cache/v_cache [capacity, kv_heads, head_dim]. Returns nullptr and
    // fills `error` on a geometry the tiling cannot index - callers validate with
    // validate_qwen_vk_coopmat_attn_inputs() before dispatching, so this is a defensive
    // check, not a fallback path.
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_dispatch(
        uint32_t bucket,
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
