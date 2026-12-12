#pragma once
// Qwen3.5-4B GATED DELTA NET (GDN) PREFILL recurrence on BF16 tensor cores with a
// hi/lo operand split (plan.md P1-2). Namespace luisa::inference::dsl.
//
// This is the CUDA-only accelerator of the GDN prefill recurrence: the chunked
// WY/UT ("UT transform") form of the exact delta rule the DSL kernels implement,
// hand-written in CUDA C++, JIT-compiled at run time by NVRTC through
// `NativeShaderExt` (`NativeShaderLanguage::CUDA_NVRTC`) and dispatched as a
// `NativeShaderDispatchCommand`. It is NOT part of the DSL/AST-to-XIR path, it does
// not exist on dx/vk (those keep `make_qwen35_gdn_recurrent_kernel` /
// `make_qwen35_gdn_chunk_kernel`), and it is not tile::mma.
//
// Scope, deliberately:
//  * PREFILL ONLY (rows >= qwen_native_gdn_min_rows). Decode keeps the fused
//    one-CTA recurrence, the decode4 split and the static CUDA decode graph
//    untouched (native commands are never recorded into it).
//  * The argument ABI is EXACTLY `make_qwen35_gdn_recurrent_kernel`'s: q
//    [tokens, qk_heads, head_dim] FP32 (already L2-normalized and scaled by
//    1/sqrt(head_dim)), k [tokens, qk_heads, head_dim] FP32, conv_out
//    [tokens, v_offset + v_heads*head_dim] FP32, beta/g [tokens, v_heads] FP32,
//    state [v_heads, head_dim, head_dim] FP32 updated IN PLACE (row-major [k][v],
//    i.e. state[h*hd*hd + k*hd + v] - NOT llama.cpp's [v][k]), out
//    [tokens, v_heads, head_dim] FP32, plus the same five runtime scalars. No
//    repacking and no layout change, which is what makes the two directly
//    differential-testable and lets `benchmark_qwen_decode --gdn-chunk` time them
//    on the same buffers.
//  * The model geometry (head_dim 128, qk_heads 16, v_heads 32 - and any multiple
//    of qk_heads that tiles head_dim under the value-slice rule) is a COMPILE-TIME
//    constant of the generated kernel. A model with another geometry disables the
//    path instead of falling back per dispatch.
//  * Fail closed. `create()` returns a Status; anything the kernel cannot do
//    exactly (a different geometry, a device without the extension, an NVRTC or
//    reflection failure, a shared-memory budget above the device's opt-in limit)
//    disables the whole object and the engine keeps the DSL path. There is no
//    per-length JIT: one compiled kernel serves every prompt length and ragged
//    tail because tokens/valid stay runtime scalars.
//
// Numerics (see native_gdn_kernel.h for the device-side detail): every chunk
// matmul carries each FP32 operand as TWO BF16 matrices (hi = bf16(x),
// lo = bf16(x - float(hi))) and runs the three-MMA product al*bh + ah*bl + ah*bh
// with FP32 accumulation, so the ~24-bit mantissa of the FP32 recurrence is kept
// (full BF16 operands would leave ~8 bits). The state itself never leaves the FP32
// accumulators of the block while the chunk runs. Agreement with
// `ref_qwen_gdn_recurrent` (FP64 CPU oracle) and with
// `make_qwen35_gdn_recurrent_kernel` is a micro-1e-5 relative tolerance, printed by
// test_qwen_native_gdn; docs/examples/example_qwen.md carries the measured numbers.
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

// Block tiling of the tensor-core GDN prefill recurrence.
//
//  * `chunk`: tokens per WY/UT chunk = the N of the Gram matrices and the K of the
//    inverse/delta solves. 16 (one m16 tile) is the measured default; 32 doubles
//    the shared-memory tile (75 KiB, one block per SM) and lengthens the serial
//    forward substitution, so it only pays off if the longer chunk amortizes the
//    fixed per-chunk cost.
//  * `vslice`: value columns of head_dim one BLOCK owns. The FP32 state
//    [head_dim x vslice] stays in the block's accumulators across chunks, so
//    head_dim/vslice blocks (4 for 32) work on one V head in parallel:
//    grid = v_heads * head_dim / vslice blocks (128 blocks for the 4B model).
//  * 8 warps = 256 threads, one m16n8 state tile slice per warp
//    (head_dim/16 * vslice/8 tiles over 8 warps).
struct QwenNativeGdnConfig {
    uint32_t head_dim{128};
    uint32_t qk_heads{16};
    uint32_t v_heads{32};
    uint32_t chunk{16};
    uint32_t vslice{32};
    // __launch_bounds__ occupancy floor of the generated kernel (2 blocks/SM for
    // the 44 KiB chunk-16 tile, 1 for the 75 KiB chunk-32 tile).
    uint32_t blocks_per_sm{2};
    [[nodiscard]] constexpr uint32_t slices() const noexcept {
        return vslice == 0u ? 0u : head_dim / vslice;
    }
    [[nodiscard]] constexpr uint32_t warps() const noexcept { return 8u; }
    [[nodiscard]] constexpr uint32_t block() const noexcept { return warps() * 32u; }
};

// Per-block dynamic shared-memory ceiling this realization accepts: the sm_89
// opt-in limit (99 KiB), the same ceiling the native attention module uses. The
// device's own opt-in attribute has the final word at `create()` (fail closed).
inline constexpr uint32_t qwen_native_gdn_smem_limit = 99u * 1024u;

// Shared-memory bytes one block of this configuration requests DYNAMICALLY
// (`NativeShaderCompileInfo::dynamic_shared_memory_bytes`): the hi/lo q, k, P,
// inverse and delta tiles, the (state snapshot | solved) union and the FP32 lower
// triangle / decay prefix / beta. 44672 B for chunk 16 / vslice 32.
[[nodiscard]] uint32_t qwen_native_gdn_shared_bytes(const QwenNativeGdnConfig &cfg) noexcept;

// Prompt rows below which the DSL kernels keep the GDN prefill. MEASURED with
// benchmark_qwen_decode --gdn-chunk on the reference box (RTX 4080 SUPER sm_89)
// against `make_qwen35_gdn_recurrent_kernel`; see docs/examples/example_qwen.md.
// Below the crossover the 128-block launch of one chunk is all fixed cost.
inline constexpr uint32_t qwen_native_gdn_min_rows = 16u;

[[nodiscard]] constexpr bool qwen_native_gdn_prefers_rows(uint64_t rows) noexcept {
    return rows >= qwen_native_gdn_min_rows;
}

// EXPERIMENTAL A/B KNOBS, exactly like LUISA_QWEN_VK_ATTN_BUCKET (qwen/vk_coopmat_attn.h):
// `LUISA_QWEN_GDN_CHUNK` (16|32) and `LUISA_QWEN_GDN_VSLICE` (8..128, a multiple of 8
// that divides head_dim) override the compiled tiling so the two schedules can be
// measured against each other on one box. Unset, empty or malformed values are
// IGNORED (a typo must never disable the path), so an ordinary run always compiles
// the measured default - see docs/examples/example_qwen.md for the comparison.
inline constexpr char qwen_native_gdn_chunk_env[] = "LUISA_QWEN_GDN_CHUNK";
inline constexpr char qwen_native_gdn_vslice_env[] = "LUISA_QWEN_GDN_VSLICE";

[[nodiscard]] QwenNativeGdnConfig qwen_native_gdn_config_with_env_overrides(
    QwenNativeGdnConfig cfg) noexcept;

[[nodiscard]] Status validate_qwen_native_gdn_config(const QwenNativeGdnConfig &cfg) noexcept;

// Fail-closed input gate: the model geometry (head_dim/qk_heads/v_heads, the
// v_offset packing of conv_out), the shared-memory ceiling and the 32-bit scalar
// ABI. Mirrors `validate_qwen_gdn_recurrent_inputs`.
[[nodiscard]] Status validate_qwen_native_gdn_inputs(uint64_t tokens, uint64_t v_heads,
                                                    uint64_t qk_heads, uint64_t head_dim,
                                                    uint64_t v_offset,
                                                    const QwenNativeGdnConfig &cfg) noexcept;

// Geometry of one launch: grid.x is the (v head, value slice) pair. The native
// dispatch command takes a THREAD count, so threads_x = blocks * block and the
// launcher's block size derives the grid again.
struct QwenNativeGdnPlan {
    uint32_t blocks{0u};
    uint32_t block{0u};
    uint32_t threads_x{0u};
    [[nodiscard]] bool empty() const noexcept { return blocks == 0u; }
};

[[nodiscard]] Result<QwenNativeGdnPlan> plan_qwen_native_gdn_dispatch(
    uint64_t tokens, const QwenNativeGdnConfig &cfg) noexcept;

// The CUDA C++ translation unit this module hands to NVRTC. Exposed so the host
// tests can assert the generated text carries the requested tiling and so a
// failure can be printed.
[[nodiscard]] luisa::string qwen_native_gdn_cuda_source(const QwenNativeGdnConfig &cfg);

// Owner of the compiled tensor-core GDN recurrence kernel of one engine.
//
// Lifetime: `create()` compiles through `NativeShaderExt`, `reset()`/~
// QwenNativeGdn destroy the `NativeShader` instance (strictly before the
// `Device`), and every dispatch must have completed before that - the engine
// synchronizes before it tears the engine down, exactly like its DSL shaders.
// Non-copyable, non-movable: it is held by value by the engine.
class QwenNativeGdn {
private:
    compute::NativeShaderExt *_ext{nullptr};
    compute::NativeShader _shader;
    QwenNativeGdnConfig _cfg{};
    compute::NativeShaderResourceBinding _bindings[7]{};
    uint32_t _binding_count{0u};
    uint32_t _dynamic_smem_bytes{0u};
    double _jit_ms{0.0};
    luisa::string _entry_point;

public:
    QwenNativeGdn() noexcept = default;
    ~QwenNativeGdn() noexcept { reset(); }
    QwenNativeGdn(const QwenNativeGdn &) = delete;
    QwenNativeGdn &operator=(const QwenNativeGdn &) = delete;

    // Compile the single kernel variant. Fails closed: on any failure the object
    // stays invalid (`valid() == false`) and `detail` carries the NVRTC/reflection
    // message. `jit_ms` records the measured COLD compile cost, which is what a
    // caller reports honestly as start-up latency (native shaders bypass
    // ShaderSerializer, so there is no on-disk cache).
    [[nodiscard]] Status create(compute::Device &device, const QwenNativeGdnConfig &cfg) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return _binding_count != 0u; }
    [[nodiscard]] const QwenNativeGdnConfig &config() const noexcept { return _cfg; }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }
    [[nodiscard]] uint32_t shared_bytes() const noexcept { return qwen_native_gdn_shared_bytes(_cfg); }
    // Dynamic shared-memory bytes the compiled shader was opted into at load().
    [[nodiscard]] uint32_t dynamic_shared_bytes() const noexcept { return _dynamic_smem_bytes; }
    [[nodiscard]] luisa::span<const compute::NativeShaderResourceBinding> bindings() const noexcept {
        return luisa::span<const compute::NativeShaderResourceBinding>{_bindings, _binding_count};
    }

    // Build one dispatch command. The views must cover the whole call:
    // q/k [tokens, qk_heads, head_dim], conv_out [tokens, v_offset + v_heads*hd],
    // beta/g [tokens, v_heads], state [v_heads, hd, hd] (in place),
    // out [tokens, v_heads, hd]. Returns nullptr and fills `error` on a geometry
    // the tiling cannot index - callers validate with
    // validate_qwen_native_gdn_inputs() before dispatching, so this is a defensive
    // check, not a fallback path.
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_dispatch(
        const compute::BufferView<float> &q,
        const compute::BufferView<float> &k,
        const compute::BufferView<float> &conv_out,
        const compute::BufferView<float> &beta,
        const compute::BufferView<float> &g,
        const compute::BufferView<float> &state,
        const compute::BufferView<float> &out,
        uint32_t tokens, uint32_t v_heads, uint32_t head_dim, uint32_t qk_heads,
        uint32_t v_offset, luisa::string *error = nullptr) const noexcept;
};

}// namespace luisa::inference::dsl

#include "inference/common/compat.h"
