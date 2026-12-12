#pragma once
// Qwen3.5-4B VULKAN cooperative-matrix PREFILL GEMM (plan P0-2 step 3).
// Namespace luisa::inference::dsl.
//
// The Vulkan counterpart of native_gemm.h: real `OpCooperativeMatrixMulAddKHR`
// kernels, hand-written in GLSL, compiled at run time by `NativeShaderExt`
// (`NativeShaderLanguage::GLSL`, Vulkan 1.3 / SPIR-V 1.6) and dispatched as a
// `NativeShaderDispatchCommand`. It is NOT part of the DSL/AST-to-XIR path and it
// does not exist on dx/cuda (those keep native_gemm.h / the DSL MT family).
//
// Scope, deliberately, identical to QwenNativeGemm's:
//  * GEMM ONLY (prefill rows >= qwen_vk_coopmat_gemm_min_rows). Decode keeps its
//    GEMV specializations and never reaches this object.
//  * The argument ABI is EXACTLY the DSL GEMM's, so the same `QwenDeviceTensor`
//    feeds both paths and the two are directly differential-testable.
//  * Fail closed. `create()` returns a Status; anything the kernel cannot do
//    exactly (unsupported format, a missing/insufficient cooperative-matrix
//    capability, a geometry the tiling cannot index, a glslang/reflection failure)
//    disables the whole object and the engine keeps the DSL MT / DP4A path. There
//    is no per-shape fallback in the middle of a prompt.
//
// Realizations (`QwenWeightFormat`), all on the same cooperative-matrix pipeline:
//  * `bf16`       - the stored codes ARE the bf16 operands.
//  * `fp8_e4m3`   - codes decoded exactly, scaled per group, rounded to bf16 on the
//                   way into the shared tile (the CUDA arm's widening).
//  * `q8_0`       - signed int8 codes sign-extended exactly (an int8 is exactly
//                   representable in bf16), scaled by the block's exact FP32 scale
//                   and rounded to bf16: the "BF16-widened" realization, which adds
//                   NO activation quantization at all, so its numerics are the
//                   dsl-bf16 arm's. Measured on the reference box it beats a
//                   per-32-block int8 fold (which needs a shared int32 round trip
//                   per k block); see qwen_vk_coopmat_q8_widen_is_default.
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

// Block tiling of the cooperative-matrix kernel. One measured geometry (fail
// closed in validate_qwen_vk_coopmat_config): a 128x64 output tile, a 32-element k
// step and eight 32-lane warps in a 4x2 grid, so each warp owns the fixed 32x32
// tile that every realization's 2x2 accumulator fragments are sized by.
// MEASURED reason BM stays 64 even though it doubles the weight passes: a 128x64x32
// tile with 8 warps needs 38 KiB of shared memory (two 40-row A buffers, two B
// buffers and 8 epilogue tiles) and therefore drops to ONE block per SM on a 48 KiB
// device, which measured 2.2x SLOWER than this 24 KiB / two-blocks-per-SM tile
// (M = 1024, N = 9216, K = 2560, q8_0: 16.9 vs 36.4 TFLOP/s). Occupancy, not weight
// reuse, is what this kernel is short of.
struct QwenVkCoopmatConfig {
    uint32_t block_m{64u};
    uint32_t block_n{64u};
    uint32_t block_k{32u};
    uint32_t warps{4u};
    // Packed-scale group along K of the weight format, BAKED INTO the generated
    // source (the scale index becomes a constant division), so a kernel compiled
    // for one group cannot be handed another group's scale buffer. 64 for FP8
    // E4M3, 32 (kQwenQ8BlockSize) for Q8_0, ignored by BF16.
    uint32_t fp8_group{64u};
    [[nodiscard]] constexpr uint32_t block() const noexcept { return warps * 32u; }
};

// Smallest prefill row count the kernel takes (same rule as the CUDA arm: below it
// the decode/MTP GEMV family already covers the shape).
inline constexpr uint32_t qwen_vk_coopmat_gemm_min_rows = 16u;
// Narrowest N at which the cooperative-matrix kernel is worth dispatching. MEASURED
// on the reference box (benchmark_qwen_decode --prefill-gemm --format bf16/q8, M =
// 64/256/1024): a 64-wide block tile is half empty at N = 32 (the GDN
// gate/alpha/beta pair) and the launch is fixed-cost bound there, exactly the rule
// qwen_native_gemm_min_columns documents for the CUDA arm. 256 keeps one rule for
// both tensor-core backends.
inline constexpr uint32_t qwen_vk_coopmat_gemm_min_columns = 256u;

[[nodiscard]] constexpr bool qwen_vk_coopmat_gemm_prefers_columns(uint64_t n) noexcept {
    return n >= qwen_vk_coopmat_gemm_min_columns;
}

// Q8_0 is realized by widening to BF16 (see the header comment). This constant
// records that decision in one place so a report can state it, and so a future
// int8 `16x16x32` realization has an obvious switch to hang off.
inline constexpr bool qwen_vk_coopmat_q8_widen_is_default = true;

// The packed formats a cooperative-matrix realization exists for.
[[nodiscard]] bool qwen_vk_coopmat_gemm_supported_format(QwenWeightFormat format) noexcept;

// ---------------------------------------------------------------------------
// SHAPE-SPECIALIZED DISPATCH TABLES (plan P2-4)
// ---------------------------------------------------------------------------
// The Vulkan counterpart of qwen_native_gemm_tuning_table(): one MEASURED workgroup
// tile per shape bucket, row 0 being the default/fallback tile. `create()` compiles
// every row when the caller asked for the default tiling, and `build_dispatch()`
// dispatches the row qwen_vk_gemm_tile_index_for() picks, so the tile is a function of
// (M, N, K) instead of one geometry for the whole prompt.
struct QwenVkGemmTileEntry {
    const char *name;
    QwenVkCoopmatConfig cfg;
};

// BF16 has three rows (64x64x4 default, 32x64x2, 64x128x8); Q8_0 and FP8 E4M3 have
// one - every realization here widens to BF16 and the 8-bit staging only measured the
// default geometry as the winner.
[[nodiscard]] luisa::span<const QwenVkGemmTileEntry> qwen_vk_gemm_tuning_table(
    QwenWeightFormat format) noexcept;

// `LUISA_QWEN_VK_GEMM_BUCKET=<index|name>` pins one table row for an A/B run (the
// names are the table's own, e.g. `wide_64x128`). Unset, empty, malformed and
// out-of-range values are IGNORED, which is why the override answers `table.size()`
// when nothing is pinned.
inline constexpr char qwen_vk_gemm_bucket_env[] = "LUISA_QWEN_VK_GEMM_BUCKET";
// Existing single-tile A/B override (`LUISA_QWEN_VK_GEMM_TILE=64x64x4`): when it names
// a legal tile the table is bypassed entirely and exactly that tile is compiled.
inline constexpr char qwen_vk_gemm_tile_env[] = "LUISA_QWEN_VK_GEMM_TILE";

// Pinned table row of `format`, or `qwen_vk_gemm_tuning_table(format).size()`.
[[nodiscard]] uint32_t qwen_vk_gemm_bucket_override(QwenWeightFormat format) noexcept;

// Table row a (M, N, K) projection of `format` dispatches: always a legal index, and a
// pinned `LUISA_QWEN_VK_GEMM_BUCKET` wins over the shape rule.
[[nodiscard]] uint32_t qwen_vk_gemm_tile_index_for(QwenWeightFormat format, uint64_t m,
                                                   uint64_t n, uint64_t k) noexcept;

[[nodiscard]] Status validate_qwen_vk_coopmat_config(const QwenVkCoopmatConfig &cfg) noexcept;

// Fail-closed geometry gate for one projection. Every realization requires
// K % 8 == 0: the shared activation stage reads four FP32 activations per lane and
// a BF16 weight word is two codes, so an unaligned K tail would have to be handled
// by a second code path that was never measured. Q8_0 additionally requires the
// 32-element GGUF block group (validate_qwen_q8_0_geometry) and FP8 a scale group
// that is a nonzero multiple of 4. The model's K values (2560/4096/9216) satisfy
// every rule.
[[nodiscard]] Status validate_qwen_vk_coopmat_shape(uint64_t m, uint64_t n, uint64_t k,
                                                    QwenWeightFormat format,
                                                    uint32_t fp8_group = 64u) noexcept;

// Geometry of one launch. `dispatch` is 2D like the DSL GEMM's: grid.x tiles N
// (block_n columns), grid.y tiles M (block_m rows). The native dispatch command
// takes a THREAD count, so threads_x = blocks_x * block.
struct QwenVkCoopmatPlan {
    uint32_t blocks_x{0u};
    uint32_t blocks_y{0u};
    uint32_t block{0u};
    uint32_t threads_x{0u};
    uint64_t blocks{0u};
    [[nodiscard]] bool empty() const noexcept { return blocks == 0u; }
};
[[nodiscard]] Result<QwenVkCoopmatPlan> plan_qwen_vk_coopmat_dispatch(
    uint64_t m, uint64_t n, uint64_t k, const QwenVkCoopmatConfig &cfg) noexcept;

// The GLSL translation unit this module hands to glslang. Exposed so the host
// tests can assert the generated text carries the requested tiling/format and so a
// failure can be printed.
[[nodiscard]] luisa::string qwen_vk_coopmat_gemm_glsl_source(const QwenVkCoopmatConfig &cfg,
                                                            bool residual,
                                                            QwenWeightFormat format);

// ---------------------------------------------------------------------------
// FUSED FFN gate+up prefill GEMM with the SwiGLU epilogue (plan.md P1-3)
// ---------------------------------------------------------------------------
// y[m, n] = silu(x[m,:] . w_gate[n,:]) * (x[m,:] . w_up[n,:]) as ONE cooperative-
// matrix launch instead of two GEMMs plus the SwiGLU pass. ABI (six buffers, then
// the push constants M, N, K):
//   0 x, 1 w_gate, 2 s_gate, 3 w_up, 4 s_up, 5 y  (see vk_coopmat_gemm_kernel.h)
// Realizations: BF16, FP8 E4M3 and Q8_0 (widened to BF16) - the same three the
// single-weight kernel has, because every one of them stages BF16 mma operands.
// The tile is the session's cooperative-matrix tile (64x64x32, 4 warps): the fused
// kernel needs 38,912 B of shared memory for its three staging tiles and two
// epilogue tiles, which is inside the 48 KiB static budget this backend's other
// cooperative-matrix kernels already assume.
[[nodiscard]] bool qwen_vk_coopmat_gemm_swiglu_supported(QwenWeightFormat format) noexcept;

// Shared bytes the fused kernel's static arrays occupy (BM=64/BN=64/BK=32/4 warps:
// 3 x 10,240 B of bfloat16 staging + 2 x 4,096 B of FP32 epilogue tiles). Exposed
// so a report and the tests can assert the 48 KiB budget instead of assuming it.
[[nodiscard]] uint32_t qwen_vk_coopmat_gemm_swiglu_shared_bytes(
    const QwenVkCoopmatConfig &cfg) noexcept;

// Is the fused kernel the DEFAULT prefill path on Vulkan?
// MEASURED: NO. benchmark_qwen_decode vk --ffn-prefill (N = 9216, K = 2560, one
// command list per arm, medians of 7) on the reference RTX 4080 SUPER:
//   format  M     3-launch (ms)   fused (ms)   reduction
//   bf16    64      0.4479          0.4468      +0.2 %
//   bf16    256     1.2998          1.4711      -13.2 %
//   bf16    1024    4.7254          5.3133      -12.4 %
//   q8_0    64      0.4374          0.4094       +6.4 %
//   q8_0    256     1.3995          1.4587       -4.2 %
//   q8_0    1024    5.0922          5.2886       -3.9 %
// i.e. the fused kernel is 4-13 % SLOWER at the model's prefill shapes. The cause is
// the one this file's tile discussion already names - OCCUPANCY, not weight reuse:
// the fused kernel needs 38,912 B of shared memory for its two weight streams and
// therefore drops from the single-weight kernel's two blocks per SM (24 KiB) to ONE,
// which costs more than the activation traffic and the SwiGLU pass it saves. The
// 16x16x16 cooperative-matrix pipeline cannot fuse the pair inside a 24 KiB budget.
// So the engine keeps the 2-GEMM + SwiGLU chain on Vulkan unless the caller EXPLICITLY
// forces the fusion (QwenEngineOptions::fused_ffn_prefill_force, CLI
// `--fused-ffn-prefill 1`, or LUISA_QWEN_VK_SWIGLU=1), which is how the numbers above
// are reproduced. The kernel stays compiled, tested and dispatchable.
inline constexpr bool qwen_vk_coopmat_swiglu_is_default = false;
// EXPERIMENTAL A/B override, exactly like LUISA_QWEN_GDN_CHUNK: `LUISA_QWEN_VK_SWIGLU=1`
// forces the fused Vulkan prefill dispatch on even without the CLI flag. Unset, empty
// or "0" leaves the measured default above in charge.
inline constexpr char qwen_vk_coopmat_swiglu_env[] = "LUISA_QWEN_VK_SWIGLU";

// The GLSL translation unit of the fused kernel; empty for a format with no
// realization.
[[nodiscard]] luisa::string qwen_vk_coopmat_gemm_swiglu_glsl_source(
    const QwenVkCoopmatConfig &cfg, QwenWeightFormat format);

// Owner of the compiled cooperative-matrix GEMM variants of one weight format.
//
// Lifetime: `create()` compiles through `NativeShaderExt`, `reset()`/
// ~QwenVkCoopmatGemm destroy the `NativeShader` instances (strictly before the
// `Device`), and every dispatch must have completed before that.
// Non-copyable, non-movable: it is held by value by the engine.
class QwenVkCoopmatGemm {
public:
    // Rows of the shape-specialized dispatch table one object can hold (three is the
    // longest table, BF16).
    static constexpr uint32_t max_tile_variants = 4u;

private:
    // ONE compiled table row: its tiling and the plain and residual shaders.
    struct Tile {
        QwenVkCoopmatConfig cfg{};
        compute::NativeShader plain;
        compute::NativeShader residual;
        [[nodiscard]] bool valid() const noexcept { return static_cast<bool>(plain); }
    };
    // One slot per compiled table row; `_tile_count == 1` is the single-tile mode.
    Tile _tiles[max_tile_variants];
    uint32_t _tile_count{0u};
    // FUSED FFN gate+up SwiGLU kernel (plan.md P1-3). Compiled in the same create()
    // for every realization with the slot-0 tiling; a compile failure leaves it invalid
    // (and the object valid) so the engine keeps the 2-GEMM + SwiGLU chain instead of
    // losing the whole accelerator.
    compute::NativeShader _swiglu;
    compute::NativeShaderResourceBinding _bindings[5]{};
    uint32_t _binding_count{0u};
    compute::NativeShaderExt *_ext{nullptr};
    // Session tile: what the caller asked for (after the override). In table mode it is
    // the row the shape rule calls the default, i.e. what `config()` has always
    // reported, and the fused SwiGLU kernel is compiled with it.
    QwenVkCoopmatConfig _cfg{};
    QwenWeightFormat _format{QwenWeightFormat::bf16};
    bool _fp8{false};
    bool _q8{false};
    // TRUE when the object compiled the shape-specialized table instead of one tile.
    bool _table_mode{false};
    luisa::string _entry_point;
    double _jit_ms{0.0};
    double _swiglu_jit_ms{0.0};

public:
    QwenVkCoopmatGemm() noexcept = default;
    ~QwenVkCoopmatGemm() noexcept { reset(); }
    QwenVkCoopmatGemm(const QwenVkCoopmatGemm &) = delete;
    QwenVkCoopmatGemm &operator=(const QwenVkCoopmatGemm &) = delete;

    // Compile the plain and the residual variant. TABLE MODE (plan P2-4): when `cfg` is
    // the DEFAULT tiling (64x64x32, 4 warps) and LUISA_QWEN_VK_GEMM_TILE pins no other
    // tile, every row of qwen_vk_gemm_tuning_table(format) is compiled and
    // build_dispatch() picks one per shape. Any other request compiles exactly the one
    // tile asked for. Fails closed: on any failure the object stays invalid
    // (`valid() == false`) and `detail` carries the glslang/reflection message.
    // `jit_ms` records the measured COLD compile cost, which is what a caller reports
    // honestly as start-up latency.
    [[nodiscard]] Status create(compute::Device &device, QwenWeightFormat format,
                                const QwenVkCoopmatConfig &cfg) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept {
        return _binding_count != 0u && _tile_count != 0u && _tiles[0].valid();
    }
    [[nodiscard]] bool has_residual() const noexcept {
        return _tile_count != 0u && static_cast<bool>(_tiles[0].residual);
    }
    // TRUE only when the fused FFN gate+up SwiGLU kernel is compiled and
    // dispatchable. `false` makes the engine keep the 2-GEMM + SwiGLU chain.
    [[nodiscard]] bool has_swiglu() const noexcept { return static_cast<bool>(_swiglu); }
    [[nodiscard]] double swiglu_jit_ms() const noexcept { return _swiglu_jit_ms; }
    [[nodiscard]] bool is_fp8() const noexcept { return _fp8; }
    [[nodiscard]] bool is_q8() const noexcept { return _q8; }
    [[nodiscard]] const QwenVkCoopmatConfig &config() const noexcept { return _cfg; }
    [[nodiscard]] QwenWeightFormat format() const noexcept { return _format; }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }
    // TRUE when the object compiled the shape-specialized table (more than one tile).
    [[nodiscard]] bool table_mode() const noexcept { return _table_mode; }
    // Number of compiled tiles: the table size in table mode, 1 in single-tile mode.
    [[nodiscard]] uint32_t tile_count() const noexcept { return _tile_count; }
    // Tiling of compiled tile `idx` (`config()` when nothing is compiled or the index
    // is out of range, so the answer is always a legal configuration).
    [[nodiscard]] const QwenVkCoopmatConfig &tile_config(uint32_t idx) const noexcept {
        return idx < _tile_count ? _tiles[idx].cfg : _cfg;
    }
    // Tiling a (m, n, k) dispatch really uses: the table row the shape rule picks, or
    // `config()` in single-tile mode.
    [[nodiscard]] const QwenVkCoopmatConfig &tile_config_for(uint64_t m, uint64_t n,
                                                            uint64_t k) const noexcept;
    [[nodiscard]] luisa::string_view entry_point() const noexcept {
        return luisa::string_view{_entry_point};
    }
    [[nodiscard]] luisa::span<const compute::NativeShaderResourceBinding> bindings() const noexcept {
        return luisa::span<const compute::NativeShaderResourceBinding>{_bindings, _binding_count};
    }

    // Build one dispatch command. The views must cover the whole GEMM:
    // `x` [m,k] FP32, `w` [n,k] packed, `scales` (the format's scale buffer; any
    // size for BF16), `residual` [m,n] FP32 when `residual_epilogue` else a dummy
    // 1-element view, `y` [m,n] FP32. Returns nullptr and fills `error` on a
    // geometry the tiling cannot index - callers validate with
    // validate_qwen_vk_coopmat_shape() at create time, so this is a defensive
    // check, not a fallback path.
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_dispatch(
        bool residual_epilogue,
        const compute::BufferView<float> &x,
        const compute::BufferView<uint32_t> &w,
        const compute::BufferView<float> &scales,
        const compute::BufferView<float> &residual,
        const compute::BufferView<float> &y,
        uint32_t m, uint32_t n, uint32_t k,
        luisa::string *error = nullptr) const noexcept;

    // Build one FUSED FFN gate+up SwiGLU dispatch (plan.md P1-3): one command that
    // writes y[m, n] = silu(x . w_gate[n]) * (x . w_up[n]). `x` [m, k] FP32,
    // `w_gate`/`w_up` [n, k] packed in the session's format, `s_gate`/`s_up` the
    // format's scale buffers (dummy views for BF16), `y` [m, n] FP32. Returns nullptr
    // and fills `error` when the fused kernel is not compiled or the geometry cannot
    // be dispatched - callers gate on has_swiglu() first.
    [[nodiscard]] luisa::unique_ptr<compute::Command> build_swiglu_dispatch(
        const compute::BufferView<float> &x,
        const compute::BufferView<uint32_t> &w_gate,
        const compute::BufferView<float> &s_gate,
        const compute::BufferView<uint32_t> &w_up,
        const compute::BufferView<float> &s_up,
        const compute::BufferView<float> &y,
        uint32_t m, uint32_t n, uint32_t k,
        luisa::string *error = nullptr) const noexcept;
};

}// namespace luisa::inference::dsl

#include "inference/common/compat.h"
