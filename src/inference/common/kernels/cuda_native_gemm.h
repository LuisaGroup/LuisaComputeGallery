#pragma once
// Qwen3.5-4B tensor-core PREFILL GEMM through the CUDA native-shader route
// (opt_plan/09 N1a, plan P0-1). Namespace luisa::inference::dsl.
//
// This is the CUDA-only accelerator of the prefill projection GEMM: real
// `mma.sync` kernels, hand-written in CUDA C++, compiled at run time by NVRTC
// through `NativeShaderExt` (`NativeShaderLanguage::CUDA_NVRTC`) and dispatched as
// a `NativeShaderDispatchCommand`. It is NOT part of the DSL/AST-to-XIR path, it
// does not exist on dx/vk (those keep `make_qwen35_gemm_mt_kernel`), and it is
// not tile::mma (the separate, strictly opt-in CUDA 13.5 native-Tile FP8
// experiment lives in cuda_tile_gemm.h).
//
// Scope, deliberately:
//  * GEMM ONLY (prefill rows >= 16). Decode keeps its GEMV specializations and
//    the static CUDA decode graph is untouched (native commands are never
//    recorded into it).
//  * The argument ABI is EXACTLY the DSL GEMM's: x [M,K] FP32, w [N,K] packed
//    in `uint32` words (BF16 2 codes/word, FP8 E4M3 and Q8_0 4 codes/word), the
//    format's per-row scale buffer (dummy when the epilogue is `none`), residual
//    [M,N] FP32 (dummy when the epilogue is `none`), y [M,N] FP32. No weight
//    repacking and no new buffers, so the same `QwenDeviceTensor` feeds both
//    paths and the two are directly differential-testable.
//  * Fail closed. `create()` returns a Status; anything the kernel cannot do
//    exactly (unsupported format, a K the realization cannot index, a geometry the
//    tiling cannot index, a missing extension, an NVRTC/toolchain failure)
//    disables the whole object and the engine keeps the DSL MT path. There is no
//    per-shape fallback in the middle of a prompt.
//
// Numerics: the device code rounds the ACTIVATION FP32->BF16 once, at the
// shared-tile boundary (see native_gemm_kernel.h); weights are consumed exactly
// as stored and the accumulation is FP32. Against the FP32-activation reference
// (`ref_qwen_matmul`, and the DSL MT kernel) that is a ~1.6e-3 relative RMS /
// ~2e-3 relative max deviation in the measured shapes - the documented tolerance
// in docs/examples/example_qwen.md - not a bit-exact path.
//
// Q8_0 (plan P0-1) has THREE realizations, selected by QwenNativeQ8Mode. All of
// them consume the checkpoint's packed buffer verbatim (4 SIGNED int8 codes per
// word, low byte first, plus the exact FP32 32-element block scale per row):
//  * `bf16_widen`: the int8 codes are widened (and scaled) into the BF16 shared
//    tile, i.e. the mma pipeline of the BF16 realization UNCHANGED. No activation
//    quantization happens, so its numerics are the dsl-bf16 arm's.
//  * `int8_mma`: `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with the
//    activation quantized to signed int8 per 32-element block (Q8_1-like) on the
//    device. One mma is exactly one Q8_0 block. This is the large-batch
//    realization (rows > qwen_native_q8_dp4a_max_rows).
//  * `dp4a`: the same staging with `dp4a.s32.s32`, on a fixed 64-row tile: the
//    small-batch realization (rows <= qwen_native_q8_dp4a_max_rows).
// `automatic` compiles the MEASURED winner (qwen_native_q8_auto_mode: the widened
// BF16 arm, see the table there) and an explicit mode compiles exactly that one
// realization, so an A/B run of any single arm stays possible (CLI:
// --q8-prefill-mode auto|bf16|dp4a|int8).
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

// The Q8_0 realization selector is declared ONCE in inference/common/host_core.h (host-only) so
// the public engine options can carry it without the DSL headers; re-export it
// here so every `dsl::` spelling keeps working.
using ::luisa::inference::QwenNativeQ8Mode;
using ::luisa::inference::parse_qwen_native_q8_mode;
using ::luisa::inference::qwen_native_q8_mode_name;

// Block tiling of the tensor-core kernel. The warp tile is fixed at 32x32 output
// elements (2 `m16` x 4 `n8` mma fragments, 32 FP32 accumulators per thread);
// the block tile is `block_m x block_n`, `warps` 32-lane warps cover it, and
// `block_k` is the shared-memory k step of the double-buffered pipeline.
// `block_m=128, block_n=64, block_k=32, warps=8` is the measured default: at
// M=1024,N=9216,K=2560 it reaches ~74 TFLOPS (52 TFLOPS for the 64x64/4-warp
// tile) because it halves the number of weight passes over DRAM/L2.
struct QwenNativeGemmConfig {
    uint32_t block_m{128u};
    uint32_t block_n{64u};
    uint32_t block_k{32u};
    uint32_t warps{8u};
    // Packed-scale group along K of the weight format; BAKED INTO the generated
    // source (the scale index becomes a constant division), so a kernel compiled
    // for one group cannot be handed another group's scale buffer. 64 for FP8
    // E4M3, 32 (kQwenQ8BlockSize) for Q8_0, ignored by BF16.
    uint32_t fp8_group{64u};
    // Q8_0 realization request. `automatic` compiles the MEASURED winner
    // (qwen_native_q8_auto_mode, one kernel); `bf16_widen` / `dp4a` / `int8_mma`
    // compile exactly that one arm, so a single realization can be measured alone.
    // Ignored - and rejected by create() if set - for BF16/FP8 storage.
    QwenNativeQ8Mode q8_mode{QwenNativeQ8Mode::automatic};
    [[nodiscard]] constexpr uint32_t block() const noexcept { return warps * 32u; }
};


// Row range the dp4a realization was DESIGNED for (plan P0-1 step 2: llama.cpp's
// <= 64-row MMQ path). Its fixed 64-row tile is sized by it. It is NOT the
// automatic rule any more - see qwen_native_q8_auto_mode for the measurement
// that decided otherwise - and it stays here because it documents the shape
// the arm is good at and because an explicit `--q8-prefill-mode dp4a` run is
// what reproduces that measurement.
inline constexpr uint32_t qwen_native_q8_dp4a_max_rows = 64u;

// The realization the `automatic` Q8_0 request compiles, chosen by MEASUREMENT.
// benchmark_qwen_decode --prefill-gemm --format q8 on the measured RTX 4080
// SUPER (sm_89), 5 iterations per row, every row `validated=ok`; the two
// numbers per arm are N=9216/K=2560 (ffn_gate_up) | N=2560/K=9216 (ffn_down)
// in TFLOP/s:
//   M      bf16_widen         int8_mma          dp4a
//   16      11.96 |  4.62       5.95 |  2.08      5.82 |  2.45
//   32      23.97 |  9.27      11.75 |  4.15     11.60 |  4.89
//   64      45.55 | 19.31      23.78 |  8.44     23.67 | 10.76
//   128     54.86 | 28.54      46.86 | 17.63     24.76 | 20.17
//   256     60.07 | 56.21      48.96 | 34.93     25.49 | 27.83
//   1024    72.24 | 74.85      55.06 | 59.48     29.89 | 29.61
// The widened-BF16 arm wins at EVERY measured point (2.4x the int8 arm at
// M=1024): the int8 tensor cores' 2x MACs/instruction do not pay for the
// per-32-block activation quantization plus the FP32 da*db fold, and it is
// also the only arm that adds NO activation rounding. `automatic` therefore
// compiles ONE kernel - this one - and dp4a / int8_mma stay selectable with
// --q8-prefill-mode (dp4a) / int8 for A/B and for a device whose ratios differ.
inline constexpr QwenNativeQ8Mode qwen_native_q8_auto_mode = QwenNativeQ8Mode::bf16_widen;

// Smallest prefill row count the tensor-core kernel takes. Below it one mma
// fragment row set is not filled and the decode/MTP GEMV family already covers
// the shape, so the engine keeps the DSL path.
inline constexpr uint32_t qwen_native_gemm_min_rows = 16u;

// Narrowest N at which the tensor-core kernel beats the DSL MT kernel. MEASURED,
// not assumed (benchmark_qwen_decode --prefill-gemm, bf16, M = 64/256/1024):
//  * N = 32   (the GDN gate/alpha/beta pair): with BF16 weights the DSL MT kernel
//    wins at every M (M=1024: mt 0.0499 ms vs native 0.0615 ms) - a 64-wide block
//    tile is half empty, so the launch is fixed-cost bound and the weight tile is
//    reused only 2x. With FP8 the two are within 5 % either way (0.0725 vs
//    0.0692 ms), which is inside the decision noise and keeps one rule for both
//    formats;
//  * N >= 1024: the tensor-core kernel wins by 1.8x (M=64) to 10.7x (M=1024) on
//    N=1024 and by 10-16x on N = 2560/8192/9216.
// 256 is the conservative point between the two: it is already past the measured
// loss and leaves a margin for shapes that were not measured.
inline constexpr uint32_t qwen_native_gemm_min_columns = 256u;

[[nodiscard]] constexpr bool qwen_native_gemm_prefers_columns(uint64_t n) noexcept {
    return n >= qwen_native_gemm_min_columns;
}

// Geometry of one launch. `dispatch` is 2D exactly like the DSL GEMM's:
// grid.x tiles M (block_m rows), grid.y tiles N (block_n columns). The native
// dispatch command takes a THREAD count, so threads_x = blocks_x * block and the
// launcher's block size derives grid.x again.
struct QwenNativeGemmPlan {
    uint32_t blocks_x{0u};
    uint32_t blocks_y{0u};
    uint32_t block{0u};
    uint32_t threads_x{0u};
    uint64_t blocks{0u};
    [[nodiscard]] bool empty() const noexcept { return blocks == 0u; }
};

// The packed formats a tensor-core realization exists for. BF16 is native (the
// stored codes ARE the mma operands); FP8 E4M3 is widened to BF16 - and scaled -
// on the way into the shared tile; Q8_0 has the three int8/widened realizations
// documented above. Nothing else is accepted, so a future storage format cannot
// silently reach a kernel that does not implement it.
[[nodiscard]] bool qwen_native_gemm_supported_format(QwenWeightFormat format) noexcept;

[[nodiscard]] Status validate_qwen_native_gemm_config(const QwenNativeGemmConfig &cfg) noexcept;

// Fail-closed geometry gate for one projection: M (rows), N (outputs), K
// (reduction) and the format. BF16 requires an EVEN K (the packed-word ABI) and
// then picks a 16-byte cp.async per 8 codes when K % 8 == 0 and a 4-byte one
// otherwise; FP8 requires K % 4 == 0 and a scale group that is a multiple of 4;
// Q8_0 requires K % 32 == 0 and the 32-element GGUF block group
// (validate_qwen_q8_0_geometry), i.e. exactly one whole Q8_0 block per k step, so
// the int8 realizations never see a K tail.
[[nodiscard]] Status validate_qwen_native_gemm_shape(uint64_t m, uint64_t n, uint64_t k,
                                                     QwenWeightFormat format,
                                                     uint32_t fp8_group = 64u) noexcept;

// `mode` says which realization will be dispatched: every one of them tiles M by
// cfg.block_m EXCEPT `dp4a`, whose realization is a fixed 64-row tile (the shared
// staging, the register budget and the warp grid of its small-batch schedule are
// sized by it). `automatic` - the default, and what a BF16/FP8 session passes -
// means "the configured realization", i.e. the block_m tile.
[[nodiscard]] uint32_t qwen_native_gemm_row_tile(const QwenNativeGemmConfig &cfg,
                                                 QwenNativeQ8Mode mode) noexcept;
[[nodiscard]] Result<QwenNativeGemmPlan> plan_qwen_native_gemm_dispatch(
    uint64_t m, uint64_t n, uint64_t k, const QwenNativeGemmConfig &cfg,
    QwenNativeQ8Mode mode = QwenNativeQ8Mode::automatic) noexcept;

// `__global__` name of one realization. NVRTC reflects by name, the engine logs it
// and the device-free tests assert on it, so it is part of the contract.
[[nodiscard]] luisa::string_view qwen_native_gemm_entry_name(QwenWeightFormat format,
                                                             QwenNativeQ8Mode mode) noexcept;

// The CUDA C++ translation unit this module hands to NVRTC. Exposed so the host
// tests can assert the generated text carries the requested tiling and so a
// failure can be printed.
// `format` selects the weight realization baked into the source (QN_FP8/QN_Q8)
// and, for Q8_0, `cfg.q8_mode` selects WHICH of the three it is; a Q8_0 source
// request with `automatic` is refused (an empty string) because "automatic" is a
// host-side choice between two compiled sources, never one kernel.
[[nodiscard]] luisa::string qwen_native_gemm_cuda_source(const QwenNativeGemmConfig &cfg,
                                                        bool residual,
                                                        QwenWeightFormat format = QwenWeightFormat::bf16);

// ---------------------------------------------------------------------------
// FUSED FFN gate+up prefill GEMM with the SwiGLU epilogue (plan.md P1-3)
// ---------------------------------------------------------------------------
// y[m, n] = silu(x[m,:] . w_gate[n,:]) * (x[m,:] . w_up[n,:]), silu(g) = g/(1+e^-g)
// computed as ONE launch instead of two GEMMs plus the SwiGLU pass. ABI (six
// buffers, then M, N, K):
//   0 x      [M, K] FP32
//   1 w_gate [N, K] packed uint32 words (BF16 2/word, FP8 E4M3 and Q8_0 4/word)
//   2 s_gate the format's scale buffer (a dummy for BF16)
//   3 w_up   [N, K] packed, same format and shape as w_gate
//   4 s_up   the format's scale buffer (a dummy for BF16)
//   5 y      [M, N] FP32 out, row-major
// Realizations: BF16, FP8 E4M3 and the Q8_0 `bf16_widen` arm - the three whose
// weight staging produces BF16 mma operands. The two int8 Q8_0 realizations
// (int8_mma, dp4a) have no fused variant, so `create()` compiles none for them and
// has_swiglu() answers false; the engine then keeps the 3-launch chain.
//
// The FUSED tiling is measured separately from the single-weight one (an extra
// 16 KiB of weight tile and a second accumulator quad change the balance) and is
// recorded in qwen_native_gemm_swiglu_config().
[[nodiscard]] bool qwen_native_gemm_swiglu_supported(QwenWeightFormat format,
                                                     QwenNativeQ8Mode mode) noexcept;

// The tiling the fused SwiGLU kernel ships with (see the measurement table on
// qwen_native_gemm_swiglu_config() in native_gemm.cpp).
[[nodiscard]] QwenNativeGemmConfig qwen_native_gemm_swiglu_config() noexcept;

// EXPERIMENTAL A/B KNOB, exactly like LUISA_QWEN_GDN_CHUNK (qwen/native_gdn.h):
// `LUISA_QWEN_SWIGLU_TILE=64x64x4` compiles the second measured candidate tiling of
// the fused kernel instead of the shipped one, so the two can be compared on one
// box without a rebuild. Unset, empty or malformed values are IGNORED (a typo must
// never disable the path).
inline constexpr char qwen_native_gemm_swiglu_tile_env[] = "LUISA_QWEN_SWIGLU_TILE";

// ---------------------------------------------------------------------------
// SHAPE-SPECIALIZED DISPATCH TABLES (plan P2-4)
// ---------------------------------------------------------------------------
// One MEASURED block tile per shape bucket, in bucket order: row 0 is the
// default/fallback tile, the remaining rows are the specializations
// qwen_native_gemm_tile_index_for() selects for the shapes that measured faster
// there. `create()` compiles every row of the table when the caller asked for the
// default tiling (see the class comment), and `build_dispatch()` dispatches the row
// the shape rule picks - so the tile that runs is a function of (M, N, K) instead of
// one compromise geometry for a whole prompt.
struct QwenNativeGemmTileEntry {
    const char *name;
    QwenNativeGemmConfig cfg;
};

// The table of one weight format. BF16 has four rows (128x64x8 default, 64x128x8,
// 64x64x4, 32x128x4); Q8_0 and FP8 E4M3 have three (their int8/scale staging needs a
// wider k step per weight word, so the narrow 32x128 row is not in their table).
[[nodiscard]] luisa::span<const QwenNativeGemmTileEntry> qwen_native_gemm_tuning_table(
    QwenWeightFormat format) noexcept;

// `LUISA_QWEN_CUDA_GEMM_BUCKET=<index|name>` pins one table row for an A/B run (the
// names are the table's own, e.g. `wide_64x128`). Unset, empty, malformed and
// out-of-range values are IGNORED (a typo must never disable the path), which is why
// the override answers `table.size()` when nothing is pinned.
inline constexpr char qwen_native_gemm_bucket_env[] = "LUISA_QWEN_CUDA_GEMM_BUCKET";
// Existing single-tile A/B override (`LUISA_QWEN_CUDA_GEMM_TILE=128x64x8`): when it
// names a legal tile the table is bypassed entirely and exactly that tile is compiled.
inline constexpr char qwen_native_gemm_tile_env[] = "LUISA_QWEN_CUDA_GEMM_TILE";

// Pinned table row of `format`, or `qwen_native_gemm_tuning_table(format).size()`.
[[nodiscard]] uint32_t qwen_native_gemm_bucket_override(QwenWeightFormat format) noexcept;

// Table row a (M, N, K) projection of `format` dispatches. The rule is the measured
// one (see native_gemm.cpp for the numbers behind each row); it always answers a
// legal index, and a pinned `LUISA_QWEN_CUDA_GEMM_BUCKET` wins over the rule.
[[nodiscard]] uint32_t qwen_native_gemm_tile_index_for(QwenWeightFormat format, uint64_t m,
                                                       uint64_t n, uint64_t k) noexcept;

// Table row of the FUSED SwiGLU kernel: 0 is the shipped 128x64x32/8-warp tile, 1
// the 64x64x32/4-warp one (the measured small-M winner of the fused pair).
[[nodiscard]] uint32_t qwen_native_gemm_swiglu_tile_index_for(QwenWeightFormat format,
                                                             uint64_t m) noexcept;

// `__global__` name of the fused kernel for one realization (empty when the
// realization has no fused variant).
[[nodiscard]] luisa::string_view qwen_native_gemm_swiglu_entry_name(QwenWeightFormat format,
                                                                   QwenNativeQ8Mode mode) noexcept;

// The CUDA C++ translation unit of the fused kernel; empty when the requested
// (format, realization) pair has no fused variant, or when `cfg.q8_mode` is
// `automatic` for Q8_0 (a host-side choice, never one kernel).
[[nodiscard]] luisa::string qwen_native_gemm_swiglu_cuda_source(const QwenNativeGemmConfig &cfg,
                                                               QwenWeightFormat format);

// Owner of the compiled tensor-core GEMM variants of one weight format.
//
// Lifetime: `create()` compiles through `NativeShaderExt`, `reset()`/
// ~QwenNativeGemm destroy the `NativeShader` instances (strictly before the
// `Device`), and every dispatch must have completed before that - the engine
// synchronizes before it tears the engine down, exactly like its DSL shaders.
// Non-copyable, non-movable: it is held by value by the engine.
class QwenNativeGemm {
public:
    // Automatic Q8_0 needs two realizations (int8_mma + dp4a); every other case
    // compiles exactly one.
    static constexpr uint32_t max_variants = 2u;
    // Rows of the shape-specialized dispatch table one object can hold: four is the
    // longest table (BF16), so a table-mode object compiles `max_tile_variants` tiles
    // at most and a single-tile object exactly one.
    static constexpr uint32_t max_tile_variants = 4u;
    // Fused SwiGLU tiles: the shipped 128x64x32/8-warp schedule and the measured
    // 64x64x32/4-warp small-M one.
    static constexpr uint32_t max_swiglu_tiles = 2u;

private:
    // ONE compiled table row: its tiling, the plain and residual shaders and the
    // reflection table they share (the row's entry point is the realization's name,
    // so every row of one realization has the same one).
    struct Tile {
        QwenNativeGemmConfig cfg{};
        compute::NativeShader plain;
        compute::NativeShader residual;
        compute::NativeShaderResourceBinding bindings[5]{};
        uint32_t binding_count{0u};
        luisa::string entry_point;
        [[nodiscard]] bool valid() const noexcept { return binding_count != 0u; }
    };
    struct Variant {
        QwenNativeQ8Mode mode{QwenNativeQ8Mode::automatic};
        Tile tiles[max_tile_variants];
        uint32_t tile_count{0u};
        [[nodiscard]] bool valid() const noexcept { return tile_count != 0u && tiles[0].valid(); }
    };
    compute::NativeShaderExt *_ext{nullptr};
    Variant _variants[max_variants];
    uint32_t _variant_count{0u};
    // Session tile: what the caller asked for (after the LUISA_QWEN_CUDA_GEMM_TILE
    // override). In table mode it is the row the shape rule calls the default, i.e.
    // the tile `config()` has always reported.
    QwenNativeGemmConfig _cfg{};
    QwenWeightFormat _format{QwenWeightFormat::bf16};
    bool _fp8{false};
    // TRUE when the object compiled the shape-specialized table instead of one tile.
    bool _table_mode{false};
    double _jit_ms{0.0};
    // FUSED FFN gate+up SwiGLU kernel (plan.md P1-3, shape-specialized in P2-4).
    // Compiled only for the three realizations whose staging produces BF16 mma
    // operands; `_swiglu_count` is 2 for the measured pair of tiles, 1 when
    // LUISA_QWEN_SWIGLU_TILE pins one, and 0 when the fused arm is off - a compile
    // failure leaves it off (and the object valid) so the engine falls back to the
    // 3-launch chain instead of the whole accelerator being lost.
    compute::NativeShader _swiglu[max_swiglu_tiles];
    QwenNativeGemmConfig _swiglu_cfgs[max_swiglu_tiles]{};
    uint32_t _swiglu_count{0u};
    double _swiglu_jit_ms{0.0};
public:
    QwenNativeGemm() noexcept = default;
    ~QwenNativeGemm() noexcept { reset(); }
    QwenNativeGemm(const QwenNativeGemm &) = delete;
    QwenNativeGemm &operator=(const QwenNativeGemm &) = delete;

    // Compile the plain and the residual variant of every realization `format` +
    // `cfg.q8_mode` selects. TABLE MODE (plan P2-4): when `cfg` is the DEFAULT tiling
    // (128x64x32, 8 warps), LUISA_QWEN_CUDA_GEMM_TILE pins no other tile and - for
    // Q8_0 - the resolved realization is the widened BF16 one, every row of
    // qwen_native_gemm_tuning_table(format) is compiled and build_dispatch() picks the
    // row by shape. Any other request (a custom tile in a test, a pinned tile, an
    // explicit int8_mma/dp4a realization) compiles exactly the one tile asked for.
    // Fails closed: on any failure the object stays invalid
    // (`valid() == false`) and `detail` carries the NVRTC/reflection message.
    // `jit_ms` records the measured COLD compile cost of this call (all
    // realizations and tiles), which is what a caller reports honestly as start-up
    // latency.
    [[nodiscard]] Status create(compute::Device &device, QwenWeightFormat format,
                                const QwenNativeGemmConfig &cfg) noexcept;
    void reset() noexcept;

    [[nodiscard]] bool valid() const noexcept { return _variant_count != 0u && _variants[0].valid(); }
    [[nodiscard]] bool has_residual() const noexcept {
        return _variant_count != 0u && static_cast<bool>(_variants[0].tiles[0].residual);
    }
    // TRUE only when the fused FFN gate+up SwiGLU kernel is compiled and
    // dispatchable (BF16 / FP8 E4M3 / Q8_0 bf16_widen). `false` makes the engine
    // keep the 2-GEMM + SwiGLU chain, so this is a capability answer, never a knob.
    [[nodiscard]] bool has_swiglu() const noexcept {
        return _swiglu_count != 0u && static_cast<bool>(_swiglu[0]);
    }
    // The fused tile of slot 0: the shipped/default one, or the single tile
    // LUISA_QWEN_SWIGLU_TILE pinned.
    [[nodiscard]] const QwenNativeGemmConfig &swiglu_config() const noexcept { return _swiglu_cfgs[0]; }
    // The fused tile a dispatch of `m` rows takes (`swiglu_config()` when the fused
    // arm holds a single tile or is off).
    [[nodiscard]] const QwenNativeGemmConfig &swiglu_config_for(uint64_t m) const noexcept;
    // Number of compiled fused SwiGLU tiles: 2 for the measured pair, 1 when the A/B
    // override pins one, 0 when the fused arm is off.
    [[nodiscard]] uint32_t swiglu_tile_count() const noexcept { return _swiglu_count; }
    [[nodiscard]] double swiglu_jit_ms() const noexcept { return _swiglu_jit_ms; }
    [[nodiscard]] bool is_fp8() const noexcept { return _fp8; }
    [[nodiscard]] bool is_q8() const noexcept { return _format == QwenWeightFormat::q8_0; }
    [[nodiscard]] const QwenNativeGemmConfig &config() const noexcept { return _cfg; }
    [[nodiscard]] QwenWeightFormat format() const noexcept { return _format; }
    [[nodiscard]] double jit_ms() const noexcept { return _jit_ms; }
    [[nodiscard]] uint32_t variant_count() const noexcept { return _variant_count; }
    // TRUE when the object compiled the shape-specialized table (more than one tile)
    // instead of exactly one tile.
    [[nodiscard]] bool table_mode() const noexcept { return _table_mode; }
    // Number of compiled tiles: the table size in table mode, 1 in single-tile mode.
    [[nodiscard]] uint32_t tile_count() const noexcept {
        return _variant_count == 0u ? 0u : _variants[0].tile_count;
    }
    // Tiling of compiled tile `idx` (`config()` when nothing is compiled or the index
    // is out of range, so the answer is always a legal configuration).
    [[nodiscard]] const QwenNativeGemmConfig &tile_config(uint32_t idx) const noexcept;
    // Tiling a (m, n, k) dispatch really uses: the table row the shape rule picks, or
    // `config()` in single-tile mode. This is what a report must print as its pass
    // rows instead of assuming one geometry.
    [[nodiscard]] const QwenNativeGemmConfig &tile_config_for(uint64_t m, uint64_t n,
                                                             uint64_t k) const noexcept;
    [[nodiscard]] luisa::string_view entry_point() const noexcept {
        return _variant_count == 0u ?
                   luisa::string_view{} :
                   luisa::string_view{_variants[0].tiles[0].entry_point};
    }
    // `__global__` name of a COMPILED realization (empty when it was not compiled).
    [[nodiscard]] luisa::string_view entry_point(QwenNativeQ8Mode mode) const noexcept;
    [[nodiscard]] luisa::span<const compute::NativeShaderResourceBinding> bindings() const noexcept {
        return _variant_count == 0u ?
                   luisa::span<const compute::NativeShaderResourceBinding>{} :
                   luisa::span<const compute::NativeShaderResourceBinding>{
                       _variants[0].tiles[0].bindings, _variants[0].tiles[0].binding_count};
    }

    // Realization a dispatch of `rows` rows takes. For BF16/FP8 this is always
    // `automatic` (the single compiled realization); for Q8_0 it is the concrete
    // mode, so a caller can build the matching oracle and a report can name what
    // ran instead of guessing.
    [[nodiscard]] QwenNativeQ8Mode q8_mode_for_rows(uint64_t rows) const noexcept;

    // Build one dispatch command. The views must cover the whole GEMM:
    // `x` [m,k] FP32, `w` [n,k] packed, `scales` (the format's scale buffer; any
    // size for BF16), `residual` [m,n] FP32 when `residual_epilogue` else a dummy
    // 1-element view, `y` [m,n] FP32. In table mode the (m, n, k) shape selects the
    // compiled tile (qwen_native_gemm_tile_index_for) and its plan and shaders are the
    // ones used; in single-tile mode the single tile is used, exactly as before.
    // Returns nullptr and fills `error` on a geometry the tiling cannot index -
    // callers validate with validate_qwen_native_gemm_shape() at create time, so this
    // is a defensive check, not a fallback path.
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
    // writes y[m, n] = silu(x . w_gate[n]) * (x . w_up[n]) for the whole [m, n] tile.
    // The views must cover both projections: `x` [m, k] FP32, `w_gate`/`w_up` [n, k]
    // packed in the session's format, `s_gate`/`s_up` the format's scale buffers
    // (dummy views for BF16), `y` [m, n] FP32. Returns nullptr and fills `error` when
    // the fused kernel is not compiled or the geometry cannot be dispatched - callers
    // gate on has_swiglu() first, so this is a defensive check, not a fallback.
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
