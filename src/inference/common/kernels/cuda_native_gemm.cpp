// Qwen3.5-4B tensor-core PREFILL GEMM through the CUDA native-shader route
// (opt_plan/09 N1a, plan P0-1) -- implementation. See native_gemm.h for the
// contract and native_gemm_kernel.h for the device code.
//
// There is no DSL, no AST and no backend plugin here: the device code is a CUDA
// C++ translation unit that NVRTC compiles at run time (through the CUDA
// backend's NativeShaderExtension) and the launcher binds the five buffers plus
// three scalars by reflection index. That is also why this file only ever
// reports failures: every step (extension lookup, NVRTC, reflection, module
// load) is a hard gate that leaves the object invalid rather than producing a
// half-working accelerator.
#include "inference/common/kernels/cuda_native_gemm.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "inference/common/kernels/cuda_native_gemm_kernel.h"

namespace luisa::inference {

luisa::string_view qwen_native_q8_mode_name(QwenNativeQ8Mode mode) noexcept {
    switch (mode) {
        case QwenNativeQ8Mode::automatic: return luisa::string_view{"auto"};
        case QwenNativeQ8Mode::bf16_widen: return luisa::string_view{"bf16_widen"};
        case QwenNativeQ8Mode::dp4a: return luisa::string_view{"dp4a"};
        case QwenNativeQ8Mode::int8_mma: return luisa::string_view{"int8_mma"};
    }
    return luisa::string_view{"unknown"};
}

Result<QwenNativeQ8Mode> parse_qwen_native_q8_mode(luisa::string_view name) noexcept {
    if (name == luisa::string_view{"auto"} || name == luisa::string_view{"automatic"}) {
        return Result<QwenNativeQ8Mode>::success(QwenNativeQ8Mode::automatic);
    }
    if (name == luisa::string_view{"bf16"} || name == luisa::string_view{"bf16_widen"} ||
        name == luisa::string_view{"widen"}) {
        return Result<QwenNativeQ8Mode>::success(QwenNativeQ8Mode::bf16_widen);
    }
    if (name == luisa::string_view{"dp4a"}) {
        return Result<QwenNativeQ8Mode>::success(QwenNativeQ8Mode::dp4a);
    }
    if (name == luisa::string_view{"int8"} || name == luisa::string_view{"int8_mma"} ||
        name == luisa::string_view{"mma"}) {
        return Result<QwenNativeQ8Mode>::success(QwenNativeQ8Mode::int8_mma);
    }
    return Result<QwenNativeQ8Mode>::failure(
        StatusCode::invalid_argument,
        "unknown Q8_0 prefill realization; expected auto, bf16, dp4a or int8",
        luisa::string{name});
}

[[nodiscard]] bool parse_tile_override(const char *env_name, uint32_t &bm, uint32_t &bn,
                                       uint32_t &warps) noexcept {
    const char *text = std::getenv(env_name);
    if (text == nullptr || text[0] == '\0') { return false; }
    char *p1 = nullptr;
    const auto v1 = std::strtoul(text, &p1, 10);
    if (p1 == text || (*p1 != 'x' && *p1 != 'X')) { return false; }
    char *p2 = nullptr;
    const auto v2 = std::strtoul(p1 + 1, &p2, 10);
    if (p2 == p1 + 1 || (*p2 != 'x' && *p2 != 'X')) { return false; }
    char *p3 = nullptr;
    const auto v3 = std::strtoul(p2 + 1, &p3, 10);
    if (p3 == p2 + 1 || *p3 != '\0') { return false; }
    if (v1 == 0ul || v2 == 0ul || v3 == 0ul || v1 > 256ul || v2 > 256ul || v3 > 16ul) {
        return false;
    }
    bm = static_cast<uint32_t>(v1);
    bn = static_cast<uint32_t>(v2);
    warps = static_cast<uint32_t>(v3);
    return true;
}

}// namespace luisa::inference

namespace luisa::inference::dsl {

namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

// Parameters of the device kernel, in declaration order: five buffer bindings
// followed by three scalar kernel parameters (M, N, K).
constexpr uint32_t qwen_native_gemm_bindings = 5u;
constexpr uint32_t qwen_native_gemm_scalar_bytes = 3u * sizeof(uint32_t);
// The fused FFN gate+up SwiGLU kernel binds SIX buffers (x, w_gate, s_gate, w_up,
// s_up, y) and the same three scalars.
constexpr uint32_t qwen_native_gemm_swiglu_bindings = 6u;

[[nodiscard]] Status err(StatusCode code, luisa::string msg, luisa::string detail = {}) {
    return Status::error(code, std::move(msg), std::move(detail));
}

void substitute(luisa::string &text, luisa::string_view token, uint32_t value) noexcept {
    auto replacement = luisa::format("{}", value);
    for (auto pos = text.find(token); pos != luisa::string::npos;
         pos = text.find(token, pos + replacement.size())) {
        text.replace(pos, token.size(), replacement);
    }
}

void substitute(luisa::string &text, luisa::string_view token, luisa::string_view value) noexcept {
    for (auto pos = text.find(token); pos != luisa::string::npos;
         pos = text.find(token, pos + value.size())) {
        text.replace(pos, token.size(), value);
    }
}

// QN_Q8 code of a realization inside native_gemm_kernel.h: 0 none, 1 bf16_widen,
// 2 int8_mma, 3 dp4a. It is NOT the enum's numeric value (that order is the
// CLI/report order), so the translation is spelled out ONCE here: substituting the
// enum value directly is exactly how an "int8_mma" session silently ran the dp4a
// kernel, so nothing else may index the template by an enum value.
[[nodiscard]] constexpr uint32_t q8_template_code(QwenNativeQ8Mode mode) noexcept {
    switch (mode) {
        case QwenNativeQ8Mode::bf16_widen: return 1u;
        case QwenNativeQ8Mode::int8_mma: return 2u;
        case QwenNativeQ8Mode::dp4a: return 3u;
        default: return 0u;// `automatic` is not a kernel
    }
}

// ---------------------------------------------------------------------------
// Shape-specialized dispatch tables (plan P2-4)
// ---------------------------------------------------------------------------
// One row per MEASURED shape bucket, row 0 being the default/fallback tile. The
// numbers behind the rows are the same ones qwen_native_q8_auto_mode and
// qwen_native_gemm_swiglu_config document: a 128x64 block tile halves the number of
// weight passes over DRAM/L2, a 64x128 tile keeps the k staging of a narrow M, and
// the 64x64 / 32x128 rows are the small-M shapes where a 128-row tile leaves most of
// its rows masked off (a prefill chunk of 16..256 rows).
constexpr QwenNativeGemmTileEntry qwen_native_gemm_bf16_tiles[] = {
    {"default_128x64", {128u, 64u, 32u, 8u}},
    {"wide_64x128", {64u, 128u, 32u, 8u}},
    {"med_64x64", {64u, 64u, 32u, 4u}},
    {"small_32x128", {32u, 128u, 32u, 4u}},
};
constexpr QwenNativeGemmTileEntry qwen_native_gemm_scaled_tiles[] = {
    {"default_128x64", {128u, 64u, 32u, 8u}},
    {"wide_64x128", {64u, 128u, 32u, 8u}},
    {"med_64x64", {64u, 64u, 32u, 4u}},
};

// EXPERIMENTAL A/B KNOB of the fused tile, shared by qwen_native_gemm_swiglu_config()
// and create(): `LUISA_QWEN_SWIGLU_TILE=64x64x4` names a legal fused tile (the fused
// kernel's shared budget is the two-weight-tile one, so it has its own gate). Returns
// false - and leaves `out` untouched - for unset, empty or malformed values.
[[nodiscard]] bool parse_qwen_native_gemm_swiglu_tile(QwenNativeGemmConfig &out) noexcept {
    uint32_t obm = 0u, obn = 0u, ow = 0u;
    if (!parse_tile_override(qwen_native_gemm_swiglu_tile_env, obm, obn, ow)) { return false; }
    auto candidate = QwenNativeGemmConfig{};
    candidate.block_m = obm;
    candidate.block_n = obn;
    candidate.warps = ow;
    if (!validate_qwen_native_gemm_config(candidate).ok()) { return false; }
    const uint64_t stride = static_cast<uint64_t>(candidate.block_k) / 2ull + 4ull;
    const uint64_t smem =
        2ull * (static_cast<uint64_t>(candidate.block_m) + 2ull * candidate.block_n) *
        stride * 4ull;
    if (smem > 48ull * 1024ull) { return false; }
    out = candidate;
    return true;
}

}// namespace

bool qwen_native_gemm_supported_format(QwenWeightFormat format) noexcept {
    // BF16 is the tensor-core native format: the stored codes ARE the mma
    // operands, so the weight path is a pure cp.async copy. FP8 E4M3 gets its own
    // realization: the same `[N,K]` buffer and the same 64-element scale groups,
    // with the codes widened (and scaled) from registers into the BF16 shared tile.
    // Q8_0 (4 signed int8 codes per word, one FP32 scale per 32-element block) has
    // THREE realizations (see QwenNativeQ8Mode): a widened BF16 one, a real int8
    // tensor-core one and a dp4a one. All of them consume the stored buffer
    // verbatim - no repacking, no host conversion.
    // Nothing else is accepted, so a future storage format cannot silently reach a
    // kernel that does not implement it.
    return format == QwenWeightFormat::bf16 || format == QwenWeightFormat::fp8_e4m3 ||
           format == QwenWeightFormat::q8_0;
}

luisa::span<const QwenNativeGemmTileEntry> qwen_native_gemm_tuning_table(
    QwenWeightFormat format) noexcept {
    switch (format) {
        case QwenWeightFormat::bf16:
            return luisa::span<const QwenNativeGemmTileEntry>{
                qwen_native_gemm_bf16_tiles, 4u};
        case QwenWeightFormat::fp8_e4m3:
        case QwenWeightFormat::q8_0:
            // The 8-bit realizations widen/sign-extend 4 codes per packed word, so
            // their measured table stops at the 64x64 row: the narrow 32x128 tile was
            // measured on BF16 only.
            return luisa::span<const QwenNativeGemmTileEntry>{
                qwen_native_gemm_scaled_tiles, 3u};
        default: break;
    }
    return {};// no realization, so no table
}

uint32_t qwen_native_gemm_bucket_override(QwenWeightFormat format) noexcept {
    const auto table = qwen_native_gemm_tuning_table(format);
    auto value = std::getenv(qwen_native_gemm_bucket_env);
    if (value == nullptr || value[0] == '\0') { return static_cast<uint32_t>(table.size()); }
    // A row index first, then a row name: a typo must never disable the path, so an
    // unknown value is IGNORED exactly like an out-of-range index.
    char *end = nullptr;
    const auto parsed = std::strtoul(value, &end, 10);
    if (end != value && *end == '\0') {
        return parsed < table.size() ? static_cast<uint32_t>(parsed)
                                     : static_cast<uint32_t>(table.size());
    }
    for (auto i = 0u; i < table.size(); i++) {
        if (luisa::string_view{table[i].name} == luisa::string_view{value}) { return i; }
    }
    return static_cast<uint32_t>(table.size());
}

uint32_t qwen_native_gemm_tile_index_for(QwenWeightFormat format, uint64_t m, uint64_t n,
                                         uint64_t k) noexcept {
    // The measured table is keyed on (M, N): K only changes the weight traffic, which
    // is the same multiple of the row tile for every row of the table.
    (void)k;
    const auto table = qwen_native_gemm_tuning_table(format);
    if (table.empty()) { return 0u; }
    if (auto pinned = qwen_native_gemm_bucket_override(format); pinned < table.size()) {
        return pinned;
    }
    // A row the format's table does not have (a pinned/partial table) falls back to
    // the default row instead of indexing past the end.
    const auto row = [&](uint32_t idx) { return idx < table.size() ? idx : 0u; };
    switch (format) {
        case QwenWeightFormat::bf16:
            // One m16 fragment row set is what a prefill chunk of <= 32 rows fills, so
            // the widest narrow-M tile wins there.
            if (m <= 32u) { return row(3u); }
            if (n <= 2560u) {
                if (m <= 128u) { return row(3u); }
                if (m <= 256u) { return row(n <= 1024u ? 3u : 2u); }
                // The GDN gate/alpha/beta pair (n = 32) and the 2560-wide projections
                // keep the 64x128 tile at a large M: a 128-row tile under-fills grid.x.
                return row(n >= 2560u ? 1u : 0u);
            }
            // n > 2560 (ffn_gate_up 9216, ffn_down 2560+): a small M keeps the 64x64
            // tile, a mid M the 128x64 default, and a large M the 64x128 one.
            if (m <= 64u) { return row(2u); }
            if (m <= 128u) { return row(0u); }
            return row(1u);
        case QwenWeightFormat::q8_0:
            if (n <= 2560u && m <= 256u) { return row(2u); }
            if (n > 2560u && m <= 32u) { return row(1u); }
            return row(0u);
        case QwenWeightFormat::fp8_e4m3:
            if (n > 2560u && m <= 32u) { return row(1u); }
            // m in [128, 256] with a narrow N: the 64x64 tile. The `(m <= 128u || n <=
            // 1024u)` disjunct is kept verbatim from the measured rule (at m == 128 the
            // two spellings agree; it documents that the 128-row boundary itself belongs
            // to this bucket).
            if (n <= 2560u && m >= 128u && m <= 256u && (m <= 128u || n <= 1024u)) {
                return row(2u);
            }
            return row(0u);
        default: break;
    }
    return 0u;
}

uint32_t qwen_native_gemm_swiglu_tile_index_for(QwenWeightFormat format, uint64_t m) noexcept {
    // Slot 0 is the shipped 128x64x32/8-warp tile, slot 1 the 64x64x32/4-warp one.
    // The fused kernel streams TWO weight tiles, so it is the small-M shapes that gain
    // from the smaller block (and, for Q8_0, the large-M ones that lose less to the
    // doubled pass count at 64 rows than at 128).
    if (format == QwenWeightFormat::q8_0) { return (m <= 64u || m >= 256u) ? 1u : 0u; }
    return m <= 64u ? 1u : 0u;
}

Status validate_qwen_native_gemm_config(const QwenNativeGemmConfig &cfg) noexcept {
    if (cfg.block_k != 32u) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM requires a 32-element k step",
                   luisa::format("block_k = {}", cfg.block_k));
    }
    if (cfg.block_m % 32u != 0u || cfg.block_n % 32u != 0u) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM block tile must be a multiple of the 32x32 warp tile",
                   luisa::format("block_m = {}, block_n = {}", cfg.block_m, cfg.block_n));
    }
    if (cfg.warps == 0u || (cfg.warps != 1u && cfg.warps % 2u != 0u) || cfg.warps > 16u) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM needs 1 or an even warp count in [1,16]",
                   luisa::format("warps = {}", cfg.warps));
    }
    const auto n_warps = cfg.block_n / 32u;
    const auto m_warps = cfg.warps / n_warps;
    if (n_warps == 0u || m_warps == 0u || cfg.warps % n_warps != 0u ||
        cfg.block_m != m_warps * 32u) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM warp grid must tile the block tile exactly",
                   luisa::format("block_m = {}, block_n = {}, warps = {}",
                                 cfg.block_m, cfg.block_n, cfg.warps));
    }
    const auto block = static_cast<uint64_t>(cfg.block());
    if ((static_cast<uint64_t>(cfg.block_m) * cfg.block_k) % (4ull * block) != 0u ||
        (static_cast<uint64_t>(cfg.block_m) * cfg.block_k) / (4ull * block) == 0u) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM stage A must divide evenly across the block",
                   luisa::format("block_m = {}, block_k = {}, block = {}",
                                 cfg.block_m, cfg.block_k, cfg.block()));
    }
    if ((static_cast<uint64_t>(cfg.block_n) * (cfg.block_k / 8u)) % block != 0u ||
        (static_cast<uint64_t>(cfg.block_n) * (cfg.block_k / 4u)) % block != 0u) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM stage B must divide evenly across the block",
                   luisa::format("block_n = {}, block_k = {}, block = {}",
                                 cfg.block_n, cfg.block_k, cfg.block()));
    }
    const auto stride = static_cast<uint64_t>(cfg.block_k) / 2ull + 4ull;
    const auto smem_bytes =
        2ull * (static_cast<uint64_t>(cfg.block_m) + cfg.block_n) * stride * 4ull;
    if (smem_bytes > 48ull * 1024ull) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM shared tile exceeds the 48 KiB static budget",
                   luisa::format("{} B > 49152 B", smem_bytes));
    }
    return Status::success();
}

Status validate_qwen_native_gemm_shape(uint64_t m, uint64_t n, uint64_t k,
                                       QwenWeightFormat format, uint32_t fp8_group) noexcept {
    if (!qwen_native_gemm_supported_format(format)) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM has no realization for this weight format",
                   luisa::string{qwen_weight_format_name(format)});
    }
    if (k == 0u || (k & 1u) != 0u) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM needs a nonzero even K (packed-word ABI)",
                   luisa::format("k = {}", k));
    }
    if (format == QwenWeightFormat::fp8_e4m3) {
        // One packed word is 4 codes, and the widening reads a whole word: K must
        // be a multiple of 4 so no word straddles a row end, and the scale group
        // must be a multiple of 4 so no word straddles a group (one scale load per
        // word). Both hold for the model (K = 2560/4096/9216, group 64).
        if ((k & 3u) != 0u) {
            return err(StatusCode::unsupported,
                       "native FP8 tensor GEMM needs K % 4 == 0 (a packed word must not "
                       "straddle a row end)",
                       luisa::format("k = {}", k));
        }
        if (fp8_group == 0u || (fp8_group & 3u) != 0u) {
            return err(StatusCode::unsupported,
                       "native FP8 tensor GEMM needs a scale group that is a nonzero multiple "
                       "of 4",
                       luisa::format("group = {}", fp8_group));
        }
    }
    if (format == QwenWeightFormat::q8_0) {
        // Q8_0: the k step IS one GGUF block, so K must be a whole number of
        // 32-element blocks and the group must be the block size. Reuse the
        // format's own validator so the engine, the uploader and this kernel can
        // never disagree about what a Q8_0 matrix is.
        if (auto s = validate_qwen_q8_0_geometry(k, fp8_group); !s.ok()) { return s; }
    }
    if (n == 0u) {
        return err(StatusCode::invalid_argument, "native tensor GEMM needs n > 0");
    }
    if (m == 0u) {
        return Status::success();// nothing to dispatch
    }
    if (m > 0xFFFFFFFFull || n > 0xFFFFFFFFull || k > 0xFFFFFFFFull) {
        return err(StatusCode::invalid_argument,
                   "native tensor GEMM geometry exceeds the 32-bit kernel ABI");
    }
    return Status::success();
}

uint32_t qwen_native_gemm_row_tile(const QwenNativeGemmConfig &cfg,
                                   QwenNativeQ8Mode mode) noexcept {
    // The dp4a realization's device code is a fixed 64-row tile
    // (QN_DBM in native_gemm_kernel.h), so its grid must tile M by that number.
    return mode == QwenNativeQ8Mode::dp4a ? 64u : cfg.block_m;
}

Result<QwenNativeGemmPlan> plan_qwen_native_gemm_dispatch(
    uint64_t m, uint64_t n, uint64_t k, const QwenNativeGemmConfig &cfg,
    QwenNativeQ8Mode mode) noexcept {
    if (auto s = validate_qwen_native_gemm_config(cfg); !s.ok()) {
        return Result<QwenNativeGemmPlan>::failure(std::move(s));
    }
    QwenNativeGemmPlan plan;
    plan.block = cfg.block();
    if (m == 0u || n == 0u || k == 0u) { return Result<QwenNativeGemmPlan>::success(plan); }
    const auto rows_per_block = static_cast<uint64_t>(qwen_native_gemm_row_tile(cfg, mode));
    const auto blocks_x = (m + rows_per_block - 1u) / rows_per_block;
    const auto blocks_y = (n + cfg.block_n - 1u) / cfg.block_n;
    // The CUDA grid envelope is 2^31-1 blocks per dimension; the portable
    // 65535-groups-per-dimension rule the DSL planners enforce is stricter and
    // is what a benchmark harness may assert against.
    if (blocks_x == 0u || blocks_y == 0u ||
        blocks_x > kQwenMaxGroupsPerDim || blocks_y > kQwenMaxGroupsPerDim) {
        return Result<QwenNativeGemmPlan>::failure(err(
            StatusCode::unsupported,
            "native tensor GEMM grid exceeds the portable per-dimension envelope",
            luisa::format("{},{} blocks", blocks_x, blocks_y)));
    }
    const auto threads_x = static_cast<uint64_t>(blocks_x) * plan.block;
    if (threads_x > 0x7FFFFFFFull) {
        return Result<QwenNativeGemmPlan>::failure(err(
            StatusCode::invalid_argument, "native tensor GEMM dispatch exceeds uint31 threads"));
    }
    plan.blocks_x = static_cast<uint32_t>(blocks_x);
    plan.blocks_y = static_cast<uint32_t>(blocks_y);
    plan.threads_x = static_cast<uint32_t>(threads_x);
    plan.blocks = blocks_x * blocks_y;
    return Result<QwenNativeGemmPlan>::success(plan);
}

luisa::string_view qwen_native_gemm_entry_name(QwenWeightFormat format,
                                               QwenNativeQ8Mode mode) noexcept {
    if (format != QwenWeightFormat::q8_0) { return luisa::string_view{"qwen_native_gemm_bf16"}; }
    switch (mode) {
        case QwenNativeQ8Mode::bf16_widen: return luisa::string_view{"qwen_native_gemm_q8_widen"};
        case QwenNativeQ8Mode::dp4a: return luisa::string_view{"qwen_native_gemm_q8_dp4a"};
        case QwenNativeQ8Mode::int8_mma: return luisa::string_view{"qwen_native_gemm_q8_i8mma"};
        default: break;
    }
    return luisa::string_view{};// `automatic` is never one kernel
}

luisa::string qwen_native_gemm_cuda_source(const QwenNativeGemmConfig &cfg, bool residual,
                                           QwenWeightFormat format) {
    if (format == QwenWeightFormat::q8_0 && cfg.q8_mode == QwenNativeQ8Mode::automatic) {
        // Fail closed: "automatic" is a host-side choice between two compiled
        // sources, never one kernel. create() resolves it before it gets here.
        return {};
    }
    const auto entry = qwen_native_gemm_entry_name(format, cfg.q8_mode);
    if (entry.empty()) { return {}; }
    auto source = luisa::string{qwen_native_gemm_cuda_template};
    substitute(source, "@BM@", cfg.block_m);
    substitute(source, "@BN@", cfg.block_n);
    substitute(source, "@BK@", cfg.block_k);
    substitute(source, "@WARPS@", cfg.warps);
    substitute(source, "@BLOCK@", cfg.block());
    substitute(source, "@RESIDUAL@", residual ? 1u : 0u);
    substitute(source, "@FP8@", format == QwenWeightFormat::fp8_e4m3 ? 1u : 0u);
    substitute(source, "@Q8@", format == QwenWeightFormat::q8_0 ?
                                   q8_template_code(cfg.q8_mode) :
                                   0u);
    // The scale group baked into the source is the format's own: Q8_0 is fixed at
    // the GGUF block size, FP8 uses the configured group, BF16 has none.
    substitute(source, "@GROUP@", format == QwenWeightFormat::q8_0 ? kQwenQ8BlockSize :
                                  format == QwenWeightFormat::fp8_e4m3 ? cfg.fp8_group :
                                                                         64u);
    substitute(source, "@ENTRY@", entry);
    return source;
}

// ---------------------------------------------------------------------------
// FUSED FFN gate+up prefill GEMM with the SwiGLU epilogue (plan.md P1-3)
// ---------------------------------------------------------------------------
bool qwen_native_gemm_swiglu_supported(QwenWeightFormat format, QwenNativeQ8Mode mode) noexcept {
    // Exactly the realizations whose weight staging produces BF16 mma operands: the
    // stored BF16 codes (QS 0), the widened FP8 codes, and the widened Q8_0 arm. An
    // explicit int8_mma / dp4a request has no fused variant, and `automatic` is not a
    // kernel - create() resolves it before it asks.
    switch (format) {
        case QwenWeightFormat::bf16:
        case QwenWeightFormat::fp8_e4m3:
            return mode == QwenNativeQ8Mode::automatic;
        case QwenWeightFormat::q8_0:
            return mode == QwenNativeQ8Mode::bf16_widen;
        default: return false;
    }
}

QwenNativeGemmConfig qwen_native_gemm_swiglu_config() noexcept {
    // MEASURED tile of the fused kernel (benchmark_qwen_decode --ffn-prefill, M =
    // 64/256/1024, N = 9216, K = 2560, RTX 4080 SUPER sm_89): see
    // docs/examples/example_qwen.md for the table that selected it. `warps` and the
    // block tile obey the same warp-grid rule as the single-weight kernel (one fixed
    // 32x32 warp tile of 2x4 m16/n8 mma fragments, so block_m = (warps/(block_n/32)) *
    // 32).
    QwenNativeGemmConfig cfg{};
    cfg.block_m = 128u;
    cfg.block_n = 64u;
    cfg.block_k = 32u;
    cfg.warps = 8u;
    cfg.fp8_group = 64u;
    cfg.q8_mode = QwenNativeQ8Mode::automatic;
    // EXPERIMENTAL A/B KNOB, exactly like LUISA_QWEN_GDN_CHUNK (qwen/native_gdn.h):
    // `LUISA_QWEN_SWIGLU_TILE=64x64x4` compiles the 64x64 tile with 4 warps instead,
    // so the two measured candidates can be compared on one box. Unset, empty or
    // malformed values are IGNORED (a typo must never disable the path), so an
    // ordinary run always compiles the measured default.
    auto overridden = QwenNativeGemmConfig{};
    if (parse_qwen_native_gemm_swiglu_tile(overridden)) { cfg = overridden; }
    return cfg;
}

luisa::string_view qwen_native_gemm_swiglu_entry_name(QwenWeightFormat format,
                                                      QwenNativeQ8Mode mode) noexcept {
    if (!qwen_native_gemm_swiglu_supported(format, mode)) { return luisa::string_view{}; }
    switch (format) {
        case QwenWeightFormat::bf16: return luisa::string_view{"qwen_native_gemm_swiglu_bf16"};
        case QwenWeightFormat::fp8_e4m3: return luisa::string_view{"qwen_native_gemm_swiglu_fp8"};
        case QwenWeightFormat::q8_0: return luisa::string_view{"qwen_native_gemm_swiglu_q8_widen"};
        default: break;
    }
    return luisa::string_view{};
}

luisa::string qwen_native_gemm_swiglu_cuda_source(const QwenNativeGemmConfig &cfg,
                                                  QwenWeightFormat format) {
    if (format == QwenWeightFormat::q8_0 && cfg.q8_mode == QwenNativeQ8Mode::automatic) {
        // Same rule as the single-weight source: "automatic" is a host-side choice.
        return {};
    }
    const auto entry = qwen_native_gemm_swiglu_entry_name(format, cfg.q8_mode);
    if (entry.empty()) { return {}; }
    auto source = luisa::string{qwen_native_gemm_swiglu_cuda_template};
    substitute(source, "@BM@", cfg.block_m);
    substitute(source, "@BN@", cfg.block_n);
    substitute(source, "@BK@", cfg.block_k);
    substitute(source, "@WARPS@", cfg.warps);
    substitute(source, "@BLOCK@", cfg.block());
    substitute(source, "@FP8@", format == QwenWeightFormat::fp8_e4m3 ? 1u : 0u);
    substitute(source, "@Q8@", format == QwenWeightFormat::q8_0 ? q8_template_code(cfg.q8_mode) : 0u);
    substitute(source, "@GROUP@", format == QwenWeightFormat::q8_0 ? kQwenQ8BlockSize :
                                  format == QwenWeightFormat::fp8_e4m3 ? cfg.fp8_group :
                                                                         64u);
    substitute(source, "@ENTRY@", entry);
    return source;
}

Status QwenNativeGemm::create(compute::Device &device, QwenWeightFormat format,
                              const QwenNativeGemmConfig &cfg) noexcept {
    reset();
    if (!qwen_native_gemm_supported_format(format)) {
        return err(StatusCode::unsupported,
                   "native tensor GEMM has no realization for this weight format",
                   luisa::string{qwen_weight_format_name(format)});
    }
    if (format != QwenWeightFormat::q8_0 && cfg.q8_mode != QwenNativeQ8Mode::automatic) {
        return err(StatusCode::unsupported,
                   "the Q8_0 prefill realization selector applies to q8_0 weights only",
                   luisa::format("format = {}, mode = {}",
                                 qwen_weight_format_name(format),
                                 qwen_native_q8_mode_name(cfg.q8_mode)));
    }
    auto eff_cfg = cfg;
    bool tile_override = false;
    {
        uint32_t obm = 0u, obn = 0u, ow = 0u;
        if (parse_tile_override(qwen_native_gemm_tile_env, obm, obn, ow)) {
            auto candidate = eff_cfg;
            candidate.block_m = obm;
            candidate.block_n = obn;
            candidate.warps = ow;
            if (validate_qwen_native_gemm_config(candidate).ok()) {
                eff_cfg = candidate;
                tile_override = true;
            }
        }
    }
    if (auto s = validate_qwen_native_gemm_config(eff_cfg); !s.ok()) { return s; }
    // The shape gate is per-format, and for FP8/Q8_0 it also pins the scale group
    // the generated source bakes in. A minimal probe that only the format/group
    // rules can reject: K = 4 satisfies every geometry rule of the BF16 and FP8
    // realizations, K = 32 (one whole Q8_0 block) the Q8_0 ones.
    const auto probe_k = format == QwenWeightFormat::q8_0 ? 32ull : 4ull;
    const auto probe_group = format == QwenWeightFormat::q8_0 ? kQwenQ8BlockSize :
                             format == QwenWeightFormat::fp8_e4m3  ? eff_cfg.fp8_group :
                                                                     0u;
    if (auto s = validate_qwen_native_gemm_shape(1u, 1u, probe_k, format, probe_group); !s.ok()) {
        return s;
    }
    if (luisa::string_view{device.backend_name()} != "cuda") {
        return err(StatusCode::unsupported,
                   "native tensor GEMM is CUDA-only (NativeShaderExt CUDA_NVRTC)",
                   luisa::string{device.backend_name()});
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        return err(StatusCode::unsupported,
                   "the CUDA backend exposes no NativeShaderExt, so NVRTC native shaders "
                   "are unavailable");
    }
    _ext = ext;
    _cfg = eff_cfg;
    _format = format;
    _fp8 = format == QwenWeightFormat::fp8_e4m3;

    // Which realizations this object compiles. `automatic` Q8_0 compiles the
    // MEASURED winner (qwen_native_q8_auto_mode) and nothing else: compiling a
    // second kernel would only add its NVRTC cost to every session that never
    // dispatches it. The other two arms are explicit requests, so an A/B run of
    // any single one stays possible.
    QwenNativeQ8Mode modes[max_variants] = {QwenNativeQ8Mode::automatic,
                                            QwenNativeQ8Mode::automatic};
    uint32_t mode_count = 1u;
    if (format == QwenWeightFormat::q8_0) {
        modes[0] = cfg.q8_mode == QwenNativeQ8Mode::automatic ? qwen_native_q8_auto_mode
                                                              : cfg.q8_mode;
    }

    // ---- SHAPE-SPECIALIZED TABLE MODE (plan P2-4) -------------------------------
    // Active only when ALL of the following hold, so a caller that pinned anything
    // keeps getting exactly what it asked for:
    //  1. LUISA_QWEN_CUDA_GEMM_TILE pins no other tile (an invalid value is ignored,
    //     and then the default tiling below decides),
    //  2. the caller asked for the DEFAULT tiling (a test that requests 64x64x32/4
    //     is asking for that tile, not for a dispatch table),
    //  3. for Q8_0 the resolved realization is the widened BF16 arm: int8_mma and
    //     dp4a have their own fixed schedules and never measured a table.
    const auto table = qwen_native_gemm_tuning_table(format);
    const bool default_tiling = eff_cfg.block_m == 128u && eff_cfg.block_n == 64u &&
                                eff_cfg.block_k == 32u && eff_cfg.warps == 8u;
    const bool table_mode = !tile_override && default_tiling &&
                            (format != QwenWeightFormat::q8_0 ||
                             modes[0] == QwenNativeQ8Mode::bf16_widen) &&
                            table.size() > 1u;
    _table_mode = table_mode;

    luisa::Clock clock;
    clock.tic();
    const auto compile_one = [&](const QwenNativeGemmConfig &tile_cfg, bool residual,
                                 NativeShader &out, luisa::string &error) -> bool {
        // The RESOLVED realization of this variant, not the request: `automatic`
        // compiles two kernels and has no source of its own.
        auto variant_cfg = tile_cfg;
        auto source = qwen_native_gemm_cuda_source(variant_cfg, residual, format);
        if (source.empty()) {
            error = luisa::format("no CUDA source for {} realization {}",
                                  qwen_weight_format_name(format),
                                  qwen_native_q8_mode_name(variant_cfg.q8_mode));
            return false;
        }
        auto entry_name = qwen_native_gemm_entry_name(format, variant_cfg.q8_mode);
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::CUDA_NVRTC;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = entry_name;
        info.block_size = make_uint3(tile_cfg.block(), 1u, 1u);
        info.push_constant_size = qwen_native_gemm_scalar_bytes;
        info.optimize = true;
        // No fast-math: the FP32 accumulator must not be reassociated by the
        // compiler, and the only transcendental-free arithmetic here is exact.
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            error = luisa::string{result.error};
            return false;
        }
        if (result.bindings.size() != qwen_native_gemm_bindings) {
            error = luisa::format(
                "native tensor GEMM reflection reported {} buffer bindings, {} expected",
                result.bindings.size(), qwen_native_gemm_bindings);
            return false;
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            error = "native tensor GEMM load() rejected the compiled module";
            return false;
        }
        if (metadata.bindings.size() != qwen_native_gemm_bindings) {
            error = luisa::format(
                "native tensor GEMM reflected {} bindings after load, {} expected",
                metadata.bindings.size(), qwen_native_gemm_bindings);
            ext->destroy_shader(metadata.handle);
            return false;
        }
        if (any(metadata.block_size != make_uint3(tile_cfg.block(), 1u, 1u))) {
            error = luisa::format("native tensor GEMM reflected block size ({}, {}, {})",
                                  metadata.block_size.x, metadata.block_size.y,
                                  metadata.block_size.z);
            ext->destroy_shader(metadata.handle);
            return false;
        }
        if (static_cast<bool>(out)) { out.reset(); }
        out = NativeShader{*ext, std::move(metadata)};
        return true;
    };

    luisa::string error;
    for (uint32_t i = 0u; i < mode_count; i++) {
        auto &variant = _variants[i];
        variant.mode = modes[i];
        // Table mode compiles one (plain, residual) pair per tuning-table row; every
        // other request compiles exactly ONE tile, exactly as before.
        const auto tile_total = table_mode ? static_cast<uint32_t>(table.size()) : 1u;
        for (uint32_t t = 0u; t < tile_total; t++) {
            auto &tile = variant.tiles[t];
            tile.cfg = table_mode ? table[t].cfg : _cfg;
            // The session's scale group is baked into the source and the resolved
            // realization selects the staged kernel, so both come from this create()
            // and not from the table row.
            tile.cfg.fp8_group = _cfg.fp8_group;
            tile.cfg.q8_mode = modes[i];
            tile.entry_point = luisa::string{qwen_native_gemm_entry_name(format, modes[i])};
            if (!compile_one(tile.cfg, false, tile.plain, error)) {
                _jit_ms = clock.toc();
                reset();
                return err(StatusCode::internal_error,
                           luisa::format("CUDA NVRTC native tensor GEMM compilation failed ({} "
                                         "realization, {}x{}x{}/{} warps)",
                                         qwen_native_q8_mode_name(modes[i]), tile.cfg.block_m,
                                         tile.cfg.block_n, tile.cfg.block_k, tile.cfg.warps),
                           std::move(error));
            }
            if (!compile_one(tile.cfg, true, tile.residual, error)) {
                _jit_ms = clock.toc();
                reset();
                return err(StatusCode::internal_error,
                           luisa::format("CUDA NVRTC native tensor GEMM (residual) compilation "
                                         "failed ({} realization, {}x{}x{}/{} warps)",
                                         qwen_native_q8_mode_name(modes[i]), tile.cfg.block_m,
                                         tile.cfg.block_n, tile.cfg.block_k, tile.cfg.warps),
                           std::move(error));
            }
            auto bindings = tile.plain.bindings();
            if (bindings.size() != qwen_native_gemm_bindings) {
                reset();
                return err(StatusCode::internal_error,
                           "native tensor GEMM binding table is not the expected five buffers");
            }
            for (auto b = 0u; b < qwen_native_gemm_bindings; b++) { tile.bindings[b] = bindings[b]; }
            tile.binding_count = qwen_native_gemm_bindings;
            variant.tile_count = t + 1u;
        }
        _variant_count = i + 1u;
    }

    // ---- FUSED FFN gate+up SwiGLU kernel (plan.md P1-3) --------------------------
    // Compiled in the same create() so the engine has ONE object that can serve both
    // the single-projection and the fused pair dispatch. A failure here is NOT fatal:
    // the fused variant is an optimization of one schedule, so it stays off
    // (has_swiglu() == false) and the engine keeps the 2-GEMM + SwiGLU chain - the
    // measured single-weight accelerator is unaffected.
    const auto swiglu_mode = format == QwenWeightFormat::q8_0 ? _variants[0].mode
                                                              : QwenNativeQ8Mode::automatic;
    const auto jit_before_fused = clock.toc();
    if (qwen_native_gemm_swiglu_supported(format, swiglu_mode)) {
        // SHAPE-SPECIALIZED FUSED TILES (plan P2-4): the shipped 128x64x32/8-warp
        // schedule and the measured 64x64x32/4-warp small-M one. An explicit
        // LUISA_QWEN_SWIGLU_TILE pins exactly one of them instead, which is what an A/B
        // run of the two candidates uses.
        QwenNativeGemmConfig candidates[max_swiglu_tiles];
        candidates[0].block_m = 128u;
        candidates[0].block_n = 64u;
        candidates[0].warps = 8u;
        candidates[1].block_m = 64u;
        candidates[1].block_n = 64u;
        candidates[1].warps = 4u;
        auto candidate_count = max_swiglu_tiles;
        auto overridden = QwenNativeGemmConfig{};
        if (parse_qwen_native_gemm_swiglu_tile(overridden)) {
            candidates[0] = overridden;
            candidate_count = 1u;
        }
        auto swiglu_error = luisa::string{};
        auto swiglu_ok = true;
        for (uint32_t s = 0u; s < candidate_count && swiglu_ok; s++) {
            auto tile_cfg = candidates[s];
            // The scale group baked into the fused source must be the session's (it is
            // the same buffer the single-weight kernel reads).
            tile_cfg.fp8_group = cfg.fp8_group;
            tile_cfg.q8_mode = swiglu_mode;
            if (!validate_qwen_native_gemm_config(tile_cfg).ok()) {
                swiglu_error = luisa::format("the fused {}x{}x{}/{} warps tile is not a legal "
                                             "tiling",
                                             tile_cfg.block_m, tile_cfg.block_n, tile_cfg.block_k,
                                             tile_cfg.warps);
                swiglu_ok = false;
                break;
            }
            auto source = qwen_native_gemm_swiglu_cuda_source(tile_cfg, format);
            if (source.empty()) {
                swiglu_error = "no CUDA source for the fused FFN gate+up SwiGLU realization";
                swiglu_ok = false;
                break;
            }
            NativeShaderCompileInfo info;
            info.language = NativeShaderLanguage::CUDA_NVRTC;
            info.source = luisa::string_view{source};
            info.source_type = NativeShaderSourceType::SourceCode;
            info.entry_point = qwen_native_gemm_swiglu_entry_name(format, swiglu_mode);
            info.block_size = make_uint3(tile_cfg.block(), 1u, 1u);
            info.push_constant_size = qwen_native_gemm_scalar_bytes;
            info.optimize = true;
            // No fast-math: the FP32 accumulator and the FP32 SwiGLU must not be
            // reassociated.
            info.enable_fast_math = false;
            auto result = ext->compile(info);
            if (!result.ok()) {
                swiglu_error = luisa::string{result.error};
                swiglu_ok = false;
                break;
            }
            if (result.bindings.size() != qwen_native_gemm_swiglu_bindings) {
                swiglu_error = luisa::format(
                    "fused SwiGLU GEMM reflection reported {} buffer bindings, {} expected",
                    result.bindings.size(), qwen_native_gemm_swiglu_bindings);
                swiglu_ok = false;
                break;
            }
            auto metadata = ext->load(result);
            if (!metadata.valid()) {
                swiglu_error = "fused SwiGLU GEMM load() rejected the compiled module";
                swiglu_ok = false;
                break;
            }
            if (metadata.bindings.size() != qwen_native_gemm_swiglu_bindings) {
                swiglu_error = luisa::format(
                    "fused SwiGLU GEMM reflected {} bindings after load, {} expected",
                    metadata.bindings.size(), qwen_native_gemm_swiglu_bindings);
                ext->destroy_shader(metadata.handle);
                swiglu_ok = false;
                break;
            }
            if (any(metadata.block_size != make_uint3(tile_cfg.block(), 1u, 1u))) {
                swiglu_error = luisa::format("fused SwiGLU GEMM reflected block size ({}, {}, {})",
                                             metadata.block_size.x, metadata.block_size.y,
                                             metadata.block_size.z);
                ext->destroy_shader(metadata.handle);
                swiglu_ok = false;
                break;
            }
            _swiglu[s] = NativeShader{*ext, std::move(metadata)};
            _swiglu_cfgs[s] = tile_cfg;
            _swiglu_count = s + 1u;
        }
        if (!swiglu_ok) {
            // A partial pair is not a half-working fused arm: drop the whole arm so
            // has_swiglu() and swiglu_tile_count() can never disagree with what is
            // dispatchable.
            for (auto s = 0u; s < _swiglu_count; s++) { _swiglu[s].reset(); }
            _swiglu_count = 0u;
            for (auto &slot : _swiglu_cfgs) { slot = QwenNativeGemmConfig{}; }
            LUISA_WARNING("qwen native tensor GEMM: fused FFN gate+up SwiGLU kernel off ({}); "
                          "the engine keeps the 2-GEMM + SwiGLU chain",
                          swiglu_error);
        }
    }
    _swiglu_jit_ms = clock.toc() - jit_before_fused;
    _jit_ms = clock.toc();

    LUISA_INFO("qwen native tensor GEMM: {} {} tile(s) {}x{}x{} ({} warps) default, {} "
               "realization(s) [{}], entry '{}', fused SwiGLU {}, cold JIT {:.1f} ms",
               qwen_weight_format_name(format), tile_count(), _cfg.block_m, _cfg.block_n,
               _cfg.block_k, _cfg.warps, _variant_count, qwen_native_q8_mode_name(_variants[0].mode),
               _variants[0].tiles[0].entry_point,
               has_swiglu() ?
                   luisa::format("{}x{}x{}/{} warps x {} tile(s)", _swiglu_cfgs[0].block_m,
                                 _swiglu_cfgs[0].block_n, _swiglu_cfgs[0].block_k,
                                 _swiglu_cfgs[0].warps, _swiglu_count) :
                   luisa::string{"off"},
               _jit_ms);
    return Status::success();
}

void QwenNativeGemm::reset() noexcept {
    // Destroy the shader instances before the device: `NativeShader::reset()`
    // calls back into the extension that created them.
    for (auto s = 0u; s < _swiglu_count; s++) { _swiglu[s].reset(); }
    _swiglu_count = 0u;
    for (auto &slot : _swiglu_cfgs) { slot = QwenNativeGemmConfig{}; }
    for (auto &variant : _variants) {
        for (auto &tile : variant.tiles) {
            tile.residual.reset();
            tile.plain.reset();
            tile.binding_count = 0u;
            tile.entry_point.clear();
        }
        variant.tile_count = 0u;
    }
    _variant_count = 0u;
    _table_mode = false;
    _ext = nullptr;
}

const QwenNativeGemmConfig &QwenNativeGemm::tile_config(uint32_t idx) const noexcept {
    const auto count = tile_count();
    return idx < count ? _variants[0].tiles[idx].cfg : _cfg;
}

const QwenNativeGemmConfig &QwenNativeGemm::tile_config_for(uint64_t m, uint64_t n,
                                                            uint64_t k) const noexcept {
    const auto count = tile_count();
    if (count <= 1u) { return _cfg; }
    const auto idx = qwen_native_gemm_tile_index_for(_format, m, n, k);
    return idx < count ? _variants[0].tiles[idx].cfg : _variants[0].tiles[0].cfg;
}

const QwenNativeGemmConfig &QwenNativeGemm::swiglu_config_for(uint64_t m) const noexcept {
    if (_swiglu_count <= 1u) { return _swiglu_cfgs[0]; }
    const auto idx = qwen_native_gemm_swiglu_tile_index_for(_format, m);
    return idx < _swiglu_count ? _swiglu_cfgs[idx] : _swiglu_cfgs[0];
}

luisa::string_view QwenNativeGemm::entry_point(QwenNativeQ8Mode mode) const noexcept {
    for (uint32_t i = 0u; i < _variant_count; i++) {
        if (_variants[i].mode == mode) {
            return luisa::string_view{_variants[i].tiles[0].entry_point};
        }
    }
    return luisa::string_view{};
}

QwenNativeQ8Mode QwenNativeGemm::q8_mode_for_rows(uint64_t rows) const noexcept {
    // The object compiles exactly ONE realization (auto resolves to the measured
    // winner, an explicit request to itself), so the answer never depends on the
    // row count. `rows` stays in the signature because a future multi-variant
    // session would need it, and because it documents at the call site that the
    // caller asked.
    (void)rows;
    return _variant_count == 0u ? QwenNativeQ8Mode::automatic : _variants[0].mode;
}


luisa::unique_ptr<compute::Command> QwenNativeGemm::build_dispatch(
    bool residual_epilogue,
    const compute::BufferView<float> &x,
    const compute::BufferView<uint32_t> &w,
    const compute::BufferView<float> &scales,
    const compute::BufferView<float> &residual,
    const compute::BufferView<float> &y,
    uint32_t m, uint32_t n, uint32_t k,
    luisa::string *error) const noexcept {
    const auto fail = [error](luisa::string message) -> luisa::unique_ptr<compute::Command> {
        if (error != nullptr) { *error = std::move(message); }
        return nullptr;
    };
    if (!valid()) { return fail("native tensor GEMM is not compiled"); }
    const auto mode = q8_mode_for_rows(m);
    const Variant *variant = nullptr;
    for (uint32_t i = 0u; i < _variant_count; i++) {
        if (_variants[i].mode == mode) { variant = &_variants[i]; }
    }
    if (variant == nullptr) {
        return fail(luisa::format("native tensor GEMM has no compiled {} realization",
                                  qwen_native_q8_mode_name(mode)));
    }
    // SHAPE-SPECIALIZED TILE (plan P2-4): in table mode the (m, n, k) shape selects
    // the row, and that row's tiling, shaders and plan are the ones used. A single-tile
    // object always takes slot 0, i.e. exactly the pre-P2-4 behaviour.
    const auto tile_idx = variant->tile_count > 1u ?
                              std::min(qwen_native_gemm_tile_index_for(_format, m, n, k),
                                       variant->tile_count - 1u) :
                              0u;
    const auto &tile = variant->tiles[tile_idx];
    const auto *shader = residual_epilogue ? &tile.residual : &tile.plain;
    if (!static_cast<bool>(*shader)) { return fail("native tensor GEMM variant is not compiled"); }
    auto planned = plan_qwen_native_gemm_dispatch(m, n, k, tile.cfg, mode);
    if (!planned.ok()) {
        return fail(luisa::format("{}: {}", planned.status.message, planned.status.detail));
    }
    const auto &plan = *planned.value;
    if (plan.empty()) { return fail("native tensor GEMM has an empty dispatch"); }
    auto launcher = shader->launcher();
    launcher
        .add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w, Usage::READ)
        .add_buffer_by_index(2u, scales, Usage::READ)
        .add_buffer_by_index(3u, residual, Usage::READ)
        .add_buffer_by_index(4u, y, Usage::READ_WRITE)
        .add_uniform(m)
        .add_uniform(n)
        .add_uniform(k);
    // The native dispatch takes a THREAD count; the block size (and therefore
    // grid.x) comes from the launcher. grid.y stays the N tile count.
    return std::move(launcher).build(make_uint3(plan.threads_x, plan.blocks_y, 1u));
}

luisa::unique_ptr<compute::Command> QwenNativeGemm::build_swiglu_dispatch(
    const compute::BufferView<float> &x,
    const compute::BufferView<uint32_t> &w_gate,
    const compute::BufferView<float> &s_gate,
    const compute::BufferView<uint32_t> &w_up,
    const compute::BufferView<float> &s_up,
    const compute::BufferView<float> &y,
    uint32_t m, uint32_t n, uint32_t k,
    luisa::string *error) const noexcept {
    const auto fail = [error](luisa::string message) -> luisa::unique_ptr<compute::Command> {
        if (error != nullptr) { *error = std::move(message); }
        return nullptr;
    };
    if (!valid()) { return fail("native tensor GEMM is not compiled"); }
    if (!has_swiglu()) {
        return fail(luisa::format("the fused FFN gate+up SwiGLU kernel is not compiled for {} "
                                  "realization {}",
                                  qwen_weight_format_name(_format),
                                  qwen_native_q8_mode_name(_variant_count == 0u ?
                                                               QwenNativeQ8Mode::automatic :
                                                               _variants[0].mode)));
    }
    // The fused tiling is its own (measured) block tile, so its own plan: the same
    // 2D rule (grid.x tiles M, grid.y tiles N) with the fused block size. In table
    // mode (plan P2-4) the row count selects ONE of the two measured fused tiles.
    const auto slot = _swiglu_count > 1u ?
                          std::min(qwen_native_gemm_swiglu_tile_index_for(_format, m),
                                   _swiglu_count - 1u) :
                          0u;
    const auto &tile_cfg = _swiglu_cfgs[slot];
    const auto planned = plan_qwen_native_gemm_dispatch(m, n, k, tile_cfg,
                                                        QwenNativeQ8Mode::automatic);
    if (!planned.ok()) {
        return fail(luisa::format("{}: {}", planned.status.message, planned.status.detail));
    }
    if (planned.value->empty()) { return fail("fused SwiGLU GEMM has an empty dispatch"); }
    auto launcher = _swiglu[slot].launcher();
    launcher
        .add_buffer_by_index(0u, x, Usage::READ)
        .add_buffer_by_index(1u, w_gate, Usage::READ)
        .add_buffer_by_index(2u, s_gate, Usage::READ)
        .add_buffer_by_index(3u, w_up, Usage::READ)
        .add_buffer_by_index(4u, s_up, Usage::READ)
        .add_buffer_by_index(5u, y, Usage::READ_WRITE)
        .add_uniform(m)
        .add_uniform(n)
        .add_uniform(k);
    return std::move(launcher).build(
        make_uint3(planned.value->threads_x, planned.value->blocks_y, 1u));
}

}// namespace luisa::inference::dsl