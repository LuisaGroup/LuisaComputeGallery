// Qwen3.5-4B VULKAN cooperative-matrix PREFILL GEMM (plan P0-2 step 3) --
// implementation. See vk_coopmat_gemm.h for the contract and
// vk_coopmat_gemm_kernel.h for the device code.
//
// There is no DSL, no AST and no XIR pass here: the device code is a GLSL
// translation unit that glslang compiles at run time (through the Vulkan backend's
// NativeShaderExt) and the launcher binds five buffers plus three scalars by
// reflection index. That is also why this file only ever reports failures: every
// step (extension lookup, capability, glslang, reflection, module load) is a hard
// gate that leaves the object invalid rather than producing a half-working
// accelerator.
#include "inference/common/kernels/vk_coopmat_gemm.h"

#include <algorithm>
#include <cstdlib>

#include <luisa/backends/ext/vk_extension_ext.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "inference/common/kernels/vk_coopmat_gemm_kernel.h"

namespace luisa::inference::dsl {

namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

// Parameters of the device kernel: five buffer bindings followed by three scalar
// push-constant words (M, N, K).
constexpr uint32_t qwen_vk_coopmat_bindings = 5u;
constexpr uint32_t qwen_vk_coopmat_scalar_bytes = 3u * sizeof(uint32_t);
// The fused FFN gate+up SwiGLU kernel binds six buffers (x, w_gate, s_gate, w_up,
// s_up, y) and the same three push-constant words.
constexpr uint32_t qwen_vk_coopmat_swiglu_bindings = 6u;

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

// QV_KIND code of a realization inside vk_coopmat_gemm_kernel.h: 0 bf16, 1 fp8
// e4m3, 2 q8_0 (widened). Spelled out ONCE so no call site can index the template
// by an enum value that happens to be close.
[[nodiscard]] constexpr uint32_t kind_code(QwenWeightFormat format) noexcept {
    switch (format) {
        case QwenWeightFormat::bf16: return 0u;
        case QwenWeightFormat::fp8_e4m3: return 1u;
        case QwenWeightFormat::q8_0: return 2u;
        default: return 0xFFu;// no realization
    }
}

[[nodiscard]] bool parse_vk_tile_override(const char *env_name, uint32_t &bm, uint32_t &bn,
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
    if (v1 == 0ul || v2 == 0ul || v3 == 0ul || v1 > 256ul || v2 > 256ul || v3 > 8ul) {
        return false;
    }
    bm = static_cast<uint32_t>(v1);
    bn = static_cast<uint32_t>(v2);
    warps = static_cast<uint32_t>(v3);
    return true;
}

// ---------------------------------------------------------------------------
// Shape-specialized dispatch tables (plan P2-4)
// ---------------------------------------------------------------------------
// One row per MEASURED shape bucket, row 0 being the default/fallback tile. The 64x64
// default is the occupancy winner (24 KiB of shared memory, two workgroups per SM); the
// 32x64 row trades weight reuse for twice the workgroups at a small M, and the 64x128
// row halves the weight passes of a wide M at one workgroup per SM.
constexpr QwenVkGemmTileEntry qwen_vk_gemm_bf16_tiles[] = {
    {"default_64x64", {64u, 64u, 32u, 4u}},
    {"small_32x64", {32u, 64u, 32u, 2u}},
    {"wide_64x128", {64u, 128u, 32u, 8u}},
};
constexpr QwenVkGemmTileEntry qwen_vk_gemm_scaled_tiles[] = {
    {"default_64x64", {64u, 64u, 32u, 4u}},
};

}// namespace

bool qwen_vk_coopmat_gemm_supported_format(QwenWeightFormat format) noexcept {
    return format == QwenWeightFormat::bf16 || format == QwenWeightFormat::fp8_e4m3 ||
           format == QwenWeightFormat::q8_0;
}

luisa::span<const QwenVkGemmTileEntry> qwen_vk_gemm_tuning_table(QwenWeightFormat format) noexcept {
    switch (format) {
        case QwenWeightFormat::bf16:
            return luisa::span<const QwenVkGemmTileEntry>{qwen_vk_gemm_bf16_tiles, 3u};
        case QwenWeightFormat::fp8_e4m3:
        case QwenWeightFormat::q8_0:
            // The widened 8-bit realizations only ever measured the default geometry as
            // the winner, so their table is the single default row: it is still a table
            // (a future row needs no code change), it just has nothing to specialize.
            return luisa::span<const QwenVkGemmTileEntry>{qwen_vk_gemm_scaled_tiles, 1u};
        default: break;
    }
    return {};// no realization, so no table
}

uint32_t qwen_vk_gemm_bucket_override(QwenWeightFormat format) noexcept {
    const auto table = qwen_vk_gemm_tuning_table(format);
    auto value = std::getenv(qwen_vk_gemm_bucket_env);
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

uint32_t qwen_vk_gemm_tile_index_for(QwenWeightFormat format, uint64_t m, uint64_t n,
                                     uint64_t k) noexcept {
    // The measured table is keyed on (M, N): K only scales the weight traffic, which is
    // the same multiple of the row tile for every row.
    (void)k;
    const auto table = qwen_vk_gemm_tuning_table(format);
    if (table.empty()) { return 0u; }
    if (auto pinned = qwen_vk_gemm_bucket_override(format); pinned < table.size()) {
        return pinned;
    }
    const auto row = [&](uint32_t idx) { return idx < table.size() ? idx : 0u; };
    if (format == QwenWeightFormat::bf16) {
        // A narrow M at a wide N: twice the workgroups of the default tile.
        if (m <= 32u && n >= 4096u) { return row(1u); }
        // A mid M at a wide N: half the weight passes at one workgroup per SM.
        if (m > 64u && m <= 128u && n >= 4096u) { return row(2u); }
        return row(0u);
    }
    return 0u;
}

Status validate_qwen_vk_coopmat_config(const QwenVkCoopmatConfig &cfg) noexcept {
    if (cfg.block_k != 32u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM requires a 32-element k step",
                   luisa::format("block_k = {}", cfg.block_k));
    }
    if (cfg.block_m == 0u || cfg.block_m % 32u != 0u ||
        cfg.block_n == 0u || cfg.block_n % 32u != 0u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM block tile must be a multiple of the 32x32 warp tile",
                   luisa::format("block_m = {}, block_n = {}", cfg.block_m, cfg.block_n));
    }
    const auto m_warps = cfg.block_m / 32u;
    const auto n_warps = cfg.block_n / 32u;
    if (cfg.warps == 0u || cfg.warps > 8u || cfg.warps != m_warps * n_warps) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM warp grid must tile the block exactly (<= 8 warps)",
                   luisa::format("block_m = {}, block_n = {}, warps = {}",
                                 cfg.block_m, cfg.block_n, cfg.warps));
    }
    const auto threads = static_cast<uint64_t>(cfg.block());
    if ((static_cast<uint64_t>(cfg.block_m) * cfg.block_k) % (4ull * threads) != 0u ||
        (static_cast<uint64_t>(cfg.block_n) * (cfg.block_k / 4u)) % threads != 0u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM staging must divide evenly across workgroup threads",
                   luisa::format("block_m = {}, block_n = {}, block_k = {}, warps = {}",
                                 cfg.block_m, cfg.block_n, cfg.block_k, cfg.warps));
    }
    const uint64_t stride = static_cast<uint64_t>(cfg.block_k) + 8ull;
    const uint64_t smem =
        2ull * (static_cast<uint64_t>(cfg.block_m) + cfg.block_n) * stride * 2ull +
        static_cast<uint64_t>(cfg.warps) * 16ull * 16ull * 4ull;
    if (smem > 48ull * 1024ull) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM shared tile exceeds the 48 KiB workgroup budget",
                   luisa::format("{} B > 49152 B", smem));
    }
    return Status::success();
}

Status validate_qwen_vk_coopmat_shape(uint64_t m, uint64_t n, uint64_t k,
                                      QwenWeightFormat format, uint32_t fp8_group) noexcept {
    if (!qwen_vk_coopmat_gemm_supported_format(format)) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM has no realization for this weight format",
                   luisa::string{qwen_weight_format_name(format)});
    }
    if (k == 0u || (k & 7u) != 0u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM needs K % 8 == 0 (bf16 word / float4 staging)",
                   luisa::format("k = {}", k));
    }
    if (format == QwenWeightFormat::fp8_e4m3) {
        if (fp8_group == 0u || (fp8_group & 3u) != 0u) {
            return err(StatusCode::unsupported,
                       "VK cooperative-matrix FP8 GEMM needs a scale group that is a nonzero "
                       "multiple of 4",
                       luisa::format("group = {}", fp8_group));
        }
        if (k % fp8_group != 0u) {
            return err(StatusCode::unsupported,
                       "VK cooperative-matrix FP8 GEMM needs group | K",
                       luisa::format("k = {}, group = {}", k, fp8_group));
        }
    }
    if (format == QwenWeightFormat::q8_0) {
        if (auto s = validate_qwen_q8_0_geometry(k, fp8_group); !s.ok()) { return s; }
    }
    if (n == 0u) {
        return err(StatusCode::invalid_argument, "VK cooperative-matrix GEMM needs n > 0");
    }
    if (m == 0u) { return Status::success(); }
    if (m > 0xFFFFFFFFull || n > 0xFFFFFFFFull || k > 0xFFFFFFFFull) {
        return err(StatusCode::invalid_argument,
                   "VK cooperative-matrix GEMM geometry exceeds the 32-bit kernel ABI");
    }
    return Status::success();
}

Result<QwenVkCoopmatPlan> plan_qwen_vk_coopmat_dispatch(
    uint64_t m, uint64_t n, uint64_t k, const QwenVkCoopmatConfig &cfg) noexcept {
    if (auto s = validate_qwen_vk_coopmat_config(cfg); !s.ok()) {
        return Result<QwenVkCoopmatPlan>::failure(std::move(s));
    }
    QwenVkCoopmatPlan plan;
    plan.block = cfg.block();
    if (m == 0u || n == 0u || k == 0u) { return Result<QwenVkCoopmatPlan>::success(plan); }
    const auto blocks_x = (n + cfg.block_n - 1u) / cfg.block_n;
    const auto blocks_y = (m + cfg.block_m - 1u) / cfg.block_m;
    if (blocks_x == 0u || blocks_y == 0u ||
        blocks_x > kQwenMaxGroupsPerDim || blocks_y > kQwenMaxGroupsPerDim) {
        return Result<QwenVkCoopmatPlan>::failure(err(
            StatusCode::unsupported,
            "VK cooperative-matrix GEMM grid exceeds the portable per-dimension envelope",
            luisa::format("{},{} blocks", blocks_x, blocks_y)));
    }
    const auto threads_x = static_cast<uint64_t>(blocks_x) * plan.block;
    if (threads_x > 0x7FFFFFFFull) {
        return Result<QwenVkCoopmatPlan>::failure(err(
            StatusCode::invalid_argument,
            "VK cooperative-matrix GEMM dispatch exceeds uint31 threads"));
    }
    plan.blocks_x = static_cast<uint32_t>(blocks_x);
    plan.blocks_y = static_cast<uint32_t>(blocks_y);
    plan.threads_x = static_cast<uint32_t>(threads_x);
    plan.blocks = blocks_x * blocks_y;
    return Result<QwenVkCoopmatPlan>::success(plan);
}

luisa::string qwen_vk_coopmat_gemm_glsl_source(const QwenVkCoopmatConfig &cfg, bool residual,
                                               QwenWeightFormat format) {
    const auto kind = kind_code(format);
    if (kind == 0xFFu) { return {}; }
    auto source = luisa::string{qwen_vk_coopmat_gemm_glsl_template};
    substitute(source, "@BM@", cfg.block_m);
    substitute(source, "@BN@", cfg.block_n);
    substitute(source, "@BK@", cfg.block_k);
    substitute(source, "@WARPS@", cfg.warps);
    substitute(source, "@RESIDUAL@", residual ? 1u : 0u);
    substitute(source, "@KIND@", kind);
    // The scale group baked into the source is the format's own: Q8_0 is fixed at
    // the GGUF block size, FP8 uses the configured group, BF16 has none.
    substitute(source, "@GROUP@", format == QwenWeightFormat::q8_0 ? kQwenQ8BlockSize :
                                  format == QwenWeightFormat::fp8_e4m3 ? cfg.fp8_group :
                                                                         64u);
return source;
  }

// ---------------------------------------------------------------------------
// FUSED FFN gate+up prefill GEMM with the SwiGLU epilogue (plan.md P1-3)
// ---------------------------------------------------------------------------
bool qwen_vk_coopmat_gemm_swiglu_supported(QwenWeightFormat format) noexcept {
    // Every realization of this kernel stages BF16 mma operands, so all three have a
    // fused variant (BF16 copies, FP8/Q8_0 widen).
    return qwen_vk_coopmat_gemm_supported_format(format);
}

uint32_t qwen_vk_coopmat_gemm_swiglu_shared_bytes(const QwenVkCoopmatConfig &cfg) noexcept {
    // Mirrors the arrays of qwen_vk_coopmat_gemm_swiglu_glsl_template: three
    // double-buffered bf16 staging tiles of BM/BN rows x (BK + 8) elements, plus the
    // two FP32 per-warp epilogue tiles of 16 x 16 floats.
    const uint64_t stride = static_cast<uint64_t>(cfg.block_k) + 8ull;
    const uint64_t staging = 2ull * (static_cast<uint64_t>(cfg.block_m) +
                                    2ull * static_cast<uint64_t>(cfg.block_n)) *
                             stride * 2ull;
    const uint64_t epilogue = 2ull * static_cast<uint64_t>(cfg.warps) * 16ull * 16ull * 4ull;
    const uint64_t total = staging + epilogue;
    return total > 0xFFFFFFFFull ? 0u : static_cast<uint32_t>(total);
}

luisa::string qwen_vk_coopmat_gemm_swiglu_glsl_source(const QwenVkCoopmatConfig &cfg,
                                                      QwenWeightFormat format) {
    const auto kind = kind_code(format);
    if (kind == 0xFFu) { return {}; }
    auto source = luisa::string{qwen_vk_coopmat_gemm_swiglu_glsl_template};
    substitute(source, "@BM@", cfg.block_m);
    substitute(source, "@BN@", cfg.block_n);
    substitute(source, "@BK@", cfg.block_k);
    substitute(source, "@WARPS@", cfg.warps);
    substitute(source, "@KIND@", kind);
    // Same rule as the single-weight source: Q8_0 is fixed at the GGUF block size,
    // FP8 uses the configured group, BF16 has none.
    substitute(source, "@GROUP@", format == QwenWeightFormat::q8_0 ? kQwenQ8BlockSize :
                                  format == QwenWeightFormat::fp8_e4m3 ? cfg.fp8_group :
                                                                         64u);
    return source;
}

Status QwenVkCoopmatGemm::create(compute::Device &device, QwenWeightFormat format,
                                 const QwenVkCoopmatConfig &cfg) noexcept {
    reset();
    if (!qwen_vk_coopmat_gemm_supported_format(format)) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM has no realization for this weight format",
                   luisa::string{qwen_weight_format_name(format)});
    }
    auto eff_cfg = cfg;
    bool tile_override = false;
    {
        uint32_t obm = 0u, obn = 0u, ow = 0u;
        if (parse_vk_tile_override(qwen_vk_gemm_tile_env, obm, obn, ow)) {
            auto candidate = eff_cfg;
            candidate.block_m = obm;
            candidate.block_n = obn;
            candidate.warps = ow;
            if (validate_qwen_vk_coopmat_config(candidate).ok()) {
                eff_cfg = candidate;
                tile_override = true;
            }
        }
    }
    if (auto s = validate_qwen_vk_coopmat_config(eff_cfg); !s.ok()) { return s; }
    // The FP8 probe must satisfy the same group | K rule the source bakes in
    // (group = 64 for the model), so it is one whole group rather than the minimal
    // K % 8 geometry: a K of 8 with group 64 is exactly the shape create() itself
    // refuses, and probing with it would disable the FP8 realization forever.
    const auto probe_k = format == QwenWeightFormat::q8_0 ? 32ull :
                         format == QwenWeightFormat::fp8_e4m3  ? static_cast<uint64_t>(cfg.fp8_group) :
                                                                 8ull;
    const auto probe_group = format == QwenWeightFormat::q8_0 ? kQwenQ8BlockSize :
                             format == QwenWeightFormat::fp8_e4m3  ? cfg.fp8_group :
                                                                     0u;
    if (auto s = validate_qwen_vk_coopmat_shape(1u, 1u, probe_k, format, probe_group); !s.ok()) {
        return s;
    }
    // Vulkan gate: `VulkanExtensionStatusExt` is the Vulkan backend's own capability
    // surface and exists on no other backend, so its presence IS the "this device is
    // Vulkan" answer. Deliberately NOT `backend_name() == "vk"`: a device wrapped by
    // the validation layer reports an empty backend name and forwards extension
    // lookups, so a name comparison would silently disable this path exactly in the
    // runs that are supposed to validate it.
    auto *vk_status = device.extension<compute::VulkanExtensionStatusExt>();
    if (vk_status == nullptr) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix GEMM is Vulkan-only (needs the Vulkan backend's "
                   "VulkanExtensionStatusExt and NativeShaderExt GLSL)",
                   luisa::string{device.backend_name()});
    }
    const auto cooperative = vk_status->cooperative_status();
    if (!cooperative.matrix_enabled || cooperative.matrix_config_count == 0u) {
        return err(StatusCode::unsupported,
                   "no cooperative-matrix configuration is enabled on this device",
                   luisa::format("extension '{}', {} configurations",
                                 cooperative.matrix_extension, cooperative.matrix_config_count));
    }
    if (!cooperative.matrix_bf16_supported || !cooperative.bfloat16_coopmat_enabled ||
        cooperative.matrix_bf16_m != 16u || cooperative.matrix_bf16_n != 16u ||
        cooperative.matrix_bf16_k != 16u) {
        return err(StatusCode::unsupported,
                   "the device has no 16x16x16 BF16 cooperative-matrix configuration "
                   "(every realization widens to bf16)",
                   luisa::format("bf16 supported {}, bf16 coopmat enabled {}, shape {}x{}x{}",
                                 cooperative.matrix_bf16_supported,
                                 cooperative.bfloat16_coopmat_enabled,
                                 cooperative.matrix_bf16_m, cooperative.matrix_bf16_n,
                                 cooperative.matrix_bf16_k));
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        return err(StatusCode::unsupported,
                   "the Vulkan backend exposes no NativeShaderExt, so GLSL native "
                   "shaders are unavailable");
    }
    _ext = ext;
    _cfg = eff_cfg;
    _format = format;
    _fp8 = format == QwenWeightFormat::fp8_e4m3;
    _q8 = format == QwenWeightFormat::q8_0;
    _entry_point = luisa::string{"main"};

    // ---- SHAPE-SPECIALIZED TABLE MODE (plan P2-4) -------------------------------
    // Active when the caller asked for the DEFAULT tiling (64x64x32, 4 warps) and
    // LUISA_QWEN_VK_GEMM_TILE pins no other tile. A custom tile in a test (or a pinned
    // override) compiles exactly that one tile, as before.
    const auto table = qwen_vk_gemm_tuning_table(format);
    const bool default_tiling = eff_cfg.block_m == 64u && eff_cfg.block_n == 64u &&
                                eff_cfg.block_k == 32u && eff_cfg.warps == 4u;
    const bool table_mode = !tile_override && default_tiling && table.size() > 1u;
    _table_mode = table_mode;

    luisa::Clock clock;
    clock.tic();
    const auto compile_one = [&](const QwenVkCoopmatConfig &tile_cfg, bool residual,
                                 NativeShader &out, luisa::string &error) -> bool {
        auto source = qwen_vk_coopmat_gemm_glsl_source(tile_cfg, residual, format);
        if (source.empty()) {
            error = luisa::format("no GLSL source for {}", qwen_weight_format_name(format));
            return false;
        }
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::GLSL;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = luisa::string_view{"main"};
        info.block_size = make_uint3(tile_cfg.block(), 1u, 1u);
        info.push_constant_size = qwen_vk_coopmat_scalar_bytes;
        info.optimize = true;
        // No fast-math: the FP32 accumulator must not be reassociated and the only
        // arithmetic here is exact (integer sign extension, bf16 rounding, FMA-free
        // epilogue).
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            error = luisa::string{result.error};
            return false;
        }
        if (result.bindings.size() != qwen_vk_coopmat_bindings) {
            error = luisa::format(
                "VK cooperative-matrix GEMM reflection reported {} buffer bindings, {} expected",
                result.bindings.size(), qwen_vk_coopmat_bindings);
            return false;
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            error = "VK cooperative-matrix GEMM load() rejected the compiled module";
            return false;
        }
        if (metadata.bindings.size() != qwen_vk_coopmat_bindings) {
            error = luisa::format(
                "VK cooperative-matrix GEMM reflected {} bindings after load, {} expected",
                metadata.bindings.size(), qwen_vk_coopmat_bindings);
            ext->destroy_shader(metadata.handle);
            return false;
        }
        if (any(metadata.block_size != make_uint3(tile_cfg.block(), 1u, 1u))) {
            error = luisa::format("VK cooperative-matrix GEMM reflected block size ({}, {}, {})",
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
    // Table mode compiles one (plain, residual) pair per tuning-table row; every other
    // request compiles exactly ONE tile, exactly as before.
    const auto tile_total = table_mode ? static_cast<uint32_t>(table.size()) : 1u;
    for (uint32_t t = 0u; t < tile_total; t++) {
        auto &tile = _tiles[t];
        tile.cfg = table_mode ? table[t].cfg : _cfg;
        // The session's scale group is baked into the source, so it comes from this
        // create() and not from the table row.
        tile.cfg.fp8_group = _cfg.fp8_group;
        if (!compile_one(tile.cfg, false, tile.plain, error)) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error,
                       luisa::format("Vulkan GLSL cooperative-matrix GEMM compilation failed "
                                     "({}x{}x{}/{} warps)",
                                     tile.cfg.block_m, tile.cfg.block_n, tile.cfg.block_k,
                                     tile.cfg.warps),
                       std::move(error));
        }
        if (!compile_one(tile.cfg, true, tile.residual, error)) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error,
                       luisa::format("Vulkan GLSL cooperative-matrix GEMM (residual) compilation "
                                     "failed ({}x{}x{}/{} warps)",
                                     tile.cfg.block_m, tile.cfg.block_n, tile.cfg.block_k,
                                     tile.cfg.warps),
                       std::move(error));
        }
        _tile_count = t + 1u;
    }
    auto bindings = _tiles[0].plain.bindings();
    if (bindings.size() != qwen_vk_coopmat_bindings) {
        reset();
        return err(StatusCode::internal_error,
                   "VK cooperative-matrix GEMM binding table is not the expected five buffers");
    }
    for (auto b = 0u; b < qwen_vk_coopmat_bindings; b++) { _bindings[b] = bindings[b]; }
    _binding_count = qwen_vk_coopmat_bindings;

    // ---- FUSED FFN gate+up SwiGLU kernel (plan.md P1-3) --------------------------
    // Compiled in the same create() so the engine has ONE object that serves both the
    // single-projection dispatch and the fused pair. A failure here is NOT fatal: the
    // fused kernel is an optimization of one schedule, so it stays off
    // (has_swiglu() == false) and the engine keeps the 2-GEMM + SwiGLU chain.
    if (qwen_vk_coopmat_gemm_swiglu_supported(format) &&
        qwen_vk_coopmat_gemm_swiglu_shared_bytes(_cfg) <= 48ull * 1024ull) {
        auto swiglu_error = luisa::string{};
        auto source = qwen_vk_coopmat_gemm_swiglu_glsl_source(_cfg, format);
        if (source.empty()) {
            swiglu_error = "no GLSL source for the fused FFN gate+up SwiGLU realization";
        } else {
            NativeShaderCompileInfo info;
            info.language = NativeShaderLanguage::GLSL;
            info.source = luisa::string_view{source};
            info.source_type = NativeShaderSourceType::SourceCode;
            info.entry_point = luisa::string_view{"main"};
            info.block_size = make_uint3(_cfg.block(), 1u, 1u);
            info.push_constant_size = qwen_vk_coopmat_scalar_bytes;
            info.optimize = true;
            // No fast-math: the FP32 accumulators and the FP32 SwiGLU must not be
            // reassociated.
            info.enable_fast_math = false;
            auto result = ext->compile(info);
            if (!result.ok()) {
                swiglu_error = luisa::string{result.error};
            } else if (result.bindings.size() != qwen_vk_coopmat_swiglu_bindings) {
                swiglu_error = luisa::format(
                    "fused SwiGLU GEMM reflection reported {} buffer bindings, {} expected",
                    result.bindings.size(), qwen_vk_coopmat_swiglu_bindings);
            } else {
                auto metadata = ext->load(result);
                if (!metadata.valid()) {
                    swiglu_error = "fused SwiGLU GEMM load() rejected the compiled module";
                } else if (metadata.bindings.size() != qwen_vk_coopmat_swiglu_bindings) {
                    swiglu_error = luisa::format(
                        "fused SwiGLU GEMM reflected {} bindings after load, {} expected",
                        metadata.bindings.size(), qwen_vk_coopmat_swiglu_bindings);
                    ext->destroy_shader(metadata.handle);
                } else if (any(metadata.block_size != make_uint3(_cfg.block(), 1u, 1u))) {
                    swiglu_error = luisa::format(
                        "fused SwiGLU GEMM reflected block size ({}, {}, {})",
                        metadata.block_size.x, metadata.block_size.y, metadata.block_size.z);
                    ext->destroy_shader(metadata.handle);
                } else {
                    _swiglu = NativeShader{*ext, std::move(metadata)};
                }
            }
        }
        _swiglu_jit_ms = clock.toc() - _jit_ms;
        if (!static_cast<bool>(_swiglu)) {
            LUISA_WARNING("qwen vk cooperative-matrix GEMM: fused FFN gate+up SwiGLU kernel "
                          "off ({}); the engine keeps the 2-GEMM + SwiGLU chain",
                          swiglu_error);
        }
    }
    _jit_ms = clock.toc();

    LUISA_INFO("qwen vk cooperative-matrix GEMM: {} {} tile(s) {}x{}x{} ({} warps) default, "
               "entry '{}', fused SwiGLU {}, cold JIT {:.1f} ms",
               qwen_weight_format_name(format), tile_count(), _cfg.block_m, _cfg.block_n,
               _cfg.block_k, _cfg.warps, _entry_point,
               static_cast<bool>(_swiglu) ?
                   luisa::format("on ({}x{}x{}/{} warps, {} B shared)", _cfg.block_m, _cfg.block_n,
                                 _cfg.block_k, _cfg.warps,
                                 qwen_vk_coopmat_gemm_swiglu_shared_bytes(_cfg)) :
                   luisa::string{"off"},
               _jit_ms);
    return Status::success();
}

void QwenVkCoopmatGemm::reset() noexcept {
    // Destroy the shader instances before the device: `NativeShader::reset()`
    // calls back into the extension that created them.
    _swiglu.reset();
    for (auto &tile : _tiles) {
        tile.residual.reset();
        tile.plain.reset();
        tile.cfg = QwenVkCoopmatConfig{};
    }
    _tile_count = 0u;
    _table_mode = false;
    _binding_count = 0u;
    _entry_point.clear();
    _ext = nullptr;
}

const QwenVkCoopmatConfig &QwenVkCoopmatGemm::tile_config_for(uint64_t m, uint64_t n,
                                                              uint64_t k) const noexcept {
    if (_tile_count <= 1u) { return _cfg; }
    const auto idx = qwen_vk_gemm_tile_index_for(_format, m, n, k);
    return idx < _tile_count ? _tiles[idx].cfg : _tiles[0].cfg;
}

luisa::unique_ptr<compute::Command> QwenVkCoopmatGemm::build_dispatch(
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
    if (!valid()) { return fail("VK cooperative-matrix GEMM is not compiled"); }
    // SHAPE-SPECIALIZED TILE (plan P2-4): in table mode the (m, n, k) shape selects the
    // row, and that row's tiling, shaders and plan are the ones used. A single-tile
    // object always takes slot 0, i.e. exactly the pre-P2-4 behaviour.
    const auto tile_idx = _tile_count > 1u ?
                              std::min(qwen_vk_gemm_tile_index_for(_format, m, n, k),
                                       _tile_count - 1u) :
                              0u;
    const auto &tile = _tiles[tile_idx];
    const auto *shader = residual_epilogue ? &tile.residual : &tile.plain;
    if (!static_cast<bool>(*shader)) {
        return fail("VK cooperative-matrix GEMM variant is not compiled");
    }
    auto planned = plan_qwen_vk_coopmat_dispatch(m, n, k, tile.cfg);
    if (!planned.ok()) {
        return fail(luisa::format("{}: {}", planned.status.message, planned.status.detail));
    }
    const auto &plan = *planned.value;
    if (plan.empty()) { return fail("VK cooperative-matrix GEMM has an empty dispatch"); }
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
    // The native dispatch takes a THREAD count; the block size (and therefore grid.x)
    // comes from the launcher. grid.y stays the M tile count.
    return std::move(launcher).build(make_uint3(plan.threads_x, plan.blocks_y, 1u));
}

luisa::unique_ptr<compute::Command> QwenVkCoopmatGemm::build_swiglu_dispatch(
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
    if (!valid()) { return fail("VK cooperative-matrix GEMM is not compiled"); }
    if (!has_swiglu()) {
        return fail(luisa::format("the fused FFN gate+up SwiGLU kernel is not compiled for {}",
                                  qwen_weight_format_name(_format)));
    }
    // The fused kernel is compiled with the session tile (`_cfg`, the slot-0 row), so
    // its plan is that tile's plan.
    auto planned = plan_qwen_vk_coopmat_dispatch(m, n, k, _cfg);
    if (!planned.ok()) {
        return fail(luisa::format("{}: {}", planned.status.message, planned.status.detail));
    }
    const auto &plan = *planned.value;
    if (plan.empty()) { return fail("fused SwiGLU GEMM has an empty dispatch"); }
    auto launcher = _swiglu.launcher();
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
    return std::move(launcher).build(make_uint3(plan.threads_x, plan.blocks_y, 1u));
}

}// namespace luisa::inference::dsl