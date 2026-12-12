// Qwen3.5-4B VULKAN cooperative-matrix PREFILL ATTENTION (plan.md P1-1) --
// implementation. See vk_coopmat_attn.h for the contract and
// vk_coopmat_attn_kernel.h for the device code.
//
// There is no DSL, no AST and no XIR pass here: the device code is a GLSL translation
// unit that glslang compiles at run time (through the Vulkan backend's
// NativeShaderExt) and the launcher binds the five buffers plus the five scalar push
// constants by reflection index. That is also why this file only ever reports
// failures: every step (extension lookup, cooperative-matrix capability, glslang,
// reflection, module load) is a hard gate that leaves the object invalid rather than
// producing a half-working accelerator.
#include "inference/common/kernels/vk_coopmat_attn.h"

#include <cstdlib>

#include <luisa/backends/ext/vk_extension_ext.h>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "inference/common/kernels/vk_coopmat_attn_kernel.h"

namespace luisa::inference::dsl {

namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

// Parameters of the device kernel: five buffer bindings followed by five scalar
// push-constant words (tokens, scale, pos0, kv_len, capacity).
constexpr uint32_t qwen_vk_attn_bindings = 5u;
constexpr uint32_t qwen_vk_attn_scalar_bytes = 4u * sizeof(uint32_t) + sizeof(float);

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

// The measured S-bucket table. One row per bucket, in bucket order; `max_kv_len` is
// the inclusive upper bound (the last row ignores it). The geometries are the two the
// kernel supports (see validate_qwen_vk_coopmat_attn_config); a bucket may repeat a
// geometry, which then costs no extra specialization.
constexpr QwenVkAttnTuningEntry qwen_vk_attn_table[qwen_vk_attn_bucket_count] = {
    // kv_len <= 256: 32-key tiles with two q heads per workgroup (4 warps, 46080 B).
    // At short prompts (S <= 256), 2x workgroups fills more SMs: MEASURED S=128
    // 0.106 ms vs 0.125 ms for 4-head/16-key (1.78x faster than DSL tiled 0.184 ms).
    {"short", 256u, QwenVkCoopmatAttnConfig{256u, 16u, 4u, 16u, 32u, 2u}},
    // 256 < kv_len <= 1024: 16-key tiles with all four q heads per workgroup (8 warps,
    // 29184 B, 4x GQA K/V dedup, 2 barriers/tile). MEASURED S=512 0.230 ms (4.67 TF),
    // S=1024 0.591 ms (7.27 TF, 4.0x faster than DSL tiled 2.37 ms).
    {"medium", 1024u, QwenVkCoopmatAttnConfig{256u, 16u, 4u, 16u, 16u, 4u}},
    // kv_len > 1024: 16-key tiles with all four q heads per workgroup (8 warps, 4x GQA
    // K/V dedup). MEASURED S=4096 4.52 ms min / 4.57 ms median (15.21 / 15.05 TFLOP/s,
    // 5.5x faster than DSL tiled 25.3 ms and 1.57x faster than 2-head/32-key 7.19 ms).
    {"long", 0xFFFFFFFFu, QwenVkCoopmatAttnConfig{256u, 16u, 4u, 16u, 16u, 4u}},
};

}// namespace

luisa::span<const QwenVkAttnTuningEntry> qwen_vk_attn_tuning_table() noexcept {
    return luisa::span<const QwenVkAttnTuningEntry>{qwen_vk_attn_table, qwen_vk_attn_bucket_count};
}

uint32_t qwen_vk_attn_bucket_for(uint64_t kv_len) noexcept {
    if (auto pinned = qwen_vk_attn_bucket_override(); pinned < qwen_vk_attn_bucket_count) {
        return pinned;
    }
    for (auto i = 0u; i < qwen_vk_attn_bucket_count; i++) {
        if (kv_len <= qwen_vk_attn_table[i].max_kv_len) { return i; }
    }
    return qwen_vk_attn_bucket_count - 1u;
}

const char *qwen_vk_attn_bucket_name(uint32_t bucket) noexcept {
    return bucket < qwen_vk_attn_bucket_count ? qwen_vk_attn_table[bucket].name : "none";
}

uint32_t qwen_vk_attn_bucket_override() noexcept {
    auto value = std::getenv(qwen_vk_attn_bucket_env);
    if (value == nullptr || value[0] == '\0') { return qwen_vk_attn_bucket_count; }
    char *end = nullptr;
    const auto parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed >= qwen_vk_attn_bucket_count) {
        return qwen_vk_attn_bucket_count;// ignore a typo instead of disabling the path
    }
    return static_cast<uint32_t>(parsed);
}

uint32_t qwen_vk_attn_distinct_geometries() noexcept {
    uint32_t count = 0u;
    for (auto i = 0u; i < qwen_vk_attn_bucket_count; i++) {
        bool known = false;
        for (auto j = 0u; j < i; j++) {
            known = known || (qwen_vk_attn_table[j].cfg == qwen_vk_attn_table[i].cfg);
        }
        count += known ? 0u : 1u;
    }
    return count;
}

uint32_t qwen_vk_coopmat_attn_shared_bytes(const QwenVkCoopmatAttnConfig &cfg) noexcept {
    if (cfg.head_dim == 0u || cfg.kv_tile == 0u || cfg.q_tile == 0u || cfg.heads_per_block == 0u) {
        return 0u;
    }
    // Separate BF16 K and V tiles (no persistent shared Q buffer: Q fragments stay in
    // registers), plus one FP32 score slot and one BF16 P slot per warp (2 warps per q
    // head splitting head_dim=256 into two 128-channel halves).
    const uint64_t stride = cfg.head_dim + 8ull;
    const uint64_t warps = cfg.warps();
    const uint64_t kv = 2ull * static_cast<uint64_t>(cfg.kv_tile) * stride * 2ull;
    const uint64_t sc = warps * cfg.q_tile * cfg.kv_tile * 4ull;
    const uint64_t p = warps * cfg.q_tile * cfg.kv_tile * 2ull;
    const uint64_t total = kv + sc + p;
    return total > 0xFFFFFFFFull ? 0u : static_cast<uint32_t>(total);
}

Status validate_qwen_vk_coopmat_attn_config(const QwenVkCoopmatAttnConfig &cfg) noexcept {
    // The device code bakes every one of these into the generated source (the shared
    // tile layout, the warp packing and the staging cursors), so an accepted config is
    // exactly a kernel that was compiled and measured.
    if (cfg.head_dim != 256u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix attention is the head_dim 256 model realization",
                   luisa::format("head_dim = {}", cfg.head_dim));
    }
    if (cfg.kv_heads == 0u || cfg.q_heads == 0u || cfg.q_heads % cfg.kv_heads != 0u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix attention requires q_heads % kv_heads == 0",
                   luisa::format("q_heads = {}, kv_heads = {}", cfg.q_heads, cfg.kv_heads));
    }
    if (cfg.gqa() != 4u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix attention packs the 4:1 GQA ratio of the model",
                   luisa::format("q_heads / kv_heads = {}", cfg.gqa()));
    }
    if (cfg.q_tile != 16u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix attention query tile is one 16-row fragment",
                   luisa::format("q_tile = {}", cfg.q_tile));
    }
    if (cfg.kv_tile != 16u && cfg.kv_tile != 32u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix attention key tile must be 16 or 32",
                   luisa::format("kv_tile = {}", cfg.kv_tile));
    }
    if (cfg.heads_per_block == 0u || cfg.gqa() % cfg.heads_per_block != 0u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix attention needs heads_per_block | gqa",
                   luisa::format("heads_per_block = {}, gqa = {}", cfg.heads_per_block, cfg.gqa()));
    }
    if (cfg.heads_per_block > 4u) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix attention runs at most four q heads per workgroup",
                   luisa::format("heads_per_block = {}", cfg.heads_per_block));
    }
    return Status::success();
}

Status validate_qwen_vk_coopmat_attn_inputs(uint64_t tokens, uint64_t pos0, uint64_t kv_len,
                                            uint64_t capacity,
                                            const QwenVkCoopmatAttnConfig &cfg) noexcept {
    if (auto s = validate_qwen_vk_coopmat_attn_config(cfg); !s.ok()) { return s; }
    // The causal/capacity contract is the DSL kernels' contract, not a copy of it.
    if (auto s = validate_qwen_attn_prefill_inputs(tokens, cfg.q_heads, cfg.kv_heads, cfg.head_dim,
                                                   pos0, kv_len, capacity);
        !s.ok()) {
        return s;
    }
    if (capacity > 0xFFFFFFFFull || kv_len > 0xFFFFFFFFull || tokens > 0xFFFFFFFFull ||
        pos0 > 0xFFFFFFFFull) {
        return err(StatusCode::invalid_argument,
                   "VK cooperative-matrix attention geometry exceeds the 32-bit kernel ABI");
    }
    return Status::success();
}

Result<QwenVkCoopmatAttnPlan> plan_qwen_vk_coopmat_attn_dispatch(
    uint64_t tokens, const QwenVkCoopmatAttnConfig &cfg) noexcept {
    if (auto s = validate_qwen_vk_coopmat_attn_config(cfg); !s.ok()) {
        return Result<QwenVkCoopmatAttnPlan>::failure(std::move(s));
    }
    QwenVkCoopmatAttnPlan plan;
    plan.block = cfg.block();
    if (tokens == 0u) { return Result<QwenVkCoopmatAttnPlan>::success(plan); }
    const auto blocks_x = (tokens + cfg.q_tile - 1u) / cfg.q_tile;
    const auto blocks_y = static_cast<uint64_t>(cfg.kv_heads) * (cfg.gqa() / cfg.heads_per_block);
    if (blocks_x == 0u || blocks_x > kQwenMaxGroupsPerDim || blocks_y > kQwenMaxGroupsPerDim) {
        return Result<QwenVkCoopmatAttnPlan>::failure(err(
            StatusCode::unsupported,
            "VK cooperative-matrix attention grid exceeds the portable per-dimension envelope",
            luisa::format("{},{} blocks", blocks_x, blocks_y)));
    }
    const auto threads_x = static_cast<uint64_t>(blocks_x) * plan.block;
    if (threads_x > 0x7FFFFFFFull) {
        return Result<QwenVkCoopmatAttnPlan>::failure(err(
            StatusCode::invalid_argument,
            "VK cooperative-matrix attention dispatch exceeds uint31 threads"));
    }
    plan.blocks_x = static_cast<uint32_t>(blocks_x);
    plan.blocks_y = static_cast<uint32_t>(blocks_y);
    plan.threads_x = static_cast<uint32_t>(threads_x);
    plan.blocks = blocks_x * blocks_y;
    return Result<QwenVkCoopmatAttnPlan>::success(plan);
}

luisa::string qwen_vk_coopmat_attn_glsl_source(const QwenVkCoopmatAttnConfig &cfg) {
    if (!validate_qwen_vk_coopmat_attn_config(cfg).ok()) { return {}; }
    auto source = luisa::string{qwen_vk_coopmat_attn_glsl_template};
    substitute(source, "@QHEADS@", cfg.q_heads);
    substitute(source, "@KVHEADS@", cfg.kv_heads);
    substitute(source, "@GQA@", cfg.gqa());
    substitute(source, "@KT@", cfg.kv_tile);
    substitute(source, "@HPB@", cfg.heads_per_block);
    return source;
}

Status QwenVkCoopmatAttn::create(compute::Device &device) noexcept {
    reset();
    // Vulkan gate: `VulkanExtensionStatusExt` is the Vulkan backend's own capability
    // surface and exists on no other backend, so its presence IS the "this device is
    // Vulkan" answer (deliberately not `backend_name() == "vk"`: a device wrapped by the
    // validation layer reports an empty backend name and forwards extension lookups).
    auto *vk_status = device.extension<compute::VulkanExtensionStatusExt>();
    if (vk_status == nullptr) {
        return err(StatusCode::unsupported,
                   "VK cooperative-matrix attention is Vulkan-only (needs the Vulkan "
                   "backend's VulkanExtensionStatusExt and NativeShaderExt GLSL)",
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
                   "(QK^T and P.V are BF16 cooperative-matrix gemms)",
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
    // The workgroup's shared tile has no dynamic opt-in on Vulkan: it must fit the
    // device's maxComputeSharedMemorySize, which the backend reports.
    const auto shared_limit = static_cast<uint32_t>(device.compute_max_shared_memory_size());
    _ext = ext;
    _entry_point = luisa::string{"main"};
    _binding_count = qwen_vk_attn_bindings;

    luisa::Clock clock;
    clock.tic();
    luisa::string error;
    const auto compile_one = [&](const QwenVkCoopmatAttnConfig &cfg,
                                 Geometry &out) -> bool {
        const auto bytes = qwen_vk_coopmat_attn_shared_bytes(cfg);
        if (bytes == 0u || (shared_limit != 0u && bytes > shared_limit)) {
            error = luisa::format("the {}x{} tile with {} q heads per workgroup needs {} B of "
                                  "shared memory, the device reports {} B",
                                  cfg.q_tile, cfg.kv_tile, cfg.heads_per_block, bytes,
                                  shared_limit);
            return false;
        }
        auto source = qwen_vk_coopmat_attn_glsl_source(cfg);
        if (source.empty()) {
            error = luisa::format("no GLSL source for the {}x{} / {} head geometry",
                                  cfg.q_tile, cfg.kv_tile, cfg.heads_per_block);
            return false;
        }
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::GLSL;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = luisa::string_view{"main"};
        info.block_size = make_uint3(cfg.block(), 1u, 1u);
        info.push_constant_size = qwen_vk_attn_scalar_bytes;
        info.optimize = true;
        // No fast-math: the FP32 accumulator, the running max/sum and the epilogue
        // normalization must not be reassociated, and the only approximations here are
        // the documented BF16 roundings and the hardware exp2.
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            error = luisa::string{result.error};
            return false;
        }
        if (result.bindings.size() != qwen_vk_attn_bindings) {
            error = luisa::format(
                "VK cooperative-matrix attention reflection reported {} buffer bindings, {} "
                "expected",
                result.bindings.size(), qwen_vk_attn_bindings);
            return false;
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            error = "VK cooperative-matrix attention load() rejected the compiled module";
            return false;
        }
        if (metadata.bindings.size() != qwen_vk_attn_bindings) {
            error = luisa::format(
                "VK cooperative-matrix attention reflected {} bindings after load, {} expected",
                metadata.bindings.size(), qwen_vk_attn_bindings);
            ext->destroy_shader(metadata.handle);
            return false;
        }
        if (any(metadata.block_size != make_uint3(cfg.block(), 1u, 1u))) {
            error = luisa::format("VK cooperative-matrix attention reflected block size ({}, {}, {})",
                                  metadata.block_size.x, metadata.block_size.y,
                                  metadata.block_size.z);
            ext->destroy_shader(metadata.handle);
            return false;
        }
        if (static_cast<bool>(out.shader)) { out.shader.reset(); }
        out.shader = NativeShader{*ext, std::move(metadata)};
        out.cfg = cfg;
        out.shared_bytes = bytes;
        return true;
    };

    // One specialization per DISTINCT geometry of the measured table.
    for (auto b = 0u; b < qwen_vk_attn_bucket_count; b++) {
        const auto &entry = qwen_vk_attn_table[b];
        auto index = _geometry_count;
        for (auto g = 0u; g < _geometry_count; g++) {
            if (_geometries[g].cfg == entry.cfg) {
                index = g;
                break;
            }
        }
        if (index == _geometry_count) {
            if (!compile_one(entry.cfg, _geometries[_geometry_count])) {
                _jit_ms = clock.toc();
                reset();
                return err(StatusCode::internal_error,
                           "Vulkan GLSL cooperative-matrix attention compilation failed",
                           std::move(error));
            }
            _geometry_count++;
        }
        _bucket_geometry[b] = index;
    }
    auto bindings = _geometries[0].shader.bindings();
    if (bindings.size() != qwen_vk_attn_bindings) {
        reset();
        return err(StatusCode::internal_error,
                   "VK cooperative-matrix attention binding table is not the expected five buffers");
    }
    for (auto b = 0u; b < qwen_vk_attn_bindings; b++) { _bindings[b] = bindings[b]; }
    _jit_ms = clock.toc();

    for (auto b = 0u; b < qwen_vk_attn_bucket_count; b++) {
        const auto &cfg = _geometries[_bucket_geometry[b]].cfg;
        LUISA_INFO("qwen vk cooperative-matrix attention bucket {} ('{}', kv_len <= {}+): "
                   "tile {}x{}, {} q head(s) per workgroup ({} warps / {} threads), "
                   "{} B shared",
                   b, qwen_vk_attn_table[b].name, qwen_vk_attn_table[b].max_kv_len,
                   cfg.q_tile, cfg.kv_tile, cfg.heads_per_block, cfg.warps(), cfg.block(),
                   _geometries[_bucket_geometry[b]].shared_bytes);
    }
    LUISA_INFO("qwen vk cooperative-matrix attention: {} specialization(s), entry '{}', "
               "cold JIT {:.1f} ms",
               _geometry_count, _entry_point, _jit_ms);
    return Status::success();
}

void QwenVkCoopmatAttn::reset() noexcept {
    // Destroy the shader instances before the device: `NativeShader::reset()` calls back
    // into the extension that created them.
    for (auto g = 0u; g < _geometry_count; g++) { _geometries[g].shader.reset(); }
    _geometry_count = 0u;
    _binding_count = 0u;
    _entry_point.clear();
    _ext = nullptr;
}

luisa::unique_ptr<compute::Command> QwenVkCoopmatAttn::build_dispatch(
    uint32_t bucket,
    const compute::BufferView<float> &q,
    const compute::BufferView<float> &gate,
    const compute::BufferView<float> &k_cache,
    const compute::BufferView<float> &v_cache,
    const compute::BufferView<float> &out,
    uint32_t tokens, float scale, uint32_t pos0, uint32_t kv_len, uint32_t capacity,
    luisa::string *error) const noexcept {
    const auto fail = [error](luisa::string message) -> luisa::unique_ptr<compute::Command> {
        if (error != nullptr) { *error = std::move(message); }
        return nullptr;
    };
    if (!valid()) { return fail("VK cooperative-matrix attention is not compiled"); }
    if (bucket >= qwen_vk_attn_bucket_count) {
        return fail(luisa::format("VK cooperative-matrix attention bucket {} is out of range",
                                  bucket));
    }
    const auto &geometry = _geometries[_bucket_geometry[bucket]];
    if (!static_cast<bool>(geometry.shader)) {
        return fail("VK cooperative-matrix attention specialization is not compiled");
    }
    auto planned = plan_qwen_vk_coopmat_attn_dispatch(tokens, geometry.cfg);
    if (!planned.ok()) {
        return fail(luisa::format("{}: {}", planned.status.message, planned.status.detail));
    }
    const auto &plan = *planned.value;
    if (plan.empty()) { return fail("VK cooperative-matrix attention has an empty dispatch"); }
    auto launcher = geometry.shader.launcher();
    launcher
        .add_buffer_by_index(0u, q, Usage::READ)
        .add_buffer_by_index(1u, gate, Usage::READ)
        .add_buffer_by_index(2u, k_cache, Usage::READ)
        .add_buffer_by_index(3u, v_cache, Usage::READ)
        .add_buffer_by_index(4u, out, Usage::READ_WRITE)
        .add_uniform(tokens)
        .add_uniform(scale)
        .add_uniform(pos0)
        .add_uniform(kv_len)
        .add_uniform(capacity);
    // The native dispatch takes a THREAD count; the block size (and therefore grid.x)
    // comes from the launcher. grid.y stays the (kv head x head group) index.
    return std::move(launcher).build(make_uint3(plan.threads_x, plan.blocks_y, 1u));
}

}// namespace luisa::inference::dsl