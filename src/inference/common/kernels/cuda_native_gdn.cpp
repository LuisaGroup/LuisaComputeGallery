// Qwen3.5-4B GDN prefill recurrence on BF16 tensor cores (plan.md P1-2) --
// implementation. See native_gdn.h for the contract and native_gdn_kernel.h for
// the device code.
//
// There is no DSL, no AST and no backend plugin here: the device code is a CUDA
// C++ translation unit that NVRTC compiles at run time (through the CUDA backend's
// NativeShaderExtension) and the launcher binds the seven buffers plus five scalars
// by reflection index. That is also why this file only ever reports failures: every
// step (extension lookup, NVRTC, reflection, module load) is a hard gate that
// leaves the object invalid rather than producing a half-working accelerator.
#include "inference/common/kernels/cuda_native_gdn.h"

#include <algorithm>
#include <cstdlib>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "inference/common/kernels/cuda_native_gdn_kernel.h"

namespace luisa::inference::dsl {

namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

// Entry point of the generated `__global__` (see native_gdn_kernel.h).
constexpr auto qwen_native_gdn_entry = luisa::string_view{"qwen_native_gdn"};

// Parameters of the device kernel, in declaration order: seven buffer bindings
// followed by five scalar kernel parameters (tokens, v_heads, head_dim, qk_heads,
// v_offset) - the same five the DSL recurrent kernel takes, in the same order.
constexpr uint32_t qwen_native_gdn_bindings = 7u;
constexpr uint32_t qwen_native_gdn_scalar_bytes = 5u * sizeof(uint32_t);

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

}// namespace

uint32_t qwen_native_gdn_shared_bytes(const QwenNativeGdnConfig &cfg) noexcept {
    if (cfg.head_dim == 0u || cfg.vslice == 0u || cfg.chunk == 0u ||
        cfg.head_dim % cfg.vslice != 0u) {
        return 0u;
    }
    // Mirrors QG_SMEM_BYTES of native_gdn_kernel.h: hi and lo of every tile
    // (2 BF16 arrays of `rows * (cols + 8)`), the state/solved union, the FP32
    // lower triangle and the two per-token vectors.
    const uint64_t dp = cfg.head_dim + 8ull;
    const uint64_t cp = cfg.chunk + 8ull;
    const uint64_t vp = cfg.vslice + 8ull;
    const uint64_t eq = static_cast<uint64_t>(cfg.chunk) * dp;
    const uint64_t es = static_cast<uint64_t>(cfg.chunk) * cp;
    const uint64_t ed = static_cast<uint64_t>(cfg.chunk) * vp;
    const uint64_t et = static_cast<uint64_t>(cfg.head_dim) * vp;
    const uint64_t etmax = std::max(et, ed);
    const uint64_t total = 4ull * (2ull * eq + 2ull * es + ed + etmax +
                                   static_cast<uint64_t>(cfg.chunk) * cfg.chunk +
                                   2ull * cfg.chunk);
    return total > 0xFFFFFFFFull ? 0u : static_cast<uint32_t>(total);
}

namespace {

// Parses a decimal env value, returning 0 for unset/empty/malformed input.
[[nodiscard]] uint32_t env_u32(const char *name) noexcept {
    auto value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') { return 0u; }
    char *end = nullptr;
    const auto parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0u || parsed > 0xFFFFFFFFull) { return 0u; }
    return static_cast<uint32_t>(parsed);
}

}// namespace

QwenNativeGdnConfig qwen_native_gdn_config_with_env_overrides(QwenNativeGdnConfig cfg) noexcept {
    if (const auto chunk = env_u32(qwen_native_gdn_chunk_env); chunk == 16u || chunk == 32u) {
        cfg.chunk = chunk;
    }
    if (const auto vslice = env_u32(qwen_native_gdn_vslice_env);
        vslice >= 8u && vslice <= 128u && vslice % 8u == 0u && cfg.head_dim % vslice == 0u) {
        cfg.vslice = vslice;
    }
    // The launch-bounds floor follows the tile: the chunk-32 tile is 73 KiB, i.e. one
    // block per SM, and asking for two would make ptxas spill for nothing.
    cfg.blocks_per_sm = cfg.chunk >= 32u ? 1u : 2u;
    return cfg;
}

Status validate_qwen_native_gdn_config(const QwenNativeGdnConfig &cfg) noexcept {
    // The device code static_asserts the same facts; a mismatch here would be an
    // NVRTC failure instead of a Status, so it is checked first.
    if (cfg.head_dim != 128u) {
        return err(StatusCode::unsupported,
                   "native tensor GDN is the head_dim 128 model realization",
                   luisa::format("head_dim = {}", cfg.head_dim));
    }
    if (cfg.qk_heads == 0u || cfg.v_heads == 0u || cfg.v_heads % cfg.qk_heads != 0u) {
        return err(StatusCode::unsupported,
                   "native tensor GDN requires v_heads % qk_heads == 0",
                   luisa::format("v_heads = {}, qk_heads = {}", cfg.v_heads, cfg.qk_heads));
    }
    if (cfg.vslice == 0u || cfg.vslice % 8u != 0u || cfg.head_dim % cfg.vslice != 0u) {
        return err(StatusCode::unsupported,
                   "native tensor GDN value slice must divide head_dim and tile the n8 fragments",
                   luisa::format("vslice = {}, head_dim = {}", cfg.vslice, cfg.head_dim));
    }
    if (cfg.chunk != 16u && cfg.chunk != 32u) {
        return err(StatusCode::unsupported,
                   "native tensor GDN chunk is one or two m16 token tiles (16 or 32)",
                   luisa::format("chunk = {}", cfg.chunk));
    }
    if (cfg.warps() != 8u || cfg.block() > 1024u) {
        return err(StatusCode::unsupported,
                   "native tensor GDN block size must be in [1,1024]",
                   luisa::format("block = {}", cfg.block()));
    }
    // The state tiles must divide across the warps (head_dim/16 * vslice/8 over 8).
    const uint64_t state_tiles = static_cast<uint64_t>(cfg.head_dim / 16u) * (cfg.vslice / 8u);
    if (state_tiles == 0u || state_tiles % cfg.warps() != 0u) {
        return err(StatusCode::unsupported,
                   "native tensor GDN state tiles must divide across the eight warps",
                   luisa::format("{} tiles", state_tiles));
    }
    if (cfg.blocks_per_sm != 1u && cfg.blocks_per_sm != 2u) {
        return err(StatusCode::unsupported,
                   "native tensor GDN launch bounds are one or two blocks per SM",
                   luisa::format("blocks_per_sm = {}", cfg.blocks_per_sm));
    }
    const auto bytes = qwen_native_gdn_shared_bytes(cfg);
    if (bytes == 0u || bytes > qwen_native_gdn_smem_limit) {
        return err(StatusCode::unsupported,
                   "native tensor GDN tile exceeds the per-block dynamic shared-memory limit",
                   luisa::format("{} B > {} B", bytes, qwen_native_gdn_smem_limit));
    }
    return Status::success();
}

Status validate_qwen_native_gdn_inputs(uint64_t tokens, uint64_t v_heads, uint64_t qk_heads,
                                       uint64_t head_dim, uint64_t v_offset,
                                       const QwenNativeGdnConfig &cfg) noexcept {
    if (auto s = validate_qwen_native_gdn_config(cfg); !s.ok()) { return s; }
    // The geometry contract is the DSL kernel's contract, not a copy of it: the
    // recurrent kernel's own input gate plus the packing v_offset == 2*qk_heads*hd
    // that conv_out uses.
    if (auto s = validate_qwen_gdn_recurrent_inputs(tokens, v_heads, qk_heads, head_dim); !s.ok()) {
        return s;
    }
    if (v_heads != cfg.v_heads || qk_heads != cfg.qk_heads || head_dim != cfg.head_dim) {
        return err(StatusCode::unsupported,
                   "native tensor GDN is compiled for another model geometry",
                   luisa::format("v_heads {} / qk_heads {} / head_dim {} vs {} / {} / {}",
                                 v_heads, qk_heads, head_dim,
                                 cfg.v_heads, cfg.qk_heads, cfg.head_dim));
    }
    if (v_offset != 2u * qk_heads * head_dim) {
        return err(StatusCode::invalid_argument,
                   "native tensor GDN requires conv_out's V section at v_offset == 2*qk_heads*head_dim",
                   luisa::format("v_offset = {}, expected {}", v_offset, 2u * qk_heads * head_dim));
    }
    if (tokens > 0xFFFFFFFFull || v_heads > 0xFFFFFFFFull || qk_heads > 0xFFFFFFFFull ||
        head_dim > 0xFFFFFFFFull || v_offset > 0xFFFFFFFFull) {
        return err(StatusCode::invalid_argument,
                   "native tensor GDN geometry exceeds the 32-bit kernel ABI");
    }
    return Status::success();
}

Result<QwenNativeGdnPlan> plan_qwen_native_gdn_dispatch(
    uint64_t tokens, const QwenNativeGdnConfig &cfg) noexcept {
    if (auto s = validate_qwen_native_gdn_config(cfg); !s.ok()) {
        return Result<QwenNativeGdnPlan>::failure(std::move(s));
    }
    QwenNativeGdnPlan plan;
    plan.block = cfg.block();
    if (tokens == 0u) { return Result<QwenNativeGdnPlan>::success(plan); }
    // One block per (v head, value slice); the token axis is the in-block loop, so
    // the grid does NOT grow with the prompt.
    const uint64_t blocks = static_cast<uint64_t>(cfg.v_heads) * cfg.slices();
    if (blocks == 0u || blocks > kQwenMaxGroupsPerDim) {
        return Result<QwenNativeGdnPlan>::failure(err(
            StatusCode::unsupported,
            "native tensor GDN grid exceeds the portable per-dimension envelope",
            luisa::format("{} blocks", blocks)));
    }
    const auto threads_x = blocks * plan.block;
    if (threads_x > 0x7FFFFFFFull) {
        return Result<QwenNativeGdnPlan>::failure(err(
            StatusCode::invalid_argument, "native tensor GDN dispatch exceeds uint31 threads"));
    }
    plan.blocks = static_cast<uint32_t>(blocks);
    plan.threads_x = static_cast<uint32_t>(threads_x);
    return Result<QwenNativeGdnPlan>::success(plan);
}

luisa::string qwen_native_gdn_cuda_source(const QwenNativeGdnConfig &cfg) {
    auto source = luisa::string{qwen_native_gdn_cuda_template};
    substitute(source, "@HD@", cfg.head_dim);
    substitute(source, "@QKHEADS@", cfg.qk_heads);
    substitute(source, "@VHEADS@", cfg.v_heads);
    substitute(source, "@SLICES@", cfg.slices());
    substitute(source, "@CHUNK@", cfg.chunk);
    substitute(source, "@VSLICE@", cfg.vslice);
    substitute(source, "@WARPS@", cfg.warps());
    substitute(source, "@BPSM@", cfg.blocks_per_sm);
    // C == 16 && vslice == 32 is the schedule whose Gram and projection phases
    // overlap on warps 0-3 / 4-7 (see native_gdn_kernel.h).
    substitute(source, "@SPLITPROJ@", (cfg.chunk == 16u && cfg.vslice == 32u) ? 1u : 0u);
    return source;
}

Status QwenNativeGdn::create(compute::Device &device, const QwenNativeGdnConfig &cfg) noexcept {
    reset();
    if (auto s = validate_qwen_native_gdn_config(cfg); !s.ok()) { return s; }
    if (luisa::string_view{device.backend_name()} != "cuda") {
        return err(StatusCode::unsupported,
                   "native tensor GDN is CUDA-only (NativeShaderExt CUDA_NVRTC)",
                   luisa::string{device.backend_name()});
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) {
        return err(StatusCode::unsupported,
                   "the CUDA backend exposes no NativeShaderExt, so NVRTC native shaders "
                   "are unavailable");
    }
    _ext = ext;
    _cfg = cfg;
    _entry_point = luisa::string{qwen_native_gdn_entry};

    luisa::Clock clock;
    clock.tic();
    auto source = qwen_native_gdn_cuda_source(cfg);
    NativeShaderCompileInfo info;
    info.language = NativeShaderLanguage::CUDA_NVRTC;
    info.source = luisa::string_view{source};
    info.source_type = NativeShaderSourceType::SourceCode;
    info.entry_point = luisa::string_view{_entry_point};
    info.block_size = make_uint3(cfg.block(), 1u, 1u);
    info.push_constant_size = qwen_native_gdn_scalar_bytes;
    // The whole WY/UT tile is dynamic shared memory: 44672 B for the default
    // chunk-16 / vslice-32 schedule, well past the 48 KiB static ceiling.
    info.dynamic_shared_memory_bytes = qwen_native_gdn_shared_bytes(cfg);
    info.optimize = true;
    // No fast-math: the FP32 accumulators, the forward substitution and the decay
    // prefix must not be reassociated, and the only approximations this kernel makes
    // are the explicit ones documented in native_gdn_kernel.h.
    info.enable_fast_math = false;
    const auto fail = [&](luisa::string message) -> Status {
        _jit_ms = clock.toc();
        reset();
        return err(StatusCode::internal_error, std::move(message),
                   luisa::format("cold JIT {:.1f} ms", _jit_ms));
    };
    auto result = ext->compile(info);
    if (!result.ok()) {
        _jit_ms = clock.toc();
        reset();
        return err(StatusCode::internal_error,
                   "CUDA NVRTC native tensor GDN compilation failed",
                   luisa::string{result.error});
    }
    if (result.bindings.size() != qwen_native_gdn_bindings) {
        return fail(luisa::format(
            "native tensor GDN reflection reported {} buffer bindings, {} expected",
            result.bindings.size(), qwen_native_gdn_bindings));
    }
    auto metadata = ext->load(result);
    if (!metadata.valid()) {
        return fail("native tensor GDN load() rejected the compiled module");
    }
    if (metadata.bindings.size() != qwen_native_gdn_bindings) {
        ext->destroy_shader(metadata.handle);
        return fail(luisa::format(
            "native tensor GDN reflected {} bindings after load, {} expected",
            metadata.bindings.size(), qwen_native_gdn_bindings));
    }
    if (metadata.dynamic_shared_memory_bytes != qwen_native_gdn_shared_bytes(cfg)) {
        ext->destroy_shader(metadata.handle);
        return fail(luisa::format("native tensor GDN load() opted into {} B of dynamic "
                                  "shared memory, {} B requested",
                                  metadata.dynamic_shared_memory_bytes,
                                  qwen_native_gdn_shared_bytes(cfg)));
    }
    if (any(metadata.block_size != make_uint3(cfg.block(), 1u, 1u))) {
        ext->destroy_shader(metadata.handle);
        return fail(luisa::format("native tensor GDN reflected block size ({}, {}, {})",
                                  metadata.block_size.x, metadata.block_size.y,
                                  metadata.block_size.z));
    }
    if (static_cast<bool>(_shader)) { _shader.reset(); }
    _dynamic_smem_bytes = metadata.dynamic_shared_memory_bytes;
    _shader = NativeShader{*ext, std::move(metadata)};
    _jit_ms = clock.toc();

    auto bindings = _shader.bindings();
    if (bindings.size() != qwen_native_gdn_bindings) {
        reset();
        return err(StatusCode::internal_error,
                   "native tensor GDN binding table is not the expected seven buffers");
    }
    for (auto i = 0u; i < qwen_native_gdn_bindings; i++) { _bindings[i] = bindings[i]; }
    _binding_count = qwen_native_gdn_bindings;
    LUISA_INFO("qwen native tensor GDN: {} v heads / {} qk heads, head_dim {}, chunk {}, "
               "value slice {}, {} warps, {} B dynamic shared, entry '{}', cold JIT {:.1f} ms",
               cfg.v_heads, cfg.qk_heads, cfg.head_dim, cfg.chunk, cfg.vslice,
               cfg.warps(), qwen_native_gdn_shared_bytes(cfg), _entry_point, _jit_ms);
    return Status::success();
}

void QwenNativeGdn::reset() noexcept {
    // Destroy the shader instance before the device: `NativeShader::reset()` calls
    // back into the extension that created it.
    _shader.reset();
    _ext = nullptr;
    _binding_count = 0u;
    _dynamic_smem_bytes = 0u;
    _entry_point.clear();
}

luisa::unique_ptr<compute::Command> QwenNativeGdn::build_dispatch(
    const compute::BufferView<float> &q,
    const compute::BufferView<float> &k,
    const compute::BufferView<float> &conv_out,
    const compute::BufferView<float> &beta,
    const compute::BufferView<float> &g,
    const compute::BufferView<float> &state,
    const compute::BufferView<float> &out,
    uint32_t tokens, uint32_t v_heads, uint32_t head_dim, uint32_t qk_heads, uint32_t v_offset,
    luisa::string *error) const noexcept {
    const auto fail = [error](luisa::string message) -> luisa::unique_ptr<compute::Command> {
        if (error != nullptr) { *error = std::move(message); }
        return nullptr;
    };
    if (!valid()) { return fail("native tensor GDN is not compiled"); }
    if (!static_cast<bool>(_shader)) { return fail("native tensor GDN kernel is not compiled"); }
    if (auto s = validate_qwen_native_gdn_inputs(tokens, v_heads, qk_heads, head_dim, v_offset, _cfg);
        !s.ok()) {
        return fail(luisa::format("{}: {}", s.message, s.detail));
    }
    auto planned = plan_qwen_native_gdn_dispatch(tokens, _cfg);
    if (!planned.ok()) {
        return fail(luisa::format("{}: {}", planned.status.message, planned.status.detail));
    }
    const auto &plan = *planned.value;
    if (plan.empty()) { return fail("native tensor GDN has an empty dispatch"); }
    auto launcher = _shader.launcher();
    // Repeated explicitly (the shader was already opted into the same value at
    // load()): a dispatch that asked for 0 would fall back to the shader default,
    // and nothing in this file should depend on that default staying in sync.
    launcher
        .set_dynamic_shared_memory(qwen_native_gdn_shared_bytes(_cfg))
        .add_buffer_by_index(0u, q, Usage::READ)
        .add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, conv_out, Usage::READ)
        .add_buffer_by_index(3u, beta, Usage::READ)
        .add_buffer_by_index(4u, g, Usage::READ)
        .add_buffer_by_index(5u, state, Usage::READ_WRITE)
        .add_buffer_by_index(6u, out, Usage::READ_WRITE)
        .add_uniform(tokens)
        .add_uniform(v_heads)
        .add_uniform(head_dim)
        .add_uniform(qk_heads)
        .add_uniform(v_offset);
    return std::move(launcher).build(make_uint3(plan.threads_x, 1u, 1u));
}

}// namespace luisa::inference::dsl