#include "train/kernels/vk_coopmat_gdn_bwd.h"

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "inference/common/backend_caps.h"
#include "train/kernels/vk_coopmat_gdn_bwd_kernel.h"

namespace luisa::qwen::train::kernels {
namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;
constexpr uint32_t binding_counts[4] = {10u, 12u, 16u, 18u};
constexpr uint32_t scalar_counts[4] = {4u, 3u, 3u, 3u};

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {}) {
    return Status::error(code, std::move(message), std::move(detail));
}
[[nodiscard]] luisa::unique_ptr<compute::Command> fail(luisa::string *error, luisa::string message) noexcept {
    if (error != nullptr) { *error = std::move(message); }
    return nullptr;
}
void substitute(luisa::string &text, luisa::string_view token, uint32_t value) noexcept {
    const auto replacement = luisa::format("{}", value);
    for (auto pos = text.find(token); pos != luisa::string::npos;
         pos = text.find(token, pos + replacement.size())) {
        text.replace(pos, token.size(), replacement);
    }
}
[[nodiscard]] bool geometry_ok(uint32_t tokens, uint32_t v_heads, uint32_t qk_heads) noexcept {
    return tokens > 0u && v_heads > 0u && qk_heads > 0u && v_heads % qk_heads == 0u;
}
[[nodiscard]] bool grid_ok(uint64_t blocks) noexcept {
    return blocks > 0u && blocks <= 65535u && blocks <= 0x7FFFFFFFull / native_gdn_block;
}
[[nodiscard]] luisa::unique_ptr<compute::Command> invalid(
    luisa::string *error, bool valid, uint32_t tokens, uint32_t v_heads, uint32_t qk_heads) noexcept {
    if (!valid) { return fail(error, "Vulkan chunk WY/UT GDN is not compiled"); }
    if (!geometry_ok(tokens, v_heads, qk_heads)) {
        return fail(error, "Vulkan chunk WY/UT GDN needs nonzero tokens/heads and v_heads % qk_heads == 0");
    }
    return nullptr;
}

}// namespace

luisa::string vk_coopmat_gdn_bwd_glsl_source(uint32_t pass) {
    if (pass >= 4u) { return {}; }
    auto source = luisa::string{vk_coopmat_gdn_bwd_glsl_template};
    substitute(source, "@MODE@", pass);
    return source;
}

Status VkCoopmatGdnBwd::create(compute::Device &device) noexcept {
    reset();
    const auto caps = qwen_probe_backend_caps(device);
    if (!caps.vk_coopmat_bf16 || caps.vk_coopmat_bf16_m != 16u ||
        caps.vk_coopmat_bf16_n != 16u || caps.vk_coopmat_bf16_k != 16u) {
        return err(StatusCode::unsupported,
                   "Vulkan chunk WY/UT GDN requires probed 16x16x16 BF16 cooperative matrices");
    }
    if (caps.max_shared_memory_bytes != 0u && caps.max_shared_memory_bytes < vk_coopmat_gdn_shared_bytes) {
        return err(StatusCode::unsupported, "Vulkan chunk WY/UT GDN needs 45056 B shared memory");
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) { return err(StatusCode::unsupported, "Vulkan NativeShaderExt/GLSL is unavailable"); }
    _ext = ext;
    Clock clock;
    clock.tic();
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        auto source = vk_coopmat_gdn_bwd_glsl_source(pass);
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::GLSL;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = luisa::string_view{"main"};
        info.block_size = make_uint3(native_gdn_block, 1u, 1u);
        info.push_constant_size = scalar_counts[pass] * sizeof(uint32_t);
        info.optimize = true;
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "Vulkan GLSL chunk WY/UT GDN compilation failed",
                       luisa::string{result.error});
        }
        if (result.bindings.size() != binding_counts[pass]) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "Vulkan chunk WY/UT GDN reflection contract mismatch",
                       luisa::format("pass {} reflected {} buffers, expected {}", pass,
                                     result.bindings.size(), binding_counts[pass]));
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "Vulkan chunk WY/UT GDN load() rejected the module");
        }
        if (metadata.bindings.size() != binding_counts[pass] ||
            any(metadata.block_size != make_uint3(native_gdn_block, 1u, 1u))) {
            ext->destroy_shader(metadata.handle);
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "Vulkan chunk WY/UT GDN loaded metadata mismatch");
        }
        _shaders[pass] = NativeShader{*ext, std::move(metadata)};
    }
    _jit_ms = clock.toc();
    _valid = true;
    LUISA_INFO("qwen train Vulkan chunk-16 WY/UT GDN: 4 passes, 16x16x16 BF16 "
               "hi/lo cooperative-matrix Gram, <=45056 B shared, cold JIT {:.1f} ms", _jit_ms);
    return Status::success();
}

void VkCoopmatGdnBwd::reset() noexcept {
    for (auto &shader : _shaders) { shader.reset(); }
    _valid = false;
    _ext = nullptr;
}

luisa::unique_ptr<compute::Command> VkCoopmatGdnBwd::build_prep(
    const compute::BufferView<float> &q, const compute::BufferView<float> &k,
    const compute::BufferView<float> &beta, const compute::BufferView<float> &g,
    const compute::BufferView<int32_t> &doc_ids, const compute::BufferView<float> &token_meta,
    const compute::BufferView<float> &chunk_meta, const compute::BufferView<float> &mat_t,
    const compute::BufferView<float> &mat_p, const compute::BufferView<float> &mat_m,
    uint32_t tokens, uint32_t v_heads, uint32_t qk_heads, uint32_t use_doc_ids,
    luisa::string *error) const noexcept {
    if (!_valid || !geometry_ok(tokens, v_heads, qk_heads)) { return invalid(error, _valid, tokens, v_heads, qk_heads); }
    const auto chunks = (tokens + native_gdn_chunk_size - 1u) / native_gdn_chunk_size;
    if (!grid_ok(static_cast<uint64_t>(chunks) * v_heads)) { return fail(error, "Vulkan GDN prep grid overflow"); }
    auto launcher = _shaders[0].launcher();
    launcher.add_buffer_by_index(0u, q, Usage::READ).add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, beta, Usage::READ).add_buffer_by_index(3u, g, Usage::READ)
        .add_buffer_by_index(4u, doc_ids, Usage::READ)
        .add_buffer_by_index(5u, token_meta, Usage::READ_WRITE)
        .add_buffer_by_index(6u, chunk_meta, Usage::READ_WRITE)
        .add_buffer_by_index(7u, mat_t, Usage::READ_WRITE)
        .add_buffer_by_index(8u, mat_p, Usage::READ_WRITE)
        .add_buffer_by_index(9u, mat_m, Usage::READ_WRITE)
        .add_uniform(tokens).add_uniform(v_heads).add_uniform(qk_heads).add_uniform(use_doc_ids);
    return std::move(launcher).build(make_uint3(chunks * v_heads * native_gdn_block, 1u, 1u));
}

luisa::unique_ptr<compute::Command> VkCoopmatGdnBwd::build_forward(
    const compute::BufferView<float> &q, const compute::BufferView<float> &k,
    const compute::BufferView<float> &v, const compute::BufferView<float> &beta,
    const compute::BufferView<float> &initial_state, const compute::BufferView<float> &mat_t,
    const compute::BufferView<float> &mat_p, const compute::BufferView<float> &token_meta,
    const compute::BufferView<float> &chunk_meta, const compute::BufferView<float> &chunk_states,
    const compute::BufferView<float> &out, const compute::BufferView<float> &final_state,
    uint32_t tokens, uint32_t v_heads, uint32_t qk_heads, luisa::string *error) const noexcept {
    if (!_valid || !geometry_ok(tokens, v_heads, qk_heads)) { return invalid(error, _valid, tokens, v_heads, qk_heads); }
    if (!grid_ok(static_cast<uint64_t>(v_heads) * 4u)) { return fail(error, "Vulkan GDN forward grid overflow"); }
    auto launcher = _shaders[1].launcher();
    launcher.add_buffer_by_index(0u, q, Usage::READ).add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, v, Usage::READ).add_buffer_by_index(3u, beta, Usage::READ)
        .add_buffer_by_index(4u, initial_state, Usage::READ)
        .add_buffer_by_index(5u, mat_t, Usage::READ).add_buffer_by_index(6u, mat_p, Usage::READ)
        .add_buffer_by_index(7u, token_meta, Usage::READ).add_buffer_by_index(8u, chunk_meta, Usage::READ)
        .add_buffer_by_index(9u, chunk_states, Usage::READ_WRITE)
        .add_buffer_by_index(10u, out, Usage::READ_WRITE).add_buffer_by_index(11u, final_state, Usage::READ_WRITE)
        .add_uniform(tokens).add_uniform(v_heads).add_uniform(qk_heads);
    return std::move(launcher).build(make_uint3(v_heads * 4u * native_gdn_block, 1u, 1u));
}

luisa::unique_ptr<compute::Command> VkCoopmatGdnBwd::build_backward_sweep(
    const compute::BufferView<float> &q, const compute::BufferView<float> &k,
    const compute::BufferView<float> &v, const compute::BufferView<float> &beta,
    const compute::BufferView<float> &dout, const compute::BufferView<float> &chunk_states,
    const compute::BufferView<float> &mat_t, const compute::BufferView<float> &mat_p,
    const compute::BufferView<float> &token_meta, const compute::BufferView<float> &chunk_meta,
    const compute::BufferView<float> &ds_chunks, const compute::BufferView<float> &u,
    const compute::BufferView<float> &drhs, const compute::BufferView<float> &proj,
    const compute::BufferView<float> &dv, const compute::BufferView<float> &d_initial_state,
    uint32_t tokens, uint32_t v_heads, uint32_t qk_heads, luisa::string *error) const noexcept {
    if (!_valid || !geometry_ok(tokens, v_heads, qk_heads)) { return invalid(error, _valid, tokens, v_heads, qk_heads); }
    if (!grid_ok(static_cast<uint64_t>(v_heads) * 4u)) { return fail(error, "Vulkan GDN backward grid overflow"); }
    auto launcher = _shaders[2].launcher();
    launcher.add_buffer_by_index(0u, q, Usage::READ).add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, v, Usage::READ).add_buffer_by_index(3u, beta, Usage::READ)
        .add_buffer_by_index(4u, dout, Usage::READ).add_buffer_by_index(5u, chunk_states, Usage::READ)
        .add_buffer_by_index(6u, mat_t, Usage::READ).add_buffer_by_index(7u, mat_p, Usage::READ)
        .add_buffer_by_index(8u, token_meta, Usage::READ).add_buffer_by_index(9u, chunk_meta, Usage::READ)
        .add_buffer_by_index(10u, ds_chunks, Usage::READ_WRITE)
        .add_buffer_by_index(11u, u, Usage::READ_WRITE).add_buffer_by_index(12u, drhs, Usage::READ_WRITE)
        .add_buffer_by_index(13u, proj, Usage::READ_WRITE).add_buffer_by_index(14u, dv, Usage::READ_WRITE)
        .add_buffer_by_index(15u, d_initial_state, Usage::READ_WRITE)
        .add_uniform(tokens).add_uniform(v_heads).add_uniform(qk_heads);
    return std::move(launcher).build(make_uint3(v_heads * 4u * native_gdn_block, 1u, 1u));
}

luisa::unique_ptr<compute::Command> VkCoopmatGdnBwd::build_backward_intra(
    const compute::BufferView<float> &q, const compute::BufferView<float> &k,
    const compute::BufferView<float> &v, const compute::BufferView<float> &beta,
    const compute::BufferView<float> &dout, const compute::BufferView<float> &chunk_states,
    const compute::BufferView<float> &ds_chunks, const compute::BufferView<float> &mat_p,
    const compute::BufferView<float> &mat_m, const compute::BufferView<float> &token_meta,
    const compute::BufferView<float> &chunk_meta, const compute::BufferView<float> &u,
    const compute::BufferView<float> &drhs, const compute::BufferView<float> &proj,
    const compute::BufferView<float> &dq_vh, const compute::BufferView<float> &dk_vh,
    const compute::BufferView<float> &dbeta, const compute::BufferView<float> &dg,
    uint32_t tokens, uint32_t v_heads, uint32_t qk_heads, luisa::string *error) const noexcept {
    if (!_valid || !geometry_ok(tokens, v_heads, qk_heads)) { return invalid(error, _valid, tokens, v_heads, qk_heads); }
    const auto chunks = (tokens + native_gdn_chunk_size - 1u) / native_gdn_chunk_size;
    if (!grid_ok(static_cast<uint64_t>(chunks) * v_heads)) { return fail(error, "Vulkan GDN intra grid overflow"); }
    auto launcher = _shaders[3].launcher();
    launcher.add_buffer_by_index(0u, q, Usage::READ).add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, v, Usage::READ).add_buffer_by_index(3u, beta, Usage::READ)
        .add_buffer_by_index(4u, dout, Usage::READ).add_buffer_by_index(5u, chunk_states, Usage::READ)
        .add_buffer_by_index(6u, ds_chunks, Usage::READ).add_buffer_by_index(7u, mat_p, Usage::READ)
        .add_buffer_by_index(8u, mat_m, Usage::READ).add_buffer_by_index(9u, token_meta, Usage::READ)
        .add_buffer_by_index(10u, chunk_meta, Usage::READ).add_buffer_by_index(11u, u, Usage::READ)
        .add_buffer_by_index(12u, drhs, Usage::READ).add_buffer_by_index(13u, proj, Usage::READ)
        .add_buffer_by_index(14u, dq_vh, Usage::READ_WRITE).add_buffer_by_index(15u, dk_vh, Usage::READ_WRITE)
        .add_buffer_by_index(16u, dbeta, Usage::READ_WRITE).add_buffer_by_index(17u, dg, Usage::READ_WRITE)
        .add_uniform(tokens).add_uniform(v_heads).add_uniform(qk_heads);
    return std::move(launcher).build(make_uint3(chunks * v_heads * native_gdn_block, 1u, 1u));
}

}// namespace luisa::qwen::train::kernels
