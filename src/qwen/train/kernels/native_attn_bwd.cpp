#include "train/kernels/native_attn_bwd.h"

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/command.h>

#include "train/kernels/native_attn_bwd_kernel.h"

namespace luisa::qwen::train::kernels {
namespace {

using compute::NativeShader;
using compute::NativeShaderCompileInfo;
using compute::NativeShaderExt;
using compute::NativeShaderLanguage;
using compute::NativeShaderSourceType;
using compute::Usage;

constexpr uint32_t binding_counts[3] = {8u, 9u, 8u};
constexpr uint32_t blocks[3] = {native_attn_fwd_block, native_attn_dk_block, native_attn_fwd_block};
constexpr uint32_t shared_bytes[3] = {
    native_attn_fwd_shared_bytes, native_attn_dk_shared_bytes, native_attn_dq_shared_bytes};
constexpr luisa::string_view entries[3] = {
    "qwen_train_flash_attn_fwd", "qwen_train_flash_attn_bwd_dkdv", "qwen_train_flash_attn_bwd_dq"};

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
[[nodiscard]] bool geometry_ok(uint32_t tokens, uint32_t q_heads, uint32_t kv_heads) noexcept {
    return tokens > 0u && q_heads > 0u && kv_heads > 0u && q_heads % kv_heads == 0u;
}
[[nodiscard]] bool grid_ok(uint64_t x, uint64_t y, uint32_t block) noexcept {
    return x > 0u && y > 0u && y <= 65535u && x <= 0x7FFFFFFFull / block;
}
[[nodiscard]] luisa::unique_ptr<compute::Command> validate(
    luisa::string *error, bool valid, uint32_t tokens, uint32_t q_heads, uint32_t kv_heads) noexcept {
    if (!valid) { return fail(error, "CUDA training FlashAttention is not compiled"); }
    if (!geometry_ok(tokens, q_heads, kv_heads)) {
        return fail(error, "CUDA training FlashAttention needs nonzero geometry and q_heads % kv_heads == 0");
    }
    return nullptr;
}

}// namespace

luisa::string native_attn_bwd_cuda_source(uint32_t pass) {
    if (pass >= 3u) { return {}; }
    auto source = luisa::string{native_attn_bwd_cuda_template};
    substitute(source, "@MODE@", pass);
    return source;
}

Status NativeAttnBwd::create(compute::Device &device) noexcept {
    reset();
    if (luisa::string_view{device.backend_name()} != "cuda") {
        return err(StatusCode::unsupported, "native training FlashAttention is CUDA-only");
    }
    auto *ext = device.extension<NativeShaderExt>();
    if (ext == nullptr) { return err(StatusCode::unsupported, "CUDA NativeShaderExt/NVRTC is unavailable"); }
    _ext = ext;
    Clock clock;
    clock.tic();
    for (uint32_t pass = 0u; pass < 3u; ++pass) {
        auto source = native_attn_bwd_cuda_source(pass);
        NativeShaderCompileInfo info;
        info.language = NativeShaderLanguage::CUDA_NVRTC;
        info.source = luisa::string_view{source};
        info.source_type = NativeShaderSourceType::SourceCode;
        info.entry_point = entries[pass];
        info.block_size = make_uint3(blocks[pass], 1u, 1u);
        info.push_constant_size = 5u * sizeof(uint32_t);
        info.dynamic_shared_memory_bytes = shared_bytes[pass];
        info.optimize = true;
        info.enable_fast_math = false;
        auto result = ext->compile(info);
        if (!result.ok()) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "CUDA NVRTC training FlashAttention compilation failed",
                       luisa::string{result.error});
        }
        if (result.bindings.size() != binding_counts[pass]) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "CUDA training FlashAttention reflection mismatch",
                       luisa::format("pass {} reflected {} buffers, expected {}", pass,
                                     result.bindings.size(), binding_counts[pass]));
        }
        auto metadata = ext->load(result);
        if (!metadata.valid()) {
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "CUDA training FlashAttention load() rejected the module");
        }
        if (metadata.bindings.size() != binding_counts[pass] ||
            metadata.dynamic_shared_memory_bytes != shared_bytes[pass] ||
            any(metadata.block_size != make_uint3(blocks[pass], 1u, 1u))) {
            ext->destroy_shader(metadata.handle);
            _jit_ms = clock.toc();
            reset();
            return err(StatusCode::internal_error, "CUDA training FlashAttention loaded metadata mismatch");
        }
        _shaders[pass] = NativeShader{*ext, std::move(metadata)};
    }
    _jit_ms = clock.toc();
    _valid = true;
    LUISA_INFO("qwen train CUDA FlashAttention-2: q/kv16 fwd+dQ, kv32/q16 dK/dV, "
               "BF16 mma.sync FP32 accumulation, dynamic shared 20096/66240/23168 B, cold JIT {:.1f} ms",
               _jit_ms);
    return Status::success();
}

void NativeAttnBwd::reset() noexcept {
    for (auto &shader : _shaders) { shader.reset(); }
    _valid = false;
    _ext = nullptr;
}

luisa::unique_ptr<compute::Command> NativeAttnBwd::build_forward(
    const compute::BufferView<float> &q, const compute::BufferView<float> &k,
    const compute::BufferView<float> &v, const compute::BufferView<float> &gate,
    const compute::BufferView<int32_t> &doc_ids, const compute::BufferView<float> &out,
    const compute::BufferView<float> &o_raw, const compute::BufferView<float> &lse,
    uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, float scale,
    uint32_t use_doc_ids, luisa::string *error) const noexcept {
    if (!_valid || !geometry_ok(tokens, q_heads, kv_heads)) {
        return validate(error, _valid, tokens, q_heads, kv_heads);
    }
    const auto tiles = (tokens + native_attn_tile - 1u) / native_attn_tile;
    if (!grid_ok(tiles, q_heads, native_attn_fwd_block)) { return fail(error, "CUDA FlashAttention forward grid overflow"); }
    auto launcher = _shaders[0].launcher();
    launcher.set_dynamic_shared_memory(native_attn_fwd_shared_bytes)
        .add_buffer_by_index(0u, q, Usage::READ).add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, v, Usage::READ).add_buffer_by_index(3u, gate, Usage::READ)
        .add_buffer_by_index(4u, doc_ids, Usage::READ).add_buffer_by_index(5u, out, Usage::READ_WRITE)
        .add_buffer_by_index(6u, o_raw, Usage::READ_WRITE).add_buffer_by_index(7u, lse, Usage::READ_WRITE)
        .add_uniform(tokens).add_uniform(q_heads).add_uniform(kv_heads)
        .add_uniform(scale).add_uniform(use_doc_ids);
    return std::move(launcher).build(make_uint3(tiles * native_attn_fwd_block, q_heads, 1u));
}

luisa::unique_ptr<compute::Command> NativeAttnBwd::build_dkdv(
    const compute::BufferView<float> &q, const compute::BufferView<float> &k,
    const compute::BufferView<float> &v, const compute::BufferView<float> &do_raw,
    const compute::BufferView<float> &lse, const compute::BufferView<int32_t> &doc_ids,
    const compute::BufferView<float> &row_d, const compute::BufferView<float> &dk,
    const compute::BufferView<float> &dv, uint32_t tokens, uint32_t q_heads,
    uint32_t kv_heads, float scale, uint32_t use_doc_ids, luisa::string *error) const noexcept {
    if (!_valid || !geometry_ok(tokens, q_heads, kv_heads)) {
        return validate(error, _valid, tokens, q_heads, kv_heads);
    }
    const auto tiles = (tokens + native_attn_dk_tile - 1u) / native_attn_dk_tile;
    if (!grid_ok(tiles, kv_heads, native_attn_dk_block)) { return fail(error, "CUDA FlashAttention dK/dV grid overflow"); }
    auto launcher = _shaders[1].launcher();
    launcher.set_dynamic_shared_memory(native_attn_dk_shared_bytes)
        .add_buffer_by_index(0u, q, Usage::READ).add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, v, Usage::READ).add_buffer_by_index(3u, do_raw, Usage::READ)
        .add_buffer_by_index(4u, lse, Usage::READ).add_buffer_by_index(5u, doc_ids, Usage::READ)
        .add_buffer_by_index(6u, row_d, Usage::READ).add_buffer_by_index(7u, dk, Usage::READ_WRITE)
        .add_buffer_by_index(8u, dv, Usage::READ_WRITE)
        .add_uniform(tokens).add_uniform(q_heads).add_uniform(kv_heads)
        .add_uniform(scale).add_uniform(use_doc_ids);
    return std::move(launcher).build(make_uint3(tiles * native_attn_dk_block, kv_heads, 1u));
}

luisa::unique_ptr<compute::Command> NativeAttnBwd::build_dq(
    const compute::BufferView<float> &q, const compute::BufferView<float> &k,
    const compute::BufferView<float> &v, const compute::BufferView<float> &do_raw,
    const compute::BufferView<float> &lse, const compute::BufferView<int32_t> &doc_ids,
    const compute::BufferView<float> &row_d, const compute::BufferView<float> &dq,
    uint32_t tokens, uint32_t q_heads, uint32_t kv_heads, float scale,
    uint32_t use_doc_ids, luisa::string *error) const noexcept {
    if (!_valid || !geometry_ok(tokens, q_heads, kv_heads)) {
        return validate(error, _valid, tokens, q_heads, kv_heads);
    }
    const auto tiles = (tokens + native_attn_tile - 1u) / native_attn_tile;
    if (!grid_ok(tiles, q_heads, native_attn_fwd_block)) { return fail(error, "CUDA FlashAttention dQ grid overflow"); }
    auto launcher = _shaders[2].launcher();
    launcher.set_dynamic_shared_memory(native_attn_dq_shared_bytes)
        .add_buffer_by_index(0u, q, Usage::READ).add_buffer_by_index(1u, k, Usage::READ)
        .add_buffer_by_index(2u, v, Usage::READ).add_buffer_by_index(3u, do_raw, Usage::READ)
        .add_buffer_by_index(4u, lse, Usage::READ).add_buffer_by_index(5u, doc_ids, Usage::READ)
        .add_buffer_by_index(6u, row_d, Usage::READ).add_buffer_by_index(7u, dq, Usage::READ_WRITE)
        .add_uniform(tokens).add_uniform(q_heads).add_uniform(kv_heads)
        .add_uniform(scale).add_uniform(use_doc_ids);
    return std::move(launcher).build(make_uint3(tiles * native_attn_fwd_block, q_heads, 1u));
}

}// namespace luisa::qwen::train::kernels
