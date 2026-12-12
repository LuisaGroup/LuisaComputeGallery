// Host-only unit test for lc-inference-common: the shared error contract
// (inference/common/status.h), the checked 64-bit arithmetic
// (inference/common/checked_math.h), the numeric codecs / packed weight storage
// ABI (inference/common/dtypes.h) and the shared host sampler
// (inference/common/sampling.h).
//
// NO device, NO backend and NO model weights are needed: the target links
// lc-inference-common and nothing from any model library, which is exactly the
// property the refactor is supposed to guarantee (the common layer is an
// independent static target). Run it with
//
//     xmake run test_inference_common
#include "ut/ut.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>

#include "inference/common/checked_math.h"
#include "inference/common/dtypes.h"
#include "inference/common/host_core.h"
#include "inference/common/sampling.h"
#include "inference/common/status.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa::inference;

namespace {

[[nodiscard]] luisa::vector<float> ramp(uint64_t count, float scale) {
    luisa::vector<float> v(count);
    for (uint64_t i = 0; i < count; i++) {
        v[i] = scale * static_cast<float>(static_cast<int64_t>(i % 31) - 15) / 15.0f;
    }
    return v;
}

}// namespace

int main(int, char **) {
    "status_contract"_test = [] {
        auto ok = Status::success();
        expect(ok.ok());
        expect(ok.code == StatusCode::ok);
        expect(luisa::string_view{status_code_name(StatusCode::ok)} == "ok");

        auto bad = Status::error(StatusCode::invalid_argument, "bad argument", "options.k");
        expect(!bad.ok());
        expect(bad.message == "bad argument");
        expect(bad.detail == "options.k");
        expect(luisa::string_view{status_code_name(bad.code)} == "invalid_argument");

        // every enumerator has a stable name (never asserts, never "unknown")
        for (auto code : {StatusCode::ok, StatusCode::invalid_argument, StatusCode::unsupported,
                          StatusCode::unvalidated, StatusCode::not_found, StatusCode::io_error,
                          StatusCode::out_of_memory, StatusCode::cancelled, StatusCode::timeout,
                          StatusCode::internal_error}) {
            expect(luisa::string_view{status_code_name(code)} != "unknown");
        }

        auto good = Result<uint32_t>::success(7u);
        expect(good.ok());
        expect(good.value.value() == 7u);
        auto failed = Result<uint32_t>::failure(StatusCode::unsupported, "no path", "gemm");
        expect(!failed.ok());
        expect(!failed.value.has_value());
        expect(failed.status.code == StatusCode::unsupported);
    };

    "checked_math"_test = [] {
        uint64_t out = 0;
        expect(checked_add(2u, 3u, out));
        expect(out == 5u);
        expect(!checked_add(UINT64_MAX, 1u, out));
        expect(out == 5u);// untouched on failure

        expect(checked_mul(6u, 7u, out));
        expect(out == 42u);
        expect(!checked_mul(UINT64_MAX, 2u, out));

        expect(checked_align_up(5u, 4u, out));
        expect(out == 8u);
        expect(checked_align_up(8u, 4u, out));
        expect(out == 8u);
        expect(!checked_align_up(1u, 3u, out));// not a power of two
        expect(!checked_align_up(UINT64_MAX, 2u, out));

        const uint64_t dims[] = {3u, 4u, 5u};
        expect(checked_element_count(luisa::span<const uint64_t>{dims, 3u}, out));
        expect(out == 60u);
        expect(checked_element_count(luisa::span<const uint64_t>{}, out));
        expect(out == 1u);
        const uint64_t huge[] = {UINT64_MAX, 2u};
        expect(!checked_element_count(luisa::span<const uint64_t>{huge, 2u}, out));
    };

    "codecs"_test = [] {
        // BF16 is a truncated FP32 with RNE; 1.0f is exact in both formats.
        expect(bf16_to_f32(f32_to_bf16(1.0f)) == 1.0f);
        expect(bf16_to_f32(f32_to_bf16(-2.5f)) == -2.5f);
        // FP16 round-trips exactly for values that are representable.
        expect(fp16_to_f32(f32_to_fp16(0.5f)) == 0.5f);
        expect(fp16_to_f32(f32_to_fp16(-448.0f)) == -448.0f);
        // FP8 E4M3FN: 448 is the largest finite magnitude, 0x7f the only NaN.
        expect(fp8_e4m3_to_f32(0x7eu) == 448.0f);
        expect(std::isnan(fp8_e4m3_to_f32(kFp8E4M3Nan)));
        expect(f32_to_fp8_e4m3(448.0f) == 0x7eu);
        expect(f32_to_fp8_e4m3(1.0f) == 0x38u);
        expect(std::isnan(fp8_e4m3_to_f32(f32_to_fp8_e4m3(std::nanf("")))));
        // W4 sign extension: ((code ^ 8) - 8), range [-8, 7].
        // value = ((code ^ 8) - 8): code 0 -> 0, code 8 -> -8, code 7 -> 7
        expect(w4_code_to_f32(0u) == 0.0f);
        expect(w4_code_to_f32(7u) == 7.0f);
        expect(w4_code_to_f32(8u) == -8.0f);
        expect(w4_code_to_f32(15u) == -1.0f);
    };

    "q8_0_abi"_test = [] {
        // Two whole Q8_0 blocks (32 codes each) with an exact FP16 scale of 1.0.
        constexpr uint64_t elements = 64u;
        constexpr uint64_t blocks = elements / kQ8_0BlockSize;
        luisa::vector<std::byte> payload(static_cast<size_t>(blocks * kQ8_0BlockBytes));
        for (uint64_t b = 0; b < blocks; b++) {
            // FP16 1.0 == 0x3c00, little endian
            payload[b * kQ8_0BlockBytes + 0] = std::byte{0x00};
            payload[b * kQ8_0BlockBytes + 1] = std::byte{0x3c};
            for (uint64_t i = 0; i < kQ8_0BlockSize; i++) {
                // codes -16 .. +15, exact in int8
                payload[b * kQ8_0BlockBytes + 2 + i] = static_cast<std::byte>(static_cast<int8_t>(i) - 16);
            }
        }
        luisa::vector<uint32_t> words(elements / 4u);
        luisa::vector<float> scales(blocks);
        auto status = pack_q8_0_blocks(luisa::span<const std::byte>{payload.data(), payload.size()},
                                       elements,
                                       luisa::span<uint32_t>{words.data(), words.size()},
                                       luisa::span<float>{scales.data(), scales.size()});
        expect(status.ok()) << status.message.c_str();
        expect(scales[0] == 1.0f);
        expect(scales[1] == 1.0f);

        luisa::vector<float> out(elements);
        auto back = dequantize_q8_0_matrix(luisa::span<const uint32_t>{words.data(), words.size()},
                                           luisa::span<const float>{scales.data(), scales.size()},
                                           elements, 1u,
                                           luisa::span<float>{out.data(), out.size()});
        expect(back.ok()) << back.message.c_str();
        for (uint64_t i = 0; i < elements; i++) {
            const auto expected = static_cast<float>(static_cast<int64_t>(i % kQ8_0BlockSize) - 16);
            expect(out[i] == expected);
        }

        // wrong geometry fails closed
        luisa::vector<float> bad_scales(blocks - 1u);
        auto bad = pack_q8_0_blocks(luisa::span<const std::byte>{payload.data(), payload.size()},
                                    elements,
                                    luisa::span<uint32_t>{words.data(), words.size()},
                                    luisa::span<float>{bad_scales.data(), bad_scales.size()});
        expect(!bad.ok());
        expect(bad.code == StatusCode::invalid_argument);
    };

    "w4_abi"_test = [] {
        constexpr uint64_t k = 128u;
        constexpr uint64_t n = 3u;
        auto values = ramp(k * n, 1.0f);
        W4ClipSearchConfig cfg{};// group 128, [0.85, 1.0], 31 steps
        expect(cfg.validate().ok());
        luisa::vector<uint32_t> words(k * n / kW4CodesPerWord);
        luisa::vector<float> scales(n * (k / cfg.group));
        W4PackStats stats{};
        auto status = pack_w4_matrix(luisa::span<const float>{values.data(), values.size()}, k, n, cfg,
                                     luisa::span<uint32_t>{words.data(), words.size()},
                                     luisa::span<float>{scales.data(), scales.size()}, &stats);
        expect(status.ok()) << status.message.c_str();
        expect(stats.groups == n);
        // the clipping search never does worse than plain round-to-nearest
        expect(stats.mse <= stats.rtn_mse + 1e-12);

        luisa::vector<float> out(k * n);
        auto back = dequantize_w4_matrix(luisa::span<const uint32_t>{words.data(), words.size()},
                                         luisa::span<const float>{scales.data(), scales.size()},
                                         k, n, cfg.group,
                                         luisa::span<float>{out.data(), out.size()});
        expect(back.ok()) << back.message.c_str();
        // W4 is a 4-bit format: 1 LSB of a group scale is the worst-case error.
        double max_error = 0.0;
        for (size_t i = 0; i < out.size(); i++) {
            max_error = std::max(max_error, std::fabs(static_cast<double>(out[i] - values[i])));
        }
        const auto scale = std::fabs(static_cast<double>(scales[0]));
        expect(max_error <= scale * 0.5 + 1e-6);

        // geometry is fail-closed
        expect(!validate_w4_geometry(0u, 128u).ok());
        expect(!validate_w4_geometry(96u, 128u).ok());// 96 % 128 != 0
        expect(!validate_w4_geometry(128u, 100u).ok());// group not in {32, 64, 128}
        expect(validate_w4_geometry(128u, 32u).ok());
        auto bad_cfg = W4ClipSearchConfig{};
        bad_cfg.steps = 1u;
        expect(!bad_cfg.validate().ok());
    };

    "weight_storage_classification"_test = [] {
        const uint64_t vector_dims[] = {2560u};
        auto dense = classify_weight_storage("blk.0.attn_norm.weight", 30u,
                                             luisa::span<const uint64_t>{vector_dims, 1u}, false);
        expect(dense.ok());
        expect(dense.value.value() == WeightStorage::f32_dense);

        const uint64_t matrix_dims[] = {2560u, 9216u};
        auto bf16 = classify_weight_storage("blk.0.ffn_gate.weight", 30u,
                                           luisa::span<const uint64_t>{matrix_dims, 2u}, false);
        expect(bf16.ok());
        expect(bf16.value.value() == WeightStorage::bf16_packed);
        auto fp8 = classify_weight_storage("blk.0.ffn_gate.weight", 30u,
                                          luisa::span<const uint64_t>{matrix_dims, 2u}, true);
        expect(fp8.ok());
        expect(fp8.value.value() == WeightStorage::fp8_packed);
        // FP8 and native Q8_0 are mutually exclusive request flags
        auto both = classify_weight_storage("blk.0.ffn_gate.weight", 30u,
                                            luisa::span<const uint64_t>{matrix_dims, 2u}, true, true);
        expect(!both.ok());
        expect(luisa::string_view{weight_storage_name(WeightStorage::w4_packed)} == "w4_packed");
    };

    "sampler"_test = [] {
        const float logits[] = {0.5f, 2.0f, 2.0f, -1.0f};
        auto argmax = qwen_argmax(luisa::span<const float>{logits, 4u});
        expect(argmax.ok());
        expect(argmax.value.value() == 1u);// lowest index on ties

        auto empty = qwen_argmax(luisa::span<const float>{});
        expect(!empty.ok());
        expect(empty.status.code == StatusCode::invalid_argument);

        QwenSampleOptions greedy{};
        expect(validate_qwen_sample_options(greedy).ok());
        auto token = qwen_sample(luisa::span<const float>{logits, 4u}, greedy, 0u);
        expect(token.ok());
        expect(token.value.value() == 1u);// temperature 0 is the exact argmax path

        QwenSampleOptions hot{};
        hot.temperature = 1.0f;
        hot.seed = 0x1234u;
        expect(validate_qwen_sample_options(hot).ok());
        auto drawn = qwen_sample(luisa::span<const float>{logits, 4u}, hot, 7u);
        expect(drawn.ok());
        expect(drawn.value.value() < 4u);
        // the draw is counter-based: same (seed, draw_index) -> same token
        auto again = qwen_sample(luisa::span<const float>{logits, 4u}, hot, 7u);
        expect(again.ok());
        expect(again.value.value() == drawn.value.value());

        QwenSampleOptions bad{};
        bad.temperature = -1.0f;
        expect(!validate_qwen_sample_options(bad).ok());
        bad.temperature = 1.0f;
        bad.top_p = 0.0f;
        expect(!validate_qwen_sample_options(bad).ok());
        bad.top_p = 1.0f;
        bad.min_p = 2.0f;
        expect(!validate_qwen_sample_options(bad).ok());
    };

    return 0;
}