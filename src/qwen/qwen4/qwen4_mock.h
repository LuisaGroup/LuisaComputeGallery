#pragma once
// Qwen4-35B-A3B engine layer -- deterministic mock checkpoint generator
// (Plan 01). Host-only: no DSL/runtime device includes.
//
// Qwen4MockCheckpoint generates a complete, well-conditioned synthetic
// checkpoint from a scaled Qwen4Geometry with a SplitMix64 stream:
//  - FP32 master weights for every persistent tensor (indexed by (role, layer))
//    and every routed MoE expert (gate/up/down);
//  - the raw encoded PLE table bytes in one of the four Engram formats plus
//    their exact FP32 dequantization (the reference every reader is tested
//    against);
//  - the deterministic Qwen4PleHashParams of the geometry.
//
// Initialization is deterministic and well-conditioned: matrices are uniform
// in +/- 0.5/sqrt(K) (finite, well-spread logits and non-trivial router
// diversity), norm weights are small in [-0.1, 0.1] (one_plus_w) or in
// [0.9, 1.1] (direct), gdn_a_log in [-1.5, -0.5], gdn_dt_bias in [-0.5, 0.5].
//
// write_gguf_split() writes a valid two-file GGUF v3 checkpoint (split 1:
// trunk + optional MTP tensors, BF16 matrices / F32 1-D+conv, all qwen4.*
// geometry & hash metadata, split.no=0/split.count=2; split 2: ONLY
// per_layer_token_embd.weight in the generated PLE format, split.no=1/
// split.count=2). write_standalone_ple_gguf() writes a standalone table file
// for --ple testing.

#include <cstdint>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "qwen4/qwen4_common.h"
#include "qwen4/qwen4_model.h"

namespace luisa::qwen4 {

class Qwen4MockCheckpoint {
public:
    // One persistent FP32 tensor (rows x cols; 1-D/conv stored flat).
    struct MockTensor {
        Qwen4TensorRole role{Qwen4TensorRole::token_embd};
        uint32_t layer{kQwen4GlobalLayer};
        uint64_t rows{0};
        uint64_t cols{0};
        luisa::vector<float> values;
    };
    // One routed expert's three FP32 matrices.
    struct MockExpert {
        uint32_t layer{0};
        uint32_t expert_id{0};
        bool is_mtp{false};
        luisa::vector<float> gate;// [moe_intermediate, H]
        luisa::vector<float> up;  // [moe_intermediate, H]
        luisa::vector<float> down;// [H, moe_intermediate]
    };

    Qwen4Geometry geometry{};
    Qwen4PleHashParams hash_params{};
    Qwen4NormConvention norm_convention{Qwen4NormConvention::one_plus_w};
    Qwen4PleFormat ple_format{Qwen4PleFormat::bf16};
    bool has_mtp{false};
    luisa::vector<MockTensor> persistent;
    luisa::vector<MockExpert> experts;
    luisa::vector<std::byte> ple_table_bytes;// encoded in ple_format
    luisa::vector<float> ple_table_f32;      // exact dequantization of the bytes

    // Generate a full mock checkpoint. Fails closed when the geometry is
    // invalid or the checkpoint would exceed the fixture size cap (the mock
    // is a fixture generator, never a 60 GiB canonical materialization).
    [[nodiscard]] static Result<Qwen4MockCheckpoint>
    generate(const Qwen4Geometry &geom, uint64_t seed = 0x5157454E34ull,
             Qwen4PleFormat ple_format = Qwen4PleFormat::bf16,
             Qwen4NormConvention norm_conv = Qwen4NormConvention::one_plus_w) noexcept;

    [[nodiscard]] const MockTensor *find(Qwen4TensorRole role,
                                         uint32_t layer = kQwen4GlobalLayer) const noexcept;
    [[nodiscard]] const MockExpert *find_expert(uint32_t layer, bool is_mtp,
                                                uint32_t expert_id) const noexcept;

    // Write <prefix>-00001-of-00002.gguf and <prefix>-00002-of-00002.gguf into
    // `dir`. The output paths are reported through the out params when given.
    [[nodiscard]] Status write_gguf_split(const luisa::filesystem::path &dir,
                                          luisa::string_view prefix,
                                          luisa::filesystem::path *out_split1 = nullptr,
                                          luisa::filesystem::path *out_split2 = nullptr) const noexcept;
    // Write a standalone single-tensor table file for --ple testing.
    [[nodiscard]] Status write_standalone_ple_gguf(const luisa::filesystem::path &path,
                                                   Qwen4PleFormat fmt) const noexcept;

    // Standalone table bytes in `fmt` (encoded from the FP32 reference).
    [[nodiscard]] Result<luisa::vector<std::byte>> encode_ple_table(Qwen4PleFormat fmt) const noexcept;
};

}// namespace luisa::qwen4
