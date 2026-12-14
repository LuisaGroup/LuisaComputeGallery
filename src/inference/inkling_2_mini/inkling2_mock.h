#pragma once
// Inkling-2-Mini -- deterministic mock checkpoints and the procedural
// full-scale performance-weight provider.
//
// Requirement 2 of the request: the real weights are not downloaded yet, so the
// engine must be runnable without them, to exercise the inference STRUCTURE, the
// kernels and the offload machinery (not the arithmetic of the real model).
//
// Two providers exist:
//  * Inkling2MockCheckpoint -- small deterministic F32 master weights for
//    mock_small / mock_offload_stress. They are consumed by the engine (packed
//    into the device ABI) AND by the FP64 reference session, so the engine's
//    numerics can be proven against an independent oracle.
//  * Inkling2PerfMockProvider -- the canonical 24L/48-visit/128-expert geometry
//    synthesized procedurally straight into the requested packed format, in
//    bounded row chunks, plus one pooled packed expert-prototype blob that backs
//    every lazy MoE factory. Host RAM stays bounded (< ~200 MiB plus the packed
//    persistent tensors being uploaded) while every GPU kernel, every router D2H
//    sync, every cache miss and every LRU eviction is real.
//
// All generation is a deterministic function of (seed, role, layer, element), so
// two runs produce byte-identical weights and reproducible benchmarks.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_model.h"

namespace luisa::inkling2
{

struct Inkling2MockConfig
{
    uint64_t seed{0x1E1E2B1A5EEDull};
    Inkling2MockRouterPattern router_pattern{Inkling2MockRouterPattern::natural};
    // Whether the checkpoint carries blk.*.exp_probs_b.bias (use_gate_bias).
    bool expert_bias{true};
};

// Dense F32 master weights of one deterministic mock checkpoint.
class Inkling2MockCheckpoint
{
public:
    static Result<Inkling2MockCheckpoint> generate(const Inkling2Geometry &geometry,
                                                   const Inkling2MockConfig &config = Inkling2MockConfig{}) noexcept;
    [[nodiscard]] const Inkling2MockConfig &config() const noexcept { return _config; }

    [[nodiscard]] const Inkling2Geometry &geometry() const noexcept { return _weights.geometry; }
    [[nodiscard]] const Inkling2HostWeights &weights() const noexcept { return _weights; }
    [[nodiscard]] Inkling2HostWeights &mutable_weights() noexcept { return _weights; }
    [[nodiscard]] bool has_expert_bias() const noexcept { return _weights.has_expert_bias; }
    // Order-independent fingerprint of every generated value (a test can compare
    // two generations instead of trusting "deterministic").
    [[nodiscard]] uint64_t fingerprint() const noexcept { return _fingerprint; }

    // Write a valid mainline inkling2_loop GGUF v3 file (F32 or BF16 payloads) so
    // the real loader path (manifest validation, row-range expert reads) is
    // exercised without any external download.
    [[nodiscard]] Status write_gguf(const luisa::filesystem::path &path, bool use_bf16 = false) const;

private:
    Inkling2HostWeights _weights;
    Inkling2MockConfig _config{};
    uint64_t _fingerprint{0u};
};

// Procedural weight provider for --mock-perf (canonical geometry, bounded RAM).
class Inkling2PerfMockProvider
{
public:
    struct Deleter
    {
        void operator()(Inkling2PerfMockProvider *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<Inkling2PerfMockProvider, Deleter>;

    [[nodiscard]] static Result<Ptr> create(const Inkling2Geometry &geometry,
                                            const Inkling2MockConfig &config,
                                            Inkling2WeightFormat format, uint32_t w4_group) noexcept;
    ~Inkling2PerfMockProvider() noexcept = default;
    Inkling2PerfMockProvider(const Inkling2PerfMockProvider &) = delete;
    Inkling2PerfMockProvider &operator=(const Inkling2PerfMockProvider &) = delete;

    [[nodiscard]] const Inkling2Geometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] Inkling2WeightFormat format() const noexcept { return _format; }
    [[nodiscard]] uint32_t w4_group() const noexcept { return _w4_group; }
    [[nodiscard]] const Inkling2ExpertLayout &expert_layout() const noexcept { return _expert_layout; }

    // Packed persistent tensor in the engine ABI (words + FP32 scales).
    // When `override_format` is provided (e.g. BF16 fallback for narrow-K
    // loop control matrices where K < w4_group), packs using that format.
    [[nodiscard]] Result<Inkling2PackedHostTensor> packed_persistent(
        Inkling2TensorRole role, uint32_t layer,
        Inkling2WeightFormat override_format, uint32_t override_group) const noexcept;
    [[nodiscard]] Result<Inkling2PackedHostTensor> packed_persistent(Inkling2TensorRole role,
                                                                    uint32_t layer) const noexcept
    {
        return packed_persistent(role, layer, _format, _w4_group);
    }
    // Dense FP32 persistent tensor (norms, clips, convolutions, queries, bias).
    [[nodiscard]] Result<luisa::vector<float>> dense_persistent(Inkling2TensorRole role,
                                                               uint32_t layer) const noexcept;
    // One expert blob in the atomic layout, derived from the pooled packed
    // prototype (a per-(layer, expert) tag makes the bytes distinct).
    [[nodiscard]] Result<luisa::vector<std::byte>> expert_blob(uint32_t layer, uint32_t expert) const noexcept;
    // Bytes of the pooled prototype pool (reported so the RAM claim is measured).
    [[nodiscard]] uint64_t prototype_bytes() const noexcept { return _prototype.size(); }

private:
    Inkling2PerfMockProvider() noexcept = default;

    Inkling2Geometry _geometry{};
    Inkling2MockConfig _config{};
    Inkling2WeightFormat _format{Inkling2WeightFormat::bf16};
    uint32_t _w4_group{64u};
    Inkling2ExpertLayout _expert_layout{};
    // Packed prototype expert blob (expert 0 of layer 0 shape).
    luisa::vector<std::byte> _prototype{};
};

// Fill `out` ([rows, cols] row-major F32) with the deterministic mock value of
// (role, layer). Exposed for the provider, the reference session tests and tools.
// `row0` selects the first global row of the [rows_total, cols] tensor, so a
// caller can synthesize a bounded row chunk at a time.
void inkling2_mock_fill_persistent(Inkling2TensorRole role, uint32_t layer,
                                   const Inkling2Geometry &geometry, const Inkling2MockConfig &config,
                                   uint32_t rows_total, uint32_t row0, uint32_t row_count,
                                   uint32_t cols, float *out) noexcept;
void inkling2_mock_fill_expert(uint32_t layer, uint32_t expert, bool gate_up,
                               const Inkling2Geometry &geometry, const Inkling2MockConfig &config,
                               float *out) noexcept;

}// namespace luisa::inkling2
