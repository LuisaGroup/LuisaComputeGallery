#pragma once
// Inkling-2-Mini DSpark drafter -- device inference engine.
//
// Owns the packed BF16/Q8_0 weight buffers, the borrowed embedding/LM-head
// tables, the linear KV caches and the activation scratch, and executes the
// drafter forward with the shared packed kernels plus DsparkOps:
//
//   inject(features)   per-layer ctx mix / encoder -> K/V ctx projections ->
//                      head norm -> RoPE -> KV append (+ f_rnn / hidden state)
//   draft_block(anchor, drafts)
//                      [normed anchor embd | mask rows] -> 3 transformer
//                      layers (block-uniform iSWA attention) -> output norm ->
//                      LM head -> Markov GRU chain (device-side greedy argmax
//                      per position, host reads the ids back)
//
// BF16 checkpoints are packed bit-exactly; Q8_0 checkpoints keep their stored
// codes and block scales EXACTLY (no requantization). Requesting a format that
// differs from the stored one re-quantizes deterministically (RTN) and is
// reported through info().
//
// Library code never throws and never uses RTTI.
#include <cstdint>

#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/inkling_2_mini/inkling2_common.h"
#include "inference/inkling_2_mini/inkling2_dsl_ops.h"
#include "inference/inkling_2_mini/inkling2_dspark_model.h"
#include "inference/inkling_2_mini/inkling2_dspark_ops.h"
#include "inference/inkling_2_mini/inkling2_dspark_reference.h"

namespace luisa::inkling2
{

struct DsparkEngineOptions
{
    // Storage format of the packed projections. bf16 keeps BF16 sources
    // bit-exact; q8_0 keeps Q8_0 sources bit-exact; a mismatch requantizes.
    Inkling2WeightFormat format{Inkling2WeightFormat::bf16};
    uint32_t max_context{2048u};
    // Real GGUF sources: preserve each tensor's native BF16 vs Q8_0 storage
    // instead of forcing one uniform format through a lossy RTN requantization
    // (dspark-Inkling-2-Mini-Q8_0.gguf mixes 27 Q8_0 projections with BF16
    // joint_proj/markov_w1/markov_w2). Host-weight callers ignore this flag.
    bool preserve_native_format{true};
    [[nodiscard]] Status validate() const noexcept;
};

// Packed borrowed token_embd / output tables (BF16/Q8_0/FP8/W4 packed ABI),
// e.g. the Inkling2WeightStore persistent views. Borrowing avoids the duplicate
// 2 * [vocab_padded, H] FP32 copy (~3.7 GB at the canonical vocabulary).
struct DsparkPackedTable
{
    compute::BufferView<uint32_t> words{};
    compute::BufferView<float> scales{};
    Inkling2WeightFormat storage{Inkling2WeightFormat::bf16};
    uint32_t group{0u};
    uint32_t rows{0u};
    uint32_t cols{0u};
    [[nodiscard]] bool valid() const noexcept
    {
        return static_cast<bool>(words) && rows != 0u && cols != 0u;
    }
};

struct DsparkPackedBorrowedTables
{
    DsparkPackedTable token_embd{};// [vocab_padded, H]
    DsparkPackedTable output{};    // [vocab_padded, H]
};

struct DsparkEngineInfo
{
    Inkling2WeightFormat weight_format{Inkling2WeightFormat::bf16};
    uint32_t max_context{0u};
    uint64_t weight_bytes{0u};
    uint64_t table_bytes{0u};
    uint64_t kv_bytes{0u};
    uint64_t activation_bytes{0u};
    bool requantized{false};
    bool mixed_precision{false};
    luisa::string weight_source{};
};

class DsparkEngine
{
public:
    struct Deleter
    {
        void operator()(DsparkEngine *p) const noexcept { luisa::delete_with_allocator(p); }
    };
    using Ptr = luisa::unique_ptr<DsparkEngine, Deleter>;

    // `model` and `tables` must outlive the engine.
    [[nodiscard]] static Result<Ptr> create(compute::Device &device, compute::Stream &stream,
                                            const DsparkModel &model,
                                            const DsparkBorrowedTables &tables,
                                            const DsparkEngineOptions &options) noexcept;
    // Packed borrowed tables variant: the engine reads the embedding/LM-head
    // views directly and allocates no FP32 table copy. `tables` must outlive
    // the engine.
    [[nodiscard]] static Result<Ptr> create_with_packed_tables(
        compute::Device &device, compute::Stream &stream, const DsparkModel &model,
        const DsparkPackedBorrowedTables &tables, const DsparkEngineOptions &options) noexcept;
    // Same pipeline over dense host weights (unit tests / mock checkpoints).
    [[nodiscard]] static Result<Ptr> create_from_host(compute::Device &device,
                                                      compute::Stream &stream,
                                                      const DsparkHostWeights &weights,
                                                      const DsparkBorrowedTables &tables,
                                                      const DsparkEngineOptions &options) noexcept;
    [[nodiscard]] static Result<Ptr> create_from_host_with_packed_tables(
        compute::Device &device, compute::Stream &stream, const DsparkHostWeights &weights,
        const DsparkPackedBorrowedTables &tables, const DsparkEngineOptions &options) noexcept;
    ~DsparkEngine() noexcept = default;

    [[nodiscard]] Status reset() noexcept;
    // features: [tokens, num_taps, H].
    [[nodiscard]] Status inject(luisa::span<const float> features, uint32_t tokens) noexcept;
    // Greedy Markov block draft; final logits over [0, vocab) when requested.
    [[nodiscard]] Status draft_block(uint32_t anchor_token, uint32_t drafts,
                                     luisa::vector<uint32_t> &tokens_out,
                                     luisa::vector<float> *final_logits_out) noexcept;
    // Base logits of the anchor slot of the last draft_block call.
    [[nodiscard]] Status anchor_logits(luisa::vector<float> &out) noexcept;

    [[nodiscard]] uint32_t position() const noexcept { return _position; }
    [[nodiscard]] uint32_t max_context() const noexcept { return _options.max_context; }
    [[nodiscard]] const DsparkGeometry &geometry() const noexcept { return _geometry; }
    [[nodiscard]] const DsparkEngineInfo &info() const noexcept { return _info; }

private:
    // Exact stored GGUF payload bytes per packed tensor slot (BF16/Q8_0 only),
    // with the explicit GGUF tensor type (never inferred from the byte size).
    struct ExactSource
    {
        luisa::vector<std::byte> bytes{};
        uint32_t gguf_type{0u};
    };
    using ExactSources = luisa::unordered_map<size_t, ExactSource>;

    struct DeviceTensor
    {
        compute::Buffer<uint32_t> words{};
        compute::Buffer<float> scales{};
        compute::Buffer<float> f32{};
        uint32_t rows{0u};
        uint32_t cols{0u};
        bool dense{false};
        Inkling2WeightFormat storage{Inkling2WeightFormat::bf16};
        [[nodiscard]] bool valid() const noexcept { return dense ? static_cast<bool>(f32) : static_cast<bool>(words); }
    };

    DsparkEngine(compute::Device &device, compute::Stream &stream) noexcept;
    [[nodiscard]] static Result<Ptr> create_impl(compute::Device &device, compute::Stream &stream,
                                                 const DsparkHostWeights &weights,
                                                 const DsparkBorrowedTables *tables,
                                                 const DsparkPackedBorrowedTables *packed_tables,
                                                 const DsparkEngineOptions &options,
                                                 luisa::string source,
                                                 const ExactSources *exact) noexcept;
    [[nodiscard]] static Status pack_tensor(DsparkRole role, uint32_t rows, uint32_t cols,
                                            const float *values,
                                            const luisa::vector<std::byte> *raw,
                                            uint32_t raw_type, Inkling2WeightFormat storage,
                                            luisa::vector<uint32_t> &words,
                                            luisa::vector<float> &scales) noexcept;
    [[nodiscard]] Status upload_weights(const DsparkHostWeights &weights,
                                        const ExactSources *exact) noexcept;
    [[nodiscard]] Status allocate_state() noexcept;
    [[nodiscard]] const DeviceTensor *tensor(DsparkRole role, uint32_t layer) const noexcept;
    [[nodiscard]] Status project(DsparkRole role, uint32_t layer, compute::BufferView<float> x,
                                 compute::BufferView<float> y, uint32_t rows) noexcept;
    [[nodiscard]] Status dense_matmul(compute::CommandList &cmd, compute::BufferView<float> x,
                                      compute::BufferView<float> w, compute::BufferView<float> y,
                                      uint32_t rows, uint32_t outputs, uint32_t contraction) noexcept;
    void host_fuse_mix(const float *feats, uint32_t tokens, uint32_t row,
                       const float *norm_weight, float *out) const noexcept;
    [[nodiscard]] Status commit_and_wait() noexcept;
    [[nodiscard]] Status submit() noexcept;
    [[nodiscard]] Status err_missing(DsparkRole role, uint32_t layer) const noexcept;

    compute::Device *_device{nullptr};
    compute::Stream *_stream{nullptr};
    DsparkGeometry _geometry{};
    DsparkEngineOptions _options{};
    DsparkEngineInfo _info{};
    Inkling2DslOps::Ptr _shared_ops;
    DsparkOps::Ptr _ops;
    compute::CommandList _cmd{};
    uint32_t _position{0u};

    // persistent[role * (L + 1) + slot]
    luisa::vector<DeviceTensor> _weights;
    compute::Buffer<float> _mask_embd{};   // [mask_rows, H] dense
    bool _packed_tables{false};
    DsparkPackedTable _borrowed_token_embd{};// borrowed packed views (no copy)
    DsparkPackedTable _borrowed_output{};
    compute::Buffer<float> _token_embd{};  // [vocab_padded, H] borrowed F32
    compute::Buffer<float> _output{};      // [vocab_padded, H] borrowed LM head F32
    compute::Buffer<float> _dummy{};
    compute::Buffer<uint32_t> _dummy_u32{};
    compute::Buffer<uint32_t> _ids{};      // [1] anchor id upload / argmax result
    compute::Buffer<uint32_t> _argmax_partial_idx{};
    compute::Buffer<float> _argmax_partial_val{};
    compute::Buffer<uint32_t> _argmax_invalid{};
    compute::Buffer<uint32_t> _argmax_history{};

    // KV caches [L][max_context * kv_dim]
    luisa::vector<compute::Buffer<float>> _k_cache;
    luisa::vector<compute::Buffer<float>> _v_cache;
    compute::Buffer<float> _context_state{};// [H] f_rnn / [R] unsloth hidden

    // activations (block_size rows unless noted)
    compute::Buffer<float> _feats{};    // [inject_chunk, taps, H]
    compute::Buffer<float> _mix{};      // [inject_chunk, H]
    compute::Buffer<float> _cur{};      // [B, H]
    compute::Buffer<float> _norm{};     // [B, H]
    compute::Buffer<float> _q{};        // [B, q_dim]
    compute::Buffer<float> _k{};        // [B, kv_dim]
    compute::Buffer<float> _v{};        // [B, kv_dim]
    compute::Buffer<float> _attn{};     // [B, q_dim]
    compute::Buffer<float> _res{};      // [B, H]
    compute::Buffer<float> _gate{};     // [B, F]
    compute::Buffer<float> _up{};       // [B, F]
    compute::Buffer<float> _act{};      // [B, F]
    compute::Buffer<float> _hidden{};   // [B, H]
    compute::Buffer<float> _base{};     // [B, vocab_padded] (LM-head rows)
    compute::Buffer<float> _state{};    // [R]
    compute::Buffer<float> _joint{};    // [joint_cols]
    compute::Buffer<float> _gru{};      // [3R]
    compute::Buffer<float> _markov{};   // [R]
    compute::Buffer<float> _col{};      // [vocab]
    compute::Buffer<float> _correction{};// [H] unsloth latent->hidden correction
    compute::Buffer<float> _bias_row{}; // [vocab] unsloth LM-head bias row
    compute::Buffer<float> _embd_row{}; // [H] anchor embedding scratch
    uint32_t _inject_chunk{0u};

    luisa::vector<float> _host_feats;
    luisa::vector<uint32_t> _host_ids;
    luisa::vector<float> _host_logits;
    // unsloth legacy encoder staging (host F32)
    luisa::vector<float> _host_fuse_weights;
    luisa::vector<float> _host_dnorm;
    mutable luisa::vector<float> _host_feats_scratch;

    // Host staging kept alive until the stream synchronize that completes the
    // initial weight uploads (async copy_from references these buffers).
    luisa::vector<luisa::vector<uint32_t>> _upload_words_staging;
    luisa::vector<luisa::vector<float>> _upload_scales_staging;

    compute::Shader2D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<float>,
                      uint32_t, uint32_t, uint32_t>
        _dense_gemv_shader;
    compute::Shader2D<compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<float>,
                      compute::Buffer<float>, uint32_t, uint32_t>
        _row_gather_bf16_shader;
    compute::Shader2D<compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, compute::Buffer<float>,
                      compute::Buffer<float>, uint32_t, uint32_t>
        _row_gather_q8_shader;
    compute::Shader1D<compute::Buffer<float>, compute::Buffer<float>, compute::Buffer<uint32_t>,
                      compute::Buffer<uint32_t>, uint32_t>
        _argmax_partial_shader;
    compute::Shader1D<compute::Buffer<float>, compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
                      compute::Buffer<uint32_t>, compute::Buffer<uint32_t>, uint32_t, uint32_t>
        _argmax_finish_shader;
};

}// namespace luisa::inkling2
