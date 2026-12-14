// Inkling-2-Mini DSpark drafter -- device engine implementation.
#include "inference/inkling_2_mini/inkling2_dspark_engine.h"

#include <cmath>
#include <cstring>

#include <luisa/dsl/sugar.h>

namespace luisa::inkling2
{

using namespace luisa::compute;

namespace
{


using KDsDenseGemv = compute::Kernel2D<void(compute::Buffer<float>, compute::Buffer<float>,
                                            compute::Buffer<float>, uint32_t, uint32_t, uint32_t)>;
using KDsRowGather = compute::Kernel2D<void(compute::Buffer<uint32_t>, compute::Buffer<uint32_t>,
                                            compute::Buffer<float>, compute::Buffer<float>,
                                            uint32_t, uint32_t)>;

[[nodiscard]] Status err(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

// Storage decision per tensor: q8_0 is used only when the requested format is
// q8_0 AND the contracted dimension is a whole number of 32-element blocks;
// everything else packs BF16 (bit-exact for BF16 sources).
[[nodiscard]] Inkling2WeightFormat resolve_storage(Inkling2WeightFormat requested,
                                                   uint32_t cols) noexcept
{
    if (requested == Inkling2WeightFormat::q8_0 && cols % 32u == 0u)
    {
        return Inkling2WeightFormat::q8_0;
    }
    return Inkling2WeightFormat::bf16;
}

// Dense-F32 GEMV: one warp per output row, y[m,n] = sum_k x[m,k]*W[n,k].
// Used for the borrowed LM head so its F32 values stay exact.
[[nodiscard]] KDsDenseGemv make_dense_gemv_kernel() noexcept
{
    KDsDenseGemv kernel = [](BufferFloat x, BufferFloat w, BufferFloat y, Var<uint> rows, Var<uint> outputs,
              Var<uint> contraction) noexcept {
        set_block_size(32u, 1u, 1u);
        set_warp_size(32u);
        set_name("dspark_dense_gemv");
        const auto linear = dispatch_y() * dispatch_size().x + dispatch_x();
        const auto item = linear / 32u;
        const auto lane = linear % 32u;
        $if (item < rows * outputs) {
            const auto m = item / outputs;
            const auto n = item % outputs;
            Var<float> acc = def(0.0f);
            $for (k, lane, contraction, 32u) {
                acc += x.read(m * contraction + k) * w.read(n * contraction + k);
            };
            acc = warp_active_sum(acc);
            $if (lane == 0u) { y.write(item, acc); };
        };
    };
    return kernel;
}

// Row gather from a PACKED weight table (markov_w1): decode one row exactly.
// bf16: 2 codes/word; q8_0: 4 int8 codes/word + one f32 scale per 32 elements.
[[nodiscard]] KDsRowGather make_packed_row_gather_kernel(bool q8) noexcept
{
    KDsRowGather kernel = [q8](BufferUInt ids, BufferUInt table, BufferFloat scales, BufferFloat out,
                Var<uint> cols, Var<uint> rows) noexcept {
        set_block_size(256u, 1u, 1u);
        set_name("dspark_packed_row_gather");
        const auto i = dispatch_y() * dispatch_size().x + dispatch_x();
        $if (i < cols) {
            const auto row = ids.read(0u);
            $if (row < rows) {
                $if (q8) {
                    const auto word = table.read(row * (cols / 4u) + i / 4u);
                    const auto code = (word >> ((i % 4u) * 8u)) & 0xFFu;
                    const auto scale = scales.read(row * (cols / 32u) + i / 32u);
                    out.write(i, cast<float>(cast<int>(code ^ 0x80u) - 128) * scale);
                } $else {
                    const auto word = table.read(row * (cols / 2u) + i / 2u);
                    const auto bits = ite(i % 2u == 0u, (word & 0xFFFFu) << 16u,
                                          word & 0xFFFF0000u);
                    out.write(i, as<float>(bits));
                };
            };
        };
    };
    return kernel;
}

[[nodiscard]] Result<std::pair<uint32_t, uint32_t>> plan_flat(uint64_t items, uint32_t block) noexcept
{
    using R = Result<std::pair<uint32_t, uint32_t>>;
    if (items == 0u) { return R::success({0u, 1u}); }
    if (items > 0xFFFFFFFFull)
    {
        return R::failure(err(StatusCode::out_of_memory, "dispatch exceeds the thread envelope"));
    }
    const uint64_t blocks = (items + block - 1u) / block;
    const uint64_t gx = blocks > 65535ull ? 65535ull : blocks;
    const uint64_t per_row = gx * block;
    uint64_t gy = (items + per_row - 1u) / per_row;
    if (gy == 0u) { gy = 1u; }
    if (gy > 0xFFFFFFFFull)
    {
        return R::failure(err(StatusCode::out_of_memory, "dispatch exceeds the grid envelope"));
    }
    return R::success({static_cast<uint32_t>(gx * block), static_cast<uint32_t>(gy)});
}

}// namespace

Status DsparkEngineOptions::validate() const noexcept
{
    if (max_context == 0u)
    {
        return err(StatusCode::invalid_argument, "max_context must be positive");
    }
    if (format != Inkling2WeightFormat::bf16 && format != Inkling2WeightFormat::q8_0)
    {
        return err(StatusCode::unsupported,
                   "the DSpark engine stores projections as bf16 or q8_0 only");
    }
    return Status::success();
}

DsparkEngine::DsparkEngine(compute::Device &device, compute::Stream &stream) noexcept
    : _device{&device}, _stream{&stream}
{
}

Result<DsparkEngine::Ptr> DsparkEngine::create(compute::Device &device, compute::Stream &stream,
                                               const DsparkModel &model,
                                               const DsparkBorrowedTables &tables,
                                               const DsparkEngineOptions &options) noexcept
{
    using R = Result<Ptr>;
    auto weights = const_cast<DsparkModel &>(model).read_host_weights();
    if (!weights.ok()) { return R::failure(weights.status); }
    // Stage the exact stored bytes of every projection so Q8_0 sources keep
    // their codes and block scales BIT-EXACTLY (no decode/requantize round trip).
    DsparkEngine::ExactSources exact;
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        if (dspark_role_is_dense_f32(role) || role == DsparkRole::mask_embd) { continue; }
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? model.geometry().num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            const auto *info = model.tensor(role, s);
            if (info == nullptr) { continue; }
            const auto type = static_cast<luisa::inference::GgufTensorType>(info->type);
            if (type != luisa::inference::GgufTensorType::bf16 &&
                type != luisa::inference::GgufTensorType::q8_0)
            {
                continue;
            }
            luisa::vector<std::byte> raw(static_cast<size_t>(info->data_size));
            if (auto st = const_cast<luisa::inference::GgufReader &>(model.gguf())
                              .read_tensor_bytes(*info, luisa::span<std::byte>{raw.data(), raw.size()});
                !st.ok())
            {
                return R::failure(st);
            }
            ExactSource source;
            source.gguf_type = info->type;
            source.bytes = std::move(raw);
            exact.emplace(static_cast<size_t>(r) * (model.geometry().num_layers + 1u) +
                              (per_layer ? s : model.geometry().num_layers),
                          std::move(source));
        }
    }
    return create_impl(device, stream, *weights.value, &tables, nullptr, options,
                       luisa::string{model.path()}, &exact);
}

Result<DsparkEngine::Ptr> DsparkEngine::create_with_packed_tables(
    compute::Device &device, compute::Stream &stream, const DsparkModel &model,
    const DsparkPackedBorrowedTables &tables, const DsparkEngineOptions &options) noexcept
{
    using R = Result<Ptr>;
    auto weights = const_cast<DsparkModel &>(model).read_host_weights();
    if (!weights.ok()) { return R::failure(weights.status); }
    ExactSources exact;
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        if (dspark_role_is_dense_f32(role) || role == DsparkRole::mask_embd) { continue; }
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? model.geometry().num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            const auto *info = model.tensor(role, s);
            if (info == nullptr) { continue; }
            const auto type = static_cast<luisa::inference::GgufTensorType>(info->type);
            if (type != luisa::inference::GgufTensorType::bf16 &&
                type != luisa::inference::GgufTensorType::q8_0)
            {
                continue;
            }
            luisa::vector<std::byte> raw(static_cast<size_t>(info->data_size));
            if (auto st = const_cast<luisa::inference::GgufReader &>(model.gguf())
                              .read_tensor_bytes(*info, luisa::span<std::byte>{raw.data(), raw.size()});
                !st.ok())
            {
                return R::failure(st);
            }
            ExactSource source;
            source.gguf_type = info->type;
            source.bytes = std::move(raw);
            exact.emplace(static_cast<size_t>(r) * (model.geometry().num_layers + 1u) +
                              (per_layer ? s : model.geometry().num_layers),
                          std::move(source));
        }
    }
    return create_impl(device, stream, *weights.value, nullptr, &tables, options,
                       luisa::string{model.path()}, &exact);
}

Result<DsparkEngine::Ptr> DsparkEngine::create_from_host(compute::Device &device,
                                                         compute::Stream &stream,
                                                         const DsparkHostWeights &weights,
                                                         const DsparkBorrowedTables &tables,
                                                         const DsparkEngineOptions &options) noexcept
{
    return create_impl(device, stream, weights, &tables, nullptr, options, "host", nullptr);
}

Result<DsparkEngine::Ptr> DsparkEngine::create_from_host_with_packed_tables(
    compute::Device &device, compute::Stream &stream, const DsparkHostWeights &weights,
    const DsparkPackedBorrowedTables &tables, const DsparkEngineOptions &options) noexcept
{
    return create_impl(device, stream, weights, nullptr, &tables, options, "host", nullptr);
}

Result<DsparkEngine::Ptr> DsparkEngine::create_impl(compute::Device &device,
                                                    compute::Stream &stream,
                                                    const DsparkHostWeights &weights,
                                                    const DsparkBorrowedTables *tables,
                                                    const DsparkPackedBorrowedTables *packed_tables,
                                                    const DsparkEngineOptions &options,
                                                    luisa::string source,
                                                    const ExactSources *exact) noexcept
{
    using R = Result<Ptr>;
    if (auto s = options.validate(); !s.ok()) { return R::failure(s); }
    const auto &g = weights.geometry;
    if (auto s = g.validate(); !s.ok()) { return R::failure(s); }
    const uint64_t need = static_cast<uint64_t>(g.vocab_padded) * g.hidden;
    if (packed_tables != nullptr)
    {
        const auto check_table = [&](const DsparkPackedTable &t, const char *name) -> Status {
            if (!t.valid())
            {
                return err(StatusCode::invalid_argument, "packed borrowed table is missing", name);
            }
            if (t.rows < g.vocab_padded || t.cols != g.hidden)
            {
                return err(StatusCode::invalid_argument,
                           "packed borrowed tables must cover [vocab_padded, H]", name);
            }
            if (t.storage != Inkling2WeightFormat::bf16 &&
                t.storage != Inkling2WeightFormat::q8_0 &&
                t.storage != Inkling2WeightFormat::fp8_e4m3 &&
                t.storage != Inkling2WeightFormat::w4_a16)
            {
                return err(StatusCode::unsupported, "packed borrowed table format", name);
            }
            return Status::success();
        };
        if (auto s = check_table(packed_tables->token_embd, "token_embd"); !s.ok())
        {
            return R::failure(s);
        }
        if (auto s = check_table(packed_tables->output, "output"); !s.ok())
        {
            return R::failure(s);
        }
    }
    else if (tables == nullptr || tables->token_embd.size() < need ||
             tables->output.size() < need)
    {
        return R::failure(err(StatusCode::invalid_argument,
                              "borrowed tables must cover [vocab_padded, H]"));
    }
    Ptr engine{new (luisa::allocate_with_allocator<DsparkEngine>()) DsparkEngine{device, stream}};
    engine->_geometry = g;
    engine->_options = options;
    engine->_info.weight_format = options.format;
    engine->_info.max_context = options.max_context;
    engine->_info.weight_source = std::move(source);
    if (auto s = engine->upload_weights(weights, exact); !s.ok()) { return R::failure(s); }
    // ---- select the primary packed shader format ---------------------------
    // The shared operator set compiles the primary format plus a BF16 fallback
    // whenever the primary is not BF16; a mixed native GGUF (Q8_0 projections +
    // BF16 Markov head) therefore runs on primary Q8_0 with BF16 fallback.
    bool need_q8 = false;
    bool has_other = false;
    Inkling2WeightFormat other = Inkling2WeightFormat::bf16;
    bool mixed_precision = false;
    Inkling2WeightFormat first_storage = Inkling2WeightFormat::bf16;
    bool first_seen = false;
    const auto add_format = [&](Inkling2WeightFormat f, bool track_mixed) {
        if (track_mixed)
        {
            if (first_seen && f != first_storage) { mixed_precision = true; }
            first_seen = true;
            first_storage = f;
        }
        if (f == Inkling2WeightFormat::bf16) { return; }
        if (f == Inkling2WeightFormat::q8_0)
        {
            need_q8 = true;
            return;
        }
        has_other = true;
        other = f;
    };
    for (const auto &t : engine->_weights)
    {
        if (t.valid() && !t.dense) { add_format(t.storage, true); }
    }
    if (packed_tables != nullptr)
    {
        add_format(packed_tables->token_embd.storage, false);
        add_format(packed_tables->output.storage, false);
    }
    if (need_q8 && has_other)
    {
        return R::failure(err(StatusCode::unsupported,
                              "cannot mix q8_0 with fp8_e4m3/w4_a16 storage in one DSpark engine"));
    }
    const Inkling2WeightFormat primary =
        need_q8 ? Inkling2WeightFormat::q8_0
                : (has_other ? other : Inkling2WeightFormat::bf16);
    engine->_info.weight_format = primary;
    engine->_info.mixed_precision = mixed_precision;
    // Exactness bookkeeping against the stored GGUF types (when available).
    if (exact != nullptr)
    {
        bool requantized = false;
        const uint32_t slots = g.num_layers + 1u;
        for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
        {
            const auto role = static_cast<DsparkRole>(r);
            if (dspark_role_is_dense_f32(role) || role == DsparkRole::mask_embd) { continue; }
            const bool per_layer = dspark_role_is_per_layer(role);
            const uint32_t count = per_layer ? g.num_layers : 1u;
            for (uint32_t s = 0u; s < count; ++s)
            {
                const auto slot = static_cast<size_t>(r) * slots +
                                  (per_layer ? s : g.num_layers);
                const auto &t = engine->_weights[slot];
                if (!t.valid() || t.dense) { continue; }
                const auto it = exact->find(slot);
                if (it == exact->end())
                {
                    requantized = true;
                    continue;
                }
                const auto src = it->second.gguf_type;
                const bool exact_bf16 = src == static_cast<uint32_t>(
                                                   luisa::inference::GgufTensorType::bf16) &&
                                        t.storage == Inkling2WeightFormat::bf16;
                const bool exact_q8 = src == static_cast<uint32_t>(
                                                 luisa::inference::GgufTensorType::q8_0) &&
                                      t.storage == Inkling2WeightFormat::q8_0;
                if (!exact_bf16 && !exact_q8) { requantized = true; }
            }
        }
        engine->_info.requantized = requantized;
    }
    // Shared packed kernels only (the DSpark kernels live in DsparkOps);
    // Inkling2DslOps compiles the bf16 fallback pair when the format differs.
    auto shared = Inkling2DslOps::create_shared(device, g.head_dim, primary, 64u);
    if (!shared.ok()) { return R::failure(shared.status); }
    engine->_shared_ops = std::move(*shared.value);
    auto ops = DsparkOps::create(device, g, *engine->_shared_ops);
    if (!ops.ok()) { return R::failure(ops.status); }
    engine->_ops = std::move(*ops.value);
    engine->_dense_gemv_shader = device.compile(make_dense_gemv_kernel());
    engine->_row_gather_bf16_shader = device.compile(make_packed_row_gather_kernel(false));
    engine->_row_gather_q8_shader = device.compile(make_packed_row_gather_kernel(true));
    engine->_argmax_partial_shader = device.compile(luisa::inference::dsl::make_qwen_greedy_argmax_partial_kernel());
    engine->_argmax_finish_shader = device.compile(luisa::inference::dsl::make_qwen_greedy_argmax_finish_kernel());
    if (packed_tables != nullptr)
    {
        engine->_packed_tables = true;
        engine->_borrowed_token_embd = packed_tables->token_embd;
        engine->_borrowed_output = packed_tables->output;
        engine->_info.table_bytes = 0u;// borrowed views, no device copy
    }
    else
    {
        engine->_token_embd = device.create_buffer<float>(static_cast<size_t>(need));
        engine->_output = device.create_buffer<float>(static_cast<size_t>(need));
        stream << engine->_token_embd.view().copy_from(luisa::span<const float>{
                     tables->token_embd.data(), static_cast<size_t>(need)})
               << engine->_output.view().copy_from(luisa::span<const float>{
                     tables->output.data(), static_cast<size_t>(need)});
        engine->_info.table_bytes = 2u * need * sizeof(float);
    }
    if (auto s = engine->allocate_state(); !s.ok()) { return R::failure(s); }
    stream << synchronize();
    // The initial uploads completed: release the host staging vectors.
    engine->_upload_words_staging.clear();
    engine->_upload_scales_staging.clear();
    if (auto s = engine->reset(); !s.ok()) { return R::failure(s); }
    return R::success(std::move(engine));
}

// Pack one projection, preferring the EXACT stored bytes when the requested
// storage matches the source quantization (BF16 codes / Q8_0 codes+scales).
Status DsparkEngine::pack_tensor(DsparkRole role, uint32_t rows, uint32_t cols,
                                 const float *values, const luisa::vector<std::byte> *raw,
                                 uint32_t raw_type, Inkling2WeightFormat storage,
                                 luisa::vector<uint32_t> &words,
                                 luisa::vector<float> &scales) noexcept
{
    const size_t count = static_cast<size_t>(rows) * cols;
    if (raw != nullptr &&
        ((storage == Inkling2WeightFormat::bf16 &&
          raw_type == static_cast<uint32_t>(luisa::inference::GgufTensorType::bf16)) ||
         (storage == Inkling2WeightFormat::q8_0 &&
          raw_type == static_cast<uint32_t>(luisa::inference::GgufTensorType::q8_0))))
    {
        if (storage == Inkling2WeightFormat::bf16)
        {
            if (raw->size() != count * 2u)
            {
                return err(StatusCode::internal_error, "BF16 payload size mismatch",
                           luisa::string{dspark_role_name(role)});
            }
            words.assign(count / 2u, 0u);
            std::memcpy(words.data(), raw->data(), count * 2u);
            scales.clear();
            return Status::success();
        }
        const uint64_t blocks = count / luisa::inference::kQ8_0BlockSize;
        if (raw->size() != blocks * luisa::inference::kQ8_0BlockBytes)
        {
            return err(StatusCode::internal_error, "Q8_0 payload size mismatch",
                       luisa::string{dspark_role_name(role)});
        }
        words.assign(count / 4u, 0u);
        scales.assign(static_cast<size_t>(blocks), 0.0f);
        const auto *bytes = raw->data();
        for (uint64_t b = 0u; b < blocks; ++b)
        {
            const auto *block = bytes + b * luisa::inference::kQ8_0BlockBytes;
            uint16_t scale_bits = 0u;
            std::memcpy(&scale_bits, block, sizeof(uint16_t));
            scales[static_cast<size_t>(b)] = luisa::inference::fp16_to_f32(scale_bits);
            const auto *codes = reinterpret_cast<const uint8_t *>(block + 2u);
            // One Q8_0 block (32 elements) spans 8 packed words of 4 codes.
            for (uint32_t w = 0u; w < 8u; ++w)
            {
                uint32_t packed = 0u;
                for (uint32_t c = 0u; c < 4u; ++c)
                {
                    packed |= static_cast<uint32_t>(codes[w * 4u + c]) << (8u * c);
                }
                words[static_cast<size_t>(b * 8u + w)] = packed;
            }
        }
        return Status::success();
    }
    return inkling2_pack_matrix_rtn(storage, luisa::span<const float>{values, count}, cols, rows,
                                    32u, words, scales);
}

Status DsparkEngine::upload_weights(const DsparkHostWeights &weights, const ExactSources *exact) noexcept
{
    const auto &g = weights.geometry;
    _weights.resize(static_cast<size_t>(kDsparkRoleCount) * (g.num_layers + 1u));
    uint64_t total = 0u;
    for (uint32_t r = 0u; r < kDsparkRoleCount; ++r)
    {
        const auto role = static_cast<DsparkRole>(r);
        const bool per_layer = dspark_role_is_per_layer(role);
        const uint32_t slots = per_layer ? g.num_layers : 1u;
        for (uint32_t s = 0u; s < slots; ++s)
        {
            const float *values = weights.tensor(role, s);
            if (values == nullptr) { continue; }
            uint32_t rows = 0u, cols = 0u;
            if (!dspark_tensor_shape(role, s, g, rows, cols))
            {
                return err(StatusCode::internal_error, "weight slot without a shape",
                           luisa::string{dspark_role_name(role)});
            }
            if (role == DsparkRole::markov_w1) { rows = weights.markov_w1_rows; }
            const size_t count = static_cast<size_t>(rows) * cols;
            auto &tensor = _weights[static_cast<size_t>(r) * (g.num_layers + 1u) +
                                    (per_layer ? s : g.num_layers)];
            tensor.rows = rows;
            tensor.cols = cols;
            if (dspark_role_is_dense_f32(role) || role == DsparkRole::mask_embd)
            {
                tensor.dense = true;
                tensor.f32 = _device->create_buffer<float>(count);
                *_stream << tensor.f32.view().copy_from(luisa::span<const float>{values, count});
                total += count * sizeof(float);
                continue;
            }
            const ExactSource *exact_source = nullptr;
            if (exact != nullptr)
            {
                const auto it = exact->find(static_cast<size_t>(r) * (g.num_layers + 1u) +
                                            (per_layer ? s : g.num_layers));
                if (it != exact->end()) { exact_source = &it->second; }
            }
            auto storage = resolve_storage(_options.format, cols);
            if (exact_source != nullptr && _options.preserve_native_format)
            {
                const auto src_type = exact_source->gguf_type;
                const bool bf16_even = (count % 2u) == 0u;
                if (src_type == static_cast<uint32_t>(luisa::inference::GgufTensorType::bf16) &&
                    bf16_even)
                {
                    storage = Inkling2WeightFormat::bf16;
                }
                else if (src_type ==
                             static_cast<uint32_t>(luisa::inference::GgufTensorType::q8_0) &&
                         cols % 32u == 0u)
                {
                    storage = Inkling2WeightFormat::q8_0;
                }
            }
            tensor.storage = storage;
            luisa::vector<uint32_t> words;
            luisa::vector<float> scales;
            const luisa::vector<std::byte> *raw =
                exact_source != nullptr ? &exact_source->bytes : nullptr;
            const uint32_t raw_type = exact_source != nullptr ? exact_source->gguf_type : 0xFFFFFFFFu;
            if (auto st = pack_tensor(role, rows, cols, values, raw, raw_type, storage, words, scales);
                !st.ok())
            {
                return st;
            }
            tensor.words = _device->create_buffer<uint32_t>(words.size());
            _upload_words_staging.emplace_back(std::move(words));
            {
                const auto &staged = _upload_words_staging.back();
                *_stream << tensor.words.view().copy_from(
                    luisa::span<const uint32_t>{staged.data(), staged.size()});
                total += staged.size() * sizeof(uint32_t);
            }
            if (!scales.empty())
            {
                tensor.scales = _device->create_buffer<float>(scales.size());
                _upload_scales_staging.emplace_back(std::move(scales));
                const auto &staged = _upload_scales_staging.back();
                *_stream << tensor.scales.view().copy_from(
                    luisa::span<const float>{staged.data(), staged.size()});
                total += staged.size() * sizeof(float);
            }
        }
    }
    _info.weight_bytes = total;
    const auto *mask = tensor(DsparkRole::mask_embd, 0u);
    if (mask == nullptr || !mask->dense)
    {
        return err(StatusCode::internal_error, "mask_embd upload missing");
    }
    _mask_embd = mask->f32;
    return Status::success();
}

Status DsparkEngine::allocate_state() noexcept
{
    const auto &g = _geometry;
    const uint32_t B = g.block_size;
    const uint32_t H = g.hidden;
    _inject_chunk = 64u;
    uint64_t act = 0u;
    const auto alloc = [&](compute::Buffer<float> &buf, size_t count) {
        buf = _device->create_buffer<float>(count);
        act += count * sizeof(float);
    };
    alloc(_feats, static_cast<size_t>(_inject_chunk) * g.num_taps() * H);
    alloc(_mix, static_cast<size_t>(_inject_chunk) * H);
    alloc(_cur, static_cast<size_t>(B) * H);
    alloc(_norm, static_cast<size_t>(B) * H);
    alloc(_q, static_cast<size_t>(B) * g.q_dim());
    // inject() projects up to _inject_chunk (64) context positions into _k/_v,
    // while draft_block uses B rows; size for the larger of the two.
    const uint32_t kv_rows = std::max<uint32_t>(B, _inject_chunk);
    alloc(_k, static_cast<size_t>(kv_rows) * g.kv_dim());
    alloc(_v, static_cast<size_t>(kv_rows) * g.kv_dim());
    alloc(_attn, static_cast<size_t>(B) * g.q_dim());
    alloc(_res, static_cast<size_t>(B) * H);
    alloc(_gate, static_cast<size_t>(B) * g.ffn_hidden);
    alloc(_up, static_cast<size_t>(B) * g.ffn_hidden);
    alloc(_act, static_cast<size_t>(B) * g.ffn_hidden);
    alloc(_hidden, static_cast<size_t>(B) * H);
    alloc(_base, static_cast<size_t>(B) * g.vocab_padded);
    alloc(_state, g.markov_rank);
    alloc(_joint, g.joint_cols());
    alloc(_gru, 3u * g.markov_rank);
    alloc(_markov, g.markov_rank);
    alloc(_col, g.vocab);
    alloc(_correction, H);
    alloc(_bias_row, g.vocab);
    alloc(_embd_row, H);
    alloc(_context_state, H);// f_rnn (mainline) / fused context (unsloth)
    alloc(_dummy, 1u);
    _dummy_u32 = _device->create_buffer<uint32_t>(1u);
    _ids = _device->create_buffer<uint32_t>(1u);
    _argmax_partial_idx = _device->create_buffer<uint32_t>(luisa::inference::dsl::qwen_greedy_argmax_blocks);
    _argmax_partial_val = _device->create_buffer<float>(luisa::inference::dsl::qwen_greedy_argmax_blocks);
    _argmax_invalid = _device->create_buffer<uint32_t>(luisa::inference::dsl::qwen_greedy_argmax_blocks);
    _argmax_history = _device->create_buffer<uint32_t>(g.block_size);
    act += (2u + g.block_size + 3u * luisa::inference::dsl::qwen_greedy_argmax_blocks) * sizeof(uint32_t);
    _k_cache.resize(g.num_layers);
    _v_cache.resize(g.num_layers);
    uint64_t kv = 0u;
    for (uint32_t il = 0u; il < g.num_layers; ++il)
    {
        const size_t count = static_cast<size_t>(_options.max_context) * g.kv_dim();
        _k_cache[il] = _device->create_buffer<float>(count);
        _v_cache[il] = _device->create_buffer<float>(count);
        kv += 2u * count * sizeof(float);
    }
    _info.kv_bytes = kv;
    _info.activation_bytes = act;
    _host_feats.resize(static_cast<size_t>(_inject_chunk) * g.num_taps() * H);
    _host_logits.resize(g.vocab);
    // Unsloth legacy encoder staging (host F32, tiny).
    if (!g.has_markov_context)
    {
        const uint32_t T = g.num_taps();
        _host_fuse_weights.resize(static_cast<size_t>(T) * (g.num_layers + 1u));
        _host_dnorm.resize(H);
        const auto *fuse = tensor(DsparkRole::dspark_fuse, 0u);
        const auto *dnorm = tensor(DsparkRole::dspark_norm, 0u);
        if (fuse == nullptr || dnorm == nullptr)
        {
            return err_missing(DsparkRole::dspark_fuse, 0u);
        }
        // Read the tiny tables back once (they were just uploaded).
        *_stream << fuse->f32.view().copy_to(luisa::span<float>{_host_fuse_weights.data(), _host_fuse_weights.size()})
                 << dnorm->f32.view().copy_to(luisa::span<float>{_host_dnorm.data(), _host_dnorm.size()})
                 << synchronize();
    }
    return Status::success();
}

const DsparkEngine::DeviceTensor *DsparkEngine::tensor(DsparkRole role, uint32_t layer) const noexcept
{
    const auto slot = dspark_role_is_per_layer(role) ? layer : _geometry.num_layers;
    if (slot > _geometry.num_layers) { return nullptr; }
    const auto &t = _weights[static_cast<size_t>(role) * (_geometry.num_layers + 1u) + slot];
    return t.valid() ? &t : nullptr;
}

Status DsparkEngine::err_missing(DsparkRole role, uint32_t layer) const noexcept
{
    return err(StatusCode::internal_error, "device tensor missing",
               luisa::string{dspark_role_name(role)} + "@" + std::to_string(layer).c_str());
}

Status DsparkEngine::project(DsparkRole role, uint32_t layer, compute::BufferView<float> x,
                             compute::BufferView<float> y, uint32_t rows) noexcept
{
    const auto *t = tensor(role, layer);
    if (t == nullptr) { return err_missing(role, layer); }
    if (t->dense)
    {
        return err(StatusCode::internal_error, "project() on a dense tensor",
                   luisa::string{dspark_role_name(role)});
    }
    const auto scales = static_cast<bool>(t->scales) ? t->scales.view() : _dummy.view();
    return _shared_ops->packed_matmul_with_format(_cmd, t->storage, 32u, x, t->words.view(), scales,
                                                  y, rows, t->rows, t->cols);
}

Status DsparkEngine::dense_matmul(compute::CommandList &cmd, compute::BufferView<float> x,
                                  compute::BufferView<float> w, compute::BufferView<float> y,
                                  uint32_t rows, uint32_t outputs, uint32_t contraction) noexcept
{
    auto plan = plan_flat(static_cast<uint64_t>(rows) * outputs * 32u, 32u);
    if (!plan.ok()) { return plan.status; }
    cmd << _dense_gemv_shader(x, w, y, rows, outputs, contraction)
               .dispatch(plan.value->first, plan.value->second);
    return Status::success();
}

Status DsparkEngine::commit_and_wait() noexcept
{
    *_stream << _cmd.commit();
    *_stream << compute::synchronize();
    _cmd.clear();
    return Status::success();
}

Status DsparkEngine::submit() noexcept
{
    *_stream << _cmd.commit();
    _cmd.clear();
    return Status::success();
}

Status DsparkEngine::reset() noexcept
{
    _position = 0u;
    for (uint32_t il = 0u; il < _geometry.num_layers; ++il)
    {
        if (auto s = _shared_ops->zero_fill(_cmd, _k_cache[il].view(),
                                            _options.max_context * _geometry.kv_dim());
            !s.ok())
        {
            return s;
        }
        if (auto s = _shared_ops->zero_fill(_cmd, _v_cache[il].view(),
                                            _options.max_context * _geometry.kv_dim());
            !s.ok())
        {
            return s;
        }
    }
    if (auto s = _shared_ops->zero_fill(_cmd, _context_state.view(), _geometry.hidden); !s.ok())
    {
        return s;
    }
    return commit_and_wait();
}

// Host F32 realization of one unsloth fuse row: softmax(fuse[row]) weights
// over the target taps, then RMSNorm with `norm_weight` (mix_target_features
// of the pinned Unsloth build). T*H per token is negligible next to the
// projections; kept exact and simple.
void DsparkEngine::host_fuse_mix(const float *feats, uint32_t tokens, uint32_t row,
                                 const float *norm_weight, float *out) const noexcept
{
    const auto &g = _geometry;
    const uint32_t H = g.hidden, T = g.num_taps();
    float weights[8];
    float max_w = -1.0e30f;
    for (uint32_t j = 0u; j < T; ++j)
    {
        max_w = std::max(max_w, _host_fuse_weights[row * T + j]);
    }
    float sum = 0.0f;
    for (uint32_t j = 0u; j < T; ++j)
    {
        weights[j] = std::exp(_host_fuse_weights[row * T + j] - max_w);
        sum += weights[j];
    }
    for (uint32_t j = 0u; j < T; ++j) { weights[j] /= sum; }
    for (uint32_t t = 0u; t < tokens; ++t)
    {
        float *dst = out + static_cast<size_t>(t) * H;
        for (uint32_t h = 0u; h < H; ++h)
        {
            float acc = 0.0f;
            for (uint32_t j = 0u; j < T; ++j)
            {
                acc += weights[j] * feats[(static_cast<size_t>(t) * T + j) * H + h];
            }
            dst[h] = acc;
        }
        float sumsq = 0.0f;
        for (uint32_t h = 0u; h < H; ++h) { sumsq += dst[h] * dst[h]; }
        const float scale = 1.0f / std::sqrt(sumsq / static_cast<float>(H) + g.rms_eps);
        for (uint32_t h = 0u; h < H; ++h) { dst[h] *= scale * norm_weight[h]; }
    }
}

Status DsparkEngine::inject(luisa::span<const float> features, uint32_t tokens) noexcept
{
    const auto &g = _geometry;
    const uint32_t H = g.hidden, T = g.num_taps();
    if (tokens == 0u) { return Status::success(); }
    if (_position + tokens > _options.max_context)
    {
        return err(StatusCode::out_of_memory, "context overflow in inject");
    }
    if (features.size() < static_cast<size_t>(tokens) * T * H)
    {
        return err(StatusCode::invalid_argument, "feature span too small");
    }
    luisa::vector<float> enc;
    luisa::vector<float> ctx_enc;
    luisa::vector<float> norm_row;
    if (!g.has_markov_context)
    {
        enc.assign(static_cast<size_t>(_inject_chunk) * H, 0.0f);
        ctx_enc.assign(H, 0.0f);
        norm_row.resize(H);
    }
    for (uint32_t done = 0u; done < tokens;)
    {
        const uint32_t chunk = tokens - done < _inject_chunk ? tokens - done : _inject_chunk;
        const size_t count = static_cast<size_t>(chunk) * T * H;
        const float *chunk_feats = features.data() + static_cast<size_t>(done) * T * H;
        _cmd << _feats.view(0u, count).copy_from(luisa::span<const float>{chunk_feats, count});
        const uint32_t pos0 = _position + done;
        for (uint32_t il = 0u; il < g.num_layers; ++il)
        {
            if (g.has_markov_context)
            {
                const auto *mix = tensor(DsparkRole::ctx_mix, il);
                const auto *cnorm = tensor(DsparkRole::ctx_norm, il);
                if (mix == nullptr || cnorm == nullptr) { return err_missing(DsparkRole::ctx_mix, il); }
                if (auto s = _ops->tap_mix(_cmd, _feats.view(), mix->f32.view(), cnorm->f32.view(),
                                           _mix.view(), chunk);
                    !s.ok())
                {
                    return s;
                }
            }
            else
            {
                // Per-layer softmax fuse row il + dflare_norm.
                const auto *flare = tensor(DsparkRole::dflare_norm, il);
                if (flare == nullptr) { return err_missing(DsparkRole::dflare_norm, il); }
                _cmd << flare->f32.view().copy_to(luisa::span<float>{norm_row.data(), static_cast<size_t>(H)});
                if (auto s = commit_and_wait(); !s.ok()) { return s; }
                host_fuse_mix(chunk_feats, chunk, il, norm_row.data(), enc.data());
                _cmd << _mix.view(0u, static_cast<size_t>(chunk) * H)
                            .copy_from(luisa::span<const float>{enc.data(), static_cast<size_t>(chunk) * H});
            }
            const bool ctx = tensor(DsparkRole::attn_k_ctx, il) != nullptr &&
                             tensor(DsparkRole::attn_v_ctx, il) != nullptr &&
                             tensor(DsparkRole::attn_k_ctx_norm, il) != nullptr;
            if (auto s = project(ctx ? DsparkRole::attn_k_ctx : DsparkRole::attn_k, il,
                                 _mix.view(), _k.view(), chunk);
                !s.ok())
            {
                return s;
            }
            if (auto s = project(ctx ? DsparkRole::attn_v_ctx : DsparkRole::attn_v, il,
                                 _mix.view(), _v.view(), chunk);
                !s.ok())
            {
                return s;
            }
            const auto *knorm = tensor(ctx ? DsparkRole::attn_k_ctx_norm : DsparkRole::attn_k_norm, il);
            if (knorm == nullptr) { return err_missing(DsparkRole::attn_k_norm, il); }
            if (auto s = _ops->head_norm(_cmd, _k.view(), knorm->f32.view(), chunk, g.num_kv_heads);
                !s.ok())
            {
                return s;
            }
            if (auto s = _ops->rope_heads(_cmd, _k.view(), chunk, g.num_kv_heads, pos0); !s.ok())
            {
                return s;
            }
            if (auto s = _shared_ops->kv_append(_cmd, _k.view(), _v.view(), _k_cache[il].view(),
                                                _v_cache[il].view(), pos0, chunk, g.kv_dim(),
                                                _options.max_context, false);
                !s.ok())
            {
                return s;
            }
            // Keep submissions small on the unsloth path (the per-layer host
            // fuse already splits the work; avoid one long TDR-prone batch).
            if (!g.has_markov_context)
            {
                if (auto s = submit(); !s.ok()) { return s; }
            }
        }
        // Context state of the LAST position of the whole inject call.
        if (done + chunk == tokens)
        {
            const uint32_t last = chunk - 1u;
            if (g.has_markov_context)
            {
                const auto *mix = tensor(DsparkRole::markov_ctx_mix, 0u);
                const auto *mnorm = tensor(DsparkRole::markov_ctx_norm, 0u);
                if (mix == nullptr || mnorm == nullptr)
                {
                    return err_missing(DsparkRole::markov_ctx_mix, 0u);
                }
                _cmd << _feats.view(0u, static_cast<size_t>(T) * H)
                            .copy_from(luisa::span<const float>{
                                chunk_feats + static_cast<size_t>(last) * T * H,
                                static_cast<size_t>(T) * H});
                if (auto s = _ops->tap_mix(_cmd, _feats.view(), mix->f32.view(), mnorm->f32.view(),
                                           _context_state.view(), 1u);
                    !s.ok())
                {
                    return s;
                }
            }
            else
            {
                // context = mix_target_features(features, n_layer, dspark_norm):
                // the LAST fuse row with the global dspark_norm, kept for the
                // Markov head's features segment. Use a separate host buffer so
                // the final layer's async _mix H2D copy from `enc` is never
                // overwritten before commit_and_wait().
                host_fuse_mix(chunk_feats + static_cast<size_t>(last) * T * H, 1u,
                              g.num_layers, _host_dnorm.data(), ctx_enc.data());
                _cmd << _context_state.view().copy_from(
                    luisa::span<const float>{ctx_enc.data(), static_cast<size_t>(H)});
            }
        }
        done += chunk;
    }
    _position += tokens;
    return commit_and_wait();
}

Status DsparkEngine::draft_block(uint32_t anchor_token, uint32_t drafts,
                                 luisa::vector<uint32_t> &tokens_out,
                                 luisa::vector<float> *final_logits_out) noexcept
{
    const auto &g = _geometry;
    const uint32_t H = g.hidden, B = drafts, R = g.markov_rank, V = g.vocab;
    if (drafts < 2u || drafts > g.block_size)
    {
        return err(StatusCode::invalid_argument, "drafts must be in [2, block_size]");
    }
    if (anchor_token >= g.vocab_padded)
    {
        return err(StatusCode::invalid_argument, "anchor token outside the vocabulary");
    }
    // ---- input block --------------------------------------------------------
    _host_ids.assign(1u, anchor_token);
    _cmd << _ids.view().copy_from(luisa::span<const uint32_t>{_host_ids.data(), 1u});
    if (_packed_tables)
    {
        const auto scales = static_cast<bool>(_borrowed_token_embd.scales)
                                ? _borrowed_token_embd.scales
                                : _dummy.view();
        if (auto s = _shared_ops->embed_with_format(
                _cmd, _borrowed_token_embd.storage, _borrowed_token_embd.group, _ids.view(),
                _borrowed_token_embd.words, scales, _embd_row.view(), 1u, H, g.vocab_padded);
            !s.ok())
        {
            return s;
        }
    }
    else if (auto s = _shared_ops->gather_rows(_cmd, _token_embd.view(), _ids.view(),
                                               _embd_row.view(), 1u, H);
             !s.ok())
    {
        return s;
    }
    const auto *tnorm = tensor(DsparkRole::token_embd_norm, 0u);
    if (auto s = _shared_ops->rmsnorm_rows(_cmd, _embd_row.view(),
                                           tnorm != nullptr ? tnorm->f32.view() : _dummy.view(),
                                           _embd_row.view(), 1u, H, g.rms_eps, tnorm != nullptr);
        !s.ok())
    {
        return s;
    }
    if (auto s = _ops->block_input(_cmd, _embd_row.view(), _mask_embd.view(), _cur.view(), B);
        !s.ok())
    {
        return s;
    }
    const uint32_t pos0 = _position;
    // ---- transformer layers --------------------------------------------------
    for (uint32_t il = 0u; il < g.num_layers; ++il)
    {
        const auto *anorm = tensor(DsparkRole::attn_norm, il);
        if (anorm == nullptr) { return err_missing(DsparkRole::attn_norm, il); }
        if (auto s = _shared_ops->rmsnorm_rows(_cmd, _cur.view(), anorm->f32.view(), _norm.view(),
                                               B, H, g.rms_eps, true);
            !s.ok())
        {
            return s;
        }
        if (auto s = project(DsparkRole::attn_q, il, _norm.view(), _q.view(), B); !s.ok()) { return s; }
        if (auto s = project(DsparkRole::attn_k, il, _norm.view(), _k.view(), B); !s.ok()) { return s; }
        if (auto s = project(DsparkRole::attn_v, il, _norm.view(), _v.view(), B); !s.ok()) { return s; }
        const auto *qn = tensor(DsparkRole::attn_q_norm, il);
        const auto *kn = tensor(DsparkRole::attn_k_norm, il);
        if (qn == nullptr || kn == nullptr) { return err_missing(DsparkRole::attn_q_norm, il); }
        if (auto s = _ops->head_norm(_cmd, _q.view(), qn->f32.view(), B, g.num_heads); !s.ok()) { return s; }
        if (auto s = _ops->head_norm(_cmd, _k.view(), kn->f32.view(), B, g.num_kv_heads); !s.ok()) { return s; }
        if (auto s = _ops->rope_heads(_cmd, _q.view(), B, g.num_heads, pos0); !s.ok()) { return s; }
        if (auto s = _ops->rope_heads(_cmd, _k.view(), B, g.num_kv_heads, pos0); !s.ok()) { return s; }
        if (auto s = _ops->block_attention(_cmd, _q.view(), _k.view(), _v.view(),
                                           _k_cache[il].view(), _v_cache[il].view(), _attn.view(),
                                           B, pos0, g.is_swa(il));
            !s.ok())
        {
            return s;
        }
        if (auto s = project(DsparkRole::attn_o, il, _attn.view(), _res.view(), B); !s.ok()) { return s; }
        if (auto s = _shared_ops->add(_cmd, _res.view(), _cur.view(), _res.view(), B * H); !s.ok())
        {
            return s;
        }
        const auto *fnorm = tensor(DsparkRole::ffn_norm, il);
        if (fnorm == nullptr) { return err_missing(DsparkRole::ffn_norm, il); }
        if (auto s = _shared_ops->rmsnorm_rows(_cmd, _res.view(), fnorm->f32.view(), _norm.view(),
                                               B, H, g.rms_eps, true);
            !s.ok())
        {
            return s;
        }
        if (auto s = project(DsparkRole::ffn_gate, il, _norm.view(), _gate.view(), B); !s.ok()) { return s; }
        if (auto s = project(DsparkRole::ffn_up, il, _norm.view(), _up.view(), B); !s.ok()) { return s; }
        if (auto s = _ops->swiglu(_cmd, _gate.view(), _up.view(), _act.view(), B * g.ffn_hidden);
            !s.ok())
        {
            return s;
        }
        if (auto s = project(DsparkRole::ffn_down, il, _act.view(), _cur.view(), B); !s.ok()) { return s; }
        if (auto s = _shared_ops->add(_cmd, _cur.view(), _res.view(), _cur.view(), B * H); !s.ok())
        {
            return s;
        }
    }
    const auto *onorm = tensor(DsparkRole::output_norm, 0u);
    if (onorm == nullptr) { return err_missing(DsparkRole::output_norm, 0u); }
    if (auto s = _shared_ops->rmsnorm_rows(_cmd, _cur.view(), onorm->f32.view(), _hidden.view(),
                                           B, H, g.rms_eps, true);
        !s.ok())
    {
        return s;
    }
    // Borrowed LM head. Packed borrowed tables run the packed matmul kernel
    // directly on the shared device views; the FP32 path uses the exact dense
    // GEMV. The borrowed table has vocab_padded rows; the Markov path reads the
    // first V columns of each padded row.
    const uint32_t VP = g.vocab_padded;
    if (_packed_tables)
    {
        const auto scales = static_cast<bool>(_borrowed_output.scales)
                                ? _borrowed_output.scales
                                : _dummy.view();
        if (auto s = _shared_ops->packed_matmul_with_format(
                _cmd, _borrowed_output.storage, _borrowed_output.group, _hidden.view(),
                _borrowed_output.words, scales, _base.view(), B, VP, H);
            !s.ok())
        {
            return s;
        }
    }
    else if (auto s = dense_matmul(_cmd, _hidden.view(), _output.view(), _base.view(), B, VP, H);
             !s.ok())
    {
        return s;
    }
    if (auto s = submit(); !s.ok()) { return s; }
    // ---- Markov chain ---------------------------------------------------------
    const auto *w1 = tensor(DsparkRole::markov_w1, 0u);
    const auto *w2 = tensor(DsparkRole::markov_w2, 0u);
    const auto *jp = tensor(DsparkRole::joint_proj, 0u);
    const auto *jb = tensor(DsparkRole::joint_proj_bias, 0u);
    if (w1 == nullptr || jp == nullptr || jb == nullptr)
    {
        return err_missing(DsparkRole::joint_proj, 0u);
    }
    const auto *w2b = tensor(DsparkRole::markov_w2_bias, 0u);
    if (auto s = _shared_ops->zero_fill(_cmd, _state.view(), R); !s.ok()) { return s; }
    tokens_out.clear();
    uint32_t prev = anchor_token;
    auto gather_plan = plan_flat(R, 256u);
    if (!gather_plan.ok()) { return gather_plan.status; }
    auto partial_plan = luisa::inference::dsl::plan_qwen_greedy_argmax_partial_dispatch(V);
    auto finish_plan = luisa::inference::dsl::plan_qwen_greedy_argmax_finish_dispatch(V);
    if (!partial_plan.ok()) { return partial_plan.status; }
    if (!finish_plan.ok()) { return finish_plan.status; }
    for (uint32_t i = 1u; i < B; ++i)
    {
        // joint = [state | w1[prev] | hidden_i (+ context_state)]
        _cmd << _joint.view(0u, R).copy_from(_state.view());
        _host_ids.assign(1u, prev);
        _cmd << _ids.view().copy_from(luisa::span<const uint32_t>{_host_ids.data(), 1u});
        auto &row_gather = w1->storage == Inkling2WeightFormat::q8_0 ? _row_gather_q8_shader
                                                                     : _row_gather_bf16_shader;
        _cmd << row_gather(_ids.view(), w1->words.view(),
                           static_cast<bool>(w1->scales) ? w1->scales.view() : _dummy.view(),
                           _joint.view(R, R), R, w1->rows)
                   .dispatch(gather_plan.value->first, gather_plan.value->second);
        // features = [hidden_i | context_state] in BOTH variants (mainline
        // f_rnn / unsloth fused context of the last committed position).
        _cmd << _joint.view(2u * R, H).copy_from(_hidden.view(static_cast<size_t>(i) * H, H));
        _cmd << _joint.view(2u * R + H, H).copy_from(_context_state.view());
        if (auto s = project(DsparkRole::joint_proj, 0u, _joint.view(), _gru.view(), 1u); !s.ok())
        {
            return s;
        }
        if (auto s = _shared_ops->add(_cmd, _gru.view(), jb->f32.view(), _gru.view(), 3u * R);
            !s.ok())
        {
            return s;
        }
        if (auto s = _ops->gru_step(_cmd, _gru.view(), _state.view(), _markov.view()); !s.ok())
        {
            return s;
        }
        if (w2 != nullptr)
        {
            if (auto s = _ops->markov_combine(_cmd, _base.view(), i, w2->words.view(),
                                              static_cast<bool>(w2->scales) ? w2->scales.view()
                                                                            : _dummy.view(),
                                              w2b != nullptr ? w2b->f32.view()
                                                             : compute::BufferView<float>{},
                                              _markov.view(), _col.view(), w2->storage);
                !s.ok())
            {
                return s;
            }
        }
        else
        {
            // unsloth fused head: correction = hidden_out @ markov + bias ([H]),
            // bias_logits = LM_head @ correction, col = softcap(base_i + bias).
            const auto *hb = tensor(DsparkRole::dspark_hidden_out_b, 0u);
            if (hb == nullptr) { return err_missing(DsparkRole::dspark_hidden_out_b, 0u); }
            if (auto s = project(DsparkRole::dspark_hidden_out_w, 0u, _markov.view(),
                                 _correction.view(), 1u);
                !s.ok())
            {
                return s;
            }
            if (auto s = _shared_ops->add(_cmd, _correction.view(), hb->f32.view(),
                                          _correction.view(), H);
                !s.ok())
            {
                return s;
            }
            if (_packed_tables)
            {
                const auto scales = static_cast<bool>(_borrowed_output.scales)
                                        ? _borrowed_output.scales
                                        : _dummy.view();
                if (auto s = _shared_ops->packed_matmul_with_format(
                        _cmd, _borrowed_output.storage, _borrowed_output.group,
                        _correction.view(), _borrowed_output.words, scales, _bias_row.view(), 1u,
                        V, H);
                    !s.ok())
                {
                    return s;
                }
            }
            else if (auto s = dense_matmul(_cmd, _correction.view(), _output.view(),
                                           _bias_row.view(), 1u, V, H);
                     !s.ok())
            {
                return s;
            }
            _cmd << _col.view().copy_from(_base.view(static_cast<size_t>(i) * VP, V));
            if (auto s = _shared_ops->add(_cmd, _col.view(), _bias_row.view(), _col.view(), V);
                !s.ok())
            {
                return s;
            }
            if (g.softcap > 0.0f)
            {
                if (auto s = _shared_ops->logit_softcap(_cmd, _col.view(), V, g.softcap); !s.ok())
                {
                    return s;
                }
            }
        }
        // Greedy argmax (shared two-stage kernel), result in _ids[0].
        _cmd << _argmax_partial_shader(_col.view(), _argmax_partial_val.view(),
                                       _argmax_partial_idx.view(), _argmax_invalid.view(), V)
                   .dispatch(luisa::inference::dsl::qwen_dispatch_threads(*partial_plan.value));
        _cmd << _argmax_finish_shader(_argmax_partial_val.view(), _argmax_partial_idx.view(),
                                      _argmax_invalid.view(), _ids.view(), _argmax_history.view(),
                                      V, i - 1u)
                   .dispatch(luisa::inference::dsl::qwen_dispatch_threads(*finish_plan.value));
        _cmd << _ids.view().copy_to(luisa::span<uint32_t>{_host_ids.data(), 1u});
        if (auto s = commit_and_wait(); !s.ok()) { return s; }
        prev = _host_ids[0];
        tokens_out.push_back(prev);
    }
    if (final_logits_out != nullptr)
    {
        _cmd << _col.view().copy_to(luisa::span<float>{_host_logits.data(), static_cast<size_t>(V)});
        if (auto s = commit_and_wait(); !s.ok()) { return s; }
        final_logits_out->assign(_host_logits.begin(), _host_logits.begin() + V);
    }
    return Status::success();
}

Status DsparkEngine::anchor_logits(luisa::vector<float> &out) noexcept
{
    const uint32_t V = _geometry.vocab;
    _cmd << _base.view(0u, V).copy_to(luisa::span<float>{_host_logits.data(), static_cast<size_t>(V)});
    if (auto s = commit_and_wait(); !s.ok()) { return s; }
    out.assign(_host_logits.begin(), _host_logits.begin() + V);
    return Status::success();
}

}// namespace luisa::inkling2
