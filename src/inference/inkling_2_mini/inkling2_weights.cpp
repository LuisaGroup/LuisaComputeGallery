// Inkling-2-Mini -- device weight store with Rule-1 sparse MoE offloading.
#include "inference/inkling_2_mini/inkling2_weights.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "inference/common/dtypes.h"

namespace luisa::inkling2
{

using luisa::inference::ReadOnlyBufferManager;
using luisa::inference::ReadOnlyBufferRequest;
using luisa::inference::ReadOnlyBufferScheduleConfig;
using luisa::inference::ReadOnlyBufferType;

namespace
{

[[nodiscard]] Status err_weights(StatusCode code, luisa::string message, luisa::string detail = {})
{
    return Status::error(code, std::move(message), std::move(detail));
}

constexpr uint64_t kPersistentAlign = 16u;
constexpr uint64_t kDisableOffloadHostCap = 4ull * 1024ull * 1024ull * 1024ull;

[[nodiscard]] uint64_t align_up(uint64_t value, uint64_t alignment) noexcept
{
    return (value + alignment - 1u) / alignment * alignment;
}

void append_bytes(luisa::vector<std::byte> &out, const void *data, size_t bytes)
{
    if (bytes == 0u || data == nullptr)
    {
        return;
    }
    const auto *source = static_cast<const std::byte *>(data);
    out.insert(out.end(), source, source + bytes);
}

void append_zero(luisa::vector<std::byte> &out, size_t bytes)
{
    out.insert(out.end(), bytes, std::byte{0u});
}

// Narrow-K persistent matrices (such as loop_*_ctrl_{gain,forget} with
// K = loop_gate_rank = 64 < w4_group = 128, or K = 16 < q8_0 block = 32)
// stay in BF16 automatically instead of failing weight load.
[[nodiscard]] Inkling2WeightFormat resolve_persistent_storage(Inkling2WeightFormat requested,
                                                              uint32_t cols, uint32_t group,
                                                              uint32_t &out_group) noexcept
{
    switch (requested)
    {
        case Inkling2WeightFormat::bf16:
            out_group = 0u;
            return Inkling2WeightFormat::bf16;
        case Inkling2WeightFormat::fp8_e4m3:
            if (cols % 4u != 0u)
            {
                out_group = 0u;
                return Inkling2WeightFormat::bf16;
            }
            out_group = 64u;
            return Inkling2WeightFormat::fp8_e4m3;
        case Inkling2WeightFormat::q8_0:
            if (cols % 32u != 0u)
            {
                out_group = 0u;
                return Inkling2WeightFormat::bf16;
            }
            out_group = 32u;
            return Inkling2WeightFormat::q8_0;
        case Inkling2WeightFormat::w4_a16:
            if (cols % 8u != 0u || group == 0u || cols % group != 0u)
            {
                out_group = 0u;
                return Inkling2WeightFormat::bf16;
            }
            out_group = group;
            return Inkling2WeightFormat::w4_a16;
    }
    out_group = 0u;
    return Inkling2WeightFormat::bf16;
}

[[nodiscard]] Status check_packable(Inkling2WeightFormat format, const Inkling2Geometry &geometry,
                                    Inkling2TensorRole role, uint32_t rows, uint32_t cols,
                                    uint32_t group) noexcept
{
    switch (format)
    {
        case Inkling2WeightFormat::bf16:
            if (cols % 2u != 0u)
            {
                return err_weights(StatusCode::invalid_argument,
                                   "bf16 packing requires an even contracted dimension",
                                   luisa::string{inkling2_tensor_role_name(role)});
            }
            return Status::success();
        case Inkling2WeightFormat::fp8_e4m3: return Status::success();
        case Inkling2WeightFormat::q8_0:
            if (cols % 32u != 0u)
            {
                return err_weights(StatusCode::invalid_argument,
                                   "q8_0 packing requires K % 32 == 0",
                                   luisa::string{inkling2_tensor_role_name(role)});
            }
            return Status::success();
        case Inkling2WeightFormat::w4_a16:
            if (cols % 8u != 0u || cols % group != 0u)
            {
                return err_weights(StatusCode::invalid_argument,
                                   "w4_a16 packing requires K % 8 == 0 and K % w4_group == 0 "
                                   "(use --w4-group 64 for the canonical loop control matrices)",
                                   luisa::string{inkling2_tensor_role_name(role)} +
                                       " K=" + std::to_string(cols).c_str());
            }
            return Status::success();
    }
    (void)geometry;
    (void)rows;
    return err_weights(StatusCode::invalid_argument, "unknown weight format");
}

// Pack a whole host F32 tensor into the engine ABI.
[[nodiscard]] Status pack_host_tensor(Inkling2WeightFormat format, const float *values,
                                      uint32_t rows, uint32_t cols, uint32_t group,
                                      luisa::vector<uint32_t> &words,
                                      luisa::vector<float> &scales) noexcept
{
    if (values == nullptr)
    {
        return err_weights(StatusCode::internal_error, "missing host weight values");
    }
    return inkling2_pack_matrix_rtn(format, luisa::span<const float>{values,
                                                                    static_cast<size_t>(rows) * cols},
                                    cols, rows, group, words, scales);
}

// Raw GGUF payload read helper: zero-copy from the reader's mmap when mapped,
// else a bounded read into `out`.
[[nodiscard]] Status read_raw_slice(Inkling2Model &model,
                                    const luisa::inference::GgufTensorInfo &tensor,
                                    uint64_t byte_offset, size_t byte_count,
                                    luisa::vector<std::byte> &scratch) noexcept
{
    const auto mapped = model.gguf().mapped_bytes(tensor.data_offset + byte_offset, byte_count);
    if (mapped.size() == byte_count && byte_count != 0u)
    {
        scratch.resize(byte_count);
        std::memcpy(scratch.data(), mapped.data(), byte_count);
        return Status::success();
    }
    scratch.resize(byte_count);
    if (byte_count == 0u) { return Status::success(); }
    return const_cast<luisa::inference::GgufReader &>(model.gguf())
        .read_tensor_bytes_at(tensor, byte_offset,
                              luisa::span<std::byte>{scratch.data(), scratch.size()});
}

// Raw passthrough of `rows` GGUF rows into the engine packed ABI. BF16 is a
// byte-identical copy (2 codes/word little-endian); Q8_0 converts the stored
// 34-byte blocks (fp16 scale + 32 int8 codes) directly into 4-codes/word + FP32
// per-32 scale without ever materializing FP32 values or running RTN.
[[nodiscard]] Status read_packed_raw_slice(Inkling2Model &model,
                                           const luisa::inference::GgufTensorInfo &tensor,
                                           Inkling2WeightFormat format, uint64_t row0,
                                           uint32_t rows, uint32_t cols, uint32_t *words_out,
                                           float *scales_out) noexcept
{
    const auto type = static_cast<luisa::inference::GgufTensorType>(tensor.type);
    if (format == Inkling2WeightFormat::bf16 && type == luisa::inference::GgufTensorType::bf16)
    {
        const uint64_t row_bytes = static_cast<uint64_t>(cols) * 2u;
        const uint64_t total_bytes = static_cast<uint64_t>(rows) * row_bytes;
        if (total_bytes % 4u != 0u)
        {
            return err_weights(StatusCode::invalid_argument,
                               "BF16 raw passthrough needs a word-multiple payload");
        }
        const uint64_t bytes_per_chunk = std::max<uint64_t>(row_bytes, 8ull * 1024ull * 1024ull);
        const uint32_t chunk_rows = static_cast<uint32_t>(
            std::max<uint64_t>(1u, std::min<uint64_t>(rows, bytes_per_chunk / row_bytes)));
        luisa::vector<std::byte> scratch;
        for (uint32_t done = 0u; done < rows;)
        {
            const uint32_t count = std::min<uint32_t>(chunk_rows, rows - done);
            const uint64_t byte_offset = (row0 + done) * row_bytes;
            const size_t byte_count = static_cast<size_t>(count) * static_cast<size_t>(row_bytes);
            if (auto s = read_raw_slice(model, tensor, byte_offset, byte_count, scratch); !s.ok())
            {
                return s;
            }
            std::memcpy(reinterpret_cast<std::byte *>(words_out) +
                            static_cast<size_t>(done) * static_cast<size_t>(row_bytes),
                        scratch.data(), byte_count);
            done += count;
        }
        return Status::success();
    }
    if (format == Inkling2WeightFormat::q8_0 && type == luisa::inference::GgufTensorType::q8_0)
    {
        if (cols % 32u != 0u)
        {
            return err_weights(StatusCode::invalid_argument, "q8_0 raw passthrough requires K % 32 == 0");
        }
        const uint32_t blocks_per_row = cols / 32u;
        const uint64_t row_bytes = static_cast<uint64_t>(blocks_per_row) * 34u;
        const uint64_t words_per_row = static_cast<uint64_t>(cols) / 4u;
        const uint64_t bytes_per_chunk = std::max<uint64_t>(row_bytes, 8ull * 1024ull * 1024ull);
        const uint32_t chunk_rows = static_cast<uint32_t>(
            std::max<uint64_t>(1u, std::min<uint64_t>(rows, bytes_per_chunk / row_bytes)));
        luisa::vector<std::byte> scratch;
        for (uint32_t done = 0u; done < rows;)
        {
            const uint32_t count = std::min<uint32_t>(chunk_rows, rows - done);
            const uint64_t byte_offset = (row0 + done) * row_bytes;
            const size_t byte_count = static_cast<size_t>(count) * static_cast<size_t>(row_bytes);
            if (auto s = read_raw_slice(model, tensor, byte_offset, byte_count, scratch); !s.ok())
            {
                return s;
            }
            for (uint32_t r = 0u; r < count; ++r)
            {
                const auto *row = reinterpret_cast<const uint8_t *>(scratch.data() + r * row_bytes);
                uint32_t *dst_words = words_out + static_cast<size_t>(done + r) * words_per_row;
                float *dst_scales = scales_out != nullptr
                                        ? scales_out + static_cast<size_t>(done + r) * blocks_per_row
                                        : nullptr;
                for (uint32_t b = 0u; b < blocks_per_row; ++b)
                {
                    const uint8_t *block = row + b * 34u;
                    uint16_t scale_bits = 0u;
                    std::memcpy(&scale_bits, block, sizeof(uint16_t));
                    if (dst_scales != nullptr)
                    {
                        dst_scales[b] = luisa::inference::fp16_to_f32_fast(scale_bits);
                    }
                    const uint8_t *codes = block + 2u;
                    for (uint32_t w = 0u; w < 8u; ++w)
                    {
                        uint32_t packed = 0u;
                        for (uint32_t c = 0u; c < 4u; ++c)
                        {
                            packed |= static_cast<uint32_t>(codes[w * 4u + c]) << (8u * c);
                        }
                        dst_words[b * 8u + w] = packed;
                    }
                }
            }
            done += count;
        }
        return Status::success();
    }
    return err_weights(StatusCode::internal_error,
                       "raw passthrough called for a mismatched source/storage type");
}

// Pack `rows` rows of an open GGUF tensor chunk by chunk, so a 1.8 GB embedding
// table never materializes in FP32.
[[nodiscard]] Status pack_model_tensor(Inkling2Model &model,
                                       const luisa::inference::GgufTensorInfo &tensor,
                                       Inkling2WeightFormat format, uint32_t rows, uint32_t cols,
                                       uint32_t group, luisa::vector<uint32_t> &words,
                                       luisa::vector<float> &scales) noexcept
{
    auto word_count = inkling2_packed_matrix_words(format, cols, rows);
    auto scale_count = inkling2_matrix_scale_count(format, cols, rows, group);
    if (!word_count.ok())
    {
        return word_count.status;
    }
    if (!scale_count.ok())
    {
        return scale_count.status;
    }
    words.assign(static_cast<size_t>(*word_count.value), 0u);
    scales.assign(static_cast<size_t>(*scale_count.value), 0.0f);
    // Native-format passthrough: BF16 -> bf16 and Q8_0 -> q8_0 copy/convert the
    // stored bytes directly (bit-exact for both; no FP32 decode or RTN).
    const auto src_type = static_cast<luisa::inference::GgufTensorType>(tensor.type);
    if ((format == Inkling2WeightFormat::bf16 && src_type == luisa::inference::GgufTensorType::bf16) ||
        (format == Inkling2WeightFormat::q8_0 && src_type == luisa::inference::GgufTensorType::q8_0))
    {
        return read_packed_raw_slice(model, tensor, format, 0u, rows, cols, words.data(),
                                     scales.empty() ? nullptr : scales.data());
    }
    const uint32_t pack = inkling2_weight_pack(format);
    const uint64_t words_per_row = (cols + pack - 1u) / pack;
    const uint64_t scales_per_row = format == Inkling2WeightFormat::bf16 ? 0u
                                    : format == Inkling2WeightFormat::fp8_e4m3
                                        ? (cols + 63u) / 64u
                                    : format == Inkling2WeightFormat::q8_0
                                        ? cols / 32u
                                        : cols / group;
    constexpr uint32_t chunk_rows = 64u;
    luisa::vector<float> scratch;
    luisa::vector<uint32_t> chunk_words;
    luisa::vector<float> chunk_scales;
    for (uint32_t row0 = 0u; row0 < rows; row0 += chunk_rows)
    {
        const uint32_t count = row0 + chunk_rows <= rows ? chunk_rows : rows - row0;
        scratch.resize(static_cast<size_t>(count) * cols);
        if (auto s = model.read_rows_f32(tensor, row0, count, cols, scratch); !s.ok())
        {
            return s;
        }
        if (auto s = inkling2_pack_matrix_rtn(format, scratch, cols, count, group, chunk_words,
                                              chunk_scales);
            !s.ok())
        {
            return s;
        }
        std::memcpy(words.data() + static_cast<size_t>(row0) * words_per_row, chunk_words.data(),
                    chunk_words.size() * sizeof(uint32_t));
        if (scales_per_row > 0u)
        {
            std::memcpy(scales.data() + static_cast<size_t>(row0) * scales_per_row,
                        chunk_scales.data(), chunk_scales.size() * sizeof(float));
        }
    }
    return Status::success();
}

}// namespace

// ---------------------------------------------------------------------------
// Host planner.
// ---------------------------------------------------------------------------
Result<ReadOnlyBufferScheduleConfig> Inkling2WeightStore::compute_schedule_config(
    const Inkling2Geometry &geometry, const Inkling2WeightConfig &config,
    uint32_t sparse_tile_bytes, uint64_t persistent_bytes, uint64_t expert_bytes,
    bool is_vulkan) noexcept
{
    if (auto s = geometry.validate(); !s.ok())
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(s);
    }
    if (auto s = config.validate(); !s.ok())
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(s);
    }
    if (sparse_tile_bytes == 0u || sparse_tile_bytes % 4u != 0u)
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(err_weights(
            StatusCode::invalid_argument, "the probed sparse tile size is not a whole number of words",
            std::to_string(sparse_tile_bytes).c_str()));
    }
    const uint64_t budget = config.vram_budget_bytes;
    if (budget <= persistent_bytes)
    {
        return Result<ReadOnlyBufferScheduleConfig>::failure(err_weights(
            StatusCode::out_of_memory,
            "the VRAM budget cannot hold the persistent trunk",
            std::to_string(persistent_bytes).c_str() + luisa::string{" persistent > "} +
                std::to_string(budget).c_str()));
    }
    uint64_t page_bytes = align_up(std::max<uint64_t>(sparse_tile_bytes, 2ull * 1024ull * 1024ull),
                                   sparse_tile_bytes);
    if (!config.disable_offload)
    {
        const uint64_t pages_per_expert =
            (expert_bytes + page_bytes - 1u) / page_bytes;
        const uint64_t needed = pages_per_expert * page_bytes;
        if (budget - persistent_bytes < needed)
        {
            return Result<ReadOnlyBufferScheduleConfig>::failure(err_weights(
                StatusCode::out_of_memory,
                "the VRAM budget cannot hold one routed expert page",
                std::to_string(needed).c_str() + luisa::string{" needed, "} +
                    std::to_string(budget - persistent_bytes).c_str() + " free"));
        }
        // Vulkan caps live allocations (VkPhysicalDeviceLimits::maxMemoryAllocationCount),
        // so grow the page until the offload budget buys at most 3072 pages.
        if (is_vulkan)
        {
            while ((budget - persistent_bytes) / page_bytes > 3072ull &&
                   page_bytes < (1ull << 30))
            {
                page_bytes *= 2ull;
            }
        }
    }
    ReadOnlyBufferScheduleConfig sched;
    sched.max_reserved_bytes = budget;
    sched.page_bytes_hint = page_bytes;
    sched.max_arena_bytes = 256ull * 1024ull * 1024ull;
    sched.lru_weight = config.lru_weight;
    sched.importance_weight = config.importance_weight;
    sched.frequency_boost = config.frequency_boost;
    sched.preallocate_budget_ratio = config.preallocate_budget_ratio;
    sched.pack_small_buffers = config.pack_small_buffers;
    // Inkling-2 lazy expert factories produce one expert blob per page-in; the
    // manager may release those host bytes as soon as the upload completes so
    // host RAM never grows with the resident expert count.
    sched.release_factory_host_data_after_upload = true;
    return Result<ReadOnlyBufferScheduleConfig>::success(sched);
}

// ---------------------------------------------------------------------------
// Store construction.
// ---------------------------------------------------------------------------
Result<Inkling2WeightStore::Ptr> Inkling2WeightStore::create(compute::Device &device,
                                                             compute::Stream &stream,
                                                             const Inkling2Model &model,
                                                             const Inkling2WeightConfig &config,
                                                             Inkling2Model::Ptr owned_model) noexcept
{
    using R = Result<Ptr>;
    const auto &geometry = model.geometry();
    if (auto s = config.validate(); !s.ok())
    {
        return R::failure(s);
    }
    auto layout = Inkling2ExpertLayout::compute(geometry, config.format, config.w4_group);
    if (!layout.ok())
    {
        return R::failure(layout.status);
    }
    Ptr store{new (luisa::allocate_with_allocator<Inkling2WeightStore>()) Inkling2WeightStore{}};
    store->_geometry = geometry;
    store->_config = config;
    store->_format = config.format;
    store->_group = layout.value->scale_group;
    store->_expert_layout = *layout.value;
    store->_source_kind = SourceKind::gguf;
    // The model stays alive inside the store: the lazy expert factories re-read
    // it. When the caller transfers ownership we reuse that handle directly;
    // otherwise reopen the GGUF once (lightweight: mmap + manifest validation).
    if (owned_model != nullptr)
    {
        store->_model_source = std::move(owned_model);
    }
    else
    {
        auto owned = Inkling2Model::load(luisa::filesystem::path{luisa::to_string(model.path())});
        if (!owned.ok())
        {
            return R::failure(owned.status);
        }
        store->_model_source = std::move(*owned.value);
    }

    luisa::vector<ReadOnlyBufferRequest> requests;
    luisa::vector<PersistentSpec> specs;
    uint64_t persistent_bytes = 0u;
    for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
    {
        const auto role = static_cast<Inkling2TensorRole>(r);
        if (role == Inkling2TensorRole::ffn_gate_up_exps || role == Inkling2TensorRole::ffn_down_exps)
        {
            continue;
        }
        const uint32_t layer_count = inkling2_role_is_per_layer(role) ? geometry.num_physical_layers : 1u;
        for (uint32_t li = 0u; li < layer_count; ++li)
        {
            const uint32_t layer = inkling2_role_is_per_layer(role) ? li : kInkling2GlobalLayer;
            const auto *tensor = store->_model_source->tensor(role, layer);
            if (tensor == nullptr)
            {
                continue;// optional (exp_probs_b)
            }
            uint32_t rows = 0u;
            uint32_t cols = 0u;
            if (!inkling2_tensor_shape(role, layer, geometry, rows, cols))
            {
                continue;// role does not exist on this layer (e.g. SWA vs full, ip == 0, non-core)
            }
            const bool dense = inkling2_role_is_dense_f32(role);
            PersistentSpec spec;
            spec.role = role;
            spec.layer_slot = layer == kInkling2GlobalLayer ? geometry.num_physical_layers : layer;
            spec.rows = rows;
            spec.cols = cols;
            spec.dense = dense;
            ReadOnlyBufferRequest request;
            request.name = luisa::string{inkling2_tensor_role_name(role)} + "." +
                           std::to_string(spec.layer_slot).c_str();
            request.type = ReadOnlyBufferType::Persistent;
            request.alignment = 256u;
            if (dense)
            {
                luisa::vector<float> values(static_cast<size_t>(rows) * cols, 0.0f);
                if (auto s = store->_model_source->read_rows_f32(*tensor, 0u, rows, cols, values); !s.ok())
                {
                    return R::failure(s);
                }
                request.host_data.resize(values.size() * sizeof(float));
                std::memcpy(request.host_data.data(), values.data(), request.host_data.size());
            }
            else
            {
                spec.storage = resolve_persistent_storage(config.format, cols, layout.value->scale_group,
                                                          spec.group);
                if (auto s = check_packable(spec.storage, geometry, role, rows, cols, spec.group); !s.ok())
                {
                    return R::failure(s);
                }
                luisa::vector<uint32_t> words;
                luisa::vector<float> scales;
                if (auto s = pack_model_tensor(*store->_model_source, *tensor, spec.storage, rows,
                                               cols, spec.group, words, scales);
                    !s.ok())
                {
                    return R::failure(s);
                }
                request.host_data.clear();
                append_bytes(request.host_data, words.data(), words.size() * sizeof(uint32_t));
                const uint64_t scales_offset = align_up(request.host_data.size(), kPersistentAlign);
                if (scales_offset > request.host_data.size())
                {
                    append_zero(request.host_data, static_cast<size_t>(scales_offset - request.host_data.size()));
                }
                append_bytes(request.host_data, scales.data(), scales.size() * sizeof(float));
            }
            request.byte_size = request.host_data.size();
            persistent_bytes += request.host_data.size();
            requests.push_back(std::move(request));
            specs.push_back(spec);
        }
    }
    // Routed experts: one lazy Offload unit per (physical layer, expert).
    const uint64_t expert_count = static_cast<uint64_t>(geometry.num_physical_layers) *
                                  geometry.moe_num_experts;
    store->_offload_logical_bytes = expert_count * layout.value->total_bytes;
    store->_expert_names.reserve(static_cast<size_t>(expert_count));
    for (uint32_t ip = 0u; ip < geometry.num_physical_layers; ++ip)
    {
        for (uint32_t e = 0u; e < geometry.moe_num_experts; ++e)
        {
            const luisa::string name = luisa::string{"P"} + std::to_string(ip).c_str() + ".E" +
                                       std::to_string(e).c_str();
            store->_expert_names.push_back(name);
            ReadOnlyBufferRequest request;
            request.name = name;
            request.type = config.disable_offload ? ReadOnlyBufferType::Persistent
                                                  : ReadOnlyBufferType::Offload;
            request.byte_size = layout.value->total_bytes;
            request.alignment = 256u;
            request.importance = 1.0f;
            request.expected_access_frequency = 1u;
            if (config.disable_offload)
            {
                if (store->_offload_logical_bytes > kDisableOffloadHostCap)
                {
                    return R::failure(err_weights(
                        StatusCode::out_of_memory,
                        "--no-offload would need the whole routed-expert set in host RAM",
                        std::to_string(store->_offload_logical_bytes).c_str()));
                }
                auto blob = store->pack_expert(ip, e);
                if (!blob.ok())
                {
                    return R::failure(blob.status);
                }
                request.host_data = std::move(*blob.value);
            }
            else
            {
                const uint32_t layer = ip;
                const uint32_t expert = e;
                request.host_data_factory = [store = store.get(), layer, expert]() {
                    if (store == nullptr)
                    {
                        return luisa::inference::Result<luisa::vector<std::byte>>::failure(
                            err_weights(StatusCode::internal_error, "the weight store is gone"));
                    }
                    return store->pack_expert(layer, expert);
                };
            }
            requests.push_back(std::move(request));
        }
    }
    if (auto status = store->build(device, stream, std::move(requests), std::move(specs), config,
                                   persistent_bytes, layout.value->total_bytes);
        !status.ok())
    {
        return R::failure(status);
    }
    return R::success(std::move(store));
}

Result<Inkling2WeightStore::Ptr> Inkling2WeightStore::create_from_mock(
    compute::Device &device, compute::Stream &stream, const Inkling2MockCheckpoint &mock,
    const Inkling2WeightConfig &config) noexcept
{
    using R = Result<Ptr>;
    const auto &geometry = mock.geometry();
    if (auto s = config.validate(); !s.ok())
    {
        return R::failure(s);
    }
    auto layout = Inkling2ExpertLayout::compute(geometry, config.format, config.w4_group);
    if (!layout.ok())
    {
        return R::failure(layout.status);
    }
    Ptr store{new (luisa::allocate_with_allocator<Inkling2WeightStore>()) Inkling2WeightStore{}};
    store->_geometry = geometry;
    store->_config = config;
    store->_format = config.format;
    store->_group = layout.value->scale_group;
    store->_expert_layout = *layout.value;
    store->_source_kind = SourceKind::mock;
    store->_mock_source = luisa::make_unique<Inkling2MockCheckpoint>(mock);

    luisa::vector<ReadOnlyBufferRequest> requests;
    luisa::vector<PersistentSpec> specs;
    uint64_t persistent_bytes = 0u;
    for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
    {
        const auto role = static_cast<Inkling2TensorRole>(r);
        if (role == Inkling2TensorRole::ffn_gate_up_exps || role == Inkling2TensorRole::ffn_down_exps)
        {
            continue;
        }
        const uint32_t layer_count = inkling2_role_is_per_layer(role) ? geometry.num_physical_layers : 1u;
        for (uint32_t li = 0u; li < layer_count; ++li)
        {
            const uint32_t layer = inkling2_role_is_per_layer(role) ? li : kInkling2GlobalLayer;
            const float *values = store->_mock_source->weights().tensor(role, layer);
            if (values == nullptr)
            {
                continue;
            }
            uint32_t rows = 0u;
            uint32_t cols = 0u;
            if (!inkling2_tensor_shape(role, layer, geometry, rows, cols))
            {
                return R::failure(err_weights(StatusCode::internal_error, "missing manifest shape"));
            }
            const bool dense = inkling2_role_is_dense_f32(role);
            PersistentSpec spec;
            spec.role = role;
            spec.layer_slot = layer == kInkling2GlobalLayer ? geometry.num_physical_layers : layer;
            spec.rows = rows;
            spec.cols = cols;
            spec.dense = dense;
            ReadOnlyBufferRequest request;
            request.name = luisa::string{inkling2_tensor_role_name(role)} + "." +
                           std::to_string(spec.layer_slot).c_str();
            request.type = ReadOnlyBufferType::Persistent;
            request.alignment = 256u;
            if (dense)
            {
                request.host_data.resize(static_cast<size_t>(rows) * cols * sizeof(float));
                std::memcpy(request.host_data.data(), values, request.host_data.size());
            }
            else
            {
                spec.storage = resolve_persistent_storage(config.format, cols, layout.value->scale_group,
                                                          spec.group);
                if (auto s = check_packable(spec.storage, geometry, role, rows, cols, spec.group); !s.ok())
                {
                    return R::failure(s);
                }
                luisa::vector<uint32_t> words;
                luisa::vector<float> scales;
                if (auto s = pack_host_tensor(spec.storage, values, rows, cols, spec.group, words,
                                              scales);
                    !s.ok())
                {
                    return R::failure(s);
                }
                append_bytes(request.host_data, words.data(), words.size() * sizeof(uint32_t));
                const uint64_t scales_offset = align_up(request.host_data.size(), kPersistentAlign);
                if (scales_offset > request.host_data.size())
                {
                    append_zero(request.host_data, static_cast<size_t>(scales_offset - request.host_data.size()));
                }
                append_bytes(request.host_data, scales.data(), scales.size() * sizeof(float));
            }
            request.byte_size = request.host_data.size();
            persistent_bytes += request.host_data.size();
            requests.push_back(std::move(request));
            specs.push_back(spec);
        }
    }
    const uint64_t expert_count = static_cast<uint64_t>(geometry.num_physical_layers) *
                                  geometry.moe_num_experts;
    store->_offload_logical_bytes = expert_count * layout.value->total_bytes;
    store->_expert_names.reserve(static_cast<size_t>(expert_count));
    for (uint32_t ip = 0u; ip < geometry.num_physical_layers; ++ip)
    {
        for (uint32_t e = 0u; e < geometry.moe_num_experts; ++e)
        {
            const luisa::string name = luisa::string{"P"} + std::to_string(ip).c_str() + ".E" +
                                       std::to_string(e).c_str();
            store->_expert_names.push_back(name);
            ReadOnlyBufferRequest request;
            request.name = name;
            request.type = config.disable_offload ? ReadOnlyBufferType::Persistent
                                                  : ReadOnlyBufferType::Offload;
            request.byte_size = layout.value->total_bytes;
            request.alignment = 256u;
            if (config.disable_offload)
            {
                if (store->_offload_logical_bytes > kDisableOffloadHostCap)
                {
                    return R::failure(err_weights(
                        StatusCode::out_of_memory,
                        "--no-offload would need the whole routed-expert set in host RAM"));
                }
                auto blob = store->pack_expert(ip, e);
                if (!blob.ok())
                {
                    return R::failure(blob.status);
                }
                request.host_data = std::move(*blob.value);
            }
            else
            {
                const uint32_t layer = ip;
                const uint32_t expert = e;
                request.host_data_factory = [store = store.get(), layer, expert]() {
                    if (store == nullptr)
                    {
                        return luisa::inference::Result<luisa::vector<std::byte>>::failure(
                            err_weights(StatusCode::internal_error, "the weight store is gone"));
                    }
                    return store->pack_expert(layer, expert);
                };
            }
            requests.push_back(std::move(request));
        }
    }
    if (auto status = store->build(device, stream, std::move(requests), std::move(specs), config,
                                   persistent_bytes, layout.value->total_bytes);
        !status.ok())
    {
        return R::failure(status);
    }
    return R::success(std::move(store));
}

Result<Inkling2WeightStore::Ptr> Inkling2WeightStore::create_from_perf_mock(
    compute::Device &device, compute::Stream &stream, const Inkling2PerfMockProvider &provider,
    const Inkling2WeightConfig &config) noexcept
{
    using R = Result<Ptr>;
    const auto &geometry = provider.geometry();
    if (auto s = config.validate(); !s.ok())
    {
        return R::failure(s);
    }
    auto layout = Inkling2ExpertLayout::compute(geometry, config.format, config.w4_group);
    if (!layout.ok())
    {
        return R::failure(layout.status);
    }
    Ptr store{new (luisa::allocate_with_allocator<Inkling2WeightStore>()) Inkling2WeightStore{}};
    store->_geometry = geometry;
    store->_config = config;
    store->_format = config.format;
    store->_group = layout.value->scale_group;
    store->_expert_layout = *layout.value;
    store->_source_kind = SourceKind::perf;
    store->_perf_source_ptr = &provider;

    luisa::vector<ReadOnlyBufferRequest> requests;
    luisa::vector<PersistentSpec> specs;
    uint64_t persistent_bytes = 0u;
    for (uint32_t r = 0u; r < kInkling2RoleCount; ++r)
    {
        const auto role = static_cast<Inkling2TensorRole>(r);
        if (role == Inkling2TensorRole::ffn_gate_up_exps || role == Inkling2TensorRole::ffn_down_exps)
        {
            continue;
        }
        const uint32_t layer_count = inkling2_role_is_per_layer(role) ? geometry.num_physical_layers : 1u;
        for (uint32_t li = 0u; li < layer_count; ++li)
        {
            const uint32_t layer = inkling2_role_is_per_layer(role) ? li : kInkling2GlobalLayer;
            uint32_t rows = 0u;
            uint32_t cols = 0u;
            if (!inkling2_tensor_shape(role, layer, geometry, rows, cols))
            {
                continue;// role does not exist on this layer (SWA vs full, ip == 0, non-core)
            }
            const bool dense = inkling2_role_is_dense_f32(role);
            PersistentSpec spec;
            spec.role = role;
            spec.layer_slot = layer == kInkling2GlobalLayer ? geometry.num_physical_layers : layer;
            spec.rows = rows;
            spec.cols = cols;
            spec.dense = dense;
            ReadOnlyBufferRequest request;
            request.name = luisa::string{inkling2_tensor_role_name(role)} + "." +
                           std::to_string(spec.layer_slot).c_str();
            request.type = ReadOnlyBufferType::Persistent;
            request.alignment = 256u;
            if (dense)
            {
                auto values = store->_perf_source_ptr->dense_persistent(role, layer);
                if (!values.ok())
                {
                    return R::failure(values.status);
                }
                request.host_data.resize(values.value->size() * sizeof(float));
                std::memcpy(request.host_data.data(), values.value->data(), request.host_data.size());
            }
            else
            {
                spec.storage = resolve_persistent_storage(config.format, cols, layout.value->scale_group,
                                                          spec.group);
                if (auto s = check_packable(spec.storage, geometry, role, rows, cols, spec.group); !s.ok())
                {
                    return R::failure(s);
                }
                auto packed = store->_perf_source_ptr->packed_persistent(role, layer, spec.storage,
                                                                         spec.group);
                if (!packed.ok())
                {
                    return R::failure(packed.status);
                }
                append_bytes(request.host_data, packed.value->words.data(),
                             packed.value->words.size() * sizeof(uint32_t));
                const uint64_t scales_offset = align_up(request.host_data.size(), kPersistentAlign);
                if (scales_offset > request.host_data.size())
                {
                    append_zero(request.host_data, static_cast<size_t>(scales_offset - request.host_data.size()));
                }
                append_bytes(request.host_data, packed.value->scales.data(),
                             packed.value->scales.size() * sizeof(float));
            }
            request.byte_size = request.host_data.size();
            persistent_bytes += request.host_data.size();
            requests.push_back(std::move(request));
            specs.push_back(spec);
        }
    }
    const uint64_t expert_count = static_cast<uint64_t>(geometry.num_physical_layers) *
                                  geometry.moe_num_experts;
    store->_offload_logical_bytes = expert_count * layout.value->total_bytes;
    store->_expert_names.reserve(static_cast<size_t>(expert_count));
    for (uint32_t ip = 0u; ip < geometry.num_physical_layers; ++ip)
    {
        for (uint32_t e = 0u; e < geometry.moe_num_experts; ++e)
        {
            const luisa::string name = luisa::string{"P"} + std::to_string(ip).c_str() + ".E" +
                                       std::to_string(e).c_str();
            store->_expert_names.push_back(name);
            ReadOnlyBufferRequest request;
            request.name = name;
            request.type = ReadOnlyBufferType::Offload;
            request.byte_size = layout.value->total_bytes;
            request.alignment = 256u;
            const uint32_t layer = ip;
            const uint32_t expert = e;
            request.host_data_factory = [store = store.get(), layer, expert]() {
                if (store == nullptr)
                {
                    return luisa::inference::Result<luisa::vector<std::byte>>::failure(
                        err_weights(StatusCode::internal_error, "the weight store is gone"));
                }
                return store->pack_expert(layer, expert);
            };
            requests.push_back(std::move(request));
        }
    }
    if (auto status = store->build(device, stream, std::move(requests), std::move(specs), config,
                                   persistent_bytes, layout.value->total_bytes);
        !status.ok())
    {
        return R::failure(status);
    }
    return R::success(std::move(store));
}

Status Inkling2WeightStore::build(compute::Device &device, compute::Stream &stream,
                                    luisa::vector<ReadOnlyBufferRequest> &&requests,
                                    luisa::vector<PersistentSpec> &&specs,
                                    const Inkling2WeightConfig &config, uint64_t persistent_bytes,
                                    uint64_t expert_bytes) noexcept
{
    // ---- schedule config -----------------------------------------------------
    const uint32_t tile = config.sparse_tile_bytes;
    const bool is_vulkan = device.backend_name() == "vk" || device.backend_name() == "vulkan";
    auto sched = compute_schedule_config(_geometry, config, tile, persistent_bytes, expert_bytes,
                                        is_vulkan);
    if (!sched.ok())
    {
        return sched.status;
    }
    // ---- schedule: dense persistent arenas + sparse expert arenas -----------
    if (auto s = _manager.schedule(device, stream, std::move(requests), *sched.value); !s.ok())
    {
        return s;
    }
    const auto stats = _manager.stats();
    _page_bytes = stats.page_size_bytes;
    const uint64_t pages_per_expert = _page_bytes == 0u
                                          ? 1u
                                          : (expert_bytes + _page_bytes - 1u) / _page_bytes;
    _max_wave_experts = static_cast<uint32_t>(
        std::max<uint64_t>(1ull, static_cast<uint64_t>(stats.max_physical_pages) / pages_per_expert));
    // ---- resolve the persistent views ---------------------------------------
    _persistent.assign(specs.size(), Inkling2PersistentTensor{});
    _persistent_roles.resize(specs.size());
    _persistent_layer_slots.resize(specs.size());
    for (size_t i = 0u; i < specs.size(); ++i)
    {
        const auto &spec = specs[i];
        const luisa::string request_name = luisa::string{inkling2_tensor_role_name(spec.role)} + "." +
                                           std::to_string(spec.layer_slot).c_str();
        auto &tensor = _persistent[i];
        tensor.rows = spec.rows;
        tensor.cols = spec.cols;
        tensor.storage = spec.storage;
        tensor.scale_group = spec.group;
        tensor.is_dense = spec.dense;
        if (spec.dense)
        {
            auto view = _manager.get_buffer_view<float>(request_name);
            if (!view.ok())
            {
                return view.status;
            }
            tensor.f32 = *view.value;
        }
        else
        {
            auto blob = _manager.get_buffer_view<uint32_t>(request_name);
            if (!blob.ok())
            {
                return blob.status;
            }
            auto word_count = inkling2_packed_matrix_words(spec.storage, spec.cols, spec.rows);
            auto scale_count = inkling2_matrix_scale_count(spec.storage, spec.cols, spec.rows,
                                                           spec.group);
            if (!word_count.ok())
            {
                return word_count.status;
            }
            if (!scale_count.ok())
            {
                return scale_count.status;
            }
            tensor.data = blob.value->subview(0u, static_cast<size_t>(*word_count.value));
            if (*scale_count.value > 0u)
            {
                const uint64_t scales_offset =
                    align_up(*word_count.value * sizeof(uint32_t), kPersistentAlign) / sizeof(uint32_t);
                tensor.scales = blob.value->subview(static_cast<size_t>(scales_offset),
                                                    static_cast<size_t>(*scale_count.value))
                                    .as<float>();
            }
        }
        _persistent_roles[i] = spec.role;
        _persistent_layer_slots[i] = spec.layer_slot;
    }
    _persistent_bytes = persistent_bytes;
    return Status::success();
}

const Inkling2PersistentTensor *Inkling2WeightStore::persistent(Inkling2TensorRole role,
                                                                uint32_t layer) const noexcept
{
    const uint32_t slot = layer == kInkling2GlobalLayer ? _geometry.num_physical_layers : layer;
    for (size_t i = 0u; i < _persistent.size(); ++i)
    {
        if (_persistent_roles[i] == role && _persistent_layer_slots[i] == slot)
        {
            return &_persistent[i];
        }
    }
    return nullptr;
}

const luisa::string &Inkling2WeightStore::expert_name(uint32_t layer, uint32_t expert) noexcept
{
    static const luisa::string empty;
    const uint64_t index = static_cast<uint64_t>(layer) * _geometry.moe_num_experts + expert;
    return index < _expert_names.size() ? _expert_names[static_cast<size_t>(index)] : empty;
}

bool Inkling2WeightStore::is_expert_resident(uint32_t layer, uint32_t expert) const noexcept
{
    if (layer >= _geometry.num_physical_layers || expert >= _geometry.moe_num_experts)
    {
        return false;
    }
    const auto &name = const_cast<Inkling2WeightStore *>(this)->expert_name(layer, expert);
    return !name.empty() && _manager.is_resident(name);
}

Result<luisa::vector<std::byte>> Inkling2WeightStore::pack_expert(uint32_t layer,
                                                                uint32_t expert) const noexcept
{
    using R = luisa::inference::Result<luisa::vector<std::byte>>;
    const auto &layout = _expert_layout;
    const uint32_t H = _geometry.hidden_size;
    const uint32_t I = _geometry.moe_intermediate_size;
    luisa::vector<std::byte> blob(static_cast<size_t>(layout.total_bytes), std::byte{0u});
    auto *words = reinterpret_cast<uint32_t *>(blob.data());
    auto *scale_floats = reinterpret_cast<float *>(blob.data());
    luisa::vector<uint32_t> gate_words;
    luisa::vector<float> gate_scales;
    luisa::vector<uint32_t> down_words;
    luisa::vector<float> down_scales;
    switch (_source_kind)
    {
        case SourceKind::mock:
        {
            const float *gate = _mock_source->weights().expert_gate_up(layer, expert);
            const float *down = _mock_source->weights().expert_down(layer, expert);
            if (gate == nullptr || down == nullptr)
            {
                return R::failure(err_weights(StatusCode::internal_error, "mock expert data is missing"));
            }
            if (auto s = pack_host_tensor(_format, gate, layout.gate_up_rows, layout.gate_up_cols,
                                          layout.scale_group, gate_words, gate_scales);
                !s.ok())
            {
                return R::failure(s);
            }
            if (auto s = pack_host_tensor(_format, down, layout.down_rows, layout.down_cols,
                                          layout.scale_group, down_words, down_scales);
                !s.ok())
            {
                return R::failure(s);
            }
            break;
        }
        case SourceKind::gguf:
        {
            const auto *gate_tensor = _model_source->expert_tensor(layer, true);
            const auto *down_tensor = _model_source->expert_tensor(layer, false);
            if (gate_tensor == nullptr || down_tensor == nullptr)
            {
                return R::failure(err_weights(StatusCode::internal_error, "GGUF expert tensor is missing"));
            }
            // Native-format passthrough: a BF16 expert stored as BF16 (or Q8_0
            // stored as Q8_0) is copied/converted straight from the stored bytes
            // into the atomic blob, with no FP32 decode/RTN repack.
            const auto raw_ok = [this](const luisa::inference::GgufTensorInfo *t) noexcept {
                return (_format == Inkling2WeightFormat::bf16 &&
                        t->type == static_cast<uint32_t>(luisa::inference::GgufTensorType::bf16)) ||
                       (_format == Inkling2WeightFormat::q8_0 &&
                        t->type == static_cast<uint32_t>(luisa::inference::GgufTensorType::q8_0));
            };
            if (raw_ok(gate_tensor) && raw_ok(down_tensor))
            {
                auto *gate_words = words + layout.gate_up_word_offset;
                auto *down_words = words + layout.down_word_offset;
                float *gate_scales = layout.scales_gate_up_words != 0u
                                         ? scale_floats + layout.scales_gate_up_word_offset
                                         : nullptr;
                float *down_scales = layout.scales_gate_up_words != 0u
                                         ? scale_floats + layout.scales_down_word_offset
                                         : nullptr;
                if (auto s = read_packed_raw_slice(
                        *_model_source, *gate_tensor, _format,
                        static_cast<uint64_t>(expert) * layout.gate_up_rows,
                        static_cast<uint32_t>(layout.gate_up_rows),
                        static_cast<uint32_t>(layout.gate_up_cols), gate_words, gate_scales);
                    !s.ok())
                {
                    return R::failure(s);
                }
                if (auto s = read_packed_raw_slice(
                        *_model_source, *down_tensor, _format,
                        static_cast<uint64_t>(expert) * layout.down_rows,
                        static_cast<uint32_t>(layout.down_rows),
                        static_cast<uint32_t>(layout.down_cols), down_words, down_scales);
                    !s.ok())
                {
                    return R::failure(s);
                }
                return R::success(std::move(blob));
            }
            luisa::vector<float> gate_f32(static_cast<size_t>(layout.gate_up_rows) * layout.gate_up_cols);
            luisa::vector<float> down_f32(static_cast<size_t>(layout.down_rows) * layout.down_cols);
            if (auto s = _model_source->read_rows_f32(*gate_tensor,
                                                      static_cast<uint64_t>(expert) * layout.gate_up_rows,
                                                      layout.gate_up_rows, H, gate_f32);
                !s.ok())
            {
                return R::failure(s);
            }
            if (auto s = _model_source->read_rows_f32(*down_tensor,
                                                      static_cast<uint64_t>(expert) * layout.down_rows,
                                                      layout.down_rows, I, down_f32);
                !s.ok())
            {
                return R::failure(s);
            }
            if (auto s = pack_host_tensor(_format, gate_f32.data(), layout.gate_up_rows,
                                          layout.gate_up_cols, layout.scale_group, gate_words,
                                          gate_scales);
                !s.ok())
            {
                return R::failure(s);
            }
            if (auto s = pack_host_tensor(_format, down_f32.data(), layout.down_rows,
                                          layout.down_cols, layout.scale_group, down_words,
                                          down_scales);
                !s.ok())
            {
                return R::failure(s);
            }
            break;
        }
        case SourceKind::perf:
        {
            if (_perf_source_ptr == nullptr)
            {
                return R::failure(err_weights(StatusCode::internal_error, "mock provider is gone"));
            }
            return _perf_source_ptr->expert_blob(layer, expert);
        }
    }
    std::memcpy(words + layout.gate_up_word_offset, gate_words.data(),
                gate_words.size() * sizeof(uint32_t));
    std::memcpy(words + layout.down_word_offset, down_words.data(),
                down_words.size() * sizeof(uint32_t));
    if (layout.scales_gate_up_words > 0u)
    {
        std::memcpy(scale_floats + layout.scales_gate_up_word_offset, gate_scales.data(),
                    gate_scales.size() * sizeof(float));
        std::memcpy(scale_floats + layout.scales_down_word_offset, down_scales.data(),
                    down_scales.size() * sizeof(float));
    }
    return R::success(std::move(blob));
}

Result<Inkling2WeightStore::ExpertWaveGuard> Inkling2WeightStore::acquire_expert_wave(
    uint32_t layer, luisa::span<const uint32_t> expert_ids) noexcept
{
    using R = Result<ExpertWaveGuard>;
    if (layer >= _geometry.num_physical_layers)
    {
        return R::failure(err_weights(StatusCode::invalid_argument, "expert layer out of range"));
    }
    if (expert_ids.empty())
    {
        return R::success(ExpertWaveGuard{});
    }
    // Deduplicate in first-seen order (a token may route two slots to one expert
    // only through a bug; dedup keeps the wave minimal and the accounting exact).
    luisa::vector<uint32_t> unique_ids;
    unique_ids.reserve(expert_ids.size());
    for (const uint32_t id : expert_ids)
    {
        if (id >= _geometry.moe_num_experts)
        {
            return R::failure(err_weights(StatusCode::invalid_argument,
                                          "router produced an out-of-range expert id",
                                          std::to_string(id).c_str()));
        }
        bool seen = false;
        for (const uint32_t existing : unique_ids)
        {
            if (existing == id)
            {
                seen = true;
                break;
            }
        }
        if (!seen)
        {
            unique_ids.push_back(id);
        }
    }
    if (unique_ids.size() > _max_wave_experts)
    {
        return R::failure(err_weights(
            StatusCode::out_of_memory, "the expert wave does not fit the offload budget",
            std::to_string(unique_ids.size()).c_str() + luisa::string{" > "} +
                std::to_string(_max_wave_experts).c_str()));
    }
    const auto before = _manager.stats();
    uint64_t hits = 0u;
    luisa::vector<luisa::string_view> names;
    names.reserve(unique_ids.size());
    for (const uint32_t id : unique_ids)
    {
        const auto &name = expert_name(layer, id);
        if (_manager.is_resident(name))
        {
            ++hits;
        }
        names.push_back(name);
    }
    if (auto s = _manager.prepare(names); !s.ok())
    {
        return R::failure(s);
    }
    ExpertWaveGuard guard;
    guard._store = this;
    guard._layer = layer;
    guard._pins.reserve(unique_ids.size());
    guard._views.reserve(unique_ids.size());
    for (const uint32_t id : unique_ids)
    {
        auto pin = _manager.acquire_pinned(expert_name(layer, id));
        if (!pin.ok())
        {
            return R::failure(pin.status);
        }
        guard._pins.emplace_back(std::move(*pin.value));
        auto blob = _manager.get_buffer_view<uint32_t>(expert_name(layer, id));
        if (!blob.ok())
        {
            return R::failure(blob.status);
        }
        Inkling2ExpertViews views;
        views.layer = layer;
        views.expert_id = id;
        const auto &L = _expert_layout;
        views.gate_up = blob.value->subview(static_cast<size_t>(L.gate_up_word_offset),
                                            static_cast<size_t>(L.gate_up_words));
        views.down = blob.value->subview(static_cast<size_t>(L.down_word_offset),
                                         static_cast<size_t>(L.down_words));
        if (L.scales_gate_up_words != 0u)
        {
            views.scales_gate_up =
                blob.value->subview(static_cast<size_t>(L.scales_gate_up_word_offset),
                                    static_cast<size_t>(L.scales_gate_up_words))
                    .as<float>();
            views.scales_down =
                blob.value->subview(static_cast<size_t>(L.scales_down_word_offset),
                                    static_cast<size_t>(L.scales_down_words))
                    .as<float>();
        }
        guard._views.emplace_back(std::move(views));
    }
    const auto after = _manager.stats();
    guard._cache_hits = hits;
    guard._cache_misses = unique_ids.size() - hits;
    guard._evictions_delta = after.eviction_count - before.eviction_count;
    guard._upload_bytes_delta = after.upload_bytes - before.upload_bytes;
    _cache_hits += hits;
    _cache_misses += guard._cache_misses;
    return R::success(std::move(guard));
}

}// namespace luisa::inkling2
