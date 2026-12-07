#pragma once
// Qwen3.5-4B shared engine layer -- optional GDeflate sidecar (`.dsgk`).
//
// opt_plan/10-memory-optimization.md section 3b.8. The GGUF stays the single
// source of truth: this container is an *additive accelerator* that stores the
// already-compressed bytes of the tensors whose GGUF layout is also their device
// layout (Path A). Nothing is rewritten, nothing is shadowed: the sidecar is only
// used after its header and per-tensor table have been validated against the
// open `GgufReader` (offset, uncompressed size, ordinal).
//
// Container (little-endian):
//   header  { 'D','S','G','K', u32 version, u32 codec, u64 uncompressed_total,
//             u32 tensor_count, u32 reserved }
//   tensor  x tensor_count  { u32 ordinal, u64 gguf_offset, u64 uncompressed_bytes,
//                             u32 chunk_count }
//   chunk   x total_chunks  { u64 dst_offset, u32 uncompressed_bytes,
//                             u64 compressed_offset, u32 compressed_bytes }
//   payload: the concatenated compressed containers (one per chunk).
//
// One compressed container per *chunk*, never per tensor: a GDeflate container is
// self-describing and cannot be sliced, and one container per tensor would exceed
// the DX staging cap for the big matrices.
//
// Host-only except the compressor injection point, so the round-trip unit test
// runs without a device (the test supplies a trivial compressor).

#include <cstdint>

#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/vector.h>

#include "qwen/common.h"
#include "qwen/gguf.h"
#include "qwen/host_arena.h"
#include "qwen/model.h"

namespace luisa::compute {
class Device;
}// namespace luisa::compute

namespace luisa::qwen {

inline constexpr uint32_t kQwenDsgkVersion = 1u;
inline constexpr uint32_t kQwenDsgkCodecGDeflate = 1u;
inline constexpr uint64_t kQwenDsgkDefaultChunkBytes = 64ull * 1024ull * 1024ull;
inline constexpr uint64_t kQwenDsgkMaxFileBytes = 64ull * 1024ull * 1024ull * 1024ull;

struct QwenDsSidecarChunk {
    uint64_t dst_offset{0};        // byte offset inside the destination tensor
    uint32_t uncompressed_bytes{0};
    uint64_t compressed_offset{0}; // byte offset inside the sidecar file
    uint32_t compressed_bytes{0};
};

struct QwenDsSidecarEntry {
    uint32_t ordinal{0};        // position in the GGUF tensor table
    uint64_t gguf_offset{0};    // the tensor's payload offset in the GGUF
    uint64_t uncompressed_bytes{0};
    luisa::vector<QwenDsSidecarChunk> chunks;
};

// A parsed, structurally validated sidecar. The whole file is held in one owned
// host blob (it is read once and streamed out by the DMA engine).
class QwenDsSidecar {
public:
    // Parses the header/tables and checks every internal invariant (magic,
    // version, codec, chunk tables inside the payload, chunk tiling). A corrupted
    // or truncated file is a recoverable `invalid_argument`/`io_error`.
    [[nodiscard]] static Result<QwenDsSidecar> open(const luisa::filesystem::path &path);

    // Validates the tensor table against the GGUF + the exact refs being uploaded:
    // ordinal order, GGUF payload offset and uncompressed size must match, and the
    // chunk table must tile the whole destination. A mismatch is `invalid_argument`
    // -- never a silent raw read.
    [[nodiscard]] Status validate_against(const GgufReader &reader,
                                          luisa::span<const QwenTensorRef> refs) const;

    [[nodiscard]] luisa::span<const QwenDsSidecarEntry> entries() const noexcept { return _entries; }
    [[nodiscard]] uint64_t payload_bytes() const noexcept { return _payload_total; }
    [[nodiscard]] uint64_t uncompressed_bytes() const noexcept { return _uncompressed_total; }
    [[nodiscard]] uint32_t codec() const noexcept { return _codec; }
    [[nodiscard]] bool valid() const noexcept { return !_entries.empty(); }

private:
    QwenStagingBlob _bytes;
    luisa::vector<QwenDsSidecarEntry> _entries;
    uint32_t _codec{0};
    uint64_t _uncompressed_total{0};
    uint64_t _payload_total{0};
};

// Codec injection point: the loader uses the DStorageExt GDeflate compressor (the
// same wire format `dstorage.dll` produces); the unit test uses a trivial one so
// the container logic is verified without a device.
class QwenDsCompressor {
public:
    virtual ~QwenDsCompressor() noexcept = default;
    [[nodiscard]] virtual size_t compress_bound(size_t input_bytes) const noexcept = 0;
    [[nodiscard]] virtual size_t compress(const void *src, size_t src_bytes,
                                          void *dst, size_t dst_capacity) noexcept = 0;
};

// Allocator-safe owner of a compressor (allocate/free stay in ds_sidecar.cpp).
struct QwenDsCompressorDeleter {
    void operator()(QwenDsCompressor *compressor) const noexcept;
};
using QwenDsCompressorPtr = luisa::unique_ptr<QwenDsCompressor, QwenDsCompressorDeleter>;

// The production codec: `DStorageExt::create_compressor(GDeflate)`, i.e. exactly
// the bits `dstorage.dll` (and therefore the loader) understands. A backend
// without GDeflate returns `unsupported` -- the sidecar is optional, so the pack
// tool reports it instead of producing an unusable file.
[[nodiscard]] Result<QwenDsCompressorPtr> qwen_make_dstorage_compressor(
    compute::Device &device, uint32_t quality = 1u, uint32_t threads = 0u);

struct QwenDsSidecarWriteOptions {
    uint64_t chunk_bytes{kQwenDsgkDefaultChunkBytes};
};

// Writes the sidecar for every ref that the uploader would move with Path A (the
// ones whose GGUF bytes are already the device bytes). Each chunk is compressed
// independently. `payload_out` (optional) receives the compressed payload bytes.
[[nodiscard]] Status qwen_write_ds_sidecar(const luisa::filesystem::path &out,
                                           const GgufReader &reader,
                                           luisa::span<const QwenTensorRef> refs,
                                           QwenDsCompressor &compressor,
                                           const QwenDsSidecarWriteOptions &options,
                                           uint64_t *payload_out = nullptr);

// The default path of a model's sidecar: `data/model.gguf` -> `data/model.dsgk`.
[[nodiscard]] luisa::filesystem::path qwen_ds_sidecar_path(
    const luisa::filesystem::path &gguf_path) noexcept;

}// namespace luisa::qwen
