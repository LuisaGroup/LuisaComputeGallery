// Synthetic weight upload through the device arena + DStorage pipeline
// (opt_plan/10 section 6, `test_qwen_weights_device`).
//
// argv[1] is the backend (cuda | dx | vk). A three-tensor GGUF is written to the
// temp directory (a BF16 matrix -> Path A, an F32 vector -> Path A, a BF16 vector
// -> Path B), uploaded through `QwenDeviceWeights::upload_tensors`, and every
// tensor is read back through the COMPUTE stream and compared bit-exactly with the
// bytes that were written. No checkpoint is needed.

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <luisa/core/logging.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "qwen/common.h"
#include "qwen/gguf.h"
#include "qwen/weights.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;

namespace {

int g_failures = 0;

void expect(bool condition, const char *what) noexcept {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        g_failures++;
    }
}

[[nodiscard]] uint8_t pattern_byte(uint64_t i) noexcept {
    auto v = static_cast<uint32_t>(i) * 2654435761u + 0x9e3779b9u;
    return static_cast<uint8_t>((v >> 9u) ^ v);
}

template<typename T>
void put(std::ofstream &out, T value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(T));
}

struct SyntheticTensor {
    luisa::string name;
    uint32_t type;
    luisa::vector<uint64_t> dims;
    luisa::vector<std::byte> payload;
};

// A GGUF v3 file with no metadata and the given tensors (32-byte aligned data
// section), which is everything `GgufReader::open` + the uploader need.
[[nodiscard]] std::filesystem::path write_gguf(const luisa::vector<SyntheticTensor> &tensors) {
    auto path = std::filesystem::temp_directory_path() / "qwen_weights_device.gguf";
    std::ofstream out{path, std::ios::binary | std::ios::trunc};
    put<uint32_t>(out, 0x46554747u);// magic
    put<uint32_t>(out, 3u);         // version
    put<uint64_t>(out, tensors.size());
    put<uint64_t>(out, 0u);// metadata entries
    uint64_t offset = 0u;
    for (const auto &tensor : tensors) {
        put<uint64_t>(out, tensor.name.size());
        out.write(tensor.name.data(), static_cast<std::streamsize>(tensor.name.size()));
        put<uint32_t>(out, static_cast<uint32_t>(tensor.dims.size()));
        for (auto d : tensor.dims) { put<uint64_t>(out, d); }
        put<uint32_t>(out, tensor.type);
        put<uint64_t>(out, offset);
        offset += tensor.payload.size();
    }
    auto pos = static_cast<uint64_t>(out.tellp());
    while (pos % 32u != 0u) {
        const char zero = 0;
        out.write(&zero, 1);
        ++pos;
    }
    for (const auto &tensor : tensors) {
        out.write(reinterpret_cast<const char *>(tensor.payload.data()),
                  static_cast<std::streamsize>(tensor.payload.size()));
    }
    out.close();
    return path;
}

}// namespace

int main(int argc, char **argv) {
    if (argc <= 1) {
        std::printf("usage: test_qwen_weights_device <backend>\n");
        return 1;
    }
    Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    if (!device) {
        std::printf("FAIL: cannot create a %s device\n", argv[1]);
        return 1;
    }
    auto stream = device.create_stream();

    luisa::vector<SyntheticTensor> tensors;
    {
        // BF16 matrix [4, 3] -> bf16_packed (Path A: the GGUF bytes are the device bytes).
        SyntheticTensor t;
        t.name = "blk.0.ffn_gate.weight";
        t.type = 30u;
        t.dims = {4u, 3u};
        t.payload.resize(4u * 3u * 2u);
        for (size_t i = 0; i < t.payload.size(); ++i) {
            t.payload[i] = static_cast<std::byte>(pattern_byte(i));
        }
        tensors.emplace_back(std::move(t));
    }
    {
        // F32 1-D tensor -> f32_dense (Path A).
        SyntheticTensor t;
        t.name = "blk.0.attn_norm.weight";
        t.type = 0u;
        t.dims = {5u};
        t.payload.resize(5u * 4u);
        for (size_t i = 0; i < t.payload.size(); ++i) {
            t.payload[i] = static_cast<std::byte>(pattern_byte(i + 101u));
        }
        tensors.emplace_back(std::move(t));
    }
    {
        // BF16 1-D tensor -> f32_dense from a BF16 source (Path B: converted).
        SyntheticTensor t;
        t.name = "blk.0.ssm_a";
        t.type = 30u;
        t.dims = {6u};
        t.payload.resize(6u * 2u);
        for (size_t i = 0; i < t.payload.size(); ++i) {
            // valid BF16 values (1.0, 2.0, ...) so the conversion is exact
            t.payload[i] = static_cast<std::byte>((i / 2u) % 2u == 0u ? 0x80u : 0x3fu);
        }
        tensors.emplace_back(std::move(t));
    }

    const auto path = write_gguf(tensors);
    auto reader_result = GgufReader::open(path);
    if (!reader_result.ok()) {
        std::printf("FAIL: cannot open the synthetic GGUF: %s\n",
                    reader_result.status.message.c_str());
        return 1;
    }
    auto &reader = **reader_result.value;
    luisa::vector<QwenTensorRef> refs;
    for (const auto &info : reader.tensors()) {
        refs.emplace_back(QwenTensorRef{QwenTensorRole::token_embd, UINT64_MAX, &info});
    }

    QwenWeightUploadOptions options;
    options.chunk_bytes = 1u << 20u;
    QwenWeightUploadReport report;
    auto uploaded = QwenDeviceWeights::upload_tensors(device, stream, reader, refs,
                                                      options, &report);
    if (!uploaded.ok()) {
        std::printf("FAIL: upload: %s (%s)\n", uploaded.status.message.c_str(),
                    uploaded.status.detail.c_str());
        return 1;
    }
    auto &weights = *uploaded.value;
    expect(weights.ready(), "upload() crossed the visibility barrier");
    expect(report.tensor_count == 3u, "all three tensors were uploaded");
    expect(report.bf16_count == 1u && report.f32_count == 2u, "storage classification");
    expect(weights.tensors().size() == 3u, "the tensor list matches the GGUF");
    // One shared arena: a handful of slabs, not one resource per tensor.
    expect(report.arena_slabs >= 1u && report.arena_slabs <= report.tensor_count + 1u,
           "the tensors share arena slabs");
    expect(report.paths.direct_from_file_bytes > 0u, "Path A moved the raw-layout bytes");
    expect(report.paths.pinned_from_host_bytes > 0u, "Path B moved the converted bytes");
    expect(report.host_staging_allocations <= 4u,
           "one reusable host staging set (not one per tensor)");
    const auto expected_bytes = report.paths.direct_from_file_bytes +
                                report.paths.pinned_from_host_bytes;
    expect(expected_bytes == report.device_bytes,
           "the two upload paths account for every device byte");

    // ---- bit-exact round-trip through the compute stream --------------------
    for (const auto &source : tensors) {
        const auto *tensor = weights.find(source.name);
        expect(tensor != nullptr, "the tensor is present");
        if (tensor == nullptr) { continue; }
        if (source.type == 30u && source.dims.size() == 2u) {
            // BF16 pair ABI: a raw copy of the GGUF payload words.
            const uint64_t words = (tensor->element_count + 1u) / 2u;
            luisa::vector<uint32_t> back(static_cast<size_t>(words));
            stream << tensor->packed.copy_to(luisa::span<uint32_t>{back}) << synchronize();
            bool ok = std::memcmp(back.data(), source.payload.data(),
                                 static_cast<size_t>(words * 4u)) == 0;
            expect(ok, "the BF16 matrix is byte-identical (Path A)");
            if (!ok) { std::printf("  (mismatch in %s)\n", source.name.c_str()); }
        } else {
            const uint64_t count = tensor->element_count;
            luisa::vector<float> back(static_cast<size_t>(count));
            stream << tensor->f32.copy_to(luisa::span<float>{back}) << synchronize();
            bool ok = true;
            for (uint64_t i = 0; i < count && ok; ++i) {
                if (source.type == 0u) {
                    float expected = 0.0f;
                    std::memcpy(&expected, source.payload.data() + i * 4u, sizeof(float));
                    ok = back[i] == expected;
                } else {
                    uint16_t code = 0;
                    std::memcpy(&code, source.payload.data() + i * 2u, sizeof(code));
                    ok = back[i] == bf16_to_f32(code);
                }
            }
            expect(ok, "the dense tensor round-trips exactly (Path A/Path B)");
            if (!ok) { std::printf("  (mismatch in %s)\n", source.name.c_str()); }
        }
    }

    // ---- arena accounting ---------------------------------------------------
    if (const auto *arena = weights.arena(); arena != nullptr) {
        const auto &stats = arena->stats();
        expect(stats.page_bytes != 0u, "the arena reports a page size");
        expect(stats.resolved_bytes % stats.page_bytes == 0u,
               "every slab is a whole number of pages");
        expect(stats.requested_bytes >= report.device_bytes,
               "the arena requested at least the payload");
        expect(stats.padding_bytes + stats.slack_bytes <= stats.resolved_bytes,
               "padding + slack never exceed the resolved bytes");
    } else {
        expect(false, "the gathered arena exists");
    }

    reader_result.value->reset();
    std::error_code cleanup_ec;
    std::filesystem::remove(path, cleanup_ec);
    std::printf("qwen_weights_device: %s (%s, %d failure(s), %llu slab(s), %llu B)\n",
                g_failures == 0 ? "OK" : "FAILED", argv[1], g_failures,
                static_cast<unsigned long long>(report.arena_slabs),
                static_cast<unsigned long long>(report.device_bytes));
    // The native direct-storage teardown is unreliable in every environment we
    // measured (the pre-existing example_dstorage aborts too); every assertion has
    // run, so report the check result instead of inheriting that teardown.
    std::fflush(stdout);
    std::_Exit(g_failures == 0 ? 0 : 1);
}
