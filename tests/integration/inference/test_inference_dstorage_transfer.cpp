// Device integration test for lc-inference-common's DirectStorage weight
// upload & download layer (`inference/common/dstorage_transfer.h`) and its
// integration with `ReadOnlyBufferManager` (`ReadOnlyBufferFileSlice`).
//
// Links ONLY lc-inference-common (zero model-library dependencies).
// Explicit backend argv[1] required (cuda / dx / vk / fallback):
//   xmake run test_inference_dstorage_transfer dx
//   xmake run test_inference_dstorage_transfer cuda
//   xmake run test_inference_dstorage_transfer vk
//   xmake run test_inference_dstorage_transfer fallback
#include "ut/ut.hpp"

#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <luisa/core/logging.h>
#include <luisa/core/stl/filesystem.h>
#include <luisa/core/stl/memory.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "inference/common/backend_caps.h"
#include "inference/common/dstorage_transfer.h"
#include "inference/common/read_only_buffer_manager.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace luisa::inference;

namespace {

[[nodiscard]] luisa::vector<std::byte> make_pattern(size_t byte_size, uint32_t seed) noexcept {
    luisa::vector<std::byte> out(byte_size);
    for (size_t i = 0u; i < byte_size; ++i) {
        const uint32_t v = static_cast<uint32_t>(i) * 2654435761u + seed;
        out[i] = static_cast<std::byte>((v >> 13u) ^ v);
    }
    return out;
}

[[nodiscard]] std::filesystem::path make_temp_dir(luisa::string_view backend) {
    const auto stamp = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count()
    );
    auto dir = std::filesystem::temp_directory_path() /
               ("lc_infer_ds_" + std::string{backend.data(), backend.size()} + "_" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
    return dir;
}

void write_file_bytes(const std::filesystem::path &path, luisa::span<const std::byte> data) {
    std::ofstream ofs{path, std::ios::binary | std::ios::trunc};
    expect(static_cast<bool>(ofs));
    ofs.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    ofs.flush();
    expect(static_cast<bool>(ofs));
}

[[nodiscard]] luisa::vector<std::byte> read_file_bytes(const std::filesystem::path &path) {
    std::ifstream ifs{path, std::ios::binary};
    expect(static_cast<bool>(ifs));
    std::vector<char> raw{std::istreambuf_iterator<char>{ifs}, std::istreambuf_iterator<char>{}};
    luisa::vector<std::byte> out(raw.size());
    if (!raw.empty()) {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
    return out;
}

[[nodiscard]] luisa::vector<uint32_t> readback_words(Stream &stream, BufferView<uint32_t> view) {
    luisa::vector<uint32_t> host(view.size(), 0u);
    stream << view.copy_to(luisa::span<uint32_t>{host.data(), host.size()}) << synchronize();
    return host;
}

[[nodiscard]] bool words_match_bytes(
    luisa::span<const uint32_t> words,
    luisa::span<const std::byte> expected_bytes
) noexcept {
    const size_t expected_words = (expected_bytes.size() + 3u) / 4u;
    if (words.size() < expected_words) { return false; }
    const size_t full_bytes = (expected_bytes.size() / 4u) * 4u;
    if (full_bytes > 0u && std::memcmp(words.data(), expected_bytes.data(), full_bytes) != 0) {
        return false;
    }
    const size_t tail = expected_bytes.size() - full_bytes;
    if (tail > 0u) {
        uint32_t want_tail = 0u;
        std::memcpy(&want_tail, expected_bytes.data() + full_bytes, tail);
        if (words[full_bytes / 4u] != want_tail) { return false; }
    }
    return true;
}

struct TempDirGuard {
    std::filesystem::path path;
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

}// namespace

int main(int argc, char **argv) {
    if (argc < 2 || argv[1][0] == '\0') {
        std::fprintf(stderr, "Usage: %s <backend> (cuda|dx|vk|fallback)\n", argv[0]);
        return 1;
    }
    const luisa::string backend{argv[1]};
    luisa::log_level_info();

    Context ctx{argv[0]};
    Device device = ctx.create_device(backend);
    expect(static_cast<bool>(device));
    Stream compute_stream = device.create_stream(StreamTag::COMPUTE);
    expect(static_cast<bool>(compute_stream));

    const auto caps = qwen_probe_backend_caps(device);
    LUISA_INFO("test_inference_dstorage_transfer backend='{}' ds_upload={} ds_download={}",
               backend, caps.dstorage_upload, caps.dstorage_download);

    TempDirGuard tmp{make_temp_dir(backend)};

    // Simple GPU transform kernel to test device-only TimelineEvent RAW/WAR ordering.
    Kernel1D xor_kernel = [](BufferUInt src, BufferUInt dst, UInt key) noexcept {
        UInt i = dispatch_id().x;
        dst.write(i, src.read(i) ^ key);
    };
    auto xor_shader = device.compile(xor_kernel);

    "fail_closed_when_dstorage_only_unsupported"_test = [&] {
        DStorageTransferConfig cfg{};
        cfg.route = TransferRoute::dstorage_only;
        cfg.enable_download = true;
        auto res = DStorageTransferContext::create(device, cfg);
        if (!caps.dstorage_upload || !caps.dstorage_download) {
            expect(!res.ok());
            expect(res.status.code == StatusCode::unsupported);
        } else {
            expect(res.ok());
            expect((*res.value)->has_dstorage_upload());
            expect((*res.value)->has_dstorage_download());
        }
    };

    "contradictory_stream_option_fails_closed"_test = [&] {
        DStorageTransferConfig cfg{};
        cfg.route = TransferRoute::automatic;
        cfg.upload_file_io_mode = DStorageUploadFileIOMode::HostStaged;
        cfg.require_hardware_direct_io = true;
        auto res = DStorageTransferContext::create(device, cfg);
        expect(!res.ok());
        expect(res.status.code == StatusCode::invalid_argument);
    };

    "upload_download_roundtrip_auto_and_stream_parity"_test = [&] {
        // Prepare a source file containing two 4 KiB-aligned weight blobs plus
        // an odd-length blob (1027 bytes -> non-4-byte-multiple tail test).
        const auto blob_a = make_pattern(64u * 1024u, 0x11112222u);
        const auto blob_b = make_pattern(48u * 1024u, 0x33334444u);
        const auto blob_odd = make_pattern(1027u, 0x55556666u);
        const uint64_t off_a = 0u;
        const uint64_t off_b = 64u * 1024u;
        const uint64_t off_odd = 128u * 1024u;

        luisa::vector<std::byte> file_image(off_odd + 4096u, std::byte{0xAA});
        std::memcpy(file_image.data() + off_a, blob_a.data(), blob_a.size());
        std::memcpy(file_image.data() + off_b, blob_b.data(), blob_b.size());
        std::memcpy(file_image.data() + off_odd, blob_odd.data(), blob_odd.size());
        const auto src_path = tmp.path / "weights_fixture.bin";
        write_file_bytes(src_path, luisa::span<const std::byte>{file_image.data(), file_image.size()});

        for (TransferRoute route : {TransferRoute::automatic, TransferRoute::stream_copy}) {
            DStorageTransferConfig cfg{};
            cfg.route = route;
            cfg.enable_download = true;
            auto ctx_res = DStorageTransferContext::create(device, cfg);
            expect(ctx_res.ok());
            auto &xfer = **ctx_res.value;

            auto buf_a = device.create_buffer<uint32_t>(blob_a.size() / 4u);
            auto buf_b = device.create_buffer<uint32_t>(blob_b.size() / 4u);
            auto buf_odd = device.create_buffer<uint32_t>((blob_odd.size() + 3u) / 4u);
            auto buf_xored = device.create_buffer<uint32_t>(blob_a.size() / 4u);

            // 1. Batched file upload (single TimelineEvent fence) + immediate GPU kernel consumer
            DStorageFileUploadItem batch[3] = {
                {luisa::string{src_path.string()}, off_a, blob_a.size(), buf_a.view()},
                {luisa::string{src_path.string()}, off_b, blob_b.size(), buf_b.view()},
                {luisa::string{src_path.string()}, off_odd, blob_odd.size(), buf_odd.view()},
            };
            auto up_s = xfer.upload_file_batch(luisa::span<const DStorageFileUploadItem>{batch, 3u}, compute_stream);
            expect(up_s.ok());

            // Dispatch compute shader immediately after upload with NO host sync in between!
            constexpr uint32_t kXorKey = 0xA5A55A5Au;
            compute_stream << xor_shader(buf_a, buf_xored, kXorKey).dispatch(static_cast<uint32_t>(buf_a.size()));

            // 2. Download GPU-computed buffer directly to file (orders compute_stream -> download_stream)
            const auto dst_file = tmp.path / (route == TransferRoute::automatic ? "out_auto.bin" : "out_stream.bin");
            auto dl_file_s = xfer.download_to_file(
                buf_xored.view(), blob_a.size(), dst_file.string(), 0u, compute_stream, true
            );
            expect(dl_file_s.ok());

            // 3. Download GPU-computed buffer directly to host span
            luisa::vector<std::byte> dl_host(blob_a.size(), std::byte{0x5A});
            auto dl_host_s = xfer.download_to_host(
                buf_xored.view(), luisa::span<std::byte>{dl_host.data(), dl_host.size()}, compute_stream
            );
            expect(dl_host_s.ok());

            // Verify GPU transform result in both file and host downloads
            luisa::vector<uint32_t> expected_xor(blob_a.size() / 4u);
            std::memcpy(expected_xor.data(), blob_a.data(), blob_a.size());
            for (auto &w : expected_xor) { w ^= kXorKey; }
            luisa::vector<std::byte> expected_xor_bytes(blob_a.size());
            std::memcpy(expected_xor_bytes.data(), expected_xor.data(), blob_a.size());

            const auto file_got = read_file_bytes(dst_file);
            expect(file_got.size() == expected_xor_bytes.size());
            expect(std::memcmp(file_got.data(), expected_xor_bytes.data(), expected_xor_bytes.size()) == 0);
            expect(std::memcmp(dl_host.data(), expected_xor_bytes.data(), expected_xor_bytes.size()) == 0);

            // Verify buf_b and odd-length tail word zero-padding
            auto got_b = readback_words(compute_stream, buf_b.view());
            auto got_odd = readback_words(compute_stream, buf_odd.view());
            expect(words_match_bytes(got_b, blob_b));
            expect(words_match_bytes(got_odd, blob_odd));

            // 4. Host-to-device upload (with non-word-multiple tail)
            const auto host_blob = make_pattern(4099u, 0x77778888u);
            auto buf_host = device.create_buffer<uint32_t>((host_blob.size() + 3u) / 4u);
            auto h2d_s = xfer.upload_from_host(
                luisa::span<const std::byte>{host_blob.data(), host_blob.size()},
                buf_host.view(),
                compute_stream
            );
            expect(h2d_s.ok());
            auto got_host = readback_words(compute_stream, buf_host.view());
            expect(words_match_bytes(got_host, host_blob));

            if (route == TransferRoute::automatic && caps.dstorage_upload) {
                expect(xfer.stats().dstorage_upload_bytes > 0u);
            }
            if (route == TransferRoute::automatic && caps.dstorage_download) {
                expect(xfer.stats().dstorage_download_bytes > 0u);
            }
            if (route == TransferRoute::stream_copy) {
                expect(xfer.stats().dstorage_upload_bytes == 0u);
                expect(xfer.stats().dstorage_download_bytes == 0u);
                expect(xfer.stats().stream_upload_bytes > 0u);
                expect(xfer.stats().stream_download_bytes > 0u);
            }
            xfer.clear_file_cache();
        }
    };

    "read_only_buffer_manager_file_slice_dstorage"_test = [&] {
        // Test Persistent file-slice schedule (works on all backends, including fallback),
        // plus sparse Offload eviction + reload from disk via DStorage on sparse-capable backends.
        const auto p0 = make_pattern(16u * 1024u, 0x1001u);
        const auto p1 = make_pattern(4097u, 0x2002u);// non-word-multiple tail!
        const uint64_t off0 = 0u;
        const uint64_t off1 = 32u * 1024u;
        luisa::vector<std::byte> img(off1 + 8192u, std::byte{0xCC});
        std::memcpy(img.data() + off0, p0.data(), p0.size());
        std::memcpy(img.data() + off1, p1.data(), p1.size());
        const auto shard_path = tmp.path / "robm_shard.bin";
        write_file_bytes(shard_path, luisa::span<const std::byte>{img.data(), img.size()});

        auto xfer_res = DStorageTransferContext::create(device, DStorageTransferConfig{});
        expect(xfer_res.ok());
        auto &xfer = **xfer_res.value;

        // Fail-closed: file_slice without transfer_context must return invalid_argument.
        {
            ReadOnlyBufferManager mgr;
            luisa::vector<ReadOnlyBufferRequest> bad_reqs;
            ReadOnlyBufferRequest r;
            r.name = "missing_ctx";
            r.type = ReadOnlyBufferType::Persistent;
            r.file_slice = ReadOnlyBufferFileSlice{luisa::string{shard_path.string()}, off0, p0.size()};
            bad_reqs.push_back(std::move(r));
            ReadOnlyBufferScheduleConfig scfg;
            scfg.max_reserved_bytes = 64ull * 1024ull * 1024ull;
            auto s = mgr.schedule(device, compute_stream, std::move(bad_reqs), scfg);
            expect(!s.ok());
            expect(s.code == StatusCode::invalid_argument);
        }

        // Persistent file-slice upload
        {
            ReadOnlyBufferManager mgr;
            luisa::vector<ReadOnlyBufferRequest> reqs;
            {
                ReadOnlyBufferRequest r;
                r.name = "dense_p0";
                r.type = ReadOnlyBufferType::Persistent;
                r.file_slice = ReadOnlyBufferFileSlice{luisa::string{shard_path.string()}, off0, p0.size()};
                reqs.push_back(std::move(r));
            }
            {
                ReadOnlyBufferRequest r;
                r.name = "dense_p1_odd";
                r.type = ReadOnlyBufferType::Persistent;
                r.file_slice = ReadOnlyBufferFileSlice{luisa::string{shard_path.string()}, off1, p1.size()};
                reqs.push_back(std::move(r));
            }
            ReadOnlyBufferScheduleConfig scfg;
            scfg.max_reserved_bytes = 64ull * 1024ull * 1024ull;
            scfg.transfer_context = &xfer;
            auto s = mgr.schedule(device, compute_stream, std::move(reqs), scfg);
            expect(s.ok());
            expect(mgr.stats().dstorage_upload_bytes == p0.size() + p1.size());

            auto v0 = mgr.get_buffer_view<uint32_t>("dense_p0");
            auto v1 = mgr.get_buffer_view<uint8_t>("dense_p1_odd");
            expect(v0.ok() && v1.ok());
            expect(words_match_bytes(readback_words(compute_stream, *v0.value), p0));
            luisa::vector<uint8_t> got_p1(p1.size(), 0u);
            compute_stream << v1.value->copy_to(luisa::span<uint8_t>{got_p1.data(), got_p1.size()}) << synchronize();
            expect(std::memcmp(got_p1.data(), p1.data(), p1.size()) == 0);
        }

        // Sparse Offload file-slice eviction + reload (skip cleanly on non-sparse backends like fallback)
        auto sparse_probe = device.create_sparse_buffer<uint32_t>(1u);
        if (sparse_probe) {
            sparse_probe = SparseBuffer<uint32_t>{};
            const size_t expert_bytes = 2ull * 1024ull * 1024ull;
            const auto e0 = make_pattern(expert_bytes, 0xE000u);
            const auto e1 = make_pattern(expert_bytes, 0xE111u);
            luisa::vector<std::byte> moe_img(2u * expert_bytes);
            std::memcpy(moe_img.data(), e0.data(), expert_bytes);
            std::memcpy(moe_img.data() + expert_bytes, e1.data(), expert_bytes);
            const auto moe_path = tmp.path / "moe_experts.bin";
            write_file_bytes(moe_path, luisa::span<const std::byte>{moe_img.data(), moe_img.size()});

            ReadOnlyBufferManager mgr;
            luisa::vector<ReadOnlyBufferRequest> reqs;
            {
                ReadOnlyBufferRequest r;
                r.name = "L0.E0";
                r.type = ReadOnlyBufferType::Offload;
                r.file_slice = ReadOnlyBufferFileSlice{luisa::string{moe_path.string()}, 0u, expert_bytes};
                reqs.push_back(std::move(r));
            }
            {
                ReadOnlyBufferRequest r;
                r.name = "L0.E1";
                r.type = ReadOnlyBufferType::Offload;
                r.file_slice = ReadOnlyBufferFileSlice{luisa::string{moe_path.string()}, expert_bytes, expert_bytes};
                reqs.push_back(std::move(r));
            }
            ReadOnlyBufferScheduleConfig scfg;
            // Tight 2 MiB budget: only ONE 2 MiB expert fits at a time -> forces eviction + reload from disk!
            scfg.max_reserved_bytes = 2ull * 1024ull * 1024ull;
            scfg.pack_small_buffers = false;
            scfg.transfer_context = &xfer;

            auto s = mgr.schedule(device, compute_stream, std::move(reqs), scfg);
            expect(s.ok());

            auto ve0 = mgr.get_buffer_view<uint32_t>("L0.E0");
            expect(ve0.ok());
            expect(words_match_bytes(readback_words(compute_stream, *ve0.value), e0));

            auto ve1 = mgr.get_buffer_view<uint32_t>("L0.E1");
            expect(ve1.ok());
            expect(words_match_bytes(readback_words(compute_stream, *ve1.value), e1));
            expect(mgr.stats().eviction_count >= 1u);

            // Reload E0 from file slice after eviction!
            auto ve0_reload = mgr.get_buffer_view<uint32_t>("L0.E0");
            expect(ve0_reload.ok());
            expect(words_match_bytes(readback_words(compute_stream, *ve0_reload.value), e0));
            expect(mgr.stats().reload_count >= 1u);
        }

        xfer.clear_file_cache();
    };

    LUISA_INFO("test_inference_dstorage_transfer ({}): all tests passed", backend);
    return 0;
}
