// Device arena integration test (opt_plan/10 section 6).
//
// argv[1] is the backend (cuda | dx | vk). No checkpoint is needed: everything
// here is synthetic.
//
// What it proves (the gates of section 7.2 that are properties of the arena):
//  * slab sizes are whole page multiples and respect the per-slab cap;
//  * the alignment policy: requests at/above the threshold are page aligned,
//    smaller ones are packed with the 256 B quantum;
//  * `seal()` rejects any further allocation;
//  * two identical request sequences produce identical offsets (deterministic
//    layout, so the weight layout cannot drift between runs);
//  * every view offset satisfies `alignof(T)` so `.as<T>()` is legal;
//  * an allocation failure is a recoverable `out_of_memory`/`invalid_argument`,
//    never a silent per-tensor `create_buffer` fallback;
//  * the VK `max_storage_buffer_range` clamp is honoured when the backend
//    answers it.

#include <cstdio>
#include <cstring>

#include <luisa/core/logging.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include "qwen/caps.h"
#include "qwen/device_arena.h"

using namespace luisa;
using namespace luisa::compute;

namespace {

int g_failures = 0;

void expect(bool condition, const char *what) noexcept {
    if (!condition) {
        std::printf("FAIL: %s\n", what);
        g_failures++;
    }
}

[[nodiscard]] uint32_t page_of(Device &device) noexcept {
    const auto granularity = static_cast<uint64_t>(device.memory_granularity());
    if (granularity != 0u && (granularity & (granularity - 1u)) == 0u) {
        return static_cast<uint32_t>(granularity);
    }
    return 64u * 1024u;
}

}// namespace

int main(int argc, char **argv) {
    if (argc <= 1) {
        std::printf("usage: test_qwen_device_arena <backend>\n");
        return 1;
    }
    Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    if (!device) {
        std::printf("FAIL: cannot create a %s device\n", argv[1]);
        return 1;
    }
    const auto page = page_of(device);
    const auto caps = qwen::qwen_probe_backend_caps(device);
    expect(qwen::qwen_device_page_bytes(caps) == page,
           "the arena page equals device.memory_granularity()");

    // ---- slab sizing + alignment policy ---------------------------------
    {
        qwen::QwenDeviceArena arena;
        qwen::QwenDeviceArenaOptions options;
        if (auto s = arena.create(device, page, options, "layout"); !s.ok()) {
            std::printf("FAIL: arena create: %s\n", s.message.c_str());
            return 1;
        }
        // One large (page aligned) and several small (quantum packed) requests.
        const auto large = arena.allocate_page_aligned(static_cast<uint64_t>(page) * 4u, "large");
        expect(large.ok(), "page-aligned allocation");
        expect(large.ok() && large.value->offset == 0u, "the first allocation starts at offset 0");
        auto small_offsets = luisa::vector<uint64_t>{};
        for (uint32_t i = 0; i < 4u; ++i) {
            auto small = arena.allocate(512u, 256u, "small");
            expect(small.ok(), "small allocation");
            if (small.ok()) {
                small_offsets.emplace_back(small.value->offset);
                expect(small.value->offset % 256u == 0u, "a small allocation is 256 B aligned");
            }
        }
        // Large requests are page aligned; the arena threshold is 8 pages.
        auto big = arena.allocate_page_aligned(static_cast<uint64_t>(page) * 9u, "big");
        expect(big.ok() && big.value->offset % page == 0u, "a large allocation is page aligned");
        // The typed view keeps the element alignment contract.
        auto floats = arena.allocate_page_aligned(1024u, "floats");
        expect(floats.ok(), "typed allocation");
        if (floats.ok()) {
            auto view = floats.value->bytes.as<float>();
            expect(view.size() == 256u, "as<float>() yields element_count floats");
            expect(view.offset_bytes() % alignof(float) == 0u, "the float view is 4 B aligned");
        }
        const auto &stats = arena.stats();
        expect(stats.slab_count >= 1u, "at least one slab");
        expect(stats.resolved_bytes % page == 0u, "every slab is a whole number of pages");
        expect(stats.slab_bytes_cap % page == 0u, "the slab cap is a page multiple");
        expect(stats.requested_bytes >= static_cast<uint64_t>(page) * 13u,
               "requested bytes are accounted for");
        expect(stats.padding_bytes + stats.slack_bytes <= stats.resolved_bytes,
               "padding + slack never exceed the resolved bytes");

        // ---- determinism ------------------------------------------------
        qwen::QwenDeviceArena again;
        if (auto s = again.create(device, page, options, "layout"); !s.ok()) {
            std::printf("FAIL: arena create (2): %s\n", s.message.c_str());
            return 1;
        }
        auto large2 = again.allocate_page_aligned(static_cast<uint64_t>(page) * 4u, "large");
        expect(large2.ok() && large.ok() && large2.value->offset == large.value->offset,
               "the layout is deterministic across two identical runs");
        for (uint32_t i = 0; i < 4u; ++i) {
            auto small = again.allocate(512u, 256u, "small");
            expect(small.ok() && small.value->offset == small_offsets[i],
                   "small offsets are reproducible");
        }

        // ---- seal --------------------------------------------------------
        arena.seal();
        auto after_seal = arena.allocate(256u, 256u, "late");
        expect(!after_seal.ok() && after_seal.status.code == qwen::StatusCode::invalid_argument,
               "a sealed arena rejects allocation with invalid_argument");

        // ---- fail closed -------------------------------------------------
        auto zero = again.allocate(0u, 256u, "zero");
        expect(!zero.ok() && zero.status.code == qwen::StatusCode::invalid_argument,
               "a zero-byte request is invalid_argument");
        auto bad_alignment = again.allocate(256u, 100u, "align");
        expect(!bad_alignment.ok() &&
                   bad_alignment.status.code == qwen::StatusCode::invalid_argument,
               "a non-power-of-two alignment is invalid_argument");
        // A request larger than the cap gets its own slab instead of failing.
        qwen::QwenDeviceArenaOptions tiny;
        tiny.slab_bytes_cap = page;
        qwen::QwenDeviceArena capped;
        expect(capped.create(device, page, tiny, "capped").ok(), "capped arena create");
        auto above_cap = capped.allocate_page_aligned(static_cast<uint64_t>(page) * 3u, "above");
        expect(above_cap.ok(), "a request above the slab cap gets its own slab");
        auto invalid = capped.allocate(4096u, page * 3u, "invalid-alignment");
        expect(!invalid.ok(), "an alignment that is not a page multiple above a page fails");
    }

    // ---- backend limits --------------------------------------------------
    {
        qwen::QwenDeviceArena arena;
        qwen::QwenDeviceArenaOptions options;
        if (auto s = arena.create(device, page, options, "limits"); !s.ok()) {
            std::printf("FAIL: arena create (limits): %s\n", s.message.c_str());
            return 1;
        }
        const auto cap = arena.stats().slab_bytes_cap;
        if (caps.max_storage_buffer_range != 0u) {
            expect(cap <= caps.max_storage_buffer_range,
                   "the slab cap respects max_storage_buffer_range");
        } else {
            expect(cap <= (1ull << 30u), "the slab cap defaults to 1 GiB");
        }
        LUISA_INFO("qwen device arena: page {} B, slab cap {} B (backend limit {})",
                   page, cap, caps.max_storage_buffer_range);
    }

    std::printf("qwen_device_arena: %s (%s, %d failure(s))\n",
                g_failures == 0 ? "OK" : "FAILED", argv[1], g_failures);
    return g_failures == 0 ? 0 : 1;
}
