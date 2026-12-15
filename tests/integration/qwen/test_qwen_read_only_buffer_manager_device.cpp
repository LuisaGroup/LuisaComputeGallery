// Qwen read-only weight offloading manager -- device regression test
// (tests/integration/qwen).
//
// Usage: test_qwen_read_only_buffer_manager_device <backend>   e.g. ... cuda
// The backend is EXPLICIT argv[1]; there is no default and no silent skip.
// Requires no checkpoint: every buffer is synthetic. Exits nonzero on any
// failure. The ONLY allowed skip is schedule() returning
// StatusCode::unsupported because the backend has no sparse-buffer support.
//
// Vocabulary matches the manager header: tile = backend mapping granularity
// (probed, never assumed); page = allocation unit = ceil_to_tile(max(2 MiB,
// tile)); one heap per page, one map_tile per heap. Every expected residency
// below derives from the PROBED tile size.
//
// Coverage:
//  - Stage 1+2 lifecycle: schedule pre-allocates exactly the high-importance
//    set (value-density knapsack), low-importance buffers start offloaded,
//    stats report the probed geometry, and a real DSL kernel reads the
//    resident weights back BIT-FOR-BIT.
//  - LRU + heuristic importance offload under memory pressure: six 1-page
//    buffers over a 3-page budget; the importance-100 buffer never leaves
//    while the others are evicted/reloaded across cycles with bit-exact
//    data integrity every time (no-alias verification). A pure-LRU config
//    (lru_weight=1, importance_weight=0) evicts strictly the oldest buffer.
//  - prepare(batch): MoE-style simultaneous residency of several experts
//    without self-eviction, plus fail-closed out_of_memory (before any
//    eviction) when the batch exceeds the budget.
//  - pin/unpin/ScopedPin protection, evict() refusing pinned buffers,
//    set_importance() changing the eviction order, evict_all_unpinned(),
//    trim_free_heaps(), re-scheduling a second task on the same manager,
//    and teardown with in-flight GPU work.
//  - Sub-page packed small buffers, including odd non-4-byte-aligned sizes
//    through get_byte_buffer_view and get_buffer_view<uint8_t>, and a
//    get_buffer_view<uint32_t> refusal on a non-word-multiple size.
//  - Multi-arena management: max_arena_bytes = 2 pages with five 1-page
//    buffers -> three SparseBuffer arenas with heap recycling shared across
//    arenas under eviction pressure.
#include "qwen_device_test_utils.h"

#include "inference/common/read_only_buffer_manager.h"

#include <luisa/core/stl/memory.h>
#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::qwen;
using namespace qwen_test;

namespace
{

constexpr uint64_t kMinPageBytes = 2ull * 1024ull * 1024ull;
constexpr uint64_t kMiB = 1024ull * 1024ull;

[[nodiscard]] uint64_t ceil_div(uint64_t a, uint64_t b) noexcept
{
    return a / b + (a % b != 0u ? 1u : 0u);
}

// Exact FP32 pattern: tag + i * 0.25. Every value is (4*tag + i) * 2^-2 with
// 4*tag + i < 2^24, so it is exactly representable and host/device compare
// bit-for-bit.
[[nodiscard]] luisa::vector<std::byte> f32_payload(uint32_t count, float tag)
{
    luisa::vector<std::byte> b(static_cast<size_t>(count) * 4u);
    for (uint32_t i = 0u; i < count; ++i)
    {
        const float v = tag + static_cast<float>(i) * 0.25f;
        std::memcpy(b.data() + static_cast<size_t>(i) * 4u, &v, 4u);
    }
    return b;
}

[[nodiscard]] luisa::vector<std::byte> byte_payload(uint64_t size, uint64_t seed)
{
    luisa::vector<std::byte> b(size);
    uint64_t s = seed ? seed : 0x9E3779B97F4A7C15ull;
    for (auto& x : b)
    {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        x = static_cast<std::byte>((s * 0x2545F4914F6CDD1Dull) >> 56);
    }
    return b;
}

[[nodiscard]] ReadOnlyBufferRequest make_request(luisa::string name, luisa::vector<std::byte> payload, float importance = 1.0f, uint32_t freq = 1u, bool pinned = false, uint32_t group = 0u, uint32_t align = 256u, ReadOnlyBufferType type = ReadOnlyBufferType::Offload)
{
    ReadOnlyBufferRequest r;
    r.name = std::move(name);
    r.host_data = std::move(payload);
    r.type = type;
    r.importance = importance;
    r.expected_access_frequency = freq;
    r.pinned = pinned;
    r.group_id = group;
    r.alignment = align;
    return r;
}

[[nodiscard]] ReadOnlyBufferRequest make_persistent_request(luisa::string name, luisa::vector<std::byte> payload, uint32_t align = 256u)
{
    return make_request(std::move(name), std::move(payload), 1.0f, 1u, false, 0u, align, ReadOnlyBufferType::Persistent);
}

// Lazy factory probe: counts invocations, can fail, and can return a wrong
// byte count. The payload itself is retained here so the factory does not
// depend on the caller's stack.
struct LazyProbe {
    uint32_t                 calls{ 0u };
    bool                     fail{ false };
    bool                     wrong_size{ false };
    luisa::vector<std::byte> payload;
};

[[nodiscard]] ReadOnlyBufferRequest make_lazy_request(luisa::string name, LazyProbe* probe, float importance = 1.0f, bool pinned = false, ReadOnlyBufferType type = ReadOnlyBufferType::Offload)
{
    ReadOnlyBufferRequest r;
    r.name              = std::move(name);
    r.byte_size         = probe->payload.size();
    r.host_data_factory = [probe]() noexcept -> Result<luisa::vector<std::byte>> {
        ++probe->calls;
        if (probe->fail)
        {
            return Result<luisa::vector<std::byte>>::failure(
                StatusCode::out_of_memory, "synthetic lazy factory failure", "lazy"
            );
        }
        auto bytes = probe->payload;
        if (probe->wrong_size && !bytes.empty()) { bytes.pop_back(); }
        return Result<luisa::vector<std::byte>>::success(std::move(bytes));
    };
    r.type       = type;
    r.importance = importance;
    r.pinned     = pinned;
    r.alignment  = 256u;
    return r;
}

[[nodiscard]] ReadOnlyBufferScheduleConfig make_config(uint64_t reserved, float ratio = 1.0f)
{
    ReadOnlyBufferScheduleConfig c;
    c.max_reserved_bytes = reserved;
    c.preallocate_budget_ratio = ratio;
    return c;
}

// Bitwise-exact uint32 comparison with located diagnostics.
bool check_exact_u32(luisa::span<const uint32_t> got, luisa::span<const uint32_t> want, const char* name)
{
    if (got.size() != want.size())
    {
        check(false, name, "size mismatch");
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i)
    {
        if (got[i] != want[i])
        {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "index %zu: device=0x%08x expected=0x%08x (exact)", i, got[i], want[i]);
            check(false, name, buf);
            return false;
        }
    }
    check(true, name);
    return true;
}

bool check_exact_bytes(luisa::span<const uint8_t> got, luisa::span<const std::byte> want, const char* name)
{
    if (got.size() != want.size())
    {
        check(false, name, "size mismatch");
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i)
    {
        if (got[i] != static_cast<uint8_t>(want[i]))
        {
            char buf[192];
            std::snprintf(buf, sizeof(buf), "index %zu: device=0x%02x expected=0x%02x (exact)", i, got[i], static_cast<uint8_t>(want[i]));
            check(false, name, buf);
            return false;
        }
    }
    check(true, name);
    return true;
}

// Exact-pattern writer through the manager's views: dst[i] = src[i].
using CopyF32Kernel = Kernel1D<void(Buffer<float>, Buffer<float>, uint32_t)>;
CopyF32Kernel make_copy_f32() noexcept
{
    return [](BufferFloat src, BufferFloat dst, Var<uint> count) noexcept {
        set_block_size(256u, 1u, 1u);
        const auto i = dispatch_x();
        $if (i < count) { dst.write(i, src.read(i)); };
    };
}
using CopyU32Kernel = Kernel1D<void(Buffer<uint32_t>, Buffer<uint32_t>, uint32_t)>;
CopyU32Kernel make_copy_u32() noexcept
{
    return [](BufferUInt src, BufferUInt dst, Var<uint> count) noexcept {
        set_block_size(256u, 1u, 1u);
        const auto i = dispatch_x();
        $if (i < count) { dst.write(i, src.read(i)); };
    };
}

}// namespace

int main(int argc, char** argv)
{
    unbuffered_output();
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s <backend>\n", argv[0]);
        return 2;
    }
    Context context{argv[0]};
    auto device = context.create_device(argv[1]);
    if (!device)
    {
        std::fprintf(stderr, "failed to create device for backend '%s'\n", argv[1]);
        return 2;
    }
    auto stream = device.create_stream();
    auto copy_f32 = device.compile(make_copy_f32());
    auto copy_u32 = device.compile(make_copy_u32());

    // Probe the backend tile granularity independently (the manager probes it
    // again internally); every expected page count below derives from it.
    uint32_t tile_bytes = 0u;
    {
        auto probe = device.create_sparse_buffer<uint32_t>(1u);
        if (probe) { tile_bytes = static_cast<uint32_t>(probe.tile_size_bytes()); }
    }
    const uint64_t page_bytes =
        tile_bytes == 0u ? kMinPageBytes : ceil_div(std::max(kMinPageBytes, static_cast<uint64_t>(tile_bytes)), tile_bytes) * tile_bytes;
    const uint32_t page_floats = static_cast<uint32_t>(page_bytes / 4u);

    auto scratch_f32 = device.create_buffer<float>(page_floats);
    auto scratch_u32 = device.create_buffer<uint32_t>(page_floats);

    // Kernel-verifies one resident (or load-on-demand) buffer against its
    // expected payload, bit for bit, through a real dispatch.
    const auto verify_f32 = [&](ReadOnlyBufferManager &mgr, const char *name,
                                const luisa::vector<std::byte> &expected) -> bool {
        auto view = mgr.get_buffer_view<float>(name);
        if (!view.ok())
        {
            check(false, name, view.status.message);
            return false;
        }
        const uint32_t n = static_cast<uint32_t>(expected.size() / 4u);
        stream << copy_f32(*view.value, scratch_f32.view(), n).dispatch(n);
        luisa::vector<float> got(n);
        stream << scratch_f32.view(0u, n).copy_to(luisa::span<float>{got}) << synchronize();
        luisa::vector<float> want(n);
        std::memcpy(want.data(), expected.data(), expected.size());
        return check_exact(got, want, name);
    };
    const auto verify_u32 = [&](ReadOnlyBufferManager &mgr, const char *name,
                                const luisa::vector<std::byte> &expected) -> bool {
        auto view = mgr.get_buffer_view<uint32_t>(name);
        if (!view.ok())
        {
            check(false, name, view.status.message);
            return false;
        }
        const uint32_t n = static_cast<uint32_t>(expected.size() / 4u);
        stream << copy_u32(*view.value, scratch_u32.view(), n).dispatch(n);
        luisa::vector<uint32_t> got(n);
        stream << scratch_u32.view(0u, n).copy_to(luisa::span<uint32_t>{got}) << synchronize();
        luisa::vector<uint32_t> want(n);
        std::memcpy(want.data(), expected.data(), expected.size());
        return check_exact_u32(got, want, name);
    };
    const auto verify_bytes = [&](ReadOnlyBufferManager &mgr, const char *name,
                                  const luisa::vector<std::byte> &expected) -> bool {
        auto bbv = mgr.get_byte_buffer_view(name);
        if (!bbv.ok())
        {
            check(false, name, bbv.status.message);
            return false;
        }
        if (bbv.value->size_bytes() != expected.size())
        {
            check(false, name, "byte view size mismatch");
            return false;
        }
        auto u8 = bbv.value->as<uint8_t>();
        luisa::vector<uint8_t> got(expected.size());
        stream << u8.copy_to(luisa::span<uint8_t>{got}) << synchronize();
        return check_exact_bytes(got, expected, name);
    };

    // ------------------------------------------------------------------
    // Stage 0: probe -- the ONLY allowed skip is StatusCode::unsupported.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager probe;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_request("probe", byte_payload(1024u, 7u)));
        auto st = probe.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes));
        if (!st.ok())
        {
            if (st.code == StatusCode::unsupported)
            {
                std::printf("SKIP: backend '%s' has no sparse-buffer support (%s)\n", argv[1], st.message.c_str());
                return 0;
            }
            check(false, "probe schedule", st.message);
            return summarize("qwen read-only buffer manager", argv[1]);
        }
        check(true, "probe schedule (sparse supported)");
        check(probe.valid() && probe.is_resident("probe") && probe.contains("probe"), "probe buffer resident right after schedule");
        check(!probe.contains("nope") && !probe.is_resident("nope"), "unknown names are absent");
        // probe is destroyed here with its uploads possibly still in flight.
    }
    stream.synchronize();
    check(true, "manager destructor after in-flight schedule (probe)");

    // ------------------------------------------------------------------
    // Stage 1: lifecycle -- pre-allocation picks the high-importance set,
    // offloaded buffers load on first use, kernels read everything back.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        const uint32_t floats = page_floats;
        luisa::vector<std::byte> p_hi0 = f32_payload(floats, 1000.0f);
        luisa::vector<std::byte> p_hi1 = f32_payload(floats, 2000.0f);
        luisa::vector<std::byte> p_lo0 = f32_payload(floats, 3000.0f);
        luisa::vector<std::byte> p_lo1 = f32_payload(floats, 4000.0f);
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_request("hi0", p_hi0, 10.0f));
        reqs.push_back(make_request("hi1", p_hi1, 9.0f));
        reqs.push_back(make_request("lo0", p_lo0, 0.1f));
        reqs.push_back(make_request("lo1", p_lo1, 0.05f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(4u * page_bytes, 0.5f));
        check(st.ok(), "stage1 schedule", st.message);
        const auto stats = mgr.stats();
        check(stats.page_size_bytes == page_bytes && stats.max_physical_pages == 4u && stats.arena_count == 1u && stats.buffer_count == 4u, "stage1 stats report the probed geometry");
        check(mgr.is_resident("hi0") && mgr.is_resident("hi1"), "stage1 high-importance buffers pre-allocated");
        check(!mgr.is_resident("lo0") && !mgr.is_resident("lo1"), "stage1 low-importance buffers start offloaded");
        check(mgr.stats().resident_pages == 2u && mgr.stats().heap_alloc_count == 2u, "stage1 two pages resident and two heaps allocated after schedule");
        // GPU read verification of the pre-allocated set.
        verify_f32(mgr, "hi0", p_hi0);
        verify_f32(mgr, "hi1", p_hi1);
        // On-demand loads: the budget (4 pages) fits everything, no eviction.
        verify_f32(mgr, "lo0", p_lo0);
        verify_f32(mgr, "lo1", p_lo1);
        check(mgr.is_resident("lo0") && mgr.is_resident("lo1") && mgr.stats().resident_pages == 4u, "stage1 on-demand loads fill the budget without eviction");
        check(mgr.stats().eviction_count == 0u, "stage1 no eviction was needed");
        // Unknown-name and bad-type failures fail closed.
        check(mgr.get_buffer_view<float>("missing").status.code == StatusCode::not_found, "stage1 unknown name is not_found");
        check(mgr.get_buffer_view<float>("hi0").ok(), "stage1 float view of a float buffer");
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 2: LRU + importance offload under memory pressure.
    // Six 1-page buffers, budget 3 pages, ratio 1.0.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> payloads[6];
        luisa::vector<ReadOnlyBufferRequest> reqs;
        char names[6][16];
        for (uint32_t i = 0u; i < 6u; ++i)
        {
            std::snprintf(names[i], sizeof(names[i]), "b%u", i);
            payloads[i] = f32_payload(page_floats, 1000.0f * static_cast<float>(i + 1u));
            reqs.push_back(make_request(names[i], payloads[i], i == 0u ? 100.0f : 1.0f));
        }
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(3u * page_bytes));
        check(st.ok(), "stage2 schedule", st.message);
        check(mgr.is_resident("b0") && mgr.is_resident("b1") && mgr.is_resident("b2"), "stage2 top-3 value densities pre-allocated");
        check(!mgr.is_resident("b3") && !mgr.is_resident("b4") && !mgr.is_resident("b5"), "stage2 the rest start offloaded");
        // Multiple eviction/reload cycles: the importance-100 buffer never
        // leaves, everything else cycles with bit-exact integrity.
        for (uint32_t cycle = 0u; cycle < 2u; ++cycle)
        {
            for (uint32_t i = 3u; i < 6u; ++i)
            {
                verify_f32(mgr, names[i], payloads[i]);
                check(mgr.is_resident("b0"), "stage2 high-importance buffer survives every eviction");
                check(mgr.stats().resident_pages <= 3u, "stage2 the physical budget is never exceeded");
            }
            verify_f32(mgr, "b0", payloads[0]);
        }
        // The pre-allocated low-importance buffers were evicted long ago;
        // reloading them must still be bit-exact.
        verify_f32(mgr, "b1", payloads[1]);
        verify_f32(mgr, "b2", payloads[2]);
        check(mgr.stats().eviction_count > 0u && mgr.stats().reload_count > 0u, "stage2 eviction and reload counters moved");
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 2b: pure-LRU config evicts strictly the oldest buffer.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> payloads[6];
        luisa::vector<ReadOnlyBufferRequest> reqs;
        char names[6][16];
        for (uint32_t i = 0u; i < 6u; ++i)
        {
            std::snprintf(names[i], sizeof(names[i]), "c%u", i);
            payloads[i] = f32_payload(page_floats, 500.0f + 100.0f * static_cast<float>(i));
            reqs.push_back(make_request(names[i], payloads[i], 1.0f));
        }
        auto cfg = make_config(3u * page_bytes, 0.0f);// nothing pre-allocated
        cfg.lru_weight = 1.0f;
        cfg.importance_weight = 0.0f;
        auto st = mgr.schedule(device, stream, std::move(reqs), cfg);
        check(st.ok(), "stage2b schedule", st.message);
        check(mgr.stats().resident_pages == 0u, "stage2b nothing pre-allocated at ratio 0");
        verify_f32(mgr, "c0", payloads[0]);
        verify_f32(mgr, "c1", payloads[1]);
        verify_f32(mgr, "c2", payloads[2]);
        check(mgr.is_resident("c0") && mgr.is_resident("c1") && mgr.is_resident("c2"), "stage2b first three accesses are resident");
        verify_f32(mgr, "c3", payloads[3]);
        check(!mgr.is_resident("c0") && mgr.is_resident("c3"), "stage2b pure LRU evicts the oldest (c0)");
        verify_f32(mgr, "c4", payloads[4]);
        check(!mgr.is_resident("c1") && mgr.is_resident("c4"), "stage2b pure LRU evicts the oldest (c1)");
        verify_f32(mgr, "c5", payloads[5]);
        check(!mgr.is_resident("c2") && mgr.is_resident("c5"), "stage2b pure LRU evicts the oldest (c2)");
        verify_f32(mgr, "c0", payloads[0]);// reload, bit-exact
        check(!mgr.is_resident("c3") && mgr.is_resident("c0") && mgr.is_resident("c4") && mgr.is_resident("c5"), "stage2b pure LRU evicts the oldest (c3) on the reload");
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 3: prepare(batch) -- MoE-style simultaneous expert residency.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> payloads[4];
        luisa::vector<ReadOnlyBufferRequest> reqs;
        char names[4][16];
        for (uint32_t i = 0u; i < 4u; ++i)
        {
            std::snprintf(names[i], sizeof(names[i]), "e%u", i);
            payloads[i] = f32_payload(page_floats, 7000.0f + 1000.0f * static_cast<float>(i));
            reqs.push_back(make_request(names[i], payloads[i], 1.0f));
        }
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(3u * page_bytes, 0.0f));
        check(st.ok(), "stage3 schedule", st.message);
        const luisa::string_view batch0[] = {"e0", "e1", "e2"};
        check(mgr.prepare(batch0).ok(), "stage3 prepare three experts");
        check(mgr.is_resident("e0") && mgr.is_resident("e1") && mgr.is_resident("e2") && !mgr.is_resident("e3"), "stage3 batch is simultaneously resident");
        const luisa::string_view batch1[] = {"e0", "e1", "e3"};
        check(mgr.prepare(batch1).ok(), "stage3 prepare swaps one expert");
        check(mgr.is_resident("e0") && mgr.is_resident("e1") && mgr.is_resident("e3") && !mgr.is_resident("e2"), "stage3 the swapped-out expert was evicted, the batch stayed");
        // Reading the whole batch through kernels at once (MoE-style).
        verify_f32(mgr, "e0", payloads[0]);
        verify_f32(mgr, "e1", payloads[1]);
        verify_f32(mgr, "e3", payloads[3]);
        // Fail closed: four experts can never be co-resident in three pages,
        // and the refusal must not disturb the current residency.
        const luisa::string_view batch_all[] = {"e0", "e1", "e2", "e3"};
        const auto too_big = mgr.prepare(batch_all);
        check(!too_big.ok() && too_big.code == StatusCode::out_of_memory, "stage3 oversized batch is out_of_memory");
        check(mgr.is_resident("e0") && mgr.is_resident("e1") && mgr.is_resident("e3") && !mgr.is_resident("e2"), "stage3 the failed prepare evicted nothing");
        const luisa::string_view bad_batch[] = {"e0", "nope"};
        check(mgr.prepare(bad_batch).code == StatusCode::not_found, "stage3 unknown batch member is not_found");
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 4: pin / unpin / ScopedPin protection.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> payloads[3];
        luisa::vector<ReadOnlyBufferRequest> reqs;
        char names[3][16];
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            std::snprintf(names[i], sizeof(names[i]), "p%u", i);
            payloads[i] = f32_payload(page_floats, 9000.0f + 1000.0f * static_cast<float>(i));
            reqs.push_back(make_request(names[i], payloads[i], 1.0f));
        }
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes));
        check(st.ok(), "stage4 schedule", st.message);
        check(mgr.pin("p0").ok(), "stage4 pin p0");
        {
            auto info = mgr.buffer_info("p0");
            check(info.ok() && info.value->active_pin_count == 1u, "stage4 pin count is visible");
        }
        verify_f32(mgr, "p2", payloads[2]);// loads p2, must evict p1 (p0 is pinned)
        check(mgr.is_resident("p0") && mgr.is_resident("p2") && !mgr.is_resident("p1"), "stage4 the pinned buffer survived, the unpinned one was evicted");
        check(mgr.evict("p0").code == StatusCode::invalid_argument, "stage4 evict refuses an actively pinned buffer");
        check(mgr.unpin("p0").ok(), "stage4 unpin p0");
        check(mgr.unpin("p0").code == StatusCode::invalid_argument, "stage4 double unpin is invalid_argument");
        check(mgr.evict("p0").ok() && !mgr.is_resident("p0"), "stage4 evict succeeds after unpin");
        {
            auto guard = mgr.acquire_pinned("p1");
            check(guard.ok(), "stage4 acquire_pinned p1");
            check(mgr.is_resident("p1"), "stage4 scoped pin made p1 resident");
            check(mgr.evict("p1").code == StatusCode::invalid_argument, "stage4 evict refuses a scoped-pinned buffer");
            // guard released here
        }
        check(mgr.evict("p1").ok() && !mgr.is_resident("p1"), "stage4 the released scoped pin unprotected p1");
        // A pin held across pressure keeps the buffer resident.
        check(mgr.pin("p0").ok(), "stage4 re-pin p0");
        verify_f32(mgr, "p1", payloads[1]);// loads p1, evicts p2 (p0 protected)
        check(mgr.is_resident("p0") && !mgr.is_resident("p2"), "stage4 the re-pinned buffer survived the pressure");
        check(mgr.unpin("p0").ok(), "stage4 final unpin");
        check(mgr.pin("nope").code == StatusCode::not_found, "stage4 pin of an unknown name is not_found");
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 5: sub-page packed small buffers, odd sizes, byte views.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> s0 = byte_payload(1001u, 11u);// tail 1
        luisa::vector<std::byte> s1 = byte_payload(1002u, 22u);// tail 2
        luisa::vector<std::byte> s2 = byte_payload(1003u, 33u);// tail 3
        luisa::vector<std::byte> s3 = byte_payload(500u, 44u); // word-aligned
        luisa::vector<std::byte> s4 = byte_payload(4093u, 55u);// tail 1
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_request("s0", s0));
        reqs.push_back(make_request("s1", s1));
        reqs.push_back(make_request("s2", s2));
        reqs.push_back(make_request("s3", s3));
        reqs.push_back(make_request("s4", s4));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes));
        check(st.ok(), "stage5 schedule", st.message);
        check(mgr.stats().unit_count == 1u && mgr.stats().resident_pages == 1u, "stage5 all small buffers packed into one page");
        const uint32_t unit = mgr.buffer_info("s0").value->unit_index;
        bool same_unit = true;
        for (const char* n : { "s1", "s2", "s3", "s4" })
        {
            same_unit = same_unit && mgr.buffer_info(n).value->unit_index == unit;
        }
        check(same_unit, "stage5 every packed buffer shares the unit");
        bool aligned = true;
        for (const char* n : { "s0", "s1", "s2", "s3", "s4" })
        {
            aligned = aligned &&
                      (mgr.buffer_info(n).value->byte_offset_in_arena % 256u == 0u);
        }
        check(aligned, "stage5 every packed offset honors the default alignment");
        // Odd sizes round-trip byte-exact through the byte view (the tail word
        // path) and through get_buffer_view<uint8_t>.
        verify_bytes(mgr, "s0", s0);
        verify_bytes(mgr, "s1", s1);
        verify_bytes(mgr, "s2", s2);
        verify_bytes(mgr, "s3", s3);
        verify_bytes(mgr, "s4", s4);
        {
            auto v8 = mgr.get_buffer_view<uint8_t>("s0");
            check(v8.ok() && v8.value->size() == 1001u, "stage5 uint8 view exposes exactly the odd byte size");
            luisa::vector<uint8_t> got(1001u);
            stream << v8.value->copy_to(luisa::span<uint8_t>{got}) << synchronize();
            check_exact_bytes(got, s0, "stage5 uint8 view readback is byte-exact");
        }
        // The word-aligned small buffer reads back through a uint32 kernel.
        verify_u32(mgr, "s3", s3);
        // ...but a non-word-multiple size refuses a uint32 view.
        check(mgr.get_buffer_view<uint32_t>("s0").status.code == StatusCode::invalid_argument, "stage5 uint32 view of an odd-size buffer is invalid_argument");
        check(mgr.get_byte_buffer_view("s0").ok(), "stage5 byte view of the odd-size buffer still works");
        // host_data() exposes the retained upload source.
        {
            auto hd = mgr.host_data("s2");
            check(hd.ok() && hd.value->size() == s2.size() && std::memcmp(hd.value->data(), s2.data(), s2.size()) == 0, "stage5 host_data returns the retained bytes");
        }
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 6: set_importance, evict_all_unpinned, trim_free_heaps,
    // re-schedule.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> pa = f32_payload(page_floats, 11000.0f);
        luisa::vector<std::byte> pb = f32_payload(page_floats, 12000.0f);
        luisa::vector<std::byte> pc = f32_payload(page_floats, 13000.0f);
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_request("A", pa, 1.0f));
        reqs.push_back(make_request("B", pb, 1.0f));
        reqs.push_back(make_request("C", pc, 1.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes));
        check(st.ok(), "stage6 schedule", st.message);
        verify_f32(mgr, "C", pc);// loads C, evicts A (lowest unit index of the tie)
        check(mgr.is_resident("B") && mgr.is_resident("C") && !mgr.is_resident("A"), "stage6 equal importance evicts the lowest unit index");
        check(mgr.set_importance("C", 100.0f).ok(), "stage6 raise C's importance");
        verify_f32(mgr, "A", pa);// loads A: C (importance 100) must survive
        check(mgr.is_resident("C") && mgr.is_resident("A") && !mgr.is_resident("B"), "stage6 the raised importance protected C");
        check(mgr.set_importance("C", 0.001f).ok(), "stage6 lower C's importance");
        verify_f32(mgr, "B", pb);// loads B: C (importance 0.001) must go
        check(!mgr.is_resident("C") && mgr.is_resident("A") && mgr.is_resident("B"), "stage6 the lowered importance doomed C");
        check(mgr.set_importance("C", std::numeric_limits<float>::quiet_NaN()).code == StatusCode::invalid_argument, "stage6 NaN importance is invalid_argument");
        // evict_all_unpinned keeps only the pinned buffer.
        check(mgr.pin("A").ok(), "stage6 pin A");
        check(mgr.evict_all_unpinned().ok(), "stage6 evict_all_unpinned");
        check(mgr.is_resident("A") && !mgr.is_resident("B"), "stage6 only the pinned buffer survived");
        check(mgr.stats().free_heap_count > 0u, "stage6 evictions filled the free list");
        mgr.trim_free_heaps();
        check(mgr.stats().free_heap_count == 0u, "stage6 trim emptied the free list");
        check(mgr.unpin("A").ok(), "stage6 unpin A");
        // Re-schedule a second task on the same manager.
        luisa::vector<std::byte> pz = f32_payload(page_floats, 14000.0f);
        luisa::vector<ReadOnlyBufferRequest> reqs2;
        reqs2.push_back(make_request("z0", pz, 1.0f));
        auto st2 = mgr.schedule(device, stream, std::move(reqs2), make_config(2u * page_bytes));
        check(st2.ok(), "stage6 re-schedule", st2.message);
        check(mgr.contains("z0") && !mgr.contains("A") && mgr.valid() && mgr.stats().buffer_count == 1u, "stage6 the second schedule replaced the first");
        verify_f32(mgr, "z0", pz);
        // A failing re-schedule leaves the working schedule untouched.
        luisa::vector<ReadOnlyBufferRequest> bad_reqs;
        bad_reqs.push_back(make_request("z0", pz, 1.0f));
        bad_reqs.push_back(make_request("z0", pz, 1.0f));// duplicate name
        auto bad_cfg = make_config(2u * page_bytes);
        auto st3 = mgr.schedule(device, stream, std::move(bad_reqs), bad_cfg);
        check(!st3.ok() && st3.code == StatusCode::invalid_argument, "stage6 duplicate names are invalid_argument");
        check(mgr.contains("z0") && mgr.is_resident("z0"), "stage6 the failed re-schedule changed nothing");
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 7: multi-arena management with cross-arena heap recycling.
    // max_arena_bytes = 2 pages, five 1-page buffers -> three arenas,
    // budget 3 pages.
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> payloads[5];
        luisa::vector<ReadOnlyBufferRequest> reqs;
        char names[5][16];
        for (uint32_t i = 0u; i < 5u; ++i)
        {
            std::snprintf(names[i], sizeof(names[i]), "m%u", i);
            payloads[i] = f32_payload(page_floats, 20000.0f + 1000.0f * static_cast<float>(i));
            reqs.push_back(make_request(names[i], payloads[i], 1.0f));
        }
        auto cfg = make_config(3u * page_bytes);
        cfg.max_arena_bytes = 2u * page_bytes;
        auto st = mgr.schedule(device, stream, std::move(reqs), cfg);
        check(st.ok(), "stage7 schedule", st.message);
        check(mgr.stats().arena_count == 3u, "stage7 three arenas were created");
        check(mgr.is_resident("m0") && mgr.is_resident("m1") && mgr.is_resident("m2") && !mgr.is_resident("m3") && !mgr.is_resident("m4"), "stage7 the first three units pre-allocated across arenas");
        // Under pressure every load evicts; recycled heaps migrate across
        // arenas. Every reload must stay bit-exact (no-alias verification).
        for (uint32_t round = 0u; round < 2u; ++round)
        {
            for (uint32_t i = 0u; i < 5u; ++i)
            {
                verify_f32(mgr, names[i], payloads[i]);
                check(mgr.stats().resident_pages <= 3u, "stage7 the physical budget holds across arenas");
            }
        }
        check(mgr.stats().arena_count == 3u && mgr.stats().eviction_count > 0u && mgr.stats().reload_count > 0u, "stage7 arenas stable, evictions and cross-arena reloads happened");
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 8: teardown with in-flight GPU work (no synchronize first).
    // ------------------------------------------------------------------
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> payload = f32_payload(page_floats, 30000.0f);
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_request("live", payload, 1.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes));
        check(st.ok(), "stage8 schedule", st.message);
        auto view = mgr.get_buffer_view<float>("live");
        check(view.ok(), "stage8 view");
        // Dispatch and destroy the manager WITHOUT synchronizing: the
        // destructor must drain the stream before unmapping.
        stream << copy_f32(*view.value, scratch_f32.view(), page_floats).dispatch(page_floats);
    }
    stream.synchronize();
    check(true, "stage8 teardown with in-flight kernel completed");

    // ------------------------------------------------------------------
    // Stage 9: Persistent and Offload buffer types.
    // 9a: Persistent-only schedule (no sparse arenas, budget < 1 sparse page).
    // 9b: Mixed Persistent + Offload under pure-LRU eviction pressure.
    // ------------------------------------------------------------------
    {
        // 9a: Persistent-only schedule.
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> pf = f32_payload(4096u, 40000.0f);
        luisa::vector<std::byte> podd = byte_payload(137u, 0xCAFEBABEull);
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_persistent_request("p_f32", pf));
        reqs.push_back(make_persistent_request("p_odd", podd));
        // Budget much smaller than one 2 MiB sparse page: succeeds because no
        // sparse Offload buffers are present.
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(32768u));
        check(st.ok(), "stage9a persistent-only schedule", st.message);
        const auto s = mgr.stats();
        check(mgr.valid() && s.persistent_arena_count == 1u && s.arena_count == 0u && s.unit_count == 0u && s.persistent_buffer_count == 2u && s.resident_buffer_count == 2u && s.resident_pages == 0u && s.resident_bytes == s.persistent_bytes && s.persistent_bytes > 0u, "stage9a persistent-only stats report dense arena with zero sparse state");
        auto info_f = mgr.buffer_info("p_f32");
        check(info_f.ok() && info_f.value->type == ReadOnlyBufferType::Persistent && info_f.value->unit_index == kInvalidUnitIndex && info_f.value->resident, "stage9a buffer_info reports Persistent");
        check(mgr.host_data("p_f32").status.code == StatusCode::unsupported, "stage9a persistent buffer does not retain host_data");
        check(mgr.evict("p_f32").code == StatusCode::invalid_argument, "stage9a evict refuses persistent buffer");
        check(mgr.evict_all_unpinned().ok() && mgr.is_resident("p_f32") && mgr.is_resident("p_odd"), "stage9a evict_all_unpinned keeps persistent buffers resident");
        verify_f32(mgr, "p_f32", pf);
        verify_bytes(mgr, "p_odd", podd);
        check(mgr.get_buffer_view<uint32_t>("p_odd").status.code == StatusCode::invalid_argument, "stage9a non-word-multiple persistent buffer refuses uint32 view");
        stream.synchronize();
    }
    {
        // 9b: Mixed Persistent + Offload under heavy pure-LRU churn.
        ReadOnlyBufferManager mgr;
        luisa::vector<std::byte> pf = f32_payload(8192u, 50000.0f);
        luisa::vector<std::byte> podd = byte_payload(515u, 0x123456789ull);
        luisa::vector<std::byte> offloads[4];
        char onames[4][16];
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_persistent_request("p_weights", pf));
        reqs.push_back(make_persistent_request("p_norm", podd));
        for (uint32_t i = 0u; i < 4u; ++i)
        {
            std::snprintf(onames[i], sizeof(onames[i]), "off%u", i);
            offloads[i] = f32_payload(page_floats, 60000.0f + 1000.0f * static_cast<float>(i));
            reqs.push_back(make_request(onames[i], offloads[i], 1.0f));
        }
        // Persistent dense bytes: 32768 + 516 (aligned at 32768) = 33284 B.
        // Budget = 2 sparse pages + 65536 B -> fits both persistent buffers +
        // exactly 2 sparse offload pages.
        auto cfg = make_config(2u * page_bytes + 65536u, 0.0f);
        cfg.lru_weight = 1.0f;
        cfg.importance_weight = 0.0f;
        auto st = mgr.schedule(device, stream, std::move(reqs), cfg);
        check(st.ok(), "stage9b mixed schedule", st.message);
        const auto s0 = mgr.stats();
        check(s0.persistent_arena_count == 1u && s0.persistent_buffer_count == 2u && s0.max_physical_pages == 2u && s0.resident_pages == 0u && s0.resident_bytes == s0.persistent_bytes, "stage9b ratio 0 preallocates persistent buffers only");
        check(mgr.is_resident("p_weights") && mgr.is_resident("p_norm"), "stage9b persistent buffers always resident right after schedule");
        check(!mgr.is_resident("off0") && !mgr.is_resident("off1") && !mgr.is_resident("off2") && !mgr.is_resident("off3"), "stage9b offload buffers start offloaded at ratio 0");
        check(mgr.host_data("p_weights").status.code == StatusCode::unsupported && mgr.host_data("off0").ok(), "stage9b offload retains host_data while persistent releases it");

        // Prepare mixing Persistent + Offload works without self-eviction.
        const luisa::string_view batch[] = {"p_weights", "off0", "off1"};
        check(mgr.prepare(batch).ok(), "stage9b mixed prepare succeeds");
        check(mgr.is_resident("p_weights") && mgr.is_resident("off0") && mgr.is_resident("off1"), "stage9b mixed prepare keeps all requested buffers resident");

        // Churn through all 4 offload buffers twice (forces repeated eviction
        // and reload); persistent buffers must stay resident and bit-exact.
        for (uint32_t round = 0u; round < 2u; ++round)
        {
            for (uint32_t i = 0u; i < 4u; ++i)
            {
                verify_f32(mgr, onames[i], offloads[i]);
                check(mgr.is_resident("p_weights") && mgr.is_resident("p_norm"), "stage9b persistent buffers never evicted under offload churn");
                check(mgr.stats().resident_bytes <= cfg.max_reserved_bytes, "stage9b total resident bytes respect max_reserved_bytes");
            }
        }
        check(mgr.stats().eviction_count > 0u && mgr.stats().reload_count > 0u, "stage9b offload buffers evicted and reloaded");

        // evict() refuses persistent; evict_all_unpinned() evicts only offload.
        check(mgr.evict("p_weights").code == StatusCode::invalid_argument, "stage9b evict refuses persistent buffer");
        check(mgr.evict_all_unpinned().ok(), "stage9b evict_all_unpinned");
        check(mgr.is_resident("p_weights") && mgr.is_resident("p_norm") && mgr.stats().resident_pages == 0u && mgr.stats().resident_buffer_count == 2u, "stage9b evict_all_unpinned leaves only persistent buffers resident");

        // Verify persistent buffers bit-exact after all offload churn & eviction.
        verify_f32(mgr, "p_weights", pf);
        verify_bytes(mgr, "p_norm", podd);

        // Pin/ScopedPin work uniformly on Persistent buffers.
        {
            auto guard = mgr.acquire_pinned("p_weights");
            check(guard.ok() && mgr.buffer_info("p_weights").value->active_pin_count == 1u, "stage9b acquire_pinned works on persistent buffer");
        }
        check(mgr.buffer_info("p_weights").value->active_pin_count == 0u, "stage9b ScopedPin released on persistent buffer");
        stream.synchronize();
    }

    // ------------------------------------------------------------------
    // Stage 10: lazy host-data factories.
    // - nonresident entries never invoke the factory;
    // - schedule pre-allocation invokes it once for pre-allocated entries;
    // - bytes are released on eviction and the factory runs again on reload;
    // - wrong sizes and factory failures fail closed with Status;
    // - eager requests and host_data() are unchanged;
    // - teardown with an in-flight lazy upload is safe.
    {
        LazyProbe p0, p1;
        p0.payload = f32_payload(page_floats, 70000.0f);
        p1.payload = f32_payload(page_floats, 71000.0f);
        // Probes are declared BEFORE the manager, so they outlive its destructor
        // (which must not invoke factories).
        ReadOnlyBufferManager                mgr;
        luisa::vector<ReadOnlyBufferRequest> lazy_reqs;
        lazy_reqs.push_back(make_lazy_request("lazy0", &p0, 1.0f));
        lazy_reqs.push_back(make_lazy_request("lazy1", &p1, 0.5f));
        lazy_reqs.push_back(make_request("eager0", f32_payload(page_floats, 72000.0f), 0.5f));
        auto st = mgr.schedule(device, stream, std::move(lazy_reqs), make_config(4u * page_bytes, 0.0f));
        check(st.ok(), "stage10 lazy schedule", st.message);
        check(p0.calls == 0u && p1.calls == 0u, "stage10 factories are not called for nonresident entries");
        check(mgr.stats().lazy_host_bytes == 0u, "stage10 no lazy host bytes are retained after schedule");
        check(mgr.host_data("lazy0").status.code == StatusCode::not_found, "stage10 nonresident lazy host_data is not_found");
        check(mgr.host_data("eager0").ok(), "stage10 eager host_data is unchanged");
        verify_f32(mgr, "lazy0", p0.payload);
        check(p0.calls == 1u && p1.calls == 0u, "stage10 loading lazy0 invokes only its factory");
        check(mgr.stats().lazy_host_bytes == p0.payload.size(), "stage10 resident lazy bytes are accounted");
        {
            auto hd = mgr.host_data("lazy0");
            check(hd.ok() && hd.value->size() == p0.payload.size() && std::memcmp(hd.value->data(), p0.payload.data(), p0.payload.size()) == 0, "stage10 resident lazy host_data is materialized and exact");
        }
        check(mgr.evict("lazy0").ok(), "stage10 evict lazy0");
        check(!mgr.is_resident("lazy0") && mgr.stats().lazy_host_bytes == 0u, "stage10 eviction releases factory-produced bytes");
        check(mgr.host_data("lazy0").status.code == StatusCode::not_found, "stage10 evicted lazy host_data is not_found");
        verify_f32(mgr, "lazy0", p0.payload);
        check(p0.calls == 2u && mgr.stats().lazy_host_bytes == p0.payload.size(), "stage10 reload invokes the factory again");
        stream.synchronize();
    }
    // Pre-allocation calls a factory during schedule().
    {
        LazyProbe hi, lo;
        hi.payload = f32_payload(page_floats, 73000.0f);
        lo.payload = f32_payload(page_floats, 74000.0f);
        ReadOnlyBufferManager                mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_lazy_request("hi", &hi, 10.0f));
        reqs.push_back(make_lazy_request("lo", &lo, 0.1f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(page_bytes, 1.0f));
        check(st.ok(), "stage10 prealloc schedule", st.message);
        check(mgr.is_resident("hi") && !mgr.is_resident("lo"), "stage10 value density pre-allocates only hi");
        check(hi.calls == 1u && lo.calls == 0u, "stage10 pre-allocation invokes only the resident factory");
        check(mgr.stats().lazy_host_bytes == hi.payload.size(), "stage10 pre-allocated lazy bytes are accounted");
        verify_f32(mgr, "hi", hi.payload);
        check(mgr.evict("hi").ok() && mgr.stats().lazy_host_bytes == 0u, "stage10 pre-allocated lazy bytes are released on eviction");
        stream.synchronize();
    }
    // Wrong byte count and factory failure propagation.
    {
        LazyProbe bad;
        bad.payload    = f32_payload(page_floats, 75000.0f);
        bad.wrong_size = true;
        ReadOnlyBufferManager                mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_lazy_request("bad", &bad, 1.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes, 0.0f));
        check(st.ok(), "stage10 bad-size schedule", st.message);
        auto view = mgr.get_buffer_view<uint32_t>("bad");
        check(!view.ok() && view.status.code == StatusCode::invalid_argument, "stage10 wrong factory byte size fails closed");
        check(bad.calls == 1u && !mgr.is_resident("bad") && mgr.stats().lazy_host_bytes == 0u, "stage10 wrong-size factory leaves the entry nonresident");
        bad.wrong_size = false;
        check(mgr.get_buffer_view<uint32_t>("bad").ok(), "stage10 corrected factory succeeds");
        check(bad.calls == 2u && mgr.is_resident("bad") && mgr.stats().lazy_host_bytes == bad.payload.size(), "stage10 corrected factory materializes exactly once");
        stream.synchronize();
    }
    {
        LazyProbe fail;
        fail.payload = f32_payload(page_floats, 76000.0f);
        fail.fail    = true;
        ReadOnlyBufferManager                mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_lazy_request("fail", &fail, 1.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes, 0.0f));
        check(st.ok(), "stage10 failing-factory schedule", st.message);
        auto view = mgr.get_buffer_view<uint32_t>("fail");
        check(!view.ok() && view.status.code == StatusCode::out_of_memory && view.status.message == "synthetic lazy factory failure", "stage10 factory failure propagates its Status unchanged");
        check(fail.calls == 1u && !mgr.is_resident("fail") && mgr.stats().lazy_host_bytes == 0u, "stage10 factory failure leaves the entry nonresident");
        fail.fail = false;
        check(mgr.get_buffer_view<uint32_t>("fail").ok() && fail.calls == 2u, "stage10 a later reload retries the factory");
        stream.synchronize();
    }
    // A factory failure during schedule pre-allocation fails closed and tears the
    // fresh schedule down.
    {
        LazyProbe fail;
        fail.payload = f32_payload(page_floats, 75500.0f);
        fail.fail    = true;
        ReadOnlyBufferManager                mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_lazy_request("prealloc_fail", &fail, 10.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(page_bytes, 1.0f));
        check(!st.ok() && st.code == StatusCode::out_of_memory && st.message == "synthetic lazy factory failure", "stage10 pre-allocation factory failure fails closed");
        check(fail.calls == 1u && !mgr.valid(), "stage10 failed pre-allocation leaves no manager state");
        stream.synchronize();
    }

    // A factory failure that WOULD require eviction fails before touching residency.
    {
        LazyProbe fail;
        fail.payload = f32_payload(page_floats, 76500.0f);
        fail.fail    = true;
        ReadOnlyBufferManager                mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_request("keepA", f32_payload(page_floats, 76600.0f), 1.0f));
        reqs.push_back(make_request("keepB", f32_payload(page_floats, 76700.0f), 1.0f));
        reqs.push_back(make_lazy_request("fail_evict", &fail, 1.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes, 0.0f));
        check(st.ok(), "stage10 eviction-failure schedule", st.message);
        verify_f32(mgr, "keepA", f32_payload(page_floats, 76600.0f));
        verify_f32(mgr, "keepB", f32_payload(page_floats, 76700.0f));
        check(mgr.stats().resident_pages == 2u, "stage10 eviction-failure budget full");
        const auto evictions_before = mgr.stats().eviction_count;
        auto       view             = mgr.get_buffer_view<uint32_t>("fail_evict");
        check(!view.ok() && view.status.code == StatusCode::out_of_memory, "stage10 failing load reports the factory error");
        check(mgr.is_resident("keepA") && mgr.is_resident("keepB") && mgr.stats().eviction_count == evictions_before, "stage10 factory failure evicts nothing");
        check(fail.calls == 1u && mgr.stats().lazy_host_bytes == 0u, "stage10 failed eviction-load retains no lazy bytes");
        stream.synchronize();
    }

    // Request contract validation (before any device work).
    {
        LazyProbe probe;
        probe.payload = f32_payload(page_floats, 77000.0f);
        ReadOnlyBufferManager                mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        auto                                 zero = make_lazy_request("zero", &probe);
        zero.byte_size                            = 0u;
        reqs.push_back(std::move(zero));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes, 0.0f));
        check(!st.ok() && st.code == StatusCode::invalid_argument && st.detail == "byte_size", "stage10 lazy request without byte_size is invalid_argument");
        luisa::vector<ReadOnlyBufferRequest> both;
        auto                                 r = make_lazy_request("both", &probe);
        r.host_data                            = f32_payload(page_floats, 78000.0f);
        both.push_back(std::move(r));
        st = mgr.schedule(device, stream, std::move(both), make_config(2u * page_bytes, 0.0f));
        check(!st.ok() && st.code == StatusCode::invalid_argument && st.detail == "host_data_factory", "stage10 eager+lazy is invalid_argument");
        luisa::vector<ReadOnlyBufferRequest> persistent;
        persistent.push_back(make_lazy_request("p_lazy", &probe, 1.0f, false, ReadOnlyBufferType::Persistent));
        st = mgr.schedule(device, stream, std::move(persistent), make_config(2u * page_bytes, 0.0f));
        check(!st.ok() && st.code == StatusCode::invalid_argument && st.detail == "host_data_factory", "stage10 lazy Persistent request is invalid_argument");
        luisa::vector<ReadOnlyBufferRequest> mismatch;
        auto                                 eager = make_request("eager", f32_payload(4u, 79000.0f));
        eager.byte_size                            = eager.host_data.size() + 4u;
        mismatch.push_back(std::move(eager));
        st = mgr.schedule(device, stream, std::move(mismatch), make_config(2u * page_bytes, 0.0f));
        check(!st.ok() && st.code == StatusCode::invalid_argument && st.detail == "byte_size", "stage10 eager byte_size mismatch is invalid_argument");
    }
    // Teardown with a materialized lazy upload still in flight.
    {
        LazyProbe probe;
        probe.payload = f32_payload(page_floats, 80000.0f);
        {
            ReadOnlyBufferManager                mgr;
            luisa::vector<ReadOnlyBufferRequest> reqs;
            reqs.push_back(make_lazy_request("td", &probe, 1.0f));
            auto st = mgr.schedule(device, stream, std::move(reqs), make_config(2u * page_bytes, 0.0f));
            check(st.ok(), "stage10 teardown schedule", st.message);
            check(mgr.get_buffer_view<uint32_t>("td").ok() && probe.calls == 1u, "stage10 teardown buffer materialized");
            // No synchronize: the destructor must drain the upload and release the
            // factory bytes safely.
        }
        stream.synchronize();
        check(probe.calls == 1u, "stage10 teardown did not invoke the factory again");
    }

    // ------------------------------------------------------------------
    // Stage 11: W2 in-place lazy factories + bounded factory host-block
    // pool, W5 prefetch_on_create=false, W7 index-based importance.
    // ------------------------------------------------------------------
    constexpr uint64_t kSmallBytes = 4096u;
    struct IntoProbe {
        uint32_t calls{ 0u };
        bool fail{ false };
        bool wrong_size{ false };
        luisa::vector<std::byte> payload;
    };
    const auto make_into_request = [](luisa::string name, IntoProbe* probe, float importance = 1.0f) {
        ReadOnlyBufferRequest r;
        r.name = std::move(name);
        r.byte_size = probe->payload.size();
        r.host_data_factory_into = [probe](luisa::vector<std::byte>& out) noexcept -> Status {
            ++probe->calls;
            if (probe->fail)
            {
                return Status::error(StatusCode::out_of_memory, "synthetic in-place factory failure", "into");
            }
            if (probe->wrong_size && !out.empty()) { out.pop_back(); }
            else { std::memcpy(out.data(), probe->payload.data(), probe->payload.size()); }
            return Status::success();
        };
        r.type = ReadOnlyBufferType::Offload;
        r.importance = importance;
        r.alignment = 256u;
        return r;
    };
    const auto make_pool_config = [&](uint64_t reserved_pages, float ratio, uint64_t cache_bytes) {
        ReadOnlyBufferScheduleConfig c;
        c.max_reserved_bytes = reserved_pages * page_bytes;
        c.preallocate_budget_ratio = ratio;
        c.pack_small_buffers = false;
        c.prefetch_on_create = false;
        c.factory_host_cache_bytes = cache_bytes;
        return c;
    };
    // In-place factory contract: wrong size and failure leave the entry
    // nonresident; a corrected factory materializes once; evicted pooled bytes
    // are not visible through host_data()/lazy_host_bytes; reload invokes the
    // factory again with bit-exact data.
    {
        IntoProbe bad;
        bad.payload = byte_payload(kSmallBytes, 91001u);
        bad.wrong_size = true;
        ReadOnlyBufferManager mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_into_request("into_bad", &bad, 1.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_pool_config(2u, 0.0f, 2u * kSmallBytes));
        check(st.ok(), "stage11 in-place schedule", st.message);
        check(!mgr.is_resident("into_bad") && bad.calls == 0u && mgr.stats().lazy_host_bytes == 0u, "stage11 nonresident in-place entry is uncalled and uncounted");
        check(mgr.host_data("into_bad").status.code == StatusCode::not_found, "stage11 nonresident in-place host_data is not_found");
        auto view = mgr.get_buffer_view<uint32_t>("into_bad");
        check(!view.ok() && view.status.code == StatusCode::invalid_argument && view.status.detail == "host_data_factory_into", "stage11 in-place wrong size fails closed");
        check(bad.calls == 1u && !mgr.is_resident("into_bad") && mgr.stats().lazy_host_bytes == 0u, "stage11 in-place wrong-size leaves entry nonresident");
        check(mgr.stats().factory_pool_bytes <= 2u * kSmallBytes, "stage11 failed in-place block stays within the pool cap");
        bad.wrong_size = false;
        check(mgr.get_buffer_view<uint32_t>("into_bad").ok(), "stage11 corrected in-place factory succeeds");
        check(bad.calls == 2u && mgr.is_resident("into_bad") && mgr.stats().lazy_host_bytes == kSmallBytes, "stage11 corrected in-place factory materializes exactly once");
        verify_u32(mgr, "into_bad", bad.payload);
        auto hd = mgr.host_data("into_bad");
        check(hd.ok() && hd.value->size() == bad.payload.size() && std::memcmp(hd.value->data(), bad.payload.data(), bad.payload.size()) == 0, "stage11 resident in-place host_data is materialized and exact");
        check(mgr.evict("into_bad").ok(), "stage11 evict in-place buffer");
        check(!mgr.is_resident("into_bad") && mgr.stats().lazy_host_bytes == 0u, "stage11 eviction releases in-place lazy bytes");
        check(mgr.host_data("into_bad").status.code == StatusCode::not_found, "stage11 evicted pooled in-place host_data is not_found");
        check(mgr.stats().factory_pool_bytes <= 2u * kSmallBytes && mgr.stats().factory_pool_block_count <= 2u, "stage11 evicted in-place block stays within the pool cap");
        check(mgr.get_buffer_view<uint32_t>("into_bad").ok(), "stage11 in-place reload succeeds");
        check(bad.calls == 3u && mgr.is_resident("into_bad") && mgr.stats().lazy_host_bytes == kSmallBytes, "stage11 reload invokes the in-place factory again");
        verify_u32(mgr, "into_bad", bad.payload);
        stream.synchronize();
    }
    // In-place factory failure propagation and retry.
    {
        IntoProbe fail;
        fail.payload = byte_payload(kSmallBytes, 91002u);
        fail.fail = true;
        ReadOnlyBufferManager mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_into_request("into_fail", &fail, 1.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_pool_config(2u, 0.0f, kSmallBytes));
        check(st.ok(), "stage11 failing in-place schedule", st.message);
        auto view = mgr.get_buffer_view<uint32_t>("into_fail");
        check(!view.ok() && view.status.code == StatusCode::out_of_memory && view.status.message == "synthetic in-place factory failure", "stage11 in-place failure propagates its Status unchanged");
        check(fail.calls == 1u && !mgr.is_resident("into_fail") && mgr.stats().lazy_host_bytes == 0u, "stage11 in-place failure leaves the entry nonresident");
        check(mgr.stats().factory_pool_bytes <= kSmallBytes, "stage11 failed in-place block stays within the pool cap");
        fail.fail = false;
        check(mgr.get_buffer_view<uint32_t>("into_fail").ok() && fail.calls == 2u, "stage11 a later in-place reload retries the factory");
        verify_u32(mgr, "into_fail", fail.payload);
        stream.synchronize();
    }
    // Pool byte cap across eviction/reload churn: never exceeded, stale bytes
    // from a prior tenant fully overwritten, every reload bit-exact.
    {
        IntoProbe probes[3];
        luisa::string names[3] = { "pool0", "pool1", "pool2" };
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            probes[i].payload = byte_payload(kSmallBytes, 91010u + i);
        }
        const uint64_t cache_cap = 2u * kSmallBytes;
        ReadOnlyBufferManager mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            reqs.push_back(make_into_request(names[i], &probes[i], 1.0f));
        }
        auto st = mgr.schedule(device, stream, std::move(reqs), make_pool_config(4u, 0.0f, cache_cap));
        check(st.ok(), "stage11 pool churn schedule", st.message);
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            verify_u32(mgr, names[i].c_str(), probes[i].payload);
            check(probes[i].calls == 1u, "stage11 pool initial load calls the factory once");
        }
        check(mgr.stats().lazy_host_bytes == 3u * kSmallBytes, "stage11 lazy_host_bytes counts resident materialized entries only");
        check(mgr.stats().factory_pool_bytes == 0u, "stage11 resident entries hold their blocks outside the idle pool");
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            check(mgr.evict(names[i]).ok(), "stage11 pool evict");
            check(mgr.stats().factory_pool_bytes <= cache_cap, "stage11 pool bytes never exceed the cap on eviction");
            check(mgr.stats().factory_pool_block_count <= 2u, "stage11 pool block count never exceeds the cap on eviction");
            check(mgr.host_data(names[i]).status.code == StatusCode::not_found, "stage11 evicted pooled host_data is not_found");
        }
        check(mgr.stats().lazy_host_bytes == 0u, "stage11 all evicted pooled entries count zero lazy_host_bytes");
        check(mgr.stats().factory_pool_bytes > 0u && mgr.stats().factory_pool_block_count > 0u, "stage11 pool retains bounded reusable blocks");
        for (uint32_t round = 0u; round < 4u; ++round)
        {
            for (uint32_t i = 0u; i < 3u; ++i)
            {
                verify_u32(mgr, names[i].c_str(), probes[i].payload);
                check(probes[i].calls == 2u + round, "stage11 churn reload invokes the factory once with fresh bytes");
                check(mgr.stats().factory_pool_bytes <= cache_cap, "stage11 pool bytes stay capped while loading");
            }
            check(mgr.stats().lazy_host_bytes == 3u * kSmallBytes, "stage11 resident lazy_host_bytes restored after reload");
            for (uint32_t i = 0u; i < 3u; ++i)
            {
                check(mgr.evict(names[i]).ok(), "stage11 churn evict");
                check(mgr.stats().factory_pool_bytes <= cache_cap, "stage11 pool bytes stay capped across churn");
                check(mgr.stats().factory_pool_block_count <= 2u, "stage11 pool blocks stay capped across churn");
                check(mgr.host_data(names[i]).status.code == StatusCode::not_found, "stage11 churn evicted host_data is not_found");
            }
            check(mgr.stats().lazy_host_bytes == 0u, "stage11 churn eviction clears lazy_host_bytes");
        }
        stream.synchronize();
    }
    // W5: prefetch_on_create=false keeps the plan/capacity identical, loads
    // persistent and pinned buffers at create, and loads unpinned units on
    // first touch.
    {
        const auto pref_payload = byte_payload(kSmallBytes, 91020u);
        const auto pin_payload = byte_payload(kSmallBytes, 91021u);
        const auto un_payload = byte_payload(kSmallBytes, 91022u);
        IntoProbe lazy_no, lazy_yes;
        lazy_no.payload = byte_payload(kSmallBytes, 91023u);
        lazy_yes.payload = byte_payload(kSmallBytes, 91024u);
        const auto make_pref_reqs = [&](IntoProbe* lazy_probe, const luisa::string& lazy_name) {
            luisa::vector<ReadOnlyBufferRequest> reqs;
            reqs.push_back(make_persistent_request("pref_p", pref_payload));
            reqs.push_back(make_request("pref_pin", pin_payload, 1.0f, 1u, true));
            reqs.push_back(make_into_request(lazy_name, lazy_probe, 1.0f));
            reqs.push_back(make_request("pref_un", un_payload, 1.0f));
            return reqs;
        };
        uint32_t max_pages_no = 0u;
        uint32_t max_pages_yes = 0u;
        {
            ReadOnlyBufferManager mgr;
            auto cfg = make_pool_config(6u, 1.0f, 0u);
            auto st = mgr.schedule(device, stream, make_pref_reqs(&lazy_no, "pref_lazy_no"), cfg);
            check(st.ok(), "stage11 prefetch=false schedule", st.message);
            max_pages_no = mgr.stats().max_physical_pages;
            check(mgr.is_resident("pref_p") && mgr.is_resident("pref_pin"), "stage11 prefetch=false uploads persistent and pinned buffers at create");
            check(!mgr.is_resident("pref_lazy_no") && !mgr.is_resident("pref_un"), "stage11 prefetch=false leaves unpinned preallocated units nonresident");
            check(lazy_no.calls == 0u && mgr.stats().lazy_host_bytes == 0u, "stage11 prefetch=false does not invoke lazy factories at create");
            check(mgr.host_data("pref_lazy_no").status.code == StatusCode::not_found, "stage11 prefetch=false lazy host_data is not_found");
            check(mgr.stats().resident_unit_count == 1u, "stage11 prefetch=false maps only the pinned offload unit");
            verify_u32(mgr, "pref_p", pref_payload);
            verify_u32(mgr, "pref_pin", pin_payload);
            verify_u32(mgr, "pref_un", un_payload);
            verify_u32(mgr, "pref_lazy_no", lazy_no.payload);
            check(lazy_no.calls == 1u && mgr.is_resident("pref_lazy_no") && mgr.is_resident("pref_un") && mgr.stats().resident_unit_count == 3u, "stage11 prefetch=false loads unpinned units on demand");
            check(mgr.stats().lazy_host_bytes == kSmallBytes, "stage11 on-demand lazy bytes are accounted while resident");
        }
        {
            ReadOnlyBufferManager mgr;
            auto cfg = make_pool_config(6u, 1.0f, 0u);
            cfg.prefetch_on_create = true;
            auto st = mgr.schedule(device, stream, make_pref_reqs(&lazy_yes, "pref_lazy_yes"), cfg);
            check(st.ok(), "stage11 prefetch=true schedule", st.message);
            max_pages_yes = mgr.stats().max_physical_pages;
            check(mgr.is_resident("pref_p") && mgr.is_resident("pref_pin") && mgr.is_resident("pref_lazy_yes") && mgr.is_resident("pref_un"), "stage11 prefetch=true preloads every preallocated unit");
            check(lazy_yes.calls == 1u && mgr.stats().lazy_host_bytes == kSmallBytes, "stage11 prefetch=true materializes the preallocated lazy entry once");
            verify_u32(mgr, "pref_p", pref_payload);
            verify_u32(mgr, "pref_pin", pin_payload);
            verify_u32(mgr, "pref_un", un_payload);
            verify_u32(mgr, "pref_lazy_yes", lazy_yes.payload);
        }
        check(max_pages_no == max_pages_yes && max_pages_no > 0u, "stage11 prefetch_on_create does not change the planned capacity");
        stream.synchronize();
    }
    // W7: index-based importance updates match the name-based API and fail
    // closed atomically on malformed batches.
    {
        ReadOnlyBufferManager mgr;
        luisa::vector<ReadOnlyBufferRequest> reqs;
        reqs.push_back(make_request("imp_a", byte_payload(kSmallBytes, 91101u), 1.0f));
        reqs.push_back(make_request("imp_b", byte_payload(kSmallBytes, 91102u), 1.0f));
        reqs.push_back(make_request("imp_c", byte_payload(kSmallBytes, 91103u), 1.0f));
        auto st = mgr.schedule(device, stream, std::move(reqs), make_pool_config(4u, 0.0f, 0u));
        check(st.ok(), "stage11 importance schedule", st.message);
        const auto ia = mgr.buffer_info("imp_a");
        const auto ib = mgr.buffer_info("imp_b");
        const auto ic = mgr.buffer_info("imp_c");
        check(ia.ok() && ib.ok() && ic.ok(), "stage11 importance buffer_info");
        const uint32_t idx_a = ia.value->buffer_index;
        const uint32_t idx_b = ib.value->buffer_index;
        const uint32_t idx_c = ic.value->buffer_index;
        check(mgr.set_importance_by_index(idx_b, 4.5f).ok(), "stage11 set_importance_by_index single");
        check(mgr.buffer_info("imp_b").value->importance == 4.5f && mgr.buffer_info("imp_a").value->importance == 1.0f, "stage11 single index update touches only its buffer");
        check(mgr.set_importance("imp_a", 2.25f).ok(), "stage11 name-based importance");
        const float name_a = mgr.buffer_info("imp_a").value->importance;
        check(mgr.set_importance_by_index(idx_a, 2.25f).ok() && mgr.buffer_info("imp_a").value->importance == name_a, "stage11 set_importance_by_index matches set_importance(name)");
        const uint32_t order[3] = { idx_c, idx_a, idx_b };
        const float values[3] = { 3.75f, 1.25f, 5.5f };
        check(mgr.set_importance_by_index(luisa::span<const uint32_t>{ order, 3u }, luisa::span<const float>{ values, 3u }).ok(), "stage11 bulk set_importance_by_index");
        check(mgr.buffer_info("imp_c").value->importance == 3.75f && mgr.buffer_info("imp_a").value->importance == 1.25f && mgr.buffer_info("imp_b").value->importance == 5.5f, "stage11 bulk index update matches the requested values");
        const char* names[3] = { "imp_a", "imp_b", "imp_c" };
        const float expected[3] = { 1.25f, 5.5f, 3.75f };
        for (uint32_t i = 0u; i < 3u; ++i)
        {
            check(mgr.set_importance(names[i], expected[i]).ok() && mgr.buffer_info(names[i]).value->importance == expected[i], "stage11 index and name importance agree");
        }
        check(mgr.set_importance_by_index(3u, 1.0f).code == StatusCode::invalid_argument && mgr.set_importance_by_index(3u, 1.0f).detail == "buffer_index", "stage11 out-of-range single index fails closed");
        check(mgr.set_importance_by_index(idx_b, std::numeric_limits<float>::quiet_NaN()).code == StatusCode::invalid_argument, "stage11 NaN importance fails closed");
        check(mgr.set_importance_by_index(idx_b, -1.0f).code == StatusCode::invalid_argument, "stage11 negative importance fails closed");
        check(mgr.buffer_info("imp_b").value->importance == 5.5f, "stage11 rejected single updates mutate nothing");
        const uint32_t bad_order[2] = { idx_a, 999u };
        const float bad_values[2] = { 8.0f, 9.0f };
        check(mgr.set_importance_by_index(luisa::span<const uint32_t>{ bad_order, 2u }, luisa::span<const float>{ bad_values, 2u }).code == StatusCode::invalid_argument && mgr.buffer_info("imp_a").value->importance == 1.25f, "stage11 bulk out-of-range index fails closed atomically");
        const uint32_t good_order[2] = { idx_a, idx_b };
        const float nan_values[2] = { 8.0f, std::numeric_limits<float>::quiet_NaN() };
        check(mgr.set_importance_by_index(luisa::span<const uint32_t>{ good_order, 2u }, luisa::span<const float>{ nan_values, 2u }).code == StatusCode::invalid_argument && mgr.buffer_info("imp_a").value->importance == 1.25f, "stage11 bulk NaN importance fails closed atomically");
        const uint32_t one_idx[1] = { idx_a };
        const float two_values[2] = { 1.0f, 2.0f };
        check(mgr.set_importance_by_index(luisa::span<const uint32_t>{ one_idx, 1u }, luisa::span<const float>{ two_values, 2u }).code == StatusCode::invalid_argument && mgr.buffer_info("imp_a").value->importance == 1.25f, "stage11 bulk span size mismatch fails closed atomically");
        check(mgr.set_importance_by_index(luisa::span<const uint32_t>{}, luisa::span<const float>{}).ok(), "stage11 empty bulk update succeeds");
        ReadOnlyBufferManager unscheduled;
        check(unscheduled.set_importance_by_index(0u, 1.0f).code == StatusCode::invalid_argument && unscheduled.set_importance_by_index(luisa::span<const uint32_t>{}, luisa::span<const float>{}).code == StatusCode::invalid_argument, "stage11 unscheduled manager rejects index importance");
        stream.synchronize();
    }

    return summarize("qwen read-only buffer manager", argv[1]);
}
