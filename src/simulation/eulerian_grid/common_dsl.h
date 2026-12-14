// Eulerian Grid Methods example -- shared device-side helpers.
//
// Every helper is an inline factory returning a luisa::compute::Callable so the
// scene .cpp files can capture it into their kernels. All helpers are pure and
// deterministic (no tables, no state).
#pragma once

#include <luisa/dsl/sugar.h>

namespace eulerian {

using namespace luisa;
using namespace luisa::compute;

/// 2D -> [0, 1) integer hash (pcg-style avalanche).
[[nodiscard]] inline auto make_hash01() noexcept {
    return Callable{[](UInt x, UInt y) noexcept {
        UInt h = x * 1664525u + y * 1013904223u;
        h = h ^ (h >> 16u);
        h = h * 2246822519u;
        h = h ^ (h >> 13u);
        h = h * 3266489917u;
        h = h ^ (h >> 16u);
        return cast<float>(h & 0x00ffffffu) * (1.0f / 16777216.0f);
    }};
}

/// 3D -> [0, 1) integer hash.
[[nodiscard]] inline auto make_hash01_3d() noexcept {
    return Callable{[](UInt x, UInt y, UInt z) noexcept {
        UInt h = x * 1664525u + y * 1013904223u + z * 374761393u;
        h = h ^ (h >> 16u);
        h = h * 2246822519u;
        h = h ^ (h >> 13u);
        h = h * 3266489917u;
        h = h ^ (h >> 16u);
        return cast<float>(h & 0x00ffffffu) * (1.0f / 16777216.0f);
    }};
}

/// 3D value noise (trilinear smoothstep interpolation), returns ~[0, 1].
[[nodiscard]] inline auto make_value_noise_3d() noexcept {
    auto hash = make_hash01_3d();
    return Callable{[hash](Float3 p, UInt seed) noexcept {
        Float3 ip = floor(p);
        Float3 f = p - ip;
        f = f * f * (3.0f - 2.0f * f);
        UInt ix = cast<uint>(ip.x) + 37u * seed;
        UInt iy = cast<uint>(ip.y) + 57u * seed;
        UInt iz = cast<uint>(ip.z) + 79u * seed;
        auto at = [&](UInt dx, UInt dy, UInt dz) noexcept {
            return hash(ix + dx, iy + dy, iz + dz);
        };
        Float c000 = at(0u, 0u, 0u);
        Float c100 = at(1u, 0u, 0u);
        Float c010 = at(0u, 1u, 0u);
        Float c110 = at(1u, 1u, 0u);
        Float c001 = at(0u, 0u, 1u);
        Float c101 = at(1u, 0u, 1u);
        Float c011 = at(0u, 1u, 1u);
        Float c111 = at(1u, 1u, 1u);
        Float x00 = lerp(c000, c100, f.x);
        Float x10 = lerp(c010, c110, f.x);
        Float x01 = lerp(c001, c101, f.x);
        Float x11 = lerp(c011, c111, f.x);
        return lerp(lerp(x00, x10, f.y), lerp(x01, x11, f.y), f.z);
    }};
}

/// Two-octave 3D fBm built on value noise, returns ~[0, 1].
[[nodiscard]] inline auto make_fbm3() noexcept {
    auto noise = make_value_noise_3d();
    return Callable{[noise](Float3 p, UInt seed) noexcept {
        Float a = noise(p, seed);
        Float b = noise(p * 2.03f + make_float3(11.7f, 5.3f, 8.1f), seed + 17u);
        return 0.65f * a + 0.35f * b;
    }};
}

/// Black -> red -> orange -> yellow -> white ramp for fire emission.
[[nodiscard]] inline auto make_fire_ramp() noexcept {
    return Callable{[](Float t) noexcept {
        Float x = saturate(t);
        auto c0 = make_float3(0.0f, 0.0f, 0.0f);
        auto c1 = make_float3(0.80f, 0.06f, 0.00f);
        auto c2 = make_float3(1.00f, 0.42f, 0.04f);
        auto c3 = make_float3(1.00f, 0.86f, 0.40f);
        auto c4 = make_float3(1.00f, 1.00f, 1.00f);
        auto a = smoothstep(0.0f, 0.22f, x);
        auto b = smoothstep(0.22f, 0.50f, x);
        auto c = smoothstep(0.50f, 0.80f, x);
        auto d = smoothstep(0.80f, 1.00f, x);
        return lerp(lerp(lerp(lerp(c0, c1, a), c2, b), c3, c), c4, d);
    }};
}

/// Dark ink -> blue -> cyan -> white ramp.
[[nodiscard]] inline auto make_ink_ramp() noexcept {
    return Callable{[](Float t) noexcept {
        Float x = saturate(t);
        auto c0 = make_float3(0.012f, 0.016f, 0.032f);
        auto c1 = make_float3(0.050f, 0.180f, 0.520f);
        auto c2 = make_float3(0.180f, 0.640f, 0.900f);
        auto c3 = make_float3(0.920f, 0.980f, 1.000f);
        auto a = smoothstep(0.0f, 0.30f, x);
        auto b = smoothstep(0.30f, 0.68f, x);
        auto c = smoothstep(0.68f, 1.00f, x);
        return lerp(lerp(lerp(c0, c1, a), c2, b), c3, c);
    }};
}

/// Dark -> deep red -> orange -> pale yellow ramp.
[[nodiscard]] inline auto make_ember_ramp() noexcept {
    return Callable{[](Float t) noexcept {
        Float x = saturate(t);
        auto c0 = make_float3(0.015f, 0.008f, 0.012f);
        auto c1 = make_float3(0.360f, 0.040f, 0.080f);
        auto c2 = make_float3(0.920f, 0.280f, 0.060f);
        auto c3 = make_float3(1.000f, 0.820f, 0.480f);
        auto a = smoothstep(0.0f, 0.34f, x);
        auto b = smoothstep(0.34f, 0.72f, x);
        auto c = smoothstep(0.72f, 1.00f, x);
        return lerp(lerp(lerp(c0, c1, a), c2, b), c3, c);
    }};
}

/// Diverging blue -> dark neutral -> orange ramp, t in [0, 1].
[[nodiscard]] inline auto make_diverging_ramp() noexcept {
    return Callable{[](Float t) noexcept {
        Float x = saturate(t);
        Float neg = saturate((0.5f - x) * 2.0f);
        Float pos = saturate((x - 0.5f) * 2.0f);
        auto base = make_float3(0.020f, 0.024f, 0.036f);
        return base + neg * make_float3(0.10f, 0.36f, 0.92f) +
               pos * make_float3(0.96f, 0.34f, 0.08f);
    }};
}

/// Cellular automata material palette: 0 empty, 1 wall, 2 sand, 3 water,
/// 4 plant, 5 fire, 6 smoke, 7 steam.
[[nodiscard]] inline auto make_material_color() noexcept {
    return Callable{[](UInt material, Float life) noexcept {
        Float3 col = def(make_float3(0.020f, 0.024f, 0.034f));
        $if (material == 1u) {
            col = make_float3(0.17f, 0.18f, 0.21f);
        }
        $elif (material == 2u) {
            col = make_float3(0.80f, 0.67f, 0.40f);
        }
        $elif (material == 3u) {
            col = make_float3(0.12f, 0.40f, 0.86f);
        }
        $elif (material == 4u) {
            col = make_float3(0.14f, 0.60f, 0.24f);
        }
        $elif (material == 5u) {
            col = lerp(make_float3(0.78f, 0.12f, 0.02f),
                       make_float3(1.00f, 0.86f, 0.28f),
                       saturate(life / 24.0f));
        }
        $elif (material == 6u) {
            col = make_float3(0.36f, 0.37f, 0.41f) * (0.45f + 0.55f * saturate(life / 60.0f));
        }
        $elif (material == 7u) {
            col = make_float3(0.66f, 0.73f, 0.82f) * (0.55f + 0.45f * saturate(life / 60.0f));
        };
        return col;
    }};
}

}// namespace eulerian
