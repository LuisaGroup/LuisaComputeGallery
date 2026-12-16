#pragma once

// Algorithm references for the LuisaCompute C++ DSL implementation.
//
// Perlin gradient noise: Ken Perlin, "Improving Noise," SIGGRAPH 2002.
// https://doi.org/10.1145/566654.566636
// Uses the quintic fade with seed-hashed unit gradients.
//
// Simplex noise: Ken Perlin, "Noise Hardware," SIGGRAPH 2001 course notes.
// https://userpages.cs.umbc.edu/olano/s2001c24/ch09.html
// See also Stefan Gustavson, "Simplex Noise Demystified" (2005), for the
// skewed lattice and corner attenuation used in the 2D and 3D forms.
// https://itn-web.it.liu.se/~stegu76/TNM084-2019/simplexnoise.pdf
//
// Cellular noise: Steven Worley, "A Cellular Texture Basis Function,"
// SIGGRAPH 1996. https://doi.org/10.1145/237170.237267
// This implementation places one seed-hashed feature point in each cell.
//
// Curl noise: Robert Bridson, Jim Hourihan, and Marcus Nordenstam,
// "Curl-Noise for Procedural Fluid Flow," SIGGRAPH 2007.
// https://www.cs.ubc.ca/~rbridson/docs/bridson-siggraph2007-curlnoise.pdf
// Uses centered differences of a 2D scalar or 3D vector potential.
//
// The lattice hash uses the lowbias32 finalizer from skeeto/hash-prospector.
// https://github.com/skeeto/hash-prospector

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>

namespace luisa_compositing::noise {

namespace lc = luisa::compute;

// Seeded hash of an integer lattice cell, in [0, 1).
// Its finalizer uses lowbias32 (Unlicense), https://github.com/skeeto/hash-prospector.
inline lc::Float lattice_random(lc::Int2 cell, lc::UInt seed) {
    auto bits = lc::cast<uint32_t>(cell.x) * 0x8da6b343u ^
                lc::cast<uint32_t>(cell.y) * 0xd8163841u ^ seed * 0xcb1ab31fu;
    bits = (bits ^ (bits >> 16u)) * 0x7feb352du;
    bits = (bits ^ (bits >> 15u)) * 0x846ca68bu;
    bits = bits ^ (bits >> 16u);
    return lc::cast<float>(bits & 0x00ffffffu) / 16777216.0f;
}

inline lc::Float2 cellular_jitter(lc::Int2 cell, lc::UInt seed) {
    return lc::make_float2(lattice_random(cell, seed), lattice_random(cell, seed + 41u));
}

// Gradient noise after Perlin 2002 (quintic fade, unit gradients from the hash),
// mapped from ±1/√2 to [0, 1].
inline lc::Float perlin(lc::Float2 point, lc::UInt seed) {
    const auto floor_point = lc::floor(point);
    const auto cell = lc::make_int2(floor_point);
    const auto t = point - floor_point;
    const auto corner = [&](int ox, int oy) {
        const auto angle = lattice_random(cell + lc::make_int2(ox, oy), seed) * 6.28318530718f;
        return lc::cos(angle) * (t.x - static_cast<float>(ox)) + lc::sin(angle) * (t.y - static_cast<float>(oy));
    };
    const auto fade = t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    const auto lower = lc::lerp(corner(0, 0), corner(1, 0), fade.x);
    const auto upper = lc::lerp(corner(0, 1), corner(1, 1), fade.x);
    return 0.5f + lc::lerp(lower, upper, fade.y) * 0.70710678f;
}

namespace detail {

inline lc::Float lattice_random(lc::Int3 cell, lc::UInt seed) {
    return noise::lattice_random(cell.xy(), seed + lc::cast<uint32_t>(cell.z) * 0x9e3779b9u);
}

inline lc::Float3 gradient(lc::Int3 cell, lc::UInt seed) {
    const auto z = 2.0f * lattice_random(cell, seed) - 1.0f;
    const auto angle = lattice_random(cell, seed + 0x68bc21ebu) * 6.28318530718f;
    const auto radius = lc::sqrt(lc::max(0.0f, 1.0f - z * z));
    return lc::make_float3(radius * lc::cos(angle), radius * lc::sin(angle), z);
}

template<typename Sample>
lc::Float interpolate(lc::Float3 point, Sample sample) {
    const auto base = lc::floor(point);
    const auto cell = lc::make_int3(base);
    const auto t = point - base;
    const auto fade = t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
    const auto corner = [&](int x, int y, int z) {
        const auto offset = lc::make_int3(x, y, z);
        return sample(cell + offset, t - lc::make_float3(offset));
    };
    const auto plane = [&](int z) {
        return lc::lerp(lc::lerp(corner(0, 0, z), corner(1, 0, z), fade.x),
                        lc::lerp(corner(0, 1, z), corner(1, 1, z), fade.x), fade.y);
    };
    return lc::lerp(plane(0), plane(1), fade.z);
}

} // namespace detail

// Unit gradients on the sphere, quintic interpolation, remapped to [0, 1].
inline lc::Float perlin(lc::Float3 point, lc::UInt seed) {
    const auto signed_value = detail::interpolate(point, [&](lc::Int3 cell, lc::Float3 delta) {
        return lc::dot(detail::gradient(cell, seed), delta);
    });
    return lc::saturate(0.5f + signed_value * 0.57735027f);
}

// Exact Euclidean F1 in cell units. The point in the query cell is less than
// two units away, so cells outside the 5x5 or 5x5x5 window cannot win.
inline lc::Float worley_f1(lc::Float2 point, lc::UInt seed) {
    const auto base = lc::floor(point);
    const auto cell = lc::make_int2(base);
    const auto t = point - base;
    lc::Float nearest = 2.0f;
    $for(y, -2, 3) {
        $for(x, -2, 3) {
            const auto offset = lc::make_int2(x, y);
            const auto neighbor = cell + offset;
            const auto jitter = cellular_jitter(neighbor, seed);
            const auto delta = lc::make_float2(offset) + jitter - t;
            nearest = lc::min(nearest, lc::dot(delta, delta));
        };
    };
    return lc::sqrt(nearest);
}

inline lc::Float worley_f1(lc::Float3 point, lc::UInt seed) {
    const auto base = lc::floor(point);
    const auto cell = lc::make_int3(base);
    const auto t = point - base;
    lc::Float nearest = 3.0f;
    $for(z, -2, 3) {
        $for(y, -2, 3) {
            $for(x, -2, 3) {
                const auto offset = lc::make_int3(x, y, z);
                const auto neighbor = cell + offset;
                const auto jitter = lc::make_float3(
                    detail::lattice_random(neighbor, seed),
                    detail::lattice_random(neighbor, seed + 0x68bc21ebu),
                    detail::lattice_random(neighbor, seed + 0x02e5be93u));
                const auto delta = lc::make_float3(offset) + jitter - t;
                nearest = lc::min(nearest, lc::dot(delta, delta));
            };
        };
    };
    return lc::sqrt(nearest);
}

namespace detail {

inline lc::Float2 gradient(lc::Int2 cell, lc::UInt seed) {
    const auto angle = noise::lattice_random(cell, seed) * 6.28318530718f;
    return lc::make_float2(lc::cos(angle), lc::sin(angle));
}

template<typename IntVec, typename FloatVec>
lc::Float simplex_corner(IntVec cell, FloatVec delta, lc::UInt seed) {
    const auto support = lc::max(0.0f, 0.5f - lc::dot(delta, delta));
    const auto squared = support * support;
    return squared * squared * lc::dot(gradient(cell, seed), delta);
}

} // namespace detail

inline lc::Float simplex(lc::Float2 point, lc::UInt seed) {
    constexpr float skew = 0.36602540378f;
    constexpr float unskew = 0.21132486541f;
    const auto base = lc::floor(point + (point.x + point.y) * skew);
    const auto cell = lc::make_int2(base);
    const auto delta = point - base + (base.x + base.y) * unskew;
    const auto middle = lc::select(lc::make_int2(0, 1), lc::make_int2(1, 0), delta.x >= delta.y);
    return 70.0f * (detail::simplex_corner(cell, delta, seed) +
                    detail::simplex_corner(cell + middle, delta - lc::make_float2(middle) + unskew, seed) +
                    detail::simplex_corner(cell + 1, delta - 1.0f + 2.0f * unskew, seed));
}

inline lc::Float simplex(lc::Float3 point, lc::UInt seed) {
    constexpr float skew = 1.0f / 3.0f;
    constexpr float unskew = 1.0f / 6.0f;
    const auto base = lc::floor(point + (point.x + point.y + point.z) * skew);
    const auto cell = lc::make_int3(base);
    const auto delta = point - base + (base.x + base.y + base.z) * unskew;
    const auto xy = lc::select(0, 1, delta.x >= delta.y);
    const auto xz = lc::select(0, 1, delta.x >= delta.z);
    const auto yz = lc::select(0, 1, delta.y >= delta.z);
    const auto rank = lc::make_int3(xy + xz, 1 - xy + yz, 2 - xz - yz);
    const auto first = lc::select(lc::make_int3(0), lc::make_int3(1), rank == 2);
    const auto second = lc::select(lc::make_int3(0), lc::make_int3(1), rank >= 1);
    return 64.0f * (detail::simplex_corner(cell, delta, seed) +
                    detail::simplex_corner(cell + first, delta - lc::make_float3(first) + unskew, seed) +
                    detail::simplex_corner(cell + second, delta - lc::make_float3(second) + 2.0f * unskew, seed) +
                    detail::simplex_corner(cell + 1, delta - 1.0f + 3.0f * unskew, seed));
}

// The potential callable emits DSL expressions. Step must be positive.
template<typename Potential>
lc::Float2 curl(lc::Float2 point, lc::Float step, Potential potential) {
    const auto dx = lc::make_float2(step, 0.0f);
    const auto dy = lc::make_float2(0.0f, step);
    return lc::make_float2(potential(point + dy) - potential(point - dy),
                           potential(point - dx) - potential(point + dx)) * (0.5f / step);
}

template<typename Potential>
lc::Float3 curl(lc::Float3 point, lc::Float step, Potential potential) {
    const auto dx = lc::make_float3(step, 0.0f, 0.0f);
    const auto dy = lc::make_float3(0.0f, step, 0.0f);
    const auto dz = lc::make_float3(0.0f, 0.0f, step);
    const lc::Float3 px1 = potential(point + dx), px0 = potential(point - dx);
    const lc::Float3 py1 = potential(point + dy), py0 = potential(point - dy);
    const lc::Float3 pz1 = potential(point + dz), pz0 = potential(point - dz);
    return lc::make_float3(py1.z - py0.z - (pz1.y - pz0.y),
                           pz1.x - pz0.x - (px1.z - px0.z),
                           px1.y - px0.y - (py1.x - py0.x)) * (0.5f / step);
}

} // namespace luisa_compositing::noise
