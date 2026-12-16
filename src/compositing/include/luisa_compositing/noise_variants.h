#pragma once

// The basis references are listed in noise.h. For octave-based turbulence,
// see Ken Perlin, "An Image Synthesizer," SIGGRAPH 1985.
// https://doi.org/10.1145/325165.325247
//
// This example normalizes the octave weights and supplies its own squared
// ridge and seeded coordinate warp. Value noise interpolates hashed lattice
// values. The cellular variants reuse Worley feature points with Euclidean,
// Manhattan, or Chebyshev distance and expose F1 and F2.

#include <luisa_compositing/noise.h>
#include <type_traits>

namespace luisa_compositing::noise {

enum class Basis { perlin, simplex, value };
enum class Metric { euclidean, manhattan, chebyshev };
enum class Fractal { fbm, turbulence, ridged };

inline lc::Float value(lc::Float2 p, lc::UInt seed) {
    const auto base = lc::floor(p);
    const auto cell = lc::make_int2(base);
    const auto t = p - base;
    const auto w = t * t * (3.0f - 2.0f * t);
    const auto a = lc::lerp(lattice_random(cell, seed), lattice_random(cell + lc::make_int2(1, 0), seed), w.x);
    const auto b = lc::lerp(lattice_random(cell + lc::make_int2(0, 1), seed), lattice_random(cell + 1, seed), w.x);
    return lc::lerp(a, b, w.y);
}

inline lc::Float value(lc::Float3 p, lc::UInt seed) {
    return detail::interpolate(p, [&](lc::Int3 cell, lc::Float3) {
        return detail::lattice_random(cell, seed);
    });
}

namespace detail {

template<Basis basis, typename Point>
lc::Float signed_sample(Point p, lc::UInt seed) {
    if constexpr (basis == Basis::perlin) { return 2.0f * perlin(p, seed) - 1.0f; }
    if constexpr (basis == Basis::simplex) { return simplex(p, seed); }
    return 2.0f * value(p, seed) - 1.0f;
}

template<Metric metric, typename Point>
lc::Float distance_key(Point delta) {
    if constexpr (metric == Metric::euclidean) { return lc::dot(delta, delta); }
    const auto a = lc::abs(delta);
    if constexpr (metric == Metric::manhattan) {
        if constexpr (std::is_same_v<Point, lc::Float2>) { return a.x + a.y; }
        else { return a.x + a.y + a.z; }
    }
    if constexpr (std::is_same_v<Point, lc::Float2>) { return lc::max(a.x, a.y); }
    else { return lc::max(lc::max(a.x, a.y), a.z); }
}

inline void retain_two(lc::Float candidate, lc::Float &f1, lc::Float &f2) {
    f2 = lc::min(f2, lc::max(f1, candidate));
    f1 = lc::min(f1, candidate);
}

template<Metric metric>
lc::Float2 finish_pair(lc::Float f1, lc::Float f2) {
    const auto pair = lc::make_float2(f1, f2);
    if constexpr (metric == Metric::euclidean) { return lc::sqrt(pair); }
    return pair;
}

} // namespace detail

// Returns (F1, F2) in cell units. Use y - x for the edge pattern.
// The query cell and its neighbor across the nearest face guarantee two
// candidates at L1 distance < dimension + 0.5, even with full-cell jitter.
template<Metric metric = Metric::euclidean>
lc::Float2 worley(lc::Float2 p, lc::UInt seed, lc::Float jitter = 1.0f) {
    constexpr int radius = metric == Metric::manhattan ? 3 : 2;
    const auto base = lc::floor(p);
    const auto cell = lc::make_int2(base);
    const auto t = p - base;
    lc::Float f1 = 100.0f, f2 = 100.0f;
    $for(y, -radius, radius + 1) {
        $for(x, -radius, radius + 1) {
            const auto o = lc::make_int2(x, y);
            const auto site = lc::lerp(lc::make_float2(0.5f), cellular_jitter(cell + o, seed), jitter);
            const auto delta = lc::make_float2(o) + site - t;
            detail::retain_two(detail::distance_key<metric>(delta), f1, f2);
        };
    };
    return detail::finish_pair<metric>(f1, f2);
}

template<Metric metric = Metric::euclidean>
lc::Float2 worley(lc::Float3 p, lc::UInt seed) {
    constexpr int radius = metric == Metric::manhattan ? 4 : metric == Metric::euclidean ? 3 : 2;
    const auto base = lc::floor(p);
    const auto cell = lc::make_int3(base);
    const auto t = p - base;
    lc::Float f1 = 100.0f, f2 = 100.0f;
    $for(z, -radius, radius + 1) {
        $for(y, -radius, radius + 1) {
            $for(x, -radius, radius + 1) {
                const auto o = lc::make_int3(x, y, z);
                const auto neighbor = cell + o;
                const auto jitter = lc::make_float3(
                    detail::lattice_random(neighbor, seed),
                    detail::lattice_random(neighbor, seed + 0x68bc21ebu),
                    detail::lattice_random(neighbor, seed + 0x02e5be93u));
                const auto delta = lc::make_float3(o) + jitter - t;
                detail::retain_two(detail::distance_key<metric>(delta), f1, f2);
            };
        };
    };
    return detail::finish_pair<metric>(f1, f2);
}

// Positive lacunarity and gain in [0, 1]. A non-positive octave count yields zero.
template<Basis basis, Fractal mode, typename Point>
lc::Float fractal(Point p, lc::UInt seed, lc::Int octaves, lc::Float lacunarity, lc::Float gain) {
    lc::Float sum = 0.0f, weight = 1.0f, total = 0.0f;
    $for(i, octaves) {
        lc::Float n = detail::signed_sample<basis>(p, seed + lc::cast<uint32_t>(i) * 97u);
        if constexpr (mode == Fractal::turbulence) { n = lc::abs(n); }
        if constexpr (mode == Fractal::ridged) {
            const auto ridge = 1.0f - lc::saturate(lc::abs(n));
            n = ridge * ridge;
        }
        sum += weight * n;
        total += weight;
        weight *= gain;
        p *= lacunarity;
    };
    return sum / lc::max(total, 1.0f);
}

namespace detail {

template<Basis basis>
lc::Float2 vector_noise(lc::Float2 p, lc::UInt seed) {
    return lc::make_float2(signed_sample<basis>(p, seed), signed_sample<basis>(p, seed + 911u));
}

template<Basis basis>
lc::Float3 vector_noise(lc::Float3 p, lc::UInt seed) {
    return lc::make_float3(signed_sample<basis>(p, seed), signed_sample<basis>(p, seed + 911u),
                           signed_sample<basis>(p, seed + 1823u));
}

} // namespace detail

template<Basis basis>
lc::Float2 curl_noise(lc::Float2 p, lc::UInt seed, lc::Float step) {
    return curl(p, step, [&](lc::Float2 q) { return detail::signed_sample<basis>(q, seed); });
}

template<Basis basis>
lc::Float3 curl_noise(lc::Float3 p, lc::UInt seed, lc::Float step) {
    return curl(p, step, [&](lc::Float3 q) { return detail::vector_noise<basis>(q, seed); });
}

template<Basis basis, typename Point>
lc::Float domain_warp(Point p, lc::UInt seed, lc::Float amplitude) {
    return detail::signed_sample<basis>(p + amplitude * detail::vector_noise<basis>(p, seed + 2137u), seed);
}

} // namespace luisa_compositing::noise
