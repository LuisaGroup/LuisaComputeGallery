// Eulerian Grid Methods example -- host-side validation helpers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include <luisa/core/logging.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

namespace eulerian::validation {

[[nodiscard]] inline bool finite(float v) noexcept {
    return std::isfinite(v);
}

[[nodiscard]] inline uint64_t fnv1a(const void *data, size_t bytes) noexcept {
    auto *p = static_cast<const uint8_t *>(data);
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0u; i < bytes; ++i) {
        hash ^= static_cast<uint64_t>(p[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

template<typename T>
[[nodiscard]] inline uint64_t hash_vector(const luisa::vector<T> &values) noexcept {
    return fnv1a(values.data(), values.size() * sizeof(T));
}

[[nodiscard]] inline uint64_t hash_bytes(const void *data, size_t bytes) noexcept {
    return fnv1a(data, bytes);
}

struct ImageStats {
    double mean_luminance{0.0};
    double coverage{0.0};
    uint8_t max_channel{0u};
    uint8_t min_channel{255u};
    bool ok{true};
};

/// Statistics of an RGBA8 image. `coverage` is the fraction of pixels whose
/// largest RGB channel exceeds `foreground_threshold`.
[[nodiscard]] inline ImageStats image_stats(const uint8_t *rgba, uint32_t width, uint32_t height,
                                            uint8_t foreground_threshold = 20u) noexcept {
    ImageStats stats;
    if (rgba == nullptr || width == 0u || height == 0u) {
        stats.ok = false;
        return stats;
    }
    auto count = static_cast<size_t>(width) * static_cast<size_t>(height);
    double luminance_sum = 0.0;
    size_t foreground = 0u;
    for (size_t i = 0u; i < count; ++i) {
        auto r = rgba[i * 4u + 0u];
        auto g = rgba[i * 4u + 1u];
        auto b = rgba[i * 4u + 2u];
        auto peak = std::max({r, g, b});
        auto low = std::min({r, g, b});
        stats.max_channel = std::max(stats.max_channel, peak);
        stats.min_channel = std::min(stats.min_channel, low);
        luminance_sum += 0.2126 * static_cast<double>(r) +
                         0.7152 * static_cast<double>(g) +
                         0.0722 * static_cast<double>(b);
        foreground += peak > foreground_threshold;
    }
    stats.mean_luminance = luminance_sum / static_cast<double>(count) / 255.0;
    stats.coverage = static_cast<double>(foreground) / static_cast<double>(count);
    stats.ok = std::isfinite(stats.mean_luminance) && std::isfinite(stats.coverage);
    return stats;
}

/// Number of pixels whose largest RGB channel difference exceeds `threshold`.
[[nodiscard]] inline size_t count_changed_pixels(const uint8_t *a, const uint8_t *b,
                                                 uint32_t width, uint32_t height,
                                                 int threshold = 1) noexcept {
    if (a == nullptr || b == nullptr || width == 0u || height == 0u) { return 0u; }
    auto count = static_cast<size_t>(width) * static_cast<size_t>(height);
    size_t changed = 0u;
    for (size_t i = 0u; i < count; ++i) {
        auto offset = i * 4u;
        int d = 0;
        for (auto c = 0u; c < 3u; ++c) {
            d = std::max(d, std::abs(static_cast<int>(a[offset + c]) -
                                     static_cast<int>(b[offset + c])));
        }
        changed += d > threshold;
    }
    return changed;
}

/// Small helper accumulating pass/fail state for a validation run.
struct Report {
    bool ok{true};
    uint32_t failures{0u};

    void require(bool condition, const char *message) {
        if (condition) { return; }
        ok = false;
        ++failures;
        LUISA_WARNING("validation failed: {}", message);
    }
};

}// namespace eulerian::validation
