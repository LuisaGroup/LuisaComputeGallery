#pragma once
// src/inference/common -- checked 64-bit host arithmetic.
// Host-only: no DSL/runtime device includes in this header.
//
// Every size/offset computation in the inference stack (GGUF parsing, weight
// packing, KV cache geometry, transfer alignment) goes through these helpers:
// an overflow is always a recoverable failure, never UB. On failure the output
// parameter is left untouched.
#include <cstdint>
#include <luisa/core/stl/memory.h>

namespace luisa::inference {

// a + b, false on overflow.
[[nodiscard]] inline bool checked_add(uint64_t a, uint64_t b, uint64_t &out) noexcept {
    if (b > UINT64_MAX - a) { return false; }
    out = a + b;
    return true;
}

// a * b, false on overflow.
[[nodiscard]] inline bool checked_mul(uint64_t a, uint64_t b, uint64_t &out) noexcept {
    if (a != 0 && b > UINT64_MAX / a) { return false; }
    out = a * b;
    return true;
}

// Align `value` up to `alignment` (power of two); fails on overflow or a
// non-power-of-two alignment.
[[nodiscard]] inline bool checked_align_up(uint64_t value, uint64_t alignment, uint64_t &out) noexcept {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) { return false; }
    const auto mask = alignment - 1;
    if (value > UINT64_MAX - mask) { return false; }
    out = (value + mask) & ~mask;
    return true;
}

// Product of all dimensions (checked). An empty shape yields 1 (scalar).
[[nodiscard]] bool checked_element_count(luisa::span<const uint64_t> dims, uint64_t &out) noexcept;

}// namespace luisa::inference

#include "inference/common/compat.h"
