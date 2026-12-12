// src/inference/common -- checked 64-bit host arithmetic.
#include "inference/common/checked_math.h"

namespace luisa::inference {

[[nodiscard]] bool checked_element_count(luisa::span<const uint64_t> dims, uint64_t &out) noexcept {
    uint64_t count = 1;
    for (auto d : dims) {
        if (!checked_mul(count, d, count)) { return false; }
    }
    out = count;
    return true;
}

}// namespace luisa::inference
