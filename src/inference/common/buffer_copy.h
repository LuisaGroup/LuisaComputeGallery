#pragma once
// Shared size-carrying device buffer copy helpers for lc-inference-common.
//
// Under LUISA_ENABLE_SAFE_MODE, the bare-pointer Buffer::copy_from(void *) and
// copy_to(void *) overloads are compiled out because raw pointers cannot carry
// an element count. These span-based helpers derive the element count from the
// destination/source buffer or view so every inference engine uses the same
// safe-mode-clean spelling.

#include <luisa/core/stl/memory.h>
#include <luisa/runtime/buffer.h>

namespace luisa::inference {

// Uploads `source` into `destination`; covers `destination.size()` elements.
template<typename Destination, typename T>
[[nodiscard]] auto copy_to_device(Destination &destination, const T *source) noexcept {
    return destination.copy_from(luisa::span<const T>{source, destination.size()});
}

// Downloads `source` into `destination`; covers `source.size()` elements.
template<typename Source, typename T>
[[nodiscard]] auto copy_from_device(Source &source, T *destination) noexcept {
    return source.copy_to(luisa::span<T>{destination, source.size()});
}

}// namespace luisa::inference
