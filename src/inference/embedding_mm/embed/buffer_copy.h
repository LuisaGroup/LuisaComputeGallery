#pragma once
// Forwarding header: copy_to_device / copy_from_device live in lc-inference-common.

#include "inference/common/buffer_copy.h"

namespace luisa::embed_mm {

using luisa::inference::copy_from_device;
using luisa::inference::copy_to_device;

}// namespace luisa::embed_mm
