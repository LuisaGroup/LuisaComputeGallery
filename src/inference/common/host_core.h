#pragma once
// src/inference/common -- umbrella for the pure-host core of the inference
// stack: the recoverable error contract (status.h), checked 64-bit arithmetic
// (checked_math.h) and the numeric codecs / packed weight storage ABI
// (dtypes.h).
//
// Host-only: including this header never pulls in luisa/runtime or luisa/dsl,
// so it can be used from unit tests that run without a device.
//
// Include the individual headers instead when only one of them is needed; the
// Qwen3.5/Qwen4 sources use this umbrella because they were written against a
// single "common.h".
#include "inference/common/status.h"
#include "inference/common/checked_math.h"
#include "inference/common/dtypes.h"

#include "inference/common/compat.h"
