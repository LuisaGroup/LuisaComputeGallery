#pragma once
// Transitional namespace re-export for the migrated engines.
//
// src/inference/common (and src/inference/common/kernels) is the home of every
// abstraction the transformer engines share, and it lives in namespace
// luisa::inference.  The Qwen3.5 and Qwen4 engines were written against
// namespace luisa::qwen (Qwen4 additionally owns luisa::qwen4), and rewriting
// every qualified name would touch thousands of lines for no semantic gain, so
// the common headers re-export their symbols into luisa::qwen:
//
//     luisa::inference::GgufReader      -> luisa::inference::GgufReader
//     luisa::inference::dsl::QwenAct    -> luisa::inference::dsl::QwenAct
//
// A using-directive inside luisa::qwen keeps unqualified lookup unchanged
// (names declared in luisa::qwen still hide the imported ones) while qualified
// lookup (luisa::qwen::X) falls through to luisa::inference::X.  New code
// should spell luisa::inference directly.
namespace luisa::inference {}

namespace luisa::qwen {
using namespace ::luisa::inference;
}
