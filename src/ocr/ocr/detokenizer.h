#pragma once
// OCR engine -- incremental UTF-8-safe detokenizer.
//
// The implementation is shared with the transformer engines and lives in
// src/inference/common/detokenizer.h (namespace luisa::inference).  This header
// keeps the historical ocr/detokenizer.h path and the luisa::ocr spellings
// alive; new code should include "inference/common/detokenizer.h".
#include "ocr/status.h"// the shared Status/Result contract, re-exported into luisa::ocr
#include "inference/common/detokenizer.h"

namespace luisa::ocr {

using ::luisa::inference::DetokenizerOptions;
using ::luisa::inference::IncrementalDetokenizer;

}// namespace luisa::ocr
