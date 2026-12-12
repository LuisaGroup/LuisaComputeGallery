#pragma once
// OCR engine -- HF tokenizer.json loader.
//
// The implementation is shared with the transformer engines and lives in
// src/inference/common/tokenizer_core.h (namespace luisa::inference).  This
// header keeps the historical ocr/tokenizer.h path and the luisa::ocr spellings
// alive; new code should include "inference/common/tokenizer_core.h".
#include "ocr/status.h"// the shared Status/Result contract, re-exported into luisa::ocr
#include "inference/common/tokenizer_core.h"

namespace luisa::ocr {

using ::luisa::inference::AddedToken;
using ::luisa::inference::ocr_is_valid_utf8;
using ::luisa::inference::ocr_utf8_complete_prefix;
using ::luisa::inference::ocr_utf8_sequence_length;
using ::luisa::inference::Tokenizer;
using ::luisa::inference::TokenizerConfig;
using ::luisa::inference::TokenizerDeleter;
using ::luisa::inference::TokenizerModelKind;
using ::luisa::inference::tokenizer_model_kind_name;

}// namespace luisa::ocr
