#pragma once
// OCR engine -- recoverable status/result contract.
//
// The contract itself is shared with the transformer engines and lives in
// src/inference/common/status.h (namespace luisa::inference).  This header keeps
// the historical ocr/status.h path and the luisa::ocr spellings alive so the OCR
// engine and its 60+ test targets need no change; new code should include
// "inference/common/status.h" directly.
#include "inference/common/status.h"

namespace luisa::ocr {

using ::luisa::inference::Diagnostic;
using ::luisa::inference::DiagnosticSeverity;
using ::luisa::inference::Result;
using ::luisa::inference::Status;
using ::luisa::inference::StatusCode;
using ::luisa::inference::diagnostic_severity_name;
using ::luisa::inference::status_code_name;

}// namespace luisa::ocr
