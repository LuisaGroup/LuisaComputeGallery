# GENERATED FILE - do not edit.
# Source of truth: scripts/gallery_targets.json
# Regenerate with: python scripts/gen_build.py

# Qwen3.5-4B text-only engine. Reuses the OCR tokenizer/detokenizer/status sources (compiled here, not linked from lc-example-ocr, to keep the dependency surface small); needs lc-tile for the Tile executor and lc-yyjson for the GGUF->tokenizer.json construction. QwenTokenizer is allocated/freed through Luisa's allocator with a custom deleter (luisa::delete_with_allocator), so it does not depend on EASTL's default_delete allocator configuration propagating through the static-lib dep chain. Includes: $GROUP for qwen/*.h, $SRC/ocr for ocr/*.h, yyjson headers.
gallery_target(lc-example-qwen
    KIND static
    SOURCES "qwen/*.cpp" "../ocr/ocr/tokenizer.cpp" "../ocr/ocr/detokenizer.cpp" "../ocr/ocr/status.cpp"
    DEPS lc-tile lc-yyjson
    INCLUDES "$GROUP" "$SRC" "$SRC/ocr" "$LC/src/ext/yyjson/src"
    NO_HEADLESS_TEST
)
gallery_target(example_qwen
    SOURCES "example_qwen.cpp"
    DEPS lc-example-qwen
    INCLUDES "$GROUP" "$SRC" "$SRC/ocr"
    HEADLESS
    HEADLESS_ARGS --list-versions
)
gallery_target(lc-example-qwen-train
    KIND static
    CXX_STANDARD cxx23
    SOURCES "train/*.cpp" "train/kernels/*.cpp" "train/reference/*.cpp"
    DEPS lc-example-qwen lc-yyjson
    INCLUDES "$GROUP" "$SRC" "$SRC/ocr" "$LC/src/ext/yyjson/src"
    COND_DEFINES "qwen_train_profile:QWEN_TRAIN_ENABLE_PROFILE=1"
    REQUIRES qwen_train
    NO_HEADLESS_TEST
)
gallery_target(example_qwen_train
    CXX_STANDARD cxx23
    SOURCES "example_qwen_train.cpp"
    DEPS lc-example-qwen-train lc-example-qwen lc-yyjson
    INCLUDES "$GROUP" "$SRC" "$SRC/ocr" "$LC/src/ext/yyjson/src"
    COND_DEFINES "qwen_train_profile:QWEN_TRAIN_ENABLE_PROFILE=1"
    REQUIRES qwen_train
    HEADLESS
    HEADLESS_ARGS --help
)
# Qwen4-35B-A3B hybrid MoE+GDN+QSA+PLE+MTP inference library with ReadOnlyBufferManager MoE-only offloading, dual-mode Host-Fiber/Device-Shader N-gram PLE, portable Luisa DSL (DX/VK/CUDA) + CUDA NVRTC kernels, toggleable MTP speculative decoding, deterministic mock mode, and compile-time QWEN4_ENABLE_BENCHMARK instrumentation.
gallery_target(lc-example-qwen4
    KIND static
    CXX_STANDARD cxx23
    SOURCES "qwen4/*.cpp"
    DEPS lc-example-qwen lc-yyjson
    INCLUDES "$GROUP" "$SRC" "$SRC/ocr" "$LC/src/ext/yyjson/src"
    COND_DEFINES "qwen4_benchmark:QWEN4_ENABLE_BENCHMARK=1"
    NO_HEADLESS_TEST
)
gallery_target(example_qwen4
    CXX_STANDARD cxx23
    SOURCES "example_qwen4.cpp"
    DEPS lc-example-qwen4 lc-example-qwen lc-yyjson
    INCLUDES "$GROUP" "$SRC" "$SRC/ocr" "$LC/src/ext/yyjson/src"
    COND_DEFINES "qwen4_benchmark:QWEN4_ENABLE_BENCHMARK=1"
    HEADLESS
    HEADLESS_ARGS --list-modes
)
