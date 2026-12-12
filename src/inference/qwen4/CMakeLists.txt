# GENERATED FILE - do not edit.
# Source of truth: scripts/gallery_targets.json
# Regenerate with: python scripts/gen_build.py

# Qwen4-35B-A3B hybrid MoE+GDN+QSA+HC+PLE/Engram+MTP inference library with ReadOnlyBufferManager MoE-only offloading, dual-mode Host-Fiber/Device-Shader N-gram PLE, portable Luisa DSL (DX/VK/CUDA) + Qwen4-specific CUDA NVRTC kernels, toggleable MTP speculative decoding, deterministic mock mode and compile-time QWEN4_ENABLE_BENCHMARK instrumentation. Zero lateral coupling: depends on lc-inference-common only (never on lc-inference-qwen3_5). QWEN4_ENABLE_BENCHMARK=1 changes the layout of Qwen4Engine, so it is exported as a PUBLIC define for every consumer.
gallery_target(lc-inference-qwen4
    KIND static
    GROUP inference/qwen4
    CXX_STANDARD cxx23
    SOURCES "qwen4_*.cpp"
    DEPS lc-yyjson
    PUBLIC_DEPS lc-inference-common
    PUBLIC_COND_DEFINES "qwen4_benchmark:QWEN4_ENABLE_BENCHMARK=1"
    NO_HEADLESS_TEST
)
gallery_target(example_qwen4
    GROUP inference/qwen4
    CXX_STANDARD cxx23
    SOURCES "example_qwen4.cpp"
    DEPS lc-inference-qwen4
    HEADLESS
    HEADLESS_ARGS --list-modes
)
