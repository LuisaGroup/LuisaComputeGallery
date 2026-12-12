-- GENERATED FILE - do not edit.
-- Source of truth: scripts/gallery_targets.json
-- Regenerate with: python scripts/gen_build.py

-- Qwen4-35B-A3B hybrid MoE+GDN+QSA+HC+PLE/Engram+MTP inference library with ReadOnlyBufferManager MoE-only offloading, dual-mode Host-Fiber/Device-Shader N-gram PLE, portable Luisa DSL (DX/VK/CUDA) + Qwen4-specific CUDA NVRTC kernels, toggleable MTP speculative decoding, deterministic mock mode and compile-time QWEN4_ENABLE_BENCHMARK instrumentation. Zero lateral coupling: depends on lc-inference-common only (never on lc-inference-qwen3_5). QWEN4_ENABLE_BENCHMARK=1 changes the layout of Qwen4Engine, so it is exported as a PUBLIC define for every consumer.
gallery_example("lc-inference-qwen4", {kind = "static", group = "inference/qwen4", sources = {"qwen4_*.cpp"}, deps = {"lc-yyjson"}, public_deps = {"lc-inference-common"}, public_defines = {{value = "QWEN4_ENABLE_BENCHMARK=1", when = "qwen4_benchmark"}}, cxx_standard = "cxx23"})
gallery_example("example_qwen4", {group = "inference/qwen4", sources = {"example_qwen4.cpp"}, deps = {"lc-inference-qwen4"}, cxx_standard = "cxx23"})
