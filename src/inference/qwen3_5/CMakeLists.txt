# GENERATED FILE - do not edit.
# Source of truth: scripts/gallery_targets.json
# Regenerate with: python scripts/gen_build.py

# Qwen3.5-4B text-only engine (GDN + full GQA + SwiGLU + MTP) on top of lc-inference-common. The GGUF reader, the KV cache allocator, the weight-offload manager, the tokenizer, the sampler, the command-batch profiler and every device kernel come from the common library now; only the model layout (model/weights/projection_pack/w4_*), the DSL + Tile executors and the speculative (MTP/NextN) executors stay here. exclude_sources keeps the example_*.cpp entry points out of the library archive. lc-tile is exported because tile_engine.h owns tile:: kernels.
gallery_target(lc-inference-qwen3_5
    KIND static
    GROUP inference/qwen3_5
    SOURCES "*.cpp"
    EXCLUDE_SOURCES "example_qwen.cpp" "example_qwen_train.cpp"
    DEPS lc-yyjson
    PUBLIC_DEPS lc-inference-common lc-tile
    INCLUDES "$GROUP"
    NO_HEADLESS_TEST
)
gallery_target(example_qwen
    GROUP inference/qwen3_5
    SOURCES "example_qwen.cpp"
    DEPS lc-inference-qwen3_5
    HEADLESS
    HEADLESS_ARGS --list-versions
)
# Qwen3.5-4B training engine (opt-in via --gallery_enable_qwen_train=y). QWEN_TRAIN_ENABLE_PROFILE changes the layout of the exported trainer types, so it is a PUBLIC define: the binaries and tests that link the archive inherit it instead of copying the define by hand, which used to be an ODR hazard.
gallery_target(lc-inference-qwen3_5-train
    KIND static
    GROUP inference/qwen3_5
    CXX_STANDARD cxx23
    SOURCES "train/*.cpp" "train/kernels/*.cpp" "train/reference/*.cpp"
    DEPS lc-yyjson
    PUBLIC_DEPS lc-inference-qwen3_5
    INCLUDES "$GROUP"
    PUBLIC_COND_DEFINES "qwen_train_profile:QWEN_TRAIN_ENABLE_PROFILE=1"
    REQUIRES qwen_train
    NO_HEADLESS_TEST
)
gallery_target(example_qwen_train
    GROUP inference/qwen3_5
    CXX_STANDARD cxx23
    SOURCES "example_qwen_train.cpp"
    DEPS lc-inference-qwen3_5-train
    REQUIRES qwen_train
    HEADLESS
    HEADLESS_ARGS --help
)
