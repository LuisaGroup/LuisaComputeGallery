-- GENERATED FILE - do not edit.
-- Source of truth: scripts/gallery_targets.json
-- Regenerate with: python scripts/gen_build.py

-- Qwen3.5-4B text-only engine (GDN + full GQA + SwiGLU + MTP) on top of lc-inference-common. The GGUF reader, the KV cache allocator, the weight-offload manager, the tokenizer, the sampler, the command-batch profiler and every device kernel come from the common library now; only the model layout (model/weights/projection_pack/w4_*), the DSL + Tile executors and the speculative (MTP/NextN) executors stay here. exclude_sources keeps the example_*.cpp entry points out of the library archive. lc-tile is exported because tile_engine.h owns tile:: kernels.
gallery_example("lc-inference-qwen3_5", {kind = "static", group = "inference/qwen3_5", sources = {"*.cpp"}, deps = {"lc-yyjson"}, public_deps = {"lc-inference-common", "lc-tile"}, includes = {"$GROUP"}, exclude_sources = {"example_qwen.cpp", "example_qwen_train.cpp"}})
gallery_example("example_qwen", {group = "inference/qwen3_5", sources = {"example_qwen.cpp"}, deps = {"lc-inference-qwen3_5"}})
-- Qwen3.5-4B training engine (opt-in via --gallery_enable_qwen_train=y). QWEN_TRAIN_ENABLE_PROFILE changes the layout of the exported trainer types, so it is a PUBLIC define: the binaries and tests that link the archive inherit it instead of copying the define by hand, which used to be an ODR hazard.
gallery_example("lc-inference-qwen3_5-train", {kind = "static", group = "inference/qwen3_5", sources = {"train/*.cpp", "train/kernels/*.cpp", "train/reference/*.cpp"}, deps = {"lc-yyjson"}, public_deps = {"lc-inference-qwen3_5"}, includes = {"$GROUP"}, public_defines = {{value = "QWEN_TRAIN_ENABLE_PROFILE=1", when = "qwen_train_profile"}}, requires = {"qwen_train"}, cxx_standard = "cxx23"})
gallery_example("example_qwen_train", {group = "inference/qwen3_5", sources = {"example_qwen_train.cpp"}, deps = {"lc-inference-qwen3_5-train"}, requires = {"qwen_train"}, cxx_standard = "cxx23"})
