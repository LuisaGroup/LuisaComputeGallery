-- GENERATED FILE - do not edit.
-- Source of truth: scripts/gallery_targets.json
-- Regenerate with: python scripts/gen_build.py

-- lc-inference-common: shared host infrastructure (status, checked math, numeric codecs & packed weight ABI, safe buffer_copy helpers, backend caps + DirectStorage probe, DStorageTransferContext weight upload/download over LuisaCompute runtime DStorage streams + TimelineEvent sync, KV cache layout & allocator, ReadOnlyBufferManager offload with DStorage file-slice backing, GGUF reader, GGUF BPE tokenizer, tokenizer core + detokenizer, host sampler, speculative acceptance, command batch profiler, CUDA-graph probe) and shared device kernel library (packed [N,K] DSL ops, dense [K,N] FP32 GEMM/Norm/RoPE/GQA ops, CPU fallback ops, CUDA NVRTC GEMM/attention/GDN, Vulkan cooperative-matrix GEMM/attention, opt-in CUDA Tile FP8 GEMM). Independent static target depending on LuisaCompute modules only.
gallery_example("lc-inference-common", {kind = "static", group = "inference/common", sources = {"*.cpp", "kernels/*.cpp"}, deps = {"lc-yyjson"}, public_deps = {"lc-tile"}, includes = {"$LC/src/ext/yyjson/src"}, public_includes = {"$SRC", "$SRC/inference"}})
