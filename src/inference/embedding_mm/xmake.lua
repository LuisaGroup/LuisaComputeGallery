-- GENERATED FILE - do not edit.
-- Source of truth: scripts/gallery_targets.json
-- Regenerate with: python scripts/gen_build.py

-- EmbeddingGemma-2 multimodal encoder (Language + Vision + Audio). Reuses lc-inference-common numeric codecs, buffer copy helpers, and dense FP32 RMSNorm/L2Norm, 1D/2D RoPE, [K,N] GEMM and bidirectional/sliding GQA attention kernels; Conformer/ViT/MRL/PLE-specific ops stay here.
gallery_example("lc-inference-embedding-mm", {kind = "static", group = "inference/embedding_mm", sources = {"embed/*.cpp", "embed/ops/*.cpp", "embed/models/*.cpp"}, deps = {"lc-yyjson"}, public_deps = {"lc-inference-common"}, includes = {"$GROUP"}, public_includes = {"$SRC/inference"}})
gallery_example("example_embed_mm_pack_model", {group = "inference/embedding_mm", sources = {"tools/pack_model.cpp"}, deps = {"lc-inference-embedding-mm"}})
gallery_example("example_embed_mm_text", {group = "inference/embedding_mm", sources = {"example_embed_mm_text.cpp"}, deps = {"lc-inference-embedding-mm"}})
gallery_example("example_embed_mm_test", {group = "inference/embedding_mm", sources = {"example_embed_mm_test.cpp"}, deps = {"lc-inference-embedding-mm"}})
gallery_example("example_embed_mm_vision", {group = "inference/embedding_mm", sources = {"example_embed_mm_vision.cpp"}, deps = {"lc-inference-embedding-mm"}})
gallery_example("example_embed_mm_audio", {group = "inference/embedding_mm", sources = {"example_embed_mm_audio.cpp"}, deps = {"lc-inference-embedding-mm"}})
gallery_example("example_embed_mm_video", {group = "inference/embedding_mm", sources = {"example_embed_mm_video.cpp"}, deps = {"lc-inference-embedding-mm"}})
gallery_example("example_embed_mm_bench", {group = "inference/embedding_mm", sources = {"example_embed_mm_bench.cpp"}, deps = {"lc-inference-embedding-mm"}})
