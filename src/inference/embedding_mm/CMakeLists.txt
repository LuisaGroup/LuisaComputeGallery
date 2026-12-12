# GENERATED FILE - do not edit.
# Source of truth: scripts/gallery_targets.json
# Regenerate with: python scripts/gen_build.py

# EmbeddingGemma-2 multimodal encoder (Language + Vision + Audio). Reuses lc-inference-common numeric codecs, buffer copy helpers, and dense FP32 RMSNorm/L2Norm, 1D/2D RoPE, [K,N] GEMM and bidirectional/sliding GQA attention kernels; Conformer/ViT/MRL/PLE-specific ops stay here.
gallery_target(lc-inference-embedding-mm
    KIND static
    GROUP inference/embedding_mm
    SOURCES "embed/*.cpp" "embed/ops/*.cpp" "embed/models/*.cpp"
    DEPS lc-yyjson
    PUBLIC_DEPS lc-inference-common
    INCLUDES "$GROUP"
    PUBLIC_INCLUDES "$SRC/inference"
    NO_HEADLESS_TEST
)
gallery_target(example_embed_mm_pack_model
    GROUP inference/embedding_mm
    SOURCES "tools/pack_model.cpp"
    DEPS lc-inference-embedding-mm
    NO_HEADLESS_TEST
)
gallery_target(example_embed_mm_text
    GROUP inference/embedding_mm
    SOURCES "example_embed_mm_text.cpp"
    DEPS lc-inference-embedding-mm
    NO_HEADLESS_TEST
)
gallery_target(example_embed_mm_test
    GROUP inference/embedding_mm
    SOURCES "example_embed_mm_test.cpp"
    DEPS lc-inference-embedding-mm
    HEADLESS
)
gallery_target(example_embed_mm_vision
    GROUP inference/embedding_mm
    SOURCES "example_embed_mm_vision.cpp"
    DEPS lc-inference-embedding-mm
    NO_HEADLESS_TEST
)
gallery_target(example_embed_mm_audio
    GROUP inference/embedding_mm
    SOURCES "example_embed_mm_audio.cpp"
    DEPS lc-inference-embedding-mm
    NO_HEADLESS_TEST
)
gallery_target(example_embed_mm_video
    GROUP inference/embedding_mm
    SOURCES "example_embed_mm_video.cpp"
    DEPS lc-inference-embedding-mm
    NO_HEADLESS_TEST
)
gallery_target(example_embed_mm_bench
    GROUP inference/embedding_mm
    SOURCES "example_embed_mm_bench.cpp"
    DEPS lc-inference-embedding-mm
    NO_HEADLESS_TEST
)
