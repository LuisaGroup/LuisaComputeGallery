# GENERATED FILE - do not edit.
# Source of truth: scripts/gallery_targets.json
# Regenerate with: python scripts/gen_build.py

# Inkling-2-Mini (inkling2_loop) looped-transformer inference library: 24 physical -> 48 virtual layer visits, Block Attention Residuals, cross-pass low-rank control gates, relative-position attention with learned sinks and log-scaled positions, static+dynamic causal shortconv4, sparse MoE with SiTU, and ReadOnlyBufferManager pure-LRU sparse MoE expert offloading keyed by PHYSICAL layer (so loop passes reuse resident experts). Deterministic mock modes (--mock / --mock-stress / --mock-perf) run without downloaded weights; the real GGUF path validates the mainline inkling2_loop manifest and fails closed on unsupported quant types. Zero lateral coupling: depends on lc-inference-common only. INKLING2_ENABLE_BENCHMARK=1 changes the layout of the engine's profiler context, so it is exported as a PUBLIC define for every consumer.
gallery_target(lc-inference-inkling2-mini
    KIND static
    GROUP inference/inkling_2_mini
    CXX_STANDARD cxx23
    SOURCES "inkling2_*.cpp"
    DEPS lc-yyjson
    PUBLIC_DEPS lc-inference-common
    PUBLIC_COND_DEFINES "inkling2_benchmark:INKLING2_ENABLE_BENCHMARK=1"
    NO_HEADLESS_TEST
)
gallery_target(example_inkling2_mini
    GROUP inference/inkling_2_mini
    CXX_STANDARD cxx23
    SOURCES "example_inkling2_mini.cpp"
    DEPS lc-inference-inkling2-mini
    HEADLESS
    HEADLESS_ARGS --list-modes
)
