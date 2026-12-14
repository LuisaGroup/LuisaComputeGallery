-- Tests moved here together with the examples they exercise (src/).
--
-- Every target is declared through gallery_test() from scripts/gallery_build.lua,
-- the xmake mirror of gallery_test() in cmake/gallery_examples.cmake. That helper
-- already provides what LuisaCompute's local `test_proj()` did: the src/ include
-- root (so "embedding/embed/xxx.h" and "ocr/xxx.h" resolve), the test-support
-- headers that stayed in LuisaCompute ($LC/src/tests, $LC/src/tests/common, for
-- ut/ut.hpp and test_device.h) and the lc-runtime/lc-dsl/lc-vstl/stb-image module
-- dependencies every test needs.
--
-- The target names are unchanged from LuisaCompute/src/tests/{xmake.lua,CMakeLists.txt};
-- keep this file and tests/CMakeLists.txt in sync (same targets, same defines).

-- Fixture roots are compiled into the tests (absolute, forward-slash paths).
-- The directories are local prerequisites and are not committed, see
-- tests/data/README.md.
local function gallery_test_data_dir(name)
    return path.unix(path.join(os.projectdir(), "tests", "data", name))
end

-- <name>="<value>" as one compile definition.
local function gallery_string_define(name, value)
    return string.format('%s="%s"', name, value)
end

-- ---------------------------------------------------------------------------
-- unit/core: host-only tests for the plan/option helpers that moved into
-- src/common (nbody_render_plan.h, path_tracing_sample_plan.h,
-- photon_mapping_plan.h, reference_compare.h, coro_scheduler_options.h).
-- ---------------------------------------------------------------------------
local core_tests = {
    "test_foreground_moments",
    "test_example_options",
    "test_path_tracing_sample_plan",
    "test_nbody_render_plan",
    "test_photon_mapping_plan",
}
for _, name in ipairs(core_tests) do
    gallery_test(name, {
        sources = {"unit/core/" .. name .. ".cpp"},
        -- the helpers are included by bare name ("reference_compare.h"), so the
        -- moved examples/common directory itself has to be on the search path
        includes = {"$SRC/common"},
    })
end

-- ---------------------------------------------------------------------------
-- embedding engine (bge-m3): the examples live in src/embedding.
-- ---------------------------------------------------------------------------
local embed_test_define = gallery_string_define("LUISA_EMBED_TEST_DATA_DIR",
    gallery_test_data_dir("embedding"))

-- Host-only (LUISA_EMBED_HOST_ONLY=1): no device, no backend, no model.
local embed_host_only_tests = {
    "test_embed_tokenizer",
    "test_embed_chunker",
    "test_embed_package",
    "test_embed_pack",
    "test_embed_tokenizer_mt",
    "test_embed_tokenizer_pool",
    "test_embed_retrieval_index",
    "test_embed_retrieval_rpc",
    "test_embed_retrieval_api",
}
for _, name in ipairs(embed_host_only_tests) do
    local options = {
        sources = {"unit/embedding/" .. name .. ".cpp"},
        deps = {"lc-example-embedding"},
        includes = {"$SRC"},
        defines = {embed_test_define, "LUISA_EMBED_HOST_ONLY=1"},
    }
    -- retrieval_rpc talks TCP, so it needs Winsock on windows.
    if name == "test_embed_retrieval_rpc" and is_plat("windows") then
        options.syslibs = {"ws2_32"}
    end
    -- C-FFI shared-library front-end (src/embedding/api): it drives the exported
    -- steps in callback mode, so the header must come from the api/ directory.
    if name == "test_embed_retrieval_api" then
        table.insert(options.deps, "example_embed_retrieval_lib")
        table.insert(options.includes, "$SRC/embedding/api")
    end
    gallery_test(name, options)
end

-- Device tests: pass the backend as argv[1] when running them by hand.
local embed_device_tests = {
    "test_embed_kernel_gemm",
    "test_embed_kernel_layernorm",
    "test_embed_kernel_embed",
    "test_embed_kernel_heads",
    -- Phase B (attention/executor/scheduler/debug)
    "test_embed_kernel_attention",
    "test_embed_executor",
    "test_embed_scheduler",
    "test_embed_debug",
    -- test-plan wave (L1 ragged robustness, L2 e2e, L3 retrieval, L5 robustness)
    "test_embed_kernel_robust",
    "test_embed_e2e",
    "test_embed_retrieval",
    "test_embed_robustness",
    -- Phase-0 tensor/coop probes (tensor_optimize.md Phase 0)
    "test_embed_tensor_micro",
    "test_embed_coop_probe",
}
for _, name in ipairs(embed_device_tests) do
    gallery_test(name, {
        sources = {"integration/embedding/" .. name .. ".cpp"},
        deps = {"lc-example-embedding"},
        includes = {"$SRC"},
        defines = {embed_test_define},
    })
end

-- ---------------------------------------------------------------------------
-- OCR engine: the examples live in src/ocr. Both the fixture root and the
-- examples root are compiled in, mirroring the embedding helper above.
-- ---------------------------------------------------------------------------
local ocr_defines = {
    gallery_string_define("LUISA_OCR_TEST_DATA_DIR", gallery_test_data_dir("ocr")),
    gallery_string_define("LUISA_OCR_EXAMPLES_DIR", path.unix(path.join(os.projectdir(), "src"))),
}

-- Host-only contract/artifact/output tests (no device, no model).
local ocr_host_only_tests = {
    "test_ocr_recipe",
    "test_ocr_status",
    "test_ocr_cli",
    "test_ocr_quantization",
    "test_ocr_package",
    "test_ocr_safetensors",
    "test_ocr_tokenizer",
    "test_ocr_prompt",
    "test_ocr_image",
    "test_ocr_document",
    "test_ocr_preprocess",
    "test_ocr_json_output",
    "test_ocr_benchmark",
    "test_ocr_memory_budget",
    "test_ocr_runtime",
    "test_ocr_decoder_config",
    "test_ocr_output_table",
    "test_ocr_output_markdown",
    "test_ocr_output_extract",
    "test_ocr_model_contract",
    "test_ocr_ctc",
    "test_ocr_db",
    "test_ocr_reading_order",
    "test_ocr_cnn_result",
    "test_ocr_scheduler",
    "test_ocr_layout_decode",
    "test_ocr_layout_compose",
    "test_ocr_deepseek_contract",
}
for _, name in ipairs(ocr_host_only_tests) do
    gallery_test(name, {
        sources = {"unit/ocr/" .. name .. ".cpp"},
        deps = {"lc-example-ocr"},
        -- the OCR headers are included as "ocr/xxx.h", i.e. relative to the
        -- example group directory src/ocr (as "embedding/xxx.h" is to src/)
        includes = {"$SRC/ocr"},
        defines = ocr_defines,
    })
end

-- Device tests: run with an explicit backend, e.g.
--   xmake run test_ocr_ops_gemm vk|cuda|fallback
local ocr_device_tests = {
    "test_ocr_ops_image",
    "test_ocr_ops_gemm",
    "test_ocr_ops_norm",
    "test_ocr_ops_rope",
    "test_ocr_ops_attention",
    "test_ocr_ops_conv",
    "test_ocr_ops_vision",
    -- Phase 9 GDN operators (synthetic)
    "test_ocr_gdn_conv",
    "test_ocr_gdn_recurrent",
    "test_ocr_gdn_chunked",
    "test_ocr_gdn_cache",
    -- Phase 9 model vertical slices (synthetic)
    "test_ocr_model_ovis_ocr2",
    "test_ocr_model_surya",
    -- Phase 10 DeepSeek-OCR-2 MoE vertical slice (synthetic)
    "test_ocr_moe_router",
    "test_ocr_moe_permutation",
    "test_ocr_moe_experts",
    "test_ocr_model_deepseek_ocr2",
    "test_ocr_runtime_device",
    -- Phase 3 dense decoder
    "test_ocr_decode_prefill",
    "test_ocr_decode_cache",
    "test_ocr_decode_sampling",
    "test_ocr_decode_stop",
    -- Phase 4 Qwen3-VL vertical slice + FireRed-OCR
    "test_ocr_model_qwen3_vl",
    "test_ocr_model_fire_red",
    -- Phase 5 synthetic PP-OCRv6 CNN pipeline
    "test_ocr_model_pp_ocrv6",
    -- Phase 6 layout/region infrastructure + PaddleOCR-VL + OpenDoc
    "test_ocr_layout",
    "test_ocr_model_paddle_ocr_vl",
    "test_ocr_model_open_doc",
    "test_ocr_region_scheduler",
    -- Phase 7 custom dense/layout variants (synthetic)
    "test_ocr_model_tele_ocr",
    "test_ocr_model_glm_ocr",
    "test_ocr_model_mineru",
    "test_ocr_model_hunyuan",
    -- Phase 8 remaining dense ViT models (synthetic)
    "test_ocr_model_dots_mocr",
    "test_ocr_model_got_ocr2",
    "test_ocr_model_olm_ocr2",
    "test_ocr_benchmark_device",
}
for _, name in ipairs(ocr_device_tests) do
    local options = {
        sources = {"integration/ocr/" .. name .. ".cpp"},
        deps = {"lc-example-ocr"},
        -- "ocr/xxx.h" resolves through the example group dir, the shared
        -- ocr_*_test_utils.h headers sit next to the sources
        includes = {"$SRC/ocr", "integration/ocr"},
        defines = ocr_defines,
    }
    -- the benchmark smoke test reuses the separate benchmark-support library
    if name == "test_ocr_benchmark_device" then
        table.insert(options.deps, "lc-example-ocr-bench")
    end
    gallery_test(name, options)
end

-- ---------------------------------------------------------------------------
-- src/inference/common: host-only unit tests of the shared inference library.
-- They link lc-inference-common and NOTHING from a model library, which is what
-- proves the common layer is an independent static target.
local inference_common_host_tests = {
    "test_inference_common",
}
for _, name in ipairs(inference_common_host_tests) do
    gallery_test(name, {
        sources = {"unit/inference/" .. name .. ".cpp"},
        deps = {"lc-inference-common"},
    })
end

-- ---------------------------------------------------------------------------
-- Qwen3.5-4B engine: the examples live in src/inference/qwen3_5. Host-only / device-light
-- tests (no device, no backend, no weights required); the real-GGUF tokenizer
-- test reads data/Qwen3.5-4B-BF16.gguf from the working directory when present
-- and skips otherwise. The shared-layer tests (gguf/weights) are registered
-- the same way.
-- ---------------------------------------------------------------------------
local qwen_host_tests = {
    "test_qwen_gguf",
    "test_qwen_weights",
    "test_qwen_engine",
    "test_qwen_speculative",
    "test_qwen_read_only_buffer_manager",
}
for _, name in ipairs(qwen_host_tests) do
    gallery_test(name, {
        sources = {"unit/qwen/" .. name .. ".cpp"},
        deps = {"lc-inference-qwen3_5"},
        -- "qwen/xxx.h" resolves through src/inference/qwen3_5; "ocr/xxx.h" through src/ocr
        -- (the qwen layer reuses the OCR status/tokenizer headers).
        includes = {"$SRC/inference/qwen3_5", "$SRC/ocr"},
    })
end

-- Qwen4-35B-A3B: QWEN4_ENABLE_BENCHMARK changes the Qwen4Engine class layout
-- (QWEN4_BENCH_DECLARE_CTX), so it is exported as a PUBLIC define of
-- lc-inference-qwen4 and inherited by every test that links it. Tests no longer
-- copy the define by hand (that was the ODR/ABI hazard the refactor removes).

  -- Qwen4-35B-A3B (Plan 01): host-only model-contract / checkpoint / weight-store
  -- planning tests. No device, no backend, no real checkpoint.
  gallery_test("test_qwen4_model_weights", {
      sources = {"unit/qwen4/test_qwen4_model_weights.cpp"},
      deps = {"lc-inference-qwen4"},
      cxx_standard = "cxx23",
  })

  -- Qwen4-35B-A3B (Plan 02): dual-mode N-gram (PLE) subsystem. Host-only; the
  -- provider tests run on the CPU fallback backend, no GPU and no real
  -- checkpoint needed.
  gallery_test("test_qwen4_ngram", {
      sources = {"unit/qwen4/test_qwen4_ngram.cpp"},
      deps = {"lc-inference-qwen4"},
      cxx_standard = "cxx23",
  })
  -- Qwen4-35B-A3B (Plan 03A): FP64 CPU reference oracles of the core-layer
  -- operators. Host-only, no device.
  gallery_test("test_qwen4_ops_ref", {
      sources = {"unit/qwen4/test_qwen4_ops_ref.cpp"},
      deps = {"lc-inference-qwen4"},
      cxx_standard = "cxx23",
  })

  -- Qwen4-35B-A3B (Plan 05): compile-time benchmark profiler. The OFF test
  -- links the default QWEN4_ENABLE_BENCHMARK=0 lc-inference-qwen4 and proves the
  -- zero-overhead macro contract; the ON test compiles qwen4_benchmark.cpp
  -- directly with QWEN4_ENABLE_BENCHMARK=1 so the full profiler + exporters
  -- are always tested without touching the default library. Host-only except
  -- for the device-gated sync_per_kernel sections (probe cuda/dx/vk/fallback,
  -- skip cleanly when no backend exists).
  -- The OFF test is meaningless in a benchmark=y build (its static_assert pins
  -- QWEN4_ENABLE_BENCHMARK == 0 and the library layout no longer matches), so
  -- it is only registered when the profiler is compiled out.
  if not has_config("gallery_enable_qwen4_benchmark") then
  gallery_test("test_qwen4_benchmark_off", {
      sources = {"unit/qwen4/test_qwen4_benchmark_off.cpp"},
      deps = {"lc-inference-qwen4"},
      cxx_standard = "cxx23",
  })
  end
  gallery_test("test_qwen4_benchmark_on", {
      sources = {"unit/qwen4/test_qwen4_benchmark_on.cpp",
          "$SRC/inference/qwen4/qwen4_benchmark.cpp"},
      -- compiles qwen4_benchmark.cpp itself with the profiler ON: it links the
      -- common library (headers + shared codecs), never lc-inference-qwen4.
      deps = {"lc-inference-common", "lc-yyjson"},
      includes = {"$LC/src/ext/yyjson/src"},
      defines = {"QWEN4_ENABLE_BENCHMARK=1"},
      cxx_standard = "cxx23",
  })

-- Inkling-2-Mini (src/inference/inkling_2_mini): host-only model/checkpoint and
-- FP64 oracle tests. No device, no backend, no downloaded checkpoint needed.
gallery_test("test_inkling2_model_weights", {
    sources = {"unit/inkling_2_mini/test_inkling2_model_weights.cpp"},
    deps = {"lc-inference-inkling2-mini"},
    cxx_standard = "cxx23",
})
gallery_test("test_inkling2_ops_ref", {
    sources = {"unit/inkling_2_mini/test_inkling2_ops_ref.cpp"},
    deps = {"lc-inference-inkling2-mini"},
    cxx_standard = "cxx23",
})

  -- Inkling-2-Mini DSpark drafter (src/inference/inkling_2_mini): host-only
  -- manifest/round-trip/reference tests. No device, no downloaded checkpoint.
  gallery_test("test_inkling2_dspark", {
      sources = {"unit/inkling_2_mini/test_inkling2_dspark.cpp"},
      deps = {"lc-inference-inkling2-mini"},
      cxx_standard = "cxx23",
  })
  -- Inkling-2-Mini (src/inference/inkling_2_mini): device end-to-end test of the
  -- mock_small offload path (run with the backend name as the first argument).
  gallery_test("test_inkling2_offload_e2e", {
      sources = {"integration/inkling_2_mini/test_inkling2_offload_e2e.cpp"},
      deps = {"lc-inference-inkling2-mini"},
      cxx_standard = "cxx23",
  })
  -- DSpark drafter device parity test (BF16 + Q8_0 vs the FP64 reference).
  gallery_test("test_inkling2_dspark_e2e", {
      sources = {"integration/inkling_2_mini/test_inkling2_dspark_e2e.cpp"},
      deps = {"lc-inference-inkling2-mini"},
      cxx_standard = "cxx23",
  })

-- M0 training core: host-only tests, isolated behind the training build option.
-- QWEN_TRAIN_ENABLE_PROFILE=1 is exported publicly by lc-inference-qwen3_5-train.
if has_config("gallery_enable_qwen_train") then
    local qwen_train_host_tests = {
        "test_qwen_train_config",
        "test_qwen_train_dataset",
        "test_qwen_train_scheduler",
        "test_qwen_train_registry",
        "test_qwen_train_ref_bwd",
    }
    for _, name in ipairs(qwen_train_host_tests) do
        gallery_test(name, {
            sources = {"unit/qwen/" .. name .. ".cpp"},
            deps = {"lc-inference-qwen3_5-train", "lc-inference-qwen3_5"},
            includes = {"$SRC/inference/qwen3_5", "$SRC/ocr", "$LC/src/ext/yyjson/src"},
            cxx_standard = "cxx23",
        })
    end
    for _, name in ipairs({"test_qwen_train_ops", "test_qwen_train_blocks", "test_qwen_train_e2e"}) do
        gallery_test(name, {
            sources = {"integration/qwen/" .. name .. ".cpp"},
            deps = {"lc-inference-qwen3_5-train", "lc-inference-qwen3_5"},
            includes = {"$SRC/inference/qwen3_5", "$SRC/ocr", "integration/qwen"},
            cxx_standard = "cxx23",
        })
    end
end

-- Shared inference common device tests: link ONLY lc-inference-common!
for _, name in ipairs({"test_inference_dstorage_transfer", "test_inference_dense_ops"}) do
    gallery_test(name, {
        sources = {"integration/inference/" .. name .. ".cpp"},
        deps = {"lc-inference-common"},
    })
end

-- Qwen device regression tests: synthetic data only (no weights), explicit
-- backend argv[1]. Sparse allocator verified on cuda/dx/vk; DSL on cuda, Tile on dx.
--   xmake run test_qwen_ops_dsl cuda
--   xmake run test_qwen_ops_tile dx
local qwen_device_tests = {
    "test_qwen_kv_cache",
    -- Read-only weight offloading (MoE-style) sparse buffer manager; the only
    -- allowed skip is a backend without sparse-buffer support.
    "test_qwen_read_only_buffer_manager_device",
    -- Phase 9c LCV-1: capability record vs the VK backend's own negotiation
    -- (VulkanExtensionStatusExt::cooperative_status()); runs on any backend,
    -- asserting the fail-closed answer on dx/cuda.
    "test_qwen_caps",
 -- Phase 9c LCV-2: the VK cooperative-vector spike. Standalone experiment: it
 -- skips (exit 0) on any backend that did not negotiate the extension and
 -- reports the exact stage where the store/layout or matmul contract stops.
 "test_qwen_coopvec_spike",
    "test_qwen_ops_dsl",
    -- plan P1-4: the device sampler chain on its own, so the 10^6-draw statistics
    -- can be iterated without re-running the whole operator suite.
    "test_qwen_sampler",
    "test_qwen_native_gemm",
 "test_qwen_native_attention",
 "test_qwen_native_gdn",
    "test_qwen_ops_tile",
    "test_qwen_mtp",
}
-- Phase 9c LCV-3 (registered separately): the split-barrier differential. It needs
-- VulkanDeviceConfigExt (the explicit enable_shader_split_barrier() opt-in), so it
-- includes the vendored Vulkan headers volk carries.
gallery_test("test_qwen_split_barrier", {
    sources = {"integration/qwen/test_qwen_split_barrier.cpp"},
    deps = {"lc-inference-qwen3_5"},
    includes = {"$SRC/inference/qwen3_5", "$SRC/ocr", "integration/qwen", "$LC/src/ext/volk/include"},
})
for _, name in ipairs(qwen_device_tests) do
    gallery_test(name, {
        sources = {"integration/qwen/" .. name .. ".cpp"},
        deps = {"lc-inference-qwen3_5"},
          includes = {"$SRC/inference/qwen3_5", "$SRC/ocr", "integration/qwen"},
      })
end

  -- Qwen4-35B-A3B (Plan 01): device weight-store regression test. Explicit
  -- backend argv[1]; the only allowed skip is a backend without sparse buffers.
  gallery_test("test_qwen4_weights_device", {
      sources = {"integration/qwen4/test_qwen4_weights_device.cpp"},
      deps = {"lc-inference-qwen4"},
      includes = {"integration/qwen"},
      cxx_standard = "cxx23",
  })

    -- Qwen4-35B-A3B (Plan 02): dual-mode N-gram (PLE) device regression test.
    -- Explicit backend argv[1] (dx / vk / cuda); no skip.
    gallery_test("test_qwen4_ngram_device", {
        sources = {"integration/qwen4/test_qwen4_ngram_device.cpp"},
        deps = {"lc-inference-qwen4"},
        includes = {"integration/qwen"},
        cxx_standard = "cxx23",
    })

    -- Qwen4-35B-A3B (Plan 03A): portable DSL operator device regression test
    -- against the FP64 CPU oracles. Explicit backend argv[1] (dx / vk / cuda).
    gallery_test("test_qwen4_ops_dsl", {
        sources = {"integration/qwen4/test_qwen4_ops_dsl.cpp"},
        deps = {"lc-inference-qwen4"},
        includes = {"integration/qwen"},
        cxx_standard = "cxx23",
    })

    -- Qwen4-35B-A3B (Plan 03B): CUDA native NVRTC operator device regression
    -- test (differential vs Qwen4DslOps AND the FP64 oracles on cuda;
    -- fail-closed rejection + DSL-mode Qwen4BackendOps on dx / vk). Explicit
    -- backend argv[1] (dx / vk / cuda).
    gallery_test("test_qwen4_nvrtc", {
        sources = {"integration/qwen4/test_qwen4_nvrtc.cpp"},
        deps = {"lc-inference-qwen4"},
        includes = {"integration/qwen"},
        cxx_standard = "cxx23",
    })

    -- Qwen4-35B-A3B (Plan 04A): end-to-end Qwen4Engine offload / cross-backend
    -- integration test (mock tokenizer, FP64-oracle prefill/decode parity,
    -- chunked-prefill equivalence, host_fiber vs device_shader, dsl vs
    -- cuda_nvrtc, all four weight formats, real GGUF split + --ple override,
    -- tight-VRAM MoE eviction stress). Explicit backend argv[1] (dx / vk / cuda).
    gallery_test("test_qwen4_offload_e2e", {
        sources = {"integration/qwen4/test_qwen4_offload_e2e.cpp"},
        deps = {"lc-inference-qwen4"},
        includes = {"integration/qwen"},
        cxx_standard = "cxx23",
    })

    -- Qwen4-35B-A3B (Plan 04B): toggleable MTP speculative decoding regression
    -- test (disabled-mode isolation, greedy equivalence K = 1/3/5 across dsl
    -- and cuda_nvrtc, forced rejection at every a in {0..K} via the
    -- deterministic draft-override hook, QSA 4-token / PLE-EOS boundary
    -- rollback, fixed-seed stochastic acceptance, session poisoning).
    -- Explicit backend argv[1] (dx / vk / cuda).
    gallery_test("test_qwen4_mtp", {
        sources = {"integration/qwen4/test_qwen4_mtp.cpp"},
        deps = {"lc-inference-qwen4"},
        includes = {"integration/qwen"},
        cxx_standard = "cxx23",
    })

-- ---------------------------------------------------------------------------
-- Benchmarks (built, not part of the test suite).
-- ---------------------------------------------------------------------------
-- Optimization-phase benchmark for the bge-m3 embedding engine
-- (embedding_model_opt_plan.md O0.1); run with
--   xmake run benchmark_embed <backend> --model <dir> [--seq N] [--batch B] ...
gallery_test("benchmark_embed", {
    sources = {"benchmark/benchmark_embed.cpp"},
    deps = {"lc-example-embedding"},
    -- includes "embed/session.h" & friends relative to the embedding example
    includes = {"$SRC", "$SRC/embedding"},
})

-- GEMM-family tile sweep for the bge-m3 embedding engine
-- (embedding_model_opt_plan.md §3.1 G1/G2/G3/G4/G8); synthetic shapes only, no
-- packed model needed. Run with
--   xmake run benchmark_embed_gemm <backend> [--rows 512,4096] [--csv out.csv]
gallery_test("benchmark_embed_gemm", {
    sources = {"benchmark/benchmark_embed_gemm.cpp"},
    deps = {"lc-example-embedding"},
    includes = {"$SRC", "$SRC/embedding"},
})

-- Cache-resistant packed GEMV sweep for Qwen3.5-4B single-token decode.
--   xmake run benchmark_qwen_decode cuda --format both --impl both
gallery_test("benchmark_qwen_decode", {
    sources = {"benchmark/benchmark_qwen_decode.cpp"},
    deps = {"lc-inference-qwen3_5"},
    includes = {"$SRC/inference/qwen3_5", "$SRC/ocr"},
})

-- Qwen4-35B-A3B standalone microbenchmark, roofline, MoE offload sweep,
-- N-gram sweep and zero-overhead verification suite (Plan 05 section 5).
--   xmake run benchmark_qwen4 cuda --suite all --quick
-- Sees the SAME QWEN4_ENABLE_BENCHMARK value as lc-inference-qwen4 (the
-- Qwen4Engine class layout depends on it via QWEN4_BENCH_DECLARE_CTX).
gallery_test("benchmark_qwen4", {
    sources = {"benchmark/benchmark_qwen4.cpp"},
    deps = {"lc-inference-qwen4"},
    includes = {"integration/qwen"},
    cxx_standard = "cxx23",
})

if has_config("gallery_enable_qwen_train") then
    gallery_test("benchmark_qwen_train", {
        sources = {"benchmark/benchmark_qwen_train.cpp"},
        deps = {"lc-inference-qwen3_5-train", "lc-inference-qwen3_5"},
        includes = {"$SRC/inference/qwen3_5", "$SRC/ocr"},
        cxx_standard = "cxx23",
    })
end
