# Qwen4-35B-A3B Inference Implementation Plan for LuisaComputeGallery

> **Scope**: Detailed engineering plan to implement **Qwen4-35B-A3B** (`Qwen4MoeForConditionalGeneration`, text-first with multimodal-ready boundaries) inference inside `src\qwen` of `LuisaComputeGallery`, building cleanly alongside the existing frozen Qwen3.5-4B stack (`src\qwen\qwen\`).  
> **Status**: Design specification (no code changes made).  
> **Ground-Truth Sources**:
> - `qwen_doc\README.md`
> - `qwen_doc\qwen4-35b-a3b-architecture-and-inference-plan.md`
> - `qwen_doc\engram\README.md` & `qwen_doc\engram\set_split.py`
> - Existing `src\qwen\qwen\*` (`read_only_buffer_manager.h`, `dsl_engine.h`, `dsl_ops.h`, `native_*.h`, `kv_cache_allocator.h`, `mtp_executor.h`, `speculative.h`, `pinned_ring.h`, `benchmark.h`, `caps.h`, `gguf.h`, `tokenizer.h`) and `src\qwen\train\profile.h`
> - LuisaCompute skills (`lc_api`, `lc_native_shader`, `lc_optimize`, `cpp-style`, `test`)

---

## 1. Plan Document Map

| Document | Focus | Rules Covered |
|---|---|---|
| [`README.md`](README.md) | Master overview, architecture delta vs Qwen3.5-4B, target/file layout, 6-rule compliance matrix, phased roadmap & verification gates | All (1–6) |
| [`01-model-weights-and-offload.md`](01-model-weights-and-offload.md) | Model config/geometry, two-file GGUF loader & codecs, `ReadOnlyBufferManager` integration (MoE-only offload, all other layers persistent), page/heap budgeting, expert-wave scheduling | Rule 1 |
| [`02-ngram-ple-subsystem.md`](02-ngram-ple-subsystem.md) | PLE / Engram 16-head n-gram exact hash & math, **Host Mode (default)** with host memory + `luisa::fiber` multi-threading + Layer-0 overlap, **Device Mode** with sharded GPU buffers + dispatch shader, downstream PLE projection/gating/dilated-conv4 | Rule 2 |
| [`03-core-layers-and-cross-platform-kernels.md`](03-core-layers-and-cross-platform-kernels.md) | 4-stream Hyper-Connections, Gated DeltaNet (sigmoid gate), Qwen Sparse Attention (indexer + top-512 sparse GQA), MoE routing/grouped execution, **Portable Luisa DSL mode (DX/VK/CUDA)** and **CUDA Native NVRTC mode** | Rule 4 |
| [`04-mtp-speculative-decoding.md`](04-mtp-speculative-decoding.md) | Toggleable MTP speculative decoding (on/off), 4-stream hidden fusion (`fc_hidden`/`fc_embedding`), MTP QSA+MoE block, multi-step draft & verify, complete transactional rollback across GDN/QSA/PLE/MTP states | Rule 3 |
| [`05-benchmark-and-profiling.md`](05-benchmark-and-profiling.md) | Compile-time macro switch (`QWEN4_ENABLE_BENCHMARK`), zero-overhead off-path, time-cost & memory-cost stubs at every bottleneck, honest sync vs async timing, CSV/JSON/Chrome-Trace outputs, `benchmark_qwen4` suite | Rule 5 |
| [`06-future-optimization-roadmap.md`](06-future-optimization-roadmap.md) | Prioritized post-MVP optimization tracks: dual-stream async MoE prefetch, zero-copy mmap/DirectStorage, W4/NVFP4/FP8-KV, CUDA Graphs/PDL/megakernels, VK CoopMat/SplitBarrier & DX12 HLSL native, N-gram hot-row cache, 1M context & Vision tower | Rule 6 |

---

## 2. Six-Rule Compliance Matrix

| Rule | Requirement | Plan Solution | Primary Document |
|---|---|---|---|
| **1. Weight Offload** | Use `src\qwen\qwen\read_only_buffer_manager.h`; **only MoE is offloadable**, all other layers **must be persistent** | Wrap `ReadOnlyBufferManager` in `Qwen4WeightStore`. Every non-MoE tensor (embeddings, untied LM head, 81 HC modules, 30 GDN layers, 10 QSA+Indexer layers, 40 routers, 40 shared experts, 40 shared gates, PLE proj/conv, persistent MTP non-MoE weights ≈ **5.35 GiB BF16 / 2.7 GiB FP8-Q8 / 1.5–1.8 GiB W4**) is scheduled as `ReadOnlyBufferType::Persistent`. Only routed MoE experts (40×256 trunk + optional 256 MTP ≈ **60 GiB BF16 / 30 GiB FP8-Q8 / 15 GiB W4**) are scheduled as `ReadOnlyBufferType::Offload` (1 packed buffer per expert `[gate\|up\|down\|scales]`), loaded atomically via `prepare()` + `ScopedPin` with expert-wave partitioning for prefill. | [`01-model-weights-and-offload.md`](01-model-weights-and-offload.md) |
| **2. N-Gram (PLE / Engram)** | Provide two modes: **Host mode (default)** (host memory + C++ `luisa::fiber` multi-threading) and **Device mode** (GPU dispatch shader) | `Qwen4PleNgramProvider` exposes `Qwen4NgramMode::host_fiber` (default) and `Qwen4NgramMode::device_shader`. Host mode holds `per_layer_token_embd.weight` (BF16/Q8_0/Q5_1/IQ4_NL) in host mmap/RAM, hashes & gathers 16 heads via bounded `luisa::fiber::scheduler` (`async_parallel` overlapped with Layer 0 GPU execution!), and uploads `[T, 2048]` via `PinnedMemoryExt`. Device mode shards the table into ≤1 GiB persistent GPU buffers indexed via `BindlessArray` (fail-closed if VRAM insufficient) and dispatches a portable DSL (or CUDA NVRTC) lookup shader with bit-exact 64-bit hash parity. | [`02-ngram-ple-subsystem.md`](02-ngram-ple-subsystem.md) |
| **3. MTP** | Provide MTP speculative decoding, toggleable (can be disabled) | `Qwen4EngineOptions::enable_mtp` (default `false`; CLI `--mtp` / `--no-mtp`, `--draft-depth K`). When disabled: zero `mtp.*` weights loaded, zero snapshot buffers allocated, zero overhead. When enabled: `Qwen4MtpExecutor` runs the 1-layer QSA+MoE MTP block over pre-final-mixer `[T, 8192]` hidden states, verifies `k+1` tokens in one target pass (amortizing MoE offload H2D!), and provides strict transactional snapshot/rollback for all GDN, QSA, PLE, and MTP states. | [`04-mtp-speculative-decoding.md`](04-mtp-speculative-decoding.md) |
| **4. Cross-Platform + CUDA NVRTC** | All kernels written in Luisa DSL and well-tested on `dx`, `vk`, `cuda`; CUDA backend also provides a native NVRTC mode for peak performance | Dual-backend execution contract `Qwen4KernelMode::dsl` (portable Luisa DSL, tested on `dx`, `vk`, `cuda` against FP64 CPU oracles) and `Qwen4KernelMode::cuda_nvrtc` (CUDA-only via `NativeShaderExt` / `NativeShaderLanguage::CUDA_NVRTC`, covering GEMM, grouped MoE, multi-row decode GEMV, QSA indexer+sparse FlashAttention-2, GDN WY/UT & decode, HC, and PLE). Identical tensor ABI and `ReadOnlyBufferManager` views; fail-closed on unsupported backend/shape; differential-tested against DSL and CPU oracles. | [`03-core-layers-and-cross-platform-kernels.md`](03-core-layers-and-cross-platform-kernels.md) |
| **5. Benchmark** | Macro switch on → time cost and memory cost profile stubs at every bottleneck | Compile-time macro `QWEN4_ENABLE_BENCHMARK` (default `0`, zero overhead via `NoopBenchContext` + `[[no_unique_address]]`). When `1`, instruments every host scope, fiber lookup, H2D/D2H copy, `ReadOnlyBufferManager` hit/miss/evict/upload stall, GPU kernel dispatch (async phase + optional `sync_per_kernel`), MTP round, and VRAM/host-RAM watermark, exporting console roofline tables, CSV, JSON, and Chrome Trace / Perfetto JSON. | [`05-benchmark-and-profiling.md`](05-benchmark-and-profiling.md) |
| **6. Future Optimize** | Detailed plan for future optimization | 7 concrete optimization tracks (Async Dual-Stream MoE Prefetch & DirectStorage, W4/NVFP4/FP8-KV, CUDA Graphs/PDL/Marlin Megakernels, VK CoopMat/SplitBarrier & DX12 HLSL Native, HC/MoE/MTP Algorithmic Fusion, Zipfian Hot-Row N-Gram Cache & SIMD Dequant, 1M-Context Paged QSA & Vision Tower) with capability gates and A/B verification criteria. | [`06-future-optimization-roadmap.md`](06-future-optimization-roadmap.md) |

---

## 3. Qwen4-35B-A3B Architecture Summary & Delta vs Existing `src\qwen`

### 3.1 Model Hyperparameters (Canonical Contract)

| Parameter | Qwen3.5-4B (Current `src\qwen`) | Qwen4-35B-A3B (Target) | Impact on Design |
|---|---|---|---|
| Architecture | Dense hybrid (`qwen35`) | Sparse MoE hybrid (`Qwen4MoeForConditionalGeneration`) | New `Qwen4Model`, `Qwen4Geometry`, `Qwen4WeightStore` |
| Decoder layers | 32 = 8 × (3 GDN + 1 Full Attn) | **40 = 10 × (3 GDN + 1 QSA)** | New QSA indexer + sparse attention layers (0-based `3, 7, ..., 39`) |
| Hidden size `H` | 2560 | **2048** | New projection & norm shapes |
| Residual stream | Single stream `[T, 2560]` | **4-stream Hyper-Connections `[T, 4, 2048]` (branch-major `[T, 8192]`)** | 2 HC modules/layer (attn + MoE) + final 4→1 HC mixer |
| Embeddings / LM head | Tied `[248320, 2560]` | **Untied** `[248320, 2048]` (`tie_word_embeddings=false`) | Separate `token_embd` & `lm_head` persistent weights (~0.947 GiB BF16 each) |
| Vocab / EOS | 248,320 / `<\|im_end\|>` | 248,320 / generation EOS `[248046, 248044]`, separate PLE EOS reset | Keep Qwen3.5 BPE base, add Qwen4 control-token & reasoning/PLE-EOS boundaries |
| GDN (Linear Attn) | 24 layers: 16 QK, 32 V, `d=128`, conv4 (8192 ch), **SiLU** output gate | **30 layers**: 16 QK, 32 V, `d=128`, conv4 (8192 ch), **`sigmoid(z)` output gate + direct-scale gated RMSNorm**, `rsqrt(sum(x^2)+1e-6)` L2 norm, `q *= 1/sqrt(128)` | Reuse WY/UT chunk-64 & decode recurrence patterns; update gate nonlinearity & norm convention |
| Full / Sparse Attn | 8 dense GQA layers (16 Q / 4 KV, `d=256`, partial RoPE 64/256) | **10 QSA (`indexed_attention`) layers**: 16 Q / **2 KV**, `d=256`, Q+gate=8192, partial RoPE 64/256 (`theta=1e7`, MRoPE `[11,11,10]`), **Indexer (`2048→640`, 4-tok group mean-pool → norm → group-start RoPE, top-512 blocks + ≤3 tail = ≤2051 tok)** | **Major new subsystem**: QSA indexer, compressed-key cache, chunked top-512 selection, sparse main attention |
| FFN / MoE | Dense SwiGLU (`9216`) | **256 routed experts (`512` each, top-8 softmax renorm) + 1 sigmoid-gated shared expert (`512`)** at all 40 layers | **Major new subsystem**: router, token grouping, `ReadOnlyBufferManager` MoE offload, grouped SwiGLU, shared expert |
| PLE / Engram (N-Gram) | None | **Layer 1 (0-based)** before attn HC: 8 bigram + 8 trigram = 16 heads × 128 (`160,003,584 × 128`, ~20.48B params) + K/V proj + per-branch norm/gate + 8192-ch **kernel-4 dilation-3** conv (9-sample history) | **Major new subsystem**: Host-fiber (default) & Device-shader lookup + GPU PLE block |
| MTP | 1 dense full-attn NextN block (`blk.32.*`) | **1 QSA + MoE MTP block** (`mtp.*`, ~2B params) over pre-final-mixer `[T, 8192]` via `fc_hidden` + `fc_embedding`, shared `token_embd`/`lm_head` | Upgrade `QwenMtpExecutor` for 4-stream hidden, QSA/PLE/GDN full transactional rollback, offloadable MTP experts |
| Context length | 262,144 | 1,048,576 (native capability; runtime bounded by configurable `max_context`) | Sparse KV + paged QSA compressed keys + query-chunked indexer |

### 3.2 End-to-End Inference Dataflow

```text
Token IDs [T] (+ host PLE 2-token history)
   │
   ├──[Host N-Gram Mode (default): kick off luisa::fiber::async_parallel lookup]───────┐
   │                                                                                   │
   ▼                                                                                   │
token_embd[input_ids] [T, 2048] ──► branch-major replicate ──► X [T, 4, 2048] ([T, 8192])
   │                                                                                   │
   ▼                                                                                   │
for layer l = 0 .. 39:                                                                 │
   │                                                                                   │
   ├── if l == 1 (1-based Layer 2):                                                    │
   │      Host mode: fiber counter.wait() + pinned H2D [T, 2048] ◄─────────────────────┘
   │      Device mode: GPU N-gram hash/gather/dequant shader ──► [T, 2048]
   │      PLE K/V proj → per-branch norm + sign*sqrt(|d|) sigmoid gate
   │      → norm_conv + 8192-ch kernel-4 dilation-3 causal conv (SiLU) → X += ple_out
   │
   ├── Attn HC Pre-Mix (Persistent):
   │      norm_X = branch_rmsnorm(X, 1+w)
   │      a_in = mean_c(sigmoid(W_up * SiLU(W_down * norm_X / 4)) * norm_X)  [T, 2048]
   │      inj_a = 2 * sigmoid(W_inject * norm_X / 4)                         [T, 4]
   │
   ├── Sequence Mixing (Persistent):
   │      if (l + 1) % 4 != 0:  a_out = GatedDeltaNet(a_in, gdn_state[l])      (30 layers)
   │      else:                 a_out = QSA(a_in, kv_cache[qsa_idx], idx_state) (10 layers)
   │      X[t, c] += inj_a[t, c] * a_out[t]
   │
   ├── MoE HC Pre-Mix (Persistent):
   │      norm_X → m_in [T, 2048], inj_m [T, 4]
   │
   ├── MoE Block:
   │      • Router (Persistent): softmax(W_router * m_in) → top-8 indices & renorm weights
   │      • Shared Expert (Persistent): sigmoid(W_shared_gate * m_in) * SharedSwiGLU(m_in)
   │      • Routed Experts (Offloadable via ReadOnlyBufferManager):
   │           Group tokens by expert → partition into VRAM-fitting waves
   │           → ReadOnlyBufferManager::prepare(wave) + ScopedPin
   │           → Grouped/Batched SwiGLU(m_in) → weighted scatter-add
   │      m_out = routed_out + shared_out
   │      X[t, c] += inj_m[t, c] * m_out[t]
   │
   ▼
[If MTP enabled: capture pre-final-mixer X [T, 8192] into MTP hidden history]
   │
   ▼
Final HC Mixer (Persistent, no inject): h [T, 2048]
   │
   ▼
Untied LM Head (Persistent, last token or verify rows): logits [M_logits, 248320]
   │
   ▼
Sampler (Host FP64 or Device Radix Sampler) ──► Next Token ID
```

---

## 4. Reuse vs New Code & Repository Layout

To keep the existing Qwen3.5-4B engine, training pipeline, and all 32 existing Qwen tests 100% green without regression, Qwen4-35B-A3B will live in a dedicated sub-namespace `luisa::qwen4` (under `src\qwen\qwen4\`) while directly reusing the proven infrastructure in `src\qwen\qwen\`.

### 4.1 Reused Unmodified or Minimally Extended from `src\qwen\qwen\`

| Existing Module | Role in Qwen4-35B-A3B | Changes Needed |
|---|---|---|
| `read_only_buffer_manager.{h,cpp}` | **Core weight residency & MoE offload manager (Rule 1)** | Use directly as-is for Phase 1–6; optional non-breaking telemetry getters only if needed (`stats()` already exposes almost everything!) |
| `common.{h,cpp}` | `Status`, `Result<T>`, `WeightStorage`, BF16/FP8/Q8_0 packing helpers | Extend `WeightStorage` / codecs for `Q5_1` & `IQ4_NL` (Engram) |
| `gguf.{h,cpp}` | Checked mmap/stdio GGUF-v3 reader | Extend with `Q5_1` & `IQ4_NL` raw/dequant readers + two-file split (`split.no`/`split.count`) & `--ple` standalone table support |
| `kv_cache_allocator.{h,cpp}` & `kv_cache_layout.{h,cpp}` | Sparse on-demand main KV cache for 10 QSA layers (2 KV heads × 256) | Reuse directly (already supports arbitrary `layer_count`, `kv_heads`, `values_per_token`, `f32`/`bf16`/`fp8_e4m3`) |
| `pinned_ring.{h,cpp}` | Page-locked staging for logits/token D2H + extend/mirror for PLE H2D upload | Add `upload_floats` / `Qwen4PinnedPleStaging` helper using `PinnedMemoryExt` |
| `speculative.{h,cpp}` | Pure-host greedy & stochastic speculative acceptance + SplitMix64 RNG | Reuse directly without change |
| `caps.{h,cpp}` | Backend capability probing (`warp_size`, `max_shared_memory`, `total_memory`, `sm_count`, sparse tile size, `NativeShaderExt`, etc.) | Reuse directly |
| `benchmark.{h,cpp}` | `QwenCommandBatch` command-list wrapper | Reuse / integrate with `QWEN4_ENABLE_BENCHMARK` |
| `tokenizer.{h,cpp}` & `unicode_data_qwen35.h` | Qwen3.5 BPE base vocabulary & UTF-8 incremental detokenizer | Wrap/extend in `qwen4_tokenizer.{h,cpp}` for Qwen4 control tokens, `[248046, 248044]` EOS, reasoning-effort chat wrapper, and raw token ID preservation for PLE |

### 4.2 New Modules Proposed Under `src\qwen\qwen4\`

```text
src\qwen\
├── example_qwen4.cpp                     # Qwen4-35B-A3B CLI entry (dx|vk|cuda, --kernel-mode, --ngram-mode, --mtp, --vram-budget, --benchmark)
└── qwen4\
    ├── qwen4_common.{h,cpp}              # Qwen4Geometry, Qwen4Config, Qwen4EngineOptions, Qwen4KernelMode, Qwen4NgramMode, error codes
    ├── qwen4_model.{h,cpp}               # Tensor inventory, strict two-file GGUF (+ --ple) validation, Phase-0 verified key mapping
    ├── qwen4_weights.{h,cpp}             # Qwen4WeightStore built on ReadOnlyBufferManager (Persistent non-MoE, Offload routed MoE experts, wave planner)
    ├── qwen4_ngram.{h,cpp}               # PLE/Engram hash math, Q5_1/IQ4_NL/Q8_0/BF16 codecs, Host-Fiber provider (default), Device-Shader provider
    ├── qwen4_qsa_cache.{h,cpp}           # QSA main KV (wrapping QwenKvCacheAllocator) + compressed index keys + raw tail + group-start RoPE + rollback snapshots
    ├── qwen4_state.{h,cpp}               # Unified per-sequence state (GDN 30-layer state/conv, QSA 10-layer cache, PLE conv/token history, MRoPE) + transactional snapshot/restore
    ├── qwen4_dsl_ops.{h,cpp}             # Portable Luisa DSL kernel factories (make_qwen4_*), dispatch planners (plan_qwen4_*), FP64 CPU oracles (ref_qwen4_*)
    ├── qwen4_nvrtc_ops.{h,cpp}           # CUDA NativeShaderExt (NVRTC) host wrappers, fail-closed compilation, launcher builders
    ├── qwen4_nvrtc_kernels.h             # Hand-written CUDA C++ kernel sources (tensor-core GEMM, grouped MoE, multi-row GEMV, QSA indexer+FA2, GDN, HC, PLE, device N-gram)
    ├── qwen4_backend_ops.h               # Unified dispatch interface switching cleanly between DSL mode and CUDA NVRTC mode with zero ABI drift
    ├── qwen4_engine.{h,cpp}              # Core Qwen4Engine (prefill, chunked prefill, decode, verify_chunk for MTP, Layer-0/fiber overlap, MoE wave dispatch)
    ├── qwen4_mtp.{h,cpp}                 # Toggleable Qwen4MtpDraft (1-layer QSA+MoE) + Qwen4MtpExecutor (draft, verify, accept, full transactional rollback)
    ├── qwen4_tokenizer.{h,cpp}           # Qwen4 tokenizer & chat/reasoning_effort formatter (explicitly rejecting media tokens in text-only mode)
    └── qwen4_benchmark.{h,cpp}           # Compile-time QWEN4_ENABLE_BENCHMARK stubs (time + memory + offload + fiber + MTP), CSV/JSON/Chrome-Trace exporters
```

### 4.3 Build & Test Targets (`scripts\gallery_targets.json` + `tests\`)

- New library & executable in `scripts\gallery_targets.json` (regenerated via `python scripts/gen_build.py`):
  - `lc-example-qwen4` (static C++23 library, depends on `lc-example-qwen`, `lc-yyjson`; conditional define `qwen4_benchmark` → `QWEN4_ENABLE_BENCHMARK=1`)
  - `example_qwen4` (C++23 CLI binary, depends on `lc-example-qwen4`; headless entry `--help` / `--list-modes`)
- New test & benchmark targets under `tests\`:
  - `tests\unit\qwen4\test_qwen4_model_weights.cpp` (device-free: geometry, two-file GGUF, `ReadOnlyBufferManager` persistent/offload partitioning & wave planning, Q5_1/IQ4_NL codecs)
  - `tests\unit\qwen4\test_qwen4_ngram.cpp` (device-free: 64-bit wrapping hash edge cases, EOS/boundary reset, host `luisa::fiber` determinism & multi-thread parity)
  - `tests\unit\qwen4\test_qwen4_ops_ref.cpp` (device-free: FP64 CPU oracles for HC, GDN, QSA indexer/selection/attention, MoE routing/SwiGLU, PLE, MTP rollback state machine)
  - `tests\integration\qwen4\test_qwen4_ops_dsl.cpp` (device test: `dx` / `vk` / `cuda` — every DSL kernel vs FP64 CPU oracle + device-mode vs host-mode N-gram parity)
  - `tests\integration\qwen4\test_qwen4_nvrtc.cpp` (device test: `cuda` — every NVRTC kernel vs DSL & FP64 CPU oracle, fail-closed check on `dx`/`vk`)
  - `tests\integration\qwen4\test_qwen4_offload_e2e.cpp` (device test: `dx` / `vk` / `cuda` — synthetic small-geometry Qwen4 end-to-end prefill/decode under tight VRAM budgets forcing MoE eviction & waves, plus chunked-vs-full prefill equivalence)
  - `tests\integration\qwen4\test_qwen4_mtp.cpp` (device test: `dx` / `vk` / `cuda` — MTP on vs off exact equivalence under greedy & fixed-seed sampling, rejection at positions `0..k`, GDN/QSA/PLE rollback verification)
  - `tests\benchmark\benchmark_qwen4.cpp` (build-only benchmark executable for standalone kernel & end-to-end roofline measurement)

---

## 5. Phased Implementation Roadmap & Exit Gates

Implementation follows a strict **correctness-before-optimization** sequence so every subsystem is independently verified on synthetic fixtures before running the full 57B checkpoint.

| Phase | Milestone | Key Deliverables | Mandatory Exit Gate |
|---|---|---|---|
| **Phase 0** | **Checkpoint & Contract Freeze** | Inspect pinned Qwen4-35B-A3B GGUF + HF config + vLLM MTP reference; freeze exact safetensors/GGUF tensor-name table (including `mtp.*`, `fc_hidden`, `fc_embedding`, HC weights, QSA indexer weights, PLE multipliers/16 primes/16 offsets); freeze exact BF16 golden logits & per-layer reference tensors for 2 short prompts + 1 multi-turn EOS-reset prompt. | Verified manifest document + golden test vectors checked against pinned HF/vLLM commit; zero ambiguity in tensor keys or hash constants. |
| **Phase 1** | **Model, Two-File GGUF & `ReadOnlyBufferManager` Weight Store** | `qwen4_common`, `qwen4_model`, `qwen4_weights`, GGUF split/`--ple` & `Q5_1`/`IQ4_NL` codecs; persistent non-MoE + offloadable MoE packing; expert-wave planner; synthetic scaled-down Qwen4 GGUF fixture generator for fast CI tests. | `test_qwen4_model_weights` passes; `ReadOnlyBufferManager` schedules synthetic Qwen4 under 100%, 50%, and minimal (1-expert-wave) budgets with zero persistent evictions. |
| **Phase 2** | **N-Gram / PLE Subsystem (Host Fiber + Device Shader)** | `qwen4_ngram`: exact 64-bit hash, 2-token history with EOS/boundary reset, Host mode (`luisa::fiber` parallel + Layer-0 async overlap + pinned staging), Device mode (sharded persistent GPU table + DSL lookup kernel), downstream PLE K/V/gate/dilated-3-conv4 DSL kernels. | `test_qwen4_ngram` passes; Host-fiber and Device-shader outputs match FP64 oracle and each other on `dx`, `vk`, `cuda` (BF16/Q8_0/Q5_1/IQ4_NL). |
| **Phase 3** | **Portable Luisa DSL Operators (DX / VK / CUDA)** | `qwen4_dsl_ops`, `qwen4_qsa_cache`, `qwen4_state`: all HC, GDN (sigmoid gate), QSA (indexer + chunked top-512 + sparse GQA), MoE (router, grouping, offload-aware SwiGLU, shared expert), untied LM head, and sampler DSL kernels + FP64 CPU oracles. | `test_qwen4_ops_dsl` passes on **`dx`**, **`vk`**, and **`cuda`** with zero validation errors (including Vulkan validation layers). |
| **Phase 4** | **End-to-End `Qwen4Engine` + Offload Integration** | `qwen4_engine`, `qwen4_tokenizer`, `example_qwen4`: full 40-layer prefill/chunked-prefill/decode pipeline, Layer-0/fiber overlap, MoE `prepare()`/`ScopedPin`/wave execution, CLI switches (`--backend`, `--kernel-mode`, `--ngram-mode`, `--vram-budget`, `--ple`). | `test_qwen4_offload_e2e` passes on `dx`, `vk`, `cuda`; chunked prefill (chunk 1/4/16/64) matches full prefill; real checkpoint matches Phase-0 golden logits within BF16 tolerance. |
| **Phase 5** | **MTP Speculative Decoding (Toggleable)** | `qwen4_mtp`: `enable_mtp` toggle (zero cost when off), 4-stream hidden capture, MTP QSA+MoE draft block, multi-step draft & verify pass, complete transactional rollback for GDN/QSA/PLE/MTP caches. | `test_qwen4_mtp` passes on `dx`, `vk`, `cuda`: greedy output matches non-MTP token-for-token; partial/zero/full acceptance & QSA/PLE boundary rollbacks verified. |
| **Phase 6** | **CUDA Native NVRTC Mode** | `qwen4_nvrtc_ops`, `qwen4_nvrtc_kernels.h`, `qwen4_backend_ops.h`: complete NVRTC kernel suite (tensor-core prefill/MoE GEMM, multi-row decode GEMV, QSA indexer+sparse FA2, GDN WY/UT & decode, fused HC/PLE, device N-gram) with strict DSL ABI parity. | `test_qwen4_nvrtc` passes on `cuda` (differential parity vs DSL & FP64 oracle); clean fail-closed behavior on `dx`/`vk`; measured speedup over DSL on `benchmark_qwen4`. |
| **Phase 7** | **Compile-Time Benchmark & Memory/Time Profiling** | `qwen4_benchmark`, `QWEN4_ENABLE_BENCHMARK` build flag, instrumentation stubs at every bottleneck, VRAM/host-RAM sampling, CSV/JSON/Chrome-Trace exporters, `benchmark_qwen4` executable. | Verified zero overhead when `QWEN4_ENABLE_BENCHMARK=0`; complete bottleneck & memory attribution reports generated for both DSL (DX/VK/CUDA) and CUDA NVRTC modes, with/without offload pressure and MTP. |
| **Phase 8** | **Future Optimization Execution** | Incremental adoption of tracks in [`06-future-optimization-roadmap.md`](06-future-optimization-roadmap.md) driven strictly by Phase-7 bottleneck data. | Each optimization requires an A/B benchmark win + full cross-backend accuracy regression pass. |

---

## 6. Global Engineering Constraints (Inherited from `AGENTS.md` & Skills)

1. **C++23, no RTTI, no exceptions** in all `src\qwen\qwen4\*` library code; use `Result<T>` / `Status` fail-closed error propagation and `luisa::` STL containers + `luisa::allocate_with_allocator` with matched deleters where allocating heap objects across boundaries.
2. **No silent fallbacks**: if `--kernel-mode cuda-nvrtc` is requested on `dx`/`vk`, or `--ngram-mode device` exceeds VRAM, or sparse buffer support is absent with MoE offloading enabled, fail closed with an explicit actionable `Status` diagnostic.
3. **Host-pointer & stream-lifetime discipline**: all `copy_from`/`copy_to` staging buffers are class members or stream-callback-retained; `ReadOnlyBufferManager` views are never cached across `prepare()`/`evict()` calls; destruction synchronizes and retires resources safely.
4. **Build system SSOT**: register new targets only in `scripts\gallery_targets.json` and regenerate with `python scripts/gen_build.py`; never hand-edit generated `CMakeLists.txt` / `xmake.lua` drift.
5. **Deterministic testing**: fixed SplitMix64 seeds, deterministic router tie-breaking (lowest expert index), deterministic `ReadOnlyBufferManager` planning, and synthetic small-geometry Qwen4 fixtures so CI can test the full 40-layer/MoE/QSA/PLE/MTP logic on 4–8 GiB GPUs without requiring the 106 GiB checkpoint.
