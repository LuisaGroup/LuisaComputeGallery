# Plan 06 — Rule 6: Future Optimization Roadmap

> **Rule 6 Mandate**: *"design plan for future more optimization."*

Every optimization below is strictly **post-MVP**, gated behind explicit capability checks (`QwenBackendCaps` in `src\qwen\qwen\caps.h`) and CLI flags, and must pass the **A/B Verification Gate**: (1) numerical equivalence within documented tolerance against the FP64 oracle and baseline DSL engine across all supported backends, AND (2) measured net win on `benchmark_qwen4` + end-to-end `QWEN4_ENABLE_BENCHMARK` reports.

---

## Track A — Weight Offload & PCIe / SSD I/O Pipeline (Highest Impact Under Tight VRAM)

In the MVP (Plan 01), `ReadOnlyBufferManager` operates synchronously on a single stream (`_stream.synchronize()` before unmapping evicted pages, and `prepare()` runs after the current layer's router finishes). Under tight VRAM (8–16 GiB), MoE eviction sync + H2D upload will be the #1 decode bottleneck.

### A1. Dual-Stream Async Prefetch + Ring-Fenced Deferred Unmap
- **Mechanism**: Add a dedicated `StreamTag::COPY` stream + `compute::TimelineEvent` pair to `ReadOnlyBufferManager` (non-breaking opt-in mode):
  1. **Eliminate `_stream.synchronize()` on eviction**: Track each resident unit's `last_compute_fence` value signaled on `compute_stream`. Only wait on `TimelineEvent` if a victim's `last_compute_fence` hasn't completed yet (almost always already retired 30+ layers ago → **0 host stall!**).
  2. **Overlap Layer `l` Shared Expert / Compute with Layer `l` Expert Upload**: Kick off H2D copy of missing routed experts on `copy_stream` immediately after routing while `compute_stream` runs the persistent Shared Expert + already-resident routed experts, then synchronize with a GPU-side `compute_stream << copy_done_event.wait(fence)` (zero CPU stall!).
  3. **Predictive Cross-Layer Expert Prefetching**: Use a lightweight host predictor (or run Layer `l+1` router speculatively on the residual proxy / cross-layer expert co-activation table) to prefetch predicted Layer `l+1` routed experts on `copy_stream` while `compute_stream` executes Layer `l`!

### A2. Zero-Copy Mmap-Backed Host Storage & DirectStorage (`DStorageExt`)
- **Problem**: `ReadOnlyBufferManager` currently copies/owns `luisa::vector<std::byte> host_data` (60 GiB BF16 / 31 GiB Q8_0 in host RAM).
- **Optimization**:
  1. Extend `ReadOnlyBufferRequest` with an optional non-owning `luisa::span<const std::byte>` / mmap-slice backing view (backed by `GgufReader`'s read-only OS mapping), cutting host RAM overhead for BF16 routed experts to demand-paged OS cache!
  2. On Windows DX12 / CUDA where `DStorageExt` (`<luisa/backends/ext/dstorage_ext.hpp>`) is available, stream cold expert blobs directly from NVMe SSD → GPU sparse pages with optional GPU decompression (`GDeflate`), bypassing CPU bounce copies entirely!

### A3. Expert-Residency-Aware Scheduling & Pinning
- Automatically **schedule-pin** (`pinned = true` in `ReadOnlyBufferRequest`) the globally hottest `P%` of experts across all 40 layers (identified via offline calibration or runtime EMA histogram) so heavy-tailed Zipfian experts never churn, and reserve the remaining sparse pool as a fast LRU ring for tail experts.

---

## Track B — Weight & State Quantization Evolution (VRAM Residency Multiplier)

| Optimization | Memory Impact | Expected Win | Verification Requirement |
|---|---|---|---|
| **B1. W4A16 / AWQ / GPTQ Routed Experts** | Routed MoE drops **60 GiB → ~16 GiB** (~3.7× smaller!) | **Fits 100% of Qwen4 routed experts in 24 GiB VRAM** (zero offload!) and triples resident hit rate on 8–16 GiB GPUs. Reuse & generalize `src\qwen\qwen\w4_pack.{h,cpp}` + `w4_importance.{h,cpp}`! | Per-layer activation-weighted importance calibration; perplexity & golden-logit check. |
| **B2. FP4 (NVFP4 / MXFP4) Routed Experts (Blackwell `sm_120+`)** | Routed MoE drops to **~15.5 GiB** with native hardware tensor-core decode | 2× higher tensor-core throughput on `sm_120` via NVRTC FP4 `mma` | Dedicated accuracy & Blackwell capability gate. |
| **B3. FP8 / INT8 Main QSA KV + FP8 Compressed Index Keys** | Cuts QSA cache from **20.6–23.1 KiB/tok → ~10.5 KiB/tok** (halves 1M-context KV from ~23 GiB → ~11 GiB) | 2× longer context in VRAM + 2× faster indexer block scan! Reuse existing `QwenKvDType::fp8_e4m3` blocked64 allocator! | Long-context needle-in-a-haystack + indexer top-512 recall validation. |
| **B4. Mixed-Precision GDN State Evaluation** | Evaluates BF16 vs FP32 GDN recurrent state (60 MiB → 30 MiB) | 2× lower GDN decode state bandwidth (30 layers × 2 MiB = 60 MiB/token read+write!). Only adopt if long-context recurrence drift stays within strict threshold (per `qwen_doc` guidance!). | 32K+ token drift test against FP32 state oracle. |

---

## Track C — CUDA Advanced Hardware Accelerators (Beyond MVP NVRTC)

1. **C1. CUDA Static Graphs & Conditional WHILE Graphs (`CudaGraphExt` + `cuda_graph_while.{h,cpp}`)**:
   - When 100% of MoE experts are resident (e.g., W4A16 on 24 GiB, FP8/Q8_0 on 48 GiB), eliminate host routing sync + CPU launch overhead entirely by capturing the full 40-layer decode loop into a **device-driven CUDA Graph** (using device-side expert pointer indirection inside `ReadOnlyBufferManager`'s persistent/fully-resident sparse arenas)!
   - Even under partial offload: capture the **non-MoE persistent segments** (HC + GDN/QSA + Router + Shared Expert) as per-layer static subgraphs replayed around the dynamic MoE wave!
2. **C2. Marlin-Style NVRTC W4A16 / FP8 Grouped-MoE Megakernels**:
   - Fuse `W_gate_up` + `SiLU` + `W_down` + weighted scatter-add for small-M (`M = 1..8`) into a single persistent-CTA megakernel with multi-stage `cp.async` pipelining (`sm_80+`), keeping the 512-wide intermediate vector strictly in registers/shared memory (zero global round-trips!).
3. **C3. Hopper / Blackwell Programmatic Dependent Launch (`CUDAPdlStreamExt`, `sm_90+`)**:
   - Overlap tail epilogue of HC pre-mix with head prologue of GDN/QSA projections, and overlap Router top-8 epilogue with Shared Expert prologue via `grid_dependency_synchronize()` (gated on `caps.cuda_pdl`).
4. **C4. Native CUDA Tile Exploration (`sm_90+`)**:
   - Re-evaluate `tile::mma` FP8/BF16 prefill GEMM on `sm_90+` (where masked FP8 tile loads are supported, unlike `sm_89` noted in `AGENTS.md`), strictly opt-in behind A/B benchmarks.

---

## Track D — Vulkan & DirectX 12 Hardware Accelerators

To bring `vk` and `dx` much closer to CUDA performance while preserving the portable DSL baseline:

1. **D1. Vulkan Cooperative Matrix (`VK_KHR_cooperative_matrix`) & Integer Dot (`dot4x8`)**:
   - Generalize existing `src\qwen\qwen\vk_coopmat_gemm.{h,cpp}` and `vk_coopmat_attn.{h,cpp}` to Qwen4 shapes (dense prefill GEMM, grouped MoE prefill GEMM, QSA sparse attention, and Q8_0 `dot4x8` DP4A kernels), gated on `caps.vk_coopmat_enabled` and `caps.vk_integer_dot_product`.
2. **D2. Vulkan Split Barriers (`VK_EXT_shader_split_barrier`) & Replay Graphs (`VulkanReplayExt`)**:
   - Use `split_barrier_arrive()` / `split_barrier_wait()` in double-buffered shared-memory GEMM and QSA indexer tiles (gated on `caps.split_barrier_enabled`, keeping `sync_block()` fallback arm).
   - Use `VulkanReplayExt` for full-resident decode replay (mirroring CUDA static graphs).
3. **D3. DirectX 12 Native HLSL/DXIL Compute Shaders (`NativeShaderExt`, `NativeShaderLanguage::HLSL`)**:
   - Add hand-tuned HLSL SM 6.6+ `[WaveSize(32)]` / `WaveReadLaneAt` / `dot4add_i8packed` / `dot2add` kernels for decode GEMV, fused MoE SwiGLU, and QSA indexer scoring — plus SM 6.9 Cooperative Vectors once hardware/driver support stabilizes (gated by numeric probe per `lc_optimize` skill).

---

## Track E — Operator Fusion, Continuous Batching & MTP Algorithmic Upgrades

1. **E1. Lazy Pending-Residual Hyper-Connection Fusion**:
   - Fuse `hc_post_inject` of sub-block `k` directly into `hc_branch_rmsnorm` of sub-block `k + 1` (carrying pending `(X, y, inj)` in registers without writing/reading `[T, 8192]` twice!), materializing `X` only before Layer 1 PLE addition and MTP hidden capture. Saves **~160 full `[T, 8192]` memory passes per token**!
2. **E2. Fused HC Pre-Mix + Projection & Merged Projection Packs**:
   - Generalize `src\qwen\qwen\projection_pack.{h,cpp}` to offline-merge GDN `[Q|K|V|Z|a|b]` (`12,352`), QSA `[Q_gate|K|V|Idx_QK]` (`9,856`), and PLE `[K|V]` (`10,240`) into single contiguous persistent buffers (zero duplicate storage, 4× fewer GEMV/GEMM launches!).
3. **E3. Multi-Sequence Continuous Batching (`B > 1`)**:
   - Batch `B` concurrent sequences through MoE together: even at `B = 8..32`, tokens share routed experts dramatically, turning bandwidth-bound MoE GEMV into compute-efficient grouped GEMM and amortizing every offloaded PCIe expert upload across `B` users!
4. **E4. Next-Gen MTP Optimizations**:
   - **Incremental MTP QSA Cache**: Keep MTP's 1-layer QSA KV & compressed index cache incremental across rounds (eliminating full prefix rebuild).
   - **Adaptive Draft Depth Controller**: Dynamically adjust `draft_depth ∈ [0, K_max]` from EMA of acceptance rate (automatically skips drafting on high-entropy / low-acceptance stretches where verify overhead outweighs gain!).
   - **Tree-Structured Speculative Verification** (Medusa/EAGLE-style top-branch trees) to raise accepted tokens/round under high-temperature sampling.
   - **Validated Target-QSA Selection Reuse**: If mathematical & empirical validation against the vLLM reference proves MTP can reuse target-aligned top-512 QSA block indices, skip the redundant MTP indexer scan at long context.

---

## Track F — N-Gram (PLE / Engram) High-Throughput Optimizations

1. **F1. Zipfian Hot-Row Cache (Host RAM & Optional Tiny VRAM Tier)**:
   - Natural language bigram/trigram frequencies follow a steep Zipf distribution: caching the top `256K–1M` hot rows (`~18–256 MiB`) in an open-addressed lock-free/sharded LRU cache (or tiny persistent VRAM cache checked before host fallback) captures the majority of lookups, eliminating random SSD page faults in cold-mmap host mode!
2. **F2. Prefill Batch Deduplication & Page-Aligned I/O Coalescing**:
   - During long prefill (`T = 512..4096`), sort/deduplicate the `16 × T` requested `row_id`s inside `luisa::fiber` workers so repeated n-grams are fetched & dequantized once, and adjacent rows on the same 4 KiB OS page are read sequentially!
3. **F3. Explicit SIMD (AVX2 / AVX-512) Host Row Dequantization**:
   - Vectorize `BF16`, `Q8_0`, `Q5_1`, and `IQ4_NL` (`vpshufb` 16-entry LUT lookup!) 128-value row dequantization inside `luisa::fiber` workers for 4–8× faster prefill host lookup.
4. **F4. Speculative N-Gram Prefetch for MTP Draft Tokens**:
   - Trigger `luisa::fiber::async_parallel` lookup for the drafted token sequence `[pending, d_1..d_k]` immediately as each draft token is emitted so all `k+1` verify n-gram rows are already in pinned staging before target verify even starts!

---

## Track G — Scaling to Native 1M Context & Multimodal Vision Support

1. **G1. 1M-Context Paged QSA KV + Cold-Block Offload**:
   - At 1M tokens, QSA main KV + compressed index keys total **20.625 GiB (BF16)** or **~10.5 GiB (FP8)**. Support hierarchical two-level QSA indexer pruning + host-RAM paging of cold main KV blocks (since sparse main attention only touches ≤ 2,051 tokens/step, cold KV pages can be prefetched on demand by selected block IDs!).
2. **G2. Vision & Video Tower (`Qwen4VisionEncoder`)**:
   - Implement the documented 27-layer noncausal ViT (`H=1152`, `16` heads × `72`, biased QKV/O, `4304` `gelu_pytorch_tanh` MLP, axial 2D RoPE, 3D RGB patch conv `[2, 16, 16]`, `48×48` learned pos emb with `align_corners=True` bilinear resample, `2×2` spatial merge → `2048`), scatter visual embeddings into media positions, and activate full 3-axis interleaved MRoPE `[11, 11, 10]` + `rope_deltas` persistence across chunk/cache boundaries.

---

## Priority Matrix (Recommended Execution Order After Phase 7)

| Priority | Track Item | Effort | Expected Impact |
|---:|---|---|---|
| **P0** | **A1** (Dual-stream async MoE prefetch + deferred unmap) | Medium | **2–4× faster decode** under VRAM-constrained offload |
| **P0** | **B1** (W4A16 routed MoE experts + `w4_pack` reuse) | Medium | **3.7× more resident experts**; zero offload on 24 GiB GPUs! |
| **P1** | **E1 + E2** (Lazy HC residual fusion + merged projection packs) | Low–Med | Removes ~160 `[T, 8192]` memory passes & 4× fewer dense launches |
| **P1** | **C1 + C2** (CUDA Graphs + Marlin fused MoE megakernel) | High | Peak single-stream CUDA decode throughput |
| **P1** | **F1 + F2 + F3** (N-gram hot-row cache + dedup + AVX2 dequant) | Low–Med | Eliminates SSD page-fault jitter & accelerates long-prompt prefill |
| **P2** | **D1 + D2 + D3** (VK CoopMat/SplitBarrier + DX12 HLSL native) | High | Major DX12 & Vulkan throughput uplift |
| **P2** | **B3 + E3 + E4** (FP8 QSA KV, continuous batching, adaptive MTP) | Medium | Long-context capacity & multi-user serving throughput |
| **P3** | **A2 + C3 + G1 + G2** (Mmap/DirectStorage, PDL, 1M KV offload, Vision) | High | Full 1M-context multimodal production parity |
