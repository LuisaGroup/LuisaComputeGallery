# Plan 05 — Rule 5: Compile-Time Macro Benchmark & Memory/Time Profiling System

> **Rule 5 Mandate**: *"with a macro switch on, add time cost and memory cost profile stub at every bottleneck."*

---

## 1. Compile-Time Macro Switch & Zero-Overhead Contract (`qwen4_benchmark.{h,cpp}`)

Modeled directly on the proven zero-overhead static-macro design in `src\qwen\train\profile.h` (`QWEN_TRAIN_ENABLE_PROFILE`) combined with `src\qwen\qwen\benchmark.h` (`QwenCommandBatch`).

### 1.1 Build Integration
- Add boolean build option `qwen4_benchmark` (default `false`) in `scripts\gallery_targets.json` (and `xmake.lua` / `CMakeLists.txt` via `gen_build.py`):
  - When `qwen4_benchmark=true`: defines `QWEN4_ENABLE_BENCHMARK=1` on `lc-example-qwen4`, `example_qwen4`, and `benchmark_qwen4`.
  - Optional secondary macro `QWEN4_ENABLE_NVTX` (default `0`) emits NVTX range markers around every bottleneck for Nsight Systems correlation.
- **Zero-Overhead Guarantee when `QWEN4_ENABLE_BENCHMARK == 0`**:
  - Header includes zero clock/filesystem/vector profiling headers.
  - `NoopBenchContext` is an empty struct (`static_assert(sizeof(NoopBenchContext) <= 1)`), stored with `[[no_unique_address]]`.
  - Every `QWEN4_BENCH_*` macro expands to `((void)0)` or bare `(batch) << (cmd_expr)` — **0 extra instructions, 0 memory allocations, 0 synchronization points**.

### 1.2 Macro API Surface

```cpp
#ifndef QWEN4_ENABLE_BENCHMARK
#define QWEN4_ENABLE_BENCHMARK 0
#endif

// Context ownership & lifecycle
QWEN4_BENCH_DECLARE_CTX(member_name)
QWEN4_BENCH_INIT_CTX(ctx, mode, capacities...)

// Phase & step brackets (prefill, decode, mtp_draft, mtp_verify, mtp_rollback, startup)
QWEN4_BENCH_PHASE_BEGIN(ctx, phase, step_idx, token_count)
QWEN4_BENCH_PHASE_END(ctx)

// Host wall scopes (router decode, expert wave planning, tokenizer, sampler, etc.)
QWEN4_BENCH_HOST_SCOPE(ctx, tag, layer)

// Fiber multi-threaded N-gram lookup scope (captures worker dispatch, fiber wall, join wait stall)
QWEN4_BENCH_FIBER_SCOPE(ctx, tag, token_count, row_count, worker_count)

// GPU command dispatch (tracks host record_ms, optional sync_per_kernel submit_sync_ms, modeled FLOPs & bytes)
QWEN4_BENCH_GPU_DISPATCH(ctx, batch, tag, layer, flops, bytes, cmd_expr)

// ReadOnlyBufferManager MoE offload event (hits, misses, evicted_units, map_ms, unmap_sync_ms, upload_bytes, upload_ms)
QWEN4_BENCH_OFFLOAD_SAMPLE(ctx, layer, is_mtp, wave_idx, hits, misses, evictions, upload_bytes, prepare_ms)

// Memory cost watermark snapshot (VRAM breakdown + Host RAM breakdown)
QWEN4_BENCH_MEM_SAMPLE(ctx, tag, layer, mem_snapshot)

// MTP speculation round summary (draft_depth, accepted, draft_ms, verify_ms, rollback_ms, replay_ms)
QWEN4_BENCH_MTP_ROUND(ctx, round_idx, draft_depth, accepted, draft_ms, verify_ms, rollback_ms)
```

---

## 2. Complete Bottleneck Instrumentation Map

Every known and potential bottleneck in Qwen4-35B-A3B has BOTH a **time-cost stub** and a **memory-cost stub**:

| # | Bottleneck Category | Exact Insertion Point | Time-Cost Metrics | Memory / Traffic Metrics |
|---|---|---|---|---|
| **B1** | **Startup & Weight Scheduling** | `Qwen4Model::load()`, `Qwen4WeightStore::create()`, `ReadOnlyBufferManager::schedule()`, NVRTC/DSL JIT compile | GGUF open/validate ms, persistent upload ms, sparse pre-alloc ms, DSL vs NVRTC JIT ms | Persistent VRAM, initial sparse resident VRAM, retained offload host RAM, free heaps |
| **B2** | **Input Embedding + 4-Stream Replicate** | `embed_replicate4` | Record + kernel ms | `[T, 8192]` write bytes |
| **B3** | **N-Gram / PLE Lookup (Host Fiber)** | `Qwen4HostNgramProvider::launch_async_lookup()` + Layer-1 `counter.wait()` + H2D upload | Hash ms, fiber parallel gather/dequant ms, **Layer-1 wait-stall ms** (proves Layer-0 overlap!), pinned H2D upload ms | Host mmap/RAM table bytes, logical gathered bytes (`16×T×row_bytes`), pinned staging bytes, H2D bytes (`T×8 KiB`) |
| **B4** | **N-Gram / PLE Lookup (Device Shader)** | `ple_ngram_lookup_device` dispatch | Record + kernel ms | Sharded persistent GPU table VRAM, global gather bytes |
| **B5** | **PLE Projection, Gating & Dilated-3 Conv4** | Layer 1 PLE K/V proj, branch norm/gate, dilation-3 conv4 + residual add | Per-op record + kernel ms | PLE conv ring VRAM (`144 KiB`), K/V intermediate bytes, FLOPs |
| **B6** | **4-Stream Hyper-Connections (×81)** | Attn HC pre-mix/post-inject, MoE HC pre-mix/post-inject, Final HC mixer | Per-layer record + kernel ms (highlights 8192-wide bandwidth cost!) | `[T, 8192]` read/write traffic, FLOPs |
| **B7** | **Gated DeltaNet (×30 Layers)** | QKVZ/a/b proj, conv4+SiLU+L2norm, gates, WY/UT chunk-64 vs decode recurrence, sigmoid gated RMSNorm, O-proj | Separate time per sub-op (isolates recurrence vs projections!) | GDN FP32 state VRAM (`60 MiB`), conv4 ring (`1.41 MiB`), FLOPs & memory bytes |
| **B8** | **QSA Indexer & Top-512 Selection (×10 Layers)** | QKV+idx proj, QK norm+MRoPE, 4-tok group compression, **indexer block scoring**, **top-512 selection** | Isolates linear-in-context indexer scan cost vs fixed-cost main attention! | Compressed index K VRAM, raw tail bytes, query-chunk selection scratch (`Q_chunk × 8,208 B`), scored blocks count |
| **B9** | **QSA Sparse Main Attention (×10 Layers)** | KV append, sparse GQA attention (≤2051 keys) + `sigmoid(gate)`, O-proj | Record + kernel ms, effective KV bandwidth GB/s | `QwenKvCacheAllocator` virtual vs committed VRAM, active selected keys/token |
| **B10** | **MoE Router & Token Permutation (×40 Layers)** | Router GEMV/GEMM + softmax + top-8, D2H routing download, host wave/token-permutation build | Router GPU ms, **D2H routing sync stall ms**, host grouping ms | D2H routing bytes, permutation table bytes, unique active experts per layer (`|U|`) |
| **B11** | **MoE Weight Offload (`ReadOnlyBufferManager`)** | `Qwen4WeightStore::acquire_expert_wave()` (per layer, per wave) | **`prepare()` wall ms**, **eviction `_stream.synchronize()` stall ms**, tile map/unmap ms, **PCIe H2D expert upload ms** | **Cache hit count / miss count / hit rate %**, evictions, reloads, wave count, **resident sparse VRAM**, **free-heap VRAM**, cumulative H2D upload GB |
| **B12** | **MoE Routed & Shared Expert Compute (×40 Layers)** | Shared expert + sigmoid gate, routed SwiGLU (`gate_up` + `down` per wave), 8-slot weighted reduction | Shared vs routed kernel ms, effective HBM GB/s (decode) & TFLOP/s (prefill) | Expert weight bytes read from HBM, FLOPs, wave activation scratch |
| **B13** | **Untied LM Head & Sampler** | `lm_head` (`[M, 2048] × [248320, 2048]`), host/device sampler, logits/token D2H | LM head ms (248k vocab!), sampler ms, D2H ms | LM head weight traffic (`~1 GiB BF16`!), logits staging bytes |
| **B14** | **MTP Speculative Decoding** | Draft loop (`K` steps), Target verify (`K+1`), `qwen_speculative_accept`, **Snapshot & Rollback + Replay** | Draft ms, verify ms, accept host ms, snapshot D2D ms, restore+replay ms | Acceptance rate (`mean a / K`), tokens/round (`1 + mean a`), net tok/s speedup vs MTP-off, snapshot VRAM (`~61.6 MiB`) |

---

## 3. Memory Cost Accounting (`Qwen4MemSnapshot`)

At every phase boundary (startup, post-schedule, post-prefill, per-N-decode-steps, peak-wave-eviction, post-MTP-round, teardown), `QWEN4_BENCH_MEM_SAMPLE` populates a deterministic, zero-guesswork memory snapshot:

```cpp
struct Qwen4MemSnapshot {
    // ---- Device VRAM Breakdown (bytes) ----
    uint64_t vram_persistent_weights{0u};   // ReadOnlyBufferStats::persistent_bytes
    uint64_t vram_offload_resident{0u};     // ReadOnlyBufferStats::resident_bytes - persistent_bytes
    uint64_t vram_offload_free_heaps{0u};   // free_heap_count * page_size_bytes (still allocated on GPU!)
    uint64_t vram_ngram_device{0u};         // 0 in host mode; sum of persistent shards in device mode
    uint64_t vram_qsa_kv_committed{0u};     // QwenKvCacheAllocator committed bytes
    uint64_t vram_qsa_indexer{0u};          // compressed_k + raw_tail + selection chunk scratch
    uint64_t vram_gdn_state{0u};            // 60 MiB recurrent + 1.41 MiB conv4
    uint64_t vram_ple_state{0u};            // 144 KiB dilated-3 conv4 ring
    uint64_t vram_activations{0u};          // working activation arenas + MoE wave scratch
    uint64_t vram_mtp_state{0u};            // 0 when MTP off; hidden history + D2D rollback snapshots + MTP QSA cache
    uint64_t vram_total_tracked{0u};        // exact sum of all tracked device allocations
    uint64_t vram_peak_tracked{0u};         // high-water mark across session
    uint64_t vram_backend_free{0u};         // device.query("free_memory") when available (0 if unqueryable)
    uint64_t vram_backend_total{0u};        // device.query("total_memory") when available

    // ---- Host RAM Breakdown (bytes) ----
    uint64_t host_offload_weights{0u};      // retained host copies in ReadOnlyBufferManager
    uint64_t host_ngram_table{0u};          // mapped or RAM-resident Engram table size (0 in device mode)
    uint64_t host_pinned_staging{0u};       // PinnedMemoryExt buffers (PLE H2D + logits/routing D2H)
    uint64_t host_workspace{0u};            // tokenizer, routing/wave tables, benchmark ring buffers
    uint64_t host_process_rss{0u};          // OS working set (GetProcessMemoryInfo on Windows)
    uint64_t host_peak_rss{0u};             // OS peak working set
};
```

> **Honest Accounting Rule** (inherited from `read_only_buffer_manager.h`): `vram_offload_free_heaps` is explicitly tracked alongside `vram_offload_resident` because recycled heaps remain allocated until `trim_free_heaps()` or `reset()`!

---

## 4. Timing Modes & Export Formats

### 4.1 Honest Timing Modes (CLI: `--bench-mode async|sync-kernel`)
1. **`async_phase` (default when `QWEN4_ENABLE_BENCHMARK=1`)**:
   - Measures real end-to-end phase wall times (TTFT, prefill tok/s, decode TPOT/tok/s, Layer-0/fiber overlap stall, MoE `prepare()`/H2D stall, MTP net tok/s) without adding artificial per-kernel sync bubbles!
   - Records host `record_ms` per kernel and leaves `gpu_ms = 0` so host-record time is **never** mislabeled as GPU execution time.
2. **`sync_per_kernel` (bottleneck breakdown mode)**:
   - Commits and synchronizes after each GPU dispatch (just like `QwenCommandBatch` benchmark mode & `train/profile.h`) to obtain per-operator `submit_sync_ms` breakdowns, effective GB/s, and effective TFLOP/s.
   - Explicitly marks output reports as `"timing_mode": "sync_per_kernel_host_wall"` and never sums serialized samples as normal-mode throughput.

### 4.2 Export Artifacts
- **Console Roofline Summary**: Top-15 bottlenecks by % time, MoE cache hit rate & total PCIe GB transferred, N-gram overlap stall %, MTP acceptance rate, and VRAM/Host-RAM breakdown table.
- **`steps.csv` & `kernels.csv`**: Raw machine-readable samples for automated regression tracking.
- **`memory.csv`**: Time-series `Qwen4MemSnapshot` samples (enables zero-drift VRAM plateau assertions across long decode runs!).
- **`summary.json`**: Complete metadata (`backend`, `kernel_mode`, `ngram_mode`, `weight_format`, `vram_budget`, `enable_mtp`, `draft_depth`, `QwenBackendCaps`) + aggregated metrics.
- **`trace.json` (Chrome Trace / Perfetto)**: Multi-track timeline showing:
  - Track 0: Main Host Thread (command recording, routing, `ReadOnlyBufferManager::prepare()`, eviction syncs)
  - Track 1: `luisa::fiber` N-Gram Workers (visually proving overlap with Layer 0!)
  - Track 2: GPU Stream Dispatches (color-coded by HC / PLE / GDN / QSA / MoE / LM-Head / MTP)
  - Counter Tracks: Resident Sparse VRAM, MoE Cache Hit Rate, Process RSS.

---

## 5. Standalone Microbenchmark Target (`tests\benchmark\benchmark_qwen4.cpp`)

A dedicated cache-resistant microbenchmark executable (modeled on `benchmark_qwen_decode.cpp`) measuring isolated bottlenecks before full-model runs:
1. **DSL vs CUDA NVRTC A/B Matrix**: HC mix/inject, GDN chunk-64 & decode, QSA indexer (at context 4K / 32K / 128K / 256K) + sparse attention, MoE grouped prefill & multi-row `M = 1, 2, 4, 8` decode, untied LM head — across `dx`, `vk`, `cuda` (DSL) and `cuda` (NVRTC).
2. **MoE Offload Sweep**: `ReadOnlyBufferManager` throughput across page sizes (`2 / 4 / 6 / 8 MiB`), hit rates (`0% / 25% / 50% / 75% / 100%`), and formats (`BF16 / FP8 / Q8_0 / W4A16`) measuring effective PCIe GB/s and eviction sync penalty.
3. **N-Gram Host Fiber vs Device Shader Sweep**: Throughput and latency at `T = 1, 4, 16, 64, 256` across `BF16 / Q8_0 / Q5_1 / IQ4_NL`, `fiber_workers = 1, 2, 4, 8`, mmap-cold vs RAM-hot vs GPU device shader.
4. **Zero-Overhead Verification**: Automated check comparing `QWEN4_ENABLE_BENCHMARK=0` vs `QWEN4_ENABLE_BENCHMARK=1` (async mode) confirming `< 1%` overhead in async mode and exact `sizeof(NoopBenchContext) == 1` when off.
