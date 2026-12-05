# Plan 01 — Model Contract, Checkpoint Loading & Rule 1: `ReadOnlyBufferManager` Weight Offload

> **Rule 1 Mandate**: *"consider lack of GPU memory, use `src\qwen\qwen\read_only_buffer_manager.h` to manage weight. note that only MoE is offloadable, other layer must be persistent."*

---

## 1. Model Contract & Geometry (`qwen4_common.h`, `qwen4_model.h`)

### 1.1 `Qwen4Geometry` (Canonical Defaults + Synthetic Override for Testing)

Unlike `Qwen35Geometry` (which hard-locks 426 tensors), `Qwen4Geometry` stores the exact Qwen4-35B-A3B defaults while permitting scaled-down valid geometries for unit/integration fixtures (keeping the exact same hybrid equations, 4-stream HC, QSA, MoE, PLE, and MTP structure):

```cpp
struct Qwen4Geometry {
    uint32_t hidden_size{2048u};
    uint32_t residual_streams{4u};            // C = 4, branch-major [T, 4, 2048] -> [T, 8192]
    uint32_t hc_bottleneck{256u};             // W_down: 8192 -> 256, W_up: 256 -> 8192
    uint32_t num_layers{40u};                 // 10 * (3 GDN + 1 QSA)
    uint32_t qsa_interval{4u};                // 0-based layers 3, 7, 11, ..., 39
    uint32_t ple_layer{1u};                   // 0-based layer 1 (1-based layer 2)
    uint32_t vocab_size{248320u};             // untied token_embd & lm_head
    uint32_t max_context_native{1048576u};
    float    rms_eps{1e-6f};

    // Gated DeltaNet (30 layers)
    uint32_t gdn_qk_heads{16u};
    uint32_t gdn_v_heads{32u};                // 2 consecutive V heads per Q/K head
    uint32_t gdn_head_dim{128u};
    uint32_t gdn_conv_kernel{4u};             // 8192 channels, history = 3

    // Qwen Sparse Attention (10 layers)
    uint32_t qsa_q_heads{16u};
    uint32_t qsa_kv_heads{2u};                // GQA ratio = 8
    uint32_t qsa_head_dim{256u};              // Q proj = 8192 (16 * (256 Q + 256 gate))
    uint32_t qsa_rope_dims{64u};              // partial_rotary_factor = 0.25
    float    qsa_rope_theta{10000000.0f};
    uint32_t qsa_mrope_sections[3]{11u, 11u, 10u};
    uint32_t qsa_idx_q_heads{4u};
    uint32_t qsa_idx_head_dim{128u};          // indexer proj = 2048 -> (4+1)*128 = 640
    uint32_t qsa_block_size{4u};              // 4-token raw-key mean-pool group
    uint32_t qsa_top_k_blocks{512u};          // <= 2048 tokens + <= 3 incomplete tail = <= 2051

    // MoE (all 40 layers)
    uint32_t moe_num_experts{256u};
    uint32_t moe_top_k{8u};
    uint32_t moe_intermediate_size{512u};
    uint32_t moe_shared_intermediate_size{512u};

    // PLE / Engram (Layer 1)
    uint32_t ple_bigram_heads{8u};
    uint32_t ple_trigram_heads{8u};
    uint32_t ple_head_dim{128u};              // 16 * 128 = 2048
    uint64_t ple_table_rows{160003584ull};    // padded multiple of 512
    uint32_t ple_conv_kernel{4u};
    uint32_t ple_conv_dilation{3u};           // history = (4-1)*3 = 9 samples/ch

    // MTP (optional 1-layer QSA + MoE)
    bool     has_mtp{false};
};
```

### 1.2 Phase-0 Checkpoint Manifest Verification

Because `qwen_doc\qwen4-35b-a3b-architecture-and-inference-plan.md` notes that the exact safetensors/GGUF key names for HC, QSA indexer, PLE multipliers/primes/offsets, and `mtp.*` (`fc_hidden`, `fc_embedding`) must be captured from the pinned checkpoint/GGUF, Phase 0 MUST produce a frozen `qwen4_tensor_map` validated by `Qwen4Model::load()`:

- **Strict validation (fail-closed)**:
  - Verify exact tensor presence, rank, dimensions, and dtype for all 40 trunk layers (plus `mtp.*` only when `enable_mtp == true`).
  - Explicitly reject vision tensors if requested in text-only mode (or ignore them only when explicitly classified as `Qwen4TensorScope::vision` and validated against the manifest, while rejecting multimodal input placeholders at runtime).
  - Never silently tolerate missing `per_layer_token_embd.weight`: require either split file 2 (`-00002-of-00002.gguf`) or explicit `--ple <standalone-table-file>` (which overrides/skips split file 2, matching `qwen_doc\engram\README.md`).

### 1.3 Two-File GGUF Loader Extensions (`gguf.{h,cpp}`)

Existing `GgufReader` already supports read-only OS `mmap` (thread-safe!) + `std::FILE*` fallback, plus `F32`, `BF16`, and `Q8_0`. To support Qwen4-35B-A3B cleanly:

1. **Multi-split GGUF support (`GgufSplitSet`)**:
   - Inspect `split.no` and `split.count` metadata keys across split 1 (`-00001-of-00002.gguf`, trunk + optional MTP) and split 2 (`-00002-of-00002.gguf`, `per_layer_token_embd.weight`).
   - Support `--ple <path>` override: opens standalone `.gguf` / `.gguf_file` for `per_layer_token_embd.weight`, validates tensor name and logical shape `[128, 160003584]` (GGUF ne0=128, ne1=160003584), and skips bundled split 2.
2. **Additional Quantized Codecs**:
   - Add checked `Q5_1` (96 B per 128-value row = 4 × 32-element blocks × 24 B) and `IQ4_NL` (72 B per 128-value row = 4 × 32-element blocks × 18 B) raw-byte reading and reference FP32 dequantization in `gguf.{h,cpp}` / `qwen4_ngram.{h,cpp}` (strictly honoring row width 128 without reblocking!).
   - Keep existing `BF16`, `FP8` (host-converted from BF16 with per-64-K FP32 scales), `Q8_0` (native verbatim int8 + widened FP32 per-32-K scales), and offline `W4A16` pack support (`w4_pack.{h,cpp}` generalized for Qwen4 routed experts!).

---

## 2. Weight Memory Accounting & Residency Split (Rule 1)

### 2.1 Exact Parameter & Byte Breakdown

| Component | Count | Params | BF16 Bytes | FP8 / Q8_0 Bytes | W4A16 Bytes | Residency Class |
|---|---:|---:|---:|---:|---:|---|
| `token_embd` | 1 | 508,559,360 | 0.947 GiB | ~0.49 GiB | ~0.27 GiB | **`Persistent`** |
| `lm_head` (untied) | 1 | 508,559,360 | 0.947 GiB | ~0.49 GiB | ~0.27 GiB | **`Persistent`** |
| Hyper-Connections (80 layer + 1 final) | 81 | ~343.3 M | ~0.640 GiB | ~0.33 GiB | ~0.18 GiB | **`Persistent`** |
| GDN layers (Q/K/V/Z/O/a/b/conv/norm) | 30 | ~1,010.8 M | ~1.883 GiB | ~0.97 GiB | ~0.53 GiB | **`Persistent`** |
| QSA layers (Q+gate/K/V/O/indexer/norms) | 10 | ~285.9 M | ~0.533 GiB | ~0.28 GiB | ~0.15 GiB | **`Persistent`** |
| MoE Routers (`256×2048`) | 40 | 20,971,520 | 0.039 GiB | ~0.02 GiB | ~0.02 GiB | **`Persistent`** |
| MoE Shared Experts (`3×2048×512`) + Gates | 40 | 125,911,040 | 0.235 GiB | ~0.12 GiB | ~0.07 GiB | **`Persistent`** |
| PLE Proj (`2048→8192`, `2048→2048`) + Conv | 1 | ~21.0 M | ~0.039 GiB | ~0.02 GiB | ~0.02 GiB | **`Persistent`** |
| **Subtotal: Trunk Persistent** | — | **~2.82 B** | **~5.26 GiB** | **~2.72 GiB** | **~1.51 GiB** | **`Persistent` (NEVER evicted)** |
| MTP Non-MoE Persistent (when `--mtp`) | 1 | ~50–80 M | ~0.12 GiB | ~0.06 GiB | ~0.04 GiB | **`Persistent` (only if MTP on)** |
| **MoE Routed Experts (Trunk)** | **40 × 256 = 10,240** | **32,212,254,720** | **60.00 GiB** | **~30.94 GiB** | **~16.0–16.9 GiB** | **`Offload` (sparse virtual)** |
| **MoE Routed Experts (MTP, optional)** | **1 × 256 = 256** | **805,306,368** | **1.50 GiB** | **~0.77 GiB** | **~0.40 GiB** | **`Offload` (only if MTP on)** |
| PLE / Engram Table (`160,003,584 × 128`) | 1 | 20,480,458,752 | 40.96 GB (BF16) / 21.76 GB (Q8_0) / 15.36 GB (Q5_1) / 11.52 GB (IQ4_NL) | — | — | **Host RAM/mmap (default)**; or Sharded Persistent GPU in `--ngram-mode device` |

> **Rule 1 Verification**:
> - **Persistent**: Every embedding, LM head, HC module, GDN layer, QSA layer, MoE router, MoE shared expert/gate, PLE projection/conv, and MTP non-MoE layer is explicitly tagged `ReadOnlyBufferType::Persistent`. `ReadOnlyBufferManager` packs them into dense `compute::Buffer<uint32_t>` arenas, uploads them at `schedule()` time, frees their host upload staging via stream callback, and mathematically guarantees they can never be evicted.
> - **Offloadable**: **ONLY** the MoE routed experts (`40 × 256` trunk experts, plus `256` MTP routed experts when MTP is enabled) are tagged `ReadOnlyBufferType::Offload`.

---

## 3. `ReadOnlyBufferManager` Integration Design (`qwen4_weights.{h,cpp}`)

### 3.1 Packing One Routed Expert Into One Contiguous Offload Buffer

Each routed expert `e ∈ [0, 255]` in layer `l ∈ [0, 39]` consists of three matrices:
- `W_gate`: `[512, 2048]` (`1,048,576` weights)
- `W_up`: `[512, 2048]` (`1,048,576` weights)
- `W_down`: `[2048, 512]` (`1,048,576` weights)
- Optional quantization scales (`scales_gate`, `scales_up`, `scales_down`) for FP8 / Q8_0 / W4A16.

**Design choice: Pack all 3 matrices (+ scales) of expert `(l, e)` into ONE named `ReadOnlyBufferRequest` (`"L{l}.E{e}"`) with 256-byte internal sub-offsets.**

```text
Contiguous Expert Blob "L{l}.E{e}" (256-byte aligned sub-regions):
┌───────────────────┬───────────────────┬───────────────────┬─────────────────────┐
│ W_gate_up packed  │ W_down packed     │ scales_gate_up    │ scales_down         │
│ [1024, 2048]      │ [2048, 512]       │ (FP32, if quant)  │ (FP32, if quant)    │
└───────────────────┴───────────────────┴───────────────────┴─────────────────────┘
```

Notice we concatenate `[W_gate; W_up]` into a single `W_gate_up` (`[1024, 2048]`) region right inside the expert blob! Why?
1. **Atomic residency**: An expert is always evaluated with `gate`, `up`, and `down` together. Packing them into 1 `Offload` buffer means 1 `ReadOnlyBufferManager` lookup, 1 `AllocationUnit`, and zero possibility of `W_gate` staying resident while `W_down` gets evicted!
2. **Fused SwiGLU GEMM/GEMV**: Both DSL and NVRTC kernels can launch a single fused `gate_up` projection over `[1024, 2048]` with subviews `view.subview(gate_up_word_offset, gate_up_words)`.
3. **Exact per-expert blob size**:

| Weight Format | `W_gate_up` | `W_down` | Scales (FP32) | Total Expert Blob | Pages @ 2 MiB | Pages @ 4 MiB | Pages @ 8 MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | 4.00 MiB | 2.00 MiB | 0 | **6.00 MiB** | 3 pages | 2 pages (25% pad) | 1 page (25% pad) |
| **FP8 (grp 64)** | 2.00 MiB | 1.00 MiB | 192 KiB | **3.19 MiB** | 2 pages | 1 page (20% pad) | 1 page |
| **Q8_0 (grp 32)** | 2.00 MiB | 1.00 MiB | 384 KiB | **3.38 MiB** | 2 pages | 1 page (16% pad) | 1 page |
| **W4A16 (grp 64)** | 1.00 MiB | 0.50 MiB | 192 KiB | **1.69 MiB** | **1 page** (sub-page!) | **2 experts / 1 page** (`group_id = l`) | **4 experts / 1 page** |

### 3.2 Critical Cross-Backend Constraint: Vulkan `maxMemoryAllocationCount` (`4096`) & Page Size Selection

`read_only_buffer_manager.cpp` allocates **one `SparseBufferHeap` per resident sparse page** (`kCommonVkAllocationLimit = 4096`). If a 24 GiB GPU uses the default 2 MiB page size and allocates 16 GiB for sparse MoE pages, that requires `16 GiB / 2 MiB = 8,192` live heaps — **which exceeds Vulkan's 4096 allocation limit!**

Therefore, `Qwen4WeightStore::compute_schedule_config()` MUST dynamically compute an exact-tile-multiple `page_bytes_hint`:

```cpp
// Goal: keep (max_physical_pages + kv_cache_heaps + safety_margin) <= 3072 on Vulkan,
// while aligning cleanly to expert blob sizes to minimize internal fragmentation.
uint64_t sparse_budget = (max_reserved_bytes > persistent_bytes)
    ? (max_reserved_bytes - persistent_bytes) : 0ull;

uint64_t preferred_page =
    (format == WeightStorage::bf16_packed) ? (6ull << 20) :   // 6 MiB = exact 1 BF16 expert!
    (format == WeightStorage::w4_packed)   ? (2ull << 20) :   // 2 MiB = 1 W4 expert (1.69 MiB)
                                             (4ull << 20);    // 4 MiB = 1 FP8/Q8 expert (3.19-3.38 MiB)

// Enforce Vulkan heap ceiling (target <= 2048 sparse weight heaps, leaving room for KV & runtime)
constexpr uint64_t kMaxWeightHeaps = 2048ull;
uint64_t min_page_for_heap_cap = ceil_div(sparse_budget, kMaxWeightHeaps);
uint64_t page_bytes = ceil_to_tile(std::max({preferred_page, min_page_for_heap_cap, 2ull << 20}),
                                   tile_size_bytes);
```

Look how clean `6 MiB` for BF16 and `4 MiB` for FP8/Q8_0 is:
- **6 MiB** is an exact multiple of 64 KiB (DX/VK) and 2 MiB (CUDA) tile sizes! Every single BF16 expert occupies **exactly 1 page (0% internal fragmentation!)**, and even a 12 GiB sparse budget uses only **2,048 heaps** (well below Vulkan's 4096 cap) and only **1 `map_tile` / `unmap_tile` call per expert** instead of 3!
- **4 MiB** is an exact multiple of 64 KiB and 2 MiB! Every FP8/Q8_0 expert fits in **1 page**, capping 8 GiB sparse budget at 2,048 heaps (or 8 MiB for >16 GiB Vulkan budgets, packing 2 FP8/Q8_0 experts per page with `group_id = layer`).
- **2 MiB** for W4A16 fits 1 expert per page (or 4 MiB packing 2 experts per page for >4 GiB Vulkan budgets).

### 3.3 `Qwen4WeightStore` Public API

```cpp
struct Qwen4ExpertLayout {
    uint64_t gate_up_word_offset{0u};
    uint64_t gate_up_words{0u};
    uint64_t down_word_offset{0u};
    uint64_t down_words{0u};
    uint64_t gate_up_scale_word_offset{0u};
    uint64_t gate_up_scale_words{0u};
    uint64_t down_scale_word_offset{0u};
    uint64_t down_scale_words{0u};
    uint64_t total_bytes{0u};
    WeightStorage storage{WeightStorage::bf16_packed};
    uint32_t scale_group{0u};
};

struct Qwen4ExpertViews {
    uint32_t expert_id{0u};
    compute::BufferView<uint32_t> gate_up;
    compute::BufferView<uint32_t> down;
    compute::BufferView<float>    gate_up_scales; // empty for BF16
    compute::BufferView<float>    down_scales;    // empty for BF16
};

class Qwen4WeightStore {
public:
    // Loads all Persistent non-MoE weights + Offload routed MoE experts into
    // ReadOnlyBufferManager under a single hard VRAM budget `max_reserved_bytes`.
    // Fails closed if persistent weights + minimum 1-expert working set do not fit.
    [[nodiscard]] static Result<Qwen4WeightStore> create(
        compute::Device &device,
        compute::Stream &stream,
        const GgufSplitSet &gguf,
        const Qwen4Model &model,
        const Qwen4WeightConfig &config) noexcept;

    // Persistent tensor accessors (resolved once at create(); never evicted).
    [[nodiscard]] const Qwen4PersistentTensor &persistent(Qwen4TensorRole role, uint32_t layer = UINT32_MAX) const noexcept;

    // RAII guard holding ScopedPins for a wave of active routed experts.
    // All views inside `views` are guaranteed resident until WaveGuard is destroyed.
    struct ExpertWaveGuard {
        luisa::vector<ReadOnlyBufferManager::ScopedPin> pins;
        luisa::vector<Qwen4ExpertViews> views;
        uint32_t cache_hits{0u};
        uint32_t cache_misses{0u};
    };

    // Atomically makes all experts in `expert_ids` (deduplicated, <= max_wave_experts())
    // resident via ReadOnlyBufferManager::prepare(), pins them, and resolves views.
    [[nodiscard]] Result<ExpertWaveGuard> acquire_expert_wave(
        uint32_t layer,
        bool is_mtp,
        luisa::span<const uint32_t> expert_ids) noexcept;

    // Maximum number of unique experts that fit simultaneously in the sparse pool.
    [[nodiscard]] uint32_t max_wave_experts() const noexcept;

    // Updates runtime importance EMA for hot experts (affects future eviction only).
    void record_router_hits(uint32_t layer, bool is_mtp,
                            luisa::span<const uint32_t> expert_ids,
                            luisa::span<const uint32_t> token_counts) noexcept;

    [[nodiscard]] ReadOnlyBufferStats buffer_stats() const noexcept;
    void trim_free_heaps() noexcept;

private:
    ReadOnlyBufferManager _manager;
    Qwen4ExpertLayout _expert_layout{};
    // Pre-resolved persistent views (valid for entire schedule lifetime because Persistent never evicts).
    luisa::vector<Qwen4PersistentTensor> _persistent_tensors;
    // Pre-formatted expert name table: _expert_names[layer * 256 + e] (zero per-step string alloc!).
    luisa::vector<luisa::string> _expert_names;
    luisa::vector<float> _expert_importance_ema;
    uint32_t _max_wave_experts{0u};
};
```

### 3.4 Runtime Residency & Expert-Wave Protocol

Because `ReadOnlyBufferManager::get_buffer_view()` can evict unpinned resident units if called individually without `prepare()`, `Qwen4Engine` enforces a strict **Wave Contract**:

1. **Router Execution & Deduplication**:
   - Run persistent router GEMV/GEMM + top-8 softmax on GPU.
   - Download compact routing result `[T, 8]` expert IDs (`uint16_t`/`uint32_t`) + weights (`float`):
     - For decode (`T = 1`): only **48 bytes**!
     - For verify (`T = k+1 ≤ 8`): only **384 bytes**!
     - For prefill (`T = 64..256`): **3–12 KiB** via `QwenPinnedRing`.
   - On host, build the deduplicated list of unique active experts `U` (`|U| ≤ min(256, 8*T)`) and their token lists `(expert_offsets, token_perm, token_weights)`.
2. **Wave Partitioning**:
   - Let `W = store.max_wave_experts()` (computed as `floor(max_physical_pages / pages_per_expert)`).
   - **Fast Path (`|U| <= W`, always true for decode `|U| = 8` on any GPU with ≥ 48 MiB BF16 / 16 MiB W4 spare VRAM)**:
     - Single call `store.acquire_expert_wave(layer, false, U)`:
       1. Counts hits/misses (`is_resident()` before `prepare()`).
       2. Calls `_manager.prepare(wave_names)` once — atomically evicts lowest-`keep_score` victims if needed, maps tiles in one pure-map `SparseCommandList`, and uploads only missing experts on `_stream`.
       3. Acquires `ScopedPin` for every expert in the wave.
       4. Resolves `BufferView`s for `gate_up`, `down`, and scales.
     - Records grouped/batched MoE kernels for all experts in `U` into `QwenCommandBatch`.
     - **Important**: Flushes/submits the wave's compute commands BEFORE destroying `ExpertWaveGuard`? Wait — `ReadOnlyBufferManager` synchronizes `_stream` before any future unmap! So once the wave's compute commands are submitted onto `_stream` (the same stream owned by `_manager`), destroying `ExpertWaveGuard` is 100% race-free because any subsequent eviction on `_stream` calls `_stream.synchronize()` before unmapping! We MUST still submit (`batch.flush(false)`) before unpinning if the next call could trigger an eviction on `_stream` before our wave's commands were even submitted! **Invariant**: Always `batch.flush(/*synchronize=*/false)` before releasing `ExpertWaveGuard` whenever another wave follows!
   - **Tight-VRAM Prefill Path (`|U| > W`, e.g., 256 active experts in prefill on an 8 GiB GPU)**:
     - Sort `U` so **already-resident experts come first** (Wave 0 runs immediately with zero evictions and zero H2D uploads!).
     - Partition remaining non-resident experts into chunks of size `W`.
     - For each wave: `acquire_expert_wave` → run routed SwiGLU + weighted accumulate into `routed_out [T, 2048]` → `batch.flush(false)` → destroy `ExpertWaveGuard` → next wave.
3. **Dynamic Importance Heuristic**:
   - After each layer, update `_expert_importance_ema[l, e] = 0.95f * ema + 0.05f * (token_count > 0 ? 1.0f : 0.0f)` and call `_manager.set_importance(name, clamp(ema, 0.05f, 10.0f))` on active experts.
   - At `schedule()` time, if an optional calibration file (expert activation frequencies) is supplied, populate `ReadOnlyBufferRequest::expected_access_frequency` so the greedy value-density knapsack pre-allocates the hottest experts across all 40 layers immediately at startup!

### 3.5 VRAM & Host-RAM Budget Matrix (Across GPU Tiers)

Assuming `max_context = 32,768` (~0.75 GiB QSA KV + 0.06 GiB GDN + 0.05 GiB activations ≈ **~0.9 GiB** runtime state), leaving `max_reserved_bytes = VRAM - runtime_state - driver_headroom`:

| GPU VRAM | Recommended Format | Persistent Weights | Sparse MoE Pool (`max_physical_pages`) | Resident Experts (out of 10,240) | Decode Behavior |
|---|---|---:|---:|---:|---|
| **8 GiB** | W4A16 (1.69 MiB/exp) | ~1.51 GiB | ~4.5 GiB (~2,300 × 2 MiB) | ~2,300 (22.5%) | Works! 22% resident + LRU offload; 1-wave decode, multi-wave prefill |
| **12 GiB** | W4A16 / Q8_0 | 1.51 / 2.72 GiB | 8.5 / 7.3 GiB | ~4,350 (42%) / ~1,860 (18%) | Smooth W4A16 decode with high hot-expert hit rate |
| **16 GiB** | W4A16 / Q8_0 / FP8 | 1.51 / 2.72 GiB | 12.5 / 11.3 GiB | ~6,400 (62%) / ~2,890 (28%) | Majority of W4A16 experts resident; BF16 (5.26 GiB persistent + 8.7 GiB sparse = ~1,480 experts) also runs! |
| **24 GiB** | W4A16 / FP8 / Q8_0 / BF16 | 1.51 / 2.72 / 5.26 GiB | 20.5 / 19.3 / 16.7 GiB | **100% W4A16!** / ~4,940 FP8 (48%) / ~2,850 BF16 (28%) | Zero offload stalls in W4A16; strong hit rate in FP8/Q8_0 |
| **32 GiB** | FP8 / Q8_0 / BF16 | 2.72 / 5.26 GiB | 27.3 / 24.7 GiB | ~7,000 FP8 (68%) / ~4,210 BF16 (41%) | Near-resident FP8/Q8_0; full BF16 works smoothly |
| **48+ GiB** | FP8 / Q8_0 / BF16 | 2.72 / 5.26 GiB | 43+ / 40+ GiB | **100% FP8/Q8_0!** / ~6,800 BF16 (66%) | Full FP8/Q8_0 zero-eviction resident |

**Host RAM Note**: `ReadOnlyBufferManager` currently retains `luisa::vector<std::byte> host_data` for every `Offload` buffer (60 GiB BF16, ~31 GiB FP8/Q8_0, ~17 GiB W4A16). On 32 GB RAM hosts, use W4A16 (or Q8_0 with OS swap avoided); on 64 GB RAM hosts, Q8_0/FP8 fit in RAM; on 128 GB RAM hosts, full BF16 fits in RAM. Plan 06 (Track A) specifies zero-copy mmap-backed `ReadOnlyBufferManager` host views as a future optimization to remove the RAM copy for BF16 on 32–64 GB machines.

---

## 4. Failure & Edge-Case Matrix

| Condition | Handling (Fail-Closed) |
|---|---|
| `max_reserved_bytes < persistent_bytes + 1_expert_page_bytes` | Return `StatusCode::out_of_memory` from `Qwen4WeightStore::create()` with itemized persistent + minimum-wave byte breakdown. |
| Backend lacks sparse buffer support (`SparseBuffer<uint32_t>` probe fails) | If all MoE experts fit in `Persistent` and user passes `--no-offload`, allow persistent-only mode (supported natively by `ReadOnlyBufferManager` with zero sparse arenas!). Otherwise fail closed with `StatusCode::unsupported` (never silently allocate 60 GiB dense). |
| Non-tile-multiple `page_bytes_hint` passed by user | Fail closed with `StatusCode::invalid_argument` naming the backend's queried tile size. |
| `acquire_expert_wave()` receives `expert_ids.size() > max_wave_experts()` | Engine wave-loop prevents this; `acquire_expert_wave()` still asserts/returns `out_of_memory` before evicting anything. |
| MTP enabled but checkpoint lacks `mtp.*` tensors | Fail closed with `StatusCode::not_found` at model load; never silently disable MTP. |
