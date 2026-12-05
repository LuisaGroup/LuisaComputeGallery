# Plan 02 — Rule 2: N-Gram (PLE / Engram) Dual-Mode Subsystem

> **Rule 2 Mandate**: *"for the n-gram algorithm, provide two mode: device mode and host mode, default host mode. for device mode, run n-gram search at GPU side with dispatch shader, for host mode, save n-gram weight at host memory and implement search algorithm with c++ code (use fiber for multi-threading)."*

---

## 1. Exact Mathematical Specification of PLE / Engram

PLE (Per-Layer Embedding / Engram) executes **once per forward pass, inside 0-based Layer 1 (1-based Layer 2), immediately BEFORE Layer 1's Attention Hyper-Connection pre-mix**, and adds its 8,192-wide output directly to the 4-stream residual state `X`.

### 1.1 Table Structure & Supported Storage Formats

- **Logical shape**: `[160,003,584, 128]` (`20,480,458,752` values); GGUF tensor `per_layer_token_embd.weight` has dimensions `[128, 160003584]`.
- **16 heads** (strict order: **heads `0..7` = bigram (`n = 2`)**, **heads `8..15` = trigram (`n = 3`)**), each returning 128 values → flattened to `16 × 128 = 2,048` features per token.
- **Exact supported formats** (no silent reblocking into 256-wide K-quants!):

| Format | Row Bytes (128 vals) | Exact Table Bytes | 16-Row Payload / Token | Block Structure |
|---|---:|---:|---:|---|
| `BF16` | 256 B | 40,960,917,504 B (40.96 GB) | 4,096 B | 128 × `uint16_t` BF16 |
| `Q8_0` | 136 B | 21,760,487,424 B (21.76 GB) | 2,176 B | 4 blocks × (FP16 `d` + 32 × `int8_t`) |
| `Q5_1` | 96 B | 15,360,344,064 B (15.36 GB) | 1,536 B | 4 blocks × (FP16 `d` + FP16 `m` + 4 B high-bits + 16 B low-nibbles) |
| `IQ4_NL` | 72 B | 11,520,258,048 B (11.52 GB) | 1,152 B | 4 blocks × (FP16 `d` + 16 B 4-bit indices into 16-entry non-linear LUT `kvalues_iq4nl`) |

### 1.2 Exact 64-Bit Hash & Predecessor History Contract

For token index `t` with current token `tok[t]` and up to two predecessors `tok[t-1], tok[t-2]`:
1. **History & Reset Semantics**:
   - Missing predecessors (start of sequence, or after a reset) use the checkpoint's **PLE EOS sentinel** (`ple_eos_token_id`, kept distinct from generation stop IDs `[248046, 248044]`!).
   - Whenever a token equals a sequence-boundary / EOS reset sentinel (or padding token per reference semantics), predecessor history resets so subsequent tokens cannot leak lexical context across boundaries.
   - The 2-token predecessor tail `(prev2, prev1)` (`16 bytes` as two `int64_t`) persists across chunked prefill and decode steps, and is included in the MTP transactional snapshot/rollback state!
2. **Wrapping 64-Bit Hash & Mathematical Non-Negative Modulo**:
   - Checkpoint supplies 3 odd `int64_t` multipliers `M[0..2]`, 16 prime moduli `P[0..15]`, and 16 row offsets `O[0..15]` (frozen in Phase 0).
   - **UB-free C++ and cross-backend shader arithmetic**:
     ```cpp
     // Order n = 2 for heads 0..7, n = 3 for heads 8..15.
     // Perform wrapping multiplication in uint64_t (NEVER signed int64_t overflow!).
     inline uint64_t ple_mix_hash(int64_t t0, int64_t t1, int64_t t2, uint32_t order,
                                  const uint64_t mul[3]) noexcept {
         uint64_t h = (static_cast<uint64_t>(t0) * mul[0]) ^
                      (static_cast<uint64_t>(t1) * mul[1]);
         if (order == 3u) {
             h ^= (static_cast<uint64_t>(t2) * mul[2]);
         }
         return h;
     }

     // Reinterpret wrapping bit pattern as signed int64_t and take MATHEMATICAL
     // nonnegative remainder mod prime_h (matching Python/PyTorch `%` on signed int64!).
     inline uint64_t ple_row_id(uint64_t mixed_bits, int64_t prime_h, uint64_t offset_h) noexcept {
         int64_t s = std::bit_cast<int64_t>(mixed_bits);
         int64_t r = s % prime_h;
         if (r < 0) { r += prime_h; }
         return offset_h + static_cast<uint64_t>(r);
     }
     ```
   - **Critical Verification Note**: Both Host C++ and Device GPU shaders MUST produce bit-identical `row_id` for all edge cases (negative bit-63 set after XOR/mul, `INT64_MIN`, `0`, `vocab_size - 1`).

### 1.3 Downstream GPU PLE Block (Identical for Both Host & Device Lookup Modes)

Once lookup produces `E_ple [T, 2048]` on GPU (FP32):
1. **Key & Value Projections** (Persistent weights):
   - `K = W_ple_k * E_ple` (`2048 → 8192`, reshaped `[T, 4, 2048]`)
   - `V = W_ple_v * E_ple` (`2048 → 2048`, shared across all 4 streams)
2. **Per-Branch Normalization & Gating** (for each stream `c ∈ {0, 1, 2, 3}` independently over 2,048 dims, FP32 accumulation):
   - `nk_c = RMSNorm(K[t, c], 1 + w_k_c)`
   - `nq_c = RMSNorm(X[t, c], 1 + w_q_c)`
   - `d_c  = dot(nk_c, nq_c) / sqrt(2048.0f)`
   - `g_c  = copysign(sqrt(max(fabs(d_c), 1e-6f)), d_c)` (with `sign(0) = 0` per reference)
   - `gv[t, c] = sigmoid(g_c) * V[t]` (`[T, 8192]`)
3. **Dilated Depthwise Causal Convolution**:
   - `gv_norm = norm_conv(gv)` (RMSNorm before conv, exact weight convention verified in Phase 0)
   - Depthwise causal conv over **8,192 channels**, **kernel size = 4**, **dilation = 3**, **SiLU** activation:
     - History buffer per sequence: `(4 - 1) × 3 = 9` samples/channel (`8192 × 9 × 2 B = 144 KiB` BF16 or `288 KiB` FP32).
     - For channel `ch`, tap `k ∈ {0, 1, 2, 3}` reads sample at `t - (3 - k) * 3` (i.e. `t-9, t-6, t-3, t`).
     - `ple_out = gv + SiLU(conv_out)`
4. **Residual Injection**:
   - `X[t, c] += ple_out[t, c]` before Layer 1's Attention HC pre-mix.

---

## 2. Dual-Mode Architecture (`qwen4_ngram.{h,cpp}`)

```cpp
enum class Qwen4NgramMode : uint8_t {
    host_fiber    = 0u,  // DEFAULT: table in host RAM/mmap, C++ search with luisa::fiber + H2D upload
    device_shader = 1u,  // GPU sharded persistent table + GPU dispatch shader lookup
};

struct Qwen4NgramConfig {
    Qwen4NgramMode mode{Qwen4NgramMode::host_fiber};
    // Host-mode tuning:
    uint32_t fiber_workers{0u};          // 0 = auto: min(hardware_concurrency / 2, 8), >= 2
    uint32_t fiber_min_work_items{64u};  // adaptive threshold: below this, run inline or 4-way fiber
    bool     host_preload_ram{false};    // false = mmap demand-paged (low startup); true = copy/mlock into RAM
    bool     host_async_overlap{true};   // overlap host fiber lookup with Layer 0 GPU execution
    uint32_t host_hot_cache_rows{0u};    // 0 = disabled in MVP; optional bounded LRU cache (Plan 06)
    // Device-mode tuning:
    uint64_t device_max_shard_bytes{1ull << 30}; // 1 GiB max shard (safe on DX12/VK/CUDA)
};
```

---

## 3. Host Mode (Default): Host Memory + `luisa::fiber` Multi-Threading

### 3.1 Host Storage Ownership

- Reads `per_layer_token_embd.weight` from GGUF split 2 (or `--ple <file>`).
- **Default (`host_preload_ram = false`)**: Keeps `GgufReader`'s OS read-only `mmap` open directly — **zero extra copy**, near-instant startup, OS page cache automatically caches hot n-gram pages, and works cleanly even when the table is 40.96 GB BF16 on 32–64 GB RAM machines (demand-paged from NVMe) or fully resident in OS page cache on 64+ GB RAM machines.
- **RAM-locked option (`host_preload_ram = true`)**: Loads the entire table (`11.52–40.96 GB`) into an aligned `luisa::vector<std::byte>` in host RAM (fail-closed if allocation fails), eliminating page-fault jitter during benchmarking.

### 3.2 `luisa::fiber` Multi-Threaded Search & Dequantization Algorithm

Per `<luisa/core/fiber.h>` (verified from `lc_api` skill):
- `Qwen4HostNgramProvider` owns a dedicated, explicitly sized `luisa::fiber::scheduler` (e.g., `clamp(hw_threads / 2, 2, 8)` workers) so it **never** starves the GPU command-submission thread or OS I/O threads!
- Never captures stack references in async fiber lambdas: input tokens, predecessor history, output staging pointer, and `luisa::fiber::counter` live inside a member `PendingLookupJob` struct.

**Execution Algorithm (`launch_async_lookup(tokens, history_in)`)**:

1. **Sequential Predecessor Resolution (`O(T)`, < 1 µs)**:
   - Resolve `(t0[i], t1[i], t2[i])` for every token `i ∈ [0, T)` strictly in order, handling EOS resets and computing the next `(prev2, prev1)` history.
   - Compute the 2 unique mixed hashes per token (`mix_bigram[i]`, `mix_trigram[i]`) and `16 × T` row IDs `row_ids[i * 16 + h]`.
2. **Parallel Gather & Dequantization via `luisa::fiber::async_parallel`**:
   - Total work items `N = T * 16` (each item gathers 1 row of 128 values and writes 128 FP32 values to `pinned_out[i * 2048 + h * 128]`).
   - **Prefill / Verify (`T >= 2`, `N >= 32`)**:
     ```cpp
     // Coarsen with internal_jobs so each fiber task processes ~4-8 rows (good L1/prefetch locality)
     uint32_t internal_jobs = (total_items >= 512u) ? 8u : 2u;
     _pending_counter.reset(0);
     luisa::fiber::async_parallel(
         _pending_counter,
         total_items,
         [this, total_items](uint32_t begin, uint32_t end) noexcept {
             for (uint32_t idx = begin; idx < end; ++idx) {
                 uint32_t tok_i  = idx >> 4u;
                 uint32_t head_h = idx & 15u;
                 uint64_t row_id = _row_ids[idx];
                 const std::byte *src = _table_base + row_id * _row_bytes;
                 float *dst = _pinned_staging_ptr + (tok_i * 2048u + head_h * 128u);
                 dequantize_row_128(_format, src, dst); // BF16 / Q8_0 / Q5_1 / IQ4_NL
             }
         },
         internal_jobs);
     ```
   - **Single-Token Decode (`T == 1`, `N == 16`)**:
     - If `host_async_overlap == true`: dispatch asynchronously on 4 fiber tasks (4 heads per task, `internal_jobs = 4`) **before Layer 0 starts on GPU**! Even if some rows miss OS page cache and fault from SSD, all 4 fiber workers issue concurrent page faults while Layer 0 runs GDN + MoE on the GPU!
     - Provide a configurable `fiber_min_work_items` knob for benchmark A/B testing (inline vs 4-way fiber for hot-RAM `T = 1` where 16 rows = 1.1–4 KiB takes < 2 µs).
3. **Layer-0 GPU Overlap & Pinned H2D Upload**:
   ```text
   Time ──────────────────────────────────────────────────────────────────────────►
   CPU Fiber Pool:  [Resolve 16*T hashes][Parallel Gather + Dequant ──► Pinned Buf]
   GPU Compute:     [Token Emb][Layer 0: HC + GDN + MoE]───[H2D Copy][Layer 1: PLE + GDN + MoE]
                                                           ▲
                                         counter.wait() ───┘ (typically 0 µs stall!)
   ```
   - Output lands directly in a persistent `PinnedMemoryExt` host-visible buffer (`Qwen4PinnedPleStaging`, sized `[max_prefill_chunk, 2048]` FP32 = e.g. `256 × 8 KiB = 2 MiB`; falls back cleanly to pageable `luisa::vector<float>` when `PinnedMemoryExt` is absent).
   - Right before Layer 1 PLE K/V projection: call `_pending_counter.wait()`, then enqueue `gpu_ple_in.copy_from(staging_span)` on `_stream` (for `T = 1`, only **8 KiB** H2D!).
   - **Rule 5 Benchmark Hook**: Record exact fiber wall time, wait-stall time at Layer 1 boundary, and H2D upload time separately!

---

## 4. Device Mode: Sharded Persistent GPU Table + Dispatch Shader

### 4.1 Sharded Persistent GPU Table Layout

Why sharding is **mandatory** for cross-platform `dx` / `vk` / `cuda`:
- The Engram table is **11.52 GB (IQ4_NL)** to **40.96 GB (BF16)**.
- D3D12 structured/raw buffers and many Vulkan drivers enforce `maxStorageBufferRange` of **2 GiB or 4 GiB** per single buffer binding!
- Per **Rule 1**, only MoE is offloadable via `ReadOnlyBufferManager` sparse pages; non-MoE device buffers must be **Persistent**. Therefore, in `--ngram-mode device`:
  1. **Fail-closed VRAM check**: Compute exact table bytes + persistent trunk bytes + minimum MoE wave bytes + runtime KV/state bytes. If `device.query("total_memory")` (when available) or configured `--vram-budget` cannot accommodate the full table + persistent weights, fail closed immediately with `StatusCode::out_of_memory` and suggest `--ngram-mode host`!
  2. **Uniform Row-Aligned Shards**: Partition the `160,003,584` rows into `S` dense persistent `Buffer<uint32_t>` shards where each shard has `rows_per_shard` rows and `rows_per_shard * row_bytes <= 1 GiB` (e.g., `S = 40` shards for BF16, `22` for Q8_0, `16` for Q5_1, `12` for IQ4_NL; every row size — 256, 136, 96, 72 B — is an exact multiple of 4 bytes!).
  3. **Bindless Indexing**: Register all `S` shards into a `compute::BindlessArray` (slots `0 .. S-1`), uploaded once at startup (`stream << bindless.update()`). Every backend (`dx`, `vk`, `cuda`) supports `BindlessArray::buffer<uint32_t>(shard_id).read(word_idx)` natively!

### 4.2 Portable Luisa DSL Lookup Shader (`make_qwen4_ple_ngram_lookup_kernel`)

- **Inputs**:
  - `BufferVar<uint32_t> token_triples`: `[T * 3]` resolved `(t0, t1, t2)` (resolved on host in `O(T)` or tiny prefix kernel so EOS reset semantics are 100% shared and unambiguous!)
  - `BufferVar<uint32_t> hash_params`: `[3 * 2 + 16 * 2 + 16 * 2]` (3 multipliers, 16 primes, 16 offsets stored as `(lo32, hi32)` pairs!)
  - `BindlessVar table_shards`: `S` dense `Buffer<uint32_t>` shards
  - `UInt rows_per_shard`, `UInt row_words`, `UInt format_id` (0=BF16, 1=Q8_0, 2=Q5_1, 3=IQ4_NL)
  - `BufferVar<float> out_ple`: `[T, 2048]` FP32
- **Portable 64-Bit Hash Without Backend Divergence**:
  - Rather than relying on signed 64-bit modulo across HLSL/DXIL/SPIR-V/PTX (where DXIL 64-bit integer div/mod can fail or differ across drivers), implement **exact 64-bit unsigned multiply-and-mod using 32-bit limbs** (or `uint64_t` verified per-backend; note `prime_h` is around `10,000,000 < 2^24`!):
    - Because every prime `P_h < 2^24` (around 10M), computing `s mod P_h` for a signed 64-bit `s = (hi32, lo32)` is trivial, fast, and **100% 32-bit portable** across DX/VK/CUDA:
      1. `mul64(a32, mul_lo32, mul_hi32)` → 2 integer muls + 1 `mul_hi` (`(a_lo * m_lo)` + carry)!
      2. XOR the 2 or 3 `(hi32, lo32)` pairs → `(mixed_hi, mixed_lo)`.
      3. Extract sign bit `is_neg = (mixed_hi >> 31u) != 0u`.
      4. If `is_neg`, compute two's-complement magnitude `|s|` as `(abs_hi, abs_lo)`.
      5. Reduce `|s| mod P_h` using two 32-bit reductions:
         `r_hi = abs_hi % P_h`; `r = ((uint64_t(r_hi) << 32) | abs_lo) % P_h` — or completely in 32-bit via 16-bit limbs `(r_hi * 65536 % P_h * 65536 + abs_lo_hi * 65536 + abs_lo_lo) % P_h` since `P_h < 2^24`! Zero 64-bit hardware division needed!
      6. If `is_neg && r != 0`: `r = P_h - r`.
      7. `row_id = offset_h + r`; `shard = row_id / rows_per_shard`; `local_row = row_id % rows_per_shard`.
  - **Dispatch Geometry**:
    - 1 warp (32 lanes) per `(token_i, head_h)` → each lane decodes 4 values of the 128-value row (exact match to 4 × 32-element quant blocks for Q8_0 / Q5_1 / IQ4_NL, and coalesced 64-bit/128-bit reads for BF16!).
    - Block size `128` (4 warps/block = 4 heads/block); for large `T`, flatten into 2D grid `(grid_x <= 65535, grid_y)` to obey D3D12's 65,535 group limit!
- **CUDA Native NVRTC Variant** (in `qwen4_nvrtc_kernels.h`):
  - Same ABI, uses native `uint64_t` / `__ldg` read-only cache loads, `__constant__` LUT for `kvalues_iq4nl`, and 128-bit `uint4` loads per warp.

---

## 5. Verification & Differential Test Plan

| Test | What It Proves |
|---|---|
| `test_qwen4_ngram` (unit, CPU) | 64-bit hash edge cases (`mixed` negative, `INT64_MIN`, `0`, `vocab-1`), 32-bit-limb shader math == `uint64_t`/`int64_t` C++ reference == Python `%` oracle on 100k random triples; EOS reset & chunk-boundary 2-token history preservation; BF16/Q8_0/Q5_1/IQ4_NL row dequant exactness; `luisa::fiber` determinism across 1, 2, 4, 8 workers. |
| `test_qwen4_ops_dsl <dx\|vk\|cuda>` | Bit-exact parity between `Qwen4NgramMode::host_fiber` and `Qwen4NgramMode::device_shader` on synthetic multi-shard tables across all 4 formats (`BF16`, `Q8_0`, `Q5_1`, `IQ4_NL`) on DX12, Vulkan, and CUDA; full PLE projection + gating + dilation-3 causal conv4 (verifying 9-sample history across chunked vs full prefill & decode). |
| `test_qwen4_nvrtc cuda` | CUDA NVRTC device N-gram & fused PLE kernels match DSL & FP64 CPU oracle within tolerance. |
