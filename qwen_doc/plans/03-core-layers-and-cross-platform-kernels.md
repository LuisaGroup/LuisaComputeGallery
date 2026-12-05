# Plan 03 — Rule 4: Core Layer Algorithms, Cross-Platform Luisa DSL (DX/VK/CUDA) & CUDA Native NVRTC Mode

> **Rule 4 Mandate**: *"all kernel written in luisa kernel, should be well tested at dx, vk, cuda backend. For cuda backend, to get best performance, need to provide another mode: use native NVRTC kernel instead of DSL."*

---

## 1. Dual-Mode Execution Architecture (`qwen4_backend_ops.h`)

To guarantee **clean separation**, **zero silent fallback**, and **identical numerics/ABI** across portable DSL and CUDA NVRTC modes, `Qwen4Engine` dispatches all compute through a clean backend mode selector:

```cpp
enum class Qwen4KernelMode : uint8_t {
    dsl        = 0u,  // Portable Luisa DSL kernels (DX12, Vulkan, CUDA)
    cuda_nvrtc = 1u,  // CUDA-only native NVRTC kernels via NativeShaderExt (fail-closed on DX/VK)
};
```

### ABI & Contract Rules
1. **Shared Tensor ABI**: Both `dsl` and `cuda_nvrtc` consume the exact same `ReadOnlyBufferManager` `BufferView<uint32_t>` / `BufferView<float>` buffers, the exact same `QwenKvCacheAllocator` sparse KV buffer, and the exact same activation arena layout. No weight repacking between modes!
2. **Fail-Closed Selection**:
   - `Qwen4KernelMode::dsl`: works on `dx`, `vk`, `cuda`.
   - `Qwen4KernelMode::cuda_nvrtc`: requires `device.backend_name() == "cuda"` and `device.extension<NativeShaderExt>() != nullptr`. If compilation/reflection of ANY NVRTC kernel fails, `create()` returns an explicit error `Status` — never silently degrades to DSL mid-run.
3. **Differential Testability**: Because the buffer ABI is 100% identical, every single operator in `qwen4_nvrtc_ops` is differential-tested directly against both `qwen4_dsl_ops` and the FP64 CPU oracle `ref_qwen4_*`!

---

## 2. Complete Operator Inventory & Exact Mathematical Contracts

### 2.1 Token Embedding, 4-Stream Replication & Untied LM Head
- **`embed_replicate4`**: Reads `token_embd[id]` (`[248320, 2048]`, BF16/FP8/Q8_0/W4) and writes **branch-major** `X[t, c, d] = E[t, d]` for `c ∈ {0, 1, 2, 3}` (offset `((t * 4) + c) * 2048 + d`, NEVER feature-interleaved!).
- **`lm_head_gemv` / `lm_head_gemm`**: Untied `[248320, 2048]` matrix. Ordinary decode/prefill computes only the final row (`M = 1`); MTP verification computes `M = k + 1` rows.

### 2.2 Four-Stream Hyper-Connections (80 Layer Modules + 1 Final Mixer)
Every layer has two independent HC modules (attention HC & MoE HC); final HC omits `W_inject`.
- **`hc_branch_rmsnorm`**: For each `(t, c)` independently over `2048` dims, accumulate `sum(x^2)` in FP32, output `x * rsqrt(mean + 1e-6) * (1.0f + w[c*2048 + d])` (note: verify in Phase 0 whether GGUF pre-adds `1.0f` to norm weights as in Qwen3.5 GGUF, or stores raw `w` — encode explicitly via `Qwen4NormConvention`!).
- **`hc_pre_mix`**:
  - `r = SiLU((W_down * norm_X) * 0.25f)` (`8192 → 256`)
  - `G = sigmoid(W_up * r)` (`256 → 8192`, reshaped `[T, 4, 2048]`)
  - `block_input[t, d] = 0.25f * sum_{c=0..3} G[t, c, d] * norm_X[t, c, d]`
  - `injection[t, c] = 2.0f * sigmoid((W_inject * norm_X)[t, c] * 0.25f)` (`8192 → 4`, omitted in final HC)
- **`hc_post_inject`**: `X[t, c, d] = X_unnorm[t, c, d] + injection[t, c] * y[t, d]`.
  - Critical: residual is the **un-normalized** `X`, never `norm_X` or `block_input`!

### 2.3 Gated DeltaNet (30 Layers — `l % 4 != 3`)
Builds directly on the battle-tested GDN kernels in `src\qwen\qwen\dsl_ops.cpp` and `native_gdn.{h,cpp}`, with exact Qwen4-35B-A3B updates:
- **Projections** (from `H = 2048`):
  - Merged or multi-buffer projection `[Q(2048) | K(2048) | V(4096) | Z(4096) | b(32) | a(32)]` (total width `12,352` — same merged projection width as Qwen3.5-4B, but `K = 2048` instead of `2560`!).
- **Short Causal Conv4 + SiLU + L2 Norm**:
  - Depthwise causal conv over `8192` channels (`Q|K|V`), kernel 4, 3-sample ring history (`48 KiB` BF16/layer).
  - Per-head FP32 L2 norm on `Q` and `K` (`16 × 128`): `x * rsqrt(sum(x^2) + 1e-6f)` (**sum**, NOT mean!).
  - Scale `Q` by `1 / sqrt(128.0f)`.
- **Gates**:
  - `beta = sigmoid(b)` (FP32)
  - `g = -exp(A_log) * softplus(a + dt_bias)` (FP32, `g <= 0`)
- **Delta-Rule Recurrence** (`32` V heads, state `S[h, 128, 128]` FP32, key-first `[k][v]`, 2 V heads per Q/K head):
  - Decode (`T = 1`) / Verify (`T <= 8`): exact recurrent step (4-CTA-per-head or 1-CTA fused kernel):
    `S_bar = exp(g) * S`, `pred = S_bar^T * k`, `S = S_bar + beta * outer(k, v - pred)`, `o = S^T * q`.
  - Prefill (`T >= 16`): **Chunk-64 WY + UT algebraic transform** (reusing the exact WY/UT algorithm from `src\qwen\qwen\dsl_ops.cpp` & `native_gdn_kernel.h`), strictly verified to match step-by-step recurrence!
- **Output Gated RMSNorm (CRITICAL Qwen4 DIFFERENCE vs Qwen3.5!)**:
  - Each 128-wide V-head output applies RMSNorm with **direct stored scale** (NOT `1 + weight`!) and **`sigmoid(z)`** output gating (Qwen3.5 used `SiLU(z)`!).
- **Output Projection**: `4096 → 2048`.

### 2.4 Qwen Sparse Attention — QSA (10 Layers — `l % 4 == 3`)
This is the largest new sequence-mixing subsystem compared to Qwen3.5-4B.

#### A. Projections, Norms & Partial RoPE
- Main projections (`H = 2048`): `Q_and_gate (8192)`, `K (512)`, `V (512)`, `O (4096 → 2048)`.
- Indexer projection (`H = 2048`): `Idx_QK (640)` = 4 index Q heads (`4 × 128`) + 1 shared raw index K head (`128`).
- Split `Q_and_gate` per head into `16 × 256` query + `16 × 256` gate.
- Apply `(1 + weight)` per-head RMSNorm to main `Q` (256), main `K` (256), and `Idx_Q` (128).
- Apply **partial RoPE** (first `64` dims, `theta = 1e7`, interleaved MRoPE sections `[11, 11, 10]` broadcast on text-only) to main `Q`, main `K`, and `Idx_Q`.

#### B. QSA Indexer Block Compression & Cache (`qwen4_qsa_cache.{h,cpp}`)
- **Main KV Cache**: Reuses `QwenKvCacheAllocator` (`layer_count = 10`, `kv_heads = 2`, `head_dim = 256`, `values_per_token = 512`, supports `f32`, `bf16` blocked64, `fp8_e4m3` blocked64).
- **Compressed Index-Key Cache**:
  - Maintain a per-layer sparse or growable buffer `compressed_k[10][max_blocks, 128]` (`max_blocks = ceil(max_context / 4)`), plus a fixed 3-token **incomplete-group tail** `raw_k_tail[10][3, 128]` + `tail_len[10]` + `group_start_pos[10]` (plus optional MRoPE cos/sin).
  - For every complete non-overlapping group of 4 valid tokens `(4b, 4b+1, 4b+2, 4b+3)`:
    1. Mean-pool the 4 **raw** (un-normalized, un-rotated!) 128-wide index keys.
    2. Apply `(1 + weight)` RMSNorm (128-wide).
    3. Apply partial RoPE using **`group_start_pos`** (the position of token `4b` — NEVER average rotated keys or average positions!).
    4. Write to `compressed_k[layer][b]`.
  - **Chunk boundary preservation**: If a prefill chunk ends with `tail_len ∈ {1, 2, 3}`, save the raw tail + `group_start_pos`; the next chunk or decode token appends to the tail until 4 tokens complete the group!

#### C. Chunked Indexer Scoring & Top-512 Causal Block Selection
- Process queries in bounded chunks (`Q_chunk ≤ 64` or `128`) so selection indices `[Q_chunk, 2052]` (`8,208 B/row`, ≤ 1 MiB total!) never blow up VRAM on long prompts.
- For query `t` at logical position `pos_t`:
  - Complete causal blocks are `b ∈ [0, floor(pos_t / 4))` (strictly earlier complete blocks; the group containing `pos_t` itself is handled via the incomplete/current-group tail of `1..4` causal tokens — verify exact boundary rule for `pos_t % 4 == 3` in Phase 0 against HF reference!).
  - Score each valid causal block `b`:
    `score[t, b] = sum_{h=0..3} ReLU(dot(index_q[t, h], compressed_k[b])) / sqrt(128.0f)` (FP32).
  - Select top `min(num_complete_blocks, 512)` blocks with deterministic tie-breaking (e.g., lower block index wins; verify exact PyTorch `topk` tie order in Phase 0!).
  - Expand each selected block `b` to its 4 token indices `{4b, 4b+1, 4b+2, 4b+3}` (≤ 2,048 tokens) + append the `≤ 3` (or `≤ 4`) valid causal tokens from the current incomplete group → write `selected_indices[t, 0..2050]` (invalid slots padded with `-1`) + `valid_count[t]` at slot `2051`.

#### D. Sparse Main GQA Attention (`16 Q / 2 KV`, `d = 256`)
- Each query `t` attends ONLY over its `valid_count[t] <= 2051` selected KV indices (gather K and V from `QwenKvCacheAllocator` by `selected_indices[t, j]`).
- Scale `1 / sqrt(256) = 1/16`, online FP32 softmax, multiply output elementwise by `sigmoid(gate[t, qh])`, project via `O (4096 → 2048)`.
- Notice: even at 1M context, main attention work per token is **bounded at ≤ 2,051 keys**! Only the lightweight indexer scan (`128`-wide compressed keys every 4 tokens = 250k blocks at 1M) grows linearly with context.

### 2.5 MoE Block (All 40 Layers)
- **Router** (Persistent `W_router [256, 2048]`):
  - Compute FP32 logits `[T, 256]` → FP32 softmax → deterministic **top-8** selection (lowest expert ID breaks ties) → renormalize `w[j] /= sum(w)`.
- **Shared Expert** (Persistent):
  - `shared_gate = sigmoid(dot(W_shared_gate, x))` (`[T, 1]`)
  - `shared_out = shared_gate * (W_shared_down * (SiLU(W_shared_gate_proj * x) * (W_shared_up_proj * x)))`.
  - Runs on GPU while host prepares the routed expert wave (zero idle gap!).
- **Routed Experts** (Offloadable via `ReadOnlyBufferManager` — Plan 01):
  - For `T = 1` (decode): 8 unique experts, `1` token each → 8 GEMV pairs (`gate_up` fused + `down` with weighted accumulate `routed_out += w[j] * expert_out`).
  - For `T > 1` (prefill / MTP verify): group tokens by active expert into contiguous ranges `(expert_id, token_offset, token_count)` via permutation table `token_perm`, gather `x_grouped = x[token_perm]`, execute wave-by-wave over resident experts from `Qwen4WeightStore::acquire_expert_wave()`, and scatter-accumulate `routed_out[token_perm[i]] += w[i] * y_grouped[i]`!

---

## 3. Portable Luisa DSL Mode (`qwen4_dsl_ops.{h,cpp}`) — DX12 / Vulkan / CUDA

Every single operator above MUST have a clean, self-contained Luisa DSL kernel factory `make_qwen4_*_kernel(...)`, checked dispatch planner `plan_qwen4_*`, and double-precision CPU oracle `ref_qwen4_*`.

### 3.1 Cross-Backend Portability Rules (Mandatory for DX / VK / CUDA)

| Constraint | Backend Affected | Enforcement in `qwen4_dsl_ops` |
|---|---|---|
| **32 KiB max workgroup shared memory** | DX12 (HLSL limit) | Keep all `Shared<T>` allocations ≤ 32 KiB per block (verified by `static_assert` / planner check). |
| **65,535 max dispatch groups per dimension** | DX12 | Any kernel whose 1D grid can exceed 65,535 (e.g., long-context QSA indexer scoring, `lm_head` at large `T`, device N-gram at large `T`) MUST use 2D dispatch `(min(grid, 65535), ceil_div(grid, 65535))` with linear index reconstruction. |
| **Warp collectives** | DX12 / VK / CUDA | Use `warp_is_first_active_lane()` (NEVER `warp_first_active_lane()`), treat `warp_active_bit_mask()` as `uint4`, and query `warp_lane_count()` dynamically rather than hardcoding 32 in portable kernels (support AMD Wave64 on DX/VK!). |
| **No CUDA-only DSL intrinsics** | DX12 / VK | Do NOT emit `async_copy`, PDL, or `set_warp_size(32)` unconditionally in portable DSL kernels. |
| **No atomic float races where avoidable** | All | MoE weighted scatter-add for `T = 1..8`: iterate over the 8 slots per token in a reduction kernel (`y[t, d] = sum_{k=0..7} w[t,k] * expert_buf[t,k,d]`) → **100% deterministic, zero FP atomics!** For prefill waves: accumulate wave partial buffer deterministically per `(token, slot)` then reduce across the 8 slots! |
| **Weight decoding** | All | Word-packed `BufferVar<uint32_t>` + FP32 scale `BufferVar<float>` (BF16: 2/word; FP8: 4/word + grp 64; Q8_0: 4/word + grp 32; W4A16: 8/word + grp 32/64/128), FP32 accumulation. |

### 3.2 Portable DSL Kernel Catalog

1. **Embedding & LM Head**: `embed_replicate4`, `lm_head_gemv_1row`, `lm_head_gemm_mt`
2. **Hyper-Connections**: `hc_branch_rmsnorm`, `hc_pre_mix_decode` (fused small-M), `hc_pre_mix_prefill`, `hc_post_inject`, `hc_final_mix`
3. **PLE / Engram**: `ple_ngram_lookup_device` (all 4 formats, bindless sharded), `ple_kv_norm_gate`, `ple_dilated_conv4_silu_add` (step & chunk)
4. **GDN**: `gdn_conv4_silu_l2norm` (step & chunk), `gdn_gates`, `gdn_recurrent_decode` (4-CTA/head & 1-CTA fused), `gdn_wy_ut_chunk64`, `gdn_sigmoid_gated_rmsnorm`
5. **QSA**: `qsa_prepare_qkv_idx` (split Q/gate, `(1+w)` QK norm, partial MRoPE), `qsa_kv_append`, `qsa_idx_compress_groups`, `qsa_idx_score_blocks`, `qsa_idx_topk512_select` (two-stage block-radix/bitonic top-512 without host sort!), `qsa_sparse_attn_prefill`, `qsa_sparse_attn_decode` (unified split-KV over ≤2051 selected indices + fused `sigmoid(gate)`)
6. **MoE**: `moe_router_topk8` (fused GEMV+softmax+top-8 for decode; GEMM + top-8 kernel for prefill), `moe_gather_tokens`, `moe_expert_swiglu_gemv` (decode/verify M=1..8), `moe_expert_swiglu_gemm_mt` (prefill), `moe_down_gemv` / `moe_down_gemm_mt`, `moe_reduce_slots_add_shared` (deterministic 8-slot weighted sum + `sigmoid(gate)*shared`)
7. **Sampling**: Reuse `dsl_ops` device greedy argmax & device 8-pass radix sampler (32-bit-limb SplitMix64).

---

## 4. CUDA Native NVRTC Mode (`qwen4_nvrtc_ops.{h,cpp}`, `qwen4_nvrtc_kernels.h`)

To deliver peak CUDA performance without DSL/AST/XIR codegen limitations, `--kernel-mode cuda-nvrtc` compiles hand-written CUDA C++ kernels via `device.extension<NativeShaderExt>()` (`NativeShaderLanguage::CUDA_NVRTC`) and dispatches them as `NativeShaderDispatchCommand`s through `QwenCommandBatch`.

### 4.1 Compilation & Lifecycle Design (Following `lc_native_shader` Skill)
- **JIT at engine creation** (with compile times explicitly recorded in `Qwen4EngineInfo::nvrtc_jit_ms` and `QWEN4_ENABLE_BENCHMARK`):
  - `info.language = NativeShaderLanguage::CUDA_NVRTC`
  - `info.source_type = NativeShaderSourceType::SourceCode`
  - `info.optimize = true`, `info.enable_fast_math = false` (preserve exact IEEE FP32 softmax/L2-norm/GDN recurrence!)
  - Explicit `info.block_size` (or `__launch_bounds__`) and `info.push_constant_size` matching scalar uniform struct.
  - Validate reflected binding count and per-argument `Usage` contract (`READ`, `WRITE`, `READ_WRITE`; never `NONE`; `set_allow_usage_override(true)` only when binding a writable arena buffer read-only).
  - Own all shaders in RAII `compute::NativeShader` members of `Qwen4NvrtcOps`, destroyed before `Device`.

### 4.2 CUDA NVRTC Kernel Suite

| Kernel Family | Target Shape / Workload | Key CUDA Hardware Optimizations |
|---|---|---|
| **1. Prefill Tensor-Core GEMM** | Dense projections (GDN/QSA/HC/PLE/LM-head), `M >= 16, N >= 256` | `mma.sync.aligned.m16n8k16` BF16 tensor cores (128×64×32 double-buffered shared memory, 8 warps, FP32 accum), consuming BF16, FP8 (widened in shared), Q8_0 (`bf16_widen` default + optional `int8_mma`/`dp4a` A/B), and W4A16 (vectorized nibble unpack via `lop3`/shift + FP32 scale hoist). Reuses proven patterns from `src\qwen\qwen\native_gemm_kernel.h`. |
| **2. Grouped-MoE Tensor-Core GEMM** | Prefill MoE waves (up to `W` resident experts per wave) | **Device-side expert pointer/view dispatch**: pass wave expert base offsets (within `ReadOnlyBufferManager` sparse arenas!) + `(expert_id, token_start, token_count)` descriptor table in one buffer so **one single kernel launch** computes `gate_up` + fused SwiGLU (or `down`) across ALL experts in the wave! Eliminates up to 256 separate kernel launches per layer! |
| **3. Multi-Row Vectorized Decode GEMV** | Decode (`M = 1`) & MTP Verify (`M = 2..8`) for dense projections, LM head, and routed MoE experts | 128-bit `uint4` coalesced weight loads (`__ldg`), **M accumulators in registers** so each expert weight is read from HBM **once** across all `k+1` MTP verify tokens, warp-shuffle (`__shfl_down_sync`) reductions, fused `gate_up` + SwiGLU + `down` pipeline for `512`-wide experts (the 512 intermediate fits entirely in 2 KiB of shared memory — we can even fuse `gate_up -> SiLU*up -> shared[512] -> down` into **ONE single CTA-level fused expert kernel** for `M = 1..4`!). |
| **4. QSA Indexer & Sparse FlashAttention-2** | 10 QSA layers (prefill & decode) | **a) Indexer Scorer + Top-512**: warp-cooperative 128-wide dot products (`ReLU`), double-buffered compressed-key tiles, warp-level/block-level radix/bitonic top-512 selection entirely in shared memory (zero global sort pass!).<br>**b) Sparse FlashAttention-2**: gathers only the `valid_count <= 2051` selected KV rows into shared-memory tiles, runs `mma.sync` / online-softmax FlashAttention-2 for `16 Q / 2 KV` (`d=256`), and fuses `sigmoid(gate)` epilogue directly before writing output! |
| **5. GDN Native CUDA** | 30 GDN layers | **a)** Fused `conv4 + SiLU + ring_update + Q/K L2-norm + q_scale + beta/g gates`.<br>**b)** Chunk-64 tensor-core WY/UT prefill recurrence (ported & adapted from `native_gdn_kernel.h`).<br>**c)** Decode recurrence with **register-cached `S` rows** + fused **`sigmoid(z)` direct-scale gated RMSNorm**! |
| **6. Fused Hyper-Connections & PLE** | 81 HC modules + Layer 1 PLE | **a)** Fused `hc_branch_rmsnorm + W_down + SiLU + W_up + sigmoid + stream_mean + W_inject` for decode (`M = 1..8`) keeping the 8,192-wide normalized state in shared memory (32 KiB) — eliminates 4 global memory round-trips per HC!<br>**b)** Fused `ple_kv_norm_gate + dilated_conv4_silu_add`.<br>**c)** Optional NVRTC `ple_ngram_lookup_device` with `__ldg` + `__constant__` IQ4_NL LUT. |

---

## 5. Cross-Backend Verification Matrix

| Test Target | Backends | Verification Criteria |
|---|---|---|
| `test_qwen4_ops_ref` | Host CPU | FP64 oracles self-check (exact mathematical identities: GDN chunk-64 WY/UT == step-by-step recurrence to `< 1e-5`; QSA sparse with all blocks == dense causal attention; HC residual preservation). |
| `test_qwen4_ops_dsl` | `dx`, `vk`, `cuda` | Every DSL kernel matches FP64 oracle within tight dtype tolerance (FP32 ops `< 1e-5`, BF16/FP8/Q8/W4 GEMV/GEMM within documented relative RMS), tested across `M = 1, 2, 4, 7, 16, 64, 130` (ragged tails!) and long QSA block counts (`> 512` blocks!). Zero Vulkan validation / sync errors. |
| `test_qwen4_nvrtc` | `cuda` (and negative fail-closed check on `dx`/`vk`) | Every NVRTC kernel matches both DSL and FP64 oracle across BF16/FP8/Q8_0/W4A16; fused decode MoE expert kernel matches unfused `gate_up -> swiglu -> down`; grouped-MoE wave kernel matches per-expert reference. |
| `test_qwen4_offload_e2e` | `dx`, `vk`, `cuda` | Full 40-layer synthetic Qwen4 forward pass (with `ReadOnlyBufferManager` offload churn) produces matching logits across `dx`, `vk`, `cuda` (DSL) and `cuda` (NVRTC), and chunked prefill matches full prefill. |
