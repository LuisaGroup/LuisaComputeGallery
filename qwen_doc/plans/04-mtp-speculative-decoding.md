# Plan 04 — Rule 3: MTP Speculative Decoding & Transactional State Rollback

> **Rule 3 Mandate**: *"provide MTP inference for speculative decoding, also can be disable."*

---

## 1. Toggleable Design & Zero-Cost Disabled Path

MTP (Multi-Token Prediction) is strictly opt-in and toggleable via `Qwen4EngineOptions::enable_mtp` (default `false`; CLI `--mtp` / `--no-mtp`, `--draft-depth <K>` with default `K = 3`, valid `K >= 1`):

- **When `enable_mtp == false` (Disabled)**:
  - `Qwen4Model::load()` ignores `mtp.*` tensors (and succeeds on checkpoints that omit MTP weights).
  - `Qwen4WeightStore` allocates **zero** persistent or offloaded MTP buffers (saves ~0.12 GiB persistent + 1.50 GiB virtual offload in BF16).
  - `Qwen4Engine` allocates **zero** pre-final-mixer `[T, 8192]` hidden history, **zero** GDN/QSA/PLE rollback snapshot buffers, and **zero** multi-row verify logit staging.
  - Decode runs directly through `Qwen4Engine::decode()` with zero branches or overhead.
- **When `enable_mtp == true` (Enabled)**:
  - `Qwen4Model::load()` strictly requires all `mtp.*` tensors (fail-closed with `StatusCode::not_found` if absent).
  - `Qwen4WeightStore` schedules MTP's non-MoE tensors (`fc_hidden`, `fc_embedding`, MTP HC, MTP QSA+Indexer, MTP router, MTP shared expert, MTP final HC) as **`ReadOnlyBufferType::Persistent`** (~0.12 GiB BF16) and MTP's 256 routed experts as **`ReadOnlyBufferType::Offload`** (1.50 GiB BF16 virtual, managed inside the exact same `ReadOnlyBufferManager` budget per Rule 1!).
  - `Qwen4MtpExecutor` drives the target + draft + verify + rollback loop, preserving exact output equivalence with non-speculative decoding under both greedy (`temp == 0`) and fixed-seed stochastic sampling.

### Why MTP Is Especially Valuable for Offloaded Qwen4-35B-A3B
In single-token decode (`T = 1`) under MoE offloading, each cache miss uploads 6 MiB (BF16) / 3.2 MiB (FP8/Q8) / 1.7 MiB (W4) over PCIe for **1 token**. In MTP verification (`T = k + 1`, e.g., `4` tokens), all `k + 1` tokens are verified in **one single target forward pass**:
- Persistent weights (GDN, QSA, HC, shared experts) are read from VRAM **once** for `k + 1` tokens.
- Any offloaded routed expert shared by ≥2 verify tokens is uploaded over PCIe and read from HBM **once** across all those tokens (using the multi-row `M = 2..8` GEMV/GEMM kernels from Plan 03)!

---

## 2. Qwen4 MTP Architecture & Forward Pass (`qwen4_mtp.{h,cpp}`)

### 2.1 Weights & Phase-0 Verification Checklist
Per `qwen_doc\qwen4-35b-a3b-architecture-and-inference-plan.md`, the official HF Transformers file ignores `mtp.*`; the MTP dataflow comes from the vLLM reference and checkpoint layout. Phase 0 MUST freeze from the actual checkpoint + vLLM code:
1. Exact `mtp.*` tensor names and shapes for `fc_hidden` and `fc_embedding` (and their associated RMSNorm weights + `(1+w)` vs direct-scale convention).
2. Exact fusion order between normalized pre-final-mixer 4-stream hidden `[T, 8192]` (`fc_hidden`) and draft token embedding `[T, 2048]` (`fc_embedding`) into the MTP layer's 4-stream input `X_mtp [T, 4, 2048]`.
3. Whether MTP's QSA indexer reuses target-aligned QSA selections or runs its own independent indexer over MTP's QSA cache (default: **run MTP's own independent indexer** until target-selection reuse is mathematically proven equivalent to the vLLM reference!).

### 2.2 MTP Draft Block (`Qwen4MtpDraft`)
Reuses the exact same `Qwen4BackendOps` (both portable DSL and CUDA NVRTC modes!) and `Qwen4WeightStore`:
- Shares target's persistent `token_embd` (`[248320, 2048]`) and untied `lm_head` (`[248320, 2048]`).
- Owns its own 1-layer `Qwen4QsaCache` (1 QSA layer: main KV + compressed index keys + 3-token raw tail + group-start pos).
- **Single draft step (`step_draft`)**:
  1. Inputs: target (or prior draft step's) **pre-final-mixer 4-stream hidden state** `H_in [1, 8192]` + draft input token `tok_in` + position `pos`.
  2. Look up `E = token_embd[tok_in]` (`[1, 2048]`).
  3. Normalize & project `H_in` via `fc_hidden` and `E` via `fc_embedding`, then combine into `X_mtp [1, 4, 2048]`.
  4. Run MTP's 1 decoder layer:
     - MTP Attn HC pre-mix → MTP QSA (indexer + sparse GQA) → MTP Attn HC post-inject
     - MTP MoE HC pre-mix → MTP Router + Shared Expert + Offloaded Routed Experts (via `Qwen4WeightStore::acquire_expert_wave(0, /*is_mtp=*/true, ...)`) → MTP MoE HC post-inject
  5. Save `X_mtp [1, 8192]` as input hidden state for draft step `j + 1` (when `draft_depth > 1`).
  6. Apply MTP's own **final HC mixer** (`4 → 1`) → `[1, 2048]`.
  7. Apply shared **untied `lm_head`** → `draft_logits [248320]`.
  8. Sample `d_j` (greedy or deterministic SplitMix64 stochastic sampling keyed by `(seed, round_idx, draft_step)`).

---

## 3. Speculation Round Lifecycle (`Qwen4MtpExecutor`)

Mirrors the battle-tested fail-closed contract of `src\qwen\qwen\mtp_executor.h` while generalizing to all Qwen4 stateful subsystems.

### 3.1 Session Flow

```text
1. prefill(prompt_tokens) -> initial pending_token:
   - Run target chunked prefill over prompt_tokens.
   - Capture final prompt token's pre-final-mixer 4-stream hidden state H_last [1, 8192]
     (and, if incremental draft state is built at prefill, feed prompt hidden states into
      Qwen4MtpDraft's 1-layer QSA cache so MTP has full prompt KV/indexer history!).
   - Sample initial `pending` token from last-position target logits.

2. round(pending, sample_opts) -> Qwen4MtpRoundResult { emitted, next_pending, accepted }:
   a) SNAPSHOT PHASE (before any target mutation):
      Snapshot ALL mutable target state at logical position `pos0`:
        - 30 GDN FP32 recurrent states (D2D copy, 60 MiB)
        - 30 GDN conv4 rings (D2D copy, 1.41 MiB)
        - 10 QSA indexer incomplete-group tails (10 * 3 * 256 vals = 15 KiB) + tail_len + group_start_pos + compressed_block_count
        - 10 QSA main KV logical length (= pos0) & FP8 KV block-scale tail (if FP8 KV enabled)
        - Layer-1 PLE dilated-3 conv4 ring (D2D copy, 144 KiB) + 2-token host n-gram history (16 B)
        - MRoPE logical position / deltas
      Snapshot MTP draft's own 1-layer QSA state at `pos0` (if incremental).

   b) DRAFT PHASE (zero target mutation; failures leave target clean!):
      Starting from `(H_prev = H_last, tok = pending, pos = pos0)`:
      For j = 1 .. K:
        draft_logits[j], H_draft[j] = mtp_draft.step(H_prev, tok, pos)
        d[j] = sample(draft_logits[j], sample_opts, draw_key(round, j))
        H_prev = H_draft[j]; tok = d[j]; pos += 1

   c) TARGET VERIFY PHASE (single chunked forward pass of M = K + 1 tokens):
      verify_tokens = [pending, d[1], ..., d[K]]
      - Note: Host-mode PLE N-gram lookup runs via luisa::fiber for all K+1 tokens
        overlapped with Layer 0! (Using exact pre-verify 2-token history!)
      - Run target forward over `verify_tokens`:
        * Produces target logits for ALL K + 1 rows: `target_logits[0 .. K]`
        * Captures target pre-final-mixer 4-stream hidden states for ALL K + 1 rows:
          `target_H[0 .. K]` (`[K+1, 8192]`)

   d) ACCEPTANCE PHASE (reusing src\qwen\qwen\speculative.h verbatim!):
      - Greedy (temp == 0): accept longest prefix where `d[j] == argmax(target_logits[j-1])`;
        bonus = `argmax(target_logits[a])`.
      - Stochastic (temp > 0): exact rejection sampling `qwen_speculative_accept()` with
        residual distribution `max(p_target - p_draft, 0)` on first rejection (or normal
        sample from `target_logits[K]` on full acceptance).
      - Result: `a ∈ [0, K]` accepted drafts; `emitted = [pending, d[1] .. d[a]]` (`a + 1` tokens);
        `next_pending = bonus`; `H_last = target_H[a]` (exact pre-final-mixer hidden state of last
        accepted token!).

   e) COMMIT / TRANSACTIONAL ROLLBACK PHASE:
      - If `a == K` (ALL K drafts accepted!):
        * Target state is ALREADY at `pos0 + K + 1` — **ZERO rollback, ZERO replay!**
        * Advance MTP draft QSA cache with accepted target hidden states `[0 .. K]`.
      - If `a < K` (partial or zero acceptance):
        * **Restore** target snapshot back to `pos0`:
          - D2D restore 30 GDN recurrent states + 30 GDN conv4 rings
          - D2D restore Layer-1 PLE dilated-3 conv4 ring + host 2-token n-gram history
          - Restore 10 QSA logical lengths, compressed block counts, and 10 QSA incomplete-group tails
            (plus FP8 KV block-scale tail if FP8 KV is active; BF16/F32 main KV rows `>= pos0` are
             overwritten cleanly during replay and never read past logical length!)
        * **Replay** ONLY the `a + 1` emitted tokens `[pending, d[1] .. d[a]]` through target
          (skipping LM head because `next_pending` and `H_last = target_H[a]` are already known!).
        * Roll back & advance MTP draft QSA cache to exact position `pos0 + a + 1`.
```

### 3.2 Complete Transactional Rollback Inventory (Zero State Leakage!)

Every single stateful buffer in Qwen4-35B-A3B MUST be accounted for during rollback:

| Stateful Subsystem | Storage Size | Rollback Mechanism | Pitfall Avoided |
|---|---:|---|---|
| **30 GDN FP32 Recurrent States** | 60.0 MiB (device) | D2D snapshot before verify → D2D restore + replay `a+1` tokens on `a < K` | Un-reverted delta-rule decay corrupts all future tokens |
| **30 GDN Conv4 History Rings** | 1.41 MiB (device) | D2D snapshot → D2D restore + replay | Stale conv4 taps from rejected draft tokens |
| **10 QSA Main KV Cache** | Linear in `pos` (device) | Reset logical `kv_len = pos0` (+ restore FP8 tail block scales if FP8 KV); replay overwrites `[pos0, pos0+a]` | Stale KV rows beyond logical length are never selected |
| **10 QSA Compressed Index Keys** | Linear in `pos/4` (device) | Reset `compressed_blocks = floor(pos0 / 4)`; replay overwrites any newly completed 4-token blocks | Rejected draft completing a 4-token group would permanently pollute `compressed_k[b]`! |
| **10 QSA Incomplete-Group Tails** | 15 KiB (`10×3×256`, device/host) | Snapshot exact `raw_k_tail`, `tail_len`, `group_start_pos` → restore before replay | Group boundary crossed during `[pos0, pos0+K]` must revert to exact pre-verify partial group! |
| **Layer-1 PLE Dilated-3 Conv4 Ring** | 144 KiB (device) | D2D snapshot (9 samples × 8192 ch) → D2D restore + replay | Dilation-3 taps reach 9 tokens back; rejected drafts corrupt 9 future steps if not restored! |
| **Layer-1 PLE 2-Token History** | 16 B (host) | Copy `(prev2, prev1)` on host → restore before replay | Rejected draft containing an EOS reset token would falsely clear n-gram history! |
| **MRoPE Position / Deltas** | 32 B (host) | Reset `pos = pos0` → advance by `a + 1` | Position drift between target and draft |
| **MTP 1-Layer QSA State** | ~1/10 of QSA | Reset MTP QSA logical len/blocks/tail to `pos0` and advance by `a + 1` | Draft drift across consecutive speculation rounds |

### 3.3 Failure & Poisoning Contract
- Failures before verify starts (e.g., invalid draft depth, OOM during draft): target state is untouched; session stays usable.
- Failures mid-verify or mid-rollback: clear `_has_session = false` (poison session) and return error `Status` so callers can never silently continue on corrupted recurrent state; calling `prefill()` cleanly resets the session.

---

## 4. MTP Verification & Edge-Case Test Plan (`test_qwen4_mtp`)

Run across **`dx`**, **`vk`**, and **`cuda`** (DSL and CUDA NVRTC modes):
1. **Disabled-Mode Isolation**: Verify `enable_mtp = false` loads zero `mtp.*` tensors, allocates zero snapshot bytes, and produces identical output on checkpoints with or without `mtp.*`.
2. **Greedy Equivalence**: Generate 64 tokens with `enable_mtp = true` (`draft_depth = 1, 3, 5`) vs `enable_mtp = false` → **100% token-for-token identical output**.
3. **Forced Rejection At Every Position `a ∈ {0, 1, ..., K}`**: Inject deterministic mock draft perturbations forcing rejection at `a = 0` (all rejected), `a = 1`, `a = K - 1`, and `a = K` (all accepted) → verify post-round hidden state, GDN state, QSA compressed blocks/tails, PLE conv ring, and PLE 2-token history match non-MTP reference bit-for-bit (within FP32 replay tolerance).
4. **Boundary Crossings Under Rollback**:
   - **QSA 4-token group boundary**: `pos0 % 4 == 2`, draft crosses `pos0 + 2` (completing a block) and gets rejected at `a = 0` → verify `compressed_k` and `raw_k_tail` revert cleanly.
   - **PLE EOS reset inside rejected draft**: draft proposes PLE EOS sentinel at `d[1]` and gets rejected → verify target's PLE predecessor history was NOT reset!
5. **Stochastic Acceptance**: Fixed-seed statistical sanity test verifying `qwen_speculative_accept` residual distribution and no double-sampling of the bonus token.
