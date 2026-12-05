# Qwen4-35B-A3B: Model Architecture and Inference Implementation Plan

## 1. Purpose and scope

This document introduces the Qwen4-35B-A3B architecture and defines an implementation plan for local inference. The primary target is **llama.cpp/GGML with GGUF weights**, because the accompanying README and `engram/` directory describe two-file GGUF quants, swappable n-gram tables, CPU/SSD placement, and llama.cpp's `--ple` option. Hugging Face Transformers is the semantic reference and correctness oracle.

The implementation should be developed in this order:

1. exact tokenization and tensor/checkpoint interpretation;
2. a correct text-only reference forward pass;
3. recurrent and sparse caches, chunked prefill, and decode;
4. GGUF quantization and external Engram loading/offload;
5. optimized kernels and continuous batching;
6. optional MTP speculative decoding;
7. image/video support and production serving features.

A fast implementation that disagrees with the reference is not considered complete. MTP, quantization, kernel fusion, and offload must remain separable from the baseline implementation so that errors can be isolated.

## 2. Sources and conventions

### 2.1 Primary inputs

- Repository root [`README.md`](../README.md): model overview, local GGUF deployment, Engram offload, and optional MTP.
- [`engram/README.md`](../engram/README.md): GGUF table shape, sizes, precisions, relative RMSE, `--ple`, split-file behavior, and manual replacement.
- [`engram/set_split.py`](../engram/set_split.py): in-place update of GGUF `split.no` and `split.count` metadata.
- Official model card: <https://huggingface.co/Qwen/Qwen4-35B-A3B>.
- Official checkpoint files consulted for exact values:
  - [`config.json`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
  - [`generation_config.json`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/generation_config.json)
  - [`model.safetensors.index.json`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/model.safetensors.index.json)
  - [`README-tokenizer.md`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md)
- Unsloth's linked deployment guide for mmap/lazy loading and MTP integration details: <https://unsloth.ai/docs/models/qwen4>.

### 2.2 Semantic references

For equations and module order, use the official Transformers implementation:

- <https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py>
- <https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py>

For optimized-runtime behavior, the local vLLM Qwen4 experimental implementation under `vllm/models/qwen4_exp/` is useful as a second reference, especially for paged QSA caches, pinned-host Engram lookup, and MTP rollback. It must not override the official model definition. The official Transformers file does **not** implement the released MTP forward pass—it ignores `mtp.*` on ordinary model loading—so the MTP dataflow in Section 6.9 comes from the vLLM implementation and checkpoint layout and needs a separate golden serving reference.

The checkpoint and source repositories can change on `main`; an implementation release should pin and test a specific model revision and reference-code commit.

### 2.3 Notation

- `T`: number of tokens in the current forward call.
- `H = 2048`: ordinary language-model hidden width.
- `C = 4`: number of hyper-connection residual streams.
- `X`: multi-stream hidden state, logically `[T, C, H]`, stored in checkpoint-native branch-major order as `[T, C*H]`.
- Layer numbers in prose are one-based; array indices are zero-based.
- Bytes use KiB/GiB for powers of two. The Engram README's file sizes use decimal GB (`10^9` bytes).

## 3. Executive architectural summary

Qwen4-35B-A3B is a post-trained causal language model with a vision encoder. Its name describes the main sparse language model: approximately **35B parameters with about 3B activated per token**. This excludes approximately **20B n-gram embedding parameters** and **2B MTP parameters**. The released BF16 checkpoint is reported as about **57B parameters**; its safetensors index records **113,646,523,896 bytes** across 33 files, approximately **105.84 GiB**. The published per-component counts are rounded accounting labels and should not be forced to sum exactly; use the tensor index, not the `2B MTP` label, for storage allocation.

The design combines five ideas:

1. **Hybrid sequence mixing:** 30 Gated DeltaNet linear-attention layers alternate with 10 Qwen Sparse Attention (QSA) layers.
2. **Sparse feed-forward computation:** every decoder block uses 256 routed experts, selects eight per token, and also evaluates one shared expert.
3. **Four-stream gated residuals:** learned low-rank gates mix four hidden streams before each block and inject each block output back into all four streams.
4. **Hashed n-gram features (PLE/Engram):** the second decoder layer augments all four streams using a very large, separately offloadable table of bigram/trigram embeddings.
5. **Multi-token prediction:** one additional indexed-attention/MoE layer can draft tokens for speculative verification by the main model.

The native context limit is **1,048,576 tokens**. This is a model capability, not a promise that an unoptimized implementation can afford that context. Main KV storage, QSA side caches, temporary top-k buffers, activations, model weights, and Engram I/O must all be budgeted separately.

## 4. Configuration at a glance

| Component | Qwen4-35B-A3B value |
|---|---:|
| Top-level architecture | `Qwen4MoeForConditionalGeneration` |
| Language hidden size | 2,048 |
| Internal residual state | `4 x 2,048 = 8,192` features |
| Token vocabulary | 248,320, padded |
| Token embedding / LM head | Separate, untied matrices |
| Decoder layers | 40 |
| Layer pattern | 10 repetitions of 3 Gated DeltaNet layers + 1 QSA layer |
| Native context | 1,048,576 tokens |
| RMSNorm epsilon | `1e-6` |
| GDN Q/K heads | 16 |
| GDN V heads | 32 |
| GDN head dimensions | Q/K = 128, V = 128 |
| GDN short convolution | Depthwise, kernel 4, SiLU |
| QSA main attention | 16 Q heads, 2 KV heads, head dimension 256 |
| QSA main RoPE | First 64 dimensions, theta `10,000,000` |
| QSA indexer | 4 query heads + 1 shared key head, dimension 128 |
| QSA compression | Mean of groups of 4 token keys |
| QSA budget | 512 complete blocks = 2,048 tokens, plus up to 3 tail tokens |
| Routed experts per MoE | 256 |
| Active routed experts | Top 8, with selected probabilities renormalized |
| Shared expert | 1, always evaluated and sigmoid-gated |
| Expert intermediate size | 512 |
| Expert network | SwiGLU/SiLU gated MLP |
| Hyper-connections | 4 streams, mixer bottleneck rank 256 |
| PLE/Engram location | One-based decoder layer 2, zero-based index 1 |
| N-gram orders | Bigram and trigram |
| N-gram heads | 8 per order, 16 total |
| N-gram table | 160,003,584 rows x 128 values |
| PLE projection width | 16 x 128 = 2,048 |
| PLE short convolution | 8,192 channels, kernel 4, dilation 3, SiLU |
| MTP | 1 indexed-attention/MoE layer, trained for multi-step use |
| Vision encoder | 27 blocks, width 1,152, 16 heads |
| Vision patch embedding | 3D convolution, temporal patch 2, spatial patch 16 |
| Vision output | 2,048, aligned with the language embedding width |

The raw configuration calls every fourth layer `full_attention`; current reference code normalizes this to `indexed_attention`. An implementation must not replace these layers with ordinary dense causal attention merely because of the serialized label.

## 5. End-to-end language dataflow

```text
Token IDs and media metadata
        |
        +--> reference Qwen4 tokenizer / chat encoding
        |
        +--> optional vision encoder --> visual embeddings
        |                                      |
        +--------------------------------------+--> input embeddings [T, 2048]
                                                   |
                                                   +--> replicate to X [T, 4, 2048]
                                                   |
                              for layer l = 1 ... 40:
                                                   |
                     if l == 2: X <- X + PLE/Engram(X, token IDs, cache)
                                                   |
                     X, a, A = gated_mix(X, attention_HC)
                     a = GatedDeltaNet(a)  OR  QSA(a)
                     X = A + inject(attention_HC, a)
                                                   |
                     X, m, M = gated_mix(X, MoE_HC)
                     m = RoutedMoE(m) + SharedExpert(m)
                     X = M + inject(MoE_HC, m)
                                                   |
                              end for
                                                   |
                     h = final_gated_mix(X) [T, 2048]
                     logits = untied_LM_head(h) [T, 248320]
```

Inference does not need dropout, router auxiliary loss, training labels, or gradient checkpointing. It does need the exact normalization, gate, cache, and routing semantics. The text stack is bias-free: attention Q/K/V/O, GDN projections and convolution, PLE projections and convolution, routers, and experts have no bias parameters. The vision tower's LayerNorm and linear/convolution bias behavior is separate and must be preserved.

## 6. Detailed architecture

### 6.1 Tokenization and chat encoding are part of correctness

Qwen4 uses the Qwen3.5 BPE vocabulary and ships a reference tokenizer/processor based on `tiktoken`. The recommended path uses `trust_remote_code=True` and the reference `encoding_qwen4.py` protocol.

The Jinja files under `tokenizer-compat/` can render the same visible chat text without producing the same token IDs. The reference protocol distinguishes control tokens from ordinary text at the ID level. Therefore, a runtime can have a perfect neural forward pass and still behave incorrectly if it tokenizes a Jinja-rendered compatibility prompt conventionally.

Implementation requirements:

- Use the reference tokenizer as the primary path.
- Preserve control-token identity rather than treating delimiters as ordinary text.
- Parse generated IDs into content, reasoning content, and tool calls with the reference response parser or an exact port.
- Keep generation stop handling separate from PLE's segment-boundary token. `generation_config.json` lists EOS IDs `[248046, 248044]`; the text configuration supplies the EOS value used by PLE semantics.
- Support `reasoning_effort = xhigh | high | low | off` and `preserve_thinking`. The default is thinking mode with high effort. `enable_thinking=False` is equivalent to `off`.

### 6.2 Token and output embeddings

The token embedding has shape `[248320, 2048]`, containing 508,559,360 values. The input embedding is repeated four times to form the initial hyper-connection state:

```text
E[t] = token_embedding[input_id[t]]
X[t] = [E[t], E[t], E[t], E[t]]
```

The repetition is branch-major: all 2,048 features of branch 0 precede those of branch 1, and so on. Accidentally interleaving individual features changes every subsequent projection.

The output head is also `[248320, 2048]`, but `tie_word_embeddings=false`; it must not share storage with the input embedding. Compute only the required last-position logits during ordinary single-token decode rather than materializing logits for the entire prompt.

### 6.3 Four-stream gated residual connections

Each decoder layer has two independent gated-residual modules: one around sequence mixing and one around the MoE. A final mixer, without an output-injection projection, reduces the four streams to one 2,048-wide state for the LM head.

For `X` with shape `[T,4,2048]`:

1. Normalize each 2,048-wide branch independently. The affine weights have 8,192 entries, but normalization statistics are computed per branch.
2. The general RMSNorm convention here is

   ```text
   RMSNorm(x) = x / sqrt(mean(x^2) + eps) * (1 + weight)
   ```

   with accumulation in FP32 before conversion back to the activation dtype.
3. Compute a low-rank gate:

   ```text
   r = SiLU(W_down * normalized_X / 4)       # 8192 -> 256
   G = sigmoid(W_up * r)                     # 256 -> 8192
   G = reshape(G, [T, 4, 2048])
   block_input = mean(G * normalized_X, dim=stream)
   ```
4. Compute four injection weights:

   ```text
   injection = 2 * sigmoid(W_inject * normalized_X / 4)  # 8192 -> 4
   ```
5. After the attention or MoE block produces `y[t]` of width 2,048:

   ```text
   X_next[t,c] = X[t,c] + injection[t,c] * y[t]
   ```

This is not a conventional single residual `x + y`. The residual used in the addition is the **un-normalized** input `X`; normalized values are used for gates and block input. Keeping the pending `(X, block_output, injection)` tuple until the next mix is a valid optimization, but PLE addition and pipeline-stage transfers must materialize the pending state first.

### 6.4 Gated DeltaNet sequence mixer

Thirty layers use Gated DeltaNet (GDN), a causal recurrent linear-attention mechanism with a fixed-size state.

#### Projections and convolution

For an input width of 2,048:

- Q projection: `2048 -> 16*128 = 2048`.
- K projection: `2048 -> 2048`.
- V projection: `2048 -> 32*128 = 4096`.
- Output gate `z`: `2048 -> 4096`.
- Update projections `b` and `a`: each `2048 -> 32`.

Q, K, and V pass through a depthwise causal convolution with 8,192 channels and kernel size 4, followed by SiLU. Its ordinary decode history is three values per channel. Q and K are L2-normalized per head in FP32 as `x * rsqrt(sum(x^2) + 1e-6)`—note the sum, not mean, and epsilon inside the root. Each Q/K head serves two consecutive V heads. After L2 normalization, Q is additionally scaled by `1/sqrt(128)`.

The gates are:

```text
beta = sigmoid(b)
g = -exp(A_log) * softplus(a + dt_bias)
```

`g <= 0` is log decay. `A_log`, `dt_bias`, beta, and decay calculations need the reference's FP32 behavior.

#### Recurrent form

For one V head, let `S` have shape `[128,128]` with key dimension first. At token `t`:

```text
S_bar = exp(g_t) * S_previous
prediction = S_bar^T * k_t
S_t = S_bar + beta_t * outer(k_t, v_t - prediction)
o_t = S_t^T * q_t
```

The current token updates the state before its output is read. A chunked prefill implementation may algebraically condense several delta-rule updates into matrix operations, but it must reproduce this recurrence and the final state. The official reference uses a chunk size of 64 for its chunked implementation.

After recurrence, each 128-wide V-head output passes through gated RMSNorm using `z`, with **sigmoid** output gating (`output_gate_type=sigmoid`). This gated norm uses its stored scale directly; it should not be confused with the `(1 + weight)` convention of the other Qwen4 RMSNorm module. The 32 outputs are flattened to 4,096 features and projected back to 2,048.

#### State size per sequence, without tensor parallelism

- Recurrent state per GDN layer: `32*128*128*4 = 2 MiB` in FP32.
- Across 30 GDN layers: **60 MiB**.
- BF16 convolution history per layer: `8192*3*2 = 48 KiB`.
- Across 30 layers: **1.40625 MiB**.

These states are constant with context length. Speculative decoding requires additional snapshots or per-step state slots. The reference GDN path can retain intermediate recurrent states for the last requested positions; these are useful fixtures for implementing and testing rollback.

### 6.5 Qwen Sparse Attention (QSA)

Ten layers—4, 8, 12, ..., 40 in one-based numbering—use QSA. QSA has two coupled paths: a small indexer chooses historical token positions, and the main GQA attention computes only over those positions.

#### Main attention path

- Q has 16 heads of dimension 256: 4,096 features.
- K and V each have 2 heads of dimension 256: 512 features each.
- Each KV head is shared by eight Q heads.
- The Q projection produces **twice** the Q width. Within each head it is split into a 256-wide query and a 256-wide output gate.
- Q and K receive per-head RMSNorm using the `(1 + weight)` convention; indexer Q/K norms use the same convention over 128 dimensions.
- Only the first 64 of 256 dimensions receive RoPE (`partial_rotary_factor=0.25`), with theta `10,000,000`.
- Main attention scale is `1/sqrt(256) = 1/16`; softmax accumulates in FP32 in the reference.
- Attention output is multiplied elementwise by `sigmoid(gate)` before the `4096 -> 2048` output projection.

For multimodal input, use interleaved MRoPE with sections `[11,11,10]`; these sum to 32, half of the 64 rotary dimensions. Text-only positions broadcast the same logical position across the three MRoPE axes.

#### Indexer path

The indexer projection is `2048 -> (4+1)*128 = 640`:

1. Split into four 128-wide index queries and one shared 128-wide raw key.
2. RMSNorm each query and apply the same partial RoPE composition as the main attention.
3. Retain each raw token key. Form non-overlapping groups of four valid tokens.
4. For each **complete** group, mean-pool the four raw keys, apply key RMSNorm, then apply RoPE using the **group-start** position. Do not average already-rotated keys or average position IDs as a substitute.
5. Score compressed block `b` for query `t`:

   ```text
   score[t,b] = sum_h ReLU(dot(index_q[t,h], compressed_k[b])) / sqrt(128)
   ```

6. Select at most 512 complete causal blocks and expand them into at most 2,048 token indices.
7. Append the valid tokens in the current incomplete group outside that budget: at most three extra positions. Pad unavailable selections with an invalid-index sentinel and track the valid count.

The indexer needs compressed complete-block keys, an incomplete-group tail, and group-start RoPE information. A paged implementation may additionally retain every raw index key, as the local vLLM design does; the HF reference can instead retain the raw tail needed to finish the next group. The tail carries raw key + cos + sin values (128 + 64 + 64 values per token), so position metadata is part of its state. The main path still needs ordinary K/V for every cacheable token. Sparse selection reduces main-attention work but does not eliminate KV storage or the indexer's prefill scoring work.

A compact runtime selection row can hold `2048 + 3 = 2051` int32 token indices plus one int32 valid count. Do not materialize such rows for an entire million-token prefill; process queries in chunks.

### 6.6 Mixture-of-Experts feed-forward network

Every decoder block replaces a dense FFN with a sparse MoE:

```text
router_logits = W_router * x              # 2048 -> 256
router_probs = softmax(router_logits)     # FP32
indices, weights = top_k(router_probs, 8)
weights = weights / sum(weights)

routed = sum_j weights[j] * Expert[indices[j]](x)
shared = sigmoid(W_shared_gate * x) * SharedExpert(x)
y = routed + shared
```

Each expert is a SiLU-gated MLP:

```text
Expert(x) = W_down * (SiLU(W_gate*x) * (W_up*x))
```

with intermediate width 512 and no biases.

Useful parameter accounting:

- One expert has `3*2048*512 = 3,145,728` parameters.
- The 256 routed experts in one layer contain about 0.805B parameters.
- Across 40 main layers, routed experts account for about 32.21B parameters before counting attention, shared experts, embeddings, and other modules.
- Eight routed experts plus the shared expert touch about 28.31M expert parameters per layer, excluding routers and the attention path.

Only a small fraction of expert weights is used by a token, but **all experts must remain addressable**. For batched inference, group tokens by selected expert to reuse weights. Use stable router tie handling in deterministic tests. The shared expert is not an optional ninth routed choice; it is always evaluated and separately gated.

### 6.7 PLE and the Engram n-gram table

The second decoder layer contains Per-Layer Embedding (PLE), called Engram in the GGUF packaging. It runs before that layer's attention gated-residual mix and adds its result directly to every hyper-connection stream.

#### Hash layout

There are two n-gram orders and eight independently embedded hash-modulus heads per order. The heads in one order share the same XOR-mixed token hash but use different prime moduli, offsets, and embedding rows:

```text
16 heads = 8 bigram heads + 8 trigram heads
16 * 128 values/head = 2048 features/token
```

The model card's `10,000,000` n-gram vocabulary value is the **base size used to derive each head's prime-sized hash space**, not the total table row count. The combined 16-head table, padded to a multiple of 512, has **160,003,584 rows**. At 128 values per row it contains:

```text
160,003,584 * 128 = 20,480,458,752 values
```

For an n-gram of order `n`, each head computes conceptually:

```text
mixed = XOR_i(token[t-i] * multiplier[i]), i = 0 ... n-1
row_id = head_offset + remainder(mixed, head_prime_size)
```

The current token and up to two predecessors are required. Missing predecessors use the EOS sentinel, and predecessor history is reset at EOS and packed-sequence boundaries. Padding must be handled as in the reference so that padded tokens do not leak into lexical history.

Important implementation details:

- Load or exactly reproduce the checkpoint's three odd multipliers, 16 prime sizes, and 16 offsets.
- Match signed 64-bit checkpoint semantics, including multiplication overflow and nonnegative remainder by a positive prime. In C/C++, perform wrapping arithmetic with unsigned 64-bit operations, explicitly recover the signed bit pattern, and implement mathematical remainder; signed overflow is undefined behavior.
- Preserve head order: eight bigram heads followed by eight trigram heads.
- Preserve two-token history across chunked prefill and decode.
- The safetensors checkpoint divides the table into 128 row shards named `ngram_embedding.shard_0.weight` through `shard_127.weight`; GGUF exposes the combined tensor as `per_layer_token_embd.weight`.

#### Feature injection

After 16 row lookups per token:

1. Gather `[T,16,128]` values and flatten to `[T,2048]`.
2. Project to one key per residual stream: `2048 -> 8192`.
3. Project to one shared value: `2048 -> 2048`.
4. Normalize keys and the current multi-stream queries independently per 2,048-wide branch.
5. For each branch compute:

   ```text
   d = dot(normalized_key, normalized_query) / sqrt(2048)
   g = sign(d) * sqrt(max(abs(d), 1e-6))
   gated_value = sigmoid(g) * value
   ```
6. Add a depthwise causal convolution to the gated value. The convolution operates on `norm_conv(gated_value)`, has 8,192 channels, kernel 4, dilation 3, and SiLU activation. Its history length is `(4-1)*3 = 9` samples per channel.
7. Return the 8,192-wide result and add it to `X` before the attention mix.

The BF16 PLE convolution state is `8192*9*2 = 144 KiB` per sequence; two int64 token-history entries add 16 bytes, excluding allocator and speculative-state overhead.

#### Why this table changes systems design

The table performs random row gathers rather than a large dense matrix multiplication over all 20B values. It can therefore live in host RAM or memory-mapped SSD storage while only selected rows reach the accelerator. There is still lookup, projection, gating, convolution, dequantization, and I/O work; “no accelerator-memory overhead” should be read as a deployment capability, not as zero runtime cost.

Ignoring duplicate rows and operating-system read amplification, the logical gathered payload per token is:

| Table format | Bytes per 128-value row | Payload for 16 rows/token |
|---|---:|---:|
| BF16 | 256 | 4,096 bytes |
| Q8_0 | 136 | 2,176 bytes |
| Q5_1 | 96 | 1,536 bytes |
| IQ4_NL | 72 | 1,152 bytes |

Real SSD traffic can be much larger because one row may require a page or block read. Deduplication, request coalescing, asynchronous prefetch, and an optional hot-row cache are therefore important optimizations.

### 6.8 Final mixing and logits

After layer 40, a final gated-residual mixer performs normalization and low-rank gated averaging but has no block-injection projection. It produces `[T,2048]`, which the untied LM head maps to `[T,248320]`.

For cached generation, only the last non-padding position normally needs logits. For MTP verification, retain target hidden states and logits at all positions needed to evaluate the proposed tokens and produce the bonus token.

### 6.9 Multi-Token Prediction (MTP)

The checkpoint includes one additional indexed-attention/MoE layer, approximately 2B parameters, trained with multi-step prediction. It has its own QSA, MoE, and hyper-connection weights but shares the main token embedding and LM output layer.

At a high level, the draft path:

1. receives the target model's pre-final-mixer four-stream hidden state;
2. normalizes and projects that hidden state with `fc_hidden`;
3. normalizes and projects the draft-position token embedding with `fc_embedding`;
4. injects the embedding branch and runs the extra QSA + MoE decoder layer;
5. applies its final hyper-connection mixer and shared LM head to propose a token;
6. reuses the same MTP layer for further draft steps, carrying its own multi-stream state.

The target model then verifies the proposed sequence in one pass. Greedy verification accepts the longest matching prefix; stochastic speculative sampling must use a statistically correct acceptance rule. Verification also produces the next bonus token when appropriate.

MTP is optional. It is correct only if cache semantics are transactional:

- snapshot or separately address every target and draft cache before drafting;
- commit exactly the accepted prefix;
- roll back rejected QSA K/V, raw and compressed index state, compression tails, GDN convolution/recurrent states, PLE convolution state, and n-gram token history;
- keep target and MTP position alignment explicit;
- ensure accepted-token output matches non-speculative decoding under the same sampling rule.

Draft depth should be tuned by measuring acceptance and end-to-end tokens/s, not assumed to be universally beneficial.

### 6.10 Vision encoder and multimodal positions

The full model accepts text, images, and video. The vision configuration is:

- 27 noncausal Transformer blocks;
- hidden width 1,152 and 16 attention heads, so head width 72;
- biased QKV and output projections;
- pre-LayerNorm residual blocks;
- MLP intermediate width 4,304 with `gelu_pytorch_tanh`;
- full axial 2D RoPE in vision attention;
- 3D patch convolution over RGB with temporal patch 2 and spatial patch 16;
- 2,304 learned position embeddings, a `48 x 48` grid, bilinearly resampled with `align_corners=True`;
- 2 x 2 spatial merging and a final projection to language width 2,048.

Visual embeddings replace/scatter into their corresponding media-token positions before the language model. Language attention then uses three-axis MRoPE positions derived from temporal/height/width grids and text/media ordering. Video timestamp segments and `rope_deltas` must survive cache and chunk boundaries. The released configuration has no deepstack visual injection indices.

A text-only milestone may omit execution of the vision tower, but it must reject media inputs explicitly rather than silently treating placeholders as text.

## 7. Cache and memory budget

### 7.1 Required logical state

| State | Where | Context dependence |
|---|---|---|
| Main K/V | 10 QSA layers + MTP when enabled | Linear in tokens |
| QSA raw index keys | Optional paged-design history in every QSA layer | Linear if fully retained; otherwise only the incomplete tail |
| QSA compressed keys | Every QSA layer | Linear in complete groups of 4 |
| QSA incomplete tail + group-start position | Every QSA layer | Constant per sequence/chunk boundary |
| GDN recurrent state | 30 layers | Constant, FP32 recommended |
| GDN convolution history | 30 layers | Constant |
| PLE convolution history | Layer 2 | Constant |
| PLE two-token context | Layer 2 | Constant |
| MRoPE positions and deltas | Multimodal requests | Linear positions + constant delta |
| MTP rollback/speculative states | Target and drafter | Depends on draft depth |

### 7.2 BF16 QSA storage estimate

This estimate is for the paged design in this plan **with a full raw-index-key history**. Per token, it excludes padding, block tables, allocator overhead, compression tails, and any extra position caches:

- Main K/V: `10 layers * 2 tensors * 2 KV heads * 256 * 2 bytes = 20 KiB`.
- Raw index keys: `10 * 128 * 2 = 2.5 KiB`.
- Compressed keys: approximately `10 * 128 * 2 / 4 = 0.625 KiB/token`.
- Combined estimate with raw-key history: **23.125 KiB/token**, or **23,680 MiB (23.125 GiB)** at 1,048,576 tokens per sequence.

A design retaining only the incomplete raw-key tail can subtract the full-history 2.5 KiB/token, giving 20.625 KiB/token before tail/position overhead. A backend that stores per-token cos/sin values rather than compact position metadata needs more. MTP and concurrent sequences are additional. This estimate explains why “sparse attention” and “3B active parameters” do not imply a small full-context memory footprint.

### 7.3 Weight storage

- BF16 checkpoint payload: about 113.65 GB decimal / 105.84 GiB.
- Engram BF16 table alone: 40.96 GB decimal.
- Quantized GGUF deployments separate the Engram table into file 2 so that its format and placement can be chosen independently of the other weights.
- Runtime memory also includes dequantization workspaces, activations, graph buffers, KV/side caches, pinned buffers, and OS page cache. File size is not peak RAM/VRAM.

Start correctness testing with BF16 states and reference arithmetic. Add quantized main KV, compressed-index FP8, or lower-precision recurrent state only after separate accuracy evaluation.

## 8. GGUF Engram packaging contract

### 8.1 Available table choices

The accompanying `engram/README.md` provides:

| Standalone file | Type | Size (decimal GB) | Median relative row RMSE vs BF16 |
|---|---|---:|---:|
| `Qwen4-35B-A3B-engram-BF16.gguf_file` | BF16 | 40.96 | 0 |
| `Qwen4-35B-A3B-engram-Q8_0.gguf_file` | Q8_0 | 21.76 | 0.0053 |
| `Qwen4-35B-A3B-engram-Q5_1.gguf_file` | Q5_1 | 15.36 | 0.0377 |
| `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` | IQ4_NL | 11.52 | 0.0758 |

The RMSE measurement dequantizes table rows, divides row RMSE by BF16 row RMS, and reports the median over 3,000 random rows. It is a tensor-quality metric, not a guarantee of equal generated text.

The 128-value row width is incompatible with K-quants such as Q5_K and Q6_K that require a multiple of 256. Use Q5_1 and Q8_0 for those fallbacks; do not silently pad or reblock the table and call it the same tensor.

### 8.2 Two-file quant behavior

Every described model quant has two GGUF files. File 2 (`-00002-of-00002.gguf`) contains only `per_layer_token_embd.weight`. Bundled table formats are:

- IQ4_NL for the listed 1-bit through Q4_K_XL quants;
- Q5_1 for UD-Q5_K_S/M/XL;
- Q8_0 for UD-Q6_K, UD-Q6_K_XL, and UD-Q8_K_XL.

With a supporting llama.cpp build:

```text
--ple <standalone-table-file>
```

selects an external table. The main quant can then omit its own second file. A verbose load may report the missing split as expected because it held only the per-layer embedding. Without `--ple`, the ordinary two-file quant still requires its own file 2 and must fail clearly if it is missing.

`-ot per_layer_token_embd=CPU` keeps the table in system RAM rather than VRAM. For SSD-demand loading, the documented llama.cpp path combines mmap/lazy loading with CPU tensor placement. The standalone `.gguf_file` suffix intentionally prevents generic model scanners from auto-loading these files; an explicit `--ple` path should therefore be required.

### 8.3 Manual table replacement

For builds without `--ple`, the supplied `set_split.py` changes only the GGUF split metadata needed to stamp a standalone table as split 2 of 2. It writes zero-based `split.no = idx - 1` and `split.count = cnt`; it does not rewrite tensor bytes.

A production conversion/validation tool should parse GGUF fields structurally, validate tensor name/type/shape, and write a new file or require a backup. The dependency-free script is useful for compatibility testing, but byte-pattern header editing should not be the only long-term tooling.

Required compatibility tests:

- A quant with its bundled table and the same quant with the byte-equivalent standalone table must produce identical output.
- `--ple` must override, not blend with, a bundled table.
- Missing file 2 is accepted only when a valid external table is explicitly supplied.
- Incorrect split numbering, row width, table type, row count, or model architecture must fail before inference.

## 9. Inference implementation plan

### Phase 0 — Freeze the specification and build a golden harness

**Tasks**

1. Pin the Qwen checkpoint revision, tokenizer files, Transformers reference revision, and GGUF source revision.
2. Create a machine-readable architecture manifest from `config.json`; assert every value in Section 4.
3. Build a tensor-name map for token/head embeddings, 40 decoder layers, PLE's 128 shards, QSA indexers, MoE experts, vision, and MTP.
4. Record checkpoint SHA-256 values or repository commit hashes and expected tensor shapes/dtypes.
5. Build small synthetic configurations for unit tests, plus fixtures using selected real checkpoint weights. Do not use randomly initialized full-model outputs as the only correctness test.
6. Save reference intermediate activations for embeddings, each HC mix/combine, GDN, QSA selection and attention, MoE routing, PLE IDs/features, final mixer, and logits.

**Exit gate**

- The harness can compare tensors and integer indices layer by layer and can distinguish prefill, decode, padding, packing, and media positions.

### Phase 1 — Port the tokenizer and response protocol

**Tasks**

1. Integrate the reference BPE/tiktoken tokenizer and control-token IDs.
2. Port chat encoding, reasoning-effort switches, preserved thinking, EOS handling, and tool-call parsing.
3. Test literal delimiter-like text inside user content, typed tool arguments, media messages, and multi-turn history.
4. Expose token IDs and modality/type IDs to the runtime; PLE must receive raw token IDs even when input embeddings were produced elsewhere.

**Exit gate**

- Token IDs and parsed responses match the reference on a versioned golden corpus. Jinja compatibility is tested separately and never assumed to be ID-equivalent.

### Phase 2 — Implement a scalar/text-only reference model

Prefer clear PyTorch or GGML CPU graphs over fused kernels at this stage.

**Tasks**

1. Implement the two normalization conventions and exact dtype conversion points.
2. Implement token embedding repetition, both gated-residual operations, final mixing, and untied logits.
3. Implement MoE with FP32 router softmax, top-8 renormalization, shared-expert gating, and expert accumulation.
4. Implement GDN using the token-by-token recurrence first. Add the depthwise convolution and sigmoid-gated output norm.
5. Implement QSA with straightforward group construction, compressed-key scoring, top-k index expansion, dense gather over selected K/V, and output gating.
6. Implement PLE hashing with golden integer tests, table lookup, key/value projections, transformed-sqrt gate, and dilated short convolution.
7. Disable dropout and all training-only losses. Explicitly reject image/video inputs in this milestone.

**Exit gate**

- Synthetic modules and selected real-weight modules meet calibrated reference tolerances.
- Greedy next-token IDs match the reference on fixed prompts before any quantization or optimization.
- Integer n-gram IDs and QSA indices match exactly.

### Phase 3 — Add caches, chunked prefill, and decode

Define a per-request state object rather than global mutable layer buffers.

```text
RequestState:
    logical_position / MRoPE state
    paged_main_KV[10]
    qsa_raw_keys[10]                 # optional full history; tail is mandatory
    qsa_compressed_keys[10]
    qsa_group_tail[10]
    qsa_group_start_position[10]
    gdn_recurrent_fp32[30]
    gdn_conv_history[30]
    ple_conv_history
    ple_token_context[2]
    optional_mtp_state
```

**Tasks**

1. Implement one-token decode for every stateful operation.
2. Implement prompt prefill from zero state and resumable prefill from nonzero state.
3. Prove all-at-once prefill equals chunks of lengths 1, 2, 3, 4, 5, 7, 64, and irregular chunks, followed by the same decode tokens.
4. Preserve incomplete QSA groups across chunks. Never restart compression at a chunk boundary.
5. Preserve PLE token context and its dilation-3 convolution history across chunks.
6. Add request-independent cache slots and paging for continuous batches; keep per-request logical-to-physical mappings.
7. Initially disable prefix reuse for recurrent/PLE state unless a complete aligned snapshot exists. Recompute safely rather than reusing only KV.

**Exit gate**

- Full and chunked paths agree within tolerance, cache save/restore works, and interleaved requests cannot read one another's state.

### Phase 4 — Implement GGUF conversion and quantized execution

**Tasks**

1. Add a distinct Qwen4 MoE GGUF architecture and versioned metadata for HC, GDN, QSA, PLE, MRoPE, MTP, and vision fields.
2. Map HF tensor layouts explicitly. Record transposes, fused Q/K/V/gate ordering, expert packing, and branch-major HC layout in the converter.
3. Concatenate the 128 Engram shards in row order into `[160003584,128]` logically, then store GGUF's expected `[128,160003584]` dimension order.
4. Keep the Engram as a separately loadable tensor/split. Implement `--ple` and strict table validation.
5. Implement BF16, Q8_0, Q5_1, and IQ4_NL lookup/dequantization; test row starts at every quantization-block boundary.
6. Add quantized expert GEMM/GEMV while retaining accurate router and normalization arithmetic.
7. Validate every advertised model quant with its bundled table and every supported table override.
8. Verify manual split stamping against `set_split.py`; no bytes other than the two metadata values may change.

**Exit gate**

- Converted BF16 GGUF matches the safetensors reference.
- Quantized outputs meet predeclared top-1 agreement/logit/KLD/perplexity thresholds, and all malformed/missing table cases fail safely.

### Phase 5 — Add Engram RAM/SSD offload

**Tasks**

1. Implement three explicit placement modes: device-resident, host/pinned-host resident, and mmap/lazy SSD-backed CPU storage.
2. Compute all 16 n-gram IDs early enough to prefetch rows while preceding work executes.
3. Deduplicate repeated row IDs within a batch and coalesce reads by GGUF storage block where possible.
4. Use bounded asynchronous read queues and reusable output buffers. Never allocate a device copy of the full table during a CPU/SSD lookup.
5. Preserve each row's quant format until lookup/dequantization; do not silently expand a table to BF16 in host memory.
6. Add backpressure and cancellation so slow SSD reads do not create unbounded queues.
7. Optionally add a measured, bounded hot-row cache. Correctness must not depend on cache hits.

**Exit gate**

- Device, RAM, and SSD paths produce equivalent outputs for the same stored table.
- Peak VRAM is independent of table size in CPU mode, and memory/read amplification remain within documented budgets.

### Phase 6 — Optimize without changing semantics

Optimize in measured order:

1. **MoE dispatch:** group tokens by expert, reuse quantized weights, and fuse shared/routed accumulation where safe.
2. **GDN:** add chunk-64 prefill and a fused recurrent decode kernel; keep recurrent accumulation FP32 initially.
3. **QSA:** page main K/V and side caches, fuse normalization/RoPE/group compression, and implement sparse gather attention without dense masks.
4. **QSA prefill:** process query chunks against compressed blocks and immediately reduce to top-k; avoid `[T,T]` masks and full-prompt top-k-index tensors.
5. **PLE:** fuse hash generation, lookup, dequantization, gating, and dilated convolution only after each has independent golden tests.
6. **HC:** fuse pending combine with the next mix, but materialize before PLE, external additions, or pipeline transfer.
7. **LM head:** calculate only needed logits and use vocabulary parallelism for distributed targets.
8. Use CUDA/HIP/Metal/CPU backend specializations only behind a common operator contract and fallback reference path.

**Exit gate**

- Each optimization passes the previous phase's full test suite and publishes before/after TTFT, prefill tokens/s, decode tokens/s, TPOT, peak RAM/VRAM, and SSD traffic.

### Phase 7 — Add MTP speculative decoding

**Tasks**

1. Load the extra QSA/MoE/HC layer and its `fc_embedding`, `fc_hidden`, and normalization weights.
2. Expose the target's pre-final-mixer `[T,8192]` state to the drafter.
3. Implement one draft step, then multi-step reuse with explicit token/hidden alignment.
4. Implement target verification and correct greedy/stochastic acceptance.
5. Add snapshot/commit/rollback for every cache listed in Section 7.1.
6. Reuse target-aligned QSA selections only when the draft/reference algorithm proves this valid; otherwise recompute.
7. Benchmark draft depths with MTP on/off and report acceptance, verification cost, and net speed.

**Exit gate**

- Accepted outputs and state equal non-speculative execution under the same decoding policy; rejection at every draft position is tested, including rejection of all drafts.

### Phase 8 — Add image and video inference

**Tasks**

1. Port preprocessing, grid metadata, patch extraction, vision position interpolation, and media-token scattering.
2. Implement the 27-block vision tower and 2 x 2 merger; keep its biased LayerNorm/GELU semantics distinct from the text tower.
3. Implement text/vision MRoPE position construction, video timestamp splitting, and `rope_deltas` caching.
4. Integrate the GGUF `mmproj` artifact used by the local distribution and validate its precision independently.
5. Test text-only, single-image, multiple-image, video, and mixed-media/multi-turn inputs at several resolutions and chunk boundaries.

**Exit gate**

- Visual embeddings, language MRoPE positions, final logits, and parsed responses match the reference on versioned fixtures.

### Phase 9 — Serving, observability, and release hardening

**Tasks**

1. Add continuous batching, cancellation, context-length admission control, and per-request memory accounting.
2. Apply official sampling defaults:

   | Mode | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
   |---|---:|---:|---:|---:|---:|---:|
   | Thinking | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
   | Non-thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |

3. Preserve sufficient output capacity for long reasoning/final responses without exceeding the combined 1M context limit.
4. Expose metrics for cache bytes, selected QSA tokens, index score work, active experts, Engram reads/hit rate/read amplification, SSD latency, MTP acceptance, TTFT, and TPOT.
5. Add malformed-GGUF, overflow, OOM, disk-short-read, and interrupted-load tests.
6. Publish a compatibility matrix covering engine commit, model revision, quant, table type/placement, backend, maximum tested context, MTP, and multimodal support.

**Exit gate**

- A clean checkout can reproduce conversion, golden tests, smoke generation, and benchmark reports with pinned artifacts.

## 10. Validation matrix

### 10.1 Exact integer and structural tests

- Token IDs and control-token boundaries.
- Branch-major HC reshape/repetition order.
- PLE multipliers, prime sizes, offsets, wrapping arithmetic, signed remainder, and all 16 row IDs.
- EOS/padding/packed-segment PLE behavior.
- QSA complete-group selection, causal masks, top-k ties, tail inclusion, and logical-to-physical index mapping.
- GGUF tensor dimensions, split metadata, table type, and 128-shard concatenation.
- MTP accepted-prefix lengths and rollback positions.

### 10.2 Numerical tests

- `(1 + weight)` RMSNorm versus direct-weight gated RMSNorm.
- GDN recurrence versus chunk prefill, including nonzero initial state and two V heads per Q/K head.
- QSA main attention and indexer scores in FP32 reference arithmetic.
- PLE transformed-sqrt gate and dilation-3 convolution.
- MoE selected probabilities, renormalization, expert outputs, and shared-expert addition.
- Final logits at prompt boundaries and during cached decode.

Use exact comparison for integers and shape/metadata checks. Calibrate floating-point tolerances separately for FP32 reference, BF16 CPU, and each accelerator backend; do not hide systematic errors behind a single loose tolerance.

### 10.3 Integration and regression tests

- Whole-prompt prefill versus many chunk sizes, then identical decode.
- Single sequence versus mixed continuous batch.
- Save/restore at ordinary tokens, EOS, incomplete QSA groups, and media boundaries.
- Every Engram type on every supported placement mode.
- Bundled table versus equivalent `--ple` override; manual split swap versus original output.
- MTP acceptance/rejection at every possible position.
- Short, 32K, and long-context stress tests; run the full 1,048,576-token test on suitably provisioned hardware and report actual memory.

### 10.4 Quantization acceptance

Tensor RMSE alone is insufficient. Track reference-logit error, top-1 agreement, KLD/perplexity on fixed corpora, long-context retrieval, repetitive-generation regressions, and task-level smoke tests. Compare table swaps while holding every other weight and runtime option constant.

## 11. Main implementation risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| Treating 10M as total Engram rows | Produces a table roughly 16x too small | Use 16 prime-sized heads and 160,003,584 padded rows |
| Confusing active parameters with resident parameters | Causes severe RAM/VRAM underprovisioning | Budget all weights, table, caches, and workspaces independently |
| Using ordinary attention on `full_attention` entries | Changes the model | Map these entries to indexed QSA layers |
| Interleaving HC features | Corrupts all gates and residual branches | Preserve `[C,H]` branch-major layout |
| Applying the wrong norm scale convention | Small numerical change with large downstream effects | Separate modules and unit-test `(1+w)` versus direct `w` |
| Signed C++ overflow in n-gram hashes | Undefined behavior and wrong row IDs | Explicit uint64 wrapping plus signed-remainder compatibility tests |
| Averaging rotated QSA keys or positions | Selects different tokens | Mean raw keys, normalize, then rotate with group-start position |
| Forgetting QSA tail tokens or padding | Changes short/chunked contexts | Exact reference selection fixtures and valid counts |
| Resetting state at prefill chunks | Chunked output diverges | Carry GDN, QSA, PLE, and MRoPE state explicitly |
| Loading the full Engram onto GPU during offload | Defeats low-VRAM operation | Bounded gathers and reusable buffers only |
| Assuming file size equals peak memory | Causes OOM under load | Include cache, workspace, page cache, and concurrency accounting |
| Incorrect MTP rollback | Rejected drafts contaminate later output | Transactional state snapshots and exhaustive rejection tests |
| Jinja-rendered text assumed ID-equivalent | Creates training/inference mismatch | Use the reference tokenizer protocol |
| Silent text-only handling of media | Returns plausible but invalid responses | Reject media until vision support passes its gates |

## 12. Recommended delivery milestones

1. **M0 — Reference correctness:** tokenizer, text-only BF16 model, exact component fixtures, ordinary decode.
2. **M1 — Usable local GGUF:** quantized text model, two-file loading, persistent state, chunked prefill.
3. **M2 — Memory-flexible deployment:** `--ple`, all four Engram table types, CPU/RAM/SSD placement, external-table compatibility.
4. **M3 — Performance:** paged QSA, chunked/fused GDN, grouped MoE, continuous batching, measured memory and throughput.
5. **M4 — Speculative decoding:** optional MTP with transactional caches and no baseline behavior change.
6. **M5 — Full model surface:** images, video, MRoPE, tool/response protocol, production observability and release matrix.

Each milestone must remain runnable and tested before the next begins. In particular, do not make MTP or SSD offload prerequisites for validating the base model.

## 13. Definition of done

Inference is complete only when all of the following are demonstrated with pinned artifacts:

- Reference tokenization and response parsing pass golden tests.
- BF16 text inference matches the official model within calibrated numerical tolerances.
- Full-prompt, chunked-prefill, cached-decode, and continuous-batch paths agree.
- Supported GGUF quants load with complete tensor/metadata validation.
- Bundled and external Engram tables behave as documented, including RAM/SSD placement and failure cases.
- QSA, GDN, PLE, and MoE caches survive chunking, batching, and save/restore correctly.
- Optional MTP is output-equivalent to baseline decoding and improves or is disabled based on measurements.
- Vision/video support either passes its full golden suite or is explicitly disabled.
- Memory, throughput, and compatibility claims are backed by reproducible benchmarks rather than inferred from parameter counts.
