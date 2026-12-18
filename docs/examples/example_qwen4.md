example_qwen4

Qwen4-35B-A3B hybrid MoE+GDN+QSA+PLE+MTP inference front-end (Plans 01-04B): N-file GGUF shard-set checkpoint loading (plus optional external MTP), Rule-1 ReadOnlyBufferManager MoE-only weight offload, dual-mode Host-Fiber/Device-Shader N-gram PLE, portable DSL + CUDA NVRTC kernels, and toggleable MTP speculative decoding with transactional rollback.

| | |
|---|---|
| Group | qwen |
| Sources | src/inference/qwen4/example_qwen4.cpp, src/inference/qwen4/{qwen4_common,qwen4_model,qwen4_mock,qwen4_weights,qwen4_ngram,qwen4_qsa_cache,qwen4_state,qwen4_dsl_ops,qwen4_nvrtc_ops,qwen4_backend_ops,qwen4_engine,qwen4_mtp,qwen4_profile,qwen4_tokenizer,qwen4_benchmark}.{h,cpp} |
| Backends | cuda, dx, vk (DSL); cuda additionally cuda_nvrtc |
| Build | xmake build example_qwen4 |
| Run | example_qwen4 --list-modes (offline) / example_qwen4 --mock --backend cuda / example_qwen4 --mock --backend cuda --mtp / example_qwen4 --model <split1.gguf> [--ple table.gguf] [--mtp --mtp-file mtp.gguf] |

Purpose

example_qwen4 is the vertical slice of the Qwen4-35B-A3B engine: it opens a checkpoint (a GGUF shard set of 1..16 files — the real Q8_0 layout is trunk + table, the real BF16 layout is trunk + trunk continuation + table; the table shard may be any shard and can be replaced by a --ple standalone override; an optional --mtp-file supplies MTP weights that the checkpoint does not bundle — or the deterministic synthetic mock), validates the full Phase-0 tensor manifest fail-closed, builds the Qwen4WeightStore (every non-MoE tensor Persistent, ONLY routed MoE experts Offload), creates the Qwen4Engine, and generates text through the chat wrapper. With --mtp it drives the Plan-04B Qwen4MtpExecutor speculative-decoding loop (draft K tokens with the one-layer MTP block, verify them in a single target forward, accept/reject with qwen_speculative_accept, transactionally roll back and replay on partial acceptance).

Real checkpoints: the Unsloth qwen4exp decomposition is detected from `general.architecture`/`qwen4exp.*` metadata and mapped host-side. Recommended commands: `example_qwen4 --model data/models/Qwen4-35B-A3B-BF16-00001-of-00003.gguf --weight-format bf16 --ple-format bf16`; `example_qwen4 --model data/models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --weight-format q8_0 --ple-format q8_0`; `example_qwen4 --model data/models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --weight-format q8_0 --ple-format q8_0 --mtp --mtp-file data/models/mtp-Qwen4-35B-A3B-Q8_0.gguf --draft-depth 3`. The PLE table format follows the checkpoint: an explicit `--ple-format q8_0` is required for Q8_0 trunks (the default is bf16).

Real-GGUF routed experts are materialized lazily: each page-in calls a factory that decodes/packs exactly one expert, and the produced host bytes are released on eviction (the factory runs again on reload). Steady host RAM therefore tracks the resident Offload set (roughly the offload VRAM budget), not all 10,240 experts; BF16 fits a 64 GiB host at the default 8 GiB budget. Persistent tensors, `--no-offload`, and the mock checkpoint remain eager.

Modes

- --list-modes / --help: offline; prints backends, kernel modes, ngram modes, weight formats, w4 groups, PLE formats, norm conventions, reasoning efforts, bench modes and the QWEN4_ENABLE_BENCHMARK compile state. Exits 0 without a GPU or checkpoint.
- --mock [--mock-stress]: generates the deterministic SplitMix64 mock checkpoint (mock_small, or mock_offload_stress for tight-VRAM multi-wave MoE eviction) and runs full end-to-end inference with ZERO external files. The mock always carries mtp.* weights, so the default --no-mtp run also proves the Rule-3 disabled path ignores them.
- --model <split1.gguf> [--ple <file>] [--mtp-file <file>]: real checkpoint. The first file of a split set derives and validates every sibling from split.no/split.count (a missing/misnumbered shard or an inconsistent split.tensors.count -> not_found/invalid_argument); the shard owning per_layer_token_embd.weight may be any shard. --ple overrides a bundled table and tolerates a missing table shard; --mtp-file is a single-file GGUF with the same architecture/geometry that is authoritative for every mtp.* lookup (it requires --mtp).

CLI flags

- --backend <dx|vk|cuda>: default auto-picks the first available of cuda, dx, vk.
- --kernel-mode <dsl|cuda_nvrtc>: default dsl; cuda_nvrtc is CUDA-only and fails closed elsewhere (never a silent fallback).
- --ngram-mode <host_fiber|device_shader>: default host_fiber.
- --weight-format <bf16|fp8_e4m3|q8_0|w4_a16>: default bf16 (--format is a back-compat alias).
- --w4-group <32|64|128>: default 64; auto-adjusts to 32 under --mock when not explicitly set (mock dims reject 64/128 on some projections).
- --ple-format <bf16|q8_0|q5_1|iq4_nl>: default bf16.
- --vram-budget <MiB>: 0 = auto (2 GiB mock / 8 GiB real). --budget-gib <GiB> is a back-compat alias.
- --no-offload: every routed expert becomes Persistent; create fails closed (out_of_memory) when they do not fit.
- --max-context <N>: default 128 (mock) / 2048 (real).
- --mtp / --no-mtp: toggle MTP speculative decoding (default --no-mtp). Rule 3: the disabled path allocates ZERO MTP buffers/snapshots; --mtp requires mtp.* weights (bundled or from --mtp-file) and fails closed (not_found) when absent.
- --mtp-file <path>: external MTP/NextN GGUF (requires --mtp). It must be a single-file GGUF declaring the same general.architecture and qwen4.*/qwen4exp.* geometry, must carry mtp.* or blk.<n>.nextn.* tensors, must not redefine a canonical mtp.* tensor already present in a shard, and is then authoritative: a missing mtp.* tensor is reported instead of falling back to the trunk. A PLE table file or a split member is rejected; a qwen4exp trunk consumes the external file's blk.<n>.nextn.*/hc_head_* tensors natively, while a canonical trunk rejects nextn.* (unsupported, detail `nextn`).
- --draft-depth <K>: drafted tokens per speculation round (default 3; must satisfy K + 1 <= max_prefill_chunk).
- --reasoning-effort <off|low|high|xhigh>: chat-wrapper thinking control (default high).
- --prompt <text>: user prompt (default "Hello Qwen4!").
- --max-tokens <N>: generation budget (default 16).
- --temperature <f> / --top-k <N> / --top-p <f> / --seed <u64>: sampling (defaults 0.0 = greedy, 20, 0.95, 42).
- --bench-mode <async_phase|sync_per_kernel>: profiler timing mode (default async_phase).
- --bench-out <dir>: with a QWEN4_ENABLE_BENCHMARK=1 build, exports steps.csv, kernels.csv, memory.csv, summary.json and trace.json and prints the roofline console summary; with a =0 build it prints a clear note and still reports throughput + the memory snapshot.
- --allow-requant: explicit opt-in for Q8_0 source -> non-Q8 destination (lossy dequantize + requantize). Default rejects Q8_0 sources on a non-Q8 destination; a loud warning is printed and W4 quality is reported separately from the exact-token golden matrix (never add W4 to the golden 12-case matrix).
- --cuda-graph: opt-in CUDA graph replay for the decode path. Eligible ONLY for CUDA + DSL + R1 (--no-offload) + a successful instantiate/replay probe. Requesting it with cuda_nvrtc, DX, VK, R2 (offload), or a failed probe fails closed with StatusCode::unsupported (creation returns an itemized error). With --bench-mode sync_per_kernel the flag is a deliberate bypass: the run succeeds, no graph is captured, and metadata records graph_replay=false, graph_reason=sync_per_kernel. Graph replay currently covers ordinary T=1 decode; MTP draft/verify and rollback/replay remain on the direct CommandList path.
- --prefetch-on-create: eager pre-upload of unpinned pre-allocated experts at schedule time (default off; pinned experts always upload at create).
- --host-cache-mib <MiB>: reusable factory host-block pool cap (default 256, 0 disables pooling).
- --no-parallel-repack: pack expert matrices serially (A/B; default parallel three-matrix fan-out).
- --expert-profile <json>: load a versioned routing-frequency profile and pin the hottest feasible expert prefix per layer. Validated against the checkpoint fingerprint (canonical tensor names/types/shapes), geometry and layer/expert counts; malformed, unsupported-version or mismatched profiles fail closed. Requires --model (a mock checkpoint cannot verify a file fingerprint).
- --expert-profile-out <json>: write the updated (cumulative hits, merged with any loaded profile) profile after a successful synchronized run via a temporary file + atomic replace; a failed run never overwrites the previous profile.
- --dynamic-resident-ratio <f>: dynamic reserve fraction in [0, 1] left outside static preallocation on top of the pinned pages; default 0.25 when profile-guided residency is active.
- --host-content-cache-mib <MiB>: optional packed-content host cache keyed by (checkpoint fingerprint, expert index, destination format/group). Default 0 (off). When > 0, materialized factory payloads are released after upload and held in a bounded LRU cache (hit lookup/insert/eviction under a small mutex; concurrent misses deduplicated); host memory accounting includes the cache.
- --factory-inflight-mib <MiB>: cap on bytes of concurrently materialized factory payloads (0 = unlimited). At least one job always proceeds; jobs are produced on a bounded fiber worker loop and committed transactionally (any failure recycles uncommitted blocks and leaves residency unchanged). The cap accounts for produced payloads; temporary GGUF decode/repack scratch is additional transient host memory.
- --async-prefetch: opt-in dedicated upload stream (copy stream tag) + per-wave readiness event. Map lists and H2D copies of a wave are submitted on the upload stream; the main stream waits on the ready event before consuming the wave. Evictions submit their pure-unmap list on the upload stream after the reader-fence wait. Restricted to the Qwen4 wave protocol; fails closed (unsupported) when the backend cannot create the upload stream/event. Default off keeps the single-stream behavior.

Planner and residency notes (PR-9/PR-10)

- Planner policy: Qwen4 uses ReadOnlyBufferManager's balanced_groups policy with unit group_id = layer (the MTP channel is its own group). Pinned units come first, then the unpinned preallocation budget is water-filled fairly across groups (round-robin, ties by ascending group_id), and leftover pages follow global value density. Whole allocation units are never split.
- Dynamic reserve: at least ceil(non_pinned_pages * dynamic_reserve_ratio) pages (and at least one maximum decode wave when profile-guided) remain outside static preallocation; a budget that cannot hold pinned + reserve fails closed with out_of_memory (detail min_dynamic_pages).
- Profile-guided cold/warm runs are distinct: without a profile balanced preallocation is used with no hot pins (steady-state hit rate is uncalibrated); the profile JSON records cumulative unique hit counts per expert alongside the runtime EMA.
- Host content cache is optional and default-off; release_factory_host_data_after_upload is only enabled when the cache is on.

Memory gauge definitions (memory_snapshot / memory_host)

- vram_total = persistent + offload_resident + qsa_kv + gdn + ple + act + mtp_state (all MiB; tracked device bytes, not driver-reported).
- offload_resident: mapped sparse expert pages at the current moment; offload_logical_pool (metadata) is the full virtual expert pool size (total_experts * expert blob bytes) and is NOT a host RAM gauge.
- host_table: host PLE table RAM (mmap-backed counts 0 retained); host_offload_retained = retained host offload payload + idle factory pool + detached in-flight upload payload (+ packed content cache when enabled). host_inflight_factory_bytes is the detached-after-upload subset; host_workspace is the routing/staging host workspace.
- Profiler caveats: async_phase host record time is not GPU busy time; sync_per_kernel is never a valid throughput measurement and bypasses CUDA graphs; Nsight supplies true kernel times and launch counts.

Output

The CLI prints the checkpoint/engine configuration, the prompt token count, `TOKENS:` (the exact generated id list — greedy --mock runs are bit-reproducible and identical with and without --mtp), `TEXT:` (escaped detokenization), throughput, the MTP round statistics (rounds, drafted/accepted/emitted, acceptance rate, tokens/round, draft/verify/rollback timings) when --mtp is on, and a memory breakdown (persistent / offload-resident / QSA KV / GDN / PLE / activations / mtp_state VRAM + host table RAM) from Qwen4Engine::memory_snapshot().

Fail-closed behavior (never a silent fallback)

- A missing shard (without --ple) -> not_found; a non-first shard passed as --model -> invalid_argument; a sibling whose split.no/split.count disagrees with its position, a split.tensors.count that differs between shards or from the shard tensor sum, a tensor name declared by two shards, or two shards owning the table -> invalid_argument. With --ple a missing shard is treated as the removed table shard (warning) and the manifest still fails closed if trunk tensors were in it; a --ple file without the table -> not_found.
- enable_mtp on a checkpoint without mtp.* -> not_found; an external --mtp-file with the wrong architecture/geometry, no MTP-shaped tensors, a table, split metadata, or a duplicate canonical mtp.* tensor -> invalid_argument; enable_mtp on a canonical trunk with an external nextn.* file -> unsupported (detail `nextn`); a qwen4exp trunk consumes nextn.* natively (bundled or external); Qwen4MtpExecutor::create on a non-MTP engine -> invalid_argument; draft_depth 0 or K + 1 > max_prefill_chunk -> invalid_argument.
- Asking for a non-q8_0 --weight-format on a Q8_0 checkpoint -> unsupported (the store would silently dequantize every Q8_0 matrix); Q8_0 on a BF16/F32 checkpoint is allowed as an explicit host quantization request.
- A real Unsloth qwen4exp converter checkpoint (output_hc_ / hc__down_inject / ssm_ / stacked ffn__exps / nextn. tensor decomposition, 41 blocks including NextN) is supported through a host-only source map: every canonical tensor is decoded from its real name/window(s) with the converter's folded-gamma (-1), -exp(A_log), fused HC/qkv/beta-alpha, split-indexer, stacked-expert and tiled-V-head transforms, then packed into the canonical device layouts. Q8_0 sources requested as q8_0 preserve the original int8 codes and FP16 scales bit-exactly (no dequantize/requantize round trip). The engine never sees real names or shapes.
- max_reserved_bytes below persistent + one expert page -> out_of_memory with an itemized breakdown; --no-offload with experts that do not fit -> out_of_memory.
- A non-tile-multiple --page hint -> invalid_argument; Vulkan page counts are capped at 3072 sparse heaps (auto page growth).
- The PLE table accepts exactly BF16 / Q8_0 / Q5_1 / IQ4_NL. The GGUF reader itself also detects and decodes F16 tensors now (the real Q8_0 trunk stores its PLE depthwise convolution as F16), and 1-D trunk norms/conv accept F16 sources (widened exactly to FP32); F16 *matrices* are still rejected by the manifest, the PLE table dtype allow-list is unchanged, and every other GGUF type is still rejected at open time.
- Media placeholder tokens (<|image_pad|> etc.) are rejected in text-only mode; a prompt containing <|im_start|>/<|im_end|> marker text is rejected (the chat wrapper is not spoofable).

Tests

- tests/unit/qwen4/test_qwen4_model_weights.cpp (host): Q5_1/IQ4_NL/Q8_0 block codecs, GGUF quant reads (including F16), geometry + hash-params validation, matrix pack round trips, expert layout byte sizes, schedule-config budgets, split/override/MTP manifest behavior, 3-file BF16-style shard sets with corruption rejection, external-MTP composition/rejection, the Q8_0 source/destination format gate, the real qwen4exp relayout equality matrix (fused/renamed/row/column/slab sources, folded-norm and -exp(A_log) transforms, tiled V heads, bundled and external NextN), and the optional real-checkpoint structure regression.
- tests/unit/qwen4/test_qwen4_ngram.cpp / test_qwen4_ops_ref.cpp (host): PLE hash/lookup planning and the FP64 CPU operator oracles.
- tests/unit/qwen4/test_qwen4_benchmark_off.cpp / test_qwen4_benchmark_on.cpp (host): the zero-overhead macro contract and the full profiler + exporters.
- tests/integration/qwen4/test_qwen4_weights_device.cpp (dx|vk|cuda): bit-exact persistent/expert readback in all four weight formats, tight-VRAM multi-wave eviction, persistent-never-evicts, --no-offload OOM.
- tests/integration/qwen4/test_qwen4_ngram_device.cpp / test_qwen4_ops_dsl.cpp / test_qwen4_nvrtc.cpp (dx|vk|cuda): device PLE providers, DSL operators vs the FP64 oracles, NVRTC differential.
- tests/integration/qwen4/test_qwen4_offload_e2e.cpp (dx|vk|cuda): end-to-end engine parity vs the FP64 oracle, chunked prefill, ngram modes, dsl vs cuda_nvrtc, all weight formats, GGUF split + --ple override, offload stress.
- tests/integration/qwen4/test_qwen4_mtp.cpp (dx|vk|cuda, plus cuda_nvrtc on cuda): Plan-04B MTP regression — disabled-mode isolation, greedy equivalence at draft depth 1/3/5, forced rejection at every a in {0..K} via the deterministic draft-override hook, QSA 4-token / PLE-EOS boundary rollback, fixed-seed stochastic acceptance, session poisoning.
- scripts/test_qwen4_real_inference.py: opt-in real-checkpoint regression over dx/vk/cuda × BF16/Q8_0 × baseline/MTP (12 serial cases). It requires the supplied GGUF files, checks exact greedy token IDs against independent llama.cpp BF16 and Q8_0 references, requires MTP==baseline and cross-backend identity, and writes per-case logs plus summary.json. Use --list for the offline plan, --backend/--format/--mode/--only for subsets, --build to build example_qwen4 first, and scripts/test_qwen4_real_inference_unit.py for the GPU-free parser/gate tests.

Measured results (valid cases only; separate from aspirational targets)

- Mock full-resident, CUDA DSL, R1 (--no-offload), 32 greedy tokens, same process conditions: direct 1182.9 tok/s vs --cuda-graph 2388.4 tok/s; exact same TOKENS line. The canonical Q8 persistent set (~36.7 GiB) does not fit the 16 GiB RTX 4080 SUPER, so no canonical CUDA-graph throughput is claimed; graph correctness uses the mock full-resident fixture.
- Final real-checkpoint correctness matrix, CUDA + DX × BF16/Q8_0 × baseline/MTP, 16 greedy tokens: 8/8 cases and 16/16 comparisons passed. Both BF16 and Q8_0 baselines matched their llama.cpp golden IDs; every MTP run matched its baseline; CUDA/DX token IDs matched in every format/mode.
- Real Q8_0 CUDA NVRTC and DSL with --async-prefetch --host-content-cache-mib 512 each reproduced all 16 DSL/golden token IDs exactly.
- A separate real Q8_0 -> W4A16 group-64 --allow-requant smoke completed 16 tokens, but matched the Q8 reference at only 3/16 positions and first diverged at zero-based token index 3. This is a lossy-quality observation, not an exact-parity pass or a quality acceptance threshold; W4 remains excluded from the golden matrix.
- Hardware/driver: RTX 4080 SUPER 16 GiB, CUDA 13.5, driver 13050.
- Vulkan (vk): the native XIR->SPIR-V scheduling regression present at LuisaCompute 49b4c5584 is fixed locally (patches/luisa-vk-spirv-composed-bitfield-scheduling.patch). Strict native-XIR suites pass: DSL 7028, weights 792, offload E2E 323, MTP 402, buffer manager 692 and N-gram/PLE 313. The real Vulkan BF16/Q8 baseline/MTP matrix passes 4/4 cases and 6/6 internal/golden comparisons; all four Vulkan outputs also match both CUDA and DX exactly (8/8 cross-backend token/text comparisons).
