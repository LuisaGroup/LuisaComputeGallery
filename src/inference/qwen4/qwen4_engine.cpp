// Qwen4-35B-A3B engine layer -- end-to-end Qwen4Engine implementation
// (Plan 04A). See qwen4_engine.h for the contract and the rule-compliance
// notes.
//
// Never throws, no RTTI; ordinary failures are Status values.

#include "inference/qwen4/qwen4_engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/dsl/sugar.h>
#include <luisa/backends/ext/cuda/cuda_graph_ext.h>

namespace luisa::qwen4 {

namespace {

// Qwen4 numeric contract (Plan 03): RMSNorm eps and the partial-RoPE theta.
constexpr float kQwen4NormEps = 1.0e-6f;
constexpr float kQwen4RopeTheta = 1.0e7f;
// Engine default logical context when options.max_context == 0.
constexpr uint32_t kQwen4DefaultMaxContext = 4096u;

[[nodiscard]] Status err_invalid(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::invalid_argument, std::move(message), std::move(detail));
}
[[nodiscard]] Status err_internal(luisa::string message, luisa::string detail = {}) noexcept {
    return Status::error(StatusCode::internal_error, std::move(message), std::move(detail));
}
// RAII benchmark-phase closer for forward paths with several early error
// returns (no-exception build: the destructor closes an open phase). Calling
// end_phase() after an explicit close is a no-op. With the benchmark disabled
// the context type is NoopBenchContext and the guard is a no-op.
struct Qwen4BenchPhaseCloser {
#if QWEN4_ENABLE_BENCHMARK
    Qwen4BenchContext &ctx;
    explicit Qwen4BenchPhaseCloser(Qwen4BenchContext &context) noexcept : ctx{context} {}
    ~Qwen4BenchPhaseCloser() noexcept { ctx.end_phase(); }
#else
    explicit Qwen4BenchPhaseCloser(NoopBenchContext &) noexcept {}
    ~Qwen4BenchPhaseCloser() noexcept = default;
#endif
    Qwen4BenchPhaseCloser(const Qwen4BenchPhaseCloser &) = delete;
    Qwen4BenchPhaseCloser &operator=(const Qwen4BenchPhaseCloser &) = delete;
};
// Discards recorded-but-uncommitted commands when a graph capture routine
// returns early: the graph was never created and CommandList's destructor
// asserts on a non-empty uncommitted list.
struct Qwen4CommandListDiscarder {
    compute::CommandList &cmd;
    explicit Qwen4CommandListDiscarder(compute::CommandList &list) noexcept : cmd{list} {}
    ~Qwen4CommandListDiscarder() noexcept {
        if (!cmd.empty()) { cmd.clear(); }
    }
    Qwen4CommandListDiscarder(const Qwen4CommandListDiscarder &) = delete;
    Qwen4CommandListDiscarder &operator=(const Qwen4CommandListDiscarder &) = delete;
};

// Bump-allocator alignment of the transient scratch arena: 64 floats == the
// 256-byte granularity every backend is happy with.
[[nodiscard]] constexpr uint64_t align64(uint64_t n) noexcept { return (n + 63ull) & ~63ull; }

[[nodiscard]] uint64_t parse_u64_query(const compute::Device &device,
                                       luisa::string_view key) noexcept {
    const auto answer = luisa::string{device.query(key)};
    if (answer.empty()) { return 0u; }
    uint64_t value = 0u;
    for (const auto c : answer) {
        if (c < '0' || c > '9') { return 0u; }
        if (value > (UINT64_MAX - static_cast<uint64_t>(c - '0')) / 10u) { return 0u; }
        value = value * 10u + static_cast<uint64_t>(c - '0');
    }
    return value;
}

}// namespace

// ---------------------------------------------------------------------------
// create
// ---------------------------------------------------------------------------
[[nodiscard]] Result<Qwen4Engine::Ptr> Qwen4Engine::create_from_gguf(
    compute::Device &device, compute::Stream &stream, const GgufSplitSet &gguf,
    const Qwen4Model &model, const Qwen4EngineCreateInfo &info) noexcept {
    // Rule 3 fail-closed: enable_mtp == true requires mtp.* weights.
    if (info.options.enable_mtp && !model.has_mtp()) {
        return Result<Ptr>::failure(
            StatusCode::not_found,
            "enable_mtp == true requires a checkpoint validated with mtp.* weights "
            "(Qwen4Model::load with enable_mtp == true)",
            "enable_mtp");
    }
    return _create(device, stream, model.geometry(), model.hash_params(),
                   model.has_mtp() && info.options.enable_mtp, info, nullptr, &gguf, &model);
}

[[nodiscard]] Result<Qwen4Engine::Ptr> Qwen4Engine::create_from_mock(
    compute::Device &device, compute::Stream &stream, const Qwen4MockCheckpoint &mock,
    const Qwen4EngineCreateInfo &info) noexcept {
    // Rule 3 fail-closed: enable_mtp == true requires mtp.* weights.
    if (info.options.enable_mtp && !mock.has_mtp) {
        return Result<Ptr>::failure(
            StatusCode::not_found,
            "enable_mtp == true requires a mock checkpoint generated with_mtp == true",
            "enable_mtp");
    }
    return _create(device, stream, mock.geometry, mock.hash_params,
                   mock.has_mtp && info.options.enable_mtp, info, &mock, nullptr, nullptr);
}

[[nodiscard]] Result<Qwen4Engine::Ptr> Qwen4Engine::_create(
    compute::Device &device, compute::Stream &stream, const Qwen4Geometry &geometry,
    const Qwen4PleHashParams &hash_params, bool has_mtp, const Qwen4EngineCreateInfo &info,
    const Qwen4MockCheckpoint *mock, const GgufSplitSet *gguf, const Qwen4Model *model) noexcept {
    using R = Result<Ptr>;
    if (auto s = geometry.validate(); !s.ok()) { return R::failure(std::move(s)); }
    if (auto s = hash_params.validate(geometry); !s.ok()) { return R::failure(std::move(s)); }
    if (info.max_prefill_chunk == 0u) {
        return R::failure(err_invalid("max_prefill_chunk must be >= 1", "max_prefill_chunk"));
    }
    if (info.qsa_query_chunk == 0u) {
        return R::failure(err_invalid("qsa_query_chunk must be >= 1", "qsa_query_chunk"));
    }
    if (auto s = info.options.weights.validate(); !s.ok()) { return R::failure(std::move(s)); }
    const uint32_t native = static_cast<uint32_t>(
        std::min<uint64_t>(geometry.max_context_native, UINT32_MAX));
    const uint32_t max_context =
        info.options.max_context == 0u
            ? std::min(native, kQwen4DefaultMaxContext)
            : std::min(info.options.max_context, native);
    if (max_context == 0u) {
        return R::failure(err_invalid("max_context resolves to zero", "max_context"));
    }

    Ptr engine{new (luisa::allocate_with_allocator<Qwen4Engine>()) Qwen4Engine{device, stream}};
    engine->_geometry = geometry;
    engine->_hash_params = hash_params;
    engine->_norm_convention = info.norm_convention;
    engine->_max_context = max_context;
    engine->_max_prefill_chunk = info.max_prefill_chunk;
    engine->_offload_enabled = !info.options.weights.disable_offload;
    const auto &g = geometry;
    engine->_qsa_max_selected = g.qsa_top_k_blocks * g.qsa_block_size + g.qsa_block_size;
    engine->_qsa_row_stride = engine->_qsa_max_selected + 1u;
    engine->_qsa_score_stride = (max_context - 1u) / g.qsa_block_size + 1u;
    engine->_qsa_score_rows = std::max(info.max_prefill_chunk, info.qsa_query_chunk);
    // PR-5B: default the split-selected-key chunk size to 64 keys (the
    // measured 1K/2K/4K A/B in benchmark_qwen4 arm_qsa_ingest_split made it a
    // large win at decode underfill; the engine applies it only when
    // max_context >= 1024 and T*Qh <= 32).
    engine->_qsa_split_attn_chunk = 64u;

    QWEN4_BENCH_INIT_CTX(engine->_bench, info.bench_mode);
    QWEN4_BENCH_PHASE_BEGIN(engine->_bench, Qwen4BenchPhase::startup, 0u, 0u);
    luisa::Clock clock;
    clock.tic();

    // ---- backend operators (Rule 4: fail-closed mode selection) -------------
    {
        Qwen4DslOps::Config cfg;
        cfg.format = info.options.weights.format;
        cfg.w4_group = info.options.weights.w4_group;
        auto ops = Qwen4BackendOps::create(device, info.options.kernel_mode, cfg);
        if (!ops.ok()) { return R::failure(std::move(ops.status)); }
        engine->_ops = std::move(*ops.value);
    }
    // ---- weight store (Rule 1: MoE-only offload) -----------------------------
    {
        // Rule 3: the disabled path schedules ZERO mtp.* persistent/offloaded
        // buffers even when the checkpoint carries them.
        Qwen4WeightConfig weights_cfg = info.options.weights;
        weights_cfg.enable_mtp = has_mtp;
        Result<Qwen4WeightStore::Ptr> store =
            mock != nullptr
                ? Qwen4WeightStore::create_from_mock(device, stream, *mock, weights_cfg)
                : Qwen4WeightStore::create(device, stream, *gguf, *model, weights_cfg);
        if (!store.ok()) { return R::failure(std::move(store.status)); }
        engine->_weights = std::move(*store.value);
    }
    // ---- PR-6A: expert device directory ---------------------------------------
    // One bindless slot per complete routed-expert blob plus the CUDA raw
    // address table; the single bindless update is submitted and synchronized
    // here so every later dispatch / graph capture sees a clean directory.
    {
        auto dir = Qwen4ExpertDirectory::build(device, stream, *engine->_weights);
        if (!dir.ok()) { return R::failure(std::move(dir.status)); }
        engine->_directory = std::move(*dir.value);
    }
    // ---- N-gram / PLE provider (Rule 2) --------------------------------------
    {
        Result<Qwen4PleNgramProvider::Ptr> ngram =
            mock != nullptr
                ? Qwen4PleNgramProvider::create_from_mock(device, stream, *mock,
                                                          info.options.ngram, info.options.caps,
                                                          info.max_prefill_chunk)
                : Qwen4PleNgramProvider::create_from_gguf(device, stream, *gguf, *model,
                                                          info.options.ngram, info.options.caps,
                                                          info.max_prefill_chunk);
        if (!ngram.ok()) { return R::failure(std::move(ngram.status)); }
        engine->_ngram = std::move(*ngram.value);
    }
    // ---- sequence state -------------------------------------------------------
    {
        Qwen4SequenceState::Config cfg;
        cfg.max_context = max_context;
        cfg.kv_dtype = info.kv_dtype;
        cfg.page_bytes_hint = 0u;
        cfg.enable_mtp = has_mtp;
        auto state = Qwen4SequenceState::create(device, stream, geometry, cfg);
        if (!state.ok()) { return R::failure(std::move(state.status)); }
        engine->_state = std::move(*state.value);
    }
    // ---- activation arena ------------------------------------------------------
    if (auto s = engine->_allocate_arena(); !s.ok()) { return R::failure(std::move(s)); }

    // ---- PR-8: CUDA graph eligibility (fail closed on unsupported requests) -----
    engine->_graph_requested = info.options.caps.enable_cuda_graphs;
    engine->_graph_bench_sync_mode = info.bench_mode == Qwen4BenchTimingMode::sync_per_kernel;
    engine->_graph_reason = "disabled";
    if (engine->_graph_requested) {
        if (auto s = engine->_validate_graph_request(); !s.ok()) {
            return R::failure(std::move(s));
        }
        // Probe runs only when the request passed the static eligibility checks
        // (it needs no captured engine buffers; a tiny standalone graph).
        if (engine->_graph_eligible && info.bench_mode != Qwen4BenchTimingMode::sync_per_kernel) {
            if (auto s = engine->_probe_cuda_graph(); !s.ok()) {
                return R::failure(std::move(s));
            }
        }
        // Device parameter mirror + graph-referenced greedy buffers are
        // preallocated once here so a captured graph never reallocates.
        if (engine->_graph_eligible && info.bench_mode != Qwen4BenchTimingMode::sync_per_kernel) {
            engine->_param_mirror = device.create_buffer<uint32_t>(16u);
            if (!engine->_param_mirror) {
                return R::failure(err_internal("failed to allocate the CUDA graph parameter mirror",
                                               "param_mirror"));
            }
            const auto &g = geometry;
            constexpr uint32_t kTileN = 64u;
            const uint32_t tiles =
                static_cast<uint32_t>((static_cast<uint64_t>(g.vocab_size) + kTileN - 1u) / kTileN);
            const uint64_t cand_needed = tiles;
            if (cand_needed == 0u || cand_needed > 0xFFFFFFFFull) {
                return R::failure(err_internal("vocab too large for the greedy candidate buffers",
                                               "graph_greedy"));
            }
            engine->_greedy_cand_rows = 1u;
            engine->_greedy_cand_tiles = tiles;
            engine->_greedy_cand_v = device.create_buffer<float>(static_cast<size_t>(cand_needed));
            engine->_greedy_cand_i = device.create_buffer<uint32_t>(static_cast<size_t>(cand_needed));
            engine->_greedy_cand_n = device.create_buffer<uint32_t>(static_cast<size_t>(cand_needed));
            if (!engine->_greedy_cand_v || !engine->_greedy_cand_i || !engine->_greedy_cand_n) {
                return R::failure(Status::error(StatusCode::out_of_memory,
                                                "failed to allocate the greedy candidate buffers",
                                                "greedy"));
            }
            if (!engine->_greedy_id_dev || engine->_greedy_id_dev.size() < 1u) {
                engine->_greedy_id_dev = device.create_buffer<uint32_t>(1u);
                engine->_greedy_nan_dev = device.create_buffer<uint32_t>(1u);
                if (!engine->_greedy_id_dev || !engine->_greedy_nan_dev) {
                    return R::failure(Status::error(StatusCode::out_of_memory,
                                                    "failed to allocate the greedy result buffers",
                                                    "greedy"));
                }
            }
        }
    }

    // PR-7B: per-engine router copy event (R2 only; R1 never records a router
    // D2H, so an R1-only engine creates no event at all). The compact router
    // download is resolved by an event wait instead of a full-stream
    // synchronize.
    if (!(engine->grouped_moe_supported() && engine->grouped_moe_r1())) {
        engine->_router_copy_event = device.create_event();
    }
    // PR-7A: in R1 (disable_offload) every routed expert is Persistent and the
    // router is consumed on device (no D2H), so the dynamic-importance EMA
    // update is explicitly disabled and logged once here. No cache policy
    // depends on it in R1.
    if (engine->grouped_moe_r1()) {
        static std::atomic<bool> r1_logged{false};
        if (!r1_logged.exchange(true, std::memory_order_acq_rel)) {
            LUISA_INFO("qwen4: R1 (disable_offload) active: router importance updates are disabled "
                       "(every routed expert is Persistent; no offload eviction policy uses them)");
        }
    }
    // ---- info ------------------------------------------------------------------
    engine->_info.backend_name = luisa::string{device.backend_name()};
    engine->_info.kernel_mode = info.options.kernel_mode;
    engine->_info.ngram_mode = info.options.ngram.mode;
    engine->_info.weight_format = info.options.weights.format;
    engine->_info.ple_format = engine->_ngram->format();
    engine->_info.geometry = geometry;
    engine->_info.max_context = max_context;
    engine->_info.max_prefill_chunk = info.max_prefill_chunk;
    engine->_info.max_wave_experts = engine->_weights->max_wave_experts();
    engine->_info.enable_mtp = has_mtp;
    engine->_info.jit_compile_ms = engine->_ops->jit_compile_ms();
    engine->_info.caps = luisa::qwen::qwen_probe_backend_caps(device);
    engine->_info.startup_ms = clock.toc();

    if (auto s = engine->reset(); !s.ok()) { return R::failure(std::move(s)); }
    QWEN4_BENCH_MEM_SAMPLE(engine->_bench, "startup", kQwen4BenchGlobalLayer,
                           engine->memory_snapshot());
    QWEN4_BENCH_PHASE_END(engine->_bench);
    return R::success(std::move(engine));
}

// ---------------------------------------------------------------------------
// arena
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4Engine::_allocate_arena() noexcept {
    const auto &g = _geometry;
    const uint32_t T = _max_prefill_chunk;
    const uint32_t SW = g.stream_width();
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t B = g.hc_bottleneck;
    const uint32_t E = g.moe_num_experts;
    const uint32_t K = g.moe_top_k;
    const uint32_t I = g.moe_intermediate_size;
    const uint32_t Is = g.moe_shared_intermediate_size;
    const uint64_t ped = g.ple_embed_dim();
    // GDN widths.
    const uint64_t gdn_qkv_dim = g.gdn_qkv_dim();
    const uint64_t gdn_q_dim = g.gdn_q_dim();
    const uint64_t gdn_k_dim = g.gdn_k_dim();
    const uint64_t gdn_v_dim = g.gdn_v_dim();
    const uint64_t gdn_v_heads = g.gdn_v_heads;
    // QSA widths.
    const uint64_t qsa_q_dim = g.qsa_q_dim();
    const uint64_t qsa_kv_dim = g.qsa_kv_dim();
    const uint64_t qsa_idx_dim = g.qsa_idx_dim();
    const uint64_t qsa_idx_q_dim = static_cast<uint64_t>(g.qsa_idx_q_heads) * g.qsa_idx_head_dim;
    const uint64_t qsa_idx_head_dim = g.qsa_idx_head_dim;
    // QSA indexer scratch rows: the query chunk never exceeds
    // max(max_prefill_chunk, qsa_query_chunk).
    const uint64_t qscore_rows = std::max<uint64_t>(T, _qsa_score_rows);

    const auto alloc = [&](compute::Buffer<float> &buf, uint64_t n) -> Status {
        buf = _device.create_buffer<float>(static_cast<size_t>(std::max<uint64_t>(n, 1u)));
        if (!buf) { return err_internal("activation arena allocation failed", "buffer<float>"); }
        return Status::success();
    };

    Status s = Status::success();
    const auto track = [&](Status st) { if (s.ok() && !st.ok()) { s = std::move(st); } };

    // ---- persistent owning buffers (live across every phase) ----------------
    track(alloc(_dummy_f32, 1u));
    track(alloc(_x_buf, static_cast<uint64_t>(T) * SW));
    track(alloc(_block_in_buf, static_cast<uint64_t>(T) * H));
    track(alloc(_block_out_buf, static_cast<uint64_t>(T) * H));
    track(alloc(_hc_inj_buf, static_cast<uint64_t>(T) * C));
    if (!s.ok()) { return s; }
    // LM head output: ONE row up front (T * vocab would be tens of MB for a
    // canonical checkpoint); forward_tokens grows it on demand for multi-row
    // (MTP verify / all_row_logits) runs.
    _logits_dev = _device.create_buffer<float>(static_cast<size_t>(g.vocab_size));
    if (!_logits_dev) { return err_internal("activation arena allocation failed", "logits"); }
    _logits_dev_rows = 1u;
    // PR-5B: pre-allocate the split-selected-key attention partial buffers
    // when the long-context guard can activate (max_context >= 1024 and
    // _qsa_split_attn_chunk != 0), so forward never allocates mid-recording.
    if (_qsa_split_attn_chunk != 0u && _max_context >= 1024u) {
        const uint32_t chunks =
            (_qsa_max_selected + _qsa_split_attn_chunk - 1u) / _qsa_split_attn_chunk;
        if (_max_context >= 1024u && chunks > 0u) {
            if (auto st = _ensure_qsa_split_buffers(32u, chunks, g.qsa_head_dim); !st.ok()) {
                return st;
            }
        }
    }

    // ---- ONE phase-aliased transient scratch arena --------------------------
    // Pass 1: a 64-float (256-byte) aligned bump allocator records the exact
    // (offset, count) of every transient buffer. Every individual slot starts
    // on a 256-byte boundary (satisfying Vulkan minStorageBufferOffsetAlignment,
    // DX12 UAV alignment, and CUDA cache-line alignment). Mutually exclusive
    // phases (E, A, P, G, Q, M) all start at offset 0 and alias each other,
    // because only one phase is live at any point on the in-order stream (every
    // cross-phase handoff lives in the persistent owning buffers above). Inside
    // G / Q / M, the early stage (G1 / Q1 / M1) is dead before the late stage
    // (G2 / Q2 / M2) begins, so those two stages also share a base mark.
    struct Slot {
        uint64_t offset{0u};
        uint64_t count{0u};
    };
    uint64_t arena_floats = 0u;
    uint64_t cursor = 0u;
    const auto at = [&cursor](uint64_t n) noexcept -> Slot {
        cursor = align64(cursor);
        const Slot slot{cursor, std::max<uint64_t>(n, 1ull)};
        cursor += slot.count;
        return slot;
    };
    const auto begin_phase = [&cursor]() noexcept { cursor = 0u; };
    const auto end_phase = [&cursor, &arena_floats]() noexcept {
        arena_floats = std::max(arena_floats, align64(cursor));
    };

    // Phase E (embed): dead immediately after embed_replicate4 writes _x_buf.
    begin_phase();
    const Slot e_token_ids = at(T);
    end_phase();

    // Phase A (HC pre-mix & final HC mixer): dead after writing _block_in_buf /
    // _hc_inj_buf (or after lm_head reads _final_h_buf into owning _logits_dev).
    begin_phase();
    const Slot a_norm_x = at(static_cast<uint64_t>(T) * SW);
    const Slot a_hc_r = at(static_cast<uint64_t>(T) * B);
    const Slot a_hc_up = at(static_cast<uint64_t>(T) * SW);
    const Slot a_hc_inj_raw = at(static_cast<uint64_t>(T) * C);
    const Slot a_final_h = at(static_cast<uint64_t>(T) * H);
    end_phase();

    // Phase P (PLE at ple_layer): dead after ple_dilated_conv4_silu_add adds
    // into _x_buf and updates the state's PLE conv ring.
    begin_phase();
    const Slot p_embed = at(static_cast<uint64_t>(T) * ped);
    const Slot p_k = at(static_cast<uint64_t>(T) * SW);
    const Slot p_v = at(static_cast<uint64_t>(T) * H);
    const Slot p_gv = at(static_cast<uint64_t>(T) * SW);
    end_phase();

    // Phase G (GDN): persistent part, then stage G1 / stage G2 share a mark.
    begin_phase();
    const Slot g_z = at(static_cast<uint64_t>(T) * gdn_v_dim);
    const Slot g_q = at(static_cast<uint64_t>(T) * gdn_q_dim);
    const Slot g_k = at(static_cast<uint64_t>(T) * gdn_k_dim);
    const Slot g_v = at(static_cast<uint64_t>(T) * gdn_v_dim);
    const Slot g_beta = at(static_cast<uint64_t>(T) * gdn_v_heads);
    const Slot g_g = at(static_cast<uint64_t>(T) * gdn_v_heads);
    const Slot g_attn_out = at(static_cast<uint64_t>(T) * gdn_v_dim);
    const uint64_t g_stage = align64(cursor);
    // Stage G1: dead after gdn_gates / the conv-ring copy.
    cursor = g_stage;
    const Slot g1_qkv = at(static_cast<uint64_t>(T) * gdn_qkv_dim);
    const Slot g1_b = at(static_cast<uint64_t>(T) * gdn_v_heads);
    const Slot g1_a = at(static_cast<uint64_t>(T) * gdn_v_heads);
    const Slot g1_ring = at(static_cast<uint64_t>(g.gdn_conv_kernel - 1u) * gdn_qkv_dim);
    const uint64_t g1_end = cursor;
    // Stage G2: live only during chunk64 & the gated rmsnorm.
    cursor = g_stage;
    const Slot g2_normed = at(static_cast<uint64_t>(T) * gdn_v_dim);
    const Slot g2_w = at(static_cast<uint64_t>(T) * gdn_v_dim);
    const Slot g2_vnew = at(static_cast<uint64_t>(T) * gdn_v_dim);
    const uint64_t g2_end = cursor;
    cursor = std::max(g1_end, g2_end);
    end_phase();

    // Phase Q (QSA): persistent part, then stage Q1 / stage Q2 share a mark.
    begin_phase();
    const Slot q_q = at(static_cast<uint64_t>(T) * qsa_q_dim);
    const Slot q_gate = at(static_cast<uint64_t>(T) * qsa_q_dim);
    const Slot q_v_in = at(static_cast<uint64_t>(T) * qsa_kv_dim);
    const Slot q_k_rot = at(static_cast<uint64_t>(T) * qsa_kv_dim);
    const Slot q_idx_q = at(static_cast<uint64_t>(T) * qsa_idx_q_dim);
    const Slot q_idx_raw_k = at(static_cast<uint64_t>(T) * qsa_idx_head_dim);
    const uint64_t q_stage = align64(cursor);
    // Stage Q1: dead after qsa_prepare_qkv_idx.
    cursor = q_stage;
    const Slot q1_q_gate = at(static_cast<uint64_t>(T) * 2u * qsa_q_dim);
    const Slot q1_k_raw = at(static_cast<uint64_t>(T) * qsa_kv_dim);
    const Slot q1_idx_qk = at(static_cast<uint64_t>(T) * qsa_idx_dim);
    const uint64_t q1_end = cursor;
    // Stage Q2: live from qsa_idx_score_and_topk onward.
    cursor = q_stage;
    const Slot q2_scores = at(qscore_rows * _qsa_score_stride);
    const Slot q2_selected = at(static_cast<uint64_t>(T) * _qsa_row_stride);
    const Slot q2_attn_out = at(static_cast<uint64_t>(T) * qsa_q_dim);
    const uint64_t q2_end = cursor;
    cursor = std::max(q1_end, q2_end);
    end_phase();

    // Phase M (MoE): persistent part, then stage M1 / stage M2 share a mark.
    begin_phase();
    const Slot m_weights = at(static_cast<uint64_t>(T) * K);
    const Slot m_shared_out = at(static_cast<uint64_t>(T) * H);
    const Slot m_shared_gate_logit = at(T);
    // PR-6A: the grouped kernels read the router ids from device across the
    // whole wave loop, so the [T*K] indices live in the persistent M part
    // (no longer aliased with stage M2).
    const Slot m_indices = at(static_cast<uint64_t>(T) * K);
    const uint64_t m_stage = align64(cursor);
    // Stage M1: dead after the router D2H sync.
    cursor = m_stage;
    const Slot m1_logits = at(static_cast<uint64_t>(T) * E);
    const Slot m1_shared_gate = at(static_cast<uint64_t>(T) * Is);
    const Slot m1_shared_up = at(static_cast<uint64_t>(T) * Is);
    const Slot m1_shared_act = at(static_cast<uint64_t>(T) * Is);
    const uint64_t m1_end = cursor;
    // Stage M2: live during the expert wave loop.
    cursor = m_stage;
    const Slot m2_x_grouped = at(static_cast<uint64_t>(T) * K * H);
    const Slot m2_y_grouped = at(static_cast<uint64_t>(T) * K * H);
    const Slot m2_slot_outs = at(static_cast<uint64_t>(T) * K * H);
    const Slot m2_token_perm = at(static_cast<uint64_t>(T) * K);
    const Slot m2_slot_ids = at(static_cast<uint64_t>(T) * K);
    // PR-6A wave filter ids [T*K] (only wave_count entries are read).
    const Slot m2_wave_ids = at(static_cast<uint64_t>(T) * K);
    // C10: the legacy gate_up/act scratch and the grouped [T*K, I] act
    // scratch are mutually exclusive (the engine picks one path per call);
    // they share a base and the stage is sized for the larger requirement.
    const uint64_t m2_scratch_mark = align64(cursor);
    const Slot m2_gate_up = at(static_cast<uint64_t>(T) * 2u * I);
    const Slot m2_act = at(static_cast<uint64_t>(T) * I);
    const uint64_t m2_legacy_end = cursor;
    cursor = m2_scratch_mark;
    const Slot m2_grouped_act = at(static_cast<uint64_t>(T) * K * I);
    const uint64_t m2_grouped_end = cursor;
    cursor = std::max(m2_legacy_end, m2_grouped_end);
    const uint64_t m2_end = cursor;
    cursor = std::max(m1_end, m2_end);
    end_phase();
    if (arena_floats > 0xFFFFFFFFull) {
        return err_internal("transient scratch arena exceeds the 2^32 float limit", "scratch_arena");
    }
    _scratch_arena =
        _device.create_buffer<float>(static_cast<size_t>(std::max<uint64_t>(arena_floats, 1ull)));
    if (!_scratch_arena) {
        return err_internal("activation arena allocation failed", "scratch_arena");
    }
    // Pass 2: bind every transient buffer into the single allocation.
    const auto bind_f32 = [&](compute::BufferView<float> &view, Slot slot) noexcept {
        view = _scratch_arena.view(static_cast<size_t>(slot.offset),
                                   static_cast<size_t>(slot.count));
    };
    const auto bind_u32 = [&](compute::BufferView<uint32_t> &view, Slot slot) noexcept {
        view = _scratch_arena.view(static_cast<size_t>(slot.offset),
                                   static_cast<size_t>(slot.count))
                   .as<uint32_t>();
    };
    const auto bind_i32 = [&](compute::BufferView<int> &view, Slot slot) noexcept {
        view = _scratch_arena.view(static_cast<size_t>(slot.offset),
                                   static_cast<size_t>(slot.count))
                   .as<int>();
    };
    // Phase E.
    bind_u32(_token_ids_dev, e_token_ids);
    // Phase A.
    bind_f32(_norm_x_buf, a_norm_x);
    bind_f32(_hc_r_buf, a_hc_r);
    bind_f32(_hc_up_buf, a_hc_up);
    bind_f32(_hc_inj_raw_buf, a_hc_inj_raw);
    bind_f32(_final_h_buf, a_final_h);
    // Phase P.
    bind_f32(_ple_embed_buf, p_embed);
    bind_f32(_ple_k_buf, p_k);
    bind_f32(_ple_v_buf, p_v);
    bind_f32(_ple_gv_buf, p_gv);
    // Phase G.
    bind_f32(_gdn_z_buf, g_z);
    bind_f32(_gdn_q_buf, g_q);
    bind_f32(_gdn_k_buf, g_k);
    bind_f32(_gdn_v_buf, g_v);
    bind_f32(_gdn_beta_buf, g_beta);
    bind_f32(_gdn_g_buf, g_g);
    bind_f32(_gdn_attn_out, g_attn_out);
    bind_f32(_gdn_qkv_buf, g1_qkv);
    bind_f32(_gdn_b_buf, g1_b);
    bind_f32(_gdn_a_buf, g1_a);
    bind_f32(_gdn_ring_scratch, g1_ring);
    bind_f32(_gdn_w_scratch, g2_w);
    bind_f32(_gdn_vnew_scratch, g2_vnew);
    bind_f32(_gdn_normed, g2_normed);
    // Phase Q.
    bind_f32(_qsa_q_buf, q_q);
    bind_f32(_qsa_gate_buf, q_gate);
    bind_f32(_qsa_v_in_buf, q_v_in);
    bind_f32(_qsa_k_rot_buf, q_k_rot);
    bind_f32(_qsa_idx_q_buf, q_idx_q);
    bind_f32(_qsa_idx_raw_k_buf, q_idx_raw_k);
    bind_f32(_qsa_q_gate_buf, q1_q_gate);
    bind_f32(_qsa_k_raw_buf, q1_k_raw);
    bind_f32(_qsa_idx_qk_buf, q1_idx_qk);
    bind_f32(_qsa_scores_scratch, q2_scores);
    bind_i32(_qsa_selected_buf, q2_selected);
    bind_f32(_qsa_attn_out, q2_attn_out);
    // Phase M.
    bind_f32(_router_weights, m_weights);
    bind_f32(_shared_out, m_shared_out);
    bind_f32(_shared_gate_logit, m_shared_gate_logit);
    bind_u32(_router_indices, m_indices);
    bind_f32(_router_logits, m1_logits);
    bind_f32(_shared_gate_buf, m1_shared_gate);
    bind_f32(_shared_up_buf, m1_shared_up);
    bind_f32(_shared_act_buf, m1_shared_act);
    bind_f32(_moe_x_grouped, m2_x_grouped);
    bind_f32(_moe_y_grouped, m2_y_grouped);
    bind_f32(_moe_slot_outs, m2_slot_outs);
    bind_f32(_moe_gate_up_scratch, m2_gate_up);
    bind_f32(_moe_act_scratch, m2_act);
    bind_u32(_wave_token_perm_dev, m2_token_perm);
    bind_u32(_wave_slot_ids_dev, m2_slot_ids);
    bind_f32(_moe_grouped_act, m2_grouped_act);
    bind_u32(_wave_ids_dev, m2_wave_ids);

    // ---- host staging (pre-sized once, reused by every layer) ---------------
    // PR-7A: R1 (grouped MoE + disable_offload) consumes router IDs directly
    // on device and performs NO router D2H; the routing host-staging vectors
    // exist only for the R2 dynamic-offload path (or the legacy fallback when
    // grouped MoE is unavailable). An R1 engine therefore allocates ZERO
    // routing staging capacity, and its memory snapshot's host_workspace
    // reflects only the token-id staging.
    _token_ids_host.reserve(T);
    const bool r1_only = _grouped_moe_supported() && grouped_moe_r1();
    if (!r1_only) {
        luisa::vector_resize(_host_router_indices, static_cast<size_t>(T) * K);
        _host_wave_token_perm.reserve(static_cast<size_t>(T) * K);
        _host_wave_slot_ids.reserve(static_cast<size_t>(T) * K);
        // Sizes only: _moe_block() fills counts / prefix sums / cursors before
        // every use, so no zero-init is needed here.
        luisa::vector_resize(_host_expert_counts, E);
        luisa::vector_resize(_host_expert_begin, static_cast<size_t>(E) + 1u);
        luisa::vector_resize(_host_expert_cursor, E);
        _host_unique_experts.clear();
        _host_unique_experts.reserve(E);
        _host_expert_offset.clear();
        _host_expert_offset.reserve(E);
        _host_wave_ids.clear();
        _host_wave_ids.reserve(static_cast<size_t>(T) * K);
        luisa::vector_resize(_host_sorted_tokens, static_cast<size_t>(T) * K);
        luisa::vector_resize(_host_sorted_slots, static_cast<size_t>(T) * K);
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
[[nodiscard]] const Qwen4PersistentTensor *Qwen4Engine::_persistent(Qwen4TensorRole role,
                                                                    uint32_t layer) const noexcept {
    return _weights->persistent(role, layer);
}

[[nodiscard]] Status Qwen4Engine::_need(Qwen4TensorRole role, uint32_t layer,
                                        const Qwen4PersistentTensor *&out) const noexcept {
    out = _persistent(role, layer);
    if (out == nullptr) {
        return err_internal("required persistent tensor missing from the weight store",
                            qwen4_persistent_tensor_name(role, layer));
    }
    return Status::success();
}

[[nodiscard]] compute::BufferView<float> Qwen4Engine::_scales_or_dummy(
    const Qwen4PersistentTensor &t) const noexcept {
    return t.scales ? t.scales : _dummy_f32.view();
}

[[nodiscard]] compute::BufferView<float> Qwen4Engine::_view_or_dummy(
    compute::BufferView<float> v) const noexcept {
    return v ? v : _dummy_f32.view();
}

[[nodiscard]] Status Qwen4Engine::_project(compute::CommandList &cmd, compute::BufferView<float> x,
                                           const Qwen4PersistentTensor &w,
                                           compute::BufferView<float> y, uint32_t M, uint32_t N,
                                           uint32_t K) noexcept {
    if (M <= 8u) {
        return _ops->packed_gemv(cmd, x, w.data, _scales_or_dummy(w), y, M, N, K);
    }
    return _ops->packed_gemm(cmd, x, w.data, _scales_or_dummy(w), y, M, N, K);
}

[[nodiscard]] Status Qwen4Engine::_project_hc_inject(compute::CommandList &cmd,
                                                      compute::BufferView<float> x,
                                                      const Qwen4PersistentTensor &w,
                                                      compute::BufferView<float> inj,
                                                      compute::BufferView<float> X_inout,
                                                      compute::BufferView<float> block_out,
                                                      uint32_t M, uint32_t N, uint32_t K,
                                                      uint32_t C, bool write_block_out) noexcept {
    if (M <= 8u) {
        return _ops->packed_gemv_hc_inject(cmd, x, w.data, _scales_or_dummy(w), inj, X_inout,
                                           block_out, M, N, K, C, write_block_out);
    }
    return _ops->packed_gemm_hc_inject(cmd, x, w.data, _scales_or_dummy(w), inj, X_inout, block_out,
                                       M, N, K, C, write_block_out);
}

#if QWEN4_ENABLE_BENCHMARK
namespace {

[[nodiscard]] constexpr uint64_t bench_gemm_flops(uint32_t M, uint32_t N, uint32_t K) noexcept {
    return 2ull * static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K);
}

[[nodiscard]] uint64_t bench_gemm_bytes(const Qwen4PersistentTensor &w, uint32_t M, uint32_t N,
                                        uint32_t K) noexcept {
    const uint64_t w_bytes = static_cast<uint64_t>(w.data.size()) * sizeof(uint32_t) +
                             static_cast<uint64_t>(w.scales.size()) * sizeof(float);
    const uint64_t act_bytes =
        (static_cast<uint64_t>(M) * K + static_cast<uint64_t>(M) * N) * sizeof(float);
    return w_bytes + act_bytes;
}

}// namespace
#endif

Qwen4Engine::~Qwen4Engine() noexcept {
    // PR-8: destroy executable graphs AFTER synchronizing the stream and
    // BEFORE any referenced buffer/shader (member destruction order) dies.
    teardown_graphs();
}

// ---------------------------------------------------------------------------
// reset
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4Engine::reset() noexcept {
    if (auto s = _state->reset(_stream); !s.ok()) { return s; }
    // Qwen4SequenceState::reset() reinstalls the GEOMETRY-DEFAULT PLE history;
    // the engine must re-apply the checkpoint's own hash params (a checkpoint
    // may carry a custom ple_eos_token_id).
    _state->set_ple_token_history(qwen4_ple_initial_history(_hash_params));
    _last_logits_rows = 0u;
    _last_greedy_rows = 0u;
    _last_greedy_results.clear();
    // PR-8: reset invalidates the captured graphs (captured against the
    // stream / KV page state of the old session) and zeroes the device
    // parameter mirror. The next decode recaptures after the KV pages for the
    // new positions are committed.
    teardown_graphs();
    _mirror_host_valid = false;
    if (_param_mirror) {
        luisa::vector<uint32_t> zero(16u, 0u);
        _stream << _param_mirror.copy_from(luisa::span<const uint32_t>{zero.data(), zero.size()})
                << compute::synchronize();
    }
    return Status::success();
}

// ---------------------------------------------------------------------------
// PR-8: CUDA graph eligibility / probe / teardown
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4Engine::_validate_graph_request() noexcept {
    // Eligibility matrix (plan 02 section 4):
    //  - cuda_nvrtc + graph requested: unsupported (native dispatches are
    //    CustomCommand, refused by CudaGraphExt);
    //  - DX/VK + graph requested: unsupported (no CudaGraphExt);
    //  - R2 (offload) + graph requested: unsupported (dynamic routing /
    //    residency);
    //  - graph-unsafe QSA geometry (non-fused ingest, FP8 KV cache,
    //    qsa_top_k_blocks > 512, qsa_idx_q_heads > 4): unsupported (the
    //    mirror-based graph QSA kernels cannot represent it);
    //  - sync_per_kernel + graph flag: deliberate bypass (graph_reason
    //    "sync_per_kernel"), never an error;
    //  - CUDA + DSL + R1 + enable_cuda_graphs: permitted after the probe.
    // All static unsupported checks run BEFORE the sync_per_kernel bypass: an
    // unsupported request must fail closed even when per-kernel timing is asked.
    if (!_graph_requested) {
        _graph_reason = "disabled";
        return Status::success();
    }
    if (_ops->kernel_mode() != Qwen4KernelMode::dsl || !_ops->dsl_only()) {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay requires the DSL kernel mode (cuda_nvrtc uses "
                             "native CustomCommand dispatches that CudaGraphExt refuses)",
                             "cuda_graph");
    }
    if (luisa::string_view{_device.backend_name()} != "cuda") {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay requires the CUDA backend (no CudaGraphExt)",
                             "cuda_graph");
    }
    if (_offload_enabled) {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay requires the fully resident R1 mode "
                             "(--no-offload): dynamic offload routing is not admitted in a graph",
                             "cuda_graph");
    }
    if (!_grouped_moe_supported() || !grouped_moe_r1()) {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay requires the grouped R1 grouped-MoE path",
                             "cuda_graph");
    }
    if (!_qsa_fused_ingest_supported()) {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay requires the graph-safe fused QSA ingest kernels",
                             "cuda_graph");
    }
    if (_state->qsa().kv_dtype() == luisa::qwen::QwenKvDType::fp8_e4m3) {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay does not support an FP8 KV cache",
                             "cuda_graph");
    }
    if (_geometry.qsa_top_k_blocks > 512u) {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay requires qsa_top_k_blocks <= 512", "cuda_graph");
    }
    if (_geometry.qsa_idx_q_heads > 4u) {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay requires qsa_idx_q_heads <= 4", "cuda_graph");
    }
    if (_graph_bench_sync_mode) {
        _graph_eligible = false;
        _graph_reason = "sync_per_kernel";
        return Status::success();
    }
    _graph_ext = _device.extension<compute::CudaGraphExt>();
    if (_graph_ext == nullptr) {
        return Status::error(StatusCode::unsupported,
                             "CUDA graph replay requires CudaGraphExt (CUDA backend only)",
                             "cuda_graph");
    }
    _graph_eligible = true;
    _graph_reason = "direct";
    return Status::success();
}

// Tiny standalone instantiate/replay probe: a 1-element buffer is uploaded,
// bumped by a 32-thread kernel, graph-captured, instantiated, launched twice
// and read back. A capability flag alone is insufficient evidence (plan 02).
[[nodiscard]] Status Qwen4Engine::_probe_cuda_graph() noexcept {
    if (_graph_ext == nullptr) {
        return Status::error(StatusCode::unsupported, "CudaGraphExt unavailable during probe", "cuda_graph");
    }
    compute::Kernel1D<void(compute::Buffer<uint32_t>)> probe_kernel =
        [](compute::BufferVar<uint32_t> b) noexcept {
            compute::set_block_size(32u, 1u, 1u);
            $if(compute::thread_x() == 0u) {
                b.write(0u, b.read(0u) + 1u);
            };
        };
    auto kernel = _device.compile(probe_kernel);
    if (!kernel || !kernel.compile_ok()) {
        return Status::error(StatusCode::unsupported, "CUDA graph probe shader compile failed", "cuda_graph");
    }
    auto buf = _device.create_buffer<uint32_t>(1u);
    if (!buf) {
        return Status::error(StatusCode::unsupported, "CUDA graph probe buffer allocation failed", "cuda_graph");
    }
    luisa::vector<uint32_t> init{7u};
    auto cmd = compute::CommandList::create();
    cmd << buf.view().copy_from(luisa::span<const uint32_t>{init.data(), 1u});
    // Two nodes depend on the upload (Hazard edges): each launch sets the
    // value to 7 and bumps it twice, so a correct replay always reads 9.
    cmd << kernel(buf.view()).dispatch(32u);
    cmd << kernel(buf.view()).dispatch(32u);
    auto graph = _graph_ext->create_graph(cmd.commit().command_list());
    if (graph.handle().handle == compute::CudaGraphExt::invalid_handle) {
        return Status::error(StatusCode::unsupported,
                             "CudaGraphExt refused the probe command list (create_graph failed)",
                             "cuda_graph");
    }
    auto exec = _graph_ext->instantiate(graph.handle().handle);
    if (exec.handle().handle == compute::CudaGraphExt::invalid_handle) {
        return Status::error(StatusCode::unsupported,
                             "CudaGraphExt failed to instantiate the probe graph", "cuda_graph");
    }
    for (int i = 0; i < 2; ++i) {
        _graph_ext->launch(exec.handle().handle, _stream.handle());
    }
    luisa::vector<uint32_t> out{0u};
    _stream << buf.view().copy_to(luisa::span<uint32_t>{out.data(), 1u}) << compute::synchronize();
    if (out[0] != 9u) {
        return Status::error(StatusCode::unsupported,
                             luisa::format("CUDA graph probe replay produced {} (expected 9)", out[0]),
                             "cuda_graph");
    }
    _graph_reason = "direct";
    return Status::success();
}

void Qwen4Engine::teardown_graphs() noexcept {
    _graph_active = false;
    _last_graph_segments = 0u;
    _graph_seg_b_greedy = false;
    _graph_seg_b_want_logits = false;
    // After teardown the engine is back to direct mode when graphs are eligible.
    if (_graph_eligible) { _graph_reason = "direct"; }
    if (_graph_ext == nullptr) {
        _graph_seg_a_exec.reset();
        _graph_seg_b_exec.reset();
        _graph_seg_a.reset();
        _graph_seg_b.reset();
        return;
    }
    // CudaGraphExt requires the stream to be synchronized BEFORE exec/graph
    // destruction (the captured nodes may still be running).
    if (_graph_seg_a_exec.has_value() || _graph_seg_b_exec.has_value()) {
        _stream.synchronize();
    }
    // Execs first, then the graph templates (children never outlive parents).
    if (_graph_seg_b_exec.has_value()) { _graph_seg_b_exec.reset(); }
    if (_graph_seg_a_exec.has_value()) { _graph_seg_a_exec.reset(); }
    if (_graph_seg_b.has_value()) { _graph_seg_b.reset(); }
    if (_graph_seg_a.has_value()) { _graph_seg_a.reset(); }
}

[[nodiscard]] Status Qwen4Engine::graph_request_validation() const noexcept {
    if (!_graph_requested) { return Status::success(); }
    if (_graph_reason == "sync_per_kernel") { return Status::success(); }
    if (_graph_eligible) { return Status::success(); }
    return Status::error(StatusCode::unsupported,
                         "CUDA graph replay is not supported for this configuration",
                         _graph_reason);
}

// ---------------------------------------------------------------------------
// PR-8: forward
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// HC pre-mix (shared by the attn / MoE hyper-connection blocks)
// ---------------------------------------------------------------------------
[[nodiscard]] bool Qwen4Engine::_hc_pre_mix_fused_supported(uint32_t C, uint32_t H,
                                                            uint32_t B) const noexcept {
    // PR-5A fused pre-mix geometry gate: both K values (B for the up
    // projection, C*H for the down/inject projections) and H must be
    // pack-aligned for the active weight format (a packed word may not cross
    // an HC-stream boundary), and the fused norm kernel covers C <= 4.
    if (C == 0u || C > 4u || H == 0u || B == 0u) { return false; }
    const uint64_t SW = static_cast<uint64_t>(C) * H;
    const auto fmt = _ops->weight_format();
    const uint32_t pack = fmt == Qwen4WeightFormat::bf16 ? 2u :
                          fmt == Qwen4WeightFormat::w4_a16 ? 8u : 4u;
    if (SW % pack != 0u || H % pack != 0u || B % pack != 0u) { return false; }
    const uint32_t group = _ops->weight_group();
    if (fmt == Qwen4WeightFormat::q8_0 && (SW % 32u != 0u || B % 32u != 0u)) { return false; }
    if (fmt == Qwen4WeightFormat::w4_a16 && (SW % group != 0u || B % group != 0u)) { return false; }
    return true;
}

[[nodiscard]] Status Qwen4Engine::_hc_pre_mix_run(compute::CommandList &cmd,
                                                  compute::BufferView<float> X,
                                                  const Qwen4PersistentTensor &norm,
                                                  const Qwen4PersistentTensor &down,
                                                  const Qwen4PersistentTensor &up,
                                                  const Qwen4PersistentTensor *inject,
                                                  compute::BufferView<float> block_in_out,
                                                  compute::BufferView<float> inj_out,
                                                  uint32_t T) noexcept {
    const auto &g = _geometry;
    const uint32_t SW = g.stream_width();
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t B = g.hc_bottleneck;
    if (!_hc_pre_mix_fused_supported(C, H, B)) {
        return err_internal("fused HC pre-mix requested for unsupported geometry", "hc_pre_mix");
    }
    const auto norm_x = _norm_x_buf.subview(0, static_cast<size_t>(T) * SW);
    const auto r = _hc_r_buf.subview(0, static_cast<size_t>(T) * B);
    if (_hc_pre_mix_two_launch) {
        // Two-launch candidate: hc_norm_down_silu (disjoint norm-writer CTA
        // set) + hc_up_mix_inject.
        if (auto st = _ops->hc_norm_down_silu(cmd, X, norm.f32, norm_x, down.data,
                                              _scales_or_dummy(down), r, T, C, H, B,
                                              kQwen4NormEps, _norm_convention);
            !st.ok()) {
            return st;
        }
    } else {
        // Three-launch baseline: hc_branch_rmsnorm + hc_down_silu +
        // hc_up_mix_inject.
        if (auto st = _ops->hc_branch_rmsnorm(cmd, X, norm.f32, norm_x, T, C, H, kQwen4NormEps,
                                              _norm_convention);
            !st.ok()) {
            return st;
        }
        if (auto st = _ops->hc_down_silu(cmd, norm_x, down.data, _scales_or_dummy(down), r, T, C,
                                         H, B);
            !st.ok()) {
            return st;
        }
    }
    const auto w_inject = inject != nullptr ? inject->data : compute::BufferView<uint32_t>{};
    const auto s_inject = inject != nullptr ? _scales_or_dummy(*inject) : compute::BufferView<float>{};
    const auto inj_view = inject != nullptr ? inj_out : compute::BufferView<float>{};
    return _ops->hc_up_mix_inject(cmd, r, norm_x, up.data, _scales_or_dummy(up), w_inject,
                                  s_inject, block_in_out, inj_view, T, C, H, B);
}

[[nodiscard]] Status Qwen4Engine::_hc_pre_mix(compute::CommandList &cmd, uint32_t layer,
                                              Qwen4TensorRole norm_role, Qwen4TensorRole down_role,
                                              Qwen4TensorRole up_role, Qwen4TensorRole inject_role,
                                              uint32_t T) noexcept {
    const auto &g = _geometry;
    const uint32_t SW = g.stream_width();
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t B = g.hc_bottleneck;
    const Qwen4PersistentTensor *norm = nullptr;
    const Qwen4PersistentTensor *down = nullptr;
    const Qwen4PersistentTensor *up = nullptr;
    const Qwen4PersistentTensor *inject = nullptr;
    if (auto s = _need(norm_role, layer, norm); !s.ok()) { return s; }
    if (auto s = _need(down_role, layer, down); !s.ok()) { return s; }
    if (auto s = _need(up_role, layer, up); !s.ok()) { return s; }
    if (auto s = _need(inject_role, layer, inject); !s.ok()) { return s; }
    const bool fused = _hc_pre_mix_fused_supported(C, H, B);
    Status s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "hc_pre_mix", layer,
        bench_gemm_flops(T, B, SW) + bench_gemm_flops(T, SW, B) + bench_gemm_flops(T, C, SW),
        bench_gemm_bytes(*down, T, B, SW) + bench_gemm_bytes(*up, T, SW, B) +
            bench_gemm_bytes(*inject, T, C, SW) + 3ull * T * SW * sizeof(float),
        s, [&]() -> Status {
            if (fused) {
                return _hc_pre_mix_run(cmd, _x_buf.view(0, static_cast<size_t>(T) * SW), *norm,
                                       *down, *up, inject,
                                       _block_in_buf.view(0, static_cast<size_t>(T) * H),
                                       _hc_inj_buf.view(0, static_cast<size_t>(T) * C), T);
            }
            // Legacy fail-closed fallback for geometries the fused kernels do
            // not cover (unaligned K or C > 4).
            if (auto st = _ops->hc_branch_rmsnorm(cmd, _x_buf.view(0, static_cast<size_t>(T) * SW),
                                                  norm->f32,
                                                  _norm_x_buf.subview(0, static_cast<size_t>(T) * SW),
                                                  T, C, H, kQwen4NormEps, _norm_convention);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, _norm_x_buf.subview(0, static_cast<size_t>(T) * SW), *down,
                                   _hc_r_buf.subview(0, static_cast<size_t>(T) * B), T, B, SW);
                !st.ok()) {
                return st;
            }
            if (auto st = _ops->hc_silu_scale(cmd, _hc_r_buf.subview(0, static_cast<size_t>(T) * B),
                                              _hc_r_buf.subview(0, static_cast<size_t>(T) * B), T, B, C);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, _hc_r_buf.subview(0, static_cast<size_t>(T) * B), *up,
                                   _hc_up_buf.subview(0, static_cast<size_t>(T) * SW), T, SW, B);
                !st.ok()) {
                return st;
            }
            if (auto st = _ops->hc_gate_mix_avg(cmd, _norm_x_buf.subview(0, static_cast<size_t>(T) * SW),
                                                _hc_up_buf.subview(0, static_cast<size_t>(T) * SW),
                                                _block_in_buf.view(0, static_cast<size_t>(T) * H), T,
                                                C, H);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, _norm_x_buf.subview(0, static_cast<size_t>(T) * SW), *inject,
                                   _hc_inj_raw_buf.subview(0, static_cast<size_t>(T) * C), T, C, SW);
                !st.ok()) {
                return st;
            }
            return _ops->hc_scale_sigmoid2(cmd, _hc_inj_raw_buf.subview(0, static_cast<size_t>(T) * C),
                                           _hc_inj_buf.view(0, static_cast<size_t>(T) * C), T, C);
        }());
    return s;
}

[[nodiscard]] Status Qwen4Engine::_final_hc_mixer(compute::CommandList &cmd, uint32_t T) noexcept {
    const auto &g = _geometry;
    const uint32_t SW = g.stream_width();
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t B = g.hc_bottleneck;
    const Qwen4PersistentTensor *final_norm = nullptr;
    const Qwen4PersistentTensor *final_down = nullptr;
    const Qwen4PersistentTensor *final_up = nullptr;
    if (auto s = _need(Qwen4TensorRole::final_hc_norm, kQwen4GlobalLayer, final_norm); !s.ok()) {
        return s;
    }
    if (auto s = _need(Qwen4TensorRole::final_hc_down, kQwen4GlobalLayer, final_down); !s.ok()) {
        return s;
    }
    if (auto s = _need(Qwen4TensorRole::final_hc_up, kQwen4GlobalLayer, final_up); !s.ok()) {
        return s;
    }
    const bool fused = _hc_pre_mix_fused_supported(C, H, B);
    Status s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "final_hc_mixer", kQwen4BenchGlobalLayer,
        bench_gemm_flops(T, B, SW) + bench_gemm_flops(T, SW, B),
        bench_gemm_bytes(*final_down, T, B, SW) + bench_gemm_bytes(*final_up, T, SW, B) +
            2ull * static_cast<uint64_t>(T) * SW * sizeof(float),
        s, [&]() -> Status {
            if (fused) {
                return _hc_pre_mix_run(cmd, _x_buf.view(0, static_cast<size_t>(T) * SW),
                                       *final_norm, *final_down, *final_up, nullptr,
                                       _final_h_buf.subview(0, static_cast<size_t>(T) * H),
                                       compute::BufferView<float>{}, T);
            }
            if (auto st = _ops->hc_branch_rmsnorm(
                    cmd, _x_buf.view(0, static_cast<size_t>(T) * SW), final_norm->f32,
                    _norm_x_buf.subview(0, static_cast<size_t>(T) * SW), T, C, H, kQwen4NormEps,
                    _norm_convention);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, _norm_x_buf.subview(0, static_cast<size_t>(T) * SW),
                                   *final_down, _hc_r_buf.subview(0, static_cast<size_t>(T) * B), T,
                                   B, SW);
                !st.ok()) {
                return st;
            }
            if (auto st = _ops->hc_silu_scale(cmd, _hc_r_buf.subview(0, static_cast<size_t>(T) * B),
                                              _hc_r_buf.subview(0, static_cast<size_t>(T) * B), T,
                                              B, C);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, _hc_r_buf.subview(0, static_cast<size_t>(T) * B),
                                   *final_up, _hc_up_buf.subview(0, static_cast<size_t>(T) * SW),
                                   T, SW, B);
                !st.ok()) {
                return st;
            }
            return _ops->hc_gate_mix_avg(cmd,
                                         _norm_x_buf.subview(0, static_cast<size_t>(T) * SW),
                                         _hc_up_buf.subview(0, static_cast<size_t>(T) * SW),
                                         _final_h_buf.subview(0, static_cast<size_t>(T) * H), T,
                                         C, H);
        }());
    return s;
}

// ---------------------------------------------------------------------------
// GDN sequence mixing
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4Engine::_gdn_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                             uint32_t pos0) noexcept {
    (void)pos0;
    const auto &g = _geometry;
    const uint32_t H = g.hidden_size;
    const uint32_t SW = g.stream_width();
    const uint32_t C = g.hc_streams;
    const uint32_t qkv_dim = g.gdn_qkv_dim();
    const uint32_t q_dim = g.gdn_q_dim();
    const uint32_t k_dim = g.gdn_k_dim();
    const uint32_t v_dim = g.gdn_v_dim();
    const uint32_t v_heads = g.gdn_v_heads;
    const uint32_t gdn_l = g.gdn_layer_index(layer);
    const Qwen4PersistentTensor *qkv_proj = nullptr;
    const Qwen4PersistentTensor *z_proj = nullptr;
    const Qwen4PersistentTensor *b_proj = nullptr;
    const Qwen4PersistentTensor *a_proj = nullptr;
    const Qwen4PersistentTensor *conv_w = nullptr;
    const Qwen4PersistentTensor *a_log = nullptr;
    const Qwen4PersistentTensor *dt_bias = nullptr;
    const Qwen4PersistentTensor *out_norm = nullptr;
    const Qwen4PersistentTensor *out_proj = nullptr;
    if (auto s = _need(Qwen4TensorRole::gdn_qkv_proj, layer, qkv_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::gdn_z_proj, layer, z_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::gdn_b_proj, layer, b_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::gdn_a_proj, layer, a_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::gdn_conv1d_weight, layer, conv_w); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::gdn_a_log, layer, a_log); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::gdn_dt_bias, layer, dt_bias); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::gdn_out_norm, layer, out_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::gdn_out_proj, layer, out_proj); !s.ok()) { return s; }

    const auto x_in = _block_in_buf.view(0, static_cast<size_t>(T) * H);
    Status s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "gdn_in_proj", layer,
        bench_gemm_flops(T, qkv_dim, H) + bench_gemm_flops(T, v_dim, H) +
            2ull * bench_gemm_flops(T, v_heads, H),
        bench_gemm_bytes(*qkv_proj, T, qkv_dim, H) + bench_gemm_bytes(*z_proj, T, v_dim, H) +
            bench_gemm_bytes(*b_proj, T, v_heads, H) + bench_gemm_bytes(*a_proj, T, v_heads, H),
        s, [&]() -> Status {
            if (auto st = _project(cmd, x_in, *qkv_proj,
                                   _gdn_qkv_buf.subview(0, static_cast<size_t>(T) * qkv_dim), T,
                                   qkv_dim, H);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, x_in, *z_proj,
                                   _gdn_z_buf.subview(0, static_cast<size_t>(T) * v_dim), T, v_dim, H);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, x_in, *b_proj,
                                   _gdn_b_buf.subview(0, static_cast<size_t>(T) * v_heads), T, v_heads,
                                   H);
                !st.ok()) {
                return st;
            }
            return _project(cmd, x_in, *a_proj,
                            _gdn_a_buf.subview(0, static_cast<size_t>(T) * v_heads), T, v_heads, H);
        }());
    if (!s.ok()) { return s; }
    const uint32_t ring_w = (g.gdn_conv_kernel - 1u) * qkv_dim;
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "gdn_conv4_gates", layer,
        static_cast<uint64_t>(T) * qkv_dim * (2ull * g.gdn_conv_kernel + 6ull),
        (static_cast<uint64_t>(T) * qkv_dim * 2ull + ring_w * 2ull) * sizeof(float),
        s, [&]() -> Status {
            // PR-4A: T == 1 decode uses the fused conv+SiLU+L2 norm + V SiLU +
            // gates + IN-PLACE ring update in ONE launch (removes the separate
            // ring-update launch and the D2D ring copy for this path). T > 1
            // prefill/chunk fuses conv+gates but keeps a separate ordered ring
            // output + copy so every token item reads the same initial history.
            if (T == 1u) {
                return _ops->gdn_conv_ring_gates_fused(
                    cmd, _gdn_qkv_buf.subview(0, static_cast<size_t>(T) * qkv_dim), conv_w->f32,
                    _gdn_a_buf.subview(0, static_cast<size_t>(T) * v_heads),
                    _gdn_b_buf.subview(0, static_cast<size_t>(T) * v_heads), a_log->f32,
                    dt_bias->f32, _state->gdn_conv_ring_view(gdn_l),
                    _state->gdn_conv_ring_view(gdn_l),
                    _gdn_q_buf.subview(0, static_cast<size_t>(T) * q_dim),
                    _gdn_k_buf.subview(0, static_cast<size_t>(T) * k_dim),
                    _gdn_v_buf.subview(0, static_cast<size_t>(T) * v_dim),
                    _gdn_beta_buf.subview(0, static_cast<size_t>(T) * v_heads),
                    _gdn_g_buf.subview(0, static_cast<size_t>(T) * v_heads), T, g.gdn_qk_heads,
                    v_heads, g.gdn_head_dim, g.gdn_conv_kernel, kQwen4NormEps,
                    /*in_place_history=*/true);
            }
                        // T > 1 uses the same fused conv+gates launch, but writes the ordered
            // ring result to separate scratch so every token item reads the
            // initial history. Keep the D2D state copy after that launch.
            if (auto st = _ops->gdn_conv_ring_gates_fused(
                    cmd, _gdn_qkv_buf.subview(0, static_cast<size_t>(T) * qkv_dim), conv_w->f32,
                    _gdn_a_buf.subview(0, static_cast<size_t>(T) * v_heads),
                    _gdn_b_buf.subview(0, static_cast<size_t>(T) * v_heads), a_log->f32,
                    dt_bias->f32, _state->gdn_conv_ring_view(gdn_l),
                    _gdn_ring_scratch.subview(0, ring_w),
                    _gdn_q_buf.subview(0, static_cast<size_t>(T) * q_dim),
                    _gdn_k_buf.subview(0, static_cast<size_t>(T) * k_dim),
                    _gdn_v_buf.subview(0, static_cast<size_t>(T) * v_dim),
                    _gdn_beta_buf.subview(0, static_cast<size_t>(T) * v_heads),
                    _gdn_g_buf.subview(0, static_cast<size_t>(T) * v_heads), T, g.gdn_qk_heads,
                    v_heads, g.gdn_head_dim, g.gdn_conv_kernel, kQwen4NormEps,
                    /*in_place_history=*/false);
                !st.ok()) {
                return st;
            }
            cmd << _state->gdn_conv_ring_view(gdn_l).copy_from(_gdn_ring_scratch.subview(0, ring_w));
            return Status::success();
        }());
    if (!s.ok()) { return s; }
    const auto q = _gdn_q_buf.subview(0, static_cast<size_t>(T) * q_dim);
    const auto k = _gdn_k_buf.subview(0, static_cast<size_t>(T) * k_dim);
    const auto v = _gdn_v_buf.subview(0, static_cast<size_t>(T) * v_dim);
    const auto beta = _gdn_beta_buf.subview(0, static_cast<size_t>(T) * v_heads);
    const auto g_decay = _gdn_g_buf.subview(0, static_cast<size_t>(T) * v_heads);
    const auto out = _gdn_attn_out.subview(0, static_cast<size_t>(T) * v_dim);
    const uint64_t gdn_state_elems =
        static_cast<uint64_t>(v_heads) * g.gdn_head_dim * g.gdn_head_dim;
    if (T <= 8u) {
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "gdn_recurrent", layer,
            static_cast<uint64_t>(T) * gdn_state_elems * 6ull,
            (2ull * gdn_state_elems + static_cast<uint64_t>(T) * (q_dim + k_dim + 2ull * v_dim)) *
                sizeof(float),
            s, _ops->gdn_recurrent(cmd, q, k, v, beta, g_decay, _state->gdn_recurrent_view(gdn_l),
                                   out, T, g.gdn_qk_heads, v_heads, g.gdn_head_dim));
        if (!s.ok()) { return s; }
    } else {
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "gdn_chunk64", layer,
            static_cast<uint64_t>(T) * gdn_state_elems * 6ull,
            (2ull * gdn_state_elems + static_cast<uint64_t>(T) * (q_dim + k_dim + 4ull * v_dim)) *
                sizeof(float),
            s, _ops->gdn_chunk64_wy_ut(cmd, q, k, v, beta, g_decay,
                                       _state->gdn_recurrent_view(gdn_l),
                                       _gdn_w_scratch.subview(0, static_cast<size_t>(T) * v_dim),
                                       _gdn_vnew_scratch.subview(0, static_cast<size_t>(T) * v_dim),
                                       out, T, g.gdn_qk_heads, v_heads, g.gdn_head_dim));
        if (!s.ok()) { return s; }
    }
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "gdn_out_proj", layer,
        bench_gemm_flops(T, H, v_dim) + static_cast<uint64_t>(T) * v_dim * 6ull,
        bench_gemm_bytes(*out_proj, T, H, v_dim) +
            static_cast<uint64_t>(T) * v_dim * 3ull * sizeof(float),
        s, [&]() -> Status {
            if (auto st = _ops->gdn_sigmoid_gated_rmsnorm(
                    cmd, out, _gdn_z_buf.subview(0, static_cast<size_t>(T) * v_dim), out_norm->f32,
                    _gdn_normed.subview(0, static_cast<size_t>(T) * v_dim), T, v_heads, g.gdn_head_dim,
                    kQwen4NormEps);
                !st.ok()) {
                return st;
            }
            // PR-4B: the GDN out_proj folds the attention HC residual
            // X[t, c*H+d] += inj[t, c] * dot[t, d] into the projection epilogue
            // (one launch; the standalone hc_post_inject for the attention
            // block is gone). block_out is not required by any caller.
            return _project_hc_inject(
                cmd, _gdn_normed.subview(0, static_cast<size_t>(T) * v_dim), *out_proj,
                _hc_inj_buf.view(0, static_cast<size_t>(T) * C),
                _x_buf.view(0, static_cast<size_t>(T) * SW),
                _block_out_buf.view(0, static_cast<size_t>(T) * H), T, H, v_dim, C,
                /*write_block_out=*/false);
        }());
    return s;
}

// ---------------------------------------------------------------------------
// QSA sequence mixing
// ---------------------------------------------------------------------------
[[nodiscard]] bool Qwen4Engine::_qsa_fused_ingest_supported() const noexcept {
    const auto &g = _geometry;
    // PR-5B fused ingest: head_dim <= 256 with head_dim % 32 == 0 (warp-wise
    // norm/rope) and idx_head_dim <= 256 (compress stage bound).
    return g.qsa_head_dim > 0u && g.qsa_head_dim <= 256u && g.qsa_head_dim % 32u == 0u &&
           g.qsa_idx_head_dim > 0u && g.qsa_idx_head_dim <= 256u;
}

[[nodiscard]] Status Qwen4Engine::_ensure_qsa_split_buffers(uint64_t rows, uint32_t chunks,
                                                            uint32_t head_dim) noexcept {
    if (rows == 0u || chunks == 0u || head_dim == 0u) {
        return err_invalid("split attention buffer geometry must be nonzero", "split");
    }
    const uint64_t ml_needed = rows * chunks;
    const uint64_t acc_needed = ml_needed * head_dim;
    if (ml_needed > 0xFFFFFFFFull || acc_needed > 0xFFFFFFFFull) {
        return Status::error(StatusCode::invalid_argument,
                             "split attention partial buffers exceed the 2^32 element limit",
                             "split");
    }
    if (ml_needed > _qsa_split_rows * _qsa_split_chunks || !_qsa_split_m || !_qsa_split_l ||
        !_qsa_split_acc || _qsa_split_dim < head_dim) {
        // The split partials are referenced by captured graphs when the
        // long-context split path is active: a reallocation invalidates every
        // captured graph through the epoch bump (recapture before replay).
        ++_graph_buffer_epoch;
        _qsa_split_rows = rows;
        _qsa_split_chunks = chunks;
        _qsa_split_dim = head_dim;
        _qsa_split_m = _device.create_buffer<float>(static_cast<size_t>(ml_needed));
        _qsa_split_l = _device.create_buffer<float>(static_cast<size_t>(ml_needed));
        _qsa_split_acc = _device.create_buffer<float>(static_cast<size_t>(acc_needed));
        if (!_qsa_split_m || !_qsa_split_l || !_qsa_split_acc) {
            return Status::error(StatusCode::out_of_memory,
                                 "failed to allocate the split attention partial buffers",
                                 "split");
        }
    }
    return Status::success();
}

[[nodiscard]] Status Qwen4Engine::_qsa_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                             uint32_t pos0) noexcept {
    const auto &g = _geometry;
    const uint32_t H = g.hidden_size;
    const uint32_t SW = g.stream_width();
    const uint32_t C = g.hc_streams;
    const uint32_t q_dim = g.qsa_q_dim();
    const uint32_t kv_dim = g.qsa_kv_dim();
    const uint32_t idx_dim = g.qsa_idx_dim();
    const uint32_t idx_q_dim = g.qsa_idx_q_heads * g.qsa_idx_head_dim;
    const uint32_t qsa_l = g.qsa_layer_index(layer);
    const Qwen4PersistentTensor *q_gate_proj = nullptr;
    const Qwen4PersistentTensor *k_proj = nullptr;
    const Qwen4PersistentTensor *v_proj = nullptr;
    const Qwen4PersistentTensor *q_norm = nullptr;
    const Qwen4PersistentTensor *k_norm = nullptr;
    const Qwen4PersistentTensor *o_proj = nullptr;
    const Qwen4PersistentTensor *idx_proj = nullptr;
    const Qwen4PersistentTensor *idx_q_norm = nullptr;
    const Qwen4PersistentTensor *idx_k_norm = nullptr;
    if (auto s = _need(Qwen4TensorRole::qsa_q_gate_proj, layer, q_gate_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::qsa_k_proj, layer, k_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::qsa_v_proj, layer, v_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::qsa_q_norm, layer, q_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::qsa_k_norm, layer, k_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::qsa_o_proj, layer, o_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::qsa_idx_proj, layer, idx_proj); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::qsa_idx_q_norm, layer, idx_q_norm); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::qsa_idx_k_norm, layer, idx_k_norm); !s.ok()) { return s; }

    const auto x_in = _block_in_buf.view(0, static_cast<size_t>(T) * H);
    Status s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "qsa_qkv_proj", layer,
        bench_gemm_flops(T, 2u * q_dim, H) + 2ull * bench_gemm_flops(T, kv_dim, H) +
            bench_gemm_flops(T, idx_dim, H),
        bench_gemm_bytes(*q_gate_proj, T, 2u * q_dim, H) + bench_gemm_bytes(*k_proj, T, kv_dim, H) +
            bench_gemm_bytes(*v_proj, T, kv_dim, H) + bench_gemm_bytes(*idx_proj, T, idx_dim, H),
        s, [&]() -> Status {
            if (auto st = _project(cmd, x_in, *q_gate_proj,
                                   _qsa_q_gate_buf.subview(0, static_cast<size_t>(T) * 2u * q_dim), T,
                                   2u * q_dim, H);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, x_in, *k_proj,
                                   _qsa_k_raw_buf.subview(0, static_cast<size_t>(T) * kv_dim), T,
                                   kv_dim, H);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, x_in, *v_proj,
                                   _qsa_v_in_buf.subview(0, static_cast<size_t>(T) * kv_dim), T,
                                   kv_dim, H);
                !st.ok()) {
                return st;
            }
            if (auto st = _project(cmd, x_in, *idx_proj,
                                   _qsa_idx_qk_buf.subview(0, static_cast<size_t>(T) * idx_dim), T,
                                   idx_dim, H);
                !st.ok()) {
                return st;
            }
if (_qsa_fused_ingest_supported()) {
            if (_graph_capture_mode) {
                    // PR-8: graph variant reads the position from the device
                    // parameter mirror; the capture grid is fixed for T == 1
                    // and the upper bound covers every replayable position.
                    if (T != 1u) {
                        return err_internal("graph capture requires T == 1 in _qsa_block", "qsa_graph");
                    }
                    return _ops->qsa_prepare_append_dyn(
                        cmd, _qsa_q_gate_buf.subview(0, static_cast<size_t>(T) * 2u * q_dim),
                        _qsa_k_raw_buf.subview(0, static_cast<size_t>(T) * kv_dim),
                        _qsa_v_in_buf.subview(0, static_cast<size_t>(T) * kv_dim),
                        _qsa_idx_qk_buf.subview(0, static_cast<size_t>(T) * idx_dim), q_norm->f32,
                        k_norm->f32, idx_q_norm->f32,
                        _qsa_q_buf.subview(0, static_cast<size_t>(T) * q_dim),
                        _qsa_gate_buf.subview(0, static_cast<size_t>(T) * q_dim),
                        _qsa_idx_q_buf.subview(0, static_cast<size_t>(T) * idx_q_dim),
                        _qsa_idx_raw_k_buf.subview(0, static_cast<size_t>(T) * g.qsa_idx_head_dim),
                        _state->qsa(), qsa_l, _param_mirror.view(), _max_context - 1u, T,
                        g.qsa_q_heads, g.qsa_kv_heads, g.qsa_head_dim, g.qsa_idx_q_heads,
                        g.qsa_idx_head_dim, g.qsa_rope_dims, kQwen4RopeTheta, kQwen4NormEps,
                        _norm_convention);
                }
                // PR-5B: fused Q/K/index norm+RoPE + KV cache append (all three
                // cache dtypes).
                return _ops->qsa_prepare_append(
                    cmd, _qsa_q_gate_buf.subview(0, static_cast<size_t>(T) * 2u * q_dim),
                    _qsa_k_raw_buf.subview(0, static_cast<size_t>(T) * kv_dim),
                    _qsa_v_in_buf.subview(0, static_cast<size_t>(T) * kv_dim),
                    _qsa_idx_qk_buf.subview(0, static_cast<size_t>(T) * idx_dim), q_norm->f32,
                    k_norm->f32, idx_q_norm->f32,
                    _qsa_q_buf.subview(0, static_cast<size_t>(T) * q_dim),
                    _qsa_gate_buf.subview(0, static_cast<size_t>(T) * q_dim),
                    _qsa_idx_q_buf.subview(0, static_cast<size_t>(T) * idx_q_dim),
                    _qsa_idx_raw_k_buf.subview(0, static_cast<size_t>(T) * g.qsa_idx_head_dim),
                    _state->qsa(), qsa_l, pos0, T, g.qsa_q_heads, g.qsa_kv_heads, g.qsa_head_dim,
                    g.qsa_idx_q_heads, g.qsa_idx_head_dim, g.qsa_rope_dims, kQwen4RopeTheta,
                    kQwen4NormEps, _norm_convention);
            }
            // Legacy fallback for geometries the fused kernel does not cover.
            if (auto st = _ops->qsa_prepare_qkv_idx(
                    cmd, _qsa_q_gate_buf.subview(0, static_cast<size_t>(T) * 2u * q_dim),
                    _qsa_k_raw_buf.subview(0, static_cast<size_t>(T) * kv_dim),
                    _qsa_idx_qk_buf.subview(0, static_cast<size_t>(T) * idx_dim), q_norm->f32,
                    k_norm->f32, idx_q_norm->f32, _qsa_q_buf.subview(0, static_cast<size_t>(T) * q_dim),
                    _qsa_gate_buf.subview(0, static_cast<size_t>(T) * q_dim),
                    _qsa_k_rot_buf.subview(0, static_cast<size_t>(T) * kv_dim),
                    _qsa_idx_q_buf.subview(0, static_cast<size_t>(T) * idx_q_dim),
                    _qsa_idx_raw_k_buf.subview(0, static_cast<size_t>(T) * g.qsa_idx_head_dim), T,
                    pos0, g.qsa_q_heads, g.qsa_kv_heads, g.qsa_head_dim, g.qsa_idx_q_heads,
                    g.qsa_idx_head_dim, g.qsa_rope_dims, kQwen4RopeTheta, kQwen4NormEps,
                    _norm_convention);
                !st.ok()) {
                return st;
            }
            return _ops->qsa_kv_append(cmd, _qsa_k_rot_buf.subview(0, static_cast<size_t>(T) * kv_dim),
                                       _qsa_v_in_buf.subview(0, static_cast<size_t>(T) * kv_dim),
                                       _state->qsa(), qsa_l, pos0, T);
        }());
    if (!s.ok()) { return s; }
    const uint32_t num_blocks = (pos0 + T) / g.qsa_block_size;
    const bool fused_ingest = _qsa_fused_ingest_supported();
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "qsa_indexer", layer,
        2ull * static_cast<uint64_t>(T) * num_blocks * g.qsa_idx_q_heads * g.qsa_idx_head_dim,
        (static_cast<uint64_t>(num_blocks) * g.qsa_idx_head_dim +
         static_cast<uint64_t>(T) * idx_q_dim) *
            sizeof(float),
        s, [&]() -> Status {
            if (fused_ingest) {
                if (_graph_capture_mode) {
                    return _ops->qsa_idx_ingest_select_dyn(
                        cmd, _qsa_idx_q_buf.subview(0, static_cast<size_t>(T) * idx_q_dim),
                        _qsa_idx_raw_k_buf.subview(0, static_cast<size_t>(T) * g.qsa_idx_head_dim),
                        _state->qsa(), qsa_l, idx_k_norm->f32,
                        _qsa_scores_scratch.subview(0, static_cast<size_t>(T) * _qsa_score_stride),
                        _qsa_selected_buf.subview(0, static_cast<size_t>(T) * _qsa_row_stride),
                        _param_mirror.view(), _max_context - 1u, T, g.qsa_block_size,
                        g.qsa_top_k_blocks, g.qsa_idx_q_heads, g.qsa_idx_head_dim,
                        g.qsa_rope_dims, kQwen4RopeTheta, kQwen4NormEps, _norm_convention,
                        _qsa_row_stride, _qsa_score_stride);
                }
                // PR-5B: compress -> score+tail (one launch) -> top-k.
                return _ops->qsa_idx_ingest_select(
                    cmd, _qsa_idx_q_buf.subview(0, static_cast<size_t>(T) * idx_q_dim),
                    _qsa_idx_raw_k_buf.subview(0, static_cast<size_t>(T) * g.qsa_idx_head_dim),
                    _state->qsa(), qsa_l, idx_k_norm->f32,
                    _qsa_scores_scratch.subview(0, static_cast<size_t>(T) * _qsa_score_stride),
                    _qsa_selected_buf.subview(0, static_cast<size_t>(T) * _qsa_row_stride), T, pos0,
                    num_blocks, g.qsa_block_size, g.qsa_top_k_blocks, g.qsa_idx_q_heads,
                    g.qsa_idx_head_dim, g.qsa_rope_dims, kQwen4RopeTheta, kQwen4NormEps,
                    _norm_convention, _qsa_row_stride);
            }
            if (auto st = _ops->qsa_idx_compress_groups(
                    cmd, _qsa_idx_raw_k_buf.subview(0, static_cast<size_t>(T) * g.qsa_idx_head_dim),
                    _state->qsa(), qsa_l, idx_k_norm->f32, T, g.qsa_rope_dims, kQwen4RopeTheta,
                    kQwen4NormEps, _norm_convention);
                !st.ok()) {
                return st;
            }
            return _ops->qsa_idx_score_and_topk(
                cmd, _qsa_idx_q_buf.subview(0, static_cast<size_t>(T) * idx_q_dim),
                _state->qsa().compressed_k_view(qsa_l),
                _qsa_scores_scratch.subview(0, static_cast<size_t>(T) * _qsa_score_stride),
                _qsa_selected_buf.subview(0, static_cast<size_t>(T) * _qsa_row_stride), T, pos0,
                num_blocks, g.qsa_block_size, g.qsa_top_k_blocks, g.qsa_idx_q_heads,
                g.qsa_idx_head_dim, _qsa_row_stride);
        }());
    if (!s.ok()) { return s; }
    const uint32_t approx_attend = std::min(pos0 + T, _qsa_max_selected);
    // PR-5B long-context guard: split-selected-key attention is a large win
    // when the single-launch warp count is far below device occupancy (decode
    // rows at long context: benchmark_qwen4 arm_qsa_ingest_split measured
    // 5.12 ms -> 0.22 ms at ctx=2048/4096 for T=1, and parity holds). It is
    // only applied when the single launch would underfill the device
    // (T * q_heads <= 32) and max_context >= 1024, keeping the partial
    // buffers tiny (<= ~0.6 MiB at the canonical geometry) and never paid on
    // prefill, where the single launch already saturates.
    const bool use_split = _qsa_split_attn_chunk != 0u && _max_context >= 1024u &&
                           static_cast<uint64_t>(T) * g.qsa_q_heads <= 32u &&
                           _qsa_max_selected > _qsa_split_attn_chunk;
    if (use_split) {
        // PR-5B long-context variant: split-selected-key attention. Partials
        // live in the owning split scratch (sized for the whole envelope).
        const uint32_t chunks = (_qsa_max_selected + _qsa_split_attn_chunk - 1u) / _qsa_split_attn_chunk;
        const uint64_t rows = static_cast<uint64_t>(T) * g.qsa_q_heads;
        if (auto st = _ensure_qsa_split_buffers(rows, chunks, g.qsa_head_dim); !st.ok()) {
            return st;
        }
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "qsa_sparse_attn", layer,
            4ull * static_cast<uint64_t>(T) * approx_attend * q_dim,
            (static_cast<uint64_t>(T) * 3ull * q_dim +
             2ull * static_cast<uint64_t>(T) * approx_attend * kv_dim) *
                sizeof(float),
            s, _ops->qsa_sparse_attn_split(
                   cmd, _qsa_q_buf.subview(0, static_cast<size_t>(T) * q_dim),
                   _qsa_gate_buf.subview(0, static_cast<size_t>(T) * q_dim), _state->qsa(), qsa_l,
                   _qsa_selected_buf.subview(0, static_cast<size_t>(T) * _qsa_row_stride),
                   _qsa_split_m.view(0, static_cast<size_t>(rows * chunks)),
                   _qsa_split_l.view(0, static_cast<size_t>(rows * chunks)),
                   _qsa_split_acc.view(0, static_cast<size_t>(rows * chunks * g.qsa_head_dim)),
                   _qsa_attn_out.subview(0, static_cast<size_t>(T) * q_dim), T, g.qsa_q_heads,
                   g.qsa_kv_heads, g.qsa_head_dim, _qsa_max_selected, _qsa_row_stride,
                   _qsa_split_attn_chunk));
    } else {
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "qsa_sparse_attn", layer,
            4ull * static_cast<uint64_t>(T) * approx_attend * q_dim,
            (static_cast<uint64_t>(T) * 3ull * q_dim +
             2ull * static_cast<uint64_t>(T) * approx_attend * kv_dim) *
                sizeof(float),
            s, _ops->qsa_sparse_attn(cmd, _qsa_q_buf.subview(0, static_cast<size_t>(T) * q_dim),
                                     _qsa_gate_buf.subview(0, static_cast<size_t>(T) * q_dim),
                                     _state->qsa(), qsa_l,
                                     _qsa_selected_buf.subview(0,
                                                               static_cast<size_t>(T) * _qsa_row_stride),
                                     _qsa_attn_out.subview(0, static_cast<size_t>(T) * q_dim), T,
                                     g.qsa_q_heads, g.qsa_kv_heads, g.qsa_head_dim,
                                     _qsa_max_selected, _qsa_row_stride));
    }
    if (!s.ok()) { return s; }
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "qsa_o_proj", layer, bench_gemm_flops(T, H, q_dim),
        bench_gemm_bytes(*o_proj, T, H, q_dim), s,
        // PR-4B: QSA o_proj folds the attention HC residual into its epilogue.
        _project_hc_inject(cmd, _qsa_attn_out.subview(0, static_cast<size_t>(T) * q_dim), *o_proj,
                           _hc_inj_buf.view(0, static_cast<size_t>(T) * C),
                           _x_buf.view(0, static_cast<size_t>(T) * SW),
                           _block_out_buf.view(0, static_cast<size_t>(T) * H), T, H, q_dim, C,
                           /*write_block_out=*/false));
    return s;
}

// ---------------------------------------------------------------------------
// PR-6A/6B support gates
// ---------------------------------------------------------------------------
[[nodiscard]] bool Qwen4Engine::_grouped_moe_supported() const noexcept {
    if (!_directory) { return false; }
    const auto &g = _geometry;
    const auto fmt = _ops->weight_format();
    const uint32_t pack = fmt == Qwen4WeightFormat::bf16 ? 2u :
                          fmt == Qwen4WeightFormat::w4_a16 ? 8u : 4u;
    const uint32_t H = g.hidden_size;
    const uint32_t I = g.moe_intermediate_size;
    if (H % pack != 0u || I % pack != 0u) { return false; }
    const uint32_t group = _ops->weight_group();
    if (fmt == Qwen4WeightFormat::q8_0 && (H % 32u != 0u || I % 32u != 0u)) { return false; }
    if (fmt == Qwen4WeightFormat::w4_a16 && (H % group != 0u || I % group != 0u)) { return false; }
    const auto &L = _weights->expert_layout();
    if (L.gate_up_word_offset > UINT32_MAX || L.scales_gate_up_word_offset > UINT32_MAX ||
        L.down_word_offset > UINT32_MAX || L.scales_down_word_offset > UINT32_MAX) {
        return false;
    }
    return true;
}

[[nodiscard]] bool Qwen4Engine::_shared_expert_fused_supported() const noexcept {
    const auto &g = _geometry;
    const auto fmt = _ops->weight_format();
    const uint32_t pack = fmt == Qwen4WeightFormat::bf16 ? 2u :
                          fmt == Qwen4WeightFormat::w4_a16 ? 8u : 4u;
    const uint32_t H = g.hidden_size;
    const uint32_t Is = g.moe_shared_intermediate_size;
    if (H % pack != 0u || Is % pack != 0u) { return false; }
    const uint32_t group = _ops->weight_group();
    if (fmt == Qwen4WeightFormat::q8_0 && (H % 32u != 0u || Is % 32u != 0u)) { return false; }
    if (fmt == Qwen4WeightFormat::w4_a16 && (H % group != 0u || Is % group != 0u)) { return false; }
    return true;
}

// ---------------------------------------------------------------------------
// MoE block (Rule 1 expert-wave protocol, Plan 01 section 3.4 + PR-6)
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4Engine::_moe_block(compute::CommandList &cmd, uint32_t layer, uint32_t T,
                                             uint64_t step_idx) noexcept {
    (void)step_idx;
    const auto &g = _geometry;
    const uint32_t H = g.hidden_size;
    const uint32_t E = g.moe_num_experts;
    const uint32_t K = g.moe_top_k;
    const uint32_t I = g.moe_intermediate_size;
    const uint32_t Is = g.moe_shared_intermediate_size;
    const uint32_t C = g.hc_streams;
    const uint32_t SW = g.stream_width();
    const Qwen4PersistentTensor *router = nullptr;
    const Qwen4PersistentTensor *shared_gate = nullptr;
    const Qwen4PersistentTensor *shared_up = nullptr;
    const Qwen4PersistentTensor *shared_down = nullptr;
    const Qwen4PersistentTensor *shared_gate_w = nullptr;
    if (auto s = _need(Qwen4TensorRole::moe_router, layer, router); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::moe_shared_gate_proj, layer, shared_gate); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::moe_shared_up_proj, layer, shared_up); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::moe_shared_down_proj, layer, shared_down); !s.ok()) { return s; }
    if (auto s = _need(Qwen4TensorRole::moe_shared_expert_gate, layer, shared_gate_w); !s.ok()) {
        return s;
    }
    const bool grouped = _grouped_moe_supported();
    const bool shared_fused = _shared_expert_fused_supported();
    const auto &layout = _weights->expert_layout();
    const auto gate_up_wo = static_cast<uint32_t>(layout.gate_up_word_offset);
    const auto scales_gu_wo = static_cast<uint32_t>(layout.scales_gate_up_word_offset);
    const auto down_wo = static_cast<uint32_t>(layout.down_word_offset);
    const auto scales_down_wo = static_cast<uint32_t>(layout.scales_down_word_offset);
    const uint32_t slot_base = layer * E;

    const auto x_in = _block_in_buf.view(0, static_cast<size_t>(T) * H);
    // ---- router ----------------------------------------------------------------
    {
        Status s = Status::success();
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "moe_router", layer, bench_gemm_flops(T, E, H),
            bench_gemm_bytes(*router, T, E, H), s, [&]() -> Status {
                if (auto st = _project(cmd, x_in, *router,
                                       _router_logits.subview(0, static_cast<size_t>(T) * E), T, E, H);
                    !st.ok()) {
                    return st;
                }
                return _ops->moe_router_topk(cmd, _router_logits.subview(0, static_cast<size_t>(T) * E),
                                             _router_indices.subview(0, static_cast<size_t>(T) * K),
                                             _router_weights.subview(0, static_cast<size_t>(T) * K), T,
                                             E, K);
            }());
        if (!s.ok()) { return s; }
    }
    // ---- shared expert (recorded BEFORE the routing D2H sync so it overlaps) ---
    {
        Status s = Status::success();
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "moe_shared_expert", layer,
            2ull * bench_gemm_flops(T, Is, H) + bench_gemm_flops(T, H, Is) +
                bench_gemm_flops(T, 1u, H),
            bench_gemm_bytes(*shared_gate, T, Is, H) + bench_gemm_bytes(*shared_up, T, Is, H) +
                bench_gemm_bytes(*shared_down, T, H, Is) +
                bench_gemm_bytes(*shared_gate_w, T, 1u, H),
            s, [&]() -> Status {
                if (shared_fused) {
                    // PR-6B: gate+up+SwiGLU in ONE launch, then down+gate logit in
                    // ONE launch (two launches per layer instead of five).
                    if (auto st = _ops->shared_gate_up_swiglu(
                            cmd, x_in, shared_gate->data, _scales_or_dummy(*shared_gate),
                            shared_up->data, _scales_or_dummy(*shared_up),
                            _shared_act_buf.subview(0, static_cast<size_t>(T) * Is), T, H, Is);
                        !st.ok()) {
                        return st;
                    }
                    return _ops->shared_down_and_gate(
                        cmd, _shared_act_buf.subview(0, static_cast<size_t>(T) * Is),
                        shared_down->data, _scales_or_dummy(*shared_down), x_in,
                        shared_gate_w->data, _scales_or_dummy(*shared_gate_w),
                        _shared_out.subview(0, static_cast<size_t>(T) * H),
                        _shared_gate_logit.subview(0, static_cast<size_t>(T)), T, H, Is);
                }
                if (auto st = _project(cmd, x_in, *shared_gate,
                                       _shared_gate_buf.subview(0, static_cast<size_t>(T) * Is), T, Is,
                                       H);
                    !st.ok()) {
                    return st;
                }
                if (auto st = _project(cmd, x_in, *shared_up,
                                       _shared_up_buf.subview(0, static_cast<size_t>(T) * Is), T, Is,
                                       H);
                    !st.ok()) {
                    return st;
                }
                if (auto st = _ops->swiglu_split(
                        cmd, _shared_gate_buf.subview(0, static_cast<size_t>(T) * Is),
                        _shared_up_buf.subview(0, static_cast<size_t>(T) * Is),
                        _shared_act_buf.subview(0, static_cast<size_t>(T) * Is), T, Is);
                    !st.ok()) {
                    return st;
                }
                if (auto st = _project(cmd, _shared_act_buf.subview(0, static_cast<size_t>(T) * Is),
                                       *shared_down, _shared_out.subview(0, static_cast<size_t>(T) * H),
                                       T, H, Is);
                    !st.ok()) {
                    return st;
                }
                return _project(cmd, x_in, *shared_gate_w,
                                _shared_gate_logit.subview(0, static_cast<size_t>(T)), T, 1u, H);
            }());
        if (!s.ok()) { return s; }
    }
    // ---- R1: every expert resident (disable_offload) -> no router D2H ----------
    // PR-6A: unfiltered two-kernel grouped MoE, no per-layer commit or sync.
    if (grouped && !_offload_enabled) {
#if QWEN4_ENABLE_BENCHMARK
        const uint64_t routed_flops =
            static_cast<uint64_t>(T) * K * (2ull * bench_gemm_flops(1u, 2u * I, H) +
                                            bench_gemm_flops(1u, H, I));
#else
        const uint64_t routed_flops = 0u;
#endif
        const uint64_t routed_bytes =
            static_cast<uint64_t>(T) * K * layout.total_bytes +
            static_cast<uint64_t>(T) * K * (H + 2u * I + H) * sizeof(float);
        Status wave_s = Status::success();
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "moe_routed_wave", layer, routed_flops, routed_bytes, wave_s,
            [&]() -> Status {
                if (auto st = _ops->moe_grouped_gate_up_swiglu(
                        cmd, *_directory, x_in,
                        _router_indices.subview(0, static_cast<size_t>(T) * K),
                        _moe_grouped_act.subview(0, static_cast<size_t>(T) * K * I),
                        compute::BufferView<uint32_t>{}, T, K, H, I, E, slot_base, gate_up_wo,
                        scales_gu_wo, down_wo, scales_down_wo, 0u);
                    !st.ok()) {
                    return st;
                }
                return _ops->moe_grouped_down_slot(
                    cmd, *_directory,
                    _moe_grouped_act.subview(0, static_cast<size_t>(T) * K * I),
                    _router_indices.subview(0, static_cast<size_t>(T) * K),
                    _moe_slot_outs.subview(0, static_cast<size_t>(T) * K * H),
                    compute::BufferView<uint32_t>{}, T, K, H, I, E, slot_base, gate_up_wo,
                    scales_gu_wo, down_wo, scales_down_wo, 0u);
            }());
        if (!wave_s.ok()) { return wave_s; }
    } else {
        // ---- download the compact routing result (only T*K*4 bytes) -------------
        cmd << _router_indices.subview(0, static_cast<size_t>(T) * K)
                   .copy_to(luisa::span<uint32_t>{_host_router_indices.data(), static_cast<size_t>(T) * K});
        _stream << cmd.commit();
        cmd.clear();
        // PR-7B router copy wait: record an event AFTER the compact router
        // download on the main stream and wait ONLY on that event before
        // consuming the host router IDs. The shared-expert work recorded
        // before the copy stays eligible to overlap the host bucket build and
        // wave preparation (no full-stream drain and no unrelated later-layer
        // work is issued before the current wave is resolved).
        ++_router_download_count;
        if (_router_copy_event) {
            auto sig = _router_copy_event.signal();
            const uint64_t router_fence = sig.fence;
            _stream << std::move(sig);
            _router_copy_event.synchronize(router_fence);
        } else {
            // Fail safe: without the timeline handle fall back to the full
            // stream wait (never consume host router IDs before the copy).
            _stream.synchronize();
        }

        // ---- host expert grouping & resident-first wave partitioning ------------
        std::fill(_host_expert_counts.begin(), _host_expert_counts.end(), 0u);
        for (uint32_t i = 0u; i < T * K; ++i) {
            const uint32_t e = _host_router_indices[i];
            if (e >= E) {
                return err_internal("router produced an out-of-range expert id", "moe_router_topk");
            }
            ++_host_expert_counts[e];
        }
        _host_unique_experts.clear();
        for (uint32_t e = 0u; e < E; ++e) {
            if (_host_expert_counts[e] != 0u) { _host_unique_experts.emplace_back(e); }
        }
        _host_expert_begin[0] = 0u;
        for (uint32_t e = 0u; e < E; ++e) {
            _host_expert_begin[e + 1u] = _host_expert_begin[e] + _host_expert_counts[e];
        }
        std::copy(_host_expert_begin.begin(), _host_expert_begin.begin() + E,
                  _host_expert_cursor.begin());
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < K; ++k) {
                const uint32_t e = _host_router_indices[t * K + k];
                const uint32_t pos = _host_expert_cursor[e]++;
                _host_sorted_tokens[pos] = t;
                _host_sorted_slots[pos] = k;
            }
        }
        std::stable_sort(_host_unique_experts.begin(), _host_unique_experts.end(),
                         [&](uint32_t a, uint32_t b) {
                             const bool ra = _weights->is_expert_resident(layer, false, a);
                             const bool rb = _weights->is_expert_resident(layer, false, b);
                             return ra != rb ? ra : a < b;
                         });

        const uint32_t W = std::max<uint32_t>(1u, _weights->max_wave_experts());
        uint32_t wave_idx = 0u;
        uint64_t covered = 0u;
        for (size_t wave_begin = 0u; wave_begin < _host_unique_experts.size();
             wave_begin += W, ++wave_idx) {
            const size_t wave_end = std::min(_host_unique_experts.size(), wave_begin + W);
            const luisa::span<const uint32_t> wave_ids{_host_unique_experts.data() + wave_begin,
                                                       wave_end - wave_begin};
            luisa::Clock prepare_clock;
            prepare_clock.tic();
            auto guard_res = _weights->acquire_expert_wave(layer, false, wave_ids);
            const double prepare_ms = prepare_clock.toc();
            if (!guard_res.ok()) { return std::move(guard_res.status); }
            auto guard = std::move(*guard_res.value);
            QWEN4_BENCH_OFFLOAD_SAMPLE(_bench, layer, false, wave_idx, guard.cache_hits(),
                                       guard.cache_misses(), guard.evictions_delta(),
                                       guard.upload_bytes_delta(), prepare_ms);

            if (grouped) {
                // PR-6A: two kernels per wave, filtered to the acquired wave's
                // expert IDs. The wave filter ids live in a device buffer staged
                // from host memory with the same no-overwrite-while-in-flight
                // rule as the old permutation staging (every wave but the last
                // drains before the next upload).
                const uint32_t wcount = static_cast<uint32_t>(wave_ids.size());
                _host_wave_ids.resize(wcount);
                std::memcpy(_host_wave_ids.data(), wave_ids.data(),
                            static_cast<size_t>(wcount) * sizeof(uint32_t));
                for (const auto e : wave_ids) {
                    if (e >= E) {
                        return err_internal("expert wave returned an out-of-range expert id",
                                            "acquire_expert_wave");
                    }
                    covered += _host_expert_counts[e];
                }
                cmd << _wave_ids_dev.subview(0, wcount)
                           .copy_from(luisa::span<const uint32_t>{_host_wave_ids.data(), wcount});
                #if QWEN4_ENABLE_BENCHMARK
                const uint64_t wave_flops =
                    static_cast<uint64_t>(T) * K * (2ull * bench_gemm_flops(1u, 2u * I, H) +
                                                    bench_gemm_flops(1u, H, I));
#else
                const uint64_t wave_flops = 0u;
#endif
                uint64_t wave_bytes = 0u;
                for (const auto id : wave_ids) {
                    wave_bytes += static_cast<uint64_t>(_host_expert_counts[id]) * layout.total_bytes;
                }
                wave_bytes += static_cast<uint64_t>(T) * K * (H + 2u * I + H) * sizeof(float);
                Status wave_s = Status::success();
                QWEN4_BENCH_GPU_CALL(
                    _bench, _stream, cmd, "moe_routed_wave", layer, wave_flops, wave_bytes, wave_s,
                    [&]() -> Status {
                        if (auto st = _ops->moe_grouped_gate_up_swiglu(
                                cmd, *_directory, x_in,
                                _router_indices.subview(0, static_cast<size_t>(T) * K),
                                _moe_grouped_act.subview(0, static_cast<size_t>(T) * K * I),
                                _wave_ids_dev.subview(0, wcount), T, K, H, I, E, slot_base,
                                gate_up_wo, scales_gu_wo, down_wo, scales_down_wo, wcount);
                            !st.ok()) {
                            return st;
                        }
                        return _ops->moe_grouped_down_slot(
                            cmd, *_directory,
                            _moe_grouped_act.subview(0, static_cast<size_t>(T) * K * I),
                            _router_indices.subview(0, static_cast<size_t>(T) * K),
                            _moe_slot_outs.subview(0, static_cast<size_t>(T) * K * H),
                            _wave_ids_dev.subview(0, wcount), T, K, H, I, E, slot_base,
                            gate_up_wo, scales_gu_wo, down_wo, scales_down_wo, wcount);
                    }());
                if (!wave_s.ok()) { return wave_s; }
            } else {
                // ---- legacy per-expert path (oracle / unaligned geometry) -------
                _host_wave_token_perm.clear();
                _host_wave_slot_ids.clear();
                _host_expert_offset.clear();
                for (const auto &view : guard.views()) {
                    _host_expert_offset.emplace_back(static_cast<uint32_t>(_host_wave_token_perm.size()));
                    const uint32_t e = view.expert_id;
                    if (e >= E) {
                        return err_internal("expert wave returned an out-of-range expert id",
                                            "acquire_expert_wave");
                    }
                    const uint32_t begin = _host_expert_begin[e];
                    const uint32_t count = _host_expert_counts[e];
                    if (count == 0u) { continue; }
                    auto *token_dst =
                        static_cast<uint32_t *>(luisa::enlarge_by(_host_wave_token_perm, count));
                    std::memcpy(token_dst, _host_sorted_tokens.data() + begin,
                                static_cast<size_t>(count) * sizeof(uint32_t));
                    auto *slot_dst =
                        static_cast<uint32_t *>(luisa::enlarge_by(_host_wave_slot_ids, count));
                    std::memcpy(slot_dst, _host_sorted_slots.data() + begin,
                                static_cast<size_t>(count) * sizeof(uint32_t));
                }
                const uint32_t assignments = static_cast<uint32_t>(_host_wave_token_perm.size());
                if (assignments == 0u) { continue; }
                covered += assignments;
                cmd << _wave_token_perm_dev.subview(0, assignments)
                           .copy_from(luisa::span<const uint32_t>{_host_wave_token_perm.data(), assignments})
                    << _wave_slot_ids_dev.subview(0, assignments)
                           .copy_from(luisa::span<const uint32_t>{_host_wave_slot_ids.data(), assignments});
                if (auto s = _ops->moe_gather_tokens(cmd, x_in, _wave_token_perm_dev.subview(0, assignments),
                                                     _moe_x_grouped.subview(0, static_cast<size_t>(assignments) * H),
                                                     assignments, H);
                    !s.ok()) {
                    return s;
                }
                const auto &views = guard.views();
#if QWEN4_ENABLE_BENCHMARK
                uint64_t wave_flops = 0u;
                uint64_t wave_bytes = 0u;
                for (size_t vi = 0u; vi < views.size(); ++vi) {
                    const uint32_t offset = _host_expert_offset[vi];
                    const uint32_t count =
                        (vi + 1u < views.size() ? _host_expert_offset[vi + 1u] : assignments) - offset;
                    if (count == 0u) { continue; }
                    wave_flops += bench_gemm_flops(count, 2u * I, H) + bench_gemm_flops(count, H, I);
                    wave_bytes +=
                        static_cast<uint64_t>(views[vi].gate_up.size() + views[vi].down.size()) *
                            sizeof(uint32_t) +
                        static_cast<uint64_t>(views[vi].scales_gate_up.size() +
                                              views[vi].scales_down.size()) *
                            sizeof(float) +
                        2ull * static_cast<uint64_t>(count) * H * sizeof(float);
                }
#endif
                Status wave_s = Status::success();
                QWEN4_BENCH_GPU_CALL(
                    _bench, _stream, cmd, "moe_routed_wave", layer, wave_flops, wave_bytes, wave_s,
                    [&]() -> Status {
                        for (size_t vi = 0u; vi < views.size(); ++vi) {
                            const uint32_t offset = _host_expert_offset[vi];
                            const uint32_t count =
                                (vi + 1u < views.size() ? _host_expert_offset[vi + 1u] : assignments) - offset;
                            if (count == 0u) { continue; }
                            if (auto st = _ops->moe_expert_forward(
                                    cmd,
                                    _moe_x_grouped.subview(static_cast<size_t>(offset) * H,
                                                           static_cast<size_t>(count) * H),
                                    views[vi].gate_up, _view_or_dummy(views[vi].scales_gate_up),
                                    views[vi].down, _view_or_dummy(views[vi].scales_down),
                                    _moe_gate_up_scratch.subview(0, static_cast<size_t>(count) * 2u * I),
                                    _moe_act_scratch.subview(0, static_cast<size_t>(count) * I),
                                    _moe_y_grouped.subview(static_cast<size_t>(offset) * H,
                                                           static_cast<size_t>(count) * H),
                                    count, H, I);
                                !st.ok()) {
                                return st;
                            }
                        }
                        return _ops->moe_scatter_to_slots(
                            cmd, _moe_y_grouped.subview(0, static_cast<size_t>(assignments) * H),
                            _wave_token_perm_dev.subview(0, assignments),
                            _wave_slot_ids_dev.subview(0, assignments),
                            _moe_slot_outs.subview(0, static_cast<size_t>(T) * K * H), assignments, H, K);
                    }());
                if (!wave_s.ok()) { return wave_s; }
            }
            // CRITICAL WAVE INVARIANT (Plan 01 section 3.4 + PR-7B): the wave's
            // commands are submitted BEFORE the ExpertWaveGuard is destroyed, and
            // the guard records the reader fence for its units right after that
            // submit. No wave drains the stream here any more:
            //  - the host staging vectors are fully consumed by the synchronous
            //    commit/record path on every backend before commit() returns, so
            //    the next wave may overwrite them; the next wave's device upload is
            //    stream-ordered behind this submit;
            //  - ReadOnlyBufferManager::evict_units waits on the maximum last-reader
            //    fence of its victims (this wave's fence for units this wave read)
            //    instead of blindly synchronizing; a later layer's router copy wait
            //    has already drained this fence, which makes that wait free;
            //  - the end-of-forward / fail-path synchronize still drains everything.
            if (!cmd.empty()) {
                _stream << cmd.commit();
                cmd.clear();
            }
            guard.mark_submitted();
        }
        // PR-6A host-side wave coverage validation: every (t, k) assignment must
        // have been routed through exactly one acquired wave; otherwise fail
        // closed instead of reducing uninitialized slots.
        if (covered != static_cast<uint64_t>(T) * K) {
            return err_internal("MoE wave partition did not cover every (t, k) assignment",
                                "moe_routed_wave_coverage");
        }
        // Dynamic importance EMA update AFTER the layer's waves (Plan 01 section
        // 3.4): it steers the NEXT layers' eviction decisions, never the pinned
        // current wave.
        if (auto s = _weights->record_router_hits(layer, false, _host_unique_experts); !s.ok()) {
            return s;
        }
    }

    // ---- deterministic 8-slot reduction + shared expert + MoE HC inject (PR-4B) --
    Status red_s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "moe_reduce_inject_fused", layer,
        static_cast<uint64_t>(T) * H * (2ull * K + 3ull) +
            static_cast<uint64_t>(T) * C * H * 3ull,
        (static_cast<uint64_t>(T) * H * (K + 2ull) +
         static_cast<uint64_t>(T) * C * H * 2ull) * sizeof(float), red_s,
        _ops->moe_reduce_inject_fused(cmd, _moe_slot_outs.subview(0, static_cast<size_t>(T) * K * H),
                                      _router_weights.subview(0, static_cast<size_t>(T) * K),
                                      _shared_out.subview(0, static_cast<size_t>(T) * H),
                                      _shared_gate_logit.subview(0, static_cast<size_t>(T)),
                                      _hc_inj_buf.view(0, static_cast<size_t>(T) * C),
                                      _x_buf.view(0, static_cast<size_t>(T) * SW),
                                      _block_out_buf.view(0, static_cast<size_t>(T) * H), T, K, H, C));
    return red_s;
}

// ---------------------------------------------------------------------------
// PR-8: graph recording helpers (T == 1 decode, R1/DSL only)
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4Engine::_record_embed_only(compute::CommandList &cmd) noexcept {
    const auto &g = _geometry;
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t SW = g.stream_width();
    const Qwen4PersistentTensor *embd = nullptr;
    if (auto s = _need(Qwen4TensorRole::token_embd, kQwen4GlobalLayer, embd); !s.ok()) { return s; }
    Status emb_s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "embed_replicate4", kQwen4BenchGlobalLayer,
        static_cast<uint64_t>(SW),
        static_cast<uint64_t>(H * 2ull + SW * sizeof(float)), emb_s,
        _ops->embed_replicate4(cmd, _token_ids_dev.subview(0, 1u), embd->data,
                               _scales_or_dummy(*embd), _x_buf.view(0, static_cast<size_t>(SW)), 1u, H, C,
                               g.vocab_size));
    return emb_s;
}

[[nodiscard]] Status Qwen4Engine::_record_layer_t1(compute::CommandList &cmd, uint32_t layer,
                                                   uint32_t pos0) noexcept {
    const auto &g = _geometry;
    const auto &geom_l = g.ple_layer;
    const bool has_ple = layer == geom_l;
    const uint32_t H = g.hidden_size;
    const uint32_t SW = g.stream_width();
    const uint32_t C = g.hc_streams;
    const uint32_t ped = g.ple_embed_dim();
    // PLE downstream: consumes _ple_embed_buf (materialized outside the graph
    // by the host PLE boundary) at the PLE layer.
    if (has_ple) {
        const Qwen4PersistentTensor *k_proj = nullptr;
        const Qwen4PersistentTensor *v_proj = nullptr;
        const Qwen4PersistentTensor *k_norm = nullptr;
        const Qwen4PersistentTensor *v_norm = nullptr;
        const Qwen4PersistentTensor *conv_norm = nullptr;
        const Qwen4PersistentTensor *conv_w = nullptr;
        if (auto s = _need(Qwen4TensorRole::ple_k_proj, layer, k_proj); !s.ok()) { return s; }
        if (auto s = _need(Qwen4TensorRole::ple_v_proj, layer, v_proj); !s.ok()) { return s; }
        if (auto s = _need(Qwen4TensorRole::ple_k_norm, layer, k_norm); !s.ok()) { return s; }
        if (auto s = _need(Qwen4TensorRole::ple_v_norm, layer, v_norm); !s.ok()) { return s; }
        if (auto s = _need(Qwen4TensorRole::ple_conv_norm, layer, conv_norm); !s.ok()) { return s; }
        if (auto s = _need(Qwen4TensorRole::ple_conv_weight, layer, conv_w); !s.ok()) { return s; }
        Status ple_s = Status::success();
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "ple_downstream", layer,
            bench_gemm_flops(1u, SW, ped) + bench_gemm_flops(1u, H, ped) +
                static_cast<uint64_t>(SW) * (2ull * g.ple_conv_kernel + 8ull),
            bench_gemm_bytes(*k_proj, 1u, SW, ped) + bench_gemm_bytes(*v_proj, 1u, H, ped) +
                4ull * static_cast<uint64_t>(SW) * sizeof(float),
            ple_s, [&]() -> Status {
                if (auto st = _project(cmd, _ple_embed_buf.subview(0, static_cast<size_t>(ped)), *k_proj,
                                       _ple_k_buf.subview(0, static_cast<size_t>(SW)), 1u, SW, ped);
                    !st.ok()) {
                    return st;
                }
                if (auto st = _project(cmd, _ple_embed_buf.subview(0, static_cast<size_t>(ped)), *v_proj,
                                       _ple_v_buf.subview(0, static_cast<size_t>(H)), 1u, H, ped);
                    !st.ok()) {
                    return st;
                }
                if (auto st = _ops->ple_kv_norm_gate(
                        cmd, _x_buf.view(0, static_cast<size_t>(SW)),
                        _ple_k_buf.subview(0, static_cast<size_t>(SW)),
                        _ple_v_buf.subview(0, static_cast<size_t>(H)), k_norm->f32, v_norm->f32,
                        _ple_gv_buf.subview(0, static_cast<size_t>(SW)), 1u, C, H, kQwen4NormEps,
                        _norm_convention);
                    !st.ok()) {
                    return st;
                }
                if (auto st = _ops->ple_dilated_conv4_silu_add(
                        cmd, _ple_gv_buf.subview(0, static_cast<size_t>(SW)), conv_norm->f32,
                        conv_w->f32, _state->ple_conv_ring_view(),
                        _x_buf.view(0, static_cast<size_t>(SW)),
                        _state->ple_conv_ring_scratch_view(), 1u, C, H, g.ple_conv_kernel,
                        g.ple_conv_dilation, kQwen4NormEps, _norm_convention);
                    !st.ok()) {
                    return st;
                }
                cmd << _state->ple_conv_ring_view().copy_from(_state->ple_conv_ring_scratch_view());
                return Status::success();
            }());
        if (!ple_s.ok()) { return ple_s; }
    }
    (void)pos0;
    if (auto s = _hc_pre_mix(cmd, layer, Qwen4TensorRole::attn_hc_norm,
                             Qwen4TensorRole::attn_hc_down, Qwen4TensorRole::attn_hc_up,
                             Qwen4TensorRole::attn_hc_inject, 1u);
        !s.ok()) {
        return s;
    }
    if (g.is_gdn_layer(layer)) {
        // GDN uses no position argument; pos0 only feeds QSA (mirror-based).
        if (auto s = _gdn_block(cmd, layer, 1u, pos0); !s.ok()) { return s; }
    } else {
        if (auto s = _qsa_block(cmd, layer, 1u, pos0); !s.ok()) { return s; }
    }
    if (auto s = _hc_pre_mix(cmd, layer, Qwen4TensorRole::moe_hc_norm,
                             Qwen4TensorRole::moe_hc_down, Qwen4TensorRole::moe_hc_up,
                             Qwen4TensorRole::moe_hc_inject, 1u);
        !s.ok()) {
        return s;
    }
    return _moe_block(cmd, layer, 1u, 0u);
}

[[nodiscard]] Status Qwen4Engine::_prepare_graph_head_buffers(bool greedy, bool want_logits) noexcept {
    const auto &g = _geometry;
    constexpr uint32_t kTileN = 64u;
    const uint32_t tiles =
        static_cast<uint32_t>((static_cast<uint64_t>(g.vocab_size) + kTileN - 1u) / kTileN);
    if (!greedy || want_logits) {
        // Full logits buffer: one row is the graph-mode maximum row count
        // (multi-row results stay on the direct path).
        if (_logits_dev_rows < 1u || !_logits_dev) {
            _logits_dev = _device.create_buffer<float>(static_cast<size_t>(g.vocab_size));
            if (!_logits_dev) {
                return Status::error(StatusCode::out_of_memory, "failed to allocate logits buffer", "logits");
            }
            _logits_dev_rows = 1u;
            ++_graph_buffer_epoch;
        }
    }
    if (!greedy) { return Status::success(); }
    if (!_greedy_cand_v || _greedy_cand_tiles < tiles || _greedy_cand_rows < 1u) {
        const uint32_t t = tiles;
        const uint64_t n = t;
        _greedy_cand_rows = 1u;
        _greedy_cand_tiles = t;
        _greedy_cand_v = _device.create_buffer<float>(static_cast<size_t>(n));
        _greedy_cand_i = _device.create_buffer<uint32_t>(static_cast<size_t>(n));
        _greedy_cand_n = _device.create_buffer<uint32_t>(static_cast<size_t>(n));
        if (!_greedy_cand_v || !_greedy_cand_i || !_greedy_cand_n) {
            return Status::error(StatusCode::out_of_memory, "failed to allocate argmax candidate buffers", "greedy");
        }
        ++_graph_buffer_epoch;
    }
    if (_greedy_id_dev.size() < 1u) {
        _greedy_id_dev = _device.create_buffer<uint32_t>(1u);
        _greedy_nan_dev = _device.create_buffer<uint32_t>(1u);
        if (!_greedy_id_dev || !_greedy_nan_dev) {
            return Status::error(StatusCode::out_of_memory, "failed to allocate greedy result buffers", "greedy");
        }
        ++_graph_buffer_epoch;
    }
    return Status::success();
}

[[nodiscard]] Status Qwen4Engine::_record_final_head_t1(compute::CommandList &cmd, bool greedy,
                                                        bool want_logits) noexcept {
    const auto &g = _geometry;
    const uint32_t H = g.hidden_size;
    if (auto s = _prepare_graph_head_buffers(greedy, want_logits); !s.ok()) { return s; }
    if (greedy) {
        const Qwen4PersistentTensor *lm_head = nullptr;
        if (auto s = _need(Qwen4TensorRole::lm_head, kQwen4GlobalLayer, lm_head); !s.ok()) { return s; }
        if (auto s = _final_hc_mixer(cmd, 1u); !s.ok()) { return s; }
        constexpr uint32_t kTileN = 64u;
        const uint32_t tiles =
            static_cast<uint32_t>((static_cast<uint64_t>(g.vocab_size) + kTileN - 1u) / kTileN);
        const uint64_t cand_needed = tiles;
        Status lm_s = Status::success();
        const auto head_in = _final_h_buf.subview(0, static_cast<size_t>(H));
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "lm_head_greedy", kQwen4BenchGlobalLayer,
            bench_gemm_flops(1u, g.vocab_size, H), bench_gemm_bytes(*lm_head, 1u, g.vocab_size, H),
            lm_s,
            _ops->lm_head_argmax_fused(
                cmd, head_in, lm_head->data, _scales_or_dummy(*lm_head),
                want_logits ? _logits_dev.view(0, static_cast<size_t>(g.vocab_size))
                            : compute::BufferView<float>{},
                _greedy_cand_v.view(0, static_cast<size_t>(cand_needed)),
                _greedy_cand_i.view(0, static_cast<size_t>(cand_needed)),
                _greedy_cand_n.view(0, static_cast<size_t>(cand_needed)),
                _greedy_id_dev.view(0, 1u), _greedy_nan_dev.view(0, 1u), 1u, g.vocab_size, H, kTileN,
                want_logits));
        if (!lm_s.ok()) { return lm_s; }
        // NOTE: no D2H download inside the graph -- the host reads
        // _greedy_id_dev / _greedy_nan_dev after launch (outside the graph).
        return Status::success();
    }
    const Qwen4PersistentTensor *lm_head = nullptr;
    if (auto s = _need(Qwen4TensorRole::lm_head, kQwen4GlobalLayer, lm_head); !s.ok()) { return s; }
    if (auto s = _final_hc_mixer(cmd, 1u); !s.ok()) { return s; }
    const auto head_in = _final_h_buf.subview(0, static_cast<size_t>(H));
    Status lm_s = Status::success();
    QWEN4_BENCH_GPU_CALL(
        _bench, _stream, cmd, "lm_head", kQwen4BenchGlobalLayer,
        bench_gemm_flops(1u, g.vocab_size, H), bench_gemm_bytes(*lm_head, 1u, g.vocab_size, H),
        lm_s,
        _project(cmd, head_in, *lm_head,
                 _logits_dev.view(0, static_cast<size_t>(g.vocab_size)), 1u, g.vocab_size, H));
    return lm_s;
}

[[nodiscard]] Status Qwen4Engine::_capture_segment_a() noexcept {
    if (_graph_ext == nullptr) { return err_internal("graph capture without CudaGraphExt", "graph"); }
    compute::CommandList cmd{};
    Qwen4CommandListDiscarder discarder{cmd};
    if (auto s = _record_embed_only(cmd); !s.ok()) { return s; }
    // Layers before the PLE layer (0 .. ple_layer - 1) -- for the canonical and
    // mock geometry that is exactly layer 0.
    const auto &g = _geometry;
    for (uint32_t l = 0u; l < g.ple_layer; ++l) {
        if (auto s = _record_layer_t1(cmd, l, 0u); !s.ok()) { return s; }
    }
    if (cmd.empty()) {
        return err_internal("graph segment A recorded no commands", "cuda_graph");
    }
    auto graph = _graph_ext->create_graph(cmd.commit().command_list());
    if (graph.handle().handle == compute::CudaGraphExt::invalid_handle) {
        return Status::error(StatusCode::unsupported,
                             "CudaGraphExt refused segment A (create_graph failed)", "cuda_graph");
    }
    auto exec = _graph_ext->instantiate(graph.handle().handle);
    if (exec.handle().handle == compute::CudaGraphExt::invalid_handle) {
        return Status::error(StatusCode::unsupported,
                             "CudaGraphExt failed to instantiate segment A", "cuda_graph");
    }
    _graph_seg_a.emplace(std::move(graph));
    _graph_seg_a_exec.emplace(std::move(exec));
    return Status::success();
}

[[nodiscard]] Status Qwen4Engine::_capture_segment_b(bool greedy, bool want_logits) noexcept {
    if (_graph_ext == nullptr) { return err_internal("graph capture without CudaGraphExt", "graph"); }
    const auto &g = _geometry;
    compute::CommandList cmd{};
    Qwen4CommandListDiscarder discarder{cmd};
    for (uint32_t l = g.ple_layer; l < g.num_layers; ++l) {
        if (auto s = _record_layer_t1(cmd, l, 0u); !s.ok()) { return s; }
    }
    // Mode flags are passed through explicitly; the captured header reflects
    // the request captured here (never a stale previous-mode value).
    if (auto s = _record_final_head_t1(cmd, greedy, want_logits); !s.ok()) { return s; }
    // Device parameter mirror advance AFTER every QSA consumer (position += 1).
    if (auto s = _ops->qsa_mirror_advance(cmd, _param_mirror.view(), 1u); !s.ok()) { return s; }
    if (cmd.empty()) {
        return err_internal("graph segment B recorded no commands", "cuda_graph");
    }
    auto graph = _graph_ext->create_graph(cmd.commit().command_list());
    if (graph.handle().handle == compute::CudaGraphExt::invalid_handle) {
        return Status::error(StatusCode::unsupported,
                             "CudaGraphExt refused segment B (create_graph failed)", "cuda_graph");
    }
    auto exec = _graph_ext->instantiate(graph.handle().handle);
    if (exec.handle().handle == compute::CudaGraphExt::invalid_handle) {
        return Status::error(StatusCode::unsupported,
                             "CudaGraphExt failed to instantiate segment B", "cuda_graph");
    }
    _graph_seg_b.emplace(std::move(graph));
    _graph_seg_b_exec.emplace(std::move(exec));
    _graph_seg_b_greedy = greedy;
    _graph_seg_b_want_logits = want_logits;
    return Status::success();
}

void Qwen4Engine::_sync_mirror_to_host_pos() noexcept {
    if (!_param_mirror || !_ops->dsl_only()) { return; }
    const uint32_t host_pos = _state->pos();
    if (_mirror_host_valid && _mirror_host_pos == host_pos) { return; }
    luisa::vector<uint32_t> words(16u, 0u);
    words[0] = host_pos;
    _stream << _param_mirror.copy_from(luisa::span<const uint32_t>{words.data(), words.size()});
    _mirror_host_pos = host_pos;
    _mirror_host_valid = true;
}

[[nodiscard]] Status Qwen4Engine::_forward_decode_graph(uint32_t token_id,
                                                        const Qwen4ForwardOptions &fwd_opts,
                                                        luisa::vector<float> *host_logits_out) noexcept {
    // NOTE: the caller has already validated T == 1 / pos0 and the benchmark
    // phase is started here (this is the complete forward). The RAII closer
    // guarantees every early error return closes the open phase.
    const auto &g = _geometry;
    const uint32_t pos0 = _state->pos();
    if (pos0 == 0u || pos0 + 1u > _max_context) {
        return err_invalid("graph decode requires pos0 in [1, max_context - 1]", "tokens");
    }
    QWEN4_BENCH_PHASE_BEGIN(_bench, fwd_opts.bench_phase, fwd_opts.bench_step_idx, 1u);
    Qwen4BenchPhaseCloser bench_phase_closer{_bench};
    QWEN4_BENCH_HOST_SCOPE(_bench, "graph_replay", kQwen4BenchGlobalLayer);
    const bool greedy = fwd_opts.greedy_argmax;
    const bool want_logits = host_logits_out != nullptr;
    // Row-state contract: clear the previous forward's logits / greedy result
    // rows at entry, exactly like the direct path's LM-head step, so a failed
    // or mode-switched graph forward never exposes stale rows.
    _last_logits_rows = 0u;
    _last_greedy_rows = 0u;
    _last_greedy_results.clear();
    // Truthful metadata until this forward actually replays both segments.
    _graph_reason = "direct";
    _last_graph_segments = 0u;
    // Eligibility is decided by the caller (forward_tokens); this routine is
    // only entered for a graph-eligible T == 1 decode step.
    // Sparse KV growth BEFORE replay (virtual region bases stay stable).
    if (auto s = _state->qsa().ensure_capacity(_stream, pos0 + 1u); !s.ok()) { return s; }
    // Graph (re)capture: first decode after reset/setup, or buffer epoch changed.
    if (!_graph_seg_a_exec.has_value() || !_graph_seg_b_exec.has_value() ||
        _graph_captured_epoch != _graph_buffer_epoch || _graph_seg_b_greedy != greedy ||
        _graph_seg_b_want_logits != want_logits) {
        teardown_graphs();
        // Position mirror holds the host contract's pos0 before capture.
        _mirror_host_valid = false;
        _sync_mirror_to_host_pos();
        // RAII: capture mode is always cleared on return, including failures.
        struct CaptureModeScope {
            bool &flag;
            explicit CaptureModeScope(bool &f) noexcept : flag{f} { flag = true; }
            ~CaptureModeScope() noexcept { flag = false; }
            CaptureModeScope(const CaptureModeScope &) = delete;
            CaptureModeScope &operator=(const CaptureModeScope &) = delete;
        } capture_scope{_graph_capture_mode};
        if (auto cap = _capture_segment_a(); !cap.ok()) {
            teardown_graphs();
            return cap;
        }
        if (auto cap = _capture_segment_b(greedy, want_logits); !cap.ok()) {
            teardown_graphs();
            return cap;
        }
        _graph_captured_epoch = _graph_buffer_epoch;
    }
    // Host-fiber PLE lookup: begin BEFORE launching segment A so the gather
    // overlaps the Layer-0 GPU work; finish the fiber and upload the
    // embedding BETWEEN the two graph launches (the host PLE boundary).
    Qwen4PleTokenHistory next_history;
    if (auto s = _ngram->begin_lookup(luisa::span<const uint32_t>{&token_id, 1u},
                                      _state->ple_token_history(), next_history);
        !s.ok()) {
        return s;
    }
    // Ensure host and device position agree (they should after warmup/reset).
    if (!_mirror_host_valid || _mirror_host_pos != pos0) {
        _mirror_host_valid = false;
        _sync_mirror_to_host_pos();
    }
    luisa::vector_resize(_token_ids_host, 1u);
    _token_ids_host[0] = token_id;
    // Token upload + graph A launch, on the host stream.
    _stream << _token_ids_dev.subview(0, 1u).copy_from(
        luisa::span<const uint32_t>{_token_ids_host.data(), 1u});
    _graph_ext->launch(_graph_seg_a_exec->handle().handle, _stream.handle());
    // Host PLE boundary (outside the graphs): wait the fiber, upload the
    // embedding row, update the predecessor history on the host.
    {
        Qwen4PleNgramProvider::LookupStats ple_stats;
        compute::CommandList ple_cmd{};
        if (auto s = _ngram->finish_and_materialize(
                _stream, ple_cmd, _ple_embed_buf.subview(0, static_cast<size_t>(g.ple_embed_dim())),
                &ple_stats);
            !s.ok()) {
            _stream.synchronize();
            return s;
        }
        if (!ple_cmd.empty()) { _stream << ple_cmd.commit(); }
        _state->set_ple_token_history(next_history);
        QWEN4_BENCH_FIBER_SAMPLE(_bench, "ple_lookup", 1u, ple_stats.rows_fetched,
                                 ple_stats.workers_used, ple_stats.hash_ms, ple_stats.fiber_wall_ms,
                                 ple_stats.wait_stall_ms, ple_stats.upload_ms, ple_stats.h2d_bytes,
                                 ple_stats.cache_hits, ple_stats.dedup_saved_rows);
    }
    // Graph B (PLE downstream + layers >= ple_layer + final head + mirror).
    _graph_ext->launch(_graph_seg_b_exec->handle().handle, _stream.handle());
    // Host contract: advance position once outside replay. On failure the
    // mirror no longer matches the host position, so force a re-upload next time.
    if (auto s = _state->advance(1u); !s.ok()) {
        _mirror_host_valid = false;
        _stream.synchronize();
        return s;
    }
    _mirror_host_pos = _state->pos();
    _mirror_host_valid = true;
    // Result download: 8 bytes for greedy, full [1, vocab] for full logits.
    _host_greedy_ids.resize(1u);
    _host_greedy_nans.resize(1u);
    if (greedy) {
        _stream << _greedy_id_dev.view(0, 1u)
                       .copy_to(luisa::span<uint32_t>{_host_greedy_ids.data(), 1u})
                << _greedy_nan_dev.view(0, 1u)
                       .copy_to(luisa::span<uint32_t>{_host_greedy_nans.data(), 1u});
    }
    if (want_logits) {
        _last_logits_rows = 1u;
        luisa::vector_resize(*host_logits_out, static_cast<size_t>(g.vocab_size));
        _stream << _logits_dev.view(0, static_cast<size_t>(g.vocab_size))
                       .copy_to(luisa::span<float>{host_logits_out->data(),
                                                   static_cast<size_t>(g.vocab_size)});
    }
    // Single synchronize per forward (after both optional downloads).
    _stream << compute::synchronize();
    if (greedy) {
        _last_greedy_rows = 1u;
        luisa::vector_resize(_last_greedy_results, 1u);
        _last_greedy_results[0].token_id = _host_greedy_ids[0];
        _last_greedy_results[0].nan_flag = _host_greedy_nans[0];
    }
    _graph_active = true;
    _graph_reason = "graph_replay";
    _last_graph_segments = 2u;
    ++_graph_replays;
    QWEN4_BENCH_PHASE_END(_bench);
    QWEN4_BENCH_MEM_SAMPLE(_bench, "forward", kQwen4BenchGlobalLayer, memory_snapshot());
    return Status::success();
}

// ---------------------------------------------------------------------------
// forward
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4Engine::forward_tokens(luisa::span<const uint32_t> tokens,
                                                 const Qwen4ForwardOptions &fwd_opts,
                                                 luisa::vector<float> *host_logits_out) noexcept {
    const auto &g = _geometry;
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    if (T == 0u || T > _max_prefill_chunk) {
        return err_invalid("forward token count outside [1, max_prefill_chunk]", "tokens");
    }
    if (host_logits_out != nullptr && !fwd_opts.compute_logits) {
        return err_invalid("host_logits_out requires compute_logits", "host_logits_out");
    }
    if (fwd_opts.capture_pre_final_hidden &&
        (!fwd_opts.out_pre_final_hidden ||
         fwd_opts.out_pre_final_hidden.size() < static_cast<size_t>(T) * g.stream_width())) {
        return err_invalid("capture_pre_final_hidden needs a [T, C*H] destination",
                           "out_pre_final_hidden");
    }
    const uint32_t pos0 = _state->pos();
    if (pos0 + T > _max_context) {
        return err_invalid("forward would exceed max_context", "tokens");
    }
    for (const uint32_t id : tokens) {
        if (id >= g.vocab_size) {
            return err_invalid("token id outside the vocabulary", luisa::string{std::to_string(id).c_str()});
        }
    }
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t SW = g.stream_width();
    const uint32_t ped = g.ple_embed_dim();

    // PR-8: CUDA graph replay path (T == 1 decode, R1/DSL, eligible options).
    // Prefill chunks, MTP verify, hidden capture and all-row logits remain
    // direct; single-token steps at pos0 < num_layers are not graph steps
    // (warm-up/edge fixtures) and also remain direct.
    _graph_active = false;
    if (_graph_eligible && T == 1u && pos0 >= g.num_layers && fwd_opts.compute_logits &&
        !fwd_opts.all_row_logits && !fwd_opts.capture_pre_final_hidden) {
        return _forward_decode_graph(tokens[0], fwd_opts, host_logits_out);
    }
    // Direct forward: metadata reflects that no graph segment ran. Direct
    // prefill/MTP verify/rollback do not advance the device mirror, so force
    // an explicit host-position upload before the next graph replay (including
    // the case where a snapshot restored the same numeric position).
    _last_graph_segments = 0u;
    if (_graph_eligible) {
        _graph_reason = "direct";
        _mirror_host_valid = false;
    }

    QWEN4_BENCH_PHASE_BEGIN(_bench, fwd_opts.bench_phase, fwd_opts.bench_step_idx, T);
    Qwen4BenchPhaseCloser bench_phase_closer{_bench};

    // (2) QSA KV residency for the new positions.
    if (auto s = _state->qsa().ensure_capacity(_stream, pos0 + T); !s.ok()) {
        QWEN4_BENCH_PHASE_END(_bench);
        return s;
    }
    // (3) Rule 2: kick the PLE lookup BEFORE Layer 0 GPU work so the host fiber
    // gather overlaps the Layer-0 execution.
    Qwen4PleTokenHistory next_history;
    if (auto s = _ngram->begin_lookup(tokens, _state->ple_token_history(), next_history); !s.ok()) {
        QWEN4_BENCH_PHASE_END(_bench);
        return s;
    }
    bool ple_in_flight = true;

    // luisa::vector_resize keeps the (already reserved) staging allocation and
    // skips the zero-init of resize(n).
    luisa::vector_resize(_token_ids_host, T);
    std::memcpy(_token_ids_host.data(), tokens.data(), static_cast<size_t>(T) * sizeof(uint32_t));
    compute::CommandList cmd{};
    const auto flush = [&]() {
        if (!cmd.empty()) {
            _stream << cmd.commit();
            cmd.clear();
        }
    };
    const auto fail = [&](Status s) {
        if (ple_in_flight) {
            // Drain the kicked lookup so _ngram never stays wedged with
            // _job.active == true after an early Layer-0 failure.
            compute::CommandList drain_cmd{};
            (void)_ngram->finish_and_materialize(
                _stream, drain_cmd, _ple_embed_buf.subview(0, static_cast<size_t>(T) * ped), nullptr);
            if (!drain_cmd.empty()) { _stream << drain_cmd.commit(); }
            _stream.synchronize();
            ple_in_flight = false;
        }
        // PR-7A failure contract: submit any commands recorded so far (never
        // silently clear an unsubmitted CommandList; the destructor asserts on
        // a non-empty uncommitted list) and drain ALL submitted work (expert
        // waves, host permutation uploads, router copies) before returning.
        if (!cmd.empty()) {
            _stream << cmd.commit();
            cmd.clear();
        }
        _stream.synchronize();
        QWEN4_BENCH_PHASE_END(_bench);
        return s;
    };

    // (4) token upload + embedding + 4-stream replication.
    cmd << _token_ids_dev.subview(0, T)
               .copy_from(luisa::span<const uint32_t>{_token_ids_host.data(), T});
    {
        const Qwen4PersistentTensor *embd = nullptr;
        if (auto s = _need(Qwen4TensorRole::token_embd, kQwen4GlobalLayer, embd); !s.ok()) {
            return fail(std::move(s));
        }
        Status emb_s = Status::success();
        QWEN4_BENCH_GPU_CALL(
            _bench, _stream, cmd, "embed_replicate4", kQwen4BenchGlobalLayer,
            static_cast<uint64_t>(T) * SW,
            static_cast<uint64_t>(T) * (H * 2ull + SW * sizeof(float)), emb_s,
            _ops->embed_replicate4(cmd, _token_ids_dev.subview(0, T), embd->data,
                                   _scales_or_dummy(*embd),
                                   _x_buf.view(0, static_cast<size_t>(T) * SW), T, H, C,
                                   g.vocab_size));
        if (!emb_s.ok()) { return fail(std::move(emb_s)); }
    }

    // (5) decoder loop.
    for (uint32_t l = 0u; l < g.num_layers; ++l) {
        if (l == g.ple_layer) {
            // Submit Layer 0 so the GPU executes it while the CPU waits on the
            // fiber gather (host_fiber Layer-0 overlap, Plan 02 section 3.2).
            flush();
            Qwen4PleNgramProvider::LookupStats ple_stats;
            ple_in_flight = false;
            if (auto s = _ngram->finish_and_materialize(
                    _stream, cmd, _ple_embed_buf.subview(0, static_cast<size_t>(T) * ped), &ple_stats);
                !s.ok()) {
                return fail(std::move(s));
            }
            QWEN4_BENCH_FIBER_SAMPLE(_bench, "ple_lookup", T, ple_stats.rows_fetched,
                                     ple_stats.workers_used, ple_stats.hash_ms,
                                     ple_stats.fiber_wall_ms, ple_stats.wait_stall_ms,
                                     ple_stats.upload_ms, ple_stats.h2d_bytes, ple_stats.cache_hits,
                                     ple_stats.dedup_saved_rows);
            const Qwen4PersistentTensor *k_proj = nullptr;
            const Qwen4PersistentTensor *v_proj = nullptr;
            const Qwen4PersistentTensor *k_norm = nullptr;
            const Qwen4PersistentTensor *v_norm = nullptr;
            const Qwen4PersistentTensor *conv_norm = nullptr;
            const Qwen4PersistentTensor *conv_w = nullptr;
            if (auto s = _need(Qwen4TensorRole::ple_k_proj, l, k_proj); !s.ok()) { return fail(std::move(s)); }
            if (auto s = _need(Qwen4TensorRole::ple_v_proj, l, v_proj); !s.ok()) { return fail(std::move(s)); }
            if (auto s = _need(Qwen4TensorRole::ple_k_norm, l, k_norm); !s.ok()) { return fail(std::move(s)); }
            if (auto s = _need(Qwen4TensorRole::ple_v_norm, l, v_norm); !s.ok()) { return fail(std::move(s)); }
            if (auto s = _need(Qwen4TensorRole::ple_conv_norm, l, conv_norm); !s.ok()) { return fail(std::move(s)); }
            if (auto s = _need(Qwen4TensorRole::ple_conv_weight, l, conv_w); !s.ok()) { return fail(std::move(s)); }
            {
                Status ple_s = Status::success();
                QWEN4_BENCH_GPU_CALL(
                    _bench, _stream, cmd, "ple_downstream", l,
                    bench_gemm_flops(T, SW, ped) + bench_gemm_flops(T, H, ped) +
                        static_cast<uint64_t>(T) * SW * (2ull * g.ple_conv_kernel + 8ull),
                    bench_gemm_bytes(*k_proj, T, SW, ped) + bench_gemm_bytes(*v_proj, T, H, ped) +
                        4ull * static_cast<uint64_t>(T) * SW * sizeof(float),
                    ple_s, [&]() -> Status {
                        if (auto st = _project(cmd, _ple_embed_buf.subview(0, static_cast<size_t>(T) * ped),
                                               *k_proj, _ple_k_buf.subview(0, static_cast<size_t>(T) * SW),
                                               T, SW, ped);
                            !st.ok()) {
                            return st;
                        }
                        if (auto st = _project(cmd, _ple_embed_buf.subview(0, static_cast<size_t>(T) * ped),
                                               *v_proj, _ple_v_buf.subview(0, static_cast<size_t>(T) * H),
                                               T, H, ped);
                            !st.ok()) {
                            return st;
                        }
                        if (auto st = _ops->ple_kv_norm_gate(
                                cmd, _x_buf.view(0, static_cast<size_t>(T) * SW),
                                _ple_k_buf.subview(0, static_cast<size_t>(T) * SW),
                                _ple_v_buf.subview(0, static_cast<size_t>(T) * H), k_norm->f32,
                                v_norm->f32, _ple_gv_buf.subview(0, static_cast<size_t>(T) * SW), T, C,
                                H, kQwen4NormEps, _norm_convention);
                            !st.ok()) {
                            return st;
                        }
                        if (auto st = _ops->ple_dilated_conv4_silu_add(
                                cmd, _ple_gv_buf.subview(0, static_cast<size_t>(T) * SW), conv_norm->f32,
                                conv_w->f32, _state->ple_conv_ring_view(),
                                _x_buf.view(0, static_cast<size_t>(T) * SW),
                                _state->ple_conv_ring_scratch_view(), T, C, H, g.ple_conv_kernel,
                                g.ple_conv_dilation, kQwen4NormEps, _norm_convention);
                            !st.ok()) {
                            return st;
                        }
                        cmd << _state->ple_conv_ring_view().copy_from(
                            _state->ple_conv_ring_scratch_view());
                        return Status::success();
                    }());
                if (!ple_s.ok()) { return fail(std::move(ple_s)); }
            }
        }
        {
            QWEN4_BENCH_HOST_SCOPE(_bench, "attn_hc_pre_mix", l);
            if (auto s = _hc_pre_mix(cmd, l, Qwen4TensorRole::attn_hc_norm,
                                     Qwen4TensorRole::attn_hc_down, Qwen4TensorRole::attn_hc_up,
                                     Qwen4TensorRole::attn_hc_inject, T);
                !s.ok()) {
                return fail(std::move(s));
            }
        }
        // PR-4B: the attention HC residual is injected inside the GDN out_proj /
        // QSA o_proj projection epilogue (packed_gemv_hc_inject / packed_gemm_hc_inject),
        // so there is no standalone hc_post_inject between the sequence block and
        // the MoE HC pre-mix.
        if (g.is_gdn_layer(l)) {
            QWEN4_BENCH_HOST_SCOPE(_bench, "gdn_block", l);
            if (auto s = _gdn_block(cmd, l, T, pos0); !s.ok()) { return fail(std::move(s)); }
        } else {
            QWEN4_BENCH_HOST_SCOPE(_bench, "qsa_block", l);
            if (auto s = _qsa_block(cmd, l, T, pos0); !s.ok()) { return fail(std::move(s)); }
        }
        {
            QWEN4_BENCH_HOST_SCOPE(_bench, "moe_hc_pre_mix", l);
            if (auto s = _hc_pre_mix(cmd, l, Qwen4TensorRole::moe_hc_norm,
                                     Qwen4TensorRole::moe_hc_down, Qwen4TensorRole::moe_hc_up,
                                     Qwen4TensorRole::moe_hc_inject, T);
                !s.ok()) {
                return fail(std::move(s));
            }
        }
        {
            QWEN4_BENCH_HOST_SCOPE(_bench, "moe_block", l);
            // PR-4B: _moe_block's final reduce injects the MoE HC residual
            // into _x_buf inside moe_reduce_inject_fused, so the standalone
            // hc_post_inject that used to follow it is folded away.
            if (auto s = _moe_block(cmd, l, T, fwd_opts.bench_step_idx); !s.ok()) {
                return fail(std::move(s));
            }
        }
    }

    // (6) commit the sequence state.
    if (auto s = _state->advance(T); !s.ok()) { return fail(std::move(s)); }
    _state->set_ple_token_history(next_history);

    // (7) optional MTP pre-final-mixer hidden capture.
    if (fwd_opts.capture_pre_final_hidden) {
        cmd << fwd_opts.out_pre_final_hidden.subview(0, static_cast<size_t>(T) * SW)
                   .copy_from(_x_buf.view(0, static_cast<size_t>(T) * SW));
    }

    // (8) optional final HC mixer + untied LM head.
    _last_logits_rows = 0u;
    _last_greedy_rows = 0u;
    _last_greedy_results.clear();
    if (fwd_opts.greedy_argmax && fwd_opts.compute_logits) {
        // PR-3B greedy path: the LM head is produced through the split-vocab
        // fused LM-head/argmax pair (or the checked-argmax fallback when the
        // row count exceeds the packed_gemv envelope). host_logits_out, when
        // requested, still receives full logits; otherwise only the 8-byte
        // (token_id, nan_flag) result is downloaded.
        const uint32_t m_logits = fwd_opts.all_row_logits ? T : 1u;
        const bool want_logits = host_logits_out != nullptr;
        QWEN4_BENCH_HOST_SCOPE(_bench, "final_hc_lm_head", kQwen4BenchGlobalLayer);
        const Qwen4PersistentTensor *lm_head = nullptr;
        if (auto s = _need(Qwen4TensorRole::lm_head, kQwen4GlobalLayer, lm_head); !s.ok()) {
            return fail(std::move(s));
        }
        // PR-5A: fused final HC mixer (covers the F7 final-mixer launch
        // reduction; greedy and non-greedy branches share it).
        if (auto s = _final_hc_mixer(cmd, T); !s.ok()) { return fail(std::move(s)); }
        // Grow the persistent device logits buffer only when full logits are
        // actually requested (or as the fallback path for m_logits > 8).
        if (want_logits && m_logits > _logits_dev_rows) {
            // Graph-referenced buffer: a reallocation invalidates captured graphs.
            _logits_dev = _device.create_buffer<float>(static_cast<size_t>(m_logits) *
                                                       g.vocab_size);
            if (!_logits_dev) {
                return fail(Status::error(StatusCode::out_of_memory,
                                          "failed to grow the device logits buffer",
                                          "logits"));
            }
            _logits_dev_rows = m_logits;
            ++_graph_buffer_epoch;
        }
        if (_greedy_id_dev.size() < m_logits) {
            // Graph-referenced buffers: a reallocation invalidates captured graphs.
            _greedy_id_dev = _device.create_buffer<uint32_t>(static_cast<size_t>(m_logits));
            _greedy_nan_dev = _device.create_buffer<uint32_t>(static_cast<size_t>(m_logits));
            if (!_greedy_id_dev || !_greedy_nan_dev) {
                return fail(Status::error(StatusCode::out_of_memory,
                                          "failed to allocate the greedy result buffers",
                                          "greedy"));
            }
            ++_graph_buffer_epoch;
        }
        const auto head_in =
            fwd_opts.all_row_logits
                ? _final_h_buf.subview(0, static_cast<size_t>(T) * H)
                : _final_h_buf.subview(static_cast<size_t>(T - 1u) * H, H);
        constexpr uint32_t kTileN = 64u;
        const uint32_t tiles =
            static_cast<uint32_t>((static_cast<uint64_t>(g.vocab_size) + kTileN - 1u) / kTileN);
        const uint64_t cand_needed = static_cast<uint64_t>(m_logits) * tiles;
        bool fused_ok = m_logits <= 8u && g.vocab_size > 0u && cand_needed != 0u &&
                        cand_needed <= 0xFFFFFFFFull;
        if (fused_ok && (cand_needed > static_cast<uint64_t>(_greedy_cand_rows) * _greedy_cand_tiles ||
                         !_greedy_cand_v || !_greedy_cand_i || !_greedy_cand_n)) {
            _greedy_cand_rows = m_logits;
            _greedy_cand_tiles = tiles;
            _greedy_cand_v = _device.create_buffer<float>(static_cast<size_t>(cand_needed));
            _greedy_cand_i = _device.create_buffer<uint32_t>(static_cast<size_t>(cand_needed));
            _greedy_cand_n = _device.create_buffer<uint32_t>(static_cast<size_t>(cand_needed));
            if (!_greedy_cand_v || !_greedy_cand_i || !_greedy_cand_n) {
                return fail(Status::error(StatusCode::out_of_memory,
                                          "failed to allocate the argmax candidate buffers",
                                          "greedy"));
            }
            // Graph-referenced buffers: a reallocation invalidates captured graphs.
            ++_graph_buffer_epoch;
        }
        {
            Status lm_s = Status::success();
            if (fused_ok) {
                const auto logits_target =
                    want_logits
                        ? _logits_dev.view(0, static_cast<size_t>(m_logits) * g.vocab_size)
                        : compute::BufferView<float>{};
                QWEN4_BENCH_GPU_CALL(
                    _bench, _stream, cmd, "lm_head_greedy", kQwen4BenchGlobalLayer,
                    bench_gemm_flops(m_logits, g.vocab_size, H),
                    bench_gemm_bytes(*lm_head, m_logits, g.vocab_size, H), lm_s,
                    _ops->lm_head_argmax_fused(
                        cmd, head_in, lm_head->data, _scales_or_dummy(*lm_head), logits_target,
                        _greedy_cand_v.view(0, static_cast<size_t>(cand_needed)),
                        _greedy_cand_i.view(0, static_cast<size_t>(cand_needed)),
                        _greedy_cand_n.view(0, static_cast<size_t>(cand_needed)),
                        _greedy_id_dev.view(0, m_logits), _greedy_nan_dev.view(0, m_logits),
                        m_logits, g.vocab_size, H, kTileN, want_logits));
            } else {
                // Geometry fallback (m_logits > 8): full LM head through the
                // general projection, then the checked argmax operator.
                if (m_logits > _logits_dev_rows) {
                    // Graph-referenced buffer: a reallocation invalidates captured graphs.
                    _logits_dev = _device.create_buffer<float>(static_cast<size_t>(m_logits) *
                                                               g.vocab_size);
                    if (!_logits_dev) {
                        return fail(Status::error(StatusCode::out_of_memory,
                                                  "failed to grow the device logits buffer",
                                                  "logits"));
                    }
                    _logits_dev_rows = m_logits;
                    ++_graph_buffer_epoch;
                }
                const auto logits_target =
                    _logits_dev.view(0, static_cast<size_t>(m_logits) * g.vocab_size);
                QWEN4_BENCH_GPU_CALL(
                    _bench, _stream, cmd, "lm_head_greedy_fallback", kQwen4BenchGlobalLayer,
                    bench_gemm_flops(m_logits, g.vocab_size, H),
                    bench_gemm_bytes(*lm_head, m_logits, g.vocab_size, H), lm_s,
                    [&]() -> Status {
                        if (auto st = _project(cmd, head_in, *lm_head, logits_target, m_logits,
                                               g.vocab_size, H);
                            !st.ok()) {
                            return st;
                        }
                        return _ops->argmax_checked_f32(cmd, logits_target,
                                                        _greedy_id_dev.view(0, m_logits),
                                                        _greedy_nan_dev.view(0, m_logits),
                                                        m_logits, g.vocab_size);
                    }());
            }
            if (!lm_s.ok()) { return fail(std::move(lm_s)); }
        }
        if (want_logits) {
            _last_logits_rows = m_logits;
            luisa::vector_resize(*host_logits_out,
                                 static_cast<size_t>(m_logits) * g.vocab_size);
            cmd << _logits_dev.view(0, static_cast<size_t>(m_logits) * g.vocab_size)
                       .copy_to(luisa::span<float>{host_logits_out->data(),
                                                   static_cast<size_t>(m_logits) * g.vocab_size});
        }
        // Only the (token_id, nan_flag) pair is downloaded for the greedy
        // result (8 bytes per row); never the full vocabulary.
        luisa::vector_resize(_host_greedy_ids, static_cast<size_t>(m_logits));
        luisa::vector_resize(_host_greedy_nans, static_cast<size_t>(m_logits));
        cmd << _greedy_id_dev.view(0, m_logits)
                   .copy_to(luisa::span<uint32_t>{_host_greedy_ids.data(),
                                                  static_cast<size_t>(m_logits)})
            << _greedy_nan_dev.view(0, m_logits)
                   .copy_to(luisa::span<uint32_t>{_host_greedy_nans.data(),
                                                  static_cast<size_t>(m_logits)});
    } else if (fwd_opts.compute_logits) {
        QWEN4_BENCH_HOST_SCOPE(_bench, "final_hc_lm_head", kQwen4BenchGlobalLayer);
        const Qwen4PersistentTensor *lm_head = nullptr;
        if (auto s = _need(Qwen4TensorRole::lm_head, kQwen4GlobalLayer, lm_head); !s.ok()) {
            return fail(std::move(s));
        }
        // PR-5A: shared fused final HC mixer (greedy and non-greedy).
        if (auto s = _final_hc_mixer(cmd, T); !s.ok()) { return fail(std::move(s)); }
        const uint32_t m_logits = fwd_opts.all_row_logits ? T : 1u;
        // The LM head output is allocated for ONE row up front; grow it only
        // when this call really needs more rows (all_row_logits / MTP verify).
        if (m_logits > _logits_dev_rows) {
            // Graph-referenced buffer: a reallocation invalidates captured graphs.
            _logits_dev = _device.create_buffer<float>(static_cast<size_t>(m_logits) *
                                                       g.vocab_size);
            if (!_logits_dev) {
                return fail(Status::error(StatusCode::out_of_memory,
                                          "failed to grow the device logits buffer",
                                          "logits"));
            }
            _logits_dev_rows = m_logits;
            ++_graph_buffer_epoch;
        }
        const auto head_in =
            fwd_opts.all_row_logits
                ? _final_h_buf.subview(0, static_cast<size_t>(T) * H)
                : _final_h_buf.subview(static_cast<size_t>(T - 1u) * H, H);
        {
            Status lm_s = Status::success();
            QWEN4_BENCH_GPU_CALL(
                _bench, _stream, cmd, "lm_head", kQwen4BenchGlobalLayer,
                bench_gemm_flops(m_logits, g.vocab_size, H),
                bench_gemm_bytes(*lm_head, m_logits, g.vocab_size, H), lm_s,
                _project(cmd, head_in, *lm_head,
                         _logits_dev.view(0, static_cast<size_t>(m_logits) * g.vocab_size),
                         m_logits, g.vocab_size, H));
            if (!lm_s.ok()) { return fail(std::move(lm_s)); }
        }
        _last_logits_rows = m_logits;
        if (host_logits_out != nullptr) {
            // luisa::vector_resize: no zero-init, the D2H copy fills every element.
            luisa::vector_resize(*host_logits_out,
                                 static_cast<size_t>(m_logits) * g.vocab_size);
            cmd << _logits_dev.view(0, static_cast<size_t>(m_logits) * g.vocab_size)
                       .copy_to(luisa::span<float>{host_logits_out->data(),
                                                   static_cast<size_t>(m_logits) * g.vocab_size});
        }
    }

    // (9) submit + synchronize.
    _stream << cmd.commit() << compute::synchronize();

    // PR-3B: assemble the checked greedy results after the sync (host staging
    // was filled by the 2 x 4-byte-per-row D2H copies above). A NaN flag never
    // fabricates a token here; wrappers turn a nonzero flag into an error.
    if (fwd_opts.greedy_argmax && fwd_opts.compute_logits) {
        const uint32_t m_logits = fwd_opts.all_row_logits ? T : 1u;
        _last_greedy_rows = m_logits;
        luisa::vector_resize(_last_greedy_results, static_cast<size_t>(m_logits));
        for (uint32_t r = 0u; r < m_logits; ++r) {
            _last_greedy_results[r].token_id = _host_greedy_ids[r];
            _last_greedy_results[r].nan_flag = _host_greedy_nans[r];
        }
    }

    // (10) phase end FIRST, then the memory watermark: device.query() and
    // GetProcessMemoryInfo() must not distort the measured forward phase.
    QWEN4_BENCH_PHASE_END(_bench);
    QWEN4_BENCH_MEM_SAMPLE(_bench, "forward", kQwen4BenchGlobalLayer, memory_snapshot());
    return Status::success();
}

// ---------------------------------------------------------------------------
// prefill / decode / sample
// ---------------------------------------------------------------------------
[[nodiscard]] Status Qwen4Engine::prefill(luisa::span<const uint32_t> prompt_tokens,
                                          luisa::vector<float> *last_logits_out,
                                          compute::BufferView<float> out_last_pre_final_hidden) noexcept {
    if (prompt_tokens.empty()) {
        return err_invalid("prefill requires at least one token", "prompt_tokens");
    }
    uint64_t step = 0u;
    for (size_t offset = 0u; offset < prompt_tokens.size(); offset += _max_prefill_chunk, ++step) {
        const size_t n = std::min<size_t>(_max_prefill_chunk, prompt_tokens.size() - offset);
        const bool last = offset + n == prompt_tokens.size();
        Qwen4ForwardOptions fwd;
        fwd.compute_logits = last;
        fwd.all_row_logits = false;
        fwd.capture_pre_final_hidden = last && static_cast<bool>(out_last_pre_final_hidden);
        fwd.out_pre_final_hidden = out_last_pre_final_hidden;
        fwd.bench_phase = Qwen4BenchPhase::prefill;
        fwd.bench_step_idx = step;
        if (auto s = forward_tokens(prompt_tokens.subspan(offset, n), fwd,
                                    last ? last_logits_out : nullptr);
            !s.ok()) {
            return s;
        }
    }
    return Status::success();
}

[[nodiscard]] Status Qwen4Engine::decode(uint32_t token_id, luisa::vector<float> *logits_out,
                                         compute::BufferView<float> out_pre_final_hidden) noexcept {
    Qwen4ForwardOptions fwd;
    fwd.compute_logits = logits_out != nullptr;
    fwd.all_row_logits = false;
    fwd.capture_pre_final_hidden = static_cast<bool>(out_pre_final_hidden);
    fwd.out_pre_final_hidden = out_pre_final_hidden;
    fwd.bench_phase = Qwen4BenchPhase::decode;
    fwd.bench_step_idx = _state->pos();
    return forward_tokens(luisa::span<const uint32_t>{&token_id, 1u}, fwd, logits_out);
}

[[nodiscard]] Result<uint32_t> Qwen4Engine::sample_next_token(
    luisa::span<const float> logits, const luisa::qwen::QwenSampleOptions &opts,
    uint64_t step_index) const noexcept {
    if (logits.size() != _geometry.vocab_size) {
        return Result<uint32_t>::failure(
            StatusCode::invalid_argument,
            "sample_next_token expects exactly one [vocab] logits row", "logits");
    }
    return luisa::qwen::qwen_sample(logits, opts, step_index);
}

// PR-3B: checked greedy prefill/decode. Runs the same forward as the full-logits
// path but with greedy_argmax enabled so the LM head is produced by the
// split-vocab fused LM-head/argmax pair and the host downloads only the
// (token_id, nan_flag) pair. A nonzero nan_flag fails closed with
// invalid_argument and returns no token.
[[nodiscard]] Result<Qwen4GreedyResult> Qwen4Engine::prefill_greedy(
    luisa::span<const uint32_t> prompt_tokens) noexcept {
    using R = Result<Qwen4GreedyResult>;
    if (prompt_tokens.empty()) {
        return R::failure(err_invalid("prefill_greedy requires at least one token", "prompt_tokens"));
    }
    uint64_t step = 0u;
    for (size_t offset = 0u; offset < prompt_tokens.size(); offset += _max_prefill_chunk, ++step) {
        const size_t n = std::min<size_t>(_max_prefill_chunk, prompt_tokens.size() - offset);
        const bool last = offset + n == prompt_tokens.size();
        Qwen4ForwardOptions fwd;
        fwd.compute_logits = last;
        fwd.all_row_logits = false;
        fwd.greedy_argmax = last;
        fwd.bench_phase = Qwen4BenchPhase::prefill;
        fwd.bench_step_idx = step;
        if (auto s = forward_tokens(prompt_tokens.subspan(offset, n), fwd, nullptr); !s.ok()) {
            return R::failure(std::move(s));
        }
    }
    if (_last_greedy_rows == 0u || _last_greedy_results.empty()) {
        return R::failure(err_internal("prefill_greedy produced no greedy result", "greedy"));
    }
    const Qwen4GreedyResult r = _last_greedy_results.front();
    if (r.nan_flag != 0u) {
        return R::failure(Status::error(
            StatusCode::invalid_argument,
            "greedy argmax: NaN logit in the final-row LM head output",
            "logits"));
    }
    if (r.token_id >= _geometry.vocab_size) {
        return R::failure(err_internal("greedy argmax produced an out-of-vocabulary token", "greedy"));
    }
    return R::success(r);
}

[[nodiscard]] Result<Qwen4GreedyResult> Qwen4Engine::decode_greedy(uint32_t token_id) noexcept {
    using R = Result<Qwen4GreedyResult>;
    Qwen4ForwardOptions fwd;
    fwd.compute_logits = true;
    fwd.all_row_logits = false;
    fwd.greedy_argmax = true;
    fwd.bench_phase = Qwen4BenchPhase::decode;
    fwd.bench_step_idx = _state->pos();
    if (auto s = forward_tokens(luisa::span<const uint32_t>{&token_id, 1u}, fwd, nullptr); !s.ok()) {
        return R::failure(std::move(s));
    }
    if (_last_greedy_rows == 0u || _last_greedy_results.empty()) {
        return R::failure(err_internal("decode_greedy produced no greedy result", "greedy"));
    }
    const Qwen4GreedyResult r = _last_greedy_results.front();
    if (r.nan_flag != 0u) {
        return R::failure(Status::error(
            StatusCode::invalid_argument,
            "greedy argmax: NaN logit in the LM head output",
            "logits"));
    }
    if (r.token_id >= _geometry.vocab_size) {
        return R::failure(err_internal("greedy argmax produced an out-of-vocabulary token", "greedy"));
    }
    return R::success(r);
}

// ---------------------------------------------------------------------------
// memory snapshot (Plan 05 section 3: every field from real counters)
// ---------------------------------------------------------------------------
[[nodiscard]] Qwen4MemSnapshot Qwen4Engine::memory_snapshot() const noexcept {
    Qwen4MemSnapshot s;
    const auto stats = _weights->buffer_stats();
    s.vram_persistent_weights = stats.persistent_bytes;
    s.vram_offload_resident =
        stats.resident_bytes >= stats.persistent_bytes ? stats.resident_bytes - stats.persistent_bytes
                                                       : 0u;
    s.vram_offload_free_heaps =
        static_cast<uint64_t>(stats.free_heap_count) * stats.page_size_bytes;
    s.vram_ngram_device = _ngram->device_table_bytes();
    s.vram_qsa_kv_committed = _state->qsa_kv_committed_bytes();
    // _qsa_scores_scratch / _qsa_selected_buf are slices of _scratch_arena now,
    // so they are NOT counted again here (vram_activations owns the arena).
    s.vram_qsa_indexer = _state->qsa_indexer_bytes();
    s.vram_gdn_state = _state->gdn_state_bytes();
    s.vram_ple_state = _state->ple_state_bytes();
    const auto floats = [](const auto &buf) { return static_cast<uint64_t>(buf.size()) * 4u; };
    // Every PHYSICAL backing buffer is counted exactly once: the persistent
    // owning buffers, the (possibly grown) device logits, and the single
    // transient scratch arena that holds all phase-aliased scratch views.
    // PR-6A accounting choice: the expert directory's tracked device bytes (the
    // CUDA raw address table; the backend-owned bindless array storage is not
    // exposed for accounting) are auxiliary device state, counted in
    // vram_activations so they are included in vram_total_tracked without adding
    // a snapshot field (Qwen4MemSnapshot stays 20 uint64_t fields).
    s.vram_activations = floats(_x_buf) + floats(_block_in_buf) + floats(_block_out_buf) +
                         floats(_hc_inj_buf) + floats(_dummy_f32) + floats(_logits_dev) +
                         floats(_greedy_cand_v) + floats(_greedy_cand_i) + floats(_greedy_cand_n) +
                         floats(_greedy_id_dev) + floats(_greedy_nan_dev) +
                         floats(_qsa_split_m) + floats(_qsa_split_l) + floats(_qsa_split_acc) +
                         (_directory ? _directory->tracked_device_bytes() : 0u) +
                         floats(_scratch_arena);
    s.vram_mtp_state = _mtp_state_bytes;
    s.vram_total_tracked = s.vram_persistent_weights + s.vram_offload_resident +
                           s.vram_offload_free_heaps + s.vram_ngram_device +
                           s.vram_qsa_kv_committed + s.vram_qsa_indexer + s.vram_gdn_state +
                           s.vram_ple_state + s.vram_activations + s.vram_mtp_state;
    _vram_peak_tracked = std::max(_vram_peak_tracked, s.vram_total_tracked);
    s.vram_peak_tracked = _vram_peak_tracked;
    s.vram_backend_free = parse_u64_query(_device, "free_memory");
    s.vram_backend_total = parse_u64_query(_device, "total_memory");
    // PR-1B: host_offload_weights is the retained-host gauge (owned Offload
    // payload + factory pool + detached in-flight payload), never the virtual
    // pool size. The logical virtual pool size is exported separately as
    // metadata ("offload_logical_pool_mib").
    s.host_offload_weights = _offload_enabled ? stats.host_retained_offload_bytes : 0u;
    s.host_ngram_table = _ngram->host_table_bytes();
    s.host_pinned_staging = _ngram->pinned_staging_bytes();
    // PR-7A: host_workspace reports the ACTIVE host staging traffic. In R1
    // the routing-staging vectors are never allocated (capacity 0), so only
    // the token-id staging is counted; R2 includes the full routing staging.
    s.host_workspace = (_host_router_indices.capacity() + _host_wave_token_perm.capacity() +
                        _host_wave_slot_ids.capacity() + _token_ids_host.capacity() +
                        _host_expert_counts.capacity() + _host_expert_begin.capacity() +
                        _host_expert_cursor.capacity() + _host_unique_experts.capacity() +
                        _host_expert_offset.capacity() + _host_sorted_tokens.capacity() +
                        _host_sorted_slots.capacity() + _host_wave_ids.capacity()) *
                       sizeof(uint32_t);
    (void)qwen4_query_process_memory(s.host_process_rss, s.host_peak_rss);
    return s;
}

// ===========================================================================
// FP64 CPU reference oracle
// ===========================================================================
namespace {

[[nodiscard]] bool ref_role_is_f32_kind(Qwen4TensorRole role, uint64_t cols) noexcept {
    return cols == 1u || role == Qwen4TensorRole::gdn_conv1d_weight ||
           role == Qwen4TensorRole::ple_conv_weight;
}

}// namespace

[[nodiscard]] Result<Qwen4MockRefSession::Ptr> Qwen4MockRefSession::create(
    const Qwen4MockCheckpoint &mock, Qwen4WeightFormat weight_format, uint32_t w4_group,
    uint32_t max_context) noexcept {
    using R = Result<Ptr>;
    if (auto s = mock.geometry.validate(); !s.ok()) { return R::failure(std::move(s)); }
    if (max_context == 0u || max_context > mock.geometry.max_context_native) {
        return R::failure(err_invalid("max_context outside (0, max_context_native]", "max_context"));
    }
    Ptr session{new (luisa::allocate_with_allocator<Qwen4MockRefSession>()) Qwen4MockRefSession{}};
    session->_mock = &mock;
    session->_format = weight_format;
    session->_w4_group = w4_group;
    session->_max_context = max_context;
    const auto &g = mock.geometry;
    // Dequantize every persistent tensor to the target format (1-D / conv stay
    // raw FP32, exactly like the engine's dense-F32 storage).
    session->_persistent.reserve(mock.persistent.size());
    for (const auto &t : mock.persistent) {
        RefTensor rt;
        rt.rows = t.rows;
        rt.cols = t.cols;
        if (ref_role_is_f32_kind(t.role, t.cols)) {
            rt.values = t.values;
        } else {
            const uint64_t elements = t.rows * t.cols;
            const uint64_t words =
                weight_format == Qwen4WeightFormat::bf16     ? (elements + 1u) / 2u
                : weight_format == Qwen4WeightFormat::fp8_e4m3 ? (elements + 3u) / 4u
                : weight_format == Qwen4WeightFormat::q8_0     ? elements / 4u
                                                               : elements / 8u;
            const uint64_t scales =
                weight_format == Qwen4WeightFormat::bf16     ? 0u
                : weight_format == Qwen4WeightFormat::fp8_e4m3 ? t.rows * ((t.cols + 63u) / 64u)
                : weight_format == Qwen4WeightFormat::q8_0     ? t.rows * (t.cols / 32u)
                                                               : t.rows * (t.cols / w4_group);
            luisa::vector<uint32_t> packed_words(static_cast<size_t>(words), 0u);
            luisa::vector<float> packed_scales(static_cast<size_t>(scales), 0.0f);
            if (auto s = qwen4_pack_matrix_f32(t.values, t.cols, t.rows, weight_format, w4_group,
                                               packed_words, packed_scales);
                !s.ok()) {
                return R::failure(std::move(s));
            }
            rt.values.clear();
            luisa::vector_resize(rt.values, static_cast<size_t>(elements));
            if (auto s = qwen4_dequant_matrix_f32(packed_words, packed_scales, t.cols, t.rows,
                                                  weight_format, w4_group, rt.values);
                !s.ok()) {
                return R::failure(std::move(s));
            }
        }
        session->_persistent.emplace_back(std::move(rt));
    }
    // Dequantize the routed experts.
    session->_experts.resize(static_cast<size_t>(g.num_layers) * g.moe_num_experts);
    for (const auto &x : mock.experts) {
        if (x.is_mtp) { continue; } // the trunk oracle never runs MTP
        const auto dequant = [&](luisa::span<const float> values, uint64_t k, uint64_t n,
                                 luisa::vector<float> &out) -> Status {
            const uint64_t elements = k * n;
            const uint64_t words =
                weight_format == Qwen4WeightFormat::bf16     ? (elements + 1u) / 2u
                : weight_format == Qwen4WeightFormat::fp8_e4m3 ? (elements + 3u) / 4u
                : weight_format == Qwen4WeightFormat::q8_0     ? elements / 4u
                                                               : elements / 8u;
            const uint64_t scales =
                weight_format == Qwen4WeightFormat::bf16     ? 0u
                : weight_format == Qwen4WeightFormat::fp8_e4m3 ? n * ((k + 63u) / 64u)
                : weight_format == Qwen4WeightFormat::q8_0     ? n * (k / 32u)
                                                               : n * (k / w4_group);
            luisa::vector<uint32_t> pw(static_cast<size_t>(words), 0u);
            luisa::vector<float> ps(static_cast<size_t>(scales), 0.0f);
            if (auto s = qwen4_pack_matrix_f32(values, k, n, weight_format, w4_group, pw, ps);
                !s.ok()) {
                return s;
            }
            out.clear();
            luisa::vector_resize(out, static_cast<size_t>(elements));
            return qwen4_dequant_matrix_f32(pw, ps, k, n, weight_format, w4_group, out);
        };
        auto &re = session->_experts[static_cast<size_t>(x.layer) * g.moe_num_experts + x.expert_id];
        if (auto s = dequant(x.gate, g.hidden_size, g.moe_intermediate_size, re.gate); !s.ok()) {
            return R::failure(std::move(s));
        }
        if (auto s = dequant(x.up, g.hidden_size, g.moe_intermediate_size, re.up); !s.ok()) {
            return R::failure(std::move(s));
        }
        if (auto s = dequant(x.down, g.moe_intermediate_size, g.hidden_size, re.down); !s.ok()) {
            return R::failure(std::move(s));
        }
    }
    if (auto s = session->reset(); !s.ok()) { return R::failure(std::move(s)); }
    return R::success(std::move(session));
}

[[nodiscard]] Status Qwen4MockRefSession::reset() noexcept {
    const auto &g = _mock->geometry;
    _pos = 0u;
    _ple_history = qwen4_ple_initial_history(_mock->hash_params);
    _gdn_recurrent.assign(static_cast<size_t>(g.num_gdn_layers()) * g.gdn_v_heads *
                              g.gdn_head_dim * g.gdn_head_dim,
                          0.0f);
    _gdn_conv_ring.assign(static_cast<size_t>(g.num_gdn_layers()) * (g.gdn_conv_kernel - 1u) *
                              g.gdn_qkv_dim(),
                          0.0f);
    _qsa_k.assign(static_cast<size_t>(g.num_qsa_layers()) * _max_context * g.qsa_kv_dim(), 0.0f);
    _qsa_v.assign(static_cast<size_t>(g.num_qsa_layers()) * _max_context * g.qsa_kv_dim(), 0.0f);
    const uint32_t max_blocks = std::max(1u, _max_context / g.qsa_block_size);
    _qsa_compressed_k.assign(static_cast<size_t>(g.num_qsa_layers()) * max_blocks *
                                 g.qsa_idx_head_dim,
                             0.0f);
    _qsa_raw_tail.assign(static_cast<size_t>(g.num_qsa_layers()) * (g.qsa_block_size - 1u) *
                             g.qsa_idx_head_dim,
                         0.0f);
    _ple_ring.assign(static_cast<size_t>(g.ple_conv_kernel - 1u) * g.ple_conv_dilation *
                         g.stream_width(),
                     0.0f);
    return Status::success();
}

[[nodiscard]] const Qwen4MockRefSession::RefTensor *
Qwen4MockRefSession::_find(Qwen4TensorRole role, uint32_t layer) const noexcept {
    for (size_t i = 0u; i < _mock->persistent.size(); ++i) {
        if (_mock->persistent[i].role == role && _mock->persistent[i].layer == layer) {
            return &_persistent[i];
        }
    }
    return nullptr;
}

[[nodiscard]] const luisa::vector<float> *Qwen4MockRefSession::_expert(uint32_t layer,
                                                                       uint32_t expert_id,
                                                                       uint32_t part) const noexcept {
    const auto &g = _mock->geometry;
    if (layer >= g.num_layers || expert_id >= g.moe_num_experts) { return nullptr; }
    const auto &re = _experts[static_cast<size_t>(layer) * g.moe_num_experts + expert_id];
    switch (part) {
        case 0u: return &re.gate;
        case 1u: return &re.up;
        case 2u: return &re.down;
        default: return nullptr;
    }
}

[[nodiscard]] Status Qwen4MockRefSession::forward_tokens(
    luisa::span<const uint32_t> tokens, luisa::vector<float> *logits_out,
    luisa::vector<float> *pre_final_hidden_out) noexcept {
    const auto &g = _mock->geometry;
    const auto &hash = _mock->hash_params;
    const auto conv = _mock->norm_convention;
    constexpr float eps = kQwen4NormEps;
    constexpr float theta = kQwen4RopeTheta;
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    if (T == 0u) { return err_invalid("reference forward needs at least one token", "tokens"); }
    const uint32_t pos0 = _pos;
    if (pos0 + T > _max_context) {
        return err_invalid("reference forward would exceed max_context", "tokens");
    }
    for (const uint32_t id : tokens) {
        if (id >= g.vocab_size) {
            return err_invalid("token id outside the vocabulary", luisa::string{std::to_string(id).c_str()});
        }
    }
    const uint32_t H = g.hidden_size;
    const uint32_t C = g.hc_streams;
    const uint32_t SW = g.stream_width();
    const uint32_t B = g.hc_bottleneck;
    const uint32_t E = g.moe_num_experts;
    const uint32_t K = g.moe_top_k;
    const uint32_t I = g.moe_intermediate_size;
    const uint32_t Is = g.moe_shared_intermediate_size;
    const auto fail = [](Status s) { return s; };
    const auto need = [&](Qwen4TensorRole role, uint32_t layer) -> const RefTensor * {
        return _find(role, layer);
    };

    // ---- embedding -------------------------------------------------------------
    const auto *embd = need(Qwen4TensorRole::token_embd, kQwen4GlobalLayer);
    if (embd == nullptr) { return fail(err_internal("mock missing token_embd")); }
    luisa::vector<float> X;
    luisa::vector_resize(X, static_cast<size_t>(T) * SW);
    if (auto s = ref_qwen4_embed_replicate4(tokens, embd->values, H, C, X); !s.ok()) { return s; }

    // ---- PLE lookup (advances the n-gram predecessor history) -------------------
    Qwen4PleTokenHistory next_history;
    luisa::vector<float> ple;
    luisa::vector_resize(ple, static_cast<size_t>(T) * g.ple_embed_dim());
    if (auto s = ref_qwen4_ple_lookup(g, hash, _mock->ple_format, _mock->ple_table_bytes, tokens,
                                      _ple_history, next_history, ple);
        !s.ok()) {
        return s;
    }

    // Scratch shared across layers.
    luisa::vector<float> norm_x;
    luisa::vector_resize(norm_x, static_cast<size_t>(T) * SW);
    luisa::vector<float> block_in;
    luisa::vector_resize(block_in, static_cast<size_t>(T) * H);
    luisa::vector<float> block_out;
    luisa::vector_resize(block_out, static_cast<size_t>(T) * H);
    luisa::vector<float> inj;
    luisa::vector_resize(inj, static_cast<size_t>(T) * C);

    for (uint32_t l = 0u; l < g.num_layers; ++l) {
        // ---- PLE block (layer == ple_layer) --------------------------------------
        if (l == g.ple_layer) {
            const auto *k_proj = need(Qwen4TensorRole::ple_k_proj, l);
            const auto *v_proj = need(Qwen4TensorRole::ple_v_proj, l);
            const auto *k_norm = need(Qwen4TensorRole::ple_k_norm, l);
            const auto *v_norm = need(Qwen4TensorRole::ple_v_norm, l);
            const auto *conv_norm = need(Qwen4TensorRole::ple_conv_norm, l);
            const auto *conv_w = need(Qwen4TensorRole::ple_conv_weight, l);
            if (k_proj == nullptr || v_proj == nullptr || k_norm == nullptr || v_norm == nullptr ||
                conv_norm == nullptr || conv_w == nullptr) {
                return fail(err_internal("mock missing PLE tensors"));
            }
            luisa::vector<float> k_ple;
            luisa::vector_resize(k_ple, static_cast<size_t>(T) * SW);
            luisa::vector<float> v_ple;
            luisa::vector_resize(v_ple, static_cast<size_t>(T) * H);
            if (auto s = ref_qwen4_matmul(ple, T, g.ple_embed_dim(), k_proj->values, SW, k_ple);
                !s.ok()) {
                return s;
            }
            if (auto s = ref_qwen4_matmul(ple, T, g.ple_embed_dim(), v_proj->values, H, v_ple);
                !s.ok()) {
                return s;
            }
            luisa::vector<float> gv;
            luisa::vector_resize(gv, static_cast<size_t>(T) * SW);
            if (auto s = ref_qwen4_ple_kv_norm_gate(g, eps, conv, X, k_ple, v_ple, k_norm->values,
                                                    v_norm->values, gv);
                !s.ok()) {
                return s;
            }
            luisa::vector<float> ring_out;
            luisa::vector_resize(ring_out, _ple_ring.size());
            if (auto s = ref_qwen4_ple_dilated_conv4_silu_add(g, eps, conv, gv, conv_norm->values,
                                                              conv_w->values, _ple_ring, X,
                                                              ring_out);
                !s.ok()) {
                return s;
            }
            _ple_ring = std::move(ring_out);
        }
        // ---- attn HC pre-mix -------------------------------------------------------
        const auto hc_pre = [&](Qwen4TensorRole norm_role, Qwen4TensorRole down_role,
                                Qwen4TensorRole up_role, Qwen4TensorRole inject_role) -> Status {
            const auto *w_norm = need(norm_role, l);
            const auto *w_down = need(down_role, l);
            const auto *w_up = need(up_role, l);
            const auto *w_inject = need(inject_role, l);
            if (w_norm == nullptr || w_down == nullptr || w_up == nullptr || w_inject == nullptr) {
                return err_internal("mock missing HC tensors");
            }
            if (auto s = ref_qwen4_hc_branch_rmsnorm(X, w_norm->values, C, H, eps, conv, norm_x);
                !s.ok()) {
                return s;
            }
            return ref_qwen4_hc_pre_mix(norm_x, w_down->values, w_up->values, w_inject->values, C,
                                        H, B, block_in, inj);
        };
        if (auto s = hc_pre(Qwen4TensorRole::attn_hc_norm, Qwen4TensorRole::attn_hc_down,
                            Qwen4TensorRole::attn_hc_up, Qwen4TensorRole::attn_hc_inject);
            !s.ok()) {
            return s;
        }
        // ---- sequence mixing -------------------------------------------------------
        if (g.is_gdn_layer(l)) {
            const uint32_t gdn_l = g.gdn_layer_index(l);
            const uint32_t qkv_dim = g.gdn_qkv_dim();
            const uint32_t q_dim = g.gdn_q_dim();
            const uint32_t v_dim = g.gdn_v_dim();
            const uint32_t v_heads = g.gdn_v_heads;
            const auto *qkv_proj = need(Qwen4TensorRole::gdn_qkv_proj, l);
            const auto *z_proj = need(Qwen4TensorRole::gdn_z_proj, l);
            const auto *b_proj = need(Qwen4TensorRole::gdn_b_proj, l);
            const auto *a_proj = need(Qwen4TensorRole::gdn_a_proj, l);
            const auto *conv_w = need(Qwen4TensorRole::gdn_conv1d_weight, l);
            const auto *a_log = need(Qwen4TensorRole::gdn_a_log, l);
            const auto *dt_bias = need(Qwen4TensorRole::gdn_dt_bias, l);
            const auto *out_norm = need(Qwen4TensorRole::gdn_out_norm, l);
            const auto *out_proj = need(Qwen4TensorRole::gdn_out_proj, l);
            if (qkv_proj == nullptr || z_proj == nullptr || b_proj == nullptr ||
                a_proj == nullptr || conv_w == nullptr || a_log == nullptr || dt_bias == nullptr ||
                out_norm == nullptr || out_proj == nullptr) {
                return fail(err_internal("mock missing GDN tensors"));
            }
            luisa::vector<float> qkv;
            luisa::vector_resize(qkv, static_cast<size_t>(T) * qkv_dim);
            luisa::vector<float> z;
            luisa::vector_resize(z, static_cast<size_t>(T) * v_dim);
            luisa::vector<float> b;
            luisa::vector_resize(b, static_cast<size_t>(T) * v_heads);
            luisa::vector<float> a;
            luisa::vector_resize(a, static_cast<size_t>(T) * v_heads);
            if (auto s = ref_qwen4_matmul(block_in, T, H, qkv_proj->values, qkv_dim, qkv); !s.ok()) { return s; }
            if (auto s = ref_qwen4_matmul(block_in, T, H, z_proj->values, v_dim, z); !s.ok()) { return s; }
            if (auto s = ref_qwen4_matmul(block_in, T, H, b_proj->values, v_heads, b); !s.ok()) { return s; }
            if (auto s = ref_qwen4_matmul(block_in, T, H, a_proj->values, v_heads, a); !s.ok()) { return s; }
            const uint32_t ring_w = (g.gdn_conv_kernel - 1u) * qkv_dim;
            auto ring = luisa::span<float>{_gdn_conv_ring}.subspan(
                static_cast<size_t>(gdn_l) * ring_w, ring_w);
            luisa::vector<float> q;
            luisa::vector_resize(q, static_cast<size_t>(T) * q_dim);
            luisa::vector<float> k;
            luisa::vector_resize(k, static_cast<size_t>(T) * g.gdn_k_dim());
            luisa::vector<float> v;
            luisa::vector_resize(v, static_cast<size_t>(T) * v_dim);
            luisa::vector<float> ring_out;
            luisa::vector_resize(ring_out, ring_w);
            if (auto s = ref_qwen4_gdn_conv4_silu_l2norm(qkv, conv_w->values, ring, g.gdn_qk_heads,
                                                         v_heads, g.gdn_head_dim, eps, q, k, v,
                                                         ring_out);
                !s.ok()) {
                return s;
            }
            std::memcpy(ring.data(), ring_out.data(), ring_w * sizeof(float));
            luisa::vector<float> beta;
            luisa::vector_resize(beta, static_cast<size_t>(T) * v_heads);
            luisa::vector<float> g_decay;
            luisa::vector_resize(g_decay, static_cast<size_t>(T) * v_heads);
            if (auto s = ref_qwen4_gdn_gates(a, b, a_log->values, dt_bias->values, beta, g_decay);
                !s.ok()) {
                return s;
            }
            const uint32_t state_w = v_heads * g.gdn_head_dim * g.gdn_head_dim;
            auto state = luisa::span<float>{_gdn_recurrent}.subspan(
                static_cast<size_t>(gdn_l) * state_w, state_w);
            luisa::vector<float> gdn_out;
            luisa::vector_resize(gdn_out, static_cast<size_t>(T) * v_dim);
            if (T <= 8u) {
                if (auto s = ref_qwen4_gdn_recurrent(q, k, v, beta, g_decay, state, g.gdn_qk_heads,
                                                     v_heads, g.gdn_head_dim, gdn_out);
                    !s.ok()) {
                    return s;
                }
            } else {
                if (auto s = ref_qwen4_gdn_chunk64_wy_ut(q, k, v, beta, g_decay, state, g.gdn_qk_heads,
                                                         v_heads, g.gdn_head_dim, gdn_out);
                    !s.ok()) {
                    return s;
                }
            }
            luisa::vector<float> normed;
            luisa::vector_resize(normed, static_cast<size_t>(T) * v_dim);
            if (auto s = ref_qwen4_gdn_sigmoid_gated_rmsnorm(gdn_out, z, out_norm->values, v_heads,
                                                             g.gdn_head_dim, eps, normed);
                !s.ok()) {
                return s;
            }
            if (auto s = ref_qwen4_matmul(normed, T, v_dim, out_proj->values, H, block_out); !s.ok()) {
                return s;
            }
        } else {
            const uint32_t qsa_l = g.qsa_layer_index(l);
            const uint32_t q_dim = g.qsa_q_dim();
            const uint32_t kv_dim = g.qsa_kv_dim();
            const uint32_t idx_dim = g.qsa_idx_dim();
            const uint32_t idx_q_dim = g.qsa_idx_q_heads * g.qsa_idx_head_dim;
            const auto *q_gate_proj = need(Qwen4TensorRole::qsa_q_gate_proj, l);
            const auto *k_proj = need(Qwen4TensorRole::qsa_k_proj, l);
            const auto *v_proj = need(Qwen4TensorRole::qsa_v_proj, l);
            const auto *q_norm = need(Qwen4TensorRole::qsa_q_norm, l);
            const auto *k_norm = need(Qwen4TensorRole::qsa_k_norm, l);
            const auto *o_proj = need(Qwen4TensorRole::qsa_o_proj, l);
            const auto *idx_proj = need(Qwen4TensorRole::qsa_idx_proj, l);
            const auto *idx_q_norm = need(Qwen4TensorRole::qsa_idx_q_norm, l);
            const auto *idx_k_norm = need(Qwen4TensorRole::qsa_idx_k_norm, l);
            if (q_gate_proj == nullptr || k_proj == nullptr || v_proj == nullptr ||
                q_norm == nullptr || k_norm == nullptr || o_proj == nullptr ||
                idx_proj == nullptr || idx_q_norm == nullptr || idx_k_norm == nullptr) {
                return fail(err_internal("mock missing QSA tensors"));
            }
            luisa::vector<float> q_gate;
            luisa::vector_resize(q_gate, static_cast<size_t>(T) * 2u * q_dim);
            luisa::vector<float> k_raw;
            luisa::vector_resize(k_raw, static_cast<size_t>(T) * kv_dim);
            luisa::vector<float> v_in;
            luisa::vector_resize(v_in, static_cast<size_t>(T) * kv_dim);
            luisa::vector<float> idx_qk;
            luisa::vector_resize(idx_qk, static_cast<size_t>(T) * idx_dim);
            if (auto s = ref_qwen4_matmul(block_in, T, H, q_gate_proj->values, 2u * q_dim, q_gate); !s.ok()) { return s; }
            if (auto s = ref_qwen4_matmul(block_in, T, H, k_proj->values, kv_dim, k_raw); !s.ok()) { return s; }
            if (auto s = ref_qwen4_matmul(block_in, T, H, v_proj->values, kv_dim, v_in); !s.ok()) { return s; }
            if (auto s = ref_qwen4_matmul(block_in, T, H, idx_proj->values, idx_dim, idx_qk); !s.ok()) { return s; }
            luisa::vector<float> q;
            luisa::vector_resize(q, static_cast<size_t>(T) * q_dim);
            luisa::vector<float> gate;
            luisa::vector_resize(gate, static_cast<size_t>(T) * q_dim);
            luisa::vector<float> k_rot;
            luisa::vector_resize(k_rot, static_cast<size_t>(T) * kv_dim);
            luisa::vector<float> idx_q;
            luisa::vector_resize(idx_q, static_cast<size_t>(T) * idx_q_dim);
            luisa::vector<float> idx_raw_k;
            luisa::vector_resize(idx_raw_k, static_cast<size_t>(T) * g.qsa_idx_head_dim);
            if (auto s = ref_qwen4_qsa_prepare_qkv_idx(
                    q_gate, k_raw, idx_qk, q_norm->values, k_norm->values, idx_q_norm->values, pos0,
                    g.qsa_q_heads, g.qsa_kv_heads, g.qsa_head_dim, g.qsa_idx_q_heads,
                    g.qsa_idx_head_dim, g.qsa_rope_dims, theta, eps, conv, q, gate, k_rot, idx_q,
                    idx_raw_k);
                !s.ok()) {
                return s;
            }
            // Append to the FP32 main KV cache.
            auto k_cache = luisa::span<float>{_qsa_k}.subspan(
                static_cast<size_t>(qsa_l) * _max_context * kv_dim,
                static_cast<size_t>(_max_context) * kv_dim);
            auto v_cache = luisa::span<float>{_qsa_v}.subspan(
                static_cast<size_t>(qsa_l) * _max_context * kv_dim,
                static_cast<size_t>(_max_context) * kv_dim);
            std::memcpy(k_cache.data() + static_cast<size_t>(pos0) * kv_dim, k_rot.data(),
                        static_cast<size_t>(T) * kv_dim * sizeof(float));
            std::memcpy(v_cache.data() + static_cast<size_t>(pos0) * kv_dim, v_in.data(),
                        static_cast<size_t>(T) * kv_dim * sizeof(float));
            // Compressed index-key group update.
            auto raw_tail = luisa::span<float>{_qsa_raw_tail}.subspan(
                static_cast<size_t>(qsa_l) * (g.qsa_block_size - 1u) * g.qsa_idx_head_dim,
                static_cast<size_t>(g.qsa_block_size - 1u) * g.qsa_idx_head_dim);
            auto compressed = luisa::span<float>{_qsa_compressed_k}.subspan(
                static_cast<size_t>(qsa_l) * std::max(1u, _max_context / g.qsa_block_size) *
                    g.qsa_idx_head_dim,
                static_cast<size_t>(std::max(1u, _max_context / g.qsa_block_size)) *
                    g.qsa_idx_head_dim);
            uint32_t tail_len = pos0 % g.qsa_block_size;
            uint32_t group_start = pos0 - tail_len;
            if (auto s = ref_qwen4_qsa_compress_groups(idx_raw_k, raw_tail, tail_len, group_start,
                                                       idx_k_norm->values, compressed,
                                                       g.qsa_block_size, g.qsa_idx_head_dim,
                                                       g.qsa_rope_dims, theta, eps, conv);
                !s.ok()) {
                return s;
            }
            const uint32_t row_stride = g.qsa_top_k_blocks * g.qsa_block_size + g.qsa_block_size + 1u;
            const uint32_t max_selected = row_stride - 1u;
            luisa::vector<int32_t> selected;
            luisa::vector_resize(selected, static_cast<size_t>(T) * row_stride);
            if (auto s = ref_qwen4_qsa_select_topk(idx_q, compressed, pos0, g.qsa_block_size,
                                                   g.qsa_top_k_blocks, g.qsa_idx_q_heads,
                                                   g.qsa_idx_head_dim, selected, row_stride);
                !s.ok()) {
                return s;
            }
            luisa::vector<float> attn_out;
            luisa::vector_resize(attn_out, static_cast<size_t>(T) * q_dim);
            if (auto s = ref_qwen4_qsa_sparse_attn(
                    q, gate,
                    luisa::span<const float>{k_cache.data(),
                                             static_cast<size_t>(pos0 + T) * kv_dim},
                    luisa::span<const float>{v_cache.data(),
                                             static_cast<size_t>(pos0 + T) * kv_dim},
                    selected, g.qsa_q_heads, g.qsa_kv_heads, g.qsa_head_dim, max_selected, attn_out);
                !s.ok()) {
                return s;
            }
            if (auto s = ref_qwen4_matmul(attn_out, T, q_dim, o_proj->values, H, block_out); !s.ok()) {
                return s;
            }
        }
        // ---- attn HC post-inject ---------------------------------------------------
        if (auto s = ref_qwen4_hc_post_inject(X, block_out, inj, C, H, X); !s.ok()) { return s; }
        // ---- MoE HC pre-mix ---------------------------------------------------------
        if (auto s = hc_pre(Qwen4TensorRole::moe_hc_norm, Qwen4TensorRole::moe_hc_down,
                            Qwen4TensorRole::moe_hc_up, Qwen4TensorRole::moe_hc_inject);
            !s.ok()) {
            return s;
        }
        // ---- MoE block ---------------------------------------------------------------
        {
            const auto *router = need(Qwen4TensorRole::moe_router, l);
            const auto *shared_gate = need(Qwen4TensorRole::moe_shared_gate_proj, l);
            const auto *shared_up = need(Qwen4TensorRole::moe_shared_up_proj, l);
            const auto *shared_down = need(Qwen4TensorRole::moe_shared_down_proj, l);
            const auto *shared_gate_w = need(Qwen4TensorRole::moe_shared_expert_gate, l);
            if (router == nullptr || shared_gate == nullptr || shared_up == nullptr ||
                shared_down == nullptr || shared_gate_w == nullptr) {
                return fail(err_internal("mock missing MoE persistent tensors"));
            }
            luisa::vector<float> router_logits;
            luisa::vector_resize(router_logits, static_cast<size_t>(T) * E);
            if (auto s = ref_qwen4_matmul(block_in, T, H, router->values, E, router_logits); !s.ok()) {
                return s;
            }
            luisa::vector<uint32_t> indices;
            luisa::vector_resize(indices, static_cast<size_t>(T) * K);
            luisa::vector<float> weights;
            luisa::vector_resize(weights, static_cast<size_t>(T) * K);
            if (auto s = ref_qwen4_moe_router_topk(router_logits, E, K, indices, weights); !s.ok()) {
                return s;
            }
            // Shared expert.
            luisa::vector<float> sg;
            luisa::vector_resize(sg, static_cast<size_t>(T) * Is);
            luisa::vector<float> su;
            luisa::vector_resize(su, static_cast<size_t>(T) * Is);
            if (auto s = ref_qwen4_matmul(block_in, T, H, shared_gate->values, Is, sg); !s.ok()) { return s; }
            if (auto s = ref_qwen4_matmul(block_in, T, H, shared_up->values, Is, su); !s.ok()) { return s; }
            luisa::vector<float> sact;
            luisa::vector_resize(sact, static_cast<size_t>(T) * Is);
            for (size_t i = 0u; i < sact.size(); ++i) {
                const double gv = static_cast<double>(sg[i]);
                const double silu = gv / (1.0 + std::exp(-gv));
                sact[i] = static_cast<float>(silu * static_cast<double>(su[i]));
            }
            luisa::vector<float> shared_out;
            luisa::vector_resize(shared_out, static_cast<size_t>(T) * H);
            if (auto s = ref_qwen4_matmul(sact, T, Is, shared_down->values, H, shared_out); !s.ok()) {
                return s;
            }
            luisa::vector<float> shared_logit;
            luisa::vector_resize(shared_logit, static_cast<size_t>(T));
            if (auto s = ref_qwen4_matmul(block_in, T, H, shared_gate_w->values, 1u, shared_logit);
                !s.ok()) {
                return s;
            }
            // Routed experts (per-token; the CPU oracle needs no wave grouping).
            luisa::vector<float> slot_outs;
            luisa::vector_resize(slot_outs, static_cast<size_t>(T) * K * H);
            luisa::vector<float> x_row;
            luisa::vector_resize(x_row, H);
            luisa::vector<float> gate_r;
            luisa::vector_resize(gate_r, I);
            luisa::vector<float> up_r;
            luisa::vector_resize(up_r, I);
            luisa::vector<float> act_r;
            luisa::vector_resize(act_r, I);
            luisa::vector<float> y_row;
            luisa::vector_resize(y_row, H);
            for (uint32_t t = 0u; t < T; ++t) {
                std::memcpy(x_row.data(), block_in.data() + static_cast<size_t>(t) * H,
                            H * sizeof(float));
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint32_t e = indices[t * K + k];
                    const auto *w_gate = _expert(l, e, 0u);
                    const auto *w_up = _expert(l, e, 1u);
                    const auto *w_down = _expert(l, e, 2u);
                    if (w_gate == nullptr || w_up == nullptr || w_down == nullptr) {
                        return fail(err_internal("mock missing routed expert"));
                    }
                    if (auto s = ref_qwen4_matmul(x_row, 1u, H, *w_gate, I, gate_r); !s.ok()) { return s; }
                    if (auto s = ref_qwen4_matmul(x_row, 1u, H, *w_up, I, up_r); !s.ok()) { return s; }
                    for (uint32_t i = 0u; i < I; ++i) {
                        const double gv = static_cast<double>(gate_r[i]);
                        const double silu = gv / (1.0 + std::exp(-gv));
                        act_r[i] = static_cast<float>(silu * static_cast<double>(up_r[i]));
                    }
                    if (auto s = ref_qwen4_matmul(act_r, 1u, I, *w_down, H, y_row); !s.ok()) { return s; }
                    std::memcpy(slot_outs.data() + (static_cast<size_t>(t) * K + k) * H,
                                y_row.data(), H * sizeof(float));
                }
            }
            if (auto s = ref_qwen4_moe_reduce_add_shared(slot_outs, weights, shared_out,
                                                         shared_logit, block_out);
                !s.ok()) {
                return s;
            }
        }
        // ---- MoE HC post-inject ------------------------------------------------------
        if (auto s = ref_qwen4_hc_post_inject(X, block_out, inj, C, H, X); !s.ok()) { return s; }
    }

    // ---- commit state -------------------------------------------------------------
    _pos = pos0 + T;
    _ple_history = next_history;

    if (pre_final_hidden_out != nullptr) {
        pre_final_hidden_out->assign(X.begin(), X.end());
    }

    // ---- final HC mixer + untied LM head -------------------------------------------
    if (logits_out != nullptr) {
        const auto *final_norm = need(Qwen4TensorRole::final_hc_norm, kQwen4GlobalLayer);
        const auto *final_down = need(Qwen4TensorRole::final_hc_down, kQwen4GlobalLayer);
        const auto *final_up = need(Qwen4TensorRole::final_hc_up, kQwen4GlobalLayer);
        const auto *lm_head = need(Qwen4TensorRole::lm_head, kQwen4GlobalLayer);
        if (final_norm == nullptr || final_down == nullptr || final_up == nullptr ||
            lm_head == nullptr) {
            return fail(err_internal("mock missing final-mixer tensors"));
        }
        luisa::vector<float> final_h;
        luisa::vector_resize(final_h, static_cast<size_t>(T) * H);
        luisa::vector<float> empty_inject;
        if (auto s = ref_qwen4_hc_branch_rmsnorm(X, final_norm->values, C, H, eps, conv, norm_x);
            !s.ok()) {
            return s;
        }
        if (auto s = ref_qwen4_hc_pre_mix(norm_x, final_down->values, final_up->values,
                                          empty_inject, C, H, B, final_h, empty_inject);
            !s.ok()) {
            return s;
        }
        logits_out->clear();
        luisa::vector_resize(*logits_out, static_cast<size_t>(T) * g.vocab_size);
        if (auto s = ref_qwen4_matmul(final_h, T, H, lm_head->values, g.vocab_size, *logits_out);
            !s.ok()) {
            return s;
        }
    }
    return Status::success();
}

[[nodiscard]] Status ref_qwen4_mock_forward(const Qwen4MockCheckpoint &mock,
                                            Qwen4WeightFormat weight_format, uint32_t w4_group,
                                            luisa::span<const uint32_t> tokens,
                                            luisa::vector<float> &logits_out,
                                            luisa::vector<float> &pre_final_hidden_out) noexcept {
    // A little block headroom so the QSA compressed-key cache never clips the
    // final incomplete group of the single forward.
    const uint64_t want = static_cast<uint64_t>(tokens.size()) + mock.geometry.qsa_block_size;
    const uint32_t max_context = static_cast<uint32_t>(
        std::min<uint64_t>(std::max<uint64_t>(want, 1u), mock.geometry.max_context_native));
    auto session = Qwen4MockRefSession::create(mock, weight_format, w4_group, max_context);
    if (!session.ok()) { return std::move(session.status); }
    return (*session.value)->forward_tokens(tokens, &logits_out, &pre_final_hidden_out);
}

}// namespace luisa::qwen4
