#!/usr/bin/env python3
"""CUDA-event PyTorch reference benchmarks for benchmark_qwen_train.

Runs in the PyTorch interpreter, independently of the driver's Python version.
Backward-only arms construct their forward graph before timing, matching the
Luisa benchmark. The GDN recurrent reference uses vectorized chunked WY/UT
transforms with batched matmuls and triangular solves.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import traceback

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from verify_qwen_train_pytorch import Qwen35PyTorchRef

ROOT = Path(__file__).resolve().parents[1]


def timing(fn, warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return {"min_ms": ordered[0], "median_ms": statistics.median(ordered),
            "p95_ms": ordered[p95_index], "samples_ms": samples,
            "vram_mib": torch.cuda.max_memory_allocated() / 1048576.0}


def result(engine: str, precision: str, arm: str, shape: str, values: dict) -> dict:
    return {"engine": engine, "precision": precision, "arm": arm, "shape": shape,
            "status": "ok", **values}


def backward_result(engine: str, precision: str, arm: str, shape: str, forward,
                    inputs, dout, args, compile_forward: bool = False) -> dict:
    if compile_forward:
        forward = torch.compile(forward, dynamic=False)
    output = forward()
    if not isinstance(output, (tuple, list)):
        output = (output,)
    if not isinstance(dout, (tuple, list)):
        dout = (dout,)

    def backward():
        torch.autograd.grad(output, inputs, grad_outputs=dout, retain_graph=True)

    return result(engine, precision, arm, shape, timing(backward, args.warmup, args.iters))


def forward_result(engine: str, precision: str, arm: str, shape: str, forward,
                   args, compile_forward: bool = False) -> dict:
    if compile_forward:
        forward = torch.compile(forward, dynamic=False)
    forward()
    return result(engine, precision, arm, shape, timing(forward, args.warmup, args.iters))


def rand(*shape, dtype, scale=0.05, requires_grad=False):
    value = torch.randn(*shape, device="cuda", dtype=dtype) * scale
    value.requires_grad_(requires_grad)
    return value


def gemm_rows(engine, precision, dtype, args, compile_forward):
    rows = []
    for n in (2560, 9216):
        m, k = 64, 2560
        x = rand(m, k, dtype=dtype)
        dy = rand(m, n, dtype=dtype)
        weight = rand(n, k, dtype=dtype)
        shape = f"M{m}_N{n}_K{k}_{precision}"
        rows.append(forward_result(engine, precision, "gemm-dgrad", shape,
                                   lambda dy=dy, weight=weight: dy @ weight, args, compile_forward))
        rows.append(forward_result(engine, precision, "gemm-wgrad", shape,
                                   lambda dy=dy, x=x: dy.transpose(0, 1) @ x, args, compile_forward))
    return rows


def attention_rows(engine, precision, dtype, args, compile_forward):
    rows = []
    for seq in (128, 256):
        qh, kvh, hd = 16, 4, 256
        q = rand(1, qh, seq, hd, dtype=dtype, scale=0.2, requires_grad=True)
        k = rand(1, kvh, seq, hd, dtype=dtype, scale=0.2, requires_grad=True)
        v = rand(1, kvh, seq, hd, dtype=dtype, scale=0.2, requires_grad=True)
        gate = rand(1, qh, seq, hd, dtype=dtype, scale=0.2, requires_grad=True)
        dout = rand(1, qh, seq, hd, dtype=dtype, scale=0.2)

        def forward(q=q, k=k, v=v, gate=gate):
            kk = k.repeat_interleave(qh // kvh, dim=1)
            vv = v.repeat_interleave(qh // kvh, dim=1)
            attended = F.scaled_dot_product_attention(q, kk, vv, is_causal=True)
            return attended * torch.sigmoid(gate)

        rows.append(backward_result(engine, precision, "attn-gated-bwd", f"S{seq}_qh16_kvh4_hd256",
                                    forward, (q, k, v, gate), dout, args, compile_forward))
    return rows


def chunk_wy_gdn(q, k, v, beta, gate_log, chunk_size=64, docs=None):
    """Exact chunk-wise delta-rule recurrence, including inter-chunk state.

    q/k: [tokens,qk_heads,head_dim], v/beta/gate_log: [tokens,v_heads,...].
    The lower-triangular system solves all within-chunk WY errors at once.
    Optional document ids split only at sequence boundaries (never token loops).
    """
    if docs is not None and docs.numel() > 1:
        boundaries = [0, *((docs[1:] != docs[:-1]).nonzero(as_tuple=True)[0] + 1).tolist(), docs.numel()]
        if len(boundaries) > 2:
            outputs, state = [], None
            for begin, end in zip(boundaries, boundaries[1:]):
                out, state = chunk_wy_gdn(q[begin:end], k[begin:end], v[begin:end],
                                          beta[begin:end], gate_log[begin:end], chunk_size)
                outputs.append(out)
            return torch.cat(outputs, dim=0), state
    tokens, qk_heads, hd = q.shape
    v_heads = v.shape[1]
    tiled = torch.arange(v_heads, device=q.device) % qk_heads
    q, k = q[:, tiled], k[:, tiled]
    state = torch.zeros((v_heads, hd, hd), device=q.device, dtype=q.dtype)
    outputs = []
    for begin in range(0, tokens, chunk_size):
        end = min(begin + chunk_size, tokens)
        qc = q[begin:end].transpose(0, 1)
        kc = k[begin:end].transpose(0, 1)
        vc = v[begin:end].transpose(0, 1)
        bc = beta[begin:end].transpose(0, 1)
        gc = gate_log[begin:end].transpose(0, 1)
        length = end - begin
        cumulative = torch.cumsum(gc, dim=1)
        differences = cumulative[:, :, None] - cumulative[:, None, :]
        lower = torch.ones((length, length), device=q.device, dtype=torch.bool).tril()
        decay = torch.exp(torch.where(lower, differences, torch.full_like(differences, -torch.inf)))
        kk = kc @ kc.transpose(1, 2)
        initial_decay = torch.exp(cumulative)
        rhs = vc - initial_decay[:, :, None] * (kc @ state)
        system = torch.eye(length, device=q.device, dtype=q.dtype)[None] + torch.tril(
            decay * bc[:, None, :] * kk, diagonal=-1)
        # cuBLAS triangular solve has no BF16 entry point on all supported
        # Windows builds; solve in FP32 and round back for BF16 eager mode.
        errors = torch.linalg.solve_triangular(system.float(), rhs.float(), upper=False).to(q.dtype)
        qk = qc @ kc.transpose(1, 2)
        out = initial_decay[:, :, None] * (qc @ state) + (
            decay * bc[:, None, :] * qk) @ errors
        final_decay = torch.exp(cumulative[:, -1:] - cumulative)
        state = initial_decay[:, -1:, None] * state + (
            kc * bc[:, :, None] * final_decay[:, :, None]).transpose(1, 2) @ errors
        outputs.append(out.transpose(0, 1))
    return torch.cat(outputs, dim=0), state


def gdn_rows(engine, precision, dtype, args, compile_forward):
    rows = []
    vh, qkh, hd, qkv = 32, 16, 128, 8192
    for seq in (128, 256):
        shape = f"S{seq}_vh32_qkh16_hd128"
        src = rand(seq, qkv, dtype=dtype, scale=0.1, requires_grad=True)
        conv_weight = rand(qkv, 4, dtype=dtype, scale=0.1, requires_grad=True)
        dy = rand(seq, qkv, dtype=dtype, scale=0.1)

        def conv_forward(src=src, weight=conv_weight):
            value = src * weight[:, 3]
            for tap in range(3):
                shift = 3 - tap
                shifted = F.pad(src[:-shift], (0, 0, shift, 0))
                value = value + shifted * weight[:, tap]
            return F.silu(value)

        rows.append(backward_result(engine, precision, "gdn-conv1d-bwd", shape, conv_forward,
                                    (src, conv_weight), dy, args, compile_forward))
        a = rand(seq, vh, dtype=dtype, scale=1.0, requires_grad=True)
        b = rand(seq, vh, dtype=dtype, scale=1.0, requires_grad=True)
        a_log = rand(vh, dtype=dtype, scale=0.1, requires_grad=True)
        dt_bias = rand(vh, dtype=dtype, scale=0.1, requires_grad=True)
        dbeta, dg = rand(seq, vh, dtype=dtype), rand(seq, vh, dtype=dtype)

        def gates_forward(a=a, b=b, a_log=a_log, dt_bias=dt_bias):
            beta = torch.sigmoid(b)
            gate = -torch.exp(a_log) * F.softplus(a + dt_bias, threshold=20.0)
            return beta, gate

        rows.append(backward_result(engine, precision, "gdn-gates-bwd", shape, gates_forward,
                                    (a, b, a_log, dt_bias), (dbeta, dg), args, compile_forward))
        q = rand(seq, qkh, hd, dtype=dtype, scale=0.1, requires_grad=True)
        k = rand(seq, qkh, hd, dtype=dtype, scale=0.1, requires_grad=True)
        v = rand(seq, vh, hd, dtype=dtype, scale=0.1, requires_grad=True)
        dq, dk, dv = (rand(seq, qkh, hd, dtype=dtype), rand(seq, qkh, hd, dtype=dtype),
                      rand(seq, vh, hd, dtype=dtype))

        def qk_forward(q=q, k=k, v=v):
            qn = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(hd)
            kn = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + 1e-6)
            return qn, kn, v

        rows.append(backward_result(engine, precision, "gdn-qk-norm-bwd", shape, qk_forward,
                                    (q, k, v), (dq, dk, dv), args, compile_forward))
        beta = torch.full((seq, vh), 0.5, device="cuda", dtype=dtype, requires_grad=True)
        gate_log = torch.full((seq, vh), -0.05, device="cuda", dtype=dtype, requires_grad=True)
        rec_dout = rand(seq, vh, hd, dtype=dtype, scale=0.1)

        def recurrent_forward(q=q, k=k, v=v, beta=beta, gate_log=gate_log):
            return chunk_wy_gdn(q, k, v, beta, gate_log)[0]

        rows.append(backward_result(engine, precision, "gdn-recurrent-bwd", shape, recurrent_forward,
                                    (q, k, v, beta, gate_log), rec_dout, args, compile_forward))
        rec = rand(seq, vh, hd, dtype=dtype, scale=0.1, requires_grad=True)
        z = rand(seq, vh, hd, dtype=dtype, scale=0.1, requires_grad=True)
        norm_weight = rand(hd, dtype=dtype, scale=0.1, requires_grad=True)
        norm_dout = rand(seq, vh, hd, dtype=dtype, scale=0.1)

        def norm_forward(rec=rec, z=z, norm_weight=norm_weight):
            normalized = rec * torch.rsqrt(rec.square().mean(dim=-1, keepdim=True) + 1e-6) * norm_weight
            return normalized * F.silu(z)

        rows.append(backward_result(engine, precision, "gdn-gated-norm-bwd", shape, norm_forward,
                                    (rec, z, norm_weight), norm_dout, args, compile_forward))
    return rows


def rope_values(x, positions, rope_dims=64, theta=1e7):
    half = rope_dims // 2
    frequency = torch.pow(torch.tensor(theta, device=x.device, dtype=torch.float64),
                          -torch.arange(half, device=x.device, dtype=torch.float64) / half).to(torch.float32)
    angles = positions.to(torch.float32)[:, None] * frequency[None]
    cos, sin = torch.cos(angles)[:, None], torch.sin(angles)[:, None]
    first, second = x[..., :half], x[..., half:rope_dims]
    rotated = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    return torch.cat((rotated, x[..., rope_dims:]), dim=-1)


def elementwise_rows(engine, precision, dtype, args, compile_forward):
    rows = []
    m, hidden, ffn = 256, 2560, 9216
    x = rand(m, hidden, dtype=dtype, scale=0.1, requires_grad=True)
    weight = rand(hidden, dtype=dtype, scale=0.1, requires_grad=True)
    dy = rand(m, hidden, dtype=dtype, scale=0.1)

    def rms_forward(x=x, weight=weight):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6) * weight

    rows.append(backward_result(engine, precision, "rmsnorm-bwd", "M256_H2560", rms_forward,
                                (x, weight), dy, args, compile_forward))
    gate = rand(m, ffn, dtype=dtype, scale=0.2, requires_grad=True)
    up = rand(m, ffn, dtype=dtype, scale=0.2, requires_grad=True)
    swiglu_dy = rand(m, ffn, dtype=dtype, scale=0.2)
    rows.append(backward_result(engine, precision, "swiglu-bwd", "M256_F9216",
                                lambda: F.silu(gate) * up, (gate, up), swiglu_dy, args, compile_forward))
    rope_x = rand(m, 16, 160, dtype=dtype, scale=0.2, requires_grad=True)
    rope_dy = rand(m, 16, 160, dtype=dtype, scale=0.2)
    positions = torch.arange(m, device="cuda", dtype=torch.int32) % 97
    rows.append(backward_result(engine, precision, "rope-bwd", "M256_H2560_heads16_rope64",
                                lambda: rope_values(rope_x, positions), (rope_x,), rope_dy,
                                args, compile_forward))
    vocab = 16384
    table = rand(vocab, hidden, dtype=dtype, scale=0.02, requires_grad=True)
    ids = torch.randint(vocab, (m,), device="cuda")
    embed_dy = rand(m, hidden, dtype=dtype, scale=0.1)
    rows.append(backward_result(engine, precision, "embed-bwd", "M256_H2560_V16384",
                                lambda: F.embedding(ids, table), (table,), embed_dy,
                                args, compile_forward))
    return rows


def loss_rows(engine, precision, dtype, args, compile_forward):
    m, hidden, vocab = 64, 2560, 16384
    x = rand(m, hidden, dtype=dtype, requires_grad=True)
    weight = rand(vocab, hidden, dtype=dtype, scale=0.02, requires_grad=True)
    targets = torch.randint(vocab, (m,), device="cuda")

    def forward(x=x, weight=weight):
        logits = F.linear(x, weight)
        return F.cross_entropy(logits, targets, ignore_index=-100, label_smoothing=0.05)

    return [backward_result(engine, precision, "loss-ce-lm-head-bwd", f"M64_H2560_V16384_{precision}",
                            forward, (x, weight), torch.tensor(1.0, device="cuda", dtype=dtype),
                            args, compile_forward)]


def optimizer_rows(engine, precision, dtype, args, compile_forward):
    rows = []
    count = 16 * 1024 * 1024
    parameter = torch.nn.Parameter(rand(count, dtype=dtype, scale=0.1))
    grad = rand(count, dtype=dtype, scale=0.01)
    parameter.grad = grad

    def grad_norm():
        # Micro-arm semantics are reduction + statistics only. Clipping here
        # would add a full gradient scaling pass and mutate the optimizer input.
        torch.linalg.vector_norm(parameter.grad)

    rows.append(forward_result(engine, precision, "grad-norm", "16M_params_64MiB",
                               grad_norm, args, compile_forward))
    optimizer = torch.optim.AdamW([parameter], lr=1e-3, betas=(0.9, 0.999),
                                  weight_decay=0.01, fused=True)
    rows.append(forward_result(engine, precision, "adamw", "16M_params_64MiB",
                               optimizer.step, args, compile_forward))
    rows.append({"engine": engine, "precision": precision, "arm": "adamw-8bit",
                 "shape": "16M_params_64MiB", "status": "unavailable (no native 8-bit AdamW in core PyTorch)"})
    del optimizer
    sgd = torch.optim.SGD([parameter], lr=1e-3, momentum=0.9, weight_decay=0.01)
    rows.append(forward_result(engine, precision, "sgd", "16M_params_64MiB",
                               sgd.step, args, compile_forward))
    return rows


def mini_geometry():
    from verify_qwen_train_pytorch import geometry
    value = geometry()
    value.update({"hidden": 256, "layers": 2, "ffn": 512, "vocab": 1024,
                  "q_heads": 8, "kv_heads": 2, "head_dim": 32, "rope_dims": 16,
                  "gdn_qk_heads": 4, "gdn_v_heads": 8, "gdn_head_dim": 32,
                  "conv_kernel": 4, "full_attention_interval": 2, "context_length": 8192})
    value["q_proj_n"] = 2 * value["q_heads"] * value["head_dim"]
    value["kv_proj_n"] = value["kv_heads"] * value["head_dim"]
    value["o_proj_k"] = value["q_heads"] * value["head_dim"]
    qk_n = value["gdn_qk_heads"] * value["gdn_head_dim"]
    v_n = value["gdn_v_heads"] * value["gdn_head_dim"]
    value["gdn_qkv_n"] = 2 * qk_n + v_n
    value["gdn_z_n"] = value["gdn_gate_n"] = value["gdn_out_k"] = v_n
    value["gdn_gate_n"] = value["gdn_v_heads"]
    return value


def geometry_4b_slice(vocab_override=0):
    value = mini_geometry()
    value.update({"hidden": 2560, "layers": 4, "ffn": 9216,
                  "vocab": vocab_override or 62080, "q_heads": 16, "kv_heads": 4,
                  "head_dim": 256, "rope_dims": 64, "gdn_qk_heads": 16,
                  "gdn_v_heads": 32, "gdn_head_dim": 128, "conv_kernel": 4,
                  "full_attention_interval": 4, "context_length": 8192})
    value["q_proj_n"] = 2 * value["q_heads"] * value["head_dim"]
    value["kv_proj_n"] = value["kv_heads"] * value["head_dim"]
    value["o_proj_k"] = value["q_heads"] * value["head_dim"]
    qk_n = value["gdn_qk_heads"] * value["gdn_head_dim"]
    v_n = value["gdn_v_heads"] * value["gdn_head_dim"]
    value["gdn_qkv_n"] = 2 * qk_n + v_n
    value["gdn_z_n"] = value["gdn_out_k"] = v_n
    value["gdn_gate_n"] = value["gdn_v_heads"]
    return value


class ChunkedQwen35PyTorchRef(Qwen35PyTorchRef):
    """Step reference with chunked GDN and optional per-layer checkpointing."""

    gradient_checkpointing = False

    def gdn(self, layer, x, residual, docs):
        g = self.g
        p = f"model.layers.{layer}.linear_attn."
        qkh, vh, hd = int(g["gdn_qk_heads"]), int(g["gdn_v_heads"]), int(g["gdn_head_dim"])
        qk_n, v_n = qkh * hd, vh * hd
        qkv = self.linear(x, p + "in_proj_qkv.weight")
        z = self.linear(x, p + "in_proj_z.weight")
        a = self.linear(x, p + "in_proj_a.weight")
        b = self.linear(x, p + "in_proj_b.weight")
        conv_w = self.p(p + "conv1d.weight")
        kernel = int(g["conv_kernel"])
        u = torch.zeros_like(qkv)
        for tap in range(kernel):
            shift = kernel - 1 - tap
            if shift == 0:
                shifted, valid = qkv, torch.ones(qkv.shape[0], dtype=torch.float32, device=x.device)
            else:
                shifted = torch.cat((torch.zeros_like(qkv[:shift]), qkv[:-shift]), dim=0)
                valid = torch.ones(qkv.shape[0], dtype=torch.float32, device=x.device)
                valid[:shift] = 0.0
                valid[shift:] = (docs[shift:] == docs[:-shift]).to(torch.float32)
            u = u + shifted * conv_w[:, tap][None, :] * valid[:, None]
        conv = F.silu(u)
        q = conv[:, :qk_n].reshape(-1, qkh, hd)
        k = conv[:, qk_n:2 * qk_n].reshape(-1, qkh, hd)
        v = conv[:, 2 * qk_n:].reshape(-1, vh, hd)
        q = q * torch.rsqrt(q.square().sum(dim=-1, keepdim=True) + float(g["rms_eps"])) / math.sqrt(hd)
        k = k * torch.rsqrt(k.square().sum(dim=-1, keepdim=True) + float(g["rms_eps"]))
        beta = torch.sigmoid(b)
        decay_log = -torch.exp(self.p(p + "A_log"))[None, :] * F.softplus(
            a + self.p(p + "dt_bias")[None, :], beta=1.0, threshold=20.0)
        recurrent, _ = chunk_wy_gdn(q, k, v, beta, decay_log, docs=docs)
        normalized = recurrent * torch.rsqrt(recurrent.square().mean(dim=-1, keepdim=True) + float(g["rms_eps"]))
        normalized = normalized * self.p(p + "norm.weight")
        gated = normalized * F.silu(z.reshape(-1, vh, hd))
        return self.linear(gated.reshape(x.shape[0], v_n), p + "out_proj.weight") + residual

    def forward(self, input_ids, labels, positions, docs):
        g = self.g
        embedding = self.p("model.embed_tokens.weight")
        hidden = F.embedding(input_ids, embedding)
        for layer in range(int(g["layers"])):
            p = f"model.layers.{layer}."

            def run_layer(value, layer=layer, p=p):
                normed = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + float(g["rms_eps"]))
                normed = normed * self.p(p + "input_layernorm.weight")
                if (layer + 1) % int(g["full_attention_interval"]) == 0:
                    mid = self.attention(layer, normed, value, positions, docs)
                else:
                    mid = self.gdn(layer, normed, value, docs)
                ffn_in = mid * torch.rsqrt(mid.square().mean(dim=-1, keepdim=True) + float(g["rms_eps"]))
                ffn_in = ffn_in * self.p(p + "post_attention_layernorm.weight")
                gate = self.linear(ffn_in, p + "mlp.gate_proj.weight")
                up = self.linear(ffn_in, p + "mlp.up_proj.weight")
                return self.linear(F.silu(gate) * up, p + "mlp.down_proj.weight") + mid

            if self.gradient_checkpointing and self.training:
                hidden = torch.utils.checkpoint.checkpoint(run_layer, hidden, use_reentrant=False)
            else:
                hidden = run_layer(hidden)
        final = hidden * torch.rsqrt(hidden.square().mean(dim=-1, keepdim=True) + float(g["rms_eps"]))
        final = final * self.p("model.norm.weight")
        logits = self.linear(final, "model.embed_tokens.weight")
        return F.cross_entropy(logits, labels, ignore_index=-100,
                               label_smoothing=self.label_smoothing, reduction="mean")


def step_rows(engine, precision, dtype, args, compile_forward):
    is_4b = args.model_tier == "4b-slice"
    if args.optimizer == "adamw_8bit" or (is_4b and args.optimizer is None):
        return [{"engine": engine, "precision": precision, "arm": "step-bench",
                 "shape": "4b_slice" if is_4b else "mini",
                 "status": "unavailable (no native 8-bit AdamW in core PyTorch)"}]
    from verify_qwen_train_pytorch import make_initial
    geometry = geometry_4b_slice(args.vocab) if is_4b else mini_geometry()
    if not is_4b and args.vocab:
        geometry["vocab"] = args.vocab
    initial = make_initial(geometry)
    # Keep FP32 master parameters and use BF16 autocast for tensor-core GEMMs.
    model = ChunkedQwen35PyTorchRef(geometry, initial, "fp32").to(device="cuda", dtype=torch.float32)
    del initial
    model.label_smoothing = 0.05
    ckpt = args.grad_ckpt if args.grad_ckpt is not None else int(is_4b)
    model.gradient_checkpointing = bool(ckpt)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01, fused=True)
    batch, seq = args.batch_size, args.seq_len
    tokens = batch * seq
    generator = torch.Generator(device="cuda").manual_seed(0x51F15EED)
    input_ids = torch.randint(geometry["vocab"], (tokens,), device="cuda", generator=generator)
    labels = torch.randint(geometry["vocab"], (tokens,), device="cuda", generator=generator)
    labels[::29] = -100
    positions = torch.arange(seq, device="cuda", dtype=torch.int32).repeat(batch)
    docs = torch.arange(batch, device="cuda", dtype=torch.int32).repeat_interleave(seq)
    tier = "4b_slice_L4_H2560_F9216" if is_4b else "mini_L2_H256_F512"
    shape = f"S{seq}_B{batch}_{precision}_adamw_ckpt{ckpt}_{tier}_V{geometry['vocab']}"

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
            loss = model(input_ids, labels, positions, docs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()), 1.0)
        optimizer.step()

    return [forward_result(engine, precision, "step-bench", shape, step, args, compile_forward)]


BUILDERS = {"gemm-bwd": gemm_rows, "attn-bwd": attention_rows, "gdn-bwd": gdn_rows,
            "elem-bwd": elementwise_rows, "loss-ce": loss_rows, "opt": optimizer_rows,
            "step-bench": step_rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", default="all", choices=("all", *BUILDERS))
    parser.add_argument("--model-tier", choices=("mini", "4b-slice"), default="mini")
    parser.add_argument("--vocab", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--optimizer", choices=("adamw", "adamw_8bit"))
    parser.add_argument("--grad-ckpt", type=int, choices=(0, 1))
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("FATAL: CUDA is unavailable in the PyTorch interpreter", file=sys.stderr)
        return 2
    torch.manual_seed(1234)
    modes = [("pytorch_eager_fp32", "fp32", torch.float32, False, False),
             ("pytorch_eager_tf32", "fp32", torch.float32, True, False),
             ("pytorch_eager_bf16", "bf16", torch.bfloat16, False, False)]
    if importlib.util.find_spec("triton") is not None:
        modes.append(("pytorch_compile", "fp32", torch.float32, False, True))
    rows, statuses = [], []
    if not any(mode[4] for mode in modes):
        statuses.append("torch.compile: unavailable (no triton)")
        rows.append({"engine": "pytorch_compile", "precision": "fp32", "arm": "torch.compile",
                     "shape": "", "status": "unavailable (no triton)"})
    selected = list(BUILDERS) if args.arms == "all" else [args.arms]
    for engine, precision, dtype, tf32, compile_forward in modes:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        for name in selected:
            try:
                produced = BUILDERS[name](engine, precision, dtype, args, compile_forward)
                rows.extend(produced)
                for row in produced:
                    if row.get("status") == "ok":
                        print(f"{engine} {row['arm']} {row['shape']}: median={row['median_ms']:.4f} ms "
                              f"vram={row['vram_mib']:.1f} MiB", flush=True)
                    else:
                        statuses.append(f"{engine} {name}: {row['status']}")
            except Exception as error:  # one unsupported op must not hide all other results
                if args.debug:
                    traceback.print_exc()
                torch.cuda.synchronize()
                statuses.append(f"{engine} {name}: error: {error}")
                rows.append({"engine": engine, "precision": precision, "arm": name,
                             "shape": "", "status": "error", "error": str(error)})
                print(f"ERROR {engine} {name}: {error}", file=sys.stderr, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    output = {"torch_version": torch.__version__, "device_name": torch.cuda.get_device_name(0),
              "rows": rows, "statuses": statuses,
              "method": "CUDA events; backward-only graphs prebuilt; median of timed iterations; max_memory_allocated",
              "gdn_reference": "vectorized chunked WY/UT C=64, batched matmul + solve_triangular",
              "bf16_step_mode": "CUDA BF16 autocast, FP32 master parameters, fused AdamW"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"PyTorch rows: {sum(row.get('status') == 'ok' for row in rows)}; statuses={len(statuses)}; output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
