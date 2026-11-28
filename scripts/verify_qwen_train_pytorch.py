#!/usr/bin/env python3
"""L4 PyTorch parity, CUDA/VK differential parity, and checkpoint portability.

The reference is self-contained PyTorch.  It consumes and emits the exact
example_qwen_train QFIX* fixture formats; no LuisaCompute Python module or HF
model implementation is used.  Run with the repository's PyTorch environment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXE = ROOT / "build" / "windows" / "x64" / "release" / "example_qwen_train.exe"
DEFAULT_WORK = ROOT / ".kimix_cache" / "qwen_train_verification"


def geometry() -> dict[str, int | float]:
    g: dict[str, int | float] = {
        "hidden": 64, "layers": 2, "ffn": 128, "vocab": 128,
        "q_heads": 4, "kv_heads": 2, "head_dim": 16,
        "rope_dims": 8, "rope_theta": 10000000.0,
        "gdn_qk_heads": 2, "gdn_v_heads": 4, "gdn_head_dim": 16,
        "conv_kernel": 4, "full_attention_interval": 2,
        "rms_eps": 1e-6, "context_length": 1024,
    }
    g["q_proj_n"] = 2 * int(g["q_heads"]) * int(g["head_dim"])
    g["kv_proj_n"] = int(g["kv_heads"]) * int(g["head_dim"])
    g["o_proj_k"] = int(g["q_heads"]) * int(g["head_dim"])
    qk_n = int(g["gdn_qk_heads"]) * int(g["gdn_head_dim"])
    v_n = int(g["gdn_v_heads"]) * int(g["gdn_head_dim"])
    g["gdn_qkv_n"] = 2 * qk_n + v_n
    g["gdn_z_n"] = v_n
    g["gdn_gate_n"] = int(g["gdn_v_heads"])
    g["gdn_out_k"] = v_n
    return g


def inventory(g: dict[str, int | float]) -> list[tuple[str, tuple[int, ...], tuple[int, ...], bool]]:
    """(HF name, torch shape, GGUF ne dims, apply_weight_decay), in dump order."""
    H, Ff, V = int(g["hidden"]), int(g["ffn"]), int(g["vocab"])
    qh, kvh, hd = int(g["q_heads"]), int(g["kv_heads"]), int(g["head_dim"])
    qkh, vh, gh = int(g["gdn_qk_heads"]), int(g["gdn_v_heads"]), int(g["gdn_head_dim"])
    result: list[tuple[str, tuple[int, ...], tuple[int, ...], bool]] = [
        ("model.embed_tokens.weight", (V, H), (H, V), True),
        ("model.norm.weight", (H,), (H,), False),
    ]

    def matrix(name: str, n: int, k: int) -> tuple[str, tuple[int, ...], tuple[int, ...], bool]:
        return name, (n, k), (k, n), True

    for layer in range(int(g["layers"])):
        p = f"model.layers.{layer}."
        result += [
            (p + "input_layernorm.weight", (H,), (H,), False),
            (p + "post_attention_layernorm.weight", (H,), (H,), False),
            matrix(p + "mlp.gate_proj.weight", Ff, H),
            matrix(p + "mlp.up_proj.weight", Ff, H),
            matrix(p + "mlp.down_proj.weight", H, Ff),
        ]
        if (layer + 1) % int(g["full_attention_interval"]) == 0:
            result += [
                matrix(p + "self_attn.q_proj.weight", 2 * qh * hd, H),
                matrix(p + "self_attn.k_proj.weight", kvh * hd, H),
                matrix(p + "self_attn.v_proj.weight", kvh * hd, H),
                matrix(p + "self_attn.o_proj.weight", H, qh * hd),
                (p + "self_attn.q_norm.weight", (hd,), (hd,), False),
                (p + "self_attn.k_norm.weight", (hd,), (hd,), False),
            ]
        else:
            result += [
                matrix(p + "linear_attn.in_proj_qkv.weight", int(g["gdn_qkv_n"]), H),
                matrix(p + "linear_attn.in_proj_z.weight", int(g["gdn_z_n"]), H),
                matrix(p + "linear_attn.in_proj_a.weight", vh, H),
                matrix(p + "linear_attn.in_proj_b.weight", vh, H),
                matrix(p + "linear_attn.out_proj.weight", H, int(g["gdn_out_k"])),
                # Payload is channel-major [C,K], while ne metadata is [K,C].
                (p + "linear_attn.conv1d.weight", (int(g["gdn_qkv_n"]), int(g["conv_kernel"])),
                 (int(g["conv_kernel"]), int(g["gdn_qkv_n"])), False),
                (p + "linear_attn.A_log", (vh,), (vh,), False),
                (p + "linear_attn.dt_bias", (vh,), (vh,), False),
                (p + "linear_attn.norm.weight", (gh,), (gh,), False),
            ]
    return result


def lora_inventory(g: dict[str, int | float], lora: dict) -> list[tuple[str, tuple[int, ...], tuple[int, ...], bool]]:
    """PEFT-compatible A/B inventory, appended after the frozen base tensors."""
    rank = int(lora.get("rank", 16))
    target_mask = int(lora.get("target_mask", 7))
    result = []
    for name, shape, ne_dims, apply_wd in inventory(g):
        if not apply_wd or len(shape) != 2 or name == "model.embed_tokens.weight":
            continue
        if ".self_attn." in name:
            bit = 1
        elif ".linear_attn." in name and "conv1d" not in name:
            bit = 2
        elif ".mlp." in name:
            bit = 4
        else:
            continue
        if not (target_mask & bit):
            continue
        n, k = shape
        prefix = name[:-len(".weight")]
        result.append((prefix + ".lora_A.weight", (rank, k), (k, rank), True))
        result.append((prefix + ".lora_B.weight", (n, rank), (rank, n), True))
    return result


def fixture_inventory(g: dict[str, int | float], cfg: dict) -> list[tuple[str, tuple[int, ...], tuple[int, ...], bool]]:
    base = inventory(g)
    lora = cfg.get("lora")
    return base if not lora or not lora.get("enabled", False) else base + lora_inventory(g, lora)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def rope(x: torch.Tensor, positions: torch.Tensor, rope_dims: int, theta: float) -> torch.Tensor:
    if rope_dims == 0:
        return x
    half = rope_dims // 2
    # The engine uses FP32 angles and the standard NeoX (p,p+half) pairing.
    freq = torch.pow(
        torch.tensor(float(theta), dtype=torch.float64, device=x.device),
        -torch.arange(half, dtype=torch.float64, device=x.device) / float(half),
    ).to(torch.float32)
    angles = positions.to(torch.float32)[:, None] * freq[None, :]
    cos, sin = torch.cos(angles)[:, None, :], torch.sin(angles)[:, None, :]
    first, second = x[..., :half], x[..., half:rope_dims]
    rotated = torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)
    return torch.cat((rotated, x[..., rope_dims:]), dim=-1)


class Qwen35PyTorchRef(nn.Module):
    """Exact pure-PyTorch two-layer hybrid Qwen3.5 reference.

    Parameters remain FP32.  In BF16 mode each apply_weight_decay matrix is
    rounded RNE to BF16 for its GEMM and immediately widened for the FP32 GEMM;
    this is the engine's BF16-storage/FP32-activation contract, not a different
    all-BF16-activation model.  Autograd therefore produces FP32 master grads.
    """

    def __init__(self, g: dict[str, int | float], initial: dict[str, torch.Tensor], precision: str,
                 lora: dict | None = None):
        super().__init__()
        self.g = dict(g)
        self.precision = precision
        self.base_names = [item[0] for item in inventory(g)]
        self.indices = {name: i for i, name in enumerate(self.base_names)}
        self.apply_weight_decay = {item[0]: item[3] for item in inventory(g)}
        self.lora = dict(lora) if lora and lora.get("enabled", False) else None
        values = []
        for name in self.base_names:
            value = initial[name].detach().to(torch.float32).clone()
            if precision == "bf16" and self.apply_weight_decay[name]:
                # BF16 fixture upload initializes the FP32 master from the BF16
                # source, so the independent reference must start identically.
                value = value.to(torch.bfloat16).to(torch.float32)
            values.append(nn.Parameter(value, requires_grad=self.lora is None))
        self.parameters_list = nn.ParameterList(values)
        self.lora_names = []
        self.lora_indices: dict[str, int] = {}
        adapter_values = []
        if self.lora is not None:
            for index, (name, shape, _, _) in enumerate(lora_inventory(g, self.lora)):
                base_name = name[:-len(".lora_A.weight")] + ".weight" if index % 2 == 0 else None
                if index % 2 == 0:
                    self.lora_indices[base_name] = index // 2
                self.lora_names.append(name)
                self.apply_weight_decay[name] = True
                adapter_values.append(nn.Parameter(initial[name].detach().to(torch.float32).clone()))
        self.lora_parameters = nn.ParameterList(adapter_values)
        self.names = self.lora_names if self.lora is not None else self.base_names

    def p(self, name: str) -> torch.Tensor:
        return self.parameters_list[self.indices[name]]

    def named_parameters(self, prefix: str = "", recurse: bool = True):  # type: ignore[override]
        del prefix, recurse
        parameters = self.lora_parameters if self.lora is not None else self.parameters_list
        for name, parameter in zip(self.names, parameters):
            yield name, parameter

    def linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        weight = self.p(name)
        if self.precision == "bf16" and self.apply_weight_decay[name]:
            weight = weight.to(torch.bfloat16).to(torch.float32)
        result = F.linear(x, weight)
        if self.lora is not None and name in self.lora_indices:
            index = self.lora_indices[name]
            a, b = self.lora_parameters[2 * index:2 * index + 2]
            # peft semantics: y = base(x) + (alpha/r) * (x @ A.T @ B.T).
            result = result + F.linear(F.linear(x, a), b) * (
                float(self.lora["alpha"]) / float(self.lora["rank"]))
        return result

    def attention(self, layer: int, x: torch.Tensor, residual: torch.Tensor,
                  positions: torch.Tensor, docs: torch.Tensor) -> torch.Tensor:
        g = self.g
        p = f"model.layers.{layer}.self_attn."
        qh, kvh, hd = int(g["q_heads"]), int(g["kv_heads"]), int(g["head_dim"])
        q_proj = self.linear(x, p + "q_proj.weight").reshape(-1, qh, 2, hd)
        q_raw, gate = q_proj[:, :, 0, :], q_proj[:, :, 1, :]
        k_raw = self.linear(x, p + "k_proj.weight").reshape(-1, kvh, hd)
        v = self.linear(x, p + "v_proj.weight").reshape(-1, kvh, hd)
        q = rmsnorm(q_raw, self.p(p + "q_norm.weight"), float(g["rms_eps"]))
        k = rmsnorm(k_raw, self.p(p + "k_norm.weight"), float(g["rms_eps"]))
        q = rope(q, positions, int(g["rope_dims"]), float(g["rope_theta"]))
        k = rope(k, positions, int(g["rope_dims"]), float(g["rope_theta"]))
        group = qh // kvh
        k_attn = k.repeat_interleave(group, dim=1)
        v_attn = v.repeat_interleave(group, dim=1)
        scores = torch.einsum("mhd,nhd->hmn", q, k_attn) / math.sqrt(hd)
        causal = torch.ones((x.shape[0], x.shape[0]), dtype=torch.bool, device=x.device).tril()
        same_doc = docs[:, None] == docs[None, :]
        scores = scores.masked_fill(~(causal & same_doc)[None, :, :], -torch.inf)
        probabilities = torch.softmax(scores, dim=-1)
        o_raw = torch.einsum("hmn,nhd->mhd", probabilities, v_attn)
        gated = o_raw * torch.sigmoid(gate)
        return self.linear(gated.reshape(x.shape[0], qh * hd), p + "o_proj.weight") + residual

    def gdn(self, layer: int, x: torch.Tensor, residual: torch.Tensor,
            docs: torch.Tensor) -> torch.Tensor:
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
                shifted, valid = qkv, torch.ones(qkv.shape[0], dtype=torch.float32, device=qkv.device)
            else:
                shifted = torch.cat((torch.zeros_like(qkv[:shift]), qkv[:-shift]), dim=0)
                valid = torch.ones(qkv.shape[0], dtype=torch.float32, device=qkv.device)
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
        state = torch.zeros((vh, hd, hd), dtype=torch.float32, device=x.device)
        outputs = []
        tiled = torch.arange(vh, device=x.device) % qkh
        for t in range(x.shape[0]):
            if t > 0 and int(docs[t].item()) != int(docs[t - 1].item()):
                state = torch.zeros_like(state)
            state = state * torch.exp(decay_log[t])[:, None, None]
            kt, qt, vt = k[t, tiled, :], q[t, tiled, :], v[t]
            error = vt - torch.einsum("hkv,hk->hv", state, kt)
            state = state + beta[t][:, None, None] * kt[:, :, None] * error[:, None, :]
            outputs.append(torch.einsum("hkv,hk->hv", state, qt))
        recurrent = torch.stack(outputs, dim=0)
        normalized = rmsnorm(recurrent, self.p(p + "norm.weight"), float(g["rms_eps"]))
        gated = normalized * F.silu(z.reshape(-1, vh, hd))
        return self.linear(gated.reshape(x.shape[0], v_n), p + "out_proj.weight") + residual

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor,
                positions: torch.Tensor, docs: torch.Tensor) -> torch.Tensor:
        g = self.g
        emb_name = "model.embed_tokens.weight"
        embedding = self.p(emb_name)
        if self.precision == "bf16":
            embedding = embedding.to(torch.bfloat16).to(torch.float32)
        hidden = F.embedding(input_ids, embedding)
        for layer in range(int(g["layers"])):
            p = f"model.layers.{layer}."
            normed = rmsnorm(hidden, self.p(p + "input_layernorm.weight"), float(g["rms_eps"]))
            if (layer + 1) % int(g["full_attention_interval"]) == 0:
                mid = self.attention(layer, normed, hidden, positions, docs)
            else:
                mid = self.gdn(layer, normed, hidden, docs)
            ffn_in = rmsnorm(mid, self.p(p + "post_attention_layernorm.weight"), float(g["rms_eps"]))
            gate = self.linear(ffn_in, p + "mlp.gate_proj.weight")
            up = self.linear(ffn_in, p + "mlp.up_proj.weight")
            hidden = self.linear(F.silu(gate) * up, p + "mlp.down_proj.weight") + mid
        final = rmsnorm(hidden, self.p("model.norm.weight"), float(g["rms_eps"]))
        logits = self.linear(final, emb_name)
        return F.cross_entropy(logits, labels, ignore_index=-100,
                               label_smoothing=self.label_smoothing, reduction="mean")


def make_initial(g: dict[str, int | float], seed: int = 0x12345678) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    result: dict[str, torch.Tensor] = {}
    for name, shape, _, apply_wd in inventory(g):
        input_dim = shape[-1] if len(shape) == 2 else 1
        bound = max(0.025, 0.35 / math.sqrt(input_dim)) if len(shape) == 2 else 0.08
        value = (torch.rand(shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0) * bound
        is_norm = (not apply_wd and not name.endswith("A_log") and
                   not name.endswith("dt_bias") and not name.endswith("conv1d.weight"))
        if is_norm:
            value = 1.0 + 0.1 * value
        result[name] = value
    return result


def add_lora_initial(g: dict[str, int | float], initial: dict[str, torch.Tensor], lora: dict,
                     seed: int = 0x1234ABCD) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for name, shape, _, _ in lora_inventory(g, lora):
        if name.endswith(".lora_A.weight"):
            # PyTorch/peft default: Kaiming-uniform A with a=sqrt(5), hence
            # bound=1/sqrt(fan_in); B starts at exact zero.
            initial[name] = (torch.rand(shape, generator=gen, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(shape[-1])
        else:
            initial[name] = torch.zeros(shape, dtype=torch.float32)


def config(steps: int, accum_steps: int, precision: str, lora: bool = False,
           selective: bool = False) -> dict:
    result = {
        "optimizer_kind": "adamw",
        "adamw": {"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8,
                  "weight_decay": 0.01, "blockwise_8bit": False},
        "sgd": {"lr": 0.001, "momentum": 0.0, "weight_decay": 0.0, "nesterov": False},
        "scheduler": {"kind": "cosine_with_warmup", "warmup_steps": 2,
                      "total_steps": steps, "min_lr_ratio": 0.1},
        "precision": {"compute": precision, "master_weights": "fp32"},
        "max_steps": steps, "micro_batch_size": 2, "seq_len": 32,
        "accum_steps": accum_steps, "grad_clip": 1.0, "label_smoothing": 0.05,
        "ignore_index": -100, "grad_checkpointing": False, "pack_sequences": True,
        "seed": 1337, "log_interval": 0, "save_interval": 0, "flush_layers": 1,
        "checkpoint_dir": "",
    }
    if lora:
        result["lora"] = {"enabled": True, "rank": 4, "alpha": 8.0, "target_mask": 7}
        result["grad_checkpointing"] = True
        result["selective_checkpointing"] = selective
    return result


def make_batches(steps: int, accum_steps: int, vocab: int) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(0x51F15EED)
    batches = []
    for index in range(steps * accum_steps):
        # Two packed documents per row.  Every row has a distinct document id,
        # including across micro-batches, so flattening cannot create leakage.
        input_ids = rng.integers(0, vocab, size=64, dtype=np.int32)
        labels = rng.integers(0, vocab, size=64, dtype=np.int32)
        labels[:4] = -100
        labels[32:36] = -100
        positions = np.concatenate((np.arange(0, 19, dtype=np.int32),
                                    np.arange(0, 13, dtype=np.int32)) * 2)
        docs = np.empty(64, dtype=np.int32)
        base = index * 4
        docs[0:19] = base
        docs[19:32] = base + 1
        docs[32:51] = base + 2
        docs[51:64] = base + 3
        batches.append({"input_ids": input_ids, "labels": labels,
                        "position_ids": positions, "doc_ids": docs})
    return batches


def write_fixture(directory: Path, g: dict[str, int | float], initial: dict[str, torch.Tensor],
                  batches: Sequence[dict[str, np.ndarray]], cfg: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "geometry.json").write_text(json.dumps(g, indent=2) + "\n", encoding="utf-8")
    (directory / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    with (directory / "init_weights.bin").open("wb") as f:
        f.write(b"QFIXW001")
        f.write(struct.pack("<I", len(initial)))
        for name, shape, ne_dims, _ in fixture_inventory(g, cfg):
            value = initial[name]
            if name.endswith("A_log"):
                value = -torch.exp(value)  # fixture/GGUF contract is ssm_a
            raw = value.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
            encoded = name.encode("utf-8")
            f.write(struct.pack("<I", len(encoded)))
            f.write(encoded)
            f.write(struct.pack("<I", len(ne_dims)))
            for dim in ne_dims:
                f.write(struct.pack("<Q", dim))
            f.write(struct.pack("<Q", math.prod(shape)))
            f.write(raw)
    with (directory / "batches.bin").open("wb") as f:
        f.write(b"QFIXB001")
        f.write(struct.pack("<III", len(batches), 2, 32))
        for batch in batches:
            for key in ("input_ids", "labels", "position_ids", "doc_ids"):
                f.write(batch[key].astype("<i4", copy=False).tobytes())


def read_dump(path: Path) -> tuple[dict[str, torch.Tensor], bytes]:
    raw = path.read_bytes()
    if raw[:8] not in (b"QFIXW001", b"QFIXG001"):
        raise ValueError(f"{path}: bad parameter dump magic")
    offset = 8
    count, = struct.unpack_from("<I", raw, offset)
    offset += 4
    result: dict[str, torch.Tensor] = {}
    for _ in range(count):
        name_len, = struct.unpack_from("<I", raw, offset)
        offset += 4
        name = raw[offset:offset + name_len].decode("utf-8")
        offset += name_len
        elements, = struct.unpack_from("<Q", raw, offset)
        offset += 8
        array = np.frombuffer(raw, dtype="<f4", count=elements, offset=offset).copy()
        offset += elements * 4
        result[name] = torch.from_numpy(array)
    if offset != len(raw):
        raise ValueError(f"{path}: trailing bytes in dump")
    return result, raw


def write_dump(path: Path, values: dict[str, torch.Tensor], names: Sequence[str], magic: bytes) -> None:
    with path.open("wb") as f:
        f.write(magic)
        f.write(struct.pack("<I", len(names)))
        for name in names:
            value = values[name].detach().cpu().to(torch.float32).contiguous()
            encoded = name.encode("utf-8")
            f.write(struct.pack("<I", len(encoded)))
            f.write(encoded)
            f.write(struct.pack("<Q", value.numel()))
            f.write(value.numpy().astype("<f4", copy=False).tobytes())


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    av, bv = a.detach().cpu().double().reshape(-1), b.detach().cpu().double().reshape(-1)
    an, bn = torch.linalg.vector_norm(av), torch.linalg.vector_norm(bv)
    if float(an) == 0.0 and float(bn) == 0.0:
        return 1.0
    if float(an) == 0.0 or float(bn) == 0.0:
        return 0.0
    return float(torch.dot(av, bv) / (an * bn))


def max_rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    got64 = got.detach().cpu().double().reshape(-1)
    ref64 = ref.detach().cpu().double().reshape(-1)
    return float((got64 - ref64).abs().max() / max(float(ref64.abs().max()), 1e-6))


def finite(values: Iterable[torch.Tensor]) -> bool:
    return all(bool(torch.isfinite(value).all()) for value in values)


def lr_at(cfg: dict, step: int) -> float:
    base = float(cfg["adamw"]["lr"])
    s = cfg["scheduler"]
    warmup, total = int(s["warmup_steps"]), int(s["total_steps"])
    minimum = float(s["min_lr_ratio"])
    if warmup > 0 and step < warmup:
        return base * step / warmup
    if s["kind"] == "constant":
        return base
    if step >= total:
        return base * minimum
    schedule_steps = max(1, total - warmup)
    progress = (step - warmup) / schedule_steps
    if s["kind"] == "linear":
        return base * (minimum + (1.0 - minimum) * (1.0 - progress))
    return base * (minimum + 0.5 * (1.0 - minimum) * (1.0 + math.cos(math.pi * progress)))


def run_torch(g: dict[str, int | float], initial: dict[str, torch.Tensor],
              batches: Sequence[dict[str, np.ndarray]], cfg: dict, precision: str,
              device_name: str, dump_dir: Path) -> dict:
    torch.manual_seed(1234)
    torch.set_num_threads(max(1, min(16, os.cpu_count() or 1)))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = Qwen35PyTorchRef(g, initial, precision, cfg.get("lora")).to(device_name)
    model.label_smoothing = float(cfg["label_smoothing"])
    decay = [p for name, p in model.named_parameters() if model.apply_weight_decay[name]]
    no_decay = [p for name, p in model.named_parameters() if not model.apply_weight_decay[name]]
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": float(cfg["adamw"]["weight_decay"])},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=float(cfg["adamw"]["lr"]), betas=(float(cfg["adamw"]["beta1"]), float(cfg["adamw"]["beta2"])),
       eps=float(cfg["adamw"]["eps"]), foreach=False)
    metrics = []
    first_grads: dict[str, torch.Tensor] = {}
    accum_steps = int(cfg["accum_steps"])
    for step in range(int(cfg["max_steps"])):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(accum_steps):
            batch = batches[step * accum_steps + micro]
            tensors = {key: torch.from_numpy(value.copy()).to(device_name) for key, value in batch.items()}
            loss = model(tensors["input_ids"].long(), tensors["labels"].long(),
                         tensors["position_ids"], tensors["doc_ids"])
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"PyTorch non-finite loss at step {step + 1}")
            (loss / accum_steps).backward()
            losses.append(float(loss.detach().cpu()))
        if step == 0:
            first_grads = {name: p.grad.detach().cpu().clone() for name, p in model.named_parameters()}
        grad_norm = torch.nn.utils.clip_grad_norm_(list(model.parameters()), float(cfg["grad_clip"]),
                                                   error_if_nonfinite=True)
        lr = lr_at(cfg, step)  # optimizer_step uses scheduler.lr() before step_next()
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()  # AdamW's own t is one-based
        metrics.append({"step": step + 1, "loss": float(np.mean(losses)),
                        "lr": lr, "grad_norm": float(grad_norm)})
    dump_dir.mkdir(parents=True, exist_ok=True)
    write_dump(dump_dir / "grads_step1.bin", first_grads, model.names, b"QFIXG001")
    final = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    write_dump(dump_dir / "weights_final.bin", final, model.names, b"QFIXW001")
    (dump_dir / "step_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if not finite(first_grads.values()) or not finite(final.values()):
        raise RuntimeError("PyTorch generated NaN/Inf parameters or gradients")
    return {"metrics": metrics, "grads": first_grads, "weights": final}


def run_engine(exe: Path, backend: str, fixture: Path, dump: Path,
               checkpoint: Path | None = None, resume: Path | None = None,
               stop_after: int | None = None, timeout: int = 2400,
               lora: dict | None = None, selective: bool = False) -> None:
    if dump.exists():
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    command = [str(exe), "--backend", backend, "--fixture-dir", str(fixture),
               "--dump-dir", str(dump)]
    if lora is not None:
        command += ["--lora-rank", str(lora["rank"]), "--lora-alpha", str(lora["alpha"]),
                    "--lora-targets", "all"]
    if selective:
        command += ["--selective-ckpt"]
    if checkpoint is not None:
        command += ["--save-checkpoint", str(checkpoint)]
    if resume is not None:
        command += ["--resume-checkpoint", str(resume)]
    if stop_after is not None:
        command += ["--stop-after-step", str(stop_after)]
    env = os.environ.copy()
    env["QWEN_TRAIN_DETERMINISTIC"] = "1"
    if backend == "vk":
        env["LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV"] = "1"
    started = time.time()
    proc = subprocess.run(command, cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    (dump / "engine.log").write_text(proc.stdout, encoding="utf-8")
    print(f"  engine {backend}: exit={proc.returncode}, elapsed={time.time() - started:.2f}s, dump={dump}")
    if proc.returncode != 0:
        print("\n".join(proc.stdout.splitlines()[-100:]))
        raise RuntimeError(f"example_qwen_train {backend} failed with exit {proc.returncode}")


def load_result(directory: Path, require_grads: bool = True) -> dict:
    grad_path = directory / "grads_step1.bin"
    if require_grads and not grad_path.is_file():
        raise RuntimeError(f"required gradient dump is missing: {grad_path}")
    grads, grad_raw = read_dump(grad_path) if grad_path.is_file() else ({}, b"")
    weights, weight_raw = read_dump(directory / "weights_final.bin")
    metrics = json.loads((directory / "step_metrics.json").read_text(encoding="utf-8"))
    return {"grads": grads, "weights": weights, "metrics": metrics,
            "grad_raw": grad_raw, "weight_raw": weight_raw,
            "metrics_raw": (directory / "step_metrics.json").read_bytes()}


def compare_pytorch(reference: dict, got: dict, precision: str, names: Sequence[str],
                    report_dir: Path, lora: bool = False) -> tuple[bool, dict]:
    if lora:
        limits = ({"loss1": 1e-4, "lossk": 1e-4, "norm": 1e-4, "cos": 0.9999,
                   "grad": 1e-3, "weight": 1e-3} if precision == "fp32" else
                  {"loss1": 1e-2, "lossk": 1e-2, "norm": 1e-2, "cos": 0.999,
                   "grad": 2e-2, "weight": 1e-2})
    else:
        limits = ({"loss1": 1e-5, "lossk": 5e-5, "norm": 1e-5, "cos": 0.999999,
                   "grad": 1e-4, "weight": 1e-4} if precision == "fp32" else
                  {"loss1": 5e-3, "lossk": 1e-2, "norm": 1e-2, "cos": 0.999,
                   "grad": 2e-2, "weight": 1e-2})
    rm, gm = reference["metrics"], got["metrics"]
    if len(rm) != len(gm) or not rm:
        raise RuntimeError(f"metric count mismatch: torch={len(rm)} engine={len(gm)}")
    loss1 = abs(gm[0]["loss"] - rm[0]["loss"]) / max(abs(rm[0]["loss"]), 1e-12)
    lossk = abs(gm[-1]["loss"] - rm[-1]["loss"]) / max(abs(rm[-1]["loss"]), 1e-12)
    norm = abs(gm[0]["grad_norm"] - rm[0]["grad_norm"]) / max(abs(rm[0]["grad_norm"]), 1e-12)
    rows = []
    ok = loss1 <= limits["loss1"] and lossk <= limits["lossk"] and norm <= limits["norm"]
    for name in names:
        if name not in got["grads"] or name not in got["weights"]:
            raise RuntimeError(f"engine dump omitted {name}")
        gr, gg = reference["grads"][name], got["grads"][name]
        wr, wg = reference["weights"][name], got["weights"][name]
        if gr.numel() != gg.numel() or wr.numel() != wg.numel():
            raise RuntimeError(f"shape/count mismatch for {name}")
        row = {"tensor": name, "grad_cosine": cosine(gg, gr), "grad_max_rel": max_rel(gg, gr),
               "weight_cosine": cosine(wg, wr), "weight_max_rel": max_rel(wg, wr),
               "finite": bool(torch.isfinite(gg).all() and torch.isfinite(wg).all())}
        row["passed"] = (row["finite"] and row["grad_cosine"] >= limits["cos"] and
                          row["grad_max_rel"] <= limits["grad"] and row["weight_max_rel"] <= limits["weight"])
        ok = ok and row["passed"]
        rows.append(row)
    all_metrics_finite = all(math.isfinite(float(m[key])) for m in gm for key in ("loss", "lr", "grad_norm"))
    ok = ok and all_metrics_finite
    summary = {"passed": ok, "precision": precision, "limits": limits,
               "loss_step1_rel": loss1, "loss_final_rel": lossk, "grad_norm_step1_rel": norm,
               "torch_metrics": rm, "engine_metrics": gm, "tensors": rows}
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "parity.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (report_dir / "parity_tensors.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  loss1_rel={loss1:.9g} (limit {limits['loss1']:.3g}); "
          f"lossK_rel={lossk:.9g} (limit {limits['lossk']:.3g}); "
          f"grad_norm_rel={norm:.9g} (limit {limits['norm']:.3g})")
    print("  tensor | grad_cos | grad_max_rel | weight_cos | weight_max_rel | pass")
    for row in rows:
        print(f"  {row['tensor']} | {row['grad_cosine']:.9f} | {row['grad_max_rel']:.6g} | "
              f"{row['weight_cosine']:.9f} | {row['weight_max_rel']:.6g} | {row['passed']}")
    if not ok:
        print("  FAILURE diagnostics (token_embd -> output_norm -> layer1 -> layer0):")
        ordered = sorted(rows, key=lambda row: diagnostic_rank(row["tensor"], names))
        for row in ordered:
            if not row["passed"]:
                print(f"    step=1 gradient or step=K weight: {row['tensor']}: {row}")
        print(f"  earliest loss gate: step={'1' if loss1 > limits['loss1'] else len(rm) if lossk > limits['lossk'] else 'none'}")
    return ok, summary


def diagnostic_rank(name: str, names: Sequence[str]) -> tuple[int, int]:
    if name == "model.embed_tokens.weight":
        return 0, 0
    if name == "model.norm.weight":
        return 1, 0
    layer = int(name.split(".")[2]) if name.startswith("model.layers.") else -1
    # Higher layers first; retain registry order within each layer.
    return 2 + (100 - layer), -list(names).index(name)


def prepare_fixture(root: Path, steps: int, accum: int, precision: str,
                    lora: bool = False) -> tuple[dict, dict, list, dict, Path]:
    g = geometry()
    initial = make_initial(g)
    batches = make_batches(steps, accum, int(g["vocab"]))
    cfg = config(steps, accum, precision, lora=lora, selective=lora)
    if lora:
        add_lora_initial(g, initial, cfg["lora"])
    fixture = root / "fixture"
    write_fixture(fixture, g, initial, batches, cfg)
    return g, initial, batches, cfg, fixture


def parity_mode(args: argparse.Namespace, backend: str, precision: str, work: Path,
                lora: bool = False) -> tuple[bool, dict]:
    steps = args.steps or 10
    print(f"\n=== L4 PyTorch{' LoRA' if lora else ''} parity: {precision} {backend}, steps={steps}, accum={args.accum_steps} ===")
    g, initial, batches, cfg, fixture = prepare_fixture(work, steps, args.accum_steps, precision, lora=lora)
    torch_device = os.environ.get("QWEN_PYTORCH_DEVICE", "cpu")
    if torch_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("QWEN_PYTORCH_DEVICE requested CUDA but torch.cuda.is_available() is false")
    reference = run_torch(g, initial, batches, cfg, precision, torch_device, work / "torch")
    run_engine(args.exe, backend, fixture, work / backend,
               lora=cfg.get("lora"), selective=cfg.get("selective_checkpointing", False))
    got = load_result(work / backend)
    compared_inventory = lora_inventory(g, cfg["lora"]) if lora else inventory(g)
    return compare_pytorch(reference, got, precision, [x[0] for x in compared_inventory], work, lora=lora)


def compare_backend_runs(a: dict, b: dict, precision: str, label: str,
                         report_dir: Path, checkpoint: bool = False) -> tuple[bool, dict]:
    la, lb = a["metrics"][-1]["loss"], b["metrics"][-1]["loss"]
    denominator = max((abs(la) + abs(lb)) * 0.5, 1e-12)
    loss_rel = abs(la - lb) / denominator
    loss_limit = 1e-4 if precision == "fp32" else 5e-3
    cos_limit = 0.999999 if checkpoint else 0.99999
    rows = []
    ok = loss_rel <= loss_limit
    for name in a["weights"]:
        got, ref = b["weights"][name], a["weights"][name]
        row = {"tensor": name, "cosine": cosine(got, ref), "max_rel": max_rel(got, ref),
               "finite": bool(torch.isfinite(got).all() and torch.isfinite(ref).all())}
        row["passed"] = row["finite"] and row["cosine"] >= cos_limit and row["max_rel"] <= loss_limit
        rows.append(row)
        ok = ok and row["passed"]
    result = {"label": label, "passed": ok, "loss_a": la, "loss_b": lb,
              "loss_rel": loss_rel, "loss_limit": loss_limit,
              "weight_cosine_limit": cos_limit, "tensors": rows,
              "min_weight_cosine": min(row["cosine"] for row in rows),
              "max_weight_rel": max(row["max_rel"] for row in rows)}
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"  {label}: loss_a={la:.9g} loss_b={lb:.9g} rel={loss_rel:.9g}; "
          f"min_weight_cos={result['min_weight_cosine']:.12f}; "
          f"max_weight_rel={result['max_weight_rel']:.9g}; passed={ok}")
    return ok, result


def cross_backend_mode(args: argparse.Namespace, work: Path, lora: bool = False) -> tuple[bool, dict]:
    steps = args.steps or (10 if lora else 20)
    precision = args.precision
    print(f"\n=== CUDA/VK{' LoRA' if lora else ''} parity + determinism: {precision}, steps={steps} ===")
    g, _, _, cfg, fixture = prepare_fixture(work, steps, args.accum_steps, precision, lora=lora)
    results = {}
    for backend in ("cuda", "vk"):
        for run in (1, 2):
            run_engine(args.exe, backend, fixture, work / f"{backend}_run{run}",
                       lora=cfg.get("lora"), selective=cfg.get("selective_checkpointing", False))
            results[f"{backend}{run}"] = load_result(work / f"{backend}_run{run}")
    deterministic = {}
    ok = True
    for backend in ("cuda", "vk"):
        a, b = results[f"{backend}1"], results[f"{backend}2"]
        differing = sum(x != y for x, y in zip(a["weight_raw"], b["weight_raw"])) + abs(len(a["weight_raw"]) - len(b["weight_raw"]))
        differing += sum(x != y for x, y in zip(a["grad_raw"], b["grad_raw"])) + abs(len(a["grad_raw"]) - len(b["grad_raw"]))
        metrics_equal = a["metrics_raw"] == b["metrics_raw"]
        deterministic[backend] = {"differing_bytes": differing, "metrics_identical": metrics_equal}
        print(f"  {backend} determinism: differing_bytes={differing}, metrics_identical={metrics_equal}")
        ok = ok and differing == 0 and metrics_equal
    parity, comparison = compare_backend_runs(results["cuda1"], results["vk1"], precision,
                                               "cuda_vs_vk", work)
    result = {"passed": ok and parity, "determinism": deterministic, "parity": comparison}
    return ok and parity, result


def checkpoint_mode(args: argparse.Namespace, work: Path) -> tuple[bool, dict]:
    steps = args.steps or 20
    split = args.split_step
    if not 0 < split < steps:
        raise ValueError("--split-step must be between zero and --steps")
    print(f"\n=== Cross-backend checkpoint portability: steps={steps}, split={split}, FP32 ===")
    _, _, _, _, fixture = prepare_fixture(work, steps, args.accum_steps, "fp32")
    for backend in ("cuda", "vk"):
        run_engine(args.exe, backend, fixture, work / f"pure_{backend}")
    comparisons = []
    ok = True
    for first, second in (("cuda", "vk"), ("vk", "cuda")):
        tag = f"{first}_to_{second}"
        checkpoint = work / f"{tag}_checkpoint"
        if checkpoint.exists():
            shutil.rmtree(checkpoint)
        run_engine(args.exe, first, fixture, work / f"{tag}_first",
                   checkpoint=checkpoint, stop_after=split)
        run_engine(args.exe, second, fixture, work / f"{tag}_resumed", resume=checkpoint)
        pure = load_result(work / f"pure_{second}", require_grads=False)
        resumed = load_result(work / f"{tag}_resumed", require_grads=False)
        if resumed["metrics"][-1]["step"] != steps:
            raise RuntimeError(f"{tag} resumed to step {resumed['metrics'][-1]['step']}, expected {steps}")
        passed, comparison = compare_backend_runs(pure, resumed, "fp32", tag,
                                                   work / tag, checkpoint=True)
        comparisons.append(comparison)
        ok = ok and passed
    return ok, {"passed": ok, "comparisons": comparisons}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "vk"))
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--accum-steps", type=int, default=2)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--cross-backend")
    parser.add_argument("--cross-backend-checkpoint", action="store_true")
    parser.add_argument("--split-step", type=int, default=10)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--lora", action="store_true",
                        help="verify the self-contained PEFT-semantics LoRA path (included in --all)")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    args = parser.parse_args()
    args.exe = args.exe.resolve()
    if not args.exe.is_file():
        parser.error(f"training executable not found: {args.exe}")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.accum_steps <= 0:
        parser.error("--accum-steps must be positive")
    selected = sum((args.backend is not None, args.cross_backend is not None,
                    args.cross_backend_checkpoint, args.all))
    if selected != 1:
        parser.error("select exactly one of --backend, --cross-backend, --cross-backend-checkpoint, --all")
    if args.cross_backend is not None and args.cross_backend.replace(" ", "") != "cuda,vk":
        parser.error("--cross-backend currently requires exactly cuda,vk (separate processes)")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    summaries = []
    try:
        if args.all:
            for precision in ("fp32", "bf16"):
                for backend in ("cuda", "vk"):
                    case_work = work / f"pytorch_{precision}_{backend}"
                    passed, summary = parity_mode(args, backend, precision, case_work)
                    summaries.append({"case": f"pytorch_{precision}_{backend}", "passed": passed})
            passed, summary = cross_backend_mode(args, work / "cross_backend")
            summaries.append({"case": "cross_backend_cuda_vk", "passed": passed, "details": summary})
            passed, summary = checkpoint_mode(args, work / "checkpoint")
            summaries.append({"case": "cross_backend_checkpoint", "passed": passed, "details": summary})
            for precision in ("fp32", "bf16"):
                for backend in ("cuda", "vk"):
                    case_work = work / f"pytorch_lora_{precision}_{backend}"
                    passed, summary = parity_mode(args, backend, precision, case_work, lora=True)
                    summaries.append({"case": f"pytorch_lora_{precision}_{backend}", "passed": passed})
            passed, summary = cross_backend_mode(args, work / "cross_backend_lora", lora=True)
            summaries.append({"case": "cross_backend_lora_cuda_vk", "passed": passed, "details": summary})
        elif args.backend:
            passed, summary = parity_mode(args, args.backend, args.precision,
                                          work / f"pytorch{'_lora' if args.lora else ''}_{args.precision}_{args.backend}",
                                          lora=args.lora)
            summaries.append({"case": f"pytorch{'_lora' if args.lora else ''}_{args.precision}_{args.backend}",
                              "passed": passed, "details": summary})
        elif args.cross_backend:
            passed, summary = cross_backend_mode(args, work / ("cross_backend_lora" if args.lora else "cross_backend"),
                                                 lora=args.lora)
            summaries.append({"case": "cross_backend_cuda_vk", "passed": passed, "details": summary})
        else:
            passed, summary = checkpoint_mode(args, work / "checkpoint")
            summaries.append({"case": "cross_backend_checkpoint", "passed": passed, "details": summary})
    except (RuntimeError, ValueError, subprocess.TimeoutExpired, OSError) as error:
        if os.environ.get("QWEN_VERIFY_DEBUG") == "1":
            traceback.print_exc()
        print(f"\nFATAL: {error}", file=sys.stderr)
        return 2
    all_passed = all(case["passed"] for case in summaries)
    final = {"passed": all_passed, "torch_version": torch.__version__,
             "torch_cuda_available": torch.cuda.is_available(), "cases": summaries}
    (work / "summary.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print("\n=== Verification summary ===")
    for case in summaries:
        print(f"{'PASS' if case['passed'] else 'FAIL':4s}  {case['case']}")
    print(f"ALL GATES {'PASSED' if all_passed else 'FAILED'}; report={work / 'summary.json'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
