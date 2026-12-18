#!/usr/bin/env python3
"""Repeatable REAL-checkpoint regression driver for example_qwen4 (Qwen4-35B-A3B).

The supervisor owns GPU execution. This script only *plans* and *drives* the
binary, one process at a time; `--list` needs neither a GPU nor a model load.

What it runs
------------
The full matrix is EXPLICIT and SERIAL: backend {dx, vk, cuda} x format
{bf16, q8} x mode {baseline (--no-mtp), mtp (--mtp --draft-depth 3)} = 12 cases,
executed one after another in a fixed order. There is no backend auto-pick and
no fallback: every case passes --backend <b> and the printed `backend:` line is
required to match it. A backend that cannot create a device fails its case
instead of silently running on another one.

Checkpoints (relative to --model-dir, default <repo>/data/models):
  bf16: Qwen4-35B-A3B-BF16-00001-of-00003.gguf
        --weight-format bf16 --ple-format bf16
        MTP uses the checkpoint's bundled NextN weights only (no --mtp-file).
  q8:   Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
        --weight-format q8_0 --ple-format q8_0
        MTP additionally passes --mtp-file mtp-Qwen4-35B-A3B-Q8_0.gguf, so the
        supplied external draft file is exercised (the CLI prints
        `mtp weights: external --mtp-file`; that is checked).

Generation is the golden configuration: prompt "Hello Qwen4!", reasoning effort
high, greedy temperature 0 (the CLI's qwen_sample returns argmax at 0.0), seed
42, --max-tokens 16, --max-context 2048.

Gates
-----
* Every case: exit code 0, non-empty TOKENS, a decodable TEXT line, finite and
  self-consistent throughput stats, finite/non-negative memory fields, and the
  exact requested configuration (backend, weight/ple format, kernel/ngram mode,
  max-context, prompt text, reasoning effort, prompt token count, MTP flag).
* Q8 baseline: token ids MUST equal the checked-in corrected llama.cpp golden
  (`golden_reference.json`, 16 ids). The golden itself is validated: its prompt
  text must equal the current chat wrapper (`_chat_prompt_text()`), and its
  prompt ids must end with the thinking-switch tail [248068, 198]. A suspect
  golden is refused, never silently used. The external JSON lives under the
  git-ignored `.kimix_cache/`; when it is ABSENT the driver uses a validated
  BUILT-IN copy of the same corrected record (same prompt ids/text and 16 ids),
  marked built-in in preflight, notes, gate labels and the summary. A file that
  EXISTS but is unreadable, malformed or stale is refused: corruption never
  falls back to the built-in copy.
* Per backend+format: MTP token ids MUST equal that backend's non-MTP baseline.
  A longer MTP output is truncated ONLY when the CLI itself overshot the
  requested --max-tokens budget AND the baseline is an exact prefix; a shorter
  output or a prefix mismatch is a real failure. The allowance only shapes the
  comparison record: a case whose TOKENS exceed --max-tokens also fails its own
  token_budget check, so a CLI budget violation is never silently accepted.
* Across backends within the same format+mode: identical token ids.
* BF16 baseline: token ids MUST equal the independent built-in llama.cpp BF16
  golden (origin/master 5f44d5c8e, CPU BF16, same 20-id wrapper prompt; 16 ids,
  currently identical to the Q8 sequence). `--bf16-golden FILE` overrides the
  location only: the file must parse AND equal those 16 ids exactly. A corrupt or
  mismatched override fails closed; a deliberately regenerated reference requires
  updating GOLDEN_BF16_TOKENS and the tests, never arbitrary accepted tokens.

Artifacts and exit status
-------------------------
Every case keeps raw stdout.log, stderr.log, a combined case.log with the exact
command/return code/duration, and a meta.json. The suite writes summary.json
(commands, return codes, durations, tokens, comparisons, verdict). The process
exits non-zero when any case, any comparison, the build, or a required preflight
check fails. Timeouts are generous (--timeout, default 3600 s per case) and only
the direct child launched here is killed; no other process is ever touched.
Commands are executed with subprocess.run and a list argv (never a shell).

Usage
-----
  python scripts/test_qwen4_real_inference.py --list
  python scripts/test_qwen4_real_inference.py --list --backend cuda --format q8
  python scripts/test_qwen4_real_inference.py --build
  python scripts/test_qwen4_real_inference.py --backend dx --format q8 --mode baseline
  python scripts/test_qwen4_real_inference.py --only cuda-q8
  python scripts/test_qwen4_real_inference.py --skip-mtp --out-dir .kimix_cache/qwen4_dbg

Normal runs need a CUDA/DX/VK GPU and the GGUF files; only --list and the unit
test (scripts/test_qwen4_real_inference_unit.py) are safe without a GPU.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

BACKENDS = ("dx", "vk", "cuda")
FORMATS = ("bf16", "q8")
MODES = ("baseline", "mtp")
REASONING_EFFORTS = ("off", "low", "high", "xhigh")

DEFAULT_PROMPT = "Hello Qwen4!"
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_MAX_TOKENS = 16
DEFAULT_TEMPERATURE = 0.0
DEFAULT_SEED = 42
DEFAULT_DRAFT_DEPTH = 3
DEFAULT_MAX_CONTEXT = 2048

# The corrected llama.cpp golden for the CURRENT chat wrapper (prompt ids end
# with the `Thinking` switch 248068 followed by 198). Copied here so a mistyped or
# stale golden file cannot quietly redefine the gate; load_golden() also checks
# that the file on disk carries exactly this sequence.
GOLDEN_Q8_TOKENS = (
    90700, 8340, 25, 271, 16, 13, 220, 2972,
    2014, 53983, 279, 5396, 64700, 198, 262, 348,
)
GOLDEN_Q8_PROMPT_TAIL = (248068, 198)
# The full corrected prompt id list (20 ids) and wrapper text, so the built-in
# record is the SAME reference as the checked-in JSON, not a reconstruction.
GOLDEN_Q8_PROMPT_IDS = (
    248045, 846, 198, 9419, 1167, 16451, 19, 0, 593, 19290,
    286, 25, 11553, 248046, 198, 248045, 74455, 198, 248068, 198,
)
GOLDEN_Q8_USER_PROMPT = "Hello Qwen4!"
GOLDEN_Q8_REASONING_EFFORT = "high"
GOLDEN_Q8_GENERATION = {"mode": "greedy argmax", "temperature": 0.0,
                        "n_predict": 16, "n_ctx": 2048}

# Independent BF16 llama.cpp golden for the SAME 20-id wrapper prompt:
#   origin: llama.cpp origin/master 5f44d5c8e3d3fb5ab9b20ca8cdfa7c8d78875686,
#   CPU BF16 checkpoint Qwen4-35B-A3B-BF16, prompt_high.txt, greedy, 16 tokens.
#   parsed reference: .kimix_cache/qwen4_golden/bf16_golden.json
#   runner log: .kimix_cache/qwen4_golden/run_bf16_golden_n16.log
# It currently equals GOLDEN_Q8_TOKENS (a test enforces this). A deliberately
# regenerated reference must update this constant and the tests; arbitrary
# --bf16-golden token lists are refused instead of silently accepted.
GOLDEN_BF16_TOKENS = (
    90700, 8340, 25, 271, 16, 13, 220, 2972,
    2014, 53983, 279, 5396, 64700, 198, 262, 348,
)
GOLDEN_BF16_PROVENANCE = {
    "source": "llama.cpp CPU BF16 greedy",
    "llama_cpp_ref": "origin/master",
    "llama_cpp_commit": "5f44d5c8e3d3fb5ab9b20ca8cdfa7c8d78875686",
    "runner_log": "run_bf16_golden_n16.log",
    "prompt_file": "prompt_high.txt",
    "prompt": "same 20-id wrapper prompt as the Q8 golden",
}

MODEL_FILES = {
    "bf16": "Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
    "q8": "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
}
Q8_MTP_FILE = "mtp-Qwen4-35B-A3B-Q8_0.gguf"
GOLDEN_RELATIVE = Path(".kimix_cache") / "qwen4_golden" / "golden_reference.json"

DEFAULT_TIMEOUT_S = 3600.0
DEFAULT_BUILD_TIMEOUT_S = 7200.0


class DriverError(RuntimeError):
    """A condition that makes a measurement or a plan meaningless."""


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelVariant:
    name: str
    model_filename: str
    weight_format: str
    ple_format: str
    mtp_filename: str | None = None


VARIANTS = {
    "bf16": ModelVariant("bf16", MODEL_FILES["bf16"], "bf16", "bf16", None),
    "q8": ModelVariant("q8", MODEL_FILES["q8"], "q8_0", "q8_0", Q8_MTP_FILE),
}


@dataclass(frozen=True)
class GenerationConfig:
    prompt: str = DEFAULT_PROMPT
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    seed: int = DEFAULT_SEED
    draft_depth: int = DEFAULT_DRAFT_DEPTH
    max_context: int = DEFAULT_MAX_CONTEXT
    kernel_mode: str = "dsl"
    ngram_mode: str = "host_fiber"
    top_k: int | None = None
    top_p: float | None = None


@dataclass(frozen=True)
class CaseSpec:
    index: int
    backend: str
    variant: str
    mode: str

    @property
    def case_id(self) -> str:
        return f"{self.backend}-{self.variant}-{self.mode}"

    @property
    def directory_name(self) -> str:
        return f"{self.index:02d}_{self.backend}_{self.variant}_{self.mode}"


def plan_cases(backends, formats, modes) -> list[CaseSpec]:
    """Fixed matrix order: backend outer, then format, then baseline/mtp."""
    unknown_b = [b for b in backends if b not in BACKENDS]
    unknown_f = [f for f in formats if f not in FORMATS]
    unknown_m = [m for m in modes if m not in MODES]
    if unknown_b or unknown_f or unknown_m:
        raise DriverError(f"unknown plan axis: {unknown_b + unknown_f + unknown_m}")
    cases: list[CaseSpec] = []
    for backend in backends:
        for fmt in formats:
            for mode in modes:
                cases.append(CaseSpec(len(cases) + 1, backend, fmt, mode))
    return cases


def resolve_model_path(model_dir: Path, variant: ModelVariant) -> Path:
    return Path(model_dir) / variant.model_filename


def resolve_mtp_path(model_dir: Path, variant: ModelVariant) -> Path | None:
    if variant.mtp_filename is None:
        return None
    return Path(model_dir) / variant.mtp_filename


def _format_float(value: float) -> str:
    return f"{float(value):g}"


def build_case_argv(exe: Path, model_dir: Path, spec: CaseSpec,
                    variant: ModelVariant, gen: GenerationConfig) -> list[str]:
    """The exact argument vector for one case (list form: never a shell)."""
    if spec.variant != variant.name:
        raise DriverError(f"{spec.case_id}: variant mismatch {spec.variant} != {variant.name}")
    argv = [
        str(exe),
        "--model", str(resolve_model_path(model_dir, variant)),
        "--weight-format", variant.weight_format,
        "--ple-format", variant.ple_format,
        "--backend", spec.backend,
        "--kernel-mode", gen.kernel_mode,
        "--ngram-mode", gen.ngram_mode,
        "--max-context", str(gen.max_context),
        "--reasoning-effort", gen.reasoning_effort,
        "--prompt", gen.prompt,
        "--max-tokens", str(gen.max_tokens),
        "--temperature", _format_float(gen.temperature),
        "--seed", str(gen.seed),
    ]
    if gen.top_k is not None:
        argv += ["--top-k", str(gen.top_k)]
    if gen.top_p is not None:
        argv += ["--top-p", _format_float(gen.top_p)]
    if spec.mode == "mtp":
        argv += ["--mtp", "--draft-depth", str(gen.draft_depth)]
        mtp_path = resolve_mtp_path(model_dir, variant)
        if mtp_path is not None:  # q8 only: exercise the supplied external draft
            argv += ["--mtp-file", str(mtp_path)]
    elif spec.mode == "baseline":
        argv += ["--no-mtp"]
    else:
        raise DriverError(f"{spec.case_id}: unknown mode {spec.mode!r}")
    return argv


def argv_to_string(argv) -> str:
    """Readable, copy/paste-able rendering for the summary (not used to run)."""
    return subprocess.list2cmdline([str(a) for a in argv])


@dataclass(frozen=True)
class CaseExpectation:
    backend: str
    weight_format: str
    ple_format: str
    mode: str
    kernel_mode: str
    ngram_mode: str
    prompt: str
    reasoning_effort: str
    prompt_tokens: int | None  # external expectation (golden) when available
    max_tokens: int
    max_context: int
    draft_depth: int
    mtp_file_source: str | None  # "bundled" | "external" | None (baseline)


def expectation_for(spec: CaseSpec, variant: ModelVariant, gen: GenerationConfig,
                    golden: dict | None) -> CaseExpectation:
    prompt_tokens = None
    if golden is not None:
        if golden["user_prompt"] == gen.prompt and \
                golden["reasoning_effort"] == gen.reasoning_effort:
            prompt_tokens = len(golden["prompt_ids"])
    mtp_source = None
    if spec.mode == "mtp":
        mtp_source = "external" if variant.mtp_filename else "bundled"
    return CaseExpectation(
        backend=spec.backend,
        weight_format=variant.weight_format,
        ple_format=variant.ple_format,
        mode=spec.mode,
        kernel_mode=gen.kernel_mode,
        ngram_mode=gen.ngram_mode,
        prompt=gen.prompt,
        reasoning_effort=gen.reasoning_effort,
        prompt_tokens=prompt_tokens,
        max_tokens=gen.max_tokens,
        max_context=gen.max_context,
        draft_depth=gen.draft_depth,
        mtp_file_source=mtp_source,
    )


# ---------------------------------------------------------------------------
# Golden reference (external numerical truth)
# ---------------------------------------------------------------------------


def wrapper_prompt_text(user_prompt: str, effort: str) -> str:
    """Mirror of Qwen4Tokenizer::_chat_prompt_text() for the CURRENT wrapper."""
    if effort not in REASONING_EFFORTS:
        raise DriverError(f"unknown reasoning effort {effort!r}")
    text = "<|im_start|>user\n" + user_prompt
    if effort != "off":
        text += " /reasoning:" + effort
    text += "<|im_end|>\n<|im_start|>assistant\n"
    text += "<think>\n\n</think>\n\n" if effort == "off" else "<think>\n"
    return text


def _as_token_list(value, what: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise DriverError(f"{what}: expected a non-empty JSON list of token ids")
    tokens = []
    for item in value:
        if not isinstance(item, int) or isinstance(item, bool) or item < 0:
            raise DriverError(f"{what}: token id {item!r} is not a non-negative integer")
        tokens.append(item)
    return tokens


def _flatten_golden(data, *, label: str, path_label: str, source: str) -> dict:
    """Validate one golden document and flatten it. Shared by the file loader and
    the built-in record, so both pass exactly the same integrity checks."""
    if not isinstance(data, dict):
        raise DriverError(f"{label}: expected a JSON object")
    prompt = data.get("prompt")
    if not isinstance(prompt, dict):
        raise DriverError(f"{label}: missing 'prompt' object")
    for key in ("reasoning_effort", "user_prompt", "text", "prompt_ids"):
        if key not in prompt:
            raise DriverError(f"{label}: prompt.{key} is missing")
    if prompt["reasoning_effort"] not in REASONING_EFFORTS:
        raise DriverError(f"{label}: bad prompt.reasoning_effort")
    prompt_ids = _as_token_list(prompt["prompt_ids"], f"{label}: prompt.prompt_ids")
    if tuple(prompt_ids[-len(GOLDEN_Q8_PROMPT_TAIL):]) != GOLDEN_Q8_PROMPT_TAIL:
        raise DriverError(
            f"{label}: prompt ids end with "
            f"{prompt_ids[-len(GOLDEN_Q8_PROMPT_TAIL):]} instead of the current "
            f"wrapper tail {list(GOLDEN_Q8_PROMPT_TAIL)}; this is not the "
            "corrected golden")
    expected_text = wrapper_prompt_text(prompt["user_prompt"],
                                        prompt["reasoning_effort"])
    if prompt["text"] != expected_text:
        raise DriverError(
            f"{label}: prompt.text does not match the current chat wrapper "
            f"(_chat_prompt_text); the golden is stale")
    if "text_len" in prompt and prompt["text_len"] != len(expected_text):
        raise DriverError(f"{label}: prompt.text_len != len(prompt.text)")
    golden_obj = data.get("golden")
    if not isinstance(golden_obj, dict):
        raise DriverError(f"{label}: missing 'golden' object")
    tokens = _as_token_list(golden_obj.get("tokens"), f"{label}: golden.tokens")
    if tuple(tokens) != GOLDEN_Q8_TOKENS:
        raise DriverError(
            f"{label}: golden.tokens differ from the corrected 16-id sequence "
            "this driver is written against")
    generation = data.get("generation") or {}
    if isinstance(generation, dict) and "n_predict" in generation:
        if generation["n_predict"] != len(tokens):
            raise DriverError(f"{label}: generation.n_predict != len(golden.tokens)")
    explicit = data.get("golden_explicit_ids_run")
    if isinstance(explicit, dict) and "tokens" in explicit:
        if _as_token_list(explicit["tokens"], f"{label}: explicit ids") != tokens:
            raise DriverError(
                f"{label}: golden.tokens and golden_explicit_ids_run.tokens disagree")
    return {
        "path": path_label,
        "source": source,
        "tokens": tokens,
        "prompt_ids": prompt_ids,
        "prompt_tail": list(GOLDEN_Q8_PROMPT_TAIL),
        "prompt_text": prompt["text"],
        "user_prompt": prompt["user_prompt"],
        "reasoning_effort": prompt["reasoning_effort"],
        "generation": generation,
    }


def load_golden(path: Path) -> dict:
    """Load and VALIDATE the corrected llama.cpp golden file. Fail closed: a
    missing, unreadable, malformed or stale file raises."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise DriverError(f"cannot read golden {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise DriverError(f"golden {path} is not valid JSON: {error}") from error
    return _flatten_golden(data, label=f"golden {path}",
                           path_label=str(Path(path).resolve()), source="file")


def builtin_golden() -> dict:
    """The validated built-in copy of the corrected llama.cpp golden.

    `.kimix_cache/` is git-ignored, so a fresh clone has no external JSON. This
    record carries the SAME corrected prompt ids/text and the SAME 16 token ids,
    and goes through _flatten_golden() exactly like a file would. It is used ONLY
    when the external file is absent; a present-but-corrupt file is refused by
    resolve_golden() (source == "invalid") and never replaced.
    """
    text = wrapper_prompt_text(GOLDEN_Q8_USER_PROMPT, GOLDEN_Q8_REASONING_EFFORT)
    document = {
        "prompt": {
            "reasoning_effort": GOLDEN_Q8_REASONING_EFFORT,
            "user_prompt": GOLDEN_Q8_USER_PROMPT,
            "text": text,
            "text_len": len(text),
            "prompt_ids": list(GOLDEN_Q8_PROMPT_IDS),
        },
        "generation": dict(GOLDEN_Q8_GENERATION),
        "golden": {"tokens": list(GOLDEN_Q8_TOKENS)},
        "golden_explicit_ids_run": {"tokens": list(GOLDEN_Q8_TOKENS)},
    }
    return _flatten_golden(document, label="built-in golden",
                           path_label="<built-in>", source="built-in")


@dataclass(frozen=True)
class GoldenResolution:
    golden: dict | None
    source: str  # "file" | "built-in" | "invalid"
    path: Path
    note: str | None
    error: str | None


def resolve_golden(path: Path) -> GoldenResolution:
    """Resolve the golden reference.

    ABSENT external file -> validated built-in record (clearly labelled).
    PRESENT but unreadable/malformed/stale -> "invalid" with the error; corruption
    is never silently replaced by the built-in copy.
    """
    path = Path(path)
    if not path.exists():
        record = builtin_golden()
        return GoldenResolution(
            golden=record, source="built-in", path=path,
            note=(f"external golden {path} not found; using the validated "
                  f"built-in corrected record ({len(record['prompt_ids'])} prompt "
                  f"ids, {len(record['tokens'])} token ids)"),
            error=None)
    try:
        record = load_golden(path)
    except DriverError as error:
        return GoldenResolution(golden=None, source="invalid", path=path,
                                note=None, error=str(error))
    return GoldenResolution(golden=record, source="file", path=path,
                            note=None, error=None)


@dataclass(frozen=True)
class Bf16GoldenResolution:
    tokens: list[int] | None
    source: str  # "built-in" | "file" | "invalid"
    path: Path | None
    note: str | None
    error: str | None


def resolve_bf16_golden(path: Path | None) -> Bf16GoldenResolution:
    """Resolve the independent BF16 reference.

    No --bf16-golden -> the checked-in built-in llama.cpp BF16 sequence.
    --bf16-golden FILE -> the file must parse AND equal that 16-id sequence
    exactly; a corrupt or mismatched override fails closed (the built-in is NOT
    substituted). Regenerating the reference requires updating
    GOLDEN_BF16_TOKENS and the tests deliberately.
    """
    if path is None:
        return Bf16GoldenResolution(
            tokens=list(GOLDEN_BF16_TOKENS), source="built-in", path=None,
            note=("built-in llama.cpp BF16 golden (origin/master "
                  f"{GOLDEN_BF16_PROVENANCE['llama_cpp_commit']}, CPU BF16, "
                  "same 20-id wrapper prompt); 16 token ids"),
            error=None)
    path = Path(path)
    try:
        tokens = load_external_expected_tokens(path)
    except DriverError as error:
        return Bf16GoldenResolution(None, "invalid", path, None, str(error))
    if tokens != list(GOLDEN_BF16_TOKENS):
        return Bf16GoldenResolution(
            None, "invalid", path, None,
            f"--bf16-golden {path}: token ids differ from the checked-in "
            f"independent BF16 golden (llama.cpp origin/master "
            f"{GOLDEN_BF16_PROVENANCE['llama_cpp_commit']}, CPU BF16, 16 ids); "
            "refusing arbitrary tokens (update GOLDEN_BF16_TOKENS and the tests "
            "only for a deliberately regenerated reference)")
    return Bf16GoldenResolution(
        list(GOLDEN_BF16_TOKENS), "file", path,
        f"external BF16 golden {path} validated: 16 ids equal the built-in "
        "llama.cpp BF16 sequence", None)


def load_external_expected_tokens(path: Path) -> list[int]:
    """A plain id list, {"tokens": [...]} or {"golden": {"tokens": [...]}}."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise DriverError(f"cannot read expected-token file {path}: {error}") from error
    except json.JSONDecodeError as error:
        raise DriverError(f"expected-token file {path} is not valid JSON: {error}") from error
    if isinstance(data, list):
        return _as_token_list(data, str(path))
    if isinstance(data, dict):
        if "tokens" in data:
            return _as_token_list(data["tokens"], str(path))
        if isinstance(data.get("golden"), dict) and "tokens" in data["golden"]:
            return _as_token_list(data["golden"]["tokens"], str(path))
    raise DriverError(
        f"{path}: expected [ids], {{\"tokens\": [ids]}} or "
        "{\"golden\": {\"tokens\": [ids]}}")


# ---------------------------------------------------------------------------
# CLI output parsing (fail closed: missing/duplicated lines are problems)
# ---------------------------------------------------------------------------


_FLOAT = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"

_PATTERNS = {
    "checkpoint": re.compile(
        r"^checkpoint: (?P<path>.*?) \(layers=(?P<layers>\d+) "
        r"experts=(?P<experts>\d+)x(?P<experts_top>\d+) vocab=(?P<vocab>\d+) "
        r"mtp_weights=(?P<mtp_weights>[01])\)$", re.M),
    "mtp_weights": re.compile(
        r"^mtp weights: (?P<source>bundled|external --mtp-file)$", re.M),
    "backend": re.compile(
        r"^backend: (?P<backend>\S+) \(kernel=(?P<kernel>\S+) ngram=(?P<ngram>\S+) "
        r"weights=(?P<weights>\S+) ple=(?P<ple>\S+)\)$", re.M),
    "engine": re.compile(
        rf"^engine: startup=(?P<startup>{_FLOAT}) ms jit=(?P<jit>{_FLOAT}) ms "
        r"max_context=(?P<max_context>\d+) chunk=(?P<chunk>\d+) "
        r"wave_experts=(?P<wave_experts>\d+) mtp=(?P<mtp>[01])$", re.M),
    "prompt": re.compile(
        r'^prompt: "(?P<prompt>.*)" \(effort=(?P<effort>\w+), (?P<tokens>\d+) tokens\)$',
        re.M),
    "tokens": re.compile(r"^TOKENS: (?P<tokens>[0-9,]*)$", re.M),
    "text": re.compile(r'^TEXT: "(?P<text>.*)"$', re.M),
    "text_failed": re.compile(r"^TEXT: <decode failed: (?P<message>.*)>$", re.M),
    "generated": re.compile(
        rf"^generated (?P<tokens>\d+) tokens in (?P<ms>{_FLOAT}) ms "
        rf"\((?P<tok_s>{_FLOAT}) tok/s\)$", re.M),
    "mtp": re.compile(
        rf"^MTP: rounds=(?P<rounds>\d+) drafted=(?P<drafted>\d+) "
        rf"accepted=(?P<accepted>\d+) emitted=(?P<emitted>\d+) "
        rf"accept_rate=(?P<accept_rate>{_FLOAT})% "
        rf"tokens/round=(?P<tokens_per_round>{_FLOAT}) "
        r"full_accept=(?P<full_accept>\d+) rollback=(?P<rollback_rounds>\d+)$", re.M),
    "mtp_timing": re.compile(
        rf"^MTP timing: draft=(?P<draft_ms>{_FLOAT}) ms "
        rf"verify=(?P<verify_ms>{_FLOAT}) ms rollback=(?P<rollback_ms>{_FLOAT}) ms$",
        re.M),
    "memory": re.compile(
        rf"^memory: vram_total=(?P<total>{_FLOAT}) MiB "
        rf"\(persistent=(?P<persistent>{_FLOAT}) "
        rf"offload_resident=(?P<offload_resident>{_FLOAT}) "
        rf"qsa_kv=(?P<qsa_kv>{_FLOAT}) gdn=(?P<gdn>{_FLOAT}) "
        rf"ple=(?P<ple>{_FLOAT}) act=(?P<act>{_FLOAT}) "
        rf"mtp_state=(?P<mtp_state>{_FLOAT})\) "
        rf"host_table=(?P<host_table>{_FLOAT}) MiB$", re.M),
    # Separate host-gauge line (PR-1B): optional for compatibility with older
    # captured logs; when present both values must be finite and >= 0.
    "memory_host": re.compile(
        rf"^memory_host: offload_retained=(?P<offload_retained>{_FLOAT}) MiB "
        rf"offload_logical_pool=(?P<offload_logical_pool>{_FLOAT}) MiB$", re.M),
}

_MEMORY_FIELDS = ("total", "persistent", "offload_resident", "qsa_kv", "gdn",
                  "ple", "act", "mtp_state", "host_table")
_MEMORY_HOST_FIELDS = ("offload_retained", "offload_logical_pool")
_MEMORY_COMPONENTS = ("persistent", "offload_resident", "qsa_kv", "gdn", "ple",
                      "act", "mtp_state")


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def unescape_cli_text(text: str) -> str:
    """Invert example_qwen4's escape_text(): \\n \\r \\t \\\\ \\" \\xNN."""
    out: list[str] = []
    i = 0
    simple = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"'}
    while i < len(text):
        c = text[i]
        if c != "\\":
            out.append(c)
            i += 1
            continue
        if i + 1 >= len(text):
            raise DriverError("dangling backslash in an escaped CLI string")
        nxt = text[i + 1]
        if nxt in simple:
            out.append(simple[nxt])
            i += 2
        elif nxt == "x":
            digits = text[i + 2:i + 4]
            if len(digits) != 2 or not all(d in "0123456789abcdefABCDEF" for d in digits):
                raise DriverError(f"bad \\x escape {text[i:i + 4]!r}")
            out.append(chr(int(digits, 16)))
            i += 4
        else:
            raise DriverError(f"unsupported escape \\{nxt}")
    return "".join(out)


def _one(pattern: re.Pattern, text: str, name: str, problems: list[str]):
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        problems.append(f"expected exactly one {name!r} line, found {len(matches)}")
        return None
    return matches[0].groupdict()


def _optional_one(pattern: re.Pattern, text: str, name: str,
                  problems: list[str]):
    """A line that only some modes print; duplicated lines are still an error."""
    matches = list(pattern.finditer(text))
    if len(matches) > 1:
        problems.append(f"expected at most one {name!r} line, found {len(matches)}")
        return None
    return matches[0].groupdict() if matches else None


def _long(group: dict, keys) -> dict:
    out = {}
    for key in keys:
        if key not in group:
            continue
        value = group[key]
        try:
            out[key] = int(value)
        except (TypeError, ValueError):
            out[key] = float(value)
    return out


def parse_case_stdout(stdout: str) -> dict:
    """Parse ONE example_qwen4 run. Problems are collected, never patched over."""
    text = normalize_newlines(stdout)
    problems: list[str] = []
    parsed: dict = {"problems": problems}

    checkpoint = _one(_PATTERNS["checkpoint"], text, "checkpoint", problems)
    if checkpoint is not None:
        parsed["checkpoint"] = {
            "path": checkpoint["path"],
            "layers": int(checkpoint["layers"]),
            "experts": int(checkpoint["experts"]),
            "experts_top": int(checkpoint["experts_top"]),
            "vocab": int(checkpoint["vocab"]),
            "mtp_weights": int(checkpoint["mtp_weights"]),
        }
    weights_source = _optional_one(
        _PATTERNS["mtp_weights"], text, "mtp weights", problems)
    if weights_source is not None:
        parsed["mtp_weights_source"] = (
            "external" if weights_source["source"].startswith("external") else "bundled")

    backend = _one(_PATTERNS["backend"], text, "backend", problems)
    if backend is not None:
        parsed["backend"] = dict(backend)

    engine = _one(_PATTERNS["engine"], text, "engine", problems)
    if engine is not None:
        parsed["engine"] = {
            "startup_ms": float(engine["startup"]),
            "jit_ms": float(engine["jit"]),
            "max_context": int(engine["max_context"]),
            "chunk": int(engine["chunk"]),
            "wave_experts": int(engine["wave_experts"]),
            "mtp": int(engine["mtp"]),
        }

    prompt = _one(_PATTERNS["prompt"], text, "prompt", problems)
    if prompt is not None:
        try:
            prompt_text = unescape_cli_text(prompt["prompt"])
            parsed["prompt"] = {
                "text": prompt_text,
                "effort": prompt["effort"],
                "tokens": int(prompt["tokens"]),
            }
        except DriverError as error:
            problems.append(f"prompt line: {error}")

    tokens_line = _one(_PATTERNS["tokens"], text, "TOKENS", problems)
    parsed["tokens_line_present"] = tokens_line is not None
    if tokens_line is not None:
        raw = tokens_line["tokens"].strip()
        try:
            parsed["tokens"] = [int(part) for part in raw.split(",")] if raw else []
        except ValueError:
            problems.append(f"TOKENS line is not an integer list: {raw!r}")

    text_line = _one(_PATTERNS["text"], text, "TEXT", problems)
    if text_line is not None:
        try:
            parsed["text"] = unescape_cli_text(text_line["text"])
        except DriverError as error:
            problems.append(f"TEXT line: {error}")
    text_failed = _optional_one(
        _PATTERNS["text_failed"], text, "TEXT decode failure", problems)
    if text_failed is not None:
        parsed["text_failure"] = text_failed["message"]

    generated = _one(_PATTERNS["generated"], text, "generated", problems)
    if generated is not None:
        parsed["generated"] = {
            "tokens": int(generated["tokens"]),
            "ms": float(generated["ms"]),
            "tok_s": float(generated["tok_s"]),
        }

    mtp = _optional_one(_PATTERNS["mtp"], text, "MTP", problems)
    if mtp is not None:
        parsed["mtp"] = _long(mtp, (
            "rounds", "drafted", "accepted", "emitted", "full_accept",
            "rollback_rounds"))
        parsed["mtp"]["accept_rate"] = float(mtp["accept_rate"])
        parsed["mtp"]["tokens_per_round"] = float(mtp["tokens_per_round"])

    mtp_timing = _optional_one(
        _PATTERNS["mtp_timing"], text, "MTP timing", problems)
    if mtp_timing is not None:
        parsed["mtp_timing"] = {
            "draft_ms": float(mtp_timing["draft_ms"]),
            "verify_ms": float(mtp_timing["verify_ms"]),
            "rollback_ms": float(mtp_timing["rollback_ms"]),
        }

    memory = _one(_PATTERNS["memory"], text, "memory", problems)
    if memory is not None:
        parsed["memory"] = {key: float(memory[key]) for key in _MEMORY_FIELDS}
    memory_host = _optional_one(_PATTERNS["memory_host"], text, "memory_host", problems)
    if memory_host is not None:
        parsed["memory_host"] = {key: float(memory_host[key]) for key in _MEMORY_HOST_FIELDS}
    elif "memory_host:" in text:
        # A malformed/absent-value memory_host line must not be silently
        # ignored as "older capture without the line".
        parsed["memory_host_malformed"] = True
        problems.append("malformed 'memory_host:' line")
    return parsed


# ---------------------------------------------------------------------------
# Per-case validation
# ---------------------------------------------------------------------------


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _add(checks: list[dict], name: str, ok: bool, detail: str) -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})


def _check_generated(parsed: dict, expectation: CaseExpectation) -> tuple[bool, str]:
    generated = parsed.get("generated")
    tokens = parsed.get("tokens")
    if generated is None:
        return False, "missing 'generated N tokens in ... tok/s' line"
    n = generated["tokens"]
    ms = generated["ms"]
    tok_s = generated["tok_s"]
    if not isinstance(tokens, list) or not tokens:
        return False, "no TOKENS list to cross-check against"
    if any(not _finite(v) for v in (ms, tok_s)):
        return False, f"non-finite timing: ms={ms} tok_s={tok_s}"
    if ms <= 0.0:
        return False, f"non-positive generation time {ms} ms"
    if tok_s < 0.0:
        return False, f"negative throughput {tok_s} tok/s"
    if n != len(tokens):
        return False, f"CLI reports {n} generated tokens but TOKENS has {len(tokens)}"
    expected_tok_s = 1000.0 * n / ms
    # The CLI prints 0.1 ms / 0.1 tok/s; for sub-100 ms runs that rounding
    # dominates, so the consistency cross-check only applies to real model runs.
    if ms >= 100.0:
        tolerance = max(0.5, 0.02 * expected_tok_s)
        if abs(tok_s - expected_tok_s) > tolerance:
            return False, (f"tok/s {tok_s} inconsistent with {n} tokens / {ms} ms "
                           f"({expected_tok_s:.2f} expected, tol {tolerance:.2f})")
        return True, (f"{n} tokens in {ms} ms, {tok_s} tok/s "
                      f"(matches {expected_tok_s:.2f} tok/s)")
    return True, f"{n} tokens in {ms} ms, {tok_s} tok/s (timing rounding dominates)"


def _check_memory(parsed: dict, expectation: CaseExpectation) -> tuple[bool, str]:
    memory = parsed.get("memory")
    if memory is None:
        return False, "missing 'memory:' line"
    bad = [key for key in _MEMORY_FIELDS if not _finite(memory.get(key))]
    if bad:
        return False, f"non-finite memory fields: {bad}"
    negative = [key for key in _MEMORY_FIELDS if memory[key] < 0.0]
    if negative:
        return False, f"negative memory fields: {negative}"
    if memory["total"] <= 0.0:
        return False, f"vram_total is {memory['total']} MiB"
    components = sum(memory[key] for key in _MEMORY_COMPONENTS)
    tolerance = 0.05 * len(_MEMORY_COMPONENTS) + 0.25
    if components > memory["total"] + tolerance:
        return False, (f"printed components sum to {components:.1f} MiB > "
                       f"vram_total {memory['total']:.1f} MiB")
    if expectation.mode == "mtp" and memory["mtp_state"] <= 0.0:
        return False, "MTP is enabled but mtp_state is 0 MiB"
    if expectation.mode == "baseline" and memory["mtp_state"] != 0.0:
        return False, (f"baseline (Rule 3) must allocate zero MTP state, "
                       f"got {memory['mtp_state']} MiB")
    memory_host = parsed.get("memory_host")
    if memory_host is not None:
        bad = [key for key in _MEMORY_HOST_FIELDS if not _finite(memory_host.get(key))]
        if bad:
            return False, f"non-finite memory_host fields: {bad}"
        negative = [key for key in _MEMORY_HOST_FIELDS if memory_host[key] < 0.0]
        if negative:
            return False, f"negative memory_host fields: {negative}"
    elif parsed.get("memory_host_malformed"):
        return False, "malformed 'memory_host:' line"
    return True, (f"vram_total={memory['total']} MiB, "
                  f"mtp_state={memory['mtp_state']} MiB, "
                  f"host_table={memory['host_table']} MiB")


def _check_mtp_stats(parsed: dict, expectation: CaseExpectation,
                     tokens) -> tuple[bool, str]:
    mtp = parsed.get("mtp")
    if mtp is None:
        return False, "missing 'MTP:' line although --mtp was requested"
    rounds = mtp["rounds"]
    drafted = mtp["drafted"]
    accepted = mtp["accepted"]
    emitted = mtp["emitted"]
    full = mtp["full_accept"]
    rollbacks = mtp["rollback_rounds"]
    for key in ("rounds", "drafted", "accepted", "emitted", "full_accept",
                "rollback_rounds"):
        if mtp[key] < 0:
            return False, f"negative MTP counter {key}={mtp[key]}"
    if not _finite(mtp["accept_rate"]) or not _finite(mtp["tokens_per_round"]):
        return False, "non-finite MTP rate"
    if rounds <= 0:
        return False, f"MTP rounds={rounds}"
    # K = min(draft_depth, room) and the degraded K==0 path are legitimate near
    # context exhaustion; our configuration (prompt + max_tokens + K well inside
    # max_context) can never reach them, so full depth is required there.
    prompt_tokens = 0
    if parsed.get("prompt"):
        prompt_tokens = parsed["prompt"]["tokens"]
    elif expectation.prompt_tokens is not None:
        prompt_tokens = expectation.prompt_tokens
    full_depth = (prompt_tokens + expectation.max_tokens +
                  expectation.draft_depth < expectation.max_context)
    if full_depth:
        if drafted % rounds != 0:
            return False, (f"drafted={drafted} is not draft_depth x rounds "
                           f"(rounds={rounds})")
        per_round = drafted // rounds
        if per_round != expectation.draft_depth:
            return False, (f"drafted/rounds={per_round} != draft_depth "
                           f"{expectation.draft_depth} although the context "
                           f"budget guarantees room for every draft")
    elif drafted > expectation.draft_depth * rounds:
        return False, (f"drafted={drafted} > draft_depth {expectation.draft_depth} "
                       f"x rounds {rounds}")
    if emitted != accepted + rounds:
        return False, (f"emitted={emitted} != accepted {accepted} + rounds {rounds}")
    if accepted > drafted:
        return False, f"accepted={accepted} > drafted={drafted}"
    if full_depth:
        if full + rollbacks != rounds:
            return False, f"full_accept {full} + rollback {rollbacks} != rounds {rounds}"
    elif full + rollbacks > rounds:
        return False, f"full_accept {full} + rollback {rollbacks} > rounds {rounds}"
    expected_rate = 100.0 * accepted / drafted if drafted else 0.0
    if abs(mtp["accept_rate"] - expected_rate) > 0.06:
        return False, (f"accept_rate {mtp['accept_rate']}% does not match "
                       f"accepted/drafted = {expected_rate:.2f}%")
    expected_tpr = emitted / rounds
    if abs(mtp["tokens_per_round"] - expected_tpr) > 0.006:
        return False, (f"tokens/round {mtp['tokens_per_round']} does not match "
                       f"emitted/rounds = {expected_tpr:.4f}")
    timing = parsed.get("mtp_timing")
    if timing is None:
        return False, "missing 'MTP timing:' line"
    for key, value in timing.items():
        if not _finite(value) or value < 0.0:
            return False, f"non-finite/negative MTP timing {key}={value}"
    if isinstance(tokens, list) and tokens:
        if len(tokens) - 1 > emitted:
            return False, (f"generated {len(tokens)} tokens but MTP emitted only "
                           f"{emitted}")
    if expectation.mode == "mtp" and parsed.get("mtp_weights_source") is None:
        return False, "missing 'mtp weights:' line"
    if expectation.mtp_file_source is not None:
        actual_source = parsed.get("mtp_weights_source")
        if actual_source != expectation.mtp_file_source:
            return False, (f"mtp weights source is {actual_source!r}, expected "
                           f"{expectation.mtp_file_source!r}")
    return True, (f"rounds={rounds} drafted={drafted} accepted={accepted} "
                  f"emitted={emitted} rate={mtp['accept_rate']}% "
                  f"tokens/round={mtp['tokens_per_round']}")


def validate_case(expectation: CaseExpectation, parsed: dict, *,
                  returncode, timed_out: bool) -> list[dict]:
    """All per-case checks. Pure: depends only on the parsed log and argv facts."""
    checks: list[dict] = []
    problems = parsed.get("problems") or []
    _add(checks, "cli_output", not problems,
         "all expected lines present exactly once" if not problems
         else "; ".join(problems))
    _add(checks, "exit_status", returncode == 0 and not timed_out,
         f"timed out after the configured timeout (return code {returncode})"
         if timed_out else f"return code {returncode}")

    tokens = parsed.get("tokens")
    tokens_ok = isinstance(tokens, list) and len(tokens) > 0
    _add(checks, "tokens", tokens_ok,
         f"{len(tokens)} token ids" if tokens_ok else "TOKENS line missing or empty")
    if tokens_ok:
        _add(checks, "token_budget", len(tokens) <= expectation.max_tokens,
             f"{len(tokens)} <= --max-tokens {expectation.max_tokens}")
    else:
        _add(checks, "token_budget", False, "no token ids to bound")

    text_ok = parsed.get("text") is not None and not parsed.get("text_failure")
    if parsed.get("text_failure"):
        _add(checks, "text", False, f"decode failed: {parsed['text_failure']}")
    elif parsed.get("text") is None:
        _add(checks, "text", False, "missing TEXT line")
    else:
        _add(checks, "text", True, f"{len(parsed['text'])} characters decoded")

    ok, detail = _check_generated(parsed, expectation)
    _add(checks, "generated_stats", ok, detail)
    ok, detail = _check_memory(parsed, expectation)
    _add(checks, "memory_stats", ok, detail)

    backend = parsed.get("backend")
    if backend is None:
        _add(checks, "backend_config", False, "missing 'backend:' line")
    else:
        fields = {
            "backend": (backend.get("backend"), expectation.backend),
            "kernel": (backend.get("kernel"), expectation.kernel_mode),
            "ngram": (backend.get("ngram"), expectation.ngram_mode),
            "weights": (backend.get("weights"), expectation.weight_format),
            "ple": (backend.get("ple"), expectation.ple_format),
        }
        wrong = {key: pair for key, pair in fields.items() if pair[0] != pair[1]}
        _add(checks, "backend_config", not wrong,
             f"backend={backend.get('backend')} kernel={backend.get('kernel')} "
             f"ngram={backend.get('ngram')} weights={backend.get('weights')} "
             f"ple={backend.get('ple')}" if not wrong
             else f"backend line disagrees with the requested configuration: "
                  f"{ {k: v for k, v in wrong.items()} }")

    engine = parsed.get("engine")
    if engine is None:
        _add(checks, "engine_config", False, "missing 'engine:' line")
    else:
        problems_engine = []
        if engine["max_context"] != expectation.max_context:
            problems_engine.append(
                f"max_context={engine['max_context']} != {expectation.max_context}")
        expected_mtp = 1 if expectation.mode == "mtp" else 0
        if engine["mtp"] != expected_mtp:
            problems_engine.append(
                f"engine mtp={engine['mtp']} != {expected_mtp}")
        if engine["chunk"] <= 0:
            problems_engine.append(f"chunk={engine['chunk']}")
        if engine["wave_experts"] <= 0:
            problems_engine.append(f"wave_experts={engine['wave_experts']}")
        for key in ("startup_ms", "jit_ms"):
            if not _finite(engine[key]) or engine[key] < 0.0:
                problems_engine.append(f"{key}={engine[key]}")
        _add(checks, "engine_config", not problems_engine,
             f"max_context={engine['max_context']} chunk={engine['chunk']} "
             f"wave_experts={engine['wave_experts']} mtp={engine['mtp']} "
             f"startup={engine['startup_ms']}ms jit={engine['jit_ms']}ms"
             if not problems_engine else "; ".join(problems_engine))

    checkpoint = parsed.get("checkpoint")
    if checkpoint is None:
        _add(checks, "checkpoint_config", False, "missing 'checkpoint:' line")
    else:
        problems_checkpoint = []
        if checkpoint["layers"] <= 0 or checkpoint["experts"] <= 0 or \
                checkpoint["vocab"] <= 0:
            problems_checkpoint.append(
                f"implausible geometry {checkpoint}")
        expected_mtp_weights = 1 if expectation.mode == "mtp" else None
        if expected_mtp_weights is not None and \
                checkpoint["mtp_weights"] != expected_mtp_weights:
            problems_checkpoint.append(
                f"MTP enabled but checkpoint reports mtp_weights="
                f"{checkpoint['mtp_weights']} (no MTP weights loaded)")
        _add(checks, "checkpoint_config", not problems_checkpoint,
             f"layers={checkpoint['layers']} experts={checkpoint['experts']} "
             f"vocab={checkpoint['vocab']} mtp_weights={checkpoint['mtp_weights']}"
             if not problems_checkpoint else "; ".join(problems_checkpoint))

    prompt = parsed.get("prompt")
    if prompt is None:
        _add(checks, "prompt_config", False, "missing or malformed 'prompt:' line")
    else:
        problems_prompt = []
        if prompt["text"] != expectation.prompt:
            problems_prompt.append(
                f"prompt text {prompt['text']!r} != {expectation.prompt!r}")
        if prompt["effort"] != expectation.reasoning_effort:
            problems_prompt.append(
                f"effort {prompt['effort']!r} != {expectation.reasoning_effort!r}")
        if prompt["tokens"] <= 0:
            problems_prompt.append(f"prompt token count {prompt['tokens']}")
        if expectation.prompt_tokens is not None and \
                prompt["tokens"] != expectation.prompt_tokens:
            problems_prompt.append(
                f"prompt tokens {prompt['tokens']} != golden "
                f"{expectation.prompt_tokens}")
        if expectation.prompt_tokens is not None and \
                prompt["tokens"] + expectation.max_tokens > expectation.max_context:
            problems_prompt.append(
                f"prompt {prompt['tokens']} + max-tokens {expectation.max_tokens} "
                f"> max-context {expectation.max_context}")
        _add(checks, "prompt_config", not problems_prompt,
             f"prompt={prompt['text']!r} effort={prompt['effort']} "
             f"tokens={prompt['tokens']} (golden expectation "
             f"{expectation.prompt_tokens})" if not problems_prompt
             else "; ".join(problems_prompt))

    if isinstance(tokens, list) and tokens and parsed.get("checkpoint"):
        vocab = parsed["checkpoint"]["vocab"]
        outside = [token for token in tokens if token < 0 or token >= vocab]
        _add(checks, "token_ids", not outside,
             f"{len(tokens)} ids inside vocab {vocab}" if not outside
             else f"ids outside vocab {vocab}: {outside[:8]}")
    else:
        _add(checks, "token_ids", False,
             "no token ids or no checkpoint geometry to bound them")

    if expectation.mode == "mtp":
        ok, detail = _check_mtp_stats(parsed, expectation, tokens)
        _add(checks, "mtp_stats", ok, detail)
    else:
        mtp_line = parsed.get("mtp")
        _add(checks, "mtp_isolation", mtp_line is None,
             "no MTP statistics on the disabled path" if mtp_line is None
             else "unexpected 'MTP:' line in a --no-mtp run")
    return checks


def checks_passed(checks: list[dict]) -> bool:
    return bool(checks) and all(check["ok"] for check in checks)


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def compare_sequences(name: str, kind: str, expected, actual, *,
                      expected_label: str = "expected",
                      actual_label: str = "actual") -> dict:
    expected_list = list(expected)
    actual_list = list(actual)
    if expected_list == actual_list:
        return {"name": name, "kind": kind, "ok": True,
                "detail": f"{len(expected_list)} identical token ids",
                "expected": expected_list, "actual": actual_list,
                "truncated": False}
    index = None
    for i, (e, a) in enumerate(zip(expected_list, actual_list)):
        if e != a:
            index = i
            break
    if index is None:
        detail = (f"length mismatch: {expected_label} has {len(expected_list)}, "
                  f"{actual_label} has {len(actual_list)} (common prefix identical)")
    else:
        detail = (f"first mismatch at index {index}: {expected_label} "
                  f"{expected_list[index]} != {actual_label} {actual_list[index]} "
                  f"(lengths {len(expected_list)} vs {len(actual_list)})")
    return {"name": name, "kind": kind, "ok": False, "detail": detail,
            "expected": expected_list, "actual": actual_list,
            "truncated": False}


def compare_mtp_to_baseline(name: str, baseline, mtp, *, max_tokens: int) -> dict:
    """MTP ids must equal the baseline. Truncation is allowed ONLY for a CLI
    overshoot (more ids than the requested --max-tokens) that keeps the baseline
    as an exact prefix; every other length difference is a real failure."""
    baseline_list = list(baseline)
    mtp_list = list(mtp)
    if baseline_list == mtp_list:
        return {"name": name, "kind": "mtp_equivalence", "ok": True,
                "detail": f"{len(baseline_list)} identical token ids",
                "expected": baseline_list, "actual": mtp_list,
                "truncated": False, "effective_actual": mtp_list}
    if len(mtp_list) > len(baseline_list) and \
            mtp_list[:len(baseline_list)] == baseline_list and \
            len(mtp_list) > max_tokens:
        overshoot = len(mtp_list) - max_tokens
        return {"name": name, "kind": "mtp_equivalence", "ok": True,
                "detail": (f"CLI overshoot of {overshoot} ids beyond --max-tokens "
                           f"{max_tokens}; baseline is an exact prefix, truncated "
                           f"to {len(baseline_list)}"),
                "expected": baseline_list, "actual": mtp_list,
                "truncated": True, "effective_actual": baseline_list}
    index = None
    for i, (e, a) in enumerate(zip(baseline_list, mtp_list)):
        if e != a:
            index = i
            break
    if index is not None:
        detail = (f"first mismatch at index {index}: baseline {baseline_list[index]} "
                  f"!= mtp {mtp_list[index]} (lengths {len(baseline_list)} vs "
                  f"{len(mtp_list)})")
    elif len(mtp_list) < len(baseline_list):
        detail = (f"MTP emitted {len(mtp_list)} ids, shorter than the baseline's "
                  f"{len(baseline_list)} (prefix identical; real length mismatch)")
    else:
        detail = (f"MTP emitted {len(mtp_list)} ids, longer than the baseline's "
                  f"{len(baseline_list)} without a --max-tokens overshoot "
                  f"(budget {max_tokens}); real length mismatch")
    return {"name": name, "kind": "mtp_equivalence", "ok": False, "detail": detail,
            "expected": baseline_list, "actual": mtp_list,
            "truncated": False, "effective_actual": mtp_list}


def compare_across_backends(name: str, runs: dict[str, list[int]]) -> dict | None:
    """All backends of one (format, mode) must produce identical ids."""
    ordered = list(runs.items())
    if len(ordered) < 2:
        return None
    reference_backend, reference = ordered[0]
    lists = {backend: list(tokens) for backend, tokens in ordered}
    for backend, tokens in ordered[1:]:
        if tokens != reference:
            index = None
            for i, (e, a) in enumerate(zip(reference, tokens)):
                if e != a:
                    index = i
                    break
            if index is not None:
                detail = (f"{backend} differs from {reference_backend} at index "
                          f"{index}: {reference[index]} != {tokens[index]} "
                          f"(lengths {len(reference)} vs {len(tokens)})")
            else:
                detail = (f"{backend} length {len(tokens)} != {reference_backend} "
                          f"length {len(reference)}")
            return {"name": name, "kind": "cross_backend", "ok": False,
                    "detail": detail, "runs": lists,
                    "expected": lists[reference_backend], "actual": tokens,
                    "truncated": False}
    return {"name": name, "kind": "cross_backend", "ok": True,
            "detail": (f"{len(ordered)} backends identical "
                       f"({', '.join(b for b, _ in ordered)})"),
            "runs": lists, "expected": lists[reference_backend],
            "actual": lists[ordered[-1][0]], "truncated": False}


def compare_texts(name: str, baseline_text: str, mtp_text: str) -> dict:
    if baseline_text == mtp_text:
        return {"name": name, "kind": "text_equivalence", "ok": True,
                "detail": f"{len(baseline_text)} identical characters",
                "expected": baseline_text, "actual": mtp_text, "truncated": False}
    return {"name": name, "kind": "text_equivalence", "ok": False,
            "detail": "detokenized TEXT differs although the token ids matched",
            "expected": baseline_text, "actual": mtp_text, "truncated": False}


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------


def preflight_checks(exe: Path, model_dir: Path, cases: list[CaseSpec],
                     golden_resolution: GoldenResolution,
                     bf16_resolution: Bf16GoldenResolution,
                     xmake: str, build: bool) -> list[dict]:
    checks: list[dict] = []

    def add(name, ok, detail, required, source=None):
        check = {"name": name, "ok": bool(ok), "detail": detail,
                 "required": bool(required)}
        if source is not None:
            check["source"] = source
        checks.append(check)

    add("executable", exe.is_file(), str(exe), True)
    variants = sorted({spec.variant for spec in cases})
    for fmt in variants:
        variant = VARIANTS[fmt]
        model = resolve_model_path(model_dir, variant)
        add(f"model:{fmt}", model.is_file(), str(model), True)
        needs_mtp = any(spec.variant == fmt and spec.mode == "mtp" for spec in cases)
        mtp_path = resolve_mtp_path(model_dir, variant)
        if needs_mtp and mtp_path is not None:
            add(f"mtp:{fmt}", mtp_path.is_file(), str(mtp_path), True)
    needs_golden = any(spec.variant == "q8" and spec.mode == "baseline"
                       for spec in cases)
    if needs_golden:
        if golden_resolution.source == "invalid":
            add("golden:q8", False,
                golden_resolution.error or "invalid golden reference", True,
                source="invalid")
        else:
            record = golden_resolution.golden
            if record is None:
                add("golden:q8", False, "no golden record", True,
                    source="invalid")
            elif golden_resolution.source == "built-in":
                add("golden:q8", True,
                    f"BUILT-IN corrected golden record (external file missing: "
                    f"{golden_resolution.path}); "
                    f"{len(record['prompt_ids'])} prompt ids ending "
                    f"{record['prompt_tail']}, "
                    f"{len(record['tokens'])} token ids", True,
                    source="built-in")
            else:
                add("golden:q8", True, str(golden_resolution.path), True,
                    source="file")
    elif golden_resolution.source == "invalid":
        # No Q8 numerical gate in this subset, but never silently ignore a
        # corrupt golden file. Non-required: it must not fail a BF16-only run.
        add("golden:q8", False,
            golden_resolution.error or "invalid golden reference", False,
            source="invalid")
    needs_bf16_gate = any(spec.variant == "bf16" and spec.mode == "baseline"
                          for spec in cases)
    if needs_bf16_gate:
        if bf16_resolution.source == "invalid":
            add("golden:bf16", False,
                bf16_resolution.error or "invalid BF16 golden reference", True,
                source="invalid")
        elif bf16_resolution.source == "built-in":
            add("golden:bf16", True, bf16_resolution.note or
                "built-in llama.cpp BF16 golden", True, source="built-in")
        else:
            add("golden:bf16", True,
                f"{bf16_resolution.path} (validated == built-in llama.cpp "
                f"BF16 golden)", True, source="file")
    elif any(spec.variant == "bf16" for spec in cases) and \
            bf16_resolution.source == "invalid":
        # No BF16 baseline gate in this subset; surface corruption as info.
        add("golden:bf16", False,
            bf16_resolution.error or "invalid BF16 golden reference", False,
            source="invalid")
    if build:
        # Accept both a PATH lookup and an explicit path to the executable.
        located = shutil.which(xmake)
        if located is None and Path(xmake).is_file():
            located = str(Path(xmake).resolve())
        add("xmake", located is not None, str(located or xmake), True)
    return checks


def _blocked_reason(checks: list[dict], spec: CaseSpec) -> str | None:
    for check in checks:
        if check["ok"] or not check["required"]:
            continue
        name = check["name"]
        if name == "executable" or name in ("model:" + spec.variant,):
            return f"{name}: {check['detail']}"
        if name == "mtp:" + spec.variant and spec.mode == "mtp":
            return f"{name}: {check['detail']}"
    return None


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _decode(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", errors="replace", newline="\n") as handle:
        handle.write(text)


def run_process(argv: list[str], cwd: Path, case_dir: Path,
                timeout: float) -> dict:
    """Run ONE child, preserving raw stdout/stderr. subprocess.run kills only the
    direct child it started when the timeout expires; nothing else is touched."""
    case_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = case_dir / "stdout.log"
    stderr_path = case_dir / "stderr.log"
    started = time.monotonic()
    timed_out = False
    launch_error = None
    returncode = None
    try:
        with stdout_path.open("wb") as out, stderr_path.open("wb") as err:
            completed = subprocess.run(
                [str(a) for a in argv], cwd=str(cwd), stdout=out, stderr=err,
                stdin=subprocess.DEVNULL, timeout=timeout, check=False)
        returncode = completed.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
    except OSError as error:
        launch_error = str(error)
    duration_s = time.monotonic() - started
    stdout = _decode(stdout_path)
    stderr = _decode(stderr_path)
    combined = [
        f"case dir: {case_dir}",
        f"cwd: {cwd}",
        f"command: {argv_to_string(argv)}",
        f"timeout: {timeout:g} s",
        f"returncode: {returncode}",
        f"timed_out: {timed_out}",
        f"duration_s: {duration_s:.3f}",
        "",
        "===== stdout =====",
        stdout,
        "===== stderr =====",
        stderr,
    ]
    if launch_error:
        combined.insert(6, f"launch_error: {launch_error}")
    _write_text(case_dir / "case.log", "\n".join(combined) + "\n")
    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "launch_error": launch_error,
        "duration_s": duration_s,
        "stdout_text": stdout,
        "stderr_text": stderr,
        "artifacts": {
            "dir": str(case_dir),
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "case_log": str(case_dir / "case.log"),
            "meta": str(case_dir / "meta.json"),
        },
    }


def execute_plan(cases: list[CaseSpec], *, repo: Path, exe: Path,
                 model_dir: Path, generation: GenerationConfig,
                 golden: dict | None, preflight: list[dict], out_dir: Path,
                 timeout: float, fail_fast: bool) -> tuple[list[dict], bool]:
    """Sequential execution: at most ONE child process exists at any time.
    Returns (records, interrupted); an interrupt keeps the completed records."""
    results: list[dict] = []
    interrupted = False
    try:
        _execute_cases(
            cases, repo=repo, exe=exe, model_dir=model_dir,
            generation=generation, golden=golden, preflight=preflight,
            out_dir=out_dir, timeout=timeout, fail_fast=fail_fast,
            results=results)
    except KeyboardInterrupt:
        interrupted = True
    return results, interrupted


def _execute_cases(cases: list[CaseSpec], *, repo: Path, exe: Path,
                   model_dir: Path, generation: GenerationConfig,
                   golden: dict | None, preflight: list[dict], out_dir: Path,
                   timeout: float, fail_fast: bool,
                   results: list[dict]) -> None:
    for spec in cases:
        variant = VARIANTS[spec.variant]
        argv = build_case_argv(exe, model_dir, spec, variant, generation)
        case_dir = out_dir / "cases" / spec.directory_name
        record = {
            "id": spec.case_id,
            "index": spec.index,
            "backend": spec.backend,
            "format": spec.variant,
            "mode": spec.mode,
            "model": str(resolve_model_path(model_dir, variant)),
            "mtp_file": (str(resolve_mtp_path(model_dir, variant))
                         if spec.mode == "mtp" and variant.mtp_filename else None),
            "argv": [str(a) for a in argv],
            "command": argv_to_string(argv),
            "cwd": str(repo),
            "expected": dataclass_as_dict(
                expectation_for(spec, variant, generation, golden)),
        }
        blocked = _blocked_reason(preflight, spec)
        if blocked is not None:
            record.update({
                "artifacts": None, "returncode": None, "duration_s": 0.0,
                "timed_out": False, "launched": False,
                "error": f"preflight blocked: {blocked}",
                "parsed": {}, "tokens": None, "text": None,
                "checks": [{
                    "name": "preflight", "ok": False,
                    "detail": f"case not launched: {blocked}"}],
                "passed": False,
            })
            results.append(record)
            _print_case(record)
            if fail_fast:
                break
            continue

        print(f"[run ] {spec.case_id}\n       {record['command']}", flush=True)
        run = run_process(argv, repo, case_dir, timeout)
        parsed = parse_case_stdout(run["stdout_text"])
        checks = validate_case(
            expectation_for(spec, variant, generation, golden), parsed,
            returncode=run["returncode"], timed_out=run["timed_out"])
        record.update({
            "artifacts": run["artifacts"],
            "returncode": run["returncode"],
            "duration_s": round(run["duration_s"], 3),
            "timed_out": run["timed_out"],
            "launched": True,
            "error": run["launch_error"],
            "parsed": parsed,
            "tokens": parsed.get("tokens"),
            "text": parsed.get("text"),
            "stderr_tail": _tail(run["stderr_text"]),
            "checks": checks,
            "passed": checks_passed(checks) and run["launch_error"] is None,
        })
        meta = {key: record[key] for key in (
            "id", "backend", "format", "mode", "model", "mtp_file", "argv",
            "command", "returncode", "duration_s", "timed_out", "launched",
            "error", "tokens", "text", "checks", "passed")}
        _write_text(case_dir / "meta.json",
                    json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        results.append(record)
        _print_case(record)
        if fail_fast and not record["passed"]:
            break


def _tail(text: str, lines: int = 20) -> str:
    rows = text.splitlines()
    return "\n".join(rows[-lines:])


def _print_case(record: dict) -> None:
    failures = [c for c in record["checks"] if not c["ok"]]
    status = "PASS" if record["passed"] else "FAIL"
    print(f"[{status}] {record['id']} rc={record['returncode']} "
          f"{record['duration_s']:.1f}s tokens={len(record.get('tokens') or [])}",
          flush=True)
    for check in failures:
        print(f"       - {check['name']}: {check['detail']}", flush=True)


def dataclass_as_dict(instance) -> dict:
    return dict(instance.__dict__)


# ---------------------------------------------------------------------------
# Comparisons over completed cases
# ---------------------------------------------------------------------------


def build_comparisons(cases: list[CaseSpec], results: list[dict], *,
                      golden: dict | None, bf16_tokens: list[int] | None,
                      max_tokens: int,
                      bf16_source: str = "built-in",
                      bf16_error: str | None = None) -> tuple[list[dict], list[dict]]:
    """Return (comparisons, notes). A note explains a comparison that does not
    apply to the selected subset (never silently reported as a pass)."""
    by_id = {record["id"]: record for record in results}
    comparisons: list[dict] = []
    notes: list[dict] = []

    def tokens_of(spec_id: str):
        record = by_id.get(spec_id)
        if record is None:
            return None
        tokens = record.get("tokens")
        return tokens if isinstance(tokens, list) and tokens else None

    # 1. Q8 baseline vs the corrected external llama.cpp golden.
    for backend in _axes(cases, "backend"):
        spec_id = f"{backend}-q8-baseline"
        if spec_id not in by_id:
            continue
        tokens = tokens_of(spec_id)
        if tokens is None:
            comparisons.append({
                "name": f"golden.q8.{backend}.baseline", "kind": "external_golden",
                "ok": False, "detail": f"{spec_id} produced no tokens",
                "expected": None, "actual": None, "truncated": False})
        elif golden is None:
            comparisons.append({
                "name": f"golden.q8.{backend}.baseline", "kind": "external_golden",
                "ok": False,
                "detail": "no corrected golden reference could be loaded",
                "expected": None, "actual": tokens, "truncated": False})
        else:
            comparisons.append(compare_sequences(
                f"golden.q8.{backend}.baseline", "external_golden",
                golden["tokens"], tokens,
                expected_label="llama.cpp golden", actual_label="example_qwen4"))
    if golden is not None and not any(
            spec.variant == "q8" and spec.mode == "baseline" for spec in cases) \
            and any(spec.variant == "q8" for spec in cases):
        notes.append({
            "name": "golden.q8",
            "reason": "the Q8 baseline was not selected, so the external "
                      "llama.cpp golden gate did not run"})

    # 2. MTP == non-MTP baseline (per backend+format; both directions recorded).
    for spec in cases:
        if spec.mode != "mtp":
            continue
        baseline_id = f"{spec.backend}-{spec.variant}-baseline"
        if baseline_id not in by_id:
            notes.append({
                "name": f"mtp_vs_baseline.{spec.backend}.{spec.variant}",
                "reason": f"{baseline_id} was not selected/run"})
            continue
        baseline_tokens = tokens_of(baseline_id)
        mtp_tokens = tokens_of(spec.case_id)
        name = f"mtp_vs_baseline.{spec.backend}.{spec.variant}"
        if baseline_tokens is None or mtp_tokens is None:
            comparisons.append({
                "name": name, "kind": "mtp_equivalence", "ok": False,
                "detail": f"missing tokens ({baseline_id}, {spec.case_id})",
                "expected": baseline_tokens, "actual": mtp_tokens,
                "truncated": False})
        else:
            comparisons.append(compare_mtp_to_baseline(
                name, baseline_tokens, mtp_tokens, max_tokens=max_tokens))

    # 3. MTP TEXT equals baseline TEXT (a derived consistency signal; the token
    #    comparison above is the normative one).
    for spec in cases:
        if spec.mode != "mtp":
            continue
        baseline_id = f"{spec.backend}-{spec.variant}-baseline"
        baseline = by_id.get(baseline_id)
        mtp = by_id.get(spec.case_id)
        if baseline is None or mtp is None:
            continue
        baseline_text = baseline.get("text")
        mtp_text = mtp.get("text")
        if baseline_text is None or mtp_text is None:
            if tokens_of(baseline_id) and tokens_of(spec.case_id):
                comparisons.append({
                    "name": f"text.{spec.backend}.{spec.variant}",
                    "kind": "text_equivalence", "ok": False,
                    "detail": "missing TEXT for a token-identical pair",
                    "expected": baseline_text, "actual": mtp_text,
                    "truncated": False})
            continue
        comparisons.append(compare_texts(
            f"text.{spec.backend}.{spec.variant}", baseline_text, mtp_text))

    # 4. Cross-backend identity within one format+mode. Cases truncated by the
    #    allowed CLI overshoot compare on their effective (baseline) sequence.
    effective = {c["name"]: c.get("effective_actual")
                 for c in comparisons if c["kind"] == "mtp_equivalence"}
    for fmt in _axes(cases, "variant"):
        for mode in _axes(cases, "mode"):
            raw_runs: dict[str, list[int]] = {}
            effective_runs: dict[str, list[int]] = {}
            skipped = []
            for spec in cases:
                if spec.variant != fmt or spec.mode != mode:
                    continue
                tokens = tokens_of(spec.case_id)
                if tokens is None:
                    skipped.append(spec.case_id)
                    continue
                raw_runs[spec.backend] = tokens
                if mode == "mtp":
                    tokens = effective.get(
                        f"mtp_vs_baseline.{spec.backend}.{spec.variant}", tokens)
                effective_runs[spec.backend] = tokens
            name = f"cross_backend.{fmt}.{mode}"
            if skipped:
                comparisons.append({
                    "name": name, "kind": "cross_backend", "ok": False,
                    "detail": f"missing tokens from {skipped}", "runs": raw_runs,
                    "expected": None, "actual": None, "truncated": False})
                continue
            comparison = compare_across_backends(name, effective_runs)
            if comparison is None:
                notes.append({
                    "name": name,
                    "reason": "fewer than two backends selected for this "
                              "format+mode"})
            else:
                comparison["runs"] = raw_runs
                # Identical effective ids, but different RAW lengths means an
                # allowed per-case CLI overshoot; surface it instead of hiding it.
                raw_lengths = {backend: len(tokens)
                               for backend, tokens in raw_runs.items()}
                if len(set(raw_lengths.values())) > 1:
                    comparison["truncated"] = True
                    comparison["detail"] += (f"; raw lengths differ only by the "
                                             f"allowed CLI overshoot: "
                                             f"{raw_lengths}")
                comparisons.append(comparison)

    # 5. BF16 baseline vs the independent llama.cpp BF16 golden (built-in by
    #    default; a --bf16-golden override is accepted only when it equals it).
    for backend in _axes(cases, "backend"):
        spec_id = f"{backend}-bf16-baseline"
        if spec_id not in by_id:
            continue
        tokens = tokens_of(spec_id)
        name = f"golden.bf16.{backend}.baseline"
        kind = ("builtin_golden" if bf16_source == "built-in"
                else "external_golden")
        if bf16_tokens is None:
            comparisons.append({
                "name": name, "kind": "external_golden", "ok": False,
                "detail": ("no valid BF16 golden reference: " +
                           (bf16_error or "invalid")),
                "expected": None, "actual": tokens, "truncated": False})
        elif tokens is None:
            comparisons.append({
                "name": name, "kind": kind, "ok": False,
                "detail": f"{spec_id} produced no tokens",
                "expected": list(bf16_tokens), "actual": None,
                "truncated": False})
        else:
            comparisons.append(compare_sequences(
                name, kind, bf16_tokens, tokens,
                expected_label="llama.cpp BF16 golden",
                actual_label="example_qwen4"))
    if not comparisons:
        notes.append({
            "name": "comparisons",
            "reason": "no comparison applies to this selected subset; only the "
                      "per-case configuration/stat checks ran"})
    return comparisons, notes


def _axes(cases: list[CaseSpec], axis: str) -> list[str]:
    values: list[str] = []
    for spec in cases:
        value = getattr(spec, axis)
        if value not in values:
            values.append(value)
    return values


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def gate_labels(formats, modes, bf16_golden: Path | None,
                golden_source: str = "file",
                bf16_source: str = "built-in") -> dict:
    if golden_source == "built-in":
        q8_label = ("golden: corrected llama.cpp 16-id sequence (BUILT-IN "
                    "fallback; external JSON missing)")
    elif golden_source == "file":
        q8_label = "external_golden: corrected llama.cpp (16 ids)"
    else:
        q8_label = "external_golden: UNAVAILABLE (no valid golden reference)"
    if bf16_source == "built-in":
        bf16_label = ("built-in llama.cpp BF16 golden (origin/master "
                      "5f44d5c8e, CPU BF16, same 20-id wrapper prompt, 16 ids)")
        bf16_mtp_gate = "the built-in llama.cpp BF16 golden"
    elif bf16_source == "file":
        bf16_label = (f"external_golden: {bf16_golden} (validated == built-in "
                      f"llama.cpp BF16 golden)")
        bf16_mtp_gate = "the validated external BF16 golden"
    else:
        bf16_label = ("UNAVAILABLE (--bf16-golden invalid/mismatched; "
                      "failing closed)")
        bf16_mtp_gate = "an unavailable BF16 golden"
    labels = {
        "q8.baseline": q8_label,
        "q8.mtp": "internal: MTP==baseline + cross-backend identity",
        "bf16.baseline": bf16_label,
        "bf16.mtp": ("internal: MTP==baseline + cross-backend identity "
                     f"(baseline gated by {bf16_mtp_gate})"),
    }
    selected_formats = set(formats)
    selected_modes = set(modes)
    return {key: value for key, value in labels.items()
            if key.split(".")[0] in selected_formats
            and key.split(".")[1] in selected_modes}


def assemble_summary(*, arguments: dict, cases: list[CaseSpec],
                     results: list[dict], comparisons: list[dict],
                     notes: list[dict], preflight: list[dict],
                     golden: dict | None, build: dict | None,
                     out_dir: Path, summary_path: Path, started_iso: str,
                     duration_s: float, interrupted: bool = False,
                     golden_resolution: GoldenResolution | None = None,
                     bf16_resolution: Bf16GoldenResolution | None = None) -> dict:
    cases_passed = sum(1 for record in results if record["passed"])
    comparisons_passed = sum(1 for c in comparisons if c["ok"])
    preflight_failed = [c for c in preflight if c["required"] and not c["ok"]]
    build_ok = build is None or build.get("returncode") == 0
    passed = (not interrupted
              and not preflight_failed
              and build_ok
              and len(results) == len(cases)
              and cases_passed == len(cases)
              and comparisons_passed == len(comparisons))
    golden_source = (golden_resolution.source if golden_resolution is not None
                     else (golden["source"] if golden else "invalid"))
    external_path = (str(golden_resolution.path)
                     if golden_resolution is not None
                     else (golden["path"] if golden else None))
    golden_note = (golden_resolution.note
                   if golden_resolution is not None else None)
    bf16_source = (bf16_resolution.source if bf16_resolution is not None
                   else "invalid")
    bf16_path = (str(bf16_resolution.path)
                 if bf16_resolution is not None and bf16_resolution.path
                 else None)
    bf16_record = None if bf16_resolution is None else {
        "source": bf16_resolution.source,
        "path": ("<built-in>" if bf16_resolution.source == "built-in"
                 else bf16_path),
        "external_path": bf16_path,
        "tokens": bf16_resolution.tokens,
        "note": bf16_resolution.note,
        "error": bf16_resolution.error,
        "provenance": dict(GOLDEN_BF16_PROVENANCE),
    }
    return {
        "schema": 1,
        "driver": "scripts/test_qwen4_real_inference.py",
        "generated_at_utc": started_iso,
        "duration_s": round(duration_s, 1),
        "interrupted": interrupted,
        "arguments": arguments,
        "paths": {
            "repo": arguments["repo"],
            "out_dir": str(out_dir),
            "summary": str(summary_path),
            "golden": external_path,
            "golden_record": None if golden is None else golden["path"],
            "bf16_golden": bf16_path,
            "bf16_golden_record": (None if bf16_record is None
                                   else bf16_record["path"]),
        },
        "golden": None if golden is None else {
            "source": golden["source"],
            "path": golden["path"],
            "external_path": external_path,
            "note": golden_note,
            "tokens": golden["tokens"],
            "prompt_tokens": len(golden["prompt_ids"]),
            "prompt_tail": golden["prompt_tail"],
            "user_prompt": golden["user_prompt"],
            "reasoning_effort": golden["reasoning_effort"],
            "generation": golden["generation"],
        },
        "bf16_golden": bf16_record,
        "gate_labels": gate_labels(
            _axes(cases, "variant"), _axes(cases, "mode"),
            Path(arguments["bf16_golden"])
            if arguments.get("bf16_golden") else None,
            golden_source, bf16_source),
        "preflight": preflight,
        "build": build,
        "plan": [{"id": spec.case_id, "index": spec.index,
                  "backend": spec.backend, "format": spec.variant,
                  "mode": spec.mode} for spec in cases],
        "cases": results,
        "comparisons": comparisons,
        "notes": notes,
        "totals": {
            "planned_cases": len(cases),
            "cases": len(results),
            "cases_passed": cases_passed,
            "comparisons": len(comparisons),
            "comparisons_passed": comparisons_passed,
            "required_preflight_failures": len(preflight_failed),
        },
        "passed": bool(passed),
    }


def write_summary(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    _write_text(temporary, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def run_build(xmake: str, target: str, jobs: int | None, timeout: float,
              out_dir: Path, repo: Path) -> dict:
    argv = [xmake, "build"]
    if jobs is not None:
        argv += ["-j", str(jobs)]
    argv.append(target)
    log_path = out_dir / "build.log"
    print(f"[build] {argv_to_string(argv)}", flush=True)
    started = time.monotonic()
    timed_out = False
    returncode = None
    error = None
    try:
        with log_path.open("wb") as log:
            completed = subprocess.run(
                argv, cwd=str(repo), stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, timeout=timeout, check=False)
        returncode = completed.returncode
        print(f"[build] exit {returncode} in {time.monotonic() - started:.1f}s",
              flush=True)
    except subprocess.TimeoutExpired:
        timed_out = True
        print(f"[build] exceeded {timeout:g}s", flush=True)
    except OSError as exc:
        error = str(exc)
        print(f"[build] cannot launch {xmake!r}: {exc}", flush=True)
    return {
        "argv": argv,
        "command": argv_to_string(argv),
        "cwd": str(repo),
        "returncode": returncode,
        "timed_out": timed_out,
        "error": error,
        "duration_s": round(time.monotonic() - started, 1),
        "log": str(log_path),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def default_exe_path(repo: Path) -> Path:
    if os.name == "nt":
        return repo / "build" / "windows" / "x64" / "release" / "example_qwen4.exe"
    if sys.platform == "darwin":
        return repo / "build" / "macosx" / "arm64" / "release" / "example_qwen4"
    return repo / "build" / "linux" / "x86_64" / "release" / "example_qwen4"


def _dedupe(values) -> list[str]:
    out: list[str] = []
    for value in values:
        if value not in out:
            out.append(value)
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=str(REPO_ROOT),
                        help="repository root (default: %(default)s)")
    parser.add_argument("--exe", default=None,
                        help="example_qwen4 executable (default: the xmake "
                             "release output under --repo)")
    parser.add_argument("--model-dir", default=None,
                        help="directory with the GGUF shard sets "
                             "(default: <repo>/data/models)")
    parser.add_argument("--golden", default=None,
                        help="corrected llama.cpp golden JSON "
                             f"(default: <repo>/{GOLDEN_RELATIVE})")
    parser.add_argument("--bf16-golden", default=None,
                        help="BF16 expected-token file that overrides the location "
                             "of the built-in llama.cpp BF16 golden ([ids], "
                             "{\"tokens\": [...]} or "
                             "{\"golden\": {\"tokens\": [...]}}); it must parse "
                             "and equal the built-in 16 ids exactly")
    parser.add_argument("--backend", action="append", choices=BACKENDS,
                        help="backend to run; repeatable, default: all of "
                             "dx,vk,cuda (explicit, no auto-pick)")
    parser.add_argument("--format", action="append", choices=FORMATS,
                        help="model variant to run; repeatable, default: bf16,q8")
    parser.add_argument("--mode", action="append", choices=MODES,
                        help="mode to run; repeatable, default: baseline,mtp")
    parser.add_argument("--skip-mtp", action="store_true",
                        help="alias for --mode baseline (non-MTP matrix only)")
    parser.add_argument("--only", default=None,
                        help="substring filter on '<backend>-<format>-<mode>'")
    parser.add_argument("--out-dir", default=None,
                        help="artifact directory (default: "
                             "<repo>/.kimix_cache/qwen4_real_inference/<UTC>)")
    parser.add_argument("--summary", default=None,
                        help="summary JSON path (default: <out-dir>/summary.json)")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT,
                        choices=REASONING_EFFORTS)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                        help="0.0 = greedy argmax (the golden configuration)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--draft-depth", type=int, default=DEFAULT_DRAFT_DEPTH)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                        help="per-case timeout in seconds (default: %(default)s)")
    parser.add_argument("--build", action="store_true",
                        help="run 'xmake build example_qwen4' before the cases")
    parser.add_argument("--xmake", default="xmake", help="xmake executable")
    parser.add_argument("--build-jobs", type=int, default=None,
                        help="pass -j N to xmake (default: xmake's own default)")
    parser.add_argument("--build-timeout", type=float,
                        default=DEFAULT_BUILD_TIMEOUT_S)
    parser.add_argument("--fail-fast", action="store_true",
                        help="stop after the first failing case")
    parser.add_argument("--list", action="store_true",
                        help="print the plan and exit (no GPU, no model load)")
    args = parser.parse_args(argv)

    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if args.temperature < 0.0:
        parser.error("--temperature must be non-negative")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.draft_depth <= 0:
        parser.error("--draft-depth must be positive")
    if args.max_context <= 0:
        parser.error("--max-context must be positive")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.build_jobs is not None and args.build_jobs <= 0:
        parser.error("--build-jobs must be positive")
    if args.skip_mtp and args.mode:
        parser.error("--skip-mtp conflicts with --mode")
    return args


def _resolve_options(args):
    repo = Path(args.repo).resolve()
    exe = Path(args.exe).resolve() if args.exe else default_exe_path(repo).resolve()
    model_dir = (Path(args.model_dir).resolve() if args.model_dir
                 else (repo / "data" / "models").resolve())
    golden_path = (Path(args.golden).resolve() if args.golden
                   else (repo / GOLDEN_RELATIVE).resolve())
    bf16_golden = Path(args.bf16_golden).resolve() if args.bf16_golden else None
    backends = _dedupe(args.backend) if args.backend else list(BACKENDS)
    formats = _dedupe(args.format) if args.format else list(FORMATS)
    modes = (["baseline"] if args.skip_mtp
             else (_dedupe(args.mode) if args.mode else list(MODES)))
    generation = GenerationConfig(
        prompt=args.prompt,
        reasoning_effort=args.reasoning_effort,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
        draft_depth=args.draft_depth,
        max_context=args.max_context)
    return repo, exe, model_dir, golden_path, bf16_golden, backends, formats, \
        modes, generation


def print_plan(plan: list[CaseSpec], *, repo: Path, exe: Path, model_dir: Path,
               golden_path: Path, bf16_golden: Path | None,
               generation: GenerationConfig, build: bool, xmake: str,
               build_jobs: int | None) -> None:
    print(f"repo:      {repo}")
    state = "ok" if exe.is_file() else "missing"
    print(f"exe:       {exe}  [{state}]")
    print(f"model dir: {model_dir}")
    resolution = resolve_golden(golden_path)
    if resolution.source == "built-in":
        record = resolution.golden
        print(f"golden:    {golden_path}  [missing -> BUILT-IN validated "
              f"corrected golden: {len(record['prompt_ids'])} prompt ids ending "
              f"{record['prompt_tail']}, {len(record['tokens'])} token ids]")
    elif resolution.source == "invalid":
        print(f"golden:    {golden_path}  [invalid -> the Q8 gate would fail: "
              f"{resolution.error}]")
    else:
        record = resolution.golden
        print(f"golden:    {golden_path}  [ok: {len(record['prompt_ids'])} prompt "
              f"ids ending {record['prompt_tail']}, "
              f"{len(record['tokens'])} golden ids]")
    bf16_resolution = resolve_bf16_golden(bf16_golden)
    if bf16_resolution.source == "built-in":
        print(f"bf16 gold: <built-in>  [built-in llama.cpp BF16 golden: "
              f"{len(bf16_resolution.tokens)} ids (origin/master "
              f"{GOLDEN_BF16_PROVENANCE['llama_cpp_commit']}, CPU BF16, "
              f"same 20-id wrapper prompt)]")
    elif bf16_resolution.source == "file":
        print(f"bf16 gold: {bf16_resolution.path}  [ok: "
              f"{len(bf16_resolution.tokens)} ids, validated == built-in "
              f"llama.cpp BF16 golden]")
    else:
        print(f"bf16 gold: {bf16_resolution.path}  [invalid -> the BF16 gate "
              f"would fail: {bf16_resolution.error}]")
    print(f"matrix:    backends={','.join(_axes(plan, 'backend'))} "
          f"formats={','.join(_axes(plan, 'variant'))} "
          f"modes={','.join(_axes(plan, 'mode'))}")
    print(f"generate:  prompt={generation.prompt!r} "
          f"effort={generation.reasoning_effort} "
          f"temperature={_format_float(generation.temperature)} "
          f"seed={generation.seed} max_tokens={generation.max_tokens} "
          f"max_context={generation.max_context} "
          f"draft_depth={generation.draft_depth}")
    if build:
        argv = [xmake, "build"]
        if build_jobs is not None:
            argv += ["-j", str(build_jobs)]
        argv.append("example_qwen4")
        print(f"build:     would run {argv_to_string(argv)}")
    print(f"cases:     {len(plan)} (strictly sequential, one process at a time)")
    print()
    header = f"{'#':>2}  {'case id':24s} {'model':44s} mtp file"
    print(header)
    print("-" * len(header))
    for spec in plan:
        variant = VARIANTS[spec.variant]
        model = resolve_model_path(model_dir, variant).name
        mtp = "-"
        if spec.mode == "mtp" and variant.mtp_filename:
            mtp = variant.mtp_filename
        print(f"{spec.index:2d}  {spec.case_id:24s} {model:44s} {mtp}")
    print()
    for spec in plan:
        variant = VARIANTS[spec.variant]
        print(f"[{spec.index:02d}] {spec.case_id}")
        print("     " + argv_to_string(build_case_argv(
            exe, model_dir, spec, variant, generation)))


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        (repo, exe, model_dir, golden_path, bf16_golden, backends, formats,
         modes, generation) = _resolve_options(args)
        plan = plan_cases(backends, formats, modes)
    except DriverError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.only:
        needle = args.only.lower()
        plan = [spec for spec in plan if needle in spec.case_id.lower()]
        if not plan:
            print(f"error: --only {args.only!r} matched no case", file=sys.stderr)
            return 2

    if args.list:
        print_plan(plan, repo=repo, exe=exe, model_dir=model_dir,
                   golden_path=golden_path, bf16_golden=bf16_golden,
                   generation=generation, build=args.build, xmake=args.xmake,
                   build_jobs=args.build_jobs)
        return 0

    started_iso = datetime.datetime.now(datetime.timezone.utc).replace(
        microsecond=0).isoformat()
    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
    else:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
        out_dir = repo / ".kimix_cache" / "qwen4_real_inference" / stamp
        if out_dir.exists():
            out_dir = out_dir.with_name(f"{stamp}-{os.getpid()}")
    summary_path = (Path(args.summary).resolve() if args.summary
                    else out_dir / "summary.json")
    arguments = {
        "exe": str(exe),
        "repo": str(repo),
        "model_dir": str(model_dir),
        "golden": str(golden_path),
        "bf16_golden": None if bf16_golden is None else str(bf16_golden),
        "backends": backends,
        "formats": formats,
        "modes": modes,
        "only": args.only,
        "generation": dataclass_as_dict(generation),
        "timeout_s": args.timeout,
        "build": args.build,
        "xmake": args.xmake,
        "build_jobs": args.build_jobs,
        "out_dir": str(out_dir),
        "summary": str(summary_path),
        "fail_fast": args.fail_fast,
    }

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        print(f"error: cannot create artifact directory {out_dir}: {error}",
              file=sys.stderr)
        return 2

    golden_resolution = resolve_golden(golden_path)
    golden = golden_resolution.golden
    arguments["golden_source"] = golden_resolution.source
    bf16_resolution = resolve_bf16_golden(bf16_golden)
    arguments["bf16_golden_source"] = bf16_resolution.source

    started = time.monotonic()
    build_record = None
    interrupted = False
    results: list[dict] = []
    comparisons: list[dict] = []
    notes: list[dict] = []
    preflight: list[dict] = []
    try:
        if args.build:
            build_record = run_build(args.xmake, "example_qwen4", args.build_jobs,
                                     args.build_timeout, out_dir, repo)
            if build_record["returncode"] != 0:
                print("error: xmake build failed; no inference case was launched",
                      file=sys.stderr)
        # Preflight AFTER the build: a clean tree has no executable until xmake
        # produced it, and the model/executable checks must describe reality.
        preflight = preflight_checks(exe, model_dir, plan, golden_resolution,
                                     bf16_resolution, args.xmake, args.build)
        print("preflight:", flush=True)
        for check in preflight:
            if check["ok"]:
                state = "ok "
            elif check.get("source") == "invalid":
                state = "INVALID"
            else:
                state = "MISSING" if check["required"] else "info"
            print(f"  [{state}] {check['name']}: {check['detail']}", flush=True)
        if build_record is None or build_record["returncode"] == 0:
            results, run_interrupted = execute_plan(
                plan, repo=repo, exe=exe, model_dir=model_dir,
                generation=generation, golden=golden, preflight=preflight,
                out_dir=out_dir, timeout=args.timeout,
                fail_fast=args.fail_fast)
            interrupted = interrupted or run_interrupted
            if not interrupted:
                comparisons, notes = build_comparisons(
                    plan, results, golden=golden,
                    bf16_tokens=bf16_resolution.tokens,
                    max_tokens=generation.max_tokens,
                    bf16_source=bf16_resolution.source,
                    bf16_error=bf16_resolution.error)
                if "q8" in _axes(plan, "variant"):
                    if golden_resolution.source == "built-in":
                        notes.append({"name": "golden.q8",
                                      "reason": golden_resolution.note})
                    elif golden_resolution.source == "invalid":
                        needs_q8_gate = any(
                            spec.variant == "q8" and spec.mode == "baseline"
                            for spec in plan)
                        reason = ("external golden is invalid; failing closed: "
                                  if needs_q8_gate else
                                  "external golden is invalid and was not used "
                                  "(no Q8 baseline in this subset): ")
                        notes.append({
                            "name": "golden.q8",
                            "reason": reason + (golden_resolution.error or
                                                "unknown error")})
                if "bf16" in _axes(plan, "variant"):
                    if bf16_resolution.source == "built-in":
                        notes.append({"name": "golden.bf16",
                                      "reason": bf16_resolution.note})
                    elif bf16_resolution.source == "invalid":
                        notes.append({
                            "name": "golden.bf16",
                            "reason": ("external BF16 golden is invalid; "
                                       "failing closed: " +
                                       (bf16_resolution.error or
                                        "unknown error"))})
    except KeyboardInterrupt:
        interrupted = True
        print("\ninterrupted: waiting child killed, writing partial summary",
              file=sys.stderr)
    duration_s = time.monotonic() - started

    summary = assemble_summary(
        arguments=arguments, cases=plan, results=results,
        comparisons=comparisons, notes=notes, preflight=preflight,
        golden=golden, build=build_record, out_dir=out_dir,
        summary_path=summary_path, started_iso=started_iso,
        duration_s=duration_s, interrupted=interrupted,
        golden_resolution=golden_resolution,
        bf16_resolution=bf16_resolution)
    if build_record is not None and build_record["returncode"] != 0:
        summary["passed"] = False
    try:
        write_summary(summary_path, summary)
        print(f"summary json: {summary_path}", flush=True)
    except OSError as error:
        print(f"error: cannot write summary {summary_path}: {error}",
              file=sys.stderr)
        return 2

    totals = summary["totals"]
    print()
    for comparison in comparisons:
        print(f"[{'PASS' if comparison['ok'] else 'FAIL'}] {comparison['name']}: "
              f"{comparison['detail']}", flush=True)
    for note in notes:
        print(f"[note] {note['name']}: {note['reason']}", flush=True)
    print()
    for key, label in sorted(summary["gate_labels"].items()):
        print(f"gate {key}: {label}")
    print(f"totals: cases {totals['cases_passed']}/{totals['cases']} passed, "
          f"comparisons {totals['comparisons_passed']}/{totals['comparisons']} "
          f"passed, required preflight failures "
          f"{totals['required_preflight_failures']}")
    print(f"result: {'PASS' if summary['passed'] else 'FAIL'}")
    if interrupted:
        return 130
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())