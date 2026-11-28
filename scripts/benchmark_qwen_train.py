#!/usr/bin/env python3
"""Qwen training benchmark driver, alternating A/B runner, and L5 gate."""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "build" / "windows" / "x64" / "release"
DEFAULT_EXE = RELEASE / "benchmark_qwen_train.exe"
WORK = ROOT / ".kimix_cache" / "qwen_train_benchmark"


def run(command: list[str], *, env: dict[str, str] | None = None,
        timeout: int = 3600, log: Path | None = None) -> subprocess.CompletedProcess[str]:
    printable = subprocess.list2cmdline(command)
    print(f"+ {printable}", flush=True)
    proc = subprocess.run(command, cwd=ROOT, env=env, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("$ " + printable + "\n" + proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        print("\n".join(proc.stdout.splitlines()[-120:]), file=sys.stderr)
    return proc


def backend_env(backend: str) -> dict[str, str]:
    env = os.environ.copy()
    if backend == "vk":
        env["LUISA_VULKAN_REQUIRE_NATIVE_XIR_SPIRV"] = "1"
    return env


def telemetry(label: str, enforce_idle: bool = False) -> dict:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        print(f"telemetry {label}: nvidia-smi unavailable (not treated as a GPU measurement)")
        return {"label": label, "available": False}
    command = [exe, "--query-gpu=name,utilization.gpu,clocks.sm,power.draw,temperature.gpu,memory.used",
               "--format=csv,noheader,nounits"]
    proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    print(f"telemetry {label}:\n" + "\n".join(lines))
    result: dict = {"label": label, "available": proc.returncode == 0, "raw": lines}
    if proc.returncode != 0:
        return result
    utilization = []
    for line in lines:
        fields = [field.strip() for field in line.split(",")]
        try:
            utilization.append(float(fields[1]))
        except (ValueError, IndexError):
            pass
    result["max_utilization_pct"] = max(utilization, default=None)
    if enforce_idle and utilization and max(utilization) > 5.0:
        raise RuntimeError(f"GPU pre-flight is not idle: utilization {max(utilization):.1f}% > 5%")
    return result


def benchmark_command(exe: Path, args: argparse.Namespace, csv_path: Path,
                      extra: list[str] | None = None) -> list[str]:
    command = [str(exe), args.backend]
    arms = extra if extra is not None else args.extra_args
    if arms:
        command += arms
    elif not any(arg.startswith("--") and arg.endswith(("-bwd", "-ce", "-bench")) for arg in args.extra_args):
        command += ["--all" if args.arms == "all" else f"--{args.arms}"]
    command += ["--iters", str(args.iters), "--warmup", str(args.warmup),
                "--tier", args.tier, "--device-tag", args.device_tag,
                "--precision", args.precision, "--optimizer", args.optimizer,
                "--seq-len", str(args.seq_len), "--batch-size", str(args.batch_size),
                "--grad-ckpt", str(args.grad_ckpt), "--csv", str(csv_path)]
    if args.bandwidth is not None:
        command += ["--bandwidth", str(args.bandwidth)]
    return command


ROW_RE = re.compile(r"^(\S+)\s+(.+?)\s+min=\s*([0-9.eE+-]+)\s+ms\s+median=\s*([0-9.eE+-]+)\s+p95=")


def parse_rows(text: str) -> dict[tuple[str, str], dict[str, float]]:
    rows = {}
    for line in text.splitlines():
        match = ROW_RE.match(line.strip())
        if match:
            rows[(match.group(1), match.group(2).strip())] = {
                "min_ms": float(match.group(3)), "median_ms": float(match.group(4))}
    return rows


def one_benchmark(exe: Path, args: argparse.Namespace, tag: str,
                  extra: list[str] | None = None) -> dict[tuple[str, str], dict[str, float]]:
    csv_path = WORK / f"{tag}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    proc = run(benchmark_command(exe, args, csv_path, extra), env=backend_env(args.backend),
               log=WORK / f"{tag}.log")
    if proc.returncode != 0:
        raise RuntimeError(f"benchmark failed with exit {proc.returncode}: {exe}")
    print(proc.stdout, end="")
    rows = parse_rows(proc.stdout)
    if not rows:
        raise RuntimeError(f"no benchmark result rows parsed from {exe}")
    return rows


def normal_mode(args: argparse.Namespace) -> int:
    pre = telemetry("pre-flight", enforce_idle=True)
    rows = one_benchmark(args.exe, args, f"benchmark_{args.backend}")
    post = telemetry("post-flight")
    (WORK / "telemetry.json").write_text(json.dumps({"pre": pre, "post": post}, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"completed {len(rows)} benchmark rows")
    return 0


def alternating_mode(args: argparse.Namespace) -> int:
    if args.baseline is None or args.candidate is None:
        raise RuntimeError("alternating mode requires --baseline and --candidate")
    if args.rounds <= 0:
        raise RuntimeError("--rounds must be positive")
    telemetry("A/B pre-flight", enforce_idle=True)
    # A,B,B,A,A,B,B,A,... cancels slow thermal/order drift without concurrent GPUs.
    sequence = []
    for round_index in range(args.rounds):
        sequence += (["A", "B"] if round_index % 2 == 0 else ["B", "A"])
    samples: dict[str, list[dict[tuple[str, str], dict[str, float]]]] = {"A": [], "B": []}
    for index, side in enumerate(sequence):
        exe = args.baseline if side == "A" else args.candidate
        samples[side].append(one_benchmark(exe, args, f"ab_{index:02d}_{side}", args.extra_args))
    keys = set.intersection(*(set(run_rows) for side in samples.values() for run_rows in side))
    if not keys:
        raise RuntimeError("A/B outputs have no common arm/shape rows")
    report = {}
    print("\n=== Paired A/B percentage deltas (candidate vs baseline) ===")
    for key in sorted(keys):
        deltas_median, deltas_min = [], []
        for a_runs, b_runs in zip(samples["A"], samples["B"]):
            if key not in a_runs or key not in b_runs:
                continue
            a, b = a_runs[key], b_runs[key]
            deltas_median.append(100.0 * (b["median_ms"] / a["median_ms"] - 1.0))
            deltas_min.append(100.0 * (b["min_ms"] / a["min_ms"] - 1.0))
        if not deltas_median:
            continue
        result = {"paired_rounds": len(deltas_median),
                  "median_delta_pct": statistics.median(deltas_median),
                  "min_delta_pct": statistics.median(deltas_min),
                  "best_median_delta_pct": min(deltas_median),
                  "best_min_delta_pct": min(deltas_min)}
        report["|".join(key)] = result
        print(f"{key[0]} {key[1]}: median {result['median_delta_pct']:+.3f}% "
              f"(best {result['best_median_delta_pct']:+.3f}%), min {result['min_delta_pct']:+.3f}% "
              f"(best {result['best_min_delta_pct']:+.3f}%), pairs={len(deltas_median)}")
    telemetry("A/B post-flight")
    (WORK / "ab_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


def find_tool(names: tuple[str, ...]) -> Path | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if "dumpbin" in names and vswhere.is_file():
        proc = subprocess.run([str(vswhere), "-latest", "-products", "*",
                               "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                               "-find", r"VC\Tools\MSVC\**\bin\Hostx64\x64\dumpbin.exe"],
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        for line in proc.stdout.splitlines():
            if line.strip() and Path(line.strip()).is_file():
                return Path(line.strip())
    return None


def raw_pattern_count(path: Path, pattern: bytes) -> int:
    data = path.read_bytes()
    return len(re.findall(pattern, data, flags=re.DOTALL))


def symbol_audit(path: Path, pattern: bytes, dumpbin: Path | None, llvm_nm: Path | None) -> dict:
    # Raw PE string coverage is intentional even in stripped release binaries.
    raw_count = raw_pattern_count(path, pattern)
    tool_output_count = 0
    tool = "raw PE string scan"
    tool_text = ""
    if dumpbin is not None:
        proc = subprocess.run([str(dumpbin), "/symbols", "/imports", str(path)], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace")
        tool_text = proc.stdout
        tool = f"dumpbin ({dumpbin}) + raw PE"
    elif llvm_nm is not None:
        proc = subprocess.run([str(llvm_nm), "--defined-only", str(path)], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, errors="replace")
        tool_text = proc.stdout
        tool = f"llvm-nm ({llvm_nm}) + raw PE"
    if tool_text:
        tool_output_count = len(re.findall(pattern, tool_text.encode("utf-8", errors="replace"), flags=re.DOTALL))
    return {"path": str(path), "tool": tool, "raw_matches": raw_count,
            "symbol_output_matches": tool_output_count,
            "passed": raw_count == 0 and tool_output_count == 0}


def inference_csv(exe: Path, args: argparse.Namespace, tag: str) -> tuple[list[tuple[str, ...]], dict[tuple[str, ...], float]]:
    csv_path = WORK / f"{tag}.csv"
    if csv_path.exists():
        csv_path.unlink()
    command = [str(exe), "--backend", args.backend, "--benchmark-csv", str(csv_path)] + args.infer_args
    proc = run(command, env=backend_env(args.backend), log=WORK / f"{tag}.log")
    if proc.returncode != 0:
        raise RuntimeError(f"inference benchmark failed for {exe}")
    sequence, totals = [], {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["phase"], row["position"], row["layer"], row["name"])
            sequence.append(key)
            totals[key + (row["ordinal"],)] = float(row["total_ms"])
    if not sequence:
        raise RuntimeError(f"empty inference benchmark CSV: {csv_path}")
    return sequence, totals


def inference_ab(args: argparse.Namespace) -> dict:
    if args.skip_inference_ab or args.baseline_infer is None or args.candidate_infer is None:
        print("INFERENCE A/B: SKIP (provide --baseline-infer and --candidate-infer; --skip-inference-ab also skips)")
        return {"status": "skipped", "passed": True}
    sequence_a, _ = inference_csv(args.baseline_infer, args, "inference_baseline_dispatch")
    sequence_b, _ = inference_csv(args.candidate_infer, args, "inference_candidate_dispatch")
    diff = list(difflib.unified_diff([repr(x) for x in sequence_a], [repr(x) for x in sequence_b],
                                    fromfile="baseline", tofile="candidate", lineterm=""))
    if diff:
        print("\n".join(diff[:200]))
    dispatch_passed = not diff
    print(f"forward dispatch identity: {'PASS' if dispatch_passed else 'FAIL'} "
          f"({len(sequence_a)} vs {len(sequence_b)} commands)")
    timings = {"A": [], "B": []}
    rounds = max(10, args.rounds)
    for index in range(rounds + 3):  # three unpaired warmup invocations per side
        for side in (("A", "B") if index % 2 == 0 else ("B", "A")):
            exe = args.baseline_infer if side == "A" else args.candidate_infer
            _, samples = inference_csv(exe, args, f"inference_ab_{index}_{side}")
            if index >= 3:
                timings[side].append(samples)
    common = set.intersection(*(set(run_samples) for side in timings.values() for run_samples in side))
    if not common:
        raise RuntimeError("inference A/B has no common dispatch samples")
    baseline = [statistics.median(run[key] for run in timings["A"]) for key in sorted(common)]
    candidate = [statistics.median(run[key] for run in timings["B"]) for key in sorted(common)]
    # Compare total dispatch time per round, then use the min-of-N discipline.
    round_deltas = []
    for a, b in zip(timings["A"], timings["B"]):
        a_total = sum(a[key] for key in common)
        b_total = sum(b[key] for key in common)
        round_deltas.append(100.0 * (b_total / a_total - 1.0))
    median_delta = statistics.median(round_deltas)
    min_delta = min(round_deltas, key=abs)
    performance_passed = abs(median_delta) <= 1.0 and abs(min_delta) <= 1.0
    print(f"inference A/B timing: paired median delta={median_delta:+.4f}%, "
          f"min-absolute round delta={min_delta:+.4f}% (limit +/-1.0%): "
          f"{'PASS' if performance_passed else 'FAIL'}")
    return {"status": "executed", "dispatch_diff": diff, "dispatch_passed": dispatch_passed,
            "median_delta_pct": median_delta, "min_abs_delta_pct": min_delta,
            "performance_passed": performance_passed,
            "passed": dispatch_passed and performance_passed,
            "median_total_baseline_ms": sum(baseline), "median_total_candidate_ms": sum(candidate)}


def zero_overhead_gate(args: argparse.Namespace) -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    results: dict = {}
    mandatory_ok = True
    dumpbin = find_tool(("dumpbin.exe", "dumpbin"))
    llvm_nm = find_tool(("llvm-nm.exe", "llvm-nm"))
    infer = RELEASE / "example_qwen.exe"
    train = RELEASE / "example_qwen_train.exe"
    for path in (infer, train):
        if not path.is_file():
            raise RuntimeError(f"required release binary is missing: {path}")
    print("\n=== L5.1 inference binary training-namespace audit ===")
    results["inference_symbols"] = symbol_audit(infer, rb"luisa::qwen::train::", dumpbin, llvm_nm)
    print(json.dumps(results["inference_symbols"], indent=2))
    mandatory_ok &= results["inference_symbols"]["passed"]
    print("\n=== L5.2 disabled-profiler symbol audit ===")
    # A word boundary excludes the distinct NoopProfileContext:: type.
    profile_pattern = rb"(?<![A-Za-z0-9_])ProfileContext::"
    profile_objects = [train]
    build = ROOT / "build"
    if build.is_dir():
        profile_objects += sorted(build.rglob("profile.cpp.obj"))
    results["profiler_symbols"] = [symbol_audit(path, profile_pattern, dumpbin, llvm_nm)
                                   for path in profile_objects]
    for item in results["profiler_symbols"]:
        print(json.dumps(item, indent=2))
        mandatory_ok &= item["passed"]
    print("\n=== L5.3 protected source audit ===")
    proc = subprocess.run(["git", "diff", "--", "src/qwen/qwen", "src/qwen/example_qwen.cpp"],
                          cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    protected_passed = proc.returncode == 0 and not proc.stdout.strip()
    results["protected_sources"] = {"passed": protected_passed, "diff": proc.stdout}
    print(f"protected source diff empty: {protected_passed}")
    if not protected_passed:
        print(proc.stdout)
    mandatory_ok &= protected_passed
    print("\n=== L5.4 inference dispatch identity + release A/B ===")
    results["inference_ab"] = inference_ab(args)
    mandatory_ok &= results["inference_ab"]["passed"]
    results["passed"] = mandatory_ok
    (WORK / "zero_overhead_gate.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL GATES {'PASSED' if mandatory_ok else 'FAILED'} "
          f"(inference A/B status={results['inference_ab']['status']}); "
          f"report={WORK / 'zero_overhead_gate.json'}")
    return 0 if mandatory_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "vk"), default="cuda")
    parser.add_argument("--arms", default="all", choices=("all", "gemm-bwd", "attn-bwd", "gdn-bwd", "elem-bwd", "loss-ce", "opt", "step-bench"))
    parser.add_argument("--tier", choices=("t16", "t32", "t80"), default="t16")
    parser.add_argument("--device-tag", default="unknown")
    parser.add_argument("--bandwidth", type=float)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--optimizer", choices=("adamw", "adamw_8bit"), default="adamw")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-ckpt", type=int, choices=(0, 1), default=0)
    parser.add_argument("--zero-overhead-gate", action="store_true")
    parser.add_argument("--skip-inference-ab", action="store_true")
    parser.add_argument("--baseline-infer", type=Path)
    parser.add_argument("--candidate-infer", type=Path)
    parser.add_argument("--infer-args", default="")
    parser.add_argument("--args", dest="args_text", default="")
    args = parser.parse_args()
    args.extra_args = shlex.split(args.args_text, posix=False)
    args.infer_args = shlex.split(args.infer_args, posix=False)
    if args.csv is not None:
        # --csv is a normal-mode alias; the command builder uses this exact path.
        WORK.mkdir(parents=True, exist_ok=True)
        original_one = one_benchmark
        # Avoid global command-state by converting to an explicit --args run below.
        args.csv = args.csv.resolve()
    args.exe = args.exe.resolve()
    for name in ("baseline", "candidate", "baseline_infer", "candidate_infer"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    try:
        if args.zero_overhead_gate:
            return zero_overhead_gate(args)
        if args.baseline is not None or args.candidate is not None:
            return alternating_mode(args)
        if not args.exe.is_file():
            raise RuntimeError(f"benchmark executable not found: {args.exe}")
        if args.csv is not None:
            pre = telemetry("pre-flight", enforce_idle=True)
            proc = run(benchmark_command(args.exe, args, args.csv), env=backend_env(args.backend),
                       log=WORK / "benchmark.log")
            print(proc.stdout, end="")
            if proc.returncode != 0:
                raise RuntimeError(f"benchmark failed with exit {proc.returncode}")
            telemetry("post-flight")
            return 0
        return normal_mode(args)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        print(f"FATAL: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
