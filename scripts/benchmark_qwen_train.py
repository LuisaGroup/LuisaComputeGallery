#!/usr/bin/env python3
"""Qwen training benchmark driver, alternating A/B runner, and L5 gate."""
from __future__ import annotations

import argparse
import copy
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
import threading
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


def telemetry(label: str, enforce_idle: bool = False, quiet: bool = False) -> dict:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        if not quiet:
            print(f"telemetry {label}: nvidia-smi unavailable (not treated as a GPU measurement)")
        return {"label": label, "timestamp": time.time(), "available": False}
    command = [exe, "--query-gpu=name,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used",
               "--format=csv,noheader,nounits"]
    proc = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not quiet:
        print(f"telemetry {label}:\n" + "\n".join(lines))
    result: dict = {"label": label, "timestamp": time.time(), "available": proc.returncode == 0, "raw": lines}
    if proc.returncode != 0:
        return result
    devices = []
    for line in lines:
        fields = [field.strip() for field in line.split(",")]
        try:
            devices.append({"name": fields[0], "utilization_gpu_pct": float(fields[1]),
                            "sm_clock_mhz": float(fields[2]), "memory_clock_mhz": float(fields[3]),
                            "power_w": float(fields[4]), "temperature_c": float(fields[5]),
                            "memory_used_mib": float(fields[6])})
        except (ValueError, IndexError):
            pass
    result["devices"] = devices
    utilization = [device["utilization_gpu_pct"] for device in devices]
    result["max_utilization_pct"] = max(utilization, default=None)
    if enforce_idle and utilization and max(utilization) > 5.0:
        raise RuntimeError(f"GPU pre-flight is not idle: utilization {max(utilization):.1f}% > 5%")
    return result


class TelemetryPoller:
    """Background 0.5 s nvidia-smi sampling around one complete benchmark run."""

    def __init__(self) -> None:
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, name="qwen-telemetry", daemon=True)

    def _poll(self) -> None:
        while not self._stop.is_set():
            self.samples.append(telemetry(f"during-{len(self.samples):04d}", quiet=True))
            self._stop.wait(0.5)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def telemetry_report(pre: dict, during: list[dict], post: dict) -> dict:
    samples = [pre, *during, post]
    devices = [device for sample in samples for device in sample.get("devices", [])]
    peak_sm = max((device["sm_clock_mhz"] for device in devices), default=0.0)
    hot = [device for sample in [*during, post] for device in sample.get("devices", [])
           if device["temperature_c"] >= 83.0]
    slow = []
    running_peak = 0.0
    for sample in [*during, post]:
        for device in sample.get("devices", []):
            clock = device["sm_clock_mhz"]
            # A low first sample followed by clock ramp-up is not a drop.
            if running_peak > 0.0 and clock < 0.9 * running_peak:
                slow.append({"label": sample["label"], "sm_clock_mhz": clock,
                             "previous_peak_sm_clock_mhz": running_peak})
            running_peak = max(running_peak, clock)
    reasons = []
    if hot:
        reasons.append(f"temperature >= 83 C (peak {max(x['temperature_c'] for x in hot):.1f} C)")
    if slow:
        reasons.append(f"during/post SM clock dropped >10% below observed peak {peak_sm:.0f} MHz")
    throttling = {"flagged": bool(reasons), "reasons": reasons,
                  "peak_observed_sm_clock_mhz": peak_sm, "hot_samples": hot, "clock_drop_samples": slow}
    if reasons:
        print("THERMAL THROTTLING FLAG: " + "; ".join(reasons))
    else:
        print("thermal throttling: not flagged (83 C / 10% SM-clock criteria)")
    return {"pre": pre, "during": during, "post": post, "thermal_throttling": throttling}


def load_calibration(backend: str) -> dict:
    path = WORK / f"calibration_{backend}.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError) as error:
        print(f"calibration warning: cannot load {path}: {error}", file=sys.stderr)
        return {}


def apply_calibration(args: argparse.Namespace, backend: str) -> None:
    calibration = load_calibration(backend)
    if not args._bandwidth_explicit and calibration.get("dram_bandwidth_gb_s", 0.0) > 0.0:
        args.bandwidth = float(calibration["dram_bandwidth_gb_s"])
    if not args._peak_fp32_explicit and calibration.get("peak_fp32_tflops", 0.0) > 0.0:
        args.peak_fp32_tflops = float(calibration["peak_fp32_tflops"])
    if not args._peak_bf16_explicit and calibration.get("peak_bf16_tflops", 0.0) > 0.0:
        args.peak_bf16_tflops = float(calibration["peak_bf16_tflops"])
    if args.bandwidth is not None:
        print(f"calibration {backend}: DRAM={args.bandwidth:.3f} GB/s, "
              f"FP32={args.peak_fp32_tflops or 0.0:.3f} TFLOP/s, BF16={args.peak_bf16_tflops or 0.0:.3f} TFLOP/s")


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
                "--precision", args.precision, "--model-tier", args.model_tier,
                "--seq-len", str(args.seq_len), "--batch-size", str(args.batch_size),
                "--csv", str(csv_path)]
    if args.optimizer is not None:
        command += ["--optimizer", args.optimizer]
    if args.grad_ckpt is not None:
        command += ["--grad-ckpt", str(args.grad_ckpt)]
    if args.vocab:
        command += ["--vocab", str(args.vocab)]
    if args.bandwidth is not None:
        command += ["--bandwidth", str(args.bandwidth)]
    if args.peak_fp32_tflops is not None and args.peak_bf16_tflops is not None:
        command += ["--peak-tflops", f"{args.peak_fp32_tflops},{args.peak_bf16_tflops}"]
    elif args.peak_fp32_tflops is not None:
        command += ["--peak-fp32-tflops", str(args.peak_fp32_tflops)]
    elif args.peak_bf16_tflops is not None:
        command += ["--peak-bf16-tflops", str(args.peak_bf16_tflops)]
    return command


ROW_RE = re.compile(
    r"^(\S+)\s+(.+?)\s+min=\s*([0-9.eE+-]+)\s+ms\s+median=\s*([0-9.eE+-]+)\s+"
    r"p95=\s*([0-9.eE+-]+)\s+TFLOP/s=\s*([0-9.eE+-]+)\s+GB/s=\s*([0-9.eE+-]+)\s+"
    r"roof=\s*([0-9.eE+-]+)%\s+tok/s=\s*([0-9.eE+-]+)\s+vram=\s*([0-9.eE+-]+)MiB\s+"
    r"checksum=\s*([0-9.eE+-]+)\s*$")


def parse_rows(text: str) -> dict[tuple[str, str], dict[str, float]]:
    rows = {}
    for line in text.splitlines():
        match = ROW_RE.match(line.strip())
        if match:
            rows[(match.group(1), match.group(2).strip())] = {
                "min_ms": float(match.group(3)), "median_ms": float(match.group(4)),
                "p95_ms": float(match.group(5)), "tflops": float(match.group(6)),
                "gb_s": float(match.group(7)), "roof_pct": float(match.group(8)),
                "tokens_per_sec": float(match.group(9)), "vram_mib": float(match.group(10)),
                "checksum": float(match.group(11))}
    return rows


def one_benchmark(exe: Path, args: argparse.Namespace, tag: str,
                  extra: list[str] | None = None, csv_override: Path | None = None) -> dict[tuple[str, str], dict[str, float]]:
    csv_path = csv_override if csv_override is not None else WORK / f"{tag}.csv"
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
    poller = TelemetryPoller()
    poller.start()
    try:
        rows = one_benchmark(args.exe, args, f"benchmark_{args.backend}", csv_override=args.csv)
    finally:
        poller.stop()
        post = telemetry("post-flight")
        report = telemetry_report(pre, poller.samples, post)
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / "telemetry.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"completed {len(rows)} benchmark rows")
    return 0


def sweep_mode(args: argparse.Namespace) -> int:
    seq_lens = [int(value) for value in args.sweep_seq_lens.split(",") if value]
    precisions = [value for value in args.sweep_precisions.split(",") if value]
    optimizers = [value for value in args.sweep_optimizers.split(",") if value]
    checkpoints = [int(value) for value in args.sweep_grad_ckpt.split(",") if value]
    if not seq_lens or min(seq_lens) <= 0 or any(value not in ("fp32", "bf16") for value in precisions) or \
            any(value not in ("adamw", "adamw_8bit") for value in optimizers) or \
            not checkpoints or any(value not in (0, 1) for value in checkpoints):
        raise RuntimeError("invalid --sweep-* list")
    pre = telemetry("sweep pre-flight", enforce_idle=True)
    poller = TelemetryPoller()
    poller.start()
    records = []
    try:
        for seq_len in seq_lens:
            for precision in precisions:
                for optimizer in optimizers:
                    for checkpoint in checkpoints:
                        case = copy.deepcopy(args)
                        case.seq_len, case.precision = seq_len, precision
                        case.optimizer, case.grad_ckpt = optimizer, checkpoint
                        tag = f"sweep_{case.model_tier}_{case.backend}_S{seq_len}_{precision}_{optimizer}_ckpt{checkpoint}"
                        rows = one_benchmark(case.exe, case, tag)
                        for (arm, shape), values in rows.items():
                            records.append({"backend": case.backend, "model_tier": case.model_tier,
                                            "seq_len": seq_len, "batch_size": case.batch_size,
                                            "precision": precision, "optimizer": optimizer,
                                            "grad_ckpt": checkpoint, "arm": arm, "shape": shape, **values})
                        (WORK / "sweep_report.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    finally:
        poller.stop()
        post = telemetry("sweep post-flight")
        report = telemetry_report(pre, poller.samples, post)
        (WORK / "sweep_telemetry.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if records:
        with (WORK / "sweep_report.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(f"sweep completed: {len(records)} rows; report={WORK / 'sweep_report.csv'}")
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


def vs_pytorch_mode(args: argparse.Namespace) -> int:
    helper = ROOT / "scripts" / "benchmark_qwen_train_pytorch.py"
    if not helper.is_file():
        raise RuntimeError(f"PyTorch helper not found: {helper}")
    if not args.pytorch_python.is_file():
        raise RuntimeError(f"PyTorch Python not found: {args.pytorch_python}")
    pre = telemetry("vs-PyTorch pre-flight", enforce_idle=True)
    poller = TelemetryPoller()
    poller.start()
    luisa_records = []
    torch_data = {}
    try:
        for backend in ("cuda", "vk"):
            for precision in ("fp32", "bf16"):
                case = copy.deepcopy(args)
                case.backend, case.precision = backend, precision
                apply_calibration(case, backend)
                tag = f"vs_luisa_{backend}_{precision}"
                rows = one_benchmark(case.exe, case, tag)
                for (arm, shape), values in rows.items():
                    luisa_records.append({"engine": f"luisa_{backend}", "precision": precision,
                                          "arm": arm, "shape": shape, **values})
                (WORK / "vs_luisa_rows.json").write_text(json.dumps(luisa_records, indent=2) + "\n",
                                                         encoding="utf-8")
        torch_output = WORK / "pytorch_rows.json"
        command = [str(args.pytorch_python), str(helper), "--output", str(torch_output),
                   "--arms", args.arms, "--model-tier", args.model_tier,
                   "--seq-len", str(args.seq_len), "--batch-size", str(args.batch_size),
                   "--iters", str(args.iters), "--warmup", str(args.warmup)]
        if args.optimizer is not None:
            command += ["--optimizer", args.optimizer]
        if args.grad_ckpt is not None:
            command += ["--grad-ckpt", str(args.grad_ckpt)]
        if args.vocab:
            command += ["--vocab", str(args.vocab)]
        proc = run(command, timeout=7200, log=WORK / "vs_pytorch.log")
        print(proc.stdout, end="")
        if proc.returncode != 0:
            raise RuntimeError(f"PyTorch benchmark failed with exit {proc.returncode}")
        torch_data = json.loads(torch_output.read_text(encoding="utf-8"))
    finally:
        poller.stop()
        post = telemetry("vs-PyTorch post-flight")
        report = telemetry_report(pre, poller.samples, post)
        (WORK / "vs_pytorch_telemetry.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    records = luisa_records + torch_data.get("rows", [])
    groups: dict[tuple[str, str, str], dict[str, dict]] = {}
    for record in records:
        if record.get("status", "ok") == "ok" and record.get("median_ms") is not None:
            groups.setdefault((record["precision"], record["arm"], record["shape"]), {})[record["engine"]] = record
    fields = ["precision", "arm", "shape", "luisa_cuda_ms", "luisa_vk_ms", "pytorch_fp32_ms",
              "pytorch_tf32_ms", "pytorch_bf16_ms", "pytorch_compile_ms", "cuda_vs_pytorch_speedup",
              "vk_vs_cuda_speedup", "vk_vs_pytorch_speedup", "tf32_vs_pytorch_speedup",
              "luisa_cuda_vram_mib", "luisa_vk_vram_mib", "pytorch_vram_mib"]
    table = []
    for (precision, arm, shape), engines in sorted(groups.items()):
        cuda = engines.get("luisa_cuda", {})
        vk = engines.get("luisa_vk", {})
        strict = engines.get("pytorch_eager_fp32", {})
        tf32 = engines.get("pytorch_eager_tf32", {})
        bf16 = engines.get("pytorch_eager_bf16", {})
        compiled = engines.get("pytorch_compile", {})
        reference = bf16 if precision == "bf16" else strict

        def ratio(numerator: dict, denominator: dict) -> float | None:
            # Speedup of denominator's engine over numerator's engine.
            if numerator.get("median_ms", 0.0) > 0.0 and denominator.get("median_ms", 0.0) > 0.0:
                return numerator["median_ms"] / denominator["median_ms"]
            return None

        table.append({"precision": precision, "arm": arm, "shape": shape,
                      "luisa_cuda_ms": cuda.get("median_ms"), "luisa_vk_ms": vk.get("median_ms"),
                      "pytorch_fp32_ms": strict.get("median_ms"), "pytorch_tf32_ms": tf32.get("median_ms"),
                      "pytorch_bf16_ms": bf16.get("median_ms"), "pytorch_compile_ms": compiled.get("median_ms"),
                      "cuda_vs_pytorch_speedup": ratio(reference, cuda),
                      "vk_vs_cuda_speedup": ratio(cuda, vk),
                      "vk_vs_pytorch_speedup": ratio(reference, vk),
                      "tf32_vs_pytorch_speedup": ratio(tf32, cuda),
                      "luisa_cuda_vram_mib": cuda.get("vram_mib"),
                      "luisa_vk_vram_mib": vk.get("vram_mib"),
                      "pytorch_vram_mib": reference.get("vram_mib")})
    csv_path = WORK / "vs_pytorch_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    md_path = WORK / "vs_pytorch_report.md"
    lines = ["# Qwen training: LuisaCompute vs PyTorch", "",
             f"PyTorch: `{torch_data.get('torch_version', 'unknown')}`; device: `{torch_data.get('device_name', 'unknown')}`.", "",
             "Speedup is reference time / candidate time (values above 1 favor the candidate). "
             "Strict FP32 is the FP32 PyTorch reference; eager BF16 is the BF16 reference.", "",
             "Backward-only arms prebuild their forward graphs. GDN uses the vectorized C=64 WY/UT reference. "
             "Luisa micro-arms other than GEMM/LM-head currently execute FP32 kernels even when repeated under the BF16 run label; "
             "those BF16 rows are shape references, not claims of BF16-storage parity. The mini BF16 step uses BF16 weight storage in Luisa "
             "and BF16 autocast with FP32 master parameters in PyTorch.", "",
             "| Precision | Arm | Shape | Luisa CUDA ms | Luisa VK ms | PyTorch strict ms | PyTorch TF32 ms | PyTorch BF16 ms | CUDA/PyTorch | VK/CUDA | VK/PyTorch | CUDA MiB | VK MiB | PyTorch MiB |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def fmt(value: object, digits: int = 4) -> str:
        return f"{value:.{digits}f}" if isinstance(value, (float, int)) else "—"

    for row in table:
        lines.append(f"| {row['precision']} | {row['arm']} | {row['shape']} | "
                     f"{fmt(row['luisa_cuda_ms'])} | {fmt(row['luisa_vk_ms'])} | {fmt(row['pytorch_fp32_ms'])} | "
                     f"{fmt(row['pytorch_tf32_ms'])} | {fmt(row['pytorch_bf16_ms'])} | "
                     f"{fmt(row['cuda_vs_pytorch_speedup'], 3)}× | {fmt(row['vk_vs_cuda_speedup'], 3)}× | "
                     f"{fmt(row['vk_vs_pytorch_speedup'], 3)}× | {fmt(row['luisa_cuda_vram_mib'], 1)} | "
                     f"{fmt(row['luisa_vk_vram_mib'], 1)} | {fmt(row['pytorch_vram_mib'], 1)} |")
    statuses = torch_data.get("statuses", [])
    if statuses:
        lines += ["", "## PyTorch engine status", ""] + [f"- {status}" for status in statuses]
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (WORK / "vs_pytorch_rows.json").write_text(json.dumps({"luisa": luisa_records, "pytorch": torch_data}, indent=2) + "\n",
                                                encoding="utf-8")
    print(f"vs-PyTorch report: {len(table)} matched rows\n  {md_path}\n  {csv_path}")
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
    # Compare total dispatch time per round, then use a true min-of-N per side.
    # The latter must not select the closest *paired delta*: alternating process
    # order can create a repeatable warm-order offset that the paired median
    # cancels while every individual round still exceeds the threshold.
    round_deltas = []
    totals_a, totals_b = [], []
    for a, b in zip(timings["A"], timings["B"]):
        a_total = sum(a[key] for key in common)
        b_total = sum(b[key] for key in common)
        totals_a.append(a_total)
        totals_b.append(b_total)
        round_deltas.append(100.0 * (b_total / a_total - 1.0))
    median_delta = statistics.median(round_deltas)
    min_total_a, min_total_b = min(totals_a), min(totals_b)
    min_delta = 100.0 * (min_total_b / min_total_a - 1.0)
    performance_passed = abs(median_delta) <= 1.0 and abs(min_delta) <= 1.0
    print(f"inference A/B timing: paired median delta={median_delta:+.4f}%, "
          f"min-of-N delta={min_delta:+.4f}% (limit +/-1.0%): "
          f"{'PASS' if performance_passed else 'FAIL'}")
    return {"status": "executed", "dispatch_diff": diff, "dispatch_passed": dispatch_passed,
            "median_delta_pct": median_delta, "min_abs_delta_pct": min_delta,
            "min_of_n_delta_pct": min_delta, "min_total_baseline_ms": min_total_a,
            "min_total_candidate_ms": min_total_b, "round_deltas_pct": round_deltas,
            "closest_round_delta_pct": min(round_deltas, key=abs),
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
    proc = subprocess.run(["git", "diff", "--", "src/inference/qwen3_5", "src/inference/qwen3_5/example_qwen.cpp"],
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
    parser.add_argument("--model-tier", choices=("mini", "4b-slice"), default="mini")
    parser.add_argument("--vocab", type=int, default=0)
    parser.add_argument("--device-tag", default="unknown")
    parser.add_argument("--bandwidth", type=float)
    parser.add_argument("--peak-tflops", metavar="FP32,BF16")
    parser.add_argument("--peak-fp32-tflops", type=float)
    parser.add_argument("--peak-bf16-tflops", type=float)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--optimizer", choices=("adamw", "adamw_8bit"))
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-ckpt", type=int, choices=(0, 1))
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--sweep-seq-lens", default="256,512")
    parser.add_argument("--sweep-precisions", default="fp32,bf16")
    parser.add_argument("--sweep-optimizers", default="adamw,adamw_8bit")
    parser.add_argument("--sweep-grad-ckpt", default="0,1")
    parser.add_argument("--vs-pytorch", action="store_true")
    default_pytorch = Path(r"D:\unity_manual\.venv\Scripts\python.exe")
    parser.add_argument("--pytorch-python", type=Path,
                        default=default_pytorch if default_pytorch.is_file() else Path(sys.executable))
    parser.add_argument("--zero-overhead-gate", action="store_true")
    parser.add_argument("--skip-inference-ab", action="store_true")
    parser.add_argument("--baseline-infer", type=Path)
    parser.add_argument("--candidate-infer", type=Path)
    parser.add_argument("--infer-args", default="")
    parser.add_argument("--args", dest="args_text", default="")
    args = parser.parse_args()
    if args.peak_tflops is not None:
        fields = args.peak_tflops.split(",")
        if len(fields) != 2:
            parser.error("--peak-tflops requires FP32,BF16")
        try:
            args.peak_fp32_tflops, args.peak_bf16_tflops = (float(value) for value in fields)
        except ValueError:
            parser.error("--peak-tflops requires numeric FP32,BF16")
    for value in (args.bandwidth, args.peak_fp32_tflops, args.peak_bf16_tflops):
        if value is not None and value < 0.0:
            parser.error("bandwidth and peak TFLOP/s values must be non-negative")
    args._bandwidth_explicit = args.bandwidth is not None
    args._peak_fp32_explicit = args.peak_tflops is not None or args.peak_fp32_tflops is not None
    args._peak_bf16_explicit = args.peak_tflops is not None or args.peak_bf16_tflops is not None
    apply_calibration(args, args.backend)
    if (args.sweep or args.vs_pytorch) and args.arms == "all" and args.sweep:
        args.arms = "step-bench"
    args.extra_args = shlex.split(args.args_text, posix=False)
    args.infer_args = shlex.split(args.infer_args, posix=False)
    if args.csv is not None:
        # --csv is a normal-mode alias; the command builder uses this exact path.
        WORK.mkdir(parents=True, exist_ok=True)
        args.csv = args.csv.resolve()
    args.exe = args.exe.resolve()
    args.pytorch_python = args.pytorch_python.resolve()
    for name in ("baseline", "candidate", "baseline_infer", "candidate_infer"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    try:
        if args.zero_overhead_gate:
            return zero_overhead_gate(args)
        if args.vs_pytorch:
            return vs_pytorch_mode(args)
        if args.sweep:
            return sweep_mode(args)
        if args.baseline is not None or args.candidate is not None:
            return alternating_mode(args)
        if not args.exe.is_file():
            raise RuntimeError(f"benchmark executable not found: {args.exe}")
        return normal_mode(args)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        print(f"FATAL: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
