#!/usr/bin/env python3
"""Per-kernel and bubble benchmark profiler for Qwen3.5-4B on LuisaCompute CPU fallback.

Measures:
  1. Uninstrumented batched wall time (prefill TTFT & decode ms/token)
  2. In-stream async timeline (LUISA_QWEN_BENCHMARK_TIMELINE=1):
     - Per-kernel execution time (ranked by operator class, with min/median/max)
     - Stream/queue bubbles: inter-kernel gaps, submit-to-first-kernel, inter-step host bubble
  3. Worker-thread execution bubbles (LUISA_FALLBACK_SCHED_PROFILE=1 on akari_orig):
     - Active utilization, worker wakeup bubble, fetch overhead, tail-idle/under-utilization bubble
     - Grouped by grid block count (tasks) + CCD0 vs CCD1 split
  4. Optional backend scheduler sweep (akari_opt, akari_ws, tbb, ppl, akari_orig)
"""

import argparse
import collections
import csv
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

P32_TOKENS = (
    "95359,62504,144026,58544,16386,103566,46259,134163,160721,49832,121319,"
    "155779,131160,111330,67908,138189,118232,45768,7419,15052,148427,184151,"
    "143696,33635,181507,158888,20040,94604,33882,66114,17465,134385"
)

MODELS = {
    "dsl-q8": "data/Qwen3.5-4B-Q8_0.gguf",
    "dsl-bf16": "data/Qwen3.5-4B-BF16.gguf",
}

RE_TIMING = re.compile(
    r"TTFT\(prefill (\d+) tokens\)\s+([0-9.]+)\s+ms\s*\|\s*decode\s+([0-9.]+)\s+ms/token"
)
RE_STEP_WALL = re.compile(r"decode step=(\d+).*?wall=([0-9.]+)\s+ms")
RE_SCHED_JSON = re.compile(r"LUISA_FALLBACK_SCHED_DISPATCH_JSON:\s*(\{.*\})")


def normalize_op_name(name: str) -> str:
    # Strip per-layer identifiers: ".l12", "blk.12."
    name = re.sub(r"\.l\d+$", "", name)
    name = re.sub(r"\.blk\.\d+\.", ".", name)
    return name


def run_cmd(cmd, env_overrides=None):
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if proc.returncode != 0:
        print(f"ERROR: command failed (rc={proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        print(proc.stdout[-2000:], file=sys.stderr)
        sys.exit(proc.returncode)
    return proc.stdout


def parse_timing(out: str):
    m = RE_TIMING.search(out)
    ttft_ms = float(m.group(2)) if m else float("nan")
    dec_ms = float(m.group(3)) if m else float("nan")
    steps = [float(x.group(2)) for x in RE_STEP_WALL.finditer(out)]
    return ttft_ms, dec_ms, steps


def analyze_timeline_csv(csv_path: Path, phase_filter: str):
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    phase_rows = [r for r in rows if r["phase"] == phase_filter]
    if not phase_rows:
        return None
    by_iter = collections.defaultdict(list)
    for r in phase_rows:
        by_iter[int(r["iteration"])].append(r)

    iters = sorted(by_iter.keys())
    # Drop first decode iteration if >= 4 decode steps to avoid cold cache skew, or keep all if prefill
    eval_iters = iters[1:] if (phase_filter == "decode" and len(iters) >= 4) else iters

    op_stats = collections.defaultdict(lambda: {"count": 0, "exec_ms": [], "gap_ms": []})
    iter_summaries = []
    inter_step_bubbles = []
    prev_iter_end = None

    for it in eval_iters:
        s = sorted(by_iter[it], key=lambda r: int(r["ordinal"]))
        first_enq = float(s[0]["enqueue_ms"])
        first_start = float(s[0]["exec_start_ms"])
        last_end = float(s[-1]["exec_end_ms"])
        exec_sum = sum(float(r["submit_sync_ms"]) for r in s)
        inter_cmd_gap = sum(float(r["gap_before_ms"]) for r in s[1:])
        submit_gap = max(0.0, first_start - first_enq)
        rec_sum = sum(float(r["record_ms"]) for r in s)
        active_span = max(0.0, last_end - first_start)
        iter_summaries.append(
            {
                "iter": it,
                "commands": len(s),
                "exec_sum_ms": exec_sum,
                "inter_cmd_gap_ms": inter_cmd_gap,
                "submit_gap_ms": submit_gap,
                "record_sum_ms": rec_sum,
                "active_span_ms": active_span,
                "first_start_ms": first_start,
                "last_end_ms": last_end,
            }
        )
        if prev_iter_end is not None:
            inter_step_bubbles.append(max(0.0, first_start - prev_iter_end))
        prev_iter_end = last_end

        for r in s:
            op = normalize_op_name(r["name"])
            op_stats[op]["count"] += 1
            op_stats[op]["exec_ms"].append(float(r["submit_sync_ms"]))
            op_stats[op]["gap_ms"].append(float(r["gap_before_ms"]))

    n_it = len(eval_iters)
    ranked = []
    total_exec = sum(sum(v["exec_ms"]) for v in op_stats.values()) / n_it
    for op, v in op_stats.items():
        cnt_per_step = v["count"] / n_it
        ms_per_step = sum(v["exec_ms"]) / n_it
        gap_per_step = sum(v["gap_ms"]) / n_it
        ranked.append(
            {
                "op": op,
                "cnt": cnt_per_step,
                "ms_per_step": ms_per_step,
                "pct": (100.0 * ms_per_step / total_exec) if total_exec > 0 else 0.0,
                "min_us": min(v["exec_ms"]) * 1000.0,
                "med_us": statistics.median(v["exec_ms"]) * 1000.0,
                "max_us": max(v["exec_ms"]) * 1000.0,
                "gap_ms_per_step": gap_per_step,
            }
        )
    ranked.sort(key=lambda x: -x["ms_per_step"])

    return {
        "n_iters": n_it,
        "commands_per_step": iter_summaries[0]["commands"],
        "mean_exec_sum_ms": statistics.mean(x["exec_sum_ms"] for x in iter_summaries),
        "mean_inter_cmd_gap_ms": statistics.mean(x["inter_cmd_gap_ms"] for x in iter_summaries),
        "mean_submit_gap_ms": statistics.mean(x["submit_gap_ms"] for x in iter_summaries),
        "mean_record_sum_ms": statistics.mean(x["record_sum_ms"] for x in iter_summaries),
        "mean_active_span_ms": statistics.mean(x["active_span_ms"] for x in iter_summaries),
        "mean_inter_step_bubble_ms": statistics.mean(inter_step_bubbles) if inter_step_bubbles else 0.0,
        "ranked": ranked,
    }


def analyze_sched_profile(out: str):
    records = []
    for line in out.splitlines():
        m = RE_SCHED_JSON.search(line)
        if m:
            records.append(json.loads(m.group(1)))
    if not records:
        return None
    buckets = collections.defaultdict(
        lambda: {
            "dispatches": 0,
            "wall_ns": 0,
            "cap_ns": 0,
            "exec_ns": 0,
            "wakeup_ns": 0,
            "fetch_ns": 0,
            "tail_ns": 0,
            "ccd0_exec": 0,
            "ccd1_exec": 0,
            "ccd0_tasks": 0,
            "ccd1_tasks": 0,
        }
    )

    def bucket_name(tasks: int) -> str:
        if tasks == 1:
            return "tasks=1 (1/32 cores)"
        if tasks < 16:
            return "tasks=2..15 (<50%)"
        if tasks < 32:
            return "tasks=16..31 (<100%)"
        if tasks < 128:
            return "tasks=32..127"
        return "tasks>=128"

    tot = buckets["ALL"]
    for r in records:
        w = r["workers"]
        cap = w * r["wall_ns"]
        for key in (bucket_name(r["tasks"]), "ALL"):
            b = buckets[key]
            b["dispatches"] += 1
            b["wall_ns"] += r["wall_ns"]
            b["cap_ns"] += cap
            b["exec_ns"] += r["sum_exec_ns"]
            b["wakeup_ns"] += r["sum_wakeup_ns"]
            b["fetch_ns"] += r["sum_fetch_overhead_ns"]
            b["tail_ns"] += r["sum_tail_idle_ns"]
            b["ccd0_exec"] += r["ccd0_exec_ns"]
            b["ccd1_exec"] += r["ccd1_exec_ns"]
            b["ccd0_tasks"] += r["ccd0_tasks"]
            b["ccd1_tasks"] += r["ccd1_tasks"]
    return buckets


def print_timeline_report(title: str, baseline_ms: float, tl: dict):
    print(f"\n{'=' * 96}")
    print(f" {title}")
    print(f"{'=' * 96}")
    print(
        f"Uninstrumented wall: {baseline_ms:.3f} ms | "
        f"Timeline active span: {tl['mean_active_span_ms']:.3f} ms "
        f"({tl['commands_per_step']} cmds/step, n={tl['n_iters']})"
    )
    exec_ms = tl["mean_exec_sum_ms"]
    gap_ms = tl["mean_inter_cmd_gap_ms"]
    sub_ms = tl["mean_submit_gap_ms"]
    step_bub = tl["mean_inter_step_bubble_ms"]
    span = max(tl["mean_active_span_ms"], 1e-9)
    print(
        f"  In-stream kernel exec sum : {exec_ms:8.3f} ms ({100.0 * exec_ms / span:5.1f}% of span)\n"
        f"  Inter-command queue bubble: {gap_ms:8.3f} ms ({100.0 * gap_ms / span:5.1f}% of span, "
        f"{gap_ms * 1000.0 / max(1, tl['commands_per_step'] - 1):.2f} us/gap)\n"
        f"  Submit-to-cmd0 bubble     : {sub_ms:8.3f} ms\n"
        f"  Host record+enqueue sum   : {tl['mean_record_sum_ms']:8.3f} ms\n"
        f"  Inter-step host bubble    : {step_bub:8.3f} ms"
    )
    print(
        f"\n  {'Operator':<34} {'Cnt':>5} {'ms/step':>9} {'%exec':>6} "
        f"{'min_us':>9} {'med_us':>9} {'max_us':>9} {'gap_ms':>8}"
    )
    print("  " + "-" * 94)
    for row in tl["ranked"][:22]:
        print(
            f"  {row['op']:<34} {row['cnt']:5.1f} {row['ms_per_step']:9.3f} {row['pct']:5.1f}% "
            f"{row['min_us']:9.1f} {row['med_us']:9.1f} {row['max_us']:9.1f} {row['gap_ms_per_step']:8.3f}"
        )


def print_sched_report(title: str, buckets: dict):
    print(f"\n--- Worker-Thread Bubble Profile: {title} ---")
    order = [
        "tasks=1 (1/32 cores)",
        "tasks=2..15 (<50%)",
        "tasks=16..31 (<100%)",
        "tasks=32..127",
        "tasks>=128",
        "ALL",
    ]
    print(
        f"  {'Grid Bucket':<24} {'Disp':>6} {'Wall_ms':>9} {'Exec%':>7} "
        f"{'Wake%':>7} {'Fetch%':>7} {'Tail%':>7} {'CCD0/1_tasks':>14}"
    )
    print("  " + "-" * 88)
    for k in order:
        if k not in buckets or buckets[k]["dispatches"] == 0:
            continue
        b = buckets[k]
        cap = max(1, b["cap_ns"])
        wall_ms = b["wall_ns"] * 1e-6
        print(
            f"  {k:<24} {b['dispatches']:6d} {wall_ms:9.2f} "
            f"{100.0 * b['exec_ns'] / cap:6.1f}% "
            f"{100.0 * b['wakeup_ns'] / cap:6.1f}% "
            f"{100.0 * b['fetch_ns'] / cap:6.1f}% "
            f"{100.0 * b['tail_ns'] / cap:6.1f}% "
            f"{b['ccd0_tasks']:6d}/{b['ccd1_tasks']:<6d}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--exe",
        default="build_fallback/windows/x64/release/example_qwen.exe",
    )
    ap.add_argument("--versions", default="dsl-q8,dsl-bf16")
    ap.add_argument("--out-dir", default=".kimix_cache/fallback_profile")
    ap.add_argument("--decode-tokens", type=int, default=6)
    ap.add_argument("--skip-sched-sweep", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    versions = [v.strip() for v in args.versions.split(",") if v.strip()]

    for ver in versions:
        model = MODELS[ver]
        # 1. Decode P1-C64: uninstrumented + async timeline
        base_cmd_p1 = [
            args.exe,
            "--backend", "fallback",
            "--version", ver,
            "--model", model,
            "--tokens", "198",
            "--max-new-tokens", str(args.decode_tokens),
            "--max-context", "64",
            "--headless",
        ]
        out_base_p1 = run_cmd(base_cmd_p1)
        ttft_p1, dec_p1, steps_p1 = parse_timing(out_base_p1)
        dec_steady = statistics.median(steps_p1[1:]) if len(steps_p1) >= 2 else dec_p1

        csv_p1 = out_dir / f"{ver}_p1_timeline.csv"
        if csv_p1.exists():
            csv_p1.unlink()
        run_cmd(
            base_cmd_p1 + ["--benchmark-csv", str(csv_p1)],
            {"LUISA_QWEN_BENCHMARK_TIMELINE": "1"},
        )
        tl_dec = analyze_timeline_csv(csv_p1, "decode")
        print_timeline_report(f"{ver} DECODE (P1-C64)", dec_steady, tl_dec)

        # 2. Prefill P32-C64: uninstrumented + async timeline
        base_cmd_p32 = [
            args.exe,
            "--backend", "fallback",
            "--version", ver,
            "--model", model,
            "--tokens", P32_TOKENS,
            "--max-new-tokens", "2",
            "--max-context", "64",
            "--headless",
        ]
        out_base_p32 = run_cmd(base_cmd_p32)
        ttft_p32, _, _ = parse_timing(out_base_p32)

        csv_p32 = out_dir / f"{ver}_p32_timeline.csv"
        if csv_p32.exists():
            csv_p32.unlink()
        run_cmd(
            base_cmd_p32 + ["--benchmark-csv", str(csv_p32)],
            {"LUISA_QWEN_BENCHMARK_TIMELINE": "1"},
        )
        tl_pre = analyze_timeline_csv(csv_p32, "prefill")
        print_timeline_report(f"{ver} PREFILL (P32-C64)", ttft_p32, tl_pre)

        # 3. Worker-thread bubble profile (P1 decode 2 tokens + P32 prefill 1 token)
        out_sched_dec = run_cmd(
            [
                args.exe,
                "--backend", "fallback",
                "--version", ver,
                "--model", model,
                "--tokens", "198",
                "--max-new-tokens", "3",
                "--max-context", "64",
                "--headless",
            ],
            {
                "LUISA_FALLBACK_BACKEND_SCHEDULER": "akari_orig",
                "LUISA_FALLBACK_SCHED_PROFILE": "1",
            },
        )
        b_dec = analyze_sched_profile(out_sched_dec)
        if b_dec:
            print_sched_report(f"{ver} P1-C64 (prefill 1 + 2 decode steps)", b_dec)

    if not args.skip_sched_sweep:
        print(f"\n{'=' * 96}")
        print(" Backend Scheduler & Topology Sweep (dsl-q8, P1-C64, 6 tokens)")
        print(f"{'=' * 96}")
        configs = [
            ("default (example_qwen)", {}),
            ("akari_opt (linear_pinned)", {"LUISA_FALLBACK_BACKEND_SCHEDULER": "akari_opt", "LUISA_FALLBACK_TOPOLOGY": "linear_pinned"}),
            ("akari_opt (unpinned)", {"LUISA_FALLBACK_BACKEND_SCHEDULER": "akari_opt", "LUISA_FALLBACK_TOPOLOGY": "unpinned"}),
            ("akari_ws (unpinned)", {"LUISA_FALLBACK_BACKEND_SCHEDULER": "akari_ws", "LUISA_FALLBACK_TOPOLOGY": "unpinned"}),
            ("tbb (unpinned)", {"LUISA_FALLBACK_BACKEND_SCHEDULER": "tbb", "LUISA_FALLBACK_TOPOLOGY": "unpinned"}),
            ("ppl (auto)", {"LUISA_FALLBACK_BACKEND_SCHEDULER": "ppl"}),
            ("akari_orig", {"LUISA_FALLBACK_BACKEND_SCHEDULER": "akari_orig"}),
        ]
        base_cmd = [
            args.exe,
            "--backend", "fallback",
            "--version", "dsl-q8",
            "--model", MODELS["dsl-q8"],
            "--tokens", "198",
            "--max-new-tokens", "6",
            "--max-context", "64",
            "--headless",
        ]
        print(f"  {'Scheduler Config':<30} {'TTFT_ms':>10} {'Dec_avg':>10} {'Dec_min':>10} {'Dec_med':>10}")
        print("  " + "-" * 76)
        for label, env_ov in configs:
            out = run_cmd(base_cmd, env_ov)
            ttft, dec, steps = parse_timing(out)
            dmin = min(steps) if steps else dec
            dmed = statistics.median(steps) if steps else dec
            print(f"  {label:<30} {ttft:10.2f} {dec:10.2f} {dmin:10.2f} {dmed:10.2f}")


if __name__ == "__main__":
    main()
