#!/usr/bin/env python3
"""Check example_luisa_compositing against golden results from DynaLink.

The operators were extracted from DynaLink, whose repository stores the output of
every compositing operator in tests/golden/compositor.npz. This script writes each
golden case as an ordinary node graph, runs the example on it and compares the
float32 output. The golden file is not part of this repository.

    python verify_golden.py --golden <compositor.npz> --exe <example_luisa_compositing> --backend dx

Needs numpy and OpenEXR (pip install numpy OpenEXR).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import OpenEXR

W, H = 64, 48
ELEMENTWISE = 1e-6
NEIGHBORHOOD = 1e-5


def write_exr(path: Path, rgba: np.ndarray) -> None:
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    channels = {c: np.ascontiguousarray(rgba[..., i], np.float32) for i, c in enumerate("RGBA")}
    with OpenEXR.File(header, channels) as file:
        file.write(str(path))


def read_exr(path: Path) -> np.ndarray:
    with OpenEXR.File(str(path), separate_channels=True) as file:
        channels = file.channels()
        return np.stack([channels[c].pixels for c in "RGBA"], axis=-1).astype(np.float32)


def node(node_id: str, kind: str, params: dict | None = None, **inputs: str) -> dict:
    return {"id": node_id, "type": kind, "params": params or {}, "inputs": inputs}


A = node("a", "Read", {"path": "a.exr"})
B = node("b", "Read", {"path": "b.exr"})


def size(**params) -> dict:
    return {"width": W, "height": H, **params}


def transform(node_id: str, source: str, sx: float, sy: float, qx: float, qy: float, radians: float) -> dict:
    cx, cy = (W - 1) / 2, (H - 1) / 2
    return node(node_id, "Transform", {
        "scale_x": sx, "scale_y": sy, "translate_x": qx - cx, "translate_y": qy - cy,
        "rotate": math.degrees(radians)}, **{"in": source})


def cases():
    """Yields (golden key, tolerance, nodes); the last node is the output."""
    channels = ["Red", "Green", "Blue", "Alpha", "Black", "White"]
    yield "upload", ELEMENTWISE, [A]
    yield "constant", ELEMENTWISE, [node("n", "Constant", size(color=[0.2, 0.5, 0.9], alpha=0.6))]
    for mode in ("Over", "Under", "Plus", "Minus", "Multiply", "Screen", "Mask"):
        yield f"merge/{mode.lower()}", ELEMENTWISE, [
            A, B, node("n", "Merge", {"operation": mode, "mix": 0.8}, foreground="a", background="b")]
    yield "grade", ELEMENTWISE, [A, node("n", "Grade", {
        "gain": [1.2, 0.9, 0.7], "offset": 0.03, "exposure": 0.5, "gamma": 1.8, "saturation": 0.6}, **{"in": "a"})]
    yield "transform", NEIGHBORHOOD, [A, transform("n", "a", 1.3, 0.8, 36.0, 20.0, 0.4)]
    yield "transform_chain", NEIGHBORHOOD, [
        A, transform("t", "a", 1.3, 0.8, 36.0, 20.0, 0.4), transform("n", "t", 0.9, 1.1, 28.0, 27.0, -0.2)]
    for rect in (0, 1):
        for invert in (0, 1):
            yield f"roto/{rect}{invert}", ELEMENTWISE, [node("n", "Roto", size(
                shape=["Ellipse", "Rectangle"][rect], center_x=0.45, center_y=0.55, radius_x=0.3, radius_y=0.2,
                feather=0.12, invert=bool(invert)))]
    for axis, axes in (("x", "Horizontal"), ("y", "Vertical")):
        yield f"blur/{axis}", NEIGHBORHOOD, [A, node("n", "Blur", {"radius": 4, "axes": axes}, **{"in": "a"})]
        for erode in (0, 1):
            yield f"morphology/{axis}{erode}", NEIGHBORHOOD, [A, node("n", "Morphology", {
                "radius": 3, "axes": axes, "operation": ["Dilate", "Erode"][erode]}, **{"in": "a"})]
    yield "sharpen", NEIGHBORHOOD, [A, B, node("n", "Sharpen", {"amount": 0.75}, blurred="b", **{"in": "a"})]
    yield "shuffle", ELEMENTWISE, [A, node("n", "Shuffle", {
        "red": "Blue", "green": "Red", "blue": "White", "alpha": "Green"}, **{"in": "a"})]
    for src in range(6):
        yield f"copy/{src}", ELEMENTWISE, [A, B, node("n", "Copy", {
            "source_channel": channels[src], "target_channel": channels[src % 4]}, source="b", **{"in": "a"})]
    yield "stmap", NEIGHBORHOOD, [A, B, node("n", "STMap", map="b", **{"in": "a"})]
    for pattern, pattern_name in enumerate(["Distance", "Edge Distance", "Crater", "Second Distance"]):
        for metric, metric_name in enumerate(["Euclidean", "Manhattan", "Chebyshev"]):
            yield f"cellular/{pattern}{metric}", NEIGHBORHOOD, [node("n", "CellularPattern", size(
                cells=6, seed=9, jitter=0.85, amplitude=1.0, pattern=pattern_name, metric=metric_name,
                octaves=3, persistence=0.5))]
    shapes = ["Smooth", "Ridged", "Base", "fBm", "Turbulence", "Ridged Squared", "Curl Magnitude", "Domain Warp"]
    for shape, shape_name in enumerate(shapes):
        for basis, basis_name in enumerate(["Perlin", "Simplex", "Value"]):
            for vector in (0, 1):
                yield f"fractal/{shape}{basis}{vector}", NEIGHBORHOOD, [node("n", "FractalNoise", size(
                    frequency=3.5, octaves=4, persistence=0.55, amplitude=0.9, seed=5, noise=shape_name,
                    basis=basis_name, output=["Scalar", "Vector"][vector]))]
    for basis, basis_name in enumerate(["Perlin", "Simplex"]):
        for builtin in (0, 1):
            inputs = {"in": "a"} if builtin else {"in": "a", "map": "b"}
            yield f"noise_warp/{basis}{builtin}", NEIGHBORHOOD, [A, B, node("n", "NoiseWarp", {
                "strength": 6, "frequency": 4, "octaves": 3, "persistence": 0.5, "seed": 2,
                "basis": basis_name}, **inputs)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--golden", required=True, type=Path)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--backend", default="dx")
    args = parser.parse_args()

    golden = np.load(args.golden)
    all_cases = list(cases())
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_exr(work / "a.exr", golden["input/a"])
        write_exr(work / "b.exr", golden["input/b"])
        command = [str(args.exe.resolve()), args.backend, "--headless", "--write"]
        for index, (key, _, nodes) in enumerate(all_cases):
            out = node("write", "Write", {"path": f"out{index}.exr"}, **{"in": nodes[-1]["id"]})
            graph = work / f"case{index}.json"
            graph.write_text(json.dumps({"version": 1, "output": nodes[-1]["id"], "nodes": [*nodes, out]}),
                             encoding="utf-8")
            command += ["--graph", str(graph)]
        run = subprocess.run(command, cwd=work, capture_output=True, text=True, errors="replace")
        if run.returncode != 0:
            print(run.stdout[-4000:], run.stderr[-4000:], sep="\n")
            return 1
        for index, (key, tolerance, _) in enumerate(all_cases):
            expected = golden[key]
            actual = read_exr(work / f"out{index}.exr")
            if actual.shape != expected.shape:
                failed.append(key)
                print(f"FAIL {key:22s} shape {actual.shape} != {expected.shape}")
                continue
            ratio = np.abs(actual - expected) / np.maximum(1.0, np.abs(expected))
            worst = float(ratio.max())
            ok = worst <= tolerance
            if not ok:
                failed.append(key)
            over = int((ratio > tolerance).sum())
            print(f"{'ok  ' if ok else 'FAIL'} {key:22s} max {worst:9.2e}  tol {tolerance:.0e}"
                  + ("" if ok else f"  ({over} of {ratio.size} values over)"))
    print(f"\n{args.backend}: {len(all_cases) - len(failed)} of {len(all_cases)} cases within tolerance")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
