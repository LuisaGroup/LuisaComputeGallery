#!/usr/bin/env python3
"""Generate the input images of the demo graphs (all procedural, no external assets).

Needs numpy, Pillow and OpenEXR. Run from anywhere; files go to demos/inputs/.
"""
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image

W, H = 640, 360
out = Path(__file__).resolve().parent / "inputs"
out.mkdir(exist_ok=True)

y, x = np.mgrid[0:H, 0:W].astype(np.float32)
u, v = (x + 0.5) / W, (y + 0.5) / H


def save(name: str, rgba: np.ndarray) -> None:
    Image.fromarray(np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)).save(out / name, optimize=True)


# Background: a dusk sky with a horizon and a perspective floor.
sky = np.stack([0.10 + 0.55 * v, 0.14 + 0.32 * v, 0.34 + 0.22 * v], -1)
depth = np.maximum(v - 0.62, 1e-3)
floor_u, floor_v = (u - 0.5) / depth * 0.55, 0.30 / depth
checker = ((np.floor(floor_u) + np.floor(floor_v)) % 2)[..., None]
floor = (0.10 + 0.13 * checker) * np.array([1.0, 0.86, 0.78]) * np.clip(depth * 5, 0.15, 1)[..., None]
background = np.where((v > 0.62)[..., None], floor, sky)
save("background.png", np.dstack([background, np.ones((H, W))]))

# Foreground: a shaded sphere with an antialiased alpha.
cx, cy, radius = 0.5 * W, 0.50 * H, 0.31 * H
dx, dy = (x - cx) / radius, (y - cy) / radius
r2 = dx * dx + dy * dy
nz = np.sqrt(np.clip(1 - r2, 0, 1))
light = np.clip(-0.55 * dx - 0.62 * dy + 0.56 * nz, 0, 1)
color = (0.14 + 0.86 * light)[..., None] * np.array([0.93, 0.42, 0.16]) + (light ** 24)[..., None] * 0.75
alpha = np.clip((1 - np.sqrt(r2)) * radius + 0.5, 0, 1)
save("foreground.png", np.dstack([color, alpha]))

# Chart for the lens demo: a grid with a coloured gradient.
grid = ((x.astype(int) % 40 < 2) | (y.astype(int) % 40 < 2)).astype(np.float32)[..., None]
base = np.stack([0.12 + 0.55 * u, 0.30 + 0.25 * v, 0.62 - 0.35 * u], -1)
chart = base * (1 - grid) + grid * np.array([0.95, 0.95, 0.90])
save("chart.png", np.dstack([chart, np.ones((H, W))]))

# STMap for a barrel distortion: red and green hold the source u and v.
aspect = W / H
px, py = (u - 0.5) * aspect, v - 0.5
scale = (1 + 0.28 * (px * px + py * py)) / (1 + 0.28 * 0.25)
su, sv = 0.5 + px * scale / aspect, 0.5 + py * scale
header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
channels = {"R": su.astype(np.float32), "G": sv.astype(np.float32),
            "B": np.zeros((H, W), np.float32), "A": np.ones((H, W), np.float32)}
with OpenEXR.File(header, channels) as file:
    file.write(str(out / "lens_stmap.exr"))

print(*(f"{p.name}  {p.stat().st_size // 1024} KiB" for p in sorted(out.iterdir())), sep="\n")
