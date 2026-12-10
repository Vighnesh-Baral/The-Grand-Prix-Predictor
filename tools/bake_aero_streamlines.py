"""Bake ILLUSTRATIVE airflow streamlines around the landing-page car model.

This is not CFD. It traces lines that respect the car's real outline (read from the GLB
vertices) so the animation visibly wraps the nose, front wing, wheels, sidepods, airbox,
floor and rear wing. The "speed" value that drives colour is a geometric proxy:
lines speed up where they are squeezed against the body and slow where they are deflected
head-on (stagnation). Output: frontend/public/models/aero-streamlines.json (model units, mm).

Run: python tools/bake_aero_streamlines.py
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GLB = ROOT / "frontend" / "public" / "models" / "f1-car.glb"
OUT = ROOT / "frontend" / "public" / "models" / "aero-streamlines.json"
X0, X1, DX = -2300.0, 6800.0, 30.0     # flow runs from -x (nose) to +x (rear wing)
CELL = 40.0


def load_points() -> np.ndarray:
    blob = GLB.read_bytes()
    json_len = struct.unpack("<I", blob[12:16])[0]
    gltf = json.loads(blob[20:20 + json_len])
    binary = 20 + json_len + 8
    parts = []
    for node in gltf["nodes"]:
        if "mesh" not in node:
            continue
        acc = gltf["accessors"][gltf["meshes"][node["mesh"]]["primitives"][0]["attributes"]["POSITION"]]
        view = gltf["bufferViews"][acc["bufferView"]]
        stride = view.get("byteStride", 12) // 4
        offset = binary + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        parts.append(np.frombuffer(blob, np.float32, acc["count"] * stride, offset).reshape(-1, stride)[:, :3])
    return np.concatenate(parts)


def envelope(points: np.ndarray):
    """Upper surface z(x,y) and half-width y(x,z) on coarse grids."""
    xs = np.arange(X0, X1 + CELL, CELL)
    ys = np.arange(-1200, 1200 + CELL, CELL)
    zs = np.arange(-40, 1300 + CELL, CELL)
    top = np.full((len(xs), len(ys)), -np.inf)
    half = np.zeros((len(xs), len(zs)))
    ix = np.clip(((points[:, 0] - X0) // CELL).astype(int), 0, len(xs) - 1)
    iy = np.clip(((points[:, 1] + 1200) // CELL).astype(int), 0, len(ys) - 1)
    iz = np.clip(((points[:, 2] + 40) // CELL).astype(int), 0, len(zs) - 1)
    np.maximum.at(top, (ix, iy), points[:, 2])
    np.maximum.at(half, (ix, iz), np.abs(points[:, 1]))
    return xs, ys, zs, top, half


def look_ahead(profile: np.ndarray, before: int, after: int) -> np.ndarray:
    """Lines start deflecting before an obstacle and relax slowly behind it."""
    out = profile.copy()
    n = len(profile)
    for i in range(n):
        lo, hi = max(0, i - after), min(n, i + before + 1)
        window = profile[lo:hi]
        out[i] = np.max(window) if np.isfinite(window).any() else -np.inf
    return out


def smooth(values: np.ndarray, k: int = 7) -> np.ndarray:
    kernel = np.ones(k) / k
    padded = np.pad(values, (k // 2, k // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def trace_top(xs_line, y, z_seed, xs, ys, top):
    j = int(np.clip((y + 1200) // CELL, 0, len(ys) - 1))
    band = top[:, max(0, j - 1):j + 2].max(axis=1)
    surface = np.interp(xs_line, xs, np.where(np.isfinite(band), band, -1e9))
    target = look_ahead(surface + 70, before=9, after=14)
    z = np.maximum(z_seed, target + 0.5 * (z_seed - 200.0))
    z = smooth(z, 9)
    gap = np.clip(z - surface, 1, None)
    return np.column_stack([xs_line, np.full_like(xs_line, y), z]), gap


def trace_side(xs_line, side, y_seed, z, xs, zs, half):
    k = int(np.clip((z + 40) // CELL, 0, len(zs) - 1))
    band = half[:, max(0, k - 1):k + 2].max(axis=1)
    width = np.interp(xs_line, xs, band)
    target = look_ahead(width + 60, before=8, after=12)
    y = smooth(np.maximum(y_seed, target + 0.55 * (y_seed - 560.0)), 9)   # nested layers, not one merged path
    gap = np.clip(y - width, 1, None)
    return np.column_stack([xs_line, side * y, np.full_like(xs_line, z)]), gap


def speed_proxy(path: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """1.0 = free stream. Squeezed lines speed up; sharply deflected leading edges slow down."""
    d = np.gradient(path[:, 1:], axis=0) / DX
    deflection = np.linalg.norm(d, axis=1)
    rising = np.clip(np.gradient(np.linalg.norm(path[:, 1:] - path[0, 1:], axis=1)) / DX, 0, None)
    squeeze = np.exp(-gap / 260.0)
    s = 1.0 + 0.85 * squeeze - 0.9 * np.clip(rising, 0, 1) * (1 - squeeze * 0.4) + 0.15 * deflection
    return np.clip(smooth(s, 5), 0.25, 1.95)


def wake(path: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Behind the rear wing/diffuser: lines rise, spread and curl (illustrative turbulent wake)."""
    out = path.copy()
    d = np.clip((out[:, 0] - 3900.0) / 2600.0, 0, None)
    phase, freq = rng.uniform(0, 2 * np.pi), rng.uniform(3.0, 6.0)
    amp = strength * d ** 1.2
    out[:, 1] += amp * np.sin(phase + freq * d * np.pi) + np.sign(out[:, 1] + 1e-6) * 160 * d
    out[:, 2] += amp * np.cos(phase + freq * d * np.pi) + 320 * d ** 1.1 * (out[:, 2] > 300)
    return out


def main() -> None:
    rng = np.random.default_rng(7)
    points = load_points()
    xs, ys, zs, top, half = envelope(points)
    xs_line = np.arange(X0, X1, DX)
    lines = []
    for y in np.linspace(-620, 620, 15):                      # over nose, cockpit, airbox, rear wing
        for z_seed in (250.0, 330.0, 430.0, 560.0):
            yj, zj = y + rng.normal(0, 18), z_seed + rng.normal(0, 14)
            path, gap = trace_top(xs_line, yj, zj, xs, ys, top)
            lines.append(("top", wake(path, rng, 110.0), gap))
    for side in (-1, 1):                                       # around front wing tips, wheels, sidepods
        for z in (80.0, 170.0, 270.0, 380.0, 500.0, 640.0):
            for y_seed in (600.0, 700.0, 820.0, 960.0):
                zj, yj = z + rng.normal(0, 12), y_seed + rng.normal(0, 16)
                path, gap = trace_side(xs_line, side, yj, zj, xs, zs, half)
                lines.append(("side", wake(path, rng, 140.0), gap))
    for y in np.linspace(-560, 560, 11):                       # under the floor (accelerated)
        path = np.column_stack([xs_line, np.full_like(xs_line, y + rng.normal(0, 10)), np.full_like(xs_line, -18.0)])
        floor = (xs_line > -400) & (xs_line < 3600)
        gap = np.where(floor, 60.0, 900.0)
        lines.append(("floor", wake(path, rng, 90.0), gap))
    out = []
    for family, path, gap in lines:
        speed = speed_proxy(path, gap)
        if family == "floor":
            speed = np.clip(speed + np.where((path[:, 0] > -200) & (path[:, 0] < 3300), 0.35, 0), 0.25, 1.95)
        behind = path[:, 0] > 4000                              # wake slows down
        speed = np.where(behind, np.maximum(0.45, speed - 0.5 * np.clip((path[:, 0] - 4000) / 2000, 0, 1)), speed)
        step = 4
        out.append({"family": family,
                    "points": np.round(path[::step]).astype(int).tolist(),
                    "speed": np.round(speed[::step], 2).tolist()})
    OUT.write_text(json.dumps({
        "note": "Illustrative streamlines traced around the model outline. Not a CFD solution.",
        "units": "model millimetres, z-up (matches the GLB before its root rotation)",
        "flow_direction": [1, 0, 0], "lines": out}, separators=(",", ":")), encoding="utf-8")
    print(f"{len(out)} streamlines -> {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
