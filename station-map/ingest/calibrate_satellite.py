#!/usr/bin/env python3
"""Temporary calibration: fit the Himawari full-disk centre and radius against the coastline."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_satellite as fs  # noqa: E402

full = fs.fetch_full_disk()
H0, W0, _ = full.shape
R = full[..., 0].astype(float)
G = full[..., 1].astype(float)
B = full[..., 2].astype(float)
sea = (B - R) > 20
cloud = (R + G + B) / 3 > 170
land = (~sea) & (~cloud)


def shift(a, dy, dx):
    return np.roll(np.roll(a, dy, 0), dx, 1)


edge = np.zeros_like(land)
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        if dy or dx:
            edge |= land & shift(~land, dy, dx)
ed = edge.copy()
for _ in range(2):
    e2 = ed.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            e2 |= shift(ed, dy, dx)
    ed = e2

coast = json.loads((Path(__file__).resolve().parents[1] / "data/geo/coastline.geojson").read_text())
pts = []
for f in coast["features"]:
    g = f["geometry"]
    lines = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
    for ln in lines:
        for lo, la in ln:
            if 112 <= lo <= 154 and -44 <= la <= -10:
                pts.append((lo, la))
pts = np.array(pts)
lon = pts[:, 0]
lat = pts[:, 1]
x, y, visible = fs.scan_angles(lat, lon)


def score(cx, cy, r, theta=fs.DISK_HALF_ANGLE):
    col = cx + (x / theta) * r
    row = cy - (y / theta) * r
    c = np.clip(np.round(col).astype(int), 0, W0 - 1)
    rr = np.clip(np.round(row).astype(int), 0, H0 - 1)
    return float(ed[rr, c].mean())


c0 = W0 / 2
print("source size", W0, H0, "baseline", round(score(c0, c0, c0), 3))
best = (0.0, c0, c0, c0)
for cx in np.arange(c0 - 80, c0 + 81, 8):
    for cy in np.arange(c0 - 80, c0 + 81, 8):
        for r in np.arange(c0 - 80, c0 + 81, 8):
            s = score(cx, cy, r)
            if s > best[0]:
                best = (s, cx, cy, r)
print("coarse best", [round(float(v), 2) for v in best])
s0, bx, by, br = best
best = (s0, bx, by, br)
for cx in np.arange(bx - 8, bx + 8.1, 1):
    for cy in np.arange(by - 8, by + 8.1, 1):
        for r in np.arange(br - 8, br + 8.1, 1):
            s = score(cx, cy, r)
            if s > best[0]:
                best = (s, cx, cy, r)
print("fine best", [round(float(v), 2) for v in best])
print("score at current model", round(score(c0, c0, c0), 3))
