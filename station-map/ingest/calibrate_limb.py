#!/usr/bin/env python3
"""Temporary: fit the Earth disk limb in the 4400 px full-disk image."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_satellite as fs  # noqa: E402

full = fs.fetch_full_disk()
bright = full.astype(float).mean(axis=2)
H0, W0 = bright.shape
cx0 = cy0 = H0 / 2
np.save('/tmp/full_disk_bright.npy', bright)
for thr in (30, 60, 100, 150):
    pts = []
    for ang in np.arange(0, 360, 1.0):
        t = np.radians(ang)
        for rad in np.arange(2300, 1500, -1.0):
            x = cx0 + rad * np.cos(t)
            y = cy0 + rad * np.sin(t)
            if not (0 <= x < W0 and 0 <= y < H0):
                continue
            if bright[min(int(round(y)), H0 - 1), min(int(round(x)), W0 - 1)] > thr:
                pts.append((x, y))
                break
    p = np.array(pts)
    A = np.c_[2 * p[:, 0], 2 * p[:, 1], np.ones(len(p))]
    b = (p ** 2).sum(axis=1)
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    r = np.sqrt(c + cx ** 2 + cy ** 2)
    print(f"thr {thr}: n={len(p)} centre=({cx:.1f},{cy:.1f}) radius={r:.1f}")
