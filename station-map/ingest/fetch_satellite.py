#!/usr/bin/env python3
"""Build a Himawari background for Australia from the latest NICT full-disk image.

The full-disk image is in the satellite's geostationary projection. This script
resamples it onto a grid that is uniform in Web Mercator latitude, so it lines up
with Leaflet's ImageOverlay. Writes latest.jpg and bounds.json to the output directory.
"""
import io
import json
import math
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

LATEST_URL = "https://himawari8-dl.nict.go.jp/himawari8/img/D531106/latest.json"
TILE_URL = "https://himawari8-dl.nict.go.jp/himawari8/img/D531106/8d/550/{y}/{m}/{d}/{hms}_{col}_{row}.png"
USER_AGENT = "weathermanbarnes_web station-map (https://www.weathermanbarnes.com)"

TILE_SIZE = 550
TILES_PER_SIDE = 8
FULL_DISK_PX = TILE_SIZE * TILES_PER_SIDE

SAT_LON = 140.7
EARTH_EQ_RADIUS = 6378137.0
EARTH_POL_RADIUS = 6356752.3
SAT_DISTANCE = 35785831.0 + EARTH_EQ_RADIUS
DISK_HALF_ANGLE = math.asin(EARTH_EQ_RADIUS / SAT_DISTANCE)
DISK_CENTRE_X = 2140.0
DISK_CENTRE_Y = 2276.0
DISK_RADIUS_PX = 2124.0

BOUNDS = {"north": 0.0, "south": -60.0, "west": 90.0, "east": 180.0}
OUT_WIDTH = 3600


def fetch_bytes(url, retries=2):
    last_error = None
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        except Exception as exc:
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise last_error


def latest_image_time():
    """Return the UTC timestamp of the latest full-disk image as (yyyy, mm, dd, hhmmss, text)."""
    info = json.loads(fetch_bytes(LATEST_URL).decode("utf-8"))
    text = info["date"]
    stamp = text.replace("-", "").replace(":", "").replace(" ", "")
    return stamp[0:4], stamp[4:6], stamp[6:8], stamp[8:14], text


def fetch_full_disk():
    yyyy, mm, dd, hms, _ = latest_image_time()
    full = np.zeros((FULL_DISK_PX, FULL_DISK_PX, 3), dtype=np.uint8)
    jobs = [(row, col) for row in range(TILES_PER_SIDE) for col in range(TILES_PER_SIDE)]

    def fetch_tile(job):
        row, col = job
        url = TILE_URL.format(y=yyyy, m=mm, d=dd, hms=hms, col=col, row=row)
        return row, col, Image.open(io.BytesIO(fetch_bytes(url))).convert("RGB")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for row, col, tile in pool.map(fetch_tile, jobs):
            full[row * TILE_SIZE:(row + 1) * TILE_SIZE, col * TILE_SIZE:(col + 1) * TILE_SIZE] = np.asarray(tile)
    return full


def merc_y(lat_deg):
    return math.log(math.tan(math.pi / 4 + math.radians(lat_deg) / 2))


def lat_from_merc_y(y):
    return np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)


def scan_angles(lat_deg, lon_deg):
    """Geostationary scan angles (x east-west, y north-south, radians) for lat/lon arrays."""
    e2 = (EARTH_EQ_RADIUS ** 2 - EARTH_POL_RADIUS ** 2) / EARTH_EQ_RADIUS ** 2
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg - SAT_LON)
    phi_c = np.arctan((EARTH_POL_RADIUS / EARTH_EQ_RADIUS) ** 2 * np.tan(lat))
    rc = EARTH_POL_RADIUS / np.sqrt(1 - e2 * np.cos(phi_c) ** 2)
    sx = SAT_DISTANCE - rc * np.cos(phi_c) * np.cos(lon)
    sy = -rc * np.cos(phi_c) * np.sin(lon)
    sz = rc * np.sin(phi_c)
    norm = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
    x = np.arcsin(-sy / norm)
    y = np.arctan(sz / sx)
    visible = SAT_DISTANCE * (SAT_DISTANCE - sx) > rc ** 2
    return x, y, visible


def pixel_for_angles(x, y):
    """Map scan angles to full-disk pixel coordinates.

    The disk centre and radius were fitted against the coastline on the 4400 px NICT
    full-disk image (see calibrate_satellite.py), so they are not exactly the image centre.
    """
    col = DISK_CENTRE_X + (x / DISK_HALF_ANGLE) * DISK_RADIUS_PX
    row = DISK_CENTRE_Y - (y / DISK_HALF_ANGLE) * DISK_RADIUS_PX
    return col, row


def build_background(full_disk):
    width = OUT_WIDTH
    north_y, south_y = merc_y(BOUNDS["north"]), merc_y(BOUNDS["south"])
    rows = round(width * (north_y - south_y) / math.radians(BOUNDS["east"] - BOUNDS["west"]))
    lats = lat_from_merc_y(np.linspace(north_y, south_y, rows))[:, None]
    lons = np.linspace(BOUNDS["west"], BOUNDS["east"], width)[None, :]

    x, y, visible = scan_angles(lats, lons)
    col, row = pixel_for_angles(x, y)
    on_disk = visible & (np.hypot(x, y) < DISK_HALF_ANGLE) & np.isfinite(col) & np.isfinite(row)
    col = np.clip(np.round(col).astype(int), 0, FULL_DISK_PX - 1)
    row = np.clip(np.round(row).astype(int), 0, FULL_DISK_PX - 1)
    image = full_disk[row, col]
    image[~on_disk] = 0
    return Image.fromarray(image, mode="RGB")


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    full_disk = fetch_full_disk()
    build_background(full_disk).save(out / "latest.jpg", quality=85)
    *_, text = latest_image_time()
    (out / "bounds.json").write_text(json.dumps({**BOUNDS, "time_utc": text}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote satellite background for {text} UTC to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "satellite"))
