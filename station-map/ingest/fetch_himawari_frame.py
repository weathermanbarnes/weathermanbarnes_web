#!/usr/bin/env python3
"""Write the latest JMA Himawari full-disk B13 frame time to frame.json.

JMA publishes these frames as Web Mercator tiles, so the map can use them directly.
Run with: python3 fetch_himawari_frame.py <out_dir>
"""
import json
import sys
import urllib.request
from pathlib import Path

FEED_URL = "https://www.jma.go.jp/bosai/himawari/data/satimg/targetTimes_fd.json"
USER_AGENT = "weathermanbarnes_web station-map (https://www.weathermanbarnes.com)"


def latest_frame(frames):
    return max(frames, key=lambda frame: frame["validtime"])


def main(out_dir):
    request = urllib.request.Request(FEED_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        frames = json.loads(response.read().decode("utf-8"))
    frame = latest_frame(frames)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"basetime": frame["basetime"], "validtime": frame["validtime"], "source": "JMA Himawari B13 (IR)"}
    (out / "frame.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Latest Himawari frame: {frame['validtime']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "satellite"))
