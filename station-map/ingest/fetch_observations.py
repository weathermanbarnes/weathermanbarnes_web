#!/usr/bin/env python3
"""Fetch current Bureau of Meteorology observations for the stations in stations.json.

Writes station-map/data/current.json, which the Leaflet page reads. Run from any directory.
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIONS_FILE = ROOT / "stations.json"
OUTPUT_FILE = ROOT / "data" / "current.json"

URL_TEMPLATE = "https://reg.bom.gov.au/fwo/{product}/{product}.{wmo}.json"
USER_AGENT = "weathermanbarnes_web station-map (https://www.weathermanbarnes.com)"
TIMEOUT_SECONDS = 20
RETRIES = 2
OBS_FIELDS = ["air_temp", "apparent_t", "rel_hum", "dewpt", "wind_dir", "wind_spd_kmh"]


def fetch_json(url):
    last_error = None
    for attempt in range(RETRIES + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # network or JSON errors: retry, then report
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise last_error


def latest_observation(payload):
    """Return the newest observation that has an air temperature, or None."""
    rows = payload.get("observations", {}).get("data", [])
    rows = sorted(rows, key=lambda row: row.get("local_date_time_full", ""), reverse=True)
    for row in rows:
        if row.get("air_temp") is not None:
            return row
    return None


def build_station_record(station):
    record = {
        "id": f'{station["product"]}.{station["wmo"]}',
        "name": station["name"],
        "state": station["state"],
        "lat": None,
        "lon": None,
        "observed_local": None,
        "error": None,
    }
    for field in OBS_FIELDS:
        record[field] = None

    url = URL_TEMPLATE.format(product=station["product"], wmo=station["wmo"])
    try:
        obs = latest_observation(fetch_json(url))
        if obs is None:
            raise ValueError("no air temperature in feed")
        record["lat"] = obs.get("lat")
        record["lon"] = obs.get("lon")
        record["observed_local"] = obs.get("local_date_time_full")
        for field in OBS_FIELDS:
            record[field] = obs.get(field)
    except Exception as exc:
        record["error"] = str(exc)
    return record


def main():
    stations = json.loads(STATIONS_FILE.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(build_station_record, stations))

    succeeded = [r for r in records if r["air_temp"] is not None]
    if not succeeded:
        print("No observations fetched; leaving existing data untouched.", file=sys.stderr)
        return 1

    output = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Australian Bureau of Meteorology",
        "stations": records,
    }
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(succeeded)}/{len(records)} stations to {OUTPUT_FILE}")
    for r in records:
        if r["error"]:
            print(f'  {r["id"]} {r["name"]}: {r["error"]}', file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
