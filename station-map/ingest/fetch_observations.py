#!/usr/bin/env python3
"""Fetch current Bureau of Meteorology observations for the stations in stations.json.

Writes station-map/data/current.json, which the Leaflet page reads. Run from any directory.
"""
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIONS_FILE = ROOT / "stations.json"
OUTPUT_FILE = ROOT / "data" / "current.json"
HISTORY_DIR = ROOT / "data" / "history"

URL_TEMPLATE = "https://reg.bom.gov.au/fwo/{product}/{product}.{wmo}.json"
USER_AGENT = "weathermanbarnes_web station-map (https://www.weathermanbarnes.com)"
TIMEOUT_SECONDS = 20
RETRIES = 2
OBS_FIELDS = ["air_temp", "apparent_t", "rel_hum", "dewpt", "wind_dir", "wind_spd_kmh"]
HISTORY_FIELDS = {
    "air_temp": "air_temp",
    "dewpt": "dewpt",
    "mslp": "press_msl",
    "wind_dir": "wind_dir",
    "wind_spd_kmh": "wind_spd_kmh",
    "gust_kmh": "gust_kmh",
    "rain_trace": "rain_trace",
}
HISTORY_DAYS = 7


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


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def latest_observation(payload):
    """Return the newest observation that has an air temperature, or None."""
    rows = payload.get("observations", {}).get("data", [])
    rows = sorted(rows, key=lambda row: row.get("local_date_time_full", ""), reverse=True)
    for row in rows:
        if row.get("air_temp") is not None:
            return row
    return None


def history_from_rows(rows):
    """Return columnar history (oldest first) for the chart; missing values are None."""
    rows = sorted(
        (r for r in rows if r.get("local_date_time_full")),
        key=lambda row: row["local_date_time_full"],
    )
    history = {"time": [r["local_date_time_full"] for r in rows]}
    for field, source in HISTORY_FIELDS.items():
        history[field] = [r.get(source) for r in rows]
    return history


def merge_history(existing, new):
    """Combine stored and new rows by timestamp, keeping only the last HISTORY_DAYS days."""
    by_time = {}
    for source in (existing, new):
        if not source or not source.get("time"):
            continue
        for i, t in enumerate(source["time"]):
            by_time[t] = {
                field: (source.get(field) or [None] * len(source["time"]))[i]
                for field in HISTORY_FIELDS
            }
    if not by_time:
        return None
    latest = datetime.strptime(max(by_time), "%Y%m%d%H%M%S")
    cutoff = (latest - timedelta(days=HISTORY_DAYS)).strftime("%Y%m%d%H%M%S")
    times = sorted(t for t in by_time if t >= cutoff)
    merged = {"time": times}
    for field in HISTORY_FIELDS:
        merged[field] = [by_time[t][field] for t in times]
    return merged


def station_id(station):
    return f'{station["product"]}.{station["wmo"]}'


def fetch_station(station):
    """Return (current record, history) for one station. Failures are recorded, not raised."""
    record = {
        "id": station_id(station),
        "name": station["name"],
        "state": station["state"],
        "lat": None,
        "lon": None,
        "observed_local": None,
        "bom_name": None,
        "rain_since_9am": None,
        "error": None,
    }
    for field in OBS_FIELDS:
        record[field] = None

    url = URL_TEMPLATE.format(product=station["product"], wmo=station["wmo"])
    history = None
    try:
        payload = fetch_json(url)
        rows = payload.get("observations", {}).get("data", [])
        history = history_from_rows(rows)
        obs = latest_observation(payload)
        if obs is None:
            raise ValueError("no air temperature in feed")
        record["lat"] = obs.get("lat")
        record["lon"] = obs.get("lon")
        record["observed_local"] = obs.get("local_date_time_full")
        record["bom_name"] = obs.get("name")
        record["rain_since_9am"] = to_float(obs.get("rain_trace"))
        for field in OBS_FIELDS:
            record[field] = obs.get(field)
    except Exception as exc:
        record["error"] = str(exc)
    return record, history


def main():
    stations = json.loads(STATIONS_FILE.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(fetch_station, stations))
    records = [record for record, _ in results]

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

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    for record, history in results:
        path = HISTORY_DIR / f'{record["id"]}.json'
        existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        merged = merge_history(existing, history)
        if merged:
            path.write_text(json.dumps(merged, separators=(",", ":")) + "\n", encoding="utf-8")

    print(f"Wrote {len(succeeded)}/{len(records)} stations to {OUTPUT_FILE}")
    for r in records:
        if r["error"]:
            print(f'  {r["id"]} {r["name"]}: {r["error"]}', file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
