#!/usr/bin/env python3
"""Build Australian coastline and state-boundary GeoJSON from Natural Earth 50m data.

Natural Earth data is public domain. Writes coastline.geojson and states.geojson
into the output directory. Run with: python3 fetch_geo.py <out_dir>
"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import shapefile

COAST_URL = "https://naturalearth.s3.amazonaws.com/50m_physical/ne_50m_coastline.zip"
STATES_URL = "https://naturalearth.s3.amazonaws.com/50m_cultural/ne_50m_admin_1_states_provinces.zip"
# lon_min, lat_min, lon_max, lat_max: area around mainland Australia and Tasmania
BBOX = (105.0, -50.0, 165.0, -5.0)
DECIMALS = 4


def read_shapefile(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    stem = next(name[:-4] for name in archive.namelist() if name.endswith(".shp"))
    return shapefile.Reader(
        shp=io.BytesIO(archive.read(stem + ".shp")),
        shx=io.BytesIO(archive.read(stem + ".shx")),
        dbf=io.BytesIO(archive.read(stem + ".dbf")),
    )


def round_coords(value):
    if isinstance(value[0], (int, float)):
        return [round(value[0], DECIMALS), round(value[1], DECIMALS)]
    return [round_coords(item) for item in value]


def intersects_bbox(bbox_shape):
    lon_min, lat_min, lon_max, lat_max = BBOX
    x0, y0, x1, y1 = bbox_shape
    return x1 >= lon_min and x0 <= lon_max and y1 >= lat_min and y0 <= lat_max


def feature_collection(features):
    return {"type": "FeatureCollection", "features": features}


def build_coastline():
    reader = read_shapefile(COAST_URL)
    features = []
    for shape in reader.shapes():
        if not intersects_bbox(shape.bbox):
            continue
        geometry = shape.__geo_interface__
        geometry["coordinates"] = round_coords(geometry["coordinates"])
        features.append({"type": "Feature", "properties": {}, "geometry": geometry})
    return feature_collection(features)


def build_states():
    reader = read_shapefile(STATES_URL)
    fields = [field[0] for field in reader.fields[1:]]
    features = []
    for shape, record in zip(reader.shapes(), reader.records()):
        row = dict(zip(fields, record))
        if row.get("admin") != "Australia":
            continue
        geometry = shape.__geo_interface__
        geometry["coordinates"] = round_coords(geometry["coordinates"])
        features.append({"type": "Feature", "properties": {"name": row.get("name")}, "geometry": geometry})
    return feature_collection(features)


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    coast = build_coastline()
    states = build_states()
    (out / "coastline.geojson").write_text(json.dumps(coast, separators=(",", ":")) + "\n", encoding="utf-8")
    (out / "states.geojson").write_text(json.dumps(states, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"coastline features: {len(coast['features'])}, state features: {len(states['features'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/geo"))
