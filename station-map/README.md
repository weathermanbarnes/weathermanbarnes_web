# Station map

A Leaflet map of current air temperatures from Australian Bureau of Meteorology (BoM) stations.

## How it works

1. `ingest/fetch_observations.py` fetches each station's current observation feed
   (`https://reg.bom.gov.au/fwo/<product>/<product>.<wmo>.json`) and writes `data/current.json`.
   The fetch runs server-side, so the browser never calls BoM directly.
2. `index.html`, `app.js` and `style.css` load `data/current.json` and draw one temperature marker per station. Clicking a marker opens a chart of the station's recent history from `data/history/<id>.json`: temperature, dewpoint, MSLP, wind direction, gusts, wind speed and rain.
3. `.github/workflows/station-map-update.yml` runs the tests and the fetch every 30 minutes, and commits `data/current.json` when it changes.

## Adding or removing stations

Edit `stations.json`. Each entry needs:

- `name`, `state`: display values
- `product`: BoM observation product ID for the state (for example `IDN60901` for NSW, `IDN60903` for ACT)
- `wmo`: the station's WMO number

## Running locally

```bash
python3 -m unittest discover -s station-map/tests -v
python3 station-map/ingest/fetch_observations.py
python3 -m http.server 8000 --directory station-map
```

Then open http://localhost:8000. The page needs `data/current.json`, so run the fetch first.

## Notes

- The BoM feed is public but unofficial for programmatic use. Keep the polling interval at 30 minutes or longer.
- Stations with no temperature or coordinates in the feed are counted as "unavailable" on the page.
