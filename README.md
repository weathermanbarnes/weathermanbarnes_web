# www.weathermanbarnes.com

This repository contains all the files and scripts used to generate data for weathermanbarnes.com

## Station map

[`station-map/`](station-map/) is a Leaflet map of current Bureau of Meteorology station temperatures. A scheduled workflow (`.github/workflows/station-map-update.yml`) refreshes `station-map/data/current.json` every 30 minutes. See the [station map README](station-map/README.md) for details.
