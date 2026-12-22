const TEMP_SCALE = [
  { max: 0, color: '#ffffff', text: '#111', label: 'below 0°C' },
  { max: 10, color: '#2c7bb6', text: '#fff', label: '0–10°C' },
  { max: 18, color: '#00a6ca', label: '10–18°C' },
  { max: 25, color: '#7bc96f', label: '18–25°C' },
  { max: 30, color: '#fdae61', label: '25–30°C' },
  { max: 35, color: '#f46d43', label: '30–35°C' },
  { max: 40, color: '#a50026', text: '#fff', label: '35–40°C' },
  { max: Infinity, color: '#ff00ff', text: '#111', label: '40°C and above' },
];

const RAIN_SCALE = [
  { max: 0.2, color: '#e8f1fb', text: '#111', label: 'under 0.2 mm' },
  { max: 1, color: '#9ecae1', text: '#111', label: '0.2–1 mm' },
  { max: 5, color: '#4292c6', text: '#fff', label: '1–5 mm' },
  { max: 10, color: '#2171b5', text: '#fff', label: '5–10 mm' },
  { max: 20, color: '#08519c', text: '#fff', label: '10–20 mm' },
  { max: 50, color: '#4b0082', text: '#fff', label: '20–50 mm' },
  { max: 100, color: '#5e2a8f', text: '#fff', label: '50–100 mm' },
  { max: 200, color: '#7b3fa6', text: '#fff', label: '100–200 mm' },
  { max: Infinity, color: '#b07fd6', text: '#111', label: '200 mm and above' },
];

// Category edges are in knots.
const WIND_SCALE = [
  { max: 5, color: '#e0f3ff', text: '#111' },
  { max: 10, color: '#9ecae1', text: '#111' },
  { max: 20, color: '#4292c6', text: '#fff' },
  { max: 35, color: '#2171b5', text: '#fff' },
  { max: 45, color: '#08519c', text: '#fff' },
  { max: Infinity, color: '#08306b', text: '#fff' },
];

const WIND_UNITS = {
  kt: { label: 'knots', unit: 'kt', fromKmh: (v) => v / 1.852 },
  kmh: { label: 'km/h', unit: 'km/h', fromKmh: (v) => v },
  ms: { label: 'm/s', unit: 'm/s', fromKmh: (v) => v / 3.6 },
};
let windUnit = 'kt';

function windLegendSteps() {
  const { fromKmh, unit } = WIND_UNITS[windUnit];
  const toUnit = (kt) => Math.round(fromKmh(kt * KMH_PER_KT));
  return WIND_SCALE.map((step, i) => {
    const lower = i === 0 ? null : WIND_SCALE[i - 1].max;
    const upper = step.max;
    let label;
    if (lower === null) label = `under ${toUnit(upper)} ${unit}`;
    else if (upper === Infinity) label = `${toUnit(lower)} ${unit} and above`;
    else label = `${toUnit(lower)}–${toUnit(upper)} ${unit}`;
    return { ...step, label };
  });
}

const MODES = {
  temp: {
    label: 'Temperature', title: 'Temperature', scale: TEMP_SCALE,
    value: (s) => s.air_temp, format: (v) => `${v.toFixed(1)}°`,
  },
  rain: {
    label: 'Rain since 9am', title: 'Rain since 9am', scale: RAIN_SCALE,
    value: (s) => s.rain_since_9am, format: (v) => `${v.toFixed(1)} mm`,
  },
  wind: {
    label: 'Wind', title: 'Wind speed', scale: WIND_SCALE,
    note: 'Arrow points in the direction the wind is blowing towards',
    value: (s) => s.wind_spd_kmh, format: (v) => `${Math.round(v)}`,
  },
};
let currentMode = 'temp';
let legendDiv = null;
const stationMarkers = [];
let markerLayer = null;
let outlineLayer = null;

const map = L.map('map').setView([-25.5, 134.5], 4);

const AUSTRALIA_BOUNDS = L.latLngBounds([-46, 110], [-7, 158]);
map.setMaxBounds(AUSTRALIA_BOUNDS);
map.options.maxBoundsViscosity = 1.0;
map.setMinZoom(map.getBoundsZoom(AUSTRALIA_BOUNDS));

const osmLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 10,
  attribution: '&copy; OpenStreetMap contributors | Data: Australian Bureau of Meteorology',
}).addTo(map);


function formatValue(value, unit) {
  return value === null || value === undefined ? '–' : `${value}${unit}`;
}

function formatObservedTime(local) {
  if (!local || local.length < 12) return '–';
  return `${local.slice(0, 4)}-${local.slice(4, 6)}-${local.slice(6, 8)} ${local.slice(8, 10)}:${local.slice(10, 12)} local time`;
}

function summaryText(station) {
  return [
    `Temp ${formatValue(station.air_temp, '°C')}`,
    `Feels like ${formatValue(station.apparent_t, '°C')}`,
    `Humidity ${formatValue(station.rel_hum, '%')}`,
    `Wind ${formatValue(station.wind_dir, '')} ${formatValue(station.wind_spd_kmh, ' km/h')}`,
    `Observed ${formatObservedTime(station.observed_local)}`,
  ].join(' · ');
}

function windIcon(station) {
  const speed = station.wind_spd_kmh;
  const degrees = (COMPASS_DEG[station.wind_dir] + 180) % 360;
  const speedKt = speed === null ? null : speed / KMH_PER_KT;
  const step = speedKt === null ? null : WIND_SCALE.find((s) => speedKt < s.max);
  const background = step ? step.color : '#bbb';
  const color = step ? step.text : '#111';
  const text = speed === null ? '–' : Math.round(WIND_UNITS[windUnit].fromKmh(speed));
  const arrow = degrees === undefined ? '' : `
    <svg viewBox="0 0 60 60" width="60" height="60">
      <g transform="rotate(${degrees} 30 30)">
        <line x1="30" y1="14" x2="30" y2="6" stroke="#1f2937" stroke-width="3"/>
        <polygon points="30,1 25,9 35,9" fill="#1f2937"/>
      </g>
    </svg>`;
  return L.divIcon({
    className: 'wind-marker',
    html: `${arrow}<span class="wind-circle" style="background:${background};color:${color}">${text}</span>`,
    iconSize: [60, 60],
    iconAnchor: [30, 30],
  });
}

function iconFor(station, mode) {
  if (mode === 'wind') return windIcon(station);
  const { scale, value, format } = MODES[mode];
  const v = value(station);
  const step = v === null ? null : scale.find((s) => v < s.max);
  const background = step ? step.color : '#bbb';
  const color = step ? step.text ?? '#111' : '#111';
  const text = v === null ? '–' : format(v);
  return L.divIcon({
    className: 'temp-marker',
    html: `<span style="background:${background};color:${color}">${text}</span>`,
    iconSize: [60, 22],
    iconAnchor: [30, 11],
  });
}

function markerFor(station) {
  const marker = L.marker([station.lat, station.lon], {
    icon: iconFor(station, currentMode), title: station.name,
  }).on('click', () => openChart(station));
  stationMarkers.push({ marker, station });
  return marker;
}

function renderLegend() {
  const isWind = currentMode === 'wind';
  const { title, note } = MODES[currentMode];
  const scale = isWind ? windLegendSteps() : MODES[currentMode].scale;
  const heading = isWind ? `Wind speed (${WIND_UNITS[windUnit].unit})` : title;
  legendDiv.innerHTML = `<strong>${heading}</strong>` + scale.map(
    (step) => `<div><i style="background:${step.color}"></i>${step.label}</div>`
  ).join('') + (note ? `<div class="legend-note">${note}</div>` : '');
}

function addLegend() {
  const legend = L.control({ position: 'bottomright' });
  legend.onAdd = () => {
    legendDiv = L.DomUtil.create('div', 'legend');
    return legendDiv;
  };
  legend.addTo(map);
}

function refreshMarkers() {
  stationMarkers.forEach(({ marker, station }) => marker.setIcon(iconFor(station, currentMode)));
  renderLegend();
}

function setMode(mode) {
  currentMode = mode;
  refreshMarkers();
  document.querySelectorAll('#mode-toggle button').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.mode === mode));
  });
  document.getElementById('wind-units').hidden = mode !== 'wind';
}

function setWindUnit(unit) {
  windUnit = unit;
  refreshMarkers();
  document.querySelectorAll('#wind-units button').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.unit === unit));
  });
}

const SATELLITE_FRAME_URL = 'https://raw.githubusercontent.com/weathermanbarnes/weathermanbarnes_web/satellite/frame.json';
const SATELLITE_PRODUCTS = {
  tc: { path: 'REP/ETC', attribution: 'Himawari true colour: JMA' },
  ir: { path: 'B13/TBB', attribution: 'Himawari infrared (B13): JMA' },
  wv: { path: 'B08/TBB', attribution: 'Himawari water vapour (B08): JMA' },
  enh: { path: 'SND/ETC', attribution: 'Himawari enhanced composite (SND): JMA' },
};
let satelliteProduct = 'tc';
let satelliteLayer = null;
let satelliteLayerProduct = null;

function markPressed(selector, attribute, value) {
  document.querySelectorAll(selector).forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset[attribute] === value));
  });
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

// validtime is yyyymmddhhmmss in UTC.
function formatSatelliteTime(validtime) {
  const t = validtime;
  const utc = `${+t.slice(6, 8)} ${MONTHS[+t.slice(4, 6) - 1]} ${t.slice(0, 4)}, ${t.slice(8, 10)}:${t.slice(10, 12)} UTC`;
  const instant = new Date(Date.UTC(+t.slice(0, 4), +t.slice(4, 6) - 1, +t.slice(6, 8), +t.slice(8, 10), +t.slice(10, 12)));
  const melbourne = instant.toLocaleString('en-AU', {
    timeZone: 'Australia/Melbourne', day: 'numeric', month: 'short', year: 'numeric',
    hour: '2-digit', minute: '2-digit', hour12: false, timeZoneName: 'short',
  });
  return `${utc} · ${melbourne}`;
}

function showSatelliteTime(validtime) {
  const el = document.getElementById('satellite-time');
  el.textContent = `Satellite image valid ${formatSatelliteTime(validtime)}`;
  el.hidden = false;
}

async function loadSatelliteLayer(product) {
  const frame = await (await fetch(`${SATELLITE_FRAME_URL}?v=${Date.now()}`, { cache: 'no-store' })).json();
  showSatelliteTime(frame.validtime);
  const { path, attribution } = SATELLITE_PRODUCTS[product];
  return L.tileLayer(
    `https://www.jma.go.jp/bosai/himawari/data/satimg/${frame.basetime}/fd/${frame.validtime}/${path}/{z}/{x}/{y}.jpg`,
    { maxNativeZoom: 5, maxZoom: 10, attribution }
  );
}

async function setBackground(background) {
  if (background === 'satellite') {
    try {
      if (!satelliteLayer || satelliteLayerProduct !== satelliteProduct) {
        if (satelliteLayer) map.removeLayer(satelliteLayer);
        satelliteLayer = await loadSatelliteLayer(satelliteProduct);
        satelliteLayerProduct = satelliteProduct;
      }
    } catch (error) {
      document.getElementById('status').textContent = `Satellite background unavailable (${error.message}).`;
      return;
    }
    map.removeLayer(osmLayer);
    satelliteLayer.addTo(map);
  } else {
    if (satelliteLayer) map.removeLayer(satelliteLayer);
    osmLayer.addTo(map);
  }
  markPressed('#background-toggle button', 'background', background);
  document.getElementById('satellite-products').hidden = background !== 'satellite';
  if (background !== 'satellite') document.getElementById('satellite-time').hidden = true;
}

function setSatelliteProduct(product) {
  satelliteProduct = product;
  markPressed('#satellite-products button', 'product', product);
  if (document.querySelector('#background-toggle button[aria-pressed="true"]')?.dataset.background === 'satellite') {
    setBackground('satellite');
  }
}

function setOverlayPressed(overlay, on) {
  document.querySelector(`#overlay-toggle button[data-overlay="${overlay}"]`)
    .setAttribute('aria-pressed', String(on));
}

function toggleMarkers(on) {
  if (markerLayer) {
    if (on) markerLayer.addTo(map);
    else map.removeLayer(markerLayer);
  }
  setOverlayPressed('markers', on);
}

async function toggleOutlines(on) {
  if (on && !outlineLayer) {
    try {
      const [coast, states] = await Promise.all(
        ['coastline', 'states'].map((name) => fetch(`data/geo/${name}.geojson`, { cache: 'no-cache' })
          .then((response) => {
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            return response.json();
          }))
      );
      outlineLayer = L.layerGroup([
        L.geoJSON(coast, { style: { color: '#ffd400', weight: 1.6, fill: false } }),
        L.geoJSON(states, { style: { color: '#ffd400', weight: 1.4, fill: false } }),
      ]);
    } catch (error) {
      document.getElementById('status').textContent =
        `Coastlines and state boundaries unavailable (${error.message}).`;
      return;
    }
  }
  if (outlineLayer) {
    if (on) outlineLayer.addTo(map);
    else map.removeLayer(outlineLayer);
  }
  setOverlayPressed('outlines', on);
}

function addModeToggle() {
  const control = L.control({ position: 'topright' });
  control.onAdd = () => {
    const wrapper = L.DomUtil.create('div', 'toggle-wrapper');
    wrapper.innerHTML = `
      <div id="mode-toggle" class="mode-toggle leaflet-bar">
        ${Object.entries(MODES).map(
          ([mode, { label }]) => `<button type="button" data-mode="${mode}">${label}</button>`
        ).join('')}
      </div>
      <div id="wind-units" class="mode-toggle leaflet-bar" hidden>
        ${Object.entries(WIND_UNITS).map(
          ([unit, { label }]) => `<button type="button" data-unit="${unit}">${label}</button>`
        ).join('')}
      </div>
      <div id="background-toggle" class="mode-toggle leaflet-bar">
        <button type="button" data-background="map">Map</button>
        <button type="button" data-background="satellite">Satellite</button>
      </div>
      <div id="satellite-products" class="mode-toggle leaflet-bar" hidden>
        <button type="button" data-product="tc">True colour</button>
        <button type="button" data-product="ir">Infrared</button>
        <button type="button" data-product="wv">Water vapour</button>
        <button type="button" data-product="enh">Enhanced</button>
      </div>
      <div id="overlay-toggle" class="mode-toggle leaflet-bar">
        <button type="button" data-overlay="markers" aria-pressed="true">Markers</button>
        <button type="button" data-overlay="outlines" aria-pressed="false">Coastlines &amp; states</button>
      </div>`;
    L.DomEvent.disableClickPropagation(wrapper);
    wrapper.addEventListener('click', (event) => {
      const button = event.target.closest('button');
      if (!button) return;
      if (button.dataset.mode) setMode(button.dataset.mode);
      if (button.dataset.unit) setWindUnit(button.dataset.unit);
      if (button.dataset.background) setBackground(button.dataset.background);
      if (button.dataset.product) setSatelliteProduct(button.dataset.product);
      if (button.dataset.overlay === 'markers') toggleMarkers(button.getAttribute('aria-pressed') !== 'true');
      if (button.dataset.overlay === 'outlines') toggleOutlines(button.getAttribute('aria-pressed') !== 'true');
    });
    return wrapper;
  };
  control.addTo(map);
}

function render(data) {
  const stations = data.stations.filter((s) => s.lat !== null && s.lon !== null);
  markerLayer = L.featureGroup(stations.map(markerFor)).addTo(map);
  if (stations.length) map.fitBounds(markerLayer.getBounds().pad(0.2));

  const updated = new Date(data.generated_utc).toLocaleString();
  const failed = data.stations.length - stations.length;
  document.getElementById('status').textContent =
    `${stations.length} stations · updated ${updated}` +
    (failed ? ` · ${failed} unavailable` : '');
}

addModeToggle();
addLegend();
setMode('temp');
setWindUnit(windUnit);
markPressed('#background-toggle button', 'background', 'map');
markPressed('#satellite-products button', 'product', satelliteProduct);

const COMPASS_DEG = {
  N: 0, NNE: 22.5, NE: 45, ENE: 67.5, E: 90, ESE: 112.5, SE: 135, SSE: 157.5,
  S: 180, SSW: 202.5, SW: 225, WSW: 247.5, W: 270, WNW: 292.5, NW: 315, NNW: 337.5,
};
const KMH_PER_KT = 1.852;
const CHART_COLORS = {
  temp: '#e00000', dewpt: '#9e9e9e', mslp: '#008000', wind: '#0000ff',
  gust: '#9e9e9e', rain: '#1f77b4', rainOutline: '#0b3d63', rainTotal: '#e00000',
};

function toIsoTime(t) {
  return `${t.slice(0, 4)}-${t.slice(4, 6)}-${t.slice(6, 8)} ${t.slice(8, 10)}:${t.slice(10, 12)}`;
}

function toNumber(value) {
  const n = parseFloat(value);
  return Number.isFinite(n) ? n : null;
}

function kmhToKt(values) {
  return values.map((v) => (v === null ? null : v / KMH_PER_KT));
}


function sixHourTicks(times) {
  const step = 6 * 3600e3;
  const first = localMs(times[0]);
  const last = localMs(times[times.length - 1]);
  const ticks = [];
  for (let ms = Math.ceil(first / step) * step; ms <= last; ms += step) {
    ticks.push(new Date(ms).toISOString().slice(0, 16).replace('T', ' '));
  }
  return ticks;
}

function groupByDay(times) {
  const days = {};
  times.forEach((t, i) => {
    (days[t.slice(0, 8)] ||= []).push(i);
  });
  return Object.values(days);
}

function dailyExtremeAnnotations(times, values, yref) {
  const annotations = [];
  groupByDay(times).forEach((indices) => {
    const valid = indices.filter((i) => values[i] !== null);
    if (!valid.length) return;
    const hi = valid.reduce((a, b) => (values[b] > values[a] ? b : a));
    const lo = valid.reduce((a, b) => (values[b] < values[a] ? b : a));
    [[hi, 18, '#b00000'], [lo, -18, '#0b4f9c']].forEach(([i, shift, color]) => {
      annotations.push({
        x: toIsoTime(times[i]), y: values[i], xref: 'x', yref,
        text: `<b>${values[i].toFixed(1)}</b>`, showarrow: false, yshift: shift,
        font: { size: 13, color },
        bgcolor: 'rgba(255,255,255,0.85)', borderpad: 2,
      });
    });
  });
  return annotations;
}

function localMs(t) {
  return Date.UTC(+t.slice(0, 4), +t.slice(4, 6) - 1, +t.slice(6, 8), +t.slice(8, 10), +t.slice(10, 12));
}

// BoM rain_trace is the rain since 09:00 local, so each 9am-to-9am window starts at zero.
// BoM times mark the end of each accumulation period, so the 09:00 reading closes the previous 9am window.
function periodEndMs(t) {
  return localMs(t) - 60e3;
}

function rainWindowKey(t) {
  return new Date(periodEndMs(t) - 9 * 3600e3).toISOString().slice(0, 10);
}

function hourlyRain(times, trace) {
  const hourly = {};
  let prev = null;
  let prevWindow = null;
  times.forEach((t, i) => {
    const value = trace[i];
    if (value === null) {
      prev = null;
      return;
    }
    const window = rainWindowKey(t);
    let delta;
    if (prev === null) delta = 0;
    else if (window === prevWindow) delta = value - prev;
    else delta = value;
    delta = Math.max(0, delta);
    prev = value;
    prevWindow = window;
    const hour = new Date(periodEndMs(t)).toISOString().slice(0, 13);
    hourly[hour] = (hourly[hour] || 0) + delta;
  });
  return Object.keys(hourly).sort().map((hour) => ({
    x: `${hour.slice(0, 10)} ${hour.slice(11, 13)}:00`, total: hourly[hour],
  }));
}

// The 09:00 reading is the 9am-to-9am total ending that morning, labelled with that day (as BoM does).
function rainWindowTotals(times, trace) {
  return times.flatMap((t, i) => {
    if (t.slice(8, 12) !== '0900' || trace[i] === null) return [];
    return [{ x: `${t.slice(0, 4)}-${t.slice(4, 6)}-${t.slice(6, 8)} 09:00`, total: trace[i] }];
  });
}

function windLineSeries(x, degrees, labels) {
  const out = { x: [], y: [], text: [] };
  let prev = null;
  degrees.forEach((d, i) => {
    // Break the line where direction wraps past north, so it doesn't draw across the chart.
    if (d === null || (prev !== null && Math.abs(d - prev) > 180)) {
      out.x.push(x[i]); out.y.push(null); out.text.push(null);
    }
    prev = d;
    if (d === null) return;
    out.x.push(x[i]); out.y.push(d); out.text.push(labels[i]);
  });
  return out;
}

function buildChart(station, history) {
  const x = history.time.map(toIsoTime);
  const temp = history.air_temp.map(toNumber);
  const dewpt = history.dewpt.map(toNumber);
  const mslp = history.mslp.map(toNumber);
  const windDeg = history.wind_dir.map((d) => (d in COMPASS_DEG ? COMPASS_DEG[d] : null));
  const windLine = windLineSeries(x, windDeg, history.wind_dir);
  const gustKt = kmhToKt(history.gust_kmh.map(toNumber));
  const windKt = kmhToKt(history.wind_spd_kmh.map(toNumber));
  const hourlyRainMm = hourlyRain(history.time, history.rain_trace.map(toNumber));
  const windowTotals = rainWindowTotals(history.time, history.rain_trace.map(toNumber));
  const maxRain = Math.max(0, ...hourlyRainMm.map((d) => d.total), ...windowTotals.map((d) => d.total));

  const traces = [
    { x, y: temp, name: 'Temperature', yaxis: 'y', line: { color: CHART_COLORS.temp, width: 2 } },
    { x, y: dewpt, name: 'Dewpoint', yaxis: 'y', line: { color: CHART_COLORS.dewpt, width: 1.5 } },
    { x, y: mslp, name: 'MSLP', yaxis: 'y2', line: { color: CHART_COLORS.mslp, width: 2 } },
    { ...windLine, name: 'Wind direction', yaxis: 'y3', mode: 'lines',
      line: { color: CHART_COLORS.wind, width: 1.5 }, hoverinfo: 'x+text' },
    { x, y: gustKt, name: 'Gusts (kt)', yaxis: 'y4', mode: 'lines', line: { color: CHART_COLORS.gust, width: 1.5 } },
    { x, y: windKt, name: 'Wind speed (kt)', yaxis: 'y4', mode: 'lines', line: { color: CHART_COLORS.wind, width: 1.5 } },
    { x: hourlyRainMm.map((d) => d.x), y: hourlyRainMm.map((d) => d.total), name: 'Rain (mm/hr)',
      type: 'bar', yaxis: 'y6', width: 3600e3,
      marker: { color: CHART_COLORS.rain, line: { color: CHART_COLORS.rainOutline, width: 1 } } },
    { x, y: history.rain_trace.map(toNumber), name: '24h accumulation (mm)', yaxis: 'y7', mode: 'lines',
      line: { color: CHART_COLORS.rainTotal, width: 2 } },
  ];

  const sixHourly = sixHourTicks(history.time);
  const tickText = sixHourly.map((t) => {
    if (!t.endsWith('00:00')) return t.slice(11, 16);
    const d = new Date(t.replace(' ', 'T') + ':00');
    return d.toLocaleDateString('en-AU', { weekday: 'short', day: '2-digit', month: '2-digit' });
  });

  const annotations = [
    ...dailyExtremeAnnotations(history.time, temp, 'y'),
    ...windowTotals.map((d) => ({
      x: d.x, y: d.total, xref: 'x', yref: 'y7', showarrow: false, yshift: 12,
      text: d.total.toFixed(1), font: { size: 11, color: CHART_COLORS.rainTotal },
    })),
  ];

  const panels = [[0.76, 0.97], [0.53, 0.7], [0.27, 0.44], [0, 0.19]];
  const gridShapes = panels.flatMap(([y0, y1]) => sixHourly.map((t) => {
    const isMidnight = t.endsWith('00:00');
    return {
      type: 'line', xref: 'x', yref: 'paper', x0: t, x1: t, y0, y1,
      line: { color: isMidnight ? '#8c96a0' : '#d5dae0', width: isMidnight ? 1.2 : 0.7 },
    };
  }));

  const axis = (domain, extra = {}) => ({
    domain, showgrid: true, gridcolor: '#e5e5e5', zeroline: false, ...extra,
  });
  const layout = {
    title: {
      text: `${station.name}, ${station.state}<br><span style="font-size:13px">${summaryText(station)}</span>`,
      x: 0.5,
    },
    height: 1050,
    margin: { l: 70, r: 70, t: 110, b: 80 },
    showlegend: false,
    shapes: gridShapes,
    annotations,
    xaxis: { anchor: 'y6', showgrid: false, tickmode: 'array', tickvals: sixHourly, ticktext: tickText },
    yaxis: axis(panels[0], { title: { text: 'Temp [°C]' } }),
    yaxis2: axis(panels[1], { title: { text: 'MSLP [hPa]' } }),
    yaxis3: { overlaying: 'y2', side: 'right', range: [0, 360], tickvals: [0, 90, 180, 270, 360],
      ticktext: ['N', 'E', 'S', 'W', 'N'], showgrid: false },
    yaxis4: axis(panels[2], { title: { text: 'Wind [kt]' }, rangemode: 'tozero' }),
    yaxis6: axis(panels[3], { title: { text: 'Rain [mm/hr]' },
      range: [0, Math.max(1.5, maxRain * 1.2)] }),
    yaxis7: { overlaying: 'y6', side: 'right', showgrid: false, rangemode: 'tozero',
      title: { text: '24h accum [mm]' } },
  };
  return { traces, layout };
}

async function openChart(station) {
  const panel = document.getElementById('chart-panel');
  const chart = document.getElementById('chart');
  panel.hidden = false;
  chart.textContent = 'Loading history…';
  try {
    const response = await fetch(`data/history/${station.id}.json`, { cache: 'no-cache' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const { traces, layout } = buildChart(station, await response.json());
    chart.textContent = '';
    Plotly.newPlot(chart, traces, layout, { responsive: true, displaylogo: false });
  } catch (error) {
    chart.textContent = `Could not load history for ${station.name} (${error.message}).`;
  }
}

function closeChart() {
  const panel = document.getElementById('chart-panel');
  panel.hidden = true;
  Plotly.purge(document.getElementById('chart'));
}

document.getElementById('chart-close').addEventListener('click', closeChart);
document.getElementById('chart-panel').addEventListener('click', (event) => {
  if (event.target.id === 'chart-panel') closeChart();
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !document.getElementById('chart-panel').hidden) closeChart();
});

fetch('data/current.json', { cache: 'no-cache' })
  .then((response) => {
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  })
  .then(render)
  .catch((error) => {
    document.getElementById('status').textContent =
      `Could not load observations (${error.message}).`;
  });
