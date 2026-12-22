const TEMP_SCALE = [
  { max: 10, color: '#2c7bb6', label: 'below 10°C' },
  { max: 18, color: '#00a6ca', label: '10–18°C' },
  { max: 25, color: '#7bc96f', label: '18–25°C' },
  { max: 30, color: '#fdae61', label: '25–30°C' },
  { max: 35, color: '#f46d43', label: '30–35°C' },
  { max: Infinity, color: '#a50026', label: '35°C and above' },
];

const map = L.map('map').setView([-25.5, 134.5], 4);

L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
  maxZoom: 10,
  attribution: '&copy; OpenStreetMap contributors | Data: Australian Bureau of Meteorology',
}).addTo(map);

function tempColor(t) {
  return TEMP_SCALE.find((step) => t < step.max).color;
}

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

function markerFor(station) {
  const icon = L.divIcon({
    className: 'temp-marker',
    html: `<span style="background:${tempColor(station.air_temp)}">${station.air_temp.toFixed(1)}°</span>`,
    iconSize: [48, 22],
    iconAnchor: [24, 11],
  });
  return L.marker([station.lat, station.lon], { icon, title: station.name })
    .on('click', () => openChart(station));
}

function addLegend() {
  const legend = L.control({ position: 'bottomright' });
  legend.onAdd = () => {
    const div = L.DomUtil.create('div', 'legend');
    div.innerHTML = '<strong>Temperature</strong>' + TEMP_SCALE.map(
      (step) => `<div><i style="background:${step.color}"></i>${step.label}</div>`
    ).join('');
    return div;
  };
  legend.addTo(map);
}

function render(data) {
  const stations = data.stations.filter(
    (s) => s.air_temp !== null && s.lat !== null && s.lon !== null
  );
  const layer = L.featureGroup(stations.map(markerFor)).addTo(map);
  if (stations.length) map.fitBounds(layer.getBounds().pad(0.2));

  const updated = new Date(data.generated_utc).toLocaleString();
  const failed = data.stations.length - stations.length;
  document.getElementById('status').textContent =
    `${stations.length} stations · updated ${updated}` +
    (failed ? ` · ${failed} unavailable` : '');
}

addLegend();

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
    { x, y: windKt, name: 'Wind speed (kt)', yaxis: 'y5', mode: 'lines', line: { color: CHART_COLORS.wind, width: 1.5 } },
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
      x: d.x, y: Math.max(1.5, maxRain * 1.2) * 0.9, xref: 'x', yref: 'y6', showarrow: false,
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
    yaxis4: axis(panels[2], { title: { text: 'Gusts [kt]' } }),
    yaxis5: { overlaying: 'y4', side: 'right', showgrid: false, title: { text: 'Wind speed [kt]' } },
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
