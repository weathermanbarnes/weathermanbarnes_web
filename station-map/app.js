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

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[c]);
}

function formatValue(value, unit) {
  return value === null || value === undefined ? '–' : `${value}${unit}`;
}

function formatObservedTime(local) {
  if (!local || local.length < 12) return '–';
  return `${local.slice(0, 4)}-${local.slice(4, 6)}-${local.slice(6, 8)} ${local.slice(8, 10)}:${local.slice(10, 12)} local time`;
}

function popupHtml(station) {
  return `
    <strong>${escapeHtml(station.name)}</strong> (${escapeHtml(station.state)})<br>
    Temperature: ${formatValue(station.air_temp, '°C')}<br>
    Feels like: ${formatValue(station.apparent_t, '°C')}<br>
    Humidity: ${formatValue(station.rel_hum, '%')}<br>
    Wind: ${formatValue(station.wind_dir, '')} ${formatValue(station.wind_spd_kmh, ' km/h')}<br>
    Observed: ${escapeHtml(formatObservedTime(station.observed_local))}
  `;
}

function markerFor(station) {
  const icon = L.divIcon({
    className: 'temp-marker',
    html: `<span style="background:${tempColor(station.air_temp)}">${station.air_temp.toFixed(1)}°</span>`,
    iconSize: [48, 22],
    iconAnchor: [24, 11],
  });
  return L.marker([station.lat, station.lon], { icon }).bindPopup(popupHtml(station));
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
