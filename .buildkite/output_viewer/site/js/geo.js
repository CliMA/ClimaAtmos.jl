// Geography of the maps: coastlines from a TopoJSON file, latitude and longitude lines, the cells
// of a longitude-latitude grid as polygons for projected maps, and the projections offered.

/** Projections for maps on longitude and latitude; "flat" is the longitude-latitude grid. */
export const PROJECTIONS = [
  ["flat", "Longitude-latitude grid"],
  ["robinson", "Robinson"],
  ["mollweide", "Mollweide"],
  ["natural earth", "Natural Earth"],
  ["orthographic", "Globe (drag to rotate)"],
];

/**
 * The coastlines of a TopoJSON topology, such as Plotly's world_110m.json, as { lon, lat } arrays
 * with null between lines. The arcs are delta-encoded and quantized by the topology's transform.
 */
export function decodeCoastlines(topo, object = "coastlines") {
  const { scale, translate } = topo.transform || { scale: [1, 1], translate: [0, 0] };
  const arcs = topo.arcs.map((arc) => {
    let x = 0;
    let y = 0;
    return arc.map(([dx, dy]) => (topo.transform ? ((x += dx), (y += dy), [x * scale[0] + translate[0], y * scale[1] + translate[1]]) : [dx, dy]));
  });
  const lon = [];
  const lat = [];
  const lines = (g) => (g.type === "LineString" ? [g.arcs] : g.type === "MultiLineString" ? g.arcs : []);
  for (const g of topo.objects[object].geometries) {
    for (const idx of lines(g)) {
      const pts = [];
      for (const i of idx) {
        const a = i >= 0 ? arcs[i] : arcs[~i].slice().reverse();
        pts.push(...(pts.length ? a.slice(1) : a));
      }
      for (const [x, y] of pts) {
        lon.push(x);
        lat.push(y);
      }
      lon.push(null);
      lat.push(null);
    }
  }
  return { lon, lat };
}

/**
 * Coastlines `coast` for a flat map whose longitudes run over `range`: shifted by 360 degrees
 * where the map runs from 0 to 360, and broken where a line jumps across the edge of the map.
 */
export function flatCoast(coast, range) {
  const shift = range[1] > 180;
  const lon = [];
  const lat = [];
  let prev = null;
  for (let k = 0; k < coast.lon.length; k++) {
    let x = coast.lon[k];
    if (x !== null && shift && x < 0) x += 360;
    if (x !== null && prev !== null && Math.abs(x - prev) > 180) {
      lon.push(null);
      lat.push(null);
    }
    lon.push(x);
    lat.push(coast.lat[k]);
    prev = x;
  }
  return { lon, lat };
}

/**
 * Lines of constant x and of constant y every `step` within the box [x0, x1] × [y0, y1], as
 * { lon, lat } with null between lines. With the default box, latitude and longitude lines.
 */
export function graticule(step = 30, [x0, x1] = [-180, 180], [y0, y1] = [-90, 90]) {
  const lon = [];
  const lat = [];
  const n = 90;
  for (let x = Math.ceil(x0 / step) * step; x <= x1; x += step) {
    for (let k = 0; k <= n; k++) (lon.push(x), lat.push(y0 + ((y1 - y0) * k) / n));
    lon.push(null), lat.push(null);
  }
  for (let y = Math.ceil(y0 / step) * step; y <= y1; y += step) {
    if (Math.abs(y) === 90) continue;
    for (let k = 0; k <= n; k++) (lon.push(x0 + ((x1 - x0) * k) / n), lat.push(y));
    lon.push(null), lat.push(null);
  }
  return { lon, lat };
}

/** Cell edges halfway between centers, the outer ones half a spacing out, within [lo, hi]. */
function edges(c, lo, hi) {
  const n = c.length;
  const e = new Array(n + 1);
  for (let i = 1; i < n; i++) e[i] = (c[i - 1] + c[i]) / 2;
  e[0] = n > 1 ? c[0] - (c[1] - c[0]) / 2 : c[0] - 1;
  e[n] = n > 1 ? c[n - 1] + (c[n - 1] - c[n - 2]) / 2 : c[0] + 1;
  return e.map((x) => Math.min(hi, Math.max(lo, x)));
}

const cellCache = new Map();

/**
 * The cells of a longitude-latitude grid as GeoJSON polygons, with id i + nx * j as the map
 * array is ordered, and the center of each. Rings run clockwise, the order of the d3 projections
 * that Plotly uses. Built once per grid.
 */
export function gridCells(lon, lat) {
  const key = `${lon.length}:${lon[0]}:${lon[lon.length - 1]}:${lat.length}:${lat[0]}:${lat[lat.length - 1]}`;
  if (!cellCache.has(key)) {
    const ex = edges(lon, -180, 180);
    const ey = edges(lat, -90, 90);
    const features = [];
    const ids = [];
    const centers = [];
    for (let j = 0; j < lat.length; j++) {
      for (let i = 0; i < lon.length; i++) {
        const id = String(i + lon.length * j);
        ids.push(id);
        centers.push([lon[i], lat[j]]);
        const [w, e, s, n] = [ex[i], ex[i + 1], ey[j], ey[j + 1]];
        if (e - w < 1e-9 || n - s < 1e-9) continue;
        features.push({ type: "Feature", id, properties: {}, geometry: { type: "Polygon", coordinates: [[[w, s], [w, n], [e, n], [e, s], [w, s]]] } });
      }
    }
    cellCache.set(key, { geojson: { type: "FeatureCollection", features }, ids, centers });
  }
  return cellCache.get(key);
}
