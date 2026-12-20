// Geography of the maps: coastlines from a TopoJSON file, latitude and longitude lines, the cells
// of a longitude-latitude grid as polygons for projected maps, the projections offered, the
// copies and ticks of a map that covers every longitude, and the cubed-sphere net of ClimaCore.

/**
 * Projections for maps on longitude and latitude, by group, the common ones first.
 *
 * `key` is kept between visits, `type` is the projection of Plotly where it differs from the key,
 * and `rotation` turns the globe. The key "flat" is the longitude-latitude grid, drawn without a
 * projection, and the key "cubed sphere" is the cubed-sphere net of ClimaCore (see CUBE_PANELS),
 * which the page draws itself.
 */
export const PROJECTIONS = [
  { key: "flat", label: "Longitude-latitude grid", group: "Common" },
  { key: "cubed sphere", label: "Cubed sphere of ClimaCore", group: "Common" },
  { key: "equal earth", label: "Equal Earth", group: "Common" },
  { key: "robinson", label: "Robinson", group: "Common" },
  { key: "mollweide", label: "Mollweide", group: "Common" },
  { key: "north pole", label: "Globe over the North Pole", group: "Globes", type: "orthographic", rotation: { lon: 0, lat: 90 } },
  { key: "south pole", label: "Globe over the South Pole", group: "Globes", type: "orthographic", rotation: { lon: 0, lat: -90 } },
  { key: "orthographic", label: "Globe (drag to rotate)", group: "Globes" },
  { key: "winkel tripel", label: "Winkel tripel", group: "Less common" },
  { key: "natural earth", label: "Natural Earth", group: "Less common" },
  { key: "hammer", label: "Hammer", group: "Less common" },
  { key: "eckert4", label: "Eckert IV", group: "Less common" },
  { key: "miller", label: "Miller cylindrical", group: "Less common" },
  { key: "sinusoidal", label: "Sinusoidal", group: "Less common" },
  { key: "van der grinten", label: "Van der Grinten", group: "Less common" },
  { key: "aitoff", label: "Aitoff", group: "Less common" },
  { key: "kavrayskiy7", label: "Kavrayskiy VII", group: "Less common" },
  { key: "azimuthal equidistant", label: "Azimuthal equidistant", group: "Unusual" },
  { key: "peirce quincuncial", label: "Peirce quincuncial", group: "Unusual" },
  { key: "guyou", label: "Guyou", group: "Unusual" },
  { key: "bertin1953", label: "Bertin 1953", group: "Unusual" },
  { key: "nicolosi", label: "Nicolosi globular", group: "Unusual" },
  { key: "lagrange", label: "Lagrange", group: "Unusual" },
  { key: "august", label: "August epicycloidal", group: "Unusual" },
  { key: "loximuthal", label: "Loximuthal", group: "Unusual" },
];

/** The projection of Plotly for projection `key`, as the layout of a map takes it. */
export function projectionOf(key) {
  const p = PROJECTIONS.find((x) => x.key === key) || PROJECTIONS.find((x) => x.key === "equal earth");
  return { type: p.type || p.key, ...(p.rotation ? { rotation: p.rotation } : {}) };
}

/**
 * The coastlines of a TopoJSON topology as { lon, lat } arrays with null between lines.
 *
 * The topology is one such as Plotly's world_110m.json. The arcs are delta-encoded and quantized
 * by the topology's transform.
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
 * Coastlines `coast` for a flat map whose longitudes run over `range`.
 *
 * The lines are shifted by 360 degrees where the map runs from 0 to 360, and broken where a line
 * jumps across the edge of the map.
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

const aroundCache = new WeakMap();

/**
 * Coastlines `coast` for the copies of a map whose circle of longitudes starts at `start`.
 *
 * Each line continues across the edge of the circle of longitudes without a break, and is drawn
 * in as many copies, a turn apart, as the span aroundSpan(start) needs.
 */
export function aroundCoast(coast, start) {
  if (!aroundCache.has(coast)) aroundCache.set(coast, new Map());
  const kept = aroundCache.get(coast);
  if (kept.has(start)) return kept.get(start);
  const lon = [];
  let prev = null;
  for (const x of coast.lon) {
    if (x === null) {
      lon.push(null);
      prev = null;
      continue;
    }
    const u = prev === null ? x : x + 360 * Math.round((prev - x) / 360);
    lon.push(u);
    prev = u;
  }
  const finite = lon.filter((x) => x !== null);
  const [lo, hi] = [Math.min(...finite), Math.max(...finite)];
  const out = { lon: [], lat: [] };
  const [from, to] = aroundSpan(start);
  for (let k = Math.ceil((from - hi) / 360); k <= Math.floor((to - lo) / 360); k++) {
    for (let n = 0; n < lon.length; n++) {
      out.lon.push(lon[n] === null ? null : lon[n] + 360 * k);
      out.lat.push(coast.lat[n]);
    }
    out.lon.push(null), out.lat.push(null);
  }
  kept.set(start, out);
  return out;
}

/**
 * Lines of constant x and of constant y every `step` within the box [x0, x1] × [y0, y1].
 *
 * The lines come as { lon, lat } with null between them. With the default box, they are lines of
 * latitude and longitude.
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
 * The cells of a longitude-latitude grid as GeoJSON polygons, and the center of each.
 *
 * The id of a cell is i + nx * j, as the map array is ordered. Rings run clockwise, the order of
 * the d3 projections that Plotly uses. The cells are built once per grid.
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

/**
 * The circle of longitudes `lon`, in degrees, or null if they do not cover every longitude.
 *
 * `lon` lists ascending cell centers.
 * `n` is the number of distinct meridians, which leaves out a last longitude that repeats the
 * first, as in a grid from -180 to 180, and `start` is the western edge of the first cell.
 */
export function lonCircle(lon) {
  const m = lon.length;
  if (m < 3 || !(lon[m - 1] > lon[0])) return null;
  const repeats = Math.abs(lon[m - 1] - lon[0] - 360) < 1e-3;
  const n = repeats ? m - 1 : m;
  const step = repeats ? 360 / n : (lon[m - 1] - lon[0]) / (m - 1);
  if (!repeats && Math.abs(n * step - 360) > step / 2) return null;
  return { n, start: lon[0] - step / 2 };
}

/**
 * The shifts, in degrees, of the copies of a map that covers every longitude.
 *
 * A drag can move the view by as much as the width of the plot, up to a turn, so the copies reach
 * two turns to each side of the middle copy, whose circle of longitudes contains the center of
 * the view.
 */
export const TURNS = [-720, -360, 0, 360, 720];

/** The span of longitudes that the copies of a map cover, for a circle that starts at `start`. */
export const aroundSpan = (start) => [start + TURNS[0], start + 360 + TURNS[TURNS.length - 1]];

/** `x` in degrees, moved by whole turns into the circle [start, start + 360). */
const intoCircle = (x, start) => x - 360 * Math.floor((x - start) / 360);

/**
 * Ticks of longitude for an axis that shows `range` of the copies of a map.
 *
 * `start` is the western edge of the circle of longitudes of the map.
 * The ticks cover every copy (see TURNS), at a spacing of at least a seventh of the width of
 * `range`.
 * Each tick is labeled with its longitude in the convention of the data: from -180 to 180 for a
 * circle that starts near -180, and from 0 to 360 for one that starts near 0, with 180 for the
 * meridian opposite to 0.
 */
export function lonTicks(range, start) {
  const width = Math.abs(range[1] - range[0]);
  const step = [1, 2, 5, 10, 15, 30, 45, 60, 90].find((s) => s >= width / 7) ?? 180;
  const base = Math.round(start / 180) * 180;
  const tickvals = [];
  const ticktext = [];
  const [lo, hi] = aroundSpan(start);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    tickvals.push(v);
    const lon = Math.round(intoCircle(v, base) * 1000) / 1000 || 0;
    ticktext.push(String(lon === -180 ? 180 : lon));
  }
  return { step, tickvals, ticktext };
}

/**
 * The six panels of the cubed sphere of ClimaCore, laid out as a net.
 *
 * `panel` is the number that ClimaCore gives the panel.
 * `center`, `right` and `up` are the center of the panel and the directions to the right and up in
 * the net, as unit vectors in the Cartesian frame of ClimaCore, whose x1 axis points to longitude
 * 0 on the equator and x3 to the North Pole.
 * `at` is the center of the panel in the net, in degrees.
 * The four panels on the equator lie in a row with north up, and the polar panels lie above and
 * below panel 1.
 * A panel spans 90 degrees of its equiangular coordinates, so that on the equator x in the net
 * equals the longitude, from -135 to 225 degrees.
 * The net is not the layout of ClimaCore's documentation: relative to the panel coordinates of
 * ClimaCore, panel 3 is turned a quarter turn counterclockwise and panels 4 and 5 a quarter turn
 * clockwise, and panels 1, 2 and 6 are not turned.
 */
export const CUBE_PANELS = [
  { panel: 1, center: [1, 0, 0], right: [0, 1, 0], up: [0, 0, 1], at: [0, 0] },
  { panel: 2, center: [0, 1, 0], right: [-1, 0, 0], up: [0, 0, 1], at: [90, 0] },
  { panel: 3, center: [0, 0, 1], right: [0, 1, 0], up: [-1, 0, 0], at: [0, 90] },
  { panel: 4, center: [-1, 0, 0], right: [0, -1, 0], up: [0, 0, 1], at: [180, 0] },
  { panel: 5, center: [0, -1, 0], right: [1, 0, 0], up: [0, 0, 1], at: [-90, 0] },
  { panel: 6, center: [0, 0, -1], right: [0, 1, 0], up: [1, 0, 0], at: [0, -90] },
];

const DEG = Math.PI / 180;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const normalize = (p) => {
  const r = Math.hypot(p[0], p[1], p[2]);
  return [p[0] / r, p[1] / r, p[2] / r];
};
const toUnit = (lon, lat) => [Math.cos(lat * DEG) * Math.cos(lon * DEG), Math.cos(lat * DEG) * Math.sin(lon * DEG), Math.sin(lat * DEG)];

/** The index into CUBE_PANELS of the panel that contains unit vector `p`, as ClimaCore assigns it. */
function panelOf(p) {
  const [a, b, c] = [Math.abs(p[0]), Math.abs(p[1]), Math.abs(p[2])];
  if (a >= b && a >= c) return p[0] > 0 ? 0 : 3;
  if (b >= c) return p[1] > 0 ? 1 : 4;
  return p[2] > 0 ? 2 : 5;
}

/** The position in the net of unit vector `p`, on panel `k` (an index into CUBE_PANELS). */
function netOf(p, k) {
  const q = CUBE_PANELS[k];
  const c = dot(p, q.center);
  return [q.at[0] + Math.atan2(dot(p, q.right), c) / DEG, q.at[1] + Math.atan2(dot(p, q.up), c) / DEG];
}

/** The panel (an index into CUBE_PANELS) and the position { x, y } in the net of `lon`, `lat`. */
export function toCube(lon, lat) {
  const p = toUnit(lon, lat);
  const k = panelOf(p);
  const [x, y] = netOf(p, k);
  return { k, x, y };
}

/**
 * Lines `xy` ({ lon, lat } with null between lines) as { x, y } in the cubed-sphere net.
 *
 * A segment that passes from one panel to another is cut at the edge between them, which a
 * bisection along the segment finds, so that each panel draws the line up to its edge.
 */
export function cubeLines(xy) {
  const x = [];
  const y = [];
  const put = ([a, b]) => (x.push(a), y.push(b));
  let prev = null;
  for (let n = 0; n < xy.lon.length; n++) {
    if (xy.lon[n] === null || xy.lat[n] === null) {
      x.push(null), y.push(null);
      prev = null;
      continue;
    }
    const p = toUnit(xy.lon[n], xy.lat[n]);
    const k = panelOf(p);
    for (let cuts = 0; prev && prev.k !== k && cuts < 3; cuts++) {
      let [a, b] = [prev.p, p];
      for (let it = 0; it < 30; it++) {
        const mid = normalize([a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        if (panelOf(mid) === prev.k) a = mid;
        else b = mid;
      }
      put(netOf(a, prev.k));
      x.push(null), y.push(null);
      prev = { p: b, k: panelOf(b) };
      put(netOf(b, prev.k));
    }
    put(netOf(p, k));
    prev = { p, k };
  }
  return { x, y };
}

/** The outline of each panel of the net, as one line with null between panels. */
export function cubeOutline() {
  const x = [];
  const y = [];
  for (const { at } of CUBE_PANELS) {
    for (const [dx, dy] of [[-45, -45], [45, -45], [45, 45], [-45, 45], [-45, -45]]) x.push(at[0] + dx), y.push(at[1] + dy);
    x.push(null), y.push(null);
  }
  return { x, y };
}

/** The index of the value of ascending array `a` nearest to `v`. */
function nearest(a, v) {
  let [lo, hi] = [0, a.length - 1];
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (a[mid] <= v) lo = mid;
    else hi = mid;
  }
  return Math.abs(a[hi] - v) < Math.abs(a[lo] - v) ? hi : lo;
}

const cubeCache = new Map();

/**
 * The cell of the grid `lon`, `lat` nearest to the center of each pixel of the cubed-sphere net.
 *
 * A cell is an index i + nx * j, or -1 where the grid does not reach.
 * Each panel has `n` by `n` pixels, equally spaced in its equiangular coordinates; pixel (r, c),
 * with r counted upward, of panel k is entry (k * n + r) * n + c.
 * The cells are found once per grid and `n`.
 */
export function cubeCells(lon, lat, n) {
  const key = `${n}:${lon.length}:${lon[0]}:${lon[lon.length - 1]}:${lat.length}:${lat[0]}:${lat[lat.length - 1]}`;
  if (cubeCache.has(key)) return cubeCache.get(key);
  const nx = lon.length;
  const circle = lonCircle(lon);
  const up = lat[lat.length - 1] >= lat[0];
  const ys = up ? Array.from(lat) : Array.from(lat).reverse();
  const half = (a) => (a.length > 1 ? Math.abs(a[1] - a[0]) / 2 : 0.5);
  const [x0, x1] = [lon[0] - half(lon), lon[nx - 1] + half(lon)];
  const [y0, y1] = [ys[0] - half(ys), ys[ys.length - 1] + half(ys)];
  const cells = new Int32Array(6 * n * n).fill(-1);
  for (let k = 0; k < 6; k++) {
    const q = CUBE_PANELS[k];
    for (let r = 0; r < n; r++) {
      const b = Math.tan((-45 + ((r + 0.5) * 90) / n) * DEG);
      for (let c = 0; c < n; c++) {
        const a = Math.tan((-45 + ((c + 0.5) * 90) / n) * DEG);
        const p = normalize([0, 1, 2].map((d) => q.center[d] + a * q.right[d] + b * q.up[d]));
        const la = Math.asin(Math.max(-1, Math.min(1, p[2]))) / DEG;
        let lo = Math.atan2(p[1], p[0]) / DEG;
        let i;
        if (circle) {
          lo = intoCircle(lo, circle.start);
          i = nearest(lon, lo);
          // Past the last meridian, the nearest cell may be the first, a turn later.
          if (i === nx - 1 && Math.abs(lon[0] + 360 - lo) < Math.abs(lon[i] - lo)) i = 0;
          if (i >= circle.n) i = 0;
        } else {
          lo = [lo - 360, lo, lo + 360].find((v) => v >= x0 && v <= x1);
          if (lo === undefined) continue;
          i = nearest(lon, lo);
        }
        if (la < y0 || la > y1) continue;
        const jj = nearest(ys, la);
        const j = up ? jj : lat.length - 1 - jj;
        cells[(k * n + r) * n + c] = i + nx * j;
      }
    }
  }
  cubeCache.set(key, cells);
  return cells;
}
