// Plotly figures, built from decoded variables (see blob.js). Each function takes the options of
// style.js as its last argument and returns { data, layout, caption } with `auto`, the automatic
// color range, for a colored field; { empty: reason } for a figure that cannot be drawn; or
// { hide: true } for a figure that the variable does not need. The caption is the title, which
// the page shows above the figure. None of them reads or changes the page.

import { plane, line, turn, nanstats, diffstats, subtract, finiteOrNull } from "./kernels.js";
import { fmt, niceStep, upTo, timeAxis, heightAxis, distanceAxis, dateLabel } from "./format.js";
import { comparable } from "./compare.js";
import { flatCoast, graticule, gridCells } from "./geo.js";
import { figureOptions, layout, axisTitle, verticalAxis, verticalScale, valueAxis, quantity, colored, colorbar, logValues } from "./style.js";

// The text of a difference that is zero everywhere, in place of a figure of one color.
const SAME = "This build and the baseline agree here, so the difference is zero everywhere.";

/** Times of a product, after any subsampling, in seconds. */
function productTimes(v, p) {
  const t = v.coords.time.values;
  return p.time_index ? p.time_index.map((i) => t[i]) : Array.from(t);
}

/**
 * The field of product `name` that a heatmap shows in `mode` ("pr", "base" or "diff"), with its
 * colors. A field has one color range over both builds, so that switching between them compares
 * like with like; a difference has a range symmetric about zero.
 */
function field(o, pv, bv, name, mode) {
  const p = pv.products[name];
  const b = bv?.products[name];
  if (mode === "diff") {
    const c = comparable(pv, bv, name);
    if (!c.ok) return { empty: c.why };
    const d = subtract(p.data, b.data);
    const m = diffstats(p.data, b.data).maxabs;
    if (!Number.isFinite(m)) return { empty: "Neither build has a finite value here." };
    if (m === 0) return { empty: SAME };
    return colored(o, { data: d, zmin: -m, zmax: m, kind: "diff", label: "difference" }, [d], [-m, m]);
  }
  if (mode === "base" && !b) return { empty: "The baseline does not have this product." };
  const src = mode === "base" ? b : p;
  const other = b && b.shape.join() === p.shape.join() ? b.data : null;
  const s1 = nanstats(p.data);
  const s2 = other ? nanstats(other) : s1;
  if (!Number.isFinite(s1.min) && !Number.isFinite(s2.min)) return { empty: "This field has no finite value." };
  const zmin = Math.min(...[s1.min, s2.min].filter(Number.isFinite));
  const zmax = Math.max(...[s1.max, s2.max].filter(Number.isFinite));
  const label = mode === "base" ? "baseline" : "this build";
  return colored(o, { data: src.data, zmin, zmax, kind: "field", label }, [p.data, other], [zmin, zmax]);
}

/**
 * A heatmap of field `f` of variable `v` over `x` and `y`; `rowsOf` arranges an array of the
 * field as rows over y.
 */
function heatmap(o, x, y, rowsOf, f, v, extra = {}) {
  const tr = {
    type: "heatmap",
    x,
    y,
    z: rowsOf(f.data),
    zmin: f.zmin,
    zmax: f.zmax,
    colorscale: f.colorscale,
    reversescale: Boolean(f.reversescale),
    colorbar: colorbar(o, f, v.meta.units),
    hoverongaps: false,
    ...extra,
  };
  if (f.original) {
    // The hover shows the values, not their logarithms.
    tr.customdata = rowsOf(f.original);
    tr.hovertemplate = (tr.hovertemplate || "%{x}<br>%{y}<br>%{z:.4g}<extra></extra>").replace("%{z:.4g}", "%{customdata:.4g}");
  }
  return tr;
}

/**
 * A time series of this build and the baseline, with their difference below, of the domain mean
 * or of level `zIndex` of a profile. A series with a single output time becomes a comparison of
 * the two values instead.
 */
export function seriesFigure(pv, bv, { zIndex = null, heading = "" } = {}, opts) {
  const o = figureOptions(opts);
  const c = o.colors;
  const t = timeAxis(pv.coords.time.values);
  const pick = (v) => {
    const s = v.products.series;
    return s.dims.length === 2 ? line(s.data, s.shape, 1, [zIndex ?? 0, 0]) : Array.from(s.data, finiteOrNull);
  };
  const a = pick(pv);
  const b = bv && bv.products.series ? pick(bv) : null;
  if (a.length === 1) {
    const at = dateLabel(pv.coords.time.since, pv.coords.time.values[0]) ?? `${fmt(t.values[0])} ${t.unit}`;
    return pointFigure(o, pv, a[0], b && b.length === 1 ? b[0] : null, `${heading}, the single output time (${at})`);
  }
  const mode = a.length <= 60 ? "lines+markers" : "lines";
  const lv = logValues(o, [a, b], quantity(pv));
  const data = [{ type: "scatter", mode, name: "this build", x: t.values, y: lv.arrays[0], line: { color: c.pr, width: 2 }, marker: { size: 5 } }];
  const lay = layout(o, { xaxis: axisTitle(`time (${t.unit})`), yaxis: { ...axisTitle(lv.label), ...valueAxis(o, lv.arrays) } });
  if (b) {
    const tb = Array.from(bv.coords.time.values, (x) => x / t.factor);
    data.push({ type: "scatter", mode, name: "baseline", x: tb, y: lv.arrays[1], line: { color: c.base, width: 1.5, dash: "dash" }, marker: { size: 4, symbol: "circle-open" } });
    if (comparable(pv, bv, "series").ok) {
      const d = a.map((x, i) => (x === null || b[i] === null ? null : x - b[i]));
      data.push({ type: "scatter", mode, name: "difference", x: t.values, y: d, yaxis: "y2", line: { color: c.diff, width: 1.5 }, marker: { size: 4 } });
      lay.yaxis.domain = [0.36, 1];
      lay.yaxis2 = { domain: [0, 0.26], gridcolor: c.grid, zeroline: true, zerolinecolor: c.muted, title: { text: "difference", standoff: 8 }, automargin: true, exponentformat: "power", showexponent: "all" };
      lay.xaxis.anchor = "y2";
    }
  }
  return { caption: heading, data, layout: lay };
}

/** The value of this build and of the baseline at a single output time, side by side. */
function pointFigure(o, pv, a0, b0, heading) {
  const lv = logValues(o, [[a0], b0 === null ? null : [b0]], quantity(pv));
  const a = lv.arrays[0][0];
  const b = b0 === null ? null : lv.arrays[1][0];
  const rows = [["this build", a, o.colors.pr]];
  if (b !== null) rows.push(["baseline", b, o.colors.base]);
  const data = rows.map(([name, x, color]) => ({
    type: "scatter",
    mode: "markers+text",
    name,
    x: [x],
    y: [name],
    text: [fmt(x)],
    textposition: "top center",
    textfont: { color },
    marker: { size: 14, color },
    hovertemplate: `${name}: %{x:.6g}<extra></extra>`,
  }));
  const vals = rows.map((r) => r[1]).filter((x) => x !== null);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const pad = hi > lo ? (hi - lo) * 0.6 : Math.abs(hi) * 0.01 || 1;
  const note = b0 !== null && a0 !== null ? `difference ${fmt(a0 - b0)}${b0 !== 0 ? ` (${fmt((100 * (a0 - b0)) / Math.abs(b0))} %)` : ""}` : "";
  const log = o.scale.values === "log" && lo > 0;
  return {
    caption: note ? `${heading}; ${note}` : heading,
    data,
    layout: layout(o, {
      height: 230,
      showlegend: false,
      margin: { l: 90, r: 20, t: 20, b: 50 },
      xaxis: log
        ? { ...axisTitle(lv.label), type: "log", range: [Math.log10(lo) - 0.3, Math.log10(hi) + 0.3] }
        : { ...axisTitle(lv.label), type: "linear", range: [lo - pad, hi + pad] },
      yaxis: { autorange: "reversed", fixedrange: true },
    }),
  };
}

/** The horizontal mean of a field in height and time, for a column or a domain mean. */
export function timeHeightFigure(pv, bv, mode, opts) {
  const o = figureOptions(opts);
  if (pv.coords.time.values.length < 2) return { hide: true };
  const f = field(o, pv, bv, "series", mode);
  if (f.empty) return { empty: f.empty };
  const p = pv.products.series;
  const t = timeAxis(pv.coords.time.values);
  const z = heightAxis(pv.coords[p.dims[0]].values, pv.coords[p.dims[0]].units);
  // Rows over height, columns over time. The rows are turned here rather than with Plotly's
  // `transpose`, which turns the colors but not the values behind the hover text.
  const tr = heatmap(o, t.values, z.values, (d) => turn(plane(d, p.shape)), f, pv, {
    hovertemplate: `%{x:.3g} ${t.unit}<br>%{y:.3g} ${z.unit}<br>%{z:.4g}<extra></extra>`,
  });
  return {
    caption: `${f.label}, height against time`,
    auto: f.auto,
    data: [tr],
    layout: layout(o, { xaxis: axisTitle(`time (${t.unit})`), yaxis: verticalAxis(o, z) }),
  };
}

/** A vertical profile at the time with index `ti`, this build against the baseline. */
export function profileFigure(pv, bv, ti, opts) {
  const o = figureOptions(opts);
  const p = pv.products.series;
  const zc = pv.coords[p.dims[0]];
  const z = heightAxis(zc.values, zc.units);
  const t = timeAxis(pv.coords.time.values);
  const at = pv.coords.time.values[ti];
  let xb = null;
  let bz = null;
  const bs = bv?.products.series;
  if (bs && bs.dims.length === 2) {
    // The baseline profile at the output time nearest to this one.
    const bt = bv.coords.time.values;
    let bi = 0;
    for (let i = 1; i < bt.length; i++) if (Math.abs(bt[i] - at) < Math.abs(bt[bi] - at)) bi = i;
    bz = heightAxis(bv.coords[p.dims[0]].values, zc.units);
    xb = line(bs.data, bs.shape, 0, [0, bi]);
  }
  const lv = logValues(o, [line(p.data, p.shape, 0, [0, ti]), xb], quantity(pv));
  const data = [{ type: "scatter", mode: "lines", name: "this build", x: lv.arrays[0], y: z.values, line: { color: o.colors.pr, width: 2 } }];
  if (xb) data.push({ type: "scatter", mode: "lines", name: "baseline", x: lv.arrays[1], y: bz.values, line: { color: o.colors.base, width: 1.5, dash: "dash" } });
  return {
    caption: `profile at ${fmt(at / t.factor)} ${t.unit}`,
    data,
    layout: layout(o, { xaxis: { ...axisTitle(lv.label), ...valueAxis(o, lv.arrays) }, yaxis: verticalAxis(o, z) }),
  };
}

/** A line over the map, such as a coastline or a grid line, which the hover skips. */
const lineOver = (type, xy, color, width) => ({
  type,
  mode: "lines",
  ...(type === "scatter" ? { x: xy.lon, y: xy.lat } : { lon: xy.lon, lat: xy.lat }),
  line: { color, width },
  hoverinfo: "skip",
  showlegend: false,
  connectgaps: false,
});

/** The ring that marks the selected point of a map. */
const ring = (o) => ({ symbol: "circle-open", size: 12, color: o.colors.ink, line: { width: 2 } });

/**
 * A map at level `li` (an index into the product's levels) and stored time `si`. `planes` holds
 * the map of this build and of the baseline at that level and time ({ pr, base }), `projection`
 * names one of geo.PROJECTIONS, and `probe` ({ i, j }) marks a selected point.
 */
export function mapFigure(pv, bv, mode, li, si, planes, projection = "flat", probe = null, opts) {
  const o = figureOptions(opts);
  const c = o.colors;
  const p = pv.products.maps;
  const [xd, yd] = p.dims;
  const [nx, ny] = p.shape;
  const bp = bv?.products.maps;
  const sameGrid = bp && bp.shape.join() === p.shape.join();
  let data, zmin, zmax, label;
  if (mode === "diff") {
    const cmp = comparable(pv, bv, "maps");
    if (!cmp.ok) return { empty: cmp.why };
    if (!planes.base) return { empty: "The baseline map did not load." };
    data = subtract(planes.pr, planes.base);
    const m = diffstats(planes.pr, planes.base).maxabs;
    if (!Number.isFinite(m)) return { empty: "Neither build has a finite value on this map." };
    if (m === 0) return { empty: SAME };
    [zmin, zmax, label] = [-m, m, "difference"];
  } else {
    if (mode === "base" && !planes.base) return { empty: "The baseline does not have this map." };
    data = mode === "base" ? planes.base : planes.pr;
    // One color range per level, over all times of both builds, so that the colors mean the same
    // while the time changes or the build is switched.
    const ranges = [p.level_range?.[li] ?? [nanstats(planes.pr).min, nanstats(planes.pr).max]];
    if (sameGrid && bp.level_range?.[li]) ranges.push(bp.level_range[li]);
    const lo = ranges.map((r) => r[0]).filter(Number.isFinite);
    const hi = ranges.map((r) => r[1]).filter(Number.isFinite);
    if (!lo.length) return { empty: "This field has no finite value at this level." };
    [zmin, zmax, label] = [Math.min(...lo), Math.max(...hi), mode === "base" ? "baseline" : "this build"];
  }
  const kind = mode === "diff" ? "diff" : "field";
  const f = colored(o, { data, zmin, zmax, label, kind }, kind === "diff" ? [data] : [planes.pr, sameGrid ? planes.base : null], [zmin, zmax]);
  if (f.empty) return { empty: f.empty };

  const t = timeAxis(pv.coords.time.values);
  const when = productTimes(pv, p)[si] / t.factor;
  let where = "";
  if (p.dims.length === 4) {
    const zc = pv.coords[p.dims[2]];
    const z = heightAxis(zc.values, zc.units);
    where = `, ${fmt(z.values[p.z_index[li]])} ${z.unit}`;
  }
  const caption = `${f.label} at ${fmt(when)} ${t.unit}${where}`;
  const x = Array.from(pv.coords[xd].values);
  const y = Array.from(pv.coords[yd].values);
  const geo = xd === "lon" && yd === "lat";
  const coast = o.map.coastlines && o.map.coast;

  if (!geo || projection === "flat") {
    const xr = [Math.min(...x), Math.max(...x)];
    const yr = [Math.min(...y), Math.max(...y)];
    // Plotly draws axis gridlines under the data, where a map hides them, so the grid of a map is
    // a line trace over the data, and the axes draw none.
    const step = geo ? 30 : niceStep(Math.max(xr[1] - xr[0], yr[1] - yr[0]) / 6);
    const over = [
      ...(o.map.grid ? [lineOver("scatter", graticule(step, xr, yr), c.over, 0.8)] : []),
      ...(geo && coast ? [lineOver("scatter", flatCoast(o.map.coast, xr), c.coast, 0.8)] : []),
      ...(probe ? [{ type: "scatter", mode: "markers", x: [x[probe.i]], y: [y[probe.j]], marker: ring(o), hoverinfo: "skip", showlegend: false }] : []),
    ];
    return {
      caption,
      auto: f.auto,
      data: [heatmap(o, x, y, (d) => plane(d, [nx, ny]), f, pv, { hovertemplate: `${xd} %{x:.1f}<br>${yd} %{y:.1f}<br>%{z:.4g}<extra></extra>` }), ...over],
      layout: layout(o, {
        xaxis: { ...axisTitle(geo ? "longitude" : xd), ...(geo ? { dtick: 30 } : {}), showgrid: false, range: xr },
        yaxis: { ...axisTitle(geo ? "latitude" : yd), ...(geo ? { dtick: 30 } : {}), showgrid: false, range: yr },
      }),
    };
  }

  // A projected map draws each grid cell as a polygon.
  if (nx * ny > 40000) return { empty: "This grid has too many cells for a projected map; choose the longitude-latitude grid." };
  const cells = gridCells(x, y);
  const z = new Array(nx * ny);
  const customdata = new Array(nx * ny);
  for (let k = 0; k < nx * ny; k++) {
    z[k] = finiteOrNull(f.data[k]);
    customdata[k] = [...cells.centers[k], data[k]];
  }
  return {
    caption,
    auto: f.auto,
    data: [
      {
        type: "choropleth",
        geojson: cells.geojson,
        featureidkey: "id",
        locations: cells.ids,
        z,
        customdata,
        zmin: f.zmin,
        zmax: f.zmax,
        colorscale: f.colorscale,
        reversescale: Boolean(f.reversescale),
        marker: { line: { width: 0 } },
        colorbar: colorbar(o, f, pv.meta.units),
        hovertemplate: "lon %{customdata[0]:.1f}<br>lat %{customdata[1]:.1f}<br>%{customdata[2]:.4g}<extra></extra>",
      },
      // Plotly draws its coastlines and grid under the cells, so both are drawn here, over them.
      ...(coast ? [lineOver("scattergeo", o.map.coast, c.coast, 0.8)] : []),
      ...(o.map.grid ? [lineOver("scattergeo", graticule(), c.over, 0.8)] : []),
      ...(probe ? [{ type: "scattergeo", mode: "markers", lon: [x[probe.i]], lat: [y[probe.j]], marker: ring(o), hoverinfo: "skip", showlegend: false }] : []),
    ],
    layout: layout(o, {
      margin: { l: 10, r: 10, t: 30, b: 10 },
      geo: {
        projection: { type: projection },
        showcoastlines: o.map.coastlines && !o.map.coast,
        coastlinecolor: c.coast,
        coastlinewidth: 0.8,
        showland: false,
        showocean: false,
        showlakes: false,
        showframe: projection !== "orthographic",
        framecolor: c.grid,
        bgcolor: "rgba(0,0,0,0)",
        lonaxis: { showgrid: false },
        lataxis: { showgrid: false },
      },
    }),
  };
}

/** The zonal mean, latitude against height, at stored time `si` of the product. */
export function zonalFigure(pv, bv, mode, si, opts) {
  const o = figureOptions(opts);
  const f = field(o, pv, bv, "zonal", mode);
  if (f.empty) return { empty: f.empty };
  const p = pv.products.zonal;
  const [yd, zd] = p.dims;
  const z = heightAxis(pv.coords[zd].values, pv.coords[zd].units);
  const t = timeAxis(pv.coords.time.values);
  const when = productTimes(pv, p)[si] / t.factor;
  const hover = `${yd} %{x:.1f}<br>%{y:.3g} ${z.unit}<br>%{z:.4g}<extra></extra>`;
  return {
    caption: `${f.label}, zonal mean at ${fmt(when)} ${t.unit}`,
    auto: f.auto,
    data: [heatmap(o, Array.from(pv.coords[yd].values), z.values, (d) => plane(d, p.shape, [si]), f, pv, { hovertemplate: hover })],
    layout: layout(o, { xaxis: axisTitle(yd === "lat" ? "latitude" : yd), yaxis: verticalAxis(o, z) }),
  };
}

/** A section of a simulation with one horizontal dimension, at stored time `si` of the product. */
export function sectionFigure(pv, bv, mode, si, opts) {
  const o = figureOptions(opts);
  const f = field(o, pv, bv, "section", mode);
  if (f.empty) return { empty: f.empty };
  const p = pv.products.section;
  const t = timeAxis(pv.coords.time.values);
  const times = productTimes(pv, p).map((x) => x / t.factor);
  const hd = p.dims[0];
  const x = distanceAxis(pv.coords[hd].values, pv.coords[hd].units, hd);
  if (p.dims.length === 3) {
    const zd = p.dims[1];
    const z = heightAxis(pv.coords[zd].values, pv.coords[zd].units);
    const hover = `${hd} %{x:.4g} ${x.unit}<br>%{y:.3g} ${z.unit}<br>%{z:.4g}<extra></extra>`;
    return {
      caption: `${f.label} at ${fmt(times[si])} ${t.unit}`,
      auto: f.auto,
      data: [heatmap(o, x.values, z.values, (d) => plane(d, p.shape, [si]), f, pv, { hovertemplate: hover })],
      layout: layout(o, { xaxis: axisTitle(x.label), yaxis: verticalAxis(o, z) }),
    };
  }
  const hover = `${hd} %{x:.4g} ${x.unit}<br>%{y:.3g} ${t.unit}<br>%{z:.4g}<extra></extra>`;
  return {
    caption: f.label,
    auto: f.auto,
    data: [heatmap(o, x.values, times, (d) => plane(d, p.shape), f, pv, { hovertemplate: hover })],
    layout: layout(o, { xaxis: axisTitle(x.label), yaxis: axisTitle(`time (${t.unit})`) }),
  };
}

const RANK = { none: 0, same: 1, new: 2, differs: 3 };
const SIZE = [[0, "#ffffb2"], [0.25, "#fecc5c"], [0.5, "#fd8d3c"], [0.75, "#f03b20"], [1, "#bd0026"]];
const LOG_MIN = -8;

/**
 * The overview: one row per simulation and one column per variable short name. A cell that
 * matches the baseline or is new is gray or amber; a cell that differs is shaded by the largest
 * relative difference among its variables, on a logarithmic scale. `infoOf(run, id)` gives
 * { status, rel } of a variable (see variableInfo).
 */
export function matrixFigure(runs, infoOf, opts) {
  const o = figureOptions(opts);
  const c = o.colors;
  const count = new Map();
  for (const r of runs) for (const v of r.variables) count.set(v.short_name, (count.get(v.short_name) || 0) + 1);
  const cols = [...count.keys()].sort((a, b) => count.get(b) - count.get(a) || a.localeCompare(b));
  const rows = runs.map((r) => r.key);
  const flat = [];
  const size = [];
  const text = [];
  for (const r of runs) {
    // The most notable variable of each short name, and the largest difference among them.
    const best = new Map();
    for (const v of r.variables) {
      const { status, rel } = infoOf(r, v.id);
      const prev = best.get(v.short_name);
      if (!prev || RANK[status] > RANK[prev.status] || (status === prev.status && (rel ?? 1) > (prev.rel ?? 0))) best.set(v.short_name, { status, rel });
    }
    const sized = (x) => x?.status === "differs" && x.rel !== null;
    flat.push(cols.map((k) => { const x = best.get(k); return !x || sized(x) ? null : { same: 0, none: 0, new: 1, differs: 2 }[x.status]; }));
    size.push(cols.map((k) => { const x = best.get(k); return sized(x) ? Math.max(LOG_MIN, Math.log10(Math.max(x.rel, 1e-12))) : null; }));
    text.push(cols.map((k) => {
      const x = best.get(k);
      if (!x) return "";
      return x.status === "differs" ? `differs, ${upTo(x.rel)}` : { same: "matches the baseline", new: "not in the baseline", none: "no baseline" }[x.status];
    }));
  }
  const rowPx = 20;
  const height = Math.max(220, rows.length * rowPx + 110);
  const common = { x: cols, y: rows, text, xgap: 2, ygap: 2, hoverongaps: false, hovertemplate: "%{y}<br>%{x}: %{text}<extra></extra>" };
  return {
    data: [
      {
        type: "heatmap",
        ...common,
        z: flat,
        zmin: 0,
        zmax: 2,
        colorscale: [[0, c.same], [0.33, c.same], [0.33, c.new], [0.67, c.new], [0.67, c.diff], [1, c.diff]],
        showscale: false,
      },
      {
        type: "heatmap",
        ...common,
        z: size,
        zmin: LOG_MIN,
        zmax: 0,
        colorscale: SIZE,
        colorbar: {
          title: { text: "largest difference / range", side: "right" },
          thickness: 10,
          len: Math.min(1, 300 / height),
          y: 1,
          yanchor: "top",
          outlinewidth: 0,
          tickvals: [-8, -6, -4, -2, 0],
          ticktext: ["10⁻⁸", "10⁻⁶", "10⁻⁴", "1 %", "100 %"],
          tickfont: { color: c.muted },
        },
      },
    ],
    layout: layout(o, {
      height,
      margin: { l: 10, r: 10, t: 90, b: 10 },
      xaxis: { side: "top", tickangle: -50, automargin: true, gridcolor: "rgba(0,0,0,0)", fixedrange: true },
      yaxis: { autorange: "reversed", automargin: true, gridcolor: "rgba(0,0,0,0)", fixedrange: true, tickfont: { size: 12 } },
    }),
  };
}

/**
 * Lines of this build and the baseline against one axis, for a probe of one point: `series` is
 * [{ name, x, y }] in the order this build, baseline; `axis` names the shared axis; `vertical`,
 * the layout of a vertical axis, puts the shared axis upright, as for a profile.
 */
export function probeFigure({ series, axis, quantity: q0, caption, vertical = null }, opts) {
  const o = figureOptions(opts);
  const colors = [o.colors.pr, o.colors.base];
  const lv = logValues(o, series.map((sr) => sr.y), q0);
  const q = lv.label;
  series = series.map((sr, i) => ({ ...sr, y: lv.arrays[i] }));
  const data = series.map((sr, i) => {
    const xy = vertical ? { x: sr.y, y: sr.x } : { x: sr.x, y: sr.y };
    return { type: "scatter", mode: sr.x.length <= 80 ? "lines+markers" : "lines", name: sr.name, ...xy, line: { color: colors[i], width: i ? 1.5 : 2, dash: i ? "dash" : "solid" }, marker: { size: 4 } };
  });
  const lay = vertical
    ? layout(o, { xaxis: { ...axisTitle(q), ...valueAxis(o, lv.arrays) }, yaxis: { ...vertical, ...verticalScale(o, series.map((sr) => sr.x)) } })
    : layout(o, { xaxis: axisTitle(axis), yaxis: { ...axisTitle(q), ...valueAxis(o, lv.arrays) } });
  return { caption, data, layout: lay };
}
