// The map of a variable at one level and time: on its grid, in copies around the globe where a
// longitude-latitude grid covers every longitude, on a projection of Plotly, or on the
// cubed-sphere net of ClimaCore; with coastlines, grid lines and the selected point over it.
// Every trace of the cells of a map has the meta "cells" and, for each cell, the hover data
// [x, y, value, cell index], so that a click names the cell (see plots.cellOf).

import { plane, finiteOrNull } from "./kernels.js";
import { niceStep, distanceAxis, prettyUnits } from "./format.js";
import { comparable } from "./compare.js";
import { sameShape } from "./blob.js";
import { flatCoast, aroundCoast, aroundSpan, graticule, gridCells, projectionOf, lonCircle, lonTicks, TURNS, CUBE_PANELS, cubeCells, cubeLines, cubeOutline, toCube } from "./geo.js";
import { figureOptions, layout, axisTitle, colorbar } from "./style.js";
import { COLORBAR_MARGIN, colorField, heatmap, mapLevels, productTimes, productWhen } from "./figures.js";

/**
 * A line over the map, such as a coastline or a grid line, which the hover skips.
 *
 * `xy` is { lon, lat }, or { x, y } in the cubed-sphere net.
 */
const lineOver = (type, xy, color, width) => ({
  type,
  mode: "lines",
  ...(type === "scatter" ? { x: xy.x ?? xy.lon, y: xy.y ?? xy.lat } : { lon: xy.lon, lat: xy.lat }),
  line: { color, width },
  hoverinfo: "skip",
  showlegend: false,
  connectgaps: false,
});

/** Coastlines over a map: a thin line on a wider halo of the opposite shade. */
const coastLines = (type, xy, c) => [lineOver(type, xy, c.halo, 2.4), lineOver(type, xy, c.coast, 0.9)];

/**
 * The rings that mark the selected point at `xy` on a map of trace type `type`.
 *
 * A ring in the color of the text lies over a wider ring in the color of the background, so that
 * the point shows on light and dark fields alike.
 */
const rings = (type, xy, o) =>
  [[o.colors.bg, 5], [o.colors.ink, 2]].map(([color, width]) => ({ type, mode: "markers", ...xy, marker: { symbol: "circle-open", size: 12, color, line: { width } }, hoverinfo: "skip", showlegend: false }));

/**
 * The grid of the maps of variable `pv`, with the hover data of its cells.
 *
 * The axes of a longitude-latitude grid are in degrees, and those of a box in km where it is
 * wider than 5 km. `values` are those that the hover shows, of a field or of a difference.
 */
function gridOf(pv, values) {
  const p = pv.products.maps;
  const [xd, yd] = p.dims;
  const [nx, ny] = p.shape;
  const geo = xd === "lon" && yd === "lat";
  const axis = (d, name, title) => (geo ? { values: Array.from(pv.coords[d].values), unit: "°", label: title, name } : { ...distanceAxis(pv.coords[d].values, pv.coords[d].units, d), name: d });
  const x = axis(xd, "lon", "longitude");
  const y = axis(yd, "lat", "latitude");
  const cells = new Array(nx * ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) cells[i + nx * j] = [x.values[i], y.values[j], values[i + nx * j], i + nx * j];
  const units = prettyUnits(pv.meta.units);
  const hover = (extra = "") => `${x.name} %{customdata[0]:.${geo ? "1f" : "4g"}}${geo ? "" : ` ${x.unit}`}<br>${y.name} %{customdata[1]:.${geo ? "1f" : "4g"}}${geo ? "" : ` ${y.unit}`}<br>%{customdata[2]:.4g} ${units}<extra>${extra}</extra>`;
  return { geo, xd, yd, nx, ny, x, y, cells, hover };
}

/**
 * A map at level `li` (an index into the product's levels) and stored time `si`.
 *
 * `planes` holds the map of this build and of the baseline at that level and time ({ pr, base });
 * `held` the largest differences that the packer recorded for the variable ({ level, all }), or
 * null; `projection` names one of geo.PROJECTIONS; and `probe` ({ i, j }) marks a selected point.
 * The figure also has `sizer`, the caption with the longest labels of time and height of the
 * variable. A flat map that covers every longitude also has `wrap` ({ start, range, lat, step }):
 * the western edge of its circle of longitudes, its whole view in longitude and in latitude, and
 * the spacing of its ticks. The cubed sphere also has `note`, a sentence for below the figure.
 */
export function mapFigure(pv, bv, mode, li, si, planes, held, projection = "flat", probe = null, opts) {
  const o = figureOptions(opts);
  const p = pv.products.maps;
  const bp = bv?.products.maps;
  const sameGrid = sameShape(bp, p);
  const levels = mapLevels(pv)?.labels.map((l) => `, ${l}`) ?? [""];
  const captionOf = (what, when = productWhen(pv, p, si), level = levels[li] ?? "") => `${what}${when}${level}`;
  const longest = (labels) => labels.reduce((a, b) => (b.length > a.length ? b : a), "");
  const sizerOf = (what) => captionOf(what, longest(productTimes(pv, p).map((_, k) => productWhen(pv, p, k))), longest(levels));
  // The range of the colors over more than this map: for a field, the range of this level over
  // all times, or of every level, that the packer recorded for each build; for a difference, the
  // largest difference that it recorded over the same.
  const kept = (lr) => (!lr ? [] : o.hold === "all" ? lr : lr[li] ? [lr[li]] : []);
  const keep = o.hold !== "step" && (mode === "diff" ? held : p.level_range);
  const over = !keep ? null : mode === "diff" ? { maxabs: o.hold === "all" ? held.all : held.level ?? held.all } : { ranges: [...kept(p.level_range), ...(sameGrid ? kept(bp.level_range) : [])] };
  const f = colorField(o, { pr: planes.pr, base: planes.base, mode, cmp: comparable(pv, bv, "maps"), held: over, what: "map" });
  if (f.empty) return { caption: captionOf(f.label), empty: f.empty };
  const grid = gridOf(pv, f.original ?? f.data);
  const draw = grid.geo && projection === "cubed sphere" ? cubeMap : grid.geo && projection !== "flat" ? projectedMap : flatMap;
  return { caption: captionOf(f.label), sizer: sizerOf(f.label), auto: f.auto, ...draw(o, pv, f, grid, probe, projection) };
}

/**
 * The map on its grid, drawn as a heatmap.
 *
 * A longitude-latitude grid that covers every longitude is drawn once per shift in geo.TURNS,
 * without a last longitude that repeats the first meridian.
 */
function flatMap(o, pv, f, grid, probe) {
  const c = o.colors;
  const { geo, x, y, nx, ny, cells } = grid;
  const xr = [Math.min(...x.values), Math.max(...x.values)];
  const yr = [Math.min(...y.values), Math.max(...y.values)];
  // Plotly draws axis gridlines under the data, where a map hides them, so the grid of a map is
  // a line trace over the data, and the axes draw none.
  const step = geo ? 30 : niceStep(Math.max(xr[1] - xr[0], yr[1] - yr[0]) / 6);
  const circle = geo ? lonCircle(x.values) : null;
  const n = circle ? circle.n : nx;
  const turns = circle ? TURNS : [0];
  const columns = (row) => turns.flatMap(() => row.slice(0, n));
  const rowsOf = (d) => plane(d, [nx, ny]).map(columns);
  const cellRows = Array.from({ length: ny }, (_, j) => columns(cells.slice(nx * j, nx * (j + 1))));
  const field = { ...heatmap(o, turns.flatMap((t) => x.values.slice(0, n).map((v) => v + t)), y.values, rowsOf, f, pv), customdata: cellRows, hovertemplate: grid.hover(), meta: "cells" };
  const span = circle ? aroundSpan(circle.start) : xr;
  const coast = geo && o.map.coastlines && o.map.coast ? (circle ? aroundCoast(o.map.coast, circle.start) : flatCoast(o.map.coast, xr)) : null;
  const ringX = probe ? turns.map((t) => x.values[probe.i] + t) : [];
  let xaxis = { ...(geo ? { nticks: 8 } : {}), range: xr };
  let wrap = null;
  if (circle) {
    const { step: tickStep, tickvals, ticktext } = lonTicks(xr, circle.start);
    xaxis = { range: xr, minallowed: span[0], maxallowed: span[1], tickmode: "array", tickvals, ticktext };
    wrap = { start: circle.start, range: [...xr], lat: [...yr], step: tickStep };
  }
  const data = [
    field,
    ...(o.map.grid ? [lineOver("scatter", graticule(step, span, yr), c.over, 0.8)] : []),
    ...(coast ? coastLines("scatter", coast, c) : []),
    ...(probe ? rings("scatter", { x: ringX, y: ringX.map(() => y.values[probe.j]) }, o) : []),
  ];
  return {
    shared: { xaxis: `map ${x.name} ${x.unit}`, yaxis: `map ${y.name} ${y.unit}` },
    wrap,
    data,
    layout: layout(o, {
      margin: COLORBAR_MARGIN,
      ...(wrap ? { dragmode: "pan" } : {}),
      xaxis: { ...axisTitle(x.label), ...xaxis, showgrid: false },
      yaxis: { ...axisTitle(y.label), ...(geo ? { nticks: 8 } : {}), showgrid: false, range: yr },
    }),
  };
}

/** The map on projection `projection` of Plotly, each grid cell drawn as a polygon. */
function projectedMap(o, pv, f, grid, probe, projection) {
  const c = o.colors;
  const { x, y, nx, ny, cells } = grid;
  if (nx * ny > 40000) return { empty: "This grid has too many cells for a projected map; choose the longitude-latitude grid." };
  const polygons = gridCells(x.values, y.values);
  const coast = o.map.coastlines && o.map.coast;
  const shape = projectionOf(projection);
  return {
    shared: { geo: `map ${projection}` },
    data: [
      {
        type: "choropleth",
        geojson: polygons.geojson,
        featureidkey: "id",
        locations: polygons.ids,
        z: Array.from(f.data, finiteOrNull),
        customdata: cells,
        zmin: f.zmin,
        zmax: f.zmax,
        colorscale: f.colorscale,
        reversescale: Boolean(f.reversescale),
        marker: { line: { width: 0 } },
        colorbar: colorbar(o, f, pv.meta.units),
        hovertemplate: grid.hover(),
        meta: "cells",
      },
      // Plotly draws its coastlines and grid under the cells, so both are drawn here, over them.
      ...(coast ? coastLines("scattergeo", o.map.coast, c) : []),
      ...(o.map.grid ? [lineOver("scattergeo", graticule(), c.over, 0.8)] : []),
      ...(probe ? rings("scattergeo", { lon: [x.values[probe.i]], lat: [y.values[probe.j]] }, o) : []),
    ],
    layout: layout(o, {
      margin: { l: 10, r: COLORBAR_MARGIN.r, t: 30, b: 10 },
      geo: {
        projection: shape,
        fitbounds: false,
        showcoastlines: o.map.coastlines && !o.map.coast,
        coastlinecolor: c.coast,
        coastlinewidth: 0.8,
        showland: false,
        showocean: false,
        showlakes: false,
        showframe: shape.type !== "orthographic",
        framecolor: c.grid,
        bgcolor: "rgba(0,0,0,0)",
        lonaxis: { showgrid: false },
        lataxis: { showgrid: false },
      },
    }),
  };
}

/**
 * The map on the cubed-sphere net of ClimaCore (see geo.CUBE_PANELS).
 *
 * Each panel is a heatmap of n by n pixels, equally spaced in its equiangular coordinates and
 * colored by the grid cell nearest to the center of each pixel.
 * n gives about two pixels to a grid cell, within 24 to 128 pixels across a panel.
 */
function cubeMap(o, pv, f, grid, probe) {
  const c = o.colors;
  const { x, y, nx, cells } = grid;
  const circle = lonCircle(x.values);
  const width = circle ? 360 / circle.n : Math.abs(x.values[nx - 1] - x.values[0]) / Math.max(1, nx - 1);
  const n = Math.max(24, Math.min(128, Math.ceil(180 / width)));
  const pixels = cubeCells(x.values, y.values, n);
  const panels = CUBE_PANELS.map((q, k) => {
    const z = [];
    const customdata = [];
    for (let r = 0; r < n; r++) {
      const at = (col) => pixels[(k * n + r) * n + col];
      z.push(Array.from({ length: n }, (_, col) => (at(col) < 0 ? null : finiteOrNull(f.data[at(col)]))));
      customdata.push(Array.from({ length: n }, (_, col) => (at(col) < 0 ? null : cells[at(col)])));
    }
    return {
      type: "heatmap",
      x0: q.at[0] - 45 + 45 / n,
      dx: 90 / n,
      y0: q.at[1] - 45 + 45 / n,
      dy: 90 / n,
      z,
      customdata,
      zmin: f.zmin,
      zmax: f.zmax,
      colorscale: f.colorscale,
      reversescale: Boolean(f.reversescale),
      showscale: k === 0,
      colorbar: colorbar(o, f, pv.meta.units),
      hoverongaps: false,
      hovertemplate: grid.hover(`panel ${q.panel}`),
      meta: "cells",
    };
  });
  const corners = CUBE_PANELS.map((q) => [q.at[0] - 41, q.at[1] + 41]);
  const point = probe ? toCube(x.values[probe.i], y.values[probe.j]) : null;
  const hidden = { visible: false, showgrid: false, zeroline: false };
  return {
    shared: { xaxis: "map cube x", yaxis: "map cube y" },
    note: "The output on the longitude-latitude grid, on the six panels of the cubed sphere of ClimaCore, with the numbers that ClimaCore gives them; each pixel has the value of the nearest grid cell.",
    data: [
      ...panels,
      ...(o.map.grid ? [lineOver("scatter", cubeLines(graticule()), c.over, 0.8)] : []),
      ...(o.map.coastlines && o.map.coast ? coastLines("scatter", cubeLines(o.map.coast), c) : []),
      lineOver("scatter", cubeOutline(), c.muted, 1),
      {
        type: "scatter",
        mode: "text",
        x: corners.map((q) => q[0]),
        y: corners.map((q) => q[1]),
        text: CUBE_PANELS.map((q) => String(q.panel)),
        textposition: "bottom right",
        textfont: { color: c.ink, size: 11, shadow: "auto" },
        hoverinfo: "skip",
        showlegend: false,
      },
      ...(point ? rings("scatter", { x: [point.x], y: [point.y] }, o) : []),
    ],
    layout: layout(o, {
      margin: { l: 10, r: COLORBAR_MARGIN.r, t: 10, b: 10 },
      // The plot area, not the ranges, gives way to keep the panels square, so that the ranges
      // stay those of the figure and Plotly keeps a zoom across a redraw.
      xaxis: { ...hidden, range: [-135, 225], constrain: "domain" },
      yaxis: { ...hidden, range: [-135, 135], scaleanchor: "x", scaleratio: 1, constrain: "domain" },
    }),
  };
}
