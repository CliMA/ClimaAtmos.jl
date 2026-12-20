// Plotly figures of line plots and of fields over height and time, built from decoded variables
// (see blob.js); the maps are in maps.js. Each function takes the options of style.js as its last
// argument, reads nothing of the page, and returns { data, layout, caption }, with:
// - `shared`, the meaning of each axis that the reader can zoom, such as "time hours", by which a
//   zoom stays for the next variable (see plots.showPanel);
// - `auto`, the automatic color range, for a colored field;
// - `sizer`, the longest caption that the figure can have as the time or the level changes;
// or { caption, empty: reason } for a figure that cannot be drawn, or { hide: true } for a figure
// that the variable does not need. The caption is the title, which the page shows above it.
import { plane, line, transpose, nanstats, diffstats, subtract, finiteOrNull, minusLines, nearestIndex } from "./kernels.js";
import { fmt, deg, niceStep, timeAxis, heightAxis, levelText, distanceAxis, dateLabel, prettyUnits, whenText, windowed } from "./format.js";
import { comparable } from "./compare.js";
import { sameShape } from "./blob.js";
import { figureOptions, layout, axisTitle, unitSuffix, verticalAxis, verticalScale, heldValueAxis, quantity, colored, applyColors, colorbar, logValues } from "./style.js";

/**
 * The hover text of a line: its value on `axis` to six significant digits, followed by `units`.
 *
 * In the hover of the figure, one box at the hovered time or height lists each line with this text,
 * so that no label is turned or overlaps.
 */
const lineHover = (axis, units) => `%{${axis}:.6~g}${units ? ` ${units}` : ""}`;

// The right margin of a figure with a color bar, wide enough for its usual tick labels, so that a
// change of labels, as the level or the time changes, does not change the width of the plot.
export const COLORBAR_MARGIN = { r: 116 };

/** The key of time axis `t` (see timeAxis) for a kept zoom (see `shared`). */
const timeKey = (t) => `time ${t.unit}`;

/** The key of vertical axis `z` (see heightAxis) for a kept zoom (see `shared`). */
const verticalKey = (z) => `${z.label} ${z.unit}`;

/** Layout `lay` with room above the plot for the legend of `data` below the toolbar of Plotly. */
const withLegend = (lay, data) => (data.filter((tr) => tr.showlegend !== false).length > 1 ? { ...lay, margin: { ...lay.margin, t: 54 } } : lay);

/**
 * The colored field of a difference `data` that is zero everywhere.
 *
 * The field is drawn in the middle color of the colormap, with 0 as the one tick of its color bar,
 * so that the figure stays in place and a point can still be selected.
 */
const zeroDiff = (o, data) => applyColors(o, { data, zmin: -1, zmax: 1, kind: "diff", label: "difference (zero everywhere)", ticks: [[0, "0"]] }, [0, 0]);

/** Times of a product, after any subsampling, in seconds. */
export function productTimes(v, p) {
  const t = v.coords.time.values;
  return p.time_index ? p.time_index.map((i) => t[i]) : Array.from(t);
}

/** Stored time `si` of product `p` of variable `v` in words that follow a noun (see whenText). */
export const productWhen = (v, p, si) => whenText(v.coords.time, p.time_index ? p.time_index[si] : si, v.meta.reduction);

// The words of an empty colored field, by what it shows.
const EMPTY = {
  map: { noBase: "The baseline map did not load.", noneDiff: "Neither build has a finite value on this map.", missing: "The baseline does not have this map.", none: "This field has no finite value at this level." },
  product: { noBase: "The baseline does not have this product.", noneDiff: "Neither build has a finite value here.", missing: "The baseline does not have this product.", none: "This field has no finite value." },
};

/**
 * The colored field that a heatmap or a map shows in `mode` ("pr", "base" or "diff").
 *
 * `pr` and `base` are the arrays on screen of this build and of the baseline, the baseline's null
 * where it has none on this grid, and `cmp` ({ ok, why }) tells whether they can be compared. A
 * field has one color range over both builds, so that switching between them compares like with
 * like; a difference has a range symmetric about zero. `held` extends the range over more than the
 * arrays on screen, where the reader holds it over times or heights: { ranges: [[min, max], ...] }
 * for a field, { maxabs } for a difference, or null. `what` ("map" or "product") words an empty
 * field. Returns the field of style.colored, or { empty }, each with its `label`.
 */
export function colorField(o, { pr, base, mode, cmp, held = null, what = "product" }) {
  const words = EMPTY[what];
  if (mode === "diff") {
    if (!cmp.ok) return { empty: cmp.why, label: "difference" };
    if (!base) return { empty: words.noBase, label: "difference" };
    const data = subtract(pr, base);
    const m = diffstats(pr, base).maxabs;
    if (!Number.isFinite(m)) return { empty: words.noneDiff, label: "difference" };
    const top = Math.max(m, Number.isFinite(held?.maxabs) ? held.maxabs : 0);
    if (top === 0) return zeroDiff(o, data);
    return colored(o, { data, zmin: -top, zmax: top, kind: "diff", label: m === 0 ? "difference (zero everywhere)" : "difference" }, [data], [-top, top]);
  }
  const label = mode === "base" ? "baseline" : "this build";
  const data = mode === "base" ? base : pr;
  if (!data) return { empty: words.missing, label };
  const ranges =
    held?.ranges ??
    [pr, base].filter(Boolean).map((a) => {
      const s = nanstats(a);
      return [s.min, s.max];
    });
  const lo = ranges.map((r) => r[0]).filter(Number.isFinite);
  const hi = ranges.map((r) => r[1]).filter(Number.isFinite);
  if (!lo.length) return { empty: words.none, label };
  const [zmin, zmax] = [Math.min(...lo), Math.max(...hi)];
  // On a logarithmic scale, a held range reaches the colors through its ends.
  const ends = held?.ranges ? [Float64Array.from(ranges.flat().filter(Number.isFinite))] : [];
  return colored(o, { data, zmin, zmax, kind: "field", label }, [pr, base, ...ends], [zmin, zmax]);
}

/**
 * The range of the whole products `p` and `b`, of this build and of a baseline on the same grid,
 * over which a figure that steps through times holds its colors (see colorField), or null where
 * its ranges fit each time.
 */
function heldOver(o, p, b, cmp, mode) {
  if (o.hold === "step") return null;
  if (mode === "diff") return cmp.ok && b ? { maxabs: diffstats(p.data, b.data).maxabs } : null;
  return {
    ranges: [p, b].filter(Boolean).map((x) => {
      const st = nanstats(x.data);
      return [st.min, st.max];
    }),
  };
}

/** The product `name` of baseline variable `bv` where it has the grid of `pv`'s, or null. */
function sameProduct(pv, bv, name) {
  const b = bv?.products[name];
  return sameShape(b, pv.products[name]) ? b : null;
}

/** The array of stored time `si` of product `p`, whose last dimension is time, or null. */
const atTime = (p, si) => {
  if (!p) return null;
  const n = p.shape.slice(0, -1).reduce((a, k) => a * k, 1);
  return p.data.subarray(si * n, (si + 1) * n);
};

/**
 * The y coordinates of a heatmap over heights `z`, `ncols` wide, and the hover text of a height.
 *
 * On a linear axis the rows are given by their centers. On a logarithmic axis they are given by
 * the geometric edges between the centers, because Plotly places edges halfway between centers,
 * which can put the lowest edge at or below zero; the hover then names the center from `text`.
 */
function rowsOver(o, z, ncols) {
  const c = Array.from(z.values);
  if (o.scale.vertical !== "log" || c.length < 2 || c.some((v) => !(v > 0))) return { y: c, hover: "%{y:.3g}" };
  const e = c.slice(1).map((v, i) => Math.sqrt(v * c[i]));
  return {
    y: [(c[0] * c[0]) / e[0], ...e, (c[c.length - 1] * c[c.length - 1]) / e[e.length - 1]],
    text: c.map((v) => new Array(ncols).fill(fmt(v))),
    hover: "%{text}",
  };
}

/**
 * A heatmap of field `f` of variable `v` over `x` and `y`.
 *
 * `rowsOf` arranges an array of the field as rows over y.
 */
export function heatmap(o, x, y, rowsOf, f, v, extra = {}) {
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
  if (f.original && !extra.customdata) {
    // The hover shows the values, not their logarithms.
    tr.customdata = rowsOf(f.original);
    tr.hovertemplate = (tr.hovertemplate || "%{x}<br>%{y}<br>%{z:.4g}<extra></extra>").replace("%{z:.4g}", "%{customdata:.4g}");
  }
  return tr;
}

/**
 * The heatmap of colored field `f` of variable `pv` over axis `x` ({ values, unit, label, name })
 * and the heights `z` (see heightAxis); `rowsOf` arranges the array of the field as rows over height.
 */
function heightField(o, pv, f, x, z, rowsOf) {
  const rows = rowsOver(o, z, x.values.length);
  const hovertemplate = `${x.name} %{x:.4g}${x.unit ? ` ${x.unit}` : ""}<br>${rows.hover} ${z.unit}<br>%{z:.4g} ${prettyUnits(pv.meta.units)}<extra></extra>`;
  return {
    data: [heatmap(o, x.values, rows.y, rowsOf, f, pv, { ...(rows.text ? { text: rows.text } : {}), hovertemplate })],
    layout: layout(o, { margin: COLORBAR_MARGIN, xaxis: axisTitle(x.label), yaxis: verticalAxis(o, z) }),
  };
}

/**
 * A time series of this build and the baseline, of the domain mean or of level `zIndex`.
 *
 * The level is one of a profile, and the difference of the two series is drawn below them. A
 * series with a single output time becomes a comparison of the two values instead.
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
  const none = (xs) => !xs || xs.every((x) => x === null || !Number.isFinite(x));
  if (none(a) && none(b)) return { caption: heading, empty: "This field has no finite value." };
  if (a.length === 1) {
    const at = dateLabel(pv.coords.time.since, pv.coords.time.values[0]) ?? `${fmt(t.values[0])} ${t.unit}`;
    const single = windowed(pv.coords.time, pv.meta.reduction) ? `${heading}, the single output${whenText(pv.coords.time, 0, pv.meta.reduction)}` : `${heading}, the single output time (${at})`;
    return pointFigure(o, pv, a[0], b && b.length === 1 ? b[0] : null, single);
  }
  const mode = a.length <= 60 ? "lines+markers" : "lines";
  // With the ranges held over all times and heights, the axes of the series at one level span
  // every level, so that they stay in place while the level changes.
  const whole = (v) => (zIndex !== null && o.hold === "all" && v?.products.series?.dims.length === 2 ? Array.from(v.products.series.data, finiteOrNull) : null);
  const [wa, wb] = [whole(pv), whole(bv)];
  const lv = logValues(o, [a, b, wa, wb], quantity(pv));
  const units = prettyUnits(pv.meta.units);
  const hover = lineHover("y", units);
  const data = [{ type: "scatter", mode, name: "this build", x: t.values, y: lv.arrays[0], line: { color: c.pr, width: 2 }, marker: { size: 5 }, hovertemplate: hover }];
  const held = wa ? lv.arrays.slice(2) : null;
  const lay = layout(o, { hovermode: "x unified", xaxis: { ...axisTitle(`time (${t.unit})`), ...unitSuffix(t.unit), hoverformat: ".4~g" }, yaxis: { ...axisTitle(lv.label), ...heldValueAxis(o, lv.arrays.slice(0, 2), held) } });
  if (b) {
    const tb = Array.from(bv.coords.time.values, (x) => x / t.factor);
    data.push({ type: "scatter", mode, name: "baseline", x: tb, y: lv.arrays[1], line: { color: c.base, width: 1.5, dash: "dash" }, marker: { size: 4, symbol: "circle-open" }, hovertemplate: hover });
    if (comparable(pv, bv, "series").ok) {
      const d = minusLines(a, b);
      data.push({ type: "scatter", mode, name: "difference", x: t.values, y: d, yaxis: "y2", line: { color: c.diff, width: 1.5 }, marker: { size: 4 }, hovertemplate: hover });
      lay.yaxis.domain = [0.36, 1];
      const linear = { ...o, scale: { ...o.scale, values: "linear" } };
      const wd = wa && wb && wa.length === wb.length ? [minusLines(wa, wb)] : null;
      lay.yaxis2 = { domain: [0, 0.26], nticks: 3, gridcolor: c.grid, zeroline: true, zerolinecolor: c.muted, title: { text: "difference", standoff: 8 }, automargin: true, exponentformat: "power", showexponent: "all", spikecolor: c.muted, spikethickness: 1, spikedash: "dot", ...(wd ? heldValueAxis(linear, [d], wd) : {}) };
      lay.xaxis.anchor = "y2";
    }
  }
  return { caption: heading, data, layout: withLegend(lay, data), shared: { xaxis: timeKey(t) } };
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
      // The first row at the top, with room above it for its value.
      yaxis: { range: [rows.length - 0.5, -0.9], fixedrange: true },
    }),
  };
}

/** The horizontal mean of a field in height and time, for a column or a domain mean. */
export function timeHeightFigure(pv, bv, mode, opts) {
  const o = figureOptions(opts);
  if (pv.coords.time.values.length < 2) return { hide: true };
  const p = pv.products.series;
  const b = sameProduct(pv, bv, "series");
  const z = heightAxis(pv.coords[p.dims[0]]);
  const f = colorField(o, { pr: p.data, base: b?.data ?? null, mode, cmp: comparable(pv, bv, "series") });
  const caption = `${f.label}, ${z.label} against time`;
  if (f.empty) return { caption, empty: f.empty };
  const t = timeAxis(pv.coords.time.values);
  // Rows over height, columns over time. The rows are turned here rather than with Plotly's
  // `transpose`, which turns the colors but not the values behind the hover text.
  const time = { values: t.values, unit: t.unit, label: `time (${t.unit})`, name: "time" };
  return { caption, shared: { xaxis: timeKey(t), yaxis: verticalKey(z) }, auto: f.auto, ...heightField(o, pv, f, time, z, (d) => transpose(plane(d, p.shape))) };
}

/**
 * A vertical profile of this build against the baseline at the time with index `ti`.
 *
 * In `mode` "diff", the figure shows their difference instead.
 */
export function profileFigure(pv, bv, ti, mode, opts) {
  const o = figureOptions(opts);
  const p = pv.products.series;
  const zc = pv.coords[p.dims[0]];
  const z = heightAxis(zc);
  const at = pv.coords.time.values[ti];
  let xb = null;
  let bz = null;
  const bs = bv?.products.series;
  if (bs && bs.dims.length === 2) {
    // The baseline profile at the output time nearest to this one.
    const bi = nearestIndex(bv.coords.time.values, at);
    bz = heightAxis(bv.coords[p.dims[0]]);
    xb = line(bs.data, bs.shape, 0, [0, bi]);
  }
  const caption = `profile${whenText(pv.coords.time, ti, pv.meta.reduction)}`;
  const a = line(p.data, p.shape, 0, [0, ti]);
  // Unless the ranges fit each time, the value axis spans the profiles of every time, so that it
  // stays in place while the time changes.
  const hold = o.hold !== "step";
  const whole = (s) => (hold && s ? Array.from(s.data, finiteOrNull) : null);
  if (mode === "diff") {
    const c = comparable(pv, bv, "series");
    if (!c.ok || !xb) return { caption: `difference, ${caption}`, empty: c.ok ? "The baseline has no profile to compare with." : c.why };
    const d = Array.from(a, (x, i) => (Number.isFinite(x) && Number.isFinite(xb[i]) ? x - xb[i] : null));
    if (d.every((x) => x === null)) return { caption: `difference, ${caption}`, empty: "Neither build has a finite value here." };
    const [wa, wb] = [whole(p), whole(bs)];
    const wd = wa && wb && wa.length === wb.length ? [minusLines(wa, wb)] : null;
    const linear = { ...o, scale: { ...o.scale, values: "linear" } };
    return {
      caption: `difference, ${caption}`,
      shared: { yaxis: verticalKey(z) },
      data: [{ type: "scatter", mode: "lines", name: "difference", x: d, y: z.values, line: { color: o.colors.diff, width: 2 }, hovertemplate: lineHover("x", prettyUnits(pv.meta.units)) }],
      layout: layout(o, { hovermode: "y unified", xaxis: { ...axisTitle(`difference (${prettyUnits(pv.meta.units)})`), zeroline: true, zerolinecolor: o.colors.muted, ...heldValueAxis(linear, [d], wd, o.colormap.diffBounds) }, yaxis: { ...verticalAxis(o, z), hoverformat: ".4~g" } }),
    };
  }
  const lv = logValues(o, [a, xb, whole(p), whole(bs)], quantity(pv));
  const hover = lineHover("x", prettyUnits(pv.meta.units));
  const data = [{ type: "scatter", mode: "lines", name: "this build", x: lv.arrays[0], y: z.values, line: { color: o.colors.pr, width: 2 }, hovertemplate: hover }];
  if (xb) data.push({ type: "scatter", mode: "lines", name: "baseline", x: lv.arrays[1], y: bz.values, line: { color: o.colors.base, width: 1.5, dash: "dash" }, hovertemplate: hover });
  return {
    caption,
    shared: { yaxis: verticalKey(z) },
    data,
    layout: withLegend(layout(o, { hovermode: "y unified", xaxis: { ...axisTitle(lv.label), ...heldValueAxis(o, lv.arrays.slice(0, 2), hold ? lv.arrays.slice(2) : null, o.colormap.fieldBounds) }, yaxis: { ...verticalAxis(o, z), hoverformat: ".4~g" } }), data),
  };
}

/**
 * The zonal mean, latitude against height, or the mean over x of a box, at stored time `si`.
 *
 * Its colors are held over all times unless the reader fits them to each time.
 */
export function zonalFigure(pv, bv, mode, si, opts) {
  const o = figureOptions(opts);
  const p = pv.products.zonal;
  const b = sameProduct(pv, bv, "zonal");
  const [yd, zd] = p.dims;
  const cmp = comparable(pv, bv, "zonal");
  const f = colorField(o, { pr: atTime(p, si), base: atTime(b, si), mode, cmp, held: heldOver(o, p, b, cmp, mode) });
  const caption = `${f.label}, ${yd === "lat" ? "zonal mean" : `mean over ${pv.products.maps.dims[0]}`}${productWhen(pv, p, si)}`;
  if (f.empty) return { caption, empty: f.empty };
  const z = heightAxis(pv.coords[zd]);
  const x = yd === "lat" ? { values: Array.from(pv.coords.lat.values), unit: "°", label: "latitude", name: "lat" } : { ...distanceAxis(pv.coords[yd].values, pv.coords[yd].units, yd), name: yd };
  return { caption, shared: { xaxis: `map ${x.name} ${x.unit}`, yaxis: verticalKey(z) }, auto: f.auto, ...heightField(o, pv, f, x, z, (d) => plane(d, p.shape.slice(0, 2))) };
}

/**
 * A section of a simulation with one horizontal dimension: against height at stored time `si`,
 * with its colors held over all times unless the reader fits them to each time, or against time.
 */
export function sectionFigure(pv, bv, mode, si, opts) {
  const o = figureOptions(opts);
  const p = pv.products.section;
  const b = sameProduct(pv, bv, "section");
  const cmp = comparable(pv, bv, "section");
  const hd = p.dims[0];
  const x = { ...distanceAxis(pv.coords[hd].values, pv.coords[hd].units, hd), name: hd };
  if (p.dims.length === 3) {
    const f = colorField(o, { pr: atTime(p, si), base: atTime(b, si), mode, cmp, held: heldOver(o, p, b, cmp, mode) });
    const caption = `${f.label}${productWhen(pv, p, si)}`;
    if (f.empty) return { caption, empty: f.empty };
    const z = heightAxis(pv.coords[p.dims[1]]);
    return { caption, shared: { xaxis: `${x.name} ${x.unit}`, yaxis: verticalKey(z) }, auto: f.auto, ...heightField(o, pv, f, x, z, (d) => plane(d, p.shape.slice(0, 2))) };
  }
  const f = colorField(o, { pr: p.data, base: b?.data ?? null, mode, cmp });
  if (f.empty) return { caption: f.label, empty: f.empty };
  const t = timeAxis(pv.coords.time.values);
  const times = productTimes(pv, p).map((v) => v / t.factor);
  const hovertemplate = `${hd} %{x:.4g} ${x.unit}<br>time %{y:.4g} ${t.unit}<br>%{z:.4g} ${prettyUnits(pv.meta.units)}<extra></extra>`;
  return {
    caption: f.label,
    shared: { xaxis: `${x.name} ${x.unit}`, yaxis: timeKey(t) },
    auto: f.auto,
    data: [heatmap(o, x.values, times, (d) => plane(d, p.shape), f, pv, { hovertemplate })],
    layout: layout(o, { margin: COLORBAR_MARGIN, xaxis: axisTitle(x.label), yaxis: axisTitle(`time (${t.unit})`) }),
  };
}

/**
 * Lines of this build and the baseline against one axis, for a probe of one point.
 *
 * `series` is [{ name, x, y }] in the order this build, baseline. The shared axis is time, named
 * `axis` in `axisUnit`, or the vertical axis `z` (see heightAxis), which puts it upright, as for a
 * profile. `units` are those of the values; `held` holds arrays of the values over which the
 * value axis is held, as the reader steps through times or heights, and `bounds` the [min, max]
 * that the reader set, null where automatic.
 */
export function probeFigure({ series, axis, axisUnit = "", quantity: q0, units = "", caption, z = null, held = null, bounds = null }, opts) {
  const o = figureOptions(opts);
  const colors = [o.colors.pr, o.colors.base];
  const lv = logValues(o, [...series.map((sr) => sr.y), ...(held || [])], q0);
  const q = lv.label;
  const kept = held ? lv.arrays.slice(series.length) : null;
  series = series.map((sr, i) => ({ ...sr, y: lv.arrays[i] }));
  const data = series.map((sr, i) => {
    const xy = z ? { x: sr.y, y: sr.x } : { x: sr.x, y: sr.y };
    const hovertemplate = lineHover(z ? "x" : "y", units);
    return { type: "scatter", mode: sr.x.length <= 80 ? "lines+markers" : "lines", name: sr.name, ...xy, line: { color: sr.color || colors[i], width: i ? 1.5 : 2, dash: i ? "dash" : "solid" }, marker: { size: 4 }, hovertemplate };
  });
  const values = { ...axisTitle(q), ...heldValueAxis(o, lv.arrays.slice(0, series.length), kept, bounds) };
  const lay = z
    ? layout(o, { hovermode: "y unified", xaxis: values, yaxis: { ...verticalAxis(o, z), ...verticalScale(o, series.map((sr) => sr.x), z.unit), hoverformat: ".4~g" } })
    : layout(o, { hovermode: "x unified", xaxis: { ...axisTitle(axis), ...unitSuffix(axisUnit), hoverformat: ".4~g" }, yaxis: values });
  return { caption, data, layout: withLegend(lay, data), shared: z ? { yaxis: verticalKey(z) } : { xaxis: timeKey({ unit: axisUnit }) } };
}

/**
 * Figure `fig` with a dotted line across it at `value` of axis `axis` ("x" or "y").
 *
 * The line marks the level of the map on the zonal mean, or the time of the map on a time series.
 */
export function mark(fig, axis, value, opts) {
  if (!fig || fig.empty || fig.hide || !fig.layout || !Number.isFinite(value)) return fig;
  // A shape takes data coordinates, also on a logarithmic axis, where it needs a positive value:
  // anything else would stretch the axis to fit it.
  const ax = fig.layout[`${axis}axis`] || {};
  if (ax.type === "log" && !(value > 0)) return fig;
  const color = figureOptions(opts).colors.muted;
  const line = axis === "y" ? { type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: value, y1: value } : { type: "line", yref: "paper", y0: 0, y1: 1, xref: "x", x0: value, x1: value };
  fig.layout.shapes = [...(fig.layout.shapes || []), { ...line, line: { color, width: 1, dash: "dot" }, layer: "above" }];
  return fig;
}

/**
 * The levels of the maps of a 3-D variable `pv`: their vertical axis `z` (see heightAxis), the text
 * of each level of the maps, and the longest of those texts; null for a map without levels.
 */
export function mapLevels(pv) {
  const p = pv.products.maps;
  if (!p || p.dims.length !== 4) return null;
  const zc = pv.coords[p.dims[2]];
  const z = heightAxis(zc);
  const labels = p.z_index.map((k) => levelText(z, k));
  return { z, labels, longest: labels.reduce((a, b) => (b.length > a.length ? b : a), "") };
}

/**
 * What the plots at the cell (i, j) of the maps of variable `pv` share.
 *
 * `point` is { i, j, li, si, diff }; with `diff`, the plots show the difference of the two builds,
 * on a linear scale, where the baseline variable `bv` is comparable.
 */
function pointContext(pv, bv, { i, j, li, si, diff }, opts) {
  const p = pv.products.maps;
  const [nx, ny] = p.shape;
  const x0 = pv.coords[p.dims[0]].values[i];
  const y0 = pv.coords[p.dims[1]].values[j];
  // The place on a box is in the units of the axes of its map (see maps.js).
  const along = (d, k) => {
    const a = distanceAxis(pv.coords[d].values, pv.coords[d].units, d);
    return `${d} ${fmt(a.values[k])}${a.unit ? ` ${a.unit}` : ""}`;
  };
  const where = p.dims[0] === "lon" ? `${deg(y0, "N", "S")}, ${deg(x0, "E", "W")}` : `${along(p.dims[0], i)}, ${along(p.dims[1], j)}`;
  const cmp = comparable(pv, bv, "maps");
  const pointOpts = diff ? { ...opts, scale: { ...opts.scale, values: "linear" } } : opts;
  const o = figureOptions(pointOpts);
  const lines = (x, ya, yb, xb) =>
    diff ? [{ name: "difference", x, y: minusLines(ya, yb), color: o.colors.diff }] : [{ name: "this build", x, y: ya }, ...(yb ? [{ name: "baseline", x: xb, y: yb }] : [])];
  // Why the difference cannot be drawn, or null.
  const noDiff = (loaded) => (!diff ? null : !cmp.ok ? cmp.why : loaded ? null : "The baseline maps did not load.");
  const nz = p.dims.length === 4 ? p.shape[2] : 1;
  const column = (block) => Array.from({ length: nz }, (_, l) => finiteOrNull(block[i + nx * (j + ny * l)]));
  const at = (block) => finiteOrNull(block[i + nx * (j + ny * (p.dims.length === 4 ? li : 0))]);
  // The values at the point over all times and heights, over which a held range extends.
  const heldAt = (as, bs) => (diff ? (bs && cmp.ok ? as.map((block, s) => minusLines(column(block), column(bs[s]))) : null) : [...as.map(column), ...(bs ? bs.map(column) : [])]);
  const common = { quantity: diff ? `difference (${prettyUnits(pv.meta.units)})` : quantity(pv), units: prettyUnits(pv.meta.units), bounds: diff ? opts.colormap?.diffBounds : opts.colormap?.fieldBounds };
  return { p, where, pointOpts, lines, noDiff, column, at, heldAt, common, when: whenText(pv.coords.time, p.time_index[si], pv.meta.reduction, "clause") };
}

/**
 * The profile at the cell of `point` (see pointContext) of a 3-D variable `pv`, at the time on screen.
 *
 * `a` and `b` are the blocks of the maps of that time of this build and of `baseMaps`, the
 * baseline variable whose maps have this grid; `as` and `bs`, the blocks of every stored time,
 * hold the axis of values over all times where the range is held.
 */
export function pointProfile(pv, bv, baseMaps, point, { a, b, as = null, bs = null }, opts) {
  const c = pointContext(pv, bv, point, opts);
  const caption = `${point.diff ? "Difference of the profile" : "Profile"} at ${c.where}, ${c.when}`;
  const why = c.noDiff(Boolean(b));
  if (why) return { caption, empty: why };
  const { z } = mapLevels(pv);
  const zb = baseMaps ? mapLevels(baseMaps).z.values : null;
  const held = as && opts.hold !== "step" ? c.heldAt(as, bs) : null;
  const fig = probeFigure({ ...c.common, series: c.lines(z.values, c.column(a), b ? c.column(b) : null, zb), caption, z, held }, c.pointOpts);
  return mark(fig, "y", z.values[c.p.z_index[point.li]], opts);
}

/** The time series at the cell of `point` of variable `pv`, at the level on screen, from the blocks of every stored time (see pointProfile). */
export function pointSeries(pv, bv, baseMaps, point, { as, bs = null }, opts) {
  const c = pointContext(pv, bv, point, opts);
  const levels = mapLevels(pv);
  const caption = `${point.diff ? "Difference of the time series" : "Time series"} at ${c.where}${levels ? `, ${levels.labels[point.li]}` : ""}`;
  const why = c.noDiff(Boolean(bs));
  if (why) return { caption, empty: why };
  const t = timeAxis(pv.coords.time.values);
  const times = c.p.time_index.map((k) => pv.coords.time.values[k] / t.factor);
  const tb = baseMaps ? baseMaps.products.maps.time_index.map((k) => baseMaps.coords.time.values[k] / t.factor) : null;
  const held = opts.hold === "all" && levels ? c.heldAt(as, bs) : null;
  const fig = probeFigure({ ...c.common, series: c.lines(times, as.map(c.at), bs ? bs.map(c.at) : null, tb), axis: `time (${t.unit})`, axisUnit: t.unit, caption, held }, c.pointOpts);
  return times.length > 1 ? mark(fig, "x", t.values[c.p.time_index[point.si]], opts) : fig;
}
