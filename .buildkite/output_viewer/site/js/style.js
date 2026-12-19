// The look of the figures: the colors of each theme, the colormaps, the common layout, and the
// scales of values and heights. Every figure takes its options as a plain object, `opts`, which
// `figureOptions` completes with defaults:
//
//     dark    true for the colors of the dark theme
//     scale   { values: "linear" | "log", vertical: "linear" | "log" }
//     color   { field, diff: names of colormaps, reverse, fieldBounds, diffBounds: [min, max]
//               in the units of the data, null at an end that stays automatic }
//     map     { grid, coastlines: draw them over the data, coast: { lon, lat } (see geo.js) }

import { fmt, prettyUnits, powerOfTen, niceStep, tickLabel } from "./format.js";

// The colors of the lines and of the overview follow matplotlib's defaults, which the readers of
// these figures know.
const LIGHT = { pr: "#1f77b4", base: "#7f7f7f", diff: "#d62728", ink: "#1f2328", muted: "#59636e", grid: "rgba(31, 35, 40, 0.12)", bg: "#ffffff", coast: "rgba(15, 15, 15, 0.85)", over: "rgba(0, 0, 0, 0.3)", same: "#d0d7de", new: "#e3b341" };
const DARK = { pr: "#4fa3e0", base: "#9a9a9a", diff: "#f0605d", ink: "#e8e8e8", muted: "#a3a3a3", grid: "rgba(232, 232, 232, 0.14)", bg: "#181818", coast: "rgba(245, 245, 245, 0.85)", over: "rgba(255, 255, 255, 0.35)", same: "#3d3d3d", new: "#d29922" };

// Colormaps, written out so that each runs as in matplotlib: low values at 0.
export const SEQUENTIAL = {
  viridis: "Viridis",
  cividis: "Cividis",
  plasma: [[0, "#0d0887"], [0.25, "#7e03a8"], [0.5, "#cc4778"], [0.75, "#f89540"], [1, "#f0f921"]],
  inferno: [[0, "#000004"], [0.25, "#57106e"], [0.5, "#bc3754"], [0.75, "#f98e09"], [1, "#fcffa4"]],
  magma: [[0, "#000004"], [0.25, "#51127c"], [0.5, "#b73779"], [0.75, "#fc8961"], [1, "#fcfdbf"]],
  turbo: [[0, "#30123b"], [0.1, "#4662d7"], [0.2, "#36aaf9"], [0.3, "#1ae4b6"], [0.4, "#72fe5e"], [0.5, "#c7ef34"], [0.6, "#fbb938"], [0.7, "#f56918"], [0.8, "#c92903"], [0.9, "#8f0b01"], [1, "#7a0403"]],
  greys: [[0, "#ffffff"], [1, "#000000"]],
  blues: [[0, "#f7fbff"], [0.25, "#c6dbef"], [0.5, "#6baed6"], [0.75, "#2171b5"], [1, "#08306b"]],
  ylorrd: [[0, "#ffffcc"], [0.25, "#fed976"], [0.5, "#fd8d3c"], [0.75, "#e31a1c"], [1, "#800026"]],
  jet: [[0, "#000080"], [0.125, "#0000ff"], [0.375, "#00ffff"], [0.625, "#ffff00"], [0.875, "#ff0000"], [1, "#800000"]],
};
export const DIVERGING = {
  rdbu: [[0, "#2166ac"], [0.25, "#67a9cf"], [0.5, "#f7f7f7"], [0.75, "#ef8a62"], [1, "#b2182b"]],
  puor: [[0, "#2d004b"], [0.25, "#8073ac"], [0.5, "#f7f7f7"], [0.75, "#e08214"], [1, "#7f3b08"]],
  brbg: [[0, "#543005"], [0.25, "#bf812d"], [0.5, "#f5f5f5"], [0.75, "#35978f"], [1, "#003c30"]],
  piyg: [[0, "#8e0152"], [0.25, "#de77ae"], [0.5, "#f7f7f7"], [0.75, "#7fbc41"], [1, "#276419"]],
  balance: [[0, "#181c43"], [0.25, "#3e8acb"], [0.5, "#f1eceb"], [0.75, "#c64f39"], [1, "#3c0912"]],
};

/** Names of the colormaps for the color menu. */
export const COLORMAP_NAMES = {
  viridis: "Viridis", cividis: "Cividis", plasma: "Plasma", inferno: "Inferno", magma: "Magma", turbo: "Turbo",
  greys: "Greys", blues: "Blues", ylorrd: "Yellow-orange-red", jet: "Jet",
  rdbu: "Red-blue", puor: "Purple-orange", brbg: "Brown-teal", piyg: "Pink-green", balance: "Balance",
};

const DEFAULTS = {
  scale: { values: "linear", vertical: "linear" },
  color: { field: "viridis", diff: "rdbu", reverse: false, fieldBounds: null, diffBounds: null },
  map: { grid: false, coastlines: false, coast: null },
};

/** `opts` with every option set, and `colors` the palette of its theme. */
export function figureOptions(opts = {}) {
  return {
    dark: Boolean(opts.dark),
    colors: opts.dark ? DARK : LIGHT,
    scale: { ...DEFAULTS.scale, ...opts.scale },
    color: { ...DEFAULTS.color, ...opts.color },
    map: { ...DEFAULTS.map, ...opts.map },
  };
}

const isObject = (x) => x && typeof x === "object" && !Array.isArray(x);

function merge(a, b) {
  const out = { ...a };
  for (const [k, v] of Object.entries(b)) out[k] = isObject(v) && isObject(a[k]) ? merge(a[k], v) : v;
  return out;
}

/** The common layout in the colors of `o.colors`, with `extra` merged in. */
export function layout(o, extra = {}) {
  const c = o.colors;
  const axis = { gridcolor: c.grid, zeroline: false, linecolor: c.grid, automargin: true, exponentformat: "power", showexponent: "all" };
  return merge(
    {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif", color: c.ink, size: 12 },
      margin: { l: 60, r: 12, t: 30, b: 44 },
      xaxis: axis,
      yaxis: axis,
      legend: { orientation: "h", x: 1, xanchor: "right", y: 1.01, yanchor: "bottom", bgcolor: "rgba(0,0,0,0)" },
      hoverlabel: { bgcolor: c.bg, bordercolor: c.muted, font: { color: c.ink } },
    },
    extra,
  );
}

export const axisTitle = (text) => ({ title: { text, standoff: 8 } });

/** The axis of height or pressure `z` (see heightAxis), on the vertical scale of `o`. */
export const verticalAxis = (o, z) => ({
  ...axisTitle(`${z.label} (${z.unit})`),
  ...(z.reversed ? { autorange: "reversed" } : {}),
  ...verticalScale(o, [z.values]),
});

/** The type and the ticks of a vertical axis over the positions in `arrays`. */
export const verticalScale = (o, arrays) => ({
  type: o.scale.vertical === "log" ? "log" : "linear",
  ...(o.scale.vertical === "log" ? logAxisTicks(arrays) : {}),
});

/** The type and ticks of an axis of values over `arrays`, on the values scale of `o`. */
export const valueAxis = (o, arrays = []) => (o.scale.values === "log" ? { type: "log", ...logAxisTicks(arrays) } : { type: "linear" });

/** The name and units of a variable, for axes and color bars. */
export function quantity(v) {
  const u = prettyUnits(v.meta.units);
  return u ? `${v.meta.short_name} (${u})` : v.meta.short_name;
}

/**
 * A colored field `f` ({ data, zmin, zmax, kind, label }, kind "field" or "diff") on a
 * logarithmic color scale, when the values scale of `o` is "log": the logarithm of the magnitude,
 * with the range taken over `arrays` and limited to twelve decades, or for a difference a signed
 * logarithm, sign(x) log10(1 + |x| / t) with t a millionth of the largest difference.
 * `original` keeps the values for the hover text, and `transform` maps a value to its color.
 */
export function logColors(o, f, arrays) {
  if (o.scale.values !== "log" || f.empty) return f;
  if (f.kind === "diff") {
    const m = f.zmax;
    const t = m * 1e-6;
    const g = (x) => (Number.isFinite(x) ? Math.sign(x) * Math.log10(1 + Math.abs(x) / t) : NaN);
    const ticks = [[0, "0"]];
    for (let k = 0; k <= 6; k += 2) ticks.push([g(m * 10 ** -k), fmt(m * 10 ** -k)], [g(-m * 10 ** -k), fmt(-m * 10 ** -k)]);
    return { ...f, data: Float32Array.from(f.data, g), original: f.data, transform: g, zmin: -g(m), zmax: g(m), ticks, label: `${f.label}, signed logarithmic scale` };
  }
  const g = (x) => (Number.isFinite(x) && x !== 0 ? Math.log10(Math.abs(x)) : NaN);
  let lo = Infinity;
  let hi = -Infinity;
  let negative = false;
  for (const arr of arrays) {
    if (!arr) continue;
    for (let i = 0; i < arr.length; i++) {
      const y = g(arr[i]);
      if (arr[i] < 0) negative = true;
      if (Number.isFinite(y)) {
        if (y < lo) lo = y;
        if (y > hi) hi = y;
      }
    }
  }
  if (!Number.isFinite(lo)) return { empty: "Every value is zero, so a logarithmic scale shows nothing." };
  lo = Math.max(lo, hi - 12);
  const top = hi > lo ? hi : lo + 1;
  return {
    ...f,
    data: Float32Array.from(f.data, g),
    original: f.data,
    transform: g,
    zmin: lo,
    zmax: top,
    ticks: logTicks(lo, top),
    label: `${f.label}, logarithmic scale${negative ? " of the magnitude" : ""}`,
  };
}

/**
 * The colormap and the bounds set by hand for field `f` after logColors, the bounds converted as
 * the data are. `auto` keeps the automatic range in the units of the data, which the page shows
 * in place of the bounds.
 */
export function applyColors(o, f, auto) {
  if (f.empty) return f;
  const diff = f.kind === "diff";
  const colorscale = diff ? DIVERGING[o.color.diff] ?? DIVERGING.rdbu : SEQUENTIAL[o.color.field] ?? SEQUENTIAL.viridis;
  const bounds = diff ? o.color.diffBounds : o.color.fieldBounds;
  const tr = f.transform || ((x) => x);
  let { zmin, zmax } = f;
  if (bounds && bounds[0] !== null && Number.isFinite(tr(bounds[0]))) zmin = tr(bounds[0]);
  if (bounds && bounds[1] !== null && Number.isFinite(tr(bounds[1]))) zmax = tr(bounds[1]);
  return { ...f, colorscale, reversescale: o.color.reverse, zmin, zmax, auto };
}

/** The colored field `f` of the colors of `o`: logColors over `arrays`, then applyColors. */
export const colored = (o, f, arrays, auto) => applyColors(o, logColors(o, f, arrays), auto);

/** The color bar of a field `f` whose values have `units`. */
export function colorbar(o, f, units) {
  return {
    thickness: 12,
    outlinewidth: 0,
    tickfont: { color: o.colors.muted },
    title: { text: prettyUnits(units), side: "right" },
    ...(f.ticks ? { tickvals: f.ticks.map((t) => t[0]), ticktext: f.ticks.map((t) => t[1]) } : {}),
  };
}

/**
 * Values for a logarithmic axis: the magnitudes, if any value is negative, and the label of the
 * quantity to match. Returns { arrays, label }.
 */
export function logValues(o, arrays, label) {
  if (o.scale.values !== "log") return { arrays, label };
  const negative = arrays.some((a) => a && a.some((x) => x !== null && x < 0));
  if (!negative) return { arrays, label };
  return { arrays: arrays.map((a) => a && a.map((x) => (x === null ? null : Math.abs(x)))), label: `|${label}|` };
}

/**
 * Ticks for a logarithmic scale from 10^lo to 10^hi, as [position, label] pairs: round values when
 * the range spans less than a decade, 1, 2 and 5 times each power of ten up to three and a half
 * decades, and powers of ten beyond.
 */
export function logTicks(lo, hi) {
  lo -= 1e-12;
  hi += 1e-12;
  const span = hi - lo;
  const ticks = [];
  if (span < 1) {
    const a = 10 ** lo;
    const b = 10 ** hi;
    const step = niceStep((b - a) / 5);
    for (let v = Math.ceil(a / step - 1e-9) * step; v <= b * (1 + 1e-9); v += step) ticks.push([Math.log10(v), tickLabel(v)]);
  } else if (span <= 3.5) {
    for (let k = Math.floor(lo); k <= Math.ceil(hi); k++) {
      for (const m of [1, 2, 5]) {
        const pos = k + Math.log10(m);
        if (pos >= lo - 1e-9 && pos <= hi + 1e-9) ticks.push([pos, tickLabel(m * 10 ** k)]);
      }
    }
  } else {
    const step = Math.max(1, Math.ceil(span / 6));
    for (let k = Math.ceil(lo); k <= Math.floor(hi); k += step) ticks.push([k, powerOfTen(k)]);
  }
  return ticks;
}

/**
 * Explicit ticks for a logarithmic axis over the positive finite numbers in `arrays`, in data
 * units, so that Plotly does not label the intermediate ticks with bare digits.
 */
export function logAxisTicks(arrays) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const a of arrays) {
    if (!a) continue;
    for (const x of a) {
      if (x !== null && Number.isFinite(x) && x > 0) {
        if (x < lo) lo = x;
        if (x > hi) hi = x;
      }
    }
  }
  if (!Number.isFinite(lo)) return {};
  const ticks = logTicks(Math.log10(lo), Math.log10(hi > lo ? hi : lo * 10));
  return { tickmode: "array", tickvals: ticks.map(([p]) => 10 ** p), ticktext: ticks.map(([, t]) => t) };
}
