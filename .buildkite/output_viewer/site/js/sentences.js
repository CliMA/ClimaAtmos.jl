// The sentences of the view of a variable: its statistics, how it compares with the baseline, the
// checks of its values, and how the map on screen compares with the baseline's map. They are plain
// text, which the page escapes.

import { fmt, relText, prettyUnits, count } from "./format.js";
import { compare, comparable } from "./compare.js";
import { diffstats, same } from "./kernels.js";

const stat = (s) => (s ? `min ${fmt(s.min)}, max ${fmt(s.max)}, mean ${fmt(s.mean)}` : "–");

/** The statistics of this build and of the baseline, once where they read the same. */
export function statsText(pv, bv) {
  const a = stat(pv.meta.stats);
  if (!bv) return a;
  const b = stat(bv.meta.stats);
  return a === b ? `${a} in both builds` : `this build ${a}; baseline ${b}`;
}

/**
 * How variable `pv` compares with the baseline variable `bv`, from `product`.
 *
 * `status` is that of the variable (see compare.variableInfo), `baseKey` names the selected
 * baseline, if any.
 */
export function comparison(pv, bv, product, status, baseKey) {
  if (!bv) return baseKey ? "The baseline does not have this variable." : "No baseline.";
  if (status === "same") return "Identical to the baseline: the checksums of the full fields agree.";
  const units = prettyUnits(pv.meta.units);
  // The statistics that the packer computed over the full field, where it could.
  const d = pv.meta.diff?.[baseKey];
  if (d && d.comparable === false) return `Differs from the baseline; they cannot be compared value by value because ${d.why}.`;
  if (d && d.maxabs === 0) {
    return "Differs from the baseline, but the plotted values agree: the difference lies below single precision, or at output times that the viewer leaves out.";
  }
  if (d && d.maxabs !== undefined) {
    const over = { maps: "over every map", section: "over the section", columns: "over every column", series: "" }[d.product] || "";
    return `Differs from the baseline. Largest difference ${fmt(d.maxabs)} ${units}, ${relText(d.rel)}; root mean square ${fmt(d.rms)}${over ? `, ${over}` : ""}.`;
  }
  // Otherwise the statistics of the products that the page has loaded.
  const relTo = ({ maxabs, range }) => (range > 0 ? ` (${fmt((100 * maxabs) / range)} % of the range)` : "");
  if (product === "maps") {
    const other = pv.products.zonal ? "zonal" : "series";
    const c = compare(pv, bv, other);
    if (!c.ok) return `Differs from the baseline. ${c.why}`;
    const where = other === "zonal" ? "zonal means" : "area-weighted mean";
    return `Differs from the baseline. In the ${where}, the largest difference is ${fmt(c.stats.maxabs)} ${units}${relTo(c.stats)}; the caption of the map compares the map on screen.`;
  }
  const c = compare(pv, bv, product);
  if (!c.ok) return `Differs from the baseline. ${c.why}`;
  const where = c.identical ? " The plotted values agree, so the difference is in parts of the field that are not plotted." : "";
  return `Differs from the baseline. Largest difference ${fmt(c.stats.maxabs)} ${units}${relTo(c.stats)}, root mean square ${fmt(c.stats.rms)}.${where}`;
}

/** The non-finite values and the values outside the bounds of the quantity, in both builds, or "". */
export function checksText(pv, bv) {
  const c = pv.meta.checks || {};
  const bc = bv?.meta.checks || {};
  const parts = [];
  if (c.nonfinite) parts.push(`${count(c.nonfinite, "non-finite value")}${bv ? `, ${bc.nonfinite ?? 0} in the baseline` : ""}`);
  const b = c.bounds;
  if (b?.violations) {
    const upper = b.upper !== null && b.upper !== undefined;
    const range = upper ? `outside [${b.lower}, ${b.upper}]` : `below ${b.lower}`;
    // The distance from the bound, because a value just past it reads as the bound itself.
    const beyond = upper && b.worst > b.upper ? `${fmt(b.worst - b.upper)} above ${b.upper}` : `${fmt(b.lower - b.worst)} below ${b.lower}`;
    parts.push(`${count(b.violations, "value")} ${range}, the farthest ${beyond}${bv ? `, ${bc.bounds?.violations ?? 0} in the baseline` : ""}`);
  }
  return parts.length ? `${parts.join("; ")}.` : "";
}

/** How the two maps on screen differ, from their formatted largest difference, percent and rms. */
function differenceSentence(pv, maxabs, percent, rms) {
  const rel = percent === null ? "" : ` (${percent} % of the range on the map)`;
  return `On this map: largest difference ${maxabs} ${prettyUnits(pv.meta.units)}${rel}, root mean square ${rms}.`;
}

/** How the map on screen of variable `pv` compares with the baseline's (`planes`, see figures.mapFigure). */
export function mapComparison(pv, bv, planes) {
  if (!comparable(pv, bv, "maps").ok) return "";
  const d = planes.base ? diffstats(planes.pr, planes.base) : null;
  if (!d) return "The baseline has no map here.";
  if (same(planes.pr, planes.base)) return "On this map the two builds agree.";
  return differenceSentence(pv, fmt(d.maxabs), d.range > 0 ? fmt((100 * d.maxabs) / d.range) : null, fmt(d.rms));
}

/** The longest sentence that mapComparison can give for variable `pv`, with the widest numbers. */
export function widestMapComparison(pv, bv) {
  if (!comparable(pv, bv, "maps").ok) return "";
  const widest = fmt(8.888e-88);
  return differenceSentence(pv, widest, widest, widest);
}
