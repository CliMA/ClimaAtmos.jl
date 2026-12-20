// Text for numbers, units, times and heights. Pure functions, used by the figures and the page.

const SUPERSCRIPT = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻", "+": "⁺" };

/** A number with four significant digits, or a dash. */
export function fmt(x) {
  if (x === null || x === undefined || !Number.isFinite(x)) return "–";
  if (x === 0) return "0";
  const a = Math.abs(x);
  return a >= 1e5 || a < 1e-3 ? x.toExponential(3) : Number(x.toPrecision(4)).toString();
}

/**
 * Units with their exponents as superscripts.
 *
 * "kg kg^-1" becomes "kg kg⁻¹", "m^2 s^-2" becomes "m² s⁻²",
 * and the CF form "m s-1" becomes "m s⁻¹".
 */
export function prettyUnits(units) {
  const sup = (e) => [...e].map((c) => SUPERSCRIPT[c] ?? c).join("");
  return String(units ?? "")
    .replace(/(\S)(?:\^|\*\*)([+-]?\d+)/g, (_, base, e) => base + sup(e))
    .replace(/\b([A-Za-z]+)([+-]?\d+)\b/g, (m, base, e) => (/^[A-Za-z]+$/.test(base) ? base + sup(e) : m));
}

/** Ten to the power `k`, as 10⁻⁵. */
export const powerOfTen = (k) => prettyUnits(`10^${k}`);

/** A step of 1, 2 or 5 times a power of ten, near `x`. */
export function niceStep(x) {
  const p = 10 ** Math.floor(Math.log10(x || 1));
  const m = x / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : 5) * p;
}

/** A tick label: plain digits from 0.001 to 99999, powers of ten as 10⁻⁵ or 2×10⁻⁵ otherwise. */
export function tickLabel(v) {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e-3 && a < 1e5) return String(Number(v.toPrecision(6)));
  const k = Math.floor(Math.log10(a) + 1e-9);
  const m = Number((v / 10 ** k).toPrecision(3));
  return m === 1 ? powerOfTen(k) : `${m}×${powerOfTen(k)}`;
}

/** The date and time `seconds` after the reference date `since`, as YYYY-MM-DD HH:MM, or null. */
export function dateLabel(since, seconds) {
  const s = String(since || "").trim();
  if (!s) return null;
  const t0 = Date.parse(s.replace(" ", "T") + (/[zZ]|[+-]\d\d:?\d\d$/.test(s) ? "" : "Z"));
  if (!Number.isFinite(t0)) return null;
  return new Date(t0 + seconds * 1000).toISOString().slice(0, 16).replace("T", " ");
}

/** A time axis in a readable unit: seconds become minutes, hours or days by their span. */
export function timeAxis(seconds) {
  const t = Array.from(seconds);
  const span = t.length ? t[t.length - 1] - t[0] : 0;
  const [unit, f] = span >= 2 * 86400 ? ["days", 86400] : span >= 2 * 3600 ? ["hours", 3600] : span >= 120 ? ["minutes", 60] : ["seconds", 1];
  return { values: t.map((x) => x / f), unit, factor: f };
}

/**
 * Output time `k` of a variable in words, from its time coordinate `time` and its `reduction`.
 *
 * An average, maximum or minimum whose windows the packer recorded (`time.bounds`, the start and
 * end of each window in turn) is named by its window, in a unit fitted to the span of all the
 * windows; any other output is named by its time, in the unit of the time axis.
 * `form` "after" gives words that follow a noun, as " averaged over 14 to 15 hours", ", the
 * maximum over 14 to 15 hours" or " at 14 hours"; "clause" gives "averaged over 14 to 15 hours" or
 * "14 hours"; and "bare" gives "14 to 15 hours" or "14 hours".
 */
export function whenText(time, k, reduction, form = "after") {
  const lead = { average: " averaged over", max: ", the maximum over", min: ", the minimum over" }[reduction];
  if (windowed(time, reduction)) {
    const b = time.bounds;
    const span = timeAxis([b[0], b[b.length - 1]]);
    const [start, end] = [b[2 * k] / span.factor, b[2 * k + 1] / span.factor];
    const words = `${fmt(start)} to ${fmt(end)} ${end === 1 ? span.unit.replace(/s$/, "") : span.unit}`;
    return form === "bare" ? words : form === "clause" ? `${lead.replace(/^,? /, "")} ${words}` : `${lead} ${words}`;
  }
  const t = timeAxis(time.values);
  const words = `${fmt(t.values[k])} ${t.unit}`;
  return form === "after" ? ` at ${words}` : words;
}

/** Whether the output times of a variable are named by their windows (see whenText). */
export const windowed = (time, reduction) => ["average", "max", "min"].includes(reduction) && time.bounds?.length === 2 * time.values.length;

/**
 * The vertical axis of coordinate `coord` ({ values, units, kind }): height, or pressure drawn top down.
 *
 * Height is in km when it reaches above 5 km and in m otherwise, and pressure is in hPa. `kind`
 * names a pressure other than that of pressure levels, such as "mean pressure" (see
 * pressure.withPressure). Returns { values, unit, label, kind, reversed }, with `label` the
 * name of the axis.
 */
export function heightAxis(coord) {
  const v = Array.from(coord.values);
  const pressure = (values) => ({ values, unit: "hPa", label: coord.kind ?? "pressure", kind: coord.kind ?? "pressure", reversed: true });
  if (coord.units === "Pa") return pressure(v.map((x) => x / 100));
  if (coord.units === "hPa") return pressure(v);
  if (coord.units === "m" && Math.max(...v) > 5000) return { values: v.map((x) => x / 1000), unit: "km", label: "height", kind: "height", reversed: false };
  return { values: v, unit: coord.units || "", label: "height", kind: "height", reversed: false };
}

/** Level `k` of vertical axis `z` (see heightAxis) in words, as "1.5 km" or "508 hPa mean pressure". */
export const levelText = (z, k) => `${fmt(z.values[k])} ${z.unit}${z.kind === "mean pressure" ? " mean pressure" : ""}`;

/**
 * A horizontal axis named `name`: distance in km when it reaches beyond 5 km and in m otherwise.
 *
 * Returns { values, unit, label }.
 */
export function distanceAxis(x, units, name) {
  const v = Array.from(x);
  const far = units === "m" && Math.max(...v.map(Math.abs)) > 5000;
  const unit = far ? "km" : units || "";
  return { values: far ? v.map((a) => a / 1000) : v, unit, label: unit ? `${name} (${unit})` : name };
}

/** A latitude or longitude, as 2.6° S. */
export const deg = (v, pos, neg) => `${Math.abs(v).toFixed(1)}° ${v >= 0 ? pos : neg}`;

/**
 * A relative difference as text, such as "2.4 % of the range".
 *
 * A field that differs where the plotted values agree gives "not in the plotted values", and a
 * difference of unknown size "size not known".
 */
export function relText(rel) {
  if (rel === null || rel === undefined) return "size not known";
  if (rel === 0) return "not in the plotted values";
  return `${percent(rel)} of the range`;
}

/** A fraction as a percentage of two significant digits: "54 %", "0.11 %" or "3.1×10⁻⁵ %". */
export function percent(rel) {
  if (!Number.isFinite(rel)) return "–";
  const p = 100 * rel;
  const m = Number(p.toPrecision(2));
  if (m === 0 || Math.abs(m) >= 1e-3) return `${m} %`;
  const [mantissa, exponent] = p.toExponential(1).split("e");
  return `${Number(mantissa)}×${powerOfTen(Number(exponent))} %`;
}

/** The largest difference of a variable that differs, as text: "up to 2.4 % of the range". */
export const upTo = (rel) => (rel === 0 || rel === null || rel === undefined ? relText(rel) : `up to ${relText(rel)}`);

/** A duration in seconds, minutes or hours. */
export function duration(s) {
  if (s === null || s === undefined) return "–";
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${(s / 60).toFixed(1)} min`;
  return `${(s / 3600).toFixed(2)} h`;
}

/** A count with its noun, singular for one: "1 variable", "3 variables". */
export const count = (n, noun, plural = `${noun}s`) => `${n} ${n === 1 ? noun : plural}`;

/** "differs" after a count of one, "differ" otherwise. */
export const differ = (n) => (n === 1 ? "differs" : "differ");

/** A number of bytes in kB or MB. */
export const bytes = (n) => (n < 1e6 ? `${Math.max(1, Math.round(n / 1e3))} kB` : `${(n / 1e6).toFixed(1)} MB`);
