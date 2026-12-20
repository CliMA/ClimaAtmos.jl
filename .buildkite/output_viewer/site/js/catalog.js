// The variable catalog: output names grouped into quantities that a person recognizes, with the
// search over them, and the simulations of a build against those quantities. Pure functions on
// the variable descriptions of a run.

import { kindOf } from "./kinds.js";
import { RANK } from "./compare.js";

const TAIL = /,\s*(?:(?:average|max|min|maximum|minimum)\s+within\s+.*|instantaneous)\s*$/i;
// ClimaAtmos spells the long name of clwen "Envrionment Mass Fraction of Cloud Liquid Water".
const PART = /^(Updraft|Environment|Envrionment)\s+(.+)$/;
const TENDENCY = /^(.+?)\s+tendency from process\s+(.+)$/i;

/** A long name without the reduction and period that ClimaDiagnostics appends to it. */
export function baseName(longName) {
  return String(longName || "").replace(TAIL, "").trim();
}

const capitalize = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

export const REDUCTIONS = { average: "Average", inst: "Instantaneous", max: "Maximum", min: "Minimum" };
const REDUCTION_ORDER = ["average", "inst", "max", "min"];

const UNITS = { s: "second", m: "minute", h: "hour", d: "day", M: "month", y: "year" };

/**
 * A period such as `1h`, `10m`, `1d`, `1M`, `500s`, `1m_40s` or, in steps, `10it`, as
 * ClimaDiagnostics writes it in a file name, in words.
 */
export function periodLabel(p) {
  const text = String(p || "");
  const steps = /^(\d+)it$/.exec(text);
  if (steps) return `${steps[1]} step${Number(steps[1]) === 1 ? "" : "s"}`;
  const parts = [...text.matchAll(/([0-9.]+)([a-zA-Z])/g)];
  if (!/^(?:[0-9.]+[a-zA-Z]_?)+$/.test(text) || parts.some((m) => !UNITS[m[2]])) return text;
  return parts.map((m) => `${m[1]} ${UNITS[m[2]]}${Number(m[1]) === 1 ? "" : "s"}`).join(" ");
}

/**
 * The label of an output variant, such as "Average, 1 hour", "Instantaneous, 10 minutes" or
 * "Average, 1 day, on pressure levels".
 */
export function variantLabel(v) {
  const words = [REDUCTIONS[v.reduction] || v.reduction || "Output"];
  if (v.period) words.push(periodLabel(v.period));
  if (v.coordinates) words.push(v.coordinates === "pressure" ? "on pressure levels" : `in ${v.coordinates} coordinates`);
  return words.join(", ");
}

const TOPICS = [
  ["Temperature and energy", ["ta", "thetaa", "tas", "ts", "ha", "msea", "ke", "dsevi"]],
  ["Moisture", ["hus", "hur", "hussfc", "husv", "hurvi"]],
  ["Clouds and condensate", ["cl", "cli", "clw", "clt", "ssati", "ssatl"]],
  ["Precipitation and water paths", ["pr", "prra", "prsn", "husra", "hussn", "prw", "clivi", "clwvi", "lwp", "iwp", "rwp", "swp", "clvi"]],
  ["Radiation", (s) => /^r[sl]/.test(s)],
  ["Surface fluxes", ["hfss", "hfls", "hfes", "evspsbl"]],
  ["Wind and state", ["ua", "va", "wa", "uas", "vas", "rv", "pfull", "rhoa", "zg", "orog"]],
  ["Turbulence and convection", ["tke", "lmix", "edt", "evu", "entr", "detr", "turbentr", "strain", "bgrad", "ar", "Dh_smag", "Dv_smag", "strainh_smag", "strainv_smag"]],
  ["Gravity waves", (s) => s.startsWith("nogw_") || s.endsWith("nogw")],
  ["Tracers", (s) => s.startsWith("q_gas")],
  ["Tendencies", (s) => s.startsWith("tn_")],
];
export const TOPIC_ORDER = [...TOPICS.map(([t]) => t), "Other"];

/**
 * The labels of a topic above the narrow columns of the overview's tables.
 *
 * Each topic has a short label and a shorter one.
 */
export const TOPIC_LABELS = {
  "Temperature and energy": ["Temperature", "Temp."],
  Moisture: ["Moisture", "Moist."],
  "Clouds and condensate": ["Clouds", "Cl."],
  "Precipitation and water paths": ["Precipitation", "Precip."],
  Radiation: ["Radiation", "Rad."],
  "Surface fluxes": ["Surface", "Surf."],
  "Wind and state": ["Wind, state", "Wind"],
  "Turbulence and convection": ["Turbulence", "Turb."],
  "Gravity waves": ["Gravity waves", "Grav."],
  Tracers: ["Tracers", "Trac."],
  Tendencies: ["Tendencies", "Tend."],
  Other: ["Other", "Oth."],
};

/** The topic of a short name, and its place in the list of the topic. */
function topicOf(short) {
  for (const [name, rule] of TOPICS) {
    if (Array.isArray(rule) ? rule.includes(short) : rule(short)) return [name, Array.isArray(rule) ? rule.indexOf(short) : Infinity];
  }
  return ["Other", Infinity];
}

/**
 * Map each short name of `names` to its quantity.
 *
 * A tendency `tn_<q>_<process>` belongs to `tn_<q>_*`, and an updraft or environment part `<q>up`
 * or `<q>en` belongs to `<q>` where `<q>` is among the names or both parts are. Any other name is
 * a quantity of its own.
 */
export function quantities(names) {
  const has = new Set(names);
  const out = new Map();
  for (const s of has) {
    const t = /^tn_([^_]+)_./.exec(s);
    const p = /^(.+)(up|en)$/.exec(s);
    if (t) out.set(s, `tn_${t[1]}_*`);
    else if (p && (has.has(p[1]) || (has.has(`${p[1]}up`) && has.has(`${p[1]}en`)))) out.set(s, p[1]);
    else out.set(s, s);
  }
  return out;
}

const changed = (c) => c.status === "differs" || c.status === "new";
// The size of a difference for ranking: a size in the plotted values above none.
const known = (rel) => (rel > 0 ? rel : -1);

/**
 * Place the simulations of a build against the quantities of their output.
 *
 * `infoOf(run, id)` gives { status, rel } of a variable (see variableInfo). Returns `rows`, one
 * per simulation in the order of their keys, and `groups`, the quantities by topic as
 * [{ topic, cols: [{ key, names }] }]. A row holds the counts of its variables `n`, of those that
 * differ `nd` and of those not in the baseline `nnew`, its largest difference in the plotted
 * values `rel` with the variable `top` that has it, whether a difference lies outside the plotted
 * values `unplotted`, and `cells`, a Map from quantity to a cell.
 * A cell holds the status, the difference and the id of its most notable variable, its counts
 * `n`, `nd` and `nnew`, its short names, and `diffs`, its variables that differ, the largest
 * first. With `all`, every simulation and quantity; otherwise only the simulations with a
 * variable that differs or is not in the baseline, and the quantities with such a variable.
 */
export function outputGrid(runs, infoOf, all = false) {
  const quantity = quantities(runs.flatMap((r) => r.variables.map((v) => v.short_name)));
  const rows = [];
  for (const r of runs) {
    const row = { key: r.key, skipped: r.skipped || 0, n: 0, nd: 0, nnew: 0, rel: null, top: null, unplotted: false, cells: new Map() };
    for (const v of r.variables) {
      const { status, rel = null } = infoOf(r, v.id);
      const k = quantity.get(v.short_name);
      if (!row.cells.has(k)) row.cells.set(k, { status: "none", rel: null, id: null, n: 0, nd: 0, nnew: 0, names: new Set(), diffs: [] });
      const c = row.cells.get(k);
      c.n++;
      row.n++;
      c.names.add(v.short_name);
      if (status === "differs") {
        c.nd++;
        row.nd++;
        c.diffs.push({ id: v.id, name: v.short_name, rel });
        if (rel > 0 && rel > (row.rel ?? 0)) Object.assign(row, { rel, top: { id: v.id, name: v.short_name } });
        if (rel === 0) row.unplotted = true;
      }
      if (status === "new") (c.nnew++, row.nnew++);
      const better = RANK[status] > RANK[c.status] || (status === "differs" && c.status === "differs" && known(rel) > known(c.rel));
      if (!c.id || better) Object.assign(c, { status, rel, id: v.id });
    }
    for (const c of row.cells.values()) c.diffs.sort((a, b) => known(b.rel) - known(a.rel));
    if (all || [...row.cells.values()].some(changed)) rows.push(row);
  }
  rows.sort((a, b) => a.key.localeCompare(b.key));
  const keys = new Set(rows.flatMap((row) => [...row.cells].filter(([, c]) => all || changed(c)).map(([k]) => k)));
  const names = new Map([...keys].map((k) => [k, new Set()]));
  for (const row of rows) for (const [k, c] of row.cells) for (const s of keys.has(k) ? c.names : []) names.get(k).add(s);
  // A part whose quantity the build does not write, such as a lone updraft area,
  // takes the topic of that quantity.
  const topic = (k) => (topicOf(k)[0] === "Other" && /(up|en)$/.test(k) ? topicOf(k.slice(0, -2)) : topicOf(k));
  const cols = [...names].map(([key, ns]) => ({ key, names: [...ns].sort(), at: topic(key) }));
  cols.sort((a, b) => TOPIC_ORDER.indexOf(a.at[0]) - TOPIC_ORDER.indexOf(b.at[0]) || a.at[1] - b.at[1] || a.key.localeCompare(b.key));
  const groups = [];
  for (const { key, names: ns, at } of cols) {
    if (groups[groups.length - 1]?.topic !== at[0]) groups.push({ topic: at[0], cols: [] });
    groups[groups.length - 1].cols.push({ key, names: ns });
  }
  return { rows, groups };
}

/**
 * Group the variables of a run into families, one for each quantity, such as air temperature.
 *
 * A family holds its members (grid mean, updraft and environment, or the processes of a tendency)
 * and, for each member, its output variants (reduction and period).
 * `statusOf(id)` gives "same", "differs", "new" or "none",
 * or { status, rel, problem } (see variableInfo).
 * Returns { families, byId }, the families sorted by topic and name.
 */
export function catalog(metas, statusOf = () => "none") {
  const infoOf = (id) => {
    const x = statusOf(id);
    return typeof x === "string" ? { status: x, rel: null, problem: null } : x;
  };
  const fams = new Map();
  for (const m of metas) {
    const short = m.short_name || m.id;
    const base = baseName(m.long_name) || short;
    let key, name, part = "Grid mean", process = null, rep = short;
    const t = TENDENCY.exec(base);
    const p = PART.exec(base);
    if (t) {
      name = `${capitalize(t[1])} tendency`;
      key = `t:${name.toLowerCase()}`;
      process = t[2];
    } else if (p) {
      name = capitalize(p[2]);
      key = `n:${name.toLowerCase()}`;
      part = p[1] === "Updraft" ? "Updraft" : "Environment";
      rep = short.replace(/(up|en)$/, "");
    } else {
      name = capitalize(base);
      key = `n:${name.toLowerCase()}`;
    }
    if (!fams.has(key)) fams.set(key, { key, name, members: new Map(), reps: new Set() });
    const f = fams.get(key);
    f.reps.add(rep);
    const mkey = `${short}|${part}|${process ?? ""}`;
    if (!f.members.has(mkey)) f.members.set(mkey, { short, part, process, variants: [] });
    const size = m.size || [];
    f.members.get(mkey).variants.push({
      id: m.id,
      reduction: m.reduction || "",
      period: m.period || "",
      coordinates: m.coordinates || "",
      ntime: size.length ? size[size.length - 1] : 0,
      kind: kindOf(m),
      ...infoOf(m.id),
      meta: m,
    });
  }
  const byId = new Map();
  const families = [];
  const partOrder = { "Grid mean": 0, Updraft: 1, Environment: 2 };
  for (const f of fams.values()) {
    const members = [...f.members.values()];
    members.sort((a, b) => partOrder[a.part] - partOrder[b.part] || String(a.process ?? "").localeCompare(String(b.process ?? "")) || a.short.localeCompare(b.short));
    const parts = new Set(members.map((x) => x.part));
    for (const mem of members) {
      mem.variants.sort((a, b) => a.coordinates.localeCompare(b.coordinates) || REDUCTION_ORDER.indexOf(a.reduction) - REDUCTION_ORDER.indexOf(b.reduction) || b.ntime - a.ntime || a.period.localeCompare(b.period));
      mem.label = mem.process ?? (parts.size === members.length ? mem.part : mem.part === "Grid mean" ? mem.short : `${mem.part} (${mem.short})`);
    }
    const rep = [...f.reps][0];
    const all = members.flatMap((x) => x.variants);
    const shorts = [...new Set(members.map((x) => x.short))];
    const rels = all.map((v) => v.rel).filter((r) => r !== null && r !== undefined);
    const problems = all.map((v) => v.problem).filter(Boolean);
    const fam = {
      key: f.key,
      name: f.name,
      topic: topicOf(rep)[0],
      members,
      shorts,
      kind: members[0].variants[0].kind,
      status: all.reduce((s, v) => (RANK[v.status] > RANK[s] ? v.status : s), "none"),
      differing: all.filter((v) => v.status === "differs").length,
      rel: rels.length ? Math.max(...rels) : null,
      problem: problems.includes("new") ? "new" : problems.length ? "old" : null,
      haystack: [f.name, ...shorts, ...all.map((v) => v.id), ...members.map((x) => x.process || "")].join(" ").toLowerCase(),
    };
    families.push(fam);
    for (const mem of members) for (const v of mem.variants) byId.set(v.id, { family: fam, member: mem, variant: v });
  }
  families.sort((a, b) => TOPIC_ORDER.indexOf(a.topic) - TOPIC_ORDER.indexOf(b.topic) || a.name.localeCompare(b.name));
  return { families, byId };
}

/** The variant a family opens with: the first member, average before instantaneous, most times. */
export function defaultVariant(family) {
  return family.members[0].variants[0];
}

/**
 * Score how well `query` matches `text`.
 *
 * Every word of the query must appear in order as a subsequence;
 * contiguous runs, matches at the start of a word, whole-word substrings,
 * and most of all a substring at the start of the text score higher.
 * Returns -Infinity when a word does not match.
 */
export function fuzzyScore(query, text) {
  let total = 0;
  for (const word of query.toLowerCase().split(/\s+/).filter(Boolean)) {
    let s = 0, from = 0, prev = -2;
    for (const ch of word) {
      const i = text.indexOf(ch, from);
      if (i < 0) return -Infinity;
      s += i === prev + 1 ? 4 : 1;
      if (i === 0 || " _-,".includes(text[i - 1])) s += 3;
      prev = i;
      from = i + 1;
    }
    const at = text.indexOf(word);
    if (at >= 0) s += 15 + (at === 0 ? 25 : " _-,".includes(text[at - 1]) ? 15 : 0);
    total += s;
  }
  return total;
}

/** Families that match `query`, best first. */
export function search(families, query) {
  const q = query.trim();
  if (!q) return families;
  return families
    .map((f) => {
      const exact = f.shorts.some((x) => x.toLowerCase() === q.toLowerCase()) || f.members.some((m) => m.variants.some((v) => v.id === q));
      return [fuzzyScore(q, f.haystack) - f.haystack.length / 200 + (exact ? 1000 : 0), f];
    })
    .filter(([s]) => Number.isFinite(s))
    .sort((a, b) => b[0] - a[0])
    .map(([, f]) => f);
}

/**
 * The variant of family `f` that best matches `query`, by its id and its member's label.
 *
 * An empty query gives the default variant.
 */
export function bestVariant(f, query) {
  let v = defaultVariant(f);
  const q = query.trim();
  if (!q) return v;
  let best = -Infinity;
  for (const m of f.members) {
    for (const x of m.variants) {
      const s = fuzzyScore(q, `${x.id} ${m.label}`.toLowerCase()) + (x === v ? 0.5 : 0);
      if (s > best) [best, v] = [s, x];
    }
  }
  return v;
}
