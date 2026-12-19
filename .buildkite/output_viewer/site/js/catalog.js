// The variable catalog: output names grouped into quantities that a person recognizes, with the
// search over them. Pure functions on the variable descriptions of a run.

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

/** A period such as `1h`, `10m`, `1d`, `1M` or `500s` in words. */
export function periodLabel(p) {
  const m = /^([0-9.]+)([a-zA-Z]+)$/.exec(p || "");
  if (!m) return p || "";
  const n = Number(m[1]);
  const unit = { s: "second", m: "minute", h: "hour", d: "day", M: "month", y: "year" }[m[2]] || m[2];
  return `${m[1]} ${unit}${n === 1 ? "" : "s"}`;
}

/** The label of an output variant, such as "Average, 1 hour" or "Instantaneous, 10 minutes". */
export function variantLabel(v) {
  const r = REDUCTIONS[v.reduction] || v.reduction || "Output";
  return v.period ? `${r}, ${periodLabel(v.period)}` : r;
}

const CATEGORIES = [
  ["Temperature and energy", ["ta", "thetaa", "tas", "ts", "ha", "msea", "ke", "dsevi"]],
  ["Moisture", ["hus", "hur", "hussfc", "husv", "hurvi"]],
  ["Clouds and condensate", ["cl", "cli", "clw", "husra", "hussn", "clt", "ssati", "ssatl"]],
  ["Precipitation and water paths", ["pr", "prra", "prsn", "prw", "clivi", "clwvi", "lwp", "iwp", "rwp", "swp", "clvi"]],
  ["Radiation", (s) => /^r[sl]/.test(s)],
  ["Surface fluxes", ["hfss", "hfls", "hfes", "evspsbl"]],
  ["Wind and state", ["ua", "va", "wa", "uas", "vas", "rv", "pfull", "rhoa", "zg", "orog"]],
  ["Turbulence and convection", ["tke", "lmix", "edt", "evu", "entr", "detr", "turbentr", "strain", "bgrad", "ar", "Dh_smag", "Dv_smag", "strainh_smag", "strainv_smag"]],
  ["Gravity waves", (s) => s.startsWith("nogw_") || s.endsWith("nogw")],
  ["Tracers", (s) => s.startsWith("q_gas")],
  ["Tendencies", (s) => s.startsWith("tn_")],
];
export const CATEGORY_ORDER = [...CATEGORIES.map(([c]) => c), "Other"];

function categoryOf(short) {
  for (const [name, rule] of CATEGORIES) if (Array.isArray(rule) ? rule.includes(short) : rule(short)) return name;
  return "Other";
}

/**
 * Group the variables of a run into families: one quantity, such as air temperature, with its
 * members (grid mean, updraft and environment, or the processes of a tendency) and, for each
 * member, its output variants (reduction and period). `statusOf(id)` gives "same", "differs",
 * "new" or "none", or { status, rel, problem } (see variableInfo). Returns { families, byId },
 * the families sorted by category and name.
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
      mem.variants.sort((a, b) => REDUCTION_ORDER.indexOf(a.reduction) - REDUCTION_ORDER.indexOf(b.reduction) || b.ntime - a.ntime || a.period.localeCompare(b.period));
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
      category: categoryOf(rep),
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
  families.sort((a, b) => CATEGORY_ORDER.indexOf(a.category) - CATEGORY_ORDER.indexOf(b.category) || a.name.localeCompare(b.name));
  return { families, byId };
}

/** The variant a family opens with: the first member, average before instantaneous, most times. */
export function defaultVariant(family) {
  return family.members[0].variants[0];
}

/**
 * Score how well `query` matches `text`: every word of the query must appear in order as a
 * subsequence; contiguous runs, matches at the start of a word, whole-word substrings, and most
 * of all a substring at the start of the text score higher. Returns -Infinity when a word does
 * not match.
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
 * The variant of family `f` that best matches `query`, by its id and its member's label, or the
 * default variant when the query is empty.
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
