// How the output of this build compares with a baseline: per variable from the checksums and
// difference statistics that the packer records in the manifests, and per product from the
// decoded arrays. Pure functions.

import { diffstats, same } from "./kernels.js";
import { sameShape } from "./blob.js";
import { upTo, count, differ } from "./format.js";

/** Order of the statuses, from the least to the most notable. */
export const RANK = { none: 0, same: 1, new: 2, differs: 3 };

/** The most notable status of a list of variants. */
export const worst = (vs) => vs.reduce((s, v) => (RANK[v.status] > RANK[s] ? v.status : s), "none");

const indexes = new WeakMap();

/** The variables of a manifest run entry by id, built once per entry. */
function variablesOf(run) {
  let m = indexes.get(run);
  if (!m) indexes.set(run, (m = new Map(run.variables.map((v) => [v.id, v]))));
  return m;
}

/** The runs of a manifest by key. */
export function runsByKey(manifest) {
  return new Map((manifest?.runs || []).map((r) => [r.key, r]));
}

/**
 * How a variable compares with the baseline, from the checksums in the manifests.
 *
 * The result is "same", "differs", "new" (no baseline variable) or "none" (no baseline at all).
 */
export function status(run, id, baseRun) {
  if (!baseRun) return "none";
  const a = variablesOf(run).get(id);
  const b = variablesOf(baseRun).get(id);
  if (!b) return "new";
  return a && a.crc32c === b.crc32c ? "same" : "differs";
}

/**
 * What the page shows about variable `id` of a run against baseline `baseKey`.
 *
 * From the run's entry in the manifest, it gives `status` ("same", "differs", "new" or "none"),
 * `rel` (the largest difference as a fraction of the field's range),
 * and `problem` ("new" when non-finite values or bound violations appear
 * that the baseline does not have, "old" when the baseline has them too, null otherwise).
 * Manifests without comparisons fall back to the checksums.
 */
export function variableInfo(run, id, baseKey, baseRun) {
  const v = variablesOf(run).get(id);
  const bad = v ? (v.nonfinite || 0) + (v.violations || 0) : 0;
  if (!baseRun || !baseKey) return { status: "none", rel: null, problem: bad ? "old" : null };
  const d = v?.diff?.[baseKey];
  if (!d) {
    const st = status(run, id, baseRun);
    return { status: st, rel: null, problem: bad ? (st === "new" ? "new" : "old") : null };
  }
  // A problem is new when the baseline has none of that kind; more of a kind it already has is not.
  const fresh = ((v.nonfinite || 0) > 0 && !(d.nonfinite_base > 0)) || ((v.violations || 0) > 0 && !(d.violations_base > 0));
  const problem = !bad ? null : fresh ? "new" : "old";
  return { status: d.identical ? "same" : "differs", rel: d.identical ? 0 : d.rel ?? null, problem };
}

/**
 * What the page shows about variable `id` of a run against the selected baseline.
 *
 * It is variableInfo, except that a variable of a run that the selected baseline does not have is
 * new, with any problem it has; `hasBaseline` tells whether a baseline is selected.
 */
export function cellInfo(run, id, baseKey, baseRun, hasBaseline) {
  if (!hasBaseline || baseRun) return variableInfo(run, id, baseKey, baseRun);
  const v = variablesOf(run).get(id);
  return { status: "new", rel: null, problem: v && (v.nonfinite || 0) + (v.violations || 0) ? "new" : null };
}

/**
 * The verdict on a whole run against the selected baseline.
 *
 * It holds `cls`, which is "none" (no baseline selected, or no variable read),
 * "new" (the run is not in the baseline), "same" or "differs";
 * a line of text; the largest relative difference; and the most notable problem of its variables.
 */
export function runVerdict(run, baseRun, baseKey, hasBaseline) {
  if (!run.variables.length) return { cls: "none", text: run.skipped ? "no output could be read" : "no variables", rel: null, problem: null, unread: Boolean(run.skipped) };
  const infos = run.variables.map((v) => variableInfo(run, v.id, baseKey, baseRun));
  const problem = infos.some((x) => x.problem === "new") ? "new" : infos.some((x) => x.problem) ? "old" : null;
  if (!hasBaseline) return { cls: "none", text: count(run.variables.length, "variable"), rel: null, problem };
  if (!baseRun) return { cls: "new", text: "not in baseline", rel: null, problem };
  const differs = infos.filter((x) => x.status === "differs");
  const fresh = infos.filter((x) => x.status === "new").length;
  const rels = differs.map((x) => x.rel).filter((r) => r !== null);
  const rel = rels.length ? Math.max(...rels) : null;
  if (!differs.length && !fresh) return { cls: "same", text: "matches", rel: 0, problem };
  // Variables that the baseline of the simulation does not have, as after a change of the output.
  const absent = fresh ? `${count(fresh, "variable")} not in baseline` : "";
  if (!differs.length) return { cls: "new", text: absent, rel: null, problem };
  return { cls: "differs", text: `${differs.length} of ${infos.length} ${differ(differs.length)}${rel !== null ? `, ${upTo(rel)}` : ""}${absent ? `; ${absent}` : ""}`, rel, problem };
}

/**
 * Whether product `name` of `pv` and of the baseline `bv` sample the same points.
 *
 * Only then does their difference mean something.
 * Returns { ok, why }.
 */
export function comparable(pv, bv, name) {
  if (!bv) return { ok: false, why: "No baseline for this variable." };
  const p = pv.products[name];
  const b = bv.products[name];
  if (!p || !b) return { ok: false, why: "The baseline does not have this product." };
  if (!sameShape(p, b)) {
    return { ok: false, why: `Sizes differ: ${p.shape.join(" × ")} here, ${b.shape.join(" × ")} in the baseline.` };
  }
  if (String(p.z_index) !== String(b.z_index) || String(p.time_index) !== String(b.time_index)) {
    return { ok: false, why: "The products sample different levels or times." };
  }
  if (!same(pv.coords.time.values, bv.coords.time.values)) return { ok: false, why: "The output times differ." };
  return { ok: true, why: "" };
}

/** Difference statistics of product `name` against the baseline, or { ok: false, why }. */
export function compare(pv, bv, name) {
  const c = comparable(pv, bv, name);
  if (!c.ok) return c;
  const p = pv.products[name].data;
  const b = bv.products[name].data;
  return { ok: true, why: "", stats: diffstats(p, b), identical: same(p, b) };
}

/**
 * The class of the size of a difference on the overview, from "d0" to "d4", or "dx".
 *
 * The classes start at 0, 1e-6, 1e-4, 0.01 and 0.1 of the range. "dx" marks a difference of
 * unknown size, or one that lies outside the plotted values.
 */
export const sizeClass = (rel) => (!(rel > 0) ? "dx" : `d${[1e-6, 1e-4, 1e-2, 1e-1].filter((b) => rel >= b).length}`);
