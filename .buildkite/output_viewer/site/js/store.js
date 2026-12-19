// The data of a viewer directory as the page uses it: the manifest of the build and of each
// baseline, the selected baseline, and the arrays of the variables, fetched when a view needs
// them and kept. See docs/format.md for the files.

import { runIndex, decodeVariable, mapBlock, blockOf } from "./blob.js";
import { runsByKey, variableInfo, runVerdict } from "./compare.js";
import { fetchBytes, explain } from "./net.js";

// The maps of one time, all levels, are kept, least recently used first out, while they fit in
// this many bytes.
const MAP_BUDGET = 256e6;

export class Store {
  /** A store that shows its transfers on the ProgressBar `bar`. */
  constructor(bar) {
    this.bar = bar;
    this.manifest = null;
    this.runs = new Map();
    // The builds to compare with, such as main and the previous push, and the one selected.
    this.baselines = [];
    this.baseManifests = new Map();
    this.baseNote = "";
    this.baseKey = null;
    this.basePath = "";
    this.base = null;
    this.baseRuns = new Map();
    this.verdicts = new Map();
    this.jobs = new Map();
    this.cache = new Map();
    this.maps = new Map();
    this.mapBytes = 0;
  }

  /** The JSON document at `url`, its transfer shown as `label`. */
  async json(url, label) {
    const { buf } = await fetchBytes(url, { progress: this.bar.track(label) });
    return JSON.parse(new TextDecoder().decode(buf));
  }

  /**
   * Read the manifest of the build and of its baselines. A baseline whose manifest fails to load
   * is left out, with a note in `baseNote`; a failure of the build's manifest throws.
   */
  async open() {
    this.manifest = await this.json("manifest.json", "the build manifest");
    this.runs = runsByKey(this.manifest);
    for (const j of this.manifest.jobs) for (const k of j.runs || []) if (!this.jobs.has(k)) this.jobs.set(k, j);
    const m = this.manifest;
    const listed = m.baselines || [];
    for (const b of listed) {
      b.label = b.label || (b.number ? `build ${b.number}` : b.key);
      try {
        this.baseManifests.set(b.key, await this.json(b.path + "manifest.json", `the manifest of ${b.label}`));
      } catch (e) {
        this.baseNote = `${b.label} did not load: ${explain(e)}`;
      }
    }
    this.baselines = listed.filter((b) => this.baseManifests.has(b.key));
  }

  /** Compare with the baseline `key`, or the first one where it is not known. */
  selectBaseline(key) {
    const b = this.baselines.find((x) => x.key === key) || this.baselines[0];
    this.baseKey = b?.key ?? null;
    this.basePath = b?.path ?? "";
    this.base = b ? this.baseManifests.get(b.key) || null : null;
    this.baseRuns = runsByKey(this.base);
    this.verdicts.clear();
  }

  /** The label of the selected baseline. */
  get baseLabel() {
    return this.baselines.find((b) => b.key === this.baseKey)?.label || "the baseline";
  }

  /** The job that ran simulation `key`. */
  jobOf(key) {
    return this.jobs.get(key);
  }

  /** What the page shows about variable `id` of run `key` against the selected baseline. */
  info(key, id) {
    return variableInfo(this.runs.get(key), id, this.baseKey, this.baseRuns.get(key));
  }

  /** The verdict on run `key` against the selected baseline (see runVerdict), computed once. */
  verdict(key) {
    let v = this.verdicts.get(key);
    if (!v) this.verdicts.set(key, (v = runVerdict(this.runs.get(key), this.baseRuns.get(key), this.baseKey, Boolean(this.base))));
    return v;
  }

  /**
   * Fetch bytes [a, b) of the blob of `run`. The size of the whole blob, which the server reports
   * with a range, must be the size recorded in the run's description; otherwise the files changed
   * after the page read the description, and the offsets would point at other data.
   */
  async fetchRange(run, a, b, label, quiet = false) {
    const url = run.dir + run.index.blob;
    const r = await fetchBytes(url, { headers: { Range: `bytes=${a}-${b - 1}` }, progress: quiet ? null : this.bar.track(label) });
    const size = r.status === 206 ? r.whole : r.buf.byteLength;
    if (run.index.blobBytes !== null && size !== null && size !== run.index.blobBytes) {
      throw new Error("the data on the server changed after this page read it; reload the page");
    }
    return r;
  }

  /** The index of run `key` of this build or of the selected baseline, loaded once. */
  loadRun(key, baseline) {
    const id = `${baseline ? `b:${this.baseKey}` : "p"}:${key}`;
    if (!this.cache.has(id)) {
      const entry = (baseline ? this.baseRuns : this.runs).get(key);
      if (!entry) return Promise.resolve(null);
      const path = (baseline ? this.basePath : "") + entry.data;
      const label = `${baseline ? "the baseline index" : "the index"} of ${key}`;
      const p = this.json(path, label).then((doc) => ({ index: runIndex(doc), dir: path.replace(/[^/]+$/, ""), whole: null, vars: new Map() }));
      this.cache.set(id, p);
      p.catch(() => this.cache.delete(id));
    }
    return this.cache.get(id);
  }

  /**
   * Variable `id` of run `key`, loaded once. Its bytes come with a range request; a server that
   * answers with the whole blob instead has it kept for the other variables of the run.
   */
  async loadVariable(key, baseline, id) {
    const run = await this.loadRun(key, baseline);
    const meta = run?.index.metas.get(id);
    if (!meta) return null;
    // The viewer directory stores a baseline variable that is identical to the build's only once.
    if (baseline && meta.same_as_build) {
      const pv = await this.loadVariable(key, false, id);
      return pv && { ...pv, meta: { ...pv.meta, ...meta, coords: pv.meta.coords, products: pv.meta.products }, sameAsBuild: true };
    }
    if (!run.vars.has(id)) {
      const who = baseline ? "baseline " : "";
      const p = (async () => {
        if (run.whole) return decodeVariable(meta, await run.whole, 0);
        const [a, b] = meta.span;
        const { status, buf } = await this.fetchRange(run, a, b, `${who}${id}`);
        if (status === 206) return decodeVariable(meta, buf, a);
        run.whole = Promise.resolve(buf);
        return decodeVariable(meta, buf, 0);
      })();
      run.vars.set(id, p);
      p.catch(() => run.vars.delete(id));
    }
    return run.vars.get(id);
  }

  /**
   * The maps of all levels of variable `v` of run `key` at stored time `si`, fetched with one
   * range request and kept while they fit in MAP_BUDGET; `quiet` hides the transfer.
   */
  loadMaps(key, baseline, v, si, quiet = false) {
    // A baseline variable identical to the build's has the build's maps.
    baseline = baseline && !v.sameAsBuild;
    const k = `${baseline ? `b:${this.baseKey}` : "p"}:${key}:${v.id}:${si}`;
    const hit = this.maps.get(k);
    if (hit) {
      this.maps.delete(k);
      this.maps.set(k, hit);
      return hit.promise;
    }
    const maps = v.products.maps;
    const { offset, length } = mapBlock(maps, si);
    const promise = (async () => {
      if (maps.data) return blockOf(maps, si);
      const run = await this.loadRun(key, baseline);
      if (run.whole) return new Float32Array(await run.whole, offset, length);
      const label = `${baseline ? "baseline " : ""}maps of ${v.id}`;
      const { status, buf } = await this.fetchRange(run, offset, offset + 4 * length, label, quiet);
      if (status === 206) return new Float32Array(buf);
      run.whole = Promise.resolve(buf);
      return new Float32Array(buf, offset, length);
    })();
    const entry = { promise, bytes: 4 * length };
    this.maps.set(k, entry);
    this.mapBytes += entry.bytes;
    promise.catch(() => {
      if (this.maps.get(k) === entry) {
        this.maps.delete(k);
        this.mapBytes -= entry.bytes;
      }
    });
    while (this.mapBytes > MAP_BUDGET && this.maps.size > 1) {
      const [oldKey, old] = this.maps.entries().next().value;
      this.maps.delete(oldKey);
      this.mapBytes -= old.bytes;
    }
    return promise;
  }

  /** Fetch the maps of the times next to `si`, of both builds, without showing progress. */
  prefetchMaps(key, pv, bv, si) {
    const n = pv.products.maps.time_index.length;
    for (const s of [si + 1, si - 1]) {
      if (s < 0 || s >= n) continue;
      this.loadMaps(key, false, pv, s, true).catch(() => {});
      if (bv?.products.maps) this.loadMaps(key, true, bv, s, true).catch(() => {});
    }
  }
}
