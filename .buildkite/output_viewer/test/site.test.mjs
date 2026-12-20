// Tests of the data and figure modules of the page (site/js) under node:
// `node --test test/site.test.mjs`.
// The fixture, a viewer directory of synthetic simulations, comes from `test/runtests.jl`. The
// tests of a packed build read the directory at $VIEWER_OUTPUT, such as one that `bin/pack.jl`
// writes, and the fixture where it is not set; the other tests read the fixture.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

import { decodeRun, decodeVariable, runIndex, blockOf, planeOf, mapBlock, readBlock, asBuild, sameShape } from "../site/js/blob.js";
import { kindOf, columnView, columnLabels, PANELS } from "../site/js/kinds.js";
import { status, variableInfo, comparable, runVerdict, sizeClass, cellInfo } from "../site/js/compare.js";
import { catalog, baseName, periodLabel, variantLabel, search, defaultVariant, bestVariant, quantities, outputGrid } from "../site/js/catalog.js";
import { line, plane, diffstats, same } from "../site/js/kernels.js";
import { prettyUnits, relText, upTo, fmt, percent, whenText, heightAxis, levelText } from "../site/js/format.js";
import { meanPressure, pressureAt, withPressure } from "../site/js/pressure.js";
import { decodeCoastlines, gridCells, lonCircle, lonTicks, aroundCoast, aroundSpan, TURNS, toCube, cubeCells, cubeLines, CUBE_PANELS, PROJECTIONS } from "../site/js/geo.js";
import { logTicks, pressureTicks, figureOptions, valueAxis, SEQUENTIAL, DIVERGING } from "../site/js/style.js";
import * as F from "../site/js/figures.js";
import * as M from "../site/js/maps.js";
import { expiryOf, accessText, withToken } from "../site/js/access.js";
import { statsText, comparison, checksText, mapComparison, widestMapComparison } from "../site/js/sentences.js";
import { settings, DEFAULTS, setSetting, isDefault, resetSettings } from "../site/js/settings.js";
import { chooser } from "../site/js/dom.js";

const here = dirname(fileURLToPath(import.meta.url));
const fixture = join(here, "fixture");

function load(dir, key) {
  const doc = JSON.parse(readFileSync(join(dir, "data", `${key}.json`), "utf8"));
  const bytes = readFileSync(join(dir, "data", doc.blob));
  const buf = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  return { doc, buf };
}

const close = (a, b) => Math.abs(a - b) <= 1e-5 * Math.max(1, Math.abs(b));

/** A copy of decoded variable `v` with every value larger by `delta`, as a baseline that differs. */
function shifted(v, delta) {
  const products = {};
  for (const [k, p] of Object.entries(v.products)) products[k] = { ...p, data: p.data && Float32Array.from(p.data, (x) => x + delta) };
  return { ...v, products };
}

/** The maps of level `li` at stored time `si` of both builds, from fully decoded variables. */
function planes(pv, bv, li, si) {
  const p = pv.products.maps;
  const b = bv?.products.maps;
  return { pr: planeOf(blockOf(p, si), p, li), base: sameShape(b, p) ? planeOf(blockOf(b, si), b, li) : null };
}

/** The longitudes and latitudes of the maps of ClimaAtmos: 72 from -180 to 180, and 36 from -90 to 90. */
const modelGrid = () => [Array.from({ length: 72 }, (_, i) => -180 + (360 / 71) * i), Array.from({ length: 36 }, (_, j) => -90 + (180 / 35) * j)];

/** The fixture, decoded once: its manifest, each run by key, and the values that test/runtests.jl expects. */
async function loadFixture() {
  if (!existsSync(join(fixture, "manifest.json"))) throw new Error("test/fixture is missing; run `julia --project=test test/runtests.jl` first");
  const manifest = JSON.parse(readFileSync(join(fixture, "manifest.json"), "utf8"));
  const runs = new Map();
  for (const r of manifest.runs) {
    const { doc, buf } = load(fixture, r.key);
    runs.set(r.key, await decodeRun(doc, buf));
  }
  const ex = JSON.parse(readFileSync(join(fixture, "expected.json"), "utf8"));
  return { manifest, runs, ex, v: (key, id) => runs.get(key).vars.get(id) };
}
const fx = await loadFixture();

test("the page reads the values that Julia wrote, at the same indices", async () => {
  const ex = fx.ex;
  const run = fx.runs.get("synthetic");
  const ta = run.vars.get("ta_1h_average");
  assert.equal(kindOf(ta), "map3d");
  assert.equal(kindOf(run.vars.get("hus_1h_inst")), "profile");

  const m = ex.map;
  const rows = plane(ta.products.maps.data, ta.products.maps.shape, [m.li, m.si]);
  assert.ok(close(rows[m.j][m.i], m.value), `map ${rows[m.j][m.i]} != ${m.value}`);

  const s = ex.series;
  assert.ok(close(line(ta.products.series.data, ta.products.series.shape, 1, [s.k, 0])[s.t], s.value));

  const z = ex.zonal;
  const zr = plane(ta.products.zonal.data, ta.products.zonal.shape, [z.s]);
  assert.ok(close(zr[z.k][z.j], z.value));

  const c = ex.column;
  const hus = run.vars.get("hus_1h_inst");
  assert.ok(close(line(hus.products.series.data, hus.products.series.shape, 0, [0, c.t])[c.k], c.value));

  assert.deepEqual(Array.from(ta.coords.lat.values, (x) => Math.round(x * 1e3) / 1e3), ex.lat.map((x) => Math.round(x * 1e3) / 1e3));
  assert.deepEqual(Array.from(ta.coords.time.values), ex.time);

  // Output at columns, a compressed section, and compressed maps without levels.
  const cs = ex.columns;
  const aren = run.vars.get(cs.var);
  assert.equal(kindOf(aren), "columns");
  assert.ok(close(plane(aren.products.columns.data, aren.products.columns.shape, [cs.s])[cs.k][cs.c], cs.value));
  const sec = ex.section;
  const thetaa = fx.v(sec.run, sec.var);
  assert.equal(kindOf(thetaa), "section");
  assert.ok(close(plane(thetaa.products.section.data, thetaa.products.section.shape, [sec.s])[sec.k][sec.i], sec.value));
  const sf = ex.surface;
  const ts = fx.v(sf.run, sf.var);
  assert.equal(kindOf(ts), "map");
  assert.ok(close(plane(ts.products.maps.data, ts.products.maps.shape, [sf.si])[sf.j][sf.i], sf.value));
});

test("a variable decoded from its byte span equals one decoded from the whole blob", async () => {
  const manifest = JSON.parse(readFileSync(join(fixture, "manifest.json"), "utf8"));
  const compressed = { arrays: 0, chunks: 0 };
  for (const r of manifest.runs) {
    const { doc, buf } = load(fixture, r.key);
    for (const meta of runIndex(doc).metas.values()) {
      const [a, b] = meta.span;
      const whole = await decodeVariable(meta, buf, 0);
      const part = await decodeVariable(meta, buf.slice(a, b), a);
      for (const k of Object.keys(whole.products)) {
        if (whole.products[k].ref.codec) compressed[k === "maps" ? "chunks" : "arrays"]++;
        if (k === "maps") continue;
        assert.ok(same(whole.products[k].data, part.products[k].data), `${meta.id} ${k}`);
      }
      // The maps lie past the span; the page fetches them one time at a time.
      const maps = part.products.maps;
      if (maps) {
        assert.equal(maps.data, null, `${meta.id}: maps are not in the span`);
        for (let si = 0; si < maps.time_index.length; si++) {
          const block = mapBlock(maps, si);
          const fetched = await readBlock(buf.slice(block.offset, block.offset + block.bytes), block, block.offset);
          assert.ok(same(fetched, blockOf(whole.products.maps, si)), `${meta.id} maps at ${si}`);
        }
      }
      for (const k of Object.keys(whole.coords)) assert.ok(same(whole.coords[k].values, part.coords[k].values), `${meta.id} ${k}`);
    }
  }
  // The fixture holds compressed arrays and compressed maps, which the page inflates.
  assert.ok(compressed.arrays > 0 && compressed.chunks > 0, JSON.stringify(compressed));
});

test("figures of the fixture put the plotted value where the axes say", async () => {
  const ta = fx.v("synthetic", "ta_1h_average");
  const ex = fx.ex.map;
  const fig = M.mapFigure(ta, ta, "pr", ex.li, ex.si, planes(ta, ta, ex.li, ex.si), null, "flat", null, {});
  const tr = fig.data[0];
  assert.equal(tr.z.length, tr.y.length);
  assert.equal(tr.z[0].length, tr.x.length);
  assert.ok(close(tr.z[ex.j][ex.i], ex.value));
  const base = shifted(ta, 0.5);
  const d = M.mapFigure(ta, base, "diff", 0, 0, planes(ta, base, 0, 0), null, "flat", null, {}).data[0];
  const none = M.mapFigure(ta, ta, "diff", 0, 0, planes(ta, ta, 0, 0), null, "flat", null, {});
  // A difference of zero is drawn, in the middle of its colormap, so that a point can be selected on it.
  assert.equal(none.empty, undefined);
  assert.ok(none.data[0].z.flat().every((x) => x === null || x === 0));
  assert.deepEqual([none.data[0].zmin, none.data[0].zmax, none.data[0].colorbar.tickvals], [-1, 1, [0]]);
  assert.equal(M.mapFigure(ta, ta, "pr", 0, 0, planes(ta, ta, 0, 0), null, "north pole", null, {}).layout.geo.projection.rotation.lat, 90);
  const g = M.mapFigure(ta, ta, "pr", ex.li, ex.si, planes(ta, ta, ex.li, ex.si), null, "robinson", null, {});
  const ch = g.data[0];
  assert.equal(ch.type, "choropleth");
  assert.equal(ch.locations.length, ta.coords.lon.values.length * ta.coords.lat.values.length);
  assert.ok(close(ch.z[ex.i + ta.coords.lon.values.length * ex.j], ex.value));
  assert.equal(g.layout.geo.projection.type, "robinson");
  assert.ok(d.z.flat().every((x) => x === null || close(x, -0.5)), "the difference of the two builds");
  const th = F.timeHeightFigure(fx.v("synthetic", "hus_1h_inst"), null, "pr", {}).data[0];
  assert.equal(th.transpose, undefined);
  assert.equal(th.z.length, th.y.length, "rows over height");
  assert.equal(th.z[0].length, th.x.length, "columns over time");
});

const real = process.env.VIEWER_OUTPUT || fixture;
const noBuild = !existsSync(join(real, "manifest.json")) && "no packed build";

/** The packed build at `real`: its manifest, the directory of its first baseline, and the runs of that baseline by key. */
function readReal() {
  const manifest = JSON.parse(readFileSync(join(real, "manifest.json"), "utf8"));
  const baseDir = manifest.baselines[0] ? join(real, manifest.baselines[0].path) : null;
  const baseManifest = baseDir ? JSON.parse(readFileSync(join(baseDir, "manifest.json"), "utf8")) : null;
  return { manifest, baseDir, baseRuns: new Map((baseManifest?.runs || []).map((r) => [r.key, r])) };
}

/** Every figure that the view of `pv` draws, with baseline variable `bv` and figure options `o`, in each mode. */
function figuresOf(pv, bv, o) {
  const kind = kindOf(pv);
  const figs = [];
  if (kind === "series" || kind === "section") figs.push(F.seriesFigure(pv, bv, {}, o));
  if (kind === "map" || kind === "map3d") {
    const p = pv.products.maps;
    const li = kind === "map3d" ? p.z_index.length - 1 : 0;
    figs.push(F.seriesFigure(pv, bv, { zIndex: p.z_index[li] ?? null }, o));
  }
  if (kind === "columns") {
    const n = pv.products.columns.shape[0];
    assert.equal(columnLabels(pv).length, n);
    for (const c of [0, n - 1]) {
      const cv = columnView(pv, c);
      const cb = sameShape(bv?.products.columns, pv.products.columns) ? columnView(bv, c) : null;
      if (cv.products.series.dims.length === 1) figs.push(F.seriesFigure(cv, cb, {}, o));
      else for (const mode of ["pr", "base", "diff"]) figs.push(F.timeHeightFigure(cv, cb, mode, o), F.profileFigure(cv, cb, 0, mode, o));
    }
  }
  for (const mode of ["pr", "base", "diff"]) {
    if (kind === "profile") figs.push(F.timeHeightFigure(pv, bv, mode, o), F.profileFigure(pv, bv, 0, mode, o));
    if (kind === "section") figs.push(F.sectionFigure(pv, bv, mode, 0, o));
    if (kind === "map" || kind === "map3d") {
      const p = pv.products.maps;
      const ns = p.time_index.length;
      const li = kind === "map3d" ? p.z_index.length - 1 : 0;
      const pl = planes(pv, bv, li, ns - 1);
      figs.push(M.mapFigure(pv, bv, mode, li, ns - 1, pl, null, "flat", null, o));
      if (mode === "pr" && p.dims[0] === "lon") figs.push(M.mapFigure(pv, bv, mode, li, ns - 1, pl, null, "mollweide", null, o), M.mapFigure(pv, bv, mode, li, ns - 1, pl, null, "cubed sphere", null, o));
      if (kind === "map3d") figs.push(F.zonalFigure(pv, bv, mode, pv.products.zonal.time_index.length - 1, o));
    }
  }
  return figs;
}

/** Check the layout and the traces of figure `f`, of the variable that `where` names. */
function checkFigure(f, where) {
  // A figure with a color bar keeps a fixed right margin, so that its width does not change
  // with the labels of the color bar.
  if (f.data.some((tr) => tr.type === "heatmap" || tr.type === "choropleth")) assert.ok(f.layout.margin.r >= 116, `${where}: margin`);
  // Lines share one hover box along their common axis, so that Plotly never turns their labels.
  if (f.data.some((tr) => tr.type === "scatter" && tr.hoverinfo !== "skip" && tr.mode !== "markers+text")) assert.match(f.layout.hovermode, /unified$/, `${where}: hover`);
  for (const tr of f.data) {
    if (tr.type !== "heatmap") continue;
    // A panel of the cubed sphere is placed by x0, dx, y0 and dy, and is square.
    const square = { length: tr.z.length };
    const [rowsAlong, colsAlong] = tr.x === undefined ? [square, square] : tr.transpose ? [tr.x, tr.y] : [tr.y, tr.x];
    // The rows are given by their centers, or by their edges on a logarithmic height axis.
    assert.ok([tr.z.length, tr.z.length + 1].includes(rowsAlong.length), `${where}: rows`);
    assert.equal(tr.z[0].length, colsAlong.length, `${where}: columns`);
    assert.ok(Number.isFinite(tr.zmin) && Number.isFinite(tr.zmax), `${where}: color range`);
    // The values behind the hover text must line up with the colors, or Plotly shows the
    // template instead of a value.
    if (tr.customdata) {
      assert.ok(!tr.transpose, `${where}: Plotly turns z but not customdata`);
      assert.ok([tr.customdata.length, tr.customdata.length + 1].includes(rowsAlong.length), `${where}: hover rows along y`);
      assert.equal(tr.customdata.length, tr.z.length, `${where}: hover rows`);
      assert.equal(tr.customdata[0].length, tr.z[0].length, `${where}: hover columns`);
    }
  }
}

test("every variable of a packed build gives its figures in every mode, on linear and logarithmic scales", { skip: noBuild }, async () => {
  const { manifest, baseDir, baseRuns } = readReal();
  const decode = ({ doc, buf }) => decodeRun(doc, buf);
  const kinds = new Set();
  for (const r of manifest.runs) {
    const pr = await decode(load(real, r.key));
    const base = baseRuns.has(r.key) ? await decode(load(baseDir, r.key)) : null;
    for (const pv of pr.vars.values()) {
      // As the page does, a baseline variable identical to the build's is the build's variable.
      const meta = base?.metas.get(pv.id);
      const bv = meta?.same_as_build ? asBuild(pv, meta) : base?.vars.get(pv.id) || null;
      for (const scale of ["linear", "log"]) {
        const figs = figuresOf(pv, bv, { scale: { values: scale, vertical: scale } });
        const drawn = figs.filter((f) => !f.empty && !f.hide);
        // A variable without a finite value draws no figure, and each figure says why.
        const why = pv.meta.stats.count === 0 && figs.every((f) => f.empty);
        assert.ok(drawn.length > 0 || why, `${r.key} ${pv.id}: no figure`);
        for (const f of drawn) checkFigure(f, `${r.key} ${pv.id}`);
      }
      kinds.add(kindOf(pv));
      // A checksum match must mean identical products, where the baseline keeps its own arrays.
      if (bv && !bv.sameAsBuild && status(r, pv.id, baseRuns.get(r.key)) === "same") {
        for (const k of Object.keys(pv.products)) assert.ok(same(pv.products[k].data, bv.products[k].data), `${r.key} ${pv.id} ${k}`);
      }
      const first = Object.keys(pv.products)[0];
      if (bv && comparable(pv, bv, first).ok) {
        const s = diffstats(pv.products[first].data, bv.products[first].data);
        assert.ok(s && (s.count === 0 || Number.isFinite(s.maxabs)), `${r.key} ${pv.id}: difference`);
      }
    }
  }
  if (real === fixture) assert.deepEqual([...kinds].sort(), ["columns", "map", "map3d", "profile", "section", "series"]);
});

test("the overview tables of a packed build open each cell's variable, and list the simulations that changed", { skip: noBuild }, () => {
  const { manifest, baseRuns } = readReal();
  // Every cell opens a variable of its own simulation and quantity, and the table of changes holds
  // exactly the simulations with a variable that differs or is new.
  const key0 = manifest.baselines?.[0]?.key ?? "main";
  const infoOf = (run, id) => variableInfo(run, id, key0, baseRuns.get(run.key));
  const readable = manifest.runs.filter((r) => r.variables.length);
  const all = outputGrid(readable, infoOf, true);
  assert.equal(all.rows.length, readable.length);
  const quantity = quantities(readable.flatMap((r) => r.variables.map((v) => v.short_name)));
  for (const row of all.rows) {
    const run = manifest.runs.find((r) => r.key === row.key);
    assert.equal(row.n, run.variables.length);
    for (const [k, c] of row.cells) {
      const v = run.variables.find((x) => x.id === c.id);
      assert.ok(v, `${row.key}: ${c.id}`);
      assert.equal(quantity.get(v.short_name), k);
    }
  }
  const changes = outputGrid(readable, infoOf);
  const changed = readable.filter((r) => r.variables.some((v) => ["differs", "new"].includes(infoOf(r, v.id).status)));
  assert.deepEqual(changes.rows.map((r) => r.key), changed.map((r) => r.key).sort());
  for (const g of changes.groups) for (const col of g.cols) assert.ok(changes.rows.some((r) => ["differs", "new"].includes(r.cells.get(col.key)?.status)), col.key);
});

test("the overview folds output names into quantities and sorts them by topic", () => {
  const q = quantities(["ta", "taup", "taen", "aren", "arup", "tn_rhoe_ark", "tn_rhoe_turb", "tn_rho_hdiff", "xen", "huss", "q_gas_A", "q_gas_Aup"]);
  assert.equal(q.get("taup"), "ta");
  assert.equal(q.get("taen"), "ta");
  assert.equal(q.get("aren"), "ar");
  assert.equal(q.get("arup"), "ar");
  assert.equal(q.get("tn_rhoe_ark"), "tn_rhoe_*");
  assert.equal(q.get("tn_rhoe_turb"), "tn_rhoe_*");
  assert.equal(q.get("tn_rho_hdiff"), "tn_rho_*");
  assert.equal(q.get("q_gas_Aup"), "q_gas_A");
  // A name that ends like a part is a quantity of its own unless its stem or its other part is there.
  assert.equal(q.get("xen"), "xen");
  assert.equal(q.get("huss"), "huss");
  const run = (key, names) => ({ key, variables: names.map((n) => ({ id: `${n}_1h_average`, short_name: n })) });
  const runs = [run("b", ["ta", "taup", "taen", "rsut", "tn_rhoe_ark", "tn_rhoe_turb"]), run("a", ["ta", "hus", "husup", "husen", "arup"])];
  const rel = { "b/taup_1h_average": 0.2, "b/ta_1h_average": null, "b/taen_1h_average": 0, "b/tn_rhoe_turb_1h_average": null, "a/husup_1h_average": "new" };
  const infoOf = (r, id) => {
    const x = rel[`${r.key}/${id}`];
    return x === undefined ? { status: "same", rel: 0 } : x === "new" ? { status: "new", rel: null } : { status: "differs", rel: x };
  };
  const g = outputGrid(runs, infoOf);
  assert.deepEqual(g.rows.map((r) => r.key), ["a", "b"]);
  assert.deepEqual(g.groups.map((x) => [x.topic, x.cols.map((c) => c.key)]), [["Temperature and energy", ["ta"]], ["Moisture", ["hus"]], ["Tendencies", ["tn_rhoe_*"]]]);
  const b = g.rows[1];
  assert.deepEqual([b.n, b.nd, b.nnew, b.rel, b.top.id], [6, 4, 0, 0.2, "taup_1h_average"]);
  // A cell opens its variable with the largest difference in the plotted values; one of unknown
  // size, or outside the plotted values, comes after.
  const ta = b.cells.get("ta");
  assert.deepEqual([ta.id, ta.n, ta.nd, ta.diffs.map((d) => d.id)], ["taup_1h_average", 3, 3, ["taup_1h_average", "ta_1h_average", "taen_1h_average"]]);
  assert.equal(b.cells.get("tn_rhoe_*").id, "tn_rhoe_turb_1h_average");
  // A quantity with one new variable beside unchanged ones counts that one.
  const hus = g.rows[0].cells.get("hus");
  assert.deepEqual([hus.status, hus.n, hus.nnew, g.rows[0].nnew, g.rows[0].top], ["new", 3, 1, 1, null]);
  // A lone updraft part takes the topic of its quantity.
  const lone = outputGrid([run("c", ["arup"])], () => ({ status: "none", rel: null }), true);
  assert.equal(lone.groups[0].topic, "Turbulence and convection");
  // A simulation that the selected baseline does not have is new in every variable, and one
  // without a baseline selected is not compared.
  const r = { key: "s", variables: [{ id: "ta_1h_average", short_name: "ta", crc32c: "1" }] };
  assert.equal(cellInfo(r, "ta_1h_average", "main", undefined, true).status, "new");
  assert.equal(cellInfo(r, "ta_1h_average", "main", undefined, false).status, "none");
  assert.equal(cellInfo(r, "ta_1h_average", "main", { key: "s", variables: [{ id: "ta_1h_average", crc32c: "1" }] }, true).status, "same");
});

test("the overview classes and words the size of a difference", () => {
  assert.deepEqual(
    [5e-7, 1e-6, 9.99e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 1].map(sizeClass),
    ["d0", "d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"],
  );
  // A difference of unknown size, or one outside the plotted values, has a class of its own.
  assert.deepEqual([sizeClass(null), sizeClass(undefined), sizeClass(0)], ["dx", "dx", "dx"]);
  assert.deepEqual(
    [1, 0.543, 0.2034, 0.001058, 9.96e-6, 9.96e-7, 3.1e-7, 0, null].map(percent),
    ["100 %", "54 %", "20 %", "0.11 %", "0.001 %", "1×10⁻⁴ %", "3.1×10⁻⁵ %", "0 %", "–"],
  );
});

test("the catalog groups output names into quantities, parts, processes and variants", async () => {
  assert.equal(baseName("Air Temperature, average within 1 Hour"), "Air Temperature");
  assert.equal(baseName("Air Temperature, Instantaneous"), "Air Temperature");
  assert.equal(baseName("Surface Temperature, max within 1 Day"), "Surface Temperature");
  assert.equal(periodLabel("10m"), "10 minutes");
  assert.equal(periodLabel("1h"), "1 hour");
  assert.equal(periodLabel("1m_40s"), "1 minute 40 seconds");
  assert.equal(periodLabel("2d1s"), "2 days 1 second");
  assert.equal(periodLabel("10it"), "10 steps");
  assert.equal(periodLabel("1x"), "1x");
  assert.equal(variantLabel({ reduction: "average", period: "1d", coordinates: "pressure" }), "Average, 1 day, on pressure levels");
  assert.equal(variantLabel({ reduction: "inst", period: "" }), "Instantaneous");
  const meta = (id, short_name, long_name, reduction, period, size = [10, 5]) => ({ id, short_name, long_name, reduction, period, size, dims: ["z", "time"], products: { series: { dims: ["z", "time"] } } });
  const metas = [
    meta("ta_1h_average", "ta", "Air Temperature, average within 1 Hour", "average", "1h"),
    meta("ta_10m_inst", "ta", "Air Temperature, Instantaneous", "inst", "10m", [10, 50]),
    meta("taup_1h_average", "taup", "Updraft Air Temperature, average within 1 Hour", "average", "1h"),
    meta("taen_1h_average", "taen", "Environment Air Temperature, average within 1 Hour", "average", "1h"),
    meta("clwen_1h_average", "clwen", "Envrionment Mass Fraction of Cloud Liquid Water, average within 1 Hour", "average", "1h"),
    meta("clw_1h_average", "clw", "Mass Fraction of Cloud Liquid Water, average within 1 Hour", "average", "1h"),
    meta("tn_rho_micro_1h_average", "tn_rho_micro", "air mass tendency from process micro", "average", "1h"),
    meta("tn_rho_turb_1h_average", "tn_rho_turb", "air mass tendency from process turb", "average", "1h"),
  ];
  const { families, byId } = catalog(metas, (id) => (id === "taup_1h_average" ? "differs" : "same"));
  const names = families.map((f) => f.name);
  assert.deepEqual(names, ["Air Temperature", "Mass Fraction of Cloud Liquid Water", "Air mass tendency"]);
  const ta = families[0];
  assert.deepEqual(ta.members.map((m) => m.label), ["Grid mean", "Updraft", "Environment"]);
  assert.equal(ta.topic, "Temperature and energy");
  assert.equal(ta.status, "differs");
  assert.equal(defaultVariant(ta).id, "ta_1h_average");
  assert.equal(variantLabel(ta.members[0].variants[1]), "Instantaneous, 10 minutes");
  assert.deepEqual(families[1].members.map((m) => m.label), ["Grid mean", "Environment"]);
  assert.equal(families[2].topic, "Tendencies");
  assert.deepEqual(families[2].members.map((m) => m.label), ["micro", "turb"]);
  assert.equal(byId.get("taen_1h_average").member.part, "Environment");
  assert.equal(search(families, "ta")[0].name, "Air Temperature");
  assert.equal(search(families, "liquid")[0].name, "Mass Fraction of Cloud Liquid Water");
  assert.equal(search(families, "mass turb")[0].name, "Air mass tendency");
  assert.equal(search(families, "zzzz").length, 0);
});

test("every variable of a packed build lands in exactly one family", { skip: noBuild }, async () => {
  const manifest = JSON.parse(readFileSync(join(real, "manifest.json"), "utf8"));
  for (const r of manifest.runs) {
    const doc = JSON.parse(readFileSync(join(real, "data", `${r.key}.json`), "utf8"));
    const { families, byId } = catalog(doc.variables);
    assert.equal(byId.size, doc.variables.length, r.key);
    assert.equal(families.reduce((n, f) => n + f.members.reduce((m, x) => m + x.variants.length, 0), 0), doc.variables.length, r.key);
    for (const f of families) assert.ok(f.name && !/,\s*(average|instantaneous)/i.test(f.name), `${r.key}: ${f.name}`);
  }
});

test("grid cells are clockwise rings that cover the globe once", () => {
  const [lon, lat] = modelGrid();
  const { geojson, ids } = gridCells(lon, lat);
  assert.equal(ids.length, 72 * 36);
  let area = 0;
  for (const f of geojson.features) {
    const r = f.geometry.coordinates[0];
    let s = 0;
    for (let k = 0; k < r.length - 1; k++) s += r[k][0] * r[k + 1][1] - r[k + 1][0] * r[k][1];
    assert.ok(s < 0, "clockwise in longitude and latitude");
    area += -s / 2;
  }
  assert.ok(Math.abs(area - 360 * 180) < 1e-6, `cells cover ${area} square degrees`);
});

test("the maps of one time are one block of the blob, stored as they are or in a compressed chunk", () => {
  const maps = { shape: [72, 36, 10, 4], ref: { offset: 4096 } };
  const length = 72 * 36 * 10;
  assert.deepEqual(mapBlock(maps, 2), { offset: 4096 + 4 * length * 2, bytes: 4 * length, length, codec: null });
  const chunked = { shape: [72, 36, 10, 3], ref: { offset: 4096, codec: "shuffle-deflate", chunks: [[4096, 100], [4196, 120], [4316, 90]] } };
  assert.deepEqual(mapBlock(chunked, 1), { offset: 4196, bytes: 120, length, codec: "shuffle-deflate" });
});

test("variable info reads the packed comparison, and words the size of a difference", () => {
  const run = { key: "r", variables: [
    { id: "a", crc32c: "1", nonfinite: 0, violations: 0, diff: { main: { identical: true, comparable: true, rel: 0 } } },
    { id: "b", crc32c: "2", nonfinite: 3, violations: 0, diff: { main: { identical: false, comparable: true, rel: 0.02, nonfinite_base: 0, violations_base: 0 } } },
    { id: "c", crc32c: "3", nonfinite: 0, violations: 5, diff: { main: { identical: false, comparable: false, rel: null, nonfinite_base: 0, violations_base: 5 } } },
  ] };
  const base = { key: "r", variables: [{ id: "a", crc32c: "1" }, { id: "b", crc32c: "9" }, { id: "c", crc32c: "8" }] };
  assert.deepEqual(variableInfo(run, "a", "main", base), { status: "same", rel: 0, problem: null });
  assert.deepEqual(variableInfo(run, "b", "main", base), { status: "differs", rel: 0.02, problem: "new" });
  assert.deepEqual(variableInfo(run, "c", "main", base), { status: "differs", rel: null, problem: "old" });
  assert.equal(variableInfo(run, "a", null, null).status, "none");
  assert.equal(relText(0.024), "2.4 % of the range");
  assert.equal(relText(3e-7), "3×10⁻⁵ % of the range");
  assert.equal(upTo(0.024), "up to 2.4 % of the range");
  assert.equal(upTo(0), "not in the plotted values");
});

test("the figure of a point draws both builds, along time or along height", () => {
  const fig = F.probeFigure({ series: [{ name: "this build", x: [0, 1, 2], y: [1, 2, 3] }, { name: "baseline", x: [0, 1, 2], y: [1, 2, 4] }], axis: "time (days)", quantity: "ta (K)", caption: "Time series at 10.0° N, 20.0° E" }, {});
  assert.equal(fig.data.length, 2);
  assert.equal(fig.caption, "Time series at 10.0° N, 20.0° E");
  const prof = F.probeFigure({ series: [{ name: "this build", x: [100, 200], y: [280, 270] }], quantity: "ta (K)", units: "K", caption: "Profile", z: { values: [100, 200], unit: "m", label: "height", reversed: false } }, {});
  assert.deepEqual(prof.data[0].x, [280, 270]);
  assert.deepEqual(prof.data[0].y, [100, 200]);
  assert.deepEqual([fig.layout.hovermode, prof.layout.hovermode], ["x unified", "y unified"]);
  assert.equal(prof.data[0].hovertemplate, "%{x:.6~g} K");
});

test("units show their exponents as superscripts", async () => {
  assert.equal(prettyUnits("kg kg^-1"), "kg kg⁻¹");
  assert.equal(prettyUnits("m^2 s^-2"), "m² s⁻²");
  assert.equal(prettyUnits("W m^-2"), "W m⁻²");
  assert.equal(prettyUnits("kg m^-2 s^-1"), "kg m⁻² s⁻¹");
  assert.equal(prettyUnits("m s-1"), "m s⁻¹");
  assert.equal(prettyUnits("K"), "K");
  assert.equal(prettyUnits("%"), "%");
  assert.equal(prettyUnits(""), "");
  assert.equal(prettyUnits("seconds since 2010-01-01"), "seconds since 2010-01-01");
});

test("every kind of variable has the panels the view draws into", async () => {
  // The panels that the drawing code of the page uses for each kind (variable.js, drawPanels).
  const used = { series: ["a"], profile: ["a", "b"], section: ["a", "b"], columns: ["a", "b"], map: ["a", "c", "e"], map3d: ["a", "b", "c", "d", "e"] };
  for (const [kind, ids] of Object.entries(used)) {
    for (const x of ids) assert.ok(PANELS[kind].includes(x), `${kind} has no panel ${x}`);
  }
  assert.ok(PANELS.map.indexOf("hint") === PANELS.map.indexOf("e") + 1 && PANELS.map3d.indexOf("hint") === PANELS.map3d.indexOf("d") + 1, "the hint follows the first probe panel");
});

/** Two coastlines in TopoJSON, the second the reverse of the end of the first. */
const TOPO = {
  type: "Topology",
  transform: { scale: [1, 1], translate: [-180, -90] },
  arcs: [[[0, 0], [10, 0], [0, 10]], [[10, 10], [5, 5]]],
  objects: { coastlines: { type: "GeometryCollection", geometries: [{ type: "LineString", arcs: [0, 1] }, { type: "LineString", arcs: [~1] }] } },
};

test("coastlines decode from TopoJSON arcs", () => {
  const c = decodeCoastlines(TOPO);
  assert.deepEqual(c.lon, [-180, -170, -170, -165, null, -165, -170, null]);
  assert.deepEqual(c.lat, [-90, -90, -80, -75, null, -75, -80, null]);
});

test("logarithmic scales transform maps and lines", () => {
  const c = decodeCoastlines(TOPO);
  const ta = fx.v("synthetic", "ta_1h_average");
  const ex = fx.ex.map;
  const pl = planes(ta, ta, ex.li, ex.si);
  const scale = { values: "log", vertical: "log" };
  const map = (o, projection = "flat", mode = "pr") => M.mapFigure(ta, ta, mode, ex.li, ex.si, pl, null, projection, null, { scale, ...o });
  const lines = (fig) => fig.data.filter((tr) => tr.type === "scatter" && tr.mode === "lines").length;
  const fig = map({ map: { grid: true, coastlines: true, coast: c } });
  const h = fig.data[0];
  assert.ok(close(h.z[ex.j][ex.i], Math.log10(ex.value)), "colors are the logarithm");
  // A map that covers every longitude shows in its hover the longitude, the latitude and the value.
  assert.ok(close(h.customdata[ex.j][ex.i][2], ex.value), "the hover shows the value");
  assert.match(h.hovertemplate, /customdata\[2\]/);
  assert.equal(lines(fig), 3, "the grid, and the coastlines on their halo, over the map");
  assert.equal(fig.layout.xaxis.showgrid, false);
  const off = map({ map: { grid: false, coastlines: true, coast: c } });
  assert.equal(lines(off), 2, "only the coastlines, on their halo, without the grid");
  assert.equal(off.layout.xaxis.showgrid, false);
  assert.equal(off.layout.yaxis.showgrid, false);
  assert.equal(lines(map({ map: { grid: false, coastlines: false, coast: c } })), 0, "no coastlines when they are switched off");
  assert.equal(lines(map({})), 0, "neither by default");
  const base = shifted(ta, 0.5);
  const g = M.mapFigure(ta, base, "diff", ex.li, ex.si, planes(ta, base, ex.li, ex.si), null, "robinson", null, { scale, map: { grid: true, coastlines: true, coast: c } });
  assert.ok(g.data.some((tr) => tr.type === "scattergeo" && tr.mode === "lines"), "coastlines and grid over a projected map");
  const s = F.seriesFigure(ta, ta, { zIndex: 0 }, { scale });
  assert.equal(s.layout.yaxis.type, "log");
  const pr = F.profileFigure(fx.v("synthetic", "hus_1h_inst"), null, 0, "pr", { scale });
  assert.equal(pr.layout.xaxis.type, "log");
  assert.equal(pr.layout.yaxis.type, "log");
  assert.equal(pr.layout.yaxis.tickmode, "array");
  assert.ok(pr.layout.yaxis.ticktext.every((t) => /^[0-9.]+$|10/.test(t)), "plain or power-of-ten labels");
});

test("a logarithmic color bar has ticks inside its range, however narrow", () => {
  for (const [lo, hi] of [[Math.log10(270), Math.log10(300)], [-5.3, -3.1], [-12, -1], [0, 0.01], [2, 2.0001]]) {
    const ticks = logTicks(lo, hi);
    assert.ok(ticks.length >= 1, `no tick for [${lo}, ${hi}]`);
    for (const [pos] of ticks) assert.ok(pos >= lo - 1e-9 && pos <= hi + 1e-9, `tick ${pos} outside [${lo}, ${hi}]`);
  }
  assert.deepEqual(logTicks(Math.log10(270), Math.log10(300)).map((t) => t[1]), ["270", "275", "280", "285", "290", "295", "300"]);
  assert.deepEqual(logTicks(Math.log10(0.025), Math.log10(30)).map((t) => t[1]), ["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20"]);
  assert.deepEqual(logTicks(-9, -1).map((t) => t[1]), ["10⁻⁹", "10⁻⁷", "10⁻⁵", "10⁻³", "10⁻¹"]);
});

test("colormaps, reversal and bounds set by hand reach the figures, on linear and log scales", async () => {
  const run = fx.runs.get("synthetic");
  const ta = run.vars.get("ta_1h_average");
  const pl = planes(ta, ta, 1, 2);
  const colormap = { field: "magma", reverse: true, fieldBounds: [260, null] };
  const fig = M.mapFigure(ta, ta, "pr", 1, 2, pl, null, "flat", null, { colormap });
  assert.deepEqual(fig.data[0].colorscale, SEQUENTIAL.magma);
  assert.equal(fig.data[0].reversescale, true);
  assert.equal(fig.data[0].zmin, 260);
  assert.equal(fig.data[0].zmax, fig.auto[1], "the open end stays automatic");
  const log = M.mapFigure(ta, ta, "pr", 1, 2, pl, null, "flat", null, { colormap, scale: { values: "log" } });
  assert.ok(close(log.data[0].zmin, Math.log10(260)), "a bound converts like the data");
  const hus = run.vars.get("hus_1h_inst");
  const d = F.timeHeightFigure(hus, shifted(hus, 0.01), "diff", { colormap: { diff: "balance", diffBounds: [-1, 1] } });
  assert.deepEqual(d.data[0].colorscale, DIVERGING.balance);
  assert.deepEqual([d.data[0].zmin, d.data[0].zmax], [-1, 1]);
  const plain = M.mapFigure(ta, ta, "pr", 1, 2, pl, null, "flat", null, {});
  assert.deepEqual(plain.data[0].colorscale, SEQUENTIAL.viridis, "the options of one figure do not reach the next");
  assert.equal(plain.data[0].reversescale, false);
});

test("figure options fill in defaults, and the theme sets the colors", () => {
  const o = figureOptions({ scale: { values: "log" }, dark: true });
  assert.deepEqual(o.scale, { values: "log", vertical: "linear" });
  assert.equal(o.colormap.field, "viridis");
  assert.equal(o.map.coastlines, false);
  assert.equal(o.colors.bg, "#181818");
  assert.equal(figureOptions().colors.bg, "#ffffff");
  const fig = F.probeFigure({ series: [{ name: "this build", x: [0, 1], y: [1, 2] }], axis: "t", quantity: "q", caption: "c" }, { dark: true });
  assert.equal(fig.data[0].line.color, o.colors.pr);
  assert.equal(fig.layout.font.color, o.colors.ink);
});

test("a run verdict counts the variables that differ", () => {
  const run = { key: "r", variables: [
    { id: "a", crc32c: "1", diff: { main: { identical: true, rel: 0 } } },
    { id: "b", crc32c: "2", nonfinite: 1, diff: { main: { identical: false, rel: 0.5, nonfinite_base: 0 } } },
    { id: "c", crc32c: "3", diff: { main: { identical: false, rel: 0.01 } } },
  ] };
  const base = { key: "r", variables: [{ id: "a", crc32c: "1" }, { id: "b", crc32c: "9" }, { id: "c", crc32c: "8" }] };
  const v = runVerdict(run, base, "main", true);
  assert.equal(v.cls, "differs");
  assert.equal(v.text, "2 of 3 differ, up to 50 % of the range");
  assert.equal(v.problem, "new");
  assert.equal(runVerdict(run, null, "main", true).cls, "new");
  assert.equal(runVerdict(run, null, null, false).text, "3 variables");
  const same = { key: "r", variables: [run.variables[0]] };
  assert.equal(runVerdict(same, base, "main", true).text, "matches");
  // A simulation whose output the baseline has under other names, as after a change of its period.
  const renamed = { key: "r", variables: [{ id: "x_2m_inst", crc32c: "5" }, { id: "y_2m_inst", crc32c: "6" }] };
  assert.deepEqual([runVerdict(renamed, base, "main", true).cls, runVerdict(renamed, base, "main", true).text], ["new", "2 variables not in baseline"]);
  const mixed = { key: "r", variables: [...run.variables, { id: "d", crc32c: "4" }] };
  assert.equal(runVerdict(mixed, base, "main", true).text, "2 of 4 differ, up to 50 % of the range; 1 variable not in baseline");
});

test("a search picks the variant that its words name", () => {
  const meta = (id, short_name, reduction, period) => ({ id, short_name, long_name: "Air Temperature", reduction, period, size: [4], dims: ["time"], products: { series: { dims: ["time"] } } });
  const { families } = catalog([meta("ta_1h_average", "ta", "average", "1h"), meta("ta_10m_inst", "ta", "inst", "10m")]);
  assert.equal(bestVariant(families[0], "").id, "ta_1h_average");
  assert.equal(bestVariant(families[0], "ta inst").id, "ta_10m_inst");
});

test("the page reads the expiry of its token and words the time left", () => {
  const b64 = (o) => Buffer.from(JSON.stringify(o)).toString("base64url");
  const token = `${b64({ alg: "HS256" })}.${b64({ sub: "x", exp: 1797637002 })}.signature`;
  assert.equal(expiryOf(`?jwt=${token}`), 1797637002000);
  assert.equal(expiryOf("?other=1"), null);
  assert.equal(expiryOf("?jwt=not-a-token"), null);
  assert.deepEqual(accessText(7 * 60000), { text: "Access for about 7 min", level: "" });
  assert.deepEqual(accessText(90000), { text: "Access for about 2 min", level: "low" });
  assert.deepEqual(accessText(20000), { text: "Access for about 1 min", level: "low" });
  assert.deepEqual(accessText(0), { text: "Access to the data ran out", level: "expired" });
});

test("the page sends the token of its address with each request for its own files", () => {
  const search = "?jwt=a.b-c_d.e";
  assert.equal(withToken("manifest.json", search), "manifest.json?jwt=a.b-c_d.e");
  assert.equal(withToken("data/run.bin", search), "data/run.bin?jwt=a.b-c_d.e");
  assert.equal(withToken("data/run.bin?x=1", search), "data/run.bin?x=1&jwt=a.b-c_d.e");
  assert.equal(withToken("manifest.json", "?jwt=</script>"), "manifest.json?jwt=%3C%2Fscript%3E");
  assert.equal(withToken("manifest.json", ""), "manifest.json");
  for (const other of ["https://cdn.plot.ly/world_110m.json", "//cdn.plot.ly/world_110m.json", "data:,x", "/\\cdn.plot.ly/x", "\\\\cdn.plot.ly/x", " //cdn.plot.ly/x", "\t//cdn.plot.ly/x"]) {
    assert.equal(withToken(other, search), other, other);
  }
  const page = "https://web.buildkiteartifacts.com/o/p/b/j/viewer/index.html?jwt=a.b";
  assert.equal(withToken("data/run.bin", search, page), "data/run.bin?jwt=a.b-c_d.e");
  assert.equal(withToken("https://web.buildkiteartifacts.com/o/p/b/other/x", search, page), "https://web.buildkiteartifacts.com/o/p/b/other/x?jwt=a.b-c_d.e");

  // index.html gives the token to every module of site/js through its import map.
  const html = readFileSync(join(here, "..", "site", "index.html"), "utf8");
  const listed = JSON.parse(/const modules = (\[[^\]]*\]);/.exec(html)[1].replace(/'/g, '"'));
  const files = readdirSync(join(here, "..", "site", "js")).filter((f) => f.endsWith(".js")).map((f) => f.slice(0, -3));
  assert.deepEqual([...listed].sort(), files.sort());
});

test("ranges held over all times, or set by hand, keep the axes and colors in place while the reader steps", async () => {
  const vars = fx.runs.get("synthetic").vars;
  // The axis of a profile spans every time, unless it fits each time.
  const hus = vars.get("hus_1h_inst");
  const nt = hus.coords.time.values.length;
  const range = (ti, hold, bounds = null) => F.profileFigure(hus, null, ti, "pr", { hold, colormap: { fieldBounds: bounds } }).layout.xaxis.range;
  assert.ok(range(0, "time") && range(0, "time")[1] > range(0, "time")[0]);
  assert.deepEqual(range(0, "time"), range(nt - 1, "time"));
  assert.equal(range(0, "step"), undefined);
  // A range set by hand sets the value axis of a profile as well.
  assert.deepEqual(range(0, "step", [0, 5]), [0, 5]);
  assert.equal(range(0, "time", [null, 5])[1], 5);
  // A difference map takes the largest difference that the packer recorded for its level, or for
  // every level, and never less than its own.
  const ta = vars.get("ta_1h_average");
  const base = shifted(ta, 0.5);
  const top = (hold, held) => M.mapFigure(ta, base, "diff", 0, 0, planes(ta, base, 0, 0), held, "flat", null, { hold }).data[0].zmax;
  assert.ok(Math.abs(top("step", { level: 5, all: 9 }) - 0.5) < 1e-6);
  assert.equal(top("time", { level: 5, all: 9 }), 5);
  assert.equal(top("all", { level: 5, all: 9 }), 9);
  assert.equal(top("time", { level: null, all: 9 }), 9);
  assert.ok(Math.abs(top("time", { level: 0.1, all: 0.2 }) - 0.5) < 1e-6);
  // A field map over every level spans the ranges of all levels.
  const span = (hold) => {
    const t = M.mapFigure(ta, ta, "pr", 0, 0, planes(ta, ta, 0, 0), null, "flat", null, { hold }).data[0];
    return [t.zmin, t.zmax];
  };
  const [one, all] = [span("time"), span("all")];
  assert.ok(all[0] <= one[0] && all[1] >= one[1] && (all[0] < one[0] || all[1] > one[1]));
});

test("a field on a logarithmic height axis has positive rows, and a constant series a flat axis", async () => {
  const ta = fx.v("synthetic", "ta_1h_average");
  const zonal = F.zonalFigure(ta, null, "pr", 0, { scale: { values: "linear", vertical: "log" } });
  const tr = zonal.data[0];
  assert.equal(tr.y.length, tr.z.length + 1, "the edges of the rows");
  assert.ok(tr.y.every((y, i) => y > 0 && (i === 0 || y > tr.y[i - 1])), `edges ${tr.y}`);
  assert.equal(tr.text[0][0], fmt(ta.coords[ta.products.zonal.dims[1]].values[0] / 1000), "the hover names the level, not the edge");
  assert.equal(F.zonalFigure(ta, null, "pr", 0, {}).data[0].y.length, tr.z.length, "the centers on a linear axis");

  // A profile differs from its baseline only where both have output at the same times.
  const hus = fx.v("synthetic", "hus_1h_inst");
  const later = { ...hus, coords: { ...hus.coords, time: { ...hus.coords.time, values: hus.coords.time.values.map((t) => t + 1800) } } };
  assert.match(F.profileFigure(hus, later, 0, "diff", {}).empty, /times differ/);
  const zero = F.profileFigure(hus, hus, 0, "diff", {});
  assert.ok(zero.data[0].x.every((x) => x === null || x === 0), "a profile identical to its baseline is a line at zero");

  const flat = valueAxis(figureOptions({}), [[7.1213031e-12, 7.1213035e-12, 7.1213033e-12]]);
  assert.ok(flat.range && flat.range[1] - flat.range[0] > 1e-15, "a constant is drawn on a span of two thousandths of its size");
  assert.equal(valueAxis(figureOptions({}), [[1, 2, 3]]).range, undefined);
});

test("a map that covers every longitude is drawn in copies, with ticks and coastlines in every copy", async () => {
  const [lon] = modelGrid();
  const circle = lonCircle(lon);
  assert.equal(circle.n, 71, "the last longitude repeats the first meridian");
  assert.ok(close(circle.start, -180 - 180 / 71));
  assert.deepEqual(lonCircle(Array.from({ length: 72 }, (_, i) => -177.5 + 5 * i)), { n: 72, start: -180 });
  assert.equal(lonCircle(Array.from({ length: 36 }, (_, i) => 2.5 + 5 * i)), null, "half the globe");
  assert.deepEqual(aroundSpan(-182.5), [-902.5, 897.5]);

  // Ticks are labeled in the convention of the data, with 180 for the meridian opposite to 0.
  const labels = (range, start) => {
    const t = lonTicks(range, start);
    return t.tickvals.flatMap((v, k) => (v >= range[0] && v <= range[1] ? [t.ticktext[k]] : []));
  };
  assert.deepEqual(labels([-180, 180], circle.start), ["180", "-120", "-60", "0", "60", "120", "180"]);
  assert.deepEqual(labels([120, 480], circle.start), ["120", "180", "-120", "-60", "0", "60", "120"]);
  assert.deepEqual(labels([174, 181], circle.start), ["174", "175", "176", "177", "178", "179", "180", "-179"]);
  assert.deepEqual(labels([350, 364], -2.5), ["350", "352", "354", "356", "358", "0", "2", "4"]);
  assert.equal(lonTicks([0, 40], circle.start).step, 10, "a narrow view has closer ticks");

  // A coastline across the date line continues without a break.
  const coast = { lon: [170, 179, -179, -170, null], lat: [0, 1, 1, 0, null] };
  const around = aroundCoast(coast, -182.5);
  const first = around.lon.slice(0, 4);
  assert.deepEqual(first.map((x) => x - first[0]), [0, 9, 11, 20], "no jump at the date line");
  const [lo, hi] = aroundSpan(-182.5);
  const drawn = around.lon.filter((x) => x !== null);
  assert.ok(Math.min(...drawn) <= lo + 20 && Math.max(...drawn) >= hi - 20, "the copies cover the span");

  // The fixture has nine longitudes from -180 to 180, and each copy of the map has the first eight.
  const ta = fx.v("synthetic", "ta_1h_average");
  const x = Array.from(ta.coords.lon.values);
  assert.equal(x.length, 9);
  const ex = fx.ex.map;
  const pl = planes(ta, ta, ex.li, ex.si);
  const fig = M.mapFigure(ta, ta, "pr", ex.li, ex.si, pl, null, "flat", { i: ex.i, j: ex.j }, { map: { grid: true, coastlines: true, coast } });
  const h = fig.data[0];
  assert.equal(h.meta, "cells");
  assert.equal(h.x.length, 8 * TURNS.length);
  assert.deepEqual(h.x.slice(0, 2), [-180 + TURNS[0], -135 + TURNS[0]]);
  const middle = 8 * TURNS.indexOf(0);
  for (const k of [middle + ex.i, ex.i, middle + 8 + ex.i]) {
    assert.ok(close(h.z[ex.j][k], ex.value), "every copy has the value");
    assert.deepEqual(h.customdata[ex.j][k].slice(0, 2), [x[ex.i], ta.coords.lat.values[ex.j]], "the hover names the longitude of the data");
    assert.equal(h.customdata[ex.j][k][3], ex.i + 9 * ex.j, "and the cell that a click selects");
  }
  assert.deepEqual(fig.wrap, { start: -202.5, range: [-180, 180], lat: [-80, 80], step: 60 });
  assert.notEqual(fig.wrap.range, fig.layout.xaxis.range, "Plotly writes into the range of the layout, not into that of wrap");
  assert.equal(fig.layout.dragmode, "pan");
  assert.deepEqual([fig.layout.xaxis.minallowed, fig.layout.xaxis.maxallowed], aroundSpan(-202.5));
  assert.deepEqual(fig.layout.xaxis.range, [-180, 180]);
  assert.deepEqual(fig.wrap.lat, [ta.coords.lat.values[0], ta.coords.lat.values[ta.coords.lat.values.length - 1]], "the latitudes that the view returns within");
  const ring = fig.data.find((tr) => tr.mode === "markers");
  assert.deepEqual(ring.x, TURNS.map((d) => x[ex.i] + d), "the selected point is marked in every copy");
  // The hidden longest caption has the longest labels of time and height of the variable.
  for (let li = 0; li < ta.products.maps.z_index.length; li++) {
    const at = M.mapFigure(ta, ta, "pr", li, ex.si, planes(ta, ta, li, ex.si), null, "flat", null, {});
    assert.equal(at.sizer, fig.sizer);
    assert.ok(at.caption.length <= at.sizer.length, `${at.caption} is no longer than ${at.sizer}`);
  }

  // A map of part of the globe is drawn once.
  const part = { ...ta, coords: { ...ta.coords, lon: { ...ta.coords.lon, values: Float32Array.from(x, (v) => v / 4) } } };
  const one = M.mapFigure(part, part, "pr", ex.li, ex.si, pl, null, "flat", null, {});
  assert.equal(one.data[0].x.length, 9);
  assert.equal(one.wrap, null);
  assert.equal(one.layout.dragmode, undefined);
});

test("the cubed sphere draws the six panels of ClimaCore in a net, each pixel from its nearest cell", async () => {
  assert.equal(PROJECTIONS[1].key, "cubed sphere");
  // On the equator x in the net equals the longitude and y is 0, and the poles are the centers of
  // panels 3 and 6.
  for (const lon of [-130, -80, -10, 0, 10, 80, 100, 170]) {
    const p = toCube(lon, 0);
    assert.ok(Math.abs(p.x - lon) < 1e-9 && Math.abs(p.y) < 1e-9, `longitude ${lon}`);
  }
  assert.deepEqual([toCube(0, 90).k, toCube(0, -90).k].map((k) => CUBE_PANELS[k].panel), [3, 6]);
  assert.deepEqual([90, 180, -90].map((lon) => CUBE_PANELS[toCube(lon, 0).k].panel), [2, 4, 5]);
  // A meridian from panel 1 into panel 3 meets the edge at the same place on both.
  const l = cubeLines({ lon: [20, 20], lat: [40, 50] });
  const cut = l.x.indexOf(null);
  assert.ok(cut > 0, "the line is cut at the edge");
  assert.ok(Math.hypot(l.x[cut - 1] - l.x[cut + 1], l.y[cut - 1] - l.y[cut + 1]) < 1e-6, "and meets itself there");

  // On the grid of the model, every pixel shows a cell within about one cell of it in the net, so
  // that no panel is drawn turned or mirrored.
  const [lon, lat] = modelGrid();
  const n = 37;
  const cells = cubeCells(lon, lat, n);
  assert.equal(cells.length, 6 * n * n);
  assert.ok(cells.every((c) => c >= 0 && c % 72 < 71), "every pixel has a cell, never the repeated meridian");
  let far = 0;
  for (let k = 0; k < 6; k++) {
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const cell = cells[(k * n + r) * n + c];
        const p = toCube(lon[cell % 72], lat[Math.floor(cell / 72)]);
        if (p.k !== k) continue;
        const [px, py] = [CUBE_PANELS[k].at[0] - 45 + ((c + 0.5) * 90) / n, CUBE_PANELS[k].at[1] - 45 + ((r + 0.5) * 90) / n];
        far = Math.max(far, Math.hypot(p.x - px, p.y - py));
      }
    }
  }
  assert.ok(far < 1.5 * (360 / 71), `a pixel lies ${far} degrees from its cell`);
  // An odd number of pixels puts one on the center of each panel.
  const at = (k, r, c) => cells[(k * n + r) * n + c];
  assert.equal(lat[Math.floor(at(2, 18, 18) / 72)], 90, "the center of panel 3 is the North Pole");
  assert.ok(Math.abs(lon[at(0, 18, 18) % 72]) < 2.6 && Math.abs(lat[Math.floor(at(0, 18, 18) / 72)]) < 2.6, "the center of panel 1");

  const ta = fx.v("synthetic", "ta_1h_average");
  const ex = fx.ex.map;
  const fig = M.mapFigure(ta, ta, "pr", ex.li, ex.si, planes(ta, ta, ex.li, ex.si), null, "cubed sphere", { i: ex.i, j: ex.j }, {});
  const panels = fig.data.filter((tr) => tr.type === "heatmap");
  assert.equal(panels.length, 6);
  assert.ok(panels.every((tr) => tr.meta === "cells"));
  assert.deepEqual(panels.map((tr) => tr.showscale), [true, false, false, false, false, false]);
  const nx = ta.coords.lon.values.length;
  const values = planes(ta, ta, ex.li, ex.si).pr;
  for (const tr of panels) {
    for (let r = 0; r < tr.z.length; r++) {
      for (let c = 0; c < tr.z[r].length; c++) {
        const d = tr.customdata[r][c];
        if (d === null) continue;
        assert.ok(close(tr.z[r][c], values[d[3]]) && d[3] % nx < nx - 1, "each pixel shows its cell");
      }
    }
  }
  const ring = fig.data.find((tr) => tr.mode === "markers");
  const p = toCube(ta.coords.lon.values[ex.i], ta.coords.lat.values[ex.j]);
  assert.deepEqual([ring.x[0], ring.y[0]], [p.x, p.y]);
  // The plot area, not the ranges, gives way to keep the panels square.
  assert.deepEqual([fig.layout.xaxis.constrain, fig.layout.yaxis.constrain, fig.layout.yaxis.scaleanchor], ["domain", "domain", "x"]);
  assert.deepEqual(fig.shared, { xaxis: "map cube x", yaxis: "map cube y" });
  assert.match(fig.note, /nearest grid cell/);
  assert.ok(fig.caption && fig.sizer);
});

test("an output that reduces a window is named by its window, and an instant by its time", async () => {
  const day = { values: [0], bounds: [0, 86400] };
  assert.equal(whenText(day, 0, "average"), " averaged over 0 to 24 hours");
  assert.equal(whenText(day, 0, "average", "bare"), "0 to 24 hours");
  const t = Array.from({ length: 15 }, (_, i) => 3600 * i);
  const hours = { values: t, bounds: t.flatMap((x) => [x, x + 3600]) };
  assert.equal(whenText(hours, 14, "average"), " averaged over 14 to 15 hours");
  assert.equal(whenText(hours, 0, "max"), ", the maximum over 0 to 1 hour");
  assert.equal(whenText(hours, 0, "max", "clause"), "the maximum over 0 to 1 hour");
  assert.equal(whenText(hours, 14, "inst"), " at 14 hours");
  assert.equal(whenText(hours, 14, "inst", "clause"), "14 hours");
  // Months differ in length, and each window is named by its own bounds.
  const months = { values: [0, 31 * 86400], bounds: [0, 31 * 86400, 31 * 86400, 59 * 86400] };
  assert.equal(whenText(months, 1, "average", "bare"), "31 to 59 days");
  assert.equal(whenText({ values: [0], bounds: null }, 0, "average"), " at 0 seconds", "a pack without bounds");

  // The temperature of the fixture is an hourly average stamped at the start of its window, and
  // the humidity an instant.
  const run = fx.runs.get("synthetic");
  const ta = run.vars.get("ta_1h_average");
  const ex = fx.ex.map;
  const fig = M.mapFigure(ta, ta, "pr", ex.li, 2, planes(ta, ta, ex.li, 2), null, "flat", null, {});
  assert.match(fig.caption, /^this build averaged over 2 to 3 hours, /);
  assert.match(F.zonalFigure(ta, ta, "pr", 2, {}).caption, /zonal mean averaged over 2 to 3 hours$/);
  assert.equal(F.profileFigure(run.vars.get("hus_1h_inst"), null, 2, "pr", {}).caption, "profile at 2 hours");
});

test("the mean pressure of pfull stands in for the height of the levels, on an axis read in hPa", async () => {
  const run = fx.runs.get("synthetic");
  const pf = run.vars.get("pfull_1h_average");
  const prof = meanPressure(pf, "z");
  // The mean over the output times of the horizontal mean of pfull, at each level.
  const s = pf.products.series;
  const [nz, nt] = s.shape;
  assert.deepEqual(prof.z, Array.from(pf.coords.z.values));
  for (let k = 0; k < nz; k++) {
    let sum = 0;
    for (let l = 0; l < nt; l++) sum += s.data[k + nz * l];
    assert.ok(close(prof.p[k], sum / nt), `level ${k}`);
  }
  // Pressure is exact at the levels, log-linear between them, and extended beyond them.
  assert.ok(pressureAt(prof, prof.z).every((p, k) => close(p, prof.p[k])));
  assert.ok(close(pressureAt(prof, [(prof.z[0] + prof.z[1]) / 2])[0], Math.sqrt(prof.p[0] * prof.p[1])));
  const [z4, z5] = prof.z.slice(-2);
  assert.ok(close(pressureAt(prof, [2 * z5 - z4])[0], prof.p[5] ** 2 / prof.p[4]));
  // Output at columns gives the mean over its columns and times.
  const cols = { products: { columns: { dims: ["column", "z", "time"], shape: [2, 2, 2], data: Float32Array.from([900, 1100, 400, 600, 800, 1200, 300, 700]) } }, coords: { z: { values: Float32Array.from([10, 20]) } } };
  assert.deepEqual(meanPressure(cols, "z"), { z: [10, 20], p: [1000, 500] });
  assert.equal(meanPressure({ products: {}, coords: {} }, "z"), null);

  // A variable on the mean pressure keeps its data and is drawn on a reversed logarithmic axis in
  // hPa, with plain labels at round pressures.
  const ta = run.vars.get("ta_1h_average");
  const tp = withPressure(ta, "z", prof);
  assert.equal(ta.coords.z.units, "m", "the packed variable is unchanged");
  assert.equal(tp.products, ta.products);
  const z = heightAxis(tp.coords.z);
  assert.deepEqual([z.label, z.unit, z.reversed], ["mean pressure", "hPa", true]);
  assert.match(levelText(z, 0), /^\d+(\.\d+)? hPa mean pressure$/);
  const zonal = F.zonalFigure(tp, tp, "pr", 2, { scale: { values: "linear", vertical: "log" } });
  assert.equal(zonal.layout.yaxis.title.text, "mean pressure (hPa)");
  assert.deepEqual([zonal.layout.yaxis.type, zonal.layout.yaxis.autorange], ["log", "reversed"]);
  assert.ok(zonal.layout.yaxis.ticktext.every((t) => /^[0-9.]+$/.test(t)), `plain labels: ${zonal.layout.yaxis.ticktext}`);
  const ex = fx.ex.map;
  assert.match(M.mapFigure(tp, tp, "pr", ex.li, 2, planes(tp, tp, ex.li, 2), null, "flat", null, {}).caption, / hPa mean pressure$/);
  assert.deepEqual(pressureTicks(Math.log10(0.12), Math.log10(1020)).map((t) => t[1]), ["0.3", "1", "3", "10", "30", "100", "300", "1000"]);
  assert.deepEqual(pressureTicks(2, 3.004).map((t) => t[1]), ["100", "200", "500", "1000"]);
});

test("the sentences of a view word the statistics, the comparison and the checks of a variable", () => {
  const v = (stats, extra = {}) => ({ meta: { units: "K", stats, ...extra }, products: {} });
  const pv = v({ min: 250, max: 300, mean: 280 });
  assert.equal(statsText(pv, null), "min 250, max 300, mean 280");
  assert.equal(statsText(pv, v({ min: 250, max: 300, mean: 280 })), "min 250, max 300, mean 280 in both builds");
  assert.equal(statsText(pv, v({ min: 251, max: 300, mean: 280 })), "this build min 250, max 300, mean 280; baseline min 251, max 300, mean 280");

  assert.equal(comparison(pv, null, "maps", "none", "main"), "The baseline does not have this variable.");
  assert.equal(comparison(pv, null, "maps", "none", null), "No baseline.");
  assert.match(comparison(pv, pv, "maps", "same", "main"), /^Identical to the baseline/);
  const differs = (diff) => comparison({ ...pv, meta: { ...pv.meta, diff: { main: diff } } }, pv, "maps", "differs", "main");
  assert.equal(differs({ comparable: false, why: "the output times differ" }), "Differs from the baseline; they cannot be compared value by value because the output times differ.");
  assert.match(differs({ comparable: true, maxabs: 0 }), /the plotted values agree/);
  assert.equal(differs({ comparable: true, maxabs: 0.5, rel: 0.01, rms: 0.1, product: "maps" }), "Differs from the baseline. Largest difference 0.5 K, 1 % of the range; root mean square 0.1, over every map.");

  assert.equal(checksText(pv, null), "");
  const checked = v(null, { checks: { nonfinite: 3, bounds: { lower: 0, upper: 100, violations: 2, worst: 100.5 } } });
  assert.equal(checksText(checked, null), "3 non-finite values; 2 values outside [0, 100], the farthest 0.5 above 100.");
  const below = v(null, { checks: { bounds: { lower: 0, upper: null, violations: 1, worst: -0.25 } } });
  assert.equal(checksText(below, v(null, { checks: { bounds: { violations: 0 } } })), "1 value below 0, the farthest 0.25 below 0, 0 in the baseline.");
});

test("the caption of a map compares the map on screen with the baseline's, and keeps room for the widest numbers", () => {
  const ta = fx.v("synthetic", "ta_1h_average");
  const base = shifted(ta, 0.5);
  const sentence = mapComparison(ta, base, planes(ta, base, 1, 2));
  assert.match(sentence, /^On this map: largest difference 0\.5 K \([0-9.]+ % of the range on the map\), root mean square 0\.5\.$/);
  assert.equal(mapComparison(ta, ta, planes(ta, ta, 1, 2)), "On this map the two builds agree.");
  assert.equal(mapComparison(ta, ta, { ...planes(ta, ta, 1, 2), base: null }), "The baseline has no map here.");
  assert.ok(widestMapComparison(ta, base).length >= sentence.length);
  assert.equal(mapComparison(ta, null, planes(ta, null, 1, 2)), "");
});

test("the display settings start at their defaults, and Restore the defaults returns to them", () => {
  // Under node the page has no storage, so every setting starts at its default.
  for (const name of Object.keys(DEFAULTS)) assert.equal(settings[name], DEFAULTS[name], name);
  assert.deepEqual([DEFAULTS.values, DEFAULTS.hold, DEFAULTS.projection, DEFAULTS.keepZoom], ["linear", "time", "flat", false]);
  setSetting("values", "log");
  setSetting("keepZoom", true);
  assert.deepEqual([settings.values, isDefault("values"), settings.keepZoom], ["log", false, true]);
  resetSettings();
  for (const name of Object.keys(DEFAULTS)) assert.ok(isDefault(name), name);
});

test("a stored setting that the page does not offer falls back to its default, and a switch is stored as on or off", async () => {
  const kept = new Map([
    ["output-viewer.scale.values", "log"],
    ["output-viewer.projection", "a projection of another page"],
    ["output-viewer.grid", "on"],
  ]);
  const original = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  const storage = { getItem: (k) => kept.get(k) ?? null, setItem: (k, value) => kept.set(k, String(value)) };
  Object.defineProperty(globalThis, "localStorage", { value: storage, configurable: true });
  try {
    // A copy of the module of its own, which reads the storage above as it loads.
    const S = await import("../site/js/settings.js?stored");
    assert.deepEqual([S.settings.values, S.settings.projection, S.settings.grid, S.settings.hold], ["log", "flat", true, "time"]);
    S.setSetting("grid", false);
    assert.equal(kept.get("output-viewer.grid"), "off");
  } finally {
    if (original) Object.defineProperty(globalThis, "localStorage", original);
    else delete globalThis.localStorage;
  }
});

test("a menu is a list of choices with a popover, or a native select where the browser has no Popover API", () => {
  const items = [
    { value: "a", text: "Alpha", group: "Common" },
    { value: "b", text: "Beta <b>", group: "Common" },
    { value: "c", text: "Gamma", group: "Unusual" },
  ];
  const list = chooser("m", "Menu", items, "b", true);
  assert.match(list, /<button[^>]* id="m"[^>]*aria-label="Menu: Beta &lt;b&gt;"/);
  assert.match(list, /<div class="chooselist" id="m-list" role="listbox"[^>]* popover>/);
  assert.equal((list.match(/role="option"/g) || []).length, 3);
  assert.match(list, /aria-selected="true"><span>Beta &lt;b&gt;<\/span>/);
  const select = chooser("m", "Menu", items, "b", false);
  assert.equal(select, '<select id="m" aria-label="Menu"><optgroup label="Common"><option value="a">Alpha</option><option value="b" selected>Beta &lt;b&gt;</option></optgroup><optgroup label="Unusual"><option value="c">Gamma</option></optgroup></select>');
});
