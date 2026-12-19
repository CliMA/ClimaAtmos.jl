// Tests of the page's data and figure modules (site/js) under node:
// `node --test test/site.test.mjs`.
// The fixture, a viewer directory of a synthetic simulation, comes from `test/runtests.jl`. The
// checks of every variable of a packed build read the directory at $VIEWER_OUTPUT, such as one
// that `bin/pack.jl` writes, and the fixture where it is not set; the other tests read the fixture.

import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

import { decodeRun, decodeVariable, runIndex, blockOf, planeOf, mapBlock } from "../site/js/blob.js";
import { kindOf, columnView, columnLabels, PANELS } from "../site/js/kinds.js";
import { status, variableInfo, comparable, runVerdict } from "../site/js/compare.js";
import { catalog, baseName, periodLabel, variantLabel, search, defaultVariant, bestVariant } from "../site/js/catalog.js";
import { line, plane, diffstats, same } from "../site/js/kernels.js";
import { prettyUnits, relText, upTo } from "../site/js/format.js";
import { decodeCoastlines, gridCells } from "../site/js/geo.js";
import { logTicks, figureOptions, SEQUENTIAL, DIVERGING } from "../site/js/style.js";
import * as F from "../site/js/figures.js";
import { expiryOf, accessText } from "../site/js/access.js";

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
  return { pr: planeOf(blockOf(p, si), p, li), base: b && b.shape.join() === p.shape.join() ? planeOf(blockOf(b, si), b, li) : null };
}

test("the page reads the values that Julia wrote, at the same indices", () => {
  const ex = JSON.parse(readFileSync(join(fixture, "expected.json"), "utf8"));
  const { doc, buf } = load(fixture, "synthetic");
  const run = decodeRun(doc, buf);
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
});

test("a variable decoded from its byte span equals one decoded from the whole blob", () => {
  const { doc, buf } = load(fixture, "synthetic");
  const index = runIndex(doc);
  for (const meta of index.metas.values()) {
    const [a, b] = meta.span;
    const whole = decodeVariable(meta, buf, 0);
    const part = decodeVariable(meta, buf.slice(a, b), a);
    for (const k of Object.keys(whole.products)) {
      if (k === "maps") continue;
      assert.ok(same(whole.products[k].data, part.products[k].data), `${meta.id} ${k}`);
    }
    // The maps lie past the span; the page fetches them one time at a time.
    const maps = part.products.maps;
    if (maps) {
      assert.equal(maps.data, null, `${meta.id}: maps are not in the span`);
      for (let si = 0; si < maps.time_index.length; si++) {
        const { offset, length } = mapBlock(maps, si);
        const fetched = new Float32Array(buf.slice(offset, offset + 4 * length));
        assert.ok(same(fetched, blockOf(whole.products.maps, si)), `${meta.id} maps at ${si}`);
      }
    }
    for (const k of Object.keys(whole.coords)) assert.ok(same(whole.coords[k].values, part.coords[k].values), `${meta.id} ${k}`);
  }
});

test("figures of the fixture put the plotted value where the axes say", () => {
  const { doc, buf } = load(fixture, "synthetic");
  const ta = decodeRun(doc, buf).vars.get("ta_1h_average");
  const ex = JSON.parse(readFileSync(join(fixture, "expected.json"), "utf8")).map;
  const fig = F.mapFigure(ta, ta, "pr", ex.li, ex.si, planes(ta, ta, ex.li, ex.si), "flat", null, {});
  const tr = fig.data[0];
  assert.equal(tr.z.length, tr.y.length);
  assert.equal(tr.z[0].length, tr.x.length);
  assert.ok(close(tr.z[ex.j][ex.i], ex.value));
  const base = shifted(ta, 0.5);
  const d = F.mapFigure(ta, base, "diff", 0, 0, planes(ta, base, 0, 0), "flat", null, {}).data[0];
  const none = F.mapFigure(ta, ta, "diff", 0, 0, planes(ta, ta, 0, 0), "flat", null, {});
  assert.equal(none.empty, "This build and the baseline agree here, so the difference is zero everywhere.");
  const g = F.mapFigure(ta, ta, "pr", ex.li, ex.si, planes(ta, ta, ex.li, ex.si), "robinson", null, {});
  const ch = g.data[0];
  assert.equal(ch.type, "choropleth");
  assert.equal(ch.locations.length, ta.coords.lon.values.length * ta.coords.lat.values.length);
  assert.ok(close(ch.z[ex.i + ta.coords.lon.values.length * ex.j], ex.value));
  assert.equal(g.layout.geo.projection.type, "robinson");
  assert.ok(d.z.flat().every((x) => x === null || close(x, -0.5)), "the difference of the two builds");
  const th = F.timeHeightFigure(decodeRun(doc, buf).vars.get("hus_1h_inst"), null, "pr", {}).data[0];
  assert.equal(th.transpose, undefined);
  assert.equal(th.z.length, th.y.length, "rows over height");
  assert.equal(th.z[0].length, th.x.length, "columns over time");
});

const real = process.env.VIEWER_OUTPUT || fixture;

test("every variable of a packed build gives its figures in every mode", { skip: !existsSync(join(real, "manifest.json")) && "no packed build" }, async () => {
  const manifest = JSON.parse(readFileSync(join(real, "manifest.json"), "utf8"));
  const baseDir = manifest.baselines[0] ? join(real, manifest.baselines[0].path) : null;
  const baseManifest = baseDir ? JSON.parse(readFileSync(join(baseDir, "manifest.json"), "utf8")) : null;
  const baseRuns = new Map((baseManifest?.runs || []).map((r) => [r.key, r]));
  let count = 0;
  for (const scale of ["linear", "log"]) {
  const o = { scale: { values: scale, vertical: scale } };
  for (const r of manifest.runs) {
    const { doc, buf } = load(real, r.key);
    const pr = decodeRun(doc, buf);
    const base = baseRuns.has(r.key) ? (() => { const x = load(baseDir, r.key); return decodeRun(x.doc, x.buf); })() : null;
    for (const pv of pr.vars.values()) {
      // As the page does, a baseline variable identical to the build's is the build's variable.
      const bv = base?.metas.get(pv.id)?.same_as_build ? { ...pv, sameAsBuild: true } : base?.vars.get(pv.id) || null;
      const kind = kindOf(pv);
      const figs = [];
      for (const mode of ["pr", "base", "diff"]) {
        if (kind === "series") figs.push(F.seriesFigure(pv, bv, {}, o));
        if (kind === "profile") figs.push(F.timeHeightFigure(pv, bv, mode, o), F.profileFigure(pv, bv, 0, o));
        if (kind === "map" || kind === "map3d") {
          const p = pv.products.maps;
          const ns = p.time_index.length;
          const li = kind === "map3d" ? p.z_index.length - 1 : 0;
          const pl = planes(pv, bv, li, ns - 1);
          figs.push(F.mapFigure(pv, bv, mode, li, ns - 1, pl, "flat", null, o), F.seriesFigure(pv, bv, { zIndex: p.z_index[li] ?? null }, o));
          if (mode === "pr" && pv.products.maps.dims[0] === "lon") figs.push(F.mapFigure(pv, bv, mode, li, ns - 1, pl, "mollweide", null, o));
          if (kind === "map3d") figs.push(F.zonalFigure(pv, bv, mode, pv.products.zonal.time_index.length - 1, o));
        }
        if (kind === "section") figs.push(F.sectionFigure(pv, bv, mode, 0, o));
        if (kind === "columns") {
          const n = pv.products.columns.shape[0];
          for (const c of [0, n - 1]) {
            const cv = columnView(pv, c);
            const cb = bv && bv.products.columns?.shape.join() === pv.products.columns.shape.join() ? columnView(bv, c) : null;
            figs.push(cv.products.series.dims.length === 2 ? F.timeHeightFigure(cv, cb, mode, o) : F.seriesFigure(cv, cb, {}, o));
            if (cv.products.series.dims.length === 2) figs.push(F.profileFigure(cv, cb, 0, o));
          }
          assert.equal(columnLabels(pv).length, n);
        }
      }
      for (const f of figs) {
        if (f.empty || f.hide) continue;
        for (const tr of f.data) {
          if (tr.type !== "heatmap") continue;
          const [rowsAlong, colsAlong] = tr.transpose ? [tr.x, tr.y] : [tr.y, tr.x];
          assert.equal(tr.z.length, rowsAlong.length, `${r.key} ${pv.id}: rows`);
          assert.equal(tr.z[0].length, colsAlong.length, `${r.key} ${pv.id}: columns`);
          assert.ok(Number.isFinite(tr.zmin) && Number.isFinite(tr.zmax), `${r.key} ${pv.id}: color range`);
          // The values behind the hover text must line up with the colors, or Plotly shows the
          // template instead of a value.
          if (tr.customdata) {
            assert.ok(!tr.transpose, `${r.key} ${pv.id}: Plotly turns z but not customdata`);
            assert.equal(tr.customdata.length, tr.y.length, `${r.key} ${pv.id}: hover rows along y`);
            assert.equal(tr.customdata.length, tr.z.length, `${r.key} ${pv.id}: hover rows`);
            assert.equal(tr.customdata[0].length, tr.z[0].length, `${r.key} ${pv.id}: hover columns`);
          }
        }
        count++;
      }
      // A checksum match must mean identical products.
      if (bv && status(r, pv.id, baseRuns.get(r.key)) === "same") {
        for (const k of Object.keys(pv.products)) assert.ok(same(pv.products[k].data, bv.products[k].data), `${r.key} ${pv.id} ${k}`);
      }
      const first = Object.keys(pv.products)[0];
      if (bv && comparable(pv, bv, first).ok) {
        const s = diffstats(pv.products[first].data, bv.products[first].data);
        assert.ok(s && (s.count === 0 || Number.isFinite(s.maxabs)), `${r.key} ${pv.id}: difference`);
      }
    }
  }
  }
  const nvars = manifest.runs.reduce((n, r) => n + r.variables.length, 0);
  assert.ok(count >= nvars, `only ${count} figures built for ${nvars} variables`);
  const key0 = manifest.baselines?.[0]?.key ?? "main";
  const fig = F.matrixFigure(manifest.runs, (run, id) => variableInfo(run, id, key0, baseRuns.get(run.key)), {});
  assert.equal(fig.data[0].z.length, manifest.runs.length);
  assert.equal(fig.data[1].z.length, manifest.runs.length);
  for (const row of fig.data[1].z) for (const x of row) assert.ok(x === null || (x >= -8 && x <= 0), `log size ${x}`);
});

test("the catalog groups output names into quantities, parts, processes and variants", async () => {
  assert.equal(baseName("Air Temperature, average within 1 Hour"), "Air Temperature");
  assert.equal(baseName("Air Temperature, Instantaneous"), "Air Temperature");
  assert.equal(baseName("Surface Temperature, max within 1 Day"), "Surface Temperature");
  assert.equal(periodLabel("10m"), "10 minutes");
  assert.equal(periodLabel("1h"), "1 hour");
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
  assert.equal(ta.category, "Temperature and energy");
  assert.equal(ta.status, "differs");
  assert.equal(defaultVariant(ta).id, "ta_1h_average");
  assert.equal(variantLabel(ta.members[0].variants[1]), "Instantaneous, 10 minutes");
  assert.deepEqual(families[1].members.map((m) => m.label), ["Grid mean", "Environment"]);
  assert.equal(families[2].category, "Tendencies");
  assert.deepEqual(families[2].members.map((m) => m.label), ["micro", "turb"]);
  assert.equal(byId.get("taen_1h_average").member.part, "Environment");
  assert.equal(search(families, "ta")[0].name, "Air Temperature");
  assert.equal(search(families, "liquid")[0].name, "Mass Fraction of Cloud Liquid Water");
  assert.equal(search(families, "mass turb")[0].name, "Air mass tendency");
  assert.equal(search(families, "zzzz").length, 0);
});

test("every variable of a packed build lands in exactly one family", { skip: !existsSync(join(real, "manifest.json")) && "no packed build" }, async () => {
  const manifest = JSON.parse(readFileSync(join(real, "manifest.json"), "utf8"));
  for (const r of manifest.runs) {
    const doc = JSON.parse(readFileSync(join(real, "data", `${r.key}.json`), "utf8"));
    const { families, byId } = catalog(doc.variables);
    assert.equal(byId.size, doc.variables.length, r.key);
    assert.equal(families.reduce((n, f) => n + f.members.reduce((m, x) => m + x.variants.length, 0), 0), doc.variables.length, r.key);
    for (const f of families) assert.ok(f.name && !/,\s*(average|instantaneous)/i.test(f.name), `${r.key}: ${f.name}`);
  }
});

test("grid cells are clockwise rings that cover the globe once, and map blocks address the blob", () => {
  const lon = Array.from({ length: 72 }, (_, i) => -180 + (360 / 71) * i);
  const lat = Array.from({ length: 36 }, (_, j) => -90 + (180 / 35) * j);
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
  const maps = { shape: [72, 36, 10, 4], ref: { offset: 4096 } };
  assert.deepEqual(mapBlock(maps, 2), { offset: 4096 + 4 * 72 * 36 * 10 * 2, length: 72 * 36 * 10 });
});

test("variable info reads the packed comparison, and the probe figure draws both builds", async () => {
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
  assert.equal(relText(3e-7), "3.0e-7 of the range");
  assert.equal(upTo(0.024), "up to 2.4 % of the range");
  assert.equal(upTo(0), "not in the plotted values");
  const fig = F.probeFigure({ series: [{ name: "this build", x: [0, 1, 2], y: [1, 2, 3] }, { name: "baseline", x: [0, 1, 2], y: [1, 2, 4] }], axis: "time (days)", quantity: "ta (K)", caption: "Time series at 10.0° N, 20.0° E" }, {});
  assert.equal(fig.data.length, 2);
  assert.equal(fig.caption, "Time series at 10.0° N, 20.0° E");
  const prof = F.probeFigure({ series: [{ name: "this build", x: [100, 200], y: [280, 270] }], quantity: "ta (K)", caption: "Profile", vertical: { title: { text: "height (m)" } } }, {});
  assert.deepEqual(prof.data[0].x, [280, 270]);
  assert.deepEqual(prof.data[0].y, [100, 200]);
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

test("coastlines decode from TopoJSON arcs, and log scales transform maps and lines", () => {
  const topo = {
    type: "Topology",
    transform: { scale: [1, 1], translate: [-180, -90] },
    arcs: [[[0, 0], [10, 0], [0, 10]], [[10, 10], [5, 5]]],
    objects: { coastlines: { type: "GeometryCollection", geometries: [{ type: "LineString", arcs: [0, 1] }, { type: "LineString", arcs: [~1] }] } },
  };
  const c = decodeCoastlines(topo);
  assert.deepEqual(c.lon, [-180, -170, -170, -165, null, -165, -170, null]);
  assert.deepEqual(c.lat, [-90, -90, -80, -75, null, -75, -80, null]);

  const { doc, buf } = load(fixture, "synthetic");
  const ta = decodeRun(doc, buf).vars.get("ta_1h_average");
  const ex = JSON.parse(readFileSync(join(fixture, "expected.json"), "utf8")).map;
  const pl = planes(ta, ta, ex.li, ex.si);
  const scale = { values: "log", vertical: "log" };
  const map = (o, projection = "flat", mode = "pr") => F.mapFigure(ta, ta, mode, ex.li, ex.si, pl, projection, null, { scale, ...o });
  const lines = (fig) => fig.data.filter((tr) => tr.type === "scatter" && tr.mode === "lines").length;
  const fig = map({ map: { grid: true, coastlines: true, coast: c } });
  const h = fig.data[0];
  assert.ok(close(h.z[ex.j][ex.i], Math.log10(ex.value)), "colors are the logarithm");
  assert.ok(close(h.customdata[ex.j][ex.i], ex.value), "the hover shows the value");
  assert.equal(lines(fig), 2, "grid and coastlines over the map");
  assert.equal(fig.layout.xaxis.showgrid, false);
  const off = map({ map: { grid: false, coastlines: true, coast: c } });
  assert.equal(lines(off), 1, "only coastlines without the grid");
  assert.equal(off.layout.xaxis.showgrid, false);
  assert.equal(off.layout.yaxis.showgrid, false);
  assert.equal(lines(map({ map: { grid: false, coastlines: false, coast: c } })), 0, "no coastlines when they are switched off");
  assert.equal(lines(map({})), 0, "neither by default");
  const base = shifted(ta, 0.5);
  const g = F.mapFigure(ta, base, "diff", ex.li, ex.si, planes(ta, base, ex.li, ex.si), "robinson", null, { scale, map: { grid: true, coastlines: true, coast: c } });
  assert.ok(g.data.some((tr) => tr.type === "scattergeo" && tr.mode === "lines"), "coastlines and grid over a projected map");
  const s = F.seriesFigure(ta, ta, { zIndex: 0 }, { scale });
  assert.equal(s.layout.yaxis.type, "log");
  const pr = F.profileFigure(decodeRun(doc, buf).vars.get("hus_1h_inst"), null, 0, { scale });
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

test("colormaps, reversal and bounds set by hand reach the figures, on linear and log scales", () => {
  const { doc, buf } = load(fixture, "synthetic");
  const run = decodeRun(doc, buf);
  const ta = run.vars.get("ta_1h_average");
  const pl = planes(ta, ta, 1, 2);
  const color = { field: "magma", reverse: true, fieldBounds: [260, null] };
  const fig = F.mapFigure(ta, ta, "pr", 1, 2, pl, "flat", null, { color });
  assert.deepEqual(fig.data[0].colorscale, SEQUENTIAL.magma);
  assert.equal(fig.data[0].reversescale, true);
  assert.equal(fig.data[0].zmin, 260);
  assert.equal(fig.data[0].zmax, fig.auto[1], "the open end stays automatic");
  const log = F.mapFigure(ta, ta, "pr", 1, 2, pl, "flat", null, { color, scale: { values: "log" } });
  assert.ok(close(log.data[0].zmin, Math.log10(260)), "a bound converts like the data");
  const hus = run.vars.get("hus_1h_inst");
  const d = F.timeHeightFigure(hus, shifted(hus, 0.01), "diff", { color: { diff: "balance", diffBounds: [-1, 1] } });
  assert.deepEqual(d.data[0].colorscale, DIVERGING.balance);
  assert.deepEqual([d.data[0].zmin, d.data[0].zmax], [-1, 1]);
  const plain = F.mapFigure(ta, ta, "pr", 1, 2, pl, "flat", null, {});
  assert.deepEqual(plain.data[0].colorscale, SEQUENTIAL.viridis, "the options of one figure do not carry over to the next");
  assert.equal(plain.data[0].reversescale, false);
});

test("figure options fill in defaults, and the theme sets the colors", () => {
  const o = figureOptions({ scale: { values: "log" }, dark: true });
  assert.deepEqual(o.scale, { values: "log", vertical: "linear" });
  assert.equal(o.color.field, "viridis");
  assert.equal(o.map.coastlines, false);
  assert.equal(o.colors.bg, "#181818");
  assert.equal(figureOptions().colors.bg, "#ffffff");
  const fig = F.probeFigure({ series: [{ name: "this build", x: [0, 1], y: [1, 2] }], axis: "t", quantity: "q", caption: "c" }, { dark: true });
  assert.equal(fig.data[0].line.color, o.colors.pr);
  assert.equal(fig.layout.font.color, o.colors.ink);
});

test("a run verdict counts the variables that differ, and a search picks the matching variant", () => {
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
