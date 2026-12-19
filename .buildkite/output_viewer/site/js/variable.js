// The view of one variable: its description and comparison with the baseline, the controls, and
// its figures, which depend on its kind (see kinds.js). A map view also probes the point that the
// reader selects on the map, with its profile and its time series.

import { $, esc, note, segmented, press, PLOT } from "./dom.js";
import { stored } from "./prefs.js";
import { explain } from "./net.js";
import { fmt, deg, relText, prettyUnits, timeAxis, heightAxis } from "./format.js";
import { diffstats, same, finiteOrNull } from "./kernels.js";
import { planeOf } from "./blob.js";
import { kindOf, MAIN_PRODUCT, PANELS, DIM_NAMES, columnView, columnLabels, verticalDim } from "./kinds.js";
import { compare, worst } from "./compare.js";
import { variantLabel } from "./catalog.js";
import { PROJECTIONS } from "./geo.js";
import { SEQUENTIAL, DIVERGING, COLORMAP_NAMES, quantity } from "./style.js";
import * as F from "./figures.js";
import { state, store, figureOpts } from "./state.js";

const stat = (s) => (s ? `min ${fmt(s.min)}, max ${fmt(s.max)}, mean ${fmt(s.mean)}` : "–");

/** A sentence on how variable `pv` compares with the baseline `bv`, from product `product`. */
function comparison(pv, bv, product, st) {
  if (!bv) return store.base ? "The baseline does not have this variable." : "No baseline.";
  if (st === "same") return "Identical to the baseline: the checksums of the full fields agree.";
  const units = esc(prettyUnits(pv.meta.units));
  // The statistics that the packer computed over the full field, where it could.
  const d = pv.meta.diff?.[store.baseKey];
  if (d && d.comparable === false) return `Differs from the baseline; they cannot be compared value by value because ${esc(d.why)}.`;
  if (d && d.maxabs === 0) {
    return "Differs from the baseline, but the plotted values agree: the difference lies below single precision, or at output times that the viewer leaves out.";
  }
  if (d && d.maxabs !== undefined) {
    const over = { maps: "over every map", section: "over the section", columns: "over every column", series: "" }[d.product] || "";
    return `Differs from the baseline. Largest difference ${fmt(d.maxabs)} ${units}, ${esc(relText(d.rel))}; root mean square ${fmt(d.rms)}${over ? `, ${over}` : ""}.`;
  }
  // Otherwise the statistics of the products that the page has loaded.
  const relTo = ({ maxabs, scale }) => (scale > 0 ? ` (${fmt((100 * maxabs) / scale)} % of the largest baseline value)` : "");
  if (product === "maps") {
    const other = pv.products.zonal ? "zonal" : "series";
    const c = compare(pv, bv, other);
    if (!c.ok) return `Differs from the baseline. ${c.why}`;
    const where = other === "zonal" ? "zonal means" : "area-weighted mean";
    return `Differs from the baseline. In the ${where}, the largest difference is ${fmt(c.stats.maxabs)} ${units}${relTo(c.stats)}; the line under the controls compares the map on screen.`;
  }
  const c = compare(pv, bv, product);
  if (!c.ok) return `Differs from the baseline. ${c.why}`;
  const where = c.identical ? " The plotted values agree, so the difference is in parts of the field that are not plotted." : "";
  return `Differs from the baseline. Largest difference ${fmt(c.stats.maxabs)} ${units}${relTo(c.stats)}, root mean square ${fmt(c.stats.rms)}.${where}`;
}

/** Non-finite values and values outside the bounds of the quantity, in both builds. */
function checksLine(pv, bv) {
  const c = pv.meta.checks || {};
  const bc = bv?.meta.checks || {};
  const parts = [];
  if (c.nonfinite) parts.push(`${c.nonfinite} non-finite values${bv ? `, ${bc.nonfinite ?? 0} in the baseline` : ""}`);
  const b = c.bounds;
  if (b?.violations) {
    const upper = b.upper !== null && b.upper !== undefined;
    const range = upper ? `outside [${b.lower}, ${b.upper}]` : `below ${b.lower}`;
    // The distance from the bound, because a value just past it reads as the bound itself.
    const beyond = upper && b.worst > b.upper ? `${fmt(b.worst - b.upper)} above ${b.upper}` : `${fmt(b.lower - b.worst)} below ${b.lower}`;
    parts.push(`${b.violations} values ${range}, the farthest ${beyond}${bv ? `, ${bc.bounds?.violations ?? 0} in the baseline` : ""}`);
  }
  if (!parts.length) return "";
  const fresh = !bv || ((c.nonfinite || 0) > 0 && !(bc.nonfinite > 0)) || ((b?.violations || 0) > 0 && !(bc.bounds?.violations > 0));
  return `<p class="checks ${fresh ? "new" : ""}">${esc(parts.join("; "))}.</p>`;
}

/**
 * Show variant `entry` ({ family, member, variant } of the catalog) of the simulation on screen:
 * its header with the choice of member and variant at once, and its figures once its data load.
 */
export async function renderVariable(entry) {
  const { family, member, variant } = entry;
  // Each variable opens at its last output time, where differences have had the longest to grow.
  if (state.ui.forId !== variant.id) {
    state.ui.si = null;
    state.ui.forId = variant.id;
    state.ui.bounds = { field: [null, null], diff: [null, null] };
  }
  const key = state.run.key;
  const panel = $("varpanel");
  const members = family.members;
  const mi = members.indexOf(member);
  let memberControl = "";
  if (members.length >= 2 && members.length <= 4) {
    memberControl = segmented("member", members.map((m, i) => [String(i), m.label, worst(m.variants)]), String(mi));
  } else if (members.length > 4) {
    const options = members.map((m, i) => `<option value="${i}" ${i === mi ? "selected" : ""}>${esc(m.label)}${worst(m.variants) === "differs" ? " (differs)" : ""}</option>`);
    memberControl = `<label class="pick">${members[0].process !== null ? "Process" : "Part"} <select id="member">${options.join("")}</select></label>`;
  }
  const variantControl =
    member.variants.length < 2
      ? `<span class="n">${esc(variantLabel(variant))}</span>`
      : segmented("variant", member.variants.map((v) => [v.id, variantLabel(v), v.status]), variant.id);
  // The body of the previous variable stays, dimmed, until this one has loaded.
  if (!$("varbody")) panel.innerHTML = `<div class="varhead" id="varhead"></div><div id="varbody">${note(`Loading ${variant.id}…`)}</div>`;
  $("varhead").innerHTML = `
      <h3>${esc(family.name)} <span class="n">${esc(prettyUnits(variant.meta.units))}</span></h3>
      <div class="pickers">${memberControl}${variantControl}</div>`;
  $("varbody").classList.add("stale");
  panel.querySelectorAll("[data-member]").forEach((b) => b.addEventListener("click", () => switchMember(family, Number(b.dataset.member), variant)));
  $("member")?.addEventListener("change", (e) => switchMember(family, Number(e.target.value), variant));
  panel.querySelectorAll("[data-variant]").forEach((b) => b.addEventListener("click", () => (location.hash = `${key}/${b.dataset.variant}`)));

  let pv, bv;
  try {
    [pv, bv] = await Promise.all([store.loadVariable(key, false, variant.id), state.run.base ? store.loadVariable(key, true, variant.id).catch(() => null) : null]);
  } catch (e) {
    if (state.run.key !== key || state.run.id !== variant.id) return;
    $("varbody").classList.remove("stale");
    $("varbody").innerHTML = note(explain(e));
    return;
  }
  if (state.run.key !== key || state.run.id !== variant.id) return;
  new VariableView(key, pv, bv, variant.status).render();
}

/** Switch to member `i`, keeping the reduction and period of `from` where that member has them. */
function switchMember(family, i, from) {
  const m = family.members[i];
  const v = m.variants.find((x) => x.reduction === from.reduction && x.period === from.period) || m.variants[0];
  location.hash = `${state.run.key}/${v.id}`;
}

// The view on screen. A view that a newer one replaced can still be loading, and must not draw.
let shown = null;

/** The body of the view of variable `pv` of run `key`, against baseline variable `bv`. */
class VariableView {
  constructor(key, pv, bv, status) {
    Object.assign(this, { key, pv, bv, status });
    this.kind = kindOf(pv);
    this.product = MAIN_PRODUCT[this.kind];
    const p = (this.p = pv.products[this.product]);
    this.times = p.time_index ? p.time_index.length : pv.coords.time.values.length;
    this.nl = p.z_index ? p.z_index.length : 0;
    this.ncol = this.kind === "columns" ? p.shape[0] : 0;
    // A view without a field to color: a time series, or the time series of a column.
    this.flat = this.kind === "series" || (this.kind === "columns" && p.dims.length === 2);
    this.isMap = this.kind.startsWith("map");
    const bp = bv?.products.maps;
    this.baseMaps = bp && bp.shape.join() === p.shape?.join() ? bv : null;
    this.drawSeq = 0;
    this.shownAuto = null;
    const ui = state.ui;
    if (ui.si === null || ui.si >= this.times) ui.si = this.times - 1;
    if (ui.li >= this.nl) ui.li = 0;
    if (ui.col >= this.ncol) ui.col = 0;
  }

  render() {
    shown = this;
    $("varbody").classList.remove("stale");
    $("varbody").innerHTML = this.html();
    this.bind();
    this.draw();
  }

  html() {
    const { pv, bv, kind, p, nl, ncol, times, flat, isMap } = this;
    const ui = state.ui;
    const { scale, map } = state.view;
    const nt = pv.coords.time.values.length;
    const shape = pv.meta.dims.map((d, i) => (d === "time" ? `${nt} output ${nt === 1 ? "time" : "times"}` : `${pv.meta.size[i]} ${DIM_NAMES[d] || d}`));
    const geo = isMap && p.dims[0] === "lon" && p.dims[1] === "lat";
    const levels = nl
      ? `<label class="pick level">Level <input id="level" type="range" min="0" max="${nl - 1}" step="1" value="${ui.li}" list="level-stops"><output id="levelval"></output></label>
         <datalist id="level-stops">${p.z_index.map((_, i) => `<option value="${i}"></option>`).join("")}</datalist>`
      : "";
    const projection = geo
      ? `<label class="pick">Projection <select id="projection">${PROJECTIONS.map(([v, t]) => `<option value="${esc(v)}" ${v === ui.projection ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`
      : "";
    const columns = ncol
      ? `<label class="pick">Column <select id="column">${columnLabels(pv).map((t, i) => `<option value="${i}" ${i === ui.col ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`
      : "";
    const zdim = verticalDim(pv.meta);
    const zlabel = zdim && pv.coords[zdim] ? heightAxis(pv.coords[zdim].values, pv.coords[zdim].units).label : "height";
    const scales = `
      <span class="pick">Values ${segmented("values", [["linear", "Linear"], ["log", "Log"]], scale.values)}</span>
      ${zdim ? `<span class="pick">${zlabel === "pressure" ? "Pressure" : "Height"} ${segmented("vertical", [["linear", "Linear"], ["log", "Log"]], scale.vertical)}</span>` : ""}
      ${isMap ? `<label class="check inline"><input type="checkbox" id="mapgrid" ${map.grid ? "checked" : ""}> Grid</label>` : ""}
      ${isMap && p.dims[0] === "lon" ? `<label class="check inline"><input type="checkbox" id="mapcoast" ${map.coastlines ? "checked" : ""}> Coastlines</label>` : ""}`;
    // Colors apply where a figure colors a field: maps, sections and height against time.
    const colored = isMap || kind === "section" || kind === "profile" || (kind === "columns" && !flat);
    const colors = colored
      ? `<label class="pick">Colors <select id="cmap"></select></label>
        <label class="check inline"><input type="checkbox" id="creverse" ${ui.reverse ? "checked" : ""}> Reverse</label>
        <label class="pick">Min <input id="cmin" class="bound" type="text" inputmode="decimal" autocomplete="off" spellcheck="false"></label>
        <label class="pick">Max <input id="cmax" class="bound" type="text" inputmode="decimal" autocomplete="off" spellcheck="false"></label>
        <button type="button" id="cauto" class="small">Auto</button>`
      : "";
    const hint = `Select a point on the map to see its ${kind === "map3d" ? "vertical profile here and its time series below" : "time series here"}.`;
    const panels = PANELS[kind]
      .map((x) =>
        x === "hint"
          ? `<div class="plotbox hintbox" id="box-hint"><p>${hint}</p></div>`
          : `<figure class="plotbox" id="box-${x}" ${"de".includes(x) ? "hidden" : ""}><figcaption id="cap-${x}"></figcaption><div id="plot-${x}" class="plot"></div></figure>`,
      )
      .join("");
    return `
    <p class="n">${esc(pv.id)} · ${esc(shape.join(", "))}</p>
    <p>This build: ${stat(pv.meta.stats)}${bv ? `<br>Baseline: ${stat(bv.meta.stats)}` : ""}</p>
    <p class="cmp ${esc(this.status)}">${comparison(pv, bv, this.product, this.status)}</p>
    ${checksLine(pv, bv)}
    <div class="controls">
      ${!flat ? segmented("mode", [["pr", "This build"], ["base", "Baseline"], ["diff", "Difference"]], ui.mode) : ""}
      ${levels}
      ${projection}
      ${columns}
      ${!flat && times > 1 ? `<label class="time pick">Time <input id="time" type="range" min="0" max="${times - 1}" value="${ui.si}"><output id="timeval"></output></label>` : ""}
    </div>
    <div class="controls">${scales}</div>
    ${colors ? `<div class="controls">${colors}</div>` : ""}
    ${isMap && bv ? `<p id="mapcmp" class="n"></p>` : ""}
    <div class="plots ${kind}${isMap ? " grid2" : ""}">${panels}</div>
    ${isMap ? `<p class="n"><button type="button" id="probeclear" class="linkbtn" hidden>Clear the selected point</button></p>` : ""}`;
  }

  bind() {
    const body = $("varbody");
    const ui = state.ui;
    const view = state.view;
    const redraw = () => this.draw();
    body.querySelectorAll("[data-mode]").forEach((b) =>
      b.addEventListener("click", () => {
        ui.mode = b.dataset.mode;
        press(body, "mode", ui.mode);
        this.drawColorControls(null);
        redraw();
      }),
    );
    $("level")?.addEventListener("input", (e) => ((ui.li = Number(e.target.value)), redraw()));
    $("column")?.addEventListener("change", (e) => ((ui.col = Number(e.target.value)), redraw()));
    $("time")?.addEventListener("input", (e) => ((ui.si = Number(e.target.value)), redraw()));
    $("projection")?.addEventListener("change", (e) => {
      ui.projection = e.target.value;
      stored("projection", e.target.value);
      redraw();
    });
    for (const name of ["values", "vertical"]) {
      body.querySelectorAll(`[data-${name}]`).forEach((b) =>
        b.addEventListener("click", () => {
          view.scale[name] = b.dataset[name];
          stored(`scale.${name}`, b.dataset[name]);
          press(body, name, b.dataset[name]);
          redraw();
        }),
      );
    }
    this.drawColorControls(null);
    $("cmap")?.addEventListener("change", (e) => {
      const name = this.isDiff ? "dmap" : "cmap";
      ui[name] = e.target.value;
      stored(name, e.target.value);
      redraw();
    });
    $("creverse")?.addEventListener("change", (e) => {
      ui.reverse = e.target.checked;
      stored("reverse", e.target.checked ? "on" : "off");
      redraw();
    });
    for (const [id, end] of [["cmin", 0], ["cmax", 1]]) {
      $(id)?.addEventListener("change", (e) => {
        const text = e.target.value.trim();
        const v = text === "" ? null : Number(text);
        const bad = v !== null && !Number.isFinite(v);
        e.target.classList.toggle("bad", bad);
        if (bad) return;
        ui.bounds[this.isDiff ? "diff" : "field"][end] = v;
        redraw();
      });
    }
    $("cauto")?.addEventListener("click", () => {
      ui.bounds[this.isDiff ? "diff" : "field"] = [null, null];
      $("cmin").classList.remove("bad");
      $("cmax").classList.remove("bad");
      redraw();
    });
    for (const [id, option] of [["mapcoast", "coastlines"], ["mapgrid", "grid"]]) {
      $(id)?.addEventListener("change", (e) => {
        view.map[option] = e.target.checked;
        stored(option, e.target.checked ? "on" : "off");
        redraw();
      });
    }
    $("probeclear")?.addEventListener("click", () => {
      state.run.probe = null;
      redraw();
    });
  }

  /** Whether the view shows the difference, whose colors are set apart from those of a field. */
  get isDiff() {
    return state.ui.mode === "diff";
  }

  /**
   * The color controls for the mode on screen: the colormaps of a field or of a difference, and
   * the bounds set by hand, with the automatic range `auto` as their placeholder.
   */
  drawColorControls(auto) {
    if (!$("cmap")) return;
    const ui = state.ui;
    const names = Object.keys(this.isDiff ? DIVERGING : SEQUENTIAL);
    const current = this.isDiff ? ui.dmap : ui.cmap;
    $("cmap").innerHTML = names.map((n) => `<option value="${n}" ${n === current ? "selected" : ""}>${esc(COLORMAP_NAMES[n] || n)}</option>`).join("");
    const [lo, hi] = ui.bounds[this.isDiff ? "diff" : "field"];
    $("cmin").value = lo === null ? "" : String(lo);
    $("cmax").value = hi === null ? "" : String(hi);
    if (auto) {
      $("cmin").placeholder = fmt(auto[0]);
      $("cmax").placeholder = fmt(auto[1]);
    }
  }

  /**
   * The key under which Plotly keeps the zoom, pan and globe rotation of panel `x` between
   * redraws: a map keeps them while only the mode, the time, the level or the variable on the
   * same grid changes; a line plot keeps them for its variable, and for its level, column or
   * point.
   */
  revision(x) {
    const { key, pv, p, kind } = this;
    const { ui, run, view } = state;
    const grid = p.shape ? p.shape.slice(0, 2).join("x") : "";
    const pt = run.probe ? `${run.probe.i},${run.probe.j}` : "";
    const sc = `${view.scale.values}:${view.scale.vertical}`;
    if (this.isMap && x === "a") return `map:${key}:${grid}:${ui.projection}`;
    if (kind === "map3d" && x === "b") return `zonal:${key}:${grid}:${view.scale.vertical}`;
    if (kind === "map3d" && x === "c") return `level:${pv.id}:${ui.li}:${sc}`;
    if (x === "d") return `profile:${pv.id}:${pt}:${sc}`;
    if (x === "e") return `point:${pv.id}:${pt}:${ui.li}:${sc}`;
    if (kind === "columns") return `${x}:${pv.id}:${ui.col}:${sc}`;
    return `${x}:${pv.id}:${sc}`;
  }

  /** Whether this view is on screen and shows the variable that the address names. */
  get current() {
    return this === shown && state.run.key === this.key && state.run.id === this.pv.id;
  }

  /** Draw figure `fig` in panel `x`, or hide the panel for a null figure or { hide: true }. */
  show(x, fig) {
    if (!this.current) return;
    const box = $(`box-${x}`);
    const el = $(`plot-${x}`);
    if (!box) {
      if (fig) console.error(`no panel ${x} for a variable of kind ${this.kind}`);
      return;
    }
    if (!fig || fig.hide) {
      box.hidden = true;
      if (window.Plotly) Plotly.purge(el);
      return;
    }
    box.hidden = false;
    $(`cap-${x}`).textContent = fig.caption || "";
    // The automatic color range of the first colored panel goes into the bounds as a hint.
    if (fig.auto && !this.shownAuto) {
      this.shownAuto = fig.auto;
      this.drawColorControls(fig.auto);
    }
    if (fig.empty || !window.Plotly) {
      if (window.Plotly) Plotly.purge(el);
      el.innerHTML = note(fig.empty || "The plotting library did not load.");
      return;
    }
    if (el.firstChild && el.firstChild.classList?.contains("note")) el.innerHTML = "";
    Plotly.react(el, fig.data, { ...fig.layout, uirevision: this.revision(x) }, PLOT);
  }

  async draw() {
    try {
      await this.drawPanels();
    } catch (e) {
      console.error(e);
      this.show("a", { empty: `This view failed to draw: ${e.message}` });
    }
  }

  async drawPanels() {
    const { key, pv, bv, kind, p, nl, flat } = this;
    const opts = figureOpts();
    const { mode, li, si } = state.ui;
    this.shownAuto = null;
    const tAxis = timeAxis(pv.coords.time.values);
    const tIndex = p.time_index ? p.time_index[si] : si;
    if ($("timeval")) $("timeval").textContent = `${fmt(tAxis.values[tIndex])} ${tAxis.unit}`;
    if (nl && $("levelval")) {
      const zc = pv.coords[p.dims[2]];
      const z = heightAxis(zc.values, zc.units);
      $("levelval").textContent = `${fmt(z.values[p.z_index[li]])} ${z.unit}, level ${li + 1} of ${nl}`;
    }
    const showAll = (figs) => figs.forEach((f, i) => this.show("abc"[i], f));
    if (kind === "series") return this.show("a", F.seriesFigure(pv, bv, { heading: "Mean over the domain" }, opts));
    if (kind === "profile") return showAll([F.timeHeightFigure(pv, bv, mode, opts), F.profileFigure(pv, bv, tIndex, opts)]);
    if (kind === "columns") {
      const cv = columnView(pv, state.ui.col);
      const cpb = bv?.products.columns;
      const cb = cpb && cpb.shape.join() === p.shape.join() ? columnView(bv, state.ui.col) : null;
      const figs = flat ? [F.seriesFigure(cv, cb, { heading: "This column" }, opts)] : [F.timeHeightFigure(cv, cb, mode, opts), F.profileFigure(cv, cb, si, opts)];
      return ["a", "b", "c"].forEach((x, i) => this.show(x, figs[i]));
    }
    if (kind === "section") return showAll([F.sectionFigure(pv, bv, mode, si, opts), F.seriesFigure(pv, bv, { heading: "Mean over the domain" }, opts)]);

    // Maps: the figures that need no map first, then the map once its time has arrived.
    if (kind === "map3d") {
      const zp = pv.products.zonal;
      const zt = zp.time_index.reduce((best, k, i) => (Math.abs(k - tIndex) < Math.abs(zp.time_index[best] - tIndex) ? i : best), 0);
      this.show("b", F.zonalFigure(pv, bv, mode, zt, opts));
      this.show("c", F.seriesFigure(pv, bv, { zIndex: p.z_index[li], heading: "Area-weighted mean at this level" }, opts));
    } else {
      this.show("c", F.seriesFigure(pv, bv, { heading: "Area-weighted mean" }, opts));
    }
    const seq = ++this.drawSeq;
    let a, b;
    try {
      [a, b] = await Promise.all([store.loadMaps(key, false, pv, si), this.baseMaps ? store.loadMaps(key, true, this.baseMaps, si).catch(() => null) : null]);
    } catch (e) {
      if (seq !== this.drawSeq || !this.current) return;
      return this.show("a", { empty: explain(e) });
    }
    if (seq !== this.drawSeq || !this.current) return;
    const planes = { pr: planeOf(a, p, li), base: b ? planeOf(b, this.baseMaps.products.maps, li) : null };
    const [nx, ny] = p.shape;
    const sel = state.run.probe;
    const probe = sel && sel.nx === nx && sel.ny === ny ? sel : null;
    this.show("a", F.mapFigure(pv, bv, mode, li, si, planes, state.ui.projection, probe, opts));
    this.bindProbe(nx, ny);
    if (probe) this.drawProbe(probe, a, b, seq, opts);
    else ["d", "e"].forEach((x) => this.show(x, null));
    if ($("probeclear")) $("probeclear").hidden = !probe;
    // The hint stands where the first panel of the probe goes, until a point is selected.
    if ($("box-hint")) $("box-hint").hidden = Boolean(probe);
    if ($("mapcmp")) $("mapcmp").textContent = this.mapComparison(planes);
    setTimeout(() => seq === this.drawSeq && this.current && store.prefetchMaps(key, pv, this.baseMaps, si), 150);
  }

  /** A sentence on how the map on screen compares with the baseline's. */
  mapComparison(planes) {
    const d = planes.base ? diffstats(planes.pr, planes.base) : null;
    if (!d) return "The baseline has no map here.";
    if (same(planes.pr, planes.base)) return "On this map the two builds agree.";
    const rel = d.scale > 0 ? ` (${fmt((100 * d.maxabs) / d.scale)} % of the largest baseline value on the map)` : "";
    return `On this map: largest difference ${fmt(d.maxabs)} ${prettyUnits(this.pv.meta.units)}${rel}, root mean square ${fmt(d.rms)}.`;
  }

  /**
   * A click on the map selects a point; the selection stays while the variable changes, as long
   * as the grid is the same.
   */
  bindProbe(nx, ny) {
    const el = $("plot-a");
    if (!el.removeAllListeners) return;
    el.removeAllListeners("plotly_click");
    el.on("plotly_click", (ev) => {
      const pt = ev.points?.[0];
      if (!pt || pt.curveNumber !== 0) return;
      let i, j;
      if (pt.location !== undefined) {
        const k = Number(pt.location);
        [i, j] = [k % nx, Math.floor(k / nx)];
      } else if (Array.isArray(pt.pointNumber)) {
        [j, i] = pt.pointNumber;
      } else return;
      state.run.probe = { i, j, nx, ny };
      this.draw();
    });
  }

  /**
   * The profile (of a 3-D field) and the time series at the selected point, from the maps of the
   * time on screen (`a`, `b`) and of every other time.
   */
  async drawProbe({ i, j }, a, b, seq, opts) {
    const { key, pv, p, kind, baseMaps } = this;
    const [nx, ny] = p.shape;
    const { li, si } = state.ui;
    const x0 = pv.coords[p.dims[0]].values[i];
    const y0 = pv.coords[p.dims[1]].values[j];
    const where = p.dims[0] === "lon" ? `${deg(y0, "N", "S")}, ${deg(x0, "E", "W")}` : `${p.dims[0]} ${fmt(x0)}, ${p.dims[1]} ${fmt(y0)}`;
    const tAxis = timeAxis(pv.coords.time.values);
    const when = `${fmt(tAxis.values[p.time_index[si]])} ${tAxis.unit}`;
    const q = quantity(pv);
    if (kind === "map3d") {
      const nz = p.shape[2];
      const zc = pv.coords[p.dims[2]];
      const z = heightAxis(zc.values, zc.units);
      const column = (block) => Array.from({ length: nz }, (_, l) => finiteOrNull(block[i + nx * (j + ny * l)]));
      const series = [{ name: "this build", x: z.values, y: column(a) }];
      if (b) series.push({ name: "baseline", x: z.values, y: column(b) });
      const vertical = { title: { text: `${z.label} (${z.unit})`, standoff: 8 }, ...(z.reversed ? { autorange: "reversed" } : {}) };
      this.show("d", F.probeFigure({ series, quantity: q, caption: `Profile at ${where}, ${when}`, vertical }, opts));
    } else this.show("d", null);
    // The time series needs the maps of every time; they come from the cache or one request each.
    const times = p.time_index.map((k) => pv.coords.time.values[k] / tAxis.factor);
    const all = (baseline, v) => Promise.all(p.time_index.map((_, s) => store.loadMaps(key, baseline, v, s)));
    let as, bs;
    try {
      [as, bs] = await Promise.all([all(false, pv), baseMaps ? all(true, baseMaps).catch(() => null) : null]);
    } catch (e) {
      if (seq !== this.drawSeq || !this.current) return;
      return this.show("e", { empty: explain(e) });
    }
    if (seq !== this.drawSeq || !this.current) return;
    const at = (block) => finiteOrNull(block[i + nx * (j + ny * (p.dims.length === 4 ? li : 0))]);
    const series = [{ name: "this build", x: times, y: as.map(at) }];
    if (bs) series.push({ name: "baseline", x: times, y: bs.map(at) });
    const level = p.dims.length === 4 ? `, ${$("levelval")?.textContent.split(",")[0] ?? ""}` : "";
    this.show("e", F.probeFigure({ series, axis: `time (${tAxis.unit})`, quantity: q, caption: `Time series at ${where}${level}` }, opts));
  }
}
