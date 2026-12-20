// The view of one variable: its description and comparison with the baseline, the controls, and
// its figures, which depend on its kind (see kinds.js). A map view also probes the point that the
// reader selects on the map, with its profile and its time series. The Display panel is in
// display.js, the sentences in sentences.js, and the panels of the figures in plots.js.

import { $, esc, note, segmented, press, purgePlots } from "./dom.js";
import { explain } from "./net.js";
import { prettyUnits, timeAxis, heightAxis, count, whenText } from "./format.js";
import { nearestIndex } from "./kernels.js";
import { planeOf, sameShape } from "./blob.js";
import { kindOf, MAIN_PRODUCT, PANELS, DIM_NAMES, columnView, columnLabels, verticalDim } from "./kinds.js";
import { worst } from "./compare.js";
import { variantLabel } from "./catalog.js";
import { withPressure } from "./pressure.js";
import * as F from "./figures.js";
import { mapFigure } from "./maps.js";
import { statsText, comparison, checksText, mapComparison, widestMapComparison } from "./sentences.js";
import { holdCaptions, showPanel, onPick, cellOf } from "./plots.js";
import { Display, pressClosedPanel } from "./display.js";
import { settings } from "./settings.js";
import { state, store } from "./state.js";

// The controls of the view, which stay while the reader moves between variables: what the figures
// show ("pr" this build, "base" the baseline or "diff" their difference), the level, the stored
// time and the column, and the simulation and variable whose time they hold.
const controls = { mode: "pr", li: 0, si: null, col: 0, view: null };

/**
 * Color bounds set by hand for one variable, none to begin with.
 *
 * They hold one pair for each figure with a color scale, "a" the map or the main figure and "b"
 * the zonal mean, for a field and for a difference, as [min, max] with null where automatic.
 */
const freshBounds = () => ({ a: { field: [null, null], diff: [null, null] }, b: { field: [null, null], diff: [null, null] } });

// The color bounds set by hand, by variable id, kept while the page is open.
let bounds = {};

/** The state of the views that a refresh of access keeps (see access.js), as JSON. */
export const viewSnapshot = () => ({ controls, bounds });

/** Restore the state of the views from `snapshot` (see viewSnapshot). */
export function restoreView(snapshot) {
  if (!snapshot) return;
  Object.assign(controls, snapshot.controls);
  bounds = snapshot.bounds ?? {};
}

// The view on screen. A view that a newer one replaced can still be loading, and must not draw.
let shown = null;

/** Draw the figures of the variable on screen again, as when the theme changes or the coastlines arrive. */
export function redrawFigures() {
  if (shown?.current) shown.draw();
}

/**
 * Show variant `entry` ({ family, member, variant } of the catalog) of the simulation on screen.
 *
 * Its header, with the choice of member and variant, appears at once, and its figures once its
 * data load.
 */
export async function renderVariable(entry) {
  const { family, member, variant } = entry;
  // Each variable of each simulation opens at its last output time, where differences have had
  // the longest to grow; the simulations differ in their output times.
  const key = state.run.key;
  if (controls.view !== `${key}/${variant.id}`) {
    controls.si = null;
    controls.view = `${key}/${variant.id}`;
  }
  const panel = $("varpanel");
  const members = family.members;
  const mi = members.indexOf(member);
  let memberControl = "";
  if (members.length >= 2 && members.length <= 4) {
    memberControl = segmented("member", members.map((m, i) => [String(i), m.label, worst(m.variants)]), String(mi), members[0].process !== null ? "Process" : "Part");
  } else if (members.length > 4) {
    const options = members.map((m, i) => `<option value="${i}" ${i === mi ? "selected" : ""}>${esc(m.label)}${worst(m.variants) === "differs" ? " (differs)" : ""}</option>`);
    memberControl = `<label class="pick">${members[0].process !== null ? "Process" : "Part"} <select id="member">${options.join("")}</select></label>`;
  }
  const variantControl =
    member.variants.length < 2
      ? `<span class="n">${esc(variantLabel(variant))}</span>`
      : segmented("variant", member.variants.map((v) => [v.id, variantLabel(v), v.status]), variant.id, "Output");
  // The body of the previous variable stays, dimmed, until this one has loaded.
  if (!$("varbody")) panel.innerHTML = `<div class="varhead" id="varhead"></div><div id="varbody">${note(`Loading ${variant.id}…`)}</div>`;
  $("varhead").innerHTML = `
      <h3>${esc(family.name)} <span class="n">${esc(prettyUnits(variant.meta.units))}</span></h3>
      ${memberControl}${variantControl}`;
  $("varbody").classList.add("stale");
  panel.querySelectorAll("[data-member]").forEach((b) => b.addEventListener("click", () => switchMember(family, Number(b.dataset.member), variant)));
  $("member")?.addEventListener("change", (e) => switchMember(family, Number(e.target.value), variant));
  panel.querySelectorAll("[data-variant]").forEach((b) => b.addEventListener("click", () => (location.hash = `${key}/${b.dataset.variant}`)));

  // The mean pressure of the run, where it writes pfull, can stand in for the height of the levels.
  const zdim = verticalDim(variant.meta);
  const profile = zdim === "z" || zdim === "z_reference" ? store.meanPressure(key, zdim).catch(() => null) : null;
  let pv, bv, pressure;
  try {
    [pv, bv, pressure] = await Promise.all([store.loadVariable(key, false, variant.id), state.run.base ? store.loadVariable(key, true, variant.id).catch(() => null) : null, profile]);
  } catch (e) {
    if (state.run.key !== key || state.run.id !== variant.id) return;
    $("varbody").classList.remove("stale");
    purgePlots($("varbody"));
    holdCaptions(null);
    $("varbody").innerHTML = note(explain(e));
    return;
  }
  if (state.run.key !== key || state.run.id !== variant.id) return;
  new VariableView(key, pv, bv, variant, pressure).render();
}

/** Switch to member `i`, keeping the reduction, the period and the levels of `from` where that member has them. */
function switchMember(family, i, from) {
  const m = family.members[i];
  const like = (x) => x.reduction === from.reduction && x.period === from.period;
  const v = m.variants.find((x) => like(x) && x.coordinates === from.coordinates) || m.variants.find(like) || m.variants[0];
  location.hash = `${state.run.key}/${v.id}`;
}

/**
 * The body of the view of variable `pv` of run `key`, against baseline variable `bv`.
 *
 * `variant` is the entry of the variable in the catalog, with its status and problem against the
 * baseline (see compare.cellInfo), and `pressure` the mean pressure of the run (see
 * pressure.meanPressure), or null.
 */
class VariableView {
  constructor(key, pv, bv, variant, pressure) {
    Object.assign(this, { key, pv, bv, pressure, status: variant.status, problem: variant.problem });
    // The variables as packed; pv and bv are them on the vertical coordinate on screen (see useVertical).
    this.packed = { pv, bv };
    state.view.preview = {};
    this.kind = kindOf(pv);
    this.product = MAIN_PRODUCT[this.kind];
    const p = (this.p = pv.products[this.product]);
    this.times = p.time_index ? p.time_index.length : pv.coords.time.values.length;
    this.nl = p.z_index ? p.z_index.length : 0;
    this.ncol = this.kind === "columns" ? p.shape[0] : 0;
    // A view without a field to color: a time series, or the time series of a column. Every
    // other view colors a field in its main figure.
    this.flat = this.kind === "series" || (this.kind === "columns" && p.dims.length === 2);
    this.colored = !this.flat;
    this.isMap = this.kind.startsWith("map");
    const bp = bv?.products.maps;
    this.baseShaped = sameShape(bp, p);
    this.drawSeq = 0;
    // The automatic color range of each figure on screen, the hint of its range inputs.
    this.autos = {};
    this.zdim = verticalDim(pv.meta);
    this.offersPressure = Boolean(pressure) && (this.zdim === "z" || this.zdim === "z_reference");
    // Whether a figure of the view steps through times or heights, so that its range can be held.
    this.holds = (this.isMap || this.kind === "profile" || this.kind === "section" || (this.kind === "columns" && !this.flat)) && (this.times > 1 || this.nl > 1);
    this.ranged = this.kind === "map3d" ? ["a", "b"] : this.colored ? ["a"] : [];
    if (controls.si === null || controls.si >= this.times) controls.si = this.times - 1;
    if (controls.li >= this.nl) controls.li = 0;
    if (controls.col >= this.ncol) controls.col = 0;
    this.display = new Display(this);
  }

  /** The baseline variable whose maps have the grid of this build's, or null. */
  get baseMaps() {
    return this.baseShaped ? this.bv : null;
  }

  /** The color bounds set by hand of this variable (see freshBounds). */
  get bounds() {
    return (bounds[this.packed.pv.id] ??= freshBounds());
  }

  /** Return the color bounds of every variable to automatic. */
  clearBounds() {
    bounds = {};
  }

  /** The vertical scale in effect: the reader's choice, linear height where the mean pressure is not offered. */
  vertical() {
    return settings.vertical === "pressure" && !this.offersPressure ? "linear" : settings.vertical;
  }

  /** The options of the figures of panel `x` (see style.figureOptions), from the settings and this view. */
  opts(x = "a") {
    const vertical = this.vertical();
    const b = this.bounds[x] || this.bounds.a;
    const { dark, coast, preview } = state.view;
    return {
      dark,
      scale: { values: settings.values, vertical: vertical === "pressure" ? "log" : vertical },
      map: { grid: settings.grid, coastlines: settings.coastlines, coast },
      hold: settings.hold,
      colormap: { field: preview.cmap ?? settings.cmap, diff: preview.dmap ?? settings.dmap, reverse: settings.reverse, fieldBounds: b.field, diffBounds: b.diff },
    };
  }

  /** Set pv and bv to the packed variables, on the mean pressure of the run where it is in effect. */
  useVertical() {
    const { pv, bv } = this.packed;
    const on = this.vertical() === "pressure";
    this.pv = on ? withPressure(pv, this.zdim, this.pressure) : pv;
    this.bv = on ? withPressure(bv, this.zdim, this.pressure) : bv;
  }

  render() {
    shown = this;
    $("varbody").classList.remove("stale");
    purgePlots($("varbody"));
    $("varbody").innerHTML = this.html();
    holdCaptions($("varbody"));
    this.bind();
    this.draw();
  }

  html() {
    const { pv, bv, kind, p, nl, ncol, times, flat, isMap } = this;
    const nt = pv.coords.time.values.length;
    const shape = pv.meta.dims.map((d, i) => (d === "time" ? count(nt, "output time") : count(pv.meta.size[i], DIM_NAMES[d] || d)));
    const levels = nl
      ? `<label class="pick level">Level <input id="level" type="range" min="0" max="${nl - 1}" step="1" value="${controls.li}" list="level-stops"><output id="levelval"></output></label>
         <datalist id="level-stops">${p.z_index.map((_, i) => `<option value="${i}"></option>`).join("")}</datalist>`
      : "";
    const columns = ncol
      ? `<label class="pick">Column <select id="column">${columnLabels(pv).map((t, i) => `<option value="${i}" ${i === controls.col ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`
      : "";
    const time = !flat && times > 1 ? `<label class="pick time">Time <input id="time" type="range" min="0" max="${times - 1}" value="${controls.si}"><output id="timeval"></output></label>` : "";
    const hint = `Select a point on the map to see its ${kind === "map3d" ? "vertical profile here and its time series below" : "time series here"}.`;
    // The map's caption also compares it with the baseline's map, and the caption of the first
    // panel of a selected point holds the button that clears the point.
    const mapcmp = isMap && bv && this.status !== "same" ? `<span id="mapcmp" class="mapcmp"></span>` : "";
    const pointFirst = kind === "map3d" ? "d" : "e";
    const clear = `<button type="button" id="probeclear" class="linkbtn" hidden>Clear the selected point</button>`;
    const panels = PANELS[kind]
      .map((x) =>
        x === "hint"
          ? `<div class="plotbox hintbox" id="box-hint"><p>${hint}</p></div>`
          : `<figure class="plotbox" id="box-${x}" ${"de".includes(x) ? "hidden" : ""}><figcaption><div class="capin"><div class="capline"><span id="cap-${x}"></span>${x === "a" ? mapcmp : ""}${isMap && x === pointFirst ? clear : ""}</div><div class="capsize" id="size-${x}" aria-hidden="true"></div></div></figcaption><div id="plot-${x}" class="plot"></div><p class="plotnote" id="note-${x}" hidden></p></figure>`,
      )
      .join("");
    // A view without a choice of build, level or time has the Display button beside its header.
    const toolbar = `
    <div class="toolwrap${flat ? " solo" : ""}" id="toolwrap">
      <div class="toolbar" role="group" aria-label="Controls of the figures">
        ${!flat && bv ? segmented("mode", [["pr", "This build"], ["base", "Baseline"], ["diff", "Difference"]], controls.mode, "What the figures show") : ""}
        ${levels}${columns}${time}
        ${this.display.html()}
      </div>
      <div class="resets" id="resets"></div>
    </div>`;
    const checks = checksText(pv, bv);
    return `
    ${flat ? toolbar : ""}
    <p class="cmp ${esc(this.status)}">${esc(comparison(pv, bv, this.product, this.status, store.base ? store.baseKey : null))}</p>
    ${checks ? `<p class="checks ${this.problem === "new" ? "new" : ""}">${esc(checks)}</p>` : ""}
    <p class="n facts" id="facts">${esc(pv.id)} · ${esc(shape.join(", "))} · ${esc(statsText(pv, bv))}</p>
    ${flat ? "" : toolbar}
    <div class="plots ${kind}${isMap ? " grid2" : ""}">${panels}</div>`;
  }

  /** The name of the vertical coordinate of the variable as packed: height or pressure. */
  zname() {
    const zc = this.packed.pv.coords[this.zdim];
    return zc && heightAxis(zc).kind === "pressure" ? "pressure" : "height";
  }

  bind() {
    const body = $("varbody");
    const redraw = () => this.draw();
    body.querySelectorAll("[data-mode]").forEach((b) =>
      b.addEventListener("click", () => {
        controls.mode = b.dataset.mode;
        press(body, "mode", controls.mode);
        this.display.colormapMenu();
        this.display.rangeInputs();
        this.display.drawResets();
        redraw();
      }),
    );
    $("level")?.addEventListener("input", (e) => ((controls.li = Number(e.target.value)), redraw()));
    $("column")?.addEventListener("change", (e) => ((controls.col = Number(e.target.value)), redraw()));
    $("time")?.addEventListener("input", (e) => ((controls.si = Number(e.target.value)), redraw()));
    $("probeclear")?.addEventListener("click", () => {
      state.run.probe = null;
      redraw();
    });
    this.display.bind();
  }

  /**
   * What the figures show: this build, the baseline or the difference.
   *
   * Without a baseline, the figures always show this build.
   */
  get mode() {
    return this.bv ? controls.mode : "pr";
  }

  /** Whether the view shows the difference, whose colors are set apart from those of a field. */
  get isDiff() {
    return this.mode === "diff";
  }

  /** Move to the level of the map nearest to height `y`, in the units of the zonal mean's axis. */
  pickLevel(y) {
    const best = nearestIndex(F.mapLevels(this.pv).z.values, y, this.p.z_index);
    if (best === controls.li) return;
    controls.li = best;
    $("level").value = best;
    this.draw();
  }

  /** Move to the output time of the maps nearest to time `x`, in the units of the time axis. */
  pickTime(x) {
    const t = timeAxis(this.pv.coords.time.values).values;
    const best = nearestIndex(t, x, this.p.time_index || t.map((_, i) => i));
    if (best === controls.si || !$("time")) return;
    controls.si = best;
    $("time").value = best;
    this.draw();
  }

  /**
   * The key under which Plotly keeps the zoom, pan and globe rotation of panel `x`.
   *
   * Between redraws of one variable, a map keeps them while only the mode, the time or the level
   * changes; a line plot keeps them for its level, column or point. A new variable starts with new
   * figures, which take the zoom of the variable before only where the reader keeps the zoom.
   */
  revision(x) {
    const { key, pv, p, kind } = this;
    const grid = p.shape ? p.shape.slice(0, 2).join("x") : "";
    const pt = state.run.probe ? `${state.run.probe.i},${state.run.probe.j}` : "";
    const sc = `${settings.values}:${this.vertical()}`;
    // A projection previewed from the menu keeps the revision of the one chosen, so that looking
    // through the menu keeps the zoom and the rotation of the map.
    if (this.isMap && x === "a") return `map:${key}:${grid}:${settings.projection}`;
    if (kind === "map3d" && x === "b") return `zonal:${key}:${grid}:${this.vertical()}`;
    if (kind === "map3d" && x === "c") return `level:${pv.id}:${controls.li}:${sc}`;
    if (x === "d") return `profile:${pv.id}:${pt}:${sc}`;
    if (x === "e") return `point:${pv.id}:${pt}:${controls.li}:${sc}`;
    if (kind === "columns") return `${x}:${pv.id}:${controls.col}:${sc}`;
    return `${x}:${pv.id}:${sc}`;
  }

  /** Whether this view is on screen and shows the variable that the address names. */
  get current() {
    return this === shown && state.run.key === this.key && state.run.id === this.packed.pv.id;
  }

  /** Draw figure `fig` in panel `x`, or hide the panel for a null figure or { hide: true } (see plots.showPanel). */
  show(x, fig) {
    if (!this.current) return;
    const byHand = fig && !fig.empty && this.ranged.includes(x) && this.display.handSet(x);
    const extra = x === "a" && $("mapcmp") ? ` · ${widestMapComparison(this.pv, this.bv)}` : "";
    showPanel(x, fig, { revision: this.revision(x), keepZoom: settings.keepZoom, suffix: byHand ? "; color range set by hand" : "", extra });
    if (fig?.auto) {
      this.autos[x] = fig.auto;
      this.display.rangeHint(x);
    }
  }

  async draw() {
    try {
      this.useVertical();
      await this.drawPanels();
    } catch (e) {
      console.error(e);
      this.show("a", { empty: `This view failed to draw: ${e.message}` });
    }
  }

  async drawPanels() {
    // A view that a newer one replaced writes nothing into the elements of the new one.
    if (!this.current) return;
    const { key, pv, bv, kind, p, flat } = this;
    const opts = this.opts("a");
    const { li, si } = controls;
    const mode = this.mode;
    this.autos = {};
    for (const x of this.ranged) this.display.rangeHint(x);
    const tAxis = timeAxis(pv.coords.time.values);
    const tIndex = p.time_index ? p.time_index[si] : si;
    if ($("timeval")) {
      $("timeval").textContent = whenText(pv.coords.time, tIndex, pv.meta.reduction, "bare");
      $("time").setAttribute("aria-valuetext", $("timeval").textContent);
    }
    const levels = this.isMap ? F.mapLevels(pv) : null;
    if (levels && $("levelval")) {
      $("levelval").textContent = `${levels.labels[li]}, ${li + 1} of ${this.nl}`;
      $("level").setAttribute("aria-valuetext", `${levels.labels[li]}, level ${li + 1} of ${this.nl}`);
    }
    const showAll = (figs) => figs.forEach((f, i) => this.show("abc"[i], f));
    if (kind === "series") return this.show("a", F.seriesFigure(pv, bv, { heading: "Mean over the domain" }, opts));
    if (kind === "profile") return showAll([F.timeHeightFigure(pv, bv, mode, opts), F.profileFigure(pv, bv, tIndex, mode, opts)]);
    if (kind === "columns") {
      const cv = columnView(pv, controls.col);
      const cpb = bv?.products.columns;
      const cb = sameShape(cpb, p) ? columnView(bv, controls.col) : null;
      return showAll(flat ? [F.seriesFigure(cv, cb, { heading: "This column" }, opts), null, null] : [F.timeHeightFigure(cv, cb, mode, opts), F.profileFigure(cv, cb, si, mode, opts), null]);
    }
    if (kind === "section") return showAll([F.sectionFigure(pv, bv, mode, si, opts), F.seriesFigure(pv, bv, { heading: "Mean over the domain" }, opts)]);

    // Maps: the figures that need no map first, then the map once its time has arrived. A time
    // series marks the time of the map; a single output time is drawn as two values instead.
    const markTime = (fig) => (pv.coords.time.values.length > 1 ? F.mark(fig, "x", tAxis.values[tIndex], opts) : fig);
    if (levels) {
      const zt = nearestIndex(pv.products.zonal.time_index, tIndex);
      this.show("b", F.mark(F.zonalFigure(pv, bv, mode, zt, this.opts("b")), "y", levels.z.values[p.z_index[li]], opts));
      const series = markTime(F.seriesFigure(pv, bv, { zIndex: p.z_index[li], heading: `Area-weighted mean at ${levels.labels[li]}` }, opts));
      this.show("c", series && { ...series, sizer: `Area-weighted mean at ${levels.longest}` });
      onPick("b", (pt) => this.pickLevel(pt.y));
    } else {
      this.show("c", markTime(F.seriesFigure(pv, bv, { heading: "Area-weighted mean" }, opts)));
    }
    if (this.times > 1) onPick("c", (pt) => this.pickTime(pt.x));
    const seq = ++this.drawSeq;
    let a, b;
    try {
      [a, b] = await Promise.all([store.loadMaps(key, false, pv, si), this.baseMaps ? store.loadMaps(key, true, this.baseMaps, si).catch(() => null) : null]);
    } catch (e) {
      if (seq !== this.drawSeq || !this.current) return;
      return this.show("a", { empty: explain(e) });
    }
    if (seq !== this.drawSeq || !this.current) return;
    // The largest differences that the packer recorded for this variable against the selected
    // baseline: at this level over all times, and over every level and time.
    const d = pv.meta.diff?.[store.baseKey];
    const held = d?.comparable && d.product === "maps" ? { level: d.level_maxabs?.[li] ?? null, all: d.maxabs ?? null } : null;
    const planes = { pr: planeOf(a, p, li), base: b ? planeOf(b, this.baseMaps.products.maps, li) : null };
    const [nx, ny] = p.shape;
    const sel = state.run.probe;
    const probe = sel && sel.nx === nx && sel.ny === ny ? { i: sel.i, j: sel.j, li, si, diff: this.isDiff } : null;
    const map = mapFigure(pv, bv, mode, li, si, planes, held, state.view.preview.projection ?? settings.projection, probe, opts);
    this.show("a", map);
    this.bindProbe(nx, ny);
    if (probe) {
      this.drawProbe(probe, a, b, seq, opts).catch((e) => {
        console.error(e);
        this.show("e", { empty: `The plots at this point failed to draw: ${e.message}` });
      });
    } else ["d", "e"].forEach((x) => this.show(x, null));
    if ($("probeclear")) $("probeclear").hidden = !probe;
    // The hint stands where the first panel of the probe goes, until a point is selected, while
    // there is a map to select it on.
    if ($("box-hint")) $("box-hint").hidden = Boolean(probe) || Boolean(map.empty);
    if ($("mapcmp")) $("mapcmp").textContent = mapComparison(pv, bv, planes);
    setTimeout(() => seq === this.drawSeq && this.current && store.prefetchMaps(key, pv, this.baseMaps, si), 150);
  }

  /**
   * Select the point of the map that the reader clicks.
   *
   * The selection stays while the variable changes, as long as the grid is the same.
   */
  bindProbe(nx, ny) {
    onPick("a", (pt) => {
      if (pressClosedPanel()) return;
      const k = cellOf(pt);
      if (k === null) return;
      state.run.probe = { i: k % nx, j: Math.floor(k / nx), nx, ny };
      this.draw();
    });
  }

  /**
   * The profile (of a 3-D field) and the time series at the selected point (see figures.pointProfile).
   *
   * They come from the maps of the time on screen (`a`, `b`) and of every other time.
   */
  async drawProbe(point, a, b, seq, opts) {
    const { key, pv, bv, p, kind, baseMaps } = this;
    const map3d = kind === "map3d";
    const profile = (blocks) => {
      this.show("d", F.pointProfile(pv, bv, baseMaps, point, blocks, opts));
      onPick("d", (pt) => this.pickLevel(pt.y));
    };
    // A profile whose range is held waits for the maps of every time, which the time series below
    // needs as well, so that it is drawn once with its final axis.
    if (!map3d) this.show("d", null);
    else if (opts.hold === "step") profile({ a, b });
    // The time series needs the maps of every time; they come from the cache or one request each.
    const all = (baseline, v) => Promise.all(p.time_index.map((_, s) => store.loadMaps(key, baseline, v, s)));
    let as, bs;
    try {
      [as, bs] = await Promise.all([all(false, pv), baseMaps ? all(true, baseMaps).catch(() => null) : null]);
    } catch (e) {
      if (seq !== this.drawSeq || !this.current) return;
      if (map3d && opts.hold !== "step") profile({ a, b });
      return this.show("e", { empty: explain(e) });
    }
    if (seq !== this.drawSeq || !this.current) return;
    if (map3d && opts.hold !== "step") profile({ a, b, as, bs });
    this.show("e", F.pointSeries(pv, bv, baseMaps, point, { as, bs }, opts));
    if (p.time_index.length > 1) onPick("e", (pt) => this.pickTime(pt.x));
  }
}
