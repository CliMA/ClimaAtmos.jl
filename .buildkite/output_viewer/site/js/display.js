// The Display panel of the view of a variable, with rows only for the settings that its figures
// use, and the buttons in the toolbar that return a setting that changes how the values read.

import { $, segmented, press, chooser, bindChooser } from "./dom.js";
import { fmt } from "./format.js";
import { PROJECTIONS } from "./geo.js";
import { SEQUENTIAL, DIVERGING, COLORMAP_NAMES, rampCss } from "./style.js";
import { settings, setSetting, isDefault, resetSettings, DEFAULTS } from "./settings.js";
import { state } from "./state.js";

// The panel closes on Escape and on a press outside the toolbar, or, on a touch screen, on a tap
// outside it, so that a swipe still scrolls the page. A press or a tap on a map that closes it
// does not also select a point (see pressClosedPanel).
let closedAt = -Infinity;

/** Close the Display panel, and return whether it was open; with `refocus`, focus its button. */
function closePanel(refocus) {
  const panel = $("settings");
  if (!panel || panel.hidden) return false;
  panel.hidden = true;
  $("settingsbtn").setAttribute("aria-expanded", "false");
  if (refocus) $("settingsbtn").focus();
  return true;
}

const closeOutside = (e) => {
  const bar = $("toolwrap");
  if (bar && !bar.contains(e.target) && closePanel(false)) closedAt = performance.now();
};
addEventListener("pointerdown", (e) => e.pointerType !== "touch" && closeOutside(e), true);
addEventListener("click", closeOutside, true);
addEventListener("keydown", (e) => {
  if (e.key === "Escape" && closePanel(Boolean($("toolwrap")?.contains(document.activeElement)))) e.preventDefault();
});

/** Close the Display panel, and return whether a press closed it just now, so that it does nothing else. */
export function pressClosedPanel() {
  if (closePanel(false)) closedAt = performance.now();
  return performance.now() - closedAt < 300;
}

// The checkboxes of the panel and the settings they switch.
const CHECKS = { keepzoom: "keepZoom", creverse: "reverse", mapgrid: "grid", mapcoast: "coastlines" };

// The figures with a color scale whose range the reader can set, and the ids of their inputs.
const RANGE_NAMES = { a: "Range of the map", b: "Range of the zonal mean" };
const rangeIds = (x) => (x === "a" ? { min: "cmin", max: "cmax", auto: "cauto" } : { min: `cmin-${x}`, max: `cmax-${x}`, auto: `cauto-${x}` });

/** The ends of a range as text, with as many digits as it takes to tell them apart. */
function distinct(lo, hi) {
  let [a, b] = [fmt(lo), fmt(hi)];
  for (let digits = 5; a === b && lo !== hi && digits <= 9; digits++) [a, b] = [lo, hi].map((v) => String(Number(v.toPrecision(digits))));
  return [a, b];
}

const row = (name, body) => `<div class="setrow"><span class="setname">${name}</span><div class="setbody">${body}</div></div>`;
const check = (id, label) => `<label class="check inline"><input type="checkbox" id="${id}" ${settings[CHECKS[id]] ? "checked" : ""}> ${label}</label>`;

/**
 * The Display panel of `view`, a VariableView.
 *
 * It reads the facts of the view (its kind, levels, color ranges and vertical coordinate), the
 * color bounds set by hand of the variable (`view.bounds`), and redraws it with `view.draw()`.
 */
export class Display {
  constructor(view) {
    this.view = view;
  }

  /** The button of the panel and the panel, for the toolbar. */
  html() {
    const v = this.view;
    const { p, isMap } = v;
    const rows = [row("Values", segmented("values", [["linear", "Linear"], ["log", "Logarithmic"]], settings.values, "Scale of the values"))];
    if (v.holds) {
      const items = [["step", "This time"], ["time", "All times"], ...(v.nl > 1 ? [["all", "All times and heights"]] : [])];
      rows.push(row("Range over", segmented("hold", items, settings.hold === "all" && v.nl <= 1 ? "time" : settings.hold, "Range of the axes and colors")));
    }
    if (v.zdim) {
      const z = v.zname();
      const items = [["linear", "Linear"], ["log", "Logarithmic"], ...(v.offersPressure ? [["pressure", "Mean pressure"]] : [])];
      const meaning = v.offersPressure ? `<p class="setnote">Mean pressure is the horizontal mean of the output pfull of this simulation over its output times, in place of the height of each level.</p>` : "";
      rows.push(row(z[0].toUpperCase() + z.slice(1), segmented("vertical", items, v.vertical(), `Scale of the ${z}`) + meaning));
    }
    if (v.colored) {
      rows.push(row("Colors", `<span id="cmapbox"></span>${check("creverse", "Reverse")}`));
      for (const x of v.ranged) {
        const id = rangeIds(x);
        const name = v.ranged.length === 1 ? "Range" : x === "b" && p.dims[1] !== "lat" ? `Range of the mean over ${p.dims[0]}` : RANGE_NAMES[x];
        const input = (i, end) => `<input id="${i}" class="bound" type="text" autocomplete="off" spellcheck="false" aria-label="${end} of the ${name.toLowerCase()}">`;
        rows.push(row(name, `<span class="range">${input(id.min, "Minimum")}<span class="n">to</span>${input(id.max, "Maximum")}</span><button type="button" id="${id.auto}" class="small">Auto</button>`));
      }
    }
    if (isMap) {
      const lon = p.dims[0] === "lon";
      rows.push(row("Map", `${lon && p.dims[1] === "lat" ? `<span id="projbox"></span>` : ""}${check("mapgrid", "Grid")}${lon ? check("mapcoast", "Coastlines") : ""}`));
    }
    rows.push(row("Zoom", check("keepzoom", "Keep the zoom of time, height and map when the variable changes")));
    const foot = `<div class="setfoot"><button type="button" id="setdefaults" class="small">Restore the defaults</button><button type="button" id="setclose" class="small">Close</button></div>`;
    return `<button type="button" id="settingsbtn" class="settingsbtn" aria-expanded="false" aria-controls="settings">Display<span class="caret" aria-hidden="true"></span></button>
      <div class="settings" id="settings" hidden>${rows.join("")}${foot}</div>`;
  }

  /** Bind the controls of the panel, once its HTML is in the page. */
  bind() {
    const body = $("varbody");
    $("settingsbtn").addEventListener("click", () => {
      const open = $("settings").hidden;
      $("settings").hidden = !open;
      $("settingsbtn").setAttribute("aria-expanded", String(open));
      // On a narrow screen the panel opens in the page, below the button.
      if (open && matchMedia("(max-width: 900px)").matches) $("settings").scrollIntoView({ block: "nearest" });
    });
    $("setclose").addEventListener("click", () => closePanel(true));
    $("setclose").addEventListener("keydown", (e) => e.key === "Tab" && !e.shiftKey && closePanel(false));
    $("setdefaults").addEventListener("click", () => this.restoreDefaults());
    for (const name of ["values", "vertical", "hold"]) {
      body.querySelectorAll(`[data-${name}]`).forEach((b) => b.addEventListener("click", () => this.set(name, b.dataset[name])));
    }
    for (const [id, name] of Object.entries(CHECKS)) $(id)?.addEventListener("change", (e) => this.set(name, e.target.checked));
    for (const x of this.view.ranged) {
      const id = rangeIds(x);
      for (const [input, end] of [[id.min, 0], [id.max, 1]]) {
        $(input).addEventListener("change", (e) => {
          const text = e.target.value.trim();
          const v = text === "" ? null : Number(text);
          const bad = v !== null && !Number.isFinite(v);
          e.target.classList.toggle("bad", bad);
          if (bad) return;
          this.view.bounds[x][this.mode][end] = v;
          this.drawResets();
          this.view.draw();
        });
      }
      $(id.auto).addEventListener("click", () => this.autoRange([x]));
    }
    this.colormapMenu();
    this.rangeInputs();
    this.projectionMenu();
    this.drawResets();
  }

  /** The kind of color bounds in force: of a difference or of a field. */
  get mode() {
    return this.view.isDiff ? "diff" : "field";
  }

  /** Set setting `name` to `value`, keep it, and redraw where the figures depend on it. */
  set(name, value) {
    setSetting(name, value);
    if (["values", "vertical", "hold"].includes(name)) press($("varbody"), name, value);
    this.drawResets();
    if (name !== "keepZoom") this.view.draw();
  }

  /** Whether the color range of figure `x`, or of any figure without `x`, is set by hand in the mode on screen. */
  handSet(x = null) {
    return (x ? [x] : this.view.ranged).some((y) => this.view.bounds[y][this.mode].some((v) => v !== null));
  }

  /** Return the figures `xs` to their automatic color range in the mode on screen. */
  autoRange(xs) {
    for (const x of xs) {
      this.view.bounds[x][this.mode] = [null, null];
      const id = rangeIds(x);
      $(id.min)?.classList.remove("bad");
      $(id.max)?.classList.remove("bad");
    }
    this.rangeInputs();
    this.drawResets();
    this.view.draw();
  }

  /**
   * Draw the buttons in the toolbar that return the settings to their defaults.
   *
   * A setting that changes how the values read has a button while it differs from its default,
   * and the Display button is marked while any setting that the view uses does.
   */
  drawResets() {
    const v = this.view;
    const z = v.zdim ? v.zname() : null;
    const vertical = v.vertical();
    const chips = [];
    if (settings.values === "log") chips.push(["values", "Log values", "Return the values to a linear scale"]);
    if (z && vertical === "log") chips.push(["vertical", `Log ${z}`, `Return the ${z} to a linear scale`]);
    if (z && vertical === "pressure") chips.push(["vertical", "Mean pressure", "Return the vertical axis to height"]);
    if (this.handSet()) chips.push(["range", "Range set by hand", "Return the colors to the automatic range"]);
    const lon = v.isMap && v.p.dims[0] === "lon";
    const used = ["values", "keepZoom", ...(v.holds ? ["hold"] : []), ...(v.colored ? ["cmap", "dmap", "reverse"] : []), ...(v.isMap ? ["grid"] : []), ...(lon ? ["coastlines"] : []), ...(lon && v.p.dims[1] === "lat" ? ["projection"] : [])];
    const changed = used.some((name) => !isDefault(name)) || (z && vertical !== DEFAULTS.vertical) || this.handSet();
    $("settingsbtn").classList.toggle("changed", changed);
    $("settingsbtn").title = changed ? "Some display settings differ from their defaults" : "";
    const el = $("resets");
    el.innerHTML = chips.map(([k, text, title]) => `<button type="button" class="reset" data-reset="${k}" title="${title}" aria-label="${text}. ${title}.">${text}<span aria-hidden="true">×</span></button>`).join("");
    el.querySelectorAll("[data-reset]").forEach((b) =>
      b.addEventListener("click", () => {
        const k = b.dataset.reset;
        if (k === "range") this.autoRange(v.ranged);
        else this.set(k, DEFAULTS[k]);
        $("settingsbtn").focus();
      }),
    );
  }

  /** Return every display setting to its default, and the color ranges of every variable to automatic. */
  restoreDefaults() {
    resetSettings();
    for (const name of ["values", "vertical", "hold"]) press($("varbody"), name, settings[name]);
    for (const [id, name] of Object.entries(CHECKS)) if ($(id)) $(id).checked = settings[name];
    this.colormapMenu();
    this.projectionMenu();
    this.view.clearBounds();
    this.autoRange(this.view.ranged);
  }

  /** The menu of the colormap of a field or of a difference, for the mode on screen. */
  colormapMenu() {
    if (!$("cmapbox")) return;
    const name = this.view.isDiff ? "dmap" : "cmap";
    const items = Object.keys(this.view.isDiff ? DIVERGING : SEQUENTIAL).map((n) => ({ value: n, text: COLORMAP_NAMES[n] || n, swatch: rampCss(n) }));
    $("cmapbox").innerHTML = chooser("cmap", "Colormap", items, settings[name]);
    bindChooser("cmap", {
      preview: (v) => ((state.view.preview = v === null ? {} : { [name]: v }), this.view.draw()),
      choose: (v) => {
        state.view.preview = {};
        this.set(name, v);
      },
    });
  }

  /** The inputs of the color ranges, with the bounds set by hand in the mode on screen. */
  rangeInputs() {
    for (const x of this.view.ranged) {
      const id = rangeIds(x);
      const [lo, hi] = this.view.bounds[x][this.mode];
      $(id.min).value = lo === null ? "" : String(lo);
      $(id.max).value = hi === null ? "" : String(hi);
      this.rangeHint(x);
    }
  }

  /** The menu of the projections of a map on longitude and latitude. */
  projectionMenu() {
    if (!$("projbox")) return;
    $("projbox").innerHTML = chooser("projection", "Projection", PROJECTIONS.map((p) => ({ value: p.key, text: p.label, group: p.group })), settings.projection);
    bindChooser("projection", {
      preview: (v) => ((state.view.preview = v === null ? {} : { projection: v }), this.view.draw()),
      choose: (v) => {
        state.view.preview = {};
        this.set("projection", v);
      },
    });
  }

  /** The automatic range of figure `x`, which the view found, as the placeholder of its range inputs. */
  rangeHint(x) {
    const id = rangeIds(x);
    if (!$(id.min)) return;
    const auto = this.view.autos[x];
    const [lo, hi] = auto ? distinct(...auto) : ["auto", "auto"];
    $(id.min).placeholder = lo;
    $(id.max).placeholder = hi;
  }
}
