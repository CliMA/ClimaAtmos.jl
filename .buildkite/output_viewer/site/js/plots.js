// The panels of the figures of a variable: their captions, and their plots, which Plotly draws.
// A plot keeps the zoom of the reader where asked, a map that covers every longitude stays on the
// globe, and a click on a plot names the cell, the level or the time under the pointer.

import { $, note, nameToolbar, PLOT } from "./dom.js";
import { lonTicks } from "./geo.js";

// The last zoom that the reader made on each kind of axis, such as time in hours, height in km or
// the extent of a map, by the meaning that a figure gives its axis (see `shared` in figures.js):
// a range, or for a projected map its center, scale and rotation.
const zooms = new Map();

/** Remember the zoom of a Plotly relayout event `ev` on a figure whose shared axes are `shared`. */
function rememberZoom(shared, ev) {
  for (const [axis, meaning] of Object.entries(shared)) {
    if (axis === "geo") {
      const picked = Object.entries(ev).filter(([k]) => k.startsWith("geo.center") || k.startsWith("geo.projection."));
      if (!picked.length) continue;
      const z = structuredClone(zooms.get(meaning) || { projection: {} });
      for (const [k, v] of picked) {
        const path = k.split(".").slice(1);
        let o = z;
        for (const part of path.slice(0, -1)) o = o[part] ??= {};
        o[path[path.length - 1]] = v;
      }
      zooms.set(meaning, z);
    } else if (ev[`${axis}.autorange`]) zooms.delete(meaning);
    else if (rangeOf(ev, axis)) zooms.set(meaning, rangeOf(ev, axis));
  }
}

/** The range of axis `axis` that relayout event `ev` of Plotly sets, or null. */
function rangeOf(ev, axis) {
  if (ev[`${axis}.range[0]`] !== undefined) return [ev[`${axis}.range[0]`], ev[`${axis}.range[1]`]];
  return Array.isArray(ev[`${axis}.range`]) ? [...ev[`${axis}.range`]] : null;
}

/**
 * Keep the view of map `el` on the globe after relayout event `ev` of Plotly.
 *
 * `el.wrap` is the `wrap` of the figure of the map (see figures.mapFigure).
 * The view returns to the middle copy, with ticks spaced for its width, and within the latitudes
 * of the map, with its height.
 * The change waits for the event to end, because Plotly is still handling the event.
 */
function aroundGlobe(el, ev) {
  const w = el.wrap;
  if (!w || !window.Plotly) return;
  const update = {};
  const range = ev["xaxis.autorange"] ? [...w.range] : rangeOf(ev, "xaxis");
  if (range?.every(Number.isFinite)) {
    const turn = 360 * Math.floor(((range[0] + range[1]) / 2 - w.start) / 360);
    if (turn || ev["xaxis.autorange"]) update["xaxis.range"] = [range[0] - turn, range[1] - turn];
    const ticks = lonTicks(range, w.start);
    if (ticks.step !== el.tickStep) {
      Object.assign(update, { "xaxis.tickvals": ticks.tickvals, "xaxis.ticktext": ticks.ticktext });
      el.tickStep = ticks.step;
    }
  }
  const lat = rangeOf(ev, "yaxis");
  if (lat?.every(Number.isFinite)) {
    const [lo, hi] = w.lat;
    const height = Math.min(lat[1] - lat[0], hi - lo);
    const bottom = Math.min(Math.max(lat[0], lo), hi - height);
    if (bottom !== lat[0] || bottom + height !== lat[1]) update["yaxis.range"] = [bottom, bottom + height];
  }
  if (Object.keys(update).length) setTimeout(() => el.isConnected && el.wrap === w && Plotly.relayout(el, update));
}

/** The observer that holds the heights of the captions of the panels on screen. */
let captionWatch = null;

/**
 * Hold each caption in `body` at the largest height that a caption of its row had at this width.
 *
 * The height of a caption includes that of its hidden longest text (see showPanel).
 * With no `body`, the captions are no longer watched.
 */
export function holdCaptions(body) {
  captionWatch?.disconnect();
  captionWatch = null;
  const plots = body?.querySelector(".plots");
  if (!plots || !window.ResizeObserver) return;
  const tallest = new Map();
  captionWatch = new ResizeObserver(() => {
    const rows = new Map();
    const caps = [...plots.querySelectorAll(".plotbox:not([hidden]) > figcaption")].map((cap) => ({ cap, top: cap.parentElement.offsetTop }));
    for (const { cap, top } of caps) {
      const inner = cap.firstElementChild;
      const [width, height] = [inner.offsetWidth, inner.offsetHeight];
      const before = tallest.get(inner);
      const held = before && before.width === width ? Math.max(before.height, height) : height;
      tallest.set(inner, { width, height: held });
      rows.set(top, Math.max(rows.get(top) || 0, held));
    }
    for (const { cap, top } of caps) cap.style.minHeight = `${rows.get(top)}px`;
  });
  for (const inner of plots.querySelectorAll(".plotbox > figcaption > .capin")) captionWatch.observe(inner);
}

/**
 * Show figure `fig` in panel `x`, or hide the panel for a null figure or { hide: true }.
 *
 * `revision` is the key under which Plotly keeps the zoom of the plot between redraws, and with
 * `keepZoom` an axis takes the last zoom that the reader made on an axis of the same meaning, in
 * this variable or an earlier one. `suffix` follows the caption and its hidden longest text, and
 * `extra` follows the hidden text alone; the caption takes the height of that text, so that the
 * figures stay in place through times and levels.
 */
export function showPanel(x, fig, { revision, keepZoom = false, suffix = "", extra = "" }) {
  const box = $(`box-${x}`);
  const el = $(`plot-${x}`);
  if (!box) {
    if (fig) console.error(`no panel ${x} in this view`);
    return;
  }
  if (!fig || fig.hide) {
    box.hidden = true;
    if (window.Plotly) Plotly.purge(el);
    return;
  }
  box.hidden = false;
  $(`cap-${x}`).textContent = (fig.caption || "") + suffix;
  $(`size-${x}`).textContent = fig.sizer ? fig.sizer + suffix + extra : "";
  $(`note-${x}`).textContent = fig.note || "";
  $(`note-${x}`).hidden = !fig.note;
  // A figure of a fixed height takes that height, not the height of the panels beside it.
  el.classList.toggle("fixed", Boolean(fig.layout?.height));
  if (fig.empty || !window.Plotly) {
    if (window.Plotly) Plotly.purge(el);
    el.innerHTML = note(fig.empty || "The plotting library did not load.");
    return;
  }
  if (el.firstChild?.classList?.contains("note")) el.innerHTML = "";
  const lay = { ...fig.layout, uirevision: revision };
  if (keepZoom) {
    for (const [axis, meaning] of Object.entries(fig.shared || {})) {
      const z = zooms.get(meaning);
      if (Array.isArray(z)) lay[axis] = { ...lay[axis], range: [...z], autorange: false };
      else if (z) lay.geo = { ...lay.geo, ...(z.center ? { center: z.center } : {}), projection: { ...lay.geo?.projection, ...z.projection } };
    }
  }
  // Axes of another meaning, such as those of the cube after the flat map, start a new plot, so
  // that Reset axes returns to the whole view of the figure on screen.
  if (el.shared && JSON.stringify(el.shared) !== JSON.stringify(fig.shared || {})) Plotly.purge(el);
  const kept = el.layout?.uirevision === revision ? el._fullLayout?.xaxis?.range : null;
  el.shared = fig.shared || {};
  el.wrap = fig.wrap || null;
  if (fig.wrap) {
    // The ticks of a map that covers every longitude are spaced for the view it will show: the
    // zoom that Plotly or the page keeps, or the whole map.
    const ticks = lonTicks(kept ?? lay.xaxis.range, fig.wrap.start);
    lay.xaxis = { ...lay.xaxis, tickvals: ticks.tickvals, ticktext: ticks.ticktext };
    el.tickStep = ticks.step;
  }
  // A double click returns such a map to its whole view, not to all of its copies.
  const config = fig.wrap ? { ...PLOT, doubleClick: "reset" } : PLOT;
  Plotly.react(el, fig.data, lay, config).then(() => el.wrap && aroundGlobe(el, { "xaxis.range": el._fullLayout?.xaxis.range, "yaxis.range": el._fullLayout?.yaxis.range }));
  // Plotly.purge drops the listeners of a plot, so they are added again for a new plot.
  if (el.listened !== el._ev) {
    el.listened = el._ev;
    el.on("plotly_relayout", (ev) => {
      rememberZoom(el.shared, ev);
      aroundGlobe(el, ev);
    });
    el.on("plotly_afterplot", () => nameToolbar(el));
  }
  nameToolbar(el);
}

/** Call `fn` with the point of a click on the plot of panel `x`, in place of an earlier one. */
export function onPick(x, fn) {
  const el = $(`plot-${x}`);
  if (!el?.removeAllListeners) return;
  el.removeAllListeners("plotly_click");
  el.on("plotly_click", (ev) => ev.points?.[0] && fn(ev.points[0]));
}

/**
 * The index i + nx * j of the cell of a map that the point `pt` of a click names, or null.
 *
 * Each trace of the cells of a map has the meta "cells" and the cell index as the fourth entry of
 * the hover data of each cell (see maps.js).
 */
export function cellOf(pt) {
  return pt?.data?.meta === "cells" && Number.isInteger(pt.customdata?.[3]) ? pt.customdata[3] : null;
}
