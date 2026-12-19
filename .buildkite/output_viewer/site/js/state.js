// The state of the page: the store of the data, and what the reader has chosen. Each view module
// reads and writes it, and app.js routes between the views.

import { $ } from "./dom.js";
import { stored } from "./prefs.js";
import { PROJECTIONS } from "./geo.js";
import { SEQUENTIAL, DIVERGING } from "./style.js";
import { Store } from "./store.js";
import { ProgressBar } from "./progress.js";

export const store = new Store(new ProgressBar($("progress")));

/**
 * The stored value if the page offers it, and `fallback` otherwise. The artifact host serves the
 * pages of every pipeline from one origin, so another page can leave a value under the same name.
 */
function choice(value, offered, fallback) {
  return offered.includes(value) ? value : fallback;
}

export const state = {
  // The simulation list in the left column: its filter, its switch, and its collapsed groups.
  sims: { query: "", onlyDiff: false, closed: new Set() },
  // The order of the job table of the overview.
  sort: { key: "order", dir: 1 },
  // The figures: the theme, the scales of values and heights, and the options of maps.
  view: {
    dark: false,
    scale: { values: stored("scale.values") === "log" ? "log" : "linear", vertical: stored("scale.vertical") === "log" ? "log" : "linear" },
    map: { grid: stored("grid") === "on", coastlines: stored("coastlines") === "on", coast: null },
  },
  // The controls of the variable view.
  ui: {
    mode: "pr",
    li: 0,
    si: null,
    col: 0,
    forId: null,
    projection: choice(stored("projection"), PROJECTIONS.map(([v]) => v), "flat"),
    // Colors of fields: the colormaps of a field and of a difference, kept between visits, and
    // the bounds set by hand, which hold for one variable ([min, max], null where automatic).
    cmap: choice(stored("cmap"), Object.keys(SEQUENTIAL), "viridis"),
    dmap: choice(stored("dmap"), Object.keys(DIVERGING), "rdbu"),
    reverse: stored("reverse") === "on",
    bounds: { field: [null, null], diff: [null, null] },
  },
  // The simulation on screen: its key, its catalog, the state of the variable browser, the
  // variable shown and the point selected on its map.
  run: { key: null, catalog: null, pr: null, base: null, query: "", onlyDiff: false, closed: new Set(), cursor: 0, id: null, order: choice(stored("order"), ["topic", "size"], "topic"), probe: null },
};

/** The options of the figures (see style.js) from the reader's choices. */
export function figureOpts() {
  const { view, ui } = state;
  return {
    dark: view.dark,
    scale: view.scale,
    map: view.map,
    color: { field: ui.cmap, diff: ui.dmap, reverse: ui.reverse, fieldBounds: ui.bounds.field, diffBounds: ui.bounds.diff },
  };
}
