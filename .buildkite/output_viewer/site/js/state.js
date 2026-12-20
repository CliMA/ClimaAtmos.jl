// What the modules of the page share: the store of the data, the simulation and the variable on
// screen, and the look of the figures. Each module keeps its own state otherwise, and the display
// settings are in settings.js.

import { $ } from "./dom.js";
import { Store } from "./store.js";
import { ProgressBar } from "./progress.js";

export const store = new Store(new ProgressBar($("progress")));

export const state = {
  // The figures: the theme in use, the coastlines once they load, and a colormap ({ cmap } or
  // { dmap }) or a projection ({ projection }) that the figures show in place of the one chosen,
  // while a menu of the Display panel points at it.
  view: { dark: false, coast: null, preview: {} },
  // The simulation on screen: its key, the indexes of its two builds, its catalog, the variable
  // shown and the point selected on its map.
  run: { key: null, pr: null, base: null, catalog: null, id: null, probe: null },
};
