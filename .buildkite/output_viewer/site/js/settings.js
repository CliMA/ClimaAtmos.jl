// The display settings that the page keeps in this browser between visits: for each, its key in
// storage, the values it takes, and its default, to which Restore the defaults returns.

import { stored } from "./prefs.js";
import { PROJECTIONS } from "./geo.js";
import { SEQUENTIAL, DIVERGING } from "./style.js";

// A setting without `offered` is a switch, stored as "on" or "off".
const SETTINGS = {
  values: { key: "scale.values", offered: ["linear", "log"], default: "linear" },
  vertical: { key: "scale.vertical", offered: ["linear", "log", "pressure"], default: "linear" },
  // The range of the axes and colors of a figure that steps through times or heights: fitted to
  // each step, held over all times, or over all times and heights.
  hold: { key: "hold", offered: ["step", "time", "all"], default: "time" },
  // Whether the zoom of time, height and the map stays when the variable changes.
  keepZoom: { key: "keepzoom", default: false },
  cmap: { key: "cmap", offered: Object.keys(SEQUENTIAL), default: "viridis" },
  dmap: { key: "dmap", offered: Object.keys(DIVERGING), default: "rdbu" },
  reverse: { key: "reverse", default: false },
  projection: { key: "projection", offered: PROJECTIONS.map((p) => p.key), default: "flat" },
  grid: { key: "grid", default: false },
  coastlines: { key: "coastlines", default: false },
};

/**
 * The stored value of setting `name`, where the page offers it, and its default otherwise.
 *
 * The artifact host serves the pages of every pipeline from one origin, so another page can leave
 * a value under the same key.
 */
function load(name) {
  const s = SETTINGS[name];
  const v = stored(s.key);
  if (!s.offered) return v === null ? s.default : v === "on";
  return s.offered.includes(v) ? v : s.default;
}

/** The value of each setting. */
export const settings = Object.fromEntries(Object.keys(SETTINGS).map((name) => [name, load(name)]));

/** The default of each setting. */
export const DEFAULTS = Object.fromEntries(Object.entries(SETTINGS).map(([name, s]) => [name, s.default]));

/** Set setting `name` to `value`, and keep it in storage. */
export function setSetting(name, value) {
  const s = SETTINGS[name];
  settings[name] = value;
  stored(s.key, s.offered ? value : value ? "on" : "off");
}

/** Whether setting `name` has its default. */
export const isDefault = (name) => settings[name] === SETTINGS[name].default;

/** Return every setting to its default. */
export function resetSettings() {
  for (const name of Object.keys(SETTINGS)) setSetting(name, SETTINGS[name].default);
}
