// The kinds of variable that the page tells apart by their products, and the panels each kind
// gets. Pure functions on decoded variables or on their descriptions.

/** The kind of plot a variable gets, from its products; works on a description too. */
export function kindOf(v) {
  const p = v.products;
  if (p.columns) return "columns";
  if (p.maps) return p.zonal ? "map3d" : "map";
  if (p.section) return "section";
  if (p.series && p.series.dims.length === 2) return "profile";
  return "series";
}

/** The product that holds the full field of a variable of each kind, and so sets its times. */
export const MAIN_PRODUCT = { series: "series", profile: "series", map: "maps", map3d: "maps", section: "section", columns: "columns" };

/** Short labels of the kinds, for the variable list. */
export const KIND_LABELS = { series: "time series", profile: "profile", map: "map", map3d: "3-D", section: "section", columns: "columns" };

/**
 * The panels of the variable view by kind, in grid order.
 *
 * For maps, "a" is the map, "b" the zonal mean, "c" the area-weighted mean,
 * "d" the profile and "e" the time series at the selected point,
 * and "hint" the panel in the place of the probe until a point is selected.
 */
export const PANELS = {
  series: ["a"],
  profile: ["a", "b"],
  section: ["a", "b"],
  columns: ["a", "b"],
  map: ["a", "e", "hint", "c"],
  map3d: ["a", "d", "hint", "b", "e", "c"],
};

/** Names of the dimensions, for the line that describes the size of a variable. */
export const DIM_NAMES = { lon: "longitude", lat: "latitude", x: "x point", y: "y point", z: "height", z_reference: "height", pressure_level: "pressure", time: "time", column: "column" };

/**
 * The output of column `c` of a variable written at a list of columns, as a variable of its own.
 *
 * Its `series` product is that column's (z, time) or (time) field,
 * so that the profile and time series figures apply to it.
 */
export function columnView(v, c) {
  const p = v.products.columns;
  const [nc, ...rest] = p.shape;
  const n = rest.reduce((a, b) => a * b, 1);
  const data = new Float32Array(n);
  for (let k = 0; k < n; k++) data[k] = p.data[c + nc * k];
  const t = v.coords.time;
  const times = p.time_index ? Float64Array.from(p.time_index, (i) => t.values[i]) : t.values;
  return {
    id: v.id,
    meta: v.meta,
    coords: { ...v.coords, time: { ...t, values: times } },
    products: { series: { dims: p.dims.slice(1), shape: rest, data, z_index: null, time_index: null } },
  };
}

/** Labels of the columns of a variable: index, and latitude and longitude where known. */
export function columnLabels(v) {
  const n = v.products.columns.shape[0];
  const lat = v.coords.column_lat?.values;
  const lon = v.coords.column_lon?.values;
  return Array.from({ length: n }, (_, i) =>
    lat && lon ? `column ${i + 1} (${lat[i].toFixed(1)}°, ${lon[i].toFixed(1)}°)` : `column ${i + 1}`,
  );
}

/** The vertical dimension of a variable, if it has one. */
export const verticalDim = (meta) => meta.dims.find((d) => d === "z" || d === "z_reference" || d === "pressure_level");
