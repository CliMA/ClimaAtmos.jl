// Choices kept in this browser between visits: the theme, the scales, the colormaps, the map
// options, the projection, the order of the variable list and the baseline.

/**
 * The stored value of `name`, or with `value`, store it and return it.
 *
 * Returns null where the browser refuses storage, as in some private windows.
 */
export function stored(name, value) {
  try {
    if (value === undefined) return localStorage.getItem(`output-viewer.${name}`);
    localStorage.setItem(`output-viewer.${name}`, value);
  } catch {
    return null;
  }
  return value;
}
