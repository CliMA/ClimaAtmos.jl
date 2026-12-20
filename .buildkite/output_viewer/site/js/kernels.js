// Numerical helpers on typed arrays in column-major order, the layout that src/Blob.jl writes.
// Pure functions. `nanstats` and `diffstats` compute what the functions of the same name in
// src/Kernels.jl compute.

/** NaN and infinity become null, which Plotly draws as a gap. */
export const finiteOrNull = (x) => (Number.isFinite(x) ? x : null);

/** Linear index of `idx` in an array of size `shape`, both in column-major order. */
export function linear(shape, idx) {
  let k = 0;
  for (let d = shape.length - 1; d >= 0; d--) k = k * shape[d] + idx[d];
  return k;
}

/**
 * The plane of `arr` (size `shape`) spanned by its first two dimensions, as rows.
 *
 * The trailing dimensions are fixed at `rest`, and rows[j][i] = arr[i, j, rest...].
 */
export function plane(arr, shape, rest = []) {
  const [n0, n1] = shape;
  const base = linear(shape, [0, 0, ...rest]);
  const rows = new Array(n1);
  for (let j = 0; j < n1; j++) {
    const row = new Array(n0);
    for (let i = 0; i < n0; i++) row[i] = finiteOrNull(arr[base + i + n0 * j]);
    rows[j] = row;
  }
  return rows;
}

/** Rows of columns: rows[j][i] becomes out[i][j]. */
export function transpose(rows) {
  const n = rows[0]?.length ?? 0;
  return Array.from({ length: n }, (_, i) => rows.map((r) => r[i]));
}

/** The values of `arr` (size `shape`) along dimension `dim`, the others fixed at `idx`. */
export function line(arr, shape, dim, idx) {
  const at = idx.slice();
  const out = new Array(shape[dim]);
  for (let k = 0; k < shape[dim]; k++) {
    at[dim] = k;
    out[k] = finiteOrNull(arr[linear(shape, at)]);
  }
  return out;
}

/** Minimum, maximum, mean and count over the finite values, as Kernels.nanstats does. */
export function nanstats(a) {
  let lo = Infinity, hi = -Infinity, s = 0, c = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    if (Number.isFinite(x)) {
      if (x < lo) lo = x;
      if (x > hi) hi = x;
      s += x;
      c++;
    }
  }
  return c ? { min: lo, max: hi, mean: s / c, count: c } : { min: NaN, max: NaN, mean: NaN, count: 0 };
}

/**
 * Statistics of a - b over the entries where both are finite, as Kernels.diffstats does.
 *
 * The statistics are the largest absolute difference, the root mean square difference, the
 * largest absolute value of b, the range of a and b together, and the number of entries compared.
 * A null result means the shapes differ.
 */
export function diffstats(a, b) {
  if (!a || !b || a.length !== b.length) return null;
  let maxabs = 0, ss = 0, scale = 0, c = 0, lo = Infinity, hi = -Infinity;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    if (Number.isFinite(x) && Number.isFinite(y)) {
      const d = Math.abs(x - y);
      if (d > maxabs) maxabs = d;
      ss += d * d;
      if (Math.abs(y) > scale) scale = Math.abs(y);
      lo = Math.min(lo, x, y);
      hi = Math.max(hi, x, y);
      c++;
    }
  }
  return c ? { maxabs, rms: Math.sqrt(ss / c), scale, range: hi - lo, count: c } : { maxabs: NaN, rms: NaN, scale: NaN, range: NaN, count: 0 };
}

/** The difference a - b as a new Float32Array, or null if the lengths differ. */
export function subtract(a, b) {
  if (!a || !b || a.length !== b.length) return null;
  const d = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) d[i] = a[i] - b[i];
  return d;
}

/** True when two arrays hold the same values, NaN equal to NaN. */
export function same(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i] && !(Number.isNaN(a[i]) && Number.isNaN(b[i]))) return false;
  }
  return true;
}

/** The difference of two lines with gaps, element by element, null where either is null. */
export const minusLines = (a, b) => a.map((x, i) => (x === null || b[i] === null ? null : x - b[i]));

/**
 * The position in `indices` whose entry of `values` is nearest to `target`.
 *
 * Without `indices`, the position in `values` itself.
 */
export function nearestIndex(values, target, indices = null) {
  const n = indices ? indices.length : values.length;
  let best = 0;
  for (let k = 1; k < n; k++) {
    const v = values[indices ? indices[k] : k];
    if (Math.abs(v - target) < Math.abs(values[indices ? indices[best] : best] - target)) best = k;
  }
  return best;
}
