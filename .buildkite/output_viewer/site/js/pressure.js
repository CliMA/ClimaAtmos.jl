// The mean pressure of a simulation, from its output pfull, as a vertical coordinate in place of
// height.

/**
 * The mean of the pressure of decoded variable `v`, pfull, at each of its levels `zdim`.
 *
 * The mean is over all stored times, and over the columns of output at columns, of the horizontal
 * mean (the series product) or of the columns. Returns { z, p }, ascending heights and the mean
 * pressure in Pa at each, or null with fewer than two levels of finite, positive pressure.
 */
export function meanPressure(v, zdim) {
  const prod = [v?.products.series, v?.products.columns].find((p) => p?.data && p.dims.includes(zdim));
  if (!prod) return null;
  const at = prod.dims.indexOf(zdim);
  const nz = prod.shape[at];
  const stride = prod.shape.slice(0, at).reduce((a, n) => a * n, 1);
  const sum = new Float64Array(nz);
  const count = new Float64Array(nz);
  for (let k = 0; k < prod.data.length; k++) {
    const x = prod.data[k];
    if (!(x > 0) || !Number.isFinite(x)) continue;
    const iz = Math.floor(k / stride) % nz;
    sum[iz] += x;
    count[iz] += 1;
  }
  const zs = v.coords[zdim].values;
  const levels = [];
  for (let iz = 0; iz < nz; iz++) if (count[iz] > 0) levels.push([zs[iz], sum[iz] / count[iz]]);
  levels.sort((a, b) => a[0] - b[0]);
  return levels.length >= 2 ? { z: levels.map((l) => l[0]), p: levels.map((l) => l[1]) } : null;
}

/**
 * The pressure of `profile` (see meanPressure) at heights `z`.
 *
 * The logarithm of pressure is interpolated linearly in height, and extended beyond the lowest
 * and highest levels along the nearest interval.
 */
export function pressureAt(profile, z) {
  const { z: zs, p } = profile;
  const lp = p.map(Math.log);
  return Float64Array.from(z, (h) => {
    let i = 1;
    while (i < zs.length - 1 && zs[i] < h) i++;
    const f = (h - zs[i - 1]) / (zs[i] - zs[i - 1]);
    return Math.exp(lp[i - 1] + f * (lp[i] - lp[i - 1]));
  });
}

/** A copy of decoded variable `v` whose vertical coordinate `zdim` is the mean pressure of `profile`. */
export function withPressure(v, zdim, profile) {
  if (!v?.coords[zdim]) return v;
  const zc = v.coords[zdim];
  return { ...v, coords: { ...v.coords, [zdim]: { ...zc, values: pressureAt(profile, zc.values), units: "Pa", kind: "mean pressure" } } };
}
