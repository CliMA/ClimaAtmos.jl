// Reading the files that src/Pack.jl writes: the description of a run, data/<key>.json, and its
// blob of little-endian arrays in column-major order, data/<key>.bin. See docs/format.md. Nothing
// here reads or changes the page, so the tests run it under node.

/** The typed array that `ref` ({ offset, length, dtype }) describes in the ArrayBuffer `buf`. */
export function view(buf, ref) {
  if (ref.dtype === "f32") return new Float32Array(buf, ref.offset, ref.length);
  if (ref.dtype === "f64") return new Float64Array(buf, ref.offset, ref.length);
  throw new Error(`unknown dtype ${ref.dtype}`);
}

/**
 * The index of one run, from data/<key>.json: the name of its blob, the size of the blob in
 * bytes, the variables that the packer left out, and the variable descriptions by id.
 */
export function runIndex(doc) {
  return { key: doc.key, blob: doc.blob, blobBytes: doc.blob_bytes ?? null, skipped: doc.skipped || [], metas: new Map(doc.variables.map((m) => [m.id, m])) };
}

/**
 * Decode one variable from `buf`, which holds the bytes of the blob from offset `base` on: the
 * whole blob with `base` 0, or the span of the variable fetched with a range request. Returns the
 * description (`meta`), the coordinates, and the products with `data` as typed arrays, or null
 * for a baseline variable that is identical to the build's and so has no arrays of its own.
 */
export function decodeVariable(meta, buf, base = 0) {
  if (meta.same_as_build) return null;
  const covers = (ref) => ref.offset >= base && ref.offset - base + ref.length * (ref.dtype === "f64" ? 8 : 4) <= buf.byteLength;
  // The maps follow the span of a variable, so a range request for the span leaves them out;
  // the page then fetches them one time at a time (see mapBlock).
  const at = (ref) => (covers(ref) ? view(buf, { ...ref, offset: ref.offset - base }) : null);
  const coords = {};
  for (const [name, ref] of Object.entries(meta.coords)) {
    coords[name] = { values: at(ref), units: ref.units || "", since: ref.since || "" };
  }
  const products = {};
  for (const [name, p] of Object.entries(meta.products)) {
    products[name] = {
      dims: p.dims,
      shape: p.array.shape,
      data: at(p.array),
      z_index: p.z_index || null,
      time_index: p.time_index || null,
      level_range: p.level_range || null,
      ref: p.array,
    };
  }
  return { id: meta.id, meta, coords, products };
}

/** Decode every variable of a run from its whole blob. */
export function decodeRun(doc, buf) {
  const index = runIndex(doc);
  const vars = new Map();
  for (const m of index.metas.values()) if (!m.same_as_build) vars.set(m.id, decodeVariable(m, buf, 0));
  return { ...index, vars };
}

/**
 * Where the maps of stored time `si` lie in the blob: the maps of all levels at one time are
 * contiguous. Returns { offset, length } in bytes and values.
 */
export function mapBlock(maps, si) {
  const [nx, ny] = maps.shape;
  const nz = maps.shape.length === 4 ? maps.shape[2] : 1;
  const length = nx * ny * nz;
  return { offset: maps.ref.offset + 4 * length * si, length };
}

/** The map at level `li` from the block of all levels at one time. */
export function planeOf(block, maps, li) {
  const n = maps.shape[0] * maps.shape[1];
  return block.subarray(n * li, n * (li + 1));
}

/** The block of all levels at stored time `si` from a decoded product that holds the maps. */
export function blockOf(maps, si) {
  const { length } = mapBlock(maps, si);
  return maps.data.subarray(length * si, length * (si + 1));
}
