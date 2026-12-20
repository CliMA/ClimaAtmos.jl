// Reading the files that src/Pack.jl writes: the description of a run, data/<key>.json, and its
// blob of little-endian arrays in column-major order, data/<key>.bin. See docs/format.md. Nothing
// here reads or changes the page, so the tests run it under node.

const TYPES = { f32: Float32Array, f64: Float64Array };

/** The typed array class of the values of the array that `ref` describes. */
function typeOf(ref) {
  const T = TYPES[ref.dtype];
  if (!T) throw new Error(`unknown dtype ${ref.dtype}`);
  return T;
}

/** The number of bytes that the array `ref` takes in the blob, compressed or not. */
export const storedBytes = (ref) => ref.bytes ?? ref.length * typeOf(ref).BYTES_PER_ELEMENT;

/**
 * The bytes `bytes` of values of `size` bytes each, inflated from the zlib format and put back in
 * the order of the values, which the packer stores with the first byte of every value first.
 */
async function inflate(bytes, size) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
  const shuffled = new Uint8Array(await new Response(stream).arrayBuffer());
  const n = shuffled.length / size;
  const out = new Uint8Array(shuffled.length);
  for (let b = 0; b < size; b++) {
    for (let i = 0; i < n; i++) out[i * size + b] = shuffled[b * n + i];
  }
  return out.buffer;
}

/**
 * The values of type `T` stored at byte `at` of `buf` in `bytes` bytes, with `codec` or none.
 *
 * Values stored as they are and aligned to their size are a view into `buf`, not a copy.
 */
async function stored(buf, at, bytes, T, codec) {
  if (codec) {
    if (codec !== "shuffle-deflate") throw new Error(`unknown codec ${codec}`);
    return new T(await inflate(new Uint8Array(buf, at, bytes), T.BYTES_PER_ELEMENT));
  }
  return at % T.BYTES_PER_ELEMENT === 0 ? new T(buf, at, bytes / T.BYTES_PER_ELEMENT) : new T(buf.slice(at, at + bytes));
}

/**
 * The values of the array that `ref` describes, from `buf`, which holds the bytes of the blob
 * from offset `base` on.
 */
export async function readArray(buf, ref, base = 0) {
  const T = typeOf(ref);
  if (!ref.codec) return stored(buf, ref.offset - base, storedBytes(ref), T, null);
  const chunks = ref.chunks ?? [[ref.offset, ref.bytes]];
  const parts = await Promise.all(chunks.map(([offset, bytes]) => stored(buf, offset - base, bytes, T, ref.codec)));
  if (parts.length === 1) return parts[0];
  const out = new T(ref.length);
  let k = 0;
  for (const part of parts) {
    out.set(part, k);
    k += part.length;
  }
  return out;
}

/**
 * The index of one run, from its description `doc` in data/<key>.json.
 *
 * The index holds the name of its blob, the size of the blob in bytes, the variables that the
 * packer left out, and the variable descriptions by id.
 */
export function runIndex(doc) {
  return { key: doc.key, blob: doc.blob, blobBytes: doc.blob_bytes ?? null, skipped: doc.skipped || [], metas: new Map(doc.variables.map((m) => [m.id, m])) };
}

/**
 * Decode one variable from `buf`, which holds the bytes of the blob from offset `base` on.
 *
 * `buf` holds the whole blob with `base` 0, or the span of the variable fetched with a range
 * request. Returns the description (`meta`), the coordinates, and the products with `data` as
 * typed arrays, or null for a baseline variable that is identical to the build's and so has no
 * arrays of its own.
 */
export async function decodeVariable(meta, buf, base = 0) {
  if (meta.same_as_build) return null;
  const covers = (ref) => ref.offset >= base && ref.offset - base + storedBytes(ref) <= buf.byteLength;
  // The maps follow the span of a variable, so a range request for the span leaves them out;
  // the page then fetches them one time at a time (see mapBlock).
  const at = (ref) => (covers(ref) ? readArray(buf, ref, base) : null);
  const coords = {};
  await Promise.all(
    Object.entries(meta.coords).map(async ([name, ref]) => {
      coords[name] = { values: await at(ref), units: ref.units || "", since: ref.since || "" };
    }),
  );
  // The window of each output time, its start and end in turn, where the output gives them.
  if (coords.time) coords.time.bounds = coords.time_bounds?.values ?? null;
  const products = {};
  await Promise.all(
    Object.entries(meta.products).map(async ([name, p]) => {
      products[name] = {
        dims: p.dims,
        shape: p.array.shape,
        data: await at(p.array),
        z_index: p.z_index || null,
        time_index: p.time_index || null,
        level_range: p.level_range || null,
        ref: p.array,
      };
    }),
  );
  return { id: meta.id, meta, coords, products };
}

/**
 * The baseline variable that `meta` describes, identical to the build's variable `pv`: the arrays
 * of the build with the description of the baseline, such as its statistics and checks.
 */
export const asBuild = (pv, meta) => pv && { ...pv, meta: { ...pv.meta, ...meta, coords: pv.meta.coords, products: pv.meta.products }, sameAsBuild: true };

/** Whether the decoded products `p` and `q` both exist and have the same shape. */
export const sameShape = (p, q) => Boolean(p?.shape && q?.shape && p.shape.join() === q.shape.join());

/** Decode every variable of a run from its whole blob. */
export async function decodeRun(doc, buf) {
  const index = runIndex(doc);
  const vars = new Map();
  for (const m of index.metas.values()) if (!m.same_as_build) vars.set(m.id, await decodeVariable(m, buf, 0));
  return { ...index, vars };
}

/**
 * Where the maps of stored time `si` lie in the blob.
 *
 * The maps of all levels at one time are one chunk. Returns { offset, bytes, length, codec }:
 * the offset and the size of the chunk in bytes, the number of its values, and its codec or null.
 */
export function mapBlock(maps, si) {
  const [nx, ny] = maps.shape;
  const nz = maps.shape.length === 4 ? maps.shape[2] : 1;
  const length = nx * ny * nz;
  const [offset, bytes] = maps.ref.chunks?.[si] ?? [maps.ref.offset + 4 * length * si, 4 * length];
  return { offset, bytes, length, codec: maps.ref.codec ?? null };
}

/** The values of the chunk `block` (see mapBlock), from `buf`, which holds the blob from `base` on. */
export const readBlock = (buf, block, base = 0) => stored(buf, block.offset - base, block.bytes, Float32Array, block.codec);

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
