// Fetching the files of the viewer directory, which Buildkite serves from the artifact host to a
// page of the same job for ten minutes after it opens (see docs/ci.md).

import { withToken } from "./access.js";

export class HttpError extends Error {
  constructor(status, url) {
    super(`${status} for ${url}`);
    this.status = status;
  }
}

/**
 * Fetch `url` as bytes, reporting to the handle `progress` of a ProgressBar, if given.
 *
 * Returns { status, buf, whole }, `whole` being the size of the whole file that a server reports
 * with the answer to a range request.
 */
export async function fetchBytes(url, { headers = {}, progress = null } = {}) {
  try {
    const r = await fetch(withToken(url), { credentials: "same-origin", headers });
    if (r.status === 401 || r.status === 403) dispatchEvent(new Event("access-expired"));
    if (!r.ok) throw new HttpError(r.status, url);
    progress?.size(Number(r.headers.get("Content-Length")) || 0);
    const whole = Number(/\/(\d+)$/.exec(r.headers.get("Content-Range") || "")?.[1]) || null;
    if (!r.body) return { status: r.status, buf: await r.arrayBuffer(), whole };
    const reader = r.body.getReader();
    const chunks = [];
    let n = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      n += value.length;
      progress?.advance(n);
    }
    const out = new Uint8Array(n);
    let o = 0;
    for (const c of chunks) {
      out.set(c, o);
      o += c.length;
    }
    return { status: r.status, buf: out.buffer, whole };
  } finally {
    progress?.end();
  }
}

/** What a reader can do about a failed load. */
export function explain(e) {
  if (e instanceof HttpError && (e.status === 401 || e.status === 403)) {
    return "Buildkite lets this page read its files for ten minutes after it is opened, and that time ran out. Select Refresh access at the top of the page to continue where you were.";
  }
  if (location.protocol === "file:") {
    return "The page reads its data with fetch, which browsers refuse for files opened from disk. Serve the directory, for example with node bin/serve.mjs, and open it from there.";
  }
  return `Could not load the data: ${e.message}`;
}
