// Serve a viewer directory on this computer, with HTTP range requests as Buildkite's artifact host
// answers them, so that the page fetches one variable at a time.
//
//     node bin/serve.mjs [DIR] [--port 8766] [--site SITE]
//
// It listens on 127.0.0.1 only and serves only files under DIR, and under SITE if given: the
// files of the page then come from SITE, such as the site/ directory beside this file, so that
// a change to the page shows on reload without packing the build again. Port 0 takes a free
// port; the first line of output names the address.

import { createServer } from "node:http";
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { resolve, join, extname, sep } from "node:path";

const args = process.argv.slice(2);
const option = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const port = Number(option("--port") ?? 8766);
const site = option("--site") && resolve(option("--site"));
const root = resolve(args.find((a, i) => !a.startsWith("--") && !args[i - 1]?.startsWith("--")) ?? ".");
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".json": "application/json", ".bin": "application/octet-stream" };

/** The file that `path` names under directory `dir`, or null outside it or where none exists. */
async function find(dir, path) {
  let file = resolve(join(dir, path));
  if (file !== dir && !file.startsWith(dir + sep)) return null;
  let info = await stat(file).catch(() => null);
  if (info?.isDirectory()) {
    file = join(file, "index.html");
    info = await stat(file).catch(() => null);
  }
  return info?.isFile() ? { file, info } : null;
}

const server = createServer(async (req, res) => {
  try {
    if (req.method !== "GET" && req.method !== "HEAD") return send(res, 405, "only GET and HEAD");
    const path = decodeURIComponent(new URL(req.url, "http://localhost").pathname);
    const found = (site && (await find(site, path))) || (await find(root, path));
    if (!found) return send(res, 404, "not found");
    const { file, info } = found;
    const headers = { "Content-Type": TYPES[extname(file)] || "application/octet-stream", "Accept-Ranges": "bytes", "Cache-Control": "no-cache" };
    const m = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || "");
    if (m) {
      const start = Number(m[1]);
      const end = Math.min(m[2] ? Number(m[2]) : info.size - 1, info.size - 1);
      if (start > end) return send(res, 416, "range not satisfiable", { "Content-Range": `bytes */${info.size}` });
      res.writeHead(206, { ...headers, "Content-Range": `bytes ${start}-${end}/${info.size}`, "Content-Length": end - start + 1 });
      return req.method === "HEAD" ? res.end() : createReadStream(file, { start, end }).pipe(res);
    }
    res.writeHead(200, { ...headers, "Content-Length": info.size });
    return req.method === "HEAD" ? res.end() : createReadStream(file).pipe(res);
  } catch (e) {
    send(res, 500, String(e));
  }
});
server.listen(port, "127.0.0.1", () => console.log(`serving ${root}${site ? ` with the page from ${site}` : ""} at http://127.0.0.1:${server.address().port}/`));

function send(res, code, text, extra = {}) {
  res.writeHead(code, { "Content-Type": "text/plain; charset=utf-8", ...extra });
  res.end(text + "\n");
}
