// End-to-end test of the page in a headless Chromium, driven over the DevTools protocol:
//
//     CHROME=/path/to/chrome-headless-shell node --test test/page.e2e.mjs
//
// It serves a packed build (VIEWER_OUTPUT, by default the fixture that test/runtests.jl writes) with
// the page in site/, opens the overview and one variable of every kind, and uses the controls:
// the modes, the logarithmic scale, the selection of a point on a map, a change of variable while
// a point loads over a slow network, the search and the theme.
// It fails on any error that the page reports. With SHOTS set to a directory, it writes a
// screenshot of each view there. Plotly comes from its CDN, so the test needs the network.

import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync, existsSync, mkdtempSync, mkdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

import { kindOf } from "../site/js/kinds.js";

const here = dirname(fileURLToPath(import.meta.url));
const viewer = process.env.VIEWER_OUTPUT || join(here, "fixture");
const chrome = process.env.CHROME;
const shots = process.env.SHOTS;
const skip = !chrome ? "CHROME is not set" : !existsSync(join(viewer, "manifest.json")) ? "no packed build" : false;

/** Start `cmd` and wait for the first output line that matches `re`; returns the process and the match. */
function start(cmd, args, re, stream = "stdout") {
  const proc = spawn(cmd, args, { stdio: ["ignore", "pipe", "pipe"] });
  return new Promise((ok, fail) => {
    let text = "";
    proc[stream].on("data", (d) => {
      text += d;
      const m = re.exec(text);
      if (m) ok({ proc, m });
    });
    proc.on("exit", (code) => fail(new Error(`${cmd} exited with ${code}: ${text}`)));
  });
}

/** A connection to one page over the DevTools protocol. */
class Page {
  constructor(ws) {
    this.ws = ws;
    this.seq = 0;
    this.pending = new Map();
    this.errors = [];
    this.handlers = new Map();
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.method && this.handlers.has(msg.method)) this.handlers.get(msg.method)(msg.params);
      if (msg.id) {
        const p = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        msg.error ? p.fail(new Error(msg.error.message)) : p.ok(msg.result);
      } else if (msg.method === "Runtime.exceptionThrown") {
        this.errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
      } else if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") {
        this.errors.push(msg.params.args.map((a) => a.value ?? a.description).join(" "));
      }
    };
  }

  static async open(url) {
    const ws = new WebSocket(url);
    await new Promise((ok, fail) => ((ws.onopen = ok), (ws.onerror = fail)));
    const page = new Page(ws);
    await page.send("Runtime.enable");
    await page.send("Page.enable");
    await page.send("Emulation.setDeviceMetricsOverride", { width: 1400, height: 1000, deviceScaleFactor: 1, mobile: false });
    return page;
  }

  /** Call `fn` with the parameters of each event `method` of the protocol. */
  on(method, fn) {
    this.handlers.set(method, fn);
  }

  send(method, params = {}) {
    const id = ++this.seq;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((ok, fail) => this.pending.set(id, { ok, fail }));
  }

  /** The value of expression `js` in the page. */
  async eval(js) {
    const r = await this.send("Runtime.evaluate", { expression: js, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(`${js}: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
    return r.result.value;
  }

  /** Wait until expression `js` is true in the page. */
  async until(js, what, timeout = 30000) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeout) {
      if (await this.eval(`Boolean(${js})`)) return;
      await new Promise((r) => setTimeout(r, 100));
    }
    throw new Error(`timed out waiting for ${what}`);
  }

  /** Click the center of the element that `selector` names, as a mouse does. */
  async click(selector, dx = 0.5, dy = 0.5) {
    const js = `(() => { const e = document.querySelector(${JSON.stringify(selector)}); e.scrollIntoView({ block: "center" }); const b = e.getBoundingClientRect(); return [b.x, b.y, b.width, b.height]; })()`;
    const r = await this.eval(js);
    const [x, y] = [r[0] + r[2] * dx, r[1] + r[3] * dy];
    for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) {
      await this.send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: type === "mouseMoved" ? 0 : 1 });
    }
  }

  async shot(name) {
    if (!shots) return;
    mkdirSync(shots, { recursive: true });
    const { data } = await this.send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(shots, `${name}.png`), Buffer.from(data, "base64"));
  }
}

/** One variable of each kind in the packed build: { kind: [run key, variable id] }. */
function variablesByKind() {
  const manifest = JSON.parse(readFileSync(join(viewer, "manifest.json"), "utf8"));
  const found = {};
  for (const r of manifest.runs) {
    const doc = JSON.parse(readFileSync(join(viewer, r.data), "utf8"));
    for (const m of doc.variables) found[kindOf(m)] ??= [r.key, m.id];
  }
  return found;
}

/** Serve the packed build with the page of site/, open a headless browser, and run `body`. */
async function session(body) {
  const server = await start("node", [join(here, "..", "bin", "serve.mjs"), viewer, "--site", join(here, "..", "site"), "--port", "0"], /at (http:\/\/127\.0\.0\.1:\d+\/)/);
  const profile = mkdtempSync(join(tmpdir(), "viewer-e2e-"));
  const browser = await start(chrome, ["--headless", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "about:blank"], /DevTools listening on (ws:\/\/[^\s]+)/, "stderr");
  try {
    const devtools = new URL(browser.m[1]);
    const targets = await (await fetch(`http://${devtools.host}/json/list`)).json();
    const page = await Page.open(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
    await body(page, server.m[1]);
    page.ws.close();
  } finally {
    browser.proc.kill();
    server.proc.kill();
  }
}

test("the page shows the overview and every kind of variable, and its controls work", { skip, timeout: 300000 }, () =>
  session(async (page, base) => {

    await page.send("Page.navigate", { url: base });
    await page.until(`document.querySelector("#matrix .main-svg") && document.querySelectorAll("#simlist a.sim").length`, "the overview");
    assert.match(await page.eval(`document.querySelector("h2.finding").textContent`), /simulation/);
    await page.shot("overview");

    const kinds = variablesByKind();
    const panelDrawn = `!document.querySelector("#varbody.stale") && document.querySelector("#plot-a .main-svg, #plot-a .note")`;
    for (const [kind, [key, id]] of Object.entries(kinds)) {
      await page.eval(`location.hash = ${JSON.stringify(`${key}/${id}`)}`);
      await page.until(`document.querySelector("#varbody .n")?.textContent.startsWith(${JSON.stringify(id)}) && ${panelDrawn}`, `${kind} ${id}`);
      if (kind.startsWith("map")) await page.until(`document.querySelector("#plot-a .main-svg")`, `the map of ${id}`);
      const notes = await page.eval(`[...document.querySelectorAll(".plotbox:not([hidden]) .note")].map((n) => n.textContent)`);
      assert.ok(!notes.some((t) => /failed to draw/.test(t)), `${kind} ${id}: ${notes.join("; ")}`);
      await page.shot(kind);
    }

    // A simulation whose output could not be read says why.
    const manifest = JSON.parse(readFileSync(join(viewer, "manifest.json"), "utf8"));
    const unread = manifest.runs.find((r) => !r.variables.length);
    if (unread) {
      await page.eval(`location.hash = ${JSON.stringify(unread.key)}`);
      await page.until(`document.querySelector("#varpanel .note") && document.querySelector(".sidepart.vars .note")`, `the notes on ${unread.key}`);
      assert.match(await page.eval(`document.querySelector(".sidepart.vars").textContent`), /Left out: /);
      assert.match(await page.eval(`document.querySelector("a.sim.on .meta").textContent`), /no output could be read/);
      await page.shot("unread");
    }

    // A map: the difference, the logarithmic scale, and a point selected on it.
    const map = kinds.map3d || kinds.map;
    if (map) {
      await page.eval(`location.hash = ${JSON.stringify(map.join("/"))}`);
      await page.until(`document.querySelector("#varbody .n")?.textContent.startsWith(${JSON.stringify(map[1])}) && document.querySelector("#plot-a .main-svg")`, "the map");
      await page.click(`[data-mode="diff"]`);
      await page.until(`document.querySelector("#cap-a").textContent.startsWith("difference") || document.querySelector("#plot-a .note")`, "the difference");
      await page.click(`[data-values="log"]`);
      await page.until(`/logarithmic/.test(document.querySelector("#cap-a").textContent) || document.querySelector("#plot-a .note")`, "the logarithmic scale");
      await page.click(`[data-mode="pr"]`);
      await page.click(`[data-values="linear"]`);
      await page.until(`document.querySelector("#cap-a").textContent.startsWith("this build")`, "this build");
      await page.click("#plot-a .nsewdrag", 0.4, 0.4);
      await page.until(`!document.querySelector("#box-e").hidden && document.querySelector("#plot-e .main-svg")`, "the time series at the selected point");
      assert.match(await page.eval(`document.querySelector("#cap-e").textContent`), /^Time series at /);
      await page.shot("probe");
      await page.click("#probeclear");
      await page.until(`document.querySelector("#box-e").hidden && !document.querySelector("#box-hint").hidden`, "the cleared point");

      // Another variable opened while the time series of a point loads, over a slow network and
      // with no map cached: the earlier view must not draw into the panels of the new one.
      const other = Object.entries(kinds).find(([k]) => !k.startsWith("map"));
      if (other) {
        const [key2, id2] = other[1];
        await page.eval("location.reload()");
        await page.until(`document.querySelector("#varbody .n")?.textContent.startsWith(${JSON.stringify(map[1])}) && document.querySelector("#plot-a .main-svg")`, "the map after a reload");
        await page.send("Network.enable");
        await page.send("Network.emulateNetworkConditions", { offline: false, latency: 1000, downloadThroughput: -1, uploadThroughput: -1 });
        await page.click("#plot-a .nsewdrag", 0.6, 0.6);
        await page.eval(`location.hash = ${JSON.stringify(`${key2}/${id2}`)}`);
        await page.until(`document.querySelector("#varbody .n")?.textContent.startsWith(${JSON.stringify(id2)}) && ${panelDrawn}`, "the other variable");
        await page.send("Network.emulateNetworkConditions", { offline: false, latency: 0, downloadThroughput: -1, uploadThroughput: -1 });
        await new Promise((r) => setTimeout(r, 6000));
        assert.equal(await page.eval(`document.querySelector("#plot-e")`), null, "no panel of the time series of a point");
      }
    }

    // The searches: the letters of a name in order find it, in the simulations and the variables.
    const [key] = Object.values(kinds)[0];
    const letters = key.replace(/_/g, "").slice(0, 6);
    await page.eval(`(() => { const f = document.querySelector("#simfilter"); f.value = ${JSON.stringify(letters)}; f.dispatchEvent(new Event("input")); })()`);
    assert.equal(await page.eval(`document.querySelector("#simlist a.sim .name")?.textContent`), key);
    await page.eval(`(() => { const f = document.querySelector("#varsearch"); f.value = "zzzzqq"; f.dispatchEvent(new Event("input")); })()`);
    assert.match(await page.eval(`document.querySelector("#varlist").textContent`), /No variable matches/);

    // The theme: dark, then back to the system setting.
    await page.click(`[data-theme="dark"]`);
    await page.until(`document.documentElement.dataset.theme === "dark"`, "the dark theme");
    await page.shot("dark");
    await page.click(`[data-theme="system"]`);

    // The overview again, from the link in the left column.
    await page.click("a.back");
    await page.until(`document.querySelector("#matrix .main-svg")`, "the overview again");
    assert.deepEqual(page.errors, []);
  }));

test("Refresh access opens the page again with the view it left", { skip, timeout: 300000 }, () =>
  session(async (page, base) => {
    const map = variablesByKind().map3d || variablesByKind().map;
    if (!map) return;
    // The manifest as Buildkite's step writes it: the page's own address, here with a token that
    // expires in five minutes, as the artifact host gives it.
    const b64 = (o) => Buffer.from(JSON.stringify(o)).toString("base64url");
    const token = `${b64({ alg: "none" })}.${b64({ exp: Math.floor(Date.now() / 1000) + 300 })}.x`;
    const manifest = JSON.parse(readFileSync(join(viewer, "manifest.json"), "utf8"));
    manifest.self_url = `${base}index.html?jwt=${token}`;
    await page.send("Fetch.enable", { patterns: [{ urlPattern: "*manifest.json" }] });
    page.on("Fetch.requestPaused", ({ requestId, request }) => {
      if (new URL(request.url).pathname !== "/manifest.json") return page.send("Fetch.continueRequest", { requestId });
      const body = Buffer.from(JSON.stringify(manifest)).toString("base64");
      const headers = [{ name: "Content-Type", value: "application/json" }];
      return page.send("Fetch.fulfillRequest", { requestId, responseCode: 200, responseHeaders: headers, body });
    });

    const drawn = `document.querySelector("#varbody .n")?.textContent.startsWith(${JSON.stringify(map[1])}) && document.querySelector("#plot-a .main-svg")`;
    await page.send("Page.navigate", { url: `${base}#${map.join("/")}` });
    await page.until(drawn, "the map");
    // Opened without a token, the page offers the button but shows no time.
    assert.equal(await page.eval(`document.querySelector("#refresh").hidden`), false);
    assert.equal(await page.eval(`document.querySelector("#access-left").hidden`), true);

    // A point first, while the map is drawn, then the difference, which can be zero everywhere and
    // then shows a sentence in place of the map, and the first time.
    await page.click("#plot-a .nsewdrag", 0.4, 0.4);
    await page.until(`!document.querySelector("#box-e").hidden`, "the selected point");
    await page.click(`[data-mode="diff"]`);
    await page.eval(`(() => { const t = document.querySelector("#time"); if (t) { t.value = 0; t.dispatchEvent(new Event("input")); } })()`);
    const before = await page.eval(`document.querySelector("#time")?.value ?? null`);

    await page.click("#refresh");
    const again = `document.querySelector("#varbody .n")?.textContent.startsWith(${JSON.stringify(map[1])}) && document.querySelector("#plot-a .main-svg, #plot-a .note")`;
    await page.until(`location.search.includes("jwt=") && ${again}`, "the page opened again");
    await page.until(`!document.querySelector("#box-e").hidden && document.querySelector("#plot-e .main-svg")`, "the selected point again");
    assert.equal(await page.eval(`document.querySelector('[data-mode="diff"]').getAttribute("aria-pressed")`), "true");
    assert.equal(await page.eval(`document.querySelector("#time")?.value ?? null`), before);
    assert.match(await page.eval(`document.querySelector("#access-left").textContent`), /^Access for about [45] min$/);
    assert.equal(await page.eval(`document.querySelector("#refresh").classList.contains("low")`), false);
    await page.shot("access");

    // A refused request ends the access, whatever the clock says.
    await page.eval(`dispatchEvent(new Event("access-expired"))`);
    assert.equal(await page.eval(`document.querySelector("#access-left").textContent`), "Access to the data ran out");
    assert.equal(await page.eval(`document.querySelector("#refresh").classList.contains("expired")`), true);
    assert.deepEqual(page.errors, []);
  }));
