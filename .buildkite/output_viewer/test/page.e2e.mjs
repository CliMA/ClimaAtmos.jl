// Tests of the page in a headless Chromium, driven over the DevTools protocol:
//
//     CHROME=/path/to/chrome-headless-shell node --test test/page.e2e.mjs
//
// Each test serves a packed build (VIEWER_OUTPUT, by default the fixture that test/runtests.jl
// writes) with the page in site/, uses the page as a reader does, and fails on any error that the
// page reports. With SHOTS set to a directory, the tests write a screenshot of each view there.
// Plotly comes from its CDN, so the tests need the network.

import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync, existsSync, mkdtempSync, mkdirSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

import { kindOf } from "../site/js/kinds.js";
import { variableInfo } from "../site/js/compare.js";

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
    // A browser that quits fails the requests that wait for it, rather than leave them waiting.
    ws.onclose = () => {
      for (const p of this.pending.values()) p.fail(new Error("the connection to the browser closed"));
      this.pending.clear();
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

  /** The box of the element that `selector` names, scrolled to the middle of the window, as [x, y, width, height]. */
  rect(selector) {
    return this.eval(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); e.scrollIntoView({ block: "center" }); const b = e.getBoundingClientRect(); return [b.x, b.y, b.width, b.height]; })()`);
  }

  /** The point at the fractions `fx` and `fy` of the element that `selector` names. */
  async at(selector, fx = 0.5, fy = 0.5) {
    const [x, y, w, h] = await this.rect(selector);
    return [x + w * fx, y + h * fy];
  }

  /** Click at a fraction of the element that `selector` names, by default its center, as a mouse does. */
  async click(selector, fx = 0.5, fy = 0.5) {
    const [x, y] = await this.at(selector, fx, fy);
    for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) {
      await this.send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: type === "mouseMoved" ? 0 : 1 });
    }
  }

  /** Double click at a fraction of the element that `selector` names, as a reader does. */
  async dblclick(selector, fx = 0.5, fy = 0.5) {
    const [x, y] = await this.at(selector, fx, fy);
    await this.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    for (const clickCount of [1, 2]) {
      for (const type of ["mousePressed", "mouseReleased"]) await this.send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount });
    }
  }

  /** Move the mouse to the center of the element that `selector` names. */
  async hover(selector) {
    const [x, y] = await this.at(selector);
    await this.send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
  }

  /** Drag the mouse within the element that `selector` names, from one fraction of it to another. */
  async drag(selector, fx1, fy1, fx2, fy2) {
    const [x, y, w, h] = await this.rect(selector);
    const [x1, y1, x2, y2] = [x + w * fx1, y + h * fy1, x + w * fx2, y + h * fy2];
    await this.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x1, y: y1 });
    await this.send("Input.dispatchMouseEvent", { type: "mousePressed", x: x1, y: y1, button: "left", clickCount: 1 });
    for (let k = 1; k <= 8; k++) await this.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x1 + ((x2 - x1) * k) / 8, y: y1 + ((y2 - y1) * k) / 8, button: "left", buttons: 1 });
    await this.send("Input.dispatchMouseEvent", { type: "mouseReleased", x: x2, y: y2, button: "left", clickCount: 1 });
  }

  /** Set the value of the input that `selector` names, and send `event`, as a reader's change does. */
  set(selector, value, event = "input") {
    return this.eval(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); e.value = ${JSON.stringify(String(value))}; e.dispatchEvent(new Event(${JSON.stringify(event)}, { bubbles: true })); })()`);
  }

  /** Wait for two frames, after which the page has laid out and painted what changed. */
  frames() {
    return this.eval(`new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)))`);
  }

  /** Open the address `url` of the page. */
  goto(url) {
    return this.send("Page.navigate", { url });
  }

  /** Wait until the view of variable `id` has drawn its first panel and `extra` holds. */
  shows(id, extra = "true", what = id) {
    return this.until(`${drawn(id)} && (${extra})`, what);
  }

  /** Open the view of variable `id` of run `key` by its address, and wait until it is drawn and `extra` holds. */
  async show(key, id, extra = "true") {
    await this.eval(`location.hash = ${JSON.stringify(`${key}/${id}`)}`);
    await this.shows(id, `location.hash === ${JSON.stringify(`#${key}/${id}`)} && (${extra})`, `${id} of ${key}`);
  }

  /** Press the key `key` (Escape, Enter, or an arrow key such as ArrowRight). */
  async key(key) {
    const code = { Tab: 9, Escape: 27, Enter: 13, ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40 }[key];
    const text = key === "Enter" ? { text: "\r" } : {};
    await this.send("Input.dispatchKeyEvent", { type: text.text ? "keyDown" : "rawKeyDown", key, windowsVirtualKeyCode: code, ...text });
    await this.send("Input.dispatchKeyEvent", { type: "keyUp", key, windowsVirtualKeyCode: code });
  }

  async shot(name) {
    if (!shots) return;
    mkdirSync(shots, { recursive: true });
    const { data } = await this.send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(shots, `${name}.png`), Buffer.from(data, "base64"));
  }
}

/** Whether the view of variable `id` is in place and its first panel drawn, as an expression in the page. */
const drawn = (id) => `document.querySelector("#facts")?.textContent.startsWith(${JSON.stringify(id)}) && !document.querySelector("#varbody.stale") && document.querySelector("#plot-a .main-svg, #plot-a .note")`;

/**
 * The packed build, read once: its manifest, its first baseline and the manifest of that, the
 * variable descriptions of each run, and one variable of each kind as [run key, variable id].
 */
function readBuild() {
  const manifest = JSON.parse(readFileSync(join(viewer, "manifest.json"), "utf8"));
  const b0 = manifest.baselines?.[0] ?? null;
  const base = b0 ? JSON.parse(readFileSync(join(viewer, b0.path, "manifest.json"), "utf8")) : null;
  const docs = new Map(manifest.runs.map((r) => [r.key, JSON.parse(readFileSync(join(viewer, r.data), "utf8")).variables]));
  const kinds = {};
  for (const [key, vars] of docs) for (const m of vars) kinds[kindOf(m)] ??= [key, m.id];
  return { manifest, b0, base, docs, kinds };
}
const build = skip ? null : readBuild();
const kinds = build?.kinds ?? {};
const map = kinds.map3d || kinds.map;

/** The `skip` option of a test that needs `needed`, with the reason `why` where it is missing. */
const unless = (needed, why) => skip || (!needed && why);

/** A token as the artifact host gives it, which expires in `seconds`. */
function token(seconds) {
  const b64 = (o) => Buffer.from(JSON.stringify(o)).toString("base64url");
  return `${b64({ alg: "none" })}.${b64({ exp: Math.floor(Date.now() / 1000) + seconds })}.x`;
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
    const done = browser.proc.exitCode !== null || browser.proc.signalCode !== null;
    const exited = done ? Promise.resolve() : new Promise((ok) => browser.proc.once("exit", ok));
    browser.proc.kill();
    server.proc.kill();
    await exited;
    rmSync(profile, { recursive: true, force: true });
  }
}

test("the overview lists the simulations that changed, and its tables answer the keyboard", { skip, timeout: 300000 }, () =>
  session(async (page, base) => {
    await page.goto(base);
    await page.until(`document.querySelector("#allout") && document.querySelectorAll("#simlist a.sim").length`, "the overview");
    assert.match(await page.eval(`document.querySelector("h2.finding").textContent`), /simulation/);
    await page.shot("overview");
    // The table of changes holds the simulations of the baseline with a variable that differs
    // from it or that it does not have.
    const { manifest, b0 } = build;
    const baseRuns = new Map((build.base?.runs ?? []).map((r) => [r.key, r]));
    const changed = manifest.runs
      .filter((r) => baseRuns.has(r.key) && r.variables.some((v) => ["differs", "new"].includes(variableInfo(r, v.id, b0.key, baseRuns.get(r.key)).status)))
      .map((r) => r.key)
      .sort();
    assert.deepEqual(await page.eval(`[...document.querySelectorAll(".changes tbody th.rn a")].map((a) => a.textContent)`), changed);
    if (changed.length) {
      // A cell under the pointer shows what it holds and marks its row; from the name of a
      // simulation the arrow keys reach its cells, and Enter opens one.
      await page.hover(".changes td.c a");
      await page.until(`!document.querySelector(".gridtip").hidden`, "the tooltip of a cell");
      assert.equal(await page.eval(`document.querySelector(".gridtip").textContent`), await page.eval(`document.querySelector(".changes td.c a").getAttribute("aria-label")`));
      assert.equal(await page.eval(`document.querySelector(".changes tbody tr").classList.contains("hot")`), true);
      await page.eval(`document.querySelector(".changes th.rn a").focus()`);
      await page.key("ArrowRight");
      assert.equal(await page.eval(`document.activeElement.matches(".changes td.c a")`), true);
      await page.key("ArrowLeft");
      assert.equal(await page.eval(`document.activeElement.matches(".changes th.rn a")`), true);
      await page.key("ArrowRight");
      // Down and Up return to the same cell, as a vertical walk keeps its column.
      const start = await page.eval(`document.activeElement.getAttribute("href")`);
      await page.key("ArrowDown");
      await page.key("ArrowUp");
      assert.equal(await page.eval(`document.activeElement.getAttribute("href")`), start);
      await page.key("Enter");
      await page.until(`location.hash === ${JSON.stringify(start)} && document.querySelector("#facts")`, "the variable opened by the keyboard");
      await page.eval(`history.back()`);
      await page.until(`document.querySelector("#allout")`, "the overview after the variable");
      // The focus returns to the cell that opened the variable.
      await page.until(`document.activeElement?.getAttribute("href") === ${JSON.stringify(start)}`, "the focus on the cell followed");
    }
    // A switch of the baseline from the keyboard leaves the focus on the button pressed.
    if ((manifest.baselines?.length ?? 0) > 1) {
      const other = manifest.baselines[1].key;
      await page.eval(`document.querySelector('[data-base="${other}"]').focus()`);
      await page.key("Enter");
      await page.until(`document.activeElement?.dataset?.base === ${JSON.stringify(other)}`, "the focus on the baseline chosen");
      await page.key("Tab");
      await page.eval(`document.querySelector('[data-base="${b0.key}"]').click()`);
    }
    // The table of all output opens folded where a baseline is selected, and stays open once
    // opened; a cell opens its variable.
    assert.equal(await page.eval(`document.querySelector("#allout").open`), !b0);
    if (!(await page.eval(`document.querySelector("#allout").open`))) await page.click("#allout summary");
    await page.until(`document.querySelector("#allout table td.c a")`, "the table of all output");
    const cell = await page.eval(`document.querySelector("#allout td.c a").getAttribute("href")`);
    await page.click("#allout td.c a");
    await page.until(`location.hash === ${JSON.stringify(cell)} && document.querySelector("#facts")`, "the variable of a cell");
    assert.deepEqual(page.errors, []);
  }));

test("every kind of variable draws its panels, and a simulation without output says why", { skip, timeout: 300000 }, () =>
  session(async (page, base) => {
    await page.goto(base);
    await page.until(`document.querySelectorAll("#simlist a.sim").length`, "the overview");
    for (const [kind, [key, id]] of Object.entries(kinds)) {
      await page.show(key, id, kind.startsWith("map") ? `document.querySelector("#plot-a .main-svg")` : "true");
      const notes = await page.eval(`[...document.querySelectorAll(".plotbox:not([hidden]) .note")].map((n) => n.textContent)`);
      assert.ok(!notes.some((t) => /failed to draw/.test(t)), `${kind} ${id}: ${notes.join("; ")}`);
      await page.shot(kind);
    }
    // The searches: the letters of a name in order find it, in the simulations and the variables.
    const listed = `[...document.querySelectorAll("#simlist a.sim .name")].map((n) => n.textContent)`;
    const names = await page.eval(listed);
    const last = names.at(-1);
    await page.set("#simfilter", last.replace(/_/g, ""));
    const found = await page.eval(listed);
    assert.ok(found[0] === last && found.length < names.length, `${found.length} of ${names.length} simulations for ${last}`);
    await page.set("#varsearch", "zzzzqq");
    assert.match(await page.eval(`document.querySelector("#varlist").textContent`), /No variable matches/);
    await page.set("#simfilter", "");
    await page.set("#varsearch", "");
    const unread = build.manifest.runs.find((r) => !r.variables.length);
    if (unread) {
      await page.eval(`location.hash = ${JSON.stringify(unread.key)}`);
      await page.until(`document.querySelector("#varpanel .note") && document.querySelector(".sidepart.vars .note")`, `the notes on ${unread.key}`);
      assert.match(await page.eval(`document.querySelector(".sidepart.vars").textContent`), /No variable of this simulation could be read/);
      // The view of the simulation lists the reasons.
      assert.ok(await page.eval(`document.querySelectorAll("#varpanel .note li").length`) > 0, "the reasons");
      assert.match(await page.eval(`document.querySelector("a.sim.on .meta").textContent`), /no output could be read/);
      await page.shot("unread");
    }
    // The theme: dark, then back to the system setting.
    await page.click(`[data-theme="dark"]`);
    await page.until(`document.documentElement.dataset.theme === "dark"`, "the dark theme");
    await page.shot("dark");
    await page.click(`[data-theme="system"]`);
    // The overview again, from the link in the left column.
    await page.click("a.back");
    await page.until(`document.querySelector("#allout")`, "the overview again");
    assert.deepEqual(page.errors, []);
  }));

test("the Display panel of a map sets the scales, the range, the colormap and the projection, and restores the defaults", { skip: unless(map, "no map in this build"), timeout: 300000 }, () =>
  session(async (page, base) => {
    await page.goto(`${base}#${map.join("/")}`);
    await page.shows(map[1], `document.querySelector("#plot-a .main-svg")`);
    // The figures start near the top of the window: the headers take little height.
    await page.eval("scrollTo(0, 0)");
    assert.ok(await page.eval(`document.querySelector("header.top").getBoundingClientRect().height`) < 90, "the header of the build is low");
    assert.ok(await page.eval(`document.querySelector("#plot-a").getBoundingClientRect().top`) < 360, "the map starts in the upper part of the window");
    // The buttons of Plotly's toolbar have their names as titles, which the browser shows, and
    // Plotly draws no tooltip of its own.
    const buttons = await page.eval(`[...document.querySelectorAll("#plot-a .modebar-btn")].map((b) => [b.title === b.dataset.title && b.getAttribute("aria-label") === b.dataset.title, getComputedStyle(b, "::after").content])`);
    assert.ok(buttons.length > 0 && buttons.every(([named, after]) => named && after === "none"), JSON.stringify(buttons));

    await page.click(`[data-mode="diff"]`);
    await page.until(`document.querySelector("#cap-a").textContent.startsWith("difference") || document.querySelector("#plot-a .note")`, "the difference");
    // The scales are in the Display panel; a logarithmic scale shows as a button in the toolbar
    // that returns it to linear.
    assert.equal(await page.eval(`document.querySelector("#settings").hidden`), true);
    await page.click("#settingsbtn");
    assert.equal(await page.eval(`document.querySelector("#settingsbtn").getAttribute("aria-expanded")`), "true");
    await page.click(`[data-values="log"]`);
    await page.until(`/logarithmic|zero everywhere/.test(document.querySelector("#cap-a").textContent) || document.querySelector("#plot-a .note")`, "the logarithmic scale");
    assert.equal(await page.eval(`Boolean(document.querySelector('#resets [data-reset="values"]'))`), true);
    await page.key("Escape");
    await page.until(`document.querySelector("#settings").hidden`, "the panel closed by Escape");
    await page.click(`[data-mode="pr"]`);
    await page.click(`#resets [data-reset="values"]`);
    await page.until(`document.querySelector("#cap-a").textContent.startsWith("this build") && !/logarithmic/.test(document.querySelector("#cap-a").textContent)`, "this build on a linear scale");
    assert.equal(await page.eval(`document.querySelector("#resets").children.length`), 0);

    // A color range set by hand holds for the map alone, says so in its caption, and shows as a
    // button that returns the automatic range.
    await page.click("#settingsbtn");
    assert.notEqual(await page.eval(`document.querySelector("#cmin").placeholder`), "auto");
    await page.set("#cmin", "0", "change");
    await page.until(`/color range set by hand/.test(document.querySelector("#cap-a").textContent)`, "the range set by hand");
    if (await page.eval(`Boolean(document.querySelector("#cap-b"))`)) {
      assert.doesNotMatch(await page.eval(`document.querySelector("#cap-b").textContent`), /set by hand/);
    }
    // A press on the map while the panel is open closes the panel and selects no point.
    await page.click("#plot-a .nsewdrag", 0.4, 0.4);
    await page.frames();
    assert.equal(await page.eval(`document.querySelector("#settings").hidden`), true);
    assert.equal(await page.eval(`document.querySelector("#box-e").hidden`), true);
    assert.equal(await page.eval(`document.querySelector("#plot-a")._fullData.some((t) => t.mode === "markers")`), false, "no ring of a point");
    await page.click(`#resets [data-reset="range"]`);
    await page.until(`!/set by hand/.test(document.querySelector("#cap-a").textContent)`, "the automatic range");

    await page.click("#settingsbtn");
    // A logarithmic height keeps the axis of the zonal mean on its levels; the mark of the level
    // must not stretch it.
    if (await page.eval(`Boolean(document.querySelector('[data-vertical="log"]') && document.querySelector("#plot-b"))`)) {
      await page.click(`[data-vertical="log"]`);
      await page.until(`document.querySelector("#plot-b")._fullLayout?.yaxis.type === "log"`, "the logarithmic height");
      const range = await page.eval(`document.querySelector("#plot-b")._fullLayout.yaxis.range`);
      assert.ok(range[0] > -4 && range[1] < 4, `the logarithmic height axis spans ${range}`);
    }
    await page.click(`[data-values="log"]`);
    await page.click("#mapgrid");
    assert.equal(await page.eval(`document.querySelector("#settingsbtn").classList.contains("changed")`), true);
    // The menus of the colormap and of the projection show the item under the pointer, and keep
    // only an item chosen; Escape closes a menu and leaves the panel open.
    const first = `JSON.stringify(document.querySelector("#plot-a")._fullData[0].colorscale[0])`;
    const viridis = await page.eval(first);
    const listOpen = `document.querySelector("#cmap-list").matches(":popover-open")`;
    await page.click("#cmap");
    await page.hover('#cmap-list [data-value="magma"]');
    await page.until(`${first} !== ${JSON.stringify(viridis)}`, "the colormap under the pointer");
    await page.key("Escape");
    await page.until(`${first} === ${JSON.stringify(viridis)} && !${listOpen} && !document.querySelector("#settings").hidden`, "the colormap in force again");
    // A press on the button of an open list closes it without opening it again, and a press
    // elsewhere in the panel closes it and returns to the colormap in force.
    await page.click("#cmap");
    await page.until(listOpen, "the list open");
    await page.click("#cmap");
    await page.frames();
    assert.equal(await page.eval(listOpen), false, "the list closed by its button");
    await page.click("#cmap");
    await page.hover('#cmap-list [data-value="magma"]');
    await page.until(`${first} !== ${JSON.stringify(viridis)}`, "the colormap under the pointer again");
    await page.click("#settings .setname");
    await page.until(`${first} === ${JSON.stringify(viridis)} && !${listOpen} && !document.querySelector("#settings").hidden`, "the list closed by a press outside it");
    // A list opened by a click that does not focus its button, as in Safari and Firefox, passes
    // Tab on from its button.
    await page.eval(`document.querySelector("#cmin").focus()`);
    await page.eval(`document.querySelector("#cmap").click()`);
    await page.until(listOpen, "the list opened by a click");
    await page.key("ArrowDown");
    await page.key("Tab");
    await page.until(`!${listOpen}`, "the list closed by Tab");
    assert.equal(await page.eval(`document.activeElement.id`), "creverse", "the focus after the button of the list");
    await page.until(`${first} === ${JSON.stringify(viridis)}`, "the colormap in force after Tab");
    if (await page.eval(`Boolean(document.querySelector("#projection"))`)) {
      const type = `(document.querySelector("#plot-a")._fullLayout.geo?.projection.type ?? "flat")`;
      await page.click("#projection");
      await page.hover('#projection-list [data-value="mollweide"]');
      await page.until(`${type} === "mollweide"`, "the projection under the pointer");
      await page.hover("#cap-a");
      await page.until(`${type} === "flat"`, "the projection in force after the pointer left the list");
      await page.click('#projection-list [data-value="north pole"]');
      await page.until(`${type} === "orthographic" && !document.querySelector("#projection-list").matches(":popover-open")`, "the projection chosen");
      assert.equal(await page.eval(`document.querySelector("#plot-a")._fullLayout.geo.projection.rotation.lat`), 90);
      assert.equal(await page.eval(`document.querySelector("#projection .choosetext").textContent`), "Globe over the North Pole");
    }
    // Restore the defaults undoes every display setting, and the Display button loses its mark.
    await page.click("#setdefaults");
    await page.until(`!document.querySelector("#settingsbtn").classList.contains("changed") && !/logarithmic/.test(document.querySelector("#cap-a").textContent)`, "the defaults");
    assert.equal(await page.eval(`document.querySelector("#mapgrid").checked`), false);
    if (await page.eval(`Boolean(document.querySelector("#projection"))`)) {
      await page.until(`!document.querySelector("#plot-a")._fullLayout.geo && document.querySelector("#projection .choosetext").textContent === "Longitude-latitude grid"`, "the default projection");
    }
    assert.equal(await page.eval(`document.querySelector("#resets").children.length`), 0);
    await page.click("#setclose");
    assert.equal(await page.eval(`document.querySelector("#settings").hidden`), true);
    assert.deepEqual(page.errors, []);
  }));

test("a point selected on a map shows its time series, and the captions keep the plots in place", { skip: unless(map, "no map in this build"), timeout: 300000 }, () =>
  session(async (page, base) => {
    await page.goto(`${base}#${map.join("/")}`);
    await page.shows(map[1], `document.querySelector("#plot-a .main-svg")`);
    await page.click("#plot-a .nsewdrag", 0.4, 0.4);
    await page.until(`!document.querySelector("#box-e").hidden && document.querySelector("#plot-e .main-svg")`, "the time series at the selected point");
    assert.match(await page.eval(`document.querySelector("#cap-e").textContent`), /^Time series at /);
    // With the plots narrowed so that the caption of the map wraps, no step of the level moves
    // the map, because the caption takes the height of its longest text in the view.
    const top = (x) => `Math.round(document.querySelector("#plot-${x}").getBoundingClientRect().top)`;
    const levels = await page.eval(`Number(document.querySelector("#level")?.max ?? -1) + 1`);
    if (levels > 1) {
      await page.eval(`document.querySelector(".plots").style.width = "320px"`);
      const tops = [];
      for (let li = 0; li < levels; li++) {
        await page.set("#level", li);
        await page.until(`document.querySelector("#cap-a").textContent.includes(document.querySelector("#levelval").textContent.split(", ")[0])`, `the map at level ${li}`);
        await page.frames();
        tops.push(await page.eval(top("a")));
      }
      assert.equal(new Set(tops).size, 1, `the map moves between levels: ${tops}`);
      await page.eval(`document.querySelector(".plots").style.width = ""`);
      await page.frames();
    }
    // A caption keeps the height of its longest text, and the plots of one row start at the same
    // height.
    const before = await page.eval(top("a"));
    await page.eval(`document.querySelector("#cap-a").textContent += " and a longer caption".repeat(30)`);
    await page.until(`${top("a")} > ${before}`, "the plot below a longer caption");
    await page.frames();
    const grown = await page.eval(top("a"));
    await page.eval(`document.querySelector("#cap-a").textContent = "a short caption"`);
    await page.frames();
    assert.equal(await page.eval(top("a")), grown, "the plot stays where the longer caption put it");
    const beside = (await page.eval(`!document.querySelector("#box-d").hidden`)) ? "d" : "e";
    if (await page.eval(`document.querySelector("#box-a").offsetTop === document.querySelector("#box-${beside}").offsetTop`)) {
      assert.equal(await page.eval(top(beside)), grown, "the plot beside the map starts at the same height");
    }
    await page.shot("probe");
    await page.click("#probeclear");
    await page.until(`document.querySelector("#box-e").hidden && !document.querySelector("#box-hint").hidden`, "the cleared point");
    assert.deepEqual(page.errors, []);
  }));

// Two maps of one simulation on one grid with three or more stored times, so that a point stays
// from one to the other and its data need a request for each time.
const twoMaps = (() => {
  for (const [key, vars] of build?.docs ?? []) {
    const maps = vars.filter((v) => kindOf(v).startsWith("map") && v.products.maps.time_index.length >= 3);
    for (const a of maps) {
      const b = maps.find((v) => v !== a && v.products.maps.array.shape.join() === a.products.maps.array.shape.join());
      if (b) return { key, first: a, second: b };
    }
  }
  return null;
})();
test("a variable opened while the data of a point load keeps the earlier view out of its panels", { skip: unless(twoMaps, "no two maps on one grid in one simulation"), timeout: 300000 }, () =>
  session(async (page, base) => {
    const { key, first, second } = twoMaps;
    // The maps of the first variable are held back until the second is drawn, so that they arrive
    // after it, as over a slow network.
    const maps = first.products.maps.array;
    const [lo, hi] = [maps.offset, maps.offset + (maps.bytes ?? 4 * maps.length)];
    const held = [];
    let holding = false;
    await page.send("Fetch.enable", { patterns: [{ urlPattern: `${base}data/${key}.bin*` }] });
    page.on("Fetch.requestPaused", ({ requestId, request }) => {
      const from = Number(/bytes=(\d+)-/.exec(request.headers.Range ?? request.headers.range ?? "")?.[1] ?? -1);
      if (holding && from >= lo && from < hi) return held.push(requestId);
      return page.send("Fetch.continueRequest", { requestId });
    });
    // Every map that the store has asked for has arrived.
    const settled = `(async () => { const { store } = await import("./js/state.js"); await Promise.all([...store.maps.values()].map((e) => e.promise.catch(() => null))); })()`;
    await page.goto(`${base}#${key}/${first.id}`);
    await page.shows(first.id, `document.querySelector("#plot-a .main-svg")`);
    await page.eval(settled);
    holding = true;
    await page.click("#plot-a .nsewdrag", 0.6, 0.6);
    for (let t = 0; !held.length && t < 300; t++) await new Promise((r) => setTimeout(r, 100));
    assert.ok(held.length > 0, "the maps of the point are held");
    // The point stays, and the second variable draws its own time series at it.
    await page.show(key, second.id, `document.querySelector("#plot-e .main-svg")`);
    const series = `JSON.stringify([document.querySelector("#cap-e").textContent, document.querySelector("#plot-e")._fullData.map((t) => [...t.y])])`;
    const before = await page.eval(series);
    holding = false;
    for (const requestId of held) await page.send("Fetch.continueRequest", { requestId });
    await page.eval(settled);
    await page.frames();
    assert.equal(await page.eval(series), before, "the time series of the second variable");
    assert.ok(await page.eval(drawn(second.id)), "the view of the second variable");
    assert.deepEqual(page.errors, []);
  }));

test("the zoom of time stays for the next variable where the reader keeps it, and a profile holds its axis over time", { skip: unless(kinds.map3d && kinds.profile, "no map with levels and profile in this build"), timeout: 300000 }, () =>
  session(async (page, base) => {
    const [map3d, prof] = [kinds.map3d, kinds.profile];
    const range = (x) => `JSON.stringify(document.querySelector("#plot-${x}")._fullLayout.xaxis.range.map((v) => +(+v).toPrecision(4)))`;
    await page.goto(`${base}#${map3d.join("/")}`);
    // The map arrives after the time series and moves it, so the drag waits for both.
    const settled = async (what) => {
      await page.shows(map3d[1], `document.querySelector("#plot-c .main-svg") && document.querySelector("#plot-a .main-svg")`, what);
      await page.eval(`document.querySelector("#box-c").scrollIntoView({ block: "center" })`);
      await page.frames();
    };
    await settled("the map and its time series");
    await page.drag("#plot-c .nsewdrag", 0.3, 0.5, 0.7, 0.5);
    await page.until(`!document.querySelector("#plot-c")._fullLayout.xaxis.autorange`, "the zoom of time");
    const zoomed = await page.eval(range("c"));
    // Without the box, the next variable starts with its own time axis.
    await page.show(prof[0], prof[1], `document.querySelector("#plot-a .main-svg")`);
    assert.notEqual(await page.eval(range("a")), zoomed);
    // A profile keeps one value axis over all times.
    if (await page.eval(`Boolean(document.querySelector("#time"))`)) {
      const at = async (i) => {
        await page.set("#time", i);
        await page.frames();
        return page.eval(range("b"));
      };
      assert.equal(await at(0), await at(await page.eval(`document.querySelector("#time").max`)));
    }
    // With the box, the zoom of time made on one variable stays for the next.
    await page.eval(`location.hash = ${JSON.stringify(map3d.join("/"))}`);
    await settled("the map again");
    await page.click("#settingsbtn");
    await page.click("#keepzoom");
    await page.key("Escape");
    await settled("the map with the panel closed");
    await page.drag("#plot-c .nsewdrag", 0.3, 0.5, 0.7, 0.5);
    await page.until(`!document.querySelector("#plot-c")._fullLayout.xaxis.autorange`, "the zoom of time again");
    const kept = await page.eval(range("c"));
    const unit = await page.eval(`document.querySelector("#plot-c").shared.xaxis`);
    await page.show(prof[0], prof[1], `document.querySelector("#plot-a .main-svg")`);
    // The zoom stays only for an axis of the same meaning and unit, such as time in hours.
    if ((await page.eval(`document.querySelector("#plot-a").shared.xaxis`)) === unit) assert.equal(await page.eval(range("a")), kept);
    else assert.notEqual(await page.eval(range("a")), kept);
    assert.deepEqual(page.errors, []);
  }));

test("a map that covers every longitude continues around the globe when dragged, and a point is selected on the cubed sphere", { skip: unless(map, "no map in this build"), timeout: 300000 }, () =>
  session(async (page, base) => {
    await page.goto(`${base}#${map.join("/")}`);
    await page.shows(map[1], `document.querySelector("#plot-a .main-svg")`);
    await page.eval(`document.querySelector("#box-a").scrollIntoView({ block: "center" })`);
    const wrap = JSON.parse(await page.eval(`JSON.stringify(document.querySelector("#plot-a").wrap)`));
    const range = (axis = "xaxis") => `document.querySelector("#plot-a")._fullLayout.${axis}.range`;
    const json = (js) => `JSON.stringify(${js}.map((v) => +(+v).toPrecision(6)))`;
    if (wrap) {
      const width = await page.eval(`${range()}[1] - ${range()}[0]`);
      const lat = await page.eval(json(range("yaxis")));
      const middle = `(() => { const r = ${range()}; const c = (r[0] + r[1]) / 2; return c >= ${wrap.start} && c < ${wrap.start + 360}; })()`;
      // Six drags over most of the width move the view east, and six move it back, a little off
      // the horizontal. After each drag the view is in the middle copy, keeps its width and its
      // latitudes, and has its ticks labeled from -180 to 180.
      for (const [from, to] of [...Array(6).fill([0.95, 0.05]), ...Array(6).fill([0.05, 0.95])]) {
        const before = await page.eval(`JSON.stringify(${range()})`);
        await page.drag("#plot-a .nsewdrag", from, 0.45, to, 0.55);
        await page.until(`JSON.stringify(${range()}) !== ${JSON.stringify(before)} && ${middle}`, "the view back in the middle copy");
        assert.ok(Math.abs((await page.eval(`${range()}[1] - ${range()}[0]`)) - width) < 1e-6, "the view keeps its width");
        await page.until(`${json(range("yaxis"))} === ${JSON.stringify(lat)}`, "the latitudes of the whole map after a drag");
        const ticks = await page.eval(`[...document.querySelectorAll("#plot-a .xtick text")].map((t) => Number(t.textContent.replace("\u2212", "-")))`);
        assert.ok(ticks.length >= 3 && ticks.every((v) => Math.abs(v) <= 180), `ticks ${ticks}`);
      }
      // A double click returns to the whole map, not to all of its copies.
      await page.dblclick("#plot-a .nsewdrag", 0.5, 0.5);
      await page.until(`${json(range())} === ${JSON.stringify(JSON.stringify(wrap.range.map((v) => +(+v).toPrecision(6))))}`, "the whole map after a double click");
    }
    await page.click("#settingsbtn");
    await page.click("#projection");
    await page.click('#projection-list [data-value="cubed sphere"]');
    await page.until(`document.querySelector("#plot-a")._fullData.filter((t) => t.type === "heatmap").length === 6`, "the six panels of the cube");
    await page.click("#setclose");
    assert.match(await page.eval(`document.querySelector("#note-a").textContent`), /nearest grid cell/);
    // A click on panel 3, away from its center, selects the cell under the pointer.
    const at = (x, y) => page.eval(`(() => { const l = document.querySelector("#plot-a")._fullLayout; return [l.xaxis.l2p(${x}) / l.xaxis._length, l.yaxis.l2p(${y}) / l.yaxis._length]; })()`);
    const [fx, fy] = await at(20, 110);
    await page.click("#plot-a .nsewdrag", fx, fy);
    await page.until(`(!document.querySelector("#box-d").hidden || !document.querySelector("#box-e").hidden) && document.querySelector("#plot-a")._fullData.some((t) => t.mode === "markers")`, "the point selected on the cube");
    const ring = await page.eval(`(() => { const t = document.querySelector("#plot-a")._fullData.find((t) => t.mode === "markers"); return [t.x[0], t.y[0]]; })()`);
    const cell = await page.eval(`360 / document.querySelector("#plot-a")._fullData[0].z.length`);
    assert.ok(Math.hypot(ring[0] - 20, ring[1] - 110) < 2 * cell + 2, `the ring at ${ring} marks the cell under the click at 20, 110`);
    // A zoom of the cube stays through a step of the level or the time.
    await page.drag("#plot-a .nsewdrag", 0.3, 0.3, 0.6, 0.6);
    await page.until(`${range()}[1] - ${range()}[0] < 300`, "the zoom of the cube");
    const zoomed = await page.eval(json(range()));
    const step = (await page.eval(`Boolean(document.querySelector("#level"))`)) ? "#level" : "#time";
    if (await page.eval(`Boolean(document.querySelector("${step}"))`)) {
      const caption = await page.eval(`document.querySelector("#cap-a").textContent`);
      await page.set(step, (await page.eval(`Number(document.querySelector("${step}").value)`)) === 0 ? 1 : 0);
      await page.until(`document.querySelector("#cap-a").textContent !== ${JSON.stringify(caption)}`, "the map of the next step");
      await page.frames();
      assert.equal(await page.eval(json(range())), zoomed, "the zoom of the cube after a step");
    }
    // Back on the longitude-latitude grid, Reset axes returns to the whole map, not to the frame
    // of the cube.
    await page.click("#settingsbtn");
    await page.click("#projection");
    await page.click('#projection-list [data-value="flat"]');
    await page.until(`document.querySelector("#plot-a")._fullData.filter((t) => t.type === "heatmap").length === 1`, "the longitude-latitude grid again");
    await page.click("#setclose");
    const whole = JSON.parse(await page.eval(`JSON.stringify(document.querySelector("#plot-a").wrap)`));
    if (whole) {
      // A drag moves the view, and Reset axes returns it to the whole map.
      const before = await page.eval(json(range()));
      await page.drag("#plot-a .nsewdrag", 0.7, 0.5, 0.3, 0.5);
      await page.until(`${json(range())} !== ${JSON.stringify(before)}`, "the map moved by a drag");
      await page.click('#plot-a .modebar-btn[data-title="Reset axes"]');
      const at = (r) => JSON.stringify(JSON.stringify(r.map((v) => +(+v).toPrecision(6))));
      await page.until(`${json(range())} === ${at(whole.range)} && ${json(range("yaxis"))} === ${at(whole.lat)}`, "the whole map after Reset axes");
    } else {
      await page.click('#plot-a .modebar-btn[data-title="Reset axes"]');
      await page.frames();
      const y = await page.eval(`document.querySelector("#plot-a")._fullLayout.yaxis.range`);
      assert.ok(y[0] >= -90.001 && y[1] <= 90.001, `the latitudes after Reset axes: ${y}`);
    }
    assert.deepEqual(page.errors, []);
  }));

// A variable that two simulations write, one at a single output time and one at more.
const pair = (() => {
  const written = new Map();
  for (const [key, vars] of build?.docs ?? []) {
    for (const v of vars) if (v.coords?.time) written.set(v.id, [...(written.get(v.id) ?? []), [key, v.coords.time.length]]);
  }
  return [...written].map(([id, runs]) => [id, runs.find(([, n]) => n === 1), runs.find(([, n]) => n > 1)]).find(([, one, more]) => one && more);
})();
test("each simulation opens a variable at its last output time, also after another simulation showed it", { skip: unless(pair, "no variable written at one and at more times"), timeout: 300000 }, () =>
  session(async (page, base) => {
    const [id, [one], [more]] = pair;
    await page.goto(`${base}#${one}/${id}`);
    await page.shows(id, `document.querySelector("#plot-a .main-svg")`);
    await page.show(more, id, `document.querySelector("#plot-a .main-svg") && document.querySelector("#time")`);
    const slider = `[document.querySelector("#time").value, document.querySelector("#time").max].join(" of ")`;
    const last = await page.eval(`document.querySelector("#time").max`);
    assert.equal(await page.eval(slider), `${last} of ${last}`, "the last output time, not the one of the other simulation");
    // Within the view, the time that the reader chose stays through a change of mode.
    await page.set("#time", 0);
    await page.click(`[data-mode="base"]`);
    await page.until(`document.querySelector("#cap-a").textContent.startsWith("baseline") || document.querySelector("#plot-a .note")`, "the baseline");
    assert.equal(await page.eval(slider), `0 of ${last}`);
    assert.deepEqual(page.errors, []);
  }));

// A map of a simulation with pfull on its levels, and a variable with levels of one without it.
const map3d = (vars) => vars.find((v) => kindOf(v) === "map3d");
const withP = [...(build?.docs ?? [])].find(([, vars]) => map3d(vars) && vars.some((v) => v.short_name === "pfull"));
const withoutP = [...(build?.docs ?? [])].find(([, vars]) => !vars.some((v) => v.short_name === "pfull") && vars.some((v) => v.dims.includes("z")));
test("a simulation that writes pfull offers its mean pressure as the vertical axis, and one without does not", { skip: unless(withP, "no simulation with pfull"), timeout: 300000 }, () =>
  session(async (page, base) => {
    const [key, vars] = withP;
    const id = map3d(vars).id;
    await page.goto(`${base}#${key}/${id}`);
    await page.shows(id, `document.querySelector("#plot-b .main-svg")`, "the map and the zonal mean");
    await page.click("#settingsbtn");
    assert.match(await page.eval(`document.querySelector(".setnote").textContent`), /horizontal mean of the output pfull/);
    await page.click('[data-vertical="pressure"]');
    const axis = `document.querySelector("#plot-b")._fullLayout.yaxis`;
    await page.until(`${axis}.title.text === "mean pressure (hPa)" && ${axis}.type === "log"`, "the zonal mean on the mean pressure");
    assert.match(await page.eval(`document.querySelector("#cap-a").textContent`), / hPa mean pressure$/);
    assert.match(await page.eval(`document.querySelector("#levelval").textContent`), /hPa mean pressure, 1 of/);
    // The button in the toolbar returns the vertical axis to height.
    await page.key("Escape");
    await page.click('#resets [data-reset="vertical"]');
    await page.until(`${axis}.title.text.startsWith("height") && ${axis}.type === "linear"`, "the zonal mean on height again");
    if (withoutP) {
      const [k2, v2] = withoutP;
      await page.show(k2, v2.find((v) => v.dims.includes("z")).id);
      await page.click("#settingsbtn");
      assert.equal(await page.eval(`Boolean(document.querySelector('[data-vertical="pressure"]'))`), false);
    }
    assert.deepEqual(page.errors, []);
  }));

test("where the browser has no Popover API, the menus of the Display panel are native selects", { skip: unless(map, "no map in this build"), timeout: 300000 }, () =>
  session(async (page, base) => {
    // A browser before Safari 17, Firefox 125 or Chrome 114.
    await page.send("Page.addScriptToEvaluateOnNewDocument", { source: "delete HTMLElement.prototype.popover;" });
    await page.goto(`${base}#${map.join("/")}`);
    await page.shows(map[1], `document.querySelector("#plot-a .main-svg")`);
    await page.click("#settingsbtn");
    assert.equal(await page.eval(`document.querySelector("#cmap").tagName`), "SELECT");
    assert.equal(await page.eval(`document.querySelectorAll("#settings [popover]").length`), 0);
    const first = `JSON.stringify(document.querySelector("#plot-a")._fullData[0].colorscale[0])`;
    const viridis = await page.eval(first);
    await page.set("#cmap", "magma", "change");
    await page.until(`${first} !== ${JSON.stringify(viridis)}`, "the colormap chosen in the select");
    if (await page.eval(`Boolean(document.querySelector("#projection"))`)) {
      await page.set("#projection", "mollweide", "change");
      await page.until(`document.querySelector("#plot-a")._fullLayout.geo?.projection.type === "mollweide"`, "the projection chosen in the select");
    }
    assert.deepEqual(page.errors, []);
  }));

test("Refresh access opens the page again with the view it left", { skip: unless(map, "no map in this build"), timeout: 300000 }, () =>
  session(async (page, base) => {
    // The manifest as Buildkite's step writes it: the page's own address, here with a token that
    // expires in five minutes, as the artifact host gives it.
    const manifest = { ...build.manifest, self_url: `${base}index.html?jwt=${token(300)}` };
    await page.send("Fetch.enable", { patterns: [{ urlPattern: "*manifest.json*" }] });
    page.on("Fetch.requestPaused", ({ requestId, request }) => {
      if (new URL(request.url).pathname !== "/manifest.json") return page.send("Fetch.continueRequest", { requestId });
      const body = Buffer.from(JSON.stringify(manifest)).toString("base64");
      const headers = [{ name: "Content-Type", value: "application/json" }];
      return page.send("Fetch.fulfillRequest", { requestId, responseCode: 200, responseHeaders: headers, body });
    });
    await page.goto(`${base}#${map.join("/")}`);
    await page.shows(map[1], `document.querySelector("#plot-a .main-svg")`);
    // Opened without a token, the page offers the button but shows no time.
    assert.equal(await page.eval(`document.querySelector("#refresh").hidden`), false);
    assert.equal(await page.eval(`document.querySelector("#access-left").hidden`), true);

    // A point first, while the map is drawn, then the difference, which can be zero everywhere and
    // then shows a sentence in place of the map, and the first time.
    await page.click("#plot-a .nsewdrag", 0.4, 0.4);
    await page.until(`!document.querySelector("#box-e").hidden`, "the selected point");
    await page.click(`[data-mode="diff"]`);
    if (await page.eval(`Boolean(document.querySelector("#time"))`)) await page.set("#time", 0);
    const before = await page.eval(`document.querySelector("#time")?.value ?? null`);

    await page.click("#refresh");
    await page.until(`location.search.includes("jwt=") && ${drawn(map[1])}`, "the page opened again");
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

test("opened with a token, the page sends it with every request for its files, as Safari needs", { skip: unless(map, "no map in this build"), timeout: 300000 }, () =>
  session(async (page, base) => {
    // The artifact host as Safari meets it: Safari does not send the host's cookie, so a request
    // for a file of the job without the token of the page's address is refused.
    const jwt = token(300);
    const refused = [];
    let answered = 0;
    let manifests = 0;
    await page.send("Fetch.enable", { patterns: [{ urlPattern: `${base}*` }] });
    page.on("Fetch.requestPaused", ({ requestId, request }) => {
      const url = new URL(request.url);
      if (url.pathname === "/manifest.json") manifests++;
      if (url.searchParams.get("jwt") === jwt) return answered++, page.send("Fetch.continueRequest", { requestId });
      refused.push(url.pathname);
      return page.send("Fetch.fulfillRequest", { requestId, responseCode: 401, body: "" });
    });
    await page.goto(`${base}index.html?jwt=${jwt}#${map.join("/")}`);
    await page.shows(map[1], `document.querySelector("#plot-a .main-svg")`);
    assert.match(await page.eval(`getComputedStyle(document.body).fontFamily`), /-apple-system/);
    await page.click("#plot-a .nsewdrag", 0.4, 0.4);
    await page.until(`!document.querySelector("#box-e").hidden && document.querySelector("#plot-e .main-svg")`, "the time series at the selected point");
    assert.deepEqual(refused, []);
    assert.ok(answered > 20, `${answered} requests with the token`);
    // The manifest that the head of the page preloads is the one that the page reads.
    assert.equal(manifests, 1, "the manifest of the build is requested once");
    assert.deepEqual(page.errors, []);
  }));

test("on a phone the lists fold away, and nothing is wider than the screen", { skip: unless(map, "no map in this build"), timeout: 300000 }, () =>
  session(async (page, base) => {
    await page.send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 2, mobile: true });
    await page.goto(base);
    await page.until(`document.querySelector("h2.finding")`, "the overview");
    // A page wider than the screen widens the layout of a phone, and innerWidth with it, so the
    // checks compare with the width of the screen.
    const wide = `document.documentElement.scrollWidth <= 391 && innerWidth <= 391`;
    assert.equal(await page.eval(wide), true, "the overview fits the width");
    // The tables of the overview keep only the simulations and their counts.
    assert.equal(await page.eval(`[...document.querySelectorAll(".grid td.c, #allout")].every((e) => getComputedStyle(e).display === "none")`), true);
    assert.equal(await page.eval(`[...document.querySelectorAll(".changes th.rn, .changes td.num1")].every((e) => getComputedStyle(e).display !== "none")`), true);
    assert.equal(await page.eval(`getComputedStyle(document.querySelector("#side")).display`), "none");
    await page.click("#sidetoggle");
    assert.notEqual(await page.eval(`getComputedStyle(document.querySelector("#side")).display`), "none");

    await page.show(map[0], map[1], `document.querySelector("#plot-a .main-svg")`);
    // Every control of the Display panel of a map, the menus included, lies within the screen.
    await page.click("#settingsbtn");
    const within = `[...document.querySelectorAll("#settings *")].filter((e) => e.getClientRects().length).every((e) => e.getBoundingClientRect().right <= 391)`;
    assert.equal(await page.eval(within), true, "the controls of the Display panel fit the width");
    for (const menu of ["#cmap", "#projection"]) {
      if (!(await page.eval(`Boolean(document.querySelector("${menu}-list"))`))) continue;
      await page.click(menu);
      await page.until(`document.querySelector("${menu}-list").matches(":popover-open")`, `the menu ${menu}`);
      assert.equal(await page.eval(within), true, `the menu ${menu} fits the width`);
      await page.key("Escape");
    }
    await page.key("Escape");
    await page.until(`document.querySelector("#settings").hidden`, "the panel closed");
    const before = await page.eval(`document.querySelector("#facts").textContent`);
    await page.click(".fam:not(.on)");
    await page.until(`document.body.classList.contains("side-closed")`, "the lists folded after the choice of a variable");
    await page.until(`document.querySelector("#facts")?.textContent !== ${JSON.stringify(before)} && !document.querySelector("#varbody.stale") && document.querySelector("#plot-a .main-svg, #plot-a .note")`, "the other variable");
    await page.click("#settingsbtn");
    assert.equal(await page.eval(wide), true, "the variable view and its Display panel fit the width");
    await page.shot("phone");
    assert.deepEqual(page.errors, []);
  }));
