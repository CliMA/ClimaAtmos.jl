// The page of the viewer: it reads manifest.json and the data of each simulation from the
// directory it is served from, the artifact directory of the viewer job when Buildkite serves it.
// This module starts the page and routes between the overview (#) and a simulation, with one of
// its variables (#<simulation>/<variable>). docs/architecture.md describes the modules.

import { $, esc, note } from "./dom.js";
import { stored } from "./prefs.js";
import { explain } from "./net.js";
import { duration } from "./format.js";
import { catalog, defaultVariant } from "./catalog.js";
import { decodeCoastlines } from "./geo.js";
import { startAccess, takeView } from "./access.js";
import { state, store } from "./state.js";
import { renderHeader, renderOverview } from "./overview.js";
import { renderSimulationList, renderLoadingBrowser, renderBrowser, browserNote, markFamily } from "./sidebar.js";
import { renderVariable } from "./variable.js";

/** The simulation and the variable named by the address. */
function currentRoute() {
  const h = decodeURIComponent(location.hash.slice(1));
  if (!h) return { key: null, id: null };
  const i = h.indexOf("/");
  return i < 0 ? { key: h, id: null } : { key: h.slice(0, i), id: h.slice(i + 1) };
}

/** Show what the address names: a variable of a simulation, or the overview. */
async function route() {
  const { key } = currentRoute();
  if (key && store.runs.has(key)) {
    if (state.run.key !== key) await openRun(key);
    if (currentRoute().key !== key || !state.run.catalog) return;
    selectVariable(currentRoute().id);
  } else {
    state.run.key = null;
    renderSimulationList();
    renderOverview();
  }
}

/** Compare with baseline `key`, keep the choice, and draw the current view against it. */
function setBaseline(key) {
  store.selectBaseline(key);
  stored("baseline", store.baseKey);
  renderHeader(setBaseline);
  const current = state.run.key;
  state.run.key = null;
  if (current) route();
  else {
    renderSimulationList();
    renderOverview();
  }
}

/** Show simulation `key`: its job, its files, and its variables once their index loads. */
async function openRun(key) {
  const job = store.jobOf(key);
  const links = (job?.links || []).filter((l) => l.path.startsWith(key + "/") || !l.path.includes("/output_active/"));
  const baseJob = store.base?.jobs.find((j) => j.label === job?.label);
  Object.assign(state.run, { key, catalog: null, pr: null, base: null, query: "", cursor: 0, id: null });
  renderLoadingBrowser();
  const files = links.map((l) => `<li><a href="${esc(l.url)}">${esc(l.path)}</a> <span class="n">${esc(l.size)}</span></li>`).join("");
  $("view").innerHTML = `
    <h2 class="run">${esc(key)}</h2>
    <p class="jobline">${job ? `<a href="${esc(job.url)}">${esc(job.label)}</a> <span class="chip ${esc(job.state)}">${esc(job.state)}</span>
      ran ${duration(job.run_s)}${baseJob ? `, ${duration(baseJob.run_s)} in the baseline` : ""}` : ""}</p>
    ${links.length ? `<details class="links"><summary>${links.length} ${links.length === 1 ? "file" : "files"} from this job</summary><ul>${files}</ul></details>` : ""}
    <section id="varpanel" class="varpanel"></section>`;
  let pr, base;
  try {
    [pr, base] = await Promise.all([store.loadRun(key, false), store.loadRun(key, true).catch(() => null)]);
  } catch (e) {
    if (state.run.key === key) browserNote(explain(e));
    return;
  }
  if (state.run.key !== key) return;
  state.run.pr = pr;
  state.run.base = base;
  state.run.catalog = catalog([...pr.index.metas.values()], (id) => store.info(key, id));
  renderBrowser();
}

/** Show variable `id` of the simulation on screen, or its first variable. */
function selectVariable(id) {
  const cat = state.run.catalog;
  const entry = (id && cat.byId.get(id)) || (cat.families[0] && cat.byId.get(defaultVariant(cat.families[0]).id));
  if (!entry) {
    const skipped = state.run.pr.index.skipped;
    $("varpanel").innerHTML = skipped.length
      ? `${note("No variable of this simulation could be read:")}<ul class="skipped">${skipped.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`
      : note("This simulation has no variable the viewer can show.");
    return;
  }
  state.run.id = entry.variant.id;
  markFamily(entry.family.key);
  renderVariable(entry);
}

/**
 * Draw the view on screen again, after a change of theme or the arrival of the coastlines. While
 * a simulation loads, nothing is drawn, because openRun and route draw it once it has loaded.
 */
function redraw() {
  if (!state.run.key) renderOverview();
  else if (state.run.catalog) selectVariable(state.run.id);
}

// The theme follows the light or dark setting of the reader's system, also when it changes, while
// the header says System; Light and Dark override it. The figures take their colors from the
// theme in use.
const darkQuery = matchMedia("(prefers-color-scheme: dark)");

function applyTheme(choice) {
  const theme = choice === "light" || choice === "dark" ? choice : "system";
  if (theme === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  stored("theme", theme);
  $("theme").querySelectorAll("[data-theme]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.theme === theme)));
  const dark = theme === "dark" || (theme === "system" && darkQuery.matches);
  const changed = state.view.dark !== dark;
  state.view.dark = dark;
  if (changed && store.manifest) redraw();
}

/** Coastlines for the maps, from the file that Plotly uses for its own maps. */
async function loadCoastlines() {
  try {
    const topo = window.PlotlyGeoAssets?.topojson?.world_110m || (await (await fetch("https://cdn.plot.ly/world_110m.json")).json());
    state.view.map.coast = decodeCoastlines(topo);
    if (state.run.key && state.run.catalog && state.run.id && $("box-hint")) selectVariable(state.run.id);
  } catch (e) {
    console.warn("maps are drawn without coastlines:", e);
  }
}

/** Keys: "/" goes to the variable search, the left and right arrows step the time. */
function onKey(e) {
  if (e.target.matches("input, select, textarea")) return;
  if (e.key === "/" && $("varsearch")) {
    e.preventDefault();
    $("varsearch").focus();
    return;
  }
  const t = $("time");
  if (!t || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
  const v = Math.min(Number(t.max), Math.max(0, Number(t.value) + (e.key === "ArrowRight" ? 1 : -1)));
  if (v !== Number(t.value)) {
    t.value = v;
    t.dispatchEvent(new Event("input"));
  }
}

/** Copy the address of the view, on the artifact host where the manifest records it. */
async function copyLink() {
  const self = store.manifest?.self_url;
  const url = self ? self + location.hash : location.href;
  try {
    await navigator.clipboard.writeText(url);
    $("status").textContent = "Link copied.";
  } catch {
    $("status").textContent = url;
  }
}

async function boot() {
  applyTheme(stored("theme"));
  darkQuery.addEventListener("change", () => applyTheme(stored("theme")));
  $("theme").querySelectorAll("[data-theme]").forEach((b) => b.addEventListener("click", () => applyTheme(b.dataset.theme)));
  addEventListener("keydown", onKey);
  $("copy").addEventListener("click", copyLink);
  loadCoastlines();
  try {
    await store.open();
  } catch (e) {
    $("headline").textContent = "The build data did not load";
    $("view").innerHTML = note(explain(e));
    return;
  }
  store.selectBaseline(stored("baseline"));
  // After a refresh of access, the page comes back at the view it left.
  const kept = takeView(location.hash);
  if (kept) {
    Object.assign(state.ui, kept.ui);
    state.run.probe = kept.probe;
  }
  startAccess(store.manifest.self_url, () => ({ ui: state.ui, probe: state.run.probe }));
  renderHeader(setBaseline);
  addEventListener("hashchange", route);
  route();
  $("status").textContent = "";
}

boot();
