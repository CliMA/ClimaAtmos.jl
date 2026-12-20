// The page of the viewer: it reads manifest.json and the data of each simulation from the
// directory it is served from, the artifact directory of the viewer job when Buildkite serves it.
// This module starts the page and routes between the overview (#) and a simulation, with one of
// its variables (#<simulation>/<variable>). docs/architecture.md describes the modules.

import { $, esc, note, scrollWithin, purgePlots } from "./dom.js";
import { stored } from "./prefs.js";
import { explain } from "./net.js";
import { duration } from "./format.js";
import { catalog, defaultVariant } from "./catalog.js";
import { decodeCoastlines } from "./geo.js";
import { startAccess, takeView } from "./access.js";
import { state, store } from "./state.js";
import { settings } from "./settings.js";
import { renderHeader, renderOverview } from "./overview.js";
import { renderSimulationList, renderLoadingBrowser, renderBrowser, browserNote, markFamily } from "./sidebar.js";
import { renderVariable, redrawFigures, viewSnapshot, restoreView } from "./variable.js";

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
  const before = { key: state.run.key, id: state.run.id };
  if (key && store.runs.has(key)) {
    // Another simulation opens at the top of the page, and another variable at its header.
    if (state.run.key !== key) {
      await openRun(key);
      if (before.key !== null || scrollY > 0) scrollTo(0, 0);
      if (document.activeElement === document.body) $("view").focus({ preventScroll: true });
    } else if (currentRoute().id !== before.id && $("varpanel")?.getBoundingClientRect().top < 0) {
      $("varpanel").scrollIntoView({ block: "start" });
    }
    if (currentRoute().key !== key || !state.run.catalog) return;
    selectVariable(currentRoute().id);
  } else {
    state.run.key = null;
    renderSimulationList();
    renderOverview();
    if (before.key !== null) scrollTo(0, 0);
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

/** Show or hide the list of the files of the job. */
function showFiles(open) {
  if (!$("jobfiles")) return;
  $("jobfiles").hidden = !open;
  $("filesbtn").setAttribute("aria-expanded", String(open));
}

/** Show simulation `key`: its job, its files, and its variables once their index loads. */
async function openRun(key) {
  const job = store.jobOf(key);
  const links = (job?.links || []).filter((l) => l.path.startsWith(key + "/") || !l.path.includes("/output_active/"));
  const baseJob = store.base?.jobs.find((j) => j.label === job?.label);
  Object.assign(state.run, { key, catalog: null, pr: null, base: null, id: null });
  renderLoadingBrowser();
  const files = links.map((l) => `<li><a href="${esc(l.url)}">${esc(l.path)}</a> <span class="n">${esc(l.size)}</span></li>`).join("");
  const fileCount = `${links.length} ${links.length === 1 ? "file" : "files"} from this job`;
  purgePlots($("view"));
  $("view").innerHTML = `
    <div class="runhead">
      <h2 class="run">${esc(key)}</h2>
      ${job ? `<a class="joblabel" href="${esc(job.url)}" title="${esc(job.label)}">${esc(job.label)}</a><span class="chip ${esc(job.state)}">${esc(job.state)}</span>
        <span class="runtime">ran ${duration(job.run_s)}${baseJob ? `, ${duration(baseJob.run_s)} in the baseline` : ""}</span>` : ""}
      ${links.length ? `<button type="button" id="filesbtn" class="linkbtn filesbtn" aria-expanded="false" aria-controls="jobfiles">${fileCount}<span class="caret" aria-hidden="true"></span></button>` : ""}
    </div>
    ${links.length ? `<ul id="jobfiles" class="jobfiles" hidden>${files}</ul>` : ""}
    <div id="leftout"></div>
    <section id="varpanel" class="varpanel"></section>`;
  $("filesbtn")?.addEventListener("click", () => showFiles($("jobfiles").hidden));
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
  // What the packer could not read, where the reader of this simulation sees it.
  const skipped = pr.index.skipped;
  if (skipped.length && pr.index.metas.size) {
    $("leftout").innerHTML = `<details class="note leftout"><summary>${skipped.length === 1 ? "1 file or variable" : `${skipped.length} files or variables`} of this simulation could not be read</summary><ul>${skipped.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></details>`;
  }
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
      ? `<div class="note"><p>No variable of this simulation could be read:</p><ul>${skipped.map((s) => `<li>${esc(s)}</li>`).join("")}</ul></div>`
      : note("This simulation has no variable the viewer can show.");
    return;
  }
  state.run.id = entry.variant.id;
  markFamily(entry.family.key);
  renderVariable(entry);
}

// The theme follows the light or dark setting of the reader's system, also when it changes, while
// the header says System; Light and Dark override it. The figures take their colors from the
// theme in use, and the rest of the page from the stylesheet.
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
  if (changed) redrawFigures();
}

/** Coastlines for the maps, from the file that Plotly uses for its own maps. */
async function loadCoastlines() {
  try {
    // The topology that Plotly reads itself for a projected map, so that the browser fetches it once.
    const topo = window.PlotlyGeoAssets?.topojson?.world_110m || (await (await fetch("https://cdn.plot.ly/un/world_110m.json")).json());
    state.view.coast = decodeCoastlines(topo);
    if (settings.coastlines) redrawFigures();
  } catch (e) {
    console.warn("maps are drawn without coastlines:", e);
  }
}

/**
 * Handle the keyboard shortcuts of the page.
 *
 * It focuses the search on "/", closes the list of the files of the job on Escape, and steps the
 * time on the left and right arrows.
 */
function onKey(e) {
  if (e.key === "Escape" && $("jobfiles") && !$("jobfiles").hidden) {
    const inside = $("jobfiles").contains(document.activeElement) || document.activeElement === $("filesbtn");
    showFiles(false);
    if (inside) $("filesbtn").focus();
    return;
  }
  if (e.target.matches("input, select, textarea") || e.target.closest("#settings")) return;
  const search = $("varsearch") || $("simfilter");
  if (e.key === "/" && search) {
    e.preventDefault();
    if (narrow.matches) showSide(true);
    search.focus();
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
  const button = $("copy");
  try {
    await navigator.clipboard.writeText(url);
    button.textContent = "Copied";
    $("status").textContent = "Link copied.";
  } catch {
    button.textContent = "Copy the link below";
    $("status").textContent = url;
  }
  setTimeout(() => {
    button.textContent = "Copy link";
    if ($("status").textContent === "Link copied.") $("status").textContent = "";
  }, 2500);
}

// On a narrow screen the lists of simulations and variables are above the view, folded until the
// reader opens them; the choice of a simulation or a variable folds them again.
const narrow = matchMedia("(max-width: 900px)");

function showSide(open) {
  document.body.classList.toggle("side-closed", !open);
  $("sidetoggle").setAttribute("aria-expanded", String(open));
  // The lists measured nothing while folded, so they scroll to the entries on screen now.
  if (open) {
    scrollWithin($("simlist"), $("simlist")?.querySelector("a.sim.on"));
    scrollWithin($("varlist"), $("varlist")?.querySelector(".fam.on"));
  }
}

async function boot() {
  showSide(false);
  $("sidetoggle").addEventListener("click", () => showSide(document.body.classList.contains("side-closed")));
  $("side").addEventListener("click", (e) => {
    if (!narrow.matches || !e.target.closest(".fam, a.sim")) return;
    showSide(false);
    // The chosen entry is hidden with the lists, so the focus moves to the view.
    $("view").focus({ preventScroll: true });
    $("sidetoggle").scrollIntoView({ block: "start" });
  });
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
    restoreView(kept.view);
    state.run.probe = kept.probe;
  }
  startAccess(store.manifest.self_url, () => ({ view: viewSnapshot(), probe: state.run.probe }));
  renderHeader(setBaseline);
  addEventListener("hashchange", route);
  route();
  $("status").textContent = "";
}

boot();
