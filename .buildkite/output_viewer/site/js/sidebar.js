// The left column: the list of simulations, grouped by the job that ran them, and inside a
// simulation the list of its variables, grouped by topic or ordered by their difference from
// the baseline, with a fuzzy search over both.

import { $, esc, note, segmented, press, scrollWithin, breakable } from "./dom.js";
import { stored } from "./prefs.js";
import { upTo, differ, count } from "./format.js";
import { KIND_LABELS } from "./kinds.js";
import { TOPIC_ORDER, fuzzyScore, search, bestVariant } from "./catalog.js";
import { state, store } from "./state.js";

// The filter of the simulation list, its switch, and its collapsed groups.
const sims = { query: "", onlyDiff: false, closed: new Set() };

// The variable list of the simulation on screen: its search, its switch, its collapsed topics, the
// entry that the arrow keys reach, and its order, which stays between visits.
const vars = { query: "", onlyDiff: false, closed: new Set(), cursor: 0, order: ["topic", "size"].includes(stored("order")) ? stored("order") : "topic" };

const tag = (problem) =>
  problem ? ` <span class="tag ${problem}" title="non-finite values or values outside bounds">${problem === "new" ? "new NaN or bounds" : "NaN or bounds"}</span>` : "";

/** The group of a simulation: the part of its job label before the first colon. */
function groupOf(key) {
  const label = store.jobOf(key)?.label || "";
  const i = label.indexOf(":");
  return i > 0 ? label.slice(0, i).trim() : "Other";
}

const differs = (k) => store.verdict(k).cls === "differs";

/** The simulation section of the left column; `compact` limits its height, inside a simulation. */
function simulationPanel(compact) {
  const ndiff = [...store.runs.keys()].filter(differs).length;
  return `<section class="sidepart sims ${compact ? "compact" : ""}" aria-label="Simulations">
    <div class="sidehead"><h2>Simulations</h2><span class="n">${store.runs.size}</span>${compact ? `<a class="back" href="#">Overview</a>` : ""}</div>
    <div class="searchbox"><input id="simfilter" type="search" placeholder="Filter by name or job" autocomplete="off" value="${esc(sims.query)}" aria-label="Filter simulations" aria-keyshortcuts="/"><kbd class="key" title="Press / to filter">/</kbd></div>
    ${store.base ? `<label class="check"><input type="checkbox" id="simdiff" ${sims.onlyDiff ? "checked" : ""}> Only those that differ <span class="n">(${ndiff})</span></label>` : ""}
    <div id="simlist" class="simlist"></div>
  </section>`;
}

function bindSimulationPanel() {
  $("simfilter").addEventListener("input", (e) => {
    sims.query = e.target.value;
    drawSimulations();
  });
  $("simdiff")?.addEventListener("change", (e) => {
    sims.onlyDiff = e.target.checked;
    drawSimulations();
  });
  $("simlist").addEventListener(
    "toggle",
    (e) => {
      const g = e.target.dataset?.group;
      if (g) e.target.open ? sims.closed.delete(g) : sims.closed.add(g);
    },
    true,
  );
  drawSimulations();
}

/** One simulation in the left column: its status, its job state and its warning tag. */
function simItem(k) {
  const s = store.verdict(k);
  const job = store.jobOf(k);
  const failed = job && job.state !== "passed" ? ` <span class="chip ${esc(job.state)}">${esc(job.state)}</span>` : "";
  const run = store.runs.get(k);
  const partly = run?.skipped && run.variables.length ? ` <span class="tag new" title="Some of its output could not be read; its page lists the files and variables left out">partly read</span>` : "";
  return `<a href="#${esc(k)}" class="sim ${k === state.run.key ? "on" : ""}" title="${esc(job?.label || k)}">
    <span class="dot ${s.cls}${s.unread ? " unread" : ""}" aria-hidden="true"></span><span class="name">${breakable(k)}</span>
    <span class="meta">${esc(s.text)}${failed}${partly}${tag(s.problem)}</span></a>`;
}

function drawSimulations() {
  const q = sims.query.trim().toLowerCase();
  const list = $("simlist");
  // Letters in order, as in "barowave" for baroclinic_wave_equil, in the key or the job label.
  const scored = [...store.runs.keys()]
    .filter((k) => !sims.onlyDiff || differs(k))
    .map((k) => [q ? fuzzyScore(q, `${k} ${(store.jobOf(k)?.label || "").toLowerCase()}`.toLowerCase()) - k.length / 100 : 0, k])
    .filter(([sc]) => Number.isFinite(sc));
  if (q) {
    const best = scored.sort((a, b) => b[0] - a[0]).map(([, k]) => k);
    list.innerHTML = best.length ? best.map(simItem).join("") : note(`No simulation${sims.onlyDiff ? " that differs" : ""} has a name or a job like “${sims.query.trim()}”.`);
  } else {
    const groups = new Map();
    for (const [, k] of scored) {
      const g = groupOf(k);
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(k);
    }
    list.innerHTML =
      [...groups.entries()]
        .sort((a, b) => (a[0] === "Other") - (b[0] === "Other") || a[0].localeCompare(b[0]))
        .map(([g, ks]) => {
          const nd = ks.filter(differs).length;
          const open = !sims.closed.has(g) || ks.includes(state.run.key);
          return `<details data-group="${esc(g)}" ${open ? "open" : ""}><summary>${esc(g)} <span class="n">${ks.length}${nd ? `, ${nd} ${differ(nd)}` : ""}</span></summary>${ks.map(simItem).join("")}</details>`;
        })
        .join("") || note(!store.runs.size ? "No simulation left output." : sims.onlyDiff ? "No simulation differs from the baseline." : "No simulation is listed.");
  }
  scrollWithin(list, list.querySelector("a.sim.on"));
}

/** The left column of the overview: the simulations only. */
export function renderSimulationList() {
  $("side").innerHTML = simulationPanel(false);
  bindSimulationPanel();
}

/** The left column while the variables of a simulation load. */
export function renderLoadingBrowser() {
  vars.query = "";
  vars.cursor = 0;
  $("side").innerHTML = `${simulationPanel(true)}<section class="sidepart vars">${note("Loading the variables…")}</section>`;
  bindSimulationPanel();
}

/** Show `text` in place of the variable list. */
export function browserNote(text) {
  $("side").querySelector(".vars").innerHTML = note(text);
}

/** The left column of a simulation: the simulations, compact, and its variables. */
export function renderBrowser() {
  const cat = state.run.catalog;
  const { onlyDiff } = vars;
  // Counted by variable, as the simulation list counts them; the list groups the parts and the
  // outputs of one quantity in one entry.
  const variants = cat.families.flatMap((f) => f.members.flatMap((m) => m.variants));
  const ndiff = variants.filter((v) => v.status === "differs").length;
  $("side").innerHTML = `
    ${simulationPanel(true)}
    <section class="sidepart vars" aria-label="Variables">
      <div class="sidehead"><h2>Variables</h2><span class="n">${variants.length}${variants.length !== cat.families.length ? ` in ${count(cat.families.length, "entry", "entries")}` : ""}</span></div>
      <div class="searchbox"><input id="varsearch" type="search" placeholder="Search: temperature, ta, rain…" autocomplete="off" value="${esc(vars.query)}" aria-controls="varlist" aria-label="Search variables" aria-keyshortcuts="/"><kbd class="key" title="Press / to search">/</kbd></div>
      ${store.base ? `<label class="check"><input type="checkbox" id="onlydiff" ${onlyDiff ? "checked" : ""}> Only those that differ <span class="n">(${ndiff})</span></label>
        <div class="order">${segmented("order", [["topic", "By topic", null], ["size", "Largest difference first", null]], vars.order)}</div>` : ""}
      <div id="varlist" class="varlist" role="listbox" aria-label="Variables"></div>
    </section>`;
  bindSimulationPanel();
  const input = $("varsearch");
  input.addEventListener("input", () => {
    vars.query = input.value;
    vars.cursor = 0;
    drawFamilies();
  });
  input.addEventListener("keydown", (e) => {
    const buttons = [...$("varlist").querySelectorAll("button.fam")];
    if (!vars.query.trim() && e.key !== "Escape") return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      vars.cursor = Math.max(0, Math.min(buttons.length - 1, vars.cursor + (e.key === "ArrowDown" ? 1 : -1)));
      drawCursor();
    } else if (e.key === "Enter") {
      e.preventDefault();
      // As a click, so that a narrow screen folds the lists after the choice.
      (buttons[vars.cursor] || buttons[0])?.click();
    } else if (e.key === "Escape") {
      input.value = "";
      vars.query = "";
      drawFamilies();
    }
  });
  $("onlydiff")?.addEventListener("change", (e) => {
    vars.onlyDiff = e.target.checked;
    drawFamilies();
  });
  $("side").querySelectorAll("[data-order]").forEach((b) =>
    b.addEventListener("click", () => {
      vars.order = b.dataset.order;
      stored("order", b.dataset.order);
      press($("side"), "order", b.dataset.order);
      drawFamilies();
    }),
  );
  $("varlist").addEventListener("click", (e) => {
    const b = e.target.closest("button.fam");
    if (b) pickFamily(b.dataset.fam);
  });
  $("varlist").addEventListener(
    "toggle",
    (e) => {
      const c = e.target.dataset?.cat;
      if (c) e.target.open ? vars.closed.delete(c) : vars.closed.add(c);
    },
    true,
  );
  drawFamilies();
}

function familyButton(f) {
  const on = state.run.id && state.run.catalog.byId.get(state.run.id)?.family === f;
  const parts = f.members.length > 1 ? ` · ${f.members.length} ${f.members[0].process !== null ? "processes" : "parts"}` : "";
  const shorts = `${f.shorts.slice(0, 3).join(", ")}${f.shorts.length > 3 ? ", …" : ""}`;
  const size = f.status === "differs" && f.rel !== null ? ` · ${esc(upTo(f.rel))}` : "";
  const problem = f.problem ? ` <span class="tag ${f.problem}">${f.problem === "new" ? "new NaN or bounds" : "NaN or bounds"}</span>` : "";
  return `<button type="button" class="fam ${on ? "on" : ""}" data-fam="${esc(f.key)}" role="option" aria-selected="${Boolean(on)}">
    <span class="dot ${esc(f.status)}" aria-hidden="true"></span>
    <span class="nm">${esc(f.name)}</span>
    <span class="sn">${esc(shorts)} · ${esc(KIND_LABELS[f.kind] || f.kind)}${parts}${size}${problem}</span>
  </button>`;
}

function drawFamilies() {
  const cat = state.run.catalog;
  const { query, onlyDiff } = vars;
  let fams = onlyDiff ? cat.families.filter((f) => f.status === "differs") : cat.families;
  let html;
  if (!cat.families.length) {
    html = note("No variable of this simulation could be read.");
  } else if (query.trim()) {
    fams = search(fams, query).slice(0, 40);
    html = fams.length ? fams.map(familyButton).join("") : `<p class="note">No variable matches “${esc(query)}”.</p>`;
  } else if (vars.order === "size") {
    // Largest difference first, then the variables that differ by an unknown amount, then the rest.
    const score = (f) => (f.problem === "new" ? 10 : 0) + (f.status === "differs" ? (f.rel ?? 2) + 1 : 0);
    fams = [...fams].sort((a, b) => score(b) - score(a) || a.name.localeCompare(b.name));
    html = fams.map(familyButton).join("") || note("No variable differs from the baseline.");
  } else {
    html =
      TOPIC_ORDER.map((c) => {
        const fs = fams.filter((f) => f.topic === c);
        if (!fs.length) return "";
        const nd = fs.filter((f) => f.status === "differs").length;
        return `<details data-cat="${esc(c)}" ${vars.closed.has(c) ? "" : "open"}><summary>${esc(c)} <span class="n">${fs.length}${nd ? `, ${nd} ${differ(nd)}` : ""}</span></summary>${fs.map(familyButton).join("")}</details>`;
      }).join("") || note("No variable differs from the baseline.");
  }
  $("varlist").innerHTML = html;
  drawCursor();
}

/** Mark the family under the keyboard cursor while a search is typed. */
function drawCursor() {
  const buttons = [...$("varlist").querySelectorAll("button.fam")];
  const searching = vars.query.trim() !== "";
  buttons.forEach((b, i) => b.classList.toggle("cursor", searching && i === vars.cursor));
  const cursor = buttons[vars.cursor];
  if (!searching || !cursor) return;
  // The list scrolls first; the page moves only as far as it takes to show the cursor.
  scrollWithin($("varlist"), cursor);
  cursor.scrollIntoView({ block: "nearest" });
}

/**
 * Open the variant of the family with key `key` that best matches the search.
 *
 * Without a search, open the variant with the largest difference,
 * or the default variant of the family if no variant differs.
 */
function pickFamily(key) {
  const f = state.run.catalog.families.find((x) => x.key === key);
  if (!f) return;
  const largest = f.members
    .flatMap((m) => m.variants)
    .filter((v) => v.status === "differs" && v.rel !== null && v.rel !== undefined)
    .sort((a, b) => b.rel - a.rel)[0];
  const v = vars.query.trim() || !largest ? bestVariant(f, vars.query) : largest;
  location.hash = `${state.run.key}/${v.id}`;
}

/** Mark the family of the variable on screen in the list. */
export function markFamily(familyKey) {
  $("varlist")?.querySelectorAll("button.fam").forEach((b) => {
    const on = b.dataset.fam === familyKey;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", String(on));
  });
}
