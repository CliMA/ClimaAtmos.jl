// The left column: the list of simulations, grouped by the job that ran them, and inside a
// simulation the list of its variables, grouped by topic or ordered by their difference from
// the baseline, with a fuzzy search over both.

import { $, esc, note, segmented, press } from "./dom.js";
import { stored } from "./prefs.js";
import { upTo, differ } from "./format.js";
import { KIND_LABELS } from "./kinds.js";
import { CATEGORY_ORDER, fuzzyScore, search, bestVariant } from "./catalog.js";
import { state, store } from "./state.js";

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
    <input id="simfilter" type="search" placeholder="Filter by name or job" autocomplete="off" value="${esc(state.sims.query)}" aria-label="Filter simulations">
    ${store.base ? `<label class="check"><input type="checkbox" id="simdiff" ${state.sims.onlyDiff ? "checked" : ""}> Only those that differ <span class="n">(${ndiff})</span></label>` : ""}
    <div id="simlist" class="simlist"></div>
  </section>`;
}

function bindSimulationPanel() {
  $("simfilter").addEventListener("input", (e) => {
    state.sims.query = e.target.value;
    drawSimulations();
  });
  $("simdiff")?.addEventListener("change", (e) => {
    state.sims.onlyDiff = e.target.checked;
    drawSimulations();
  });
  $("simlist").addEventListener(
    "toggle",
    (e) => {
      const g = e.target.dataset?.group;
      if (g) e.target.open ? state.sims.closed.delete(g) : state.sims.closed.add(g);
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
  return `<a href="#${esc(k)}" class="sim ${k === state.run.key ? "on" : ""}" title="${esc(job?.label || k)}">
    <span class="dot ${s.cls}" aria-hidden="true"></span><span class="name">${esc(k)}</span>
    <span class="meta">${esc(s.text)}${failed}${tag(s.problem)}</span></a>`;
}

function drawSimulations() {
  const q = state.sims.query.trim().toLowerCase();
  const list = $("simlist");
  // Letters in order, as in "barowave" for baroclinic_wave_equil, in the key or the job label.
  const scored = [...store.runs.keys()]
    .filter((k) => !state.sims.onlyDiff || differs(k))
    .map((k) => [q ? fuzzyScore(q, `${k} ${(store.jobOf(k)?.label || "").toLowerCase()}`.toLowerCase()) - k.length / 100 : 0, k])
    .filter(([sc]) => Number.isFinite(sc));
  if (q) {
    const best = scored.sort((a, b) => b[0] - a[0]).map(([, k]) => k);
    list.innerHTML = best.length ? best.map(simItem).join("") : note("No simulation matches.");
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
          const open = !state.sims.closed.has(g) || ks.includes(state.run.key);
          return `<details data-group="${esc(g)}" ${open ? "open" : ""}><summary>${esc(g)} <span class="n">${ks.length}${nd ? `, ${nd} ${differ(nd)}` : ""}</span></summary>${ks.map(simItem).join("")}</details>`;
        })
        .join("") || note(store.runs.size ? "No simulation matches." : "No simulation left output.");
  }
  list.querySelector("a.sim.on")?.scrollIntoView({ block: "nearest" });
}

/** The left column of the overview: the simulations only. */
export function renderSimulationList() {
  $("side").innerHTML = simulationPanel(false);
  bindSimulationPanel();
}

/** The left column while the variables of a simulation load. */
export function renderLoadingBrowser() {
  $("side").innerHTML = `${simulationPanel(true)}<section class="sidepart vars">${note("Loading the variables…")}</section>`;
  bindSimulationPanel();
}

/** Show `text` in place of the variable list. */
export function browserNote(text) {
  $("side").querySelector(".vars").innerHTML = note(text);
}

/** The left column of a simulation: the simulations, compact, and its variables. */
export function renderBrowser() {
  const { catalog: cat, onlyDiff } = state.run;
  const ndiff = cat.families.filter((f) => f.status === "differs").length;
  const skipped = state.run.pr.index.skipped;
  $("side").innerHTML = `
    ${simulationPanel(true)}
    <section class="sidepart vars" aria-label="Variables">
      <div class="sidehead"><h2>Variables</h2><span class="n">${cat.families.length}</span></div>
      <input id="varsearch" type="search" placeholder="Search: temperature, ta, rain…" autocomplete="off" value="${esc(state.run.query)}" aria-controls="varlist" aria-label="Search variables">
      ${store.base ? `<label class="check"><input type="checkbox" id="onlydiff" ${onlyDiff ? "checked" : ""}> Only those that differ <span class="n">(${ndiff})</span></label>
        <div class="order">${segmented("order", [["topic", "By topic", null], ["size", "Largest difference first", null]], state.run.order)}</div>` : ""}
      <div id="varlist" class="varlist" role="listbox" aria-label="Variables"></div>
      ${skipped.length ? note(`Left out: ${skipped.join("; ")}`) : ""}
    </section>`;
  bindSimulationPanel();
  const input = $("varsearch");
  input.addEventListener("input", () => {
    state.run.query = input.value;
    state.run.cursor = 0;
    drawFamilies();
  });
  input.addEventListener("keydown", (e) => {
    const buttons = [...$("varlist").querySelectorAll("button.fam")];
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      state.run.cursor = Math.max(0, Math.min(buttons.length - 1, state.run.cursor + (e.key === "ArrowDown" ? 1 : -1)));
      drawCursor();
    } else if (e.key === "Enter") {
      e.preventDefault();
      const b = buttons[state.run.cursor] || buttons[0];
      if (b) pickFamily(b.dataset.fam);
    } else if (e.key === "Escape") {
      input.value = "";
      state.run.query = "";
      drawFamilies();
    }
  });
  $("onlydiff")?.addEventListener("change", (e) => {
    state.run.onlyDiff = e.target.checked;
    drawFamilies();
  });
  $("side").querySelectorAll("[data-order]").forEach((b) =>
    b.addEventListener("click", () => {
      state.run.order = b.dataset.order;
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
      if (c) e.target.open ? state.run.closed.delete(c) : state.run.closed.add(c);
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
  const { catalog: cat, query, onlyDiff } = state.run;
  let fams = onlyDiff ? cat.families.filter((f) => f.status === "differs") : cat.families;
  let html;
  if (!cat.families.length) {
    html = note("No variable of this simulation could be read.");
  } else if (query.trim()) {
    fams = search(fams, query).slice(0, 40);
    html = fams.length ? fams.map(familyButton).join("") : `<p class="note">No variable matches “${esc(query)}”.</p>`;
  } else if (state.run.order === "size") {
    // Largest difference first, then the variables that differ by an unknown amount, then the rest.
    const score = (f) => (f.problem === "new" ? 10 : 0) + (f.status === "differs" ? (f.rel ?? 2) + 1 : 0);
    fams = [...fams].sort((a, b) => score(b) - score(a) || a.name.localeCompare(b.name));
    html = fams.map(familyButton).join("") || note("No variable differs from the baseline.");
  } else {
    html =
      CATEGORY_ORDER.map((c) => {
        const fs = fams.filter((f) => f.category === c);
        if (!fs.length) return "";
        const nd = fs.filter((f) => f.status === "differs").length;
        return `<details data-cat="${esc(c)}" ${state.run.closed.has(c) ? "" : "open"}><summary>${esc(c)} <span class="n">${fs.length}${nd ? `, ${nd} ${differ(nd)}` : ""}</span></summary>${fs.map(familyButton).join("")}</details>`;
      }).join("") || note("No variable differs from the baseline.");
  }
  $("varlist").innerHTML = html;
  drawCursor();
}

/** Mark the family under the keyboard cursor while a search is typed. */
function drawCursor() {
  const buttons = [...$("varlist").querySelectorAll("button.fam")];
  const searching = state.run.query.trim() !== "";
  buttons.forEach((b, i) => b.classList.toggle("cursor", searching && i === state.run.cursor));
  if (searching) buttons[state.run.cursor]?.scrollIntoView({ block: "nearest" });
}

/** Open a family: the variant that best matches the search, or the family's default variant. */
function pickFamily(key) {
  const f = state.run.catalog.families.find((x) => x.key === key);
  if (f) location.hash = `${state.run.key}/${bestVariant(f, state.run.query).id}`;
}

/** Mark the family of the variable on screen in the list. */
export function markFamily(familyKey) {
  $("varlist")?.querySelectorAll("button.fam").forEach((b) => {
    const on = b.dataset.fam === familyKey;
    b.classList.toggle("on", on);
    b.setAttribute("aria-selected", String(on));
  });
}
