// The header of the page and the overview of a build: the number of simulations that differ
// from the baseline, the variables with non-finite values or values outside their bounds, the
// matrix of simulations against variables, and the jobs with their run times.

import { $, esc, note, segmented, PLOT } from "./dom.js";
import { duration, count, differ } from "./format.js";
import { matrixFigure } from "./figures.js";
import { state, store, figureOpts } from "./state.js";

/** The header: the build, its pull request, and the choice of baseline, which calls `onBaseline`. */
export function renderHeader(onBaseline) {
  const { pipeline, build } = store.manifest;
  $("crumb").innerHTML =
    `<a href="${esc(build.url)}">${esc(pipeline.org)}/${esc(pipeline.slug)} build ${esc(build.number)}</a>` +
    (build.state ? ` <span class="chip ${esc(build.state)}">${esc(build.state)}</span>` : "");
  $("headline").textContent = build.message || `Build ${build.number}`;
  const parts = [];
  if (build.pr) parts.push(`<a href="${esc(build.pr_url)}">pull request ${esc(build.pr)}</a>`);
  if (build.branch) parts.push(`branch <code>${esc(build.branch)}</code>`);
  if (build.commit) parts.push(`commit <code>${esc(String(build.commit).slice(0, 9))}</code>`);
  if (!store.baselines.length) parts.push("no baseline");
  $("sub").innerHTML = parts.join(" · ");
  const items = store.baselines.map((b) => [b.key, b.label, null]);
  $("basesel").innerHTML = store.baselines.length
    ? `<span class="n">Compare with</span> ${segmented("base", items, store.baseKey)}${store.baseNote ? ` <span class="n">${esc(store.baseNote)}</span>` : ""}`
    : "";
  $("basesel").querySelectorAll("[data-base]").forEach((b) => b.addEventListener("click", () => onBaseline(b.dataset.base)));
  document.title = `Build ${build.number} output`;
}

/** The overview of the build in the main column. */
export function renderOverview() {
  const m = store.manifest;
  const runs = [...store.runs.values()];
  // The simulations with a variable that could be read; the others are listed in a note.
  const readable = runs.filter((r) => r.variables.length);
  const differing = runs.filter((r) => store.verdict(r.key).cls === "differs").length;
  const baseJobs = new Map((store.base?.jobs || []).map((j) => [j.label, j]));
  const total = (js) => js.reduce((s, j) => s + (j.run_s || 0), 0);
  const matched = m.jobs.filter((j) => baseJobs.get(j.label)?.run_s && j.run_s);
  const matchedBase = matched.map((j) => baseJobs.get(j.label));
  const ratio = matched.length ? total(matched) / total(matchedBase) : null;
  const tiles = [
    ["Jobs", `${m.jobs.filter((j) => j.state === "passed").length} passed`, jobStates(m.jobs)],
    ["Simulations", `${runs.length}`, !readable.length ? "" : store.base ? `${differing} ${differ(differing)}, ${runs.length - differing} match or are new` : "no baseline"],
    [
      "Run time of matched jobs",
      ratio ? `${ratio >= 1 ? "+" : ""}${(100 * (ratio - 1)).toFixed(1)} %` : "–",
      ratio ? `${duration(total(matched))} against ${duration(total(matchedBase))}` : "no baseline times",
    ],
  ];
  const columns = [["label", "Job"], ["state", "State"], ["run_s", "Run time"], ["base_s", "Baseline"], ["change", "Change"], ["out", "Output"]];
  $("view").innerHTML = `
    <h2 class="finding">${esc(headline(readable.length, differing))}</h2>
    <div class="tiles">${tiles.map(([a, b, c]) => `<div class="tile"><p class="k">${esc(a)}</p><p class="v">${esc(b)}</p><p class="n">${esc(c)}</p></div>`).join("")}</div>
    ${[...(m.notes || []), store.baseNote].filter(Boolean).map(note).join("")}
    ${unreadPanel(runs)}
    ${problemsPanel(runs)}
    ${!readable.length ? "" : `<section class="panel">
      ${store.base
        ? `<h3>Output against ${esc(store.baseLabel)}, by simulation and variable</h3>
      <p class="legend"><span class="dot same"></span>matches <span class="dot new"></span>not in the baseline; a cell that differs is shaded by its largest difference as a fraction of the field's range. Select a cell to open it.</p>`
        : `<h3>Output by simulation and variable</h3>
      <p class="legend">A cell marks a variable that a simulation wrote. Select a cell to open it.</p>`}
      <div id="matrix" class="plot tall"></div>
    </section>`}
    <section class="panel">
      <h3>Jobs</h3>
      <div class="scroll"><table class="jobs stack">
        <thead><tr>${columns.map(([k, t]) => `<th><button data-sort="${k}">${t}</button></th>`).join("")}</tr></thead>
        <tbody id="jobrows"></tbody>
      </table></div>
    </section>`;

  drawJobs(m.jobs, baseJobs);
  drawMatrix(readable);
  $("view").focus({ preventScroll: true });
}

/** The sentence that opens the overview: how many simulations differ from the baseline selected. */
function headline(n, differing) {
  if (!n) return "No simulation of this build left NetCDF output that could be read";
  if (!store.base) return `${count(n, "simulation")} with NetCDF output`;
  const base = store.baseLabel;
  if (n === 1) return `The simulation gives ${differing ? "output that differs from" : "the same output as"} ${base}`;
  if (differing) return `${differing} of ${n} simulations ${differing === 1 ? "gives" : "give"} output that differs from ${base}`;
  return `All ${n} simulations give the same output as ${base}`;
}

// The states of a Buildkite job that failed.
const FAILED = new Set(["failed", "timed_out", "canceled", "expired"]);
// The states of a job that has not finished. A job behind a later wait, such as the staging of
// the reproducibility results, is still waiting when the viewer step reads the job list.
const PENDING = new Set([
  "waiting", "blocked", "scheduled", "assigned", "accepted", "reserved", "running", "canceling",
  "timing_out", "pending", "limited", "limiting", "platform_limited", "platform_limiting",
]);
// The states of a job that did not run, because of a condition or an earlier failure.
const NOT_RUN = new Set(["skipped", "broken", "waiting_failed", "blocked_failed", "not_run"]);

/** How many jobs did not pass, by kind: "2 failed, 1 soft failed, 3 not finished". */
function jobStates(jobs) {
  const n = { failed: 0, soft: 0, notRun: 0, pending: 0, unknown: 0 };
  for (const { state } of jobs) {
    if (state === "passed") continue;
    if (state === "soft_failed") n.soft++;
    else if (FAILED.has(state)) n.failed++;
    else if (PENDING.has(state)) n.pending++;
    else if (NOT_RUN.has(state)) n.notRun++;
    else n.unknown++;
  }
  const parts = [
    n.failed && `${n.failed} failed`,
    n.soft && `${n.soft} soft failed`,
    n.notRun && `${n.notRun} did not run`,
    n.pending && `${n.pending} not finished`,
    n.unknown && `${n.unknown} with an unknown state`,
  ];
  return parts.filter(Boolean).join(", ") || "none failed";
}

/** The job table, sortable by each column. */
function drawJobs(jobs, baseJobs) {
  const rows = jobs.map((j, i) => {
    const b = baseJobs.get(j.label);
    const change = j.run_s && b?.run_s ? j.run_s / b.run_s - 1 : null;
    const out = (j.runs || []).filter((k) => store.runs.has(k)).map((k) => ({ k, s: store.verdict(k) }));
    return { j, i, b, change, out };
  });
  const value = {
    label: (r) => r.j.label,
    state: (r) => r.j.state,
    run_s: (r) => r.j.run_s ?? -1,
    base_s: (r) => r.b?.run_s ?? -1,
    change: (r) => r.change ?? -Infinity,
    out: (r) => r.out.length,
    order: (r) => r.i,
  };
  const draw = () => {
    const { key, dir } = state.sort;
    const val = value[key] || value.order;
    rows.sort((a, b) => {
      const x = val(a);
      const y = val(b);
      return (typeof x === "string" ? x.localeCompare(y) : x - y) * dir;
    });
    $("jobrows").innerHTML = rows
      .map(({ j, b, change, out }) => {
        const c = change === null ? "–" : `${change > 0 ? "+" : ""}${(100 * change).toFixed(1)} %`;
        const cls = change !== null && Math.abs(change) > 0.2 ? (change > 0 ? "slower" : "faster") : "";
        const o = out.map(({ k, s }) => `<a href="#${esc(k)}"><span class="dot ${s.cls}"></span>${esc(k)}</a>`).join(" ");
        return `<tr><td><a href="${esc(j.url)}">${esc(j.label)}</a></td><td><span class="chip ${esc(j.state)}">${esc(j.state)}</span></td>
          <td>${duration(j.run_s)}</td><td>${duration(b?.run_s)}</td><td class="${cls}">${c}</td><td>${o || "–"}</td></tr>`;
      })
      .join("");
  };
  draw();
  $("view").querySelectorAll("[data-sort]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const k = btn.dataset.sort;
      state.sort = { key: k, dir: state.sort.key === k ? -state.sort.dir : k === "change" || k === "run_s" ? -1 : 1 };
      draw();
    }),
  );
}

/** The matrix of simulations against variables; a click opens the variable. */
function drawMatrix(runs) {
  if (!runs.length) return;
  const div = $("matrix");
  if (!window.Plotly) {
    div.innerHTML = note("The plotting library did not load, so the figures are missing.");
    return;
  }
  const fig = matrixFigure(runs, (r, id) => store.info(r.key, id), figureOpts());
  Plotly.react(div, fig.data, fig.layout, { ...PLOT, displayModeBar: false });
  div.on("plotly_click", (ev) => {
    const p = ev.points && ev.points[0];
    if (!p || p.z === null) return;
    const run = store.runs.get(p.y);
    // Open the variable of that name with the largest difference.
    const vs = run.variables.filter((x) => x.short_name === p.x);
    const v = vs.sort((a, b) => (store.info(run.key, b.id).rel ?? -1) - (store.info(run.key, a.id).rel ?? -1))[0];
    if (v) location.hash = `${p.y}/${v.id}`;
  });
}

/** Simulations whose output could not be read at all, as a job that failed can leave it. */
function unreadPanel(runs) {
  const unread = runs.filter((r) => store.verdict(r.key).unread);
  if (!unread.length) return "";
  const links = unread.map((r) => `<a href="#${esc(r.key)}">${esc(r.key)}</a>`).join(", ");
  return `<p class="note">The output of ${count(unread.length, "simulation")} could not be read: ${links}. ${unread.length === 1 ? "Its page lists" : "Each page lists"} why.</p>`;
}

/** Simulations and variables with non-finite values or values outside their bounds. */
function problemsPanel(runs) {
  const rows = [];
  for (const r of runs) {
    for (const v of r.variables) {
      const n = v.nonfinite || 0;
      const b = v.violations || 0;
      if (n || b) rows.push({ key: r.key, id: v.id, n, b, problem: store.info(r.key, v.id).problem });
    }
  }
  if (!rows.length) return "";
  rows.sort((a, b) => (a.problem === "new" ? 0 : 1) - (b.problem === "new" ? 0 : 1) || b.n - a.n || b.b - a.b);
  const fresh = rows.filter((r) => r.problem === "new").length;
  const what = (r) => [r.n ? `${r.n} non-finite` : "", r.b ? `${r.b} outside bounds` : ""].filter(Boolean).join(", ");
  const base = Boolean(store.base);
  const inBase = (r) => (!base ? "" : r.problem === "new" ? ", none in the baseline" : ", also in the baseline");
  const line = (r) => `<li class="${r.problem === "new" ? "new" : ""}"><a href="#${esc(r.key)}/${esc(r.id)}">${esc(r.key)} · ${esc(r.id)}</a>
    <span class="n">${what(r)}${inBase(r)}</span></li>`;
  const have = (n) => `${count(n, "variable")} ${n === 1 ? "has" : "have"} non-finite values or values outside ${n === 1 ? "its" : "their"} bounds`;
  const heading = !base ? have(rows.length) : fresh ? `${have(fresh)} that the baseline does not have` : `${have(rows.length)}, as in the baseline`;
  return `<section class="panel problems ${fresh ? "new" : ""}">
    <h3>${heading}</h3>
    <details ${fresh ? "open" : ""}><summary>${count(rows.length, "variable")}</summary><ul>${rows.slice(0, 200).map(line).join("")}</ul></details>
  </section>`;
}
