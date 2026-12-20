// The header of the page and the overview of a build: the number of simulations that differ
// from the baseline, the table of what changed by simulation and quantity, the variables with
// non-finite values or values outside their bounds, the table of all output, and the jobs with
// their run times.

import { $, esc, note, segmented, breakable, purgePlots } from "./dom.js";
import { duration, count, differ, percent, upTo, relText } from "./format.js";
import { outputGrid, TOPIC_LABELS } from "./catalog.js";
import { sizeClass, cellInfo } from "./compare.js";
import { state, store } from "./state.js";

// The order of the job table: the column and its direction.
let sort = { key: "order", dir: 1 };

/**
 * The header: the build, its pull request, and the choice of baseline.
 *
 * A choice of baseline calls `onBaseline`.
 */
export function renderHeader(onBaseline) {
  const { pipeline, build } = store.manifest;
  $("crumb").innerHTML =
    `<a href="${esc(build.url)}">${esc(pipeline.org)}/${esc(pipeline.slug)} build ${esc(build.number)}</a>` +
    (build.state ? ` <span class="chip ${esc(build.state)}">${esc(build.state)}</span>` : "");
  $("headline").textContent = build.message || `Build ${build.number}`;
  $("headline").title = $("headline").textContent;
  const parts = [];
  if (build.pr) parts.push(`<a href="${esc(build.pr_url)}">pull request ${esc(build.pr)}</a>`);
  if (build.branch) parts.push(`branch <code>${esc(build.branch)}</code>`);
  if (build.commit) parts.push(`commit <code>${esc(String(build.commit).slice(0, 9))}</code>`);
  if (!store.baselines.length) parts.push("no baseline");
  $("sub").innerHTML = parts.join(" · ");
  // The label of a baseline in short, such as "main, build 33461";
  // the title of the button has the whole label.
  const short = (b) => (b.number ? `${b.key === "previous" ? "previous push" : b.key}, build ${b.number}` : b.label);
  const items = store.baselines.map((b) => [b.key, short(b), null, b.label]);
  // The baseline buttons are built again; the one that had the focus gets it back.
  const focused = document.activeElement?.closest?.("#basesel [data-base]")?.dataset.base;
  $("basesel").innerHTML = store.baselines.length
    ? `<span class="n">Compare with</span> ${segmented("base", items, store.baseKey, "Compare with")}${store.baseNote ? ` <span class="n">${esc(store.baseNote)}</span>` : ""}`
    : "";
  $("basesel").querySelectorAll("[data-base]").forEach((b) => b.addEventListener("click", () => onBaseline(b.dataset.base)));
  if (focused) $("basesel").querySelector(`[data-base="${CSS.escape(focused)}"]`)?.focus();
  document.title = `Build ${build.number} output`;
}

/** The overview of the build in the main column. */
export function renderOverview() {
  const m = store.manifest;
  const runs = [...store.runs.values()];
  // The simulations with a variable that could be read; the others are listed in a note.
  const readable = runs.filter((r) => r.variables.length);
  const differing = runs.filter((r) => store.verdict(r.key).cls === "differs").length;
  const fresh = runs.filter((r) => store.verdict(r.key).cls === "new").length;
  const matching = runs.filter((r) => store.verdict(r.key).cls === "same").length;
  const baseJobs = new Map((store.base?.jobs || []).map((j) => [j.label, j]));
  const total = (js) => js.reduce((s, j) => s + (j.run_s || 0), 0);
  const matched = m.jobs.filter((j) => baseJobs.get(j.label)?.run_s && j.run_s);
  const matchedBase = matched.map((j) => baseJobs.get(j.label));
  const ratio = matched.length ? total(matched) / total(matchedBase) : null;
  const tiles = [
    ["Jobs", `${m.jobs.filter((j) => j.state === "passed").length} passed`, jobStates(m.jobs)],
    ["Simulations", `${runs.length}`, !readable.length ? "" : store.base ? [`${differing} ${differ(differing)}`, `${matching} match`, fresh ? `${fresh} not in the baseline` : ""].filter(Boolean).join(", ") : "no baseline"],
    store.base
      ? [
          "Run time of matched jobs",
          ratio ? `${ratio >= 1 ? "+" : ""}${(100 * (ratio - 1)).toFixed(1)} %` : "–",
          ratio ? `${duration(total(matched))} against ${duration(total(matchedBase))}` : "no baseline times",
        ]
      : ["Run time of the jobs", duration(total(m.jobs)), "no baseline to compare with"],
  ];
  // Without a baseline, the columns of the baseline's run times would hold dashes only.
  const columns = [["label", "Job"], ["state", "State"], ["run_s", "Run time"], ["base_s", "Baseline"], ["change", "Change"], ["out", "Output"]].filter(
    ([k]) => store.base || (k !== "base_s" && k !== "change"),
  );
  // On a phone the long job table starts folded.
  const phone = matchMedia("(max-width: 600px)").matches;
  const infoOf = (r, id) => cellInfo(r, id, store.baseKey, store.baseRuns.get(r.key), Boolean(store.base));
  const tip = document.querySelector(".gridtip");
  if (tip) tip.hidden = true;
  purgePlots($("view"));
  $("view").innerHTML = `
    <h2 class="finding">${esc(headline(readable.length, differing, runs.length))}</h2>
    <div class="tiles">${tiles.map(([a, b, c]) => `<div class="tile"><p class="k">${esc(a)}</p><p class="v">${esc(b)}</p><p class="n">${esc(c)}</p></div>`).join("")}</div>
    ${[...(m.notes || []), store.baseNote].filter(Boolean).map(note).join("")}
    ${changesPanel(readable, infoOf)}
    ${unreadPanel(runs)}
    ${problemsPanel(runs)}
    ${readable.length ? `<details class="panel fold allout" id="allout" ${(allOpen ?? !store.base) ? "open" : ""}>
      <summary><h3>All output, by simulation and quantity</h3> <span class="n" id="alloutn"></span></summary>
    </details>` : ""}
    <details class="panel fold jobspanel" ${phone ? "" : "open"}>
      <summary><h3>Jobs</h3> <span class="n">${m.jobs.length}</span></summary>
      <div class="scroll"><table class="jobs stack">
        <thead><tr>${columns.map(([k, t]) => `<th><button data-sort="${k}">${t}</button></th>`).join("")}</tr></thead>
        <tbody id="jobrows"></tbody>
      </table></div>
    </details>`;

  drawJobs(m.jobs, baseJobs);
  bindGrid($("changes"));
  if (readable.length) allOutput(readable, runs.filter((r) => !r.variables.length), infoOf);
  // The focus moves to the overview after navigation, not after a switch of the header: to the
  // link that the reader followed from it, where there is one, with the page and its table
  // scrolled as the reader left them.
  const at = document.activeElement;
  if (!at || at === document.body || $("view").contains(at)) {
    const back = followed && [...(document.querySelector(followed.box)?.querySelectorAll(followed.sel) || [])].find((a) => a.getAttribute("href") === followed.href);
    if (back) {
      const wrap = back.closest(".gridwrap");
      if (wrap) [wrap.scrollTop, wrap.scrollLeft] = followed.wrap;
      scrollTo(0, followed.y);
      back.focus({ preventScroll: true });
      // The tooltip of the cell shows once the scrolling of the page has settled.
      requestAnimationFrame(() => requestAnimationFrame(() => back.matches(":focus-visible") && back.dispatchEvent(new FocusEvent("focusin", { bubbles: true }))));
    } else $("view").focus({ preventScroll: true });
  }
}

// Whether the reader opened or closed the table of all output, and the link last followed from
// the overview with the scroll positions of the page and of its table, so that all of them hold
// when the reader returns.
let allOpen = null;
let followed = null;
$("view")?.addEventListener("click", (e) => {
  const a = e.target.closest?.("a[href^='#']");
  if (!a || state.run.key) return;
  const table = a.closest("#changes, #allout");
  const sel = ["td.c a", "th.rn a", "td.num1 a", "td.num2 a"].find((x) => a.matches(x)) || "a";
  const wrap = a.closest(".gridwrap");
  followed = { href: a.getAttribute("href"), box: table ? `#${table.id}` : "#view", sel, y: scrollY, wrap: wrap ? [wrap.scrollTop, wrap.scrollLeft] : [0, 0] };
});

/** The sentence that opens the overview: how many simulations differ from the baseline selected. */
function headline(n, differing, total = n) {
  if (!n) return "No simulation of this build left NetCDF output that could be read";
  if (!store.base) return n === total ? `${count(n, "simulation")} with NetCDF output` : `${count(total, "simulation")}, ${n} with NetCDF output that could be read`;
  const base = store.baseName;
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
    const { key, dir } = sort;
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
        const o = out.map(({ k, s }) => `<a href="#${esc(k)}"><span class="dot ${s.cls}"></span>${breakable(k)}</a>`).join(" ");
        const base = store.base ? `<td data-label="Baseline">${duration(b?.run_s)}</td><td data-label="Change" class="${cls}">${c}</td>` : "";
        return `<tr><td><a href="${esc(j.url)}">${esc(j.label)}</a></td><td><span class="chip ${esc(j.state)}">${esc(j.state)}</span></td>
          <td data-label="Run time">${duration(j.run_s)}</td>${base}<td data-label="Output">${o || "–"}</td></tr>`;
      })
      .join("");
  };
  draw();
  $("view").querySelectorAll("[data-sort]").forEach((btn) =>
    btn.addEventListener("click", () => {
      const k = btn.dataset.sort;
      sort = { key: k, dir: sort.key === k ? -sort.dir : k === "change" || k === "run_s" ? -1 : 1 };
      draw();
    }),
  );
}

/**
 * The table of what changed against the selected baseline.
 *
 * It has one row per simulation with a variable that differs or is not in the baseline, and one
 * column per quantity with such a variable; a line under it names the simulations that the
 * baseline does not have.
 */
function changesPanel(runs, infoOf) {
  if (!store.base) return "";
  const missing = runs.filter((r) => store.verdict(r.key).cls === "new");
  const absent = missing.length
    ? `<p class="n">Not in ${esc(store.baseName)}: ${missing.map((r) => `<a href="#${esc(r.key)}">${esc(r.key)}</a>`).join(", ")}.</p>`
    : "";
  const grid = outputGrid(runs.filter((r) => !missing.includes(r)), infoOf);
  if (!grid.rows.length) return absent ? `<section class="panel changes">${absent}</section>` : "";
  return `<section class="panel changes" id="changes">
    <h3>Changes against ${esc(store.baseName)}<span class="wide">, by simulation and quantity</span></h3>
    ${legend(grid)}
    ${gridTable(grid, true)}
    ${absent}
  </section>`;
}

/** Fill the table of all output when its panel first opens, and keep whether it is open. */
function allOutput(runs, unread, infoOf) {
  const panel = $("allout");
  const grid = outputGrid(runs, infoOf, true);
  const nq = grid.groups.reduce((n, g) => n + g.cols.length, 0);
  $("alloutn").textContent = `${count(runs.length + unread.length, "simulation")}, ${count(nq, "quantity", "quantities")}`;
  const fill = () => {
    if (!panel.open || panel.querySelector("table")) return;
    panel.insertAdjacentHTML("beforeend", `${legend(grid)}${gridTable(grid, false, unread)}`);
    bindGrid(panel);
  };
  panel.addEventListener("toggle", () => {
    allOpen = panel.open;
    fill();
  });
  fill();
}

/** The legend of a table of the overview. */
function legend(grid) {
  const key = (cls, text) => `<span class="lkey"><span class="sw ${cls}"></span>${text}</span>`;
  const how = (opens) =>
    `<p class="legend">A column holds a quantity with its updraft and environment parts, or a tendency with all its processes, and a blank cell is a quantity that the simulation does not write. A cell opens ${opens}; from the name of a simulation, the arrow keys move through its cells.</p>`;
  if (!store.base) return `<p class="legend">${key("none", "written by the simulation")}</p>${how("the first variable of its quantity")}`;
  const unknown = grid.rows.some((r) => [...r.cells.values()].some((c) => c.status === "differs" && sizeClass(c.rel) === "dx"));
  const sizes = [["d0", "below 10⁻⁴ %"], ["d1", "to 0.01 %"], ["d2", "to 1 %"], ["d3", "to 10 %"], ["d4", "10 % or more"], ...(unknown ? [["dx", "size not known, or not in the plotted values"]] : [])];
  return `<p class="legend"><span class="keys">Largest difference as a fraction of the field's range: ${sizes.map(([c, t]) => key(c, t)).join(" ")}</span>
    <span class="keys">${key("same", "matches")} ${key("new", `not in ${esc(store.baseShort)}`)}</span></p>
    ${how("the variable of its quantity that differs most, or its first variable where none differs")}`;
}

/**
 * The label of a quantity above its column.
 *
 * A tendency is labeled without the star that stands for its processes.
 */
const columnLabel = (key) => key.replace(/_\*$/, "");

/** What a cell of the tables of the overview says, for its label and its tooltip. */
function cellText(row, col, c) {
  const names = col.names.length === 1 ? col.names[0] : c.names.size <= 3 ? [...c.names].sort().join(", ") : `${columnLabel(col.key)} (${count(c.names.size, "name")})`;
  const one = c.n === 1;
  const base = store.baseShort;
  const parts = [];
  if (c.nd) parts.push(one ? `differs, ${upTo(c.rel)}` : `${c.nd} of ${count(c.n, "variable")} ${differ(c.nd)}, ${upTo(c.rel)}`);
  if (c.nnew) parts.push(one ? `not in ${base}` : `${c.nnew} of ${count(c.n, "variable")} not in ${base}`);
  if (!c.nd && !c.nnew) parts.push(!store.base ? count(c.n, "variable") : one ? `the same as in ${base}` : `${count(c.n, "variable")}, the same as in ${base}`);
  const most = c.diffs.length > 1 ? `. The largest: ${c.diffs.slice(0, 3).map((d) => `${d.id} ${d.rel > 0 ? percent(d.rel) : relText(d.rel)}`).join(", ")}${c.diffs.length > 3 ? ", …" : ""}` : "";
  return `${names} in ${row.key}: ${parts.join("; ")}${most}`;
}

/**
 * The HTML of a table of the overview.
 *
 * The simulations are the rows, with their counts where `numbers` is set, and the quantities are
 * the columns, grouped by topic with a narrow gap between topics. The simulations of `unread`
 * follow as rows without cells. A quantity column is between 9 and 16 pixels wide, and the table
 * scrolls where it does not fit, with the names, the counts and the header in place.
 */
function gridTable(grid, numbers, unread = []) {
  const cols = grid.groups.flatMap((g, i) => [...(i ? [null] : []), ...g.cols.map((c) => ({ ...c, topic: g.topic }))]);
  const longest = Math.max(12, ...[...grid.rows, ...unread].map((r) => r.key.length));
  const vars = `--rnw: calc(${Math.min(32, longest)}ch + 14px); --nq: ${cols.filter(Boolean).length}; --ngap: ${grid.groups.length - 1}`;
  const colgroup = `<colgroup><col class="rn">${numbers ? '<col class="num1"><col class="num2">' : ""}${cols.map((c) => (c ? "<col>" : '<col class="gap">')).join("")}</colgroup>`;
  const corner = `<th class="rn corner"></th>${numbers ? '<th class="num1 corner"></th><th class="num2 corner"></th>' : ""}`;
  const topics = `<tr class="topics">${corner}${grid.groups
    .map((g, i) => `${i ? '<th class="gap"></th>' : ""}<th class="topic" colspan="${g.cols.length}" title="${esc(g.topic)}"><span data-full="${esc(TOPIC_LABELS[g.topic][0])}" data-short="${esc(TOPIC_LABELS[g.topic][1])}">${esc(TOPIC_LABELS[g.topic][0])}</span></th>`)
    .join("")}</tr>`;
  const lead = `<th class="rn lab" scope="col">Simulation</th>${
    numbers
      ? `<th class="num1 lab" scope="col" title="The variables of the simulation that differ from ${esc(store.baseName)}, of all its variables">Differ</th><th class="num2 lab" scope="col" title="The largest difference among the variables of the simulation, as a fraction of the range of its field, and the variable that has it">Largest</th>`
      : ""
  }`;
  const labels = `<tr class="labels">${lead}${cols
    // Each label lies above the one to its right, so that its descenders, which reach into the
    // next column, are not covered by that column's background.
    .map((c, i) => (c ? `<th class="q" scope="col" data-col="${i}" style="z-index: ${3 + cols.length - i}" title="${esc(`${c.topic}: ${c.names.join(", ")}`)}"><span>${esc(columnLabel(c.key))}</span></th>` : '<th class="gap"></th>'))
    .join("")}</tr>`;
  const name = (r) => `<th class="rn" scope="row"><a href="#${esc(r.key)}">${breakable(r.key)}</a>${r.skipped ? ' <span class="tag new">partly read</span>' : ""}</th>`;
  const body = grid.rows
    .map((row) => {
      const largest = row.top
        ? `<a href="#${esc(row.key)}/${esc(row.top.id)}" tabindex="-1" title="${esc(row.top.id)}">${percent(row.rel)} <span class="qname">${esc(row.top.name)}</span></a>`
        : row.nd ? relText(row.unplotted ? 0 : null) : "–";
      const nums = numbers ? `<td class="num1"><a href="#${esc(row.key)}" tabindex="-1">${row.nd} of ${row.n}${row.nnew ? `, ${row.nnew} new` : ""}</a></td><td class="num2">${largest}</td>` : "";
      const cells = cols
        .map((col, i) => {
          if (!col) return '<td class="gap"></td>';
          const c = row.cells.get(col.key);
          if (!c) return '<td class="c"></td>';
          const cls = c.status === "differs" ? sizeClass(c.rel) : c.status;
          return `<td class="c"><a class="${cls}" href="#${esc(row.key)}/${esc(c.id)}" tabindex="-1" data-col="${i}" aria-label="${esc(cellText(row, col, c))}"></a></td>`;
        })
        .join("");
      return `<tr>${name(row)}${nums}${cells}</tr>`;
    })
    .join("");
  const none = unread.map((r) => `<tr class="unread">${name(r)}${numbers ? "<td></td><td></td>" : ""}<td class="nothing" colspan="${cols.length}">no output could be read</td></tr>`).join("");
  return `<div class="gridbox"><div class="gridwrap${numbers ? " numbers" : ""}" style="${vars}"><table class="grid${numbers ? " numbers" : ""}">${colgroup}<thead>${topics}${labels}</thead><tbody>${body}${none}</tbody></table></div></div>`;
}

const tooltip = () => {
  let tip = document.querySelector(".gridtip");
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "gridtip";
    tip.hidden = true;
    document.body.append(tip);
    addEventListener("scroll", () => (tip.hidden = true), { passive: true });
  }
  return tip;
};

/**
 * The behavior of the tables in `el` under the pointer, the focus, the keys and touch.
 *
 * While the pointer or the focus is on a cell, a tooltip shows what it holds,
 * and its row and column are marked.
 * The arrow keys move between the names and the cells.
 * A first touch shows a cell, and a second opens it.
 * A shade marks an edge with more columns beyond.
 */
function bindGrid(el) {
  if (!el) return;
  const tip = tooltip();
  const unmark = () => el.querySelectorAll(".hot").forEach((h) => h.classList.remove("hot"));
  const show = (a) => {
    unmark();
    a.closest("tr").classList.add("hot");
    a.closest("table").querySelector(`th.q[data-col="${a.dataset.col}"]`)?.classList.add("hot");
    tip.textContent = a.getAttribute("aria-label");
    tip.hidden = false;
    const r = a.getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(r.right + 8, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${r.bottom + 6 + tip.offsetHeight > innerHeight ? r.top - 6 - tip.offsetHeight : r.bottom + 6}px`;
  };
  const hide = () => {
    unmark();
    tip.hidden = true;
  };
  const cell = (e) => e.target.closest?.(".grid td.c a");
  let touch = false;
  let armed = null;
  el.addEventListener("pointerdown", (e) => (touch = e.pointerType === "touch"), true);
  el.addEventListener("pointerover", (e) => {
    const a = cell(e);
    if (e.pointerType === "touch") return;
    if (a) show(a);
    else hide();
  });
  el.addEventListener("pointerleave", (e) => e.pointerType !== "touch" && hide());
  el.addEventListener("focusin", (e) => (cell(e) && e.target.matches(":focus-visible") ? show(e.target) : hide()));
  el.addEventListener("focusout", hide);
  // On a touch screen the first touch on a cell shows what it holds, and a second one opens it.
  el.addEventListener("click", (e) => {
    const a = cell(e);
    if (!a || !touch || a === armed) return;
    e.preventDefault();
    armed = a;
    show(a);
  });
  // Up and Down keep the column in which they started, through rows without a cell there; the
  // name of a simulation counts as column -1.
  let column = null;
  el.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[e.key];
    const from = e.target.closest?.(".grid th.rn a, .grid td.c a");
    if (!step || !from) return;
    const rows = [...from.closest("tbody").rows];
    const cells = (tr) => [...tr.querySelectorAll("td.c a")];
    const colOf = (a) => (a.dataset.col === undefined ? -1 : Number(a.dataset.col));
    const tr = from.closest("tr");
    let to = null;
    if (step[1]) {
      const here = [tr.querySelector("th.rn a"), ...cells(tr)];
      to = here[here.indexOf(from) + step[1]];
      column = null;
    } else {
      const next = rows[rows.indexOf(tr) + step[0]];
      column ??= colOf(from);
      if (next) {
        const near = (best, a) => (!best || Math.abs(colOf(a) - column) < Math.abs(colOf(best) - column) ? a : best);
        to = column < 0 ? next.querySelector("th.rn a") : cells(next).reduce(near, null) || next.querySelector("th.rn a");
      }
    }
    if (!to) return;
    e.preventDefault();
    to.focus();
  });
  el.addEventListener("focusout", (e) => !el.contains(e.relatedTarget) && (column = null));
  for (const wrap of el.querySelectorAll(".gridwrap")) {
    const edge = () => {
      wrap.parentElement.classList.toggle("more-right", wrap.scrollLeft + wrap.clientWidth < wrap.scrollWidth - 1);
      wrap.parentElement.classList.toggle("more-left", wrap.scrollLeft > 1);
    };
    // A topic label that does not fit its columns takes its shorter form, is cut beyond that, and
    // is left out where not even three letters fit; its rule and its title still name the topic.
    // The focus scrolls clear of the sticky header.
    const fit = () => {
      for (const s of wrap.querySelectorAll("th.topic span")) {
        s.textContent = s.dataset.full;
        if (s.scrollWidth > s.clientWidth) s.textContent = s.dataset.short;
        if (s.scrollWidth > s.clientWidth && s.clientWidth < 24) s.textContent = "";
      }
      wrap.style.scrollPaddingTop = `${wrap.querySelector("thead")?.offsetHeight ?? 0}px`;
      edge();
    };
    wrap.addEventListener("scroll", edge, { passive: true });
    new ResizeObserver(fit).observe(wrap);
    fit();
  }
}

/**
 * Simulations whose output could not be read in full, as a job that failed can leave it.
 *
 * Either none of the output could be read, or some of its files or variables could not.
 */
function unreadPanel(runs) {
  const broken = runs.filter((r) => r.skipped);
  if (!broken.length) return "";
  const item = (r) => {
    const job = store.jobOf(r.key);
    const what = r.variables.length ? `${count(r.skipped, "file or variable", "files or variables")} left out` : "nothing could be read";
    return `<li><a href="#${esc(r.key)}">${esc(r.key)}</a>: ${what}${job ? `, from <a href="${esc(job.url)}">its job</a>` : ""}</li>`;
  };
  return `<div class="note"><p>The output of ${count(broken.length, "simulation")} could not be read in full. ${broken.length === 1 ? "Its page lists" : "Each page lists"} why.</p><ul>${broken.map(item).join("")}</ul></div>`;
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
  const what = (r) => [r.n ? count(r.n, "non-finite value") : "", r.b ? `${count(r.b, "value")} outside bounds` : ""].filter(Boolean).join(", ");
  const base = Boolean(store.base);
  const inBase = (r) => (!base ? "" : r.problem === "new" ? ", none in the baseline" : ", also in the baseline");
  const line = (r) => `<li class="${r.problem === "new" ? "new" : ""}"><a href="#${esc(r.key)}/${esc(r.id)}">${esc(r.key)} · ${esc(r.id)}</a>
    <span class="n">${what(r)}${inBase(r)}</span></li>`;
  const have = (n) => `${count(n, "variable")} ${n === 1 ? "has" : "have"} non-finite values or values outside ${n === 1 ? "its" : "their"} bounds`;
  const heading = !base ? have(rows.length) : fresh ? `${have(fresh)} that the baseline does not have` : `${have(rows.length)}, as in the baseline`;
  // The variables that the reader must look at are listed unfolded: the new ones, or, without a
  // baseline, all of them if there are at most 12. The others are folded, one line per simulation.
  const shown = base ? rows.filter((r) => r.problem === "new") : rows.length <= 12 ? rows : [];
  const rest = rows.filter((r) => !shown.includes(r));
  const bySim = new Map();
  for (const r of rest) bySim.set(r.key, [...(bySim.get(r.key) || []), r]);
  const group = ([key, rs]) =>
    `<li><a href="#${esc(key)}">${esc(key)}</a>: ${rs.map((r) => `<a href="#${esc(r.key)}/${esc(r.id)}">${esc(r.id)}</a> <span class="n">(${what(r)})</span>`).join(", ")}</li>`;
  const restLabel = base && shown.length ? `${count(rest.length, "more variable")} that the baseline has as well` : count(rest.length, "variable");
  return `<section class="panel problems ${fresh ? "new" : ""}">
    <h3>${heading}</h3>
    ${shown.length ? `<ul>${shown.map(line).join("")}</ul>` : ""}
    ${rest.length ? `<details><summary>${restLabel}, by simulation</summary><ul class="bysim">${[...bySim.entries()].map(group).join("")}</ul></details>` : ""}
  </section>`;
}
