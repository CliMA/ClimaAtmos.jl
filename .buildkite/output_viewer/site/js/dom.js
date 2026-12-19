// Small helpers for building the page from HTML strings.

/** The element with id `id`. */
export const $ = (id) => document.getElementById(id);

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

/** Text escaped for HTML, in an element or in a quoted attribute. */
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ESC[c]);

/** A paragraph of muted text. */
export const note = (text) => `<p class="note">${esc(text)}</p>`;

/** The configuration of every Plotly figure on the page. */
export const PLOT = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] };

/**
 * A row of toggle buttons, one pressed. `items` holds [value, label, status] with status a dot
 * class or null; each button has its value in the attribute data-<name>.
 */
export function segmented(name, items, current) {
  return `<div class="seg" role="group" aria-label="${esc(name)}">${items
    .map(([value, label, st]) => `<button type="button" data-${name}="${esc(value)}" aria-pressed="${value === current}">${st ? `<span class="dot ${esc(st)}"></span>` : ""}${esc(label)}</button>`)
    .join("")}</div>`;
}

/** Mark the button of `group` (data-<name>) whose value is `value` as pressed. */
export function press(root, name, value) {
  root.querySelectorAll(`[data-${name}]`).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset[name] === value)));
}
