// Small helpers for building the page from HTML strings.

/** The element with id `id`. */
export const $ = (id) => document.getElementById(id);

const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

/** Text escaped for HTML, in an element or in a quoted attribute. */
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ESC[c]);

/** A name as HTML that may break after each underscore, as in baroclinic_wave_equil. */
export const breakable = (name) => esc(name).replace(/_/g, "_<wbr>");

/** A paragraph of muted text. */
export const note = (text) => `<p class="note">${esc(text)}</p>`;

/** Release the figures of Plotly inside `el`, with their listeners, before `el` is filled again. */
export function purgePlots(el) {
  if (!el || !window.Plotly) return;
  for (const plot of el.querySelectorAll(".js-plotly-plot")) Plotly.purge(plot);
}

/**
 * Name each button of the toolbar of plot `el` by a title and an accessible name.
 *
 * The browser shows the title as the tooltip of the button.
 */
export function nameToolbar(el) {
  for (const b of el.querySelectorAll(".modebar-btn[data-title]")) {
    if (b.title === b.dataset.title) continue;
    b.title = b.dataset.title;
    b.setAttribute("aria-label", b.dataset.title);
  }
}

/** The configuration of every Plotly figure on the page. */
export const PLOT = { displaylogo: false, showSendToCloud: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] };

/**
 * A row of toggle buttons, one pressed, whose group has the accessible name `label`.
 *
 * `items` holds [value, text, status, title], with status a dot class or null and title optional;
 * each button has its value in the attribute data-<name>.
 */
export function segmented(name, items, current, label = name) {
  return `<div class="seg" role="group" aria-label="${esc(label)}">${items
    .map(
      ([value, text, st, title]) =>
        `<button type="button" data-${name}="${esc(value)}" aria-pressed="${value === current}"${title ? ` title="${esc(title)}"` : ""}>${st ? `<span class="dot ${esc(st)}"></span>` : ""}${esc(text)}</button>`,
    )
    .join("")}</div>`;
}

/** Scroll the list `list` so that its element `el` is in view, without scrolling the page. */
export function scrollWithin(list, el) {
  if (!list || !el) return;
  const l = list.getBoundingClientRect();
  const r = el.getBoundingClientRect();
  if (r.top < l.top) list.scrollTop -= l.top - r.top + 32;
  else if (r.bottom > l.bottom) list.scrollTop += r.bottom - l.bottom;
}

/** Mark as pressed the button under `root` whose attribute data-<name> is `value`. */
export function press(root, name, value) {
  root.querySelectorAll(`[data-${name}]`).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset[name] === value)));
}

/**
 * Whether the browser has the Popover API, which the menus need to show the item under the
 * pointer: Chrome 114, Safari 17 and Firefox 125 and later.
 */
export const POPOVER = typeof HTMLElement !== "undefined" && Object.hasOwn(HTMLElement.prototype, "popover");

/**
 * A button that opens a list of choices, as HTML, or a native select where the browser has no
 * Popover API.
 *
 * `items` holds { value, text, group, swatch }: an optional heading of the group that the item
 * starts or continues, and an optional CSS background for a strip beside the text. See
 * bindChooser for its behavior.
 */
export function chooser(id, label, items, current, popover = POPOVER) {
  const strip = (it) => (it.swatch ? `<span class="ramp" style="background: ${esc(it.swatch)}"></span>` : "");
  const now = items.find((it) => it.value === current) || items[0];
  const groups = [];
  for (const it of items) {
    if (!groups.length || (it.group && it.group !== groups.at(-1).name)) groups.push({ name: it.group || "", items: [] });
    groups.at(-1).items.push(it);
  }
  if (!popover) {
    const option = (it) => `<option value="${esc(it.value)}"${it.value === now.value ? " selected" : ""}>${esc(it.text)}</option>`;
    const list = groups.map((g) => (g.name ? `<optgroup label="${esc(g.name)}">${g.items.map(option).join("")}</optgroup>` : g.items.map(option).join(""))).join("");
    return `<select id="${id}" aria-label="${esc(label)}">${list}</select>`;
  }
  let n = 0;
  const option = (it) =>
    `<div role="option" id="${id}-o${n++}" data-value="${esc(it.value)}" aria-selected="${it.value === now.value}">${strip(it)}<span>${esc(it.text)}</span></div>`;
  const list = groups
    .map((g, i) => (g.name ? `<div role="group" aria-labelledby="${id}-g${i}"><div class="choosegroup" id="${id}-g${i}">${esc(g.name)}</div>${g.items.map(option).join("")}</div>` : g.items.map(option).join("")))
    .join("");
  // The button is as wide as its longest item, so that a choice never moves what follows it.
  const wide = `min-width: min(100%, calc(${Math.max(...items.map((it) => it.text.length))}ch + ${items.some((it) => it.swatch) ? 92 : 36}px))`;
  return `<span class="chooser"><button type="button" class="small choosebtn" id="${id}" style="${wide}" aria-haspopup="listbox" aria-expanded="false" aria-label="${esc(label)}: ${esc(now.text)}">${strip(now)}<span class="choosetext">${esc(now.text)}</span><span class="caret" aria-hidden="true"></span></button><div class="chooselist" id="${id}-list" role="listbox" tabindex="-1" aria-label="${esc(label)}" popover>${list}</div></span>`;
}

/**
 * The behavior of the chooser `id` (see chooser).
 *
 * The list is a popover, which the browser draws above the page and closes on Escape and on a
 * press outside it. The item under the pointer, or the item that the arrow keys reach, is passed
 * to `preview` after a short pause, so that the figures show it while the list is open.
 * `preview(null)` returns to the choice in force when the pointer leaves the list, and when the
 * list closes without a choice, by Escape, Tab or a press outside. A click, Enter or Space passes
 * the item to `choose`. A touch chooses at once, with no preview.
 */
export function bindChooser(id, { preview, choose }) {
  const btn = $(id);
  if (btn?.tagName === "SELECT") return btn.addEventListener("change", () => choose(btn.value));
  const list = $(`${id}-list`);
  if (!btn || !list) return;
  const options = [...list.querySelectorAll('[role="option"]')];
  const isOpen = () => list.matches(":popover-open");
  let active = null;
  let timer = 0;
  let shown = null;
  let pressedOpen = false;
  const show = (value, wait) => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (!isOpen() || value === shown) return;
      shown = value;
      preview(value);
    }, wait);
  };
  // The list scrolls to the active item that the keyboard reaches, and not to one under the
  // pointer, which is in view already.
  const activate = (o, scroll = true) => {
    active?.classList.remove("active");
    active = o;
    o.classList.add("active");
    list.setAttribute("aria-activedescendant", o.id);
    if (scroll) scrollWithin(list, o);
  };
  // The list is placed against the window, below the button or above it where there is more room.
  // A list taken off the page while open, as a new view replaces the old one, closes without a
  // toggle event, so it stops following the window here.
  const place = () => {
    if (!list.isConnected) {
      removeEventListener("scroll", place);
      removeEventListener("resize", place);
      return;
    }
    // The window without its scrollbars, which a list placed against the window cannot cover.
    const { clientWidth: width, clientHeight: height } = document.documentElement;
    const r = btn.getBoundingClientRect();
    const below = height - r.bottom - 12;
    const above = r.top - 12;
    const down = below >= Math.min(list.scrollHeight, 340) || below >= above;
    list.style.left = `${Math.max(8, Math.min(r.left, width - list.offsetWidth - 8))}px`;
    list.style.maxHeight = `${Math.min(340, down ? below : above)}px`;
    list.style.top = down ? `${r.bottom + 4}px` : "auto";
    list.style.bottom = down ? "auto" : `${height - r.top + 4}px`;
  };
  const open = () => {
    list.showPopover();
    place();
    addEventListener("scroll", place, { passive: true });
    addEventListener("resize", place);
    btn.setAttribute("aria-expanded", "true");
    activate(options.find((o) => o.getAttribute("aria-selected") === "true") || options[0]);
    list.focus({ preventScroll: true });
  };
  // However the list closes, by a choice, by the browser or as the view that holds it is
  // replaced, the figures return to the choice in force unless a choice was made.
  list.addEventListener("beforetoggle", (e) => {
    if (e.newState !== "closed") return;
    clearTimeout(timer);
    btn.setAttribute("aria-expanded", "false");
    removeEventListener("scroll", place);
    removeEventListener("resize", place);
    if (shown !== null && list.isConnected) preview(null);
    shown = null;
  });
  const close = (refocus) => {
    if (isOpen()) list.hidePopover();
    if (refocus) btn.focus();
  };
  const pick = (o) => {
    shown = null;
    close(true);
    for (const x of options) x.setAttribute("aria-selected", String(x === o));
    btn.querySelector(".choosetext").textContent = o.textContent;
    const strip = o.querySelector(".ramp");
    if (strip) btn.querySelector(".ramp")?.setAttribute("style", strip.getAttribute("style"));
    btn.setAttribute("aria-label", `${list.getAttribute("aria-label")}: ${o.textContent}`);
    choose(o.dataset.value);
  };
  // A press on the button of an open list keeps the focus in the list, as Safari would move it
  // away and so close the list. The browser may close the list as the press ends, before the
  // click, which then does not open it again.
  btn.addEventListener("pointerdown", (e) => {
    pressedOpen = isOpen();
    if (pressedOpen) e.preventDefault();
  });
  btn.addEventListener("click", (e) => {
    if (isOpen()) close(false);
    else if (!(pressedOpen && e.detail > 0)) open();
    pressedOpen = false;
  });
  btn.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    if (!isOpen()) open();
  });
  list.addEventListener("pointerover", (e) => {
    const o = e.target.closest?.('[role="option"]');
    if (!o || e.pointerType === "touch") return;
    activate(o, false);
    show(o.dataset.value, 150);
  });
  list.addEventListener("pointerleave", (e) => e.pointerType !== "touch" && show(null, 150));
  list.addEventListener("click", (e) => {
    const o = e.target.closest('[role="option"]');
    if (o) pick(o);
  });
  list.addEventListener("keydown", (e) => {
    const i = options.indexOf(active);
    const step = { ArrowDown: 1, ArrowUp: -1, PageDown: 8, PageUp: -8 }[e.key];
    if (step || e.key === "Home" || e.key === "End") {
      e.preventDefault();
      const j = e.key === "Home" ? 0 : e.key === "End" ? options.length - 1 : Math.max(0, Math.min(options.length - 1, i + step));
      activate(options[j]);
      show(options[j].dataset.value, 250);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (active) pick(active);
    } else if (e.key === "Escape") {
      // The list closes here rather than by the browser, so that the focus returns to its button
      // and the Display panel that holds it stays open.
      e.preventDefault();
      e.stopPropagation();
      close(true);
    } else if (e.key === "Tab") {
      // Tab moves on from the button, which a click does not focus in Safari and Firefox.
      btn.focus({ preventScroll: true });
      close(false);
    }
  });
  list.addEventListener("focusout", (e) => !list.contains(e.relatedTarget) && e.relatedTarget !== btn && close(false));
}
