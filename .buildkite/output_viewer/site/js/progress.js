// The loading bar over the top of the page. It appears when a transfer lasts longer than 150 ms
// and adds up the bytes of the transfers since it was last hidden, so that it only moves forward
// while a view loads in several requests.

import { bytes } from "./format.js";

export class ProgressBar {
  /** A bar drawn in `el`, which holds a `.fill` and a `.text` element. */
  constructor(el) {
    this.el = el;
    this.active = new Map();
    this.seq = 0;
    this.batch = { loaded: 0, total: 0, known: true, label: "" };
    this.showTimer = null;
    this.hideTimer = null;
  }

  /**
   * Show a transfer under `label`.
   *
   * Returns the handle that the transfer reports to: `size(n)` with its size in bytes when known,
   * `advance(n)` with the bytes received, and `end()`.
   */
  track(label) {
    const id = ++this.seq;
    const t = { label, loaded: 0, total: 0 };
    this.active.set(id, t);
    this.draw();
    return {
      size: (n) => (t.total = n),
      advance: (n) => ((t.loaded = n), this.draw()),
      end: () => {
        // A finished transfer stays in the batch, so the bar does not jump back.
        const b = this.batch;
        b.loaded += t.loaded;
        b.total += t.total || t.loaded;
        b.known = b.known && t.total > 0;
        this.active.delete(id);
        this.draw();
      },
    };
  }

  draw() {
    const { el, batch } = this;
    const active = [...this.active.values()];
    if (active.length) {
      clearTimeout(this.hideTimer);
      this.hideTimer = null;
      if (el.hidden && !this.showTimer) this.showTimer = setTimeout(() => ((el.hidden = false), (this.showTimer = null), this.draw()), 150);
    } else if (!this.hideTimer) {
      clearTimeout(this.showTimer);
      this.showTimer = null;
      this.hideTimer = setTimeout(() => {
        el.hidden = true;
        this.batch = { loaded: 0, total: 0, known: true, label: "" };
        this.hideTimer = null;
        el.querySelector(".fill").style.width = "0";
      }, 250);
    }
    const loaded = batch.loaded + active.reduce((s, x) => s + x.loaded, 0);
    const total = batch.total + active.reduce((s, x) => s + x.total, 0);
    const known = batch.known && active.every((x) => x.total > 0);
    el.classList.toggle("indeterminate", !known);
    el.querySelector(".fill").style.width = known && total ? `${Math.min(100, (100 * loaded) / total)}%` : active.length ? "" : "100%";
    if (active.length) batch.label = active[0].label;
    el.querySelector(".text").textContent = active.length ? `Loading ${batch.label}: ${bytes(loaded)}${known && total ? ` of ${bytes(total)}` : ""}` : "Loaded";
  }
}
