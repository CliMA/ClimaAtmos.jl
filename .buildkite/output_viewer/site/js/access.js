// Access to the data of the page on Buildkite's artifact host. Buildkite serves the page through
// an address with a token, `?jwt=...`, that lets the page read the files of its job for ten
// minutes (see docs/ci.md). The header shows the time left, and its button opens the page again
// through its buildkite.com address, which gives a new token; the view is kept across the reload.

import { $ } from "./dom.js";

const SAVED = "output-viewer.view";

/** The time in milliseconds at which the token in the query `search` of the page expires, or null. */
export function expiryOf(search) {
  const token = new URLSearchParams(search).get("jwt");
  const payload = token?.split(".")[1];
  if (!payload) return null;
  try {
    const json = atob(payload.replace(/-/g, "+").replace(/_/g, "/"));
    const exp = JSON.parse(json).exp;
    return Number.isFinite(exp) ? exp * 1000 : null;
  } catch {
    return null;
  }
}

/** The time left as text, and whether it is low (two minutes or less) or over. */
export function accessText(msLeft) {
  if (msLeft <= 0) return { text: "Access to the data ran out", level: "expired" };
  const minutes = Math.max(1, Math.round(msLeft / 60000));
  return { text: `Access for about ${minutes} min`, level: msLeft <= 120000 ? "low" : "" };
}

/**
 * Keep `view` for the reload of the page at the address with hash `hash`, in the session storage
 * of this tab.
 */
export function saveView(hash, view) {
  try {
    sessionStorage.setItem(SAVED, JSON.stringify({ hash, view }));
  } catch {
    // Without session storage the page reloads at the variable that its address names.
  }
}

/** The view kept for the address with hash `hash`, or null; it is kept for one reload only. */
export function takeView(hash) {
  try {
    const saved = JSON.parse(sessionStorage.getItem(SAVED) || "null");
    sessionStorage.removeItem(SAVED);
    return saved && saved.hash === hash ? saved.view : null;
  } catch {
    return null;
  }
}

/**
 * Show the time left and the button that refreshes access, for a page that Buildkite serves at
 * `selfUrl`. `snapshot()` gives the view to keep across the reload.
 */
export function startAccess(selfUrl, snapshot) {
  if (!selfUrl) return;
  const left = $("access-left");
  const button = $("refresh");
  button.hidden = false;
  const expiry = expiryOf(location.search);
  let expired = false;
  const draw = () => {
    const { text, level } = expired ? accessText(0) : expiry === null ? { text: "", level: "" } : accessText(expiry - Date.now());
    left.hidden = !text;
    left.textContent = text;
    for (const el of [left, button]) {
      el.classList.toggle("low", level === "low");
      el.classList.toggle("expired", level === "expired");
    }
  };
  draw();
  if (expiry !== null) setInterval(draw, 15000);
  // A refused request means that access ran out, whatever the clock of this computer says.
  addEventListener("access-expired", () => ((expired = true), draw()));
  button.addEventListener("click", () => {
    saveView(location.hash, snapshot());
    location.href = selfUrl + location.hash;
  });
}
