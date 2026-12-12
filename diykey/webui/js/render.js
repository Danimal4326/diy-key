// SPDX-License-Identifier: AGPL-3.0-or-later
// Shared pieces of HTML.
import {S, UNDO_MS} from "./state.js";
import {$, esc} from "./util.js";

// ---------- rendering helpers ----------
// A panel that fails to draw says so instead of breaking the rest of the page.
export function safe(fn, where) {
  try { fn(); } catch (e) {
    const el = where ? $(where) : null;
    if (el) el.innerHTML = '<p class="gap">This part of the page couldn\'t be drawn: ' + esc(e.message) + '</p>';
  }
}
export function focusKey(el) {
  if (!el || el === document.body || !el.closest) return null;
  if (el.dataset.fk) return '[data-fk="' + CSS.escape(el.dataset.fk) + '"]';
  if (el.id) return "#" + CSS.escape(el.id);
  for (const a of ["data-open", "data-logrow", "data-svcset", "data-restart"]) {
    if (el.hasAttribute(a)) return "[" + a + '="' + CSS.escape(el.getAttribute(a)) + '"]';
  }
  return null;
}
export function keepFocus(fn) {
  const key = focusKey(document.activeElement);
  fn();
  if (key && (!document.activeElement || document.activeElement === document.body)) {
    const el = document.querySelector(key);
    if (el) el.focus({preventScroll: true});
  }
}
// A redraw between press and release would take the click's target away.
export const pressed = () => S.pointer > 0 && Date.now() - S.pointer < 2000;
export const fieldFocus = (sel) => { const a = document.activeElement; return !!(a && a.closest && a.closest(sel) && (a.matches("input:not([type=checkbox])") || a === S.sel)); };
export function pillHTML(cls, text, title) { return '<span class="pill ' + cls + '"' + (title ? ' title="' + esc(title) + '"' : "") + '>' + esc(text) + '</span>'; }
export const onoff = (v) => '<span class="onoff' + (v ? " on" : "") + '">' + (v ? "on" : "off") + '</span>';

export let toastTimer;
export function toast(msg, label, fn) {
  const t = $("#toast");
  t.innerHTML = '<div class="toast"><span>' + esc(msg) + '</span>' + (fn ? '<button type="button">' + esc(label) + '</button>' : "") + '</div>';
  const b = t.querySelector("button");
  if (b) b.addEventListener("click", () => { t.innerHTML = ""; fn(); });
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.innerHTML = ""; }, UNDO_MS);
}
