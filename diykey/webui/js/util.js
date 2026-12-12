// SPDX-License-Identifier: AGPL-3.0-or-later
// Small helpers every part of the page uses.

export let csrf = document.querySelector('meta[name="csrf"]').content;
export const $ = (s) => document.querySelector(s);
export const $$ = (s) => [...document.querySelectorAll(s)];
export const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const isOff = (v) => /^(0|false|no|off)$/i.test(String(v ?? "").trim());
export const pathSet = (v) => !!String(v ?? "").trim() && !isOff(v);
export const boolOf = (v, dflt) => String(v ?? "").trim() === "" ? !!dflt : !isOff(v);
export const isObj = (v) => !!v && typeof v === "object" && !Array.isArray(v);
export const arr = (v) => Array.isArray(v) ? v : [];
export const finite = (v) => v != null && v !== "" && Number.isFinite(Number(v));
export const pct = (v) => finite(v) ? (Math.round(Number(v) * 10) / 10) + " %" : "—";
export const norm = (v) => String(v ?? "").trim().replace(/\/+$/, "");
export const plural = (n, one, many) => n + " " + (n === 1 ? one : (many || one + "s"));
export const firstLine = (s) => String(s ?? "").split("\n")[0].trim();

export function fmtB(b) {
  if (!finite(b)) return "—";
  b = Number(b);
  if (b <= 0) return "0 B";
  const MB = 1e6, GB = 1e9, TB = 1e12;
  if (b >= TB) return (b / TB).toFixed(2) + " TB";
  if (b >= GB) return (b / GB).toFixed(b >= 10 * GB ? 0 : 1) + " GB";
  if (b >= MB) return (b / MB >= 100 ? Math.round(b / MB) : +(b / MB).toFixed(1)) + " MB";
  return Math.max(1, Math.round(b / 1e3)) + " kB";
}
// Human-readable wait: 45 s, 2 min, 1 min 20 s.
export const fmtWait = (s) => s < 60 ? s + " s" : (s % 60 ? Math.floor(s / 60) + " min " + (s % 60) + " s" : s / 60 + " min");
export const fmtMs = (v) => !finite(v) ? "—" : Number(v) >= 60000 ? fmtWait(Math.round(Number(v) / 1000)) : Number(v) >= 1000 ? (Number(v) / 1000).toFixed(2) + " s" : Math.round(Number(v)) + " ms";
export function fmtDur(s) {
  if (!finite(s)) return "—";
  s = Math.max(0, Math.round(Number(s)));
  return s < 60 ? s + " s" : s < 3600 ? Math.floor(s / 60) + " min " + (s % 60) + " s" : Math.floor(s / 3600) + " h " + Math.floor((s % 3600) / 60) + " min";
}
export const when = (iso) => { const t = Date.parse(iso); return Number.isFinite(t) ? t : null; };
export function clock(iso, short) {
  const t = when(iso);
  if (t == null) return "—";
  return new Date(t).toLocaleTimeString([], short ? {hour: "2-digit", minute: "2-digit", hour12: false} : {hour12: false});
}
export function ago(iso) {
  const t = when(iso);
  if (t == null) return "";
  const s = Math.max(0, Math.floor((Date.now() - t) / 1000));
  if (s < 60) return s + " s ago";
  if (s < 3600) return Math.floor(s / 60) + " min ago";
  if (s < 86400) return Math.floor(s / 3600) + " h ago";
  return Math.floor(s / 86400) + " d ago";
}
export const hostOf = (u) => (String(u || "").match(/^https?:\/\/([^/]+)/i) || [0, ""])[1];

// sessionStorage can throw (privacy modes); the page works without it.
export const store = {
  get(k) { try { return sessionStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { sessionStorage.setItem(k, v); } catch (e) { /* not kept */ } },
  del(k) { try { sessionStorage.removeItem(k); } catch (e) { /* nothing kept */ } },
};

export function setCsrf(value) { csrf = value; }
