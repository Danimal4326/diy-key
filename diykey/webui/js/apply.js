// SPDX-License-Identifier: AGPL-3.0-or-later
// The apply bar: countdown, restart and its result.
import {active, marks, problemsOf} from "./board.js";
import {labelOf, rowKeys, rows, sentence} from "./board-data.js";
import {auto, changes, writable} from "./changes.js";
import {cloud} from "./cloud.js";
import {WARMUP} from "./data.js";
import {api, forgetToken, freshCsrf} from "./http.js";
import {flush, load, render, takeStatus} from "./main.js";
import {takeFinished} from "./model-files.js";
import {keepFocus, pressed, toast} from "./render.js";
import {S, TOKEN_BAD, WAIT} from "./state.js";
import {core, coreState, jobs, mods, restartRuns, saved, spec, takesEffect, target} from "./status.js";
import {openUnlock} from "./unlock.js";
import {$, arr, esc, isObj, pathSet, pct, plural} from "./util.js";

// ---------- applying changes ----------
export let previewTimer = null, previewSeq = 0;
export function schedulePreview() {
  clearTimeout(previewTimer);
  S.preview = null;
  S.previewBusy = Object.keys(S.edits).length > 0;
  if (S.previewBusy) previewTimer = setTimeout(runPreview, 250);
}
export async function runPreview() {
  clearTimeout(previewTimer);
  const seq = ++previewSeq;
  let out = null;
  try { out = await api("/api/env/preview", {method: "POST", body: {values: {...S.edits}}}); } catch (e) { out = e.status === 400 ? {errors: [e.message]} : null; }
  if (seq !== previewSeq) return;
  S.preview = isObj(out) ? out : null;
  S.previewBusy = false;
  marks(); bar();
}
export function envErrors() {
  return arr(S.preview && S.preview.errors).map((e) => {
    const m = String(e).match(/\b(DIYKEY_[A-Z0-9_]+)/), s = m && spec(m[1]);
    return [m ? m[1] : "", sentence(s ? String(e).replace(m[1], labelOf(s)) : e)];
  });
}
export const typing = () => !!S.sel || S.drag || !!(document.activeElement && document.activeElement.matches('input:not([type=checkbox]):not([type=file])'));
export const myDownload = () => jobs().some((j) => S.mine[j.id] && active(j) && !j.hint);
export function waiting() {
  if (S.hold) return "On hold until you press Apply now.";
  if ($("#unlock").open) return "Waiting for the access token.";
  if (S.menu || typing()) return "Waiting for you to finish.";
  if (S.up) return "Waiting for the upload to finish.";
  if (myDownload()) return "Waiting for the download to finish.";
  if (S.statusError) return "Waiting for the key to answer.";
  return "";
}
export function lines() {
  const l = S.preview && Array.isArray(S.preview.lines) ? S.preview.lines : Object.entries(S.edits).map(([key, value]) => ({key, value: value === "" ? null : value}));
  return l.map((x) => x.value == null ? "# remove the line " + x.key + "=…" : x.key + "=" + x.value);
}
export async function copyLines() {
  if (S.previewBusy) await runPreview();
  const l = lines(), text = l.join("\n") + "\n";
  let ok = false;
  // The clipboard API needs https or localhost, and the console is usually neither.
  try { await navigator.clipboard.writeText(text); ok = true; } catch (e) {
    const t = document.createElement("textarea");
    t.value = text; t.className = "vh"; document.body.append(t); t.select();
    try { ok = document.execCommand("copy"); } catch (e2) { ok = false; }
    t.remove();
  }
  S.showLines = !ok;
  S.barSig = ""; bar();
  toast(ok ? "Copied " + plural(l.length, "line") + " for diykey.env." : "Copy the lines from the bar.");
}
export function bar() {
  if (pressed()) { S.stale = true; return; }
  const el = $("#bar"), b = S.busy, ch = changes(), errs = envErrors(), n = ch.length;
  const set = (sig, html, say) => {
    if (S.barSig === sig) return;
    S.barSig = sig;
    const had = el.contains(document.activeElement);
    keepFocus(() => { el.innerHTML = html && '<div class="ab">' + html + '</div>'; });
    if (had && html && !el.contains(document.activeElement)) { const b1 = el.querySelector(".chip, .act button"); if (b1) b1.focus({preventScroll: true}); }
    if (say !== $("#say").textContent) $("#say").textContent = say;
    document.documentElement.style.setProperty("--ab-h", (html ? el.firstChild.offsetHeight : 0) + "px");
  };
  const box = (pct, txt, act) => '<div class="time"><b id="b-time" style="width:' + pct + '%"></b></div><div class="wrap"><div class="btxt">' + txt + '</div>' + (act ? '<div class="act">' + act + '</div>' : "") + '</div>';
  const btn = (act, label, cls, off) => '<button type="button" data-fk="b-' + act + '" data-act="' + act + '"' + (cls ? ' class="' + cls + '"' : "") + (off ? " disabled" : "") + '>' + label + '</button>';
  if (b) {
    const prog = b.fresh ? b.done + " of " + plural(b.total, "model") + " loaded." : "It's back in a few seconds.", pct = b.fresh ? 10 + 90 * b.done / Math.max(1, b.total) : 6;
    set("busy" + prog + n, box(pct, '<strong>Restarting the key.</strong> ' + prog + (n ? ' ' + plural(n, "more change waits", "more changes wait") + ' for it.' : ""), ""), "Restarting the key.");
    return;
  }
  const res = S.result ? '<p class="bres">' + esc(S.result.text) + '</p>' : "";
  if (!n) {
    if (S.result) set("res" + S.result.text, box(0, res, (S.result.row ? '<a data-fk="b-show" href="#features/' + S.result.row + '">Show it</a>' : "") + btn("ok", "Dismiss", "")), S.result.text);
    else set("", "", "");
    return;
  }
  const chips = '<div class="chips">' + ch.map((c) => '<button type="button" class="chip" data-fk="r-' + c.keys[0] + '" data-rev="' + c.keys.join(",") + '" aria-label="Undo ' + esc(c.text) + '"><span>' + esc(c.text) + '</span><b>Undo</b></button>').join("") + '</div>';
  const copy = '<button type="button" class="cp" data-fk="b-copy" data-act="copy">Copy lines</button>', pre = S.showLines ? '<pre class="lines" tabindex="0">' + esc(lines().join("\n")) + '</pre>' : "";
  const head = '<strong>' + plural(n, "change") + '.</strong> ', undo = n > 1 ? btn("undo", "Undo all", "") : "";
  const sig = JSON.stringify([ch, S.hold, S.refused, errs, S.saving, !!S.up, res, pre, auto(), writable()]);
  if (S.refused || errs.length) {
    const why = errs.length ? errs.map((e) => e[1]).join(" ") : "Not applied: " + S.refused;
    set(sig, box(0, res + head + '<span class="why">' + esc(why) + '</span> ' + copy + chips + pre, undo + (errs.length ? "" : btn("now", "Try again", "go", S.saving))), why);
    return;
  }
  if (!auto()) {
    const run = restartRuns(), how = writable() ? "Saved settings take effect " + takesEffect() + (run ? ": " + run : "") + "." :
      "diykey.env can't be written from here. Copy the lines into " + (target().env_file || "diykey.env") + (run ? ", then run " + run : ", then restart the key") + ".";
    set(sig, box(0, res + head + esc(how) + ' ' + copy + chips + pre, undo + (writable() ? btn("now", "Save", "go", S.saving) : "")), plural(n, "change") + " not saved.");
    return;
  }
  const w = waiting() || "The key restarts in " + Math.ceil(S.left) + " s.";
  set(sig, box(S.left / WAIT * 100, res + head + '<span id="b-wait">' + w + '</span> ' + chips + pre, undo + (S.hold ? "" : btn("hold", "Hold", "")) + btn("now", "Apply now", "go", S.saving || !!S.up)), plural(n, "change") + ". The key restarts by itself.");
  if ($("#b-wait").textContent !== w) $("#b-wait").textContent = w;
  $("#b-time").style.width = S.left / WAIT * 100 + "%";
}
export async function applyNow() {
  if (S.busy || S.saving || !Object.keys(S.edits).length) return;
  if (!S.token) { openUnlock("Unlock and apply", applyNow, "", () => { S.hold = true; bar(); }); return; }
  S.saving = true; S.refused = ""; S.menu = null;
  if (S.previewBusy) await runPreview();
  if (envErrors().length || !Object.keys(S.edits).length) { S.saving = false; render(); return; }
  const values = {...S.edits}, what = changes(), old = Object.fromEntries(Object.keys(values).map((k) => [k, saved(k)]));
  render();
  let out;
  try { out = await api("/api/env", {method: "POST", body: {values, restart: auto()}}); }
  catch (e) {
    S.saving = false;
    if (e.status === 401) { openUnlock("Unlock and apply", applyNow, TOKEN_BAD, () => { S.hold = true; bar(); }); bar(); return; }
    S.refused = sentence(e.status ? e.message : "the key didn't answer");
    render();
    return;
  }
  S.saving = false; S.hold = false; S.showLines = false; S.left = WAIT;
  for (const k of Object.keys(values)) {
    if (S.edits[k] === values[k]) delete S.edits[k];
    else if (!(k in S.edits) && !(spec(k) || {}).secret) S.edits[k] = old[k]; // undone while it was being saved
  }
  S.applying = values;
  const text = what.length === 1 ? what[0].text : plural(what.length, "change"), r = out && out.restart;
  schedulePreview();
  if (r && r.scheduled) { watchRestart(what, text); return; }
  await load();
  S.applying = {};
  if (r && r.ok === false) S.result = {text: "Saved, but the key didn't restart: " + sentence(r.message || r.error || "no reason given")};
  else toast(auto() ? "Saved: " + text + "." : "Saved: " + text + ". It takes effect " + takesEffect() + (restartRuns() ? " (" + restartRuns() + ")" : "") + ".");
  render();
}
export function expectedLoads() {
  const names = new Set();
  for (const m of mods()) if (m.on && !m.follows) for (const n of Array.isArray(m.warmup) ? m.warmup : WARMUP[m.id] || []) if (n !== "RAM++" || pathSet(saved("DIYKEY_RAM_PLUS_MODEL"))) names.add(n);
  return [...names];
}
export function watchRestart(what, text) {
  S.busy = {what, text, t0: Date.now(), core: (core() || {}).started_at, gone: 0, fresh: false, done: 0, total: 0, sig: "", quiet: Date.now(), before: new Set(rows().flatMap(problemsOf).map((p) => p.text))};
  S.result = null; S.menu = null;
  render();
  setTimeout(watchStep, 800);
}
export async function getStatus(timeout) {
  const n = S.cl.n, sent = S.token, s = await api("/api/status", {timeout, auth: true});
  // Without a valid token the key leaves out names and typed text; a stored token it refuses is stale.
  if (isObj(s) && s.redacted && sent && sent === S.token) forgetToken();
  if (n !== S.cl.n && isObj(s) && cloud()) s.cloud = cloud();
  takeStatus(s);
}
export async function watchStep() {
  const b = S.busy, now = Date.now();
  try { await getStatus(8000); }
  catch (e) {
    b.gone = now;
    if (now - b.t0 > 180000) { endRestart("The key hasn't come back after 3 minutes. Look at its log on the host."); return; }
    setTimeout(watchStep, 800); return;
  }
  // The old core's last snapshot stays readable until the new core writes its own.
  const c = core(), up = coreState() === "running" && c;
  b.fresh = !!up && (c.started_at ? c.started_at !== b.core : b.gone > 0);
  if (b.fresh) {
    const w = isObj(c.warmup) ? c.warmup : {}, names = expectedLoads(), state = (n) => (w[n] || {}).state, sig = JSON.stringify(Object.keys(w).map((n) => [n, state(n)]));
    b.total = names.length; b.done = names.filter((n) => state(n) && state(n) !== "loading").length;
    if (sig !== b.sig) { b.sig = sig; b.quiet = now; }
    // A feature that can't start at all never reports a load, so silence ends the wait too.
    if (b.done >= b.total || (now - b.quiet > 30000 && !Object.keys(w).some((n) => state(n) === "loading")) || now - b.t0 > 900000) { endRestart(""); return; }
  } else if (now - Math.max(b.t0, b.gone) > 90000) { endRestart("The key restarted, but its core isn't reporting. Read its log under System."); return; }
  render();
  setTimeout(watchStep, 1000);
}
export async function endRestart(trouble) {
  const b = S.busy;
  try { await freshCsrf(); } catch (e) { /* the next write asks again */ }
  S.busy = null; S.applying = {}; S.left = WAIT; S.seenFeed = null;
  const keys = new Set(b.what.flatMap((c) => c.keys)), bad = [];
  if (!trouble) for (const r of rows()) for (const p of problemsOf(r)) if (rowKeys(r).some((k) => keys.has(k)) || !b.before.has(p.text)) bad.push([r, p.text]);
  if (trouble) S.result = {text: trouble};
  else if (bad.length) S.result = {text: (b.text ? "The key restarted. " : "") + bad.map((x) => x[1]).join(" "), row: bad[0][0].id};
  else toast(b.text ? "Applied: " + b.text + "." : "The key restarted.");
  schedulePreview();
  render();
  takeFinished();
}
export let lastTick = Date.now();
export function tick() {
  const now = Date.now(), gap = Math.min(2, (now - lastTick) / 1000);
  lastTick = now;
  flush();
  if (S.busy || S.saving || !Object.keys(S.edits).length) return;
  if (auto() && !S.refused && !envErrors().length && !waiting()) S.left = Math.max(0, S.left - gap);
  if (S.left <= 0 && !pressed()) applyNow(); else bar();
}
