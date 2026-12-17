// SPDX-License-Identifier: AGPL-3.0-or-later
// Loading the status, drawing the page, and every event handler. The page's entry point.
import {loadFeed, markFeedSeen, renderActivity} from "./activity.js";
import {applyNow, bar, copyLines, getStatus, schedulePreview, tick} from "./apply.js";
import {closeMenu, marks, problemsOf, renderFeatures, showMenu} from "./board.js";
import {BLANK_OK, rowById, uploadKinds} from "./board-data.js";
import {camIds, nameCam, toggleCam} from "./cameras.js";
import {auto, changed, setOn} from "./changes.js";
import {cloud, cloudConnect, cloudDo, cloudForget, cloudPost, cloudStart, loadCloudModels, noLocal, openCloud, setCloudModel, svcCams, svcNow, svcRow, useService} from "./cloud.js";
import {EP} from "./data.js";
import {moveAll, rowDev, setDev} from "./devices.js";
import {renderHeader} from "./header.js";
import {forgetToken} from "./http.js";
import {setEdit} from "./lookup.js";
import {cancelJob, download, keepDismissed, loadExporters, pollJobs, probe, removeModel, upload} from "./model-files.js";
import {renderOverview} from "./overview.js";
import {fieldFocus, pressed, safe, toast} from "./render.js";
import {gotoRow, openFeature, route} from "./routing.js";
import {S, WAIT} from "./state.js";
import {buildSpecs, curVal, sameAsSaved, shown, spec} from "./status.js";
import {orchButtons, orchDirty, orchSaved, renderSystem, restartService, saveOrch, toggleLogs, toggleSet, undoOrch} from "./system.js";
import {afterUnlock, cancelUnlock, needToken, setAfterUnlock, setCancelUnlock, submitUnlock} from "./unlock.js";
import {$, $$, isObj, plural} from "./util.js";

// ---------- load and render ----------
export function render() {
  if (pressed()) { S.stale = true; return; }
  safe(renderHeader);
  if (!S.status) { safe(renderOverview); return; }
  if (S.page === "overview") safe(renderOverview, "#health");
  if (S.page === "activity") safe(renderActivity, "#feed");
  if (S.page === "features") { if (fieldFocus("#rows")) { S.stale = true; marks(); } else safe(renderFeatures, "#rows"); }
  if (S.page === "system") renderSystem();
  safe(bar);
}
export function flush() { if (S.stale && !pressed()) { S.stale = false; render(); } }
export function takeStatus(s) {
  S.status = isObj(s) ? s : {};
  S.statusError = "";
  if (S.page === "activity") loadFeed();
  if (Array.isArray(S.status.jobs)) S.jobs = null;
  buildSpecs();
  // An edit that now matches the file (saved from somewhere else) is done.
  for (const k of Object.keys(S.edits)) if (S.edits[k] !== null && spec(k) && !(spec(k).secret) && sameAsSaved(k, S.edits[k])) delete S.edits[k];
}
export let loading = null;
export function load() {
  if (!loading) loading = (async () => {
    try { await getStatus(15000); } catch (e) { S.statusError = e.message || "no answer"; }
    loading = null;
    render();
    markFeedSeen();
    gotoRow();
  })();
  return loading;
}

// ---------- events ----------
document.addEventListener("pointerdown", () => { S.pointer = Date.now(); }, true);
for (const ev of ["pointerup", "pointercancel"]) document.addEventListener(ev, () => { S.pointer = 0; }, true);
document.addEventListener("click", (e) => {
  const t = e.target, b = t.closest("button, a"), d = b ? b.dataset : {};
  if (S.menu && !t.closest(".menu") && d.menu === undefined) { S.menu = null; S.own = ""; S.stale = true; }
  // A checkbox reports its change after this click, and only while it is still in the page.
  setTimeout(flush, 0);
  if (!b) return;
  if (d.open) openFeature(d.open);
  else if (d.restart) restartService(d.restart);
  else if (d.logs) { location.hash = "#services"; if (S.openLogs !== d.logs) toggleLogs(d.logs); }
  else if (d.logrow) toggleLogs(d.logrow);
  else if (d.svcset) toggleSet(d.svcset);
  else if (d.why) { render(); toast(d.why); }
  else if (d.dev) { const [r, id] = d.dev.split("|"), row = rowById(r); if (!rowDev(row, id).on) { setDev(row, id); changed(); } }
  else if (d.all) moveAll(d.all);
  else if (d.menu) { S.menu = S.menu === d.menu ? null : d.menu; S.own = ""; render(); if (S.menu) { showMenu(); loadExporters(); if (S.menu === "vlm" && svcNow()) loadCloudModels(svcNow()); } }
  else if (d.set) { if (S.open.has(d.set)) S.open.delete(d.set); else S.open.add(d.set); render(); }
  else if (d.fix) { const [r, i] = d.fix.split("|"), p = problemsOf(rowById(r))[i]; if (p) { for (const [k, v] of Object.entries(p.fix.values)) setEdit(k, v); changed(); } }
  else if (d.pick !== undefined) { const i = d.pick.indexOf("|"), m = S.menu; setEdit(d.pick.slice(0, i), d.pick.slice(i + 1)); S.menu = null; S.own = ""; changed(); const f = $('[data-menu="' + m + '"]'); if (f && !$("#unlock").open) f.focus({preventScroll: true}); }
  else if (d.get) { const [k, id] = d.get.split("|"); download(k, id); }
  else if (d.del) removeModel(d.del);
  else if (d.up) { $("#file").dataset.row = d.up; $("#file").value = ""; $("#file").click(); }
  else if (d.upas) { const [r, kind] = d.upas.split("|"); upload(rowById(r), S.rowMsg[r].file, kind); }
  else if (d.upx !== undefined) { if (S.up) S.up.xhr.abort(); }
  else if (d.msgx) { delete S.rowMsg[d.msgx]; render(); }
  else if (d.jcancel) cancelJob(d.jcancel);
  else if (d.jdis) { S.dismissed.add(d.jdis); keepDismissed(); render(); }
  else if (d.ownopen) { S.own = d.ownopen; render(); const f = $("[data-own], [data-cown]"); if (f) { f.focus(); f.select(); } }
  else if (d.svc !== undefined) {
    useService(d.svc);
    if (!d.svc && noLocal()) { S.open.add("vlm"); render(); toast("There is no local model yet. Set one under Settings."); }
  }
  else if (d.cgo) cloudConnect(d.cgo);
  else if (d.cstart !== undefined) cloudStart();
  else if (d.cedit !== undefined) { S.cl.edit = d.cedit; S.cl.another = false; S.cl.alt = d.cedit === "chatgpt"; S.cl.url = ""; S.cl.msg = null; render(); const f = $("#row-vlm [data-cf]"); if (f) f.focus(); }
  else if (d.canother !== undefined) { S.cl.edit = "chatgpt"; S.cl.another = true; S.cl.alt = false; S.cl.url = ""; render(); }
  else if (d.calt) { S.cl.alt = d.calt === "1"; S.cl.msg = null; render(); const f = $("#row-vlm [data-cf]"); if (f) f.focus(); }
  else if (d.cforget) { const [n, what] = d.cforget.split("|"); cloudForget(n, what); }
  else if (d.cfix) { const n = svcNow(); S.cl.edit = d.cfix === "auth" ? n : ""; openCloud(n, d.cfix === "limit" ? "[data-cday]" : ""); if (n === "chatgpt" && svcRow(n).key_set) { S.cl.alt = true; render(); } }
  else if (d.cmodel) { S.menu = null; S.own = ""; setCloudModel(svcNow(), d.cmodel); render(); }
  else if (d.cam) toggleCam(d.cam);
  else if (d.camren) { S.camEdit = d.camren; render(); const f = $("[data-camname], [data-camadd]"); if (f) { f.focus(); f.select(); } }
  else if (d.rmkey) { setEdit(d.rmkey, null); changed(); }
  else if (d.rev) { if (!S.saving) { for (const k of d.rev.split(",")) { delete S.edits[k]; delete S.probe[k]; } S.refused = ""; S.left = WAIT; schedulePreview(); render(); } }
  else if (d.act === "undo") { if (!S.saving) { S.edits = {}; S.probe = {}; S.refused = ""; S.hold = false; S.showLines = false; schedulePreview(); render(); } }
  else if (d.act === "hold") { S.hold = true; bar(); }
  else if (d.act === "now") applyNow();
  else if (d.act === "copy") copyLines();
  else if (d.act === "ok") { S.result = null; bar(); }
});
export function commitField(el) {
  const k = el.dataset.k, s = spec(k);
  if (!s) return;
  let v = el.type === "checkbox" ? (el.checked ? "1" : "0") : el.value.trim();
  if (el.type === "number" && v === "" && !(BLANK_OK.has(k) && !el.validity.badInput)) { delete S.edits[k]; el.value = shown(s); }
  else setEdit(k, v);
  if (k === EP.vlm.url && v && curVal("DIYKEY_VLM") === "cloud") setEdit("DIYKEY_VLM", "openai");
  delete S.probe[k];
  changed();
  if (Object.values(EP).some((e) => e.url === k) && k in S.edits) { if (S.token) probe(k); else S.probeLater = k; }
}
document.addEventListener("change", (e) => {
  const t = e.target, d = t.dataset || {};
  if (t === S.sel) S.sel = null;
  if (d.on) setOn(rowById(d.on), t.checked);
  else if (t.id === "file") upload(rowById(d.row), t.files[0]);
  else if (d.k) commitField(t);
  else if (d.own) { const v = t.value.trim(), k = d.own; if (v) setEdit(k, v); t.blur(); S.menu = null; S.own = ""; if (v) changed(); else render(); }
  else if (d.cown !== undefined) { const v = t.value.trim(); t.blur(); S.menu = null; S.own = ""; setCloudModel(svcNow(), v); render(); }
  else if (d.cday !== undefined) {
    const was = cloud().daily_max, v = Number(t.value);
    if (t.value === "" || v === was) t.value = was;
    else cloudDo("Unlock and change it", async () => { try { await cloudPost("", {daily_max: v}); toast("At most " + plural(v, "picture") + " a day."); } catch (e) { S.boardHTML = ""; throw e; } });
  }
  else if (d.camname) { const i = d.camname.indexOf("|"); t.blur(); nameCam(d.camname.slice(i + 1), t.value.trim()); }
  else if (d.camadd) { const id = t.value.trim(); t.blur(); S.camEdit = null; if (/^[A-Za-z0-9_-]{1,64}$/.test(id) && !(d.camadd.startsWith("cloud:") ? svcCams(d.camadd.slice(6)) : camIds(curVal(d.camadd))).includes(id)) toggleCam(d.camadd + "|" + id); else { render(); if (id) toast("That isn't a camera ID."); } }
  else if (t.id === "o-clearctl") orchInput(t);
});
// A select's open list can't be seen from here, so it counts as open from the press until it changes.
document.addEventListener("mousedown", (e) => { if (e.target.matches && e.target.matches("select")) S.sel = e.target; });
document.addEventListener("focusout", (e) => {
  if (e.target === S.sel) S.sel = null;
  if (e.target.matches("[data-camname], [data-camadd]")) setTimeout(() => { if (S.camEdit && !fieldFocus(".cams")) { S.camEdit = null; S.stale = true; } }, 0);
  if (S.menu && e.relatedTarget && !e.relatedTarget.closest(".mcell") && !e.relatedTarget.closest("dialog") && e.target.closest(".mcell") && !pressed()) { S.menu = null; S.own = ""; S.stale = true; }
});
document.addEventListener("keydown", (e) => {
  if ($("#unlock").open) return;
  const t = e.target;
  if (e.key === "Enter" && t.matches && t.matches("[data-k], [data-own], [data-cown], [data-cday], [data-camname], [data-camadd]") && t.matches("input:not([type=checkbox])")) {
    e.preventDefault(); // or the key press lands on the button focused below
    const fk = t.dataset.fk, menu = S.menu;
    t.blur();
    flush();
    const next = menu ? $('[data-menu="' + menu + '"]') : null;
    if (next && /^own-/.test(fk) && !$("#unlock").open) next.focus({preventScroll: true});
  }
  if (e.key === "Enter" && t.matches && t.matches("[data-cf]")) { e.preventDefault(); const b = t.closest(".cform").querySelector("[data-cgo]"); if (b) b.click(); }
  if (e.key === "Escape") {
    if (S.camEdit) { t.value = ""; S.camEdit = null; document.activeElement.blur(); render(); return; }
    if (S.menu) { if (t.matches("[data-own]")) t.value = t.defaultValue; document.activeElement.blur(); closeMenu(true); }
  }
  if (S.menu && (e.key === "ArrowDown" || e.key === "ArrowUp") && t.closest && t.closest(".mcell") && !t.matches("input")) {
    e.preventDefault();
    const os = $$("#rows .menu button"), i = os.indexOf(document.activeElement);
    const n = os[Math.max(0, Math.min(os.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)))];
    if (n) n.focus();
  }
});
document.addEventListener("paste", (e) => {
  if (e.target.matches && e.target.matches('[data-cf="address"]')) setTimeout(() => { if (/^http:\/\/127\.0\.0\.1:1455\/\S+$/.test(e.target.value.trim())) cloudConnect("finish"); }, 0);
});
// A file dropped beside a row would replace the page.
for (const ev of ["dragover", "dragleave", "drop"]) document.addEventListener(ev, (e) => {
  if (!e.dataTransfer || ![...e.dataTransfer.types].includes("Files")) return;
  const el = e.target.closest && e.target.closest("[data-row]"), r = el && rowById(el.dataset.row), ok = !!r && uploadKinds(r).length > 0;
  for (const x of $$(".fr.drop")) if (x !== el) x.classList.remove("drop");
  if (ev !== "dragleave") { e.preventDefault(); e.dataTransfer.dropEffect = ok ? "copy" : "none"; }
  S.drag = ev === "dragover";
  if (el) el.classList.toggle("drop", ev === "dragover" && ok);
  if (ev === "drop" && ok) upload(r, e.dataTransfer.files[0]);
});
$("#feed-filter").addEventListener("click", (e) => {
  const b = e.target.closest("[data-f]");
  if (!b) return;
  S.feedFilter = b.dataset.f;
  S.feed = null;
  for (const x of $$("#feed-filter button")) x.setAttribute("aria-pressed", String(x === b));
  renderActivity();
  loadFeed();
});

export function orchInput(el) {
  const o = orchSaved(), k = el.dataset.o;
  if (!S.orch) S.orch = {endpoint: o.endpoint || "", interval: o.interval || 30, ca: o.ca || "", report_key: "", control_key: "", clear_control_key: false};
  S.orch[k] = el.type === "checkbox" ? el.checked : k === "interval" ? (el.value === "" ? "" : Number(el.value)) : el.value;
  if (!orchDirty()) S.orch = null;
  if (!$("#o-msg").dataset.bad) $("#o-msg").textContent = "";
  orchButtons();
}
$("#orch-form").addEventListener("input", (e) => { if (e.target.dataset.o && e.target.type !== "checkbox") orchInput(e.target); });
$("#orch-form").addEventListener("submit", (e) => { e.preventDefault(); if (!$("#o-save").disabled) saveOrch(false); });
$("#o-undo").addEventListener("click", undoOrch);
$("#o-clear").addEventListener("click", () => saveOrch(true));

$("#unlock-form").addEventListener("submit", async (e) => { await submitUnlock(e); if (S.token && S.status && S.status.redacted) load(); });
$("#unlock-no").addEventListener("click", () => $("#unlock").close());
$("#unlock").addEventListener("close", () => { const c = cancelUnlock; setCancelUnlock(null); setAfterUnlock(null); if (c) c(); });
// Colour mode: follows the system until chosen here; the choice stays in this browser.
export const MODES = {auto: "Auto", light: "Light", dark: "Dark"};
export let mode = "auto";
try { mode = localStorage.getItem("diykey-mode") || "auto"; } catch (e) { /* storage off */ }
export function applyMode() {
  const b = $("#modebtn");
  document.documentElement.dataset.mode = mode === "light" || mode === "dark" ? mode : (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  b.textContent = MODES[mode] || "Auto";
  b.setAttribute("aria-label", "Colour mode: " + (mode === "auto" ? "follows the system" : mode) + ". Click to change.");
}
$("#modebtn").addEventListener("click", () => {
  mode = {auto: "light", light: "dark", dark: "auto"}[mode] || "auto";
  try { if (mode === "auto") localStorage.removeItem("diykey-mode"); else localStorage.setItem("diykey-mode", mode); } catch (e) { /* storage off: this page only */ }
  applyMode();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyMode);
applyMode();
$("#lockbtn").addEventListener("click", () => {
  if (S.token) { forgetToken(); toast("Locked. The next change asks for the token again."); load(); }
  else needToken("Unlock", () => load());
});

window.addEventListener("resize", () => { const b = $("#bar").firstChild; document.documentElement.style.setProperty("--ab-h", (b ? b.offsetHeight : 0) + "px"); });
// Changes live in this page until they are applied, and an upload in its connection.
window.addEventListener("beforeunload", (e) => { if (Object.keys(S.edits).length || S.up) e.preventDefault(); });
window.addEventListener("hashchange", route);
route();
load().then(() => { if (S.page === "features") loadExporters(); pollJobs(); });
setInterval(() => { if (!document.hidden && !S.busy && !S.saving) load(); }, 5000);
setInterval(tick, 250);
