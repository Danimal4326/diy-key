// SPDX-License-Identifier: AGPL-3.0-or-later
// Adding and deleting model files.
import {active} from "./board.js";
import {sentence, uploadKinds} from "./board-data.js";
import {changed} from "./changes.js";
import {api, forgetToken, freshCsrf, HttpError} from "./http.js";
import {matches, refOf, setEdit} from "./lookup.js";
import {load, render} from "./main.js";
import {keyOfKind, niceName, rowOfKey, slotItems} from "./models.js";
import {toast} from "./render.js";
import {S, UNDO_MS} from "./state.js";
import {curVal, items, jobs, lib, modelsObj, spec} from "./status.js";
import {libWritable} from "./system.js";
import {needToken} from "./unlock.js";
import {$, arr, csrf, finite, fmtB, hostOf, isObj, pct, store} from "./util.js";

// ---------- adding and deleting models ----------
export const expOf = (j) => arr(S.exporters).find((x) => x.id === j.exporter) || {};
export const jobName = (j) => niceName({name: j.name || expOf(j).name || j.script || j.exporter || "model"}, []);
export const jobState = (j) => String(j.state || j.status || "queued");
export const STEPS = {download: "Downloading", verify: "Checking", export: "Converting", check: "Checking", install: "Adding"};
export async function loadExporters() {
  if (S.exporters || !modelsObj()) return;
  try { const out = await api("/api/convert/exporters"); S.exporters = Array.isArray(out) ? out : arr(out && out.exporters); render(); }
  catch (e) { /* no Download entries; asked again when a list opens */ }
}
export let jobTimer = null;
export async function pollJobs() {
  clearTimeout(jobTimer);
  if (!S.busy) {
    try { const out = await api("/api/convert/jobs"); S.jobs = Array.isArray(out) ? out : arr(out && out.jobs); } catch (e) { /* the status carries them too */ }
    await takeFinished();
    render();
  }
  if (jobs().some(active)) jobTimer = setTimeout(pollJobs, 2000);
}
// Choose the model of a download this tab started, once it is in the library.
export async function takeFinished() {
  for (const [id, key] of Object.entries(S.mine)) {
    const j = jobs().find((x) => x.id === id);
    if (!j || active(j)) continue;
    if (jobState(j) === "done" && !items().some((i) => i.id === j.model_id)) { await load(); if (!items().some((i) => i.id === j.model_id) && S.statusError) continue; }
    delete S.mine[id];
    store.set("diy-jobs", JSON.stringify(S.mine));
    const it = items().find((i) => i.id === j.model_id);
    if (it) choose(key, it);
  }
}
export function choose(key, it) {
  if (matches(it, curVal(key))) { render(); return; }
  setEdit(key, refOf(it));
  changed();
}
export function download(key, id) {
  const e = arr(S.exporters).find((x) => x.id === id);
  if (!e) return;
  S.menu = null; render();
  needToken("Unlock and download", async () => {
    let j = null;
    try { const out = await api("/api/convert", {method: "POST", body: {exporter: id, ack: !!e.needs_ack}}); j = isObj(out && out.job) ? out.job : out; }
    catch (err) {
      if (err.status === 401) throw err;
      await load();
      j = jobs().find((x) => x.exporter === id && active(x));
      if (!j) { S.rowMsg[rowOfKey(key).id] = {text: jobName({name: e.name}) + " wasn't downloaded: " + sentence(err.message)}; render(); return; }
    }
    for (const x of jobs()) if (x.exporter === id && x.id !== j.id) S.dismissed.add(x.id);
    keepDismissed();
    S.mine[j.id] = key;
    store.set("diy-jobs", JSON.stringify(S.mine));
    S.jobs = [j].concat(jobs().filter((x) => x.id !== j.id));
    render();
    pollJobs();
  });
}
export const keepDismissed = () => store.set("diy-dismissed-jobs", JSON.stringify([...S.dismissed].slice(-50)));
export function cancelJob(id) {
  needToken("Unlock and cancel", async () => {
    try { await api("/api/convert/cancel", {method: "POST", body: {id}}); } catch (e) { if (e.status === 401) throw e; toast("Not cancelled: " + e.message); }
    pollJobs();
  });
}
export const uploadMax = () => finite(lib().upload_max) ? Number(lib().upload_max) : 4 * 1024 ** 3;
export function upload(r, file, asKind) {
  const kinds = uploadKinds(r).map((s) => s.kind), fail = (text, keep) => { S.rowMsg[r.id] = {text, file: keep ? file : null}; render(); };
  if (!file || !kinds.length) return;
  S.menu = null; delete S.rowMsg[r.id];
  if (S.busy) return fail("The key is restarting. Add the file again when it's back.");
  if (S.up) return fail("Another upload is running. Add the file again when it's done.");
  if (!libWritable()) return fail("The library folder is read-only here, so models can't be added.");
  if (/\.(pt|pth|safetensors|ckpt)$/i.test(file.name)) return fail(file.name + " is a PyTorch checkpoint, which the key can't load. Upload an ONNX export of it.");
  if (file.size > uploadMax()) return fail(file.name + " is " + fmtB(file.size) + "; the limit is " + fmtB(uploadMax()) + ".");
  const kind = asKind || (kinds.length === 1 ? kinds[0] : /\.csv$/i.test(file.name) && kinds.includes("ram-tags") ? "ram-tags" : "auto");
  render();
  let again = false;
  needToken("Unlock and upload", () => new Promise((resolve, reject) => {
    const send = () => {
      const xhr = new XMLHttpRequest(), u = S.up = {row: r.id, name: file.name, pct: 0, checking: false, xhr};
      const end = (text, keep) => { if (S.up === u) S.up = null; if (text) fail(text, keep); else render(); resolve(); };
      xhr.open("POST", "/api/models/upload?kind=" + encodeURIComponent(kind) + "&name=" + encodeURIComponent(file.name));
      xhr.setRequestHeader("Content-Type", "application/octet-stream");
      xhr.setRequestHeader("X-CSRF-Token", csrf);
      xhr.setRequestHeader("X-UI-Token", S.token);
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) { u.pct = Math.floor(100 * e.loaded / Math.max(1, e.total)); const b = $("[data-upbar]"); if (b) b.style.width = u.pct + "%"; } };
      xhr.upload.onload = () => { u.checking = true; u.pct = 100; render(); };
      xhr.onabort = () => end("");
      xhr.onerror = () => end(file.name + " wasn't added: the connection to the key was lost.");
      xhr.onload = async () => {
        let body = null;
        try { body = JSON.parse(xhr.responseText); } catch (e) { body = null; }
        if (xhr.status === 401) { S.up = null; forgetToken(); render(); reject(new HttpError("access token required", 401)); return; }
        if (xhr.status === 403 && !again) { again = true; await freshCsrf(); send(); return; }
        if (xhr.status >= 300 || !isObj(body) || body.ok === false) {
          const why = (body && body.error) || "HTTP " + xhr.status;
          end(/pick the model kind/.test(why) ? "The key can't tell what " + file.name + " is. Add it as:" : file.name + " wasn't added: " + sentence(why), /pick the model kind/.test(why));
          return;
        }
        if (modelsObj() && !items().some((i) => i.id === body.id)) modelsObj().items = items().concat(body);
        end("");
        const s = uploadKinds(r).find((x) => x.kind === body.kind), other = rowOfKey(keyOfKind(body.kind));
        if (s) choose(s.key, body);
        else toast(file.name + (other ? " is now in the list of " + other.n + "." : " is in the library, but no feature uses that kind."));
      };
      xhr.send(file);
      render();
    };
    send();
  }));
}
// The server deletes at once, so Undo has to come before it is asked.
export function removeModel(id) {
  const it = items().find((x) => x.id === id);
  if (!it) return;
  needToken("Unlock and delete", () => {
    for (const p of Object.values(S.gone)) p.now();
    const name = niceName(it, slotItems(it));
    const p = S.gone[id] = {now: () => {}};
    const back = (why) => { delete S.gone[id]; render(); if (why) toast(why); };
    const go = async () => {
      p.now = () => {}; clearTimeout(p.t);
      if (S.busy) { p.t = setTimeout(go, 2000); return; }
      try { await api("/api/models/delete", {method: "POST", body: {id, pending: S.edits}}); }
      catch (e) { back(name + " wasn't deleted: " + sentence(e.status === 401 ? "the access token is wrong" : e.message)); return; }
      if (modelsObj()) modelsObj().items = items().filter((x) => x.id !== id);
      back("");
    };
    p.t = setTimeout(go, UNDO_MS); p.now = go;
    render();
    toast("Deleted " + name + ".", "Undo", () => { clearTimeout(p.t); back(""); });
  });
}
export async function probe(k) {
  const m = spec(k).module, url = String(curVal(k) || "").trim();
  if (!/^https?:\/\/\S+$/i.test(url)) return;
  const set = (cls, t) => { S.probe[k] = {cls, t}; render(); };
  set("", "Checking…");
  try {
    const out = await api("/api/test", {method: "POST", body: {kind: m.id, value: url}});
    if (String(curVal(k) || "").trim() !== url) return;
    if (out && out.ok) set("ok", hostOf(url) + " answers."); else set("bad", "No answer from " + hostOf(url) + ": " + ((out && (out.error || out.detail)) || "unknown error"));
  } catch (e) { set("bad", "Not checked: " + e.message); }
}
