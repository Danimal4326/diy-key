// SPDX-License-Identifier: AGPL-3.0-or-later
// The camera lists under the features that use them.
import {rows} from "./board-data.js";
import {changed} from "./changes.js";
import {setCloudCam, svcCams} from "./cloud.js";
import {api} from "./http.js";
import {setEdit} from "./lookup.js";
import {render} from "./main.js";
import {toast} from "./render.js";
import {S} from "./state.js";
import {curVal, saved, st} from "./status.js";
import {needToken} from "./unlock.js";
import {ago, arr, esc, isObj} from "./util.js";

// ---------- cameras ----------
export const cameras = () => Array.isArray(st().cameras) ? st().cameras.filter((c) => isObj(c) && c.id) : null;
export const camTail = (id) => "Camera …" + String(id).slice(-4);
export function camName(id) { const c = arr(cameras()).find((x) => x.id === id); return c && c.name ? c.name : camTail(id); }
export const camSeen = (c) => c.last_seen ? "Seen " + ago(c.last_seen) : "Not seen yet";
export const camIds = (v) => String(v || "").split(",").map((x) => x.trim()).filter(Boolean);
export function camsHTML(key, on, label) {
  const all = arr(cameras()).slice();
  for (const id of on) if (!all.some((c) => c.id === id)) all.push({id, name: "", last_seen: ""});
  const rows = all.map((c) => {
    const who = key + "|" + c.id, k = esc(who);
    const pick = S.camEdit === who ? '<input class="txt" type="text" maxlength="60" data-fk="cn-' + k + '" data-camname="' + k + '" value="' + esc(c.name) + '" placeholder="Name for ' + esc(camTail(c.id)) + '" aria-label="Name of camera ' + esc(c.id) + '">' :
      '<button type="button" class="cam' + (c.name ? "" : " anon") + '" data-fk="c-' + k + '" data-cam="' + k + '" aria-pressed="' + on.includes(c.id) + '" title="ID ' + esc(c.id) + '"><span>' + esc(camName(c.id)) + '</span></button>';
    return '<div class="camrow">' + pick + '<span class="seen">' + esc(camSeen(c)) + '</span>' +
      '<button type="button" class="link" data-fk="cr-' + k + '" data-camren="' + k + '" aria-label="' + esc((c.name ? "Rename " : "Name ") + camName(c.id)) + '">' + (c.name ? "Rename" : "Name") + '</button></div>';
  }).join("");
  const add = '<div class="camrow">' + (S.camEdit === key + "|" ? '<input class="txt" type="text" data-fk="cn-' + key + '|" data-camadd="' + key + '" placeholder="Protect camera ID" aria-label="Protect camera ID" spellcheck="false">' :
    '<button type="button" class="link" data-fk="ca-' + key + '" data-camren="' + key + '|">Add a camera by ID</button>') + '</div>';
  return '<div class="cams" role="group" aria-label="' + esc(label) + '">' + (rows || '<div class="camrow muted">No camera has sent this key an event yet.</div>') + add + '</div>';
}
export function toggleCam(who) {
  const i = who.indexOf("|"), k = who.slice(0, i), id = who.slice(i + 1), on = camIds(curVal(k));
  if (k.startsWith("cloud:")) { const n = k.slice(6); setCloudCam(n, id, !svcCams(n).includes(id)); return; }
  const next = on.includes(id) ? on.filter((x) => x !== id) : on.concat(id), was = camIds(saved(k));
  // The same cameras in another order are no change.
  setEdit(k, next.length === was.length && next.every((x) => was.includes(x)) ? saved(k) : next.join(","));
  changed();
}
export function nameCam(id, name) {
  S.camEdit = null;
  const c = arr(cameras()).find((x) => x.id === id);
  if ((c ? c.name : "") === name) { render(); return; }
  needToken("Unlock and name it", async () => {
    try { await api("/api/cameras", {method: "POST", body: {id, name}}); if (c) c.name = name; }
    catch (e) { if (e.status === 401) throw e; toast("Not named: " + e.message); }
    render();
  });
  render();
}
