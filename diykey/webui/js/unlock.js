// SPDX-License-Identifier: AGPL-3.0-or-later
// The access-token dialog.
import {renderLock} from "./header.js";
import {freshCsrf} from "./http.js";
import {toast} from "./render.js";
import {S, TOKEN_BAD} from "./state.js";
import {$, csrf, store} from "./util.js";

// ---------- unlock ----------
export let afterUnlock = null, cancelUnlock = null;
export function openUnlock(label, fn, err, cancel) {
  afterUnlock = fn; cancelUnlock = cancel || null;
  $("#unlock-yes").textContent = label;
  $("#token").value = "";
  $("#token-err").hidden = !err;
  $("#token-err").textContent = err || "";
  if (!$("#unlock").open) $("#unlock").showModal();
  $("#token").focus();
}
export function needToken(label, fn) {
  const run = async () => {
    try { await fn(); }
    catch (e) {
      if (e && e.status === 401) { openUnlock(label, run, TOKEN_BAD); return; }
      toast(e && e.message ? e.message : "Something went wrong");
    }
  };
  if (S.token) { run(); return; }
  openUnlock(label, run, "");
}
export async function submitUnlock(ev) {
  ev.preventDefault();
  const v = $("#token").value.trim(), err = $("#token-err");
  const show = (t) => { err.hidden = false; err.textContent = t; $("#token").focus(); };
  if (!v) { show("Paste the token first."); return; }
  $("#unlock-yes").disabled = true;
  let ok = false;
  const ask = () => fetch("/api/unlock", {method: "POST", cache: "no-store", headers: {"X-UI-Token": v, "X-CSRF-Token": csrf}});
  try {
    let r = await ask();
    if (r.status === 403) { await freshCsrf(); r = await ask(); }
    if (r.status === 401) show(TOKEN_BAD);
    else if (!r.ok) show("The key didn't accept it: HTTP " + r.status);
    else ok = true;
  } catch (e) {
    show("The key didn't answer: " + e.message);
  }
  $("#unlock-yes").disabled = false;
  if (!ok) return;
  S.token = v;
  store.set("diy-ui-token", v);
  const fn = afterUnlock;
  cancelUnlock = null;
  $("#unlock").close();
  renderLock();
  if (fn) fn();
}

export function setAfterUnlock(value) { afterUnlock = value; }

export function setCancelUnlock(value) { cancelUnlock = value; }
