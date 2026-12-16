// SPDX-License-Identifier: AGPL-3.0-or-later
// The header: name, status pills, mode and lock buttons.
import {badRows} from "./board.js";
import {pillHTML} from "./render.js";
import {S} from "./state.js";
import {coreState, drift, pendingKeys, st, target} from "./status.js";
import {$, esc, finite, isObj, plural} from "./util.js";

// ---------- header ----------
export function renderLock() {
  const btn = $("#lockbtn");
  const locked = S.status && S.status.redacted && !S.token;
  btn.hidden = !S.token && !locked;
  const label = S.token ? "Unlocked" : "Locked";
  const text = $("#lock-label");
  if (text) text.textContent = label;
  btn.title = S.token ? "Unlocked for this tab. Click to lock it again."
    : "Locked. Click to enter the access token and show camera names and details.";
  btn.setAttribute("aria-label", btn.title);
}
export function renderHeader() {
  const s = st(), inst = s.instance || {};
  const sub = [inst.hostname, target().instance && target().instance !== inst.hostname ? target().instance : ""].filter(Boolean).join(" · ");
  if (sub) $("#ident-sub").textContent = sub;
  const pills = [];
  if (!S.status) {
    pills.push(pillHTML("p-bad", "status unavailable", S.statusError));
  } else if (S.busy || S.statusError) {
    pills.push(pillHTML("p-warn", S.busy ? "Restarting" : "Not answering", S.statusError));
  } else {
    if (s.redacted) {
      pills.push(pillHTML("p-warn", "Locked", "Camera names and details are hidden. Unlock with the access token to show them."));
    }
    pills.push(inst.adopted ? pillHTML("p-ok", "Adopted", inst.console ? "Adopted by the console at " + inst.console : "") : pillHTML("p-warn", "Not adopted"));
    pills.push(inst.connected ? pillHTML("p-ok", "Connected", inst.console ? "ucp4 link to " + inst.console : "") : pillHTML("p-bad", "Offline"));
    const cs = coreState(), age = isObj(s.core_reporting) && finite(s.core_reporting.age_s) ? s.core_reporting.age_s : inst.runtime_age;
    const ageT = finite(age) ? "Last status from the key core " + Math.round(age) + " s ago" : "No status from the key core";
    if (cs === "running") pills.push(pillHTML("p-ok", "Running", ageT));
    else pills.push('<a class="pill p-bad" href="#overview" title="' + esc(ageT) + '">' + esc(cs === "stale" ? "Not responding" : "Not running") + '</a>');
    const fl = badRows().length, pend = pendingKeys().length, lag = drift();
    if (fl) pills.push('<a class="pill p-bad" href="#features">' + esc(fl + (fl > 1 ? " features need" : " feature needs") + " a fix") + '</a>');
    else if (pend || lag) pills.push('<a class="pill p-warn" href="#overview">' + (pend ? "Restart pending" : "Protect not updated") + '</a>');
  }
  $("#status").innerHTML = pills.join("");
  const n = S.status ? badRows().length : 0, b = $("#tab-badge");
  b.hidden = !n; b.textContent = n || "";
  b.setAttribute("aria-label", n ? plural(n, "problem") : "");
  renderLock();
}
