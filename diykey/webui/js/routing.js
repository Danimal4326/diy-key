// SPDX-License-Identifier: AGPL-3.0-or-later
// Which page shows, from the address.
import {goFeature} from "./board.js";
import {rowById} from "./board-data.js";
import {render} from "./main.js";
import {loadExporters} from "./model-files.js";
import {S} from "./state.js";
import {$} from "./util.js";

// ---------- routing ----------
export const VIEWS = ["overview", "activity", "features", "system"];
export const SYS_HASH = {services: "sys-services", protect: "sys-protect", tuning: "sys-services", orchestrator: "sys-services", "env-file": "sys-env"};
// #tuning and #orchestrator open that service's settings, so links to them keep working.
export const SET_HASH = {tuning: "core", orchestrator: "orchestrator"};
export const LEGACY = {modules: "features", models: "features", settings: "system"};
export function route() {
  let [h, sub] = location.hash.slice(1).split("/");
  h = LEGACY[h] || h;
  const v = VIEWS.includes(h) ? h : SYS_HASH[h] ? "system" : "overview";
  if (S.page !== v) { S.menu = null; S.own = ""; }
  S.page = v;
  document.documentElement.dataset.page = v;
  for (const x of VIEWS) {
    $("#view-" + x).hidden = x !== v;
    const t = $("#tab-" + x);
    if (x === v) t.setAttribute("aria-current", "page"); else t.removeAttribute("aria-current");
  }
  S.goto = v === "features" ? sub || "" : "";
  if (SET_HASH[h]) S.svcSet = SET_HASH[h];
  render();
  if (v === "features") loadExporters();
  if (S.goto) { gotoRow(); return; }
  requestAnimationFrame(() => {
    const set = SET_HASH[h] && document.querySelector('#svc-body [data-slot="' + SET_HASH[h] + '"]');
    if (set) set.closest("tr").previousElementSibling.scrollIntoView({block: "start"});
    else if (SYS_HASH[h]) document.getElementById(SYS_HASH[h]).scrollIntoView({block: "start"});
    else window.scrollTo(0, 0);
  });
}
export function gotoRow() { if (S.goto && S.status) { const id = S.goto; S.goto = ""; goFeature(id); } }
export function openFeature(id) {
  const r = rowById(id), h = "#features/" + (r ? r.id : id);
  if (location.hash === h) route(); else location.hash = h;
}
