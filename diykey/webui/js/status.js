// SPDX-License-Identifier: AGPL-3.0-or-later
// Reading the status the key sends.
import {BLANK_OK} from "./board-data.js";
import {KIND_BY_KEY_DEFAULT, TAKES} from "./data.js";
import {base} from "./models.js";
import {S, SPEC, setSPEC} from "./state.js";
import {arr, boolOf, isObj, isOff, pathSet} from "./util.js";

// ---------- status accessors ----------
export const st = () => S.status || {};
export const mods = () => arr(st().modules);
export const mod = (id) => mods().find((m) => m.id === id) || null;
export const target = () => isObj(st().target) ? st().target : {};
// The backend sends {} when the key core wrote no runtime snapshot.
export function core() { const c = st().core; return isObj(c) && Object.keys(c).length ? c : null; }
export function modelsObj() { const m = st().models; return isObj(m) ? m : null; }
export const items = () => arr(modelsObj() && modelsObj().items);
export const lib = () => (modelsObj() && isObj(modelsObj().library)) ? modelsObj().library : {};
export const servers = () => (modelsObj() && isObj(modelsObj().servers)) ? modelsObj().servers : {};
export function jobs() { return S.jobs || arr(st().jobs); }
export function kindOfKey(k) { const m = modelsObj(); return (m && isObj(m.settings) && m.settings[k]) || KIND_BY_KEY_DEFAULT[k] || ""; }
export const takesEffect = () => (isObj(st().apply) && st().apply.takes_effect) || TAKES[target().restart] || TAKES[target().kind] || "when the key restarts";
export const restartRuns = () => (isObj(st().apply) && st().apply.restart_runs) || (target().restart === "recreate" ? "docker compose up -d" : "");
export function coreSvc() { return arr(st().services).find((s) => s.id === "core") || null; }
export function coreState() {
  const cr = st().core_reporting;
  if (isObj(cr) && cr.state) return cr.state;
  const row = coreSvc();
  if (row && row.state) return row.state;
  const age = (st().instance || {}).runtime_age;
  return age == null ? "not reporting" : "running";
}
export function flagValue(v) { return isObj(v) ? !!v.enabled : v; }

// Model slots: the backend's, or for an older backend the path settings this page knows to be models.
export function slots(m) {
  if (Array.isArray(m.model_slots)) {
    return m.model_slots.filter((s) => s && s.key).map((s) => ({key: s.key, kind: s.kind || kindOfKey(s.key) || "", label: s.label || "Model", value: s.value}));
  }
  const out = [], e = m.enable || {};
  if (e.kind === "path" && kindOfKey(e.key)) out.push({key: e.key, kind: kindOfKey(e.key), label: m.id === "tags" ? "Detector" : "Model", value: e.value});
  for (const s of arr(m.settings)) if (kindOfKey(s.key) && !out.some((x) => x.key === s.key)) out.push({key: s.key, kind: kindOfKey(s.key), label: s.label, value: s.value});
  return out;
}
export function buildSpecs() {
  setSPEC({});
  for (const m of mods()) {
    for (const s of arr(m.settings)) SPEC[s.key] = {...s, module: m};
    const e = m.enable || {};
    if (e.key) {
      const base = SPEC[e.key] || {key: e.key, label: e.kind === "backend" ? "Backend" : m.name,
        kind: e.kind === "flag" ? "bool" : e.kind === "path" ? "path" : "select", choices: arr(e.choices),
        default: e.kind === "flag", value: e.value ?? "", secret: false, module: m};
      SPEC[e.key] = {...base, enableOf: m};
    }
    if (m.device) {
      for (const k of arr(m.device.keys)) {
        const v = isObj(m.device.values) ? (m.device.values[k] ?? "") : "";
        SPEC[k] = SPEC[k] ? {...SPEC[k], device: m} : {key: k, label: "Device", kind: "device", value: v, module: m, device: m};
      }
    }
    for (const sl of slots(m)) {
      const b = SPEC[sl.key] || {key: sl.key, label: sl.label, kind: "path", value: sl.value ?? "", module: m};
      SPEC[sl.key] = {...b, slot: sl, module: m};
    }
  }
  for (const s of arr(st().system)) SPEC[s.key] = {...s, sys: true};
}
export const spec = (k) => SPEC[k] || null;
export function saved(k) {
  const s = spec(k);
  return !s || s.secret ? "" : String((k in S.applying ? S.applying[k] : s.value) ?? "");
}
export const curVal = (k) => k in S.edits ? S.edits[k] : saved(k);
export const curBool = (k) => boolOf(curVal(k), (spec(k) || {}).default);
// What a field shows: an unset number is its default.
export const shown = (s, get) => { const v = String((get || curVal)(s.key) ?? "").trim(); return v === "" && !BLANK_OK.has(s.key) ? String(s.default ?? "") : v; };
export function sameAsSaved(k, v) {
  const s = spec(k);
  if (!s) return v === "";
  if (s.secret) return v === "";
  if (s.kind === "bool") return boolOf(v, s.default) === boolOf(saved(k), s.default);
  // Off and unset are the same state for a feature's own model switch.
  if (s.enableOf && s.kind === "path" && !pathSet(v) && !pathSet(saved(k))) return true;
  if (s.enableOf && s.kind === "select" && (isOff(v) || v === "") && (isOff(saved(k)) || saved(k) === "")) return true;
  if ((s.kind === "int" || s.kind === "float") && v !== "") { const was = shown(s, saved); return was !== "" && Number(v) === Number(was); }
  if (s.kind === "select" && v === String(s.default ?? "") && saved(k) === "") return true;
  return v === saved(k).trim();
}
export function enabledIn(m, get) {
  const e = m.enable || {};
  if (e.control === "none" || !e.key) return true;
  const v = get(e.key);
  if (e.kind === "flag") return !isOff(v);
  if (e.kind === "path") return pathSet(v);
  if (e.kind === "backend") return arr(e.choices).includes(String(v || "").trim()) && !isOff(v);
  return !!v;
}
export function drift() { const d = st().protect_drift; return isObj(d) ? d : null; }
export function driftFor(flag) {
  const d = drift();
  if (!d || !flag) return null;
  if (d.flag === flag) return d;
  const hit = arr(d.flags).find((x) => (isObj(x) ? x.flag || x.name : x) === flag);
  return hit ? (isObj(hit) ? {...d, ...hit, flag} : {...d, flag, now: undefined}) : null;
}
export function pendingKeys() {
  if (Array.isArray(st().pending)) return st().pending.map((p) => isObj(p) ? p : {key: String(p)});
  return arr(target().pending_keys).map((k) => ({key: k}));
}
export function keyLabel(k, p) {
  if (p && p.label) { const m = p.feature && mod(p.feature); return (m ? m.name + " › " : "") + p.label; }
  const s = spec(k);
  if (!s) return k;
  return (s.module ? s.module.name + " › " : s.sys ? "Key settings › " : "") + (s.label || k);
}
