// SPDX-License-Identifier: AGPL-3.0-or-later
// The model list on each feature row.
import {NICE, isServer, rowOfMod, rowSlots, rows} from "./board-data.js";
import {matches, matchesExact} from "./lookup.js";
import {expOf} from "./model-files.js";
import {S} from "./state.js";
import {curVal, items, servers, spec} from "./status.js";
import {libWritable} from "./system.js";
import {arr, finite, norm, pathSet} from "./util.js";

// ---------- models ----------
export function niceName(it, list) {
  const raw = String(it.name || it.id || "");
  if (it.location === "server") return raw;
  const nice = (x) => { for (const [re, f] of NICE) { const m = String(x).match(re); if (m) return f(m); } return x; };
  // A model in the image is named after its folder ("reid"), so its file name is the better clue.
  const of = (o) => {
    const name = String(o.name || ""), file = String(o.entry || "").split("/").pop();
    return nice(name) !== name ? nice(name) : nice(file) !== file ? nice(file) : name;
  };
  const n = of(it) || raw;
  return n !== raw && arr(list).some((o) => o !== it && of(o) === n) ? raw : n;
}
export function slotItems(s) {
  const list = items().filter((i) => i.kind === s.kind && i.location !== "server" && !S.gone[i.id])
    .sort((a, b) => (b.recommended ? 1 : 0) - (a.recommended ? 1 : 0) || (a.location === "built-in" ? 0 : 1) - (b.location === "built-in" ? 0 : 1));
  // Existing files are listed without a checksum, so the same name and size counts as the same file.
  const same = (i) => i.sha256 || (finite(i.size_bytes) && i.size_bytes > 0 ? i.name + "|" + i.size_bytes : i.id);
  const cur = s.key ? curVal(s.key) : "", keep = new Map();
  for (const i of list) {
    const k = same(i), had = keep.get(k);
    if (!had || (!matches(had, cur) && (matches(i, cur) || (had.location === "built-in" && i.location !== "built-in")))) keep.set(k, i);
  }
  return list.filter((i) => keep.get(same(i)) === i);
}
export const lastPick = {
  get(k) { try { return localStorage.getItem("diy-last-" + k) || ""; } catch (e) { return ""; } },
  set(k, v) { try { localStorage.setItem("diy-last-" + k, v); } catch (e) { /* the recommended model is used instead */ } },
};
export function candidate(s) {
  const list = slotItems(s), pick = lastPick.get(s.key);
  const last = list.find((i) => matchesExact(i, pick)) || list.find((i) => matches(i, pick));
  return last || list[0] || null;
}
// What a slot holds now: {item}, {none}, {name} for a value no installed model matches, or {} for nothing.
export function slotNow(s) {
  const v = String(curVal(s.key) ?? "").trim();
  if (isServer(s.m)) return v ? {item: serverModels(s.m).includes(v) ? {name: v, location: "server"} : null, name: v} : {};
  const list = slotItems(s);
  if (pathSet(v)) return {item: list.find((i) => matchesExact(i, v)) ||
    list.find((i) => matches(i, v)) || null, name: v};
  if (spec(s.key).enableOf) { const c = candidate(s); return c ? {item: c, off: true} : {}; }
  if (s.none) return {none: true};
  if (s.required) return {};
  const dflt = list.find((i) => arr(i.used_in).some((u) => u.key === s.key && u.saved)) || list.find((i) => i.location === "built-in");
  return dflt ? {item: dflt} : {name: "", builtin: true};
}
export const base = (p) => norm(p).split("/").pop();
export function slotName(s) {
  const now = slotNow(s);
  if (now.item) return niceName(now.item, isServer(s.m) ? [] : slotItems(s));
  if (now.none) return s.none[0];
  if (now.name) return base(now.name);
  return now.builtin ? "Default" : "";
}
export const slotMissing = (s) => { const n = slotNow(s); return !n.item && !!n.name && !isServer(s.m) && s.m.ready === false && String(s.m.ready_detail || "").includes(n.name); };
export const serverModels = (m) => arr((servers()[m.id] || {}).models).map((x) => typeof x === "string" ? x : (x && (x.id || x.name)) || "").filter(Boolean);
// Each exporter makes its kind's recommended model. The face pair stays available because
// it can add the optional RetinaFace RKNN to an existing pair.
export const exportersFor = (s) => !libWritable() ? [] : arr(S.exporters).filter((e) =>
  e.kind === s.kind && (e.id === "face_pair" ||
    !items().some((i) => i.kind === e.kind && i.recommended && !S.gone[i.id])));
export const keyOfKind = (kind) => { for (const r of rows()) for (const s of rowSlots(r)) if (s.kind === kind) return s.key; return ""; };
export const rowOfKey = (k) => spec(k) && spec(k).module ? rowOfMod(spec(k).module.id) : null;
export const rowOfJob = (j) => rowOfKey(keyOfKind(j.kind || expOf(j).kind));
export const inEdits = (it) => Object.entries(S.edits).some(([k, v]) => spec(k) && spec(k).slot && matches(it, v));
export const canDelete = (it) => it.location === "library" && it.deletable !== false && !arr(it.used_by).length && !it.server_may_use && !inEdits(it) && !S.gone[it.id];
