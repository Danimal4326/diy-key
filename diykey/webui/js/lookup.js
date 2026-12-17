// SPDX-License-Identifier: AGPL-3.0-or-later
// Finding a model in the library.
import {S} from "./state.js";
import {lib, sameAsSaved} from "./status.js";
import {norm} from "./util.js";

// ---------- model lookup ----------
export function refOf(it) {
  if (!it) return "";
  if (it.value != null && it.value !== "") return String(it.value);
  const entry = String(it.entry || "");
  if (it.location === "server") return entry || String(it.name || "");
  if (entry.startsWith("/")) return entry;
  const folder = norm(it.path) || (it.location === "library" && norm(lib().path) ? norm(lib().path) + "/" + it.id : "");
  if (folder) return entry && entry !== "." ? folder + "/" + entry.replace(/^\.\//, "") : folder;
  return entry || String(it.name || "");
}
export function matchesExact(it, v) {
  const n = norm(v);
  return !!n && [refOf(it), it.entry, it.path, it.value].some((x) => x && norm(x) === n);
}
export function matches(it, v) {
  const n = norm(v), folder = norm(it.path), folderEntry = folder && norm(it.entry) === folder;
  return !!n && (matchesExact(it, v) ||
    (it.location !== "built-in" && folderEntry && n.startsWith(folder + "/")));
}

export function setEdit(k, v) {
  if (v !== null) v = String(v ?? "").trim();
  if (v !== null && sameAsSaved(k, v)) delete S.edits[k];
  else S.edits[k] = v;
}
