// SPDX-License-Identifier: AGPL-3.0-or-later
// The Features page's rows, labels and texts.
import {cloud, svcNow} from "./cloud.js";
import {EP} from "./data.js";
import {SPEC} from "./state.js";
import {curVal, enabledIn, mod, mods, slots, spec} from "./status.js";
import {arr, isOff} from "./util.js";

// ---------- the feature board ----------
export const ROWS = [
  {id: "tags", g: "Tags and search", n: "Object tags", w: "Tags every event", mods: ["tags"]},
  {id: "clip", g: "Tags and search", n: "Find Anything", w: "Search recordings by describing what you want", mods: ["clip"]},
  {id: "deep", g: "Tags and search", n: "Deep Analysis search", w: "Finds sessions by description, best match first", mods: ["e5", "rerank"]},
  {id: "face", g: "People, vehicles and parcels", n: "Faces", w: "Finds faces and groups them by person", mods: ["face"]},
  {id: "enhance", g: "People, vehicles and parcels", n: "Face Enhance", w: "Sharpens a face when you press Enhance in Protect", mods: ["enhance"]},
  {id: "reid", g: "People, vehicles and parcels", n: "Person re-ID", w: "Finds the same person on other cameras", mods: ["reid"]},
  {id: "lpr", g: "People, vehicles and parcels", n: "Licence plates", w: "Reads plates, vehicle colour and type", mods: ["lpr"]},
  {id: "package", g: "People, vehicles and parcels", n: "Package detection", w: "Spots parcels left at the door", mods: ["package"]},
  {id: "vlm", g: "Summaries and captions", n: "AI Summary", w: "Writes a sentence about each event", mods: ["vlm"]},
  {id: "stt", g: "Summaries and captions", n: "Speech to text", w: "Captions what people say", mods: ["stt"]},
];
// Label and help per setting, in the order they show. Anything else uses the catalog's.
export const TEXT = {
  DIYKEY_RAM_PLUS_MAX: ["Tags per image", ""],
  DIYKEY_CLIP_VETO: ["Animal check", "Drops an animal tag when the picture search is this sure it's wrong. 0 turns it off."],
  DIYKEY_CLIP_TAG_BLEND: ["Tag text in search", "How much an object's tags count in picture search."],
  DIYKEY_PERSON_REID: ["Offer person re-ID", "Lets Protect ask this key to match people across cameras."],
  DIYKEY_NL_SEARCH: ["Answer Protect's searches", ""],
  DIYKEY_DESC_EMBED: ["Index new descriptions", ""],
  DIYKEY_FACE_MIN_PX: ["Smallest face, pixels", ""],
  DIYKEY_FACE_THRESH: ["How sure it's a face", ""],
  DIYKEY_FACE_MAX_ALIGN_RMS: ["Allowed head turn", "Lower keeps only faces looking at the camera. 0 allows any."],
  DIYKEY_FACE_MIN_SHARPNESS: ["Minimum sharpness", ""],
  DIYKEY_FACE_MAX_LANDMARK_ERR: ["Landmark error limit", ""],
  DIYKEY_FACE_ENHANCE_SCALE: ["Enlarge by", "Up to 1024 pixels a side"],
  DIYKEY_LPR_MIN_PX: ["Smallest plate, pixels", ""],
  DIYKEY_LPR_THRESH: ["How sure it's a plate", ""],
  DIYKEY_LPR_OCR_MIN: ["How sure of the text", ""],
  DIYKEY_PACKAGE_CAMERAS: ["Cameras", "Checks only these"],
  DIYKEY_PACKAGE_MIN: ["How sure it's a parcel", ""],
  DIYKEY_PACKAGE_FRAMES: ["Frames per event", ""],
  DIYKEY_VLM: ["Local model runs", "For cameras that don't send pictures to an AI service"],
  DIYKEY_VLM_URL: ["Server address", "Checked when you leave the field"],
  DIYKEY_VLM_MODEL: ["Model on the server", ""],
  DIYKEY_VLM_API_KEY: ["API key", "Leave empty if the server has none"],
  DIYKEY_DEEP_MODE: ["Deep Understanding", "While Protect uses it, this key stops tagging"],
  DIYKEY_DESCRIBE_ATTRS: ["Describe people and vehicles", ""],
  DIYKEY_VLM_VEHICLE_DETAIL: ["Guess make, model and year", "Small models often get these wrong"],
  DIYKEY_VLM_EVENT_CONTEXT: ["Use the whole picture", ""],
  DIYKEY_VLM_QUEUE: ["Separate summary queue", ""],
  DIYKEY_VLM_TIMEOUT: ["Summary limit, seconds", ""],
  DIYKEY_VLM_ATTR_TIMEOUT: ["Attribute limit, seconds", ""],
  DIYKEY_DESCRIBE_DEADLINE_S: ["Give up after, seconds", "Keep it under 180"],
  DIYKEY_STT_CAMERAS: ["Cameras", "None chosen means every camera"],
  DIYKEY_STT_URL: ["Server address", "Checked when you leave the field"],
  DIYKEY_STT_API_KEY: ["API key", "Leave empty if the server has none"],
  DIYKEY_STT_LANGUAGE: ["Language", ""],
};
export const TEXT_ORDER = Object.keys(TEXT);
// none: the entry for running without this model, and the value that does it.
export const SLOTS = {
  DIYKEY_RAM_MODEL: {label: "Detector"},
  DIYKEY_RAM_PLUS_MODEL: {label: "Extra tags", none: ["No extra tags", "0"]},
  DIYKEY_RAM_TAGS: {label: "Protect's tag list", none: ["Short built-in list", ""], note: "Upload ram_tags.csv, copied from your own console"},
  DIYKEY_CLIP_MODEL: {label: "Search model"}, DIYKEY_E5_MODEL: {label: "Text model"}, DIYKEY_RERANK_MODEL: {label: "Ranking model"},
  DIYKEY_FACE_MODELS: {label: "Face models"}, DIYKEY_FACE_ENHANCE_MODEL: {label: "Restoration model", required: true},
  DIYKEY_REID_MODEL: {label: "Re-ID model"}, DIYKEY_LPR_OCR_MODEL: {label: "Plate reader"}, DIYKEY_PACKAGE_MODEL: {label: "Parcel model"},
  DIYKEY_VLM_MODEL: {label: "Summary model"}, DIYKEY_STT_MODEL: {label: "Speech model"},
};
export const BACKENDS = {openai: "On a model server", mlx: "Inside the key (Mac)", transformers: "Inside the key", cloud: "No local model", off: "Off"};
export const NICE = [[/^yolov9-([a-z])(?![a-z])/i, (m) => "YOLOv9-" + m[1].toLowerCase()], [/^ram(_plus|\+\+)/i, () => "RAM++"], [/^ram_tags/i, () => "Protect's list"],
  [/^osnet[_-]ain/i, () => "OSNet-AIN"], [/^gfpgan[ _-]?v?(\d\.\d)/i, (m) => "GFPGAN " + m[1]], [/^owlv2/i, () => "OWLv2 B/16"], [/^clip\b/i, () => "CLIP ViT-L/14"],
  [/^ms-marco-minilm/i, () => "MiniLM reranker"], [/^cct-(xs|s)-v(\d)-global-model$/i, (m) => "Global plates, " + (m[1].toLowerCase() === "xs" ? "tiny" : "small") + " v" + m[2]]];
export const LANGS = "af ar hy az be bs bg ca zh hr cs da nl en et fi fr gl de el he hi hu is id it ja kn kk ko lv lt mk ms mr mi ne no fa pl pt ro ru sr sk sl es sw sv tl ta th tr uk ur vi cy".split(" ");
export const langName = (() => {
  let names = null;
  try { names = new Intl.DisplayNames(["en"], {type: "language"}); } catch (e) { /* codes will do */ }
  return (c) => { try { return (names && names.of(c)) || c; } catch (e) { return c; } };
})();
// Cleared means something here, so the field doesn't fall back to the default.
export const BLANK_OK = new Set(["DIYKEY_IDLE_UNLOAD_MIN"]);
export const cap = (s) => String(s || "").replace(/^./, (c) => c.toUpperCase());
export const sentence = (s) => cap(String(s || "").trim().replace(/\.$/, "")) + ".";
export const lowerFirst = (s) => String(s || "").replace(/^[A-Z](?![A-Z])/, (c) => c.toLowerCase());

export function rows() {
  const known = new Set(ROWS.flatMap((r) => r.mods));
  return ROWS.filter((r) => rowMods(r).length).concat(mods().filter((m) => !known.has(m.id)).map((m) => ({id: m.id, g: "More", n: m.name, w: m.what, mods: [m.id]})));
}
export const rowMods = (r) => r.mods.map(mod).filter(Boolean);
export const rowOfMod = (id) => rows().find((r) => r.mods.includes(id)) || null;
export const rowById = (id) => rows().find((r) => r.id === id) || rowOfMod(id);
export const rowShared = (r) => rowMods(r).map((m) => m.shared).find((s) => s && s.enabled) || null;
export const rowOn = (r, get) => {
  const shared = rowShared(r);
  if (shared) {
    const keys = rowMods(r).map((m) => m.enable && m.enable.key).filter(Boolean);
    if (!keys.length || keys.some((k) => !isOff(get(k)))) return true;
  }
  return rowMods(r).every((m) => enabledIn(m, get));
};
export const rowKeys = (r) => Object.keys(SPEC).filter((k) => SPEC[k].module && r.mods.includes(SPEC[k].module.id));
export const isServer = (m) => !!EP[m.id] && ["openai", "cloud", "off", ""].includes(curVal(m.enable.key));
export const serverRow = (r) => rowMods(r).some(isServer);
export const rowSlots = (r) => rowMods(r).flatMap((m) => slots(m).filter((s) => s.kind).map((s) => ({...SLOTS[s.key], ...s, label: (SLOTS[s.key] || {}).label || s.label, m})));
export const uploadKinds = (r) => rowSlots(r).filter((s) => !isServer(s.m));
export function rowSettings(r) {
  const out = [];
  for (const m of rowMods(r)) {
    const e = m.enable || {}, skip = new Set([e.key, ...(m.device ? arr(m.device.keys) : []), ...slots(m).filter((s) => s.kind).map((s) => s.key)]);
    if (e.kind === "backend" && arr(e.choices).filter((c) => !isOff(c)).length > 1) out.push({...spec(e.key), choices: arr(e.choices).filter((c) => !isOff(c))});
    for (const s of arr(m.settings)) if (!skip.has(s.key)) out.push(spec(s.key));
  }
  if (r.id === "vlm" && svcNow() && spec("DIYKEY_VLM_MODEL")) out.push(spec("DIYKEY_VLM_MODEL"));
  const at = (s) => { const i = TEXT_ORDER.indexOf(s.key); return i < 0 ? 999 : i; };
  return out.sort((a, b) => at(a) - at(b));
}
export const labelOf = (s) => TEXT[s.key] ? TEXT[s.key][0] : (s.label || s.key) + (s.unit && s.unit !== "x" ? ", " + s.unit : "");
export const helpOf = (s) => TEXT[s.key] ? TEXT[s.key][1] : s.help || "";
