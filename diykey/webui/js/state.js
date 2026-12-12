// SPDX-License-Identifier: AGPL-3.0-or-later
// The page's state: what it has loaded and what the person is doing.
import {probe} from "./model-files.js";
import {jobs} from "./status.js";
import {store} from "./util.js";

// ---------- state ----------
export const WAIT = 10, UNDO_MS = 6000;
export const TOKEN_BAD = "That token doesn't match. Copy it again from the webui-token file.";
export const stored = (k, dflt) => { try { return JSON.parse(store.get(k)) || dflt; } catch (e) { return dflt; } };
export const S = {
  status: null, statusError: "", page: "overview",
  edits: {}, applying: {}, orch: null, preview: null, previewBusy: false,
  left: WAIT, hold: false, saving: false, refused: "", busy: null, result: null, showLines: false,
  token: store.get("diy-ui-token") || "",
  feedFilter: "all", seenFeed: null, feed: null, feedBusy: false,
  open: new Set(), menu: null, own: "", camEdit: null, sel: null, drag: false, pointer: 0, stale: false,
  boardHTML: "", diskHTML: "", sysHTML: "", barSig: "",
  probe: {}, probeLater: null, rowMsg: {}, up: null, gone: {},
  openLogs: null, logs: {}, svcMsg: {},
  cl: {view: "", edit: "", alt: false, another: false, url: "", msg: null, models: {}, okAt: "", n: 0, queue: Promise.resolve()},
  jobs: null, exporters: null, mine: stored("diy-jobs", {}), dismissed: new Set(stored("diy-dismissed-jobs", [])),
};
export let SPEC = {};

export function setSPEC(value) { SPEC = value; }
