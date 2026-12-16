// SPDX-License-Identifier: AGPL-3.0-or-later
// Calls to the key's API, with the CSRF and access tokens.
import {renderLock} from "./header.js";
import {S} from "./state.js";
import {csrf, setCsrf, store} from "./util.js";

// ---------- HTTP ----------
export class HttpError extends Error {
  constructor(message, status, body) { super(message); this.status = status; this.body = body || null; }
}
export function forgetToken() {
  S.token = "";
  store.del("diy-ui-token");
  renderLock();
}
// Every start of the web UI voids the token this page was served with.
export async function freshCsrf() {
  const r = await fetch("/", {cache: "no-store"}), m = (await r.text()).match(/name="csrf" content="([^"]+)"/);
  if (r.ok && m) setCsrf(m[1]);
}
export async function api(path, opts) {
  opts = opts || {};
  const method = opts.method || "GET", headers = {};
  if (opts.body !== undefined) headers["Content-Type"] = "application/json";
  if (method !== "GET") headers["X-CSRF-Token"] = csrf;
  if ((method !== "GET" || opts.auth) && S.token) headers["X-UI-Token"] = S.token;
  const r = await fetch(path, {method, headers, cache: "no-store", signal: opts.timeout ? AbortSignal.timeout(opts.timeout) : undefined,
    body: opts.body === undefined ? undefined : JSON.stringify(opts.body)});
  let body = null;
  try { body = await r.json(); } catch (e) { body = null; }
  if (r.status === 401) { forgetToken(); throw new HttpError("access token required", 401, body); }
  if (r.status === 403 && !opts.again) { await freshCsrf(); return api(path, {...opts, again: true}); }
  if (!r.ok) throw new HttpError((body && body.error) || ("HTTP " + r.status), r.status, body);
  return body;
}
