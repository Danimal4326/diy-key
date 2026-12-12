// SPDX-License-Identifier: AGPL-3.0-or-later
// The System page.
import {watchRestart} from "./apply.js";
import {fieldHTML, marks} from "./board.js";
import {rows, sentence} from "./board-data.js";
import {auto, changes} from "./changes.js";
import {EP, FLAG_NAMES, PSET_NAMES, shortVal} from "./data.js";
import {api} from "./http.js";
import {load, loading, render} from "./main.js";
import {fieldFocus, keepFocus, onoff, pillHTML, safe, toast} from "./render.js";
import {S} from "./state.js";
import {core, driftFor, flagValue, keyLabel, lib, mod, modelsObj, pendingKeys, restartRuns, spec, st, takesEffect, target} from "./status.js";
import {needToken} from "./unlock.js";
import {$, $$, ago, arr, clock, esc, finite, fmtB, isObj, plural} from "./util.js";

// ---------- system ----------
export function renderSystem() {
  if (fieldFocus("#sys-services")) S.stale = true;
  else { safe(renderSysForm, "#svcset-core"); safe(renderServices, "#svc-body"); }
  safe(renderProtect, "#flags");
  safe(renderOrch, "#orch-status");
  safe(renderEnv, "#envinfo");
}
export function svcStateCls(s) {
  if (["running", "reachable", "configured", "local", "reporting"].includes(s)) return "p-ok";
  if (["off", "idle", "unconfigured", "not set up"].includes(s)) return "p-idle";
  if (["unreachable", "bad", "failed", "not reporting", "stopped"].includes(s)) return "p-bad";
  return "p-warn";
}
export function renderServices() {
  const rows = arr(st().services);
  $("#svc-src").textContent = [target().label, target().instance].filter(Boolean).join(" · ");
  const hasSet = (id) => id === "orchestrator" || !!document.getElementById("svcset-" + id)?.children.length;
  keepFocus(() => {
    // Park the forms first: replacing the table would throw them away.
    for (const f of $$("#svc-body [id^=svcset-]")) $("#svc-forms").append(f);
    $("#svc-body").innerHTML = rows.map((s) => {
      const acts = arr(s.actions), id = String(s.id || "");
      const restarting = id === "core" && !!S.busy;
      const state = restarting ? "restarting" : s.state || "unknown";
      const b = [];
      if (EP[id] && mod(id)) b.push('<button type="button" class="btn" data-open="' + esc(id) + '">Settings</button>');
      if (hasSet(id)) b.push('<button type="button" class="btn" data-svcset="' + esc(id) + '" aria-expanded="' + (S.svcSet === id) + '">' + (S.svcSet === id ? "Hide settings" : "Settings") + '</button>');
      if (acts.includes("logs")) b.push('<button type="button" class="btn" data-logrow="' + esc(id) + '" aria-expanded="' + (S.openLogs === id) + '">' + (S.openLogs === id ? "Hide logs" : "Logs") + '</button>');
      if (acts.includes("restart")) b.push('<button type="button" class="btn" data-restart="' + esc(id) + '"' + (restarting ? " disabled" : "") + '>Restart</button>');
      const hints = isObj(s.hints) ? Object.entries(s.hints).filter(([a, t]) => t && !acts.includes(a)) : [];
      const msg = S.svcMsg[id];
      let tr = '<tr data-s="' + esc(id) + '"><td class="name"><b>' + esc(s.name || id) + '</b><small>' + esc(s.note || "") + '</small>' +
        (msg ? '<div class="svc-msg' + (msg.bad ? " bad" : "") + '" role="status">' + esc(msg.t) + (msg.hint ? ' <span class="mono">' + esc(msg.hint) + '</span>' : "") + '</div>' : "") +
        hints.map(([a, t]) => '<div class="svc-msg"><span class="faint">' + esc(a === "logs" ? "Logs" : a === "restart" ? "Restart" : a) + ' here:</span> <span class="mono">' + esc(t) + '</span></div>').join("") + '</td>' +
        '<td><span class="pill ' + svcStateCls(state) + '">' + esc(state) + '</span></td><td class="mono">' + esc(s.detail || "—") + '</td>' +
        '<td class="num" data-l="Memory">' + esc(finite(s.memory) ? fmtB(s.memory) : "—") + '</td><td class="num" data-l="Up">' + esc(s.uptime || "—") + '</td>' +
        '<td class="acts-td"><div class="acts">' + b.join("") + '</div></td></tr>';
      if (S.svcSet === id && hasSet(id)) tr += '<tr class="setrow"><td colspan="6" data-slot="' + esc(id) + '"></td></tr>';
      if (S.openLogs === id) {
        const L = S.logs[id] || {loading: true};
        const body = L.loading ? "Loading…" : L.text || "";
        tr += '<tr class="logrow"><td colspan="6"><div class="panel-head" style="margin:0"><b style="font-size:13px">' + esc(s.name || id) + (L.source ? " · " + esc(L.source) : "") + '</b><span class="src">Addresses, names and keys are redacted, as in the key\'s own log.</span></div>' +
          (L.error ? '<div class="svc-msg bad" role="status">' + esc(L.error) + '</div>' + (L.hint ? '<p class="note">Read it on the host: <span class="mono">' + esc(L.hint) + '</span></p>' : "") : "") +
          (body || !L.error ? '<pre class="log" id="log-' + esc(id) + '" tabindex="0">' + esc(body || "No log lines.") + '</pre>' : "") + '</td></tr>';
      }
      return tr;
    }).join("") || '<tr><td colspan="6" class="muted">This key sent no service list.</td></tr>';
    const slot = S.svcSet && $('#svc-body [data-slot="' + CSS.escape(S.svcSet) + '"]');
    if (slot) slot.append(document.getElementById("svcset-" + S.svcSet));
  });
}
export function toggleSet(id) {
  S.svcSet = S.svcSet === id ? null : id;
  renderServices();
  if (S.svcSet) requestAnimationFrame(() => { const r = $('#svc-body [data-slot="' + CSS.escape(id) + '"]'); if (r) r.closest("tr").scrollIntoView({block: "nearest"}); });
}
export function toggleLogs(id) {
  if (S.openLogs === id) { S.openLogs = null; renderServices(); return; }
  needToken("Unlock and show logs", async () => {
    S.openLogs = id; S.logs[id] = {loading: true};
    renderServices();
    try {
      const out = await api("/api/logs?name=" + encodeURIComponent(id) + "&lines=200", {auth: true});
      S.logs[id] = out && out.ok === false && !out.text ? {error: out.error || out.note || "No log for this service here", hint: out.hint || "", source: out.source || ""} :
        {text: (out && out.text) || "", source: (out && out.source) || "", error: out && out.ok === false ? (out.error || out.note || "") : "", hint: (out && out.hint) || ""};
    } catch (e) {
      if (e.status === 401) { S.openLogs = null; renderServices(); throw e; }
      const b = e.body || {};
      S.logs[id] = {error: b.error || e.message, hint: b.hint || ""};
    }
    if (S.openLogs === id) {
      renderServices();
      requestAnimationFrame(() => { const p = document.getElementById("log-" + id); if (p) { p.scrollTop = p.scrollHeight; p.closest("tr").scrollIntoView({block: "nearest"}); } });
    }
  });
}
export function restartService(id) {
  if (S.busy || S.saving) { toast("The key is already restarting."); return; }
  if (S.up) { toast("Wait for the upload to finish first."); return; }
  needToken("Unlock and restart", async () => {
    let out;
    try {
      out = await api("/api/restart", {method: "POST", body: {service: id}});
    } catch (e) {
      if (e.status === 401) throw e;
      const b = e.body || {};
      S.svcMsg[id] = {bad: true, t: b.error || e.message, hint: b.hint || ""};
      toast((b.error || e.message) + (b.hint ? ". Run: " + b.hint : ""));
      render();
      return;
    }
    const r = isObj(out && out.restart) ? out.restart : out || {};
    if ((out && out.ok === false) || r.ok === false) {
      S.svcMsg[id] = {bad: true, t: r.message || r.error || (out && out.error) || "The restart was refused", hint: r.hint || (out && out.hint) || ""};
      toast(S.svcMsg[id].t + (S.svcMsg[id].hint ? ". Run: " + S.svcMsg[id].hint : ""));
      render();
      return;
    }
    delete S.svcMsg[id];
    if (r.scheduled === false) { S.svcMsg[id] = {t: r.message || "Saved", hint: restartRuns()}; toast(r.message || "Saved"); render(); return; }
    watchRestart([], "");
  });
}
export function renderProtect() {
  const s = st(), inst = s.instance || {}, c = core();
  const kv = [["State", inst.adopted ? "adopted" : "not adopted"], ["Console", inst.console || "—"], ["Connected", inst.connected ? "yes" : "no"],
    ["AI mode", inst.ai_mode || "—"], ["Firmware", inst.firmware || "—"], ["Device ID", inst.device_id || "—"]];
  $("#adoption").innerHTML = kv.map(([k, v]) => '<dt>' + k + '</dt><dd>' + esc(v) + '</dd>').join("");
  const ff = c && isObj(c.feature_flags) ? c.feature_flags : null, flags = ff && isObj(ff.flags) ? ff.flags : null;
  const note = $("#flags-note");
  if (!c) note.textContent = "The key core isn't reporting the flags it sent Protect.";
  else if (!flags) note.textContent = "Nothing sent yet: Protect hasn't asked this key for getInfo since it started.";
  else note.textContent = "From this key's last getInfo reply. Protect asks again each time the key connects.";
  $("#flags-at").textContent = flags && ff.at ? "sent " + clock(ff.at) + (ago(ff.at) ? " · " + ago(ff.at) : "") : "";
  const keys = flags ? Object.keys(flags).sort((a, b) => (FLAG_NAMES[a] || a).localeCompare(FLAG_NAMES[b] || b)) : [];
  $("#flags").innerHTML = keys.map((k) => {
    const v = flagValue(flags[k]);
    const val = typeof v === "boolean" ? onoff(v) : shortVal(isObj(v) ? JSON.stringify(v) : v);
    const dk = driftFor(k);
    const after = dk ? '<span class="after">key runs: ' + esc(typeof dk.now === "boolean" ? (dk.now ? "on" : "off") : dk.now ?? "something else") + '</span>' : "";
    return '<dt>' + esc(FLAG_NAMES[k] || k) + '<code>' + esc(k) + '</code></dt><dd>' + val + after + '</dd>';
  }).join("");
  const ps = c && isObj(c.protect_settings) ? c.protect_settings : null, pk = ps ? Object.keys(ps).sort() : [];
  const pn = $("#psettings-note");
  pn.hidden = !!pk.length;
  pn.textContent = !c ? "The key core isn't reporting them." : pk.length ? "" : "Protect hasn't sent them since the key started.";
  $("#psettings").innerHTML = pk.map((k) => {
    const v = ps[k];
    return '<dt>' + esc(PSET_NAMES[k] || k) + '<code>' + esc(k) + '</code></dt><dd>' + (typeof v === "boolean" ? onoff(v) : shortVal(isObj(v) || Array.isArray(v) ? JSON.stringify(v) : v)) + '</dd>';
  }).join("");
}
export function renderSysForm() {
  const ids = new Set(arr(st().services).map((r) => String(r.id || "")));
  const out = {core: "", database: ""};
  for (const s of arr(st().system)) out[s.service in out && ids.has(s.service) ? s.service : "core"] += fieldHTML(spec(s.key) || s);
  S.sysHTML = S.sysHTML || {};
  for (const [id, html] of Object.entries(out)) {
    if (html !== S.sysHTML[id]) { S.sysHTML[id] = html; keepFocus(() => { document.getElementById("svcset-" + id).innerHTML = html; }); }
  }
  marks();
}
export function orchSaved() { return isObj(st().orchestrator) ? st().orchestrator : {}; }
export function orchDirty() {
  const o = orchSaved(), c = S.orch;
  if (!c) return false;
  return ["endpoint", "ca"].some((k) => String(c[k] ?? "") !== String(o[k] ?? "")) || String(c.interval ?? "") !== String(o.interval ?? 30) || !!(c.report_key || c.control_key || c.clear_control_key);
}
export function orchErrors() {
  if (!orchDirty()) return [];
  const out = [], c = S.orch, n = Number(c.interval);
  if (String(c.interval) !== "" && (!Number.isInteger(n) || n < 1 || n > 86400)) out.push(["o-interval", "Report interval must be 1 to 86400 seconds"]);
  if (!String(c.endpoint || "").trim()) out.push(["o-endpoint", "The orchestrator endpoint is required"]);
  else if (!/^https?:\/\/\S+$/i.test(c.endpoint)) out.push(["o-endpoint", "The orchestrator endpoint must be an http(s) URL"]);
  return out;
}
export function renderOrch() {
  const o = orchSaved(), last = isObj(o.last) ? o.last : {};
  let line;
  if (!isObj(st().orchestrator)) line = '<span class="muted">This key sent no orchestrator status.</span>';
  else if (!o.endpoint) line = '<span>No orchestrator.json; the key doesn\'t report.</span>';
  else {
    const okish = last.last_status && Number(last.last_status) < 300 && !last.last_error;
    line = pillHTML(last.last_error ? "p-bad" : okish ? "p-ok" : "p-idle", last.last_error ? "failing" : okish ? "reporting" : "configured") +
      (last.last_status ? '<span>Last report <b>' + esc(last.last_status) + '</b>' + (last.last_attempt ? " at " + esc(clock(last.last_attempt)) + " (" + esc(ago(last.last_attempt)) + ")" : "") + '</span>' : '<span>No report sent yet</span>') +
      (last.last_error ? '<span class="notfound">' + esc(last.last_error) + '</span>' : "") + '<span>every <b>' + esc(o.interval || 30) + ' s</b></span>' +
      '<span>report key <b>' + (o.report_key_set ? "saved" : "not set") + '</b></span><span>control key <b>' + (o.control_key_set ? "saved" : "not set") + '</b></span>' +
      (o.error ? '<span class="notfound">' + esc(o.error) + '</span>' : "");
  }
  $("#orch-status").innerHTML = line;
  const c = S.orch;
  const setv = (id, v) => { const el = $(id); if (document.activeElement !== el) el.value = v; };
  setv("#o-endpoint", c ? c.endpoint ?? "" : o.endpoint || "");
  setv("#o-interval", c ? c.interval ?? "" : o.interval || 30);
  setv("#o-ca", c ? c.ca ?? "" : o.ca || "");
  if (!c) { setv("#o-report", ""); setv("#o-control", ""); }
  $("#o-report").placeholder = o.report_key_set ? "unchanged (saved)" : "diyo_<id>_<secret>";
  $("#o-control").placeholder = o.control_key_set ? "unchanged (saved)" : "optional";
  $("#o-report-help").textContent = o.report_key_set ? "Saved; type to replace it." : "Required.";
  $("#o-clearctl").checked = !!(c && c.clear_control_key);
  $("#o-clear").hidden = !o.endpoint || o.source === "environment";
  orchButtons();
}
export function orchButtons() {
  const errs = orchErrors(), dirty = orchDirty(), m = $("#o-msg");
  $("#o-save").disabled = !dirty || errs.length > 0;
  $("#o-undo").hidden = !dirty;
  for (const id of ["o-interval", "o-endpoint"]) $("#" + id).classList.toggle("bad", errs.some((e) => e[0] === id));
  if (errs.length || m.dataset.bad) { m.textContent = errs.length ? errs[0][1] : ""; m.className = "probe bad"; m.dataset.bad = errs.length ? "1" : ""; }
}
export function saveOrch(clear) {
  const c = S.orch, m = $("#o-msg");
  needToken("Unlock and save", async () => {
    try {
      if (clear) await api("/api/config/clear", {method: "POST", body: {}});
      else await api("/api/config", {method: "POST", body: {endpoint: c.endpoint ?? "", report_key: c.report_key || "", control_key: c.control_key || "", interval: c.interval, ca: c.ca ?? "", clear_control_key: !!c.clear_control_key}});
    } catch (e) {
      if (e.status === 401) throw e;
      m.className = "probe bad"; m.textContent = "Not saved: " + sentence(e.message);
      return;
    }
    undoOrch();
    m.className = "probe ok"; m.textContent = clear ? "Removed. The key stops reporting." : "Saved. The next report uses it.";
    await load();
  });
}
export function undoOrch() {
  S.orch = null;
  $("#o-report").value = ""; $("#o-control").value = "";
  renderOrch();
}
export function renderEnv() {
  const t = target(), pend = pendingKeys(), n = changes().length;
  $("#env-src").textContent = t.label || "";
  const rows = [
    ["Target", esc([t.label || t.kind || "unknown", t.instance ? "instance " + t.instance : ""].filter(Boolean).join(" · "))],
    ["File", '<span class="mono">' + esc(t.env_file || "—") + '</span>' + (t.error ? ' <span class="notfound">' + esc(t.error) + '</span>' : "")],
    ["Writable", t.env_writable ? "yes" : '<span style="color:var(--warn);font-weight:600">no' + (t.note ? ": " + esc(t.note) : "") + '</span>'],
    ["Apply", esc(auto() ? "By itself: the key saves your changes and restarts 10 seconds after the last one." : "Saved settings take effect " + takesEffect() + (restartRuns() ? ": " + restartRuns() : "") + ".")],
    ["Saved, waiting for restart", pend.length ? pend.map((p) => '<span class="mono" title="' + esc(keyLabel(p.key, p)) + '">' + esc(p.key) + '</span>').join(", ") +
      ' <button type="button" class="linkbtn" data-restart="core">Restart the key</button>' : "none"],
    ["Not applied yet", n ? plural(n, "change") + ", in the bar below" : "none"],
  ];
  $("#envinfo").innerHTML = rows.map(([k, v]) => '<dt>' + k + '</dt><dd>' + v + '</dd>').join("");
}

export const libWritable = () => !!(modelsObj() && lib().writable !== false);
