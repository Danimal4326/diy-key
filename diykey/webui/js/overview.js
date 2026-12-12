// SPDX-License-Identifier: AGPL-3.0-or-later
// The Overview page.
import {renderQueue, renderStages} from "./activity.js";
import {badRows, fixes} from "./board.js";
import {rowById, rows} from "./board-data.js";
import {rowOfJob} from "./models.js";
import {S} from "./state.js";
import {coreState, jobs, keyLabel, pendingKeys, st, takesEffect, target} from "./status.js";
import {$, arr, esc, finite, fmtB, isObj, pct, plural} from "./util.js";

// ---------- overview ----------
export function attentionItems() {
  if (Array.isArray(st().attention)) return st().attention.filter(isObj);
  // An older backend sends no list: build the same items from what it does send.
  const out = [];
  const cs = coreState();
  if (cs !== "running") out.push({id: "core", level: "bad", title: "The key core isn't reporting", detail: "Load results, workers and stage times stay blank until it reports again; Protect may still be sending tasks.", action: {kind: "restart", target: "core"}});
  for (const r of badRows()) for (const p of fixes(r)) out.push({id: "model-failed:" + r.id, level: "bad", title: r.n, detail: p.text, action: {kind: "feature", target: r.id}});
  const pend = pendingKeys();
  if (pend.length) out.push({id: "pending", level: "warn", title: "diykey.env differs from the running core",
    detail: plural(pend.length, "saved setting waits", "saved settings wait") + " " + takesEffect().replace(/^when /, "until ") + ": " + pend.map((p) => keyLabel(p.key, p)).join(", ") + ".", action: {kind: "restart", target: "core"}});
  return out;
}
export function attActs(i) {
  const a = isObj(i.action) ? i.action : {}, t = String(a.target || ""), id = String(i.id || "");
  const out = [];
  if (a.kind === "feature" && rowById(t)) out.push('<button type="button" class="btn" data-open="' + esc(t) + '">Open ' + esc(rowById(t).n) + '</button>');
  if (a.kind === "pending" || (a.kind === "restart" && /pending/.test(id))) out.push('<a class="btn" href="#env-file">See them</a>');
  if (a.kind === "restart" && /^core/.test(id)) out.push('<button type="button" class="btn" data-logs="core">Read its log</button>');
  if (a.kind === "restart" || a.kind === "pending") out.push('<button type="button" class="btn btn-primary" data-restart="' + esc(a.kind === "restart" && t ? t : "core") + '">Restart the key</button>');
  if (a.kind === "protect") out.push('<a class="btn" href="#protect">See what Protect has</a>');
  if (a.kind === "job") {
    const j = jobs().find((x) => x.id === t), r = j && rowOfJob(j);
    out.push(r ? '<button type="button" class="btn" data-open="' + esc(r.id) + '">Open ' + esc(r.n) + '</button>' : '<a class="btn" href="#features">See Features</a>');
  }
  return out.join("");
}
export function renderOverview() {
  const s = st();
  if (!S.status) {
    $("#health").innerHTML = '<div class="panel attn"><b>The key\'s status is unavailable</b><p class="note">' + esc(S.statusError || "No answer yet.") + ' The page tries again every 5 s.</p></div>';
    return;
  }
  const list = attentionItems();
  if (list.length) {
    $("#health").innerHTML = '<div class="panel attn' + (list.some((i) => i.level === "bad") ? " bad" : "") + '"><div class="panel-head"><h2>Needs attention</h2><span class="src">' + plural(list.length, "item") + '</span></div><ul class="att">' +
      list.map((i) => {
        const lv = i.level === "bad" ? "bad" : "warn";
        return '<li><span class="ic ' + lv + '" aria-hidden="true">' + (lv === "bad" ? "✕" : "!") + '</span><div><b>' + esc(i.title || i.id) + '</b>' +
          (i.detail ? '<p>' + esc(i.detail) + '</p>' : "") + '</div><div class="acts">' + attActs(i) + '</div></li>';
      }).join("") + '</ul></div>';
  } else $("#health").innerHTML = "";
  renderResources();
  const act = s.activity || {};
  const counters = arr(act.counters);
  $("#counters").innerHTML = counters.length ? counters.map((c) => '<li><span>' + esc(c.label || c.id) + '</span><span><b>' + esc(c.count ?? 0) + '</b>' +
    (c.failed ? ' <span class="bad">' + esc(c.failed) + ' failed</span>' : "") + '</span></li>').join("") : '<li><span class="muted">No counters from this key.</span></li>';
  renderQueue();
  renderStages(act);
}
export function renderResources() {
  const m = isObj(st().metrics) ? st().metrics : {}, unread = isObj(st().unread) ? st().unread : {};
  const cpu = m.cpu || {}, gpu = m.gpu || {}, npu = m.npu || {}, ram = m.ram || {}, sto = m.storage || {};
  const deg = (v) => finite(v) ? v + " °C" : "";
  const total = finite(ram.totalKilobytes) ? ram.totalKilobytes * 1024 : null;
  const used = total != null && finite(ram.usedFraction) ? total * ram.usedFraction : null;
  const stFrac = finite(sto.totalBytes) && sto.totalBytes ? sto.usedBytes / sto.totalBytes : null;
  const temp = finite(m.temperature) ? m.temperature : cpu.temperature;
  const rows = [
    ["CPU", finite(cpu.load) ? pct(cpu.load) : null, finite(cpu.load) ? cpu.load : null, deg(cpu.temperature) || (isObj(st().hardware) && isObj(st().hardware.cpu) ? st().hardware.cpu.detail || "" : ""), "cpu.load"],
    ["GPU", finite(gpu.load) ? pct(gpu.load) : null, finite(gpu.load) ? gpu.load : null, deg(gpu.temperature), "gpu.load"],
    ["NPU", finite(npu.load) ? pct(npu.load) : null, finite(npu.load) ? npu.load : null, npu.note || deg(npu.temperature), "npu.load"],
    ["Memory", used == null ? null : fmtB(used), finite(ram.usedFraction) ? ram.usedFraction * 100 : null, total == null ? "" : "of " + fmtB(total) + " · " + Math.round(ram.usedFraction * 100) + " %", "ram"],
    ["Storage", stFrac == null ? null : fmtB(sto.usedBytes), stFrac == null ? null : stFrac * 100, stFrac == null ? "" : "of " + fmtB(sto.totalBytes) + " · " + Math.round(stFrac * 100) + " %", "storage"],
    ["Temperature", finite(temp) ? temp + " °C" : null, null, "", "cpu.temperature"],
  ];
  $("#res").innerHTML = rows.map(([k, v, p, sub, key]) => {
    if (v != null) return '<div class="panel rc"><div class="k">' + k + '</div><div class="v" title="' + esc(v) + '">' + esc(v) + '</div>' +
      (p != null ? '<div class="meter' + (p > 75 ? " hi" : "") + '" aria-hidden="true"><span style="width:' + Math.max(0, Math.min(100, p)) + '%"></span></div>' : "") +
      '<div class="s">' + esc(sub) + '</div></div>';
    if (unread[key]) return "";
    return '<div class="panel rc"><div class="k">' + k + '</div><div class="v na">—</div></div>';
  }).join("");
}
