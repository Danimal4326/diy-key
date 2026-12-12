// SPDX-License-Identifier: AGPL-3.0-or-later
// The Activity page.
import {waiting} from "./apply.js";
import {cap} from "./board-data.js";
import {camName} from "./cameras.js";
import {FEED_GROUP, MODEL_TASKS, STAGES, TASK_NAMES} from "./data.js";
import {api} from "./http.js";
import {STEPS, jobName, jobState} from "./model-files.js";
import {S} from "./state.js";
import {core, jobs, st} from "./status.js";
import {$, arr, clock, esc, finite, firstLine, fmtDur, fmtMs, isObj, when} from "./util.js";

// ---------- activity ----------
export function jobFeed(j) {
  const state = jobState(j), started = j.started || j.created, fin = j.finished;
  const dur = state === "running" || state === "queued" ? state : (when(fin) && when(started) ? fmtDur((when(fin) - when(started)) / 1000) : "");
  const text = jobName(j) + (state === "running" ? " · " + (STEPS[j.step] || "starting").toLowerCase() + (finite(j.progress) ? ", " + Math.round(j.progress * 100) + " %" : "") :
    state === "done" ? " · added to the library" : state === "failed" ? " · " + (firstLine(j.error) || "failed") : state === "cancelled" ? " · cancelled" : " · waiting for the converter");
  return {at: fin || started, kind: "convertModel", cap: "model", ok: state !== "failed", detail: text, dur};
}
// A filter's own list from the whole task file; the status carries only the newest few.
export function feedQuery(f) {
  if (f === "failed") return "failed=1";
  if (f === "model") return "kinds=" + MODEL_TASKS.join(",");
  return "caps=" + Object.keys(FEED_GROUP).filter((c) => FEED_GROUP[c] === f).join(",");
}
export async function loadFeed() {
  const f = S.feedFilter;
  if (f === "all" || S.feedBusy) return;
  S.feedBusy = true;
  try {
    const out = await api("/api/activity?limit=40&" + feedQuery(f), {timeout: 8000, auth: true});
    if (S.feedFilter === f) { S.feed = {f, events: arr(out && out.events)}; renderActivity(); }
  } catch (e) { /* the status list still shows the newest */ }
  S.feedBusy = false;
}
export function feedItems() {
  const own = S.feedFilter !== "all" && S.feed && S.feed.f === S.feedFilter;
  const ev = arr(own ? S.feed.events : (st().activity || {}).events).map((e) => ({...e, cap: MODEL_TASKS.includes(e.kind) ? "model" : e.cap}));
  const js = jobs().map(jobFeed).filter((x) => x.at);
  return ev.concat(js).sort((a, b) => (when(b.at) || 0) - (when(a.at) || 0));
}
export function feedLi(e) {
  const fail = e.ok === false;
  const key = (e.at || "") + "|" + (e.kind || "") + "|" + (e.detail || "");
  const fresh = S.seenFeed && !S.seenFeed.has(key);
  const dur = e.dur != null ? e.dur : fmtMs(e.total_ms);
  return '<li' + (fresh ? ' class="new"' : "") + '><span class="t">' + esc(clock(e.at)) + '</span><span class="task" title="' + esc(e.kind || "") + '">' + esc(TASK_NAMES[e.kind] || e.kind || "Task") + '</span><span class="what">' +
    (e.camera ? '<span class="fcam">' + esc(camName(e.camera)) + ' · </span>' : "") + '<span' + (fail ? ' class="bad"' : "") + '>' + esc(e.detail || "—") + '</span></span><span class="dur">' +
    esc(dur) + (fail ? ' · <span class="bad">failed</span>' : "") + '</span></li>';
}
export function markFeedSeen() { S.seenFeed = new Set(feedItems().map((e) => (e.at || "") + "|" + (e.kind || "") + "|" + (e.detail || ""))); }
export function renderActivity() {
  const all = feedItems();
  const list = all.filter((i) => S.feedFilter === "all" || (S.feedFilter === "failed" ? i.ok === false : FEED_GROUP[i.cap] === S.feedFilter));
  const waiting = S.feedFilter !== "all" && !(S.feed && S.feed.f === S.feedFilter);
  $("#feed").innerHTML = list.slice(0, 40).map(feedLi).join("") ||
    '<li><span class="t">—</span><span class="task"></span><span class="what faint">' + (waiting ? "Looking…" : S.feedFilter !== "all" ? "No tasks of this kind recorded" : "No tasks recorded yet") + '</span><span></span></li>';
  $("#feed-src").textContent = list.length ? "newest " + Math.min(list.length, 40) : "";
}
export function renderQueue() {
  const s = st(), c = core();
  const q = isObj(s.queues) ? s.queues : {}, a = isObj(q.all) ? q.all : null;
  const workers = c && finite(c.workers) ? Number(c.workers) : null, running = a ? Number(a.running || 0) : null;
  $("#q-wait").textContent = a ? String(a.queued ?? 0) : "—";
  $("#q-busy").textContent = running == null ? "—" : running + (workers ? " of " + workers : "");
  $("#q-fast").textContent = c && c.fast_lane != null ? String(c.fast_lane) : "—";
  $("#q-bar-wrap").hidden = !workers;
  $("#q-bar").style.width = workers ? Math.min(100, 100 * (running || 0) / workers) + "%" : "0";
  $("#q-src").textContent = c ? "from the key core" : "";
  const qn = $("#q-note");
  qn.hidden = !!c; qn.textContent = c ? "" : "The key core isn't reporting workers or on-demand summaries.";
  const names = Object.keys(q).sort((x, y) => x === "all" ? -1 : y === "all" ? 1 : x.localeCompare(y));
  $("#queues").innerHTML = names.length ? names.map((n) => {
    const r = isObj(q[n]) ? q[n] : {};
    return '<tr><td>' + esc(n === "all" ? "All queues" : n) + '</td>' + ["queued", "running", "completed", "failed", "dropped"].map((k) => '<td class="num">' + esc(r[k] ?? 0) + '</td>').join("") + '</tr>';
  }).join("") : '<tr><td colspan="6" class="muted">No queue data</td></tr>';
}
export function renderStages(act) {
  const c = core(), stg = c && isObj(c.stages) ? c.stages : null;
  const row = (label, last, avg, cls) => '<span class="st' + cls + '" role="cell">' + esc(label) + '</span><span class="v' + cls + '" role="cell">' + esc(fmtMs(last)) +
    '</span><span class="v avg' + cls + '" role="cell">' + esc(fmtMs(avg)) + '</span>';
  const note = $("#stages-note");
  if (stg && arr(stg.rows).length) {
    const wait = stg.wait_ms || {}, total = stg.total_ms || {};
    $("#stages").innerHTML = '<span class="hd" role="columnheader">Stage</span><span class="hd" role="columnheader">Last</span><span class="hd" role="columnheader" title="Average of the last ' +
      esc(stg.count) + ' tagging tasks">Avg ' + esc(stg.count ?? "") + '</span>' +
      arr(stg.rows).map((r) => row(STAGES[r.name] || r.name, r.last_ms, r.avg_ms, "")).join("") +
      row("Waited in queue", wait.last, wait.avg, " sep") + row("Total", total.last, total.avg, " tot");
    $("#stages-title").textContent = "Last tagging task, by stage";
    $("#stages-src").textContent = "at " + clock(stg.at) + " · average of the last " + (stg.count ?? "");
    note.hidden = true;
    return;
  }
  $("#stages-title").textContent = "Task stages";
  $("#stages-src").textContent = "average of recorded events";
  note.hidden = false;
  note.textContent = c ? "No tagging task since the key started. Below: averages of recorded events." : "The key core isn't reporting stage times. Below: averages of recorded events.";
  const avgs = isObj(act.stages) ? act.stages : {};
  const names = Object.keys(avgs);
  $("#stages").innerHTML = names.length ? '<span class="hd" role="columnheader">Stage</span><span class="hd" role="columnheader">Last</span><span class="hd" role="columnheader">Average</span>' +
    names.map((n) => row(STAGES[n] || n, null, avgs[n], "")).join("") : '<span class="st faint">No stage data</span>';
}
