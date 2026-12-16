// SPDX-License-Identifier: AGPL-3.0-or-later
// AI services for AI Summary: connecting them and choosing cameras.
import {cap, rowById, rowOn, sentence} from "./board-data.js";
import {camName, cameras, camsHTML} from "./cameras.js";
import {api, HttpError} from "./http.js";
import {render} from "./main.js";
import {fieldFocus, toast} from "./render.js";
import {S} from "./state.js";
import {curVal, saved, st} from "./status.js";
import {needToken} from "./unlock.js";
import {$, $$, arr, esc, isObj, plural, when} from "./util.js";

// ---------- AI services for AI Summary ----------
// Saved at once through /api/cloud; nothing here is in diykey.env or needs a restart.
export const CLOUDS = {claude: "Claude", chatgpt: "ChatGPT", other: "Other"};
export const cloud = () => isObj(st().cloud) ? st().cloud : null;
export const svcRow = (n) => (cloud() && isObj(cloud()[n])) ? cloud()[n] : {};
export const svcNow = () => (cloud() && CLOUDS[cloud().service]) ? cloud().service : "";
export const svcShown = () => S.cl.view || svcNow();
export const companyOf = (n) => svcRow(n).company || "that service";
export const svcName = (n) => n === "other" ? companyOf(n) : CLOUDS[n] || "The local model";
export const svcCams = (n) => arr(svcRow(n).cameras);
export const noLocal = () => saved("DIYKEY_VLM") === "cloud";
export const vlmOn = () => { const r = rowById("vlm"); return !!r && rowOn(r, saved); };
// One write at a time, each from the answer of the one before: a camera must never be allowed from an old list.
export function cloudDo(label, fn) {
  if (S.busy) { toast("The key is restarting. Try again when it's back."); return; }
  needToken(label, () => {
    const run = S.cl.queue.catch(() => {}).then(async () => {
      S.cl.n++;
      try { await fn(); } finally { S.cl.n++; render(); }
    });
    S.cl.queue = run;
    return run;
  });
}
export async function cloudPost(path, body) {
  try {
    const out = await api("/api/cloud" + path, {method: "POST", body});
    if (isObj(out && out.cloud)) st().cloud = out.cloud;
    return out || {};
  } catch (e) {
    if (e.body && isObj(e.body.cloud)) st().cloud = e.body.cloud;
    if (e.status !== 401) e.message = sentence(e.status ? e.message : "the key didn't answer");
    throw e;
  }
}
export function cloudSay(svc, cls, t) { S.cl.msg = t ? {svc, cls, t} : null; render(); }
export const whoSends = (n) => { const c = svcCams(n); return c.length === 1 ? camName(c[0]) : plural(c.length, "camera"); };
export function useService(n, quiet) {
  const was = svcNow();
  if (n && !svcRow(n).connected) { openCloud(n); return; }
  S.cl.view = ""; S.cl.edit = ""; S.cl.msg = null;
  if (n === was) { render(); return; }
  cloudDo("Unlock and switch", async () => {
    await cloudPost("", {service: n});
    const text = !n ? "AI Summary uses the local model. Nothing is sent out." : "AI Summary uses " + svcName(n) + ". " + (svcCams(n).length ? "Pictures from " + whoSends(n) + " go to " + companyOf(n) + "." : "Nothing is sent until you choose cameras.");
    toast(text, "Undo", () => useService(was));
  });
}
export function openCloud(n, sel) {
  S.cl.view = n; S.cl.msg = null; S.open.add("vlm");
  S.cl.url = ""; S.cl.alt = false;
  render();
  requestAnimationFrame(() => {
    const box = $("#row-vlm .cloud"), f = box && (box.querySelector(sel || "[data-cf], [data-cstart]") || box.querySelector("button"));
    if (!box) return;
    box.scrollIntoView({block: "center"});
    if (f && !$("#unlock").open) f.focus({preventScroll: true});
  });
}
export async function listModels(n) {
  const out = await cloudPost("/models", {service: n});
  return S.cl.models[n] = {list: arr(out.models).filter((m) => isObj(m) && m.id)};
}
export function loadCloudModels(n) {
  cloudDo("Unlock and list models", async () => {
    S.cl.models[n] = {busy: true}; render();
    try { await listModels(n); } catch (e) { S.cl.models[n] = {err: e.message}; if (e.status === 401) throw e; }
  });
}
export function setCloudModel(n, model) {
  const was = svcRow(n).model;
  if (!model || model === was) return;
  cloudDo("Unlock and change it", async () => { await cloudPost("", {[n]: {model}}); toast("AI Summary asks " + svcName(n) + " for " + cloudModelName(n) + ".", "Undo", () => setCloudModel(n, was)); });
}
// Until a service lists its models, its usual ids still read as names ("claude-opus-5-5" is "Claude Opus 5.5").
export function modelTitle(id) {
  const c = /^claude-([a-z]+)-(\d+)(?:-(\d+))?$/.exec(id), g = /^gpt-([\d.]+)(?:-(.+))?$/.exec(id);
  if (c) return "Claude " + cap(c[1]) + " " + c[2] + (c[3] ? "." + c[3] : "");
  if (g) return "GPT-" + g[1] + (g[2] ? " " + g[2].split("-").map(cap).join(" ") : "");
  return id;
}
export function cloudModelName(n) { const m = arr((S.cl.models[n] || {}).list).find((x) => x.id === svcRow(n).model); return (m && m.name) || (svcRow(n).model ? modelTitle(svcRow(n).model) : "No model set"); }
export function setCloudCam(n, id, on) {
  cloudDo("Unlock and change cameras", async () => {
    const now = svcCams(n);
    if (now.includes(id) === on) return;
    await cloudPost("", {[n]: {cameras: on ? now.concat(id) : now.filter((x) => x !== id)}});
    const live = svcNow() === n && vlmOn();
    toast(!on ? camName(id) + " no longer sends pictures to " + companyOf(n) + "." : live ? "Pictures from " + camName(id) + " now go to " + companyOf(n) + "." :
      "Pictures from " + camName(id) + " go to " + companyOf(n) + " once AI Summary uses it.", "Undo", () => setCloudCam(n, id, !on));
  });
}
// Take what was typed and empty the fields, so a key or sign-in address is nowhere in the page afterwards.
export function takeFields() {
  const out = {};
  if (fieldFocus(".cform")) document.activeElement.blur(); // a focused field holds back the redraw
  for (const el of $$("#row-vlm [data-cf]")) { out[el.dataset.cf] = el.value.trim(); el.value = el.type === "password" || el.dataset.cf === "address" ? "" : el.value; }
  return out;
}
export async function connected(n) {
  S.cl.edit = ""; S.cl.url = ""; S.cl.alt = false; S.cl.another = false; S.cl.okAt = new Date().toISOString();
  if (svcNow() !== n) await cloudPost("", {service: n});
  S.cl.view = "";
  cloudSay(n, "ok", "Connected." + (vlmOn() ? "" : " Turn AI Summary on to use it."));
}
export function cloudConnect(how) {
  const f = takeFields(), n = how === "other" ? "other" : how === "claude-key" ? "claude" : "chatgpt", had = !!svcRow(n).connected;
  if (how === "finish" ? !f.address : how === "other" ? !f.url : !f.key) { cloudSay(n, "bad", how === "finish" ? "Paste the address first." : how === "other" ? "Enter the address first." : "Paste the key first."); return; }
  cloudDo("Unlock and connect", async () => {
    cloudSay(n, "", "Connecting…");
    try {
      if (how === "finish") await cloudPost("/chatgpt/finish", {address: f.address});
      else if (how === "other") {
        await cloudPost("", {other: {url: f.url, ...(f.key ? {api_key: f.key} : {}), model: f.model}});
        const list = (await listModels(n)).list;
        if (!f.model && list[0]) await cloudPost("", {other: {model: list[0].id}});
        if (!svcRow(n).model) throw new HttpError("It listed no models. Enter a model name.", 0);
      } else {
        await cloudPost("", {[n]: {api_key: f.key}});
        // A key that doesn't work must not leave the service looking connected.
        try { await listModels(n); } catch (e) { if (!had) await cloudPost("", {[n]: {api_key: ""}}); throw e; }
      }
      await connected(n);
      const said = $('#row-vlm [data-fk="cmsg"]'); // not a camera button: another Enter would allow it
      if (said) said.focus({preventScroll: true});
    } catch (e) {
      if (e.status === 401) { S.cl.msg = null; throw e; }
      cloudSay(n, "bad", "Not connected: " + e.message + (how === "other" && svcRow(n).connected && svcNow() !== n ? " If the model name is right, choose Other again to use it anyway." : ""));
      const again = $("#row-vlm [data-cf]");
      if (again) again.focus({preventScroll: true});
    }
  });
}
export function cloudStart() {
  // Opened on the click itself: after a request the browser would block it.
  const w = S.token ? window.open("", "_blank") : null;
  if (w) w.opener = null;
  cloudDo("Unlock and continue", async () => {
    try {
      const out = await cloudPost("/chatgpt/start", {another: S.cl.another});
      if (!/^https:\/\//.test(out.url || "")) throw new HttpError("The key got no sign-in address.", 0);
      S.cl.url = out.url; S.cl.msg = null;
      if (w) w.location.replace(out.url);
    } catch (e) { if (w) w.close(); if (e.status === 401) throw e; cloudSay("chatgpt", "bad", e.message); }
  });
}
export function cloudForget(n, what) {
  cloudDo("Unlock and disconnect", async () => {
    let sure = true;
    if (what === "signin") sure = (await cloudPost("/chatgpt/signout", {})).confirmed !== false;
    else await cloudPost("", {[n]: n === "other" ? {url: "", model: "", api_key: "", cameras: []} : {api_key: ""}});
    // Connecting again later starts with no camera allowed.
    if (!svcRow(n).connected) await cloudPost("", {...(svcNow() === n ? {service: ""} : {}), [n]: {cameras: []}});
    S.cl.msg = null; S.cl.view = svcRow(n).connected ? S.cl.view : n;
    toast(sure ? (what === "signin" ? "Signed out of ChatGPT." : "Removed from this key.") : "Signed out here, but OpenAI didn't confirm it. Also disconnect diy-key in ChatGPT's settings.");
  });
}
export function cloudProblem() {
  const n = svcNow(), s = cloud() && isObj(cloud().status) ? cloud().status : {}, at = when(s.last_error_at);
  if (!n || !s.last_error || s.service !== n || at == null || at <= (when(s.last_ok) ?? 0) || at <= (when(S.cl.okAt) ?? 0)) return null;
  const fill = noLocal() ? " Those events get no summary." : " The local model is filling in.";
  if (/picture limit/.test(s.last_error)) return s.sent < cloud().daily_max ? null : {text: "Today's limit of " + cloud().daily_max + " pictures is reached." + fill, cloud: "limit", label: "Change the limit", level: noLocal() ? "bad" : "warn"};
  const signed = n === "chatgpt" && !svcRow(n).key_set, auth = /sign.?in|api key/i.test(s.last_error);
  return {text: svcName(n) + " isn't answering: " + (auth ? signed ? "you need to sign in again" : "it refused the API key" : String(s.last_error).replace(/\.$/, "")) + "." + fill, cloud: auth ? "auth" : "", label: signed ? "Sign in again" : "Replace the key",
    level: noLocal() ? "bad" : "warn"};
}
export function cloudLine() {
  const n = svcNow(), r = rowById("vlm");
  if (!n || !(rowOn(r, saved) || rowOn(r, curVal))) return "";
  const c = svcCams(n).length, text = c ? "Pictures from " + plural(c, "camera") + " go to " + companyOf(n) + ". " + (noLocal() ? "Other cameras get no summary." : "Other cameras use the local model.") :
    "Nothing is sent yet. Choose cameras in Settings." + (noLocal() ? " Until then no camera gets a summary." : "");
  return '<div class="prob ' + (c ? "wait" : "calmly") + '" data-leaves="' + c + '"><p>' + esc(text) + '</p></div>';
}
export function svcHTML() {
  const now = svcNow();
  return '<div class="dev svcs" role="group" aria-label="AI Summary is written by">' + [["", "Local"]].concat(Object.entries(CLOUDS)).map(([n, label]) =>
    '<button type="button" data-fk="svc-' + n + '" data-svc="' + n + '" aria-pressed="' + (n === now) + '"' + (n && S.cl.view === n && n !== now ? ' class="setup"' : "") + (n && !svcRow(n).connected ? ' title="Set up ' + label + '"' : "") + '>' + label + '</button>').join("") + '</div>';
}
export const cfield = (f, label, o) => '<label class="cf">' + esc(label) + '<input class="txt" type="' + (f === "key" ? "password" : "text") + '" data-fk="cf-' + f + '" data-cf="' + f + '" value="' + esc((o || {}).value || "") + '" placeholder="' + esc((o || {}).ph || "") + '" autocomplete="off" spellcheck="false"></label>';
export const cbtn = (attr, label, go) => '<button type="button" class="' + (go ? "btn btn-primary" : "btn") + '" data-fk="cb-' + esc(attr.replace(/[^\w-]/g, "")) + '" ' + attr + '>' + esc(label) + '</button>';
export function connectHTML(n) {
  const x = svcRow(n), editing = !x.connected || S.cl.edit === n, acts = (h) => '<div class="row-acts">' + h + '</div>';
  const cancel = x.connected ? cbtn('data-cedit=""', "Cancel") : "";
  if (n === "claude") return editing ? cfield("key", "Claude API key", {ph: "sk-ant-…"}) + acts(cbtn('data-cgo="claude-key"', "Connect", true) + cancel + '<a href="https://platform.claude.com/keys/api-keys" target="_blank" rel="noopener noreferrer">Get a key</a>') + '<small>Anthropic bills the key\'s account for each answer.</small>' :
    '<p>Connected with an API key.</p>' + acts(cbtn('data-cedit="claude"', "Replace the key") + cbtn('data-cforget="claude|key"', "Disconnect"));
  if (n === "other") return editing ? cfield("url", "Address", {value: x.url, ph: "https://ai.example/v1"}) + cfield("key", "API key", {ph: x.key_set ? "Saved. Type to replace it" : "Leave empty if it has none"}) + cfield("model", "Model", {value: x.model, ph: "Leave empty to use its first one"}) +
    acts(cbtn('data-cgo="other"', "Connect", true) + cancel) + '<small>Any OpenAI-compatible service. A new address starts with no camera allowed and no key.</small>' :
    '<p>Connected to ' + esc(x.company) + '.</p>' + acts(cbtn('data-cedit="other"', "Change") + cbtn('data-cforget="other|key"', "Disconnect"));
  if (!editing) return '<p>' + esc(x.signed_in ? "Signed in" + (x.email ? " as " + x.email : "") + "." : "Connected with an API key.") + '</p>' + acts(x.signed_in ? cbtn('data-cforget="chatgpt|signin"', "Sign out") + cbtn("data-canother", "Use another account") :
    cbtn('data-cedit="chatgpt"', "Replace the key") + cbtn('data-cforget="chatgpt|key"', "Disconnect")) + (x.signed_in && x.key_set ? acts('<span>An API key is saved too.</span>' + cbtn('data-cforget="chatgpt|key"', "Remove the key")) : "");
  if (S.cl.alt) return cfield("key", "OpenAI API key", {ph: "sk-…"}) + acts(cbtn('data-cgo="chatgpt-key"', "Connect", true) + cancel + '<button type="button" class="link" data-fk="calt" data-calt="0">Sign in with ChatGPT instead</button>') + '<small>OpenAI bills the key\'s account for each answer.</small>';
  return '<ol><li>ChatGPT opens in a new tab. Sign in there and allow diy-key.</li><li>That tab then says it can\'t connect. That\'s expected. Copy the whole address from its address bar; it starts with <span class="mono">http://127.0.0.1:1455</span>.</li><li>Come back here and paste it.</li></ol>' +
    (S.cl.url ? cfield("address", "Address from the other tab", {ph: "http://127.0.0.1:1455/auth/callback?…"}) + acts(cbtn('data-cgo="finish"', "Finish", true) + '<a href="' + esc(S.cl.url) + '" target="_blank" rel="noopener noreferrer">Open ChatGPT again</a>' + cancel) :
      acts(cbtn("data-cstart", "Continue with ChatGPT", true) + cancel + '<button type="button" class="link" data-fk="calt" data-calt="1">Use an API key instead</button>'));
}
export function cloudHTML() {
  const n = svcShown();
  if (!cloud() || !n) return "";
  const x = svcRow(n), m = S.cl.msg && S.cl.msg.svc === n ? S.cl.msg : null, s = isObj(cloud().status) ? cloud().status : {};
  return '<div class="cloud f wide"><h4>' + esc(n === "other" ? "Another AI service" : CLOUDS[n]) + '</h4><div class="cform">' + connectHTML(n) + (m ? '<p class="probe ' + m.cls + '" role="status" tabindex="-1" data-fk="cmsg">' + esc(m.t) + '</p>' : "") + '</div>' +
    (x.connected ? '<b>Cameras that may send pictures to ' + esc(x.company) + '</b><small>Each question goes out with one picture, never video or sound. Cameras you leave off send nothing.</small>' + camsHTML("cloud:" + n, svcCams(n), "Cameras that may send pictures to " + x.company) +
      '<label class="cday">Pictures a day, at most<input class="txt" type="number" min="1" data-fk="cday" data-cday value="' + esc(cloud().daily_max) + '"></label><small>' + esc((s.sent || 0) + " of " + cloud().daily_max + " sent today.") + '</small>' : "") + '</div><h4 class="sub">Local model</h4>';
}
export function cloudMenu(n) {
  const c = S.cl.models[n] || {}, now = svcRow(n).model, list = arr(c.list), pick = (id, name, sub) => '<div class="opt"><button type="button" class="pick" data-fk="cm-' + esc(id) + '" data-cmodel="' + esc(id) + '" aria-pressed="' + (id === now) + '" title="' + esc(id) + '"><span class="tick" aria-hidden="true">' + (id === now ? "✓" : "") + '</span><span>' + esc(name) + '</span>' + (sub ? '<small>' + esc(sub) + '</small>' : "") + '</button></div>';
  return '<h4>' + esc(svcName(n)) + '</h4>' + list.map((m) => pick(m.id, m.name || m.id, "")).join("") + (now && !list.some((m) => m.id === now) ? pick(now, now, c.list ? "Not in its list" : "") : "") +
    (c.busy ? '<p class="mnote">Asking ' + esc(svcName(n)) + ' for its models…</p>' : c.err ? '<p class="mnote">' + esc("It didn't list its models: " + c.err) + '</p>' : "") +
    (S.own ? '<div class="own"><label>Model name<input class="txt" type="text" data-fk="own-cloud" data-cown value="' + esc(now) + '" spellcheck="false"></label></div>' : '<button type="button" class="up" data-fk="o-vlm" data-ownopen="vlm">Type another name</button>');
}
