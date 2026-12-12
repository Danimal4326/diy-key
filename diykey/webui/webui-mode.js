// SPDX-License-Identifier: AGPL-3.0-or-later
// Light or dark before the first paint: the choice saved in this browser, else the system's.
(function () {
  var r = document.documentElement, m = "";
  try { m = localStorage.getItem("diykey-mode") || ""; } catch (e) { /* storage off */ }
  r.setAttribute("data-mode", m === "light" || m === "dark" ? m : (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
})();
