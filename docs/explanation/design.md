<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Web console design guide

How the web console should look and behave. The page is `diykey/webui/webui.html`, with its
styles in `webui.css` and its code in `js/`, one ES module per part of the page (`main.js` loads
the rest; `overview.js`, `activity.js`, `board.js`, `system.js`, ...). Read this before changing
the page, and run the checklist at the end before calling a change done.

The console keeps the v2 views, routes and data, and uses the v1 diy-key visual language: a dark
card console with underlined tabs, an indigo accent, a gradient `dk` mark and system UI fonts.

The short version: **cards for sections, one accent, state colours only for state.**

---

## 1. Rules

1. **A section is a card.** Panels use a `--panel` fill, a 1px `--line` border and a 12px radius.
   Do not put a second box around content that is already inside a panel.
2. **Show each status once.** If the header shows "Running", nothing else on the same screen
   repeats it. The header hides its status on System (the Services table has it), hides a problem
   pill on the page that lists that problem, and shows only problems on a phone.
3. **Accent means selection and action.** Indigo (`--accent`) is for the active tab, primary
   buttons, focus and selected controls. It is not a decorative fill.
4. **State colours mean state only.** Green = OK, amber = needs attention, red = failed or
   destructive. Everything else uses ink, muted or dim.
5. **Dark is the reference.** The dark palette is the v1 console. Light mode keeps the same
   cards, tabs and spacing with a light palette. The mode follows the system until the person
   picks one with the header's mode button; the choice stays in that browser.
6. **System fonts.** The UI uses the platform UI stack. Numbers, times, ids and table figures use
   the platform monospace stack. Bundled Geist and IBM Plex files remain available but are not
   the default face.
7. **Sentence case everywhere**, including table headers. No letter-spaced small caps except the
   metric labels, which are part of the v1 card style.
8. **Quiet destructive actions.** Delete / Dismiss are text buttons in `--muted` that turn red on
   hover.
9. **Controls never cover content.** Toolbars and filters sit above what they act on.
10. **Numbers use the data font** (`--font-data`, tabular figures): times, durations, sizes, ids,
    counts in tables.
11. **Human durations.** `1 min 20 s`, `45 s`, `2 min`, never `1.3333 min`. Use `fmtWait` (§7);
    under a minute, stage times keep milliseconds (`830 ms`, `2.15 s`).
12. **Nothing claims success early.** A change shows as applied only after the key reports it.
13. **Mobile is the same page, shorter labels.** Hide decoration, keep actions.

---

## 2. Theme: the v1 dark console

The dark palette comes from the v1 console: deep blue background, raised panels, indigo accent,
cyan for small technical tags. The light palette keeps the same structure with white panels and
the same indigo accent.

All colours come from CSS custom properties. **Never write a hex value in a component.** Use a
token.

| Token | Use for |
|---|---|
| `--bg`, `--bg-grad` | Page background and its radial gradient |
| `--panel`, `--panel-2` | Card fill and the recessed fill inside a card |
| `--surface`, `--surface-2` | Interactive surfaces, aliases of the panel colours |
| `--line`, `--line-strong` | Card and table dividers / input and button borders |
| `--ink`, `--fg`, `--muted`, `--dim` | Main text / main text alias / secondary text / faint text |
| `--accent`, `--accent-soft`, `--on-accent` | Active tab, primary button, focus and selection |
| `--good`, `--ok`, `--warn`, `--bad` (+ `-soft`) | State only |
| `--cyan` | The small technical tag and the second half of the `dk` gradient |
| `--bar-*` | The apply bar and toast |

The dark tokens use `#0a0e13` for the page, `#10161e` for panels, `#818cf8` for the accent and
`#e6edf5` for ink. The light tokens use `#f4f6fb` for the page, white for panels, `#4f46e5` for
the accent and `#1b2533` for ink. Contrast is checked in both modes.

The mode is set on `<html data-mode>` by `webui-mode.js`, loaded in `<head>` before the first
paint, so the page never flashes the wrong theme. The page has no inline script: the key's
Content-Security-Policy allows only scripts it serves.

---

## 3. Type and spacing

| Element | Size | Weight | Notes |
|---|---|---|---|
| Body | 14px, line-height 1.45 | 400 | `--font-ui`, system UI stack |
| Page title `h1` | 20px | 700 | letter-spacing -0.02em |
| Section heading `h2` | 13px | 600 | |
| Metric label `.rc .k` | 11px | 500 | `--muted`, uppercase, letter-spaced |
| Metric value `.rc .v` | 24px | 700 | `--font-ui`, tabular figures |
| Help text | 11px to 12px | 400 | `--muted` |
| Data (times, sizes, ids) | 11px to 12px | 400 | `--font-data`, `tabular-nums` |

Spacing steps: **4, 8, 12, 16, 28, 36 px**. 16px between cards, 12px between metric cards, 18px
between the tabs and the page. Pages have 120px bottom padding so the apply bar never covers the
last row.

Corners: `--r` is 10px in both modes. Panels use 12px, metric cards 11px, buttons and inputs 8px,
pills 999px.

---

## 4. Components

**Panel.** `--panel` fill, 1px `--line` border, 12px radius, 16px by 17px padding, 16px bottom
margin. The heading row (`.panel-head`: title left, source or link right) sits above the content.

**Header.** A gradient `dk` tile, the name and host, then status pills, the mode button and the
lock button. The header is not sticky. The tabs sit below it as underlined links.

**Tabs.** `nav.tabs` has a 1px bottom rule. The active tab uses ink text and a 2px accent
underline. Hover uses ink text and no fill.

**Metric card.** `.rc` is a 11px-radius panel with an uppercase label, a 24px value and a small
secondary line. A meter uses a 4px track on `--panel-2`.

**Buttons.** Default: `--panel-2`, `--line` border, 8px radius. Primary: `--accent` fill,
`--on-accent` text, one per screen (Restart the key, Apply now, Save). Quiet: no border,
`--muted` text. Danger: quiet until hover, then `--bad` on `--bad-soft`.

**Segmented control** (CPU / GPU / NPU, Local / Claude / ChatGPT / Other). `--panel-2` track; the
selected item is `--panel` with a hairline ring. A feature that fell back to another device shows
its choice in `--warn` on `--warn-soft`.

**Pill** (status). Rounded, 11px, 500, `--line` border, state text and soft fill. One per fact.

**Attention panel** (problems). One state-tinted card with a colored border and heading, not a
nested banner. Each item has an icon, a title, detail and action; rows are separated by a line
tinted with the state colour. Information notes are not banners: they are plain text with a 2px
`--line-strong` left border.

**Tables.** Sentence-case `th` on no fill, with a `--line` bottom rule. Rows use `--line-2`.

**Feature board.** A panel with a heading row, group labels and one row per feature. Rows are
separated by `--line-2`; the model, device segment and Settings button stay on the same line on a
wide screen and stack below the name on a narrow one.

**Settings under a feature.** Indented, with a 2px `--line` rule on the left instead of a box.

---

## 5. Pages

**Header.** Name and host on the left; status pills, the mode button and the lock button on the
right; the four tabs below. Below 640px the pills drop to their own row and only problems show.

**Overview.** A banner list only when something needs attention (red if anything failed, amber
otherwise), then CPU / memory / storage as v1 metric cards, then Last tagging task by stage on the
left, Queue and workers over Last 24 hours on the right.

**Activity.** The filter row above the task list; one row per task with its time, kind, camera
and duration.

**Features.** The summary line says only what needs doing and how many features are on. One row
per feature (switch, name, model, where it runs, Settings); a problem banner sits under its row;
settings open beneath the row. Models nothing uses follow as a list.

**System.** Section links, then Services (the one place that shows each service's state; a
service's settings drop down under its row), Protect link and Settings file as panels.

---

## 6. Writing

- Sentence case. Short labels: "On", "Running", "Not seen yet".
- Say what happened and what happens next: "Applied: Task workers: 4."
- Times: `12:00:04`. Relative times: "9 s ago", "3 h ago".
- No exclamation marks, no "Oops", no "Successfully".

---

## 7. Helpers

```js
// Human-readable wait: 45 s, 2 min, 1 min 20 s
const fmtWait = (s) => s < 60 ? s + " s" : (s % 60 ? Math.floor(s / 60) + " min " + (s % 60) + " s" : s / 60 + " min");
```

---

## 8. Breakpoints

| Width | Change |
|---|---|
| ≤ 860px | Overview and System go to one column |
| ≤ 820px | Feature rows stack: model and device under the name |
| ≤ 720px | The Services table becomes one block per service |
| ≤ 640px | Header pills on their own row, problems only; counters go to one column |

Check every change at 1280 × 800 and 375 × 812 in both light and dark mode.

---

## 9. Review checklist

Before a page change is done:

- [ ] Every section is a v1 card unless it is a table, a list or content inside a card.
- [ ] No status shown twice on one screen; no "all good" banner.
- [ ] No hex colours in components, only tokens. Works in light and dark mode.
- [ ] Small text keeps 4.5:1 contrast in both modes.
- [ ] Sentence case except the metric labels; no decorative letter-spaced caps.
- [ ] Numbers in the data font; durations through `fmtWait`.
- [ ] Phone: nothing truncated with "…" that matters, tabs reachable, one primary action.
- [ ] Success shown only after the key reports it.
