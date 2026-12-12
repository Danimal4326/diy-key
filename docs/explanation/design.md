<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Web console design guide

How the web console should look and behave. The page is `diykey/webui/webui.html`, with its
styles in `webui.css` and its code in `js/`, one ES module per part of the page (`main.js` loads
the rest; `overview.js`, `activity.js`, `board.js`, `system.js`, ...). Read this before changing
the page, and run the checklist at the end before calling a change done.

The short version: **quiet, flat, one thing per job.** Lines and spacing separate content, not
boxes. Colour means state, not decoration.

---

## 1. Rules

1. **No card for every section.** A section is a heading plus a 1px top border (`--line`).
   Only things you **click** look like cards or buttons. Read-only groups never get a box.
2. **Show each status once.** If the header shows "Running", nothing else on the same screen
   repeats it. The header hides its status on System (the Services table has it), hides a
   problem pill on the page that lists that problem, and shows only problems on a phone.
3. **Alerts only when something needs action.** When everything is fine, show nothing. A problem
   shows one banner that says what happened and what to do, with the button for it. No
   permanent "all good" notes.
4. **Colour is for state only.** Green = OK, amber = needs attention soon, red = failed or
   destructive. Everything else is grey (light) or Paper ink (dark). The accent is for selection
   and focus.
5. **Light highlights.** Selected = thin border + `--accent-soft` or `--surface` fill. Never a
   thick stripe, a solid black row, or a drop shadow.
6. **Sentence case everywhere**, including table headers. No letter-spaced small caps.
7. **Quiet destructive actions.** Delete / Dismiss are text buttons in `--muted` that turn red on
   hover.
8. **Controls never cover content.** Toolbars and filters sit above what they act on.
9. **Numbers use the data font** (`--font-data`, tabular figures): times, durations, sizes, ids,
   counts in tables.
10. **Human durations.** `1 min 20 s`, `45 s`, `2 min`, never `1.3333 min`. Use `fmtWait` (§7);
    under a minute, stage times keep milliseconds (`830 ms`, `2.15 s`).
11. **Nothing claims success early.** A change shows as applied only after the key reports it.
12. **Mobile is the same page, shorter labels.** Hide decoration, keep actions.

---

## 2. Theme: Geist + Paper

Light mode uses **Geist** (neutral black and white, 6px corners). Dark mode uses **Paper**
(Flexoki ink-on-paper colours, IBM Plex fonts, 3px corners). The mode follows the system until
the person picks one with the header's mode button; the choice stays in that browser.

All colours come from CSS custom properties on `:root` and `:root[data-mode="dark"]`. **Never
write a hex value in a component.** Use a token.

| Token | Use for |
|---|---|
| `--bg` | Page background |
| `--surface` | Buttons, inputs, menus, dialogs |
| `--surface-2` | Hover fill, segmented-control track, table header |
| `--line` / `--line-strong` | Section dividers / input and button borders |
| `--fg` / `--muted` / `--faint` | Main text / secondary text and labels / borders and disabled |
| `--accent`, `--accent-soft`, `--on-accent` | Selection, focus, the one primary button |
| `--good`, `--warn`, `--bad` (+ `-soft`) | State only: text in the strong colour, fill in the soft one |
| `--bar-*` | The inverted apply bar and toast |

Small text must keep 4.5:1 contrast on every fill it sits on (the browser check measures it).
The dark `--muted #91908a`, `--accent #6199c8` and `--bad #de6f64` meet that on every Paper
surface and its `-soft` tint; `--faint` is never used for readable text.

Fonts (Geist, Geist Mono, IBM Plex Sans, IBM Plex Mono; SIL Open Font License) are bundled in
`diykey/webui/fonts/` and served by the key at `/fonts/`. Never load fonts or anything
else from the internet: the key runs on the LAN.

The mode is set on `<html data-mode>` by `webui-mode.js`, loaded in `<head>` before the first
paint, so the page never flashes the wrong theme. The page has no inline script: the key's
Content-Security-Policy allows only scripts it serves.

---

## 3. Type and spacing

| Element | Size | Weight | Notes |
|---|---|---|---|
| Body | 15px, line-height 1.5 | 400 | `--font-ui` |
| Page title `h1` | 1.45rem | 600 | letter-spacing −0.01em |
| Section heading `h2` | 1.05rem | 600 | |
| Label, group name, table header | .8rem | 500 | `--muted`, sentence case |
| Help text | .8 to .84rem | 400 | `--muted` |
| Data (times, sizes, ids) | .84rem | 400 | `--font-data`, `tabular-nums` |

Spacing steps: **4, 8, 12, 16, 28, 36 px**. 16px between items in a section, 28px between
sections, 36px between columns. Pages have 120px bottom padding so the apply bar never covers
the last row.

Corners: `--r` (6px light / 3px dark) for buttons, inputs and banners, 999px for pills.

---

## 4. Components

**Section.** Heading row (`.panel-head`: title left, source or link right) over content, with a
1px `--line` top border. No background, no side borders.

**Buttons.** Default: `--surface`, `--line-strong` border, `--r` corners. Primary: `--accent` fill,
`--on-accent` text, **one per screen** (Restart the key, Apply now, Save). Quiet: no border,
`--muted` text. Danger: quiet until hover, then `--bad` on `--bad-soft`.

**Segmented control** (CPU / GPU / NPU, Local / Claude / ChatGPT / Other). `--surface-2` track;
the selected item is `--surface` with a hairline ring. A feature that fell back to another device
shows its choice in `--warn` on `--warn-soft`.

**Pill** (status). Rounded, .78rem, 600, soft fill and strong text of its state colour. One per
fact.

**Banner** (problems). Only for something that needs action: one line saying what happened and
what to do, and the button for it, on the soft fill of its state with a faint border of the same
colour. Information notes are not banners: they are plain text with a 2px `--line-strong` left
border.

**Tables.** Sentence-case `th` on `--surface-2`. Rows separated by `--line`.

**Lists of rows** (cameras, activity, models nothing uses). Rows separated by a 1px border, no
box around the list. Row actions on the right.

**Settings under a feature.** Indented, with a 2px `--line` rule on the left instead of a box.

---

## 5. Pages

**Header.** Name and host on the left; status pills, the mode button and the lock button on the
right; the four tabs below. Below 640px the pills drop to their own row and only problems show.

**Overview.** A banner list only when something needs attention (red if anything failed, amber
otherwise), then CPU / memory / storage as flat cells with a left rule, then Last tagging task
by stage on the left, Queue and workers over Last 24 hours on the right.

**Activity.** The filter row above the task list; one row per task with its time, kind, camera
and duration.

**Features.** The summary line says only what needs doing and how many features are on. One row
per feature (switch, name, model, where it runs, Settings); a problem banner sits under its row;
settings open beneath the row. Models nothing uses follow as a list.

**System.** Section links, then Services (the one place that shows each service's state; a
service's settings drop down under its row), Protect link and Settings file as flat sections.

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
| ≤ 640px | Header pills on their own row, problems only |

Check every change at 1280 × 800 and 375 × 812 in both light and dark mode.

---

## 9. Review checklist

Before a page change is done:

- [ ] No new box around something you can't click.
- [ ] No status shown twice on one screen; no "all good" banner.
- [ ] No hex colours in components, only tokens. Works in light and dark mode.
- [ ] Small text keeps 4.5:1 contrast in both modes.
- [ ] Sentence case; no letter-spaced caps.
- [ ] Numbers in the data font; durations through `fmtWait`.
- [ ] Phone: nothing truncated with "…" that matters, tabs reachable, one primary action.
- [ ] Success shown only after the key reports it.
