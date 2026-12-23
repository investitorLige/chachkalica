---
name: Chachkalica Console
description: The console wears the vest. A graphite work area under a fluorescent shell, and the thing you are watching wears the reflective tape.
colors:
  graphite-950: "oklch(0.2 0.006 150)"
  graphite-900: "oklch(0.23 0.007 150)"
  graphite-850: "oklch(0.26 0.008 150)"
  graphite-800: "oklch(0.295 0.009 150)"
  graphite-700: "oklch(0.355 0.01 150)"
  graphite-600: "oklch(0.47 0.012 150)"
  graphite-400: "oklch(0.72 0.012 150)"
  graphite-200: "oklch(0.86 0.008 150)"
  graphite-50: "oklch(0.955 0.005 150)"
  fluoro: "oklch(0.9 0.21 124)"
  fluoro-ink: "oklch(0.2 0.04 125)"
  fluoro-ink-soft: "oklch(0.32 0.06 125)"
  tape: "oklch(0.87 0.004 160)"
  state-ok: "oklch(0.76 0.15 155)"
  state-wait: "oklch(0.72 0.02 150)"
  state-warn: "oklch(0.82 0.15 78)"
  state-err: "oklch(0.7 0.19 38)"
  chart-2: "oklch(0.78 0.12 220)"
  chart-3: "oklch(0.74 0.17 50)"
  chart-4: "oklch(0.72 0.14 300)"
  chart-5: "oklch(0.74 0.15 160)"
typography:
  headline:
    fontFamily: "Barlow Semi Condensed, Barlow, ui-sans-serif, sans-serif"
    fontSize: "26px"
    fontWeight: 700
    lineHeight: 1.25
    letterSpacing: "-0.005em"
  title:
    fontFamily: "Barlow Semi Condensed, Barlow, ui-sans-serif, sans-serif"
    fontSize: "15px"
    fontWeight: 700
    letterSpacing: "0.04em"
  nav:
    fontFamily: "Barlow Semi Condensed, Barlow, ui-sans-serif, sans-serif"
    fontSize: "14px"
    fontWeight: 600
    letterSpacing: "0.03em"
  body:
    fontFamily: "Barlow, ui-sans-serif, system-ui, sans-serif"
    fontSize: "13.5px"
    fontWeight: 400
  label:
    fontFamily: "Barlow Semi Condensed, Barlow, ui-sans-serif, sans-serif"
    fontSize: "12px"
    fontWeight: 700
    letterSpacing: "0.06em"
  column-head:
    fontFamily: "Barlow Semi Condensed, Barlow, ui-sans-serif, sans-serif"
    fontSize: "12.5px"
    fontWeight: 600
    letterSpacing: "0.04em"
  figure:
    fontFamily: "JetBrains Mono, ui-monospace, monospace"
    fontSize: "13.5px"
    fontWeight: 400
    letterSpacing: "-0.01em"
    fontFeature: "\"tnum\" 1"
  figure-stat:
    fontFamily: "JetBrains Mono, ui-monospace, monospace"
    fontSize: "20px"
    fontWeight: 400
    letterSpacing: "-0.01em"
    fontFeature: "\"tnum\" 1"
rounded:
  tape: "3px"
  sm: "calc(0.375rem - 2px)"
  md: "0.375rem"
  full: "9999px"
spacing:
  hair: "1px"
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  xl: "24px"
components:
  top-bar:
    backgroundColor: "{colors.fluoro}"
    textColor: "{colors.fluoro-ink}"
    typography: "{typography.nav}"
    height: "48px"
  active-strip:
    backgroundColor: "{colors.graphite-900}"
    textColor: "{colors.graphite-200}"
    height: "40px"
  job-chip:
    backgroundColor: "{colors.graphite-850}"
    textColor: "{colors.graphite-200}"
    rounded: "{rounded.tape}"
    padding: "0 10px"
    height: "28px"
  job-chip-watched:
    backgroundColor: "{colors.tape}"
    textColor: "{colors.graphite-950}"
    rounded: "{rounded.tape}"
    padding: "0 10px"
    height: "28px"
  band-panel:
    backgroundColor: "{colors.tape}"
    textColor: "{colors.graphite-950}"
    rounded: "{rounded.md}"
    padding: "12px 16px"
  button-primary:
    backgroundColor: "{colors.fluoro}"
    textColor: "{colors.fluoro-ink}"
    rounded: "{rounded.md}"
    padding: "0 12px"
    height: "32px"
  button-outline:
    backgroundColor: "{colors.graphite-950}"
    textColor: "{colors.graphite-50}"
    rounded: "{rounded.md}"
    padding: "0 12px"
    height: "32px"
  project-switcher:
    backgroundColor: "{colors.fluoro-ink}"
    textColor: "{colors.fluoro}"
    rounded: "{rounded.md}"
    padding: "0 10px"
    height: "32px"
  input:
    backgroundColor: "{colors.graphite-950}"
    textColor: "{colors.graphite-50}"
    rounded: "{rounded.md}"
    padding: "4px 12px"
    height: "32px"
  subnav-item:
    textColor: "{colors.graphite-200}"
    rounded: "{rounded.tape}"
    padding: "6px 8px"
  subnav-item-active:
    backgroundColor: "{colors.graphite-850}"
    textColor: "{colors.graphite-50}"
    rounded: "{rounded.tape}"
    padding: "6px 8px 6px 14px"
  table-guide-bar:
    backgroundColor: "{colors.graphite-900}"
    textColor: "{colors.graphite-400}"
    typography: "{typography.label}"
    padding: "6px 12px"
  table-row:
    textColor: "{colors.graphite-50}"
    typography: "{typography.body}"
    padding: "8px 12px"
  status-badge:
    typography: "{typography.label}"
  metric-strip-cell:
    backgroundColor: "{colors.graphite-900}"
    typography: "{typography.figure-stat}"
    padding: "12px 16px"
---

# Design System: Chachkalica Console

## Overview

**Creative North Star: "The Console Wears the Vest"**

Chachkalica is a fleet console for engineers and annotation ops who sit at desk monitors through long sessions, often into the evening, watching training curves and job queues. The world is borrowed from personal protective equipment: the work area is a graphite ground with hairline seams, the shell (the top bar) is ISO 20471 fluorescent yellow-green with near-black ink printed on it, and the one thing you are watching wears a strip of matte retroreflective tape flanked by fluoro hairlines. Everything else is quiet graphite so the vest and the tape read instantly.

The system is dark only, on purpose: there is no light scene this console is used in. Density is high (a 14px root, 13.5px body, 32px controls) because the content is tables, logs and curves read for hours. Structure comes from tonal steps, hairline borders and the left sub-nav rail, not from floating cards. Type is industrial signage: Barlow for reading, Barlow Semi Condensed in caps for labels and headings, JetBrains Mono with tabular figures for every number.

Motion is nearly absent. Running things pulse; when the watched thing changes state, light catches its tape once. Nothing else moves.

**Key Characteristics:**
- Graphite ground (graphite-950) tinted toward the vest hue, never dead grey.
- Fluorescent shell: the top bar is the only large field of colour.
- Retroreflective tape marks the watched thing: a flat matte band with fluoro hairlines, one subject per view.
- Every figure is tabular mono.
- Caps semi-condensed labels; sentence-case Barlow for reading.
- State colour only where it carries meaning; errors are hi-vis orange, not alarm red.

## Colors

A near-monochrome graphite field carrying one fluorescent accent and one silver material, with state colours laid on only where they mean something. Source tokens are OKLCH in `chachkalica/frontend/src/index.css`; the frontmatter is normative.

### Primary
- **Vest Fluoro** (fluoro): the top bar fill, the primary button, focus rings, the running state, progress fills, the ACTIVE count, selected filter text, and chart series 1. It is the shell and the "alive" signal, never a decorative tint on content surfaces.
- **Vest Ink** (fluoro-ink): text and marks printed on the fluoro shell; also the inverted fill of the project switcher, whose text flips to fluoro.
- **Faded Vest Ink** (fluoro-ink-soft): inactive top-bar nav items and the search trigger text on the shell.

### Secondary
- **Reflective Tape** (tape): the signature band material. A flat matte silver printed onto whatever is being watched; text on it is graphite-950 and secondary text graphite-800.

### Neutral
- **Graphite Ground** (graphite-950, about #161917): page background, text on tape.
- **Graphite Panel** (graphite-900): the active strip, table header and guide bar, metric strip cells, chart figures, quiet job rows.
- **Graphite Raised** (graphite-850): hover rows, selected rows, chips at rest, active sub-nav item, popovers, the open-row tint.
- **Graphite Seam** (graphite-800): all hairline borders, row dividers, chart gridlines, progress tracks.
- **Graphite Input** (graphite-700): input strokes, dashed empty-state outlines.
- **Graphite Idle** (graphite-600): idle/cancelled status dot.
- **Graphite Mute** (graphite-400): secondary text, column heads, group headings.
- **Graphite Soft** (graphite-200): de-emphasised primary text, inline links in muted copy.
- **Graphite Paper** (graphite-50): foreground text.

### State
- **OK Green** (state-ok): done, clean, online, ready; improving deltas.
- **Running**: Vest Fluoro, always with the pulse.
- **Waiting Grey** (state-wait): queued, pending, created.
- **Paused Amber** (state-warn): paused, awaiting review, stale, staging.
- **Hi-Vis Orange** (state-err): error, offline, destructive actions, regressing deltas, error alerts at 5% fill with a 40% stroke.

### Data series
Series run vest (fluoro), cyan (chart-2), orange (chart-3), violet (chart-4), green (chart-5), on graphite-800 gridlines.

### Named Rules
**The Vest Is the Shell Rule.** Fluoro fills only the top bar and the primary action. Content surfaces stay graphite; fluoro appears inside them only as a thin signal (a count, a progress line, a focus ring, a running dot).

**The Hi-Vis, Not Alarm Rule.** Errors are hi-vis orange (state-err). There is no red in the system.

**The Dark By Scene Rule.** One scheme, dark (`color-scheme: dark`). Do not add a light theme; there is no light scene.

## Typography

**Body Font:** Barlow (with ui-sans-serif, system-ui)
**Label/Heading Font:** Barlow Semi Condensed (with Barlow)
**Figure Font:** JetBrains Mono (with ui-monospace)

**Character:** Industrial signage. Semi-condensed caps read like stencilled equipment labels; Barlow stays plain for reading; mono figures line up in columns so values compare at a glance.

### Hierarchy
- **Headline** (Semi Condensed 700, 26px, 1.25, -0.005em, sentence case): the page title in the page header. One per page.
- **Title** (Semi Condensed 700, 15px, 0.04em, caps): section headings such as "Running now" or "Validation by class", optionally followed by a mono count.
- **Nav** (Semi Condensed 600, 14px, 0.03em, caps): top-bar area links and the wordmark family.
- **Body** (Barlow 400, 13.5px): table cells, list rows, sub-nav items, prose. Root size is 14px.
- **Label** (Semi Condensed 700, 11.5 to 12px, 0.06 to 0.08em, caps): data labels attached to values: job kind columns, stat labels (dt), sub-nav group headings, the ACTIVE strip label, guide-bar resource name. Status badges use 600 at 12px, 0.04em.
- **Column head** (Semi Condensed 600, 12 to 12.5px, 0.04em, caps, graphite-400): table headers.
- **Figure** (JetBrains Mono 400, tabular, -0.01em): every metric, count, id, duration, timestamp, path. Stat figures step up to 20px (metric strip) and 22px (epoch counter in the band).

### Named Rules
**The Tabular Figures Rule.** Every number is JetBrains Mono with tabular numerals. No proportional digits in data.

**The Labels Name Data Rule.** Caps semi-condensed labels sit on data (a column, a stat, a group of nav items). They never float above a heading as decoration.

## Layout

A fixed shell over a scrolling work area. The fluoro top bar (48px) and the graphite ACTIVE strip (40px, graphite-900 at 95% with a light backdrop blur and a seam below) are both sticky, giving an 88px header that sticky sub-elements pin beneath. Inside an area, a 208px left sub-nav rail sits behind a seam border; the main column uses 16px side padding on mobile and 24px from md, with 16 to 20px top padding and 64px bottom.

Pages are header then content: breadcrumb (only when it contains a link), headline, a meta line of status and ids, and the primary action at the right end of the header row. Content is dense tables, divided lists and chart rows. Rows use 8px by 12px cell padding; lists use 10 to 12px by 16px. Gaps step 4, 6, 8, 12, 16px.

Responsive: below md (768px) the area nav collapses to a dropdown on the fluoro bar and the sub-nav rail becomes a scrolling row of tabs above the page. Job rows drop their kind column below md. Charts sit one per row until xl (1280px), then three across; the metric strip runs 2, 3, then 5 columns at sm and xl.

Long tables carry guide words: a sticky bar above the table names the resource in caps, shows the first and last row in view (updated as you scroll), and the total count in mono at the right.

## Elevation & Depth

Flat. Depth is tonal layering in the graphite ramp (950 ground, 900 panel, 850 raised, 800 seam) plus 1px seams. There are no ambient or drop shadows on surfaces. The only box-shadow with a visual role is the pair of fluoro hairlines that flank the reflective tape. The sticky ACTIVE strip uses a 95% fill with a small backdrop blur so rows scrolling beneath stay legible.

### Shadow Vocabulary
- **Tape hairlines** (`box-shadow: 0 -2px 0 var(--fluoro), 0 2px 0 var(--fluoro)`): only on the reflective band.

### Named Rules
**The Matte Tape Rule.** The band is a flat printed material: solid tape fill, fluoro hairlines above and below. No gradient sheen at rest, no glow; light only crosses it during the one-shot catch.

## Shapes

Small, firm corners. Chips and sub-nav items use a 3px tape corner; controls, panels, tables and chart frames use the base radius (0.375rem, with a 2px-smaller step for menu items). Status and progress dots are full circles. The edge tape (band-v) is a 4px vertical stripe on the leading edge: 1px fluoro, 2px tape, 1px fluoro. Progress runs as a 2 to 3px line along the bottom edge of the thing it measures. The mark is a vest panel crossed by one diagonal strip of tape with fluoro edges, drawn in SVG.

## Components

### Reflective Band (signature)
The one watched thing wears the tape.
- **Full band:** tape fill, graphite-950 text, graphite-800 secondary text, fluoro hairlines above and below. Applied to the focused job chip in the ACTIVE strip, the lead running job on Overview, the live training panel while running, and the active tab in the mobile sub-nav row.
- **Edge tape (band-v):** the 4px vertical stripe for location and recency rather than watching: the active sub-nav item and the last-opened table row (which also takes graphite-850).
- **Progress on tape:** a graphite-950 fill over a graphite-950 at 20% track, 3px, along the bottom edge.
- **Band catch:** when the banded thing changes state, a white highlight (75% at centre) sweeps across once over 900ms, `cubic-bezier(0.2, 0.7, 0.2, 1)`. This is the single motion moment in the system. Off under reduced motion.

### Top Bar
- **Style:** fluoro fill, 48px, wordmark left, caps area nav, search trigger and project switcher right.
- **Nav states:** inactive fluoro-ink-soft, hover fluoro-ink, active fluoro-ink with a 3px ink underline inset 8px.
- **Search trigger:** fluoro-ink at 10% fill (15% hover), soft-ink text, mono ⌘K key cap.
- **Project switcher:** inverted, ink fill with fluoro text.
- **Mobile:** current area name with a chevron opens a dropdown.

### ACTIVE Strip and Job Chips
- **Strip:** caps "ACTIVE" label with a fluoro mono count, then a horizontally scrolling row of chips; empty state names the last finished job.
- **Chip:** 28px, 3px corners, graphite-850 at rest (graphite-800 hover), state dot, caps kind label, truncated name, mono percent, 2px fluoro progress line on a graphite-700 track.
- **Watched chip:** the full band.

### Buttons
- **Shape:** base radius (0.375rem); working size 32px.
- **Primary:** fluoro fill, fluoro-ink text, 90% on hover. Reserved for the page's primary action and the table action menu.
- **Outline:** seam border, graphite fill; used for filters (an active filter takes a fluoro 60% border and fluoro text).
- **Ghost:** text only, graphite-800 hover; "Clear filters", pagination.
- **Focus:** fluoro ring.

### Inputs / Fields
- **Style:** graphite-700 stroke, transparent fill, base radius, 32px in toolbars with a leading search icon.
- **Focus:** fluoro border with a 3px fluoro ring at 50%.
- **Error:** state-err border.

### Status Badge
Caps semi-condensed text in the state colour with an 8px dot; running pulses (opacity to 0.35, 1.6s, infinite). An optional mono detail follows in muted text. On the band, text is forced to graphite-900.

### Tables
- **Guide bar:** sticky graphite-900 bar with caps resource name, first and last row in view, mono count.
- **Header:** graphite-900, caps column heads in graphite-400, sortable heads show an arrow when sorted.
- **Rows:** graphite-850 dividers, graphite-900 hover, graphite-850 selected, edge tape on the last-opened row. Numbers right-aligned mono.
- **Empty:** a plain sentence of what happened plus what to do, inside the table frame.

### Metric Strip
A single framed strip of cells divided by 1px seams (a gap-px grid on graphite-800), each cell a caps label, a 20px mono figure, and a small mono delta with a filled triangle (state-ok when improving, state-err when regressing). It is a row of instrument readouts, not a set of cards.

### Sub-Nav
A 208px rail: caps group headings in graphite-400, items in graphite-200 at 13.5px with graphite-850 hover; the active item takes graphite-850, medium weight and the edge tape. Links out to classic pages carry an up-right arrow.

### Deferred: Confidence Ramp
Confidence is to be drawn as a fixed dot-diameter ramp in image viewers when those are rebuilt. It is not yet in the build and has no tokens; do not substitute opacity or colour ramps for it in the meantime.

## Do's and Don'ts

### Do:
- **Do** keep the work area graphite (graphite-950 ground, graphite-900 panels, graphite-800 seams) and let the fluoro top bar be the only large colour field.
- **Do** give exactly one watched subject per view the full reflective band, and use the 4px edge tape for location (active nav item, last-opened row).
- **Do** keep the band flat: tape fill with `0 -2px 0` / `0 2px 0` fluoro hairlines.
- **Do** set every number in JetBrains Mono with tabular numerals.
- **Do** set labels, column heads and section titles in Barlow Semi Condensed caps with 0.03 to 0.08em tracking, and reading text in Barlow sentence case.
- **Do** put guide words (first and last row in view, total count) above long tables.
- **Do** pulse running dots and reserve the one-shot band catch for a state change on the watched thing; disable both under reduced motion.
- **Do** place the primary action at the right end of the page header.

### Don't:
- **Don't** use cards as structure; group with seams, divided lists, tables and the sub-nav rail.
- **Don't** lead a page with hero metrics; figures live in strips, tables and the band at working size.
- **Don't** put caps eyebrows or kickers above headings; a breadcrumb appears only when it links somewhere.
- **Don't** add a light theme or red for errors.
- **Don't** give the tape a resting gradient, sheen or glow, and don't band more than one subject at once.
- **Don't** add motion beyond the running pulse and the band catch.
