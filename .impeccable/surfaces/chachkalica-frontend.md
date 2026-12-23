---
version: 1
slug: "chachkalica-frontend"
primary_target: "chachkalica/frontend"
related_targets: []
---

# Surface: Chachkalica console (React app)

**Scope:** the whole operator console, a React + shadcn SPA at `/app/` that replaces the Django admin front. **Mode:** Operate.
**Audience and job:** ML engineers and annotation ops. They watch long jobs, compare metrics, drill into slices, and launch actions over datasets, runs, models and bundles.
**Constraints:** nothing on the classic admin may be lost; capabilities not yet rebuilt link out to their classic page. The green identity is kept.
**Unresolved:** rebuild order after wave one (tag analytics deep views, multi-step action wizards).

## Direction contract

THESIS: The console wears the vest. It refuses the grey dashboard with one accent: the shell is fluorescent PPE yellow-green, and whatever you are watching wears the silver retroreflective band.

OWN-WORLD: The work area is a graphite ground (#161917) with hairline seams. The top bar is fluorescent vest yellow-green (#c8f031) with near-black ink. The signature band is silver retroreflective tape (#d4d9d6, flanked by fluoro hairlines). State colours: hi-vis orange for errors, amber for paused, true green for ok, fluoro pulse for running. Type is Barlow, an industrial signage sans (semi-condensed for labels and headings), with JetBrains Mono tabular figures for every number. Confidence is drawn as a fixed dot-diameter ramp.

STORY: Operators see at once what is running, what failed, and what changed. They open the job they care about, watch it live, then act on it in place.

FIRST VIEWPORT: The fluoro top bar holds the wordmark, section nav (Overview, Training, Evals, Datasets, Fleet, Bundles, Cameras, Video, More), a project-section switcher and a ⌘K command palette. Beneath it, a graphite ACTIVE strip lists live jobs as chips, the focused one banded in reflective tape. The page body has a left sub-nav per section and dense tables or charts. Long tables carry guide words (Runs #412–#460). Image review snaps one image per viewport. The primary action sits at the right of the page header.

FORM: Hi-Vis, Impeccable's pick (my top-ranked grounded candidate; the roll assigned candidate 3, Drawing Set). seed:71e91625de66e566

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
