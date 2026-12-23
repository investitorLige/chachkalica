# Console (React front)

The console at **`/app/`** is the new front for everything in the Django admin.
It runs the same data, the same actions and the same project sections. `/`
now redirects to it, and the classic `/admin/` keeps running alongside. Every
console page links to its classic counterpart, and every classic page has a
**New console** button in the header.

## What's in it

- **Overview** (`/app/`) is one feed of every long-running job across apps:
  running and queued jobs with progress, failures from the last 7 days with
  their error text, finished jobs, and a done-vs-failed count per job kind.
- **Overview as pictures:** live job tiles, jobs finished per day over 14
  days (done / failed), outcome by job kind, the week as swimlanes (a dot per
  job, sized by run time), the model × test set quality matrix, failures with
  their actual error line, and annotator / camera / build-node status dots.
- **Actions run in the console.** An action that needs input (Evaluate,
  Export ONNX/TensorRT, Fine-tune, Run inference, Split, Extend run, Extract
  frames, Delete…) opens as a native form. The form is parsed from the
  action's own admin template (`console/forms_parse.py`), so the template
  stays its single definition, and submitting it posts back to the same
  action function. Multi-step actions show their next step in the same
  dialog. JS-only helpers on those pages (bundle sync, tag-availability
  panels) don't carry over; "Open the classic page" is in every dialog.
- **Actions are grouped** into subsections (Run, Inference & evaluation,
  Analyze & inspect, Labels, Annotation, Data, Export, Maintenance, Organize,
  Danger) on list pages and in the detail page's Actions menu. The map lives
  in `console/action_groups.py`; a ModelAdmin can override it with
  `console_action_groups = {action_name: group}`. A new action that is in
  neither lands in "Other", and a console test fails until it's mapped.
- **Tag analytics** (`/app/tag-analytics?kind=base|pipeline&eval=<pk>`), linked
  from every eval:
  - data-source status with Measure buttons
  - whole-dataset tiles and confidence / per-class PR curves
  - **Where it breaks**: every tag on one axis, ranked by how much the score
    swings across its values (slices under 30 items shown hollow and left out
    of the swing), with a confidence slider
  - measured-tag curves with 95% bands, named-tag bars and a cross-tab builder
  - an image gallery with a one-frame-per-screen lightbox behind any number
  - Partial detections, people, test sets, custom slices and VLM review stay
    on the classic page for now (linked)
- **What drives errors** (`/app/drivers?kind=&eval=`, from Tag analytics), for
  missed boxes or false alarms, per class. Laid out like the classic page: an
  intro, "What stands out", then the same five numbered sections that open
  and close (each header shows its key result, each section opens with "How
  to read it"). Every dot, bar, row and cell opens the boxes behind it:
  trend bins, regression curve bins, the forest plot's low/high ends (bottom
  / top quarter, or reference / tested category), effect-curve bins, each
  two-measure heatmap cell, each rule, and each correlation cell ("high on
  both", top quarter of each). Range slices come from
  `GET /api/drivers/members` (`console/drivers.py`), which selects rows from
  the same cached design table the report was fitted on.
  - the average error rate and how predictable errors are (held-out AUC),
    with the plain-language summary
  - **what matters most**: the tree model's feature importance beside the
    picked measure's effect curve (others held fixed, observed bins as dots)
  - **worst slices as rules**: rate vs the average with 95% interval, share of
    all errors, lift, and their images
  - trends one measure at a time (clear trends first), the regression as a
    forest plot, a two-measure heatmap and the correlation map
- **Dataset label previewer** (`/app/datasets/labels/<pk>`), from a dataset's
  page, the "Preview dataset labels" action, or any classic link to the viewer:
  - pick the labels in place: source labels, any annotator with synced
    output (with its label count), or an explicit path
  - **the whole dataset as one strip**: a column per image, its height the
    number of objects; empty label files sit on the baseline in grey and
    images with no label file in orange. Click or drag to scrub
  - step through all images, only those with objects, only empty ones or only
    those missing a label file (← →, ⇧ for 10, Home/End)
  - boxes and polygons drawn over the image, with class names; hide classes,
    toggle boxes (L), names (N) and fill (F). Hovering a box or its row in
    the object list highlights both, with its tag answers and pixel size
  - frame tags, and a filmstrip of the neighbouring images
  - nothing is written. Per-image data still comes from the classic
    `dataset-preview/data/` endpoint; `GET /api/datasets/<pk>/labels`
    (`console/datasets.py`) adds the image list and the per-image counts
- **Dataset analytics** (`/app/datasets/analytics?ids=1,2`), from "Analyze
  selected datasets" or a dataset's page: headline counts, class balance as
  bars (objects and images per class, average box size), object sizes, image
  dimensions, and the data-quality checks with the same repairs as the
  classic page (delete orphans, remove invalid regions, clip or remove
  out-of-bounds boxes, remove zero-area boxes; files are backed up first)
- **The ACTIVE strip** under the top bar is on every page. It lists live jobs.
  The job whose page you are on wears the reflective band, and a chip catches
  the light once when its job changes state.
- **Every admin model** has a list and a detail page, under Training, Evals,
  Datasets, Fleet, Bundles, Cameras, Video and More. Lists support search,
  the admin's own filters, sorting, pagination and bulk actions. Headers show
  guide words: the first and last row currently in view.
- **Every list opens on a visual summary** of the rows it shows, computed
  over the same search, filters, folder and project:
  - a **status gate**: one tile per status with its count and share. Pick one
    to narrow the table. It uses the *displayed* status, so stale evals
    (stored as ok) count as stale.
  - rows **created per day** over 60 days, split by status
  - **facet bars** for the list's FK and choice fields; click one to filter
  - **metric strips** (mAP, precision, …): one dot per row on a 0–1 axis
  - custom pictures: **models × test sets** mAP matrix on the eval lists, the
    **promotion line** on Models, the **run timeline** on training runs, and
    **datasets by size** on Datasets.
  - **video test sets open into folders**: click a test set's name in the
    models × video test sets matrix for one row per Videos-tab folder its clips
    are in (`video-evals/<pk>/parts`). Nothing is re-run. Every folder is read
    at the alert rule and confidence the *whole set* uses, so caught incidents
    and false alarms add up to the row above; a folder with no incidents shows
    its false alarms ("3 FA"). Scored by the metrics worker
    (`.console-folders-*.json` beside the run), again when a clip moves folder.
    Slices are not offered inside a test set.
- **Detail pages**:
  - every job gets a **lifecycle strip** (created → started → finished, with
    durations) and progress bars for its counters
  - evals get headline metrics, a **confidence explorer** (drag the threshold
    and precision, recall, F1 and the confusion matrix are recomputed from the
    stored histogram, with no rerun) and per-class bars
  - models rank their latest eval per test set; datasets rank the models
    evaluated on them
- **Folders** work exactly like the admin's folders, and share the same
  folders. The folder bar above each list has **Top level** (unfiled rows),
  each folder with its count, and **All**. You can create, rename and delete
  folders there; deleting a folder sends its rows back to the top level.
  Select rows and use **Move to folder**, or drag rows (or the whole
  selection) onto a folder. Search at the top level covers every folder.
  Folders belong to one list on one front: the main admin and each project
  section each have their own.
- **Training run pages** draw live curves (loss, mAP, P/R/F1), headline
  metrics with their change since the previous epoch, the best epoch, and
  per-class results. They poll while the run is live.
- **Eval pages** link straight to Tag analytics.
- **⌘K** jumps to any page or running job. Typing `#35` opens training run,
  dataset or model 35.
- The **project switcher** (top right) scopes everything to one admin section,
  exactly like `/admin/s/<slug>/`.

### Native viewer and report pages (formerly classic)

Every page an action or link used to open on the classic admin now has a
console page. `consoleRouteForClassic` and `nativeActionRoute` in
`lib/nav.ts` send the old URLs and actions there, and each page links back to
its classic counterpart. Each API module calls the classic admin view and
reads the context it would have rendered, so the rules stay in the admin;
images, streams and live polls still come from the classic endpoints.

| Console route | Replaces | API module |
|---|---|---|
| `/datasets/duplicates-review?ids=&origin=` | Review & prune duplicates (`check_duplicate_images`) | `console/datasets_viewers.py` |
| `/datasets/overlaps?ids=&origin=` | Resolve overlaps (`check_overlapping_images`) and the overlap preview | 〃 |
| `/datasets/merge?ids=` | Merge datasets (`merge_selected`): pick the classes to keep from the union, name the new dataset | `console/datasets_viewers.py` |
| `/datasets/consensus/<pk>` | Consensus report and promote | 〃 |
| `/datasets/label-backups/<pk>` | Label backups and restore | 〃 |
| `/training/report/<pk>` | Live training report (LR, hardest val images) | `console/training_pages.py` |
| `/training/crops/<pk>` | Crop review | 〃 |
| `/training/best-epoch/<pk>` | Best epoch stats | 〃 |
| `/datasets/inference/<pk>` | Dataset inference run report | 〃 |
| `/models/preview?…` | Model preview viewer | `console/eval_pages.py` |
| `/hard-images?model=` / `?kind=&eval=` / `?run=` | Hard / worst images | 〃 |
| `/evals/compare?resource=&ids=` | Eval metrics comparison (`analyze_selected` on eval lists) | 〃 |
| `/evals/head-to-head?a=&b=` | Head to head | 〃 |
| `/play/video/<pk>`, `/play/inference/<pk>`, `/play/vlm/<pk>` | Video, inference and VLM players | `console/media_pages.py` |
| `/video-segments/<pk>` | Mark incidents | 〃 |
| `/camera-live/<pk>` | Camera live view | 〃 |
| `/video-evals/compare?a=&b=` | Video eval compare | 〃 |
| `/benchmarks/report/<pk>`, `/benchmarks/compare?runs=` | Bundle benchmark report and compare | `console/report_pages.py` |
| `/vlm/runs/<pk>`, `/vlm/reviews/<pk>` | VLM dataset run report, VLM correction review | 〃 |
| `/genaug/builds/<pk>` | GenAug build report | 〃 |

### Add and edit forms

**New …** on every list opens `/<area>/<app.model>/new`, and **Edit** on every
detail page opens `/<area>/<app.model>/<pk>/edit`. Classic `…/add/` links
map there too. The form comes from `GET /api/forms/<app>/<model>/add` or
`…/<pk>` (`console/changeform.py`). That endpoint calls
`ModelAdmin.changeform_view` and reads the context it would have rendered:
fieldsets, widgets, values, choices, errors, and each inline formset with a
blank row to clone. Saving posts the classic field names (multipart, so
uploads work) back through the same view. Validation, `save_model`,
`save_related`, `response_add`, permissions, section scoping and "added
inside a folder lands in that folder" all stay the admin's.

- FK fields with `autocomplete_fields` search the admin's own
  `/admin/autocomplete/` endpoint. Other selects list up to 2000 choices.
- Show/hide rules that live in a form's JavaScript on the classic page are
  declared once more for the console by `console_form_rules(request)` on the
  ModelAdmin or inline (format in the module docstring). Experiment uses it
  for the per-pipeline fields, per-arch model options, the weights' variant
  filter and the augmentation fractions. Keep it in step with the JS files.
- Admins with a hand-written form template (`change_form_template` /
  `add_form_template`: TagSet's tag editor, User) keep the classic form, and
  their buttons link there. Set `console_native_form = True` to override.
- Not carried over: the "+" add-related popups, and RF-DETR's resolution
  autofill on variant change.

### Still on the classic admin, linked from the console

The TagSet and User forms, the GenAug studio, the marketing studio, the Arch console (benchmarks console), the VLM run-live
page, and the Nsight download.

## How it works

- **Frontend:** `chachkalica/frontend/` (Vite, React 19, TypeScript,
  Tailwind 4, shadcn/ui, TanStack Query, Recharts).
- **API:** the `console` Django app, served at `/api/`:

  | Endpoint | Purpose |
  |---|---|
  | `GET /api/me`, `GET /api/nav` | Session and navigation |
  | `GET /api/overview` | The job feed (`console/overview.py` lists which models count as jobs) |
  | `GET /api/r/<app>/<model>/` | A list. Takes the admin's own query params (`q`, `o`, `p`, filter params) |
  | `GET /api/r/<app>/<model>/summary` | The visual summary (`console/summary.py`); same params as the list, plus `_status` on the list itself |
  | `GET /api/r/<app>/<model>/<pk>/` | A detail page: fieldsets and inlines |
  | `POST /api/r/<app>/<model>/action` | `{"action", "ids"}` runs an admin action |
  | `GET /api/datasets/<pk>/labels` | The label previewer: images, objects per image, label sources (`console/datasets.py`) |
  | `GET /api/datasets/analytics?ids=` | `analyze_selected` as JSON |
  | `POST /api/r/<app>/<model>/folders` | `{"op": "create"\|"rename"\|"delete", "name", "folder"}` |
  | `POST /api/r/<app>/<model>/move` | `{"ids", "folder": <id>\|"root"}` or `{"ids", "new_folder": name}` |
  | `GET /api/training/runs/<pk>/live` | Live training curves |
  | `GET /api/drivers/members?kind=&eval=&population=&class=&where=` | Boxes behind a measure-range slice on What drives errors |
  | `GET /api/tag-analytics?kind=&eval=&source=&hide=` | Tag analytics page context (what the classic page renders server-side); the slice data comes from the classic `tag-analytics/data/` JSON endpoints |

- **Reuses the ModelAdmins.** Every resource endpoint goes through the
  ModelAdmin registered for that model, so filters, search, ordering, actions
  and permissions stay defined in one place: `admin.py`. A model registered in
  the admin appears in the console automatically, under More → Other until it
  is placed in `console/registry.py`.
- **Sections.** The client sends `X-Section: <slug>`. The API then uses the
  scoped `section_site` admins and activates the section context, so rows an
  action creates are tagged to that section.
- **Auth.** Same-origin Django session and CSRF. The API answers 401 when
  signed out, and the app sends you to the admin login.

## Deleting, and the trash

Every Delete in the console (the list's Danger actions, the detail page's
"Delete…") opens one native dialog, fed by `POST /api/r/<app>/<model>/delete-plan`
(`console/deletes.py`). It lists the rows, what cascades, and the rows that
PROTECT the selection, with links, instead of handing off to the classic
"can't delete" page.

Rows that own files on disk also get **Delete with files (to trash)**
(`delete_with_files`, from the `trash` app). It moves the paths the row owns
into `data/.trash/<timestamp>-<batch>/` (one rename, same filesystem), then
deletes the rows; nothing is deleted if a move fails. Files are kept
`TRASH_RETENTION_DAYS` (7) and listed under More → Trash, where they can be
restored or purged early. The purge is scheduled on RQ at the deadline (the
worker runs `rqworker --with-scheduler`); `python manage.py purge_trash` sweeps
anything overdue by hand.

What a row owns is listed in `trash/registry.py` (`OWNED`): output dirs,
generated configs, a video's own file. Inputs it only reads are never moved.
A dataset's `source/<name>` and `target/<name>` are moved only if no other
Dataset row that stays names the same folder. Configured roots, and anything
outside `data/`, are refused. A new model with its own files: add it to `OWNED`.

## Developing

```bash
# Django dev server with live reload, using the web image with the source bind-mounted:
docker compose run -d --rm --no-deps --name chk-dev -p 9111:9111 \
  -v "$PWD/chachkalica:/app" web python manage.py runserver 0.0.0.0:9111

cd chachkalica/frontend
npm install
npm run dev          # http://localhost:5180/app/ (proxies /api and /admin to :9111)
```

Sign in at `http://localhost:5180/admin/login/` first; the proxy shares the
cookie. `python manage.py console_probe /api/overview` prints any API response
as an in-memory staff user, with no login needed.

Tests: `python manage.py test console`.

## Deploying

The image build has no Node step (the network intercepts TLS, see the
Dockerfile), so **the built app is committed** under
`console/static/console/app/`. After changing the frontend:

```bash
cd chachkalica/frontend && npm run build   # writes ../console/static/console/app/
cd ../.. && docker compose up -d --build web worker
```
