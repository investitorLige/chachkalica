# Video evals

A dataset eval answers "how good is this model on these frames?". Deployed on a
camera, though, a model doesn't score frames — it watches footage and raises
alerts, and the questions are about time: did it catch the incident, how fast,
and how often does it cry wolf? Video evals are where those get answered.

A run scores a model over a test set of clips once and keeps everything it
said; the **Alerts & false alarms** page then turns that into alert events
under a rule you adjust live. Per-frame metrics against dense labels come next
and build on the same files.

## Test sets

Videos → **Video test sets** → add one and pick its clips. A set is what a model
is evaluated against as a unit, like a test dataset.

**Negative clips.** Tick *negative* on a video (or select several in Videos and
run **Mark as negative**) when it contains none of the objects the models under
test detect — an empty office, a street with no weapons. Every detection on such
a clip is a false alarm, so it yields a false-alarm rate with no labelling at
all. That is the cheapest ground truth there is, and usually the number
production cares most about.

### Against labels: incidents and tracks

Pick **Ground truth: labels by <annotator>** (the default once a set's labels
are synced) and the page also scores the alerts against what was actually on
screen. Everything stays live under the rule's controls.

**Incidents** are the stretches of a labelled clip where at least one labelled
object of the rule's classes is visible, with gaps up to the merge gap closed
(someone stepping out of frame for a second is one incident, the way two alerts
a second apart are one page).

| | |
|---|---|
| **incidents caught** | an incident is caught when an alert overlaps it. Alerts say "something is there", not which object, so any rule class catches any rule class. |
| **time to detect** | how long after an incident began the first overlapping alert fired — 0 when one was already up. Median and slowest are shown. |
| **false alarms / hour, all quiet footage** | alerts that overlap no incident, over every second where an alert would be wrong: the negative clips *plus* the empty stretches of labelled clips. |

**Catch rate against false alarms** plots, one point per confidence, the share
of incidents caught against that false-alarm rate, with the median time to
detect in the tooltip. It is the curve an operating point is chosen from.
Click a point to move the confidence there.

**Tracks** scores each labelled object on the scored frames it is visible in.
A frame finds it when a prediction of its class at the rule's confidence (and
minimum size) overlaps it at IoU ≥ the rule's **match IoU** (0.5 by default, set with
the *Match IoU* slider), matched greedily by score within the
frame so two objects cannot share one box. Per track:

- **frames found**: share of its visible frames;
- **first found after**: time from its first visible frame to its first found one, or *never*;
- **dropouts**: how many times it was lost and then found again;
- **longest miss**: the longest stretch it went unfound after it was first found.

Worst first; a row plays the clip from where the object appears. On the clip
timeline, a band along the top marks each incident, green where an alert caught
it and red where none did.

A clip marked negative is never scored against labels (every alert on it is
already a false alarm). Incidents after the point where a stopped run quit
are not counted as missed.

### Marked incidents — ground truth without boxes

Tracking boxes on every frame is the most expensive label there is, and an
alert can only be judged on *when* anyway. **Mark incidents** gives that
directly: Videos → a clip's *incidents* column (or the action, or the link on
the alerts page's clip panel) opens a timeline editor.

- Play or scrub to where something starts, press **I**; to where it ends,
  **O**; **Enter** adds it with the selected class (the classes of every test
  set the clip is in, or any other). **,** / **.** step 0.1 s.
- Every segment is editable in the list below the timeline (class, start, end,
  a note), can be played from, set to the current time, or deleted.
- **Save** replaces the clip's whole set in one go; leaving with unsaved edits
  asks first.

A clip's segments count only once **All incidents in this clip are marked** is
ticked. Until then the stretches nobody marked are unknown rather than quiet,
and scoring them would charge every unmarked incident as a false alarm.

On the alerts page, **Ground truth: marked incidents** then scores alerts
exactly as tracked labels do — incidents caught, time to detect, false alarms
over all quiet footage (negative clips plus the unmarked stretches of complete
clips), and the catch-rate curve — with no track table, since segments say
when and not where. Segments on a clip marked negative are ignored. They do
not feed the per-frame Tag analytics, which needs boxes.

## Labelling clips in Label Studio

Dense labels — a box on every object in every frame — are made in each
annotator's own Label Studio, the same fleet the datasets use.

1. Give the test set its **classes** (one per line on the set's page).
2. Video test sets → select → **Set up annotation in Label Studio…**, tick the
   annotators. One project per set and annotator ("<set> (video) — <name>"),
   one task per clip, a video tracking interface: draw a box on a few
   keyframes and Label Studio follows it between them; toggle it off where the
   object leaves.
3. **Sync video labels from Label Studio** (on the set, or on the row under
   *Video annotation projects*) pulls the tracks into
   `<videos root>/labels/<annotator>/<video id>.json`.

**How the clip reaches Label Studio.** The annotator containers mount only the
dataset folders, so each task points at a signed, login-free stream of its clip
on this server (`/videos/ls/<token>/…`) and the annotator's browser fetches it
directly. The form asks which address annotators reach this server at (prefilled
with the one you are using) and bakes it into the tasks; *Re-run setup* on a
project imports clips added to the set since, with the same address. The token
is the only key — anyone holding a task's URL can play that one clip.

**What is stored** is the keyframes the annotator set — frame (0-based, as the
video evals count), on/off, box as fractions of the frame, rotation — not a box
per frame. Every frame is derived from them by the rules Label Studio itself
draws with (checked against its editor source): nothing before a track's first
keyframe; a frame takes its visibility from the last keyframe at or before it,
and a switched-off keyframe still shows on its own frame; boxes move linearly
between keyframes (rotation along the shorter turn); the last keyframe holds to
the end of the clip. A rotated box is scored by its axis-aligned bounds.

Frame numbers line up only if Label Studio plays the clip at its true rate, so
each task carries the rate OpenCV decodes the file at (`frameRate="$fps"`).
Keep test clips constant-frame-rate.

The project's page lists, per clip, its tracks, keyframes, frames with a box,
tracks dropped for having no label, and labels outside the set's class list.

## Importing a labelled video dataset

A public set that ships its clips with their own boxes doesn't need Label
Studio. Copy it under the dataset source root in this layout:

```
data/source/<Set>/<class folder>/<clip>/video.mp4
data/source/<Set>/<class folder>/<clip>/label.json   # COCO, one "image" per frame
```

then

```
docker compose exec web python manage.py import_video_dataset <Set>
```

(`--test-set` / `--gt-name` rename the test set and the ground truth; both
default to the folder name). Per clip, `videos.services.video_import`:

- **hard-links** the file to `data/videos/<Set>/<folder>/<clip>.mp4`, so it
  takes no extra space and deleting the Video leaves the source alone. Each
  clip goes into a Videos tab folder (the admin folders, main `/admin/`). The
  folder is named after the class folder, or renamed with `--folder
  Handgun=pistol`. The Video is named `<folder> · <clip>`. Re-running with
  other folder names moves the rows and files, it doesn't copy them;
- turns the COCO boxes into a label file in the exact format a Label Studio
  sync writes, under the pseudo-annotator `<Set>`, so the eval pages offer it
  as **labels by <Set>** like any annotator's. COCO `images[i]` is frame `i`.
  The importer checks that the count equals the file's frame count and skips a
  clip's labels if it doesn't. Every labelled frame is a keyframe, and a gap
  ends the track, so no box is interpolated across frames nobody labelled;
- marks every clip of a folder with **no** label files (e.g. `No_Gun`)
  **negative**. A clip with no labels in a folder that has them is imported
  without ground truth and listed in the output, not taken as "nothing
  happens";
- adds the clip to one test set named after the folder, whose classes are the
  COCO category names. A folder with only `label_*.json` uses that file, and
  the output names it.

Re-running refreshes rows, files and labels in place.

To score several categories as one model class but still split results by
kind, pass `--as-class` and `--tag`. This is how the gun-action set is
imported:

```
docker compose exec web python manage.py import_video_dataset Gun_Action_Recognition_Dataset \
    --as-class gun --tag weapon_type \
    --tag-value Handgun=handgun --tag-value Machine_Gun=rifle \
    --folder Handgun=pistol --folder Machine_Gun=machinegun \
    "--folder=No_Gun=no_pistol(hands)"
```

Every box is labelled `gun`, and each track keeps its kind as
`"tags": {"weapon_type": "rifle"}` in its label file. The match table passes a
track's tags to every box of it, so Tag analytics gets a **weapon_type** box
tag (recall and misses per kind) next to **clip** and **track**.

**Watching the labels.** The Videos tab's **▶ play** page draws every
labelled box over the video, frame by frame, with the track's tags (`gun ·
rifle`). It works for imported labels and Label Studio syncs alike, with a
picker when a clip has more than one set. A strip under the player marks the
frames that have boxes, and you can click it to seek. `,` and `.` step one
frame back or forward.

### Clips a browser can't play

Some sets ship MPEG-4 Part 2 (`FMP4`) inside `.mp4`. OpenCV and the models read
it, but browsers don't ("No video with supported format and MIME type
found"). Re-encoding the original would change the pixels an eval scores, so
`videos.services.playback` writes an H.264 copy to
`data/videos/playback/<filename>` instead. Every player streams the copy when
there is one: the Videos tab, the alerts page, the incident editor and Label
Studio. Evals, frame extraction and inference keep reading the original. The
copy keeps every frame and timestamp, and a copy whose frame count doesn't
match is thrown away.

Make copies with **Make browser-playable copies (H.264)** on the Videos tab, or
`python manage.py make_playback_copies --filename-prefix <Set>/`. Clips a
browser already plays are skipped. ffmpeg runs on 4 threads, off CPUs 4–7.

### Class names that differ from the model's

Labels are scored against predictions **by class name**, so `Handgun` labels
against a model that predicts `gun` (or `handgun`) find nothing. The eval form
has the same **Check classes** button as the dataset eval form. It compares the
model's classes with the test set's and proposes a map: case-only matches map
to themselves, and everything maps onto a one-class model's only class. You
edit the map before queueing. It is stored on the run
(`VideoEvalRun.class_map`, `{test-set class: model class or null to drop}`) and
applied wherever ground truth is read: alerts and incidents, the track table,
the match table behind Tag analytics, and marked-incident segments. Skip the
button and labels score under their own names.

## Per-frame accuracy (Tag analytics)

Once a set's labels are synced, a video eval of it is scored frame by frame on
the same **Tag analytics** page dataset evals use — mAP, precision, recall, F1,
the confidence slider, curves, cross-tabs, custom slices and the tiles behind
every number. The run's page and its alerts page carry one **📊 tag analytics —
labels by <annotator>** button per annotator whose labels cover its clips.

Nothing is re-run. The page needs a match table, and the video eval already
holds both halves of one: every prediction down to its floor, and the tracked
boxes. `videos.services.video_matches` joins them into a table of the
trainer's own format and version, so the page's numbers mean what they mean on
a dataset:

- every **scored frame is an image** (`v<video id>_<frame>.jpg`); a frame the
  model failed on is left out;
- its **ground truth** is every track visible on it, drawn by the same
  interpolation rules as above;
- clips **marked negative** count too, labelled or not: their frames hold no
  ground truth, so every detection on them is a false positive and lowers
  precision — the per-frame side of the false-alarm number;
- **classes** are the test set's classes the model also predicts, matched by
  name; anything else is dropped, as a dataset eval does it.

The table is rebuilt on its own whenever a prediction file or a synced label
file is newer than it, so re-syncing the annotator is all it takes.

Video evals get tags no one had to answer: **clip** (frame), **folder**
(frame — the clip's folder on the Videos tab, so false positives on
`no_pistol(hands)` get a precision of their own) and **track**
(box — recall per tracked object, "is it the same gun it keeps losing?"), plus
**brightness** and **contrast**, measured on the very frames the model saw, and
the usual crowding and box-size tags. Tiles and full frames are cut from the
clip on demand and cached under the run.

**Frame quality** (dark / clipped share, entropy, edge density, noise,
blockiness, colourfulness, colour mode) and **box visibility** (local
sharpness, contrast, colour difference, texture similarity… around each tracked
box) come from one CPU pass on the worker: **Measure now** on the page's *Image
measurements* or *Local quality* row (`videos.services.video_measures`). It
decodes every scored frame from its clip once and runs the same formulas as
the dataset passes, writing `frame_quality.json` and `local_quality.json` into
the eval's scoring directory. Frame quality survives a label re-sync; box
values of a relabelled box drop to "not measured" until the pass is re-run.

Not available for video: annotator tag answers, person/pose/hand measures and
the VLM label checks — all of them work on a dataset's image folder and label
files, which a video does not have. The page says so in its Data sources.

## Running one

Video test sets → select one → **Evaluate a model on this test set…**. The model
and pipeline half of the form is the same one every serving form uses (trained
`.pt`, exported artifact or bundle, with the model's own pipeline prefilled), so
the clips go through the geometry the model is deployed with. Three knobs are
this run's own:

| | |
|---|---|
| **Score threshold** | the operating point — where reports start and what the per-clip summary counts. *Not* a cut on what is stored. |
| **Prediction floor** (default 0.05) | the lowest confidence kept on disk. Reports can sweep down to here without running the model again. Must not be above the score threshold. |
| **Frame stride** (default 5) | score every Nth frame — 5 on a 30 fps clip is 6 frames a second. |

Unlike *Run model inference…*, skipped frames are **not** filled in with the
last boxes: a report has to know which instants the model actually looked at,
and a held box is not an observation.

The run takes a snapshot of the set's clips when it is queued, so editing the
set afterwards never changes what a finished run measured. **Stop selected runs**
on the Video evals tab stops one cooperatively; what it already scored is kept.

## What it writes

Nothing is rendered. One JSON-lines file per clip under
`<videos root>/evals/<run id>/<video id>.jsonl`:

- line 1 is a header: video id and name, fps, frame size and count, stride,
  floor;
- then one line per scored frame: `{"f": frame index, "t": seconds, "b":
  [[class, conf, cx, cy, w, h], …], "brightness", "contrast"}`, boxes
  normalized center-xywh. Brightness and contrast are the same measures as the
  dataset image statistics (`fleet.services.measures`), so "night" means the
  same thing on a clip as on a dataset;
- a frame the model failed on is kept as `{"f", "t", "error"}`, so a gap in a
  timeline is explained rather than read as "nothing detected". Five failures in
  a row end the run.

The run's page shows a per-clip summary at the operating threshold: duration,
frames scored, errors, how many frames the model fired on (on a negative clip,
that is the false-alarm frame rate) and per-class counts. Deleting the run
deletes its files.

`t` is `frame index / fps`, exact for constant-frame-rate video. Keep test clips
constant-rate; a variable-rate clip's timestamps will drift.

## Alerts & false alarms

Video evals → a run → **📈 alerts & false alarms**. Nothing on the page runs
the model: every number is recomputed from the stored predictions as you move
the controls, and the controls live in the URL, so a view is a link.

**The alert rule.**

| | |
|---|---|
| **Confidence** | a frame is *positive* when it holds a box at or above this — down to the run's prediction floor. |
| **k of n frames** | an alert *fires* while at least k of the last n **scored** frames are positive. The page prints the window in seconds (n × stride ÷ fps), since that is what it means on a camera. k = n = 1 is "every positive frame alerts". |
| **Merge gap** | events closer than this many seconds are one event — one incident, one page. |
| **Minimum box area** | as a share of the frame; drops the far-away specks a deployment would ignore. |
| **Classes** | which classes may raise an alert. |

Consecutive firing frames make one **event**, from the first firing frame to the
last plus one scored-frame interval. A frame the model failed on is never
positive: an outage reads as quiet, not as an alert.

**False alarms** are events on clips marked *negative* — there, every alert is
wrong. The page shows negative footage, false alarm count, **false alarms per
hour**, and the share of negative footage spent under an alert; alerts on clips
not marked negative are counted but not judged, since without labels an alert
there may be a real detection.

**False alarms per hour against confidence** sweeps the confidence (0.05 steps
from the floor) with the rest of the rule held, so "how low can the threshold go
at under one false alarm an hour" is read off one curve. Click a point to move
the threshold there. **False alarms by class** says which class cries wolf.

**Per clip** — click a row:

- a **timeline strip**: the best qualifying confidence per scored frame
  (max-pooled, so a one-frame spike stays visible), the threshold, alert events
  shaded, failed frames ticked. Hover for the value, click to seek;
- the **clip itself**, with the stored boxes that pass the current rule drawn
  over it as it plays — the boxes are drawn by the browser from the prediction
  file, not burned in, so they follow the rule as you change it;
- every **alert** as a card: the frame at its peak with its boxes, time span,
  classes and peak confidence. Click one to play from just before it.

Implementation: `videos.models.VideoTestSet` / `VideoEvalRun` /
`VideoAnnotationProject` / `VideoSegment`, `videos.services.video_segments`
(marked incidents), `videos.services.video_labels` (Label Studio setup,
sync, interpolation), `videos.views.ls_stream`, `videos.services.video_matches`
(the match table) and `videos.services.video_tag_analysis` (the page's video
kind),
`videos.services.video_eval` (the run), `videos.services.video_analytics` (the
rule, events and report), `videos.jobs.run_video_eval`,
`videos/static/videos/video_eval_analytics.js` (the page — it draws, it does not
compute the rule).

## Section: some clips, at another stride

The alerts and head-to-head pages have a **Section** bar: `clip_kind`
(positive / negative), `clip_q` (name contains, `|` for alternatives; the group
chips set it to `pistol ·` etc.), `clips` (ids) and `stride`. Every data, sweep
and rule-search request carries them (`videos.admin._section`).

`stride` re-scores the stored predictions as if the run had looked at every
Nth frame — frames are thinned on read (`video_analytics.scored_at`), nothing
re-runs. It must be a multiple of each run's own stride. Use it to put runs that
ran at different strides on the same footing: a stride changes catches and
false alarms about as much as a model does, and a k-of-n window spans
k·stride frames.
