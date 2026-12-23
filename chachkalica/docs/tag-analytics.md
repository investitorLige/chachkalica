# Tag analytics

Where does the model actually fail — at night, in the rain, on the boxes an
annotator marked occluded, on the small ones, in the crowded frames? An eval
answers one number for a whole dataset; **Tag analytics** re-scores that same
eval over slices of it, including arbitrary intersections of them.

Slices come from two places:

- the dataset's [annotation tags](annotation-tags.md), answered by annotators;
- **computed tags**, measured from the eval itself and needing no annotation at
  all — so this page is useful on a dataset nobody has tagged.

Fleet → any eval list → select one eval → **Tag analytics…**. It is also a
button on each column of the "Analyze / compare" page, which additionally has a
**Per-tag comparison** section: one tag, one metric, one column per compared
eval.

Video evals are scored here too, frame by frame against a test set's tracked
labels — see [Video evals](video-evals.md#per-frame-accuracy-tag-analytics).

## Computed tags

| tag | scope | what it is | what it costs |
|---|---|---|---|
| **crowding** | frame-wide | ground-truth boxes sharing the frame | nothing — it is in the match table |
| **box size** | box-wide | the box's linear size as a fraction of its frame | nothing, on a table that records geometry |
| **brightness** | frame-wide | mean luma of the frame | one image pass, no GPU |
| **contrast** | frame-wide | the frame's 5th–95th percentile luma spread | the same pass |
| **person size** | box-wide | how big the person this box belongs to is | one GPU pass over the frames |
| **pose** | box-wide | standing / sitting / lying | the same pass |
| **torso angle** | box-wide | how far that person leans from upright, 0° to 90° (flat) | the same pass |
| **hip flexion** | box-wide | how bent they are at the hip, ~90° seated to ~180° straight | the same pass |
| **keypoint visibility** | box-wide | share of their 17 body joints the pose model could see | the same pass |

The first two cost nothing at all: they are read straight off the match table,
so they work on every eval that exists — crowding on any table, box size on one
written by a build that records geometry (older evals get it from **Build tag
analytics data**, which rebuilds from the predictions already on disk).

The rest need a pass over the images, run once per dataset and reused by
every eval of it afterwards — including evals that finished months ago.

### The two measuring passes

**Image statistics** (brightness, contrast) is a decode and a histogram per
frame. No GPU, no trainer, no model: *Datasets → Measure image statistics*, or
the **Measure now** button on this page's Data sources row. It depends only on
the images, so one pass serves every annotator's labels and every eval.

**Box statistics** (person size, pose and the posture angles) needs the trainer's GPU: a person
detector and the RTMO posture engine over each frame. It is keyed to *one label
set*, because its rows are line numbers in those `.txt` files, so start it from
the eval whose labels you want measured. It takes the trainer's single job slot
for its duration, so queued evals wait. It runs over **every** frame, including
the ones with no labels at all: a person standing in an empty frame is the only
evidence there is that the model was right to say nothing about them.

Where the person boxes come from, in order: the pipeline's own person detector
if it has one (so "person size" means the crop the model actually saw), else the
dataset's own `person` labels, else the posture engine's own detections — it is
a person detector too. The pass records which it used, and the page shows it.

The pose label is three thresholds over the posture engine's joint angles, and
the pass keeps the angles too, so they draw as curves where the label can only
draw three bars. An angle whose joints the engine could not see (hips under a
desk, say) is left *unmeasured*, never 0° — 0° is a reading, "upright". Box
measures from before the angles were recorded show them as unavailable until
the pass is re-run.

A box the pass found no person around gets the named bucket `(no person)`,
which is *not* the same as "not measured": the pass looked and found nobody,
and on a person dataset that bucket is mostly the small and occluded people the
detector missed — often the interesting slice.

The pass also keeps the **people themselves** — each one's box, posture and
size, and which person every ground-truth box was attributed to. That is what
makes the per-person section below possible: "these two helmets are on the same
standing man" cannot be recovered from two rows that each say only "standing".

Continuous measures (everything but pose) are cut into **terciles** over that eval's own population,
and the cut points are printed under the tag, because a bucket called "low"
means nothing without the number behind it. The cuts fall *between* distinct
values, never through a tie: on a dataset where most frames hold exactly one
box the 33rd and 66th percentiles are both 1, and a naive tercile would render
an empty middle bucket that reads like a bug. Where a measure takes too few
distinct values to split in three it is split in two and says so; where it takes
one, it says it cannot slice at all rather than showing a single full-width row.

### Geometry, hands and visibility

Four more families of computed tags, all per box, all measured from the ground
truth and the frame -- never from the evaluated model's predictions, so they can
explain a miss without being caused by one. Every one has a description on its
card (hover the title) saying what it is, how it is computed and where it
misleads.

| family | tags | needs |
|---|---|---|
| **model input** | effective size, effective short / long side, view coverage | an eval run from now on (match table version 4 records `frames.views`) |
| **layout** | aspect ratio, edge clearance, touches edge, off-centre, object overlap, overlap with labelled person | a version 4 match table -- *Build tag analytics data* rewrites an old one, no GPU |
| **on the person** | size on person, height on person, side offset on person, distance to person, share inside person, person crowding | box measures + version 4 table |
| **hands** | wrist distance (border and centre), wrist confidence, hand contact, hands nearby, arm extension, elbow angle, wrist height, hand ambiguity, distance to torso | box measures **version 4** (it keeps the joints) + version 4 table |
| **box visibility** | local sharpness, gradient energy, context / relative sharpness, box luminance, luminance difference, local contrast, edge contrast, colour difference, texture similarity, context clutter / entropy, box dark / clipped share | *Measure local quality* (CPU, on the worker) + version 4 table |
| **frame quality** | dark share, clipped share, entropy, edge density, noise, blockiness, colourfulness, colour mode | *Measure image statistics* (re-run: the pass is at algorithm version 2) |

**Effective size** is the one to start with on small weapons. A 36x12 px pistol
in a 1920x1080 frame is 12x4 px to a model that letterboxes to 640, and 30x10 to
the same model run on a person crop. Every eval now records, per image, each
region the model was run on -- the whole frame, each tile, or each person crop --
and the scale it resized that region by, asked of the adapter itself
(`friendy_chachkalica/input_geometry.py`: every architecture resizes
differently, so the rule is never re-derived). A box is measured through the
view that holds most of it (ties to the larger scale). One no view holds at
least half of falls in **(not shown to the model)**: on a person-crop pipeline
those are stage-one failures no second-stage model can recover, and it is the
first bucket to read. Divide the short side by the detector's stride (8 for a
YOLO P3 head) for "feature cells across". Pixels are not information:
interpolation and blur are not counted.

**People and hands** use the measures pass's people (the pipeline's own person
detector where it has one) and the posture engine's joints. Distances are in the
wrist owner's box long side, so a near and a far person compare. Wrists under
the engine's own 0.3 confidence are unseen, never "far"; a frame whose people
were measured but whose wrists could not be seen is **(no visible wrist)**, and
a box on nobody **(no person)** -- both observations, not gaps. Proximity is
not proof of holding: hand ambiguity says how much it would be a guess.

**Box visibility** compares the box with a ring of context around it (each side
padded by half the box's long side, cut to the frame). A box is not a mask, so
contrast measured "inside the box" includes background and understates a thin
object's own contrast. Boxes under 64 pixels (or with a ring under 64) are
**(too few pixels)** rather than a number, because a 3x3 crop's sharpness is
noise. The values sit beside the labels in `auto_local_quality.json` with each
box's corners, and are dropped for any box whose corners have moved since.

**Frame quality** adds what mean brightness hides: crushed blacks and blown
whites, Immerkær's noise estimate, the 8x8 block grid of JPEG-style codecs
(blind to most H.264/H.265 damage, which is not 8x8), and colourfulness, whose
cut at 3 gives **colour mode**. Monochrome means the pixels carry no colour --
an IR camera and a grey scene shot in colour look the same without metadata.

Formulas and parameters are versioned (`box_geometry.VERSION`,
`image_quality.VERSION` / `PARAMETERS`, recorded in each sidecar). Everything
here flows into the curves, the error-driver models, cross-tabs, custom slices
and the image tiles like any other measured tag.

## Nothing is re-run

The page loads in milliseconds and costs no GPU, because the model is never
asked anything. Every eval writes a **match table** next to its predictions —
one row per prediction (its score, its best same-class ground-truth box, and
how much they overlap) and one per ground-truth box — and the page re-scores
that table over whatever subset you name.

That works because matching is *per image* and independent of the confidence
cut:

- a prediction's verdict only ever involves boxes in its own image, so dropping
  images cannot change the verdict of the ones that stay;
- matching runs in descending score order, so raising the cut can only remove a
  claimant, never hand its box to someone else.

So re-sorting the rows by score and walking them reproduces the trainer's own
accumulation — for the whole dataset or for any part of it.

**The page proves this to you on every load.** With no filter applied it must
reproduce the eval's stored mAP50, mAP50-95, precision and recall exactly, and
it prints the comparison. On a 13,374-image eval the largest disagreement is
6×10⁻⁸ — float32 against float64, nothing else. If it ever disagrees by more,
the banner turns red and says the slices are not to be trusted, rather than
quietly showing numbers built on a broken aggregation.

### The match IoU

The **match IoU** bar near the top of the page (it stays pinned while you
scroll) sets how much a prediction must overlap a labelled box to count as
finding it, from 0.05 to 0.95. Every number, chart, table and gallery on the
page is re-scored at that IoU: the headline tiles, the per-tag tables, the
curves, the scorecard, the cross-tabs and the partial-detection breakdown. The
*What drives errors* page has the same control. Releasing the slider reloads
the page at the new IoU (`&iou=` in the URL) and keeps your scroll position.

Nothing is re-run here either. Each match-table row stores the prediction's
best same-class IoU, not a hit-or-miss verdict, so matching at 0.3 is the same
greedy, score-ordered match the page already does at 0.5. Below the trainer's
lowest threshold (0.5) the trainer never scored like this, and the bar says
the number is a *what-if*. When the IoU is not 0.5, mAP is labelled `mAP@0.30`
(for example) and the stored-metrics check is switched off, because the stored
metrics were scored at the eval's own IoU. mAP50-95 does not move: it is always
the average over the eval's own thresholds.

## Three populations, three metric sets

This is the one thing worth understanding before reading the tables. A tag does
not just select a slice — it selects *what kind of thing* the slice is made of,
and that decides which metrics can honestly be computed.

A **frame tag** selects images. A slice of images is a small dataset like any
other, so it gets the whole metric set: mAP50, mAP50-95, precision, recall, F1,
per class.

A **box tag** selects ground-truth boxes — and a *prediction* carries no tags.
A false positive is a box the model invented; there is no annotator answer
attached to it, so it cannot be charged to "occluded" rather than to "clear".
Precision and mAP are therefore not defined for a box-tag slice and the page
does not print one. What is measurable is whether each tagged box was found,
and how well:

| | |
|---|---|
| **recall** | share found, at the eval's operating confidence and IoU 0.5 |
| **recall (mean IoU)** | the same, averaged over every IoU threshold — sensitive to loose boxes |
| **mean IoU** | how tightly the found boxes were found |
| **mean conf** | how confident the model was about them |

A **person tag** — `pose`, `person size` and the posture angles — selects *people*, and this is the
population where precision comes back. See the next section.

Mixing them is allowed and is usually the interesting question: *occluded
boxes, in rainy frames*. The most specific scope wins: a frame clause narrows
the images, which narrows the boxes and the people; a person clause makes the
whole slice a set of people; a person clause paired with a box clause keeps the
people who own at least one box the box clause selected.

## People: the population where a false positive has an owner

A box tag can only ever describe somebody who was carrying something worth
labelling. There is no row for the man lying down with no weapon on him, which
is exactly the row a precision needs.

So the people themselves are the population. Every person the box-measures pass
found is one row, and every class is one yes/no question asked twice of them —
*is there a helmet on this person in the labels*, and *did the model say there
was*, at the eval's operating confidence. That cross-tabulates:

| | model says yes | model says no |
|---|---|---|
| **labels say yes** | hit | miss |
| **labels say no** | false alarm | correct reject |

which gives **precision**, **recall**, **F1**, **specificity** and **accuracy**
per `pose = lying / standing / sitting` and per person-size tercile. The
headline numbers are micro-averaged over the classes, so every person-class
decision counts once and slices holding different class mixes stay comparable.

A prediction is attributed to a person by the same rule the ground truth was:
containment (≥ 0.7 of the box inside the person), or IoU (≥ 0.5) when the box
is itself a person, ties to the smallest qualifying person. Scoring one side by
containment and the other by IoU would compare two different notions of "on
this person".

### Boxes on nobody

The per-person tables are a closed accounting of *people*, which makes them
silently **not** an accounting of boxes. A weapon on the ground, or one worn by
somebody the person detector walked past, belongs to no row in them. Those are
counted in their own panel and scored on the one thing they support — was the
box found — so a model cannot look good on people while missing half the
objects in the dataset. Three reasons a box has no person are kept apart,
because they call for different actions:

| | |
|---|---|
| **on nobody** | the pass looked and there was no person there — a finding |
| **not measured** | the pass never saw that frame — run it |
| **drifted** | labels and sidecar disagree about which box is on which line — re-run the measures pass |

Predictions above the operating confidence are accounted for the same way, plus
a fourth case: a prediction whose record never stored a frame size carries no
box in the match table at all, which no re-run of the measures pass will fix.

### What it needs

Both halves, or the section prints the reason instead of a table:

- **person boxes** — box measures at sidecar version 2 or later. Version 1 kept
  only each box's pose, not the person behind it, so re-run *Measure box
  statistics*.
- **prediction boxes** — match table version 3 or later. Earlier tables record
  a prediction's outcome but not where it was, so it cannot be placed on
  anybody; run *Build tag analytics data* to rewrite the table from the saved
  predictions (no GPU, no re-inference).

Where either is missing, the person tags stay box-scope and give the
recall-side view they always did — an eval does not lose a tag by being old.

## The page

- **Data sources** — what the page had to read and what each gap costs. The
  match outcomes are the only hard requirement; a missing tag sidecar removes
  some tags, not the page.
- **Coverage** — how many of the eval's images carry answers at all, and
  anything that did not line up (see *When the join breaks* below).
- **Whole dataset** — the baseline every row is compared against.
- **Partial detections** — why each missed box was missed and what each false
  positive is. A box around only part of an object (the slide of a pistol)
  has IoU under 0.5 with the labelled box, so the eval books it as a miss *and*
  a false positive; this section puts the two back together. A missed box is
  **partial** when a same-class prediction lies ≥ 80% inside it and is
  smaller, **oversized** when one covers ≥ 80% of it and is larger,
  **shifted** for any other overlap, and **unseen** with none. False positives
  are sorted the same way (plus *duplicate* of a found box, and *background*).
  Alongside: recall if pieces counted as found, the predicted ÷ labelled area
  ratio of found boxes and of pieces, and the partial rate along box size. The
  match table stores a labelled box's size but not its position, so the
  overlap is solved from the stored IoU (I = IoU·(Ap+Ag)/(1+IoU)) rather than
  measured — exact, but only against each prediction's *best* same-class box.
  *Detections by match IoU* has two sliders, match IoU and confidence (0.05
  steps from where prediction boxes were stored, plus the eval's own), both
  scored server-side over the full grid so sliding only redraws.
  Needs prediction boxes (match table version 3).
- **One table per tag** — every value scored, with a signed gap against the
  whole dataset so an outlier is visible without arithmetic.
- **People** — the per-person confusion above, its per-pose and per-size
  breakdowns, and the *Boxes on nobody* panel. Boxed off from the rest of the
  page on purpose: a precision read out of this section and a recall read out
  of a box table do not share a denominator.
- **All tags** — every value of every tag on one grid, shaded worst → best down
  each column *within each tag*. Scaling the shading across tags would just make
  the darkest cell whichever tag happens to hold the dataset's hardest slice.
  Each tag is banded under its own population and scored on that population's
  metrics, dashing the columns it cannot answer — a box band has no precision, a
  person band no mAP. A **confidence slider** re-scores the whole grid at any
  operating point down to the match table's score floor; nothing is re-run for
  it, because every prediction above that floor is already on disk. The mAP
  columns are marked as the ones the slider cannot move: average precision
  integrates the whole curve, so a confidence cut does not change it.
- **Cross-tab** — pick two tags and a metric, get the grid. Cells are
  intersections, shaded from the grid's own worst cell to its best; an empty
  combination stays blank rather than disappearing, because "there are no rainy
  night frames" is itself worth seeing.
- **Custom slice** — add as many `tag = value` conditions as you like. This is
  the one that answers three-way questions the fixed tables cannot.
- **Tags with no data here** — every tag that exists but cannot slice this eval,
  with the reason and the fix. A tag defined on the dataset but never synced, an
  option nobody has picked, a measure this eval's match table is too old to
  carry: all of them are listed rather than silently omitted, because "what
  could I have cut this by?" is the question the page exists to answer.

A declared option nobody ever picked renders as a **zero row**, not as nothing:
"no annotator marked a single frame `heavy`" is a finding about the labelling
job.

A frame slice holding no ground truth at all — the empty frames, which crowding
gives you a bucket of — reports its predictions and precision but says *mAP
undefined* rather than printing a mAP of 0.0000. A mean over no boxes is not a
score.

Every value of a multi-select tag counts independently: an image answering
`weather = rain, fog` is in both the rain group and the fog group.

Images or boxes with **no answer** for a tag become their own `(unanswered)`
group rather than vanishing. "The model is worse on the frames nobody tagged"
is a finding about the annotation job, and dropping them silently would hide
it.

A free-text tag keeps only its most common answers as groups — a tag with one
distinct value per image is not a grouping.

### Seeing what is in a bin

Every number on the page can be opened to show the images behind it:

- a **curve point** or a **grey distribution bar** under a measured tag's chart
  (its range is shaded on both charts while the panel is open);
- a **row of a tag's table**, a **row of the All tags grid** (scored at the
  slider's current confidence), a **cross-tab cell**, and the **custom slice**
  ("Show the images").

The panel opens under what was clicked and lists the entries **worst first**:
for frames, missed boxes plus false positives; for boxes, missed before found;
for people, wrong per-class calls. "Errors only" narrows it to those. A box or
person tile is a crop outlined green (found / right) or red (missed / wrong); a
frame tile is the frame. Clicking a tile opens the whole frame with every
labelled box (green found, red missed) and the model's boxes at the eval's
confidence (blue matched, orange false positive), plus every tag value that
frame, box or person carries. ← / → walk the loaded tiles, Esc closes.

The entries are exactly the population the number was computed on. A point
or bar is re-cut on the server from the same bins, never from the page's
rounded edges. A table cell is resolved from its tag/value clauses the same way
its score was (`tag_curves.measure_members` / `slice_members`). Frames are
found again by basename in the dataset's image tree; a basename that occurs in
two subdirectories cannot be shown, the same refusal the measures join makes.

### Asking a VLM whether the labels are right

A bad bucket is sometimes the model's fault and sometimes the annotator's. The
panel's **Verify through VLM** button asks a vision-language model (any row
under *VLM → Models*) to judge the labels on every frame in the selection —
the whole bucket, not just the loaded page, capped at the 300 worst entries'
frames. Each frame is sent with the eval's labels drawn on it and the dataset's
class list, and the VLM answers with a **wrongness score from 0 to 100**, how
many objects it thinks are missing, wrongly labelled or loosely boxed, and a
one-line reason. The work runs on a worker; the panel shows progress and, once
done, re-sorts the tiles **by wrongness, worst first** (the "sort by VLM
wrongness" toggle switches back). Each judged tile carries its score; the
lightbox shows the reason. A frame already judged by the same model on the same
label file is not asked again.

The score is the VLM's own estimate, not a measurement: treat it as a way to
rank what to look at first.

**Tags are verified in the same pass.** Where the labels carry
[annotation tags](annotation-tags.md), the VLM is also asked every frame-wide
tag, and every box-wide tag for each box of the classes that tag is tied to —
*without* being shown the annotator's answers, so it cannot simply agree with
them. Boxes are numbered on the image it sees ("1 gun", "2 gun"…), and box *n*
is row *n − 1* of the label file — the same row the sidecar and match table
use. Answers are coerced to the widget's own type (choices matched onto the
declared ones, ratings clamped to the scale), and box tags are asked for at
most the first 20 boxes. In the lightbox the tag list gains a **VLM** column
beside the annotator's answer: ✓ green where they agree, ✗ red where they
don't. Free text is shown side by side unmarked, since two wordings of the same
scene rarely match. A frame judged before tags were asked about is asked again
on the next Verify.

**The GPU is handed back when the work is done.** When a Verify batch or a
re-annotation finishes and no other VLM work is queued or running, the worker
tells the backend to unload the model (`POST /unload`), so a 31B model does not
sit on a GPU the trainer shares. A batch queued back to back keeps it loaded.

From the lightbox, **Re-annotate through VLM** replaces that frame's label file
with the VLM's own boxes. Only Qwen2.5-VL and Gemma 4 can answer with
coordinates, so only they are offered for this. For Qwen the frame is resized to
a size its processor leaves alone (sides a multiple of 28) so the pixel boxes it
answers with map back exactly; Gemma answers on a 0–1000 grid over the frame
(`[ymin, xmin, ymax, xmax]`), which needs no resizing.
The file keeps its dialect (`width height` header or plain YOLO). Polygons are
replaced by boxes. The annotator's original is stored, and **Restore annotator's
labels** puts it back byte for byte (or removes the file if there was none).

A re-annotation is written to the label set this eval was scored against, but
the eval itself is **not** re-scored. So the page flags it:

- a banner at the top lists every re-annotated frame of this eval;
- every bucket holding one gets a ⚑ with the count, on tag tables, the All tags
  grid and chart cards;
- its tiles are badged and outlined magenta, and the full frame draws the VLM's
  boxes in magenta over the original found/missed ones.

Tiles and found/missed colours keep using the **original** labels, because the
match table's row numbers index those. Re-run the eval to score the new labels.
Per-box annotation tags and box measures on a rewritten frame no longer line
up with its rows, and the next rebuild drops them for that frame (see "When the
join breaks"). An annotator label set synced from Label Studio is overwritten
by the next sync unless the change is made there too.

Reviews are stored per frame per label set (`vlm.VlmLabelReview`), so another
annotator's labels on the same frame are judged separately.

## Test sets

Every way of queuing an eval takes several test datasets: Models → *Evaluate…*
(multi-select), Datasets → *Evaluate a model on these datasets…* (select
several rows), and an experiment with more than one `test` dataset (each
trained model is evaluated on all of them after training; the trainer's own
in-run test pass still takes only the first). Each dataset becomes an ordinary
eval of its own — its own page, hard images, compare, promote — and the evals
of one request share a `test_group`.

The page of any eval in a group gets a **Test sets** section: every set's
mAP50, mAP50-95, precision, recall and F1 side by side (best and worst per
column marked), then two summaries:

- **All sets pooled** — the sets' match tables concatenated and scored as one
  eval over the union would be. Same property as every slice here, run the
  other way: matching is per image, so appending one set's rows to another's
  changes no verdict. Checked on real evals (5,040 images, 700k predictions)
  split into two sets and pooled back: identical to the last bit. Refused when
  the sets were scored in different class spaces or at different operating
  confidences, rather than blended.
- **Mean of sets** — each set weighed once, so a small hard set is not drowned
  out by a big easy one. A gap between the two rows is itself worth reading.

Below, a per-class grid (AP50 · recall · gt boxes per set). A set still
running, errored or without a match table stays a row saying so.

## Getting the data

One file is required; the page names anything else that is missing and says
what it costs.

**The match table** (`eval_matches.json`, or `predictions_matches.json` for a
chachak pipeline eval) is written by every eval from now on. Version 4 adds
ground-truth corners, each prediction's best overlap with another class's box,
and the model's views; a rebuilt older eval gets the first two, but not the
views, because its predictions file never recorded how the model resized. Older evals have
none: select them and run **Build tag analytics data** — it rebuilds the table
in the trainer from the `*_predictions.pt` the eval already saved plus the
labels on disk. No checkpoint is loaded, no image is decoded, the GPU is never
touched: rebuilding the 13,374-image eval above takes **5 seconds** and
produces a 25 MB file.

That is the only hard requirement: with no match table there are no images and
no ground-truth rows to score. Everything below is optional, and its absence
costs tags rather than the page.

**The tag answers** (`annotation_tags.json`) are written into the dataset's
label directory by `fleet sync` — see
[Annotation Tags](annotation-tags.md#where-the-answers-end-up). The page looks
for them next to whichever labels *that eval scored against*, so an eval on
annotator output reads that annotator's answers and an eval on source labels
reads the promoted ones.

An eval whose thresholds the rebuild cannot recover — one old enough that its
stored metrics predate `operating_nms_threshold`, or that swept for a best-F1
confidence rather than using a fixed one — will rebuild fine and then fail the
agreement check. That is the check working: re-run the eval instead.

## When the join breaks

Frame answers join by image filename. Box answers join by **row** — the box's
line in its `.txt` — because a geometry-only format leaves nothing else to join
on. The sidecar stores each row's class id beside it, and the page checks it
against the ground truth it is about to attach the answer to.

If they disagree, the labels and the answers have drifted apart: the dataset was
relabelled, a different annotator's output was promoted over it, or a `.txt`
was hand-edited after the sync. That image's *box* tags are then dropped rather
than attributed to whatever box now sits on that line, its *frame* tags are
kept, and the count appears under Coverage. Re-sync the annotator's project to
line them up again.

## Reading small slices

A slice of fifteen boxes has an mAP with three decimal places and no
information. Anything under 30 ground-truth boxes is flagged on the custom-slice
result. Cross-tab cells carry their population for the same reason — a dark
green cell over four images is not a finding.

## Section: scoring only part of the eval

The **Section** bar at the top of Tag analytics (and What drives errors) narrows
the whole page to the frames and boxes you pick, before anything is scored. It
lives in the URL as `scope=[[tag, op, value], …]` (conditions ANDed) plus
`scope_frames=1`, so a section is a link.

- Named tags take `=`, `!=` and `in`; measured tags also take `>`, `>=`, `<`,
  `<=` and `between`, on the raw value (box sizes in pixels, fractions entered
  as percentages).
- **Frame conditions** (scene, source dataset, crowding, brightness…) drop
  frames exactly, like `?source=`.
- **Box conditions** (weapon type, occlusion, box size…) follow COCO's
  area-range rule: boxes outside the section are ignored, and so is every
  prediction that found one at the eval's lowest IoU threshold or above. False
  alarms that found no box carry no box tag, so they stay on every frame unless
  *Only frames that contain a matching box* is ticked.
- The index is rebuilt over what is left, so tercile buckets are re-cut inside
  the section. The bar's choices always come from the whole eval.

Code: `tag_analytics.apply_scope` / `ignore_boxes`, wired in
`eval_pipelines.admin._load_tag_analysis`; tests in `training/tests_tag_scope.py`.
