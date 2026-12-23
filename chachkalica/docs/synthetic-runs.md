# Synthetic runs — generated images from the generation box

Images are generated on a separate machine (192.0.2.34 in the examples), scored
against a detector and delivered as a folder. The **Synthetic**
area of the console shows each delivered run and how the detector did on it:
missed, found below 0.85, and already known. It slices the misses by every
attribute, gun size and metric the run records, compares the run with earlier
runs, and migrates the frames you choose into a dataset here.

```
 generation box                                          this box
 ─────────────────────                                    ────────
  gen scripts ── write ──► delivery/<run>/                Synthetic → Runs
                             run.json                       ▲  sync (list + manifests)
                             frames.jsonl                   │  thumbnails (cached here)
                             images/…                       │  migrate (tar of chosen frames)
  chachkalica-node ── /synth (read-only mount) ─────────────┘
```

Nothing runs on its GPU for this. The node only reads the folder.

## The format

A run is a folder with two manifest files next to its images. The generation scripts write
them with `buildnode/synth_kit/chk_synth.py`, a single file with no
dependencies; its docstring has a full example. Check a folder by hand with:

```bash
python chk_synth.py validate delivery/07.12.2026_aimed_100
```

A run shows up only once `run.json` exists. The writer creates it last, so a
script that crashes leaves a folder listed as "no manifest yet", never half a run.

### `run.json`

| field | what | used for |
| --- | --- | --- |
| `schema` | `"chk.synth/1"` | |
| `title` | "One hundred aimed frames" | list, page title |
| `created` | ISO time | ordering, history |
| `summary` | a paragraph: the recipe | top of the page |
| `notes` | a reading of the numbers (plain text) | under the counts |
| `scenario`, `round`, `tags` | `"aimed"`, `8`, `["handgun", …]` | grouping runs |
| `generator` | `{model, label, lora, steps, cfg, width, height, seed, …}` | "How it was made"; `width`/`height` are the default frame size |
| `detector` | `{name, weights, script, threshold, classes, target_class?}` | what counts as a hit |
| `thresholds.known` | `0.85` | the "already known" cut |
| `band` | `{metric, min, max, label, unit}`, e.g. target height 20–45 % | the outside-the-band count and slice |
| `dimensions` | `["weapon", "aim", "scene"]` | slices listed first (any others still appear) |
| `cast`, `source`, `links`, `parent` | free-form | "How it was made" |
| `timing` | `{duration_s, failures}` (written by the kit) | header |

### `frames.jsonl`, one line per image

| field | what |
| --- | --- |
| `id` | `"up_001"` (defaults to the file stem) |
| `file` | path inside the run, `images/up_001.png` |
| `attrs` | anything that describes the frame: `scene`, `people`, `weapon`, `pose`, `aim`… Strings become one slice row per value. Numbers are binned. |
| `metrics` | measured numbers, e.g. `target_height_pct`. Binned into slices. |
| `detections` | `[{cls, conf, box: [x1, y1, x2, y2]}]` in **pixels**. Empty = a miss. |
| `labels` | optional boxes known to be right (same shape, no `conf`): from the generator's layout, or checked by hand |
| `score` | optional; otherwise the best detection of the target class at or above the threshold |
| `prompt`, `seed`, `width`, `height`, `failed`, `error`, `extra` | optional |

Buckets: no hit = **missed**; a hit under `thresholds.known` = **low**; at or
above it = **known**. A `failed` frame is counted apart.

## What the page shows

- **Counts** match the generator's reports: missed, found below 0.85, already known, the
  share of the batch that carries signal, and how many frames fall outside the band.
- **Where the misses sit**: one table per slice, sorted by how far apart its rows'
  miss rates are, so the slice that explains the misses comes first. Click a row
  to filter the frames.
- **Gun size**: gun width as a share of frame width (the same bands as the
  gun-model brief) and box area. The box comes from, in order: the manifest's
  `labels`, then the dataset's labels once the frame has been migrated and
  labelled, then the detector's box. A missed frame without labels has no box,
  so it sits in "size unknown" until someone labels it. Migrate the misses and
  label them, and their sizes fill in.
- **Against the other runs**: signal and miss rate for every run, oldest first.
- **Frames**: filter by bucket or slice, open one (← → to step), reject the bad ones.

## Migrating

**Migrate to dataset…** (or select frames, then **Migrate selected…**) copies
frames into a new or existing local dataset in the current project. The default
is missed + low, never rejected or failed frames. What it writes:

- `images/<run folder>__<file>`
- `labels/<stem>.txt` with the detector's boxes (or the run's `labels`) as starting
  labels, for every frame that has a box. **A missed frame gets no label file.**
  An empty file would mean "no gun here". It arrives unlabelled instead, which
  is where it belongs.
- `image_sources.json` / Image sources: origin `synth-<run folder>`, so analytics
  on a later merge can still split by run.
- `synthetic.json`: per image, its run, frame id, bucket, score, attributes and metrics.

Running the same migration again skips frames already in the dataset, and an
existing label file is never overwritten.

## Launching from Chackalica

**Synthetic → Generate** and **Synthetic → Score** start runs on the generation
box from the console. They are two separate steps on purpose: a generation
delivers an **unscored** set, and a scoring runs a detector over a set. A set can
be scored again with another detector or threshold whenever you like.

```
 Generate form ──► /api/synth/jobs ──► node POST /synth/jobs ──► spool/jobs/<id>/job.json
 (template expanded                                                      │
  into one prompt                         chk_runner.py on the gen. box  ◄┘
  per image here)                           └─ its chk_generate.py --params params.json
                                                 └─ delivery/<folder>/ (scored: false)
 Score form ──► … ──► its chk_score.py ──► frames.jsonl rewritten, run.json "scorings" += 1
 job page polls the node; when a job ends, its run is synced and opens with the new numbers
```

The node never runs anything itself. It writes the job into a spool folder
(`/var/lib/chachkalica-synth` on the box, mounted read-write at `/synth-spool`).
**`chk_runner.py`**, which the engineer starts as himself, runs **his** scripts
with the job's params, one job at a time, in its own Python environment.
`buildnode/synth_kit/RUNNER.md` explains how to set it up, including a systemd
user unit.

### The prompt template

A generation's prompt is a template with `{slot}`s, plus a list of values for
each attribute (`scene`, `weapon`, `aim`…). Chackalica expands it **before**
sending (`synthgen/services/launch.py: expand`), so the script only renders what
it is told, and every frame's attributes are known here for slicing the misses:

- **every combination** × N: the full grid of attribute values, N times each (optionally shuffled);
- **random draws**: N frames, each attribute drawn at random (seeded, so it can be repeated).

Seeds are consecutive (`seed + i`) or drawn from the seed. Slots work in the
negative prompt too. An attribute that is not in the template still tags the
frames, and the form warns about it. A run holds at most 5000 images.

### `params.json`, what the scripts get

`chk_synth.load_job()` reads it. Both kinds carry `schema` (`"chk.synth.job/1"`),
`kind`, `job_id`, `folder`, `run_dir` (added on the box: `<delivery>/<folder>`),
`job_dir`, `progress_file` and `extra` (free JSON from the form).

**generate**

| key | what |
| --- | --- |
| `run` | `{title, summary, scenario, round, tags, parent}` |
| `generator` | `{model, label, lora, lora_scale, steps, cfg, width, height, seed, sampler}` |
| `prompt` | `{template, negative, attributes: {name: [values]}, mode, repeats, count, seed_mode, shuffle, dimensions}`, the recipe as typed |
| `frames` | `[{id, prompt, negative_prompt, seed, attrs}]`, one entry per image to render |

`RunWriter.from_job(job)` fills `run.json` from these, with `"scored": false`.

**score**

| key | what |
| --- | --- |
| `detector` | `{name, weights, script, threshold, classes, target_class}`; `weights` is a path on the box |
| `known_at` | the "already known" cut |
| `band` | `{metric, min, max, label, unit}` or `null` |
| `only` | `"all"` (re-score everything) or `"unscored"` |

`ScoreWriter.from_job(job)` rewrites `frames.jsonl` with the new detections and
sets `detector`, `thresholds`, `band` and `"scored": true` in `run.json`. It also
appends to `run.json`'s `scorings`, and keeps a copy of each scoring under
`<run>/scorings/<time>_<detector>/`. A crashed scoring leaves the run as it was.

`buildnode/synth_kit/chk_generate.py` and `chk_score.py` are complete templates.
He fills in `generate_image()` and `detect()`. With `CHK_FAKE=1` they make
placeholders, so the whole loop can be tested from the console first.

### In the console

- **Generate** (list → **New generation**): the box with its runner's state, the run's
  identity, generator settings, the template with its attributes, and a live
  preview of the image count and the first prompts.
- **Score** (list → **New scoring**, or **Score this set…** on a run): pick one or more
  sets on the box (unscored ones first), the detector and its thresholds, and the band.
  This queues one job per set.
- **Job page** (`/synth/jobs/:pk`): state, progress, the script's log (live), what
  was sent, and Cancel. Its buttons are **Generate again** / **Score again**
  (the form, pre-filled), **Score this set**, and **Open the run**.
- **A run page** of an unscored set says so, and offers **Score this set…**. A
  scored run lists its scorings, newest last.

Job states: queued (waiting for the runner) → running → done / failed /
cancelled. A job the node no longer knows (after a reinstall that lost the spool) is
**lost**. Job states refresh while the job page is open, and with the run sync
(at most once a minute while a Synthetic list is open).

## Setting up the generation box

1. Build the node blob (`NO_DS=1 buildnode/make_blob.sh`: that box needs no DeepStream runner) and copy it to the generation box.
2. Install it with the delivery folder mounted:
   `sudo NODE_SYNTH_DIR=/home/<user>/delivery ./install.sh`.
   An upgrade keeps the mount without the variable.
3. In the console: **Bundles → Build nodes → Add**, address `192.0.2.34`.
   **Untick "in GPU pool"**, otherwise the GPU pool schedules trainings and evals
   onto its GPU. The node can still build engines, and jobs pinned to it by hand still run there.
4. Ping it. Its health shows `synth: enabled`. Open **Synthetic → Runs**: the
   list syncs at most once a minute while someone has it open, and
   **Re-sync** on a run fetches it again.
5. Give the generation box's user `chk_synth.py` (it is in the blob too) and the format above.
6. To launch from the console: he copies `chk_generate.py` / `chk_score.py` from
   the blob, fills in the two functions, and starts `chk_runner.py` (`RUNNER.md`).
   The installer creates the spool, `/var/lib/chachkalica-synth`, owned by whoever ran sudo.

## Code

| piece | where |
| --- | --- |
| node endpoints | `buildnode/synth.py` (`/synth/runs`, `/runs/{id}`, `/file/{path}?thumb=`, `/archive`, `/jobs`) |
| writer + validator for gen scripts | `buildnode/synth_kit/chk_synth.py` (`RunWriter`, `ScoreWriter`, `load_job`, `progress`) |
| runner on the box + script templates | `buildnode/synth_kit/{chk_runner,chk_generate,chk_score}.py`, `RUNNER.md` |
| launching, template expansion, job state | `synthgen/services/launch.py`, `SynthJob` (+ proxies `GenerationJob`, `ScoringJob`) |
| launch pages | `frontend/src/pages/synth/{SynthGenerate,SynthScore,SynthJob}.tsx` |
| models | `synthgen/models.py`: `SynthRun`, `SynthFrame`, `SynthMigration`, `SynthJob` |
| parsing, slicing, sync, migration | `synthgen/services/{manifest,analysis,sync,migrate,images}.py` |
| console API | `synthgen/console_api.py` (`/api/synth/runs/<pk>`, `/api/synth/frames/<pk>/image`) |
| page | `frontend/src/pages/synth/SynthRun.tsx`, route `/synth/runs/:pk` |
| demo run (sample numbers, made-up boxes) | `synthgen/demo.py` |

## MCP server (`/mcp/synth`)

The whole Synthetic tab is also an MCP server, so the data engineer can drive it from
Claude Code, Claude Desktop or any MCP client. It lives in `synthgen/mcp.py` and is
served by web (stateless streamable HTTP, JSON responses, no SDK). Each tool calls the
same console view the UI uses, so the checks and the project scoping are identical.

Make a token (shown once; the user is created as staff if missing):

    docker compose exec web python manage.py synth_mcp_token alice --name "alice laptop"
    docker compose exec web python manage.py synth_mcp_token --list
    docker compose exec web python manage.py synth_mcp_token --revoke <id>   # or admin → synthetic MCP tokens

Connect (Claude Code):

    claude mcp add --transport http chachkalica-synth http://192.0.2.102:9000/mcp/synth \
        --header "Authorization: Bearer chks_…"

Tools: `list_runs`, `sync_runs`, `get_run`, `list_frames`, `get_frame_image`, `resync_run`,
`reject_frames`, `migrate_run`, `hide_run`, `get_launch_options`, `expand_prompt`,
`launch_generation` (with `preview` 1–12), `launch_scoring`, `list_jobs`, `get_job`,
`cancel_job`, `list_job_frames`, `get_job_image`. Every tool takes an optional `project`.
`migrate_run` into an existing dataset and `hide_run` need `confirm: true`. Nothing
deletes data.

## Export (camera-style degradation)

The ML team trains on low-bitrate HEVC 720p footage, and clean renders once made the
detector worse (run 50 < run 48). A migration can therefore degrade each image
(`synthgen/services/degrade.py`): downscale to the profile's height, encode a short
HEVC clip at a low bitrate with light temporal noise, and keep one frame from
mid-stream. Presets: `cctv_720p` (default; 720p, 1–3 Mbit/s), `cctv_1080p`,
`cctv_mixed`. A custom profile is an object such as `{height: [720, 1080],
bitrate_kbps: [1000, 3000], codec: "hevc", noise: 3}`; each frame draws its own
values from a seed derived from the frame, so a re-run degrades it identically.
The labels' size header is the degraded size; the settings per image go into
`synthetic.json`. `POST /api/synth/frames/<pk>/export-preview` (MCP `preview_export`)
shows one frame through a profile. Export migrations run as `migrate_export_job`,
so a worker on older code fails them instead of copying clean renders.

Match the presets to the engineer's `u_kamerin_domen.py` once its settings are known.

## LoRA training

`launch_lora_training` (MCP) / `POST /api/synth/jobs {"kind": "train", ...}` trains a
style LoRA on the generation box from 5–1000 images of a local dataset
(`synthgen/services/training.py`):

1. A `train` SynthJob is made in state `staging`; `stage_train_job` (RQ) tars the
   images with one caption `.txt` each and `PUT`s it to the node's
   `/synth/data/<id>`, which unpacks it into `<spool>/data/<id>/`.
2. Then the job is queued on the node. `chk_runner.py` (v2, `--train`) runs
   `chk_train.py`, which runs the engineer's trainer (`CHK_TRAIN_CMD`) and copies
   the `.safetensors` into ComfyUI's LoRA folder (`CHK_LORA_DIR`).
3. `chk_synth.write_result()` reports the file; it lands in `SynthJob.result`, and
   `/api/synth/loras` (MCP `list_loras`) offers it to generations.

Needs on the box: a node from a blob with `JOB_KINDS` including `train` and the
`/synth/data` endpoint, and the new `chk_runner.py` / `chk_synth.py` / `chk_train.py`
(see RUNNER.md §4).
