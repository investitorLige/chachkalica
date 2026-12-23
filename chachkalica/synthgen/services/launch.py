"""Launch generations and scorings on a generation box, and follow them.

The console's Generate and Score forms post here. A job is queued on the box's
build node (``buildnode/synth.py``), and ``chk_runner.py`` on that machine runs the
engineer's script with the job's params. Generation and scoring are separate on
purpose: one generated set can be scored as often as you like, by any detector.

**Prompt templates.** A generation's prompt is a template with ``{slot}``s, plus
a list of values per attribute. Chackalica expands it into one entry per image
(prompt, negative prompt, seed, attributes) before sending, so the script on the
box only renders what it is told, and every frame's attributes are known here
for slicing the misses later:

* ``grid``: every combination of the attribute values, ``repeats`` times each;
* ``random``: ``count`` frames, each attribute drawn at random (seeded).

The params format is ``docs/synthetic-runs.md``, "Launching from Chackalica".
"""

from __future__ import annotations

import itertools
import random
import re
import secrets
from datetime import datetime

from django.db import transaction
from django.utils import timezone

from synthgen.models import SynthJob, SynthRun
from synthgen.services import node as node_api
from training.models import BuildNode
from training.services.buildnode import BuildNodeError

SCHEMA = "chk.synth.job/1"
MAX_FRAMES = 5000
MAX_ATTRIBUTES = 12
SLOT = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
FOLDER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
#: A preview renders this many frames at most, picked across the whole expansion.
PREVIEW_MAX = 12
#: Preview folders on the box start with this; the run sync skips them.
PREVIEW_PREFIX = "preview_"
#: Below this age a job is not asked again (the job page polls every few seconds).
REFRESH_S = 2

GENERATOR_DEFAULTS = {
    "model": "z_image_turbo_nvfp4", "label": "Z-Image Turbo", "lora": "", "lora_scale": 1.0,
    "steps": 8, "cfg": 1.0, "width": 2048, "height": 1168, "seed": 1, "sampler": "",
}
DETECTOR_DEFAULTS = {
    "name": "detector_a", "weights": "best_ckpt.pth", "script": "detector_a.py",
    "threshold": 0.35, "classes": ["gun"], "target_class": "gun",
}
BAND_DEFAULTS = {"metric": "target_height_pct", "min": 20, "max": 45, "label": "target height", "unit": "%"}


class LaunchError(ValueError):
    """The form is not launchable; the message says why, for the person filling it in."""


# ── templates ────────────────────────────────────────────────────────────────


def slots(text: str) -> list[str]:
    return list(dict.fromkeys(SLOT.findall(text or "")))


def fill(text: str, values: dict) -> str:
    """``{slot}`` → value. Unknown slots are left as typed; other braces are untouched."""
    return SLOT.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), text or "")


def clean_attributes(raw) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    items = raw.items() if isinstance(raw, dict) else ((a.get("name"), a.get("values")) for a in raw or [])
    for name, values in items:
        name = str(name or "").strip()
        if not name:
            continue
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
            raise LaunchError(f"Attribute name {name!r}: letters, digits and _ only (it is used as {{{name}}}).")
        if isinstance(values, str):
            values = re.split(r"[\n|]", values)
        vals = list(dict.fromkeys(str(v).strip() for v in values or [] if str(v).strip()))
        if vals:
            out[name] = vals
    if len(out) > MAX_ATTRIBUTES:
        raise LaunchError(f"At most {MAX_ATTRIBUTES} attributes.")
    return out


def expand(prompt: dict, generator: dict, *, prefix: str = "f") -> dict:
    """The per-image list a prompt template makes, plus what the form should warn about.

    Returns ``{"frames": [...], "total", "combinations", "missing", "unused", "warnings"}``;
    ``frames`` is empty when ``missing`` is not (a slot with no values).
    """
    template = str(prompt.get("template") or "").strip()
    negative = str(prompt.get("negative") or "")
    attrs = clean_attributes(prompt.get("attributes") or {})
    used = slots(template) + [s for s in slots(negative) if s not in slots(template)]
    missing = [s for s in used if s not in attrs]
    unused = [a for a in attrs if a not in used]
    names = list(attrs)
    combinations = 1
    for vals in attrs.values():
        combinations *= len(vals)
    mode = prompt.get("mode") or "grid"
    warnings = []
    if not template:
        warnings.append("The prompt template is empty.")
    if unused:
        warnings.append(f"{', '.join(unused)} {'is' if len(unused) == 1 else 'are'} not in the template: "
                        "the frames are tagged with them, but the prompt does not change.")

    if mode == "grid":
        repeats = max(1, int(prompt.get("repeats") or 1))
        total = combinations * repeats
    elif mode == "random":
        total = max(1, int(prompt.get("count") or 1))
    else:
        raise LaunchError(f"Unknown mode {mode!r} (grid or random).")
    out = {"total": total, "combinations": combinations, "missing": missing, "unused": unused,
           "warnings": warnings, "frames": []}
    if missing or not template or total > MAX_FRAMES:
        return out  # the form shows why; generate_params refuses it

    rng = random.Random(f"{prompt.get('seed', generator.get('seed'))}:{template}")
    if mode == "grid":
        combos = [dict(zip(names, c)) for c in itertools.product(*(attrs[n] for n in names))]
        picks = [c for c in combos for _ in range(repeats)]
        if prompt.get("shuffle"):
            rng.shuffle(picks)
    else:
        picks = [{n: rng.choice(attrs[n]) for n in names} for _ in range(total)]

    base = int(generator.get("seed") or 0)
    seed_rng = random.Random(base)
    random_seeds = (prompt.get("seed_mode") or "increment") == "random"
    pad = max(4, len(str(total)))
    for i, values in enumerate(picks):
        out["frames"].append({
            "id": f"{prefix}{i + 1:0{pad}d}",
            "prompt": fill(template, values),
            "negative_prompt": fill(negative, values),
            "seed": seed_rng.randrange(2 ** 31) if random_seeds else base + i,
            "attrs": values,
        })
    return out


# ── forms → params ───────────────────────────────────────────────────────────


def _num(raw, kind, name, *, lo=None, hi=None, default=None):
    if raw in (None, ""):
        if default is None:
            raise LaunchError(f"{name} is required.")
        return default
    try:
        v = kind(raw)
    except (TypeError, ValueError):
        raise LaunchError(f"{name} must be a number.") from None
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise LaunchError(f"{name} must be between {lo} and {hi}.")
    return v


def default_folder(title: str, when: datetime | None = None) -> str:
    """``11.12.2026_aimed_round_9``: the engineer's own naming."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", (title or "run").strip().lower()).strip("_")[:60] or "run"
    return f"{(when or timezone.localtime()).strftime('%d.%m.%Y')}_{slug}"


def launch_node(pk) -> BuildNode:
    node = BuildNode.objects.filter(pk=pk).first() if pk else None
    if node is None:
        raise LaunchError("Pick the generation box.")
    if not node_api.has_synth(node):
        raise LaunchError(f"{node.name} serves no synthetic runs (install its node with NODE_SYNTH_DIR).")
    if not node_api.can_launch(node):
        raise LaunchError(f"{node.name}'s node cannot launch yet: reinstall it from a current blob "
                          "(it creates the job spool), then ping it.")
    return node


def is_preview_folder(folder: str) -> bool:
    return str(folder or "").startswith(PREVIEW_PREFIX)


def preview_picks(total: int, n: int) -> list[int]:
    """``n`` frame indexes spread evenly over ``total``: the preview sees the variety, not frame 1..n."""
    n = max(1, min(n, total))
    if n == 1:
        return [0]
    return sorted({round(i * (total - 1) / (n - 1)) for i in range(n)})


def generate_params(body: dict, *, preview: int = 0) -> tuple[BuildNode, dict]:
    """The params for a generation, or with ``preview`` > 0 for a test render of that
    many of its frames into a throwaway ``preview_…`` folder (same model, prompts, seeds)."""
    node = launch_node(body.get("node"))
    run = body.get("run") or {}
    title = str(run.get("title") or "").strip()
    if not title and not preview:
        raise LaunchError("Give the run a title.")
    folder = str(body.get("folder") or "").strip() or default_folder(title)
    if not FOLDER.match(folder):
        raise LaunchError("The folder name: letters, digits, '.', '_' and '-' only.")
    if is_preview_folder(folder):
        raise LaunchError(f"Folders starting with {PREVIEW_PREFIX!r} are kept for previews.")
    if not preview:
        if SynthRun.objects.filter(node=node, folder=folder).exclude(status=SynthRun.GONE).exists():
            raise LaunchError(f"{folder} already exists on {node.name}.")
        if SynthJob.objects.filter(node=node, folder=folder, kind=SynthJob.GENERATE,
                                   status__in=SynthJob.ACTIVE).exists():
            raise LaunchError(f"A generation into {folder} is already queued.")

    g = {**GENERATOR_DEFAULTS, **(body.get("generator") or {})}
    generator = {
        "model": str(g.get("model") or "").strip(),
        "label": str(g.get("label") or "").strip(),
        "lora": str(g.get("lora") or "").strip() or None,
        "lora_scale": _num(g.get("lora_scale"), float, "LoRA scale", lo=0, hi=4, default=1.0),
        "steps": _num(g.get("steps"), int, "Steps", lo=1, hi=200),
        "cfg": _num(g.get("cfg"), float, "CFG", lo=0, hi=30),
        "width": _num(g.get("width"), int, "Width", lo=64, hi=8192),
        "height": _num(g.get("height"), int, "Height", lo=64, hi=8192),
        "seed": _num(g.get("seed"), int, "Seed", lo=0, hi=2 ** 63 - 1),
        "sampler": str(g.get("sampler") or "").strip(),
    }
    if not generator["model"]:
        raise LaunchError("Which model generates?")
    p = body.get("prompt") or {}
    prompt = {
        "template": str(p.get("template") or "").strip(),
        "negative": str(p.get("negative") or "").strip(),
        "attributes": clean_attributes(p.get("attributes") or {}),
        "mode": p.get("mode") or "grid",
        "repeats": _num(p.get("repeats"), int, "Repeats", lo=1, hi=MAX_FRAMES, default=1),
        "count": _num(p.get("count"), int, "Images", lo=1, hi=MAX_FRAMES, default=1),
        "seed_mode": p.get("seed_mode") if p.get("seed_mode") in ("increment", "random") else "increment",
        "shuffle": bool(p.get("shuffle")),
    }
    prompt["dimensions"] = list(prompt["attributes"])
    expanded = expand(prompt, generator)
    if not prompt["template"]:
        raise LaunchError("Write a prompt template.")
    if expanded["total"] > MAX_FRAMES:
        raise LaunchError(f"{expanded['total']} images is too many for one run (at most {MAX_FRAMES}).")
    if expanded["missing"]:
        raise LaunchError(f"The template uses {', '.join('{' + s + '}' for s in expanded['missing'])} "
                          "but there are no values for it.")
    frames = expanded["frames"]
    if preview:
        frames = [frames[i] for i in preview_picks(len(frames), min(int(preview), PREVIEW_MAX))]
        for_folder = folder
        title = f"Preview: {title or folder}"
        folder = f"{PREVIEW_PREFIX}{timezone.localtime():%Y%m%d-%H%M%S}_{secrets.token_hex(3)}"
    tags = run.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",")]
    round_ = run.get("round")
    params = {
        "schema": SCHEMA,
        "folder": folder,
        "run": {
            "title": title, "summary": str(run.get("summary") or ""),
            "scenario": str(run.get("scenario") or "").strip(),
            "round": _num(round_, int, "Round", lo=0, hi=10 ** 6) if round_ not in (None, "") else None,
            "tags": [t for t in tags if t], "parent": str(run.get("parent") or ""),
        },
        "generator": generator,
        "prompt": prompt,
        "frames": frames,
        "extra": _extra(body.get("extra")),
    }
    if preview:
        params["preview"] = {"for_folder": for_folder, "of_total": expanded["total"]}
    return node, params


def score_params(body: dict) -> tuple[SynthRun, dict]:
    run = SynthRun.objects.select_related("node").filter(pk=body.get("run")).first()
    if run is None:
        raise LaunchError("Pick the generated set to score.")
    if run.status == SynthRun.GONE:
        raise LaunchError(f"{run.folder} is gone from {run.node.name}.")
    launch_node(run.node_id)
    if SynthJob.objects.filter(node=run.node, folder=run.folder, status__in=SynthJob.ACTIVE).exists():
        raise LaunchError(f"{run.folder} already has a job queued or running; wait for it.")
    d = {**DETECTOR_DEFAULTS, **(body.get("detector") or {})}
    classes = d.get("classes") or []
    if isinstance(classes, str):
        classes = [c.strip() for c in classes.split(",")]
    detector = {
        "name": str(d.get("name") or "").strip(),
        "weights": str(d.get("weights") or "").strip(),
        "script": str(d.get("script") or "").strip(),
        "threshold": _num(d.get("threshold"), float, "Detector threshold", lo=0, hi=1),
        "classes": [c for c in classes if c],
        "target_class": str(d.get("target_class") or "").strip() or None,
    }
    if not detector["name"] or not detector["weights"]:
        raise LaunchError("Name the detector and its weights.")
    known_at = _num(body.get("known_at"), float, "Known cut", lo=0, hi=1, default=0.85)
    if known_at < detector["threshold"]:
        raise LaunchError("The 'already known' cut must be at or above the detector threshold.")
    b = body.get("band") or None
    band = None
    if b and str(b.get("metric") or "").strip():
        band = {"metric": str(b["metric"]).strip(),
                "min": _num(b.get("min"), float, "Band min"), "max": _num(b.get("max"), float, "Band max"),
                "label": str(b.get("label") or b["metric"]).strip(), "unit": str(b.get("unit") or "")}
    params = {
        "schema": SCHEMA,
        "folder": run.folder,
        "detector": detector,
        "known_at": known_at,
        "band": band,
        "only": "unscored" if body.get("only") == "unscored" else "all",
        "extra": _extra(body.get("extra")),
    }
    return run, params


def _extra(raw) -> dict:
    if raw in (None, "", {}):
        return {}
    if isinstance(raw, str):
        import json

        try:
            raw = json.loads(raw)
        except ValueError as exc:
            raise LaunchError(f"Extra params are not valid JSON: {exc}") from None
    if not isinstance(raw, dict):
        raise LaunchError("Extra params must be a JSON object.")
    return raw


# ── launching ────────────────────────────────────────────────────────────────


def _job_id(kind: str) -> str:
    return f"{ {SynthJob.GENERATE: 'gen', SynthJob.TRAIN: 'train'}.get(kind, 'score') }-{timezone.localtime():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def submit(kind: str, node: BuildNode, params: dict, *, run: SynthRun | None = None) -> SynthJob:
    job_id = _job_id(kind)
    params = {**params, "job_id": job_id}
    title = (params.get("run") or {}).get("title") or (run.title if run else "") or params["folder"]
    frames = len(params.get("frames") or []) if kind == SynthJob.GENERATE else (run.frame_count if run else 0)
    try:
        node_api.submit_job(node, job_id, kind, params)
    except BuildNodeError as exc:
        raise LaunchError(str(exc)) from exc
    return SynthJob.objects.create(
        kind=kind, node=node, job_id=job_id, folder=params["folder"], title=title[:255], run=run,
        params=params, frame_count=frames, status=SynthJob.QUEUED, refreshed_at=timezone.now())


# ── following ────────────────────────────────────────────────────────────────


def _when(raw):
    if not raw:
        return None
    try:
        value = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        try:
            value = datetime.strptime(str(raw), "%Y-%m-%dT%H:%M:%S%z")
        except ValueError:
            return None
    return value if value.tzinfo else timezone.make_aware(value)


def apply_state(job: SynthJob, state: dict) -> bool:
    """Copy one node job state onto the row. True when the job just ended."""
    was_active = job.active
    st = state.get("status") or {}
    new = state.get("state") or SynthJob.QUEUED
    if new not in dict(SynthJob.STATUS_CHOICES):
        new = SynthJob.FAILED
    job.status = new
    job.progress = state.get("progress") or job.progress or {}
    job.exit_code = st.get("exit_code", job.exit_code)
    job.error = str(st.get("error") or "")
    job.started_at = _when(st.get("started")) or job.started_at
    job.finished_at = _when(st.get("finished")) or job.finished_at
    job.cancel_requested = bool(state.get("cancel_requested")) or job.cancel_requested
    if "log" in state:
        job.log_tail = state.get("log") or ""
    if state.get("result"):
        job.result = state["result"]
    job.refreshed_at = timezone.now()
    return was_active and not job.active


def after_end(job: SynthJob) -> None:
    """When a job ends, pull its run so the console shows the new frames or scores."""
    if job.synced or job.status not in (SynthJob.DONE, SynthJob.FAILED, SynthJob.CANCELLED):
        return
    from synthgen.services import sync

    try:
        if job.kind == SynthJob.GENERATE:
            if is_preview_folder(job.folder):
                job.synced = True  # a preview is looked at from its job, never filed as a run
                return
            if job.status != SynthJob.DONE:
                job.synced = True  # nothing was delivered
                return
            run, _ = SynthRun.objects.get_or_create(node=job.node, folder=job.folder)
            job.run = run
        if job.run_id:
            sync.sync_run(job.run)
        job.synced = True
    except BuildNodeError as exc:
        job.error = (job.error + "\n" if job.error else "") + f"Could not sync the run yet: {exc}"


def refresh(job: SynthJob, *, log: bool = True, force: bool = False) -> SynthJob:
    """Ask the node how the job is doing. Never raises: an unreachable node is a state."""
    if job.status == SynthJob.STAGING:
        return job  # still uploading: the node does not know it yet
    if not force:
        if job.status == SynthJob.LOST or (not job.active and job.synced):
            return job  # settled: nothing will change on the node
        fresh = job.refreshed_at and (timezone.now() - job.refreshed_at).total_seconds() < REFRESH_S
        if job.active and fresh:
            return job
    try:
        state = node_api.get_job(job.node, job.job_id, log_bytes=40000 if log else 0)
    except BuildNodeError as exc:
        if node_api.job_missing(exc) and job.active:
            job.status, job.error = SynthJob.LOST, "The node no longer knows this job (reinstalled?)."
            job.finished_at = job.finished_at or timezone.now()
        job.refreshed_at = timezone.now()
        job.save()
        return job
    apply_state(job, state)
    after_end(job)
    job.save()
    return job


def refresh_active(node: BuildNode | None = None) -> int:
    """Every queued or running job, one list call per node. For the lists and the sync."""
    jobs = SynthJob.objects.filter(status__in=SynthJob.ACTIVE).select_related("node", "run")
    if node is not None:
        jobs = jobs.filter(node=node)
    by_node: dict[int, list[SynthJob]] = {}
    for j in jobs:
        by_node.setdefault(j.node_id, []).append(j)
    n = 0
    for items in by_node.values():
        try:
            listed = {s["id"]: s for s in node_api.list_jobs(items[0].node).get("jobs") or []}
        except BuildNodeError:
            continue
        for j in items:
            state = listed.get(j.job_id)
            with transaction.atomic():
                if state is None:
                    j.status, j.error = SynthJob.LOST, "The node no longer knows this job (reinstalled?)."
                    j.finished_at = j.finished_at or timezone.now()
                else:
                    apply_state(j, state)
                    after_end(j)
                j.save()
            n += 1
    return n


def cancel(job: SynthJob) -> None:
    if job.status == SynthJob.STAGING:  # not on the node yet: the staging job sees this and stops
        job.status, job.cancel_requested, job.finished_at = SynthJob.CANCELLED, True, timezone.now()
        job.save(update_fields=["status", "cancel_requested", "finished_at"])
        return
    if not job.active:
        raise LaunchError("The job is not running.")
    try:
        node_api.cancel_job(job.node, job.job_id)
    except BuildNodeError as exc:
        raise LaunchError(str(exc)) from exc
    job.cancel_requested = True
    job.save(update_fields=["cancel_requested"])


def runner(node: BuildNode) -> dict:
    """The runner's state, live when the node answers, else from its last ping."""
    try:
        return {**(node_api.list_jobs(node).get("runner") or {}), "live": True}
    except BuildNodeError as exc:
        return {**(node_api.jobs_info(node).get("runner") or {}), "live": False, "error": str(exc)}
