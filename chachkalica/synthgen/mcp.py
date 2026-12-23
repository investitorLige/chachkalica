"""MCP server for the Synthetic tab: ``POST /mcp/synth``.

It lets the data engineer work the Synthetic tab from an MCP client (Claude Code,
Claude Desktop, …): list and inspect runs, look at frames, reject, migrate (with an
optional camera-style export), launch / preview / score / cancel jobs on the
generation box, and train style LoRAs there from a small dataset.

Transport: MCP "streamable HTTP", stateless, JSON responses only (no SSE stream,
no session id). Gunicorn here is WSGI, so a plain Django view speaks the
JSON-RPC itself; there is no MCP SDK dependency.

Auth: ``Authorization: Bearer <token>``, a :class:`~synthgen.models.McpToken`
made with ``manage.py synth_mcp_token``. The endpoint acts as the token's user,
who must be active staff.

Every tool is a call into the existing console views (``synthgen/console_api.py``)
with that user, so the MCP does exactly what the console does: same checks, same
project scoping (the ``project`` argument is the X-Section header), nothing new to
keep in sync. On top of that it adds two guards: appending to an *existing*
dataset and hiding a run both need ``confirm: true``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from urllib.parse import urlencode

from django.http import HttpResponse, JsonResponse
from django.test import RequestFactory
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt

from synthgen import console_api as api
from synthgen.models import McpToken

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "chachkalica-synth", "version": "1.0"}
TOKEN_PREFIX = "chks_"

INSTRUCTIONS = """\
Chackalica's Synthetic tab: image-generation runs made on the generation box, scored
against our detector, then migrated into datasets as pre-labelled images.

Buckets per frame: missed (detector found nothing above threshold - the most useful),
low (found, but under the known cut), known (already confidently detected),
failed (the generator failed), unscored (not scored yet).

Typical loop:
1. get_launch_options(kind="generate") - nodes, defaults, the last prompt.
2. expand_prompt(...) to check the template x attributes expansion (instant, no GPU).
3. launch_generation(..., preview=4) to render a few frames, look at them with
   get_job / list_job_frames / get_job_image, then launch_generation(...) for real.
4. When it is done: sync_runs, then launch_scoring(run=…), then get_run / list_frames.
5. reject_frames for bad ones, then migrate_run into a new dataset.
   For training data ALWAYS consider export (camera-style degradation: downscale,
   low-bitrate HEVC, one frame from mid-stream). The ML team trains on 720p HEVC at
   1-3 Mbit/s; clean renders once made the detector worse (it learned "clean = gun").
   preview_export shows one frame through a profile first. Presets: cctv_720p
   (default), cctv_1080p, cctv_mixed; or an object {height, bitrate_kbps, codec,
   noise, fps, frames}.

Style LoRA training (what makes renders look like CCTV):
- get_launch_options(kind="train") lists datasets, defaults, existing LoRAs.
- launch_lora_training(name, dataset, limit|images, lora={trigger, steps, rank, lr...})
  uploads a small set (5-1000 images) to the generation box and trains there.
  Follow it with get_job. It occupies the box's GPU: generations queue behind it.
- list_loras: finished LoRAs; use one in launch_generation via
  generator={"lora": <file>, "lora_scale": 0.5} and put its trigger word in the prompt.

Images come back as thumbnails unless full=true. Runs and frames are addressed by the
integer pk these tools return. `project` (optional, e.g. "gun") scopes to a project.
"""

# ── auth ─────────────────────────────────────────────────────────────────────


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_token(user, name: str) -> tuple[McpToken, str]:
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    row = McpToken.objects.create(user=user, name=name, digest=digest(token), prefix=token[:10])
    return row, token


def _authenticate(request):
    header = request.headers.get("Authorization") or ""
    if not header.lower().startswith("bearer "):
        return None
    row = (McpToken.objects.select_related("user")
           .filter(digest=digest(header[7:].strip()), revoked=False).first())
    if row is None or not (row.user.is_active and row.user.is_staff):
        return None
    if not row.last_used_at or (timezone.now() - row.last_used_at).total_seconds() > 60:
        McpToken.objects.filter(pk=row.pk).update(last_used_at=timezone.now())
    return row.user


# ── calling the console views ────────────────────────────────────────────────


class ToolError(Exception):
    pass


_factory = RequestFactory()


def _call(user, view, method, path, *, args=(), query=None, body=None, project=None):
    """Run one console view as ``user`` and return its response."""
    headers = {"X-Section": project} if project else {}
    url = "/api/" + path + ("?" + urlencode(query) if query else "")
    if method == "GET":
        req = _factory.get(url, headers=headers)
    else:
        req = _factory.post(url, data=json.dumps(body or {}), content_type="application/json", headers=headers)
    req.user = user
    return view(req, *args)


def _json(resp) -> dict:
    try:
        data = json.loads(resp.content)
    except ValueError:
        raise ToolError(f"HTTP {resp.status_code}")
    if resp.status_code >= 400:
        raise ToolError(data.get("error") or f"HTTP {resp.status_code}")
    return data


def _image(resp) -> dict:
    if resp.status_code >= 400:
        _json(resp)
    data = b"".join(resp.streaming_content) if getattr(resp, "streaming", False) else resp.content
    return {"type": "image", "data": base64.b64encode(data).decode(), "mimeType": resp["Content-Type"]}


class Blocks(list):
    """A tool result that is already MCP content blocks."""


def _int(args, name) -> int:
    try:
        return int(args[name])
    except (KeyError, TypeError, ValueError):
        raise ToolError(f"`{name}` must be an integer")


def _ints(args, name) -> list[int]:
    try:
        return [int(i) for i in args.get(name) or []]
    except (TypeError, ValueError):
        raise ToolError(f"`{name}` must be a list of integers")


# ── tools ────────────────────────────────────────────────────────────────────

FRAME_FIELDS = ("pk", "key", "bucket", "score", "attrs", "prompt", "seed", "rejected", "migrated_dataset",
                "size", "width", "height")


def t_list_runs(user, a, project):
    q = {"status": a["status"]} if a.get("status") else None
    return _json(_call(user, api.runs_view, "GET", "synth/runs", query=q, project=project))


def t_sync_runs(user, a, project):
    return _json(_call(user, api.runs_view, "POST", "synth/runs",
                       body={"action": "sync_all", "force": bool(a.get("force"))}, project=project))


def t_get_run(user, a, project):
    pk = _int(a, "run")
    rep = _json(_call(user, api.run_view, "GET", f"synth/runs/{pk}", args=(pk,), project=project))
    rep.pop("frames", None)
    rep["history"] = [{k: h[k] for k in ("pk", "title", "frame_count", "signal_pct", "miss_pct")}
                      for h in rep.get("history") or []]
    rep["note"] = "Frames are left out here: use list_frames."
    return rep


def t_list_frames(user, a, project):
    pk = _int(a, "run")
    rep = _json(_call(user, api.run_view, "GET", f"synth/runs/{pk}", args=(pk,), project=project))
    frames = rep["frames"]
    if a.get("bucket"):
        frames = [f for f in frames if f["bucket"] == a["bucket"]]
    if a.get("rejected") is not None:
        frames = [f for f in frames if f["rejected"] == bool(a["rejected"])]
    if a.get("migrated") is not None:
        frames = [f for f in frames if bool(f["migrated_dataset"]) == bool(a["migrated"])]
    if a.get("slice"):
        name, _, value = str(a["slice"]).partition("=")
        frames = [f for f in frames if (f.get("slices") or {}).get(name) == value]
    if a.get("sort") == "score":
        frames.sort(key=lambda f: (f["score"] is None, f["score"] or 0))
    offset, limit = int(a.get("offset") or 0), max(1, min(int(a.get("limit") or 100), 1000))
    page = frames[offset:offset + limit]
    full = bool(a.get("full"))
    return {"total": len(frames), "offset": offset, "frames": page if full else [
        {**{k: f.get(k) for k in FRAME_FIELDS}, "slices": f.get("slices")} for f in page]}


def t_get_frame_image(user, a, project):
    pk = _int(a, "frame")
    q = None if a.get("full") else {"thumb": 1}
    return _image(_call(user, api.frame_image, "GET", f"synth/frames/{pk}/image", args=(pk,), query=q,
                        project=project))


def _run_action(user, pk, body, project):
    rep = _json(_call(user, api.run_view, "POST", f"synth/runs/{pk}", args=(pk,), body=body, project=project))
    if "frames" in rep:  # the full report: keep the answer small
        return {"messages": rep.get("messages"), "counts": rep.get("counts"),
                "migrations": rep.get("migrations", [])[:5],
                **{k: rep.get(k) for k in ("pk", "title", "frame_count", "missed", "low", "known", "status")}}
    return rep


def t_resync_run(user, a, project):
    return _run_action(user, _int(a, "run"), {"action": "sync"}, project)


def t_reject_frames(user, a, project):
    frames = _ints(a, "frames")
    if not frames:
        raise ToolError("`frames` is empty")
    return _run_action(user, _int(a, "run"),
                       {"action": "reject", "frames": frames, "value": not a.get("restore")}, project)


def t_migrate_run(user, a, project):
    new = a.get("new_dataset", True)
    if not new and not a.get("confirm"):
        raise ToolError("Appending to an existing dataset changes training data: "
                        "ask the user, then call again with confirm=true.")
    body = {"action": "migrate", "dataset_name": a.get("dataset_name"), "new_dataset": bool(new),
            "class_name": a.get("class_name") or "gun", "buckets": a.get("buckets") or [],
            "frames": _ints(a, "frames"), "prelabel": a.get("prelabel", True), "export": a.get("export")}
    return _run_action(user, _int(a, "run"), body, project)


def t_hide_run(user, a, project):
    if not a.get("confirm"):
        raise ToolError("Hiding removes the run from Chackalica (only an admin can bring it back): "
                        "ask the user, then call again with confirm=true.")
    return _run_action(user, _int(a, "run"), {"action": "hide"}, project)


def t_preview_export(user, a, project):
    pk = _int(a, "frame")
    resp = _call(user, api.export_preview, "POST", f"synth/frames/{pk}/export-preview", args=(pk,),
                 body={"export": a.get("export")}, project=project)
    img = _image(resp)
    return Blocks([img, {"type": "text", "text": "export settings used: " + resp["X-Export-Settings"]}])


def t_launch_lora_training(user, a, project):
    body = {"kind": "train", **{k: a[k] for k in ("node", "name", "dataset", "images", "limit", "seed",
                                                    "lora", "captions", "extra") if a.get(k) is not None}}
    return _json(_call(user, api.jobs_view, "POST", "synth/jobs", body=body, project=project))


def t_list_loras(user, a, project):
    return _json(_call(user, api.loras_view, "GET", "synth/loras", project=project))


def t_get_launch_options(user, a, project):
    q = {"kind": a.get("kind") or "generate"}
    for k in ("from_job", "run"):
        if a.get(k) is not None:
            q[k] = int(a[k])
    return _json(_call(user, api.launch_view, "GET", "synth/launch", query=q, project=project))


def t_expand_prompt(user, a, project):
    return _json(_call(user, api.preview_view, "POST", "synth/launch/preview",
                       body={"prompt": a.get("prompt") or {}, "generator": a.get("generator") or {}},
                       project=project))


def t_launch_generation(user, a, project):
    body = {"kind": "generate", **{k: a[k] for k in ("node", "folder", "run", "generator", "prompt", "extra")
                                   if a.get(k) is not None}}
    if a.get("preview"):
        body["preview"] = int(a["preview"])
    return _json(_call(user, api.jobs_view, "POST", "synth/jobs", body=body, project=project))


def t_launch_scoring(user, a, project):
    body = {"kind": "score", "run": _int(a, "run"),
            **{k: a[k] for k in ("detector", "known_at", "band", "only", "extra") if a.get(k) is not None}}
    return _json(_call(user, api.jobs_view, "POST", "synth/jobs", body=body, project=project))


def t_list_jobs(user, a, project):
    q = {k: a[k] for k in ("kind", "status", "limit") if a.get(k) is not None}
    return _json(_call(user, api.jobs_view, "GET", "synth/jobs", query=q or None, project=project))


def t_get_job(user, a, project):
    pk = _int(a, "job")
    if a.get("refresh"):
        return _json(_call(user, api.job_view, "POST", f"synth/jobs/{pk}", args=(pk,),
                           body={"action": "refresh"}, project=project))
    return _json(_call(user, api.job_view, "GET", f"synth/jobs/{pk}", args=(pk,), project=project))


def t_cancel_job(user, a, project):
    pk = _int(a, "job")
    return _json(_call(user, api.job_view, "POST", f"synth/jobs/{pk}", args=(pk,),
                       body={"action": "cancel"}, project=project))


def t_list_job_frames(user, a, project):
    pk = _int(a, "job")
    return _json(_call(user, api.job_frames_view, "GET", f"synth/jobs/{pk}/frames", args=(pk,), project=project))


def t_get_job_image(user, a, project):
    pk = _int(a, "job")
    q = {"path": a.get("path") or ""}
    if not a.get("full"):
        q["thumb"] = 1
    return _image(_call(user, api.job_file_view, "GET", f"synth/jobs/{pk}/file", args=(pk,), query=q,
                        project=project))


_PROJECT = {"type": "string", "description": "Optional project slug (e.g. 'gun'); scopes runs and datasets to it."}
_RUN = {"type": "integer", "description": "The run's pk."}
_JOB = {"type": "integer", "description": "The job's pk."}
_EXPORT = {"description": "Camera-style degradation of each image: a preset name ('cctv_720p', 'cctv_1080p', "
                      "'cctv_mixed') or an object {preset, height (number or list), bitrate_kbps ([lo, hi] range "
                      "or list), codec: hevc|h264, noise (0-40), fps, frames}. Omit for the clean render.",
           "anyOf": [{"type": "string"}, {"type": "object"}]}
_FULL = {"type": "boolean", "description": "Full-size image instead of a thumbnail.", "default": False}


def _schema(props: dict, required=()) -> dict:
    return {"type": "object", "properties": {**props, "project": _PROJECT}, "required": list(required)}


_GEN_PROPS = {
    "node": {"type": "integer", "description": "Generation node pk (default: the first that can launch)."},
    "folder": {"type": "string", "description": "Run folder name; default <date>_<title>."},
    "run": {"type": "object", "description": "Run metadata: {title (required), summary, scenario, round, tags[], "
                                             "parent (folder of the run it follows)}."},
    "generator": {"type": "object", "description": "{model, label, lora, lora_scale, steps, cfg, width, height, "
                                                   "seed, sampler}; missing keys take the defaults."},
    "prompt": {"type": "object", "description": "{template with {slot}s, negative, attributes: {slot: [values]}, "
                                                "mode: grid|random, repeats (grid), count (random), "
                                                "seed_mode: increment|random, shuffle}."},
    "extra": {"type": "object", "description": "Extra params passed through to the engineer's script."},
}

TOOLS = {
    "list_runs": (t_list_runs, "List synthetic runs (newest first) with their bucket counts and signal %.",
                  _schema({"status": {"type": "string", "enum": ["available", "no_manifest", "invalid", "gone"]}}),
                  True),
    "sync_runs": (t_sync_runs, "Re-list every generation node's runs: picks up new runs and finished jobs.",
                  _schema({"force": {"type": "boolean", "description": "Re-read manifests that look unchanged."}}),
                  False),
    "get_run": (t_get_run, "One run's report: counts, slices, band, histogram, scorings, migrations, "
                           "jobs, available datasets. Frames are listed by list_frames.",
                _schema({"run": _RUN}, ["run"]), True),
    "list_frames": (t_list_frames, "A run's frames, filtered and paged. Each has pk, bucket, score, attrs, "
                                   "prompt, seed, rejected, slices.",
                    _schema({"run": _RUN,
                             "bucket": {"type": "string", "enum": ["missed", "low", "known", "failed", "unscored"]},
                             "rejected": {"type": "boolean"}, "migrated": {"type": "boolean"},
                             "slice": {"type": "string", "description": "name=value, e.g. 'attr:weapon=black handgun'"
                                                                       " (names as in get_run's slices)."},
                             "sort": {"type": "string", "enum": ["score"]},
                             "offset": {"type": "integer", "default": 0},
                             "limit": {"type": "integer", "default": 100},
                             "full": {"type": "boolean", "description": "Include detections, labels and metrics."}},
                            ["run"]), True),
    "get_frame_image": (t_get_frame_image, "A run frame's image (thumbnail by default).",
                        _schema({"frame": {"type": "integer", "description": "The frame's pk."}, "full": _FULL},
                                ["frame"]), True),
    "resync_run": (t_resync_run, "Re-read one run's manifest from its node.", _schema({"run": _RUN}, ["run"]), False),
    "reject_frames": (t_reject_frames, "Reject frames (left out of migrations), or restore them with restore=true.",
                      _schema({"run": _RUN, "frames": {"type": "array", "items": {"type": "integer"}},
                               "restore": {"type": "boolean", "default": False}}, ["run", "frames"]), False),
    "migrate_run": (t_migrate_run,
                    "Copy a run's frames into a local dataset with the detector boxes as pre-labels (queued job; "
                    "follow it in get_run's migrations). Rejected and failed frames are never copied. "
                    "Pass export (e.g. 'cctv_720p') to degrade them like real camera footage; for detector "
                    "training data that is almost always wanted. "
                    "Appending to an existing dataset needs confirm=true.",
                    _schema({"run": _RUN, "dataset_name": {"type": "string"},
                             "new_dataset": {"type": "boolean", "default": True},
                             "class_name": {"type": "string", "default": "gun"},
                             "buckets": {"type": "array", "items": {"type": "string", "enum": ["missed", "low", "known"]},
                                         "description": "Which buckets (default missed+low). Ignored if frames given."},
                             "frames": {"type": "array", "items": {"type": "integer"}, "description": "Exact frame pks."},
                             "prelabel": {"type": "boolean", "default": True},
                             "export": _EXPORT,
                             "confirm": {"type": "boolean", "description": "Required to append to an existing dataset."}},
                            ["run", "dataset_name"]), False),
    "hide_run": (t_hide_run, "Remove a run from Chackalica (its folder stays on the node). Needs confirm=true.",
                 _schema({"run": _RUN, "confirm": {"type": "boolean"}}, ["run"]), False),
    "preview_export": (t_preview_export, "One run frame put through an export profile (camera degradation), "
                                         "returned as an image plus the exact settings used.",
                       _schema({"frame": {"type": "integer", "description": "The frame's pk."}, "export": _EXPORT},
                               ["frame"]), True),
    "launch_lora_training": (t_launch_lora_training,
                             "Train a style LoRA on the generation box from a small local dataset (5-1000 images). "
                             "Images are uploaded with one caption each, then the job queues. It holds the box's "
                             "GPU until done; follow it with get_job.",
                             _schema({"name": {"type": "string", "description": "LoRA name; becomes its file name."},
                                      "dataset": {"description": "Local dataset pk or name.",
                                                  "anyOf": [{"type": "integer"}, {"type": "string"}]},
                                      "images": {"type": "array", "items": {"type": "string"},
                                                 "description": "Exact image file names from the dataset."},
                                      "limit": {"type": "integer", "description": "Random sample of this many."},
                                      "seed": {"type": "integer", "description": "Seed for the sample."},
                                      "lora": {"type": "object", "description": "{trigger (default 'cctvframe'), "
                                               "caption (template, '{trigger}' replaced), steps, rank, alpha, lr, "
                                               "resolution, batch, base_model, save_every}"},
                                      "captions": {"type": "object", "description": "{image name: caption} overrides."},
                                      "node": {"type": "integer"}, "extra": _GEN_PROPS["extra"]},
                                     ["name", "dataset"]), False),
    "list_loras": (t_list_loras, "LoRAs produced by finished trainings (file, trigger, dataset, steps).",
                   _schema({}), True),
    "get_launch_options": (t_get_launch_options,
                           "Generation nodes, defaults and the last-used params for a generation, a scoring "
                           "(also the runs that can be scored) or a LoRA training (datasets, existing LoRAs).",
                           _schema({"kind": {"type": "string", "enum": ["generate", "score", "train"],
                                             "default": "generate"},
                                    "from_job": {"type": "integer", "description": "Start from this job's params."},
                                    "run": {"type": "integer", "description": "Scoring: preselect this run."}}),
                           True),
    "expand_prompt": (t_expand_prompt, "Expand a prompt template x attributes into frames (count, problems, "
                                       "first 12). Instant; nothing runs on the GPU.",
                      _schema({"prompt": _GEN_PROPS["prompt"], "generator": _GEN_PROPS["generator"]}, ["prompt"]),
                      True),
    "launch_generation": (t_launch_generation,
                          "Queue a generation on the generation box's GPU. With preview=n (1-12) only n frames, "
                          "spread over the expansion, are rendered into a throwaway folder: look at them with "
                          "list_job_frames / get_job_image before the real run.",
                          _schema({**_GEN_PROPS, "preview": {"type": "integer", "minimum": 1, "maximum": 12}},
                                  ["run", "prompt"]), False),
    "launch_scoring": (t_launch_scoring, "Queue a scoring of a run against a detector on its node.",
                       _schema({"run": _RUN,
                                "detector": {"type": "object", "description": "{name, weights, script, threshold, "
                                                                              "classes[], target_class}; defaults from "
                                                                              "get_launch_options(kind='score')."},
                                "known_at": {"type": "number", "description": "Score at/above which a frame is 'known'."},
                                "band": {"type": "object", "description": "{metric, min, max, label, unit}"},
                                "only": {"type": "string", "enum": ["all", "unscored"]},
                                "extra": _GEN_PROPS["extra"]}, ["run"]), False),
    "list_jobs": (t_list_jobs, "Generation/scoring jobs, newest first.",
                  _schema({"kind": {"type": "string", "enum": ["generate", "score", "train"]},
                           "status": {"type": "string",
                                      "enum": ["staging", "queued", "running", "done", "failed", "cancelled", "lost"]},
                           "limit": {"type": "integer", "default": 50}}), True),
    "get_job": (t_get_job, "One job: status, progress, params, log tail.",
                _schema({"job": _JOB, "refresh": {"type": "boolean", "description": "Ask the node now."}}, ["job"]),
                True),
    "cancel_job": (t_cancel_job, "Ask the runner to stop a queued or running job.", _schema({"job": _JOB}, ["job"]),
                   False),
    "list_job_frames": (t_list_job_frames, "A finished generation's frames (file, prompt, seed, attrs), read "
                                           "from the box. Works for previews too.",
                        _schema({"job": _JOB}, ["job"]), True),
    "get_job_image": (t_get_job_image, "One image of a finished generation, by its `file` from list_job_frames.",
                      _schema({"job": _JOB, "path": {"type": "string"}, "full": _FULL}, ["job", "path"]), True),
}


def tool_list() -> list[dict]:
    return [{"name": name, "description": desc, "inputSchema": schema,
             "annotations": {"readOnlyHint": ro, "destructiveHint": name == "hide_run"}}
            for name, (_, desc, schema, ro) in TOOLS.items()]


def call_tool(user, name: str, args: dict) -> dict:
    if name not in TOOLS:
        return {"content": [{"type": "text", "text": f"unknown tool {name!r}"}], "isError": True}
    fn = TOOLS[name][0]
    args = dict(args or {})
    project = args.pop("project", None) or None
    try:
        out = fn(user, args, project)
    except ToolError as exc:
        return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    if isinstance(out, Blocks):
        return {"content": list(out)}
    if out.get("type") == "image":
        return {"content": [out]}
    return {"content": [{"type": "text", "text": json.dumps(out, default=str, ensure_ascii=False)}]}


# ── JSON-RPC ─────────────────────────────────────────────────────────────────


def _result(id_, result):
    return {"jsonrpc": "2.0", "id": id_, "result": result}


def _error(id_, code, message):
    return {"jsonrpc": "2.0", "id": id_, "error": {"code": code, "message": message}}


def handle(user, msg) -> dict | None:
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _error(msg.get("id") if isinstance(msg, dict) else None, -32600, "invalid request")
    method, id_, params = msg["method"], msg.get("id"), msg.get("params") or {}
    if "id" not in msg:  # a notification (initialized, cancelled, …): nothing to answer
        return None
    if method == "initialize":
        asked = params.get("protocolVersion")
        return _result(id_, {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                             "capabilities": {"tools": {"listChanged": False}},
                             "serverInfo": SERVER_INFO, "instructions": INSTRUCTIONS})
    if method == "ping":
        return _result(id_, {})
    if method == "tools/list":
        return _result(id_, {"tools": tool_list()})
    if method == "tools/call":
        try:
            return _result(id_, call_tool(user, params.get("name"), params.get("arguments")))
        except Exception as exc:  # noqa: BLE001 - report it to the client, not as a 500
            return _result(id_, {"content": [{"type": "text", "text": f"internal error: {exc}"}], "isError": True})
    return _error(id_, -32601, f"method not found: {method}")


@csrf_exempt
def endpoint(request):
    user = _authenticate(request)
    if user is None:
        resp = JsonResponse({"error": "bad or missing bearer token"}, status=401)
        resp["WWW-Authenticate"] = 'Bearer realm="chachkalica-synth"'
        return resp
    if request.method != "POST":
        resp = HttpResponse(status=405)  # stateless: no SSE stream, no session to delete
        resp["Allow"] = "POST"
        return resp
    try:
        body = json.loads(request.body or b"")
    except ValueError:
        return JsonResponse(_error(None, -32700, "parse error"), status=400)
    if isinstance(body, list):
        out = [r for r in (handle(user, m) for m in body) if r is not None]
        return JsonResponse(out, safe=False) if out else HttpResponse(status=202)
    out = handle(user, body)
    return JsonResponse(out) if out is not None else HttpResponse(status=202)
