"""Console API for synthetic runs: the run report, its actions, frame images.

    GET  /api/synth/runs[?status=…]            the runs, newest first (summaries)
    POST /api/synth/runs                       {"action": "sync_all"} - list every node's runs again
    GET  /api/synth/runs/<pk>                  the report: counts, slices, frames, history
    POST /api/synth/runs/<pk>                  {"action": "sync" | "reject" | "migrate" | "hide", ...}
    GET  /api/synth/frames/<pk>/image[?thumb=1]
    POST /api/synth/frames/<pk>/export-preview {"export": preset | {...}} -> the degraded image
    GET  /api/synth/loras                      LoRAs that finished trainings produced

Launching (``services/launch.py``):

    GET  /api/synth/launch?kind=generate|score|train[&from_job=<pk>][&run=<pk>]   the form's context
    POST /api/synth/launch/preview             {prompt, generator} -> the expanded frames
    GET  /api/synth/jobs[?kind=…&status=…&limit=…]   the jobs, newest first
    POST /api/synth/jobs                       {kind, ...form} -> the new job
    GET  /api/synth/jobs/<pk>                  the job, refreshed from the node
    POST /api/synth/jobs/<pk>                  {"action": "cancel" | "refresh"}
    GET  /api/synth/jobs/<pk>/frames           a finished generation's frames, read from the box
    GET  /api/synth/jobs/<pk>/file?path=…[&thumb=1]   one of its images, proxied from the box

A generation posted with ``"preview": n`` renders n of its frames (spread over the
whole expansion) into a throwaway ``preview_…`` folder; the form shows them from
the job, and they never become a run.
"""

from __future__ import annotations

import json
from pathlib import Path

import django_rq
from django.http import FileResponse, HttpResponse, JsonResponse
from django.urls import path

from admin_sections.scoping import scope_queryset
from console.api import api_view
from fleet.models import Dataset
from synthgen import jobs
from synthgen.models import SynthFrame, SynthJob, SynthMigration, SynthRun
from synthgen.services import analysis, degrade, images, launch, manifest, migrate, training
from synthgen.services import node as node_api
from training.services.buildnode import BuildNodeError


def _runs(request):
    return scope_queryset(SynthRun.objects.filter(hidden=False).select_related("node"), SynthRun, request)


def _iso(v):
    return v.isoformat() if v else None


def _summary(run: SynthRun) -> dict:
    return {
        "pk": run.pk, "title": run.title or run.folder, "folder": run.folder,
        "created_on": _iso(run.created_on), "scenario": run.scenario, "round": run.round,
        "frame_count": run.frame_count, "missed": run.missed, "low": run.low, "known": run.known,
        "failed": run.failed, "signal_pct": run.signal_pct, "miss_pct": run.miss_pct,
        "status": run.status, "scored": manifest.is_scored(run.meta or {}),
        "unscored": max(0, run.frame_count - run.missed - run.low - run.known - run.failed),
    }


def _frame_dict(f: SynthFrame) -> dict:
    return {
        "pk": f.pk, "key": f.key, "file": f.file, "bucket": f.bucket, "score": f.score,
        "attrs": f.attrs, "metrics": f.metrics, "detections": f.detections, "labels": f.labels,
        "width": f.width, "height": f.height, "prompt": f.prompt, "seed": f.seed,
        "rejected": f.rejected, "migrated_dataset": f.migrated_dataset,
    }


def _migration_dict(m: SynthMigration) -> dict:
    return {
        "pk": m.pk, "dataset_name": m.dataset_name, "new_dataset": m.new_dataset,
        "buckets": m.buckets, "frames": len(m.frame_ids or []), "status": m.status,
        "copied": m.copied, "labelled": m.labelled, "unlabelled": m.unlabelled,
        "error": m.error, "created_at": _iso(m.created_at), "finished_at": _iso(m.finished_at),
        "export": m.export,
        "dataset_pk": Dataset.objects.filter(name=m.dataset_name).values_list("pk", flat=True).first(),
    }


def report(request, run: SynthRun) -> dict:
    frames = list(run.frames.all())
    as_dicts = [_frame_dict(f) for f in frames]
    targets = manifest.target_classes(run.meta)
    cuts, member, size = analysis.slices(as_dicts, run.meta, targets, migrate.dataset_boxes(run))
    for d in as_dicts:
        d["slices"] = member.get(d["key"], {})
        d["size"] = size.get(d["key"])
    meta = run.meta or {}
    history = [_summary(r) for r in _runs(request).filter(status=SynthRun.AVAILABLE).order_by("created_on", "pk")]
    datasets = scope_queryset(Dataset.objects.filter(storage_type=Dataset.LOCAL), Dataset, request)
    return {
        **_summary(run),
        "node": {"pk": run.node_id, "name": run.node.name},
        "problems": run.problems, "summary": run.summary, "notes": run.notes,
        "synced_at": _iso(run.synced_at), "image_count": run.image_count,
        "known_at": run.known_at,
        "threshold": manifest.detector_threshold(meta),
        "meta": {k: meta.get(k) for k in ("generator", "detector", "band", "cast", "source",
                                          "links", "timing", "tags", "parent", "dimensions", "scorings")},
        "jobs": [_job_dict(j) for j in run.jobs.all()[:20]],
        "made_by": next((_job_dict(j) for j in SynthJob.objects.filter(
            node=run.node, folder=run.folder, kind=SynthJob.GENERATE)[:1]), None),
        "can_launch": node_api.can_launch(run.node),
        "counts": {
            "rejected": sum(1 for f in frames if f.rejected),
            "migrated": sum(1 for f in frames if f.migrated_dataset),
            "with_labels": sum(1 for f in frames if f.labels),
        },
        "slices": cuts,
        "band": analysis.band_summary(as_dicts, meta),
        "histogram": analysis.score_histogram(as_dicts, run.known_at),
        "frames": as_dicts,
        "migrations": [_migration_dict(m) for m in run.migrations.all()[:20]],
        "history": history,
        "datasets": [{"pk": d.pk, "name": d.name} for d in datasets.order_by("name")],
        "default_dataset_name": f"synth_{migrate.safe_prefix(run.folder)}",
        "default_class": next(iter(sorted(targets)), "gun"),
        "export_presets": degrade.PRESETS,
        "default_export": degrade.DEFAULT,
    }


def _body(request) -> dict:
    try:
        return json.loads(request.body or b"{}")
    except ValueError:
        return {}


@api_view
def runs_view(request):
    if request.method == "POST":
        if _body(request).get("action") != "sync_all":
            return JsonResponse({"error": "unknown action"}, status=400)
        from synthgen.services import sync

        out = sync.sync_all(force=bool(_body(request).get("force")))
        text = f"Synced {out['nodes']} node(s): {out['runs']} run(s), {out['updated']} updated."
        return JsonResponse({**out, "messages": [{"level": "warning" if out["errors"] else "success",
                                                  "text": text}]})
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    qs = _runs(request).order_by("-created_on", "-pk")
    if request.GET.get("status"):
        qs = qs.filter(status=request.GET["status"])
    return JsonResponse({"runs": [{**_summary(r), "node": {"pk": r.node_id, "name": r.node.name},
                                   "synced_at": _iso(r.synced_at)} for r in qs]})


@api_view
def run_view(request, pk):
    run = _runs(request).filter(pk=pk).first()
    if run is None:
        return JsonResponse({"error": "no such run"}, status=404)
    if request.method == "GET":
        return JsonResponse(report(request, run))
    if request.method != "POST":
        return JsonResponse({"error": "method not allowed"}, status=405)

    body = _body(request)
    action = body.get("action")
    msgs = []
    if action == "sync":
        try:
            from synthgen.services import sync

            sync.sync_run(run)
            msgs.append({"level": "success", "text": "Re-synced from the node."})
        except BuildNodeError as exc:
            return JsonResponse({"error": str(exc)}, status=502)
        run.refresh_from_db()
    elif action == "reject":
        ids = [int(i) for i in body.get("frames") or []]
        value = bool(body.get("value", True))
        n = run.frames.filter(pk__in=ids).update(rejected=value)
        msgs.append({"level": "success", "text": f"{'Rejected' if value else 'Restored'} {n} frame(s)."})
    elif action == "migrate":
        name = str(body.get("dataset_name") or "").strip()
        new = bool(body.get("new_dataset", True))
        class_name = str(body.get("class_name") or "gun").strip()
        buckets = [b for b in body.get("buckets") or [] if b in ("missed", "low", "known")]
        frame_ids = [int(i) for i in body.get("frames") or []]
        try:
            migrate.check(name, new, class_name)
            export = degrade.resolve(body.get("export"))
        except (migrate.MigrationError, degrade.ExportError) as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        n = migrate.frames_for(run, buckets=buckets, frame_ids=frame_ids).count()
        if not n:
            return JsonResponse({"error": "No frames to migrate with that choice."}, status=400)
        m = SynthMigration.objects.create(
            run=run, dataset_name=name, new_dataset=new, class_name=class_name,
            buckets=buckets, frame_ids=frame_ids, prelabel=bool(body.get("prelabel", True)), export=export)
        fn = jobs.migrate_export_job if export else jobs.migrate_job
        django_rq.get_queue("default").enqueue(fn, m.pk, job_timeout=jobs.MIGRATE_TIMEOUT)
        how = f", degraded as {export['preset']}" if export else " (clean renders, no export)"
        msgs.append({"level": "success", "text": f"Migrating {n} frame(s) into {name}{how}."})
    elif action == "hide":
        SynthRun.objects.filter(pk=run.pk).update(hidden=True)
        return JsonResponse({"pk": run.pk, "hidden": True, "messages": [
            {"level": "success", "text": "Removed from Chackalica; the folder stays on the node."}]})
    else:
        return JsonResponse({"error": f"unknown action {action!r}"}, status=400)
    return JsonResponse({**report(request, run), "messages": msgs})


@api_view
def frame_image(request, pk):
    frame = (SynthFrame.objects.select_related("run__node")
             .filter(run__in=_runs(request), pk=pk).first())
    if frame is None:
        return JsonResponse({"error": "no such frame"}, status=404)
    thumb = request.GET.get("thumb") not in (None, "", "0")
    try:
        data, ctype = images.image(frame, thumb=thumb)
    except BuildNodeError as exc:
        local = images._local(frame)
        if local is None:
            return JsonResponse({"error": str(exc)}, status=502)
        data, ctype = local, "image/" + local.suffix.lstrip(".").replace("jpg", "jpeg")
    if isinstance(data, Path):
        resp = FileResponse(open(data, "rb"), content_type=ctype)
    else:
        resp = HttpResponse(data, content_type=ctype)
    resp["Cache-Control"] = "private, max-age=3600"
    return resp


@api_view
def export_preview(request, pk):
    """One frame through an export profile, for judging the settings before a migration."""
    import tempfile

    frame = (SynthFrame.objects.select_related("run__node")
             .filter(run__in=_runs(request), pk=pk).first())
    if frame is None:
        return JsonResponse({"error": "no such frame"}, status=404)
    try:
        profile = degrade.resolve(_body(request).get("export") or degrade.DEFAULT)
        settings = degrade.concrete(profile, f"{frame.run.folder}/{frame.key}")
        try:
            data, _ctype = images.image(frame, thumb=False)
        except BuildNodeError:
            data = images._local(frame)
            if data is None:
                raise
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / ("src" + (Path(frame.file).suffix or ".png"))
            if isinstance(data, Path):
                src.write_bytes(data.read_bytes())
            else:
                src.write_bytes(data)
            dest = Path(tmp) / "out.png"
            w, h = degrade.degrade(src, dest, settings)
            body = dest.read_bytes()
    except degrade.ExportError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    except BuildNodeError as exc:
        return JsonResponse({"error": str(exc)}, status=502)
    resp = HttpResponse(body, content_type="image/png")
    resp["X-Export-Settings"] = json.dumps({**settings, "width": w, "height": h})
    return resp


@api_view
def loras_view(request):
    return JsonResponse({"loras": training.trained_loras()})


# ── launching ────────────────────────────────────────────────────────────────


def _jobs(request):
    return SynthJob.objects.select_related("node", "run")


def _synth_nodes():
    from training.models import BuildNode

    return [n for n in BuildNode.objects.filter(status=BuildNode.ACTIVE) if node_api.has_synth(n)]


def _job_dict(j: SynthJob, *, full: bool = False) -> dict:
    p = j.progress or {}
    out = {
        "pk": j.pk, "kind": j.kind, "job_id": j.job_id, "folder": j.folder, "title": j.title or j.folder,
        "status": j.status, "frame_count": j.frame_count,
        "progress": {"done": p.get("done"), "total": p.get("total"), "message": p.get("message") or ""},
        "error": j.error, "exit_code": j.exit_code, "cancel_requested": j.cancel_requested,
        "created_at": _iso(j.created_at), "started_at": _iso(j.started_at), "finished_at": _iso(j.finished_at),
        "node": {"pk": j.node_id, "name": j.node.name},
        "run": {"pk": j.run_id, "title": j.run.title or j.run.folder} if j.run_id else None,
        "detector": (j.params.get("detector") or {}).get("name") if j.kind == SynthJob.SCORE else None,
        "preview": bool(j.params.get("preview")),
        "result": j.result or None,
    }
    if full:
        out["params"] = j.params
        out["log"] = j.log_tail
        out["refreshed_at"] = _iso(j.refreshed_at)
    return out


def _latest_params(kind: str) -> dict:
    j = SynthJob.objects.filter(kind=kind).order_by("-created_at").first()
    return j.params if j else {}


def launch_context(request) -> dict:
    kind = request.GET.get("kind") or SynthJob.GENERATE
    if kind == SynthJob.TRAIN:
        return train_context(request)
    nodes = []
    for n in _synth_nodes():
        nodes.append({"pk": n.pk, "name": n.name, "can_launch": node_api.can_launch(n),
                      "in_gpu_pool": n.in_gpu_pool,
                      "runner": launch.runner(n) if node_api.can_launch(n) else None})
    source = None
    if request.GET.get("from_job"):
        source = SynthJob.objects.filter(pk=request.GET["from_job"]).first()
    base = (source.params if source and source.kind == kind else None) or _latest_params(kind)
    runs = _runs(request).filter(status=SynthRun.AVAILABLE).order_by("-created_on", "-pk")
    if kind == SynthJob.GENERATE:
        last_run = runs.first()
        prompt = base.get("prompt") or {
            "template": "CCTV frame of {scene}, {people} people, one of them holding a {weapon} {aim}",
            "negative": "",
            "attributes": {"scene": ["a parking garage", "an office lobby"], "people": ["2", "3"],
                           "weapon": ["black handgun"], "aim": ["aimed at the camera", "lowered at the side"]},
            "mode": "grid", "repeats": 1, "count": 100, "seed_mode": "increment",
        }
        defaults = {
            "node": (source.node_id if source else None) or next((n["pk"] for n in nodes if n["can_launch"]), None),
            "run": {**{"title": "", "summary": "", "scenario": "", "round": None, "tags": [], "parent": ""},
                    **({k: v for k, v in (base.get("run") or {}).items() if k != "title"})},
            "generator": {**launch.GENERATOR_DEFAULTS,
                          **((last_run.meta or {}).get("generator") or {} if last_run and not base else {}),
                          **(base.get("generator") or {})},
            "prompt": prompt,
            "extra": base.get("extra") or {},
        }
        if source:
            defaults["run"]["title"] = f"{(source.params.get('run') or {}).get('title', '')} (again)"
            defaults["run"]["parent"] = source.folder
        return {"kind": kind, "nodes": nodes, "defaults": defaults,
                "parents": [{"folder": r.folder, "title": r.title} for r in runs[:50]],
                "max_frames": launch.MAX_FRAMES, "today": launch.default_folder("x")[:10]}

    scored_run = next((r for r in runs[:20] if manifest.is_scored(r.meta or {}) and (r.meta or {}).get("detector")), None)
    meta = (scored_run.meta or {}) if scored_run else {}
    defaults = {
        "run": int(request.GET["run"]) if (request.GET.get("run") or "").isdigit() else None,
        "detector": {**launch.DETECTOR_DEFAULTS, **(meta.get("detector") or {} if not base else {}),
                     **(base.get("detector") or {})},
        "known_at": base.get("known_at") or manifest.known_at(meta),
        "band": base.get("band") if base else (meta.get("band") or launch.BAND_DEFAULTS),
        "only": "all",
        "extra": base.get("extra") or {},
    }
    launchable = {n["pk"] for n in nodes if n["can_launch"]}
    return {"kind": kind, "nodes": nodes, "defaults": defaults,
            "runs": [{**_summary(r), "node": {"pk": r.node_id, "name": r.node.name},
                      "detector": ((r.meta or {}).get("detector") or {}).get("name") if manifest.is_scored(r.meta or {}) else None,
                      "launchable": r.node_id in launchable,
                      "busy": SynthJob.objects.filter(node=r.node, folder=r.folder, status__in=SynthJob.ACTIVE).exists()}
                     for r in runs[:200]]}


def train_context(request) -> dict:
    nodes = [{"pk": n.pk, "name": n.name, "can_launch": node_api.can_launch(n),
              "runner": launch.runner(n) if node_api.can_launch(n) else None} for n in _synth_nodes()]
    datasets = scope_queryset(Dataset.objects.filter(storage_type=Dataset.LOCAL), Dataset, request)
    base = _latest_params(SynthJob.TRAIN).get("lora") or {}
    return {"kind": SynthJob.TRAIN, "nodes": nodes,
            "defaults": {"node": next((n["pk"] for n in nodes if n["can_launch"]), None),
                         "lora": {**training.DEFAULTS, **{k: v for k, v in base.items() if k != "name"}}},
            "datasets": [{"pk": d.pk, "name": d.name} for d in datasets.order_by("name")],
            "max_images": training.MAX_IMAGES, "min_images": training.MIN_IMAGES,
            "loras": training.trained_loras(),
            "runner_kinds": {n["pk"]: (n["runner"] or {}).get("kinds") for n in nodes}}


@api_view
def launch_view(request):
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    return JsonResponse(launch_context(request))


@api_view
def preview_view(request):
    body = _body(request)
    try:
        out = launch.expand(body.get("prompt") or {}, body.get("generator") or {})
    except launch.LaunchError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    frames = out.pop("frames")
    return JsonResponse({**out, "sample": frames[:12]})


@api_view
def jobs_view(request):
    if request.method == "GET":
        qs = _jobs(request)
        for field in ("kind", "status"):
            if request.GET.get(field):
                qs = qs.filter(**{field: request.GET[field]})
        limit = int(request.GET["limit"]) if (request.GET.get("limit") or "").isdigit() else 50
        return JsonResponse({"jobs": [_job_dict(j) for j in qs[:max(1, min(limit, 500))]]})
    if request.method != "POST":
        return JsonResponse({"error": "method not allowed"}, status=405)
    body = _body(request)
    try:
        if body.get("kind") == SynthJob.TRAIN:
            node, params, _files = training.train_params(body)
            job = training.submit(node, params)
            return JsonResponse({**_job_dict(job, full=True), "messages": [{"level": "success", "text":
                f"Uploading {job.frame_count} image(s) to {node.name}; the training queues when they are there."}]})
        if body.get("kind") == SynthJob.SCORE:
            run, params = launch.score_params(body)
            job = launch.submit(SynthJob.SCORE, run.node, params, run=run)
        else:
            preview = body.get("preview")
            preview = int(preview) if str(preview or "").isdigit() else 0
            node, params = launch.generate_params(body, preview=preview)
            job = launch.submit(SynthJob.GENERATE, node, params)
    except launch.LaunchError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    what = f"Preview of {job.frame_count} queued" if job.params.get("preview") else "Queued"
    return JsonResponse({**_job_dict(job, full=True),
                         "messages": [{"level": "success", "text": f"{what} on {job.node.name}."}]})


@api_view
def job_view(request, pk):
    job = _jobs(request).filter(pk=pk).first()
    if job is None:
        return JsonResponse({"error": "no such job"}, status=404)
    msgs = []
    if request.method == "POST":
        action = _body(request).get("action")
        if action == "cancel":
            try:
                launch.cancel(job)
                msgs.append({"level": "success", "text": "Asked the runner to stop it."})
            except launch.LaunchError as exc:
                return JsonResponse({"error": str(exc)}, status=400)
        elif action == "refresh":
            launch.refresh(job, force=True)
        else:
            return JsonResponse({"error": f"unknown action {action!r}"}, status=400)
    else:
        launch.refresh(job)
    return JsonResponse({**_job_dict(job, full=True), "runner": launch.runner(job.node) if job.active else None,
                         "messages": msgs})


def _generation(request, pk) -> SynthJob | None:
    return _jobs(request).filter(pk=pk, kind=SynthJob.GENERATE).first()


@api_view
def job_frames_view(request, pk):
    """What a finished generation wrote, straight from the box's frames.jsonl."""
    job = _generation(request, pk)
    if job is None:
        return JsonResponse({"error": "no such generation"}, status=404)
    if job.status != SynthJob.DONE:
        return JsonResponse({"status": job.status, "frames": []})
    try:
        body = node_api.get_run(job.node, job.folder)
    except BuildNodeError as exc:
        return JsonResponse({"error": str(exc)}, status=502)
    parsed = manifest.parse(body.get("run") or "{}", body.get("frames") or "")
    frames = [{"key": f["key"], "file": f["file"], "prompt": f["prompt"], "seed": f["seed"],
               "attrs": f["attrs"], "width": f["width"], "height": f["height"],
               "failed": f["bucket"] == "failed"} for f in parsed.frames]
    return JsonResponse({"status": job.status, "frames": frames, "problems": parsed.problems})


@api_view
def job_file_view(request, pk):
    job = _generation(request, pk)
    if job is None:
        return JsonResponse({"error": "no such generation"}, status=404)
    rel = str(request.GET.get("path") or "")
    if not rel or rel.startswith("/") or ".." in rel.split("/"):
        return JsonResponse({"error": "bad path"}, status=400)
    thumb = images.THUMB if request.GET.get("thumb") not in (None, "", "0") else None
    try:
        data, ctype = node_api.get_file(job.node, job.folder, rel, thumb=thumb)
    except BuildNodeError as exc:
        return JsonResponse({"error": str(exc)}, status=502)
    resp = HttpResponse(data, content_type=ctype)
    resp["Cache-Control"] = "private, max-age=3600"
    return resp


urlpatterns = [
    path("synth/runs", runs_view),
    path("synth/runs/<int:pk>", run_view),
    path("synth/frames/<int:pk>/image", frame_image),
    path("synth/frames/<int:pk>/export-preview", export_preview),
    path("synth/loras", loras_view),
    path("synth/launch", launch_view),
    path("synth/launch/preview", preview_view),
    path("synth/jobs", jobs_view),
    path("synth/jobs/<int:pk>", job_view),
    path("synth/jobs/<int:pk>/frames", job_frames_view),
    path("synth/jobs/<int:pk>/file", job_file_view),
]
