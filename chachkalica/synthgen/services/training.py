"""LoRA training on the generation box, from a small dataset picked in Chackalica.

The style LoRA (``zimage_ljudi_8431``) is what makes Z-Image Turbo's frames look
like camera footage. A new one is trained the same way generations run: as a job
on the box's build node, which ``chk_runner.py`` hands to the engineer's own
trainer (``chk_train.py`` → your ``train_lora.sh``).

What happens on launch:

1. A :class:`SynthJob` of kind ``train`` is made here in state ``staging``.
2. An RQ job (:func:`stage`) tars the chosen images with one caption ``.txt``
   per image and uploads it to the node, which unpacks it into
   ``<spool>/data/<job id>/``.
3. Only then is the job queued on the node, so the runner never starts on half
   the images. From there it is followed like any other job.
4. The trainer writes ``result.json`` (the LoRA file it produced); that lands in
   :attr:`SynthJob.result`, and :func:`trained_loras` offers it to generations.
"""

from __future__ import annotations

import io
import random
import re
import tarfile
import tempfile
from pathlib import Path

import django_rq
from django.utils import timezone

from fleet.models import Dataset
from fleet.services.paths import source_root
from synthgen.models import SynthJob
from synthgen.services import launch
from synthgen.services import node as node_api
from training.models import BuildNode
from training.services.buildnode import BuildNodeError

#: "Small dataset": a style LoRA wants tens to hundreds of images, not a whole dataset.
MAX_IMAGES = 1000
MIN_IMAGES = 5
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
STAGE_TIMEOUT = 2 * 3600

DEFAULTS = {
    "trigger": "cctvframe",
    "caption": "{trigger}",
    "steps": 1500,
    "rank": 16,
    "alpha": 16,
    "lr": 1e-4,
    "resolution": 1024,
    "batch": 1,
    "base_model": "z_image_turbo",
    "save_every": 0,
}


def dataset_images(ds: Dataset) -> list[Path]:
    folder = source_root() / ds.name / "images"
    if not folder.is_dir():
        raise launch.LaunchError(f"{ds.name} has no images/ folder here (a cloud dataset?).")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT
                  and not p.name.startswith("."))


def _dataset(ref) -> Dataset:
    qs = Dataset.objects.filter(storage_type=Dataset.LOCAL)
    ds = None
    if isinstance(ref, int) or str(ref or "").isdigit():
        ds = qs.filter(pk=int(ref)).first()
    if ds is None and ref:
        ds = qs.filter(name=str(ref)).first()
    if ds is None:
        raise launch.LaunchError(f"No local dataset {ref!r}.")
    return ds


def _default_node():
    for n in BuildNode.objects.filter(status=BuildNode.ACTIVE):
        if node_api.has_synth(n) and node_api.can_launch(n):
            return n.pk
    return None


def train_params(body: dict) -> tuple[BuildNode, dict, list[Path]]:
    """Validate a training request: the node, the params sent to the box, and the image files."""
    node = launch.launch_node(body.get("node") or _default_node())
    name = str(body.get("name") or "").strip()
    if not NAME.match(name):
        raise launch.LaunchError("LoRA name: letters, digits, '.', '_', '-' (it becomes the file name).")
    taken = SynthJob.objects.filter(node=node, kind=SynthJob.TRAIN, folder=name).exclude(
        status__in=(SynthJob.FAILED, SynthJob.CANCELLED, SynthJob.LOST))
    if taken.exists():
        raise launch.LaunchError(f"A LoRA named {name!r} is already trained or training on {node.name}.")

    ds = _dataset(body.get("dataset"))
    files = dataset_images(ds)
    picked = [str(x) for x in body.get("images") or []]
    if picked:
        by_name = {p.name: p for p in files}
        missing = [x for x in picked if x not in by_name]
        if missing:
            raise launch.LaunchError(f"Not in {ds.name}: {', '.join(missing[:5])}"
                                     + (f" and {len(missing) - 5} more" if len(missing) > 5 else ""))
        files = [by_name[x] for x in dict.fromkeys(picked)]
    limit = body.get("limit")
    if limit not in (None, ""):
        limit = launch._num(limit, int, "limit", lo=1, hi=MAX_IMAGES)
        if limit < len(files):
            files = sorted(random.Random(int(body.get("seed") or 0)).sample(files, limit))
    if len(files) > MAX_IMAGES:
        raise launch.LaunchError(f"{ds.name} has {len(files)} images; a LoRA trains on a small set. "
                                 f"Pass limit (≤ {MAX_IMAGES}) or pick images.")
    if len(files) < MIN_IMAGES:
        raise launch.LaunchError(f"Only {len(files)} image(s); a LoRA needs at least {MIN_IMAGES}.")

    raw = {**DEFAULTS, **{k: v for k, v in (body.get("lora") or {}).items() if v not in (None, "")}}
    lora = {
        "name": name,
        "trigger": str(raw["trigger"]).strip(),
        "caption": str(raw["caption"]),
        "steps": launch._num(raw["steps"], int, "steps", lo=10, hi=100000),
        "rank": launch._num(raw["rank"], int, "rank", lo=1, hi=256),
        "alpha": launch._num(raw["alpha"], float, "alpha", lo=0.1, hi=512),
        "lr": launch._num(raw["lr"], float, "lr", lo=1e-7, hi=1e-1),
        "resolution": launch._num(raw["resolution"], int, "resolution", lo=256, hi=2048),
        "batch": launch._num(raw["batch"], int, "batch", lo=1, hi=64),
        "base_model": str(raw["base_model"]).strip(),
        "save_every": launch._num(raw["save_every"], int, "save_every", lo=0, hi=100000),
    }
    captions = body.get("captions") or {}
    if not isinstance(captions, dict):
        raise launch.LaunchError("captions must be {image name: caption}.")
    params = {
        "folder": name,
        "lora": lora,
        "dataset": {"pk": ds.pk, "name": ds.name, "count": len(files), "files": [p.name for p in files]},
        "captions": {str(k): str(v) for k, v in captions.items() if str(k) in {p.name for p in files}},
        "extra": launch._extra(body.get("extra")),
    }
    return node, params, files


def caption_for(params: dict, file_name: str) -> str:
    lora = params["lora"]
    text = params.get("captions", {}).get(file_name) or lora["caption"]
    return text.replace("{trigger}", lora["trigger"]).strip()


def submit(node: BuildNode, params: dict) -> SynthJob:
    job_id = launch._job_id(SynthJob.TRAIN)
    params = {**params, "job_id": job_id}
    job = SynthJob.objects.create(
        kind=SynthJob.TRAIN, node=node, job_id=job_id, folder=params["folder"],
        title=f"LoRA {params['folder']}", params=params, frame_count=params["dataset"]["count"],
        status=SynthJob.STAGING, progress={"message": "uploading the images to the node"},
        refreshed_at=timezone.now())
    from synthgen import jobs

    django_rq.get_queue("default").enqueue(jobs.stage_train_job, job.pk, job_timeout=STAGE_TIMEOUT)
    return job


def stage(job: SynthJob) -> SynthJob:
    """Upload the job's images + captions to the node, then queue it there."""
    if job.status != SynthJob.STAGING:
        return job
    params = job.params
    folder = source_root() / params["dataset"]["name"] / "images"
    try:
        from synthgen.services.images import cache_root

        (cache_root() / "tmp").mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(cache_root() / "tmp")) as tmp:
            tar_path = Path(tmp) / "data.tar"
            with tarfile.open(tar_path, "w") as tar:
                for name in params["dataset"]["files"]:
                    src = folder / name
                    if not src.is_file():
                        raise launch.LaunchError(f"{name} vanished from {params['dataset']['name']}.")
                    tar.add(str(src), arcname=name, recursive=False)
                    cap = caption_for(params, name).encode()
                    info = tarfile.TarInfo(f"{Path(name).stem}.txt")
                    info.size = len(cap)
                    tar.addfile(info, io.BytesIO(cap))
            node_api.put_data(job.node, job.job_id, tar_path)
        job.refresh_from_db()
        if job.status != SynthJob.STAGING:  # cancelled while uploading
            return job
        node_api.submit_job(job.node, job.job_id, SynthJob.TRAIN, params)
    except (BuildNodeError, launch.LaunchError, OSError) as exc:
        job.status, job.error = SynthJob.FAILED, f"Staging failed: {exc}"
        job.finished_at = timezone.now()
        job.save()
        return job
    job.status, job.progress = SynthJob.QUEUED, {"message": "queued on the node"}
    job.refreshed_at = timezone.now()
    job.save()
    return job


def trained_loras(node: BuildNode | None = None) -> list[dict]:
    """Every LoRA a finished training reported, newest first: what a generation can use."""
    qs = SynthJob.objects.filter(kind=SynthJob.TRAIN, status=SynthJob.DONE).select_related("node")
    if node is not None:
        qs = qs.filter(node=node)
    out = []
    for j in qs:
        res = j.result or {}
        if not res.get("file"):
            continue
        lora = (j.params or {}).get("lora") or {}
        out.append({"name": j.folder, "file": res["file"], "trigger": res.get("trigger") or lora.get("trigger"),
                    "job": j.pk, "node": {"pk": j.node_id, "name": j.node.name},
                    "dataset": ((j.params or {}).get("dataset") or {}).get("name"),
                    "images": j.frame_count, "steps": lora.get("steps"),
                    "finished_at": j.finished_at.isoformat() if j.finished_at else None})
    return out
