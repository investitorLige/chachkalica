"""Run trainer jobs on a full build node: ship the inputs, bring the results back.

The trainer takes absolute paths and opens them as-is; here every container shares
one disk (the SHARED FILESYSTEM note in the root ``docker-compose.yml``). A build
node is another machine, so before a job starts this module makes the node hold
the same files **at the same paths** — then the config YAML Django already wrote
runs there unmodified, and :mod:`training.services.runner` drives the node with the
same API it drives the local trainer with (see ``runner._target``).

What a job needs is read off its YAML/payload: every string that names an existing
path under ``/app/data`` or ``/app/models`` (a dataset directory, a checkpoint and
its same-stem siblings, a weights folder), every Hugging Face repo id with a local
cache entry, plus the small detector backbones and ``/app/models``, which adapters
reach for by default without the config naming them.

Sync rules:

* **Inputs are mirrored and cached.** Each input root is compared by (size, mtime)
  against the node's copy; only what differs goes up, and files the node has but
  this box no longer does are deleted there — a dataset that lost images here must
  lose them on the node too, or the node trains on different data. What stays on
  the node between jobs is this cache and nothing else.
* **TensorRT engines never travel.** An engine only loads on the GPU that built it.
  A path to ``x.engine`` is rewritten, in the copy of the YAML the node gets, to
  the ``x.onnx`` beside it (which runs anywhere through onnxruntime). An engine
  with no ONNX next to it cannot run on a node, and the job says so up front.
* **Outputs come back, then leave the node.** While a job runs its output directory
  is pulled every :data:`SYNC_INTERVAL` seconds (training: ``last.pt``, metrics,
  logs — so a dead node costs at most that much progress, and Resume works from
  here). At the end it is pulled once more in full and deleted on the node.

The node half is ``buildnode/compute.py``; operator docs are ``docs/build-nodes.md``.
"""

from __future__ import annotations

import io
import logging
import os
import re
import tarfile
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import requests
import yaml

from training.services.buildnode import BuildNodeError, _check, _headers

logger = logging.getLogger(__name__)

#: The shared trees. Mounted at these same paths on the node (its own volumes).
DATA_ROOT = "/app/data"
MODELS_ROOT = "/app/models"
ROOTS = (DATA_ROOT, MODELS_ROOT)
#: Never staged: engines are GPU-locked (they are swapped for ONNX instead) and
#: .bak files are hand-kept history nobody runs. chachkalica.json describes the
#: folder to people (fleet/services/data_manifest.py); no job reads it.
STAGE_EXCLUDE = (".engine", ".bak", "/chachkalica.json")
HF_HUB = DATA_ROOT + "/hf_cache/hub"
#: Hugging Face repos at most this big are always staged (the detector backbones,
#: 15–250 MB each), because adapters fall back to one by default without the
#: config naming it. The LLM repos (16–60 GB) are only staged if a job names them.
HF_SMALL_REPO_BYTES = 1 << 30

#: One upload/download request carries at most this much. Each batch lands in the
#: cache on its own, so an interrupted 7 GB dataset upload resumes where it stopped.
BATCH_BYTES = 512 << 20
BATCH_FILES = 20_000

#: How often a running job's output directory is copied back.
SYNC_INTERVAL = int(os.getenv("NODE_SYNC_INTERVAL", "600"))
#: A file modified this recently is skipped by an in-progress pull: torch.save
#: writes checkpoints in place, so a younger last.pt may be half-written. The final
#: pull, after the job has exited, takes everything.
SETTLE_SECONDS = 30

TIMEOUT = 60
TRANSFER_TIMEOUT = 3600

#: Files whose same-stem siblings (exported ONNX, meta sidecars) travel with them.
_MODEL_SUFFIXES = (".pt", ".pth", ".onnx")

_HF_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


class ComputeError(BuildNodeError):
    """A job cannot be staged on, or collected from, a build node."""


# ── paths ────────────────────────────────────────────────────────────────────


def _root_of(norm: str) -> str | None:
    for root in ROOTS:
        if norm == root or norm.startswith(root + "/"):
            return root
    return None


def _under(norm: str, top: str) -> bool:
    return norm == top or norm.startswith(top.rstrip("/") + "/")


def walk(top: str, exclude: Iterable[str] = ()) -> dict:
    """``{"files": {path: [size, mtime]}, "links": {path: target}}`` under ``top``.

    Mirrors ``buildnode.compute._walk`` exactly — both sides must describe a tree
    the same way or every sync re-sends everything. mtime is whole seconds, the
    resolution a tar header carries.
    """
    exclude = tuple(exclude)
    files: dict[str, list] = {}
    links: dict[str, str] = {}

    def visit(path: str) -> None:
        if exclude and path.endswith(exclude):
            return
        if os.path.islink(path):
            links[path] = os.readlink(path)
            return
        try:
            st = os.stat(path)
        except OSError:
            return
        files[path] = [st.st_size, int(st.st_mtime)]

    if os.path.islink(top) or os.path.isfile(top):
        visit(top)
    elif os.path.isdir(top):
        for dirpath, dirnames, filenames in os.walk(top):
            keep = []
            for name in dirnames:
                full = os.path.join(dirpath, name)
                if os.path.islink(full):
                    visit(full)
                else:
                    keep.append(name)
            dirnames[:] = keep
            for name in filenames:
                visit(os.path.join(dirpath, name))
    return {"files": files, "links": links}


def _walk_all(tops: Iterable[str], exclude: Iterable[str] = ()) -> dict:
    files: dict[str, list] = {}
    links: dict[str, str] = {}
    for top in tops:
        found = walk(top, exclude)
        files.update(found["files"])
        links.update(found["links"])
    return {"files": files, "links": links}


def _dir_bytes(top: str) -> int:
    return sum(size for size, _ in walk(top)["files"].values())


# ── working out what a job needs ─────────────────────────────────────────────


@dataclass
class Plan:
    """What to mirror onto the node for one job, and how its YAML must change."""

    roots: set[str] = field(default_factory=set)
    #: engine path -> ONNX path, applied to the node's copy of the YAML/payload.
    rewrites: dict[str, str] = field(default_factory=dict)
    #: Paths the job names under the shared roots that do not exist here. Not an
    #: error by itself (a field can name an output to create), but logged, because
    #: it is the first thing to check when a job fails on a node with "not found".
    missing: set[str] = field(default_factory=set)

    def minimal_roots(self) -> list[str]:
        """``roots`` with anything already covered by another root dropped."""
        out: list[str] = []
        for root in sorted(self.roots, key=len):
            if not any(_under(root, kept) for kept in out):
                out.append(root)
        return sorted(out)


def _strings(doc: Any):
    if isinstance(doc, str):
        yield doc
    elif isinstance(doc, dict):
        for value in doc.values():
            yield from _strings(value)
    elif isinstance(doc, (list, tuple)):
        for value in doc:
            yield from _strings(value)


def _rewrite(doc: Any, rewrites: dict[str, str]) -> Any:
    if isinstance(doc, str):
        return rewrites.get(doc, doc)
    if isinstance(doc, dict):
        return {k: _rewrite(v, rewrites) for k, v in doc.items()}
    if isinstance(doc, list):
        return [_rewrite(v, rewrites) for v in doc]
    return doc


def _add_file(plan: Plan, norm: str) -> None:
    """A file plus its same-stem siblings: ``best.pt`` brings ``best.onnx`` and
    ``best.meta.json`` along, because chachak prefers an ONNX exported beside a
    checkpoint when one exists — the node must make the same choice this box would."""
    plan.roots.add(norm)
    directory, name = os.path.split(norm)
    if not name.endswith(_MODEL_SUFFIXES):
        return  # a video or a list file: just itself
    stem = name.split(".", 1)[0]
    try:
        siblings = os.listdir(directory)
    except OSError:
        return
    for other in siblings:
        if other != name and other.startswith(stem + ".") and not other.endswith(STAGE_EXCLUDE):
            full = os.path.join(directory, other)
            if os.path.isfile(full):
                plan.roots.add(full)


def _engine_replacement(norm: str) -> str:
    base = norm[: -len(".engine")]
    onnx, meta = base + ".onnx", base + ".meta.json"
    if os.path.isfile(onnx) and os.path.isfile(meta):
        return onnx
    raise ComputeError(
        f"{norm} is a TensorRT engine — it only loads on the GPU that built it, and "
        f"there is no {os.path.basename(onnx)} + {os.path.basename(meta)} beside it "
        f"for the node to run instead. Export the model to ONNX next to it, or run "
        f"this job on the local trainer."
    )


def plan_inputs(doc: Any, *, skip: Iterable[str] = ()) -> Plan:
    """The inputs ``doc`` (a parsed config/request/payload) names. ``skip`` are
    trees handled by the caller (the job's own output directory)."""
    skip = [os.path.normpath(s) for s in skip if s]
    plan = Plan()
    for value in _strings(doc):
        value = value.strip()
        if value.startswith("/"):
            norm = os.path.normpath(value)
            root = _root_of(norm)
            if root is None or norm == root or any(_under(norm, s) for s in skip):
                continue
            if not os.path.lexists(norm):
                plan.missing.add(norm)
                continue
            if os.path.isdir(norm):
                # A whole category (/app/data/source, /app/data/hf_cache) is never
                # one job's input; naming it is a config bug, not a 50 GB upload.
                if os.path.dirname(norm) == root:
                    logger.warning("not staging top-level directory %s", norm)
                    continue
                plan.roots.add(norm)
            elif norm.endswith(".engine"):
                onnx = _engine_replacement(norm)
                plan.rewrites[value] = onnx
                _add_file(plan, onnx)
            else:
                _add_file(plan, norm)
        elif _HF_ID.match(value):
            org, name = value.split("/", 1)
            repo = os.path.join(HF_HUB, f"models--{org}--{name}")
            if os.path.isdir(repo):
                plan.roots.add(repo)

    # Implicit inputs: what adapters reach for when the config does not say.
    if os.path.isdir(HF_HUB):
        for entry in os.listdir(HF_HUB):
            repo = os.path.join(HF_HUB, entry)
            if entry.startswith("models--") and os.path.isdir(repo) and repo not in plan.roots:
                if _dir_bytes(repo) <= HF_SMALL_REPO_BYTES:
                    plan.roots.add(repo)
    if os.path.isdir(MODELS_ROOT):
        for entry in os.listdir(MODELS_ROOT):
            full = os.path.join(MODELS_ROOT, entry)
            if not entry.endswith(STAGE_EXCLUDE):
                plan.roots.add(full)
    return plan


# ── talking to the node ──────────────────────────────────────────────────────


def _post(node, path: str, body: dict, *, timeout: float = TIMEOUT) -> dict:
    resp = requests.post(f"{node.api_url}{path}", json=body, headers=_headers(node),
                         timeout=timeout)
    return _check(resp, node, path).json()


def require_compute(node) -> None:
    """Refuse up front a node that cannot run jobs (a slim, build-only node)."""
    from training.services.buildnode import health

    try:
        body = health(node)
    except Exception as exc:  # noqa: BLE001
        raise ComputeError(f"build node {node.name} is unreachable: {exc}") from exc
    compute = body.get("compute") or {}
    if not compute.get("enabled"):
        raise ComputeError(
            f"build node {node.name} is a build-only node (no trainer). Install the full "
            f"node from buildnode/make_blob.sh to train and evaluate there."
        )
    if not (compute.get("trainer") or {}).get("reachable"):
        raise ComputeError(f"build node {node.name}: its trainer is not answering — "
                           f"see `docker logs chachkalica-node` on that machine.")
    if body.get("status") != "ok":
        raise ComputeError(f"build node {node.name} reports {body.get('status')!r} "
                           f"(no usable GPU visible to it).")


def _batches(paths: list[str], sizes: dict[str, int]):
    batch: list[str] = []
    total = 0
    for path in paths:
        size = sizes.get(path, 0)
        if batch and (total + size > BATCH_BYTES or len(batch) >= BATCH_FILES):
            yield batch
            batch, total = [], 0
        batch.append(path)
        total += size
    if batch:
        yield batch


def _upload_batch(node, paths: list[str], extras: dict[str, bytes] | None = None) -> None:
    with tempfile.TemporaryFile(suffix=".tar") as tmp:
        with tarfile.open(fileobj=tmp, mode="w:", format=tarfile.PAX_FORMAT) as tar:
            for path in paths:
                tar.add(path, arcname=path.lstrip("/"), recursive=False)
            for path, data in (extras or {}).items():
                info = tarfile.TarInfo(path.lstrip("/"))
                info.size = len(data)
                info.mtime = int(time.time())
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(data))
        tmp.seek(0)
        resp = requests.post(
            f"{node.api_url}/compute/upload", data=tmp,
            headers={**_headers(node), "Content-Type": "application/x-tar"},
            timeout=TRANSFER_TIMEOUT,
        )
    _check(resp, node, "/compute/upload")


def _verify_sent(node, roots: list[str], sent: list[str]) -> None:
    """Check that every file just uploaded arrived as it is here (size, mtime);
    send the ones that did not once more, then give up loudly.

    A tar member is packed at the size its file has at that moment and the node
    unpacks exactly that, so a copy cut short -- a file still being written
    here, or a transfer that ended early -- would otherwise pass for the real
    one. This cannot see damage after the check: a node that crashes before
    the upload reaches its disk loses the tail of a file it had reported whole
    (2026-12-09: a 251 MB ONNX came back as 52 MiB with the right mtime). The
    DeepStream runner checks the ONNX itself before building
    (``dsrunner.build.check_source``), and staging again after a reboot sends
    whatever no longer matches."""
    sent_set = set(sent)
    for attempt in (1, 2):
        local = _walk_all(roots, STAGE_EXCLUDE)["files"]
        remote = _post(node, "/compute/manifest",
                       {"roots": roots, "exclude_suffixes": list(STAGE_EXCLUDE)},
                       timeout=TRANSFER_TIMEOUT).get("files") or {}
        bad = [p for p in sorted(sent_set) if p in local and remote.get(p) != local[p]]
        if not bad:
            return
        logger.warning("node %s: %d staged file(s) differ from this box's (attempt %d): %s",
                       node.name, len(bad), attempt,
                       ", ".join(f"{p} here {local[p]} there {remote.get(p)}" for p in bad[:5]))
        if attempt == 2:
            raise ComputeError(
                f"{len(bad)} file(s) did not arrive intact on {node.name} after two "
                f"uploads, e.g. {bad[0]} (here {local[bad[0]]}, there {remote.get(bad[0])})")
        sizes = {p: local[p][0] for p in bad}
        for batch in _batches(bad, sizes):
            _upload_batch(node, batch)


def stage(node, plan: Plan, extras: dict[str, bytes] | None = None) -> dict:
    """Mirror ``plan``'s inputs onto ``node`` and write ``extras`` (path -> bytes,
    e.g. the job's rewritten YAML). Returns transfer stats for the log."""
    roots = plan.minimal_roots()
    for path in sorted(plan.missing):
        logger.warning("node %s: job names %s, which does not exist here", node.name, path)

    local = _walk_all(roots, STAGE_EXCLUDE)
    remote = _post(node, "/compute/manifest",
                   {"roots": roots, "exclude_suffixes": list(STAGE_EXCLUDE)},
                   timeout=TRANSFER_TIMEOUT)
    r_files, r_links = remote.get("files") or {}, remote.get("links") or {}

    send = [p for p, meta in local["files"].items() if r_files.get(p) != meta]
    send += [p for p, target in local["links"].items() if r_links.get(p) != target]
    gone = [p for p in (*r_files, *r_links) if p not in local["files"] and p not in local["links"]]

    if gone:
        _post(node, "/compute/delete", {"paths": gone}, timeout=TRANSFER_TIMEOUT)
    sizes = {p: meta[0] for p, meta in local["files"].items()}
    sent_bytes = 0
    for batch in _batches(sorted(send), sizes):
        _upload_batch(node, batch)
        sent_bytes += sum(sizes.get(p, 0) for p in batch)
        logger.info("node %s: uploaded %d file(s), %.1f MB so far",
                    node.name, len(batch), sent_bytes / 1e6)
    if send:
        _verify_sent(node, roots, sorted(send))
    if extras:
        _upload_batch(node, [], extras)

    stats = {
        "roots": len(roots),
        "files": len(local["files"]) + len(local["links"]),
        "uploaded": len(send),
        "uploaded_mb": round(sent_bytes / 1e6, 1),
        "deleted": len(gone),
    }
    logger.info("node %s: staged %s", node.name, stats)
    return stats


def _extract_local(tar_path: Path, top: str) -> int:
    top = os.path.normpath(top)
    count = 0
    with tarfile.open(tar_path, "r:") as tar:
        members = []
        for member in tar.getmembers():
            norm = os.path.normpath("/" + member.name.lstrip("/"))
            if not _under(norm, top):
                raise ComputeError(f"node returned {norm}, outside {top}; refusing")
            if member.issym():
                target = os.path.normpath(os.path.join(os.path.dirname(norm), member.linkname))
                if member.linkname.startswith("/") or not _under(target, top):
                    raise ComputeError(f"node returned a link escaping {top}: {norm}")
            elif not member.isfile():
                raise ComputeError(f"node returned a non-file member {norm}; refusing")
            if os.path.islink(norm) or os.path.isfile(norm):
                os.unlink(norm)
            member.name = norm.lstrip("/")
            members.append(member)
            count += 1
        tar.extractall("/", members=members, filter="tar")
    return count


def pull(node, top: str, *, settle: int = 0) -> int:
    """Copy whatever differs under ``top`` from the node to here. Local files the
    node does not have are left alone. Returns the number of files copied."""
    top = os.path.normpath(top)
    remote = _post(node, "/compute/manifest", {"roots": [top]}, timeout=TRANSFER_TIMEOUT)
    local = walk(top)
    now = time.time()
    r_files = remote.get("files") or {}
    want = [
        p for p, meta in r_files.items()
        if local["files"].get(p) != meta and (not settle or now - meta[1] >= settle)
        # A file the trainer is still writing (it renames it into place when done).
        and not p.endswith(".partial")
    ]
    want += [p for p, target in (remote.get("links") or {}).items()
             if local["links"].get(p) != target]
    sizes = {p: meta[0] for p, meta in r_files.items()}
    copied = 0
    for batch in _batches(sorted(want), sizes):
        with tempfile.NamedTemporaryFile(suffix=".tar") as tmp:
            with requests.post(
                f"{node.api_url}/compute/archive", json={"paths": batch},
                headers=_headers(node), timeout=TRANSFER_TIMEOUT, stream=True,
            ) as resp:
                _check(resp, node, "/compute/archive")
                for chunk in resp.iter_content(chunk_size=4 << 20):
                    if chunk:
                        tmp.write(chunk)
            tmp.flush()
            copied += _extract_local(Path(tmp.name), top)
    if copied:
        logger.info("node %s: pulled %d file(s) under %s", node.name, copied, top)
    return copied


def release(node, path: str) -> None:
    """Delete a job's output on the node. Best effort: a failure costs disk there,
    never a result here."""
    try:
        _post(node, "/compute/release", {"path": os.path.normpath(path)})
    except Exception as exc:  # noqa: BLE001
        logger.warning("node %s: could not release %s: %s", node.name, path, exc)


def clear_cache(node) -> dict:
    return _post(node, "/compute/clear", {}, timeout=TRANSFER_TIMEOUT)


# ── per-job glue ─────────────────────────────────────────────────────────────


def _load_yaml(path: str) -> Any:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def stage_yaml_job(node, yaml_path: str, output_dir: str) -> dict:
    """Stage a job driven by one YAML (training config, eval/pipeline request).

    The job's output directory goes too when it already exists here — a resume
    needs its ``last.pt``, an approved crop stage its crop cache — and is mirrored
    like any input, so the node starts from exactly the state this box has.
    """
    require_compute(node)
    doc = _load_yaml(yaml_path)
    plan = plan_inputs(doc, skip=[output_dir])
    if output_dir and os.path.isdir(output_dir):
        plan.roots.add(os.path.normpath(output_dir))
    if plan.rewrites:
        text = yaml.safe_dump(_rewrite(doc, plan.rewrites), sort_keys=False).encode()
        for engine, onnx in plan.rewrites.items():
            logger.info("node %s: %s runs as %s (engines are GPU-locked)", node.name, engine, onnx)
    else:
        text = Path(yaml_path).read_bytes()
    return stage(node, plan, extras={os.path.normpath(yaml_path): text})


def stage_payload(node, payload: dict, request_path: str, request: dict,
                  output_dir: str) -> tuple[dict, dict]:
    """Stage a job described by a dict (the video eval request). Returns
    ``(rewritten request, stats)``; the request is written to ``request_path`` on
    the node only."""
    require_compute(node)
    # The output directory is NOT staged: this job writes its files from scratch.
    plan = plan_inputs({"payload": payload, "request": request}, skip=[output_dir])
    rewritten = _rewrite(request, plan.rewrites)
    text = yaml.safe_dump(rewritten, sort_keys=False).encode()
    stats = stage(node, plan, extras={os.path.normpath(request_path): text})
    return rewritten, stats


class NodeSync:
    """A running job's link back: periodic pulls while it runs, one final pull and
    a release on the node when it ends. A no-op for a local job (``node=None``)."""

    def __init__(self, node, output_dir: str, *, interval: int | None = None):
        self.node = node
        self.output_dir = output_dir
        self.interval = SYNC_INTERVAL if interval is None else interval
        self._last = time.monotonic()

    def tick(self) -> None:
        if self.node is None or not self.output_dir:
            return
        if time.monotonic() - self._last < self.interval:
            return
        self._last = time.monotonic()
        try:
            pull(self.node, self.output_dir, settle=SETTLE_SECONDS)
        except Exception as exc:  # noqa: BLE001 - a missed sync is retried next tick
            logger.warning("node %s: periodic pull of %s failed: %s",
                           self.node.name, self.output_dir, exc)

    def collect(self, *, release_after: bool = True) -> None:
        """Pull everything. Raises if that fails — then the node keeps the output
        (nothing is released) and the error says where it is."""
        if self.node is None or not self.output_dir:
            return
        try:
            pull(self.node, self.output_dir)
        except Exception as exc:
            raise ComputeError(
                f"could not copy {self.output_dir} back from build node {self.node.name}: "
                f"{exc}. It is still on the node; reconcile the row to retry.") from exc
        if release_after:
            release(self.node, self.output_dir)

    def collect_quietly(self, *, release_after: bool = True) -> None:
        """``collect`` for a job that already failed: bring back what there is (the
        log is the useful part) without masking the job's own error."""
        try:
            self.collect(release_after=release_after)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s", exc)
