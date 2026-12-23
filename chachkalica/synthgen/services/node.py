"""Talk to a build node's ``/synth`` endpoints (``buildnode/synth.py``)."""

from __future__ import annotations

from pathlib import Path

import requests

from training.services.buildnode import BuildNodeError, _detail, _headers

LIST_TIMEOUT = 20
RUN_TIMEOUT = 60
IMAGE_TIMEOUT = 30
ARCHIVE_TIMEOUT = 3600


def has_synth(node) -> bool:
    return bool(((node.last_health or {}).get("synth") or {}).get("enabled"))


def _get(node, path: str, *, timeout: float, **kwargs):
    try:
        resp = requests.get(f"{node.api_url}{path}", headers=_headers(node), timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise BuildNodeError(f"{node.name}: {exc}") from exc
    if resp.status_code != 200:
        raise BuildNodeError(f"{node.name}{path}: HTTP {resp.status_code}: {_detail(resp)}")
    return resp


def list_runs(node) -> list[dict]:
    return _get(node, "/synth/runs", timeout=LIST_TIMEOUT).json().get("runs") or []


def get_run(node, folder: str) -> dict:
    return _get(node, f"/synth/runs/{requests.utils.quote(folder, safe='')}", timeout=RUN_TIMEOUT).json()


def get_file(node, folder: str, file: str, thumb: int | None = None) -> tuple[bytes, str]:
    path = f"/synth/runs/{requests.utils.quote(folder, safe='')}/file/{requests.utils.quote(file)}"
    resp = _get(node, path, timeout=IMAGE_TIMEOUT, params={"thumb": thumb} if thumb else None)
    return resp.content, resp.headers.get("content-type", "application/octet-stream")


def download_archive(node, folder: str, files: list[str], dest: Path) -> None:
    """Stream a tar of ``files`` (relative to the run) into ``dest``."""
    url = f"{node.api_url}/synth/runs/{requests.utils.quote(folder, safe='')}/archive"
    try:
        with requests.post(url, json={"files": files}, headers=_headers(node),
                           timeout=ARCHIVE_TIMEOUT, stream=True) as resp:
            if resp.status_code != 200:
                raise BuildNodeError(f"{node.name} archive: HTTP {resp.status_code}: {_detail(resp)}")
            with open(dest, "wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)
    except requests.RequestException as exc:
        raise BuildNodeError(f"{node.name}: {exc}") from exc


# ── launching (buildnode/synth.py, "the spool") ─────────────────────────────

JOB_TIMEOUT = 20


def jobs_info(node) -> dict:
    """``{"enabled", "runner": {"alive", "kinds", "busy", "age_s"}}`` from the last ping."""
    return ((node.last_health or {}).get("synth") or {}).get("jobs") or {"enabled": False}


def can_launch(node) -> bool:
    return has_synth(node) and bool(jobs_info(node).get("enabled"))


def _post(node, path: str, body: dict | None = None):
    try:
        resp = requests.post(f"{node.api_url}{path}", json=body or {}, headers=_headers(node), timeout=JOB_TIMEOUT)
    except requests.RequestException as exc:
        raise BuildNodeError(f"{node.name}: {exc}") from exc
    if resp.status_code != 200:
        raise BuildNodeError(f"{node.name}{path}: HTTP {resp.status_code}: {_detail(resp)}")
    return resp


def submit_job(node, job_id: str, kind: str, params: dict) -> dict:
    return _post(node, "/synth/jobs", {"id": job_id, "kind": kind, "params": params}).json()


def put_data(node, job_id: str, tar_path: Path) -> dict:
    """Upload a training job's images (a tar) into the node's spool, before the job is queued."""
    url = f"{node.api_url}/synth/data/{requests.utils.quote(job_id, safe='')}"
    try:
        with open(tar_path, "rb") as fh:
            resp = requests.put(url, data=fh, headers={**_headers(node), "Content-Type": "application/x-tar"},
                                timeout=ARCHIVE_TIMEOUT)
    except requests.RequestException as exc:
        raise BuildNodeError(f"{node.name}: {exc}") from exc
    if resp.status_code != 200:
        raise BuildNodeError(f"{node.name} data upload: HTTP {resp.status_code}: {_detail(resp)}")
    return resp.json()


def list_jobs(node) -> dict:
    return _get(node, "/synth/jobs", timeout=JOB_TIMEOUT).json()


def get_job(node, job_id: str, log_bytes: int = 20000) -> dict:
    return _get(node, f"/synth/jobs/{requests.utils.quote(job_id, safe='')}", timeout=JOB_TIMEOUT,
                params={"log": log_bytes}).json()


def cancel_job(node, job_id: str) -> dict:
    return _post(node, f"/synth/jobs/{requests.utils.quote(job_id, safe='')}/cancel").json()


def job_missing(exc: BuildNodeError) -> bool:
    return "HTTP 404" in str(exc)
