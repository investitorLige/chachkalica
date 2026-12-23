"""HTTP client for the vlm-backend service.

The VLM runs in its own torch/CUDA container behind a small FastAPI service
(``chachkalica/ml_backends/vlm/service.py``), the same arrangement the trainer
and the SAM backend already use. Frames are handed over as *paths* on the shared
``data/`` mount rather than base64 — the convention
``docs/camera-live-inference.md`` explains under "Why frames go through the
filesystem", and the same way ``training.services.runner.predict_image`` works.
"""

import os

import requests

HEALTH_TIMEOUT = 10

# A wedged backend must not pin an rq worker forever, so every inference call is
# bounded. Generous, because a cold first call also pays for loading the model.
INFER_TIMEOUT = 600


def base_url() -> str:
    # Service name inside the unified compose stack; VLM_BACKEND_URL lets the
    # standalone stack point at a host-published port instead.
    return os.getenv("VLM_BACKEND_URL", "http://vlm-backend:9091").rstrip("/")


def health() -> dict:
    resp = requests.get(f"{base_url()}/health", timeout=HEALTH_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def unload() -> dict:
    """Ask the backend to drop its warm model and free the GPU."""
    resp = requests.post(f"{base_url()}/unload", timeout=HEALTH_TIMEOUT * 6)
    resp.raise_for_status()
    return resp.json()


def infer(image_path: str, config: dict, prompt: str, mode: str = "text") -> dict:
    """Ask the backend what it sees in one frame.

    ``config`` is a :meth:`vlm.models.VlmModel.config` payload — the snapshot
    stored on the run, so a run keeps calling the model it started with even if
    the catalogue row is edited mid-flight.

    ``mode="yesno"`` asks for a yes/no answer scored by P(yes) from the
    model's logits, returned as ``score``.

    Returns ``{"text": ..., "latency_ms": ..., "score": ...}``.
    """
    payload = {
        "image_path": image_path,
        "mode": mode,
        "prompt": prompt,
        "backend": config.get("backend", "transformers"),
        "family": config.get("family", ""),
        "weights": config.get("weights", ""),
        "quantization": config.get("quantization", ""),
        "max_new_tokens": config.get("max_new_tokens", 128),
    }
    resp = requests.post(f"{base_url()}/infer", json=payload, timeout=INFER_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


# ── on a build node ──────────────────────────────────────────────────────────
# A full build node runs the same VLM backend beside its trainer
# (buildnode/entrypoint_full.sh). The weights are mirrored there once through the
# compute file sync and stay cached; each frame travels with its own call, since
# a video eval's frames only exist as they are decoded.


def _weights_root(weights: str) -> str | None:
    """The local tree holding ``weights`` (an HF repo id or a path), to mirror."""
    import os

    from training.services import compute

    weights = (weights or "").strip()
    if weights.startswith("/"):
        norm = os.path.normpath(weights)
        return norm if compute._root_of(norm) and os.path.exists(norm) else None
    if "/" in weights:
        org, name = weights.split("/", 1)
        repo = os.path.join(compute.HF_HUB, f"models--{org}--{name}")
        return repo if os.path.isdir(repo) else None
    return None


def prepare_node(node, config: dict) -> dict:
    """Check ``node`` can run a VLM and mirror the model's weights onto it.

    Only what the node lacks is uploaded, so the first eval of a 16–60 GB model
    on a node pays for the copy and later ones cost a manifest comparison.
    """
    from training.services import buildnode, compute

    compute.require_compute(node)
    vlm = (buildnode.health(node).get("compute") or {}).get("vlm") or {}
    if not vlm.get("reachable"):
        raise compute.ComputeError(
            f"build node {node.name} has no VLM backend answering"
            f"{': ' + vlm['error'] if vlm.get('error') else ''}. Reinstall it from a "
            f"blob built after VLM support was added (buildnode/make_blob.sh).")
    root = _weights_root(config.get("weights", ""))
    if root is None:
        raise compute.ComputeError(
            f"{config.get('weights')!r} is not in data/hf_cache here, so there is "
            f"nothing to copy to build node {node.name}.")
    plan = compute.Plan(roots={root})
    return compute.stage(node, plan)


def infer_on_node(node, image_path: str, config: dict, prompt: str,
                  mode: str = "text") -> dict:
    """:func:`infer`, on ``node``: same answer shape."""
    import json

    from training.services.buildnode import _check, _headers

    payload = {
        "mode": mode,
        "prompt": prompt,
        "backend": config.get("backend", "transformers"),
        "family": config.get("family", ""),
        "weights": config.get("weights", ""),
        "quantization": config.get("quantization", ""),
        "max_new_tokens": config.get("max_new_tokens", 128),
    }
    with open(image_path, "rb") as handle:
        resp = requests.post(
            f"{node.api_url}/vlm/infer", headers=_headers(node),
            files={"image": ("frame.jpg", handle, "image/jpeg")},
            data={"payload": json.dumps(payload)}, timeout=INFER_TIMEOUT)
    return _check(resp, node, "/vlm/infer").json()


def unload_node(node) -> None:
    """Free the node's GPU after a run, rather than waiting for its idle reaper:
    the node's trainer may want it next. Never raises."""
    from training.services.buildnode import _headers

    try:
        requests.post(f"{node.api_url}/vlm/unload", headers=_headers(node),
                      timeout=HEALTH_TIMEOUT * 6)
    except requests.RequestException:
        pass
