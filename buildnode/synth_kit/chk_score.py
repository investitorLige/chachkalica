"""Template: score a generated set from Chackalica. Copy it, fill in detect().

chk_runner.py runs this with ``--params <params.json>``. The run in
``job["run_dir"]`` already exists (a generation wrote it); this script runs the
detector over its images and records what it found. Nothing is regenerated and
no image is touched. Earlier scorings stay under ``<run>/scorings/``.

What ``job`` holds (see docs/synthetic-runs.md, "Launching from Chackalica"):

    job["folder"], job["run_dir"], job["job_id"]
    job["detector"]  {"name", "weights", "script", "threshold", "classes", "target_class"}
    job["known_at"]  the "already known" cut, e.g. 0.85
    job["band"]      {"metric", "min", "max", "label", "unit"} or null
    job["only"]      "all" or "unscored"; frames to (re)score
    job["extra"]     anything typed into the form's "extra params" box

``CHK_FAKE=1`` invents detections instead of calling detect(), to test the loop.
"""

from __future__ import annotations

import os
import random
import sys

from chk_synth import ScoreWriter, load_job, progress


def detect(image_path: str, det: dict, extra: dict) -> list:
    """Run the detector on one image. Replace this with the detector_a call.

    Return every detection above ``det["threshold"]`` as
    ``{"cls": "gun", "conf": 0.73, "box": [x1, y1, x2, y2]}`` in pixels.
    An empty list is a miss. Load the model once, outside this function.
    """
    raise NotImplementedError("fill in detect() in chk_score.py (or set CHK_FAKE=1 to test)")


def target_height_pct(frame: dict) -> dict:
    """Metrics measured per frame. Return {} if you do not measure any."""
    return {}


def main() -> int:
    job = load_job()
    det = job.get("detector") or {}
    extra = job.get("extra") or {}
    fake = os.environ.get("CHK_FAKE") == "1"
    rng = random.Random(job.get("job_id"))
    with ScoreWriter.from_job(job) as sc:
        todo = [f for f in sc.frames if not f.get("failed")
                and (job.get("only") != "unscored" or not f.get("detections"))]
        print(f"scoring {len(todo)} of {len(sc.frames)} frame(s) with {det.get('name')}" + (" (FAKE)" if fake else ""), flush=True)
        for i, f in enumerate(todo):
            if fake:
                w, h = f.get("width") or 1024, f.get("height") or 576
                dets = [] if rng.random() < 0.4 else [{"cls": (det.get("classes") or ["gun"])[0],
                                                        "conf": round(rng.uniform(0.35, 0.99), 3),
                                                        "box": [w * 0.4, h * 0.4, w * 0.5, h * 0.55]}]
            else:
                dets = detect(f["path"], det, extra)
            sc.score(f["id"], detections=dets, metrics=target_height_pct(f))
            progress(i + 1, len(todo), f["id"])
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
