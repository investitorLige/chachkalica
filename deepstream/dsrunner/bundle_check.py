"""Run an unpacked VMS bundle on one clip and record what it outputs, to compare
with the DeepStream eval of the same clip.

    python3 -m dsrunner.bundle_check <bundle dir> <clip.mp4> <out.jsonl> [--width W --height H]

The pipeline is the bundle's own (``deepstream/run_pipeline.sh`` for a person
pipeline, the ``config_infer.txt`` + NvSORT chain otherwise), built with
pyservicemaker so a probe after ``nvtracker`` can read the objects. Each frame
that has objects (or that the detector ran on) becomes one line in the eval's
predictions format: ``{"f", "b": [[class, conf, cx, cy, w, h], ...], "tid": [...]}``,
boxes normalized to the frame, highest confidence first.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

TRACKER_LIB = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"
UNTRACKED = 0xFFFFFFFFFFFFFFFF


def _props(text: str) -> dict:
    out = {}
    for part in text.split():
        key, value = part.split("=", 1)
        if key == "mode":
            out[key] = {"crops": 0, "gate": 1}[value]
            continue
        try:
            out[key] = int(value)
        except ValueError:
            out[key] = float(value)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle")
    ap.add_argument("clip")
    ap.add_argument("out")
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--at", default="tracker",
                    help="element whose output is recorded: tracker (default, what the VMS "
                         "gets) or model / merge (before the tracker, to debug)")
    ap.add_argument("--regions", default="",
                    help="person pipeline: also write each frame's regions (left, top, w, h) "
                         "as chachkaregions left them, to this JSONL")
    a = ap.parse_args()

    bundle = Path(a.bundle).resolve()
    ds = bundle / "deepstream"
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    people = manifest.get("pipeline") in ("people_detect_first", "people_gate_full")
    os.environ["GST_PLUGIN_PATH"] = str(ds) + (":" + os.environ["GST_PLUGIN_PATH"]
                                               if os.environ.get("GST_PLUGIN_PATH") else "")
    os.environ["USE_NEW_NVSTREAMMUX"] = "yes"
    from pyservicemaker import BatchMetadataOperator, Pipeline, Probe

    names = manifest["output"]["classes"]
    model_gie = int(manifest["output"].get("unique_component_id", 1))
    fh = open(a.out, "w")
    counts = {"frames": 0, "objects": 0}

    class Record(BatchMetadataOperator):
        def handle_metadata(self, batch_meta):
            for frame in batch_meta.frame_items:
                rows = []
                for obj in frame.object_items:
                    if int(obj.unique_component_id) != model_gie:
                        continue
                    r = obj.rect_params
                    w, h = r.width / a.width, r.height / a.height
                    cx, cy = r.left / a.width + w / 2, r.top / a.height + h / 2
                    oid = int(obj.object_id)
                    rows.append((round(float(obj.confidence), 4),
                                 [names[int(obj.class_id)], round(float(obj.confidence), 4),
                                  round(cx, 5), round(cy, 5), round(w, 5), round(h, 5)],
                                 -1 if oid == UNTRACKED else oid))
                rows.sort(key=lambda t: -t[0])
                fh.write(json.dumps({"f": int(frame.frame_number), "b": [r[1] for r in rows],
                                     "tid": [r[2] for r in rows]}, separators=(",", ":")) + "\n")
                counts["frames"] += 1
                counts["objects"] += len(rows)

    rfh = open(a.regions, "w") if a.regions else None

    class Regions(BatchMetadataOperator):
        def handle_metadata(self, batch_meta):
            for frame in batch_meta.frame_items:
                regs = [[round(o.rect_params.left), round(o.rect_params.top),
                         round(o.rect_params.width), round(o.rect_params.height)]
                        for o in frame.object_items if int(o.class_id) == 9999]
                if regs:
                    rfh.write(json.dumps({"f": int(frame.frame_number), "r": regs}) + "\n")

    p = Pipeline("bundle-check")
    p = p.add("nvurisrcbin", "src", {"uri": "file://" + str(Path(a.clip).resolve())})
    p = p.add("nvstreammux", "mux", {"batch-size": 1})
    chain = ["mux"]
    if people:
        regions = manifest["regions"]
        p = (p.add("nvinferserver", "det", {"config-file-path": str(ds / "config_infer_people.txt")})
             .add("chachkaregions", "regions", _props(regions["chachkaregions"]))
             .add("nvinferserver", "model", {"config-file-path": str(ds / "config_infer.txt")})
             .add("chachkamerge", "merge", _props(regions["chachkamerge"])))
        chain += ["det", "regions", "model", "merge"]
    else:
        p = p.add("nvinferserver", "model", {"config-file-path": str(ds / "config_infer.txt")})
        chain += ["model"]
    p = (p.add("nvtracker", "tracker", {"ll-lib-file": TRACKER_LIB,
                                        "ll-config-file": str(ds / "tracker_nvsort.yml"),
                                        "tracker-width": 640, "tracker-height": 384})
         .add("fakesink", "sink", {"sync": 0, "async": 0}))
    p = p.link(("src", "mux"), ("", "sink_%u"))
    p = p.link(*chain, "tracker", "sink").attach(a.at, Probe("record", Record()))
    if rfh is not None and people:
        p = p.attach("regions", Probe("regions", Regions()))
    p.start().wait()
    fh.close()
    if rfh is not None:
        rfh.close()
    print(json.dumps(counts), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
