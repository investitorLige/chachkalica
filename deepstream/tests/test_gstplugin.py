"""libnvdsgst_chachka.so's geometry against dsrunner/regions.py: the VMS bundle's
C++ person stage must crop the same pixels and keep the same boxes as the
DeepStream evals (and so, through test_regions.py, as chachak).

Compiles the plugin, so it runs where the DeepStream 9.1 headers are (the
ds-eval container)::

    docker compose exec ds-eval python3 -m unittest discover -s /app/deepstream/tests -p 'test_gstplugin.py'

Elsewhere it skips.
"""

from __future__ import annotations

import ctypes
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # deepstream/ -> dsrunner
from dsrunner import bundle, regions  # noqa: E402

DS_ROOT = Path("/opt/nvidia/deepstream/deepstream")


def _lib():
    if not (DS_ROOT / "sources" / "includes").is_dir():
        raise unittest.SkipTest("no DeepStream headers here")
    path = bundle.compile_gst_plugin(Path(tempfile.gettempdir()) / "chachka-gst-test",
                                     log=lambda *_: None)
    lib = ctypes.CDLL(str(path))
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    lib.chachka_person_regions.argtypes = [dp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                           ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                           ctypes.c_int, ip]
    lib.chachka_person_regions.restype = ctypes.c_int
    lib.chachka_overlap_nms.argtypes = [dp, dp, ip, ctypes.c_int, ctypes.c_double, ip]
    lib.chachka_overlap_nms.restype = ctypes.c_int
    return lib


def _people(rng: random.Random, n: int, fw: int, fh: int) -> list:
    out = []
    for _ in range(n):
        w = rng.uniform(1, fw * 0.6)
        h = rng.uniform(1, fh * 0.9)
        x = rng.uniform(0, fw - 1)
        y = rng.uniform(0, fh - 1)
        if rng.random() < 0.2:  # whole-pixel and .5 edges: the rounding cases
            x, y, w, h = (round(v * 2) / 2 for v in (x, y, w, h))
        out.append([x, y, min(fw, x + w), min(fh, y + h)])
    return out


class GstPluginGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _lib()

    def _regions(self, boxes, fw, fh, expand, min_size, min_area, gate):
        arr = np.ascontiguousarray(np.asarray(boxes, dtype=np.float64).reshape(-1, 4))
        out = np.zeros(max(1, len(arr)) * 4, dtype=np.int32)
        n = self.lib.chachka_person_regions(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(arr), fw, fh,
            expand, min_size, min_area, 1 if gate else 0,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        return [tuple(int(v) for v in out[4 * i: 4 * i + 4]) for i in range(n)]

    def test_regions_match_python(self):
        rng = random.Random(7)
        for trial in range(3000):
            fw, fh = rng.choice([(1920, 1080), (1280, 720), (640, 480), (200, 150), (3840, 2160)])
            boxes = _people(rng, rng.randint(0, 8), fw, fh)
            expand = rng.choice([0.0, 0.0, 0.1, 0.25, 0.5])
            min_size = rng.choice([0.0, 224.0, 320.0, 640.0])
            min_area = rng.choice([0.0, 4096.0, 1000.0])
            for gate, pipeline in ((False, regions.CROPS), (True, regions.GATE)):
                cfg = {"expand_ratio": expand, "min_box_size": min_size,
                       "min_person_box_area": min_area}
                want = [tuple(int(v) for v in r)
                        for r in regions.regions_for(pipeline, boxes, fw, fh, cfg)]
                got = self._regions(boxes, fw, fh, expand, min_size, min_area, gate)
                self.assertEqual(got, want, f"trial {trial} {pipeline} {fw}x{fh} {cfg} {boxes}")

    def test_nms_matches_python(self):
        rng = random.Random(11)
        for trial in range(3000):
            n = rng.randint(0, 12)
            boxes, scores, classes = [], [], []
            for _ in range(n):
                x, y = rng.uniform(0, 500), rng.uniform(0, 500)
                w, h = rng.uniform(1, 120), rng.uniform(1, 120)
                boxes.append([x, y, x + w, y + h])
                scores.append(round(rng.uniform(0.3, 1.0), rng.choice([2, 4])))
                classes.append(rng.randint(0, 3))
            if n > 1 and rng.random() < 0.5:  # near-duplicates and contained boxes
                for _ in range(rng.randint(1, 4)):
                    i = rng.randrange(len(boxes))
                    b = boxes[i]
                    j = rng.uniform(-3, 3)
                    boxes.append([b[0] + j, b[1] + j, b[2] - abs(j), b[3] + j])
                    scores.append(round(rng.uniform(0.3, 1.0), 2))
                    classes.append(classes[i] if rng.random() < 0.8 else rng.randint(0, 3))
            thr = rng.choice([0.3, 0.5, 0.7])
            want = regions.overlap_nms(np.asarray(boxes).reshape(-1, 4), scores, classes, thr)
            arr = np.ascontiguousarray(np.asarray(boxes, dtype=np.float64).reshape(-1, 4))
            sc = np.ascontiguousarray(np.asarray(scores, dtype=np.float64))
            cl = np.ascontiguousarray(np.asarray(classes, dtype=np.int32))
            keep = np.zeros(max(1, len(boxes)), dtype=np.int32)
            k = self.lib.chachka_overlap_nms(
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                cl.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(boxes), thr,
                keep.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
            self.assertEqual([int(v) for v in keep[:k]], [int(v) for v in want], f"trial {trial}")


if __name__ == "__main__":
    unittest.main()
