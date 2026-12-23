"""dsrunner.regions against chachak itself: the DeepStream person pipelines must
crop the same pixels and keep the same boxes as the trainer path.

Needs numpy, torch and chachak's ``boxes.py`` (flat, as in the trainer image at
/app/chachak, or the repo's chachak/). Run where torch is installed::

    python -m unittest discover -s deepstream/tests          # from the repo root
    CHACHAK_DIR=/app/chachak python -m unittest test_regions  # in the trainer

Without torch the parity tests skip; the geometry-only ones still run.
"""

from __future__ import annotations

import os
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # deepstream/ -> dsrunner
from dsrunner import regions  # noqa: E402

try:
    import torch

    sys.path.insert(0, os.environ.get("CHACHAK_DIR") or str(HERE.parent.parent / "chachak"))
    import boxes as chachak_boxes  # chachak/boxes.py, imported flat as chachak does
except ImportError:  # no torch here
    torch = chachak_boxes = None


def _random_people(rng: random.Random, n: int, fw: int, fh: int) -> list:
    out = []
    for _ in range(n):
        w = rng.uniform(2, fw * 0.6)
        h = rng.uniform(2, fh * 0.9)
        x = rng.uniform(-20, fw - w / 2)
        y = rng.uniform(-20, fh - h / 2)
        out.append([x, y, x + w, y + h])
    return out


@unittest.skipIf(torch is None, "needs torch and chachak/boxes.py")
class ChachakParityTests(unittest.TestCase):
    def _chachak_regions(self, boxes, fw, fh, expand_ratio, min_box_size, min_area):
        """chachak's Pipeline.crop_regions, minus the pixels."""
        t = torch.tensor(boxes, dtype=torch.float64).reshape(-1, 4)
        if min_area > 0:
            t = chachak_boxes.drop_small_boxes(t, min_area)
        image = torch.zeros((3, fh, fw))
        out = []
        for box in t.tolist():
            region = chachak_boxes.expand_box(box, expand_ratio, fw, fh)
            if min_box_size > 0:
                region = chachak_boxes.grow_box_to_min_size(region, min_box_size, fw, fh)
            _crop, (x, y), (w, h) = chachak_boxes.crop_image(image, region)
            if w < 1 or h < 1:
                continue
            out.append((x, y, w, h))
        return out

    def test_person_regions_match_chachak_crops(self):
        rng = random.Random(7)
        for case in range(400):
            fw, fh = rng.choice([(1920, 1080), (1280, 720), (640, 480), (200, 150)])
            people = _random_people(rng, rng.randint(0, 6), fw, fh)
            knobs = dict(expand_ratio=rng.choice([0.0, 0.1, 0.2, 0.4]),
                         min_box_size=rng.choice([0.0, 64.0, 224.0, 400.0]),
                         min_person_box_area=rng.choice([0.0, 500.0, 5000.0]))
            want = self._chachak_regions(people, fw, fh, knobs["expand_ratio"],
                                         knobs["min_box_size"], knobs["min_person_box_area"])
            got = regions.person_regions(people, fw, fh, **knobs)
            self.assertEqual(got, want, f"case {case}: {fw}x{fh} {knobs} {people}")

    def test_merge_keeps_what_chachak_merge_keeps(self):
        rng = random.Random(11)
        for case in range(300):
            fw, fh = 1920, 1080
            rows = []
            for _ in range(rng.randint(0, 12)):
                cx, cy = rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)
                w, h = rng.uniform(0.01, 0.2), rng.uniform(0.01, 0.2)
                cid = rng.choice([0, 0, 1])
                rows.append([str(cid), round(rng.uniform(0.05, 1.0), 4), cx, cy, w, h, cid])
            iou = rng.choice([0.3, 0.5, 0.7])
            got = regions.merge(rows, fw, fh, iou)
            preds = torch.tensor([r[2:6] + [r[1], r[6]] for r in rows],
                                 dtype=torch.float64).reshape(-1, 6)
            want = chachak_boxes.merge_predictions([preds], fw, fh, iou)
            self.assertEqual(sorted((round(r[1], 4), r[6]) for r in got),
                             sorted((round(float(p[4]), 4), int(p[5])) for p in want),
                             f"case {case}")


class GeometryTests(unittest.TestCase):
    def test_gate_is_the_whole_frame_or_nothing(self):
        self.assertEqual(regions.gate_region([[10, 10, 50, 90]], 640, 480), [(0, 0, 640, 480)])
        self.assertEqual(regions.gate_region([], 640, 480), [])
        # A person under the area floor does not open the gate.
        self.assertEqual(regions.gate_region([[10, 10, 20, 20]], 640, 480,
                                             min_person_box_area=500), [])

    def test_a_small_person_grows_with_real_pixels_at_the_edge(self):
        # 20 px wide at the right edge, floor 224: shifted back inside, not clipped.
        (left, top, w, h), = regions.person_regions([[620, 100, 640, 400]], 640, 480,
                                                    min_box_size=224)
        self.assertEqual((left + w, w), (640, 224))
        self.assertGreaterEqual(h, 300)

    def test_regions_for_rejects_other_pipelines(self):
        with self.assertRaises(ValueError):
            regions.regions_for("batch_detect", [], 10, 10, {})


if __name__ == "__main__":
    unittest.main()
