"""Tests for the pipeline classes and the base Pipeline.run() loop.

Uses stub model/detector adapters (a duck-typed ``.predict``) so nothing needs a
trained checkpoint or a GPU. Run from the chachak directory:

    python -m unittest tests.test_pipelines
"""

import sys
import tempfile
import unittest
from pathlib import Path

_CHACHAK_DIR = Path(__file__).resolve().parent.parent
if str(_CHACHAK_DIR) not in sys.path:
    sys.path.insert(0, str(_CHACHAK_DIR))

import torch  # noqa: E402

import boxes  # noqa: E402
from config import DetectorConfig, PipelineConfig, TilingConfig  # noqa: E402
from infer import infer_in_chunks  # noqa: E402
from pipeline import (  # noqa: E402
    BatchDetectPipeline,
    BatchPeoplePipeline,
    ChainedPipeline,
    PeopleDetectFirstPipeline,
)

DEVICE = torch.device("cpu")


class StubModel:
    """Emits one centered box per input image (tile or crop)."""

    def __init__(self, box=(0.5, 0.5, 0.4, 0.4, 0.9, 0.0)):
        self.box = box

    def predict(self, images, score_threshold=None):
        return [torch.tensor([list(self.box)]) for _ in images]


class EmptyModel:
    def predict(self, images, score_threshold=None):
        return [torch.zeros((0, 6)) for _ in images]


class ShortBatchModel:
    def predict(self, images, score_threshold=None):
        return [torch.zeros((0, 6)) for _ in images[:-1]]


class TileAwareStubModel:
    """Emits one centered box per tile, class_id cycling 0, 1, 2... in call order.

    Lets a test assert that a tile's class survives remap + merge intact,
    instead of every tile emitting the same hardcoded class.
    """

    def __init__(self, box_wh=(0.5, 0.5, 0.3, 0.3, 0.9)):
        self.box_wh = box_wh
        self._next_class = 0

    def predict(self, images, score_threshold=None):
        preds = []
        for _ in images:
            preds.append(torch.tensor([[*self.box_wh, float(self._next_class)]]))
            self._next_class += 1
        return preds


class StubDetector:
    """One centered person box per frame (normalized to each input)."""

    def predict(self, images):
        return [torch.tensor([[0.5, 0.5, 0.6, 0.6, 0.99, 1.0]]) for _ in images]


def make_config(pipeline, **overrides):
    kwargs = dict(
        name="t",
        pipeline=pipeline,
        model_checkpoint=Path("/dev/null"),
        images=Path("/dev/null"),
        labels=Path("/dev/null"),
        classes={0: "a", 1: "b"},
        output_dir=Path("/tmp/chachak_test_out"),
        device="cpu",
        infer_batch_size=2,
        score_threshold=0.05,
        tiling=TilingConfig(tile_width_pct=40, tile_height_pct=40, overlap=0.2, nms_iou=0.5),
        detector=DetectorConfig(score_threshold=0.0, expand_ratio=0.1, nms_iou=0.5),
    )
    kwargs.update(overrides)
    return PipelineConfig(**kwargs)


def sample_frames():
    images = [torch.rand(3, 120, 160), torch.rand(3, 96, 144)]
    targets = [
        {
            "image_path": "a.jpg",
            "label_path": "a.txt",
            "orig_size": torch.tensor([120, 160]),
            "boxes": torch.tensor([[10.0, 10.0, 90.0, 90.0]]),
            "labels": torch.tensor([0]),
        },
        {
            "image_path": "b.jpg",
            "label_path": "b.txt",
            "orig_size": torch.tensor([96, 144]),
            "boxes": torch.tensor([[5.0, 5.0, 60.0, 60.0]]),
            "labels": torch.tensor([1]),
        },
    ]
    return images, targets


def assert_valid_preds(testcase, outputs, n_frames):
    testcase.assertEqual(len(outputs), n_frames)
    for preds in outputs:
        testcase.assertEqual(preds.ndim, 2)
        testcase.assertEqual(preds.shape[1], 6)
        if preds.numel():
            boxes = preds[:, :4]
            testcase.assertGreaterEqual(float(boxes.min()), -1e-4)
            testcase.assertLessEqual(float(boxes.max()), 1.0 + 1e-4)


class InferInChunksTest(unittest.TestCase):
    def test_rejects_adapter_output_count_mismatch(self):
        with self.assertRaisesRegex(RuntimeError, "prediction count mismatch"):
            infer_in_chunks(
                ShortBatchModel(),
                [torch.rand(3, 10, 10), torch.rand(3, 10, 10)],
                chunk_size=2,
            )


class CropRegionsMinPersonBoxAreaTest(unittest.TestCase):
    """The one detector floor that drops, and the order it is measured in."""

    @staticmethod
    def _detector(boxes_wh):
        """A detector returning one centred person box per (w, h) on a 300x300 frame."""
        class FixedDetector:
            def predict(self, images):
                return [
                    torch.tensor([
                        [0.5, 0.5, w / 300, h / 300, 0.99, 1.0] for w, h in boxes_wh
                    ])
                    for _ in images
                ]
        return FixedDetector()

    def _regions(self, boxes_wh, *, area, expand_ratio=0.0, min_box_size=0.0):
        config = make_config(
            "people_detect_first",
            detector=DetectorConfig(
                score_threshold=0.0, expand_ratio=expand_ratio, nms_iou=0.5,
                min_box_size=min_box_size, min_person_box_area=area,
            ),
        )
        pipeline = PeopleDetectFirstPipeline(
            model_adapter=None, device=DEVICE, config=config,
            detector=self._detector(boxes_wh),
        )
        return pipeline.crop_regions([torch.zeros(3, 300, 300)])

    def test_zero_area_keeps_every_person(self):
        regions = self._regions([(10, 10), (100, 100)], area=0.0)
        self.assertEqual(len(regions[0]), 2)

    def test_person_below_the_floor_is_dropped(self):
        # 40x80 = 3200 px², under a 4096 floor.
        self.assertEqual(len(self._regions([(40, 80)], area=4096.0)[0]), 0)

    def test_person_at_or_above_the_floor_is_kept(self):
        self.assertEqual(len(self._regions([(64, 64)], area=4096.0)[0]), 1)

    def test_only_the_small_people_are_dropped(self):
        regions = self._regions([(100, 100), (10, 10), (200, 200)], area=4096.0)
        self.assertEqual(len(regions[0]), 2)
        self.assertEqual([size for _, _, size in regions[0]], [(100, 100), (200, 200)])

    def test_expand_ratio_cannot_rescue_a_box_under_the_floor(self):
        # 60x60 = 3600 px² is under the floor. A 0.5 expand ratio would make the
        # *crop* 90x90 = 8100 px² and clear it — but the floor is measured on the
        # detector's own box, before expansion, so this person is still dropped.
        self.assertEqual(
            len(self._regions([(60, 60)], area=4096.0, expand_ratio=0.5)[0]), 0
        )

    def test_min_box_size_cannot_rescue_a_box_under_the_floor(self):
        # min_box_size would grow this 10x10 crop out to 224x224; the area floor
        # is applied first, so there is nothing left to grow.
        self.assertEqual(
            len(self._regions([(10, 10)], area=4096.0, min_box_size=224.0)[0]), 0
        )

    def test_survivor_is_still_grown_by_min_box_size(self):
        # The two floors compose: this 100x100 person clears the area floor, and
        # min_box_size then brings its crop up to a workable resolution.
        regions = self._regions([(100, 100)], area=4096.0, min_box_size=224.0)
        self.assertEqual(len(regions[0]), 1)
        _, _, (w, h) = regions[0][0]
        self.assertGreaterEqual(w, 224)
        self.assertGreaterEqual(h, 224)

    def test_frame_with_every_person_dropped_yields_no_regions(self):
        regions = self._regions([(10, 10), (12, 12)], area=4096.0)
        self.assertEqual(regions[0], [])


class CropRegionsMinBoxSizeTest(unittest.TestCase):
    """A too-small person crop must still reach the model, never be dropped."""

    def test_tiny_detection_is_grown_not_dropped(self):
        class TinyPersonDetector:
            def predict(self, images):
                # A 10x10 person box in the middle of a 300x300 frame.
                return [torch.tensor([[0.5, 0.5, 10 / 300, 10 / 300, 0.99, 1.0]]) for _ in images]

        config = make_config(
            "people_detect_first",
            detector=DetectorConfig(score_threshold=0.0, expand_ratio=0.0, nms_iou=0.5, min_box_size=224.0),
        )
        pipeline = PeopleDetectFirstPipeline(
            model_adapter=None, device=DEVICE, config=config, detector=TinyPersonDetector()
        )
        image = torch.zeros(3, 300, 300)
        regions = pipeline.crop_regions([image])

        self.assertEqual(len(regions[0]), 1, "tiny person must still yield a crop region")
        crop, _, (w, h) = regions[0][0]
        self.assertGreaterEqual(w, 224)
        self.assertGreaterEqual(h, 224)
        self.assertEqual(tuple(crop.shape), (3, h, w))

    def test_frame_smaller_than_floor_is_upscaled_not_padded(self):
        class TinyPersonDetector:
            def predict(self, images):
                return [torch.tensor([[0.5, 0.5, 10 / 100, 10 / 100, 0.99, 1.0]]) for _ in images]

        config = make_config(
            "people_detect_first",
            detector=DetectorConfig(score_threshold=0.0, expand_ratio=0.0, nms_iou=0.5, min_box_size=224.0),
        )
        pipeline = PeopleDetectFirstPipeline(
            model_adapter=None, device=DEVICE, config=config, detector=TinyPersonDetector()
        )
        image = torch.ones(3, 100, 100)
        regions = pipeline.crop_regions([image])

        self.assertEqual(len(regions[0]), 1)
        crop, offset, (w, h) = regions[0][0]
        # The whole 100x100 frame is the region, upscaled to clear the floor
        # with real (interpolated) pixels rather than padded with blanks.
        self.assertEqual(tuple(crop.shape), (3, 224, 224))
        self.assertEqual(float(crop.min()), 1.0)
        # ...but the reported geometry stays in frame pixels, or remapping this
        # crop's boxes back onto the frame would inflate them 2.24x.
        self.assertEqual((offset, w, h), ((0, 0), 100, 100))

    def test_upscaled_crop_geometry_round_trips_back_to_the_frame(self):
        class TinyPersonDetector:
            def predict(self, images):
                return [torch.tensor([[0.5, 0.5, 10 / 100, 10 / 100, 0.99, 1.0]]) for _ in images]

        config = make_config(
            "people_detect_first",
            detector=DetectorConfig(score_threshold=0.0, expand_ratio=0.0, nms_iou=0.5, min_box_size=224.0),
        )
        pipeline = PeopleDetectFirstPipeline(
            model_adapter=None, device=DEVICE, config=config, detector=TinyPersonDetector()
        )
        regions = pipeline.crop_regions([torch.ones(3, 100, 100)])
        _, offset, (w, h) = regions[0][0]

        # A box on the middle of the crop must land on the middle of the frame,
        # at the same normalized size — the upscale must not leak into geometry.
        preds = torch.tensor([[0.5, 0.5, 0.2, 0.2, 0.9, 0.0]])
        remapped = boxes.remap_local_preds_to_frame(preds, offset, w, h, 100, 100)
        self.assertTrue(torch.allclose(remapped[0, :4], preds[0, :4], atol=1e-6))


class ProcessBatchTest(unittest.TestCase):
    def test_batch_detect_tiles_and_produces_boxes(self):
        images, targets = sample_frames()
        pipe = BatchDetectPipeline(StubModel(), DEVICE, make_config("batch_detect"))
        out = pipe.process_batch(images, targets)
        assert_valid_preds(self, out, len(images))
        # 40% tiles over 120x160 / 96x144 yield several tiles -> several boxes.
        self.assertTrue(all(p.shape[0] >= 1 for p in out))

    def test_batch_detect_empty_model_yields_empty(self):
        images, targets = sample_frames()
        pipe = BatchDetectPipeline(EmptyModel(), DEVICE, make_config("batch_detect"))
        out = pipe.process_batch(images, targets)
        assert_valid_preds(self, out, len(images))
        self.assertTrue(all(p.shape[0] == 0 for p in out))

    def test_batch_detect_preserves_labels_per_tile(self):
        # 50%-wide, full-height, no-overlap tiling on a 100x100 frame yields
        # exactly two side-by-side tiles: [0, 50) and [50, 100).
        image = torch.rand(3, 100, 100)
        target = {
            "image_path": "a.jpg",
            "label_path": "a.txt",
            "orig_size": torch.tensor([100, 100]),
            "boxes": torch.tensor([[0.0, 0.0, 100.0, 100.0]]),
            "labels": torch.tensor([0]),
        }
        config = make_config(
            "batch_detect",
            tiling=TilingConfig(tile_width_pct=50, tile_height_pct=100, overlap=0.0, nms_iou=0.5),
        )
        pipe = BatchDetectPipeline(TileAwareStubModel(), DEVICE, config)
        out = pipe.process_batch([image], [target])[0]

        self.assertEqual(out.shape[0], 2)
        # Sort by x-center so the left tile's box is compared first.
        sorted_out = out[out[:, 0].argsort()]
        self.assertEqual(sorted_out[0, 5].item(), 0.0)  # left tile -> class 0
        self.assertEqual(sorted_out[1, 5].item(), 1.0)  # right tile -> class 1

    def test_people_detect_first_crops_and_infers(self):
        images, targets = sample_frames()
        pipe = PeopleDetectFirstPipeline(
            StubModel(), DEVICE, make_config("people_detect_first"), detector=StubDetector()
        )
        out = pipe.process_batch(images, targets)
        assert_valid_preds(self, out, len(images))
        self.assertTrue(all(p.shape[0] == 1 for p in out))  # one person -> one crop box

    def test_people_detect_first_without_detector_raises(self):
        images, targets = sample_frames()
        pipe = PeopleDetectFirstPipeline(StubModel(), DEVICE, make_config("people_detect_first"))
        with self.assertRaises(ValueError):
            pipe.process_batch(images, targets)

    def test_batch_people_tiles_detects_then_crops(self):
        images, targets = sample_frames()
        pipe = BatchPeoplePipeline(
            StubModel(), DEVICE, make_config("batch_people"), detector=StubDetector()
        )
        out = pipe.process_batch(images, targets)
        assert_valid_preds(self, out, len(images))
        # Person boxes from overlapping tiles collapse; each yields a crop box.
        self.assertTrue(all(p.shape[0] >= 1 for p in out))

    def test_chain_merges_child_outputs(self):
        images, targets = sample_frames()
        bd = BatchDetectPipeline(StubModel(), DEVICE, make_config("batch_detect"))
        pdf = PeopleDetectFirstPipeline(
            StubModel(), DEVICE, make_config("people_detect_first"), detector=StubDetector()
        )
        chain = ChainedPipeline(
            StubModel(), DEVICE, make_config("batch_detect"), detector=StubDetector(),
            pipelines=[bd, pdf],
        )
        out = chain.process_batch(images, targets)
        assert_valid_preds(self, out, len(images))
        self.assertIn("chain[", chain.name)


class ScaledStubModel(StubModel):
    """A StubModel that says how it resizes: every input stretched to 64x64."""

    def input_scale(self, height, width):
        return 64 / height, 64 / width


class ViewsTest(unittest.TestCase):
    """What each pipeline reports it showed the model, and at what scale."""

    def test_crops_report_their_region_and_composed_scale(self):
        images, targets = sample_frames()
        pipe = PeopleDetectFirstPipeline(
            ScaledStubModel(), DEVICE, make_config("people_detect_first"),
            detector=StubDetector())

        pipe.process_batch(images, targets)

        self.assertEqual([len(views) for views in pipe.last_views], [1, 1])
        x0, y0, x1, y1, sx, sy = pipe.last_views[0][0]
        # One centred person crop on the 160x120 frame; the model stretched it
        # to 64x64, so each axis scales by 64 over the crop's own extent.
        self.assertAlmostEqual(sx, 64 / (x1 - x0), places=4)
        self.assertAlmostEqual(sy, 64 / (y1 - y0), places=4)

    def test_tiles_cover_the_frame(self):
        images, targets = sample_frames()
        pipe = BatchDetectPipeline(ScaledStubModel(), DEVICE, make_config("batch_detect"))

        pipe.process_batch(images, targets)

        views = pipe.last_views[0]
        self.assertGreater(len(views), 1)
        self.assertEqual(min(view[0] for view in views), 0.0)
        self.assertEqual(max(view[2] for view in views), 160.0)

    def test_an_adapter_that_cannot_say_reports_no_views(self):
        images, targets = sample_frames()
        pipe = BatchDetectPipeline(StubModel(), DEVICE, make_config("batch_detect"))

        pipe.process_batch(images, targets)

        self.assertEqual(pipe.last_views, [None, None])

    def test_a_chain_pools_every_stage(self):
        images, targets = sample_frames()
        bd = BatchDetectPipeline(ScaledStubModel(), DEVICE, make_config("batch_detect"))
        pdf = PeopleDetectFirstPipeline(
            ScaledStubModel(), DEVICE, make_config("people_detect_first"),
            detector=StubDetector())
        chain = ChainedPipeline(ScaledStubModel(), DEVICE, make_config("batch_detect"),
                                detector=StubDetector(), pipelines=[bd, pdf])

        chain.process_batch(images, targets)

        self.assertEqual(len(chain.last_views[0]),
                         len(bd.last_views[0]) + len(pdf.last_views[0]))


class RunLoopTest(unittest.TestCase):
    def test_run_writes_predictions_and_metrics(self):
        images, targets = sample_frames()
        with tempfile.TemporaryDirectory() as tmp:
            config = make_config("batch_detect", output_dir=Path(tmp))
            pipe = BatchDetectPipeline(StubModel(), DEVICE, config)
            # A "loader" is anything iterable of (images, targets) batches.
            loader = [(images, targets)]
            result = pipe.run(
                loader, tmp,
                num_classes=2,
                prediction_classes=config.classes,
                target_classes=config.classes,
                eval_classes=config.classes,
            )
            pred_path = Path(tmp) / "predictions.pt"
            self.assertTrue(pred_path.exists())
            records = torch.load(pred_path)
            self.assertEqual(len(records), len(images))
            self.assertIn("image_path", records[0])
            self.assertIn("predictions", records[0])
            self.assertIn("map50", result["metrics"])
            self.assertIn("eval_seconds", result["metrics"])




class NoPersonDetector:
    def predict(self, images):
        return [torch.zeros((0, 6)) for _ in images]


class FirstFrameOnlyDetector:
    """A person in frame 0 only."""

    def predict(self, images):
        return [
            torch.tensor([[0.5, 0.5, 0.6, 0.6, 0.99, 1.0]]) if i == 0 else torch.zeros((0, 6))
            for i in range(len(images))
        ]


class CountingModel(StubModel):
    def __init__(self):
        super().__init__()
        self.seen = []

    def predict(self, images, score_threshold=None):
        self.seen.extend(tuple(image.shape[-2:]) for image in images)
        return super().predict(images, score_threshold)


class PeopleGateTests(unittest.TestCase):
    def _frames(self, n=2, h=100, w=200):
        images = [torch.rand(3, h, w) for _ in range(n)]
        targets = [{"image_path": f"f{i}.jpg"} for i in range(n)]
        return images, targets

    def test_full_runs_model_on_whole_frame_when_person(self):
        from pipeline import PeopleGateFullPipeline
        images, targets = self._frames()
        model = CountingModel()
        pipe = PeopleGateFullPipeline(model, DEVICE, make_config("people_gate_full"),
                                      detector=StubDetector())
        out = pipe.process_batch(images, targets)
        assert_valid_preds(self, out, len(images))
        # Whole frames, not crops: the model saw exactly the frame shape, once each.
        self.assertEqual(model.seen, [(100, 200), (100, 200)])
        self.assertTrue(all(p.shape[0] == 1 for p in out))
        # Box comes straight through unremapped (frame-normalized already).
        self.assertTrue(torch.allclose(out[0][0, :4], torch.tensor([0.5, 0.5, 0.4, 0.4])))
        self.assertEqual(pipe.last_gate, [True, True])

    def test_no_person_skips_model(self):
        from pipeline import PeopleGateBatchPipeline, PeopleGateFullPipeline
        for cls, name in ((PeopleGateFullPipeline, "people_gate_full"),
                          (PeopleGateBatchPipeline, "people_gate_batch")):
            images, targets = self._frames()
            model = CountingModel()
            pipe = cls(model, DEVICE, make_config(name), detector=NoPersonDetector())
            out = pipe.process_batch(images, targets)
            self.assertEqual(len(out), 2)
            self.assertTrue(all(p.shape == (0, 6) for p in out), name)
            self.assertEqual(model.seen, [], name)
            self.assertEqual(pipe.last_views, [[], []])

    def test_batch_tiles_only_gated_frames(self):
        from pipeline import PeopleGateBatchPipeline
        images, targets = self._frames()
        model = CountingModel()
        pipe = PeopleGateBatchPipeline(model, DEVICE, make_config("people_gate_batch"),
                                       detector=FirstFrameOnlyDetector())
        out = pipe.process_batch(images, targets)
        assert_valid_preds(self, out, len(images))
        self.assertEqual(pipe.last_gate, [True, False])
        self.assertGreaterEqual(out[0].shape[0], 1)
        self.assertEqual(out[1].shape, (0, 6))
        # Tiles, not whole frames, and only from the gated frame.
        self.assertGreater(len(model.seen), 1)
        self.assertTrue(all(hw != (100, 200) for hw in model.seen))
        # Same predictions as batch_detect on that frame.
        ref = BatchDetectPipeline(StubModel(), DEVICE, make_config("batch_detect"))
        expected = ref.process_batch(images[:1], targets[:1])[0]
        self.assertTrue(torch.equal(out[0], expected))

    def test_min_person_box_area_closes_gate(self):
        from pipeline import PeopleGateFullPipeline
        images, targets = self._frames()
        model = CountingModel()
        cfg = make_config("people_gate_full",
                          detector=DetectorConfig(score_threshold=0.0, min_person_box_area=1e9))
        pipe = PeopleGateFullPipeline(model, DEVICE, cfg, detector=StubDetector())
        out = pipe.process_batch(images, targets)
        self.assertTrue(all(p.shape == (0, 6) for p in out))
        self.assertEqual(model.seen, [])

    def test_requires_detector(self):
        from pipeline import PeopleGateFullPipeline
        images, targets = self._frames()
        pipe = PeopleGateFullPipeline(StubModel(), DEVICE, make_config("people_gate_full"))
        with self.assertRaises(ValueError):
            pipe.process_batch(images, targets)


if __name__ == "__main__":
    unittest.main()
