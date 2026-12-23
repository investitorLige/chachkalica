import unittest
from pathlib import Path
from unittest.mock import patch

import torch

try:
    from friendy_chachkalica import data
    from friendy_chachkalica.config import DatasetConfig, _parse_augmentation
except ImportError:
    import data
    from config import DatasetConfig, _parse_augmentation


H, W = 120, 200


def _sample(box, label=3):
    """A black image with a white rectangle exactly where ``box`` says.

    Lets a test check that the transformed box still sits on the transformed
    pixels, rather than only that the arithmetic matches a hand-written copy.
    """
    x1, y1, x2, y2 = box
    image = torch.zeros(3, H, W)
    image[:, y1:y2, x1:x2] = 1.0
    target = {
        "boxes": torch.tensor([box], dtype=torch.float32),
        "labels": torch.tensor([label], dtype=torch.int64),
        "iscrowd": torch.zeros(1, dtype=torch.int64),
        "area": torch.tensor([float((x2 - x1) * (y2 - y1))]),
    }
    return image, target


def _empty_sample():
    return torch.rand(3, H, W), {
        "boxes": torch.zeros(0, 4),
        "labels": torch.zeros(0, dtype=torch.int64),
        "iscrowd": torch.zeros(0, dtype=torch.int64),
        "area": torch.zeros(0),
    }


def _pixel_box(image):
    ys, xs = torch.nonzero(image[0] > 0.5, as_tuple=True)
    return [xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1]


def _scale_crop(image, target):
    return data._random_scale_crop(
        image, target,
        data.TrainAugmentations.SCALE_RANGE,
        data.TrainAugmentations.MIN_BOX_VISIBILITY,
        data.TrainAugmentations.MIN_BOX_SIDE_PX,
    )


class HorizontalFlipTests(unittest.TestCase):
    def test_box_follows_the_flipped_pixels(self):
        image, target = _sample([20, 30, 70, 90])
        image, target = data._horizontal_flip(image, target)
        self.assertEqual(target["boxes"].tolist(), [[130.0, 30.0, 180.0, 90.0]])
        self.assertEqual(_pixel_box(image), [130, 30, 180, 90])
        self.assertEqual(target["labels"].tolist(), [3])
        self.assertEqual(target["area"].tolist(), [3000.0])

    def test_empty_target(self):
        image, target = _empty_sample()
        flipped, target = data._horizontal_flip(image, target)
        self.assertTrue(torch.equal(flipped, torch.flip(image, dims=[2])))
        self.assertEqual(target["boxes"].shape, (0, 4))


class RandomScaleCropTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_box_follows_the_cropped_pixels_and_stays_in_bounds(self):
        # A box in the middle survives any 60-100% window, so every trial must
        # keep it, on the object, inside the image, with per-box fields aligned.
        for _ in range(300):
            image, target = _sample([60, 30, 140, 90])
            out_image, out = _scale_crop(image, target)
            self.assertEqual(out_image.shape, (3, H, W))
            self.assertEqual(len(out["boxes"]), 1)
            box = out["boxes"][0].tolist()
            for got, want in zip(box, _pixel_box(out_image)):
                self.assertLessEqual(abs(got - want), 1.0)
            self.assertTrue(0 <= box[0] < box[2] <= W and 0 <= box[1] < box[3] <= H, box)
            self.assertEqual(out["labels"].tolist(), [3])
            self.assertEqual(len(out["iscrowd"]), 1)
            self.assertAlmostEqual(
                out["area"][0].item(), (box[2] - box[0]) * (box[3] - box[1]), places=2)

    def test_box_cut_off_by_the_crop_is_dropped_with_its_fields(self):
        # A sliver in the top-left corner plus a central box: whenever the crop
        # window starts right of/below the sliver, the sliver must go and the
        # central box must keep its own label.
        dropped = 0
        for _ in range(300):
            image, target = _sample([60, 30, 140, 90], label=1)
            target["boxes"] = torch.tensor([[0, 0, 4, 4], [60, 30, 140, 90]], dtype=torch.float32)
            target["labels"] = torch.tensor([7, 1])
            target["iscrowd"] = torch.zeros(2, dtype=torch.int64)
            target["area"] = torch.tensor([16.0, 4800.0])
            _, out = _scale_crop(image, target)
            n = len(out["boxes"])
            self.assertEqual(len(out["labels"]), n)
            self.assertEqual(len(out["iscrowd"]), n)
            self.assertEqual(len(out["area"]), n)
            self.assertIn(1, out["labels"].tolist())
            if n == 1:
                dropped += 1
                self.assertEqual(out["labels"].tolist(), [1])
        self.assertGreater(dropped, 0)

    def test_empty_target(self):
        image, target = _empty_sample()
        out_image, out = _scale_crop(image, target)
        self.assertEqual(out_image.shape, (3, H, W))
        self.assertEqual(out["boxes"].shape, (0, 4))


class TrainAugmentationsTests(unittest.TestCase):
    def _flip_rate(self, fractions, trials=4000):
        torch.manual_seed(0)
        aug = data.TrainAugmentations(fractions)
        flipped = 0
        for _ in range(trials):
            image, target = _sample([0, 0, 10, 10])
            _, out = aug(image, target)
            flipped += out["boxes"][0, 0].item() != 0
        return flipped / trials

    def test_fraction_is_the_per_sample_probability(self):
        self.assertAlmostEqual(self._flip_rate({"hflip": 0.3}), 0.3, delta=0.03)
        self.assertEqual(self._flip_rate({"hflip": 1.0}), 1.0)

    def test_same_seed_gives_same_augmentations(self):
        aug = data.TrainAugmentations({"hflip": 0.5, "scale_crop": 0.5})

        def run():
            torch.manual_seed(42)
            return [aug(*_sample([60, 30, 140, 90]))[1]["boxes"].tolist() for _ in range(20)]

        self.assertEqual(run(), run())

    def test_unconfigured_or_zero_builds_no_transform(self):
        def config(augmentation):
            return DatasetConfig(name="d", images=Path("."), labels=None, classes={0: "a"},
                                 role="train", augmentation=augmentation)

        self.assertIsNone(data.build_train_augmentations(config({})))
        self.assertIsNone(data.build_train_augmentations(config({"hflip": 0.0})))
        built = data.build_train_augmentations(config({"scale_crop": 0.4}))
        self.assertEqual((built.hflip, built.scale_crop), (0.0, 0.4))


class ParseAugmentationTests(unittest.TestCase):
    def test_valid_block(self):
        self.assertEqual(
            _parse_augmentation({"hflip": 0.5, "scale_crop": "0.3"}, "train[0]", "train"),
            {"hflip": 0.5, "scale_crop": 0.3},
        )
        self.assertEqual(_parse_augmentation(None, "train[0]", "train"), {})
        self.assertEqual(_parse_augmentation({"hflip": 0}, "train[0]", "train"), {})

    def test_rejections(self):
        for value, role in [
            ({"hflip": 0.5}, "val"),
            ({"rotate": 0.5}, "train"),
            ({"hflip": 1.5}, "train"),
            ({"hflip": "lots"}, "train"),
            (["hflip"], "train"),
        ]:
            with self.subTest(value=value, role=role):
                with self.assertRaises(ValueError):
                    _parse_augmentation(value, "train[0]", role)


if __name__ == "__main__":
    unittest.main()


class CctvCameraAugmentationTests(unittest.TestCase):
    """hevc / fisheye / perspective: our own NVR cameras' conditions."""

    def setUp(self):
        torch.manual_seed(0)

    def _assert_box_on_pixels(self, image, target, tol=3.0):
        self.assertEqual(target["boxes"].shape, (1, 4))
        pixel = torch.tensor(_pixel_box(image), dtype=torch.float32)
        diff = (target["boxes"][0] - pixel).abs().max().item()
        self.assertLessEqual(diff, tol, f"box {target['boxes'][0].tolist()} vs pixels {pixel.tolist()}")
        self.assertEqual(target["labels"].tolist(), [3])
        x1, y1, x2, y2 = target["boxes"][0].tolist()
        self.assertAlmostEqual(target["area"][0].item(), (x2 - x1) * (y2 - y1), places=3)

    def test_fisheye_box_follows_the_distorted_pixels(self):
        for box in ([20, 30, 70, 90], [150, 10, 190, 50], [90, 50, 110, 70]):
            for _ in range(5):
                image, target = _sample(box)
                image, target = data._cctv_fisheye(image, target)
                self.assertEqual(image.shape, (3, H, W))
                self._assert_box_on_pixels(image, target)

    def test_fisheye_magnifies_the_centre(self):
        image, target = _sample([90, 50, 110, 70])
        _, target = data._cctv_fisheye(image, target, strength_range=(0.4, 0.4))
        x1, y1, x2, y2 = target["boxes"][0].tolist()
        self.assertGreater(x2 - x1, 20 * 1.3)

    def test_perspective_box_follows_the_warped_pixels(self):
        for box in ([20, 30, 70, 90], [150, 10, 190, 50], [90, 80, 120, 115]):
            for _ in range(5):
                image, target = _sample(box)
                image, target = data._cctv_perspective(image, target, fill=(0.0, 0.0, 0.0))
                self.assertEqual(image.shape, (3, H, W))
                self._assert_box_on_pixels(image, target)

    def test_refit_drops_boxes_mostly_out_of_frame(self):
        _, target = _sample([20, 30, 70, 90])
        target["boxes"] = torch.tensor([[20.0, 30.0, 70.0, 90.0], [190.0, 10.0, 240.0, 50.0]])
        target["labels"] = torch.tensor([3, 4])
        target["iscrowd"] = torch.zeros(2, dtype=torch.int64)
        target["area"] = torch.zeros(2)
        points = data._box_outline_points(target["boxes"])
        target = data._refit_warped_boxes(target, points, W, H)
        self.assertEqual(target["boxes"].tolist(), [[20.0, 30.0, 70.0, 90.0]])  # 2nd: 20% inside
        self.assertEqual(target["labels"].tolist(), [3])

    def test_warps_handle_empty_targets(self):
        for fn in (data._cctv_fisheye, data._cctv_perspective):
            image, target = _empty_sample()
            out, target = fn(image, target)
            self.assertEqual(out.shape, (3, H, W))
            self.assertEqual(target["boxes"].shape, (0, 4))

    def test_hevc_keeps_size_and_content(self):
        image = torch.rand(3, 121, 201) * 0.2 + 0.4  # odd sides -> padding path
        image[:, 30:90, 50:150] = 0.9
        for downscale_p in (0.0, 1.0):
            out = data._cctv_hevc(image, qp_range=(30, 30), downscale_p=downscale_p,
                                  long_side_range=(100, 100))
            self.assertEqual(out.shape, image.shape)
            self.assertTrue(0.0 <= out.min().item() and out.max().item() <= 1.0)
            self.assertLess((out - image).abs().mean().item(), 0.1)
            self.assertGreater(out[:, 40:80, 70:130].mean().item(), 0.75)

    def test_hevc_handles_tiny_and_thin_images(self):
        for h, w in ((8, 300), (300, 8), (5, 5), (1, 1)):
            image = torch.rand(3, h, w)
            out = data._cctv_hevc(image, qp_range=(43, 43), downscale_p=0.0)
            self.assertEqual(out.shape, image.shape)

    def test_h264_uses_native_encoder_and_preserves_targets(self):
        try:
            import av
        except ImportError:
            self.skipTest("PyAV unavailable")
        if "libx264" not in av.codecs_available:
            self.skipTest("libx264 unavailable")
        image, target = _sample([20, 30, 70, 90])
        image = torch.nn.functional.pad(image, (0, 1, 0, 1))
        with patch.object(data, "_cctv_compression", side_effect=AssertionError("unexpected JPEG fallback")):
            output, result = data.TrainAugmentations({"h264": 1.0})(image, target)
            tiny = data._cctv_h264(torch.rand(3, 1, 5), downscale_p=0.0)
        self.assertEqual(output.shape, image.shape)
        self.assertEqual(output.dtype, image.dtype)
        self.assertTrue(torch.isfinite(output).all())
        self.assertFalse(torch.equal(output, image))
        self.assertEqual(tiny.shape, (3, 1, 5))
        self.assertIs(result, target)
        self.assertEqual(result["boxes"].tolist(), [[20.0, 30.0, 70.0, 90.0]])

    def test_explicit_h264_without_encoder_fails_clearly(self):
        with patch.dict("sys.modules", {"av": None}):
            with self.assertRaisesRegex(RuntimeError, "libx264"):
                data._cctv_h264(torch.rand(3, H, W))

    def test_codec_probabilities_are_disjoint_when_h264_is_enabled(self):
        for draw, expected in [(0.10, "h264"), (0.40, "hevc"), (0.60, "jpeg"), (0.80, None)]:
            with self.subTest(draw=draw):
                image, target = _sample([20, 30, 70, 90])
                aug = data.TrainAugmentations({"h264": 0.15, "hevc": 0.35, "compression": 0.20})
                calls = []
                with (
                    patch.object(torch, "rand", return_value=torch.tensor([draw])) as rng,
                    patch.object(data, "_cctv_h264", side_effect=lambda x: calls.append("h264") or x),
                    patch.object(data, "_cctv_hevc", side_effect=lambda x: calls.append("hevc") or x),
                    patch.object(data, "_cctv_compression", side_effect=lambda x: calls.append("jpeg") or x),
                ):
                    self.assertIs(aug(image, target)[1], target)
                self.assertEqual(calls, [expected] if expected else [])
                rng.assert_called_once_with(1)

    def test_legacy_jpeg_and_hevc_keep_their_independent_draws(self):
        image, target = _sample([20, 30, 70, 90])
        aug = data.TrainAugmentations({"compression": 1.0, "hevc": 1.0})
        calls = []
        with (
            patch.object(torch, "rand", return_value=torch.tensor([0.25])) as rng,
            patch.object(data, "_cctv_compression", side_effect=lambda x: calls.append("jpeg") or x),
            patch.object(data, "_cctv_hevc", side_effect=lambda x: calls.append("hevc") or x),
        ):
            aug(image, target)
        self.assertEqual(calls, ["jpeg", "hevc"])
        self.assertEqual(rng.call_count, 2)

    def test_h264_is_a_strong_augmentation_and_obeys_the_total_budget(self):
        parsed = _parse_augmentation({"h264": 0.15, "hevc": 0.35}, "d", "train")
        self.assertEqual(parsed, {"h264": 0.15, "hevc": 0.35})
        with self.assertRaisesRegex(ValueError, "sum to at most 1"):
            _parse_augmentation({"h264": 0.7, "hevc": 0.25, "compression": 0.1}, "d", "train")
        image, target = _sample([20, 30, 70, 90])
        aug = data.TrainAugmentations({"h264": 1.0})
        aug.strong_enabled = False
        with patch.object(data, "_cctv_h264") as h264:
            self.assertIs(aug(image, target)[0], image)
        h264.assert_not_called()

    def test_config_accepts_the_new_keys(self):
        parsed = _parse_augmentation({"hevc": 0.5, "fisheye": 0.4, "perspective": 0.3}, "d", "train")
        self.assertEqual(parsed, {"hevc": 0.5, "fisheye": 0.4, "perspective": 0.3})
        aug = data.TrainAugmentations(parsed)
        image, target = _sample([20, 30, 70, 90])
        image, target = aug(image, target)
        self.assertEqual(image.shape, (3, H, W))
