"""What the model was shown: input scales asked of the adapters themselves."""

import unittest

import torch
import torch.nn.functional as F

from friendy_chachkalica.input_geometry import (
    ScaleCache,
    full_frame_view,
    input_scale,
    region_view,
)


class _Letterbox:
    """Longest side to 640, like rfdetr / yolox."""

    calls = 0

    def _resize_image_with_scale(self, image):
        type(self).calls += 1
        height, width = image.shape[-2:]
        scale = 640 / max(height, width)
        h, w = max(1, round(height * scale)), max(1, round(width * scale))
        resized = F.interpolate(image.unsqueeze(0), size=(h, w), mode="bilinear",
                                align_corners=False).squeeze(0)
        return resized, h / height, w / width


class _Stretch:
    def _resize_image_with_scale(self, image):
        height, width = image.shape[-2:]
        return image, 640 / height, 640 / width


class _Own:
    def input_scale(self, height, width):
        return 0.5, 0.25


class _Rcnn:
    class model:  # noqa: N801 - mimics adapter.model.transform
        class transform:  # noqa: N801
            min_size = (800,)
            max_size = 1333


class InputScaleTests(unittest.TestCase):
    def test_letterbox_scales_both_axes_alike(self):
        scale_y, scale_x = input_scale(_Letterbox(), 1080, 1920)

        self.assertAlmostEqual(scale_x, 1 / 3, places=4)
        self.assertAlmostEqual(scale_y, 360 / 1080, places=4)

    def test_stretch_scales_the_axes_differently(self):
        self.assertEqual(input_scale(_Stretch(), 480, 1280), (640 / 480, 640 / 1280))

    def test_an_adapter_may_answer_for_itself(self):
        self.assertEqual(input_scale(_Own(), 100, 100), (0.5, 0.25))

    def test_torchvision_rcnn_caps_the_long_side(self):
        # 800 / 1080 would make the long side 1422 > 1333, so the cap wins.
        scale_y, scale_x = input_scale(_Rcnn(), 1080, 1920)

        self.assertAlmostEqual(scale_x, 1333 / 1920)
        self.assertEqual(scale_x, scale_y)

    def test_an_adapter_that_cannot_say_gets_no_scale(self):
        self.assertIsNone(input_scale(object(), 480, 640))

    def test_the_cache_probes_each_size_once(self):
        _Letterbox.calls = 0
        cache = ScaleCache(_Letterbox())

        for _ in range(5):
            cache(480, 640)

        self.assertEqual(_Letterbox.calls, 1)


class ViewTests(unittest.TestCase):
    def test_a_full_frame_view_covers_the_frame(self):
        view = full_frame_view(ScaleCache(_Letterbox()), 1080, 1920)

        self.assertEqual(view[0][:4], [0.0, 0.0, 1920.0, 1080.0])
        self.assertAlmostEqual(view[0][4], 1 / 3, places=4)

    def test_an_upscaled_crop_composes_both_resizes(self):
        # A 40x80 region upscaled to an 80x160 tensor, then letterboxed to 640:
        # 640 / 160 = 4 model pixels per tensor pixel, 2 tensor pixels per
        # frame pixel -- 8 model pixels per frame pixel.
        view = region_view(ScaleCache(_Letterbox()), (10, 20), (40, 80), (160, 80))

        self.assertEqual(view[:4], [10.0, 20.0, 50.0, 100.0])
        self.assertAlmostEqual(view[4], 8.0, places=4)
        self.assertAlmostEqual(view[5], 8.0, places=4)

    def test_no_scale_means_no_view(self):
        self.assertIsNone(full_frame_view(ScaleCache(object()), 480, 640))
        self.assertIsNone(region_view(ScaleCache(object()), (0, 0), (10, 10), (10, 10)))


if __name__ == "__main__":
    unittest.main()
