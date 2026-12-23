"""Frame- and box-level image quality: each measure on a picture whose answer is known."""

import cv2
import numpy as np
from django.test import SimpleTestCase

from fleet.services import image_quality as iq


def _noise(size=256, sigma=10.0, level=128, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(level, sigma, (size, size)), 0, 255).astype(np.uint8)


class FrameQualityTests(SimpleTestCase):
    def test_a_uniform_frame_has_no_noise_edges_or_entropy(self):
        gray = np.full((128, 128), 100, dtype=np.uint8)

        found = iq.frame_quality(gray, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

        self.assertEqual(found["noise"], 0.0)
        self.assertEqual(found["edge density"], 0.0)
        self.assertEqual(found["entropy"], 0.0)
        self.assertEqual(found["colourfulness"], 0.0)

    def test_a_very_dark_frame_is_mostly_crushed(self):
        gray = np.full((64, 64), 5, dtype=np.uint8)
        gray[:8] = 200

        found = iq.frame_quality(gray)

        self.assertAlmostEqual(found["dark share"], 56 / 64, places=4)
        self.assertEqual(found["clipped share"], 0.0)

    def test_the_noise_estimate_recovers_the_sigma_it_was_given(self):
        self.assertAlmostEqual(iq.noise_sigma(_noise(sigma=10.0)), 10.0, delta=1.0)
        self.assertLess(iq.noise_sigma(_noise(sigma=2.0)), iq.noise_sigma(_noise(sigma=8.0)))

    def test_a_jpeg_at_low_quality_is_blockier_than_its_source(self):
        # Smooth gradient plus mild noise: JPEG at q=5 leaves an 8x8 grid on it.
        ramp = np.tile(np.linspace(0, 255, 256), (256, 1))
        source = np.clip(ramp + np.random.default_rng(1).normal(0, 3, ramp.shape), 0, 255).astype(np.uint8)
        _ok, encoded = cv2.imencode(".jpg", source, [cv2.IMWRITE_JPEG_QUALITY, 5])
        compressed = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)

        self.assertGreater(iq.blockiness(compressed), iq.blockiness(source) + 0.2)

    def test_grey_pixels_have_no_colour_and_red_ones_do(self):
        grey = np.full((32, 32, 3), 90, dtype=np.uint8)
        red = grey.copy()
        red[:, :16] = (0, 0, 255)

        self.assertEqual(iq.colourfulness(grey), 0.0)
        self.assertGreater(iq.colourfulness(red), iq.MONOCHROME_COLOURFULNESS)


class BoxQualityTests(SimpleTestCase):
    def _frame(self, level=60, size=200):
        return np.full((size, size), level, dtype=np.uint8)

    def test_a_dark_object_on_a_dark_jacket_has_almost_no_contrast(self):
        gray = self._frame(40)
        gray[80:120, 80:120] = 44

        found = iq.box_quality(gray, None, (80, 80, 120, 120))

        self.assertTrue(found["reliable"])
        self.assertAlmostEqual(found["luminance difference"], 4.0, places=3)
        self.assertLess(found["local contrast"], 5.0)

    def test_a_bright_object_on_a_dark_background_stands_out(self):
        gray = self._frame(30)
        gray[80:120, 80:120] = 220

        found = iq.box_quality(gray, None, (80, 80, 120, 120))

        self.assertAlmostEqual(found["luminance difference"], 190.0, places=3)
        self.assertGreater(found["local contrast"], 50.0)

    def test_a_tiny_crop_is_unreliable_rather_than_scored(self):
        gray = _noise(64)

        self.assertEqual(iq.box_quality(gray, None, (10, 10, 14, 14)), {"reliable": False})

    def test_a_box_on_the_frame_border_gets_a_one_sided_ring(self):
        gray = _noise(100)

        found = iq.box_quality(gray, None, (0, 0, 30, 30))

        self.assertTrue(found["reliable"])
        self.assertGreater(found["context sharpness"], 0.0)

    def test_a_blurred_box_is_softer_than_its_sharp_surroundings(self):
        gray = _noise(200, sigma=30)
        gray[80:120, 80:120] = cv2.GaussianBlur(gray[80:120, 80:120], (9, 9), 3)

        found = iq.box_quality(gray, None, (80, 80, 120, 120))

        self.assertLess(found["relative sharpness"], 0.5)

    def test_colour_difference_needs_colour(self):
        bgr = np.full((200, 200, 3), 120, dtype=np.uint8)
        bgr[80:120, 80:120] = (120, 120, 200)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        found = iq.box_quality(gray, cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB), (80, 80, 120, 120))

        self.assertGreater(found["colour difference"], 20.0)
        self.assertNotIn("colour difference", iq.box_quality(gray, None, (80, 80, 120, 120)))

    def test_texture_running_the_same_way_reads_as_similar(self):
        stripes = np.tile((np.arange(200) % 8 < 4).astype(np.uint8) * 200, (200, 1))
        crossed = stripes.copy()
        crossed[80:120, 80:120] = stripes[80:120, 80:120].T

        same = iq.box_quality(stripes, None, (80, 80, 120, 120))["texture similarity"]
        different = iq.box_quality(crossed, None, (80, 80, 120, 120))["texture similarity"]

        self.assertGreater(same, 0.9)
        self.assertLess(different, same - 0.3)
