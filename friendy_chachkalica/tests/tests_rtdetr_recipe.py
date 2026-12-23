"""The RT-DETR training recipe: strong augmentations, EMA, warmup, backbone lr
multiplier, multi-scale and the rtdetr_gun arch's defaults."""

import unittest

import torch

try:
    from friendy_chachkalica import data
    from friendy_chachkalica.config import _parse_augmentation, _parse_optimizer, _parse_training
    from friendy_chachkalica.ml import train
except ImportError:
    import data
    from config import _parse_augmentation, _parse_optimizer, _parse_training
    from ml import train


H, W = 120, 200
AUG = data.TrainAugmentations


def _sample(box, label=3):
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


def _pixel_box(image):
    ys, xs = torch.nonzero(image[0] > 0.75, as_tuple=True)
    return [xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1]


def _iou_crop(image, target):
    return data._random_iou_crop(
        image, target, AUG.IOU_CROP_SCALE_RANGE, AUG.IOU_CROP_ASPECT_RANGE,
        AUG.IOU_CROP_MIN_IOUS, AUG.IOU_CROP_TRIALS,
    )


class ZoomOutTests(unittest.TestCase):
    def test_box_follows_the_shrunk_pixels_and_size_is_kept(self):
        for seed in range(10):
            torch.manual_seed(seed)
            image, target = _sample([40, 30, 120, 90])
            out, target = data._random_zoom_out(image, target, AUG.ZOOM_OUT_SIDE_RANGE, AUG.ZOOM_OUT_FILL)
            self.assertEqual(tuple(out.shape), (3, H, W))
            box = target["boxes"][0].tolist()
            pixels = _pixel_box(out)
            for got, want in zip(box, pixels):
                self.assertAlmostEqual(got, want, delta=2.0)
            self.assertLessEqual(box[2] - box[0], 80 + 1e-4)

    def test_padding_is_the_fill_colour(self):
        torch.manual_seed(0)
        image, target = _sample([40, 30, 120, 90])
        out, _ = data._random_zoom_out(image, target, (4.0, 4.0), AUG.ZOOM_OUT_FILL)
        corners = [out[:, 0, 0], out[:, 0, -1], out[:, -1, 0], out[:, -1, -1]]
        fill = torch.tensor(AUG.ZOOM_OUT_FILL)
        self.assertTrue(any(torch.allclose(c, fill) for c in corners))


    def test_sub_pixel_boxes_are_dropped_with_their_fields(self):
        torch.manual_seed(0)
        image, target = _sample([40, 30, 120, 90])
        target["boxes"] = torch.tensor([[40.0, 30.0, 120.0, 90.0], [10.0, 10.0, 13.0, 13.0]])
        target["labels"] = torch.tensor([3, 5])
        target["iscrowd"] = torch.zeros(2, dtype=torch.int64)
        target["area"] = torch.tensor([4800.0, 9.0])
        _, target = data._random_zoom_out(image, target, (4.0, 4.0), AUG.ZOOM_OUT_FILL)
        # The 3 px box shrinks to 0.75 px and goes; the big one stays.
        self.assertEqual(target["labels"].tolist(), [3])
        self.assertEqual(len(target["boxes"]), len(target["iscrowd"]))
        self.assertEqual(len(target["boxes"]), len(target["area"]))


class CropCacheDirTests(unittest.TestCase):
    def test_same_name_with_other_labels_gets_its_own_cache(self):
        from pathlib import Path

        from friendy_chachkalica.config import DatasetConfig

        def config(labels):
            return DatasetConfig(name="ds", images=Path("/d/ds/images"), labels=Path(labels),
                                 classes={0: "gun"}, role="train")

        source = train._crop_cache_dir_name(config("/d/ds/labels"))
        self.assertTrue(source.startswith("ds__"))
        self.assertEqual(source, train._crop_cache_dir_name(config("/d/ds/labels")))
        self.assertNotEqual(source, train._crop_cache_dir_name(config("/d/target/ds/ann")))


class IoUCropTests(unittest.TestCase):
    def test_kept_boxes_stay_on_their_pixels_and_in_bounds(self):
        for seed in range(20):
            torch.manual_seed(seed)
            image, target = _sample([60, 40, 140, 100])
            out, target = _iou_crop(image, target)
            self.assertEqual(tuple(out.shape), (3, H, W))
            boxes = target["boxes"]
            self.assertEqual(len(boxes), len(target["labels"]))
            self.assertEqual(len(boxes), len(target["iscrowd"]))
            # The only box is the one whose centre a successful crop must keep.
            self.assertEqual(len(boxes), 1)
            self.assertTrue((boxes[:, 0::2] >= 0).all() and (boxes[:, 0::2] <= W).all())
            self.assertTrue((boxes[:, 1::2] >= 0).all() and (boxes[:, 1::2] <= H).all())
            for got, want in zip(boxes[0].tolist(), _pixel_box(out)):
                self.assertAlmostEqual(got, want, delta=3.0)

    def test_background_image_still_crops(self):
        torch.manual_seed(1)
        image = torch.rand(3, H, W)
        target = {
            "boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64),
            "iscrowd": torch.zeros(0, dtype=torch.int64), "area": torch.zeros(0),
        }
        out, target = _iou_crop(image, target)
        self.assertEqual(tuple(out.shape), (3, H, W))
        self.assertEqual(len(target["boxes"]), 0)


class PhotometricTests(unittest.TestCase):
    def test_stays_in_range_and_keeps_shape(self):
        torch.manual_seed(0)
        image = torch.rand(3, H, W)
        for _ in range(10):
            out = data._photometric_distort(image)
            self.assertEqual(out.shape, image.shape)
            self.assertGreaterEqual(out.min().item(), 0.0)
            self.assertLessEqual(out.max().item(), 1.0)


class StrongToggleTests(unittest.TestCase):
    def test_disabled_strong_augs_leave_the_image_alone(self):
        aug = AUG({"photometric": 1.0, "zoom_out": 1.0, "iou_crop": 1.0})

        class _Dataset:
            transforms = aug

        class _Loader:
            dataset = _Dataset()

        self.assertTrue(data.set_strong_augmentations(_Loader(), False))
        image, target = _sample([40, 30, 120, 90])
        out, out_target = aug(image.clone(), dict(target))
        self.assertTrue(torch.equal(out, image))
        self.assertTrue(torch.equal(out_target["boxes"], target["boxes"]))

    def test_new_keys_parse(self):
        parsed = _parse_augmentation(
            {"photometric": 0.5, "zoom_out": 0.5, "iou_crop": 0.8}, "datasets.train[0]", "train"
        )
        self.assertEqual(parsed, {"photometric": 0.5, "zoom_out": 0.5, "iou_crop": 0.8})


class TrainingConfigTests(unittest.TestCase):
    def test_recipe_keys_parse(self):
        cfg = _parse_training({
            "ema_decay": 0.9999, "warmup_steps": 2000,
            "multi_scale": [480, 640, 800], "aug_stop_epoch": 117,
            "optimizer": {"name": "adamw", "lr": 1e-4, "backbone_lr_mult": 0.1},
        })
        self.assertEqual(cfg.ema_decay, 0.9999)
        self.assertEqual(cfg.warmup_steps, 2000)
        self.assertEqual(cfg.multi_scale, (480, 640, 800))
        self.assertEqual(cfg.aug_stop_epoch, 117)
        self.assertEqual(cfg.optimizer.backbone_lr_mult, 0.1)
        self.assertNotIn("backbone_lr_mult", cfg.optimizer.params)

    def test_defaults_are_off(self):
        cfg = _parse_training({"ema_decay": None, "multi_scale": None, "aug_stop_epoch": None})
        self.assertIsNone(cfg.ema_decay)
        self.assertEqual(cfg.warmup_steps, 0)
        self.assertIsNone(cfg.multi_scale)
        self.assertIsNone(cfg.aug_stop_epoch)
        self.assertIsNone(_parse_optimizer({}).backbone_lr_mult)

    def test_rejections(self):
        for bad in ({"ema_decay": 1.0}, {"warmup_steps": -1}, {"multi_scale": []},
                    {"aug_stop_epoch": 0}, {"optimizer": {"backbone_lr_mult": 0}}):
            with self.assertRaises(ValueError, msg=bad):
                _parse_training(bad)


class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.head = torch.nn.Linear(2, 1)


class OptimizerTests(unittest.TestCase):
    def _config(self, mult):
        return type("C", (), {"training": _parse_training(
            {"optimizer": {"name": "adamw", "lr": 1e-3, "backbone_lr_mult": mult}}
        )})()

    def test_backbone_group_gets_the_multiplier_and_head_stays_first(self):
        model = _Toy()
        opt = train.build_optimizer(model.named_parameters(), self._config(0.1))
        self.assertEqual(len(opt.param_groups), 2)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-3)
        self.assertAlmostEqual(opt.param_groups[1]["lr"], 1e-4)
        self.assertEqual(opt.param_groups[1]["lr_mult"], 0.1)
        backbone_ids = {id(p) for p in model.backbone.parameters()}
        self.assertEqual({id(p) for p in opt.param_groups[1]["params"]}, backbone_ids)

    def test_no_multiplier_is_one_group(self):
        opt = train.build_optimizer(_Toy().named_parameters(), self._config(None))
        self.assertEqual(len(opt.param_groups), 1)
        opt = train.build_optimizer(_Toy().parameters(), self._config(None))
        self.assertEqual(len(opt.param_groups), 1)

    def test_warmup_scales_only_during_the_step(self):
        model = _Toy()
        opt = train.build_optimizer(model.named_parameters(), self._config(0.1))
        with train._warmup_lr(opt, 0, 2000):
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-3 * 0.001)
            self.assertAlmostEqual(opt.param_groups[1]["lr"], 1e-4 * 0.001)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-3)
        with train._warmup_lr(opt, 1000, 2000):
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-3 * (0.001 + 0.999 * 0.5))
        with train._warmup_lr(opt, 2000, 2000):
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-3)


class EMATests(unittest.TestCase):
    def test_tracks_the_weights_and_swaps_back(self):
        model = _Toy()
        ema = train.ModelEMA(model, decay=0.9, warmups=1)
        start = model.head.weight.detach().clone()
        with torch.no_grad():
            model.head.weight.add_(1.0)
        ema.update(model)
        decay = 0.9 * (1 - torch.exp(torch.tensor(-1.0))).item()
        expected = decay * start + (1 - decay) * (start + 1.0)
        self.assertTrue(torch.allclose(ema.shadow["head.weight"], expected, atol=1e-6))

        raw = model.head.weight.detach().clone()
        swap = train._ema_weights(model, ema)
        raw_state = swap.__enter__()
        self.assertTrue(torch.allclose(model.head.weight, expected, atol=1e-6))
        self.assertTrue(torch.equal(raw_state["head.weight"], raw))
        swap.__exit__(None, None, None)
        self.assertTrue(torch.equal(model.head.weight, raw))

    def test_off_is_a_no_op(self):
        model = _Toy()
        swap = train._ema_weights(model, None)
        self.assertIsNone(swap.__enter__())
        swap.__exit__(None, None, None)


class RTDETRGunTests(unittest.TestCase):
    def test_builds_with_unit_normalization_and_multi_scale(self):
        try:
            from friendy_chachkalica.registry import build_model
        except ImportError:
            from registry import build_model
        try:
            import transformers  # noqa: F401
        except ImportError:
            self.skipTest("transformers not installed")
        # weights=False: topology only, no checkpoint needed for this test.
        adapter = build_model("rtdetr_gun", num_classes=1, weights=False)
        self.assertEqual(adapter.name, "rtdetr_gun")
        self.assertEqual(tuple(adapter.image_mean), (0.0, 0.0, 0.0))
        self.assertEqual(tuple(adapter.image_std), (1.0, 1.0, 1.0))

        adapter.set_train_scales([480, 500])
        self.assertEqual(adapter.train_scales, (480, 512))
        adapter.set_train_scales(None)
        self.assertIsNone(adapter.train_scales)


if __name__ == "__main__":
    unittest.main()
