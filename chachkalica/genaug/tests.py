"""Tests for generative augmentation: validator, selection, builder, studio.

The backend is faked by a function that applies a classical edit chosen by a
keyword in the prompt ("dark" darkens, "shift" moves the whole frame, "boom"
fails), so everything around the model runs for real on a temp dataset.
"""

import json
import random
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import reverse

from fleet.models import Dataset, FleetSettings
from genaug import jobs
from genaug.models import AugBuild, AugPreview, AugPrompt, AugSession, Status
from genaug.services import backend, builder, previews
from genaug.services.validation import GeometryThresholds, GeometryValidator

W, H = 320, 240


def textured(seed: int) -> np.ndarray:
    """A frame with real structure: smooth noise background + solid objects."""
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 200, size=(H // 4, W // 4, 3), dtype=np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC)


def draw_object(image, box, color=(250, 250, 30)):
    x1, y1, x2, y2 = box
    image[y1:y2, x1:x2] = color
    # Inner structure, so the object is a shape rather than a flat patch.
    image[y1 + (y2 - y1) // 3:y1 + (y2 - y1) // 2, x1 + 4:x2 - 4] = (20, 20, 20)
    return image


BOX = (100, 60, 180, 190)


def to_yolo(box, class_id=0):
    x1, y1, x2, y2 = box
    return f"{class_id} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n"


def fake_edit(*, image_path, output_path, generation, editor_config, seed, reference_paths=()):
    """Stand-in for backend.edit: a classical edit keyed on the prompt."""
    image = cv2.imread(str(image_path)).astype(np.float32)
    text = generation["text"]
    if "boom" in text:
        raise backend.BackendError("CUDA out of memory (fake)")
    if "dark" in text:
        image = image * 0.4 + np.random.default_rng(seed).normal(0, 4, image.shape)
    if "shift" in text:
        image = np.roll(image, (int(0.06 * H), int(0.06 * W)), axis=(0, 1))
    if "vanish" in text:
        x1, y1, x2, y2 = BOX
        image[y1:y2, x1:x2] = image[y1:y2, x1 - 60:x1 - 60 + (x2 - x1)]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), np.clip(image, 0, 255).astype(np.uint8))
    return {"edit_ms": 1234}


class ValidatorTests(TestCase):
    def setUp(self):
        self.original = draw_object(textured(1), BOX)
        self.validator = GeometryValidator()

    def test_lighting_noise_and_colour_changes_pass(self):
        f = self.original.astype(np.float32)
        dark = np.clip(f * 0.35 + np.random.default_rng(0).normal(0, 6, f.shape), 0, 255)
        cast = np.clip(f * [0.8, 1.1, 0.9], 0, 255)
        for edited in (dark, cast):
            result = self.validator.validate(self.original, edited.astype(np.uint8), [BOX])
            self.assertTrue(result.valid, result.reason)
            self.assertEqual(result.boxes_checked, 1)

    def test_moved_object_is_rejected(self):
        moved = textured(1)
        x1, y1, x2, y2 = BOX
        dx = int(0.15 * (x2 - x1))
        draw_object(moved, (x1 + dx, y1, x2 + dx, y2))
        result = self.validator.validate(self.original, moved, [BOX])
        self.assertFalse(result.valid)
        self.assertIn("box 0", result.reason)

    def test_removed_object_is_rejected(self):
        result = self.validator.validate(self.original, textured(1), [BOX])
        self.assertFalse(result.valid)
        self.assertIn("changed shape or disappeared", result.reason)

    def test_whole_scene_shift_is_rejected(self):
        shifted = np.roll(self.original, (12, 20), axis=(0, 1))
        result = self.validator.validate(self.original, shifted, [BOX])
        self.assertFalse(result.valid)
        self.assertIn("whole scene shifted", result.reason)

    def test_blank_output_is_rejected(self):
        result = self.validator.validate(self.original, np.zeros_like(self.original), [BOX])
        self.assertFalse(result.valid)
        self.assertIn("blank", result.reason)

    def test_tiny_boxes_are_skipped_not_rejected(self):
        result = self.validator.validate(self.original, textured(99), [(5, 5, 11, 11)])
        self.assertTrue(result.valid)
        self.assertEqual((result.boxes_checked, result.boxes_skipped), (0, 1))

    def test_thresholds_are_honoured(self):
        lenient = GeometryValidator(GeometryThresholds(min_box_similarity=-1.0,
                                                       max_bbox_drift=10, max_global_shift=1))
        self.assertTrue(lenient.validate(self.original, textured(1), [BOX]).valid)

    def test_result_is_json_serializable(self):
        result = self.validator.validate(self.original, self.original, [BOX, (1, 1, 3, 3)])
        json.dumps(result.to_dict())


class SelectionTests(TestCase):
    def test_fraction_and_determinism(self):
        candidates = [(f"{i}.jpg", [{"class_id": 0, "bbox": (0.5, 0.5, 0.1, 0.1)}])
                      for i in range(100)]
        a = builder.select_images(candidates, ["helmet"], {}, 0.3, seed=1)
        self.assertEqual(len(a), 30)
        self.assertEqual(a, builder.select_images(candidates, ["helmet"], {}, 0.3, seed=1))
        self.assertNotEqual(a, builder.select_images(candidates, ["helmet"], {}, 0.3, seed=2))

    def test_class_weights_skew_and_zero_excludes(self):
        rare = [(f"r{i}.jpg", [{"class_id": 1, "bbox": (0.5, 0.5, 0.1, 0.1)}]) for i in range(50)]
        common = [(f"c{i}.jpg", [{"class_id": 0, "bbox": (0.5, 0.5, 0.1, 0.1)}]) for i in range(50)]
        background = [(f"b{i}.jpg", []) for i in range(50)]
        config = {"class_sampling": {"vest": 5.0, "helmet": 1.0, builder.BACKGROUND: 0}}
        picked = builder.select_images(rare + common + background, ["helmet", "vest"],
                                       config, 0.2, seed=0)
        self.assertEqual(len(picked), 30)
        self.assertFalse(any(name.startswith("b") for name in picked))
        self.assertGreater(sum(n.startswith("r") for n in picked),
                           sum(n.startswith("c") for n in picked))

    def test_assign_prompts_distinct_then_repeats_with_new_seed(self):
        prompts = [{"name": "a", "seed": 10}, {"name": "b", "seed": 20}]
        two = builder.assign_prompts(prompts, 2, random.Random(0))
        self.assertEqual(sorted(p["name"] for p, _ in two), ["a", "b"])
        three = builder.assign_prompts(prompts, 3, random.Random(0))
        self.assertEqual(len({(p["name"], s) for p, s in three}), 3)
        self.assertEqual(three[2][1], three[0][1] + 1)


class TempDatasetMixin:
    """A temp BASE_DIR laid out like production, with a small labelled dataset."""

    def make_dataset(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "data" / "source"
        override = override_settings(BASE_DIR=str(self.base))
        override.enable()
        self.addCleanup(override.disable)
        fs = FleetSettings.load()
        fs.source_dir = str(self.root)
        fs.save()

        ds = self.root / "ppe"
        (ds / "images").mkdir(parents=True)
        (ds / "labels").mkdir()
        (ds / "classes.txt").write_text("# tools: bbox\nhelmet\nvest\n")
        for i in range(6):
            cv2.imwrite(str(ds / "images" / f"f{i}.jpg"), draw_object(textured(i), BOX),
                        [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if i < 5:  # f5 has no label file: unlabeled, never augmented
                (ds / "labels" / f"f{i}.txt").write_text(to_yolo(BOX, i % 2))
        self.dataset = Dataset.objects.create(name="ppe", has_labels=True)
        return ds

    def make_reference_dataset(self, count=3):
        """An unlabeled hard-negative set (umbrellas, say) to draw references from."""
        ds = self.root / "umbrellas"
        (ds / "images").mkdir(parents=True)
        for i in range(count):
            cv2.imwrite(str(ds / "images" / f"u{i}.jpg"), textured(100 + i))
        return Dataset.objects.create(name="umbrellas")

    def make_session(self, **overrides):
        fields = dict(name="s", dataset=self.dataset, editor="mock", preview_count=2)
        fields.update(overrides)
        session = AugSession.objects.create(**fields)
        session.preview_images = previews.pick_preview_images(session)
        session.save()
        return session

    def make_build(self, prompts, **overrides):
        fields = dict(
            source_dataset=self.dataset, source_labels_dir=str(self.root / "ppe" / "labels"),
            output_name="ppe__genaug", prompts_snapshot=prompts, fraction=1.0,
            variants_per_image=1, editor="mock",
        )
        fields.update(overrides)
        return AugBuild.objects.create(**fields)


def prompt(name, text, seed=42, use_reference=False):
    return {"name": name, "text": text, "negative_prompt": "", "seed": seed,
            "num_inference_steps": 40, "true_cfg_scale": 4.0, "use_reference": use_reference}


@mock.patch("genaug.services.backend.edit", side_effect=fake_edit)
class NoLabelsTests(TempDatasetMixin, TestCase):
    """keep_labels off: synthetic negatives, whatever the source's boxes."""

    def setUp(self):
        self.make_dataset()

    def test_build_writes_empty_labels_skips_validation_and_uses_unlabelled_images(self, edit):
        # "vanish" would be rejected by the validator if labels were kept.
        build = self.make_build([prompt("gone", "vanish the object")], keep_labels=False)
        jobs.run_build(build.pk)
        build.refresh_from_db()
        self.assertEqual((build.images_selected, build.variants_accepted), (6, 6))
        labels = self.root / "ppe__genaug" / "labels"
        self.assertEqual((labels / "f0__mock_gone__seed42.txt").read_text(), "")
        self.assertEqual((labels / "f5__mock_gone__seed42.txt").read_text(), "")  # was unlabelled
        # Originals keep their own labels.
        self.assertEqual((labels / "f0.txt").read_text(),
                         (self.root / "ppe" / "labels" / "f0.txt").read_text())
        records = [json.loads(l) for l in
                   (self.root / "ppe__genaug" / builder.MANIFEST).read_text().splitlines()]
        self.assertTrue(all(r["labels"] == "empty" and not r["validation"]["checked"]
                            for r in records))

    def test_previews_are_not_validated(self, edit):
        session = self.make_session(keep_labels=False)
        p = previews.create_prompt(session, name="gone", text="vanish the object")
        jobs.run_prompt_previews(p.pk)
        self.assertTrue(all(r.accepted for r in p.previews.all()))


@mock.patch("genaug.services.backend.edit", side_effect=fake_edit)
class ReferenceTests(TempDatasetMixin, TestCase):
    def setUp(self):
        self.make_dataset()
        self.refs = self.make_reference_dataset()

    def test_previews_send_a_stable_reference_per_preview_image(self, edit):
        session = self.make_session(reference_dataset=self.refs)
        first = previews.create_prompt(session, name="hold", text="make it dark",
                                       use_reference=True)
        second = previews.create_prompt(session, name="hold2", text="make it dark too",
                                        use_reference=True)
        plain = previews.create_prompt(session, name="night", text="make it dark")
        picks = [r.reference_filename for r in first.previews.all()]
        self.assertTrue(all(name.startswith("u") for name in picks))
        # Same preview image -> same reference, whichever prompt.
        self.assertEqual(picks, [r.reference_filename for r in second.previews.all()])
        self.assertTrue(all(not r.reference_filename for r in plain.previews.all()))

        jobs.run_prompt_previews(first.pk)
        sent = [call.kwargs["reference_paths"] for call in edit.call_args_list]
        self.assertEqual([[Path(p).name for p in refs] for refs in sent], [[n] for n in picks])
        jobs.run_prompt_previews(plain.pk)
        self.assertEqual(list(edit.call_args_list[-1].kwargs["reference_paths"]), [])

    def test_reference_prompt_needs_a_reference_dataset(self, edit):
        session = self.make_session()
        with self.assertRaises(ValueError):
            previews.create_prompt(session, name="hold", text="x", use_reference=True)

    def test_reference_is_part_of_the_cache_key(self, edit):
        from genaug.services import generate

        src = self.root / "ppe" / "images" / "f0.jpg"
        u0, u1 = (self.root / "umbrellas" / "images" / n for n in ("u0.jpg", "u1.jpg"))
        gen = prompt("hold", "x")
        plain = generate.variant_key(src, gen, {"editor": "mock"}, 1)
        self.assertEqual(plain, generate.variant_key(src, gen, {"editor": "mock"}, 1, []))
        with_u0 = generate.variant_key(src, gen, {"editor": "mock"}, 1, [u0])
        self.assertNotEqual(plain, with_u0)
        self.assertNotEqual(with_u0, generate.variant_key(src, gen, {"editor": "mock"}, 1, [u1]))

    def test_build_draws_references_and_records_them(self, edit):
        build = self.make_build([prompt("hold", "make it dark", use_reference=True),
                                 prompt("night", "make it dark")],
                                variants_per_image=2, reference_dataset=self.refs)
        jobs.run_build(build.pk)
        build.refresh_from_db()
        self.assertEqual((build.status, build.variants_accepted), (Status.OK, 10))
        out = self.root / "ppe__genaug"
        records = [json.loads(l) for l in (out / builder.MANIFEST).read_text().splitlines()]
        for record in records:
            if record["augmentation"] == "hold":
                self.assertEqual(len(record["references"]), 1)
                self.assertIn("/umbrellas/", record["references"][0])
            else:
                self.assertEqual(record["references"], [])
        self.assertEqual(json.loads((out / builder.BUILD_CONFIG).read_text())["reference_dataset"],
                         "umbrellas")

    def test_build_with_reference_prompt_but_no_reference_dataset_fails(self, edit):
        build = self.make_build([prompt("hold", "x", use_reference=True)])
        with self.assertRaises(RuntimeError):
            jobs.run_build(build.pk)
        build.refresh_from_db()
        self.assertEqual(build.status, Status.ERROR)


@mock.patch("genaug.services.backend.edit", side_effect=fake_edit)
class BuilderTests(TempDatasetMixin, TestCase):
    def setUp(self):
        self.make_dataset()

    def test_accepted_variants_get_the_source_labels_and_a_manifest(self, edit):
        build = self.make_build([prompt("night", "make it dark")])
        jobs.run_build(build.pk)
        build.refresh_from_db()

        self.assertEqual(build.status, Status.OK)
        self.assertEqual((build.images_total, build.images_selected), (6, 5))
        self.assertEqual((build.variants_attempted, build.variants_accepted), (5, 5))
        out = self.root / "ppe__genaug"
        images = sorted(p.name for p in (out / "images").iterdir())
        self.assertIn("f0.jpg", images)  # originals included
        self.assertIn("f0__mock_night__seed42.jpg", images)
        self.assertNotIn("f5__mock_night__seed42.jpg", images)  # unlabeled: not augmented
        self.assertEqual((out / "labels" / "f0__mock_night__seed42.txt").read_text(),
                         (self.root / "ppe" / "labels" / "f0.txt").read_text())
        self.assertEqual((out / "classes.txt").read_text(),
                         (self.root / "ppe" / "classes.txt").read_text())
        # Originals are hard links, not copies.
        self.assertEqual((out / "images" / "f0.jpg").stat().st_ino,
                         (self.root / "ppe" / "images" / "f0.jpg").stat().st_ino)
        written = cv2.imread(str(out / "images" / "f0__mock_night__seed42.jpg"))
        self.assertEqual(written.shape[:2], (H, W))

        records = [json.loads(line) for line in
                   (out / builder.MANIFEST).read_text().splitlines()]
        self.assertEqual(len(records), 5)
        record = records[0]
        for key in ("source", "source_label", "generated", "augmentation", "prompt", "seed",
                    "editor", "params", "validation", "accepted", "timestamp", "build_id"):
            self.assertIn(key, record)
        self.assertEqual(record["split"], "train")
        self.assertTrue(json.loads((out / builder.BUILD_CONFIG).read_text())["prompts"])

        registered = Dataset.objects.get(name="ppe__genaug")
        self.assertEqual(build.output_dataset, registered)
        self.assertTrue(registered.has_labels)

    def test_rejected_variants_are_logged_but_not_written(self, edit):
        build = self.make_build([prompt("reframe", "shift it")])
        jobs.run_build(build.pk)
        build.refresh_from_db()
        self.assertEqual((build.variants_accepted, build.variants_rejected), (0, 5))
        out = self.root / "ppe__genaug"
        self.assertFalse(any("__mock_" in p.name for p in (out / "images").iterdir()))
        records = [json.loads(l) for l in (out / builder.MANIFEST).read_text().splitlines()]
        self.assertTrue(all(not r["accepted"] and r["validation"]["reason"] for r in records))

    def test_one_failing_generation_does_not_stop_the_build(self, edit):
        build = self.make_build([prompt("night", "make it dark"), prompt("bad", "boom")],
                                variants_per_image=2)
        jobs.run_build(build.pk)
        build.refresh_from_db()
        self.assertEqual(build.status, Status.OK)
        self.assertEqual((build.variants_attempted, build.variants_accepted,
                          build.variants_errored), (10, 5, 5))
        errors = [json.loads(l) for l in
                  (self.root / "ppe__genaug" / builder.MANIFEST).read_text().splitlines()
                  if "error" in json.loads(l)]
        self.assertTrue(all("out of memory" in r["error"] for r in errors))

    def test_second_build_reuses_the_cache_unless_forced(self, edit):
        jobs.run_build(self.make_build([prompt("night", "make it dark")]).pk)
        self.assertEqual(edit.call_count, 5)
        again = self.make_build([prompt("night", "make it dark")], output_name="ppe__genaug2")
        jobs.run_build(again.pk)
        again.refresh_from_db()
        self.assertEqual(edit.call_count, 5)
        self.assertEqual(again.variants_cached, 5)
        forced = self.make_build([prompt("night", "make it dark")], output_name="ppe__g3",
                                 force=True)
        jobs.run_build(forced.pk)
        self.assertEqual(edit.call_count, 10)

    def test_class_sampling_zero_excludes_a_class(self, edit):
        # f0,f2,f4 are helmet (class 0); f1,f3 are vest.
        build = self.make_build([prompt("night", "make it dark")],
                                class_sampling={"helmet": 0.0})
        jobs.run_build(build.pk)
        build.refresh_from_db()
        sources_used = {json.loads(l)["source"] for l in
                        (self.root / "ppe__genaug" / builder.MANIFEST).read_text().splitlines()}
        self.assertTrue(sources_used <= {"f1.jpg", "f3.jpg"})

    def test_gpu_busy_waits_then_continues(self, edit):
        calls = {"n": 0}

        def busy_once(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise backend.GpuBusy("only 2 GiB free")
            return fake_edit(**kwargs)

        edit.side_effect = busy_once
        build = self.make_build([prompt("night", "make it dark")])
        with mock.patch("genaug.services.generate.time.sleep") as sleep:
            jobs.run_build(build.pk)
        build.refresh_from_db()
        sleep.assert_called_once()
        self.assertEqual(build.variants_accepted, 5)
        self.assertEqual(build.waiting_reason, "")


    def test_rebuild_drops_variants_the_new_build_rejects(self, edit):
        jobs.run_build(self.make_build([prompt("night", "make it dark")]).pk)
        out = self.root / "ppe__genaug"
        self.assertTrue((out / "labels" / "f0__mock_night__seed42.txt").exists())
        rebuild = self.make_build([prompt("reframe", "shift it")])
        jobs.run_build(rebuild.pk)
        leftovers = [p.name for d in ("images", "labels") for p in (out / d).iterdir()
                     if "__mock_" in p.name]
        self.assertEqual(leftovers, [])
        self.assertIn("f0.jpg", {p.name for p in (out / "images").iterdir()})  # originals back

    def test_label_vanishing_mid_build_is_an_errored_variant_not_a_crash(self, edit):
        def delete_f0_label_then_edit(**kwargs):
            if Path(kwargs["image_path"]).name == "f0.jpg":
                (self.root / "ppe" / "labels" / "f0.txt").unlink(missing_ok=True)
            return fake_edit(**kwargs)

        edit.side_effect = delete_f0_label_then_edit
        build = self.make_build([prompt("night", "make it dark")])
        jobs.run_build(build.pk)
        build.refresh_from_db()
        self.assertEqual(build.status, Status.OK)
        self.assertEqual((build.variants_accepted, build.variants_errored), (4, 1))
        out = self.root / "ppe__genaug"
        self.assertFalse((out / "images" / "f0__mock_night__seed42.jpg").exists())
        self.assertFalse((out / "labels" / "f0__mock_night__seed42.txt").exists())

    def test_failed_image_write_takes_its_label_back_out(self, edit):
        real = builder._write_variant

        def fail_f1(variant, dst):
            if dst.name.startswith("f1__"):
                raise RuntimeError("disk full (fake)")
            return real(variant, dst)

        with mock.patch.object(builder, "_write_variant", side_effect=fail_f1):
            build = self.make_build([prompt("night", "make it dark")])
            jobs.run_build(build.pk)
        build.refresh_from_db()
        self.assertEqual((build.status, build.variants_errored), (Status.OK, 1))
        labels = {p.name for p in (self.root / "ppe__genaug" / "labels").iterdir()}
        self.assertNotIn("f1__mock_night__seed42.txt", labels)
        images = {p.name for p in (self.root / "ppe__genaug" / "images").iterdir()}
        self.assertFalse(any(name.endswith(".part") for name in images))

    def test_same_stem_different_extension_keeps_each_label(self, edit):
        ds = self.root / "ppe"
        cv2.imwrite(str(ds / "images" / "f0.png"), draw_object(textured(50), BOX))
        (ds / "labels" / "f0.png.txt").write_text(to_yolo(BOX, 1))
        jobs.run_build(self.make_build([prompt("night", "make it dark")]).pk)
        out = self.root / "ppe__genaug"
        images = {p.name for p in (out / "images").iterdir()}
        self.assertTrue({"f0__jpg.jpg", "f0__png.png", "f0__jpg__mock_night__seed42.jpg",
                         "f0__png__mock_night__seed42.jpg"} <= images)
        self.assertNotIn("f0.jpg", images)
        labels = out / "labels"
        self.assertEqual((labels / "f0__jpg.txt").read_text(), (ds / "labels" / "f0.txt").read_text())
        self.assertEqual((labels / "f0__png.txt").read_text(), to_yolo(BOX, 1))
        self.assertEqual((labels / "f0__png__mock_night__seed42.txt").read_text(), to_yolo(BOX, 1))
        self.assertFalse((labels / "f0.txt").exists())

    def test_output_stems_only_rename_collisions(self, edit):
        stems = builder.output_stems([Path("a.jpg"), Path("a.PNG"), Path("b.jpg")])
        self.assertEqual(stems, {"a.jpg": "a__jpg", "a.PNG": "a__png", "b.jpg": "b"})


@mock.patch("genaug.services.backend.edit", side_effect=fake_edit)
class PreviewTests(TempDatasetMixin, TestCase):
    def setUp(self):
        self.make_dataset()
        self.session = self.make_session()

    def test_preview_images_are_labelled_images_with_boxes(self, edit):
        self.assertEqual(len(self.session.preview_images), 2)
        self.assertNotIn("f5.jpg", self.session.preview_images)

    def test_run_prompt_fills_every_preview_and_revalidate_rejudges(self, edit):
        p = previews.create_prompt(self.session, name="vanish", text="vanish the object")
        jobs.run_prompt_previews(p.pk)
        p.refresh_from_db()
        self.assertEqual(p.status, Status.OK)
        rows = list(p.previews.all())
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r.status == Status.OK and r.output_relpath for r in rows))
        self.assertTrue(all(r.accepted is False for r in rows))

        self.session.min_box_similarity = -1.0
        self.session.max_bbox_drift = 10
        self.session.save()
        self.assertEqual(previews.revalidate(self.session), 2)
        self.assertTrue(all(r.accepted for r in AugPreview.objects.filter(prompt=p)))
        edit.assert_called()  # generation happened once …
        self.assertEqual(edit.call_count, 2)  # … and re-checking did not call it again

    def test_preview_errors_stay_per_image(self, edit):
        p = previews.create_prompt(self.session, name="bad", text="boom")
        jobs.run_prompt_previews(p.pk)
        p.refresh_from_db()
        self.assertEqual(p.status, Status.ERROR)
        self.assertIn("out of memory", p.last_error)


@mock.patch("genaug.services.backend.edit", side_effect=fake_edit)
class StudioAdminTests(TempDatasetMixin, TestCase):
    def setUp(self):
        self.make_dataset()
        self.session = self.make_session()
        user = get_user_model().objects.create_superuser("admin", "a@example.com", "pw")
        self.client.force_login(user)
        queue = mock.patch("genaug.admin._queue")
        self.queue = queue.start().return_value
        self.addCleanup(queue.stop)

    def studio(self):
        return reverse("admin:genaug_augsession_studio") + f"?session={self.session.pk}"

    def test_presets_are_seeded(self, edit):
        self.assertTrue(AugPrompt.objects.filter(name="night_cctv", builtin=True).exists())

    def test_studio_generate_state_and_image(self, edit):
        self.assertEqual(self.client.get(self.studio()).status_code, 200)
        resp = self.client.post(reverse("admin:genaug_augsession_generate"), {
            "session": self.session.pk, "name": "Night CCTV!", "text": "make it dark",
            "seed": "7", "num_inference_steps": "40", "true_cfg_scale": "4",
            "editor": "mock", "transformer": "q4_k_m",
        })
        self.assertEqual(resp.status_code, 302)
        p = self.session.prompts.get()
        self.assertEqual((p.name, p.seed, p.editor_config["editor"]), ("night_cctv", 7, "mock"))
        self.queue.enqueue.assert_called_once_with(
            jobs.run_prompt_previews, p.pk, job_timeout=jobs.PREVIEW_JOB_TIMEOUT)

        jobs.run_prompt_previews(p.pk)
        state = self.client.get(reverse("admin:genaug_augsession_state")
                                + f"?session={self.session.pk}").json()
        pv = state["prompts"][0]["previews"][0]
        self.assertTrue(pv["accepted"])
        image = self.client.get(pv["url"] + "&boxes=1")
        self.assertEqual(image.status_code, 200)
        self.assertEqual(image["Content-Type"], "image/jpeg")
        self.assertIn(b"night_cctv", self.client.get(self.studio()).content)

    def test_keep_reroll_save_and_build(self, edit):
        p = previews.create_prompt(self.session, name="night", text="make it dark",
                                   editor_config={"editor": "mock", "transformer": "q4_k_m",
                                                  "lightning": False})
        url = reverse("admin:genaug_augsession_prompt")
        self.client.post(url, {"prompt": p.pk, "action": "reroll"})
        self.assertEqual(sorted(self.session.prompts.values_list("seed", flat=True)), [42, 43])
        self.client.post(url, {"prompt": p.pk, "action": "save_preset", "preset_name": "my night"})
        self.assertTrue(AugPrompt.objects.filter(name="my_night", text="make it dark").exists())
        self.client.post(url, {"prompt": p.pk, "action": "drop"})
        p.refresh_from_db()
        self.assertFalse(p.keep)

        resp = self.client.post(reverse("admin:genaug_augsession_build"), {
            "session": self.session.pk, "output_name": "ppe_aug", "fraction": "0.5",
            "variants_per_image": "2", "seed": "1", "class__vest": "3",
            "include_originals": "on",
        })
        build = AugBuild.objects.get()
        self.assertRedirects(resp, reverse("admin:genaug_augbuild_report") + f"?build={build.pk}",
                             fetch_redirect_response=False)
        self.assertEqual(len(build.prompts_snapshot), 1)  # only the kept re-roll
        self.assertEqual(build.class_sampling, {"vest": 3.0})
        self.assertEqual((build.fraction, build.variants_per_image), (0.5, 2))
        self.queue.enqueue.assert_called_with(jobs.run_build, build.pk,
                                              job_timeout=jobs.BUILD_JOB_TIMEOUT)

        jobs.run_build(build.pk)
        report = self.client.get(reverse("admin:genaug_augbuild_report") + f"?build={build.pk}")
        self.assertEqual(report.status_code, 200)
        self.assertIn(b"Acceptance rate", report.content)

    def test_reference_prompt_through_the_studio(self, edit):
        refs = self.make_reference_dataset()
        self.session.reference_dataset = refs
        self.session.save()
        page = self.client.get(self.studio()).content
        self.assertIn(b"use_reference", page)
        self.client.post(reverse("admin:genaug_augsession_generate"), {
            "session": self.session.pk, "name": "hold", "text": "make it dark",
            "editor": "mock", "use_reference": "on",
        })
        p = self.session.prompts.get()
        self.assertTrue(p.use_reference)
        ref = p.previews.first().reference_filename
        image = self.client.get(reverse("admin:genaug_augsession_image")
                                + f"?session={self.session.pk}&reference={ref}")
        self.assertEqual(image.status_code, 200)
        self.assertIn(b"Picture 2", self.client.get(self.studio()).content)

        self.client.post(reverse("admin:genaug_augsession_prompt"),
                         {"prompt": p.pk, "action": "reroll"})
        self.assertTrue(all(self.session.prompts.values_list("use_reference", flat=True)))
        self.client.post(reverse("admin:genaug_augsession_build"), {
            "session": self.session.pk, "output_name": "ppe__ref", "fraction": "1",
            "variants_per_image": "1"})
        build = AugBuild.objects.get(output_name="ppe__ref")
        self.assertEqual(build.reference_dataset, refs)
        self.assertTrue(all(g["use_reference"] for g in build.prompts_snapshot))

    def test_reference_prompt_without_reference_dataset_is_refused(self, edit):
        self.client.post(reverse("admin:genaug_augsession_generate"), {
            "session": self.session.pk, "name": "hold", "text": "x", "editor": "mock",
            "use_reference": "on"})
        self.assertFalse(self.session.prompts.exists())

    def test_build_refuses_the_source_name_and_foreign_dirs(self, edit):
        previews.create_prompt(self.session, name="night", text="make it dark")
        url = reverse("admin:genaug_augsession_build")
        self.client.post(url, {"session": self.session.pk, "output_name": "ppe"})
        (self.root / "someone_elses").mkdir()
        self.client.post(url, {"session": self.session.pk, "output_name": "someone_elses"})
        self.client.post(url, {"session": self.session.pk, "output_name": "../escape"})
        self.assertFalse(AugBuild.objects.exists())


    def test_build_refuses_a_name_holding_another_source_or_a_running_build(self, edit):
        previews.create_prompt(self.session, name="night", text="make it dark")
        self.session.prompts.update(keep=True)
        url = reverse("admin:genaug_augsession_build")
        other = Dataset.objects.create(name="other")
        AugBuild.objects.create(source_dataset=other, source_labels_dir="/x", output_name="taken",
                                status=Status.OK)
        self.client.post(url, {"session": self.session.pk, "output_name": "taken"})
        self.assertEqual(AugBuild.objects.filter(output_name="taken").count(), 1)
        self.make_build([prompt("n", "dark")], output_name="busy", status=Status.RUNNING)
        self.client.post(url, {"session": self.session.pk, "output_name": "busy"})
        self.assertEqual(AugBuild.objects.filter(output_name="busy").count(), 1)
        self.make_build([prompt("n", "dark")], output_name="mine", status=Status.OK)
        self.client.post(url, {"session": self.session.pk, "output_name": "mine"})
        self.assertEqual(AugBuild.objects.filter(output_name="mine").count(), 2)  # same source: ok


class LeakageGuardTests(TempDatasetMixin, TestCase):
    def test_training_on_a_build_while_validating_on_its_source_is_refused(self):
        from training.models import Experiment, ExperimentDataset, ExperimentModel
        from training.services import config_gen

        self.make_dataset()
        out = Dataset.objects.create(name="ppe__genaug")
        self.make_build([prompt("n", "dark")], output_dataset=out)
        exp = Experiment.objects.create(name="e")
        ExperimentModel.objects.create(experiment=exp, arch=ExperimentModel.YOLOX, num_classes=2)
        ExperimentDataset.objects.create(experiment=exp, dataset=out, role=ExperimentDataset.TRAIN)
        val = ExperimentDataset.objects.create(experiment=exp, dataset=self.dataset,
                                               role=ExperimentDataset.VAL)
        with mock.patch.object(config_gen, "dataset_entry", return_value={}):
            with self.assertRaisesMessage(ValueError, "evaluated on images it trained on"):
                config_gen.build_experiment_dict(exp, self.base / "out")
            val.delete()
            other = Dataset.objects.create(name="annotator_a")
            ExperimentDataset.objects.create(experiment=exp, dataset=other,
                                             role=ExperimentDataset.VAL)
            config_gen.build_experiment_dict(exp, self.base / "out")  # unrelated val: fine


    def _experiment(self, train, *evals):
        from training.models import Experiment, ExperimentDataset, ExperimentModel

        exp = Experiment.objects.create(name=f"e{Experiment.objects.count()}")
        ExperimentModel.objects.create(experiment=exp, arch=ExperimentModel.YOLOX, num_classes=2)
        ExperimentDataset.objects.create(experiment=exp, dataset=train, role=ExperimentDataset.TRAIN)
        for dataset in evals:
            ExperimentDataset.objects.create(experiment=exp, dataset=dataset,
                                             role=ExperimentDataset.TEST)
        return exp

    def _build_dict(self, exp):
        from training.services import config_gen

        with mock.patch.object(config_gen, "dataset_entry", return_value={}):
            return config_gen.build_experiment_dict(exp, self.base / "out")

    def test_chained_reverse_sibling_and_reference_leaks_are_refused(self):
        self.make_dataset()
        refs = self.make_reference_dataset()
        b1 = Dataset.objects.create(name="ppe__b1")
        self.make_build([prompt("n", "dark")], output_name="ppe__b1", output_dataset=b1)
        b2 = Dataset.objects.create(name="ppe__b2")  # a build of a build
        AugBuild.objects.create(source_dataset=b1, source_labels_dir="/x", output_name="ppe__b2",
                                reference_dataset=refs, output_dataset=b2)
        running = Dataset.objects.create(name="ppe__running")  # output_dataset not set yet
        self.make_build([prompt("n", "dark")], output_name="ppe__running", status=Status.RUNNING)
        annotator_a = Dataset.objects.create(name="annotator_a")
        refused = [(b2, self.dataset), (self.dataset, b1), (b1, running), (b2, refs),
                   (running, self.dataset)]
        for train, evaluated in refused:
            with self.subTest(train=train.name, evaluated=evaluated.name):
                with self.assertRaisesMessage(ValueError, "evaluated on images it trained on"):
                    self._build_dict(self._experiment(train, evaluated))
        # Unrelated eval sets, a source next to its reference, and train == test are fine.
        self._build_dict(self._experiment(b2, annotator_a))
        self._build_dict(self._experiment(self.dataset, refs))
        self._build_dict(self._experiment(b1, b1))
