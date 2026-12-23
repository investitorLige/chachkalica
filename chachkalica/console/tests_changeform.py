from django.contrib.auth import get_user_model
from django.test import TestCase

from fleet.models import Dataset
from training.models import Experiment, ExperimentDataset, ExperimentModel


def _mgmt(prefix, total, initial=0):
    return {f"{prefix}-TOTAL_FORMS": str(total), f"{prefix}-INITIAL_FORMS": str(initial),
            f"{prefix}-MIN_NUM_FORMS": "0", f"{prefix}-MAX_NUM_FORMS": "1000"}


def _fields(sections):
    return {f["name"]: f for s in sections for row in s["rows"] for f in row}


class ChangeFormTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)
        self.ds = Dataset.objects.create(name="helmets", storage_type=Dataset.LOCAL)

    def _payload(self, **extra):
        """The minimum the experiment form posts: its own fields plus both inline formsets."""
        body = self.client.get("/api/forms/training/experiment/add").json()
        data = {}
        for name, f in _fields(body["sections"]).items():
            if f["type"] == "checkbox":
                if f["checked"]:
                    data[name] = "on"
            elif f["type"] == "select":
                picked = [o["value"] for o in f["options"] if o["selected"]]
                data[name] = picked[0] if picked else f["options"][0]["value"]
            elif f["type"] not in ("readonly",):
                data[name] = f.get("value", "")
        data.update(_mgmt("datasets", 0))
        data.update(_mgmt("models", 0))
        data.update(extra)
        return data

    def test_signed_out_is_401(self):
        self.client.logout()
        self.assertEqual(self.client.get("/api/forms/training/experiment/add").status_code, 401)

    def test_add_describes_fields_inlines_and_rules(self):
        body = self.client.get("/api/forms/training/experiment/add").json()
        self.assertTrue(body["native"])
        self.assertTrue(body["add"])
        fields = _fields(body["sections"])
        self.assertEqual(fields["epochs"]["type"], "number")
        self.assertEqual(fields["epochs"]["value"], "100")
        self.assertEqual(fields["tile_size_px"]["rule"], {"field": "pipeline", "in": ["batch_detect"]})
        inlines = {i["prefix"]: i for i in body["inlines"]}
        self.assertEqual(set(inlines), {"datasets", "models"})
        ds_row = _fields(inlines["datasets"]["template"]["sections"])
        self.assertEqual(ds_row["dataset"]["type"], "autocomplete")
        self.assertEqual(ds_row["dataset"]["autocomplete"]["field_name"], "dataset")
        self.assertEqual(ds_row["aug_hflip_fraction"]["rule"], {"field": "aug_hflip", "checked": True})
        model_row = _fields(inlines["models"]["template"]["sections"])
        self.assertEqual(model_row["xm_rfdetr_variant"]["rule"], {"field": "arch", "in": ["rfdetr"]})
        self.assertEqual(model_row["xm_weights_rfdetr"]["option_filter"],
                         {"attr": "variant", "field": "xm_rfdetr_variant"})
        self.assertIn("__prefix__", inlines["models"]["template"]["prefix"])

    def test_add_creates_experiment_with_inline_rows(self):
        data = self._payload(name="exp-a", **{
            **_mgmt("datasets", 1), "datasets-0-dataset": str(self.ds.pk), "datasets-0-role": "train",
            "datasets-0-label_source": "source", "datasets-0-aug_hflip_fraction": "0.5",
            "datasets-0-aug_scale_crop_fraction": "0.5", "datasets-0-aug_photometric_fraction": "0.5",
            "datasets-0-aug_zoom_out_fraction": "0.5", "datasets-0-aug_iou_crop_fraction": "0.8",
            **_mgmt("models", 1), "models-0-arch": "retinanet", "models-0-params": "{}",
            "models-0-xm_weights_retinanet": "",
        })
        r = self.client.post("/api/forms/training/experiment/add", data)
        self.assertEqual(r.status_code, 200, r.content)
        body = r.json()
        self.assertTrue(body.get("ok"), body)
        exp = Experiment.objects.get(name="exp-a")
        self.assertEqual(body["pk"], str(exp.pk))
        self.assertEqual(ExperimentDataset.objects.filter(experiment=exp, dataset=self.ds).count(), 1)
        self.assertEqual(ExperimentModel.objects.filter(experiment=exp, arch="retinanet").count(), 1)

    def test_invalid_post_returns_the_form_with_errors_and_saves_nothing(self):
        r = self.client.post("/api/forms/training/experiment/add", self._payload(name=""))
        body = r.json()
        self.assertNotIn("ok", body)
        self.assertTrue(_fields(body["sections"])["name"]["errors"])
        self.assertFalse(Experiment.objects.exists())

    def test_inline_row_errors_come_back_on_their_row(self):
        data = self._payload(name="exp-b", **{
            **_mgmt("datasets", 1), "datasets-0-dataset": str(self.ds.pk), "datasets-0-role": "train",
            "datasets-0-label_source": "annotator",  # needs an annotator
            "datasets-0-aug_hflip_fraction": "0.5", "datasets-0-aug_scale_crop_fraction": "0.5",
            "datasets-0-aug_photometric_fraction": "0.5", "datasets-0-aug_zoom_out_fraction": "0.5",
            "datasets-0-aug_iou_crop_fraction": "0.8",
        })
        body = self.client.post("/api/forms/training/experiment/add", data).json()
        row = {i["prefix"]: i for i in body["inlines"]}["datasets"]["rows"][0]
        self.assertTrue(_fields(row["sections"])["annotator"]["errors"])
        self.assertFalse(Experiment.objects.filter(name="exp-b").exists())

    def test_edit_updates_and_deletes_inline_rows(self):
        exp = Experiment.objects.create(name="exp-c")
        row = ExperimentDataset.objects.create(experiment=exp, dataset=self.ds)
        body = self.client.get(f"/api/forms/training/experiment/{exp.pk}").json()
        self.assertFalse(body["add"])
        ds_inline = {i["prefix"]: i for i in body["inlines"]}["datasets"]
        self.assertEqual(ds_inline["initial_forms"], 1)
        self.assertEqual(ds_inline["rows"][0]["pk"], str(row.pk))
        self.assertTrue(ds_inline["rows"][0]["can_delete"])

        data = self._payload(name="exp-c2", **{
            **_mgmt("datasets", 1, initial=1), "datasets-0-id": str(row.pk), "datasets-0-experiment": str(exp.pk),
            "datasets-0-dataset": str(self.ds.pk), "datasets-0-role": "train", "datasets-0-label_source": "source",
            "datasets-0-aug_hflip_fraction": "0.5", "datasets-0-aug_scale_crop_fraction": "0.5",
            "datasets-0-aug_photometric_fraction": "0.5", "datasets-0-aug_zoom_out_fraction": "0.5",
            "datasets-0-aug_iou_crop_fraction": "0.8", "datasets-0-DELETE": "on",
        })
        r = self.client.post(f"/api/forms/training/experiment/{exp.pk}", data).json()
        self.assertTrue(r.get("ok"), r)
        exp.refresh_from_db()
        self.assertEqual(exp.name, "exp-c2")
        self.assertFalse(ExperimentDataset.objects.filter(pk=row.pk).exists())

    def test_hand_built_forms_stay_classic(self):
        body = self.client.get("/api/forms/fleet/tagset/add").json()
        self.assertFalse(body["native"])
        self.assertEqual(body["classic"], "/admin/fleet/tagset/add/")
        listing = self.client.get("/api/r/fleet/tagset/").json()
        self.assertFalse(listing["native_form"])
        self.assertTrue(self.client.get("/api/r/training/experiment/").json()["native_form"])

    def test_no_add_permission_is_403(self):
        self.assertEqual(self.client.get("/api/forms/training/trainingrun/add").status_code, 403)

    def test_unknown_objects_are_404(self):
        self.assertEqual(self.client.get("/api/forms/training/experiment/999999").status_code, 404)
        self.assertEqual(self.client.get("/api/forms/nope/nope/add").status_code, 404)
