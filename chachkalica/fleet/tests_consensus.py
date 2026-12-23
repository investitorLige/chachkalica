import json
import tempfile
from pathlib import Path

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from fleet.models import Dataset, FleetSettings
from fleet.reconcile import tag_values
from fleet.services import consensus
from fleet.services import datasets as datasets_svc

SIZE = (1000, 1000)


def box(class_id, x1, y1, x2, y2):
    """An object in pixel corners on a 1000x1000 image, as the parser returns it."""
    return {"class_id": class_id,
            "bbox": ((x1 + x2) / 2000, (y1 + y2) / 2000, (x2 - x1) / 1000, (y2 - y1) / 1000),
            "polygon": None}


def run(**sources):
    labels = {name: (SIZE[0], SIZE[1], objs) for name, objs in sources.items()}
    return consensus.consensus_for_image(labels, {}, SIZE)


def corners(obj):
    cx, cy, w, h = obj["bbox"]
    return tuple(round(v * 1000) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))


class ConsensusImageTests(TestCase):
    """One image's vote: matching, keeping, class, geometry, group boxes."""

    def test_heavily_overlapping_objects_stay_separate(self):
        # Two people one behind the other (IoU ~0.67 between them). Each
        # annotator's two boxes must pair with the right partner, not merge.
        a = [box(0, 100, 100, 300, 500), box(0, 140, 100, 340, 500)]
        b = [box(0, 142, 102, 342, 502), box(0, 102, 98, 302, 498)]
        result = run(alice=a, bob=b)
        self.assertEqual(result["stats"]["kept"], 2)
        self.assertEqual(result["stats"]["unanimous"], 2)
        self.assertEqual(sorted(corners(o) for o in result["objects"]),
                         [(101, 99, 301, 499), (141, 101, 341, 501)])

    def test_box_only_one_of_three_drew_is_dropped(self):
        person = box(0, 100, 100, 300, 500)
        result = run(alice=[person, box(0, 600, 600, 700, 700)], bob=[person], carol=[person])
        self.assertEqual(result["stats"]["kept"], 1)
        self.assertEqual(result["stats"]["dropped"], 1)

    def test_tie_is_kept_and_flagged(self):
        result = run(alice=[box(0, 100, 100, 300, 500)], bob=[])
        self.assertEqual(result["stats"]["kept"], 1)
        self.assertEqual(result["stats"]["ties"], 1)

    def test_majority_class_wins(self):
        b = box(0, 100, 100, 300, 500)
        result = run(alice=[b], bob=[b], carol=[{**b, "class_id": 1}])
        self.assertEqual(result["objects"][0]["class_id"], 0)
        self.assertEqual(result["stats"]["class_conflicts"], 1)

    def test_group_box_gives_way_to_the_split(self):
        # Alice boxed two people as one; Bob boxed them singly. A two-person
        # group box has IoU ~0.5 with each member, the case matching alone
        # would get wrong.
        group = [box(0, 100, 100, 500, 500)]
        split = [box(0, 100, 100, 300, 500), box(0, 300, 100, 500, 500)]
        result = run(alice=group, bob=split)
        self.assertEqual(result["stats"]["group_boxes"], 1)
        self.assertEqual(result["stats"]["kept"], 2)
        self.assertEqual(result["stats"]["ties"], 0)  # Alice counts as voting for both
        self.assertEqual(sorted(corners(o) for o in result["objects"]),
                         [(100, 100, 300, 500), (300, 100, 500, 500)])

    def test_split_wins_even_when_outvoted(self):
        group = [box(0, 100, 100, 500, 500)]
        split = [box(0, 100, 100, 300, 500), box(0, 300, 100, 500, 500)]
        result = run(alice=group, bob=group, carol=split)
        self.assertEqual(result["stats"]["kept"], 2)
        self.assertEqual(result["stats"]["dropped"], 0)

    def test_other_classes_inside_a_box_are_not_a_group(self):
        person = box(0, 100, 100, 500, 900)
        helmet, vest = box(1, 250, 100, 350, 200), box(2, 150, 300, 450, 600)
        result = run(alice=[person], bob=[person, helmet, vest])
        self.assertEqual(result["stats"]["group_boxes"], 0)
        self.assertEqual(result["stats"]["kept"], 3)

    def test_small_boxes_that_do_not_cover_the_big_one_are_not_a_group(self):
        truck = box(0, 0, 0, 800, 800)
        tiny = [box(0, 10, 10, 60, 60), box(0, 100, 10, 150, 60)]
        result = run(alice=[truck], bob=[truck] + tiny)
        self.assertEqual(result["stats"]["group_boxes"], 0)

    def test_one_annotator_drawing_group_and_members_is_left_alone(self):
        group = box(0, 100, 100, 500, 500)
        members = [box(0, 100, 100, 300, 500), box(0, 300, 100, 500, 500)]
        result = run(alice=[group] + members, bob=[group] + members)
        self.assertEqual(result["stats"]["group_boxes"], 0)
        self.assertEqual(result["stats"]["kept"], 3)

    def test_polygons_take_the_medoid_not_an_average(self):
        def poly(x1, y1, x2, y2, dx=0):
            pts = [x1 + dx, y1, x2, y1, x2, y2, x1, y2]
            obj = box(0, x1, y1, x2, y2)
            return {**obj, "polygon": [v / 1000 for v in pts]}
        members = [poly(100, 100, 300, 300, dx=0), poly(100, 100, 300, 300, dx=20),
                   poly(100, 100, 300, 300, dx=60)]
        result = run(alice=[members[0]], bob=[members[1]], carol=[members[2]])
        self.assertEqual(result["objects"][0]["polygon"], members[1]["polygon"])

    def test_tags_are_majority_voted(self):
        b = box(0, 100, 100, 300, 500)
        labels = {n: (*SIZE, [b]) for n in ("alice", "bob", "carol")}
        tags = {
            "alice": ({"weather": ["rain"]}, [{"occluded": ["heavy"], "dist": 3}]),
            "bob": ({"weather": ["rain"]}, [{"occluded": ["none"], "dist": 5}]),
            "carol": ({"weather": ["sun"]}, [{"occluded": ["heavy"], "dist": 4}]),
        }
        result = consensus.consensus_for_image(labels, tags, SIZE)
        self.assertEqual(result["frame"], {"weather": ["rain"]})
        self.assertEqual(result["box_tags"], [{"dist": 4, "occluded": ["heavy"]}])


class BuildConsensusTests(TestCase):
    """The whole-dataset pass: abstaining, writing, the report, promote."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir, fs.target_dir = str(root / "source"), str(root / "target")
        fs.save()
        self.src = root / "source" / "ds"
        self.target = root / "target" / "ds"
        (self.src / "labels").mkdir(parents=True)
        (self.src / "classes.txt").write_text("person\nhelmet\n")
        for name in ("a.jpg", "b.jpg", "c.jpg"):
            (self.src / name).write_bytes(b"")
        self.dataset = Dataset.objects.create(name="ds")

    def tearDown(self):
        self.tmp.cleanup()

    def _labels(self, folder: Path, image: str, *lines):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{Path(image).stem}.txt").write_text("\n".join(["1000 1000", *lines]) + "\n")

    def test_missing_file_abstains_and_empty_file_votes_nothing(self):
        person = "0 0.2 0.3 0.2 0.4"
        self._labels(self.target / "alice", "a.jpg", person)
        self._labels(self.target / "bob", "a.jpg", person)
        self._labels(self.target / "carol", "a.jpg")          # labeled, saw nothing
        self._labels(self.target / "alice", "b.jpg", person)  # bob and carol abstain
        participants = consensus.available_participants(self.dataset)
        self.assertEqual([p["name"] for p in participants], ["alice", "bob", "carol"])

        report = consensus.build_consensus(self.dataset, participants)

        out = consensus.consensus_dir(self.dataset)
        self.assertEqual(len((out / "a.txt").read_text().splitlines()), 2)  # header + person
        self.assertEqual(len((out / "b.txt").read_text().splitlines()), 2)  # lone voter kept
        self.assertFalse((out / "c.txt").exists())
        self.assertEqual(report["totals"]["unlabeled"], 1)
        pair = next(p for p in report["pairs"] if (p["a"], p["b"]) == ("alice", "carol"))
        self.assertEqual((pair["both"], pair["agree"], pair["a_only"], pair["f1"]), (1, 0, 1, 0.0))
        self.assertEqual(consensus.load_report(self.dataset)["status"], "done")

    def test_tag_rows_follow_the_consensus_file(self):
        # Alice's first box is one nobody else drew: it is dropped, so the
        # kept box's tags must land on row 0 of the consensus file.
        for name, lines in (("alice", ["1 0.8 0.8 0.1 0.1", "0 0.2 0.3 0.2 0.4"]),
                            ("bob", ["0 0.2 0.3 0.2 0.4"]), ("carol", ["0 0.2 0.3 0.2 0.4"])):
            self._labels(self.target / name, "a.jpg", *lines)
            row = 1 if name == "alice" else 0
            doc = {"images": {"a.jpg": {"boxes": [{"row": row, "class_id": 0,
                                                   "tags": {"occluded": ["heavy"]}}]}}}
            tag_values.tags_path(self.target / name).write_text(json.dumps(doc))

        consensus.build_consensus(self.dataset, consensus.available_participants(self.dataset))

        doc = json.loads(tag_values.tags_path(consensus.consensus_dir(self.dataset)).read_text())
        self.assertEqual(doc["images"]["a.jpg"]["boxes"],
                         [{"row": 0, "class_id": 0, "tags": {"occluded": ["heavy"]}}])

    def test_source_labels_take_part_and_promote_replaces_them(self):
        self._labels(self.src / "labels", "a.jpg", "0 0.2 0.3 0.2 0.4")
        (self.src / "labels" / "a.jpg.txt").write_text("1000 1000\n1 0.5 0.5 0.1 0.1\n")
        self._labels(self.target / "alice", "a.jpg", "0 0.2 0.3 0.2 0.4")
        participants = consensus.available_participants(self.dataset)
        self.assertEqual(participants[0]["name"], consensus.SOURCE_LABELS)

        consensus.build_consensus(self.dataset, participants)
        datasets_svc.promote_label_dir(self.dataset, consensus.consensus_dir(self.dataset), "consensus")

        # The legacy-named file would otherwise shadow the promoted one.
        self.assertFalse((self.src / "labels" / "a.jpg.txt").exists())
        found = datasets_svc.find_label_file(self.src / "labels", "a.jpg")
        self.assertEqual(found.name, "a.txt")

    def test_admin_action_queues_and_report_renders(self):
        from unittest import mock

        self._labels(self.target / "alice", "a.jpg", "0 0.2 0.3 0.2 0.4")
        self._labels(self.target / "bob", "a.jpg")
        user = get_user_model().objects.create_superuser("admin", "a@x.y", "pw")
        self.client.force_login(user)
        changelist = reverse("admin:fleet_dataset_changelist")

        page = self.client.post(changelist, {"action": "build_consensus",
                                             "_selected_action": [self.dataset.pk]})
        self.assertContains(page, "alice")

        class Inline:
            def enqueue(self, func, *args, job_timeout=None):
                return func(*args)

        with mock.patch("fleet.admin._queue", return_value=Inline()):
            response = self.client.post(changelist, {
                "action": "build_consensus", "_selected_action": [self.dataset.pk],
                "apply": "1", "participant": ["alice", "bob"], "iou_threshold": "0.5"})
        report_url = reverse("admin:fleet_dataset_consensus", args=[self.dataset.pk])
        self.assertRedirects(response, report_url, fetch_redirect_response=False)

        report = self.client.get(report_url)
        self.assertContains(report, "Contested images (1)")
        self.assertContains(report, "Promote consensus to source labels")
