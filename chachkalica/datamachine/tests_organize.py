import importlib.util
import os
import tempfile
from pathlib import Path

from django.test import SimpleTestCase

from datamachine import organize

_spec = importlib.util.spec_from_file_location("organize_script", organize.SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


class OrganizeScriptTests(SimpleTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(os.path.realpath(tmp.name)) / "chk"
        self.put("source/a/x.txt", "a")
        self.put("videos/v.mp4", "v")

    def put(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run_job(self, **job):
        return script.main(str(self.root), job)

    MOVES = [["source/a", "projects/gun/datasets/a"], ["videos/v.mp4", "projects/gun/videos/v.mp4"]]

    def text(self, rel):
        return (self.root / rel).read_text()

    def test_files_and_keeps_old_names(self):
        self.assertEqual(self.run_job(moves=self.MOVES)["moved"], 2)
        self.assertTrue((self.root / "source/a").is_symlink())
        self.assertFalse(os.path.isabs(os.readlink(self.root / "source/a")))
        self.assertFalse((self.root / "projects/gun/datasets/a").is_symlink())
        self.assertEqual((self.text("source/a/x.txt"), self.text("videos/v.mp4")), ("a", "v"))
        self.assertEqual(self.run_job(moves=self.MOVES)["moved"], 0)

    def test_undo_restores_the_old_tree(self):
        self.run_job(moves=self.MOVES)
        self.assertEqual(self.run_job(undo=True)["problems"], [])
        self.assertFalse((self.root / "source/a").is_symlink())
        self.assertEqual(self.text("videos/v.mp4"), "v")
        self.assertFalse((self.root / "projects/gun/datasets").exists())

    def test_changed_project(self):
        self.run_job(moves=self.MOVES)
        self.run_job(moves=[["source/a", "shared/datasets/a"], self.MOVES[1]])
        self.assertEqual(self.text("shared/datasets/a/x.txt"), "a")
        self.assertEqual(self.text("source/a/x.txt"), "a")
        self.assertFalse((self.root / "projects/gun/datasets").exists())

    def test_release_then_rename_takes_the_real_folder(self):
        self.run_job(moves=self.MOVES)
        self.run_job(put_back=["source/a"])
        self.assertFalse((self.root / "source/a").is_symlink())
        self.assertTrue((self.root / "videos/v.mp4").is_symlink())

    def test_deleted_through_the_link(self):
        self.run_job(moves=self.MOVES)
        (self.root / "videos/v.mp4").unlink()       # only the link goes
        (self.root / "source/a/x.txt").unlink()     # emptied, folder could not be removed
        self.assertEqual(self.run_job(moves=[])["gone"], 2)
        self.assertEqual([p.read_text() for p in (self.root / "archive/deleted").rglob("*.mp4")], ["v"])
        self.assertFalse(os.path.lexists(self.root / "source/a"))

    def test_rewritten_file_replaces_the_old_one(self):
        self.run_job(moves=self.MOVES)
        (self.root / "videos/v.mp4").unlink()
        self.put("videos/v.mp4", "new")
        self.run_job(moves=self.MOVES)
        self.assertEqual(self.text("projects/gun/videos/v.mp4"), "new")
        self.assertTrue((self.root / "videos/v.mp4").is_symlink())

    def test_never_overwrites_and_never_leaves_the_root(self):
        self.put("projects/gun/datasets/a/other", "theirs")
        self.assertEqual(len(self.run_job(moves=self.MOVES[:1])["problems"]), 1)
        self.assertEqual(self.text("source/a/x.txt"), "a")
        self.assertEqual(len(self.run_job(moves=[["source/a", "../../out"]])["problems"]), 1)

    def test_recent_items_wait_and_unused_ones_are_archived(self):
        self.put("source/old/f", "o")
        out = self.run_job(moves=self.MOVES, settle=900, archive=["source/old"])
        self.assertEqual((len(out["waiting"]), out["archived"]), (2, ["source/old"]))
        self.assertEqual(self.text("archive/unused/source/old/f"), "o")
