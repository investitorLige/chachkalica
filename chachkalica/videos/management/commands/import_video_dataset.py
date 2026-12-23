"""Import a folder of labelled clips as a video test set (videos.services.video_import)."""

from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from fleet.services.paths import source_root
from videos.services import video_import


def _pairs(items, flag) -> dict:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise CommandError(f"{flag} wants NAME=VALUE, got {item!r}.")
        out[key] = value
    return out


class Command(BaseCommand):
    help = ("Import <class folder>/<clip>/{video.mp4,label.json} clips as Videos, their "
            "COCO boxes as ground truth, and one video test set.")

    def add_arguments(self, parser):
        parser.add_argument(
            "source", help="Folder name under the dataset source root, or a path.")
        parser.add_argument("--test-set", help="Test set name (default: the folder name).")
        parser.add_argument(
            "--gt-name", help="Name the labels appear under (default: the folder name).")
        parser.add_argument(
            "--folder", action="append", default=[], metavar="CATEGORY=FOLDER",
            help="Put a class folder's clips in this Videos-tab folder (repeatable), "
                 "e.g. Handgun=pistol.")
        parser.add_argument(
            "--as-class", help="Label every box this class (e.g. gun) instead of its category.")
        parser.add_argument(
            "--tag", help="Keep each box's original category as this per-box tag.")
        parser.add_argument(
            "--tag-value", action="append", default=[], metavar="CATEGORY=VALUE",
            help="Rename a category's tag value (repeatable), e.g. Machine_Gun=rifle.")

    def handle(self, *args, **opts):
        source = Path(opts["source"])
        if not source.is_absolute() and not source.is_dir():
            source = source_root() / source
        tag_values = _pairs(opts["tag_value"], "--tag-value")
        folder_names = _pairs(opts["folder"], "--folder")
        if tag_values and not opts.get("tag"):
            raise CommandError("--tag-value needs --tag.")
        try:
            summary = video_import.import_source(
                source, test_set_name=opts.get("test_set"), gt_name=opts.get("gt_name"),
                as_class=opts.get("as_class"), tag_name=opts.get("tag"),
                tag_values=tag_values, folder_names=folder_names, log=self.stdout.write)
        except ValueError as exc:
            raise CommandError(str(exc)) from exc

        out = self.stdout.write
        out(self.style.SUCCESS(
            f"{summary['clips']} clip(s) into test set {summary['test_set']!r} "
            f"(#{summary['test_set_id']}{', new' if summary['test_set_created'] else ''}): "
            f"{summary['labelled']} labelled, {summary['negative']} negative."))
        out(f"  files: {summary['files']}; moved from an older layout: {summary['moved']}")
        out(f"  classes: {', '.join(summary['classes']) or '—'}; {summary['tracks']} "
            f"track(s), {summary['boxes']} box(es); ground truth "
            f"\"labels by {summary['gt_name']}\"")
        for key, title in (("alternate_labels", "labels read from a non-standard file"),
                           ("skipped_labels", "labels skipped (frame count mismatch)"),
                           ("unlabelled", "no labels, not negative — no ground truth")):
            if summary[key]:
                out(self.style.WARNING(f"  {title}: {len(summary[key])}"))
                for line in summary[key]:
                    out(f"    {line}")
