"""Browser-playable H.264 copies of clips a browser cannot decode (videos.services.playback)."""

from django.core.management.base import BaseCommand

from videos.models import Video
from videos.services import playback


class Command(BaseCommand):
    help = "Write H.264 playback copies for videos whose codec a browser cannot play."

    def add_arguments(self, parser):
        parser.add_argument("--filename-prefix", default="",
                            help="Only videos whose file is under this path.")
        parser.add_argument("--limit", type=int, default=0, help="Stop after this many.")

    def handle(self, *args, **opts):
        videos = Video.objects.filter(filename__startswith=opts["filename_prefix"]).order_by("pk")
        counts: dict[str, int] = {}
        done = 0
        for video in videos:
            try:
                result = playback.make_copy(video)
            except (RuntimeError, OSError) as exc:
                self.stderr.write(str(exc))
                result = "failed"
            counts[result] = counts.get(result, 0) + 1
            if result == "made":
                done += 1
                if done % 25 == 0:
                    self.stdout.write(f"  {done} made")
                if opts["limit"] and done >= opts["limit"]:
                    break
        self.stdout.write(self.style.SUCCESS(f"{counts}"))
