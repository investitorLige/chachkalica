"""Browser-playable copies of clips in a codec browsers cannot decode."""

from unittest import mock

from django.contrib.auth import get_user_model
from django.test import override_settings
from django.urls import reverse

from videos import jobs
from videos.models import Video
from videos.services import playback
from videos.tests_video_eval import VideoEvalBase


class PlaybackCopyTests(VideoEvalBase):
    def test_copy_is_h264_frame_for_frame_and_is_what_players_get(self):
        clip = self._video("clip")   # MJPG: no browser plays it
        self.assertTrue(playback.needs_copy(clip))
        self.assertEqual(playback.stream_path(clip), clip.path())
        self.assertEqual(playback.make_copy(clip), "made")
        self.assertEqual(playback._probe(playback.playback_path(clip)), ("h264", 12))
        self.assertEqual(playback.stream_path(clip), playback.playback_path(clip))
        self.assertEqual(playback.make_copy(clip), "kept")

        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        resp = self.client.get(reverse("admin:videos_video_stream"), {"video": clip.pk})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp["Content-Type"], "video/mp4")

        clip.delete()
        self.assertFalse(playback.playback_path(clip).exists())


def _write_h264(path, frames=40):
    import subprocess

    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=size=160x120:rate=10", "-frames:v", str(frames),
                    "-c:v", "libx264", "-g", "5", "-pix_fmt", "yuv420p", str(path)], check=True)


def _corrupt_nal_lengths(path, which=(15, 16, 25)):
    """Overwrite some NAL length prefixes in ``mdat``, the way the drone set's
    clips are broken ("Invalid NAL unit size")."""
    import struct

    data = bytearray(path.read_bytes())
    offset, index = data.index(b"mdat") + 4, 0
    while offset < len(data) - 4:
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        if length == 0 or offset + 4 + length > len(data):
            break
        if index in which:
            data[offset:offset + 4] = b"\x7f\xff\xff\xff"
        offset += 4 + length
        index += 1
    path.write_bytes(bytes(data))


class CorruptClipTests(VideoEvalBase):
    def _h264(self, name):
        _write_h264(self.root / f"{name}.mp4")
        return Video.objects.create(name=name, filename=f"{name}.mp4", status=Video.READY)

    def test_clean_h264_plays_as_it_is(self):
        clip = self._h264("clean")
        self.assertEqual(playback.decode_errors(clip.path()), 0)
        self.assertFalse(playback.needs_copy(clip))
        self.assertEqual(playback.make_copy(clip), "playable")

    def test_corrupt_h264_gets_a_copy_with_the_same_frame_numbers(self):
        clip = self._h264("broken")
        _corrupt_nal_lengths(clip.path())
        self.assertGreater(playback.decode_errors(clip.path()), 0)
        self.assertTrue(playback.needs_copy(clip))

        self.assertEqual(playback.make_copy(clip), "made")
        copy = playback.playback_path(clip)
        self.assertEqual(playback._probe(copy), ("h264", 40))
        self.assertEqual(playback.decode_errors(copy), 0)
        self.assertEqual(playback.stream_path(clip), copy)


class AutoPlaybackCopyTests(VideoEvalBase):
    def test_a_new_clip_queues_a_copy_check_once(self):
        queue = mock.Mock()
        with mock.patch("django_rq.get_queue", return_value=queue), \
                self.captureOnCommitCallbacks(execute=True):
            clip = self._video("clip")
        queue.enqueue.assert_called_once_with(
            jobs.make_playback_copies, [clip.pk], job_timeout=3600)

        queue.reset_mock()
        with mock.patch("django_rq.get_queue", return_value=queue), \
                self.captureOnCommitCallbacks(execute=True):
            clip.incidents_marked = True
            clip.save()
        queue.enqueue.assert_not_called()

    @override_settings(VIDEOS_AUTO_PLAYBACK_COPY=False)
    def test_switched_off(self):
        queue = mock.Mock()
        with mock.patch("django_rq.get_queue", return_value=queue), \
                self.captureOnCommitCallbacks(execute=True):
            self._video("clip")
        queue.enqueue.assert_not_called()
