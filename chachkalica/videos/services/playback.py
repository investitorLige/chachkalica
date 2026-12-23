"""Browser-playable copies of clips a browser cannot decode.

Some sets ship MPEG-4 Part 2 (``FMP4`` / ``mp4v``) in an ``.mp4``: OpenCV and
every model read it fine, but no browser plays it ("No video with supported
format and MIME type found"). Re-encoding the file in place would change
the pixels an eval scores, so the original stays the one evals, frame
extraction and inference read (:meth:`Video.path`). Next to it goes an H.264
copy at ``<videos root>/playback/<filename>``. Every player streams that copy
when it exists: the Videos tab player, the alerts page, the incident editor
and Label Studio.

A clip in a browser codec can still be unplayable: some recordings (the drone
set, NVR exports) carry corrupt access units ("Invalid NAL unit size"). ffmpeg
and OpenCV skip them; Chrome stops with ``PIPELINE_ERROR_DECODE`` the moment
playback reaches one. Those clips get a copy too. Their copy is written at a
constant frame rate from timestamp zero, so each frame that could not be decoded
is filled with the one before it and the frame count, and therefore every frame
number, stays the same as the original's.

Otherwise the copy keeps every frame and its timestamp
(``-fps_mode passthrough``), so a time in the player is the same frame in the
original. A copy whose frame count
comes out different is deleted, not served.

Encoding is CPU-heavy, so ffmpeg runs off logical CPUs 4–7 (unstable on this
host) and with a capped thread count.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from fleet.services.paths import videos_root

#: FourCCs a browser's <video> can decode (Chrome and Firefox: H.264, VP8/9,
#: AV1; HEVC only on some platforms, so it is left alone, as it always was).
BROWSER_CODECS = {"avc1", "h264", "x264", "vp80", "vp90", "vp08", "vp09", "av01", "hevc",
                  "hev1", "hvc1"}
THREADS = 4
CPUS = "0-3,8-31"
CRF = 18


def playback_dir() -> Path:
    return videos_root() / "playback"


def playback_path(video) -> Path:
    return playback_dir() / Path(video.filename).with_suffix(".mp4")


def stream_path(video) -> Path:
    """What a browser should be served for ``video``."""
    copy = playback_path(video) if video.filename else None
    return copy if copy is not None and copy.is_file() else video.path()


def _probe(path: Path) -> tuple[str, int]:
    """``(fourcc, frame count)`` as OpenCV reads ``path``."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        code = int(capture.get(cv2.CAP_PROP_FOURCC))
        fourcc = code.to_bytes(4, "little").decode("ascii", "replace").strip().lower()
        return fourcc, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        capture.release()


def decode_errors(path: Path) -> int:
    """How many errors ffmpeg reports decoding every frame of ``path``'s video
    (0 for a clean file)."""
    command = ["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path),
               "-map", "0:v:0", "-f", "null", "-"]
    if shutil.which("taskset"):
        command = ["taskset", "-c", CPUS, *command]
    result = subprocess.run(command, capture_output=True, text=True)
    errors = sum(1 for line in result.stderr.splitlines() if line.strip())
    return errors or (1 if result.returncode != 0 else 0)


def _frame_rate(path: Path) -> str | None:
    """The stream's frame rate (``"60/1"``) when it is constant, else ``None``."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate,avg_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    rates = [r for r in result.stdout.strip().split(",") if r]
    if len(rates) != 2 or rates[0] != rates[1] or rates[0] in ("0/0", "0/1"):
        return None
    return rates[0]


def needs_copy(video) -> bool:
    if not video.exists():
        return False
    return _probe(video.path())[0] not in BROWSER_CODECS or decode_errors(video.path()) > 0


def make_copy(video, *, force: bool = False) -> str:
    """Write ``video``'s H.264 copy; ``"made"``, ``"kept"`` (already there),
    ``"playable"`` (the original plays as it is) or raises ``RuntimeError``."""
    target = playback_path(video)
    if target.is_file() and not force:
        return "kept"
    source = video.path()
    fourcc, frames = _probe(source)
    corrupt = decode_errors(source) > 0
    if fourcc in BROWSER_CODECS and not corrupt and not force:
        return "playable"

    if corrupt:
        rate = _frame_rate(source)
        if rate is None or not frames:
            raise RuntimeError(f"{video.name}: corrupt frames in a variable-frame-rate clip; "
                               "no copy, since the gaps could not be filled frame for frame.")
        # Timestamps from zero at a constant rate: a frame that would not decode is
        # filled with the one before it, so frame N of the copy is frame N of the original.
        # A lost last frame is cloned too, then the count is capped at the original's.
        timing = ["-vf", f"setpts=PTS-STARTPTS,fps={rate},tpad=stop_mode=clone:stop=8",
                  "-frames:v", str(frames)]
    else:
        timing = ["-fps_mode", "passthrough"]

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + ".part.mp4")
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a?", *timing,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF), "-pix_fmt", "yuv420p",
        "-threads", str(THREADS), "-c:a", "aac", "-movflags", "+faststart", str(tmp),
    ]
    if shutil.which("taskset"):
        command = ["taskset", "-c", CPUS, *command]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed for {video.name}: {result.stderr.strip()[-500:]}")
    copied = _probe(tmp)[1]
    if copied != frames:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{video.name}: copy has {copied} frames, original {frames}; "
                           "not served, so the player and the labels stay in step.")
    tmp.replace(target)
    return "made"


def remove_copy(video) -> None:
    if video.filename:
        playback_path(video).unlink(missing_ok=True)
