"""Camera-style degradation ("export") of synthetic frames.

The ML team trains on low-bitrate HEVC 720p footage. A clean 2048 px render teaches
the detector that "a clean image means a weapon" (run 50 scored below run 48 after a
clean delivery), so frames bound for training go through a real codec first:

    downscale to the profile's height  →  encode a short HEVC clip at 1–3 Mbit/s
    (light temporal sensor noise so the encoder keeps working, as on a live camera)
    →  decode one frame from the middle of the stream

The result is still one image per frame, now with real codec damage: blocking,
smeared edges, lost fine detail. YOLO boxes are normalized, so they stay valid.

A profile is a preset name or a dict; ``height`` and ``bitrate_kbps`` may be a
range or a list, and each frame draws its own value from a seed derived from the
frame, so a re-run degrades the same frame the same way.
"""

from __future__ import annotations

import hashlib
import random
import subprocess
import tempfile
from pathlib import Path

PRESETS: dict[str, dict] = {
    "cctv_720p": {"height": 720, "codec": "hevc", "bitrate_kbps": [1000, 3000], "fps": 25, "frames": 13,
                  "noise": 3},
    "cctv_1080p": {"height": 1080, "codec": "hevc", "bitrate_kbps": [1500, 3000], "fps": 25, "frames": 13,
                   "noise": 3},
    "cctv_mixed": {"height": [720, 1080], "codec": "hevc", "bitrate_kbps": [1000, 3000], "fps": 25,
                   "frames": 13, "noise": 3},
}
DEFAULT = "cctv_720p"
CODECS = {"hevc": "libx265", "h264": "libx264"}
TIMEOUT_S = 120


class ExportError(ValueError):
    pass


def _range(value, name: str, lo: float, hi: float) -> list:
    vals = value if isinstance(value, (list, tuple)) else [value]
    try:
        vals = [float(v) for v in vals]
    except (TypeError, ValueError):
        raise ExportError(f"export {name}: numbers only")
    if not vals or any(not lo <= v <= hi for v in vals):
        raise ExportError(f"export {name}: each value must be within {lo:g}–{hi:g}")
    return vals


def resolve(profile) -> dict | None:
    """A validated profile dict, or None for "no export"."""
    if profile in (None, "", False, "none"):
        return None
    if profile is True:
        profile = DEFAULT
    if isinstance(profile, str):
        if profile not in PRESETS:
            raise ExportError(f"Unknown export preset {profile!r}; one of {', '.join(PRESETS)}.")
        return {"preset": profile, **PRESETS[profile]}
    if not isinstance(profile, dict):
        raise ExportError("export must be a preset name or an object")
    base = PRESETS.get(profile.get("preset") or DEFAULT)
    if base is None:
        raise ExportError(f"Unknown export preset {profile.get('preset')!r}.")
    p = {"preset": profile.get("preset") or DEFAULT, **base,
         **{k: v for k, v in profile.items() if k != "preset" and v is not None}}
    if p["codec"] not in CODECS:
        raise ExportError(f"export codec: one of {', '.join(CODECS)}")
    _range(p["height"], "height", 144, 2160)
    _range(p["bitrate_kbps"], "bitrate_kbps", 100, 50000)
    _range(p["fps"], "fps", 1, 60)
    _range(p["frames"], "frames", 3, 120)
    _range(p["noise"], "noise", 0, 40)
    return p


def concrete(profile: dict, key: str) -> dict:
    """The exact settings for one frame: lists are a choice, [lo, hi] pairs of bitrate a range."""
    rnd = random.Random(int(hashlib.sha256(f"{key}".encode()).hexdigest()[:16], 16))
    h = profile["height"]
    height = int(rnd.choice(h) if isinstance(h, (list, tuple)) else h)
    b = profile["bitrate_kbps"]
    if isinstance(b, (list, tuple)):
        kbps = int(rnd.uniform(float(b[0]), float(b[-1]))) if len(b) == 2 else int(rnd.choice(b))
    else:
        kbps = int(b)
    return {"height": height, "bitrate_kbps": kbps, "codec": profile["codec"], "fps": int(profile["fps"]),
            "frames": int(profile["frames"]), "noise": float(profile["noise"]), "preset": profile.get("preset")}


def image_size(path: Path) -> tuple[int, int]:
    proc = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height", "-of", "csv=p=0", str(path)], capture_output=True, timeout=30)
    try:
        w, h = proc.stdout.decode().strip().split(",")[:2]
        return int(w), int(h)
    except ValueError:
        raise ExportError(f"{path.name}: cannot read the image size")


def degrade(src: Path, dest: Path, settings: dict) -> tuple[int, int]:
    """Write ``src`` degraded with ``settings`` (from :func:`concrete`) to ``dest``. Returns (w, h).

    ``dest`` keeps its own format: a ``.png`` stays lossless, a ``.jpg`` is written at
    high quality so the codec damage, not the JPEG step, is what shows."""
    kbps, fps, frames = settings["bitrate_kbps"], settings["fps"], settings["frames"]
    filters = [f"scale=-2:'min({settings['height']},ih)':flags=area"]
    if settings["noise"] > 0:
        filters.append(f"noise=alls={settings['noise']:g}:allf=t")
    filters.append("format=yuv420p")
    codec = CODECS[settings["codec"]]
    quiet = ["-x265-params", "log-level=error"] if codec == "libx265" else []
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.mp4"
        ext = dest.suffix.lower() if dest.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp") else ".png"
        frame = Path(tmp) / f"frame{ext}"
        quality = ["-q:v", "2"] if ext in (".jpg", ".jpeg") else []
        cmds = [
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-loop", "1", "-framerate", str(fps), "-i", str(src),
             "-frames:v", str(frames), "-vf", ",".join(filters), "-c:v", codec, "-preset", "fast",
             "-b:v", f"{kbps}k", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps * 2}k", "-g", str(fps * 2),
             *quiet, str(clip)],
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(clip),
             "-vf", f"select=eq(n\\,{frames // 2})", "-fps_mode", "passthrough", "-frames:v", "1", *quality, str(frame)],
        ]
        for cmd in cmds:
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired:
                raise ExportError(f"ffmpeg timed out on {src.name}")
            if proc.returncode != 0:
                raise ExportError(f"ffmpeg failed on {src.name}: {proc.stderr.decode(errors='replace')[-400:]}")
        if not frame.is_file():
            raise ExportError(f"ffmpeg wrote no frame for {src.name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(f".{dest.name}.part")
        part.write_bytes(frame.read_bytes())
        part.replace(dest)
    return image_size(dest)
