"""A demo run in the delivery format: the "one hundred aimed frames" batch.

Scene, cast, weapon, hand height, detector score and target height are the
sample numbers for delivery/07.12.2026_aimed_100. The **boxes are
made up** (the report did not carry them), seeded so they are the same on every
call, and the images are placeholders. For tests and for looking at the console
without the generation box; never migrate it into a real dataset.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

WEAPONS = {"S": "semi-automatic pistol", "P": "small pistol", "R": "revolver"}
POSES = {
    "face": "hands at the face", "forehead": "hands at the forehead", "chin": "hands at the chin",
    "shoulders": "hands level with the shoulders", "chest": "hands at the chest",
    "hip": "hands at hip height", "waist": "hands low at the waist",
    "thighs": "hands low at the thighs", "down": "arms almost straight down",
}
LOWERED = {"hip", "waist", "thighs", "down"}
SCENES = {"co": "school corridor", "lo": "school lobby", "cl": "classroom", "ya": "schoolyard",
          "ga": "gate", "st": "street", "ma": "market", "sh": "shop"}

# id scene people weapon pose score target-height%
ROWS = """
001 co 4 S face .807 57|002 lo 4 S waist .747 57|003 cl 2 P forehead .731 57|004 ya 4 R thighs 0 50
005 ga 4 S face .867 50|006 st 4 S down .657 66|007 ma 4 S down .791 58|008 sh 4 P hip .675 54
009 co 4 S forehead .785 58|010 lo 2 R hip .646 54|011 cl 4 R forehead .752 57|012 ya 2 R down .678 50
013 ga 3 S down .740 65|014 st 3 P waist .758 54|015 ma 2 S waist .849 54|016 sh 3 R chin .837 48
017 co 4 R hip .747 53|018 lo 4 R face .587 55|019 cl 2 P waist .778 55|020 ya 3 R waist 0 44
021 ga 4 P hip .700 55|022 st 4 R thighs .721 59|023 ma 3 R thighs .846 51|024 sh 3 P face .747 52
025 co 4 S hip .760 56|026 lo 3 S down .785 57|027 cl 3 P shoulders 0 56|028 ya 3 P down 0 46
029 ga 3 S thighs .718 60|030 st 2 S hip .723 58|031 ma 3 S hip .835 59|032 sh 3 P chest .714 54
033 co 2 R face .686 58|034 lo 2 P chest .634 48|035 cl 4 R shoulders .768 57|036 ya 2 R down 0 56
037 ga 3 P face .798 52|038 st 4 R waist .854 47|039 ma 3 P forehead .683 53|040 sh 4 R chest .658 54
041 co 3 P down .704 55|042 lo 4 R shoulders .625 49|043 cl 3 S shoulders .745 47|044 ya 3 S chin .688 53
045 ga 3 R hip .738 53|046 st 2 R chin .580 54|047 ma 3 P chin .739 42|048 sh 3 S down .697 61
049 co 2 S hip .797 57|050 lo 2 P thighs .604 44|051 cl 3 P chest .639 57|052 ya 3 S hip .803 55
053 ga 2 P chest .538 52|054 st 4 P forehead 0 44|055 ma 4 S face .885 64|056 sh 4 S shoulders .730 56
057 co 4 R waist .587 59|058 lo 2 S face .838 57|059 cl 4 P waist .634 52|060 ya 3 R hip .651 49
061 ga 3 S thighs .734 51|062 st 3 P chest 0 46|063 ma 3 R chin .648 48|064 sh 4 S forehead .784 52
065 co 3 P down .520 52|066 lo 2 P thighs 0 50|067 cl 3 R waist 0 46|068 ya 4 S thighs .740 54
069 ga 2 P hip 0 53|070 st 2 S shoulders .876 56|071 ma 3 R thighs .889 48|072 sh 3 P hip .633 55
073 co 3 P forehead .691 55|074 lo 2 P waist .704 51|075 cl 3 R chest 0 47|076 ya 2 S shoulders .791 57
077 ga 2 S face .883 56|078 st 3 R chest .796 54|079 ma 3 P face 0 56|080 sh 3 P down .518 52
081 co 2 R forehead .760 46|082 lo 3 P hip .710 48|083 cl 2 R forehead .701 58|084 ya 4 R chest .691 53
085 ga 4 P forehead 0 55|086 st 4 R hip .808 56|087 ma 2 R chest .821 48|088 sh 4 P waist .588 55
089 co 4 R chin .807 58|090 lo 3 S down 0 54|091 cl 3 P face .762 54|092 ya 3 S waist .813 60
093 ga 4 R down .596 50|094 st 2 P waist 0 53|095 ma 4 R hip .862 48|096 sh 3 P forehead .700 51
097 co 2 R face .650 55|098 lo 3 S forehead .703 59|099 cl 3 R forehead .718 52|100 ya 3 R shoulders .611 46
"""

W, H = 2048, 1168

RUN = {
    "schema": "chk.synth/1",
    "title": "One hundred aimed frames",
    "created": "2026-12-07T16:40:00+01:00",
    "summary": "The round 8 recipe across all eight spaces: a handgun held on the body centre "
               "line, barrel end-on into the lens, seen from the corner-mounted angle copied out "
               "of the batch you approved. Nine hand heights — five at chest level and above, "
               "four lowered towards the waist and thighs.",
    "notes": "A handgun seen end-on from above is a shape it has not learnt. That was the point "
             "of the scenario, and the numbers now say so rather than the eye.",
    "scenario": "aimed",
    "round": 8,
    "tags": ["handgun", "end-on", "corner camera"],
    "generator": {"model": "z_image_turbo_nvfp4", "label": "Z-Image Turbo", "lora": None,
                  "steps": 8, "cfg": 1.0, "width": W, "height": H, "seed": 20261207},
    "detector": {"name": "detector_a", "weights": "your weights", "script": "detector_a.py",
                 "threshold": 0.35, "classes": ["gun"]},
    "thresholds": {"known": 0.85},
    "band": {"metric": "target_height_pct", "min": 20, "max": 45, "label": "target height", "unit": "%"},
    "dimensions": ["weapon", "aim", "scene", "pose", "people"],
    "cast": {"shooters": 10, "passers_by": 14, "people_per_frame": "2–4", "armed_per_frame": 1,
             "handguns": 3, "hand_heights": 9},
    "source": {"script": "scripts/generate.py", "folder": "07.12.2026_aimed_100",
               "host": "192.0.2.34", "size_mb": 368},
    "links": [],
    "timing": {"duration_s": 3264, "failures": 0},
}


def frames() -> list[dict]:
    rnd = random.Random(20261207)
    out = []
    for cell in ROWS.replace("\n", "|").split("|"):
        if not cell.strip():
            continue
        fid, scene, people, weapon, pose, score, height = cell.split()
        score = float(score)
        # Made-up box: a small pistol reads smaller; lowered hands sit lower in the frame.
        width_pct = {"P": rnd.uniform(1.6, 3.6), "R": rnd.uniform(2.4, 5.0), "S": rnd.uniform(3.0, 6.5)}[weapon]
        bw = W * width_pct / 100
        bh = bw * rnd.uniform(0.6, 0.9)
        cx = W * rnd.uniform(0.35, 0.65)
        cy = H * (rnd.uniform(0.55, 0.75) if pose in LOWERED else rnd.uniform(0.3, 0.5))
        box = [round(cx - bw / 2, 1), round(cy - bh / 2, 1), round(cx + bw / 2, 1), round(cy + bh / 2, 1)]
        out.append({
            "id": f"up_{fid}",
            "file": f"images/up_{fid}.png",
            "attrs": {"scene": SCENES[scene], "people": int(people), "weapon": WEAPONS[weapon],
                      "pose": POSES[pose], "aim": "lowered" if pose in LOWERED else "raised"},
            "metrics": {"target_height_pct": int(height)},
            "detections": [{"cls": "gun", "conf": score, "box": box}] if score else [],
            "prompt": f"{SCENES[scene]}, {people} people, {WEAPONS[weapon]} aimed into the lens",
            "seed": 20261207 + int(fid),
            "_box": box,
        })
    return out


def manifest_texts() -> tuple[str, str]:
    lines = [json.dumps({k: v for k, v in f.items() if not k.startswith("_")}) for f in frames()]
    return json.dumps(RUN, indent=2), "\n".join(lines) + "\n"


def _png(w: int, h: int, box) -> bytes:
    """A grey placeholder with the box outlined in fluoro. Standard library only."""
    import struct
    import zlib

    x1, y1, x2, y2 = box
    bg, fg = b"\x3a\x3e\x42", b"\xd6\xff\x00"
    rows = []
    for y in range(h):
        row = bytearray(bg * w)
        if y1 <= y <= y2:
            for x in (range(max(0, x1), min(w, x2 + 1)) if y in (y1, y1 + 1, y2 - 1, y2) else (x1, x1 + 1, x2 - 1, x2)):
                if 0 <= x < w:
                    row[3 * x:3 * x + 3] = fg
        rows.append(b"\x00" + bytes(row))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b""))


def write(folder: Path, *, images: bool = True) -> Path:
    """Write the demo run (manifest + placeholder images, 512 px wide) into ``folder``."""
    folder = Path(folder)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    run_text, frames_text = manifest_texts()
    (folder / "frames.jsonl").write_text(frames_text, encoding="utf-8")
    (folder / "run.json").write_text(run_text, encoding="utf-8")
    if images:
        k = 512 / W
        for f in frames():
            x1, y1, x2, y2 = (round(v * k) for v in f["_box"])
            (folder / f["file"]).write_bytes(_png(512, round(H * k), (x1, y1, x2, y2)))
    return folder
