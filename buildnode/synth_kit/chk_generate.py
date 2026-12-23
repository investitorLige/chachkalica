"""Template: a generation launched from Chackalica. Copy it, fill in generate_image().

chk_runner.py runs this with ``--params <params.json>``. Chackalica has already
expanded the prompt template into one entry per image (``job["frames"]``), each
with its own prompt, negative prompt, seed and attributes, so this script only
has to turn each entry into a picture and record it. The images go into
``job["run_dir"]``, which is a new folder in the delivery folder.

The frames are written **unscored**. Score them afterwards from Chackalica
(Synthetic → Score), as many times and with as many detectors as you like.

What ``job`` holds (see docs/synthetic-runs.md, "Launching from Chackalica"):

    job["folder"], job["run_dir"], job["job_id"]
    job["run"]        {"title", "summary", "scenario", "round", "tags", "parent"}
    job["generator"]  {"model", "lora", "lora_scale", "steps", "cfg", "width", "height",
                       "seed", "sampler", ...}
    job["prompt"]     {"template", "negative", "attributes": {name: [values]}, "mode", ...}
    job["frames"]     [{"id", "prompt", "negative_prompt", "seed", "attrs": {...}}, ...]
    job["extra"]      anything typed into the form's "extra params" box

Test the whole loop before wiring in the model: ``CHK_FAKE=1`` makes grey
placeholder PNGs instead of calling generate_image().
"""

from __future__ import annotations

import os
import struct
import sys
import zlib
from pathlib import Path

from chk_synth import RunWriter, load_job, progress


def generate_image(prompt: str, negative_prompt: str, seed: int, out: Path, gen: dict, extra: dict) -> None:
    """Render one image to ``out`` (PNG). Replace this with the Z-Image Turbo call.

    ``gen`` is job["generator"]: model, lora, lora_scale, steps, cfg, width, height...
    For example, with a pipeline loaded once at the top of main():

        image = PIPE(prompt=prompt, negative_prompt=negative_prompt or None,
                     num_inference_steps=gen["steps"], guidance_scale=gen["cfg"],
                     width=gen["width"], height=gen["height"],
                     generator=torch.Generator("cuda").manual_seed(seed)).images[0]
        image.save(out)
    """
    raise NotImplementedError("fill in generate_image() in chk_generate.py (or set CHK_FAKE=1 to test)")


def _fake_png(out: Path, width: int, height: int, seed: int) -> None:
    """A flat grey PNG, standard library only: for testing the pipeline end to end."""
    w, h = max(8, width // 8), max(8, height // 8)
    shade = 64 + seed % 128
    raw = b"".join(b"\x00" + bytes([shade, shade, shade]) * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    out.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def main() -> int:
    job = load_job()
    gen = job.get("generator") or {}
    extra = job.get("extra") or {}
    frames = job.get("frames") or []
    fake = os.environ.get("CHK_FAKE") == "1"
    images = Path(job["run_dir"]) / "images"
    images.mkdir(parents=True, exist_ok=True)
    print(f"generating {len(frames)} frame(s) into {job['run_dir']}" + (" (FAKE)" if fake else ""), flush=True)

    # Load the model here, once, before the loop.

    with RunWriter.from_job(job) as run:
        for i, f in enumerate(frames):
            rel = f"images/{f['id']}.png"
            try:
                if fake:
                    _fake_png(Path(job["run_dir"]) / rel, int(gen.get("width") or 1024), int(gen.get("height") or 576), int(f["seed"]))
                else:
                    generate_image(f["prompt"], f.get("negative_prompt", ""), int(f["seed"]),
                                   Path(job["run_dir"]) / rel, gen, extra)
                run.frame(file=rel, id=f["id"], attrs=f.get("attrs") or {}, prompt=f["prompt"],
                          negative_prompt=f.get("negative_prompt", ""), seed=f["seed"],
                          width=gen.get("width"), height=gen.get("height"))
            except NotImplementedError:
                raise
            except Exception as exc:  # one bad frame must not lose the batch
                print(f"{f['id']}: {exc}", file=sys.stderr, flush=True)
                run.frame(file=rel, id=f["id"], attrs=f.get("attrs") or {}, prompt=f["prompt"],
                          seed=f["seed"], failed=True, error=str(exc)[:500])
            progress(i + 1, len(frames), f["id"])
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
