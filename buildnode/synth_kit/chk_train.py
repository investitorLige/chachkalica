"""Template: a LoRA training launched from Chackalica. Copy it next to your scripts,
then point TRAIN_CMD (or the runner's env CHK_TRAIN_CMD) at your trainer.

chk_runner.py runs this with ``--params <params.json>``. Chackalica has already
uploaded the chosen images, each with its caption, into ``job["data_dir"]``:

    data_dir/<image>.png|jpg     the training images (flat)
    data_dir/<image stem>.txt    its caption ("cctvframe" + whatever was asked)

What ``job`` holds (see docs/synthetic-runs.md, "LoRA training"):

    job["folder"]      the LoRA's name (the output file is <name>.safetensors)
    job["lora"]        {"name", "trigger", "caption", "steps", "rank", "alpha", "lr",
                        "resolution", "batch", "base_model", "save_every"}
    job["dataset"]     {"name", "count", "files"}: where the images came from
    job["data_dir"]    the images + captions
    job["run_dir"]     a scratch folder for the trainer (inside the job, not delivery/)
    job["extra"]       anything extra sent with the launch

The script must end with ``write_result(job, file=..., trigger=...)``; the runner
marks the training failed otherwise. ``file`` is what a generation will pass as its
LoRA name, so make it the name ComfyUI lists under models/loras.

Test the loop without a GPU: ``CHK_FAKE=1`` writes a dummy LoRA file.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from chk_synth import load_job, progress, write_result

#: Where finished LoRAs go: the folder ComfyUI loads LoRAs from.
LORA_DIR = Path(os.path.expanduser(os.environ.get("CHK_LORA_DIR", "~/ComfyUI/models/loras")))

#: Your trainer, as one command line. Placeholders: {data} {out_dir} {name} {steps} {rank}
#: {alpha} {lr} {resolution} {batch} {trigger} {base_model} {save_every}. It must leave
#: <out_dir>/<name>.safetensors. For example, with train_lora.sh taking these as
#: environment variables, wrap it in a tiny shell line; or change train_lora() below.
TRAIN_CMD = os.environ.get("CHK_TRAIN_CMD", "")

#: Progress lines the trainer prints: "123/1500" (tqdm / accelerate) or "step 123".
_STEP = re.compile(r"(?:(\d+)\s*/\s*(\d+)\s*\[)|(?:\bstep[s]?\s*[:=]?\s*(\d+))", re.I)


def train_lora(job: dict, out_dir: Path) -> Path:
    """Run the trainer; return the .safetensors it wrote. Replace freely."""
    lora = job["lora"]
    if not TRAIN_CMD:
        raise SystemExit("Set CHK_TRAIN_CMD (runner.json env) or edit TRAIN_CMD / train_lora() in chk_train.py.")
    values = {**{k: str(v) for k, v in lora.items()}, "data": job["data_dir"], "out_dir": str(out_dir)}
    cmd = [part.format(**values) for part in shlex.split(TRAIN_CMD)]
    print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    total = int(lora["steps"])
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:  # tqdm redraws with \r; good enough line by line
        sys.stdout.write(line)
        for m in _STEP.finditer(line.replace("\r", "\n")):
            done = int(m.group(1) or m.group(3))
            progress(min(done, total), total, "training")
    if proc.wait() != 0:
        raise SystemExit(f"trainer exited with {proc.returncode}")
    out = out_dir / f"{lora['name']}.safetensors"
    if not out.is_file():
        found = sorted(out_dir.rglob("*.safetensors"), key=lambda p: p.stat().st_mtime)
        if not found:
            raise SystemExit(f"the trainer wrote no .safetensors under {out_dir}")
        out = found[-1]
    return out


def main() -> int:
    job = load_job()
    lora = job["lora"]
    name = lora["name"]
    target = LORA_DIR / f"{name}.safetensors"
    if target.exists():
        raise SystemExit(f"{target} already exists; pick another LoRA name.")
    images = [p for p in Path(job["data_dir"]).iterdir() if p.suffix.lower() != ".txt"]
    print(f"training LoRA {name} on {len(images)} image(s), {lora['steps']} steps, "
          f"rank {lora['rank']}, lr {lora['lr']}, trigger {lora['trigger']!r}", flush=True)
    progress(0, int(lora["steps"]), "starting")
    out_dir = Path(job["run_dir"])
    if os.environ.get("CHK_FAKE") == "1":
        for i in range(0, int(lora["steps"]) + 1, max(1, int(lora["steps"]) // 10)):
            progress(i, int(lora["steps"]), "training (FAKE)")
            time.sleep(0.2)
        made = out_dir / f"{name}.safetensors"
        made.write_bytes(b"FAKE LORA")
    else:
        made = train_lora(job, out_dir)
    LORA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(made, target)
    progress(int(lora["steps"]), int(lora["steps"]), "done", force=True)
    write_result(job, file=target.name, path=str(target), trigger=lora["trigger"],
                 images=len(images), steps=int(lora["steps"]), bytes=target.stat().st_size)
    print(f"wrote {target}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
