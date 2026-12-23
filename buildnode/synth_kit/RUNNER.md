# Launching runs from Chackalica: the runner on the generation box

Chackalica (Synthetic → Generate / Score) queues jobs on this machine's build
node. The node only writes them into a spool folder. **`chk_runner.py`, started
by you as yourself, runs your scripts** with the parameters from the form. Your
Python, your venv and your model weights stay exactly as they are.

```
Chackalica form ──► node (/synth/jobs) ──► /var/lib/chachkalica-synth/jobs/<id>/job.json
                                                    │
                     chk_runner.py (you) ◄──────────┘
                       └─ python chk_generate.py --params <id>/params.json
                              └─ writes delivery/<folder>/ (run.json + frames.jsonl + images)
                     Chackalica syncs the run when the job is done
```

## 1. Your two scripts

Copy `chk_generate.py` and `chk_score.py` (with `chk_synth.py`) next to your
scripts and fill in one function in each:

- `chk_generate.py` → `generate_image()`: your Z-Image Turbo call. The prompts
  are already expanded: `job["frames"]` has one entry per image.
- `chk_score.py` → `detect()`: your detector_a call. Return
  `[{"cls", "conf", "box": [x1, y1, x2, y2]}]` in pixels.

Before you wire anything in, `CHK_FAKE=1` makes both scripts produce placeholders,
so you can test the whole loop from Chackalica.

## 2. Start the runner

```bash
python3 chk_runner.py \
  --spool /var/lib/chachkalica-synth \
  --delivery ~/delivery \
  --cwd ~/probe/scripts \
  --generate "$HOME/venv/bin/python chk_generate.py --params {params}" \
  --score    "$HOME/venv/bin/python chk_score.py --params {params}"
```

Use the same `--delivery` folder the node was installed with (`NODE_SYNTH_DIR`).
It runs one job at a time and prints what it starts. Within ~30 s the console
shows "runner up" on the Generate page.

The same settings can live in `runner.json` instead (`--config runner.json`):

```json
{"spool": "/var/lib/chachkalica-synth", "delivery": "~/delivery", "cwd": "~/probe/scripts",
 "generate": "~/venv/bin/python chk_generate.py --params {params}",
 "score": "~/venv/bin/python chk_score.py --params {params}",
 "env": {"CUDA_VISIBLE_DEVICES": "0"}}
```

## 3. Keep it running (systemd, as your user)

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/chk-runner.service <<'EOF'
[Unit]
Description=Chackalica synthetic job runner

[Service]
ExecStart=/usr/bin/python3 %h/chk/chk_runner.py --config %h/chk/runner.json
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now chk-runner
sudo loginctl enable-linger $USER     # keep it running when you are logged out
journalctl --user -u chk-runner -f    # what it is doing
```

## What happens to a job

| state | meaning |
| --- | --- |
| queued | waiting for the runner (only one job runs at a time) |
| running | your script is running; its output is the job's log in Chackalica |
| done | exit 0 (and, for a generation, `run.json` written) |
| failed | non-zero exit, or the folder already existed, or no `run.json` |
| cancelled | stopped from Chackalica (SIGTERM, SIGKILL after 30 s) |

A generation never writes into a folder that already has files. A scoring
replaces `frames.jsonl` and keeps a copy of every scoring under `<run>/scorings/`.
Restarting the runner marks a job it was running as failed.

## 4. LoRA training (optional)

Chackalica can train a style LoRA here from a small dataset (5–1000 images), for
example through the MCP's `launch_lora_training`. The images arrive with one
caption each in the job's `data_dir`; `chk_train.py` runs your trainer and copies
the result into ComfyUI's LoRA folder.

1. Copy `chk_train.py` next to your scripts.
2. Tell it how to call your trainer, in `runner.json`:

```json
{"train": "~/venv/bin/python chk_train.py --params {params}",
 "env": {"CHK_LORA_DIR": "~/ComfyUI/models/loras",
         "CHK_TRAIN_CMD": "bash /path/to/train_lora.sh {data} {out_dir} {name} {steps} {rank} {lr} {resolution}"}}
```

   Adjust `CHK_TRAIN_CMD` to however your script takes its arguments (placeholders:
   `{data} {out_dir} {name} {steps} {rank} {alpha} {lr} {resolution} {batch} {trigger}
   {base_model} {save_every}`), or edit `train_lora()` in `chk_train.py` directly.
   It must leave a `.safetensors` in `{out_dir}`.
3. Restart the runner. "train" appears in its kinds. `CHK_FAKE=1` writes a dummy
   LoRA so you can test the loop first.

A training holds the GPU until it ends; generations and scorings queue behind it.
