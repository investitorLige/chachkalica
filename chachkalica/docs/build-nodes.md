# Build Nodes — compiling engines on someone else's GPU

A TensorRT engine only deserializes on the **GPU model and TensorRT version that
built it**. Until now this system had exactly one machine that could build them —
the box running `trainer` — so every engine and every infer bundle it produced was
locked to that one card.

A **build node** is a small service you deploy on another GPU machine. Django
sends it an exported model graph; it compiles the engine on *its* GPU, assembles a
complete infer bundle around it, and hands the bundle back. The bundle is then
valid on that machine.

```
 Django (web/worker)                         build node (other machine)
 ───────────────────                         ──────────────────────────
  .pt  ──► trainer /export_trt_onnx
           (CPU, no GPU)
             │
             ▼
        model.onnx ──── upload ──────────►  compile engine (its GPU)
        + meta.json                         compile person detector (baked in)
                                            assemble bundle
        bundle/  ◄───── download ─────────  bundle.tar.gz
        under bundles_root/<node>/
```

> **Three kinds of node.** The *slim* node described first in this page only compiles
> engines. The **full node** (built from the trainer image) also **trains and
> evaluates** for this box. It is what `buildnode/make_blob.sh` produces, and it is
> what you want on a spare GPU machine. See [Full nodes](#full-nodes-training-and-evaluating-elsewhere).
> The **engine node** (`buildnode/make_engine_blob.sh`, on the DeepStream image)
> only builds DeepStream/Triton engines and VMS bundles. See
> [Engine nodes](#engine-nodes-engines-and-vms-bundles-only).

## What a node is, and is not

It is **slim on purpose**: no torch, no training stack, no architectures. It
cannot train, cannot evaluate, and **cannot accept a `.pt`**. Exporting a
checkpoint to ONNX is CPU work the trainer already does safely while the GPU is
busy, so that stays on the trainer and only the GPU-bound half travels.

The image is ~5 GB against the trainer's ~11 GB, and needs nothing on the host but
Docker and the NVIDIA Container Toolkit.

## Standing one up

**1. Generate the person-detector graphs** — once, on the box that has the trainer
image and the person checkpoint. The script and the checkpoint are not *in* the
trainer image (it only carries the training packages), so they are mounted in:

```bash
docker run --rm -u "$(id -u):$(id -g)" \
  -v "$PWD/friendy_chachkalica:/app/friendy_chachkalica:ro" \
  -v "$PWD/buildnode:/app/buildnode:ro" \
  -v "$PWD/person_model_test:/app/person_model_test:ro" \
  -v "$PWD/models:/app/models" \
  -w /app chackalica_unified-trainer \
  python buildnode/scripts/make_person_graphs.py
```

This writes four files into `models/people/`. They are baked into the node image
so every node can compile a person detector **for itself** — see [Why the person
detector is special](#why-the-person-detector-is-special). `models/` is
gitignored, so these are out-of-band artifacts like `best_ckpt.engine` already is.

**2. Get the image onto the target machine.** Two ways; the first is usually
easier, because the other machine then needs neither the repo nor the person
graphs (which are gitignored and ~200 MB).

*Ship the built image.* Build it here, then move it by whichever of these suits —
a registry scales best past a couple of nodes, the ssh pipe leaves no file behind,
the tarball is for an offline target:

```bash
docker build -f buildnode/Dockerfile -t chachkalica-buildnode .

# a) registry
docker tag chachkalica-buildnode <registry>/chachkalica-buildnode:v1
docker push <registry>/chachkalica-buildnode:v1        # target: docker pull <same>

# b) over ssh, nothing left on disk
docker save chachkalica-buildnode | gzip | ssh <machine> 'gunzip | docker load'

# c) a file
docker save chachkalica-buildnode | gzip > buildnode.tar.gz     # ~5.4 GB before gzip
scp buildnode.tar.gz <machine>: && ssh <machine> 'gunzip -c buildnode.tar.gz | docker load'
```

*Or build there from the repo* — copy the repo across **including
`models/people/detector*.onnx`** (gitignored, so `git clone` will not bring them,
and the image build fails without them by design):

```bash
docker build -f buildnode/Dockerfile -t chachkalica-buildnode .
```

**3. Start it** on the target machine:

```bash
BUILDNODE_TOKEN=$(openssl rand -hex 20) docker compose -f buildnode/docker-compose.yml up -d
# no repo there? the image is enough:
#   docker run -d --name buildnode --gpus all --restart unless-stopped \
#     -e BUILDNODE_TOKEN=<token> -p 8300:8300 \
#     -v buildnode-work:/var/lib/buildnode chachkalica-buildnode
```

Keep that token. Check it came up:

```bash
curl -H "Authorization: Bearer $BUILDNODE_TOKEN" http://localhost:8300/health
```

`status` must be `ok`. `degraded` means no GPU or no TensorRT is visible — usually
a missing NVIDIA Container Toolkit — and the node will refuse builds with a 503
rather than fail several minutes in.

**4. Register it** in the admin under **Training → Build nodes**: name, base URL
(`http://<host>:8300`), and the same token. Then run **Ping selected build nodes**;
the GPU, TensorRT version and person-detector columns fill in.

The URL has to be reachable **from the `worker` container**, not from your
browser — the RQ worker is what talks to the node. On a LAN that is just the
machine's address; check with
`docker compose exec worker curl -sf -H "Authorization: Bearer <token>" http://<host>:8300/health`.
If the ping fails, that curl tells you whether it is the network or the token.

> The **node** is authoritative for the token — it is that container's env var.
> The field in Django is a copy. "Generate a token for selected nodes" mints one
> to paste into the node's environment; it refuses to touch a node that is
> currently healthy, where a new token would silently break a working link.

## Using one

**Trained models → "Export to TensorRT…" → Build on: `<node>`.**

Everything else on that form works as before. Two things differ for a remote build:

- The **output directory is ignored.** A remote build produces a whole bundle, not
  a loose artifact, and it lands under `bundles_root/<node name>/`. It shows up in
  the video and camera bundle dropdowns immediately.
- The engine inside it **will not load on this box**, by design. That is the point.

Watch progress under **Export runs**, which gains a *built on* column. The row
records the node, its GPU, and the node's own build id — enough to go read that
build's log on the node if it failed.

## Where things actually land

**The bundle comes back here.** It is downloaded to the Django box and unpacked
under `bundles_root/<node name>/<name>-bundle/` — by default
`chachkalica/data/bundles/<node>/…`. That is the deliverable, and it is what the
video and camera dropdowns read.

**Almost nothing stays on the node.** During a build it uses a scratch directory
inside its `buildnode-work` volume:

```
/var/lib/buildnode/
├── builds/build-<hex>/       one build: uploads, the compiled engine, bundle.tar.gz
│                             deleted as soon as Django downloads it (DELETE /builds/{id}),
│                             or reaped after BUILDNODE_BUILD_TTL (24 h) if it isn't
└── person-cache/<digest>-<precision>-<profile>/detector.engine
                              the ONE thing that persists, on purpose
```

The person-detector engine is kept because it takes a couple of minutes to compile
and never changes between builds — so only the *first* person-crop build on a
fresh node pays for it. Everything else is transient. A node is a compiler, not a
model store; if you wipe the volume you lose nothing but that cache.

## Why the person detector is special

Every person-crop pipeline (`people_detect_first`, `batch_people`, and chains
containing them) needs a person detector inside the bundle. The shipped one is
`models/people/best_ckpt.engine` — **an engine**, compiled for this box. A bundle
built elsewhere that carried it would fail the moment it ran.

So a node carries the detector's *graphs* and compiles its own, once, cached by
graph digest and precision. Django never uploads a detector for the standard
pipeline; the spec just says `builtin`.

Two graphs are baked in, because the two bundle formats need different things:

| File | Used for | Why |
| --- | --- | --- |
| `detector.onnx` | ONNX bundles | Runs under onnxruntime anywhere |
| `detector.trt.onnx` | engine bundles | Raw outputs + `EfficientNMS_TRT`; the only form TensorRT can compile for a YOLOX |

The node reproduces the shipped engine's profile and batch range
(64–1024 px, batch 1/8/16 — `buildnode/person.py`). Left to derive them it would
build a static-640 batch-1 engine, which is a real throughput and resolution
regression against the detector every existing bundle carries.

The detector's meta sidecar is **hand-patched** (`layout: bgr`,
`input_scale: byte`, `pad_value: 114`) because it is a Megvii checkpoint, not a
friendy-trained one. `make_person_graphs.py` copies it verbatim; regenerating it
from the exporter would write `rgb`/`unit` and silently mis-preprocess every frame.

### When the person model changes

The baked graphs are derived artifacts, and **nothing detects that they are
stale** — no build fails, no test goes red. Nodes keep compiling detector engines
from the old graph and every bundle they produce quietly carries the previous
person model. The full sequence:

1. Regenerate the graphs (step 1 of [Standing one up](#standing-one-up)).
2. Rebuild and redeploy the node image **on every node** — the graphs are baked in
   at image build time, so a running node uses the old ones until it is replaced.
3. Nothing to clear: each node's compiled-detector cache is keyed by the graph's
   SHA-256, so a new graph lands in a new cache directory and recompiles on the
   next build. The old entry is dead weight, not a stale hit.
4. Rebuild `models/people/best_ckpt.engine` separately — that is what the **local**
   trainer path bundles, and it is not produced by this script.
5. Re-export any bundle you care about. Existing ones keep the detector they were
   built with, which is correct behaviour but probably not what you want.

The same list appears in the root [`README.md`](../../README.md) under *Data And
Generated Files*, because that is where someone changing the person model is
likely to be looking.

## Which architectures a node can build

| Arch | From | Why |
| --- | --- | --- |
| rtdetr, rfdetr, ecdet | the standard ONNX | Fixed-size top-k, NMS-free; TensorRT compiles it directly |
| yolox, retinanet, fasterrcnn | a **prepared** graph | Their standard ONNX bakes a data-dependent NMS TensorRT rejects; it must be re-exported as raw outputs + `EfficientNMS_TRT`, which needs the `.pt` and torch |

You do not have to think about this. `jobs.run_export_remote` calls the trainer's
**`/export_trt_onnx`** first, which decides per arch and does the re-export when
needed — CPU-only, GPU-free, safe while training. A node handed an unprepared
graph for one of the bottom three refuses it with a 400 explaining exactly that,
before taking the GPU.

## Load-testing a remote bundle

Don't expect to. "Sync bundle" runs its load test through the **local** trainer, so
a bundle built elsewhere cannot pass it — its engine is for another GPU. `validate()`
detects this (via `built_by: buildnode` in the engine's `.engine.json`) and reports
the load test as **info**, naming the GPU it was built for, rather than a failure.

To actually prove a bundle works, run it on the machine it was built for — it is
self-contained:

```bash
python infer.py <images> --conf 0.4
```

## DeepStream/Triton engines (VMS bundles)

A node can also build the engine of a **DeepStream/Triton bundle** for the VMS
team: TrainedModel → *Export DeepStream/Triton bundle (VMS)…* → *Build engine on*.
Use it when the VMS team's GPU is a different architecture from this box's: an
engine only loads on the architecture (compute capability) that built it.

- **The pinned TensorRT is DeepStream's, not the trainer's.** DeepStream 9.1 /
  Triton 2.67 load only TensorRT **10.16.0.72** engines. The pin lives in
  `deepstream/requirements.txt` (the `ds-eval` image's), and `Dockerfile.full`
  reads it from there: if the trainer base already has that TensorRT the node uses
  it; otherwise it creates `/opt/trt-ds/venv` (the trainer's packages plus just
  that TensorRT). The image build **fails** if the pin is not met, so a node that
  is up can build them. `/health` reports it as `triton: {available,
  tensorrt_version, error}`; the export form greys out nodes that can't.
- **What runs where.** Django exports the ONNX here (trainer `/export_trt_onnx`,
  cached in the engine store), uploads it as build kind `triton_engine`, and the
  node runs `deepstream/dsrunner/build.py` — the same step DeepStream evals use —
  and returns the Triton model directory. It is unpacked into the engine store as
  `<engine>_n<node id>` (never the eval engine's name), and `ds-eval` assembles the
  bundle around it (`use_existing`: no rebuild here). The bundle's README/MANIFEST
  name the node's GPU.
- **Not verified here.** A DeepStream eval can't run an engine built for another
  architecture on this box. A node-image engine built on this box's architecture
  was checked against the locally built one in `deepstream-app` (identical boxes,
  Δscore ≤ 0.003).
- A node refuses the build (HTTP 409) while it is training or evaluating, like any
  other build. Nodes from before this (node version 1) report no `triton` block:
  rebuild and reinstall them with `buildnode/make_blob.sh`.

### Engine nodes (engines and VMS bundles only)

An **engine node** is a third kind of node, for a machine that should only
compile: you send it the model, it builds the engine on its GPU and sends it
back, and it can assemble the whole VMS bundle there too. It never trains,
never evaluates and is never scheduled by the GPU pool. Use one on a machine
with the VMS team's GPU (or the same architecture) whose GPU shouldn't run
trainings.

- **Image:** `buildnode/Dockerfile.engines`, built **on NVIDIA's DeepStream 9.1
  image** (`nvcr.io/nvidia/deepstream:9.1-triton-multiarch`, the VMS runtime) with
  `deepstream/requirements.txt` on top (TensorRT 10.16.0.72, ModelOpt for D-FINE).
  It carries no trainer, chachak or person detector. It is ~20 GB, almost all of
  that the DeepStream base.
- **Make and install:**

  ```bash
  buildnode/make_engine_blob.sh            # -> dist/chachkalica-engine-node-<date>.tar
  # on the GPU machine:
  tar xf chachkalica-engine-node-*.tar && cd chachkalica-engine-node && sudo ./install.sh
  # in Django: Training -> Build nodes -> Add -> type the IP
  ```

  It uses the same token as the full nodes (`data/buildnode/node_token`), so leave
  the token field blank. The container is `chachkalica-engine-node` on port 8300
  (`NODE_PORT=` to change it; a full node on the same machine already holds 8300).
  It is a plain published port, not host networking.
- **What it builds.** Build kind `triton_engine`: the Triton model directory, as
  any node. Build kind `triton_bundle`: that engine **plus the whole bundle**
  (`dsrunner/bundle.py`: parser library compiled against the node's DeepStream
  headers, configs, README, MANIFEST). The artifact is
  `engine/<name>/` + `bundle/<stem>.tar.gz` + `manifest.json`. A chachak bundle
  request gets a 400. `/health` says `role: "engines"`,
  `build_kinds: [...]` and `triton.bundle: true`.
- **In Django:** on the export form it shows as *"… · builds the whole bundle"*.
  Picking it sends `triton_bundle`. The bundle comes back to `output_path` and the
  engine goes into the engine store as `<engine>_n<node id>` (Engine row, 14-day
  retention, as for any node engine). `ds-eval` on this box is not involved. Other
  nodes still return only the engine and `ds-eval` bundles it here. The Build nodes
  list shows it as *"engines + VMS bundles only"*, and the GPU pool lists it as
  unusable for jobs ("engine node").

## Keeping TensorRT versions in lockstep

`buildnode/requirements.txt` pins `tensorrt==10.16.0.72` and it **must match**
`friendy_chachkalica/requirements-trt.txt` and `deepstream/requirements.txt`
(DeepStream 9.1's TensorRT). An engine built against a different
runtime will not load in this stack — `trt_infer/session.py` checks the
`.engine.json` sidecar and fails loudly rather than mysteriously. The ping surfaces
each node's version, so a drifted node is visible in the changelist.

Bump the two files together, and rebuild every cached engine — including each
node's cached person detector, which the cache key invalidates automatically only
for profile changes, not for a TensorRT bump. Clearing the node's
`buildnode-work` volume is the blunt way to do it.

## Testing without a second machine

The repo's compose has a profile-gated node so the whole path can be exercised on
one box. It is not started by a plain `docker compose up`, because on this box it
would contend with `trainer` for the same GPU:

```bash
BUILDNODE_TOKEN=dev-token docker compose --profile buildnode up -d --build buildnode
```

Register it at `http://buildnode:8300` — the compose service name, which is how
the worker reaches it. Its host port is bound to **127.0.0.1 only**, unlike every
other service in that file: the token defaults to a guessable `dev-token`, and a
build node compiles arbitrary uploaded ONNX on the GPU, so it must not be
LAN-reachable. A real node inverts both (all interfaces, mandatory token).

The node's own tests need no GPU and can run in the image, which is the quickest
way to tell a broken deployment from a broken build request:

```bash
docker run --rm chachkalica-buildnode python -m unittest discover -s buildnode/tests -t .
```

## Code

| Piece | Where |
| --- | --- |
| The node service | `buildnode/service.py` |
| Build execution, path rewriting | `buildnode/builds.py` |
| Torch-free TensorRT compile | `buildnode/compile.py` |
| Baked person detector + engine cache | `buildnode/person.py` |
| Person graph regeneration | `buildnode/scripts/make_person_graphs.py` |
| Django HTTP client | `training/services/buildnode.py` |
| The job | `training.jobs.run_export_remote` |
| Model + admin | `training.models.BuildNode`, `training.admin.BuildNodeAdmin` |
| Prepared-graph endpoint | `friendy_chachkalica/service.py` → `/export_trt_onnx` |

See also [Infer Bundles](infer-bundles.md) for what a bundle is and how it is
consumed once it lands.


## Full nodes: training and evaluating elsewhere

A **full node** is the trainer image plus the build-node service. On a full node
Django can run, besides engine builds:

| Job | Admin action |
| --- | --- |
| Training (fresh, resume, and the person-crop stage + review) | **Training runs → Run on build node…** |
| Dataset eval | **Base evals / Pipeline evals → Run on build node…** |
| Video eval | **Video eval runs → Run on build node…** |

The run keeps its node, so approving crops, Resume, Extend and Reconcile all stay
on that machine. **Launch / relaunch on trainer service** brings a run back to this
box. Test evals scheduled after a node training run go to the same node. Each node
runs one job at a time. A job sent to a busy node waits up to 12 h for it.
The predict preview, match tables, label promotion and live cameras are
interactive and always use the local trainer.

### Setting one up

On this box:

```bash
buildnode/make_blob.sh        # -> dist/chachkalica-node-<date>.tar (~10 GB)
```

It generates the shared token once (`chachkalica/data/buildnode/node_token`),
bakes it into the image, and packs the image with `install.sh` and `SETUP.md`.
On the GPU machine (Docker + NVIDIA Container Toolkit):

```bash
tar xf chachkalica-node-*.tar && cd chachkalica-node && sudo ./install.sh
```

Then **Training → Build nodes → Add** and type the IP into **Address**. Leave the
name and token blank: a bare IP becomes `http://<ip>:8300`, the name is derived
from it, a blank token means the shared one, and saving pings the node. The
**compute** column reads `train+eval (up, N GB free)`.

### How a job runs there

The trainer takes absolute paths, so the node keeps **its own copy of the files
a job names at the same paths** (`/app/data/...`, `/app/models/...` are the node's
volumes). The configs Django writes then run there unmodified.
`training/services/compute.py` does the shipping:

1. **Stage.** It reads the job's YAML (or the video eval request) and collects:
   every existing path it names under `/app/data` or `/app/models` (datasets,
   checkpoints plus their same-stem `.onnx`/`.meta.json`, weight folders), every
   Hugging Face repo id, the small detector backbones in `hf_cache`, and
   `/app/models`. Each is compared with the node's copy by (size, mtime). Only
   what differs is uploaded, in ≤512 MB batches, so an interrupted upload resumes.
   Files the node has but this box no longer has are deleted there, so a dataset
   that lost images here loses them on the node too. The run's own output
   directory goes up as well when it exists here (resume, approved crops).
2. **Launch and poll** through `<node>/fc/...`, the node's proxy to its own
   trainer. `runner` routes every call for a row with a `node`, so pause and
   kill work unchanged.
3. **Sync back.** While a training runs, its output directory is pulled every
   10 minutes (`NODE_SYNC_INTERVAL`), skipping files younger than 30 s
   (`torch.save` writes in place). If the node dies, you lose at most that much,
   and Resume works from the copy here.
4. **Collect.** When the job ends it is pulled in full, then deleted on the node.
   If the pull fails, the row errors with a message saying the output is still on
   the node. Reconcile retries.

What stays on the node is the **input cache** and nothing else. Clear it with
**Build nodes → Clear compute cache on selected nodes** (refused while a job runs).

**TensorRT engines never travel.** An engine only loads on the GPU that built it,
so `x.engine` is rewritten in the node's copy of the YAML to the `x.onnx` beside
it, which onnxruntime runs anywhere. That includes the default person detector,
`models/people/dfine/detector.engine`. The result is the same model in fp32
instead of a fp16 engine: slower, and its numbers can differ slightly from a local
engine run. An engine with no ONNX beside it is refused up front.

**Video evals** do not call `/predict_image` per frame over the network. The node
runs the frame loop as one job (`friendy_chachkalica/video_eval_job.py`, via the
trainer's `/video_eval`) and writes the same `<video>.jsonl` files a local run
writes. They are pulled back and summarized here by the same code. Stop works:
the node finishes the frame in hand and keeps what it scored.

### DeepStream (tracked) video evals

A full node made by `buildnode/make_blob.sh` also runs **DeepStream video evals**
(NVDEC → Triton/nvinferserver → NvSORT tracker, the same runner as this box's
`ds-eval` service), so tracked evals can spread across machines.

- **What gets installed.** The blob carries a small build folder, `ds/`
  (`deepstream/Dockerfile.node` plus `deepstream/` and `friendy_chachkalica/`).
  `install.sh` builds it on the node, which pulls NVIDIA's public
  `nvcr.io/nvidia/deepstream:9.1-triton-multiarch` (~30 GB) the first time, and
  starts it as a second container, `chachkalica-node-ds`, with host networking
  on **127.0.0.1:8210 only** (`NODE_DS_PORT` to change). It has no auth of its
  own: the node service forwards `/ds/*` to it behind the node token. For a node
  with no internet, `DS_IMAGE=1 buildnode/make_blob.sh` puts the built image in
  the blob instead (~20 GB more). `NO_DS=1` leaves DeepStream out.
- **Updating only the runner.** When `deepstream/` changes, nodes need just
  their DeepStream container rebuilt, not the full blob:
  `buildnode/make_ds_update.sh` packs `dist/chachkalica-node-ds-update-<date>.tar`
  (a few MB); on the node, `tar xf … && cd chachkalica-node-ds-update && sudo
  ./update_ds.sh`. It refuses while a DeepStream eval runs there (`FORCE=1`).
- **Shared disk.** Both containers mount the node's `chachkalica-node-data` and
  `chachkalica-node-models` volumes at `/app/data` and `/app/models`, so the
  clips and ONNX Django stages through the node are where the runner reads them,
  and the prediction files it writes are what the node sends back.
- **One GPU.** The node refuses (409) a DeepStream launch while a trainer job or
  an engine compile runs, and a trainer launch while a DeepStream eval runs;
  Django waits a 409 out, as it does locally.
- **Running one.** A video eval with backend DeepStream, sent with "Run on build
  node…" (or created with its node set). Django stages the ONNX and the clips
  (cached on the node), the node builds the engine for its own GPU into its own
  engine store (it does not appear in this box's Engines list), and the
  prediction files come back by the usual sync every `NODE_SYNC_INTERVAL`
  seconds and in full at the end. Stop and Resume work as for local runs; a
  resumed run adopts the node's eval if it is still running. `/health` reports
  the runner under `compute.deepstream`.

### Multi-GPU runs (DDP)

One training can run on several machines at once: one GPU per machine, one
`torchrun` per machine, gradients exchanged over the LAN. The GPU pool launches
it through each node's `POST /fc/train_ddp` (this box's own trainer serves the
same `POST /train_ddp`):

```json
{"run_id": 7, "config_path": "/app/data/…/config.yaml", "resume": false,
 "nnodes": 2, "node_rank": 0, "master_addr": "192.0.2.102", "master_port": 29500,
 "iface": "enp4s0"}
```

Node rank 0 hosts the rendezvous at `master_addr:master_port` and writes the
run's files; the other ranks keep a replica of the checkpoint under
`<run>/.replica/`. `/runs/<id>/regroup` makes a run checkpoint after its current
optimizer step and exit to be relaunched on another set of GPUs (it reports
`exit_reason: {"reason": "regroup", "code": 75}`).

Requirements:

- **Host networking everywhere.** NCCL binds the real LAN address and accepts
  connections on ephemeral ports. The node container runs with `--network host`
  (`install.sh`), and so does this box's `trainer` (root `docker-compose.yml`,
  listening on host port 8201).
- **Same versions.** torch, CUDA and NCCL must match on every machine of a group.
  `friendy_chachkalica/requirements.txt` pins torch; after changing it rebuild the
  trainer image and the node blob, and reinstall the blob on every node. Each
  trainer's `/health` reports `versions: {torch, torchvision, cuda, nccl}`; a node's
  `/health` adds `compute.net: {iface, ip, link_mbps}`, the interface to pass as
  `iface`.
- **Firewall.** Between the GPU machines (192.0.2.102, .31, .32 in this example), allow TCP in
  both directions on:
  - `29500–29599`: the rendezvous (`master_port`, on whichever machine is rank 0);
  - NCCL's and gloo's ephemeral ports (the kernel's `ip_local_port_range`, by
    default `32768–60999`). Simplest is to allow all TCP between those three
    addresses, e.g. with ufw on each machine:
    `sudo ufw allow from 192.0.2.102 proto tcp` (and likewise .31 and .32).
  - On this box, if a host firewall is on, the containers must also reach the
    trainer on the host: allow TCP 8201 from the Docker bridge networks
    (`sudo ufw allow from 172.16.0.0/12 to any port 8201 proto tcp`).

A run on several GPUs needs its person crops prebuilt (the crop stage runs first
as a one-GPU job); if they are missing, each machine builds its own copy while
the others wait. The LAN is 1 GbE, so a DDP run syncs once per optimizer step:
`training.accumulate_steps` (or `training.ddp.target_effective_batch`, which keeps
the images per step fixed whatever the GPU count) and `training.ddp.grad_compression`
(`bf16` by default, or `fp16`, `powersgd`, `none`) set how often and how much.

### Synthetic runs and keeping a node out of the pool

A node on the image-generation box serves its delivery folder read-only under
`/synth` when it is installed with `NODE_SYNTH_DIR=<folder>`. The console's
**Synthetic** area reads it: see [synthetic-runs.md](synthetic-runs.md).

**In GPU pool** on a build node row (on by default) is what lets the pool
schedule onto it. Untick it for a machine whose GPU belongs to other work: the
scheduler then lists it as "kept out of the GPU pool". It still builds engines,
serves synthetic runs, and runs jobs pinned to it by hand.

### Files

| Piece | Where |
| --- | --- |
| Full image, entrypoint (trainer on 127.0.0.1:8200 + node on :8300) | `buildnode/Dockerfile.full`, `buildnode/entrypoint_full.sh` |
| Multi-GPU training: process groups, the step window, rank-0 decisions | `friendy_chachkalica/ml/distributed.py`, `friendy_chachkalica/ml/train.py` |
| File sync + trainer proxy | `buildnode/compute.py` |
| Blob builder, installer, operator setup sheet | `buildnode/make_blob.sh`, `buildnode/blob/` |
| Django: staging, diffing, pulls | `training/services/compute.py` |
| Django: routing | `training/services/runner.py` (`_target`) |
| Django: actions | `training/node_actions.py` and each admin's `run_on_node` |
| Video eval frame loop | `friendy_chachkalica/video_eval_job.py`, `videos/services/video_eval.py` (`_run_on_node`) |
