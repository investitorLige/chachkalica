# Chachkalica

A self-hosted workspace for the whole object-detection workflow: annotate images and video, train detectors, evaluate them, and export and run them on GPU machines and live cameras.

It is a Django app with a React console, a PyTorch training service, several inference runtimes, and optional AI backends. One Docker Compose file runs them together.

## What it does

| Area | Features |
|---|---|
| **Annotation** | One isolated [Label Studio](https://labelstud.io/) container per annotator, projects per dataset, frame and box [tags](./chachkalica/docs/annotation-tags.md), webhook capture, COCO export, and SAM / Grounding-SAM pre-annotation |
| **Datasets** | Import, split, combine, overlap and quality checks, label previews, per-dataset analytics |
| **Training** | YAML-configured runs of eight registered models, live curves, fine-tuning and resuming, multi-GPU training, and a GPU queue that spreads jobs over several machines |
| **Evaluation** | mAP, precision, recall and confusion matrices, [tag analytics](./chachkalica/docs/tag-analytics.md), error drivers, model comparison, and [video evals](./chachkalica/docs/video-evals.md) with alert rules and false-alarm rates |
| **Pipelines** | Tiled, people-first, person-gated and chained inference with [`chachak`](./chachak) |
| **Export** | ONNX, TensorRT, self-contained [inference bundles](./chachkalica/docs/infer-bundles.md), [`.pt` bundles](./chachkalica/docs/pt-bundles.md), and DeepStream / Triton bundles |
| **Benchmarks** | Latency percentiles, throughput, GPU memory and per-stage timing for [exported bundles](./chachkalica/docs/bundle-benchmarks.md) |
| **Cameras and video** | RTSP [live preview](./chachkalica/docs/camera-live-preview.md) and [live inference](./chachkalica/docs/camera-live-inference.md), video download, inference on recorded clips, and [styled renders](./chachkalica/docs/marketing-studio.md) |
| **Vision-language models** | Run a VLM over [a video](./chachkalica/docs/vlm-live-inference.md) or [a dataset](./chachkalica/docs/vlm-dataset-runs.md) and score its answers against the labels |
| **Generated data** | [Generative augmentation](./chachkalica/docs/generative-augmentation.md) by prompt, plus [synthetic runs](./chachkalica/docs/synthetic-runs.md) produced on a separate machine, with an MCP server to drive them |

Registered models: `retinanet`, `fasterrcnn`, `rtdetr`, `rtdetr_gun`, `rfdetr`, `yolox`, `dfine`, `ecdet`.

## Repository layout

| Path | What it is |
|---|---|
| [`chachkalica/`](./chachkalica) | The Django app: console, classic admin, JSON API, annotation webhook, job workers and orchestration |
| [`chachkalica/frontend/`](./chachkalica/frontend) | React + TypeScript source of the console; the built files are committed under `chachkalica/console/static/` |
| [`chachkalica/ml_backends/`](./chachkalica/ml_backends) | The SAM, vision-language and generative-augmentation services |
| [`friendy_chachkalica/`](./friendy_chachkalica) | FastAPI + PyTorch service for training, evaluation, prediction, export and benchmarks |
| [`chachak/`](./chachak) | Inference and evaluation pipelines, and the inference-bundle exporter |
| [`onnx_infer/`](./onnx_infer) | Runs exported ONNX detectors without the training code |
| [`trt_infer/`](./trt_infer) | The TensorRT counterpart, with pre- and postprocessing on the GPU |
| [`gpu_infer/`](./gpu_infer) | Optional faster runtime for the `chachak` pipelines that keeps the work on the GPU |
| [`inferlica/`](./inferlica) | Command-line evaluation of `.pt`, `.onnx` and `.engine` models, plus the benchmark harness |
| [`buildnode/`](./buildnode) | Service for other GPU machines: builds engines there and, as a full node, trains and evaluates too |
| [`deepstream/`](./deepstream) | Video evals through NVIDIA DeepStream 9.1, the DeepStream / Triton bundle builder, and its C++ plugins |
| [`pose_estimation_manual/`](./pose_estimation_manual) | Self-contained guide and code for the RTMO pose model |
| [`yt_pot_server/`](./yt_pot_server) | Helper image used for YouTube downloads |
| [`export.sh`](./export.sh) | Copies a complete deployment (code, data, images and volumes) to another machine |

## Quick start

You need:

- Linux with Docker and the Compose plugin (2.24 or newer for `docker-compose.front.yml`)
- An NVIDIA GPU and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for training and the AI services

**The defaults are for development on a trusted network.** See [Before you expose it](#before-you-expose-it).

Start the full stack:

```bash
git clone https://github.com/investitorLige/chachkalica.git
cd chachkalica
cp .env.example .env
docker compose up -d --build
docker compose exec web python manage.py createsuperuser
```

The first build is large: it includes CUDA, TensorRT and DeepStream images.

To run only the console and annotation side, without a GPU:

```bash
docker compose up -d --build web worker
```

Then open:

- Console: <http://localhost:9000/app/>
- Classic admin: <http://localhost:9000/admin/>
- Health checks: <http://localhost:9000/health> and, for the trainer, <http://localhost:8201/health>

Put each dataset in `chachkalica/data/source/<dataset>/`, with its images and a `classes.txt`. The [fleet manager README](./chachkalica/README.md) covers the annotation workflow.

**No datasets or model weights are included.** The SAM checkpoint is downloaded on first start. Vision-language and augmentation weights must be in `chachkalica/data/hf_cache` first; these commands show what is missing and how to get it:

```bash
docker compose exec web python manage.py fetch_vlm_weights
docker compose exec web python manage.py fetch_genaug_weights
```

People-first and person-gated pipelines also need your own person-detector checkpoint.

## Services

| Service | Role | Host port |
|---|---|---|
| `web` | Console, admin, API and annotation webhook | 9000 |
| `worker` | General background jobs (3 replicas) | – |
| `gpu-worker` | Follows running training and eval jobs (5 replicas) | – |
| `metrics-worker` | Scores finished video evals, one at a time | – |
| `scheduler` | Assigns queued jobs to free GPUs and reconnects interrupted ones | – |
| `camera-workers` | Hold the RTSP connections | – |
| `camera-inference` | Runs models on live camera frames | – |
| `trainer` | Training, evaluation, prediction and export (GPU) | 8201 |
| `ds-eval` | DeepStream video evals and engine builds (GPU) | – |
| `sam-backend` | SAM / Grounding-SAM pre-annotation (GPU) | 9090 |
| `vlm-backend` | Vision-language models (GPU) | 9091 |
| `genaug-backend` | Generative augmentation (GPU) | 9092 |
| `yt-pot-server` | YouTube download helper | – |
| `postgres` | Application state | 5433 |
| `redis` | Job queues and latest camera frames | 6379 |

Two more start only when you ask for their profile, and listen on localhost only:

| Service | Start with | Host port |
|---|---|---|
| `buildnode` | `docker compose --profile buildnode up -d buildnode` | 8300 |
| `deepstream` (Triton server) | `docker compose --profile deepstream up -d deepstream` | 8000–8002 |

The GPU services share the same cards, so large models can run out of memory if they run at the same time.

## How it fits together

```
 Label Studio (one per annotator) ──webhook──► web ──► Postgres
                                                │
                              Redis queues ◄────┘
                                    │
             worker · gpu-worker · metrics-worker
                                    │ HTTP
       ┌──────────────┬─────────────┼───────────────────┐
    trainer        ds-eval     SAM / VLM / genaug   build nodes
       └──────────────┴─────────────┘               (other GPU machines)
             shared files: chachkalica/data
```

- Django owns the datasets, annotators, jobs and results. The GPU services do the heavy work and are called over HTTP.
- `web`, the job workers and the GPU services mount `chachkalica/data/` at the same path, `/app/data`, so a file path means the same thing in each of them.
- A TensorRT engine only loads on a matching GPU architecture and TensorRT version. [Build nodes](./chachkalica/docs/build-nodes.md) exist so an engine can be built on the kind of machine that will run it.

### More than one machine

- **More GPUs:** install a [build node](./chachkalica/docs/build-nodes.md) on another machine and add it in the console. A full node can also train and evaluate.
- **Shared storage:** a [data machine](./chachkalica/docs/data-machine.md) holds the files, database and queues for several consoles. `docker-compose.front.yml` runs a console without GPU services.

## Configuration

Set these in `.env` next to `docker-compose.yml`:

| Variable | Default | Purpose |
|---|---|---|
| `DJANGO_ALLOWED_HOSTS` | `*` | Host names the console answers to |
| `DJANGO_CSRF_TRUSTED_ORIGINS` | `http://localhost:9000` | Addresses you log in from, such as `http://192.0.2.10:9000` |
| `FC_PORT` | `8201` | Trainer port; if you change it, also change `TRAINING_SERVICE_URL` in `docker-compose.yml` |
| `FC_MAX_CONCURRENT` | `1` | Training runs allowed at once on the trainer |
| `FC_SHM_SIZE` | `2gb` | Trainer shared memory; raise it for many data-loader workers |
| `RQ_WORKER_REPLICAS` | `3` | Number of general workers |
| `GPU_WORKER_REPLICAS` | `5` | Keep at least one more than the number of GPUs in the pool |
| `HF_HUB_OFFLINE` | `0` | Set to `1` on a machine without access to Hugging Face |

Only behind a proxy that inspects TLS traffic: `YT_DLP_NO_CHECK_CERTIFICATE=1` and `YT_POT_TLS_REJECT_UNAUTHORIZED=0` turn off certificate checks for video downloads.

### Before you expose it

The Compose file is not hardened for the internet. At a minimum:

- Set `DJANGO_DEBUG` to `"false"` and add a private `DJANGO_SECRET_KEY` in the `x-app` environment block of `docker-compose.yml`.
- Change the Postgres password, which is `fleet` in every service that uses it.
- Restrict `DJANGO_ALLOWED_HOSTS`.
- Close the published ports you don't need. Postgres, Redis, the trainer and the AI backends listen on all network interfaces.
- Remember that `web` and the workers mount the Docker socket, which gives them control of the host.

## Command-line use

Run a pipeline from its config, after pointing it at your own checkpoint and images:

```bash
python chachak/run.py chachak/configs/batch_detect.yaml
```

Evaluate a `.pt`, `.onnx` or `.engine` model on a YOLO-format dataset ([all flags](./inferlica/commands.md)):

```bash
python inferlica/cli.py <dataset> <model> --threshold 0.25
```

Both need the trainer's Python packages; see the [trainer README](./friendy_chachkalica/README.md).

## Development

Django tests, with the stack running:

```bash
docker compose exec web python manage.py test
```

Pipeline tests, in the trainer image:

```bash
docker compose run --rm -v "$PWD:/work" -w /work/chachak trainer \
    python -m unittest discover -s tests -p "test_*.py"
```

Rebuild the console after changing its source:

```bash
cd chachkalica/frontend
npm ci
npm run build
```

If you replace the person detector, regenerate its graphs and rebuild every build node. Nothing fails if you forget: new bundles just keep the old detector. The steps are in the [build node guide](./chachkalica/docs/build-nodes.md#when-the-person-model-changes).

## Data stays out of git

| Path | Contents |
|---|---|
| `chachkalica/data/source/` | Source datasets |
| `chachkalica/data/target/` | Annotation output |
| `chachkalica/data/training/` | Training configs, checkpoints and exports |
| `chachkalica/data/bundles/` | Inference bundles to run from the console |
| `chachkalica/data/hf_cache/` | Hugging Face weights |
| `models/` | Base weights and the person detector |

## Documentation

- [Fleet manager](./chachkalica/README.md) and its [operations manual](./chachkalica/manual.md)
- [All feature guides](./chachkalica/docs), including the [console](./chachkalica/docs/console.md)
- [Trainer](./friendy_chachkalica/README.md): config format, HTTP API and model adapters
- [Pipelines](./chachak/README.md)
- [Build nodes](./buildnode/README.md)
- [ONNX export contract](./onnx_infer/PLAN.md)

## License

Apache License 2.0. See [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE). Vendored code and model weights keep their own licenses.
