# Label Studio Module Docs

This module manages Label Studio projects and imports image tasks.

## Files

- `label-studio.py`: CLI and Label Studio API/project orchestration.
- `fleet.py`: per-annotator container fleet management.
- `ml_backends/sam/`: interactive SAM + text-prompt Grounding-SAM ML backend.
- `configs/instance/`: Label Studio instance connection/runtime configs.
- `configs/project/`: project configs.

## Python

Use the module-local virtualenv:

```bash
.venv/bin/python
```

Do not rely on system Python/pip for this module.

## Quick Local Smoke Test

```bash
.venv/bin/python -m py_compile label-studio.py fleet.py

.venv/bin/python label-studio.py start

printf 'Mock PPE Dataset\n' | .venv/bin/python label-studio.py \
  --project-config configs/project/mock.yaml \
  create-project

docker rm -f label-studio
```

The cleanup command removes only the container. It does not delete the Docker volume.

## More

- [Console](console.md): the React front at `/app/`. Every admin model, a live job feed, and live training curves, backed by the existing ModelAdmins
- [Operations Manual](../manual.md) — full flow + recovery runbook
- [Configuration](configuration.md)
- [Commands](commands.md)
- [Annotator Fleet](annotator-fleet.md)
- [Annotation Tags](annotation-tags.md) — the extra questions annotators answer beyond the boxes: frame-wide and box-wide tags, compiled into every project's labeling interface
- [Tag Analytics](tag-analytics.md) — re-score any eval over the slices its annotation tags define: per-tag tables, cross-tabs, and arbitrary intersections, with no second inference pass
- [Video Evals](video-evals.md) — score a model over a test set of clips, every prediction kept so alert rules and confidence can be swept afterwards; negative clips give false alarms with no labels
- [Camera Live Preview](camera-live-preview.md) — RTSP cameras + MJPEG preview via Redis
- [Camera Live Inference](camera-live-inference.md) — running a model on a camera's live frames
- [Pipeline Metadata](pipeline-metadata.md) — a model carries the pipeline it was trained through, in every format; every action prefills from it
- [Infer Bundles](infer-bundles.md) — drop a self-contained bundle in `data/bundles` and run it from any inference form; what "Sync bundle" checks
- [Build Nodes](build-nodes.md) — register other GPU machines and compile TensorRT engines/bundles on them, so a bundle is valid on the GPU it will actually run on
- [Dataset Inference Runs](dataset-inference.md) — run any model format over a dataset's images and measure its real per-frame cost: the model's own clock, the round trip, and where the frame goes
- [Bundle Benchmarks](bundle-benchmarks.md) — measure an exported bundle on real frames: latency percentiles, throughput, GPU memory, and where the frame budget actually goes
- [Marketing Renders](marketing-videos.md) — the second inference action: styled, watchable boxes, a one-frame preview, and a delivery-sized file
- [Marketing Studio](marketing-studio.md) — the same renderer as its own section: own video library, own bundle root, own presets, bundles only
- [VLM Live Inference](vlm-live-inference.md) — running a vision-language model over a video and watching its commentary arrive
- [VLM Dataset Runs](vlm-dataset-runs.md) — running a VLM over a whole dataset and scoring its answers against the labels
- [Generative Augmentation](generative-augmentation.md) — prompt FireRed-Image-Edit in a studio with previews, then build a validated, labelled augmented dataset
- [.pt Bundles](pt-bundles.md) — export a checkpoint plus its full catalog/pipeline/training provenance as one `.tar.gz`, to catalog on another machine
