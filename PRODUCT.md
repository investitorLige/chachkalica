# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

- **Front:** a new React + TypeScript single-page app built with shadcn/ui (the user chose this over restyling the Django templates). It lives in `chachkalica/frontend/` and is served same-origin by Django, so session auth and CSRF work unchanged.
- **Back:** Django stays the system of record. It exposes plain JSON endpoints under `/api/` (no DRF). Per-project sections are passed as a parameter and scoped through the existing `admin_sections` machinery.
- **Migration:** the classic `/admin/` keeps running alongside. Any capability not yet rebuilt in the app links out to its classic page, so nothing is ever unreachable.

## Users

- **ML engineers.** They train detectors, run evals, slice the results by annotation tags, compare architectures, and build inference bundles for deployment machines.
- **Annotation ops.** They provision per-annotator Label Studio instances, define annotation tags, monitor the fleet, back up labels, and export datasets.

Annotators work only inside Label Studio and do not use this console. Customers and other outside parties never see it.

## Product Purpose

Chachkalica is the team's internal console for the whole object-detection workflow, mostly PPE detection (helmets, vests, people). Every capability on the current admin panel is in scope, and none of them is the single headline feature:

- annotator fleet and Label Studio provisioning, annotation tags, label backups, and COCO export;
- training jobs (RetinaNet, RT-DETR, RF-DETR, YOLOX) run on the `friendy_chachkalica` trainer;
- evals, dataset inference, video evals, tag analytics (per-tag tables, cross-tabs, curves, drivers), and pipeline configs (`chachak`);
- inference bundles (PT, ONNX, TensorRT), build nodes, and bundle benchmarks (the "Arch console");
- cameras with live preview and live inference, VLM runs, generative augmentation, and the marketing studio.

Success means engineers and ops can do and read all of this faster and more pleasantly than they can in stock Django admin.

## Operating Context

- The console is a Django app (`chachkalica/`) served at `:9000/admin/`, with RQ workers for long jobs. It runs alongside a FastAPI trainer, Postgres, and Redis via the root `docker-compose.yml`.
- Each project gets its own admin section (`/admin/s/<slug>/`, from the `admin_sections` app), plus the main admin and the global Arch console.
- Most work is long-running: jobs are queued, then watched through status badges and polling.
- The current UI is Django admin templates with a dark `fleet-theme.css` and many inline styles.

## Capabilities and Constraints

- The console is internal only. Density and technical precision come before presentation polish.
- The user wants "the things on admin to be on a prettier front". The decision is a new React + shadcn app (see Stack).
- **Rebuild priority:** first eval and tag analytics, training, fleet and datasets, and bundles, cameras and video. Marketing studio, generative augmentation and VLM come last.
- Function, data, and workflows of the existing admin must be preserved whatever the front becomes.
- Terminology to keep: fleet, section, tags (frame-wide and box-wide), eval, pipeline, bundle, build node, measures.

## Brand Commitments

- **Keep the green identity.** Green is part of who the team is, so the new front evolves it rather than replacing it.
- The product name is Chachkalica. The current admin brands itself "Chachkalica Fleet".

## Evidence on Hand

- Feature documentation is in `chachkalica/docs/*.md` (one file per capability) and in `chachkalica/manual.md`.
- There are no customer-facing assets, testimonials, or metrics, and none should be invented.

## Product Principles

1. **Everything on the admin, nothing lost.** A prettier front is only a win if every existing capability survives it.
2. **Built for operators.** Scanability, dense data, and fast paths come before decoration, because the users are experts doing repeated work.
3. **Show job state honestly.** Long-running jobs, queues, and failures should always be visible and easy to read.
4. **Make results easy to interrogate.** Metrics, slices, and curves should invite drilling down, not just display a number.
