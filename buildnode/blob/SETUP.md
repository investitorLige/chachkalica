# chachkalica build node — setup

This folder turns a machine with an NVIDIA GPU into a **build node** for the
chachkalica box. Django sends it work over the LAN and the results come back to
Django. The node can:

- **train** models (including resume, and the person-crop stage),
- **evaluate** a model on a dataset, plain or through a chachak pipeline,
- **evaluate** a model on a video test set,
- **compile** TensorRT engines / infer bundles for its own GPU.

Finished models, metrics and predictions all go back to the Django box. The node
keeps only a **cache of inputs** (datasets, base weights) so the next job does not
upload them again. Job output is deleted from the node once Django has it.

## 1. Install (once per machine, and again to upgrade)

You need:

- Docker
- The **NVIDIA Container Toolkit**, so containers can see the GPU. Check it with
  `docker run --rm --gpus all ubuntu nvidia-smi`. If that fails, install the
  toolkit, then run
  `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
- About 30 GB free for the image, plus room for the dataset cache.

Then:

```bash
tar xf chachkalica-node-*.tar
cd chachkalica-node
sudo ./install.sh
```

The script loads the image, starts a container named `chachkalica-node` on
port **8300** (it restarts on its own after a reboot), waits until it answers, and
prints this machine's IP addresses.

## 2. Register it in Django (on the chachkalica box)

**Training → Build nodes → Add.** Type the IP into **Address** and save. You can
leave the name and token blank. Saving pings the node, and the GPU, TensorRT and
compute columns fill in.

## 3. Use it

| What | Where |
| --- | --- |
| Train | **Training runs** → select → **Run on build node…** (start fresh or resume) |
| Dataset eval | **Base / Pipeline evals** → select → **Run on build node…** |
| Video eval | **Video eval runs** → select → **Run on build node…** |
| Engine / bundle | **Trained models → Export to TensorRT… → Build on** |

Each node runs one job at a time. To keep several nodes busy, send different
jobs to different nodes. "Launch / relaunch on trainer service" always runs on
the Django box's own GPU.

While a training runs, Django copies the run directory back every 10 minutes
(`last.pt`, metrics, logs). If the node dies, **Resume** works from the latest
copy, on this node, another node, or the Django box.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Ping says *connection refused / timed out* | Firewall: the Django box must reach this machine on TCP 8300. |
| `status: degraded` | The container cannot see the GPU. Fix the NVIDIA Container Toolkit, then `docker restart chachkalica-node`. |
| `401` | The node was built with a different token. Rebuild the tar on the Django box, or paste this node's token into the node's **Token** field. Get it with `docker exec chachkalica-node printenv BUILDNODE_TOKEN`. |
| Disk filling up | **Build nodes → Clear compute cache on selected nodes** (refused while a job runs). |

Logs: `docker logs -f chachkalica-node`. Per-job logs are in
`/var/lib/buildnode/logs` inside the container.
