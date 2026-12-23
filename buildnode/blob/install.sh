#!/bin/bash
# Install (or upgrade) a chachkalica build node on THIS machine.
#
#   sudo ./install.sh
#
# Needs: Docker, and the NVIDIA Container Toolkit so containers can see the GPU.
# Loads the image that sits next to this script, (re)creates the container, waits
# for it to answer, and prints the address to type into Django. Safe to re-run:
# an upgrade keeps the node's cache volumes.
set -euo pipefail
cd "$(dirname "$0")"

NAME=${NODE_CONTAINER:-chachkalica-node}
PORT=${NODE_PORT:-8300}
# The trainer inside the node, on this machine's loopback (host networking).
TRAINER_PORT=${NODE_TRAINER_PORT:-8200}
SHM=${NODE_SHM:-8g}
IMAGE=$(cat IMAGE 2>/dev/null || echo chachkalica-node:latest)
# The DeepStream runner for tracked video evals: a second container beside the
# node, on this machine's loopback only. Present when the blob carries ds/.
DS_NAME=${NODE_DS_CONTAINER:-chachkalica-node-ds}
DS_PORT=${NODE_DS_PORT:-8210}
DS_IMAGE=$(cat DS_IMAGE 2>/dev/null || true)
# Synthetic image runs: on the image-generation box, the folder runs are delivered
# to (one sub-folder per run, each with run.json + frames.jsonl — see
# chachkalica/docs/synthetic-runs.md). Mounted read-only; Django lists and migrates
# them. Empty = no synthetic runs on this machine.
SYNTH_DIR=${NODE_SYNTH_DIR:-}
# Launching runs from Chackalica: a read-write folder the node drops jobs into and
# chk_runner.py (on this host, as the engineer) picks them up from. Created on an
# image-generation box when NODE_SYNTH_DIR is set.
SPOOL_DIR=${NODE_SYNTH_SPOOL:-}

say() { printf '\n== %s\n' "$*"; }

command -v docker >/dev/null || { echo "Docker is not installed." >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Cannot talk to Docker (run with sudo, or add yourself to the docker group)." >&2; exit 1; }

if ! docker info 2>/dev/null | grep -qi nvidia; then
  echo "WARNING: Docker reports no NVIDIA runtime. Install the NVIDIA Container Toolkit"
  echo "         (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/),"
  echo "         then: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
  echo "         Continuing — the node will start but report 'degraded' until it sees a GPU."
fi

# An upgrade keeps the folder the running node already serves, unless told otherwise.
if [ -z "$SYNTH_DIR" ] && docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  SYNTH_DIR=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/synth"}}{{.Source}}{{end}}{{end}}' "$NAME" 2>/dev/null || true)
fi
if [ -z "$SPOOL_DIR" ] && docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  SPOOL_DIR=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/synth-spool"}}{{.Source}}{{end}}{{end}}' "$NAME" 2>/dev/null || true)
fi
if [ -n "$SYNTH_DIR" ]; then
  [ -d "$SYNTH_DIR" ] || { echo "NODE_SYNTH_DIR=$SYNTH_DIR is not a directory." >&2; exit 1; }
  SYNTH_DIR=$(cd "$SYNTH_DIR" && pwd)
  SPOOL_DIR=${SPOOL_DIR:-/var/lib/chachkalica-synth}
fi
if [ -n "$SPOOL_DIR" ]; then
  mkdir -p "$SPOOL_DIR/jobs"
  # The runner runs as the engineer (the user who ran sudo), the node as root.
  OWNER=${SUDO_USER:-$(id -un)}
  chown "$OWNER" "$SPOOL_DIR" "$SPOOL_DIR/jobs" 2>/dev/null || true
  chmod 1777 "$SPOOL_DIR/jobs"
  chmod 755 "$SPOOL_DIR"
fi

say "loading $IMAGE (a few minutes)"
gunzip -c image.tar.gz | docker load

if [ -n "$DS_IMAGE" ]; then
  if [ -f ds-image.tar.gz ]; then
    say "loading $DS_IMAGE (large, a while)"
    gunzip -c ds-image.tar.gz | docker load
  else
    say "building $DS_IMAGE here (pulls NVIDIA's DeepStream 9.1 image the first time: ~30 GB)"
    docker build -t "$DS_IMAGE" ds
  fi
  if docker ps -a --format '{{.Names}}' | grep -qx "$DS_NAME"; then
    docker rm -f "$DS_NAME" >/dev/null
  fi
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  say "replacing the existing $NAME container (cache volumes are kept)"
  docker rm -f "$NAME" >/dev/null
fi
# Host networking: the node listens on this machine's own ports, so they must be free.
port_taken() {
  if command -v ss >/dev/null; then
    ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"
  else
    docker ps --format '{{.Ports}}' | grep -q ":$1->"
  fi
}
if port_taken "$PORT"; then
  echo "Port $PORT is already in use on this machine (an older slim build node?)." >&2
  echo "Stop whatever holds it, or re-run with NODE_PORT=<other port>." >&2
  exit 1
fi
if [ -n "$DS_IMAGE" ] && port_taken "$DS_PORT"; then
  echo "Port $DS_PORT (the node's DeepStream runner, loopback) is already in use on this machine." >&2
  echo "Re-run with NODE_DS_PORT=<other port>." >&2
  exit 1
fi
if port_taken "$TRAINER_PORT"; then
  echo "Port $TRAINER_PORT (the node's internal trainer) is already in use on this machine." >&2
  echo "Re-run with NODE_TRAINER_PORT=<other port>." >&2
  exit 1
fi

say "starting $NAME on port $PORT"
# --network host: multi-GPU (DDP) training between machines needs NCCL to bind the
# real LAN address and accept connections on ephemeral ports, which a published
# port cannot give it. The node service then listens on $PORT of this machine,
# its trainer on 127.0.0.1:$TRAINER_PORT. Open the firewall between the GPU
# machines as described in chachkalica/docs/build-nodes.md ("Multi-GPU runs").
docker run -d --name "$NAME" \
  --gpus all \
  --restart unless-stopped \
  --shm-size "$SHM" \
  --network host \
  -e BUILDNODE_PORT="$PORT" \
  -e FC_PORT="$TRAINER_PORT" \
  -e BUILDNODE_TRAINER_URL="http://127.0.0.1:$TRAINER_PORT" \
  ${DS_IMAGE:+-e BUILDNODE_DS_URL="http://127.0.0.1:$DS_PORT"} \
  -v chachkalica-node-data:/app/data \
  -v chachkalica-node-models:/app/models \
  -v chachkalica-node-work:/var/lib/buildnode \
  ${SYNTH_DIR:+-v "$SYNTH_DIR:/synth:ro"} \
  ${SPOOL_DIR:+-v "$SPOOL_DIR:/synth-spool"} \
  "$IMAGE" >/dev/null

if [ -n "$DS_IMAGE" ]; then
  say "starting $DS_NAME (DeepStream runner) on 127.0.0.1:$DS_PORT"
  # Same volumes at the same paths as the node: it reads the clips, ONNX and
  # engines Django stages through the node, and writes the prediction files the
  # node sends back. Loopback only: it has no auth of its own.
  docker run -d --name "$DS_NAME" \
    --gpus all \
    --restart unless-stopped \
    --network host \
    --shm-size 2g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -e DS_EVAL_HOST=127.0.0.1 \
    -e DS_EVAL_PORT="$DS_PORT" \
    -v chachkalica-node-data:/app/data \
    -v chachkalica-node-models:/app/models \
    "$DS_IMAGE" >/dev/null
fi

say "waiting for it to answer"
TOKEN=$(docker exec "$NAME" printenv BUILDNODE_TOKEN 2>/dev/null || true)
for _ in $(seq 1 60); do
  if body=$(curl -sf -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:$PORT/health" 2>/dev/null); then
    break
  fi
  sleep 2
done
if [ -z "${body:-}" ]; then
  echo "The node did not answer within two minutes. Its log:" >&2
  docker logs --tail 50 "$NAME" >&2
  exit 1
fi

python3 - "$body" <<'PY' 2>/dev/null || echo "$body"
import json, sys
h = json.loads(sys.argv[1])
c = h.get("compute") or {}
print(f"  status:   {h.get('status')}")
print(f"  gpu:      {h.get('gpu_name')}  (TensorRT {h.get('tensorrt_version')})")
print(f"  trainer:  {'up' if (c.get('trainer') or {}).get('reachable') else 'NOT reachable'}")
d = c.get("deepstream") or {}
if d.get("installed"):
    print(f"  deepstream: {'up' if d.get('reachable') else 'not answering yet (it can take a minute): docker logs chachkalica-node-ds'}")
sy = h.get("synth") or {}
if sy.get("enabled"):
    print(f"  synthetic runs: {sy.get('runs')} folder(s) under {sy.get('root')} (read-only)")
    jb = sy.get("jobs") or {}
    if jb.get("enabled"):
        print(f"  launching:  spool ready; runner {'up' if (jb.get('runner') or {}).get('alive') else 'not running yet (start chk_runner.py, see RUNNER.md)'}")
if h.get("status") != "ok":
    print("  -> 'degraded' means the container cannot see the GPU: check the NVIDIA Container Toolkit.")
PY

say "done"
echo "In Django: Training -> Build nodes -> Add, and type one of these into 'Address':"
for ip in $(hostname -I 2>/dev/null); do
  case "$ip" in *:*) continue ;; esac   # skip IPv6
  echo "  $ip"
done
if [ -n "$SYNTH_DIR" ]; then
  echo "This is an image-generation box: untick 'in GPU pool' on its Build node row,"
  echo "or the pool will schedule trainings and evals onto this GPU."
  echo
  echo "To launch runs from Chackalica, start the runner as yourself (not root), e.g.:"
  echo "  python3 $(pwd)/chk_runner.py --spool $SPOOL_DIR --delivery $SYNTH_DIR \\"
  echo "      --generate 'python3 chk_generate.py --params {params}' --score 'python3 chk_score.py --params {params}' \\"
  echo "      --train 'python3 chk_train.py --params {params}'"
  echo "See RUNNER.md for running it as a service."
fi
[ "$PORT" = 8300 ] || echo "(with :$PORT on the end, since this node is not on the default port)"
echo
echo "Useful later:"
echo "  docker logs -f $NAME          # what the node is doing"
echo "  docker restart $NAME          # restart it"
[ -n "$DS_IMAGE" ] && echo "  docker logs -f $DS_NAME       # the DeepStream runner"
echo "  docker rm -f $NAME && docker volume rm chachkalica-node-data chachkalica-node-models chachkalica-node-work   # remove it and its cache"
