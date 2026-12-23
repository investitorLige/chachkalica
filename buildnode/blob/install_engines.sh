#!/bin/bash
# Install (or upgrade) a chachkalica ENGINE node on THIS machine: it builds
# DeepStream/Triton TensorRT engines and VMS bundles for this GPU, nothing else.
#
#   sudo ./install.sh
#
# Needs: Docker, and the NVIDIA Container Toolkit so the container can see the GPU.
# Safe to re-run: an upgrade keeps the node's work volume (parser cache).
set -euo pipefail
cd "$(dirname "$0")"

NAME=${NODE_CONTAINER:-chachkalica-engine-node}
PORT=${NODE_PORT:-8300}
IMAGE=$(cat IMAGE 2>/dev/null || echo chachkalica-engine-node:latest)

say() { printf '\n== %s\n' "$*"; }

command -v docker >/dev/null || { echo "Docker is not installed." >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Cannot talk to Docker (run with sudo, or add yourself to the docker group)." >&2; exit 1; }
if ! docker info 2>/dev/null | grep -qi nvidia; then
  echo "WARNING: Docker reports no NVIDIA runtime. Install the NVIDIA Container Toolkit,"
  echo "         then: sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
  echo "         Continuing — the node will start but report 'degraded' until it sees a GPU."
fi

if [ -f image.tar.gz ]; then
  # DeepStream 9.1 / TensorRT 10.16 run on CUDA 13: the host driver must be >= 580.
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
if [ -n "$DRIVER" ] && [ "${DRIVER%%.*}" -lt 580 ] 2>/dev/null; then
  echo "WARNING: NVIDIA driver $DRIVER is too old: DeepStream 9.1 / TensorRT 10.16 need 580 or newer." >&2
  echo "         The node will install, but every engine build fails (CUDA error 35) until the driver is upgraded." >&2
fi

say "loading $IMAGE (large, a few minutes)"
  gunzip -c image.tar.gz | docker load
elif [ -f build/Dockerfile.engines ]; then
  # Source kit (make_engine_blob.sh KIT=1): build the image here. Pulls NVIDIA's
  # DeepStream 9.1 image the first time (~20 GB, needs internet to nvcr.io).
  say "building $IMAGE here (pulls the DeepStream 9.1 base the first time: ~20 GB)"
  docker build -f build/Dockerfile.engines \
    --build-arg BUILDNODE_TOKEN="$(tr -d '[:space:]' < NODE_TOKEN)" \
    -t "$IMAGE" build
else
  echo "Neither image.tar.gz nor build/ next to this script: incomplete blob." >&2
  exit 1
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  say "replacing the existing $NAME container (the work volume is kept)"
  docker rm -f "$NAME" >/dev/null
fi
if command -v ss >/dev/null && ss -ltnH 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$PORT\$"; then
  echo "Port $PORT is already in use on this machine (a full node?)." >&2
  echo "Re-run with NODE_PORT=<other port> and add the node in Django as <ip>:<port>." >&2
  exit 1
fi

say "starting $NAME on port $PORT"
docker run -d --name "$NAME" \
  --gpus all \
  --restart unless-stopped \
  -p "$PORT:8300" \
  -v chachkalica-engine-node-work:/var/lib/buildnode \
  "$IMAGE" >/dev/null

say "waiting for it to answer"
TOKEN=$(docker exec "$NAME" printenv BUILDNODE_TOKEN 2>/dev/null || true)
body=""
for _ in $(seq 1 60); do
  if body=$(curl -sf -H "Authorization: Bearer $TOKEN" "http://127.0.0.1:$PORT/health" 2>/dev/null); then
    break
  fi
  body=""
  sleep 2
done
if [ -z "$body" ]; then
  echo "The node did not answer within two minutes. Its log:" >&2
  docker logs --tail 50 "$NAME" >&2
  exit 1
fi

python3 - "$body" <<'PY' 2>/dev/null || echo "$body"
import json, sys
h = json.loads(sys.argv[1])
print(f"  status:  {h.get('status')}   role: {h.get('role')}")
print(f"  gpu:     {h.get('gpu_name')} (compute {h.get('compute_capability')}, driver {h.get('driver_version')})")
t = h.get("triton") or {}
if t.get("probing"):
    print("  engines: still checking TensorRT (takes a few seconds)")
else:
    print(f"  engines: {'yes, TensorRT ' + str(t.get('tensorrt_version')) if t.get('available') else 'NO: ' + str(t.get('error'))}")
    print(f"  VMS bundles: {'yes' if t.get('bundle') else 'NO: ' + str(t.get('bundle_error'))}")
if h.get("status") != "ok":
    print("  -> 'degraded' means the container cannot see the GPU: check the NVIDIA Container Toolkit.")
PY

say "done"
echo "In Django: Training -> Build nodes -> Add, and type one of these into 'Address':"
for ip in $(hostname -I 2>/dev/null); do
  case "$ip" in *:*) continue ;; esac
  echo "  $ip$([ "$PORT" = 8300 ] || echo ":$PORT")"
done
echo
echo "  docker logs -f $NAME      # what the node is doing"
echo "  docker rm -f $NAME && docker volume rm chachkalica-engine-node-work   # remove it"
