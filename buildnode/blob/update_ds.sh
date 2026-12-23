#!/bin/bash
# Update ONLY a node's DeepStream runner (chachkalica-node-ds) to the code in
# ./ds, without touching the node container or its caches:
#
#   sudo ./update_ds.sh
#
# Made by buildnode/make_ds_update.sh (a few MB, vs. the full node blob). The
# NVIDIA base image is already on the node from the first install, so this is a
# rebuild of the thin layers on top. Refuses while a DeepStream eval is running
# there (FORCE=1 to replace it anyway; Django resumes the run from its finished
# clips).
set -euo pipefail
cd "$(dirname "$0")"

DS_NAME=${NODE_DS_CONTAINER:-chachkalica-node-ds}
DS_PORT=${NODE_DS_PORT:-8210}
DS_IMAGE=$(cat DS_IMAGE 2>/dev/null || echo chachkalica-node-ds:latest)

say() { printf '\n== %s\n' "$*"; }

if body=$(curl -sf "http://127.0.0.1:$DS_PORT/health" 2>/dev/null); then
  running=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("running") or "")' "$body" 2>/dev/null || true)
  if [ -n "$running" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "DeepStream eval $running is running on this node; stop it in Django first (or FORCE=1)." >&2
    exit 1
  fi
fi

say "building $DS_IMAGE from ./ds"
docker build -t "$DS_IMAGE" ds

say "restarting $DS_NAME on 127.0.0.1:$DS_PORT"
docker rm -f "$DS_NAME" >/dev/null 2>&1 || true
# Same as install.sh: the node's volumes at the same paths, loopback only.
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

for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$DS_PORT/health" >/dev/null 2>&1; then
    say "done: $(curl -sf "http://127.0.0.1:$DS_PORT/health")"
    exit 0
  fi
  sleep 2
done
echo "The runner did not answer within two minutes:" >&2
docker logs --tail 40 "$DS_NAME" >&2
exit 1
