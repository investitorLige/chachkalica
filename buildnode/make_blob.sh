#!/bin/bash
# Build the FULL build node image and pack it, with its installer, into ONE tar
# you carry to another GPU machine:
#
#   buildnode/make_blob.sh            # -> dist/chachkalica-node-<date>.tar
#
# The blob also carries the DeepStream runner for tracked video evals
# (deepstream/Dockerfile.node) as a small build folder, ds/: install.sh builds it
# on the node, pulling NVIDIA's public DeepStream base image (~30 GB) there. For
# a node with no internet, DS_IMAGE=1 saves the built image into the blob instead
# (~20 GB more to carry). NO_DS=1 leaves DeepStream out.
#
# On the other machine:  tar xf chachkalica-node-<date>.tar && cd chachkalica-node && sudo ./install.sh
# Then in Django (Training -> Build nodes -> Add) type that machine's IP. That is all.
#
# The token Django presents is generated once, here, into
# chachkalica/data/buildnode/node_token (the web/worker containers read it from
# /app/data/buildnode/node_token) and baked into the image, so a node registered
# with a blank token field just works.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO=$PWD
TRAINER_IMAGE=${TRAINER_IMAGE:-chackalica-trainer:latest}
IMAGE=${IMAGE:-chachkalica-node:latest}
DS_IMAGE_NAME=${DS_IMAGE_NAME:-chachkalica-node-ds:latest}
STAMP=$(date +%Y%m%d-%H%M)
OUT_DIR=$REPO/dist
STAGE=$OUT_DIR/chachkalica-node
BLOB=$OUT_DIR/chachkalica-node-$STAMP.tar

# ── the shared token ────────────────────────────────────────────────────────
TOKEN_FILE=$REPO/chachkalica/data/buildnode/node_token
if [ ! -s "$TOKEN_FILE" ]; then
  mkdir -p "$(dirname "$TOKEN_FILE")"
  python3 -c 'import secrets; print(secrets.token_hex(20))' > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
  echo "generated a new node token in $TOKEN_FILE"
fi
TOKEN=$(tr -d '[:space:]' < "$TOKEN_FILE")

# ── inputs the image needs ──────────────────────────────────────────────────
for f in detector.onnx detector.meta.json detector.trt.onnx detector.trt.meta.json; do
  [ -s "models/people/$f" ] || {
    echo "missing models/people/$f — generate the person graphs first (buildnode/README.md)" >&2
    exit 1
  }
done

if ! docker image inspect "$TRAINER_IMAGE" >/dev/null 2>&1; then
  echo "no $TRAINER_IMAGE yet; building the trainer image"
  docker compose build trainer
fi

# ── build ───────────────────────────────────────────────────────────────────
docker build -f buildnode/Dockerfile.full \
  --build-arg TRAINER_IMAGE="$TRAINER_IMAGE" \
  --build-arg BUILDNODE_TOKEN="$TOKEN" \
  -t "$IMAGE" .

# The DeepStream runner, built here too: proves the Dockerfile and the pins
# still resolve before anyone carries the blob (the pip layer is shared with
# the ds-eval service's image, so it is cached).
if [ "${NO_DS:-0}" != 1 ]; then
  docker build -f deepstream/Dockerfile.node -t "$DS_IMAGE_NAME" .
fi

# ── pack ────────────────────────────────────────────────────────────────────
if command -v pigz >/dev/null; then GZ="pigz -1"; else GZ="gzip -1"; fi
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp buildnode/blob/install.sh buildnode/blob/update_ds.sh buildnode/blob/SETUP.md "$STAGE/"
chmod +x "$STAGE/install.sh" "$STAGE/update_ds.sh"
# For an image-generation box: the writer its scripts use (docs/synthetic-runs.md).
cp buildnode/synth_kit/chk_synth.py buildnode/synth_kit/chk_runner.py buildnode/synth_kit/RUNNER.md \
   buildnode/synth_kit/chk_generate.py buildnode/synth_kit/chk_score.py buildnode/synth_kit/chk_train.py "$STAGE/"
echo "$IMAGE" > "$STAGE/IMAGE"
if [ "${NO_DS:-0}" != 1 ]; then
  echo "$DS_IMAGE_NAME" > "$STAGE/DS_IMAGE"
  mkdir -p "$STAGE/ds"
  cp deepstream/Dockerfile.node "$STAGE/ds/Dockerfile"
  tar -C "$REPO" --exclude=__pycache__ --exclude='*.pyc' -cf - deepstream friendy_chachkalica \
    | tar -C "$STAGE/ds" -xf -
  if [ "${DS_IMAGE:-0}" = 1 ]; then
    echo "saving $DS_IMAGE_NAME (large; this takes a while)..."
    docker save "$DS_IMAGE_NAME" | $GZ > "$STAGE/ds-image.tar.gz"
  fi
fi
git rev-parse --short HEAD > "$STAGE/REVISION" 2>/dev/null || true

echo "saving $IMAGE (this takes a few minutes)..."
docker save "$IMAGE" | $GZ > "$STAGE/image.tar.gz"

# Plain tar around an already-gzipped image: compressing twice buys nothing.
tar -cf "$BLOB" -C "$OUT_DIR" chachkalica-node
rm -rf "$STAGE"

echo
echo "done: $BLOB ($(du -h "$BLOB" | cut -f1))"
echo "copy it to the GPU machine, then:"
echo "  tar xf $(basename "$BLOB") && cd chachkalica-node && sudo ./install.sh"
