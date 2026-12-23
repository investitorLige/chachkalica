#!/bin/bash
# Build the ENGINE node image (buildnode/Dockerfile.engines: DeepStream/Triton
# engines + VMS bundles only) and pack it, with its installer, into ONE tar you
# carry to the GPU machine whose engines you need:
#
#   buildnode/make_engine_blob.sh      # -> dist/chachkalica-engine-node-<date>.tar
#
# On that machine:  tar xf chachkalica-engine-node-<date>.tar && cd chachkalica-engine-node && sudo ./install.sh
# Then in Django (Training -> Build nodes -> Add) type its IP. It is never
# scheduled for training (it has no trainer); pick it under "Build engine on"
# when exporting a DeepStream/Triton (VMS) bundle.
#
# KIT=1 packs a few-MB source kit instead, and install.sh builds the image on
# the target (it pulls NVIDIA's base there).
#
# The image is large (~20 GB: it is NVIDIA's DeepStream image). Same token as the
# full nodes (chachkalica/data/buildnode/node_token).
set -euo pipefail

cd "$(dirname "$0")/.."
REPO=$PWD
IMAGE=${IMAGE:-chachkalica-engine-node:latest}
STAMP=$(date +%Y%m%d-%H%M)
OUT_DIR=$REPO/dist
STAGE=$OUT_DIR/chachkalica-engine-node
BLOB=$OUT_DIR/chachkalica-engine-node-$STAMP.tar

TOKEN_FILE=$REPO/chachkalica/data/buildnode/node_token
if [ ! -s "$TOKEN_FILE" ]; then
  mkdir -p "$(dirname "$TOKEN_FILE")"
  python3 -c 'import secrets; print(secrets.token_hex(20))' > "$TOKEN_FILE"
  chmod 600 "$TOKEN_FILE"
  echo "generated a new node token in $TOKEN_FILE"
fi
TOKEN=$(tr -d '[:space:]' < "$TOKEN_FILE")

# KIT=1: no image, just the build folder + installer (a few MB). install.sh then
# builds the image on the target machine (it needs internet to pull the base).
if [ "${KIT:-0}" = 1 ]; then
  KIT_STAGE=$OUT_DIR/chachkalica-engine-node
  KIT_BLOB=$OUT_DIR/chachkalica-engine-node-src-$STAMP.tar.gz
  rm -rf "$KIT_STAGE"
  mkdir -p "$KIT_STAGE/build/deepstream"
  cp buildnode/blob/install_engines.sh "$KIT_STAGE/install.sh"
  chmod +x "$KIT_STAGE/install.sh"
  echo "$IMAGE" > "$KIT_STAGE/IMAGE"
  (umask 077; echo "$TOKEN" > "$KIT_STAGE/NODE_TOKEN")
  git rev-parse --short HEAD > "$KIT_STAGE/REVISION" 2>/dev/null || true
  cp buildnode/Dockerfile.engines "$KIT_STAGE/build/"
  tar -C "$REPO" --exclude=__pycache__ --exclude='*.pyc' -cf - \
      buildnode friendy_chachkalica deepstream/requirements.txt deepstream/dsrunner \
    | tar -C "$KIT_STAGE/build" -xf -
  tar -czf "$KIT_BLOB" -C "$OUT_DIR" chachkalica-engine-node
  rm -rf "$KIT_STAGE"
  echo "done: $KIT_BLOB ($(du -h "$KIT_BLOB" | cut -f1))"
  echo "on the GPU machine: tar xzf $(basename "$KIT_BLOB") && cd chachkalica-engine-node && sudo ./install.sh"
  exit 0
fi

docker build -f buildnode/Dockerfile.engines \
  --build-arg BUILDNODE_TOKEN="$TOKEN" \
  -t "$IMAGE" .

if [ "${NO_PACK:-0}" = 1 ]; then
  echo "built $IMAGE (NO_PACK=1: not packing a blob)"
  exit 0
fi

if command -v pigz >/dev/null; then GZ="pigz -1"; else GZ="gzip -1"; fi
rm -rf "$STAGE"
mkdir -p "$STAGE"
cp buildnode/blob/install_engines.sh "$STAGE/install.sh"
chmod +x "$STAGE/install.sh"
echo "$IMAGE" > "$STAGE/IMAGE"
git rev-parse --short HEAD > "$STAGE/REVISION" 2>/dev/null || true

echo "saving $IMAGE (large; this takes a while)..."
docker save "$IMAGE" | $GZ > "$STAGE/image.tar.gz"

tar -cf "$BLOB" -C "$OUT_DIR" chachkalica-engine-node
rm -rf "$STAGE"

echo
echo "done: $BLOB ($(du -h "$BLOB" | cut -f1))"
echo "copy it to the GPU machine, then:"
echo "  tar xf $(basename "$BLOB") && cd chachkalica-engine-node && sudo ./install.sh"
