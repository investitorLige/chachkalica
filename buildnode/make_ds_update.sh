#!/bin/bash
# Pack just the DeepStream runner's code for nodes already installed from a full
# blob (buildnode/make_blob.sh):
#
#   buildnode/make_ds_update.sh     # -> dist/chachkalica-node-ds-update-<date>.tar (a few MB)
#
# On the node:  tar xf chachkalica-node-ds-update-<date>.tar && cd chachkalica-node-ds-update && sudo ./update_ds.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
STAMP=$(date +%Y%m%d-%H%M)
OUT_DIR=$REPO/dist
STAGE=$OUT_DIR/chachkalica-node-ds-update
BLOB=$OUT_DIR/chachkalica-node-ds-update-$STAMP.tar

rm -rf "$STAGE"
mkdir -p "$STAGE/ds"
cp buildnode/blob/update_ds.sh "$STAGE/"
chmod +x "$STAGE/update_ds.sh"
echo "${DS_IMAGE_NAME:-chachkalica-node-ds:latest}" > "$STAGE/DS_IMAGE"
cp deepstream/Dockerfile.node "$STAGE/ds/Dockerfile"
tar -C "$REPO" --exclude=__pycache__ --exclude='*.pyc' -cf - deepstream friendy_chachkalica \
  | tar -C "$STAGE/ds" -xf -
git rev-parse --short HEAD > "$STAGE/REVISION" 2>/dev/null || true
tar -cf "$BLOB" -C "$OUT_DIR" chachkalica-node-ds-update
rm -rf "$STAGE"
echo "done: $BLOB ($(du -h "$BLOB" | cut -f1))"
echo "on the node:  tar xf $(basename "$BLOB") && cd chachkalica-node-ds-update && sudo ./update_ds.sh"
