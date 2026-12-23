#!/bin/bash
# Start both halves of a full build node and keep them together: if either one
# exits, stop the other and exit too, so Docker's restart policy brings the pair
# back up as a unit instead of leaving a node that answers /health but cannot run
# a job (or the reverse).
set -u

cd /app/friendy_chachkalica
uvicorn service:app --host 127.0.0.1 --port "${FC_PORT:-8200}" &
trainer=$!

# The VLM backend, for VLM evals (compute.py's /vlm/*). Same code as the Django
# box's vlm-backend container, run from the trainer's Python: that already has
# transformers 5.x and CUDA torch, which is all the adapters need besides the few
# extras Dockerfile.full adds. Never holds GPU memory while idle (it unloads).
# Not part of the trainer/node pair below: a VLM that will not start must not take
# training and builds down with it, so it is restarted on its own instead.
cd /app
(
  while true; do
    PYTHONPATH=/app uvicorn ml_backends.vlm.service:app --host 127.0.0.1 --port "${VLM_PORT:-9091}"
    echo "VLM backend exited ($?); restarting in 10 s" >&2
    sleep 10
  done
) &
vlm=$!

cd /app
# One worker on purpose: the build GPU lock is in-process (see buildnode/Dockerfile).
# PYTHONPATH for this process only — the trainer runs flat from its own dir,
# exactly as in the trainer image, and must not see /app on its path.
PYTHONPATH=/app uvicorn buildnode.service:app --host 0.0.0.0 --port "${BUILDNODE_PORT:-8300}" --workers 1 &
node=$!

trap 'kill -TERM "$trainer" "$node" "$vlm" 2>/dev/null; wait' TERM INT

wait -n "$trainer" "$node"
status=$?
echo "a node process exited (status $status); stopping the other" >&2
kill -TERM "$trainer" "$node" "$vlm" 2>/dev/null
wait
exit "$status"
