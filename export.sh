#!/usr/bin/env bash
# Export this Chachkalica deployment (code + data + Docker images + Docker
# volumes + Label Studio annotator containers) as a bundle that restore.sh
# (written INTO the bundle by this script) rebuilds 1:1 on another machine.
#
#   ./export.sh /mnt/bigdisk/chachkalica-bundle          # local dir / mounted drive
#   ./export.sh user@other-box:/srv/chachkalica-bundle   # straight to another box over ssh
#
# Run it as your normal user (NOT via sudo, so ssh uses your keys); it asks for
# your sudo password once, for reading the root-owned files under the repo.
#
# Downtime: Docker images are saved while everything still runs. Then the whole
# stack + annotator containers are STOPPED while the volumes and the repo are
# copied (the repo is ~33 GB, so roughly as long as moving 33 GB to DEST takes),
# and restarted afterwards — also if the export fails half-way.
#
# Refuses to run if a running container no longer matches the compose file or its
# image was rebuilt (the copy could not match what runs here): deploy first with
# `docker compose up -d --no-build`.
#
# Env knobs: FORCE=1 skips the free-space check, YES=1 skips the confirmation,
# ALLOW_DRIFT=1 exports even though containers drift from the compose file.
set -Eeuo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
PROJECT=chackalica

usage() { sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
log() { printf '\n\033[1m[%s] %s\033[0m\n' "$(date +%T)" "$*"; }
die() { printf '\n\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

[[ $# -eq 1 && $1 != -* ]] || usage
DEST=$1
if [[ $DEST == *:* ]]; then REMOTE=${DEST%%:*}; RDIR=${DEST#*:}; else REMOTE=; RDIR=$DEST; fi
[[ $RDIR == /* ]] || die "destination path must be absolute: $RDIR"

WORK=$(mktemp -d)
SUDO_KEEPER=

# ── destination helpers ─────────────────────────────────────────────────────
# One ssh connection, reused by every call (one password/passphrase prompt at most).
SSH=(ssh -o ControlMaster=auto -o "ControlPath=$WORK/ssh-%C" -o ControlPersist=900)
q() { printf %q "$1"; }
on_dest() {  # run a bash snippet where the bundle lives
  if [[ -n $REMOTE ]]; then "${SSH[@]}" "$REMOTE" "bash -c $(q "$1")"; else bash -c "$1"; fi
}
put() {  # stdin -> $RDIR/$1, sha256 of the bytes actually written recorded in SHA256SUMS
  local name=$1 sum
  sum=$(on_dest "set -o pipefail; tee $(q "$RDIR/$name") | sha256sum")
  printf '%s  %s\n' "${sum%% *}" "$name" >> "$WORK/SHA256SUMS"
}

# ── preflight ───────────────────────────────────────────────────────────────
for c in docker python3 pigz sha256sum tar ssh; do command -v "$c" >/dev/null || die "missing: $c"; done
cd "$REPO"
if [[ -z $REMOTE ]]; then
  mkdir -p "$RDIR"
  case "$(realpath "$RDIR")/" in "$REPO"/*) die "destination must not be inside the repo";; esac
fi
FROZEN=0
STOP_ORDER=()
RUNNING_SERVICES=()
RUNNING_ANNOTATORS=()
unfreeze() {
  [[ $FROZEN == 1 ]] || return 0
  log "Restarting what was running"
  docker compose start "${RUNNING_SERVICES[@]}" || echo "!! docker compose start failed — start the stack by hand"
  ((${#RUNNING_ANNOTATORS[@]})) && { docker start "${RUNNING_ANNOTATORS[@]}" >/dev/null || echo "!! could not start: ${RUNNING_ANNOTATORS[*]}"; }
  FROZEN=0
}
cleanup() {
  local rc=$?
  unfreeze
  [[ -n $SUDO_KEEPER ]] && kill "$SUDO_KEEPER" 2>/dev/null
  [[ -n $REMOTE ]] && "${SSH[@]}" -O exit "$REMOTE" 2>/dev/null
  # temporary export tags (see images below)
  [[ -f $WORK/manifest/images.tsv ]] && awk -F'\t' '$1!=$2{print $2}' "$WORK/manifest/images.tsv" | xargs -r docker rmi >/dev/null 2>&1 || true
  rm -rf "$WORK"
  ((rc == 0)) || printf '\n\033[31mExport FAILED (exit %s). The stack was restarted; the partial bundle at %s is unusable.\033[0m\n' "$rc" "$DEST" >&2
}
trap cleanup EXIT
mkdir -p "$WORK/manifest"
: > "$WORK/SHA256SUMS"

on_dest "mkdir -p $(q "$RDIR")/manifest $(q "$RDIR")/volumes && test ! -e $(q "$RDIR")/SHA256SUMS" \
  || die "$DEST already holds a bundle (SHA256SUMS exists) — pick an empty directory"

log "sudo is needed to read the root-owned files in $REPO"
sudo -v
( while sleep 50; do sudo -n true 2>/dev/null || exit; done ) &
SUDO_KEEPER=$!

# ── capture what is deployed ────────────────────────────────────────────────
log "Inspecting containers, images and volumes"
mapfile -t COMPOSE_IDS < <(docker ps -aq --filter "label=com.docker.compose.project=$PROJECT" --filter "label=com.docker.compose.oneoff=False")
((${#COMPOSE_IDS[@]})) || die "no containers found for compose project '$PROJECT'"
PG_ID=$(docker compose ps -aq postgres)
[[ -n $PG_ID ]] || die "no postgres container"
PG_USER=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$PG_ID" | sed -n 's/^POSTGRES_USER=//p')
PG_DB=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$PG_ID" | sed -n 's/^POSTGRES_DB=//p')
[[ $(docker inspect -f '{{.State.Running}}' "$PG_ID") == true ]] || die "postgres must be running to start the export"

# Annotator (Label Studio) containers are provisioned by the worker outside
# compose; the fleet_annotator table is the authority on which belong to us.
mapfile -t ANNOTATORS < <(docker exec "$PG_ID" psql -U "$PG_USER" -d "$PG_DB" -tAc \
  "select container_name from fleet_annotator where container_name <> '' order by 1" \
  | while read -r n; do docker inspect "$n" >/dev/null 2>&1 && echo "$n"; done)

# restore.sh creates the containers from the compose file in the repo. If a
# running container no longer matches that file (edited compose/.env, or an
# image rebuilt but not yet deployed), the copy would come up DIFFERENT from what
# runs here — so refuse, unless told that's fine.
mapfile -t DRIFT < <(docker compose up --dry-run --no-build -d 2>&1 | sed -nE 's/^ *Container ([^ ]+) (Recreate|Create) *$/\1/p' | sort -u)
if ((${#DRIFT[@]})); then
  echo
  echo "  These containers do not match the current compose file / image tags (compose would recreate them):"
  printf '    %s\n' "${DRIFT[@]}"
  echo "  The other machine would get the compose-file version, not what runs here now."
  echo "  Fix: deploy the current state first —  docker compose up -d --no-build   — then re-run the export."
  [[ ${ALLOW_DRIFT:-} == 1 ]] || die "running containers drift from the compose file (ALLOW_DRIFT=1 to export anyway)"
  echo "  !! continuing because ALLOW_DRIFT=1"
fi

docker inspect "${COMPOSE_IDS[@]}" "${ANNOTATORS[@]}" > "$WORK/manifest/containers.inspect.json"

python3 - "$WORK/manifest" "$PROJECT" <<'PY'
import hashlib, json, subprocess, sys
out, project = sys.argv[1], sys.argv[2]
cs = json.load(open(f"{out}/containers.inspect.json"))

def sh(*a): return subprocess.run(a, check=True, capture_output=True, text=True).stdout

def key(c):
    l = c["Config"]["Labels"] or {}
    if l.get("com.docker.compose.project") == project:
        return "service", l["com.docker.compose.service"], l.get("com.docker.compose.container-number", "1")
    return "annotator", c["Name"].lstrip("/"), "-"

# images: save the tag when it still points at what the container runs, else a
# temporary tag on the exact image ID (restore.sh moves the real tag onto it).
imgs, gone = {}, []
for c in cs:
    if subprocess.run(["docker", "image", "inspect", c["Image"]], capture_output=True).returncode:
        gone.append(f'{c["Name"].lstrip("/")} runs {c["Image"][7:19]}')
if gone:
    sys.exit("The image these containers run no longer exists (replaced by a rebuild), so it cannot be exported:\n  "
             + "\n  ".join(gone) + "\nDeploy the current images first (docker compose up -d --no-build), then re-run.")
for c in cs:
    iid, ref = c["Image"], c["Config"]["Image"]
    if ":" not in ref.split("/")[-1]: ref += ":latest"
    cur = sh("docker", "image", "inspect", "-f", "{{.Id}}", ref).strip() if subprocess.run(
        ["docker", "image", "inspect", ref], capture_output=True).returncode == 0 else ""
    saved = ref if cur == iid else f"{ref.rsplit(':', 1)[0]}:export-{iid.split(':')[-1][:12]}"
    if saved != ref: sh("docker", "tag", iid, saved)
    layers = json.loads(sh("docker", "image", "inspect", "-f", "{{json .RootFS.Layers}}", iid))
    size = int(sh("docker", "image", "inspect", "-f", "{{.Size}}", iid))
    imgs[(ref, iid)] = (saved, hashlib.sha256(json.dumps(layers).encode()).hexdigest(), size)
with open(f"{out}/images.tsv", "w") as f:
    for (ref, iid), (saved, fp, _) in sorted(imgs.items()):
        f.write(f"{ref}\t{saved}\t{iid}\t{fp}\n")
open(f"{out}/images_bytes", "w").write(str(sum(v[2] for v in imgs.values())))

vols, ports = set(), set()
with open(f"{out}/volume_mounts.tsv", "w") as f:
    for c in cs:
        kind, k, num = key(c)
        for m in c["Mounts"]:
            if m["Type"] != "volume": continue
            anon = "1" if len(m["Name"]) == 64 and all(ch in "0123456789abcdef" for ch in m["Name"]) else "0"
            f.write(f"{kind}\t{k}\t{num}\t{m['Destination']}\t{m['Name']}\t{anon}\tvolumes/{m['Name']}.tar\n")
            vols.add(m["Name"])
        for b in (c["HostConfig"].get("PortBindings") or {}).values():
            for p in b or []: ports.add(p["HostPort"])
open(f"{out}/volumes.txt", "w").write("".join(v + "\n" for v in sorted(vols)))
open(f"{out}/host_ports", "w").write(" ".join(sorted(ports, key=int)))
PY
mapfile -t VOLUMES < "$WORK/manifest/volumes.txt"
((${#VOLUMES[@]})) && docker volume inspect "${VOLUMES[@]}" > "$WORK/manifest/volumes.inspect.json"

for id in "${COMPOSE_IDS[@]}"; do
  [[ $(docker inspect -f '{{.State.Running}}' "$id") == true ]] || continue
  svc=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.service"}}' "$id")
  [[ " ${RUNNING_SERVICES[*]} " == *" $svc "* ]] || RUNNING_SERVICES+=("$svc")
  [[ $PG_ID == "$id"* ]] || STOP_ORDER+=("$id")
done
for n in "${ANNOTATORS[@]}"; do
  [[ $(docker inspect -f '{{.State.Running}}' "$n") == true ]] && RUNNING_ANNOTATORS+=("$n")
done
SCALE_ARGS=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.service"}}' "${COMPOSE_IDS[@]}" \
  | sort | uniq -c | awk '$1>1{printf "--scale %s=%s ", $2, $1}')
HELPER_IMAGE=$(docker inspect -f '{{.Config.Image}}' "$PG_ID")

REPO_BYTES=$(sudo du -sb "$REPO" | cut -f1)
IMAGES_BYTES=$(cat "$WORK/manifest/images_bytes")
{
  echo "== exported $(date -Is) from $(hostname) ($(hostname -I))"
  echo "== GPU";      nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
  echo "== docker";   docker version --format 'engine {{.Server.Version}} / client {{.Client.Version}}'
  docker compose version
  docker info -f 'storage={{.Driver}} root={{.DockerRootDir}} cgroup={{.CgroupDriver}}'
  docker info -f '{{range $k, $v := .Runtimes}}runtime {{$k}}{{println}}{{end}}'
  echo "== os";       (. /etc/os-release && echo "$PRETTY_NAME"); uname -r
  echo "== cpu/mem";  nproc; free -h | sed -n 2p
  echo "== nvidia-container-toolkit"; nvidia-ctk --version 2>/dev/null | head -1 || echo "(nvidia-ctk not on PATH)"
} > "$WORK/manifest/host.txt" 2>&1
sudo cat /etc/docker/daemon.json > "$WORK/manifest/daemon.json" 2>/dev/null || rm -f "$WORK/manifest/daemon.json"
{ git -C "$REPO" log -1 --format='HEAD %H %s'; git -C "$REPO" status --short; } > "$WORK/manifest/git.txt" 2>&1 || true

SRC_GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
SRC_DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)
{
  for v in REPO PROJECT PG_USER PG_DB HELPER_IMAGE SCALE_ARGS SRC_GPU SRC_DRIVER REPO_BYTES IMAGES_BYTES; do
    printf '%s=%q\n' "$v" "${!v}"
  done
  printf 'HOST_PORTS=%q\n' "$(cat "$WORK/manifest/host_ports")"
  printf 'RUNNING_SERVICES=%q\n' "${RUNNING_SERVICES[*]}"
  printf 'ANNOTATORS=%q\n' "${ANNOTATORS[*]}"
  printf 'RUNNING_ANNOTATORS=%q\n' "${RUNNING_ANNOTATORS[*]}"
  printf 'PARENT_STAT=%q\n' "$(stat -c '%u:%g %a' "$(dirname "$REPO")")"
  printf 'SRC_DOCKER=%q\n' "$(docker version -f '{{.Server.Version}}')"
  printf 'EXPORTED_AT=%q\n' "$(date -Is)"
} > "$WORK/manifest/meta.env"

# ── space + confirmation ────────────────────────────────────────────────────
NEED=$(( REPO_BYTES + IMAGES_BYTES * 6 / 10 + 1024**3 ))
AVAIL=$(on_dest "df -PB1 $(q "$RDIR") | awk 'NR==2{print \$4}'")
gib() { awk -v b="$1" 'BEGIN{printf "%.1f GiB", b/1024^3}'; }
echo
echo "  repo + data:   $(gib "$REPO_BYTES")"
echo "  images (raw):  $(gib "$IMAGES_BYTES")  (gzip'd in the bundle; shared layers stored once)"
echo "  volumes:       ${VOLUMES[*]}"
echo "  annotators:    ${ANNOTATORS[*]:-none}"
echo "  destination:   $DEST  — $(gib "$AVAIL") free, ~$(gib "$NEED") needed"
if (( AVAIL < NEED )); then
  [[ ${FORCE:-} == 1 ]] || die "not enough space at destination (re-run with FORCE=1 to try anyway)"
  echo "  !! low on space, continuing because FORCE=1"
fi
echo
echo "  The stack (${RUNNING_SERVICES[*]}) and annotators (${RUNNING_ANNOTATORS[*]:-none})"
echo "  will be STOPPED after the images are saved, until the repo copy finishes."
echo "  A training run in progress would be killed — check the trainer first."
if [[ ${YES:-} != 1 ]]; then
  read -rp "  Continue? [y/N] " a; [[ $a == [yY]* ]] || die "aborted"
fi

# ── 1. images (stack still running) ─────────────────────────────────────────
log "Saving Docker images (stack still up — this is the slow, no-downtime part)"
mapfile -t SAVE_REFS < <(cut -f2 "$WORK/manifest/images.tsv" | sort -u)
docker save --platform "$(docker version -f '{{.Server.Os}}/{{.Server.Arch}}')" "${SAVE_REFS[@]}" | pigz -1 | put images.tar.gz

# ── 2. freeze ───────────────────────────────────────────────────────────────
log "Stopping annotators and app containers (downtime starts)"
T0=$(date +%s)
FROZEN=1
((${#RUNNING_ANNOTATORS[@]})) && docker stop "${RUNNING_ANNOTATORS[@]}" >/dev/null
((${#STOP_ORDER[@]})) && docker stop "${STOP_ORDER[@]}" >/dev/null

log "Counting rows in every table (postgres still up, nothing writing)"
docker exec -i "$PG_ID" psql -U "$PG_USER" -d "$PG_DB" -tA -F$'\t' -v ON_ERROR_STOP=1 > "$WORK/manifest/pg_rowcounts.tsv" <<'SQL'
select format('select %L, count(*) from %I.%I', schemaname||'.'||relname, schemaname, relname)
from pg_stat_user_tables order by schemaname, relname \gexec
SQL
docker exec "$PG_ID" psql -U "$PG_USER" -d "$PG_DB" -tA -F$'\t' -c \
  "select 'fleet_fleetsettings.webhook_url', webhook_url from fleet_fleetsettings
   union all select 'training_trainingsettings.service_base_url', service_base_url from training_trainingsettings
   union all select 'training_buildnode.base_url', base_url from training_buildnode
   union all select 'fleet_annotator.ls_url', ls_url from fleet_annotator
   union all select 'cameras_camera.rtsp_url', regexp_replace(rtsp_url, '//[^@/]*@', '//***@') from cameras_camera" \
  > "$WORK/manifest/pg_host_urls.tsv" 2>/dev/null || true
docker stop "$PG_ID" >/dev/null

# ── 3. volumes ──────────────────────────────────────────────────────────────
for v in "${VOLUMES[@]}"; do
  log "Volume $v"
  docker run --rm --network none -v "$v":/v:ro --entrypoint tar "$HELPER_IMAGE" \
    --numeric-owner -cpf - -C /v . | put "volumes/$v.tar"
done

# ── 4. repo (code, .env, data/, models/, .git, uncommitted changes) ─────────
log "Repo $REPO (with ownership, permissions, ACLs, xattrs)"
( rc=0
  sudo tar --numeric-owner --acls --xattrs --format=posix --warning=no-file-changed \
    -C "$(dirname "$REPO")" -cpf - "$(basename "$REPO")" || rc=$?
  ((rc <= 1)) ) | put repo.tar

# Same command restore.sh runs to prove the extracted tree is identical.
( cd "$(dirname "$REPO")" && sudo find "$(basename "$REPO")" ! -type s -printf '%y\t%U:%G\t%#m\t%s\t%T@\t%p\t%l\n' ) \
  | awk -F'\t' -v OFS='\t' '{ $5=int($5); if ($1=="d") $4="-"; print }' | LC_ALL=C sort -t$'\t' -k6 \
  > "$WORK/manifest/repo.listing.tsv"

unfreeze
log "Stack restarted — downtime was $(( $(date +%s) - T0 ))s"

# ── 5. restore kit ──────────────────────────────────────────────────────────
cat > "$WORK/restore.sh" <<'RESTORE_SH'
#!/usr/bin/env bash
# Restore a Chachkalica bundle made by export.sh. Run from anywhere, as root:
#
#   sudo ./restore.sh all [--add-origin http://<this-ip>:9000]
#   sudo ./restore.sh <step> [...]     # one step at a time
#
# Steps, in order (each verifies itself and stops on any mismatch):
#   preflight  host checks: docker, compose, NVIDIA runtime, GPU, space, ports, nothing in the way
#   checksums  every bundle file matches the sha256 recorded at export
#   images     docker load + re-tag, then layer-by-layer comparison
#   repo       extract the repo at the original path, then compare every file's type/owner/mode/size/mtime
#   create     (optional .env CSRF origin) compose up --no-start, annotator containers, fill all volumes
#   start      postgres first -> exact per-table row counts -> everything else that was running
#   verify     running state, container config diff vs. the source, port checks, host-specific DB URLs
#
# --force lets preflight continue past an existing repo dir / containers / volumes
# (they get OVERWRITTEN). Only ever use it on purpose.
set -Eeuo pipefail
BUNDLE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
M=$BUNDLE/manifest
# shellcheck disable=SC1091
. "$M/meta.env"
ORIGINS=() FORCE=0 STEPS=()
while (($#)); do
  case $1 in
    --add-origin) ORIGINS+=("$2"); shift 2;;
    --force) FORCE=1; shift;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) STEPS+=("$1"); shift;;
  esac
done
((${#STEPS[@]})) || { sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
[[ ${STEPS[0]} == all ]] && STEPS=(preflight checksums images repo create start verify)

log()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
ok()   { printf '   \033[32mOK\033[0m   %s\n' "$*"; }
warn() { printf '   \033[33mWARN\033[0m %s\n' "$*"; WARNS=$((WARNS+1)); }
bad()  { printf '   \033[31mFAIL\033[0m %s\n' "$*"; FAILS=$((FAILS+1)); }
WARNS=0 FAILS=0
gate() { ((FAILS == 0)) || { printf '\n\033[31mStep "%s" failed (%d problem(s)). Fix them and re-run this step.\033[0m\n' "$1" "$FAILS"; exit 1; }; }
[[ $EUID == 0 ]] || { echo "run as root: sudo $0 ${STEPS[*]}"; exit 1; }
compose() { (cd "$REPO" && export PWD="$REPO" && docker compose "$@"); }
listing() {
  ( cd "$(dirname "$REPO")" && find "$(basename "$REPO")" ! -type s -printf '%y\t%U:%G\t%#m\t%s\t%T@\t%p\t%l\n' ) \
    | awk -F'\t' -v OFS='\t' '{ $5=int($5); if ($1=="d") $4="-"; print }' | LC_ALL=C sort -t$'\t' -k6
}
vol_fill() {  # vol_fill <volume> <tar file in bundle>
  docker run --rm --network none -v "$1":/v -v "$BUNDLE/volumes":/b:ro --entrypoint sh "$HELPER_IMAGE" \
    -c 'find /v -mindepth 1 -delete && tar --numeric-owner -xpf "/b/$1" -C /v' _ "$(basename "$2")"
}

step_preflight() {
  log "preflight"
  local c
  for c in docker python3 tar sha256sum find awk ss curl; do command -v $c >/dev/null && ok "$c" || bad "missing command: $c"; done
  docker info >/dev/null 2>&1 && ok "docker daemon reachable" || { bad "docker daemon not reachable"; gate preflight; }
  docker compose version >/dev/null 2>&1 && ok "$(docker compose version)" || bad "docker compose plugin missing"
  local dv; dv=$(docker version -f '{{.Server.Version}}')
  [[ $dv == "$SRC_DOCKER" ]] && ok "docker engine $dv (same as source)" || warn "docker engine $dv, source had $SRC_DOCKER"
  if docker info -f '{{range $k, $v := .Runtimes}}{{$k}} {{end}}' | grep -qw nvidia; then ok "nvidia container runtime registered"
  else bad "NVIDIA Container Toolkit not configured for docker (install it, then: nvidia-ctk runtime configure --runtime=docker && systemctl restart docker)"; fi
  if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    local g d; g=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); d=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    [[ $g == "$SRC_GPU" ]] && ok "GPU $g" || warn "GPU is '$g', source was '$SRC_GPU' — TensorRT .engine files will NOT load; rebuild them from their ONNX"
    [[ $d == "$SRC_DRIVER" ]] && ok "driver $d" || warn "NVIDIA driver $d, source had $SRC_DRIVER — engines may need rebuilding"
  else bad "nvidia-smi does not work — GPU services (trainer, sam/vlm/genaug backends) cannot be created"; fi
  if [[ -e $REPO ]] && [[ -n $(ls -A "$REPO" 2>/dev/null) ]]; then
    ((FORCE)) && warn "$REPO exists and will be overwritten (--force)" || bad "$REPO already exists and is not empty"
  else ok "$REPO is free"; fi
  local existing; existing=$(docker ps -aq --filter "label=com.docker.compose.project=$PROJECT" | wc -l)
  ((existing == 0)) && ok "no '$PROJECT' containers yet" || { ((FORCE)) && warn "$existing '$PROJECT' containers exist (--force)" || bad "$existing containers of compose project '$PROJECT' already exist"; }
  local n v
  for n in $ANNOTATORS; do docker inspect "$n" >/dev/null 2>&1 && { ((FORCE)) && warn "container $n exists (--force)" || bad "container $n already exists"; }; done
  while read -r v; do docker volume inspect "$v" >/dev/null 2>&1 && { ((FORCE)) && warn "volume $v exists (--force)" || bad "volume $v already exists"; }; done < "$M/volumes.txt"
  local p busy=""
  for p in $HOST_PORTS; do ss -ltnH "sport = :$p" | grep -q . && busy+=" $p"; done
  [[ -z $busy ]] && ok "host ports free: $HOST_PORTS" || bad "host ports already in use:$busy (stop whatever holds them)"
  local base; base=$(dirname "$REPO"); while [[ ! -e $base ]]; do base=$(dirname "$base"); done
  local need_repo avail_repo droot need_img avail_img
  need_repo=$(( REPO_BYTES + REPO_BYTES / 20 ))
  avail_repo=$(df -PB1 "$base" | awk 'NR==2{print $4}')
  droot=$(docker info -f '{{.DockerRootDir}}'); need_img=$(( IMAGES_BYTES + 2*1024**3 ))
  avail_img=$(df -PB1 "$droot" | awk 'NR==2{print $4}')
  if [[ $(df -P "$base" | awk 'NR==2{print $1}') == $(df -P "$droot" | awk 'NR==2{print $1}') ]]; then
    need_repo=$((need_repo + need_img)); need_img=0
  fi
  ((avail_repo >= need_repo)) && ok "space for repo: $((avail_repo>>30)) GiB free, ~$((need_repo>>30)) GiB needed" || bad "not enough space at $base: $((avail_repo>>30)) GiB free, ~$((need_repo>>30)) GiB needed"
  ((avail_img >= need_img)) && ok "space for images in $droot" || bad "not enough space in $droot: $((avail_img>>30)) GiB free, ~$((need_img>>30)) GiB needed"
  local owner; owner=$(awk -F'\t' -v top="$(basename "$REPO")" '$6==top{print $2}' "$M/repo.listing.tsv")
  getent passwd "${owner%%:*}" >/dev/null && ok "uid ${owner%%:*} (repo owner on the source) exists here: $(getent passwd "${owner%%:*}" | cut -d: -f1)" \
    || warn "no user with uid ${owner%%:*} here — the repo will be owned by a bare uid; create the user first if someone should log in and work in it"
  gate preflight
}

step_checksums() {
  log "checksums (reads the whole bundle once)"
  (cd "$BUNDLE" && sha256sum -c --quiet SHA256SUMS) && ok "all files intact" || bad "bundle is corrupt — re-copy the failing files"
  gate checksums
}

step_images() {
  log "images"
  docker load -i "$BUNDLE/images.tar.gz"
  local ref saved iid fp got
  while IFS=$'\t' read -r ref saved iid fp; do
    if [[ $saved != "$ref" ]]; then docker tag "$saved" "$ref" && docker rmi "$saved" >/dev/null; fi
    got=$(docker image inspect -f '{{json .RootFS.Layers}}' "$ref" | python3 -c 'import sys,json,hashlib;print(hashlib.sha256(json.dumps(json.load(sys.stdin)).encode()).hexdigest())')
    [[ $got == "$fp" ]] && ok "$ref" || bad "$ref layers differ from the source image"
  done < "$M/images.tsv"
  gate images
}

step_repo() {
  log "repo -> $REPO"
  local pown pmode; read -r pown pmode <<<"$PARENT_STAT"
  if [[ ! -e $(dirname "$REPO") ]]; then  # e.g. /opt on a box without that user: same owner/mode as the source
    mkdir -p "$(dirname "$REPO")"; chown "$pown" "$(dirname "$REPO")"; chmod "$pmode" "$(dirname "$REPO")"
  fi
  tar --numeric-owner --acls --xattrs --same-owner -xpf "$BUNDLE/repo.tar" -C "$(dirname "$REPO")"
  local d; d=$(diff <(listing) "$M/repo.listing.tsv" || true)
  [[ -z $d ]] && ok "$(wc -l < "$M/repo.listing.tsv") entries identical (type, owner, mode, size, mtime, symlink target)" \
    || { bad "extracted tree differs from the source:"; echo "$d" | head -40; }
  gate repo
}

step_create() {
  log "create"
  local o env=$REPO/.env cur
  if ((${#ORIGINS[@]})); then
    cur=$(sed -n 's/^DJANGO_CSRF_TRUSTED_ORIGINS=//p' "$env" | tail -1)
    [[ -n $cur ]] || cur=$(grep -o 'DJANGO_CSRF_TRUSTED_ORIGINS:-[^}]*' "$REPO/docker-compose.yml" | head -1 | cut -d- -f2-)
    for o in "${ORIGINS[@]}"; do [[ ,$cur, == *,$o,* ]] || cur+=",$o"; done
    sed -i '/^DJANGO_CSRF_TRUSTED_ORIGINS=/d' "$env"
    printf '\n# Added by restore.sh on %s for this machine\nDJANGO_CSRF_TRUSTED_ORIGINS=%s\n' "$(date -I)" "$cur" >> "$env"
    ok ".env DJANGO_CSRF_TRUSTED_ORIGINS=$cur"
  fi
  # shellcheck disable=SC2086
  compose up --no-start --no-build --pull never $SCALE_ARGS
  ok "compose containers created"

  python3 - "$M" <<'PY' > "$M/.annotator_create.sh"
import json, shlex, subprocess, sys
M = sys.argv[1]
cs = json.load(open(f"{M}/containers.inspect.json"))
vols = {v["Name"]: v for v in json.load(open(f"{M}/volumes.inspect.json"))}
for c in cs:
    if (c["Config"]["Labels"] or {}).get("com.docker.compose.project"): continue
    name, cfg, hc = c["Name"].lstrip("/"), c["Config"], c["HostConfig"]
    img = json.loads(subprocess.run(["docker", "image", "inspect", cfg["Image"]], check=True,
                                    capture_output=True, text=True).stdout)[0]["Config"]
    for m in c["Mounts"]:
        if m["Type"] == "volume" and m["Name"] in vols:
            labels = sum((["--label", f"{k}={v}"] for k, v in (vols[m["Name"]]["Labels"] or {}).items()), [])
            print(shlex.join(["docker", "volume", "create", *labels, m["Name"]]) + " >/dev/null")
    a = ["docker", "create", "--name", name]
    rp = hc.get("RestartPolicy") or {}
    if rp.get("Name"): a += ["--restart", rp["Name"] + (f":{rp['MaximumRetryCount']}" if rp["Name"] == "on-failure" else "")]
    for h in hc.get("ExtraHosts") or []: a += ["--add-host", h]
    for cp, bs in (hc.get("PortBindings") or {}).items():
        for b in bs or []: a += ["-p", f"{b['HostIp'] + ':' if b['HostIp'] else ''}{b['HostPort']}:{cp}"]
    for m in c["Mounts"]:
        src = m["Source"] if m["Type"] == "bind" else m["Name"]
        a += ["-v", f"{src}:{m['Destination']}" + ("" if m["RW"] else ":ro")]
    for e in cfg.get("Env") or []: a += ["-e", e]
    for k, v in (cfg.get("Labels") or {}).items():
        if (img.get("Labels") or {}).get(k) != v: a += ["--label", f"{k}={v}"]
    if hc.get("NetworkMode") not in (None, "", "default", "bridge"): a += ["--network", hc["NetworkMode"]]
    if cfg.get("User") != img.get("User"): a += ["--user", cfg.get("User") or ""]
    if cfg.get("WorkingDir") != img.get("WorkingDir"): a += ["--workdir", cfg["WorkingDir"]]
    if hc.get("ShmSize") and hc["ShmSize"] != 67108864: a += ["--shm-size", str(hc["ShmSize"])]
    if cfg.get("Entrypoint") != img.get("Entrypoint"):
        ep = cfg.get("Entrypoint") or []
        a += ["--entrypoint", ep[0] if ep else ""]
        a += [cfg["Image"], *ep[1:], *(cfg.get("Cmd") or [])]
    else:
        a += [cfg["Image"], *(cfg.get("Cmd") or [])]
    print(shlex.join(a) + " >/dev/null")
PY
  bash -e "$M/.annotator_create.sh" && rm -f "$M/.annotator_create.sh"
  [[ -n $ANNOTATORS ]] && ok "annotator containers created: $ANNOTATORS"

  local kind key num dest srcvol anon file cid tvol
  while IFS=$'\t' read -r kind key num dest srcvol anon file; do
    if [[ $kind == service ]]; then
      cid=$(docker ps -aq --filter "label=com.docker.compose.project=$PROJECT" --filter "label=com.docker.compose.service=$key" \
                          --filter "label=com.docker.compose.container-number=$num" | head -1)
    else cid=$(docker inspect -f '{{.Id}}' "$key"); fi
    [[ -n $cid ]] || { bad "no container for $kind $key #$num"; continue; }
    tvol=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "'"$dest"'"}}{{.Name}}{{end}}{{end}}' "$cid")
    [[ -n $tvol ]] || { bad "$key #$num has no volume at $dest"; continue; }
    [[ $anon == 1 || $tvol == "$srcvol" ]] || warn "$key $dest: volume is '$tvol', source had '$srcvol'"
    vol_fill "$tvol" "$file" && ok "$key:$dest <- $(basename "$file")" || bad "filling $tvol failed"
  done < "$M/volume_mounts.tsv"
  gate create
}

step_start() {
  log "start"
  compose start postgres
  local i
  for i in $(seq 61); do
    [[ $(docker inspect -f '{{.State.Health.Status}}' "$(compose ps -q postgres)") == healthy ]] && break
    ((i < 61)) || { bad "postgres not healthy after 2 min (docker logs $(compose ps -q postgres))"; gate start; }
    sleep 2
  done
  local pg; pg=$(compose ps -q postgres)
  docker exec -i "$pg" psql -U "$PG_USER" -d "$PG_DB" -tA -F$'\t' -v ON_ERROR_STOP=1 > "$M/.rowcounts.here" <<'SQL'
select format('select %L, count(*) from %I.%I', schemaname||'.'||relname, schemaname, relname)
from pg_stat_user_tables order by schemaname, relname \gexec
SQL
  local d; d=$(diff "$M/.rowcounts.here" "$M/pg_rowcounts.tsv" || true)
  [[ -z $d ]] && ok "row counts identical in all $(wc -l < "$M/pg_rowcounts.tsv") tables" || { bad "row counts differ:"; echo "$d" | head -40; }
  rm -f "$M/.rowcounts.here"
  gate start
  # shellcheck disable=SC2086
  compose start $RUNNING_SERVICES
  [[ -n $RUNNING_ANNOTATORS ]] && docker start $RUNNING_ANNOTATORS >/dev/null
  ok "started: $RUNNING_SERVICES $RUNNING_ANNOTATORS"
}

step_verify() {
  log "verify (waiting 45 s for services to settle)"
  sleep 45
  local svc n st
  for svc in $RUNNING_SERVICES; do
    for n in $(compose ps -aq "$svc"); do
      st=$(docker inspect -f '{{.Name}} {{.State.Status}} restarts={{.RestartCount}}' "$n")
      case $st in
        *" running restarts=0") ok "$st";;
        *" running "*) warn "$st — it restarted at least once (docker logs ${st%% *} --tail 50)";;
        *) bad "$st  (docker logs ${st%% *} --tail 50)";;
      esac
    done
  done
  for n in $RUNNING_ANNOTATORS; do
    st=$(docker inspect -f '{{.Name}} {{.State.Status}} restarts={{.RestartCount}}' "$n")
    [[ $st == *" running"* ]] && ok "$st" || bad "$st"
  done

  log "container config vs. source"
  docker inspect $(docker ps -aq --filter "label=com.docker.compose.project=$PROJECT" --filter "label=com.docker.compose.oneoff=False") $ANNOTATORS > "$M/.inspect.here"
  if python3 - "$M/containers.inspect.json" "$M/.inspect.here" "$PROJECT" <<'PY'
import json, sys
src, dst, project = (json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3])
def key(c):
    l = c["Config"]["Labels"] or {}
    if l.get("com.docker.compose.project") == project:
        return f'{l["com.docker.compose.service"]}#{l.get("com.docker.compose.container-number", "1")}'
    return c["Name"].lstrip("/")
def norm(c):
    hc, cfg = c["HostConfig"], c["Config"]
    anon = lambda m: m["Type"] == "volume" and len(m["Name"]) == 64 and all(ch in "0123456789abcdef" for ch in m["Name"])
    return {
        "image": cfg["Image"], "cmd": cfg.get("Cmd"), "entrypoint": cfg.get("Entrypoint"), "user": cfg.get("User"),
        "workdir": cfg.get("WorkingDir"), "env": sorted(cfg.get("Env") or []),
        "mounts": sorted((m["Type"], "<anon>" if anon(m) else (m.get("Name") or m["Source"]), m["Destination"], m["RW"]) for m in c["Mounts"]),
        "ports": {k: sorted((b["HostIp"], b["HostPort"]) for b in v or []) for k, v in (hc.get("PortBindings") or {}).items()},
        "restart": (hc.get("RestartPolicy") or {}).get("Name"), "extra_hosts": sorted(hc.get("ExtraHosts") or []),
        "shm": hc.get("ShmSize"), "gpus": json.dumps(hc.get("DeviceRequests"), sort_keys=True), "privileged": hc.get("Privileged"),
        "network": hc.get("NetworkMode"), "config_files": (cfg["Labels"] or {}).get("com.docker.compose.project.config_files"),
    }
S, D = {key(c): norm(c) for c in src}, {key(c): norm(c) for c in dst}
bad = 0
for k in sorted(set(S) | set(D)):
    if k not in D: print(f"   FAIL {k}: missing here"); bad += 1; continue
    if k not in S: print(f"   WARN {k}: exists here but not on the source"); continue
    for f in S[k]:
        if S[k][f] == D[k][f]: continue
        if f == "env":
            a, b = set(S[k][f]), set(D[k][f])
            only = [x for x in sorted(a ^ b)]
            if all(x.startswith("DJANGO_CSRF_TRUSTED_ORIGINS=") for x in only):
                print(f"   NOTE {k}: env differs only in DJANGO_CSRF_TRUSTED_ORIGINS (expected with --add-origin)"); continue
            print(f"   FAIL {k}: env  source-only={sorted(a-b)}  here-only={sorted(b-a)}"); bad += 1; continue
        print(f"   FAIL {k}: {f}\n        source: {S[k][f]}\n        here:   {D[k][f]}"); bad += 1
print(f"   {'OK  ' if not bad else 'FAIL'} {len(S)} containers compared, {bad} unexpected difference(s)")
sys.exit(1 if bad else 0)
PY
  then :; else FAILS=$((FAILS+1)); fi
  rm -f "$M/.inspect.here"

  log "ports"
  local p code
  for p in $HOST_PORTS; do
    if timeout 3 bash -c "</dev/tcp/127.0.0.1/$p" 2>/dev/null; then
      code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "http://127.0.0.1:$p/" 2>/dev/null || true); [[ $code == 000 ]] && code=
      ok "port $p accepting connections${code:+ (HTTP $code)}"
    else bad "port $p not accepting connections"; fi
  done

  log "host-specific values in the database (review — they were right for the SOURCE machine)"
  [[ -s $M/pg_host_urls.tsv ]] && sed 's/^/   /' "$M/pg_host_urls.tsv" || echo "   (none recorded)"

  printf '\n%s\n' "Source host for comparison:"; sed 's/^/   /' "$M/host.txt"
  ((FAILS == 0)) && printf '\n\033[32mRestore verified: %d warning(s), 0 failures.\033[0m\n' "$WARNS" || gate verify
}

for s in "${STEPS[@]}"; do
  declare -F "step_$s" >/dev/null || { echo "unknown step: $s"; exit 2; }
  "step_$s"
done
RESTORE_SH

cat > "$WORK/RESTORE.md" <<'RESTORE_MD'
# Restoring this Chachkalica bundle

This folder is a full snapshot of a running Chachkalica deployment, made by `export.sh`.
The goal is to make **this machine run exactly the same system as the source machine**:
the same code (uncommitted changes included), the same data, the same Docker images
(byte-identical layers, **not rebuilt**), the same Postgres database, the same Label Studio
annotators, and the same container configuration.

You are probably a Claude agent that was asked to "follow RESTORE.md". Read all of this
before running anything.

## What's in the bundle

| Path | What it is |
|---|---|
| `restore.sh` | Does the restore in steps. Each step checks its own result. |
| `repo.tar` | The whole repo directory: code, `.git`, `.env`, `chachkalica/data/`, `models/`, with numeric owners, modes, ACLs, xattrs and mtimes. |
| `images.tar.gz` | `docker save` of every image a source container was running. |
| `volumes/*.tar` | Every Docker volume those containers used (Postgres data, Label Studio data, Redis). |
| `manifest/` | Facts about the source used for verification: `meta.env`, `containers.inspect.json`, `images.tsv`, `volume_mounts.tsv`, `pg_rowcounts.tsv`, `repo.listing.tsv`, `host.txt`, `git.txt`, `pg_host_urls.tsv`, and `daemon.json` if the source had one. |
| `SHA256SUMS` | Checksums of every file above. |

The repo must end up at the **same absolute path** as on the source (`REPO` in
`manifest/meta.env`, normally `/opt/chachkalica`). The Label Studio bind mounts,
`FLEET_HOST_DATA_DIR`, and the compose project name all depend on that path, so don't
put it anywhere else.

## Ground rules

1. **Do not rebuild or pull anything.** Never run `docker compose build`, `up --build`,
   `docker pull`, `pip install` into the images, or `git pull`/`checkout`/`stash`/`reset` in
   the repo. Rebuilding gives a *different* system. That is the opposite of the goal.
2. **Do not edit files in the repo.** The only allowed change is the one `restore.sh create
   --add-origin` makes to `.env`.
3. **Stop and report when a check fails.** Don't work around it: don't hand-edit the
   manifest, don't skip a step, and don't pass `--force` unless the user explicitly asked
   for it. `--force` overwrites existing data.
4. **Ask the user before** installing or upgrading system packages (Docker, NVIDIA driver,
   container toolkit), restarting the Docker daemon, stopping or removing anything that was
   already running on this machine, or freeing ports held by other software.
5. Everything needs root. Run `sudo ./restore.sh …`. If sudo asks for a password you don't
   have, ask the user to run the command with the `!` prefix.

## Steps

Run them one at a time so you can read each result:

```bash
cd <this bundle folder>
sudo ./restore.sh preflight
sudo ./restore.sh checksums      # reads ~60+ GB, takes a while
sudo ./restore.sh images         # docker load, takes a while
sudo ./restore.sh repo
sudo ./restore.sh create --add-origin http://<THIS_MACHINE_LAN_IP>:9000
sudo ./restore.sh start
sudo ./restore.sh verify
```

To get the LAN IP for `--add-origin`, use `hostname -I`. Confirm it with the user if the
machine has more than one address. It's needed because Django only accepts admin logins
from the origins listed in `DJANGO_CSRF_TRUSTED_ORIGINS`. The source machine's own IPs are
kept in that list. You can pass `--add-origin` more than once.

`create` must run only once, on a machine where `preflight` passed. If `create` fails
half-way, report it to the user. Re-running it needs a clean slate (remove the
`chackalica` containers and volumes, which means asking the user first) or `--force`.

### When `preflight` fails

- **NVIDIA runtime not registered / nvidia-smi broken.** The trainer and the SAM/VLM/genaug
  backends reserve the GPU, so their containers cannot even be created. Ask the user before
  installing the NVIDIA driver and the NVIDIA Container Toolkit. Then run
  `nvidia-ctk runtime configure --runtime=docker` and `systemctl restart docker`. Match the
  source's driver version (see `manifest/host.txt`) where possible.
- **Docker / compose missing.** Install Docker Engine and the compose plugin, ideally the
  same version as the source (`SRC_DOCKER` in `meta.env`). Ask first.
- **Ports in use.** Find what holds them (`ss -ltnp`) and report it to the user. Never
  change ports in `docker-compose.yml`.
- **Repo path / containers / volumes already exist.** Something was restored before or
  another stack collides. Report it. Don't delete it unprompted.
- **Space.** Report how much is free vs needed.
- The `uid ... exists` line is a warning. Files keep the source's numeric owners
  (uid 1000 was `worker-2` there). If no local user has that uid, tell the user. Creating
  `worker-2` with uid 1000 makes the files belong to a real login.

### Expected warnings, not failures

- A different GPU model or driver version. Everything runs, **except** the TensorRT
  `.engine` files under `chachkalica/data`. Those only load on the exact GPU + TensorRT +
  driver they were built with, and must be rebuilt from their ONNX on this machine. Tell
  the user.
- A different Docker engine version.
- In `verify`, `NOTE … DJANGO_CSRF_TRUSTED_ORIGINS` (caused by `--add-origin`).

## After `verify`

`verify` prints the **host-specific values stored in the database** (webhook URL, trainer
URL, build node URLs, Label Studio URLs, camera RTSP URLs). They were correct for the
source machine. Anything with an IP or hostname of the source, or a `host.docker.internal`
tunnel that only existed there (camera RTSP over an SSH port-forward, for example), may not
work here. **List them for the user, and don't change them yourself.** Camera streams and
remote build nodes are the usual suspects.

Also mention to the user that this machine's network may differ from the source's. The HF weights are in `chachkalica/data/hf_cache` and
came along, so nothing needs downloading.

## Report to the user

When you're done, report:
- each step: passed / warnings / failed, with the exact failure output
- whether the restore is verified 1:1 (verify printed `Restore verified`)
- the URLs: `http://<ip>:9000/admin` (Django), and Label Studio on the annotator ports
- the host-specific DB values that may need changing
- whether TensorRT engines need rebuilding (GPU/driver mismatch)
RESTORE_MD
chmod +x "$WORK/restore.sh"

log "Writing restore kit + manifest"
for f in restore.sh RESTORE.md; do put "$f" < "$WORK/$f"; done
on_dest "chmod +x $(q "$RDIR/restore.sh")"
for f in "$WORK"/manifest/*; do
  [[ $(basename "$f") == images_bytes || $(basename "$f") == host_ports ]] && continue
  put "manifest/$(basename "$f")" < "$f"
done
on_dest "cat > $(q "$RDIR/SHA256SUMS")" < "$WORK/SHA256SUMS"

log "Done"
echo "  Bundle: $DEST"
echo "  On the other machine: cd into it and run 'sudo ./restore.sh all --add-origin http://<its-ip>:9000',"
echo "  or open Claude Code there and say: follow RESTORE.md"
