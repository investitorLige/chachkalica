#!/usr/bin/env bash
# What the data machine has: OS, disks, RAM, network, storage tools.
# Read-only: changes nothing. Disk health needs sudo and smartmontools; without
# them that part is skipped.
#   bash check.sh
set -u
echo "== system"; . /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}  kernel $(uname -r)  $(nproc) CPUs"
free -h | head -2
echo; echo "== disks (ROTA 1 = spinning, 0 = SSD)"
lsblk -d -e7 -o NAME,SIZE,ROTA,TRAN,MODEL
echo; echo "== partitions and what is already on them"
lsblk -e7 -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT
df -hT -x tmpfs -x devtmpfs -x overlay -x squashfs
echo; echo "== network"
for dev in /sys/class/net/*; do
  [ -e "$dev/device" ] || continue
  name=${dev##*/}
  echo "$name $(cat "$dev/operstate") $(cat "$dev/speed" 2>/dev/null || echo '?') Mb/s $(ip -4 -br addr show "$name" | awk '{print $3}')"
done
echo; echo "== software"
for tool in zpool exportfs docker rsync smartctl; do
  printf '%-10s %s\n' "$tool" "$(PATH=$PATH:/sbin:/usr/sbin command -v "$tool" || echo missing)"
done
echo; echo "== disk health"
if command -v smartctl >/dev/null && sudo -n true 2>/dev/null; then
  for disk in $(lsblk -dn -e7 -o NAME); do
    echo "$disk: $(sudo -n smartctl -H "/dev/$disk" | grep -iE 'result|status' || echo unknown)"
  done
else
  echo "skipped (needs smartmontools and passwordless sudo, or run with sudo)"
fi
