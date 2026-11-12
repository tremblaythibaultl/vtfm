#!/bin/bash
# The statement of a cut prepared on this node, on the first 32 cores of the task,
# their memory interleaved over the NUMA nodes of their socket: on the 192 cores of a
# node the pass of phase A is slower. A node prepares its own copy on its local disk, since the shared file system
# may stall for seconds on a write; the commitments are deterministic, so that the
# statements of the nodes are one.
#     prepare_task.sh <run> <cut> <prepared> [options]...
# Needs BIN, TIME_BIN, OUT; LABEL prefixes the names of the outputs.
set -uo pipefail
R=$1 CUT=$2 PREP=$3
shift 3
label="${LABEL:-}prepare-$(hostname -s)"
mkdir -p "$OUT"
# The first 32 cores the task may use, and the NUMA nodes of the socket of the first.
cpus=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}' | tr ',' '\n' |
  awk -F- '{ if (NF == 1) print $1; else for (i = $1; i <= $2; i++) print i }' | head -n 32 | paste -sd,)
pkg=$(cat /sys/devices/system/cpu/cpu${cpus%%,*}/topology/physical_package_id)
nodes=$(for n in /sys/devices/system/node/node[0-9]*; do
  c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
  [ "$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)" = "$pkg" ] && echo "${n##*node}"
done | sort -n | paste -sd,)
ZKTFM_PROFILE=1 RAYON_NUM_THREADS=32 numactl --physcpubind="$cpus" --interleave="$nodes" "$TIME_BIN" -v \
  "$BIN" prove-offline --run "$R" --cut "$CUT" --prepare "$PREP" "$@" > "$OUT/$label.txt" 2> "$OUT/$label.err"
status=$?
echo "$label: exit $status, wall $(awk '/Elapsed/ { print $NF }' "$OUT/$label.err"), peak $(awk '/Maximum resident/ { printf "%.1f", $6 / 1048576 }' "$OUT/$label.err") GB, $(sed -n 's/.*\(statement digest .*\)/\1/p' "$OUT/$label.txt")"
exit $status
