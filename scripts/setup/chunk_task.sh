#!/bin/bash
# One task of phase.sbatch under the cut by blocks: the chunk $SLURM_PROCID, proven by
# its own process on the cores of the task, its memory interleaved over the NUMA nodes
# of their socket (as scripts/prof/chunk_socket.sh), against the prepared statement
# $2 when it is a directory, after its own pass of phase A otherwise.
#     chunk_task.sh <run> <prepared or -> <proofs> [options]...
set -uo pipefail
R=$1 PREP=$2 PROOFS=$3
shift 3
i=$SLURM_PROCID
mkdir -p "$OUT" "$PROOFS"
first=$(taskset -cp $$ | sed 's/.*: //; s/[-,].*//')
pkg=$(cat /sys/devices/system/cpu/cpu$first/topology/physical_package_id)
nodes=$(for n in /sys/devices/system/node/node[0-9]*; do
  c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
  [ "$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)" = "$pkg" ] && echo "${n##*node}"
done | sort -n | paste -sd,)
label=$(printf '%schunk-%02d' "${LABEL:-}" "$i")
from=()
if [ -d "$PREP" ]; then from=(--prepared "$PREP" --no-verify); fi
t0=$(date +%s.%N)
ZKTFM_PROFILE=1 RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK numactl --interleave="$nodes" "$TIME_BIN" -v \
  "$BIN" prove-offline --run "$R" --cut block --chunk "$i" "${from[@]}" --out "$PROOFS" "$@" \
  > "$OUT/$label.txt" 2> "$OUT/$label.err"
status=$?
echo "$label on $(hostname -s), cores $(taskset -cp $$ | sed 's/.*: //'), memory over $nodes: exit $status, started $t0, wall $(awk '/Elapsed/ { print $NF }' "$OUT/$label.err"), peak $(awk '/Maximum resident/ { printf "%.1f", $6 / 1048576 }' "$OUT/$label.err") GB, prover $(sed -n 's/.*total: prover \([0-9.]*\) s.*/\1/p' "$OUT/$label.txt") s"
exit $status
