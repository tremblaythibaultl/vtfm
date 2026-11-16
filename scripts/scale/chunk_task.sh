#!/bin/bash
# One task of scale/phase.sbatch: the chunks MAP[$SLURM_PROCID] of TACO's one-time phase
# under the cut CUT (a comma-separated list, or the chunk of the task's index when MAP
# is empty), proven in turn by one process on the cores of the task, after its own
# statement (against the statement of PREP when it is set), its memory interleaved over
# the NUMA nodes of their socket (over every NUMA node of the node under
# INTERLEAVE=all), unverified (verify-offline verifies every chunk after), with the
# ZKTFM_PROFILE stages and a sample of the resident memory every 2 s, from which
# scale/chunk_stats.py gives each chunk's peak.
#     chunk_task.sh <run> <proofs>
set -uo pipefail
R=$1 PROOFS=$2
read -r -a map <<< "${MAP:-}"
i=${map[$SLURM_PROCID]:-$SLURM_PROCID}
if [ "$i" = - ]; then exit 0; fi  # a slot of the layout left idle
mkdir -p "$OUT" "$PROOFS"
first=$(taskset -cp $$ | sed 's/.*: //; s/[-,].*//')
pkg=$(cat /sys/devices/system/cpu/cpu$first/topology/physical_package_id)
nodes=$(for n in /sys/devices/system/node/node[0-9]*; do
  c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
  [ "$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)" = "$pkg" ] && echo "${n##*node}"
done | sort -n | paste -sd,)
if [ "${INTERLEAVE:-}" = all ]; then nodes=all; fi
if [[ $i == *,* ]]; then label=$(printf 'task-%03d' "$SLURM_PROCID"); else label=$(printf 'chunk-%02d' "$i"); fi
from=()
if [ -n "${PREP:-}" ]; then from=(--prepared "$PREP"); fi
t0=$(date +%s.%N)
ZKTFM_PROFILE=1 ZKTFM_PROFILE_RSS=2000 RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK numactl --interleave="$nodes" \
  "$TIME_BIN" -v "$BIN" prove-offline --taco --run "$R" --cut "${CUT:-block}" --chunk "$i" "${from[@]}" --no-verify \
  --out "$PROOFS" --csv "$OUT/$label.csv" > "$OUT/$label.txt" 2> "$OUT/$label.err"
status=$?
t1=$(date +%s.%N)
echo "$label [$i] on $(hostname -s), cores $(taskset -cp $$ | sed 's/.*: //'), memory over $nodes: exit $status, from $t0 to $t1, wall $(awk '/Elapsed/ { print $NF }' "$OUT/$label.err"), peak $(awk '/Maximum resident/ { printf "%.1f", $6 / 1048576 }' "$OUT/$label.err") GB, prover $(sed -n 's/.*total: prover \([0-9.]*\) s.*/\1/p' "$OUT/$label.txt") s, proof $(sed -n 's/.*proofs \([0-9]*\) B.*/\1/p' "$OUT/$label.txt") B"
exit $status
