#!/bin/bash
# The chunks of some blocks of the cut by columns on one node of 192 cores, against a
# prepared statement, as 19 processes at once: three of 32 threads on the cores 0 to
# 95, which share the parts before the item attention of the blocks, the rests of the
# blocks and the last block, the longest first; and 16 of 6 threads on the cores 96 to
# 191, the process j proving the column j of each block in turn. A process proves its
# chunks one after the other and reads the statement once; its memory is interleaved
# over the NUMA nodes of its cores.
#     column_node.sh <run> <prepared> <proofs> <blocks, comma-separated> [options]...
# With `task` for the blocks, as a task of phase.sbatch, one per node: the statement is
# first prepared on the node (prepare_task.sh), and the blocks are $SLURM_PROCID,
# $SLURM_PROCID + $SLURM_NTASKS, and so on.
# Needs BIN, TIME_BIN, OUT; LABEL prefixes the names of the outputs.
set -uo pipefail
R=$1 PREP=$2 PROOFS=$3 BLOCKS=$4
shift 4
ARGS=("$@")
L=${LAST_BLOCK:-11} C=${COLUMNS:-16}
host=$(hostname -s)
mkdir -p "$OUT" "$PROOFS"
if [ "$BLOCKS" = task ]; then
  bash scripts/setup/prepare_task.sh "$R" column "$PREP" "$@" || exit 1
  BLOCKS=$(seq -s, "$SLURM_PROCID" "$SLURM_NTASKS" "$L")
fi
t0=$(date +%s.%N)
worker() { # worker <name> <cpus> <memory nodes> <chunks, comma-separated>
  local name=$1 cpus=$2 nodes=$3 chunks=$4
  local label="${LABEL:-}$host-$name"
  local threads; threads=$(numactl --physcpubind="$cpus" nproc)
  ZKTFM_PROFILE=1 RAYON_NUM_THREADS=$threads numactl --physcpubind="$cpus" --interleave="$nodes" \
    "$TIME_BIN" -v "$BIN" prove-offline --run "$R" --cut column --chunk "$chunks" \
    --prepared "$PREP" --no-verify --out "$PROOFS" "${ARGS[@]}" > "$OUT/$label.txt" 2> "$OUT/$label.err"
  local status=$?
  echo "$label, chunks $chunks, $threads threads on $cpus: exit $status, wall $(awk '/Elapsed/ { print $NF }' "$OUT/$label.err"), peak $(awk '/Maximum resident/ { printf "%.1f", $6 / 1048576 }' "$OUT/$label.err") GB, prover $(sed -n 's/.*total: prover \([0-9.]*\) s.*/\1/p' "$OUT/$label.txt") s"
  return $status
}
# The chunks of the three large processes: each takes the next chunk when it is the
# least loaded, under the costs 20, 15 and 6 of the three kinds (seconds at N = 2048).
big=("" "" "") load=(0 0 0)
give() { # give <chunk> <cost>
  local s=0 j
  for j in 1 2; do [ "${load[$j]}" -lt "${load[$s]}" ] && s=$j; done
  big[$s]=${big[$s]:+${big[$s]},}$1
  load[$s]=$(( load[s] + $2 ))
}
small=()
for b in ${BLOCKS//,/ }; do [ "$b" != "$L" ] && give $(( b * (C + 2) )) 20; done
for b in ${BLOCKS//,/ }; do [ "$b" != "$L" ] && give $(( b * (C + 2) + C + 1 )) 15; done
for b in ${BLOCKS//,/ }; do
  if [ "$b" = "$L" ]; then give $(( b * (C + 2) )) 6; continue; fi
  for c in $(seq 0 $(( C - 1 ))); do
    small[$c]=${small[$c]:+${small[$c]},}$(( b * (C + 2) + 1 + c ))
  done
done
pids=()
for s in 0 1 2; do
  [ -n "${big[$s]}" ] && { worker "big$s" "$(( 32 * s ))-$(( 32 * s + 31 ))" 0-3 "${big[$s]}" & pids+=($!); }
done
for c in "${!small[@]}"; do
  lo=$(( 96 + 6 * c ))
  worker "column$c" "$lo-$(( lo + 5 ))" $(( 4 + c / 4 )) "${small[$c]}" & pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "blocks $BLOCKS on $host: wall $(awk "BEGIN { print $(date +%s.%N) - $t0 }") s, exit $status"
exit $status
