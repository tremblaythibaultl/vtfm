#!/bin/bash
# One task of `phase.sbatch`: chunk FIRST + $SLURM_PROCID of the cut by blocks, proven
# by its own process with its own pass of phase A, under GNU time, its proof written to
# the directory $3.
#
#     chunk_task.sh <run> <binary> <proofs> [options]...
set -uo pipefail
R=$1 BIN=$2 PROOFS=$3
shift 3
i=$(( ${FIRST:-0} + SLURM_PROCID ))
# Each task stages its own copy, the tasks of a node sharing its local disk.
dir=$SLURM_TMPDIR/exports-$i
mkdir -p "$dir"
cp "$EXPORT/params.safetensors" "$EXPORT/run_$R.safetensors" "$dir/"
label=$(printf 'chunk-%02d' "$i")
echo "== $label on $(hostname), cores $(taskset -cp $$ | sed 's/.*: //'), $(date +%T)"
ZKTFM_EXPORT_DIR_V2=$dir RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK "$TIME_BIN" -v \
  "$BINS/$BIN" prove-offline --run "$R" --cut block --chunk "$i" --out "$PROOFS" "$@" \
  > "$OUT/$label.txt" 2> "$OUT/$label.time"
status=$?
echo "== $label done, exit $status, $(date +%T)"
grep -hE '^block|Maximum resident|Elapsed' "$OUT/$label.txt" "$OUT/$label.time" | cut -c 1-160
exit $status
