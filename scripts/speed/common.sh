# Shared setup of the jobs of speed.md, sourced by every script of scripts/speed.
#
# build.sbatch builds the binaries once into $BINS: `base`, the crate at 4e48868 from
# $BASE, and `new` and `new-mimalloc`, this tree under the system allocator and under
# mimalloc, its default (jemalloc, measured in speed.md under a feature since removed,
# is no longer built). The exports are staged from $EXPORT to node-local
# disk; every measured process runs under GNU time, its standard output in
# $OUT/<label>.txt and its time report in $OUT/<label>.time. A failed run is reported
# and the job goes on.

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
BINS=${BINS:-$REPO/bin}
EXPORT=${EXPORT:-/lustre09/project/6066561/louistt/exports/v2}
OUT=${OUT:-$REPO/speed/${SLURM_JOB_NAME}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+-$SLURM_ARRAY_TASK_ID}}
mkdir -p "$OUT"

module load StdEnv/2023 rust
cd "$REPO"
TIME_BIN=$(type -P time)
echo "node $(hostname), ${SLURM_CPUS_PER_TASK:-?} cores, job $SLURM_JOB_ID, out $OUT"

# stage <run>...: copy the parameters and these runs to node-local disk.
stage() {
  mkdir -p "$SLURM_TMPDIR/exports"
  cp "$EXPORT/params.safetensors" "$SLURM_TMPDIR/exports/"
  for r in "$@"; do cp "$EXPORT/run_$r.safetensors" "$SLURM_TMPDIR/exports/"; done
  export ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports
}

# run <label> <threads> <binary> <arguments>...: one timed run. PREFIX, e.g.
# "numactl --cpunodebind=0 --membind=0", goes before GNU time.
run() {
  local label=$1 threads=$2 bin=$3
  shift 3
  echo "== $label, $threads threads, $bin, $(date +%T)"
  local status=0
  # shellcheck disable=SC2086
  RAYON_NUM_THREADS=$threads ${PREFIX:-} "$TIME_BIN" -v "$BINS/$bin" "$@" \
    > "$OUT/$label.txt" 2> "$OUT/$label.time" || status=$?
  if [ "$status" != 0 ]; then echo "FAILED $label, exit $status"; tail -n 5 "$OUT/$label.time"; fi
  grep -hE '(prover|verifier) [0-9.]+ s|^total|Maximum resident|Elapsed|System time|User time' \
    "$OUT/$label.txt" "$OUT/$label.time" | cut -c 1-200 || true
}
