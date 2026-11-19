# Shared setup of the jobs of t2.md, sourced by every script of scripts/t2.
#
# build.sbatch builds the binary once into $BINS/zktfm and runs the ignored tests of
# tests/taco.rs. The exports are staged from $EXPORTS to node-local disk: the TACO
# runs, the v2 runs of the same datasets and N, and the v2p runs with raw rows. Every
# measured process runs under GNU time, its standard output in $OUT/<label>.txt and
# its time report in $OUT/<label>.time. A failed run is reported and the job goes on.

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
BINS=${BINS:-$REPO/bin}
EXPORTS=${EXPORTS:-/lustre09/project/6066561/louistt/t2/exports}
# The TACO exports are those of the model with the column embeddings drawn on CUDA,
# its checkpoint's. $EXPORTS/taco holds the exports t2.md measured, made with the draws
# of the CPU generator, i.e. another model (docs/bench.md); TACO=$EXPORTS/taco stages them.
TACO=${TACO:-/lustre09/project/6066561/louistt/tfm/exports/taco_cuda}
OUT=${OUT:-$REPO/t2/${SLURM_JOB_NAME}-${SLURM_JOB_ID}}
mkdir -p "$OUT"

module load StdEnv/2023 rust
cd "$REPO"
TIME_BIN=$(type -P time)
echo "node $(hostname), ${SLURM_CPUS_PER_TASK:-?} cores, job $SLURM_JOB_ID, out $OUT"

# stage: copy every export to node-local disk, under the layout of the export
# directory (taco, v2, v2p).
stage() {
  mkdir -p "$SLURM_TMPDIR/exports"
  cp -rL "$EXPORTS"/v2 "$EXPORTS"/v2p "$SLURM_TMPDIR/exports/"
  cp -rL "$TACO" "$SLURM_TMPDIR/exports/taco"
  export ZKTFM_EXPORT_DIR=$SLURM_TMPDIR/exports
  export ZKTFM_EXPORT_DIR_TACO=$SLURM_TMPDIR/exports/taco
  export ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports/v2
  export ZKTFM_EXPORT_DIR_V2P=$SLURM_TMPDIR/exports/v2p
}

# run <label> <threads> <arguments>...: one timed run of the binary.
run() {
  local label=$1 threads=$2
  shift 2
  echo "== $label, $threads threads, $(date +%T)"
  local status=0
  RAYON_NUM_THREADS=$threads "$TIME_BIN" -v "$BINS/zktfm" "$@" \
    > "$OUT/$label.txt" 2> "$OUT/$label.time" || status=$?
  if [ "$status" != 0 ]; then echo "FAILED $label, exit $status"; tail -n 5 "$OUT/$label.time"; fi
  grep -hE '^time:|^per query|^proof:|Maximum resident' "$OUT/$label.txt" "$OUT/$label.time" | cut -c 1-220 || true
}
