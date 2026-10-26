# Shared setup of the M8 jobs, sourced by every script of scripts/m8 (see submit.sh).
#
# The binary is built once by build.sbatch into $REPO/bin/zktfm; the exports are staged
# from $EXPORT to node-local disk; every measured process runs under GNU time, its
# standard output in $OUT/<label>.txt and its time report in $OUT/<label>.time. A
# failed run is reported and the job goes on to the next one.

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
BIN=${BIN:-$REPO/bin/zktfm}
EXPORT=${EXPORT:-/lustre09/project/6066561/louistt/exports/v2}
OUT=$REPO/m8/${SLURM_JOB_NAME}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
mkdir -p "$OUT"

module load StdEnv/2023 rust
cd "$REPO"
TIME_BIN=$(type -P time)
echo "node $(hostname), $SLURM_CPUS_PER_TASK cores, job $SLURM_JOB_ID, out $OUT"

# The grid of M8: F of about 10 (cmc) and 30 (PhishingWebsites) at four N.
GRID=(cmc_s0_N128 cmc_s0_N256 cmc_s0_N512 cmc_s0_N1024
      PhishingWebsites_s0_N128 PhishingWebsites_s0_N256 PhishingWebsites_s0_N512
      PhishingWebsites_s0_N1024)

# stage <run>...: copy the parameters and these runs to node-local disk.
stage() {
  mkdir -p "$SLURM_TMPDIR/exports"
  cp "$EXPORT/params.safetensors" "$SLURM_TMPDIR/exports/"
  for r in "$@"; do cp "$EXPORT/run_$r.safetensors" "$SLURM_TMPDIR/exports/"; done
  export ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports
}

# run <label> <threads> <zktfm arguments>...: one timed run.
run() {
  local label=$1 threads=$2
  shift 2
  echo "== $label, $threads threads, $(date +%T)"
  local status=0
  RAYON_NUM_THREADS=$threads "$TIME_BIN" -v "$BIN" "$@" \
    > "$OUT/$label.txt" 2> "$OUT/$label.time" || status=$?
  if [ "$status" != 0 ]; then echo "FAILED $label, exit $status"; tail -n 5 "$OUT/$label.time"; fi
  grep -E 'Maximum resident|Elapsed' "$OUT/$label.time" || true
}
