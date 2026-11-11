#!/bin/bash
# The whole one-time phase of speed.md, PhishingWebsites at N = 1024 cut by blocks,
# then verified. MODE chooses how:
#
#   seq   one process proves the 12 chunks in turn (the baseline's way), on one node;
#   par   12 processes of 32 threads, one chunk each, bound to their cores by srun,
#         6 per node on two nodes, then `verify-offline` on the 12 files;
#   waves the same 12 processes on one node, 6 at a time.
#
# BIN is the binary of $BINS, OPTS options of every process (e.g. "--limb-bits 20").
# The proofs land in $PROOFS, on scratch.
#
#     sbatch --export=ALL,MODE=seq,BIN=base scripts/speed/phase.sbatch
#     sbatch --nodes=2 --export=ALL,MODE=par,BIN=new scripts/speed/phase.sbatch
#SBATCH --job-name=speed-phase
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=6
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

MODE=${MODE:-par}
BIN=${BIN:-new}
OUT=${OUT:-${SLURM_SUBMIT_DIR}/speed/phase-$MODE-$BIN${TAG:+-$TAG}-$SLURM_JOB_ID}
source scripts/speed/common.sh
R=${RUN:-PhishingWebsites_s0_N1024}
PROOFS=${PROOFS:-/scratch/louistt/zktfm-speed/proofs-$SLURM_JOB_ID}
mkdir -p "$PROOFS"
read -ra opts <<< "${OPTS:-}"
stage "$R"
export EXPORT OUT BINS TIME_BIN
echo "mode $MODE, binary $BIN, options ${OPTS:-none}, $SLURM_JOB_NUM_NODES nodes, proofs $PROOFS"

start=$(date +%s.%N)
case "$MODE" in
  seq)
    # The baseline's binary has no --out: its proofs are verified in the process.
    out=()
    [ "$BIN" != base ] && out=(--out "$PROOFS")
    run "phase" "$SLURM_CPUS_PER_TASK" "$BIN" prove-offline --run "$R" --cut block \
      "${out[@]}" "${opts[@]}" ;;
  par)
    srun --ntasks=12 --cpu-bind=cores --kill-on-bad-exit=0 \
      bash scripts/speed/chunk_task.sh "$R" "$BIN" "$PROOFS" "${opts[@]}" ;;
  waves)
    for wave in 0 6; do
      srun --ntasks=6 --cpu-bind=cores --kill-on-bad-exit=0 --export=ALL,FIRST=$wave \
        bash scripts/speed/chunk_task.sh "$R" "$BIN" "$PROOFS" "${opts[@]}"
    done ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
end=$(date +%s.%N)
echo "proving: wall $(awk "BEGIN { print $end - $start }") s" | tee "$OUT/wall.txt"

if [ "$MODE" != seq ] || [ "$BIN" != base ]; then
  run "verify" "$SLURM_CPUS_PER_TASK" "$BIN" verify-offline --run "$R" --proofs "$PROOFS" "${opts[@]}"
  du -sb "$PROOFS" | tee -a "$OUT/wall.txt"
  sha256sum "$PROOFS"/chunk-*.json > "$OUT/proofs.sha256"
fi
echo "phase $MODE done"
