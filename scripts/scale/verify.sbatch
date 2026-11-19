#!/bin/bash
# The verifier of TACO's one-time phase, timed apart from its provers: `verify-offline
# --taco` on the chunk proofs of a run of scale/phase.sbatch (PHASE=<its output
# directory>; the proofs are those it left in /scratch/louistt/zktfm-scale/<its job>/proofs,
# checked against the SHA-256 of its proofs.txt), copied to the local disk of the node
# first, REPS times (3) on each thread count of THREADS (default "32 1"): on the cores 0
# to threads - 1 of one socket, the memory interleaved over the NUMA nodes of the socket
# as in scale/phase.sbatch, and local on one thread. A run prints three times: the
# checkpoint and com_R remade from the export, the chunk files read and parsed, and the
# verifier. It must accept and return the com_KV of PHASE/verify.txt.
#     sbatch --export=ALL,RUN=PhishingWebsites_s0_N4096_r1_m4096,PHASE=...,BIN=... scripts/scale/verify.sbatch
#SBATCH --job-name=scale-verify
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
set -euo pipefail
REPO=${REPO:-$HOME/zktfm-mem}
TACO=${TACO:-/lustre09/project/6066561/louistt/tfm/exports/taco_cuda}
OUT=${OUT:-$REPO/runs/$SLURM_JOB_NAME-$SLURM_JOB_ID}
PROOFS=${PROOFS:-/scratch/louistt/zktfm-scale/${PHASE##*-}/proofs}
REPS=${REPS:-3}
cd "$REPO"
TIME_BIN=$(type -P time)
LOCAL=$SLURM_TMPDIR/verify-$RUN
mkdir -p "$OUT" "$SLURM_TMPDIR/taco" "$LOCAL"
want=$(grep -o 'com_KV digest [0-9a-f]*' "$PHASE/verify.txt" | awk '{print $3}')
echo "node $(hostname), job $SLURM_JOB_ID, run $RUN, binary $BIN, proofs $PROOFS, com_KV of the phase $want, $(cat PROVENANCE)"
[ -n "$want" ] || { echo "no com_KV digest in $PHASE/verify.txt"; exit 1; }
cp "$TACO"/params_f.safetensors "$TACO"/params_g.safetensors "$TACO/run_$RUN.safetensors" "$SLURM_TMPDIR/taco/"
cp "$PROOFS"/chunk-*.json "$LOCAL/"
(cd "$LOCAL" && sha256sum chunk-*.json) > "$OUT/proofs.sha256"
grep -E '^[0-9a-f]{64} ' "$PHASE/proofs.txt" | diff -q - "$OUT/proofs.sha256" > /dev/null \
  || { echo "the proofs of $PROOFS are not those of $PHASE/proofs.txt"; exit 1; }
echo "$(wc -l < "$OUT/proofs.sha256") chunk files of $(du -sb "$LOCAL" | cut -f1) B, those of $PHASE/proofs.txt"
export ZKTFM_EXPORT_DIR_TACO=$SLURM_TMPDIR/taco
for rep in $(seq "$REPS"); do
  for threads in ${THREADS:-32 1}; do
    label=verify-t$threads-$rep
    mem=--localalloc
    [ "$threads" -gt 1 ] && mem=--interleave=0-3
    status=0
    RAYON_NUM_THREADS=$threads numactl --physcpubind=0-$((threads - 1)) $mem "$TIME_BIN" -v \
      "$BIN" verify-offline --taco --run "$RUN" --proofs "$LOCAL" > "$OUT/$label.txt" 2> "$OUT/$label.err" || status=$?
    got=$(grep -o 'com_KV digest [0-9a-f]*' "$OUT/$label.txt" | awk '{print $3}' || true)
    echo "== $label: exit $status, com_KV $([ "$got" = "$want" ] && echo "that of the phase" || echo "DIFFERS: $got"), wall $(awk '/Elapsed/ { print $NF }' "$OUT/$label.err"), peak $(awk '/Maximum resident/ { printf "%.2f", $6 / 1048576 }' "$OUT/$label.err") GB"
    grep -hE 'accepted|^checkpoint and com_R' "$OUT/$label.txt" | cut -c 1-330 || true
  done
done
echo "verify done"
