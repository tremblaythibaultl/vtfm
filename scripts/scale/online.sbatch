#!/bin/bash
# TACO's online phase of the run RUN against the com_KV of its proven one-time phase:
# `prove-online --taco --trust-com-kv <digest>`, the digest read from the verify.txt of
# scale/phase.sbatch (PHASE=<its output directory>). One query and a batch of 8, from
# the model inputs and from the raw rows (--raw, the preprocessing of M9 included), on
# 16 and on 32 cores of one socket bound with local memory (THREADS, e.g. THREADS=1 for
# the verifier on one thread, which runs in the process of the prover), three runs each.
# Every run proves and verifies; the times, the proof size and the peak memory are its
# printout. A raw query is verified against the com_S_0 of that verify.txt too
# (`--trust-com-s`), when it prints one.
#     sbatch --export=ALL,RUN=PhishingWebsites_s0_N4096_r1_m4096,PHASE=...,BIN=... scripts/scale/online.sbatch
#SBATCH --job-name=scale-online
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.out
set -euo pipefail
REPO=${REPO:-$HOME/zktfm-mem}
TACO=${TACO:-/lustre09/project/6066561/louistt/tfm/exports/taco_cuda}
OUT=${OUT:-$REPO/runs/$SLURM_JOB_NAME-$SLURM_JOB_ID}
REPS=${REPS:-3}
cd "$REPO"
TIME_BIN=$(type -P time)
mkdir -p "$OUT" "$SLURM_TMPDIR/taco"
digest=$(grep -o 'com_KV digest [0-9a-f]*' "$PHASE/verify.txt" | awk '{print $3}')
echo "node $(hostname), job $SLURM_JOB_ID, run $RUN, binary $BIN, proven com_KV $digest, $(cat PROVENANCE)"
[ -n "$digest" ] || { echo "no com_KV digest in $PHASE/verify.txt"; exit 1; }
digest_s=$(grep -o 'com_S_0 digest [0-9a-f]*' "$PHASE/verify.txt" | awk '{print $3}' || true)
cp "$TACO"/params_f.safetensors "$TACO"/params_g.safetensors "$TACO/run_$RUN.safetensors" "$SLURM_TMPDIR/taco/"
export ZKTFM_EXPORT_DIR_TACO=$SLURM_TMPDIR/taco
for rep in $(seq "$REPS"); do
  for threads in ${THREADS:-16 32}; do
    for from in ${FROMS:-inputs raw}; do
      for b in 1 8; do
        label=$from-b$b-t$threads-$rep
        extra=()
        [ "$from" = raw ] && extra=(--raw ${digest_s:+--trust-com-s "$digest_s"})
        status=0
        RAYON_NUM_THREADS=$threads numactl --physcpubind=0-$((threads - 1)) --localalloc "$TIME_BIN" -v \
          "$BIN" prove-online --taco --run "$RUN" --batch "$b" --trust-com-kv "$digest" "${extra[@]}" \
          > "$OUT/$label.txt" 2> "$OUT/$label.err" || status=$?
        echo "== $label: exit $status, wall $(awk '/Elapsed/ { print $NF }' "$OUT/$label.err"), peak $(awk '/Maximum resident/ { printf "%.2f", $6 / 1048576 }' "$OUT/$label.err") GB"
        grep -hE '^TACO run|^com_KV|^com_S_0|^time:|^proof:|^per query' "$OUT/$label.txt" | cut -c 1-240 || true
      done
    done
  done
done
echo "online done"
