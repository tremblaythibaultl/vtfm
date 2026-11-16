#!/bin/bash
# TACO's one-time phase of the run RUN at scale (T3's statement, one shard): the
# compressor cut by blocks, its test rows and the predictor, one process of 32 threads
# per chunk, all at once over the nodes of the job, each after its own statement, or
# under PREPARE=1 against the statement which `--prepare` made once per node, on its
# local disk, with 64 threads, before them. Then the proofs to the shared file system and verify-offline --taco
# on them, which prints the com_KV digest that scale/online.sbatch trusts. The latency
# is from the start of the first process to the end of the last, the proofs then on
# the local disks of the nodes; the exports are staged before. MAP places the chunks:
# task p of srun's block distribution (ntasks-per-node tasks per node, in order) proves
# chunk MAP[p], or none when it is "-"; srun starts one task per entry of MAP. BIN is the binary of scripts/setup/build.sbatch, REPO=$HOME/zktfm-mem.
# A block chunk of PhishingWebsites peaks at 148 GB at N = 4096: five on a node of
# 768 GB thrash (job 26532203), so that three is the most a node takes.
#     sbatch --nodes=4 --ntasks-per-node=4 --ntasks-per-socket=2 --cpus-per-task=32 --time=00:20:00 \
#       --export=ALL,RUN=PhishingWebsites_s0_N4096_r1_m4096,MAP="0 1 2 12 3 4 5 13 6 7 8 - 9 10 11 -",BIN=... \
#       scripts/scale/phase.sbatch
#SBATCH --job-name=scale-phase
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --output=%x-%j.out
set -euo pipefail
REPO=${REPO:-$HOME/zktfm-mem}
TACO=${TACO:-/lustre09/project/6066561/louistt/tfm/exports/taco}
OUT=${OUT:-$REPO/runs/$SLURM_JOB_NAME-$SLURM_JOB_ID}
SHARED=/scratch/louistt/zktfm-scale/$SLURM_JOB_ID
cd "$REPO"
TIME_BIN=$(type -P time)
export TIME_BIN BIN OUT MAP=${MAP:-} INTERLEAVE=${INTERLEAVE:-} PREP=
mkdir -p "$OUT" "$SHARED/proofs"
now() { date +%s.%N; }
since() { awk "BEGIN { printf \"%.1f\", $(now) - $1 }"; }
echo "node $(hostname), job $SLURM_JOB_ID, nodes $SLURM_JOB_NODELIST, $SLURM_NTASKS tasks of $SLURM_CPUS_PER_TASK cores, run $RUN, binary $BIN, $(cat PROVENANCE)"
echo "map: ${MAP:-in order}"
t=$(now)
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=1 --kill-on-bad-exit=1 bash -c \
  'mkdir -p "$SLURM_TMPDIR/taco" && cp "$1"/params_f.safetensors "$1"/params_g.safetensors "$1/run_$2.safetensors" "$SLURM_TMPDIR/taco/"' _ "$TACO" "$RUN"
echo "exports staged in $(since "$t") s: $(ls -la "$TACO/run_$RUN.safetensors" | awk '{print $5}') B"
export ZKTFM_EXPORT_DIR_TACO=$SLURM_TMPDIR/taco
"$BIN" prove-offline --taco --run "$RUN" --cut block --list | tee "$OUT/chunks.txt"
n=$(wc -l < "$OUT/chunks.txt")
tasks=$n
if [ -n "$MAP" ]; then tasks=$(wc -w <<< "$MAP"); fi
LOCAL=$SLURM_TMPDIR/proofs
t0=$(now)
if [ -n "${PREPARE:-}" ]; then
  srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=64 --cpu-bind=none --kill-on-bad-exit=1 bash -c \
    'h=$(hostname -s); RAYON_NUM_THREADS=64 numactl --interleave=all "$TIME_BIN" -v "$BIN" prove-offline --taco --run "$1" --cut block --prepare "$SLURM_TMPDIR/prepared" > "$2/prepare-$h.txt" 2> "$2/prepare-$h.err"; echo "prepare on $h: exit $?, wall $(awk "/Elapsed/ { print \$NF }" "$2/prepare-$h.err"), peak $(awk "/Maximum resident/ { printf \"%.1f\", \$6 / 1048576 }" "$2/prepare-$h.err") GB, $(du -sb "$SLURM_TMPDIR/prepared" | cut -f1) B"' _ "$RUN" "$OUT" | sort | tee "$OUT/prepare.txt"
  export PREP=$SLURM_TMPDIR/prepared
  echo "prepared: wall $(since "$t0") s" | tee "$OUT/wall.txt"
fi
srun --ntasks="$tasks" --cpu-bind=cores --kill-on-bad-exit=0 bash scripts/scale/chunk_task.sh "$RUN" "$LOCAL" | sort | tee "$OUT/tasks.txt" || echo "A CHUNK FAILED"
echo "the $n chunks: wall $(since "$t0") s from the start" | tee -a "$OUT/wall.txt"
t1=$(now)
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=1 --kill-on-bad-exit=1 bash -c \
  'cp "$1"/chunk-*.json "$2"/ 2> /dev/null; true' _ "$LOCAL" "$SHARED/proofs"
echo "proofs copied to $SHARED/proofs in $(since "$t1") s" | tee -a "$OUT/wall.txt"
(cd "$SHARED/proofs" && ls -l chunk-*.json | awk '{print $9, $5}' && sha256sum chunk-*.json) > "$OUT/proofs.txt"
awk 'NF == 2 && $1 ~ /^chunk/ { s += $2 } END { print "proof files:", NR ? s : 0, "B" }' "$OUT/proofs.txt" | tee -a "$OUT/wall.txt"
mkdir -p "$SLURM_TMPDIR/verify"
cp "$SHARED"/proofs/chunk-*.json "$SLURM_TMPDIR/verify/"
RAYON_NUM_THREADS=32 numactl --physcpubind=0-31 --interleave=0-3 "$TIME_BIN" -v "$BIN" verify-offline --taco \
  --run "$RUN" --proofs "$SLURM_TMPDIR/verify" > "$OUT/verify.txt" 2> "$OUT/verify.err" || echo "VERIFY FAILED"
cat "$OUT/verify.txt"
grep -E 'Maximum resident|Elapsed' "$OUT/verify.err"
echo "phase done"
