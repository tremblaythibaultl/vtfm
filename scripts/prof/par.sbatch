#!/bin/bash
# The one-time phase of PhishingWebsites at N proven as 12 processes of 32 threads, one
# chunk each, one per socket (2 per node on 6 nodes), each process's memory interleaved
# over its socket's NUMA nodes (chunk_socket.sh); then verify-offline on the 12 proofs.
#     sbatch --export=ALL,N=2048 scripts/prof/par.sbatch
#SBATCH --job-name=prof-par
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=2
#SBATCH --ntasks-per-socket=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
REPO=${REPO:-$HOME/zktfm-prof-b2s}
cd "$REPO"
module load StdEnv/2023 rust
R=PhishingWebsites_s0_N$N
export BINS=$REPO/bin TIME_BIN=$(type -P time) EXPORT=/lustre09/project/6066561/louistt/exports/v2
export OUT=$REPO/prof/par-N$N-blake2s-$SLURM_JOB_ID ZKTFM_PROFILE=1
PROOFS=/scratch/louistt/zktfm-prof/proofs-$SLURM_JOB_ID
mkdir -p "$OUT" "$PROOFS" "$SLURM_TMPDIR/exports"
echo "job $SLURM_JOB_ID, nodes $SLURM_JOB_NODELIST, $(cat PROVENANCE)"
start=$(date +%s.%N)
srun --ntasks=12 --cpu-bind=cores --kill-on-bad-exit=0 bash scripts/prof/chunk_socket.sh "$R" zktfm "$PROOFS"
end=$(date +%s.%N)
echo "proving: wall $(awk "BEGIN { print $end - $start }") s" | tee "$OUT/wall.txt"
cp "$EXPORT/params.safetensors" "$EXPORT/run_$R.safetensors" "$SLURM_TMPDIR/exports/"
ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports RAYON_NUM_THREADS=32 "$TIME_BIN" -v "$BINS/zktfm" \
  verify-offline --run "$R" --proofs "$PROOFS" > "$OUT/verify.txt" 2> "$OUT/verify.time"
cat "$OUT/verify.txt"
sha256sum "$PROOFS"/chunk-*.json > "$OUT/proofs.sha256"
echo "par done"
