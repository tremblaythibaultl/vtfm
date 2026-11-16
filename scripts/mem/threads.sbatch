#!/bin/bash
# One block chunk at several thread counts, alone on a node, against a prepared
# statement: PhishingWebsites at N (default 2048), block 3, the resident memory
# sampled. EXTRA adds options to prove-offline, e.g. --keep-trees.
#     sbatch --export=ALL,BIN=... scripts/mem/threads.sbatch
#SBATCH --job-name=mem-threads
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:12:00
#SBATCH --output=%x-%j.out
export REPO=${REPO:-$HOME/zktfm-mem}
source $REPO/scripts/setup/common.sh
build
N=${N:-2048}
stage $P$N
RUNOUT=$OUT SCRATCH=$PROOFS
export OUT=$SLURM_TMPDIR/out
PROOFS=$SLURM_TMPDIR/proofs
PREP=$PROOFS/prepared
mkdir -p "$OUT" "$PROOFS"
trap 'cp "$OUT"/* "$RUNOUT"/; rm -rf "$SCRATCH"' EXIT
export ZKTFM_PROFILE_RSS=500
run "prepare-block-N$N" 0-191 --interleave=all prove-offline --run $P$N --cut block --prepare "$PREP/block$N" $OPTS
for spec in ${SPECS:-0-31:0-3 0-47:0-3 0-63:0-3 0-95:0-3 0-191:all}; do
  cpus=${spec%%:*} mem=${spec#*:}
  t=$(numactl --physcpubind="$cpus" nproc)
  run "${LABEL:-}block${BLOCK:-3}-N$N-t$t" "$cpus" --interleave=$mem prove-offline --run $P$N --cut block --chunk ${BLOCK:-3} \
    --prepared "$PREP/block$N" --no-verify --out "$PROOFS/t$t" $OPTS ${EXTRA:-}
done
sha256sum "$PROOFS"/t*/*.json | sed "s|$PROOFS/||" | tee "$OUT/sha256.txt"
echo "threads done"
