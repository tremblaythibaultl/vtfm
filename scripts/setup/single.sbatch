#!/bin/bash
# The statement prepared once (prove-offline --prepare) and the chunks proven against
# it (--prepared --no-verify), on one node, PhishingWebsites at N = 1024 and 2048:
# the preparation of each cut at 32 and 192 threads, the chunks of base.sbatch at 32
# threads, their proofs the same bytes as base.sbatch's (sha256); then at N = 2048 the chunks of the cut
# by columns at other thread counts, and block 3 whole on the node, then two blocks
# (column_node.sh).
#     sbatch scripts/setup/single.sbatch
#SBATCH --job-name=setup-single
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out
source ${REPO:-$HOME/zktfm-setup}/scripts/setup/common.sh
build
stage ${P}1024 ${P}2048
# The statements, the proofs and the outputs on the local disk of the node, the
# outputs copied at the end: a write to the shared file system may stall for seconds.
RUNOUT=$OUT SCRATCH=$PROOFS
export OUT=$SLURM_TMPDIR/out
PROOFS=$SLURM_TMPDIR/proofs
PREP=$PROOFS/prepared
mkdir -p "$OUT" "$PROOFS"
trap 'cp "$OUT"/* "$RUNOUT"/; rm -rf "$SCRATCH"' EXIT
for n in ${NS:-1024 2048}; do
  for cut in block column; do
    run "prepare-$cut-N$n-t32" 0-31 --interleave=0-3 prove-offline --run $P$n --cut $cut --prepare "$PREP/$cut$n-t32" $OPTS
    rm -rf "$PREP/$cut$n-t32"
    run "prepare-$cut-N$n-t192" 0-191 --interleave=all prove-offline --run $P$n --cut $cut --prepare "$PREP/$cut$n" $OPTS
    du -sh "$PREP/$cut$n" | sed "s|$PROOFS/||"
  done
  run "block3-N$n" 0-31 --interleave=0-3 prove-offline --run $P$n --cut block --chunk 3 \
    --prepared "$PREP/block$n" --no-verify --out "$PROOFS/b$n" $OPTS
  # The same chunk after its own pass of phase A, verified in the process.
  run "block3-N$n-direct" 0-31 --interleave=0-3 prove-offline --run $P$n --cut block --chunk 3 \
    --out "$PROOFS/direct$n" $OPTS
  for c in 54 60 71; do
    run "column$c-N$n" 0-31 --interleave=0-3 prove-offline --run $P$n --cut column --chunk $c \
      --prepared "$PREP/column$n" --no-verify --out "$PROOFS/c$n" $OPTS
  done
  sha256sum "$PROOFS"/b$n/*.json "$PROOFS"/direct$n/*.json "$PROOFS"/c$n/*.json | sed "s|$PROOFS/||" | tee "$OUT/sha256-N$n.txt"
done
n=2048
for t in 6 8 16; do
  run "column60-N$n-t$t" 96-$((95 + t)) --localalloc prove-offline --run $P$n --cut column --chunk 60 \
    --prepared "$PREP/column$n" --no-verify $OPTS
done
for c in 54 71; do
  run "column$c-N$n-t48" 0-47 --interleave=0,1 prove-offline --run $P$n --cut column --chunk $c \
    --prepared "$PREP/column$n" --no-verify $OPTS
done
# Block 3 whole on the node, then blocks 3 and 9 together, as a node of phase.sbatch.
for blocks in 3 3,9; do
  LABEL="node$blocks-" bash scripts/setup/column_node.sh $P$n "$PREP/column$n" "$PROOFS/node$blocks" $blocks $OPTS
done
echo "single done"
