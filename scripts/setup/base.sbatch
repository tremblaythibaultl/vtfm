#!/bin/bash
# The breakdown of a process of the one-time phase outside its prover: one block chunk
# and three chunks of the cut by columns (the part before the item attention, one
# column, the rest of the block) of PhishingWebsites at N = 1024 and 2048, each alone
# on the node at 32 threads, with the stages of ZKTFM_PROFILE.
#     sbatch scripts/setup/base.sbatch
#SBATCH --job-name=setup-base
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:25:00
#SBATCH --output=%x-%j.out
source ${REPO:-$HOME/zktfm-setup}/scripts/setup/common.sh
build
stage ${P}1024 ${P}2048
for n in ${NS:-1024 2048}; do
  run "block3-N$n" 0-31 --interleave=0-3 prove-offline --run $P$n --cut block --chunk 3 --out "$PROOFS/b$n" $OPTS
  for c in 54 60 71; do
    run "column$c-N$n" 0-31 --interleave=0-3 prove-offline --run $P$n --cut column --chunk $c --out "$PROOFS/c$n" $OPTS
  done
  sha256sum "$PROOFS"/b$n/*.json "$PROOFS"/c$n/*.json | sed "s|$PROOFS/||" | tee "$OUT/sha256-N$n.txt"
done
echo "base done"
