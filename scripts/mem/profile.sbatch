#!/bin/bash
# The memory of a process of the one-time phase over time: block 3 and column (3, 5)
# of PhishingWebsites at N = 1024 and 2048 against a prepared statement, at 32
# threads, the resident memory sampled every 250 ms (ZKTFM_PROFILE_RSS) beside the
# stages of ZKTFM_PROFILE, which now give the resident memory and its peak. BIN
# reuses a binary; LABEL tags the runs, e.g. the commit measured.
#     sbatch scripts/mem/profile.sbatch
#SBATCH --job-name=mem-profile
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
export REPO=${REPO:-$HOME/zktfm-mem}
source $REPO/scripts/setup/common.sh
build
stage ${P}1024 ${P}2048
RUNOUT=$OUT SCRATCH=$PROOFS
export OUT=$SLURM_TMPDIR/out
PROOFS=$SLURM_TMPDIR/proofs
PREP=$PROOFS/prepared
mkdir -p "$OUT" "$PROOFS"
trap 'cp "$OUT"/* "$RUNOUT"/; rm -rf "$SCRATCH"' EXIT
export ZKTFM_PROFILE_RSS=250
L=${LABEL:-base}
for n in ${NS:-1024 2048}; do
  for cut in block column; do
    run "$L-prepare-$cut-N$n" 0-191 --interleave=all prove-offline --run $P$n --cut $cut --prepare "$PREP/$cut$n" $OPTS
  done
  run "$L-block3-N$n" 0-31 --interleave=0-3 prove-offline --run $P$n --cut block --chunk 3 \
    --prepared "$PREP/block$n" --no-verify --out "$PROOFS/b$n" $OPTS
  for c in 54 60; do
    run "$L-column$c-N$n" 0-31 --interleave=0-3 prove-offline --run $P$n --cut column --chunk $c \
      --prepared "$PREP/column$n" --no-verify --out "$PROOFS/c$n" $OPTS
  done
  sha256sum "$PROOFS"/b$n/*.json "$PROOFS"/c$n/*.json | sed "s|$PROOFS/||" | tee "$OUT/$L-sha256-N$n.txt"
done
echo "profile done"
