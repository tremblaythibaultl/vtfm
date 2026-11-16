#!/bin/bash
# Variants of the prover against one prepared statement, PhishingWebsites at N = 2048
# (NS), 32 threads: block 3, the part of block 3 before its item attention (column
# chunk 54) and the attention of column (3, 5) (chunk 60), each under every variant
# of VARIANTS, `label:extra arguments` separated by `|`, the resident memory sampled.
# The SHA-256 of every proof is printed, to be compared across variants and with
# the proofs of profile.sbatch.
#     sbatch --export=ALL,VARIANTS='keep:--keep-trees|default:' scripts/mem/compare.sbatch
#SBATCH --job-name=mem-compare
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
NS=${NS:-2048}
stage $(for n in $NS; do echo ${P}$n; done)
RUNOUT=$OUT SCRATCH=$PROOFS
export OUT=$SLURM_TMPDIR/out
PROOFS=$SLURM_TMPDIR/proofs
PREP=$PROOFS/prepared
mkdir -p "$OUT" "$PROOFS"
trap 'cp "$OUT"/* "$RUNOUT"/; rm -rf "$SCRATCH"' EXIT
export ZKTFM_PROFILE_RSS=250
IFS='|' read -ra VS <<< "${VARIANTS:-keep:--keep-trees|default:}"
for n in $NS; do
  for cut in block column; do
    run "prepare-$cut-N$n" 0-191 --interleave=all prove-offline --run $P$n --cut $cut --prepare "$PREP/$cut$n" $OPTS
  done
  for v in "${VS[@]}"; do
    L=${v%%:*} EXTRA=${v#*:}
    run "$L-block3-N$n" 0-31 --interleave=0-3 prove-offline --run $P$n --cut block --chunk ${BLOCK:-3} \
      --prepared "$PREP/block$n" --no-verify --out "$PROOFS/$L-b$n" $OPTS $EXTRA
    for c in ${COLUMNS:-54 60}; do
      run "$L-column$c-N$n" 0-31 --interleave=0-3 prove-offline --run $P$n --cut column --chunk $c \
        --prepared "$PREP/column$n" --no-verify --out "$PROOFS/$L-c$n" $OPTS $EXTRA
    done
    sha256sum "$PROOFS"/$L-b$n/*.json "$PROOFS"/$L-c$n/*.json | sed "s|$PROOFS/||" | tee "$OUT/$L-sha256-N$n.txt"
  done
done
echo "compare done"
