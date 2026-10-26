#!/bin/bash
# M8, the code items re-measured on a node (docs/m8.md, not yet submitted): queries
# under the stacked lookups and the unbatched leaves, alone and in batches of 2 to 16
# rows in one proof, at 16 threads; and block 3 of the block cut at N = 1024, whose
# memory the stacked trees could change, at 32 threads. Each run three times. Submit
# after build.sbatch has rebuilt $REPO/bin/zktfm from the M8 code:
#
#     sbatch --cpus-per-task=32 scripts/m8/batch.sbatch
#SBATCH --job-name=m8-batch
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out

source scripts/m8/common.sh
stage "${GRID[@]}"
for rep in 1 2 3; do
  for r in "${GRID[@]}"; do
    run "grid-$r-whir-$rep" 16 prove-online --run "$r" --csv "$OUT/grid-$r-whir-$rep.cost.csv"
  done
  for r in cmc_s0_N128 PhishingWebsites_s0_N1024; do
    for k in 2 4 8 16; do
      run "batch-$r-k$k-$rep" 16 prove-online --run "$r" --batch "$k"
    done
  done
  for r in cmc_s0_N1024 PhishingWebsites_s0_N1024; do
    run "block3-$r-whir-$rep" 32 prove-offline --run "$r" --cut block --chunk 3 \
      --csv "$OUT/block3-$r-whir-$rep.csv" --cost-csv "$OUT/block3-$r-whir-$rep.cost.csv"
  done
done
echo "batch done"
