#!/bin/bash
# The online phase: row 0 of PhishingWebsites at each N, 16 threads bound to cores
# 0-15, three runs each.
#SBATCH --job-name=prof-query
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
source scripts/prof/common.sh
NS=${NS:-256 512 1024 2048}
stage $(for n in $NS; do echo PhishingWebsites_s0_N$n; done)
for rep in 1 2 3; do
  for n in $NS; do
    run "query-N$n-blake2s-$rep" 16 prove-online --run PhishingWebsites_s0_N$n --csv "$OUT/query-N$n-blake2s-$rep.csv"
  done
done
echo "queries done"
