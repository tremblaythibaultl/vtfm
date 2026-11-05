#!/bin/bash
# The one-time phase of PhishingWebsites at N, cut by blocks, its 12 chunks proven in
# turn by one process of 32 threads bound to cores 0-31 (NUMA nodes 0 and 1), memory
# placed by MEMPOLICY; TAG names the variant in the output's label.
#     sbatch --export=ALL,N=1024,TAG=blake2s scripts/prof/offline.sbatch
#     sbatch --export=ALL,N=2048,TAG=blake2sil,MEMPOLICY=--interleave=0-3 scripts/prof/offline.sbatch
#SBATCH --job-name=prof-offline
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out
TAG=${TAG:-blake2s}
OUT=$HOME/zktfm-prof-b2s/prof/offline-N$N-$TAG-$SLURM_JOB_ID
source scripts/prof/common.sh
stage PhishingWebsites_s0_N$N
run "offline-N$N-$TAG" 32 prove-offline --run PhishingWebsites_s0_N$N --cut block \
  --csv "$OUT/chunks.csv" --cost-csv "$OUT/cost.csv"
echo "offline done"
