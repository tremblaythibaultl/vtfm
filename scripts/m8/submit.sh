#!/bin/bash
# Submit every cluster job of M8 on Rorqual, from the staged repository (docs/plan.md,
# M8): the build, then, once it has passed its smoke tests, the queries, the whole
# one-time phase of each run of the grid cut by blocks and in one sweep, the cut by
# columns of the two runs at N = 1024 as job arrays, and the single block chunks.
# The outputs land in m8/<job name>-<job id>/ under the repository.
#
#     cd ~/zktfm-m8 && bash scripts/m8/submit.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
REPO=$PWD

build=$(sbatch --parsable scripts/m8/build.sbatch)
dep="--dependency=afterok:$build --kill-on-invalid-dep=yes"
echo "build $build"

echo "queries $(sbatch --parsable $dep scripts/m8/queries.sbatch)"
echo "offline block $(sbatch --parsable $dep --array=0-7 --cpus-per-task=64 --mem=384G \
  --time=08:00:00 --export=ALL,CUT=block scripts/m8/offline_full.sbatch)"
echo "offline none $(sbatch --parsable $dep --array=0-7 --nodes=1 --cpus-per-task=192 \
  --mem=0 --time=08:00:00 --export=ALL,CUT=none scripts/m8/offline_full.sbatch)"
for run in PhishingWebsites_s0_N1024 cmc_s0_N1024; do
  echo "offline column $run $(sbatch --parsable $dep --account=rrg-ebrahimi_cpu \
    --array=0-24 --mem=64G --time=03:00:00 \
    --export=ALL,RUN=$run,CUT=column,BIN=$REPO/bin/zktfm,EXPORT=/lustre09/project/6066561/louistt/exports/v2 \
    scripts/prove_offline_rorqual.sbatch)"
done
for mode in repeats settings threads; do
  echo "chunks $mode $(sbatch --parsable $dep --export=ALL,MODE=$mode scripts/m8/chunks.sbatch)"
done
