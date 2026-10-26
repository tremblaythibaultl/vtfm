#!/bin/bash
# M8, the whole one-time phase of each run of the grid under one cut, one task per run
# (--array=0-7, the order of GRID in common.sh). CUT is block or none; the resources
# are given on the command line by submit.sh.
#SBATCH --job-name=m8-offline
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --output=%x-%A_%a.out

source scripts/m8/common.sh
CUT=${CUT:-block}
r=${GRID[$SLURM_ARRAY_TASK_ID]}
stage "$r"
run "full-$r-$CUT" "$SLURM_CPUS_PER_TASK" prove-offline --run "$r" --cut "$CUT" \
  --csv "$OUT/full-$r-$CUT.csv" --cost-csv "$OUT/full-$r-$CUT.cost.csv"
echo "offline $r $CUT done"
