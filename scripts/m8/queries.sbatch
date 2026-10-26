#!/bin/bash
# M8, the queries: the grid of N and F under both commitments with the cache opening of
# 1 and 16 queries, the settings of Table 1c at N = 1024, and the thread count, each
# run three times.
#SBATCH --job-name=m8-queries
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out

source scripts/m8/common.sh
# PARTS chooses among grid, settings and threads, comma-separated; default all three.
PARTS=${PARTS:-grid,settings,threads}
part() { [[ ",$PARTS," == *",$1,"* ]]; }
RUNS=("${GRID[@]}" pendigits_s0_N1024 phoneme_s0_N128)
stage "${RUNS[@]}"
T=$SLURM_CPUS_PER_TASK

part grid && for rep in 1 2 3; do
  for r in "${RUNS[@]}"; do
    run "grid-$r-whir-$rep" "$T" prove-online --run "$r" --pcs whir --cache-openings 1,16 \
      --csv "$OUT/grid-$r-whir-$rep.cost.csv"
    run "grid-$r-trivial-$rep" "$T" prove-online --run "$r" --pcs trivial \
      --csv "$OUT/grid-$r-trivial-$rep.cost.csv"
  done
done

SETTINGS=("limb12:--limb-bits 12" "limb16:--limb-bits 16" "reduced:--policy reduced"
          "cut:--policy cut" "perchunk:--grouping per-chunk")
part settings && for rep in 1 2 3; do
  for r in cmc_s0_N1024 PhishingWebsites_s0_N1024; do
    for s in "${SETTINGS[@]}"; do
      name=${s%%:*}
      read -ra args <<< "${s#*:}"
      run "setting-$r-$name-$rep" "$T" prove-online --run "$r" "${args[@]}" \
        --csv "$OUT/setting-$r-$name-$rep.cost.csv"
    done
  done
done

part threads && for rep in 1 2 3; do
  for t in 1 2 4 8 16 32 64; do
    run "threads-PhishingWebsites_s0_N1024-t$t-$rep" "$t" prove-online --run PhishingWebsites_s0_N1024
  done
done
echo "queries done"
