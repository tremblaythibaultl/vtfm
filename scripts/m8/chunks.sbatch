#!/bin/bash
# M8, single block chunks of the one-time phase (block 3, chunk index 3 of the block cut),
# each run three times. MODE=repeats: every run of the grid under both commitments;
# MODE=settings: the settings of Table 1c at N = 1024; MODE=threads: the thread count.
#SBATCH --job-name=m8-chunks
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%j.out

source scripts/m8/common.sh
MODE=${MODE:-repeats}
T=$SLURM_CPUS_PER_TASK
chunk() { run "$1" "$2" prove-offline --run "$3" --cut block --chunk 3 --csv "$OUT/$1.csv" "${@:4}"; }

case "$MODE" in
  repeats)
    stage "${GRID[@]}"
    for rep in 1 2 3; do
      for r in "${GRID[@]}"; do
        chunk "block3-$r-whir-$rep" "$T" "$r" --pcs whir --cost-csv "$OUT/block3-$r-whir-$rep.cost.csv"
        chunk "block3-$r-trivial-$rep" "$T" "$r" --pcs trivial
      done
    done ;;
  settings)
    stage cmc_s0_N1024 PhishingWebsites_s0_N1024
    SETTINGS=("limb12:--limb-bits 12" "limb16:--limb-bits 16" "reduced:--policy reduced"
              "perchunk:--grouping per-chunk")
    for rep in 1 2 3; do
      for r in cmc_s0_N1024 PhishingWebsites_s0_N1024; do
        for s in "${SETTINGS[@]}"; do
          name=${s%%:*}
          read -ra args <<< "${s#*:}"
          chunk "setting-$r-$name-$rep" "$T" "$r" "${args[@]}"
        done
      done
    done ;;
  threads)
    stage cmc_s0_N512
    for rep in 1 2 3; do
      for t in 4 8 16 32 64; do
        chunk "threads-cmc_s0_N512-t$t-$rep" "$t" cmc_s0_N512
      done
    done ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
echo "chunks $MODE done"
