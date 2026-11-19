#!/bin/bash
# Invariant O1 of taco.md on a whole idle CPU node: the query of every TACO run of
# the staged TACO exports (common.sh), one row and a batch of 8, from the model inputs and from the raw rows,
# against today's TabPFN v2 query of the same dataset and N, from the v2 exports and
# from the v2p exports with raw rows where they exist; at 16 threads, under WHIR, the
# same binary, three runs of each with the repeats interleaved.
#
#     sbatch scripts/t2/o1.sbatch
#SBATCH --job-name=t2-o1
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out

source scripts/t2/common.sh
stage
T=${T:-16}
REPS=${REPS:-3}
TACO_RUNS=(cmc_s0_N128_r1_m4096 cmc_s0_N1024_r1_m4096 PhishingWebsites_s0_N128_r1_m4096
           PhishingWebsites_s0_N1024_r1_m4096 PhishingWebsites_s0_N4096_r1_m4096
           PhishingWebsites_s0_N4096_r1_m1024)
V2_RUNS=(cmc_s0_N128 cmc_s0_N1024 PhishingWebsites_s0_N128 PhishingWebsites_s0_N1024)
for rep in $(seq 1 "$REPS"); do
  for b in 1 8; do
    for r in "${TACO_RUNS[@]}"; do
      run "taco-$r-model-b$b-$rep" "$T" prove-online --taco --run "$r" --batch "$b"
      run "taco-$r-raw-b$b-$rep" "$T" prove-online --taco --run "$r" --batch "$b" --raw
    done
    for r in "${V2_RUNS[@]}"; do
      run "v2-$r-model-b$b-$rep" "$T" prove-online --dir "$ZKTFM_EXPORT_DIR_V2" --run "$r" --batch "$b"
      if [ -e "$ZKTFM_EXPORT_DIR_V2P/run_$r.safetensors" ]; then
        run "v2-$r-raw-b$b-$rep" "$T" prove-online --dir "$ZKTFM_EXPORT_DIR_V2P" --run "$r" --batch "$b" --raw
      fi
    done
  done
done
echo "o1 done"
