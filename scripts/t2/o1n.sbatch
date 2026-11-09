#!/bin/bash
# O1 at N = 4096 against TabPFN v2: the TACO query of PhishingWebsites at N = 4096 with
# one shard (N_max = 4096) and with four (N_max = 1024), against today's query from the
# v2 and v2p exports of o1n_export.sbatch, one row and a batch of 8, from the model
# inputs and from the raw rows; and PhishingWebsites at N = 1024, TACO and v2, as the
# control of T2's job 26196732. The binary, the node type, the 16 threads, WHIR and the
# flags of o1.sbatch, three runs of each with the repeats interleaved. BIND is the
# binding of o1n_common.sh: none (o1.sbatch's), or cores (speed.md's).
#
#     sbatch --export=ALL,BIND=none scripts/t2/o1n.sbatch
#     sbatch --export=ALL,BIND=cores scripts/t2/o1n.sbatch
#SBATCH --job-name=t2-o1n
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out

BIND=${BIND:-none}
OUT=${OUT:-$SLURM_SUBMIT_DIR/t2/t2-o1n-$BIND-$SLURM_JOB_ID}
source scripts/t2/o1n_common.sh
stage
TH=${THREADS:-16}
REPS=${REPS:-3}
TACO_RUNS=(PhishingWebsites_s0_N1024_r1_m4096 PhishingWebsites_s0_N4096_r1_m4096 PhishingWebsites_s0_N4096_r1_m1024)
V2_RUNS=(PhishingWebsites_s0_N1024 PhishingWebsites_s0_N4096)
for r in "${V2_RUNS[@]}"; do
  for d in "$ZKTFM_EXPORT_DIR_V2" "$ZKTFM_EXPORT_DIR_V2P"; do
    [ -e "$d/run_$r.safetensors" ] || { echo "missing $d/run_$r.safetensors"; exit 1; }
  done
done
for rep in $(seq 1 "$REPS"); do
  for b in 1 8; do
    for r in "${TACO_RUNS[@]}"; do
      brun "taco-$r-model-b$b-$rep" "$TH" "$BIND" -- prove-online --taco --run "$r" --batch "$b"
      brun "taco-$r-raw-b$b-$rep" "$TH" "$BIND" -- prove-online --taco --run "$r" --batch "$b" --raw
    done
    for r in "${V2_RUNS[@]}"; do
      brun "v2-$r-model-b$b-$rep" "$TH" "$BIND" -- prove-online --dir "$ZKTFM_EXPORT_DIR_V2" --run "$r" --batch "$b"
      brun "v2-$r-raw-b$b-$rep" "$TH" "$BIND" -- prove-online --dir "$ZKTFM_EXPORT_DIR_V2P" --run "$r" --batch "$b" --raw
    done
  done
done
echo "o1n done"
