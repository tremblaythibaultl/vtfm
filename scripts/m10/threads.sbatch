#!/bin/bash
# The queries and the batch of node.sbatch under its six modes at 32 threads instead of
# 16: on a Fir node the hiding opening at 16 threads stalls, at two to three times the
# plain one and by 2x between runs, while at 8 and 32 it is within the plain one's
# noise (diag.sbatch). Queries three times, the batch once.
#SBATCH --job-name=m10-threads
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

source scripts/m8/common.sh
OUT=$REPO/m10/${SLURM_JOB_NAME}-$SLURM_JOB_ID
mkdir -p "$OUT"
stage cmc_s0_N128 PhishingWebsites_s0_N1024
export ZKTFM_ZK_KEY=$SLURM_TMPDIR/zk.key
flags() {
  case $1 in
    whir) echo "--pcs whir" ;;
    whir-hidden) echo "--pcs whir --hidden" ;;
    whir-zk) echo "--pcs whir-zk" ;;
    whir-zk-hidden) echo "--pcs whir-zk --hidden" ;;
    zk) echo "--pcs whir-zk --zk" ;;
    zk-hidden) echo "--pcs whir-zk --zk --hidden" ;;
  esac
}
for mode in whir whir-hidden whir-zk whir-zk-hidden zk zk-hidden; do
  run "setup-$mode-1" 32 commit-params $(flags $mode)
  for rep in 1 2 3; do
    for r in cmc_s0_N128 PhishingWebsites_s0_N1024; do
      run "query-$r-$mode-$rep" 32 prove-online --run "$r" $(flags $mode)
    done
  done
  run "batch8-PhishingWebsites_s0_N1024-$mode-1" 32 \
    prove-online --run PhishingWebsites_s0_N1024 --batch 8 $(flags $mode)
done
echo "m10 threads done"
