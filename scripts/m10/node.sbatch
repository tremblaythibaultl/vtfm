#!/bin/bash
# M10a and M11 on a node (docs/m10.md, docs/m11.md): the cost of the hiding WHIR, of
# hidden weights and of zero-knowledge at the scale of M8. A query of cmc at N = 128 and of PhishingWebsites at N = 1024 at
# 16 threads, a batch of 8 queries of PhishingWebsites at N = 1024, and block 3 of the
# block cut of PhishingWebsites at N = 1024 at 32 threads, each under WHIR, WHIR with
# hidden weights, the hiding WHIR, the hiding WHIR with hidden weights, and the masked
# proofs of M11 (--zk) with public and with hidden weights; the setup of com_W under
# the six. Each run three times, about 15 openings of a published commitment in all,
# under the 64 of --zk-openings. The binary is the one build.sbatch made from the
# staged code; submit.sh submits both.
#SBATCH --job-name=m10-node
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out

source scripts/m8/common.sh
OUT=$REPO/m10/${SLURM_JOB_NAME}-$SLURM_JOB_ID
mkdir -p "$OUT"
stage cmc_s0_N128 PhishingWebsites_s0_N1024
# The key of the hiding commitments, made once per job on node-local disk.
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
for rep in 1 2 3; do
  for mode in whir whir-hidden whir-zk whir-zk-hidden zk zk-hidden; do
    run "setup-$mode-$rep" 16 commit-params $(flags $mode)
    for r in cmc_s0_N128 PhishingWebsites_s0_N1024; do
      run "query-$r-$mode-$rep" 16 prove-online --run "$r" $(flags $mode)
    done
    run "batch8-PhishingWebsites_s0_N1024-$mode-$rep" 16 \
      prove-online --run PhishingWebsites_s0_N1024 --batch 8 $(flags $mode)
    run "block3-PhishingWebsites_s0_N1024-$mode-$rep" 32 \
      prove-offline --run PhishingWebsites_s0_N1024 --cut block --chunk 3 $(flags $mode)
  done
done
echo "m10 node done"
