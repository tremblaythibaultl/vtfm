#!/bin/bash
# M10a on the laptop: the cost of the hiding WHIR and of hidden weights. A query of
# cmc at N = 128 and of PhishingWebsites at N = 1024, a batch of 4 queries of cmc at
# N = 128, and block 3 of the phase A of cmc at N = 128 cut by blocks, each under
# WHIR, WHIR with hidden weights, the hiding WHIR and the hiding WHIR with hidden
# weights; the setup of com_W (its views proof, and under hidden weights its setup
# proof of the widths) under the four. One run each; the printouts and GNU time's
# reports go to results/m10/raw/. Usage, from the root of the crate:
# scripts/m10/laptop.sh
set -euo pipefail
BIN=./target/release/zktfm
OUT=results/m10/raw
mkdir -p $OUT
# The key of the hiding commitments, outside the repository.
export ZKTFM_ZK_KEY=${ZKTFM_ZK_KEY:-$(mktemp -d)/zk.key}
cargo build --release -q
modes="whir whir-hidden whir-zk whir-zk-hidden"
flags() {
  case $1 in
    whir) echo "--pcs whir" ;;
    whir-hidden) echo "--pcs whir --hidden" ;;
    whir-zk) echo "--pcs whir-zk" ;;
    whir-zk-hidden) echo "--pcs whir-zk --hidden" ;;
  esac
}
for mode in $modes; do
  /usr/bin/time -l $BIN commit-params $(flags $mode) > $OUT/setup_${mode}.txt 2>&1
  for run in cmc_s0_N128 PhishingWebsites_s0_N1024; do
    /usr/bin/time -l $BIN prove-online --run $run $(flags $mode) > $OUT/query_${run}_${mode}.txt 2>&1
  done
  /usr/bin/time -l $BIN prove-online --run cmc_s0_N128 --batch 4 $(flags $mode) > $OUT/batch4_cmc_s0_N128_${mode}.txt 2>&1
  /usr/bin/time -l $BIN prove-offline --run cmc_s0_N128 --cut block --chunk 3 $(flags $mode) > $OUT/block3_cmc_s0_N128_${mode}.txt 2>&1
done
