#!/bin/bash
# M11 on the laptop: the cost of the masked proofs against the hiding WHIR of M10a,
# measured in one session. A query of cmc at N = 128 and of PhishingWebsites at
# N = 1024, a batch of 4 queries of cmc at N = 128, and block 3 of the phase A of cmc
# at N = 128 cut by blocks, each under the hiding WHIR (`whir-zk`, M10a), the masked
# proofs (`zk`) and the masked proofs under hidden weights (`zk-hidden`); the setup
# of com_W under the three. One run each; the printouts and GNU time's reports go to
# results/m11/raw/. Usage, from the root of the crate: scripts/m11/laptop.sh
set -euo pipefail
BIN=./target/release/zktfm
OUT=results/m11/raw
mkdir -p $OUT
# The key of the hiding commitments, outside the repository.
export ZKTFM_ZK_KEY=${ZKTFM_ZK_KEY:-$(mktemp -d)/zk.key}
cargo build --release -q
modes="whir-zk zk zk-hidden"
flags() {
  case $1 in
    whir-zk) echo "--pcs whir-zk" ;;
    zk) echo "--zk --pcs whir-zk" ;;
    zk-hidden) echo "--zk --pcs whir-zk --hidden" ;;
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
