#!/bin/bash
# M9 on the laptop: a query from its model inputs and from its raw row, and the
# preprocessing proof, on the v2p exports, under WHIR (and the trivial commitment for
# the preprocessing), one run each; the printouts and GNU time's reports go to
# results/m9/raw/. Usage, from the root of the crate: scripts/m9/laptop.sh
set -euo pipefail
BIN=./target/release/zktfm
OUT=results/m9/raw
DIR=${ZKTFM_EXPORT_DIR_V2P:-../quantization_experiments/exports/v2p}
mkdir -p $OUT
cargo build --release -q
for run in cmc_s0_N128 adult_s0_N128 PhishingWebsites_s0_N128 PhishingWebsites_s0_N1024; do
  for mode in model raw; do
    flag=""; [ $mode = raw ] && flag="--raw"
    /usr/bin/time -l $BIN prove-online --dir $DIR --run $run $flag > $OUT/query_${run}_${mode}.txt 2>&1
  done
  for pcs in whir trivial; do
    /usr/bin/time -l $BIN prove-prep --dir $DIR --run $run --pcs $pcs > $OUT/prep_${run}_${pcs}.txt 2>&1
  done
done
