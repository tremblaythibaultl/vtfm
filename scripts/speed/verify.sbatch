#!/bin/bash
# The heavy suites of the crate (`#[ignore]`) on a whole node, with the exports staged
# to node-local disk; then a masked query and a masked chunk (`--zk`) of
# PhishingWebsites at N = 1024, and the first 10 lines of the fingerprint. After
# `cargo fetch` on the login node:
#
#     sbatch scripts/speed/verify.sbatch
#SBATCH --job-name=verify
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out

OUT=${OUT:-${SLURM_SUBMIT_DIR}/speed/verify-$SLURM_JOB_ID}
source scripts/speed/common.sh
set +e
mkdir -p "$SLURM_TMPDIR/exports/v2" "$SLURM_TMPDIR/exports/v2p"
cp "$EXPORT"/* "$SLURM_TMPDIR/exports/v2/"
cp "${EXPORT}p"/* "$SLURM_TMPDIR/exports/v2p/"
export ZKTFM_EXPORT_DIR=$SLURM_TMPDIR/exports ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports/v2 \
  ZKTFM_EXPORT_DIR_V2P=$SLURM_TMPDIR/exports/v2p
export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$SLURM_TMPDIR/target
export RAYON_NUM_THREADS=32
cargo build --release --offline --all-targets || exit 1

suite() {
  local label=$1
  shift
  echo "== $label, $(date +%T)"
  cargo test --release --offline "$@" -- --ignored > "$OUT/$label.txt" 2>&1
  echo "exit $? for $label"
  grep -E '^test result|FAILED|panicked' "$OUT/$label.txt"
}
suite tabpfn --test tabpfn
suite offline --test offline
suite gkr --test gkr
suite logup --test logup
suite whir --lib pcs::whir
suite hidden --test hidden
suite ensemble --test ensemble

BIN=$CARGO_TARGET_DIR/release/zktfm
R=PhishingWebsites_s0_N1024
echo "== zk query, $(date +%T)"
RAYON_NUM_THREADS=16 numactl --physcpubind=0-15 --localalloc "$BIN" --zk prove-online --run "$R" \
  > "$OUT/zk-query.txt" 2>&1
echo "exit $? for zk query"; grep -E 'prover|verif|error' "$OUT/zk-query.txt" | tail -n 5
echo "== zk chunk, $(date +%T)"
RAYON_NUM_THREADS=32 numactl --physcpubind=0-31 --localalloc "$BIN" --zk prove-offline --run "$R" \
  --cut block --chunk 3 > "$OUT/zk-chunk.txt" 2>&1
echo "exit $? for zk chunk"; grep -E 'prover|verif|^total|error' "$OUT/zk-chunk.txt" | tail -n 5
echo "== fingerprint, $(date +%T)"
"$CARGO_TARGET_DIR/release/examples/fingerprint" > "$OUT/fingerprint.txt" 2>&1
echo "exit $? for fingerprint"; cat "$OUT/fingerprint.txt" | tail -n 12
echo "verify done"
