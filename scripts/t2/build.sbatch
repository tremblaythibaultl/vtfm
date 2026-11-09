#!/bin/bash
# Build the binary of t2.md on the CPU node type and run the ignored tests of
# tests/taco.rs against the staged exports: every run bit-exact, the queries of every
# run, the small case's, the mutations and the bindings. Submit from ~/zktfm-t2 after
# `cargo fetch`:
#
#     sbatch scripts/t2/build.sbatch
#
# TESTS, e.g. "mutations_are_rejected target_weights_and_cache_are_bound", runs those
# tests alone.
#SBATCH --job-name=t2-build
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

source scripts/t2/common.sh
echo "rust $(rustc --version)"
lscpu | grep -E '^Model name|^Socket' || true
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR=$SLURM_TMPDIR/target
mkdir -p "$BINS"
cargo build --release --offline --bin zktfm
cp "$CARGO_TARGET_DIR/release/zktfm" "$BINS/zktfm"
stage
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$TIME_BIN" -v cargo test --release --offline --test taco -- --include-ignored --nocapture --test-threads=1 ${TESTS:-} \
  > "$OUT/tests.txt" 2> "$OUT/tests.err" || echo "TESTS FAILED"
grep -E '^test |test result|bit-exact|rows \[|mutations|O2|: witness' "$OUT/tests.txt" "$OUT/tests.err" | cut -c 1-260
grep -E 'Elapsed|Maximum resident' "$OUT/tests.err" || true
echo "build done"
