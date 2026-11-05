#!/bin/bash
# Build the profiling binary on a CPU node, smoke-test it on cmc at N = 128.
#SBATCH --job-name=prof-build
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
source scripts/prof/common.sh
export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$SLURM_TMPDIR/target
cargo build --release --offline --bin zktfm
mkdir -p bin && cp "$CARGO_TARGET_DIR/release/zktfm" bin/zktfm
stage cmc_s0_N128
run smoke 16 prove-online --run cmc_s0_N128
grep -c '^profile' "$OUT/smoke.err"
echo "build done"
