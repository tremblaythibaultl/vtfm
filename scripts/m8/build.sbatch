#!/bin/bash
# Build the binary once for the CPU nodes, then prove and verify one small case of each
# kind; every other job of M8 depends on this one (submit.sh).
#SBATCH --job-name=m8-build
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out

source scripts/m8/common.sh
echo "rust $(rustc --version)"
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR=$SLURM_TMPDIR/target
cargo build --release --offline --bin zktfm
mkdir -p "$REPO/bin"
cp "$CARGO_TARGET_DIR/release/zktfm" "$REPO/bin/zktfm"

stage small_segment_N40 cmc_s0_N128
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Smoke tests, which must pass: a failure fails the job and cancels its dependents.
"$BIN" prove-toy | tee "$OUT/smoke-toy.txt"
"$BIN" prove-online --run cmc_s0_N128 | tee "$OUT/smoke-online.txt"
"$BIN" prove-offline --run cmc_s0_N128 --chunk 3 | tee "$OUT/smoke-offline.txt"
echo "build and smoke tests done"
