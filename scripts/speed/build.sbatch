#!/bin/bash
# Build the binaries of speed.md for the CPU nodes, print what the node offers to the
# profilers (perf, NUMA, transparent huge pages, glibc), run the hash benchmark of
# examples/hashes.rs and the fingerprint, and smoke-test the new options. Submit from
# ~/zktfm-speed, with the crate at 4e48868 in ~/zktfm-speed-base, after `cargo fetch`
# in both:
#
#     sbatch scripts/speed/build.sbatch
#SBATCH --job-name=speed-build
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

source scripts/speed/common.sh
BASE=${BASE:-$HOME/zktfm-speed-base}
echo "rust $(rustc --version)"
lscpu | grep -E '^Model name|^NUMA|^Socket|^Thread' || true
numactl -H | head -n 4 || true
cat /proc/sys/kernel/perf_event_paranoid /proc/sys/kernel/kptr_restrict || true
cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/defrag || true
ldd --version | head -n 1 || true

export RUSTFLAGS="-C target-cpu=native"
mkdir -p "$BINS"
(cd "$BASE" && CARGO_TARGET_DIR=$SLURM_TMPDIR/base cargo build --release --offline --bin zktfm)
cp "$SLURM_TMPDIR/base/release/zktfm" "$BINS/base"
export CARGO_TARGET_DIR=$SLURM_TMPDIR/target
cargo build --release --offline --bin zktfm --example hashes --example fingerprint
cp "$CARGO_TARGET_DIR/release/zktfm" "$BINS/new-mimalloc"
cp "$CARGO_TARGET_DIR/release/examples/hashes" "$BINS/hashes"
cp "$CARGO_TARGET_DIR/release/examples/fingerprint" "$BINS/fingerprint"
cargo build --release --offline --bin zktfm --no-default-features
cp "$CARGO_TARGET_DIR/release/zktfm" "$BINS/new"
ldd "$BINS/new" | head -n 5 || true

stage cmc_s0_N128 small_segment_N40
for t in 1 16 32; do
  RAYON_NUM_THREADS=$t "$BINS/hashes" | tee "$OUT/hashes-t$t.txt"
done
# The fingerprint, which must be the baseline's (examples/fingerprint.txt).
mkdir -p "$SLURM_TMPDIR/fp/v2p"
ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports ZKTFM_EXPORT_DIR_V2P=${EXPORT}p \
  "$BINS/fingerprint" | tee "$OUT/fingerprint.txt" || echo "fingerprint FAILED"
# Smoke tests: both hashes, a chunk written and verified apart.
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
for h in poseidon2 keccak; do
  "$BINS/new" --hash "$h" prove-online --run cmc_s0_N128 | tail -n 30 > "$OUT/smoke-online-$h.txt"
  grep -E 'prover|verifier' "$OUT/smoke-online-$h.txt" | head -n 3
  "$BINS/new" --hash "$h" prove-offline --run cmc_s0_N128 --chunk 3 --out "$OUT/proofs-$h" \
    > "$OUT/smoke-offline-$h.txt"
  grep -E '^block|^total' "$OUT/smoke-offline-$h.txt"
done
echo "build done"
