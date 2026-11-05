#!/bin/bash
# The hash benchmark of examples/hashes.rs on a whole idle node: every candidate in the
# same job, at 1, 16 and 32 threads, each run bound to its first cores with their
# memory, three runs of each thread count, interleaved. After `cargo fetch` on the
# login node:
#
#     sbatch scripts/speed/hashes.sbatch
#SBATCH --job-name=speed-hashes
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

OUT=${OUT:-${SLURM_SUBMIT_DIR}/speed/hashes-$SLURM_JOB_ID}
source scripts/speed/common.sh
lscpu | grep -E '^Model name|^NUMA node\(s\)' || true
export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$SLURM_TMPDIR/target
cargo build --release --offline --example hashes
for rep in 1 2 3; do
  for t in 1 16 32; do
    echo "== rep $rep, $t threads, $(date +%T)"
    RAYON_NUM_THREADS=$t numactl --physcpubind=0-$((t - 1)) --localalloc \
      "$CARGO_TARGET_DIR/release/examples/hashes" | tee "$OUT/hashes-t$t-$rep.txt"
  done
done
echo "hashes done"
