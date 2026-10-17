#!/bin/bash
# The M2 sumcheck benchmarks on one CPU node of Rorqual (docs/sumcheck.md).
#
# Compute nodes have no network: fetch the dependencies on the login node first,
# from the repository checked out under $REPO, then submit from the same directory:
#
#     cd ~/zktfm && module load StdEnv/2023 rust && cargo fetch
#     sbatch scripts/bench_rorqual.sbatch
#
# The job builds the crate for the node it runs on (-C target-cpu=native gives the
# AVX-512 Goldilocks backend) and runs `zktfm bench` on the three sizes with one
# rayon thread per allocated core. Each size and driver runs under GNU time when the
# node has one, else under bash's `time`; the peak memory comes from the bench itself,
# which reads it from /proc on Linux. The outputs land in $REPO/bench/<job id>/: the
# table of each run, the CSV rows and the time reports.
#
# A CPU node of Rorqual has 192 cores and 768 GB; one hour is ample for the
# default sizes (the M3 runs them in under a minute). SIZES and ONLY override the
# sizes and the drivers, e.g. SIZES=20,23,26,29 sbatch scripts/bench_rorqual.sbatch.

#SBATCH --job-name=zktfm-bench
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
SIZES=${SIZES:-20,23,26}
ONLY=${ONLY:-zerocheck,matmul,matmul-sumcheck}
OUT=$REPO/bench/$SLURM_JOB_ID
mkdir -p "$OUT"

module load StdEnv/2023 rust
cd "$REPO"
echo "node $(hostname), $SLURM_CPUS_PER_TASK cores, rust $(rustc --version)"
lscpu | grep -E '^Model name' || true
if lscpu | grep -q avx512f; then echo "avx512f: yes"; else echo "avx512f: no"; fi
TIME_BIN=$(type -P time || true)
echo "time: ${TIME_BIN:-bash builtin}"

export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR=$SLURM_TMPDIR/target
export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
cargo build --release --offline --bin zktfm
BIN=$CARGO_TARGET_DIR/release/zktfm

IFS=',' read -ra sizes <<< "$SIZES"
IFS=',' read -ra drivers <<< "$ONLY"
for n in "${sizes[@]}"; do
  for d in "${drivers[@]}"; do
    if [ -n "$TIME_BIN" ]; then
      "$TIME_BIN" -v "$BIN" bench --sizes "$n" --only "$d" --csv "$OUT/$d-$n.csv" \
        > "$OUT/$d-$n.txt" 2> "$OUT/$d-$n.time"
    else
      { time "$BIN" bench --sizes "$n" --only "$d" --csv "$OUT/$d-$n.csv" \
        > "$OUT/$d-$n.txt"; } 2> "$OUT/$d-$n.time"
    fi
    cat "$OUT/$d-$n.txt"
    grep -E 'Maximum resident|Elapsed|^real' "$OUT/$d-$n.time" || true
  done
done

# One CSV of every row, the peak memory from /proc as the bench reports it.
head -n 1 "$OUT/${drivers[0]}-${sizes[0]}.csv" > "$OUT/all.csv"
for f in "$OUT"/*-*.csv; do tail -n +2 "$f" >> "$OUT/all.csv"; done
echo "rows in $OUT/all.csv"
