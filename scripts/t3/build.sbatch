#!/bin/bash
# The binary of T3 (docs/t3.md), built on the CPU node type from a snapshot of the
# worktree (its PROVENANCE: HEAD, the sha256 of `git diff` and of every modified and
# untracked file), into $T/bin; then the ignored tests of tests/taco_offline.rs in
# release. Submit from the snapshot's directory after `cargo fetch`:
#
#     sbatch scripts/t3/build.sbatch
#SBATCH --job-name=t3-build
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
T=${T:-/lustre09/project/6066561/louistt/t3}
module load StdEnv/2023 rust
echo "node $(hostname), job $SLURM_JOB_ID, $(rustc --version)"
cat PROVENANCE
export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$SLURM_TMPDIR/target
cargo build --release --offline --bin zktfm
mkdir -p "$T/bin"
cp "$CARGO_TARGET_DIR/release/zktfm" "$T/bin/zktfm"
cp PROVENANCE "$T/bin/PROVENANCE"
sha256sum "$T/bin/zktfm" | tee -a "$T/bin/PROVENANCE"
echo "build done"
# The exports of the model with the column embeddings drawn on CUDA. t3.md measured
# those of /lustre09/project/6066561/louistt/t2o1/exports/taco, made with the draws of
# the CPU generator, i.e. another model (docs/bench.md).
export ZKTFM_EXPORT_DIR_TACO=${TACO:-/lustre09/project/6066561/louistt/tfm/exports/taco_cuda}
RAYON_NUM_THREADS=64 cargo test --release --offline --test taco_offline -- --include-ignored
echo "tests done"
