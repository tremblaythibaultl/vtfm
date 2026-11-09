#!/bin/bash
# The binary of the follow-up of t2.md, built on the CPU node type from a snapshot of
# the worktree (its PROVENANCE: HEAD, the sha256 of `git diff` and of every modified and
# untracked file), as build.sbatch builds T2's, into $T/bin-new. Submit from the
# snapshot's directory after `cargo fetch`:
#
#     sbatch scripts/t2/o1n_build.sbatch
#SBATCH --job-name=t2-o1n-build
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
T=${T:-/lustre09/project/6066561/louistt/t2o1}
module load StdEnv/2023 rust
echo "node $(hostname), job $SLURM_JOB_ID, $(rustc --version)"
cat PROVENANCE
export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$SLURM_TMPDIR/target
cargo build --release --offline --bin zktfm
mkdir -p "$T/bin-new"
cp "$CARGO_TARGET_DIR/release/zktfm" "$T/bin-new/zktfm"
cp PROVENANCE "$T/bin-new/PROVENANCE"
sha256sum "$T/bin-new/zktfm" | tee -a "$T/bin-new/PROVENANCE"
echo "build done"
