#!/bin/bash
# The binary of this tree, bin/zktfm-<job>, for the jobs of several nodes, which do
# not build.
#     sbatch scripts/setup/build.sbatch
#SBATCH --job-name=setup-build
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
source ${REPO:-$HOME/zktfm-setup}/scripts/setup/common.sh
build
echo "build done"
