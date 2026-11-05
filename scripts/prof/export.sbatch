#!/bin/bash
# The v2 export of PhishingWebsites at N = 2048 (seed 0) from its float baseline,
# made on the laptop, into the v2 exports. It keeps every traced tensor: a big node.
#SBATCH --job-name=prof-export
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
QE=/scratch/louistt/zktfm-prof/qe
module load StdEnv/2023 python/3.11
virtualenv --no-download $SLURM_TMPDIR/venv
source $SLURM_TMPDIR/venv/bin/activate
pip install --no-index --upgrade pip -q
pip install --no-index torch numpy pandas scikit-learn scipy pyyaml -q
cd $QE
export PYTHONPATH=$QE QTAB_RESULTS_DIR=$QE/results QTAB_CHECKPOINT_DIR=/lustre09/project/6066561/louistt/tfm/checkpoints
export OMP_NUM_THREADS=32
mkdir -p $SLURM_TMPDIR/out
$(type -P time) -v python scripts/export_zktfm.py --config zktfm-v2 --skip-params --out $SLURM_TMPDIR/out --run PhishingWebsites:0:2048 2> $QE/export.time
grep -E 'Maximum resident|Elapsed' $QE/export.time
cp $SLURM_TMPDIR/out/run_PhishingWebsites_s0_N2048.safetensors /lustre09/project/6066561/louistt/exports/v2/
ls -la /lustre09/project/6066561/louistt/exports/v2/run_PhishingWebsites_s0_N2048.safetensors
