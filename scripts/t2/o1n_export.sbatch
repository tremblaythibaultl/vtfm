#!/bin/bash
# The TabPFN v2 exports of PhishingWebsites at N = 4096 (seed 0) for O1, at the split of
# the TACO run PhishingWebsites_s0_N4096_r1_m4096: `--prep float` as exports/v2 and
# `--prep int` as exports/v2p, with the exporter of ../quantization_experiments as it is.
# Its float baseline is o1n_baseline.py's, from the TACO record. As a control, the same
# exporter remakes the two exports of N = 1024 from the true float baseline, and each
# must equal the export T2 measured, tensor by tensor (o1n_cmp.py). Every traced tensor
# is kept in memory: a whole node. The new files go to $T/exports/{v2,v2p}, beside
# links to the T2 exports, so that o1n.sbatch stages them as o1.sbatch stages T2's.
#
#     sbatch scripts/t2/o1n_export.sbatch
#SBATCH --job-name=t2-o1n-export
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
T=${T:-/lustre09/project/6066561/louistt/t2o1}
T2=/lustre09/project/6066561/louistt/t2/exports
QE=$T/qe
module load StdEnv/2023 python/3.11
virtualenv --no-download $SLURM_TMPDIR/venv
source $SLURM_TMPDIR/venv/bin/activate
pip install --no-index --upgrade pip -q
pip install --no-index torch numpy pandas scikit-learn scipy pyyaml -q
TIME_BIN=$(type -P time)
echo "node $(hostname), job $SLURM_JOB_ID, $(python -c 'import torch, numpy; print("torch", torch.__version__, "numpy", numpy.__version__)')"
export PYTHONPATH=$QE QTAB_RESULTS_DIR=$QE/results QTAB_CHECKPOINT_DIR=/lustre09/project/6066561/louistt/tfm/checkpoints
export OMP_NUM_THREADS=${OMP:-32}
LOG=$T/export-$SLURM_JOB_ID
mkdir -p "$LOG" "$T/exports/v2" "$T/exports/v2p" "$SLURM_TMPDIR/ctl" "$SLURM_TMPDIR/new"
cd "$QE"
x() {  # x <label> <arguments of export_zktfm.py>...
  local label=$1; shift
  echo "== $label, $(date +%T)"
  "$TIME_BIN" -v python scripts/export_zktfm.py --config zktfm-v2 --skip-params "$@" > "$LOG/$label.txt" 2> "$LOG/$label.time"
  cat "$LOG/$label.txt"; grep -E 'Maximum resident|Elapsed' "$LOG/$label.time"
}
# The control: today's exporter on the float baseline of N = 1024 against T2's exports.
x ctl-v2 --out "$SLURM_TMPDIR/ctl/v2" --run PhishingWebsites:0:1024
x ctl-v2p --out "$SLURM_TMPDIR/ctl/v2p" --run PhishingWebsites:0:1024 --prep int
python "$T/o1n_cmp.py" "$SLURM_TMPDIR/ctl/v2/run_PhishingWebsites_s0_N1024.safetensors" "$T2/v2/run_PhishingWebsites_s0_N1024.safetensors" || echo "CONTROL v2 DIFFERS"
python "$T/o1n_cmp.py" "$SLURM_TMPDIR/ctl/v2p/run_PhishingWebsites_s0_N1024.safetensors" "$T2/v2p/run_PhishingWebsites_s0_N1024.safetensors" || echo "CONTROL v2p DIFFERS"
# N = 4096.
x n4096-v2p --out "$SLURM_TMPDIR/new/v2p" --run PhishingWebsites:0:4096 --prep int
cp "$SLURM_TMPDIR/new/v2p/run_PhishingWebsites_s0_N4096.safetensors" "$T/exports/v2p/"
x n4096-v2 --out "$SLURM_TMPDIR/new/v2" --run PhishingWebsites:0:4096
cp "$SLURM_TMPDIR/new/v2/run_PhishingWebsites_s0_N4096.safetensors" "$T/exports/v2/"
sha256sum "$T"/exports/v2*/run_PhishingWebsites_s0_N4096.safetensors | tee "$LOG/sha256.txt"
echo "export done"
