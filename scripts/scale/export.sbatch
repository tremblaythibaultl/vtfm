#!/bin/bash
# The TACO run of PhishingWebsites at N = 8192 and N_max = 8192, i.e. one shard
# (seed 0 of the split of the earlier TACO study, r = 1%), for scripts/scale/phase.sbatch:
# first the record of TACO's own classifier (scripts/taco_reference.py, in the TACO
# environment, as cluster/taco_reference.sbatch), then the export (scripts/export_taco.py,
# in the qtab environment, as cluster/taco_cpu.sbatch), into exports/taco of the tree of
# ../quantization_experiments on Rorqual, beside the parameters it reads.
#     sbatch scripts/scale/export.sbatch
#SBATCH --job-name=scale-export
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=02:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
QE=${QE:-/lustre09/project/6066561/louistt/tfm}
WHEELS=/lustre09/project/6066561/louistt/taco_eval/wheels
DATASET=${DATASET:-PhishingWebsites} SEED=${SEED:-0} N=${N:-8192} NMAX=${NMAX:-8192}
cd "$QE"
TIME_BIN=$(type -P time)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "node $(hostname), job $SLURM_JOB_ID, $DATASET:$SEED:$N, N_max $NMAX"

record=results/taco_reference/${DATASET}_s${SEED}_N${N}_r1_m${NMAX}.npz
if [ ! -f "$record" ]; then
  module load StdEnv/2023 python/3.12
  virtualenv --no-download -q "$SLURM_TMPDIR/taco"
  source "$SLURM_TMPDIR/taco/bin/activate"
  pip install --no-index --upgrade pip -q
  pip install --no-index -q "scikit-learn<1.7" torch numpy scipy pandas einops psutil tqdm joblib huggingface_hub pydantic_settings
  pip install --no-index --no-deps -q "$WHEELS/tabpfn_taco-0.1.1-py3-none-any.whl"
  echo "== the record, $(date +%T)"
  PYTHONPATH=$QE HF_HUB_OFFLINE=1 "$TIME_BIN" -v -o "$SLURM_TMPDIR/record.time" python scripts/taco_reference.py \
    --ckpt "$QE/checkpoints/TabPFN-TACO-classifier.ckpt" --splits "$QE/data/taco_splits" \
    --out "$QE/results/taco_reference" "$DATASET:$SEED:$N:1:$NMAX"
  grep -E 'Maximum resident|Elapsed' "$SLURM_TMPDIR/record.time"
  deactivate
  module purge
fi
ls -la "$record"

module load StdEnv/2023 python/3.11
virtualenv --no-download -q "$SLURM_TMPDIR/qtab"
source "$SLURM_TMPDIR/qtab/bin/activate"
pip install --no-index --upgrade pip -q
pip install --no-index torch numpy pandas scikit-learn scipy pyyaml -q
echo "== the export, $(date +%T)"
PYTHONPATH=$QE QTAB_RESULTS_DIR=$QE/results QTAB_CHECKPOINT_DIR=$QE/checkpoints "$TIME_BIN" -v -o "$SLURM_TMPDIR/export.time" \
  python scripts/export_taco.py --out exports/taco --skip-params --r 1 --n-max "$NMAX" \
  --run "$DATASET:$SEED:$N"
grep -E 'Maximum resident|Elapsed' "$SLURM_TMPDIR/export.time"
sha256sum "exports/taco/run_${DATASET}_s${SEED}_N${N}_r1_m${NMAX}.safetensors"
echo "export done"
