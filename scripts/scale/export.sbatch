#!/bin/bash
# The TACO run of PhishingWebsites at N = 8192 and N_max = 8192, i.e. one shard
# (seed 0 of the split of the earlier TACO study, r = 1%), for scripts/scale/phase.sbatch,
# of the model with the column embeddings TACO draws on CUDA, which are those of its
# checkpoint: the export (scripts/export_taco.py, in the qtab environment, as
# cluster/taco_scale_export_cuda.sbatch) into exports/taco_cuda of the tree of
# ../quantization_experiments on Rorqual, beside the parameters it reads, against the
# calibration of that model (results/taco_calibration_cuda), taken as it is at every N.
# The record of TACO's own classifier must exist and be made on a GPU: on a CPU the
# classifier draws other embeddings, i.e. another model, so that this job makes no
# record. In the tree of ../quantization_experiments, first:
#     sbatch --time=00:08:00 --export=ALL,OUT=results/taco_reference_cuda_scale,LIST=<a file of dataset:seed:N:1:N_max> \
#       cluster/taco_reference_gpu.sbatch
# The job never overwrites a run, and never writes to exports/taco, which holds the
# exports of the CPU draws.
#     sbatch [--export=ALL,N=2048,NMAX=4096] scripts/scale/export.sbatch
#SBATCH --job-name=scale-export
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
QE=${QE:-/lustre09/project/6066561/louistt/tfm}
DATASET=${DATASET:-PhishingWebsites} SEED=${SEED:-0} N=${N:-8192} NMAX=${NMAX:-8192}
RECORDS=${RECORDS:-results/taco_reference_cuda_scale}
OUT=exports/taco_cuda
cd "$QE"
TIME_BIN=$(type -P time)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
name=${DATASET}_s${SEED}_N${N}_r1_m${NMAX}
echo "node $(hostname), job $SLURM_JOB_ID, $DATASET:$SEED:$N, N_max $NMAX, records $RECORDS"
[ -f "$RECORDS/$name.npz" ] || { echo "no record $RECORDS/$name.npz: make it on a GPU (cluster/taco_reference_gpu.sbatch)"; exit 1; }
[ ! -e "$OUT/run_$name.safetensors" ] || { echo "$OUT/run_$name.safetensors exists, not overwritten"; exit 1; }

module load StdEnv/2023 python/3.11
virtualenv --no-download -q "$SLURM_TMPDIR/qtab"
source "$SLURM_TMPDIR/qtab/bin/activate"
pip install --no-index --upgrade pip -q
pip install --no-index torch numpy pandas scikit-learn scipy pyyaml -q
# The record is of the GPU, or the job stops.
python -c "import numpy, sys; d = str(numpy.load(sys.argv[1])['device']); print('record device', d); sys.exit(d != 'cuda')" "$RECORDS/$name.npz" \
  || { echo "$RECORDS/$name.npz is not a record made on a GPU"; exit 1; }
echo "== the export, $(date +%T)"
# The export asserts that its logits are those of the integer pipeline; python runs
# without -O, so that the assertion is checked.
PYTHONPATH=$QE QTAB_RESULTS_DIR=$QE/results QTAB_CHECKPOINT_DIR=$QE/checkpoints "$TIME_BIN" -v -o "$SLURM_TMPDIR/export.time" \
  python scripts/export_taco.py --out "$OUT" --skip-params --records "$RECORDS" \
  --calibration results/taco_calibration_cuda/taco_calibration.json \
  --variant configs/taco_qk10_v2w_cuda.yaml:taco-qk10-v2w --r 1 --n-max "$NMAX" \
  --run "$DATASET:$SEED:$N"
grep -E 'Maximum resident|Elapsed' "$SLURM_TMPDIR/export.time"
sha256sum "$OUT/run_$name.safetensors"
echo "export done"
