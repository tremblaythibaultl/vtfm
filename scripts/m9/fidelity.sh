#!/bin/bash
# The fidelity run of M9 on Rorqual: the zktfm-v2 configuration on the 216 runs of the
# evaluation datasets with the model inputs of the fixed-point preprocessing
# (configs/zktfm_v2_intprep.yaml of ../quantization_experiments), 36 CPU shards of
# 4 threads. Copies the simulation package and the files which M9 adds or changes
# to the staged repository first. Run from the root of the crate on the laptop, with an SSH
# master to rorqual open; then, once the array is done,
#
#     cd ../quantization_experiments && cluster/fetch_results.sh zktfm_v2_intprep
#     PYTHONPATH=. .venv/bin/python ../zktfm/scripts/m9/fidelity.py zktfm_v2_intprep
#
# The 216 runs take about 55 minutes of one process of 2 threads in all (the M5 run of
# zktfm-v2), so about 20 minutes in 4 local shards; on 36 shards a few minutes.
set -euo pipefail
SIM=../quantization_experiments
REMOTE=/lustre09/project/6066561/louistt/tfm
ssh -O check rorqual
# macOS rsync rejects -R with ./ anchors, so the files go over as a tar stream. The
# whole package goes, since the staged copy predated the qconfig fields of M5.
(cd "$SIM" && COPYFILE_DISABLE=1 tar cf - qtab/*.py \
  scripts/run_experiment.py configs/zktfm_v2_intprep.yaml) | ssh rorqual "cd $REMOTE && tar xf -"
ssh rorqual "cd $REMOTE && mkdir -p logs && sbatch --account=rrg-ebrahimi_cpu --array=0-35 \
  --export=ALL,CONFIG=zktfm_v2_intprep,SHARDS=36,EXTRA_ARGS=--save-rows \
  cluster/run_experiment_cpu.sbatch"
