#!/bin/bash
# Phase A of one run proven on Rorqual, chunk by chunk, as a job array (docs/offline.md).
#
# Each task of the array proves its share of the chunks of the cut, i.e. the chunks
# whose index in the cut's order is the task's index modulo TASKS, by default the
# array's size, and verifies each against the statement. Every task runs the model's
# pass of phase A and commits the cache and every boundary itself, which is
# deterministic, so that the tasks need no communication; each prints the digest of
# the statement and of com_KV, which must then be the same in every task. The outputs
# land in $REPO/offline/<array job id>/: the table of each task, its CSV rows (one per
# chunk), its cost sheet and its time report.
#
# ~/zktfm on Rorqual is an extracted `git archive` of an earlier commit: stage it again
# from the commit to be run, and fetch the dependencies again on the login node, since
# compute nodes have no network:
#
#     git archive HEAD | ssh rorqual 'rm -rf ~/zktfm && mkdir ~/zktfm && tar -x -C ~/zktfm'
#     ssh rorqual 'cd ~/zktfm && module load StdEnv/2023 rust && cargo fetch'
#     # then, on Rorqual, from ~/zktfm:
#     sbatch --array=0-24 scripts/prove_offline_rorqual.sbatch
#
# Once every task is done, check that the tasks agree and merge their rows:
#
#     cd offline/<job id>
#     test "$(grep -ho '^statement digest [0-9a-f]*' task-*.txt | sort -u | wc -l)" = 1
#     test "$(grep -ho '^com_KV digest [0-9a-f]*' task-*.txt | sort -u | wc -l)" = 1
#     head -n 1 task-0.csv > all.csv && tail -qn +2 task-*.csv >> all.csv
#
# The run is complete when every task exited 0, both tests pass and all.csv has one
# row per chunk of the cut (`zktfm prove-offline --list` prints them). A task which
# failed is run again alone with the share it had, i.e. with the original number of
# tasks: TASKS=25 sbatch --array=3 scripts/prove_offline_rorqual.sbatch. Without TASKS
# the array of one task would take every chunk from 3 on. Its outputs land in the
# directory of the new job, from which they are copied into the first one.
#
# Every task builds the crate itself in $SLURM_TMPDIR, about 2 minutes on 16 cores,
# which is simpler than sharing a build directory between nodes; building once would
# save that per task.
#
# The export must be on the cluster: params.safetensors and the run file of RUN (by
# default run_PhishingWebsites_s0_N1024.safetensors) of the v2 exports, copied from
# ../quantization_experiments/exports/v2 of the development machine to EXPORT (by
# default /lustre09/project/6066561/louistt/exports/v2, the project space with room);
# each task stages them to node-local disk. They are of 67 MB and 94 MB.
#
# Sizes, from the M3 with 8 threads (docs/offline.md, Tables 2 and 3). At N = 1024 and
# F = 30 the cut by columns (the default, CUT=column) has 199 chunks: 11 of the first
# part of a block (15 s and a footprint of 8 GB each), 176 of the attention of one
# column (4 s and 6 GB), 11 of the rest of a block (12 s and 8 GB) and the last block
# (4 s); each task first runs the pass of phase A and commits the boundaries, about
# 20 s. The default of 25 tasks of 16 cores and 32 GB gives 24 tasks 8 chunks and one
# 7, i.e. a few minutes each (estimate); the walltime of one hour leaves a wide margin.
# The cut by blocks (CUT=block, 12 chunks, --array=0-11) has a footprint of 28 GB per
# block chunk and about 90 s per chunk on the M3; give it --mem=64G and
# --cpus-per-task=32. This run is deferred to M8, on the final commitment.
#
#SBATCH --job-name=zktfm-offline
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail

REPO=${REPO:-$SLURM_SUBMIT_DIR}
RUN=${RUN:-PhishingWebsites_s0_N1024}
CUT=${CUT:-column}
EXPORT=${EXPORT:-/lustre09/project/6066561/louistt/exports/v2}
TASKS=${TASKS:-${SLURM_ARRAY_TASK_COUNT:-1}}
TASK=${SLURM_ARRAY_TASK_ID:-0}
OUT=$REPO/offline/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
mkdir -p "$OUT"

module load StdEnv/2023 rust
cd "$REPO"
echo "node $(hostname), $SLURM_CPUS_PER_TASK cores, task $TASK of $TASKS, rust $(rustc --version)"
TIME_BIN=$(type -P time || true)

mkdir -p "$SLURM_TMPDIR/exports"
cp "$EXPORT/params.safetensors" "$EXPORT/run_$RUN.safetensors" "$SLURM_TMPDIR/exports/"
export ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports

export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
# A binary built once (BIN, e.g. by scripts/m8/build.sbatch) is used as is; without
# one the task builds its own.
if [ -z "${BIN:-}" ]; then
  export RUSTFLAGS="-C target-cpu=native"
  export CARGO_TARGET_DIR=$SLURM_TMPDIR/target
  cargo build --release --offline --bin zktfm
  BIN=$CARGO_TARGET_DIR/release/zktfm
fi

# The chunks of this task: every index congruent to the task's modulo the tasks.
COUNT=$("$BIN" prove-offline --run "$RUN" --cut "$CUT" --list | wc -l)
CHUNKS=$(seq "$TASK" "$TASKS" $((COUNT - 1)) | paste -sd, -)
if [ -z "$CHUNKS" ]; then
  echo "no chunk for task $TASK of $TASKS ($COUNT chunks)"
  exit 0
fi
echo "chunks $CHUNKS of $COUNT"

ARGS=(prove-offline --run "$RUN" --cut "$CUT" --chunk "$CHUNKS" --csv "$OUT/task-$TASK.csv"
      --cost-csv "$OUT/task-$TASK-cost.csv")
if [ -n "$TIME_BIN" ]; then
  "$TIME_BIN" -v "$BIN" "${ARGS[@]}" > "$OUT/task-$TASK.txt" 2> "$OUT/task-$TASK.time"
else
  { time "$BIN" "${ARGS[@]}" > "$OUT/task-$TASK.txt"; } 2> "$OUT/task-$TASK.time"
fi
cat "$OUT/task-$TASK.txt"
grep -E 'Maximum resident|Elapsed|^real' "$OUT/task-$TASK.time" || true
