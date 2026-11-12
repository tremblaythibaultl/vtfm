#!/bin/bash
# The whole one-time phase of PhishingWebsites at N on several nodes, once per mode of
# MODES, then verify-offline on its proofs. The wall-clock time of a mode is from its
# first process to its last, the proofs then on the local disks of the nodes; a second
# time adds their copy to the shared file system, where a write of a proof by its
# prover may stall for seconds (3 to 13 s seen on /scratch, against 0.2 s).
#   direct    12 processes of 32 threads, one block chunk each after its own pass of
#             phase A, as scripts/prof/par.sbatch;
#   prepared  the statement prepared once per node, on its local disk
#             (prepare_task.sh), then the 12 processes against it, unverified in the
#             process;
#   shared    the same with one statement for all the nodes, prepared on the first
#             and written to the shared file system;
#   column    under the cut by columns, per node: the statement prepared on its local
#             disk, then the chunks of its blocks, two of the 12 on each of 6 nodes, as
#             19 processes at once (column_node.sh).
# The binary is BIN, built by build.sbatch or single.sbatch. The cut by blocks takes the layout of the
# 12 tasks from the command line, the cut by columns one task per node:
#     sbatch --nodes=2 --ntasks-per-node=6 --cpus-per-task=32 \
#       --export=ALL,N=1024,MODES="prepared shared direct",BIN=... scripts/setup/phase.sbatch
#     sbatch --nodes=6 --ntasks-per-node=2 --ntasks-per-socket=1 --cpus-per-task=32 \
#       --export=ALL,N=2048,MODES="prepared",BIN=... scripts/setup/phase.sbatch
#     sbatch --nodes=6 --ntasks-per-node=1 --cpus-per-task=192 \
#       --export=ALL,N=2048,MODES="column",BIN=... scripts/setup/phase.sbatch
#SBATCH --job-name=setup-phase
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=00:12:00
#SBATCH --output=%x-%j.out
source ${REPO:-$HOME/zktfm-setup}/scripts/setup/common.sh
build
R=$P$N
export EXPORT ZKTFM_EXPORT_DIR_V2=$EXPORT
echo "N = $N, modes $MODES, $SLURM_NNODES nodes, $SLURM_NTASKS tasks of $SLURM_CPUS_PER_TASK cores, batch shell on $(nproc) cores, options $OPTS"
now() { date +%s.%N; }
since() { awk "BEGIN { printf \"%.1f\", $(now) - $1 }"; }
rep=0
RUNOUT=$OUT
for mode in $MODES; do
  rep=$((rep + 1))
  tag=$mode$rep
  # On the local disk of each node, under the same path: the outputs of the processes,
  # the prepared statement and the proofs.
  LOCAL=$SLURM_TMPDIR/$tag
  export OUT=$LOCAL/out LABEL="$tag-"
  PREP=$LOCAL/prepared PRO=$PROOFS/$tag-proofs
  mkdir -p "$PRO"
  t0=$(now)
  case $mode in
    prepared)
      srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=32 --cpu-bind=none --kill-on-bad-exit=1 \
        bash scripts/setup/prepare_task.sh "$R" block "$PREP" $OPTS ;;
    shared)
      PREP=$PROOFS/$tag-prepared
      bash scripts/setup/prepare_task.sh "$R" block "$PREP" $OPTS ;;
  esac
  t1=$(now)
  case $mode in prepared | shared) echo "$tag: prepared in $(since $t0) s" ;; esac
  case $mode in
    column) srun --cpu-bind=none --kill-on-bad-exit=0 bash scripts/setup/column_node.sh "$R" "$PREP" "$LOCAL/proofs" task $OPTS ;;
    *) srun --ntasks=12 --cpu-bind=cores --kill-on-bad-exit=0 bash scripts/setup/chunk_task.sh "$R" "$PREP" "$LOCAL/proofs" $OPTS ;;
  esac
  echo "$tag: chunks in $(since $t1) s; proving: wall $(since $t0) s" | tee -a "$RUNOUT/wall.txt"
  t2=$(now)
  srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --cpus-per-task=1 --kill-on-bad-exit=1 \
    bash -c 'cp "$1"/proofs/chunk-*.json "$2"/ 2> /dev/null; cp "$1"/out/* "$3"/' _ "$LOCAL" "$PRO" "$RUNOUT"
  echo "$tag: proofs copied to the shared file system in $(since $t2) s; with them: wall $(since $t0) s" | tee -a "$RUNOUT/wall.txt"
  RAYON_NUM_THREADS=32 numactl --physcpubind=0-31 --interleave=0-3 "$TIME_BIN" -v "$BIN" verify-offline --run "$R" --proofs "$PRO" $OPTS \
    > "$RUNOUT/$tag-verify.txt" 2> "$RUNOUT/$tag-verify.err"
  cat "$RUNOUT/$tag-verify.txt"
  (cd "$PRO" && sha256sum chunk-*.json) > "$RUNOUT/$tag-sha256.txt"
  rm -rf "$PROOFS/$tag-prepared" "$PRO"
done
echo "phase done"
