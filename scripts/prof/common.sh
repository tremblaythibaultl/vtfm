# Shared setup of the profiling jobs (scripts/prof): the binary built by build.sbatch
# from this tree (5185cd3, BLAKE2s-256, with the ZKTFM_PROFILE timers), the v2 exports
# staged to node-local disk, every process under GNU time and bound to its cores, its
# memory placed by MEMPOLICY (numactl; --localalloc unless set).
set -euo pipefail
REPO=${REPO:-$HOME/zktfm-prof-b2s}
MEMPOLICY=${MEMPOLICY:---localalloc}
BIN=$REPO/bin/zktfm
EXPORT=${EXPORT:-/lustre09/project/6066561/louistt/exports/v2}
OUT=${OUT:-$REPO/prof/${SLURM_JOB_NAME}-${SLURM_JOB_ID}}
mkdir -p "$OUT"
module load StdEnv/2023 rust
cd "$REPO"
TIME_BIN=$(type -P time)
echo "node $(hostname), job $SLURM_JOB_ID, out $OUT, $(cat PROVENANCE)"
lscpu | grep -E '^Model name' || true
numactl -H | grep -E '^available|size' || true
echo "zone_reclaim_mode $(cat /proc/sys/vm/zone_reclaim_mode), numa_balancing $(cat /proc/sys/kernel/numa_balancing 2>/dev/null), THP $(cat /sys/kernel/mm/transparent_hugepage/enabled), swap $(awk '/SwapTotal/{print $2}' /proc/meminfo) kB"
stage() {
  mkdir -p "$SLURM_TMPDIR/exports"
  cp "$EXPORT/params.safetensors" "$SLURM_TMPDIR/exports/"
  for r in "$@"; do cp "$EXPORT/run_$r.safetensors" "$SLURM_TMPDIR/exports/"; done
  export ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports
}
# first_cpus <n>: the first n CPUs this job may use, comma-separated.
first_cpus() {
  grep Cpus_allowed_list /proc/self/status | awk '{print $2}' | tr ',' '\n' |
    awk -F- '{ if (NF == 1) print $1; else for (i = $1; i <= $2; i++) print i }' |
    head -n "$1" | paste -sd,
}
# run <label> <threads> <arguments>...: one profiled run bound to the job's first
# `threads` cores (0..threads-1 on an exclusive node).
run() {
  local label=$1 threads=$2; shift 2
  local cpus; cpus=$(first_cpus "$threads")
  echo "== $label, $threads threads on cpus $cpus, memory $MEMPOLICY, $(date +%T)"
  cp /proc/vmstat "$OUT/$label.vmstat0"
  local status=0
  ZKTFM_PROFILE=1 RAYON_NUM_THREADS=$threads \
    numactl --physcpubind="$cpus" $MEMPOLICY \
    "$TIME_BIN" -v "$BIN" "$@" > "$OUT/$label.txt" 2> "$OUT/$label.err" || status=$?
  cp /proc/vmstat "$OUT/$label.vmstat1"
  if [ "$status" != 0 ]; then echo "FAILED $label, exit $status"; tail -n 5 "$OUT/$label.err"; fi
  grep -hE '^time:|^total|^setup|Maximum resident|Elapsed' "$OUT/$label.txt" "$OUT/$label.err" | cut -c 1-220 || true
}
