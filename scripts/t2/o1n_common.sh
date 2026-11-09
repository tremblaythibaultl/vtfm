# Shared setup of the follow-up jobs of t2.md (o1n.sbatch, o1n_gap.sbatch), sourced
# after common.sh's variables are set. It stages the exports of $T/exports, i.e. T2's
# and the v2 and v2p exports of PhishingWebsites at N = 4096 of o1n_export.sbatch, and
# runs the binary of T2's O1 (job 26196714, copied to $T/bin) as common.sh does, with
# a binding of its threads:
#
# - none: no binding, as o1.sbatch;
# - cores: `numactl --physcpubind=<the job's first t CPUs> --localalloc`, the setting
#   of speed.md, Section 2 (Table 6) and of scripts/prof;
# - socket: the same cores, the memory interleaved over the NUMA nodes of their socket,
#   as scripts/prof/chunk_socket.sh;
# - node0: `numactl --cpunodebind=0 --membind=0`, the 24 cores of NUMA node 0 and its
#   memory, the threads free to move among them (speed.md, Table 6);
# - spread: t cores spread evenly over the 8 NUMA nodes, each thread on its own core,
#   --localalloc: the threads cross the NUMA nodes and the sockets but never migrate.
#
# PROF=1 sets ZKTFM_PROFILE, whose lines go to standard error, i.e. to <label>.time.
# Each run also keeps the deltas of the NUMA counters of /proc/vmstat (an exclusive
# node: nothing else runs).

# Neither zero knowledge nor hidden weights: no --zk, no --hidden, and the variables
# of the masked commitments unset.
unset ZKTFM_ZK ZKTFM_ZK_KEY ZKTFM_HIDDEN

T=${T:-/lustre09/project/6066561/louistt/t2o1}
EXPORTS=$T/exports
BINS=${BINS:-$T/bin}
source scripts/t2/common.sh
echo "binary $BINS/zktfm sha256 $(sha256sum "$BINS/zktfm" | cut -c 1-16)"
lscpu | grep -E '^Model name|^NUMA node[0-9]' || true
echo "numa_balancing $(cat /proc/sys/kernel/numa_balancing 2>/dev/null), THP $(cat /sys/kernel/mm/transparent_hugepage/enabled), allowed CPUs $(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"

# first_cpus <n>: the first n CPUs this job may use, comma-separated.
first_cpus() {
  grep Cpus_allowed_list /proc/self/status | awk '{print $2}' | tr ',' '\n' |
    awk -F- '{ if (NF == 1) print $1; else for (i = $1; i <= $2; i++) print i }' |
    head -n "$1" | paste -sd,
}

# socket_nodes <cpu>: the NUMA nodes of the socket of a CPU.
socket_nodes() {
  local pkg; pkg=$(cat /sys/devices/system/cpu/cpu$1/topology/physical_package_id)
  for n in /sys/devices/system/node/node[0-9]*; do
    local c; c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
    if [ "$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)" = "$pkg" ]; then echo "${n##*node}"; fi
  done | sort -n | paste -sd,
}

# spread_cpus <n>: n CPUs, n/8 from the start of each of the 8 NUMA nodes.
spread_cpus() {
  local per=$(( $1 / 8 ))
  for n in $(seq 0 7); do
    local c; c=$(cut -d, -f1 /sys/devices/system/node/node$n/cpulist | cut -d- -f1)
    seq "$c" $(( c + per - 1 ))
  done | paste -sd,
}

numa_counters() { grep -E '^numa_(hit|miss|foreign|local|other)' /proc/vmstat | awk '{printf "%s=%s ", $1, $2}'; }

# brun <label> <threads> <binding> [binary] -- <arguments>...: one timed run.
brun() {
  local label=$1 threads=$2 bind=$3 bin=$BINS/zktfm
  shift 3
  if [ "$1" != "--" ]; then bin=$1; shift; fi
  shift
  local pre=() cpus
  cpus=$(first_cpus "$threads")
  case $bind in
    none) ;;
    cores) pre=(numactl --physcpubind="$cpus" --localalloc) ;;
    socket) pre=(numactl --physcpubind="$cpus" --interleave="$(socket_nodes "${cpus%%,*}")") ;;
    node0) pre=(numactl --cpunodebind=0 --membind=0) ;;
    spread) pre=(numactl --physcpubind="$(spread_cpus "$threads")" --localalloc) ;;
    *) echo "unknown binding $bind"; return 1 ;;
  esac
  echo "== $label, $threads threads, $bind ${pre[*]:-}, $(date +%T)"
  local before; before=$(numa_counters)
  local status=0
  if [ "${PROF:-0}" = 1 ]; then export ZKTFM_PROFILE=1; else unset ZKTFM_PROFILE; fi
  RAYON_NUM_THREADS=$threads ${pre[@]+"${pre[@]}"} "$TIME_BIN" -v "$bin" "$@" \
    > "$OUT/$label.txt" 2> "$OUT/$label.time" || status=$?
  echo "numa before $before" >> "$OUT/$label.time"
  echo "numa after $(numa_counters)" >> "$OUT/$label.time"
  if [ "$status" != 0 ]; then echo "FAILED $label, exit $status"; tail -n 5 "$OUT/$label.time"; fi
  grep -hE '^query under|^time:|Maximum resident|Elapsed|System time' "$OUT/$label.txt" "$OUT/$label.time" | cut -c 1-220 || true
}
