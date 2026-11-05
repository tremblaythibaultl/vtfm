#!/bin/bash
# One task of par.sbatch: scripts/speed/chunk_task.sh with the process's memory
# interleaved over the NUMA nodes of the socket its cores are on. Left to allocate
# locally, a 2^11 chunk (213 GB) fills the two NUMA nodes under its 32 cores (192 GB):
# the kernel then reclaims their page cache, the binary's text included, and stalls on
# huge-page compaction, while the socket's other nodes stay empty.
set -uo pipefail
first=$(taskset -cp $$ | sed 's/.*: //; s/[-,].*//')
pkg=$(cat /sys/devices/system/cpu/cpu$first/topology/physical_package_id)
nodes=$(for n in /sys/devices/system/node/node[0-9]*; do
  c=$(cut -d, -f1 "$n/cpulist" | cut -d- -f1)
  [ "$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)" = "$pkg" ] && echo "${n##*node}"
done | sort -n | paste -sd,)
echo "task $SLURM_PROCID: socket $pkg, memory interleaved over nodes $nodes"
exec numactl --interleave="$nodes" bash scripts/speed/chunk_task.sh "$@"
