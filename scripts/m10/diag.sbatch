#!/bin/bash
# Why the hiding WHIR opens two to three times slower on a Fir node than on the laptop,
# with most of the extra in system time and voluntary context switches: one query of
# PhishingWebsites at N = 1024 under WHIR and under the hiding WHIR at 4 to 32 threads,
# then the hiding one under strace (system calls) and perf (kernel and user symbols).
#SBATCH --job-name=m10-diag
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out

source scripts/m8/common.sh
OUT=$REPO/m10/${SLURM_JOB_NAME}-$SLURM_JOB_ID
mkdir -p "$OUT"
stage PhishingWebsites_s0_N1024
export ZKTFM_ZK_KEY=$SLURM_TMPDIR/zk.key
echo "node load: $(squeue -w "$(hostname -s)" -h | wc -l) jobs"
run setup-whir 16 commit-params --pcs whir
run setup-whir-zk 16 commit-params --pcs whir-zk
for rep in 1 2; do
  for t in 4 8 16 32; do
    for mode in whir whir-zk; do
      run "query-$mode-t$t-$rep" $t prove-online --run PhishingWebsites_s0_N1024 --pcs $mode
    done
  done
done
RAYON_NUM_THREADS=16 strace -f -c -o "$OUT/strace-whir-zk.txt" \
  "$BIN" prove-online --run PhishingWebsites_s0_N1024 --pcs whir-zk > /dev/null || true
RAYON_NUM_THREADS=16 strace -f -c -o "$OUT/strace-whir.txt" \
  "$BIN" prove-online --run PhishingWebsites_s0_N1024 --pcs whir > /dev/null || true
if RAYON_NUM_THREADS=16 perf record -g -o "$SLURM_TMPDIR/perf.data" \
    "$BIN" prove-online --run PhishingWebsites_s0_N1024 --pcs whir-zk > /dev/null 2> "$OUT/perf-record.err"; then
  perf report -i "$SLURM_TMPDIR/perf.data" --stdio --no-children --sort dso,symbol 2> /dev/null \
    | grep -v "^$" | head -150 > "$OUT/perf-whir-zk.txt" || true
fi
echo "m10 diag done"
