# Shared setup of the jobs of scripts/setup, which measure a process of the one-time
# phase outside its prover: the tree in ~/zktfm-setup, built inside the
# job into bin/zktfm-<job>, the v2 exports staged to node-local disk, every process
# under GNU time with the ZKTFM_PROFILE stages, bound to its cores, its memory
# interleaved over the NUMA nodes of its socket.
set -euo pipefail
REPO=${REPO:-$HOME/zktfm-setup}
EXPORT=${EXPORT:-/lustre09/project/6066561/louistt/exports/v2}
OUT=${OUT:-$REPO/runs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}}
PROOFS=/scratch/louistt/zktfm-prof/setup-$SLURM_JOB_ID
OPTS=${OPTS:---limb-bits 22 --policy reduced+wide26}
P=PhishingWebsites_s0_N
mkdir -p "$OUT" "$PROOFS" "$REPO/bin"
trap 'rm -rf "$PROOFS"' EXIT
module load StdEnv/2023 rust
cd "$REPO"
TIME_BIN=$(type -P time)
echo "node $(hostname), job $SLURM_JOB_ID, nodes $SLURM_JOB_NODELIST, out $OUT, $(cat PROVENANCE)"
# build: the binary of this tree, or BIN when it is given.
build() {
  export TIME_BIN OUT
  if [ -n "${BIN:-}" ]; then export BIN; echo "binary $BIN"; return; fi
  RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$SLURM_TMPDIR/target \
    cargo build --release --offline --bin zktfm 2>&1 | tail -2
  BIN=$REPO/bin/zktfm-$SLURM_JOB_ID
  cp "$SLURM_TMPDIR/target/release/zktfm" "$BIN"
  export BIN
  echo "binary $BIN"
}
stage() {
  mkdir -p "$SLURM_TMPDIR/exports"
  cp "$EXPORT/params.safetensors" "$SLURM_TMPDIR/exports/"
  for r in "$@"; do cp "$EXPORT/run_$r.safetensors" "$SLURM_TMPDIR/exports/"; done
  export ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports
}
# run <label> <cpus> <memory> <arguments>...: one profiled run on the cores `cpus` (a
# list of numactl), one thread each, under the memory policy `memory` of numactl, e.g.
# --interleave=0-3 or --localalloc.
run() {
  local label=$1 cpus=$2 mem=$3; shift 3
  local threads; threads=$(numactl --physcpubind="$cpus" nproc)
  local status=0 t0; t0=$(date +%s.%N)
  ZKTFM_PROFILE=1 RAYON_NUM_THREADS=$threads \
    numactl --physcpubind="$cpus" $mem \
    "$TIME_BIN" -v "${RUNBIN:-$BIN}" "$@" > "$OUT/$label.txt" 2> "$OUT/$label.err" || status=$?
  echo "== $label, $threads threads on cpus $cpus, memory $mem, exit $status, wall $(awk "BEGIN { print $(date +%s.%N) - $t0 }") s, peak $(awk '/Maximum resident/ { printf "%.1f", $6 / 1048576 }' "$OUT/$label.err") GB"
  if [ "$status" != 0 ]; then tail -n 5 "$OUT/$label.err"; fi
  grep -hE '^setup|^total|^prepared' "$OUT/$label.txt" | cut -c 1-230 || true
}
