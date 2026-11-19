#!/bin/bash
# T3's measurement (docs/t3.md): the one-time phase of TACO against TabPFN v2's on the
# same dataset and N, then O1 against the proven cache, on one exclusive CPU node.
#
# 1. The one-time phase at N = 1024, PhishingWebsites and cmc: TACO's (the
#    preprocessing of the shard, the compressor cut by blocks, its test rows, the
#    predictor in one chunk) and TabPFN v2's (cut by blocks), each one process of 16
#    threads bound to its cores with local memory (speed.md's setting), the four at
#    once on cores 0-15 and 16-31 (socket 0) and 96-111 and 112-127 (socket 1); then
#    the same at N = 128. Every chunk is verified as it is proven, and TACO's chunk
#    files are verified again by `verify-offline --taco`, which prints the digest of
#    com_KV.
# 2. O1: the TACO query of each run at N = 1024, one row and a batch of 8, proven
#    against the com_KV the verifier returned (`--trust-com-kv`), against today's
#    query of the same run, three runs each, on cores 0-15 alone.
#
#     sbatch scripts/t3/onetime.sbatch
#SBATCH --job-name=t3-onetime
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
unset ZKTFM_ZK ZKTFM_ZK_KEY ZKTFM_HIDDEN ZKTFM_PROFILE
T=${T:-/lustre09/project/6066561/louistt/t3}
BIN=$T/bin/zktfm
OUT=${OUT:-$T/onetime-$SLURM_JOB_ID}
mkdir -p "$OUT"
module load StdEnv/2023 rust
TIME_BIN=$(type -P time)
echo "node $(hostname), job $SLURM_JOB_ID, out $OUT"
cat "$T/bin/PROVENANCE"
lscpu | grep -E '^Model name|^NUMA node[0-9]' || true
mkdir -p "$SLURM_TMPDIR/exports"
# TACO's exports are those of the model with the column embeddings drawn on CUDA.
# t3.md measured those of t2o1/exports/taco, made with the draws of the CPU generator,
# i.e. another model (docs/bench.md).
cp -rL /lustre09/project/6066561/louistt/t2o1/exports/v2 "$SLURM_TMPDIR/exports/"
cp -rL "${TACO:-/lustre09/project/6066561/louistt/tfm/exports/taco_cuda}" "$SLURM_TMPDIR/exports/taco"
export ZKTFM_EXPORT_DIR=$SLURM_TMPDIR/exports
export ZKTFM_EXPORT_DIR_TACO=$SLURM_TMPDIR/exports/taco
export ZKTFM_EXPORT_DIR_V2=$SLURM_TMPDIR/exports/v2

# brun <label> <cpus> <arguments>...: one timed run, bound to the CPUs with local memory.
brun() {
  local label=$1 cpus=$2
  shift 2
  echo "== $label on $cpus, $(date +%T)"
  local status=0
  RAYON_NUM_THREADS=16 numactl --physcpubind="$cpus" --localalloc \
    "$TIME_BIN" -v "$BIN" "$@" > "$OUT/$label.txt" 2> "$OUT/$label.time" || status=$?
  if [ "$status" != 0 ]; then echo "FAILED $label, exit $status"; tail -n 5 "$OUT/$label.time"; fi
  grep -hE '^total|^setup|^exported|^com_KV digest|^query under|^time:|Maximum resident|Elapsed' \
    "$OUT/$label.txt" "$OUT/$label.time" | cut -c 1-220 || true
}

onetime() {
  local n=$1
  brun "taco-phishing-N$n" 0-15 prove-offline --taco --run "PhishingWebsites_s0_N${n}_r1_m4096" \
    --cut block --out "$OUT/proofs-phishing-N$n" --csv "$OUT/taco-phishing-N$n.csv" &
  brun "taco-cmc-N$n" 16-31 prove-offline --taco --run "cmc_s0_N${n}_r1_m4096" \
    --cut block --out "$OUT/proofs-cmc-N$n" --csv "$OUT/taco-cmc-N$n.csv" &
  brun "v2-phishing-N$n" 96-111 prove-offline --dir "$ZKTFM_EXPORT_DIR_V2" \
    --run "PhishingWebsites_s0_N$n" --cut block --csv "$OUT/v2-phishing-N$n.csv" &
  brun "v2-cmc-N$n" 112-127 prove-offline --dir "$ZKTFM_EXPORT_DIR_V2" \
    --run "cmc_s0_N$n" --cut block --csv "$OUT/v2-cmc-N$n.csv" &
  wait
  for d in phishing:PhishingWebsites cmc:cmc; do
    brun "verify-${d%%:*}-N$n" 0-15 verify-offline --taco \
      --run "${d##*:}_s0_N${n}_r1_m4096" --proofs "$OUT/proofs-${d%%:*}-N$n"
  done
}
onetime 1024
onetime 128

for d in phishing:PhishingWebsites cmc:cmc; do
  digest=$(grep -o 'com_KV digest [0-9a-f]*' "$OUT/verify-${d%%:*}-N1024.txt" | awk '{print $3}')
  echo "${d%%:*}: proven com_KV $digest"
  for rep in 1 2 3; do
    for b in 1 8; do
      brun "o1-taco-${d%%:*}-b$b-$rep" 0-15 prove-online --taco \
        --run "${d##*:}_s0_N1024_r1_m4096" --batch "$b" --trust-com-kv "$digest"
      brun "o1-v2-${d%%:*}-b$b-$rep" 0-15 prove-online --dir "$ZKTFM_EXPORT_DIR_V2" \
        --run "${d##*:}_s0_N1024" --batch "$b"
    done
  done
done
rm -rf "$OUT"/proofs-*/
echo "onetime done"
