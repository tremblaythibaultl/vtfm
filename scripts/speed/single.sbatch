#!/bin/bash
# The single proofs of speed.md on a whole idle node, PhishingWebsites at N = 1024: a
# query (row 0) at 16 threads and block 3 of the cut by blocks at 32, three runs of
# each variant, the repeats interleaved. MODE chooses the variants:
#
#   hash     the baseline (4e48868), this tree under Poseidon2 and under Keccak-256;
#   alloc    this tree under the system allocator, with huge pages through glibc, and
#            under mimalloc (and under jemalloc, a feature since removed);
#   pin      the processes bound to the cores and memory of one NUMA node or socket;
#   threads  block 3 at 16, 32, 64 and 96 threads (and under jemalloc);
#   best     mimalloc and Keccak-256 together, and the hash benchmark again;
#   ab       the baseline's query against this tree's, six times each, free and pinned;
#   strace   the system calls of the baseline and of mimalloc;
#   tune     mimalloc without purging, on large pages, and pinned with Keccak-256;
#   profile  perf stat and perf record of the query and block 3, of the baseline or
#            of PBIN with the options POPTS.
#
#     sbatch --export=ALL,MODE=hash scripts/speed/single.sbatch
#SBATCH --job-name=speed-single
#SBATCH --account=rrg-ebrahimi_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.out

MODE=${MODE:-hash}
OUT=${OUT:-${SLURM_SUBMIT_DIR}/speed/single-$MODE-$SLURM_JOB_ID}
source scripts/speed/common.sh
R=${RUN:-PhishingWebsites_s0_N1024}
stage "$R"
numactl -H | head -n 3

# query <label> <binary> [options]: a query at 16 threads; chunk: block 3 at 32.
query() { run "$1" "${QT:-16}" "$2" prove-online --run "$R" "${@:3}"; }
chunk() { run "$1" "${CT:-32}" "$2" prove-offline --run "$R" --cut block --chunk 3 "${@:3}"; }

case "$MODE" in
  hash)
    for rep in 1 2 3; do
      query "query-base-$rep" base
      query "query-poseidon2-$rep" new
      query "query-keccak-$rep" new --hash keccak
      chunk "chunk-base-$rep" base
      chunk "chunk-poseidon2-$rep" new
      chunk "chunk-keccak-$rep" new --hash keccak
    done ;;
  alloc)
    for rep in 1 2 3; do
      for a in mimalloc; do
        query "query-$a-$rep" "new-$a"
        chunk "chunk-$a-$rep" "new-$a"
      done
      PREFIX="env GLIBC_TUNABLES=glibc.malloc.hugetlb=1" query "query-hugetlb-$rep" new
      PREFIX="env GLIBC_TUNABLES=glibc.malloc.hugetlb=1" chunk "chunk-hugetlb-$rep" new
      query "query-system-$rep" new
      chunk "chunk-system-$rep" new
    done ;;
  pin)
    # The cores of NUMA node 0 and its memory, and the first 16 or 32 cores alone.
    for rep in 1 2 3; do
      PREFIX="numactl --cpunodebind=0 --membind=0" query "query-numa0-$rep" new
      PREFIX="numactl --cpunodebind=0 --membind=0" chunk "chunk-numa0-$rep" new
      PREFIX="numactl --physcpubind=0-15 --localalloc" query "query-cores-$rep" new
      PREFIX="numactl --physcpubind=0-31 --localalloc" chunk "chunk-cores-$rep" new
      query "query-free-$rep" new
      chunk "chunk-free-$rep" new
    done ;;
  threads)
    for rep in 1 2 3; do
      for t in 16 32 64 96; do
        CT=$t chunk "chunk-t$t-$rep" new
      done
    done ;;
  best)
    # mimalloc and Keccak-256 together, after the hash benchmark rebuilt from this tree.
    (export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=$SLURM_TMPDIR/target
     cargo build --release --offline --example hashes && cp "$CARGO_TARGET_DIR/release/examples/hashes" "$OUT/hashes")
    for t in 1 16 32; do RAYON_NUM_THREADS=$t "$OUT/hashes" > "$OUT/hashes-t$t.txt"; grep merkle "$OUT/hashes-t$t.txt"; done
    for rep in 1 2 3; do
      query "query-best-$rep" new-mimalloc --hash keccak
      chunk "chunk-best-$rep" new-mimalloc --hash keccak
    done ;;
  ab)
    # The baseline against this tree under the same allocator and hash, alternated.
    for rep in 1 2 3 4 5 6; do
      query "query-base-$rep" base
      query "query-new-$rep" new
      PREFIX="numactl --physcpubind=0-15 --localalloc" query "query-pinbase-$rep" base
      PREFIX="numactl --physcpubind=0-15 --localalloc" query "query-pinnew-$rep" new
    done ;;
  strace)
    # The system calls of the baseline and of mimalloc, counted and timed by strace.
    STRACE=$(type -P strace)
    for b in base new-mimalloc; do
      PREFIX="$STRACE -f -c -w -o $OUT/query-$b.strace" query "strace-query-$b" "$b"
      PREFIX="$STRACE -f -c -w -o $OUT/chunk-$b.strace" chunk "strace-chunk-$b" "$b"
      head -n 14 "$OUT/query-$b.strace" "$OUT/chunk-$b.strace"
    done ;;
  tune)
    # mimalloc keeping its freed memory (no purge), and on transparent huge pages.
    for rep in 1 2 3; do
      PREFIX="env MIMALLOC_PURGE_DELAY=-1" query "query-nopurge-$rep" new-mimalloc
      PREFIX="env MIMALLOC_PURGE_DELAY=-1" chunk "chunk-nopurge-$rep" new-mimalloc
      PREFIX="env MIMALLOC_ALLOW_LARGE_OS_PAGES=1" query "query-large-$rep" new-mimalloc
      PREFIX="env MIMALLOC_ALLOW_LARGE_OS_PAGES=1" chunk "chunk-large-$rep" new-mimalloc
      PREFIX="numactl --physcpubind=0-15 --localalloc" query "query-pinmi-$rep" new-mimalloc --hash keccak
      PREFIX="numactl --physcpubind=0-31 --localalloc" chunk "chunk-pinmi-$rep" new-mimalloc --hash keccak
    done ;;
  profile)
    PERF=$(type -P perf)
    for p in query chunk; do
      if [ "$p" = query ]; then t=16; args=(prove-online --run "$R");
      else t=32; args=(prove-offline --run "$R" --cut block --chunk 3); fi
      RAYON_NUM_THREADS=$t "$PERF" stat -e task-clock,context-switches,cpu-migrations,page-faults,major-faults \
        -o "$OUT/$p.perfstat" "$BINS/${PBIN:-base}" "${args[@]}" ${POPTS:-} > "$OUT/$p-stat.txt" 2>&1 || true
      cat "$OUT/$p.perfstat"
      RAYON_NUM_THREADS=$t "$PERF" record -F 499 -g -o "$SLURM_TMPDIR/$p.data" \
        "$BINS/${PBIN:-base}" "${args[@]}" ${POPTS:-} > "$OUT/$p-record.txt" 2>&1 || true
      "$PERF" report -i "$SLURM_TMPDIR/$p.data" --no-children --sort dso --stdio 2>/dev/null \
        | head -n 40 > "$OUT/$p-dso.txt" || true
      "$PERF" report -i "$SLURM_TMPDIR/$p.data" --no-children --sort sym --stdio -g none 2>/dev/null \
        | head -n 300 > "$OUT/$p-sym.txt" || true
      "$PERF" report -i "$SLURM_TMPDIR/$p.data" --children --sort sym --stdio -g none 2>/dev/null \
        | head -n 300 > "$OUT/$p-children.txt" || true
      "$PERF" report -i "$SLURM_TMPDIR/$p.data" --no-children --sort sym --stdio -g caller,0.5,callee \
        --dsos '[kernel.kallsyms]' 2>/dev/null | head -n 400 > "$OUT/$p-kernel.txt" || true
      cp "$SLURM_TMPDIR/$p.data" "$OUT/" || true
      head -n 30 "$OUT/$p-dso.txt"
    done ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
echo "single $MODE done"
