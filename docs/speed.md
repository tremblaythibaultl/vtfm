# Speed: the hash, the kernel time and the parallel chunks

This note takes the first set of cheap speedups. They keep the architecture of
`final.md`: the same protocol, WHIR at the same rate and in the same decoding regime,
the same range checks and the same cut by blocks. They are four:

1. Keccak-256 as the hash of the Merkle trees of WHIR and of the transcript;
2. the cause of the system time of `m8.md` (43 to 49% of the CPU time of phase A), and
   what removes it: a global allocator and the binding of the threads;
3. the 12 block chunks of phase A proven by as many processes, and verified together;
4. BLAKE2s-256 in place of Keccak-256, the one hash of the crate since.

Section 5, written after the four, takes the prover's passes outside the sumchecks
and the rates of WHIR's rounds; it does change one parameter of WHIR.

The before is the crate at `4e48868`, re-measured here on the same nodes; no number
below is compared with the older code of `m8.md`. A query is row 0 of
PhishingWebsites at N = 1024 (F = 30) at 16 threads, a chunk is block 3 of its cut by
blocks at 32 threads, and the whole phase is its 12 block chunks. The measurements of
Sections 1 to 3 predate the proven clamps (`clamps.md`), which were merged after them,
and are under Keccak-256 but for Tables 4 to 6, which were measured under the hash the
trees had before it; those compare allocators, bindings and thread counts under one
hash, and we keep them as measured. Section 4 is measured after the clamps.

The code is `src/hash.rs` for the hash, `src/sumcheck/transcript.rs` for the
transcript, `Pcs::transcript` in `src/pcs.rs`, the commands of item 3 in
`src/main.rs`, and `examples/hashes.rs` for the hashes alone. The cluster scripts are
in `scripts/speed/`: `build.sbatch` builds the binaries, `single.sbatch` runs the
single proofs under one `MODE` each, `phase.sbatch` the whole phase, `hashes.sbatch`
the hash benchmark of Section 4, `verify.sbatch` the heavy test suites, and
`summarise.py` and `phases.py` print the medians and ranges below. The outputs of
Sections 1 to 3 are in `results/speed/`: `single.csv`, one row per process and the
median and range of each variant, `phases.csv`, one row per run of the whole phase,
and `raw.tar.xz`, the printouts, the reports of GNU time, `perf` and `strace`.

## The runs

Every cluster number comes from Rorqual CPU nodes, two AMD EPYC 9654 of 96 cores each
in 8 NUMA nodes of 24 cores, 768 GB, transparent huge pages `always` with defrag on
`madvise`, glibc 2.37, under `rrg-ebrahimi_cpu`, on 2026-11-04 (Sections 1 to 3) and
2026-11-05 (Section 4). Each measured process ran under GNU time on a node of its own
(`--exclusive`), with `RAYON_NUM_THREADS` set and the exports staged to node-local
disk; the binaries were built on the node type with `-C target-cpu=native`:

- `base`, the crate at `4e48868`;
- `new`, this tree under the system allocator (`--no-default-features`), and
  `new-mimalloc`, this tree under mimalloc, the new default;
- `hashes`, `examples/hashes.rs`.

The jobs of Sections 1 to 3 are 25683057 (build, fingerprint, hash benchmark);
25683058 (hash), 25683059 (allocators), 25683060 (binding), 25683061 (threads),
25683062 and 25687342 (profiles), 25687339 (mimalloc with Keccak), 25687340
(`strace`) and 25687341 (mimalloc's options, and the three items together), each
variant three times; and 25683063 to 25683071 and 25686902 to 25686907, the whole
phase, three runs of each way. Those of Section 4 are given there. Every proof
verified. "Prover" is the binary's prover time, without the setup; "peak" is GNU
time's maximum resident set; "sys" is GNU time's system time, summed over the
threads. The tables give the median and, in brackets, the range of the runs.

`examples/fingerprint.txt` is made on one thread. For this note it had 16 lines, made
on the laptop with `--features test-hooks`, the first 10 on a node too; the last 6,
of the hiding WHIR and of the masked proofs, and the feature were removed with that
code after commit `43091b9`. It changed with item 4.

## 1. The hash

The hash of the Merkle trees of WHIR and of the transcript was Keccak-256 until item 4
(`src/hash.rs`). `WhirParams::describe` names the hash, so that the label of `com_W`,
of `com_X` and `com_KV` through it, and every statement bind it. Every prover and
verifier seeds its transcript from the commitment (`Pcs::transcript`): the chunks, the
preprocessing, the views and widths proofs of `com_W`, the queries and the ensembles (since removed), the
plan walk of a masked proof, and the transcripts WHIR commits on. The hiding WHIR
builds its trees from the same parameters.

A Merkle digest is four Goldilocks elements: the 32 bytes of the hash read as four
little-endian words, each reduced modulo p, which loses less than 2^-31 of a bit per
word. The commitments, the openings and the transcript's observation of a root are
vectors of the field. Under Keccak a leaf was hashed after a byte 0 and a node after
a byte 1, and a packed row, 8 rows at once on AVX-512, went to
`Keccak256Hash::hash_many` of `p3-keccak`, which runs the 8 messages on the 8 lanes of
its AVX-512 permutation. The transcript is Plonky3's `SerializingChallenger64` over a
hash chain, then of Keccak-256.

**Table 1: the hashes alone on a node (`examples/hashes.rs` at the time, job 25687339,
and 25683057 for the grinding at 32 threads), in ns per message, per row or per round,
and ms per grinding.**

| Work | Threads | Keccak-256 | BLAKE3, batch | BLAKE3, one by one |
|---|---|---|---|---|
| a leaf of 16 elements (128 B) | 1 | 91 | 18.1 | 149 |
| a node (64 B) | 1 | 68 | 9.4 | 63 |
| Merkle tree of 2^20 rows of 16 | 1 | 175 | | |
| | 16 | 19.8 | | |
| | 32 | 13.3 | | |
| Merkle tree of 2^20 rows of 32 | 1 | 262 | | |
| | 32 | 16.3 | | |
| a sumcheck round of the transcript | 1 | 741 | | |
| grinding of 16 bits | 1 | 2.60 | | |
| | 32 | 0.15 | | |

Keccak is hashed in lanes of 8 rows; "BLAKE3, batch" is the crate's own 16 lanes on
AVX-512, `blake3::platform::Platform::hash_many`, which the crate marks "undocumented
and unstable, for benchmarks only"; "one by one" is `blake3::hash`. The grinding is
Plonky3's search, before the deterministic one of Section 3. The example has since
dropped BLAKE3 and measures BLAKE2 instead (Section 4).

We observe that BLAKE3 through its batch is 5 to 7 times faster than Keccak per
message, but only through that unstable interface; one message at a time it is
slower than Keccak's batch.

**Table 2: the profile of the user time under mimalloc and Keccak, `perf record` of
the whole process at 499 Hz (job 25687342). `perf` samples user space only on these
nodes (`cycles:u`).**

| Share of the user cycles | Query | Chunk |
|---|---|---|
| Keccak-256 (`p3_keccak::avx512::hash_many`) | 5.5% | 2.1% |
| rayon: stealing, the epoch, idle threads | 29.4% | 14.6% |
| the DFT | 7.6% | 6.0% |

The query's process includes its setup, `com_W` and `com_KV`, which is mostly
hashing. We observe that the trees are 2 to 6% of the user time.

**Table 3: this tree under Keccak and the system allocator, unpinned, three runs each
(job 25683058).**

| Proof | Prover (s) | Verifier (s) | Proof (MB) | Peak (GB) | User (s) | Sys (s) |
|---|---|---|---|---|---|---|
| query | 7.90 (7.50 to 7.93) | 0.224 | 1.97 | 4.9 | 50.5 | 24.0 |
| block 3 | 90.4 (89.5 to 90.4) | 0.497 | 17.94 | 58.1 | 1,379 | 304 |

A digest is 32 bytes, four field elements, so that the proofs are 1.97 MB for a query
and 17.94 MB for a chunk. The system time, 24 s of a query and 304 s of a chunk, is
the subject of Section 2.

*The choice.* Keccak-256, for three reasons. Plonky3 batches it on AVX-512 in a
stable interface. BLAKE3 would be faster per message only through an interface its
crate calls unstable, and the trees it would speed up are 2 to 6% of the user time
(Table 2): were BLAKE3's trees free, a chunk would gain at most 2% and a query 5%
(estimate, from the shares of Table 2). And Keccak-256 was already the hash of the
crate's digests (`gkr::proof`, `setup`, `offline`) and of the trivial commitment. The
proofs are never recursed into, so that a hash of the field buys nothing. Section 4
compares Keccak-256 with BLAKE2 and replaces it.

## 2. The kernel time

**Table 4: block 3 by thread count, the system allocator, unpinned (job 25683061).**

| Threads | Prover (s) | User (s) | Sys (s) | Sys share | Minor faults | Voluntary switches |
|---|---|---|---|---|---|---|
| 16 | 123.8 (122.6 to 124.1) | 1,323 | 176 | 11.7% | 11.0 M | 0.44 M |
| 32 | 102.3 (102.0 to 102.7) | 1,733 | 307 | 15.0% | 11.4 M | 0.63 M |
| 64 | 106.9 (106.7 to 108.4) | 2,902 | 1,047 | 26.7% | 11.6 M | 7.05 M |
| 96 | 132.6 (132.4 to 135.3) | 4,349 | 3,759 | 46.8% (45.4 to 48.8) | 12.0 M | 17.50 M |

At 96 threads a chunk spends 45 to 49% of its CPU time in the kernel, the share
`m8.md` reported for its runs at 64 and 192 threads.

There are two causes, and their weights depend on the thread count.

1. *Page faults.* The system allocator (glibc) gives each large buffer of a proof its
   own mapping, unmaps it when the buffer is freed, and the next buffer faults its
   pages in again, zeroed by the kernel: 11 million minor faults per chunk, whatever
   the thread count, 45 GB if each is a 4 KB page, for a process of 58 GB. `strace`
   counts only 3,138 `munmap` and 3,234 `mmap` in a chunk, which are the large
   buffers; the faults themselves are not system calls.
2. *Rayon's idle threads.* A worker without work spins, yields and then sleeps on a
   futex, and the work of a proof is a sequence of sumchecks and openings too small to
   feed many threads. `strace` counts 22.1 million `sched_yield` and 1.7 million
   `futex` in one chunk at 32 threads, under either allocator. From 64 threads on the
   voluntary context switches grow 11 to 28 times and the system time with them.

The page faults are the larger cause at 16 and 32 threads, the threads past 32: under
mimalloc, which keeps its memory mapped, the faults of a chunk fall from 11.2 M to
3.6 M and its system time from 306 to 92 s, while its system calls stay those of the
baseline. Table 2 adds that 15 to 29% of the user time is rayon's stealing and idle
spinning. Allocator contention is not a cause: mimalloc spends 0.4 to 0.8% of the
user cycles. Neither is rayon oversubscription: the process has the one pool, of
`RAYON_NUM_THREADS` threads, which p3 shares.

**Table 5: the allocators, this tree under its former hash, unpinned, three runs each (jobs
25683059 and 25687341).**

| Allocator | Query (s) | Query sys (s) | Query faults | Chunk (s) | Chunk sys (s) | Chunk faults | Chunk peak (GB) |
|---|---|---|---|---|---|---|---|
| system (glibc) | 9.56 (9.10 to 9.56) | 25.3 | 1.22 M | 103.5 (103.2 to 103.5) | 306 | 11.2 M | 58.1 |
| glibc, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` | 9.24 (9.21 to 9.56) | 25.1 | 1.23 M | 102.7 (102.4 to 103.0) | 301 | 11.3 M | 58.1 |
| jemalloc 5.3 (`tikv-jemallocator`) | 10.9 (10.3 to 11.0) | 31.8 | 2.83 M | 121.8 (121.1 to 122.3) | 505 | 46.6 M | 58.6 |
| mimalloc 2 | 7.32 (6.96 to 7.48) | 9.3 | 0.19 M | 87.2 (86.5 to 87.8) | 92 | 3.6 M | 59.3 |
| mimalloc, `MIMALLOC_PURGE_DELAY=-1` | 6.77 (6.60 to 6.81) | 8.8 | 0.14 M | 89.2 (88.4 to 90.1) | 79 | 1.7 M | 62.6 |
| mimalloc, `MIMALLOC_ALLOW_LARGE_OS_PAGES=1` | 7.10 (7.03 to 7.18) | 9.0 | 0.19 M | 85.9 (85.8 to 88.7) | 89 | 3.4 M | 59.3 |

We observe that mimalloc takes 16% off a chunk and 23% off a query, for 1.2 GB more of
peak in a chunk, and removes 63 to 70% of their system time. jemalloc is worse than
glibc: it returns its dirty pages to the kernel faster, and faults four times more.
Asking glibc for huge pages changes nothing, and neither does asking mimalloc for them
(the nodes give transparent huge pages already). mimalloc without purging trades the
remaining faults for 3.3 GB of peak and a slower chunk.

**Table 6: the binding of the threads, `new` under the system allocator and its former hash,
three runs each (job 25683060). "Cores" is `numactl --physcpubind=0-15` for a query
and `0-31` for a chunk, with `--localalloc`; "NUMA node 0" is
`--cpunodebind=0 --membind=0`, 24 cores.**

| Binding | Query (s) | Query sys (s) | Chunk (s) | Chunk sys (s) | Chunk involuntary switches |
|---|---|---|---|---|---|
| none | 9.47 (9.43 to 9.75) | 25.0 | 102.9 (102.8 to 103.7) | 308 | 7 K |
| NUMA node 0 | 6.47 (6.47 to 6.52) | 16.8 | 86.4 (86.4 to 86.6) | 249 | 12.2 M |
| the threads' own cores | 6.23 (6.10 to 6.25) | 16.0 | 76.2 (76.1 to 76.2) | 248 | 282 K |

We observe that binding the process to as many cores as it has threads takes 34% off a
query and 26% off a chunk, more than either other item on its own. Unbound, the scheduler spreads
the threads of a process over the 8 NUMA nodes of the two sockets, and with them the
pages they first touch, so that the work of a sumcheck, stolen from thread to thread,
reads memory across the sockets. The 32 threads of a chunk on the 24 cores of one NUMA
node are oversubscribed, and still faster than unbound. Binding also lowers the
system time by a fifth to a third, the faults staying the same.

*What we keep.* mimalloc, now the default allocator of the binary (the feature
`mimalloc`, on by default; `--no-default-features` gives the system's), and binding:
`phase.sbatch` binds each process to its cores with `srun --cpu-bind=cores`, and a
process run alone should be started under `numactl --physcpubind=<its cores>
--localalloc`. The thread counts stay those of `m8.md`: 16 for a query and 32 for a
chunk (Table 4). jemalloc and glibc's huge pages were dropped.

## 3. The parallel chunks

`prove-offline --chunk i` already proved one chunk of the cut, after its own pass of
phase A, and verified it in the process; it wrote nothing. It now writes, under
`--out DIR`, the proof of each chunk it proves to `DIR/chunk-NN.json`, with the
statement it is proven against: the statement's digest, the cut, `com_KV` and the
commitments to the boundaries. `verify-offline --proofs DIR` reads the files, refuses
them unless they share one statement, takes each chunk of the cut once in the cut's
order, and accepts them with the verifier of the whole phase, `offline::verify`,
against `com_W` and `com_X` remade from the export, as `prove-offline` remakes them.
`gkr::Proof`, its steps, `Cut` and `Chunk` are now serialisable to that end. A file is
JSON, about 3 times the proof's size (565 MB of files for 191 MB of proofs).

*Same bytes.* The 12 proofs of cmc at N = 128, written by one process and by 12
separate processes, are the same bytes at one thread (`sha256`, on the laptop), and
`verify-offline` accepts the 12 files and refuses 11 of them. At more than one
thread, no two runs give the same bytes, one process or twelve, under the baseline
too: Plonky3's proof-of-work search (`grind`) returns whichever witness a thread finds
first, which then changes every later challenge of the opening. That is why the
fingerprint runs on one thread. Since then, the transcript grinds for the smallest
witness (`sumcheck::grind`), and a chunk is the same bytes at 1 and 8 threads; the
timings of this note were taken before that change, whose search, one candidate at a
time, costs more than Plonky3's batched one under Keccak. All 12 parallel runs of
PhishingWebsites below committed the same `com_KV`, the statement being
deterministic, and verified.

**Table 7: the whole one-time phase, PhishingWebsites at N = 1024 cut by blocks,
three runs each. The wall-clock time is that of the proving, every process's setup
included, from the first start to the last end; the prover is the sum over the 12
chunks, then the longest chunk.**

| Way | Binary | Wall-clock (s) | Prover, sum (s) | Longest chunk (s) | Verifier (s) | Proofs (MB) | Peak (GB) |
|---|---|---|---|---|---|---|---|
| 12 processes of 32 threads on 2 nodes | `new-mimalloc`, Keccak | 86.9 (86.8 to 91.9) | 596.5 (590.6 to 600.7) | 57.4 | 5.24 | 191.4 | 60.2 per process |
| 12 processes on 1 node, 6 at a time | `new-mimalloc`, Keccak | 175.6 (168.0 to 188.6) | 596.8 (595.2 to 596.8) | 57.0 | 5.25 | 191.4 | 60.1 per process |

The verifier of the parallel runs is `verify-offline` on the 12 files, after reading
them (1.1 to 3.0 s) and remaking `com_W` and `com_X` (0.4 to 0.8 s), which the table
leaves out. The 6 processes of a node hold at most 356 GB of the 768 together (the sum of the 6
largest peaks, an upper bound, the processes overlapping); 12 on one node would hold
about 720 GB (estimate, twice that), which we did not try.

We observe that the 12 processes on two nodes prove the phase in 1.4 minutes with
Keccak and mimalloc. The `m8.md` estimate of 2.5 minutes holds. Each process pays its
own setup, the pass of phase A and the commitments, 8 to 12 s, and the witness of its
chunk, about 16 s (the advice and the limbs, outside the prover time), which makes the
wall-clock time about 30 s more than the longest chunk's prover. On one node, two
waves of 6 take 2.0 times two nodes.

## 4. BLAKE2s-256

`examples/hashes.rs` now measures, on the work of Table 1, Keccak-256 as the crate
had it against BLAKE2b-256 and BLAKE2s-256 of the `blake2` crate, one message at a
time, and of `blake2b_simd` and `blake2s_simd`, through their batches of 4 and 8
lanes on AVX2 (`many::hash_many`; neither crate has an AVX-512 path). A BLAKE2 leaf
or node is told apart from the other either by a leading byte, as Keccak's, or by
the personalisation of its parameter block, which keeps a leaf of 128 bytes to two
blocks of BLAKE2s and one of BLAKE2b instead of three and two. Each process ran bound
to its first cores (`numactl --physcpubind=0-<t-1> --localalloc`), all candidates in
one process, three processes per thread count on one node, rc12718 (job 25731666,
`scripts/speed/hashes.sbatch`, 2026-11-05). Each figure is the median of the three
processes, each the median of 5 repeats, and the range of the three. The grinding is
the deterministic search of Section 3, a challenger cloned per candidate, as the
proofs run it.

**Table 9: the hashes alone, in ns per message, per row or per round, and ms per
grinding. BLAKE2 under its personalisation, but the `blake2` crate under a leading
byte; the transcript and the grinding under the plain hash.**

| Work | Threads | Keccak-256 | BLAKE2s, `blake2s_simd` | BLAKE2b, `blake2b_simd` | BLAKE2s, `blake2` | BLAKE2b, `blake2` |
|---|---|---|---|---|---|---|
| a leaf of 16 elements (128 B) | 1 | 92.8 (82.9 to 93.1) | 86.7 (86.4 to 99.4) | 108.9 (107.2 to 123.2) | 357.5 | 377.8 |
| a node (64 B) | 1 | 69.7 (67.7 to 69.8) | 63.9 (63.4 to 66.5) | 103.5 (102.9 to 109.7) | 236.3 | 200.5 |
| Merkle tree of 2^20 rows of 16 | 1 | 174.4 (174.3 to 175.4) | 175.1 (174.9 to 175.6) | 243.7 | 610.4 | 593.8 |
| | 16 | 20.0 (17.0 to 20.8) | 15.6 (14.1 to 15.7) | 19.7 (18.6 to 20.2) | 44.0 | 42.1 |
| | 32 | 11.2 (11.2 to 11.4) | 11.6 (11.6 to 11.7) | 13.9 (13.5 to 13.9) | 25.9 | 25.5 |
| Merkle tree of 2^20 rows of 32 | 1 | 256.2 (254.5 to 258.8) | 230.0 (230.0 to 231.1) | 304.3 | 836.0 | 758.9 |
| | 16 | 21.8 (21.3 to 23.8) | 20.4 (19.3 to 20.8) | 25.1 (23.9 to 25.2) | 59.3 | 53.8 |
| | 32 | 14.2 (14.1 to 14.3) | 13.7 (13.6 to 13.8) | 15.9 (15.8 to 16.2) | 33.7 | 30.9 |
| a sumcheck round of the transcript | 1 | 734.4 (731.7 to 735.0) | 261.1 (260.5 to 261.6) | 202.6 (196.7 to 209.4) | 304.2 | 258.9 |
| grinding of 16 bits | 1 | 143.60 (143.59 to 143.61) | 20.71 (20.66 to 21.78) | 35.57 (35.49 to 36.37) | 22.81 | 47.12 |
| | 16 | 10.54 (10.48 to 10.55) | 1.72 (1.71 to 1.73) | 2.68 (2.67 to 2.74) | 1.94 | 3.50 |
| | 32 | 5.78 (5.75 to 5.78) | 1.23 (1.15 to 1.25) | 1.63 (1.63 to 1.65) | 1.32 | 2.15 |

Under a leading byte instead, the trees of 16 under `blake2s_simd` take 17.8 ns per
row (17.3 to 18.4) at 16 threads and 12.9 (12.8 to 12.9) at 32, those under
`blake2b_simd` 22.3 (21.7 to 22.9) and 15.1 (15.0 to 15.3).

We observe that BLAKE2s through `blake2s_simd` matches Keccak-256 on the trees, 22%
faster at 16 threads on rows of 16 and 4% slower at 32, within 10% on all four trees
of a query and a chunk, and that it is 2.8 times faster on a round of the transcript
and 4.7 to 6.9 times on the grinding. A Keccak permutation one message at a time costs
more than a BLAKE2s compression, and the transcript and the grinding hash one message
at a time. BLAKE2b gains on the transcript but loses on the trees, its batch being of
4 lanes; the `blake2` crate has no batch and loses everywhere.

We then built the crate under each hash of its trees and transcript, BLAKE2s-256
through `blake2s_simd` under the personalisations `leaf` and `node` (the digests of
the statements, a few hashes per proof, stayed Keccak-256's in both builds), and ran a query at 16 threads bound to cores 0-15
and block 3 at 32 threads bound to cores 0-31, both with `--localalloc`, under
mimalloc, three runs of each alternated on one node, rc12626 (job 25732665,
2026-11-05).

**Table 10: Keccak-256 and BLAKE2s-256 end to end, after the proven clamps.**

| Proof | Hash | Prover (s) | Verifier (s) | Proof (MB) | Peak (GB) | User (s) |
|---|---|---|---|---|---|---|
| query | Keccak-256 | 4.310 (4.284 to 4.349) | 0.230 (0.230 to 0.232) | 2.08 | 5.1 | 38.9 |
| | BLAKE2s-256 | 4.133 (4.130 to 4.139) | 0.191 (0.188 to 0.206) | 2.08 | 5.1 | 36.1 |
| block 3 | Keccak-256 | 64.689 (64.639 to 65.398) | 0.832 (0.638 to 1.237) | 21.37 | 71.7 | 1,273 |
| | BLAKE2s-256 | 63.228 (62.906 to 63.279) | 0.388 (0.387 to 0.390) | 21.36 | 71.9 | 1,223 |

We observe that BLAKE2s takes 4.1% off the prover of a query and 2.3% off that of a
chunk, the ranges apart, and 17% and 53% off their verifiers; the proofs keep their
size, within the few kilobytes by which the encoding of the openings varies. The in-process benchmark of the two builds on the same node, one run each,
agrees: under BLAKE2s a tree of 16 takes 14.1 ns per row at 16 threads and 10.2 at
32, and the grinding 1.68 and 1.21 ms; under Keccak 16.1 and 15.9 ns, and 10.57 and
5.88 ms.

*The choice.* BLAKE2s-256, the faster of the two end to end, and now the one hash of
the crate: the trees of WHIR, the transcript, the trivial commitment, the digests of
the statements (`gkr::proof`, `setup`, `offline`, `prep`), the seeds of the hiding
commitments and the fingerprint (`src/hash.rs`, `ByteHash` for all but the trees of
WHIR). A leaf and a node are told apart by their personalisation, `leaf` and `node`;
every other use is the plain BLAKE2s-256, and the trivial commitment keeps its leading
bytes 0 and 1. A digest of WHIR is still four Goldilocks elements, as above, so that
the proofs keep their size. `WhirParams::describe` ends with `hash blake2s-256`, so
that the labels, the statements and every proof change: the 16 lines of
`examples/fingerprint.txt` were made again, on one thread, and its first 10 lines
are the same on a node. The heavy suites (`-- --ignored`), a masked query and a
masked chunk 3 (`--zk`) pass on a node (job 25733934, `scripts/speed/verify.sbatch`).

*Security.* The rounds of `whir.md` keep their bits. A WHIR term is bounded by
`p3-whir` from the code, the field and the 16 bits of grinding, not from the hash,
which the bound takes as a random oracle; BLAKE2s-256 gives the same 256-bit output
as Keccak-256, of which the grinding samples its bits. A Merkle root binds its leaves
up to a collision of BLAKE2s-256, at about 2^128 work, or of the four reduced words,
which lose less than 2^-29 of a bit together, far above the 100 bits of a term. The
personalisations make the leaf, the node and the plain hash three functions, so that
neither a leaf nor a node is ever a message of another use. The grinding of LogUp
draws its bits from the same transcript and keeps its bits too.

## 5. The prover's passes and the rates of WHIR's rounds

An audit of the prover's time by component (`ZKTFM_PROFILE`, `scripts/prof`) found
four passes outside the sumchecks which ran on one thread or copied their input, and
one parameter of WHIR. The before is the crate at `e57e53a`. The measurements are on
one Rorqual node (EPYC 9654), the runs of a table alternated in one job, with the
binding of Section 2: jobs 26343251 and 26344427, whose outputs are in `~/zktfm-audit`
and `~/zktfm-audit2` on the cluster.

*The passes* (`43091b9`). They change no message of a proof: the digests of
`examples/fingerprint.txt` are reproduced.

- The multiplicities of a lookup instance were counted in atomic counters shared by
  all threads, which contend on the tables of 2 and 4 rows. They are now counted in
  one histogram per task and merged (`logup::instance::multiplicities`);
- the values of the boxes of a stack were computed one after the other, each on a
  copy of its slice. They are computed in parallel on the stack (`pcs::whir`);
- the weights of the sumcheck which batches the claims of a stack were filled claim
  by claim. They are filled in parallel over disjoint runs of nested boxes
  (`sumcheck::batch::weights`);
- the first round of a layer of a fraction tree copied the layer into four tables of
  its halves. It reads the layer in place (`sumcheck::rounds`), and the leaves of the
  sites of a stack are written and evaluated in parallel.

**Table 11: the passes, PhishingWebsites at N = 1024, the default settings. A query
is the median of three runs, block 3 two runs. The proofs are the same bytes.**

| Proof | Measure | `e57e53a` | `43091b9` |
|---|---|---|---|
| query, 16 threads | prover (s) | 4.13 (4.11 to 4.13) | 2.86 (2.84 to 2.89) |
| block 3, 32 threads | prover (s) | 62.8, 63.6 | 48.9, 49.2 |
| | multiplicities (s) | 9.74 | 3.36 |
| | box values (s) | 3.75 | 0.43 |
| | batching sumchecks (s) | 9.18 | 6.68 |
| | range and lookup trees (s) | 22.9 | 15.0 |
| | wall-clock (s) | 89 to 90 | 69 |

*The rates.* `p3-whir` grows `log2` of the inverse rate by `folding − 1` per round,
i.e. by 3 here, so that the domain of each round is half the one before, and the
rounds of an opening together encode and hash about as much as the commitment did.
`WhirParams::rate_step` sets the growth. At 2, the
default since this section, the domain is divided by 4 per round, the later rounds
take more queries each on smaller trees, and every error term keeps its 100 bits.
`WhirParams::describe` states the step, so that the statements bind it and every
digest under WHIR moves (`examples/fingerprint.txt`).

**Table 12: the step of the rates, the same runs under `--limb-bits 22 --policy
reduced` for block 3 (job 26344427). The bound is the union of the terms of one
opening of a stack of 2^24 as `p3-whir` composes it (`security_at_sizes`).**

| Step | Query, prover (s) | Query, proof (B) | Block 3, prover (s) | Block 3, WHIR openings (s) | Block 3, proof (MB) | Bound at 2^24 (bits) |
|---|---|---|---|---|---|---|
| 3 | 2.86 (2.84 to 2.89) | 2,084,846 | 38.3 | 6.24 | 15.65 | 97.58 |
| 2 | 2.60 (2.58 to 2.61) | 2,023,374 | 36.1 | 3.75 | 14.78 | 97.59 |
| 1 | 2.52 (2.49 to 2.54) | 2,010,838 | 34.5 | 3.08 | 14.57 | 97.67 |

We observe that step 2 takes 9% off a query and 6% off a chunk, for proofs 3 to 6%
smaller. The verifier of a query does not move, at 0.19 to 0.21 s. Step 1 gains
about half as much again and is one field of `WhirParams` away; we keep step 2. The composed bound of an
opening is unchanged at the largest stack, 2^24, and lower by at most 0.2 bits on
smaller stacks (98.1 against 98.2 bits at 2^22, 98.2 against 98.4 at 2^20). The
union bound of a whole proof (`security_budget`) is of 96.0 bits for a query, as
before, of 91.6 to 92.0 bits for a block chunk against 91.9 to 92.3, and of 88.3 bits
for the whole one-time phase against 88.5.

The hiding WHIR and the masked proofs left the code between the two changes
(`1ae1beb`): the project no longer needs zero-knowledge, and the randomness `p3-whir`
adds to a hiding encoding does not fit the smaller domains of step 2 on the stacks of
2^13 and 2^14, which step 3 allowed.

## 6. The exponential of the softmax in one wide table

`--policy <base>+wide<w>`, e.g. `reduced+wide26` (`CommitPolicy::wide_exp`), the
default of the one-time phase since Section 7. Past N = 1024 the one-time phase is the softmax of the
item attention, whose pairs grow as N² (59% of block 3 at N = 2048 under limbs of 22
bits). A pair proves `e = T[min(h, 2^16)]` for `d = 2^7 h + ρ ≥ 0`. The graph of
`tabpfn.md` commits `ρ`, the select `σ` of the pairs beyond the table and `e`, looks
`(ι, e, σ)` up in the table of the exponentials, and range-checks `σ · (h − 2^16)`,
in two limbs when the indices of the site pass the limb. A wide site instead looks
`(h, e)` up in a table of the exponential over every index of the site, `T[j]` below
`2^16` and 0 from there on. The lookup shows `h` in `[0, 2^b)` and `e` at once, so
that the select, its product with the index and the range check leave: a pair commits
`ρ` and `e` and makes two lookups, where it committed three to five values and made
three or four. The relation is the same, and so are the logits and `com_KV`.

The table of a site has the bits of its indices, 19 to 26 for the item attention of
the checkpoint, and is public: the verifier evaluates its column, of 2^26 entries at
most. A table larger than its lookups costs more than the select it replaces, so a
site is wide when its pairs are at least a quarter of the rows of its table
(`WideExp::holds`), which the sizes of the statement decide. A query has no such
site up to N = 2048 and keeps its graph.

**Table 13: a block chunk of PhishingWebsites under `--limb-bits 22` and `--policy
reduced`, with and without `+wide26`, at 32 threads (jobs 26402446 and 26405917;
block 8 has the widest indices, 26 bits). Prover (s) / peak (GB) / proof (MB).**

| N | Block | The select | Wide |
|---|---|---|---|
| 1024 | 3 | 35.2 / 54.2 / 14.77 | 28.5 / 46.1 / 12.81 |
| 1024 | 8 | 41.1 / 66.4 / 18.56 | 30.8 / 54.9 / 14.29 |
| 2048 | 3 | 98.2 / 152.8 / 36.56 | 73.8 / 119.6 / 29.28 |
| 2048 | 8 | 116.8 / 201.8 / 51.63 | 77.1 / 124.7 / 30.55 |

**Table 14: the one-time phase at N = 2048 as 12 processes of 32 threads on 6 nodes,
the layout of `scripts/prof/par.sbatch`: the crate at `e57e53a` under its defaults
(job 25751764) and this branch under `--limb-bits 22 --policy reduced+wide26` (job
26405918). Both are accepted by `verify-offline` and give the same `com_KV`.**

| Measure | `e57e53a` | Wide, limbs of 22, reduced quotients |
|---|---|---|
| wall-clock (s) | 284.6 | 119.4 |
| prover of a chunk (s) | 201 to 211 | 73.4 to 76.5 |
| peak of a chunk (GB) | up to 224 | 119 to 125 |
| proofs (MB) | 618.5 | 328.5 |
| verifier (s) | 7.78 | 5.92 |

We observe that the quadratic term of a chunk, fitted on N = 512 to 2048, falls from
about 15.7 s to about 10.4 s per `(N / 1024)²` at 32 threads, after the 39 s or so of
`e57e53a`. At N = 1024 the same settings prove the 12 chunks in 357 s of prover
summed and 77 s of wall-clock time on two nodes (job 26405919): a chunk is then of
32 s of prover in a process of 50 to 76 s, and the pass of phase A, the advice and
the completion of each process are what remain.

## 7. The defaults of each phase

The binary now has one default per phase, which the library keeps as
`Settings::query` and `Settings::one_time`; `Settings::default`, limbs of 20 bits and
every quotient committed, is unchanged, and so are the proofs under it.

- `prove-online`: limbs of 18 bits. A query has few lookups beside the rows of its
  range tables, of which limbs of 20 bits commit 5.1 · 10⁶ multiplicities against
  2.0 · 10⁶ at 18;
- `prove-offline` and `verify-offline`: limbs of 22 bits, the quotients reduced
  through and the wide tables of Section 6, i.e. `--limb-bits 22 --policy
  reduced+wide26`.

`--limb-bits` and `--policy` set them as before, and a verifier must be given the
settings of the prover: a proof under other settings is rejected.

**Table 15: a query against the limbs, row 0 of PhishingWebsites at 16 threads, the
prover in seconds, two runs each (job 26398983).**

| N | 16 bits | 18 bits | 20 bits |
|---|---|---|---|
| 128 | 1.58, 1.60 | 1.53, 1.52 | 1.90, 1.91 |
| 1024 | 2.52, 2.53 | 2.47, 2.52 | 2.55, 2.56 |
| 2048 | 3.14, 3.06 | 3.13, 3.14 | 3.32, 3.32 |

**Table 16: block 3 against the limbs under reduced quotients at 32 threads, the
prover in seconds, one run each (jobs 26398799 and 26402446); the two rows under wide
tables are of their first version, one table of 2^22 rows.**

| N | 18 bits | 20 bits | 22 bits | 24 bits |
|---|---|---|---|---|
| 256 | 8.49 | 8.46 | 7.99 | 8.30 |
| 512 | 18.62 | 18.87 | 16.16 | 16.29 |
| 1024, wide | | 30.24 | 28.57 | |
| 2048, wide | | 77.37 | 73.67 | |

We observe that limbs of 18 bits take a fifth off a query at N = 128 and 2 to 6% at
N = 1024 and 2048. The gain per query is a fixed cost, the rows of the tables, and
the price grows with N, more limbs per pair of the item attention: a line through
N = 128 and 2048 gives 1.4 s + 0.84 ms · N at 18 bits against 1.8 s + 0.74 ms · N at
20, which cross near N = 3900 (an extrapolation; the exports stop at N = 2048). For
the queries of larger training sets `--limb-bits 20` or `22` is then the better
choice. The one-time phase is the other way: limbs of 22 bits win from N = 256 on a
node, while on the laptop at N = 128 a chunk is faster under limbs of 20.

## 8. The one-time phase outside its prover

A process of the one-time phase did more than prove its chunk. It ran the pass of
phase A over the 12 blocks and committed every boundary of the cut for the digest of
the statement, of which a block chunk opens 2 of 11 and a column chunk 4 of 726; its
prover then evaluated again the graph which the completion of the witness had just
evaluated. Under the cut by columns, which memory imposes past N = 4096 or so
(estimate), a chunk of 3.7 s of prover took a process of 28 s.

**Table 17: one process of 32 threads alone on a node, PhishingWebsites at N = 2048
under the defaults of Section 7, before (job 26410132) and with the statement
prepared (job 26417616), in seconds.**

| Stage | Block 3, before | Column (3, 5), before | Block 3, prepared | Column (3, 5), prepared |
|---|---|---|---|---|
| the pass of phase A | 14.4 | 15.5 | | |
| `com_KV` and the boundaries | 0.9 | 7.4 | | |
| advice and completion | 18.3 | 0.8 | | |
| prover | 73.6 | 3.7 | 63.8 | 3.3 |
| the process | 109.7 | 28.4 | 76.6 | 5.2 |
| peak (GB) | 125.3 | 40.1 | 104.7 | 11.1 |

What changed, with every proof the same bytes (the chunk files of both binaries have
the same SHA-256, with and without a prepared statement, and `verify-offline`
accepts each phase below under the statement and the `com_KV` of Section 6):

- `prove-offline --prepare DIR` runs the pass once and writes the statement, i.e.
  every commitment and the digest, the cache and the values of the boundaries.
  `prove-offline --prepared DIR --chunk …` reads it, commits again only what its
  chunks open, and checks those commitments against the statement. A statement
  serves any settings, and one prepared under other parameters or another training
  set is refused;
- the prover takes the values of the graph from the completion of the witness
  (`gkr::complete_values`, `gkr::prove_evaluated`) instead of evaluating it again;
- the multiplicities of a wide table, the masks, the limbs, the advice tensors and
  the commitments of the boundaries are computed in parallel;
- the matrix products of the model sum without overflow checks where the largest
  magnitudes of their operands show that no partial sum can overflow (`fits` in
  `model::ops`): the same integers, in 8.3 to 8.9 s of pass against 14.2 s;
- `--no-verify` leaves the verification to `verify-offline`.

We measure a phase by two numbers, both from the timers of `ZKTFM_PROFILE` and
neither from the file system, whose writes took 3 to 80 s for the same proofs on the
day of these runs: the compute, i.e. the pass, the commitments, the witness and the
prover of every process times its threads, and the latency, from the start to the
last proof in memory on the nodes named.

**Table 18: the one-time phase of PhishingWebsites under the defaults of Section 7.
The cut by blocks is 12 processes of 32 threads, two per node at N = 2048 and six at
N = 1024; the cut by columns is `scripts/setup/column_node.sh`, per node 3 processes
of 32 threads and 16 of 6 (jobs 25751764, 26405918, 26405919, 26417371, 26417372,
26417569, 26417570; the prepared rows are the means of two runs, the others one
run).**

| N, nodes | Code | Cut | Compute (core-hours) | Of which prover | Latency (s) |
|---|---|---|---|---|---|
| 2048, 6 | `e57e53a`, its defaults | blocks | 25.1 | 18.6 | 278 |
| | Section 7 | blocks | 11.0 | 7.4 | 115 |
| | this section, a pass per process | blocks | 8.4 | 6.4 | 87 |
| | this section, prepared | blocks | 8.0 | 6.4 | 88 |
| | this section, prepared | columns | 8.1 | 5.9 | 44 |
| 1024, 2 | Section 7 | blocks | 5.0 | 3.2 | 51 |
| | this section, a pass per process | blocks | 4.0 | 2.8 | 41 |
| | this section, prepared | blocks | 3.4 | 2.8 | 41 |
| | this section, prepared | columns | 3.7 | 3.0 | 53.5 |

We observe that under the cut by blocks the prepared statement saves compute and no
latency: the pass is on the path of every process either way, and the gain there is
the witness evaluated once and the faster pass. Its use is the cut by columns, whose
199 chunks fill the 192 cores of a node where two block chunks use 64: the phase at
N = 2048 is of 44 s on 6 nodes, 13 s of which prepare the statement on each node,
for the compute of the cut by blocks. One block alone on a node takes 20 s, so that
12 nodes would give about 33 s (estimate), near the floor of the statement and the
longest chunk, the part of a block before its item attention, of 19 s. The price is
in the proofs, 751.8 MB against 328.5 MB, and in the verifier, 13.4 s against 5.2 s.
The cut by blocks therefore stays the default of `prove-offline`, and `--cut column`
is for the cases where the latency matters more than the proofs, or where a block
chunk no longer fits a node: it peaks at 105 GB at N = 2048 and grows as N².
At N = 1024 the layout of `column_node.sh`, tuned for N = 2048, loses to the cut by
blocks. Nothing here is measured past N = 2048, where the exports stop; a column
chunk of 11 GB there would be of about 176 GB at N = 8192 (estimate, as N²), which
that layout does not fit.

## Items 1 to 3 together

**Table 8: mimalloc, Keccak-256 and the threads bound to their cores (job 25687341 and
the runs of Table 7).**

| Proof | Measure | Value |
|---|---|---|
| query | prover (s) | 3.76 (3.74 to 3.76) |
| | verifier (s) | 0.217 |
| | proof (MB) | 1.97 |
| | peak (GB) | 5.1 |
| | system time share | 19.6% |
| block 3 | prover (s) | 52.4 (51.9 to 52.5) |
| | verifier (s) | 0.583 |
| | proof (MB) | 17.94 |
| | peak (GB) | 59.2 |
| | system time share | 7.0% |
| phase A | wall-clock (s) | 86.9 (86.8 to 91.9) |
| | prover, sum (s) | 596.5 |
| | verifier (s) | 5.24 |
| | proofs (MB) | 191.4 |
| | peak (GB) | 60.2 per process, 2 nodes |

Under the former hash, we measured each of the other two items alone, not together:
binding alone gives a chunk of 76.2 s (Table 6) and mimalloc alone one of 87.2 s
(Table 5).

## What did not help

- jemalloc: 18% slower than glibc on a chunk, four times the faults (Table 5);
- huge pages, asked of glibc (`glibc.malloc.hugetlb=1`) or of mimalloc: no change;
- mimalloc without purging: fewer faults, more peak, no faster;
- more than 32 threads for a chunk: 64 threads are 4% slower, 96 threads 30% slower,
  with half the CPU time in the kernel (Table 4);
- the 32 threads of a chunk on the 24 cores of one NUMA node: faster than unbound,
  slower than 32 cores of their own (Table 6).

## Left for later

- The remaining system time, 7 to 20% of the CPU time, is rayon's idle threads, and
  15 to 29% of the user time its stealing (Tables 2 and 4). Coarser parallel work, or
  fewer threads per process with more processes, are the next lever; neither is in
  the scope of this note.
- A search for the smallest witness as fast as Plonky3's, over ordered blocks of
  SIMD lanes, to win back the cost of the deterministic grinding.
- BLAKE3 through its batch of lanes, if its crate makes that interface stable; at most
  2 to 5% (estimate, Table 2).

## Reproducing

    # On the login node, from ~/zktfm-speed with the crate at 4e48868 in ~/zktfm-speed-base:
    module load StdEnv/2023 rust && cargo fetch && (cd ~/zktfm-speed-base && cargo fetch)
    sbatch scripts/speed/build.sbatch
    for m in hash alloc pin threads profile strace tune best; do
      sbatch --export=ALL,MODE=$m scripts/speed/single.sbatch
    done
    sbatch --nodes=2 --export=ALL,MODE=par,BIN=new-mimalloc scripts/speed/phase.sbatch
    sbatch --export=ALL,MODE=waves,BIN=new-mimalloc scripts/speed/phase.sbatch
    python3 scripts/speed/summarise.py speed/single-*
    python3 scripts/speed/phases.py speed/phase-*
    sbatch scripts/speed/hashes.sbatch
    sbatch scripts/speed/verify.sbatch

The jemalloc rows were measured under a feature since removed (`tikv-jemallocator`
0.6 as the global allocator, three lines of `src/main.rs`). The scripts build this
tree, whose hash is now BLAKE2s-256; the Keccak-256 build of Table 10 was this tree
under a feature since removed, `blake2s` off.
