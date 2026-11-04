# Speed: the hash, the kernel time and the parallel chunks

This note takes the first set of cheap speedups. They keep the architecture of
`final.md`: the same protocol, WHIR at the same rate and in the same decoding regime,
the same range checks and the same cut by blocks. They are three:

1. a choice of hash for the Merkle trees of WHIR and for the transcript, Keccak-256
   beside Poseidon2, the default;
2. the cause of the system time of `m8.md` (43 to 49% of the CPU time of phase A), and
   what removes it: a global allocator and the binding of the threads;
3. the 12 block chunks of phase A proven by as many processes, and verified together.

The before is the crate at `4e48868`, re-measured here on the same nodes; no number
below is compared with the older code of `m8.md`. A query is row 0 of
PhishingWebsites at N = 1024 (F = 30) at 16 threads, a chunk is block 3 of its cut by
blocks at 32 threads, and the whole phase is its 12 block chunks. The measurements
predate the proven clamps (`clamps.md`), which were merged after them.

The code is `src/hash.rs` for the hash of the trees, `src/sumcheck/transcript.rs` for
the transcript, `WhirParams::hash` and `Pcs::transcript` in `src/pcs/`, the option
`--hash` and the commands of item 3 in `src/main.rs`, and `examples/hashes.rs` for the
hashes alone. The cluster scripts are in `scripts/speed/`: `build.sbatch` builds the
binaries, `single.sbatch` runs the single proofs under one `MODE` each, `phase.sbatch`
the whole phase, `summarise.py` and `phases.py` print the medians and ranges below.
The outputs are in `results/speed/`: `single.csv`, one row per process and the median
and range of each variant, `phases.csv`, one row per run of the whole phase, and
`raw.tar.xz`, the printouts, the reports of GNU time, `perf` and `strace`.

## The runs

Every cluster number comes from Rorqual CPU nodes, two AMD EPYC 9654 of 96 cores each
in 8 NUMA nodes of 24 cores, 768 GB, transparent huge pages `always` with defrag on
`madvise`, glibc 2.37, under `rrg-ebrahimi_cpu`, on 2026-11-04. Each measured process
ran under GNU time on a node of its own (`--exclusive`), with `RAYON_NUM_THREADS` set
and the exports staged to node-local disk; the binaries were built on the node type
with `-C target-cpu=native`:

- `base`, the crate at `4e48868`;
- `new`, this tree under the system allocator (`--no-default-features`), and
  `new-mimalloc`, this tree under mimalloc, the new default;
- `hashes`, `examples/hashes.rs`.

The jobs are 25683057 (build, fingerprint, hash benchmark); 25683058 (hash),
25683059 (allocators), 25683060 (binding), 25683061 (threads), 25683062 and 25687342
(profiles), 25687339 (mimalloc with Keccak), 25687340 (`strace`), 25687341 (mimalloc's
options, and the three items together) and 25688730 (an A/B of the baseline), each
variant three times, six in the A/B; and 25683063 to 25683071 and 25686902 to
25686907, the whole phase, three runs of each way. Every proof verified. "Prover" is the binary's prover time, without the
setup; "peak" is GNU time's maximum resident set; "sys" is GNU time's system time,
summed over the threads. The tables give the median and, in brackets, the range of the
runs.

The default fingerprint is unchanged: the 16 lines of `examples/fingerprint.txt` on
the laptop with `--features test-hooks`, and the first 10 on a node.

## 1. The hash

`ProofHash` (`src/hash.rs`) is Poseidon2 or Keccak. It is a field of `WhirParams`,
which `describe` names when it is not Poseidon2, so that the label of `com_W`, of
`com_X` and `com_KV` through it, and every statement bind it while the default
statements stay those of `4e48868`. Every prover and verifier seeds its transcript
from the commitment (`Pcs::transcript`): the chunks, the preprocessing, the views and
widths proofs of `com_W`, the queries and ensembles, the plan walk of a masked proof,
and the transcripts WHIR commits on. The hiding WHIR builds its trees from the same
parameters. `--hash keccak` is a global option of the binary; the trivial commitment
refuses it. Under `--features test-hooks`, `ZKTFM_HASH=keccak` runs the test suite
under Keccak, as `ZKTFM_ZK=1` runs it masked.

Under Keccak a Merkle digest is still four Goldilocks elements: the 32 bytes of the
hash read as four little-endian words, each reduced modulo p, which loses less than
2^-31 of a bit per word. The commitments, the openings and the transcript's
observation of a root keep their types and sizes. A leaf is hashed after a byte 0 and
a node after a byte 1. A packed row, 8 rows at once on AVX-512, goes to
`Keccak256Hash::hash_many` of `p3-keccak`, which runs the 8 messages on the 8 lanes of
its AVX-512 permutation. The transcript is Plonky3's `SerializingChallenger64` over a
Keccak-256 hash chain, whose grinding is batched the same way.

**Table 1: the hashes alone on a node (`examples/hashes.rs`, job 25687339, and
25683057 for the grinding at 32 threads), in ns per message, per row or per round,
and ms per grinding.**

| Work | Threads | Poseidon2 | Keccak-256 | BLAKE3, batch | BLAKE3, one by one |
|---|---|---|---|---|---|
| a leaf of 16 elements (128 B) | 1 | 1,159 | 91 | 18.1 | 149 |
| a node (64 B) | 1 | 299 | 68 | 9.4 | 63 |
| Merkle tree of 2^20 rows of 16 | 1 | 1,485 | 175 | | |
| | 16 | 105 | 19.8 | | |
| | 32 | 59.0 | 13.3 | | |
| Merkle tree of 2^20 rows of 32 | 1 | 2,642 | 262 | | |
| | 32 | 93.2 | 16.3 | | |
| a sumcheck round of the transcript | 1 | 1,990 | 741 | | |
| grinding of 16 bits | 1 | 33.0 | 2.60 | | |
| | 32 | 1.94 | 0.15 | | |

Poseidon2 and Keccak are hashed in lanes of 8 rows; "BLAKE3, batch" is the crate's
own 16 lanes on AVX-512, `blake3::platform::Platform::hash_many`, which the crate marks
"undocumented and unstable, for benchmarks only"; "one by one" is `blake3::hash`.

We observe that a Keccak-256 tree costs an eighth to a tenth of a Poseidon2 tree on
one thread and a quarter to a sixth of it at 32 threads. BLAKE3 through its batch is faster still, 5 to
7 times Keccak per message, but only through that unstable interface; one message at a
time it is slower than Keccak's batch.

**Table 2: the profile of the user time, `perf record` of the whole process at 499 Hz
(job 25683062 for the baseline, 25687342 for mimalloc and Keccak). `perf` samples user
space only on these nodes (`cycles:u`).**

| Share of the user cycles | Query, baseline | Chunk, baseline | Query, Keccak | Chunk, Keccak |
|---|---|---|---|---|
| Poseidon2, all of it | 42.4% | 22.4% | 0 | 0 |
| of which of width 16: the transcript and its grinding | 0.5% | 0.2% | 0 | 0 |
| Keccak-256 (`p3_keccak::avx512::hash_many`) | 0 | 0 | 5.5% | 2.1% |
| rayon: stealing, the epoch, idle threads | 18.4% | 12.2% | 29.4% | 14.6% |
| the DFT | 4.5% | 3.8% | 7.6% | 6.0% |

"Keccak" is `new-mimalloc --hash keccak`. The query's process includes its setup,
`com_W` and `com_KV`, which is mostly hashing. We observe that Poseidon2 is a fifth of a chunk's user time and two fifths of
a query's process, almost all of it in the trees: the transcript is below 1%. Under
Keccak the trees are 2 to 6%.

**Table 3: the hash, the baseline and this tree under the system allocator, unpinned,
three runs each (job 25683058).**

| Proof | Binary | Prover (s) | Verifier (s) | Proof (MB) | Peak (GB) | User (s) | Sys (s) |
|---|---|---|---|---|---|---|---|
| query | `base` | 8.86 (8.85 to 8.95) | 0.393 | 1.97 | 4.8 | 74.8 | 23.7 |
| | `new`, Poseidon2 | 9.56 (8.73 to 9.72) | 0.394 | 1.97 | 4.8 | 81.2 | 24.6 |
| | `new`, Keccak | 7.90 (7.50 to 7.93) | 0.224 | 1.97 | 4.9 | 50.5 | 24.0 |
| block 3 | `base` | 102.4 (102.2 to 102.6) | 0.804 | 17.94 | 58.1 | 1,767 | 300 |
| | `new`, Poseidon2 | 102.4 (101.7 to 102.6) | 0.808 | 17.94 | 58.1 | 1,726 | 303 |
| | `new`, Keccak | 90.4 (89.5 to 90.4) | 0.497 | 17.94 | 58.1 | 1,379 | 304 |

The default of this tree is the baseline's: in an A/B of six alternated runs on one
node (job 25688730), the query took 9.55 s (9.23 to 9.68) under `base` and 9.33 s
(9.10 to 9.64) under `new`, and pinned to 16 cores 6.20 s (6.15 to 6.24) and 6.19 s
(6.13 to 6.21). The query's prover varies by about 8% from node to node (8.9 s on the
node of Table 3, 9.5 s on that of the A/B), so that only runs on one node are compared.

We observe that Keccak takes 12% off a chunk and 11% off a query against the
baseline (17% against this tree under Poseidon2 on the same node), a fifth to a third
of their user time, and that the proofs keep their size: a Keccak digest is 32
bytes like a Poseidon2 one. The verifier is 38 to 43% faster, its Merkle paths being
hashed again. The system time does not move; Section 2 is about it.

*The choice.* Keccak-256, for three reasons. It is the faster of the two batched
hashes Plonky3 offers in a stable interface, 8.5 to 10 times Poseidon2 on one thread
for a tree. BLAKE3 would be faster per message only through an interface its crate calls
unstable, and the trees it would speed up are now 2 to 6% of the user time (Table 2):
were BLAKE3's trees free, a chunk would gain at most 2% and a query 5% (estimate, from
the shares of Table 2). And Keccak-256 is already the hash of the crate's digests
(`gkr::proof`, `setup`, `offline`) and of the trivial commitment. Poseidon2 stays the
default, as asked; we recommend Keccak for every proof that is not recursed into,
i.e. all of them.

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
baseline. Table 2 adds that 12 to 29% of the user time is rayon's stealing and idle
spinning. Allocator contention is not a cause: mimalloc spends 0.4 to 0.8% of the
user cycles. Neither is rayon oversubscription: the process has the one pool, of
`RAYON_NUM_THREADS` threads, which p3 shares.

**Table 5: the allocators, this tree under Poseidon2, unpinned, three runs each (jobs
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

**Table 6: the binding of the threads, `new` under the system allocator and Poseidon2,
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
separate processes, are the same bytes at one thread (`sha256`, under Poseidon2 and
under Keccak, on the laptop), and `verify-offline` accepts the 12 files and refuses 11
of them. At more than one thread, no two runs give the same bytes, one process or
twelve, under the baseline too: Plonky3's proof-of-work search (`grind`) returns
whichever witness a thread finds first, which then changes every later challenge of
the opening. That is why the fingerprint runs on one thread. Since then, the
transcript grinds for the smallest witness (`sumcheck::grind`), and a chunk is the
same bytes at 1 and 8 threads under either hash; the timings of this note were taken
before that change, whose search costs about twice Plonky3's under Poseidon2 (some 4%
of a proof on the laptop) and more under Keccak. All 12 parallel runs of
PhishingWebsites below committed the same `com_KV` as the others of their hash,
the statement being deterministic, and verified.

**Table 7: the whole one-time phase, PhishingWebsites at N = 1024 cut by blocks,
three runs each. The wall-clock time is that of the proving, every process's setup
included, from the first start to the last end; the prover is the sum over the 12
chunks, then the longest chunk.**

| Way | Binary | Wall-clock (s) | Prover, sum (s) | Longest chunk (s) | Verifier (s) | Proofs (MB) | Peak (GB) |
|---|---|---|---|---|---|---|---|
| one process, 32 threads | `base` | 1,343.7 (1,333.9 to 1,343.7) | 1,128.8 (1,120.2 to 1,128.9) | 124.5 | 8.69 | 191.4 | 59.3 |
| 12 processes of 32 threads on 2 nodes | `new` | 122.1 (117.1 to 128.6) | 859.8 (855.6 to 859.9) | 94.6 | 8.87 | 191.4 | 59.0 per process |
| 12 processes on 1 node, 6 at a time | `new` | 228.9 (224.2 to 258.5) | 854.4 (848.8 to 855.9) | 90.1 | 8.87 | 191.4 | 59.0 per process |
| 12 processes of 32 threads on 2 nodes | `new-mimalloc`, Keccak | 86.9 (86.8 to 91.9) | 596.5 (590.6 to 600.7) | 57.4 | 5.24 | 191.4 | 60.2 per process |
| 12 processes on 1 node, 6 at a time | `new-mimalloc`, Keccak | 175.6 (168.0 to 188.6) | 596.8 (595.2 to 596.8) | 57.0 | 5.25 | 191.4 | 60.1 per process |

The verifier of the parallel runs is `verify-offline` on the 12 files, after reading
them (1.1 to 3.0 s) and remaking `com_W` and `com_X` (0.4 to 0.8 s), which the table
leaves out; that of the sequential run is the sum of the in-process verifications.
The 6 processes of a node hold at most 356 GB of the 768 together (the sum of the 6
largest peaks, an upper bound, the processes overlapping); 12 on one node would hold
about 720 GB (estimate, twice that), which we did not try.

We observe that the 12 processes on two nodes prove the phase in 2.0 minutes against
22.4 minutes in one process, and in 1.4 minutes with Keccak and mimalloc: 15 times
faster in wall-clock time. The `m8.md` estimate of 2.5 minutes holds. Each process
pays its own setup, the pass of phase A and the commitments, 8 to 12 s, and the
witness of its chunk, about 16 s (the advice and the limbs, outside the prover time),
which makes the wall-clock time 27 to 30 s more than the longest chunk's prover. The sum of the
provers falls by a quarter without changing the binary's code: `srun` binds each
process to its 32 cores (Table 6). On one node, two waves of 6 take 1.9 to 2.0 times
two nodes.

## Before and after

**Table 8: before, the baseline at `4e48868` unpinned as `m8.md` ran it; after, mimalloc,
Keccak-256 and the threads bound to their cores (jobs 25683058, 25687341 and the runs
of Table 7).**

| Proof | Measure | Before | After | Ratio |
|---|---|---|---|---|
| query | prover (s) | 8.86 (8.85 to 8.95) | 3.76 (3.74 to 3.76) | 2.36 |
| | verifier (s) | 0.393 | 0.217 | 1.81 |
| | proof (MB) | 1.97 | 1.97 | 1 |
| | peak (GB) | 4.8 | 5.1 | 0.94 |
| | system time share | 23.9% | 19.6% | |
| block 3 | prover (s) | 102.4 (102.2 to 102.6) | 52.4 (51.9 to 52.5) | 1.95 |
| | verifier (s) | 0.804 | 0.583 | 1.38 |
| | proof (MB) | 17.94 | 17.94 | 1 |
| | peak (GB) | 58.1 | 59.2 | 0.98 |
| | system time share | 14.5% | 7.0% | |
| phase A | wall-clock (s) | 1,343.7 (1,333.9 to 1,343.7) | 86.9 (86.8 to 91.9) | 15.5 |
| | prover, sum (s) | 1,128.8 | 596.5 | 1.89 |
| | verifier (s) | 8.69 | 5.24 | 1.66 |
| | proofs (MB) | 191.4 | 191.4 | 1 |
| | peak (GB) | 59.3 | 60.2 per process, 2 nodes | |

Under the default hash, Poseidon2, we measured each of the other two items alone, not
together: binding alone gives a chunk of 76.2 s (Table 6) and mimalloc alone one of
87.2 s (Table 5).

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
  12 to 29% of the user time its stealing (Tables 2 and 4). Coarser parallel work, or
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
    for m in hash alloc pin threads profile strace tune best ab; do
      sbatch --export=ALL,MODE=$m scripts/speed/single.sbatch
    done
    sbatch --export=ALL,MODE=seq,BIN=base scripts/speed/phase.sbatch
    sbatch --nodes=2 --export=ALL,MODE=par,BIN=new scripts/speed/phase.sbatch
    sbatch --nodes=2 --export=ALL,MODE=par,BIN=new-mimalloc,OPTS=--hash=keccak scripts/speed/phase.sbatch
    sbatch --export=ALL,MODE=waves,BIN=new-mimalloc,OPTS=--hash=keccak scripts/speed/phase.sbatch
    python3 scripts/speed/summarise.py speed/single-*
    python3 scripts/speed/phases.py speed/phase-*

The jemalloc rows were measured under a feature since removed (`tikv-jemallocator`
0.6 as the global allocator, three lines of `src/main.rs`).
