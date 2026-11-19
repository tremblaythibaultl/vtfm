# Part 11. Performance architecture and measured costs

This part gives, in brief, how the prover keeps its memory and time in hand, and what
the proofs cost. It assumes the constructions of Parts 6 to 10. It plays the role of DeepProve's Section 5. Every number is taken
from the note named beside it, measured on Rorqual CPU nodes (2 × AMD EPYC 9654, 192
cores, 768 GB) unless said otherwise. The headline numbers are those of
`docs/bench.md`, which measures TACO at `8cbfde9`, on the exports with the column
embeddings drawn on CUDA, and TabPFN v2 at `aca4a28`, and its tables are the reference.
Between the two commits the code changed only in the verifier of TACO's query
statistics (`e72356a`) and by removals (`8ff21b1`); the proofs of TabPFN v2 are the
same, byte for byte, as the fingerprint of `examples/fingerprint.txt` shows.

## 11.1 Where the cost of a proof goes

The one-time phase is dominated by the item attention, whose pairs grow as `N²` per
column and block. Before the wide tables, the softmax of the item attention was 59% of
block 3 at `N = 2048` (`docs/speed.md`, Section 6), and a pair held six tensors of the
graph: the scores, `d`, `h`, the leaves of the product of the maximum, `ρ` and `e`
(`docs/memory.md`, Section 1). The split of the prover of a block chunk of TACO at
`N = 8192`, before the trees of stacks, was 98 s to complete the witness, 82 s to
commit, 211 s for the lookups, 112 s for the zero-checks, products and sweep, and 286 s
for the openings (`docs/scale.md`, Section 2). The trees and the joint openings of Part 8
have since moved the openings from 98% of a chunk's proof to a small share.

A query is dominated by fixed costs: the openings of `com_W` and `com_KV` and the table
sides of its LogUp instances, whose range tables have `2^limb_bits` rows. As such,
limbs of 18 bits take a fifth off a query at `N = 128`, while the one-time phase prefers
limbs of 22 bits from `N = 256` on (`docs/speed.md`, Section 7). The defaults of the
binary follow: `Settings::query` with limbs of 18 bits and every quotient committed,
`Settings::one_time` with limbs of 22 bits, quotients reduced through and wide tables of
up to `2^26` rows (`src/tabpfn.rs:245-275`).

## 11.2 Memory

The prover of `gkr` evaluates every node of a graph and keeps the values until the
proof is done, so that a chunk's memory is its whole witness (`docs/offline.md`, "What
wiring phase A showed"). Four changes, each of which leaves every proof the same bytes,
bring it down (`docs/memory.md`):

1. *Stacks made again at the opening* (Part 8, Section 8.7). A stack of WHIR was held
   five times over: by the adapter, by WHIR's table, by WHIR's layout and stacked
   polynomial, by the Merkle tree with the codeword, and by the values of the nodes.
   The lean commitment keeps the roots alone above `2^26` entries. The peak of block 3
   at `N = 2048` falls from 104.6 to 42.2 GB, and the process is faster, since it no
   longer faults on 66 GB (`docs/memory.md`, Table 2);
2. *Narrow values* (`src/poly/values.rs`). The values of a node are signed integers of
   1, 2 or 4 bytes, the narrowest which holds every entry, or field elements when one
   does not fit, and they are widened where a step reads them. The six tensors of a
   pair hold 21 bytes per pair and head instead of 48, at every `N`, since their widths
   are bounded by the graph rather than by `N`. The advice is narrowed as it is made,
   the attention gathers its heads one at a time, and the mask of a lookup site is
   tested per position rather than held as a table. A block chunk of TACO peaks at 44%
   less memory, 249 GiB rather than 442 at `N = 8192`, so that a node holds two
   (`docs/scale.md`, Table 4);
3. *Fraction trees above their leaves* (Part 7, Section 7.2). The leaves of a stack of a
   LogUp instance are read from the narrow columns when needed, not held in the
   extension. The peak of a block chunk of TACO at `N = 4096` falls by 11 GB, 15%, and
   the lookups are 11% faster (`docs/memory.md`, Table 8);
4. *Trees of stacks* (Part 8, Section 8.5). The commitment hashes the stacks one at a
   time and keeps 32 bytes per row; the opening holds one stack, its codeword and its
   batch table at a time, plus the combination `g`, about 1.1 GB per tree.

The one-time phase is then bound by memory per chunk rather than by cores. A block
chunk of TACO peaks at 11 GiB at `N = 1024`, 62 GiB at `N = 4096` and 200 GiB at
`N = 8192`; a block chunk of TabPFN v2 at 19 to 24 GiB at `N = 2048` (`docs/bench.md`,
Tables 2 and 5). The cut by columns divides the peak of a process by about 2.4 at
`N = 4096`, for proofs 2.07 times larger (`docs/bench.md`, Table 3).

## 11.3 Parallelism

*Within a process.* Every pass is on rayon: the restrictions and folds of the
sumchecks, the leaves and layers of the fraction trees, the multiplicities (one
histogram per task), the box values and batch weights of a stack, the matrix products of
the model, the advice of the attention and the commitments of the boundaries
(`docs/speed.md`, Sections 5 and 8). The hash runs eight lanes at once through
`blake2s_simd`. The binary uses mimalloc. A process uses 32 threads best: 64 threads
gain nothing and 192 threads are about 70% slower on block 3 at `N = 2048`, the time
going to rayon's stealing and idle threads (`docs/memory.md`, Table 3; `docs/speed.md`,
"Left for later"). A query runs at 16 threads.

*Across processes.* The chunks of a cut are independent once the statement is fixed
(Part 9). The phase therefore runs as one process of 32 threads per chunk, packed on as
few nodes as their memory allows, each node preparing the statement on its local disk
first (`--prepare`). `docs/bench.md` packs 6 block chunks of TACO per node at
`N = 4096` (two nodes) and 2 per node at `N = 8192` (six nodes). The latency of a phase is
then that of its preparation plus its longest chunk. The verifier of TACO's one-time
phase verifies its chunks in parallel (`src/tabpfn/taco_offline.rs:1553-1557`).

*Two measures.* The notes measure a phase by its *compute*, i.e. the pass, the
commitments, the witness and the prover of every process times its threads, and its
*latency*, from the start of the first process to the last proof on the local disks
(`docs/speed.md`, Section 8; `docs/bench.md`, introduction). The node-minutes are the
nodes times the latency.

*No GPU.* An offload of the sumchecks and lookups to an H100 through the kernels of
FlashProve was slower than the CPU nodes and was dropped (`docs/gpu.md`).

## 11.4 The measured costs

Table 11.1 is `docs/bench.md`, Table 1: the headline numbers on PhishingWebsites, seed 0,
TACO with one shard at `r = 1%`, every one-time phase cut by blocks and accepted by
`verify-offline`, every query proven and verified at 16 threads.

**Table 11.1: headline numbers, TACO at `8cbfde9` and TabPFN v2 at `aca4a28`
(`docs/bench.md`, Table 1).**

| Model | N | One-time latency | Nodes | Node-minutes | Proofs (binary) | One-time verifier | Query prover | Query proof | Query verifier |
|---|---|---|---|---|---|---|---|---|---|
| TACO | 1024 | 94 s | 1 | 1.6 | 42.9 MB | 0.65 s | 1.58 s | 1.50 MB | 0.17 s |
| TACO | 4096 | 262 s | 2 | 8.7 | 124.0 MB | 0.98 s | 1.56 s | 1.53 MB | 0.18 s |
| TACO | 8192 | 708 s | 6 | 70.8 | 329.4 MB | 1.17 s | 1.61 s | 1.55 MB | 0.18 s |
| TabPFN v2 | 2048 | 86 s | 6 | 8.6 | 51.7 MB | 2.88 s | 3.03 s | 1.67 MB | 0.19 s |

We observe that a TACO query stays at 1.6 s and 1.5 MB at every `N`, its cache
growing from 11 to 82 keys, while the latency of its one-time phase grows by 2.7 to 2.8
times per factor of 4 in pairs, and its node time by 5.6 and 8.1 times. The node time at
`N = 8192` is that of its memory. A TabPFN v2 query is 1.9 times TACO's at `N = 8192`,
since its cache is the whole training set.

Table 11.2 gives the cost of one block chunk, the unit of the one-time phase.

**Table 11.2: one block chunk (`docs/bench.md`, Tables 2 and 5).**

| Model | N | Prover | Peak | Proof |
|---|---|---|---|---|
| TACO compressor | 1024 | 27.0 to 29.9 s | 10.5 to 11.0 GiB | 2.90 to 3.07 MB |
| TACO compressor | 4096 | 177.3 to 197.9 s | 59.2 to 61.8 GiB | 9.77 to 10.02 MB |
| TACO compressor | 8192 | 513.1 to 563.5 s | 196.7 to 201.3 GiB | 27.8 to 28.2 MB |
| TabPFN v2 | 2048 | 55.2 to 59.5 s | 19.3 to 24.0 GiB | |

We observe that a block chunk at `N = 8192` takes 2.9 times the prover of one at
`N = 4096` for 4 times its pairs, and 3.3 times its memory. The other chunks of TACO are
off the path: at `N = 8192` the test rows take 182.8 s and the predictor 41.5 s.

*Smaller pieces.* The preprocessing proof is about 0.6 s, 0.6 MB and 0.7 GB at
`N = 1024` (`docs/m9.md`, Table 5). The setup, `commit-params`, commits `com_W` and makes
its views proof once per checkpoint; under WHIR the views proof was measured at 5.0 s to
prove, 0.09 s to verify and 3.4 MB before the joint openings (`docs/whir.md`, "The
pipeline"). A query from its raw row costs 1.4 to 1.7% more proof than from its model
inputs, with no measurable prover (`docs/bench.md`, Table 4). A batch of 8 TACO queries
costs about 1 s and 0.92 MB per query.

*Against DeepProve.* DeepProve proves GPT-2 (124M parameters) at 174 tokens per minute
on 16 cores, with proofs of 9 to 43 MiB and verifiers of 1.4 to 3.5 s, after a context
generation of 1 to 4 minutes (Tables 1 and 2 of the paper). Our models are of 7 · 10⁶
parameters per network and our query is one row against a committed context, so that
the two do not compare by throughput. Per proof, a TACO query is of 1.5 MB and 0.17 s
to verify, and its prover of 1.6 s is on 16 threads.

In the next part, we follow a query and a one-time phase through the code, call by
call.
