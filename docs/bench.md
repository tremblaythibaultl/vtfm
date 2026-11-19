# Benchmarks: TACO at 8cbfde9, TabPFN v2 at aca4a28

This note measures the headline benchmarks of the project. TACO is measured at commit
`8cbfde9` on `main`, on the model with the column embeddings drawn on CUDA, i.e. the
exports of `exports/taco_cuda`. Its binary was built by job 27176567
(`scripts/setup/build.sbatch`) from `git archive 8cbfde9` in `~/zktfm-cuda` on Rorqual,
with no change to the sources and with `scripts/scale/online.sbatch` and
`scripts/scale/verify.sbatch` of the working tree. TabPFN v2 is measured at `aca4a28`,
with the binary of job 26963524 from `git archive aca4a28` in `~/zktfm-freeze`. Its
numbers are those of the earlier version of this note, unchanged.

*Why the TACO numbers changed.* TACO's checkpoint was trained with the column
embeddings which its seeded generator draws on a GPU. On a CPU the same seed draws
other values, i.e. another model (`scripts/taco_reference.py` and
`scripts/export_taco.py` of `../quantization_experiments`). The exports of
`exports/taco` held the CPU draws, and every TACO number of this note before
2026-11-18 was measured on them, at `aca4a28`. As such, those numbers are of proofs of
a model which is not the checkpoint's, and they are superseded. Section 6 keeps them
beside the new ones. The new parameter files differ from the old in the embeddings, in
9 of the 273 clamp widths of the compressor's file, in two clamps and one more site
under O3 (7 against 6) of the predictor's, and in one metadata key.

The runs are on Rorqual CPU nodes (2 × AMD EPYC 9654, 192 cores, 768 GB) on
PhishingWebsites, seed 0. TACO runs one shard (N ≤ `N_max`, r = 1%) under the default
settings, the compressor cut by blocks and the statement prepared once per node
(`--prepare`). TabPFN v2 runs under the defaults of each phase (`speed.md`, Section 7):
`--limb-bits 22 --policy reduced+wide26` for the one-time phase and limbs of 18 bits
for a query. Section 1 gives the headline numbers, Section 2 TACO's one-time phase cut
by blocks, Section 3 the cut by columns, Section 4 TACO's queries, Section 5 TabPFN v2,
Section 6 the differences from the earlier numbers and Section 7 the verifiers: what
they time, on several threads and on one, and what they take as given. Every one-time
phase below is accepted by `verify-offline`, and every query is proven and verified, a
query of TACO against the `com_KV` which `verify-offline` returned for its phase. The
outputs of TACO are in `~/zktfm-cuda/runs/` on Rorqual, those of TabPFN v2 and of the
superseded runs in `~/zktfm-freeze/runs/`.

We measure a one-time phase as `scale.md` does. Its latency runs from the start of the
first process, i.e. the preparation of the statement, to the last proof on the local
disks of the nodes. Its node-minutes are the nodes times the latency. The staging of
the exports (under 2 s) and the copy of the proofs to the shared file system (12 to
28 s) are left out. Peaks are those of GNU time for a process of one chunk, and the
largest resident memory sampled every 2 s otherwise, in GiB.

## 1. Summary

**Table 1: the headline numbers per N. The one-time phase is cut by blocks and its
verifier runs on 32 threads; a query is one test row from the model inputs at 16
threads. The verifiers and the queries are medians of three runs. Proofs are binary,
then JSON.**

| Model | N | One-time latency | Nodes | Node-minutes | Proofs | One-time verifier | Query prover | Query proof | Query verifier |
|---|---|---|---|---|---|---|---|---|---|
| TACO | 1024 | 94 s | 1 | 1.6 | 42.9 MB / 0.16 GB | 0.65 s | 1.58 s | 1.50 MB | 0.17 s |
| TACO | 2048 | 101 s | 2 | 3.4 | 62.0 MB / 0.21 GB | 0.74 s | 1.60 s | 1.51 MB | 0.17 s |
| TACO | 4096 | 262 s | 2 | 8.7 | 124.0 MB / 0.37 GB | 0.98 s | 1.56 s | 1.53 MB | 0.18 s |
| TACO | 8192 | 708 s | 6 | 70.8 | 329.4 MB / 0.90 GB | 1.17 s | 1.61 s | 1.55 MB | 0.18 s |
| TabPFN v2 | 2048 | 86 s | 6 | 8.6 | 51.7 MB / 0.15 GB | 2.88 s | 3.03 s | 1.67 MB | 0.19 s |

We observe that the latency of TACO's one-time phase grows by 2.8 times from N = 1024
to 4096 and by 2.7 times from 4096 to 8192, and its node time by 5.6 and 8.1 times,
while a query stays at 1.56 to 1.61 s and 1.5 MB at every N. N = 2048 is barely slower
than N = 1024, 101 s against 94 s, since it runs one chunk per process on two nodes
where N = 1024 runs two or three per process on one; its node time is 2.1 times that
of N = 1024. The verifier of the one-time phase stays near one second on 32 threads
and takes 3.5 to 8.3 s on one (Section 7). The verifier of a query takes 0.17 to
0.19 s on any number of threads. The node time of N = 8192 is that of its memory: a
block chunk peaks at about 200 GiB, so that a node holds two. TabPFN v2 at N = 2048
costs about as much node time as TACO at N = 4096 on its six nodes. Its queries are
1.5 to 1.9 times slower than TACO's, since its context is the whole training set and
not the compressed rows of TACO.

## 2. TACO's one-time phase, cut by blocks

A phase has 14 chunks: the 12 blocks of the compressor, the test rows and the
predictor. The last block of the compressor is light (8 to 39 s of prover), so that 11
block chunks set the layout. We chose the layouts as follows:

1. N = 1024, one node: 6 processes of 32 threads, each proving two or three chunks in
   turn (`MAP="0,1 2,3 4,5 6,7,13 8,9,11 10,12"`). A block chunk peaks at 11 GiB;
2. N = 2048, two nodes, the layout of N = 4096 below. A block chunk peaks at 22 GiB,
   so that one node would hold the phase at two chunks per process, for about twice
   the latency (estimate);
3. N = 4096, two nodes: 6 processes of 32 threads per node, three per socket, one
   block chunk each, the twelfth process proving the test rows, the last block and the
   predictor in turn. A block chunk now peaks at 62 GiB, so that six take 371 GiB of a
   node. Two nodes are the fewest that fit 11 heavy chunks at one per process, and the
   last process ends well before the blocks, in about 123 s against up to 227 s. The layout of
   `scale.md`, 4 nodes of three block chunks, would double the node time;
4. N = 8192, six nodes: two block chunks per node, one per socket, the test rows and
   the predictor beside them on the sixth, as job 26929301. A block chunk peaks at
   about 200 GiB, so that three on a node would pass 600 GiB, and 11 heavy chunks at
   two per node need six nodes.

The exports at N = 2048, 4096 and 8192 are new. Job 27176404 made the records of TACO's
float classifier on a GPU (`cluster/taco_reference_gpu.sbatch` of
`../quantization_experiments`, into `results/taco_reference_cuda_scale`), in under a
minute. Jobs 27176405, 27177602 and 27176407 made the exports
(`cluster/taco_scale_export_cuda.sbatch`) in 13, 33 and 78 min on 32 cores, against the
calibration of `results/taco_calibration_cuda`, made at N ≤ 1024 and `N_max` = 4096 and
taken as it is at every N, as the export at N = 8192 of `exports/taco` did. Each export
asserts that its logits are those of the integer pipeline. Their SHA-256 are
`2606dcb3…e46297` (`run_PhishingWebsites_s0_N2048_r1_m4096`), `feaec997…21a38d`
(`N4096_r1_m4096`) and `8c5d97db…7bfe8c` (`N8192_r1_m8192`). The export at N = 4096
read the record of `results/taco_reference_cuda`, which equals the new one array for
array.

**Table 2: TACO's one-time phase cut by blocks under `--prepare` (jobs 27176570,
27210973, 27177604 and 27210974). The block chunk is over the 11 heavy blocks.
`verify-offline` is the one run of the phase's job, on 32 threads of one node; Table 8
gives three runs of it.**

| N | Nodes, processes | Statement | Latency | Node-minutes | Block chunk: prover, peak, proof | Proofs, binary / JSON | `verify-offline` |
|---|---|---|---|---|---|---|---|
| 1024 | 1, 6 × 32 threads | 13.4 s, 7.4 GiB | 94.2 s | 1.6 | 27.0 to 29.9 s, 10.5 to 11.0 GiB, 2.90 to 3.07 MB | 42.9 MB / 0.16 GB | 0.29 s to read, 0.64 s |
| 2048 | 2, 12 × 32 threads | 19.9 s, 10.8 GiB | 100.9 s | 3.4 | 61.3 to 67.2 s, 21.4 to 22.2 GiB, 4.49 to 4.73 MB | 62.0 MB / 0.21 GB | 0.36 s to read, 0.74 s |
| 4096 | 2, 12 × 32 threads | 32.7 s, 17.4 GiB | 261.6 s | 8.7 | 177.3 to 197.9 s, 59.2 to 61.8 GiB, 9.77 to 10.02 MB | 124.0 MB / 0.37 GB | 0.66 s to read, 1.01 s |
| 8192 | 6, 14 × 32 threads | 73.5 s, 24.9 GiB | 707.7 s | 70.8 | 513.1 to 563.5 s, 196.7 to 201.3 GiB, 27.8 to 28.2 MB | 329.4 MB / 0.90 GB | 1.31 s to read, 1.18 s |

We observe that a block chunk at N = 8192 takes 2.9 times the prover of one at
N = 4096 for 4 times its pairs, and 3.3 times its memory. The proofs grow by 2.7
times, those of a block chunk by 2.8 times. More precisely, the test rows take 182.8 s
and 38.9 GiB at N = 8192, against 54.8 s at N = 4096, and the predictor 41.5 s, so that
neither is on the path of the phase. The statement is prepared in 12 to 72 s per node
and is of 0.47, 0.94, 1.89 and 3.77 GB on the local disk. Every process of every layout
finished; none ran out of memory.

`verify-offline` returns the `com_KV` which the queries trust, and the `com_S_0` which
the raw queries trust. The `com_KV` are:

1. N = 1024: `fe4f0589e8bc0d7cc8661a187269bca032192731ffcaa06e695fc48772dd938c`;
2. N = 2048: `87728418856681fb91d39e3ab86f07abf50744a5b25d824d81ef0935f6e35abb`;
3. N = 4096: `2fd975e43983104f908ee512537c960102b4a4433dffb8e88acd01c3c281d709`;
4. N = 8192: `79905e44a8151870015705745ebe6285c2e0af4ba0fb8ea4715ef3985d2c9437`.

Each is the digest of the commitment to the predictor's cache of its export:
`prove-online --trust-com-kv` commits the exported cache again and refuses another
digest (Section 4). None is a digest of the earlier version of this note, since the
model changed.

## 3. TACO's one-time phase, cut by columns

The cut by columns at N = 4096 ran as job 26946851 did (`scale.md`, Section 7): 201
chunks over 24 processes of 32 threads on 4 nodes, spread by `scripts/scale/balance.sh`
under its default weights, against the statement prepared on each node.

**Table 3: the two cuts at N = 4096 (jobs 27177604 and 27210976). The largest peak is
that of a process, which proves 1 to 9 chunks in turn.**

| Cut | Nodes | Latency | Node-minutes | Largest peak | Proofs, binary / JSON | Prover, summed | `verify-offline` |
|---|---|---|---|---|---|---|---|
| blocks | 2 | 261.6 s | 8.7 | 61.8 GiB | 124.0 MB / 0.37 GB | 2,197 s | 0.66 s to read, 1.01 s |
| columns | 4 | 227.0 s | 15.1 | 26.1 GiB | 256.7 MB / 1.11 GB | 2,651 s | 1.84 s to read, 1.23 s |

We observe that the proofs of the cut by columns are 2.07 times those of the cut by
blocks, which fills the ratio `scale.md`, Section 7 estimated at about 2.1. The cut by
columns uses 42% of the memory per process and 21% more prover, and returns the same
`com_KV`. Its latency is 13% below the cut by blocks, for 1.7 times its node time,
since the cut by blocks packs two nodes. The parts of a block before and after its
item attention take 25.9 to 29.6 s and 21.6 to 23.0 s of prover, a column 10.1 to
12.2 s, and the statement is prepared in 42 s at 68.7 GiB per node.

The latency is set by one process. `balance.sh` weighs the test rows at 20 s, while
they take 51.6 s of prover, and it placed them with the predictor and 7 column chunks
in the last process, which took 183 s against at most 140 s for the 23 others. The
other processes end at about 182 s from the start (estimate, the statement plus their
wall time), the latency of job 26946851. As such, the 227 s is of the default weights,
not of the prover.

## 4. TACO's queries

`prove-online --taco --trust-com-kv` proves one test row, or a batch of 8, against the
`com_KV` which `verify-offline` returned in Section 2, from the model inputs and from
the raw row (`--raw`), on 16 and 32 cores of one socket bound with local memory, three
runs each (`scripts/scale/online.sbatch`). A raw row is also verified against the
`com_S_0` which `verify-offline` returned (`--trust-com-s`). The four sizes ran in one
job, 27210975, which then ran every query again on one thread (Section 7). Each of its
144 runs exited with its proof verified, after the check that the cache commits to the
`com_KV` of its phase.

**Table 4: a query and a batch of 8 at 16 threads, median and range of three runs,
from the model inputs; "raw" is from the raw row. The process of one row takes 1.4 to
1.7 s more than its prover: the loading, `com_W` and the verifier.**

| N | `K_tot` | Rows | Prover | Verifier | Proof | Peak |
|---|---|---|---|---|---|---|
| 1024 | 11 | 1 | 1.58 s (1.52 to 1.63) | 0.17 s | 1.50 MB | 3.65 GiB |
| | | 1, raw | 1.57 s (1.56 to 1.58) | 0.17 s | 1.52 MB | 3.65 GiB |
| | | 8 | 7.10 s (7.08 to 7.13) | 1.08 s | 7.13 MB | 4.77 GiB |
| 2048 | 21 | 1 | 1.60 s (1.59 to 1.61) | 0.17 s | 1.51 MB | 3.66 GiB |
| | | 1, raw | 1.59 s (1.57 to 1.61) | 0.17 s | 1.53 MB | 3.65 GiB |
| | | 8 | 7.23 s (7.21 to 7.25) | 1.09 s | 7.21 MB | 4.83 GiB |
| 4096 | 41 | 1 | 1.56 s (1.56 to 1.56) | 0.18 s | 1.53 MB | 3.73 GiB |
| | | 1, raw | 1.55 s (1.54 to 1.55) | 0.18 s | 1.55 MB | 3.73 GiB |
| | | 8 | 7.64 s (7.61 to 7.69) | 1.10 s | 7.29 MB | 4.79 GiB |
| 8192 | 82 | 1 | 1.61 s (1.60 to 1.62) | 0.18 s | 1.55 MB | 3.85 GiB |
| | | 1, raw | 1.62 s (1.60 to 1.63) | 0.18 s | 1.58 MB | 3.85 GiB |
| | | 8 | 8.12 s (8.05 to 8.21) | 1.11 s | 7.39 MB | 5.03 GiB |

We observe that a query costs the same at every N, within 4%, its context growing
from 11 to 82 rows. The raw row adds 1.4 to 1.7% of proof and no prover we could
measure. A batch of 8 at N = 4096 costs 0.95 s and 0.91 MB per query, and at N = 8192
1.02 s and 0.92 MB. At 32 threads every run is 2 to 9% slower, as in `scale.md`. On one
thread the prover of a query takes 5.1 to 5.5 s and that of a batch of 8 takes 23.5 to
26.9 s, i.e. 3.2 to 3.4 times the 16 threads. Table 9 gives the verifier of these
queries to the millisecond.

## 5. TabPFN v2

The numbers of this section are those of `aca4a28`, measured on 2026-11-16. The
correction of the column embeddings concerns TACO's checkpoint alone, so that we did
not run TabPFN v2 again.

The one-time phase of TabPFN v2 at N = 2048 ran as in `speed.md`, Table 18: 12
processes of 32 threads, one block chunk each, two per node on 6 nodes, against the
statement prepared on each node (`scripts/setup/phase.sbatch`, `MODES=prepared`). Its
queries ran in job 26963622, row 0 at 16 threads bound to cores 0-15 with
local memory, three runs each (`scripts/prof/query.sbatch`). We kept every item: the
whole campaign stayed within budget, so that the query at N = 512 was not dropped.

**Table 5: TabPFN v2's one-time phase at N = 2048 cut by blocks (job 26963621).**

| Measure | Value |
|---|---|
| statement, per node | 9.7 to 10.9 s, 9.3 to 9.7 GiB |
| latency | 86.0 s, of which 13.0 s for the statement |
| node-minutes | 8.6 |
| block chunk: prover, peak | 55.2 to 59.5 s, 19.3 to 24.0 GiB (the last block 4.8 s) |
| prover, summed | 638 s, i.e. 5.7 core-hours |
| proofs, binary / JSON | 51.7 MB / 0.15 GB |
| `verify-offline` | 0.51 s to read, 2.88 s |
| `com_KV` | `c7a5527738056e20acb8755472abbcb6854243ac1fc1b5d38cda9eb7c8b62cfc` |

We observe that a block chunk of TabPFN v2 at N = 2048 takes 57 s and 20 GiB, so that
its one-time phase is bound by its longest chunk on six nodes, as in `speed.md`. Its
verifier takes 2.9 s against 1.0 s for TACO at N = 4096, for proofs of 51.7 MB.

**Table 6: a query of TabPFN v2, row 0 at 16 threads, median and range of three runs
(job 26963622).**

| N | Prover | Verifier | Proof | Peak |
|---|---|---|---|---|
| 512 | 1.95 s (1.95 to 1.96) | 0.19 s | 1.58 MB | 3.6 GiB |
| 1024 | 2.45 s (2.44 to 2.47) | 0.18 s | 1.62 MB | 4.2 GiB |
| 2048 | 3.03 s (3.02 to 3.04) | 0.19 s | 1.67 MB | 4.9 GiB |

We observe that a query of TabPFN v2 grows by about 0.55 s per doubling of N, its
cache being the whole training set, while its proof grows by under 3% per doubling and
its verifier not at all. At N = 2048 it is 1.9 times TACO's query at N = 8192.

## 6. Against the earlier numbers

In this section we first compare TACO with the superseded numbers of this note, then
every number with the notes before it.

**Table 7: TACO on the model with the CUDA draws (`exports/taco_cuda`, `8cbfde9`)
against the superseded numbers (`exports/taco`, `aca4a28`), new then old.
`verify-offline` is the one run of the phase's job.**

| N | Latency | Proofs, binary | Block chunk, peak | `verify-offline`, 32 threads | Query, prover | Query, proof | Batch of 8, prover |
|---|---|---|---|---|---|---|---|
| 1024 | 94.2 / 92.2 s | 42.90 / 42.87 MB | 10.5 to 11.0 / 10.4 to 11.2 GiB | 0.64 / 0.64 s | 1.58 / 1.59 s | 1.50 / 1.50 MB | 7.10 / 7.19 s |
| 2048 | 100.9 / 97.6 s | 62.02 / 62.03 MB | 21.4 to 22.2 / 21.5 to 22.1 GiB | 0.74 / 0.77 s | 1.60 / 1.61 s | 1.51 / 1.51 MB | 7.23 / 7.36 s |
| 4096 | 261.6 / 258.1 s | 124.01 / 123.98 MB | 59.2 to 61.8 / 59.9 to 62.0 GiB | 1.01 / 1.00 s | 1.56 / 1.54 s | 1.53 / 1.53 MB | 7.64 / 7.65 s |
| 8192 | 707.7 / 710.8 s | 329.41 / 329.38 MB | 196.7 to 201.3 / 196.7 to 201.3 GiB | 1.18 / 1.19 s | 1.61 / 1.60 s | 1.55 / 1.55 MB | 8.12 / 8.09 s |

We observe that the corrected model costs what the other did. The latency of a phase
moves by −0.4 to +3.4%, each a single run, where this note took 2% as the spread of a
run (711 s against 724 s at N = 8192). The proofs differ by under 0.1%, a query by at
most 1.3% and a batch of 8 by at most 1.8%. The cut by columns takes 227.0 s against
222.1 s, for proofs of 256.73 MB against 256.72 MB. This is as expected: the graphs
depend on the sizes and on the widths of the checkpoint, which moved by one bit at a
few sites, and not on the values of the embeddings. The one number which moves is the reading of the proofs at N = 8192, 1.3 s
in the phase's job and 3.0 s in job 27210975, against 2.6 s before, for the same
0.90 GB of JSON. We did not find its cause, and it is not of the model.

The numbers of `scale.md`, `memory.md` and `speed.md` were measured on several
commits, and their TACO numbers on the exports of `exports/taco`. Where a number here
differs from theirs by more than the spread of a run, we give the likely reason below.
For TabPFN v2 the proofs of every chunk we could match are the same bytes as before,
so that the differences in time and memory are those of the code and of the layout,
not of the statement. For TACO the statement changed with the model, so that no proof
is the bytes of an earlier one; by Table 7 the model accounts for a few percent at
most.

*TACO, N = 4096, cut by blocks.* The proofs are of 124.0 MB against 138 MB in
`scale.md`, Tables 3 and 4, and a block chunk's of 9.8 to 10.0 MB against 10.7 MB.
This is the change of `7104003`, the commitments of a chunk opened together, which
`scale.md`, Section 7 expected to shrink the cut by blocks too. A block chunk peaks at
59 to 62 GiB against 72 GiB in Table 4, the fraction trees made above their leaves of
`aca4a28` (`memory.md`, Section 5, 63 GB). The latency of 262 s against 289 s and the
node time of 8.7 against 19.3 node-minutes are of the layout: two nodes of six block
chunks rather than four of three. Under it a block chunk takes 177 to 198 s, against
158 to 161 s for two alone on a node (`memory.md`, Table 8), i.e. 10 to 25% more with
three chunks per socket, plausibly from the memory bandwidth they share. The spread is
narrower than the 166 to 228 s of Table 4, since no process now spans the two sockets.

*TACO, N = 8192.* A block chunk peaks at 197 to 201 GiB against 245 to 249 GiB in
`scale.md`, Table 4, 19% less, and below the estimate of 220 to 250 GiB which the
fraction trees gave. The proofs are of 329.4 MB against 343 MB, the commitments of a
chunk opened together again. The latency, 708 s against 724 s, and the prover of a
block chunk, 513 to 564 s against 524 to 582 s, are within the spread of a run.

*TACO, cut by columns.* The largest peak is 26.1 GiB against 28.3 GiB in job 26946851.
The latency is 227 s against 186 s, of the default weights of `balance.sh` (Section 3):
the prover of a column, 10.1 to 12.2 s against 11.6 to 13.6 s, and the summed prover,
2,651 s against 2,842 s, did not grow.

*TACO's queries.* A query is within the spread of `scale.md`, Table 2: 1.56 s against
1.48 s at N = 4096 and 1.61 s against 1.58 s at N = 8192. Its proof is smaller, 1.53 MB
against 1.83 MB at N = 4096, from the commitments of a proof opened together. A batch
of 8 is 8 to 9% slower, 7.64 s against 7.02 s at N = 4096 and 8.12 s against 7.49 s at
N = 8192 (`scale.md`, Section 4), outside the spread, for 36% less memory, 5.0 GiB
against 7.8 GiB at N = 8192, and proofs of 7.39 MB against 7.71 MB. The likely reason
is the fraction trees made above their leaves. More precisely, on the superseded runs
at `aca4a28` against job 26920740 at N = 8192, the evaluation took 0.43 s more per
batch, the range trees 0.20 s and the lookups 0.09 s, while the openings took 0.14 s
less. The leaves of a tree are now read through the columns of their sites, which costs
time where a batch's trees are large and saves their memory. We did not bisect the two
changes. At N = 1024, TACO's query takes 1.58 s against 2.88 s in `t3.md`, Table 5,
whose code predated the rates and the passes of `speed.md`, Sections 5 to 8.

*TabPFN v2's one-time phase at N = 2048.* The latency, 86 s, is that of `speed.md`,
Table 18 (88 s). The rest moved. The proofs are of 51.7 MB against 328.5 MB in
`speed.md`, Table 14, 6.4 times smaller, from the trees of stacks of WHIR and the
commitments of a chunk opened together (`scale.md`, Sections 4 and 7). The verifier
takes 2.88 s against 5.92 s. A block chunk peaks at 19 to 24 GiB, against 105 GB with
a prepared statement in `speed.md`, Table 17, from the stacks committed again at their
opening, the narrow values and the fraction trees (`memory.md`). The prover of a block
chunk, 55 to 60 s against 63.8 s for block 3 in Table 17, and the summed prover, 5.7 against 6.4
core-hours, are lower, plausibly from the same memory work.

*TabPFN v2's queries.* At N = 1024 the prover, 2.45 s, is that of `speed.md`, Table 15
(2.47 and 2.52 s); at N = 2048 it is 3.03 s against 3.13 and 3.14 s, 3% faster. The
proof at N = 1024 is of 1.62 MB, against 1.97 MB in `final.md`, Table 1, from the
WHIR changes above.

## 7. The verifiers

In this section we give the times of TACO's two verifiers on 32 or 16 threads and on
one thread, state what each time includes, and state what a verifier takes as given.
The runs are those of job 27210975, on one node of Rorqual (2 × AMD EPYC 9654), three
runs each. A thread count is `RAYON_NUM_THREADS`, with the process bound to as many
cores of one socket (`numactl --physcpubind`); one thread is one core of that node.

*The verifier of the one-time phase.* `verify-offline --taco` is one process which
prints three times (`verify_offline_taco`, `src/main.rs:2016`):

1. the checkpoint and `com_R`: it loads the export, remakes the model inputs from the
   raw rows, and commits the two parameter files (`com_Wg`, `com_Wf`) and the raw
   training rows (`com_R`), i.e. what it trusts (`taco_one_time`, `src/main.rs:1725`);
2. the reading: the 14 chunk files, of 0.16 to 0.90 GB of JSON, read from the local
   disk of the node and parsed in turn;
3. the verifier: `taco_offline::verify`, i.e. the preprocessing proof, every digest of
   the statement, the requirement that the chunks are those of the statement, each
   once, and the proof of every chunk, the chunks in parallel.

The "verifier" of Tables 1 to 3 is the third. `scripts/scale/verify.sbatch` copies the
proofs of a phase to the local disk, checks their SHA-256 against those of the phase
and requires that every run accepts and returns the `com_KV` of the phase. All 24 runs
did.

**Table 8: `verify-offline --taco` on the proofs of Table 2, median and range of three
runs, in seconds. The process is its wall time, the loading included.**

| N | Threads | Checkpoint and `com_R` | Reading | Verifier | Process | Peak |
|---|---|---|---|---|---|---|
| 1024 | 32 | 0.898 (0.897 to 0.918) | 0.287 (0.284 to 0.521) | 0.652 (0.635 to 0.671) | 1.9 | 3.7 GiB |
| | 1 | 2.729 (2.725 to 2.936) | 0.275 (0.274 to 0.275) | 3.453 (3.451 to 3.591) | 6.5 | 3.7 GiB |
| 2048 | 32 | 0.908 (0.896 to 0.910) | 0.363 (0.360 to 0.365) | 0.737 (0.734 to 0.756) | 2.1 | 3.8 GiB |
| | 1 | 2.747 (2.742 to 2.747) | 0.348 (0.348 to 0.349) | 4.055 (4.049 to 4.063) | 7.2 | 3.8 GiB |
| 4096 | 32 | 0.955 (0.949 to 0.960) | 0.623 (0.618 to 0.627) | 0.980 (0.977 to 0.980) | 2.6 | 4.0 GiB |
| | 1 | 2.799 (2.795 to 2.810) | 0.589 (0.586 to 0.590) | 5.435 (5.429 to 5.447) | 8.9 | 4.0 GiB |
| 8192 | 32 | 2.546 (2.427 to 2.581) | 2.984 (2.981 to 2.999) | 1.174 (1.165 to 1.177) | 6.8 | 4.5 GiB |
| | 1 | 4.426 (4.406 to 4.518) | 2.994 (2.993 to 3.045) | 8.310 (8.301 to 8.351) | 15.8 | 4.4 GiB |

We observe that the verifier on one thread takes 3.5 to 8.3 s, i.e. 5.3 to 5.6 times
the 32 threads up to N = 4096 and 7.1 times at N = 8192. It grows by 2.4 times from
N = 1024 to 8192, for proofs 7.7 times larger. The reading does not depend on the
threads, and at N = 8192 it is of 3.0 s, more than the verifier on 32 threads. The
whole process on one thread takes 6.5 to 15.8 s, of which 2.7 to 4.4 s remake the
commitments it trusts. At N = 8192 the first two times on 32 threads are 2.3 to 2.4
times those of the phase's own run on another node (1.07 s and 1.31 s in job
27210974). We did not find the cause, and the verifier itself does not move (1.17 s
against 1.18 s).

*The verifier of a query.* `prove-online` proves and verifies in one process, and its
"verifier" is the time of `taco::verify_queries` on the proof in memory
(`src/main.rs:697-756`). It includes the check that `com_W` is `com_Wf` of the
checkpoint, the digests, the graph built from the parameter file and the sizes, and
the verifier of the graph with its one WHIR opening; for a raw row, also the two
commitments of the statistics by which it derives `com_Sq` from `com_S_0`. It leaves
out the loading of the parameter file and of the run, the commitments `com_Wf` and
`com_KV` which the process makes once for its prover (0.6 to 0.7 s on 16 threads and
2.4 to 2.6 s on one for `com_Wf`, under 0.01 s for `com_KV`), and the reading of a
proof, since a query's proof is never written to a file. No command verifies a query
alone, so that the verifier on one thread is that of a process whose prover also ran
on one thread.

**Table 9: the verifier of TACO's queries of Table 4 in seconds, median and range of
three runs, on 16 threads, on 32 and on one.**

| N | Rows | 16 threads | 32 threads | 1 thread |
|---|---|---|---|---|
| 1024 | 1 | 0.168 (0.164 to 0.173) | 0.166 (0.164 to 0.168) | 0.165 (0.164 to 0.166) |
| | 1, raw | 0.166 (0.166 to 0.167) | 0.167 (0.167 to 0.168) | 0.166 (0.165 to 0.168) |
| | 8 | 1.075 (1.074 to 1.077) | 1.090 (1.071 to 1.096) | 1.077 (1.074 to 1.085) |
| 2048 | 1 | 0.171 (0.164 to 0.173) | 0.168 (0.167 to 0.168) | 0.167 (0.166 to 0.167) |
| | 1, raw | 0.168 (0.167 to 0.174) | 0.169 (0.168 to 0.169) | 0.168 (0.168 to 0.169) |
| | 8 | 1.085 (1.079 to 1.086) | 1.102 (1.101 to 1.103) | 1.086 (1.085 to 1.088) |
| 4096 | 1 | 0.180 (0.176 to 0.186) | 0.170 (0.169 to 0.173) | 0.169 (0.167 to 0.170) |
| | 1, raw | 0.183 (0.181 to 0.183) | 0.171 (0.171 to 0.171) | 0.171 (0.170 to 0.171) |
| | 8 | 1.096 (1.087 to 1.109) | 1.103 (1.103 to 1.132) | 1.096 (1.090 to 1.099) |
| 8192 | 1 | 0.185 (0.170 to 0.187) | 0.172 (0.171 to 0.172) | 0.171 (0.171 to 0.171) |
| | 1, raw | 0.185 (0.175 to 0.186) | 0.174 (0.173 to 0.174) | 0.173 (0.172 to 0.174) |
| | 8 | 1.111 (1.108 to 1.113) | 1.125 (1.115 to 1.127) | 1.108 (1.105 to 1.112) |

We observe that the verifier of a query does not use its threads: it takes 0.165 to
0.173 s on one thread and 0.166 to 0.185 s on 16, and a batch of 8 takes 1.08 to
1.11 s on either, i.e. 0.13 to 0.14 s per query. On one thread it grows by 3 to 4%
from N = 1024 to 8192, and a raw row costs it 0.001 to 0.002 s more. As such, the
0.17 s of Table 1 is what a verifier of one core pays for a query, besides the
commitment `com_Wf`, which it makes once per checkpoint or holds.

*What a verifier takes as given.* The numbers above are of proofs which are verified.
The statement they verify has the following limits, which the notes cited give in
full:

1. The verifier of queries does not verify the one-time phase again. It trusts the
   digest of `com_KV` given by `--trust-com-kv` (`src/main.rs:647-655`), here the one
   which `verify-offline` printed for the phase, and likewise `com_S_0` for a raw row
   (`--trust-com-s`; without it, the statistics of the export are trusted as committed,
   `src/main.rs:704-712`);
2. `verify-offline` remakes `com_Wg`, `com_Wf` and `com_R` from the export directory.
   A verifier without the raw training rows holds the digest of `com_R` from the data
   owner, and the statement binds the order of the rows as committed
   (`architecture/09-one-time.md`, Section 9.5);
3. A query from the model inputs, the form of Tables 1 and 4, takes the preprocessing
   of the test row on trust; the raw form proves it (`architecture/10-queries.md`,
   Section 10.1). The selection, the order and the recoding of the columns, and the
   encoding of a float cell on its grid, are outside the statement in both forms
   (`architecture/04-preprocessing.md`, Section 4.1; `m9.md`, "What M9 leaves");
4. The proofs are of the integer model. The verifier trusts the quantized parameter
   file as the checkpoint (`architecture/03-integer-model.md`, Section 3.13), and the
   agreement of the integer model with the float one is measured, not proven;
5. The statement stops at the logits. The output softmax is not proven, and the argmax
   is the verifier's (`architecture/10-queries.md`, Section 10.1);
6. TACO is proven on one shard, N ≤ `N_max` ≤ 8192 (`taco.md`, Section 7). The scores,
   the residuals, the embedding addition and the variances beyond 36 bits keep no
   proven clamp, so that a run which clips there has no proof (`t3.md`, Section 6,
   item 5; `architecture.md`, "What remains open"). Every run of this note has one;
7. The proofs are not zero-knowledge, and need no trusted setup. Their soundness
   figures are union bounds, 97.6 bits for a query or a block chunk and 94.0 bits for
   the phase cut by blocks, computed at N = 1024, and are interactive figures
   (`architecture/08-commitments.md`, Section 8.10). The settings of the prover are
   part of the statement (`architecture/05-statement.md`).

## Reproducing

    # From the laptop: the tree, then the two scripts of the working tree.
    git archive 8cbfde9 | ssh rorqual 'mkdir -p ~/zktfm-cuda && tar -x -C ~/zktfm-cuda'
    scp scripts/scale/online.sbatch scripts/scale/verify.sbatch rorqual:zktfm-cuda/scripts/scale/
    # On the login node of Rorqual. The records on a GPU and the exports, in the tree of
    # ../quantization_experiments (scripts/scale/export.sbatch of this repository now
    # makes the same export from the same records):
    QE=/lustre09/project/6066561/louistt/tfm
    cd $QE
    G=$(sbatch --parsable --time=00:08:00 \
      --export=ALL,OUT=results/taco_reference_cuda_scale,LIST=configs/taco_reference_runs_scale_cuda.txt \
      cluster/taco_reference_gpu.sbatch)
    E=
    for p in 2048:4096 4096:4096 8192:8192; do
      E=$E:$(sbatch --parsable --dependency=afterok:$G --export=ALL,N=${p%:*},NMAX=${p#*:} \
        cluster/taco_scale_export_cuda.sbatch)
    done
    # The binary, then the phases against exports/taco_cuda, in ~/zktfm-cuda:
    cd ~/zktfm-cuda && module load StdEnv/2023 rust && cargo fetch
    R=$HOME/zktfm-cuda
    export TACO=$QE/exports/taco_cuda  # now the default of the scripts
    B=$(sbatch --parsable --export=ALL,REPO=$R --output=runs/%x-%j.out scripts/setup/build.sbatch)
    BIN=$R/bin/zktfm-$B C="--dependency=afterok:$B$E --output=runs/%x-%j.out"
    A1=$(MAP="0,1 2,3 4,5 6,7,13 8,9,11 10,12" sbatch --parsable $C --nodes=1 --ntasks-per-node=6 \
      --ntasks-per-socket=3 --cpus-per-task=32 --time=00:08:00 \
      --export=ALL,REPO=$R,RUN=PhishingWebsites_s0_N1024_r1_m4096,PREPARE=1,BIN=$BIN scripts/scale/phase.sbatch)
    A0=$(MAP="0 1 2 3 4 5 6 7 8 9 10 12,11,13" sbatch --parsable $C --nodes=2 --ntasks-per-node=6 \
      --ntasks-per-socket=3 --cpus-per-task=32 --time=00:08:00 \
      --export=ALL,REPO=$R,RUN=PhishingWebsites_s0_N2048_r1_m4096,PREPARE=1,BIN=$BIN scripts/scale/phase.sbatch)
    A2=$(MAP="0 1 2 3 4 5 6 7 8 9 10 12,11,13" sbatch --parsable $C --nodes=2 --ntasks-per-node=6 \
      --ntasks-per-socket=3 --cpus-per-task=32 --time=00:12:00 \
      --export=ALL,REPO=$R,RUN=PhishingWebsites_s0_N4096_r1_m4096,PREPARE=1,BIN=$BIN scripts/scale/phase.sbatch)
    A3=$(sbatch --parsable $C --nodes=6 --ntasks-per-node=4 --ntasks-per-socket=2 --cpus-per-task=32 --time=00:22:00 \
      --export="ALL,REPO=$R,RUN=PhishingWebsites_s0_N8192_r1_m8192,MAP=0 - 1 - 2 - 3 - 4 - 5 - 6 - 7 - 8 - 9 - 10 12 11 13,PREPARE=1,BIN=$BIN" \
      scripts/scale/phase.sbatch)
    sbatch $C --nodes=4 --ntasks-per-node=6 --ntasks-per-socket=3 --cpus-per-task=32 --time=00:10:00 \
      --export=ALL,REPO=$R,RUN=PhishingWebsites_s0_N4096_r1_m4096,CUT=column,PREPARE=1,BIN=$BIN scripts/scale/phase.sbatch
    # On one node: the queries at 16 and 32 threads, the verifier of each phase at 32
    # threads and at one, and the queries on one thread.
    sbatch --dependency=afterok:$A1:$A0:$A2:$A3 --output=runs/%x-%j.out --job-name=bench-online \
      --account=rrg-ebrahimi_cpu --nodes=1 --cpus-per-task=192 --mem=0 --exclusive --time=01:30:00 \
      --export=ALL,REPO=$R,BIN=$BIN,PH="1024_r1_m4096:$A1 2048_r1_m4096:$A0 4096_r1_m4096:$A2 8192_r1_m8192:$A3" \
      --wrap "cd \$REPO; D=\$REPO/runs/bench-online-\$SLURM_JOB_ID; for p in \$PH; do \
        export RUN=PhishingWebsites_s0_N\${p%%:*} PHASE=\$REPO/runs/scale-phase-\${p##*:}; n=\${p%%_*}; \
        OUT=\$D/taco-N\$n bash scripts/scale/online.sbatch; \
        OUT=\$D/verify-N\$n bash scripts/scale/verify.sbatch; \
        OUT=\$D/taco-N\$n-t1 THREADS=1 bash scripts/scale/online.sbatch; done"
    python3 scripts/scale/chunk_stats.py runs/scale-phase-<job>
    # TabPFN v2, as run on 2026-11-16 at aca4a28, in ~/zktfm-freeze with its own binary:
    R=$HOME/zktfm-freeze BIN=$HOME/zktfm-freeze/bin/zktfm-26963524
    sbatch --output=runs/%x-%j.out --nodes=6 --ntasks-per-node=2 --ntasks-per-socket=1 --cpus-per-task=32 --time=00:06:00 \
      --export=ALL,REPO=$R,N=2048,MODES=prepared,BIN=$BIN scripts/setup/phase.sbatch
    sbatch --output=runs/%x-%j.out --job-name=bench-online \
      --account=rrg-ebrahimi_cpu --nodes=1 --cpus-per-task=192 --mem=0 --exclusive --time=00:20:00 \
      --export=ALL,REPO=$R,BIN=$BIN \
      --wrap "cd \$REPO; cp -n \$BIN bin/zktfm; \
        OUT=\$REPO/runs/bench-online-\$SLURM_JOB_ID/v2 NS=\"512 1024 2048\" bash scripts/prof/query.sbatch"

The TACO campaign of 2026-11-18 and 19 used 3.1 node-hours of CPU. The four phases,
the cut by columns and the two jobs of queries and verifiers took 150 node-minutes of
elapsed job time, of which 75.3 for the phase at N = 8192 and 41.0 for the queries
and verifiers. The exports took 26 node-minutes, of which 5 for a job we cancelled,
and the build and the tests of `tests/taco.rs` on the new exports (job 27178249) the
rest. The record on the GPU took 55 s of one H100. The campaign at `aca4a28` had used
2.1 node-hours.
