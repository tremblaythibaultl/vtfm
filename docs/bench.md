# Benchmarks at aca4a28

This note measures the headline benchmarks of the project at one commit, `aca4a28` on
`main`, so that every number below comes from one binary. That binary was built by
job 26963524 (`scripts/setup/build.sbatch`) from `git archive aca4a28` in
`~/zktfm-freeze` on Rorqual, with no change to the tree. The runs are on Rorqual CPU
nodes (2 × AMD EPYC 9654, 192 cores, 768 GB) on PhishingWebsites, seed 0. TACO runs
one shard (N ≤ `N_max`, r = 1%) under the default settings, the compressor cut by
blocks and the statement prepared once per node (`--prepare`). TabPFN v2 runs under the
defaults of each phase (`speed.md`, Section 7): `--limb-bits 22 --policy
reduced+wide26` for the one-time phase and limbs of 18 bits for a query. Section 1
gives the headline numbers, Section 2 TACO's one-time phase cut by blocks, Section 3
the cut by columns, Section 4 TACO's queries, Section 5 TabPFN v2 and Section 6 the
differences from the earlier notes. Every one-time phase below is accepted by
`verify-offline`, and every query is proven and verified. The outputs are in
`~/zktfm-freeze/runs/` on Rorqual.

We measure a one-time phase as `scale.md` does. Its latency runs from the start of the
first process, i.e. the preparation of the statement, to the last proof on the local
disks of the nodes. Its node-minutes are the nodes times the latency. The staging of
the exports (under 4 s) and the copy of the proofs to the shared file system (0.5 to
28 s) are left out. Peaks are those of GNU time for a process of one chunk, and the
largest resident memory sampled every 2 s otherwise, in GiB.

## 1. Summary

**Table 1: the headline numbers per N. The one-time phase is cut by blocks; a query is
one test row from the model inputs at 16 threads, the median of three runs. Proofs
are binary, then JSON.**

| Model | N | One-time latency | Nodes | Node-minutes | Proofs | One-time verifier | Query prover | Query proof | Query verifier |
|---|---|---|---|---|---|---|---|---|---|
| TACO | 1024 | 92 s | 1 | 1.5 | 42.9 MB / 0.16 GB | 0.64 s | 1.59 s | 1.50 MB | 0.17 s |
| TACO | 2048 | 98 s | 2 | 3.3 | 62.0 MB / 0.21 GB | 0.77 s | 1.61 s | 1.51 MB | 0.17 s |
| TACO | 4096 | 258 s | 2 | 8.6 | 124.0 MB / 0.37 GB | 1.00 s | 1.54 s | 1.53 MB | 0.18 s |
| TACO | 8192 | 711 s | 6 | 71.1 | 329.4 MB / 0.90 GB | 1.19 s | 1.60 s | 1.55 MB | 0.17 s |
| TabPFN v2 | 2048 | 86 s | 6 | 8.6 | 51.7 MB / 0.15 GB | 2.88 s | 3.03 s | 1.67 MB | 0.19 s |

We observe that the latency of TACO's one-time phase grows by 2.8 times from N = 1024
to 4096 and again from 4096 to 8192, and its node time by 5.7 and 8.3 times, while a
query stays at 1.5 to 1.6 s and 1.5 MB at every N. N = 2048 is barely slower than
N = 1024, 98 s against 92 s, since it runs one chunk per process on two nodes where
N = 1024 runs two or three per process on one; its node time is 2.2 times that of
N = 1024. The verifier of the one-time phase
stays near one second. The node time of N = 8192
is that of its memory: a block chunk peaks at about 200 GiB, so that a node holds two.
TabPFN v2 at N = 2048 costs about as much node time as TACO at N = 4096 on its six
nodes. Its queries are 1.5 to 1.9 times slower than TACO's, since its context is the whole
training set and not the compressed rows of TACO.

## 2. TACO's one-time phase, cut by blocks

A phase has 14 chunks: the 12 blocks of the compressor, the test rows and the
predictor. The last block of the compressor is light (8 to 38 s of prover), so that 11
block chunks set the layout. We chose the layouts as follows:

1. N = 1024, one node: 6 processes of 32 threads, each proving two or three chunks in
   turn (`MAP="0,1 2,3 4,5 6,7,13 8,9,11 10,12"`). A block chunk peaks at 11 GiB;
2. N = 2048, two nodes, the layout of N = 4096 below. A block chunk peaks at 22 GiB,
   so that one node would hold the phase at two chunks per process, for about twice
   the latency (estimate). The export of this size is new: job 26968596 made the record
   of TACO's float classifier and the export (`scripts/scale/export.sbatch`, `N=2048
   NMAX=4096`) in 15 min on 32 cores, `run_PhishingWebsites_s0_N2048_r1_m4096`
   (SHA-256 `2b32694e…7fb381`);
3. N = 4096, two nodes: 6 processes of 32 threads per node, three per socket, one
   block chunk each, the twelfth process proving the test rows, the last block and the
   predictor in turn. A block chunk now peaks at 62 GiB, so that six take 372 GiB of a
   node. Two nodes are the fewest that fit 11 heavy chunks at one per process, and the
   last process ends well before the blocks, in about 123 s against up to 223 s. The layout of
   `scale.md`, 4 nodes of three block chunks, would double the node time;
4. N = 8192, six nodes: two block chunks per node, one per socket, the test rows and
   the predictor beside them on the sixth, as job 26929301. A block chunk peaks at
   about 200 GiB, so that three on a node would pass 600 GiB, and 11 heavy chunks at
   two per node need six nodes.

**Table 2: TACO's one-time phase cut by blocks under `--prepare` (jobs 26963617,
26968597, 26963618 and 26963619). The block chunk is over the 11 heavy blocks. `verify-offline`
runs on 32 threads of one node.**

| N | Nodes, processes | Statement | Latency | Node-minutes | Block chunk: prover, peak, proof | Proofs, binary / JSON | `verify-offline` |
|---|---|---|---|---|---|---|---|
| 1024 | 1, 6 × 32 threads | 13.4 s, 7.4 GiB | 92.2 s | 1.5 | 26.8 to 29.9 s, 10.4 to 11.2 GiB, 2.90 to 3.05 MB | 42.9 MB / 0.16 GB | 0.29 s to read, 0.64 s |
| 2048 | 2, 12 × 32 threads | 18.1 s, 10.8 GiB | 97.6 s | 3.3 | 61.6 to 66.4 s, 21.5 to 22.1 GiB, 4.49 to 4.71 MB | 62.0 MB / 0.21 GB | 0.37 s to read, 0.77 s |
| 4096 | 2, 12 × 32 threads | 33.0 s, 17.3 GiB | 258.1 s | 8.6 | 182.4 to 193.7 s, 59.9 to 62.0 GiB, 9.78 to 9.97 MB | 124.0 MB / 0.37 GB | 0.60 s to read, 1.00 s |
| 8192 | 6, 14 × 32 threads | 73.4 s, 24.7 GiB | 710.8 s | 71.1 | 520.3 to 566.8 s, 196.7 to 201.3 GiB, 27.8 to 28.2 MB | 329.4 MB / 0.90 GB | 2.59 s to read, 1.19 s |

We observe that a block chunk at N = 8192 takes 2.9 times the prover of one at
N = 4096 for 4 times its pairs, and 3.3 times its memory. The proofs grow by 2.7
times, those of a block chunk by 2.8 times. More precisely, the test rows take 175.8 s
and 39.0 GiB at N = 8192, against 55.0 s at N = 4096, and the predictor 42.0 s, so that
neither is on the path of the phase. The statement is prepared in 12 to 72 s per node
and is of 0.47, 1.89 and 3.77 GB on the local disk. Every process of every layout
finished; none ran out of memory.

`verify-offline` returns the `com_KV` the queries trust. At N = 1024 it is
`91bc9457…85ac06`, the cache of the export (`t3.md`), and at N = 2048, a new export,
`2b78891dfbfdf1a014304ba6db562288e88f25154721fd4e60062a0de7830b92`. At N = 4096 it is
`6e945b438d0fb11ff1b5983cc9ecaacd37ec32ee60f6af8558ba9b1d81fcc752` and at N = 8192
`cf576bcc084544da1e2d4d0d757ea2a825261ade5c1902b518fc3fe399fbab41`, the expected
digests at both sizes. Chunks 3 and 4 at N = 4096 have the SHA-256 of those of job
26961288 (`memory.md`, Table 8), which ran the tree of this commit.

## 3. TACO's one-time phase, cut by columns

The cut by columns at N = 4096 ran as job 26946851 did (`scale.md`, Section 7): 201
chunks over 24 processes of 32 threads on 4 nodes, spread by `scripts/scale/balance.sh`
under its default weights, against the statement prepared on each node.

**Table 3: the two cuts at N = 4096 at this commit (jobs 26963618 and 26963620). The
largest peak is that of a process, which proves 1 to 9 chunks in turn.**

| Cut | Nodes | Latency | Node-minutes | Largest peak | Proofs, binary / JSON | Prover, summed | `verify-offline` |
|---|---|---|---|---|---|---|---|
| blocks | 2 | 258.1 s | 8.6 | 62.0 GiB | 124.0 MB / 0.37 GB | 2,171 s | 0.60 s to read, 1.00 s |
| columns | 4 | 222.1 s | 14.8 | 25.9 GiB | 256.7 MB / 1.11 GB | 2,658 s | 3.19 s to read, 1.23 s |

We observe that the proofs of the cut by columns are 2.07 times those of the cut by
blocks, which fills the ratio `scale.md`, Section 7 estimated at about 2.1. The cut by
columns uses 42% of the memory per process and 22% more prover, and returns the same
`com_KV`. Its chunk files have the SHA-256 of those of job 26946851, file for file. Its
latency is 14% below the cut by blocks, for 1.7 times its node time, since the cut by
blocks now packs two nodes. The parts of a block before and after its item attention
take 26.6 to 30.8 s and 21.3 to 22.8 s of prover, a column 10.3 to 12.4 s, and the
statement is prepared in 41 s at 68.8 GiB per node.

The latency is set by one process. `balance.sh` weighs the test rows at 20 s, while
they take 50.7 s of prover, and it placed them with the predictor and 7 column chunks
in the last process, which took 181 s against at most 142.5 s for the 23 others. The
other processes end at about 184 s from the start (estimate, the statement plus their
wall time), the latency of job 26946851. As such, the 222 s is of the default weights,
not of the prover.

## 4. TACO's queries

`prove-online --taco --trust-com-kv` proves one test row, or a batch of 8, against the
`com_KV` which `verify-offline` returned in Section 2, from the model inputs and from
the raw row (`--raw`), on 16 and 32 cores of one socket bound with local memory, three
runs each (`scripts/scale/online.sbatch`). Three sizes ran in one job, 26963622, and
N = 2048 in job 26968598 after its phase.

**Table 4: a query and a batch of 8 at 16 threads, median and range of three runs,
from the model inputs; "raw" is from the raw row. The process of one row takes 1.4 to
3.1 s more than its prover: the loading, `com_W` and the verifier.**

| N | `K_tot` | Rows | Prover | Verifier | Proof | Peak |
|---|---|---|---|---|---|---|
| 1024 | 11 | 1 | 1.59 s (1.57 to 1.62) | 0.17 s | 1.50 MB | 3.6 GiB |
| | | 1, raw | 1.56 s (1.52 to 1.58) | 0.17 s | 1.52 MB | 3.7 GiB |
| | | 8 | 7.19 s (7.12 to 7.27) | 1.07 s | 7.13 MB | 4.7 GiB |
| 2048 | 21 | 1 | 1.61 s (1.59 to 1.61) | 0.17 s | 1.51 MB | 3.7 GiB |
| | | 1, raw | 1.61 s (1.56 to 1.62) | 0.18 s | 1.53 MB | 3.7 GiB |
| | | 8 | 7.36 s (7.33 to 7.39) | 1.10 s | 7.21 MB | 4.7 GiB |
| 4096 | 41 | 1 | 1.54 s (1.52 to 1.57) | 0.18 s | 1.53 MB | 3.7 GiB |
| | | 1, raw | 1.55 s (1.55 to 1.56) | 0.18 s | 1.55 MB | 3.7 GiB |
| | | 8 | 7.65 s (7.54 to 7.70) | 1.09 s | 7.29 MB | 4.8 GiB |
| 8192 | 82 | 1 | 1.60 s (1.59 to 1.60) | 0.17 s | 1.55 MB | 3.8 GiB |
| | | 1, raw | 1.62 s (1.62 to 1.63) | 0.18 s | 1.57 MB | 3.8 GiB |
| | | 8 | 8.09 s (8.04 to 8.11) | 1.12 s | 7.38 MB | 4.9 GiB |

We observe that a query costs the same at every N, within 4%, its context growing
from 11 to 82 rows. The raw row adds 1.4 to 1.8% of proof and no prover we could
measure. A batch of 8 at N = 4096 costs 0.96 s and 0.91 MB per query, and at N = 8192
1.01 s and 0.92 MB. At 32 threads every run is 2 to 9% slower, as in `scale.md`.

## 5. TabPFN v2

The one-time phase of TabPFN v2 at N = 2048 ran as in `speed.md`, Table 18: 12
processes of 32 threads, one block chunk each, two per node on 6 nodes, against the
statement prepared on each node (`scripts/setup/phase.sbatch`, `MODES=prepared`). Its
queries ran in job 26963622 after TACO's, row 0 at 16 threads bound to cores 0-15 with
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

## 6. Against the earlier notes

The numbers of `scale.md`, `memory.md` and `speed.md` were measured on several
commits. Where a number here differs from theirs by more than the spread of a run, we
give the likely reason below. The proofs of every chunk we could match are the same
bytes as before, so that the differences in time and memory are those of the code
and of the layout, not of the statement.

*TACO, N = 4096, cut by blocks.* The proofs are of 124.0 MB against 138 MB in
`scale.md`, Tables 3 and 4, and a block chunk's of 9.8 to 10.0 MB against 10.7 MB.
This is the change of `7104003`, the commitments of a chunk opened together, which
`scale.md`, Section 7 expected to shrink the cut by blocks too. A block chunk peaks at
60 to 62 GiB against 72 GiB in Table 4, the fraction trees made above their leaves of
`aca4a28` (`memory.md`, Section 5, 63 GB). The latency of 258 s against 289 s and the
node time of 8.6 against 19.3 node-minutes are of the layout: two nodes of six block
chunks rather than four of three. Under it a block chunk takes 182 to 194 s, against
158 to 161 s for two alone on a node (`memory.md`, Table 8), i.e. 13 to 22% more with
three chunks per socket, plausibly from the memory bandwidth they share. The spread is
narrower than the 166 to 228 s of Table 4, since no process now spans the two sockets.

*TACO, N = 8192.* A block chunk peaks at 197 to 201 GiB against 245 to 249 GiB in
`scale.md`, Table 4, 19% less, and below the estimate of 220 to 250 GiB which the
fraction trees gave. The proofs are of 329.4 MB against 343 MB, the commitments of a
chunk opened together again. The latency, 711 s against 724 s, and the prover of a
block chunk, 520 to 567 s against 524 to 582 s, are within the spread of a run.

*TACO, cut by columns.* The proofs are the bytes of job 26946851, and its largest peak
is 25.9 GiB against 28.3 GiB. The latency is 222 s against 186 s, of the default
weights of `balance.sh` (Section 3): the prover of a column, 10.3 to 12.4 s against
11.6 to 13.6 s, and the summed prover, 2,658 s against 2,842 s, did not grow.

*TACO's queries.* A query is within the spread of `scale.md`, Table 2: 1.54 s against
1.48 s at N = 4096 and 1.60 s against 1.58 s at N = 8192. Its proof is smaller, 1.53 MB
against 1.83 MB at N = 4096, from the commitments of a proof opened together. A batch
of 8 is 8 to 9% slower, 7.65 s against 7.02 s at N = 4096 and 8.09 s against 7.49 s at
N = 8192 (`scale.md`, Section 4), outside the spread, for 37% less memory, 4.9 GiB
against 7.8 GiB at N = 8192, and proofs of 7.38 MB against 7.71 MB. The likely reason
is the fraction trees made above their leaves. More precisely, against job 26920740 at
N = 8192, the evaluation takes 0.43 s more per batch, the range trees 0.20 s and the
lookups 0.09 s, while the openings take 0.14 s less. The leaves of a tree are now read
through the columns of their sites, which costs time where a batch's trees are large
and saves their memory. We did not bisect the two changes. At N = 1024, TACO's query
takes 1.59 s against 2.88 s in `t3.md`, Table 5, whose code predated the rates and the
passes of `speed.md`, Sections 5 to 8.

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

## Reproducing

    # From the laptop, then on the login node of Rorqual in ~/zktfm-freeze:
    git archive aca4a28 | ssh rorqual 'mkdir -p ~/zktfm-freeze && tar -x -C ~/zktfm-freeze'
    module load StdEnv/2023 rust && cargo fetch
    R=$HOME/zktfm-freeze
    B=$(sbatch --parsable --export=ALL,REPO=$R --output=runs/%x-%j.out scripts/setup/build.sbatch)
    BIN=$R/bin/zktfm-$B C="--dependency=afterok:$B --output=runs/%x-%j.out"
    A1=$(MAP="0,1 2,3 4,5 6,7,13 8,9,11 10,12" sbatch --parsable $C --nodes=1 --ntasks-per-node=6 \
      --ntasks-per-socket=3 --cpus-per-task=32 --time=00:06:00 \
      --export=ALL,REPO=$R,RUN=PhishingWebsites_s0_N1024_r1_m4096,PREPARE=1,BIN=$BIN scripts/scale/phase.sbatch)
    A2=$(MAP="0 1 2 3 4 5 6 7 8 9 10 12,11,13" sbatch --parsable $C --nodes=2 --ntasks-per-node=6 \
      --ntasks-per-socket=3 --cpus-per-task=32 --time=00:10:00 \
      --export=ALL,REPO=$R,RUN=PhishingWebsites_s0_N4096_r1_m4096,PREPARE=1,BIN=$BIN scripts/scale/phase.sbatch)
    A3=$(sbatch --parsable $C --nodes=6 --ntasks-per-node=4 --ntasks-per-socket=2 --cpus-per-task=32 --time=00:19:00 \
      --export="ALL,REPO=$R,RUN=PhishingWebsites_s0_N8192_r1_m8192,MAP=0 - 1 - 2 - 3 - 4 - 5 - 6 - 7 - 8 - 9 - 10 12 11 13,PREPARE=1,BIN=$BIN" \
      scripts/scale/phase.sbatch)
    # N = 2048: the export, then its phase and queries as N = 4096's.
    E=$(cd /lustre09/project/6066561/louistt/tfm && sbatch --parsable --mem=64G --time=01:00:00 \
      --export=ALL,N=2048,NMAX=4096 $R/scripts/scale/export.sbatch)
    A0=$(MAP="0 1 2 3 4 5 6 7 8 9 10 12,11,13" sbatch --parsable --dependency=afterok:$E --nodes=2 --ntasks-per-node=6 \
      --ntasks-per-socket=3 --cpus-per-task=32 --time=00:08:00 \
      --export=ALL,REPO=$R,RUN=PhishingWebsites_s0_N2048_r1_m4096,PREPARE=1,BIN=$BIN scripts/scale/phase.sbatch)
    sbatch $C --nodes=4 --ntasks-per-node=6 --ntasks-per-socket=3 --cpus-per-task=32 --time=00:06:00 \
      --export=ALL,REPO=$R,RUN=PhishingWebsites_s0_N4096_r1_m4096,CUT=column,PREPARE=1,BIN=$BIN scripts/scale/phase.sbatch
    sbatch $C --nodes=6 --ntasks-per-node=2 --ntasks-per-socket=1 --cpus-per-task=32 --time=00:06:00 \
      --export=ALL,REPO=$R,N=2048,MODES=prepared,BIN=$BIN scripts/setup/phase.sbatch
    sbatch --dependency=afterok:$A1:$A2:$A3 --output=runs/%x-%j.out --job-name=bench-online \
      --account=rrg-ebrahimi_cpu --nodes=1 --cpus-per-task=192 --mem=0 --exclusive --time=00:20:00 \
      --export=ALL,REPO=$R,BIN=$BIN,PH="1024_r1_m4096:$A1 4096_r1_m4096:$A2 8192_r1_m8192:$A3" \
      --wrap "cd \$REPO; D=\$REPO/runs/bench-online-\$SLURM_JOB_ID; for p in \$PH; do \
        RUN=PhishingWebsites_s0_N\${p%%:*} PHASE=\$REPO/runs/scale-phase-\${p##*:} OUT=\$D/taco-N\${p%%_*} \
        bash scripts/scale/online.sbatch; done; cp -n \$BIN bin/zktfm; \
        OUT=\$D/v2 NS=\"512 1024 2048\" bash scripts/prof/query.sbatch"
    python3 scripts/scale/chunk_stats.py runs/scale-phase-<job>

The campaign used 2.1 node-hours: 126.5 node-minutes of elapsed job time, of which
74.9 for N = 8192, against a budget of 3. N = 2048 was added after (jobs 26968596 to
26968598): 7.5 node-minutes for its phase and queries, and its export 15 min on 32
cores.
