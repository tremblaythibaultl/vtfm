# TACO at N = 4096 and 8192 on Rorqual

This note measures the one-time phase and the queries of TACO at N = 4096 and
N = 8192, one shard each (`N_max` = N, r = 1%), on PhishingWebsites, seed 0 of the
split of the earlier TACO study. Section 1 gives the changes the measurement needed,
Section 2 the one-time phase, Section 3 the queries and Section 4 what follows from
them. Every phase below is accepted by `verify-offline --taco`. The runs are on
Rorqual CPU nodes (2 × AMD EPYC 9654, 768 GB) with the binary of the working tree of
2026-11-16 (`scripts/scale/`, the outputs in `~/zktfm-mem/runs/` on Rorqual).

## 1. What N = 8192 needed

The preprocessing proof of M9 held for N ≤ 4096 only, so that the one-time phase of a
shard of 8192 rows had no statement. Its grid is now one bit coarser above 4096 rows
(`m9.md`): `qtab.intprep.sigma_bits` gives 18 bits of standard deviation rather than
19, and the divisor is range-checked to 24 bits rather than 25, so that no relation
wraps past p up to 8192 rows. Nothing changes up to 4096 rows: the fingerprint of
`examples/fingerprint.txt` is reproduced and the small case and cmc at N = 128
re-export byte for byte. On the 30 TACO records at N = 4096, the coarser grid would
move 0.19% of the model inputs by one unit of 2^-12, and none by more; on
PhishingWebsites, whose features are small integers, none. The export at N = 8192
(46 min, 31 GB on 32 cores) agrees with float TACO on 509 of the 512 test rows, at a
ROC-AUC of 0.9842 against 0.9843 for the float, where the export at N = 4096 agrees on
510, at 0.9849 against 0.9848.

TACO also has `--prepare` now (`taco.md`): the statement is made once per node, on its
local disk, and each chunk process proves against it, the same bytes as without.

## 2. The one-time phase

A block chunk of the compressor peaks at 130 GiB at N = 4096 and at 443 GiB at
N = 8192. A node holds three of the first, two per socket at most, and one of the
second. Five block chunks on a node at N = 4096 thrashed: one witness took 685 s
rather than 15 s, and the job ran out of its 30 minutes (job 26532203). The layouts
are then 4 nodes at N = 4096 (three block chunks per node, the test rows and the
predictor beside them) and 12 nodes at N = 8192 (one block chunk per node, the last
block, the test rows and the predictor on the twelfth), each chunk one process of 32
threads.

**Table 1: the one-time phase, from the start of the first process to the last proof
on the local disks of the nodes (jobs 26906484, 26914230 and 26914228). Peaks are
those of GNU time; proof sizes are binary, the JSON files being 3.1 times larger.**

| N | Nodes | Statement | Latency | Node-minutes | Block chunk: prover, peak | Proofs | Verifier |
|---|---|---|---|---|---|---|---|
| 4096 | 4 | in every process | 304 s | 20.3 | 172 to 225 s, 138 GiB | 987 MB | 1.4 s |
| 4096 | 4 | `--prepare`, 31 s | 292 s | 19.5 | 174 to 226 s, 130 GiB | 987 MB | 1.2 s |
| 8192 | 12 | `--prepare`, 72 s | 864 s | 172.7 | 673 to 690 s, 443 GiB | 3.25 GB | 3.4 s |

We observe that the phase at N = 8192 takes 14.4 minutes on 12 nodes, 3.0 times
the phase at N = 4096 for 4.0 times its pairs. More precisely, a block chunk at
N = 8192 has 6.5 · 10⁹ pairs and 1.6 · 10¹⁰ committed entries, against 1.6 · 10⁹ and
4.5 · 10⁹, and its 790 s split as 98 s to the completed witness, 82 s for the commitment, 211 s
for the lookups, 112 s for the zero-checks, the products and the sweep, and 286 s for
the openings. The prepared statement saves 30 to 45 s per process at N = 4096 and its
latency 12 s, since the statement is still made once on every node before the chunks
start; it also takes 8 GiB off every block chunk. At N = 4096 the proofs under `--prepare` have the
SHA-256 of those without. `verify-offline` reads 10 GB of JSON in 35 s at N = 8192,
then accepts in 3.4 s, and returns the `com_KV` the queries trust.

The phase at N = 8192 uses the memory of 12 nodes and 32 of the 192 cores of 11 of
them: a block chunk is bound by its memory, 443 GiB, not by its cores.

The proofs are the other limit. A block chunk's proof is of 87 MB at N = 4096 and
286 MB at N = 8192, of which the openings of WHIR are 98%: the advice of a block is
about 260 stacks of 2^24 entries at N = 4096, each opened by a proof of its own of
about 320 KB, and their number grows as N². The sumcheck messages are of 1.9 and
2.4 MB. As such, the size of the one-time phase is that of its openings, and the lever
is to open the stacks of a commitment in one proof rather than one each.

## 3. The queries

`prove-online --taco --trust-com-kv` proves a query against the `com_KV` which
`verify-offline` returned, from the model inputs and from the raw row (`--raw`), on
16 and 32 cores of one socket bound with local memory, three runs each (jobs 26906485
and 26914229).

**Table 2: a query and a batch of 8 at 16 threads, median of three runs. The process
adds about 1.4 s of loading and of `com_W` to the prover.**

| N | `K_tot` | Rows | Prover | Verifier | Proof | Peak |
|---|---|---|---|---|---|---|
| 4096 | 41 | 1, model inputs | 1.48 s | 0.17 s | 1.83 MB | 3.7 GiB |
| | | 1, raw row | 1.49 s | 0.17 s | 1.86 MB | 3.7 GiB |
| | | 8, model inputs | 7.02 s | 1.14 s | 8.17 MB | 7.7 GiB |
| 8192 | 82 | 1, model inputs | 1.58 s | 0.19 s | 1.86 MB | 3.8 GiB |
| | | 1, raw row | 1.59 s | 0.19 s | 1.89 MB | 3.8 GiB |
| | | 8, model inputs | 7.50 s | 1.17 s | 8.27 MB | 7.9 GiB |

We observe that a query at N = 8192 costs 7% more than at N = 4096, its context of 82
rows against 41, and that the raw row adds less than 1%. At 32 threads every query is 4 to
9% slower. A batch of 8 costs 0.94 s per query and 1.03 MB per query.

## 4. What follows

TACO now proves a shard of 8192 rows, at a one-time phase of 14.4 minutes on 12 nodes
and queries of 1.6 s. Two costs of the one-time phase stand out. Its proofs are of
3.25 GB, 98% of them openings, which batching the stacks of a commitment would cut by
a large factor; and its block chunks are bound by memory, 443 GiB each, which the
narrow values of `memory.md`, Section 4 would bring to about half (estimate). The cut by columns
bounds the memory but not the proof size, which it increases.

## Reproducing

    # From ~/zktfm-mem on Rorqual, B the job of scripts/setup/build.sbatch:
    (cd /lustre09/project/6066561/louistt/tfm && sbatch ~/zktfm-mem/scripts/scale/export.sbatch)
    sbatch --nodes=4 --ntasks-per-node=4 --ntasks-per-socket=2 --cpus-per-task=32 --time=00:20:00 \
      --export=ALL,RUN=PhishingWebsites_s0_N4096_r1_m4096,MAP="0 1 2 12 3 4 5 13 6 7 8 - 9 10 11 -",PREPARE=1,BIN=$HOME/zktfm-mem/bin/zktfm-$B \
      scripts/scale/phase.sbatch
    sbatch --nodes=12 --ntasks-per-node=3 --cpus-per-task=32 --time=00:50:00 \
      --export=ALL,RUN=PhishingWebsites_s0_N8192_r1_m8192,MAP="0 - - 1 - - 2 - - 3 - - 4 - - 5 - - 6 - - 7 - - 8 - - 9 - - 10 - - 11 12 13",INTERLEAVE=all,PREPARE=1,BIN=... \
      scripts/scale/phase.sbatch
    sbatch --cpus-per-task=192 --export=ALL,RUN=...,PHASE=runs/scale-phase-<job>,BIN=... scripts/scale/online.sbatch
