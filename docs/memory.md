# Memory: the prover of the one-time phase

This note audits the memory of the prover of a chunk of the one-time phase, which
earlier runs spread over 6 nodes of 192 cores for their memory alone (`speed.md`,
Table 18: 125 GB per process at N = 2048, 12 processes). Section 1 measures where the
memory of a block chunk goes, Section 2 gives the change it led to, Section 3 the
layouts of the phase it allows, Section 4 the values of the nodes held narrow and
what remains, and Section 5 the fraction trees of the lookups made above their leaves. Every proof below is the
same bytes as before the change: the fingerprint of `examples/fingerprint.txt` is
reproduced, the chunk files of Section 2 have the SHA-256 of the baseline's at every
setting and thread count, and `verify-offline` accepts the phases of Section 3 under
the statement of the earlier runs. The runs are on Rorqual CPU nodes (2 × AMD EPYC 9654, 768 GB),
PhishingWebsites at N = 2048 under the defaults of `speed.md`, Section 7, against a
prepared statement, the process on 32 cores of one socket unless said otherwise.

## 1. Where the memory goes

`ZKTFM_PROFILE` now gives the resident memory of the process and its peak at every
stage, and `ZKTFM_PROFILE_RSS=<ms>` samples it on a thread of its own; the stages of
`gkr::prove_values` are marked (`scripts/mem/profile.sbatch`, `scripts/mem/timeline.py`).
The example `memory` counts, from the graph alone, the bytes of every node's values at
8 bytes per entry and the entries the proof commits.

**Table 1: block 3 at N = 2048 before the change (job 26521412), the resident memory
at the end of each stage and its largest sample during it, in GB.**

| Stage | Duration (s) | At the end | Largest |
|---|---|---|---|
| the statement, `com_W` and `com_X` | 1.8 | 4.9 | 4.9 |
| the advice of the chunk | 3.8 | 34.6 | 35.2 |
| the witness completed | 5.7 | 40.0 | 40.6 |
| the advice committed | 11.0 | 105.9 | 105.9 |
| the lookups | 19.8 | 106.7 | 112.3 |
| the zero-checks and the products | 4.5 | 106.3 | 108.5 |
| the sweep | 5.8 | 106.3 | 108.3 |
| the openings | 21.7 | 106.6 | 107.1 |

We observe that the commitment to the advice of the chunk adds 66 GB, which the
process holds to its end, for 11.7 GB of committed values: 45 bytes per committed
entry, against 8 for a value which is not committed. More precisely, a stack of WHIR
was held five times over. `WhirData` kept the stack for the opening, a copy of it went
into the table WHIR commits, WHIR's layout kept that table and the stacked polynomial
built from it (two copies more), and its Merkle tree kept the codeword, twice the stack
at the rate 1/2, with its digests. The values of the nodes are the fifth copy, which the
prover also holds to the end. The graph of block 3 has 33.6 GB of values, 11.7 GB of
them committed (the example `memory`), and the item attention is 64% of them: six
tensors per pair of each head, the scores, `d`, `h`, the leaves of the product of the
maximum and the committed `ρ` and `e`. The lookups add 5 GB more for a while, the
fraction tree of the wide table of the exponential, of 2^26 rows whatever N.

## 2. The stacks made again at the opening

Every stack of a commitment is a WHIR commitment of its own, of at most 2^24 entries,
and its commitment is deterministic. As such, the prover needs to keep its root only,
provided it can make the rest again when it opens the stack. The commitment to the
advice now does so (`Pcs::commit_lean` and `Pcs::open_members`, which the prover
calls with the values of the advice, which it holds anyway):

1. The stack is not kept, and its values are moved into WHIR's table rather than
   copied. The opening makes the stack again from the members;
2. WHIR's layout of the stack is not kept. The opening makes it again from the stack,
   by `Layout::from_witness` of the same witness, which is what WHIR's commitment does;
3. On a commitment of at least 2^26 entries (`whir::RECOMMIT_MIN`), the codeword and
   the Merkle tree are not kept either. The opening encodes and commits the stack again,
   and checks that its root is the committed one.

The first two cost two copies of a stack per opening and hold the codeword and the
tree, 17 bytes per committed entry. The third holds nothing per stack and costs a
second commitment, which `prove-offline --keep-trees` declines. Below 2^26 entries the
memory saved is of a few GB at most and the second commitment a larger share of the
prover: 19% of the one-time phase of TACO on cmc at N = 128, on the development
machine. The commitments of the statement, `com_W`, `com_X`, `com_KV` and the
boundaries, are unchanged.

**Table 2: one process of 32 threads, N = 2048, before (job 26521412) and after the
change (job 26521903), with the codeword and the trees kept (`--keep-trees`) and not
(the default).**

| Chunk | Code | Peak (GB) | Prover (s) | Process (s) | System time (s) |
|---|---|---|---|---|---|
| block 3 | before | 104.6 | 62.9 | 74.1 | 265.6 |
| | `--keep-trees` | 73.3 | 56.9 | 69.4 | 120.9 |
| | default | 42.2 | 58.3 | 69.4 | 76.0 |
| block 3 before its item attention (cut by columns, chunk 54) | before | 26.1 | 15.0 | 19.7 | |
| | default | 14.5 | 15.2 | 19.4 | |
| the attention of column (3, 5) (chunk 60) | before | 11.1 | 3.3 | 5.2 | |
| | default | 8.2 | 3.3 | 5.1 | |

We observe that the peak of a block chunk falls by a factor 2.5 and that the process
is faster, not slower. The second commitment adds 4.4 s to the openings, but the
first commitment falls from 11.0 s to 6.4 s and the system time by a factor 3.5,
since the process no longer faults on 66 GB it keeps: 1.4 million minor page faults
against 7.8 million. The peak of block 3 is now the lookups, 45 GB, at the end of the
completed witness, 40 GB, plus the transient of the wide table. TACO proves the same
bytes under both settings (cmc at N = 128, 14 chunks).

*Trees of stacks.* Since `whir.md`, section "Trees of stacks", the stacks of a group
share Merkle trees and a tree is opened by one WHIR proof, which changes what the
commitment keeps and what the opening makes again. The commitment encodes the stacks
one at a time and keeps, per tree, a chain of 32 bytes per row of the codewords, 64 MB
for stacks of 2^24, then the tree over these leaves, 128 MB. Above 2^26 entries it
keeps the roots alone, as before; below, the codewords and the tree. The opening reads
each stack with a claim for its batch, as before, then three times more, one stack at a
time: for the second half of the sumcheck which moves the claims to one point (a table
of 2^12 entries per stack), for the combination `g` of the stacks, which it holds in
the extension, 256 MB, and for the codeword of every stack of the tree, from which it
keeps the rows at the queries, 26 KB per stack, and remakes the leaves and checks the
root. As such, no stage holds more than one stack, its codeword and its table of the
batch, plus `g`, WHIR's weights on it, 256 MB, and the leaves and their tree, 192 MB:
about 1.1 GB per tree whatever its number of stacks (estimate), against about 0.9 GB
for the second commitment of one stack before (estimate). The peak of a block chunk at
N = 8192, 443 GiB, is that of its witness and its lookups (Section 1), so that we expect
it to move by less than 1 GB (estimate). On TACO's one-time phase at N = 128, the peak
RSS fell from 4.2 GB to 3.3 GB. The opening no longer hashes a Merkle tree per stack nor
runs WHIR per stack, and it is faster at 2^20 and 2^22 (`whir.md`, Table 1b).

## 3. The layouts of the phase

A node of 768 GB now holds 18 block chunks at N = 2048, where it held 6 before, and
its 192 cores rather than its memory bound how many it proves at once. A process does
not use more cores well, though, even with less system time.

**Table 3: block 3 at N = 2048 alone on a node, by threads (job 26522653), in
seconds.**

| Threads | 32 | 48 | 64 | 96 | 192 |
|---|---|---|---|---|---|
| process | 71.0 | 69.5 | 70.8 | 77.3 | 119.6 |
| prover | 60.2 | 60.0 | 61.7 | 68.2 | 106.7 |

We observe that 32 threads remain the best width of a process, as in `speed.md`,
Section 3, even with a third of the system time: the page faults were not what bounded
it. The phase is then 12 processes packed on as few nodes as their cores allow.

**Table 4: the one-time phase of PhishingWebsites at N = 2048 cut by blocks, the
statement prepared on each node, then the 12 chunks at once, then `verify-offline` on
the proofs (`scripts/setup/phase.sbatch`, jobs 26522459, 26522457 and 26522458). The
latency is from the start to the last proof on the local disks of the nodes; the
before row is that of `speed.md`, Table 18.**

| Nodes × processes | Threads | Peak per process (GB) | Latency (s) | Node-minutes |
|---|---|---|---|---|
| 6 × 2, before | 32 | 105 to 125 | 88 | 8.8 |
| 6 × 2 | 32 | 42.5 to 43.6 | 84.8 | 8.5 |
| 2 × 6 | 32 | 42.0 to 43.6 | 96.6 | 3.2 |
| 1 × 12 | 16 | 41.9 to 43.5 | 129.8 | 2.2 |

The three runs prove the statement of the earlier runs, of the same digest, and
`verify-offline` accepts each, with the `com_KV` digest of `speed.md`, Section 6. We
observe that the phase on 2 nodes takes 10% more than it did on 6, and on one node 47%
more, for a quarter of the node time. More precisely, the latency of the phase is that
of its longest chunk, 70 s alone on 32 cores, 80 s with five others on its node and
about 110 s on 16 cores, plus 10 to 12 s of preparation. As such, more nodes than 2
buy little, and the layout to use is the one of the nodes at hand.

## 4. The values of the nodes, narrow

**Table 5: the values of the nodes of a chunk from its graph, in GB, at 8 bytes per
entry, and the entries the chunk commits, in GB at 8 bytes (example `memory`).**

| N | Block 3 | committed | Before its item attention | One column | After it | Block 11 |
|---|---|---|---|---|---|---|
| 1024 | 12.0 | 4.3 | 4.0 | 0.5 | 3.1 | 1.2 |
| 2048 | 33.6 | 11.7 | 8.0 | 1.8 | 6.1 | 2.3 |
| 4096 | 105.8 | 36.1 | 15.8 | 6.7 | 12.1 | 4.6 |
| 8192 | 366.0 | 123.7 | 31.6 | 26.2 | 24.0 | 9.0 |

After Section 2, the values of the nodes are most of the peak of a block chunk. At
N = 8192 its stages peak at 341 GB for the advice, 384 GB for the completed witness
and 477 GB in the lookups, and 309 GB of the 366 GB of Table 5 are the six tensors of
a pair of each of the 6 heads: the scores, `d`, `h`, the leaves of the product of the
maximum, `ρ` and `e`, of 8.6 GB each. Every value was a field element of 8 bytes, from
the pass of the advice to the openings. Most fit far fewer bits. On block 3 at
N = 512, `ρ` fits a byte, the five other tensors of a pair 4 bytes, and the narrowest
of 1, 2, 4 or 8 bytes per node takes 37% of the bytes (the example `memory` with
`ZKTFM_WIDTHS`).

*The values.* The values of a node are now a `poly::Values`: its layout and its
entries as signed integers of 1, 2 or 4 bytes, or as field elements when one entry
does not fit 4 bytes. The width is that of the entries themselves, measured when they
are made, so that no entry is truncated: a node made by an edge is made into 4-byte
integers chunk by chunk and narrowed, or made again as field elements when an entry
does not fit; the output of a matrix product is made once in the field and narrowed;
the advice is narrowed from the integers of the model. A step reads an entry through
`poly::Evals`, which lifts it to the field where it is read, i.e. in the sumcheck
tables, the leaves of LogUp, the stacks of WHIR and the restriction of an evaluation,
whose first pass reads the entries and the passes after it the extension. The field
elements are those of before, and so are the proofs. The witness, the advice of
`chunk_advice` and every step from `complete_values` to the openings hold the values
narrow. The advice is narrowed when it is put, so that its integers of 8 bytes are
dropped as it is made rather than converted at the end beside a copy of themselves.
The attention of a block gathers its heads one at a time rather than all at once,
the model's scores and exponentials are dropped once read, and the select of the
pairs beyond the table is made only without a wide table. Finally, the leaves of a
lookup and the multiplicities no longer make the mask of a site as a table of field
elements, 8.6 GB per site at N = 8192, but test each position.

**Table 6: the prover on the development machine (Apple M3, 8 cores, 16 GB), before
and after the change, the median of three runs of each, interleaved. The peak is
the peak physical footprint of the process (macOS counts the compressed memory there,
which its resident set does not), with the statement and the passes of the run; the
prover is the sum of the chunks' provers.**

| Run | Chunks | Peak before (GB) | Peak after (GB) | Prover before (s) | Prover after (s) |
|---|---|---|---|---|---|
| TACO, cmc at N = 128 | 14 | 5.94 | 5.45 | 37.2 | 38.5 |
| TACO, PhishingWebsites at N = 128 | 14 | 7.00 | 6.23 | 64.0 | 62.4 |
| v2, PhishingWebsites at N = 512, block 3 | 1 | 8.80 | 5.68 | 19.3 | 16.5 |

**Table 7: block 3 of PhishingWebsites at N = 512 (`--dir exports/v2 --chunk 3`), the
physical footprint at the end of each stage and its peak so far, in GB, the first run
of Table 6.**

| Stage | Before, end | Before, peak | After, end | After, peak |
|---|---|---|---|---|
| the statement: com_W, com_X, the pass, com_KV and the boundaries | 3.75 | 3.75 | 3.62 | 3.62 |
| advice: the model on the chunk | 3.89 | 3.89 | 3.93 | 3.93 |
| advice: derived from the trace | 5.07 | 5.07 | 3.90 | 4.03 |
| advice: as tensors | 6.39 | 6.39 | 3.90 | 4.03 |
| complete | 7.89 | 7.89 | 4.68 | 4.68 |
| prover: the advice committed | 8.05 | 8.29 | 4.90 | 5.10 |
| prover: the lookups | 8.41 | 8.49 | 5.41 | 5.41 |
| prover: the zero-checks and the products | 7.83 | 8.49 | 4.88 | 5.41 |
| prover: the sweep | 7.67 | 8.49 | 4.63 | 5.41 |
| prover: the openings | 8.65 | 8.86 | 5.36 | 5.68 |

We observe that the chunk of block 3 at N = 512 holds 2.06 GB above its statement
where it held 5.11 GB, 40%, and that its prover is 14% faster, since it reads 2.7
times fewer bytes. Its values are of 1.81 GB rather than 4.87 GB (the example `memory`),
the completed witness of 1.06 GB above the statement rather than 4.14 GB, and the
advice no longer doubles when it becomes tensors. The phases of TACO at N = 128 move
less, 8% and 11% of their peak, which their statement of about 4 GB sets, and their
provers are within the spread of their runs, 36.9 to 44.4 s and 56.4 to 65.3 s. The
prover of every chunk is the same bytes as before: the fingerprint of
`examples/fingerprint.txt` is reproduced, the 14 chunk files of TACO's one-time phase
of cmc at N = 128 are byte for byte those of the parent commit, and the tests pass.

*At scale.* The widths of the six tensors of a pair are bounded by the graph rather
than by N: the scores by the clamp of their site, `d` and the leaves by twice it, `h`
by it over `2^s`, `e` by `2^16` and `ρ` by `2^s`. As such, they hold 21 bytes per pair
and head where they held 48, at every N. The other nodes of block 3 hold 35% of their
bytes at N = 512, and we take the same share at N = 4096 and 8192. The values of
block 3 would then be 43.8 GB at N = 4096 rather than 105.8 GB, and 155.2 GB at
N = 8192 rather than 366.0 GB, 41% and 42% of the bytes (estimates). The peak of a
block chunk at N = 8192 is that of its lookups, the completed witness and the fraction
tree of a stack of the exponential, of 2^30 leaves. It would fall by the 211 GB of the
values and the 8.6 GB of the mask, from 477 GB to about 257 GB (239 GiB), and at
N = 4096 from 140 GB to about 75 GB (70 GiB), 54% of the peak (estimates). The advice
would peak at about 190 GB at N = 8192 (estimate): the model's scores and exponentials
of the block, 103 GB at 8 bytes, one head of them gathered, 17 GB, and the advice
narrow, about 30 GB. A node of 768 GB would then hold two block chunks at N = 8192
rather than one, and at N = 4096 its cores rather than its memory would bound how
many it holds (estimates).

*What remains.* The lookups are now the peak by a fraction tree of 64 bytes per leaf:
the numerators and denominators of the leaves in the extension, 34 GB for a stack of
2^30 leaves, and its layers, as many again. Its numerators are the mask, 0 or 1, and
its first layer could be made from the columns without the leaves. The model's trace
of the pairs is held at 8 bytes per entry during the advice, and the tables of a
sumcheck in the extension, 16 bytes per entry, e.g. the batch of a tensor of a pair.
Since the peak is now about half, the next lever is the fraction tree.

## 5. The fraction trees above their leaves

A stack of a LogUp instance was a fraction tree whose leaves, the mask of each site
over `α − s`, were held in the extension, 32 bytes per leaf, under layers of as many
again. The tree is now made above its leaves (`sumcheck::fraction`, `Leaves`): a leaf
is read from the columns of its site when it is needed, the first layer is made from
them directly, and each layer is dropped once the reduction has passed it. The last
sumcheck of the reduction reads the leaves through the columns until its first fold,
after which it holds the four halves at half the size, as every other layer does. As
such, a stack holds about 32 bytes per leaf at its largest, its first layer and those
above, rather than about 88 bytes during its last sumcheck, the leaves, the layers, the
equality table and the first fold together (estimates). The table's tree is unchanged,
its leaves being the multiplicities. The proofs are the same bytes: the fingerprint is
reproduced, a test proves the lean reduction equal to the held one at depths 0 to 5,
and the chunk files below have the SHA-256 of the baseline's.

**Table 8: TACO's block chunks 3 and 4 of PhishingWebsites at N = 4096 under the
defaults, against a prepared statement, one per socket of a node at 32 threads, before
(7104003, job 26961287) and after (job 26961288), one run each.**

| Chunk | Peak before | Peak after | Prover before | Prover after | Lookups and ranges, before and after |
|---|---|---|---|---|---|
| 3 | 74.3 GB | 62.7 GB | 165.0 s | 161.4 s | 55.0 s, 48.9 s |
| 4 | 73.8 GB | 63.1 GB | 167.2 s | 158.4 s | |

We observe that the peak of a block chunk falls by 15%, 11 GB, and that the lookups
and ranges are 11% faster, their leaves being read once from narrow columns rather
than written and read again in the extension. The rest of the prover is within the
spread of a run. The gain is below the estimate of Section 4, since at N = 4096 the
largest stack is of 2^28 leaves and the completed witness and the openings now share
the peak with it.

## Reproducing

    # On the login node, from ~/zktfm-mem (this tree), the dependencies fetched:
    # Table 1: profile.sbatch on a tree of the parent commit with this commit's
    # src/profile.rs and the stages of src/gkr/proof.rs, as job 26521412 ran.
    sbatch scripts/mem/profile.sbatch
    sbatch scripts/mem/compare.sbatch                    # Table 2, both settings
    B=$(sbatch --parsable scripts/setup/build.sbatch)      # REPO=$HOME/zktfm-mem exported
    sbatch --dependency=afterok:$B --export=ALL,BIN=$HOME/zktfm-mem/bin/zktfm-$B scripts/mem/threads.sbatch
    E=ALL,N=2048,MODES=prepared,BIN=$HOME/zktfm-mem/bin/zktfm-$B  # Table 4
    sbatch --nodes=6 --ntasks-per-node=2 --ntasks-per-socket=1 --cpus-per-task=32 --export=$E scripts/setup/phase.sbatch
    sbatch --nodes=2 --ntasks-per-node=6 --cpus-per-task=32 --export=$E scripts/setup/phase.sbatch
    sbatch --nodes=1 --ntasks-per-node=12 --cpus-per-task=16 --time=00:12:00 --export=$E scripts/setup/phase.sbatch
    python3 scripts/mem/timeline.py runs/mem-*/*.err
    ZKTFM_EXPORT_DIR_V2=... cargo run --release --example memory -- 8192 15 block 3
    # Tables 6 and 7, on a Mac, against a tree of the parent commit with this
    # commit's src/profile.rs (the footprint of ZKTFM_PROFILE on macOS):
    ZKTFM_PROFILE=1 /usr/bin/time -l zktfm prove-offline --taco --run cmc_s0_N128_r1_m4096 --cut block
    ZKTFM_PROFILE=1 /usr/bin/time -l zktfm prove-offline --taco --run PhishingWebsites_s0_N128_r1_m4096 --cut block
    ZKTFM_PROFILE=1 /usr/bin/time -l zktfm prove-offline --dir exports/v2 --run PhishingWebsites_s0_N512 --cut block --chunk 3
    ZKTFM_EXPORT_DIR_V2=... ZKTFM_WIDTHS=PhishingWebsites_s0_N512 cargo run --release --example memory -- 512 15 block 3
    # Table 8: from a tree of the parent commit and one of this commit, B its build:
    sbatch --nodes=1 --ntasks-per-node=2 --ntasks-per-socket=1 --cpus-per-task=32 --time=00:15:00 \
      --export=ALL,RUN=PhishingWebsites_s0_N4096_r1_m4096,MAP="3 4",PREPARE=1,VERIFY=0,BIN=$HOME/<tree>/bin/zktfm-$B \
      scripts/scale/phase.sbatch
