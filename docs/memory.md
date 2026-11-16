# Memory: the prover of the one-time phase

This note audits the memory of the prover of a chunk of the one-time phase, which
earlier runs spread over 6 nodes of 192 cores for their memory alone (`speed.md`,
Table 18: 125 GB per process at N = 2048, 12 processes). Section 1 measures where the
memory of a block chunk goes, Section 2 gives the change it led to, Section 3 the
layouts of the phase it allows and Section 4 what remains. Every proof below is the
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

## 4. What remains

**Table 5: the values of the nodes of a chunk from its graph, in GB, at 8 bytes per
entry, and the entries the chunk commits, in GB at 8 bytes (example `memory`).**

| N | Block 3 | committed | Before its item attention | One column | After it | Block 11 |
|---|---|---|---|---|---|---|
| 1024 | 12.0 | 4.3 | 4.0 | 0.5 | 3.1 | 1.2 |
| 2048 | 33.6 | 11.7 | 8.0 | 1.8 | 6.1 | 2.3 |
| 4096 | 105.8 | 36.1 | 15.8 | 6.7 | 12.1 | 4.6 |
| 8192 | 366.0 | 123.7 | 31.6 | 26.2 | 24.0 | 9.0 |

At N = 8192, TACO's `N_max`, a block chunk held about 366 + 5.6 · 124 ≈ 1060 GB before
the change (estimate, from the 45 bytes per committed entry of Section 1), more than a
node. It now holds about 400 GB (estimate), one per node, and a chunk of the cut by
columns at most about 40 GB (estimate). The values of the nodes are now most of the
peak, and the next lever is their width: 8 bytes per entry, where the narrowest of 1,
2, 4 or 8 bytes would take 37% of the bytes on block 3 at N = 512 (the example
`memory` with `ZKTFM_WIDTHS`). Of the six tensors of a pair, `ρ` fits a byte and the
five others 4 bytes, 44% of the bytes, and these tensors grow as N². As such, the
366 GB of block 3 at N = 8192 would be about 135 to 165 GB (estimate). Narrow values would have to be kept from the pass of phase A to the
openings, since the advice of the chunk already peaks at 35 GB at N = 2048 (Table 1),
and widened where a step reads them. We leave it for later.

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
