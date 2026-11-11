# The offline phase (M6)

This note closes milestone M6 of `docs/plan.md`. The module `tabpfn` now proves the
offline phase, i.e. that the cache of a training set is the image of its training
rows under the model: `KV = PhaseA(W, X)` for the parameters under `com_W`, the
training rows under `com_X` and the cache under `com_KV`, the commitment the queries of
M5 read. The proof is cut into chunks, one per block by default, which are proven and
verified apart. The code is `src/tabpfn/chunk.rs` for the graphs of phase A and the
cuts, `src/tabpfn/chunk_advice.rs` for the pass of phase A and the witness of a chunk,
and `src/tabpfn/offline.rs` for the statement, the prover and the verifier; the
relations which the queries and phase A share moved to `src/tabpfn/arith.rs`. The graph
prover gained a placement of a tensor at an index of an axis, and `model` exposes one
block of phase A. The tests are the unit tests of each file and `tests/offline.rs`,
the tool is the subcommand `prove-offline` of `src/main.rs`, and the cluster run is
`scripts/prove_offline_rorqual.sbatch`. Every number below comes from `cargo test`,
from `cargo test --release -- --ignored` and from `cargo run --release --
prove-offline` under `/usr/bin/time -l`, run on the development machine, an Apple M3
with 8 cores and 16 GB, with 8 rayon threads, against the v2 exports of
`../quantization_experiments/exports/v2`. We did not run on a cluster node.

## The statement

The statement of the offline phase is `KV = PhaseA(W, X)` (plan, Section 2). The
verifier holds `com_W` and `com_X` with the digests it trusts, and N and G; the prover
publishes `com_KV` and the proof, and on acceptance the verifier holds the digest of
`com_KV`, which a verifier of queries then trusts.

*The training rows.* `com_X` commits to the features of the training rows,
`(row, group, feature)` of shape `(N, G, 4)`, and to their targets, `(row, target)` of
shape `(N, 2)`, as the model reads them. Its digest binds the two commitments with
their layouts, i.e. with N and G, and the verifier recomputes it from the commitments
it is given and the sizes it trusts. The inputs are not public, so that the verifier
cannot check their clamps itself, as it does for a query. The graph checks them
instead: the features are range-checked to the 19 bits of `input.features:input` and
the targets to the 17 bits of `input.targets:input`. An input outside its clamp would
be another function, and one of 40 bits would wrap past p.

*The cache.* `com_KV` is the tensor `(kv, block, column, key, dim)` of M5, which the
prover commits from its own pass of phase A. Each block's head-0 keys and values must
equal the cache's slice at `(kv, block)`, a zero-check per slice. The last block caches
the target column only, which the layout holds at the column `C − 1`, and the other
columns of that block must be zero: the target column's keys and values are placed at
`C − 1` of a tensor of all `C` columns, and the zero-check is against that tensor.
The layout of M5 left those columns "zero and never read"; the statement now pins
them, so that `com_KV` is a function of `com_X` entry by entry.

*The digest of the statement.* The prover commits to the cache and to every boundary
of the cut (below) before it proves any chunk. The digest of the statement is that of
the digests of `com_W`, `com_X` and `com_KV`, the name of the cut and the digest of the
boundaries, which binds every boundary's name, layout and commitment, each field
prefixed by its length. Each chunk is proven in a transcript of its own, which first
observes the digest of the statement and the label of the chunk, and then the
description of its graph and its commitments, as every proof of `gkr` does. As such,
the chunks are proven apart, in any order and on as many machines, and a proof of one
chunk cannot be moved to another chunk, another cut or another statement:
`column_cut_binding` replays the proof of the last block made under the cut by
columns, whose graph is that of the cut by blocks, into the statement of the cut by
blocks, and it is rejected. Any cut proves the same statement, and the verifier takes
the cut from the proof unless it is given the one it expects, which it then
requires.

## The graphs of phase A

The graph of a chunk is the arithmetisation of Section 5 of the plan under v2, as in a
query, with every relation built by the code the query graph uses: the linear layers
with their rescales, the deferred attention with its softmax and division, the
LayerNorm and the MLP with its GELU lookup are now in `src/tabpfn/arith.rs`, over named
axes, and the graph of a query is byte for byte the one of M5. The tensors of the
training rows are over `(row, column, lane)`, the `N` rows of `C = G + 1` columns. A
linear layer takes the rows as the instance axis of its matrix product and the columns
as its free axis, so that its weights are one operand which every row shares. At
C = 16 and whatever N, the chunk of one block has 524 to 539 nodes, that of block 0,
which holds the embedding, 588 and that of the last block 261; block 3 has 101
zero-checks and vanishing products and 192 lookup sites in 22 instances, one per
table.

*The embedding.* The features' linear layer runs on `(row, group, feature)`, the
target's on `(row, target)` with its bias, and the column embeddings are the product of
a public selection with the committed embeddings, as in a query. The stream is one
linear edge: the token of group `g` placed at column `g`, the target's at `C − 1`, and
the column embeddings repeated over the rows.

*The attentions.* The feature attention of a block is one attention per head, batched
over the rows, between the `C` columns of each row. The item attention is one
attention per head, batched over the columns, between the `N` rows. A head is the slice
of its queries, keys and values at an index of the head axis, a relabeling of
variables which costs nothing. The outputs of the six heads are placed back at their
heads by one linear edge, merged into the lanes and read by the output projection. More
precisely, the matrix product of `gkr` has one instance axis, and the instances of an
attention of phase A are pairs, (row, head) or (column, head); we take the head out by
slicing rather than extend the product. At C = 16 the item attention then has no
padding, the instance count being a power of two, while at C = 6 it is padded to 8
columns.

*The placement.* A term of a linear edge of `gkr` may now be placed at an index of an
axis which its tensor does not have, and is then zero at the other indices of that
axis. The verifier multiplies the term's value by the indicator of the index at the
claim's point, `Π eq(j_b, r_b)` over the bits of the index, in closed form as it does
the masks. This is sound since the output is, on the whole hypercube, the product of
the term's polynomial on its variables and of the indicator on the others. A placement
on an axis of the tensor, or past the real positions of the axis, is refused by the
builder. It stacks the heads, the columns of the embedding and the columns of the
attention outputs, and places the last block's keys in the cache, at no cost in the
proof. `placements` tests it.

## The cut and the boundaries

A chunk is the part of phase A one proof covers, and the cut says which (plan,
Section 3.6). The cut by blocks has one chunk per block, the embedding in block 0. The
cut by columns splits each block but the last into the part up to the queries, keys and
values of its item attention, one chunk per column for the attention of that column,
and the rest of the block; the last block, which has no item attention, is one chunk.
The empty cut is one chunk for the whole phase. At C = 16 the three cuts have 12, 199
and 1 chunks.

A tensor which one chunk produces and another reads is a boundary. It is an input of
both chunks, committed once by the prover outside the proofs and bound by the digest
of the statement. The producer shows it equal to what it computes, by a zero-check
named after the boundary, and the consumer reads it as an input. The boundaries are
the residual stream entering each block but the first, `(row, column, lane)`, and,
under the cut by columns, within each block the output of its first LayerNorm, the
queries, the keys and the values of each column and the attention output of each
column. The latter four are in the layout of the attention of one column,
`(head, row or key, dim)`, which batches it over the heads, and the chunk of the rest of
the block places the attention outputs back at their columns. As such, every boundary
has one producer, and the chunks of a cut together prove the phase: each chunk's
inputs are either inputs of the statement or boundaries, which their producers prove
to be the values they compute from their own inputs, down to `com_X`.

The verifier of a cut builds the chunks of the cut, in order, and requires one proof
per chunk, in that order. It builds the graph of each chunk from the parameter file and
the sizes, gives it its commitments, the parameters from `com_W`, the inputs from
`com_X`, the cache, the boundaries from the statement and the public selection of the
column embeddings, which it commits itself (since M7, 2026-10-18, `whir.md`: which it
holds and evaluates), and verifies it in its transcript. A
boundary is a committed input which no edge defines, so that its opening must show
zeros off its real positions, as for every input (`gkr.md`). The prover of
`prove-offline` proves the chunks one at a time and verifies each against the
statement before it proves the next, so that it never holds more than one proof; a
job array gives each task its share of the chunks, and each task makes the pass of
phase A and the commitments itself, which are deterministic.

## The advice

A pass of phase A over the training rows, through `model::forward` with a sink which
keeps the boundaries of the cut only, gives the cache and the boundaries. When the run
carries an exported cache, the pass's must be it, bit for bit, and is on every
exported run; a run file without a cache loads, and its cache is the pass's alone. The witness of a chunk then
runs the model on that chunk alone, from the stream or the boundaries it starts from,
with `model::phase_a_block` and the steps of a block which `model` now exposes, and
keeps its traced tensors. The advice is derived from them as for a query (`tabpfn.md`):
the quotients, exponentials, attention outputs, GELU and LayerNorm outputs which the
model outputs, and beside them, in integers and checked against them, the remainders,
maxima, exponential remainders, selects, division remainders and LayerNorm witnesses
which it drops. The scores are recomputed from the quotients of the queries and keys
and checked against the model's, which clamps them. The rescales and the attentions of
the advice now run on the threads, since phase A has up to 10⁸ pairs per chunk. The
advice of a block at N = 1024 and F = 30 takes 5 to 9 s, and the limbs and
multiplicities which `gkr::complete` derives from it 17 to 23 s more.

The proven function is that of a query (`tabpfn.md`): there is no clamp at the
residual additions, the embedding's addition, the scores and the inputs of a GELU,
and it agrees with v2 wherever those clamps do not clip, which they never do on the
exported runs. The clamps of the inputs are kept, by their range checks.

## What wiring phase A showed

No relation of Section 5 turned out unsound when wired to phase A, and every class of
advice is rejected at the relation which binds it (see Acceptance). Four points of
the plan were incomplete, two of them on what binds the statement.

*The chunks must agree on their boundaries.* A cut proof whose chunks each verify
against their own inputs proves nothing about the phase: a prover could commit a
stream of its choosing after block 0, run blocks 1 to 11 from it, and every one of
those chunks would hold. What makes the chunks one proof is that every boundary is
committed once in the statement, which every chunk's transcript binds, and that its
producer proves it equal to what it computes. `statement_binding` runs this forgery:
the stream after block 0 changed by one, blocks 1 on proven from it with their cache
and boundaries committed. Blocks 1 and 11 verify, and block 0 is rejected at the
zero-check `stream1`.

*The inputs are committed, so their clamps are in the proof.* The verifier of a query
checks the public inputs against their clamps; the verifier of phase A sees
commitments only. The graph range-checks both inputs, which costs 63,488 limbs at
N = 1024 and F = 30, and an input of `com_X` outside its clamp is rejected at its
range check.

*The last block of the cache must be pinned.* See the statement above: without the
placement and its zero-check, the columns of the last block other than the target's
would be free in `com_KV`. No query reads them, but they would make `com_KV` a
commitment to more than the image of `com_X`.

*A chunk is much larger in memory than the plan estimated.* Section 3.6 of the plan
expects one block proof to fit in about 1 GB on a laptop. The prover of `gkr`
evaluates every node of a graph and keeps the values until the proof is done, so that a
chunk's memory is its whole witness: the 761 million committed entries of a block at
N = 1024 and F = 30 and the derived tensors of its 102 million pairs. A block chunk
there has a footprint of 28 GB, and ran on the 16 GB laptop only by compression and
swap; at N = 512 it is of 9.5 to 9.8 GB, and a chunk of one column is of 6 GB at
N = 1024. Further, the limbs and the multiplicities, which the prover derives from
its advice before the proof, add 29% to the prover's time at that size, 237 s
against 824 s for the whole phase.

## Acceptance

`cargo test` runs 82 tests in 1 min 45 s of wall-clock time, the build being
up to date. A proof of the smallest chunk takes 20 to 40 s in the debug build, the
proof machinery being slow there whatever the size, so the proofs of the small case
are `#[ignore]`d, that of a query of M5 included, under the budget of the plan
(Section 0). In their place `cargo test` checks the relations directly:
`small_case_last_block_relations` and `small_case_query_relations` evaluate the
graph of the last block of the small case and of its query on their honest advice,
derive the limbs and the multiplicities, which fails on a value outside its range or a
tuple outside its table, and check every zero-check and vanishing product at every
position, and a changed cache entry and a changed exponential are caught. The proofs
of these relations are those of the toy of M4, which `cargo test` runs.
`cuts_and_statement` builds every chunk of the three cuts of the small case and checks
their boundaries and the checks of the statement which come before any proof. The eight
ignored tests of `tests/offline.rs` pass in 5 min 44 s under `cargo test --release
--test offline -- --ignored`, and the proof of the query of the small case,
`small_case_query`, in 4 s; the whole ignored set, now of 21 tests, we did not run
again. `cargo fmt --all --check` and `cargo clippy --all-targets -- -D warnings`
pass.

The unit test `placements` stacks two tensors at indices 1 and 3 of an axis of five,
checks the values, refuses a placement on an axis of the tensor and one past the real
positions, refuses an axis named twice in a term, i.e. in its placements or its
factors, or in a constant, whose indicator or mask the verifier would square, and
rejects a changed input and a changed output.

`small_case_last_block` makes the pass of phase A of the small case, which gives the
exported cache bit for bit, proves and verifies the last block cut by blocks, and
checks that a run without its cache gives the same `com_KV`. `small_case_cuts` proves and verifies the small case
under the three cuts, 12, 133 and 1 chunks: the digest of `com_KV` which the verifier
returns is the prover's, and a query of M5 proven against that `com_KV` verifies
against that digest. `runs_n128` proves every block of cmc and PhishingWebsites at
N = 128 and verifies each against the statement.

`mutations_are_rejected` changes one real entry of one tensor of each of 61 classes
of advice by one, with the forging prover of M4, in the chunks of both cuts which hold
it: the embedding, the feature attention of block 0 and the item attention of block
0 batched over the columns, the four LayerNorms of a block, the MLP and the last
block under the cut by blocks, and the first part, the attention of one column and the
rest of block 0 under the cut by columns. The verifier must reject at a named
relation, and does as in a query: the tensors which a lookup binds at that lookup,
the select of a pair within the table at the range check of `σ · (h − 2¹⁶)` in the
attention batched over the columns, the reciprocal square root at the top limb of the
range check of `4^t − r² m`, and the others at their zero-check. A limb is rejected at
its recomposition and a multiplicity at its instance.
`vanishing_product_binds_the_maximum` raises the maximum of one row of the item
attention of block 0 and every exponential remainder of the row with it, which only
the vanishing product sees.

`statement_binding` checks the binding of the statement. A chunk dropped, repeated,
moved or replaced by another's proof is rejected, and so is a chunk of another cut.
The forged boundary above is rejected at its producer, and the forger's block 1 against
the honest commitments at its openings. A key of block 3 changed in `com_KV`, and a key
of the last block off the target column, are rejected at the zero-checks
`block3.cache.keys` and `block11.cache.keys`. A feature of `com_X` outside its clamp is
rejected at its range check, and a wrong digest of `com_X`, other sizes of the
training set and a parameter file with another shift are refused on the digests.
`column_cut_binding` changes each kind of boundary of the cut by columns, the output of
a first LayerNorm, a column's queries, keys and values and a column's attention output,
and each is rejected at the zero-check of its producer; it replays the last block
across the cuts, as above, and sets a padded head of a column's exponentials, which no
lookup reads, which is rejected at an opening of the padding.
`inputs_and_cache_are_bound` rejects a target outside its clamp at its range check, a
nonzero padded row of the features of `com_X` at its opening, and a value of the last
block off the target column at the zero-check `block11.cache.values`. A verifier given
the cut it expects refuses a proof of another, and one given none any proof whose
chunks are not those of its cut, in order (`cuts_and_statement`).

## Measurements

Table 1 gives the three cuts on the runs at N = 128, one run each. F = 9 is cmc, of 9
features in 5 groups (C = 6), and F = 30 is PhishingWebsites, of 30 features in 15
groups (C = 16), as in `tabpfn.md`. The prover's time covers the evaluation of the
derived tensors, the commitments to the advice, the constraints, the sweep and the
openings of every chunk; the advice and the limbs and multiplicities are given apart,
and the pass of phase A and the commitments to the cache and the boundaries, made once,
are excluded. The memory is the peak resident set and the peak footprint of the whole
process, which on macOS counts the compressed and swapped pages too.

**Table 1: phase A at N = 128 under the three cuts, 8 threads.**

| F | Cut | Chunks | Committed entries | Advice | Limbs and multiplicities | Prover | Verifier | Proofs | Peak RSS / footprint |
|---|---|---|---|---|---|---|---|---|---|
| 9 | blocks | 12 | 258,736,820 | 1.5 s | 4.3 s | 25.8 s | 6.4 s | 2.45 GB | 1.39 / 1.39 GB |
| 9 | columns | 89 | 369,421,072 | 2.4 s | 4.4 s | 31.8 s | 8.9 s | 3.66 GB | 1.15 / 1.15 GB |
| 9 | none | 1 | 212,876,430 | 1.6 s | 4.9 s | 24.9 s | 5.4 s | 1.83 GB | 3.12 / 7.45 GB |
| 30 | blocks | 12 | 486,440,628 | 3.8 s | 10.1 s | 42.5 s | 9.9 s | 4.42 GB | 1.97 / 1.96 GB |
| 30 | columns | 199 | 781,998,476 | 6.0 s | 10.7 s | 65.1 s | 18.0 s | 7.63 GB | 1.61 / 1.56 GB |
| 30 | none | 1 | 440,580,238 | 4.3 s | 11.6 s | 44.1 s | 8.9 s | 3.66 GB | 4.80 / 14.85 GB |

We observe that at N = 128 the single sweep and the cut by blocks cost the same prover
time, as Section 3.6 of the plan predicts, while the single sweep holds the whole
phase and needs 5 to 8 times the memory. The cut by columns costs 23 to 53% more: its
199 chunks each pay the fixed cost of a proof, of about 0.17 s, and its boundaries add
43 to 61% to the committed entries. The single sweep fits the laptop at N = 128 only; at
N = 256 it took 49 s at F = 9 with a footprint of 17 GB, and 138 s at F = 30 with a
footprint of 35 GB, i.e. under swap. The cache of every cut is the export's, and its
digest is the same under the three.

Table 2 gives one chunk of each cut at N from 128 to 1024: block 3 under the cut by
blocks and the attention of column 2 of block 3 under the cut by columns, three runs
each but one. Each run is a process which makes the pass of phase A and commits the
boundaries, then proves and verifies the chunk.

**Table 2: one chunk at N training rows, 8 threads, three runs.**

| Chunk | F | N | Pairs | Committed entries | Advice | Limbs and multiplicities | Prover | Verifier | Proof | Peak RSS / footprint |
|---|---|---|---|---|---|---|---|---|---|---|
| block 3 | 10 | 128 | 617,472 | 23,098,882 | 0.14 to 0.15 s | 0.39 to 0.42 s | 2.29 to 2.42 s | 0.57 to 0.60 s | 218 MB | 1.1 to 1.4 GB |
| block 3 | 10 | 256 | 2,414,592 | 49,805,826 | 0.30 to 0.33 s | 1.01 to 1.02 s | 4.26 to 4.53 s | 0.96 to 1.06 s | 444 MB | 2.1 GB |
| block 3 | 10 | 512 | 9,547,776 | 126,812,674 | 0.64 to 0.70 s | 2.66 to 2.76 s | 8.89 to 10.12 s | 1.93 to 2.21 s | 1,085 MB | 5.0 GB |
| block 3 | 10 | 1024 | 37,969,920 | 375,198,210 | 1.56 to 1.80 s | 8.79 to 8.89 s | 27.1 to 29.7 s | 5.12 to 5.73 s | 3,123 MB | 7.1 / 13.8 GB |
| block 3 | 30 | 128 | 1,769,472 | 43,809,282 | 0.33 to 0.38 s | 0.93 to 0.99 s | 3.84 to 4.06 s | 0.86 to 0.96 s | 396 MB | 2.0 GB |
| block 3 | 30 | 256 | 6,684,672 | 99,090,946 | 0.75 to 0.83 s | 2.33 to 2.38 s | 7.40 to 7.67 s | 1.68 to 1.74 s | 864 MB | 4.0 GB |
| block 3 | 30 | 512 | 25,952,256 | 256,840,194 | 1.69 to 2.52 s | 6.69 to 7.76 s | 17.8 to 27.3 s | 3.66 to 4.09 s | 2,176 MB | 6.6 / 9.8 GB |
| block 3 | 30 | 1024 | 102,236,160 | 761,082,370 | 5.4 s | 22.2 s | 63.4 s | 10.6 s | 6,311 MB | 8.1 / 28.1 GB |
| column | 10 | 128 | 98,304 | 2,163,858 | 0.02 s | 0.02 s | 0.19 to 0.20 s | 0.05 s | 21 MB | 0.5 to 1.2 GB |
| column | 10 | 256 | 393,216 | 4,327,586 | 0.02 s | 0.06 to 0.07 s | 0.33 to 0.35 s | 0.08 s | 39 MB | 0.6 GB |
| column | 10 | 512 | 1,572,864 | 12,587,202 | 0.04 s | 0.23 to 0.26 s | 0.78 to 0.87 s | 0.18 to 0.23 s | 107 MB | 1.4 GB |
| column | 10 | 1024 | 6,291,456 | 44,834,946 | 0.12 to 0.13 s | 0.92 s | 2.55 to 2.77 s | 0.56 to 0.67 s | 369 MB | 4.2 GB |
| column | 30 | 128 | 98,304 | 2,163,858 | 0.01 to 0.02 s | 0.02 s | 0.18 to 0.19 s | 0.05 s | 21 MB | 0.8 to 1.6 GB |
| column | 30 | 256 | 393,216 | 4,327,586 | 0.02 s | 0.06 s | 0.32 to 0.36 s | 0.08 to 0.09 s | 39 MB | 1.4 GB |
| column | 30 | 512 | 1,572,864 | 12,587,202 | 0.04 s | 0.23 to 0.25 s | 0.77 to 0.87 s | 0.19 to 0.20 s | 107 MB | 2.5 GB |
| column | 30 | 1024 | 6,291,456 | 44,834,946 | 0.12 to 0.15 s | 0.94 to 0.98 s | 2.52 to 2.87 s | 0.57 to 0.70 s | 369 MB | 4.6 to 5.8 GB |

We observe that a block's prover grows by 1.9 to 3.6 times when N doubles and a
column's by 1.7 to 3.3 times, nearing the factor 4 of their pairs as N grows and
the fixed cost of a proof is amortised. The memory of the process of a
column chunk is mostly that of its pass of phase A and of the 726 boundaries it
commits, the chunk's own witness being of 45 million entries. The
block at N = 1024 and F = 30, the only row of one run, has a footprint of 28 GB and ran
under swap; over the eleven blocks of the whole run (Table 3) its prover took 60.6 to
93.5 s. The proof of a block is of 6.3 GB there, of which the sumcheck messages are
2.3 MB and the commitments 8 KB: the trivial commitment sends the committed
entries, the parameters the chunk reads and the cache.

Table 3 gives the whole of phase A at N = 1024 and F = 30, the evaluation run of
the plan, 1.12 · 10⁹ attention pairs. We proved it on the laptop cut by blocks, every
chunk verified as it was proven. The cut by columns is estimated from Table 2 and from
one run each of its other chunks at that size: the first part of a block, 10.5 s of
prover and 3.5 s of limbs for 136 million committed entries and a footprint of 7.8 GB;
the rest of a block, 7.9 s and 2.6 s for 105 million entries and 8.1 GB; and the last
block, 3.0 s and 0.8 s.

**Table 3: phase A at N = 1024 and F = 30, 8 threads.**

| Cut | Chunks | Committed entries | Advice | Limbs and multiplicities | Prover | Verifier | Proofs | Peak RSS / footprint |
|---|---|---|---|---|---|---|---|---|
| blocks, measured | 12 | 8,025,467,956 | 71 s | 237 s | 824 s | 129 s | 66.8 GB | 8.0 / 29.2 GB |
| columns, estimate | 199 | 1.06 · 10¹⁰ | 50 to 55 s | 234 to 241 s | 649 to 710 s | 145 to 168 s | 91 GB | 8.1 GB per chunk |

We observe that the whole one-time phase of the evaluation run is proven in 21 minutes
of wall-clock time on the laptop, the pass of phase A, the advice, the limbs, the prover
and the verification of every chunk included, i.e. in 81 minutes of single-core time
(4,853 s of user time). The cut by columns would take about as long (estimate), in 199
chunks of at most 8 GB each, which the laptop holds without swap. The proofs are of
67 GB, of which the sumcheck messages are 26 MB, and their verification takes a sixth
of the prover's time, most of it the hashing and the evaluation of the openings of the
trivial commitment, as for a query.

Table 4 gives the prover of the whole run per node type, from its cost sheet, and
Table 5 the constants of the sumcheck model of `cost_model.md` by node type, as in
`tabpfn.md`: `c_lookup` is the time of the trees of the table lookups per lookup,
`c_range` that of the trees of the range-check limbs per limb, `c_mm` that of the
matrix products per term of `matmul_sumcheck`, and `c_mul` that of the element-wise
and vanishing products per product.

**Table 4: phase A at N = 1024 and F = 30 cut by blocks, per node type.**

| Node type | Seconds | Share | Counts |
|---|---|---|---|
| range: the trees of the range-check limbs | 223.6 | 23.0% | 4.75 · 10⁹ limbs |
| batch: claims on one tensor | 139.2 | 14.3% | 1.23 · 10¹⁰ terms |
| multiplicity | 135.3 | 13.9% | |
| evaluate: the derived tensors | 98.6 | 10.1% | |
| commit: Merkle roots of the advice | 92.5 | 9.5% | 8.03 · 10⁹ entries |
| lookup: the trees of the table lookups | 71.4 | 7.3% | 1.26 · 10⁹ lookups |
| linear: the values of the terms | 63.4 | 6.5% | |
| product: the vanishing products | 44.7 | 4.6% | 1.12 · 10⁹ leaves |
| zerocheck | 38.5 | 4.0% | 2.26 · 10⁹ terms |
| hadamard: element-wise products | 20.4 | 2.1% | 1.51 · 10⁹ products |
| open, limbs, matmul, table | 44.6 | 4.6% | 1.96 · 10⁹ entries restricted |

**Table 5: the constants of the sumcheck model, by node type.**

| Constant | Phase A, whole run | One column chunk, N = 1024 | A query, N = 1024 (`tabpfn.md`) |
|---|---|---|---|
| c_lookup, per lookup | 57 ns | 47 ns | 106 ns |
| c_range, per limb | 47 ns | 47 ns | 185 ns |
| c_mm, per term | 0.54 ns | 1.24 ns | 1.96 ns |
| c_mul, per product | 25 ns | 12 ns | 50 ns |

We observe that the constants of phase A are near those of `logup.md`, 30 to 47 ns per
lookup on sites of 2²² to 2²³, as `tabpfn.md` predicted, and two to four times below a
query's, whose sites are too small to amortise their layers. Priced with them, the
counts of the model account for 38% of the prover, as for a query: the rest is the
batching of the claims, the multiplicities, the evaluation of the derived tensors,
the commitments and the values of the linear edges, which grow with the pairs too in
phase A, since the exponentials, remainders and selects of every pair are committed.

*The time per pair.* From N = 512 to 1024, one more pair costs 0.37 to 0.42 µs of
prover in a chunk of one column, at both F, and 0.64 to 0.69 µs in a chunk of one
block at F = 9, which also grows by the per-token work of its linear layers and
LayerNorms, of about 1 ms per token (estimate, from the first and last parts of a block
at N = 128 and 1024). With the limbs, the multiplicities and the advice, a pair costs
0.5 to 0.6 µs in a column chunk. This is below the 0.8 µs of a query at the margin
(`tabpfn.md`) and at the lower end, or below, of the 1 to 10 µs the plan assumed for
M6. More precisely, the plan assumed that time single-core, and these are times on 8
threads: over the whole run, phase A took 4,853 s of user time for 1.12 · 10⁹ pairs,
i.e. 4.3 µs of single-core time per pair, everything included and partly under swap.
As such, the plan's estimate of 20 minutes to 3 hours of single-core time for the
attention of the one-time phase is borne out in its lower half, at 81 minutes for the
whole phase rather than its attention alone.

*Against `qtab.cost`.* The counts of the whole run match those of `qtab.cost`
(`phase_a_builder` at N = 1024 and G = 15 on `zktfm-v2`, `deferred-64`, limbs of 20
bits) exactly on the attention products, i.e. 71,980,548,096 multiplications,
2,532,311,040 sumcheck terms and 208,207,872 range checks, on the 1,124,696,064 lookups
of the exponential, on the 138,412,032 of GELU and on the range checks of the softmax
and of the linear layers. They differ where the arithmetisations differ, as for a
query: two element-wise products per pair against three, the check beyond the table of
two limbs where the scores have more than 27 bits, one lookup of a tuple per LayerNorm
token against two, the GELU without products or range checks, and the shift of each
linear layer taken from the export, hence 927 million limbs against 1,103 million. The
weight multiplications differ by the 49,152 of the product with the selection of the
column embeddings, which the graph makes once rather than per row.

## On a cluster node

The acceptance of M6 is the run on the laptop of Table 3. The run on a cluster node,
which the plan's text of M6 asked for, is deferred to M8, on the final commitment, by
the decision recorded in the plan's budget of tests and measurements (Section 0): until
WHIR is in, its times and sizes are those of the trivial commitment and decide
nothing. We did not submit any job. `scripts/prove_offline_rorqual.sbatch` is ready for
it. It proves a run on Rorqual as a job array: each task proves the chunks of the cut
whose index is its own modulo the number of tasks, after its own pass of phase A and
its own commitments, verifies each against the statement, and prints the digests of
the statement and of `com_KV`. By default it proves the evaluation run, PhishingWebsites
at N = 1024, cut by columns, in 25 tasks, 24 of 8 chunks and one of 7, on 16 cores and
32 GB each, with a walltime of one hour; it needs `params.safetensors` and
`run_PhishingWebsites_s0_N1024.safetensors` of the v2 exports under `EXPORT` on the
cluster, and `~/zktfm` there staged again from the commit to be run, its dependencies
fetched again on the login node. The run is complete when every task exits 0, every
task printed the same digest of the statement and of `com_KV`, which the commands of
the script's header check, and the CSV of the tasks has one row per chunk of the cut.
A failed task is run again alone with the number of tasks it had, e.g.
`TASKS=25 sbatch --array=3`, since an array of one task would otherwise take every
chunk from its index on. With the times of Table 2 a task is of a few minutes
(estimate), and the whole array of about 400 cores. Each task builds the crate in its
own node-local directory, about 2 minutes on 16 cores. The cut by blocks needs a
footprint of 28 GB per chunk and runs as 12 tasks with `--mem=64G`.

## What M6 leaves

The one-time phase is proven on the laptop, not on a cluster node: that run is
deferred to M8, under WHIR, and its script is ready. The commitment is still trivial,
so that the proofs are of 67 GB at N = 1024 and F = 30, each block chunk opening the
parameters it reads and the whole cache. WHIR at M7 replaces the openings, of the
cache, the boundaries and `com_X` too; the boundaries are committed tensors of the
statement and must go behind the same trait. The prover holds the whole witness of a
chunk, so that a block at N = 1024 and F = 30 has a footprint of 28 GB: freeing each
derived tensor once its claims are reduced, or a finer cut, would bound it, and the cut
by columns already does, at 8 GB per chunk. The limbs and multiplicities add 29% to
the prover's time, the lookup of each tuple in its table being the cost, which M8 can
take up with the settings of Table 1c. The single sweep fits the laptop at N = 128 only
and is to be measured on a node. The cut by columns pads the six heads of an
attention to eight, a third more pair entries than the cut by blocks at C = 16. There
is no `verify` subcommand: a proof has no serialised form yet, and `prove-offline`
verifies each chunk in its own process. There is no grinding and no zero-knowledge
mask. The next milestone is M7, the WHIR adapter, which makes the proof sizes and the
verifier times of both phases real.

*Later.* A proof has a serialised form and a `verify-offline` since `speed.md`,
Section 3, and since its Section 8 the statement of a cut is prepared once
(`prove-offline --prepare`) and the processes of the chunks prove against it
(`--prepared`).
