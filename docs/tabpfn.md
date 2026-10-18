# The online phase (M5)

This note closes milestone M5 of `docs/plan.md`. The module `tabpfn` maps the integer
model of `model` to the graph prover of `gkr` and proves the online phase: a query,
i.e. phase B of one test row, against the parameters committed once under `com_W` and
the cache of a training set committed under `com_KV`. The code is
`src/tabpfn/setup.rs` for the two commitments and the tables, `src/tabpfn/query.rs`
for the graph of a query, `src/tabpfn/advice.rs` for its witness from the model, and
`src/tabpfn.rs` for the statement, the prover and the verifier. The graph prover
gained a relabeling edge, tables committed with the parameters and commitments made
outside a proof; `sumcheck::batch` fills the weights of claims on slices of one
tensor slice by slice; `model` exposes the statistics of a LayerNorm token. The tests
are the unit tests of each file and `tests/tabpfn.rs`, and the tools are the
subcommands `commit-params` and `prove-online` of `src/main.rs`. Every number below
comes from `cargo test`, from `cargo test --release -- --ignored` and from
`cargo run --release -- prove-online` under `/usr/bin/time -l`, run on the
development machine, an Apple M3 with 8 cores and 16 GB, with 8 rayon threads,
against the v2 exports of `../quantization_experiments/exports/v2`. We did not run on
a cluster node.

## The statement

The statement of a query is `logits = PhaseB(W, KV, x)` (plan, Section 2). The
verifier holds `com_W`, `com_KV`, the model inputs `x` of the test row and its 10
logits, and accepts or rejects; the predicted class is the argmax, which it computes
itself.

*The parameters.* `com_W` commits to every integer the setup fixes, each as its own
tensor: the pre-shifted weights `(out, in)` and the biases of the 124 linear layers,
the column embeddings `(group, lane)`, and the value columns of the attention
exponential and of GELU over their padded rows. These are 131 tensors of
14,179,088 padded entries, committed in 0.19 s. (Since M7, 2026-10-18, `whir.md`:
`com_W` is two views of these tensors, one commitment to them all and one per part,
whose digest binds both, and which a verifier trusts with their views proof.) A query opens the tensors it reads
instead of committing them again, and the verifier no longer evaluates the large
tables: a claim on a column of a table, which the lookups return, is a claim on a
parameter, opened like the weights. Two small tables stay public constants of the
arithmetisation, evaluated by the verifier: the 15 rows of the powers of two of the
LayerNorm and the remainders `[0, 192)`. The range tables have no value column. The
digest of `com_W` binds the configuration, every name, layout and commitment, and the
metadata of the parameter file which the graph is built from: the architecture, the
formats, the LayerNorm constants, the table sizes and shifts, the shift and shape of
every layer and the calibrated clamp of every site, each field prefixed by its length.
A verifier which trusts the checkpoint holds this digest. It recomputes it from the
metadata, the layouts the metadata fixes and the commitments it is given, rejects a
proof whose digest is not the trusted one, and binds the digest in the transcript
before any challenge.

*The cache.* `com_KV` is one tensor `(kv, block, column, key, dim)`, the head-0 keys
and values of the 12 blocks, as Section 3.5 of the plan has it. The last block caches
the target column only, which the tensor stores at the column `C − 1` it has in the
other blocks, the other columns of that block being zero. At N = 1024 and C = 16 it is
of 16,777,216 padded entries, of which 11,599,872 are cached values, and its commitment takes
0.17 to 0.25 s. A query reads the keys or the values of block `i` as the slice of the
cache at `(kv, block) = (0 or 1, i)`. A claim on a slice is a claim on the cache at a
point whose coordinates on `kv` and `block` are 0 or 1, and the 24 claims of a query,
two per block, are batched into one opening. The digest of `com_KV` binds its
commitment with the sizes of the cache, i.e. N and C, and the verifier checks and
binds it as it does the digest of `com_W`.

*The public inputs.* The prover and the verifier both build them from the row: the
features on the `G` feature columns and the targets on the target column, zero
elsewhere, the one-hot of the target column, and the selection of the first `G` rows
of the column embeddings. The verifier commits to them itself. (Since M7, 2026-10-18,
`whir.md`: the verifier holds them as public values, binds their digest and evaluates
them at their claims, and commits nothing.) The model clamps its
inputs to their sites, 19 bits for the features and 17 for the targets, and the graph
does not; the verifier therefore checks each public input against its clamp, and the
number of targets against the target embedding. An input outside its clamp would be
another function, and one of 40 bits would wrap past p.

## The graph of a query

The graph is the arithmetisation of Section 5 of the plan under v2, as amended at M3
and M4, on the patterns of `gkr::toy`, with one qualification given below. The
tensors of a row are over its `C = G + 1` columns, with `lane` the 192 lanes of the
stream (padded to 256), `hidden` the 768 of the MLP (padded to 1024), and `head` and
`dim` the 6 heads of 32 lanes a head split makes of `lane`. It depends on N and G and
not on the values of the row: at G = 15 it has 2,837 nodes, 604 zero-checks and vanishing
products and 1,232 lookup sites in 26 instances, one per table.

*The embedding.* The features' tokens and the target's token are computed on all
`C` columns, from the public inputs which are zero off their column. The target's
bias is added at its column only, by an element-wise product with the public one-hot,
and the column embeddings are the product of the public selection and the committed
embeddings `(group, lane)`. As such, the embedding is three linear layers on the
`(column, lane)` stream and no concatenation, at the price of a few rows of zeros.

*The blocks.* The feature attention of a block is batched over the heads. Its
queries, keys and values leave their linear layers as `(column, lane)`, are split
into `(column, head, dim)` and transposed to `(head, column, dim)`, so that the head
leads both operands of the scores and of the weighted sum, as the grouping of the
instances needs. The item attention reads the block's keys and values from the cache
and is batched over the columns, with the six query heads as the free axis of the
queries: the scores of column `c` are the product of its queries `(head, dim)` with
its keys `(key, dim)`, and the shared operand of the plan needs no instance axis of
its own. Each attention has the deferred softmax and division of v2: the committed
maximum and its vanishing product over the real keys, the 7-bit remainder of the
exponential index in its own table, the select of the pairs beyond the table as the
third column of the exponential table, the lookup of `(ι, e, σ)`, the range check of
`σ · (h − 2¹⁶)`, the row sums, the weighted sum of the raw exponentials and the
division per output. The LayerNorms, the MLPs with their GELU lookup and the
residual additions follow, the LayerNorm with the relations of Section 5 as amended
at M3: the variance range-checked, the remainder of the mantissa checked directly,
the even exponent looked up at `s / 2`, the reciprocal square root by `r − 1 ∈ [0, 2²⁰)`
and two differences of 46 bits. The last block keeps the target column only, as a
column axis of size 1, and the head reads that token.

*The relabelings.* A head split, a transpose, the slice of a tensor at an index of
some axes and an axis of size 1 are one edge of the graph, the relabeling. Output
variable `j` is an input variable `vars[j]`, and the other input variables are set to
0 or 1. Since the output agrees with the input polynomial at the mapped point on the
whole hypercube, a claim on the output is the claim on the input at that point, with
no sumcheck and no message. The builder checks that a reshape keeps the real
positions, with the tags of `poly`, and that a slice is at a real index.

*The proven function.* Four kinds of site have no range check. The residual additions
and the rescales which a lookup follows are the plan's (Section 3.8, item 3): the
quotients of the linear layers before a GELU are bounded by the lookup to the 20 bits
of the table rather than by their clamp of 18 or 19 bits. The scores have no check
under v2 (plan, Table 2), and the embedding's addition of the column embeddings is an
addition like the residuals. As such, against a malicious prover, the proven
statement is v2 without the clamps of those sites. It agrees with v2 wherever they do
not clip, which they never do on the exported runs (`model.md`). For an honest
prover, a clip shows in one of two ways. At the scores or at the GELU inputs, the
model's clamped output disagrees with the advice computed beside it from the
unclamped products, and the prover stops. At a residual or at the embedding's
addition, the graph's sum is the unclamped one while the LayerNorm witnesses come
from the model's clamped input, and the verifier rejects the honest proof.

## The advice

Phase B of the row runs through `model::forward` with a sink which keeps every traced
tensor. The advice which the model outputs is read there: the quotients of the linear
layers, the exponentials, the attention outputs, the GELU outputs and the LayerNorm
outputs. The advice which the model computes and drops is computed beside it in
integers and checked against what it outputs. Each remainder comes from the
accumulator and is checked through its quotient, the maxima, exponential remainders
and selects come from the scores and are checked against the exponentials, each
division remainder is checked in `[0, S)`, and the LayerNorm witnesses come from
`model::layernorm_stats`, the routine the model's own LayerNorm now calls, and are
checked against its output. The scores are recomputed from the quotients of the
queries and keys and checked against the model's, which clamps them. Nothing is
computed in floating point. The advice of a query at N = 1024 and C = 16 takes 0.53
to 0.58 s with the limbs and multiplicities which `gkr::complete` derives.

## What wiring the model showed

No relation of Section 5 as amended at M3 and M4 turned out unsound when wired to the
model, and every class of advice is rejected at the relation which binds it (see
Acceptance). Three points of the plan were incomplete, one of them on what binds the
statement.

*The digest of `com_W` must bind the metadata.* The graph of a query is built from
the public metadata of the parameter file as much as from the committed tensors: the
shift of each rescale and the width of each range check are coefficients and tables of
the graph. The configuration hash of the export does not cover them, since the
clamps are calibrated after it. More precisely, a verifier which holds the
commitments only could be handed a parameter file with the same tensors and another
shift at one layer, i.e. another statement, and would verify proofs of it: with the
shift of `head.out` one bit larger, the commitments of `com_W` are byte for byte the
trusted ones and a proof of the halved logits verified. The digest now binds the
metadata, and the verifier recomputes it from the parameter file it is given and
rejects a mismatch before any sumcheck. `statement_binding` runs this forgery, which
is now rejected on the digest, and checks that a verifier which trusted the other
checkpoint would accept it, i.e. that the digest is what tells the two statements
apart.

*The variance has no calibrated width in the export.* Section 5 range-checks the
variance to "the 36 bits of its calibrated width", but the parameter file has no
width for it. We take 36 bits and `s_max = 12` as constants of the arithmetisation.
They are bound by the description of the graph, which the transcript observes first,
and not by the digest of `com_W`. This is a completeness matter only: the
variance of the exported runs is of at most 7.5 · 10⁹, i.e. 33 bits (`model.md`), and
a row whose variance reached 2³⁶ could not be proven, which the advice reports.

*The proven function has no clamp at the scores and at the embedding's addition.*
The plan names the residual additions and the rescales a lookup follows; the scores,
whose check v2 drops, and the addition of the column embeddings are the two sites it
does not name (see the qualification above). The public inputs, which the model clamps
too, are checked by the verifier.

Two further changes are not findings but are worth recording. The claims of a query
on the cache are at points with Boolean coordinates on `kv` and `block`, and the
batch driver built a dense equality table of 2²⁴ entries for each of the 24. Their
weights vanish outside one slice each, which the driver now fills alone, with the
same polynomial and the same proof: this halved the batch of the cache, from 0.61 to
0.28 s at N = 1024 and C = 16. And one instance per site, the alternative grouping of
Table 1c, is ten times slower for a query, since each of the 1,232 sites then pays a
whole table (Table 4).

## Acceptance

`cargo test` runs 79 tests in 2 min 53 s of wall-clock time, compilation included,
of which the proof of a query of the small case takes 84 s in the debug build and the
new unit tests of `gkr` and `sumcheck` under a second. The six ignored tests of
`tests/tabpfn.rs` pass in 163 s under `cargo test --release --test tabpfn --
--ignored`, and the whole ignored set passes in 9 min 52 s under
`cargo test --release -- --ignored`, of which 380 s are the model's checks of M1,
which now cover the four exports of this milestone too. `cargo fmt --all --check`
and `cargo clippy --all-targets -- -D warnings` pass.

The unit tests check the pieces. `relabelings` splits a `(3, 6)` input into heads,
transposes it and slices it at an index, checks the values against the input, refuses
a split which changes the real positions and a slice past the real ones, and rejects
a changed input and a changed output. `exact_rescale_is_refused` checks that the
builder refuses a rescale by 2⁰, whose remainder would be checked to one bit and leave
the quotient free by one. `committed_table` looks up pairs in a table
committed as a parameter; a prover which proves against a table with one entry
changed, under the commitment to the true one, passes every sumcheck and is rejected
at the opening of the column, and the same proof verifies against the commitment to
its own table. The test of the batch driver checks the weights filled slice by slice
against the dense sum, for four claims of Boolean prefixes of two lengths, two of
them on one slice.

`small_case_query` proves and verifies the first test row of the small case; since
M6 it is `#[ignore]`d under the budget of the plan, and `cargo test` runs
`small_case_query_relations` instead, which checks every relation of the same graph
on the same advice directly (`offline.md`). The
statement's logits are the export's, the two transcripts end in the same state, and
the cost sheet counts one exponential lookup per pair, one GELU lookup per hidden
value and one powers-of-two lookup per LayerNorm token. It also checks that the
digest of `com_W` follows from the commitments and the metadata and that it changes
with a clamp or a shift. `evaluation_runs` proves and verifies the first and the
last test row of each of the six runs of `exports/v2`, with the same checks.
`settings_verify` proves the small case with the quotients reduced through, the
residual stream cut, limbs of 16 bits and one instance per site.

`mutations_are_rejected` changes one real entry of one tensor of each of 45 classes
of advice by one, with the forging prover of M4: the limbs and the multiplicities are
derived from the changed advice, a value outside its range gets limbs which recompose
to it, a tuple outside its table is left out of the multiplicities, and the forger
claims the logits its witness implies, against the true `com_W` and `com_KV`. The
verifier must reject at a named relation. The classes are the quotients and
remainders of the embedding, of the queries, keys, values and output projection of
the feature attention, of the queries and output projection of the item attention,
of both layers of the MLP and of both layers of the head; the maximum, the exponential, its remainder and select, the division
quotient and remainder of both attentions; the eleven LayerNorm witnesses, its output
and remainder; the GELU outputs of a block and of the head; the maximum and the
exponential of the last block, its last LayerNorm and the logits. The tensors which a
lookup binds are rejected at that lookup: the maxima, exponentials, remainders,
queries and keys at the exponential's, the select of a pair beyond the table set to
0 there too, since its index is then past the table, the select of an item pair within the table at the
range check of `σ · (h − 2¹⁶)`, the exponent and the powers of two at theirs, the
GELU outputs and the quotients of the layers before a GELU at the GELU's, the
reciprocal square root and a mantissa remainder at
the top of its range at their range checks. The others are rejected at their
zero-check: the quotients and remainders at their rescale, including the embedding's
quotient, whose consumers are the accumulators of committed quotients, the division
quotients and remainders at the division, and the mean, the variance and the mantissa
with their remainders at theirs. A limb is rejected at its recomposition and a
multiplicity at its instance.

`cache_and_parameters_are_bound` runs the model on another cache, one key of block 3
changed, and on other parameters, one weight of the item output projection of block 3
changed, and builds the advice from that pass. Every relation holds, and the verifier
rejects at the opening of the cache against `com_KV` and at the opening of the weight
against `com_W`. The proof made on the other cache verifies against the commitment to
that cache, i.e. `com_KV` is what binds the training set.

`vanishing_product_binds_the_maximum` raises the maximum of one row of the feature
attention by one and every exponential remainder of the row with it. The index, the
exponentials and the logits are unchanged and every lookup holds, so that only the
vanishing product sees that the maximum is no score of the row, and it rejects at
`product block0.feature.max`. `statement_binding` verifies an honest proof with other
features, other targets and other logits, which are rejected, refuses a public input
outside its clamp and a wrong digest of `com_KV`, and runs the forgery of the shifted
metadata described above.

## Measurements

Table 1 gives the query of the first test row of each run under the default
settings: every quotient committed, limbs of 20 bits, one instance per table. Each
row is three runs, and the ranges are over them. F = 10 is cmc, of 9 features in 5
groups (C = 6), and F = 30 is PhishingWebsites, of 30 features in 15 groups (C = 16);
the runs at N = 256 and 512 were exported for this milestone with
`export_zktfm.py --config zktfm-v2 --skip-params`, and their model is bit-exact with
their trace under `check-model`. The advice includes the limbs and the
multiplicities; the prover's time covers the evaluation of the derived tensors, the
commitments to the advice, the constraints, the sweep and the openings, and excludes
`com_W` and `com_KV`, which are made once.

**Table 1: a query against N training rows, 8 threads.**

| F | N | Pairs | Committed entries | Advice | Prover | Verifier | Proof | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| 10 | 128 | 53,868 | 6,966,411 | 0.15 to 0.17 s | 1.56 to 1.60 s | 0.83 to 0.85 s | 168 MB | 0.89 to 0.90 GB |
| 10 | 256 | 105,324 | 7,370,891 | 0.17 s | 1.67 to 1.70 s | 0.86 to 0.88 s | 180 MB | 1.02 GB |
| 10 | 512 | 208,236 | 8,179,851 | 0.20 s | 1.82 to 1.86 s | 0.90 to 0.91 s | 203 MB | 1.20 GB |
| 10 | 1024 | 414,060 | 9,797,771 | 0.26 to 0.28 s | 2.08 to 2.13 s | 0.98 to 0.99 s | 249 MB | 1.62 to 1.63 GB |
| 30 | 128 | 152,928 | 8,810,643 | 0.26 s | 2.03 to 2.07 s | 0.98 to 1.02 s | 192 MB | 1.10 GB |
| 30 | 256 | 288,864 | 9,616,531 | 0.30 to 0.31 s | 2.17 to 2.29 s | 1.03 to 1.06 s | 215 MB | 1.28 to 1.29 GB |
| 30 | 512 | 560,736 | 11,228,307 | 0.38 s | 2.37 to 2.44 s | 1.11 to 1.17 s | 261 MB | 1.72 to 1.73 GB |
| 30 | 1024 | 1,104,480 | 14,451,859 | 0.53 to 0.58 s | 2.79 to 2.99 s | 1.25 to 1.26 s | 354 MB | 2.50 to 2.89 GB |

We observe that a query is proven in 1.6 to 3 s and verified in 0.8 to 1.3 s, and
that both grow slowly with N: from N = 128 to 1024 the pairs are multiplied by 7.2
and the prover's time by 1.4 at F = 30. The prover is dominated by work which a
proof pays once whatever N, as Table 2 shows. The proof is the openings of the
trivial commitment: of the 354 MB at N = 1024 and F = 30, the sumcheck messages are
3.7 MB and the commitments 50 KB, and the openings carry the 14 million committed
entries, the parameters the query reads and the 16.8 million entries of the cache.
The verifier's time is that of the openings too, which it hashes and evaluates. The
runs of the other datasets fit the same picture: phoneme (F = 5, N = 128) in 1.24 to
1.26 s, pendigits (F = 16, N = 1024) in 2.87 to 3.41 s, and the small case (N = 40,
C = 10) in 2.01 to 2.06 s.

Table 2 gives the prover of the query at N = 1024 and F = 30 per node type, from the
cost sheets of the three runs, averaged. The total of 3.00 s includes the 0.14 s of
the limbs and multiplicities, which the advice derives.

**Table 2: the query at N = 1024 and F = 30 per node type, mean of three runs.**

| Node type | Seconds | Share | Counts |
|---|---|---|---|
| range: the trees of the range-check limbs | 0.811 | 27.1% | 4,399,482 limbs |
| batch: claims on one tensor | 0.667 | 22.3% | 3.07 · 10⁷ terms |
| table: the trees of the tables | 0.506 | 16.9% | 5,321,204 rows |
| commit: Merkle roots of the advice | 0.272 | 9.1% | 14,451,859 entries |
| evaluate: the derived tensors | 0.154 | 5.2% | |
| lookup: the trees of the table lookups | 0.133 | 4.4% | 1,241,715 lookups |
| multiplicity | 0.130 | 4.3% | |
| zerocheck | 0.088 | 2.9% | 2,261,944 terms |
| product: the vanishing products | 0.071 | 2.4% | 1,104,480 leaves |
| hadamard: element-wise products | 0.055 | 1.8% | 1,484,031 products |
| matmul | 0.045 | 1.5% | 2.50 · 10⁷ entries restricted |
| open, linear, limbs | 0.063 | 2.1% | |

We observe that the range-check limbs are the first item, as `field_choice.md`
predicts for the one-time phase, and that the next two are costs a proof pays once
whatever N: the tables, whose 5.3 million rows are the range tables of up to 2²⁰ rows,
signed and unsigned, the GELU table of 2²⁰ and the exponential of 2¹⁷, and the batching of the claims on every tensor of several
consumers. The matrix products, the term the sumcheck model was designed around,
cost 45 ms for 2.5 · 10⁷ entries restricted. Per category, the softmax is 33% of the
prover, the table side 23%, the linear layers 13%, the LayerNorm 11%, the cache's
claims 7% and the attention products 6.5%.

Table 3 sets the counts of the prover against those of `qtab.cost` for the same
query (`phase_b_builder` with M = 1 on `zktfm-v2`, `deferred-64`, limbs of 20 bits),
per category of `results/p2_cost.csv`.

**Table 3: counts of the query at N = 1024 and F = 30, the prover against
`qtab.cost`.**

| Category | Count | Prover | `qtab.cost` |
|---|---|---|---|
| linear layers | weight multiplications | 92,677,632 | 92,621,952 |
| | range checks / limbs | 636,308 / 747,284 | 630,154 / 876,874 |
| attention products | multiplications, sumcheck terms | 70,686,720, 14,017,920 | 70,686,720, 14,017,920 |
| | products / range checks / limbs | 67,968 / 203,904 / 339,840 | 67,968 / 203,904 / 339,840 |
| softmax | lookups | 1,104,480 | 1,104,482 |
| | element-wise products | 2,208,960 | 3,313,448 |
| | range checks / limbs | 2,208,960 / 2,996,928 | 2,208,968 / 2,208,968 |
| GELU | lookups | 136,704 | 136,704 |
| | products / range checks | 0 / 0 | 546,816 / 136,704 |
| LayerNorm | lookups | 531 | 1,062 |
| | products / range checks / limbs | 308,511 / 209,745 / 315,430 | 206,559 / 208,683 / 317,007 |

We observe that the two agree on the terms which size the proof, the attention
products and the lookups of the exponential, and differ where the arithmetisations
differ. The embedding on all `C` columns and the product with the selection of the
column embeddings add 55,680 weight multiplications and 6,144 range checks.
`qtab.cost` sizes every remainder of a linear layer by one global shift, where the
prover takes the shift of each layer from the export, hence the limbs. A pair has two
element-wise products here, `σ · h` and the leaf of the vanishing product, against
three in `qtab.cost`, since the mask of the keys is a linear term of the graph, and
its check beyond the table is of the width of the scores less 7 bits, two limbs in
the blocks whose scores have 29 bits. `qtab.cost` counts four products and a range
check per GELU value, which a direct table does without, and two powers-of-two
lookups per LayerNorm token, which the graph makes one lookup of a tuple; in return
the LayerNorm output has one more product, by `2^((s_max − s)/2)`.

Table 4 gives the settings of Table 1c of the plan on the same query, one run each.

**Table 4: the query at N = 1024 and F = 30 under other settings, one run each.**

| Setting | Committed entries | Table rows | Prover | Verifier | Proof | Peak RSS |
|---|---|---|---|---|---|---|
| default | 14,451,859 | 5,321,204 | 2.79 to 2.99 s | 1.25 to 1.26 s | 354 MB | 2.50 to 2.89 GB |
| quotients reduced through | 13,800,579 | 5,321,204 | 2.83 s | 1.26 s | 349 MB | 2.88 GB |
| limbs of 16 bits | 12,829,426 | 1,392,888 | 3.09 s | 1.50 s | 342 MB | 2.77 GB |
| limbs of 12 bits | 13,378,104 | 1,188,094 | 3.42 s | 1.62 s | 347 MB | 2.78 GB |
| one instance per site | 539,111,639 | 531,290,498 | 28.4 s | 9.60 s | 4,559 MB | 3.41 GB |

We observe that limbs of 20 bits are the fastest for a query despite their table of
2²⁰ rows: limbs of 16 bits divide the table side by 3.8 but add 279 lookup sites and
their limbs and recompositions, and the prover is 3 to 11% slower. Reducing the
quotients through saves 4.5% of the committed entries and nothing measurable in time.
One instance per site is ruled out for a query.

## The cost model

The plan fits the constants of the sumcheck model of `cost_model.md`,
`c_mm · matrix-product terms + c_mul · element-wise products + c_lookup · lookups +
c_range · limbs`, from the model's own proofs (Section 8). A least-squares fit of the
four constants on the totals of the eleven queries is meaningless: the four counts
grow together with the pairs, and the solution has negative constants. We fit them
instead by attributing time to node types, i.e. `c_lookup` is the time of the trees
of the table lookups per lookup, `c_range` that of the trees of the range-check limbs
per limb, `c_mm` that of the matrix products per term of `matmul_sumcheck`, and
`c_mul` that of the element-wise and vanishing products per product. Table 5 gives
them at the largest query and their range over the eleven.

**Table 5: the constants of the sumcheck model, by node type.**

| Constant | N = 1024, F = 30 | Over the eleven queries |
|---|---|---|
| c_lookup, per lookup | 106 ns | 106 to 317 ns |
| c_range, per limb | 185 ns | 185 to 573 ns |
| c_mm, per term | 1.96 ns | 1.96 to 4.88 ns |
| c_mul, per product | 50 ns | 50 to 225 ns |

We observe that the constants fall with the size of the query, since a site's tree
has a cost per layer which a small site does not amortise: the sites of a query hold
10¹ to 10⁵ lookups, against 2²² for the 30 to 47 ns of `logup.md`. More precisely,
the model with these constants prices only the work it names. Priced on the counts of
`qtab.cost`, it accounts for 39% of the query at N = 1024 and F = 30 and for 10 to
31% of the others. The rest is what a proof pays besides, i.e. the table side and the
multiplicities, the batching of claims, the commitments and the evaluation of the
derived tensors, which the model leaves out by design (`cost_model.md`, C2).

What the model does predict is the cost of one more pair. From N = 128 to 1024 at
F = 30, a pair adds 1 lookup, 2.72 limbs, 2.0 element-wise products and 12.7
matrix-product terms, and 797 ns of prover time; priced with Table 5, the same counts
come to 736 ns, i.e. 92% of it. This is the per-pair count of `field_choice.md`,
Table 1, of 1 lookup, 3 products and 2 range checks, in a prover. As such, the time
per pair of a query is of 0.8 µs on the M3 at the margin, the lower end of the 1 to
10 µs the plan assumed for M6, and of 2.5 µs on average at N = 1024 and F = 30, where
the fixed costs are still a third of the prover. Over the eleven queries the prover
is `1.12 s + 51 ms · C' + 56 µs · C' · N'` to within 4.4%, phoneme excepted at
8.4%, with `C'` and `N'` the padded columns and training rows. The first term is the
tables and the per-proof costs, the second the per-token work of the twelve blocks,
and the third the pairs and the cache.

## What M5 leaves

The commitment is still trivial, so that a query's proof carries the parameters it
reads and the whole cache, 354 MB at N = 1024 and F = 30, and the verifier hashes and
evaluates them; WHIR at M7 replaces the openings, and the cache, one polynomial with
the block among its variables, is opened once for the 24 claims of a query, which
the batch already reduces to one. The verifier still builds the graph from the
parameter file, which the digest of `com_W` binds, including the exponential and GELU
tables, whose shape `build` reads and whose range it checks; it evaluates none of
their values, which it opens against `com_W`. The variance of the LayerNorm has no calibrated width in the export, and the
arithmetisation takes 36 bits; the export should carry it, as it carries the clamps.
The proven function has no clamp at the residual additions, the embedding's addition,
the scores and the linear layers before a GELU, and agrees with v2 wherever those
clamps do not clip. A query proves one test row; a batch of M rows would add an
axis of M to every tensor of the graph, and the openings of several queries against
one cache can be batched, which is the amortisation of M7. About a third of the
prover of a query is fixed cost at N = 1024 and F = 30, and most of it below: the
table side, the batching of the claims of every
tensor of several consumers, which is a pass over the tensor, and the commitments.
The time per pair of the one-time phase, whose sites are of millions of lookups, is
to be measured at M6 and should be nearer the constants of `logup.md` than those of
Table 5 (estimate). The cache is taken from the export, i.e. it is committed but not
proven: the proof that it is the image of the training set is M6, which commits it
under the same layout. There is no grinding and no zero-knowledge mask. The next
milestone is M6, the one-time phase, which proves `com_KV` from the committed
training rows with the cut set of Section 3.6 of the plan.
