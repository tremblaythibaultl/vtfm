# The graph prover (M4)

This note closes milestone M4 of `docs/plan.md`. The module `pcs` holds the
commitment trait and the trivial commitment, a Merkle root over the values opened by
sending the values. The module `gkr` holds the graph of tensor operations, the commit
policy, the claim manager, the prover and the verifier, and the attribution of the
prover's work per node type and per site. Its acceptance test is a toy model, one
block of v2 in miniature on 2¹² tokens, which is proven, verified and rejected under a
mutation of any advice tensor. The code is `src/pcs.rs` and `src/pcs/trivial.rs` for
the commitment; `src/gkr/graph.rs` for the graph and its builder,
`src/gkr/witness.rs` for the prover's evaluation of the graph, `src/gkr/proof.rs`
for the prover and the verifier, `src/gkr/cost.rs` for the cost sheet and
`src/gkr/toy.rs` for the toy. The element-wise product of two tensors is a new driver
of `sumcheck`, `src/sumcheck/hadamard.rs`, and `poly` gained the projection of a
layout onto a sub-layout and the broadcast of a tensor. The tests are the unit tests
of each file and `tests/gkr.rs`, and the tool was the subcommand `prove-toy` of
`src/main.rs`, removed after `64e8ea0` (the toy itself remains, as the test bed of
`tests/gkr.rs`). Every number below comes from `cargo test`, from
`cargo test --release --test gkr -- --ignored` and from
`cargo run --release -- prove-toy` under `/usr/bin/time -l`, run on the development
machine, an Apple M3 with 8 cores and 16 GB, with 8 rayon threads. We did not run on a
cluster node.

## The graph

A statement is a graph whose nodes are tensors, each with a layout, a cost category
and a site. A node is of one of four sorts. It is committed outside the proof, an input
under `com_X` or a parameter under `com_W`; or committed in the proof, as advice, as a
limb of a range check or as the multiplicities of a lookup instance; or public, the
mask of a layout, which the verifier evaluates in closed form; or derived by one edge
from earlier nodes. There are four edges:

1. a linear combination, whose terms are tensors on a sub-layout of the output,
   repeated over the other axes and possibly multiplied by the mask of some of them,
   and whose constants are scalars times a mask. A residual addition, a bias, the
   difference between a broadcast maximum and the scores, and a quotient reduced
   through are of this form, and a claim on the output reduces to one claim per term
   with no sumcheck, since a product of multilinear polynomials in disjoint variables
   is multilinear;
2. the element-wise product `a(x) · b(x_S)`, `b` on a sub-layout of `a`, which is not
   multilinear in the shared variables and is the degree-three sumcheck of
   `sumcheck::hadamard`;
3. Thaler's matrix product of `sumcheck::matmul`, with the instances grouped by powers
   of two;
4. the sum over one axis, which is the half point of `sumcheck::tree` and costs nothing.

The constraints are the relations the committed tensors must satisfy: the zero-checks
of linear relations between tensors of one layout, the products over an axis which
vanish, and the lookup sites, which `logup` groups into instances under the grouping
policy of Table 1c of the plan. A constraint has a name, e.g. `attn.div` for the
division or `ln.var:range.limb1` for a limb, which a rejection carries. A range check is
a lookup per limb and, for several limbs, the zero-check of their recomposition. The
builder appends the nodes in topological order, so that a node's inputs precede it,
and it records the structural counts of every operation in the columns of `qtab.cost`
as it goes. It refuses a graph with a committed tensor which nothing reads, since such
a tensor would be advice which no relation binds; a product whose operand is named
after another node than its own, since the claims a product returns are filed by name;
and two different tables of one name.

*The instances.* A product whose instance count is not a power of two is split into
groups of powers of two, the binary decomposition of the count from the largest group,
so that 96 instances are 64 and 32 and 3 are 2 and 1. The instance axis leads both
operands, so that a group is a contiguous slice. A claim `C(r_i, r)` on the output is
`Σ_j eq(p_j, r_i^top) · C_j(r_i^low, r)` over the groups, `p_j` being the top bits of
the group's first instance. The prover sends the values `C_j(r_i^low, r)`, the verifier
checks the combination, and each group runs its own product, whose claims on the
operands are claims on the whole operands at the point with `p_j` in front. The padded
instances enter no sumcheck. As such, the product is defined as zero on the padded
instances, and the prover's evaluation of the graph computes it so.

*The commit policy.* A node has a tensor class, and the policy says, per class,
whether it is committed or reduced through. The rescale quotients are the class the
plan singles out. Committed, a quotient is advice under the zero-check
`acc − 2^s q − r = 0`. Reduced through, it is the linear expression `(acc − r) / 2^s`
of the accumulator and the remainder, its claims become claims on them, and its
zero-check disappears. A derived node of a class in the cut set is committed: its
claims are batched and opened, and its definition is still proven once, by reducing
the same batched claim through its edge. The default is every quotient committed and
no other cut, which is the per-block cut on a graph of one block. The tests run the
quotients reduced through and cut every class of derived tensor of the toy: the
activations, the scores, the residual stream and the quotients reduced through.

*The padding.* The relations read the padded positions, e.g. a sum over the lanes of a
LayerNorm, the contraction of a product or the recomposition of limbs, while the
lookups read the real positions only. A committed tensor which no edge defines, i.e. an
input, a parameter, advice, a limb or a multiplicity, must therefore be zero off its
real positions, and the verifier asks the opening to show it. A committed derived
tensor is pinned there by its definition, which the proof reduces through, and may be
nonzero, e.g. the difference of the scores with a maximum repeated over the padded
keys. The verifier reads which case applies from the graph, never from the proof.

## The walk

The prover and the verifier walk the graph in the same order, fixed by the graph
alone:

1. bind the statement in the transcript, i.e. a digest of the description of the
   graph, the commitments to the inputs and the parameters and a digest of the public
   outputs, and then the commitments to the advice, so that every later challenge
   follows them;
2. prove the constraints: the lookup instances, each of which samples its `α` and `β`,
   then the zero-checks and the vanishing products in their order;
3. put a claim on each output at a random point, which the verifier evaluates from
   the public output itself;
4. sweep the nodes from the last to the first;
5. open every claim the sweep kept against its commitment.

In the sweep, the claims on a node are batched into one by the `batch` driver when
there are several. The claim on a derived node is reduced through its edge, the claim
on a committed node is kept for its opening, and a committed derived node is both. A
claim on a mask is checked by the verifier in closed form, and a claim on a value
column of a table, which the lookups return, against the public table. Since a node's
consumers come after it, the sweep reaches a node once all its claims are known; this
is the claim manager, a list of pending claims per node. It refuses a claim on a node
the sweep has passed, which would never be discharged, and both sides check that no
claim is left when the sweep ends. The verifier rejects a proof which leaves a
committed tensor unopened. The zero-check samples its own `ρ` and the lookups their
own challenges, which is sound here since every commitment is bound in step 1, before
any constraint; the order of the constraints among themselves is free, and the lookups
come first so that a tensor which a lookup binds is rejected at that lookup.

The prover takes a complete witness, i.e. a value for every committed tensor, and
computes the derived tensors by evaluating their edges in node order. It never checks
a relation: a value which breaks one reaches the verifier, which is what the soundness
tests rely on. The honest limbs and multiplicities are derived from the given advice by
`complete`, which is the step that fails on a value outside its range or a tuple
outside its table, exactly as `logup::multiplicities` does.

*The commitment.* The trait is shaped after `MultilinearPcs` of `p3-commit`: a
commitment to a tensor, its binding in the transcript by the same call on both sides,
an opening at the point of a claim, and its verification against the layout, with the
check of the padding when the graph asks for it. The trivial commitment is a Merkle
tree under BLAKE2s-256 (`speed.md`, Section 4) with eight base-field elements per
leaf, the leaves and the inner nodes hashed under different prefixes. The opening is every value, and the verifier
rebuilds the root, checks the padded positions when asked and evaluates the polynomial
at the claim's point itself. (Since M7, 2026-10-18, `whir.md`: a commitment is to a
group of tensors, opened once per proof for every claim on it; the trivial commitment
is then a root per member, and WHIR commits the real positions only.)

## The toy

The toy is one block of v2: one deferred attention of one head within each group of
tokens, its residual addition, a LayerNorm, a two-layer MLP with a GELU table and its
residual addition. Its integers are those of `model::ops` on parameters built in
`gkr::toy`, i.e. random weights and biases, the queries and keys at 8 fractional bits,
a decaying exponential table of `2^K` entries indexed by `(max − score) >> 7` with a
trailing 0, a GELU-shaped table `⌊v (v + C) / 2C⌋` on `[−C, C]` with `C = 2¹²`, and the
LayerNorm constants of the model (`ε = 168`, a mantissa of 24 bits, `t = 31`). The
clamps are calibrated on the input as the model's are, one bit above the widest value
of a first pass, and the second pass is checked to clip nothing. The advice which the
model does not output is computed beside it in integers, and every value is checked
against the model's: each quotient against its linear layer, each division remainder
against `[0, S)`, each LayerNorm output against the model's, and the output of the
graph against the model's output. Nothing is computed in floating point.

The graph is the arithmetisation of Section 5 of the plan under v2, as amended at M3,
with one qualification. The residual additions are not range-checked (plan, Section
3.8, item 3), and the LayerNorm checks its mean and its variance but not its input, so
that the proven function has no clamp at the residual sites. It agrees with v2 wherever
the calibrated clamps of those sites do not clip, which the toy checks on its input and
which holds on every exported run (`model.md`). Per attention pair, the scores are a
product with no rescale; the difference `d = mask_key · m − s` with the committed
maximum `m`, which is `mask_key · (m − s)` since the scores vanish on the padded keys;
the exponential remainder `ρ`, committed and looked up in the table of 7 bits; the high
bits `h = (d − ρ) / 2⁷`, derived; the select `σ` and the index `ι = h + σ · (2^K − h)`,
the product `σ · h` being one element-wise product per pair; the lookup of
`(ι, e, σ)`; the range check of `σ · (h − 2^K)` to the width of the scores less 7 bits;
and the leaf `d + 1 − mask_key` of the vanishing product over the keys. The row sums are
a sum, the weighted sum is the product `e · V` of the raw exponentials, and the
division is the zero-check `O − y · S − ρ_o = 0` with `ρ_o` and `S − 1 − ρ_o`
range-checked and `y` range-checked to the clamp of the attention output. The LayerNorm
has the mean and the variance with their remainders range-checked in `[0, E)`, the
centred values `x1 − mask_lane · μ`, the mean range-checked to the clamp of the stream,
the variance range-checked to its calibrated width, the even exponent looked up at
`s / 2` in a table of `2^a`, `2^c` and `2^((s_max − s)/2)`, the mantissa checked into
`[2²², 2²⁴)` by two range checks of 24 bits, the remainder of the mantissa and
`2^c − 1 − ρ` checked directly, the reciprocal square root `r` by `r − 1 ∈ [0, 2²⁰)`
and the two differences of 46 bits, and the output rescaled by the fixed shift
`t + s_max/2 − f`. The first linear layer of the MLP checks its remainder only, since
the GELU lookup bounds its quotient.

Two sizes are run. The small toy has 3 groups of 5 tokens, 6 lanes, 10 hidden lanes, an
exponential table of 2⁶ entries and limbs of 12 bits, so that every axis is padded,
every instance count is grouped (3 as 2 and 1) and 24 of the 75 pairs fall beyond the
table. The acceptance toy has 64 groups of 64 tokens, i.e. 2¹² tokens and 262,144
pairs, 32 lanes, 64 hidden lanes, a table of 2¹² entries and limbs of 20 bits; 324 of
its pairs fall beyond the table.

## What wiring Section 5 showed

Four points of the plan were incomplete when wired up, one of them for soundness.

*Committed advice is zero off its real positions.* The plan does not say what holds
the padded positions, and the relations read them. More precisely, the queries and the
keys of one token changed to `2⁸` on a padded lane, with their remainders `−2^(8 + s)`
there and limbs which recompose, satisfy every rescale and recomposition, and no lookup
reads them; their product moves a real score by `2¹⁶`, i.e. by 1, and a prover which
runs the model on from that score satisfies every relation of the walk with an output
which is not the model's. The test `padded_advice_is_rejected` builds this forgery: a
commitment without the check of the padding accepts it, and the trivial commitment
rejects it at the opening of the queries. A commitment which does not see the values,
i.e. WHIR at M7, must commit to the real positions only or prove the zeros, e.g. by a
zero-check of the tensor times the complement of its mask. The requirement is on the
tensors which no edge defines; the first version of this milestone put it on every
committed tensor, which rejected the honest proof of a cut activation such as the
difference with the maximum, nonzero on the padded keys.

*Derived tensors which are range-checked are zero off their real positions too.* The
recomposition of the limbs holds at every position, and the limbs are zero off the
real ones. The gap `S − 1 − ρ_o` of the division repeats the row sum over the lanes,
and was nonzero on the padded lanes until the term carried the mask of the lane axis.
The rule is in the documentation of `Builder::range_check`: a term repeated over an
axis carries the mask of that axis. The bias of a linear layer is the same case: the
accumulator is `X · Wᵀ + mask_tokens ⊗ B`, or the padded tokens of a committed quotient
would hold `B >> s` and the honest proof would be rejected.

*The select of the pairs beyond the table is a column of the table.* The plan leaves
the form of the select to M5. We made `σ` a third column of the exponential table,
equal to 1 at the trailing row only, and look up `(ι, e, σ)`. As such, `σ` is a bit and
is 1 exactly when the index is `2^K`, with no Boolean check, and the index
`ι = h + σ · (2^K − h)` is reduced through the element-wise product `σ · h`, one
sumcheck of degree three per pair. A `σ` of 0 on a pair beyond the table looks up an
index past the table, and a `σ` of 1 within it makes `σ · (h − 2^K)` negative. The
exponential remainder is looked up in the table of 7 bits rather than as `ρ · 2¹³`
into the range table; this is one lookup as well, and it is sound with no argument on
the size of `ρ`.

*The range of the reciprocal square root is not a power of two.* The plan
range-checks `r` to `[0, 2²⁰]`, which has `2²⁰ + 1` values. A check of 21 bits would
allow `r < 2²¹`, for which `r² m` reaches `2⁶⁶` and wraps past `p`, which is the attack
the check is there to stop. We check `r − 1 ∈ [0, 2²⁰)` instead, since the honest `r`
is at least `2¹⁹`; then `r ≤ 2²⁰` and `r² m < 2⁶⁴`, as the plan's argument needs. We
also check the remainder of the mantissa and its gap to `s_max` bits rather than 20,
which the bound `c ≤ s_max` allows.

## Acceptance

`cargo test` runs 74 tests in 1 min 28 s, of which the 6 new unit tests of `gkr`,
`pcs`, `poly` and `sumcheck` take under a second and the 6 of `tests/gkr.rs` 19 s. The
two ignored tests of `tests/gkr.rs` pass in 10 s under
`cargo test --release --test gkr -- --ignored`, and the whole ignored set passes in
5 min 22 s under `cargo test --release -- --ignored`.
`cargo fmt --all --check` and `cargo clippy --all-targets -- -D warnings` pass.

The unit tests check the pieces on graphs of a few nodes. `three_consumers` reads an
input by a scaling, a square and a row sum, i.e. four claims, which the claim manager
batches into one opening; a wrong public output and an input other than the committed
one are rejected. `rescaled_layer` proves a linear layer on 3 instances of 5 tokens,
grouped as 2 and 1, rescaled by 2⁶ with its remainder and its signed quotient
range-checked in limbs of 12 bits, under both quotient policies, and rejects a
remainder and a quotient off by one. `claims_are_routed_by_node` refuses a product
whose operand is named after another node, refuses a claim on a node the sweep has
passed and finds a claim left after the sweep. The new driver's test checks a product
with a broadcast factor and a square against the naive evaluation and rejects a
changed factor and a changed proof value; the commitment's test rejects a wrong value,
a changed opening, a nonzero padded value when the tensor must be zero there and a
wrong layout, and accepts the padded value otherwise.

The integration tests run the toy. `small_toy` proves and verifies the small toy, checks
that the two transcripts end in the same state, that the statement's output is the
model's, that the forger's completion of the honest advice is the honest witness, and
that the lookup counts of the cost sheet are one per pair, one per hidden value and one
per token. `commit_policies` proves it with the quotients reduced through and with the
residual stream cut, and checks that the first commits less and has fewer zero-check
terms and the second commits more; `every_class_can_be_cut` proves it with each class
of derived tensor committed. `groupings` proves it with one instance per site and per
chunk.

`mutations_are_rejected` changes one real entry of one tensor of each of 25 classes of
advice by one: a rescale quotient and two remainders, the maximum, the exponential, its
remainder and select, the division quotient and remainder, the eleven LayerNorm
witnesses, its output and remainder, the GELU output, a limb and a multiplicity. A
forging prover then derives the limbs and the multiplicities from the changed advice,
as `complete` does, where they exist: a value outside its range gets limbs which
recompose to it and a tuple outside its table is left out of the multiplicities, so
that every relation holds but those the change breaks, and the forger claims the
output the change implies. The verifier must reject at a named relation. The tensors
which a lookup binds are rejected at that lookup: the exponential, its remainder and
select, the maximum and the queries at the lookup of the exponential, the powers of
two and the exponent at theirs, the GELU output at the GELU's, and the variance
remainder, the mantissa remainder and the reciprocal square root at their range
checks. The others are rejected at their zero-check: the remainders and the LayerNorm
output at their rescale, the division quotient and remainder at the division, the mean,
its remainder, the variance and the mantissa at theirs, and a limb at its
recomposition. Deleting the zero-check of the division makes the test fail, the
division quotient being caught downstream only, at the mean of the LayerNorm. The
ignored `every_mutation_is_rejected` does the same for every committed tensor of the
small toy, under both quotient policies, and `acceptance_toy` proves and verifies the
toy of 2¹² tokens and rejects a changed exponential at its lookup. The padding forgery
of `padded_advice_is_rejected` is described above.

## Measurements

Table 1 gives the acceptance toy under the policies, the limb widths and the
groupings, from `prove-toy` with its arguments under `/usr/bin/time -l`. The advice is
the model's pass with the toy's witnesses and the limbs and multiplicities which
`complete` derives, of about 0.05 s each; the prover's time covers the evaluation of the
derived tensors, the commitments, the constraints, the sweep and the openings. Each row
is three runs, and the ranges are over them.

**Table 1: the toy of 2¹² tokens (64 groups of 64, 32 lanes, 64 hidden, 262,144 pairs),
8 threads.**

| Setting | Committed tensors | Committed entries | Advice | Prover | Verifier | Proof | Peak RSS |
|---|---|---|---|---|---|---|---|
| default: quotients committed, limbs of 20 | 63 | 5,440,012 | 0.10 to 0.11 s | 0.53 to 0.57 s | 0.13 to 0.15 s | 45.0 MB | 331 to 334 MB |
| quotients reduced through | 57 | 4,522,508 | 0.09 to 0.10 s | 0.49 to 0.51 s | 0.11 to 0.12 s | 37.6 MB | 309 to 310 MB |
| residual stream cut | 65 | 5,702,156 | 0.09 to 0.10 s | 0.54 to 0.56 s | 0.14 s | 47.1 MB | 332 to 334 MB |
| limbs of 16 | 69 | 4,859,334 | 0.11 to 0.12 s | 0.52 to 0.56 s | 0.12 s | 40.3 MB | 212 to 217 MB |
| limbs of 12 | 79 | 5,783,076 | 0.13 s | 0.58 s | 0.14 to 0.15 s | 47.8 MB | 237 to 245 MB |
| one instance per site | 85 | 16,065,736 | 0.10 s | 0.98 to 0.99 s | 0.27 to 0.28 s | 130.1 MB | 537 MB |

We observe that the toy is proven in about half a second and verified in an eighth of
one, and that the proof is the openings. Of the 45.0 MB of the default proof, the
sumcheck messages are 350 KB and the commitments 2 KB, the rest being 5,578,444 values:
the 5,440,012 entries committed in the proof and the 138,432 of the input and the
parameters, which the trivial commitment sends too. Reducing the quotients through
saves 17% of the committed entries and 6 of the 17 zero-checks for about 5% of the
prover's time, and cutting the stream adds 262,144 entries. The limb width moves the
memory more than the time. With limbs of 20 bits the table side holds the range table
of 2²⁰ rows, whose multiplicities are a fifth of the committed entries, so that limbs
of 16 bits commit 11% less and peak at about 214 MB instead of 332; limbs of 12 bits
need more limbs and more recompositions and cost about 10% more time. One instance
per site pays a table per site, i.e. three times the committed entries and 1.8 times
the time, which is the cost Table 1c of the plan anticipates. One instance per chunk is
one instance per table here, since the toy is one chunk.

Table 2 gives the default prover per node type, from the cost sheet of one run whose
prover took 0.53 s, the advice apart. A term is a hypercube point of a sumcheck's first
table, a tree being counted layer by layer, and the lookups and range limbs are the
real lookups of the sites.

**Table 2: the default prover of the toy of 2¹² tokens per node type, one run, without
the advice.**

| Node type | Seconds | Share | Sumcheck terms | Other counts |
|---|---|---|---|---|
| range: the trees of the range-check limbs | 0.185 | 34.9% | 2,826,204 | 2,826,240 range limbs |
| table: the trees of the tables | 0.094 | 17.7% | 1,671,675 | 1,671,692 multiplicities committed |
| batch: claims on one tensor | 0.088 | 16.6% | 4,947,968 | |
| commit: Merkle roots | 0.062 | 11.7% | | 5,440,012 entries |
| lookup: the trees of the table lookups | 0.032 | 6.0% | 528,381 | 528,384 lookups |
| zerocheck | 0.025 | 4.7% | 1,343,488 | |
| evaluate: the derived tensors | 0.017 | 3.3% | | |
| hadamard: element-wise products | 0.012 | 2.3% | 806,912 | 806,912 products |
| product: the vanishing product | 0.007 | 1.3% | 258,048 | 262,144 leaves |
| linear, matmul, open | 0.008 | 1.4% | 18,432 | 1,448,960 entries restricted |

We observe that the lookups are 59% of the prover, the tables included, and that the
trees of the range-check limbs alone are more than half of that; with the 0.050 s of
the multiplicities, which the advice counts, they are 62% of the prover and the
multiplicities together. This is the picture of the cost model of `field_choice.md`,
where the range-check limbs dominate the one-time phase, on a toy too small for the
matrix products to show: the products restrict 1.4 · 10⁶ entries in 2 ms. The site
trees run at 65 ns per lookup, against the 30 to 47 ns of `logup.md` for sites of 2²²
lookups, since the sites of the toy hold 2¹² to 2¹⁸ lookups; with the table side, a
lookup costs 92 ns, and the multiplicities add 15 ns. The batching of claims is the
third item, at 17%, since most tensors of the toy have several consumers and a batch is
a pass over the whole tensor. Per category, the prover spends 29% of its time on the
linear layers, 21% on the table side, 16% on the softmax, 14% on the attention
products, 13% on the LayerNorm and 4% on GELU.

The CSV of `prove-toy --csv` has one row per category, site and node type, keyed by
`category`, `name` and `kind`, with the advice and the prover both. Its columns
`mults_wa` to `range_limbs` are those of `qtab.cost.summarize`, with their meanings,
and the rows of a category summed over their names and kinds compare with the row of
that category in `results/p2_cost.csv`, which has one row per category and no `name`.
More precisely, `mults_wa` and `mults_aa` are `instances · a · n · b` on the real
sizes, `wa` when an operand is a parameter; `matmul_sumcheck` is
`instances · min(a · n · b, a · n + n · b + a · b)`; `mults_elementwise` is the real
positions of an element-wise product of two witness tensors and the real leaves of a
vanishing product, a product by a public mask not being counted; `lookups` is the real
lookups into the exponential, GELU and powers-of-two tables; `range_checks` is the real
values range-checked, once per value whatever its limbs, and `range_limbs` their real
lookups, the remainders of the LayerNorm divisions in `[0, E)` being range checks of one
limb, as `qtab.cost` counts them. The columns `sumcheck_terms`, `restricted_entries`,
`committed_entries` and `seconds` are this prover's and have no counterpart in
`qtab.cost`; in particular, `committed_entries` is the padded entries committed and not
the `committed` of `qtab.cost.summarize`, which is a sum of counts. The categories are
the six of `qtab.cost` and three of the proof's own work: `proof: input`, the claims on
the model input; `proof: tables`, the table side of the lookups and the multiplicities;
and `proof: witness`, the evaluation of the derived tensors. The columns `config`,
`phase`, `F`, `N`, `cost_constraint` and `cost_sumcheck` of `results/p2_cost.csv` are
not written.

## What M4 leaves

The commitment is trivial, so that the proof is of the size of the witness and the
openings are free; WHIR at M7 must keep the property that a committed tensor which no
edge defines is zero off its real positions, by committing to the real positions only
or by proving the zeros. The statement commits the parameters with each proof and the
verifier evaluates the public tables itself, in time linear in their size; M5 commits
the parameters and the tables once, under `com_W`, and opens them. The proven function
has no clamp at the residual sites, which M5 inherits from the plan. The graph is
concrete over Goldilocks and its quadratic extension, while the drivers stay generic. A
product's instance axis must lead its operands, which the head split of M5 provides by
a transpose or a relabeling. The cut set is a set of tensor classes; the cuts at the
block boundaries, the per-chunk grouping and the proof of a chunk against the
commitments of its boundaries are M6. Every claim on a tensor with several consumers is
batched by a pass over the tensor, which is 17% of the toy's prover; batching the
claims of the tensors of one layout together is an optimisation, not a change of
protocol. There is no grinding and no zero-knowledge mask. The next milestone is M5,
which builds the graph of a query against a committed cache with every operation of
Section 5 under v2 and its advice from `model::ops`, on the patterns of `gkr::toy`.
