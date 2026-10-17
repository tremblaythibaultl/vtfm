# zktfm: a plan for proving the integer inference of TabPFN v2

This note plans the Rust project which proves the correct inference of the
integer-only TabPFN v2 of `../quantization_experiments`. It fixes the statement, the
proof system, the arithmetisation of every operation and the layout of the code, and
it cuts the work in milestones with acceptance tests. It builds on the notes of
`../quantization_experiments/docs/`, which we cite by file name, and on their code,
which we cite by module. Nothing here has been run: every number which is not taken
from those notes is an estimate and is marked as such.

## 1. What we start from

The simulation study settled four things which the proof system inherits.

*The integer semantics.* The forward pass is a function from integers to integers
(`fixed_point.md`). Linear layers are integer matrix products followed by a rescale,
i.e. a floor division by a public power of two. Attention is scores, max-subtract,
exponential by table, integer division and weighted sum. GELU is a table, LayerNorm
is an integer mean, an integer variance and a reciprocal square root supplied as a
witness and checked by two inequalities. The reference configuration `big-field`
(16-bit weights, 12 fractional bits, tables of at most 4096 entries) agrees with
float on 99.95% of the test rows over 216 runs, and every integer of the inference
fits in 43 bits except the reciprocal square root check, which needs 63
(`cost_model.md`, Table 5).

*The two-phase split.* The training rows never see the test rows (`two_phase.md`).
The one-time phase runs the N training rows and outputs a cache of head-0 keys and
values, 2 · 32 · N · (11 · C + 1) integers of 20 bits, i.e. 1.16 · 10⁷ values (29 MB)
at N = 1024 and 30 features. The per-query phase computes one test row from the
cache alone and is bit-exact with the one-shot inference. The float preprocessing is
outside the integer inference and uses statistics of the training rows only.

*The counts.* At N = 1024 and F = 30, the one-time phase has 1.1 · 10¹¹ weight
multiplications, 1.1 · 10⁹ attention pairs and 4.6 · 10⁸ linear outputs. A query has
1.1 · 10⁶ attention pairs and 1000 times less of everything (`cost_model.md`,
Table 2). Under a sumcheck cost model the matrix products become cheap and the
softmax is 65% of the one-time cost. As such, the design below spends its effort on
the attention pairs.

*The deferral study.* The range checks of the rescales and clamps are 64% of the
one-time phase under the sumcheck cost model at N = 1024 and F = 30, and 88% of
them sit on the attention pairs (`field_choice.md`). Deferring every rescale which
a lookup or a LayerNorm can absorb divides the one-time phase by 2.5 and a query by
1.6, keeps every integer below 63 bits, and costs about 0.2 point of agreement on
the quick subset of 6 runs, the 216-run figure being in progress. A 254-bit field,
which would defer the remaining rescales, saves a further 2% and loses as soon as
its multiplication costs 3 to 7% more than a 64-bit one. Section 3.8 states the
design and Section 4 the resulting semantics, v2.

*The code.* `qtab/reference.py` is the forward pass written against an `ops` object
with one method per primitive and a site name per call. `qtab/quant.py` and
`qtab/strict.py` are two bit-identical integer implementations of these primitives,
and both can record a trace, i.e. the integer output of every operation keyed by
site. `qtab/twophase.py` is the split, `qtab/cost.py` the arithmetisation counts.
The trace is the witness the user refers to, and it is the oracle against which the
Rust model is tested.

## 2. Statement

We prove two relations and set up one commitment, as follows.

*Setup, once per checkpoint.* The public parameters are the integer weights of every
linear layer, their biases, the column embeddings, the lookup tables, the per-layer
shifts and the clamp widths. All of them are deterministic functions of the
checkpoint and of the configuration, and all are integers. We commit to them once,
with a multilinear polynomial commitment, and we call the commitment com_W. A
verifier which trusts the checkpoint only needs com_W.

*Offline phase, once per training set.* The public input is a commitment com_X to
the model inputs of the N training rows, i.e. the features of shape (N, G, 4) and the
targets of shape (N, 2) on the 12-bit grid, together with N and G. The prover outputs
a commitment com_KV to the cache and a proof that the cache is the image of the
committed inputs under the committed parameters, i.e. KV = PhaseA(W, X).

*Online phase, once per query.* The public inputs are com_W, com_KV, the model inputs
of one test row and the 10 logits. The proof shows logits = PhaseB(W, KV, x). The
predicted class is the argmax of the logits, which the verifier computes itself. The
class probabilities, which need an output softmax, are not part of the statement in
the first version.

Two things are deliberately left outside the statement at first. The float
preprocessing stays outside, as in the simulation: the statement starts at the
integers fed to the first linear layer, and the statistics which produce them are
not committed. Section 7 brings them in at milestone M9. Zero-knowledge is not a
goal of the first version: the proof is a proof of correct computation, and nothing
in it hides the training set. The choice of commitment keeps the door open, see
Section 3.5.

## 3. Design decisions

### 3.1 Field

The witness lives in Goldilocks, p = 2⁶⁴ − 2³² + 1, and the challenges in its
quadratic extension F_p[X]/(X² − 7). An integer z is embedded as z mod p, and a
signed value of b bits is range-checked as z + 2^(b−1) in [0, 2^b). Every relation of
Section 5 is checked modulo p, and it holds over the integers provided its terms are
small enough not to wrap. Range checks on the advice guarantee this: the widest
honest term is the reciprocal square root check at 62 bits, and we show in Section 5
how to keep every checked difference below 2⁴⁶.

The extension is not optional. A sumcheck over a 64-bit field with 10¹⁰ terms loses
about 2⁻⁴⁰ of soundness per proof, which is too little. With challenges in the
quadratic extension the error is of the order of 2⁻¹²⁰, and the witness, the tables
and most of the prover's arithmetic stay in the base field.

The code is generic over the field, through the `Field` and `ExtensionField` traits
of Plonky3. The integer-to-field embedding and the range-check widths are
parameters. A 31-bit field would need a decomposition of every product in limbs
(`cost_model.md`, C4), which the first version does not implement; the traits are
chosen so that it could be added as a separate witness layout, not as a rewrite.
A 254-bit field, which would allow to defer every rescale to the next LayerNorm,
was costed and rejected in Section 3.8.

### 3.2 Shape of the proof system

We do not compile the model to a gate-level circuit. The matrix products are proven
with Thaler's sumcheck, which costs the size of the inputs and output instead of the
number of multiplications, and this is the factor 40 which the sumcheck cost model
credits to the linear layers. A gate-level GKR with wiring predicates would lose it.

More precisely, the prover works on a directed acyclic graph of tensor operations.
Every node is a tensor, seen as a multilinear polynomial over the bits of its
coordinates, and every edge is one of a small set of operations: a matrix product,
an element-wise sum or product, a product by a public tensor, a rescale with advice,
a lookup, a sum tree, a product tree. The proof walks the graph backwards, from a
claim on the outputs to claims on the inputs. Each operation reduces a claim on its
output, i.e. an evaluation at a random point, to claims on its inputs, with one
sumcheck. When a tensor has several consumers, their claims are batched by a random
linear combination before the reduction continues. The claims which reach the leaves
are opened against the commitments: com_W, com_KV, com_X and the commitments to the
advice of this proof. This is the structure of zkLLM and zkGPT (`zkllm.md`,
`zkgpt_report.md`), and it is what we mean by GKR in what follows.

Lookups use the logarithmic-derivative identity proven by GKR, i.e. LogUp-GKR. For a
column s of n looked-up values and a table t of m entries with multiplicities μ, the
prover shows Σ_i 1/(α − s_i) = Σ_j μ_j/(α − t_j) at a random α. Each side is a
fraction computed by a binary tree of (numerator, denominator) pairs, and the tree is
a layered circuit of depth log n whose output claim reduces, one sumcheck of degree
three per layer, to claims on s, t and μ. The claim on s then enters the graph like
any other claim, so a looked-up tensor need not be committed. Pairs (input, output)
are looked up as s_i = in_i + β · out_i against t_j = j + β · T[j] for a second
challenge β. Range checks are lookups into the table [0, 2²⁰): a value v of b ≤ 20
bits is checked by looking up v · 2^(20−b), and a wider value is split in limbs of 20
bits, each limb being advice. The table-side cost of LogUp-GKR is linear in the size
of the table and is paid once per proof, so tables of 2²⁰ entries are affordable
against 10⁷ lookups, and most of our range checks need a single lookup.

### 3.3 What is committed

The verifier holds commitments to the parameters, the inputs and the cache. Inside a
proof, the prover commits to the advice, i.e. the tensors which no arithmetic
operation produces: the quotients and remainders of the rescales, the maxima of the
softmax rows, the quotients and remainders of the softmax divisions, the LayerNorm
statistics and reciprocal square roots, the lookup multiplicities and the limbs. We
commit to the quotient of every rescale rather than derive it, because the quotient
is the activation which feeds the next layer and the next layer needs a claim on it.
As such, the committed data of a proof is of the order of the number of rescaled
values, which is also the number of range checks of `cost_model.md`.

This sets the memory of the one-time phase. At N = 1024 and F = 30, the attention
pairs of one (block, column) instance number 6 · N² = 6.3 · 10⁶, and each pair has
about five committed values (the rescale remainder of its score, the score, the
exponential, the probability and the division remainder). This is of 250 MB in the
base field per instance, and of about 1 GB with the extension-field working tables
of the sumchecks. Under v2 (Section 3.8) a pair has one committed value, the
exponential, and the instance is of about 50 MB (estimate). We therefore cut the
one-time phase into chunks by default, see
Section 3.6.

### 3.4 Shapes and padding

A multilinear polynomial has a power-of-two number of entries per axis. The model
has E = 192, X = 768, H = 6 and C = G + 1 columns, none of which is a power of two
in general, and N is one in our runs but need not be. We pad: E to 256, X to 1024, C
to the next power of two, N likewise. The padded weight rows and columns are zero,
so a padded lane of a linear output is zero. LayerNorm centres its inputs, which
would make a padded lane equal to minus the mean; the centred tensor is therefore
multiplied by a public mask over the E axis. Padded keys of an attention map are
masked after the exponential, i.e. e_i is multiplied by a public mask over the key
axis, so that they take no probability mass. Padded rows and columns are masked the
same way.

Padding E to 256 is padding H to 8 heads of 32, since a head is a slice of 32 lanes
of E. The attention is nonetheless proven for 6 heads only: the heads are the
instance index of the batched attention sumchecks, and the instances of one block
and one column are the 6 heads, not 8. More generally the instances of a batched
matrix product are grouped by powers of two (96 instances as 64 plus 32), so that
the dominant term, the N² pairs of the item attention, carries no padding waste. The
linear layers and the LayerNorms pay a factor 1.33 on the E and X axes, which the
sumcheck cost model makes cheap. We accept this in the first version and list the
exact split of E = 128 + 64 as an optimisation.

### 3.5 Polynomial commitment

The leaves of the graph are opened with a multilinear polynomial commitment. We use
two implementations behind one trait. The first is a trivial commitment: a Merkle
root over the values, opened by sending the values, i.e. a proof of the size of the
witness. It is sound, it costs the prover one hash per value and it is what the
milestones M4 to M6 use to measure the sumcheck and lookup costs alone. The second
is WHIR, which Plonky3 implements over two-adic prime fields as `p3-whir` with the
`MultilinearPcs` interface of `p3-commit`, and which has a hiding variant with
masked sumchecks for a later zero-knowledge version. Goldilocks has 2³² roots of
unity, which is enough for every polynomial we commit to.

The cache is one polynomial, with the block index among its variables. A query then
makes 24 claims on it, two per block, which are batched into one opening. The
openings of several queries against the same cache can be batched further, which is
the amortisation lever of `zkllm.md`, Section 3, and is measured at M7.

### 3.6 Cuts in the one-time phase

The graph prover takes a set of cut tensors, which are committed instead of reduced
through. With no cut, the one-time phase is one transcript: a claim on the cache
walks backwards through the 12 blocks to the committed inputs and parameters. With
the residual stream cut at every block boundary, the phase is one proof per block,
each opening the stream at its input and at its output, and the proofs are otherwise
independent. Inside a block, cutting the queries, keys and values makes the
train-train attention of each column an independent proof too. The head-0 keys and
values of every block are the cache, which is what com_KV commits to in every case.

The cut costs little. The usual argument for GKR, that intermediate layers are never
committed, is already spent here: every rescale needs one committed advice value per
output (Section 3.3), i.e. about 5 · 10⁹ elements for the phase at N = 1024 and
F = 30 under v1, and of the order of 10⁹ under v2 (estimates). The residual stream
at the 11 boundaries is 3.4 · 10⁷ elements, 0.6% of that under v1 and 3% under v2,
and the queries, keys and values of a block are of the same order. What the
cut buys is independence: the chunks run on separate nodes with no coordination, a
failed chunk is redone alone, and one block proof fits in about 1 GB on a laptop.
What it loses is proof size and verifier work: each chunk opens the parameters and
the tables itself, and with WHIR that is of the order of 100 KB per chunk, i.e. some
20 MB for 200 chunks against under 1 MB for one transcript (estimates). The prover
does the same sumchecks in the same order in both cases, since block i + 1 reads the
output of block i, so the single sweep is not faster. It needs the witness streamed
from disk, 44 GB at this size, and a distributed sumcheck to use more than one node.

As such, the per-block cut is the default for development, and the empty cut set is
measured at M6 on a cluster node where the witness fits, which gives the proof-size
and verifier numbers of the write-up. If the chunk proofs turn out too large, the
fix is aggregation, not fewer cuts. We do not aggregate by recursion in this plan.

### 3.7 What we reuse and what we write

Table 1 lists the components and their source. We build on Plonky3, whose
0.9 release candidate ships, besides the fields, a multilinear utility crate (dense
polynomials, equality tables, restriction), a sumcheck engine (quadratic products
with SIMD packing, a generic-degree driver, small-value optimisation,
honest-verifier zero-knowledge masks), WHIR, Merkle trees, Fiat-Shamir challengers
and the hash functions. Goldilocks has NEON, AVX2 and AVX-512 backends there, which
matters since development happens on an Apple M3 and the one-time phase will run on
x86 cluster nodes. We checked the crate list and the Goldilocks sources on the main
branch; the sumcheck and WHIR APIs are recent and may still move, so we pin a version
and wrap them behind our own traits.

**Table 1: components.**

| Component | Source | Note |
|---|---|---|
| Fields, extension, packing | `p3-field`, `p3-goldilocks` | NEON and AVX backends, X² − 7 extension |
| Multilinear polynomials, eq tables | `p3-multilinear-util` | restriction, evaluation, batched eq |
| Sumcheck rounds | `p3-sumcheck` | quadratic products and generic degree; our drivers on top |
| Transcript, hashing, Merkle | `p3-challenger`, `p3-blake3` or `p3-keccak`, `p3-merkle-tree` | no recursion, so a fast hash |
| Polynomial commitment | trivial (ours), `p3-whir` | behind one trait |
| LogUp-GKR | ours | fraction trees, multi-column lookups, multiplicities, range tables |
| Tensor-op GKR | ours | graph, reductions, claim batching, prover and verifier |
| Integer model | ours | TabPFN v2 in integers, phase A, phase B, trace |
| Witness and advice | ours | remainders, maxima, LayerNorm witnesses, limbs |
| Parameter export | Python, in `../quantization_experiments` | weights, tables, config, traces |

We considered three alternatives. Expander (Polyhedra) is a fast GKR prover but is
written for Mersenne-31 and BN254, and its circuits are gate-level. Ceno (Scroll) has
a sumcheck, a GKR and a Basefold commitment over Goldilocks, but it is a zkVM with
large dependencies and its lookup argument is shaped for execution traces. The GKR
of lambdaworks and the sumcheck of arkworks are educational or tied to BN254. None
of them gives us the tensor-level reductions, which are the part that matters, so we
write them.

### 3.8 Deferred rescaling

Every rescale costs the proof a committed quotient, a committed remainder and two
range checks, and every clamp costs a range check. Under the sumcheck cost model
these range checks are 64% of the one-time phase at N = 1024 and F = 30, and 88% of
them are on the attention pairs. The counts are those of `field_choice.md`, which
extends `cost_model.md` with the variants below. As such, the arithmetisation should rescale as late and
as rarely as the integers allow. Three facts bound how far this goes. A lookup
needs a bounded index, so the exponential and the GELU each need a rescaled input,
and the remainder of that rescale must be range-checked for soundness, while the
lookup itself bounds the quotient. A chained product adds 16 to 30 bits, so a
64-bit field holds one product between two rescales, and the LayerNorm squares its
input, which must therefore be of about 20 bits. Finally, the LayerNorm is
scale-invariant and the model is post-norm: whatever is not rescaled between two
LayerNorms is absorbed by the second one, provided the field holds it.

We apply this in four places:

1. The softmax division is deferred to the attention output. The weighted sum is
   taken on the unnormalised exponentials, O = Σ_i e'_i · V_i, and the division
   ⌊O / S⌋ by the row sum is done once per output, i.e. 32 times per query row
   instead of once per pair. The 2¹⁶ of the exponentials cancels against S, so the
   quotient is directly in the format of the attention output. The rounding happens
   once instead of N times, and the fidelity is unchanged, to 2 · 10⁻⁷ in KL
   divergence on the quick subset;
2. The queries and keys leave their linear layer with k fractional bits instead of
   12. The scores Q · Kᵀ then carry 2k fractional bits and index the exponential
   table directly, with no rescale per pair. This moves a rescale from the N² pairs
   to the 2 · T · E outputs of two linear layers, and it shrinks the keys of the
   cache. The price is in fidelity, since the rounding errors of Q and K multiply.
   With k = 4 and a table of 2¹⁵ entries, the agreement on the quick subset is of
   99.67%. The per-pair rescale of v1 gives 99.90% and k = 2 gives 98.3%;
3. A rescale which a lookup follows is checked by its remainder only, since the
   lookup bounds the quotient. A residual addition is not range-checked: the
   LayerNorm which consumes it checks its input;
4. The rescales after the other linear layers are kept. Deferring them to the next
   LayerNorm needs integers of up to 93 bits, i.e. a 254-bit field.

Table 1b gives what one attention pair and one attention output cost under the
arithmetisation of `cost_model.md` and under the deferred one, at N = 1024, as
`qtab.cost.Arithmetization` counts them. The v1 of Section 5 sits between the two:
it already has the single lookup, with 7 range checks per pair.

**Table 1b: cost of one attention pair and of one attention output (32 per query
row), item attention, N = 1024 (`results/field_choice_per_pair.csv`).**

| Arithmetisation | Per pair: lookups | products | range checks | 12-bit limbs | Per output: products | range checks | limbs |
|---|---|---|---|---|---|---|---|
| `cost_model.md` | 2 | 5 | 8 | 17 | 0 | 2 | 4 |
| deferred, 64-bit field | 1 | 3 | 1 | 2 | 1 | 3 | 8 |
| deferred, 254-bit field | 1 | 3 | 1 | 2 | 1 | 3 | 10 |

We observe that the deferred arithmetisation leaves one lookup, three products and
one range check per pair, the check being that a difference beyond the table gives
0, and moves the division to the outputs, where it is N / 32 times cheaper. In the
sumcheck model this divides the one-time phase by 2.47 at N = 1024 (1.45 at
N = 128) and a query by 1.64 (1.21 at N = 128). The range-check limbs fall from 64%
to 36% of the cost. The constraint model gains 11%, since the 10¹¹ weight
multiplications are untouched. The widest integer remains the 63-bit reciprocal
square root check. The committed values per pair fall from five to one, the
exponential, which divides the memory of Section 3.3 by about five (estimate).

*The 254-bit field.* The fourth deferral is the only one a larger field buys, and
it is worth 1.8% of the one-time phase and 0.3% of a query at equal field cost. We
let k denote the cost of a 254-bit multiplication and of a committed element
relative to Goldilocks. BN254 loses from k = 1.03 to 1.07 in every model and phase,
and at k = 10 the one-time proof costs 6 times more and a query 8 times more
(`field_choice.md`, Table 3). A Montgomery multiplication at 254 bits is of the order
of 10 to 20 64-bit ones on a CPU (approximate). As such, we stay in Goldilocks and
defer everything which Goldilocks holds. The cache then holds the keys at 4
fractional bits and the values at 12, as before.

## 4. The integer semantics to prove

The Rust prover implements one integer semantics, fixed before any proof code is
written. We call it v1. It is the `big-field` configuration with four changes which
cost nothing in fidelity, each of them already supported by `qtab.qconfig.QConfig`,
so that the 216-run harness can measure it before Rust exists. The changes are:

1. The per-channel power-of-two weight scales are brought to one scale per layer.
   More precisely, the integer weights of channel c are multiplied by 2^(g_max − g_c),
   so that every channel is rescaled by the same shift g_max. The quotients are
   identical, since ⌊a · 2^d / 2^(s+d)⌋ = ⌊a / 2^s⌋. The cost is as many more bits
   on the weights and the accumulators as the spread of the exponents of the layer,
   which M0 measures. A spread above 12 bits in a layer is capped by coarsening its
   outlying channels, which is a change of semantics and is covered by the M0
   fidelity run. Otherwise this is a change of representation only, and it removes
   the variable-width remainder check which per-channel shifts would need;
2. The attention scores keep 4 fractional bits instead of 12, and the exponential is
   a single table indexed by max − score over the whole clamped range of the scores,
   with 0 beyond the exponent range. The sweeps give 99.97% for 4-bit scores alone
   and under 0.1 point for the single table (`experiments.md`, Tables 1 and 4). One
   lookup per pair replaces two lookups, one product and one rescale, and the lookup
   proves that max − score is non-negative at the same time;
3. GELU is a direct table over the signed 20-bit range, i.e. 2²⁰ entries at full
   resolution, which contains every GELU input since the clamps of those sites are
   of at most 19 bits. This is the exact rounded GELU, which is at least as good as
   the 4096-entry correction table of `big-field`, and it is one lookup with no
   select;
4. The reciprocal square root is the exact variant with t = 31, as in `big-field`, but
   its check is written with two differences below 2⁴⁶, see Section 5.

The calibrated clamp of the scores with 4 fractional bits is of 21 bits, so the
exponential table of the circuit has 2²¹ entries, of which the first 1067 are
non-zero, against 2²⁰ for the GELU table. The rounding mode is floor everywhere. The v1 configuration is written as a `QConfig`,
run on the 216 runs with `scripts/run_experiment.py` and reported in a note of this
repository with the same tables as `sanity.md`. We expect about 99.9% agreement
(estimate). The Python export of Section 6 serialises this configuration, and the
Rust model reads it and refuses any other.

The deferred arithmetisation of Section 3.8 is v2: v1 with the softmax division
deferred to the attention output and the queries and keys rescaled per token to 4
fractional bits, so that the exponential table is indexed by max − score at 8
fractional bits and has 2¹⁵ entries, with 0 beyond. Both changes are implemented in
`QuantOps` and in the strict path (`deferred_division` and `qk_frac_bits` of
`QConfig`, `deferred_config(qk_frac_bits=4, table_bits=15)`), which agree bit for
bit on the 970 traced operations of the small case. The measured variants are built
on `big-field`; v2 proper adds the two changes to v1, whose GELU and head tables do
not interact with them, and is run on the 216 runs with the same harness, about 20
minutes per configuration. On the quick subset of `fixed_point.md` (6 runs at
N = 256), the deferred `big-field` agrees with float on 99.67% of the rows, against
99.90% with the per-pair rescale; the 216-run evaluation is `configs/field_choice.yaml`,
summarised by `scripts/analyze_field_choice.py`, and its note amends `semantics.md`.
We adopt v2 for the proofs provided its 216-run agreement is of at least 99.5%.
Otherwise the fallback is k = 6 with a table of 2¹⁶ entries which drops 3 input
bits, i.e. one 3-bit remainder check per pair at 8% more cost (99.84% on the
subset), and after that v1. A cheaper exponential output format remains open and is
milestone M8.

## 5. Arithmetisation

This section gives, for each operation, the relation the prover proves, the advice
it commits to and the lookups it makes. We let f = 12 denote the fractional bits of
the residual format, b_s the calibrated clamp width of site s, which the export
carries and which runs from 13 to 22 bits, and E = 192 the LayerNorm width. A range
check to b_s bits is one lookup into [0, 2²⁰) when b_s ≤ 20 and two when it is
wider. Table 2 summarises and the paragraphs give the details.

**Table 2: arithmetisation of each operation.**

| Operation | Sumchecks | Advice per value | Lookups per value |
|---|---|---|---|
| Linear layer, n → m on T tokens | 1 matrix product (T × n)(n × m) | quotient, remainder | 2 range checks (remainder of s bits, quotient of b_s bits) |
| Residual addition | none, linear | none | 1 range check (b_s bits) |
| Scores, Sq × Sk per instance | 1 batched product (Sq × 32)(32 × Sk) | quotient, remainder | 2 range checks |
| Softmax, per pair | 1 sum tree, 1 product tree | e, p, division remainder | 1 pair lookup (exp table), 2 comparisons (2 range checks each), 1 range check (p) |
| Softmax, per row | | maximum m, sum S | |
| Weighted sum | 1 batched product (Sq × Sk)(Sk × 32) | quotient, remainder | 2 range checks |
| Scores (v2) | 1 batched product (Sq × 32)(32 × Sk) | none | none |
| Softmax, per pair (v2) | 1 sum tree, 1 product tree | e | 1 pair lookup (exp table), 1 range check (beyond the table) |
| Weighted sum and division, per output (v2) | 1 batched product (Sq × Sk)(Sk × 32) | y, ρ | 3 range checks (ρ, S − 1 − ρ, y) |
| GELU | none | output | 1 pair lookup (GELU table) |
| LayerNorm, per token | 1 sum tree, 1 square-sum sumcheck, 5 products | μ, r_μ, V, r_V, m, s, ρ, r | 2 small-table lookups, 3 powers of two, range checks on μ, m (2), ρ and r, 2 comparisons of 46 bits |
| LayerNorm, per value | | output, remainder | 2 range checks |

*Linear layer.* The accumulator is acc = X · Wᵀ + B, with X the input tokens
(T × n), W the pre-shifted integer weights (m × n) and B the bias at the accumulator
scale, all integers. A claim acc(r_t, r_m) reduces by Thaler's sumcheck over the n
axis to a claim on X at (r_t, ·) and a claim on W at (r_m, ·), the prover cost being
O(Tn + nm). The output is q with acc = q · 2^s + r, s the shift of the layer, r in
[0, 2^s) and q in the signed range of b_s bits. The quotient q is committed, the remainder
r is committed, and the relation is a zero-check, i.e. a sumcheck of
eq(ρ, x) · (acc(x) − 2^s q(x) − r(x)) over the output positions, whose claim on acc
is the one reduced above. The shift s is the largest per-channel exponent of the layer,
of 21 bits in `big-field` (`cost_model.md`, C1), so r needs two limbs. The clamp is the range
check on q: the calibrated clamps never clip (`sanity.md`, A5), so the prover asserts
the range instead of saturating, as `cost_model.md` does.

*Residual addition.* y = x + a is linear: a claim y(ρ) is the sum of two claims. The
sum is range-checked to the clamp width of its site, which is what keeps the next
LayerNorm's squares below 2⁴¹.

*Attention scores.* For one instance, the scores are Q · Kᵀ with Q (Sq × 32) and K
(Sk × 32), and the instances of a column (the heads) or of a row (the heads of the
feature attention) are batched: the instance index becomes variables of the sumcheck
and the reduction lands on one point of the batched Q and K tensors. The test rows'
6 query heads read the head-0 keys, so their instance is one product (6M × 32)(32 × N)
per column. The accumulator has 2f = 24 fractional bits and is rescaled to 4, i.e.
a shift of 20 bits, with quotient and remainder as above.

*Softmax.* For each row, the prover commits to the maximum m over the real keys and
shows that it is one of them. Padded keys have score 0 and must play no part, so
every relation of the row reads the masked difference d_i = mask_i · (m − s_i),
which is 0 on a padded key. The product tree Π_i (d_i + 1 − mask_i) over the keys
of the row must evaluate to zero: a padded leaf is 1 and a real leaf is m − s_i, so
the product vanishes only if m equals a real score. This is a GKR product tree of
depth log Sk with one degree-two sumcheck per layer, and its leaves are linear in m
and s. The exponential e_i = T_exp[d_i] is a pair lookup of (d_i, e_i) in a table
which covers every value of d_i up to the clamp of the scores, 2²¹ entries, with
entry 0 beyond the exponent range; the lookup therefore proves 0 ≤ m − s_i < 2²¹ on
every real key, i.e. that m is at least every real score, and a padded key looks up
(0, 2¹⁶). The mask is then applied to the exponentials, e'_i = e_i · mask_i. The row
sum S = Σ_i e'_i is a sum tree. The division is e'_i · 2¹⁶ = p_i · S + ρ_i with
0 ≤ ρ_i < S. It is checked as a zero-check, two range checks of 27 bits on ρ_i and
on S − 1 − ρ_i, and one range check of 17 bits on p_i. S is never zero, since the
row holds its maximum and T_exp[0] = 2¹⁶.

*Weighted sum.* P · V is a batched product (Sq × Sk)(Sk × 32), rescaled from 16 + f
to f fractional bits, i.e. a shift of 16.

*Deferred attention (v2).* Under v2 the scores are not rescaled. The queries and
keys are the quotients of their linear layers at 4 fractional bits, the product
Q · Kᵀ carries 8, and the masked difference d_i = mask_i · (m − s_i) indexes the
exponential table directly, so that a claim on s_i reduces through the product
sumcheck to Q and K with no advice. The table has 2¹⁵ entries, which cover every
exponent above −16 at 8 fractional bits with the factor 1/√32 folded in, and a
difference beyond it must give 0. This is one range check per pair, on d_i − 2¹⁵
under a select on e_i, or none with a table over the whole clamped range of the
scores, 2²⁵ entries, whose table-side cost is affordable in the single sweep but not
per chunk. The row sum S = Σ_i e'_i is a sum tree as before. The weighted sum is
O = Σ_i e'_i · V_i, a batched product (Sq × Sk)(Sk × 32) on the masked exponentials,
with no probabilities; it is of 46 bits at N = 1024. The division is then per
output: O_j = y_j · S + ρ_j with 0 ≤ ρ_j < S, a zero-check with two range checks of
27 bits on ρ_j and on S − 1 − ρ_j, and y_j is range-checked to the clamp of the
attention output. Per pair this leaves one committed value, e_i, one pair lookup,
the leaf of the product tree, the mask product and one range check; per output it
adds one product and three range checks. The quotients and remainders of the score
rescale, the probabilities and the per-pair division remainders are gone.

*GELU.* y = T_gelu[x] is one pair lookup of (x + 2¹⁹, y) in a table of 2²⁰ entries,
where the offset makes the index non-negative. The input x is a committed quotient
whose range the previous linear layer has checked. A variant which keeps the
per-channel shifts, at the price of one degree-two sumcheck per linear layer, is to
look up r · 2^(20 − s_c) with 2^(20 − s_c) a public tensor over the channel axis; we
keep it in reserve.

*LayerNorm.* On one token of E values with mask over the padded lanes, the prover
commits to the mean μ, range-checked to the clamp width of the stream, and shows
Σ_i x_i = μ · E + r_μ with r_μ in [0, E), the remainder being looked up in the small
table [0, E). The centred values c_i = (x_i − μ) · mask_i are linear. The sum of
squares is a degree-two sumcheck, Q = Σ_i c_i², and the variance is V = ⌊Q / E⌋ + ε
with Q = (V − ε) · E + r_V, r_V in [0, E). The kernel writes V as m · 2^s with s
even and 2²² ≤ m < 2²⁴, dropping the low s bits of V when s > 0 and shifting V left
when s < 0. With a = max(−s, 0) and c = max(s, 0), the relation is
V · 2^a = m · 2^c + ρ with 0 ≤ ρ < 2^c, and ρ = 0 when c = 0. The powers 2^a and 2^c
are read from a public table indexed by the committed exponent s, two small-table
lookups. Two range checks of 24 bits on m − 2²² and on 2²⁴ − 1 − m bound m to
[2²², 2²⁴), which makes (m, s) unique, and ρ is bounded by one product and one range
check, ρ · 2^(20 − c) < 2²⁰, the factor being a third entry of the same table. The
reciprocal square root r = ⌊2^t / √m⌋ with t = 31 satisfies r² m ≤ 4^t < (r + 1)² m.
The prover commits to r and range-checks it to [0, 2²⁰], its range since m ≥ 2²².
This check is not optional: without it, an r' of about √5 · r makes r'² m wrap past
p and the two differences below pass. With it, r² m < 2⁶⁴, and a wrapped product
lands above 2⁶², which the differences reject. Rather than range-checking a 63-bit
difference, we check two differences: A = 4^t − r² m lies in [0, 2⁴⁶), and
(2r + 1) m − 1 − A lies in [0, 2⁴⁶), since (2r + 1) m < 2⁴⁶ for r ≤ 2²⁰ and
m < 2²⁴. The outputs are y_i = ⌊c_i · r / 2^(t + s/2 − f)⌋, whose shift depends on
s. We normalise it. With s_max the largest even exponent allowed by the clamp of the
variance, the relation is c_i · r · 2^((s_max − s)/2) = y_i · 2^(t + s_max/2 − f) + r_i.
The factor 2^((s_max − s)/2) is a fourth lookup in the powers-of-two table, the
shift t + s_max/2 − f is fixed, r_i is range-checked to that many bits (two limbs)
and y_i to the clamp width of the LayerNorm output. With the calibrated variance
width of 36 bits, s_max = 12 and the shift is of 25 bits; the smallest variance is
ε, i.e. s ≥ −16, so the left-hand side is below 2⁵⁵ (estimate, from the 39-bit
product and a factor of at most 2¹⁴), which does not wrap. All the per-token advice
is of eight values, against 2E values of output and remainder, so the LayerNorm
costs about 4 committed values and 3 lookups per value.

*Head.* The two linear layers and the GELU of the head are as above, on M tokens.
The logits are public, so the final claim on them is evaluated by the verifier.

*Claim batching.* Every tensor with more than one consumer, e.g. the keys of the item
attention of a training block, which feed the train-train attention and the cache,
or the residual stream, which feeds a linear layer and the residual addition, gets
one claim per consumer. The prover batches them with a random linear combination,
Σ_j λ_j T(r_j), reduced to a single point by one sumcheck of
(Σ_j λ_j eq(r_j, x)) · T(x). This is the only place where the number of consumers
matters, and it is where the cost of the cache openings is counted.

*Verifier.* The verifier replays the reductions, which cost O(log n) field
operations per sumcheck plus the final evaluations: the eq and mask polynomials in
closed form, the public inputs of a query directly, and the committed tensors (the
parameters, the tables, the cache, the inputs and the advice) through the
commitment openings. The parameters and the tables are committed precisely so that
the verifier never evaluates a multilinear polynomial of 7.2 · 10⁶ or 2²⁰ entries
itself.

## 6. Repository layout

The project is one crate, `zktfm`, with one module per part, in dependency order:

1. `poly`: tensors as multilinear polynomials with named axes, padding, masks, bit
   layouts and the restriction of a tensor to a point on some axes. A transpose,
   a reshape or a head split is a permutation of variables and costs nothing;
2. `sumcheck`: the drivers we need on top of `p3-sumcheck`: Thaler's matrix
   product, batched over instances; the zero-check of a linear relation; the
   degree-three layer of a fraction tree; the sum and product trees. Each has a
   prover, a verifier and a transcript shape;
3. `logup`: LogUp-GKR, with multi-column lookups, multiplicities, the range table,
   the small tables and the batching of every lookup of a proof into one argument
   per table;
4. `pcs`: the commitment trait, the trivial commitment and the WHIR adapter;
5. `gkr`: the tensor-operation graph, its node and edge types, the claim manager,
   the Fiat-Shamir transcript, the prover and the verifier;
6. `model`: the integer TabPFN v2: the v1 configuration, the parameter file, the
   tables, phase A, phase B, the one-shot pass and the trace keyed by site name,
   written on `i64` with overflow checks and no floating point anywhere;
7. `tabpfn`: the mapping of the model to the graph: the graph of a query, the
   graph of a block chunk, the advice generation, the statements and the proofs;
8. `main.rs`: the subcommands `check-export`, `commit-params`, `prove-offline`,
   `prove-online`, `verify` and `bench`.

The Python side gets one script in `../quantization_experiments/scripts/`,
`export_zktfm.py`. It writes the parameters (pre-shifted integer weights, biases,
column embeddings, tables, shifts, clamp widths and the configuration) and, for a
run, its inputs, its trace, its cache and its logits, in safetensors with a JSON
header and a hash of the configuration. The trace comes from `QuantOps(trace=...)`,
which is exact below 2⁵³ and fast on GPU; the strict path is used on the small cases.

Three conventions hold throughout. The Rust model never computes in floating point;
the tables are inputs, produced in Python, hashed and committed. Every protocol has a
completeness test, a soundness test which mutates one witness value and expects a
rejection, and a benchmark at 2²⁰ to 2²⁶ entries. Every milestone ends with a note in
`docs/` in the format of the quantization notes, with its tables generated by the
`bench` subcommand.

## 7. Milestones

Each milestone states what it delivers, how it is accepted and how long we expect it
to take. The durations are estimates for one person and add up to about 30 weeks.

**M0. Freeze and skeleton (2 weeks).** The v1 configuration of Section 4 is written as
a `QConfig`, run on the 216 runs and reported, with the integer widths and clip rates
measured as in `experiments.md`. The export script is written and run on the small
case of `tests/test_twophase.py` (40 training rows, 8 test rows) and on six
evaluation runs covering N = 128 and 1024 and F = 10 and 30. The crate is
created with the modules of Section 6 as empty shells, Plonky3 pinned, continuous
integration, benchmarks and this plan. Accepted when the fidelity note is written and
the exports load.

**M1. Integer model (2 weeks).** `model` runs phase A, phase B and the one-shot
pass of v1 and of v2. Accepted when its trace is bit-identical to the Python trace on every
site of the small case and of the six runs, when phase A followed by phase B equals
the one-shot pass, when each test row alone equals its batch, and when the cache
sizes match `two_phase.md`, Table 2. The i64 overflow checks are on in tests and the
widest value observed is recorded per site.

**M2. Polynomials and sumchecks (2 weeks).** `poly` and `sumcheck`.
Accepted when every driver has its completeness and soundness tests against a naive
evaluation. The benchmarks give the time per term of a batched matrix product and
of a zero-check at 2²⁰, 2²³ and 2²⁶ terms, in the base field with extension
challenges, on the M3 and on one cluster node.

**M3. LogUp-GKR (3 weeks).** `logup`. Accepted when a lookup of 2²⁶ values into
the range table, into a pair table of 2²⁰ entries and into a small table passes,
and when a wrong value, a wrong multiplicity and a value outside the table are
rejected. The benchmark gives the time per lookup and per table entry. The time per
lookup is the constant which the cost model of `cost_model.md` calls c_lookup, and
this is where we first calibrate it.

**M4. Graph prover (3 weeks).** `gkr` and `pcs` with the trivial
commitment. Accepted on a toy model: a two-layer MLP with rescales, a GELU table, a
residual addition and a LayerNorm, on 2¹² tokens, proven and verified, and rejected
under a mutation of any advice tensor. The claim manager is tested on a tensor with
three consumers.

**M5. Online phase (3 weeks).** `tabpfn` builds the graph of a query against a
committed cache, with every operation of Section 5 under v2. Accepted when the proof of a
query verifies for the six exported runs, with the logits of the statement equal to
the exported logits. The prover time, the peak memory and the proof size are
measured at N in {128, 256, 512, 1024} and F in {10, 30}. This milestone is the
first next step of `report.md`, Section 7. The note compares the measured time per
pair with the unit costs of `cost_model.md`.

**M6. Offline phase (4 weeks).** The cut set of Section 3.6, the boundary
commitments, the cache commitment and the verifier of a cut proof, with the single
sweep as the empty cut set. Accepted when
the chunk proofs of the small case and of a run at N = 128 verify on the M3, and
when a run at N = 1024 and F = 30 is proven on a cluster node. The time per chunk,
the number of chunks and the total are measured. The one-time phase has 1.1 · 10⁹
attention pairs. At a time per pair of 1 to 10 µs (hypothesis, to be replaced by
the M3 and M5 measurements), its attention is of 20 minutes to 3 hours of
single-core time, i.e. 6 s to 1 minute per (block, column) instance. The chunks
spread this over the cores of a node and over nodes, with the SLURM scripts of the
quantization repository.

**M7. WHIR (2 weeks).** The `p3-whir` adapter replaces the trivial commitment.
Accepted when M5 and M6 pass with it, and when the proof sizes, the verifier times
and the commitment share of the prover time are measured, including the cost of
opening the cache for one query and for a batch of 16 queries.

**M8. Cost tuning (2 weeks).** The deferred normalisation and the per-token rescale
of the queries and keys are settled in Python (Section 3.8) and proven from M5 on.
What remains is the exponential output format, whose 16 bits set the 0.05% floor of
`big-field` and the 27-bit row sums, the limb width, the chunk size and the thread
count. The note re-estimates the cost model with the measured constants, under the
deferred arithmetisation, and gives the crossover N of `cost_model.md`, Table 4,
with those constants.

**M9. Preprocessing (3 weeks).** The fixed-point version of the float preprocessing of
`sanity.md`, Table 5, is specified and simulated in Python first, with its own
fidelity run, then added to the two statements: the one-time phase commits to the
per-feature statistics and the per-query phase derives the model inputs from the raw
test row, the statistics and the target code. Accepted when the statement of a query
starts from the raw row.

**M10. Zero-knowledge, ensembling, write-up (4 weeks).** The hiding WHIR and the
masked sumchecks of `p3-sumcheck` make the proofs hide the training set and the
cache, which is the natural privacy goal, since the weights are public. The
ensemble of K members which differ by permutations is K caches and K query proofs.
The final note gathers the prover times, memories, proof sizes and verifier times
of both phases against N and F, and positions them against zkLLM and zkGPT with the
caveats of `zkllm.md` and `zkgpt_report.md`.

## 8. What we measure

Every milestone reports the same quantities, so that the notes compose. For the
prover: wall-clock time, split between sumchecks, lookups and commitments, peak
memory and the number of committed field elements. For the verifier: time and proof
size. For the statement: the agreement with float is that of v1 by construction,
since the prover's integers are the model's integers, and it is reported once at
M0; the Rust model's bit-exactness with Python is re-checked at every milestone which
touches the model. The constants c_mm, c_lookup, c_range and c_mul of
`qtab.cost.CostParams` are estimated from the measurements of M2, M3 and M5, which
turns the unit cost model of `cost_model.md` into a predictive one.

## 9. Risks and open points

*The Plonky3 APIs.* The sumcheck and WHIR crates are at a 0.9 release candidate and
their interfaces may change. We pin the version, keep every use behind our own
traits in the `sumcheck` and `pcs` modules, and accept rewriting an adapter rather
than the project.

*Memory of the one-time phase.* The 1 GB per instance of Section 3.3 is an estimate
from the committed values; the working tables of the sumchecks in the extension field
may double it. The cut set is a parameter, and a column can be split over its
heads if needed.

*The cost of the attention pairs.* Nothing in this plan reduces the number of pairs,
which is the term that dominates beyond N = 131 in the sumcheck model. The per-pair
cost in v1 is of about 5 committed values, 1 pair lookup, 7 range checks and 6
sumcheck terms. v2 brings it to 1 committed value, 1 pair lookup, 3 products and 1
range check (Section 3.8), below the 1 exponential lookup and 2 range lookups per
pair of zkGPT (`zkgpt_report.md`), and that is the point where this project's
numbers will be compared to its.

*The fidelity of v2.* The per-token rescale of the queries and keys is the one
deferral with a price, about 0.2 point of agreement on the quick subset. The
216-run evaluation decides. The fallbacks are 6 fractional bits with a 2¹⁶ table,
i.e. one 3-bit remainder check per pair at 8% more cost, and the per-pair rescale
of v1; the graph supports both, since they differ from v2 by one rescale node.

*Goldilocks margins.* The LayerNorm relations are the only ones near 2⁶⁰. If the M1
measurements show wider products than estimated, t is reduced from 31 to 28, which
changes the semantics and needs a fidelity run; `experiments.md` reports no
difference between the exact and the two-step Newton variants, so the margin exists.

*Non-power-of-two sizes.* The padding of Section 3.4 is simple but costs a third on
the token-wise layers. The split of the inner dimension and of the instance count
into powers of two removes it and is a contained change in the `poly` module.

*Preprocessing and zero-knowledge* are the two parts of the statement which the
simulation did not settle, and they are last for that reason. Until M9, a proof says
that the logits follow from committed model inputs, not from raw rows.

## 10. Decisions to take now

We recommend the following, which the milestones above assume:

1. Goldilocks with the quadratic extension, generic traits, no 31-bit field in the
   first version, and no 254-bit field (Section 3.8);
2. Tensor-level GKR with sumcheck reductions and LogUp-GKR lookups, written in this
   repository on Plonky3 primitives, not a circuit compiler;
3. The v1 semantics of Section 4 at M0 and M1, and the deferred semantics v2 of
   Section 3.8 for the proofs from M5 on, provided its 216-run agreement is of at
   least 99.5%;
4. The quotient of every rescale committed, remainders committed, the rest derived;
   no rescale on the attention pairs and no range check on the residual additions
   (Section 3.8);
5. The cut set of the one-time phase as a parameter, with the per-block cut as the
   development default and the single sweep measured on a cluster node;
6. A trivial commitment until M7, WHIR after, zero-knowledge at M10;
7. The float preprocessing outside the statement until M9.

In the next note, `docs/semantics.md`, we fix the v1 configuration, give its
fidelity on the 216 runs and define the export format.
