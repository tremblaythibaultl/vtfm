# Proven clamps

This note brings the clamps of the linear layers and of the attention outputs into
the statement. Until now the graphs range-checked those quotients to their calibrated
widths, while the model saturates them. The proven function and the model therefore
agreed only on rows where no such clamp clips, and a row on which one clips had no
witness. We replace each range check by a proof of the clamp, after Appendix C of
DeepProve (ePrint 2026/1112), so that the proven function is the model's at these
sites for every input the verifier accepts. The code is `Arith::saturate` in
`src/tabpfn/arith.rs`, its advice in `src/tabpfn/advice.rs` and the table `clip` in
`src/tabpfn/setup.rs`; the tests are `clipping_row_relations`,
`clamps_reach_every_accepted_input` and `clipping_row_query` of `tests/tabpfn.rs`.
The sites which this change left without a clamp, the scores, the sums and the
LayerNorm, are closed by the worst-case widths of the section of that name below, and
the model inputs of the training rows by the clamp of the training cells, in the
section of that name.

## Why

TabPFN is applied to datasets it has never seen, and its clamps were calibrated on
six of them. The 18 evaluation datasets never clip (`sanity.md`), but the verifier
accepts any model input within the input clamp of 19 bits, i.e. up to 64 standard
deviations, and nothing ties a test row to the calibration. Table 1 gives row 0 of
each of the 11 v2 exports with every other model input of the row, i.e. one in two
entries of its feature groups, set to a multiple of the standard deviation. Before this change, a witness existed exactly when nothing clipped.

**Table 1: row 0 of the 11 v2 exports with every other input at k standard
deviations. The same sites exceed their calibrated widths on every export. The last
column is of the small case alone (`clipping_row_relations`).**

| k | Sites beyond their calibrated width | Witness before | With proven clamps | With worst-case widths |
|---|---|---|---|---|
| 4, 8 | none | yes | yes | yes |
| 16 | `block0.feature.out` | no | yes | yes |
| 32 | `block0.feature.out`, the scores of `block0.feature` | no | no | yes |
| 64 | the four linear layers of `block0.feature`, its scores | no | no | yes |

We observe that one outlying value, even at the edge of the input clamp, clips
nothing, and that a row far out on every feature clips the feature attention of
block 0 first. With the proven clamps alone such a row is proven up to 16 standard
deviations and fails beyond, at the scores, which Section 3.8, item 3, of the plan
leaves unclamped. With the worst-case widths every row of the table has a witness.

## The relation

The clamp of `x` to the signed range `[L, H]` of `b` bits works as follows. The
prover commits to the high part `u` of `x` and to two selectors `hi` and `lo`, and
the graph takes `v = x − 2^(b − 1) · u` and `y = x − (hi + lo) · x + H · hi + L · lo`.
It range-checks `v` to `b − 1` bits and looks up `(u, hi, lo)` in the public table
`clip`, whose rows are `(u, [u ≥ 1], [u ≤ −2])` for `u` in the signed range of
`CLIP_BITS = 10` bits. As such, `u` and `v` are small integers, and so is
`x = 2^(b − 1) · u + v`. Further, `x` lies within the range exactly when
`u ∈ {−1, 0}`, above `H` exactly when `u ≥ 1` and below `L` exactly when `u ≤ −2`.
The selectors are then determined by `x` and `y = clamp(x)`, with no choice left to
the prover. `y` needs no range check, since it is within the range by construction.
A linear layer applies this to the quotient of its rescale, the GELU inputs included,
and an attention to the quotient of its division. The bounds of `bounds::bounds` now
take the quotient as far as the clamp reaches, `b + CLIP_BITS − 2` bits, and are
checked for every graph.

*Soundness.* The identity of a rescale holds over the integers provided both of its
sides are below `2^63`. The quotient is pinned to `b + CLIP_BITS − 2` bits by the
table and the range check, whatever the prover commits, so that the right side is of
at most `b + CLIP_BITS − 1 + s` bits, which `bounds::bounds` checks below the field
for every layer. The quotient of a division is of at most 26 bits, with attention
clamps of at most 18, and its row sum of at most 29 for N ≤ 4096, so that
`O = y · S + ρ` is below `2^56`.

*Completeness.* The table must hold the honest `u` of every accepted input. A
LayerNorm output is below `√E · 2^f + 1 < 2^16` whatever its input, an attention
output is an average of values within their clamp, and the other inputs of a linear
layer are within the clamp of their own site. The worst input of each layer, every row
of weights against these bounds, gives a quotient at most 6 bits beyond its clamp
(`block0.feature.v`, 24 bits against 18), and the worst average of values at most 3.
`CLIP_BITS = 10` leaves 3 bits of margin, and `clamps_reach_every_accepted_input`
checks every site of the checkpoint.

## The cost

Per clamped value the proof commits three more values, `u`, `hi` and `lo`, makes one
more lookup and one element-wise product. Table 2 gives a query and a block chunk on
the development machine, two runs each, under WHIR.

**Table 2: before and after, row 0 and block 3, 8 threads, the range of two runs.**

| | Prover (s) | Verifier (s) | Proof (MB) | Committed entries | Peak (GB) |
|---|---|---|---|---|---|
| query, cmc, N = 128, before | 5.47 to 5.56 | 0.25 | 1.81 | 6,966,411 | |
| after | 5.79 to 5.96 | 0.30 | 1.96 | 7,669,179 | |
| query, PhishingWebsites, N = 1024, before | 10.47 to 11.01 | 0.21 | 1.97 | 14,451,859 | |
| after | 10.42 to 10.69 | 0.25 | 2.08 | 16,057,795 | |
| block 3, cmc, N = 128, before | 6.14 to 6.20 | 0.11 | 1.81 | 23,098,882 | 4.7 |
| after | 8.49 to 8.51 | 0.12 to 0.13 | 2.15 | 34,306,562 | 5.5 |

We observe that a query costs 6% more prover at N = 128 and nothing we could measure
at N = 1024, 6 to 8% more proof and 0.04 to 0.06 s more verifier, since its prover is
dominated by the openings of `com_W` and `com_KV`. A block chunk at N = 128 costs 37%
more prover, 49% more committed entries and 18% more proof and memory, since its
linear outputs are of the same order as its attention pairs. The share falls with N,
the pairs of a chunk growing with N² and its linear outputs with N (estimate, not
measured beyond N = 128). A first version, which committed both selectors with a
two-limb range check of the amount clipped and a range check of the output, cost 46%
more prover on the same chunk and 25 to 28% more proof on a query.

## Worst-case widths

This section closes the sites which the proven clamps left out: the scores, the
residual sums, the embedding's sum, the LayerNorm outputs and the LayerNorm variance.
No clamp is proven there. Instead, the width of each of these sites is the worst case
of its operands, which no input reaches, so that the model's clamp changes nothing and
every check sized by the width holds. The code is `src/model/widths.rs` and
`bounds::worst_case` of `src/tabpfn/bounds.rs`; the tests are
`widths_hold_every_accepted_input` of `tests/tabpfn.rs` and of `tests/taco.rs`, and
`clipping_row_relations`, `wide_variance_relations` and `clipping_row_query` of
`tests/tabpfn.rs`.

*Why.* The checks which follow these sites were sized by calibrated widths, the
largest value of six datasets and one bit of margin, and an input beyond one of them
had no witness. This happens on real data. Table 3 counts, among the recorded runs of
TACO (`taco-qk10-v2w`, the CUDA column embeddings,
`../quantization_experiments/results`), those on which the Python model clips at one
of these sites.

**Table 3: the recorded runs of TACO with a clip at a site without a proven clamp,
i.e. without a proof of their one-time phase.**

| Runs | Runs without a proof | Datasets |
|---|---|---|
| the 216 evaluation runs, N ≤ 1024 | 0 | 0 of 18 |
| large, N = 4096 to 16384 | 2 of 96 | 1 of 10 (`eeg-eye-state`) |
| TabArena, N = 498 to 7333 | 8 of 71 | 3 of 24 (`jm1`, `polish_companies_bankruptcy`, `taiwanese_bankruptcy_prediction`) |

We observe that one site causes every failure, the scores of the feature attention of
the compressor's block 0, declared at 32 bits and observed at 33, and that the counts
are the same at r = 1, 4 and 16%. No site of the predictor clips, so that no query
fails on these runs. The margin elsewhere is thin: on TabArena, 33 of the compressor's
34 other recorded score sites are one bit below their calibrated width and one is at
it. The counts are
those of the clip counters of the Python model. We did not run the prover on these
training sets, none of which is exported; `clipping_row_relations` showed before this
change that a row whose scores clip has no witness.

*The widths.* A value of `b` signed bits is in `[−2^(b − 1), 2^(b − 1) − 1]`. The
widths of three kinds of site are derived from the clamps of the linear layers, which
are proven:

1. a score is a sum of `D = 32` products of a query of `bq` bits and a key of `bk`, at
   most `2^(bq + bk + 3)` in magnitude, and its width is `bq + bk + 5` bits;
2. a sum takes the range of the sum of its two terms, i.e. one bit above the wider: a
   LayerNorm output and the clamped output of a linear layer for a residual sum, the
   output of `embed.features` and a column embedding for the embedding's sum. In block
   0 the first term is the stream which enters the model: the embedding's sum, the
   target's embedding or, for TACO's predictor, the context, whose clamp is proven;
3. a LayerNorm output is below `√E · 2^f + 1` in magnitude whatever its input
   ("Completeness" above), i.e. of 17 bits for `E = 192` and `f = 12`.

`Params::from_file` overwrites the widths which the file declares at these sites, so
that the model, the graphs and the digest of `com_W` read the derived ones, and
`TacoParams::load` derives the predictor's with the context. The sum of TACO's MLP,
whose clamp is proven, keeps its calibrated width. Table 4 gives both sets of widths.

**Table 4: the widths of the sites without a proven clamp, as the files of the
exports declare them and as derived.**

| Sites | v2 and TACO's predictor, file | derived | TACO's compressor, file | derived |
|---|---|---|---|---|
| scores (36) | 25 to 33 (24 to 33) | 31 to 39 | 28 to 32 | 35 to 41 |
| residual sums (36) | 18 to 22 | 18 to 23 | 17 to 20 | 18 to 21 |
| embedding's sum | 20 | 21 | 20 | 21 |
| LayerNorm outputs (36) | 18 | 17 | 16 to 17 | 17 |
| LayerNorm variance (a constant) | 36 | 44 | 36 | 44 |

We observe that the scores gain 5 to 15 bits, the sums at most one, and that the
compressor's file declared 16 bits at two LayerNorm sites, `block0.norm1` and
`block0.norm3`, which the bound of 17 exceeds.

*Completeness.* Each check which a width sizes holds on every input the verifier
accepts. The model's clamp never binds at a derived width, so that the advice of the
honest prover, which is the model's, is that of the proven function. In the softmax, a
score is in `(−2^(b − 2), 2^(b − 2)]` for the width `b` of its site, a product of the
lower ends of two clamps being positive. As such, a difference `max − s` is below
`2^(b − 1)`, and the graph sizes the wide table of the site, or the range check of
the pairs beyond the exponential table, by `b − 1` bits less the shift of the table
(`difference_bits`, `src/tabpfn/arith.rs`). In the LayerNorm, the mean of a sum is
within the width of the sum. With `M` the largest magnitude of the sum, the variance
is at most `M² + ε`. The widest sum of the exported checkpoints has
`M = 2^16 + 2^21`, i.e. a variance below `2^42.1`, and `VARIANCE_BITS` is now 44 with
the even exponent up to `S_MAX = 20`, where 36 and 12 were calibrated. The output is
within its 17 bits. `bounds::worst_case` checks all of this when a graph is built: it
refuses a width below its worst case, a LayerNorm width other than it, a column
embedding beyond the clamp of its input site and a sum whose variance could exceed the
44 bits. The predictor's chunks are checked against the width of the context too.

*Soundness.* No relation is new, and three have wider operands.

1. The scores are a product of committed or clamped values with no advice, and their
   width sizes a lookup or a range check of the index alone, which shows `h ≥ 0` as
   before. A wider table or range check admits no other index: `d = 2^σ h + ρ` still
   determines `h`.
2. The mean and the variance of a LayerNorm. With `b` the width of the sum, the input
   and the mean are below `2^(b − 1)` in magnitude, the first by the range check of the
   LayerNorm output and the proven clamps which bound its two terms, the second by its
   range check. A centred value is then below `2^b`, the sum of the squares below
   `E · 4^b`, i.e. `2^54` for `b = 23`, and `E · V + r_V` below `2^53` for a variance of
   44 bits. Both sides of `Q = E · V − E · ε + r_V` are below the field, so that `V` is
   the floor variance.
3. The exponent, the mantissa and the output. `V · 2^a` is below `2^60` and
   `m · 2^c + ρ_m` below `2^45`, so that `V · 2^a = m · 2^c + ρ_m` holds over the
   integers and pins `(m, s)` as before, the intervals `[2^(22 + s), 2^(24 + s))` of the
   even `s` being disjoint. The output product `c · r · 2^((S_MAX − s) / 2)` is below
   `2^b · 2^20 · 2^18`, i.e. `2^61` at `b = 23`, whatever exponent a prover looks up,
   and the other side of its rescale below `2^46`. The fixed shift of that rescale
   moves from 25 to 29 bits, the same two limbs at limbs of 18 and of 22 bits.

`bounds::worst_case` computes the bounds of items 2 and 3 from the widths of the
checkpoint and refuses a checkpoint for which one reaches `2^63`. The 44 bits of the
variance admit sums of up to 23 bits, for which the output product is below `2^61`.
Wider sums would need a wider variance and, from 25 bits on, the finer bound
`c² < E · V` on the output product.

*The model.* The Rust model reads the derived widths, and the exported runs, none of
which clips at these sites, are bit-identical under them (`tests/model.rs`,
`tests/taco.rs`). The Python model derives the same widths under
`QConfig.derived_widths` (`qtab/widths.py`), which `zktfm-v2` and every configuration
built from it set, and they are those of the Rust loader key by key on the exported
checkpoints. On the small case with test rows at 16, 32 and 64 standard deviations on
every other model input, the Rust model agrees bit for bit with the run which the
Python model exports, where it differed at the scores of `block0.feature` from the run
exported under the calibrated widths. The exports which the tests read predate this
and declare the calibrated widths, which the loader does not read, and the 10 recorded
runs of Table 3 have not been run again.

*The cost.* The wider scores cost the softmax in two ways. A site in a wide table
gets a table of `2^(b − 1 − σ)` rows for scores of `b` bits and a table shift of `σ`,
i.e. of 23 or 24 bits in the compressor where it was of 17 to 21, and a site whose
indices pass the 26 bits of a wide table, or whose pairs no longer fill a quarter of
its table, falls back to the select. A site under the select range-checks the part
beyond the table in two limbs where one often sufficed.
The LayerNorm costs a wider range check of the variance and of the remainder of the
mantissa per token, and the same two limbs per value for its output. Table 5 counts
the graphs of TACO's one-time phase and of a query, built from the exported
parameters with no witness, before and after.

**Table 5: the graphs before and after, TACO's one-time phase cut by blocks under its
default settings (G = 15, G = 5 at N = 128) and a query from its raw row under its
own. Committed entries are the advice of the proofs, padded.**

| Graph | Committed entries | Limbs | Rows of the tables | Softmax sites in a wide table |
|---|---|---|---|---|
| one-time, N = 128 | 4.95 · 10^8 to 5.24 · 10^8 (+5.8%) | +11.5% | 2.37 · 10^8 to 2.43 · 10^8 (+2.5%) | 30 to 0 of 420 |
| one-time, N = 1024 | 6.31 · 10^9 to 6.54 · 10^9 (+3.7%) | +2.3% | 2.65 · 10^8 to 3.83 · 10^8 (+45%) | 204 to 66, 97.2% of the pairs |
| one-time, N = 4096 | 5.150 · 10^10 to 5.209 · 10^10 (+1.1%) | +1.0% | 2.67 · 10^8 to 3.91 · 10^8 (+47%) | 210 to 120, 99.3% of the pairs |
| one-time, N = 8192 | 1.7482 · 10^11 to 1.7508 · 10^11 (+0.15%) | +0.05% | 2.67 · 10^8 to 4.40 · 10^8 (+65%) | 240 to 204, 99.97% of the pairs |
| TACO query, `K_tot` = 41 | 7.24 · 10^6 to 7.40 · 10^6 (+2.2%) | +0.5% | 1.96 · 10^6 to 2.10 · 10^6 (+6.8%) | none |
| v2 query, N = 1024 | 1.388 · 10^7 to 1.404 · 10^7 (+1.1%) | +0.2% | 1.97 · 10^6 to 2.10 · 10^6 (+6.8%) | none |

We observe that the lookups do not change and that the committed entries of the
one-time phase grow by 3.7% at N = 1024 and by less above, the pairs staying in wide
tables. The tables grow by about half, i.e. by 1.2 · 10^8 to 1.7 · 10^8 rows, against
1.8 · 10^9 lookups at N = 1024 and 7.7 · 10^10 at N = 8192. In a query, 131,072 of the
157,055 new committed entries are the multiplicities of the table of 17 signed bits
which the LayerNorm outputs now have of their own, the table of 18 bits staying for
the means of the sums of that width.

Table 6 gives the times on the development machine, 8 threads, under WHIR and the
default settings of each phase, two runs each.

**Table 6: before and after, the range of two runs.**

| | Prover (s) | Verifier (s) | Proof (bytes) |
|---|---|---|---|
| TACO query, PhishingWebsites, N = 4096, `K_tot` = 41, before | 1.42 to 1.67 | 0.08 to 0.09 | 1,527,807 |
| after | 1.41 to 1.43 | 0.09 | 1,577,871 |
| TACO query from its raw row, PhishingWebsites, N = 1024, before | 1.34 to 1.36 | 0.08 | 1,520,447 |
| after | 1.34 to 1.39 | 0.08 to 0.09 | 1,567,351 |
| v2 query, cmc, N = 128, before | 1.11 to 1.13 | 0.09 | 1,596,559 |
| after | 1.14 to 1.19 | 0.09 | 1,649,791 |
| v2 query, PhishingWebsites, N = 1024, before | 2.59 to 2.69 | 0.11 | 1,623,279 |
| after | 2.51 to 2.65 | 0.09 | 1,667,247 |
| v2 block 3, cmc, N = 128, before | 2.87 to 3.43 | 0.05 to 0.44 | 1,276,799 |
| after | 2.85 to 3.03 | 0.05 | 1,286,559 |
| TACO one-time phase, cmc, N = 128, 14 chunks, before | 35.7 to 37.4 | 0.92 | 21,339,570 |
| after | 36.7 to 37.2 | 0.95 to 1.01 | 21,703,330 |

We observe that a query's proof grows by 2.7 to 3.3%, about 50 kB, and that its
prover and verifier times stay within the spread of two runs. The one-time phase at
N = 128 commits 6.2% more entries (3.87 · 10^8 to 4.11 · 10^8, as the binary counts
them) and proves a proof 1.7% larger in a time we cannot tell from before, its softmax
taking 5.5 s where it took 3.6 s, of 36 s. We did not run the one-time phase above
N = 128, for which Table 5 is the estimate.

## The clamp of the training cells

This section brings the clamp of the model inputs of the training rows into the
preprocessing proof. The code is `clamp_excesses` and `prep_graph` in
`src/tabpfn/prep.rs`; the tests are `clipping_training_cells_relations` and
`clipping_training_cells` of `tests/prep.rs`.

*Why.* The preprocessing proof range-checked the quotient of each training cell to the
input clamp of 19 bits, where the model clamps it, on the ground that a standardised
training value cannot exceed 64 standard deviations. This holds for small training
sets only. A feature with one outlying cell among `N` rows puts that cell at about
`√N` standard deviations, and the lone feature of a group, whose scale is `√2` larger,
at about `√(2N)`. The quotient then passes the edge of the clamp from about 4,097 rows
on, and from about 2,049 for a lone feature, a row or two either way depending on the
grid. `qtab.intprep` clamps such a cell, `com_X` holds the clamped value, and the
prover refused the training set ("a training cell clips"). Table 7 gives the recorded
training sets of TACO with such a cell, found by `qtab.intprep` on the rows of each
shard, the quotients taken before their clamp.

**Table 7: the recorded training sets with a training cell beyond the input clamp,
i.e. without a preprocessing proof before this change.**

| Training set | N | Training cells beyond the clamp | Largest |
|---|---|---|---|
| TabArena, `coil2000_insurance_policies`, fold 1 | 6548 | 1 | 66.1 standard deviations |
| TabArena, `jm1`, fold 0 | 7256 | 2 | 66.5 |
| TabArena, `taiwanese_bankruptcy_prediction`, folds 0, 1 and 2 | 4546 | 7, 5 and 8 | 67.4 |
| folktexts, `ACSMobility`, fold 0 | 8192 | 1 | 90.5 |

We observe that 5 of the 71 TabArena runs of Table 3 have such a cell, on 3 of the 24
datasets, of which `coil2000_insurance_policies` clips nowhere else. None of the 12
shards of the 6 TabArena runs of two shards has one, nor any of the 510 shards of the
large runs. The 216 evaluation runs are of at most 1024 rows, below the threshold, and
we did not check them again. The Python model's counter of clipped inputs does not show
these cells, since the preprocessing clamps them before the model reads them. We did
not run the prover on these training sets, none of which is exported; the tests prove
synthetic training sets of the same kind.

*The relation.* The proof commits two excesses per cell, `over` and `under`, and takes
the quotient as `q = v + over − under` for the value `v` of `com_X`. The division
`d · 2^(13+h) + D' = 2D' · q + ρ` is that of before on `q`. The value is range-checked
to the 19 bits of the input site and each excess to 20 bits, and two products vanish:
`over · (2^18 − 1 − v) = 0` and `under · (v + 2^18) = 0`. This is the clamp of a query
cell (Part 4 of the architecture note, Section 4.7) with excesses of 20 bits where a
query's are of 36. Per cell it costs two committed values, two lookups and two
element-wise products. The clamp of the linear layers (`Arith::saturate`) would cost
four committed values, the quotient and `u`, `hi` and `lo`, two lookups and one
product, so that we keep the query's.

*Completeness.* The excesses fit their range check for every training set of at most
8192 rows. A deviation `d` is one of those whose squares sum to `Q`, so that `d² ≤ Q`,
and the divisor of a feature satisfies `4^h Q < (D' + 1)² (N − 1) κ`, which the proof
checks. As such, `|q| < 2^12 √((N − 1) κ) · (D' + 1) / D' + 1/2`, at most
`2^13 √(2 (N − 1)) + 1/2` for any divisor `D' ≥ 1`, i.e. at most `2^20 − 2` at 8192
rows. A constant assertion of `prep.rs` checks this bound (`TRAIN_EXCESS_BITS`), and an
excess is at most `|q|`. On the grid of a fitted schema the divisor is near `2^23` and
the quotient half of the bound. The largest excess we could build is of 655,361, on a
grid which leaves a feature of 8192 rows a divisor of 1, and the tests prove it.

*Soundness.* The value is in the range of the input site and the excesses are
nonnegative and below `2^20`, or below `2^22` under the limbs of the one-time phase,
whose table the range check then shares. The quotient is therefore an integer below
`2^23` in magnitude, both sides of its division are below `2^50`, and the division,
with its remainder in `[0, 2D')`, pins `q` over the integers. The two products involve
integers below `2^42`. They force `v` to the top of the range when `over ≠ 0` and to
the bottom when `under ≠ 0`, so that at most one excess is nonzero and `v` is the clamp
of `q`: within the range `v = q`, above it `v` is the top, below it the bottom. The
value under `com_X` is then determined by the raw rows, as before. The tests reject a
value left at its quotient beyond the site (at its range check), a value within the
site moved to the top or the bottom (at the product of its excess), and a quotient
moved by one (at the division, or at the range check of its remainder).

*The cost.* Table 8 gives the preprocessing proof before and after, under `prove-prep`
on the development machine, and the committed entries of its graph at larger sizes,
counted without a witness.

**Table 8: the preprocessing proof before and after. Times and sizes are measured, the
range of two runs, WHIR, limbs of 20 bits; the last four rows are counts of the graph
of 30 features and 2 classes, under the limbs of `prove-prep` and of the one-time
phase.**

| | Prover (s) | Verifier (s) | Proof (B) | Committed entries |
|---|---|---|---|---|
| cmc, N = 128, before | 0.19 to 0.20 | 0.006 | 363,258 | 1,591,580 |
| after | 0.20 | 0.006 to 0.007 | 366,266 | 1,595,676 |
| PhishingWebsites, N = 1024, before | 0.23 to 0.24 | 0.008 | 438,330 | 1,840,826 |
| after | 0.25 to 0.28 | 0.008 | 442,218 | 1,906,362 |
| N = 4096, limbs of 20 bits, before | | | | 2,643,642 |
| after | | | | 2,905,786 |
| N = 8192, limbs of 20 bits, before | | | | 3,712,666 |
| after | | | | 4,236,954 |
| N = 4096, limbs of 22 bits, before | | | | 6,574,688 |
| after | | | | 6,836,832 |
| N = 8192, limbs of 22 bits, before | | | | 7,643,740 |
| after | | | | 8,168,028 |

We observe that the proof grows by 0.8 to 0.9%. The prover takes about 0.01 s more at
`N = 128` and 0.02 to 0.04 s more at `N = 1024`, where two runs differ by as much. The
committed entries grow
by two per cell of the padded tensor of the raw rows: 0.3% at `N = 128`, 3.6% at
`N = 1024`, and 4.0 to 14.1% at 4096 and 8192 rows, where the range tables no longer
dominate. No table is added, since the range check of an excess shares the table of
the limbs. The preprocessing proof is a small part of the one-time phase: 0.20 s for
cmc at `N = 128` under `prove-prep`, against the 36 to 37 s of TACO's one-time phase on
the same training set (Table 6). We did not time the preprocessing proof inside that
phase, which runs it under limbs of 22 bits, nor above `N = 1024`.

## What remains

A feature constant on the training rows is outside the statement, and TACO is proven
on one shard. A schema whose grid leaves a feature a divisor of zero has no division
and no witness; the grid of a fitted schema puts the divisor near `2^23`.
