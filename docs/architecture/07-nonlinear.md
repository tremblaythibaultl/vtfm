# Part 7. Non-linearities: LogUp-GKR, tables, range checks and clamps

This part describes how zktfm proves everything which is not a sum or a product: the
lookups, the range checks of the rescales, the softmax with its exponential table and
deferred division, the LayerNorm, GELU, and the clamps. It assumes Part 2 for the
integer tools and why each relation pins its integer, Part 3 for the model operations
with their worked examples, and Part 6 for the graph, its nodes and its sumcheck
drivers. Where Parts 2 and 3 say which relation is checked, this part says how: which
nodes are committed, which tables are looked up, and what the verifier evaluates
itself. It plays the role of Sections
4.3.2 to 4.3.5 of DeepProve and of its Appendices A.3, B.2, B.6, B.7 and C. The overall
pattern is DeepProve's: a non-linear map is either a lookup into a public table or an
advice value checked by a few range checks and a polynomial identity. The differences
are in the details. We prove the integer function exactly, with no tolerance on the
softmax or the LayerNorm, and every check ends as a claim in the same graph of Part 6.

## 7.1 The LogUp identity

A *site* is a set of lookups of one layout: tuple columns `v_0, …, v_k`, each a named
tensor with a public scale `c_i`, looked up against the index and the `k` value
columns of one table (`src/logup/instance.rs:53`). For challenges `α, β ∈ K`, a looked-up
tuple is compressed as

    s(x) = Σ_i β^i c_i v_i(x),

and row `j` of a table of index offset `o` and value columns `T_1, …, T_k` as

    t_j = (j + o) + Σ_{i ≥ 1} β^i T_i[j],

so that a pair lookup `(in, out)` is `s = in + β · out` against `t_j = j + β · T[j]`.
An instance is one table and the sites which look into it, and it proves the
logarithmic-derivative identity (`src/logup/instance.rs:1-3`)

    Σ_l Σ_x mask_l(x) / (α − s_l(x)) = Σ_j μ_j / (α − t_j),

with `μ` the multiplicities. As an identity of rational functions in `α`, it implies
that every looked-up tuple is a row of the table whatever the multiplicities are,
provided the number of lookups is below `p` (Haböck's LogUp). As such, the
multiplicities need no range check. The verifier checks the identity on the roots of
the fraction trees, `Σ_l p_l / q_l = p_T / q_T`, rejecting a zero denominator
(`src/logup/instance.rs:656`).

*Masks on the numerators.* The numerators of a site are the mask of its layout, 0 on
the padded positions, which the verifier evaluates in closed form at the leaf point.
A padded position then looks up nothing whatever it holds. The zero padding of the
tensors would not do, since the tuple `(0, 0)` is not a row of every table.

*Padded tables repeat their last row.* A table of `size` rows is stored over
`⌈log2 size⌉` variables, and its padded rows repeat the last row, index included
(`src/logup/table.rs`, module documentation). A padded row filled with zeros would be
the row `(j, 0, …, 0)` for an index `j` beyond the table: a prover which put a
multiplicity there could look up, e.g., the index `2^16 + 1` of the exponential with
output 0. With the repetition, a multiplicity on a padded row only splits that of the
last row. The index column is then `min(j, size − 1) + o`, whose multilinear extension
the verifier evaluates in `O(log size)` operations, as a mask
(`src/logup/table.rs:74`).

*Multiplicities.* The prover counts them before the proof, in one histogram per task
merged at the end (`src/logup/instance.rs:392`). A tuple which is not a row has no
honest multiplicity and is an error at this step.

## 7.2 The fraction trees, stacked and lean

Each side of the identity is a binary tree of fractions `(p, q)`, reduced from the root
to the leaves by the fraction layer of Part 6, one sumcheck of degree 3 per layer. This
is LogUp-GKR, as in DeepProve (Appendix A.3, "we use the lookup PIOP proposed by
[PH23]"), with three choices of our own.

*Stacks of sites* (M8, `src/logup/instance.rs:9-29`). The sites of an instance are laid
out the largest first in stacks of at most `2^22` leaves (`STACK_VARS`,
`src/logup/instance.rs:281`), so that each site is an aligned slice of its stack and no
site is padded to another's size. Each stack is one tree; the leaves of a stack which
no site covers are the fraction `0/1`, and a site larger than a stack is a stack of its
own. At the leaf point `r = (r_hi, r_lo)` of a stack the prover sends the tuple columns
of each of its sites at the site's coordinates `r_lo`, and the verifier recombines the
leaves as

    q(r) = Σ_s eq(sel_s, r_hi) · (α − Σ_i β^i c_i ṽ_{s,i}(r_lo)) + (1 − Σ_s eq(sel_s, r_hi)),
    p(r) = Σ_s eq(sel_s, r_hi) · mask_s(r_lo),

as the boxes of WHIR are recombined (Part 8). The table is one more tree over its rows,
whose numerators are the multiplicities and whose leaves the verifier checks against
`α − index(r) − Σ_i β^i T̃_i(r)`. The reduction returns a claim on every tuple column,
which enters the graph like any other claim, one on the multiplicities, and one on
every value column of the table: a public column is evaluated by the verifier, a
committed one (the exponential and GELU, under `com_W`) is opened
(`src/gkr/proof.rs:1530-1540`).

*One tree at a time.* The prover builds a tree, sends its root, reduces it and drops
it before it builds the next (`src/logup/instance.rs:722-756`). A root sent after the
challenges of an earlier tree is no freer for it, since its own reduction, whose
challenges follow it, binds it to its leaves. As such, the prover holds the largest
stack of an instance and not their sum.

*Trees above their leaves*, which the code and the notes call *lean* fraction trees
(`src/sumcheck/fraction.rs:25`, `prove_lean` at `src/sumcheck/fraction.rs:351`). The
leaves of a stack are never materialised in the extension. A leaf is computed from the narrow columns of its site when it is needed,
the first layer is built from them directly, and the last sumcheck of the reduction
reads the leaves through the columns until its first fold (`docs/memory.md`, Section
5). This saves 11 GB on a block chunk of TACO at N = 4096 and makes the lookups 11%
faster, with the same proofs.

*Grinding before α.* The identity holds for a wrong lookup at no more than
`2 · leaves` values of `α` in `K`, with `leaves` the leaves of every tree of the
instance, so that a round errs with probability about `2^(1 + ⌈log2 leaves⌉ − 128)`.
The prover therefore grinds before `α` and `β` by

    pow_bits = max(0, 1 + ⌈log2 leaves⌉ + 100 − 127)

bits (`src/logup/instance.rs:247`), which the verifier derives from the shape of the
instance and binds in the transcript before it checks the witness
(`src/logup/instance.rs:620-654`). An instance of at most `2^26` leaves grinds nothing;
each instance reaches 100 bits. The grinding is deterministic: the smallest valid
witness, so that a proof does not depend on the threads (`src/sumcheck/grind.rs:26`).

*Grouping.* The sites of a proof are grouped into instances by a policy: one instance
per table (the default), per table and site, or per table and chunk
(`src/logup/group.rs:22`). An instance pays the tree of its table once, so that one
instance per table pays fewest table rows. The instances are proven one after the
other, in the order of their first site.

## 7.3 Range checks, limbs and narrow tables

A range check of `b` bits is done by `RangeCheck` (`src/logup/range.rs:32`) through the
builder's `range_check` (`src/gkr/graph.rs:898`). It works as follows:

1. a value of at most `limb_bits` bits is its own limb and is looked up directly, with
   no advice, in the table `[0, 2^b)` of its own width, `range<b>`;
2. a wider value is split in limbs of `limb_bits` bits, least significant first, each
   limb an advice node of kind `Limb`, and each looked up in the range table of its
   width; the top limb is looked up in the table of its own, narrower width;
3. the recomposition `v = Σ_k 2^(limb_bits · k) · limb_k` is a zero-check;
4. a signed value of `b` bits is checked as `v + 2^(b−1) ∈ [0, 2^b)`. With one limb it
   is looked up in `srange<b> = [−2^(b−1), 2^(b−1))`, a range table of index offset
   `−2^(b−1)`. With several, the limbs are those of `v + 2^(b−1)`, and the
   recomposition is `v + 2^(b−1) · mask − Σ_k 2^(limb_bits · k) limb_k = 0`, the
   public mask making the constant vanish on the padded positions.

`limb_bits` is a setting bound by the graph's description: 18 for a query, 22 for the
one-time phase, 20 by default in the library (`src/tabpfn.rs:249-251`,
`src/logup/range.rs:27`). Part 11 gives the measurements behind these choices.

*Why the top limb gets its own table.* The plan first checked a value `v` of `w < 20`
bits by one lookup of `v · 2^(20 − w)` into `[0, 2^20)`. This proves only that
`v · 2^(20−w) mod p ∈ [0, 2^20)`, which `v = 2^(−(20−w)) mod p`, a field element of 64
bits, satisfies. `docs/logup.md` gives the attack: a 21-bit remainder
`r = l_0 + 2^20 l_1` with `l_1 = (2^20 − 1) · 2^(−19) mod p` passes the scaled lookup
and the recomposition, and breaks the uniqueness of the quotient. As such, every limb
is looked up in the table of its own width, whose table side costs `2^w` rows per proof
(`RangeCheck::table_name`, `src/logup/range.rs`). The scaled form was removed from the
code, since no graph used it.

*Small tables and scaled indices.* `[0, E)` with `E = 192` checks the remainders of the
LayerNorm mean and variance in one lookup each (`src/tabpfn/setup.rs:123`). The powers
of two of the LayerNorm are a table of 15 rows, one per even exponent `s ∈ [−16, 12]`,
indexed by `s / 2` at offset `−8` (`src/tabpfn/setup.rs:108`). The site looks `s` up
with the public scale `1/2`. This also proves `s` even: an odd `s` is
`s · 2^(−1) mod p`, which is no index of `[−8, 6]`.

## 7.4 The rescale

Every linear layer and every LayerNorm output ends in a rescale (DeepProve's
"requantization", Section 4.3.2). The relation is

    acc = 2^s · q + r,     0 ≤ r < 2^s,

the remainder an advice range-checked to `s` bits, the quotient either an advice under
the zero-check `acc − 2^s q − r = 0` or the linear expression `(acc − r) / 2^s`
(`src/gkr/graph.rs:956-994`). A shift of 0 is refused, since a range check of one bit
would admit `r ∈ {0, 1}` and two quotients. Rounding is floor everywhere. The
correspondence with DeepProve is direct: their decomposition of the input in `k`-bit
chunks, of which the low ones are range-checked and the high ones are the output, is
our remainder in limbs and our quotient; their clamping of the output is our proven
clamp below.

The shift of a layer is one number. The quantization exports per-channel power-of-two
weight scales, and the export brings every channel to the largest exponent of its layer
by multiplying its integer weights by `2^(g_max − g_c)` (`docs/plan.md`, Section 4,
item 1; Part 3, Section 3.2). The quotients are identical, since
`⌊a · 2^d / 2^(s+d)⌋ = ⌊a / 2^s⌋`, and a single shift removes the variable-width
remainder which per-channel shifts would need. Part 2, Section 2.3, gives a worked
rescale and why the quotient must be bounded for the relation to pin it.

## 7.5 The proven clamp

The model saturates the quotient of every linear layer and of every attention output
to the calibrated width of its site. Until `docs/clamps.md`, the graphs range-checked
these quotients instead, so that a row on which a clamp clips had no witness. The
clamp is now proven, after DeepProve's Appendix C, by `Arith::saturate`
(`src/tabpfn/arith.rs:188-224`); Part 2, Section 2.5, gives the calibration of the
widths and a table of three worked cases. The clamp of `x` to the signed range
`[L, H] = [−2^(b−1), 2^(b−1) − 1]` works as follows:

1. the prover commits the high part `u` of `x`, and the graph takes
   `v = x − 2^(b−1) · u`, range-checked to `b − 1` bits;
2. the prover commits two selectors `hi` and `lo`, and the triple `(u, hi, lo)` is
   looked up in the public table `clip`, whose rows are `(u, [u ≥ 1], [u ≤ −2])` for
   `u` in the signed range of `CLIP_BITS = 10` bits (`src/tabpfn/setup.rs:130-145`);
3. the output is the linear expression

       y = x − (hi + lo) · x + H · hi + L · lo,

   with one element-wise product `(hi + lo) · x`.

As such, `u` and `v` are small integers, and so is `x = 2^(b−1) u + v`. `x` lies within
the range exactly when `u ∈ {−1, 0}`, above `H` exactly when `u ≥ 1` and below `L`
exactly when `u ≤ −2`. The selectors are then functions of `x`, and `y = clamp(x)`
with no choice left to the prover; `y` needs no range check. Compared with
DeepProve's unsigned and signed clamping of Appendix C, which multiplies `ZeroOut`
indicators of every high chunk, our clamp has a single high part and one 3-column
lookup, which the 10 bits of `CLIP_BITS` make sufficient: the worst accepted input
gives a quotient at most 6 bits beyond its clamp (`docs/clamps.md`, "Completeness"),
and `clamps_reach_every_accepted_input` checks every site of the checkpoint.

Per clamped value this costs three committed values, one lookup and one element-wise
product. `docs/clamps.md`, Table 2, measures 37% more prover on a block chunk at
N = 128 and nothing measurable on a query at N = 1024.

*The sites without a clamp.* Four kinds of site keep no clamp in the proven function:
the residual additions, the addition of the column embeddings to the embedded inputs,
the scores and the LayerNorm outputs (`docs/plan.md`, Section 3.8, item 3). The model
clamps them, and the checks which follow them in the graph are sized by their widths:
the range check of a LayerNorm mean and of its variance, the wide table or the range
check of a softmax, the range check of a LayerNorm output. While these widths were
calibrated, an input beyond one of them had no witness, which `docs/clamps.md`,
"Worst-case widths", reports on 3 of 24 new datasets. The widths are now the worst
case of the operands of each site, which the proven clamps of the linear layers bound
for every input (`src/model/widths.rs`):

1. a score is a sum of `D = 32` products of a query of `bq` bits and a key of `bk`,
   i.e. at most `2^(bq + bk + 3)` in magnitude, and its width is `bq + bk + 5` bits;
2. a sum is one bit wider than the wider of its two terms, a LayerNorm output of 17
   bits or the stream which enters block 0, and the clamped output of a linear layer;
3. a LayerNorm output is below `√E · 2^f + 1` in magnitude whatever its input, i.e.
   of 17 bits (Part 3, Section 3.6).

The loader overwrites the widths of the file with these, the digest of `com_W` binds
them, and the graph builder refuses a width below its worst case
(`bounds::worst_case`, `src/tabpfn/bounds.rs`). As such, the model's clamp never binds
at these sites, the proven function is the model's on every input the verifier
accepts, and every such input has a witness. `clipping_row_relations` of
`tests/tabpfn.rs` checks it on the rows of `docs/clamps.md`, Table 1, up to the edge
of the input clamp. Their values stay bounded below the field in every case (Section
7.8).

## 7.6 The softmax and the deferred division

The attention of the integer semantics v2 (Part 3, Section 3.5, which follows one row
of three keys through it) is the most expensive relation of the one-time phase, since it
is paid per pair `(query row, key)`. Its arithmetisation works as follows (`Arith::softmax` and `Arith::division`,
`src/tabpfn/arith.rs:339-467`).

*Scores.* The queries and keys leave their linear layers at `k` fractional bits, 8 in
TabPFN v2 and TACO's predictor, 10 in TACO's compressor (`src/tabpfn/arith.rs:114-127`).
The scores `S = Q · Kᵀ` carry `2k` fractional bits and are never rescaled: they are a
`Matmul` node with no advice.

*Maximum.* For each row the prover commits the maximum `m` over the real keys. The
masked difference `d_i = mask_i · m − s_i` is a linear edge, equal to
`mask_i · (m − s_i)` since the scores vanish on the padded keys. The vanishing product

    Π_i (d_i + 1 − mask_i) = 0

over the keys of each row shows that `m` is one of the real scores: a padded leaf is 1
and a real leaf is `m − s_i` (`src/tabpfn/arith.rs:417-424`). The lookup below shows
`d_i ≥ 0`, i.e. that `m` is at least every real score. This replaces DeepProve's
argmax (Protocol 9), whose range check of `m[i] − X[i, j]` and grand product of the
differences are the same two facts.

*Exponential.* The index of the exponential table is the high part of `d`: with the
table's shift `σ_e` (7 in v2, 11 in the compressor of TACO,
`src/tabpfn/arith.rs:25-29`), `d = 2^{σ_e} h + ρ` with `ρ ∈ [0, 2^{σ_e})` committed and
range-checked, and `h = (d − ρ) / 2^{σ_e}` a linear edge with no advice
(`src/tabpfn/arith.rs:359-366`). The table `exp` has `2^16` entries `T[j]` and a
trailing 0 at index `2^16`, so that the model computes `e = T[min(h, 2^16)]`
(`src/model/ops.rs:306-359`). There are two arithmetisations of the clipped index:

1. *The select* (`src/tabpfn/arith.rs:389-426`). A committed `σ` selects the pairs
   beyond the table, the looked-up index is `ι = h + σ · (2^16 − h)` through one
   element-wise product `σ · h`, and the triple `(ι, e, σ)` is looked up in the table
   whose third column is 1 at the trailing row only (`src/tabpfn/setup.rs:51`). As
   such, `σ` is a bit with no Boolean check, and is 1 exactly when the index is
   `2^16`. Further, `σ · (h − 2^16)` is range-checked to the bits of the differences
   less `σ_e`: a `σ` of 0 beyond the table looks up an index past it, and a `σ` of 1
   within it makes that product negative. The differences `d` have one bit less than
   the width `b` of the scores, since a score is in `(−2^(b − 2), 2^(b − 2)]`
   (`difference_bits`, `src/tabpfn/arith.rs`);
2. *The wide table* (`src/tabpfn/arith.rs:367-388`, `docs/speed.md`, Section 6). One
   lookup of `(h, e)` into `expw<b>`, the exponential over every index below `2^b`,
   `T[j]` below `2^16` and 0 from there on (`src/tabpfn/setup.rs:72`). The lookup
   shows `h ∈ [0, 2^b)` and `e` at once, so that `σ`, its product and its range check
   disappear. A pair then commits `ρ` and `e` and makes two lookups, where the select
   commits three to five values and makes three or four. The indices of a site have
   the bits of its differences less `σ_e`. A site is wide when its
   indices have at most `max_bits = 26` bits and its pairs are at least a quarter of
   the rows of its table (`WideExp::holds`, `src/gkr/graph.rs:203`), since a table
   larger than its lookups costs more than the select it replaces. The wide table is
   public: the verifier evaluates its column, of at most `2^26` entries.

The committed `e` is zero on the padded keys, which the opening checks, so that no
mask product is needed. The row sum `S = Σ_i e_i` is a `Sum` edge, free in the proof.

*Deferred division.* The weighted sum is taken on the raw exponentials,
`O = Σ_i e_i · V_i`, a batched `Matmul`, and the division by the row sum is done once
per output rather than once per pair (`src/tabpfn/arith.rs:433-467`):

    O_j = y_j · S + ρ_j,     0 ≤ ρ_j < S,

a zero-check on `O − y · S − ρ` with `y · S` an element-wise product, and two range
checks of `17 + ⌈log2 keys⌉` bits on `ρ_j` and on the gap `S − 1 − ρ_j`
(`src/tabpfn/arith.rs:454-465`). The `2^16` of the exponentials cancels against `S`,
so that the quotient is directly in the format of the attention output, and `y` is
then clamped by the proven clamp. `S` is never zero, since the row holds its maximum
and `T[0] = 2^16`.

DeepProve proves the softmax as zkLLM does: a committed shift `Z` so that
`Y = exp(−(X − Z))`, a lookup of the exponential and a check that every row sums to
approximately `Quant(1.0)` (Protocol 12). We instead prove the exact integer function,
row sum and floor division included. This is what makes the cache of the one-time
phase a function of the training rows, entry by entry, which every verifier of a query
expects. The price is the division per output, which the deferral makes
`N / 32` times cheaper than a division per pair.

## 7.7 The LayerNorm and GELU

*LayerNorm* (`Arith::layernorm`, `src/tabpfn/arith.rs:527-655`; the model and a worked
example on four values are in Part 3, Section 3.6). On a token of `E = 192` values
`x_i` (lanes padded to 256), the model computes the floor mean, the floor
variance plus `ε = 168`, writes the variance as `m · 2^s` with `s` even and
`2^22 ≤ m < 2^24`, takes the exact reciprocal square root `r = ⌊2^t / √m⌋` with
`t = 31`, and outputs `⌊(x_i − μ) · r / 2^(t + s/2 − f)⌋` for `f = 12`
(`src/model/ops.rs:499-568`). No square root, inverse or float is ever proven: every
quantity is an advice checked by inequalities. The relations are:

1. *Mean.* `Σ_i x_i = E · μ + r_μ` with `r_μ ∈ [0, E)` looked up in `lnrem`, and `μ`
   range-checked, signed, to the width of the residual site which produced `x`, the
   worst case of its two terms. The sum is a `Sum` edge;
2. *Centring.* `c_i = x_i − mask_lane · μ`, which is `mask_lane · (x_i − μ)` since the
   stream vanishes on the padded lanes;
3. *Variance.* `Q = Σ_i c_i²` (an element-wise square and a sum) and
   `Q = E · V − E · ε · mask_tok + r_V`, i.e. `V = ⌊Q / E⌋ + ε`, with `r_V ∈ [0, E)` and
   `V` range-checked to `VARIANCE_BITS = 44` (`src/tabpfn/setup.rs:50`). The check on
   `V` is needed: without it the relation on `Q` holds modulo `p` only and leaves `V`
   one of `E` field elements, one per `r_V`. The 44 bits hold the variance `M² + ε` of
   every input of magnitude `M < 2^22`, and the graph builder refuses a checkpoint
   whose widest sum exceeds it;
4. *Exponent and mantissa.* `s` is committed and looked up at `s/2` in `lnpow`, which
   returns `2^a`, `2^c` and `2^((s_max − s)/2)` for `a = max(−s, 0)`,
   `c = max(s, 0)`, `s_max = 20`. Then `V · 2^a = m · 2^c + ρ_m` by a zero-check with
   two element-wise products, `ρ_m` and `2^c − 1 − ρ_m` range-checked to `s_max` bits
   (which forces `ρ_m = 0` when `c = 0`), and `m − 2^22 ∈ [0, 2^24)` and
   `2^24 − 1 − m ∈ [0, 2^24)` (`src/tabpfn/arith.rs:574-620`). The pair `(m, s)` is
   then unique, since `s` is even;
5. *Reciprocal square root.* `r` is committed with `r − 1 ∈ [0, 2^20)`, i.e.
   `r ∈ [1, 2^20]`, and the defining inequalities `r² m ≤ 4^t < (r + 1)² m` are checked
   as two differences of 46 bits,

       A = 4^t − r² m ∈ [0, 2^46),     (2r + 1) m − 1 − A ∈ [0, 2^46),

   with `r²`, `r² m` and `r m` element-wise products (`src/tabpfn/arith.rs:621-648`).
   The bound on `r` is not optional: a check of 21 bits would let `r² m` reach
   `2^66` and wrap, and `docs/gkr.md` gives `r' = 1,657,944` against the honest
   `741,455` at `m = 2^23`, which passes both differences;
6. *Output.* The shift `t + s/2 − f` depends on `s`, so it is normalised by the third
   power: `c_i · r · 2^((s_max − s)/2) = 2^(t + s_max/2 − f) · y_i + r_i`, a fixed shift
   of 29 bits, `r_i` range-checked and `y_i` range-checked, signed, to the 17 bits of
   the LayerNorm site.

DeepProve's RMSNorm and LayerNorm (Protocols 10 and 11, Appendix C) also avoid the
square root and the inverse, but prove the output only up to an error bound on the sum
of squares of the output. We prove the exact integer LayerNorm of the semantics, at
eight advice values per token against `2E` of output and remainder, i.e. about four
committed values and three lookups per value.

*GELU.* `y = T_gelu[x]` is one pair lookup of `(x, y)` into a table of `2^20` rows at
offset `−2^19`, so that the looked-up input is `x` itself (`src/tabpfn/setup.rs:91`,
`src/tabpfn/arith.rs:672-679`). Its input is the clamped quotient of the previous
linear layer, which the clamp keeps within the 19 or 20 bits of the table. This is
DeepProve's B.2.1, "merging requantization with GELU", in the case where the input is
already of the table's width. The module documentation of `src/tabpfn/query.rs:22-26`
and the comment of `Arith::mlp` (`src/tabpfn/arith.rs:657-658`) still say that a GELU
input has no clamp; since `docs/clamps.md`, `Arith::linear` clamps every linear layer,
a GELU's input included (`src/tabpfn/arith.rs:238-240`, `src/tabpfn/arith.rs:324`).

## 7.8 The integers stay below the field

Every relation is checked modulo `p` and holds over the integers provided its terms
are below `2^63` in absolute value (`FIELD_BITS`, `src/tabpfn/bounds.rs:31`). Range
checks bound the advice, and `bounds::bounds` derives the rest from the widths of the
public parameters (`src/tabpfn/bounds.rs:46`). The inputs of a linear layer are a
LayerNorm output, an attention output, a GELU output, a model input or the stream
after the embedding, each bounded by its range check, its lookup or its clamp. A layer
of `n` inputs and `w`-bit weights then accumulates at most `⌈log2 n⌉ + w + x` bits
(one more with a bias), and the clamped quotient pins the other side of its rescale to
`clamp + CLIP_BITS − 2 + s + 1` bits. A layer whose bound reaches 63 bits is refused
when the graph is built. The relations of a LayerNorm are bounded in the same way from
the width `b` of the sum it reads (`bounds::worst_case`): its input and its mean are
below `2^(b − 1)` in magnitude and a centred value below `2^b`, so that the sum of
the squares is below `E · 4^b` and the output product `c · r · 2^((s_max − s)/2)` below
`2^(b + 20 + 18)` whatever exponent the prover looks up, i.e. `2^61` at the widest sum
of the v2 export, of 23 bits. A checkpoint whose bound reaches 63 bits is refused. The
variance times `2^max(−s, 0)` is below `2^60` and the mantissa times `2^max(s, 0)`
below `2^44`. The widest honest integers are the attention accumulator at
41 bits and the LayerNorm product at 40 bits for v2 (`docs/plan.md`, Section 4), and
the 46-bit differences of the reciprocal square root. The preprocessing has constant
assertions of its own (Part 4, Section 4.6, `src/tabpfn/prep.rs:117-123`).

## 7.9 The tables of a proof

Table 7.1 lists the tables the graphs of the model register, with where their value
columns live.

**Table 7.1: the tables of the model's graphs.**

| Table | Rows | Columns | Where | Code |
|---|---|---|---|---|
| `exp` | `2^16 + 1` over 17 variables | index, `e`, `beyond` | value columns under `com_W` | `src/tabpfn/setup.rs:51` |
| `expw<b>`, `b ≤ 26` | `2^b` | index, `e` | public, evaluated by the verifier | `src/tabpfn/setup.rs:72` |
| `gelu` | `2^20` at offset `−2^19` | index, `y` | value column under `com_W` | `src/tabpfn/setup.rs:91` |
| `lnpow` | 19 at offset `−8` | index, `pa`, `pc`, `pf` | public | `src/tabpfn/setup.rs:113` |
| `lnrem` | `E = 192` | index | public | `src/tabpfn/setup.rs:123` |
| `clip` | `2^10` at offset `−2^9` | index, `hi`, `lo` | public | `src/tabpfn/setup.rs:135` |
| `range<w>`, `srange<w>` | `2^w` | index | public | `src/logup/table.rs:202-217` |

We observe that only the two large tables of the checkpoint are committed. Their value
columns are parameters named `<table>/<column>` (`src/gkr/graph.rs:810`), so that the
verifier never evaluates a multilinear polynomial of `2^20` entries itself. The wide
tables are an exception, evaluated by the verifier, since they are functions of `exp`
and of `b` alone. The index columns of every table are evaluated in closed form.

In the next part, we describe how the commitments of the parameters, the inputs and the
advice are made and opened.
