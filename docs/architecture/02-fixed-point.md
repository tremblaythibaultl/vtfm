# Part 2. Fixed-point arithmetic and what a proof checks about it

This part explains, from the ground up, how the real numbers of Part 1 become integers,
and what a proof over Goldilocks must check for each integer operation to be sound. It
assumes Part 1 for the vocabulary (tokens, lanes, linear layers, softmax) and nothing
about quantization. Each tool is given as a definition, a small example and the
relation the proof checks, with the argument that the relation, checked modulo
`p = 2^64 − 2^32 + 1`, pins the integer the model computes. Part 3 then applies these
tools to the model operator by operator, and Part 7 gives the arithmetisation of each
relation in the graph prover.

## 2.1 Fixed-point numbers

A *fixed-point number with `f` fractional bits* is an integer `X` standing for the real
number `X / 2^f`. Its *resolution* is `2^−f`: at `f = 12`, the stream of the model,
consecutive values differ by `1/4096 ≈ 2.4 · 10⁻⁴`. A real `x` is put on this grid by
`X = round(x · 2^f)`, e.g. `1.7` becomes `round(6963.2) = 6963`, which stands for
`1.69995`. Negative numbers are negative integers: `−1.7` is `−6963`.

The *format* of a quantity is its number of fractional bits `f` and its *width* `b`, the
number of signed bits its integer may take, i.e. `X ∈ [−2^(b−1), 2^(b−1) − 1]`
(`qtab/qconfig.py:1-5`). At `f = 12` and `b = 19`, the range is `[−262144, 262143]`,
i.e. `[−64, 64)` in real units. Every format of the model is static: `f` and `b` are
fixed per *site*, i.e. per operation of the model, such as `block3.item.q:linear`,
independently of the data. Every scale is a power of two, so that changing the format
is a shift.

*Integers in the field.* The proof works over `F_p`, `p = 2^64 − 2^32 + 1`. An integer
`z` is embedded as `z mod p`, so that a negative integer becomes `p − |z|`
(`embed`, `src/poly/tensor.rs:12-19`). A relation checked in `F_p` is a relation
modulo `p`. It says something about the integers only if no term can wrap around `p`,
which is the thread of the soundness arguments below. We use one rule throughout. If
two integer expressions `A` and `B` are each of absolute value below `2^62`, then
`|A − B| < 2^63 < p`, so that `A ≡ B mod p` implies `A = B`. zktfm enforces it with
the constant `FIELD_BITS = 63`, the first width it refuses: a relation whose terms
could need 63 bits is rejected when its graph is built (`src/tabpfn/bounds.rs:29-31`).
Where the rule does not apply directly, as for the square root of Section 2.8, we say
why the relation is still sound.

## 2.2 Sums and products

*Sums.* Two numbers of the same `f` add as integers, exactly. Numbers of different `f`
are first aligned by an exact left shift of the coarser one, a multiplication by a
power of two. A sum of `n` terms of `b` bits has at most `b + ⌈log2 n⌉` bits.

*Products.* The product of `X / 2^f1` and `Y / 2^f2` is `XY / 2^(f1 + f2)`: the
integer product carries `f1 + f2` fractional bits, exactly. A dot product of `n` such
products, e.g. a linear layer of 192 inputs, is an integer of `f1 + f2` fractional bits
and of at most `b1 + b2 − 1 + ⌈log2 n⌉` bits. For example, an input at `f = 12` against
a weight at `g = 18` fractional bits gives an *accumulator* at 30 fractional bits, which
must be brought back to the format of the output. Sums and products are what a
sumcheck proves natively; they need no witness.

## 2.3 The rescale: a right shift that rounds down

To bring an accumulator `A` at `f_A` fractional bits to a format of `f` fractional bits,
the model drops `s = f_A − f` bits:

    q = ⌊A / 2^s⌋,     r = A − 2^s q ∈ [0, 2^s).

This is an arithmetic right shift `A >> s`. It rounds toward `−∞`, not toward 0: `7 >> 1`
is 3 but `−7 >> 1` is `−4` (`shift`, `src/model/ops.rs:54-66`, tested at
`src/model/ops.rs:851-862`). The *remainder* `r` is what the shift drops, always
nonnegative. Every rescale of the model rounds down (`qtab/qconfig.py:22-27`), since
the floor is the plain Euclidean division, which a quotient and a remainder express
directly.

*Example.* `A = −12345` at 7 bits too many, `s = 7`: `A / 128 = −96.45`, so that
`q = −97` and `r = −12345 + 97 · 128 = 71`. A realistic one: the query layer
`block0.item.q` takes inputs at 12 fractional bits and pre-shifted weights at 18
(Part 3, Section 3.2), so that its accumulator has 30, and outputs queries at 8, a
shift `s = 22` (it is the layer's metadata in the export). An accumulator
`A = −1,234,567,890`, i.e. `−1.14978`, gives `q = −295`, i.e. `−295/256 = −1.15234`, and
`r = 2,751,790 < 2^22 = 4,194,304`.

*What the proof checks.* The prover supplies `q` and `r` as witnesses (*advice*) and the
proof checks three facts:

1. `A − 2^s q − r = 0` at every position, a *zero-check* (Part 6, Section 6.4);
2. `r ∈ [0, 2^s)`, a *range check* (Section 2.4);
3. `q` lies in a known small range, by the clamp which follows the rescale (Section 2.5)
   or by a range check.

*Why it is sound.* Fact 2 makes `r` a small nonnegative integer. Fact 3 makes `q` a
small integer. `A` is an integer of known width, since it is a sum of products of
bounded integers. Provided `|A|` and `|2^s q + r|` are below `2^62`, the zero-check
modulo `p` is an equality over the integers (Section 2.1), and Euclidean division is
unique, so that `q = ⌊A / 2^s⌋`. Fact 3 is not optional. Without it, the prover could
take any `r ∈ [0, 2^s)` and `q = (A − r) · 2^−s mod p`, a field element of 64 bits
which satisfies fact 1 modulo `p` but is no integer the model computes. The bound which
fact 3 gives is checked for every linear layer when its graph is built: `bounds::bounds`
derives both sides' widths from the widths of the checkpoint and refuses a layer which
could reach 63 bits (`src/tabpfn/bounds.rs:46-92`).

*Its cost.* One committed remainder per output and its range check. When the quotient
is then clamped or range-checked anyway, it need not be committed: it is the linear
expression `(A − r) / 2^s`, and fact 1 holds by construction. This is the "quotient
reduced through" of the one-time phase (Part 6, Section 6.2).

## 2.4 Range checks by lookup

A *range check* proves `v ∈ [0, 2^b)`. zktfm proves it by a *lookup*: the prover shows
that `v` is a row of the public table `range<b> = {0, 1, …, 2^b − 1}`, and LogUp-GKR
proves all lookups into one table at once (Part 7, Section 7.1). LogUp proves that every
looked-up value is a table row as an element of `F_p`, hence an integer in `[0, 2^b)`,
whatever the prover does, provided the number of lookups is below `p`.

A table of `2^b` rows costs `2^b` leaves on the table side of every proof, so that wide
values are split into *limbs*. With limbs of `w` bits, a value of `b > w` bits is
written `v = Σ_k 2^(w k) · ℓ_k`, each limb `ℓ_k` an advice looked up in `range<w>`, the
top limb in the table of its own, narrower width, and the recomposition is a
zero-check (`src/logup/range.rs:1-20`). For example, the remainder `r = 2,751,790` of
Section 2.3, checked to 22 bits, is one lookup in `range22` with limbs of 22 bits (the
default of the one-time phase). With limbs of 18 bits (the default of a query) it is
`r = 130,350 + 2^18 · 10`, a lookup of `130,350` in `range18`, one of `10` in `range4`
and the zero-check `r − ℓ_0 − 2^18 ℓ_1 = 0`. A 46-bit value under limbs of 22 bits is
three limbs of 22, 22 and 2 bits. The recomposition holds over the integers since every
limb is below `2^22` and the sum below `2^46`.

A *signed* range check of `b` bits proves `v ∈ [−2^(b−1), 2^(b−1))` by checking
`v + 2^(b−1) ∈ [0, 2^b)`, either with one lookup in a table of index offset `−2^(b−1)`
or with the limbs of `v + 2^(b−1)`. Why each limb has a table of its own width, and the
attack on the cheaper alternative, are in Part 7, Section 7.3.

## 2.5 Clamps and their calibration

*Definition.* The *clamp* of an integer `x` to `b` signed bits saturates it:

    clamp_b(x) = min(max(x, −2^(b−1)), 2^(b−1) − 1)

(`clamp_into`, `src/model/ops.rs:613-634`). The model clamps the output of every
operation which has a width, at the width of its site (`Ops::finish`,
`src/model/ops.rs:176-205`).

*Why the model clamps.* A clamp bounds every intermediate value of the model, for any
input. As such, the widths of every later step are known in advance: the tables can be
sized, the accumulators bounded, and the bound of Section 2.1 checked once per
checkpoint rather than per input. Without clamps, a test row far from the training
distribution would produce wider and wider integers until one wraps.

*Calibration.* The width of a site is not a choice per site by hand. It is *calibrated*:
the float model runs on 72 runs of 6 datasets held out from the evaluation
(`qtab/calibration.py:17-100`, `qtab/datasets.py:49-56`), and records the largest
magnitude `a` of each site's output. The width is then

    b = f + max(0, ⌈log2 a⌉) + 1 + 1,

i.e. the fractional bits, the integer bits of the largest value seen, one bit of margin
and one bit of sign (`QuantOps::total_bits`, `qtab/quant.py:156-163`). For example, a
site at `f = 12` whose largest calibration output is `5.3` gets
`b = 12 + 3 + 1 + 1 = 17` bits, i.e. the range `[−16, 16)`: three times the largest
value seen. The calibrated widths of the v2 export run from 13 to 22 bits at the linear
layers and the attention outputs. The scores, the sums and the LayerNorm outputs are
not calibrated (below). On the 216 evaluation runs, only the model inputs ever clip,
0.012% of them (`docs/semantics.md`, "Integer widths").

*The proven clamp.* The statement contains the clamp: on an input where the model
clips, the proof must give the clipped value. zktfm proves `y = clamp_b(x)` for an
integer `x` which the proof already pins (a rescale quotient) by two witnesses and one
lookup, after DeepProve's Appendix C (`Arith::saturate`, `src/tabpfn/arith.rs:177-224`):

1. the prover commits the *high part* `u = ⌊x / 2^(b−1)⌋`, and the proof takes
   `v = x − 2^(b−1) u` and range-checks it to `b − 1` bits, i.e. `v ∈ [0, 2^(b−1))`;
2. the prover commits two selectors `hi` and `lo`, and the triple `(u, hi, lo)` is
   looked up in the public table `clip`, whose rows are `(u, [u ≥ 1], [u ≤ −2])` for
   `u ∈ [−512, 512)` (`CLIP_BITS = 10`, `src/tabpfn/setup.rs:127-145`);
3. the output is `y = x − (hi + lo) · x + H · hi + L · lo`, with `H = 2^(b−1) − 1` and
   `L = −2^(b−1)`, one element-wise product.

`x` is in the range exactly when `u ∈ {−1, 0}`, above it exactly when `u ≥ 1` and
below it exactly when `u ≤ −2`. With `hi = lo = 0` the output is `x`; with `hi = 1` it
is `H`; with `lo = 1` it is `L`.

*Example* (the hand case of `src/model/ops.rs:951-957`, `b = 4`, range `[−8, 7]`):

| `x` | `u` | `v` | `hi`, `lo` | `y` |
|---|---|---|---|---|
| 30 | 3 | 6 | 1, 0 | `30 − 30 + 7 = 7` |
| −1 | −1 | 7 | 0, 0 | −1 |
| −9 | −2 | 7 | 0, 1 | `−9 + 9 − 8 = −8` |

For the query of Section 2.3, clamped to 14 bits, `q = −295` has `u = −1`,
`v = −295 + 8192 = 7897` and `y = −295`.

*Why it is sound.* The lookup makes `u` an integer of 10 signed bits and the selectors
the functions of `u` the table gives; the range check makes `v` a small nonnegative
integer. As such, `2^(b−1) u + v` is an integer of at most `b + 9` bits, and it equals
`x` over the integers, so that the selectors are those of `x` and `y = clamp_b(x)`: the
prover has no choice left. `y` needs no range check. The price is that `x` may be at
most `2^9` times beyond its clamp; `docs/clamps.md` ("Completeness") shows that the
worst accepted input of each layer is at most 6 bits beyond its clamp, which leaves 3
bits of margin. Its cost is three committed values (`u`, `hi`, `lo`), one lookup, one
range check of `b − 1` bits and one product per clamped value.

*Sites without a proven clamp.* The model also clamps the scores, the residual sums,
the sum of the column embeddings and the LayerNorm outputs. The proof does not: at
these sites the proven function is the model without the clamp, and the checks which
follow are sized by the width of the site. A calibrated width would leave an input
which exceeds it without a witness, which happens on real training sets
(`docs/clamps.md`, "Worst-case widths"). The widths of these sites are therefore not
calibrated. Each is the worst case of the operands of its site, which the proven
clamps of the linear layers bound for every input: `bq + bk + 5` bits for a score of
32 products of a query of `bq` bits and a key of `bk`, one bit above the wider term
for a sum, and 17 bits for a LayerNorm output (`src/model/widths.rs`). The loader
overwrites the widths of the file with them, and the graph builder refuses a width
below its worst case (`bounds::worst_case`, `src/tabpfn/bounds.rs`). As such, the
model's clamp changes nothing at these sites, and the proven function is the model's
on every input the verifier accepts (Part 7, Section 7.5).

## 2.6 Functions as tables

A function with no cheap arithmetic, such as `exp` or GELU, becomes a *table*: its
value at every integer input of a range, rounded to the output grid, computed once in
float and published. The model then computes `y = T[x − o]` for the table's offset `o`,
and the proof checks one *pair lookup*: that `(x, y)` is a row `(j + o, T[j])` of the
table. LogUp compresses the pair into one field element, `x + β · y` for a random `β`,
and checks it against the rows `j + o + β · T[j]` (Part 7, Section 7.1). One lookup
proves at once that `x` is within the table's range and that `y` is its value.

*Example: GELU.* The GELU table has `2^20` rows at offset `−2^19`, one per integer of
the 20-bit signed range, i.e. one per value of `[−128, 128)` at 12 fractional bits,
each `round(2^12 · GELU(j / 2^12))` (`GeluTable`, `qtab/intfuncs.py:137-158`). At the
input `x = 4096`, i.e. `1.0`, the row is `j = x + 2^19 = 528,384` and the value 3446,
i.e. `0.84131` against `GELU(1) = 0.84134`; at `x = −4096` the value is `−650`, i.e.
`−0.15869` (read from the exported table). The inputs of every GELU are the clamped
output of a linear layer of at most 19 bits, so that every input has its row.

*Coarser tables and the index shift.* A table cannot always have one row per input. The
exponential of the attention takes inputs of up to 28 bits (Part 3), which would need
`2^28` rows. The model then drops the low `σ` bits of the input: the index is
`h = ⌊d / 2^σ⌋` and the table holds the function at `2^σ h`. This is a rescale
(Section 2.3) followed by a lookup: the proof commits the remainder `ρ = d − 2^σ h`,
range-checks it to `σ` bits, takes `h = (d − ρ) / 2^σ` as a linear expression, and
looks `(h, e)` up. The lookup pins `h` to the table's index range, which plays the
role of fact 3 of Section 2.3. Indices beyond the table, where the exponential has
rounded to 0, need one more step, which Part 3, Section 3.5, gives.

## 2.7 Divisions by a computed divisor

A division by a value the model computes, e.g. the sum of the exponentials of a
softmax, is a rescale by a divisor which is not a power of two:

    O = y · S + ρ,     0 ≤ ρ < S,

so that `y = ⌊O / S⌋` for `S > 0`. The proof checks the identity by a zero-check, with
`y · S` an element-wise product (Part 6, Section 6.4), and the bounds `0 ≤ ρ < S` by two
range checks: `ρ ∈ [0, 2^k)` and `S − 1 − ρ ∈ [0, 2^k)` for a `k` which bounds `S`. The
second check is what makes `ρ < S`, i.e. the quotient unique. For example, Part 3's
attention row has `O = 84,885,504` and `S = 145,445`, so that `y = 583`,
`ρ = 91,069` and `S − 1 − ρ = 54,375`, both below `2^19`.

A division *rounded to the nearest* integer, which the preprocessing uses (Part 4), is
the same relation on doubled terms: `⌊(2O + S) / (2S)⌋` is `round(O / S)` with ties up,
and the proof checks `2O + S = 2S · y + ρ` with `0 ≤ ρ < 2S` (`_round_div`,
`qtab/intprep.py:137-139`).

## 2.8 Square roots and reciprocals by inequalities

A function defined by an inequality needs no table: the prover supplies the result, and
the proof checks the inequality. The LayerNorm needs `r = ⌊2^31 / √m⌋` for an integer
`m ∈ [2^22, 2^24)` (Part 3, Section 3.6). The model computes it exactly as
`isqrt(⌊2^62 / m⌋)` (`src/model/ops.rs:534`), which is the unique integer with

    r² · m ≤ 2^62 < (r + 1)² · m.

The proof checks the two sides as differences, `A = 2^62 − r² m ≥ 0` and
`(r + 1)² m − 2^62 − 1 = (2r + 1) m − 1 − A ≥ 0`, each range-checked to 46 bits, with
`r − 1 ∈ [0, 2^20)` (Part 7, Section 7.7). The honest `r` is between `2^19` and `2^20`
(`src/model/ops.rs:934-949`). The bound on `r` is what makes the first difference
sound. For `r ≤ 2^20` and `m < 2^24`, the integer `r² m` is below `2^64 − 2^40 < p`, so
that `2^62 − r² m` lies in `(2^62 − p, 2^62]`, an interval of fewer than `p` integers in
which only the honest representative can fall in `[0, 2^46)`. A check of `r` to 21 bits
would let `r² m` reach `2^66` and wrap; Part 7 gives the counterexample. The second
difference is below `2^45` whatever the prover does.

## 2.9 Existence by a vanishing product

The softmax subtracts the maximum of a row of scores (Part 1, Section 1.3). The prover
supplies the maximum `m`, and the proof checks two facts: every difference `m − s_i` is
nonnegative, which the exponential's lookup gives since its index must be within the
table, and the product `Π_i (m − s_i)` over the real keys is 0. A product in a field is
0 only if a factor is, so that `m ≡ s_i mod p` for some `i`, and since both are small
integers, `m = s_i`. The two facts together say that `m` is the maximum. The product is
proven by a tree of multiplications (Part 6, Section 6.4).

## 2.10 Summary: the toolbox

Table 2.1 collects the tools, with what each commits and checks per value. Every
relation of the model's proof is one of these, and Part 3 says which, operation by
operation.

**Table 2.1: the integer operations and their proofs.**

| Operation | Model | Witnesses | Checks | Pins the integer because |
|---|---|---|---|---|
| sum, product, dot product | exact | none | sumcheck of the operation | the inputs are bounded integers |
| rescale | `q = ⌊A / 2^s⌋` | `r` (and `q`, or `q` reduced through) | `A = 2^s q + r`, `r` in `range<s>` | `q` bounded by its clamp or range check |
| range check | `v ∈ [0, 2^b)` | limbs if `b` exceeds the limb width | one lookup per limb, recomposition | each limb is a table row |
| proven clamp | `clamp_b(x)` | `u`, `hi`, `lo` | `v = x − 2^(b−1) u` in `range<b−1>`, `(u, hi, lo)` in `clip` | `x` is then a small integer, the selectors its own |
| table function | `y = T[x − o]` | `y` | `(x, y)` in the table | `x` is a row index, `y` its value |
| index shift | `T[⌊d / 2^σ⌋]` | `ρ`, `y` | `ρ` in `range<σ>`, `((d − ρ) / 2^σ, y)` in the table | the lookup bounds the index |
| division | `y = ⌊O / S⌋` | `y`, `ρ` | `O = yS + ρ`, `ρ` and `S − 1 − ρ` in range | `0 ≤ ρ < S` |
| root by inequality | `r = ⌊2^31/√m⌋` | `r` | two differences in `range<46>`, `r − 1` in `range<20>` | `r² m < p`, so no difference wraps |
| maximum | `m = max_i s_i` | `m` | `m − s_i ≥ 0` (lookup), `Π_i (m − s_i) = 0` | a field has no zero divisors |

In the next part, we apply these tools to the model of Part 1: the formats of every
quantity, the integer version of each operation with a worked example, and the proof
obligations it creates.
