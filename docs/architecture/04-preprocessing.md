# Part 4. The fixed-point preprocessing

This part describes how the raw cells of a table become the model inputs of Part 3,
Section 3.8, in fixed point, and what the proofs check about it (milestone M9). It
assumes Part 1, Section 1.5, for the float preprocessing of TabPFN v2, and Part 2 for
the tools (rounded divisions, inequalities, range checks, clamps). The training rows are
preprocessed in the one-time phase, whose preprocessing proof Part 9 places among the
other proofs; a test row is preprocessed inside its query (Part 10). The specification
is `qtab/intprep.py`, the Rust is `src/tabpfn/prep.rs`, and the design note is
`docs/m9.md`.

## 4.1 What is float and what is proven

The pipeline from a raw table to the statement has three layers:

1. *Outside the statement.* The library first selects, orders and recodes the columns
   (steps L1 to L3: drop the columns constant on the training rows, move the
   categorical columns first, recode them as integers). The raw row of the statement is
   the library's output after these steps (`model_x`, `qtab/intprep.py:1-8`,
   `docs/m9.md`, Table 1). The encoding of a float cell on its integer grid
   (Section 4.2) is also outside: the data owner commits to the encoded rows, and the
   verifier of a query checks its encoded row against the public schema;
2. *The fixed-point preprocessing, proven.* The imputation of missing cells, the
   standardisation, the indicators, the target codes and the clamp of the inputs,
   steps E1 to E6, T1 and Q of `docs/m9.md`, Table 1;
3. *The integer model, proven.* Part 3.

The preprocessing is in fixed point rather than float because its outputs are the
inputs of the proven model: the verifier must know they are a function of the
committed raw rows. A float preprocessing would have to be trusted, and its statistics,
which every query reads, would then be an unproven input of every query. This follows
the memory note of the project: float wherever the data allow it, i.e. outside the
statement, and an inference that is fully integer and proven.

## 4.2 The raw grid and the schema

A raw cell `x` of feature `f` is carried as an integer on a grid of its own,

    r = round(x · 2^(e_f)),   saturated to 40 signed bits,

with an indicator code `ι ∈ {0, −2, 2, 4}` (finite, NaN, `+∞`, `−∞`) and `r = 0` when
`ι ≠ 0` (`encode`, `qtab/intprep.py:118-134`). The exponents `e_f` form the public
*schema* of the training set:

    e_f = 19 − ⌈log2 σ_f⌉,

for `σ_f` the standard deviation of the imputed training column
(`fit_schema`, `qtab/intprep.py:98-107`). The point is to make the integers of every
feature of the same size whatever its unit: the standard deviation of a feature lands
between `2^18` and `2^19` units of its grid, whether the feature is in metres or in
millimetres. Every later width (deviations, sums of squares, the divisor) can then be
fixed once for every dataset. Above 4096 training rows the grid is one bit coarser, 18
rather than 19, so that the larger sums keep within the same checks (`sigma_bits`,
`qtab/intprep.py:93-95`; Section 4.6). The schema also holds the number of classes `K`.
The digests of `com_R` and `com_S` bind it (`src/tabpfn/prep.rs:625-640`).

## 4.3 The statistics

The statistics are computed on the `N` training rows, per *slot*, i.e. per feature
`(group, slot)` of the pairs of Part 1, Section 1.5 (`fit`, `qtab/intprep.py:154-183`):

1. the *imputation value* `m = round(Σ_i φ_i r_i / Σ_i φ_i)`, the mean of the finite
   cells, `φ_i = [ι_i = 0]` the finite flag;
2. the *imputed cells* `x'_i = r_i` if finite, `m` otherwise, and their *mean*
   `μ = round(Σ_i x'_i / N)`;
3. the *sum of squares* `Q = Σ_i (x'_i − μ)²`;
4. the *divisor* `D' = ⌊2^h · √(Q / ((N − 1) κ))⌋` with `h = 5` and `κ = 2/u`, `u` the
   number of real features of the group (1 or 2). `D'` is 1 at the padding slot;
5. the *test target* `T = ⌈Σ_i y_i / N⌉`.

The divisor folds two scalings of the float preprocessing into one integer. The float
value of a cell is `(x' − μ) / σ · √(2/u)` with `σ = √(Q / (N − 1))`, i.e.
`d / √(Q / ((N − 1) κ))` for `d = x' − μ`. As such, `D' / 2^h` is the standard
deviation divided by `√κ`, in units of the raw grid, with `h = 5` more bits so that the
divisor has 23 to 24 significant bits. The float clip at `±100` disappears: it comes
before a scale of at least 1, and the clamp of the model inputs at 64 (Section 4.4) is
tighter (`docs/m9.md`, "No clip at ±100"). The four statistics `m`, `μ`, `D'` and `T` are
the tensor `(stat, group, slot)` committed as `com_S` (`src/tabpfn/prep.rs:125-130`,
`src/tabpfn/prep.rs:582`); `Q` is not committed, since the proof recomputes it.

## 4.4 The model inputs

From the statistics, each cell gives two model inputs at 12 fractional bits
(`features`, `qtab/intprep.py:186-202`):

    value = clamp_19(⌊(d · 2^(13+h) + D') / (2 D')⌋) = clamp_19(round(d · 2^(12+h) / D')),
    indicator = ι · 2^12,

the first being the standardised cell at 12 fractional bits, rounded to the nearest
with ties up (Part 2, Section 2.7), and clamped to 19 bits, i.e. to `[−64, 64)` standard
deviations. The targets are `(y · 2^12, 0)` for a training row and `(T · 2^12, −2^13)`
for a test row, the NaN indicator `−2` at 12 fractional bits (`qtab/intprep.py:205-212`).
TACO's queries take the target 0 instead of `T` (Part 1, Section 1.7).

Two preconditions of the float semantics become part of the statement, which proves
them: every real feature is non-constant on the training rows (the library's step L1
removes the others), and the labels are the class codes `0, …, K − 1` with every class
present, so that the rank of a label among the distinct labels, which the float
computes, is the label itself (`qtab/intprep.py:40-46`).

## 4.5 A worked example

We take a training set of `N = 4` rows and two features, i.e. one group of two slots,
and one test row, and run `qtab.intprep.prepare` on it:

| Row | feature 0 | feature 1 | label |
|---|---|---|---|
| train 0 | 1.5 | 10 | 0 |
| train 1 | 2.0 | 20 | 1 |
| train 2 | NaN | 30 | 1 |
| train 3 | 3.5 | 40 | 0 |
| test | 2.5 | `+∞` | ? |

*Schema.* Feature 0, imputed with its float mean 2.333, has `σ = 0.850`, so that
`⌈log2 σ⌉ = 0` and `e_0 = 19`. Feature 1 has `σ = 12.9`, `⌈log2 σ⌉ = 4` and `e_1 = 15`.
The raw cells of feature 0 are `786,432`, `1,048,576`, `0` (code `−2`) and `1,835,008`;
those of feature 1 are `327,680` to `1,310,720` by steps of `327,680`.

*Statistics of feature 0.* The imputation value is
`m = round(3,670,016 / 3) = 1,223,339`, the imputed cell of row 2 is `m`, the mean is
`μ = round(4,893,355 / 4) = 1,223,339`, the deviations are
`d = (−436,907, −174,763, 0, 611,669)`, `Q = 595,568,798,379`, and
`D' = ⌊√(4^5 · Q / 3)⌋ = 14,257,891`, i.e. `2^5` times the standard deviation
`445,559` on the raw grid. For feature 1, `m = μ = 819,200`,
`Q = 536,870,912,000` and `D' = 13,537,057`. The test target is `T = ⌈2 / 4⌉ = 1`.

*Model inputs.* Row 0 of feature 0 gives
`⌊(−436,907 · 2^18 + D') / (2 D')⌋ = −4016`, against `−4016.46` for the float
preprocessing scaled by `2^12`. The four training rows give the values
`(−4016, −1607, 0, 5623)` and `(−4759, −1586, 1586, 4759)`, the indicator `−8192` at
row 2 of feature 0, and the targets `(0, 0)`, `(4096, 0)`, `(4096, 0)`, `(0, 0)`. The test
row gives the value 803 for feature 0 (float 803.29), the value 0 and the indicator
`2 · 4096 = 8192` for its infinite feature 1, which is imputed by `m`, and the target
`(4096, −8192)`. Every value is the float one rounded to the nearest.

*What the proof checks on it.* The imputation value by
`2 Σ φ r + n = 2 n m + ρ`, here `7,340,035 = 6 · 1,223,339 + 1` with `ρ = 1 ∈ [0, 6)`;
the mean by `2 Σ x' + N = 2 N μ + ρ`, here `ρ = 2 ∈ [0, 8)`; the divisor by its two
inequalities, `4^5 Q − D'² · 3 = 82,236,453 ≥ 0` and
`(D' + 1)² · 3 − 1 − 4^5 Q = 3,310,895 ≥ 0`; and the value of row 0 by
`d · 2^18 + D' = 2 D' · (−4016) + 1,089,795` with `1,089,795` and
`2 D' − 1 − 1,089,795 = 27,425,986` both in `[0, 2^26)`.

## 4.6 The preprocessing proof of the training rows

*Statement.* The data owner commits to the raw training rows as `com_R`, three tensors
(`com_r_layouts`, `src/tabpfn/prep.rs:571-580`):

| Tensor | Layout |
|---|---|
| `raw.values` | `(row, group, slot)` |
| `raw.codes` | `(row, group, slot)` |
| `raw.labels` | `(row)` |

Its digest binds `N`, `G` and the schema (`com_r_digest`, `src/tabpfn/prep.rs:625`). The
prover fits the statistics and commits them as `com_S`, and commits the model inputs as
`com_X`. The proof shows that `com_X` and `com_S` are functions of `com_R`, entry by
entry. Its transcript is `zktfm-prep` then the digest of the three digests
(`src/tabpfn/prep.rs:1524-1538`). On acceptance its verifier returns `com_X` with its
digest, which the verifier of phase A trusts, and `com_S` with its digest and the
schema, which the verifier of queries trusts.

*Relations* (`prep_graph`, `src/tabpfn/prep.rs:1027-1283`; `docs/m9.md`, "The graphs").
The graph has 102 to 103 nodes. With `φ` the finite flag of a cell and
`x' = φ r + (1 − φ) m`:

1. the padding slot is masked out of the raw tensors, by a product with the public
   mask of the real slots;
2. the finite flags are looked up from the codes, `(ι / 2, φ)` in a table of 4 rows
   (`indicator_table`, `src/tabpfn/prep.rs:715-723`), so that `φ` is the flag of a
   valid code;
3. the imputation value by `2 Σ φ r + n = 2 n m + ρ` with `ρ` and `2n − 1 − ρ`
   range-checked, `n = Σ φ` the finite cells; the mean `μ` likewise over `x'`;
4. `m` and `μ` range-checked to 41 signed bits, and every deviation `x' − μ`
   range-checked to 26 signed bits, so that `N` squares of them sum below `2^63`;
5. the squares summed over the rows, `Q` range-checked to 50 bits and shown nonzero at
   every real feature by an inverse witness, `Q · Q⁻¹ = 1` (the precondition that every
   real feature is non-constant). `D = D' + real − 1`, i.e. `D'` at a real slot and 0 at
   the padding slot, is range-checked to 25 bits (24 above 4096 rows) and pinned by
   the two inequalities `D² (N − 1) κ ≤ 4^h Q < (D + 1)² (N − 1) κ`, each gap
   range-checked to 40 bits, so that no square root is ever a witness;
6. each cell's value `v` is read from `com_X` and shown to be the clamp of the quotient
   of its division. The quotient is `q = v + over − under` for two committed excesses,
   the division is `d · 2^(13+h) + D' = 2D' · q + ρ` with `ρ` and `2D' − 1 − ρ`
   range-checked to 26 bits, `v` is range-checked to the 19 bits of the input site and
   the excesses to 20 bits, and `over · (2^18 − 1 − v) = 0` and `under · (v + 2^18) = 0`.
   This is the clamp of a query cell (Section 4.7) with narrower excesses. Each
   indicator is `2^12 ι`;
7. the targets are `(2^12 y, 0)`; each label is the index of its committed one-hot over
   the `K` classes, a bit per class summing to one; each class's count is shown nonzero
   by an inverse witness; and `T` comes from `N T = Σ y + ρ` with `ρ ∈ [0, N)`.

A training cell needs the clamp, not a range check of its quotient. One outlying cell
of a feature which is otherwise constant lies at about `√N` standard deviations, and at
`√(2N)` for the lone feature of a group, i.e. beyond the 64 of the input site from
about 4,097 rows on, or about 2,049. `qtab.intprep` clamps such a cell, `com_X` holds the clamped
value, and a range check of the quotient would leave the training set without a
witness. This happens on recorded training sets (`docs/clamps.md`, "The clamp of the
training cells"). The excesses fit their 20 bits for every training set: `d² ≤ Q` and
`4^h Q < (D' + 1)² (N − 1) κ` give `|q| < 2^13 √(2 (N − 1)) + 1/2` for any divisor
`D' ≥ 1`, at most `2^20 − 2` at 8192 rows, which a constant assertion checks
(`TRAIN_EXCESS_BITS`, `src/tabpfn/prep.rs:92-109`). The range check of an excess takes
the width of a limb when the limbs are wider, 22 bits in the one-time phase, so that it
needs no table of its own.

None of the model inputs is new advice: the values are those of `com_X`, and the proof
commits only the flags, the remainders, the excesses, the inverses and the one-hots.
The widths hold
for `2 ≤ N ≤ 8192` (`MAX_ROWS`), which the graph enforces. Constant assertions check
that no relation wraps: `N · 2^(2·26 − 2) ≤ 2^63` for the sum of squares, and
`2^(2·25) (N − 1) · 2 < 2^63` up to 4096 rows and `2^(2·24) (N − 1) · 2 < 2^63` up to
8192 for the two sides of the inequalities (`src/tabpfn/prep.rs:117-123`). This is why the
grid is one bit coarser above 4096 rows: the deviations of `N` rows grow as
`2^19 √N`, and halving the grid keeps them, their squares and the divisor within the
same checks (`docs/m9.md`, "The fixed-point preprocessing"). `docs/m9.md` still says in
two places that the graph refuses `N` past 4096; that was the bound before TACO needed
8192 rows, and the code takes 8192 (`src/tabpfn/prep.rs:66-68`). It also says that the
training rows never clip and are range-checked, which item 6 replaces.

The proof costs about 0.6 s, 0.6 MB and 0.7 GB at `N = 1024` on the laptop, a hundredth
of a block chunk; four fifths of its prover is the commitment of the multiplicities of
its range tables (`docs/m9.md`, Table 5). The clamp of the training cells adds two
committed values per cell, 3.6% of the committed entries at `N = 1024` and 30 features,
and 0.9% of proof (`docs/clamps.md`, Table 8).

## 4.7 A query from its raw row

A query may give its test row as model inputs, which trusts the float preprocessing, or
as a raw row: the values and codes `(G, 2)` on the grid of the public schema, against
the statistics under `com_S` (Part 10, Section 10.1). The verifier checks the raw row
itself: every code in `{0, −2, 2, 4}`, a value zero where its cell is not finite and at
the padding slot, and at most 40 signed bits (`RawRows::check`,
`src/tabpfn/prep.rs:261-293`). The graph then derives the model inputs from the raw row
and `com_S` (`query_inputs`, `src/tabpfn/prep.rs:819-916`), adding 40 to 50 nodes
(`docs/m9.md`, "The graphs"):

| Step | Relation |
|---|---|
| Imputation | `x' = r + (1 − φ) m`, from the public raw row and the slices of `com_S` |
| Division | `2^18 d + D' = 2D' · q + ρ`, `d = x' − μ`, with `ρ` and `2D' − 1 − ρ` range-checked to 26 bits |
| Clamp | `q = x + over − under`, `x` on 19 signed bits and the two excesses on 36 bits, with `over · (2^18 − 1 − x) = 0` and `under · (x + 2^18) = 0` |
| Placement | the values of group `k` at column `k` of the features, the public indicators beside them, and `2^12 T` at the target column |

The clamp works as follows. The excesses are nonnegative, so that `q ≥ x` when
`over > 0` and `q ≤ x` when `under > 0`. The two products force `x` to the top of the
range when `over ≠ 0` and to the bottom when `under ≠ 0`. As such, at most one excess is
nonzero, and `x = clamp_19(q)`. A query cell needs a clamp rather than a range check,
since a test cell may lie beyond 64 standard deviations of the training rows: 5 test
cells of the 216 runs do, all at `N = 128`, while no training cell of these runs does
(`docs/m9.md`, Table 2). A training cell takes the same clamp from larger training sets
on, with excesses of 20 bits (Section 4.6, item 6). This is a second construction of a
proven clamp, besides the one of Part 2, Section 2.5, suited to the 36-bit excesses
which a 40-bit raw value can reach. The raw
row adds one opening, of `com_S`, and 1.4 to 1.7% of proof, with no measurable prover
cost (`docs/bench.md`, Table 4). From the model inputs on, the graph is that of a query
from its model inputs, byte for byte.

## 4.8 Fidelity

Against the float preprocessing rounded to the 12-bit grid, 0.12 to 0.14% of the value
cells of the 216 runs are off by one unit and none by more; the indicators and the
targets agree everywhere (`docs/m9.md`, Table 2). The integer model on the fixed-point
inputs agrees with float on 99.964% of the 109,836 test predictions, against 99.959%
from the float preprocessing (`docs/m9.md`, Table 3, and Part 3, Section 3.11).

In the next part, we state what the proofs of zktfm show, now that the model and its
inputs are defined.
