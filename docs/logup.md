# Lookups (M3)

This note closes milestone M3 of `docs/plan.md`. The module `logup` proves lookups of
tuples of tensors into public tables with LogUp-GKR, on the fraction trees of
`sumcheck::fraction`. It holds the tables, with the range tables, the small tables
and the pair tables of v2; the multiplicities; the range checks of wider values by
limbs; and the grouping of the lookups of a proof into instances by a policy, one
instance per table by default and one per site or per chunk as the alternatives. The
code is `src/logup/table.rs` for the tables, `src/logup/instance.rs` for the prover
and the verifier of one instance, `src/logup/group.rs` for the grouping and
`src/logup/range.rs` for the limbs. The tests are the unit tests of each file and
`tests/logup.rs`, and the tool is the subcommand `bench` of `src/main.rs`, whose
`logup-*` benchmarks are new. Every number below comes from `cargo test`, from
`cargo test --release --test logup -- --ignored` and from
`cargo run --release -- bench --sizes n --only d` under `/usr/bin/time -l`, run on
the development machine, an Apple M3 with 8 cores and 16 GB, with 8 rayon threads.
We did not run the benchmarks on a cluster node.

## The identity

A site is a set of lookups of one layout: the tuple columns `v_0, …, v_k`, each a
named tensor with a public scale `c_i`, which are looked up against the index and the
`k` value columns of one table. For challenges `α` and `β`, a tuple is compressed as
`s = Σ_i β^i c_i v_i` and a row of the table as `t_j = index_j + Σ_{i ≥ 1} β^i T_i[j]`,
so that a pair lookup of `(in, out)` is `s = in + β · out` against `t = j + β · T[j]`,
as in Section 3.2 of the plan. An instance is one table and the sites which look it
up, and it is proven by the logarithmic-derivative identity
`Σ_l Σ_x mask_l(x) / (α − s_l(x)) = Σ_j μ_j / (α − t_j)`, with `μ` the multiplicities.
Recall that the identity, as one of rational functions in `α`, implies that every
looked-up tuple is a row of the table whatever the multiplicities are, provided the
number of lookups is below `p`. As such, the multiplicities need no range check.

Each side of the identity is a fraction tree, one tree per site over the variables of
its layout and one tree over the rows of the table. We chose separate trees over one
combined tree with numerators `−μ_j` for two reasons. First, the sites of an instance
have layouts of any sizes, e.g. a remainder over the attention pairs and a LayerNorm
remainder over the tokens, and one tree would pad every site to a common power of two.
Second, the verifier's check on the roots, `Σ_l p_l / q_l = p_T / q_T`, costs one
inversion per site, which is nothing next to the rounds. The trees are proven one
after the other. The prover builds a tree, sends its root, reduces it from the root to
the leaves with the driver of M2 and drops it before it builds the next, and the
verifier checks the identity on the roots once every tree is reduced. A root sent
after the challenges of an earlier tree is no freer for it, since its own reduction,
whose challenges follow it, binds it to its leaves. As such, the prover holds the
largest tree of an instance and not their sum, which matters for the groupings below.

The padding is handled on both sides. On the side of a site, the numerators are the
mask of its layout, which is 0 on the padded positions and which the verifier
evaluates in closed form at the leaf point, so that a padded position looks up
nothing whatever it holds; the zero padding of the tensors would not do, since the
tuple `(0, 0)` is not a row of every table. On the side of the table, a table of
`size` rows is stored over `⌈log2 size⌉` variables and its padded rows repeat the last
row, index included. More precisely, a padded row padded with zeros would be the row
`(j, 0, …, 0)` for an index `j` beyond the table, and a prover which put a
multiplicity on it could look up an index outside the table, e.g. the index `2¹⁶ + 1`
of the attention exponential. With the repetition, every row of the padded table is a
row of the table and a multiplicity on a padded row only splits that of the last row.
The index column is then `min(j, size − 1) + offset`. Its multilinear extension is
evaluated by the verifier in `O(log size)` field operations, like the masks of `poly`:
the real part is a sum, over the bits of `size` which are 1, of the event that a
position agrees with `size` above that bit and has a 0 on it, weighted as in the mask
and multiplied by the expected index on that event, and the padded rows add
`(size − 1) · (1 − mask)`. The unit test compares it with the dense column at every
vertex and at a random point for seven sizes and offsets.

At the leaves of a site the verifier checks the numerator claim against the mask and
the denominator claim against `α − Σ_i β^i c_i v_i(r)`, with the values `v_i(r)` of the
tuple columns at the leaf point, which the proof carries. At the leaves of the table
it checks the denominator against `α` minus the closed-form index and the values of
the value columns, which the proof carries too. The reduction returns a claim on
every tuple column of every site, named as the caller named the tensor, one claim on
the multiplicities, named `<instance>/mult` over one axis `row` of the padded table,
and one claim per value column of the table, named `<table>/<column>`. The challenges
`α` and `β` are sampled after the transcript has observed the shape of the instance,
i.e. its table, its sites, their layouts and their scales. The name `mult` is
reserved: `Table::new` refuses a value column of that name, whose claim would be named
`<table>/mult` like the multiplicities of the per-table grouping. The multiplicities
are computed by the prover from the columns before the proof, with one atomic counter
per row and one tuple buffer per task, and a tuple which is not a row of the table is
an error, since it has no honest multiplicity.

The leaves of both trees are in the extension field, as the driver of M2 takes them:
the numerators of a site are its mask lifted to the extension and those of the table
are the multiplicities lifted. Keeping the multiplicities in the base field for the
first layer would save the table side little, since its tables are of at most 2²⁰
rows; the large leaves are the masks of the sites, which are 1 on every real
position, and a first layer with a constant or base-field numerator is the
optimisation which would pay. We left it, together with the batching of the layers
of the trees of equal depth into one sumcheck.

## Tables and range checks

A table is built from integers, never computed: `Table::new` takes a name, a size, an
index offset and named value columns of integers, `Table::range(b)` is `[0, 2^b)`
named `range<b>`, `Table::signed_range(b)` is `[−2^(b − 1), 2^(b − 1))` named
`srange<b>`, a range of index offset `−2^(b − 1)`, and `Table::interval` is `[0, n)`,
e.g. `[0, 192)` for the remainders of the LayerNorm mean and variance. The tables of
v2 are read from the export: the attention exponential of 2¹⁶ + 1 rows, the 2¹⁶
entries indexed by the high bits of `max − score` and the trailing 0, over 17
variables whose padded rows repeat `(2¹⁶, 0)`; the head exponential of the same size;
and GELU, of 2²⁰ rows at offset `−2¹⁹`, so that the looked-up input is `x` itself and
not `x + 2¹⁹`. The powers of two of the LayerNorm (plan, Section 5) are a table of 15
rows, one per even exponent `s` of `[−16, 12]`, with the columns `2^a`, `2^c` and
`2^((s_max − s)/2)` for `a = max(−s, 0)`, `c = max(s, 0)` and `s_max = 12`. Since the
index of a table is contiguous, the table is indexed by `s / 2` at offset −8 and the
site looks `s` up with the public scale `1/2`. This also proves `s` even: an odd `s` is
`s · 2^(−1) mod p`, which is no index of `[−8, 6]`, and multiplying by a public
invertible scale maps the table onto its preimage exactly.

A range check of `b` bits is done by `RangeCheck`. A value of at most `limb_bits` bits,
20 by default (plan, Table 1c), is its own limb and is looked up directly, with no
advice. A wider value is split in limbs of `limb_bits` bits, least significant first,
the limbs being advice, and the recomposition `v = Σ_k 2^(limb_bits · k) limb_k` is a
linear relation which the caller proves with the zero-check of `sumcheck`;
`RangeCheck::recomposition` gives its terms. A signed value of `b` bits
(`RangeCheck::signed`) is checked as `v + 2^(b − 1)` in `[0, 2^b)`. With one limb, it is
looked up directly in `srange<b>`. With several, the limbs are those of `v + 2^(b − 1)`
and the recomposition is `v + 2^(b − 1) · mask − Σ_k 2^(limb_bits · k) limb_k = 0`, with
the public mask of the layout as a tensor of the zero-check, so that the constant
vanishes on the padded positions where `v` and the limbs are 0. The zero-check then
returns a claim on the mask, which the verifier evaluates in closed form.

The narrow limb needs care. Section 3.2 of the plan checked a value `v` of `w < 20`
bits by one lookup of `v · 2^(20 − w)` into the range table. This proves only that
`v · 2^(20 − w) mod p` lies in `[0, 2²⁰)`, which `v = 2^(−(20 − w)) mod p`, a field
element of 64 bits, satisfies. As such, the scaled lookup is sound only when another
relation shows `v` to be an integer of magnitude below `p / 2²⁰`. This holds for the
7-bit remainder of the v2 exponential (plan, Section 5): `ρ = d − 2⁷ h`, where `d` is a
difference of scores of at most 40 bits and `h` is bounded either by the exponential
lookup of `ι = h + σ (2¹⁶ − h)` or by the range check of `σ (h − 2¹⁶)`, so that
`|ρ| < 2⁴²` and `ρ · 2¹³ ∈ [0, 2²⁰)` is the integer statement `0 ≤ ρ < 2⁷`. It does
not hold for the top limb of a wider value, which is free advice. For instance, a
21-bit remainder `r = l_0 + 2²⁰ l_1` with `l_1` checked as `l_1 · 2¹⁹ ∈ [0, 2²⁰)`
accepts `r = 3 · 2²⁰ − 3`, `l_0 = 2²⁰ − 1` and `l_1 = (2²⁰ − 1) · 2^(−19) mod p`, and
both the lookup and the recomposition verify, which breaks the uniqueness of the
quotient. We therefore made the default `Narrow::OwnTable`, one lookup into the table
`[0, 2^w)` of the limb's own width, which is one lookup as well and whose table side
costs `2^w` rows per proof. `Narrow::Scaled` was kept at first for one unsigned limb,
on the sites where the bound holds; no graph used it, and it was removed after
`64e8ea0`, so that every limb is now looked up in the table of its own width. The test
`exponential_remainder` shows that `ρ = 2^(−13) mod p`, which the scaled lookup into
the range table would accept, is rejected by the table of 7 bits, and
`remainder_in_limbs` rejects the top limb above in its own table.

## Grouping

`LogupShape::new` groups the sites of a proof under a policy: `Grouping::PerTable`,
the default until M8, makes one instance per table; `Grouping::PerSite` one per table
and site; `Grouping::PerChunk` one per table and chunk, a site being put in chunk `c`
by `LookupShape::in_chunk(c)`. The instances are proven one after the other, in the
order of their first site, by the same code, and the shape exposes the instances, the
sites of each, the lookups and the table rows over the instances, which is the
table-side work. An instance pays the tree of its table once, so that the policy
trades the table side against the independence of the chunks of Section 3.6 of the
plan. Since the trees of an instance are proven one at a time, the grouping does not
change the memory of the prover beyond its largest tree.

## Acceptance

`cargo test` runs 62 tests in 1 min 04 s, of which the 9 unit tests of `logup` take
0.1 s and the 5 tests of `tests/logup.rs` 10 s, the test on the exported tables taking
most of them to load the parameters and to prove its four tables twice more for the
forgeries. The lookups of 2²⁶ values are `#[ignore]` and pass in 14 s under
`cargo test --release --test logup -- --ignored`, with a peak resident set of 8.6 GB
and 11 s of system time: 2²⁶ values into the range table of
2²⁰, 2²⁶ pairs into a pair table of 2²⁰ random entries and 2²⁶ values into `[0, 192)`,
each with every claim checked by an evaluation of its tensor.
`cargo fmt --all --check` and `cargo clippy --all-targets -- -D warnings` pass.

Every completeness test checks the claims the reduction returns against the tensor
they name, the tuple columns, the multiplicities and the value columns of the tables,
and that the transcripts of the prover and of the verifier end in the same state. The
tests use sizes which are not powers of two: a pair table of 13 rows at offset −3 with
sites of layouts `(5, 3)` and `(7)`; the remainder of a rescale by 2²¹ on a `(5, 6)`
output in limbs of 20 and 1 bits, whose recomposition is proven by the zero-check on
the same tensors; a signed value of 13 bits on a `(7, 3)` layout looked up in
`srange13`, and one of 30 bits in limbs of 20 and 10 bits whose recomposition carries
the mask; the 7-bit remainder on the `6 × 10` pairs of an attention map, as one lookup
of `ρ · 2¹³` into the range table of 2²⁰; nine sites on three tables in three chunks
under the three groupings, which make 3, 6 and 9 instances; and the tables of the v2
export, with 1200 lookups into the attention exponential including 50 of its trailing
0, 1200 into the head exponential, 2100 into GELU and 9 into the powers of two of the
LayerNorm, both ends of `[−16, 12]` included. The padding test puts an arbitrary value
on a padded position of a site and moves a multiplicity from the last row to a padded
row, and both are accepted.

The soundness tests have a forging prover build the proof and the verifier reject it.
A tuple outside the table has no honest multiplicity, so the forger keeps the
multiplicities of the honest columns, or moves one count to the row it pretends to
look up, and proves the forged columns; the tests check that `multiplicities` refuses
the forged columns and that the verifier rejects the proof. They cover an output which
is not the table's at its index, a multiplicity off by one, an index past the last row
with the last row's output, the tuple `(size + offset, 0)` with its count on a padded
row, which a zero-padded table would accept, a remainder of 128 among 7-bit remainders,
a top limb of 2 in a 1-bit limb, the top limb `(2²⁰ − 1) · 2^(−19) mod p` of the
attack above, `ρ = 2^(−13) mod p` in the table of 7 bits, a signed value of 2¹² in
`srange13`, an index past the trailing 0 of the exponential and an odd LayerNorm
exponent with the powers of the even one below it. A tampered root and a tampered
value of the proof are rejected on either side. Shapes with the wrong number of
columns, a site on another table, a site naming no given table, tensors of another
layout and a value column named `mult` are refused before any round, and a scaled
check of several limbs or of a signed value panics.

## Benchmarks

The three tables come from `bench`, one run per size and benchmark under
`/usr/bin/time -l`. The looked-up rows are drawn uniformly from the table. The prover's
time covers the leaves, the trees, their reductions and the evaluations at the leaf
points, and the multiplicities are timed apart, since the caller computes them
before it commits to them. The time per lookup is the prover's time over the number
of lookups, the table side included. The runs vary by up to a quarter from one
process to the next: three runs of the range and pair rows at 2²³ in one process gave
0.311 to 0.314 s and 0.277 to 0.281 s, against the 0.398 s and 0.352 s of Table 1.

Table 1 gives the lookups of one site of 2ⁿ values into the range table of 2²⁰, a
pair table of 2²⁰ random 16-bit entries and `[0, 192)`.

**Table 1: one site of 2ⁿ lookups, 8 threads.**

| Table | Lookups | Multiplicities | Prover | Per lookup | Verifier | Proof | Peak RSS |
|---|---|---|---|---|---|---|---|
| Range, 2²⁰ | 2²⁰ | 0.017 s | 0.095 s | 91 ns | 2.2 ms | 1,305 | 173 MB |
| | 2²³ | 0.048 s | 0.398 s | 47 ns | 2.6 ms | 1,506 | 1,291 MB |
| | 2²⁶ | 0.347 s | 5.33 s | 79 ns | 2.9 ms | 1,734 | 3,563 MB |
| Pair, 2²⁰ | 2²⁰ | 0.012 s | 0.086 s | 82 ns | 2.2 ms | 1,307 | 190 MB |
| | 2²³ | 0.083 s | 0.352 s | 42 ns | 2.5 ms | 1,508 | 1,365 MB |
| | 2²⁶ | 0.491 s | 4.17 s | 62 ns | 3.2 ms | 1,736 | 8,073 MB |
| `[0, 192)` | 2²⁰ | 0.014 s | 0.045 s | 43 ns | 1.3 ms | 771 | 154 MB |
| | 2²³ | 0.108 s | 0.281 s | 33 ns | 1.7 ms | 972 | 1,270 MB |
| | 2²⁶ | 0.879 s | 2.81 s | 42 ns | 2.1 ms | 1,200 | 9,122 MB |

We observe 33 to 47 ns per lookup at 2²³, and 33 to 37 ns in the repeated runs, i.e.
about 300 ns of core time, and a table of 2²⁰ rows which costs as much as 2²⁰ lookups,
so that at 2²⁰ about half of the time is the table. The pair costs the range lookup
within the noise, since a second column adds one multiply-add per leaf to a tree of
the same size. The size 2²⁶ is not arithmetic-bound, as for the zero-check of M2: the
tree of 2²⁶ leaves holds about 4 GB in the extension field and its first layer copies
2 GB more (estimate, from the sizes), and the runs spend 2 to 5 s of system time in
page faults out of 4 to 6 s. The peak resident set then understates the footprint,
e.g. 3.6 GB for the range row, whose earlier run peaked at 6.1 GB, since the machine
compresses pages. The same 2²⁶ lookups cut in sites of 2²² run at 30 ns per lookup in
1.2 GB (Table 3). The multiplicities cost 5 to 16 ns per lookup, i.e. 6 to 38% of the
prover. They are cheapest on the range table at 2²⁶, 5 ns, and dearest on the 192
rows of the small table, 13 ns at every size, because of the contention on its atomic
counters. The verifier's time is of 1.3 to 3.2 ms and the proofs are of 771 to 1,736
extension elements, i.e. 12 to 28 KB.

Table 2 gives the table side alone, 16 lookups into the range table of 2ⁿ rows.

**Table 2: the table side, a table of 2ⁿ rows, 8 threads.**

| Rows | Prover | Per row | Verifier | Proof | Peak RSS |
|---|---|---|---|---|---|
| 2²⁰ | 0.041 s | 39 ns | 1.2 ms | 689 | 162 MB |
| 2²³ | 0.257 s | 31 ns | 1.5 ms | 890 | 1,337 MB |
| 2²⁶ | 2.21 s | 33 ns | 2.1 ms | 1,118 | 9,337 MB |

We observe 31 to 39 ns per row, the cost of a lookup, since a row is one leaf of the
same tree. The range table of 2²⁰ is therefore 0.04 s per instance on this machine, and
every table of v2 together, two exponentials of 2¹⁷ padded rows, GELU and the range
table of 2²⁰, the small tables and the limb tables of their own widths, is of about
0.1 s per proof (estimate, from the 39 ns).

Table 3 gives the groupings: 16 sites of 2ⁿ⁻⁴ lookups each into the range table of
2²⁰, in four chunks of four sites. The multiplicities took 0.007 to 0.021 s at 2²⁰,
0.040 to 0.060 s at 2²³ and 0.32 to 0.35 s at 2²⁶, i.e. 5 ns per lookup at the two
larger sizes.

**Table 3: 16 sites of 2ⁿ lookups in total under the three groupings, 8 threads.**

| Lookups | Grouping | Instances | Table rows | Prover | Per lookup | Verifier | Proof | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| 2²⁰ | per table | 1 | 2²⁰ | 0.133 s | 127 ns | 13 ms | 7,484 | 172 MB |
| | per chunk | 4 | 2²² | 0.242 s | 231 ns | 16 ms | 9,440 | 199 MB |
| | per site | 16 | 2²⁴ | 0.792 s | 755 ns | 30 ms | 17,264 | 300 MB |
| 2²³ | per table | 1 | 2²⁰ | 0.399 s | 48 ns | 17 ms | 10,124 | 233 MB |
| | per chunk | 4 | 2²² | 0.496 s | 59 ns | 20 ms | 12,080 | 258 MB |
| | per site | 16 | 2²⁴ | 0.928 s | 111 ns | 34 ms | 19,904 | 359 MB |
| 2²⁶ | per table | 1 | 2²⁰ | 2.01 s | 30 ns | 23 ms | 13,196 | 1,156 MB |
| | per chunk | 4 | 2²² | 2.16 s | 32 ns | 27 ms | 15,152 | 1,183 MB |
| | per site | 16 | 2²⁴ | 2.61 s | 39 ns | 41 ms | 22,976 | 1,284 MB |

We observe that the grouping costs what its tables cost: each instance adds a tree of
2²⁰ rows, about 0.04 s, so that one instance per site makes the 2²⁰ lookups 6 times
dearer and the 2²⁶ lookups 1.3 times. At 2²⁶ the table side is 2% of one instance per
table, and the lookups run at 30 ns each, against 62 to 79 ns for one site of 2²⁶,
which pages. The verifier grows with the number of trees, 17 to 32 of them here, and
stays under 50 ms. The proofs are of 7,484 to 22,976 extension elements, i.e. 0.12 to
0.37 MB, since every tree sends its rounds.

Put in the terms of the cost model, a lookup costs about 30 ns of prover time on the
8 threads of the M3 and 5 ns of multiplicities on a large table, against 12 ns per
term of the product sumcheck and 37 ns per term of the zero-check of M2
(`sumcheck.md`, Tables 1 and 3). As such, c_lookup is about 2.5 times c_mm and close
to the cost of one zero-check term, and c_range, one limb, is a lookup into a range
table, i.e. the same constant (estimates, from Table 3 at 2²⁶). The counts of the
plan's Table 0c are of limbs of 12 bits, 6.1 · 10⁹ for the one-time phase at N = 1024
and F = 30 under v2, and our measurements are of tables of 2²⁰. The same count with
limbs of 20 bits, `qtab.cost.summarize` with `limb_bits = 20` on the `deferred-64`
records of `zktfm-v2`, is of 4.16 · 10⁹ limbs, besides 1.26 · 10⁹ table lookups
(exponentials and GELU). These 5.4 · 10⁹ lookups would take about 190 s on the M3
(estimate, at 35 ns per lookup, the commitments and the memory left aside), and the
5.1 · 10⁶ of a query, 1.24 · 10⁶ table lookups and 3.88 · 10⁶ limbs of 20 bits, 0.2 s.
The narrow limbs go to tables of their own width, as `qtab.cost` counts them, and these
tables add at most 2²⁰ rows per width to the table side.

## What M3 leaves

The caller observes the commitments to the looked-up columns and to the
multiplicities before it calls the prover or the verifier, since `α` and `β` are
sampled per instance after its shape. The claims on the looked-up columns enter the
graph of M4 like any other claim; a looked-up column which is an expression, e.g. the
exponential index `h = (d − ρ) / 2⁷`, is a tensor of the graph whose claim reduces by
linearity, which is the graph prover's work. The multiplicities are advice over one
axis `row` of the padded table and are committed; the value columns of the tables are
committed with the parameters in the layout of this note, i.e. padded by repeating the
last row, and the index column is never committed. The recomposition of the limbs is
a zero-check of the caller. The narrow limbs are checked in a table of their own width
(the scaled lookup, which M4 and M5 could choose on sites where another relation
bounds the value, was removed after `64e8ea0` since none did); the plan's Section
3.2 is amended accordingly, and its LayerNorm relation now range-checks the variance
and checks the remainder ρ of the mantissa directly. The trees keep their leaves in the extension
field, the masks of the sites included; a first layer with a constant or base-field
numerator, the batching of the trees of equal depth of an instance and per-thread
histograms for the multiplicities are optimisations, not changes of protocol. On the
M3 a site should hold at most 2²³ lookups, since one tree of 2²⁶ leaves pages, and
the graph prover may cut a larger column into sites of 2²², the size of Table 3. There is no grinding and no zero-knowledge mask. The next milestone is M4,
the graph prover, which calls `logup::prove` with the grouping policy of Table 1c of
the plan.
