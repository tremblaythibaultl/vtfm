# Polynomials and sumchecks (M2)

This note closes milestone M2 of `docs/plan.md`. The module `poly` holds tensors as
multilinear polynomials with named axes. The module `sumcheck` holds the drivers of
Section 6 of the plan: Thaler's matrix product batched over instances, the
zero-check of a linear relation, the degree-three layer of a fraction tree, the sum
and product trees over one axis, and the batching of claims on one tensor. Each
driver has a prover, a verifier and a shape, with a completeness test, soundness
tests and a naive-evaluation check of the claims it returns. The code is
`src/poly/layout.rs`, `src/poly/tensor.rs` and `src/poly/eq.rs` for the polynomials,
`src/sumcheck/transcript.rs`, `src/sumcheck/engine.rs` and `src/sumcheck/rounds.rs`
for the transcript and the round provers, and one file per driver under
`src/sumcheck/`. The tests are the unit tests of each file and `tests/sumcheck.rs`,
and the tool was the subcommand `bench` of `src/main.rs`, removed after `64e8ea0` with
`benches/` and `scripts/bench_rorqual.sbatch`, where they remain. Every number below comes
from `cargo test`, from `cargo test --release --test sumcheck -- --ignored` and from
`cargo run --release -- bench --sizes n --only d` under `/usr/bin/time -l`, run on
the development machine, an Apple M3 with 8 cores and 16 GB, with 8 rayon threads,
and, for Table 4, from `scripts/bench_rorqual.sbatch` on one CPU node of Rorqual.

## The polynomials

A tensor is a layout and a dense vector of evaluations. The layout lists the axes in
significance order, each with a name, a real size and the log of its padded size,
and the evaluations are stored in the padded row-major order. As such, a tensor with
axes `(a, b, c)` is the multilinear polynomial in the bits of `a`, then of `b`, then
of `c`, with the bits of `a` the most significant variables and the first bit of an
axis its most significant one. This is the lexicographic order of Plonky3's `Poly`,
where the first variable is the top bit of the index, and the C order of
`model::IntTensor`. A point is a slice of extension-field coordinates in that order,
and the point of a subset of axes is the slice of their coordinates. We fix this
once, in the documentation of `poly`, and every driver reads axes by name.

The field is Goldilocks and the challenges live in its quadratic extension
`F_p[X]/(X² − 7)`, named once as `poly::F` and `poly::EF`. An integer `z` is
embedded as `z mod p`, so that a negative value becomes `p − |z|`; the widest honest
integer of the proofs is of 62 bits, so the embedding of an `i64` is exact and
`unembed` inverts it on the signed range. The conversions take an `IntTensor` under
axis names or a flat `&[i64]`, pad every axis with zeros to the next power of two and
go back to an `IntTensor` of the real sizes.

Masks are public. The mask of an axis of real size `s` over `ℓ` variables is the
multilinear extension of the indicator of `[0, s)`, and the verifier evaluates it at a
point in `ℓ` field operations from the bits of `s`: a position is real when it agrees
with `s` above some bit where `s` has a 1 and the position has a 0, and these events
are disjoint, so that the mask at `r` is the sum over those bits of the product of
the equalities above them times `1 − r_b`. The mask of several axes is the product of
their masks. The unit test compares the closed form with the dense table at every
vertex and at a random point, for nine sizes including 192 over 8 variables, 40 over
6 and the empty axis.

The restriction of a tensor to a point on some of its axes is one kernel, which fixes
a contiguous range of variables of a table at a cost of one extension-by-base
multiply-add per entry: `out(h, l) = Σ_x eq(point, x) · T(h, x, l)`, with the output
split in blocks of 256 entries over the threads. A leading axis has `h` empty, a
trailing axis has `l` empty and a middle axis is a strided fold. A range of more than
16 variables is restricted in passes, the most significant 16 first, so that the
equality table of a pass is of at most 2¹⁶ entries. Several axes are restricted from
the last to the first, the first restriction taking the base-field tensor to the
extension and the others folding the extension table, which is at most half as long.
The evaluation at a full point restricts the top half of the variables and then the
rest, so that the equality tables stay at the square root of the size. The tests
check the restriction on a leading, a trailing and a middle axis of a `(3, 5, 2)`
tensor against the definition, `Σ_x eq(r, x) · T(x)`, and the restriction of an
extension-field tensor, as the prover's working tables need.

A reshape, the head split of an axis of 256 lanes into 8 heads of 32 lanes and the
merge of two axes relabel the variables and move no data. They are valid when the
real positions of the two layouts coincide, which we check without a table. More
precisely, an axis of real size `s = s' · 2^j` with `s'` odd constrains its
variables as `j` free low bits, a block of the bit length of `s'` on which the index
must be below `s'`, and zero bits above; a block of odd size cannot be split, since
the set `{x < s'}` is not a product over any split of its bits. Two layouts describe
the same positions when the lists of these tags agree. As such, `(3, 8)` reshapes to
a vector of 24 and `6` splits into `(3, 2)` but not into `(2, 3)`. A transpose moves
every entry and is named `transpose_copy`; the drivers address axes by name, and the
only transpose of the attention test is the one which brings the heads of `Q` in
front of the tokens, where the claim on the transposed tensor is the claim on the
flat activation with its coordinates permuted.

## The sumchecks

The transcript is our trait over a Plonky3 field challenger: it observes base and
extension elements and samples extension challenges, and it observes a claim as the
bytes of the tensor's name, the point and the value. Its one instantiation is a hash
chain over BLAKE2s-256 which observes each field element as its 8 canonical bytes
(`speed.md`). The sumcheck transcripts of `p3-sumcheck` borrow the same chain for
their rounds and bind a fingerprint of their shape, the round count and the degree,
before the first round, so that one sequence of challenges runs through a proof. The
prover and the verifier of every driver observe the input claims, every prover
message and the intermediate values a later challenge depends on, in the same order;
the test of the transcript checks that two transcripts fed the same observations sample the same challenges and that one
observation apart changes every later challenge. Every use of `p3-sumcheck` and
`p3-challenger` sits in `sumcheck`; the rest of the crate sees the trait, `Claim`,
the shapes, the proofs and the drivers.

A claim is a point in the extension field and a value, on a named tensor. A
reduction takes claims on an output and returns claims on inputs, and the consumer
of a tensor checks them: the next driver, the commitment opening, or, in our tests,
a naive evaluation of the tensor. The shapes are built from the layouts on both sides
and never from a proof, and a verifier compares the sum a proof starts from with the
claim it was given, since the generic-degree driver of Plonky3 reads that sum from
the proof.

Two engines run the rounds. The quadratic engine is the SIMD-packed product
polynomial of `p3-sumcheck`, which sums `evals · weights` and sends two values per
round. The prover runs it from the true sum of its tables rather than from the
claim, so that a wrong claim reaches the verifier, which rejects it at its final
check, instead of tripping the engine's own invariant in the prover. The
degree-three rounds are two round provers of ours on the generic-degree driver of
`p3-sumcheck`, which bind the first variable at each round and send `h(0)`, `h(2)`
and `h(3)`: the triple product `eq · a · b` with the equality table over a prefix of
the variables, and the fraction layer. Their tables start in the base field where
the witness allows and move to the extension at the first fold, and the sums over
the hypercube run on rayon without SIMD packing.

*Matrix product.* For `C(i, t, m) = Σ_k A(i, t, k) · B(i, k, m)`, a claim
`C(r_i, r_t, r_m) = v` equals `Σ_{i,k} eq(r_i, i) · A(i, r_t, k) · B(i, k, r_m)`. The
prover restricts `A` on its free axis and `B` on its free axis, which costs one
multiply-add per entry of `A` and of `B`, the Thaler cost. It then sums
`eq · A' · B'` over the instance variables with the triple round prover, degree three,
and over the contraction variables with the quadratic engine, degree two, since `eq`
is a constant once the instance variables are bound; the verifier evaluates
`eq(r_i, ρ_i)` itself and divides the running sum by it before the quadratic rounds,
rejecting the negligible case where it is zero. The reduction returns the claims
`A(ρ_i, r_t, ρ_k)` and `B(ρ_i, ρ_k, r_m)`, in the axis order of each operand. An
operand names its instance, free and contraction axes in any position, so that
`X · Wᵀ` restricts both operands on a leading or middle axis and `P · V` restricts
`V` on its trailing axis; after the restriction the instance axis must precede the
contraction axis. The shared operand, the head-0 keys read by the test rows' six
query heads, has no instance axis and its restriction is broadcast over the
instances. Without an instance axis the degree-three phase has no round and the
product is the quadratic engine alone. The output axes are the instance, the free
axis of `A` and the free axis of `B`, under the caller's names. An instance count
which is not a power of two is padded with zero instances, which the sum ignores.

*Zero-check.* For public scalar coefficients `c_j` and tensors `T_j` of one layout,
the relation is `Σ_j c_j T_j(x) = 0` at every padded position, e.g.
`acc − 2^s q − r = 0`. The driver samples `ρ` from the transcript and proves
`Σ_x eq(ρ, x) · Σ_j c_j T_j(x) = 0` on the quadratic engine, degree two; the
combination goes straight into the packed table of the engine, without a base-field
table in between. The verifier checks the last round against
`eq(ρ, r) · Σ_j c_j T_j(r)` with the values `T_j(r)` of the proof, and the reduction
returns one claim per `T_j` at `r`, which the graph prover of M4 batches with the
other claims on each tensor. The prover evaluates each `T_j` at `r` at the end, one
pass per tensor.

*Fraction tree layer.* From pairs `(p, q)` over variables `(b, x)`, the next layer is
`p'(x) = p(0, x) q(1, x) + p(1, x) q(0, x)` and `q'(x) = q(0, x) q(1, x)`, so that the
root of a tree of `n` layers is the fraction `Σ_i p_i / q_i`. The claims `p'(r)` and
`q'(r)` are batched by a challenge `λ` into one sumcheck of degree three,
`Σ_x eq(r, x) · [p(0, x) q(1, x) + p(1, x) q(0, x) + λ q(0, x) q(1, x)]`, whose four
values at `(0, ρ)` and `(1, ρ)` are observed and merged, by linearity in the first
variable, into claims on `p` and `q` at `(μ, ρ)` for a challenge `μ`. The tree keeps
its layers in the extension field, since the denominators of LogUp are `α − s_i`
for a challenge `α`. The layers are named `name@j` above the leaves, and the driver
runs a whole tree from the root claims, which the consumer provides, down to the
leaves.

*Sum and product.* The sum over an axis needs no sumcheck. The sum of a multilinear
polynomial over `ℓ` of its variables is `2^ℓ` times its value at `½` on those
variables, since `T(0) + T(1) = 2 T(½)` on each. As such, a claim `S(r)` on the row
sums is the claim `T(r, ½, …, ½) = S(r) / 2^ℓ` on the summand, with no prover work
and no message; this replaces the sum tree of the plan. The product over an axis is
a chain of layers `P'(x) = P(0, x) · P(1, x)` over the first variable of the axis,
each a sumcheck `Σ_x eq(r, x) · P(0, x) · P(1, x)` of degree three on the triple round
prover, whose two values are merged by a challenge `μ` as above. The axis may be in
the middle of the tensor; the root is the product over the axis, a tensor over the
other axes, and for the softmax maximum its claimed value is zero.

*Claim batching.* For claims `T(r_j) = v_j` on one tensor and challenges `λ_j`, the
sum `Σ_j λ_j v_j` is the sum over the hypercube of `(Σ_j λ_j eq(r_j, x)) · T(x)`, a
sumcheck of degree two on the quadratic engine which returns one claim at `r`. The
claim manager of M4 decides which claims to batch; this is the reduction it calls.

## Acceptance

`cargo test` runs 45 tests in 1 min 06 s, of which the export and small-case trace
checks of `model` take 60 s and the 26 unit tests of `poly` and `sumcheck` with the
two integration tests take under a second. The zero-check and the batched
product at 2²⁰ are `#[ignore]` and pass in 0.07 s under
`cargo test --release --test sumcheck -- --ignored`. `cargo fmt --all --check` and
`cargo clippy --all-targets -- -D warnings` pass.

Every driver has a completeness test on sizes which are not powers of two, with every
claim it returns checked against `Σ_x eq(r, x) · T(x)` on the padded tensor: the
product in the `P · V` orientation on 6 instances of `(5 × 12)(12 × 3)`, with the
shared operand on `(6, 4, 8)` against `(9, 8)`, and without an instance axis on a
linear layer of 5 tokens, 20 inputs and 7 outputs; the zero-check of `acc = 2¹² q + r`
on a `(5, 6)` tensor; a fraction tree of five layers whose root equals the naive
`Σ p_i / q_i`; a product tree over the 6 keys of 3 rows, with padded leaves at 1 and
one row whose product is 0 because of one zero leaf, and a product tree over the
middle axis of a `(2, 4, 3)` tensor; the row sums of a `(3, 5)` tensor; and three
claims on a `(5, 6)` tensor batched into one. The integration tests chain the drivers
as M4 will: a linear layer whose rescale relation feeds the product, and an
attention block with the head split, the scores, the selection product, the row sums
and the weighted sum, where the two transcripts of the prover and of the verifier
end in the same state.

The soundness tests mutate one witness value and expect a rejection: an entry of
`A` in the batched product, an entry of the shared keys, an entry of the remainder
`r` of the zero-check, a leaf `p_9` of the fraction tree, a leaf of the product tree
on a row with a nonzero product, and an entry of the batched tensor. They also
mutate the claimed value of the product, of the fraction tree's root and of the
product tree's root, which the prover then tries to prove, and one value of a proof
of the zero-check and of the fraction tree. A proof made for a wrong claim and
presented for the right one is rejected on the sum it starts from, and claims with
the wrong names are rejected before any round. One case is instructive: a leaf
changed on the row whose product is zero leaves every layer consistent, since the
zero absorbs the change, and the verifier accepts the tree; the change shows only
where the leaf claim is opened, which the test checks by the naive evaluation of the
honest leaves. The test of the round provers checks, with the interpolator of the
generic-degree driver, that each round polynomial reduces the running claim to the
sum over the remaining variables and that the last claim is the product of the final
values.

## Benchmarks

The three tables come from `bench`, one run per size and driver under
`/usr/bin/time -l`, which gives the peak resident set. A term of the zero-check is a
hypercube point, i.e. an entry of the padded tensors. For the matrix product we give
the restriction and the sumcheck separately, since the plan prices the restriction
as the Thaler cost: the restriction is timed per entry of `A` and of `B` touched, and
the sumcheck per `(instance, k)` term. The verifier's time is of 0.1 ms in every
case and the proofs are of 27 to 57 extension elements, so we do not tabulate them
beyond this.

Table 1 gives the zero-check of `acc − 2¹² q − r` on three tensors of 2ⁿ entries,
with random `q` of 21 bits and `r` of 12 bits. The prover's time covers the
combination lifted into the packed table, the equality table of `ρ`, the rounds and
the three evaluations at `r`.

**Table 1: the zero-check at 2ⁿ terms, 8 threads.**

| Terms | Prover | Per term | Verifier | Proof | Peak RSS | Wall-clock |
|---|---|---|---|---|---|---|
| 2²⁰ | 0.040 s | 38 ns | 0.11 ms | 43 | 59 MB | 0.06 s |
| 2²³ | 0.306 s | 37 ns | 0.12 ms | 49 | 452 MB | 0.42 s |
| 2²⁶ | 4.44 s | 66 ns | 0.13 ms | 55 | 2,381 MB | 5.68 s |

We observe 37 ns per term at 2²⁰ and 2²³, i.e. about 300 ns of core time per term,
and 66 ns at 2²⁶. The last size is not arithmetic-bound: of its 5.7 s of wall-clock
time, 3.9 s are system time, spent in page faults on the 2 GB of fresh tables, and
the machine held 4.6 GB of other processes with pageouts during the run. Two earlier
runs of the same binary at 2²⁶ took 3.0 s and 3.2 s, i.e. 45 and 48 ns per term.
The tables of the prover at 2²⁶ are the three base-field tensors, of 1.5 GB, and the
packed combination and the equality table, of 1 GB each; the peak resident set of
2.4 GB is below their sum because of the paging. Table 4 gives the figure on a
cluster node with 768 GB.

Table 2 gives the batched product of 8 instances in the `X · Wᵀ` orientation, with
`A` and `B` of shape `(8, t, k)` and `|A| + |B| = 2ⁿ` entries. The restriction fixes
the free axis `t` of each operand, a middle axis, and leaves tables of `8 · k` terms.

**Table 2: the batched product with 2ⁿ entries touched, 8 threads.**

| Entries | `t × k` | Restriction | Per entry | `(i, k)` terms | Sumcheck | Peak RSS |
|---|---|---|---|---|---|---|
| 2²⁰ | 256 × 256 | 3.4 ms | 3.25 ns | 2,048 | 0.2 ms | 11 MB |
| 2²³ | 512 × 1024 | 11.4 ms | 1.36 ns | 8,192 | 0.8 ms | 67 MB |
| 2²⁶ | 2048 × 2048 | 40.7 ms | 0.61 ns | 16,384 | 1.1 ms | 516 MB |

We observe that the restriction costs 0.61 ns per entry at 2²⁶, i.e. about 5 ns of
core time per entry for one extension-by-base multiply-add and the read of one
8-byte entry; the smaller sizes carry the start of the thread pool. The sumcheck
step on 2¹⁴ terms is of 1 ms, so the restriction is the whole cost of a product of
this shape, as the plan says. Put in the model's terms, the weighted sum of one
(block, column) instance at N = 1024 touches 6 · 1024 · 1024 entries of `P`, i.e.
4 ms on this machine, and the scores touch 2 · 6 · 1024 · 32 entries of `Q` and `K`,
i.e. 0.2 ms.

Table 3 gives the sumcheck step alone on restricted tables of 2ⁿ terms, 8 instances
and 2ⁿ⁻³ contraction entries in the extension field: three rounds of degree three
and `n − 3` rounds of degree two.

**Table 3: the sumcheck step of the batched product at 2ⁿ terms, 8 threads.**

| Terms | Prover | Per term | Proof | Peak RSS |
|---|---|---|---|---|
| 2²⁰ | 0.027 s | 26 ns | 45 | 39 MB |
| 2²³ | 0.132 s | 16 ns | 51 | 291 MB |
| 2²⁶ | 0.810 s | 12 ns | 57 | 2,308 MB |

We observe 12 ns per term at 2²⁶, with the three degree-three rounds on our scalar
round prover and the packing of the folded tables for the quadratic engine. The peak
of 2.3 GB at 2²⁶ is the two tables of 1 GB and their packed copies, which the
engine takes by value. The products of the model have at most 2¹³ terms per
instance, so this step does not matter to its cost; the table fixes the constant for
the cost model.

Table 4 gives the same three drivers on one CPU node of Rorqual, an AMD EPYC 9654
with 192 cores, 768 GB and AVX-512, under `scripts/bench_rorqual.sbatch`: job
23397208, Rust 1.95 from `StdEnv/2023`, `-C target-cpu=native`, 192 rayon threads,
one run per size and driver under GNU time. The build took 2 minutes and the nine
runs under 3 seconds of wall-clock time together. The M3 column repeats Tables 1
to 3.

**Table 4: the three drivers on one node of Rorqual, 192 threads, against the M3
with 8 threads.**

| Driver | Terms or entries | Rorqual | M3 | Peak RSS, Rorqual |
|---|---|---|---|---|
| Zero-check, per term | 2²⁰ | 64 ns | 38 ns | 60 MB |
| | 2²³ | 14 ns | 37 ns | 453 MB |
| | 2²⁶ | 7.1 ns | 66 ns, paged | 3,593 MB |
| Restriction, per entry | 2²⁰ | 1.25 ns | 3.25 ns | 12 MB |
| | 2²³ | 0.65 ns | 1.36 ns | 68 MB |
| | 2²⁶ | 0.27 ns | 0.61 ns | 516 MB |
| Product sumcheck, per term | 2²⁰ | 19 ns | 26 ns | 38 MB |
| | 2²³ | 7.6 ns | 16 ns | 277 MB |
| | 2²⁶ | 3.1 ns | 12 ns | 2,181 MB |

We observe that the node is 2 to 7 times faster than the laptop at 2²⁶ with 24
times the threads, and slower on the zero-check at 2²⁰, where 192 threads share
2²⁰ terms. The arithmetic-bound figure of the zero-check is 7.1 ns per term of
wall-clock time, i.e. 1.4 µs of core time against 0.3 µs on the M3: the rounds do
not scale to 192 threads at these sizes, and GNU time reports an average of 37 busy
cores over the whole process at 2²⁶, the generation of the inputs included, which
is single-threaded. The thread count is one of the parameters of M8. The zero-check
at 2²⁶ holds 3.6 GB on the node, the sum of its tables, which the M3 could not
show. The restriction, the term the plan prices as the Thaler cost, runs at 0.27 ns
per entry, i.e. 2 ms for the weighted sum of one (block, column) instance at
N = 1024.

## What M2 leaves

The grouping of an instance count by powers of two, 96 as 64 plus 32, is not
implemented: an instance axis is padded with zero instances, which the sum ignores,
and the graph prover of M4 may run one product per group. The general batching of
claims from several consumers exists as the reduction of `batch`; the bookkeeping of
which claims to batch belongs to the claim manager of M4. The zero-check samples its
`ρ` itself, so M4 must observe the commitments to the tensors before it calls the
driver. The fraction tree keeps its numerators in the extension field; M3 may keep
the multiplicities in the base field for the first layer. The degree-three round
provers are scalar on rayon and send three values per round, including over the
contraction variables of a product where two would do; a packed kernel and a
degree-two phase there are optimisations, not changes of protocol. There is no
grinding and no zero-knowledge mask, as the plan defers them. The next milestone is
M3, which builds LogUp-GKR on the fraction tree layer and the claim it returns on
the looked-up column.
