# WHIR (M7)

This note closes milestone M7 of `docs/plan.md`. The commitments of the proofs of M4
to M6 are now WHIR, over `p3-whir` at the pinned `0.9.0-rc.1`, in place of the trivial
commitment, which stays available. A commitment is now to a group of tensors and is
opened once per proof for every claim on it, so that WHIR pays its fixed cost once per
group rather than once per tensor. The code is `src/pcs.rs` for the trait,
`src/pcs/trivial.rs` for the trivial commitment, `src/pcs/whir.rs` for the adapter and
`src/pcs/size.rs` for the size of a proof object. The graph prover binds and opens
groups (`src/gkr/proof.rs`), and `tabpfn` commits `com_W`, `com_KV`, `com_X` and the
boundaries as groups (`src/tabpfn/setup.rs`, `src/tabpfn/offline.rs`). The subcommands
`commit-params`, `prove-online` and `prove-offline` take `--pcs whir` (the default)
or `--pcs trivial`, and so did `prove-toy`. The tests which only measured costs
(`security_cost`, `rate_step_cost`, `tables_cost`, `trees_cost`) and
`m8_full_cuts_under_whir` were removed after `64e8ea0`, where they remain; the numbers
below stand as measured. Every number below comes from `cargo test`, from the
ignored tests of `pcs`, `gkr`, `tabpfn` and `offline`, and from `cargo run --release`
of the subcommands under `/usr/bin/time -l`, one run each. They were run on the
development machine, an Apple M3 with 8 cores and 16 GB, with 8 rayon threads,
against the v2 exports of `../quantization_experiments/exports/v2`. Following the test budget of the
plan (Section 0), we measured a query at N = 128 and N = 1024 and one chunk of the
one-time phase at N = 128, and nothing larger.

## The commitment

*Groups.* The trait of `pcs` commits to a list of tensors, the members of the group,
each with a flag which says whether it must be zero off its real positions. An opening
answers every claim on the members of one group at once, and the verifier is given the
members as it knows them, i.e. their layouts and flags. The graph prover makes one
group of the inputs and parameters it is not given, and one of all the advice of a
proof, in node order; the commitments made outside a proof (`com_W`, `com_KV`, `com_X`
and the boundaries) are groups which the statement names. Each group is bound in the
transcript with a digest of its members, and opened once, after the sweep, at the
claims the sweep keeps on its members; since the section "Commitments opened
together", WHIR opens all the groups of a proof at once. The trivial commitment is the same per tensor
as before, a BLAKE2s Merkle root per member, opened by sending each claimed member once.

*Real positions.* A committed tensor which no edge defines must be zero off its real
positions (plan, Section 3.4). The trivial commitment checks the zeros when it opens.
WHIR commits the real positions only. The real box of a tensor, the product over its
axes of `[0, size)`, is the disjoint union of aligned boxes of power-of-two sides, one
per choice of a set bit of each size: 192 lanes padded to 256 are `[0, 128)` and
`[128, 192)`, and a tensor of 40 tokens and 192 lanes has four boxes. Each box is a
table of the stack. More precisely, the multilinear extension of the padded tensor at
a point `r` is `Σ_B eq_B(r) · T_B(r_B)`. Here `eq_B` is the equality of the fixed high
bits of the box's axes with its offset, in closed form, and `T_B(r_B)` is the box's
table at the box's free variables. The opening sends every `T_B(r_B)` and the verifier
checks the sum against the claim. As such, the padded positions are zero by
construction: nothing is committed there, and a prover which counts a nonzero padded
value in a claim is refused by the sum. A tensor which may be nonzero on its padding,
a committed derived tensor, is one table of its padded size. The zero padding of the
public inputs, which the verifier holds, is checked by the verifier.

*Stacks.* The tables of a group are laid out in stacks of at most `2^24` entries, in
the order of the members, a box larger than a stack being split along its leading free
variables. Within a stack the tables are placed the largest first, so that every table
is an aligned slice, i.e. the stack at a point whose leading coordinates are the
table's selector. Both sides derive the stacks from the members alone. Each stack is
one WHIR commitment, a Merkle root under BLAKE2s-256 over its Reed-Solomon encoding, and
the commitment of a group is the list of the roots of its stacks. Since the section
"Trees of stacks" below, the stacks of a group of more than one share Merkle trees, and
the commitment is the list of the roots of its trees.

*Openings.* A claim on a box is a claim on its stack at a point with Boolean leading
coordinates. This paragraph describes the opening of a tree of one stack; the section
"Trees of stacks" gives that of several. The claims on a stack are batched into one by the `batch` driver of M2,
which fills only the slice of each such claim (M5), and WHIR opens the stack at the
batched point, one claim per WHIR proof. The opening of a group is therefore, per
stack with a claim, the values of the boxes, the batch and one WHIR proof. A first
version of the adapter, since removed, gave WHIR one table and one claim per box
instead, through the stacked layout of `p3-sumcheck`. Its cost grew with the square
of the number of claims: under the Johnson bound, 4096 claims on tables of 2^8 took
9.2 s to open and 8.8 s to verify. A query has thousands of boxes, and batching first
makes the opening linear in them, as Table 1 shows.

**Table 1: one opening of a stack of 2^20 entries in tables of equal size, one claim per
table, under unique decoding, release build (`cargo test --release --lib pcs::whir --
--ignored`), one run each.**

| Tables | Open | Verify | Bytes |
|---|---|---|---|
| 1 of 2^20 | 0.31 s | 7.4 ms | 219,365 |
| 256 of 2^12 | 0.53 s | 18 ms | 222,869 |
| 1024 of 2^10 | 0.33 s | 14 ms | 234,549 |
| 4096 of 2^8 | 0.39 s | 44 ms | 284,309 |

The times of one run vary by up to a factor of two on this machine: the same opening
of one table under the Johnson bound took 0.16 s and 0.41 s in two runs. We observe
that the opening grows by 16 bytes per box and the verifier by 9 µs per box.

## Trees of stacks

A stack is opened by a WHIR proof of about 320 KB at 2^24 entries, and a group of many
stacks paid one such proof per stack with a claim. The advice of a block chunk at
N = 4096 is about 260 stacks, i.e. 85 MB of openings against 1.9 MB of sumcheck
messages (`scale.md`, Section 2), and the number of stacks grows as N². This section
describes how the stacks of a group now share Merkle trees and one WHIR proof per tree,
argues its soundness and gives its cost. The code is `src/pcs/whir/tree.rs`, driven by
`src/pcs/whir.rs`.

*The commitment.* The stacks of a group of more than one take the size of the largest,
zero beyond their boxes, so that a stack of 2^23 next to stacks of 2^24 does not cost
a tree of its own. Consecutive stacks of one size form a tree, at most
`WhirParams::tree` of them, 2^16 by default, which no commitment reaches. Each stack is
encoded as WHIR encodes a stack alone: the stack transposed into rows of 2^4 entries,
each column encoded at the rate 1/2, so that a stack of 2^24 has 2^21 rows of 16
elements. The leaf of the tree at row j is the chain over the stacks of their rows
there, `d_k = H(d_{k−1} || row_k)` from `d_0 = 0`, under BLAKE2s-256 with its own
personalisation, `chain`. As such, the prover encodes and hashes the stacks one at a
time and keeps 32 bytes per row, and the tree over the 2^21 leaves is built once all
the stacks are hashed. A tree of one stack is WHIR's own commitment, as before, and
`tree = 1` gives the protocol of one tree per stack.

*The opening.* The opening of a tree with a claim works as follows:

1. Each stack with a claim is opened as before: the values of its boxes are sent and
   the claims on it are batched into one, `f_i(r_i) = v_i`;
2. The prover sends the `v_i`, the verifier draws `μ_i`, and a sumcheck of degree two
   over the `n` variables of the stacks proves `Σ_i μ_i v_i = Σ_x Σ_i μ_i eq(r_i, x) f_i(x)`.
   It ends at a point `ρ` with the values `u_i = f_i(ρ)`, which the verifier checks
   against the last sum, `Σ_i μ_i eq(r_i, ρ) u_i`. A tree with one stack with a claim
   skips it, `ρ = r_1`;
3. The prover sends the `u_i`, the verifier draws one coefficient `γ_i` per stack with
   a claim, and WHIR proves `g(ρ) = Σ_i γ_i u_i` for `g = Σ_i γ_i f_i`. Its first oracle
   is the combination of the stacks' codewords: at every row it queries, the proof
   sends the row of every stack of the tree, the verifier recomputes the leaf from them
   and checks it against the root, and folds `Σ_i γ_i row_i` as WHIR folds a row. Every
   later round is WHIR's own, on the folds of `g`.

The rounds of WHIR are those of `p3-whir`, replayed by our code on its transcript
driver, so that its parameters, its query counts and its grinding are unchanged; the
committed row of the shape, which its domain separator binds, is the width of the
tree's rows. The prover makes the sumcheck of step 2 from two tables of 2^12 entries per
stack, the stack with its last 12 variables at its `r_i`, made while the batch holds the
stack, and the stack with its first 12 at `ρ`, which reads the stack once more.

*Soundness.* We keep the parameters of WHIR and unique decoding. The opening adds three
error terms, for `|EF| = p^2 ≥ 2^127.99` and a domain of `2^(n+1)` rows:

1. The coefficients `μ_i` and the `n` rounds of degree two of step 2 err with
   probability at most `(2n + 1) / p^2`, i.e. 2^-122.4 at n = 24;
2. The combination: if the stacks' words have no correlated agreement at the distance
   WHIR's unique decoding uses, below `(1 − ρ)/2` for the rate ρ, then `g` is close to
   the code for at most a fraction `2^(n+1) / p^2` of the `γ`, by the proximity gap of
   Reed-Solomon codes for affine spaces in the unique decoding regime [BCIKS20,
   Theorem 1.6]: 2^-103 at n = 24, with independent coefficients, against `k` times
   this for the powers of one `γ`;
3. Otherwise each stack decodes to one codeword `f̂_i`, and if some `f̂_i(ρ) ≠ u_i`, then
   `Σ_i γ_i f̂_i(ρ) = Σ_i γ_i u_i` with probability `1 / p^2`, since the `γ_i` are drawn
   after the `u_i`.

When none of these happens, `g` is close to the code and its decoding is false at `ρ`,
which WHIR refuses but for its own error, 97.6 bits at 2^24. The union of one opening
is then 97.6 bits, as before. The leaves bind the rows by the collision resistance of
BLAKE2s-256, as the leaves of a stack did, the chain having as many links as the tree
has stacks, which the verifier derives from the members. The tests of `pcs::whir`
check that a changed row of one stack, a changed value at `ρ`, a changed message of
step 2, a stack's opening dropped, the roots of two trees swapped, trees of another
width and a prover whose stacks are not the committed ones are refused
(`trees_open_and_reject`), and that the opening of `commit_lean` is that of `commit`,
byte for byte, with the codewords kept or made again (`lean_is_the_same_proof`).

*Cost.* A stack of a tree costs its rows at the queries of the first oracle, 203
queries of 16 elements, i.e. 25,984 bytes, its batch and its value at `ρ`. The rest of
WHIR's proof, its later rounds and the Merkle paths, is paid once per tree. Table 1b
measures it on the development machine.

**Table 1b: k stacks of 2^n, one claim on each, committed by `commit_lean` with the
roots alone, in trees of one stack and in one tree (`cargo test --release --lib
pcs::whir -- --ignored trees_cost`), one run each.**

| Stacks | Trees of one: commit, open, verify | Bytes | One tree: commit, open, verify | Bytes |
|---|---|---|---|---|
| 2 of 2^20 | 0.035 s, 0.14 s, 2.5 ms | 419,610 | 0.033 s, 0.11 s, 1.4 ms | 233,810 |
| 4 of 2^20 | 0.056 s, 0.33 s, 4.5 ms | 830,028 | 0.051 s, 0.15 s, 1.4 ms | 289,442 |
| 8 of 2^20 | 0.12 s, 0.55 s, 9.1 ms | 1,661,520 | 0.10 s, 0.26 s, 1.8 ms | 393,954 |
| 16 of 2^20 | 0.24 s, 1.01 s, 17.9 ms | 3,320,088 | 0.21 s, 0.46 s, 2.3 ms | 608,866 |
| 2 of 2^22 | 0.13 s, 0.48 s, 2.7 ms | 479,130 | 0.12 s, 0.32 s, 1.5 ms | 266,066 |
| 4 of 2^22 | 0.24 s, 0.85 s, 5.2 ms | 958,412 | 0.22 s, 0.54 s, 1.7 ms | 318,978 |

We observe that a stack adds 26.9 KB to a tree at 2^20 and 26.5 KB at 2^22, against
207 KB and 240 KB for a proof of its own, and that the tree is faster to commit, to
open and to verify: it hashes no Merkle tree per stack and runs WHIR once. As such, the
advice of a block chunk at N = 4096, 4.5 · 10⁹ committed entries in about 260 stacks of
2^24, would be opened by about 260 · 27 KB + 0.3 MB ≈ 7.3 MB rather than 85 MB, a factor
of 11.6 (estimate), and at N = 8192, 1.6 · 10¹⁰ entries in about 950 stacks, by about
26 MB rather than about 280 MB, a factor of 10.8 (estimate). The one-time phase would
then be of about 0.1 GB at N = 4096 and 0.35 GB at N = 8192 rather than 987 MB and
3.25 GB (estimate, every chunk scaled as its block chunk). The rows of the stacks are
then 93% of the opening, and they are the floor of this design: a query must read 16
elements of every stack to fold their combination.

On TACO's one-time phase of `cmc_s0_N128_r1_m4096` cut by blocks, a block chunk commits
3.0 · 10⁷ entries in two stacks, which were two trees, one of 2^24 and one of 2^23 or
2^24, and are now one tree of two stacks of 2^24. Its openings fall from 1.56 MB to
1.30 MB, the advice being one of several commitments the chunk opens, and the proofs of the
phase from 34.5 MB to 31.4 MB. The commitments take 6.8 s against 5.5 s, the second
stack of each block chunk being encoded at 2^24 rather than 2^23, the openings 14.2 s
against 14.5 s, and the prover of the phase 39.4 s in both; the verifier takes 0.98 s
against 1.08 s and the peak RSS 3.3 GB against 4.2 GB. On TabPFN v2's one-time phase of `PhishingWebsites_s0_N128` cut by blocks, a block
chunk commits 5.5 to 6.3 · 10⁷ entries in three or four stacks, now one tree. Its
openings fall from 1.97 to 2.18 MB to 1.39 to 1.44 MB, the proofs of the phase from
30.1 MB to 23.2 MB, the prover takes 56.7 s against 55.0 s, the verifier 0.67 s
against 0.70 s, and the peak RSS 5.2 GB against 4.9 GB, the codewords of the padded
stacks being kept below 2^26 entries. The gain at N = 128 is small since the advice is
a small part of a chunk's openings there; it grows with the number of stacks.

## Commitments opened together

A chunk opens every commitment it reads or makes: the parts of `com_W` it reads,
`com_X`, the caches, the boundaries and its advice. Under the cut by columns at
N = 4096 a block opens about 136 boundaries, and each commitment paid a WHIR proof of
its own (`scale.md`, Section 6). This section describes how a proof now opens all its
commitments by one WHIR proof, argues its soundness and gives its cost. The code is
`Pcs::open_batch` and `Pcs::verify_batch` in `src/pcs.rs`, `open_groups` and
`verify_groups` in `src/pcs/whir.rs` and the runs on several trees in
`src/pcs/whir/tree.rs`; the graph prover calls them at its openings
(`src/gkr/proof.rs`), and so does the views proof of `com_W`.

*The opening.* The opening of several commitments, each with its members, its data and
its claims, in the order of the proof, works as follows:

1. Each stack with a claim of each commitment is opened as before: the values of its
   boxes are sent and its claims batched into one, `f_i(r_i) = v_i`, commitment by
   commitment;
2. Every tree with a claim joins one WHIR run of `n` variables, those of the largest.
   A stack `f_i` of `m_i ≤ n` variables enters as `g_i(x) = f_i(x_1, …, x_m) ·
   eq(0, x_{m+1}, …, x_n)`, its own variables first and zero unless the others are, so
   that its claim is `g_i(r_i, 0) = v_i`;
3. The move of "Trees of stacks" brings the claims on every `g_i` to one point `ρ` of
   `n` coordinates, the verifier draws one coefficient `γ_i` per stack, and WHIR proves
   `g(ρ) = Σ_i γ_i u_i` for `g = Σ_i γ_i g_i`. At every query of the first oracle,
   each tree sends the rows of its stacks at its own row, with the proof of its leaves
   under its own root, and the verifier folds `Σ_i γ_i row_i`.

A proof with a claim on one stack alone keeps WHIR's own opening. The prover holds one
stack at a time, as before: the stacks of a commitment made outside the proof are kept
by it, those of the advice made again from its members.

The embedding needs no new commitment. The codeword of a stack holds its first 4
variables along a row and its other variables as the coefficients of a polynomial
evaluated on the subgroup of order `2^(m+1−4)`, in its natural order
(`p3-commit`'s encoder). The codeword of `g_i` is then that polynomial in
`X^(2^(n−m))`, whose value at row `j` of the larger domain is the stack's at row
`j mod 2^(m−3)`. As such, a smaller tree answers the query `j` at its row `j mod
2^(m−3)`, and a tree of `2^(m−3)` rows answers a run of 203 queries at no more rows
than it has. The test `tree_codeword_embeds` checks both identities.

*The roots.* Every root an opening reads is bound in the transcript before any
challenge of the proof: those of the statement where the chunk's transcript begins,
that of the advice before the lookups, and the opening runs after the sweep, on claims
which are all fixed by then. The verifier takes the roots from its own commitments and
derives from the members alone which trees a run holds, in which order, of which
sizes and with which leaves (a chain for a tree of several stacks, the hash of the row
for a tree of one), and the claims of each commitment come from its own sweep. As
such, the proof names no root. Two roots swapped, a commitment dropped by the prover or
by the verifier, and a claim moved to another commitment change what the verifier
checks, and are refused (`commitments_open_together`).

*Soundness.* We keep the parameters of WHIR and unique decoding. The error terms are
those of "Trees of stacks" with `n` the variables of the run: `(2n + 1) / p^2` for the
move, `2^(n+1) / p^2` for the combination, by the proximity gap of Reed-Solomon codes
for affine spaces in the unique decoding regime [BCIKS20, Theorem 1.6], with one
independent coefficient per stack whichever its commitment, and `1 / p^2` for the
values at `ρ`, drawn before the `γ_i`. The embedding adds no term. More precisely, let
`g_i(x) = f_i(x^(2^(n−m)))` on the larger domain be the word the root of `f_i` fixes.
Each row of the smaller domain has `2^(n−m)` preimages, so that `g_i` is at the
relative distance of `f_i` from the embedded code. Suppose `g_i` is within the unique
decoding radius of a codeword `ĝ` of the larger code. For `ζ` of order dividing
`2^(n−m)`, `ĝ(ζX)` is a codeword at the same distance from `g_i`, since `g_i(ζx) =
g_i(x)` and `x ↦ ζx` permutes the domain; by uniqueness it is `ĝ`. As such, `ĝ` is a
polynomial in `X^(2^(n−m))`, i.e. the embedding of a codeword of the smaller code
close to `f_i`, at the same rate of 1/2. The decoding of `g_i` is then the embedding of
the decoding of `f_i`, whose value at `ρ` is the claim the move makes. When none of the
terms happens, WHIR refuses but for its own error at `2^n`, 97.6 bits at 2^24. A proof
now runs one WHIR opening where it ran one per commitment, and its union is that of one
opening: 97.6 bits for a block chunk of PhishingWebsites at N = 1024 against 95.3 bits
over its 6 trees before, and 94.0 bits for the 12 chunks of the one-time phase cut by
blocks against 91.8 bits (`security_budget`). The cut by columns runs 199 openings, one
per chunk, i.e. 89.9 bits. The tests of `pcs::whir` check that the opening of five
commitments of four sizes is accepted, gives the same bytes from data kept or made
again, and refuses a forged value, two roots swapped, a commitment dropped on either
side, a claim moved to another commitment, also by a prover which opens one commitment
with the data of another, and a prover whose stacks are not the committed ones
(`commitments_open_together`); `split_stacks` opens trees of one stack in one run and
refuses their roots in another order. The test `boundaries_open_together` proves a
column chunk of the small case from the four boundaries of another column, every
relation holding, and is refused at the claims on its own boundaries.

*Cost.* A tree in a shared run costs its rows at the queries of the first oracle,
26 KB per stack, and the proof of its leaves there, about 55 KB at 2^20 (estimate from
the pruned paths of 203 queries over 2^17 leaves). Table 1c measures it.

**Table 1c: k stacks of 2^20, one claim on each, each a tree of its own, by one proof
each or by one run, and in one tree (`trees_cost`, one run each).**

| Stacks | One proof per tree | One run of k trees | One tree |
|---|---|---|---|
| 2 | 419,610 | 290,170 | 233,842 |
| 4 | 830,028 | 459,898 | 289,474 |
| 8 | 1,661,520 | 787,386 | 393,986 |
| 16 | 3,320,088 | 1,470,138 | 608,898 |

We observe that a tree in a shared run adds about 84 KB, against 207 KB for a proof of
its own and 27 KB for a stack of a shared tree. The difference to the last is the
proof of the tree's leaves, which a stack of a shared tree does not pay. As such, the
boundaries which the same chunks open are best one commitment, and the four boundaries
of a column under the cut by columns, its queries, keys, values and attention output,
are now one commitment of one stack (`scale.md`, Section 7), which halves the proofs
of the cut by columns at N = 4096 (`scale.md`, Table 6). On TACO's one-time phase
of `cmc_s0_N128_r1_m4096`, the proofs fall from 31.4 MB to 21.3 MB under the cut by
blocks and from 136.9 MB to 70.0 MB under the cut by columns, a query from 1.65 MB
to 1.48 MB, and PhishingWebsites at N = 128 cut by blocks from 23.2 MB to 15.9 MB
(`scale.md`, Table 7).

## Parameters and security

The parameters are those of `WhirParams::default()` in `src/pcs/whir.rs`, in one
place: 100 bits per error term, unique decoding, a starting rate of 1/2, folding by
2^4, 16 bits of grinding and stacks of at most 2^24 entries. Since `speed.md`,
Section 5, `log2` of the inverse rate grows by 2 per round rather than by the 3 of
`p3-whir`, under which this note was measured. The statement and the
label of `com_W` bind them, through `Pcs::describe`. Unique decoding is the regime of
no conjecture and of a single codeword per commitment. We chose it over the Johnson
bound, which needs no conjecture either, and over the capacity regime, which does, for
two reasons. First, under the Johnson bound a commitment leaves a list of candidate
codewords open, 2^4.3 at our parameters, over which the error of every reduction
drawn after the commitment is charged, i.e. every sumcheck and every lookup challenge
of the proof, and a proof has several commitments the prover chooses. Second, in the
quadratic extension of Goldilocks, of 128 bits, 16 bits of grinding afford stacks of
at most 2^22 under the Johnson bound, against at least 2^31 under unique decoding
(95.1 bits there). The capacity regime, at one claim per WHIR proof as here, gives
97.9 bits at 2^14 and 96.6 bits at 2^18, but leaves 2^20.3 and 2^24.3 candidates and
needs 18 bits of grinding at 2^22; at 1000 claims it finds no bound at 2^14. The price
of unique decoding is in size, an opening of 2^20 being of 220 KB against 131 KB under
the Johnson bound (`tables_cost`).

**Table 2: the union of the error terms of one WHIR opening as `p3-whir` bounds them,
in bits, at 16 bits of grinding and a rate of 1/2. Each term is of 100 bits at least.**

| Stack | Unique decoding | Candidates | Johnson bound | Candidates |
|---|---|---|---|---|
| 2^10 | 100.3 | 1 | 99.3 | 2^4.3 |
| 2^14 | 99.5 | 1 | 97.1 | 2^4.3 |
| 2^18 | 98.7 | 1 | 96.5 | 2^4.3 |
| 2^22 | 98.2 | 1 | 96.1 | 2^4.3 |
| 2^24 | 97.6 | 1 | needs 20 bits of grinding | |
| 2^31 | 95.1 | 1 | needs more grinding | |

The bound does not move with the number of claims, from 1 to 10^5. Under the rates of
`speed.md`, Section 5, the column of unique decoding reads 100.3, 99.4, 98.7, 98.1,
97.6 and 95.7 bits, and the Johnson bound is configured at 2^24 too, at 95.7 bits and
2^4.3 candidates.

*Soundness of a proof.* For Fiat-Shamir the figure which matters is round by round:
the probability that one challenge, given what precedes it, lets a false claim
through. Every round of the protocols of a proof reaches 100 bits at least:

1. A sumcheck round of degree d errs with probability d / p^2, p^2 ≥ 2^127.99, i.e.
   126.4 bits for d = 3, the largest degree of our drivers; the batching of k claims
   and the challenge of a zero-check over n variables err with probability k / p^2 and
   n / p^2, above 110 bits at our sizes;
2. A LogUp instance of N lookups into a table of M rows errs at its challenge α with
   probability 2(N + M) / p^2 (estimate of the degree of its identity), i.e. 98.5 bits
   for the largest instance of a block chunk at N = 1024 and 95 bits under the empty
   cut. The prover now grinds before α and β: the verifier fixes the bits from the
   instance alone, `ceil(log2(N + M)) − 26`, i.e. none for an instance of at most 2^26 leaves, binds them in
   the transcript and checks the witness, so that each instance reaches 100 bits; the
   tuple compression by β errs with probability below w / p^2 for w columns;
3. Each error term of WHIR is of 100 bits at least, by `p3-whir`'s configuration. A
   run of several stacks adds the terms of the sections "Trees of stacks" and
   "Commitments opened together", below 2^-103 together.

The union bound over a whole proof is lower, since a proof has many rounds and
several openings, and we report it without composing it more finely. The openings
dominate. A query opens 3 stacks, i.e. 96 bits, and its 26 LogUp instances and its
sumchecks add below 2^-100. A block chunk at N = 1024 opens about 84 stacks
(estimate), i.e. 91 bits, and the 12 chunks of the one-time phase about 1000, i.e.
88 bits. The views proof of `com_W` below opens 16 commitments once. These are union
bounds over every opening a prover runs, which a statement of a fixed security would
budget, e.g. by raising the bits per term of WHIR at M8; they do not bound one round.
Since the trees of stacks, an opening is one per tree rather than one per stack,
and since the commitments opened together, one per proof. On PhishingWebsites at
N = 1024 a block chunk runs one WHIR opening, i.e. 97.6 bits where its 6 trees gave
95.3, the one-time phase cut by blocks 12, i.e. 94.0 bits where 72 gave 91.8, and cut
by columns 199, i.e. 89.9 bits, with the combinations counted (`tests/tabpfn.rs`,
`security_budget`); a query runs one, 97.6 bits where its 3 trees gave 96.0.

*The transcript.* WHIR runs on the transcript of the proof, the hash chain over
BLAKE2s-256 of `sumcheck.md`, which the `Transcript` trait now asks to sample uniform
bits and to observe Merkle caps, as WHIR's challenger does. The prover commits outside the
transcript, since WHIR's commit binds nothing but the root and the graph binds the root
where the statement says, with `observe` on both sides; the commit's own transcript is
discarded. The opening runs after the sweep, on the transcript of the proof: the values
of the boxes are observed, the batch draws its challenges, and WHIR draws its
challenges from the same chain and absorbs its messages into it. As such, every
challenge of an opening follows the whole statement and every claim it opens, no
challenger is seeded apart, and an opening replayed from another statement is refused,
which `small_toy_under_whir` checks. WHIR opens each stack at the point of its batch,
which the transcript draws after the commitments and the claims, from the sweep's
points; this is what the prescribed-point mode of `p3-whir` requires of its caller.

## The pipeline

*`com_W`.* `com_W` now commits the parameters twice. The first commitment is to every
tensor, which a query reads; it is one stack. The others are its parts, one per block,
one for the embedding, one for the head and one for the value columns of the large
tables, which a chunk of the one-time phase reads: a block chunk opens its block's and
the tables'. Both are commitments to the public parameters, which a verifier that
trusts the checkpoint can recompute, and the digest binds both, with the metadata and
the parameters of the commitment. A single commitment would cost every chunk an
opening of all the parameters; the parts alone would cost a query 15 WHIR proofs
instead of one, about 3 MB.

*The views proof.* The digest binds the two views but does not relate them: a digest
of the whole of one checkpoint and the parts of another, W with 64 weights of
`block0.item.k` raised by 3, let an offline proof under the parts and a query under
the whole verify against it (the review of M7). As such, a verifier trusts a `com_W`
only as `ComW`, made in one of two ways: from a `com_W` it committed itself from the
checkpoint (`ComW::of`, `commit_params` being the only maker of a `com_W` outside the
crate), or from published commitments with their views proof (`ComW::verified`). The
views proof is made once, at setup (`prove_views`): a transcript seeded with the
digest and the commitments draws a point per tensor, the prover sends every tensor at
its point, and the whole and each part are opened there at those values. Under unique
decoding a commitment is to one polynomial per tensor, so that two views of different
tensors agree at the point of a tensor with probability at most its variables over
p^2. It is of 16 openings: under WHIR, 5.0 s to prove, 0.09 s to verify and 3.4 MB,
once per checkpoint (`commit-params`). The forgery is refused
(`setup::tests::mixed_views_are_refused`, under both commitments).

*`com_KV`, `com_X` and the boundaries.* `com_KV` is one group of one member, the
cache, `com_X` one group of two, and each boundary of a cut its own group, since a
chunk reads a few of them; since the section "Commitments opened together", the four
boundaries of a column under the cut by columns are one group. The digests bind the members and the commitments of every
group, length-prefixed as before.

*Public inputs.* The public inputs of a query, i.e. the test row, the one-hot of its
target and the selection of the column embeddings, and the selection of a chunk, are no
longer committed: the verifier holds them, binds their digest in the statement,
checks their zero padding and evaluates them at their claims.

*What changed elsewhere.* The `Transcript` trait has the two bounds above. The graph
prover's `Public` holds groups and public values, `Known` is a group with the prover's
data, `prove_with` takes the names of the public values, and a proof has one
commitment to its advice. The trivial opening sends each claimed member once, which
makes the opening of `com_KV` for 16 queries the size of one. The unit test
`committed_table` of `gkr::proof`, the prover of another table against the
commitment of the true one, runs under both commitments.

## Acceptance

`cargo test` runs 94 tests in 2 min 14 s, 27 being ignored; it holds the unit tests of
the adapter, of the views proof, of the sources of the verifier and of the grinding,
the small toy under WHIR and the forgery of its padding under WHIR. The acceptance runs are ignored tests.

1. The M4 toy, small and of 2^12 tokens, proves and verifies under WHIR
   (`small_toy_under_whir`, `prove-toy`);
2. The query of the small case and of `cmc_s0_N128`, row 0, proves and verifies under
   WHIR with the logits of the export (`queries_under_whir`), and the query at N = 1024
   of Table 3;
3. Phase A of the small case uncut and cut by blocks proves and verifies under WHIR,
   and a query of M5 verifies against the `com_KV` which the verifier of phase A
   returns; under the cut by columns, the four kinds of chunk of block 0 (its first
   part, a column, the target column and its last part) prove and verify against the
   statement, and so does block 3 of `cmc_s0_N128` cut by blocks (`cuts_under_whir`).
   The whole cut by columns of the small case, 133 chunks and 207 s, and the 12 blocks
   at N = 128 test nothing WHIR adds and belong to the scale runs of M8: they are
   `m8_full_cuts_under_whir`, which runs with `ZKTFM_M8=1`. Both passed in an earlier
   run of this milestone, under the Johnson bound and stacks of 2^22, in 204 s and
   84 s; we did not run them again.

The soundness tests under WHIR are on the smallest case that has the property:

1. A committed value proven otherwise, a table changed under the commitment to the true
   one, every sumcheck holding: refused by the opening (`committed_table`);
2. A nonzero padded entry: a tensor committed with one is refused at a claim which
   counts it (`padding_is_not_committed`). The forgery through the padding of the
   queries and keys of the toy (`padded_advice_is_rejected`) and of the queries of the
   feature attention of block 0 of the small-case query (`padded_lane_under_whir`),
   on which every relation holds, is refused by the trivial commitment at its check of
   the zeros, by a commitment without that check not at all, and by WHIR at the sum of
   the boxes;
3. A message of a WHIR proof changed, its last grinding witness: refused by WHIR, in
   the adapter, in the toy, in a query and in a chunk; and a prover which sends and
   batches the values of another stack than the one it committed, so that the sum and
   the batch hold, refused by WHIR alone (`only_whir_binds_the_stack`);
4. An opening at the wrong point or of a wrong value: a fixed coordinate or a value is
   refused by the sum, a free coordinate by the batch, a changed box value with the
   claim moved to match by the batch (`open_and_reject`), a changed value of the
   opening of `com_W` in a query and of a chunk's opening in phase A by the opening;
   an opening missing a stack or a value of a stack, by its shape (`split_stacks`);
5. An opening replayed from another statement: in the adapter on another transcript,
   in the toy from a proof of another label, in a query from the proof of another row,
   all refused, and a query against another `com_KV`;
6. Stacks split, a group larger than a stack and a box larger than a stack: open and
   verify, and refused under the roots in another order (`split_stacks`);
7. The views of `com_W`: two views of different tensors under one digest, refused at
   their views proof, on a made-up checkpoint (`views_are_bound`) and at the size of
   the model (`mixed_views_are_refused`);
8. Where the verifier finds an input (`sources_refuse`): a tensor committed twice, a
   member of another layout or not zero-padded, a public value of another layout or
   nonzero off its real positions, and an input with no commitment, all refused; and a
   prover which binds the verifier's public values but sweeps another input, refused
   at the verifier's evaluation of the value (`public_values_are_evaluated`);
9. The grinding of LogUp: a witness changed, and a witness where none is due,
   refused (`logup::instance::tests::grinding`).

The mutation tests of M4 to M6 are unchanged and still pass under the trivial
commitment.

## Measurements

Tables 3 to 5 give one run each, at 8 threads. They were measured before the grinding
of LogUp and the views proof were added: at these sizes no LogUp instance exceeds the
2^26 leaves beyond which it grinds, and the views proof is made once, at setup. The times of the prover include its
commitments to the advice and its openings, not the commitments made once, `com_W`
and `com_KV`, which Table 3 gives apart.

**Table 3: a query, row 0, under the two commitments.**

| Run | Commitment | Prover | Commit, open | Share | Verifier | Proof | Openings | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| `cmc_s0_N128`, C = 6 | trivial | 1.70 s | 0.16 s, 0.02 s | 10.5% | 0.88 s | 168 MB | 165 MB | 1.0 GB |
| | WHIR | 6.74 s | 0.69 s, 4.62 s | 78.9% | 0.55 s | 3.85 MB | 0.93 MB | 2.7 GB |
| `PhishingWebsites_s0_N1024`, C = 16 | trivial | 2.94 s | 0.27 s, 0.04 s | 10.3% | 1.37 s | 354 MB | 351 MB | 2.7 GB |
| | WHIR | 12.05 s | 1.40 s, 7.84 s | 76.7% | 0.63 s | 4.72 MB | 1.02 MB | 2.5 GB |

The sumcheck messages are of 2.92 MB at N = 128 and 3.69 MB at N = 1024, the same
under both commitments. Made once, `com_W` takes 2.71 s under WHIR against 0.49 s,
both views of it, and `com_KV` at N = 1024 takes 1.93 s against 0.19 s. We observe
that WHIR divides the proof by 44 at N = 128 and by 75 at N = 1024, and that the
proof is now mostly sumcheck messages, 78% of it at N = 1024. The verifier is faster,
since it no longer hashes and evaluates the parameters and the cache. The prover is
slower by a factor of 4, and three quarters of it is the commitment: at N = 1024 the
query opens three stacks of about 2^24, the whole of `com_W`, the cache and the
advice, at about 2.7 s each. Of the opening time, 2.5 s goes to the parameters of the
linear layers, 1.9 s to the cache, 1.1 s to the tables and the multiplicities and
1.0 s to the advice of the softmax. A query at N = 1024 costs 10.9 µs per attention
pair under WHIR, against 2.7 µs under the trivial commitment.

**Table 4: block 3 of `cmc_s0_N128` cut by blocks, 617,472 pairs and 2.31 · 10^7
committed entries.**

| Commitment | Prover | Commit, open | Share | Verifier | Proof | Messages | Openings | Peak RSS |
|---|---|---|---|---|---|---|---|---|
| trivial | 2.36 s | 0.26 s, 0.01 s | 11.3% | 0.58 s | 218 MB | 1.40 MB | 216 MB | 1.1 GB |
| WHIR | 10.99 s | 1.33 s, 7.05 s | 76.2% | 0.29 s | 2.71 MB | 1.40 MB | 1.32 MB | 3.4 GB |

The chunk opens the parts of `com_W` of its block and of the tables, `com_KV`, its two
boundaries and its advice. Its proof is divided by 80, its verifier by 2, and its
prover multiplied by 4.7, at 17.8 µs per pair against 3.8 µs. Its peak memory is
three times that of the trivial commitment. The toy of M4 at 2^12 tokens behaves
alike: 2.60 s of prover against 0.59 s, 0.058 s of verifier against 0.159 s, and a
proof of 0.82 MB against 45 MB.

**Table 5: `com_KV` alone opened at k random points in one opening, the claims of k
queries against one cache (`prove-online --cache-openings 1,16`).**

| Cache | k | WHIR: open | verify | bytes | Trivial: verify | bytes |
|---|---|---|---|---|---|---|
| N = 128, C = 6 | 1 | 0.19 s | 5.0 ms | 219,317 | 17 ms | 8,388,608 |
| | 16 | 0.18 s | 5.5 ms | 218,581 | 232 ms | 8,388,608 |
| N = 1024, C = 16 | 1 | 2.73 s | 7.6 ms | 328,250 | 0.21 s | 134,217,728 |
| | 16 | 3.37 s | 7.5 ms | 326,234 | 3.27 s | 134,217,728 |

We observe that the opening of 16 claims costs that of one to within 25%, in time and
in size: the claims are batched into one before WHIR runs. As such, a batch of 16
queries against one cache would pay 0.21 s of cache opening per query at N = 1024
instead of 2.73 s, and the same holds of `com_W`, which every query opens whole. The
queries are not batched in one proof yet; this measures the opening alone.

## What M7 leaves

WHIR makes the proofs small and the prover slow. A query at N = 1024 is of 4.72 MB
and its prover of 12 s, of which 9.2 s are the commitment, and a block chunk at
N = 128 of 2.71 MB and 11 s. Three levers are left to M8. First, the openings of
`com_W` and `com_KV` are per query, 2.7 s each at N = 1024, and Table 5 shows that a
batch of queries would share them; the batching of queries into one proof is not
built. Second, the sumcheck messages are now 43 to 78% of a proof, i.e. the number
of sumchecks, which batching the zero-checks of a site would reduce. Third, the
parameters are a trade between proof size, prover time and soundness: the Johnson
bound gives openings of 0.6 times the size at a list of 2^4.3 candidates per
commitment, and larger stacks need more grinding under it. Every round of a proof
reaches 100 bits, LogUp through its grinding, but the union bound over a proof's
openings falls to 96 bits for a query and to about 88 bits for the one-time phase
(estimate); a fixed target for whole proofs would raise the bits per term of WHIR,
which M8 should price. The composition of the rounds is argued here, not proven. The
views proof of `com_W` is made once per checkpoint, and a verifier which does not
commit the checkpoint itself must check it before it trusts the digest. The peak memory under
WHIR is three times that of the trivial commitment on a chunk, and the block chunk at
N = 1024, which took 28 GB under the trivial commitment, was not tried. Proofs still
have no serialised form, although the commitments and the openings serialise, so
that there is no `verify` subcommand. Some statements of the earlier notes are
superseded. The trivial commitment is no longer one root per tensor sent alone
(`gkr.md`). The public inputs of a query and the selection of a chunk are evaluated by
the verifier rather than committed (`tabpfn.md`, `offline.md`). `com_W` is two views
of the parameters rather than one commitment per tensor (`tabpfn.md`). The
hiding WHIR of `p3-whir` and its masked sumchecks are M10. The next milestone is M8,
which makes the scale measurements of the plan under WHIR and takes the decisions of
Table 1c.
