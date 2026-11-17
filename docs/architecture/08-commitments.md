# Part 8. Commitments, Fiat-Shamir and the soundness budget

This part describes how the leaves of the graph are committed and opened, how the
proof is made non-interactive, and what soundness a whole proof reaches. It assumes
Part 6 for the graph, its committed nodes and its claims, and the notion of a
Reed-Solomon proximity test; the model enters only through the shapes of the tensors.
It defines four constructions of zktfm: the *boxes* of a tensor (its real positions as
aligned power-of-two blocks), the *stacks* (boxes packed into one table of at most
`2^24` entries), the *trees of stacks* (many stacks under one Merkle tree with chained
leaves) and the *joint opening* (every commitment of a proof opened by one WHIR run).
It plays the
role of DeepProve's Sections 4.1 ("Model commitment") and 4.2 ("Witness commitment"),
of its Appendix A.6, and of the choice of BaseFold or HyperKZG in its Section 5. We
use WHIR over Goldilocks, a hash-based multilinear commitment with no trusted setup,
under unique decoding. Most of this part is about making one WHIR opening serve
thousands of tensors.

## 8.1 The commitment trait

A commitment is to a *group* of tensors, its members, each a multilinear polynomial
over its padded layout with a flag which says whether it is zero off its real
positions (`src/pcs.rs:54`, `src/pcs.rs:99`). An opening answers every claim on the
members of one group at once, and `open_batch` the claims on every group a proof
opens, which WHIR answers by one proof (`src/pcs.rs:175`). The trait follows the
transcript discipline of `p3-commit`: the prover binds a commitment with `observe` once
it has it, the verifier binds the one it is given with the same call at the same point
of the transcript, and an opening runs after every claim it opens is bound
(`src/pcs.rs:19-22`). The scheme and its parameters are a string, `Pcs::describe`, which
every statement binds (`src/pcs.rs:110`), so that a verifier never assumes them.

The groups of a proof are, in order: the parts of `com_W` the graph reads, then the
inputs committed outside the proof (`com_X`, `com_KV`, `com_S`, the boundaries, `com_Z`
in TACO), then one group of all the advice of the proof (the advice, limbs and
multiplicities, in node order) committed inside it (`src/gkr/proof.rs:798-845`).

Two implementations exist:

1. *The trivial commitment* (`src/pcs/trivial.rs`), a Merkle root under BLAKE2s-256
   over the values of each member, eight base-field elements per leaf, opened by
   sending every value of a claimed member. The verifier rebuilds the root, checks the
   padding and evaluates the polynomial itself. It is sound, costs the prover one hash
   per eight values, and lets a proof measure the sumchecks and lookups alone;
2. *WHIR* (`src/pcs/whir.rs`), the default of every command (`--pcs whir`).

## 8.2 WHIR and its parameters

WHIR (Arnon, Chiesa, Fenzi and Yogev) is a Reed-Solomon proximity test with
out-of-domain and shift queries which proves an evaluation claim on a multilinear
polynomial. We run the implementation of `p3-whir` pinned at `0.9.0-rc.1`, behind our
adapter. The parameters are in one place, `WhirParams::default()`
(`src/pcs/whir.rs:107-121`):

| Parameter | Value |
|---|---|
| bits per error term | 100 |
| regime | unique decoding |
| starting rate | 1/2 |
| rate growth per round | `log2` of the inverse rate grows by 2 (`rate_step`) |
| folding | `2^4`, 4 variables per round |
| grinding | 16 bits per round |
| largest stack | `2^24` entries |
| stacks per Merkle tree | at most `2^16` |
| commitments of an opening | opened together |
| hash | BLAKE2s-256 |

`WhirParams::describe` writes all of them (`src/pcs/whir.rs:145-163`), and the label of
`com_W` and every statement bind that string.

*Unique decoding.* We chose unique decoding over the Johnson bound, which needs no
conjecture either, and over the capacity regime, which does (`docs/whir.md`,
"Parameters and security"). First, under the Johnson bound a commitment leaves a list
of candidate codewords open, `2^4.3` at our parameters, over which the error of every
reduction drawn after the commitment is charged, i.e. every sumcheck and lookup
challenge of the proof. Second, in a 128-bit extension, 16 bits of grinding afford
stacks of at most `2^22` under the Johnson bound, against `2^31` under unique decoding.
The price is in size: an opening of `2^20` is of 220 KB, against 131 KB under the
Johnson bound. The union of the error terms of one opening of a stack of `2^24` is of
97.6 bits under these parameters.

*The rate step.* `p3-whir` grows `log2` of the inverse rate by `folding − 1 = 3` per
round, so that each round's domain is half the previous one. At 2, the domain is
divided by 4 per round and the later rounds take more queries on smaller trees, every
error term keeping its 100 bits. `docs/speed.md`, Table 12, measures 9% off a query
and 6% off a chunk, for proofs 3 to 6% smaller.

## 8.3 Real positions: boxes

A committed tensor which no edge defines must be zero off its real positions (Part 6).
WHIR does not see the values, so the adapter commits the real positions only
(`src/pcs/whir.rs:14-24`). The real box of a tensor, the product over its axes of
`[0, size)`, is the disjoint union of aligned boxes of power-of-two sides, one per
choice of a set bit of each size (`boxes`, `src/pcs/whir.rs:893`). For example, 192
lanes padded to 256 are `[0, 128)` and `[128, 192)`, and a tensor of 40 tokens and 192
lanes has four boxes. The multilinear extension of the zero-padded tensor at a point
`r` is then

    T̃(r) = Σ_B eq_B(r) · T̃_B(r_B),

where `eq_B` is the equality of the fixed high bits of the box's axes with its offset,
in closed form, and `T̃_B(r_B)` is the box's table at the box's free variables, which
the opening sends. The verifier checks the sum against the claim. As such, the padded
positions are zero by construction: nothing is committed there, and a claim which
counts a nonzero padded value is refused by the sum. A tensor which may be nonzero on
its padding, a committed derived tensor, is one table of its padded size. The test
`boxes_tile_the_real_positions` checks the identity (`src/pcs/whir.rs:1740`).

This plays the role of DeepProve's padding of `d/h` to a power of two (Section 4.3.5,
"Handling the case when d/h is not a power of two"), with one difference: DeepProve
proves the padding by a product with a padding matrix, while we never commit it.

## 8.4 Stacks

The boxes of a group are laid out in *stacks* of at most `2^24` entries, in the order of
the members, a box larger than a stack being split along its leading free variables
(`src/pcs/whir.rs:1-13`). Within a stack the boxes are placed the largest first, so
that every box is an aligned slice: the stack at a point whose leading coordinates are
the box's selector. Both sides derive the stacks from the members alone. A claim on a
box is then a claim on its stack at a point with Boolean leading coordinates, and the
claims on one stack are batched into one by the `batch` driver of Part 6
(`batch_stack`, `src/pcs/whir.rs:1514`), whose weights fill only the slice of each
claim. An opening is therefore linear in the number of boxes: an earlier adapter which
gave WHIR one table and one claim per box grew with the square of the claims, 9.2 s to
open 4096 claims (`docs/whir.md`, "Openings").

## 8.5 Trees of stacks

A stack opened by a WHIR proof of its own costs about 320 KB at `2^24`. The advice of a
block chunk at `N = 4096` is about 260 stacks, i.e. 85 MB of openings against 1.9 MB of
sumcheck messages (`docs/scale.md`, Section 2). The stacks of a group of more than one
therefore share Merkle trees (`src/pcs/whir/tree.rs`, `docs/whir.md`, "Trees of
stacks").

*The commitment.* The stacks of a group take the size of the largest, zero beyond
their boxes. Each is encoded as WHIR encodes a stack, transposed into rows of `2^4`
entries with each column encoded at rate 1/2, so that a stack of `2^24` has `2^21` rows
of 16 elements. The leaf of the tree at row `j` is a chain over the stacks of their rows
there,

    d_0 = 0,     d_k = H_chain(d_{k−1} ‖ row_k(j)),

under BLAKE2s-256 with the personalisation `chain` (`src/hash.rs:162-200`). The prover
encodes and hashes the stacks one at a time and keeps 32 bytes per row; the tree is
built once all stacks are hashed. A tree of one stack is WHIR's own commitment.

*The opening.* It works as follows (`src/pcs/whir/tree.rs:167`, `unify_prove`;
`src/pcs/whir/tree.rs:339`, `whir_prove`):

1. each stack `f_i` with a claim is opened as before, the values of its boxes sent and
   its claims batched into one, `f̃_i(r_i) = v_i`;
2. the verifier draws `μ_i`, and a sumcheck of degree 2 over the `n` variables of the
   stacks proves `Σ_i μ_i v_i = Σ_x Σ_i μ_i eq(r_i, x) f_i(x)`. It ends at a point `ρ`
   with the values `u_i = f̃_i(ρ)`, which the verifier checks against
   `Σ_i μ_i eq(r_i, ρ) u_i`. A tree with one claimed stack skips this step;
3. the verifier draws one coefficient `γ_i` per stack, and WHIR proves
   `g̃(ρ) = Σ_i γ_i u_i` for `g = Σ_i γ_i f_i`. Its first oracle is the combination of
   the stacks' codewords: at every queried row the proof sends the row of every stack,
   the verifier recomputes the leaf from them, checks it against the root and folds
   `Σ_i γ_i row_i` as WHIR folds a row. Every later round is WHIR's own.

*Soundness.* Three error terms are added, for `|K| = p² ≥ 2^127.99` and a domain of
`2^(n+1)` rows (`docs/whir.md`, "Trees of stacks"):

1. the coefficients `μ_i` and the `n` rounds of degree 2 of step 2 err with probability
   at most `(2n + 1) / p²`, i.e. `2^-122.4` at `n = 24`;
2. if the stacks' words have no correlated agreement within the unique decoding radius
   `(1 − ρ)/2`, then `g` is close to the code for at most a fraction `2^(n+1) / p²` of
   the `γ`, by the proximity gap of Reed-Solomon codes for affine spaces in the unique
   decoding regime (Ben-Sasson, Carmon, Ishai, Kopparty and Saraf, Theorem 1.6): `2^-103`
   at `n = 24`, with independent coefficients;
3. otherwise each stack decodes to one codeword `f̂_i`, and if some `f̂_i(ρ) ≠ u_i`,
   then `Σ_i γ_i f̂_i(ρ) = Σ_i γ_i u_i` with probability `1 / p²`, since the `γ_i` are
   drawn after the `u_i`.

When none of these happens, `g` is close to the code and its decoding is false at `ρ`,
which WHIR refuses but for its own error. A stack then adds about 27 KB to its tree's
opening (its rows at the 203 queries of the first oracle), against about 320 KB for a
proof of its own. `docs/scale.md`, Table 3, measures the one-time phase of TACO 7.2
times smaller at `N = 4096` and 9.5 times smaller at `N = 8192` for the same prover
time.

## 8.6 All the commitments of a proof opened together

A chunk opens every commitment it reads or makes: the parts of `com_W`, `com_X`, the
caches, the boundaries and its advice. Each paid a WHIR proof of its own until
`7104003`. A proof now opens all of them by one WHIR run (`open_groups`,
`src/pcs/whir.rs:343`; `docs/whir.md`, "Commitments opened together"):

1. each stack with a claim of each commitment is opened and batched as before;
2. every tree with a claim joins one WHIR run of `n` variables, those of the largest.
   A stack `f_i` of `m_i ≤ n` variables enters as
   `g_i(x) = f_i(x_1, …, x_m) · eq(0, x_{m+1}, …, x_n)`, its own variables first, so
   that its claim is `g̃_i(r_i, 0) = v_i`;
3. the move of Section 8.5 brings every claim to one point `ρ`, the verifier draws one
   `γ_i` per stack, and WHIR proves the combination. At each query of the first
   oracle, every tree sends the rows of its stacks at its own row, with the proof of
   its leaves under its own root.

The embedding needs no new commitment. The codeword of a stack holds its first 4
variables along a row and its others as the coefficients of a polynomial evaluated on
the subgroup of order `2^(m+1−4)`, in natural order. The codeword of `g_i` is that
polynomial in `X^(2^(n−m))`, whose value at row `j` of the larger domain is the stack's
at row `j mod 2^(m−3)` (`tree_codeword_embeds`). Soundness adds no term: if `g_i` is
within the unique decoding radius of a codeword `ĝ`, then for `ζ` of order dividing
`2^(n−m)`, `ĝ(ζX)` is a codeword at the same distance from `g_i`, hence `ĝ` itself, so
that `ĝ` is the embedding of a codeword of the smaller code. Every root an opening reads
is bound before any challenge of the proof, and the verifier derives from the members
alone which trees a run holds, in which order and with which leaves. The proof names no
root. On TACO's one-time phase at `N = 128`, the proofs fall by 32% under the cut by
blocks and 49% under the cut by columns (`docs/scale.md`, Table 7).

```text
  com_W part ─┐   com_X ─┐   com_KV ─┐   boundary ─┐   advice (k stacks, one tree)
   (1 tree)   │  (1 tree)│  (1 tree) │   (1 tree)  │
              ▼          ▼           ▼             ▼
   per stack: box values ─► batch claims to f_i(r_i)=v_i      (Section 8.4)
              ───────────────────────────────────────────────
   unify:     degree-2 sumcheck ─► one point ρ, values u_i     (Section 8.5, step 2)
   combine:   g = Σ γ_i g_i (stacks embedded in n variables)  (Section 8.6)
   WHIR:      one proof of g(ρ); first-oracle rows from every tree, each under its root
```

DeepProve opens "all claims and witness claims across all layers" in a single batched
evaluation proof of the PCS (Section 4.3), and with HyperKZG combines homomorphically
before opening. We do the same with a hash-based scheme, where the combination happens
on the codewords at the queried rows.

## 8.7 Lean commitments of the advice

Every stack of a commitment is a deterministic WHIR commitment, so that the prover
needs to keep its root only, provided it can make the rest again when it opens. The
advice is committed by `Pcs::commit_lean` and opened by `Pcs::open_members`, which the
prover gives the advice tensors again, which it holds anyway (`src/pcs.rs:130-151`,
`src/gkr/proof.rs:825-827`; `docs/memory.md`, Section 2). The stack is not kept, its
values are moved into WHIR's table, and WHIR's layout is rebuilt at the opening. On a
commitment of at least `2^26` entries (`RECOMMIT_MIN`, `src/pcs/whir.rs:201`), the
codeword and the Merkle tree are not kept either: the opening encodes and commits the
stacks again and checks the root. `prove-offline --keep-trees` declines this; it is the
prover's choice and changes no proof. The peak of a block chunk at `N = 2048` falls
from 104.6 to 42.2 GB for the same prover time (`docs/memory.md`, Table 2). The
commitments of the statement are made in the ordinary way.

## 8.8 The commitments of the statement

*`com_W`* commits every integer the setup fixes (`src/tabpfn/setup.rs:545-580`): the
pre-shifted weights `(out, in)` and the biases of the 124 linear layers, the column
embeddings `(group, lane)`, and the value columns of the exponential (with its select
column) and of GELU over their padded rows. It has two *views*
(`src/tabpfn/setup.rs:480-504`): the *whole*, every tensor in one commitment, which a
query opens once; and the *parts*, one per block, one for the embedding, one for the
head and one for the tables, which a chunk of the one-time phase opens. A single
commitment would cost every chunk an opening of all the parameters; the parts alone
would cost a query 15 openings.

The digest of `com_W` binds a label and every commitment with its members, each field
prefixed by its length (`digest_of`, `src/tabpfn/setup.rs:162`). The label holds the
configuration and its hash, `Pcs::describe`, and the *metadata* the graphs are built
from: the architecture, the formats, the LayerNorm constants, the table sizes and
shifts, the shift, widths and clamp of every layer, and the clamp of every site
(`metadata`, `src/tabpfn/setup.rs:335-396`). The metadata do not appear in the
commitments of the tensors, so that a verifier which checked the tensors alone could be
handed a parameter file with another shift, i.e. another statement.

*The views proof.* The digest binds the two views but does not relate them. A digest of
the whole of one checkpoint and the parts of another would let an offline proof under
the parts and a query under the whole verify against different weights
(`docs/whir.md`, "The views proof"). A verifier therefore trusts a `com_W` only as
`ComW` (`src/tabpfn/setup.rs:633-679`), made in one of two ways: from a checkpoint it
committed itself (`ComW::of`), or from published commitments with their views proof
(`ComW::verified`). The views proof is made once at setup (`prove_views_of`,
`src/tabpfn/setup.rs:748`): a transcript seeded with the digest and the commitments
draws a point per tensor, the prover sends every tensor's value there, and the whole
and each part are opened at those points by one batched opening. Under unique decoding
a commitment is to one polynomial per tensor, so that two views of different tensors
agree at a tensor's point with probability at most its variables over `p²`. The
verifier also checks that the parts partition the whole (`src/tabpfn/setup.rs:815-822`).

*`com_KV`* is one tensor `(kv, block, column, key, dim)`, the head-0 keys (`kv = 0`) and
values (`kv = 1`) of every block (`src/tabpfn/setup.rs:507-623`). The last block keeps
the target column only, stored at column `C − 1`, the other columns of that block zero.
Its digest binds `N` and `C` (`com_kv_digest`, `src/tabpfn/setup.rs:532`). *`com_X`* is
one group of two tensors, the features `(row, group, feature)` and the targets
`(row, target)` (`src/tabpfn/offline.rs:54-79`); *`com_R`* and *`com_S`* are those of the
preprocessing (Part 4, Section 4.6). Each boundary of a cut is a group of its own,
except that the four boundaries of one column under the cut by columns are one group
(`boundary_group`, `src/tabpfn/chunk.rs:190`).

*Public inputs* are not committed. The verifier holds them, binds their digest in the
statement, checks their zero padding and evaluates them at their claims
(`src/gkr/proof.rs:428-447`, `src/gkr/proof.rs:1422-1430`). This covers a query's model
inputs or raw row, the one-hot of its target column and the selection of the column
embeddings.

## 8.9 The hash and the transcript

*One hash.* The crate has one hash, BLAKE2s-256 through `blake2s_simd`, which hashes
eight messages at once on AVX2 (`src/hash.rs:1-30`). It serves the Merkle trees of WHIR
and of the trivial commitment, the Fiat-Shamir transcript and the digests of the
statements. A WHIR leaf, a node and a chain link are told apart by the personalisations
`leaf`, `node` and `chain`; every other use is the plain hash. A Merkle digest is four
Goldilocks elements, the 32 bytes read as four little-endian words reduced modulo `p`,
which loses less than `2^-31` of a bit per word. `docs/speed.md`, Section 4, chose it
over Keccak-256 and BLAKE2b: equal on the trees, 2.8 times faster on a transcript round
and 4.7 to 6.9 times faster on the grinding, for 4.1% off a query's prover and 53% off
a chunk's verifier. The proofs are never recursed into, so that a hash of the field
would buy nothing.

*The transcript.* The transcript is a hash chain over BLAKE2s-256, each field element
observed as its 8 canonical bytes (`HashChain`, `src/sumcheck/transcript.rs:69`), behind
our `Transcript` trait (`src/sumcheck/transcript.rs:23`). A label is observed as its
length then its bytes, a claim as its name, point and value. The sumcheck transcripts
of `p3-sumcheck` borrow the same chain for their rounds, and WHIR runs on it too: its
commit phase binds nothing but the root, which the graph binds with `observe` where the
statement places it, and its opening draws its challenges from the chain after the
sweep and absorbs its messages into it (`src/pcs/whir.rs:26-31`). As such, one sequence
of challenges runs through a whole proof, every challenge follows every earlier message,
and an opening replayed from another statement is refused.

Each proof starts its transcript with a label: `zktfm-query` for a query
(`src/main.rs:655`), `zktfm-offline` then the statement digest and the chunk's label for
a chunk of TabPFN v2 (`src/tabpfn/offline.rs:477`), `zktfm-taco-offline` likewise for
TACO (`src/tabpfn/taco_offline.rs:353`), and `zktfm com_W views` for the views proof
(`src/tabpfn/setup.rs:754`). A query observes the digests of `com_W`, `com_KV` and, for a
raw row, `com_S` before the graph's own binding (`observe_digests`,
`src/tabpfn.rs:557`).

*Grinding.* The grinding of WHIR (16 bits per round) and of LogUp (Part 7) searches for
the smallest valid witness rather than the first one a thread meets
(`grind_smallest`, `src/sumcheck/grind.rs:26`). The witness is observed, so that a
search by `find_map_any` made proofs depend on the thread count; the smallest witness is
a function of the transcript alone, and the protocol is unchanged.

## 8.10 The soundness budget

For Fiat-Shamir the figure which matters is round by round: the probability that one
challenge, given what precedes it, lets a false claim through. Every round reaches 100
bits at least (`docs/whir.md`, "Soundness of a proof"):

1. a sumcheck round of degree `d ≤ 3` errs with probability `d / p²`, 126.4 bits; the
   batching of `k` claims and the challenge of a zero-check over `n` variables err with
   probability `k / p²` and `n / p²`, above 110 bits at our sizes;
2. a LogUp instance errs at `α` with probability about `2 · leaves / p²`, and its
   grinding brings each instance to 100 bits; the tuple compression by `β` errs below
   `w / p²` for `w` columns;
3. each error term of WHIR is of 100 bits at least by `p3-whir`'s configuration, and the
   moves and combinations of Sections 8.5 and 8.6 add below `2^-103`.

The union bound over a whole proof is lower, since a proof has many rounds, and the
openings dominate it. `tests/tabpfn.rs::security_budget` computes it from the graphs
(`tests/tabpfn.rs:1144`). With every commitment of a proof opened by one WHIR run, a
query or a block chunk of PhishingWebsites at `N = 1024` runs one opening, 97.6 bits;
the one-time phase cut by blocks runs 12, 94.0 bits; and cut by columns 199, 89.9 bits
(`docs/whir.md`, "Commitments opened together"). The figures of `docs/final.md` (96.0,
91.9 to 92.3 and 88.5 bits) predate the trees and the joint openings. `docs/m8.md`
recommends 110 bits per WHIR term and per LogUp instance, which would give at least 100
bits for any one proof and 96 for the whole phase for openings about 10% larger; the
defaults are still 100 bits. These are union bounds over every opening a prover runs,
not composed more finely, and they are interactive figures, not a proof of the
round-by-round soundness of the compiled protocol, which DeepProve gives for its PIOPs
(Appendix A and B).

*What was removed.* The hiding WHIR, the masked sumchecks of M11 and the hidden weights
of M10a were removed from the code (`1ae1beb`, `0ed2d12`), so that the proofs are
proofs of correct computation, not zero-knowledge.

In the next part, we describe how the one-time phase is cut into chunks and how the
chunks are chained into one statement.
