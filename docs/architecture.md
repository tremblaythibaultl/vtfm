# zktfm: the architecture of the proving system

This document explains the whole of zktfm: what it proves, how the model is quantized,
how a proof is built and checked, where the boundaries between phases and chunks are,
and how the pieces fit together. It follows the organisation of the DeepProve paper
(Gailly et al., `deepprove.pdf` in the repository root), from the statement to the
quantization, the per-operator proofs, the commitments, the distribution and the
evaluation, and it says at each step where zktfm does what DeepProve does and where it
differs. It describes the code of `main` at `8ff21b1`, which is the source of truth;
every claim cites `path:line`, and where an older note disagrees with the code we say
so. The quantization lives in `../quantization_experiments`, which we cite as `qtab/…`
and `scripts/…`.

The document is split into a main file and ten parts:

| Part | File | Contents | DeepProve |
|---|---|---|---|
| 1 | [`architecture/01-statement.md`](architecture/01-statement.md) | the phases, what each proof shows, what is public, committed and digested, the chaining | Sections 3.1, 4 |
| 2 | [`architecture/02-model.md`](architecture/02-model.md) | TabPFN v2 and TACO, the quantization, the deferred semantics v2, fidelity, preprocessing, export | Sections 2.1, 3.2, 4.1 |
| 3 | [`architecture/03-graph.md`](architecture/03-graph.md) | field, tensors, the graph, the sumcheck drivers, the walk of the prover and verifier | Sections 4.2, 4.3; Appendices A.2, B.1 |
| 4 | [`architecture/04-nonlinear.md`](architecture/04-nonlinear.md) | LogUp-GKR, range checks, rescales, clamps, softmax, LayerNorm, GELU, bounds | Sections 4.3.2 to 4.3.5; Appendices A.3, B.2, B.6, B.7, C |
| 5 | [`architecture/05-commitments.md`](architecture/05-commitments.md) | WHIR, boxes, stacks, trees, joint openings, `com_W`, the transcript, the soundness budget | Sections 4.1, 4.2; Appendix A.6 |
| 6 | [`architecture/06-one-time.md`](architecture/06-one-time.md) | the preprocessing proof, phase A, cuts, chunks, boundaries, `--prepare`, `verify-offline`, TACO's one-time phase | Section 4.5 |
| 7 | [`architecture/07-queries.md`](architecture/07-queries.md) | the query, from model inputs or a raw row, batches, reuse of `com_KV` and `com_S` | Section 3.1 |
| 8 | [`architecture/08-performance.md`](architecture/08-performance.md) | memory, parallelism, the measured costs | Section 5 |
| 9 | [`architecture/09-flows.md`](architecture/09-flows.md) | a query and a one-time phase, call by call | Figure 2 |
| 10 | [`architecture/10-modules.md`](architecture/10-modules.md) | every source file | |

## Overview

zktfm proves the inference of the integer-quantized tabular foundation models
TabPFN v2 and TACO. A tabular foundation model predicts the class of a test row from a
whole training set given in context, with no training. Its expensive part is the
attention between the rows of the training set, which is quadratic in their number `N`
and independent of the test row. As such, we split each statement in three: a setup
which commits the parameters once per checkpoint; a one-time phase which proves, once
per training set, the preprocessing of the raw training rows and the cache of keys and
values the test rows read; and queries, which prove the logits of a test row against
that cache. A verifier of queries trusts the digest of the cache which the verifier of
the one-time phase returned.

The proof system is a GKR over tensors, in the sense of zkLLM, zkGPT and DeepProve:
the prover walks a graph of tensor operations backwards, and every operation reduces a
claim on its output to claims on its inputs with one sumcheck. Matrix products use
Thaler's sumcheck, non-linearities use lookups proven by LogUp-GKR, rescales use
committed remainders and range checks, and the claims which reach committed tensors are
opened by WHIR. Everything runs over Goldilocks, `p = 2^64 − 2^32 + 1`, with challenges
in its quadratic extension, and every hash is BLAKE2s-256.

We prove the integer function exactly. The model is the deferred semantics v2: queries
and keys at 8 fractional bits, unrescaled scores indexing an exponential table of
`2^16` entries, and the softmax division deferred from the attention pairs to the
attention outputs. It agrees with the float model on 99.959% of 109,836 test
predictions over 216 runs, 99.964% with the fixed-point preprocessing, and TACO's
integer version on 99.958% (Part 2). The proven function has the clamps of the linear
layers and attention outputs proven, and no clamp at the scores, the residuals, the
embedding's addition and wide variances, which never clip on the evaluation runs.

At `aca4a28`, a TACO query proves in 1.5 to 1.6 s on 16 threads, with a proof of 1.5 MB
verified in 0.17 s, at every `N` from 1024 to 8192, and TACO's one-time phase at
`N = 8192` takes 711 s on 6 nodes for 329 MB of proofs verified in 1.2 s. A TabPFN v2
query at `N = 2048` proves in 3.0 s (Part 8, `docs/bench.md`, Table 1).

## Technical overview

We give the key ideas in the order of DeepProve's Section 3, each with the part which
details it.

*Certification by phases* (Part 1). DeepProve proves a whole sequence of tokens in one
pass so that it never proves a KV cache. A tabular model has the opposite shape: its
cache depends on the training set alone, which is fixed for many queries. We therefore
prove the cache once, in the one-time phase, commit it as `com_KV`, and make every query
read it. A query's graph is that of one test row, about 3,700 nodes, and its item
attention has `6 · C · N` pairs rather than `6 · C · N²`. TACO compresses the cache to
`⌈N r / 100⌉` keys, which makes a query nearly independent of `N`.

*Accurate integer inference* (Part 2). Weights have one power-of-two scale per output
channel, brought to one shift per layer at export, so that a requantization is a right
shift whose proof is a committed remainder. Every non-linearity is a public table or an
advice checked by inequalities: the exponential and GELU are tables, the LayerNorm's
reciprocal square root is a witness checked by `r² m ≤ 4^31 < (r + 1)² m`, the softmax
maximum is a witness checked by a lookup and a vanishing product, and every division is
a quotient and a remainder. No float is ever proven, and the model runs bit-exactly in
Rust and in Python.

*Efficient proving* (Parts 3 and 4). A statement is a graph whose nodes are tensors
seen as multilinear polynomials over the bits of their padded axes. Five edges (linear
combinations with broadcasts and placements, element-wise products, batched matrix
products, sums over an axis, relabelings) and two kinds of constraint (zero-checks,
vanishing products) express every operation; sums and relabelings cost no sumcheck at
all. The lookups of a proof are grouped into one LogUp instance per table, whose sites
are stacked into fraction trees of at most `2^22` leaves, built above their leaves and
reduced one at a time. The quotients of rescales are reduced through in the one-time
phase rather than committed, and the exponential of a large softmax is looked up in
one wide table, so that a pair commits two values and makes two lookups.

*Commitments* (Part 5). Committed tensors are zero off their real positions by
construction: WHIR commits their real boxes only, packed into stacks of `2^24`. The
stacks of a commitment share Merkle trees with chained leaves, and every commitment a
proof opens is opened by one WHIR run on a random combination of all its claimed
stacks. The advice is committed lean and recommitted at the opening. These steps took
the proofs of TACO's one-time phase at `N = 8192` from 3.25 GB to 329 MB.

*Distribution* (Part 6). As in DeepProve's Section 4.5, the one-time phase is cut into
chunks, by blocks or, within a block, by columns of the item attention. Every boundary
between two chunks is committed once in the statement, its producer proves it equal to
what it computes, and every chunk is proven in its own transcript seeded with the
statement digest and its label. The chunks then run as independent processes on as
many nodes as their memory needs, against a statement prepared once per node.

## Notation

We let `F = F_p` with `p = 2^64 − 2^32 + 1` denote Goldilocks and `K = F[X]/(X² − 7)` its
quadratic extension, `|K| ≥ 2^127.99`. For `r, x` of `n` coordinates,
`eq(r, x) = Π_i (r_i x_i + (1 − r_i)(1 − x_i))`, and `T̃` denotes the multilinear
extension of a tensor `T` over the bits of its padded axes. We write `N` for the training
rows, `G` for the feature groups, `C = G + 1` for the columns of a row, `E = 192` for the
lanes, `H = 6` heads of `D = 32` lanes, `L = 12` blocks, `X = 768` for the MLP width,
`f = 12` for the fractional bits of the stream, `K` for the rows TACO keeps of a shard
and `K_tot` for its context. `com_·` denotes a commitment and `d(·)` its digest. A
*claim* is a named tensor, a point of `K^n` and a value. A *site* is a set of lookups of
one layout into one table; an *instance* is one table and its sites. A *chunk* is the
part of the one-time phase one proof covers and a *boundary* a tensor one chunk
produces and another reads.

## Comparison with DeepProve

Table 1 compares the two systems technique by technique. DeepProve proves GPT-2 and
Gemma 3 inference over Goldilocks with BaseFold or BN254 with HyperKZG; zktfm proves
TabPFN v2 and TACO over Goldilocks with WHIR. Both are GKR-style provers over tensor
operations with sumchecks for linear algebra and LogUp-GKR for lookups, so most rows
differ in degree rather than in kind.

**Table 1: zktfm against DeepProve, technique by technique.**

| Technique | DeepProve | zktfm | Where |
|---|---|---|---|
| Statement | the whole output sequence certified by one inference over input and output tokens | three phases: setup, one-time phase per training set, queries against a committed cache | Part 1 |
| KV cache | avoided, re-running the sequence | committed as `com_KV`, proven once by phase A, read by every query | Parts 6, 7 |
| Model | GPT-2 (124M), Gemma 3 (270M), autoregressive | TabPFN v2 and TACO (about 7M per network), row and column attention | Part 2 |
| Field | Goldilocks (BaseFold) or BN254 (HyperKZG) | Goldilocks, challenges in its quadratic extension | Part 3 |
| Quantization | affine symmetric, per-tensor real scales, 8 to 12 bits, calibration set, clamping, outlier smoothing by rotations, mixed precision | symmetric per-channel power-of-two weight scales (16 bits) brought to one shift per layer, static fractional bits per site, calibrated per-site clamps, no smoothing | Part 2 |
| Requantization | fixed-point multiplier, shift, decomposition into `k`-bit chunks, range-checked low chunks | floor shift, committed quotient (or reduced through) and remainder, remainder in limbs of 18 to 22 bits | Part 4, 4.4 |
| Delayed requantization | merged with the next non-linearity | scores unrescaled into the exponential's index; softmax division deferred to the outputs | Parts 2, 4 |
| Clamping | ZeroOut/SgnOut indicators per high chunk, sumcheck | one high part `u`, a lookup of `(u, hi, lo)` in a 10-bit table, one element-wise product | Part 4, 4.5 |
| Matrix product | Thaler's sumcheck, batched (Protocols 3, 4) | Thaler's sumcheck batched over an instance axis, instances grouped by powers of two, shared operands broadcast | Part 3, 3.4 |
| Embedding | one-hot sparse matrix product | linear layers on public inputs, column embeddings by a public selection | Part 7 |
| Softmax | zkLLM's shift `Z`, exponential lookup, row sums checked approximately against `Quant(1.0)` | exact: committed maximum by lookup and vanishing product, exponential by table (select or wide table), row sum free, exact floor division per output | Part 4, 4.6 |
| Argmax | range check and grand product | the softmax maximum uses the same two facts; the final argmax is the verifier's, on public logits | Parts 4, 7 |
| LayerNorm / RMSNorm | no root or inverse proven; output checked up to an error bound on its sum of squares | exact integer LayerNorm: mean and variance with remainders, even exponent and mantissa, `rsqrt` by two 46-bit differences, fixed output shift | Part 4, 4.7 |
| GELU | lookup merged with requantization | one table of `2^20` rows on the clamped quotient | Part 4, 4.7 |
| Lookups | LogUp-GKR, batched, decomposable tables | LogUp-GKR, one instance per table, sites stacked, trees above their leaves, grinding before `α`, padded tables repeat their last row | Part 4, 4.1 to 4.2 |
| Range checks | decomposition into chunks | limbs with a top limb in its own table; signed ranges by offset tables | Part 4, 4.3 |
| Tables | public | small tables public; the exponential and GELU columns committed under `com_W`; wide tables public | Part 4, 4.9 |
| Padding | padding matrix proven by a product | never committed: real boxes only, masks in closed form | Parts 3, 5 |
| Claim batching | aggregated across layers, one batched opening | random linear combination per tensor; one WHIR run for every commitment of a proof | Parts 3, 5 |
| Polynomial commitment | BaseFold or HyperKZG | WHIR, unique decoding, rate 1/2, folding `2^4`, 16 bits of grinding, stacks of `2^24` in shared trees | Part 5 |
| Model commitment | one batch commitment or one per tensor | `com_W` in two views, whole and parts, related by a views proof; digest binds the metadata | Part 5, 5.8 |
| Hash, Fiat-Shamir | that of Scroll's Ceno library, not detailed in the paper | BLAKE2s-256 for trees, transcript and digests; one hash chain through a proof; deterministic grinding | Part 5, 5.9 |
| Soundness | round-by-round knowledge soundness proven per PIOP | 100 bits per round by construction; union bound of 97.6 bits per proof, 94.0 for the phase cut by blocks | Part 5, 5.10 |
| Distribution | consecutive layers per worker, inputs and outputs committed, one round with a coordinator | chunks by block or by column, boundaries committed once under a statement digest, independent transcripts, no coordinator | Part 6 |
| Preprocessing of inputs | tokens are public | raw rows committed, fixed-point preprocessing proven (imputation, standardisation, indicators, targets, clamps) | Parts 2, 6 |
| Zero-knowledge | not implemented | removed (hiding WHIR and hidden weights existed until `1ae1beb`, `0ed2d12`) | Part 5 |
| GPU | not used | tried on H100 and dropped as slower | Part 8 |

We observe two systematic differences. First, DeepProve accepts tolerances where an
exact relation is costly (the softmax row sums, the norms), while we prove the exact
integer function and pay with divisions per output and LayerNorm witnesses per token;
this is what makes the committed cache a function of the training set entry by entry.
Second, most of our engineering is in the commitment layer, since our committed advice
grows as `N²` and a hash-based scheme has no homomorphism to fold openings; the trees of
stacks and the joint openings are our answer to that.

## Where the notes and the code disagree

The code is the reference throughout. The older notes, each written at its milestone,
disagree with it as follows:

1. `docs/gkr.md` lists four edges; the code has a fifth, `Relabel`
   (`src/gkr/graph.rs:76`);
2. `docs/plan.md`, Section 3.8, item 3, `src/tabpfn/query.rs:22-26` and the comment of
   `Arith::mlp` (`src/tabpfn/arith.rs:657-658`) say the linear layers before a GELU have
   no clamp; since `docs/clamps.md`, every linear layer is clamped by a proven clamp
   (`src/tabpfn/arith.rs:324`);
3. `docs/m9.md` says in places that the preprocessing graph refuses `N` past 4096; the
   code takes up to 8192 rows, the grid one bit coarser above 4096
   (`src/tabpfn/prep.rs:65-67`);
4. `docs/semantics.md`, addendum, says the export of v2 is not written and the loader
   knows v1 only; both exist (`docs/model.md`, "The v2 semantics"), and since
   `8ff21b1` the loader knows v2 only, as the header of `docs/semantics.md` says;
5. `docs/final.md` gives union bounds of 96.0, 91.9 to 92.3 and 88.5 bits and proof
   sizes from before the trees of stacks and the joint openings; `docs/whir.md` and
   `docs/bench.md` give the current ones;
6. `docs/final.md`, `docs/t2.md`, `docs/t3.md` and `docs/m10.md` describe `--zk`,
   `--hidden` and the hiding commitment, which the code no longer has, as their own
   headers say; `docs/m11.md`, which described nothing else, was removed (tag
   `m11-final`);
7. `docs/gkr.md`, `docs/sumcheck.md`, `docs/logup.md`, `docs/whir.md`, `docs/m10.md`
   and `docs/plan.md` name the subcommands `prove-toy` and `bench`, the scaled range
   lookup, the ensembles and the tests which only measured WHIR's costs, all removed
   in `8ff21b1`; each says so where it names them, and its numbers stand as measured;
8. in `../quantization_experiments`, `docs/fixed_point.md`, `docs/summary.md`,
   `docs/report.md` and `docs/two_phase.md` describe `big-field` and `small-field`, with
   one format per component, a score rescale, a per-pair division, tables of at most
   4096 entries and no fixed-point preprocessing; the exported `zktfm-v2` and
   `taco-qk10-v2w` differ on every one of these points (`qtab/qconfig.py:321-376`,
   `qtab/intprep.py`).

## What remains open

The statement leaves a few things out, which the parts state where they arise. TACO is
proven on one shard (`N ≤ N_max`). The scores, residuals, embedding addition and
variances beyond 36 bits keep no proven clamp, so that a row far out on every feature
has no witness. The selection and recoding of the columns and the encoding of the float
cells stay outside the statement. The soundness figures are union bounds at 100 bits per
term; `docs/m8.md` recommends 110. The proofs are not zero-knowledge.
