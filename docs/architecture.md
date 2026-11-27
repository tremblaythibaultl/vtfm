# zktfm: the architecture of the proving system

This document explains the whole of zktfm: what it proves, the machine-learning model it
proves, how that model is made into integers, how a proof is built and checked, where
the boundaries between phases and chunks are, and how the pieces fit together. It is
written for a reader at home with sumcheck, GKR, LogUp, polynomial commitments and
Fiat-Shamir, but with no background in machine learning. As such, its first four parts
build the model from zero (a primer on transformers and TabPFN v2), then the
fixed-point arithmetic and its proof obligations, then the integer model operator by
operator, then the preprocessing of the inputs, each with small worked examples checked
against the code. The cryptographic parts follow, briefer on standard material and
precise on zktfm's own constructions.

It describes the code of `main` at `80c5d50`, whose code is that of `8ff21b1`, and the
code is the source of truth: every claim cites `path:line`, and where an older note
disagrees with the code we say so. The quantization lives in `../quantization_experiments`,
which we cite as `qtab/…` and `scripts/…`. The comparison with DeepProve (Gailly et al.,
`deepprove.pdf` in the repository root) is kept at each step where it helps, but it is
secondary to understanding.

## Contents

The document is split into this main file and thirteen parts. Parts 1 to 4 are the
model and its integers, Part 5 the statement, Parts 6 to 8 the proof system, Parts 9
and 10 the two kinds of proof, Parts 11 to 13 the costs and the code.

| Part | File | Contents | DeepProve |
|---|---|---|---|
| 1 | [`architecture/01-primer.md`](architecture/01-primer.md) | primer: tabular classification, linear layers, attention and heads, LayerNorm, MLP and GELU, TabPFN v2 from a table to tokens, phase A and phase B, the cache, TACO | Section 2.1 |
| 2 | [`architecture/02-fixed-point.md`](architecture/02-fixed-point.md) | fixed-point numbers, products, rescales with their remainders, range checks, clamps and their calibration, tables and index shifts, divisions, inequalities, the maximum, why each relation is sound modulo `p` | Sections 2.1, 4.1, 4.3.2 |
| 3 | [`architecture/03-integer-model.md`](architecture/03-integer-model.md) | the integer model `zktfm-v2`: formats, weights and shifts, the linear layer, the attention with its unrescaled scores, exponential table and deferred division, the LayerNorm, GELU, the clamps, the widths, fidelity, TACO, the export | Sections 3.2, 4.1 |
| 4 | [`architecture/04-preprocessing.md`](architecture/04-preprocessing.md) | the fixed-point preprocessing: the raw grid and its schema, the statistics, the model inputs, a worked example, its proof, a query from its raw row | none |
| 5 | [`architecture/05-statement.md`](architecture/05-statement.md) | the phases, what each proof shows, what is public, committed and digested, the chaining | Sections 3.1, 4 |
| 6 | [`architecture/06-graph.md`](architecture/06-graph.md) | field, tensors, the graph, the commit policy, the sumcheck drivers, the walk of the prover and verifier | Sections 4.2, 4.3; Appendices A.2, B.1 |
| 7 | [`architecture/07-nonlinear.md`](architecture/07-nonlinear.md) | LogUp-GKR, stacked and lean fraction trees, range checks and limbs, rescales, proven clamps, softmax with the wide table, LayerNorm, GELU, bounds, tables | Sections 4.3.2 to 4.3.5; Appendices A.3, B.2, B.6, B.7, C |
| 8 | [`architecture/08-commitments.md`](architecture/08-commitments.md) | WHIR, boxes, stacks, trees of stacks, joint openings, lean commitments, `com_W`, the transcript, the soundness budget | Sections 4.1, 4.2; Appendix A.6 |
| 9 | [`architecture/09-one-time.md`](architecture/09-one-time.md) | the one-time phase: the preprocessing proof, phase A as graphs, cuts, chunks, boundaries, `--prepare`, `verify-offline`, TACO's one-time phase | Section 4.5 |
| 10 | [`architecture/10-queries.md`](architecture/10-queries.md) | the query, from model inputs or a raw row, batches, reuse of `com_KV` and `com_S` | Section 3.1 |
| 11 | [`architecture/11-performance.md`](architecture/11-performance.md) | memory, parallelism, the measured costs | Section 5 |
| 12 | [`architecture/12-flows.md`](architecture/12-flows.md) | a query and a one-time phase, call by call | Figure 2 |
| 13 | [`architecture/13-modules.md`](architecture/13-modules.md) | every source file | |

*Reading paths.* A reader new to machine learning reads Parts 1 to 5 in order; each of
them says at its start what it assumes. A reader who wants only the statement and the
proof system can read Part 5, then Parts 6 to 10, and come back to Parts 2 and 3 when a
relation needs its reason. Part 2 is the hinge: every relation of the model's proof is
one of the tools of its Table 2.1.

## Overview

zktfm proves the inference of the integer-quantized tabular foundation models TabPFN v2
and TACO. A tabular foundation model predicts the class of a test row from a whole
training set given in context, with no training (Part 1). Its expensive part is the
attention between the rows of the training set, which is quadratic in their number `N`
and independent of the test row. As such, we split each statement in three: a setup
which commits the parameters once per checkpoint; a one-time phase which proves, once
per training set, the preprocessing of the raw training rows and the cache of keys and
values the test rows read; and queries, which prove the logits of a test row against
that cache. A verifier of queries trusts the digest of the cache which the verifier of
the one-time phase returned (Part 5).

The proof system is a GKR over tensors, in the sense of zkLLM, zkGPT and DeepProve: the
prover walks a graph of tensor operations backwards, and every operation reduces a
claim on its output to claims on its inputs with one sumcheck. Matrix products use
Thaler's sumcheck, non-linearities use lookups proven by LogUp-GKR, rescales use
committed remainders and range checks, and the claims which reach committed tensors are
opened by WHIR. Everything runs over Goldilocks, `p = 2^64 − 2^32 + 1`, with challenges
in its quadratic extension, and every hash is BLAKE2s-256.

We prove the integer function exactly. Every real number of the model is an integer
with a static number of fractional bits, every rescale is a right shift that rounds
down, and every non-linear function is a table or a witness checked by inequalities
(Part 2). The model is the deferred semantics v2 (Part 3): queries and keys at 8
fractional bits, so that their products, the scores, index an exponential table of
`2^16` entries with no rescale, and the softmax division deferred from the attention
pairs to the attention outputs. It agrees with the float model on 99.959% of 109,836
test predictions over 216 runs, 99.964% with the fixed-point preprocessing (Part 4), and
TACO's integer version on 99.949% (Part 3, Section 3.11). The clamps of the linear
layers and attention outputs are proven. The scores, the residual sums, the embedding's
sum and the LayerNorm outputs have no clamp in the proven function. Their widths are
the worst case of their operands, which no input reaches, so that every input the
verifier accepts has a witness there (`docs/clamps.md`, "Worst-case widths").

At `8cbfde9`, a TACO query proves in 1.6 s on 16 threads, with a proof of 1.5 MB
verified in 0.17 to 0.19 s, at every `N` from 1024 to 8192, and TACO's one-time phase at
`N = 8192` takes 708 s on 6 nodes for 329 MB of proofs verified in 1.2 s. At `aca4a28`,
a TabPFN v2 query at `N = 2048` proves in 3.0 s (Part 11, `docs/bench.md`, Table 1).

## Technical overview

We give the key ideas in the order of DeepProve's Section 3, each with the part which
details it.

*Certification by phases* (Parts 1 and 5). DeepProve proves a whole sequence of tokens
in one pass so that it never proves a KV cache. A tabular model has the opposite shape:
its cache depends on the training set alone, which is fixed for many queries. We
therefore prove the cache once, in the one-time phase, commit it as `com_KV`, and make
every query read it. A query's graph is that of one test row, about 3,700 nodes, and
its item attention has `6 · C · N` pairs rather than `6 · C · N²`. TACO compresses the
cache to `⌈N r / 100⌉` keys, which makes a query nearly independent of `N`.

*Accurate integer inference* (Parts 2, 3 and 4). Weights have one power-of-two scale
per output channel, brought to one shift per layer at export, so that a requantization
is a right shift whose proof is a committed remainder. Every non-linearity is a public
table or an advice checked by inequalities: the exponential and GELU are tables, the
LayerNorm's reciprocal square root is a witness checked by `r² m ≤ 4^31 < (r + 1)² m`,
the softmax maximum is a witness checked by a lookup and a vanishing product, and every
division is a quotient and a remainder. The preprocessing of the raw rows is in fixed
point too, so that the model inputs and the statistics every query reads are proven
functions of the committed rows. No float is ever proven, and the model runs
bit-exactly in Rust and in Python.

*Efficient proving* (Parts 6 and 7). A statement is a graph whose nodes are tensors
seen as multilinear polynomials over the bits of their padded axes. Five edges (linear
combinations with broadcasts and placements, element-wise products, batched matrix
products, sums over an axis, relabelings) and two kinds of constraint (zero-checks,
vanishing products) express every operation; sums and relabelings cost no sumcheck at
all. The lookups of a proof are grouped into one LogUp instance per table, whose sites
are stacked into fraction trees of at most `2^22` leaves, built above their leaves and
reduced one at a time. The quotients of rescales are reduced through in the one-time
phase rather than committed, and the exponential of a large softmax is looked up in
one wide table, so that a pair commits two values and makes two lookups.

*Commitments* (Part 8). Committed tensors are zero off their real positions by
construction: WHIR commits their real boxes only, packed into stacks of `2^24`. The
stacks of a commitment share Merkle trees with chained leaves, and every commitment a
proof opens is opened by one WHIR run on a random combination of all its claimed
stacks. The advice is committed lean and recommitted at the opening. These steps took
the proofs of TACO's one-time phase at `N = 8192` from 3.25 GB to 329 MB.

*Distribution* (Part 9). As in DeepProve's Section 4.5, the one-time phase is cut into
chunks, by blocks or, within a block, by columns of the item attention. Every boundary
between two chunks is committed once in the statement, its producer proves it equal to
what it computes, and every chunk is proven in its own transcript seeded with the
statement digest and its label. The chunks then run as independent processes on as
many nodes as their memory needs, against a statement prepared once per node.

## Notation

Table 0.1 collects the symbols, with the part which defines each. A symbol is also
defined at its first use in each part.

**Table 0.1: notation.**

| Symbol | Meaning | Defined in |
|---|---|---|
| `F`, `K` (classes) | features of a table, classes of its labels (`K ≤ 10`) | Part 1, 1.1 |
| `N`, `M` | training rows, test rows | Part 1, 1.1 |
| `G`, `C` | feature groups `⌈F/2⌉`, columns `C = G + 1` of a row (groups and the target) | Part 1, 1.5 |
| `E`, `H`, `D` | lanes of a token (192), heads (6), lanes per head (32) | Part 1, 1.3 |
| `L`, `X` | blocks (12), hidden width of the MLP (768) | Part 1, 1.4 |
| `q`, `k`, `v`, `s`, `e` | query, key, value, score, exponential of the attention | Part 1, 1.3; Part 3, 3.5 |
| `ι` | indicator code of a cell: 0 finite, −2 NaN, 2 `+∞`, 4 `−∞` | Part 1, 1.1 |
| `T` | test target code `⌈Σ y / N⌉` | Part 1, 1.5; Part 4, 4.3 |
| `r` (TACO), `N_max`, `K`, `K_tot` | compression rate in percent, largest shard, rows kept of a shard, context of the predictor | Part 1, 1.7 |
| `f`, `b` | fractional bits and width (signed bits) of a format | Part 2, 2.1 |
| `s` (rescale), `q`, `r` (remainder) | shift of a rescale, its quotient and remainder | Part 2, 2.3 |
| `u`, `hi`, `lo`, `CLIP_BITS` | high part and selectors of a proven clamp, 10 bits of `u` | Part 2, 2.5 |
| `h`, `ρ`, `σ_e` | index of the exponential table, its remainder, its shift (7, or 11 in TACO's compressor) | Part 3, 3.5 |
| `S`, `O`, `y` | row sum of exponentials, weighted sum, attention output | Part 3, 3.5 |
| `μ`, `V`, `ε`, `m`, `s` (LayerNorm), `r` (rsqrt) | mean, variance plus `ε = 168`, mantissa and even exponent, reciprocal square root at 31 bits | Part 3, 3.6 |
| `g_c`, `g_max` | power-of-two exponent of channel `c`, largest of its layer | Part 3, 3.2 |
| `e_f`, `m`, `μ`, `Q`, `D'`, `κ`, `h` (preprocessing) | grid exponent of feature `f`, imputation value, mean, sum of squares, divisor, `2/u`, divisor shift 5 | Part 4 |
| `p`, `F_p`, `K` (field) | Goldilocks `2^64 − 2^32 + 1`, its quadratic extension `F_p[X]/(X² − 7)`, `|K| ≥ 2^127.99` | Part 6, 6.1 |
| `eq(r, x)`, `T̃` | `Π_i (r_i x_i + (1 − r_i)(1 − x_i))`, multilinear extension of a tensor over the bits of its padded axes | Part 6, 6.1 |
| `com_·`, `d(·)` | a commitment and its digest | Part 5, 5.3 |
| `com_W`, `com_R`, `com_X`, `com_S`, `com_KV` | parameters, raw rows, model inputs, statistics, cache | Part 5, 5.3 |
| claim | a named tensor, a point of `K^n` and a value | Part 6, 6.3 |
| site, instance | lookups of one layout into one table; one table and its sites | Part 7, 7.1 |
| chunk, cut, boundary | the part of the one-time phase one proof covers, the split into chunks, a tensor one chunk produces and another reads | Part 9, 9.3 |

The letters `K`, `m`, `r`, `s` and `h` each have two meanings, which their context
always tells apart; where two meet in one paragraph, we name the quantity in words.

## Comparison with DeepProve

Table 0.2 compares the two systems technique by technique. DeepProve proves GPT-2 and
Gemma 3 inference over Goldilocks with BaseFold or BN254 with HyperKZG; zktfm proves
TabPFN v2 and TACO over Goldilocks with WHIR. Both are GKR-style provers over tensor
operations with sumchecks for linear algebra and LogUp-GKR for lookups, so that most rows
differ in degree rather than in kind.

**Table 0.2: zktfm against DeepProve, technique by technique.**

| Technique | DeepProve | zktfm | Where |
|---|---|---|---|
| Statement | the whole output sequence certified by one inference over input and output tokens | three phases: setup, one-time phase per training set, queries against a committed cache | Part 5 |
| KV cache | avoided, re-running the sequence | committed as `com_KV`, proven once by phase A, read by every query | Parts 1, 9, 10 |
| Model | GPT-2 (124M), Gemma 3 (270M), autoregressive | TabPFN v2 and TACO (about 7M per network), attention across features and across rows | Part 1 |
| Field | Goldilocks (BaseFold) or BN254 (HyperKZG) | Goldilocks, challenges in its quadratic extension | Part 6 |
| Quantization | affine symmetric, per-tensor real scales, 8 to 12 bits, calibration set, clamping, outlier smoothing by rotations, mixed precision | symmetric per-channel power-of-two weight scales (16 bits) brought to one shift per layer, static fractional bits per site, calibrated per-site clamps, no smoothing | Parts 2, 3 |
| Requantization | fixed-point multiplier, shift, decomposition into `k`-bit chunks, range-checked low chunks | floor shift, committed quotient (or reduced through) and remainder, remainder in limbs of 18 to 22 bits | Part 2, 2.3; Part 7, 7.4 |
| Delayed requantization | merged with the next non-linearity | scores unrescaled into the exponential's index; softmax division deferred to the outputs | Part 3, 3.5 |
| Clamping | ZeroOut/SgnOut indicators per high chunk, sumcheck | one high part `u`, a lookup of `(u, hi, lo)` in a 10-bit table, one element-wise product | Part 2, 2.5; Part 7, 7.5 |
| Matrix product | Thaler's sumcheck, batched (Protocols 3, 4) | Thaler's sumcheck batched over an instance axis, instances grouped by powers of two, shared operands broadcast | Part 6, 6.4 |
| Embedding | one-hot sparse matrix product | linear layers on public inputs, column embeddings by a public selection | Part 3, 3.8; Part 10 |
| Softmax | zkLLM's shift `Z`, exponential lookup, row sums checked approximately against `Quant(1.0)` | exact: committed maximum by lookup and vanishing product, exponential by table (select or wide table), row sum free, exact floor division per output | Part 3, 3.5; Part 7, 7.6 |
| Argmax | range check and grand product | the softmax maximum uses the same two facts; the final argmax is the verifier's, on public logits | Parts 7, 10 |
| LayerNorm / RMSNorm | no root or inverse proven; output checked up to an error bound on its sum of squares | exact integer LayerNorm: mean and variance with remainders, even exponent and mantissa, `rsqrt` by two 46-bit differences, fixed output shift | Part 3, 3.6; Part 7, 7.7 |
| GELU | lookup merged with requantization | one table of `2^20` rows on the clamped quotient | Part 3, 3.7; Part 7, 7.7 |
| Lookups | LogUp-GKR, batched, decomposable tables | LogUp-GKR, one instance per table, sites stacked, trees above their leaves, grinding before `α`, padded tables repeat their last row | Part 7, 7.1 to 7.2 |
| Range checks | decomposition into chunks | limbs with a top limb in its own table; signed ranges by offset tables | Part 2, 2.4; Part 7, 7.3 |
| Tables | public | small tables public; the exponential and GELU columns committed under `com_W`; wide tables public | Part 7, 7.9 |
| Padding | padding matrix proven by a product | never committed: real boxes only, masks in closed form | Parts 6, 8 |
| Claim batching | aggregated across layers, one batched opening | random linear combination per tensor; one WHIR run for every commitment of a proof | Parts 6, 8 |
| Polynomial commitment | BaseFold or HyperKZG | WHIR, unique decoding, rate 1/2, folding `2^4`, 16 bits of grinding, stacks of `2^24` in shared trees | Part 8 |
| Model commitment | one batch commitment or one per tensor | `com_W` in two views, whole and parts, related by a views proof; digest binds the metadata | Part 8, 8.8 |
| Hash, Fiat-Shamir | that of Scroll's Ceno library, not detailed in the paper | BLAKE2s-256 for trees, transcript and digests; one hash chain through a proof; deterministic grinding | Part 8, 8.9 |
| Soundness | round-by-round knowledge soundness proven per PIOP | 100 bits per round by construction; union bound of 97.6 bits per proof, 94.0 for the phase cut by blocks | Part 8, 8.10 |
| Distribution | consecutive layers per worker, inputs and outputs committed, one round with a coordinator | chunks by block or by column, boundaries committed once under a statement digest, independent transcripts, no coordinator | Part 9 |
| Preprocessing of inputs | tokens are public | raw rows committed, fixed-point preprocessing proven (imputation, standardisation, indicators, targets, clamps) | Part 4 |
| Zero-knowledge | not implemented | removed (hiding WHIR and hidden weights existed until `1ae1beb`, `0ed2d12`) | Part 8 |
| GPU | not used | tried on H100 and dropped as slower | Part 11 |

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
3. `docs/semantics.md`, addendum, says the export of v2 is not written and the loader
   knows v1 only; both exist (`docs/model.md`, "The v2 semantics"), and since
   `8ff21b1` the loader knows v2 only (`src/model/export.rs:273-292`), as the header of
   `docs/semantics.md` says;
4. `docs/final.md` gives union bounds of 96.0, 91.9 to 92.3 and 88.5 bits and proof
   sizes from before the trees of stacks and the joint openings; `docs/whir.md` and
   `docs/bench.md` give the current ones;
5. `docs/final.md`, `docs/t2.md`, `docs/t3.md` and `docs/m10.md` describe `--zk`,
   `--hidden` and the hiding commitment, which the code no longer has, as their own
   headers say; `docs/m11.md`, which described nothing else, was removed (tag
   `m11-final`);
6. `docs/gkr.md`, `docs/sumcheck.md`, `docs/logup.md`, `docs/whir.md`, `docs/m10.md`
   and `docs/plan.md` name the subcommands `prove-toy` and `bench`, the scaled range
   lookup, the ensembles and the tests which only measured WHIR's costs, all removed
   in `8ff21b1`; each says so where it names them, and its numbers stand as measured;
7. in `../quantization_experiments`, `docs/fixed_point.md`, `docs/summary.md`,
   `docs/report.md` and `docs/two_phase.md` describe `big-field` and `small-field`,
   with one format per component, a score rescale, a per-pair division, tables of at
   most 4096 entries and no fixed-point preprocessing; the exported `zktfm-v2` and
   `taco-qk10-v2w` differ on every one of these points (`qtab/qconfig.py:321-376`,
   `qtab/intprep.py`).

## What remains open

The statement leaves a few things out, which the parts state where they arise. TACO is
proven on one shard (`N ≤ N_max`). The preprocessing proof range-checks the training
cells to the input clamp where the model clamps them, so that a training set with a
cell beyond that clamp has no witness, which a feature with one outlying cell reaches
from about 4096 rows (`docs/clamps.md`, "What remains"). The selection and recoding of
the columns and the encoding of the float cells stay outside the statement. The soundness figures are union bounds at 100 bits per
term; `docs/m8.md` recommends 110. The proofs are not zero-knowledge.
