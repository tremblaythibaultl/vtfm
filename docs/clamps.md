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

## Why

TabPFN is applied to datasets it has never seen, and its clamps were calibrated on
six of them. The 18 evaluation datasets never clip (`sanity.md`), but the verifier
accepts any model input within the input clamp of 19 bits, i.e. up to 64 standard
deviations, and nothing ties a test row to the calibration. Table 1 gives row 0 of
each of the 11 v2 exports with every other model input of the row, i.e. one in two
entries of its feature groups, set to a multiple of the standard deviation. Before this change, a witness existed exactly when nothing clipped.

**Table 1: row 0 of the 11 v2 exports with every other input at k standard
deviations. The same sites clip on every export.**

| k | Sites the model clips | Witness before | Witness after |
|---|---|---|---|
| 4, 8 | none | yes | yes |
| 16 | `block0.feature.out` | no | yes |
| 32 | `block0.feature.out`, the scores of `block0.feature` | no | no |
| 64 | the four linear layers of `block0.feature`, its scores | no | no |

We observe that one outlying value, even at the edge of the input clamp, clips
nothing, and that a row far out on every feature clips the feature attention of
block 0 first. With the proven clamps such a row is proven up to 16 standard
deviations and fails beyond, at the scores, which Section 3.8, item 3, of the plan
leaves unclamped.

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
and an attention to the quotient of its division. The bounds of `hidden::bounds` now
take the quotient as far as the clamp reaches, `b + CLIP_BITS − 2` bits, and apply to
public weights too.

*Soundness.* The identity of a rescale holds over the integers provided both of its
sides are below `2^63`. The quotient is pinned to `b + CLIP_BITS − 2` bits by the
table and the range check, whatever the prover commits, so that the right side is of
at most `b + CLIP_BITS − 1 + s` bits, which `hidden::bounds` checks below the field
for every layer, under public weights as under hidden ones. The quotient of a division
is of at most 26 bits, with attention clamps of at most 18, and its row sum of at
most 29 for N ≤ 4096, so that `O = y · S + ρ` is below `2^56`.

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

## What remains

The proven function still has no clamp at the scores, the residual additions and the
embedding's addition, whose clamps the model applies. A row on which one of them clips
has no witness, which Table 1 shows for the scores from 32 standard deviations on.
Proving the clamp of the scores would cost a second limb to the check of the pairs
beyond the exponential table at 18 of the 36 attention sites, from 54 to 72 limbs
summed over the sites, since that check is sized by the calibrated width of the scores
and the proven clamps of the queries and keys bound the scores by 31 to 35 bits. This
is a trade-off on the dominant cost of the one-time phase, and we do not make it: the
rows it would bring in are far out on every feature at once, which no evaluation run
approaches, and the statement keeps an imperfect completeness there.
Similarly, a LayerNorm whose variance exceeds the 36 bits of `VARIANCE_BITS` has no
witness. The four kinds of site are bounded below the field in every case, so that
none of this is a matter of soundness.
