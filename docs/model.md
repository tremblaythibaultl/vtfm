# The integer model (M1)

This note closes milestone M1 of `docs/plan.md`. The module `model` runs phase A,
phase B and the one-shot pass of the v1 semantics on `i64`. Its trace is
bit-identical to the Python trace on every operation of the small case and of the
six evaluation runs exported at M0. The code is `src/model/ops.rs` for the
primitives, `src/model/forward.rs` for the forward pass, `src/model/trace.rs` for
the trace sinks, `src/model/tensor.rs` for the tensors and `src/model/check.rs` for
the checks which the tests and the tool share. The tests are
`tests/model.rs` and the unit tests of the modules, and the tool is the subcommand
`check-model` of `src/main.rs`. Every number below comes from
`cargo run --release -- check-model --widths widths.csv` and from
`cargo test --release -- --ignored`, run on the development machine, an Apple M3
with 8 cores, against the exports of `../quantization_experiments/exports`.

## The module

`ops` has one method per primitive of the Python `ops` object, i.e. `input`,
`linear`, `add`, `scores`, `softmax`, `attend`, `gelu` and `layernorm`. They are
called under the same site names, so that the trace of a phase is comparable entry
by entry. Each method
computes on `i64` with checked arithmetic, which panics naming the site on any
overflow, in every build profile and not only in tests. The methods which the
Python clamps read the calibrated width of their site in the parameter file, clamp
by saturation and count the values changed; a site without a width is an error, not
an unclamped site. Every method records the widest value of its site before the
clamp. It also records the intermediate values which size the prover's relations:
the accumulator of a matrix product, the row sum and max − score of a softmax, the
sum of squares, the variance and the product of a LayerNorm. The output of every method
then goes to a trace sink.

Three places decide the rounding of negative values and follow the Python exactly:
the rescale of a negative accumulator is an arithmetic shift, i.e. rounds down; the
mean of the LayerNorm is a floor division of a signed total; and the exponent of the
variance is rounded up to the next even value, which for a negative exponent is
toward zero. The reciprocal square root is the exact ⌊2³¹ / √m⌋ by an integer square
root, with the mantissa m in [2²², 2²⁴). The exponential and GELU tables are read
from the parameter file, with an index beyond the exponential table reading its
trailing 0 and a GELU input beyond ±2¹⁹ mapped to the identity or to 0, as
`qtab.intfuncs` does.

`forward` writes the embedding, the attention between features, the attention
between items, the two phases of `qtab.twophase` and the one-shot pass of
`qtab.reference` on these primitives, in the order of the Python calls. The last
block of the two phases keeps the target column only, and the cache of a block is
the head-0 slice of its item keys and values. The one-shot pass runs every block in
full, with the test rows reading the head-0 keys and values of the training rows
with all their query heads. The matrix products are parallel over their rows with
rayon; the results do not depend on the thread count, since every operation is on
integers.

`trace` streams. The traced tensors of a run are too large to keep: at N = 1024 and
C = 16 they number 4.7 · 10⁹ values, i.e. 37 GB, summed over the shapes of the
exported trace. A sink therefore receives each tensor as it is produced and drops
it. The digest sink keeps the key, the shape and the SHA-256 of the little-endian
bytes, as the export does. The check sink compares them with the expected entry of
the phase and fails at the first difference, naming the phase, the index and the
key. When the run stores its tensors, which the small case does, it also names the
first differing value.

`check` is the sequence of checks of the next section, which `tests/model.rs` and
`check-model` share: both phases against the trace of the run, then the cache, the
logits and the probabilities against the exported ones, the one-shot pass against
the two phases, and a test row alone against its row of the batch.

## Acceptance

Table 1 lists the seven runs and the checks which passed on each. On every run, both
phases produce the exported trace entry by entry, 7,684 traced operations in all.
The cache equals the exported cache and has 2 · D · N · ((L − 1) · C + 1) values,
the formula of `two_phase.md`, Table 2. The logits equal the exported logits and
the output softmax equals the exported probabilities. On the four runs with
N ≤ 128, the one-shot pass gives the logits of phase A followed by phase B. A test
row alone through phase B gives its row of the batch, for every row of the small
case and for three rows of the others. The clamp changes no value at any site of any run, which
is the premise of the range checks of the plan, Section 5.

**Table 1: the runs and their checks. The operations are the traced operations of
phases A and B.**

| Run | N | M | C | Classes | Operations | Cache values | One-shot, per row |
|---|---|---|---|---|---|---|---|
| small_segment_N40 | 40 | 8 | 10 | 7 | 567 + 559 | 284,160 | yes, 8 rows |
| phoneme_s0_N128 | 128 | 512 | 4 | 2 | 369 + 361 | 368,640 | yes, 3 rows |
| cmc_s0_N128 | 128 | 449 | 6 | 3 | 435 + 427 | 548,864 | yes, 3 rows |
| PhishingWebsites_s0_N128 | 128 | 512 | 16 | 2 | 765 + 757 | 1,449,984 | yes, 3 rows |
| cmc_s0_N1024 | 1024 | 449 | 6 | 3 | 435 + 427 | 4,390,912 | skipped |
| pendigits_s0_N1024 | 1024 | 512 | 9 | 10 | 534 + 526 | 6,553,600 | skipped |
| PhishingWebsites_s0_N1024 | 1024 | 512 | 16 | 2 | 765 + 757 | 11,599,872 | skipped |

The trace matched on the first run of the small case. The primitives were written
from the kernels of `qtab.intfuncs` and the call order of `qtab.twophase`, not from
the semantics note alone: the three rounding conventions above are not in the note,
and they are where an implementation from the note alone would diverge. The unit
tests fix the hand cases which a wrong convention would break. They cover shifts
and floor divisions of negative values, the exactness of the reciprocal square root
at m = 2²², 2²² + 1, 2²³ and 2²⁴ − 1, a softmax row against the table and the edges
of the GELU table. They also fix two LayerNorm tokens computed with `qtab.intfuncs`,
one with a negative total and one whose variance has an odd negative exponent, so
that the mantissa is shifted left, the clamp counter, the broadcast of the cache
over the heads and the panic on an overflowing product. `cargo test` runs them with
the small case in the default profile in under a minute; the six evaluation runs
are `#[ignore]` and take 241 s with `cargo test --release -- --ignored`. Continuous
integration has no exports and skips the tests which need them.

## Timings

Table 2 gives the time of each phase on each run under `check-model`, with 8 threads,
and the share of it spent hashing the trace, which the check sink measures around
each digest.

**Table 2: time of each phase under `check-model`, 8 threads, and the share of it
spent hashing the trace. The one-shot pass is timed without a trace and is not run
at N = 1024.**

| Run | Phase A | of which digests | Phase B | of which digests | One-shot |
|---|---|---|---|---|---|
| small_segment_N40 | 0.71 s | 0.41 s | 0.17 s | 0.08 s | 0.38 s |
| phoneme_s0_N128 | 0.98 s | 0.61 s | 3.6 s | 2.3 s | 1.6 s |
| cmc_s0_N128 | 1.5 s | 0.93 s | 4.7 s | 3.1 s | 2.2 s |
| PhishingWebsites_s0_N128 | 3.9 s | 2.5 s | 14.3 s | 9.4 s | 8.4 s |
| cmc_s0_N1024 | 26.1 s | 19.7 s | 11.3 s | 8.6 s | not run |
| pendigits_s0_N1024 | 39.1 s | 29.8 s | 18.7 s | 14.5 s | not run |
| PhishingWebsites_s0_N1024 | 66.2 s | 49.7 s | 32.9 s | 25.4 s | not run |

We observe that the digests are the larger share of every check, between 46% and
77% of the time of a phase. The SHA-256 of the `sha2` crate runs at 0.5 GB/s on
this machine, and phase A at N = 1024 and C = 16 hashes 25 GB. The computation itself is
of 16.5 s for that phase, for about 1.8 · 10¹¹ multiply-adds, namely 1.1 · 10¹¹
weight multiplications and 1.1 · 10⁹ attention pairs of 64 multiplications
(`cost_model.md`, Table 2), i.e. 0.09 ns per checked multiply-add of wall-clock
time on 8 cores. There is no SIMD multiply of 64-bit integers on this machine, so
the checked scalar loops cost little against unchecked ones, and we did not measure
the difference. The whole check of the seven runs is of 3 min 58 s of wall-clock
time for 660 s of CPU time, i.e. 2.8 cores on average, since the digests are
sequential. Neither matters to the prover, whose witness generation will run the
phases without a trace.

## Integer widths

Table 3 gives the widest integer of each class over the seven runs against Table 4
of `docs/semantics.md`, which pools the 216 evaluation runs. The convention is that
of the Python: sign included for the signed quantities, and the unsigned bit length
for the three statistics which are non-negative, i.e. max − score, the row sum and
the sum of squares, which `qtab.evaluate` reports one bit narrower than its signed
count. No class is wider than Table 4 predicts. The linear accumulator with the
pre-shifted weights is of 37 bits, the width of the per-channel accumulators of the
simulation and 7 bits under the bound of the semantics note. The widening which
the shift can add is not reached on these runs. The linear outputs alone reach 20 bits and
the residual additions 21. The softmax row sum is of 26 bits here
against 27 over the 216 runs; 27 bits is the width of 2²⁶, which the sum of a column
of 1024 keys reaches only when every key ties with the maximum.

**Table 3: widest integers over the seven runs, in the convention of Table 4 of the
semantics note.**

| Quantity | Table 4, 216 runs | M1, 7 runs |
|---|---|---|
| Linear accumulator, pre-shifted weights | 37 (per-channel), at most 44 | 37 |
| Linear output, residual stream | 21 | 21 |
| Scores after rescale | 20 | 20 |
| Scores accumulator | 40 | 40 |
| max − score, attention and output softmax pooled | 17 | 17 |
| Softmax row sum | 27 | 26 |
| Attention output accumulator | 33 | 33 |
| LayerNorm sum of squares | 41 | 41 |
| LayerNorm output product | 40 | 40 |

Three quantities which Table 4 does not give matter to the LayerNorm relation of the
plan. The variance runs from 9.2 · 10⁶ to 7.5 · 10⁹ over the seven runs, so its
exponent s runs from 0 to 10. It never goes negative and the mantissa is never
shifted left on these runs; that branch is fixed by its unit test alone. The shift
of the output is of 19 to 24 bits, against the s_max = 12 and 25 bits which the plan
sizes for. The GELU input is of at most 84,127, i.e. 18 bits,
against the 2¹⁹ bound of the table. The widest value of a site uses the last bit of
its clamp at seven classes: the attention outputs, the output projections, the
feature scores and the target code. The margin is of 1 bit at the other classes,
except 3 bits at the embedding and the model inputs. This is what a calibrated
clamp with one margin bit gives: the clamps are tight, and the range checks of the
prover will take their widths from the parameter file as the plan says, not from a
global width.

## The v2 semantics

Section 3.8 of the plan defers two rescales of v1, and the addendum of
`docs/semantics.md` fixes the resulting v2 configuration (`zktfm-v2` in
`qtab.qconfig`) and its fidelity, 99.959% over the 216 runs. The module runs v2
behind the parameter file: the loader reads which semantics a file carries, and
nothing changes in `forward`. Four things change in `ops`.

1. The query and key layers of both attentions carry a shift larger by 4 and a clamp
   narrower by 4, since their output has 8 fractional bits (`out_frac_bits` in the
   layer metadata). `linear` is unchanged: the shift and the clamp come from the
   file, and the cache keys are therefore at 8 fractional bits too;
2. `score_shift` is 0: the scores are the raw products, at 16 fractional bits;
3. `softmax` indexes the attention table by `(max − s) >> shift` with
   `tables.exp_body.shift` = 7, reading the trailing 0 at and beyond 2²³, and under
   `deferred_division` returns the exponentials themselves; the output softmax of
   the head still divides, from its own table;
4. `attend` sums the raw exponentials against the values, then floor-divides each
   of the 32 outputs of a row by the row sum, after shifting the divisor or the
   numerator by the difference between the stream and the attention-output
   fractional bits, as `QuantOps._attend_deferred` does; with 12 and 12 the shift
   is 0 and the output lands directly in the attention-output format.

The loader accepted `zktfm-v1` and `zktfm-v2` at this milestone; since the v1
semantics were removed (after `64e8ea0`), it accepts `zktfm-v2` alone and refuses a
file without the deferred division and the format of the queries and keys. The new
metadata fields (`formats.qk_frac_bits`, `formats.deferred_division`,
`tables.*.shift`, `layers.*.out_frac_bits`) default to the v1 values when absent, so
the v1 files load as before; it checks that the query and key layers are in the
`qk_frac_bits` format and that `score_shift = 2 · qk_frac_bits − score_frac_bits`.
The v2 exports are written by `export_zktfm.py --config zktfm-v2 --out exports/v2`
and looked for in `$ZKTFM_EXPORT_DIR_V2`, by default the `v2` subdirectory of the
export directory; the tests run on both directories when both are present.

*Acceptance.* The same seven runs were exported under v2 (the small case with its
full trace, six evaluation runs with digests). On every run, both phases produce the
exported trace entry by entry, with the operation counts of Table 1, the cache,
the logits and the probabilities equal the exported ones, and the clamp changes no
value. On the four runs with N ≤ 128 the one-shot pass gives the logits of the two
phases, and a test row alone its row of the batch (8 rows of the small case, 3 of
the others). The v1 exports still pass the same checks. The trace matched on the
first run of the small case. A unit test fixes the deferred softmax and attention
on a hand case, including a negative numerator, whose floor division follows the
Python `//`. The times are those of v1 within 7%: 70.4 s for phase A and 33.9 s for
phase B of PhishingWebsites at N = 1024 under `check-model`, against 66.2 s and
32.9 s in Table 2.

*Widths.* Table 4 gives the widest integers of v2 over the seven runs, in the
convention of Table 3, against Table 6 of the semantics note, which pools the 216
evaluation runs. No class is wider than the note predicts. The scores are the raw
products at 32 bits (the 40-bit accumulator of v1 is gone), max − score reaches 28
bits in the feature attention and 26 in the item attention, the row sums are of 26
bits, and the attention accumulator Σ e · v is of 41 bits, against 33 for v1.
Everything else is as in Table 3: linear accumulators of 37 bits, residual stream
of 21, LayerNorm product of 40 and sum of squares of 41. The queries and keys are
of at most 16 bits here against 17 over the 216 runs, with a margin of 1 bit to
their clamp, like the other linear outputs.

**Table 4: widest integers of v2 over the seven runs, against Table 6 of the
semantics note.**

| Quantity | Semantics note, 216 runs | M1, 7 runs |
|---|---|---|
| Queries and keys (8 fractional bits) | 17 | 16 |
| Scores Q · Kᵀ, no rescale (16 fractional bits) | 32 | 32 |
| max − score, attention and output softmax pooled | 28 | 28 |
| Softmax row sum | 26 | 26 |
| Attention accumulator Σ e · v | 41 | 41 |
| Linear accumulator, pre-shifted weights | 37 | 37 |
| Linear output, residual stream | 21 | 21 |
| LayerNorm sum of squares | 41 | 41 |
| LayerNorm output product | 40 | 40 |

As such, the model is the witness generator of v2 in all but its advice: the 7-bit
remainder of each exponential index and the per-output division remainder are
values which `ops` computes and drops, as the quotients and remainders of v1 are.

## What M1 leaves

The model is the witness generator of the prover in all but its advice. The
quotients, remainders, maxima, LayerNorm statistics and reciprocal square roots of
Section 5 of the plan are values which `ops` computes and drops, and milestone M5
will have it keep them. Its statistics give the widths of every range check per
site, which is what the plan's Table 2 assumes. The next milestone is M2, the
multilinear polynomials of `poly` and the sumcheck drivers of `sumcheck`, which do
not touch the model; the bit-exactness above is re-checked at M5, the first
milestone which does.
