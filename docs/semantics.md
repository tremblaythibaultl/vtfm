# The v1 semantics, its fidelity and the export format (M0)

*The crate implements v2 alone since the v1 semantics were removed after `64e8ea0`;
this note keeps v1 as the base which the addendum's v2 modifies.*

This note fixes the integer function which the zktfm prover proves, gives its
agreement with float on the 216 evaluation runs of the quantization study, and
defines the files through which the Python simulation hands its parameters and
witnesses to the Rust code. It closes milestone M0 of `docs/plan.md`. The code is
in `../quantization_experiments`: the configuration is `named_config("zktfm-v1")` in
`qtab/qconfig.py`, the experiment is `configs/m0_v1.yaml`, run by
`scripts/run_experiment.py` and summarised by `scripts/analyze_m0.py`, the exponent
measurement is `scripts/weight_exponent_spread.py` and the export is
`scripts/export_zktfm.py`. All numbers below come from `results/m0_v1_*.csv` and
`results/m0_weight_spread.csv`.

## The configuration

The v1 semantics is the `big-field` configuration of `sanity.md` with the changes of
Section 4 of the plan. Table 1 gives every component. The residual stream, the linear
outputs, the LayerNorm and GELU outputs and the model inputs have 12 fractional bits
and the calibrated clamp of their site. The weights are 16-bit integers with one
power-of-two scale per output channel. The attention scores have 4 fractional bits.
The exponential of the attention is one table of 4096 entries indexed by max − score
in the score format, with 16 output bits, and the exponential of the output softmax
is one table of 65536 entries indexed in the stream format with the temperature 0.9
folded in. Both tables have one entry per input value, so no input bit is dropped,
and both reach the inputs beyond which the exponential rounds to 0. GELU is one table
of 2²⁰ entries, one per value of the signed 20-bit range, which contains every GELU
input since the clamps of those sites are of at most 19 bits. LayerNorm is unchanged:
integer mean and variance, a 24-bit mantissa and the exact reciprocal square root
with t = 31. Every rescale rounds down.

**Table 1: the `zktfm-v1` configuration against `big-field`.**

| Component | `big-field` | `zktfm-v1` |
|---|---|---|
| Stream, linear outputs, inputs | 12 fractional bits, calibrated clamp, floor | same |
| Weights | 16 bits, per-channel power-of-two scale | same, brought to one shift per layer at export |
| Attention scores | 12 fractional bits | 4 fractional bits |
| Exponential, attention | 2 digits of 9 bits, 16 output bits | 1 table of 4096 entries, 16 output bits |
| Exponential, output softmax | 2 digits of 9 bits | 1 table of 65536 entries |
| Softmax normalisation | integer division, 16 bits | same |
| Attention output | 12 fractional bits | same |
| GELU | ReLU minus a 4096-entry correction table | 1 table of 2²⁰ entries |
| LayerNorm | exact rsqrt, 24-bit mantissa, t = 31 | same |

Two of the changes alter the integer function, the coarser scores and the direct
GELU table. The single exponential table is more accurate than the two digits, since
it rounds once instead of three times. The per-layer weight shift does not change
the function: channel c of a layer is rescaled by 2^g_c, and multiplying its integer
weights by 2^(g_max − g_c) before a common shift by g_max gives the same quotients.
The export applies this shift and checks it against the per-channel path on random
inputs.

*Exponent spread.* The shift widens the integer weights of a channel by g_max − g_c
bits. Over the 124 linear layers of the checkpoint, the spread is of 1 bit in 44
layers, 2 bits in 44, 3 bits in 25, 4 or 5 bits in 10 and 7 bits in 1, the target
embedder. The widest integer weight after the shift is of 23 bits, against 16
before. As such, the linear accumulators of the prover are at most 7 bits wider than
those of the simulation, i.e. 44 bits at most, and no channel needs to be coarsened.

## Fidelity

The experiment `m0_v1` runs `zktfm-v1` and `big-field` on the 216 evaluation runs
(18 datasets, 3 seeds, N in {128, 256, 512, 1024}, 109,836 test rows) and stores the
logits and probabilities of every test row. It ran on the development machine, an
Apple M3 with 8 cores, in 4 shards of 2 threads, in 30 minutes. The `big-field`
rows are a control: their configuration hash is that of `p2_named`, and their logits
and probabilities are bit-identical to the stored results of the cluster on all 216
runs, with the quality metrics within 6 · 10⁻⁸ (floating-point summation in the
metric code). The machine is therefore trusted for the v1 numbers.

**Table 2: fidelity over 216 runs. The p-values are those of the paired sign test
over datasets for "worse than float".**

| | `zktfm-v1` | `big-field` |
|---|---|---|
| Agreement with float | 99.922% | 99.949% |
| Worst dataset | 99.80% (cmc) | 99.90% (kc1) |
| Mean KL divergence | 0.7 · 10⁻⁴ | 1.0 · 10⁻⁴ |
| Accuracy change (p) | +0.000 pt (0.50) | −0.008 pt (0.21) |
| ROC-AUC change (p) | +0.00002 (0.98) | +0.00001 (0.95) |
| Log-loss change (p) | −0.00008 (0.98) | +0.00018 (0.95) |
| Rows whose class changes | 85 (0.077%) | 56 (0.051%) |
| Changed rows with float margin below 0.05 | 94.1% | 98.2% |
| Changed rows with float margin below 0.2 | 100% | 100% |
| Largest margin of a changed row | 0.14 | 0.06 |
| Flips, float right / integer right | 38 / 38 | 31 / 22 |

We observe that v1 costs 0.03 point of agreement, that no metric is detectably
worse than float, and that the 29 additional disagreements are near-ties which go
both ways: the net accuracy change is zero. The mean KL divergence is lower than
that of `big-field`, which is the more accurate exponential table. Table 3 gives
the agreement per context size. The slope is that of `big-field`, i.e. the floor of
the 16-bit exponential output, and the share of exponentials which round to 0 is
smaller than with the digits (13.2% against 14.9%).

**Table 3: agreement against the context size, 54 runs per cell.**

| N | `zktfm-v1` | `big-field` | Exponentials equal to 0, v1 |
|---|---|---|---|
| 128 | 99.937% | 99.974% | 9.0% |
| 256 | 99.948% | 99.975% | 11.5% |
| 512 | 99.925% | 99.951% | 14.5% |
| 1024 | 99.877% | 99.895% | 17.7% |

## Integer widths

Table 4 gives the widest integer of each class over the 216 runs, which sizes the
tables and the range checks of the prover. The score after its rescale is of 20
bits over the runs and its calibrated clamp is of 21 bits, so the exponential table
of the circuit has 2²¹ entries, of which the first 1067 are non-zero. The largest
max − score is of 17 bits, a statistic which pools the attention with the output
softmax, whose input is in the stream format. The softmax row sums need 27 bits.
The calibrated clamps of the linear outputs run from 13 to 22 bits, so the range
checks of the prover take their width per site. Nothing is clipped except the model
inputs, at a rate of 0.012%, as in every earlier run.

**Table 4: widest integers over the 216 runs, sign included where signed.**

| Quantity | `zktfm-v1` | `big-field` |
|---|---|---|
| Linear accumulator (simulation, per-channel shifts) | 37 | 37 |
| Linear output, residual stream | 21 | 21 |
| Scores after rescale | 20 | 28 |
| max − score, attention and output softmax pooled | 17 | 24 |
| Scores accumulator | 40 | 40 |
| Softmax row sum | 27 | 26 |
| Attention output accumulator | 33 | 33 |
| LayerNorm sum of squares | 41 | 41 |
| LayerNorm output product | 40 | 40 |

## The export

`scripts/export_zktfm.py` writes safetensors files of int64 tensors with a JSON
metadata block, which the module `model` reads. The writer is 20 lines of the
script and needs no library; the reader uses the `safetensors` crate. Every file
carries the format name `zktfm-export-1` and the hash of the configuration; the
parameter loader refuses any configuration name other than `zktfm-v1`, and every run
must carry the hash of the loaded parameters.

*Parameters* (`params.safetensors`, 131 tensors, 8.4 · 10⁶ values, 67 MB). For each
of the 124 linear sites, `weight/<site>` holds the pre-shifted integer weights of
shape (out, in), `bias/<site>` the bias at the accumulator scale where the site has
one (the target embedder and the two layers of the head), and the metadata entry
`layers` gives per site the shift, the clamp width of the output and the widest
weight. `const/column_embeddings` holds the first 16 column embeddings on the
stream grid, clamped like a model input. `table/exp_body`, `table/exp_head` and
`table/gelu` are the three tables; the exponential tables carry one extra trailing
entry equal to 0, which is what an index beyond the table reads. The metadata also
carries the configuration itself, the checkpoint name and SHA-256, the dimensions,
the formats (fractional bits and shifts of every rescale), the LayerNorm constants
(width, ε as an integer, mantissa and rsqrt bits) and the calibrated clamp width of
every site.

*Runs* (`run_<name>.safetensors`). The integer model inputs of the training and test
rows as the model consumed them, i.e. on the grid and clamped: `input/train/features`
of shape (N, G, 4), `input/train/targets` of shape (N, 2), the same for the test
rows, and `input/column_embeddings`. The cache of phase A, `cache/keys/<block>` and
`cache/values/<block>` of shape (N, C, 32), or (N, 1, 32) in the last block. The
integer logits of phase B, `output/logits` of shape (M, 10), the probabilities of
the output softmax, `output/proba` of shape (M, n_classes) with 16 fractional bits,
and the test labels.
The metadata `trace_a` and `trace_b` list every traced operation of the two phases,
in order, with its site key, its shape and the SHA-256 of its little-endian int64
bytes; the last operation of phase B is the output softmax, `output:softmax`, which
is what tests the head exponential table. With `--full-trace` the traced tensors themselves are stored under
`trace_<phase>/<index>/<key>`, and the Rust loader checks each one against its
digest. The digests are what the Rust model of M1 is tested against on every run;
the full tensors are for the small case, where they localise a disagreement.

The M0 exports are the small case of the tests, 40 training rows and 8 test rows of
segment with the full trace, and six evaluation runs with digests only: cmc (9
features, 3 classes) and PhishingWebsites (30 features) at N = 128 and N = 1024,
pendigits (16 features, 10 classes) at N = 1024 and phoneme (5 features) at N = 128.
They cover C in {4, 6, 9, 16}, i.e. two powers of two and two other column counts.
The Rust test `params_and_small_run_load` loads the parameters and the small run and
checks the shapes against the dimensions of the parameters, the cache size against
the formula of `two_phase.md` and the digests of all traced tensors; `zktfm
check-export` does the same for every run.

## What M0 leaves

The crate has the modules of Section 6 of the plan as shells, Plonky3 pinned at its
0.9 release candidate, a benchmark harness and continuous integration.
The first benchmark gives the unit of every later cost: a scalar inner product of
2²⁰ Goldilocks elements takes 1.9 ms on one core of the M3, i.e. 1.8 ns per
multiply-add in the base field without SIMD packing. The integer forward pass in
Rust, bit-identical to these traces, is milestone M1.

## Addendum: the v2 semantics

Section 3.8 of the plan defers two rescales of v1. The softmax division moves from
the pairs to the attention outputs, and the queries and keys leave their linear
layer with 8 fractional bits, so that the scores carry 16 and the exponential table
has 2¹⁶ entries indexed by the 16 high bits of max − score, the 7 low bits being a
remainder. The configuration is v1 with `scores.frac_bits = 16`, `exp` a table of
2¹⁶ entries with `in_frac_bits = 16`, `qk_frac_bits = 8` and
`deferred_division = true` (`configs/zktfm_v2.yaml`); the GELU and head tables are
those of v1. It ran on the 216 runs on the development machine in 4 shards of 2
threads, in 21 minutes (`results/zktfm_v2.csv`, rows in `results/zktfm_v2/rows/`).

**Table 5: fidelity of v2 over 216 runs, against v1 (Table 2).**

| | `zktfm-v2` | `zktfm-v1` |
|---|---|---|
| Agreement with float | 99.959% | 99.922% |
| Worst dataset | 99.84% (steel-plates-fault) | 99.80% (cmc) |
| Worst run | 99.41% | 99.22% |
| Mean KL divergence | 0.6 · 10⁻⁴ | 0.7 · 10⁻⁴ |
| Accuracy change (p) | +0.006 pt (0.85) | +0.000 pt (0.50) |
| ROC-AUC change (p) | +0.00001 (0.99) | +0.00002 (0.98) |
| Log-loss change (p) | +0.00001 (0.59) | −0.00008 (0.98) |
| Rows whose class changes | 45 (0.041%) | 85 (0.077%) |
| Changed rows with float margin below 0.05 | 100% | 94.1% |
| Largest margin of a changed row | 0.012 | 0.14 |
| Flips, float right / integer right | 15 / 21 | 38 / 38 |
| Agreement at N = 128 / 256 / 512 / 1024 | 99.951 / 99.957 / 99.959 / 99.967% | 99.937 / 99.948 / 99.925 / 99.877% |

We observe that v2 is more faithful than v1 on every count, since it rounds once
per attention output instead of once per pair, and that its agreement no longer
falls with N. The exponentials equal to 0 are 13.2% in both.

**Table 6: widest integers of v2 over the 216 runs, where they differ from v1
(Table 4).**

| Quantity | `zktfm-v2` | `zktfm-v1` |
|---|---|---|
| Queries and keys (8 fractional bits) | 17 | 21 |
| Scores Q · Kᵀ, no rescale (16 fractional bits) | 32 | 40 (accumulator), 20 (after rescale) |
| max − score | 28 | 17 |
| Softmax row sum of exponentials | 26 | 27 |
| Attention accumulator Σ e · v (28 fractional bits) | 41 | 33 |

The differences max − score beyond 2²³ index past the table and read 0, which is
the per-pair range check of the plan's Section 5. Everything else is unchanged:
linear accumulators of 37 bits, residual stream of 21, LayerNorm product of 40 and
sum of squares of 41. The export of v2 is not written yet: `export_zktfm.py` and
the Rust loader know `zktfm-v1` only.
