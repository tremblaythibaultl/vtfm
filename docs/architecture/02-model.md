# Part 2. The model and its integer semantics

This part describes what is proven: the two models, their integer versions and the
pipeline which turns the float checkpoints into the integer parameters the prover
commits. It plays the role of Sections 2.1, 3.2 and 4.1 of DeepProve (quantization,
accurate integer inference, pre-processing). The quantization lives in the sibling
tree `../quantization_experiments`, a Python package `qtab` and its scripts, which is
not under version control; we cite its files as `qtab/…` and `scripts/…` from that
root. Most of its own notes (`docs/fixed_point.md`, `docs/summary.md`,
`docs/report.md` there) describe the earlier `big-field` and `small-field`
semantics. The exported semantics, `zktfm-v2` and `taco-qk10-v2w`, are specified in
code (`qtab/qconfig.py:321-376`, `qtab/intprep.py`, `qtab/taco.py`) and documented in
this repository (`docs/semantics.md`, addendum; `docs/m9.md`; `docs/t0.md`;
`docs/t1.md`).

## 2.1 The two models

*TabPFN v2.* TabPFN v2 is a transformer over a table, not over a sequence. A row of
`F` features is cut into `G = ⌈F/2⌉` groups of two features, and each row is a
sequence of `C = G + 1` tokens: one per group and one for the target. The
quantization study rewrites its forward pass in float64 from the checkpoint
`finetuned-zk73skhh` of `tabpfn` 9.0.0 (`qtab/reference.py:213-267`), with `E = 192`
lanes, `L = 12` blocks, `H = 6` heads of `D = 32` lanes, an MLP of `X = 768` and 10
logits, for about 7.2 · 10⁶ parameters. The float rewrite agrees with the library to
`10^-12` in float64 and has the same argmax on 288 runs (`docs/reference.md:35-57`
there).

Its parts are as follows:

1. *Embedding.* A group token is `Linear 4 → 192`, no bias, of the two values and their
   two indicators `ι ∈ {0, −2, 2, 4}` (finite, NaN, +inf, −inf). The target token is
   `Linear 2 → 192` with a bias, of the label code and its indicator. A public column
   embedding is added to each group's token (`qtab/reference.py:269-335`);
2. *Blocks.* Twelve post-norm blocks without linear biases and without LayerNorm gain
   or offset. Each computes `x ← LN(x + FeatAttn(x))`, `x ← LN(x + ItemAttn(x))`,
   `x ← LN(x + W₂ GELU(W₁ x))`. The feature attention runs among the `C` tokens of
   one row; the item attention among the rows of one column, whose keys and values come
   from the `N` training rows only. A training row attends with six heads; a test row
   attends with six query heads to the keys and values of head 0 alone, i.e.
   multi-query attention (`qtab/reference.py:285-316`);
3. *Head.* The target token of a test row goes through `Linear 192 → 768`, GELU and
   `Linear 768 → 10`, and the softmax at temperature 0.9 gives the probabilities.

Ensembling, shuffling and the outlier and quantile transforms of the library are off
(`qtab/float_model.py:19-48`). The ensembles of permuted members of M10a were removed
from the code; they remain at the tag `m11-final`.

*The two phases.* Since the item attention of a test row reads the keys and values of
the training rows only, and those never depend on a test row, inference splits into
two phases (`qtab/twophase.py:204-266`, `docs/two_phase.md` there). *Phase A* runs the
`N` training rows through every block and keeps, per block, the head-0 keys and values
of the item attention, `(N, C, 32)` each, the cache `KV`. Its last block computes the
target column only, so the cache there is `(N, 1, 32)`. *Phase B* runs one test row
through every block, reading only the cache in its item attention, then the head. On
all 216 runs the two phases equal the one-shot pass, and a row alone equals its row of
the batch. This is the analogue, for a tabular model, of DeepProve's KV caching and of
its "certify the whole sequence at once" (Section 3.1). DeepProve avoids proving a
cache by re-running the whole sequence; we commit the cache once, prove it once, and
let every query read it.

*TACO.* TACO (Zabërgja et al., ICML 2026) is two networks of the TabPFN v2 architecture
and a small MLP between them, trained jointly (`docs/taco.md`, Section 1;
`qtab/taco.py:97-126`). The `N` training rows are cut into shards of `N_max` rows, and
a shard of `n` rows keeps `K = max(1, ⌈n r / 100⌉)` rows. The compressor `g` runs on a
shard as phase A, with its last block on every column, then on copies of the shard's
last `K` rows as test rows; its output `Z` is the stream of those `K` rows after the
last block, on every column, with no head. A residual MLP
`z + W₂ GELU(W₁ z + b₁) + b₂` of hidden width 384 maps each cell of `Z`. The
concatenated rows, `K_tot` in all, enter block 0 of the predictor `f` as a residual
stream, with no embedding, and phase A of the predictor gives the cache. A query is
then phase B of TabPFN v2 with the predictor's weights against a cache of `K_tot` keys
rather than `N`. The code proves one shard (`N ≤ N_max`); the defaults are `r = 1%`
and `N_max = 8192` (`docs/taco.md`, Table 1, Decision 3). At `N = 8192` the cache of a
query has 82 keys.

Table 2.1 sets the two models side by side.

**Table 2.1: TabPFN v2 and TACO as the prover sees them.**

| | TabPFN v2 | TACO |
|---|---|---|
| Weight commitments | `com_W` | `com_Wg` (compressor and MLP), `com_Wf` (predictor) |
| One-time phase | preprocessing, phase A on `N` rows | preprocessing of the shard, phase A of `g` on `N` rows, `g` on `K` test rows, MLP, phase A of `f` on `K` rows |
| Cache of a query | `N` keys | `K_tot = ⌈N r / 100⌉` keys |
| Query | phase B on `N` keys | phase B of `f` on `K_tot` keys |
| Queries and keys | 8 fractional bits | 10 in `g`, 8 in `f` |
| Exponential index shift | 7 | 11 in `g`, 7 in `f` |

We observe that everything TACO adds sits in the one-time phase, and that its query
is the query of TabPFN v2 on a smaller cache. This is the point of the port: the
query graph does not change shape, it shrinks (`docs/taco.md`, Section 3).

## 2.2 The quantization

*Representation.* A value is an integer `X` meaning `X / 2^f`, with `f` static per
site, clamped to the calibrated signed width of its site (`qtab/qconfig.py:1-31`). Every
rescale is a right shift that rounds down. DeepProve uses affine symmetric
quantization with real scales and folds the requantization into a fixed-point
multiplier (Section 2.1, Appendix B.2); our scales are powers of two, so that a
requantization is a shift and its proof is a remainder (Part 4, Section 4.4).

*Weights.* Weights are symmetric, rounded to nearest, with one power-of-two scale per
output channel, `g_c = ⌊log2((2^15 − 1) / max|w_c|)⌋` and
`W = clamp(round(w · 2^g_c), ±(2^15 − 1))`, 16 bits everywhere, head included
(`qtab/quant.py:61-93`). A bias is rounded at the accumulator scale
`2^(f_in + g_c)`. The export brings every channel to the largest exponent of its layer
by multiplying its integers by `2^(g_max − g_c)` (`scripts/export_zktfm.py:133-172`).
The quotients are identical, so that the function does not change, and each layer has
one shift `s = g_max + f_in − f_out`. The widest pre-shifted weight is of 23 bits
(`docs/semantics.md`, "The configuration").

*Activations.* The stream, the linear outputs, the model inputs, the LayerNorm and GELU
outputs and the attention outputs carry 12 fractional bits. The exceptions are those of
the deferred semantics below: queries and keys at 8 fractional bits (10 in TACO's
compressor), scores at 16 (20), exponentials and probabilities at 16 bits.

*Calibration and clamps.* `CalibrationOps` records the float absolute maximum of every
`<site>:<op>` over 72 runs of 6 calibration datasets held out from the 18 evaluation
datasets (`qtab/calibration.py:17-100`, `qtab/datasets.py:49-56`). The clamp of a site
is `f + max(0, ⌈log2 absmax⌉) + 1 + 1` bits, one bit of margin and one of sign
(`qtab/quant.py:156-163`). The sites `input`, `linear`, `add`, `layernorm`, `scores` and
`attend` are clamped; the exponentials, probabilities and GELU outputs are bounded by
their tables or divisions. The widths run from 13 to 33 bits in the v2 export. The
model inputs are clamped at 19 bits (±64 at 12 fractional bits) for the features and
17 bits for the targets. Under v1 and v2 only the model inputs ever clip, 0.012% of
them. DeepProve calibrates in the same way (Section 4.1, "Quantization") and clamps to
`[−a, a]`; it adds outlier smoothing by orthonormal rotations and mixed precision on
the residual (Section 3.2), which TabPFN v2 does not need at 12 fractional bits.

## 2.3 The deferred semantics v2

The integer function the prover proves is `zktfm-v2` (`qtab/qconfig.py:366-376`,
`docs/semantics.md`, addendum; `docs/plan.md`, Section 3.8). It is the first semantics,
`zktfm-v1`, with two rescales deferred, each chosen to remove work from the `N²` attention pairs, which
dominate the one-time phase. The crate implements v2 alone: `Params::load` refuses v1
and any file without the deferred division (`src/model/export.rs`).

1. *The softmax division is deferred to the attention output.* The softmax returns the
   unnormalised exponentials `e_i` of 16 bits, and each output is
   `⌊Σ_i e_i V_i / Σ_i e_i⌋`, 32 divisions per query row instead of one per pair
   (`qtab/quant.py:433-454`, `src/model/ops.rs:363-405`). The `2^16` of the
   exponentials cancels against the row sum, so that the quotient is in the format of
   the attention output. The output softmax of the head is not deferred, and is not
   part of the statement;
2. *The scores are not rescaled.* The queries and keys leave their linear layer at 8
   fractional bits, so that `Q · Kᵀ` has exactly 16 and `score_shift = 0`. The
   exponential table has `2^16` entries indexed by `(max − s) >> 7`, the 16 high bits
   of the difference, and the 7 low bits are the per-pair remainder of Part 4
   (`qtab/qconfig.py:335-340`, `src/model/ops.rs:307-361`).

The rescales of the linear layers stay. Deferring them to the next LayerNorm would
need integers of 93 bits, i.e. a 254-bit field, which `docs/plan.md`, Section 3.8,
costs at 6 to 8 times the proof for 1.8% of the one-time phase.

*The non-linear functions in integers* (`qtab/intfuncs.py`):

1. *Exponential.* `ExpTable` covers exponents in `[−16, 0]`, the factor `1/√32` folded
   in: entry `i = round(2^16 · exp(−i · 2^shift / (√32 · 2^16)))` for `i < 2^16`, then
   one trailing 0, and the index is `min(n >> shift, 2^16)` for `n = max − s ≥ 0`
   (`qtab/intfuncs.py:69-83`). `T[0] = 2^16`, so a row sum is never 0. The head's table
   has the temperature 0.9 folded in;
2. *GELU.* One table of `2^20` entries at offset `−2^19`, the exact rounded GELU, which
   holds every input since the clamps of GELU inputs are of at most 19 bits
   (`qtab/intfuncs.py:137-158`);
3. *LayerNorm.* `μ = ⌊Σ x / 192⌋`, `V = ⌊Σ (x − μ)² / 192⌋ + ε` with
   `ε = round(10^-5 · 4^12) = 168`, `V = m · 2^s` with `s` even and a 24-bit mantissa,
   `r = ⌊2^31 / √m⌋` exactly, and `y = ⌊(x − μ) · r / 2^(31 + s/2 − 12)⌋`
   (`qtab/intfuncs.py:193-273`, `src/model/ops.rs:506-575`). No table is involved:
   the reciprocal square root is a witness checked by `r² m ≤ 4^31 < (r + 1)² m`.

Table 2.2 lists the formats and the widest honest integers of v2.

**Table 2.2: the formats of v2 and the widest integers over the 216 runs
(`docs/semantics.md`, Tables 4 and 6; `docs/plan.md`, Section 4).**

| Quantity | Format | Widest |
|---|---|---|
| Stream, linear and LayerNorm outputs | 12 fractional bits | stream of 21 bits |
| Queries and keys | 8 fractional bits | 17 bits |
| Scores `Q · Kᵀ` | 16 fractional bits, no rescale | 32 bits |
| `max − score` | 16 fractional bits | 28 bits |
| Exponentials | 16 bits | `2^16` |
| Row sum of exponentials | | 26 bits |
| Attention accumulator `Σ e · v` | 28 fractional bits | 41 bits |
| Linear accumulators | | 37 bits (44 with the pre-shifted weights) |
| LayerNorm sum of squares, product | | 41, 40 bits |

We observe that every honest integer is far below the 63 bits at which a relation
could wrap modulo Goldilocks, which is what allows a single 64-bit field (Part 4,
Section 4.8).

*Agreement with float.* Table 2.3 gives the agreement of the argmax of the integer
model with the float model on the 216 evaluation runs (18 OpenML datasets, 3 seeds,
`N ∈ {128, 256, 512, 1024}`, 109,836 test rows).

**Table 2.3: fidelity of the proven semantics against float.**

| Semantics | Agreement | Worst dataset | Changed rows | Source |
|---|---|---|---|---|
| `zktfm-v1` | 99.922% | 99.80% (cmc) | 85 | `docs/semantics.md`, Table 5 |
| `zktfm-v2`, float preprocessing | 99.959% | 99.84% (steel-plates-fault) | 45, all with float margin below 0.05 | `docs/semantics.md`, Table 5 |
| `zktfm-v2`, fixed-point preprocessing (M9) | 99.964% | | 40 disagreeing rows | `docs/m9.md`, Table 3 |
| `taco-qk10-v2w`, `r = 1%` | 99.958% | 99.79% (mfeat-morphological) | 46 | `docs/t0.md`, Table 3 |
| `taco-qk10-v2w`, `r = 4%` | 99.965% | 99.92% (jungle_chess) | 38 | `docs/t0.md`, Table 3 |

We observe that the deferral improves fidelity rather than costing it, since it rounds
once per output instead of once per pair, and that no metric of v2 is detectably worse
than float (accuracy +0.006 point, `p = 0.85`; ROC-AUC +0.00001). TACO's log-loss is
worse only because its 16-bit output softmax rounds tiny true-class probabilities to 0;
through a float softmax the same integer logits lose nothing (`docs/t0.md`, Table 3).
The statement is the logits, and the predicted class is their argmax, which the
verifier computes. DeepProve reports perplexity and cosine similarity of the logits
instead (Table 4 of the paper), which do not compare with an argmax agreement.

*Bit-exactness of Rust and Python.* The Rust model of `src/model` replays every
operation under the site names of the Python and compares each traced tensor by its
SHA-256 (`src/model/trace.rs`, `src/model/check.rs`). It is bit-exact on every
operation of 7 v2 runs, their caches, logits and probabilities (`docs/model.md`,
"The v2 semantics"), on the M9 statistics and inputs (`docs/m9.md`,
`bit_exact_with_python`) and on every shard cache, `Z`, context, cache and logits of
the 7 TACO exports (`docs/t1.md`, "Bit-exactness"). The Rust model computes on `i64`
with checked arithmetic, which panics naming the site on an overflow
(`src/model/ops.rs:38-48`); its matrix products skip the checks when the largest
operands show no partial sum can overflow (`src/model/ops.rs:589`). Nothing in it is
float: the tables are inputs.

## 2.4 What is float and what is proven

The pipeline from a raw table to the statement has three layers.

1. *Outside the statement, in float or in the library.* The selection, order and
   ordinal recoding of the columns (steps L1 to L3 of the library: drop the columns
   constant on the training rows, move the categorical columns first, recode them),
   and the encoding of a float cell on its integer grid. The raw row of the statement
   is the library's `model_x` (`qtab/intprep.py:5-8`, `docs/m9.md`, Table 1). The
   verifier of a query checks its raw row against the public schema;
2. *The fixed-point preprocessing, proven (M9).* The imputation, the standardisation,
   the indicators, the target codes and the input clamps, steps E1 to E6, T1 and Q.
   Part 6 gives its relations;
3. *The integer model, proven.* Phase A and phase B under v2, as above.

The weights are quantized once, in float, by the export; the verifier trusts the
checkpoint, i.e. recomputes `com_W` from the parameter file or accepts a published one
with its views proof (Part 5). This matches the memory note of the project: float
preprocessing wherever the data allow it, and an inference that is fully integer and
proven.

*The fixed-point preprocessing* (`qtab/intprep.py`, `docs/m9.md`). A raw cell is
`r = round(x · 2^{e_f})`, saturated to 40 signed bits, with a code `ι ∈ {0, −2, 2, 4}`
and `r = 0` when `ι ≠ 0`. The exponent `e_f = 19 − ⌈log2 σ_f⌉` of the public schema puts
the standard deviation of each feature at `2^18` to `2^19` units of its grid; above
4096 training rows the grid is one bit coarser, 18 rather than 19
(`qtab/intprep.py:56-107`). Per slot the statistics are:

    m = round(Σ φ r / Σ φ),     μ = round(Σ x' / N),     Q = Σ (x' − μ)²,
    D' = ⌊2^h · sqrt(Q / ((N − 1) κ))⌋,  h = 5,  κ = 2 / u,     T = ⌈Σ y / N⌉,

with `φ` the finite flag, `x' = r + (1 − φ) m` the imputed cell, `u` the real features
of the group and `T` the target code of the test rows. A cell's model input is

    value = clamp_19(⌊(d · 2^(13+h) + D') / (2 D')⌋),  d = x' − μ,

i.e. the deviation over the standard deviation at 12 fractional bits, times `√(2/u)`,
rounded; the indicator is `ι · 2^12`; the targets are `(y · 2^12, 0)` for a training row
and `(T · 2^12, −2^13)` for a test row (`qtab/intprep.py:154-212`). The float clip at
±100 is dropped, since the 19-bit clamp at ±64 comes first. Two preconditions become
part of the statement: every real feature is non-constant on the training rows, and the
labels are the class codes `0 … K − 1` with every class present. Against the float
preprocessing rounded to the grid, 0.12 to 0.14% of the value cells are off by one
unit and none by more (`docs/m9.md`, Table 2).

## 2.5 The export

The export writes safetensors files of `i64` tensors with a JSON metadata block,
format `zktfm-export-1` (`scripts/export_zktfm.py:66-87`, read by
`src/model/export.rs`):

1. `params.safetensors`: per linear site (124 of them), `weight/<site>` `(out, in)`
   pre-shifted and `bias/<site>`; the column embeddings `(16, 192)`; the tables
   `exp_body`, `exp_head` (`2^16 + 1` entries) and `gelu` (`2^20`); and the metadata
   which the graphs are built from: the configuration and its hash, the architecture,
   the formats, the LayerNorm constants, the table sizes and shifts, the shift, width,
   clamp and output format of every layer, and the clamp of every site key
   (`scripts/export_zktfm.py:133-235`);
2. `run_<name>.safetensors`: the training and test model inputs, the cache, the logits
   and probabilities, the per-operation trace digests, and under `--prep int` the raw
   rows, codes, labels and statistics (`scripts/export_zktfm.py:243-340`).

TACO writes `params_g.safetensors` (the compressor without its head, the MLP
`z_to_pred.*`, the exponential at shift 11), `params_f.safetensors` (the predictor in
the layout of v2, with the clamps of v2 at every site a query reads, invariant O3) and
one run file per training set with its shards, `Z`, context, caches and query
(`scripts/export_taco.py`, `src/model/taco_export.rs`). The Rust loader refuses any
configuration other than the ones the graphs prove: `Arith::new` requires the deferred
division, queries and keys of 8 or 10 fractional bits, no score shift, an exponential
table of `2^16` entries of at most `2^16` and heads which split the lanes
(`src/tabpfn/arith.rs:108-155`).

In the next part, we describe how a statement over this model becomes a graph of
tensor operations.
