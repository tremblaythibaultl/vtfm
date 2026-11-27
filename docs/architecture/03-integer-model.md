# Part 3. The integer model, operator by operator

This part describes the integer function zktfm proves, the semantics `zktfm-v2`, and the
pipeline which turns the float checkpoints into its integer parameters. It assumes Part
1 for the model and Part 2 for the fixed-point tools (rescale, range check, clamp,
table, division, inequality, vanishing product), which it applies operation by
operation, each with its formats, a worked example where it helps, why it is done that
way and what the proof must check. It plays the role of Sections 2.1, 3.2 and 4.1 of
DeepProve (quantization, accurate integer inference, pre-processing). Part 4 gives the
preprocessing of the raw rows, and Part 7 the arithmetisation of each relation.

The quantization lives in the sibling tree `../quantization_experiments`, a Python
package `qtab` and its scripts, which is not under version control; we cite its files
as `qtab/…` and `scripts/…` from that root. Most of its own notes (`docs/fixed_point.md`,
`docs/summary.md`, `docs/report.md` there) describe the earlier `big-field` and
`small-field` semantics. The exported semantics, `zktfm-v2` and TACO's `taco-qk10-v2w`,
are specified in code (`qtab/qconfig.py:321-376`, `qtab/quant.py`, `qtab/intfuncs.py`,
`qtab/intprep.py`, `qtab/taco.py`) and documented in this repository
(`docs/semantics.md`, addendum; `docs/m9.md`; `docs/t0.md`; `docs/t1.md`). The Rust
model replays it in `src/model/ops.rs` and `src/model/forward.rs`.

## 3.1 The formats

Every quantity of the model has a static format (Part 2, Section 2.1). Table 3.1 gives
them; the widths `b` are the calibrated clamps of each site, which the export lists per
site (Section 3.13).

**Table 3.1: the formats of `zktfm-v2` (`qtab/qconfig.py:366-376`, the metadata of the
v2 export).**

| Quantity | Fractional bits | Width | Notes |
|---|---|---|---|
| Model inputs (features, targets) | 12 | 19, 17 | Part 4 |
| Residual stream, linear outputs, LayerNorm and GELU outputs | 12 | 13 to 23 per site | |
| Weights | per output channel, 16-bit mantissas | 17 to 23 after the pre-shift | Section 3.2 |
| Queries and keys of every attention | 8 (10 in TACO's compressor) | 13 to 18 | Section 3.5 |
| Values | 12 | 17 to 18 | |
| Scores `Q · Kᵀ` | 16 (20), no rescale | 31 to 39, the worst case of the queries and keys | Section 3.9 |
| `max − score`, index of the exponential | 16, shifted right by 7 (11) | | |
| Exponentials | 16, in `[0, 2^16]` | | |
| Attention outputs | 12 | 15 to 18 | |
| LayerNorm internals | integer mean, variance below `2^44`, mantissa of 24 bits, `r` at 31 | | Section 3.6 |
| Logits | 12 | 20 | the output of the statement |

The choices which matter for the proof are the two exceptions to the 12 fractional bits
of the stream: queries and keys at 8, so that the scores need no rescale, and
exponentials at 16 bits, so that a row sum cancels their scale. Section 3.5 gives the
reasons.

## 3.2 The weights

*Quantization.* The weights are quantized once, in float, by the export. Each output
channel `c` of a layer, i.e. each row `w_c` of its matrix, gets its own power-of-two
scale `2^g_c`, the largest which keeps its largest weight within 16 signed bits:

    g_c = ⌊log2((2^15 − 1) / max_i |w_ci|)⌋,     W_ci = clamp(round(w_ci · 2^g_c), ±(2^15 − 1))

(`quantize_weight`, `qtab/quant.py:61-93`). For example, a row whose largest weight is
0.37 gets `g = ⌊log2(32767 / 0.37)⌋ = ⌊16.43⌋ = 16`, so that `0.37` becomes `24248`,
i.e. `0.36999`; a row whose largest weight is 0.05 gets `g = 19`. The scales are per
channel because the rows of a matrix differ in magnitude, and a single scale would
waste the bits of the small rows. They are powers of two so that bringing an
accumulator back to the stream is a shift, i.e. a rescale with a remainder (Part 2,
Section 2.3). DeepProve instead uses real scales and folds the requantization into a
fixed-point multiplier (its Section 2.1, Appendix B.2), which needs a multiplication
before the shift. A bias is rounded at the scale of the accumulator,
`round(b_c · 2^(f_in + g_c))`, so that it adds to the accumulator as an integer
(`qtab/quant.py:288-292`).

*One shift per layer.* With per-channel scales, the accumulator of channel `c` has
`f_in + g_c` fractional bits, and each channel would need its own shift `g_c + f_in −
f_out`, hence a remainder of a width that varies along the output axis. The export
removes this: it multiplies the integer weights of every channel by `2^(g_max − g_c)`,
`g_max` the largest exponent of the layer, so that every channel has `g_max`
(`scripts/export_zktfm.py:133-172`). The quotients do not change, since
`⌊a · 2^k / 2^(s+k)⌋ = ⌊a / 2^s⌋` for every integer `a`. Each layer then has one shift

    s = g_max + f_in − f_out,

and the price is wider integer weights. Over the 124 layers the spread `g_max − min_c
g_c` is of 1 bit in 44 layers, 2 in 44, 3 in 25, 4 or 5 in 10 and 7 in one, the target
embedding, whose pre-shifted weights are of 23 bits (`docs/semantics.md`, "Exponent
spread"). In the export, `block0.item.q` has `s = 22` and weights of 18 bits: its
inputs have `f_in = 12`, its outputs `f_out = 8`, so that `g_max = 18`.

## 3.3 The linear layer

*Model.* On a token `x` at 12 fractional bits, a linear layer computes

    acc = x · Wᵀ + B,     q = ⌊acc / 2^s⌋,     y = clamp_b(q)

with `b` the calibrated width of the site (`Ops::linear`, `src/model/ops.rs:217-263`).
The hand case of `src/model/ops.rs:959-979` has `W = [[1, 2, 3], [−1, 0, 1]]`,
`B = (1, −1)`, `s = 1` and `b = 4`. On `x = (1, 2, 3)`, `acc = (15, 1)`,
`q = (7, 0)` and `y = (7, 0)`. On `x = (10, 10, 10)`, `acc = (61, −1)`, `q = (30, −1)`,
and the clamp brings 30 to 7: `y = (7, −1)`.

*What the proof checks* (`Arith::linear`, `src/tabpfn/arith.rs:238-325`):

1. the product `x · Wᵀ` is a matrix product against the parameter `W` committed in
   `com_W`, proven by Thaler's sumcheck (Part 6, Section 6.4);
2. the bias is a linear term repeated over the tokens, or added at one column only
   for the target embedding (Part 6, Section 6.6);
3. the rescale by `s`: the remainder committed and range-checked to `s` bits, the
   quotient committed or reduced through (Part 2, Section 2.3);
4. the proven clamp of `q` to `b` bits (Part 2, Section 2.5), which also bounds `q` and
   so completes the rescale's argument.

*Why it stays below the field.* The inputs of a linear layer are LayerNorm outputs,
attention outputs, GELU outputs, model inputs or the stream after the embedding, each
of at most 22 signed bits, and the weights of at most 23. A layer of `n` inputs then
accumulates at most `⌈log2 n⌉ + w + x` bits, one more with a bias, and the clamped
quotient pins the other side of the rescale to `b + CLIP_BITS − 2 + s + 1` bits
(`src/tabpfn/bounds.rs:33-92`). On the v2 checkpoint the widest of these bounds is of
52 bits (`head.in`), against the 63 at which a graph is refused. The honest
accumulators are much narrower: 44 bits at most with the pre-shifted weights
(`docs/semantics.md`, "Exponent spread").

## 3.4 The additions

The residual additions `x + f(x)` and the addition of the column embeddings are
integer sums at 12 fractional bits, exact. The model clamps their result to the width
of the site (`Ops::add`, `src/model/ops.rs:265-287`). The proof does not: the sum is a
linear relation of the graph with no witness, and the proven function has no clamp
there. This is one of the sites without a proven clamp (Part 7, Section 7.5). It costs
nothing in soundness, since the sum of two bounded integers is bounded. It costs
nothing in completeness either, since the width of the site is not calibrated: it is
the worst case of its two terms, one bit above the wider, e.g. 23 bits for a
LayerNorm output of 17 and a linear output clamped at 22 (`src/model/widths.rs`). The
model's clamp then never binds, and the proven function is the model's on every input.

## 3.5 The attention

The attention is where v2 departs most from a direct quantization, and where most of
the proof's cost is, since it is paid per pair (query row, key). We follow one head of
one row through its five steps (Part 1, Section 1.3), then give a worked example.

*Queries and keys at 8 fractional bits.* The query and key layers rescale to 8
fractional bits rather than 12 (`qk_frac_bits`, Table 3.1). Their product, the score
`s_j = ⟨q, k_j⟩` over 32 lanes, then has exactly 16 fractional bits, and it is never
rescaled: `score_shift = 0` (`Ops::scores`, `src/model/ops.rs:289-300`). The factor
`1/√32` of the softmax is not applied to the scores; it is folded into the table of the
exponential. This removes one rescale, i.e. one remainder and one range check, from
every pair. The 4 bits dropped from the queries and keys cost no fidelity overall: v2
as a whole is more faithful than v1, whose queries and keys kept 12 bits but whose
scores were rescaled to 4 fractional bits, a rescale per pair (Section 3.11). The
scores reach 32 bits on the evaluation runs (Table 3.3), which a 64-bit field holds
easily.

*Maximum and differences.* For each row, `m = max_j s_j` and `d_j = m − s_j ≥ 0`, an
integer at 16 fractional bits (`src/model/ops.rs:327-331`). `d_j` measures how far key
`j` is below the best key, in score units of `2^−16`.

*The exponential table.* The model needs `e_j = exp(−d_j / (√32 · 2^16))`, i.e. the
exponential of the scaled, shifted score, at 16 fractional bits. Its input reaches 28
bits on the evaluation runs, too many for a table of one row per input. The table
`exp` therefore has `2^16` rows indexed by the 16 high bits,
`h_j = ⌊d_j / 2^7⌋`, with entry

    T[i] = round(2^16 · exp(−i · 2^7 / (√32 · 2^16)))   for i < 2^16,     T[2^16] = 0,

and the model reads `e_j = T[min(h_j, 2^16)]` (`ExpTable`, `qtab/intfuncs.py:69-83`;
`Ops::softmax`, `src/model/ops.rs:302-355`). The shift 7 is derived, not chosen: the
table must cover the exponents down to `−16`, i.e. inputs up to
`16 · √32 · 2^16 ≈ 5.9 · 10⁶ ≈ 2^22.5`, which take 23 bits, 7 more than the 16 bits of
the index (`qtab/intfuncs.py:73-74`). Rounding the 23 bits up to a power of two, the
table actually covers exponents down to `−2^23 / (√32 · 2^16) ≈ −22.6`. Three facts of
the exported table matter: `T[0] = 2^16`; `T[i] = 0` from `i = 34,129` on, i.e. once the
exponent is below `−11.8`, where `2^16 · exp(·)` rounds to 0; and every entry is in
`[0, 2^16]`. Dropping the 7 low bits of `d` changes the exponent by at most
`2^7 / (√32 · 2^16) ≈ 3.5 · 10⁻⁴`, i.e. the exponential by at most 0.035% before its
rounding. The 1/√32 being folded into the table is what lets the scores go unscaled.

*No division per pair.* A direct softmax would divide each `e_j` by the row sum
`S = Σ_j e_j`, one division per pair, then average the values. v2 defers it: the model
returns the raw exponentials, takes the weighted sum on them, and divides once per
output lane (`Ops::attend`, `src/model/ops.rs:357-397`):

    O_l = Σ_j e_j · v_jl,     y_l = clamp_b(⌊O_l / S⌋).

The values `v_j` are at 12 fractional bits and the exponentials at 16, so that `O` has
28 and `S` has 16; the quotient has `28 − 16 = 12` fractional bits, the format of the
attention output, with no further shift. `S ≥ T[0] = 2^16 > 0`, since the key which
attains the maximum has `d = 0`, so that the division is always defined.

*Worked example.* We take one head of a test row in `block0.item.test` and three keys,
all lanes zero but the first three of the queries and keys and the first two of the
values (the other 29 lanes of a head add nothing to the dot products). We computed it
by the Rust model, `Ops::scores`, `Ops::softmax` and `Ops::attend` on the exported v2
parameters, and checked every step by hand.

| | key 1 | key 2 | key 3 |
|---|---|---|---|
| query `q`, 8 fractional bits | | `(384, −128, 77)`, i.e. `(1.5, −0.5, 0.30)` | |
| key `k_j`, 8 fractional bits | `(256, 64, 10)` | `(−128, 256, −40)` | `(512, 0, 3)` |
| score `s_j = ⟨q, k_j⟩`, 16 fractional bits | 90,882 (1.387) | −85,000 (−1.297) | 196,839 (3.004) |
| `d_j = m − s_j`, `m = 196,839` | 105,957 | 281,839 | 0 |
| index `h_j = ⌊d_j / 2^7⌋`, remainder `ρ_j` | 827, 101 | 2201, 111 | 0, 0 |
| `e_j = T[h_j]` | 49,258 (0.7516) | 30,651 (0.4677) | 65,536 (1) |
| value `v_j`, 12 fractional bits | `(4096, −2048)` | `(−8192, 1024)` | `(2048, 6144)` |

The row sum is `S = 145,445`. The two outputs are

    O_0 = 49258 · 4096 − 30651 · 8192 + 65536 · 2048 = 84,885,504,    y_0 = ⌊O_0 / S⌋ = 583,
    O_1 = −49258 · 2048 + 30651 · 1024 + 65536 · 6144 = 333,159,424,  y_1 = ⌊O_1 / S⌋ = 2290,

with remainders 91,069 and 90,374. In float, the softmax of the scores at `1/√32` gives
the weights `(0.33863, 0.21071, 0.45066)`, and the outputs are `583.84` and `2291.11`
in units of `2^−12`. The integer weights `e_j / S` are `(0.33867, 0.21074, 0.45059)`:
the index drops the low bits of `d`, which makes `e_1` and `e_2` slightly larger, and
the final floor costs up to one unit. Both outputs are within 1.2 units of `2^−12` of
float.

*What the proof checks* (`Arith::softmax`, `Arith::division`,
`src/tabpfn/arith.rs:327-467`), per pair and per output:

1. the scores are a matrix product of the queries and keys, with no witness;
2. per row, the committed maximum `m`, with the vanishing product
   `Π_j (m − s_j) = 0` over the real keys (Part 2, Section 2.9);
3. per pair, the committed remainder `ρ_j ∈ [0, 2^7)`, the index
   `h_j = (d_j − ρ_j) / 2^7` as a linear expression, and the committed `e_j` looked up
   with `h_j` in the table. The lookup shows `h_j ≥ 0`, hence `d_j ≥ 0`, i.e. that `m`
   is at least every score (Part 2, Section 2.6). The pairs beyond the table, `h_j ≥
   2^16`, are handled either by a select bit and a range check or by a *wide table*
   which holds every index of the site (Part 7, Section 7.6);
4. per output, the division `O = y · S + ρ` with `ρ` and `S − 1 − ρ` range-checked to
   `17 + ⌈log2 N⌉` bits, since `S ≤ N · 2^16` (Part 2, Section 2.7), and the proven
   clamp of `y`.

In the worked example, the witnesses are `m = 196,839`, `ρ = (101, 111, 0)`,
`e = (49258, 30651, 65536)`, and per output `y` and the remainder; the range checks of
the division are of `17 + 2 = 19` bits for three keys.

*Why deferred.* The deferral moves work from the `N²` pairs of phase A to the `32 N`
outputs of a head: a per-pair division would commit a probability and a remainder per
pair, while the deferred one commits a quotient and a remainder per output, `N / 32`
times fewer. It is also more faithful, since it rounds once per output instead of once
per pair (Section 3.11). The price is wider integers: the accumulator `O` is of 41 bits
(Table 3.3), against 33 when the probabilities are 16-bit numbers in `[0, 1]`. The
output softmax of the head is not deferred: it divides each exponential by the row sum
at 16 bits (`src/model/ops.rs:339-346`), but it is outside the statement, which stops
at the logits.

## 3.6 The LayerNorm

*Model* (`layernorm_stats` and `layernorm_token`, `src/model/ops.rs:498-567`). On one
token `x` of `E = 192` integers at 12 fractional bits:

1. the mean, rounded down: `μ = ⌊Σ_i x_i / E⌋`;
2. the centred values `c_i = x_i − μ` and the sum of squares `Q = Σ_i c_i²`, an integer
   at 24 fractional bits;
3. the variance plus epsilon, `V = ⌊Q / E⌋ + ε`, with `ε = round(10⁻⁵ · 4^12) = 168`,
   the float `ε` at the 24 fractional bits of a square;
4. the normalisation `V = m · 2^s + ρ_m` with `s` even and `m ∈ [2^22, 2^24)`: `s` is the
   bit length of `V` less 24, rounded up to even, and `m = ⌊V / 2^s⌋` (exact, by a left
   shift, when `s < 0`);
5. the reciprocal square root `r = ⌊2^31 / √m⌋`, computed exactly as
   `isqrt(⌊2^62 / m⌋)`;
6. the output `y_i = ⌊c_i · r / 2^(31 + s/2 − 12)⌋`.

Since `V ≈ m · 2^s`, `1/√V ≈ 2^(−s/2) / √m ≈ r / 2^(31 + s/2)`, and `c_i · r` at
`12 + 31 + s/2` fractional bits, shifted by `31 + s/2 − 12`, gives `c_i / √V` at 12
fractional bits.

*Why each choice.* The exponent `s` is even so that `√(2^s) = 2^(s/2)` is a power of two
and the whole root is `√m` times a shift. The mantissa of 24 bits keeps `r` at 20 bits
of precision: for `m ∈ [2^22, 2^24)`, `r ∈ [2^19, 2^20]`. `2^62 = 4^31` is the largest
power of four which fits a signed 64-bit integer, which fixes `t = 31`. The bounds of
`s` follow from `V`: `V ≥ ε = 168 ≥ 2^7` gives `s ≥ 8 − 24 = −16`, and the range check
of `V` to 44 bits gives `s ≤ 20` (`src/tabpfn/setup.rs:39-51`). There is no table and
no float: every quantity is an integer which an equality or an inequality determines.

*Worked example.* We take a token of `E = 4` lanes (the code takes `E` from the
metadata; 4 rather than 192 keeps the numbers readable) holding `(1, 2, 3, 6)`, i.e.
`x = (4096, 8192, 12288, 24576)`. We computed it by the Rust model on the exported
parameters with the width set to 4, and by hand.

| Step | Value |
|---|---|
| `Σ x`, `μ = ⌊Σ x / 4⌋`, remainder | 49,152, 12,288, 0 |
| `c = x − μ` | `(−8192, −4096, 0, 12288)` |
| `Q = Σ c²`, `V = ⌊Q / 4⌋ + 168`, remainder | 234,881,024, 58,720,424, 0 |
| bit length of `V`, `s`, `m = ⌊V / 2^s⌋`, `ρ_m` | 26, 2, 14,680,106, 0 |
| `r = ⌊2^31 / √m⌋` | 560,486 |
| `2^62 − r² m`, `(2r + 1) m − 1 − (2^62 − r² m)` | 10,634,147,151,128 (44 bits), 5,821,855,312,009 (43 bits) |
| shift `31 + s/2 − 12` | 20 |
| `y = ⌊c · r / 2^20⌋` | `(−4379, −2190, 0, 6568)` |
| float `c / √(Q/4 + ε)` in units of `2^−12` | `(−4378.80, −2189.40, 0, 6568.20)` |

The integer output is the floor of the float output, to one unit. The unit test
`layernorm_with_an_odd_negative_exponent` (`src/model/ops.rs:1051-1068`) covers the
branch where the bit length gives an odd negative `s`, which is rounded up toward 0.

*What the proof checks* (`Arith::layernorm`, `src/tabpfn/arith.rs:520-655`): the mean
and the variance as divisions by the constant `E` with remainders in `[0, E)`, looked up
in a table of `E` rows; `μ` range-checked to the width of the residual which produced
`x`; `V` range-checked to 44 bits; `s` looked up at `s/2` in a table of 19 rows which
also returns `2^max(−s,0)`, `2^max(s,0)` and `2^((20 − s)/2)`; the mantissa relation
and `m ∈ [2^22, 2^24)`; the root by its two inequalities (Part 2, Section 2.8); and the
output as a rescale by the fixed shift `31 + 20/2 − 12 = 29` of `c_i · r · 2^((20−s)/2)`,
which equals the model's shift for every `s`, with `y` range-checked to the width of the
site. Part 7, Section 7.7, gives the relations one by one. On the example, the table
row of `s = 2` is `(2^0, 2^2, 2^9)`, the mantissa relation is
`58,720,424 · 1 = 14,680,106 · 4 + 0`, and the output relation is
`c_i · 560,486 · 512 = 2^29 · y_i + r_i`.

The 44 bits of `V` are not calibrated. The input of a LayerNorm is a residual sum of
magnitude at most `M`, the worst case of its two terms, and its variance is then at
most `M² + ε`. On the exported checkpoints the widest sum has `M = 2^16 + 2^21`, i.e. a
variance below `2^42.1`, and the graph builder refuses a checkpoint whose sums would
exceed the 44 bits (`bounds::worst_case`, `src/tabpfn/bounds.rs`).

The output needs a range check, not a clamp: since `c_i² ≤ Q < E · V`, every output is
below `√E · 2^12 + 1 < 2^16` in absolute value (`docs/clamps.md`, "Completeness"), so
that the 17 bits of every LayerNorm site, the least width which holds this bound, are
never exceeded and the model's clamp never binds. The file of the v2 export declares
18 bits and that of TACO's compressor 16 at two sites, which the bound exceeds; the
loader replaces both by the 17 (`src/model/widths.rs`). DeepProve's LayerNorm and
RMSNorm prove the output only up to an error bound on its sum of squares (its Protocols
10 and 11); we prove the exact integer function, at eight committed values per token
besides the output and its remainder.

## 3.7 GELU and the MLP

The MLP of a block is `mlp.in` (`192 → 768`), GELU on each of the 768 hidden values,
`mlp.out` (`768 → 192`), then the residual and the third LayerNorm
(`src/model/forward.rs:111-125`). GELU is the table of Part 2, Section 2.6: `2^20` rows
at offset `−2^19`, the exact rounded GELU at 12 fractional bits on `[−128, 128)`, the
identity above and 0 below (`Ops::gelu`, `src/model/ops.rs:399-425`). Its input is the
clamped output of `mlp.in` or `head.in`, of at most 19 bits on the v2 export, so that
every input has its row and the identity and 0 branches never run. The proof is one
pair lookup per hidden value into the table, whose value column is committed under
`com_W` (Part 7, Section 7.9) since the verifier would otherwise evaluate a polynomial
of `2^20` entries. Per token, a block's MLP commits 768 GELU outputs and the
remainders of 768 and 192 rescales, beside the parts of their clamps.

## 3.8 The embedding and the head

*Embedding* (`embed`, `src/model/forward.rs:34-60`). The model inputs are at 12
fractional bits and clamped by their input sites, 19 bits for the features and 17 for
the targets (`input.features:input`, `input.targets:input` in the export). The features
`(R, G, 4)` go through `embed.features`, `4 → 192` without bias, whose output is clamped
at 20 bits; the public column embeddings, at 12 fractional bits and 15 bits wide, are
added (`embed.column:add`); the targets `(R, 2)` go through `embed.target`, `2 → 192`
with a bias. The proof reads the column embeddings from `com_W` through a public
selection of their first `G` rows (Part 10, Section 10.2).

*Head* (`head`, `src/model/forward.rs:226-231`). `head.in`, `192 → 768` with a bias,
GELU, `head.out`, `768 → 10` with a bias, clamped at 20 bits, so that a logit lies in
`[−128, 128)`. The 10 logits at 12 fractional bits are the public output of a query.
The output softmax (`predict`, `src/model/forward.rs:280-290`) reads a second
exponential table, `exp_head`, with the temperature 0.9 folded in and no index shift;
it is computed by the model but not proven, since the verifier computes the argmax of
the logits itself.

## 3.9 The calibrated clamps, site by site

Table 3.2 gives the widths of the v2 export by kind of site and whether the proof
proves the clamp, checks a range or leaves it out. We read the calibrated widths from
the metadata of `params.safetensors` (272 site keys). The widths of the last four rows
are not those of the file: the loader derives them as the worst case of their operands
(`src/model/widths.rs`), so that no input reaches them.

**Table 3.2: the clamps of the v2 export.**

| Sites | Widths | In the proof |
|---|---|---|
| model inputs: features, targets | 19, 17 | range checks in phase A, public and checked by the verifier in a query, a proven clamp for a training row in the preprocessing proof and for a raw query row (Part 4) |
| column embeddings | 15 | none needed: parameters under `com_W`, whose widths the verifier knows from the checkpoint |
| linear layers (124) | 13 to 22 | proven clamp |
| attention outputs (36 sites) | 15 to 18 | proven clamp |
| LayerNorm outputs (36) | 17, derived (18 in the file) | range check, never binding (Section 3.6) |
| residual additions (36), column embedding addition | 18 to 23, 21, derived (18 to 22, 20 in the file) | none; one bit above the wider term |
| scores (36) | 31 to 39, derived (25 to 33 in the file) | none; their width less one sizes the checks of the softmax |
| LayerNorm variance | 44 (a constant, `VARIANCE_BITS`) | range check; no accepted input reaches it |

## 3.10 The widest integers and the field

Table 3.3 lists the widest honest integers of v2 over the 216 evaluation runs.

**Table 3.3: the widest integers of v2 (`docs/semantics.md`, Tables 4 and 6;
`docs/plan.md`, Section 4).**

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

We observe that every honest integer is far below the 62 bits of Part 2, Section 2.1,
and that the bounds which hold for every accepted input, not only the honest ones, are
below it too (52 bits for the linear layers, Section 3.3). This is what lets the whole
model live in a 64-bit field. DeepProve makes the same observation for its choice of
Goldilocks (its Section 4.1, "Integer to Fields").

*Why not defer every rescale.* v2 keeps the rescale of every linear layer. Deferring
them to the next LayerNorm would remove more remainders, but the integers would reach
93 bits, i.e. a field of 254 bits, which `docs/plan.md`, Section 3.8, prices at 6 to 8
times the proof for 1.8% of the one-time phase.

## 3.11 Fidelity

Table 3.4 gives the agreement of the argmax of the integer model with the float model
on the 216 evaluation runs (18 OpenML datasets, 3 seeds,
`N ∈ {128, 256, 512, 1024}`, 109,836 test rows).

**Table 3.4: fidelity of the proven semantics against float.**

| Semantics | Agreement | Worst dataset | Changed rows | Source |
|---|---|---|---|---|
| `zktfm-v1` | 99.922% | 99.80% (cmc) | 85 | `docs/semantics.md`, Table 5 |
| `zktfm-v2`, float preprocessing | 99.959% | 99.84% (steel-plates-fault) | 45, all with float margin below 0.05 | `docs/semantics.md`, Table 5 |
| `zktfm-v2`, fixed-point preprocessing (M9) | 99.964% | | 40 disagreeing rows | `docs/m9.md`, Table 3 |
| `taco-qk10-v2w`, `r = 1%` | 99.949% | 99.79% (mfeat-morphological) | 56 | `docs/t0.md`, Table 3 |
| `taco-qk10-v2w`, `r = 4%` | 99.975% | 99.92% (mfeat-morphological) | 27 | `docs/t0.md`, Table 3 |

`zktfm-v1` is v2 without its two deferrals: scores rescaled to 4 fractional bits, a
table of 4096 entries, and a division per pair. We observe that the deferral improves
fidelity rather than costing it, since it rounds once per output instead of once per
pair, and that no metric of v2 is detectably worse than float (accuracy +0.006 point,
`p = 0.85`; ROC-AUC +0.00001). The rows which change class are near-ties: every one has
a float margin below 0.05, the largest 0.012 (`docs/semantics.md`, Table 5). TACO's
log-loss is worse only because its 16-bit output softmax rounds tiny true-class
probabilities to 0; through a float softmax the same integer logits lose nothing
(`docs/t0.md`, Table 3). DeepProve reports perplexity and the cosine similarity of the
logits instead (Table 4 of the paper), which do not compare with an argmax agreement.

*Bit-exactness of Rust and Python.* The Rust model replays every operation under the
site names of the Python and compares each traced tensor by its SHA-256
(`src/model/trace.rs`, `src/model/check.rs`). It is bit-exact on every operation of 7
v2 runs, their caches, logits and probabilities (`docs/model.md`, "The v2 semantics"),
on the M9 statistics and inputs (`docs/m9.md`, `bit_exact_with_python`) and on every
shard cache, `Z`, context, cache and logits of the 7 TACO exports (`docs/t1.md`,
"Bit-exactness"). It computes on `i64` with checked arithmetic, which panics naming the
site on an overflow (`src/model/ops.rs:35-46`); its matrix products skip the checks
when the largest operands show that no partial sum can overflow
(`src/model/ops.rs:578-595`). Nothing in it is float: the tables are inputs.

## 3.12 TACO's integer model

TACO's integer version, `taco-qk10-v2w`, is v2 in each network with two differences
(`docs/t0.md`, Decisions 9 and 13; `src/model/taco.rs:1-16`):

1. the compressor's queries and keys leave their layers with 10 fractional bits rather
   than 8, so that its scores carry 20 and its table of `2^16` entries is indexed by
   `d` shifted right by 11 (the same derivation as above with `2^20` in place of
   `2^16`). This closes the fidelity gap of the compressor, and only the one-time phase
   proves it;
2. the predictor carries the clamps of v2 at every site a query reads, so that a TACO
   query has at most the widths of a v2 query (invariant O3 of `docs/taco.md`,
   Section 3).

The residual MLP between the networks has two linear layers with biases,
`z_to_pred.in` (`192 → 384`) and `z_to_pred.out` (`384 → 192`), each rescaled and
clamped, and its residual sum is clamped by a proven clamp. The context enters the
predictor at 12 fractional bits, the format of both streams (`docs/t0.md`, Decision
10). Table 3.5 sets the two models side by side as the prover sees them.

**Table 3.5: TabPFN v2 and TACO as the prover sees them.**

| | TabPFN v2 | TACO |
|---|---|---|
| Weight commitments | `com_W` | `com_Wg` (compressor and MLP), `com_Wf` (predictor) |
| One-time phase | preprocessing, phase A on `N` rows | preprocessing of the shard, phase A of `g` on `N` rows, `g` on `K` test rows, MLP, phase A of `f` on `K` rows |
| Cache of a query | `N` keys | `K_tot` keys |
| Query | phase B on `N` keys | phase B of `f` on `K_tot` keys |
| Queries and keys | 8 fractional bits | 10 in `g`, 8 in `f` |
| Exponential index shift | 7 | 11 in `g`, 7 in `f` |

We observe that everything TACO adds sits in the one-time phase, and that its query is
the query of TabPFN v2 on a smaller cache. This is the point of the port: the query
graph does not change shape, it shrinks (`docs/taco.md`, Section 3).

## 3.13 The export

The export writes safetensors files of `i64` tensors with a JSON metadata block, format
`zktfm-export-1` (`scripts/export_zktfm.py:66-87`, read by `src/model/export.rs`):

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
the layout of v2, with the clamps of v2 at every site a query reads) and one run file
per training set with its shards, `Z`, context, caches and query
(`scripts/export_taco.py`, `src/model/taco_export.rs`). The Rust loader refuses any
configuration other than the ones the graphs prove: `Arith::new` requires the deferred
division, queries and keys of 8 or 10 fractional bits, no score shift, an exponential
table of `2^16` entries of at most `2^16` and heads which split the lanes
(`src/tabpfn/arith.rs:104-155`). `Params::load` refuses any configuration but
`zktfm-v2` and any file without the deferred division (`src/model/export.rs:265-292`).

The weights are quantized once, in float, by the export; the verifier trusts the
checkpoint, i.e. recomputes `com_W` from the parameter file or accepts a published one
with its views proof (Part 8, Section 8.8).

In the next part, we describe the fixed-point preprocessing which turns the raw rows of
a table into the model inputs of Section 3.8.
