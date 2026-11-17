# Part 1. The model in floating point: a primer

This part builds, from zero, the machine-learning side of what zktfm proves. It
assumes no background in machine learning, only linear algebra. We say what a tabular
classifier is, what one layer of a transformer computes, how TabPFN v2 turns a table
into tokens and runs them through twelve such layers, why its inference splits into a
phase A on the training rows and a phase B on a test row, and what TACO adds. Every
quantity here is a real number, as in the float model the quantization starts from.
Part 2 then says how real numbers become integers, Part 3 applies it operator by
operator, and Part 5 states what is proven. Where a quantity matters for the proof, we
point forward to the part which proves it.

## 1.1 Tabular classification

A *table* has rows and columns. Each row describes one object (a patient, a website, a
transaction) by `F` numbers, its *features*, and carries a *label*, i.e. a class among
`K` classes, coded `0, …, K − 1`. The *training set* is `N` rows whose labels are
known. A *test row* is a row whose label we want. A *classifier* maps a test row, given
the training set, to `K` real numbers called *logits*, one per class. The predicted
class is the argmax of the logits. The *probabilities* are their softmax,
`p_c = exp(z_c / τ) / Σ_c' exp(z_c' / τ)` for a temperature `τ` (0.9 here), which only
matters when one wants a confidence and never changes the argmax.

For example, the dataset PhishingWebsites, which the benchmarks use, has `F = 30`
features per website and `K = 2` classes (phishing or not). A run takes `N` training
rows, e.g. `N = 1024`, and asks for the class of each test row.

The classical approach *trains* a model on the training set, i.e. fits its parameters
to the labelled rows, then applies it. TabPFN v2 (Hollmann et al., 2025) does not. It
is a neural network whose `7.2 · 10⁶` parameters were fitted once, before any use, on
millions of synthetic tables; the checkpoint we prove is
`tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, as the export's metadata names it. At
inference it reads the whole training set *and* the test row as its input, and outputs
the logits of the test row in one forward pass. The
training set is a part of the input, the *context*, which is why the model is called
an in-context learner or a *foundation model* for tables. For us this has two
consequences. First, there is no training to prove: the parameters are fixed public
constants, committed once (Part 5). Second, the cost of an inference grows with `N`,
since the model reads every training row for every test row.

Some cells of a table are missing (NaN) or infinite. TabPFN v2 handles these by an
*indicator* per cell, `ι = 0` for a finite cell, `−2` for NaN, `2` for `+∞` and `4` for
`−∞`, and by replacing the cell itself by the mean of its column
(`qtab/reference.py:25-27`).

## 1.2 Vectors, linear layers and the residual stream

A *token* is a vector of `E = 192` real numbers, which we call its *lanes*. A *linear
layer* of `n` inputs and `n'` outputs maps a vector `x ∈ R^n` to `W x + b`, with a
weight matrix `W ∈ R^{n' × n}` and an optional bias `b ∈ R^{n'}`. When it is applied to
many tokens at once we write `X Wᵀ + B`, with one token per row of `X` and `B` the bias
repeated on every row. A linear layer is the only place where the parameters enter;
everything else is a fixed function. In TabPFN v2 the 124 linear layers hold all but
the column embeddings of Section 1.5, and only three have a bias: the target embedding
and the two layers of the head (`qtab/reference.py:224-233`).

A *transformer* is a stack of `L` identical *blocks* (`L = 12` here), each of which
updates every token. The tokens which flow from block to block are the *residual
stream*. A block never replaces a token: it adds a correction to it, `x ← x + f(x)`,
which is called a *residual connection*, then renormalises it (Section 1.4). As such,
the stream at the end of block `i` is the stream at its start plus what the block
added.

## 1.3 Attention

Attention is how a token reads from other tokens. It works as follows, for a set of
`S` tokens `x_1, …, x_S`, each of `E` lanes:

1. every token emits a *query* `q_i = W_Q x_i`, a *key* `k_i = W_K x_i` and a *value*
   `v_i = W_V x_i`, three linear layers of `E → E` without bias;
2. the *score* of the pair `(i, j)` is the dot product `s_ij = ⟨q_i, k_j⟩`. A large
   score means that token `i` "asks for" what token `j` "offers";
3. the *attention weights* of row `i` are the softmax of its scores, scaled by
   `1/√D`:
   `a_ij = exp((s_ij − m_i)/√D) / Σ_j' exp((s_ij' − m_i)/√D)` with
   `m_i = max_j s_ij`. The weights are positive and sum to 1 over `j`. Subtracting the
   maximum changes nothing mathematically, since it multiplies the numerator and the
   denominator by the same factor, but it keeps every exponent at most 0;
4. the output of token `i` is the weighted average of the values,
   `o_i = Σ_j a_ij v_j`;
5. an *output projection* `W_O`, a fourth linear layer, maps `o_i` back to the stream.

*Heads.* The `E = 192` lanes are split into `H = 6` *heads* of `D = 32` lanes, head `h`
being lanes `[32h, 32h + 32)` of the query, key and value (`src/model/tensor.rs:145`).
Each head runs steps 2 to 4 on its own 32 lanes, with its own scores and weights, and
the six outputs of 32 lanes are concatenated back into 192 lanes before `W_O`. Six
heads let a token read six different things at once. The factor `1/√D = 1/√32` keeps
the scores of a dot product of 32 terms at a scale where the softmax is not saturated.

A small example with one head of `D = 2` lanes (the factor `1/√2` instead of `1/√32`)
and three tokens: let `q_1 = (1, 0)`, `k_1 = (1, 0)`, `k_2 = (0, 1)`, `k_3 = (2, 0)` and
`v_1 = (1, 0)`, `v_2 = (0, 1)`, `v_3 = (1, 1)`. The scores of token 1 are `(1, 0, 2)`,
the maximum is 2, the shifted exponents are `(−1, −2, 0)/√2 = (−0.71, −1.41, 0)`, the
exponentials `(0.49, 0.24, 1)`, their sum 1.74, the weights `(0.28, 0.14, 0.58)`, and
the output `o_1 = 0.28 v_1 + 0.14 v_2 + 0.58 v_3 = (0.86, 0.72)`. Token 1 reads mostly
from token 3, whose key is the most aligned with its query.

*Cost.* For `S` tokens, a head computes `S²` scores, `S²` exponentials and `S² · D`
products for the outputs. This quadratic term is what dominates zktfm's one-time
phase. Part 3, Section 3.5, gives the integer version of the five steps, and Part 7,
Section 7.6, its proof.

## 1.4 LayerNorm, the MLP and GELU

*LayerNorm.* After each residual addition, each token is normalised over its own 192
lanes: with `μ = (1/E) Σ_i x_i` and `σ² = (1/E) Σ_i (x_i − μ)²`,

    LN(x)_i = (x_i − μ) / √(σ² + ε),    ε = 10⁻⁵.

The output has mean 0 and variance about 1 whatever the scale of the input, which
keeps the stream from growing block after block. In general a LayerNorm has a learned
gain and offset per lane; those of TabPFN v2 have neither (`qtab/reference.py:177-180`).
A consequence we use later: since `(x_i − μ)² ≤ Σ (x_j − μ)² = E σ²`, every output is
at most `√E = √192 ≈ 13.9` in absolute value.

*The MLP.* The last sub-layer of every block is a *multilayer perceptron* on each
token separately: `x ↦ W₂ GELU(W₁ x)` with `W₁ ∈ R^{768 × 192}` and
`W₂ ∈ R^{192 × 768}`, i.e. a hidden width `X = 768`, no bias. GELU is a fixed
non-linear function applied lane by lane,

    GELU(x) = x · Φ(x) = (x / 2) · (1 + erf(x / √2)),

with `Φ` the standard normal distribution function (`qtab/reference.py:182-183`). It
is close to 0 for `x ≤ −3`, close to `x` for `x ≥ 3`, and smooth in between, e.g.
`GELU(1) = 0.841` and `GELU(−1) = −0.159`. Without such a non-linearity the two layers
would collapse into one linear map.

A block of TabPFN v2 is then *post-norm*: each sub-layer adds its output to the
stream, then the sum is normalised (`qtab/reference.py:337-345`).

```text
  x ─┬─► FeatAttn ─► (+) ─► LN (norm1) ─┬─► ItemAttn ─► (+) ─► LN (norm2) ─┬─► MLP ─► (+) ─► LN (norm3) ─► next block
     └──────────────────┘               └───────────────────┘              └─────────────┘
                 residual connections: each sub-layer's input is added to its output
```

## 1.5 TabPFN v2: from a table to tokens

*Cells, groups and columns.* TabPFN v2 does not make one token per row, as a language
model makes one per word. It makes one token per *cell group*. The `F` features of a
row are cut into `G = ⌈F / 2⌉` groups of two, the last one padded with a zero feature
when `F` is odd. Each row then becomes a sequence of `C = G + 1` tokens: one per group,
and one for the label, the *target column*. The export supports at most 16 groups,
since its column embeddings have 16 rows, i.e. `F ≤ 32` and `C ≤ 17` (`max_groups`,
`src/model/export.rs:135`). PhishingWebsites has `G = 15` groups and `C = 16`
columns. The input of the model is therefore a three-dimensional array of `R = N + M`
rows (`N` training rows, `M` test rows), `C` columns and, once embedded, `E = 192`
lanes:

```text
                 group 0     group 1    …   group G−1    target
  train row 0  [x00 x01]   [x02 x03]   …   [·  · ]      [y_0 ]
  train row 1  [ …     ]   [ …     ]   …   [ …   ]      [y_1 ]
     …                                                    …
  test row     [ …     ]   [ …     ]   …   [ …   ]      [ ? ]
                  │ embed each cell group into a token of 192 lanes
                  ▼
           stream of shape (R, C, E) = (rows, columns, lanes)
```

*Embedding.* A group token is a linear layer `4 → 192`, without bias, of four numbers:
the two (preprocessed) feature values and their two indicators. A *column embedding*,
a public vector of 192 lanes which depends on the index of the group only, is added to
it, so that the model can tell the columns apart; it is drawn from a fixed random seed
and mapped by a linear layer of the checkpoint, so that it is a constant of the
checkpoint (`qtab/reference.py:269-276`). The target token is a linear layer `2 → 192`
with a bias, of two numbers: the label code and its indicator. A training row has its
label `y` with indicator 0. A test row has no label: its target is the mean training
label with the NaN indicator `−2`, i.e. "missing", and the target encoding of the
library, the rank of a value among the distinct training labels, turns that mean into
`T = ⌈(1/N) Σ y⌉` when the labels are `0, …, K − 1` (`qtab/reference.py:106-113`,
`qtab/intprep.py:205-212`).

*Two attentions per block.* Each block attends twice, along each axis of the table:

1. the *feature attention* runs among the `C` tokens of one row, separately for each
   row, with six heads. It lets the token of a group read the other groups of the same
   row and its label;
2. the *item attention* runs among the rows of one column, separately for each column,
   with six heads. It is where a row is compared with the training rows. Its keys and
   values come from the training rows only. A training row attends to every training
   row, itself included. A test row attends to the training rows with its six query
   heads, but against the keys and values of head 0 alone, shared by the six heads,
   which is called *multi-query* attention (`qtab/reference.py:294-319`). No row ever
   attends to a test row.

*The head.* After the twelve blocks, the target token of the test row goes through
`Linear 192 → 768` with a bias, GELU and `Linear 768 → 10` with a bias. The result is
10 logits, of which the first `K` are the classes of the dataset
(`qtab/reference.py:347-351`). The softmax at temperature 0.9 of those `K` logits gives
the probabilities (`qtab/reference.py:363-373`).

*The preprocessing.* Before the embedding, the raw cells are standardised with
statistics of the training rows: a missing cell is replaced by the mean of the finite
training cells of its feature, then every cell becomes `(x − mean) / std`, clipped to
`±100`, and multiplied by `√(2/u)` with `u ∈ {1, 2}` the real features of its group
(`qtab/reference.py:66-117`). As such, a training column has mean 0 and standard
deviation `√(2/u)`, i.e. 1 in a group of two real features. The library also drops
the features which are constant on the training rows. Part 4 gives the fixed-point
version which zktfm proves.

*What exactly is the float model.* The library which ships TabPFN v2 does more than one
forward pass: by default it averages several passes over shuffled and transformed
copies of the table (an *ensemble*), and transforms outlying values first. The
quantization study turns all of this off and rewrites the single forward pass with
every operation explicit (`qtab/float_model.py:19-48`, `qtab/reference.py`). In
float64 this rewrite gives the library's logits to `10⁻¹²`, and against the float32
library it predicts the same class on every test row of 288 runs (`docs/reference.md`
in `../quantization_experiments`). This single pass is the float model which zktfm's
integer model approximates.

Table 1.1 collects the sizes. We verified the architecture constants in the metadata
of the exported parameter file (`arch`, read by `src/model/export.rs:127-136`).

**Table 1.1: the sizes of TabPFN v2.**

| Symbol | Meaning | Value |
|---|---|---|
| `F` | features of the table | at most 32 |
| `G` | feature groups, `⌈F/2⌉` | at most 16 (15 on PhishingWebsites) |
| `C` | columns of a row, `G + 1` | at most 17 (16 on PhishingWebsites) |
| `N` | training rows | 128 to 8192 in the notes |
| `M` | test rows | 1 per query, or a batch |
| `E` | lanes of a token | 192 |
| `H`, `D` | heads, lanes per head | 6, 32 |
| `L` | blocks | 12 |
| `X` | hidden width of the MLP | 768 |
| `n_out` | logits | 10 |
| | linear layers, parameters | 124, 7,235,146 integers in the export |

## 1.6 The two phases and the cache

The computation of a training row never reads a test row: the feature attention stays
within its row, and the item attention of a training row reads training rows only. As
such, the stream of the training rows, and their keys and values in every block, are
a function of the training set alone, the same for every test row. This splits the
inference in two (`qtab/twophase.py:204-266`, `src/model/forward.rs:127-224`):

1. *Phase A* runs the `N` training rows through the twelve blocks and keeps, for each
   block, the keys and values of head 0 of its item attention for every training row
   and every column, two tensors of shape `(N, C, 32)`. These are exactly what a test
   row reads, since its six heads share head 0. In the last block a test row needs its
   target column only, since the head reads nothing else, so phase A computes that
   block on the target column alone and keeps `(N, 1, 32)`. The result is the *cache*,
   or *KV cache*, of `2 · D · N · ((L − 1) · C + 1)` numbers
   (`src/model/forward.rs:28-31`): at `N = 1024` and `C = 16`, `11.6 · 10⁶`;
2. *Phase B* runs one test row through the twelve blocks, its item attention reading
   only the cache, then the head.

On all 216 evaluation runs of the quantization study the two phases give the same
outputs as the one-shot pass, bit for bit in the integer model, and a test row alone
gives its row of a batch (`docs/two_phase.md` in `../quantization_experiments`).

The split is what makes zktfm's statement possible. The cost of phase A is quadratic in
`N`: the item attention of one block has `H · C · N²` pairs, `10⁸` at `N = 1024` and
`C = 16`. Phase B has `H · C · N` pairs, `10⁵` at the same size. Phase A depends on the
training set only, so we prove it once per training set and commit its cache; each
query then proves phase B against that commitment (Part 5). In DeepProve's language,
phase A is the prompt and the cache is the KV cache, which DeepProve chooses not to
prove (its Section 1.1); a tabular model, whose prompt is fixed for many queries, is
the case where proving it once pays.

## 1.7 TACO: compressing the context

TACO (Zabërgja et al., ICML 2026) makes the cache of a query much smaller than `N`. It
is two networks of the TabPFN v2 architecture, a *compressor* `g` and a *predictor* `f`,
with a small MLP between them, trained jointly (`docs/taco.md`, Section 1;
`qtab/taco.py:1-33`). It works as follows:

1. the `N` training rows are cut into *shards* of at most `N_max` rows, in order; a
   shard of `n` rows keeps `K = max(1, ⌈n · r / 100⌉)` rows, `r` being the compression
   rate in percent, 1 by default (`qtab/taco.py:134-136`);
2. the compressor runs phase A on the `n` rows of the shard, its last block on every
   column rather than on the target column only, then runs copies of the shard's last
   `K` rows as test rows against that cache, through all twelve blocks and on every
   column, without the head. Their stream after the last block is `Z`, of shape
   `(K, C, 192)`. Since these `K` rows attended to the whole shard in every block, `Z`
   is a learned summary of the shard;
3. a residual MLP, `z + W₂ GELU(W₁ z + b₁) + b₂` with a hidden width of 384, maps each
   token of `Z`. The rows of all shards, `K_tot` in all, are the *context* of the
   predictor;
4. the predictor runs phase A on the context, entering its block 0 as a stream with no
   embedding, which gives a cache of `K_tot` keys;
5. a query is phase B of TabPFN v2 with the predictor's parameters against that cache.
   Its target is code 0 with the NaN indicator, not `T` (`qtab/taco.py:18-21`).

At `N = 8192` and `r = 1%`, one shard keeps `K_tot = 82` rows, so that a query attends
to 82 keys rather than 8192. Everything TACO adds sits in the one-time phase; the query
has the shape of a TabPFN v2 query on a smaller cache. zktfm proves one shard, i.e.
`N ≤ N_max` (Part 9, Section 9.5).

In the next part, we say how the real numbers of this part become integers, and what a
proof must check about each integer operation.
