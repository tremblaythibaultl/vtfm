# Part 7. The query

This part describes the proof of a query: phase B of one test row, or of a batch of
rows, against the cache the one-time phase committed. It is the workload DeepProve
proves per token, with one difference of shape: DeepProve proves the last step of a
sequence of `t` tokens by re-running the whole sequence (Section 3.1), while our query
reads a committed cache and costs nearly the same at every training-set size for TACO.

## 7.1 The statement

The statement of a query is

    logits = PhaseB(W, KV, x),

for the parameters under `com_W` (`com_Wf` for TACO), the cache under `com_KV` and the
public row `x` (`src/tabpfn.rs:1-12`). The public inputs are the row and the 10 logits,
which are the graph's one output, `(column, logit)` of one column
(`src/tabpfn.rs:220-226`). The predicted class is the argmax of the logits, which the
verifier computes itself. The class probabilities, which need the output softmax, are
not part of the statement.

The row is given in one of two forms.

1. *Model inputs* (`Query::of_run`, `src/tabpfn.rs:87`). The features `(G, 4)` on the
   12-bit grid and the target `(2,)`. The verifier rejects an input outside the clamps
   of the input sites, 19 and 17 bits, which it can check itself since the inputs are
   public (`src/tabpfn.rs:156-173`). An input of 40 bits would otherwise wrap past `p`.
   This form trusts the float preprocessing and serves the benchmarks;
2. *Raw row* (M9, `Query::raw_of_run`, `src/tabpfn.rs:114`). The values and codes
   `(G, 2)` on the grid of the public schema, against the statistics under `com_S`. The
   verifier checks that every code is one of `{0, −2, 2, 4}`, that a value is zero where
   its cell is not finite and at the padding slot, and that a value has at most 40
   signed bits (`RawRows::check`, `src/tabpfn/prep.rs:309`). The graph derives the model
   inputs from the raw row and `com_S` (Section 7.3).

The verifier (`verify_rows_from`, `src/tabpfn.rs:707-768`) holds `com_W` as a `ComW`
(Part 5), `com_KV` with the digest the verifier of the one-time phase returned, and, for
a raw row, `com_S` with its digest and schema (`TrustedStats`). It works as follows:

1. it requires that every query of the proof is of one training set;
2. for raw rows, it recomputes the digest of `com_S` from the schema, the sizes and the
   commitment, and checks every raw row against the schema;
3. it recomputes the digest of `com_W` from the parameter file's metadata and the
   commitments, and that of `com_KV` from `N`, `C` and the commitment, and refuses a
   mismatch with the trusted digests;
4. it builds the graph from the parameter file, `N` and `G` alone (`graph_from`,
   `src/tabpfn.rs:284`), and its view of each query: the whole of `com_W`, `com_KV`,
   `com_S` for a raw row, the public inputs as values it holds, and the logits as the
   output (`public`, `src/tabpfn.rs:306-352`);
5. it observes the three digests (`observe_digests`, `src/tabpfn.rs:558`) on the
   transcript `zktfm-query`, and runs the verifier of the graph, `gkr::verify_batch`
   (Part 3).

For TACO, `taco::verify_queries` first checks that `com_W` is `com_Wf` of the trusted
checkpoint: the predictor's file is part `f` of the checkpoint, the checkpoint digest
follows from the two parts and the rate, and `com_W`'s digest is `com_Wf`'s
(`TrustedCheckpoint::check_com_wf`, `src/tabpfn/taco.rs:138-158`). The proof is then that
of a TabPFN v2 query with the predictor's file, against a cache of `K_tot` keys and, for
a raw row, `com_Sq` (`src/tabpfn/taco.rs:354-401`).

## 7.2 The graph of a query

The graph is phase B of v2 on the row's `C = G + 1` columns (`QueryGraph::build_from`,
`src/tabpfn/query.rs:319-365`):

1. *Embedding* (`src/tabpfn/query.rs:231-304`). The features' linear layer runs on the
   `(column, feature)` inputs, which are zero off their column; the target's linear
   layer adds its bias at the target column only, through the public one-hot
   `in.target_row` (`Bias::Row`); the column embeddings of `com_W` are read through a
   public selection of their first `G` rows, a matrix product; the three are added by a
   linear edge;
2. *The cache* is one committed input `(kv, block, column, key, dim)`;
3. *Twelve blocks* (`src/tabpfn/query.rs:84-228`). The feature attention is batched over
   the heads, the queries and keys transposed from `(column, head, dim)` to
   `(head, column, dim)` by relabelings. The item attention reads the block's head-0
   keys and values, slices of the cache at `(kv, block)`, and is batched over the
   columns, the six query heads being the free axis of the queries, so that the shared
   keys need no instance axis (`Heads { inst: "column", rows: "head", keys: "key" }`).
   The last block keeps the target column only, as a column axis of size one, and reads
   the cache's column `C − 1`. Each block has its residuals, three LayerNorms and its
   MLP with GELU (Part 4);
4. *Head.* `Linear 192 → 768` with bias, the GELU lookup, `Linear 768 → 10` with bias;
   the logits are the output, on which the verifier puts the first claim at a random
   point and evaluates it from the public logits.

The graph depends on the parameters' metadata and on `N` and `G` only, so that the
verifier never takes its shape from the proof. At equal `N` it has about 3,700 nodes
(`docs/taco.md`, Section 3, invariant O3). A head split, a transpose, a slice and an axis
of size one cost nothing in the proof; the item attention of a query has `6 · C · N`
pairs, against `6 · C · N²` for phase A.

## 7.3 A query from its raw row

Under `raw`, the embedding reads its inputs from `prep::query_inputs` rather than from
public model inputs (`src/tabpfn/query.rs:243-245`). The public tensors are the raw
values, the missing flags, the indicators `ι · 2^12` already on the feature columns, and
the target column `(0, −2^13)` (`query_public`, `src/tabpfn/prep.rs:977-1021`). The graph
adds 40 to 50 nodes (`docs/m9.md`, "The graphs"):

| Step | Relation |
|---|---|
| Imputation | `x' = r + (1 − φ) m`, from the public raw row and the slices of `com_S` |
| Division | `2^18 d + D' = 2D' · q + ρ`, `d = x' − μ`, with `ρ` and `2D' − 1 − ρ` range-checked to 26 bits |
| Clamp | `q = x + over − under`, `x` on 19 signed bits and the two excesses on 36 bits, with `over · (2^18 − 1 − x) = 0` and `under · (x + 2^18) = 0`, so that at most one excess is nonzero and only at its end of the range |
| Placement | the values of group `k` at column `k` of the features, and `2^12 T` at the target column |

The clamp of a query cell is a clamp, not a range check, since a test cell may lie
beyond 64 standard deviations of the training rows: 5 test cells of the 216 runs do,
all at `N = 128`, while no training cell does (`docs/m9.md`, Table 2). The raw row adds one opening, of `com_S`, and
1.1 to 1.8% of proof, with no measurable prover cost (`docs/bench.md`, Table 4). The
graph from there on is that of the model inputs, byte for byte.

## 7.4 Batches of queries

Several rows of one training set are proven in one proof by `prove_rows`
(`src/tabpfn.rs:406`), on `gkr::prove_batch` (Part 3, Section 3.5). The rows share the
openings of `com_W` and `com_KV` and the table sides of the LogUp instances, whose
multiplicities are summed over the rows and split by the prover into one share per row.
`--batch k` of `prove-online` sets the number of rows. A batch of 8 TACO queries at
`N = 8192` costs 8.09 s, 1.01 s per query, and 0.92 MB per query, against 1.60 s and
1.55 MB for one (`docs/bench.md`, Table 4).

## 7.5 How a query reuses the one-time phase

A query reads three commitments made once:

1. *`com_W`*, the whole view, one group opened once per proof whatever the number of
   layers (Part 5). Its digest binds the metadata, so that the shifts and clamps of the
   graph are those of the trusted checkpoint;
2. *`com_KV`*, the cache which the verifier of the one-time phase returned. A query
   makes two claims per block on it, slices at `(kv, block)` reached by relabelings, 24
   in all, which the opening batches into one (`docs/plan.md`, Section 3.5);
3. *`com_S`*, for a raw row, the statistics which the preprocessing proof bound to
   `com_R`. A query opens the slices `m`, `μ` and `D'` of its groups and `T`.

The verifier of queries pairs `com_KV` and `com_S` itself: both come from verifiers of
the same training set, and neither digest binds the other
(`Accepted::trusted_queries`, `src/tabpfn/prep.rs:1561`; `docs/m9.md`, "The statement").
For TACO the cache is `K_tot` keys of the predictor, and the verifier derives `com_Sq`
itself from the `com_S_0` the one-time verifier accepted (Part 6, Section 6.5).

*Why TACO's query is cheaper.* A query's prover is `a + b · C' + c · C' · N'` with `N'`
the padded keys of the cache (`docs/taco.md`, Section 3). TACO keeps the architecture of
v2 for its predictor, so that `a` and `b` are unchanged under invariant O3 (every site a
query reads has at most the width of v2's), while `N'` falls from `N` to `K_tot`. At
`N = 8192` and `r = 1%` the cache is of 82 keys. `docs/bench.md`, Table 1, measures a
TACO query at 1.54 to 1.60 s and 1.50 to 1.55 MB at every `N` from 1024 to 8192, and a
TabPFN v2 query at 3.03 s and 1.67 MB at `N = 2048`, growing by about 0.55 s per
doubling of `N`. The `cargo test` suite compares the counts of both graphs at
`N ∈ {128, 1024, 4096}` (invariant O2).

In the next part, we describe the performance architecture: memory, parallelism and the
measured costs.
