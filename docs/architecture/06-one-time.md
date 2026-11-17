# Part 6. The one-time phase: preprocessing, chunks and boundaries

This part describes the proof of the one-time phase: the preprocessing of the raw
training rows (M9), phase A cut into chunks which are proven apart and chained by
committed boundaries (M6), and TACO's chaining of its compressor, MLP and predictor
(T3). It plays the role of DeepProve's Section 4.5, "Distributed DeepProve Prover",
which partitions the graph into chunks of consecutive layers and links them by
committing to their inputs and outputs. The idea is the same. The differences are that
our chunks are proven in independent transcripts under one statement digest, that a
boundary is committed once and read by both its producer and its consumer, and that
the cut may also split a block by columns.

## 6.1 The preprocessing proof (M9)

*Statement.* The data owner commits to the raw training rows as `com_R`, three
tensors (`docs/m9.md`, "The statement"; `src/tabpfn/prep.rs:548`):

| Tensor | Layout |
|---|---|
| `raw.values` | `(row, group, slot)` |
| `raw.codes` | `(row, group, slot)` |
| `raw.labels` | `(row)` |

Its digest binds `N`, `G` and the schema, i.e. the number of classes and each feature's
exponent (`com_r_digest`, `src/tabpfn/prep.rs:602`). The prover fits the statistics
and commits them as `com_S`, one tensor `(stat, group, slot)` whose four rows are `m`,
`μ`, `D'` and `T` (`src/tabpfn/prep.rs:102-107`, `src/tabpfn/prep.rs:559`), and commits
the model inputs as `com_X`. The preprocessing proof shows that `com_X` and `com_S` are
functions of `com_R`, entry by entry. Its transcript is `zktfm-prep` then the digest of
the three digests (`src/tabpfn/prep.rs:1439-1451`). On acceptance its verifier returns
`com_X` with its digest, which the verifier of phase A trusts, and `com_S` with its
digest and the schema, which the verifier of queries trusts.

*Relations* (`prep_graph`, `src/tabpfn/prep.rs:984`; `docs/m9.md`, "The graphs"). The
graph has 95 to 96 nodes. With `φ` the finite flag of a cell and `x' = r + (1 − φ) m`:

1. the padding slot is masked out of the raw tensors;
2. the finite flags are looked up from the codes, `(ι / 2, φ)` in a table of 4 rows;
3. the imputation value by `2 Σ φ r + n = 2 n m + ρ` with `ρ` and `2n − 1 − ρ`
   range-checked, `n = Σ φ`; the mean `μ` likewise over `x'`;
4. `m` and `μ` range-checked to 41 bits, and every finite raw cell is `μ + d` with `d`
   range-checked to 26 bits, so that no sum wraps;
5. the squares summed over the rows, range-checked to 50 bits and shown nonzero at
   every feature by an inverse witness, `Q · Q^{-1} = 1` (the precondition that every
   real feature is non-constant); `D = D' + real − 1` range-checked to 25 bits (24
   above 4096 rows) and pinned by the two inequalities
   `D² (N − 1) κ ≤ 4^h Q < (D + 1)² (N − 1) κ`, each gap range-checked to 40 bits, so
   that no square root or reciprocal is ever a witness;
6. each cell's value read from `com_X`, checked by the division
   `d · 2^(13+h) + D' = 2D' · v + ρ` with `ρ` and `2D' − 1 − ρ` range-checked, and
   range-checked to the 19 bits of the input site: the honest training values never
   clip, so the range check is the clamp. Each indicator is `2^12 ι`;
7. the targets are `(2^12 y, 0)`; each label is the index of its committed one-hot over
   the `K` classes, a bit per class summing to one; each class's count is shown
   nonzero by an inverse witness; and `T` comes from `N T = Σ y + ρ` with
   `ρ ∈ [0, N)`.

None of the model inputs is new advice: the values are those of `com_X`, and the proof
commits only the flags, the remainders, the inverses and the one-hots. The widths hold
for `2 ≤ N ≤ 8192` (`MAX_ROWS`), which the graph enforces, and constant assertions check
that no relation wraps: `N · 2^(2·26 − 2) ≤ 2^63` for the sum of squares and
`2^(2·25) (N − 1) · 2 < 2^63` up to 4096 rows, `2^(2·24) (N − 1) · 2 < 2^63` up to 8192
(`src/tabpfn/prep.rs:56-100`). Above 4096 rows the grid of the raw rows is one bit
coarser and the divisor one bit narrower (`docs/scale.md`, Section 1). `docs/m9.md`
still says in two places that the graph refuses `N` past 4096; that was the bound
before TACO needed 8192 rows, and the code now takes 8192.

The proof costs about 0.6 s, 0.6 MB and 0.7 GB at `N = 1024` on the laptop, a hundredth
of a block chunk; four fifths of its prover is the commitment of the multiplicities of
its range tables (`docs/m9.md`, Table 5).

*Where it runs.* For TabPFN v2 the preprocessing proof is its own command,
`prove-prep` (`src/main.rs:924`), and `prove-offline` starts from `com_X`. The verifier of
queries pairs the `com_S` of the preprocessing verifier with the `com_KV` of the
verifier of phase A, both of the same `com_X` (`docs/m9.md`, "The statement"). For TACO
the preprocessing proof of the shard is part of the one-time statement
(`src/tabpfn/taco_offline.rs:1-28`). `prove-online --raw` commits `com_S`, or under
TACO `com_S_0`, from the export's statistics without running the preprocessing proof;
with `--trust-com-s` its verifier refuses statistics other than those the verifier of
the preprocessing or of the one-time phase returned, and under TACO derives `com_Sq`
itself (`src/main.rs:658-730`).

## 6.2 Phase A as graphs

The graphs of phase A are those of the query, built by the same relations of
`src/tabpfn/arith.rs`, over the `(row, column, lane)` stream of the `N` training rows
(`src/tabpfn/chunk.rs:1-31`). A linear layer takes the rows as the instance axis of its
product and the columns as its free axis, so that its weights are one operand which
every row shares (`ROWS`, `src/tabpfn/chunk.rs:261`).

1. *Embedding* (`src/tabpfn/chunk.rs:304-386`). The features `(row, group, feature)`
   and targets `(row, target)` of `com_X` are range-checked to the clamps of the input
   sites, 19 and 17 bits, since the verifier sees them only through their commitment;
   the token of group `g` is placed at column `g` and the target's at column `C − 1` by
   a linear edge with placements;
2. *Feature attention.* One attention per head, batched over the rows, between the `C`
   columns of a row;
3. *Item attention.* One attention per head, batched over the columns, between the `N`
   rows (`src/tabpfn/chunk.rs:582`). A head is the slice of its queries, keys and values
   at an index of the head axis; the six outputs are placed back at their heads by one
   linear edge and merged into the lanes (`src/tabpfn/chunk.rs:471`);
4. *The cache* (`bind_cache`, `src/tabpfn/chunk.rs:533`). `com_KV` is a committed input,
   and each block's head-0 keys and values must equal its slice at `(kv, block)`, a
   zero-check per slice. The last block keeps the target column only: its keys and
   values are placed at column `C − 1` of a tensor of all `C` columns, and the
   zero-check is against that tensor, so that the other columns of the last block are
   pinned to zero and `com_KV` is a function of `com_X` entry by entry.

At `C = 16` a block chunk has 524 to 539 nodes, block 0 588 and the last block 261, with
101 zero-checks and vanishing products and 192 lookup sites in 22 instances in block 3
(`docs/offline.md`, "The graphs of phase A").

## 6.3 Cuts, chunks and boundaries

A *chunk* is the part of phase A one proof covers, and a *cut* says which
(`src/tabpfn/chunk.rs:95-168`):

1. `Cut::None`: one chunk, `all`, the whole phase;
2. `Cut::Block`: one chunk per block, `block i`, the embedding in block 0. This is the
   default of `prove-offline`;
3. `Cut::Column`: each block but the last is split into `pre i` (up to the queries, keys
   and values of its item attention, the embedding in block 0), one `column i c` per
   column (the item attention of that column), and `post i` (from the attention outputs
   on); the last block, which has no item attention, is one chunk.

At `C = 16` the three cuts have 1, 12 and 199 chunks. A tensor which one chunk produces
and another reads is a *boundary* (`src/tabpfn/chunk.rs:170-231`): the residual stream
`stream i` entering each block but the first, `(row, column, lane)`; and under the cut
by columns, within each block, the output of its first LayerNorm `block i.x1`, and the
queries, keys, values and attention output of each column, `block i.item.{q,k,v,y}.c c`,
in the layout `(head, row or key, dim)` of the attention of one column.

*How a boundary binds two chunks.* A boundary is committed once by the prover, outside
the proofs, and is an input of both chunks. The producer shows it equal to what it
computes by a zero-check named after it (`produce`, `src/tabpfn/chunk.rs:294`), and the
consumer reads it as an input. A boundary is a committed input which no edge defines,
so its opening shows zeros off its real positions. Every boundary has one producer, and
each chunk's inputs are either inputs of the statement or boundaries, which their
producers prove to be the values they compute from their own inputs, down to `com_X`.
As such, the chunks together prove the phase. `docs/offline.md` gives the forgery which
this stops: a stream after block 0 changed by one, blocks 1 on proven from it, every
chunk but block 0 verifying; block 0 is then rejected at the zero-check `stream1`.

*The statement digest* (`src/tabpfn/offline.rs:459-474`). The prover commits to the
cache and every boundary before it proves any chunk (`Offline::new`,
`src/tabpfn/offline.rs:158`). The digest of the statement is

    H("zktfm offline" ‖ d(com_W) ‖ d(com_X) ‖ d(com_KV) ‖ len(cut) ‖ cut ‖ d(boundaries)),

where `d(boundaries)` binds every boundary's name, layout and commitment
(`digest_of("boundaries", …)`, `src/tabpfn/offline.rs:815`). Each chunk is proven in a
transcript of its own, `zktfm-offline`, then the statement digest, then the chunk's
label, e.g. `block 3` or `column 3 5` (`src/tabpfn/offline.rs:477-482`), then the
binding of its graph and commitments of Part 3. As such, the chunks are proven apart, in
any order and on as many machines, and a chunk proof cannot be moved to another chunk,
cut or statement. Every cut proves the same statement and gives the same `com_KV`.

```text
   com_X ──► [block 0] ══stream1══► [block 1] ══stream2══► … ══stream11══► [block 11]
                │                      │                                      │
                └──── keys/values ─────┴────────── zero-checks ───────────────┴──► com_KV
   statement = H(com_W, com_X, com_KV, cut, boundaries); chunk i's transcript = (statement, label i)

   cut by columns, inside block i:
   [pre i] ══ x1, q_c, k_c, v_c (one group per column) ══► [column i c] ══ y_c ══► [post i]
```

*The commitments a chunk reads* (`prove_from`, `src/tabpfn/offline.rs:671-704`; the
verifier's `Statement::public`, `src/tabpfn/offline.rs:835-866`). A chunk reads the parts
of `com_W` its graph names, `com_X`, `com_KV`, the boundary groups it names, and the
public selection of the column embeddings. Under the cut by columns the four boundaries
of one column are one commitment, which `pre i`, `column i c` and `post i` all open, so
that its rows are paid once per opening (`docs/scale.md`, Section 7). Under the column
cut the heads are the instance axis, so that the sumchecks skip the padded heads (6 as
4 + 2), but the committed boundaries span 8 heads.

*The verifier* (`offline::verify`, `src/tabpfn/offline.rs:895-934`). It recomputes the
digests of `com_W` and `com_X` from the parameter file, the commitments and the sizes it
trusts, and refuses any mismatch (`Statement::new`, `src/tabpfn/offline.rs:792-830`); it
recomputes the digest of `com_KV` and of the boundaries and the statement digest; it
requires exactly the chunks of the cut, in order, and may insist on one cut; and it
verifies each chunk in its transcript, against the graph it builds itself from the
parameter file and the sizes. On acceptance it returns the digest of `com_KV`, which a
verifier of queries then trusts.

## 6.4 The prepared statement and verify-offline

A process of the one-time phase used to run the pass of phase A over all 12 blocks and
commit every boundary for the digest, although a block chunk opens 2 of 11 boundaries
and a column chunk 4 of 726 (`docs/speed.md`, Section 8). The statement is now made once:

1. `prove-offline --prepare DIR` runs the pass of phase A (`phase_a_pass`,
   `src/tabpfn/chunk_advice.rs:79`), commits `com_KV` and the boundaries, and writes the
   statement (`statement.json`, written last, with the digests of `com_W` and `com_X`,
   the commitments of the cache and of every boundary, and the statement digest), the
   cache and the value of every boundary, one binary file each (`Offline::save`,
   `src/tabpfn/offline.rs:257-292`; the format at `src/tabpfn/offline.rs:421-455`);
2. `prove-offline --prepared DIR --chunk i,j,…` (`Offline::load`,
   `src/tabpfn/offline.rs:301-386`) recomputes `com_W` and `com_X` from the export and
   refuses a statement of another `com_W`, `com_X`, training set or cut; reads the
   cache, commits it again and refuses a commitment which is not the statement's;
   recomputes the statement digest and refuses a mismatch; and reads and commits again
   only the boundaries its chunks read, each of which must be the statement's
   commitment. Nothing of the pass of phase A is run. Each chunk is then proven from
   its own witness (`chunk_witness`, `src/tabpfn/chunk_advice.rs:590`), which reruns the
   model on that chunk from the stream or boundaries it starts from;
3. `--no-verify` leaves the verification to `verify-offline`. Each chunk is written to
   `chunk-<index>.json` with the statement it was proven against (`src/main.rs:1311-1331`);
4. `verify-offline --proofs DIR` (`src/main.rs:1073-1169`) recomputes `com_W` and `com_X`
   from the export, reads every chunk file, requires that they share one statement, one
   cut, one `com_KV` and one set of boundaries, refuses a chunk given twice or a file of
   no chunk of the cut, and calls `offline::verify`, which refuses a missing chunk. It
   prints the digest of `com_KV`.

The verifier trusts nothing of `DIR`. The chunk files are the same bytes with and
without a prepared statement (`docs/speed.md`, Section 8). Its use is the cut by
columns, whose 199 chunks fill the cores of a node; under the cut by blocks the pass is
on the path of every process either way, and the gain is in compute, not in latency.

## 6.5 TACO's one-time phase

The one-time phase of TACO on one shard chains five commitments
(`src/tabpfn/taco_offline.rs:1-28`; `docs/t3.md`, Section 2):

    com_R ──prep──► com_X_0, com_S_0 ──g, phase A──► com_KVg_0 ──g, K test rows──► com_Z_0
          ──MLP + f, phase A──► com_KV.

The verifier holds the TACO checkpoint, `com_Wg` and `com_Wf` under the checkpoint digest

    H("zktfm TACO checkpoint" ‖ checkpoint name ‖ SHA-256 ‖ r ‖ N_max ‖ d(com_Wg) ‖ d(com_Wf)),

each field length-prefixed (`checkpoint_digest`, `src/tabpfn/taco.rs:54-79`), and `com_R`
with the digest it trusts. It derives the shard and `K = max(1, ⌈N r / 100⌉)` from `N`,
`r` and `N_max`, and refuses `N > N_max`, since several shards are not implemented
(`Sizes::of`, `src/tabpfn/taco_offline.rs:100-119`). The prover commits, before any proof,
`com_X_0` and `com_S_0` (the preprocessing proof of M9 on the shard), `com_KVg_0` (the
compressor's cache of `N` keys on every column of every block) and the boundaries of its
cut, `com_Z_0` (`(K, C, 192)`), and `com_KV` (the predictor's cache of `K` keys) and the
boundaries of its cut. The statement digest binds, each field length-prefixed, the
checkpoint digest, the digest of `com_R`, `N`, `G`, `N_max`, the number of shards, the
shard's bounds, `K`, `K_tot`, `r`, the digests of `com_X_0`, `com_S_0`, `com_KVg_0`, the
compressor's cut and boundaries, `com_Z_0`, the predictor's cut and boundaries, and
`com_KV` (`src/tabpfn/taco_offline.rs:326-350`).

The chunks are (`chunks`, `src/tabpfn/taco_offline.rs:158-178`):

1. `g0 block 0` to `g0 block 11`, phase A of the compressor under its cut, its last
   block on every column and binding the keys and values of every column to `com_KVg_0`
   (`Net::Compressor`, `src/tabpfn/chunk.rs:62-87`);
2. `g0 rows K`, the compressor's `K` test rows: the last `K` rows of `com_X_0`, selected
   at public positions, with the target `2^12 T` of `com_S_0` and the public indicator
   `−2^13`, run through every block on every column. Their item attention reads the `N`
   keys of `com_KVg_0`, batched over the columns, the six heads sharing the head-0
   keys, which is the rectangular `K × N` attention of the same relation as phase A's
   `N × N` and a query's `1 × N` (`docs/t3.md`, Section 3). The stream after the last
   block is produced as `com_Z_0` by the zero-check `z`;
3. `f all` (or `f block i` above `K_tot = 256`), phase A of the predictor: the chunk of
   block 0 reads `com_Z_0`, proves the MLP of `com_Wg` (its part `z_to_pred` alone, with
   both layers rescaled and clamped, the GELU looked up and the residual sum clamped by a
   proven clamp) and passes the context to block 0 as its stream; the rest is TabPFN
   v2's phase A, its last block on the target column, binding `com_KV`
   (`ONE_CHUNK_CONTEXT`, `src/tabpfn/taco_offline.rs:66-77`).

Each chunk's transcript is `zktfm-taco-offline`, the statement digest, then a label which
names its network, `g0 block 3`, `g0 rows 11` or `f all` (`src/tabpfn/taco_offline.rs:145-156`,
`src/tabpfn/taco_offline.rs:353`). The verifier (`taco_offline::verify`,
`src/tabpfn/taco_offline.rs:1519-1559`) checks the checkpoint, verifies the preprocessing
proof against `com_R`, recomputes every digest and the statement digest, requires the
chunks of the statement in order, and verifies them in parallel. On acceptance it returns
the digest of `com_KV` and `com_S_0` with its schema; `OneTimeAccepted::trusted_queries`
gives the verifier of queries what it trusts (`src/tabpfn/taco_offline.rs:1314`).
`--prepare` and `--prepared` exist for TACO too: the statement holds the preprocessing
proof and the commitments of both networks, and a prepared process remakes `com_X_0` and
`com_S_0` from the run (`docs/taco.md`, "After the port").

*Order of the rows.* TabPFN v2 is invariant under a permutation of its training rows.
TACO is not: the order fixes the shards and which rows are the compressor's test rows.
The statement therefore binds the order of `com_R`, as the data owner committed it
(`docs/taco.md`, Section 2).

*The statistics of the queries.* A raw query reads `com_Sq`, i.e. the statistics of
`com_S_0` with the target code set to 0, committed at the sizes of the queries, `K_tot`
rows (`docs/taco.md`, Decision 6). The verifier of queries derives it itself
(`TrustedQueryStats::derive`, `src/tabpfn/taco.rs:359`; `OneTimeAccepted::query_stats`,
`src/tabpfn/taco_offline.rs:1324`). The prover sends the statistics in the clear; the
verifier commits them again at the shard's sizes and refuses them unless the commitment
and its digest are those of the accepted `com_S_0`, then sets the target to 0 and commits
`com_Sq`. The commitments are deterministic, since the proofs are not hiding, so that
committing again costs the verifier one small commitment and no opening. As such, the
statistics a raw query is preprocessed under are those the preprocessing proof bound to
`com_R`. `verify-offline --taco` prints the digest of `com_S_0`, which
`prove-online --taco --raw --trust-com-s` takes, as `--trust-com-kv` takes that of
`com_KV`.

In the next part, we describe a query, which reads the cache this phase outputs.
