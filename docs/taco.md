# zktfm with TACO: an implementation plan

This note plans the adaptation of the proofs of zktfm from TabPFN v2 to TACO, the
learned compression of the training set of Zabërgja et al. (ICML 2026, arXiv
2602.05649v2, code at `machinelearningnuremberg/TACO` commit `002f83b`, weights at
`huggingface.co/zabergjg/TabPFN-TACO`). An earlier study found TACO worth
implementing; this plan does not revisit that question. Its one hard requirement is
that, at the end of the plan, a query is proven in less time than today. Section 1
says what TACO computes and how it maps onto the two phases of `final.md`. Section 2
gives the statement, Section 3 the invariants which hold the requirement, Section 4
the decisions, Section 5 the costs, measured up to N = 4096 and estimated beyond, Section 6 what changes in each
repository, Section 7 the milestones and Section 8 the risks. Every number which is
not taken from a note or from the paper is an estimate and is marked as such.

*Status.* The port is done (2026-11-10). T0 to T3 deliver the integer model, the
setup, the queries and the one-time phase of one shard, and O1 to O3 hold at every run
we proved. The plan ends there. Several shards are left out on purpose: we first
optimise the code, which may lessen the need for sharding. Section 7 says what the
port covers and what it leaves out.

*After the port.* The merge of `main` at `5932c7e` removed zero-knowledge from the
code and changed the defaults of the commands (`speed.md`, Sections 5 to 7). A TACO
query defaults to limbs of 18 bits. TACO's one-time phase and its verification default
to `--limb-bits 22 --policy reduced+wide26`, as TabPFN v2's do. The measurements of
this note, of `t2.md` and of `t3.md` are under the earlier defaults, `--limb-bits 20
--policy default`. The wide table of the exponential of a softmax site has
`2^max(b - s, 17)` rows for scores of b bits, where s is the shift of the network's table: 7
in the predictor, as in TabPFN v2, and 11 in the compressor. At cmc and N = 128 the
defaults make wide some sites of the compressor's blocks 5 to 9, whose graphs have 617
or 618 nodes against 640 or 641 under `--policy reduced`. Blocks 0, 3 and 11, the test
rows and the predictor have no wide site: their sizes are the same under both.
`small_case_wide_exponential` and `cmc_wide_exponential` of `tests/taco_offline.rs`,
both ignored, prove chunks of the one-time phase with every site wide. The one-time
phase under the new defaults is not measured past N = 128.

The merge of `main` at `f642d10` removed hidden weights from the code, so that
`--hidden` no longer exists and TACO has no refusal of it left. It also brought the
one-time phase outside its prover (`speed.md`, Section 8). A chunk of TACO's one-time
phase is now proven from the values of its completion (`gkr::complete_values`,
`gkr::prove_evaluated`), so that its graph is evaluated once and not twice, and the
proof is the same bytes. The passes of the compressor and of the predictor inherit the
unchecked dot products of `model::ops`, and the completion its parallel
multiplicities, masks and limbs. The boundaries of both networks are committed in
parallel, and the advice of the test rows gathers its heads in parallel as that of
phase A does. `prove-offline --taco --no-verify` leaves the verification of the chunks
to `verify-offline`. On cmc at N = 128 on the development machine, one run each back
to back, the provers of the 14 chunks sum to 39.0 s against 45.7 s for the binary of
`a1052f2`, and the 14 chunk files are the same bytes. The gain is not measured on
Rorqual.

The statement of the one-time phase is made once, as that of TabPFN v2
(`speed.md`, Section 8). `prove-offline --taco --prepare DIR` makes it and writes it
to DIR, and `--prepared DIR --chunk i` proves chunk i against it. `statement.json`
holds the digests of the checkpoint and of `com_R`, the sizes, the preprocessing
proof, the commitments of both networks and the statement digest. The two caches, `Z`
and the boundaries of both cuts are in files beside it, one each. A process of
`--prepared` runs neither the preprocessing proof nor the passes. It makes `com_X_0`
and `com_S_0` again from the run, recomputes the statement digest from them and from
the other commitments, and refuses a statement whose digest is not the one it
recomputes. It then reads `Z`, the cache of each network whose chunks it proves and the
boundaries those chunks read, and commits to them again; a commitment which is not the
statement's is refused. The verifier trusts nothing of DIR. The chunk files are the
same bytes as those of `prove-offline --taco` without DIR, on cmc and
PhishingWebsites at N = 128, and `verify-offline --taco` accepts them
(`small_case_prepared_statement` of `tests/taco_offline.rs` checks the same on the
small case, and the refusals). On cmc at N = 128 on the development machine,
`--prepare` takes 2.6 s and writes 28 MB. A process of one chunk with `--no-verify`
then takes 4.9 s against 6.0 s for block 5 and 4.7 s against 5.7 s for the
predictor, the means of three runs: the statement takes 0.03 s against 1.1 s. The
checkpoint and `com_R`, 1.4 s, are still made by every process. We have not measured
the gain at N = 4096, where the statement takes 30 to 45 s of each of the 14
processes.

We use "shard" for what TACO calls a chunk, i.e. a contiguous set of training rows
compressed on its own, since "chunk" already names one proof of a cut in
`offline.md`. We write r for the compression rate in percent and `N_max` for the
largest shard.

## 1. What TACO computes

TACO is two networks of the TabPFN v2 architecture and a small MLP between them. The
compressor g and the predictor f each have 12 blocks, 6 heads, 192 lanes, an MLP of
768, features in groups of 2 and post-norm LayerNorms without affine parameters, the
architecture of `semantics.md` (`taco_tabpfn_config.json`). They are trained jointly,
from scratch, for about 7M parameters each, and share no weights with the TabPFN v2
checkpoint we prove today. The released `TabPFN-TACO-classifier.ckpt` holds g, f and
the MLP.

Inference works as follows (`taco_model.py`, `transformer.py`):

1. The N training rows are cut into `s = ⌈N / N_max⌉` shards of `N_max` rows, the
   last one shorter, contiguous and in order (the engine `fit_with_chunking` of
   `TACOClassifier`; the model's own `_compress_chunked` balances the shards instead,
   and we follow the classifier). A shard of n rows keeps
   `K = max(1, ⌈n · r / 100⌉)` rows;
2. The compressor runs on the n rows of a shard as training rows, and on a copy of
   the features of its last K rows as test rows, whose target is the NaN placeholder.
   Its output is the stream of those K test rows after its last block, on every
   column, a tensor `(K, C, 192)`. No head is applied;
3. A residual MLP, `z + W₂ GELU(W₁ z + b₁) + b₂` with `W₁` of 192 × 384, maps each
   of the `K · C` cells;
4. The outputs of the shards are concatenated into the compressed context of
   `K_tot = Σ K` rows. It is the stream entering block 0 of the predictor for its
   training rows, which have no embedding;
5. A test row is embedded as in TabPFN v2, with the normalisation statistics of the
   training rows (all of them for one shard, a random sample of 3,000 rows
   otherwise), and the predictor runs on the `K_tot` context rows and the test row,
   which gives the logits.

Mapped onto the two phases of `final.md`, the compressor of a shard is phase A on its
n rows, then K rows of phase B which keep every column of the last block and stop
before the head. The MLP and phase A of the predictor on the `K_tot` context rows
give a cache of `K_tot` rows. A query is then exactly the phase B of today, with the
predictor's weights and N replaced by `K_tot`. As such, everything TACO adds sits in
the one-time phase, and the query graph does not change shape: it shrinks.

The one-time phase grows by little. A test row of the compressor attends to the n
rows of its shard on every column of every block, as a training row of phase A does,
so the K rows cost about `r / 100` of the shard's phase A. Phase A of the predictor
is quadratic in `K_tot`, i.e. `(r / 100)²` of the phase A of the whole set when there
is one shard. Further, with shards of bounded size the compressor is linear in N
rather than quadratic, which brings sizes of training set past today's N ≤ 4096
within reach (Section 5).

## 2. The statement

*The setup.* A TACO checkpoint is committed as two groups of parameters: `com_Wg`, the
compressor and the MLP, and `com_Wf`, the predictor. Each is a `com_W` of `tabpfn.md`,
with its own digest over the metadata its graphs are built from and its own views
proof. The weights of TACO are public, and the plan has neither hidden weights nor
zero-knowledge. Neither is in the code any more, for TACO or for TabPFN v2. The digest of the checkpoint binds the
two digests with r and `N_max`. Queries open `com_Wf` only.

*The one-time phase.* The data owner commits to the raw rows as `com_R` (M9), whose
digest binds N. The prover then commits, for each shard j:

| Commitment | Layout | Produced by |
|---|---|---|
| `com_X_j`, `com_S_j` | as in M9, over the rows of shard j | the preprocessing proof of M9 on the slice of `com_R` |
| `com_KVg_j` | `(kv, block, column, key, dim)`, every column of every block | phase A of the compressor (M6), with the last block on every column |
| `com_Z_j` | `(row, column, lane)`, K rows | the compressor's K test rows |

and for the whole set:

| Commitment | Layout | Produced by |
|---|---|---|
| `com_KV` | `(kv, block, column, key, dim)`, `K_tot` keys | the MLP on the concatenation of the `com_Z_j`, then phase A of the predictor |
| `com_S` | `com_S_0` | the statistics of the queries (Decision 6) |

The statement digest binds every digest above with the shard sizes, each K, the cut
of each proof and the boundaries, as `offline.md` does for one training set. Each
proof runs in its own transcript, which first observes the statement digest and its
label. The rows of a shard and the K rows it keeps are slices of `com_R` and `com_X_j`
at public positions, which the verifier derives from N, r and `N_max`. On acceptance,
the verifier of the one-time phase returns the digests of `com_KV` and `com_S`, which
a verifier of queries trusts, as today.

*A query.* The statement is `logits = PhaseB(Wf, KV, x)` from the raw row, the
statement of M9 with `com_Wf` for `com_W` and a cache of `K_tot` keys. Its graph is
the graph of today at N = `K_tot`.

*Order of the rows.* TabPFN v2 is invariant under a permutation of its training rows,
also in integers, since the attention sums are exact. TACO is not: the order fixes the
shards and which rows are copied as the compressor's test rows. The statement
therefore binds the order of `com_R`, which the data owner fixes when it commits. A
data owner who is also the prover can choose an order to move a prediction, as it can
choose its data. We keep the order as committed and record the property in the
statement.

## 3. The invariants of the online phase

The requirement is held by three invariants, which every milestone from T2 on checks.

1. **O1, time.** For every run we prove, on the same node, in the same job and at the
   same thread count, the prover of a TACO query takes less time than the prover of
   today's TabPFN v2 query at the same N and F. The same holds for a batch of k
   queries against a batch of k;
2. **O2, counts.** For every N and G, the graph of a TACO query has at most the
   lookups, range-check limbs, element-wise products, matrix-product terms,
   committed entries and openings of today's query graph at N, and strictly fewer
   pairs. A unit test builds both graphs from synthetic parameters at
   N ∈ {128, 1024, 4096} and compares their counts, so that `cargo test` catches a
   regression in seconds;
3. **O3, widths.** A site of the predictor which a query reads is calibrated within
   the number of limbs, and the table size, of the same site of TabPFN v2. A site
   which needs more is clamped at that width, and T0 reports the clipping and its
   effect on fidelity. The slack goes to the compressor and the MLP, which only the
   one-time phase proves. The rescale shifts of the predictor's layers are not
   calibrated widths but follow from its weights, and cannot be clamped. A shift
   wider than v2's may thus give a site more limbs than v2's, provided O2's totals
   and O1 still hold. At T2 two such sites need 2 limbs where v2 needs none
   (`block0.feature.out.rem` and `block11.item.out.rem`, shift 21 against 19 and
   18), i.e. 3,705 nodes against 3,703 at equal N, with O2 and O1 holding (T2
   review).

O1 follows from O2 and O3 by construction. A query's prover is
`a + b · C' + c · C' · N'` (`tabpfn.md`, the cost model), and the predictor has the
architecture of TabPFN v2, so that `a` and `b` are unchanged under O3 while `N'`
falls from the padded N to the padded `K_tot`. At r < 50 and N ≥ 2, `K_tot` < N; at
N = 1024 and r = 1% the cache falls from 1024 keys to 16 padded. O1 is nevertheless
measured, since the time of a query is not only its counts. Nothing in this plan may
add a relation, an opening or a committed tensor to a query; anything TACO needs
beyond today's query goes into the one-time phase.

## 4. Decisions

The decisions below follow from the objective, a lighter query with every operation
on weights quantized and everything data-only in preprocessing, and from O1 to O3.
Each is stated with its reason.

**Table 1: decisions.**

| # | Decision | Reason |
|---|---|---|
| 1 | TACO is a second model family beside TabPFN v2, selected by the checkpoint digest. The TabPFN v2 path stays, unchanged. | O1 is measured against it, in the same build. Its removal, if wanted, comes after this plan. |
| 2 | Two weight commitments, `com_Wg` and `com_Wf`, under one checkpoint digest. | A query must not open the compressor. The per-part view of `com_W` already exists, and two digests let the verifier of queries ignore g. |
| 3 | r and `N_max` are public parameters of the checkpoint digest, with r = 1% and `N_max` = 8192 recommended. The binary takes both from the parameter files unless `--rate` and `--n-max` are given; the exporter writes `N_max` = 4096 by default (`--n-max`), and the runs at N = 8192 are exported with `--n-max 8192` (`..._m8192`). | r = 1% is the paper's headline rate (Insight 1). `N_max` = 8192 follows from a float check at N = 16,384 on 6 datasets × 3 seeds (`../quantization_experiments/results/taco_shard_check_analysis.txt`). Against one shard, shards of 8192 rows lose 0.002 of ROC-AUC (95% interval −0.007 to +0.004, not significant), shards of 4096 lose 0.011 (−0.019 to −0.001) and shards of 1024 lose 0.022, at r = 1% and 4% alike. The exports of T0 to T3 carry 4096 and are all of one shard, so the value changes none of them. Any other value changes no code. |
| 4 | The compressor's K test rows are proven as a phase A chunk with two row axes, the K query rows against the n keys of `com_KVg_j`, batched over columns and heads, rather than as K batched queries. | A row of phase A costs 0.58 s of prover summed at N = 1024 and F = 30 (597 s for 1024 rows, `speed.md`, Table 8), a query in a batch of 8 costs 3.8 to 4.2 s (`m8.md`, Table 14). The per-query fixed costs do not amortise in a batch, the per-row work of phase A does. |
| 5 | The same rectangular item attention serves as a cut of phase A by query rows: the attention of one column over a range of rows. | A shard of 4096 rows is 16 times the pairs of today's whole phase, and a column chunk about 16 times its 4 to 6 GB at N = 1024 (estimate, `offline.md`, Table 2). A cut by query rows bounds the memory, and costs no new relation once Decision 4 exists. Not implemented (Section 7). |
| 6 | The statistics of a query are those of shard 0, `com_S_0`. | TACO samples 3,000 rows at random when there are several shards. A random sample needs a public seed and a proven selection; shard 0 is a deterministic sample of more rows when `N_max` ≥ 3,000, and reuses the preprocessing proof of M9 unchanged. With one shard it is TACO's own choice. T0 measures it against the sample; if it loses, the fallback is the statistics of all N rows, summed over the shards, which is one-time work and leaves the query as it is. One field differs: the target of a query is 0 (T0, Decision 4), not the ⌈Σy/n⌉ of shard 0 that its test rows carry, so the query reads a statistics commitment `com_Sq` equal to `com_S_0` with that field set to 0 (T1 review; settled at T2). Its derivation from `com_S_0` is not proven: the queries still commit `com_Sq` from the export (Section 7). |
| 7 | Each shard is preprocessed on its own, with the M9 proof unchanged. | Within a shard, the compressor normalises over its own rows, which is what the statistics of M9 compute. The bound of M9 then applies per shard. It was N ≤ 4096, which `N_max` = 8192 exceeded; M9 now takes up to 8192 rows, the grid of the raw rows one bit coarser above 4096 (`m9.md`). |
| 8 | Phase A of the compressor computes the keys and values of every column at its last block and commits them; its test rows run the whole last block on every column and stop before the head. | TACO reads every column of the last layer (`emit_context`, `test_all_slots`). Today's last block keeps the target column only. |
| 9 | Phase A of the predictor reuses the chunk graph with a block 0 which reads the stream from a boundary instead of the embedding, its first chunk proving the MLP. One chunk for `K_tot` ≤ 256, cut by blocks above. | The context rows have no embedding. At `K_tot` ≤ 256 the phase is of at most 7 · 10⁷ pairs and a cut only adds fixed costs; at `K_tot` ≈ 1,000 it is as large as today's whole phase at N = 1024. |
| 10 | The integer semantics is v2 (`semantics.md`, addendum) with the formats of TabPFN v2, every clamp calibrated again on both networks and the MLP under O3. The compressed context crosses into the predictor in the format of the residual stream. | The context rows are a residual stream, so the format exists and the relations of the predictor's block 0 apply unchanged. The calibration does not transfer, since the weights differ. |
| 11 | No hidden weights and no zero-knowledge. The weights are public, `com_KVg_j`, `com_Z_j` and `com_KV` are ordinary commitments. | Both are out of scope (decisions of 2026-11-09). The hidden weights of M10a, the masked proofs of M11 and the flags `--hidden` and `--zk` were since removed from the code, so that there is nothing left for TACO to refuse. |

## 5. The costs, measured and estimated

Table 2 compares today's proofs with TACO's at the defaults, at F = 30. A query is
`Q(n) = 2.9 s + 1.18 ms · n` on 16 threads of a Rorqual node bound to cores 0 to 15
with local memory, the setting of `speed.md`. The model is fitted on today's query of
PhishingWebsites at N = 1024 and 4096 (4.10 s and 7.72 s, `t2.md`, Section 8), and a
TACO query is the same graph at n = `K_tot`, up to the two limb sites of O3. It
predicts the TACO queries we measured within 5% (2.76 s against 2.90 s at `K_tot` =
11, 2.92 s against 2.94 s at 41). The estimate of the earlier version of this note,
`2.0 s + 1.7 ms · n`, was wrong on both terms. More precisely, about 2.4 s of a query
do not depend on n (linear layers 1.18 s, tables 0.75 s, LayerNorm 0.21 s, of which
the openings of `com_W` and of the advice are about 1.1 s), and today's query grows
by 1.18 ms per row, not 1.7 ms. Unbound threads spread over the NUMA nodes and make
every query 1.5 to 1.6 times slower, with the same ratios. The one-time phase is the
prover summed over its chunks, `A(n) = 597 s · (0.3 · n/1024 + 0.7 · (n/1024)²)`, the
597 s of `speed.md`, Table 8, split as the measured attention share of `m8.md`, Table 9
(up to 70% at N = 1024). TACO's phase is `s · 1.01 · A(n) + A(K_tot)`, plus about 30 s
of fixed costs for the MLP and the predictor's chunks (estimate). Both models are
extrapolations beyond N = 4096. The one-time phase is measured at N = 1024 only, where
it is cheaper than the model says: T3 proved it in 736.5 s of prover summed against
814.8 s for TabPFN v2 in the same job on PhishingWebsites, i.e. 10% less rather than
6% more (`t3.md`, Table 3). The gain comes from the narrower checks of the softmax.

**Table 2: a query and the one-time phase, today and under TACO at r = 1% and
`N_max` = 8192, F = 30. The queries at N ≤ 4096 are measured (`t2.md`, Section 8),
the rest are estimates. The rows past N = 4096 need several shards, which the port
leaves out (Section 7).**

| N | Shards | `K_tot` | Query, today | Query, TACO | Query speedup | One-time phase, today | One-time phase, TACO |
|---|---|---|---|---|---|---|---|
| 1,024 | 1 | 11 | 4.10 s | 2.76 s | 1.49 | 597 s | 635 s (+6%) |
| 4,096 | 1 | 41 | 7.72 s | 2.92 s | 2.64 | 2.1 h | 2.1 h (+2%) |
| 16,384 | 2 | 164 | 22 s (not runnable) | 3.1 s | 7.2 | 30 h (not runnable) | 15.8 h |
| 65,536 | 8 | 656 | 80 s (not runnable) | 3.7 s | 22 | 480 h (not runnable) | 63 h |

We observe that a query stays near its fixed cost of 2.9 s at every N, so the gain
grows with N: a factor of 1.49 at N = 1024, where the fixed cost is already 70% of
today's query, and of 2.64 at N = 4096, the largest N of today's statement. A batch
of 8 gains more, 1.74 at N = 1024 and 3.21 at N = 4096 (13.3 s against 23.1 s and
14.3 s against 45.9 s), and 4 shards of 1024 rows instead of one of 4096 change a
query by 1%. The one-time phase pays 2 to 6% more where today's runs. Past N = 4096
today's system does not run at all: M9 refuses the training set, a query would need
about 36 GB at N = 16,384 (2 MB per row from 3.0 GB at N = 128 and 4.8 GB at 1024,
`final.md`, Table 1) and a block chunk is already of 58 GB at N = 1024, growing as
N². Under TACO the one-time phase grows linearly there and a query stays under 4 s.
At r = 4%, a query is of 3.1 s at N = 4096 and 3.7 s at 16,384; at N = 65,536 `K_tot`
is 2,624 and a query about 6 s. As such, the online gain now comes mostly from the
number of keys, and further gains must come from the fixed cost of 2.4 s, which is
the subject of the streamlining, not of this plan.

The shards are independent, so the one-time phase parallelises over them as over the
chunks of one shard, whose 12 block chunks at N = 1024 run in 87 s on two nodes
(`speed.md`, Table 8). Shards of 8192 rows cost twice the one-time phase of shards of
4096 (15.8 h against 8.3 h at N = 16,384, estimate), which buys about 0.009 of ROC-AUC
(Decision 3). Memory per chunk, not time, bounds a shard of more than 4096 rows, which
is what Decision 5 would handle.

## 6. What changes, by repository

*`../quantization_experiments`.* `qtab.reference` builds a model from a state dict,
so the TACO checkpoint loads as three dicts split on the prefixes `compressor.`,
`predictor.` and `z_to_pred.` (to be checked against the checkpoint at T0). Then:

1. The float pipeline of TACO under our preprocessing (`qtab.intprep`, per shard),
   checked against `TACOClassifier` on the same model inputs;
2. The two-phase split of `qtab.twophase` extended to the compressor's test rows, the
   MLP and the predictor from a stream;
3. The calibration of every site of both networks and the MLP under O3, the v2
   integer path and its fidelity run;
4. `export_zktfm.py --model taco`, which writes the parameters of g with the MLP and
   of f as two parameter files, and per run the shards, the K kept rows and the
   traces of `Z`, of each `com_KVg_j` and of `com_KV`.

*`zktfm`.* The query graph does not change, and the work is in `model` and in the
one-time phase:

1. `model`: the compressor's test rows on every column without the head, the MLP, and
   phase A from a stream, bit-exact against the Python traces (as M1);
2. `model::export` and `tabpfn::setup`: the two parameter files, `com_Wg` and `com_Wf`
   and the checkpoint digest;
3. `tabpfn::query`: nothing but the choice of `com_Wf`, and the counts test of O2;
4. `tabpfn::arith`: the item attention with distinct query and key row axes, of which
   the attention of phase A (N × N) and that of a query (1 × N) become special cases.
   The query already takes its keys on variables of their own, so this is expected to
   be a change of the builder only. T3 confirmed it: the relation needed no change, and `arith` only gained the compressor's formats (`t3.md`, Decision 1);
5. `tabpfn::chunk` and `chunk_advice`: the chunks of the compressor's test rows, the
   last block on every column, the predictor's block 0 from a boundary with the MLP,
   and the cut by query rows of Decision 5;
6. `tabpfn::offline`: the statement over shards of Section 2, its digest, and the
   chaining `com_R → com_X_j, com_S_j → com_KVg_j → com_Z_j → com_KV`;
7. `main.rs`: `commit-params`, `prove-offline` and `prove-online` take the TACO
   exports, and `prove-offline --shard j` proves one shard, as `--chunk` proves one
   chunk.

T0 to T3 implemented these items for one shard. The cut by query rows of item 5, the
statement over several shards of item 6 and `prove-offline --shard` of item 7 are not
implemented (Section 7).

The streamlining of `streamline.md` is at its Phase 1, and its Phases 2 and 3 rewrite
`tabpfn`, which items 3 to 6 extend. T0 touches no Rust and starts now. The Rust
milestones start once Phase 3 of the streamlining is merged, so that TACO is written
once against the refactored `tabpfn`. The streamlining was then abandoned after its
Phase 1, and `streamline.md` was removed after `aca4a28`.

## 7. Milestones

Each milestone ends with a note in `docs/` and the commit, as in `plan.md`. The test
budget of `plan.md`, Section 0 stands: `cargo test` under 3 minutes, the large tests
`#[ignore]`d. The fidelity runs and the measurements are on Rorqual. The four
milestones are done, and the port ends with T3.

1. **T0, integer TACO (Python).** Done (`t0.md`). Items 1 to 4 of the Python side. The float pipeline
   is first checked to give `TACOClassifier`'s predictions on three datasets; then the
   v2 semantics on g, the MLP and f, calibrated on the calibration datasets of
   `summary.md` under O3, its fidelity against float TACO on the 216 runs and on
   training sets of 4,096 and 16,384 rows, the statistics of Decision 6 against TACO's
   sample, and the export at N = 128, 1024 and 4096 for cmc and PhishingWebsites.
   *Acceptance:* agreement with float TACO at the level of `semantics.md`, Table 5
   (99.96% for TabPFN v2), or an explanation of the gap, and the widths of every site
   within the field and within O3. *Stop for review* if the agreement is below 99.9%;
2. **T1, the integer model in Rust.** Done (`t1.md`). Item 1 of the Rust side. *Acceptance:* `Z`, each
   cache and the logits bit for bit against the export on the small case and on the
   runs of T0;
3. **T2, setup and queries.** Done (`t2.md`). Items 2, 3 and 7 for queries: queries against the
   exported `com_KV`, as M5 did before M6 proved the cache. *Acceptance:* the queries
   of the TACO runs verified, every advice class mutated as in `tabpfn.md`, the
   counts test of O2 in `cargo test`, and O1 measured on a Rorqual node for a query
   and a batch of 8 at every exported run, against today's query of the same run in
   the same job. This milestone delivers the online gain, and every later one keeps
   it;
4. **T3, one shard.** Done (`t3.md`). Items 4 to 6 for a single shard: the compressor's phase A with
   its last block on every column, its test rows, the MLP and the predictor's phase
   A. *Acceptance:* the TACO run at N = 1024 proven and verified chunk by chunk, the
   `com_KV` it outputs equal to the export's and accepted by the queries of T2, and
   the binding tests of `offline.md` extended: a test row copied from another row, a
   wrong K, a forged `Z` at its producer, a chunk of the compressor replayed in the
   predictor and the columns of the compressor's last block pinned.

T2 came before T3 on purpose. It delivered the faster query with no new relation, and
fixed the measurement which T3 kept.

*What the port leaves out.* No milestone follows T3. The port proves runs of one
shard, i.e. N ≤ `N_max` and N ≤ 8192, the bound of M9 (4096 until its grid was made one bit coarser above 4096 rows). It leaves out several shards,
with the preprocessing of a slice of `com_R` and a predictor reading several
`com_Z_j`; the proof of `com_Sq` from `com_S_0`, so that the queries still commit
`com_Sq` from the export; the cut by query rows of Decision 5, which a shard of more
than 4096 rows needs; and a measurement of the one-time phase past N = 1024. `t3.md`,
Section 6 gives the details of each. We first optimise the code. A one-time phase
cheaper per row makes larger single shards affordable, which may lessen the need for
sharding, so that we do not build it now.

## 8. Risks

*Two networks in series.* The integer error of the compressor enters the predictor
through `Z`, 24 blocks and an MLP in all against 12 today. The attention quantization
study of Prior Labs (`attn_qtab.pdf`) finds that the error must be aligned between
test and training rows, or accuracy falls. In TACO the context rows of the predictor
come out of the compressor while the test row comes out of the embedding, so their
errors differ by construction. T0 measures it. The remedy, if one is needed, is finer
formats on the compressor and the MLP, which only the one-time phase proves and which
O1 does not see.

*O3 binds the fidelity.* If a site of the predictor needs more limbs than its TabPFN
v2 counterpart, O3 clamps it rather than widen the query. That trades fidelity for the
requirement. T0 reports every such site; if the agreement suffers, the alternative is
to shift the scale of the site in the export, i.e. fewer fractional bits at the same
width, which keeps the counts.

*The order of the rows.* See Section 2. It is a change of statement, not of soundness,
but it must be stated wherever the statement is.

*The extrapolations of Table 2.* The query model is fitted on today's queries at
N = 1024 and 4096 (T2), and is linear in N past 4096, where today's system does not
run. The one-time phase is measured at N = 1024 only (T3). O1 does not depend on
either model, only on the comparison in one job.

*The memory of a large shard.* A shard of more than 4096 rows needs the cut by query
rows of Decision 5, which the port does not implement. Until it exists, the one-time
phase proves one shard of at most 4096 rows. Larger training sets need either several
shards or that cut, and the optimisations which come first decide which (Section 7).
The query gains either way, since `K_tot` hardly depends on `N_max` (164 against 176
at N = 16,384 for shards of 8192 and 1024).
