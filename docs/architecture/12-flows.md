# Part 12. The flow of a whole proof, step by step

This part follows a query and a one-time phase of TabPFN v2 through the code, from the
command line to the last opening, naming the function at each step. It assumes Parts 5
to 10, which say what each step does; here we only say where it is. It is the
counterpart of DeepProve's Figure 2. TACO's one-time phase follows the same steps with
`prove_offline_taco` (`src/main.rs:1762`) and `tabpfn::taco_offline`, and its query is a
v2 query with `com_Wf` (Part 10).

## 12.1 Setup, once per checkpoint

`zktfm commit-params` (`commit_params`, `src/main.rs:514`):

1. `Params::load` reads `params.safetensors` (`src/model/export.rs:266`);
2. `tabpfn::commit_params` (`src/tabpfn/setup.rs:569`) builds the tensors of `com_W`
   (`param_tensors`, `src/tabpfn/setup.rs:545`), groups them into the whole and the
   parts (`com_w_groups`, `src/tabpfn/setup.rs:483`), commits each group
   (`Known::commit` on `WhirPcs::commit`), and digests the label of the configuration,
   the scheme and the metadata with every commitment (`digest_of`,
   `src/tabpfn/setup.rs:162`). It checks that the layouts are those the metadata gives
   (`com_w_layouts`, `src/tabpfn/setup.rs:410`);
3. `tabpfn::prove_views` (`src/tabpfn/setup.rs:849`) makes the views proof, and
   `ComW::verified` checks it (`src/tabpfn/setup.rs:650`).

The other commands commit `com_W` again from the parameter file, as a verifier which
trusts the checkpoint would.

## 12.2 A query

`zktfm prove-online --run R --row i` (`prove_online`, `src/main.rs:564-834`):

1. *Load.* `Params::load` and `Run::load`, `Run::check_against`;
2. *`com_W`.* `tabpfn::commit_params`, as above;
3. *`com_KV`.* `tabpfn::cache_tensor` lays the exported cache out as
   `(kv, block, column, key, dim)` (`src/tabpfn/setup.rs:584`), and `commit_cache`
   commits it (`src/tabpfn/setup.rs:621`). Under TACO, `--trust-com-kv` requires its
   digest to be the one `verify-offline` returned;
4. *Transcript.* `pcs.transcript(b"zktfm-query")`, a BLAKE2s-256 hash chain seeded with
   the label (`src/sumcheck/transcript.rs:132`);
5. *Prove.* `tabpfn::prove_rows` (`src/tabpfn.rs:405`), i.e. `prove_rows_from`
   (`src/tabpfn.rs:455-523`):
   1. `graph_from` → `QueryGraph::build_from` (`src/tabpfn/query.rs:319`):
      `Arith::new` checks the format and registers the tables (`src/tabpfn/arith.rs:108`);
      `embed`, then per block `feature_block` and `item_block`, each made of
      `Arith::linear`, `Arith::attention` (`softmax`, `division`), `Arith::layernorm` and
      `Arith::mlp`; then the head; `Builder::finish` groups the lookup sites into LogUp
      instances and adds the multiplicity nodes (`src/gkr/graph.rs:1002`);
   2. `row_witness` (`src/tabpfn/advice.rs:494`) runs `model::forward::phase_b` with a
      sink which keeps every traced tensor, checks the logits against the export, and
      derives the advice the model drops (remainders, maxima, exponential remainders,
      selects, division remainders, clamp parts, LayerNorm witnesses) beside it in
      integers, each checked against what the model outputs;
   3. `gkr::complete` (`src/gkr/witness.rs:505`) derives the limbs and the
      multiplicities, and fails on a value outside its range or a tuple outside its
      table;
   4. `prove_with_stats` (`src/tabpfn.rs:603`) observes the digests of `com_W` and
      `com_KV` (`observe_digests`, `src/tabpfn.rs:557`) and calls `gkr::prove_batch`
      with the whole of `com_W` and `com_KV` as known commitments and the public inputs
      as values;
6. *The graph prover.* `prove_bound` (`src/gkr/proof.rs:649`) evaluates every derived
   node (`evaluate`, `src/gkr/witness.rs:341`), then `prove_values`
   (`src/gkr/proof.rs:721-953`):
   1. `fresh_members` and `sources` place every input and parameter in a commitment or
      among the public values, and refuse a layout or padding mismatch;
      `bind_statement` binds the graph's digest, the scheme, every commitment with its
      members, the public values and the outputs (`src/gkr/proof.rs:482`);
   2. `pcs.commit_lean` commits all the advice in one group, which is observed;
   3. `prove_lookups` (`src/gkr/proof.rs:987`): per instance, `logup::instance::prove`
      (`src/logup/instance.rs:672`) binds the shape, grinds, draws `α` and `β`, and per
      stack builds the fraction tree above its leaves, sends the root, reduces it with
      `fraction::prove_lean` and sends the columns at the leaf point; then the table's
      tree. The claims go to the claim manager;
   4. `prove_part` (`src/gkr/proof.rs:1084`): every zero-check
      (`zerocheck::prove`) and vanishing product (`tree::prove`); a claim on the logits
      at a random point; the sweep from the last node to the first, with
      `batch::prove` on a node of several claims and one reduction per edge
      (`Step::Linear`, `hadamard::prove`, `matmul::restrict` and
      `matmul::prove_restricted` per instance group, `reduce_sum`, `relabel_point`);
   5. `pcs.open_batch` (`src/gkr/proof.rs:930`), i.e. `WhirPcs::open_groups`
      (`src/pcs/whir.rs:343`): per commitment the box values and `batch_stack`, then
      `tree::unify_prove` to one point and `tree::whir_prove`, one WHIR run for the
      combination of every claimed stack of every commitment;
7. *Verify.* `tabpfn::verify_rows` (`src/tabpfn.rs:660`) on a fresh `zktfm-query`
   transcript: the digests of `com_W` and `com_KV` recomputed and compared, the graph
   built from the metadata and the sizes, `public` for each row, `observe_digests`,
   then `gkr::verify_batch` (`src/gkr/proof.rs:1368`), which replays the same walk:
   `bind_statement`, the advice commitment, `verify_lookups`
   (`logup::instance::verify`, with the closed-form masks and index columns),
   `verify_part` (zero-checks, products, the claim on the public logits, the sweep, with
   the masks and placements evaluated in closed form), the public values evaluated at
   their claims, `pcs.verify_batch` (`WhirPcs::verify_groups`, `src/pcs/whir.rs:689`),
   and the check that every committed tensor is opened.

With `--raw`, the run's statistics are committed as `com_S` (a benchmark shortcut, Part
9, Section 9.1), the graph is built with `raw = true`, and `prove_raw_rows` and `verify_raw_rows`
replace the two calls above. With `--batch k`, `k` rows go through `row_witness` and
`gkr::complete` each, and one `prove_batch`.

```text
prove-online
 ├─ commit_params ──► com_W (whole + parts, digest of metadata)
 ├─ cache_tensor, commit_cache ──► com_KV
 ├─ prove_rows_from
 │   ├─ QueryGraph::build_from ──► Graph (≈3,700 nodes)
 │   ├─ row_witness (model::phase_b + advice) ──► gkr::complete (limbs, multiplicities)
 │   └─ prove_with_stats ──► gkr::prove_batch ──► prove_values
 │        bind_statement → commit_lean(advice) → prove_lookups → prove_part → open_batch
 └─ verify_rows ──► gkr::verify_batch (same walk) ──► accept
```

## 12.3 The one-time phase of TabPFN v2, prepared and by chunks

*Preprocessing* (`zktfm prove-prep`, `prove_prep`, `src/main.rs:924`):
`prep::commit_raw` commits `com_R` (`src/tabpfn/prep.rs:690`); `prep::prove`
(`src/tabpfn/prep.rs:1623`) builds `prep_graph` (`src/tabpfn/prep.rs:1027`), fits the
statistics and checks them against the export (`check_run`, `src/tabpfn/prep.rs:505`,
through `Stats::fit`, which refuses labels other than the class codes,
`src/tabpfn/prep.rs:327`), commits `com_X` and `com_S` (`PrepCommitments`,
`src/tabpfn/prep.rs:1554`), derives the advice, and proves the graph on the transcript `zktfm-prep`
seeded with the digest of `com_R`, `com_X` and `com_S`; `prep::verify`
(`src/tabpfn/prep.rs:1675`) returns `com_X` and `com_S` with their digests.

*Statement, once per node* (`zktfm prove-offline --prepare DIR`, `prove_offline`,
`src/main.rs:1173`):

1. `Params::load`, `Run::load`, `train_dims`, `offline_plan` (the chunks of the cut);
2. `commit_params` and `offline::commit_inputs` (`com_X`, `src/tabpfn/offline.rs:54`);
3. `Offline::new` (`src/tabpfn/offline.rs:158`): `phase_a_pass`
   (`src/tabpfn/chunk_advice.rs:79`) runs `model::forward` over the 12 blocks with a sink
   which keeps the cache and the boundaries of the cut, and compares the cache with the
   export; `cache_tensor` and `commit_cache` give `com_KV`; `Commitments::apart` commits
   the boundaries in parallel, one group per boundary or per column
   (`src/tabpfn/setup.rs:240`); `statement_digest` binds them
   (`src/tabpfn/offline.rs:459`);
4. `Offline::save` writes the cache, the boundaries and `statement.json`
   (`src/tabpfn/offline.rs:262`).

*One process per chunk* (`zktfm prove-offline --prepared DIR --chunk i --no-verify --out P`):

1. `commit_params` and `commit_inputs` again;
2. `offline::chunk_graph` for each chunk of the process (`src/tabpfn/offline.rs:486`),
   i.e. `ChunkGraph::build` (`src/tabpfn/chunk.rs:963`), which checks that every boundary
   it reads has the layout of the cut;
3. `Offline::load` (`src/tabpfn/offline.rs:301`): the statement checked against `com_W`,
   `com_X`, the sizes and the cut, the cache read and committed again, the digest
   recomputed, the boundaries the graphs read committed again and checked;
4. `offline::Statement::new` (`src/tabpfn/offline.rs:792`), the verifier's view, used
   when the process verifies its own chunks;
5. per chunk, `offline::prove_chunk` (`src/tabpfn/offline.rs:708`):
   1. `chunk_complete` (`src/tabpfn/offline.rs:610`): `chunk_witness`
      (`src/tabpfn/chunk_advice.rs:590`) reruns the model on that chunk alone, from the
      stream or boundaries it starts from, and derives the advice; then
      `gkr::complete_values` (`src/gkr/witness.rs:495`) gives the values of every node,
      with the limbs and multiplicities;
   2. `prove_evaluated` → `prove_from` (`src/tabpfn/offline.rs:671`): the transcript
      `zktfm-offline`, the statement digest, the chunk's label; the known commitments
      in the verifier's order (the parts of `com_W` the graph reads, `com_X`, `com_KV`,
      the boundary groups it reads); then `gkr::prove_evaluated`
      (`src/gkr/proof.rs:683`) → `prove_values`, the walk of Section 12.2, item 6;
6. the chunk is written to `chunk-<index>.json` with the statement, the cut, `com_KV`
   and the boundaries' commitments (`src/main.rs:1311-1331`).

*Verification* (`zktfm verify-offline --proofs P`, `verify_offline`,
`src/main.rs:1073-1169`): `commit_params` and `commit_inputs` from the export,
`TrustedTraining::of`; every chunk file read and required to share one statement, cut,
`com_KV` and set of boundaries; the chunks ordered by the cut, a duplicate or a stray
file refused; then `offline::verify` (`src/tabpfn/offline.rs:895`): `Statement::new`
recomputes every digest and the statement digest, the chunks must be those of the cut in
order, and `Statement::verify_chunk` (`src/tabpfn/offline.rs:869`) builds each chunk's
graph and its public view and runs `gkr::verify` in the chunk's transcript. It prints the
digest of `com_KV`, which a verifier of queries trusts.

```text
prove-prep ─► com_R → (com_X, com_S), preprocessing proof
prove-offline --prepare ─► phase_a_pass → com_KV, boundaries → statement digest → DIR
prove-offline --prepared DIR --chunk i   (one process per chunk, in parallel)
   chunk_graph → Offline::load (recommit, check) → chunk_witness → complete_values
   → transcript(statement, label) → gkr::prove_evaluated → chunk-i.json
verify-offline ─► recompute com_W, com_X → Statement::new → verify every chunk → d(com_KV)
prove-online ─► query against (com_W, com_KV [, com_S])
```

For TACO, `prove-offline --taco` runs the preprocessing proof, the passes of both
networks (`net_pass`, `src/tabpfn/chunk_advice.rs:138`), the commitments of `com_KVg_0`,
`com_Z_0`, `com_KV` and both sets of boundaries, and the TACO statement digest in
`OneTime::new`, then proves the chunks `g0 block i`, `g0 rows K` and `f all`; and
`verify-offline --taco` calls `taco_offline::verify` (`src/main.rs:2016-2113`).

In the next part, we list every source file and what it is for.
