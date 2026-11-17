# Part 10. Module map

This part lists every source file of the crate at `aca4a28`, in dependency order, with
what it is for and its size in lines. The crate is one library, `zktfm`
(`src/lib.rs`), and one binary (`src/main.rs`), about 35,000 lines in all. Plonky3 is
pinned at `0.9.0-rc.1` and used only behind our own traits: `p3-field` and
`p3-goldilocks` for the field, `p3-sumcheck` for the round engines, `p3-challenger`
for the transcript, `p3-whir`, `p3-merkle-tree`, `p3-dft` and `p3-commit` for WHIR
(`Cargo.toml`).

## `model`: the integer model

- `src/model.rs` (33): the module, its error type and re-exports.
- `src/model/export.rs` (753): the reader of `params.safetensors` and
  `run_*.safetensors` (`Params`, `Run`), with the metadata of formats, layers, clamps
  and tables; the export directories (`export_dir_v2`, `export_dir_v2p`,
  `export_dir_taco`).
- `src/model/tensor.rs` (253): `IntTensor`, row-major `i64` tensors, with slices,
  selections, concatenations and the head split.
- `src/model/ops.rs` (1,127): the integer primitives of v1 and v2 under the site keys
  of the Python (`linear`, `add`, `scores`, `softmax`, `attend`, `gelu`, `layernorm`),
  with checked arithmetic, the calibrated clamps and the per-site statistics;
  `layernorm_stats` gives the LayerNorm witnesses.
- `src/model/forward.rs` (290): the forward pass on those primitives: `embed`,
  `feature_block`, the item attention, `phase_a`, `phase_a_block`, `phase_b`, the
  one-shot `forward`.
- `src/model/trace.rs` (180): the trace sinks, which digest or compare every traced
  tensor on the spot.
- `src/model/check.rs` (167): the checks of a run against its export, shared by the
  tests and `check-model`.
- `src/model/taco_export.rs` (583): the TACO files, `params_g`, `params_f` and the run
  with its shards; `keep_count` gives `K`.
- `src/model/taco.rs` (324): integer TACO: `compressor_phase_a`, `compressor_rows`,
  `mlp`, `phase_a_from_stream`, `taco_forward`.

## `poly`: tensors as multilinear polynomials

- `src/poly.rs` (40): the variable order, `F` (Goldilocks) and `EF` (its quadratic
  extension).
- `src/poly/layout.rs` (518): named axes with real and padded sizes, the masks in
  closed form (`mask_eval`), the index indicators (`index_eval_axes`), the canonical
  forms which validate relabelings, projections onto sub-layouts.
- `src/poly/tensor.rs` (370): `Tensor`, the embedding of integers, restriction,
  evaluation, broadcast.
- `src/poly/eq.rs` (196): equality polynomials and the fold of a table over a range of
  its variables, the kernel of every restriction.
- `src/poly/values.rs` (575): `Values`, the narrow values of a node (1, 2 or 4 bytes or
  field elements), and the `Evals` trait which widens an entry where it is read.

## `sumcheck`: the drivers

- `src/sumcheck.rs` (77): `Claim`, the error type, the module's discipline (shapes from
  layouts, never from proofs).
- `src/sumcheck/transcript.rs` (171): the `Transcript` trait and its instantiation, a
  BLAKE2s-256 hash chain (`ProofTranscript`), with deterministic grinding.
- `src/sumcheck/grind.rs` (204): `grind_smallest`, the smallest valid grinding
  witness, a function of the transcript alone.
- `src/sumcheck/engine.rs` (165): the quadratic engine of `p3-sumcheck` behind two
  calls, run from the true sum of its tables.
- `src/sumcheck/rounds.rs` (470): the degree-3 round provers, the triple product
  `eq · a · b` and the fraction layer, and the folds.
- `src/sumcheck/matmul.rs` (653): Thaler's matrix product batched over instances, with
  operands naming their instance, free and contraction axes.
- `src/sumcheck/zerocheck.rs` (257): the zero-check of a linear relation.
- `src/sumcheck/hadamard.rs` (250): the element-wise product with a broadcast factor.
- `src/sumcheck/tree.rs` (491): the sum over an axis at the half point and the
  vanishing product tree.
- `src/sumcheck/fraction.rs` (550): the fraction layer and trees of LogUp-GKR, held or
  built above their leaves (`Leaves`, `prove_lean`).
- `src/sumcheck/batch.rs` (307): several claims on one tensor reduced to one.

## `logup`: lookups

- `src/logup.rs` (47): the module and its error type.
- `src/logup/table.rs` (316): tables with an index column in closed form and value
  columns, padded by repeating the last row; range, signed range and interval tables.
- `src/logup/range.rs` (255): `RangeCheck`, limbs, narrow top limbs in tables of their
  own width, signed checks and the recomposition terms.
- `src/logup/instance.rs` (1,265): one LogUp instance: tuple compression, stacks of
  sites, the fraction trees one at a time, grinding before `α`, multiplicities, prover
  and verifier.
- `src/logup/group.rs` (224): the grouping of sites into instances (per table, site or
  chunk).

## `pcs`: commitments

- `src/pcs.rs` (213): the `Pcs` trait over groups of tensors, with `commit_lean`,
  `open_batch` and `verify_batch`.
- `src/pcs/trivial.rs` (244): the trivial commitment, a BLAKE2s Merkle root per member
  opened by its values.
- `src/pcs/whir.rs` (2,978): the WHIR adapter: `WhirParams`, boxes of the real
  positions, stacks, the batch of a stack's claims, lean commitments and recommitment,
  the joint opening of every commitment of a proof (`open_groups`, `verify_groups`),
  and the security computation (`security`, `class_vars`).
- `src/pcs/whir/tree.rs` (906): several stacks in one Merkle tree with chained leaves,
  the sumcheck which moves their claims to one point (`unify_prove`), and the WHIR run
  on their combination with the embedding of smaller stacks (`whir_prove`,
  `whir_verify`).
- `src/pcs/size.rs` (211): the size of a proof object in bincode's fixed-width
  encoding.

## `gkr`: the graph prover

- `src/gkr.rs` (52): the module and its error type.
- `src/gkr/graph.rs` (1,122): nodes, edges, constraints, sites, the commit policy and
  the wide exponential, the `Builder` with `rescale`, `range_check`, `lookup`,
  `committed_table`, `finish`.
- `src/gkr/witness.rs` (516): the evaluation of the derived nodes (`evaluate`), and the
  completion of a witness with its limbs and multiplicities (`complete`,
  `complete_values`).
- `src/gkr/proof.rs` (2,585): the prover and the verifier of a graph: statement
  binding, the claim manager, lookups, constraints, the sweep, the joint opening, the
  batches of witnesses.
- `src/gkr/cost.rs` (141): the cost sheet per category, site and node type, in the
  columns of `qtab.cost`.
- `src/gkr/toy.rs` (968): the toy block of M4, one block of v2 in miniature, which the
  tests and `prove-toy` use.

## `tabpfn`: the model mapped to the graph prover

- `src/tabpfn.rs` (768): the query statement (`Query`, `public_inputs`, `Settings`,
  `Trusted`), `prove_rows`, `prove_raw_rows`, `verify_rows`, `verify_raw_rows`.
- `src/tabpfn/setup.rs` (961): `com_W` with its whole and parts, its metadata and
  digest, `ComW` and the views proof; `com_KV`; the tables (`exp`, `expw<b>`, `gelu`,
  `lnpow`, `lnrem`, `clip`).
- `src/tabpfn/arith.rs` (740): the relations shared by every graph: `linear`,
  `saturate` (the proven clamp), `softmax`, `division`, `attention`, `layernorm`,
  `mlp`, the head split.
- `src/tabpfn/bounds.rs` (92): the bounds of the integers which rest on the widths of
  the parameters; a layer whose rescale could reach the field is refused.
- `src/tabpfn/query.rs` (366): the graph of a query (`QueryGraph`, `QueryDims`).
- `src/tabpfn/advice.rs` (818): the witness of a query from the model, with the advice
  the model drops computed beside it and checked.
- `src/tabpfn/chunk.rs` (1,109): the graphs of phase A for the three networks (`Net`),
  the cuts and chunks, the boundaries and their groups, the compressor's test rows and
  the predictor's MLP.
- `src/tabpfn/chunk_advice.rs` (973): the pass of phase A which gives the cache and the
  boundaries, and the witness of a chunk.
- `src/tabpfn/offline.rs` (934): the one-time phase of TabPFN v2: `com_X`, the statement
  digest, the prepared statement, `prove_chunk`, `Statement`, `verify`.
- `src/tabpfn/prep.rs` (1,819): the fixed-point preprocessing: the schema, the raw
  rows, the statistics, `com_R` and `com_S`, the preprocessing graph and proof, and the
  relations of a query from its raw row.
- `src/tabpfn/taco.rs` (401): TACO's setup (`com_Wg`, `com_Wf`, the checkpoint digest,
  `TrustedCheckpoint`) and its queries.
- `src/tabpfn/taco_offline.rs` (1,564): TACO's one-time phase on one shard: sizes,
  chunks, statement digest, prover, prepared statement and verifier.
- `src/tabpfn/ensemble.rs` (371): ensembles of permuted members (M10a), as several
  caches and query proofs; not used by the benchmarks.

## The rest

- `src/hash.rs` (296): BLAKE2s-256, the leaf, node and chain hashes of the Merkle trees,
  and `ByteHash` for the transcript and the digests.
- `src/profile.rs` (151): the stages and timings printed under `ZKTFM_PROFILE`, with the
  resident memory.
- `src/lib.rs` (32): the crate root and its module list.
- `src/main.rs` (2,614): the commands `check-export`, `check-model`, `bench`,
  `prove-toy`, `commit-params`, `prove-online`, `prove-prep`, `prove-offline`,
  `verify-offline`, each under `--pcs whir` (default) or `trivial`.

Outside `src/`, `tests/` holds the integration tests per module (`gkr.rs`, `logup.rs`,
`model.rs`, `tabpfn.rs`, `offline.rs`, `prep.rs`, `taco.rs`, `taco_offline.rs`,
`ensemble.rs`, `export.rs`, with a forging prover in `tests/common`), `examples/` the
fingerprint of the proofs (`fingerprint.rs`, `fingerprint.txt`), the hash benchmark
(`hashes.rs`) and the memory count of a graph (`memory.rs`), and `scripts/` the SLURM
jobs of each milestone. The module documentation of `src/lib.rs` still describes the
crate as of M5: TabPFN v2 only, `gkr` proving "a toy block of the model" and `tabpfn`
proving the online phase. It mentions neither the one-time phase, the preprocessing nor
TACO; the module map above is that of the code.
