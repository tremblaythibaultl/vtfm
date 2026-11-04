# zktfm

Proofs of correct inference of the integer-only TabPFN v2, with sumcheck, GKR and
LogUp-GKR over Goldilocks. One crate, one module per part of the plan (`docs/plan.md`,
Section 6); the proven integer semantics and the export format are in
`docs/semantics.md`. The parameters and witnesses come from
`../quantization_experiments/scripts/export_zktfm.py`; the tests and the binary look
for them in `$ZKTFM_EXPORT_DIR`, by default `../quantization_experiments/exports`.
The v2 exports (`export_zktfm.py --config zktfm-v2 --out exports/v2`, the deferred
semantics of `docs/plan.md`, Section 3.8) are looked for in `$ZKTFM_EXPORT_DIR_V2`,
by default the `v2` subdirectory of the above; the tests run on both when present.
The v2 exports of M9, whose model inputs come from the fixed-point preprocessing and
which carry their raw rows (`export_zktfm.py --config zktfm-v2 --prep int --out
exports/v2p`), are looked for in `$ZKTFM_EXPORT_DIR_V2P`, by default `v2p`.

    cargo test                               # unit tests and the small case against its trace
    cargo test --release -- --ignored        # the six evaluation runs against their traces
    cargo run --release -- check-export      # loads and checks every exported run
    cargo run --release -- check-model       # runs the integer model on every run, checks
                                             # it against the traces and prints the widths
    cargo run --release -- check-model --run small_segment_N40 --widths widths.csv
    cargo run --release -- check-model --dir ../quantization_experiments/exports/v2   # the same on v2
    cargo run --release -- bench             # the sumcheck drivers at 2^20, 2^23, 2^26 terms
    cargo run --release -- bench --sizes 20,23 --only zerocheck,matmul --csv bench.csv
    cargo run --release -- bench --only logup-range,logup-pair,logup-small,logup-table
    cargo run --release -- bench --only logup-per-table,logup-per-chunk,logup-per-site
    cargo test --release --test logup -- --ignored   # lookups of 2^26 values, about 9 GB
    cargo run --release -- prove-toy         # the toy block of M4 on 2^12 tokens, proven and verified
    cargo run --release -- prove-toy --policy reduced --limb-bits 16 --csv cost.csv
    cargo test --release --test gkr -- --ignored     # the toy of 2^12 tokens and every mutation
    cargo run --release -- commit-params --out com_w.json   # com_W of the v2 exports and its digest
    cargo run --release -- prove-online --run PhishingWebsites_s0_N1024 --row 0 --csv query.csv
    cargo run --release -- prove-online --run cmc_s0_N128 --policy reduced --limb-bits 16
    cargo test --release --test tabpfn -- --ignored  # six runs, every mutation, com_W and com_KV bound
    cargo run --release -- prove-offline --run cmc_s0_N128 --cut block --csv chunks.csv
    cargo run --release -- prove-offline --run PhishingWebsites_s0_N1024 --cut column --list
    cargo run --release -- prove-offline --run PhishingWebsites_s0_N1024 --cut column --chunk 5,6
    cargo test --release --test offline -- --ignored # three cuts, N = 128, every mutation, binding
    cargo run --release -- prove-online --run cmc_s0_N128 --pcs trivial   # the trivial commitment
    cargo run --release -- prove-online --run PhishingWebsites_s0_N1024 --cache-openings 1,16
    cargo test --release --lib pcs::whir -- --ignored   # WHIR's cost against its tables
    cargo run --release -- prove-online --run cmc_s0_N128 --batch 4   # four rows in one proof
    bash scripts/m8/submit.sh                # the M8 jobs on Rorqual, outputs in m8/
    cargo run --release -- prove-online --run cmc_s0_N128 --raw   # from the raw row (v2p exports, M9)
    cargo run --release -- prove-prep --run PhishingWebsites_s0_N1024   # the preprocessing proof (M9)
    bash scripts/m9/laptop.sh                # the measurements of docs/m9.md, in results/m9/raw
    bash scripts/m9/fidelity.sh              # the fidelity run of M9 on Rorqual
    cargo run --release -- prove-online --run cmc_s0_N128 --pcs whir-zk   # hiding WHIR (M10a), not ZK without --zk
    ZKTFM_ZK_KEY=zk.key cargo run --release -- commit-params --pcs whir-zk --hidden   # hidden weights, setup proof
    cargo run --release -- prove-offline --run cmc_s0_N128 --chunk 3 --pcs whir-zk --hidden --width-floor 24
    cargo test --release --test hidden -- --ignored   # hidden weights: a query and a chunk at N = 128
    cargo test --release --test ensemble -- --ignored # three members of cmc at N = 128
    ZKTFM_HIDDEN=1 cargo test --release --test tabpfn -- --ignored   # M5's tests under hidden weights
    bash scripts/m10/laptop.sh               # the measurements of docs/m10.md, in results/m10/raw
    bash scripts/m10/submit.sh               # the M10a jobs on Rorqual, outputs in m10/
    cargo run --release -- --zk prove-online --run cmc_s0_N128   # zero-knowledge (M11): masked proofs under the hiding WHIR
    ZKTFM_ZK_KEY=zk.key cargo run --release -- --zk commit-params --hidden   # com_W of hidden weights, masked views and setup proofs
    cargo run --release -- --zk --pcs trivial prove-online --run cmc_s0_N128   # the masked protocol under the trivial commitment, which hides nothing
    ZKTFM_ZK=1 cargo test --release --features test-hooks   # the tests of M5 to M10a on masked proofs
    RAYON_NUM_THREADS=1 cargo run --release --example fingerprint   # digests of default proofs, to compare two versions
    bash scripts/m11/laptop.sh               # the measurements of docs/m11.md, in results/m11/raw
    python3 scripts/m8/summarise.py          # the tables of docs/m8.md from results/m8
    (cd ../quantization_experiments && PYTHONPATH=. .venv/bin/python ../zktfm/scripts/m8/fit.py)
    sbatch --array=0-24 scripts/prove_offline_rorqual.sbatch   # phase A at N = 1024 on Rorqual
    sbatch scripts/bench_rorqual.sbatch      # the same bench on one cluster node
    cargo bench                              # Goldilocks throughput

The integer model (milestone M1, `docs/model.md`) is `model::ops` and `model::forward`:
phase A, phase B and the one-shot pass on `i64` with checked arithmetic, traced under
the site names of the Python simulation.

The polynomials and the sumcheck drivers (milestone M2, `docs/sumcheck.md`) are
`poly` and `sumcheck`: tensors as multilinear polynomials with named axes, padding,
masks, restriction and relabelings; the Fiat-Shamir transcript; Thaler's matrix
product batched over instances, the zero-check of a linear relation, the fraction
tree layer, the sum and product trees and the batching of claims, each with a prover,
a verifier, a completeness test and soundness tests. `cargo test` runs them on small
sizes; the 2^20 case is `#[ignore]` and runs with `cargo test --release -- --ignored`.

The lookups (milestone M3, `docs/logup.md`) are `logup`: LogUp-GKR on the fraction
trees of `sumcheck`, with tables of an index column and value columns, tuple lookups
compressed by a challenge, multiplicities, the range tables and the limb split of wider
values, small tables, and the grouping of the sites of a proof into instances, one per
table by default, per site or per chunk as the alternatives.

The graph prover (milestone M4, `docs/gkr.md`) is `pcs` and `gkr`: the commitment trait
and the trivial commitment; the graph of tensor operations with its commit policy, the
claim manager, the prover and the verifier, the grouping of instance counts by powers
of two, and the cost of the prover per node type and per site in the columns of
`results/p2_cost.csv`. Its acceptance test is `gkr::toy`, one block of v2 in miniature,
proven, verified and rejected under a mutation of every advice tensor.

The online phase (milestone M5, `docs/tabpfn.md`) is `tabpfn`: the parameters and the
large tables committed once under `com_W`, whose digest binds the metadata the graphs
are built from, the cache of a training set under `com_KV`, the graph of a query,
i.e. phase B of one test row under v2, its advice from `model`, and the prover and
verifier of the statement `logits = PhaseB(W, KV, x)`. `cargo test` checks the
relations of a query of the small case; its proof, the six evaluation runs and the
soundness tests are `#[ignore]`.

The offline phase (milestone M6, `docs/offline.md`) is `tabpfn::chunk`,
`tabpfn::chunk_advice` and `tabpfn::offline`: the training rows committed under `com_X`,
the graphs of phase A cut into chunks, one per block or within a block per column of
the item attention, or one for the whole phase, the boundaries between chunks
committed once, the advice of a chunk from `model`, and the prover and verifier of
`KV = PhaseA(W, X)`, whose `com_KV` the queries of M5 read. `cargo test` checks the
relations of the last block of the small case and the checks of the statement; the
proofs of the small case under the three cuts, the runs at N = 128 and the soundness
tests are `#[ignore]`.

The commitments (milestone M7, `docs/whir.md`) are `pcs`: a commitment is to a group
of tensors, opened once per proof for every claim on it, under the trivial commitment
or WHIR (`pcs::whir`, over `p3-whir`), the default of the subcommands, which `--pcs
trivial` replaces. WHIR commits the real positions of a tensor only, stacks the tensors
of a group into polynomials of at most 2^24 entries, batches the claims on a stack into
one and opens it on the transcript of the proof, at 100 bits per error term under
unique decoding; every round of a proof reaches 100 bits, LogUp through its grinding,
and the union over the openings of a proof is lower, 96 bits for a query (`docs/whir.md`).
A verifier trusts `com_W` as committed from the checkpoint or with its views proof,
which `commit-params` makes and checks.

The design review (milestone M8, `docs/m8.md`) measured the queries, the chunks and the
whole one-time phase on Rorqual under both commitments, fitted the constants of the
cost model and took the decisions of the plan's Table 1c; its outputs are in
`results/m8`. It stacks the sites of a lookup instance into a few fraction trees and
opens the claims on committed tensors unbatched, which halves a query's proof, and
proves several queries of one training set in one proof (`gkr::prove_batch`,
`tabpfn::prove_rows`, `prove-online --batch`), with one opening of `com_W` and
`com_KV` and one lookup instance per table for all of them.

The clamps of the linear layers and of the attention outputs are proven (`docs/clamps.md`,
after Appendix C of DeepProve): `Arith::saturate` splits each quotient into a high part
looked up with its two selectors in the table `clip` and a low part range-checked, so
that a row on which the model clips one of them has a proof. The scores, the residual
additions and the embedding's addition are still unclamped in the proven function.
