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

    cargo test                               # unit tests and the small case against its trace
    cargo test --release -- --ignored        # the six evaluation runs against their traces
    cargo run --release -- check-export      # loads and checks every exported run
    cargo run --release -- check-model       # runs the integer model on every run, checks
                                             # it against the traces and prints the widths
    cargo run --release -- check-model --run small_segment_N40 --widths widths.csv
    cargo run --release -- check-model --dir ../quantization_experiments/exports/v2   # the same on v2
    cargo run --release -- bench             # the sumcheck drivers at 2^20, 2^23, 2^26 terms
    cargo run --release -- bench --sizes 20,23 --only zerocheck,matmul --csv bench.csv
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
