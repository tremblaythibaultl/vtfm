# zktfm

Proofs of correct inference of the integer-only TabPFN v2, with sumcheck, GKR and
LogUp-GKR over Goldilocks. One crate, one module per part of the plan (`docs/plan.md`,
Section 6); the proven integer semantics and the export format are in
`docs/semantics.md`. The parameters and witnesses come from
`../quantization_experiments/scripts/export_zktfm.py`; the tests and the binary look
for them in `$ZKTFM_EXPORT_DIR`, by default `../quantization_experiments/exports`.

    cargo test                               # unit tests and the small case against its trace
    cargo test --release -- --ignored        # the six evaluation runs against their traces
    cargo run --release -- check-export      # loads and checks every exported run
    cargo run --release -- check-model       # runs the integer model on every run, checks
                                             # it against the traces and prints the widths
    cargo run --release -- check-model --run small_segment_N40 --widths widths.csv
    cargo bench                              # Goldilocks throughput

The integer model (milestone M1, `docs/model.md`) is `model::ops` and `model::forward`:
phase A, phase B and the one-shot pass on `i64` with checked arithmetic, traced under
the site names of the Python simulation.
