# zktfm

Proofs of correct inference of the integer-only TabPFN v2, with sumcheck, GKR and
LogUp-GKR over Goldilocks. One crate, one module per part of the plan (`docs/plan.md`,
Section 6); the proven integer semantics and the export format are in
`docs/semantics.md`. The parameters and witnesses come from
`../quantization_experiments/scripts/export_zktfm.py`; the tests and the binary look
for them in `$ZKTFM_EXPORT_DIR`, by default `../quantization_experiments/exports`.

    cargo test                               # loads and checks the exports
    cargo run --release -- check-export      # the same, over every exported run
    cargo bench                              # Goldilocks throughput
