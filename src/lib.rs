//! Proofs of correct inference of integer-only TabPFN v2 and TACO, with sumcheck, GKR,
//! LogUp-GKR and WHIR over Goldilocks. The plan is `docs/plan.md`, the proven
//! semantics and the export format are `docs/semantics.md`, and `docs/architecture.md`
//! describes the whole system.
//!
//! The modules are in dependency order. `model` reads the parameters and witnesses
//! exported by the Python simulation and runs the integer forward pass against them
//! (`docs/model.md`); `poly` holds tensors as multilinear polynomials and `sumcheck`
//! the drivers which reduce a claim on the output of an operation to claims on its
//! inputs (`docs/sumcheck.md`); `logup` proves lookups into tables and range checks
//! with LogUp-GKR (`docs/logup.md`); `pcs` commits to tensors (`docs/whir.md`) and
//! `gkr` proves a graph of tensor operations over the commitments (`docs/gkr.md`);
//! `tabpfn` maps the model to graphs and proves its three phases: the setup
//! commitments, the one-time phase of a training set (the preprocessing and phase A,
//! in chunks) and the queries, for TabPFN v2 and for TACO (`docs/tabpfn.md`,
//! `docs/offline.md`, `docs/m9.md`, `docs/taco.md`).

/// Tensor-operation graph, commit policy, claim manager, prover, verifier and cost attribution (M4).
pub mod gkr;
/// The hash of the crate, BLAKE2s-256: the Merkle trees, the transcript and the digests.
pub mod hash;
/// LogUp-GKR lookups: multi-column lookups, multiplicities, range and small tables, grouping.
pub mod logup;
/// Integer TabPFN v2 and TACO: the v2 semantics, the parameter and witness files, phases A and B, trace.
pub mod model;
/// Multilinear polynomial commitments: the trait, the trivial commitment (M4) and WHIR (M7).
pub mod pcs;
/// Tensors as multilinear polynomials: named axes, padding, masks, restriction, relabelings.
pub mod poly;
pub mod profile;
/// Sumcheck drivers: the transcript, Thaler matrix products, zero-checks, fraction, sum and product trees, claim batching.
pub mod sumcheck;
/// The model mapped to the graph: the setup, the preprocessing, phase A in chunks, the queries, and TACO.
pub mod tabpfn;
