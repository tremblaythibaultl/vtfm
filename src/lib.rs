//! Proofs of correct inference of the integer-only TabPFN v2, with sumcheck, GKR and
//! LogUp-GKR over Goldilocks. The plan is `docs/plan.md`, the proven semantics and
//! the export format are `docs/semantics.md`.
//!
//! The modules follow Section 6 of the plan, in dependency order. At milestone M3,
//! `model` reads the parameters and witnesses exported by the Python simulation and
//! runs the integer forward pass against them (`docs/model.md`); `poly` holds tensors
//! as multilinear polynomials and `sumcheck` the drivers which reduce a claim on the
//! output of an operation to claims on its inputs (`docs/sumcheck.md`); `logup`
//! proves lookups into tables and range checks with LogUp-GKR (`docs/logup.md`).
//! The others are placeholders for the milestones which fill them.

/// LogUp-GKR lookups: multi-column lookups, multiplicities, range and small tables, grouping.
pub mod logup;
/// Tensors as multilinear polynomials: named axes, padding, masks, restriction, relabelings.
pub mod poly;
/// Sumcheck drivers: the transcript, Thaler matrix products, zero-checks, fraction, sum and product trees, claim batching.
pub mod sumcheck;
/// Multilinear polynomial commitment trait, trivial commitment and WHIR adapter (M4, M7).
pub mod pcs {}
/// Tensor-operation graph, claim manager, transcript, prover and verifier (M4).
pub mod gkr {}
/// Integer TabPFN v2: the v1 and v2 semantics, the parameter and witness files, phases A and B, trace.
pub mod model;
/// The model mapped to the graph: statements, advice, offline and online proofs (M5, M6).
pub mod tabpfn {}
