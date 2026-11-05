//! Proofs of correct inference of the integer-only TabPFN v2, with sumcheck, GKR and
//! LogUp-GKR over Goldilocks. The plan is `docs/plan.md`, the proven semantics and
//! the export format are `docs/semantics.md`.
//!
//! The modules follow Section 6 of the plan, in dependency order. `model` reads the
//! parameters and witnesses exported by the Python simulation and runs the integer
//! forward pass against them (`docs/model.md`); `poly` holds tensors as multilinear
//! polynomials and `sumcheck` the drivers which reduce a claim on the output of an
//! operation to claims on its inputs (`docs/sumcheck.md`); `logup` proves lookups into
//! tables and range checks with LogUp-GKR (`docs/logup.md`); `pcs` commits to tensors
//! and `gkr` proves a graph of tensor operations over the commitments, on a toy block
//! of the model (`docs/gkr.md`); `tabpfn` maps the model to the graph and proves the
//! online phase, a query against committed parameters and a committed cache
//! (`docs/tabpfn.md`).

/// Tensor-operation graph, commit policy, claim manager, prover, verifier and cost attribution (M4).
pub mod gkr;
/// The hash of the crate, BLAKE2s-256: the Merkle trees, the transcript and the digests.
pub mod hash;
/// LogUp-GKR lookups: multi-column lookups, multiplicities, range and small tables, grouping.
pub mod logup;
/// Integer TabPFN v2: the v1 and v2 semantics, the parameter and witness files, phases A and B, trace.
pub mod model;
/// Multilinear polynomial commitments: the trait, the trivial commitment (M4) and WHIR (M7), plain and hiding.
pub mod pcs;
/// Tensors as multilinear polynomials: named axes, padding, masks, restriction, relabelings.
pub mod poly;
pub mod profile;
/// Sumcheck drivers: the transcript, Thaler matrix products, zero-checks, fraction, sum and product trees, claim batching.
pub mod sumcheck;
/// The model mapped to the graph: the setup commitments, the graph and advice of a query, the online proof (M5).
pub mod tabpfn;
/// Zero-knowledge: the messages under pads, the verifier's forms of them, and the proof of their relations (M11).
pub mod zk;
