//! The graph prover (plan, Sections 3.2, 3.6, 3.9 and 6, item 5): a statement is a
//! graph of tensor operations over committed inputs, parameters and advice, and its
//! proof reduces a claim on every output and every relation, backwards through the
//! graph, to openings of the commitments. `graph` holds the nodes, edges,
//! constraints and the commit policy, `witness` the prover's evaluation of the
//! graph, `proof` the prover, the verifier and the claim manager, `cost` the
//! per-node attribution of the prover's work, and `toy` the toy model of the
//! milestone M4, a block of the model in miniature.

pub mod cost;
pub mod graph;
pub mod proof;
pub mod toy;
pub mod witness;

use thiserror::Error;

use crate::logup::LogupError;
use crate::pcs::PcsError;
use crate::poly::PolyError;
use crate::sumcheck::SumcheckError;

pub use cost::{Cost, CostSheet};
pub use graph::{Builder, CommitPolicy, Constraint, Edge, Graph, Id, Kind, Node, Term, WideExp};
pub use proof::{
    Committed, Known, Proof, ProofOf, ProofSize, Public, Statement, Step, Values, prove,
    prove_batch, prove_evaluated, prove_with, statement, verify, verify_batch,
};
pub use witness::{Witness, complete, complete_values, evaluate};

#[derive(Debug, Error)]
pub enum GkrError {
    #[error(transparent)]
    Poly(#[from] PolyError),
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError),
    #[error(transparent)]
    Logup(#[from] LogupError),
    #[error(transparent)]
    Pcs(#[from] PcsError),
    #[error(transparent)]
    Model(#[from] crate::model::ModelError),
    #[error("graph: {0}")]
    Graph(String),
    /// The toy's witness disagrees with the model, or its calibration clips.
    #[error("witness: {0}")]
    Witness(String),
    #[error("rejected: {0}")]
    Rejected(String),
}

pub type Result<T> = std::result::Result<T, GkrError>;
