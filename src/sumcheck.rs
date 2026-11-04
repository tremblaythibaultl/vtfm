//! Sumcheck drivers on top of `p3-sumcheck` (plan, Sections 3.2, 3.7 and 6, item 2):
//! Thaler's matrix product batched over instances, the zero-check of a linear
//! relation, the element-wise product of two tensors, the degree-three layer of a
//! fraction tree, the sum and product trees over one axis, and the batching of
//! claims on one tensor. Each driver has a prover, a verifier and a shape which both
//! sides build from the layouts and never from a proof; the prover and the verifier
//! derive the same challenges from a Fiat-Shamir transcript which observes every
//! claim and every prover message.
//!
//! A reduction takes claims on an output and returns claims on inputs. A `Claim` is
//! an evaluation point in the extension field and a value, on a named tensor; the
//! claims a driver returns are checked by the consumer of the tensor: the next
//! driver, the commitment opening, or, in the tests here, a naive evaluation.
//!
//! Every use of `p3-sumcheck` and `p3-challenger` is in this module: the rest of the
//! crate sees `Transcript`, `Claim`, the shapes, the proofs and the drivers. The
//! prover keeps the witnesses in the base field and restricts them against
//! extension-field points; the working tables of the rounds are in the extension.

pub mod batch;
pub mod engine;
pub mod fraction;
pub mod grind;
pub mod hadamard;
pub mod matmul;
pub mod rounds;
pub mod transcript;
pub mod tree;
pub mod zerocheck;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::poly::PolyError;
pub use crate::poly::{EF, F};
pub use transcript::{ProofTranscript, Transcript, new_transcript, transcript_under};

/// An evaluation claim: `tensor(point) = value`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Claim<EF> {
    pub tensor: String,
    pub point: Vec<EF>,
    pub value: EF,
}

impl<EF> Claim<EF> {
    pub fn new(tensor: &str, point: Vec<EF>, value: EF) -> Self {
        Self {
            tensor: tensor.to_string(),
            point,
            value,
        }
    }
}

#[derive(Debug, Error)]
pub enum SumcheckError {
    #[error(transparent)]
    Poly(#[from] PolyError),
    #[error("shape: {0}")]
    Shape(String),
    #[error("claim: {0}")]
    Claim(String),
    #[error("rejected: {0}")]
    Rejected(String),
}

pub type Result<T> = std::result::Result<T, SumcheckError>;

/// What a prover returns: its proof and the claims the reduction produces.
pub type Reduced<P, C> = Result<(P, C)>;

/// `log2` of a power of two.
pub(crate) fn log2(len: usize) -> usize {
    assert!(len.is_power_of_two(), "{len} is not a power of two");
    len.trailing_zeros() as usize
}
