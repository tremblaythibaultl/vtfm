//! LogUp-GKR (plan, Sections 3.2, 3.9 and 6, item 3): lookups of tuples of tensors
//! into public tables, proven by the logarithmic-derivative identity with the
//! fraction trees of `sumcheck::fraction`. A table is an index column and value
//! columns (`table`); the lookups of a site are tuple columns of one layout with
//! public scales, and the sites of a proof are grouped into instances by a policy,
//! one instance per table by default (`group`); an instance is proven by one tree
//! per site and one over the table (`instance`); range checks are lookups of limbs
//! into range tables (`range`).
//!
//! A proof reduces to claims on the looked-up columns, which enter the graph like
//! any other claim, on the multiplicities, which are advice and are committed, and
//! on the value columns of the tables, which are committed with the parameters. The
//! challenges are sampled from the transcript after the shape of each instance, so
//! the caller observes the commitments to the columns and the multiplicities first.

pub mod group;
pub mod instance;
pub mod range;
pub mod table;

use thiserror::Error;

use crate::poly::PolyError;
use crate::sumcheck::SumcheckError;
pub use group::{Grouping, LogupProof, LogupShape, multiplicities, prove, verify};
pub use instance::{InstanceClaims, InstanceShape, LookupShape};
pub use range::{DEFAULT_LIMB_BITS, Narrow, RangeCheck};
pub use table::{Table, TableShape};

#[derive(Debug, Error)]
pub enum LogupError {
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError),
    #[error(transparent)]
    Poly(#[from] PolyError),
    #[error("shape: {0}")]
    Shape(String),
    #[error("outside the table: {0}")]
    Outside(String),
    #[error("rejected: {0}")]
    Rejected(String),
}

pub type Result<T> = std::result::Result<T, LogupError>;

/// What a prover returns: its proof and the claims the reduction produces.
pub type Reduced<P, C> = Result<(P, C)>;
