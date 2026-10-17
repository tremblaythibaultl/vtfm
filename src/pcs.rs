//! Multilinear polynomial commitments (plan, Sections 3.5 and 6, item 4): one trait
//! for the commitments to the parameters, the inputs and the advice of a proof, and
//! its first implementation, the trivial commitment of `trivial`, a Merkle root over
//! the values opened by sending the values. WHIR joins behind the same trait at M7.
//!
//! A commitment is to a tensor, i.e. to the multilinear polynomial over its padded
//! layout. The relations of the graph prover read the padded positions, e.g. a sum
//! over the lanes of a LayerNorm or the contraction of a product, while the lookups
//! read the real positions only, so that a value there would be free advice. As such,
//! a committed tensor which no edge defines must be zero off its real positions, and
//! the verifier asks the opening to show it; the graph says which tensors, never
//! the proof. The trivial commitment checks the zeros when it opens; a commitment
//! which does not see the values must commit to the real positions only or prove
//! the zeros.
//!
//! The transcript discipline is that of `p3-commit`: the prover binds a commitment
//! with `observe` once it has it and the verifier binds the one it is given with the
//! same call, at the same point of the transcript; an opening may use the transcript
//! after the claims it opens are bound.

pub mod trivial;

use std::fmt::Debug;

use p3_field::{ExtensionField, Field};
use serde::Serialize;
use serde::de::DeserializeOwned;
use thiserror::Error;

use crate::poly::{Layout, Tensor};
use crate::sumcheck::{Claim, Transcript};

pub use trivial::{Digest, TrivialPcs};

#[derive(Debug, Error)]
pub enum PcsError {
    #[error("rejected: {0}")]
    Rejected(String),
}

pub type Result<T> = std::result::Result<T, PcsError>;

/// A commitment to tensors of the base field, opened at points of the extension.
pub trait Pcs<F: Field, EF: ExtensionField<F>> {
    type Commitment: Clone + Debug + PartialEq + Serialize + DeserializeOwned;
    /// What the prover keeps between commit and open; never sent.
    type ProverData;
    type Opening: Clone + Debug + Serialize + DeserializeOwned;

    fn commit(&self, tensor: &Tensor<F>) -> (Self::Commitment, Self::ProverData);

    /// Bind a commitment in the transcript, on both sides.
    fn observe<T: Transcript<F, EF>>(&self, commitment: &Self::Commitment, t: &mut T);

    /// An opening of the committed tensor at the point of a claim.
    fn open<T: Transcript<F, EF>>(
        &self,
        data: &Self::ProverData,
        tensor: &Tensor<F>,
        claim: &Claim<EF>,
        t: &mut T,
    ) -> Self::Opening;

    /// Accept the claim on a tensor of `layout` committed as `commitment`, which is
    /// zero off its real positions when `zero_padded`.
    #[allow(clippy::too_many_arguments)]
    fn verify<T: Transcript<F, EF>>(
        &self,
        layout: &Layout,
        zero_padded: bool,
        commitment: &Self::Commitment,
        claim: &Claim<EF>,
        opening: &Self::Opening,
        t: &mut T,
    ) -> Result<()>;

    /// Bytes of a commitment and of an opening, for the proof size.
    fn commitment_bytes(&self, commitment: &Self::Commitment) -> usize;
    fn opening_bytes(&self, opening: &Self::Opening) -> usize;
}
