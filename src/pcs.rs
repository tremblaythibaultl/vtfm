//! Multilinear polynomial commitments (plan, Sections 3.5 and 6, item 4): one trait
//! for the commitments to the parameters, the inputs and the advice of a proof, and
//! its two implementations, the trivial commitment of `trivial`, a Merkle root over
//! the values opened by sending the values, and WHIR (`whir`).
//!
//! A commitment is to a group of tensors, its members, each a multilinear polynomial
//! over its padded layout, so that WHIR pays its fixed cost once per group rather
//! than once per tensor: the parameters under `com_W` are one group, the advice of a
//! proof is another. An opening answers every claim on the members of one group at
//! once. The relations of the graph prover read the padded positions, e.g. a sum
//! over the lanes of a LayerNorm or the contraction of a product, while the lookups
//! read the real positions only, so that a value there would be free advice. As such,
//! a committed tensor which no edge defines must be zero off its real positions; the
//! graph says which tensors, never the proof, and the member says so at commit time.
//! The trivial commitment checks the zeros when it opens; WHIR commits the real
//! positions only, so that the padded ones are zero by construction.
//!
//! The transcript discipline is that of `p3-commit`: the prover binds a commitment
//! with `observe` once it has it and the verifier binds the one it is given with the
//! same call, at the same point of the transcript; an opening may use the transcript
//! after the claims it opens are bound.

pub mod hiding;
pub mod size;
pub mod trivial;
pub mod whir;

use std::fmt::Debug;

use p3_field::{ExtensionField, Field};
use serde::Serialize;
use serde::de::DeserializeOwned;
use thiserror::Error;

use crate::poly::{Layout, Tensor};
use crate::sumcheck::{Claim, Transcript};

pub use hiding::ZkWhirPcs;
pub use trivial::{Digest, TrivialPcs};
pub use whir::{WhirParams, WhirPcs};

#[derive(Debug, Error)]
pub enum PcsError {
    #[error("rejected: {0}")]
    Rejected(String),
    #[error("commitment: {0}")]
    Commit(String),
}

pub type Result<T> = std::result::Result<T, PcsError>;

/// A tensor of a commitment as the verifier knows it: its layout, and whether it is
/// zero off its real positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Member {
    pub layout: Layout,
    pub zero_padded: bool,
}

impl Member {
    pub fn new(layout: Layout, zero_padded: bool) -> Self {
        Self {
            layout,
            zero_padded,
        }
    }
}

/// A claim on member `member` of a commitment, with the member's values on the
/// prover's side.
#[derive(Clone, Copy, Debug)]
pub struct Opened<'a, F, EF> {
    pub member: usize,
    pub claim: &'a Claim<EF>,
    pub tensor: &'a Tensor<F>,
}

/// A commitment to groups of tensors of the base field, opened at points of the
/// extension.
pub trait Pcs<F: Field, EF: ExtensionField<F>> {
    type Commitment: Clone + Debug + PartialEq + Serialize + DeserializeOwned;
    /// What the prover keeps between commit and open; never sent.
    type ProverData;
    type Opening: Clone + Debug + Serialize + DeserializeOwned;

    /// The name of the scheme, for the reports.
    fn name(&self) -> &'static str;

    /// The scheme and its parameters, which the statement binds, so that a verifier
    /// does not assume them.
    fn describe(&self) -> String {
        self.name().to_string()
    }

    /// One commitment to the tensors, in order, each zero off its real positions
    /// when its flag is set.
    fn commit(
        &self,
        members: &[(&Tensor<F>, bool)],
    ) -> Result<(Self::Commitment, Self::ProverData)>;

    /// `commit` under a domain tag, the kind of the commitment, e.g. `com_KV`: a
    /// scheme whose commitments are randomised derives their randomness from the tag,
    /// so that a published commitment is remade by its provers and two kinds never
    /// share it. A deterministic scheme ignores the tag.
    fn commit_tagged(
        &self,
        tag: &str,
        members: &[(&Tensor<F>, bool)],
    ) -> Result<(Self::Commitment, Self::ProverData)> {
        let _ = tag;
        self.commit(members)
    }

    /// Bind a commitment in the transcript, on both sides.
    fn observe<T: Transcript<F, EF>>(&self, commitment: &Self::Commitment, t: &mut T);

    /// One opening of the claims on the members of a commitment, in order.
    fn open<T: Transcript<F, EF>>(
        &self,
        data: &Self::ProverData,
        members: &[Member],
        claims: &[Opened<'_, F, EF>],
        t: &mut T,
    ) -> Result<Self::Opening>;

    /// Accept the claims `(member, claim)` on the members of a commitment.
    fn verify<T: Transcript<F, EF>>(
        &self,
        members: &[Member],
        commitment: &Self::Commitment,
        claims: &[(usize, &Claim<EF>)],
        opening: &Self::Opening,
        t: &mut T,
    ) -> Result<()>;

    /// The scheme whose commitments anyone can remake from the tensors, for public
    /// tensors which a verifier recomputes, e.g. the tables under hidden weights
    /// (M10a): the scheme itself when its commitments are deterministic, `None` when
    /// it has no such variant.
    fn recomputable(&self) -> Option<Self>
    where
        Self: Sized,
    {
        None
    }

    /// Bytes of a commitment and of an opening, for the proof size.
    fn commitment_bytes(&self, commitment: &Self::Commitment) -> usize;
    fn opening_bytes(&self, opening: &Self::Opening) -> usize;
}
