//! Multilinear polynomial commitments (plan, Sections 3.5 and 6, item 4): one trait
//! for the commitments to the parameters, the inputs and the advice of a proof, and
//! its implementations: the trivial commitment of `trivial`, a Merkle root over the
//! values opened by sending the values, and WHIR (`whir`).
//!
//! A commitment is to a group of tensors, its members, each a multilinear polynomial
//! over its padded layout, so that WHIR pays its fixed cost once per group rather
//! than once per tensor: the parameters under `com_W` are one group, the advice of a
//! proof is another. An opening answers every claim on the members of one group at
//! once, and `open_batch` the claims on every group a proof opens, which WHIR answers
//! by one proof (`docs/whir.md`, "Commitments opened together"). The relations of the graph prover read the padded positions, e.g. a sum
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

pub mod size;
pub mod trivial;
pub mod whir;

use std::fmt::Debug;

use p3_field::{ExtensionField, Field};
use serde::Serialize;
use serde::de::DeserializeOwned;
use thiserror::Error;

use crate::poly::{Evals, Layout, Widen};
use crate::sumcheck::{Claim, ProofTranscript, Transcript, new_transcript};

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
    pub tensor: &'a dyn Widen<F>,
}

/// A commitment's share of a batched opening, on the prover's side: what `commit` or
/// `commit_lean` kept of it, its members, the tensor of every member when the data
/// is `commit_lean`'s (`None` for `commit`'s), and the claims on its members.
pub struct OpenGroup<'a, D, V, F, EF> {
    pub data: &'a D,
    pub members: &'a [Member],
    pub tensors: Option<&'a [&'a V]>,
    pub claims: &'a [Opened<'a, F, EF>],
}

/// A commitment's share of a batched opening, on the verifier's side.
pub struct CheckGroup<'a, C, EF> {
    pub members: &'a [Member],
    pub commitment: &'a C,
    pub claims: &'a [(usize, &'a Claim<EF>)],
}

/// A commitment to groups of tensors of the base field, opened at points of the
/// extension.
///
/// A scheme is shared by threads, and its commitments and what the prover keeps move
/// between them, so that separate commitments are made in parallel.
pub trait Pcs<F: Field, EF: ExtensionField<F>>: Sync {
    type Commitment: Clone + Debug + PartialEq + Serialize + DeserializeOwned + Send + Sync;
    /// What the prover keeps between commit and open; never sent.
    type ProverData: Send + Sync;
    type Opening: Clone + Debug + Serialize + DeserializeOwned;

    /// The name of the scheme, for the reports.
    fn name(&self) -> &'static str;

    /// The scheme and its parameters, which the statement binds, so that a verifier
    /// does not assume them.
    fn describe(&self) -> String {
        self.name().to_string()
    }

    /// A fresh transcript of a proof under the scheme, seeded with `label`.
    fn transcript(&self, label: &[u8]) -> ProofTranscript {
        new_transcript(label)
    }

    /// One commitment to the tensors, in order, each zero off its real positions
    /// when its flag is set.
    fn commit(
        &self,
        members: &[(&impl Evals<F>, bool)],
    ) -> Result<(Self::Commitment, Self::ProverData)>;

    /// Bind a commitment in the transcript, on both sides.
    /// The commitment of `commit`, whose prover data may keep less than `commit`'s:
    /// it is opened by `open_members`, which is given every member's tensor again.
    /// The commitment and the openings are those of `commit` and `open`.
    fn commit_lean(
        &self,
        members: &[(&impl Evals<F>, bool)],
    ) -> Result<(Self::Commitment, Self::ProverData)> {
        self.commit(members)
    }

    fn observe<T: Transcript<F, EF>>(&self, commitment: &Self::Commitment, t: &mut T);

    /// The opening of `open` from the data of `commit_lean`, with `tensors` the
    /// tensors of every member, in order.
    fn open_members<T: Transcript<F, EF>>(
        &self,
        data: &Self::ProverData,
        members: &[Member],
        tensors: &[&impl Evals<F>],
        claims: &[Opened<'_, F, EF>],
        t: &mut T,
    ) -> Result<Self::Opening> {
        let _ = tensors;
        self.open(data, members, claims, t)
    }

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

    /// The openings of the claims on several commitments, in order, after every claim
    /// they open is bound: one per commitment by default, in turn, which a scheme may
    /// replace by fewer openings of all of them together.
    fn open_batch<T: Transcript<F, EF>, V: Evals<F>>(
        &self,
        groups: &[OpenGroup<'_, Self::ProverData, V, F, EF>],
        t: &mut T,
    ) -> Result<Vec<Self::Opening>> {
        let mut out = Vec::with_capacity(groups.len());
        for g in groups {
            out.push(match g.tensors {
                Some(ts) => self.open_members(g.data, g.members, ts, g.claims, t)?,
                None => self.open(g.data, g.members, g.claims, t)?,
            });
        }
        Ok(out)
    }

    /// Accept the openings of `open_batch` of the claims on several commitments.
    fn verify_batch<T: Transcript<F, EF>>(
        &self,
        groups: &[CheckGroup<'_, Self::Commitment, EF>],
        openings: &[Self::Opening],
        t: &mut T,
    ) -> Result<()> {
        if openings.len() != groups.len() {
            return Err(PcsError::Rejected(format!(
                "{} openings for {} commitments with claims",
                openings.len(),
                groups.len()
            )));
        }
        for (g, o) in groups.iter().zip(openings) {
            self.verify(g.members, g.commitment, g.claims, o, t)?;
        }
        Ok(())
    }

    /// Bytes of a commitment and of an opening, for the proof size.
    fn commitment_bytes(&self, commitment: &Self::Commitment) -> usize;
    fn opening_bytes(&self, opening: &Self::Opening) -> usize;
}
