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
pub use trivial::{Digest, MaskedTrivial, TrivialPcs};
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

/// What a commitment of a masked proof (M11) is to: a commitment which proofs open
/// again, e.g. `com_W` or `com_KV`, one proof's own, its advice and pads, or the
/// masks of the sumchecks which end it. The scheme lays out and randomises each
/// differently (`Pcs::masked_commit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Published,
    Fresh,
    Masks,
}

/// A box of a member in a stack of a masked commitment: its first entry in the
/// stack's logical order, its free variables, which are the trailing variables of
/// its slice, and the claim's variables they read, and the claim's variables its
/// fixed bits match.
#[derive(Clone, Debug)]
pub struct StackSlot {
    pub member: usize,
    pub part: usize,
    pub offset: usize,
    pub arity: usize,
    pub fixed: Vec<(usize, bool)>,
    pub free: Vec<usize>,
}

/// The stacks of a masked commitment as both sides derive them from the members:
/// the variables of each stack, every box at its slice, in the order of the members,
/// and the variables of the
/// physical stack, its leading `rotate` being the trailing `rotate` of the logical
/// order, so that the columns of the encoding, its leading variables, interleave
/// the logical stack and its tail of randomness is the top rows of every column.
#[derive(Clone, Debug)]
pub struct Stacks {
    pub parts: Vec<usize>,
    pub slots: Vec<StackSlot>,
    pub rotate: usize,
}

impl Stacks {
    /// The physical index of logical entry `x` of a stack of `nv` variables.
    pub fn physical(&self, nv: usize, x: usize) -> usize {
        let k = self.rotate;
        if k == 0 {
            return x;
        }
        let low = x & ((1 << k) - 1);
        (low << (nv - k)) | (x >> k)
    }

    /// The logical point of a physical point.
    pub fn logical<A: Copy>(&self, gamma: &[A]) -> Vec<A> {
        let k = self.rotate;
        [&gamma[k..], &gamma[..k]].concat()
    }

    /// The physical point of a logical point.
    pub fn physical_point<A: Copy>(&self, point: &[A]) -> Vec<A> {
        let k = self.rotate;
        let n = point.len();
        [&point[n - k..], &point[..n - k]].concat()
    }

    /// The boxes of member `m`, which are consecutive.
    pub fn slots_of(&self, m: usize) -> &[StackSlot] {
        let start = self.slots.partition_point(|s| s.member < m);
        let end = self.slots.partition_point(|s| s.member <= m);
        &self.slots[start..end]
    }

    /// The boxes of member `m`, with the equality of their fixed bits with `point`.
    fn boxes_of<'s, EF: Field>(
        &'s self,
        m: usize,
        point: &'s [EF],
    ) -> impl Iterator<Item = (&'s StackSlot, EF)> + 's {
        self.slots_of(m).iter().map(move |s| {
            let e = s
                .fixed
                .iter()
                .map(|&(v, b)| if b { point[v] } else { EF::ONE - point[v] })
                .product();
            (s, e)
        })
    }

    /// `coef` times the weights of the claim on member `m` at `point`, added to the
    /// tables of the stacks, in the physical order.
    pub fn add_claim<EF: Field>(&self, tables: &mut [Vec<EF>], m: usize, point: &[EF], coef: EF) {
        for (s, e) in self.boxes_of(m, point) {
            let nv = self.parts[s.part];
            let local: Vec<EF> = s.free.iter().map(|&v| point[v]).collect();
            let eq = crate::poly::eq_table(&local);
            let w = coef * e;
            let table = &mut tables[s.part];
            for (t, &x) in eq.iter().enumerate() {
                table[self.physical(nv, s.offset + t)] += w * x;
            }
        }
    }

    /// `coef` times the weights of the claim on member `m` at `point` on stack `part`
    /// alone, added to its table.
    pub fn add_claim_on<EF: Field>(
        &self,
        table: &mut [EF],
        part: usize,
        m: usize,
        point: &[EF],
        coef: EF,
    ) {
        for (s, e) in self.boxes_of(m, point).filter(|(s, _)| s.part == part) {
            let nv = self.parts[part];
            let local: Vec<EF> = s.free.iter().map(|&v| point[v]).collect();
            let eq = crate::poly::eq_table(&local);
            let w = coef * e;
            for (t, &x) in eq.iter().enumerate() {
                table[self.physical(nv, s.offset + t)] += w * x;
            }
        }
    }

    /// The value of the claim on member `m` at `point`, from the prover's stacks.
    pub fn claim_value<F: Field, EF: Field + p3_field::Algebra<F>>(
        &self,
        tables: &[&[F]],
        m: usize,
        point: &[EF],
    ) -> EF {
        self.boxes_of(m, point)
            .map(|(s, e)| {
                let nv = self.parts[s.part];
                let local: Vec<EF> = s.free.iter().map(|&v| point[v]).collect();
                let eq = crate::poly::eq_table(&local);
                let table = tables[s.part];
                let v: EF = eq
                    .iter()
                    .enumerate()
                    .map(|(t, &w)| w * table[self.physical(nv, s.offset + t)])
                    .sum();
                e * v
            })
            .sum()
    }

    /// The stacks the boxes of member `m` are on.
    pub fn parts_of(&self, m: usize) -> impl Iterator<Item = usize> + '_ {
        let mut seen: Vec<usize> = self.slots_of(m).iter().map(|s| s.part).collect();
        seen.dedup();
        seen.into_iter()
    }

    /// The weight of the claim on member `m` at `point` on stack `part` at its
    /// physical point `gamma`.
    pub fn claim_at<EF: Field>(&self, part: usize, m: usize, point: &[EF], gamma: &[EF]) -> EF {
        let g = self.logical(gamma);
        self.boxes_of(m, point)
            .filter(|(s, _)| s.part == part)
            .map(|(s, e)| {
                let nv = self.parts[part];
                let high = nv - s.arity;
                let sel = s.offset >> s.arity;
                let mut w = e;
                for (j, &gj) in g.iter().enumerate().take(high) {
                    let b = (sel >> (high - 1 - j)) & 1 == 1;
                    w *= if b { gj } else { EF::ONE - gj };
                }
                for (j, &v) in s.free.iter().enumerate() {
                    let (x, y) = (point[v], g[high + j]);
                    w *= x * y + (EF::ONE - x) * (EF::ONE - y);
                }
                w
            })
            .sum()
    }

    /// The physical index of entry `e` of member `m`, a member of one box.
    pub fn entry(&self, m: usize, e: usize) -> (usize, usize) {
        let s = self.slots_of(m).first().expect("a member with a box");
        (s.part, self.physical(self.parts[s.part], s.offset + e))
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

    /// Whether the proofs under this scheme are masked (M11): the graph prover then
    /// sends its messages under pads and ends with the proof of their relations,
    /// which opens each stack of each commitment at one point.
    fn masked(&self) -> bool {
        false
    }

    /// A commitment of a masked proof, laid out and randomised for its role; a
    /// published one's randomness drawn from `tag`, as `commit_tagged`'s.
    fn masked_commit(
        &self,
        members: &[(&Tensor<F>, bool)],
        role: Role,
        tag: Option<&str>,
    ) -> Result<(Self::Commitment, Self::ProverData)> {
        let _ = (members, role, tag);
        Err(PcsError::Commit(format!("{} does not mask", self.name())))
    }

    /// The stacks of a masked commitment of `role` to `members`.
    fn masked_stacks(&self, members: &[Member], role: Role) -> Result<Stacks> {
        let _ = (members, role);
        Err(PcsError::Commit(format!("{} does not mask", self.name())))
    }

    /// The prover's stacks of a masked commitment, in the physical order.
    fn masked_tables<'a>(&self, data: &'a Self::ProverData) -> Result<Vec<&'a [F]>> {
        let _ = data;
        Err(PcsError::Commit(format!("{} does not mask", self.name())))
    }

    /// The opening of stack `part` of a masked commitment at one physical point.
    fn masked_open<T: Transcript<F, EF>>(
        &self,
        data: &Self::ProverData,
        part: usize,
        point: &[EF],
        t: &mut T,
    ) -> Result<Self::Opening> {
        let _ = (data, part, point, t);
        Err(PcsError::Commit(format!("{} does not mask", self.name())))
    }

    /// Accept `value` as stack `part` of a masked commitment of `role` to `members`
    /// at the physical point `point`.
    #[allow(clippy::too_many_arguments)]
    fn masked_verify<T: Transcript<F, EF>>(
        &self,
        commitment: &Self::Commitment,
        members: &[Member],
        role: Role,
        part: usize,
        point: &[EF],
        value: EF,
        opening: &Self::Opening,
        t: &mut T,
    ) -> Result<()> {
        let _ = (commitment, members, role, part, point, value, opening, t);
        Err(PcsError::Rejected(format!("{} does not mask", self.name())))
    }
}
