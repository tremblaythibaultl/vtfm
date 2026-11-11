//! The WHIR commitment (plan, Section 3.5), over `p3-whir` with Goldilocks and its
//! quadratic extension.
//!
//! A group of tensors is committed as stacks of at most `2^24` entries, each one
//! multilinear polynomial, one Merkle tree under BLAKE2s-256 over its Reed-Solomon
//! encoding. Every box of a member is an aligned slice of its stack, so that a claim
//! on a box is a claim on the stack at a point with Boolean leading coordinates. The
//! claims on a stack are batched into one by the `batch` driver, and each stack with
//! a claim is opened by one WHIR proof, at the batch's point. A tensor which must be
//! zero off its real positions is committed on those
//! only: its real box, the product over its axes of `[0, size)`, is the disjoint
//! union of aligned boxes of power-of-two sides, one per choice of a set bit of each
//! size, e.g. `[0, 128)` and `[128, 192)` for 192 lanes padded to 256, and each box is
//! a table of the stack. The padded positions are then zero by construction, since
//! nothing is committed there: the multilinear extension of the padded tensor at `r`
//! is `Σ_B eq_B(r) · T_B(r_B)`, with `eq_B` the equality of the fixed high bits of the
//! box's axes with its offset, in closed form, and `T_B(r_B)` the box's table at the
//! box's free variables, which the opening sends. A tensor which may be nonzero on
//! its padding, a committed derived tensor, is one table of its padded size.
//!
//! The transcript is the proof's own: the commitment is bound by `observe` where the
//! graph binds it, the prover commits outside the transcript (WHIR's commit binds
//! nothing but the root, which is bound here instead), and the opening runs WHIR on
//! the transcript of the proof, after every claim it opens, so that its challenges
//! follow everything before and its messages everything after. No challenger is
//! seeded apart.
//!
//! The parameters are those of `WhirParams::default()`: 100 bits per error term
//! under unique decoding, i.e. with no conjecture and a single codeword per
//! commitment, so that the reductions of the proof drawn after a commitment are not
//! charged over a list of candidates; a starting rate of 1/2, folding by 2^4, 16
//! bits of grinding and stacks of at most `2^24`, at which the union of the error
//! terms of one opening is 97.6 bits. The statement and the label of `com_W` bind
//! them (`describe`), so that a verifier does not assume them.

use std::sync::Arc;

use p3_commit::MultilinearPcs;
use p3_dft::Radix2DFTSmallBatch;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_sumcheck::layout::{PrefixProver, Table};
use p3_sumcheck::{OpeningBatch, OpeningProtocol, PrescribedPointPcs, TableShape, TableSpec};
use p3_symmetric::MerkleCap;
use p3_whir::{
    FoldingFactor, PcsProof, ProtocolParameters, SecurityAssumption, WhirConfig, WhirProver,
    WhirProverData,
};

use super::{Member, Opened, Pcs, PcsError, Result, StackSlot, Stacks};
use crate::hash::{LeafHash, NodeHash};
use crate::poly::{EF, F, Layout, Tensor, log2_ceil, restrict_vars};
use crate::sumcheck::batch::BatchProof;
use crate::sumcheck::{Claim, ProofTranscript, Transcript};
use rayon::prelude::*;

type Packed = <F as Field>::Packing;
pub(super) type Mmcs = MerkleTreeMmcs<Packed, Packed, LeafHash, NodeHash, 2, 4>;
pub(super) type Dft = Radix2DFTSmallBatch<F>;
type Stack = PrefixProver<F, EF>;
type Prover<T> = WhirProver<EF, F, Dft, Mmcs, T, Stack>;

/// The security parameters of WHIR, in one place.
#[derive(Clone, Debug)]
pub struct WhirParams {
    /// The target of each error term, in bits.
    pub security_level: usize,
    pub assumption: SecurityAssumption,
    /// `log2` of the inverse rate of the first code.
    pub starting_log_inv_rate: usize,
    /// Variables folded per round.
    pub folding: usize,
    /// Bits of proof of work per round.
    pub pow_bits: usize,
    /// The largest stack of one commitment, in variables: a larger group is split
    /// into several, each with its root and its proof.
    pub max_stack: usize,
    /// By how much `log2` of the inverse rate grows at each round after the first
    /// code, at most `folding − 1`, the default, at which the domain halves per
    /// round; a smaller step shrinks the domain of the later rounds faster, for more
    /// queries on them.
    pub rate_step: usize,
}

impl Default for WhirParams {
    fn default() -> Self {
        Self {
            security_level: 100,
            assumption: SecurityAssumption::UniqueDecoding,
            starting_log_inv_rate: 1,
            folding: 4,
            pow_bits: 16,
            max_stack: MAX_STACK,
            rate_step: 3,
        }
    }
}

impl WhirParams {
    /// The protocol on a stack of `2^num_variables`.
    pub(super) fn protocol(&self, num_variables: usize) -> ProtocolParameters {
        let folding_factor = FoldingFactor::Constant(self.folding);
        // The default step leaves the rates to `p3-whir`, as before the step existed.
        let round_log_inv_rates = if self.rate_step + 1 == self.folding {
            vec![]
        } else {
            let rounds = folding_factor
                .compute_folding_schedule(num_variables)
                .map_or(0, |s| s.len().saturating_sub(1));
            (1..=rounds)
                .map(|i| self.starting_log_inv_rate + self.rate_step * i)
                .collect()
        };
        ProtocolParameters {
            starting_log_inv_rate: self.starting_log_inv_rate,
            round_log_inv_rates,
            folding_factor,
            soundness_type: self.assumption,
            security_level: self.security_level,
            pow_bits: self.pow_bits,
        }
    }

    /// The parameters and the hash of the trees and the transcript, which the
    /// statements bind.
    pub fn describe(&self) -> String {
        let step = if self.rate_step + 1 == self.folding {
            String::new()
        } else {
            format!(", rate step {}", self.rate_step)
        };
        format!(
            "WHIR {} bits per term, {:?}, rate 2^-{}, folding 2^{}{step}, {} bits of grinding, stacks of 2^{}, hash {}",
            self.security_level,
            self.assumption,
            self.starting_log_inv_rate,
            self.folding,
            self.pow_bits,
            self.max_stack,
            crate::hash::NAME,
        )
    }

    /// The Merkle commitment of the trees.
    pub(super) fn mmcs(&self) -> Mmcs {
        Mmcs::new(LeafHash, NodeHash, 0)
    }
}

/// The WHIR commitment over Goldilocks.
#[derive(Clone)]
pub struct WhirPcs {
    pub params: WhirParams,
    mmcs: Mmcs,
    dft: Dft,
}

impl Default for WhirPcs {
    fn default() -> Self {
        Self::new(WhirParams::default())
    }
}

impl std::fmt::Debug for WhirPcs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WhirPcs({})", self.params.describe())
    }
}

/// The smallest stack WHIR is asked to commit, in variables.
pub(super) const MIN_STACK: usize = 10;

impl WhirPcs {
    pub fn new(params: WhirParams) -> Self {
        Self {
            mmcs: params.mmcs(),
            params,
            dft: Dft::default(),
        }
    }

    fn prover<T: Transcript<F, EF>>(&self, num_variables: usize) -> Result<Prover<T>> {
        let config =
            WhirConfig::<EF, F, T>::new(num_variables, self.params.protocol(num_variables))
                .map_err(|e| PcsError::Commit(format!("WHIR at 2^{num_variables}: {e:?}")))?;
        Ok(Prover::<T>::new(config, self.dft.clone(), self.mmcs))
    }
}

impl WhirPcs {
    /// The variables of each stack of a commitment to `members`, which the opening
    /// of every stack with a claim makes one WHIR proof of.
    pub fn stack_vars(&self, members: &[Member]) -> Result<Vec<usize>> {
        Ok(Plan::new(members, &self.params)?
            .parts
            .iter()
            .map(|(_, nv)| *nv)
            .collect())
    }

    /// The composed security of one opening of `claims` claims on a stack of
    /// `2^num_variables`, as `p3-whir` bounds it: the bits of its whole algebraic
    /// error, and `log2` of the candidates the commitment leaves open, by which the
    /// errors of the reductions drawn after the commitment, i.e. the sumchecks of the
    /// proof, are multiplied.
    pub fn security(&self, num_variables: usize, claims: usize) -> Result<(f64, f64)> {
        let pcs = self.prover::<ProofTranscript>(num_variables)?;
        let protocol = OpeningProtocol::new(vec![TableSpec::new(
            TableShape::new(num_variables, 1),
            (0..claims)
                .map(|_| OpeningBatch::new(vec![0], vec![]))
                .collect(),
        )]);
        let s = PrescribedPointPcs::<EF, ProofTranscript>::prescribed_security(&pcs, &protocol)
            .ok_or_else(|| PcsError::Commit("no security bound".into()))?;
        Ok((s.error().0, s.log2_max_candidates))
    }
}

/// An aligned box of a member's real positions: the fixed high bits of its axes, as
/// `(variable, bit)`, and its free variables, in order.
#[derive(Clone, Debug)]
struct SubBox {
    fixed: Vec<(usize, bool)>,
    free: Vec<usize>,
    /// The offset and the `log2` of the side of the box on every axis.
    sides: Vec<(usize, usize)>,
}

impl SubBox {
    fn from_sides(layout: &Layout, sides: Vec<(usize, usize)>) -> Self {
        let (mut fixed, mut free) = (Vec::new(), Vec::new());
        for (i, &(offset, k)) in sides.iter().enumerate() {
            let vars = layout.vars(i);
            let high = vars.len() - k;
            for j in 0..high {
                let bit = (offset >> k) >> (high - 1 - j) & 1 == 1;
                fixed.push((vars.start + j, bit));
            }
            free.extend(vars.start + high..vars.end);
        }
        Self { fixed, free, sides }
    }
}

/// The boxes of a member, in the order of the stack, none of more than
/// `2^max_stack` entries: a larger box is split along its leading free variables.
fn boxes(member: &Member, max_stack: usize) -> Vec<SubBox> {
    let layout = &member.layout;
    // The intervals of every axis: the whole padded axis, or one aligned interval per
    // set bit of the size, the largest first.
    let intervals: Vec<Vec<(usize, usize)>> = layout
        .axes()
        .iter()
        .map(|a| {
            if !member.zero_padded || a.is_full() {
                return vec![(0, a.log)];
            }
            let mut out = Vec::new();
            let mut offset = 0;
            for k in (0..a.log).rev() {
                if a.size >> k & 1 == 1 {
                    out.push((offset, k));
                    offset += 1 << k;
                }
            }
            out
        })
        .collect();
    let mut out: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
    for axis in &intervals {
        out = out
            .into_iter()
            .flat_map(|prefix| {
                axis.iter().map(move |&iv| {
                    let mut p = prefix.clone();
                    p.push(iv);
                    p
                })
            })
            .collect();
    }
    let mut split = Vec::new();
    for sides in out {
        let free: usize = sides.iter().map(|s| s.1).sum();
        split.extend(split_sides(&sides, free.saturating_sub(max_stack)));
    }
    split
        .into_iter()
        .map(|sides| SubBox::from_sides(layout, sides))
        .collect()
}

/// The `2^extra` boxes of `sides` with its first `extra` free variables fixed, in
/// the order of those variables.
fn split_sides(sides: &[(usize, usize)], extra: usize) -> Vec<Vec<(usize, usize)>> {
    let Some((i, &(offset, k))) = sides.iter().enumerate().find(|(_, s)| s.1 > 0) else {
        return vec![sides.to_vec()];
    };
    if extra == 0 {
        return vec![sides.to_vec()];
    }
    let j = extra.min(k);
    let mut out = Vec::new();
    for b in 0..1usize << j {
        let mut s = sides.to_vec();
        s[i] = (offset + (b << (k - j)), k - j);
        out.extend(split_sides(&s, extra - j));
    }
    out
}

/// The values of a box, its free variables most significant first.
fn box_values(layout: &Layout, b: &SubBox, values: &[F]) -> Vec<F> {
    let n = b.sides.len();
    if n == 0 {
        return vec![values[0]];
    }
    let logs: Vec<usize> = layout.axes().iter().map(|a| a.log).collect();
    let mut strides = vec![1usize; n];
    for i in (0..n - 1).rev() {
        strides[i] = strides[i + 1] << logs[i + 1];
    }
    // The last axis is copied in runs; the others are counted, the last of them
    // least significant.
    let run = 1usize << b.sides[n - 1].1;
    let outer: usize = b.sides[..n - 1].iter().map(|s| s.1).sum();
    let mut out = Vec::with_capacity(run << outer);
    for o in 0..1usize << outer {
        let mut rest = o;
        let mut start = b.sides[n - 1].0 * strides[n - 1];
        for i in (0..n - 1).rev() {
            let k = b.sides[i].1;
            start += (b.sides[i].0 + (rest & ((1 << k) - 1))) * strides[i];
            rest >>= k;
        }
        out.extend_from_slice(&values[start..start + run]);
    }
    out
}

/// The largest stack of one WHIR commitment, in variables. Under unique decoding,
/// at a rate of 1/2 and 16 bits of grinding, a stack of `2^24` keeps the composed
/// bound at 97.6 bits (97.4 under the hiding WHIR, and 97.0 at `2^25`, which
/// `Plan::with_tail` never makes), and its weights in the batch at 256 MB; under the
/// Johnson bound, 16 bits of grinding afford `2^22` at most.
const MAX_STACK: usize = 24;

/// A box of a member in a stack, at the slice `selector` of `2^arity` entries.
struct Slot {
    member: usize,
    b: SubBox,
    arity: usize,
    part: usize,
    selector: usize,
}

/// The stacks of a group, both sides deriving them from the members alone: the
/// boxes of every member, in order, filled into stacks of at most `2^max_stack`
/// entries, and in each stack laid out the largest first, so that every box is an
/// aligned slice of the stack, i.e. the stack at a point whose leading coordinates
/// are the box's selector.
pub(super) struct Plan {
    slots: Vec<Slot>,
    /// The slots and the variables of every stack.
    pub(super) parts: Vec<(Vec<usize>, usize)>,
}

impl Plan {
    fn new(members: &[Member], params: &WhirParams) -> Result<Self> {
        Self::with_min(members, params, MIN_STACK)
    }

    /// The plan with stacks of at least `2^min_stack` entries.
    pub(super) fn with_min(
        members: &[Member],
        params: &WhirParams,
        min_stack: usize,
    ) -> Result<Self> {
        Self::with_tail(members, params, min_stack, 0)
    }

    /// The plan with stacks of at least `2^min_stack` entries and at least `tail`
    /// entries after the boxes of each, which a masked commitment fills with
    /// randomness (M11). With a tail, the boxes are split at half the largest stack,
    /// so that a box and its tail fit in one: no stack exceeds `2^max_stack`, nor a
    /// masked sumcheck over it the rounds the end phase has masks for.
    pub(super) fn with_tail(
        members: &[Member],
        params: &WhirParams,
        min_stack: usize,
        tail: usize,
    ) -> Result<Self> {
        let (folding, max_stack) = (params.folding, params.max_stack);
        let largest = if tail == 0 {
            max_stack
        } else if tail <= 1 << (max_stack - 1) {
            max_stack - 1
        } else {
            return Err(PcsError::Commit(format!(
                "a tail of {tail} entries in stacks of 2^{max_stack}"
            )));
        };
        let mut slots = Vec::new();
        let mut parts: Vec<(Vec<usize>, usize)> = Vec::new();
        let mut cells = 0usize;
        for (j, m) in members.iter().enumerate() {
            for b in boxes(m, largest) {
                let arity = b.free.len();
                if parts.is_empty() || cells + (1 << arity) + tail > 1 << max_stack {
                    parts.push((Vec::new(), 0));
                    cells = 0;
                }
                cells += 1 << arity;
                parts.last_mut().unwrap().0.push(slots.len());
                slots.push(Slot {
                    member: j,
                    b,
                    arity,
                    part: parts.len() - 1,
                    selector: 0,
                });
            }
        }
        if slots.is_empty() {
            return Err(PcsError::Commit("a commitment to no real position".into()));
        }
        for (tables, nv) in &mut parts {
            let mut order = tables.clone();
            order.sort_by_key(|&t| std::cmp::Reverse(slots[t].arity));
            let total: usize = order.iter().map(|&t| 1usize << slots[t].arity).sum();
            *nv = log2_ceil(total + tail).max(min_stack).max(folding);
            if *nv > max_stack {
                return Err(PcsError::Commit(format!(
                    "a stack of 2^{nv} entries for stacks of 2^{max_stack}"
                )));
            }
            let mut offset = 0;
            for t in order {
                slots[t].selector = offset >> slots[t].arity;
                offset += 1 << slots[t].arity;
            }
        }
        Ok(Self { slots, parts })
    }

    /// The entries the boxes of stack `part` fill, from the first: its tail follows.
    pub(super) fn used(&self, part: usize) -> usize {
        self.parts[part]
            .0
            .iter()
            .map(|&t| 1usize << self.slots[t].arity)
            .sum()
    }

    /// The plan as the masked proofs see it (M11), its physical stacks rotated by
    /// `rotate` variables.
    pub(super) fn stacks(&self, rotate: usize) -> Stacks {
        Stacks {
            parts: self.parts.iter().map(|p| p.1).collect(),
            slots: self
                .slots
                .iter()
                .map(|s| StackSlot {
                    member: s.member,
                    part: s.part,
                    offset: s.selector << s.arity,
                    arity: s.arity,
                    fixed: s.b.fixed.clone(),
                    free: s.b.free.clone(),
                })
                .collect(),
            rotate,
        }
    }

    /// The point of the stack of a slot for a claim: the selector of the slot, then
    /// the free variables of its box.
    fn point(&self, slot: usize, claim: &Claim<EF>) -> Vec<EF> {
        let s = &self.slots[slot];
        let nv = self.parts[s.part].1;
        let high = nv - s.arity;
        let mut p: Vec<EF> = (0..high)
            .map(|j| EF::from_bool(s.selector >> (high - 1 - j) & 1 == 1))
            .collect();
        p.extend(s.b.free.iter().map(|&v| claim.point[v]));
        p
    }

    /// The stack of a part, every box at its slice.
    pub(super) fn stack(&self, part: usize, tensors: &[&Tensor<F>]) -> Vec<F> {
        let (slots, nv) = &self.parts[part];
        let mut out = vec![F::ZERO; 1 << nv];
        for &t in slots {
            let s = &self.slots[t];
            let tensor = tensors[s.member];
            let values = box_values(tensor.layout(), &s.b, tensor.evals());
            out[s.selector << s.arity..(s.selector + 1) << s.arity].copy_from_slice(&values);
        }
        out
    }

    /// The slot and the claim of every value of the stacks with a claim, stack by
    /// stack, claim by claim, box by box, for the claims on members `claims`.
    fn order(&self, claims: &[usize]) -> Vec<(usize, Vec<(usize, usize)>)> {
        let mut by_member: Vec<Vec<usize>> =
            vec![Vec::new(); claims.iter().max().map_or(0, |m| m + 1)];
        for (t, s) in self.slots.iter().enumerate() {
            if s.member < by_member.len() {
                by_member[s.member].push(t);
            }
        }
        let mut out: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for part in 0..self.parts.len() {
            let mut entries = Vec::new();
            for (c, &m) in claims.iter().enumerate() {
                for &t in &by_member[m] {
                    if self.slots[t].part == part {
                        entries.push((t, c));
                    }
                }
            }
            if !entries.is_empty() {
                out.push((part, entries));
            }
        }
        out
    }
}

/// `eq_B(r)`, the equality of the fixed bits of a box with the claim's point.
fn eq_fixed(b: &SubBox, point: &[EF]) -> EF {
    b.fixed
        .iter()
        .map(|&(v, bit)| if bit { point[v] } else { EF::ONE - point[v] })
        .product()
}

/// What the prover keeps: the stacks and WHIR's data of each.
#[derive(Clone)]
pub struct WhirData {
    parts: Vec<(Tensor<F>, StackData)>,
}

type StackData = WhirProverData<F, EF, Mmcs, Stack>;

/// The roots of the stacks of a group.
pub type WhirCommitment = Vec<MerkleCap<F, [F; 4]>>;

/// The opening of the claims on a group in one stack: the value of every box of
/// every claim, the batching of their claims on the stack into one, and the WHIR
/// proof of that one.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct StackOpening {
    pub values: Vec<EF>,
    pub batch: BatchProof<F, EF>,
    pub whir: PcsProof<F, EF, Mmcs>,
}

/// The openings of the stacks with a claim, in order.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct WhirOpening(pub Vec<StackOpening>);

impl std::fmt::Debug for WhirOpening {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WhirOpening({} stacks)", self.0.len())
    }
}

/// The protocol of one claim on a stack of `2^nv`.
fn one_claim(nv: usize) -> OpeningProtocol {
    OpeningProtocol::new(vec![TableSpec::new(
        TableShape::new(nv, 1),
        vec![OpeningBatch::new(vec![0], vec![])],
    )])
}

const STACK: &str = "whir stack";

impl Pcs<F, EF> for WhirPcs {
    type Commitment = WhirCommitment;
    type ProverData = Arc<WhirData>;
    type Opening = WhirOpening;

    fn name(&self) -> &'static str {
        "whir"
    }

    fn describe(&self) -> String {
        self.params.describe()
    }

    fn recomputable(&self) -> Option<Self> {
        Some(self.clone())
    }

    fn commit(&self, members: &[(&Tensor<F>, bool)]) -> Result<(WhirCommitment, Arc<WhirData>)> {
        let ms: Vec<Member> = members
            .iter()
            .map(|(t, z)| Member::new(t.layout().clone(), *z))
            .collect();
        let tensors: Vec<&Tensor<F>> = members.iter().map(|(t, _)| *t).collect();
        let plan = Plan::new(&ms, &self.params)?;
        let mut roots = Vec::with_capacity(plan.parts.len());
        let mut parts = Vec::with_capacity(plan.parts.len());
        for (part, &(_, nv)) in plan.parts.iter().enumerate() {
            let t0 = std::time::Instant::now();
            let stack = plan.stack(part, &tensors);
            let table = Table::new(RowMajorMatrix::new(stack.clone(), stack.len()));
            let witness = <Stack as p3_sumcheck::layout::Layout<F, EF>>::new_witness(
                vec![table],
                self.params.folding,
            );
            let pcs = self.prover::<ProofTranscript>(nv)?;
            // WHIR's commit binds the root and nothing else; the graph binds it with
            // `observe`, so that this transcript is discarded.
            let mut unused = self.transcript(b"whir commit");
            let (c, data) =
                MultilinearPcs::<EF, ProofTranscript>::commit(&pcs, witness, &mut unused)
                    .map_err(|e| PcsError::Commit(format!("{e:?}")))?;
            roots.push(c);
            let layout =
                Layout::new(&[("stack", 1 << nv)]).map_err(|e| PcsError::Commit(e.to_string()))?;
            let stack = Tensor::new(layout, stack).map_err(|e| PcsError::Commit(e.to_string()))?;
            parts.push((stack, data));
            crate::profile!(
                "whir-commit-stack members={} part={part} nv={nv} s={:.6}",
                ms.len(),
                t0.elapsed().as_secs_f64()
            );
        }
        Ok((roots, Arc::new(WhirData { parts })))
    }

    fn observe<T: Transcript<F, EF>>(&self, commitment: &WhirCommitment, t: &mut T) {
        t.observe_base(F::from_u64(commitment.len() as u64));
        for c in commitment {
            p3_sumcheck::layout::observe_commitment::<F, _, _>(t, c.clone());
        }
    }

    fn open<T: Transcript<F, EF>>(
        &self,
        data: &Arc<WhirData>,
        members: &[Member],
        claims: &[Opened<'_, F, EF>],
        t: &mut T,
    ) -> Result<WhirOpening> {
        let plan = Plan::new(members, &self.params)?;
        let stacks: Vec<&Tensor<F>> = data.parts.iter().map(|(s, _)| s).collect();
        let opened = open_stacks(&plan, &stacks, claims, t, |part, nv, claim, t| {
            self.prover::<T>(nv)?
                .open_at(
                    data.parts[part].1.clone(),
                    &one_claim(nv),
                    &[Point::new(claim.point.clone())],
                    t,
                )
                .map_err(|e| PcsError::Commit(format!("{e:?}")))
        })?;
        Ok(WhirOpening(
            opened
                .into_iter()
                .map(|(values, batch, whir)| StackOpening {
                    values,
                    batch,
                    whir,
                })
                .collect(),
        ))
    }

    fn verify<T: Transcript<F, EF>>(
        &self,
        members: &[Member],
        commitment: &WhirCommitment,
        claims: &[(usize, &Claim<EF>)],
        opening: &WhirOpening,
        t: &mut T,
    ) -> Result<()> {
        let plan = Plan::new(members, &self.params)?;
        let stacks: Vec<(&[EF], &BatchProof<F, EF>)> = opening
            .0
            .iter()
            .map(|o| (&o.values[..], &o.batch))
            .collect();
        verify_stacks(
            &plan,
            members,
            commitment,
            claims,
            &stacks,
            t,
            |k, part, nv, claim, t| {
                let evals = self
                    .prover::<T>(nv)?
                    .verify_at(
                        &commitment[part],
                        &opening.0[k].whir,
                        &one_claim(nv),
                        &[Point::new(claim.point.clone())],
                        t,
                    )
                    .map_err(|e| PcsError::Rejected(format!("WHIR: {e:?}")))?;
                if evals.len() != 1 || evals[0].current() != [claim.value] {
                    return Err(PcsError::Rejected(
                        "WHIR: the stack's value is not the batched claim".into(),
                    ));
                }
                Ok(())
            },
        )
    }

    fn commitment_bytes(&self, commitment: &WhirCommitment) -> usize {
        32 * commitment.len()
    }

    fn opening_bytes(&self, opening: &WhirOpening) -> usize {
        super::size::encoded_len(opening)
    }
}

/// A table of `2^n` entries as a multilinear polynomial at a point of `n`
/// coordinates, as `Tensor::eval` computes it, without a copy of the table.
fn eval_slice(evals: &[F], point: &[EF]) -> EF {
    let n = point.len();
    debug_assert_eq!(evals.len(), 1 << n);
    let top = n / 2;
    let partial = restrict_vars(evals, n, 0..top, &point[..top]);
    restrict_vars(&partial, n - top, 0..n - top, &point[top..])[0]
}

/// One stack's opening: its boxes' values, their batching and the opening of the
/// stack at the batched claim.
pub(super) type StackOpened<W> = (Vec<EF>, BatchProof<F, EF>, W);

/// The prover's side of an opening, either WHIR's: the value of every box of every
/// claim on each stack with a claim, bound in the transcript, their batching into one
/// claim on the stack, and `finish`'s opening of the stack at that claim, stack by
/// stack.
pub(super) fn open_stacks<T, W>(
    plan: &Plan,
    stacks: &[&Tensor<F>],
    claims: &[Opened<'_, F, EF>],
    t: &mut T,
    mut finish: impl FnMut(usize, usize, &Claim<EF>, &mut T) -> Result<W>,
) -> Result<Vec<StackOpened<W>>>
where
    T: Transcript<F, EF>,
{
    if plan.parts.len() != stacks.len()
        || plan
            .parts
            .iter()
            .zip(stacks)
            .any(|(a, b)| a.1 != b.num_variables())
    {
        return Err(PcsError::Commit("the members of another commitment".into()));
    }
    let on: Vec<usize> = claims.iter().map(|c| c.member).collect();
    let mut out = Vec::new();
    for (part, entries) in plan.order(&on) {
        let t0 = std::time::Instant::now();
        let stack = stacks[part];
        // The box's value: the stack on its slice, at its free variables. The boxes
        // are evaluated side by side, each on its slice of the stack in place.
        let points: Vec<Vec<EF>> = entries
            .iter()
            .map(|&(slot, c)| plan.point(slot, claims[c].claim))
            .collect();
        let values: Vec<EF> = entries
            .par_iter()
            .zip(points.par_iter())
            .map(|(&(slot, _), point)| {
                let s = &plan.slots[slot];
                let slice = &stack.evals()[s.selector << s.arity..(s.selector + 1) << s.arity];
                eval_slice(slice, &point[point.len() - s.arity..])
            })
            .collect();
        let on_stack: Vec<Claim<EF>> = points
            .into_iter()
            .zip(&values)
            .map(|(point, &v)| Claim::new(STACK, point, v))
            .collect();
        t.observe_exts(&values);
        let t1 = std::time::Instant::now();
        let (batch, claim) = crate::sumcheck::batch::prove::<F, EF, T>(stack, STACK, &on_stack, t)
            .map_err(|e| PcsError::Commit(e.to_string()))?;
        let t2 = std::time::Instant::now();
        let w = finish(part, stack.num_variables(), &claim, t)?;
        crate::profile!(
            "whir-open-stack part={part} nv={} claims={} values_s={:.6} batch_s={:.6} whir_s={:.6}",
            stack.num_variables(),
            entries.len(),
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            t2.elapsed().as_secs_f64()
        );
        out.push((values, batch, w));
    }
    Ok(out)
}

/// The verifier's side of `open_stacks`: every claim is the sum of its boxes'
/// values, and on each stack with a claim the values batch to one claim, which
/// `check` accepts with the `k`-th stack's opening of the stack `part`.
pub(super) fn verify_stacks<T: Transcript<F, EF>>(
    plan: &Plan,
    members: &[Member],
    commitment: &WhirCommitment,
    claims: &[(usize, &Claim<EF>)],
    opening: &[(&[EF], &BatchProof<F, EF>)],
    t: &mut T,
    mut check: impl FnMut(usize, usize, usize, &Claim<EF>, &mut T) -> Result<()>,
) -> Result<()> {
    if commitment.len() != plan.parts.len() {
        return Err(PcsError::Rejected(format!(
            "{} roots for {} stacks",
            commitment.len(),
            plan.parts.len()
        )));
    }
    for &(m, claim) in claims {
        if m >= members.len() || claim.point.len() != members[m].layout.num_variables() {
            return Err(PcsError::Rejected(format!(
                "{}: a claim on no member of its point",
                claim.tensor
            )));
        }
    }
    let on: Vec<usize> = claims.iter().map(|&(m, _)| m).collect();
    let order = plan.order(&on);
    if opening.len() != order.len() {
        return Err(PcsError::Rejected(format!(
            "{} openings for {} stacks with claims",
            opening.len(),
            order.len()
        )));
    }
    // Every claim is the sum over the boxes of its member of the box's value,
    // weighted by the equality of the box's fixed bits; a member of no real
    // position has no box, and its claims must be zero.
    let mut sums = vec![EF::ZERO; claims.len()];
    for ((_, entries), (values, _)) in order.iter().zip(opening) {
        if values.len() != entries.len() {
            return Err(PcsError::Rejected(
                "the openings are not one value per box and claim".into(),
            ));
        }
        for (&(slot, c), &v) in entries.iter().zip(values.iter()) {
            sums[c] += eq_fixed(&plan.slots[slot].b, &claims[c].1.point) * v;
        }
    }
    for (s, &(_, claim)) in sums.iter().zip(claims) {
        if *s != claim.value {
            return Err(PcsError::Rejected(format!(
                "{}: the claim is not the committed polynomial at its point",
                claim.tensor
            )));
        }
    }
    // Each stack: the values are the stack at the boxes' points, batched into one
    // claim, which `check` opens.
    for (k, ((part, entries), (values, batch))) in order.iter().zip(opening).enumerate() {
        let nv = plan.parts[*part].1;
        let on_stack: Vec<Claim<EF>> = entries
            .iter()
            .zip(values.iter())
            .map(|(&(slot, c), &v)| Claim::new(STACK, plan.point(slot, claims[c].1), v))
            .collect();
        t.observe_exts(values);
        let claim = crate::sumcheck::batch::verify::<F, EF, T>(nv, STACK, &on_stack, batch, t)
            .map_err(|e| PcsError::Rejected(format!("the batch of a stack: {e}")))?;
        check(k, *part, nv, &claim, t)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use p3_field::BasedVectorSpace;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::sumcheck::new_transcript;

    fn rand_ext(rng: &mut SmallRng) -> EF {
        EF::from_basis_coefficients_fn(|_| rng.random::<F>())
    }

    fn rand_tensor(rng: &mut SmallRng, axes: &[(&str, usize)], zero_padded: bool) -> Tensor<F> {
        let layout = Layout::new(axes).unwrap();
        let mask = layout.mask_table::<F>();
        let values = mask
            .iter()
            .map(|m| {
                if zero_padded && m.is_zero() {
                    F::ZERO
                } else {
                    rng.random::<F>()
                }
            })
            .collect();
        Tensor::new(layout, values).unwrap()
    }

    /// A group of five members: padded on several axes, one of a single real entry,
    /// one which may be nonzero on its padding, one of no claim, and two claims on
    /// one member.
    fn group(rng: &mut SmallRng) -> (Vec<Tensor<F>>, Vec<bool>) {
        let specs: [(&[(&str, usize)], bool); 5] = [
            (&[("t", 40), ("e", 192)], true),
            (&[("h", 6), ("r", 5), ("d", 3)], true),
            (&[("x", 1)], true),
            (&[("t", 3), ("e", 10)], false),
            (&[("k", 700)], true),
        ];
        let tensors = specs.iter().map(|(a, z)| rand_tensor(rng, a, *z)).collect();
        (tensors, specs.iter().map(|s| s.1).collect())
    }

    fn claims_on(rng: &mut SmallRng, tensors: &[Tensor<F>]) -> Vec<(usize, Claim<EF>)> {
        [0usize, 1, 2, 3, 1]
            .iter()
            .map(|&j| {
                let p: Vec<EF> = (0..tensors[j].num_variables())
                    .map(|_| rand_ext(rng))
                    .collect();
                let v = tensors[j].eval(&p);
                (j, Claim::new(&format!("m{j}"), p, v))
            })
            .collect()
    }

    /// The configurations of the stacks we commit exist, their composed bounds are
    /// above 95 bits and unique decoding leaves one candidate; the Johnson bound
    /// leaves about 20 and needs more grinding beyond 2^22.
    #[test]
    fn security_at_sizes() {
        let pcs = WhirPcs::default();
        for nv in [10, 14, 18, 22, 24] {
            for claims in [1, 1000, 100_000] {
                let (bits, candidates) = pcs.security(nv, claims).unwrap();
                println!("2^{nv}, {claims} claims: {bits:.2} bits, 2^{candidates:.2} candidates");
                assert!(bits > 95.0);
            }
        }
        // The Johnson bound leaves a list and needs more grinding beyond 2^22.
        let johnson = WhirPcs::new(WhirParams {
            assumption: SecurityAssumption::JohnsonBound,
            ..WhirParams::default()
        });
        assert!(johnson.security(22, 1).unwrap().1 > 4.0);
        assert!(johnson.security(24, 1).is_err());
    }

    /// The price of a higher target per error term under unique decoding (M8): the
    /// composed bound at 2^20 and 2^24, and one opening of a stack of 2^20, its time,
    /// its verifier and its size, at 100, 110 and 120 bits.
    #[test]
    #[ignore]
    fn security_cost() {
        let mut rng = SmallRng::seed_from_u64(2);
        let t = rand_tensor(&mut rng, &[("x", 1 << 20)], true);
        let m = [Member::new(t.layout().clone(), true)];
        for level in [100, 110, 120] {
            let pcs = WhirPcs::new(WhirParams {
                security_level: level,
                ..WhirParams::default()
            });
            let (c, data) = pcs.commit(&[(&t, true)]).unwrap();
            let p: Vec<EF> = (0..20).map(|_| rand_ext(&mut rng)).collect();
            let claim = Claim::new("x", p.clone(), t.eval(&p));
            let opened = [Opened {
                member: 0,
                claim: &claim,
                tensor: &t,
            }];
            let t0 = std::time::Instant::now();
            let o = pcs
                .open(&data, &m, &opened, &mut new_transcript(b"s"))
                .unwrap();
            let open = t0.elapsed();
            let t0 = std::time::Instant::now();
            pcs.verify(&m, &c, &[(0, &claim)], &o, &mut new_transcript(b"s"))
                .unwrap();
            println!(
                "{level} bits per term: 2^20 composed {:?}, 2^24 composed {:?}; open {open:?} verify {:?} {} B",
                pcs.security(20, 1),
                pcs.security(24, 1),
                t0.elapsed(),
                pcs.opening_bytes(&o)
            );
        }
    }

    /// The step of the rates: the composed bound, and one opening of a stack of 2^22
    /// at 8 claims, its time, its verifier and its size, three times each.
    #[test]
    #[ignore]
    fn rate_step_cost() {
        let mut rng = SmallRng::seed_from_u64(3);
        let nv = 22;
        let t = rand_tensor(&mut rng, &[("b", 8), ("x", 1 << (nv - 3))], true);
        let m = [Member::new(t.layout().clone(), true)];
        for (folding, step) in [(4, 3), (4, 2), (4, 1), (5, 4), (5, 2), (6, 5), (6, 2)] {
            let pcs = WhirPcs::new(WhirParams {
                folding,
                rate_step: step,
                ..WhirParams::default()
            });
            let t0 = std::time::Instant::now();
            let (c, data) = pcs.commit(&[(&t, true)]).unwrap();
            let commit = t0.elapsed();
            let claims: Vec<Claim<EF>> = (0..8)
                .map(|_| {
                    let p: Vec<EF> = (0..nv).map(|_| rand_ext(&mut rng)).collect();
                    Claim::new("x", p.clone(), t.eval(&p))
                })
                .collect();
            let opened: Vec<Opened<'_, F, EF>> = claims
                .iter()
                .map(|claim| Opened {
                    member: 0,
                    claim,
                    tensor: &t,
                })
                .collect();
            let on: Vec<(usize, &Claim<EF>)> = claims.iter().map(|c| (0, c)).collect();
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                let o = pcs
                    .open(&data, &m, &opened, &mut new_transcript(b"r"))
                    .unwrap();
                let open = t0.elapsed();
                let t0 = std::time::Instant::now();
                pcs.verify(&m, &c, &on, &o, &mut new_transcript(b"r"))
                    .unwrap();
                println!(
                    "folding {folding} step {step}: composed 2^22 {:?} 2^24 {:?}; commit {commit:?} open {open:?} verify {:?} {} B",
                    pcs.security(22, 1),
                    pcs.security(24, 1),
                    t0.elapsed(),
                    pcs.opening_bytes(&o)
                );
            }
        }
    }

    /// The cost of an opening against the number of tables of a stack of 2^20, and
    /// the security and the cost of the other regimes.
    #[test]
    #[ignore]
    fn tables_cost() {
        for (assumption, pow) in [
            (SecurityAssumption::UniqueDecoding, 16),
            (SecurityAssumption::CapacityBound, 16),
            (SecurityAssumption::CapacityBound, 20),
        ] {
            let pcs = WhirPcs::new(WhirParams {
                assumption,
                pow_bits: pow,
                ..WhirParams::default()
            });
            for nv in [14, 18, 22, 31] {
                for claims in [1, 1000] {
                    println!(
                        "{assumption:?} pow {pow} 2^{nv}, {claims} claims: {:?}",
                        pcs.security(nv, claims)
                    );
                }
            }
        }
        let mut rng = SmallRng::seed_from_u64(1);
        for assumption in [
            SecurityAssumption::UniqueDecoding,
            SecurityAssumption::JohnsonBound,
        ] {
            let pcs = WhirPcs::new(WhirParams {
                assumption,
                ..WhirParams::default()
            });
            let t = rand_tensor(&mut rng, &[("x", 1 << 20)], true);
            let m = [Member::new(t.layout().clone(), true)];
            let (c, data) = pcs.commit(&[(&t, true)]).unwrap();
            let p: Vec<EF> = (0..20).map(|_| rand_ext(&mut rng)).collect();
            let claim = Claim::new("x", p.clone(), t.eval(&p));
            let t0 = std::time::Instant::now();
            let o = pcs
                .open(
                    &data,
                    &m,
                    &[Opened {
                        member: 0,
                        claim: &claim,
                        tensor: &t,
                    }],
                    &mut new_transcript(b"u"),
                )
                .unwrap();
            let open = t0.elapsed();
            let t0 = std::time::Instant::now();
            pcs.verify(&m, &c, &[(0, &claim)], &o, &mut new_transcript(b"u"))
                .unwrap();
            println!(
                "{assumption:?} 2^20: open {open:?} verify {:?} {} B",
                t0.elapsed(),
                pcs.opening_bytes(&o)
            );
        }
        let pcs = WhirPcs::default();
        for k in [20usize, 16, 12, 10, 8] {
            let tensors: Vec<Tensor<F>> = (0..1usize << (20 - k))
                .map(|_| rand_tensor(&mut rng, &[("x", 1 << k)], true))
                .collect();
            let refs: Vec<(&Tensor<F>, bool)> = tensors.iter().map(|t| (t, true)).collect();
            let members: Vec<Member> = tensors
                .iter()
                .map(|t| Member::new(t.layout().clone(), true))
                .collect();
            let t0 = std::time::Instant::now();
            let (c, data) = pcs.commit(&refs).unwrap();
            let commit = t0.elapsed();
            let claims: Vec<Claim<EF>> = tensors
                .iter()
                .map(|t| {
                    let p: Vec<EF> = (0..k).map(|_| rand_ext(&mut rng)).collect();
                    Claim::new("x", p.clone(), t.eval(&p))
                })
                .collect();
            let opened: Vec<Opened<'_, F, EF>> = claims
                .iter()
                .enumerate()
                .map(|(j, cl)| Opened {
                    member: j,
                    claim: cl,
                    tensor: &tensors[j],
                })
                .collect();
            let t0 = std::time::Instant::now();
            let opening = pcs
                .open(&data, &members, &opened, &mut new_transcript(b"c"))
                .unwrap();
            let open = t0.elapsed();
            let refs_c: Vec<(usize, &Claim<EF>)> = claims.iter().enumerate().collect();
            let t0 = std::time::Instant::now();
            pcs.verify(&members, &c, &refs_c, &opening, &mut new_transcript(b"c"))
                .unwrap();
            let verify = t0.elapsed();
            println!(
                "{} tables of 2^{k}: commit {commit:?} open {open:?} verify {verify:?} {} B",
                tensors.len(),
                pcs.opening_bytes(&opening)
            );
        }
    }

    /// The boxes of a member tile its real positions: the sum over the boxes of
    /// `eq_B(r) · T_B(r_B)` is the padded tensor at `r`.
    #[test]
    fn boxes_tile_the_real_positions() {
        let mut rng = SmallRng::seed_from_u64(3);
        for axes in [
            &[("t", 40), ("e", 192)][..],
            &[("h", 6), ("r", 5), ("d", 3)],
            &[("x", 1)],
            &[("a", 7), ("b", 1), ("c", 12)],
        ] {
            let t = rand_tensor(&mut rng, axes, true);
            let member = Member::new(t.layout().clone(), true);
            let bs = boxes(&member, MAX_STACK);
            let real: usize = t.layout().real_sizes().iter().product();
            assert_eq!(
                bs.iter().map(|b| 1usize << b.free.len()).sum::<usize>(),
                real
            );
            let p: Vec<EF> = (0..t.num_variables()).map(|_| rand_ext(&mut rng)).collect();
            let sum: EF = bs
                .iter()
                .map(|b| {
                    let values = box_values(t.layout(), b, t.evals());
                    let local: Vec<EF> = b.free.iter().map(|&v| p[v]).collect();
                    let tb =
                        Tensor::new(Layout::new(&[("x", values.len())]).unwrap(), values).unwrap();
                    eq_fixed(b, &p) * tb.eval(&local)
                })
                .sum();
            assert_eq!(sum, t.eval(&p), "{axes:?}");
        }
    }

    /// Commit, open and verify the group; reject a wrong value, a wrong point, a
    /// changed message of the proof, the proof on another transcript, and the
    /// members of another commitment.
    #[test]
    fn open_and_reject() {
        let mut rng = SmallRng::seed_from_u64(9);
        let (tensors, flags) = group(&mut rng);
        let pcs = WhirPcs::default();
        let refs: Vec<(&Tensor<F>, bool)> =
            tensors.iter().zip(&flags).map(|(t, &z)| (t, z)).collect();
        let (c, data) = pcs.commit(&refs).unwrap();
        let members: Vec<Member> = refs
            .iter()
            .map(|(t, z)| Member::new(t.layout().clone(), *z))
            .collect();
        let claims = claims_on(&mut rng, &tensors);
        let opened: Vec<Opened<'_, F, EF>> = claims
            .iter()
            .map(|(j, cl)| Opened {
                member: *j,
                claim: cl,
                tensor: &tensors[*j],
            })
            .collect();
        let start = |label: &[u8]| {
            let mut t = new_transcript(label);
            Pcs::<F, EF>::observe(&pcs, &c, &mut t);
            t
        };
        let opening = pcs
            .open(&data, &members, &opened, &mut start(b"whir"))
            .unwrap();
        let refs_c: Vec<(usize, &Claim<EF>)> = claims.iter().map(|(j, cl)| (*j, cl)).collect();
        let verdict = |claims: &[(usize, &Claim<EF>)], opening: &WhirOpening, label: &[u8]| {
            pcs.verify(&members, &c, claims, opening, &mut start(label))
        };
        verdict(&refs_c, &opening, b"whir").unwrap();

        // A wrong value.
        let wrong = Claim::new("m1", claims[1].1.point.clone(), claims[1].1.value + EF::ONE);
        let mut bad = refs_c.clone();
        bad[1] = (1, &wrong);
        let ours = |r: Result<()>| matches!(r, Err(PcsError::Rejected(m)) if m.contains("not the committed"));
        let whir = |r: Result<()>| matches!(r, Err(PcsError::Rejected(m)) if m.starts_with("WHIR"));
        assert!(ours(verdict(&bad, &opening, b"whir")));
        // A wrong point with the opened value: a free coordinate of the boxes moves
        // their points on the stack, which the batch rejects, a fixed one their
        // weights, which the sum rejects.
        let batch = |r: Result<()>| matches!(r, Err(PcsError::Rejected(m)) if m.contains("batch"));
        for (k, check) in [(3, &batch as &dyn Fn(Result<()>) -> bool), (0, &ours)] {
            let mut moved = claims[0].1.clone();
            moved.point[k] += EF::ONE;
            let mut bad = refs_c.clone();
            bad[0] = (0, &moved);
            assert!(check(verdict(&bad, &opening, b"whir")), "coordinate {k}");
        }
        // An opened value of a box changed, and the claim moved with it: the sum
        // holds, the batch of the stack's claims does not.
        let mut changed = opening.clone();
        changed.0[0].values[0] += EF::ONE;
        let plan = Plan::new(&members, &WhirParams::default()).unwrap();
        let (slot, c0) = plan.order(&[0, 1, 2, 3, 1])[0].1[0];
        let shifted = Claim::new(
            &claims[c0].1.tensor,
            claims[c0].1.point.clone(),
            claims[c0].1.value + eq_fixed(&plan.slots[slot].b, &claims[c0].1.point),
        );
        let mut bad = refs_c.clone();
        bad[c0] = (claims[c0].0, &shifted);
        assert!(batch(verdict(&bad, &changed, b"whir")));
        // A message of the WHIR proof changed: its last grinding witness.
        let mut changed = opening.clone();
        changed.0[0].whir.whir.final_pow_witness += F::ONE;
        assert!(whir(verdict(&refs_c, &changed, b"whir")));
        // The proof on another transcript, i.e. of another statement: the batch's
        // challenges move.
        assert!(batch(verdict(&refs_c, &opening, b"other")));
        // The members of another commitment.
        let mut other = members.clone();
        other.swap(0, 4);
        assert!(
            pcs.verify(&other, &c, &refs_c, &opening, &mut start(b"whir"))
                .is_err()
        );
    }

    /// A group larger than one stack, with a box larger than a stack: under stacks
    /// of 2^10, the members split into several commitments and the boxes along their
    /// leading free variables, and the claims open and verify.
    #[test]
    fn split_stacks() {
        let mut rng = SmallRng::seed_from_u64(13);
        let params = WhirParams {
            max_stack: 10,
            ..WhirParams::default()
        };
        let pcs = WhirPcs::new(params.clone());
        let tensors = [
            rand_tensor(&mut rng, &[("t", 40), ("e", 96)], true),
            rand_tensor(&mut rng, &[("k", 3000)], true),
            rand_tensor(&mut rng, &[("x", 20)], false),
        ];
        let refs: Vec<(&Tensor<F>, bool)> = tensors.iter().zip([true, true, false]).collect();
        let members: Vec<Member> = refs
            .iter()
            .map(|(t, z)| Member::new(t.layout().clone(), *z))
            .collect();
        let plan = Plan::new(&members, &params).unwrap();
        assert!(plan.parts.len() > 3);
        assert!(plan.slots.iter().all(|s| s.b.free.len() <= 10));
        let (c, data) = pcs.commit(&refs).unwrap();
        assert_eq!(c.len(), plan.parts.len());
        let claims: Vec<(usize, Claim<EF>)> = [0usize, 1, 2, 0]
            .iter()
            .map(|&j| {
                let p: Vec<EF> = (0..tensors[j].num_variables())
                    .map(|_| rand_ext(&mut rng))
                    .collect();
                (j, Claim::new("x", p.clone(), tensors[j].eval(&p)))
            })
            .collect();
        let opened: Vec<Opened<'_, F, EF>> = claims
            .iter()
            .map(|(j, cl)| Opened {
                member: *j,
                claim: cl,
                tensor: &tensors[*j],
            })
            .collect();
        let opening = pcs
            .open(&data, &members, &opened, &mut new_transcript(b"s"))
            .unwrap();
        let refs_c: Vec<(usize, &Claim<EF>)> = claims.iter().map(|(j, cl)| (*j, cl)).collect();
        pcs.verify(&members, &c, &refs_c, &opening, &mut new_transcript(b"s"))
            .unwrap();
        // One stack's opening dropped, and one value of a stack dropped.
        let mut short = opening.clone();
        short.0.pop();
        let r = pcs.verify(&members, &c, &refs_c, &short, &mut new_transcript(b"s"));
        assert!(matches!(r, Err(PcsError::Rejected(m)) if m.contains("openings for")));
        let mut short = opening.clone();
        short.0[0].values.pop();
        let r = pcs.verify(&members, &c, &refs_c, &short, &mut new_transcript(b"s"));
        assert!(matches!(r, Err(PcsError::Rejected(m)) if m.contains("one value per box")));
        // A claim on the second member only opens its stacks.
        let one = [opened[1]];
        let opening = pcs
            .open(&data, &members, &one, &mut new_transcript(b"s"))
            .unwrap();
        assert!(opening.0.len() < plan.parts.len());
        pcs.verify(
            &members,
            &c,
            &refs_c[1..2],
            &opening,
            &mut new_transcript(b"s"),
        )
        .unwrap();
        // The roots of the stacks in another order.
        let wrong: WhirCommitment = c.iter().rev().cloned().collect();
        let r = pcs.verify(
            &members,
            &wrong,
            &refs_c[1..2],
            &opening,
            &mut new_transcript(b"s"),
        );
        assert!(matches!(r, Err(PcsError::Rejected(m)) if m.starts_with("WHIR")));
    }

    /// A prover which sends the values of another stack than the one it committed,
    /// and batches them: the claim, the values, their sum and the batch hold, and
    /// WHIR alone refuses, at the stack's value at the batched point.
    #[test]
    fn only_whir_binds_the_stack() {
        let mut rng = SmallRng::seed_from_u64(17);
        let t = rand_tensor(&mut rng, &[("k", 700)], true);
        let pcs = WhirPcs::default();
        let (c, data) = pcs.commit(&[(&t, true)]).unwrap();
        let members = [Member::new(t.layout().clone(), true)];
        // The largest box, [0, 512), is the first slice of the stack.
        let mut forged = (*data).clone();
        forged.parts[0].0.evals_mut()[0] += F::ONE;
        let mut other = t.clone();
        other.evals_mut()[0] += F::ONE;
        let p: Vec<EF> = (0..t.num_variables()).map(|_| rand_ext(&mut rng)).collect();
        let claim = Claim::new("x", p.clone(), other.eval(&p));
        let opened = [Opened {
            member: 0,
            claim: &claim,
            tensor: &other,
        }];
        let opening = pcs
            .open(
                &Arc::new(forged),
                &members,
                &opened,
                &mut new_transcript(b"w"),
            )
            .unwrap();
        let r = pcs.verify(
            &members,
            &c,
            &[(0, &claim)],
            &opening,
            &mut new_transcript(b"w"),
        );
        assert!(
            matches!(&r, Err(PcsError::Rejected(m)) if m.starts_with("WHIR")),
            "{r:?}"
        );
    }

    /// A member which must be zero on its padding is committed on its real positions
    /// only: a nonzero padded value is not committed, so that a claim which counts it
    /// is rejected, and the claim on the tensor without it is accepted.
    #[test]
    fn padding_is_not_committed() {
        let mut rng = SmallRng::seed_from_u64(5);
        let mut t = rand_tensor(&mut rng, &[("t", 5), ("e", 6)], true);
        let pad = t.layout().flat_index(&[0, 7]);
        let clean = t.clone();
        t.evals_mut()[pad] = F::ONE;
        let pcs = WhirPcs::default();
        let (c, data) = pcs.commit(&[(&t, true)]).unwrap();
        let members = [Member::new(t.layout().clone(), true)];
        let p: Vec<EF> = (0..t.num_variables()).map(|_| rand_ext(&mut rng)).collect();
        for (tensor, accepted) in [(&t, false), (&clean, true)] {
            let claim = Claim::new("x", p.clone(), tensor.eval(&p));
            let mut tp = new_transcript(b"pad");
            let opening = pcs
                .open(
                    &data,
                    &members,
                    &[Opened {
                        member: 0,
                        claim: &claim,
                        tensor,
                    }],
                    &mut tp,
                )
                .unwrap();
            let mut tv = new_transcript(b"pad");
            let r = pcs.verify(&members, &c, &[(0, &claim)], &opening, &mut tv);
            assert_eq!(r.is_ok(), accepted, "{r:?}");
            if !accepted {
                assert!(matches!(r, Err(PcsError::Rejected(m)) if m.contains("not the committed")));
            }
        }
    }

    /// A member of `2^24` entries with a tail (M11): its boxes are split at half the
    /// largest stack, so that no stack exceeds `2^24`, as the end phase's masks of
    /// `SPLIT_ROUNDS` rounds need; without a tail, it is one stack of `2^24`.
    #[test]
    fn tails_keep_stacks_at_most_the_largest() {
        let params = WhirParams::default();
        let member = Member::new(Layout::new(&[("x", 1 << 24)]).unwrap(), true);
        let plain = Plan::with_tail(std::slice::from_ref(&member), &params, MIN_STACK, 0).unwrap();
        assert_eq!(plain.parts.iter().map(|p| p.1).collect::<Vec<_>>(), [24]);
        for tail in [1, 256, 1 << 18, 1 << 23] {
            let plan =
                Plan::with_tail(std::slice::from_ref(&member), &params, MIN_STACK, tail).unwrap();
            assert!(plan.parts.iter().all(|p| p.1 <= MAX_STACK), "tail {tail}");
            for part in 0..plan.parts.len() {
                assert!(
                    plan.used(part) + tail <= 1 << plan.parts[part].1,
                    "tail {tail}"
                );
            }
            assert!(plan.parts.len() >= 2);
        }
        assert!(Plan::with_tail(&[member], &params, MIN_STACK, (1 << 23) + 1).is_err());
    }
}
