//! The WHIR commitment (plan, Section 3.5), over `p3-whir` with Goldilocks and its
//! quadratic extension.
//!
//! A group of tensors is committed as stacks of at most `2^24` entries, each one
//! multilinear polynomial, one Merkle tree under BLAKE2s-256 over its Reed-Solomon
//! encoding. Every box of a member is an aligned slice of its stack, so that a claim
//! on a box is a claim on the stack at a point with Boolean leading coordinates. The
//! claims on a stack are batched into one by the `batch` driver. The stacks of a
//! group of more than one take one size and share Merkle trees (`tree`), whose leaf at
//! a row chains the rows of its stacks there. The trees with a claim of every
//! commitment an opening reads are opened by one WHIR proof (`open_batch`), of the
//! stack at the batch's point when there is one stack with a claim, of a combination
//! of the stacks at one point otherwise, each stack embedded in the variables of the
//! largest, its own first and the others zero. A tensor which must be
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

use std::borrow::Cow;
use std::sync::Arc;

use p3_commit::{Mmcs as _, MultilinearPcs};
use p3_dft::Radix2DFTSmallBatch;
use p3_field::{Field, PrimeCharacteristicRing};
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_multilinear_util::point::Point;
use p3_sumcheck::layout::{PrefixProver, Table};
use p3_sumcheck::{OpeningBatch, OpeningProtocol, PrescribedPointPcs, TableShape, TableSpec};
use p3_symmetric::MerkleCap;
use p3_whir::{
    FoldingFactor, PcsProof, ProtocolParameters, SecurityAssumption, WhirConfig, WhirProof,
    WhirProver, WhirProverData,
};

use super::{CheckGroup, Member, OpenGroup, Opened, Pcs, PcsError, Result};
use crate::hash::{LeafHash, NodeHash};
use crate::poly::{EF, Evals, F, Layout, Tensor, log2_ceil, restrict_vars};
use crate::sumcheck::batch::BatchProof;
use crate::sumcheck::{Claim, ProofTranscript, Transcript};
use rayon::prelude::*;

mod tree;

type Packed = <F as Field>::Packing;
type Mmcs = MerkleTreeMmcs<Packed, Packed, LeafHash, NodeHash, 2, 4>;
type Dft = Radix2DFTSmallBatch<F>;
type Stack = PrefixProver<F, EF>;
type Prover<T> = WhirProver<EF, F, Dft, Mmcs, T, Stack>;
/// The root of a tree.
type Root = MerkleCap<F, [F; 4]>;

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
    /// code, at most `folding − 1`, at which the domain halves per round, the
    /// schedule of `p3-whir`. A smaller step shrinks the domains of the later rounds
    /// faster, for more queries on them: at 2, the default, the domain is divided
    /// by 4 per round, and the opening of a stack of 2^24 takes 0.6 of its time at
    /// step 3, for a smaller proof and the same bound (`docs/speed.md`, Section 5).
    pub rate_step: usize,
    /// The most stacks of one size one Merkle tree holds, whose leaf at a row chains
    /// the rows of its stacks there, and which one WHIR proof opens (`tree`): a tree
    /// of one stack is WHIR's own commitment.
    pub tree: usize,
    /// Whether the trees of an opening, over all the commitments it opens and of any
    /// sizes, are opened by one WHIR proof (`docs/whir.md`, "Commitments opened
    /// together"), rather than each tree by its own.
    pub batch: bool,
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
            rate_step: 2,
            tree: MAX_TREE,
            batch: true,
        }
    }
}

impl WhirParams {
    /// The protocol on a stack of `2^num_variables`.
    fn protocol(&self, num_variables: usize) -> ProtocolParameters {
        let folding_factor = FoldingFactor::Constant(self.folding);
        let rounds = folding_factor
            .compute_folding_schedule(num_variables)
            .map_or(0, |s| s.len().saturating_sub(1));
        let round_log_inv_rates = (1..=rounds)
            .map(|i| self.starting_log_inv_rate + self.rate_step * i)
            .collect();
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
        format!(
            "WHIR {} bits per term, {:?}, rate 2^-{} and 2^-{} more per round, folding 2^{}, {} bits of grinding, stacks of 2^{} in trees of at most {}, {}, hash {}",
            self.security_level,
            self.assumption,
            self.starting_log_inv_rate,
            self.rate_step,
            self.folding,
            self.pow_bits,
            self.max_stack,
            self.tree,
            if self.batch {
                "the trees of an opening opened together"
            } else {
                "each tree opened apart"
            },
            crate::hash::NAME,
        )
    }

    /// The Merkle commitment of the trees.
    fn mmcs(&self) -> Mmcs {
        Mmcs::new(LeafHash, NodeHash, 0)
    }
}

/// The WHIR commitment over Goldilocks.
#[derive(Clone)]
pub struct WhirPcs {
    pub params: WhirParams,
    mmcs: Mmcs,
    dft: Dft,
    /// The fewest entries of a commitment of `commit_lean` which keeps the root of
    /// each stack only, the opening encoding and committing the stack again from its
    /// members: the same root and the same proofs, for the time of a second
    /// commitment. `usize::MAX`, never, by default; the prover's choice, which no
    /// statement binds.
    pub recommit_min: usize,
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

/// The fewest entries of a commitment whose codeword and Merkle trees `recommit`
/// drops, 2^26: below, they take a few GB at most, and a second commitment costs a
/// larger share of the prover (19% of the one-time phase of TACO on cmc at N = 128,
/// against 2.5% of a block at N = 2048; `docs/memory.md`).
pub const RECOMMIT_MIN: usize = 1 << 26;

/// The most stacks of one tree by default, beyond any commitment we make: 2^16 stacks
/// of 2^24 entries are 2^40 entries.
pub const MAX_TREE: usize = 1 << 16;

/// The smallest stack WHIR is asked to commit, in variables.
const MIN_STACK: usize = 10;

impl WhirPcs {
    pub fn new(params: WhirParams) -> Self {
        Self {
            mmcs: params.mmcs(),
            params,
            dft: Dft::default(),
            recommit_min: usize::MAX,
        }
    }

    /// The same commitment, its prover data of `commit_lean` the roots alone on a
    /// commitment of at least `RECOMMIT_MIN` entries, when `recommit`.
    pub fn with_recommit(self, recommit: bool) -> Self {
        self.with_recommit_min(if recommit { RECOMMIT_MIN } else { usize::MAX })
    }

    /// The same commitment, its prover data of `commit_lean` the roots alone on a
    /// commitment of at least `min` entries.
    pub fn with_recommit_min(mut self, min: usize) -> Self {
        self.recommit_min = min;
        self
    }

    /// The root of the stack and WHIR's data of it, which holds its polynomial, its
    /// codeword and its Merkle tree. The stack is moved into WHIR's table.
    fn commit_stack(&self, nv: usize, stack: Vec<F>) -> Result<(MerkleCap<F, [F; 4]>, StackData)> {
        let witness = self.witness(stack);
        let pcs = self.prover::<ProofTranscript>(nv)?;
        // WHIR's commit binds the root and nothing else; the graph binds it with
        // `observe`, so that this transcript is discarded.
        let mut unused = self.transcript(b"whir commit");
        MultilinearPcs::<EF, ProofTranscript>::commit(&pcs, witness, &mut unused)
            .map_err(|e| PcsError::Commit(format!("{e:?}")))
    }

    /// The witness WHIR commits of a stack: one table, the stack moved into it.
    fn witness(&self, stack: Vec<F>) -> p3_sumcheck::layout::Witness<F> {
        let width = stack.len();
        let table = Table::new(RowMajorMatrix::new(stack, width));
        <Stack as p3_sumcheck::layout::Layout<F, EF>>::new_witness(vec![table], self.params.folding)
    }

    /// WHIR's layout of a stack, which holds its table and its polynomial: what its
    /// commitment makes of the stack, `Layout::from_witness` of the same witness.
    fn layout(&self, stack: Vec<F>) -> Stack {
        <Stack as p3_sumcheck::layout::Layout<F, EF>>::from_witness(self.witness(stack))
    }

    /// The commitment of `commit`, each stack kept when `keep_stack`, and of WHIR's
    /// data of it the Merkle tree and the codeword unless `keep` is `Keep::Root`, its
    /// layout when `Keep::All`. A tree of several stacks keeps the codewords and the
    /// tree over its leaves unless `Keep::Root`.
    fn commit_parts(
        &self,
        members: &[(&impl Evals<F>, bool)],
        keep_stack: bool,
        keep: Keep,
    ) -> Result<(WhirCommitment, Arc<WhirData>)> {
        let ms: Vec<Member> = members
            .iter()
            .map(|(t, z)| Member::new(t.layout().clone(), *z))
            .collect();
        let tensors: Vec<_> = members.iter().map(|(t, _)| *t).collect();
        let plan = Plan::new(&ms, &self.params)?;
        let mut roots = Vec::with_capacity(plan.trees.len());
        let mut trees = Vec::with_capacity(plan.trees.len());
        let as_tensor = |nv: usize, values: Vec<F>| -> Result<Tensor<F>> {
            let layout =
                Layout::new(&[("stack", 1 << nv)]).map_err(|e| PcsError::Commit(e.to_string()))?;
            Tensor::new(layout, values).map_err(|e| PcsError::Commit(e.to_string()))
        };
        for parts in &plan.trees {
            let t0 = std::time::Instant::now();
            let nv = plan.parts[parts.start].1;
            if parts.len() == 1 {
                let part = parts.start;
                let values = plan.stack(part, &tensors);
                let stack = if keep_stack {
                    Some(as_tensor(nv, values.clone())?)
                } else {
                    None
                };
                let (c, mut data) = self.commit_stack(nv, values)?;
                roots.push(c);
                let layout = keep == Keep::All;
                if !layout {
                    // The layout is two copies of the stack; the opening makes it again.
                    data.layout = self.layout(vec![F::ZERO; 1 << self.params.folding]);
                }
                trees.push(Tree::One(Part {
                    stack,
                    data: (keep != Keep::Root).then_some(data),
                    layout,
                }));
            } else {
                let (folding, rate) = (self.params.folding, self.params.starting_log_inv_rate);
                let mut leaves = tree::Leaves::new(1 << (nv + rate - folding));
                let mut stacks = Vec::new();
                let mut codewords = Vec::new();
                for part in parts.clone() {
                    let values = plan.stack(part, &tensors);
                    let codeword = tree::encode(&self.dft, &values, folding, rate);
                    leaves.absorb(&codeword);
                    if keep_stack {
                        stacks.push(as_tensor(nv, values)?);
                    }
                    if keep != Keep::Root {
                        codewords.push(codeword);
                    }
                }
                let (root, leaf_tree) = leaves.commit(&self.mmcs);
                roots.push(root);
                trees.push(Tree::Many(Shared {
                    stacks: keep_stack.then_some(stacks),
                    codewords: (keep != Keep::Root).then(|| Arc::new(codewords)),
                    tree: (keep != Keep::Root).then(|| Arc::new(leaf_tree)),
                }));
            }
            crate::profile!(
                "whir-commit-tree members={} parts={:?} nv={nv} s={:.6}",
                ms.len(),
                parts,
                t0.elapsed().as_secs_f64()
            );
        }
        Ok((roots, Arc::new(WhirData { trees, roots: None })))
    }

    /// The opening of the claims on the members of several commitments, `shares`: the
    /// batch of the claims on every stack with a claim, commitment by commitment, then
    /// one WHIR proof per class of trees (`classes`). Each stack and WHIR's data of it
    /// are taken from the commitment's data or, when it lacks them, made again from its
    /// members' tensors, one stack at a time.
    fn open_groups<T: Transcript<F, EF>, V: Evals<F>>(
        &self,
        groups: &[OpenGroup<'_, Arc<WhirData>, V, F, EF>],
        t: &mut T,
    ) -> Result<WhirOpening> {
        let mut shares = Vec::with_capacity(groups.len());
        for g in groups {
            let plan = Plan::new(g.members, &self.params)?;
            if plan.trees.len() != g.data.trees.len() {
                return Err(PcsError::Commit("the members of another commitment".into()));
            }
            if let Some(ts) = g.tensors
                && ts.len() != g.members.len()
            {
                return Err(PcsError::Commit(format!(
                    "{} tensors for {} members",
                    ts.len(),
                    g.members.len()
                )));
            }
            shares.push(Share {
                data: g.data.as_ref(),
                plan,
                tensors: g.tensors,
                claims: g.claims,
            });
        }
        let orders: Vec<Vec<Claimed>> = shares
            .iter()
            .map(|s| {
                let on: Vec<usize> = s.claims.iter().map(|c| c.member).collect();
                s.plan.order(&on)
            })
            .collect();
        let plans: Vec<&Plan> = shares.iter().map(|s| &s.plan).collect();
        let trees = claimed_trees(&plans, orders);
        let classes = classes(&trees, self.params.batch);
        // The variables of the class of each tree when its class has more than one
        // stack with a claim, whose claims are then moved to one point.
        let mut moved = vec![None; trees.len()];
        for class in &classes {
            let claimed: usize = class.iter().map(|&i| trees[i].stacks.len()).sum();
            let n = class_vars(class, &trees);
            class
                .iter()
                .for_each(|&i| moved[i] = (claimed > 1).then_some(n));
        }
        // 1. The batch of the claims on each stack, commitment by commitment.
        let mut stacks: Vec<Vec<StackOpening>> = vec![Vec::new(); shares.len()];
        let mut batched: Vec<Vec<Claim<EF>>> = vec![Vec::new(); trees.len()];
        let mut halves: Vec<Vec<Vec<EF>>> = vec![Vec::new(); trees.len()];
        for (i, c) in trees.iter().enumerate() {
            let share = &shares[c.group];
            for (part, entries) in &c.stacks {
                let stack = share.stack(c.tree, part - c.parts.start, *part)?;
                let (values, batch, claim) =
                    batch_stack(&share.plan, *part, entries, &stack, share.claims, t)?;
                if let Some(n) = moved[i] {
                    halves[i].push(tree::first_half_in(stack.evals(), n, &claim.point));
                }
                stacks[c.group].push(StackOpening { values, batch });
                batched[i].push(claim);
            }
        }
        // 2. One WHIR proof per class.
        let mut proofs = Vec::with_capacity(classes.len());
        for class in &classes {
            let t0 = std::time::Instant::now();
            let first = &trees[class[0]];
            let proof = if lone(class, &trees) {
                let share = &shares[first.group];
                let Tree::One(p) = &share.data.trees[first.tree] else {
                    unreachable!("a tree of one stack is WHIR's own")
                };
                let stack = share.stack(first.tree, 0, first.parts.start)?;
                let claim = &batched[class[0]][0];
                TreeProof::One(self.open_one(p, share.data, first.tree, first.nv, stack, claim, t)?)
            } else {
                let (mut claims, mut tables) = (Vec::new(), Vec::new());
                for &i in class {
                    claims.append(&mut batched[i]);
                    tables.append(&mut halves[i]);
                }
                let members: Vec<&ClaimedTree> = class.iter().map(|&i| &trees[i]).collect();
                self.open_class(&shares, &members, claims, tables, t)?
            };
            crate::profile!(
                "whir-open-class trees={} nv={} stacks={} s={:.6}",
                class.len(),
                first.nv,
                class.iter().map(|&i| trees[i].stacks.len()).sum::<usize>(),
                t0.elapsed().as_secs_f64()
            );
            proofs.push(proof);
        }
        Ok(WhirOpening { stacks, proofs })
    }

    /// WHIR's opening of the stack of a tree of one, at its batched claim.
    #[allow(clippy::too_many_arguments)]
    fn open_one<T: Transcript<F, EF>>(
        &self,
        part: &Part,
        data: &WhirData,
        tree: usize,
        nv: usize,
        stack: Cow<'_, Tensor<F>>,
        claim: &Claim<EF>,
        t: &mut T,
    ) -> Result<PcsProof<F, EF, Mmcs>> {
        let prover_data = match &part.data {
            Some(d) if part.layout => d.clone(),
            Some(d) => {
                let mut d = d.clone();
                d.layout = self.layout(stack.into_owned().into_evals());
                d
            }
            None => {
                let t0 = std::time::Instant::now();
                let (root, d) = self.commit_stack(nv, stack.into_owned().into_evals())?;
                crate::profile!(
                    "whir-recommit-stack tree={tree} nv={nv} s={:.6}",
                    t0.elapsed().as_secs_f64()
                );
                if let Some(own) = &data.roots
                    && own[tree] != root
                {
                    return Err(PcsError::Commit(
                        "a stack committed again to another root".into(),
                    ));
                }
                d
            }
        };
        self.prover::<T>(nv)?
            .open_at(
                prover_data,
                &one_claim(nv),
                &[Point::new(claim.point.clone())],
                t,
            )
            .map_err(|e| PcsError::Commit(format!("{e:?}")))
    }

    /// The WHIR proof of a class of trees, after the batches of their stacks with a
    /// claim (`batched`, tree by tree and stack by stack, with the tables of
    /// `tree::first_half_in` when there are several): their claims moved to one point
    /// of the variables of the class, each stack embedded in them, a coefficient per
    /// stack, and WHIR on the combination, whose first oracle's queries every tree
    /// answers at its own rows. Each stack with a claim is read three times more: for
    /// the second half of the move, for the combination and for its codeword, unless
    /// its tree keeps the codewords.
    fn open_class<T: Transcript<F, EF>, V: Evals<F>>(
        &self,
        shares: &[Share<'_, V>],
        trees: &[&ClaimedTree],
        batched: Vec<Claim<EF>>,
        halves: Vec<Vec<EF>>,
        t: &mut T,
    ) -> Result<TreeProof> {
        let n = trees.iter().map(|c| c.nv).max().unwrap_or(0);
        let (folding, rate) = (self.params.folding, self.params.starting_log_inv_rate);
        let width = 1 << folding;
        // The stacks with a claim, as their tree in the class and their part.
        let claimed: Vec<(usize, usize)> = trees
            .iter()
            .enumerate()
            .flat_map(|(j, c)| c.stacks.iter().map(move |(p, _)| (j, *p)))
            .collect();
        let total: usize = trees.iter().map(|c| c.parts.len()).sum();
        let stack = |i: usize| -> Result<Cow<'_, Tensor<F>>> {
            let (j, part) = claimed[i];
            let c = trees[j];
            shares[c.group].stack(c.tree, part - c.parts.start, part)
        };
        let batched: Vec<Claim<EF>> = batched.iter().map(|c| lifted(c, n)).collect();
        let values: Vec<EF> = batched.iter().map(|c| c.value).collect();
        t.observe_exts(&values);
        let t0 = std::time::Instant::now();
        let (unify, rho) = if batched.len() == 1 {
            (None, batched[0].point.clone())
        } else {
            let (u, rho) = tree::unify_prove(
                &batched,
                halves,
                |i, rho| Ok(tree::second_half_in(stack(i)?.evals(), n, rho)),
                t,
            )?;
            (Some(u), rho)
        };
        let at_rho = unify.as_ref().map_or(values, |u| u.values.clone());
        let gamma = t.sample_exts(batched.len());
        let t1 = std::time::Instant::now();
        let mut g = EF::zero_vec(1 << n);
        for (i, &c) in gamma.iter().enumerate() {
            let s = stack(i)?;
            let spread = 1 << (n - trees[claimed[i].0].nv);
            g.par_chunks_mut(spread)
                .zip(s.evals().par_iter())
                .with_min_len(1 << 12)
                .for_each(|(x, &f)| x[0] += c * f);
        }
        let value: EF = gamma.iter().zip(&at_rho).map(|(&c, &v)| c * v).sum();
        // The coefficients of each tree's stacks with a claim, by place in the tree.
        let mut coefficients: Vec<Vec<(usize, EF)>> = vec![Vec::new(); trees.len()];
        for (&(j, part), c) in claimed.iter().zip(gamma) {
            coefficients[j].push((part - trees[j].parts.start, c));
        }
        let t2 = std::time::Instant::now();
        let config = WhirConfig::<EF, F, T>::new(n, self.params.protocol(n))
            .map_err(|e| PcsError::Commit(format!("WHIR at 2^{n}: {e:?}")))?;
        let (whir, answers) = tree::whir_prove(
            &config,
            &self.dft,
            &self.mmcs,
            total,
            g,
            &rho,
            value,
            |indices, point| {
                let t3 = std::time::Instant::now();
                let mut answers = Vec::with_capacity(trees.len());
                for c in trees {
                    let rows = 1 << (c.nv + rate - folding);
                    let at = tree::tree_indices(indices, rows);
                    answers.push(self.tree_rows(&shares[c.group], c, &at)?);
                }
                let answered: Vec<tree::Answered<'_>> = trees
                    .iter()
                    .zip(&answers)
                    .zip(&coefficients)
                    .map(|((c, a), k)| {
                        (
                            1 << (c.nv + rate - folding),
                            a.rows.as_slice(),
                            k.as_slice(),
                        )
                    })
                    .collect();
                let folds = tree::fold_queries(indices, &answered, width, point);
                crate::profile!(
                    "whir-tree-rows trees={} stacks={total} s={:.6}",
                    trees.len(),
                    t3.elapsed().as_secs_f64()
                );
                Ok((answers, folds))
            },
            t,
        )?;
        crate::profile!(
            "whir-open-many trees={} nv={n} unify_s={:.6} combine_s={:.6} whir_s={:.6}",
            trees.len(),
            (t1 - t0).as_secs_f64(),
            (t2 - t1).as_secs_f64(),
            t2.elapsed().as_secs_f64()
        );
        Ok(TreeProof::Many {
            unify,
            whir,
            trees: answers,
        })
    }

    /// The rows of every stack of a tree at its rows `indices`, back to back, and the
    /// proof of its leaves there: from the codewords and the Merkle tree its
    /// commitment kept, or made again from its stacks, one at a time, against its root.
    fn tree_rows<V: Evals<F>>(
        &self,
        share: &Share<'_, V>,
        c: &ClaimedTree,
        indices: &[usize],
    ) -> Result<tree::TreeRows> {
        let (folding, rate) = (self.params.folding, self.params.starting_log_inv_rate);
        let width = 1 << folding;
        let root = share.data.roots.as_ref().map(|r| &r[c.tree]);
        let again = || PcsError::Commit("a tree committed again to another root".into());
        match &share.data.trees[c.tree] {
            Tree::One(p) => {
                let made;
                let merkle = match &p.data {
                    Some(d) => &d.merkle_data,
                    None => {
                        let stack = share.stack(c.tree, 0, c.parts.start)?;
                        let (r, d) = self.commit_stack(c.nv, stack.into_owned().into_evals())?;
                        if root.is_some_and(|own| *own != r) {
                            return Err(again());
                        }
                        made = d;
                        &made.merkle_data
                    }
                };
                let (values, proof) = self.mmcs.open_multi_batch(indices, merkle.as_ref());
                let rows = values.into_iter().map(|mut v| v.swap_remove(0)).collect();
                Ok(tree::TreeRows { rows, proof })
            }
            Tree::Many(shared) => {
                let mut rows = vec![Vec::with_capacity(c.parts.len() * width); indices.len()];
                let mut leaves = shared
                    .tree
                    .is_none()
                    .then(|| tree::Leaves::new(1 << (c.nv + rate - folding)));
                for k in 0..c.parts.len() {
                    let codeword = match &shared.codewords {
                        Some(cw) => Cow::Borrowed(&cw[k]),
                        None => {
                            let s = share.stack(c.tree, k, c.parts.start + k)?;
                            Cow::Owned(tree::encode(&self.dft, s.evals(), folding, rate))
                        }
                    };
                    if let Some(l) = &mut leaves {
                        l.absorb(&codeword);
                    }
                    for (row, &ix) in rows.iter_mut().zip(indices) {
                        row.extend_from_slice(&codeword.values[ix * width..(ix + 1) * width]);
                    }
                }
                let made;
                let leaf_tree = match (&shared.tree, leaves) {
                    (Some(lt), _) => lt.as_ref(),
                    (None, Some(l)) => {
                        let (r, lt) = l.commit(&self.mmcs);
                        if root.is_some_and(|own| *own != r) {
                            return Err(again());
                        }
                        made = lt;
                        &made
                    }
                    (None, None) => unreachable!("the leaves are made again without the tree"),
                };
                let proof = tree::leaves_proof(&self.mmcs, leaf_tree, indices);
                Ok(tree::TreeRows { rows, proof })
            }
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
    /// The verifier of `open_groups`: the claims on the members of the commitments
    /// `groups`, in order, against their opening.
    fn verify_groups<T: Transcript<F, EF>>(
        &self,
        groups: &[CheckGroup<'_, WhirCommitment, EF>],
        opening: &WhirOpening,
        t: &mut T,
    ) -> Result<()> {
        if opening.stacks.len() != groups.len() {
            return Err(PcsError::Rejected(format!(
                "the openings of {} commitments for {}",
                opening.stacks.len(),
                groups.len()
            )));
        }
        let mut plans = Vec::with_capacity(groups.len());
        let mut orders = Vec::with_capacity(groups.len());
        for (g, stacks) in groups.iter().zip(&opening.stacks) {
            let plan = Plan::new(g.members, &self.params)?;
            orders.push(check_claims(
                &plan,
                g.members,
                g.commitment,
                g.claims,
                stacks,
            )?);
            plans.push(plan);
        }
        let refs: Vec<&Plan> = plans.iter().collect();
        let trees = claimed_trees(&refs, orders);
        let classes = classes(&trees, self.params.batch);
        // 1. The batch of the claims on each stack, commitment by commitment.
        let mut next = vec![0usize; groups.len()];
        let mut batched: Vec<Vec<Claim<EF>>> = vec![Vec::new(); trees.len()];
        for (i, c) in trees.iter().enumerate() {
            for (part, entries) in &c.stacks {
                let o = &opening.stacks[c.group][next[c.group]];
                next[c.group] += 1;
                let claims = groups[c.group].claims;
                batched[i].push(check_batch(&plans[c.group], *part, entries, o, claims, t)?);
            }
        }
        // 2. One WHIR proof per class.
        if opening.proofs.len() != classes.len() {
            return Err(PcsError::Rejected(format!(
                "{} proofs for {} classes of trees with claims",
                opening.proofs.len(),
                classes.len()
            )));
        }
        for (class, proof) in classes.iter().zip(&opening.proofs) {
            let first = &trees[class[0]];
            let nv = class_vars(class, &trees);
            match proof {
                TreeProof::One(proof) if lone(class, &trees) => {
                    let claim = &batched[class[0]][0];
                    let root = &groups[first.group].commitment[first.tree];
                    let evals = self
                        .prover::<T>(nv)?
                        .verify_at(
                            root,
                            proof,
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
                }
                TreeProof::Many {
                    unify,
                    whir,
                    trees: answers,
                } if !lone(class, &trees) => {
                    let claims: Vec<Claim<EF>> = class
                        .iter()
                        .flat_map(|&i| batched[i].iter().map(|c| lifted(c, nv)))
                        .collect();
                    let values: Vec<EF> = claims.iter().map(|c| c.value).collect();
                    t.observe_exts(&values);
                    let (rho, at_rho) = match (unify, claims.len()) {
                        (None, 1) => (claims[0].point.clone(), values),
                        (Some(u), n) if n > 1 => {
                            (tree::unify_verify(&claims, u, t)?, u.values.clone())
                        }
                        _ => {
                            return Err(PcsError::Rejected(
                                "the move of the claims of trees to one point is missing or extra"
                                    .into(),
                            ));
                        }
                    };
                    let gamma = t.sample_exts(claims.len());
                    let value: EF = gamma.iter().zip(&at_rho).map(|(&c, &v)| c * v).sum();
                    let mut gamma = gamma.into_iter();
                    let oracles: Vec<tree::Oracle<'_>> = class
                        .iter()
                        .map(|&i| {
                            let c = &trees[i];
                            tree::Oracle {
                                root: &groups[c.group].commitment[c.tree],
                                stacks: c.parts.len(),
                                chained: c.parts.len() > 1,
                                shift: nv - c.nv,
                                coefficients: c
                                    .stacks
                                    .iter()
                                    .map(|(p, _)| {
                                        (p - c.parts.start, gamma.next().expect("one per stack"))
                                    })
                                    .collect(),
                            }
                        })
                        .collect();
                    let config = WhirConfig::<EF, F, T>::new(nv, self.params.protocol(nv))
                        .map_err(|e| PcsError::Rejected(format!("WHIR at 2^{nv}: {e:?}")))?;
                    tree::whir_verify(
                        &config, &self.dft, &self.mmcs, &oracles, &rho, value, whir, answers, t,
                    )?;
                }
                _ => {
                    return Err(PcsError::Rejected(
                        "the proof of a class is not of its trees".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// The variables of each stack of a commitment to `members`.
    pub fn stack_vars(&self, members: &[Member]) -> Result<Vec<usize>> {
        Ok(Plan::new(members, &self.params)?
            .parts
            .iter()
            .map(|(_, nv)| *nv)
            .collect())
    }

    /// The variables and the number of stacks of each tree of a commitment to
    /// `members`, which the opening of every tree with a claim makes one WHIR proof of.
    pub fn tree_vars(&self, members: &[Member]) -> Result<Vec<(usize, usize)>> {
        let plan = Plan::new(members, &self.params)?;
        Ok(plan
            .trees
            .iter()
            .map(|r| (plan.parts[r.start].1, r.len()))
            .collect())
    }

    /// The variables and the number of stacks of each WHIR proof of an opening with a
    /// claim on every tree of the commitments to `groups`: one of every tree, at the
    /// variables of the largest, or one per tree when the trees are opened apart
    /// (`WhirParams::batch`).
    pub fn class_vars(&self, groups: &[Vec<Member>]) -> Result<Vec<(usize, usize)>> {
        let mut plans = Vec::with_capacity(groups.len());
        for g in groups {
            plans.push(Plan::new(g, &self.params)?);
        }
        let orders: Vec<Vec<Claimed>> = plans
            .iter()
            .zip(groups)
            .map(|(p, g)| p.order(&(0..g.len()).collect::<Vec<_>>()))
            .collect();
        let refs: Vec<&Plan> = plans.iter().collect();
        let trees = claimed_trees(&refs, orders);
        Ok(classes(&trees, self.params.batch)
            .iter()
            .map(|c| {
                let stacks = c.iter().map(|&i| trees[i].parts.len()).sum();
                (class_vars(c, &trees), stacks)
            })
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
fn box_values(layout: &Layout, b: &SubBox, values: &impl Evals<F>) -> Vec<F> {
    let n = b.sides.len();
    if n == 0 {
        return vec![values.at(0)];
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
        let at = out.len();
        out.resize(at + run, F::ZERO);
        values.copy_to(start, &mut out[at..]);
    }
    out
}

/// The largest stack of one WHIR commitment, in variables. Under unique decoding,
/// at a rate of 1/2 and 16 bits of grinding, a stack of `2^24` keeps the composed
/// bound at 97.6 bits, and its weights in the batch at 256 MB; under the Johnson
/// bound, 16 bits of grinding afford `2^22` at most.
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
struct Plan {
    slots: Vec<Slot>,
    /// The slots and the variables of every stack.
    parts: Vec<(Vec<usize>, usize)>,
    /// The stacks of every tree: consecutive stacks of one size, at most
    /// `WhirParams::tree` of them.
    trees: Vec<std::ops::Range<usize>>,
}

impl Plan {
    fn new(members: &[Member], params: &WhirParams) -> Result<Self> {
        let (folding, max_stack) = (params.folding, params.max_stack);
        let mut slots = Vec::new();
        let mut parts: Vec<(Vec<usize>, usize)> = Vec::new();
        let mut cells = 0usize;
        for (j, m) in members.iter().enumerate() {
            for b in boxes(m, max_stack) {
                let arity = b.free.len();
                if parts.is_empty() || cells + (1 << arity) > 1 << max_stack {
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
            *nv = log2_ceil(total).max(MIN_STACK).max(folding);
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
        // Under trees of several stacks, the stacks of a group of more than one take
        // the size of the largest, zero beyond their boxes, so that they share trees:
        // a stack of 2^23 next to stacks of 2^24 costs a tree, i.e. a WHIR proof, of
        // its own otherwise.
        if params.tree > 1 && parts.len() > 1 {
            let top = parts.iter().map(|p| p.1).max().unwrap_or(0);
            parts.iter_mut().for_each(|p| p.1 = top);
        }
        let mut trees: Vec<std::ops::Range<usize>> = Vec::new();
        for (p, &(_, nv)) in parts.iter().enumerate() {
            match trees.last_mut() {
                Some(r) if parts[r.start].1 == nv && r.len() < params.tree.max(1) => r.end = p + 1,
                _ => trees.push(p..p + 1),
            }
        }
        Ok(Self {
            slots,
            parts,
            trees,
        })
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
    fn stack(&self, part: usize, tensors: &[&impl Evals<F>]) -> Vec<F> {
        let (slots, nv) = &self.parts[part];
        let mut out = vec![F::ZERO; 1 << nv];
        for &t in slots {
            let s = &self.slots[t];
            let tensor = tensors[s.member];
            let values = box_values(tensor.layout(), &s.b, tensor);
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

/// A commitment's share of an opening on the prover's side, with the plan of its
/// stacks.
struct Share<'a, V> {
    data: &'a WhirData,
    plan: Plan,
    tensors: Option<&'a [&'a V]>,
    claims: &'a [Opened<'a, F, EF>],
}

impl<V: Evals<F>> Share<'_, V> {
    /// The stack `part`, the `k`-th of the tree `tree`: kept by the commitment, or
    /// made again from the members' tensors.
    fn stack(&self, tree: usize, k: usize, part: usize) -> Result<Cow<'_, Tensor<F>>> {
        let kept = match &self.data.trees[tree] {
            Tree::One(p) => p.stack.as_ref(),
            Tree::Many(s) => s.stacks.as_ref().map(|v| &v[k]),
        };
        if let Some(s) = kept {
            return Ok(Cow::Borrowed(s));
        }
        let ts = self
            .tensors
            .ok_or_else(|| PcsError::Commit("a stack opened without its members".into()))?;
        let nv = self.plan.parts[part].1;
        let layout =
            Layout::new(&[("stack", 1 << nv)]).map_err(|e| PcsError::Commit(e.to_string()))?;
        let stack = Tensor::new(layout, self.plan.stack(part, ts))
            .map_err(|e| PcsError::Commit(e.to_string()))?;
        Ok(Cow::Owned(stack))
    }
}

/// A tree with a claim of an opening: its commitment among those opened, its index
/// there, its stacks and their variables, and its stacks with a claim with their
/// entries, as `Plan::order` gives them.
struct ClaimedTree {
    group: usize,
    tree: usize,
    parts: std::ops::Range<usize>,
    nv: usize,
    stacks: Vec<Claimed>,
}

/// The trees with a claim of the commitments of an opening, commitment by commitment
/// and tree by tree, from the plan of each and its stacks with a claim (`Plan::order`).
fn claimed_trees(plans: &[&Plan], orders: Vec<Vec<Claimed>>) -> Vec<ClaimedTree> {
    let mut out = Vec::new();
    for (group, (plan, order)) in plans.iter().zip(orders).enumerate() {
        let mut order = order.into_iter().peekable();
        for (tree, parts) in plan.trees.iter().enumerate() {
            let mut stacks = Vec::new();
            while let Some(c) = order.next_if(|(p, _)| parts.contains(p)) {
                stacks.push(c);
            }
            if !stacks.is_empty() {
                out.push(ClaimedTree {
                    group,
                    tree,
                    parts: parts.clone(),
                    nv: plan.parts[parts.start].1,
                    stacks,
                });
            }
        }
    }
    out
}

/// The classes of the trees with a claim, each opened by one WHIR proof, as indices
/// into `trees`: every tree in one class when `batch`, else each tree alone. Both
/// sides derive them from the members and the claims alone.
fn classes(trees: &[ClaimedTree], batch: bool) -> Vec<Vec<usize>> {
    match (batch, trees.is_empty()) {
        (_, true) => Vec::new(),
        (true, false) => vec![(0..trees.len()).collect()],
        (false, false) => (0..trees.len()).map(|i| vec![i]).collect(),
    }
}

/// The variables of the WHIR proof of a class: those of its largest tree, in which
/// the stacks of the others are embedded, their own variables first and the others
/// zero (`tree::first_half_in`).
fn class_vars(class: &[usize], trees: &[ClaimedTree]) -> usize {
    class.iter().map(|&i| trees[i].nv).max().unwrap_or(0)
}

/// A claim on a stack of `m` variables as a claim on its embedding in `n`: its point
/// followed by zeros, at the same value.
fn lifted(claim: &Claim<EF>, n: usize) -> Claim<EF> {
    let mut point = claim.point.clone();
    point.resize(n, EF::ZERO);
    Claim::new(&claim.tensor, point, claim.value)
}

/// Whether a class is one tree of one stack, which WHIR's own opening proves.
fn lone(class: &[usize], trees: &[ClaimedTree]) -> bool {
    class.len() == 1 && trees[class[0]].parts.len() == 1
}

/// `eq_B(r)`, the equality of the fixed bits of a box with the claim's point.
fn eq_fixed(b: &SubBox, point: &[EF]) -> EF {
    b.fixed
        .iter()
        .map(|&(v, bit)| if bit { point[v] } else { EF::ONE - point[v] })
        .product()
}

/// What the prover keeps of each tree: the stacks, unless the opening is given the
/// members again (`commit_lean`), and WHIR's data of them, unless the opening commits
/// the stacks again (`WhirPcs::recommit`), with the roots to check it against.
#[derive(Clone)]
pub struct WhirData {
    trees: Vec<Tree>,
    roots: Option<WhirCommitment>,
}

#[derive(Clone)]
enum Tree {
    /// A tree of one stack, WHIR's own commitment.
    One(Part),
    /// A tree of several stacks.
    Many(Shared),
}

/// What the prover keeps of a tree of several stacks: the stacks, their codewords
/// and the tree over the leaves, each when its commitment keeps it.
#[derive(Clone)]
struct Shared {
    stacks: Option<Vec<Tensor<F>>>,
    codewords: Option<Arc<Vec<RowMajorMatrix<F>>>>,
    tree: Option<Arc<tree::LeafTree>>,
}

#[derive(Clone)]
struct Part {
    stack: Option<Tensor<F>>,
    data: Option<StackData>,
    /// Whether `data` holds its layout, which the opening otherwise makes again.
    layout: bool,
}

/// What a commitment keeps of WHIR's data of each stack.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Keep {
    /// The layout, the codeword and the Merkle tree.
    All,
    /// The codeword and the Merkle tree.
    Tree,
    /// Nothing but the root.
    Root,
}

type StackData = WhirProverData<F, EF, Mmcs, Stack>;

/// The roots of the trees of a group.
pub type WhirCommitment = Vec<MerkleCap<F, [F; 4]>>;

/// The claims of an opening on one stack: the value of every box of every claim, and
/// the batching of their claims on the stack into one.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct StackOpening {
    pub values: Vec<EF>,
    pub batch: BatchProof<F, EF>,
}

/// The WHIR proof of a class of trees: of its stack at its batched claim for a tree
/// of one stack alone, or else the move of the batched claims of the stacks of every
/// tree of the class to one point, for more than one stack with a claim, the proof of
/// their combination there, and the rows of every tree at its queried rows with the
/// proof of its leaves, which WHIR's first oracle reads.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub enum TreeProof {
    One(PcsProof<F, EF, Mmcs>),
    Many {
        unify: Option<tree::Unify>,
        whir: WhirProof<F, EF, Mmcs>,
        trees: Vec<tree::TreeRows>,
    },
}

impl TreeProof {
    /// The proof of WHIR's own rounds, e.g. for a test to change one of its messages.
    pub fn whir_mut(&mut self) -> &mut WhirProof<F, EF, Mmcs> {
        match self {
            Self::One(p) => &mut p.whir,
            Self::Many { whir, .. } => whir,
        }
    }
}

/// The opening of the claims on several commitments: the stacks with a claim of each
/// commitment, in order, and the WHIR proof of each class of trees with a claim.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct WhirOpening {
    pub stacks: Vec<Vec<StackOpening>>,
    pub proofs: Vec<TreeProof>,
}

impl std::fmt::Debug for WhirOpening {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "WhirOpening({} commitments, {} proofs)",
            self.stacks.len(),
            self.proofs.len()
        )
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

    fn commit(
        &self,
        members: &[(&impl Evals<F>, bool)],
    ) -> Result<(WhirCommitment, Arc<WhirData>)> {
        self.commit_parts(members, true, Keep::All)
    }

    /// Each stack and WHIR's layout of it, i.e. three copies of the stack, are made
    /// again from the members at the opening, rather than kept; under `recommit`, on
    /// a commitment of at least `recommit_min` entries, so are the codeword and the
    /// Merkle tree.
    fn commit_lean(
        &self,
        members: &[(&impl Evals<F>, bool)],
    ) -> Result<(WhirCommitment, Arc<WhirData>)> {
        let entries: usize = members.iter().map(|(t, _)| t.layout().len()).sum();
        let recommit = entries >= self.recommit_min;
        let keep = if recommit { Keep::Root } else { Keep::Tree };
        let (roots, data) = self.commit_parts(members, false, keep)?;
        if !recommit {
            return Ok((roots, data));
        }
        let trees = Arc::try_unwrap(data)
            .map_err(|_| PcsError::Commit("shared prover data".into()))?
            .trees;
        let data = WhirData {
            trees,
            roots: Some(roots.clone()),
        };
        Ok((roots, Arc::new(data)))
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
        let group = OpenGroup {
            data,
            members,
            tensors: None::<&[&Tensor<F>]>,
            claims,
        };
        self.open_groups(&[group], t)
    }

    fn open_members<T: Transcript<F, EF>>(
        &self,
        data: &Arc<WhirData>,
        members: &[Member],
        tensors: &[&impl Evals<F>],
        claims: &[Opened<'_, F, EF>],
        t: &mut T,
    ) -> Result<WhirOpening> {
        let group = OpenGroup {
            data,
            members,
            tensors: Some(tensors),
            claims,
        };
        self.open_groups(&[group], t)
    }

    /// One opening of every commitment, whose trees share a WHIR proof.
    fn open_batch<T: Transcript<F, EF>, V: Evals<F>>(
        &self,
        groups: &[OpenGroup<'_, Arc<WhirData>, V, F, EF>],
        t: &mut T,
    ) -> Result<Vec<WhirOpening>> {
        if groups.is_empty() {
            return Ok(Vec::new());
        }
        Ok(vec![self.open_groups(groups, t)?])
    }

    fn verify<T: Transcript<F, EF>>(
        &self,
        members: &[Member],
        commitment: &WhirCommitment,
        claims: &[(usize, &Claim<EF>)],
        opening: &WhirOpening,
        t: &mut T,
    ) -> Result<()> {
        let group = CheckGroup {
            members,
            commitment,
            claims,
        };
        self.verify_groups(&[group], opening, t)
    }

    fn verify_batch<T: Transcript<F, EF>>(
        &self,
        groups: &[CheckGroup<'_, WhirCommitment, EF>],
        openings: &[WhirOpening],
        t: &mut T,
    ) -> Result<()> {
        match (groups.is_empty(), openings) {
            (true, []) => Ok(()),
            (false, [opening]) => self.verify_groups(groups, opening, t),
            _ => Err(PcsError::Rejected(format!(
                "{} openings of {} commitments with claims, for one",
                openings.len(),
                groups.len()
            ))),
        }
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

/// The values of a stack's boxes, their batch and the batched claim.
type Batched = (Vec<EF>, BatchProof<F, EF>, Claim<EF>);

/// A stack with a claim and its entries `(slot, claim)`, as `Plan::order` gives them.
type Claimed = (usize, Vec<(usize, usize)>);

/// The claims of an opening on one stack, the `entries` of `Plan::order` on stack
/// `part`: the value of every box of every claim, bound in the transcript, and their
/// batching into one claim on the stack.
fn batch_stack<T: Transcript<F, EF>>(
    plan: &Plan,
    part: usize,
    entries: &[(usize, usize)],
    stack: &Tensor<F>,
    claims: &[Opened<'_, F, EF>],
    t: &mut T,
) -> Result<Batched> {
    if stack.num_variables() != plan.parts[part].1 {
        return Err(PcsError::Commit("the members of another commitment".into()));
    }
    // The box's value: the stack on its slice, at its free variables. The boxes are
    // evaluated side by side, each on its slice of the stack in place.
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
    let t0 = std::time::Instant::now();
    let (batch, claim) = crate::sumcheck::batch::prove::<F, EF, T>(stack, STACK, &on_stack, t)
        .map_err(|e| PcsError::Commit(e.to_string()))?;
    crate::profile!(
        "whir-batch-stack part={part} nv={} claims={} s={:.6}",
        stack.num_variables(),
        entries.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok((values, batch, claim))
}

/// The verifier's checks of a commitment before its trees: one root per tree, every
/// claim on a member of its point, one opened stack per stack with a claim, one value
/// per box and claim, and every claim the sum of its boxes' values. The stacks with a
/// claim and their entries, as `Plan::order` gives them.
fn check_claims(
    plan: &Plan,
    members: &[Member],
    commitment: &WhirCommitment,
    claims: &[(usize, &Claim<EF>)],
    stacks: &[StackOpening],
) -> Result<Vec<Claimed>> {
    if commitment.len() != plan.trees.len() {
        return Err(PcsError::Rejected(format!(
            "{} roots for {} trees",
            commitment.len(),
            plan.trees.len()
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
    if stacks.len() != order.len() {
        return Err(PcsError::Rejected(format!(
            "{} stacks opened for {} with claims",
            stacks.len(),
            order.len()
        )));
    }
    // Every claim is the sum over the boxes of its member of the box's value,
    // weighted by the equality of the box's fixed bits; a member of no real
    // position has no box, and its claims must be zero.
    let mut sums = vec![EF::ZERO; claims.len()];
    for ((_, entries), o) in order.iter().zip(stacks) {
        if o.values.len() != entries.len() {
            return Err(PcsError::Rejected(
                "the openings are not one value per box and claim".into(),
            ));
        }
        for (&(slot, c), &v) in entries.iter().zip(o.values.iter()) {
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
    Ok(order)
}

/// The verifier's side of `batch_stack`: the values are the stack at the boxes'
/// points, batched into one claim on the stack.
fn check_batch<T: Transcript<F, EF>>(
    plan: &Plan,
    part: usize,
    entries: &[(usize, usize)],
    opened: &StackOpening,
    claims: &[(usize, &Claim<EF>)],
    t: &mut T,
) -> Result<Claim<EF>> {
    let nv = plan.parts[part].1;
    let on_stack: Vec<Claim<EF>> = entries
        .iter()
        .zip(opened.values.iter())
        .map(|(&(slot, c), &v)| Claim::new(STACK, plan.point(slot, claims[c].1), v))
        .collect();
    t.observe_exts(&opened.values);
    crate::sumcheck::batch::verify::<F, EF, T>(nv, STACK, &on_stack, &opened.batch, t)
        .map_err(|e| PcsError::Rejected(format!("the batch of a stack: {e}")))
}

#[cfg(test)]
mod tests {
    use p3_field::BasedVectorSpace;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::sumcheck::new_transcript;

    /// A stack of `2^m` entries in `n ≥ m` variables, its own first and the others zero:
    /// its entries at the indices whose last `n − m` bits are zero.
    fn embedded(stack: &[F], n: usize) -> Vec<F> {
        let shift = n - log2_ceil(stack.len());
        let mut out = F::zero_vec(stack.len() << shift);
        for (i, &v) in stack.iter().enumerate() {
            out[i << shift] = v;
        }
        out
    }

    /// A claim on a member with the member's tensor.
    type OwnedClaim = (usize, Claim<EF>, Tensor<F>);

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
        // The Johnson bound leaves a list, and at the step of `p3-whir`, where the
        // domain halves per round, it needs more grinding beyond 2^22.
        let johnson = |rate_step| {
            WhirPcs::new(WhirParams {
                assumption: SecurityAssumption::JohnsonBound,
                rate_step,
                ..WhirParams::default()
            })
        };
        assert!(johnson(2).security(22, 1).unwrap().1 > 4.0);
        assert!(johnson(2).security(24, 1).unwrap().1 > 4.0);
        assert!(johnson(3).security(24, 1).is_err());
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

    /// The cost of a tree of `k` stacks of `2^nv` against `k` trees of one stack, the
    /// protocol before trees: one claim per stack, the commitment, the opening, its
    /// verifier and its bytes, and the queries WHIR makes of the first oracle at the
    /// sizes we commit.
    #[test]
    #[ignore]
    fn trees_cost() {
        for nv in [20, 24] {
            let config = WhirConfig::<EF, F, crate::sumcheck::ProofTranscript>::new(
                nv,
                WhirParams::default().protocol(nv),
            )
            .unwrap();
            let r = &config.round_parameters()[0];
            println!(
                "2^{nv}: {} rounds, first oracle {} rows of {}, {} queries, {} samples out of the domain",
                config.n_rounds(),
                r.domain_size >> r.folding_factor,
                1 << r.folding_factor,
                r.num_queries,
                config.commitment_ood_samples()
            );
        }
        let mut rng = SmallRng::seed_from_u64(29);
        for (nv, ks) in [(20usize, &[2usize, 4, 8, 16][..]), (22, &[2, 4][..])] {
            for &k in ks {
                let tensors: Vec<Tensor<F>> = (0..k)
                    .map(|_| rand_tensor(&mut rng, &[("x", 1 << nv)], true))
                    .collect();
                let refs: Vec<(&Tensor<F>, bool)> = tensors.iter().map(|t| (t, true)).collect();
                let all: Vec<&Tensor<F>> = tensors.iter().collect();
                let members: Vec<Member> = tensors
                    .iter()
                    .map(|t| Member::new(t.layout().clone(), true))
                    .collect();
                let claims: Vec<Claim<EF>> = tensors
                    .iter()
                    .map(|t| {
                        let p: Vec<EF> = (0..nv).map(|_| rand_ext(&mut rng)).collect();
                        Claim::new("x", p.clone(), t.eval(&p))
                    })
                    .collect();
                let opened: Vec<Opened<'_, F, EF>> = claims
                    .iter()
                    .enumerate()
                    .map(|(j, claim)| Opened {
                        member: j,
                        claim,
                        tensor: &tensors[j],
                    })
                    .collect();
                let on: Vec<(usize, &Claim<EF>)> = claims.iter().enumerate().collect();
                for tree in [1, MAX_TREE] {
                    let pcs = WhirPcs::new(WhirParams {
                        max_stack: nv,
                        tree,
                        ..WhirParams::default()
                    })
                    .with_recommit_min(0);
                    let t0 = std::time::Instant::now();
                    let (c, data) = pcs.commit_lean(&refs).unwrap();
                    let commit = t0.elapsed();
                    let t0 = std::time::Instant::now();
                    let o = pcs
                        .open_members(&data, &members, &all, &opened, &mut new_transcript(b"c"))
                        .unwrap();
                    let open = t0.elapsed();
                    let t0 = std::time::Instant::now();
                    pcs.verify(&members, &c, &on, &o, &mut new_transcript(b"c"))
                        .unwrap();
                    println!(
                        "{k} stacks of 2^{nv}, trees of {}: commit {commit:?} open {open:?} verify {:?} {} B",
                        tree.min(k),
                        t0.elapsed(),
                        pcs.opening_bytes(&o)
                    );
                }
            }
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
                    let values = box_values(t.layout(), b, &t);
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
        changed.stacks[0][0].values[0] += EF::ONE;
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
        let TreeProof::One(proof) = &mut changed.proofs[0] else {
            panic!("a tree of one stack")
        };
        proof.whir.final_pow_witness += F::ONE;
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
    /// of 2^10 and trees of one stack, the members split into several commitments and
    /// the boxes along their leading free variables, and the claims open and verify.
    #[test]
    fn split_stacks() {
        let mut rng = SmallRng::seed_from_u64(13);
        let params = WhirParams {
            max_stack: 10,
            tree: 1,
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
        // The stacks of the trees of one stack, all of 2^10, share one WHIR proof.
        assert_eq!(opening.proofs.len(), 1);
        // One stack's opening dropped, and one value of a stack dropped.
        let mut short = opening.clone();
        short.stacks[0].pop();
        let r = pcs.verify(&members, &c, &refs_c, &short, &mut new_transcript(b"s"));
        assert!(matches!(r, Err(PcsError::Rejected(m)) if m.contains("stacks opened for")));
        let mut short = opening.clone();
        short.stacks[0][0].values.pop();
        let r = pcs.verify(&members, &c, &refs_c, &short, &mut new_transcript(b"s"));
        assert!(matches!(r, Err(PcsError::Rejected(m)) if m.contains("one value per box")));
        // A claim on the second member only opens its stacks.
        let one = [opened[1]];
        let opening = pcs
            .open(&data, &members, &one, &mut new_transcript(b"s"))
            .unwrap();
        assert!(opening.stacks[0].len() < plan.parts.len());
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

    /// The codeword of a stack in a tree is the one WHIR commits of the stack alone.
    #[test]
    fn tree_codeword_is_whirs() {
        let mut rng = SmallRng::seed_from_u64(23);
        let pcs = WhirPcs::default();
        let stack: Vec<F> = (0..1 << 12).map(|_| rng.random::<F>()).collect();
        let (root, _) = pcs.commit_stack(12, stack.clone()).unwrap();
        let p = &pcs.params;
        let codeword = tree::encode(&pcs.dft, &stack, p.folding, p.starting_log_inv_rate);
        assert_eq!(p3_commit::Mmcs::commit_matrix(&pcs.mmcs, codeword).0, root);
    }

    /// A stack of 2^m embedded in 2^n variables, its own variables first and the
    /// others zero: its codeword's row `j` is the stack's row `j` modulo the stack's
    /// rows, and its polynomial at `(r, 0)` is the stack's at `r`.
    #[test]
    fn tree_codeword_embeds() {
        let mut rng = SmallRng::seed_from_u64(37);
        let pcs = WhirPcs::default();
        let p = &pcs.params;
        let (m, n) = (10, 13);
        let stack: Vec<F> = (0..1 << m).map(|_| rng.random::<F>()).collect();
        let big = embedded(&stack, n);
        let small = tree::encode(&pcs.dft, &stack, p.folding, p.starting_log_inv_rate);
        let large = tree::encode(&pcs.dft, &big, p.folding, p.starting_log_inv_rate);
        let w = small.width;
        let rows = small.values.len() / w;
        assert_eq!(large.values.len() / w, rows << (n - m));
        for j in 0..large.values.len() / w {
            let r = j % rows;
            assert_eq!(
                large.values[j * w..(j + 1) * w],
                small.values[r * w..(r + 1) * w]
            );
        }
        let r: Vec<EF> = (0..m).map(|_| rand_ext(&mut rng)).collect();
        let mut at = r.clone();
        at.resize(n, EF::ZERO);
        assert_eq!(eval_slice(&big, &at), eval_slice(&stack, &r));
    }

    /// The members of `split_stacks` in stacks of 2^10, in trees of at most three
    /// stacks: the claims open and verify, with fewer bytes than one proof per stack,
    /// and the prover's data kept or made again gives the same proof. A changed row of
    /// one stack, a changed value of a stack at the common point, a changed message of
    /// the move to it, a stack's opening dropped, the roots of two trees swapped,
    /// trees of another number of stacks, and a prover whose kept stacks are not the
    /// committed ones, are refused.
    #[test]
    fn trees_open_and_reject() {
        let mut rng = SmallRng::seed_from_u64(19);
        let params = |tree| WhirParams {
            max_stack: 10,
            tree,
            ..WhirParams::default()
        };
        let tensors = vec![
            rand_tensor(&mut rng, &[("t", 40), ("e", 96)], true),
            rand_tensor(&mut rng, &[("k", 3000)], true),
            rand_tensor(&mut rng, &[("x", 20)], false),
        ];
        let flags = [true, true, false];
        let refs: Vec<(&Tensor<F>, bool)> = tensors.iter().zip(flags).collect();
        let members: Vec<Member> = refs
            .iter()
            .map(|(t, z)| Member::new(t.layout().clone(), *z))
            .collect();
        let pcs = WhirPcs::new(params(3));
        let plan = Plan::new(&members, &pcs.params).unwrap();
        assert!(plan.trees.len() >= 3);
        assert!(plan.trees.iter().filter(|r| r.len() == 3).count() >= 2);
        let (c, data) = pcs.commit(&refs).unwrap();
        assert_eq!(c.len(), plan.trees.len());
        let claims_of = |tensors: &[Tensor<F>], rng: &mut SmallRng| -> Vec<(usize, Claim<EF>)> {
            [0usize, 1, 2, 0, 1]
                .iter()
                .map(|&j| {
                    let p: Vec<EF> = (0..tensors[j].num_variables())
                        .map(|_| rand_ext(rng))
                        .collect();
                    (j, Claim::new("x", p.clone(), tensors[j].eval(&p)))
                })
                .collect()
        };
        let claims = claims_of(&tensors, &mut rng);
        let opened_of = |tensors: &'_ [Tensor<F>],
                         claims: &'_ [(usize, Claim<EF>)]|
         -> Vec<(usize, Claim<EF>, Tensor<F>)> {
            claims
                .iter()
                .map(|(j, cl)| (*j, cl.clone(), tensors[*j].clone()))
                .collect()
        };
        let owned = opened_of(&tensors, &claims);
        let opened: Vec<Opened<'_, F, EF>> = owned
            .iter()
            .map(|(j, cl, t)| Opened {
                member: *j,
                claim: cl,
                tensor: t,
            })
            .collect();
        let opening = pcs
            .open(&data, &members, &opened, &mut new_transcript(b"t"))
            .unwrap();
        let refs_c: Vec<(usize, &Claim<EF>)> = claims.iter().map(|(j, cl)| (*j, cl)).collect();
        let verdict = |pcs: &WhirPcs, c: &WhirCommitment, o: &WhirOpening| {
            pcs.verify(&members, c, &refs_c, o, &mut new_transcript(b"t"))
        };
        verdict(&pcs, &c, &opening).unwrap();
        // One proof per stack, the protocol of trees of one opened apart: more bytes.
        let single = WhirPcs::new(WhirParams {
            batch: false,
            ..params(1)
        });
        let (c1, d1) = single.commit(&refs).unwrap();
        let o1 = single
            .open(&d1, &members, &opened, &mut new_transcript(b"t"))
            .unwrap();
        verdict(&single, &c1, &o1).unwrap();
        println!(
            "{} stacks: {} B in trees of three, {} B in trees of one",
            plan.parts.len(),
            pcs.opening_bytes(&opening),
            single.opening_bytes(&o1)
        );
        assert!(pcs.opening_bytes(&opening) < single.opening_bytes(&o1));
        // The data kept or made again: the same bytes.
        let all: Vec<&Tensor<F>> = tensors.iter().collect();
        for min in [0, usize::MAX] {
            let lean = WhirPcs::new(params(3)).with_recommit_min(min);
            let (cl, dl) = lean.commit_lean(&refs).unwrap();
            assert_eq!(cl, c);
            let o = lean
                .open_members(&dl, &members, &all, &opened, &mut new_transcript(b"t"))
                .unwrap();
            assert_eq!(
                serde_json::to_vec(&o).unwrap(),
                serde_json::to_vec(&opening).unwrap()
            );
        }
        // The trees, all of 2^10, share one WHIR proof.
        assert_eq!(opening.proofs.len(), 1);
        let many = 0;
        let rejected = |r: Result<()>, what: &str| {
            assert!(matches!(&r, Err(PcsError::Rejected(_))), "{what}: {r:?}");
        };
        // A changed row of one stack.
        let mut bad = opening.clone();
        let TreeProof::Many { trees, .. } = &mut bad.proofs[many] else {
            unreachable!()
        };
        trees[0].rows[0][17] += F::ONE;
        let r = verdict(&pcs, &c, &bad);
        assert!(
            matches!(&r, Err(PcsError::Rejected(m)) if m.contains("leaves")),
            "{r:?}"
        );
        // A changed value of a stack at the common point, and a changed message of
        // the move.
        for k in 0..2 {
            let mut bad = opening.clone();
            let TreeProof::Many { unify, .. } = &mut bad.proofs[many] else {
                unreachable!()
            };
            let u = unify.as_mut().unwrap();
            if k == 0 {
                u.values[1] += EF::ONE;
            } else {
                u.rounds[3][0] += EF::ONE;
            }
            let r = verdict(&pcs, &c, &bad);
            assert!(
                matches!(&r, Err(PcsError::Rejected(m)) if m.contains("one point")),
                "{r:?}"
            );
        }
        // A stack's opening dropped from a tree.
        let mut bad = opening.clone();
        bad.stacks[0].pop();
        rejected(verdict(&pcs, &c, &bad), "a stack dropped");
        // The roots of two trees of three swapped.
        let threes: Vec<usize> = plan
            .trees
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len() == 3)
            .map(|(i, _)| i)
            .collect();
        let mut swapped = c.clone();
        swapped.swap(threes[0], threes[1]);
        let r = verdict(&pcs, &swapped, &opening);
        assert!(
            matches!(&r, Err(PcsError::Rejected(m)) if m.starts_with("WHIR")),
            "{r:?}"
        );
        // Trees of another number of stacks.
        rejected(
            verdict(&WhirPcs::new(params(2)), &c, &opening),
            "trees of two",
        );
        rejected(
            verdict(&WhirPcs::new(params(4)), &c, &opening),
            "trees of four",
        );
        // A prover whose kept stacks are those of other members, with claims on them:
        // the claims, the batches and the move hold, and WHIR refuses, at the rows of
        // the committed codewords.
        let mut other = tensors.clone();
        other[1].evals_mut()[5] += F::ONE;
        let others: Vec<&Tensor<F>> = other.iter().collect();
        let mut forged = (*data).clone();
        for (tree, parts) in plan.trees.iter().enumerate() {
            let layout = Layout::new(&[("stack", 1 << 10)]).unwrap();
            let remade =
                |part: usize| Tensor::new(layout.clone(), plan.stack(part, &others)).unwrap();
            match &mut forged.trees[tree] {
                Tree::One(p) => p.stack = Some(remade(parts.start)),
                Tree::Many(s) => s.stacks = Some(parts.clone().map(remade).collect()),
            }
        }
        let claims = claims_of(&other, &mut rng);
        let owned = opened_of(&other, &claims);
        let opened: Vec<Opened<'_, F, EF>> = owned
            .iter()
            .map(|(j, cl, t)| Opened {
                member: *j,
                claim: cl,
                tensor: t,
            })
            .collect();
        let o = pcs
            .open(
                &Arc::new(forged),
                &members,
                &opened,
                &mut new_transcript(b"t"),
            )
            .unwrap();
        let refs_o: Vec<(usize, &Claim<EF>)> = claims.iter().map(|(j, cl)| (*j, cl)).collect();
        let r = pcs.verify(&members, &c, &refs_o, &o, &mut new_transcript(b"t"));
        assert!(
            matches!(&r, Err(PcsError::Rejected(m)) if m.starts_with("WHIR")),
            "{r:?}"
        );
    }

    /// Five commitments opened together, under stacks of at most 2^12 in trees of at
    /// most three: `a`, one stack of 2^12; `b`, three stacks of 2^12 in one tree,
    /// committed lean; `c` and `d`, one stack of 2^10 each, of the same layout; and
    /// `e`, one stack of 2^11. The five trees share one WHIR proof at 2^12, in which the
    /// smaller stacks are embedded. The opening is accepted, smaller than with each
    /// tree opened apart, and the same bytes from the data kept or made again. A forged
    /// value, the roots of `c` and `d` swapped, a commitment dropped by the verifier or
    /// by the prover, a claim moved to another commitment, also by a prover which opens
    /// `c` with the data of `d`, and a prover whose stacks of `b` are not the committed
    /// ones, are refused.
    #[test]
    fn commitments_open_together() {
        let mut rng = SmallRng::seed_from_u64(31);
        let params = WhirParams {
            max_stack: 12,
            tree: 3,
            ..WhirParams::default()
        };
        let pcs = WhirPcs::new(params.clone());
        let tensors: Vec<Vec<Tensor<F>>> = vec![
            vec![rand_tensor(&mut rng, &[("y", 3000)], true)],
            (0..3)
                .map(|_| rand_tensor(&mut rng, &[("k", 1 << 12)], true))
                .collect(),
            vec![rand_tensor(&mut rng, &[("x", 700)], true)],
            vec![rand_tensor(&mut rng, &[("x", 700)], true)],
            vec![rand_tensor(&mut rng, &[("w", 1500)], true)],
        ];
        let members: Vec<Vec<Member>> = tensors
            .iter()
            .map(|g| {
                g.iter()
                    .map(|t| Member::new(t.layout().clone(), true))
                    .collect()
            })
            .collect();
        let refs: Vec<Vec<(&Tensor<F>, bool)>> = tensors
            .iter()
            .map(|g| g.iter().map(|t| (t, true)).collect())
            .collect();
        let all: Vec<Vec<&Tensor<F>>> = tensors.iter().map(|g| g.iter().collect()).collect();
        let mut commitments = Vec::new();
        let mut datas = Vec::new();
        for (g, r) in refs.iter().enumerate() {
            let (c, d) = if g == 1 {
                pcs.commit_lean(r).unwrap()
            } else {
                pcs.commit(r).unwrap()
            };
            commitments.push(c);
            datas.push(d);
        }
        // Two claims on `a`, one on each member of `b` and of the others.
        let claim_on = |t: &Tensor<F>, rng: &mut SmallRng| {
            let p: Vec<EF> = (0..t.num_variables()).map(|_| rand_ext(rng)).collect();
            Claim::new("t", p.clone(), t.eval(&p))
        };
        let claims: Vec<Vec<(usize, Claim<EF>)>> = tensors
            .iter()
            .enumerate()
            .map(|(g, ts)| {
                let mut out: Vec<(usize, Claim<EF>)> = ts
                    .iter()
                    .enumerate()
                    .map(|(j, t)| (j, claim_on(t, &mut rng)))
                    .collect();
                if g == 0 {
                    out.push((0, claim_on(&ts[0], &mut rng)));
                }
                out
            })
            .collect();
        let opened_of = |claims: &[Vec<(usize, Claim<EF>)>], tensors: &[Vec<Tensor<F>>]| {
            claims
                .iter()
                .zip(tensors)
                .map(|(cs, ts)| {
                    cs.iter()
                        .map(|(j, c)| (*j, c.clone(), ts[*j].clone()))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        };
        let owned = opened_of(&claims, &tensors);
        let opened: Vec<Vec<Opened<'_, F, EF>>> = owned
            .iter()
            .map(|g| {
                g.iter()
                    .map(|(j, claim, tensor)| Opened {
                        member: *j,
                        claim,
                        tensor,
                    })
                    .collect()
            })
            .collect();
        let open_with = |pcs: &WhirPcs,
                         datas: &[Arc<WhirData>],
                         which: &[usize],
                         opened: &[Vec<Opened<'_, F, EF>>]|
         -> Result<Vec<WhirOpening>> {
            let groups: Vec<OpenGroup<'_, Arc<WhirData>, Tensor<F>, F, EF>> = which
                .iter()
                .map(|&g| OpenGroup {
                    data: &datas[g],
                    members: &members[g],
                    tensors: Some(&all[g]),
                    claims: &opened[g],
                })
                .collect();
            pcs.open_batch(&groups, &mut new_transcript(b"together"))
        };
        let refs_c: Vec<Vec<(usize, &Claim<EF>)>> = claims
            .iter()
            .map(|g| g.iter().map(|(j, c)| (*j, c)).collect())
            .collect();
        let verify_with = |pcs: &WhirPcs,
                           which: &[usize],
                           commitments: &[WhirCommitment],
                           claims: &[Vec<(usize, &Claim<EF>)>],
                           openings: &[WhirOpening]|
         -> Result<()> {
            let groups: Vec<CheckGroup<'_, WhirCommitment, EF>> = which
                .iter()
                .map(|&g| CheckGroup {
                    members: &members[g],
                    commitment: &commitments[g],
                    claims: &claims[g],
                })
                .collect();
            pcs.verify_batch(&groups, openings, &mut new_transcript(b"together"))
        };
        let every = [0, 1, 2, 3, 4];
        let o = open_with(&pcs, &datas, &every, &opened).unwrap();
        verify_with(&pcs, &every, &commitments, &refs_c, &o).unwrap();
        assert_eq!(o.len(), 1);
        assert_eq!(pcs.class_vars(&members).unwrap(), [(12, 7)]);
        assert!(matches!(&o[0].proofs[..], [TreeProof::Many { trees, .. }] if trees.len() == 5));
        // Each tree opened apart: more bytes, and its own proof per tree.
        let apart = WhirPcs::new(WhirParams {
            batch: false,
            ..params.clone()
        });
        let mut apart_datas = Vec::new();
        for r in &refs {
            apart_datas.push(apart.commit(r).unwrap().1);
        }
        let oa = open_with(&apart, &apart_datas, &every, &opened).unwrap();
        verify_with(&apart, &every, &commitments, &refs_c, &oa).unwrap();
        assert_eq!(oa[0].proofs.len(), 5);
        println!(
            "five commitments: {} B together, {} B apart",
            pcs.opening_bytes(&o[0]),
            apart.opening_bytes(&oa[0])
        );
        assert!(pcs.opening_bytes(&o[0]) < apart.opening_bytes(&oa[0]));
        // The data kept or made again: the same bytes.
        let bytes = |o: &WhirOpening| serde_json::to_vec(o).unwrap();
        for min in [0, usize::MAX] {
            let lean = WhirPcs::new(params.clone()).with_recommit_min(min);
            let ds: Vec<Arc<WhirData>> = refs
                .iter()
                .map(|r| lean.commit_lean(r).unwrap().1)
                .collect();
            let ol = open_with(&lean, &ds, &every, &opened).unwrap();
            assert_eq!(bytes(&ol[0]), bytes(&o[0]), "recommit from {min}");
        }
        let refused = |r: Result<()>, what: &str, why: &str| {
            assert!(
                matches!(&r, Err(PcsError::Rejected(m)) if m.contains(why)),
                "{what}: {r:?}"
            );
        };
        // A forged value: a claim on `d` of another value.
        let wrong = Claim::new(
            "t",
            claims[3][0].1.point.clone(),
            claims[3][0].1.value + EF::ONE,
        );
        let mut bad = refs_c.clone();
        bad[3][0].1 = &wrong;
        refused(
            verify_with(&pcs, &every, &commitments, &bad, &o),
            "a forged value",
            "not the committed",
        );
        // The roots of `c` and `d` swapped.
        let mut swapped = commitments.clone();
        swapped.swap(2, 3);
        refused(
            verify_with(&pcs, &every, &swapped, &refs_c, &o),
            "roots swapped",
            "WHIR",
        );
        // A commitment dropped by the verifier, and by the prover.
        let four = [0, 1, 2, 4];
        refused(
            verify_with(&pcs, &four, &commitments, &refs_c, &o),
            "dropped by the verifier",
            "commitments for",
        );
        let o4 = open_with(&pcs, &datas, &four, &opened).unwrap();
        refused(
            verify_with(&pcs, &every, &commitments, &refs_c, &o4),
            "dropped by the prover",
            "commitments for",
        );
        // A claim on `d` moved to `c`: the verifier refuses it at the shape of the
        // opening, and at the values of `c`'s boxes when the prover moves it too.
        let mut moved = refs_c.clone();
        let on_d = moved[3].pop().unwrap();
        moved[2].push(on_d);
        refused(
            verify_with(&pcs, &every, &commitments, &moved, &o),
            "a claim moved",
            "one value per box",
        );
        let mut moved_owned = owned.clone();
        let on_d = moved_owned[3].pop().unwrap();
        moved_owned[2].push(on_d);
        let moved_opened: Vec<Vec<Opened<'_, F, EF>>> = moved_owned
            .iter()
            .map(|g| {
                g.iter()
                    .map(|(j, claim, tensor)| Opened {
                        member: *j,
                        claim,
                        tensor,
                    })
                    .collect()
            })
            .collect();
        let om = open_with(&pcs, &datas, &every, &moved_opened).unwrap();
        refused(
            verify_with(&pcs, &every, &commitments, &moved, &om),
            "a claim moved by the prover",
            "not the committed",
        );
        // A prover which opens `c` with the data of `d`, so that the claim on `d` is
        // `c`'s too: the sums and the batches hold, and WHIR refuses `d`'s rows under
        // `c`'s root.
        let mut forged = datas.clone();
        forged[2] = datas[3].clone();
        let both: Vec<Vec<OwnedClaim>> = vec![
            owned[0].clone(),
            owned[1].clone(),
            owned[3].clone(),
            owned[3].clone(),
            owned[4].clone(),
        ];
        let both_opened: Vec<Vec<Opened<'_, F, EF>>> = both
            .iter()
            .map(|g| {
                g.iter()
                    .map(|(j, claim, tensor)| Opened {
                        member: *j,
                        claim,
                        tensor,
                    })
                    .collect()
            })
            .collect();
        let of = open_with(&pcs, &forged, &every, &both_opened).unwrap();
        let mut as_c = refs_c.clone();
        as_c[2] = refs_c[3].clone();
        refused(
            verify_with(&pcs, &every, &commitments, &as_c, &of),
            "c opened with the data of d",
            "WHIR",
        );
        // A prover whose stacks of `b`, made again from its members, are not the
        // committed ones: the claims, the batches and the move hold on the changed
        // stacks, and WHIR refuses, at the committed codewords' rows.
        let mut changed = tensors.clone();
        changed[1][2].evals_mut()[7] += F::ONE;
        let changed_claims: Vec<Vec<(usize, Claim<EF>)>> = changed
            .iter()
            .map(|ts| {
                ts.iter()
                    .enumerate()
                    .map(|(j, t)| (j, claim_on(t, &mut rng)))
                    .collect()
            })
            .collect();
        let changed_owned = opened_of(&changed_claims, &changed);
        let changed_opened: Vec<Vec<Opened<'_, F, EF>>> = changed_owned
            .iter()
            .map(|g| {
                g.iter()
                    .map(|(j, claim, tensor)| Opened {
                        member: *j,
                        claim,
                        tensor,
                    })
                    .collect()
            })
            .collect();
        let changed_all: Vec<Vec<&Tensor<F>>> =
            changed.iter().map(|g| g.iter().collect()).collect();
        let groups: Vec<OpenGroup<'_, Arc<WhirData>, Tensor<F>, F, EF>> = every
            .iter()
            .map(|&g| OpenGroup {
                data: &datas[g],
                members: &members[g],
                tensors: Some(&changed_all[g]),
                claims: &changed_opened[g],
            })
            .collect();
        let oc = pcs
            .open_batch(&groups, &mut new_transcript(b"together"))
            .unwrap();
        let changed_refs: Vec<Vec<(usize, &Claim<EF>)>> = changed_claims
            .iter()
            .map(|g| g.iter().map(|(j, c)| (*j, c)).collect())
            .collect();
        refused(
            verify_with(&pcs, &every, &commitments, &changed_refs, &oc),
            "the stacks of b changed",
            "WHIR",
        );
    }

    /// `commit_lean` and `open_members`, with WHIR's data kept or made again at the
    /// opening (`recommit`), give the roots and the openings of `commit` and `open`,
    /// byte for byte, over several stacks; the lean data opened without the members,
    /// or with other members, is refused.
    #[test]
    fn lean_is_the_same_proof() {
        let mut rng = SmallRng::seed_from_u64(17);
        let params = WhirParams {
            max_stack: 10,
            ..WhirParams::default()
        };
        let tensors = [
            rand_tensor(&mut rng, &[("t", 40), ("e", 96)], true),
            rand_tensor(&mut rng, &[("k", 3000)], true),
            rand_tensor(&mut rng, &[("x", 20)], false),
        ];
        let refs: Vec<(&Tensor<F>, bool)> = tensors.iter().zip([true, true, false]).collect();
        let all: Vec<&Tensor<F>> = tensors.iter().collect();
        let members: Vec<Member> = refs
            .iter()
            .map(|(t, z)| Member::new(t.layout().clone(), *z))
            .collect();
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
        let pcs = WhirPcs::new(params.clone());
        let (c, data) = pcs.commit(&refs).unwrap();
        let reference = pcs
            .open(&data, &members, &opened, &mut new_transcript(b"s"))
            .unwrap();
        let bytes = |o: &WhirOpening| serde_json::to_vec(o).unwrap();
        for recommit in [false, true] {
            let min = if recommit { 0 } else { usize::MAX };
            let lean = WhirPcs::new(params.clone()).with_recommit_min(min);
            let (cl, dl) = lean.commit_lean(&refs).unwrap();
            assert_eq!(cl, c, "recommit {recommit}");
            let opening = lean
                .open_members(&dl, &members, &all, &opened, &mut new_transcript(b"s"))
                .unwrap();
            assert_eq!(bytes(&opening), bytes(&reference), "recommit {recommit}");
            let refs_c: Vec<(usize, &Claim<EF>)> = claims.iter().map(|(j, cl)| (*j, cl)).collect();
            lean.verify(&members, &c, &refs_c, &opening, &mut new_transcript(b"s"))
                .unwrap();
            assert!(
                lean.open(&dl, &members, &opened, &mut new_transcript(b"s"))
                    .is_err()
            );
            assert!(
                lean.open_members(&dl, &members, &all[..2], &opened, &mut new_transcript(b"s"))
                    .is_err()
            );
        }
        // Under `recommit`, a member changed after the commitment is refused at the
        // stack it moves.
        let lean = WhirPcs::new(params).with_recommit_min(0);
        let (_, dl) = lean.commit_lean(&refs).unwrap();
        let mut moved = tensors[1].clone();
        moved.evals_mut()[0] += F::ONE;
        let other = [&tensors[0], &moved, &tensors[2]];
        let r = lean.open_members(&dl, &members, &other, &opened, &mut new_transcript(b"s"));
        assert!(matches!(r, Err(PcsError::Commit(m)) if m.contains("another root")));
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
        let Tree::One(part) = &mut forged.trees[0] else {
            panic!("a tree of one stack")
        };
        part.stack.as_mut().unwrap().evals_mut()[0] += F::ONE;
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
}
