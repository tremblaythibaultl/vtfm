//! The prover and the verifier of a graph (plan, Sections 3.2 and 5), and the claim
//! manager between them. Both walk the graph in the same order, which is fixed by
//! the graph alone:
//!
//! 1. bind the statement, i.e. the description of the graph, the commitments to the
//!    inputs and the parameters with their members, the public values and a digest
//!    of the public outputs, then the one commitment to the advice, so that every
//!    later challenge follows them;
//! 2. prove the constraints: the lookup instances, each of which samples its own
//!    challenges, then the zero-checks and the vanishing products in their order;
//! 3. put a claim on each output at a random point;
//! 4. sweep the nodes from the last to the first. The claims on a node are batched
//!    into one by the `batch` driver when there are several; the claim on a derived
//!    node is reduced through its edge to claims on its inputs; the claim on a
//!    committed node is kept for its opening, a committed derived node being both
//!    opened and reduced through; a committed node which no edge defines keeps all
//!    its claims unbatched, since its opening batches them (M8); a claim on a mask
//!    is evaluated by the verifier;
//! 5. open the kept claims, one opening per commitment they reach, the claims on a
//!    public value being evaluated by the verifier.
//!
//! Since a node's consumers come after it, the sweep reaches a node once all its
//! claims are known. The prover times every step and adds it to the cost sheet.

use std::collections::BTreeMap;
use std::time::Instant;

use crate::hash::ByteHash;
use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_symmetric::CryptographicHasher;
use serde::{Deserialize, Serialize};

use super::cost::{Cost, CostSheet};
use super::graph::{Constraint, Edge, Graph, Id, Kind, Node};
use super::witness::{Witness, evaluate};
use super::{GkrError, Result};
use crate::logup::instance::{self as lookup, InstanceProof};
use crate::pcs::{Member, Opened, Pcs};
use crate::poly::{Axis, EF, F, Layout, Tensor, eq_eval};
use crate::sumcheck::batch::{self, BatchProof};
use crate::sumcheck::hadamard::{self, HadamardProof, HadamardShape};
use crate::sumcheck::matmul::{self, MatmulProof, MatmulShape, Operand};
use crate::sumcheck::tree::{self, ProductProof, ProductShape, ProductTree, reduce_sum};
use crate::sumcheck::zerocheck::{self, ZeroCheckProof, ZeroCheckShape};
use crate::sumcheck::{Claim, Transcript};

/// One message of the proof, in the order of the walk.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Step {
    ZeroCheck(ZeroCheckProof<F, EF>),
    Product(ProductProof<F, EF>),
    Lookup(InstanceProof<F, EF>),
    Batch(BatchProof<F, EF>),
    /// The values of the terms of a linear edge at the claim's point.
    Linear(Vec<EF>),
    Hadamard(HadamardProof<F, EF>),
    /// The values of the output of each group of instances, and their products.
    Matmul(Vec<EF>, Vec<MatmulProof<F, EF>>),
    /// The multiplicities of each witness of a batch at the point of the claim on
    /// their sum, which a lookup instance of the batch makes.
    Multiplicities(Vec<EF>),
}

impl Step {
    /// Extension elements the step carries.
    pub fn len(&self) -> usize {
        match self {
            Step::ZeroCheck(p) => p.len(),
            Step::Product(p) => p.len(),
            Step::Lookup(p) => p.len(),
            Step::Batch(p) => p.len(),
            Step::Linear(v) => v.len(),
            Step::Hadamard(p) => p.len(),
            Step::Matmul(v, p) => v.len() + p.iter().map(MatmulProof::len).sum::<usize>(),
            Step::Multiplicities(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn kind(&self) -> &'static str {
        match self {
            Step::ZeroCheck(_) => "zerocheck",
            Step::Product(_) => "product",
            Step::Lookup(_) => "lookup",
            Step::Batch(_) => "batch",
            Step::Linear(_) => "linear",
            Step::Hadamard(_) => "hadamard",
            Step::Matmul(..) => "matmul",
            Step::Multiplicities(_) => "multiplicities",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Proof<C, O> {
    /// The commitment to the advice, one group of every advice node in node order,
    /// when the graph has advice; under masks (M11), with the pads last.
    pub advice: Option<C>,
    pub steps: Vec<Step>,
    /// One opening per commitment which a kept claim reaches, the statement's
    /// commitments in their order and the advice last.
    pub openings: Vec<O>,
    /// A masked proof (M11): the messages under their pads, in place of the steps,
    /// and the end which proves their relations, in place of the openings.
    pub zk: Option<Masked<C, O>>,
}

/// The masked part of a proof (M11): the messages as sent, the grinding witnesses,
/// and the end.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Masked<C, O> {
    pub messages: Vec<EF>,
    pub pows: Vec<F>,
    pub finish: crate::zk::finish::Finish<C, O>,
}

/// The proof under a commitment scheme.
pub type ProofOf<P> = Proof<<P as Pcs<F, EF>>::Commitment, <P as Pcs<F, EF>>::Opening>;

/// A commitment to a group of named tensors, as the verifier holds it.
#[derive(Clone, Debug, PartialEq)]
pub struct Committed<C> {
    pub commitment: C,
    pub members: Vec<(String, Member)>,
}

impl<C> Committed<C> {
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.members.iter().map(|(n, _)| n.as_str())
    }

    pub fn member_layouts(&self) -> Vec<Member> {
        self.members.iter().map(|(_, m)| m.clone()).collect()
    }
}

/// A commitment made outside a proof, e.g. the parameters under `com_W` or the
/// cache under `com_KV`, with what the prover keeps to open it.
pub struct Known<P: Pcs<F, EF>> {
    pub committed: Committed<P::Commitment>,
    pub data: P::ProverData,
}

impl<P: Pcs<F, EF>> Known<P> {
    /// One commitment to named tensors, each zero off its real positions.
    pub fn commit(pcs: &P, tensors: &[(&str, &Tensor<F>)]) -> crate::pcs::Result<Self> {
        let members: Vec<(&Tensor<F>, bool)> = tensors.iter().map(|&(_, t)| (t, true)).collect();
        Self::named(tensors, pcs.commit(&members)?)
    }

    /// `commit` under the domain tag `tag` (`Pcs::commit_tagged`), for a commitment
    /// made once and remade by the provers which open it.
    pub fn commit_tagged(
        pcs: &P,
        tag: &str,
        tensors: &[(&str, &Tensor<F>)],
    ) -> crate::pcs::Result<Self> {
        let members: Vec<(&Tensor<F>, bool)> = tensors.iter().map(|&(_, t)| (t, true)).collect();
        Self::named(tensors, pcs.commit_tagged(tag, &members)?)
    }

    fn named(
        tensors: &[(&str, &Tensor<F>)],
        (commitment, data): (P::Commitment, P::ProverData),
    ) -> crate::pcs::Result<Self> {
        Ok(Self {
            committed: Committed {
                commitment,
                members: tensors
                    .iter()
                    .map(|&(n, t)| (n.to_string(), Member::new(t.layout().clone(), true)))
                    .collect(),
            },
            data,
        })
    }
}

/// What the verifier knows: the commitments to the inputs and the parameters, the
/// public inputs it holds and evaluates itself, and the public outputs.
#[derive(Clone, Debug)]
pub struct Public<C> {
    pub groups: Vec<Committed<C>>,
    pub values: BTreeMap<String, Tensor<F>>,
    pub outputs: BTreeMap<String, Tensor<F>>,
}

/// Named tensors: the public values or the outputs of a statement.
pub type Values = BTreeMap<String, Tensor<F>>;

/// The public values and the outputs of one witness of a proof.
pub type Statement<'a> = (&'a Values, &'a Values);

/// The sizes of a proof, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProofSize {
    /// The sumcheck messages and the values, 16 bytes per extension element.
    pub messages: usize,
    pub commitments: usize,
    pub openings: usize,
}

impl ProofSize {
    pub fn total(&self) -> usize {
        self.messages + self.commitments + self.openings
    }
}

impl<C, O> Proof<C, O> {
    pub fn size<P: Pcs<F, EF, Commitment = C, Opening = O>>(&self, pcs: &P) -> ProofSize {
        let mut size = ProofSize {
            messages: 16 * self.steps.iter().map(Step::len).sum::<usize>(),
            commitments: self.advice.iter().map(|c| pcs.commitment_bytes(c)).sum(),
            openings: self.openings.iter().map(|o| pcs.opening_bytes(o)).sum(),
        };
        if let Some(z) = &self.zk {
            size.messages += 16 * (z.messages.len() + z.finish.messages.len()) + 8 * z.pows.len();
            size.commitments += pcs.commitment_bytes(&z.finish.masks);
            size.openings += z
                .finish
                .openings
                .iter()
                .map(|o| pcs.opening_bytes(o))
                .sum::<usize>();
        }
        size
    }

    /// The steps and the bytes of the sumcheck messages, per kind of step.
    pub fn messages_by_kind(&self) -> BTreeMap<&'static str, (usize, usize)> {
        let mut out = BTreeMap::new();
        for s in &self.steps {
            let e: &mut (usize, usize) = out.entry(s.kind()).or_default();
            e.0 += 1;
            e.1 += 16 * s.len();
        }
        out
    }
}

pub(super) fn digest(bytes: &[u8]) -> [u8; 32] {
    ByteHash.hash_iter_slices([bytes])
}

pub(super) fn values_digest(t: &Tensor<F>) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(8 * t.evals().len());
    for v in t.evals() {
        bytes.extend_from_slice(&v.as_canonical_u64().to_le_bytes());
    }
    digest(&bytes)
}

/// The claims on every node, as the walk produces them. The sweep discharges the
/// nodes from the last to the first, so that a claim on a node it has passed would
/// never be discharged: such a claim is refused, and every list is empty at the end.
pub(super) struct Claims<'g> {
    graph: &'g Graph,
    by_node: Vec<Vec<Claim<EF>>>,
    /// The nodes below this one are still to be swept.
    limit: Id,
}

impl<'g> Claims<'g> {
    pub(super) fn new(graph: &'g Graph) -> Self {
        Self {
            graph,
            by_node: vec![Vec::new(); graph.nodes.len()],
            limit: graph.nodes.len(),
        }
    }

    fn add(&mut self, claim: Claim<EF>) -> Result<()> {
        let id = self
            .graph
            .id(&claim.tensor)
            .ok_or_else(|| GkrError::Graph(format!("a claim on no node: {}", claim.tensor)))?;
        if id >= self.limit {
            return Err(GkrError::Rejected(format!(
                "a claim on {}, which the sweep has passed",
                claim.tensor
            )));
        }
        let n = self.graph.nodes[id].layout.num_variables();
        if claim.point.len() != n {
            return Err(GkrError::Rejected(format!(
                "a claim on {} of {} coordinates for {n} variables",
                claim.tensor,
                claim.point.len()
            )));
        }
        self.by_node[id].push(claim);
        Ok(())
    }

    fn extend(&mut self, claims: impl IntoIterator<Item = Claim<EF>>) -> Result<()> {
        claims.into_iter().try_for_each(|c| self.add(c))
    }

    /// The claims on node `id`, which the sweep reaches: no claim on it is taken after.
    fn take(&mut self, id: Id) -> Vec<Claim<EF>> {
        self.limit = id;
        std::mem::take(&mut self.by_node[id])
    }

    fn check_empty(&self) -> Result<()> {
        match self.by_node.iter().position(|c| !c.is_empty()) {
            None => Ok(()),
            Some(i) => Err(GkrError::Rejected(format!(
                "a claim on {} left after the sweep",
                self.graph.nodes[i].name
            ))),
        }
    }
}

/// The input's point of a claim on a relabeled tensor.
pub(super) fn relabel_point(
    n_in: usize,
    vars: &[usize],
    fixed: &[(usize, bool)],
    point: &[EF],
) -> Vec<EF> {
    let mut out = vec![EF::ZERO; n_in];
    for (&v, &r) in vars.iter().zip(point) {
        out[v] = r;
    }
    for &(v, b) in fixed {
        out[v] = EF::from_bool(b);
    }
    out
}

/// A verifier error with the relation it comes from.
pub(super) fn named(what: &str, e: impl Into<GkrError>) -> GkrError {
    GkrError::Rejected(format!("{what}: {}", e.into()))
}

/// The groups of a product's instances: `(first instance, log size)`, the binary
/// decomposition of the real count from the largest group, or one group of the
/// padded count when the count is a power of two or there is no instance axis.
pub(super) fn instance_groups(graph: &Graph, a: Id, a_op: &Operand) -> Option<Vec<(usize, usize)>> {
    let axis = graph.nodes[a].layout.axis(a_op.instance.as_deref()?).ok()?;
    if axis.is_full() {
        return None;
    }
    let mut groups = Vec::new();
    let mut start = 0;
    for k in (0..axis.log).rev() {
        if (axis.size >> k) & 1 == 1 {
            groups.push((start, k));
            start += 1 << k;
        }
    }
    Some(groups)
}

/// A tensor whose leading axis is cut to `[start, start + 2^k)`.
pub(super) fn slice_leading(t: &Tensor<F>, start: usize, k: usize) -> Result<Tensor<F>> {
    let layout = group_layout(t.layout(), k);
    let stride = t.layout().len() >> t.layout().axes()[0].log;
    let evals = t.evals()[start * stride..(start + (1 << k)) * stride].to_vec();
    Ok(Tensor::new(layout, evals)?)
}

fn group_layout(layout: &Layout, k: usize) -> Layout {
    let mut axes = layout.axes().to_vec();
    axes[0] = Axis::new(&axes[0].name, 1 << k);
    Layout::from_axes(axes).expect("the same names")
}

/// The top bits of the first instance of a group, as field elements.
pub(super) fn prefix(start: usize, k: usize, log: usize) -> Vec<EF> {
    let bits = log - k;
    (0..bits)
        .map(|b| EF::from_bool((start >> (log - 1 - b)) & 1 == 1))
        .collect()
}

pub(super) fn with_prefix(op: &Operand, prefix: &[EF], point: Vec<EF>) -> Vec<EF> {
    if op.instance.is_some() {
        [prefix, &point].concat()
    } else {
        point
    }
}

pub(super) fn group_shape(
    graph: &Graph,
    node: &Node,
    edge: &Edge,
    k: usize,
) -> Result<MatmulShape> {
    let Edge::Matmul {
        a, b, a_op, b_op, ..
    } = edge
    else {
        unreachable!()
    };
    let la = group_layout(&graph.nodes[*a].layout, k);
    let lb = if b_op.instance.is_some() {
        group_layout(&graph.nodes[*b].layout, k)
    } else {
        graph.nodes[*b].layout.clone()
    };
    let out = group_layout(&node.layout, k);
    Ok(MatmulShape::new(
        &la,
        a_op.clone(),
        &lb,
        b_op.clone(),
        &out,
    )?)
}

pub(super) fn zero_shape(
    graph: &Graph,
    layout: &Layout,
    terms: &[(Id, F)],
) -> Result<ZeroCheckShape<F>> {
    let named: Vec<(&str, F)> = terms
        .iter()
        .map(|&(i, c)| (graph.nodes[i].name.as_str(), c))
        .collect();
    Ok(ZeroCheckShape::new(layout, &named)?)
}

pub(super) fn product_shape(graph: &Graph, leaves: Id, axis: &str) -> Result<ProductShape> {
    let n = &graph.nodes[leaves];
    Ok(ProductShape::new(
        &n.layout,
        axis,
        &n.name,
        &format!("{}/product", n.name),
    )?)
}

pub(super) fn hadamard_shape(graph: &Graph, node: &Node, a: Id, b: Id) -> Result<HadamardShape> {
    Ok(HadamardShape::new(
        &node.layout,
        &graph.nodes[b].layout,
        &node.name,
        &graph.nodes[a].name,
        &graph.nodes[b].name,
    )?)
}

/// Where the verifier finds an input or a parameter: member `j` of commitment `g`,
/// or a public value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Member(usize, usize),
    Value,
}

/// Where every input and parameter of the graph is: in exactly one commitment, as a
/// member of the same real positions and zero off them, or among the public values,
/// zero off its real positions too.
pub(super) fn sources<C>(
    graph: &Graph,
    groups: &[&Committed<C>],
    values: &BTreeMap<String, Tensor<F>>,
) -> Result<Vec<Option<Source>>> {
    let mut by_name: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for (g, c) in groups.iter().enumerate() {
        for (j, name) in c.names().enumerate() {
            if by_name.insert(name, (g, j)).is_some() || values.contains_key(name) {
                return Err(GkrError::Rejected(format!("{name} is committed twice")));
            }
        }
    }
    let mut out = vec![None; graph.nodes.len()];
    for (i, n) in graph.nodes.iter().enumerate() {
        if !matches!(n.kind, Kind::Input | Kind::Param) {
            continue;
        }
        let compatible = |l: &Layout| {
            l.num_variables() == n.layout.num_variables() && l.same_real_positions(&n.layout)
        };
        if let Some(v) = values.get(&n.name) {
            if !compatible(v.layout()) {
                return Err(GkrError::Rejected(format!(
                    "the public value {} has another layout",
                    n.name
                )));
            }
            let mask = n.layout.mask_table::<F>();
            if v.evals()
                .iter()
                .zip(&mask)
                .any(|(x, m)| m.is_zero() && !x.is_zero())
            {
                return Err(GkrError::Rejected(format!(
                    "the public value {} is nonzero off its real positions",
                    n.name
                )));
            }
            out[i] = Some(Source::Value);
            continue;
        }
        let &(g, j) = by_name
            .get(n.name.as_str())
            .ok_or_else(|| GkrError::Rejected(format!("no commitment to {}", n.name)))?;
        let m = &groups[g].members[j].1;
        if !m.zero_padded || !compatible(&m.layout) {
            return Err(GkrError::Rejected(format!(
                "{} is committed with another layout",
                n.name
            )));
        }
        out[i] = Some(Source::Member(g, j));
    }
    Ok(out)
}

/// A digest of the members of a commitment, which the transcript binds with it.
fn members_digest(members: &[(String, Member)]) -> [u8; 32] {
    let mut bytes = Vec::new();
    let mut field = |b: &[u8]| {
        bytes.extend_from_slice(&(b.len() as u64).to_le_bytes());
        bytes.extend_from_slice(b);
    };
    for (name, m) in members {
        field(name.as_bytes());
        field(m.layout.describe().as_bytes());
        field(&[u8::from(m.zero_padded)]);
    }
    digest(&bytes)
}

/// The statement's part of the transcript: the graph, the commitments to the inputs
/// and the parameters with their members, then the number of witnesses and the
/// public values and the outputs of each.
pub(super) fn bind_statement<P, T>(
    graph: &Graph,
    pcs: &P,
    groups: &[&Committed<P::Commitment>],
    statements: &[Statement<'_>],
    t: &mut T,
) -> Result<()>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    t.observe_label(&digest(graph.describe().as_bytes()));
    t.observe_label(pcs.describe().as_bytes());
    t.observe_base(F::from_u64(groups.len() as u64));
    for c in groups {
        t.observe_label(&members_digest(&c.members));
        pcs.observe(&c.commitment, t);
    }
    t.observe_base(F::from_u64(statements.len() as u64));
    for (values, outputs) in statements {
        t.observe_base(F::from_u64(values.len() as u64));
        for (name, v) in values.iter() {
            t.observe_label(name.as_bytes());
            t.observe_label(&values_digest(v));
        }
        for &o in &graph.outputs {
            let n = &graph.nodes[o];
            let v = outputs
                .get(&n.name)
                .ok_or_else(|| GkrError::Rejected(format!("no value for the output {}", n.name)))?;
            if v.layout() != &n.layout {
                return Err(GkrError::Rejected(format!(
                    "the output {} has another layout",
                    n.name
                )));
            }
            t.observe_label(&values_digest(v));
        }
    }
    Ok(())
}

/// The members of the statement's own commitment: every input and parameter which
/// is neither in a commitment made outside the proof nor a public value.
pub(super) fn fresh_members(
    graph: &Graph,
    known: &[&Committed<impl Sized>],
    values: &[&str],
) -> Vec<Id> {
    graph
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| {
            matches!(n.kind, Kind::Input | Kind::Param)
                && !values.contains(&n.name.as_str())
                && !known.iter().any(|k| k.names().any(|m| m == n.name))
        })
        .map(|(i, _)| i)
        .collect()
}

/// The statement of a witness: one commitment to its inputs and parameters, and its
/// outputs, which the verifier is given.
pub fn statement<P: Pcs<F, EF>>(
    graph: &Graph,
    pcs: &P,
    witness: &Witness,
) -> Result<Public<P::Commitment>> {
    let values = evaluate(graph, &witness.values, false, &mut CostSheet::default())?;
    let ids = fresh_members(graph, &[] as &[&Committed<()>], &[]);
    let mut groups = Vec::new();
    if !ids.is_empty() {
        let tensors: Vec<(&str, &Tensor<F>)> = ids
            .iter()
            .map(|&i| (graph.nodes[i].name.as_str(), &values[i]))
            .collect();
        groups.push(commit_statement(pcs, &tensors)?.committed);
    }
    let outputs = graph
        .outputs
        .iter()
        .map(|&o| (graph.nodes[o].name.clone(), values[o].clone()))
        .collect();
    Ok(Public {
        groups,
        values: BTreeMap::new(),
        outputs,
    })
}

/// The statement's own commitment to its inputs and parameters: under masks (M11),
/// a published one, which a masked verifier lays out as it lays out every
/// commitment of the statement.
pub(super) fn commit_statement<P: Pcs<F, EF>>(
    pcs: &P,
    tensors: &[(&str, &Tensor<F>)],
) -> crate::pcs::Result<Known<P>> {
    if pcs.masked() {
        Known::commit_tagged(pcs, "statement", tensors)
    } else {
        Known::commit(pcs, tensors)
    }
}

pub(super) struct Timer<'s> {
    pub(super) sheet: &'s mut CostSheet,
}

impl Timer<'_> {
    fn add(&mut self, node: (&str, &str), kind: &str, start: Instant, mut cost: Cost) {
        cost.seconds += start.elapsed().as_secs_f64();
        self.sheet.add(node.0, node.1, kind, &cost);
    }
}

/// The proof of a complete witness, and the cost sheet of the prover: the
/// structural counts of the graph with the times and the measured counts added.
pub fn prove<P, T>(
    graph: &Graph,
    pcs: &P,
    witness: &Witness,
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    prove_with(graph, pcs, witness, &[], &[], t)
}

/// `prove` with the commitments of some inputs and parameters made beforehand, in
/// `known`, and some inputs public, in `values`, which the verifier holds: the
/// others are committed here, in one commitment, as `statement` commits them.
pub fn prove_with<P, T>(
    graph: &Graph,
    pcs: &P,
    witness: &Witness,
    known: &[&Known<P>],
    values: &[&str],
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    prove_bound(graph, pcs, &[witness], known, values, HONEST, t)
}

/// `prove_with` of several witnesses of one graph in one proof: the statement of
/// each, i.e. its public values and outputs, is bound after the commitments they
/// share, the advice of all of them is one commitment, their constraints and sweeps
/// follow each other on the transcript, and each commitment is opened once at the
/// claims of all of them (M8). Every input and parameter is in `known` or public,
/// since the witnesses share no commitment of their own.
pub fn prove_batch<P, T>(
    graph: &Graph,
    pcs: &P,
    witnesses: &[&Witness],
    known: &[&Known<P>],
    values: &[&str],
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    prove_bound(graph, pcs, witnesses, known, values, HONEST, t)
}

/// What a forging prover changes, for the soundness tests: the public values it
/// binds, rather than the witnesses', and an amount it moves from the first
/// witness's share of the multiplicities of each lookup instance to the second's.
#[derive(Clone, Copy)]
pub(super) struct Forge<'a> {
    pub(super) bound: Option<&'a [Values]>,
    pub(super) shift: EF,
}

pub(super) const HONEST: Forge<'static> = Forge {
    bound: None,
    shift: EF::ZERO,
};

/// `prove_batch` under a forgery, `HONEST` for the honest prover.
pub(super) fn prove_bound<P, T>(
    graph: &Graph,
    pcs: &P,
    witnesses: &[&Witness],
    known: &[&Known<P>],
    values: &[&str],
    forge: Forge<'_>,
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    if witnesses.is_empty() {
        return Err(GkrError::Graph("a proof of no witness".into()));
    }
    if pcs.masked() {
        return super::zk::prove_masked(graph, pcs, witnesses, known, values, forge, t);
    }
    let mut sheet = graph.counts.clone();
    let start = Instant::now();
    let values_of: Vec<Vec<Tensor<F>>> = witnesses
        .iter()
        .map(|w| evaluate(graph, &w.values, false, &mut sheet))
        .collect::<Result<_>>()?;
    sheet.add(
        "proof: witness",
        "derived tensors",
        "evaluate",
        &Cost::time(start.elapsed().as_secs_f64()),
    );
    let mut timer = Timer { sheet: &mut sheet };

    // 1. The statement and the commitments.
    let known_c: Vec<&Committed<P::Commitment>> = known.iter().map(|k| &k.committed).collect();
    let fresh = fresh_members(graph, &known_c, values);
    if witnesses.len() > 1 && !fresh.is_empty() {
        return Err(GkrError::Graph(format!(
            "a batch of {} witnesses with inputs of their own, {}",
            witnesses.len(),
            graph.nodes[fresh[0]].name
        )));
    }
    let fresh_group = if fresh.is_empty() {
        None
    } else {
        let s = Instant::now();
        let tensors: Vec<(&str, &Tensor<F>)> = fresh
            .iter()
            .map(|&i| (graph.nodes[i].name.as_str(), &values_of[0][i]))
            .collect();
        let k = Known::commit(pcs, &tensors)?;
        spread(
            &mut timer,
            graph,
            &fresh,
            "commit",
            s.elapsed().as_secs_f64(),
            false,
        );
        Some(k)
    };
    let mut groups: Vec<&Committed<P::Commitment>> = known_c.clone();
    let mut datas: Vec<&P::ProverData> = known.iter().map(|k| &k.data).collect();
    if let Some(k) = &fresh_group {
        groups.push(&k.committed);
        datas.push(&k.data);
    }
    let mut statements = Vec::with_capacity(witnesses.len());
    for (q, vs) in values_of.iter().enumerate() {
        let public_values: BTreeMap<String, Tensor<F>> = match forge.bound {
            Some(b) => b[q].clone(),
            None => values
                .iter()
                .map(|&name| {
                    let id = graph
                        .id(name)
                        .ok_or_else(|| GkrError::Graph(format!("no public value {name}")))?;
                    Ok((name.to_string(), vs[id].clone()))
                })
                .collect::<Result<_>>()?,
        };
        let outputs: BTreeMap<String, Tensor<F>> = graph
            .outputs
            .iter()
            .map(|&o| (graph.nodes[o].name.clone(), vs[o].clone()))
            .collect();
        statements.push((public_values, outputs));
    }
    let mut source = Vec::new();
    for (public_values, _) in &statements {
        source = sources(graph, &groups, public_values)?;
    }
    let refs: Vec<_> = statements.iter().map(|(v, o)| (v, o)).collect();
    bind_statement(graph, pcs, &groups, &refs, t)?;
    let mut proof = Proof {
        advice: None,
        steps: Vec::new(),
        openings: Vec::new(),
        zk: None,
    };
    let advice: Vec<Id> = (0..graph.nodes.len())
        .filter(|&i| graph.nodes[i].kind.is_advice())
        .collect();
    let advice_members = advice_members(graph, &advice, witnesses.len());
    let advice_data = if advice.is_empty() {
        None
    } else {
        let s = Instant::now();
        let tensors: Vec<(&Tensor<F>, bool)> = values_of
            .iter()
            .flat_map(|vs| {
                advice
                    .iter()
                    .map(move |&i| (&vs[i], graph.nodes[i].kind.zero_padded()))
            })
            .collect();
        let (c, d) = pcs.commit(&tensors)?;
        crate::profile!(
            "commit group=advice members={} s={:.6}",
            tensors.len(),
            s.elapsed().as_secs_f64()
        );
        pcs.observe(&c, t);
        proof.advice = Some(c);
        spread(
            &mut timer,
            graph,
            &advice,
            "commit",
            s.elapsed().as_secs_f64(),
            true,
        );
        Some(d)
    };

    // 2. The lookups of all the witnesses, then the rest of 2. to 4. per witness.
    let mut claims: Vec<Claims<'_>> = values_of.iter().map(|_| Claims::new(graph)).collect();
    prove_lookups(
        graph,
        &values_of,
        &mut claims,
        forge.shift,
        &mut proof.steps,
        &mut timer,
        t,
    )?;
    let mut kept = Vec::with_capacity(witnesses.len());
    for (vs, c) in values_of.iter().zip(claims) {
        kept.push(prove_part(graph, vs, c, &mut proof.steps, &mut timer, t)?);
    }

    // 5. The openings: one per commitment which a kept claim reaches, the public
    // values being the verifier's; the advice of witness `q` is the `q`-th run of
    // the members of the advice.
    type OnGroup<'v> = Vec<(usize, &'v Tensor<F>, Claim<EF>)>;
    let mut on_group: Vec<OnGroup<'_>> = vec![Vec::new(); groups.len()];
    let mut on_advice: Vec<(usize, &Tensor<F>, Claim<EF>)> = Vec::new();
    let mut opened_ids: Vec<Vec<Id>> = vec![Vec::new(); groups.len()];
    let mut advice_ids: Vec<Id> = Vec::new();
    for (q, part) in kept.into_iter().enumerate() {
        for (i, claim) in part {
            let tensor = &values_of[q][i];
            match source[i] {
                Some(Source::Member(g, j)) => {
                    on_group[g].push((j, tensor, claim));
                    opened_ids[g].push(i);
                }
                Some(Source::Value) => {}
                None => {
                    let j = advice.binary_search(&i).map_err(|_| {
                        GkrError::Graph(format!("a kept claim on {}", graph.nodes[i].name))
                    })?;
                    on_advice.push((q * advice.len() + j, tensor, claim));
                    advice_ids.push(i);
                }
            }
        }
    }
    for (g, claims) in on_group.iter().enumerate() {
        if claims.is_empty() {
            continue;
        }
        let s = Instant::now();
        let opened: Vec<Opened<'_, F, EF>> = claims
            .iter()
            .map(|(j, tensor, c)| Opened {
                member: *j,
                claim: c,
                tensor,
            })
            .collect();
        proof
            .openings
            .push(pcs.open(datas[g], &groups[g].member_layouts(), &opened, t)?);
        crate::profile!(
            "open group={g} first={} members={} claims={} s={:.6}",
            groups[g].members.first().map_or("", |(n, _)| n.as_str()),
            groups[g].members.len(),
            opened.len(),
            s.elapsed().as_secs_f64()
        );
        spread(
            &mut timer,
            graph,
            &opened_ids[g],
            "open",
            s.elapsed().as_secs_f64(),
            false,
        );
    }
    if let Some(d) = &advice_data {
        let s = Instant::now();
        let opened: Vec<Opened<'_, F, EF>> = on_advice
            .iter()
            .map(|(j, tensor, c)| Opened {
                member: *j,
                claim: c,
                tensor,
            })
            .collect();
        proof
            .openings
            .push(pcs.open(d, &advice_members, &opened, t)?);
        crate::profile!(
            "open group=advice first=advice members={} claims={} s={:.6}",
            advice_members.len(),
            opened.len(),
            s.elapsed().as_secs_f64()
        );
        spread(
            &mut timer,
            graph,
            &advice_ids,
            "open",
            s.elapsed().as_secs_f64(),
            false,
        );
    }
    Ok((proof, sheet))
}

/// The members of the commitment to the advice of `k` witnesses: the advice nodes in
/// node order, once per witness.
pub(super) fn advice_members(graph: &Graph, advice: &[Id], k: usize) -> Vec<Member> {
    let one: Vec<Member> = advice
        .iter()
        .map(|&i| {
            Member::new(
                graph.nodes[i].layout.clone(),
                graph.nodes[i].kind.zero_padded(),
            )
        })
        .collect();
    (0..k).flat_map(|_| one.iter().cloned()).collect()
}

/// The lookup instances of the witnesses of a proof, one instance of each table for
/// all of them (M8), so that the table side and its multiplicities are proven once:
/// the sites of each witness in turn, against the sum of their multiplicities, whose
/// claim is split into one per witness by the values of each, which the verifier
/// adds up. The claims go to each witness's manager.
pub(super) fn prove_lookups<T>(
    graph: &Graph,
    values_of: &[Vec<Tensor<F>>],
    claims: &mut [Claims<'_>],
    shift: EF,
    steps: &mut Vec<Step>,
    timer: &mut Timer<'_>,
    t: &mut T,
) -> Result<()>
where
    T: Transcript<F, EF>,
{
    let k = values_of.len();
    for (i, inst) in graph.logup.instances().iter().enumerate() {
        let s = Instant::now();
        let members = graph.logup.members(i);
        let joint = inst.repeated(k);
        let columns: Vec<Vec<&Tensor<F>>> = values_of
            .iter()
            .flat_map(|values| {
                members
                    .iter()
                    .map(move |&m| graph.sites[m].columns.iter().map(|&c| &values[c]).collect())
            })
            .collect();
        let table = graph.table(inst.table().name())?;
        let mult = graph
            .id(&inst.multiplicity_name())
            .ok_or_else(|| GkrError::Graph(format!("no node {}", inst.multiplicity_name())))?;
        let mut sum = values_of[0][mult].evals().to_vec();
        for values in &values_of[1..] {
            for (a, &b) in sum.iter_mut().zip(values[mult].evals()) {
                *a += b;
            }
        }
        let (p, out) = lookup::prove::<F, EF, T>(&joint, table, &columns, &sum, t)?;
        for (j, site) in out.lookups.into_iter().enumerate() {
            claims[j / members.len()].extend(site)?;
        }
        steps.push(Step::Lookup(p));
        if k == 1 {
            claims[0].add(out.multiplicity)?;
        } else {
            let point = &out.multiplicity.point;
            let mut shares: Vec<EF> = values_of.iter().map(|v| v[mult].eval(point)).collect();
            shares[0] -= shift;
            shares[1] += shift;
            t.send_exts(&shares);
            for (c, &v) in claims.iter_mut().zip(&shares) {
                c.add(Claim::new(&out.multiplicity.tensor, point.clone(), v))?;
            }
            steps.push(Step::Multiplicities(shares));
        }
        // A committed table column is opened; a public one the verifier evaluates.
        for (j, c) in out.table.into_iter().enumerate() {
            if let Some(id) = graph.table_param(inst.table().name(), j) {
                claims[0].add(Claim::new(&graph.nodes[id].name, c.point, c.value))?;
            }
        }
        // The instance's time, shared by its trees in proportion to their leaves.
        let seconds = s.elapsed().as_secs_f64();
        let rows = inst.table().padded_size();
        let leaves: Vec<usize> = members
            .iter()
            .map(|&m| graph.sites[m].shape.layout().len())
            .collect();
        let total = (rows + k * leaves.iter().sum::<usize>()) as f64;
        for (&m, &l) in members.iter().zip(&leaves) {
            let site = &graph.sites[m];
            let kind = if site.range { "range" } else { "lookup" };
            timer.sheet.add(
                &site.category,
                &site.name,
                kind,
                &Cost {
                    sumcheck_terms: (k * l) as u64 - 1,
                    seconds: seconds * (k * l) as f64 / total,
                    ..Cost::default()
                },
            );
        }
        timer.sheet.add(
            "proof: tables",
            inst.name(),
            "table",
            &Cost {
                sumcheck_terms: rows as u64 - 1,
                seconds: seconds * rows as f64 / total,
                ..Cost::default()
            },
        );
    }
    Ok(())
}

/// The zero-checks, the products, the outputs and the sweep of one witness of a
/// proof, whose steps it appends; returns the claims kept for the openings.
pub(super) fn prove_part<T>(
    graph: &Graph,
    values: &[Tensor<F>],
    mut claims: Claims<'_>,
    steps: &mut Vec<Step>,
    timer: &mut Timer<'_>,
    t: &mut T,
) -> Result<Vec<(Id, Claim<EF>)>>
where
    T: Transcript<F, EF>,
{
    let at = |n: &Node| -> (String, String) { (n.category.clone(), n.site.clone()) };
    // 2. The zero-checks and the products; the lookups are made for all the
    // witnesses at once, before.
    for c in &graph.constraints {
        let s = Instant::now();
        match c {
            Constraint::ZeroCheck {
                layout,
                terms,
                category,
                site,
                ..
            } => {
                let shape = zero_shape(graph, layout, terms)?;
                let tensors: Vec<&Tensor<F>> = terms.iter().map(|&(i, _)| &values[i]).collect();
                let (p, out) = zerocheck::prove::<F, EF, T>(&shape, &tensors, t)?;
                claims.extend(out)?;
                steps.push(Step::ZeroCheck(p));
                timer.add(
                    (category, site),
                    "zerocheck",
                    s,
                    Cost {
                        sumcheck_terms: layout.len() as u64,
                        ..Cost::default()
                    },
                );
            }
            Constraint::ProductZero {
                leaves,
                axis,
                category,
                site,
                ..
            } => {
                let shape = product_shape(graph, *leaves, axis)?;
                let tree = ProductTree::new(&values[*leaves], axis)?;
                let root = tree.root();
                let point = t.sample_exts(root.num_variables());
                let value = root.eval(&point);
                let root_claim = Claim::new(&shape.name(shape.depth()), point, value);
                let (p, leaf) = tree::prove(&shape, &tree, &root_claim, t)?;
                claims.add(leaf)?;
                steps.push(Step::Product(p));
                let terms: usize = (1..=shape.depth())
                    .map(|j| values[*leaves].layout().len() >> j)
                    .sum();
                timer.add(
                    (category, site),
                    "product",
                    s,
                    Cost {
                        sumcheck_terms: terms as u64,
                        ..Cost::default()
                    },
                );
            }
        }
    }
    // 3. The outputs.
    for &o in &graph.outputs {
        let point = t.sample_exts(graph.nodes[o].layout.num_variables());
        let value = values[o].eval(&point);
        claims.add(Claim::new(&graph.nodes[o].name, point, value))?;
    }

    // 4. The sweep.
    let mut kept: Vec<(Id, Claim<EF>)> = Vec::new();
    for i in (0..graph.nodes.len()).rev() {
        let n = &graph.nodes[i];
        let mut cs = claims.take(i);
        if cs.is_empty() || matches!(n.kind, Kind::Mask) {
            continue;
        }
        // A committed tensor which no edge defines is opened at each of its claims:
        // the opening batches them, so a batch here would only add its messages.
        if n.kind.is_committed() && !matches!(n.kind, Kind::Derived { .. }) {
            kept.extend(cs.into_iter().map(|c| (i, c)));
            continue;
        }
        let (cat, site) = at(n);
        let claim = if cs.len() == 1 {
            cs.pop().unwrap()
        } else {
            let s = Instant::now();
            let (p, c) = batch::prove::<F, EF, T>(&values[i], &n.name, &cs, t)?;
            steps.push(Step::Batch(p));
            timer.add(
                (&cat, &site),
                "batch",
                s,
                Cost {
                    sumcheck_terms: n.layout.len() as u64,
                    ..Cost::default()
                },
            );
            c
        };
        if n.kind.is_committed() {
            kept.push((i, claim.clone()));
        }
        let Kind::Derived { edge, .. } = &n.kind else {
            continue;
        };
        let s = Instant::now();
        let mut cost = Cost::default();
        let step = match edge {
            Edge::Linear { terms, .. } => {
                let mut vs = Vec::with_capacity(terms.len());
                for term in terms {
                    let tn = &graph.nodes[term.tensor];
                    let point = n.layout.sub_point(&tn.layout, &claim.point)?;
                    let v = values[term.tensor].eval(&point);
                    vs.push(v);
                    claims.add(Claim::new(&tn.name, point, v))?;
                }
                t.send_exts(&vs);
                Some(Step::Linear(vs))
            }
            Edge::Hadamard { a, b } => {
                let shape = hadamard_shape(graph, n, *a, *b)?;
                let (p, out) =
                    hadamard::prove::<F, EF, T>(&shape, &values[*a], &values[*b], &claim, t)?;
                claims.extend(out)?;
                cost.sumcheck_terms = n.layout.len() as u64;
                Some(Step::Hadamard(p))
            }
            Edge::Matmul {
                a,
                b,
                shape,
                a_op,
                b_op,
            } => {
                let (va, vb) = (&values[*a], &values[*b]);
                let mut group_values = Vec::new();
                let mut proofs = Vec::new();
                match instance_groups(graph, *a, a_op) {
                    None => {
                        let r = matmul::restrict(shape, va, vb, &claim)?;
                        cost.restricted_entries += (va.layout().len() + vb.layout().len()) as u64;
                        cost.sumcheck_terms += r.a.len() as u64;
                        let (p, out) = matmul::prove_restricted::<F, EF, T>(shape, r, &claim, t)?;
                        claims.extend(out)?;
                        proofs.push(p);
                    }
                    Some(groups) => {
                        let log = va.layout().axes()[0].log;
                        let mut subs = Vec::with_capacity(groups.len());
                        for &(start, k) in &groups {
                            let out = slice_leading(&values[i], start, k)?;
                            let point = claim.point[log - k..].to_vec();
                            let v = out.eval(&point);
                            group_values.push(v);
                            subs.push((start, k, point, v));
                        }
                        t.send_exts(&group_values);
                        for (j, (start, k, point, v)) in subs.into_iter().enumerate() {
                            let gs = group_shape(graph, n, edge, k)?;
                            let ga = slice_leading(va, start, k)?;
                            let gb = if b_op.instance.is_some() {
                                slice_leading(vb, start, k)?
                            } else {
                                vb.clone()
                            };
                            let gc = Claim::new(&format!("{}#{j}", n.name), point, v);
                            let r = matmul::restrict(&gs, &ga, &gb, &gc)?;
                            cost.restricted_entries +=
                                (ga.layout().len() + gb.layout().len()) as u64;
                            cost.sumcheck_terms += r.a.len() as u64;
                            let (p, [ca, cb]) =
                                matmul::prove_restricted::<F, EF, T>(&gs, r, &gc, t)?;
                            let pre = prefix(start, k, log);
                            claims.add(Claim::new(
                                &ca.tensor,
                                with_prefix(a_op, &pre, ca.point),
                                ca.value,
                            ))?;
                            claims.add(Claim::new(
                                &cb.tensor,
                                with_prefix(b_op, &pre, cb.point),
                                cb.value,
                            ))?;
                            proofs.push(p);
                        }
                    }
                }
                Some(Step::Matmul(group_values, proofs))
            }
            Edge::Sum { input, axis } => {
                let tn = &graph.nodes[*input];
                claims.add(reduce_sum(&tn.layout, axis, &tn.name, &claim)?)?;
                None
            }
            Edge::Relabel { input, vars, fixed } => {
                let tn = &graph.nodes[*input];
                let point = relabel_point(tn.layout.num_variables(), vars, fixed, &claim.point);
                claims.add(Claim::new(&tn.name, point, claim.value))?;
                None
            }
        };
        if let Some(step) = step {
            let kind = step.kind();
            steps.push(step);
            timer.add((&cat, &site), kind, s, cost);
        }
    }

    claims.check_empty()?;
    Ok(kept)
}

/// The time of one commitment or opening of several nodes, shared by the nodes in
/// proportion to their entries, with the committed entries when `entries`.
pub(super) fn spread(
    timer: &mut Timer<'_>,
    graph: &Graph,
    ids: &[Id],
    kind: &str,
    seconds: f64,
    entries: bool,
) {
    let total: usize = ids.iter().map(|&i| graph.nodes[i].layout.len()).sum();
    for &i in ids {
        let n = &graph.nodes[i];
        let share = n.layout.len() as f64 / total.max(1) as f64;
        timer.sheet.add(
            &n.category,
            &n.site,
            kind,
            &Cost {
                seconds: seconds * share,
                committed_entries: if entries { n.layout.len() as u64 } else { 0 },
                ..Cost::default()
            },
        );
    }
}

fn next<'p>(steps: &mut impl Iterator<Item = &'p Step>, what: &str) -> Result<&'p Step> {
    steps
        .next()
        .ok_or_else(|| GkrError::Rejected(format!("the proof ends before the {what}")))
}

fn wrong(what: &str, step: &Step) -> GkrError {
    GkrError::Rejected(format!("a {} step where the {what} is", step.kind()))
}

pub fn verify<P, T>(
    graph: &Graph,
    pcs: &P,
    public: &Public<P::Commitment>,
    proof: &Proof<P::Commitment, P::Opening>,
    t: &mut T,
) -> Result<()>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    verify_batch(
        graph,
        pcs,
        &public.groups,
        &[(&public.values, &public.outputs)],
        proof,
        t,
    )
}

/// Accept the proof of `prove_batch`: the commitments shared by the witnesses, and
/// the public values and the outputs of each, in the order of the prover.
pub fn verify_batch<P, T>(
    graph: &Graph,
    pcs: &P,
    groups: &[Committed<P::Commitment>],
    statements: &[Statement<'_>],
    proof: &Proof<P::Commitment, P::Opening>,
    t: &mut T,
) -> Result<()>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    if statements.is_empty() {
        return Err(GkrError::Rejected("a proof of no witness".into()));
    }
    if pcs.masked() {
        return super::zk::verify_masked(graph, pcs, groups, statements, proof, t);
    }
    let groups: Vec<&Committed<P::Commitment>> = groups.iter().collect();
    let mut source = Vec::new();
    for (values, _) in statements {
        source = sources(graph, &groups, values)?;
    }
    bind_statement(graph, pcs, &groups, statements, t)?;
    let advice: Vec<Id> = (0..graph.nodes.len())
        .filter(|&i| graph.nodes[i].kind.is_advice())
        .collect();
    match (&proof.advice, advice.is_empty()) {
        (Some(c), false) => pcs.observe(c, t),
        (None, true) => {}
        _ => {
            return Err(GkrError::Rejected(format!(
                "a commitment to the advice of {} tensors, or none",
                advice.len()
            )));
        }
    }
    let mut steps = proof.steps.iter();
    let mut claims: Vec<Claims<'_>> = statements.iter().map(|_| Claims::new(graph)).collect();
    verify_lookups(graph, &mut claims, &mut steps, t)?;
    let mut kept = Vec::with_capacity(statements.len());
    for ((_, outputs), c) in statements.iter().zip(claims) {
        kept.push(verify_part(graph, outputs, c, &mut steps, t)?);
    }
    if steps.next().is_some() {
        return Err(GkrError::Rejected("the proof has steps left".into()));
    }

    // The openings: the public values here, every commitment which a kept claim
    // reaches by its opening, in the order of the prover.
    let mut on_group: Vec<Vec<(usize, &Claim<EF>)>> = vec![Vec::new(); groups.len()];
    let mut on_advice: Vec<(usize, &Claim<EF>)> = Vec::new();
    for (q, part) in kept.iter().enumerate() {
        for (i, claim) in part {
            let n = &graph.nodes[*i];
            match source[*i] {
                Some(Source::Member(g, j)) => on_group[g].push((j, claim)),
                Some(Source::Value) => {
                    let v = &statements[q].0[&n.name];
                    if v.eval(&claim.point) != claim.value {
                        return Err(GkrError::Rejected(format!(
                            "{}: the claim is not the public value at its point",
                            n.name
                        )));
                    }
                }
                None => {
                    let j = advice
                        .binary_search(i)
                        .map_err(|_| GkrError::Rejected(format!("a kept claim on {}", n.name)))?;
                    on_advice.push((q * advice.len() + j, claim));
                }
            }
        }
    }
    let advice_members = advice_members(graph, &advice, statements.len());
    type Check<'c, C> = (Vec<Member>, &'c C, &'c [(usize, &'c Claim<EF>)]);
    let mut checks: Vec<Check<'_, P::Commitment>> = Vec::new();
    for (g, claims) in on_group.iter().enumerate() {
        if !claims.is_empty() {
            checks.push((groups[g].member_layouts(), &groups[g].commitment, claims));
        }
    }
    if let Some(c) = &proof.advice {
        checks.push((advice_members, c, &on_advice));
    }
    if checks.len() != proof.openings.len() {
        return Err(GkrError::Rejected(format!(
            "{} openings for {} commitments with claims",
            proof.openings.len(),
            checks.len()
        )));
    }
    for ((members, c, claims), opening) in checks.iter().zip(&proof.openings) {
        pcs.verify(members, c, claims, opening, t)?;
    }
    // Every committed tensor of the graph is opened, the advice for every witness and
    // a member of a shared commitment for one at least: a commitment no claim
    // reaches binds nothing.
    let shared: std::collections::BTreeSet<Id> = kept.iter().flatten().map(|(i, _)| *i).collect();
    for part in &kept {
        let opened: std::collections::BTreeSet<Id> = part.iter().map(|(i, _)| *i).collect();
        for (i, n) in graph.nodes.iter().enumerate() {
            let reached = match source[i] {
                Some(Source::Value) => true,
                Some(Source::Member(..)) => shared.contains(&i),
                None => opened.contains(&i),
            };
            if n.kind.is_committed() && !reached {
                return Err(GkrError::Rejected(format!(
                    "{} is committed and never opened",
                    n.name
                )));
            }
        }
    }
    Ok(())
}

/// The lookup instances of `prove_lookups`, for the claim managers of the witnesses.
fn verify_lookups<'p, T>(
    graph: &Graph,
    claims: &mut [Claims<'_>],
    steps: &mut impl Iterator<Item = &'p Step>,
    t: &mut T,
) -> Result<()>
where
    T: Transcript<F, EF>,
{
    let k = claims.len();
    for (i, inst) in graph.logup.instances().iter().enumerate() {
        let sites = graph.logup.members(i).len();
        let joint = inst.repeated(k);
        let step = next(steps, "lookup")?;
        let Step::Lookup(p) = step else {
            return Err(wrong("lookup", step));
        };
        let out = lookup::verify(&joint, p, t)
            .map_err(|e| named(&format!("lookup {}", inst.name()), e))?;
        for (j, site) in out.lookups.into_iter().enumerate() {
            claims[j / sites].extend(site)?;
        }
        if k == 1 {
            claims[0].add(out.multiplicity)?;
        } else {
            let step = next(steps, "multiplicities")?;
            let Step::Multiplicities(shares) = step else {
                return Err(wrong("multiplicities", step));
            };
            if shares.len() != k || shares.iter().copied().sum::<EF>() != out.multiplicity.value {
                return Err(GkrError::Rejected(format!(
                    "{}: the multiplicities of the witnesses do not add up to the claim",
                    inst.name()
                )));
            }
            t.observe_exts(shares);
            let point = &out.multiplicity.point;
            for (c, &v) in claims.iter_mut().zip(shares) {
                c.add(Claim::new(&out.multiplicity.tensor, point.clone(), v))?;
            }
        }
        let table = graph.table(inst.table().name())?;
        for (j, c) in out.table.iter().enumerate() {
            if let Some(id) = graph.table_param(inst.table().name(), j) {
                claims[0].add(Claim::new(&graph.nodes[id].name, c.point.clone(), c.value))?;
            } else if table.column_eval(j, &c.point) != c.value {
                return Err(GkrError::Rejected(format!(
                    "{}: the claim is not the public table at its point",
                    c.tensor
                )));
            }
        }
    }
    Ok(())
}

/// The zero-checks, the products, the outputs and the sweep of one witness of a
/// proof, from its steps; returns the claims kept for the openings.
fn verify_part<'p, T>(
    graph: &Graph,
    outputs: &BTreeMap<String, Tensor<F>>,
    mut claims: Claims<'_>,
    steps: &mut impl Iterator<Item = &'p Step>,
    t: &mut T,
) -> Result<Vec<(Id, Claim<EF>)>>
where
    T: Transcript<F, EF>,
{
    for c in &graph.constraints {
        match c {
            Constraint::ZeroCheck {
                name,
                layout,
                terms,
                ..
            } => {
                let shape = zero_shape(graph, layout, terms)?;
                let step = next(steps, "zero-check")?;
                let Step::ZeroCheck(p) = step else {
                    return Err(wrong("zero-check", step));
                };
                let out = zerocheck::verify(&shape, p, t)
                    .map_err(|e| named(&format!("zero-check {name}"), e))?;
                claims.extend(out)?;
            }
            Constraint::ProductZero {
                name, leaves, axis, ..
            } => {
                let shape = product_shape(graph, *leaves, axis)?;
                let step = next(steps, "product")?;
                let Step::Product(p) = step else {
                    return Err(wrong("product", step));
                };
                let vars = graph.nodes[*leaves].layout.num_variables() - shape.depth();
                let point = t.sample_exts(vars);
                let root = Claim::new(&shape.name(shape.depth()), point, EF::ZERO);
                let leaf = tree::verify(&shape, &root, p, t)
                    .map_err(|e| named(&format!("product {name}"), e))?;
                claims.add(leaf)?;
            }
        }
    }
    for &o in &graph.outputs {
        let n = &graph.nodes[o];
        let point = t.sample_exts(n.layout.num_variables());
        let value = outputs[&n.name].eval(&point);
        claims.add(Claim::new(&n.name, point, value))?;
    }

    let mut kept: Vec<(Id, Claim<EF>)> = Vec::new();
    for i in (0..graph.nodes.len()).rev() {
        let n = &graph.nodes[i];
        let mut cs = claims.take(i);
        if cs.is_empty() {
            continue;
        }
        if matches!(n.kind, Kind::Mask) {
            for c in &cs {
                if n.layout.mask_eval(&c.point) != c.value {
                    return Err(GkrError::Rejected(format!(
                        "{}: the claim is not the mask at its point",
                        n.name
                    )));
                }
            }
            continue;
        }
        if n.kind.is_committed() && !matches!(n.kind, Kind::Derived { .. }) {
            kept.extend(cs.into_iter().map(|c| (i, c)));
            continue;
        }
        let claim = if cs.len() == 1 {
            cs.pop().unwrap()
        } else {
            let step = next(steps, "batch")?;
            let Step::Batch(p) = step else {
                return Err(wrong("batch", step));
            };
            batch::verify(n.layout.num_variables(), &n.name, &cs, p, t)?
        };
        if n.kind.is_committed() {
            kept.push((i, claim.clone()));
        }
        let Kind::Derived { edge, .. } = &n.kind else {
            continue;
        };
        match edge {
            Edge::Linear { terms, constants } => {
                let step = next(steps, "linear")?;
                let Step::Linear(vs) = step else {
                    return Err(wrong("linear", step));
                };
                if vs.len() != terms.len() {
                    return Err(GkrError::Rejected(format!(
                        "{}: {} values for {} terms",
                        n.name,
                        vs.len(),
                        terms.len()
                    )));
                }
                let mut sum = EF::ZERO;
                for (term, &v) in terms.iter().zip(vs) {
                    let axes: Vec<&str> = term.factor.iter().map(String::as_str).collect();
                    let at: Vec<(&str, usize)> =
                        term.at.iter().map(|(a, j)| (a.as_str(), *j)).collect();
                    sum += v
                        * term.coeff
                        * n.layout.mask_eval_axes(&axes, &claim.point)?
                        * n.layout.index_eval_axes(&at, &claim.point)?;
                }
                for (c, axes) in constants {
                    let axes: Vec<&str> = axes.iter().map(String::as_str).collect();
                    sum += n.layout.mask_eval_axes::<EF>(&axes, &claim.point)? * *c;
                }
                if sum != claim.value {
                    return Err(GkrError::Rejected(format!(
                        "{}: the terms do not add up to the claim",
                        n.name
                    )));
                }
                t.observe_exts(vs);
                for (term, &v) in terms.iter().zip(vs) {
                    let tn = &graph.nodes[term.tensor];
                    let point = n.layout.sub_point(&tn.layout, &claim.point)?;
                    claims.add(Claim::new(&tn.name, point, v))?;
                }
            }
            Edge::Hadamard { a, b } => {
                let step = next(steps, "element-wise product")?;
                let Step::Hadamard(p) = step else {
                    return Err(wrong("element-wise product", step));
                };
                let shape = hadamard_shape(graph, n, *a, *b)?;
                claims.extend(hadamard::verify(&shape, &claim, p, t)?)?;
            }
            Edge::Matmul {
                a,
                shape,
                a_op,
                b_op,
                ..
            } => {
                let step = next(steps, "product")?;
                let Step::Matmul(group_values, proofs) = step else {
                    return Err(wrong("product", step));
                };
                match instance_groups(graph, *a, a_op) {
                    None => {
                        if proofs.len() != 1 || !group_values.is_empty() {
                            return Err(GkrError::Rejected(format!(
                                "{}: one product expected",
                                n.name
                            )));
                        }
                        claims.extend(matmul::verify(shape, &claim, &proofs[0], t)?)?;
                    }
                    Some(groups) => {
                        if proofs.len() != groups.len() || group_values.len() != groups.len() {
                            return Err(GkrError::Rejected(format!(
                                "{}: {} groups expected",
                                n.name,
                                groups.len()
                            )));
                        }
                        let log = graph.nodes[*a].layout.axes()[0].log;
                        let mut sum = EF::ZERO;
                        for (&(start, k), &v) in groups.iter().zip(group_values) {
                            let pre = prefix(start, k, log);
                            sum += eq_eval(&pre, &claim.point[..log - k]) * v;
                        }
                        if sum != claim.value {
                            return Err(GkrError::Rejected(format!(
                                "{}: the groups do not add up to the claim",
                                n.name
                            )));
                        }
                        t.observe_exts(group_values);
                        for (j, ((&(start, k), &v), p)) in
                            groups.iter().zip(group_values).zip(proofs).enumerate()
                        {
                            let gs = group_shape(graph, n, edge, k)?;
                            let gc = Claim::new(
                                &format!("{}#{j}", n.name),
                                claim.point[log - k..].to_vec(),
                                v,
                            );
                            let [ca, cb] = matmul::verify(&gs, &gc, p, t)?;
                            let pre = prefix(start, k, log);
                            claims.add(Claim::new(
                                &ca.tensor,
                                with_prefix(a_op, &pre, ca.point),
                                ca.value,
                            ))?;
                            claims.add(Claim::new(
                                &cb.tensor,
                                with_prefix(b_op, &pre, cb.point),
                                cb.value,
                            ))?;
                        }
                    }
                }
            }
            Edge::Sum { input, axis } => {
                let tn = &graph.nodes[*input];
                claims.add(reduce_sum(&tn.layout, axis, &tn.name, &claim)?)?;
            }
            Edge::Relabel { input, vars, fixed } => {
                let tn = &graph.nodes[*input];
                let point = relabel_point(tn.layout.num_variables(), vars, fixed, &claim.point);
                claims.add(Claim::new(&tn.name, point, claim.value))?;
            }
        }
    }
    claims.check_empty()?;
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use p3_field::PrimeCharacteristicRing;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::gkr::graph::{Builder, CommitPolicy, Term, term, term_at};
    use crate::gkr::witness::complete;
    use crate::logup::{Grouping, Table};
    use crate::pcs::TrivialPcs;
    use crate::poly::embed;
    use crate::sumcheck::new_transcript;

    fn random(layout: &Layout, rng: &mut SmallRng, bound: i64) -> Tensor<F> {
        let n: usize = layout.real_sizes().iter().product();
        let v: Vec<F> = (0..n)
            .map(|_| embed(rng.random_range(-bound..bound)))
            .collect();
        Tensor::from_values(layout.clone(), &v).unwrap()
    }

    /// The values of the committed table columns, by node name, for the witness.
    fn table_columns(graph: &Graph) -> Vec<(String, Tensor<F>)> {
        graph
            .table_params
            .iter()
            .map(|&(id, t, c)| {
                (
                    graph.nodes[id].name.clone(),
                    graph.tables[t].column_tensor(c),
                )
            })
            .collect()
    }

    fn run(graph: &Graph, witness: &Witness) -> Result<()> {
        let pcs = TrivialPcs;
        let public = statement(graph, &pcs, witness)?;
        let mut tp = new_transcript(b"gkr-test");
        let (proof, _) = prove(graph, &pcs, witness, &mut tp)?;
        let mut tv = new_transcript(b"gkr-test");
        verify(graph, &pcs, &public, &proof, &mut tv)?;
        assert_eq!(
            Transcript::<F, EF>::sample_ext(&mut tp),
            Transcript::<F, EF>::sample_ext(&mut tv)
        );
        Ok(())
    }

    /// An input read by three consumers, a scaling, a square and a row sum, whose
    /// four claims the claim manager batches into one opening; a wrong output and a
    /// changed input are rejected.
    #[test]
    fn three_consumers() {
        let mut rng = SmallRng::seed_from_u64(61);
        let layout = Layout::new(&[("t", 3), ("e", 5)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "consumers");
        let x = b.input("x", &layout).unwrap();
        let a = b
            .combine("a", &[(x, F::from_u64(3))], "activation")
            .unwrap();
        let sq = b.hadamard("sq", x, x, "activation").unwrap();
        let s = b.sum("s", x, "e", "activation").unwrap();
        let out = b
            .linear(
                "out",
                &layout,
                vec![term(a, F::ONE), term(sq, F::ONE), term(s, F::ONE)],
                vec![],
                "activation",
            )
            .unwrap();
        b.output(out);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let mut w = Witness::default();
        w.insert("x", random(&layout, &mut rng, 1000));
        run(&graph, &w).unwrap();

        let pcs = TrivialPcs;
        let mut public = statement(&graph, &pcs, &w).unwrap();
        let (proof, _) = prove(&graph, &pcs, &w, &mut new_transcript(b"gkr-test")).unwrap();
        public.outputs.get_mut("out").unwrap().evals_mut()[2] += F::ONE;
        assert!(
            verify(
                &graph,
                &pcs,
                &public,
                &proof,
                &mut new_transcript(b"gkr-test")
            )
            .is_err()
        );
        // The prover is given another input than the one committed in the statement.
        let public = statement(&graph, &pcs, &w).unwrap();
        let other = w.mutated("x", 1, F::ONE).unwrap();
        let (proof, _) = prove(&graph, &pcs, &other, &mut new_transcript(b"gkr-test")).unwrap();
        assert!(
            verify(
                &graph,
                &pcs,
                &public,
                &proof,
                &mut new_transcript(b"gkr-test")
            )
            .is_err()
        );
    }

    /// A linear layer on 3 instances of 5 tokens, grouped as 2 + 1, rescaled by
    /// 2^6 with its remainder and quotient range-checked, under both commit
    /// policies; a remainder off by one and a quotient off by one are rejected.
    #[test]
    fn rescaled_layer() {
        for policy in [CommitPolicy::default(), CommitPolicy::reduced_quotients()] {
            let mut rng = SmallRng::seed_from_u64(62);
            let lx = Layout::new(&[("g", 3), ("t", 5), ("in", 6)]).unwrap();
            let lw = Layout::new(&[("out", 4), ("in", 6)]).unwrap();
            let lo = Layout::new(&[("g", 3), ("t", 5), ("out", 4)]).unwrap();
            let mut b = Builder::new(policy.clone(), 12);
            b.scope("linear layers", "lin");
            let x = b.input("x", &lx).unwrap();
            let w = b.param("w", &lw).unwrap();
            let acc = b
                .matmul(
                    "acc",
                    (x, Operand::new("x", Some("g"), "t", "in")),
                    (w, Operand::new("w", None, "out", "in")),
                    &lo,
                    "activation",
                )
                .unwrap();
            let (q, _) = b.rescale("q", acc, 6).unwrap();
            b.range_check(q, 16, true).unwrap();
            let y = b.combine("y", &[(q, F::ONE)], "activation").unwrap();
            b.output(y);
            let graph = b.finish(Grouping::PerTable).unwrap();

            let xi: Vec<i64> = (0..90).map(|_| rng.random_range(-1024..1024)).collect();
            let wi: Vec<i64> = (0..24).map(|_| rng.random_range(-64..64)).collect();
            let mut acc_i = vec![0i64; 60];
            for (row, out) in acc_i.chunks_mut(4).enumerate() {
                for (o, a) in out.iter_mut().enumerate() {
                    *a = (0..6).map(|k| xi[row * 6 + k] * wi[o * 6 + k]).sum();
                }
            }
            let to = |l: &Layout, v: &[i64]| {
                let f: Vec<F> = v.iter().map(|&z| embed(z)).collect();
                Tensor::from_values(l.clone(), &f).unwrap()
            };
            let mut given = Witness::default();
            given.insert("x", to(&lx, &xi));
            given.insert("w", to(&lw, &wi));
            let r: Vec<i64> = acc_i.iter().map(|&a| a & 63).collect();
            given.insert("q.rem", to(&lo, &r));
            if policy.quotients {
                let q: Vec<i64> = acc_i.iter().map(|&a| a >> 6).collect();
                given.insert("q", to(&lo, &q));
            }
            let full = complete(&graph, &given, &mut CostSheet::default()).unwrap();
            run(&graph, &full).unwrap();
            let bad = full.mutated("q.rem", 0, F::ONE).unwrap();
            assert!(run(&graph, &bad).is_err());
            if policy.quotients {
                let bad = full.mutated("q", 0, F::ONE).unwrap();
                assert!(run(&graph, &bad).is_err());
            }
        }
    }

    /// The layer of `rescaled_layer` with the weights committed beforehand and the
    /// input public, for a batch: a graph and `k` complete witnesses of other inputs.
    fn batch_case(k: usize) -> (Graph, Vec<Witness>) {
        let mut rng = SmallRng::seed_from_u64(63);
        let lx = Layout::new(&[("t", 5), ("in", 6)]).unwrap();
        let lw = Layout::new(&[("out", 4), ("in", 6)]).unwrap();
        let lo = Layout::new(&[("t", 5), ("out", 4)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 12);
        b.scope("linear layers", "lin");
        let x = b.input("x", &lx).unwrap();
        let w = b.param("w", &lw).unwrap();
        let acc = b
            .matmul(
                "acc",
                (x, Operand::new("x", None, "t", "in")),
                (w, Operand::new("w", None, "out", "in")),
                &lo,
                "activation",
            )
            .unwrap();
        let (q, _) = b.rescale("q", acc, 6).unwrap();
        b.range_check(q, 16, true).unwrap();
        let y = b.combine("y", &[(q, F::ONE)], "activation").unwrap();
        b.output(y);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let to = |l: &Layout, v: &[i64]| {
            let f: Vec<F> = v.iter().map(|&z| embed(z)).collect();
            Tensor::from_values(l.clone(), &f).unwrap()
        };
        let wi: Vec<i64> = (0..24).map(|_| rng.random_range(-64..64)).collect();
        let witnesses = (0..k)
            .map(|_| {
                let xi: Vec<i64> = (0..30).map(|_| rng.random_range(-1024..1024)).collect();
                let mut acc_i = [0i64; 20];
                for (row, out) in acc_i.chunks_mut(4).enumerate() {
                    for (o, a) in out.iter_mut().enumerate() {
                        *a = (0..6).map(|j| xi[row * 6 + j] * wi[o * 6 + j]).sum();
                    }
                }
                let mut given = Witness::default();
                given.insert("x", to(&lx, &xi));
                given.insert("w", to(&lw, &wi));
                let r: Vec<i64> = acc_i.iter().map(|&a| a & 63).collect();
                given.insert("q.rem", to(&lo, &r));
                let q: Vec<i64> = acc_i.iter().map(|&a| a >> 6).collect();
                given.insert("q", to(&lo, &q));
                complete(&graph, &given, &mut CostSheet::default()).unwrap()
            })
            .collect();
        (graph, witnesses)
    }

    /// Several witnesses in one proof (M8), the weights committed once and opened
    /// once for all, the range checks of all in one instance: accepted; refused when
    /// the statements are swapped, when one is left out, when the shares of the
    /// multiplicities are changed, when a witness breaks a relation, and when a
    /// witness reads other weights than the committed ones, which only the shared
    /// opening sees.
    #[test]
    fn batched_witnesses() {
        batched_witnesses_under(&TrivialPcs);
    }

    /// `batched_witnesses` under WHIR, 17 s in debug.
    #[test]
    #[ignore]
    fn batched_witnesses_under_whir() {
        batched_witnesses_under(&crate::pcs::WhirPcs::default());
    }

    fn batched_witnesses_under<P: Pcs<F, EF>>(pcs: &P) {
        let (graph, ws) = batch_case(3);
        let known = Known::commit(pcs, &[("w", &ws[0].values["w"])]).unwrap();
        let statements: Vec<(Values, Values)> = ws
            .iter()
            .map(|w| {
                let values = evaluate(&graph, &w.values, false, &mut CostSheet::default()).unwrap();
                let x = graph.id("x").unwrap();
                let y = graph.outputs[0];
                (
                    [("x".to_string(), values[x].clone())].into_iter().collect(),
                    [("y".to_string(), values[y].clone())].into_iter().collect(),
                )
            })
            .collect();
        let prove_of = |ws: &[&Witness]| {
            prove_batch(
                &graph,
                pcs,
                ws,
                &[&known],
                &["x"],
                &mut new_transcript(b"b"),
            )
            .unwrap()
            .0
        };
        let verdict = |proof: &ProofOf<P>, order: &[usize]| {
            let st: Vec<_> = order
                .iter()
                .map(|&q| (&statements[q].0, &statements[q].1))
                .collect();
            verify_batch(
                &graph,
                pcs,
                std::slice::from_ref(&known.committed),
                &st,
                proof,
                &mut new_transcript(b"b"),
            )
        };
        let refs: Vec<&Witness> = ws.iter().collect();
        let proof = prove_of(&refs);
        verdict(&proof, &[0, 1, 2]).unwrap();
        let masked = Pcs::<F, EF>::masked(pcs);
        // One opening of the weights and one of the advice of the three witnesses, or
        // under masks (M11), the end.
        assert_eq!(proof.openings.len(), if masked { 0 } else { 2 });
        assert!(verdict(&proof, &[1, 0, 2]).is_err());
        assert!(verdict(&proof, &[0, 1]).is_err());
        // The split of the claim on the multiplicities: shares of another sum are
        // refused by the sum.
        if !masked {
            let at = proof
                .steps
                .iter()
                .position(|s| matches!(s, Step::Multiplicities(_)))
                .unwrap();
            let mut bad = proof.clone();
            let Step::Multiplicities(v) = &mut bad.steps[at] else {
                unreachable!()
            };
            v[0] += EF::ONE;
            let r = verdict(&bad, &[0, 1, 2]);
            assert!(
                matches!(&r, Err(GkrError::Rejected(m)) if m.contains("add up")),
                "{r:?}"
            );
        }
        // A prover which moves one from the first share to the second before it
        // observes them, and goes on honestly: the sum and the transcript hold, and
        // only the opening of the advice, at the two false claims, refuses it.
        let (forged, _) = prove_bound(
            &graph,
            pcs,
            &refs,
            &[&known],
            &["x"],
            Forge {
                shift: EF::ONE,
                ..HONEST
            },
            &mut new_transcript(b"b"),
        )
        .unwrap();
        let r = verdict(&forged, &[0, 1, 2]);
        assert!(
            matches!(r, Err(GkrError::Pcs(_)))
                || (masked && matches!(r, Err(GkrError::Rejected(_)))),
            "{r:?}"
        );
        let single = prove_of(&refs[..1]);
        verdict(&single, &[0]).unwrap();
        assert!(verdict(&single, &[0, 1]).is_err());
        let bad = ws[1].mutated("q.rem", 0, F::ONE).unwrap();
        assert!(verdict(&prove_of(&[&ws[0], &bad, &ws[2]]), &[0, 1, 2]).is_err());
        // Witness 2 on weights changed at one entry, with its accumulator, quotient
        // and remainder to match: every relation holds, but not the opening of w.
        let mut given = ws[2].clone();
        let lw = graph.nodes[graph.id("w").unwrap()].layout.clone();
        let mut wv = ws[2].values["w"].clone();
        wv.evals_mut()[0] += F::ONE;
        given.insert("w", Tensor::new(lw, wv.evals().to_vec()).unwrap());
        given.values.remove("q");
        given.values.remove("q.rem");
        for n in &graph.nodes {
            if matches!(n.kind, Kind::Limb { .. } | Kind::Multiplicity { .. }) {
                given.values.remove(&n.name);
            }
        }
        let x = &ws[2].values["x"];
        let wvals = &given.values["w"];
        let (mut q, mut r) = (Vec::new(), Vec::new());
        for t in 0..5 {
            for o in 0..4 {
                let a: i64 = (0..6)
                    .map(|j| {
                        crate::poly::unembed(x.evals()[t * 8 + j]).unwrap()
                            * crate::poly::unembed(wvals.evals()[o * 8 + j]).unwrap()
                    })
                    .sum();
                q.push(a >> 6);
                r.push(a & 63);
            }
        }
        let lo = Layout::new(&[("t", 5), ("out", 4)]).unwrap();
        let to = |v: &[i64]| {
            let f: Vec<F> = v.iter().map(|&z| embed(z)).collect();
            Tensor::from_values(lo.clone(), &f).unwrap()
        };
        given.insert("q", to(&q));
        given.insert("q.rem", to(&r));
        let other = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        let mut forged = statements.clone();
        let y = graph.outputs[0];
        let values = evaluate(&graph, &other.values, false, &mut CostSheet::default()).unwrap();
        forged[2].1 = [("y".to_string(), values[y].clone())].into_iter().collect();
        let proof = prove_of(&[&ws[0], &ws[1], &other]);
        let st: Vec<_> = forged.iter().map(|(v, o)| (v, o)).collect();
        let r = verify_batch(
            &graph,
            pcs,
            std::slice::from_ref(&known.committed),
            &st,
            &proof,
            &mut new_transcript(b"b"),
        );
        assert!(
            matches!(r, Err(GkrError::Pcs(_)))
                || (masked && matches!(r, Err(GkrError::Rejected(_)))),
            "{r:?}"
        );
    }

    /// A product whose operand is named after another node is refused when the graph
    /// is built, since its claims would be filed under that node; a claim on a node
    /// the sweep has passed is refused, and a claim left after the sweep is caught.
    #[test]
    fn claims_are_routed_by_node() {
        let l = Layout::new(&[("t", 4), ("e", 4)]).unwrap();
        let lw = Layout::new(&[("o", 4), ("e", 4)]).unwrap();
        let lo = Layout::new(&[("t", 4), ("o", 4)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "routing");
        let x = b.input("x", &l).unwrap();
        let w = b.param("w", &lw).unwrap();
        let late = b.input("late", &l).unwrap();
        let misnamed = b.matmul(
            "mm",
            (x, Operand::new("late", None, "t", "e")),
            (w, Operand::new("w", None, "o", "e")),
            &lo,
            "activation",
        );
        assert!(matches!(misnamed, Err(GkrError::Graph(_))));
        let mm = b
            .matmul(
                "mm",
                (x, Operand::new("x", None, "t", "e")),
                (w, Operand::new("w", None, "o", "e")),
                &lo,
                "activation",
            )
            .unwrap();
        b.output(mm);
        let out = b
            .combine("late.out", &[(late, F::ONE)], "activation")
            .unwrap();
        b.output(out);
        let graph = b.finish(Grouping::PerTable).unwrap();

        let mut claims = Claims::new(&graph);
        let point = |n: usize| vec![EF::ZERO; n];
        claims.add(Claim::new("late", point(4), EF::ONE)).unwrap();
        assert!(claims.check_empty().is_err());
        // The sweep goes from the last node down: once it reaches mm, a claim on
        // late.out, which comes after mm, would never be discharged and is refused,
        // and a claim on late, before mm, is still taken.
        claims.take(graph.id("late.out").unwrap());
        claims.take(graph.id("mm").unwrap());
        let stray = claims.add(Claim::new("late.out", point(4), EF::ONE));
        assert!(matches!(stray, Err(GkrError::Rejected(_))));
        claims.take(graph.id("late").unwrap());
        claims.add(Claim::new("x", point(4), EF::ONE)).unwrap();
        claims.take(graph.id("x").unwrap());
        claims.check_empty().unwrap();
    }

    /// A head split, a transpose and a slice at an index, each a relabeling of the
    /// variables of its input with no sumcheck, read by a product and a sum; the
    /// proof verifies, and a changed input or a changed output is rejected.
    #[test]
    fn relabelings() {
        let mut rng = SmallRng::seed_from_u64(67);
        let lx = Layout::new(&[("t", 3), ("e", 6)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "relabel");
        let x = b.input("x", &lx).unwrap();
        let split = Layout::new(&[("t", 3), ("h", 3), ("d", 2)]).unwrap();
        let y = b.reshape("y", x, &split, "relabel").unwrap();
        // (2, 3) does not describe the real positions of 6 over 3 variables.
        let bad = Layout::new(&[("t", 3), ("h", 2), ("d", 3)]).unwrap();
        assert!(b.reshape("bad", x, &bad, "relabel").is_err());
        let z = b.transpose("z", y, &["h", "t", "d"], "relabel").unwrap();
        let w = b.select("w", z, &[("h", 2)], "relabel").unwrap();
        assert!(b.select("past", z, &[("h", 3)], "relabel").is_err());
        let sq = b.hadamard("sq", w, w, "activation").unwrap();
        let s = b.sum("s", z, "h", "activation").unwrap();
        b.output(sq);
        b.output(s);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let mut wit = Witness::default();
        wit.insert("x", random(&lx, &mut rng, 1000));
        let values = evaluate(&graph, &wit.values, false, &mut CostSheet::default()).unwrap();
        let xv = wit.values["x"].to_int().unwrap();
        let wv = values[graph.id("w").unwrap()].to_int().unwrap();
        for t in 0..3 {
            for d in 0..2 {
                assert_eq!(wv.get(&[t, d]), xv.get(&[t, 2 * 2 + d]));
            }
        }
        let zv = values[graph.id("z").unwrap()].to_int().unwrap();
        assert_eq!(zv.get(&[1, 2, 0]), xv.get(&[2, 2]));
        run(&graph, &wit).unwrap();

        let pcs = TrivialPcs;
        let public = statement(&graph, &pcs, &wit).unwrap();
        let other = wit.mutated("x", 5, F::ONE).unwrap();
        let (proof, _) = prove(&graph, &pcs, &other, &mut new_transcript(b"gkr-test")).unwrap();
        let mut tv = new_transcript(b"gkr-test");
        assert!(verify(&graph, &pcs, &public, &proof, &mut tv).is_err());
        let (proof, _) = prove(&graph, &pcs, &wit, &mut new_transcript(b"gkr-test")).unwrap();
        let mut forged = public.clone();
        forged.outputs.get_mut("sq").unwrap().evals_mut()[1] += F::ONE;
        let mut tv = new_transcript(b"gkr-test");
        assert!(verify(&graph, &pcs, &forged, &proof, &mut tv).is_err());
    }

    /// Placed terms stack two tensors along an axis neither has, at indices 1 and 3
    /// of five, the other indices zero; the proof verifies, and a changed input or a
    /// changed output is rejected. A placement on an axis of the tensor, or past the
    /// real positions, is refused, and so is an axis named twice in a term or a
    /// constant.
    #[test]
    fn placements() {
        let mut rng = SmallRng::seed_from_u64(71);
        let lx = Layout::new(&[("t", 3), ("e", 6)]).unwrap();
        let lo = Layout::new(&[("t", 3), ("c", 5), ("e", 6)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "place");
        let x = b.input("x", &lx).unwrap();
        let y = b.input("y", &lx).unwrap();
        assert!(
            b.linear(
                "on",
                &lx,
                vec![term_at(x, F::ONE, &[("e", 1)])],
                vec![],
                "a"
            )
            .is_err()
        );
        // An axis named twice, in a placement, a factor or a constant.
        let twice = Term {
            tensor: x,
            coeff: F::ONE,
            factor: vec![],
            at: vec![("c".into(), 1), ("c".into(), 3)],
        };
        assert!(b.linear("twice", &lo, vec![twice], vec![], "a").is_err());
        let twice = Term {
            tensor: x,
            coeff: F::ONE,
            factor: vec!["c".into()],
            at: vec![("c".into(), 1)],
        };
        assert!(b.linear("both", &lo, vec![twice], vec![], "a").is_err());
        let twice = Term {
            tensor: x,
            coeff: F::ONE,
            factor: vec!["c".into(), "c".into()],
            at: vec![],
        };
        assert!(b.linear("factor", &lo, vec![twice], vec![], "a").is_err());
        let constant = (F::ONE, vec!["c".to_string(), "c".to_string()]);
        assert!(
            b.linear("constant", &lo, vec![], vec![constant], "a")
                .is_err()
        );
        assert!(
            b.linear(
                "past",
                &lo,
                vec![term_at(x, F::ONE, &[("c", 5)])],
                vec![],
                "a"
            )
            .is_err()
        );
        let z = b
            .linear(
                "z",
                &lo,
                vec![
                    term_at(x, F::ONE, &[("c", 1)]),
                    term_at(y, F::TWO, &[("c", 3)]),
                ],
                vec![],
                "activation",
            )
            .unwrap();
        let sq = b.hadamard("sq", z, z, "activation").unwrap();
        b.output(sq);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let mut wit = Witness::default();
        wit.insert("x", random(&lx, &mut rng, 1000));
        wit.insert("y", random(&lx, &mut rng, 1000));
        let values = evaluate(&graph, &wit.values, false, &mut CostSheet::default()).unwrap();
        let (xv, yv) = (
            wit.values["x"].to_int().unwrap(),
            wit.values["y"].to_int().unwrap(),
        );
        let zv = values[graph.id("z").unwrap()].to_int().unwrap();
        for t in 0..3 {
            for e in 0..6 {
                assert_eq!(zv.get(&[t, 1, e]), xv.get(&[t, e]));
                assert_eq!(zv.get(&[t, 3, e]), 2 * yv.get(&[t, e]));
                for c in [0, 2, 4] {
                    assert_eq!(zv.get(&[t, c, e]), 0);
                }
            }
        }
        run(&graph, &wit).unwrap();

        let pcs = TrivialPcs;
        let public = statement(&graph, &pcs, &wit).unwrap();
        let other = wit.mutated("y", 7, F::ONE).unwrap();
        let (proof, _) = prove(&graph, &pcs, &other, &mut new_transcript(b"gkr-test")).unwrap();
        let mut tv = new_transcript(b"gkr-test");
        assert!(verify(&graph, &pcs, &public, &proof, &mut tv).is_err());
        let (proof, _) = prove(&graph, &pcs, &wit, &mut new_transcript(b"gkr-test")).unwrap();
        let mut forged = public.clone();
        let at = lo.flat_index(&[0, 2, 0]);
        forged.outputs.get_mut("sq").unwrap().evals_mut()[at] += F::ONE;
        let mut tv = new_transcript(b"gkr-test");
        assert!(verify(&graph, &pcs, &forged, &proof, &mut tv).is_err());
    }

    /// A pair lookup into a table committed with the parameters: the claim on its
    /// value column is opened against the parameter's commitment, which a prover
    /// that proves against another table cannot satisfy, under both commitments.
    #[test]
    fn committed_table() {
        committed_table_under(&TrivialPcs);
        committed_table_under(&crate::pcs::WhirPcs::default());
    }

    fn committed_table_under<P: Pcs<F, EF>>(pcs: &P)
    where
        P::Commitment: std::fmt::Debug,
    {
        let squares: Vec<i64> = (0..12).map(|j| j * j).collect();
        let graph_of = |values: &[i64]| {
            let table = Table::new("sq", 12, 0, &[("y", values)]).unwrap();
            let layout = Layout::new(&[("n", 5)]).unwrap();
            let mut b = Builder::new(CommitPolicy::default(), 20);
            b.scope("test", "table");
            b.committed_table(table).unwrap();
            let a = b.input("a", &layout).unwrap();
            let y = b.advice("y", &layout).unwrap();
            b.lookup("sq", "sq", &[(a, F::ONE), (y, F::ONE)]).unwrap();
            let out = b.combine("out", &[(y, F::ONE)], "activation").unwrap();
            b.output(out);
            b.finish(Grouping::PerTable).unwrap()
        };
        let witness_of = |graph: &Graph, ys: &[i64]| {
            let mut given = Witness::default();
            given.insert("a", Tensor::from_i64("n", &[3, 7, 0, 11, 7]).unwrap());
            given.insert("y", Tensor::from_i64("n", ys).unwrap());
            for (name, t) in table_columns(graph) {
                given.insert(&name, t);
            }
            complete(graph, &given, &mut CostSheet::default()).unwrap()
        };
        let graph = graph_of(&squares);
        assert_eq!(graph.table_params.len(), 1);
        let w = witness_of(&graph, &[9, 49, 0, 121, 49]);
        {
            let public = statement(&graph, pcs, &w).unwrap();
            let (proof, _) = prove(&graph, pcs, &w, &mut new_transcript(b"gkr-test")).unwrap();
            verify(
                &graph,
                pcs,
                &public,
                &proof,
                &mut new_transcript(b"gkr-test"),
            )
            .unwrap();
        }

        // A prover with a table changed at row 7, i.e. the same statement but 7² = 50,
        // proves under the commitment to the true table, which the verifier holds:
        // every sumcheck passes and the opening of the column rejects.
        let public = statement(&graph, pcs, &w).unwrap();
        let mut changed = squares.clone();
        changed[7] = 50;
        let forged_graph = graph_of(&changed);
        assert_eq!(forged_graph.describe(), graph.describe());
        let forged = witness_of(&forged_graph, &[9, 50, 0, 121, 50]);
        let true_column = table_columns(&graph).into_iter().next().unwrap().1;
        let known = Known::commit(pcs, &[("sq/y", &true_column)]).unwrap();
        let mut tp = new_transcript(b"gkr-test");
        let (proof, _) = prove_with(&forged_graph, pcs, &forged, &[&known], &[], &mut tp).unwrap();
        // The verifier's statement: the true column, then the input `a`, which the
        // prover commits itself.
        let a = Known::commit(pcs, &[("a", &forged.values["a"])]).unwrap();
        let mut claimed = public.clone();
        claimed.groups = vec![known.committed.clone(), a.committed];
        claimed.outputs = statement(&forged_graph, pcs, &forged).unwrap().outputs;
        let mut tv = new_transcript(b"gkr-test");
        let err = verify(&graph, pcs, &claimed, &proof, &mut tv).unwrap_err();
        assert!(
            matches!(&err, GkrError::Pcs(e) if e.to_string().contains("sq/y"))
                || (Pcs::<F, EF>::masked(pcs) && matches!(&err, GkrError::Rejected(_))),
            "{err}"
        );
        // Against the commitment to its own table, the same proof verifies: what binds
        // the table is the commitment the verifier holds, i.e. com_W.
        let mut own = claimed.clone();
        own.groups = statement(&forged_graph, pcs, &forged).unwrap().groups;
        let mut tp = new_transcript(b"gkr-test");
        let (proof, _) = prove(&forged_graph, pcs, &forged, &mut tp).unwrap();
        let mut tv = new_transcript(b"gkr-test");
        verify(&graph, pcs, &own, &proof, &mut tv).unwrap();
    }

    /// A graph of two inputs and their sum, its witness and its statement.
    fn sum_graph() -> (Graph, Witness) {
        let layout = Layout::new(&[("n", 5)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "sources");
        let a = b.input("a", &layout).unwrap();
        let c = b.input("c", &layout).unwrap();
        let out = b
            .combine("out", &[(a, F::ONE), (c, F::ONE)], "activation")
            .unwrap();
        b.output(out);
        let graph = b.finish(Grouping::PerTable).unwrap();
        let mut given = Witness::default();
        given.insert("a", Tensor::from_i64("n", &[1, 2, 3, 4, 5]).unwrap());
        given.insert("c", Tensor::from_i64("n", &[7, 0, -2, 9, 1]).unwrap());
        let w = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        (graph, w)
    }

    /// Where the verifier finds the inputs: it refuses a tensor committed twice, a
    /// member of another layout or not zero-padded, a public value of another layout
    /// or nonzero off its real positions, and an input with no commitment.
    #[test]
    fn sources_refuse() {
        let (graph, w) = sum_graph();
        let pcs = TrivialPcs;
        let public = statement(&graph, &pcs, &w).unwrap();
        let (proof, _) = prove(&graph, &pcs, &w, &mut new_transcript(b"s")).unwrap();
        let verdict = |p: &Public<_>| verify(&graph, &pcs, p, &proof, &mut new_transcript(b"s"));
        verdict(&public).unwrap();
        let refused = |p: &Public<_>, why: &str| {
            let r = verdict(p);
            assert!(
                matches!(&r, Err(GkrError::Rejected(m)) if m.contains(why)),
                "{why}: {r:?}"
            );
        };
        let mut twice = public.clone();
        twice.groups.push(twice.groups[0].clone());
        refused(&twice, "committed twice");
        let mut other = public.clone();
        other.groups[0].members[0].1.layout = Layout::new(&[("n", 6)]).unwrap();
        refused(&other, "another layout");
        let mut loose = public.clone();
        loose.groups[0].members[0].1.zero_padded = false;
        refused(&loose, "another layout");
        let mut none = public.clone();
        none.groups.clear();
        refused(&none, "no commitment");
        // The inputs as public values: of another layout, and nonzero on the padding.
        let mut values = public.clone();
        values.groups.clear();
        values.values = [("a", &w.values["a"]), ("c", &w.values["c"])]
            .into_iter()
            .map(|(n, t)| (n.to_string(), t.clone()))
            .collect();
        let (by_value, _) = prove_with(
            &graph,
            &pcs,
            &w,
            &[],
            &["a", "c"],
            &mut new_transcript(b"s"),
        )
        .unwrap();
        verify(&graph, &pcs, &values, &by_value, &mut new_transcript(b"s")).unwrap();
        let mut wide = values.clone();
        wide.values.insert(
            "a".into(),
            Tensor::from_i64("n", &[1, 2, 3, 4, 5, 6]).unwrap(),
        );
        refused(&wide, "another layout");
        let mut padded = values.clone();
        padded.values.get_mut("a").unwrap().evals_mut()[6] = F::ONE;
        refused(&padded, "nonzero off its real positions");
    }

    /// The claim on a public value: a prover which binds the verifier's values and
    /// sweeps another input, on which every relation holds, is refused at the
    /// verifier's evaluation of the value.
    #[test]
    fn public_values_are_evaluated() {
        let (graph, w) = sum_graph();
        let pcs = TrivialPcs;
        let names = ["a", "c"];
        let mut public = statement(&graph, &pcs, &w).unwrap();
        public.groups.clear();
        public.values = names
            .iter()
            .map(|&n| (n.to_string(), w.values[n].clone()))
            .collect();
        let mut given = Witness::default();
        given.insert("a", Tensor::from_i64("n", &[1, 2, 4, 4, 5]).unwrap());
        given.insert("c", w.values["c"].clone());
        let other = complete(&graph, &given, &mut CostSheet::default()).unwrap();
        public.outputs = statement(&graph, &pcs, &other).unwrap().outputs;
        let (proof, _) = prove_bound(
            &graph,
            &pcs,
            &[&other],
            &[],
            &names,
            Forge {
                bound: Some(std::slice::from_ref(&public.values)),
                ..HONEST
            },
            &mut new_transcript(b"s"),
        )
        .unwrap();
        let r = verify(&graph, &pcs, &public, &proof, &mut new_transcript(b"s"));
        assert!(
            matches!(&r, Err(GkrError::Rejected(m)) if m.contains("not the public value"))
                || (Pcs::<F, EF>::masked(&pcs) && matches!(&r, Err(GkrError::Rejected(_)))),
            "{r:?}"
        );
    }

    /// A rescale by 2^0 is refused: its remainder would be range-checked to one bit,
    /// so that `acc = q + r` with `r` in {0, 1} would leave the quotient free by one.
    #[test]
    fn exact_rescale_is_refused() {
        let layout = Layout::new(&[("t", 3)]).unwrap();
        let mut b = Builder::new(CommitPolicy::default(), 20);
        b.scope("test", "rescale");
        let x = b.input("x", &layout).unwrap();
        assert!(matches!(b.rescale("q", x, 0), Err(GkrError::Graph(_))));
        assert!(b.rescale("q", x, 1).is_ok());
    }
}
