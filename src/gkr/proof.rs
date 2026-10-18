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
//!    opened and reduced through; a claim on a mask is evaluated by the verifier;
//! 5. open the kept claims, one opening per commitment they reach, the claims on a
//!    public value being evaluated by the verifier.
//!
//! Since a node's consumers come after it, the sweep reaches a node once all its
//! claims are known. The prover times every step and adds it to the cost sheet.

use std::collections::BTreeMap;
use std::time::Instant;

use p3_field::{Field, PrimeCharacteristicRing, PrimeField64};
use p3_keccak::Keccak256Hash;
use p3_symmetric::CryptographicHasher;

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
#[derive(Clone, Debug)]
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
        }
    }
}

#[derive(Clone, Debug)]
pub struct Proof<C, O> {
    /// The commitment to the advice, one group of every advice node in node order,
    /// when the graph has advice.
    pub advice: Option<C>,
    pub steps: Vec<Step>,
    /// One opening per commitment which a kept claim reaches, the statement's
    /// commitments in their order and the advice last.
    pub openings: Vec<O>,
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
        let (commitment, data) = pcs.commit(&members)?;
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
        ProofSize {
            messages: 16 * self.steps.iter().map(Step::len).sum::<usize>(),
            commitments: self.advice.iter().map(|c| pcs.commitment_bytes(c)).sum(),
            openings: self.openings.iter().map(|o| pcs.opening_bytes(o)).sum(),
        }
    }
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    Keccak256Hash.hash_iter_slices([bytes])
}

fn values_digest(t: &Tensor<F>) -> [u8; 32] {
    let mut bytes = Vec::with_capacity(8 * t.evals().len());
    for v in t.evals() {
        bytes.extend_from_slice(&v.as_canonical_u64().to_le_bytes());
    }
    digest(&bytes)
}

/// The claims on every node, as the walk produces them. The sweep discharges the
/// nodes from the last to the first, so that a claim on a node it has passed would
/// never be discharged: such a claim is refused, and every list is empty at the end.
struct Claims<'g> {
    graph: &'g Graph,
    by_node: Vec<Vec<Claim<EF>>>,
    /// The nodes below this one are still to be swept.
    limit: Id,
}

impl<'g> Claims<'g> {
    fn new(graph: &'g Graph) -> Self {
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
fn relabel_point(n_in: usize, vars: &[usize], fixed: &[(usize, bool)], point: &[EF]) -> Vec<EF> {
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
fn named(what: &str, e: impl Into<GkrError>) -> GkrError {
    GkrError::Rejected(format!("{what}: {}", e.into()))
}

/// The groups of a product's instances: `(first instance, log size)`, the binary
/// decomposition of the real count from the largest group, or one group of the
/// padded count when the count is a power of two or there is no instance axis.
fn instance_groups(graph: &Graph, a: Id, a_op: &Operand) -> Option<Vec<(usize, usize)>> {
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
fn slice_leading(t: &Tensor<F>, start: usize, k: usize) -> Result<Tensor<F>> {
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
fn prefix(start: usize, k: usize, log: usize) -> Vec<EF> {
    let bits = log - k;
    (0..bits)
        .map(|b| EF::from_bool((start >> (log - 1 - b)) & 1 == 1))
        .collect()
}

fn with_prefix(op: &Operand, prefix: &[EF], point: Vec<EF>) -> Vec<EF> {
    if op.instance.is_some() {
        [prefix, &point].concat()
    } else {
        point
    }
}

fn group_shape(graph: &Graph, node: &Node, edge: &Edge, k: usize) -> Result<MatmulShape> {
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

fn zero_shape(graph: &Graph, layout: &Layout, terms: &[(Id, F)]) -> Result<ZeroCheckShape<F>> {
    let named: Vec<(&str, F)> = terms
        .iter()
        .map(|&(i, c)| (graph.nodes[i].name.as_str(), c))
        .collect();
    Ok(ZeroCheckShape::new(layout, &named)?)
}

fn product_shape(graph: &Graph, leaves: Id, axis: &str) -> Result<ProductShape> {
    let n = &graph.nodes[leaves];
    Ok(ProductShape::new(
        &n.layout,
        axis,
        &n.name,
        &format!("{}/product", n.name),
    )?)
}

fn hadamard_shape(graph: &Graph, node: &Node, a: Id, b: Id) -> Result<HadamardShape> {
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
enum Source {
    Member(usize, usize),
    Value,
}

/// Where every input and parameter of the graph is: in exactly one commitment, as a
/// member of the same real positions and zero off them, or among the public values,
/// zero off its real positions too.
fn sources<C>(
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
/// and the parameters with their members, the public values and the outputs.
fn bind_statement<P, T>(
    graph: &Graph,
    pcs: &P,
    groups: &[&Committed<P::Commitment>],
    values: &BTreeMap<String, Tensor<F>>,
    outputs: &BTreeMap<String, Tensor<F>>,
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
    t.observe_base(F::from_u64(values.len() as u64));
    for (name, v) in values {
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
    Ok(())
}

/// The members of the statement's own commitment: every input and parameter which
/// is neither in a commitment made outside the proof nor a public value.
fn fresh_members(graph: &Graph, known: &[&Committed<impl Sized>], values: &[&str]) -> Vec<Id> {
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
        groups.push(Known::commit(pcs, &tensors)?.committed);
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

struct Timer<'s> {
    sheet: &'s mut CostSheet,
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
    prove_bound(graph, pcs, witness, known, values, None, t)
}

/// `prove_with`, binding the public values `bound` when given rather than the
/// witness's: a forging prover, which binds the verifier's values and sweeps others.
fn prove_bound<P, T>(
    graph: &Graph,
    pcs: &P,
    witness: &Witness,
    known: &[&Known<P>],
    values: &[&str],
    bound: Option<&BTreeMap<String, Tensor<F>>>,
    t: &mut T,
) -> Result<(ProofOf<P>, CostSheet)>
where
    P: Pcs<F, EF>,
    T: Transcript<F, EF>,
{
    let mut sheet = graph.counts.clone();
    let start = Instant::now();
    let values_of = evaluate(graph, &witness.values, false, &mut sheet)?;
    sheet.add(
        "proof: witness",
        "derived tensors",
        "evaluate",
        &Cost::time(start.elapsed().as_secs_f64()),
    );
    let mut timer = Timer { sheet: &mut sheet };
    let at = |n: &Node| -> (String, String) { (n.category.clone(), n.site.clone()) };

    // 1. The statement and the commitments.
    let known_c: Vec<&Committed<P::Commitment>> = known.iter().map(|k| &k.committed).collect();
    let fresh = fresh_members(graph, &known_c, values);
    let fresh_group = if fresh.is_empty() {
        None
    } else {
        let s = Instant::now();
        let tensors: Vec<(&str, &Tensor<F>)> = fresh
            .iter()
            .map(|&i| (graph.nodes[i].name.as_str(), &values_of[i]))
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
    let public_values: BTreeMap<String, Tensor<F>> = values
        .iter()
        .map(|&name| {
            let id = graph
                .id(name)
                .ok_or_else(|| GkrError::Graph(format!("no public value {name}")))?;
            Ok((name.to_string(), values_of[id].clone()))
        })
        .collect::<Result<_>>()?;
    let public_values = bound.cloned().unwrap_or(public_values);
    let source = sources(graph, &groups, &public_values)?;
    let outputs: BTreeMap<String, Tensor<F>> = graph
        .outputs
        .iter()
        .map(|&o| (graph.nodes[o].name.clone(), values_of[o].clone()))
        .collect();
    bind_statement(graph, pcs, &groups, &public_values, &outputs, t)?;
    let mut proof = Proof {
        advice: None,
        steps: Vec::new(),
        openings: Vec::new(),
    };
    let advice: Vec<Id> = (0..graph.nodes.len())
        .filter(|&i| graph.nodes[i].kind.is_advice())
        .collect();
    let advice_members: Vec<Member> = advice
        .iter()
        .map(|&i| {
            Member::new(
                graph.nodes[i].layout.clone(),
                graph.nodes[i].kind.zero_padded(),
            )
        })
        .collect();
    let advice_data = if advice.is_empty() {
        None
    } else {
        let s = Instant::now();
        let tensors: Vec<(&Tensor<F>, bool)> = advice
            .iter()
            .map(|&i| (&values_of[i], graph.nodes[i].kind.zero_padded()))
            .collect();
        let (c, d) = pcs.commit(&tensors)?;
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
    let values = &values_of;

    // 2. The constraints: the lookups first, then the zero-checks and products.
    let mut claims = Claims::new(graph);
    for (i, inst) in graph.logup.instances().iter().enumerate() {
        let s = Instant::now();
        let members = graph.logup.members(i);
        let columns: Vec<Vec<&Tensor<F>>> = members
            .iter()
            .map(|&m| graph.sites[m].columns.iter().map(|&c| &values[c]).collect())
            .collect();
        let table = graph.table(inst.table().name())?;
        let mult = graph
            .id(&inst.multiplicity_name())
            .ok_or_else(|| GkrError::Graph(format!("no node {}", inst.multiplicity_name())))?;
        let (p, out) = lookup::prove::<F, EF, T>(inst, table, &columns, values[mult].evals(), t)?;
        for site in out.lookups {
            claims.extend(site)?;
        }
        claims.add(out.multiplicity)?;
        // A committed table column is opened; a public one the verifier evaluates.
        for (k, c) in out.table.into_iter().enumerate() {
            if let Some(id) = graph.table_param(inst.table().name(), k) {
                claims.add(Claim::new(&graph.nodes[id].name, c.point, c.value))?;
            }
        }
        proof.steps.push(Step::Lookup(p));
        // The instance's time, shared by its trees in proportion to their leaves.
        let seconds = s.elapsed().as_secs_f64();
        let rows = inst.table().padded_size();
        let leaves: Vec<usize> = members
            .iter()
            .map(|&m| graph.sites[m].shape.layout().len())
            .collect();
        let total = (rows + leaves.iter().sum::<usize>()) as f64;
        for (&m, &l) in members.iter().zip(&leaves) {
            let site = &graph.sites[m];
            let kind = if site.range { "range" } else { "lookup" };
            timer.sheet.add(
                &site.category,
                &site.name,
                kind,
                &Cost {
                    sumcheck_terms: l as u64 - 1,
                    seconds: seconds * l as f64 / total,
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
                proof.steps.push(Step::ZeroCheck(p));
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
                proof.steps.push(Step::Product(p));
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
        let (cat, site) = at(n);
        let claim = if cs.len() == 1 {
            cs.pop().unwrap()
        } else {
            let s = Instant::now();
            let (p, c) = batch::prove::<F, EF, T>(&values[i], &n.name, &cs, t)?;
            proof.steps.push(Step::Batch(p));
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
                t.observe_exts(&vs);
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
                        t.observe_exts(&group_values);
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
            proof.steps.push(step);
            timer.add((&cat, &site), kind, s, cost);
        }
    }

    claims.check_empty()?;

    // 5. The openings: one per commitment which a kept claim reaches, the public
    // values being the verifier's.
    let mut on_group: Vec<Vec<(usize, Id, Claim<EF>)>> = vec![Vec::new(); groups.len()];
    let mut on_advice: Vec<(usize, Id, Claim<EF>)> = Vec::new();
    for (i, claim) in kept {
        match source[i] {
            Some(Source::Member(g, j)) => on_group[g].push((j, i, claim)),
            Some(Source::Value) => {}
            None => {
                let j = advice.binary_search(&i).map_err(|_| {
                    GkrError::Graph(format!("a kept claim on {}", graph.nodes[i].name))
                })?;
                on_advice.push((j, i, claim));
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
            .map(|(j, i, c)| Opened {
                member: *j,
                claim: c,
                tensor: &values[*i],
            })
            .collect();
        proof
            .openings
            .push(pcs.open(datas[g], &groups[g].member_layouts(), &opened, t)?);
        let ids: Vec<Id> = claims.iter().map(|(_, i, _)| *i).collect();
        spread(
            &mut timer,
            graph,
            &ids,
            "open",
            s.elapsed().as_secs_f64(),
            false,
        );
    }
    if let Some(d) = &advice_data {
        let s = Instant::now();
        let opened: Vec<Opened<'_, F, EF>> = on_advice
            .iter()
            .map(|(j, i, c)| Opened {
                member: *j,
                claim: c,
                tensor: &values[*i],
            })
            .collect();
        proof
            .openings
            .push(pcs.open(d, &advice_members, &opened, t)?);
        let ids: Vec<Id> = on_advice.iter().map(|(_, i, _)| *i).collect();
        spread(
            &mut timer,
            graph,
            &ids,
            "open",
            s.elapsed().as_secs_f64(),
            false,
        );
    }
    Ok((proof, sheet))
}

/// The time of one commitment or opening of several nodes, shared by the nodes in
/// proportion to their entries, with the committed entries when `entries`.
fn spread(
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
    let groups: Vec<&Committed<P::Commitment>> = public.groups.iter().collect();
    let source = sources(graph, &groups, &public.values)?;
    bind_statement(graph, pcs, &groups, &public.values, &public.outputs, t)?;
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
    let mut claims = Claims::new(graph);
    for inst in graph.logup.instances() {
        let step = next(&mut steps, "lookup")?;
        let Step::Lookup(p) = step else {
            return Err(wrong("lookup", step));
        };
        let out =
            lookup::verify(inst, p, t).map_err(|e| named(&format!("lookup {}", inst.name()), e))?;
        for site in out.lookups {
            claims.extend(site)?;
        }
        claims.add(out.multiplicity)?;
        let table = graph.table(inst.table().name())?;
        for (k, c) in out.table.iter().enumerate() {
            if let Some(id) = graph.table_param(inst.table().name(), k) {
                claims.add(Claim::new(&graph.nodes[id].name, c.point.clone(), c.value))?;
            } else if table.column_eval(k, &c.point) != c.value {
                return Err(GkrError::Rejected(format!(
                    "{}: the claim is not the public table at its point",
                    c.tensor
                )));
            }
        }
    }
    for c in &graph.constraints {
        match c {
            Constraint::ZeroCheck {
                name,
                layout,
                terms,
                ..
            } => {
                let shape = zero_shape(graph, layout, terms)?;
                let step = next(&mut steps, "zero-check")?;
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
                let step = next(&mut steps, "product")?;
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
        let value = public.outputs[&n.name].eval(&point);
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
        let claim = if cs.len() == 1 {
            cs.pop().unwrap()
        } else {
            let step = next(&mut steps, "batch")?;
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
                let step = next(&mut steps, "linear")?;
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
                let step = next(&mut steps, "element-wise product")?;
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
                let step = next(&mut steps, "product")?;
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
    if steps.next().is_some() {
        return Err(GkrError::Rejected("the proof has steps left".into()));
    }
    claims.check_empty()?;

    // The openings: the public values here, every commitment which a kept claim
    // reaches by its opening, in the order of the prover.
    let mut on_group: Vec<Vec<(usize, &Claim<EF>)>> = vec![Vec::new(); groups.len()];
    let mut on_advice: Vec<(usize, &Claim<EF>)> = Vec::new();
    for (i, claim) in &kept {
        let n = &graph.nodes[*i];
        match source[*i] {
            Some(Source::Member(g, j)) => on_group[g].push((j, claim)),
            Some(Source::Value) => {
                let v = &public.values[&n.name];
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
                on_advice.push((j, claim));
            }
        }
    }
    let advice_members: Vec<Member> = advice
        .iter()
        .map(|&i| {
            Member::new(
                graph.nodes[i].layout.clone(),
                graph.nodes[i].kind.zero_padded(),
            )
        })
        .collect();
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
    // Every committed tensor of the graph is opened: a commitment no claim reaches
    // binds nothing.
    let opened: std::collections::BTreeSet<Id> = kept.iter().map(|(i, _)| *i).collect();
    for (i, n) in graph.nodes.iter().enumerate() {
        if n.kind.is_committed() && source[i] != Some(Source::Value) && !opened.contains(&i) {
            return Err(GkrError::Rejected(format!(
                "{} is committed and never opened",
                n.name
            )));
        }
    }
    Ok(())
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
            for (name, t) in graph.table_columns() {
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
        let true_column = graph.table_columns().into_iter().next().unwrap().1;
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
            matches!(&err, GkrError::Pcs(e) if e.to_string().contains("sq/y")),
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
            &other,
            &[],
            &names,
            Some(&public.values),
            &mut new_transcript(b"s"),
        )
        .unwrap();
        let r = verify(&graph, &pcs, &public, &proof, &mut new_transcript(b"s"));
        assert!(
            matches!(&r, Err(GkrError::Rejected(m)) if m.contains("not the public value")),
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
