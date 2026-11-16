//! The prover's values: the committed tensors it is given, the derived tensors it
//! computes by evaluating their edges in node order, and the advice it derives
//! itself, the limbs of the range checks and the multiplicities of the lookups.
//!
//! The prover evaluates the derived tensors from whatever advice it holds and never
//! checks a relation: an advice value which breaks a relation reaches the verifier,
//! which is what the soundness tests rely on. `complete` derives the honest limbs
//! and multiplicities from the given advice, and is the step which fails on a value
//! outside its range or a tuple outside its table.
//!
//! Every node's values are held narrow (`Values`), each node at the narrowest width
//! of its own entries, and widened to the field where a step reads them.

use std::collections::BTreeMap;
use std::time::Instant;

use p3_field::PrimeCharacteristicRing;
use rayon::prelude::*;

use super::cost::{Cost, CostSheet};
use super::graph::{Edge, Graph, Id, Kind};
use super::{GkrError, Result};
use crate::logup;
use crate::poly::{Evals, F, Layout, Tensor, Values};
use crate::sumcheck::matmul::Operand;

/// The committed tensors by name: inputs, parameters, advice, limbs, multiplicities.
#[derive(Clone, Debug, Default)]
pub struct Witness {
    pub values: BTreeMap<String, Values>,
}

impl Witness {
    /// A tensor under a name, at the narrowest width of its values.
    pub fn insert(&mut self, name: &str, tensor: impl Into<Values>) {
        self.values.insert(name.to_string(), tensor.into());
    }

    /// For the tests only: the witness with one entry of one tensor changed by
    /// `delta`.
    #[doc(hidden)]
    pub fn mutated(&self, name: &str, index: usize, delta: F) -> Result<Self> {
        let mut out = self.clone();
        let t = out
            .values
            .get_mut(name)
            .ok_or_else(|| GkrError::Graph(format!("no committed tensor {name}")))?;
        let mut wide = t.to_tensor();
        wide.evals_mut()[index] += delta;
        *t = Values::wide(wide);
        Ok(out)
    }
}

/// Which bits of a flat index are real on some axes: per axis, its least
/// significant bit, its width and its real size.
pub(crate) struct AxisMask {
    fields: Vec<(usize, usize, usize)>,
}

impl AxisMask {
    pub(crate) fn new(layout: &Layout, axes: &[String]) -> Result<Self> {
        let n = layout.num_variables();
        let fields = axes
            .iter()
            .map(|a| {
                let i = layout.index_of(a)?;
                let vars = layout.vars(i);
                Ok((n - vars.end, vars.len(), layout.axes()[i].size))
            })
            .collect::<Result<_>>()?;
        Ok(Self { fields })
    }

    #[inline]
    pub(crate) fn real(&self, x: usize) -> bool {
        self.fields
            .iter()
            .all(|&(lsb, w, size)| (x >> lsb) & ((1 << w) - 1) < size)
    }
}

/// Which bits of a flat index hold a given index of some axes: per axis, its least
/// significant bit, its width and the index.
pub(crate) struct AxisAt {
    fields: Vec<(usize, usize, usize)>,
}

impl AxisAt {
    pub(crate) fn new(layout: &Layout, at: &[(String, usize)]) -> Result<Self> {
        let n = layout.num_variables();
        let fields = at
            .iter()
            .map(|(a, j)| {
                let i = layout.index_of(a)?;
                let vars = layout.vars(i);
                Ok((n - vars.end, vars.len(), *j))
            })
            .collect::<Result<_>>()?;
        Ok(Self { fields })
    }

    #[inline]
    pub(crate) fn hit(&self, x: usize) -> bool {
        self.fields
            .iter()
            .all(|&(lsb, w, j)| (x >> lsb) & ((1 << w) - 1) == j)
    }
}

fn linear(
    layout: &Layout,
    terms: &[(&Values, F, AxisMask, AxisAt)],
    constants: &[(F, AxisMask)],
) -> Result<Values> {
    let projections = terms
        .iter()
        .map(|(t, _, _, _)| layout.projection(t.layout()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(Values::build(layout.clone(), 1, |start, out| {
        for (i, o) in out.iter_mut().enumerate() {
            let x = start + i;
            let mut v = F::ZERO;
            for ((t, c, m, at), p) in terms.iter().zip(&projections) {
                if m.real(x) && at.hit(x) {
                    v += *c * t.at(p.apply(x));
                }
            }
            for (c, m) in constants {
                if m.real(x) {
                    v += *c;
                }
            }
            *o = v;
        }
    }))
}

fn hadamard(a: &Values, b: &Values) -> Result<Values> {
    let layout = a.layout();
    if b.layout() == layout {
        return Ok(Values::build(layout.clone(), 1, |start, out| {
            for (i, o) in out.iter_mut().enumerate() {
                *o = a.at(start + i) * b.at(start + i);
            }
        }));
    }
    let proj = layout.projection(b.layout())?;
    Ok(Values::build(layout.clone(), 1, |start, out| {
        for (i, o) in out.iter_mut().enumerate() {
            let x = start + i;
            *o = a.at(x) * b.at(proj.apply(x));
        }
    }))
}

/// The stride of each role of an operand: instance, free and contraction axes, in
/// the padded flat index.
fn strides(layout: &Layout, op: &Operand) -> Result<(usize, usize, usize)> {
    let n = layout.num_variables();
    let stride = |name: &str| -> Result<usize> {
        let i = layout.index_of(name)?;
        Ok(1 << (n - layout.vars(i).end))
    };
    if layout.ndim() != 2 + usize::from(op.instance.is_some()) {
        return Err(GkrError::Graph(format!(
            "{}: an operand has its instance, free and contraction axes only",
            op.name
        )));
    }
    let inst = match &op.instance {
        Some(i) => stride(i)?,
        None => 0,
    };
    Ok((inst, stride(&op.free)?, stride(&op.contract)?))
}

/// `C(i, t, m) = Σ_k A(i, t, k) · B(i, k, m)` on the padded tensors.
fn matmul(
    a: &Values,
    a_op: &Operand,
    b: &Values,
    b_op: &Operand,
    output: &Layout,
) -> Result<Values> {
    let (ai, at, ak) = strides(a.layout(), a_op)?;
    let (bi, bm, bk) = strides(b.layout(), b_op)?;
    let pad = |l: &Layout, n: &str| l.axis(n).map(|x| x.padded_size());
    // The product is zero on the padded instances, which the grouping of the
    // instances by powers of two leaves out of every sumcheck.
    let (instances, real) = match &a_op.instance {
        Some(i) => (pad(a.layout(), i)?, a.layout().axis(i)?.size),
        None => (1, 1),
    };
    let (t, k, m) = (
        pad(a.layout(), &a_op.free)?,
        pad(a.layout(), &a_op.contract)?,
        pad(b.layout(), &b_op.free)?,
    );
    // The second operand is a matrix of weights, keys or values, of a size of the
    // model's: widened whole. A row of the first is widened at a time.
    let be = b.to_vec();
    // One row `(i, t)` of the output per task, written in place, then narrowed: an
    // output may be wide, e.g. an accumulator, and is made once.
    let mut evals = F::zero_vec(instances * t * m);
    evals.par_chunks_mut(m).enumerate().for_each_init(
        Vec::new,
        |row_a: &mut Vec<F>, (row, out)| {
            let (i, tt) = (row / t, row % t);
            if i >= real {
                return;
            }
            let b_inst = if b_op.instance.is_some() { i * bi } else { 0 };
            let a_row = i * ai + tt * at;
            row_a.clear();
            row_a.extend((0..k).map(|kk| a.at(a_row + kk * ak)));
            for (mm, o) in out.iter_mut().enumerate() {
                let b_row = b_inst + mm * bm;
                *o = (0..k).map(|kk| row_a[kk] * be[b_row + kk * bk]).sum();
            }
        },
    );
    Ok(Values::narrow(Tensor::new(output.clone(), evals)?))
}

fn sum(input: &Values, axis: &str, output: &Layout) -> Result<Values> {
    let layout = input.layout();
    let i = layout.index_of(axis)?;
    let vars = layout.vars(i);
    let low = layout.num_variables() - vars.end;
    let width = vars.len();
    Ok(Values::build(output.clone(), 1, |start, out| {
        for (j, o) in out.iter_mut().enumerate() {
            let y = start + j;
            let (hi, lo) = (y >> low, y & ((1 << low) - 1));
            *o = (0..1usize << width)
                .map(|a| input.at((((hi << width) | a) << low) | lo))
                .sum();
        }
    }))
}

/// The input's values under the variables of a relabeling: output variable `j` is
/// input variable `vars[j]`, the variables of `fixed` constant. A variable `v` of `n`
/// is the bit `n − 1 − v` of the flat index.
fn relabel(
    input: &Values,
    vars: &[usize],
    fixed: &[(usize, bool)],
    output: &Layout,
) -> Result<Values> {
    let (n_in, n_out) = (input.num_variables(), vars.len());
    if n_out != output.num_variables() || n_out + fixed.len() != n_in {
        return Err(GkrError::Graph(format!(
            "a relabeling of {n_in} variables to {}",
            output.describe()
        )));
    }
    let base: usize = fixed
        .iter()
        .filter(|&&(_, b)| b)
        .map(|&(v, _)| 1usize << (n_in - 1 - v))
        .sum();
    let moves: Vec<(usize, usize)> = vars
        .iter()
        .enumerate()
        .map(|(j, &v)| (n_out - 1 - j, n_in - 1 - v))
        .collect();
    Ok(Values::build(output.clone(), 1, |start, out| {
        for (j, o) in out.iter_mut().enumerate() {
            let y = start + j;
            let x = moves
                .iter()
                .fold(base, |x, &(o, i)| x | (((y >> o) & 1) << i));
            *o = input.at(x);
        }
    }))
}

/// The limbs of the range check of a tensor at its real positions, zero elsewhere.
fn limbs(value: &Values, check: &logup::RangeCheck) -> Result<Vec<Values>> {
    let layout = value.layout();
    let is_real = layout.real_fn();
    let len = layout.len();
    let real: Vec<usize> = (0..len)
        .into_par_iter()
        .with_min_len(1 << 12)
        .filter(|&x| is_real(x))
        .collect();
    let ints = real
        .par_iter()
        .with_min_len(1 << 12)
        .map(|&x| value.int_at(x))
        .collect::<std::result::Result<Vec<i64>, _>>()?;
    // The real positions are in increasing order: position `x` is real when it is
    // the next of them, and holds the limb of its rank.
    let rank: Vec<u32> = if real.len() == len {
        Vec::new()
    } else {
        let mut rank = vec![u32::MAX; len];
        for (r, &x) in real.iter().enumerate() {
            rank[x] = r as u32;
        }
        rank
    };
    check
        .split(&ints)?
        .into_par_iter()
        .map(|limb| {
            let padded: Vec<i64> = if rank.is_empty() {
                limb
            } else {
                rank.par_iter()
                    .with_min_len(1 << 12)
                    .map(|&r| if r == u32::MAX { 0 } else { limb[r as usize] })
                    .collect()
            };
            Ok(Values::from_ints(layout.clone(), &padded)?)
        })
        .collect()
}

/// The given tensors of an evaluation: read and copied, or moved out of.
enum Given<'a> {
    Read(&'a BTreeMap<String, Values>),
    Moved(BTreeMap<String, Values>),
}

impl Given<'_> {
    fn take(&mut self, name: &str) -> Option<Values> {
        match self {
            Given::Read(m) => m.get(name).cloned(),
            Given::Moved(m) => m.remove(name),
        }
    }
}

/// Every node's values: the given committed tensors, the masks, and the derived
/// tensors computed in node order. With `derive`, missing limbs and multiplicities
/// are derived honestly, and their time is added to `sheet`.
pub fn evaluate(
    graph: &Graph,
    given: &BTreeMap<String, Values>,
    derive: bool,
    sheet: &mut CostSheet,
) -> Result<Vec<Values>> {
    evaluate_given(graph, Given::Read(given), derive, sheet)
}

fn evaluate_given(
    graph: &Graph,
    mut given: Given<'_>,
    derive: bool,
    sheet: &mut CostSheet,
) -> Result<Vec<Values>> {
    // The multiplicities which are not given, with their instances.
    let mut missing: Vec<(Id, usize)> = Vec::new();
    let mut values: Vec<Option<Values>> = vec![None; graph.nodes.len()];
    // The limbs of a value, split once for all of them.
    let mut split: BTreeMap<Id, Vec<Values>> = BTreeMap::new();
    fn get(values: &[Option<Values>], i: Id) -> &Values {
        values[i].as_ref().expect("a node reads an earlier node")
    }
    let mut parts = crate::profile::Parts::default();
    for (i, node) in graph.nodes.iter().enumerate() {
        let start = Instant::now();
        let part = match &node.kind {
            Kind::Input | Kind::Param | Kind::Advice => "given",
            Kind::Limb { .. } => "limbs",
            Kind::Multiplicity { .. } => "multiplicity",
            Kind::Mask => "mask",
            Kind::Derived { edge, .. } => match edge {
                Edge::Linear { .. } => "linear",
                Edge::Hadamard { .. } => "hadamard",
                Edge::Matmul { .. } => "matmul",
                Edge::Sum { .. } => "sum",
                Edge::Relabel { .. } => "relabel",
            },
        };
        let value = match &node.kind {
            Kind::Input | Kind::Param | Kind::Advice => given
                .take(&node.name)
                .ok_or_else(|| GkrError::Graph(format!("no value for {}", node.name)))?,
            Kind::Limb { of, check, k } => match given.take(&node.name) {
                Some(t) => t,
                None if derive => {
                    if !split.contains_key(of) {
                        split.insert(*of, limbs(get(&values, *of), check)?);
                    }
                    let t = split[of][*k].clone();
                    sheet.add(
                        &node.category,
                        &node.site,
                        "limbs",
                        &Cost::time(start.elapsed().as_secs_f64()),
                    );
                    t
                }
                None => return Err(GkrError::Graph(format!("no value for {}", node.name))),
            },
            Kind::Multiplicity { instance } => match given.take(&node.name) {
                Some(t) => t,
                // Filled below, once every column is known.
                None => {
                    missing.push((i, *instance));
                    Values::from_ints(node.layout.clone(), &vec![0; node.layout.len()])?
                }
            },
            Kind::Mask => {
                let real = node.layout.real_fn();
                Values::build(node.layout.clone(), 1, |start, out| {
                    for (j, o) in out.iter_mut().enumerate() {
                        *o = F::from_bool(real(start + j));
                    }
                })
            }
            Kind::Derived { edge, .. } => match edge {
                Edge::Linear { terms, constants } => {
                    let terms = terms
                        .iter()
                        .map(|t| {
                            Ok((
                                get(&values, t.tensor),
                                t.coeff,
                                AxisMask::new(&node.layout, &t.factor)?,
                                AxisAt::new(&node.layout, &t.at)?,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let constants = constants
                        .iter()
                        .map(|(c, axes)| Ok((*c, AxisMask::new(&node.layout, axes)?)))
                        .collect::<Result<Vec<_>>>()?;
                    linear(&node.layout, &terms, &constants)?
                }
                Edge::Hadamard { a, b } => hadamard(get(&values, *a), get(&values, *b))?,
                Edge::Matmul {
                    a, b, a_op, b_op, ..
                } => matmul(get(&values, *a), a_op, get(&values, *b), b_op, &node.layout)?,
                Edge::Sum { input, axis } => sum(get(&values, *input), axis, &node.layout)?,
                Edge::Relabel { input, vars, fixed } => {
                    relabel(get(&values, *input), vars, fixed, &node.layout)?
                }
            },
        };
        if value.layout() != &node.layout {
            return Err(GkrError::Graph(format!(
                "{} has layout {}, the graph says {}",
                node.name,
                value.layout().describe(),
                node.layout.describe()
            )));
        }
        values[i] = Some(value);
        parts.add(part, start);
    }
    let start = Instant::now();
    drop(split);
    parts.add("drop", start);
    let mut values: Vec<Values> = values.into_iter().map(Option::unwrap).collect();
    if !missing.is_empty() {
        if !derive {
            return Err(GkrError::Graph("no value for the multiplicities".into()));
        }
        for (i, instance) in missing {
            let start = Instant::now();
            let inst = &graph.logup.instances()[instance];
            let table = graph.table(inst.table().name())?;
            let columns: Vec<Vec<&Values>> = graph
                .logup
                .members(instance)
                .iter()
                .map(|&s| graph.sites[s].columns.iter().map(|&c| &values[c]).collect())
                .collect();
            let mult = logup::instance::multiplicities(inst, table, &columns)?;
            values[i] = Values::narrow(Tensor::new(graph.nodes[i].layout.clone(), mult)?);
            let n = &graph.nodes[i];
            sheet.add(
                &n.category,
                &n.site,
                "multiplicity",
                &Cost::time(start.elapsed().as_secs_f64()),
            );
            parts.add("multiplicity", start);
        }
    }
    parts.print("evaluate");
    Ok(values)
}

/// Every node's values under the given advice completed with its honest limbs and
/// multiplicities: what `evaluate` gives on the witness of `complete`, in one
/// evaluation, the given tensors moved rather than copied. `prove_evaluated` proves
/// from them.
pub fn complete_values(
    graph: &Graph,
    given: Witness,
    sheet: &mut CostSheet,
) -> Result<Vec<Values>> {
    evaluate_given(graph, Given::Moved(given.values), true, sheet)
}

/// The committed tensors of a witness completed with the honest limbs and
/// multiplicities of the given advice.
pub fn complete(graph: &Graph, given: &Witness, sheet: &mut CostSheet) -> Result<Witness> {
    let values = evaluate(graph, &given.values, true, sheet)?;
    crate::profile::stage("complete: every node's values");
    let mut out = Witness::default();
    for (n, v) in graph.nodes.iter().zip(values) {
        if n.kind.is_committed() && !matches!(n.kind, Kind::Derived { .. }) {
            out.insert(&n.name, v);
        }
    }
    crate::profile::stage("complete: the committed kept");
    Ok(out)
}
