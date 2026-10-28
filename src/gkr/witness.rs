//! The prover's values: the committed tensors it is given, the derived tensors it
//! computes by evaluating their edges in node order, and the advice it derives
//! itself, the limbs of the range checks and the multiplicities of the lookups.
//!
//! The prover evaluates the derived tensors from whatever advice it holds and never
//! checks a relation: an advice value which breaks a relation reaches the verifier,
//! which is what the soundness tests rely on. `complete` derives the honest limbs
//! and multiplicities from the given advice, and is the step which fails on a value
//! outside its range or a tuple outside its table.

use std::collections::BTreeMap;
use std::time::Instant;

use p3_field::{Field, PrimeCharacteristicRing};
use rayon::prelude::*;

use super::cost::{Cost, CostSheet};
use super::graph::{Edge, Graph, Id, Kind};
use super::{GkrError, Result};
use crate::logup;
use crate::poly::{F, Layout, Tensor, embed, unembed};
use crate::sumcheck::matmul::Operand;

/// The committed tensors by name: inputs, parameters, advice, limbs, multiplicities.
#[derive(Clone, Debug, Default)]
pub struct Witness {
    pub values: BTreeMap<String, Tensor<F>>,
}

impl Witness {
    pub fn insert(&mut self, name: &str, tensor: Tensor<F>) {
        self.values.insert(name.to_string(), tensor);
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
        t.evals_mut()[index] += delta;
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
    terms: &[(&Tensor<F>, F, AxisMask, AxisAt)],
    constants: &[(F, AxisMask)],
) -> Result<Tensor<F>> {
    let projections = terms
        .iter()
        .map(|(t, _, _, _)| layout.projection(t.layout()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let evals = (0..layout.len())
        .into_par_iter()
        .with_min_len(1 << 10)
        .map(|x| {
            let mut v = F::ZERO;
            for ((t, c, m, at), p) in terms.iter().zip(&projections) {
                if m.real(x) && at.hit(x) {
                    v += *c * t.evals()[p.apply(x)];
                }
            }
            for (c, m) in constants {
                if m.real(x) {
                    v += *c;
                }
            }
            v
        })
        .collect();
    Ok(Tensor::new(layout.clone(), evals)?)
}

fn hadamard(a: &Tensor<F>, b: &Tensor<F>) -> Result<Tensor<F>> {
    let b = b.broadcast(a.layout())?;
    let evals = a
        .evals()
        .par_iter()
        .zip(b.evals().par_iter())
        .map(|(&x, &y)| x * y)
        .collect();
    Ok(Tensor::new(a.layout().clone(), evals)?)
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
    a: &Tensor<F>,
    a_op: &Operand,
    b: &Tensor<F>,
    b_op: &Operand,
    output: &Layout,
) -> Result<Tensor<F>> {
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
    let (ae, be) = (a.evals(), b.evals());
    let evals: Vec<F> = (0..instances * t)
        .into_par_iter()
        .flat_map_iter(|row| {
            let (i, tt) = (row / t, row % t);
            let b_inst = if b_op.instance.is_some() { i * bi } else { 0 };
            (0..m).map(move |mm| {
                if i >= real {
                    return F::ZERO;
                }
                (0..k)
                    .map(|kk| ae[i * ai + tt * at + kk * ak] * be[b_inst + mm * bm + kk * bk])
                    .sum()
            })
        })
        .collect();
    Ok(Tensor::new(output.clone(), evals)?)
}

fn sum(input: &Tensor<F>, axis: &str, output: &Layout) -> Result<Tensor<F>> {
    let layout = input.layout();
    let i = layout.index_of(axis)?;
    let vars = layout.vars(i);
    let low = layout.num_variables() - vars.end;
    let width = vars.len();
    let evals = (0..output.len())
        .into_par_iter()
        .map(|y| {
            let (hi, lo) = (y >> low, y & ((1 << low) - 1));
            (0..1usize << width)
                .map(|a| input.evals()[(((hi << width) | a) << low) | lo])
                .sum()
        })
        .collect();
    Ok(Tensor::new(output.clone(), evals)?)
}

/// The input's values under the variables of a relabeling: output variable `j` is
/// input variable `vars[j]`, the variables of `fixed` constant. A variable `v` of `n`
/// is the bit `n − 1 − v` of the flat index.
fn relabel(
    input: &Tensor<F>,
    vars: &[usize],
    fixed: &[(usize, bool)],
    output: &Layout,
) -> Result<Tensor<F>> {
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
    let evals = (0..output.len())
        .into_par_iter()
        .with_min_len(1 << 12)
        .map(|y| {
            let x = moves
                .iter()
                .fold(base, |x, &(o, i)| x | (((y >> o) & 1) << i));
            input.evals()[x]
        })
        .collect();
    Ok(Tensor::new(output.clone(), evals)?)
}

/// The limbs of the range check of a tensor at its real positions, zero elsewhere.
fn limbs(value: &Tensor<F>, check: &logup::RangeCheck) -> Result<Vec<Tensor<F>>> {
    let mask = value.layout().mask_table::<F>();
    let real: Vec<usize> = (0..mask.len()).filter(|&x| !mask[x].is_zero()).collect();
    let ints = real
        .iter()
        .map(|&x| unembed(value.evals()[x]))
        .collect::<std::result::Result<Vec<i64>, _>>()?;
    check
        .split(&ints)?
        .into_iter()
        .map(|limb| {
            let mut evals = F::zero_vec(value.layout().len());
            for (&x, &l) in real.iter().zip(&limb) {
                evals[x] = embed(l);
            }
            Ok(Tensor::new(value.layout().clone(), evals)?)
        })
        .collect()
}

/// Every node's values: the given committed tensors, the masks, and the derived
/// tensors computed in node order. With `derive`, missing limbs and multiplicities
/// are derived honestly, and their time is added to `sheet`.
pub fn evaluate(
    graph: &Graph,
    given: &BTreeMap<String, Tensor<F>>,
    derive: bool,
    sheet: &mut CostSheet,
) -> Result<Vec<Tensor<F>>> {
    let mut values: Vec<Option<Tensor<F>>> = vec![None; graph.nodes.len()];
    // The limbs of a value, split once for all of them.
    let mut split: BTreeMap<Id, Vec<Tensor<F>>> = BTreeMap::new();
    fn get(values: &[Option<Tensor<F>>], i: Id) -> &Tensor<F> {
        values[i].as_ref().expect("a node reads an earlier node")
    }
    for (i, node) in graph.nodes.iter().enumerate() {
        let start = Instant::now();
        let value = match &node.kind {
            Kind::Input | Kind::Param | Kind::Advice => given
                .get(&node.name)
                .cloned()
                .ok_or_else(|| GkrError::Graph(format!("no value for {}", node.name)))?,
            Kind::Limb { of, check, k } => match given.get(&node.name) {
                Some(t) => t.clone(),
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
            Kind::Multiplicity { .. } => match given.get(&node.name) {
                Some(t) => t.clone(),
                // Filled below, once every column is known.
                None => Tensor::zeros(node.layout.clone()),
            },
            Kind::Mask => Tensor::new(node.layout.clone(), node.layout.mask_table())?,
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
    }
    let mut values: Vec<Tensor<F>> = values.into_iter().map(Option::unwrap).collect();
    let missing: Vec<(Id, usize)> = graph
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| match n.kind {
            Kind::Multiplicity { instance } if !given.contains_key(&n.name) => Some((i, instance)),
            _ => None,
        })
        .collect();
    if !missing.is_empty() {
        if !derive {
            return Err(GkrError::Graph("no value for the multiplicities".into()));
        }
        for (i, instance) in missing {
            let start = Instant::now();
            let inst = &graph.logup.instances()[instance];
            let table = graph.table(inst.table().name())?;
            let columns: Vec<Vec<&Tensor<F>>> = graph
                .logup
                .members(instance)
                .iter()
                .map(|&s| graph.sites[s].columns.iter().map(|&c| &values[c]).collect())
                .collect();
            let mult = logup::instance::multiplicities(inst, table, &columns)?;
            values[i] = Tensor::new(graph.nodes[i].layout.clone(), mult)?;
            let n = &graph.nodes[i];
            sheet.add(
                &n.category,
                &n.site,
                "multiplicity",
                &Cost::time(start.elapsed().as_secs_f64()),
            );
        }
    }
    Ok(values)
}

/// The committed tensors of a witness completed with the honest limbs and
/// multiplicities of the given advice.
pub fn complete(graph: &Graph, given: &Witness, sheet: &mut CostSheet) -> Result<Witness> {
    let values = evaluate(graph, &given.values, true, sheet)?;
    let mut out = Witness::default();
    for (n, v) in graph.nodes.iter().zip(values) {
        if n.kind.is_committed() && !matches!(n.kind, Kind::Derived { .. }) {
            out.insert(&n.name, v);
        }
    }
    Ok(out)
}
