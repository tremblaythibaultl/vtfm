//! The tensor-operation graph (plan, Sections 3.2, 3.6 and 3.9): nodes are tensors
//! with a layout, edges are the operations which define the derived ones, and
//! constraints are the relations which the advice must satisfy. A node is
//!
//! - committed outside the proof: an input (`com_X`) or a parameter (`com_W`);
//! - committed in the proof: advice, the limbs of a range check, the multiplicities
//!   of a lookup instance;
//! - public: the mask of a layout, which the verifier evaluates in closed form;
//! - derived by one edge from earlier nodes: a linear combination with broadcasts, an
//!   element-wise product, a matrix product, a sum over an axis. A derived node is
//!   reduced through by default and committed when the commit policy says so, in
//!   which case its claims are opened and its definition is still proven once.
//!
//! The constraints are zero-checks of linear relations between tensors of one
//! layout, products over an axis which vanish, and lookups of tuples of tensors into
//! public tables, grouped into LogUp instances by the grouping policy of `logup`. A
//! range check is lookups of limbs and, for several limbs, a zero-check of their
//! recomposition. The builder appends nodes in topological order, so that a node's
//! inputs precede it, and records the structural counts of every operation in the
//! columns of `qtab.cost`, see `cost`.

use std::collections::{BTreeMap, BTreeSet};

use p3_field::{Field, PrimeCharacteristicRing};

use super::cost::{Cost, CostSheet};
use super::{GkrError, Result};
use crate::logup::{Grouping, LogupShape, LookupShape, Narrow, RangeCheck, Table};
use crate::poly::{F, Layout};
use crate::sumcheck::matmul::{MatmulShape, Operand};

pub type Id = usize;

/// A term of a linear edge: `coeff · tensor`, the tensor on a sub-layout of the
/// output repeated over the other axes, times the mask of the axes `factor` and the
/// indicator of the index of each axis of `at`, which the tensor does not have. A
/// term with `at` places the tensor at that index and is zero at the others, so
/// that a sum of such terms stacks tensors along an axis; the verifier evaluates the
/// indicator in closed form, as it does the mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Term {
    pub tensor: Id,
    pub coeff: F,
    pub factor: Vec<String>,
    pub at: Vec<(String, usize)>,
}

/// The operation which defines a derived node.
#[derive(Clone, Debug)]
pub enum Edge {
    /// `Σ terms + Σ_c coeff_c · mask(axes_c)`: a residual addition, a bias, a
    /// difference with a broadcast maximum, a quotient reduced through.
    Linear {
        terms: Vec<Term>,
        constants: Vec<(F, Vec<String>)>,
    },
    /// `a(x) · b(x_S)`, `b` on a sub-layout of `a`'s.
    Hadamard { a: Id, b: Id },
    /// Thaler's product, the instances grouped by powers of two; the product is
    /// zero on the padded instances.
    Matmul {
        a: Id,
        b: Id,
        shape: Box<MatmulShape>,
        a_op: Operand,
        b_op: Operand,
    },
    /// The sum over one axis of the input.
    Sum { input: Id, axis: String },
    /// The input's values under other variables: output variable `j` is input
    /// variable `vars[j]`, and the input variables of `fixed` are set to 0 or 1. A
    /// reshape, a head split, a transpose and the slice of a tensor at an index of
    /// some axes are of this form, and a claim on the output is the claim on the input
    /// at the mapped point with no sumcheck, since the output agrees with the input
    /// polynomial at that point on the whole hypercube.
    Relabel {
        input: Id,
        vars: Vec<usize>,
        fixed: Vec<(usize, bool)>,
    },
}

#[derive(Clone, Debug)]
pub enum Kind {
    Input,
    Param,
    Advice,
    /// Limb `k` of the range check of `of`, which the prover derives from `of`.
    Limb {
        of: Id,
        check: RangeCheck,
        k: usize,
    },
    /// The multiplicities of instance `instance` of the lookups.
    Multiplicity {
        instance: usize,
    },
    Mask,
    Derived {
        edge: Edge,
        committed: bool,
    },
}

impl Kind {
    pub fn is_committed(&self) -> bool {
        match self {
            Kind::Input
            | Kind::Param
            | Kind::Advice
            | Kind::Limb { .. }
            | Kind::Multiplicity { .. } => true,
            Kind::Mask => false,
            Kind::Derived { committed, .. } => *committed,
        }
    }

    /// Committed in the proof, as opposed to the public commitments of the statement.
    pub fn is_advice(&self) -> bool {
        self.is_committed() && !matches!(self, Kind::Input | Kind::Param)
    }

    /// Whether the opening must show zeros off the real positions: every committed
    /// tensor which no edge defines. A committed derived tensor is pinned there by
    /// its definition, which the proof reduces through, and may be nonzero, e.g. a
    /// difference with a maximum repeated over the padded keys.
    pub fn zero_padded(&self) -> bool {
        self.is_committed() && !matches!(self, Kind::Derived { .. })
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub layout: Layout,
    pub kind: Kind,
    /// The cost category of `qtab.cost` and the site the node belongs to.
    pub category: String,
    pub site: String,
    /// The tensor class the commit policy reads.
    pub class: String,
}

/// A relation the committed tensors must satisfy.
#[derive(Clone, Debug)]
pub enum Constraint {
    /// `Σ_j c_j T_j = 0` at every padded position of one layout.
    ZeroCheck {
        name: String,
        layout: Layout,
        terms: Vec<(Id, F)>,
        category: String,
        site: String,
    },
    /// The product over `axis` of `leaves` is zero everywhere.
    ProductZero {
        name: String,
        leaves: Id,
        axis: String,
        category: String,
        site: String,
    },
}

/// A lookup site: the shape `logup` proves and the nodes of its tuple columns.
#[derive(Clone, Debug)]
pub struct Site {
    pub shape: LookupShape<F>,
    pub columns: Vec<Id>,
    pub category: String,
    pub name: String,
    /// A limb of a range check, counted in `range_limbs`, or a table lookup.
    pub range: bool,
}

/// Per tensor class, committed or reduced through (plan, Section 3.9). The rescale
/// quotients are advice under a zero-check when committed and the linear expression
/// `(acc − r) / 2^s` otherwise; a derived node of a class in `cut` is committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitPolicy {
    pub quotients: bool,
    pub cut: BTreeSet<String>,
    /// The exponential of a softmax looked up in one table over every index of its
    /// site, the exponentials followed by zeros, in place of the table of the
    /// exponentials, a committed select of the pairs beyond it and their range check
    /// (`tabpfn::arith::Arith::softmax`); `None` keeps the select at every site.
    pub wide_exp: Option<WideExp>,
}

/// Which softmax sites look their exponential up in a wide table
/// (`CommitPolicy::wide_exp`): those whose indices have at most `max_bits` bits and
/// whose pairs, times `2^fill`, are at least the `2^bits` rows of their table, since
/// a table larger than its lookups costs more than the select it replaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideExp {
    pub max_bits: u32,
    pub fill: u32,
}

impl WideExp {
    /// The fill of `--policy <base>+wide<w>`: a site of a quarter of its table's rows.
    pub const FILL: u32 = 2;

    /// Whether a site of `pairs` real pairs and indices of `bits` bits is wide.
    pub fn holds(&self, bits: u32, pairs: usize) -> bool {
        bits <= self.max_bits && (pairs as u128) << self.fill.min(64) >= 1u128 << bits
    }
}

impl Default for CommitPolicy {
    /// Every quotient committed and no other cut, which is the per-block cut on a
    /// graph of one block.
    fn default() -> Self {
        Self {
            quotients: true,
            cut: BTreeSet::new(),
            wide_exp: None,
        }
    }
}

impl CommitPolicy {
    pub fn reduced_quotients() -> Self {
        Self {
            quotients: false,
            ..Self::default()
        }
    }

    pub fn with_cut(mut self, class: &str) -> Self {
        self.cut.insert(class.to_string());
        self
    }

    pub fn describe(&self) -> String {
        let cut: Vec<&str> = self.cut.iter().map(String::as_str).collect();
        let wide = self.wide_exp.map_or(String::new(), |w| {
            format!(" exp=2^{} fill=2^-{}", w.max_bits, w.fill)
        });
        format!("quotients={} cut=[{}]{wide}", self.quotients, cut.join(","))
    }

    pub fn with_wide_exp(mut self, max_bits: u32, fill: u32) -> Self {
        self.wide_exp = Some(WideExp { max_bits, fill });
        self
    }
}

/// The graph of a statement: what the prover and the verifier share.
#[derive(Clone, Debug)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub constraints: Vec<Constraint>,
    pub sites: Vec<Site>,
    pub tables: Vec<Table<F>>,
    pub logup: LogupShape<F>,
    pub outputs: Vec<Id>,
    pub policy: CommitPolicy,
    pub limb_bits: u32,
    /// The structural counts of every operation, per category, site and kind.
    pub counts: CostSheet,
    /// The value columns of the tables committed with the parameters: the node, the
    /// table and the column. The claims the lookups return on them are opened rather
    /// than evaluated by the verifier.
    pub table_params: Vec<(Id, usize, usize)>,
    names: BTreeMap<String, Id>,
}

impl Graph {
    pub fn id(&self, name: &str) -> Option<Id> {
        self.names.get(name).copied()
    }

    pub fn node(&self, name: &str) -> Result<&Node> {
        self.id(name)
            .map(|i| &self.nodes[i])
            .ok_or_else(|| GkrError::Graph(format!("no node {name}")))
    }

    pub fn table(&self, name: &str) -> Result<&Table<F>> {
        self.tables
            .iter()
            .find(|t| t.shape().name() == name)
            .ok_or_else(|| GkrError::Graph(format!("no table {name}")))
    }

    /// The node of value column `column` of table `table` when it is committed with
    /// the parameters, i.e. when the verifier opens it rather than evaluating it.
    pub fn table_param(&self, table: &str, column: usize) -> Option<Id> {
        let t = self.tables.iter().position(|x| x.shape().name() == table)?;
        self.table_params
            .iter()
            .find(|&&(_, x, c)| x == t && c == column)
            .map(|&(id, _, _)| id)
    }

    /// One line per node, constraint and instance, which binds the statement.
    pub fn describe(&self) -> String {
        let mut out = format!(
            "policy {} limbs {}\n",
            self.policy.describe(),
            self.limb_bits
        );
        for n in &self.nodes {
            let kind = match &n.kind {
                Kind::Input => "input".to_string(),
                Kind::Param => "param".to_string(),
                Kind::Advice => "advice".to_string(),
                Kind::Limb { of, k, check } => {
                    format!(
                        "limb {k} of {} ({} bits)",
                        self.nodes[*of].name,
                        check.bits()
                    )
                }
                Kind::Multiplicity { instance } => format!("mult {instance}"),
                Kind::Mask => "mask".to_string(),
                Kind::Derived { edge, committed } => {
                    let name = |i: &Id| self.nodes[*i].name.clone();
                    let e = match edge {
                        Edge::Linear { terms, constants } => {
                            let t: Vec<String> = terms
                                .iter()
                                .map(|t| {
                                    let at: Vec<String> =
                                        t.at.iter().map(|(a, j)| format!("@{a}={j}")).collect();
                                    format!(
                                        "{}*{}[{}]{}",
                                        t.coeff,
                                        name(&t.tensor),
                                        t.factor.join(","),
                                        at.join("")
                                    )
                                })
                                .collect();
                            let c: Vec<String> = constants
                                .iter()
                                .map(|(c, a)| format!("{c}[{}]", a.join(",")))
                                .collect();
                            format!("linear {} + {}", t.join(" + "), c.join(" + "))
                        }
                        Edge::Hadamard { a, b } => format!("hadamard {} {}", name(a), name(b)),
                        Edge::Matmul {
                            a, b, a_op, b_op, ..
                        } => format!("matmul {} {:?} {} {:?}", name(a), a_op, name(b), b_op),
                        Edge::Sum { input, axis } => format!("sum {} {axis}", name(input)),
                        Edge::Relabel { input, vars, fixed } => {
                            format!("relabel {} {vars:?} {fixed:?}", name(input))
                        }
                    };
                    format!("{e} committed={committed}")
                }
            };
            out.push_str(&format!("{}: {} {}\n", n.name, n.layout.describe(), kind));
        }
        for c in &self.constraints {
            match c {
                Constraint::ZeroCheck { name, terms, .. } => {
                    let t: Vec<String> = terms
                        .iter()
                        .map(|(i, c)| format!("{c}*{}", self.nodes[*i].name))
                        .collect();
                    out.push_str(&format!("zero {name}: {}\n", t.join(" + ")));
                }
                Constraint::ProductZero {
                    name, leaves, axis, ..
                } => {
                    out.push_str(&format!(
                        "product {name}: {} {axis}\n",
                        self.nodes[*leaves].name
                    ));
                }
            }
        }
        for inst in self.logup.instances() {
            out.push_str(&inst.describe());
            out.push('\n');
        }
        for o in &self.outputs {
            out.push_str(&format!("output {}\n", self.nodes[*o].name));
        }
        out
    }
}

/// Builds a graph in topological order.
pub struct Builder {
    nodes: Vec<Node>,
    constraints: Vec<Constraint>,
    sites: Vec<Site>,
    tables: Vec<Table<F>>,
    outputs: Vec<Id>,
    policy: CommitPolicy,
    limb_bits: u32,
    counts: CostSheet,
    table_params: Vec<(Id, usize, usize)>,
    names: BTreeMap<String, Id>,
    masks: BTreeMap<String, Id>,
    category: String,
    site: String,
}

fn real(layout: &Layout) -> u64 {
    layout.real_sizes().iter().product::<usize>() as u64
}

impl Builder {
    pub fn new(policy: CommitPolicy, limb_bits: u32) -> Self {
        Self {
            nodes: Vec::new(),
            constraints: Vec::new(),
            sites: Vec::new(),
            tables: Vec::new(),
            outputs: Vec::new(),
            policy,
            limb_bits,
            counts: CostSheet::default(),
            table_params: Vec::new(),
            names: BTreeMap::new(),
            masks: BTreeMap::new(),
            category: String::new(),
            site: String::new(),
        }
    }

    /// The category and site of the nodes and constraints added from now on.
    pub fn scope(&mut self, category: &str, site: &str) {
        self.category = category.to_string();
        self.site = site.to_string();
    }

    pub fn name(&self, id: Id) -> &str {
        &self.nodes[id].name
    }

    pub fn layout_of(&self, id: Id) -> &Layout {
        &self.nodes[id].layout
    }

    fn push(&mut self, name: &str, layout: Layout, kind: Kind, class: &str) -> Result<Id> {
        if self.names.contains_key(name) {
            return Err(GkrError::Graph(format!("node {name} defined twice")));
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            name: name.to_string(),
            layout,
            kind,
            category: self.category.clone(),
            site: self.site.clone(),
            class: class.to_string(),
        });
        self.names.insert(name.to_string(), id);
        Ok(id)
    }

    fn count(&mut self, kind: &str, cost: Cost) {
        let (c, s) = (self.category.clone(), self.site.clone());
        self.counts.add(&c, &s, kind, &cost);
    }

    pub fn input(&mut self, name: &str, layout: &Layout) -> Result<Id> {
        self.push(name, layout.clone(), Kind::Input, "input")
    }

    pub fn param(&mut self, name: &str, layout: &Layout) -> Result<Id> {
        self.push(name, layout.clone(), Kind::Param, "param")
    }

    pub fn advice(&mut self, name: &str, layout: &Layout) -> Result<Id> {
        self.push(name, layout.clone(), Kind::Advice, "advice")
    }

    /// The public mask of a layout, one node per layout.
    pub fn mask(&mut self, layout: &Layout) -> Result<Id> {
        let key = layout.describe();
        if let Some(&id) = self.masks.get(&key) {
            return Ok(id);
        }
        let id = self.push(&format!("mask[{key}]"), layout.clone(), Kind::Mask, "mask")?;
        self.masks.insert(key, id);
        Ok(id)
    }

    /// A derived node of a class, committed when the policy cuts that class.
    pub fn derived(&mut self, name: &str, layout: &Layout, edge: Edge, class: &str) -> Result<Id> {
        let committed = self.policy.cut.contains(class);
        self.push(
            name,
            layout.clone(),
            Kind::Derived { edge, committed },
            class,
        )
    }

    /// A linear combination on `layout`; each term's tensor must be on a sub-layout
    /// and its factor axes outside it.
    pub fn linear(
        &mut self,
        name: &str,
        layout: &Layout,
        terms: Vec<Term>,
        constants: Vec<(F, Vec<String>)>,
        class: &str,
    ) -> Result<Id> {
        // An axis named twice would square its mask or its indicator in the verifier's
        // evaluation, which is then no multilinear extension of the values.
        fn repeated<'s>(axes: impl Iterator<Item = &'s String>) -> Option<String> {
            let mut seen = BTreeSet::new();
            for a in axes {
                if !seen.insert(a.as_str()) {
                    return Some(a.clone());
                }
            }
            None
        }
        for t in &terms {
            let tl = &self.nodes[t.tensor].layout;
            layout.projection(tl)?;
            if let Some(a) = repeated(t.factor.iter().chain(t.at.iter().map(|(a, _)| a))) {
                return Err(GkrError::Graph(format!(
                    "{name}: the axis {a} is named twice in a term of {}",
                    self.nodes[t.tensor].name
                )));
            }
            for a in &t.factor {
                layout.index_of(a)?;
                if tl.index_of(a).is_ok() {
                    return Err(GkrError::Graph(format!(
                        "{name}: the factor axis {a} is an axis of {}",
                        self.nodes[t.tensor].name
                    )));
                }
            }
            for (a, j) in &t.at {
                let size = layout.axis(a)?.size;
                if tl.index_of(a).is_ok() || t.factor.contains(a) || *j >= size {
                    return Err(GkrError::Graph(format!(
                        "{name}: {} placed at {a} = {j}, of {size} real positions",
                        self.nodes[t.tensor].name
                    )));
                }
            }
        }
        for (_, axes) in &constants {
            if let Some(a) = repeated(axes.iter()) {
                return Err(GkrError::Graph(format!(
                    "{name}: the axis {a} is named twice in a constant"
                )));
            }
            for a in axes {
                layout.index_of(a)?;
            }
        }
        self.derived(name, layout, Edge::Linear { terms, constants }, class)
    }

    /// `Σ_j c_j T_j` of tensors of one layout.
    pub fn combine(&mut self, name: &str, terms: &[(Id, F)], class: &str) -> Result<Id> {
        let layout = self.nodes[terms[0].0].layout.clone();
        let terms = terms
            .iter()
            .map(|&(tensor, coeff)| Term {
                tensor,
                coeff,
                factor: vec![],
                at: vec![],
            })
            .collect();
        self.linear(name, &layout, terms, vec![], class)
    }

    pub fn hadamard(&mut self, name: &str, a: Id, b: Id, class: &str) -> Result<Id> {
        let layout = self.nodes[a].layout.clone();
        layout.projection(&self.nodes[b].layout)?;
        let mults = if matches!(self.nodes[b].kind, Kind::Mask) {
            0
        } else {
            real(&layout)
        };
        self.count(
            "hadamard",
            Cost {
                mults_elementwise: mults,
                ..Cost::default()
            },
        );
        self.derived(name, &layout, Edge::Hadamard { a, b }, class)
    }

    /// `C = A · B` under the roles of their axes; an instance axis must lead both
    /// operands, so that the instances split into groups of powers of two.
    pub fn matmul(
        &mut self,
        name: &str,
        (a, a_op): (Id, Operand),
        (b, b_op): (Id, Operand),
        output: &Layout,
        class: &str,
    ) -> Result<Id> {
        let (la, lb) = (self.nodes[a].layout.clone(), self.nodes[b].layout.clone());
        // The claims the product returns are filed under the operands' names.
        for (id, op) in [(a, &a_op), (b, &b_op)] {
            if op.name != self.nodes[id].name {
                return Err(GkrError::Graph(format!(
                    "{name}: the operand {} is node {}",
                    op.name, self.nodes[id].name
                )));
            }
        }
        for (l, op) in [(&la, &a_op), (&lb, &b_op)] {
            if let Some(i) = &op.instance
                && l.index_of(i)? != 0
            {
                return Err(GkrError::Graph(format!(
                    "{name}: the instance axis {i} of {} does not lead",
                    op.name
                )));
            }
        }
        let shape = MatmulShape::new(&la, a_op.clone(), &lb, b_op.clone(), output)?;
        let size = |l: &Layout, axis: &str| l.axis(axis).map(|a| a.size as u64);
        let inst = match &a_op.instance {
            Some(i) => size(&la, i)?,
            None => 1,
        };
        let (t, k, m) = (
            size(&la, &a_op.free)?,
            size(&la, &a_op.contract)?,
            size(&lb, &b_op.free)?,
        );
        let wa = [a, b]
            .iter()
            .any(|&i| matches!(self.nodes[i].kind, Kind::Param));
        let mults = inst * t * k * m;
        self.count(
            "matmul",
            Cost {
                mults_wa: if wa { mults } else { 0 },
                mults_aa: if wa { 0 } else { mults },
                matmul_sumcheck: inst * (t * k * m).min(t * k + k * m + t * m),
                ..Cost::default()
            },
        );
        self.derived(
            name,
            output,
            Edge::Matmul {
                a,
                b,
                shape: Box::new(shape),
                a_op,
                b_op,
            },
            class,
        )
    }

    fn relabel(
        &mut self,
        name: &str,
        input: Id,
        layout: Layout,
        vars: Vec<usize>,
        fixed: Vec<(usize, bool)>,
        class: &str,
    ) -> Result<Id> {
        let edge = Edge::Relabel { input, vars, fixed };
        self.derived(name, &layout, edge, class)
    }

    /// The input under new axes of the same variables and the same real positions:
    /// a reshape, a head split or a merge of axes, an axis of size 1 added or removed.
    pub fn reshape(&mut self, name: &str, input: Id, layout: &Layout, class: &str) -> Result<Id> {
        let from = self.nodes[input].layout.clone();
        if from.num_variables() != layout.num_variables() || !from.same_real_positions(layout) {
            return Err(GkrError::Graph(format!(
                "{name}: {} is not a relabeling of {}",
                layout.describe(),
                from.describe()
            )));
        }
        let vars = (0..from.num_variables()).collect();
        self.relabel(name, input, layout.clone(), vars, vec![], class)
    }

    /// The input with its axes in another order: each output axis takes the
    /// variables of the input axis of its name.
    pub fn transpose(&mut self, name: &str, input: Id, order: &[&str], class: &str) -> Result<Id> {
        let from = self.nodes[input].layout.clone();
        let layout = from.permuted(order)?;
        let mut vars = Vec::with_capacity(from.num_variables());
        for a in order {
            vars.extend(from.vars(from.index_of(a)?));
        }
        self.relabel(name, input, layout, vars, vec![], class)
    }

    /// The input at a real index of each of some axes, which the output drops.
    pub fn select(
        &mut self,
        name: &str,
        input: Id,
        at: &[(&str, usize)],
        class: &str,
    ) -> Result<Id> {
        let from = self.nodes[input].layout.clone();
        let mut fixed = Vec::new();
        for &(axis, index) in at {
            let i = from.index_of(axis)?;
            let a = &from.axes()[i];
            if index >= a.size {
                return Err(GkrError::Graph(format!(
                    "{name}: index {index} of {axis}, of {} real positions",
                    a.size
                )));
            }
            let vars = from.vars(i);
            for (k, v) in vars.clone().enumerate() {
                fixed.push((v, (index >> (vars.len() - 1 - k)) & 1 == 1));
            }
        }
        let names: Vec<&str> = at.iter().map(|&(a, _)| a).collect();
        let layout = from.without(&names)?;
        let vars = (0..from.num_variables())
            .filter(|v| !fixed.iter().any(|(f, _)| f == v))
            .collect();
        self.relabel(name, input, layout, vars, fixed, class)
    }

    pub fn sum(&mut self, name: &str, input: Id, axis: &str, class: &str) -> Result<Id> {
        let layout = self.nodes[input].layout.without(&[axis])?;
        self.derived(
            name,
            &layout,
            Edge::Sum {
                input,
                axis: axis.to_string(),
            },
            class,
        )
    }

    /// The zero-check `name` of `Σ_j c_j T_j` over the common layout of its tensors.
    pub fn zero_check(&mut self, name: &str, terms: &[(Id, F)]) -> Result<()> {
        let layout = self.nodes[terms[0].0].layout.clone();
        for &(t, _) in terms {
            if self.nodes[t].layout != layout {
                return Err(GkrError::Graph(format!(
                    "a zero-check over {} with {} of {}",
                    layout.describe(),
                    self.nodes[t].name,
                    self.nodes[t].layout.describe()
                )));
            }
        }
        self.constraints.push(Constraint::ZeroCheck {
            name: name.to_string(),
            layout,
            terms: terms.to_vec(),
            category: self.category.clone(),
            site: self.site.clone(),
        });
        Ok(())
    }

    /// The check `name` that the product over `axis` of `leaves` vanishes.
    pub fn product_zero(&mut self, name: &str, leaves: Id, axis: &str) -> Result<()> {
        self.nodes[leaves].layout.index_of(axis)?;
        self.count(
            "product",
            Cost {
                mults_elementwise: real(&self.nodes[leaves].layout),
                ..Cost::default()
            },
        );
        self.constraints.push(Constraint::ProductZero {
            name: name.to_string(),
            leaves,
            axis: axis.to_string(),
            category: self.category.clone(),
            site: self.site.clone(),
        });
        Ok(())
    }

    /// The table of this name, if one is registered.
    pub fn table_named(&self, name: &str) -> Option<&Table<F>> {
        self.tables.iter().find(|t| t.shape().name() == name)
    }

    /// A public table; a second table of the same name must be the same table.
    pub fn table(&mut self, table: Table<F>) -> Result<()> {
        let name = table.shape().name().to_string();
        match self.tables.iter().find(|t| t.shape().name() == name) {
            None => {
                self.tables.push(table);
                Ok(())
            }
            Some(t) => {
                let same = t.shape() == table.shape()
                    && (0..t.shape().width() - 1).all(|c| t.column(c) == table.column(c));
                if same {
                    Ok(())
                } else {
                    Err(GkrError::Graph(format!(
                        "two different tables named {name}"
                    )))
                }
            }
        }
    }

    /// A public table whose value columns are committed with the parameters, as
    /// parameters named `<table>/<column>` over its padded rows: the claims the
    /// lookups return on them are opened instead of evaluated by the verifier, whose
    /// work is then independent of the size of the table.
    pub fn committed_table(&mut self, table: Table<F>) -> Result<()> {
        let names = table.shape().column_names();
        let rows = Layout::new(&[("row", table.shape().padded_size())])?;
        self.table(table.clone())?;
        let t = self
            .tables
            .iter()
            .position(|x| x.shape().name() == table.shape().name())
            .expect("just registered");
        if self.table_params.iter().any(|&(_, x, _)| x == t) {
            return Ok(());
        }
        let (category, site) = (self.category.clone(), self.site.clone());
        self.scope("proof: tables", table.shape().name());
        for (c, n) in names.iter().enumerate() {
            let id = self.param(n, &rows)?;
            self.table_params.push((id, t, c));
        }
        self.scope(&category, &site);
        Ok(())
    }

    fn site(&mut self, name: &str, table: &str, columns: &[(Id, F)], range: bool) -> Result<()> {
        let layout = self.nodes[columns[0].0].layout.clone();
        let cols: Vec<(&str, F)> = columns
            .iter()
            .map(|&(i, c)| (self.nodes[i].name.as_str(), c))
            .collect();
        for &(i, _) in columns {
            if self.nodes[i].layout != layout {
                return Err(GkrError::Graph(format!(
                    "lookup {name}: {} is not of {}",
                    self.nodes[i].name,
                    layout.describe()
                )));
            }
        }
        let shape = LookupShape::new(name, table, &layout, &cols);
        let n = real(&layout);
        self.count(
            "lookup",
            Cost {
                lookups: if range { 0 } else { n },
                range_limbs: if range { n } else { 0 },
                ..Cost::default()
            },
        );
        self.sites.push(Site {
            shape,
            columns: columns.iter().map(|&(i, _)| i).collect(),
            category: self.category.clone(),
            name: name.to_string(),
            range,
        });
        Ok(())
    }

    /// A range check by one lookup into a registered small table, e.g. a remainder
    /// into `[0, E)`: counted as a range check of one limb, as `qtab.cost` counts it.
    pub fn range_lookup(&mut self, name: &str, table: &str, value: Id) -> Result<()> {
        if !self.tables.iter().any(|t| t.shape().name() == table) {
            return Err(GkrError::Graph(format!("lookup {name}: no table {table}")));
        }
        let n = real(&self.nodes[value].layout);
        self.count(
            "range",
            Cost {
                range_checks: n,
                ..Cost::default()
            },
        );
        self.site(name, table, &[(value, F::ONE)], true)
    }

    /// Lookups of the tuples `(c_0 v_0, c_1 v_1, …)` into a registered table.
    pub fn lookup(&mut self, name: &str, table: &str, columns: &[(Id, F)]) -> Result<()> {
        if !self.tables.iter().any(|t| t.shape().name() == table) {
            return Err(GkrError::Graph(format!("lookup {name}: no table {table}")));
        }
        self.site(name, table, columns, false)
    }

    /// The range check of `value` to `bits` bits, signed or not, in limbs of the
    /// graph's width, each looked up in the range table of its own width; the
    /// recomposition of several limbs is a zero-check. The lookups read the real
    /// positions only and the recomposition holds at every position, so a derived
    /// value must be zero off its real positions, as a committed one is: a term
    /// repeated over an axis carries the mask of that axis.
    pub fn range_check(&mut self, value: Id, bits: u32, signed: bool) -> Result<()> {
        let mut check = RangeCheck::new(bits, self.limb_bits, Narrow::OwnTable);
        if signed {
            check = check.signed();
        }
        let name = self.nodes[value].name.clone();
        let layout = self.nodes[value].layout.clone();
        self.count(
            "range",
            Cost {
                range_checks: real(&layout),
                ..Cost::default()
            },
        );
        for k in 0..check.limbs() {
            let bits = check.table_bits(k);
            self.table(if signed && check.limbs() == 1 {
                Table::signed_range(bits)
            } else {
                Table::range(bits)
            })?;
        }
        if check.limbs() == 1 {
            let table = check.table_name(0);
            return self.site(&format!("{name}:range"), &table, &[(value, F::ONE)], true);
        }
        let mut limbs = Vec::with_capacity(check.limbs());
        for k in 0..check.limbs() {
            let id = self.push(
                &format!("{name}.limb{k}"),
                layout.clone(),
                Kind::Limb {
                    of: value,
                    check,
                    k,
                },
                "limb",
            )?;
            limbs.push(id);
            let table = check.table_name(k);
            self.site(
                &format!("{name}:range.limb{k}"),
                &table,
                &[(id, check.scale(k))],
                true,
            )?;
        }
        let mask = self.mask(&layout)?;
        let limb_names: Vec<String> = limbs.iter().map(|&i| self.nodes[i].name.clone()).collect();
        let limb_refs: Vec<&str> = limb_names.iter().map(String::as_str).collect();
        let mask_name = self.nodes[mask].name.clone();
        let terms = check.recomposition::<F>(&name, &limb_refs, &mask_name);
        let terms: Vec<(Id, F)> = terms.iter().map(|(n, c)| (self.names[n], *c)).collect();
        self.zero_check(&format!("{name}:recompose"), &terms)
    }

    /// `acc = 2^shift · q + r` with `r` in `[0, 2^shift)`: the remainder is advice and
    /// range-checked; the quotient is advice under a zero-check when the policy
    /// commits quotients, and `(acc − r) / 2^shift` reduced through otherwise.
    pub fn rescale(&mut self, name: &str, acc: Id, shift: u32) -> Result<(Id, Id)> {
        // A remainder in [0, 2^0) is 0: a range check of one bit would let it be 1
        // and the quotient off by one, and an exact rescale is the accumulator itself.
        if shift == 0 {
            return Err(GkrError::Graph(format!(
                "{name}: a rescale by 2^0, which is the accumulator"
            )));
        }
        let layout = self.nodes[acc].layout.clone();
        let r = self.advice(&format!("{name}.rem"), &layout)?;
        self.range_check(r, shift, false)?;
        let two_s = F::from_u64(1 << shift);
        let q = if self.policy.quotients {
            let q = self.push(name, layout, Kind::Advice, "quotient")?;
            self.zero_check(
                &format!("{name}:rescale"),
                &[(acc, F::ONE), (q, -two_s), (r, F::NEG_ONE)],
            )?;
            q
        } else {
            let inv = two_s.inverse();
            let terms = vec![
                Term {
                    tensor: acc,
                    coeff: inv,
                    factor: vec![],
                    at: vec![],
                },
                Term {
                    tensor: r,
                    coeff: -inv,
                    factor: vec![],
                    at: vec![],
                },
            ];
            self.linear(name, &layout, terms, vec![], "quotient")?
        };
        Ok((q, r))
    }

    pub fn output(&mut self, id: Id) {
        self.outputs.push(id);
    }

    /// Group the lookups into instances, add their multiplicities, and check that
    /// every committed node is constrained by something.
    pub fn finish(mut self, grouping: Grouping) -> Result<Graph> {
        let shapes: Vec<_> = self.tables.iter().map(|t| t.shape().clone()).collect();
        let shape_refs: Vec<_> = shapes.iter().collect();
        let lookups: Vec<LookupShape<F>> = self.sites.iter().map(|s| s.shape.clone()).collect();
        let logup = LogupShape::new(&shape_refs, &lookups, grouping)?;
        self.category = "proof: tables".to_string();
        for (i, inst) in logup.instances().iter().enumerate() {
            self.site = inst.name().to_string();
            let rows = Layout::new(&[("row", inst.table().padded_size())])?;
            self.push(
                &inst.multiplicity_name(),
                rows,
                Kind::Multiplicity { instance: i },
                "multiplicity",
            )?;
        }
        let mut used = vec![false; self.nodes.len()];
        for n in &self.nodes {
            if let Kind::Derived { edge, .. } = &n.kind {
                match edge {
                    Edge::Linear { terms, .. } => terms.iter().for_each(|t| used[t.tensor] = true),
                    Edge::Hadamard { a, b } => {
                        used[*a] = true;
                        used[*b] = true;
                    }
                    Edge::Matmul { a, b, .. } => {
                        used[*a] = true;
                        used[*b] = true;
                    }
                    Edge::Sum { input, .. } | Edge::Relabel { input, .. } => used[*input] = true,
                }
            }
        }
        for c in &self.constraints {
            match c {
                Constraint::ZeroCheck { terms, .. } => {
                    terms.iter().for_each(|&(t, _)| used[t] = true)
                }
                Constraint::ProductZero { leaves, .. } => used[*leaves] = true,
            }
        }
        for s in &self.sites {
            s.columns.iter().for_each(|&c| used[c] = true);
        }
        for &o in &self.outputs {
            used[o] = true;
        }
        // A committed table column is read by the lookups into its table.
        for &(id, t, _) in &self.table_params {
            let name = self.tables[t].shape().name();
            used[id] |= self.sites.iter().any(|s| s.shape.table() == name);
        }
        for (i, n) in self.nodes.iter().enumerate() {
            let free =
                n.kind.is_committed() && !matches!(n.kind, Kind::Multiplicity { .. }) && !used[i];
            if free {
                return Err(GkrError::Graph(format!(
                    "{} is committed and nothing reads it",
                    n.name
                )));
            }
        }
        Ok(Graph {
            nodes: self.nodes,
            constraints: self.constraints,
            sites: self.sites,
            tables: self.tables,
            logup,
            outputs: self.outputs,
            policy: self.policy,
            limb_bits: self.limb_bits,
            counts: self.counts,
            table_params: self.table_params,
            names: self.names,
        })
    }
}

/// `2^k` as a field element, for the relations.
pub fn pow2(k: u32) -> F {
    F::from_u64(1u64 << k)
}

/// A term with no factor.
pub fn term(tensor: Id, coeff: F) -> Term {
    Term {
        tensor,
        coeff,
        factor: vec![],
        at: vec![],
    }
}

/// A term repeated over the masked axes `factor`.
pub fn term_masked(tensor: Id, coeff: F, factor: &[&str]) -> Term {
    Term {
        tensor,
        coeff,
        factor: factor.iter().map(|s| s.to_string()).collect(),
        at: vec![],
    }
}

/// A term placed at an index of each of the axes `at`, zero at their other indices.
pub fn term_at(tensor: Id, coeff: F, at: &[(&str, usize)]) -> Term {
    Term {
        tensor,
        coeff,
        factor: vec![],
        at: at.iter().map(|&(a, j)| (a.to_string(), j)).collect(),
    }
}
