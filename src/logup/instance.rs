//! One LogUp instance (plan, Section 3.2): the lookups of several sites into one
//! table, proven by the logarithmic-derivative identity
//! `Σ_l Σ_x mask_l(x) / (α − s_l(x)) = Σ_j μ_j / (α − t_j)` at a challenge `α`.
//! A looked-up tuple `(v_0, …, v_k)` of public scales `c_i` and tensors `v_i` is
//! compressed as `s = Σ_i β^i c_i v_i` and a row of the table as
//! `t_j = index_j + Σ_{i ≥ 1} β^i T_i[j]` for a second challenge `β`, so that a pair
//! lookup is `s = in + β · out` against `t = j + β · T[j]`.
//!
//! Each side of the identity is a fraction tree of `sumcheck::fraction`. The sites
//! are stacked (M8): laid out the largest first in stacks of at most
//! `2^STACK_VARS` leaves, so that each site is an aligned slice of its stack and no
//! site is padded to another's size, and each stack is one tree; the leaves of a
//! stack which no site covers are the fraction `0 / 1`. A site larger than a stack
//! is a stack of its own. The table is one tree over its rows. The numerators of a
//! site are its mask, which is 0 on the padded positions and which the verifier
//! evaluates in closed form; the numerators of the table are the multiplicities.
//! The trees are proven one after the other: the prover sends the root of a tree
//! and reduces it from the root to the leaves before it builds the next, and the
//! verifier checks the identity on the roots at the end. A root sent after the
//! challenges of an earlier tree is no freer for it, since its own reduction, whose
//! challenges follow it, binds it to its leaves. At the leaf point `r` of a stack
//! the prover sends the tuple columns of each of its sites at the site's
//! coordinates of `r`, the last ones, and the verifier recombines the leaves of the
//! stack from them, `Σ_s eq(sel_s, r_hi) · leaf_s(r_lo)` with the filler
//! `1 − Σ_s eq(sel_s, r_hi)` on the denominators, as the boxes of `pcs::whir` are
//! recombined. The reduction returns a claim on every tuple column, one on the
//! multiplicities and one on every value column of the table; the index column is
//! evaluated by the verifier. The stacks spare a tree of messages per site, which
//! one tree per site would send.
//!
//! The challenges `α` and `β` are sampled from the transcript after the shape of
//! the instance, so the caller must observe the commitments to the looked-up
//! columns and to the multiplicities before it calls the prover or the verifier.

use p3_challenger::fs::TranscriptField;
use p3_field::{ExtensionField, Field, PrimeCharacteristicRing, PrimeField64};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::table::{MULT, Table, TableShape};
use super::{LogupError, Reduced, Result};
use crate::poly::{EF, F, Layout, Tensor, eq_eval, log2_ceil};
use crate::sumcheck::fraction::{self, FractionProof, FractionShape, FractionTree};
use crate::sumcheck::{Claim, Transcript};
use crate::zk::{Masks, SClaim, Sym, sym};

/// The lookups of one site: the table, the layout of the looked-up tensors and the
/// tuple columns, each a named tensor with a public scale. The first column is
/// looked up against the index of the table, the others against its value columns
/// in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LookupShape<F> {
    site: String,
    chunk: usize,
    table: String,
    layout: Layout,
    columns: Vec<(String, F)>,
}

impl<F: Field> LookupShape<F> {
    pub fn new(site: &str, table: &str, layout: &Layout, columns: &[(&str, F)]) -> Self {
        Self {
            site: site.to_string(),
            chunk: 0,
            table: table.to_string(),
            layout: layout.clone(),
            columns: columns.iter().map(|&(n, c)| (n.to_string(), c)).collect(),
        }
    }

    /// The same lookups in chunk `chunk` of the proof (plan, Section 3.6).
    pub fn in_chunk(mut self, chunk: usize) -> Self {
        self.chunk = chunk;
        self
    }

    pub fn site(&self) -> &str {
        &self.site
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    pub fn table(&self) -> &str {
        &self.table
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn columns(&self) -> &[(String, F)] {
        &self.columns
    }

    /// The real positions, i.e. the lookups made.
    pub fn len(&self) -> usize {
        self.layout.real_sizes().iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn describe(&self) -> String {
        let cols: Vec<String> = self
            .columns
            .iter()
            .map(|(n, c)| format!("{c}*{n}"))
            .collect();
        format!(
            "{}#{}:{}({})",
            self.site,
            self.chunk,
            self.layout.describe(),
            cols.join(",")
        )
    }
}

/// The sites of one instance and their table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceShape<F> {
    name: String,
    table: TableShape,
    lookups: Vec<LookupShape<F>>,
    /// The bits each instance reaches with its grinding, `SECURITY_BITS` but in tests.
    security: usize,
    /// The variables of a stack at most, `STACK_VARS` but in tests.
    stack_vars: usize,
}

impl<F: Field> InstanceShape<F> {
    pub fn new(name: &str, table: &TableShape, lookups: Vec<LookupShape<F>>) -> Result<Self> {
        for l in &lookups {
            if l.table != table.name() {
                return Err(LogupError::Shape(format!(
                    "{} looks up {} in an instance of {}",
                    l.site,
                    l.table,
                    table.name()
                )));
            }
            if l.columns.len() != table.width() {
                return Err(LogupError::Shape(format!(
                    "{} has {} columns for rows of {} entries in {}",
                    l.site,
                    l.columns.len(),
                    table.width(),
                    table.name()
                )));
            }
        }
        Ok(Self {
            name: name.to_string(),
            table: table.clone(),
            lookups,
            security: SECURITY_BITS,
            stack_vars: STACK_VARS,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn table(&self) -> &TableShape {
        &self.table
    }

    pub fn lookups(&self) -> &[LookupShape<F>] {
        &self.lookups
    }

    /// The name of the multiplicity tensor, over one axis `row` of the padded table.
    pub fn multiplicity_name(&self) -> String {
        format!("{}/{MULT}", self.name)
    }

    /// Lookups made, summed over the sites.
    pub fn num_lookups(&self) -> usize {
        self.lookups.iter().map(LookupShape::len).sum()
    }

    /// The stacks of the sites, which both sides derive from the shape alone: the
    /// sites the largest first, each at the next offset of its stack, a stack being
    /// closed when the next site would take it past `2^stack_vars` leaves.
    fn stacks(&self) -> Vec<Stack> {
        let mut order: Vec<usize> = (0..self.lookups.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.lookups[i].layout.num_variables()));
        let mut stacks = Vec::new();
        let mut members: Vec<(usize, usize)> = Vec::new();
        let mut offset = 0usize;
        let close = |members: &mut Vec<(usize, usize)>, offset: usize, stacks: &mut Vec<Stack>| {
            let vars = log2_ceil(offset);
            let sites = members
                .drain(..)
                .map(|(site, start)| {
                    let m = self.lookups[site].layout.num_variables();
                    StackSite {
                        site,
                        vars: m,
                        selector: start >> m,
                    }
                })
                .collect();
            stacks.push(Stack { vars, sites });
        };
        for i in order {
            let size = self.lookups[i].layout.len();
            if !members.is_empty() && offset + size > 1 << self.stack_vars {
                close(&mut members, offset, &mut stacks);
                offset = 0;
            }
            members.push((i, offset));
            offset += size;
        }
        if !members.is_empty() {
            close(&mut members, offset, &mut stacks);
        }
        stacks
    }

    fn stack_shape(&self, k: usize, stack: &Stack) -> FractionShape {
        FractionShape::new(
            stack.vars,
            &format!("{}/stack{k}/logup.p", self.name),
            &format!("{}/stack{k}/logup.q", self.name),
        )
    }

    fn fraction_shape(&self) -> FractionShape {
        FractionShape::new(
            self.table.num_variables(),
            &self.multiplicity_name(),
            &format!("{}/logup.q", self.name),
        )
    }

    /// The leaves of every tree of the instance, the sites' and the table's: the
    /// degree in `α` of the identity of LogUp.
    pub fn leaves(&self) -> usize {
        self.lookups.iter().map(|l| l.layout.len()).sum::<usize>() + self.table.padded_size()
    }

    /// The bits of grinding before `α`: the identity of LogUp holds for a wrong
    /// lookup at no more than `2 · leaves` values of `α` in the extension of `2^128`,
    /// and the grinding brings each instance to `SECURITY_BITS` at least.
    pub fn pow_bits(&self) -> usize {
        let error = 1 + crate::poly::log2_ceil(self.leaves());
        (error + self.security).saturating_sub(EXTENSION_BITS)
    }

    /// The same instance at another target, for the tests of the grinding.
    pub fn with_security(mut self, bits: usize) -> Self {
        self.security = bits;
        self
    }

    /// The instance of `k` witnesses of one graph in one proof (M8): the sites of
    /// each witness in turn, against one table.
    pub fn repeated(&self, k: usize) -> Self {
        let mut out = self.clone();
        out.lookups = (0..k).flat_map(|_| self.lookups.iter().cloned()).collect();
        out
    }

    /// One line which binds the instance in a transcript.
    pub fn describe(&self) -> String {
        let sites: Vec<String> = self.lookups.iter().map(|l| l.describe()).collect();
        format!(
            "logup {} on {} at {} bits, stacks of 2^{}: {}",
            self.name,
            self.table.describe(),
            self.security,
            self.stack_vars,
            sites.join("; ")
        )
    }
}

/// The leaves of a stack of sites at most, `2^22` leaves being a tree of 256 MB.
pub const STACK_VARS: usize = 22;

/// A site in a stack: its slice is the `selector`-th of `2^vars` leaves.
#[derive(Clone, Copy, Debug)]
struct StackSite {
    site: usize,
    vars: usize,
    selector: usize,
}

/// The sites of one tree, over `vars` variables.
#[derive(Clone, Debug)]
struct Stack {
    vars: usize,
    sites: Vec<StackSite>,
}

impl StackSite {
    /// The equality of the leading coordinates of `r` with the selector, and the
    /// site's coordinates of `r`, the last `vars`.
    fn split<F: Field, EF: ExtensionField<F>>(&self, r: &[EF]) -> (EF, Vec<EF>) {
        let high = r.len() - self.vars;
        let bits: Vec<F> = (0..high)
            .map(|k| F::from_bool((self.selector >> (high - 1 - k)) & 1 == 1))
            .collect();
        (eq_eval(&bits, &r[..high]), r[high..].to_vec())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstanceProof<F, EF> {
    /// The witness of the grinding before `α` and `β`, `0` when the instance needs
    /// none.
    pow: F,
    /// The roots `(p, q)` of the trees of the stacks, then of the table.
    roots: Vec<[EF; 2]>,
    trees: Vec<FractionProof<F, EF>>,
    /// The tuple columns of each site at its leaf point, then the value columns of
    /// the table at its leaf point.
    values: Vec<Vec<EF>>,
}

impl<F, EF> InstanceProof<F, EF> {
    /// Extension elements the proof carries.
    pub(crate) fn len(&self) -> usize {
        2 * self.roots.len()
            + self.trees.iter().map(FractionProof::len).sum::<usize>()
            + self.values.iter().map(Vec::len).sum::<usize>()
    }
}

/// The claims an instance reduces to: on the tuple columns of each site, on the
/// multiplicities and on the value columns of the table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstanceClaims<EF> {
    pub lookups: Vec<Vec<Claim<EF>>>,
    pub multiplicity: Claim<EF>,
    pub table: Vec<Claim<EF>>,
}

/// The tensors of a site against its shape.
fn check_columns<F: Field>(shape: &LookupShape<F>, columns: &[&Tensor<F>]) -> Result<()> {
    if columns.len() != shape.columns.len() {
        return Err(LogupError::Shape(format!(
            "{} tensors for the {} columns of {}",
            columns.len(),
            shape.columns.len(),
            shape.site
        )));
    }
    for (t, (name, _)) in columns.iter().zip(&shape.columns) {
        if t.layout() != &shape.layout {
            return Err(LogupError::Shape(format!(
                "{name} has layout {}, the site {} {}",
                t.layout().describe(),
                shape.site,
                shape.layout.describe()
            )));
        }
    }
    Ok(())
}

fn check_witness<F: Field>(
    shape: &InstanceShape<F>,
    table: &Table<F>,
    columns: &[Vec<&Tensor<F>>],
) -> Result<()> {
    if table.shape() != &shape.table {
        return Err(LogupError::Shape(format!(
            "table {} for an instance of {}",
            table.shape().describe(),
            shape.table.describe()
        )));
    }
    if columns.len() != shape.lookups.len() {
        return Err(LogupError::Shape(format!(
            "{} sites of tensors for {} sites",
            columns.len(),
            shape.lookups.len()
        )));
    }
    for (l, cols) in shape.lookups.iter().zip(columns) {
        check_columns(l, cols)?;
    }
    Ok(())
}

/// The multiplicity of every padded row of the table: how many real positions of
/// the sites look it up. A tuple which is not a row of the table has no honest
/// multiplicity and is an error.
pub fn multiplicities<F: PrimeField64>(
    shape: &InstanceShape<F>,
    table: &Table<F>,
    columns: &[Vec<&Tensor<F>>],
) -> Result<Vec<F>> {
    check_witness(shape, table, columns)?;
    let rows = shape.table.padded_size();
    let mut counts = vec![0u64; rows];
    for (l, cols) in shape.lookups.iter().zip(columns) {
        let mask = l.layout.mask_table::<F>();
        // The rows of the positions `base..base + m.len()`, each given to `bump`.
        let count = |base: usize, m: &[F], bump: &mut dyn FnMut(usize)| -> Result<()> {
            let mut tuple = vec![F::ZERO; l.columns.len()];
            for (i, &real) in m.iter().enumerate() {
                if real.is_zero() {
                    continue;
                }
                let x = base + i;
                for ((v, t), &(_, c)) in tuple.iter_mut().zip(cols).zip(&l.columns) {
                    *v = t.evals()[x] * c;
                }
                match table.row_of(&tuple) {
                    Some(j) => bump(j),
                    None => {
                        return Err(LogupError::Outside(format!(
                            "{} at position {x}: {tuple:?} is not a row of {}",
                            l.site,
                            shape.table.name()
                        )));
                    }
                }
            }
            Ok(())
        };
        // One histogram per task rather than counters shared by the threads, which
        // contend on the few cache lines of a small table; a task holds at least as
        // many positions as the table has rows, so that its histogram is amortised,
        // and fewer than 2^32, which its counters hold. A site too small for two
        // tasks counts into the total directly.
        let tasks = (mask.len() / rows.max(1 << 12))
            .clamp(1, rayon::current_num_threads().max(1))
            .max(mask.len().div_ceil(1 << 31));
        if tasks == 1 {
            count(0, &mask, &mut |j| counts[j] += 1)?;
            continue;
        }
        let size = mask.len().div_ceil(tasks);
        let partial: Vec<Vec<u32>> = mask
            .par_chunks(size)
            .enumerate()
            .map(|(c, m)| {
                let mut local = vec![0u32; rows];
                count(c * size, m, &mut |j| local[j] += 1)?;
                Ok(local)
            })
            .collect::<Result<_>>()?;
        for local in partial {
            counts
                .par_iter_mut()
                .zip(local.par_iter())
                .with_min_len(1 << 14)
                .for_each(|(a, &b)| *a += u64::from(b));
        }
    }
    Ok(counts.into_iter().map(F::from_u64).collect())
}

/// `[c_0, β c_1, β² c_2, …]`: the coefficients of a compressed tuple.
fn coefficients<F: Field, EF: ExtensionField<F>>(scales: &[F], beta: EF) -> Vec<EF> {
    let mut power = EF::ONE;
    scales
        .iter()
        .map(|&c| {
            let out = power * c;
            power *= beta;
            out
        })
        .collect()
}

/// The leaves of a site, the mask over `α − s`, written to its slices of a stack.
fn fill_site_leaves<F: Field, EF: ExtensionField<F>>(
    shape: &LookupShape<F>,
    columns: &[&Tensor<F>],
    alpha: EF,
    beta: EF,
    p: &mut [EF],
    q: &mut [EF],
) {
    let scales: Vec<F> = shape.columns.iter().map(|&(_, c)| c).collect();
    let coeffs = coefficients(&scales, beta);
    let mask = shape.layout.mask_table::<F>();
    assert_eq!(p.len(), mask.len());
    assert_eq!(q.len(), mask.len());
    p.par_iter_mut()
        .zip(mask.par_iter())
        .with_min_len(1 << 12)
        .for_each(|(o, &m)| *o = EF::from(m));
    q.par_iter_mut()
        .enumerate()
        .with_min_len(1 << 12)
        .for_each(|(x, o)| {
            let s: EF = columns
                .iter()
                .zip(&coeffs)
                .map(|(t, &c)| c * t.evals()[x])
                .sum();
            *o = alpha - s;
        });
}

/// The leaves of the table: the multiplicities over `α − t`.
fn table_leaves<F: PrimeField64, EF: ExtensionField<F>>(
    table: &Table<F>,
    multiplicities: &[F],
    alpha: EF,
    beta: EF,
) -> (Vec<EF>, Vec<EF>) {
    let shape = table.shape();
    let index = shape.index_table::<F>();
    let coeffs = coefficients(&vec![F::ONE; shape.width()], beta);
    let p = multiplicities.par_iter().map(|&m| EF::from(m)).collect();
    let q = (0..shape.padded_size())
        .into_par_iter()
        .map(|j| {
            let t: EF = (1..shape.width())
                .map(|c| coeffs[c] * table.column(c - 1)[j])
                .sum::<EF>()
                + index[j];
            alpha - t
        })
        .collect();
    (p, q)
}

/// The bits of soundness each round of LogUp reaches at least, with its grinding.
pub const SECURITY_BITS: usize = 100;
/// The bits of the extension the challenges are drawn from, `p^2 ≥ 2^127.99`.
const EXTENSION_BITS: usize = 127;

/// The shape and the bits of grinding, which the verifier fixes from the graph, then
/// the grinding witness, then `α` and `β`.
fn bind_shape<F, EF, T>(shape: &InstanceShape<F>, t: &mut T)
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    t.observe_label(shape.describe().as_bytes());
    t.observe_base(F::from_u64(shape.pow_bits() as u64));
}

fn sample_challenges<F, EF, T>(t: &mut T) -> (EF, EF)
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    let alpha = t.sample_ext();
    let beta = t.sample_ext();
    (alpha, beta)
}

fn grind<F, EF, T>(shape: &InstanceShape<F>, t: &mut T) -> F
where
    F: TranscriptField,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    match shape.pow_bits() {
        0 => F::ZERO,
        bits => t.grind(bits),
    }
}

/// `Σ_l p_l / q_l = p_T / q_T` on the roots, with every denominator nonzero.
fn check_roots<EF: Field>(roots: &[[EF; 2]]) -> Result<()> {
    let (table, sites) = roots.split_last().expect("the table's root at least");
    if roots.iter().any(|&[_, q]| q.is_zero()) {
        return Err(LogupError::Rejected(
            "a root with a zero denominator".into(),
        ));
    }
    let lhs: EF = sites.iter().map(|&[p, q]| p * q.inverse()).sum();
    if lhs * table[1] != table[0] {
        return Err(LogupError::Rejected(
            "the looked-up fractions do not sum to the table's".into(),
        ));
    }
    Ok(())
}

pub fn prove<F, EF, T>(
    shape: &InstanceShape<F>,
    table: &Table<F>,
    columns: &[Vec<&Tensor<F>>],
    multiplicities: &[F],
    t: &mut T,
) -> Reduced<InstanceProof<F, EF>, InstanceClaims<EF>>
where
    F: TranscriptField + PrimeField64,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    prove_leaves(
        shape,
        table,
        columns,
        multiplicities,
        #[cfg(test)]
        &|_, _, _, _| {},
        t,
    )
}

/// A change to the leaves of a stack, given its index, `α`, and the numerators and
/// denominators: a forging prover for the tests.
#[cfg(test)]
type Leaves<'a, EF> = &'a dyn Fn(usize, EF, &mut [EF], &mut [EF]);

fn prove_leaves<F, EF, T>(
    shape: &InstanceShape<F>,
    table: &Table<F>,
    columns: &[Vec<&Tensor<F>>],
    multiplicities: &[F],
    #[cfg(test)] tamper: Leaves<'_, EF>,
    t: &mut T,
) -> Reduced<InstanceProof<F, EF>, InstanceClaims<EF>>
where
    F: TranscriptField + PrimeField64,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    check_witness(shape, table, columns)?;
    if multiplicities.len() != shape.table.padded_size() {
        return Err(LogupError::Shape(format!(
            "{} multiplicities for a table of {} padded rows",
            multiplicities.len(),
            shape.table.padded_size()
        )));
    }
    bind_shape(shape, t);
    let pow = grind(shape, t);
    let (alpha, beta) = sample_challenges(t);
    // One tree at a time: built, its root observed, reduced and dropped, so that the
    // prover holds the largest stack of the instance and not their sum.
    let stacks = shape.stacks();
    let mut roots = Vec::with_capacity(stacks.len() + 1);
    let mut proofs = Vec::with_capacity(stacks.len() + 1);
    let mut values = vec![Vec::new(); shape.lookups.len() + 1];
    let mut lookups = vec![Vec::new(); shape.lookups.len()];
    for (k, stack) in stacks.iter().enumerate() {
        let mut p = vec![EF::ZERO; 1 << stack.vars];
        let mut q = vec![EF::ONE; 1 << stack.vars];
        // The sites of a stack are disjoint slices in increasing order: each fills
        // its own, side by side.
        {
            let (mut rest_p, mut rest_q, mut at) = (&mut p[..], &mut q[..], 0usize);
            let mut slices = Vec::with_capacity(stack.sites.len());
            for m in &stack.sites {
                let (start, len) = (m.selector << m.vars, 1usize << m.vars);
                let (_, tail) = rest_p.split_at_mut(start - at);
                let (sp, tail_p) = tail.split_at_mut(len);
                let (_, tail) = rest_q.split_at_mut(start - at);
                let (sq, tail_q) = tail.split_at_mut(len);
                slices.push((m.site, sp, sq));
                (rest_p, rest_q, at) = (tail_p, tail_q, start + len);
            }
            slices.into_par_iter().for_each(|(site, sp, sq)| {
                fill_site_leaves(&shape.lookups[site], &columns[site], alpha, beta, sp, sq)
            });
        }
        #[cfg(test)]
        tamper(k, alpha, &mut p, &mut q);
        let tree = FractionTree::new(p, q);
        let (p, q) = tree.root();
        t.send_exts(&[p, q]);
        let fs = shape.stack_shape(k, stack);
        let (proof, leaves) = fraction::prove(&fs, &tree, &fs.root_claims(p, q), t)?;
        drop(tree);
        // The columns of the sites at their points, side by side; sent in order.
        let at_leaves: Vec<(Vec<EF>, Vec<EF>)> = stack
            .sites
            .par_iter()
            .map(|m| {
                let (_, point) = m.split::<F, EF>(&leaves[1].point);
                let v = columns[m.site].iter().map(|c| c.eval(&point)).collect();
                (point, v)
            })
            .collect();
        for (m, (point, v)) in stack.sites.iter().zip(at_leaves) {
            t.send_exts(&v);
            lookups[m.site] = shape.lookups[m.site]
                .columns
                .iter()
                .zip(&v)
                .map(|((name, _), &v)| Claim::new(name, point.clone(), v))
                .collect();
            values[m.site] = v;
        }
        roots.push([p, q]);
        proofs.push(proof);
    }
    let (p, q) = table_leaves(table, multiplicities, alpha, beta);
    let tree = FractionTree::new(p, q);
    let (p, q) = tree.root();
    t.send_exts(&[p, q]);
    let fs = shape.fraction_shape();
    let (proof, [mult, leaf_q]) = fraction::prove(&fs, &tree, &fs.root_claims(p, q), t)?;
    drop(tree);
    roots.push([p, q]);
    let v: Vec<EF> = (0..shape.table.width() - 1)
        .map(|c| table.column_eval(c, &leaf_q.point))
        .collect();
    t.send_exts(&v);
    let table_claims = shape
        .table
        .column_names()
        .iter()
        .zip(&v)
        .map(|(name, &v)| Claim::new(name, leaf_q.point.clone(), v))
        .collect();
    proofs.push(proof);
    values[shape.lookups.len()] = v;
    if t.zk() {
        // The identity of the roots under masks (M11): the inverse of every root's
        // denominator, which the verifier's forms of the pads multiply out.
        let inverses: Vec<EF> = roots
            .iter()
            .map(|&[_, q]: &[EF; 2]| q.try_inverse().unwrap_or(EF::ZERO))
            .collect();
        t.send_exts(&inverses);
    }
    Ok((
        InstanceProof {
            pow,
            roots,
            trees: proofs,
            values,
        },
        InstanceClaims {
            lookups,
            multiplicity: mult,
            table: table_claims,
        },
    ))
}

pub fn verify<F, EF, T>(
    shape: &InstanceShape<F>,
    proof: &InstanceProof<F, EF>,
    t: &mut T,
) -> Result<InstanceClaims<EF>>
where
    F: TranscriptField + PrimeField64,
    EF: ExtensionField<F>,
    T: Transcript<F, EF>,
{
    let stacks = shape.stacks();
    let trees = stacks.len() + 1;
    let sites = shape.lookups.len();
    if proof.roots.len() != trees || proof.trees.len() != trees || proof.values.len() != sites + 1 {
        return Err(LogupError::Rejected(format!(
            "a proof of {} roots, {} trees and {} value sets for {trees} trees and {} value sets",
            proof.roots.len(),
            proof.trees.len(),
            proof.values.len(),
            sites + 1
        )));
    }
    bind_shape(shape, t);
    match shape.pow_bits() {
        0 if proof.pow.is_zero() => {}
        0 => {
            return Err(LogupError::Rejected(
                "a grinding witness for an instance without grinding".into(),
            ));
        }
        bits => {
            if !t.check_witness(bits, proof.pow) {
                return Err(LogupError::Rejected(format!(
                    "the grinding witness of {} bits does not hold",
                    bits
                )));
            }
        }
    }
    let (alpha, beta) = sample_challenges(t);
    let mut lookups = vec![Vec::new(); sites];
    for (k, stack) in stacks.iter().enumerate() {
        let fs = shape.stack_shape(k, stack);
        let root = proof.roots[k];
        t.observe_exts(&root);
        let [p, q] = fraction::verify(&fs, &fs.root_claims(root[0], root[1]), &proof.trees[k], t)?;
        // The leaves of the stack recombined from its sites, the filler `0 / 1`.
        let (mut p_sum, mut q_sum, mut covered) = (EF::ZERO, EF::ZERO, EF::ZERO);
        for m in &stack.sites {
            let l = &shape.lookups[m.site];
            let v = &proof.values[m.site];
            if v.len() != l.columns.len() {
                return Err(LogupError::Rejected(format!(
                    "{} values for the {} columns of {}",
                    v.len(),
                    l.columns.len(),
                    l.site
                )));
            }
            let (eq, point) = m.split::<F, EF>(&q.point);
            let scales: Vec<F> = l.columns.iter().map(|&(_, c)| c).collect();
            let s: EF = coefficients(&scales, beta)
                .iter()
                .zip(v)
                .map(|(&c, &v)| c * v)
                .sum();
            p_sum += eq * l.layout.mask_eval::<EF>(&point);
            q_sum += eq * (alpha - s);
            covered += eq;
            lookups[m.site] = l
                .columns
                .iter()
                .zip(v)
                .map(|((name, _), &v)| Claim::new(name, point.clone(), v))
                .collect();
        }
        if p.value != p_sum {
            return Err(LogupError::Rejected(format!(
                "stack {k} of {}: the numerators are not the masks",
                shape.name
            )));
        }
        if q.value != q_sum + EF::ONE - covered {
            return Err(LogupError::Rejected(format!(
                "stack {k} of {}: the denominators are not α minus the compressed tuples",
                shape.name
            )));
        }
        for m in &stack.sites {
            t.observe_exts(&proof.values[m.site]);
        }
    }
    let fs = shape.fraction_shape();
    let root = proof.roots[trees - 1];
    t.observe_exts(&root);
    let [mult, q] = fraction::verify(
        &fs,
        &fs.root_claims(root[0], root[1]),
        &proof.trees[trees - 1],
        t,
    )?;
    let v = &proof.values[sites];
    if v.len() != shape.table.width() - 1 {
        return Err(LogupError::Rejected(format!(
            "{} values for the {} value columns of {}",
            v.len(),
            shape.table.width() - 1,
            shape.table.name()
        )));
    }
    let coeffs = coefficients(&vec![F::ONE; shape.table.width()], beta);
    let row: EF = shape.table.index_eval(&q.point)
        + coeffs[1..].iter().zip(v).map(|(&c, &v)| c * v).sum::<EF>();
    if q.value != alpha - row {
        return Err(LogupError::Rejected(format!(
            "{}: the denominators are not α minus the compressed row",
            shape.table.name()
        )));
    }
    t.observe_exts(v);
    // Each root is bound to its leaves by its own reduction, whose challenges follow
    // it, so the identity is checked once every tree is reduced.
    check_roots(&proof.roots)?;
    let table = shape
        .table
        .column_names()
        .iter()
        .zip(v)
        .map(|(name, &v)| Claim::new(name, q.point.clone(), v))
        .collect();
    Ok(InstanceClaims {
        lookups,
        multiplicity: mult,
        table,
    })
}

/// The claims of a masked instance (M11), their values forms.
#[derive(Clone, Debug)]
pub struct MaskedClaims {
    pub lookups: Vec<Vec<SClaim>>,
    pub multiplicity: SClaim,
    pub table: Vec<SClaim>,
}

/// `verify` on a masked proof (M11). The identity of the roots, with their
/// denominators nonzero, is that the prover's inverse `u` of every denominator has
/// `q · u = 1` and that `Σ_l p_l u_l = p_T u_T` over the sites' roots and the table's,
/// relations of the book.
pub fn verify_masked<T>(
    shape: &InstanceShape<F>,
    zk: &mut Masks<'_>,
    t: &mut T,
) -> Result<MaskedClaims>
where
    T: Transcript<F, EF>,
{
    let stacks = shape.stacks();
    let sites = shape.lookups.len();
    bind_shape(shape, t);
    if let bits @ 1.. = shape.pow_bits() {
        let w = zk.pow().map_err(LogupError::Rejected)?;
        if zk.is_counting() {
            t.observe(w);
            let _ = t.sample_bits(bits);
        } else if !t.check_witness(bits, w) {
            return Err(LogupError::Rejected(format!(
                "the grinding witness of {bits} bits does not hold"
            )));
        }
    }
    let (alpha, beta): (EF, EF) = sample_challenges(t);
    let root_claims = |fs: &FractionShape, r: &[Sym]| {
        let (pn, qn) = fs.names(fs.depth());
        [
            SClaim::new(&pn, vec![], r[0].clone()),
            SClaim::new(&qn, vec![], r[1].clone()),
        ]
    };
    let mut roots: Vec<Vec<Sym>> = Vec::with_capacity(stacks.len() + 1);
    let mut lookups = vec![Vec::new(); sites];
    for (k, stack) in stacks.iter().enumerate() {
        let fs = shape.stack_shape(k, stack);
        let root = zk.read(t, 2).map_err(LogupError::Rejected)?;
        let [p, q] = fraction::verify_masked(&fs, &root_claims(&fs, &root), zk, t)?;
        roots.push(root);
        let (mut p_sum, mut q_sum, mut covered) = (EF::ZERO, Sym::default(), EF::ZERO);
        for m in &stack.sites {
            let l = &shape.lookups[m.site];
            let v = zk.read(t, l.columns.len()).map_err(LogupError::Rejected)?;
            let (eq, point) = m.split::<F, EF>(&q.point);
            let scales: Vec<F> = l.columns.iter().map(|&(_, c)| c).collect();
            let s = sym::combine(
                coefficients(&scales, beta)
                    .into_iter()
                    .zip(&v)
                    .map(|(c, v)| (v, c)),
            );
            p_sum += eq * l.layout.mask_eval::<EF>(&point);
            q_sum = q_sum + (Sym::constant(alpha) - s).scale(eq);
            covered += eq;
            lookups[m.site] = l
                .columns
                .iter()
                .zip(v)
                .map(|((name, _), v)| SClaim::new(name, point.clone(), v))
                .collect();
        }
        zk.book.equal(&p.value, &Sym::constant(p_sum));
        zk.book.equal(&q.value, &(q_sum + (EF::ONE - covered)));
    }
    let fs = shape.fraction_shape();
    let root = zk.read(t, 2).map_err(LogupError::Rejected)?;
    let [mult, q] = fraction::verify_masked(&fs, &root_claims(&fs, &root), zk, t)?;
    roots.push(root);
    let v = zk
        .read(t, shape.table.width() - 1)
        .map_err(LogupError::Rejected)?;
    let coeffs = coefficients(&vec![F::ONE; shape.table.width()], beta);
    let row = sym::combine(coeffs[1..].iter().zip(&v).map(|(&c, v)| (v, c)))
        + shape.table.index_eval(&q.point);
    zk.book.equal(&q.value, &(Sym::constant(alpha) - row));
    let inverses = zk.read(t, roots.len()).map_err(LogupError::Rejected)?;
    let one = Sym::constant(EF::ONE);
    for (r, u) in roots.iter().zip(&inverses) {
        zk.book.equal_products(&one, &[(EF::ONE, &r[1], u)]);
    }
    let (table, sites_roots) = roots.split_last().expect("the table's root");
    let u_table = inverses.last().expect("the table's inverse");
    let mut products: Vec<(EF, &Sym, &Sym)> = sites_roots
        .iter()
        .zip(&inverses)
        .map(|(r, u)| (EF::ONE, &r[0], u))
        .collect();
    products.push((EF::NEG_ONE, &table[0], u_table));
    zk.book.equal_products(&Sym::default(), &products);
    let table = shape
        .table
        .column_names()
        .iter()
        .zip(v)
        .map(|(name, v)| SClaim::new(name, q.point.clone(), v))
        .collect();
    Ok(MaskedClaims {
        lookups,
        multiplicity: mult,
        table,
    })
}

#[cfg(test)]
mod tests {
    use p3_field::PrimeCharacteristicRing;
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::*;
    use crate::poly::{EF, F, embed};
    use crate::sumcheck::new_transcript;

    impl InstanceShape<F> {
        /// The same instance in stacks of `2^vars` leaves at most, for the tests.
        fn with_stack_vars(mut self, vars: usize) -> Self {
            self.stack_vars = vars;
            self
        }
    }

    /// A pair table of 13 rows at offset −3, and the pair columns of two sites, of
    /// layouts (5, 3) and (7), with random rows.
    struct Case {
        table: Table<F>,
        shape: InstanceShape<F>,
        sites: Vec<[Tensor<F>; 2]>,
    }

    fn case(seed: u64) -> Case {
        let mut rng = SmallRng::seed_from_u64(seed);
        let values: Vec<i64> = (0..13).map(|_| rng.random_range(-1000..1000)).collect();
        let table = Table::new("pair", 13, -3, &[("out", &values)]).unwrap();
        let layouts = [
            Layout::new(&[("token", 5), ("lane", 3)]).unwrap(),
            Layout::new(&[("x", 7)]).unwrap(),
        ];
        let mut sites = Vec::new();
        let mut lookups = Vec::new();
        for (i, layout) in layouts.iter().enumerate() {
            let n: usize = layout.real_sizes().iter().product();
            let rows: Vec<usize> = (0..n).map(|_| rng.random_range(0..13)).collect();
            let ins: Vec<F> = rows.iter().map(|&j| embed(j as i64 - 3)).collect();
            let outs: Vec<F> = rows.iter().map(|&j| embed(values[j])).collect();
            let (a, b) = (format!("in{i}"), format!("out{i}"));
            lookups.push(LookupShape::new(
                &format!("site{i}"),
                "pair",
                layout,
                &[(&a, F::ONE), (&b, F::ONE)],
            ));
            sites.push([
                Tensor::from_values(layout.clone(), &ins).unwrap(),
                Tensor::from_values(layout.clone(), &outs).unwrap(),
            ]);
        }
        let shape = InstanceShape::new("pair", table.shape(), lookups).unwrap();
        Case {
            table,
            shape,
            sites,
        }
    }

    fn columns(sites: &[[Tensor<F>; 2]]) -> Vec<Vec<&Tensor<F>>> {
        sites.iter().map(|s| s.iter().collect()).collect()
    }

    fn run(
        c: &Case,
        sites: &[[Tensor<F>; 2]],
        mult: &[F],
    ) -> (
        InstanceProof<F, EF>,
        InstanceClaims<EF>,
        Result<InstanceClaims<EF>>,
    ) {
        let mut tp = new_transcript(b"logup");
        let (proof, claims) =
            prove::<F, EF, _>(&c.shape, &c.table, &columns(sites), mult, &mut tp).unwrap();
        let mut tv = new_transcript(b"logup");
        let verified = verify(&c.shape, &proof, &mut tv);
        (proof, claims, verified)
    }

    /// Completeness, the naive check of every claim, and the rejection of a wrong
    /// output, a wrong multiplicity, an input outside the table and a tampered root
    /// and value of the proof.
    #[test]
    fn pair_lookups() {
        let c = case(7);
        let mult = multiplicities(&c.shape, &c.table, &columns(&c.sites)).unwrap();
        let total: u64 = mult.iter().map(|m| m.as_canonical_u64()).sum();
        assert_eq!(total, 5 * 3 + 7);
        let mut tp = new_transcript(b"logup");
        let (proof, claims) =
            prove::<F, EF, _>(&c.shape, &c.table, &columns(&c.sites), &mult, &mut tp).unwrap();
        let mut tv = new_transcript(b"logup");
        assert_eq!(verify(&c.shape, &proof, &mut tv).unwrap(), claims);
        assert_eq!(
            Transcript::<F, EF>::sample_ext(&mut tp),
            Transcript::<F, EF>::sample_ext(&mut tv)
        );
        for (site, cl) in c.sites.iter().zip(&claims.lookups) {
            for (t, claim) in site.iter().zip(cl) {
                assert_eq!(claim.value, t.eval_naive(&claim.point), "{}", claim.tensor);
            }
        }
        assert_eq!(claims.lookups[1][1].tensor, "out1");
        let rows = Layout::new(&[("row", 16)]).unwrap();
        let m = Tensor::new(rows, mult.clone()).unwrap();
        assert_eq!(claims.multiplicity.tensor, "pair/mult");
        assert_eq!(
            claims.multiplicity.value,
            m.eval_naive(&claims.multiplicity.point)
        );
        assert_eq!(claims.table[0].tensor, "pair/out");
        assert_eq!(
            claims.table[0].value,
            c.table.column_tensor(0).eval_naive(&claims.table[0].point)
        );

        // An output which is not the table's at its index.
        let mut bad = c.sites.clone();
        bad[0][1].evals_mut()[4] += F::ONE;
        assert!(multiplicities(&c.shape, &c.table, &columns(&bad)).is_err());
        assert!(matches!(
            run(&c, &bad, &mult).2,
            Err(LogupError::Rejected(_))
        ));
        // One multiplicity off by one.
        let mut m = mult.clone();
        m[2] += F::ONE;
        assert!(run(&c, &c.sites, &m).2.is_err());
        // An index past the last row with the last row's output: neither a row nor
        // a padded row, which repeat the last index too. The prover keeps the honest
        // multiplicities, its best choice, since no multiplicity fits the identity.
        let mut bad = c.sites.clone();
        bad[1][0].evals_mut()[3] = embed(13 - 3);
        bad[1][1].evals_mut()[3] = c.table.column(0)[12];
        assert!(matches!(
            multiplicities(&c.shape, &c.table, &columns(&bad)),
            Err(LogupError::Outside(_))
        ));
        assert!(run(&c, &bad, &mult).2.is_err());
        // A tampered root and a tampered value.
        let (mut proof, _, _) = run(&c, &c.sites, &mult);
        proof.roots[1][0] += EF::ONE;
        assert!(verify(&c.shape, &proof, &mut new_transcript(b"logup")).is_err());
        let (mut proof, _, _) = run(&c, &c.sites, &mult);
        proof.values[0][1] += EF::ONE;
        assert!(verify(&c.shape, &proof, &mut new_transcript(b"logup")).is_err());
        let (mut proof, _, _) = run(&c, &c.sites, &mult);
        proof.values[2][0] += EF::ONE;
        assert!(verify(&c.shape, &proof, &mut new_transcript(b"logup")).is_err());
    }

    /// The sites in stacks of every size, from one stack of both to a stack each,
    /// prove and verify with the claims of one tree per stack, and a changed value
    /// of a site is refused under each.
    #[test]
    fn stacked_sites() {
        let c = case(11);
        let mult = multiplicities(&c.shape, &c.table, &columns(&c.sites)).unwrap();
        for vars in 0..=7 {
            let shape = c.shape.clone().with_stack_vars(vars);
            let stacks = shape.stacks().len();
            assert_eq!(stacks, if vars >= 6 { 1 } else { 2 }, "2^{vars}");
            let mut tp = new_transcript(b"logup");
            let (proof, claims) =
                prove::<F, EF, _>(&shape, &c.table, &columns(&c.sites), &mult, &mut tp).unwrap();
            assert_eq!(proof.trees.len(), stacks + 1);
            let mut tv = new_transcript(b"logup");
            assert_eq!(verify(&shape, &proof, &mut tv).unwrap(), claims);
            for (site, cl) in c.sites.iter().zip(&claims.lookups) {
                for (t, claim) in site.iter().zip(cl) {
                    assert_eq!(claim.value, t.eval_naive(&claim.point), "{}", claim.tensor);
                }
            }
            let mut bad = proof.clone();
            bad.values[1][0] += EF::ONE;
            assert!(verify(&shape, &bad, &mut new_transcript(b"logup")).is_err());
        }
    }

    /// A lookup outside the table whose fraction the prover cancels in the filler of
    /// the stack, `−1 / (α − s)` and `1 / (α − t)` for a row `t`, so that every root
    /// and every layer of the tree holds: refused at the recombination of the leaves.
    #[test]
    fn filler_is_inert() {
        let c = case(12);
        assert_eq!(c.shape.stacks().len(), 1);
        let honest = c.sites.clone();
        let mult = multiplicities(&c.shape, &c.table, &columns(&honest)).unwrap();
        let mut sites = c.sites.clone();
        // Site 1 is at offset 32 of a stack of 64 leaves; its position 3 is leaf 35.
        sites[1][0].evals_mut()[3] = embed(13 - 3);
        sites[1][1].evals_mut()[3] = F::from_u64(77);
        let (good, bad) = (
            [honest[1][0].evals()[3], honest[1][1].evals()[3]],
            [sites[1][0].evals()[3], sites[1][1].evals()[3]],
        );
        let beta_of = |t: &mut crate::sumcheck::ProofTranscript| {
            // Replays the shape and the challenges of the honest prover.
            bind_shape::<F, EF, _>(&c.shape, t);
            let _ = grind::<F, EF, _>(&c.shape, t);
            sample_challenges::<F, EF, _>(t).1
        };
        let beta = beta_of(&mut new_transcript(b"logup"));
        let tamper = |_: usize, alpha: EF, p: &mut [EF], q: &mut [EF]| {
            p[40] = -EF::ONE;
            q[40] = alpha - (EF::from(bad[0]) + beta * bad[1]);
            p[41] = EF::ONE;
            q[41] = alpha - (EF::from(good[0]) + beta * good[1]);
        };
        let mut tp = new_transcript(b"logup");
        let (proof, _) = prove_leaves::<F, EF, _>(
            &c.shape,
            &c.table,
            &columns(&sites),
            &mult,
            &tamper,
            &mut tp,
        )
        .unwrap();
        // The forged stack sums to the honest fraction, so the roots hold.
        let (honest_proof, _, _) = run(&c, &honest, &mult);
        let ([p0, q0], [p1, q1]) = (honest_proof.roots[0], proof.roots[0]);
        assert_eq!(p0 * q1, p1 * q0);
        let r = verify(&c.shape, &proof, &mut new_transcript(b"logup"));
        assert!(matches!(r, Err(LogupError::Rejected(m)) if m.contains("numerators")));
    }

    /// The grinding before `α`: at a target which needs it, an honest witness is
    /// accepted and another one refused, and a witness where none is due too.
    #[test]
    fn grinding() {
        let c = case(7);
        let mult = multiplicities(&c.shape, &c.table, &columns(&c.sites)).unwrap();
        assert_eq!(c.shape.pow_bits(), 0);
        let (mut proof, _, verified) = run(&c, &c.sites, &mult);
        verified.unwrap();
        proof.pow = F::ONE;
        assert!(verify(&c.shape, &proof, &mut new_transcript(b"logup")).is_err());
        let hard = Case {
            shape: c.shape.clone().with_security(126),
            ..c
        };
        assert!(hard.shape.pow_bits() >= 5);
        let (mut proof, _, verified) = run(&hard, &hard.sites, &mult);
        verified.unwrap();
        proof.pow += F::ONE;
        let r = verify(&hard.shape, &proof, &mut new_transcript(b"logup"));
        assert!(matches!(r, Err(LogupError::Rejected(m)) if m.contains("grinding")));
    }

    /// The padding of both sides: a padded position of a site is not looked up,
    /// whatever it holds, and a multiplicity moved from the last row to a padded
    /// row, which repeats it, looks up the same tuples.
    #[test]
    fn padding_is_inert() {
        let c = case(8);
        let mult = multiplicities(&c.shape, &c.table, &columns(&c.sites)).unwrap();
        let mut sites = c.sites.clone();
        // Position (0, 3) of the (5, 3) layout padded to (8, 4).
        sites[0][0].evals_mut()[3] = F::from_u64(123_456);
        assert!(multiplicities(&c.shape, &c.table, &columns(&sites)).is_ok());
        assert!(run(&c, &sites, &mult).2.is_ok());
        // Look the last row up at least once.
        let mut sites = c.sites.clone();
        sites[1][0].evals_mut()[0] = embed(12 - 3);
        sites[1][1].evals_mut()[0] = c.table.column(0)[12];
        let mut m = multiplicities(&c.shape, &c.table, &columns(&sites)).unwrap();
        m[12] -= F::ONE;
        m[15] += F::ONE;
        assert!(run(&c, &sites, &m).2.is_ok());
    }

    /// The attack repeat-padding prevents: a prover which looks up `(size + offset, 0)`,
    /// the row a zero-padded table would hold at its first padded row, and puts the
    /// multiplicity of that lookup on the padded row 13. The padded rows are
    /// `(9, T[12])`, and the verifier rejects.
    #[test]
    fn zero_row_is_not_in_the_padding() {
        let c = case(10);
        let mut m = multiplicities(&c.shape, &c.table, &columns(&c.sites)).unwrap();
        let j = (crate::poly::unembed(c.sites[1][0].evals()[0]).unwrap() + 3) as usize;
        let mut sites = c.sites.clone();
        sites[1][0].evals_mut()[0] = embed(13 - 3);
        sites[1][1].evals_mut()[0] = F::ZERO;
        assert!(matches!(
            multiplicities(&c.shape, &c.table, &columns(&sites)),
            Err(LogupError::Outside(_))
        ));
        m[j] -= F::ONE;
        m[13] += F::ONE;
        assert!(matches!(
            run(&c, &sites, &m).2,
            Err(LogupError::Rejected(_))
        ));
    }

    /// A tuple of the wrong width, a site on another table and tensors of another
    /// layout are refused before any round.
    #[test]
    fn shapes() {
        let c = case(9);
        let layout = Layout::new(&[("x", 4)]).unwrap();
        let one = LookupShape::new("s", "pair", &layout, &[("a", F::ONE)]);
        assert!(InstanceShape::new("pair", c.table.shape(), vec![one]).is_err());
        let other = LookupShape::new("s", "gelu", &layout, &[("a", F::ONE), ("b", F::ONE)]);
        assert!(InstanceShape::new("pair", c.table.shape(), vec![other]).is_err());
        let mut sites = c.sites.clone();
        sites.swap(0, 1);
        assert!(multiplicities(&c.shape, &c.table, &columns(&sites)).is_err());
    }
}
