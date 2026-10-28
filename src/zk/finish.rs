//! The end of a masked proof: the proof that the book of the verifier's walk holds,
//! with nothing revealed but masked values.
//!
//! The relations are batched by a challenge `β` into one, `L + Σ w p_i p_j = 0`, a
//! form `L` of the pads and of the claims' values, and the products of pads. The
//! products are one sumcheck, `Σ_k w_k X(k) Y(k) = −L`, over the tables `X` and `Y`
//! which gather the pads of each product, padded with rows of unused pads of weight
//! zero, so that `X(ρ)` and `Y(ρ)`, which its end sends, are uniform. What remains is
//! linear, `c + Σ_s ⟨U_s, stack_s⟩ = 0` over the stacks of the commitments, `U_s`
//! the weights of the claims and pads on stack `s`. Every stack but the one of the
//! pads, `s*`, sends its share `⟨U_s, stack_s⟩` under a pad of its own and proves it
//! by an inner product with `U_s`; the stack of the pads then proves the rest, whose
//! sum is public. Each of these sumchecks is masked (`masked`) and ends at a point
//! where its stack is opened, the value at it masked by the stack's tail.
//!
//! The sum of the products and the shares are not public: their sumchecks keep the
//! sum of their masks hidden, and their masks are committed with the pads, before
//! the walk, so that the relations of their first rounds and their residuals are
//! relations on the stack of the pads, which its own sumcheck proves with the rest.
//! That last sumcheck has a public sum, and its masks are a commitment of their
//! own, made at the end, whose claims, its residual and a claim on its tail, a
//! sumcheck in the clear batches: its first round binds the leading variable, which
//! splits the masks from the tail of randomness, half of the commitment, that the
//! claim on it spreads into every round. It is opened at one point like the others.

use p3_field::{BasedVectorSpace, PrimeCharacteristicRing};
use serde::{Deserialize, Serialize};

use super::masked::{self, Mask, Pair, Received, Sent, Triple};
use super::{Book, On, Sym, Var};
use crate::pcs::{Member, Pcs, Role, Stacks};
use crate::poly::{EF, F, Layout, Tensor, eq_eval, eq_table, log2_ceil};
use crate::sumcheck::Transcript;

/// The rows of unused pads which pad the tables of the products.
pub const SLACK_ROWS: usize = 16;

/// The rounds of the masks of each stack proven apart, those of the largest stack.
pub const SPLIT_ROUNDS: usize = 24;

/// The relations one end batches at most.
pub const MAX_RELATIONS: usize = 1 << 28;

/// The stacks a proof over commitments of `members` members in all may share its
/// linear relation over, each with a pad: one per member, a member spanning
/// several stacks only past `2^24` entries, and as many again.
pub fn splits(members: usize) -> usize {
    64 + members
}

/// The pads of a proof of `messages` messages: one per message, one per stack of the
/// split, and the slack rows of the products.
pub fn pad_count(messages: usize, splits: usize) -> usize {
    messages + splits + 2 * SLACK_ROWS
}

/// The rows of the products' tables for `quad` products of pads.
fn product_rows(quad: usize) -> usize {
    (quad + SLACK_ROWS).next_power_of_two()
}

/// The masks committed with the pads, as elements of the extension: those of the
/// products' sumcheck and of the sumchecks of at most `stacks` stacks proven apart,
/// `SPLIT_ROUNDS` rounds each, four coefficients per round.
pub fn end_masks(quad: usize, stacks: usize) -> usize {
    4 * (log2_ceil(product_rows(quad)) + SPLIT_ROUNDS * stacks)
}

/// The member of the pads and the masks: the pads, then the masks, two base-field
/// entries per element of the extension, its coordinates.
pub fn hidden_layout(pads: usize, masks: usize) -> Layout {
    Layout::new(&[("hidden", (2 * (pads + masks)).next_power_of_two())]).expect("a power of two")
}

/// The stacks a proof may prove apart: every stack of its commitments, those of the
/// advice counted without the masks, which add one at most.
pub fn end_stacks<P: Pcs<F, EF>>(
    pcs: &P,
    groups: &[(&[Member], Role)],
    advice: &[Member],
) -> Result<usize, String> {
    let mut n = 1;
    for (m, r) in groups {
        n += pcs
            .masked_stacks(m, *r)
            .map_err(|e| e.to_string())?
            .parts
            .len();
    }
    n += pcs
        .masked_stacks(advice, Role::Fresh)
        .map_err(|e| e.to_string())?
        .parts
        .len();
    Ok(n)
}

/// The member a masked proof adds to its advice, `advice`: the pads of its
/// `messages` messages, those of the stacks proven apart, `splits` of them, and the
/// masks of its hidden sums, from element `masks_at` of the member on. Both sides
/// derive it, the prover from the book of the count, the verifier from the book of
/// the walk, which have the same shape. Returns the member, `splits` and `masks_at`.
pub fn hidden_member<P: Pcs<F, EF>>(
    pcs: &P,
    groups: &[(&[Member], Role)],
    advice: &[Member],
    messages: usize,
    book: &Book,
) -> Result<(Member, usize, usize), String> {
    let members = groups.iter().map(|(m, _)| m.len()).sum::<usize>() + advice.len() + 1;
    let splits = splits(members);
    let pads = pad_count(messages, splits);
    // The stacks of the advice with a member of the pads alone, which the masks
    // enlarge by one stack at most.
    let alone = Member::new(hidden_layout(pads, 0), true);
    let with: Vec<Member> = advice.iter().cloned().chain([alone]).collect();
    let stacks = end_stacks(pcs, groups, &with)?;
    let masks = end_masks(quad_count(book), stacks);
    Ok((Member::new(hidden_layout(pads, masks), true), splits, pads))
}

/// The products of pads in a book.
pub fn quad_count(book: &Book) -> usize {
    book.relations.iter().map(|r| r.quad.len()).sum()
}

/// The element `X` of the extension, the second coordinate's weight.
fn x_ext() -> EF {
    EF::from_basis_coefficients_slice(&[F::ZERO, F::ONE]).expect("two coordinates")
}

/// The base-field entries of extension elements, two each.
pub fn to_base(xs: &[EF]) -> Vec<F> {
    xs.iter()
        .flat_map(|x| x.as_basis_coefficients_slice().to_vec())
        .collect()
}

/// A commitment the end opens: its commitment, members and role, and the prover's data.
pub struct Com<'a, P: Pcs<F, EF>> {
    pub commitment: &'a P::Commitment,
    pub members: Vec<Member>,
    pub role: Role,
    pub data: Option<&'a P::ProverData>,
}

/// What the advice holds for the end: member `member` of commitment `com`, the pads
/// of `messages` messages and `splits` stacks, then the masks of the hidden sums
/// from element `masks_at`; their values on the prover's side.
pub struct Hidden<'a> {
    pub com: usize,
    pub member: usize,
    pub messages: usize,
    pub splits: usize,
    pub masks_at: usize,
    pub pad_values: Option<&'a [EF]>,
    pub mask_values: Option<&'a [EF]>,
}

impl Hidden<'_> {
    fn split(&self, k: usize) -> usize {
        self.messages + k
    }

    fn slack_x(&self, k: usize) -> usize {
        self.messages + self.splits + k
    }

    fn slack_y(&self, k: usize) -> usize {
        self.messages + self.splits + SLACK_ROWS + k
    }
}

/// The end of a masked proof: the commitment to the masks of its last sumcheck, the
/// messages, and the opening of each stack, in order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Finish<C, O> {
    pub masks: C,
    pub messages: Vec<EF>,
    pub openings: Vec<O>,
}

/// A term of a linear form on one stack: the value of a claim on a member, or an
/// entry of the stack, by its physical index.
#[derive(Clone, Debug)]
enum Term {
    Open {
        member: usize,
        point: Vec<EF>,
        a: EF,
    },
    Entry {
        x: usize,
        a: EF,
    },
}

/// A linear form over the stacks: its terms by `(commitment, stack)`, and a constant.
#[derive(Clone, Debug, Default)]
struct Form {
    by: std::collections::BTreeMap<(usize, usize), Vec<Term>>,
    c: EF,
}

impl Form {
    fn constant(c: EF) -> Self {
        Self {
            c,
            ..Self::default()
        }
    }

    fn of(sym: &Sym, book: &Book, stacks: &[Stacks], advice: usize, hidden: &Hidden<'_>) -> Self {
        let mut out = Form::constant(sym.c);
        let u = x_ext();
        for &(v, a) in &sym.terms {
            match v {
                Var::Open(j) => {
                    let o = &book.opens[j];
                    let (com, member) = match o.on {
                        On::Group(g, m) => (g, m),
                        On::Advice(m) => (advice, m),
                    };
                    for part in stacks[com].parts_of(member) {
                        out.by.entry((com, part)).or_default().push(Term::Open {
                            member,
                            point: o.point.clone(),
                            a,
                        });
                    }
                }
                Var::Pad(i) => {
                    out.entry(stacks, hidden.com, hidden.member, 2 * i, a);
                    out.entry(stacks, hidden.com, hidden.member, 2 * i + 1, a * u);
                }
            }
        }
        out
    }

    fn entry(&mut self, stacks: &[Stacks], com: usize, member: usize, e: usize, a: EF) {
        let (part, x) = stacks[com].entry(member, e);
        self.by
            .entry((com, part))
            .or_default()
            .push(Term::Entry { x, a });
    }

    /// `a` times the extension element at entries `2e, 2e + 1` of a member.
    fn ext(&mut self, stacks: &[Stacks], com: usize, member: usize, e: usize, a: EF) {
        self.entry(stacks, com, member, 2 * e, a);
        self.entry(stacks, com, member, 2 * e + 1, a * x_ext());
    }

    fn add(&mut self, other: Form, k: EF) {
        self.c += other.c * k;
        for (key, terms) in other.by {
            let into = self.by.entry(key).or_default();
            into.extend(terms.into_iter().map(|t| match t {
                Term::Open { member, point, a } => Term::Open {
                    member,
                    point,
                    a: a * k,
                },
                Term::Entry { x, a } => Term::Entry { x, a: a * k },
            }));
        }
    }

    /// Whether the form has a term on stack `part` of commitment `com`.
    fn touches(&self, com: usize, part: usize) -> bool {
        self.by.contains_key(&(com, part))
    }

    /// The weights of the form on stack `part` of commitment `com`, in the physical
    /// order.
    fn table(&self, stacks: &Stacks, com: usize, part: usize) -> Vec<EF> {
        let mut table = vec![EF::ZERO; 1 << stacks.parts[part]];
        for t in self.by.get(&(com, part)).into_iter().flatten() {
            match t {
                Term::Open { member, point, a } => {
                    stacks.add_claim_on(&mut table, part, *member, point, *a)
                }
                Term::Entry { x, a } => table[*x] += *a,
            }
        }
        table
    }

    /// The weights of the form on stack `part` of `com` at its physical point `gamma`.
    fn at(&self, stacks: &Stacks, com: usize, part: usize, gamma: &[EF]) -> EF {
        let nv = stacks.parts[part];
        self.by
            .get(&(com, part))
            .into_iter()
            .flatten()
            .map(|t| match t {
                Term::Open { member, point, a } => {
                    *a * stacks.claim_at(part, *member, point, gamma)
                }
                Term::Entry { x, a } => *a * index_eq(*x, nv, gamma),
            })
            .sum()
    }
}

/// `eq(bits(x), gamma)` for an index of `nv` bits, the first most significant.
fn index_eq(x: usize, nv: usize, gamma: &[EF]) -> EF {
    (0..nv)
        .map(|k| {
            if (x >> (nv - 1 - k)) & 1 == 1 {
                gamma[k]
            } else {
                EF::ONE - gamma[k]
            }
        })
        .product()
}

/// The MLE of a table at a point.
fn table_eval(table: &[EF], point: &[EF]) -> EF {
    let eq = eq_table(point);
    table.iter().zip(&eq).map(|(&a, &b)| a * b).sum()
}

/// The shape both sides derive: the stacks of each commitment, the stack of the pads,
/// the stacks proven apart, with their pads, and the products; and the relations
/// batched by `β`.
struct Plan {
    stacks: Vec<Stacks>,
    star: (usize, usize),
    /// The stacks proven apart, in order: `(com, part, split pad)`.
    split: Vec<(usize, usize, usize)>,
    /// The quadratic terms `(i, j, w)`.
    quad: Vec<(usize, usize, EF)>,
    lin: Sym,
}

fn plan<P: Pcs<F, EF>>(
    pcs: &P,
    coms: &[(&[Member], Role)],
    hidden: &Hidden<'_>,
    book: &Book,
    beta: EF,
) -> Result<Plan, String> {
    let stacks: Vec<Stacks> = coms
        .iter()
        .map(|(m, r)| pcs.masked_stacks(m, *r).map_err(|e| e.to_string()))
        .collect::<Result<_, _>>()?;
    // The hidden member is one box, which the end reads at `entry` and whose stack
    // `s*` proves the rest of the book alone.
    if stacks[hidden.com].slots_of(hidden.member).len() != 1 {
        return Err("a hidden member of more than one box".into());
    }
    let star = (hidden.com, stacks[hidden.com].entry(hidden.member, 0).0);
    // The batch by powers of β errs with probability `(r − 1) / |EF|` for `r`
    // relations, below `2^-100` under this bound.
    if book.relations.len() >= MAX_RELATIONS {
        return Err(format!(
            "{} relations for {MAX_RELATIONS}",
            book.relations.len()
        ));
    }
    if let Some(nv) = stacks
        .iter()
        .flat_map(|s| s.parts.iter())
        .find(|&&nv| nv > SPLIT_ROUNDS)
    {
        return Err(format!(
            "a stack of 2^{nv} for masks of {SPLIT_ROUNDS} rounds"
        ));
    }
    let advice = coms.len() - 1;
    let mut lin = Sym::default();
    let mut quad = Vec::new();
    let mut k = EF::ONE;
    for r in &book.relations {
        lin = lin + r.lin.scale(k);
        quad.extend(r.quad.iter().map(|&(i, j, w)| (i, j, w * k)));
        k *= beta;
    }
    let lin = lin.compact();
    // The stacks any relation has a term on, whatever β, but `s*`, in order.
    let mut all = Sym::default();
    for r in &book.relations {
        all = all + r.lin.clone();
    }
    all.terms.iter_mut().for_each(|t| t.1 = EF::ONE);
    let form = Form::of(&all.compact(), book, &stacks, advice, hidden);
    let mut split = Vec::new();
    for (c, s) in stacks.iter().enumerate() {
        for p in 0..s.parts.len() {
            if (c, p) != star && form.touches(c, p) {
                split.push((c, p, split.len()));
            }
        }
    }
    if split.len() > hidden.splits {
        return Err(format!("{} stacks for {} pads", split.len(), hidden.splits));
    }
    let capacity = (coms[hidden.com].0[hidden.member].layout.len() / 2 - hidden.masks_at) / 4;
    let need = log2_ceil(product_rows(quad.len())) + SPLIT_ROUNDS * split.len();
    if need > capacity {
        return Err(format!("{need} rounds of masks for {capacity}"));
    }
    Ok(Plan {
        stacks,
        star,
        split,
        quad,
        lin,
    })
}

/// The masks of the hidden sums: the product's at round 0, split stack `k`'s after,
/// `SPLIT_ROUNDS` apart, as extension elements of the masks member.
fn mask_at(plan: &Plan, sumcheck: Option<usize>, round: usize, c: usize) -> usize {
    let product = log2_ceil(product_rows(plan.quad.len()));
    let base = match sumcheck {
        None => 0,
        Some(k) => product + SPLIT_ROUNDS * k,
    };
    4 * (base + round) + c
}

/// The prover's masks of one hidden sum of degree `d`, from the masks member: the
/// coefficients past `d` are not used.
fn hidden_masks(
    plan: &Plan,
    values: &[EF],
    sumcheck: Option<usize>,
    n: usize,
    d: usize,
) -> Vec<Mask> {
    (0..n)
        .map(|l| {
            std::array::from_fn(|c| {
                if c <= d {
                    values[mask_at(plan, sumcheck, l, c)]
                } else {
                    EF::ZERO
                }
            })
        })
        .collect()
}

/// `G` of a hidden sum of `n` rounds, `2^(n−1) Σ_l (s_l(0) + s_l(1))`, as a form of
/// the masks member, with weight `k`.
fn sum_form(
    plan: &Plan,
    hidden: &Hidden<'_>,
    sumcheck: Option<usize>,
    (n, d): (usize, usize),
    k: EF,
) -> Form {
    let mut f = Form::default();
    let scale = k * EF::from_u64(1u64 << (n - 1));
    for l in 0..n {
        for (c, w) in [(0, EF::TWO), (1, EF::ONE), (2, EF::ONE), (3, EF::ONE)]
            .into_iter()
            .take(d + 1)
        {
            let e = mask_at(plan, sumcheck, l, c);
            f.ext(
                &plan.stacks,
                hidden.com,
                hidden.member,
                hidden.masks_at + e,
                scale * w,
            );
        }
    }
    f
}

/// `Σ_l s_l(γ_l)` of a hidden sum of degree `d` at its challenges, as a form of the
/// masks member, with weight `k`.
fn residual_form(
    plan: &Plan,
    hidden: &Hidden<'_>,
    sumcheck: Option<usize>,
    (rho, d): (&[EF], usize),
    k: EF,
) -> Form {
    let mut f = Form::default();
    for (l, c, w) in masked::residual_weights(rho)
        .into_iter()
        .filter(|t| t.1 <= d)
    {
        let e = mask_at(plan, sumcheck, l, c);
        f.ext(
            &plan.stacks,
            hidden.com,
            hidden.member,
            hidden.masks_at + e,
            w * k,
        );
    }
    f
}

/// The pads gathered by the rows of the products' tables, `X` then `Y`.
fn gathers(plan: &Plan, hidden: &Hidden<'_>) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let rows = product_rows(plan.quad.len());
    let mut x = vec![None; rows];
    let mut y = vec![None; rows];
    for (k, &(i, j, _)) in plan.quad.iter().enumerate() {
        x[k] = Some(i);
        y[k] = Some(j);
    }
    let q = plan.quad.len();
    for k in 0..SLACK_ROWS {
        x[q + k] = Some(hidden.slack_x(k));
        y[q + k] = Some(hidden.slack_y(k));
    }
    (x, y)
}

/// `Σ_k eq(ρ, k) · p_{g(k)}`, the value of a gathered table at `ρ`, as a form.
fn gather_form(rows: &[Option<usize>], rho: &[EF]) -> Sym {
    let eq = eq_table(rho);
    let mut out = Sym::default();
    for (k, g) in rows.iter().enumerate() {
        if let Some(i) = g {
            out.terms.push((Var::Pad(*i), eq[k]));
        }
    }
    out
}

/// The masks of the last sumcheck, of `n` rounds, as two entries per coefficient.
fn last_masks_layout(n: usize) -> Layout {
    Layout::new(&[("mask", (8 * n).max(2).next_power_of_two())]).expect("a power of two")
}

type Opening<P> = <P as Pcs<F, EF>>::Opening;

/// A stack to open: its commitment (`usize::MAX` for the masks), its index, the
/// point and the value.
type ToOpen = (usize, usize, Vec<EF>, EF);

/// What a forging prover changes at the end, for the soundness tests: nothing but
/// in the tests or under the feature `test-hooks`, where it has its fields.
#[cfg(not(any(test, feature = "test-hooks")))]
#[derive(Clone, Copy, Debug, Default)]
pub struct EndForge;

#[cfg(not(any(test, feature = "test-hooks")))]
impl EndForge {
    fn mask_sum(&self) -> EF {
        EF::ZERO
    }
    fn share(&self) -> EF {
        EF::ZERO
    }
    fn other_masks(&self) -> bool {
        false
    }
    /// Whether the messages go under pads of zero.
    pub fn zero_pads(&self) -> bool {
        false
    }
    /// Whether every message of the walk goes under the first pad.
    pub fn reuse_pads(&self) -> bool {
        false
    }
}

#[cfg(any(test, feature = "test-hooks"))]
impl EndForge {
    fn mask_sum(&self) -> EF {
        self.mask_sum
    }
    fn share(&self) -> EF {
        self.share
    }
    fn other_masks(&self) -> bool {
        self.other_masks
    }
    /// Whether the messages go under pads of zero.
    pub fn zero_pads(&self) -> bool {
        self.zero_pads
    }
    /// Whether every message of the walk goes under the first pad.
    pub fn reuse_pads(&self) -> bool {
        self.reuse_pads
    }
}

impl EndForge {
    /// The honest prover's: nothing changed. A unit without the test hooks.
    #[allow(clippy::default_constructed_unit_structs)]
    pub fn honest() -> Self {
        Self::default()
    }
}

/// What a forging prover changes at the end, for the soundness tests.
#[cfg(any(test, feature = "test-hooks"))]
#[derive(Clone, Copy, Debug, Default)]
pub struct EndForge {
    /// Added to the sum of the first round of its first masked sumcheck.
    pub mask_sum: EF,
    /// Added to the first share it sends.
    pub share: EF,
    /// Runs its sumchecks on masks other than the committed ones.
    pub other_masks: bool,
    /// Sends its messages under pads of zero, i.e. in the clear, with masks of zero:
    /// the control of the tests of the masks' distribution.
    pub zero_pads: bool,
    /// Sends every message of the walk under the first pad: the control of the test
    /// of the messages' correlations.
    pub reuse_pads: bool,
}

/// What one side holds: the prover's pads, masks, stacks and messages, or the
/// verifier's reading of the messages.
enum Party<'a, 'p> {
    Prover {
        pads: &'a [EF],
        masks: Vec<EF>,
        tables: Vec<Vec<&'a [F]>>,
        last: Vec<Mask>,
        last_table: &'a [F],
        sent: Sent,
        forge: EndForge,
    },
    Verifier {
        rec: Received<'p>,
    },
}

impl Party<'_, '_> {
    fn verifier(&self) -> bool {
        matches!(self, Party::Verifier { .. })
    }

    /// The prover sends `xs()`; the verifier reads as many.
    fn exchange<T: Transcript<F, EF>>(
        &mut self,
        t: &mut T,
        n: usize,
        xs: impl FnOnce(&Self) -> Vec<EF>,
    ) -> Result<Vec<EF>, String> {
        match self {
            Party::Prover { .. } => {
                let v = xs(self);
                debug_assert_eq!(v.len(), n);
                let Party::Prover { sent, .. } = self else {
                    unreachable!()
                };
                sent.send(t, &v);
                Ok(v)
            }
            Party::Verifier { rec } => rec.read(t, n),
        }
    }

    /// A masked sumcheck of `n` rounds of degree `d`: the prover's over `plain` from
    /// its sum, under the masks `masks` gives it; its sum of masks hidden or sent.
    /// Returns the rounds and, on the prover's side, `plain` folded.
    #[allow(clippy::too_many_arguments)]
    fn masked<T: Transcript<F, EF>, Q: masked::Plain>(
        &mut self,
        t: &mut T,
        n: usize,
        d: usize,
        hidden: bool,
        first: bool,
        plain: impl FnOnce(&Self) -> (Q, EF, Vec<Mask>),
    ) -> Result<(masked::Rounds, Option<Q>), String> {
        match self {
            Party::Prover { .. } => {
                let (mut q, claimed, m) = plain(self);
                let Party::Prover { sent, forge, .. } = self else {
                    unreachable!()
                };
                assert_eq!(m.len(), n);
                let shift = if first { forge.mask_sum() } else { EF::ZERO };
                let r = masked::prove_shifted(&mut q, &m, claimed, hidden, shift, sent, t);
                Ok((r, Some(q)))
            }
            Party::Verifier { rec } => Ok((masked::verify_hidden(n, d, hidden, rec, t)?, None)),
        }
    }
}

/// The end of a masked proof, both sides, after the commitment to the masks of its
/// last sumcheck: returns the stacks to open, with their points and values, the
/// masks' last.
#[allow(clippy::too_many_arguments)]
fn run<P: Pcs<F, EF>, T: Transcript<F, EF>>(
    pcs: &P,
    layouts: &[(&[Member], Role)],
    hidden: &Hidden<'_>,
    book: &Book,
    last_member: &Member,
    party: &mut Party<'_, '_>,
    t: &mut T,
) -> Result<Vec<ToOpen>, String> {
    let beta: EF = t.sample_ext();
    let plan = plan(pcs, layouts, hidden, book, beta)?;
    let advice = layouts.len() - 1;
    let pad_of = |party: &Party<'_, '_>, i: usize| match party {
        Party::Prover { pads, .. } => pads[i],
        Party::Verifier { .. } => unreachable!("a pad on the verifier's side"),
    };
    // The relations on the stacks, before their batching, each with its weight.
    let mut rest: Vec<Form> = Vec::new();
    let of = |s: &Sym| Form::of(s, book, &plan.stacks, advice, hidden);
    let mut forged_first = true;
    // The products of pads, one sumcheck of a hidden sum.
    if plan.quad.is_empty() {
        rest.push(of(&plan.lin));
    } else {
        let (gx, gy) = gathers(&plan, hidden);
        let rows = product_rows(plan.quad.len());
        let mut w = vec![EF::ZERO; rows];
        for (k, &(_, _, wk)) in plan.quad.iter().enumerate() {
            w[k] = wk;
        }
        let n = log2_ceil(rows);
        let (r, folded) = party.masked(t, n, 3, true, forged_first, |party| {
            let col = |g: &[Option<usize>]| {
                g.iter()
                    .map(|o| o.map_or(EF::ZERO, |i| pad_of(party, i)))
                    .collect::<Vec<EF>>()
            };
            let Party::Prover { tables, masks, .. } = party else {
                unreachable!()
            };
            let values = |j: usize| open_value(book, advice, tables, &plan.stacks, j);
            let claimed = -plan.lin.eval(|i| pad_of(party, i), values);
            let triple = Triple {
                w: w.clone(),
                x: col(&gx),
                y: col(&gy),
            };
            (triple, claimed, hidden_masks(&plan, masks, None, n, 3))
        })?;
        forged_first = false;
        let xy = party.exchange(t, 2, |_| {
            let q = folded.as_ref().expect("the prover's tables");
            vec![q.x[0], q.y[0]]
        })?;
        let wr = table_eval(&w, &r.rho);
        // h_1(0) + h_1(1) = ε (−L) + G.
        let mut first = of(&plan.lin.scale(r.eps));
        first.c += r.first.0;
        first.add(sum_form(&plan, hidden, None, (n, 3), EF::ONE), EF::NEG_ONE);
        rest.push(first);
        // Σ_l s_l(γ_l) = last − ε W(ρ) X(ρ) Y(ρ).
        let mut residual = residual_form(&plan, hidden, None, (&r.rho, 3), EF::ONE);
        residual.c -= r.last - r.eps * wr * xy[0] * xy[1];
        rest.push(residual);
        rest.push(of(&(gather_form(&gx, &r.rho) + (-xy[0]))));
        rest.push(of(&(gather_form(&gy, &r.rho) + (-xy[1]))));
    }
    // The linear relations, batched, shared over the stacks.
    let beta2: EF = t.sample_ext();
    let mut form = Form::default();
    let mut k = EF::ONE;
    for f in rest {
        form.add(f, k);
        k *= beta2;
    }
    let (sc, sp) = plan.star;
    let mut star = Form {
        by: form
            .by
            .get(&(sc, sp))
            .map(|t| [((sc, sp), t.clone())].into_iter().collect())
            .unwrap_or_default(),
        c: form.c,
    };
    let mut shares: Vec<Form> = Vec::new();
    let mut opened: Vec<ToOpen> = Vec::new();
    for &(c, p, k) in &plan.split {
        let q = hidden.split(k);
        let nv = plan.stacks[c].parts[p];
        let weights = |party: &Party<'_, '_>| {
            let Party::Prover { tables, .. } = party else {
                unreachable!()
            };
            let u = form.table(&plan.stacks[c], c, p);
            let share: EF = u
                .iter()
                .zip(tables[c][p])
                .map(|(&a, &b)| a * EF::from(b))
                .sum();
            (u, share)
        };
        let shared = party.exchange(t, 1, |party| {
            let (_, share) = weights(party);
            let shift = match party {
                Party::Prover { forge, .. } if k == 0 => forge.share(),
                _ => EF::ZERO,
            };
            vec![share + pad_of(party, q) + shift]
        })?[0];
        let (r, folded) = party.masked(t, nv, 2, true, forged_first, |party| {
            let (u, share) = weights(party);
            let Party::Prover { tables, masks, .. } = party else {
                unreachable!()
            };
            (
                Pair::new(u, tables[c][p]),
                share,
                hidden_masks(&plan, masks, Some(k), nv, 2),
            )
        })?;
        forged_first = false;
        let value = party.exchange(t, 1, |_| {
            vec![folded.as_ref().expect("the prover's tables").v[0]]
        })?[0];
        let u = form.at(&plan.stacks[c], c, p, &r.rho);
        // The batched relation's share on `s` is `shared − p_q`.
        star.c += shared;
        star.ext(&plan.stacks, hidden.com, hidden.member, q, EF::NEG_ONE);
        // h_1(0) + h_1(1) = ε (shared − p_q) + G.
        let mut first = Form::constant(r.first.0 - r.eps * shared);
        first.ext(&plan.stacks, hidden.com, hidden.member, q, r.eps);
        first.add(
            sum_form(&plan, hidden, Some(k), (nv, 2), EF::ONE),
            EF::NEG_ONE,
        );
        shares.push(first);
        // Σ_l s_l(γ_l) = last − ε U_s(γ) v.
        let mut residual = residual_form(&plan, hidden, Some(k), (&r.rho, 2), EF::ONE);
        residual.c -= r.last - r.eps * u * value;
        shares.push(residual);
        opened.push((c, p, r.rho, value));
    }
    // The stack of the pads: the rest, public in sum, under the masks of their own.
    let beta3: EF = t.sample_ext();
    let mut k = beta3;
    for f in shares {
        star.add(f, k);
        k *= beta3;
    }
    let claimed = -star.c;
    let nv = plan.stacks[sc].parts[sp];
    let (r, folded) = party.masked(t, nv, 2, false, forged_first, |party| {
        let Party::Prover { tables, last, .. } = party else {
            unreachable!()
        };
        let u = star.table(&plan.stacks[sc], sc, sp);
        (Pair::new(u, tables[sc][sp]), claimed, last.clone())
    })?;
    // The checks are the verifier's: a prover sends what it has, so that a forged
    // proof is the verifier's to refuse.
    if party.verifier() && r.first.0 != r.eps * claimed + r.first.1 {
        return Err("the relations of the proof do not hold".into());
    }
    let value = party.exchange(t, 1, |_| {
        vec![folded.as_ref().expect("the prover's tables").v[0]]
    })?[0];
    let u = star.at(&plan.stacks[sc], sc, sp, &r.rho);
    let residual = r.last - r.eps * u * value;
    opened.push((sc, sp, r.rho.clone(), value));
    // The masks of the last sumcheck: its residual and a claim on the tail, batched
    // in the clear.
    let mstacks = pcs
        .masked_stacks(std::slice::from_ref(last_member), Role::Masks)
        .map_err(|e| e.to_string())?;
    let nb = mstacks.parts[0];
    let half = 1usize << (nb - 1);
    let tau = t.sample_exts(nb - 1);
    let eq_tau = eq_table(&tau);
    let sigma = party.exchange(t, 1, |party| {
        let Party::Prover { last_table, .. } = party else {
            unreachable!()
        };
        vec![
            eq_tau
                .iter()
                .zip(&last_table[half..])
                .map(|(&a, &b)| a * EF::from(b))
                .sum(),
        ]
    })?[0];
    let beta4: EF = t.sample_ext();
    let u_ext = x_ext();
    let mut entries: Vec<(usize, EF)> = Vec::new();
    for (l, c, w) in masked::residual_weights(&r.rho) {
        let e = 4 * l + c;
        entries.push((2 * e, w));
        entries.push((2 * e + 1, w * u_ext));
    }
    let claimed = residual + beta4 * sigma;
    let (rb, folded) = party.masked(t, nb, 2, false, false, |party| {
        let Party::Prover { last_table, .. } = party else {
            unreachable!()
        };
        let mut ub = vec![EF::ZERO; 1 << nb];
        for &(e, w) in &entries {
            ub[mstacks.entry(0, e).1] += w;
        }
        for (j, &e) in eq_tau.iter().enumerate() {
            ub[half + j] += beta4 * e;
        }
        (Pair::new(ub, last_table), claimed, vec![[EF::ZERO; 4]; nb])
    })?;
    if party.verifier() && (rb.first.1 != EF::ZERO || rb.first.0 != rb.eps * claimed) {
        return Err("the masks' batch starts from another sum".into());
    }
    let vb = party.exchange(t, 1, |_| {
        vec![folded.as_ref().expect("the prover's tables").v[0]]
    })?[0];
    let ub: EF = entries
        .iter()
        .map(|&(e, w)| w * index_eq(mstacks.entry(0, e).1, nb, &rb.rho))
        .sum::<EF>()
        + beta4 * rb.rho[0] * eq_eval(&tau, &rb.rho[1..]);
    if party.verifier() && rb.last != rb.eps * ub * vb {
        return Err("the masks do not hold their residuals".into());
    }
    opened.push((usize::MAX, 0, rb.rho, vb));
    Ok(opened)
}

/// The value of claim `j` of the book, on the prover's side.
fn open_value(book: &Book, advice: usize, tables: &[Vec<&[F]>], stacks: &[Stacks], j: usize) -> EF {
    let o = &book.opens[j];
    let (c, m) = match o.on {
        On::Group(g, m) => (g, m),
        On::Advice(m) => (advice, m),
    };
    stacks[c].claim_value(&tables[c], m, &o.point)
}

/// The first relation of the book which the prover's values break, for the tests.
pub fn check_book<P: Pcs<F, EF>>(
    pcs: &P,
    coms: &[Com<'_, P>],
    hidden: &Hidden<'_>,
    book: &Book,
) -> Result<(), String> {
    let stacks: Vec<Stacks> = coms
        .iter()
        .map(|c| {
            pcs.masked_stacks(&c.members, c.role)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    let tables: Vec<Vec<&[F]>> = coms
        .iter()
        .map(|c| {
            pcs.masked_tables(c.data.ok_or("the prover's data")?)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    let pads = hidden.pad_values.ok_or("the prover's pads")?;
    let advice = coms.len() - 1;
    let opens: Vec<EF> = (0..book.opens.len())
        .map(|j| open_value(book, advice, &tables, &stacks, j))
        .collect();
    let (c, m) = (hidden.com, hidden.member);
    for (i, &p) in pads
        .iter()
        .enumerate()
        .take(pad_count(hidden.messages, hidden.splits))
    {
        let (q0, x0) = stacks[c].entry(m, 2 * i);
        let (q1, x1) = stacks[c].entry(m, 2 * i + 1);
        let read = EF::from_basis_coefficients_slice(&[tables[c][q0][x0], tables[c][q1][x1]])
            .expect("two coordinates");
        if read != p {
            return Err(format!("pad {i} is not committed where the stacks say"));
        }
    }
    for (k, r) in book.relations.iter().enumerate() {
        let v = r.lin.eval(|i| pads[i], |j| opens[j])
            + r.quad
                .iter()
                .map(|&(i, j, w)| w * pads[i] * pads[j])
                .sum::<EF>();
        if v != EF::ZERO {
            return Err(format!(
                "relation {k} of {} does not hold",
                book.relations.len()
            ));
        }
    }
    Ok(())
}

/// The end of a masked proof, on the prover's side.
pub fn prove<P: Pcs<F, EF>, T: Transcript<F, EF>>(
    pcs: &P,
    coms: &[Com<'_, P>],
    hidden: &Hidden<'_>,
    book: &Book,
    t: &mut T,
) -> Result<Finish<P::Commitment, Opening<P>>, String> {
    prove_forged(pcs, coms, hidden, book, EndForge::honest(), t)
}

/// Uniform masks of `n` rounds, `d + 1` coefficients each.
fn sample_masks(n: usize, d: usize) -> Vec<Mask> {
    let mut v = super::random_exts(4 * n).into_iter();
    (0..n)
        .map(|_| {
            let mut m = [EF::ZERO; 4];
            for c in m.iter_mut() {
                *c = v.next().expect("enough");
            }
            m.iter_mut().skip(d + 1).for_each(|c| *c = EF::ZERO);
            m
        })
        .collect()
}

/// `prove` by a prover which forges as `forge` says, for the soundness tests.
pub fn prove_forged<P: Pcs<F, EF>, T: Transcript<F, EF>>(
    pcs: &P,
    coms: &[Com<'_, P>],
    hidden: &Hidden<'_>,
    book: &Book,
    forge: EndForge,
    t: &mut T,
) -> Result<Finish<P::Commitment, Opening<P>>, String> {
    let layouts: Vec<(&[Member], Role)> = coms.iter().map(|c| (&c.members[..], c.role)).collect();
    // The rounds of the last sumcheck, which β does not change, size its masks.
    let shape = plan(pcs, &layouts, hidden, book, EF::ONE)?;
    let n = shape.stacks[shape.star.0].parts[shape.star.1];
    let last = sample_masks(n, 2);
    let mut values = vec![EF::ZERO; last_masks_layout(n).len() / 2];
    for (l, m) in last.iter().enumerate() {
        values[4 * l..4 * l + 4].copy_from_slice(m);
    }
    let tensor = Tensor::new(last_masks_layout(n), to_base(&values)).map_err(|e| e.to_string())?;
    let member = Member::new(tensor.layout().clone(), true);
    let (masks_c, masks_d) = pcs
        .masked_commit(&[(&tensor, true)], Role::Masks, None)
        .map_err(|e| e.to_string())?;
    pcs.observe(&masks_c, t);
    let tables: Vec<Vec<&[F]>> = coms
        .iter()
        .map(|c| {
            pcs.masked_tables(c.data.ok_or("the prover's data")?)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, _>>()?;
    let last_table = pcs.masked_tables(&masks_d).map_err(|e| e.to_string())?[0];
    let mut masks = hidden.mask_values.ok_or("the prover's masks")?.to_vec();
    if forge.other_masks() {
        masks = super::random_exts(masks.len());
    }
    let mut party = Party::Prover {
        pads: hidden.pad_values.ok_or("the prover's pads")?,
        masks,
        tables,
        last: if forge.other_masks() {
            sample_masks(n, 2)
        } else {
            last
        },
        last_table,
        sent: Sent::default(),
        forge,
    };
    let opened = run(pcs, &layouts, hidden, book, &member, &mut party, t)?;
    let Party::Prover { sent, .. } = party else {
        unreachable!()
    };
    let mut openings = Vec::with_capacity(opened.len());
    for (c, p, rho, _) in &opened {
        let data = if *c == usize::MAX {
            &masks_d
        } else {
            coms[*c].data.ok_or("the prover's data")?
        };
        openings.push(
            pcs.masked_open(data, *p, rho, t)
                .map_err(|e| e.to_string())?,
        );
    }
    Ok(Finish {
        masks: masks_c,
        messages: sent.messages,
        openings,
    })
}

/// The end of a masked proof, on the verifier's side.
pub fn verify<P: Pcs<F, EF>, T: Transcript<F, EF>>(
    pcs: &P,
    coms: &[Com<'_, P>],
    hidden: &Hidden<'_>,
    book: &Book,
    proof: &Finish<P::Commitment, Opening<P>>,
    t: &mut T,
) -> Result<(), String> {
    let layouts: Vec<(&[Member], Role)> = coms.iter().map(|c| (&c.members[..], c.role)).collect();
    let shape = plan(pcs, &layouts, hidden, book, EF::ONE)?;
    let n = shape.stacks[shape.star.0].parts[shape.star.1];
    let member = Member::new(last_masks_layout(n), true);
    pcs.observe(&proof.masks, t);
    let mut party = Party::Verifier {
        rec: Received::new(&proof.messages),
    };
    let opened = run(pcs, &layouts, hidden, book, &member, &mut party, t)?;
    let Party::Verifier { rec } = party else {
        unreachable!()
    };
    if !rec.done() {
        return Err("the end of the proof has messages left".into());
    }
    if opened.len() != proof.openings.len() {
        return Err(format!(
            "{} openings for {} stacks",
            proof.openings.len(),
            opened.len()
        ));
    }
    for ((c, p, rho, value), o) in opened.iter().zip(&proof.openings) {
        let (commitment, members, role) = if *c == usize::MAX {
            (&proof.masks, std::slice::from_ref(&member), Role::Masks)
        } else {
            (coms[*c].commitment, &coms[*c].members[..], coms[*c].role)
        };
        pcs.masked_verify(commitment, members, role, *p, rho, *value, o, t)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}
